"""Match the direct single-query attention service ledger to source-level interventions."""

import argparse
from paged_residency_round import EVIDENCE, ROOT, predict, read_json, write_json

ROUND = "paged-phase-service-98949"
FRESH = ((211,10,2,64), (347,8,2,128), (457,12,4,64))
METHODS = (
    ("native", "同卡原生"), ("chosen","所选实现"), ("simt_route","SIMT 路线"), ("mma_route","MMA 路线"),
    ("half_panel","SIMT 两面板"), ("full_value","SIMT 整个 V 宽度"), ("addresses","页号与地址落盘"),
    ("indexed_qk","查表、QK 与分数落盘"), ("softmax","给定分数的 softmax 落盘"),
    ("indexed_pv","给定概率的 PV"), ("scores_to_context","给定分数的 softmax 和 PV"),
    ("output_copy","相同网格的输出复制"), ("empty","相同网格的空核活动"),
)
COMPLETE = {"native","chosen","simt_route","mma_route","half_panel","full_value"}


def export(phase):
    forecasts = read_json(EVIDENCE / f"{ROUND}-{phase}.json.gz")["forecasts"]
    plans = []
    for length, f in forecasts.items():
        routes = f["paged_kv"]["routes"]
        plans.append({"contract":f["contract"],"seq_lens":[int(length)],"offsets":[0,1],
                      "P_us":f["device_body_us"],"selected_dag":f["selected"]["dag"],
                      "strategy":f["selected"]["strategy"],
                      "routes":{k:v["strategy"] for k,v in routes.items()},
                      "atom_mnk":routes["packed_paged_online"]["issued"]["atom_mnk"]})
    write_json(EVIDENCE / f"{ROUND}-{phase}-tiles.json",plans)


def comparison_case(row, paired, old, new, fresh):
    from vllm_decode_attention import add_measurements
    from vllm_campaign_report import predicted_timeline
    n = row["tiles"][0][2]
    spec = new["kernel_spec"]
    contract = new["contract"]
    selected = new["selected"]
    body = new["device_body_us"]
    scope = ("所有完整路线读取同一份 BF16 查询、随机物理页和原始页表，按规定输出写回，"
             "逐元素对照 CPU FP32 参考舍入至 BF16。排名使用 11 次正逆交错计时，"
             "每个候选计时前都执行同一完整 SIMT 程序，原始七次无统一前序的采样单列。"
             "干预核单列，包括分数显存落盘及从额外缓存读取分数或概率的路径。")
    details = {"输入 SHA256":row["input_sha256"],"新几何":fresh,"GPU UUID":row["uuid"],
               "可复算的两路策略及代价":new["paged_kv"]["routes"],
               "修正前事前预测 µs":old["device_body_us"],"修正后事前预测 µs":body}
    events = add_measurements(row,METHODS,details)
    seen, candidates = {}, []
    for name, label in METHODS:
        measurement = row[name]
        if "us" not in measurement:
            continue
        compiled = measurement.get("compiled",{})
        details[label]["资源及静态调用点"] = compiled
        details[label]["七次设备活动总和 µs"] = [
            round(sum(e["duration_us"] for e in inv),3) for inv in measurement["activities"]]
        if name not in COMPLETE:
            continue
        ranking_measurement = paired[name]
        details[label]["相同前序后的 11 次设备活动总和 µs"] = [
            round(sum(e["duration_us"] for e in inv),3) for inv in ranking_measurement["activities"]]
        invocation = min(ranking_measurement["activities"], key=lambda call:
                         abs(sum(e["duration_us"] for e in call) - ranking_measurement["us"]))
        events.extend({**e,"lane_name":label+" · 统一前序"} for e in invocation)
        digest = compiled.get("llir_sha256")
        if digest and digest in seen:
            details[label]["和此路径的 LLVM 相同"] = seen[digest]
            continue
        if digest:
            seen[digest] = name
        entry = {"name":name,"median_us":ranking_measurement["us"],
                 "correct":ranking_measurement["within_default"]}
        if name != "native":
            entry["family"] = "MMA" if name=="mma_route" or (name=="chosen" and selected["dag"]=="packed_paged_online") else "SIMT"
        candidates.append(entry)
    simt = new["paged_kv"]["routes"]["paged_online_simt"]
    ledger = selected["stages"][0]["matrix_loop"]["attention_issue"]["direct_simt_service"]
    checks = []
    def compare(metric, model, measured, unit, explanation):
        checks.append({"metric":metric,"model":model,"measured":measured,"unit":unit,"scope":explanation})
    compare("所选完整核的设备活动",body,paired["chosen"]["us"],"µs",
            "模型扣除外部提交，实测为统一 SIMT 前序后的 11 次中位数。")
    if simt["strategy"] == selected["strategy"] and row.get("empty",{}).get("us") is not None:
        envelope = selected["stages"][0].get("native_activity_envelope") or {}
        if "estimate_us" in envelope:
            compare("空核设备活动",envelope["estimate_us"],row["empty"]["us"],"µs",
                    "档案由单独微探针采集。本轮在相同 grid/block 直接提交无工作内核。")
    compare("SIMT 完整核全局读请求",ledger["minimum_wave_reads"],
            row["simt_route"]["pmu"]["sdk_counts"]["global_load_requests"],"wave 请求",
            "同一完整程序。模型按策略允许的对齐向量读和 CTA 内页号共享计数；MCPTI 采集实际指令产生的请求。")
    compare("SIMT 完整核写出请求",ledger["output_wave_stores"],
            row["simt_route"]["pmu"]["sdk_counts"]["global_store_requests"],"wave 请求",
            "每个输出条带只写一次，实测来自独立 PMU 重放。")
    for name, label in METHODS:
        if name not in ledger["phase_wave_read_estimates"] or name not in row or "pmu" not in row[name]:
            continue
        compare(label+"的读请求",ledger["phase_wave_read_estimates"][name],
                row[name]["pmu"]["sdk_counts"]["global_load_requests"],"wave 请求",
                "两端使用同一阶段的输入与网格。模型估计有效向量读，实测为独立编译的控制程序。")
    return {"case_id":f"kv_{n}","op":"paged_gqa_decode","dtype":"bf16",
            "shapes":{k:v["shape"] for k,v in contract["inputs"].items()},
            "contract":contract,"kernel_spec":spec,
            "search_settings":{"profile":"c550_operator_profile.json","max_candidates":2500,"price_independent_launches":True},
            "prediction":{"predicted_us":body,"policy":selected["strategy"],"events":predicted_timeline(new,body,"分页注意力")},
            "actual":{"events":[e for e in events if e["lane_name"]=="同卡原生"],
                      "comparison_events":[e for e in events if e["lane_name"]!="同卡原生"],"details":details},
            "stage_model_comparison":checks,
            "strategy_evaluation":{"selected":"chosen","implemented_as_selected":True,"candidates":candidates,"scope":scope},
            "analysis":f"原预测 {old['device_body_us']:.3f} µs，本轮事前预测 {body:.3f} µs，"
                       f"统一前序后的所选实现 {paired['chosen']['us']:.3f} µs，无统一前序时 "
                       f"{row['chosen']['us']:.3f} µs。干预核各自重新编译；"
                       "中间结果落盘带来额外写请求，完整程序的时间不能由各阶段耗时相加得到。"}


def publish():
    prior, current = (read_json(EVIDENCE/f"{ROUND}-{ph}.json.gz") for ph in ("before","after"))
    cases=[]
    ranking = {r["input_sha256"]:r for r in read_json(EVIDENCE/f"{ROUND}-ranking.json.gz")}
    for row in read_json(EVIDENCE/f"{ROUND}-physical.json.gz"):
        n=row["tiles"][0][2]
        cases.append(comparison_case(row,ranking[row["input_sha256"]],prior["forecasts"][str(n)],current["forecasts"][str(n)],
                                     n in current["unseen_lengths"]))
    files = {"修改前事前预测":"before.json.gz","新策略事前预测":"after.json.gz","历史几何拆段校验":"diag-physical.json.gz",
             "同池干预和完整算子的 Kineto/MCPTI":"physical.json.gz","相同前序下的完整路径排名":"ranking.json.gz",
             "机器清理":"cleanup.json"}
    write_json(ROOT/"build/operator_rounds"/f"{ROUND}.json",{
        "round_id":ROUND,"device":"MetaX C550 · .110 GPU2","cases":cases,
        "description":"整行分页 SIMT 的页表、QK、softmax、PV 与设备起止开销。完整路径和中间输出干预均保留硬件计数。",
        "service_evidence":{**{k:str((EVIDENCE/f"{ROUND}-{s}").relative_to(ROOT)) for k,s in files.items()},
                            "分段实现":"scripts/c550_paged_phase_control.py",
                            "硬件模型":"perf_modeler/core/attention_work.py"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("before","after","publish"))
    phase=parser.parse_args().phase
    if phase == "publish":
        publish()
    else:
        predict(phase,ROUND,FRESH,317,"paged-panel-carry-98945-after")
        export(phase)
