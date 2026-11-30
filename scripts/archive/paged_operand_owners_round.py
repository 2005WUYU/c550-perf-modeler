"""Measure the issuing waves of fragment-owned operands and test the chosen attention family."""
import argparse

from paged_pv_layout_round import predict
from paged_residency_round import EVIDENCE, ROOT, read_json, write_json
from source_operator_round import DEFAULT_PROFILE

ROUND = "paged-operand-owners-98960"
FRESH = ((311, 8, 1, 64, 32), (503, 16, 4, 128, 64), (613, 20, 5, 128, 16))
MODES = (("native","设备原生"), ("chosen","所选完整策略"), ("simt","SIMT 候选"),
         ("simt_full_v","SIMT 全宽 V"), ("simt_half_k","SIMT 两个 K 面板"),
         ("mma_direct","新 MMA 分块"), ("mma_cached","驻留 Q 和页号"), ("mma_leader","驻留且单 wave 归约"),
         ("mma_entire_k","MMA 整行 K 面板"), ("mma_triton","MMA Triton"),
         ("old_direct","原 MMA 分块"), ("old_cached","原分块驻留 Q 和页号"),
         ("old_leader","原分块驻留且单 wave 归约"))


def operand_ledger(forecast, hardware):
    """Reconstruct the priced owner load service of an already selected tile."""
    from forecast_row_tile_control import saved_strategy
    from perf_modeler.schemas.kernel_schema import KernelSpec
    from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
    from perf_modeler.core.cost_estimator import evaluate_strategy_cost

    spec = KernelSpec.from_dict(forecast["kernel_spec"])
    route = forecast["paged_kv"]["routes"]["packed_paged_online"]
    point = saved_strategy(route["strategy"])
    dag = next(dag for dag in spec.candidate_dags if dag.dag_id == point.dag_id)
    _, _, _, occupancy = check_constraints_and_occupancy(spec, dag, point, hardware)
    _, _, stages = evaluate_strategy_cost(spec, dag, point, occupancy, hardware,
                                          independent_hardware_launches=True)
    return stages[0].matrix_loop["attention_issue"]["direct_operand_issue"]


def case(row, before, after, hardware):
    from vllm_decode_attention import add_measurements
    from vllm_campaign_report import predicted_timeline

    n = row["tiles"][0][2]
    pred = after["device_body_us"]
    old_key, _, _ = row["mma_old_tile"]
    key, _, _ = row["mma_current_tile"]
    simt_won = after["selected"]["dag"] == "paged_online_simt"
    details = {"设备 UUID":row["uuid"],"初始输入 SHA256":row["input_sha256"],
               "原事前预测":before["candidate_graphs"],"修正后事前预测":after["candidate_graphs"],
               "旧 MMA 分块 [K,V,线程]":row["mma_old_tile"],"新 MMA 分块 [K,V,线程]":row["mma_current_tile"]}
    events = add_measurements(row,MODES,details)
    candidates, seen = [], set()
    native = row["native"]
    measurements = {"完整核体":{"metric":"所选完整核体","model":pred,"measured":row["chosen"]["us"],"unit":"µs",
                           "scope":"11 次设备活动中位数，先运行同一个 SIMT 完整核预热缓存。"}}
    for name,label in MODES:
        run = row[name]
        if "error" in run:
            continue
        details[label]["设备样本 µs"] = [sum(e["duration_us"] for e in sample) for sample in run["activities"]]
        details[label]["活动资源"] = [{k:e["details"].get(k) for k in ("grid","block","registers per thread","shared memory")}
                                     for e in run["activities"][0]]
        family = ("SIMT" if simt_won else "MMA") if name == "chosen" else "SIMT" if name.startswith("simt") else "MMA"
        program = name
        if name == "chosen":
            program = "simt" if simt_won else "mma_leader"
        # Sharing a C++ template instantiation gives exactly the same program.
        if program.startswith("old_") and row["mma_old_tile"] == row["mma_current_tile"]:
            program = program.replace("old_", "mma_")
        if program.endswith("leader") and (key if program.startswith("mma_") else old_key)>64:
            program = program.replace("leader","cached")
        program = run.get("compiled",{}).get("llir_sha256") or program
        if program in seen:
            continue
        seen.add(program)
        candidate = {"name":name, "median_us":run["us"],"correct":run["within_default"]}
        if name != "native":
            candidate["family"] = family
        candidates.append(candidate)
    for label,a,b in (("旧分块 · Q/页号复用","old_direct","old_cached"),
                      ("旧分块 · 同一输入所有权下的归约","old_cached","old_leader")):
        measurements[label] = {"metric":label,"model":row[a]["us"],"measured":row[b]["us"],"unit":"µs",
                               "model_label":dict(MODES)[a],"measured_label":dict(MODES)[b],
                               "scope":"两组均为真机完整核。驻留包含编译器的寄存器与指令调度变化。"
                                       "单 wave 归约只有在所有分数能装入一个 wave 时改变程序。"}
    for label, counter, first, second in (
        ("旧分块 · 复用前后的全局读", "global_load_requests", "old_direct", "old_cached"),
        ("旧分块 · 归约改写前后的 shared 读", "shared_load_transactions", "old_cached", "old_leader")):
        measurements[label] = {"metric":label,"model":row[first]["pmu"]["sdk_counts"][counter],
                               "measured":row[second]["pmu"]["sdk_counts"][counter],
                               "model_label":dict(MODES)[first],"measured_label":dict(MODES)[second],
                               "unit":"wave 请求" if counter=="global_load_requests" else "事务",
                               "scope":"同一完整算子的两次 MCPTI 重放；另外记录了寄存器数、共享空间与独立计时。"}
    ledger = operand_ledger(after,hardware)
    ideal_loads = sum(x["wave_requests"] for x in ledger["operand_load_service"].values())
    actual_loads = row["mma_cached"]["pmu"]["sdk_counts"]["global_load_requests"]
    measurements["读请求"] = {"metric":"新 MMA 分块的 K/V 操作数与完整核全局读","model":ideal_loads,
                           "measured":actual_loads,"unit":"wave 请求",
                           "scope":"模型项只含 K 与 V。实测还包含初始 Q 和页表获取。计数器来自单独重放。"}
    previous_tile = operand_ledger(before, hardware)
    details["旧 MMA 分块按新物理模型重算（诊断）"] = previous_tile
    details["新 MMA 操作数账本"] = ledger
    details["精度比较"] = f"BF16 数值与独立 FP32 参考舍入 BF16 后逐元素比较，rtol=0.016、atol=1e-5；原生 {native['outside_bf16_default']}/{row['output_elements']} 个元素超出。"
    details["实现语义"] = ("未驻留版本按 MMA fragment 读取 Q 与页号，每个面板使用五个 CTA 屏障。驻留版每 CTA 只读一次页表、每个 QK owner 预加载 Q。"
                         "第三版在整面板分数可由单 wave 持有时，用它归约并传递分母；该分支每面板三次块屏障。"
                         "MMA 仍至少算一个 16 行 fragment，单查询只用一行。")
    if n == 389:
        details["旧分块设备 LLVM"] = {"未复用 barrier 静态调用点":6, "复用版":6, "单 wave 版":4,
            "说明":"三者都有一次初始化屏障。循环体分别有 5、5、3 个调用点，均运行 13 个面板。"}
    winner = min((x for x in candidates if x["correct"]),key=lambda x:x["median_us"])
    contract = after["contract"]
    return {"case_id":f"kv_{n}", "op":"paged_gqa_decode","new_shape":n!=389,"dtype":"bf16","contract":contract,
            "shapes":{name:value["shape"] for name,value in contract["inputs"].items()},
            "kernel_spec":after["kernel_spec"],"search_settings":{"profile":DEFAULT_PROFILE.name,"max_candidates":2500,
                                                                 "price_independent_launches":True},
            "prediction":{"predicted_us":pred,"policy":after["selected"]["strategy"],
                          "events":predicted_timeline(after,pred,"分页注意力")},
            "actual":{"events":[e for e in events if e["lane_name"]=="设备原生"],
                      "comparison_events":[e for e in events if e["lane_name"]!="设备原生"],"details":details},
            "strategy_evaluation":{"selected":"chosen","implemented_as_selected":True,"candidates":candidates,
                     "scope":"同一随机页表、Q/K/V、BF16 输出及精度。所列排名只覆盖这些同卡完整核；重复程序只参与一次。"},
            "stage_model_comparison":list(measurements.values()),
            "analysis":f"{before['selected']['dag']} → {after['selected']['dag']}。预测 {pred:.3f} µs，"
                       f"实作 {row['chosen']['us']:.3f} µs，绝对差 {abs(pred-row['chosen']['us']):.3f} µs。"
                       f"同精度最快 {winner['name']} 为 {winner['median_us']:.3f} µs。"}


def publish():
    from perf_modeler.schemas.profile_schema import HardwareProfile
    hardware = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    before,after = [read_json(EVIDENCE/f"{ROUND}-{phase}.json.gz")["forecasts"] for phase in ("before","after")]
    rows = read_json(EVIDENCE/f"{ROUND}-physical.json.gz")
    cases = [case(row,before[str(row["tiles"][0][2])],after[str(row["tiles"][0][2])],hardware) for row in rows]
    sources = {title:str((EVIDENCE/f"{ROUND}-{file}").relative_to(ROOT)) for title,file in (
        ("旧模型事前预测","before.json.gz"),("新模型事前预测","after.json.gz"),("独立片段所有权 LDG 微探针","owner-rate.json.gz"),
        ("发往设备的完整策略实参","device-plans.json"),("旧 389 三个 MMA 实作的设备 LLVM","fragment.ll.gz"),
        ("首轮完整 SIMT 和基础 MMA（驻留变体绑定缺失）","first-physical.json.gz"),("Kineto 与 MCPTI","physical.json.gz"),("远端清理","cleanup.json"))}
    sources.update({"MMA 寄存器实作":"scripts/c550_paged_fragment.cu","硬件微探针":"scripts/c550_load_issue.cu",
                    "复算与轮次记录":"scripts/paged_operand_owners_round.py"})
    write_json(ROOT/"build/operator_rounds"/f"{ROUND}.json",
           {"round_id":ROUND,"device":"MetaX C550 · .110 GPU2","cases":cases,"service_evidence":sources,
            "description":"按真正发起 K/V 全局读的 wave 定价，比较独立短循环测得的吞吐、分页 MMA 实作和 SIMT。"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("before","after","publish"))
    phase = parser.parse_args().phase
    if phase == "publish":
        publish()
    else:
        predict(phase,ROUND,FRESH,"paged-pv-layout-98956-after",389)
