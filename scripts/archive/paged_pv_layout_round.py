"""Price new paged decode contracts and check the PV access and reduction mapping on C550."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json

from paged_residency_round import EVIDENCE, ROOT, forecast, read_json, write_json
from source_operator_round import predictor_fingerprint, timestamp
from vllm_decode_holdout import contract

ROUND = "paged-pv-layout-98956"
FRESH = ((229, 8, 2, 32, 32), (389, 16, 4, 128, 32), (479, 12, 3, 64, 64))


def predict(phase, round_id=ROUND, fresh=FRESH, archive="paged-phase-service-98949-after", revisit=317):
    prior = read_json(EVIDENCE/f"{archive}.json.gz")["forecasts"][str(revisit)]["contract"]
    scenarios = [(n,contract(n,h,hk,d,pg)) for n,h,hk,d,pg in fresh] + [(revisit,prior)]
    report = {"started":timestamp(),"model_sha256":predictor_fingerprint(),"unseen_lengths":[s[0] for s in fresh]}
    with ProcessPoolExecutor(max_workers=4) as pool:
        forecasts = dict(pool.map(forecast,scenarios))
    report.update(completed=timestamp(),forecasts=forecasts)
    with gzip.open(EVIDENCE/f"{round_id}-{phase}.json.gz","wt") as output:
        json.dump(report,output,separators=(",",":"))
    plans=[]
    for n,f in forecasts.items():
        rows=f["paged_kv"]["routes"]
        plans.append({"contract":f["contract"],"seq_lens":[n],"offsets":[0,1],"P_us":f["device_body_us"],
                      "selected_dag":f["selected"]["dag"],"strategy":f["selected"]["strategy"],
                      "routes":{k:v["strategy"] for k,v in rows.items()},
                      "atom_mnk":rows["packed_paged_online"]["issued"]["atom_mnk"]})
    write_json(EVIDENCE/f"{round_id}-{phase}-plans.json",plans)


METHODS = (
    ("native","设备原生"), ("chosen","所选策略"),
    ("simt","SIMT 所选分块"), ("mma_register","MMA 寄存器供数"), ("mma","MMA Triton"),
    ("mma_two_panels","MMA 两个 K 面板"),("mma_one_panel","MMA 整行 K 面板"),
    ("full_value","SIMT 整 V"),("two_panel","SIMT 双 K 面板"),
    ("complete_wide","完整 MACA · 宽 V 读"),("complete_volatile_wide","完整 MACA · volatile 向量 V 读"),("complete_scalar","完整 MACA · 同布局标量 V 读"),
    ("pv_triton","给定 P · Triton"),("pv_wide","给定 P · MACA 向量"),
    ("pv_volatile_wide","给定 P · volatile 向量读"),("pv_scalar_same","给定 P · 同所有权标量读"),("pv_lane_scalar","给定 P · 每 lane 一通道"),
    ("pv_parallel_merge","给定 P · 并行归并 wave 部分和"),
    ("pv_identity","给定 P · 连续物理页查表"), ("pv_linear","给定 P · 同地址直接读取"),
    ("pv_compact","给定 P · 紧凑 V"))
PHYSICAL_READ_KEYS = {"pv_volatile_wide":"indexed_vector_reads","pv_wide":"indexed_vector_reads","pv_scalar_same":"scalar_issue_same_ownership_reads",
                      "pv_lane_scalar":"one_channel_per_lane_reads","pv_parallel_merge":"indexed_vector_reads",
                      "pv_identity":"indexed_vector_reads","pv_linear":"linear_vector_reads",
                      "pv_compact":"linear_vector_reads"}


def make_case(row, old, new, fresh):
    from vllm_decode_attention import add_measurements
    from vllm_campaign_report import predicted_timeline
    n=row["tiles"][0][2]
    p=new["device_body_us"]
    selected=new["selected"]
    direct_mma=selected["dag"]=="packed_paged_online"
    chosen_name="mma_register" if direct_mma else "simt"
    details={"GPU UUID":row["uuid"],"输入 SHA256":row["input_sha256"],"新契约":fresh,
             "页大小":row["page_size"],"给定概率控制":"独立 CPU FP32 分数做 softmax 并存为 FP32，准备时间在计时外。"
             "完整算子从原始 PyTorch 输入开始，FP32 CPU 参考最终舍入 BF16。每个方法前执行相同所选完整算子。",
             "事前各路线":new["paged_kv"]["routes"],"原预测 µs":old["device_body_us"]}
    if direct_mma:
        details["策略落地"] = ("匹配分块、线程所有权、直接寄存器 MMA 和三分量概率。"
            "该实现循环内读取 Q 和页号，以五次块屏障衔接每个面板，空闲 wave 参加归约。"
            "Q 可驻留寄存器，页号可复用，屏障可随跨 wave 通信范围而减少。")
    events=add_measurements(row,METHODS,details)
    ledger=new["paged_kv"]["routes"]["paged_online_simt"]["issued"]["direct_simt_service"]["pv_vector_ownership"]
    candidates=[]
    checks=[]
    seen={}
    for key,label in METHODS:
        m=row[key]
        if "error" in m:
            continue
        activity=m["activities"][0][0]["details"]
        details[label]["内核资源"] = {"每线程寄存器":activity.get("registers per thread"),"shared 字节":activity.get("shared memory"),
                                  "grid":activity.get("grid"),"block":activity.get("block")}
        details[label]["11次设备活动 µs"]=[round(sum(v["duration_us"] for v in sample),3) for sample in m["activities"]]
        if key in PHYSICAL_READ_KEYS:
            checks.append({"metric":label+"的全局读请求","model":ledger[PHYSICAL_READ_KEYS[key]],
                           "measured":m["pmu"]["sdk_counts"]["global_load_requests"],"unit":"wave 请求",
                           "scope":"同一 C++ 实现的浮点概率、页表和 BF16 V 逐 wave 发射数。PMU 重放前执行相同完整核。"})
        if key.startswith("pv_"):
            continue
        digest=m.get("compiled",{}).get("llir_sha256")
        if key==chosen_name or (digest and digest in seen):
            details[label]["重复实现"]="与所选实现或另一条相同 LLVM 程序重复；保留计时。"
            continue
        if digest:
            seen[digest]=key
        candidate={"name":key,"median_us":m["us"],"correct":m["within_default"]}
        if key!="native":
            candidate["family"]="MMA" if key.startswith("mma") or (key=="chosen" and direct_mma) else "SIMT"
        candidates.append(candidate)
    chosen=row["chosen"]["us"]
    checks.insert(0,{"metric":"所选完整实现的设备累计","model":p,"measured":chosen,"unit":"µs",
                     "scope":"完整算子；同一数字契约和返回目标。11次正逆交错，逐方法相同前序。"})
    checks.extend((
        {"metric":"PV 与读取宽度","model":row["pv_scalar_same"]["us"],"measured":row["pv_volatile_wide"]["us"],
         "model_label":"同布局逐元素读实测","measured_label":"同布局向量读实测","unit":"µs",
         "scope":"同一物理页、概率、线程映射与加法规约，仅改变V的全局读取宽度。"},
        {"metric":"相同地址的页表查询","model":row["pv_identity"]["us"],"measured":row["pv_linear"]["us"],
         "model_label":"显式查表实测","measured_label":"同地址直接读取实测","unit":"µs",
         "scope":"预先重排到连续物理页。两边读同一块 KV 缓冲，前者提供恒等页表。"},
        {"metric":"完整算子替换 V 读","model":row["complete_scalar"]["us"],"measured":row["complete_volatile_wide"]["us"],
         "model_label":"标量 V 读完整核实测","measured_label":"向量 V 读完整核实测","unit":"µs",
         "scope":"QK、FP32 softmax 与 PV 同核，替换同一所有权下的 V 操作数读取。"}))
    winner=min((m for m in candidates if m["correct"]),key=lambda m:m["median_us"])
    contract=new["contract"]
    return {"case_id":f"kv_{n}","op":"paged_gqa_decode","dtype":"bf16","contract":contract,
            "shapes":{k:v["shape"] for k,v in contract["inputs"].items()},"kernel_spec":new["kernel_spec"],
            "search_settings":{"profile":"c550_operator_profile.json","max_candidates":2500,"price_independent_launches":True},
            "prediction":{"predicted_us":p,"policy":selected["strategy"],"events":predicted_timeline(new,p,"分页注意力")},
            "actual":{"events":[e for e in events if e["lane_name"]=="设备原生"],
                      "comparison_events":[e for e in events if e["lane_name"]!="设备原生"],"details":details},
            "strategy_evaluation":{"selected":"chosen","implemented_as_selected":True,"candidates":candidates,
                                   "scope":"排序仅使用实际读取随机页表和原始 Q/K/V 的完整算子，并要求通过给定精度。"
                                   "预给概率、恒等页表和预打包 V 均属于独立机制控制。"},
            "stage_model_comparison":checks,
            "analysis":f"所选策略 {selected['dag']} 预测 {p:.3f} µs，实测 {chosen:.3f} µs，"
                       f"绝对误差 {abs(p-chosen):.3f} µs。合格最快实现 {winner['name']}，{winner['median_us']:.3f} µs。"}


def publish():
    old,new=(read_json(EVIDENCE/f"{ROUND}-{ph}.json.gz") for ph in ("before","after"))
    cases=[]
    for r in read_json(EVIDENCE/f"{ROUND}-physical.json.gz"):
        n=r["tiles"][0][2]
        cases.append(make_case(r,old["forecasts"][str(n)],new["forecasts"][str(n)],n in new["unseen_lengths"]))
    files={"旧预测":"before.json.gz","上机前新预测":"after.json.gz","旧317机制实测":"revisit.json.gz",
           "盲测核体与计数":"physical.json.gz","MACA 设备 LLVM":"compiler.ll.gz","远端清理":"cleanup.json","首次盲测":"first-physical.json.gz"}
    write_json(ROOT/"build/operator_rounds"/f"{ROUND}.json",{"round_id":ROUND,"device":"MetaX C550 · .110 GPU2",
        "description":"复核给定概率 PV 的页表、每 lane 读宽与跨 wave 汇总，随后在三个全新分页契约比较完整核。",
        "service_evidence":{**{k:str((EVIDENCE/f"{ROUND}-{v}").relative_to(ROOT)) for k,v in files.items()},
                            "给定概率和完整 MACA 核":"scripts/c550_paged_pv.cu",
                            "独立算子定价及归档":"scripts/paged_pv_layout_round.py"},"cases":cases})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("before","after","publish"))
    action=parser.parse_args().phase
    if action=="publish":
        publish()
    else:
        predict(action)
