"""Present same-work-item observations from a device-clock-instrumented whole-row GQA kernel."""

from statistics import median
from hashlib import sha256
import tarfile
from paged_residency_round import EVIDENCE, ROOT, read_json, write_json
from vllm_decode_attention import add_measurements
from vllm_campaign_report import predicted_timeline

ROUND = "paged-wave-clock-98954"
PHASES = ("入口至行最大值标记", "最大值至概率和标记", "概率和至首输出通道标记")
MODES = (("chosen","所选原程序"),("clone","整行单面板展开"),("clock_neutral","同程序时钟 · 常数依赖"),
         ("clock_linked","同程序时钟 · 实际数据依赖"),("clock_one_cta","同程序时钟 · 仅首 CTA 写标记"),
         ("clock_no_stores","同程序时钟 · 跳过所有标记存储"))


def clock_summary(samples):
    groups = [[],[],[]]
    per_sample = []
    same_lane = total = 0
    for trace in samples:
        current = [[],[],[]]
        for head in trace:
            for stripe in head:
                total += 1
                if len({word >> 32 for word in stripe}) != 1:
                    continue
                same_lane += 1
                elapsed = [(b-a) % (1<<32) for a,b in zip(stripe,stripe[1:])]
                for i,dt in enumerate(elapsed):
                    groups[i].append(dt)
                    current[i].append(dt)
        per_sample.append([median(v) if v else None for v in current])
    return {"同一工作线程的可比 CTA 数":same_lane,"CTA 总数":total,
            "阶段 ticks 中位数":{name:median(values) if values else None for name,values in zip(PHASES,groups)},
            "逐次各阶段 CTA 中位 ticks":per_sample}


def publish():
    fore = read_json(EVIDENCE/"paged-phase-service-98949-after.json.gz")["forecasts"]
    cases = []
    originals = {r["tiles"][0][2]:r for r in read_json(EVIDENCE/f"{ROUND}-physical.json.gz")}
    masks = {r["input_sha256"]:r for r in read_json(EVIDENCE/f"{ROUND}-mask.json.gz")}
    with tarfile.open(EVIDENCE/f"{ROUND}-inline-compiler.txz") as archive:
        binaries = {p.name:sha256(archive.extractfile(p).read()).hexdigest()
                    for p in archive if p.name.endswith(".mcfatbin")}
    for row in read_json(EVIDENCE/f"{ROUND}-inline.json.gz"):
        n = row["tiles"][0][2]
        f = fore[str(n)]
        sel = f["selected"]
        details = {"GPU UUID":row["uuid"],"随机页表和输入 SHA256":row["input_sha256"],
                   "计数器时间范围":"只对同 CTA 且同硬件线程编号的相邻读时作差。"
                                 "最后一点观察第一个输出通道进入存储前的值，未覆盖全部写完成。"}
        original = originals[n]
        details["相同输入、调用未内联标记的控制"] = {
            mode:{"整核 µs":original[mode]["us"],"全局写请求":original[mode]["pmu"]["sdk_counts"]["global_store_requests"]}
            for mode in ("chosen","clock_neutral","clock_linked")}
        details["写入范围实测"] = masks[row["input_sha256"]]["clock_mask_validation"]
        events = add_measurements(row,MODES,details)
        checks=[]
        for key,label in MODES:
            m = row[key]
            if "error" in m:
                continue
            details[label]["编译器资源"] = m["compiled"]
            if key == "chosen":
                checks.append({"metric":label+"完整设备活动","model":f["device_body_us"],"measured":m["us"],
                               "unit":"µs","scope":"同一前序，11 次设备活动中位数。"})
            else:
                checks.append({"metric":label+"完整设备活动","model":row["chosen"]["us"],"measured":m["us"],
                               "model_label":"未标记实测","measured_label":label+"实测","unit":"µs",
                               "scope":"观测插桩或整行展开对原版的扰动。"})
            if m.get("timestamps"):
                details[label]["同一程序时钟"] = clock_summary(m["timestamps"])
        control_modes = ("clock_neutral","clock_linked","clock_one_cta","clock_no_stores")
        images = {mode:binaries.get(f"compiler/{n}-{mode}.mcfatbin") for mode in control_modes}
        same_image = all(images.values()) and len(set(images.values())) == 1
        details["运行时标记模式的设备二进制 SHA256"] = images
        if same_image:
            neutral,linked = (clock_summary(row[k]["timestamps"]) for k in ("clock_neutral","clock_linked"))
            for stage in PHASES:
                checks.append({"metric":stage,"model":neutral["阶段 ticks 中位数"][stage],
                               "measured":linked["阶段 ticks 中位数"][stage],"unit":"ticks",
                               "model_label":"常数依赖实测","measured_label":"真实值依赖实测",
                               "scope":"同二进制同线程，按 CTA 与 9 次采样取中位。不等于未标记核的独立阶段耗时。"})
            checks.append({"metric":"四个时间戳的写回范围","model":row["clock_linked"]["us"],
                           "measured":row["clock_no_stores"]["us"],"unit":"µs",
                           "model_label":"全网格写标记实测","measured_label":"禁写标记实测",
                           "scope":"同一二进制和输入，单独用哨兵缓冲逐 CTA 核验实际写入范围。"})
        msg = (f"所选原核 {row['chosen']['us']:.3f} µs，标记并写全网格 {row['clock_linked']['us']:.3f} µs，"
               f"同二进制禁写时间戳 {row['clock_no_stores']['us']:.3f} µs。"
               "读时、操作数依赖及其发射顺序改变了整核执行。区间时钟仅描述可观测程序。")
        if not same_image:
            msg = "时钟标记未能生成可比较的同一设备程序，保留原版与编译对照及错误信息。"
        contract = f["contract"]
        cases.append({"case_id":f"kv_{n}","op":"paged_gqa_decode","dtype":"bf16",
            "shapes":{k:v["shape"] for k,v in contract["inputs"].items()},"contract":contract,
            "kernel_spec":f["kernel_spec"],"search_settings":{"profile":"c550_operator_profile.json","max_candidates":2500,
                                                                 "price_independent_launches":True},
            "prediction":{"predicted_us":f["device_body_us"],"policy":sel["strategy"],
                          "events":predicted_timeline(f,f["device_body_us"],"分页注意力")},
            "actual":{"events":[e for e in events if e["lane_name"]=="所选原程序"],
                      "comparison_events":[e for e in events if e["lane_name"]!="所选原程序"],"details":details},
            "strategy_evaluation":{"selected":"chosen","implemented_as_selected":True,
                                   "candidates":[{"name":"chosen","family":"SIMT","median_us":row["chosen"]["us"],
                                                  "correct":row["chosen"]["within_default"]}],
                                   "scope":"沿用 98949 同几何预测；展开、时钟和额外存储用于观测扰动，同一策略只计算一次。"},
            "stage_model_comparison":checks,"analysis":msg})
    paths = {"事前预测":"paged-phase-service-98949-after.json.gz",
             "未内联设备采样":f"{ROUND}-physical.json.gz","未内联编译产物":f"{ROUND}-compiler.tgz",
             "可选写入的标记及采样":f"{ROUND}-inline.json.gz","内联编译产物":f"{ROUND}-inline-compiler.txz",
             "哨兵缓冲写入范围":f"{ROUND}-mask.json.gz",
             "远端清理":f"{ROUND}-cleanup.json"}
    write_json(ROOT/"build/operator_rounds"/f"{ROUND}.json",{"round_id":ROUND,"device":"MetaX C550 · .110 GPU2",
        "description":"分页整行 SIMT 内部观察，含原版、整行展开与两种运行时标记。","cases":cases,
        "service_evidence":{**{k:str((EVIDENCE/v).relative_to(ROOT)) for k,v in paths.items()},
                            "标记程序":"scripts/c550_paged_clock_control.py"}})


if __name__ == "__main__":
    publish()
