"""Expose full-row SIMT panels and separate loop carry from page-address dependencies."""

import argparse
from paged_residency_round import predict, EVIDENCE, ROOT, read_json, write_json

ROUND = "paged-panel-carry-98945"
FRESH = ((181, 8, 2, 64), (317, 12, 3, 128), (421, 16, 4, 64))
METHODS = (
    ("native", "同卡原生"), ("chosen", "所选分页策略"),
    ("two_loop", "两面板 · 在线循环"), ("two_static", "两面板 · 展开在线循环"),
    ("two_independent", "两面板 · 各自归约后合并"), ("whole", "整行 · 重复测量"),
    ("two_identity", "连续物理页 · 两面板查表"), ("whole_identity", "连续物理页 · 整行查表"),
    ("two_linear", "连续物理页 · 两面板直接寻址"), ("whole_linear", "连续物理页 · 整行直接寻址"),
    ("mma_alternative", "MMA · 三个 BF16 概率分量"),
)
PACKED_CONTROLS = {"two_identity", "whole_identity", "two_linear", "whole_linear"}


def export():
    before, after = (read_json(EVIDENCE / f"{ROUND}-{phase}.json.gz")["forecasts"]
                     for phase in ("before", "after"))
    plans = []
    for length, forecast in after.items():
        n = int(length)
        selected = forecast["selected"]
        old_tile = dict(before[length]["selected"]["strategy"]["tile_sizes"])[f"AK2_{n}"]
        split = old_tile if old_tile < n <= 2 * old_tile else (n + 1) // 2
        rows = forecast["paged_kv"]["routes"]
        plans.append({"contract": forecast["contract"], "seq_lens": [n], "offsets": [0, 1],
                      "strategy": selected["strategy"], "selected_dag": selected["dag"],
                      "routes": {name: row["strategy"] for name, row in rows.items()},
                      "atom_mnk": rows["packed_paged_online"]["issued"]["atom_mnk"],
                      "two_panel_tile": split, "P_us": forecast["device_body_us"]})
    write_json(EVIDENCE / f"{ROUND}-tiles.json", plans)


def comparison_case(row, old, new, unseen):
    from vllm_decode_attention import add_measurements
    from vllm_campaign_report import predicted_timeline

    n = row["tiles"][0][2]
    selected = new["selected"]
    p = new["device_body_us"]
    contract = new["contract"]
    details = {"输入 SHA256": row["input_sha256"], "GPU UUID": row["uuid"], "是否新契约": unseen,
               "两面板分块": row["two_panel_tile"], "原预测 K 分块":
                   dict(old["selected"]["strategy"]["tile_sizes"])[f"AK2_{n}"],
               "事前策略及时间账本": new["paged_kv"]["routes"]}
    events = add_measurements(row, METHODS, details)
    seen = {}
    candidates = []
    for name, label in METHODS:
        measurement = row[name]
        compiled = measurement.get("compiled", {})
        details[label]["寄存器、shared 与 LLVM 静态调用点"] = compiled
        details[label]["七次设备活动总和 µs"] = [
            round(sum(event["duration_us"] for event in call), 3) for call in measurement["activities"]]
        if name in PACKED_CONTROLS:
            details[label]["输入控制"] = "预先将逻辑页复制到连续物理页，只用于拆分查表与实际地址的影响"
            continue
        digest = compiled.get("llir_sha256")
        if digest in seen:
            details[label]["与此实现的 LLVM 相同"] = seen[digest]
            details[label]["采样顺序"] = (
                "每轮采用正序或逆序交错采样，两组的前序活动不同。所选路径正序紧接原生，"
                "逆序紧接两面板在线循环。此处复测紧接其他 SIMT 变体。")
            continue
        if digest:
            seen[digest] = name
        candidate = {"name": name, "median_us": measurement["us"], "correct": measurement["within_default"]}
        if name != "native":
            candidate["family"] = "MMA" if name == "mma_alternative" else "SIMT"
        candidates.append(candidate)
    times = {name: row[name]["us"] for name, _ in METHODS}
    details["相同连续物理地址的直接寻址收益 µs"] = {
        "两面板": times["two_identity"] - times["two_linear"],
        "整行": times["whole_identity"] - times["whole_linear"]}
    details["两面板减整行 µs"] = {"原始页表": times["two_loop"] - times["whole"],
                              "连续物理页且查表": times["two_identity"] - times["whole_identity"],
                              "连续物理页直接寻址": times["two_linear"] - times["whole_linear"]}
    summary = (f"预测 {p:.3f} µs，所选实现 {times['chosen']:.3f} µs，绝对误差 "
               f"{abs(p-times['chosen']):.3f} µs。同一页表、V 分条和线程数，两面板在线循环 "
               f"{times['two_loop']:.3f} µs，展开 {times['two_static']:.3f} µs，"
               f"独立归约再合并 {times['two_independent']:.3f} µs。")
    return {"case_id": f"kv_{n}", "op": "paged_gqa_decode", "dtype": "bf16",
            "shapes": {name: tensor["shape"] for name, tensor in contract["inputs"].items()},
            "contract": contract, "kernel_spec": new["kernel_spec"],
            "search_settings": {"profile": "c550_operator_profile.json", "max_candidates": 2500,
                                "price_independent_launches": True},
            "prediction": {"predicted_us": p, "policy": selected["strategy"],
                           "events": predicted_timeline(new, p, "分页注意力")},
            "actual": {"events": [e for e in events if e["lane_name"] == "同卡原生"],
                       "comparison_events": [e for e in events if e["lane_name"] != "同卡原生"],
                       "details": details},
            "strategy_evaluation": {"selected": "chosen", "implemented_as_selected": True,
                                    "candidates": candidates,
                                    "scope": "原始随机物理页与页表、同一输入和目标输出，逐元素对照独立 CPU "
                                             "FP32 参考舍入至 BF16。每路取七次设备活动总和的中位数。原生含写回指定输出。"
                                             "连续页地址对照单列，相同 LLVM 程序的第二组采样仅计作复测。"},
            "analysis": summary}


def publish():
    before, after = (read_json(EVIDENCE / f"{ROUND}-{phase}.json.gz") for phase in ("before", "after"))
    rows = read_json(EVIDENCE / f"{ROUND}-physical.json.gz")
    cases = []
    for row in rows:
        n = row["tiles"][0][2]
        cases.append(comparison_case(row, before["forecasts"][str(n)], after["forecasts"][str(n)],
                                     n in after["unseen_lengths"]))
    artifacts = {"修正前预测": "before.json.gz", "修正后事前预测": "after.json.gz",
                 "逐次 Kineto、MCPTI、编译资源及精度": "physical.json.gz", "远端清理": "cleanup.json"}
    write_json(ROOT / "build/operator_rounds" / f"{ROUND}.json", {
        "round_id": ROUND, "device": "MetaX C550 · .110 GPU2", "cases": cases,
        "description": "固定 V 分条和线程数，通过两面板展开、独立归约，以及相同地址去页表拆解整行面板的收益。",
        "service_evidence": {label: str((EVIDENCE / f"{ROUND}-{name}").relative_to(ROOT))
                             for label, name in artifacts.items()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("before","after","export","publish"))
    phase = parser.parse_args().phase
    if phase == "export":
        export()
    elif phase == "publish":
        publish()
    else:
        predict(phase, ROUND, FRESH, 293, "paged-residency-98942-after")
