"""Compare source-selected epilogue placement against native launches, counters and error tolerances."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from score_operator_choices import timeline
from source_operator_round import _reference_timeline


def score(raw_path, plans_path, forecast_path, round_id):
    with gzip.open(raw_path, "rt") as stream:
        data = json.load(stream)
    if hashlib.sha256(plans_path.read_bytes()).hexdigest() != data["plans_sha256"]:
        raise ValueError("The recorded binary run refers to different candidate plans")
    plans = json.loads(plans_path.read_bytes())
    reports = {c["case_id"]: c["report"] for c in json.loads(forecast_path.read_bytes())["cases"]}
    rows, ranking = [], []
    for case in data["cases"]:
        contract = case["contract"]
        case_id = case["case_id"]
        medians, eligible, implementations = {}, [], {}
        for name, impl in case["implementations"].items():
            invocations = impl["invocations"]
            times = [sum(e["duration_us"] for e in trace) for trace in invocations]
            middle = median(times)
            medians[name] = middle
            representative = min(range(len(times)), key=lambda i: abs(times[i] - middle))
            details = {k: v for k, v in impl.items() if k not in {"invocations", "plan", "pmu"}}
            details.update(counters=impl["pmu"]["sdk_counts"], pmu=impl["pmu"], compiler=data["compiler"])
            if name == "eager":
                prediction = _reference_timeline(reports[case_id])
                analysis = f"PyTorch 源码直接执行的各核时长之和，中位数 {middle:.3f} µs。"
            else:
                plan = impl["plan"]
                signature = (tuple(impl["configuration"]), tuple(plan["stage_ctas"]))
                duplicate = implementations.setdefault(signature, name)
                prediction = timeline(plan)
                if all(impl[check]["allclose"] and impl[check]["matches_contract"]
                       for check in ("vs_eager", "vs_cpu", "vs_fp64_with_intermediate_rounding")):
                    eligible.append(name)
                events = invocations[representative]
                analysis = (f"事前选定 {impl['placement']}，实际 {len(events)} 次设备派发，"
                            f"核体累计 {middle:.3f} µs，事前核体估计 {plan['device_body_us']} µs。"
                            f"MACA 在逐点运算前将矩阵累加值舍入 BF16，与 PyTorch eager 不同的元素有 "
                            f"{impl['vs_eager']['differing_elements']} 个。")
                if duplicate != name:
                    summary_note = f"与 {duplicate} 使用相同的已编译实现和启动网格，此条为独立重复测量。"
                    analysis += summary_note
                    details["same_compiled_launch_as"] = duplicate
            rows.append({"case_id": case_id + "-" + name, "contract": contract,
                         "op": contract["op"] + " · " + name, "dtype": "bf16",
                         "shapes": [item["shape"] for item in contract["inputs"].values()],
                         "actual": {"samples_us": times, "events": invocations[representative], "details": details},
                         "prediction": prediction, "analysis": analysis})
        best = min((medians[n] for n in eligible), default=None)
        selected = case["implementations"]["selected"]
        shared = case["implementations"].get("same_tile_shared")
        if shared:
            counts = [item["pmu"]["sdk_counts"] for item in (selected, shared)]
            detail = (f"固定主分块，寄存器与共享内存后处理分别实测 {medians['selected']:.3f}、"
                      f"{medians['same_tile_shared']:.3f} µs。全局读请求 {counts[0]['global_load_requests']}、"
                      f"{counts[1]['global_load_requests']} 次，写请求 {counts[0]['global_store_requests']}、"
                      f"{counts[1]['global_store_requests']} 次，执行指令 {counts[0]['inst_executed']}、"
                      f"{counts[1]['inst_executed']} 条。共享内存允许其他输出线程重新排列写回。")
            for row in rows:
                if row["case_id"] in (case_id + "-selected", case_id + "-same_tile_shared"):
                    row["analysis"] += detail
        ranking.append({"case_id": case_id, "eager_median_us": medians.pop("eager"),
                        "candidate_medians_us": medians, "within_tolerance": eligible,
                        "fastest_observed_candidates": [n for n in eligible if medians[n] == best]})
    return {"round_id": round_id, "device": data["device"], "uuid": data["uuid"], "captured_at": data["captured_at"],
            "planned_at": plans["created_at"], "description": "两组新 BF16 投影后接逐点运算，按事前策略在 C550 原生实现。",
            "timing": "相同输入和复用输出，11 次交错发射，Kineto 累计每次设备活动，另行采集 MCPTI。",
            "cases": rows, "rank_results": ranking}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "plans", "forecast", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = score(args.raw, args.plans, args.forecast, args.output.stem)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
