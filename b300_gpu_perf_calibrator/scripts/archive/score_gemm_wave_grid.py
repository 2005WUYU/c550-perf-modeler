"""Publish per-kernel device intervals for a saved GEMM strategy and its controls."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from source_operator_round import ROOT, read_json, write_json


def summarize(plan, measured):
    cases = []
    for request, row in zip(plan["cases"], measured["cases"], strict=True):
        if request["case_id"] != row["case_id"]:
            raise ValueError("The measurement and prediction refer to different contracts")
        times, traces = {}, {}
        for name, capture in row["measurements"].items():
            calls = capture["invocations"]
            samples = [sum(event["duration_us"] for event in call) for call in calls]
            times[name] = median(samples)
            traces[name] = calls[min(range(len(samples)), key=lambda i: abs(samples[i] - times[name]))]
        prediction = request["predicted_us"]
        details = {name: {"kernel_us": times[name], "pmu": capture["hot_pmu"],
                          "check": capture["checks"], "trace": traces[name]}
                   for name, capture in row["measurements"].items()}
        if "mctlass_tn" in times:
            comparison = f'mcTlass 128×128×128 空间分片 {times["mctlass_tn"]:.3f} µs'
        else:
            comparison = f'原完整分块 {times["linear_full_tile"]:.3f} µs'
        cases.append({"case_id": row["case_id"], "op": "F.linear", "dtype": "bf16",
                      "shapes": request["dims"], "contract": request["contract"],
                      "prediction": {"predicted_us": prediction, "policy": request["strategy"],
                                     "events": [{"name": "BF16 MMA", "start_us": 0,
                                                 "duration_us": prediction, "details": request["stage"]}]},
                      "actual": {"events": traces["selected"], "details": details},
                      "native_us": times["mcblas"], "candidate_us": times["selected"], "all_device_us": times,
                      "analysis": f'原生 {times["mcblas"]:.3f} µs，{comparison}，'
                                  f'所选静态边界实现 {times["selected"]:.3f} µs。'})
    return cases


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("measurement", type=Path)
    p.add_argument("round")
    p.add_argument("--description", default="独立硬件微探针定价的 GEMM。固定选中分块，对比二维 wave、K 循环内判断和入口处静态边界，另测同卡 mcBLAS。设备中位数来自同流交替的 9 次 Kineto，硬件计数独立采集。")
    args = p.parse_args()
    plan = read_json(args.plan)
    raw = read_json(args.measurement)
    write_json(ROOT / f"build/operator_rounds/{args.round}.json",
               {"round_id": args.round, "device": raw["device"], "uuid": raw["uuid"], "description": args.description,
                "plan": str(args.plan), "raw": str(args.measurement), "forecasted_at": plan["created_at"],
                "captured_at": raw["captured_at"], "cases": summarize(plan, raw)})
