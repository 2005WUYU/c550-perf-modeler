"""Forecast PyTorch projections before capture, then join the saved estimates to Kineto."""
import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perf_modeler.c550_harness.operator_trace import extract_invocations
from perf_modeler.operator_entry import evaluate_source


SOURCE = "def project(x, weight):\n    return x @ weight.transpose(-1, -2)"


def forecast(shapes):
    cases = []
    for m, n, k in shapes:
        inputs = {"x": {"shape": [m, k], "dtype": "bf16"},
                  "weight": {"shape": [n, k], "dtype": "bf16"}}
        result = evaluate_source(SOURCE, inputs, outputs={"shape": [m, n], "dtype": "bf16"},
                                 precision={"min_acc_dtype": "fp32"})
        cases.append({"op": "linear", "dtype": "bf16", "shapes": [[m, k], [n, k]], "estimate": result})
    return {"planned_at": datetime.now(timezone.utc).isoformat(), "source": SOURCE, "cases": cases}


def key(case):
    return tuple(tuple(s) for s in case["shapes"])


def compare(before, after, capture):
    priors = {key(c): c["estimate"] for c in before["cases"]}
    forecasts = {key(c): c["estimate"] for c in after["cases"]}
    cases = []
    errors = {"prior_mape_pct": [], "new_mape_pct": []}
    for raw in capture["cases"]:
        prior, new = priors[key(raw)], forecasts[key(raw)]
        calls = extract_invocations(raw["trace_events"], raw["markers"])
        times = {name: sum(e["duration_us"] for e in events) for name, events in calls.items()}
        actual = median(times.values())
        representative = min(times, key=lambda name: abs(times[name] - actual))
        for field, estimate in (("prior_mape_pct", prior), ("new_mape_pct", new)):
            errors[field].append(100 * abs(estimate["device_body_us"] / actual - 1))
        (m, k), (n, _) = raw["shapes"]
        duration = new["device_body_us"]
        grid = new["selected"]["occupancy"]["grid_blocks"]
        device_grids = [event["details"].get("grid") for event in calls[representative]]
        cases.append({
            "case_id": f"m{m}-n{n}-k{k}", "op": "x @ weight.T", "shapes": raw["shapes"], "dtype": "bf16",
            "actual": {"samples_us": list(times.values()), "events": calls[representative],
                       "details": {**raw["details"], "device_uuid": capture["device_uuid"]}},
            "prediction": {"predicted_us": duration,
                           "policy": {**new["selected"]["strategy"], **new["selected"]["occupancy"]},
                           "events": [{"start_us": 0, "duration_us": duration, "name": "matrix contraction",
                                       "details": new["selected"]["stages"][0]}]},
            "analysis": f"旧预测 {prior['device_body_us']:.3f} µs，本轮预测 {duration:.3f} µs，"
                        f"真机 {actual:.3f} µs。模型候选有 {grid} 个 CTA，"
                        f"实测网格为 {device_grids}。两份预测均只取 PyTorch 源码、张量契约和精度。",
        })
    return {"round_id": "projection-forecast", "device": capture["device"], "source": after["source"],
            "prior_planned_at": before["planned_at"], "planned_at": after["planned_at"],
            "captured_at": capture["captured_at"], "summary": {k: round(mean(v), 3) for k, v in errors.items()},
            "description": "四组独立 BF16 投影。核对源码入口给出的估计与实测 mcBLAS 派发。", "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("plan")
    pre.add_argument("--mnk", nargs=3, type=int, action="append", required=True)
    pre.add_argument("--output", type=Path, required=True)
    score = sub.add_parser("compare")
    for name in ("before", "after", "capture", "output"):
        score.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        report = forecast(args.mnk)
    else:
        with gzip.open(args.capture, "rt") as f:
            report = compare(json.loads(args.before.read_text()), json.loads(args.after.read_text()), json.load(f))
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
