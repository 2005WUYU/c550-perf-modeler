"""Reprice the recorded mcBLAS implementations in one or more C550 operator rounds."""

import argparse
import gzip
import importlib.util
import json
import sys
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perf_modeler.core import cost_estimator, memory_model
from perf_modeler.validation.qwen_inference_model import QwenInferenceModel


def measured_calls(case):
    """Join asynchronous device kernels to the CPU marker that issued their launch."""
    events = case["trace_events"]
    kernels = {e["args"]["correlation"]: e for e in events if e.get("cat") == "kernel"}
    launches = [e for e in events if e.get("cat") == "cuda_runtime"
                and e.get("args", {}).get("correlation") in kernels]
    markers = {e["name"]: e for e in events if e.get("cat") == "user_annotation"}
    samples = []
    for name in case["markers"]:
        mark = markers[name]
        launched = [kernels[e["args"]["correlation"]] for e in launches
                    if e["tid"] == mark["tid"] and mark["ts"] <= e["ts"] < mark["ts"] + mark["dur"]]
        origin = min(e["ts"] for e in launched)
        intervals = []
        for device_event in sorted(launched, key=lambda e: e["ts"]):
            args = device_event["args"]
            intervals.append({
                "name": device_event["name"], "start_us": round(device_event["ts"] - origin, 3),
                "duration_us": device_event["dur"], "stream": args["stream"],
                "details": {
                    "trace_ts_us": device_event["ts"], "correlation": args["correlation"],
                    "grid": args["grid"], "block": args["block"],
                    "registers_per_thread": args["registers per thread"],
                    "shared_memory_bytes": args["shared memory"],
                },
            })
        samples.append({"marker": name, "kernel_us": sum(e["duration_us"] for e in intervals),
                        "events": intervals})
    return samples


def price(model, memory_service, signature, routes):
    with patch.object(cost_estimator, "evaluate_memory_subsystem_duration", memory_service):
        result = model.predict(signature, activities=routes)
    return {"predicted_us": result["device_body_us"],
            "strategies": result["strategies"], "stages": result["stages"]}


def score(case, prior, current, old_service):
    (m, k), (n, _) = case["shapes"]
    samples = measured_calls(case)
    durations = [v["kernel_us"] for v in samples]
    actual = median(durations)
    representative = min(samples, key=lambda s: abs(s["kernel_us"] - actual))
    routes = [{"kind": "kernel", "name": e["name"], "grid": e["details"]["grid"],
               "block": e["details"]["block"]} for e in representative["events"]]
    signature = {"op": "aten::mm", "input_dims": [[m, k], [k, n]],
                 "input_strides": [[k, 1], [1, k]],
                 "input_types": [{"bf16": "c10::BFloat16", "fp16": "c10::Half",
                                  "fp32": "float"}[case["dtype"]]] * 2}
    before = price(prior, old_service, signature, routes)
    after = price(current, memory_model.evaluate_memory_subsystem_duration, signature, routes)
    return {"m": m, "n": n, "k": k, "dtype": case["dtype"], "signature": signature,
            "samples": samples, "median_us": actual, "prior": before, "new": after,
            "representative": representative}


def timeline_case(row):
    actual = row["median_us"]
    new = row["new"]
    stage = new["stages"][0]
    m, n, k = row["m"], row["n"], row["k"]
    return {
        "case_id": f"m{m}-n{n}-k{k}", "op": "torch.mm(A, W.T)", "dtype": row["dtype"],
        "shapes": {"A": [m, k], "W": [n, k]},
        "actual": {"samples_us": [v["kernel_us"] for v in row["samples"]],
                   "events": row["representative"]["events"],
                   "details": {"原始文件": row["source"], "代表样本": row["representative"]["marker"],
                               "设备时长中位数 (μs)": actual}},
        "prediction": {"policy": {"口径": "按真机派发符号和网格复算该实现；未使用时长作为输入",
                                  "策略": new["strategies"]},
                       "predicted_us": new["predicted_us"],
                       "events": [{"name": stage["stage_name"], "start_us": 0,
                                   "duration_us": new["predicted_us"], "details": stage}]},
        "analysis": f"旧模型 {row['prior']['predicted_us']:.3f} µs，"
                    f"面板在途窗口模型 {new['predicted_us']:.3f} µs，真机 {actual:.3f} µs。"
    }


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-model", type=Path, required=True, help="Previous memory_model.py")
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--evidence", type=Path, default=ROOT / "build/operator_evidence/gemm-device.json")
    parser.add_argument("--rounds-dir", type=Path, default=ROOT / "build/operator_rounds")
    args = parser.parse_args()
    module_spec = importlib.util.spec_from_file_location("perf_modeler.core.prior_memory", args.prior_model)
    previous = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(previous)
    prior, current = QwenInferenceModel(), QwenInferenceModel()
    rows = []
    environments = []
    for path in args.captures:
        with gzip.open(path, "rt") as source:
            raw = json.load(source)
        environment = {k: v for k, v in raw.items() if k != "cases"}
        environments.append(environment)
        cases = []
        for case in raw["cases"]:
            if case["op"] != "linear":
                continue
            row = score(case, prior, current, previous.evaluate_memory_subsystem_duration)
            row.update(seed=raw["seed"], source=str(path))
            rows.append(row)
            cases.append(timeline_case(row))
        round_id = f"gemm-{raw['seed']}"
        write_json(args.rounds_dir / (round_id + ".json"),
                   {"round_id": round_id, **environment, "description": "BF16 线性投影单核实测",
                    "cases": cases})
    stats = {key + "_mape_pct": round(100 * mean(
        abs(row[key]["predicted_us"] / row["median_us"] - 1) for row in rows), 3)
        for key in ("prior", "new")}
    write_json(args.evidence, {"environments": environments, "operation": "torch.mm(A, W.T)",
                               "method": "Device kernel durations from Kineto. Each observation is one seed "
                                         "and shape, using the within-observation median. MAPE weights "
                                         "these observations equally, including repeated shapes across seeds.",
                               "summary": {"observations": len(rows),
                                           "distinct_shapes": len({(r["m"],r["n"],r["k"]) for r in rows}),
                                           "kernel_calls": sum(len(x["events"]) for r in rows for x in r["samples"]),
                                           **stats}, "rows": rows})


if __name__ == "__main__":
    main()
