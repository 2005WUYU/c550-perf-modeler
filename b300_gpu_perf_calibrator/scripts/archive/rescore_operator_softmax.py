"""从现有 Kineto 记录重评连续末维 softmax 的执行几何与设备时间。"""

import argparse
import gzip
import json
import sys
from collections import defaultdict
from dataclasses import replace
from math import prod
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perf_modeler.extractor import InputSpec, extract_kernel_spec
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType, ExecutionMode
from perf_modeler.validation.operator_prediction import predict_dispatch, predict_operator


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def original_geometry(shape, profile):
    """对照组复原原始维度、原始 tile 空间，其余代价方程与新方案相同。"""
    spec = extract_kernel_spec(
        lambda x: x.softmax(-1), [InputSpec(tuple(shape), DType.FP32)],
        execution_mode=ExecutionMode.STREAM_AMORTIZED,
    )
    dag = spec.candidate_dags[0]
    axes = [replace(axis, tile_candidates=tuple(n for n in axis.tile_candidates if n != 1))
            if axis.extent > 1 else axis for axis in dag.axes]
    return predict_dispatch(spec, replace(dag, axes=axes), profile)


def load_cases(archive, case_name, profile):
    data = archive / "fresh-calls"
    calls = read_json(data / f"{case_name}.calls.json.gz")
    timeline = read_json(data / f"{case_name}.timeline.json.gz")
    trace_file = Path(calls["source_trace"]).name
    raw_trace = read_json(archive / "profiles" / trace_file)
    durations = defaultdict(list)
    for values in timeline["device_activities"]:
        event = dict(zip(timeline["device_columns"], values))
        durations[event["row_id"]].append(event)

    raw_events = {event["args"]["correlation"]: event for event in raw_trace["traceEvents"]
                  if event.get("cat") == "kernel" and "correlation" in event["args"]}
    for row in calls["rows"]:
        signature = calls["signatures"][row["signature_id"]]
        if signature["op"] != "aten::_softmax":
            continue
        shape = signature["input_dims"][0]
        strides = signature["input_strides"][0]
        contiguous = all(n == 1 or stride == prod(shape[i + 1:])
                         for i, (n, stride) in enumerate(zip(shape, strides)))
        if signature["input_types"][0] != "float" or signature["concrete_inputs"][1] != "-1" or not contiguous:
            continue

        # The archival row owns the underlying kernel via Kineto correlation.
        # Retain measured durations for every invocation and draw one real sample.
        links = durations[row["id"]]
        kernels = [raw_events[link["correlation"]] for link in links]
        if len(kernels) != row["calls"]:
            raise ValueError(f"{case_name} {row['stage']}: expected one kernel per softmax call")
        samples = [e["dur"] for e in kernels]
        measured_us = mean(samples)
        selected = min(kernels, key=lambda e: abs(e["dur"] - measured_us))
        args = selected["args"]
        prediction = predict_operator("softmax", [shape], "fp32", profile)
        previous = original_geometry(shape, profile)
        new_grid = prediction["events"][0]["details"]["grid_blocks"]
        actual_grid = prod(args["grid"])
        source = str((archive / "profiles" / trace_file).resolve())
        event_details = {
            "source_trace": source,
            "trace_ts_us": selected["ts"],
            "correlation": args["correlation"],
            "grid": args["grid"],
            "block": args["block"],
            "registers_per_thread": args.get("registers per thread"),
            "shared_memory_bytes": args.get("shared memory"),
        }
        yield {
            "case_id": f"{case_name}-{row['stage'].replace('/', '-')}",
            "op": "softmax",
            "phase": row["stage"].split("/")[1],
            "shapes": [shape],
            "dtype": "fp32",
            "actual": {
                "events": [{
                    "name": selected["name"], "start_us": 0, "duration_us": selected["dur"],
                    "stream": args["stream"], "details": event_details,
                }],
                "samples_us": samples,
                "details": {
                    "mean_kernel_us": measured_us,
                    "calls": len(samples),
                    "representative": "与本组算术平均时长最接近的一次实测调用",
                    "trace_id": calls["trace_id"],
                    "source_trace": source,
                    "counters_note": "原始记录含 kernel 几何和静态资源字段，未采集 HBM 流量或指令级时间戳。",
                },
            },
            "prediction": prediction,
            "original_geometry_us": previous["predicted_us"],
            "original_grid_blocks": previous["events"][0]["details"]["grid_blocks"],
            "analysis": (f"原几何预测 {previous['predicted_us']:.3f} µs，修正后预测 "
                         f"{prediction['predicted_us']:.3f} µs，实测 {len(samples)} 次均值 "
                         f"{measured_us:.3f} µs。预测 {new_grid} 个 CTA，实测 {actual_grid} 个。"),
        }


def errors(cases, use_original):
    differences = []
    total_abs = total_actual = 0.0
    for case in cases:
        predicted = case["original_geometry_us"] if use_original else case["prediction"]["predicted_us"]
        samples = case["actual"]["samples_us"]
        actual = mean(samples)
        differences.append(abs(predicted - actual) / actual)
        total_abs += len(samples) * abs(predicted - actual)
        total_actual += sum(samples)
    return {"configuration_mape_pct": 100 * mean(differences),
            "call_weighted_group_wape_pct": 100 * total_abs / total_actual}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+", help="含 fresh-calls 和 profiles 的 Kineto 归档")
    parser.add_argument("--profile", type=Path, default=ROOT / "profiles/c550_measured_profile.json")
    parser.add_argument("--round-id", default="archive-softmax")
    parser.add_argument("--description", default="归档复评 · 连续 FP32 末维 Softmax")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    profile = HardwareProfile.load_json(str(args.profile))
    cases = []
    environments = []
    for archive in args.archives:
        run = read_json(archive / "profile.json")
        environments.append({k: run[k] for k in ("torch", "device", "device_uuid")})
        for path in sorted((archive / "fresh-calls").glob("*.calls.json.gz")):
            cases.extend(load_cases(archive, path.name.removesuffix(".calls.json.gz"), profile))
    summary = {
        "configurations": len(cases),
        "calls": sum(len(c["actual"]["samples_us"]) for c in cases),
        "original_geometry": errors(cases, True),
        "current_geometry": errors(cases, False),
    }
    summary["by_phase"] = {}
    for phase in sorted({c["phase"] for c in cases}):
        group = [c for c in cases if c["phase"] == phase]
        summary["by_phase"][phase] = {
            "configurations": len(group),
            "original_geometry": errors(group, True),
            "current_geometry": errors(group, False),
        }
    report = {
        "round_id": args.round_id, "seed": None,
        "device": ", ".join(dict.fromkeys(env["device"] for env in environments)),
        "description": args.description,
        "notes": [
            "每项为 Qwen3-4B 原生推理中一个输入形状的设备 kernel 记录。全部算子事前预测只使用形状、数据类型与同一份 C550 校准档案。",
            "误差对比各配置 kernel 时长的算术平均值。时间线保留离该均值最近的一次真实调用，供查看符号、grid、block 及寄存器。",
        ],
        "source_archives": [str(archive.resolve()) for archive in args.archives],
        "environments": environments,
        "summary": summary, "cases": cases,
    }
    output = args.out or ROOT / "build" / "operator_rounds" / f"{args.round_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
