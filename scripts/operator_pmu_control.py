"""Kineto and MCPTI replays of the same dense-add and broadcast-multiply closures."""
import argparse
import gzip
import json
import socket
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

METRICS = ("dram_read_bytes", "dram_write_bytes", "l2_read_transactions", "inst_fp_32")


def sample_pmu(torch, execute, prepare, repeats, metrics=METRICS):
    from perf_modeler.c550_harness.pmu import Events
    meter = Events(torch.cuda.current_device(), metrics)
    raw, values, sdk, issues = {}, {}, {}, list(meter.issues)
    for event_id, label in meter.labels.items():
        try:
            data = meter.measure(event_id, execute, prepare, repeats)
            raw[label] = data
            values[event_id] = int(data["median_total"])
        except RuntimeError as error:
            issues.append({"event": label, "error": str(error)})
    for name, event_ids in meter.metrics.items():
        if any(e not in values or values[e] < 0 for e in event_ids):
            issues.append({"metric": name, "error": "signed count missing or negative; SDK accepts unsigned counts"})
            continue
        try:
            # All four SDK metrics are byte/transaction/instruction counts.
            # Do not ask the SDK for a rate with a synthetic time denominator.
            sdk[name] = meter.evaluate(name, values, 1)
        except RuntimeError as error:
            issues.append({"metric": name, "error": str(error)})
    return {"events": raw, "sdk_counts": sdk, "issues": issues}


def sample_kernels(torch, execute, prepare, repeats):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    kernels = []
    for _ in range(repeats):
        prepare()
        with torch.profiler.profile(activities=activities) as trace:
            execute()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            trace.export_chrome_trace(str(path))
            gpu = [e for e in json.loads(path.read_bytes())["traceEvents"] if e.get("cat") == "kernel"]
        kernel, = gpu
        kernels.append({k: kernel[k] for k in ("name", "ts", "dur", "args")})
    return kernels


def capture(out):
    import torch
    torch.cuda.set_device(0)
    torch.manual_seed(2911)
    shape = (2048, 2048)
    x = torch.randn(shape, dtype=torch.float32, device="cuda")
    output = torch.empty_like(x)
    flush = torch.empty(64 * 1024**2 // 4, dtype=x.dtype, device=x.device)

    def prepare():
        flush.fill_(1)
        torch.cuda.synchronize()

    cases = []
    for op, fn, other_shape in (("add", torch.add, shape), ("mul", torch.mul, (shape[-1],))):
        other = torch.randn(other_shape, dtype=x.dtype, device=x.device)
        def execute():
            return fn(x, other, out=output)
        execute()
        torch.cuda.synchronize()
        kernels = sample_kernels(torch, execute, prepare, 5)
        measurements = sample_pmu(torch, execute, prepare, 3)
        cases.append({"op": op, "shapes": [shape, other_shape], "kernels": kernels, "pmu": measurements})
    props = torch.cuda.get_device_properties(0)
    data = {"captured_utc": datetime.now(timezone.utc).isoformat(), "hostname": socket.gethostname(),
            "device": props.name, "uuid": str(props.uuid), "torch": torch.__version__, "cases": cases}
    with gzip.open(out, "wt") as f:
        json.dump(data, f, separators=(",", ":"))


def summarize(raw_path, out, control, profile):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from perf_modeler.validation.operator_prediction import predict_operator
    with gzip.open(raw_path, "rt") as f:
        result = json.load(f)
    controls = [{k: row[k] for k in ("logical_read_bytes", "logical_write_bytes", "sdk_metrics")}
                for row in json.loads(control.read_text())]
    cases = []
    for row in result["cases"]:
        pred = predict_operator(row["op"], row["shapes"], "fp32", profile)
        samples = [k["dur"] for k in row["kernels"]]
        kernel = min(row["kernels"], key=lambda k: abs(k["dur"] - median(samples)))
        args = kernel["args"]
        trace = {"name": kernel["name"], "start_us": 0, "duration_us": kernel["dur"],
                 "stream": args["stream"], "details": {"trace_ts_us": kernel["ts"], **args}}
        counters = {key: value["median_total"] for key, value in row["pmu"]["events"].items()}
        raw_events = row["pmu"]["events"]
        nonzero_after_reset = [label for label, values in raw_events.items()
                               if any(any(s["before"]) for s in values["samples"])]
        negative_deltas = {label: [s["total"] for s in values["samples"] if s["total"] < 0]
                           for label, values in raw_events.items() if any(s["total"] < 0 for s in values["samples"])}
        details = {"counters": counters, "sdk_counts": row["pmu"]["sdk_counts"], "issues": row["pmu"]["issues"],
                   "before_nonzero_after_reset": nonzero_after_reset, "negative_signed_deltas": negative_deltas,
                   "raw_file": str(raw_path), "cold_flush_bytes": 64 * 1024**2,
                   "scope": "每个事件独立重放同一闭包三次。保留各硬件实例复位后读值、结束读值及有符号差分。"}
        cases.append({"case_id": row["op"], "op": row["op"], "shapes": row["shapes"], "dtype": "fp32",
                      "prediction": pred, "actual": {"events": [trace], "samples_us": samples, "details": details},
                      "analysis": (f"输入的逻辑占用分别为 {pred['input_footprint_bytes']} B，输出 "
                                   f"{pred['output_footprint_bytes']} B。SDK dram_*_bytes 的单位尺度见已知字节数控制。")})
    report = {"round_id": "pmu-control", "seed": 2911, "device": result["device"],
              "description": "C550 硬件计数器 · 同形状 FP32 加法与广播乘法",
              "notes": ["Kineto 每次记录一个实测 kernel，共 5 次。计数器独立重放同一闭包。",
                        "FP32 管线事件复位后仍有非零读数，以结束读数减起始读数。算术表达式每次执行 4,194,304 次加或乘；模型总操作计数也可能含地址算术。",
                        "已知字节数控制显示 SDK dram_*_bytes 与逻辑读写字节尺度不同。raw event 和 SDK 指标仅比较原读数。"],
              "capture": {k: v for k, v in result.items() if k != "cases"},
              "known_byte_control": {"source": str(control), "cases": controls}, "cases": cases}
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    capture_parser = sub.add_parser("capture")
    capture_parser.add_argument("--out", type=Path, required=True)
    score_parser = sub.add_parser("score")
    for option in ("raw", "out", "control", "profile"):
        score_parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "capture":
        capture(args.out)
    else:
        summarize(args.raw, args.out, args.control, args.profile)


if __name__ == "__main__":
    main()
