"""Compare the predicted affine tile with the original Triton and two-kernel implementations.

Build the FP32 implementation in the C550 runtime with
    mxcc -gcc-version=11 -x maca -std=c++17 -O3 -fmad=false -fPIC -shared \
        scripts/operator_affine_maca.cu -lmcruntime -o planned.so
Then pass --library planned.so and the two saved prediction cases via --plans.
"""
import argparse
import ctypes
import gzip
import json
import socket
import sys
import tempfile
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from statistics import median


def collect(torch, library, case, repeats, layout_control):
    from operator_triton_kernels import affine_out, planned_affine_launcher

    x, scale, bias = [torch.randn(shape, device="cuda", dtype=torch.float32) for shape in case["shapes"]]
    out = torch.empty_like(x)
    scratch = torch.empty_like(x)
    strategy = case["prediction"]["strategy"]

    def eager():
        torch.mul(x, scale, out=scratch)
        return torch.add(scratch, bias, out=out)

    operations = {
        "eager": eager,
        "flat_triton": lambda: affine_out(x, scale, bias, out, separate_rounding=False),
        "planned_maca": planned_affine_launcher(library, x, scale, bias, out, strategy),
    }
    if layout_control:
        tile_rows, tile_cols = (extent for _, extent in strategy["tile_sizes"])
        groups = tile_rows * ceil(tile_cols / (strategy["vector_width_bytes"] // 4))
        operations.update({
            "flat_sparse_maca": planned_affine_launcher(library, x, scale, bias, out, strategy, groups),
            "flat_maca": planned_affine_launcher(library, x, scale, bias, out, strategy, strategy["block_threads"]),
            "strict_triton": lambda: affine_out(x, scale, bias, out),
        })
    reference = x * scale + bias
    # FP64 has enough precision for a product of two FP32 significands.
    # The second reference captures one-rounding FMA behavior in a backend.
    fused_reference = (x.cpu().double() * scale.cpu().double() + bias.cpu().double()).float().to(x.device)
    errors = {}
    rounding = {}
    for name, run in operations.items():
        out.fill_(float("nan"))
        result = run()
        separate_error = (result - reference).abs()
        fused_error = (result - fused_reference).abs()
        errors[name] = separate_error.max().item()
        rounding[name] = {"different_from_separate": (result != reference).sum().item(),
                          "different_from_fma": (result != fused_reference).sum().item(),
                          "max_abs_difference_from_fma": fused_error.max().item()}
        matches_neither = torch.minimum(separate_error, fused_error).max().item()
        if matches_neither != 0:
            raise AssertionError(f"{name} differs from both FP32 references by {matches_neither}")
        if name != "flat_triton" and errors[name] != 0:
            raise AssertionError(f"{name} differs from the eager FP32 reference: {rounding[name]}")
    for _ in range(5):
        for run in operations.values():
            run()
    torch.cuda.synchronize()

    names = list(operations)
    markers = []
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        for repeat in range(repeats):
            start = repeat % len(names)
            for name in names[start:] + names[:start]:
                mark = f"{name}/{repeat}"
                markers.append(mark)
                with torch.profiler.record_function(mark):
                    operations[name]()
    torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    return {"shapes": case["shapes"], "strategy": strategy, "predicted_us": case["prediction"]["predicted_us"],
            "errors": errors, "rounding": rounding, "markers": markers,
            "trace_events": [e for e in events if e.get("cat") in
                             {"kernel", "cuda_runtime", "cpu_op", "user_annotation"}]}


def summarize(path, plans_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from perf_modeler.c550_harness.operator_trace import extract_invocations

    with gzip.open(path, "rt") as source:
        raw = json.load(source)
    predictions = {entry["seed"]: entry["case"]["prediction"] for entry in json.loads(plans_path.read_text())}
    cases = []
    for case in raw["cases"]:
        launches = extract_invocations(case["trace_events"], case["markers"])
        measurements = {}
        for implementation in case["errors"]:
            observations = [events for mark, events in launches.items()
                            if mark.split("/")[0] == implementation]
            samples = [sum(e["duration_us"] for e in events) for events in observations]
            if not all(observations):
                raise ValueError(f"{implementation} has a marker without a device launch")
            middle = median(samples)
            index = min(range(len(samples)), key=lambda i: abs(samples[i] - middle))
            measurements[implementation] = {
                "median_us": middle, "samples_us": samples, "events": observations[index],
                "max_abs_error": case["errors"][implementation],
                "rounding": case["rounding"][implementation],
            }
        measured = measurements["planned_maca"]
        flat = measurements["flat_triton"]["median_us"]
        planned = measured["median_us"]
        prediction = predictions[case["seed"]]
        if prediction["strategy"] != case["strategy"] or prediction["predicted_us"] != case["predicted_us"]:
            raise ValueError(f"The supplied prediction differs from the captured strategy for seed {case['seed']}")
        eager = measurements["eager"]["median_us"]
        strategy = case["strategy"]
        tile_rows, tile_cols = (extent for _, extent in strategy["tile_sizes"])
        vector_elements = strategy["vector_width_bytes"] // 4
        lane_groups = tile_rows * ceil(tile_cols / vector_elements)
        actual = {**measured, "details": {
            "计划布局 MACA (µs)": planned, "原始 Triton (µs)": flat,
            "逐算子 PyTorch 累计 (µs)": eager, "与参考输出的最大绝对误差": measured["max_abs_error"],
            "原始 Triton / 计划布局": flat / planned,
            "每个满 tile 的向量分组数（由源码计算）": lane_groups,
            "每块线程数": strategy["block_threads"],
            "计划布局与两次舍入参考不同的元素数": measured["rounding"]["different_from_separate"],
            "原始 Triton 与一次舍入参考不同的元素数": measurements["flat_triton"]["rounding"]["different_from_fma"],
        }}
        cases.append({
            "case_id": f"affine-{case['seed']}", "op": "x * scale + bias",
            "shapes": case["shapes"], "dtype": "fp32", "actual": actual,
            "prediction": {**prediction, "policy": case["strategy"]},
            "comparisons": measurements, "flat_over_planned": flat / planned,
            "eager_over_planned": eager / planned,
            "analysis": f"原始 Triton 中位数 {flat:.3f} µs，模型布局实测 {planned:.3f} µs。",
        })
        if "flat_maca" in measurements:
            sparse = measurements["flat_sparse_maca"]["median_us"]
            dense = measurements["flat_maca"]["median_us"]
            strict_triton = measurements["strict_triton"]["median_us"]
            actual["details"].update({
                "同一 MACA 平铺核，稀疏线程 (µs)": sparse,
                "同一 MACA 平铺核，全部线程 (µs)": dense,
                "独立舍入 Triton (µs)": strict_triton,
            })
            cases[-1]["analysis"] = (f"同后端、相同 FP32 两次舍入。计划布局 {planned:.3f} µs。"
                                     f"同一平铺 MACA 核每块 {lane_groups} 个分组 {sparse:.3f} µs，"
                                     f"每块 {strategy['block_threads']} 个分组 {dense:.3f} µs。")
    layout_control = "flat_maca" in cases[0]["comparisons"]
    return {"round_id": "affine-layout-control" if layout_control else "affine-planned",
            "device": raw["device"], "device_uuid": raw["device_uuid"],
            "host": raw["host"], "captured_at": raw["captured_at"], "source": str(path),
            "description": "同一输入、同一输出地址，轮换各实现的启动顺序。",
            "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, required=True, help="Seed and fused_mul_add case entries.")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--summarize", type=Path, help="Build the local WebUI round from a saved capture.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--layout-control", action="store_true",
                        help="Add same-kernel sparse/full MACA mappings and separate-rounding Triton.")
    args = parser.parse_args()
    if args.summarize:
        report = summarize(args.summarize, args.plans)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return
    if not args.library:
        parser.error("Capturing requires --library")
    import torch
    import triton
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    library = ctypes.CDLL(str(args.library.resolve()))
    report = {"host": socket.gethostname(), "device": props.name, "device_uuid": str(props.uuid),
              "torch": torch.__version__, "triton": triton.__version__, "repeats": args.repeats,
              "captured_at": datetime.now(timezone.utc).isoformat(), "cases": []}
    for plan in json.loads(args.plans.read_text()):
        torch.manual_seed(plan["seed"])
        report["cases"].append({"seed": plan["seed"], **collect(torch, library, plan["case"], args.repeats, args.layout_control)})
    with gzip.open(args.out, "wt") as output:
        json.dump(report, output, separators=(",", ":"))


if __name__ == "__main__":
    main()
