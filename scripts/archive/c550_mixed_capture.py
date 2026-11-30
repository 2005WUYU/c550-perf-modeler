"""Replay activation, argmax, BF16 projection and mean plans on a single allocated C550."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import subprocess

from c550_diverse_capture import digest, measure_tile, tile_binding


def mixed_binding(index, case, plan):
    op = case["op"]
    if op == "row_mean":
        return tile_binding(index, case, plan)
    strategy = plan["strategy"]
    shape = next(iter(case["inputs"].values()))["shape"]
    from math import prod
    rows, columns = prod(shape[:-1]), shape[-1]
    tile = [size for _, size in strategy["tile_sizes"]]
    threads = strategy["block_threads"]
    width = strategy["row_vector_elements"] or strategy["axis_vector_elements"] or strategy["vector_width_bytes"] // 4
    grid, = plan["stage_ctas"]
    args = [rows, columns, *tile, threads, width]
    if op == "row_argmax":
        kernel = "indexed_row_max"
        pointers = "x, static_cast<int64_t*>(out)"
        wave = next((s["wave_reduction"] for s in plan["stages"] if s.get("wave_reduction")), None)
        if wave and wave["primitive"] == "argmax":
            kernel = "wave_indexed_max"
            args = [rows, columns, wave["rows_per_cta"], wave["vector_elements"]]
            args.extend(i for pair in wave["outer_shape_strides"] for i in pair)
    else:
        kernel = "mixed_activation"
        args += [int(bool(strategy["row_vector_elements"])), int(op == "gated_silu")]
        pointers = "x, other, static_cast<float*>(out)"
    specialization = ",".join(map(str, args))
    launch = f"""
extern "C" int run_{index}(const float* x, const float* other, const void*, void* out, mcStream_t stream) {{
    {kernel}<{specialization}><<<{grid}, {threads}, 0, stream>>>({pointers});
    return mcGetLastError();
}}
"""
    return launch, {"kernel": kernel, "specialization": args, "grid": grid, "threads": threads, "vector_elements": width}


def compile_kernels(cases, plans):
    kernels, variants = [], {}
    for case in cases:
        mappings = {}
        for name, p in plans[case["case_id"]].items():
            index = len(kernels)
            text, config = mixed_binding(index, case, p)
            kernels.append(text)
            mappings[name] = (index, config, p)
        variants[case["case_id"]] = mappings
    # The imported wave reducer includes its own optional list of launch wrappers.
    Path("diverse_bindings.inc").write_text("")
    Path("mixed_bindings.inc").write_text("".join(kernels))
    src = Path(__file__).with_name("c550_mixed_kernels.cu").resolve()
    so, ir = Path("diverse-tiles.so"), Path("diverse-tiles.ll")
    flags = ["mxcc", "-gcc-version=11", "-x", "maca", "-std=c++17", "-O3", "-I", str(Path.cwd())]
    subprocess.run(flags + ["-shared", "-fPIC", str(src), "-lmcruntime", "-o", str(so)], check=True)
    subprocess.run(flags + ["-maca-device-only", "-S", "-emit-llvm", str(src), "-o", str(ir)], check=True)
    return ctypes.CDLL(str(so.resolve())), {"binary_sha256": digest(so), "ir_sha256": digest(ir),
        "source_sha256": digest(src), "included_source_sha256": digest(src.with_name("operator_diverse_tiles.cu"))}, variants


def measure_max(torch, case, modes, library, flush, repeats, seed):
    from c550_native_panel import COUNTERS
    from c550_source_candidates import quality, trace_pair
    from operator_pmu_control import sample_pmu
    from perf_modeler.c550_harness.operator_trace import extract_invocations

    x = torch.randn(case["inputs"]["x"]["shape"], generator=torch.Generator().manual_seed(seed))
    cpu_ids = x.argmax(-1)
    gpu = x.cuda()
    namespace = {"torch": torch}
    exec(compile(case["code"], case["op"], "exec"), namespace)
    eager = lambda: namespace[case["op"]](gpu)
    reference = eager()
    out = torch.empty_like(reference)
    stream = torch.cuda.current_stream().cuda_stream
    precision = case["precision"]
    rows = {"eager": {"vs_cpu": quality(reference.cpu(), cpu_ids, precision)}}
    operations = {"eager": eager}
    # These edge inputs are used only for a separate correctness call.
    boundary = x.clone()
    edge_rows = boundary.reshape(-1, boundary.shape[-1])
    edge_names = ["all_negative_infinity", "first_nan", "tied_maximum",
                  "signed_zero_tie", "tied_positive_infinity"]
    edge_rows[0].fill_(float("-inf"))
    for r, value in enumerate((float("nan"), 99.0, -0.0, float("inf")), 1):
        if r >= len(edge_rows):
            break
        edge_rows[r].fill_(-1)
        col = min([5, 3, 1, 2][r - 1], edge_rows.shape[-1] - 1)
        edge_rows[r, col] = value
        edge_rows[r, -1] = 0.0 if r == 3 else value
    edge_names = edge_names[:len(edge_rows)]
    boundary_gpu = boundary.cuda()
    expected_edges = boundary.argmax(-1)
    eager_edges = namespace[case["op"]](boundary_gpu).cpu()
    rows["eager"]["vs_index_edges"] = quality(eager_edges, expected_edges, precision)
    for name, (idx, cfg, plan) in modes.items():
        entry = getattr(library, f"run_{idx}")
        entry.argtypes = [ctypes.c_void_p] * 5
        entry.restype = ctypes.c_int
        args = (None, None, out.data_ptr(), stream)

        def launch(data=gpu, entry=entry):
            status = entry(data.data_ptr(), *args)
            if status:
                raise RuntimeError(f"MACA indexed reduction launch returned {status}")
        launch(boundary_gpu)
        observed_edges = out.cpu()
        out.fill_(-1)
        launch()
        ids = out.cpu()
        rows[name] = {"plan": plan, "native_tile": cfg, "vs_eager": quality(ids, reference.cpu(), precision),
                      "vs_cpu": quality(ids, cpu_ids, precision),
                      "vs_index_edges": quality(observed_edges, expected_edges, precision),
                      "edge_indices": {"input": edge_names, "cpu": expected_edges.flatten()[:len(edge_names)].tolist(),
                                       "native": observed_edges.flatten()[:len(edge_names)].tolist()},
                      "output_stride": list(ids.stride())}
        operations[name] = launch
    markers, trace = trace_pair(operations, repeats)
    invocations = extract_invocations(trace, [tag for tags in markers.values() for tag in tags], include_cpu_stack=True)

    def clear():
        flush.fill_(1)
        torch.cuda.synchronize()
    for name, run in operations.items():
        rows[name]["invocations"] = [invocations[tag] for tag in markers[name]]
        rows[name]["pmu"] = sample_pmu(torch, run, clear, 3, metrics=COUNTERS)
    return {"case_id": case["case_id"], "contract": case, "input_strides": {"x": list(x.stride())}, "implementations": rows}


def main():
    import torch
    from c550_native_epilogues import OPERATIONS, compile_plans, run_case
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "plans", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--repeats", type=int, default=11)
    args = p.parse_args()
    manifest, plans = [json.loads(path.read_bytes()) for path in (args.manifest, args.plans)]
    torch.set_num_threads(1)
    by_id = {c["case_id"]: c["implementations"] for c in plans["cases"]}
    dense = [c for c in manifest["cases"] if c["op"] in OPERATIONS]
    others = [c for c in manifest["cases"] if c["op"] not in OPERATIONS]
    (panel, panel_compiler), panel_modes = compile_plans({"cases": dense}, plans)
    lib, compiler, modes = compile_kernels(others, by_id)
    prop = torch.cuda.get_device_properties(0)
    data = {"device": prop.name, "uuid": str(prop.uuid), "torch": torch.__version__,
            "manifest_sha256": digest(args.manifest), "plans_sha256": digest(args.plans),
            "captured_at": datetime.now(timezone.utc).isoformat(), "compiler": {"native_panel":panel_compiler, "other_tiles":compiler},
            "cases": []}
    flush = torch.empty(32 * 1024**2, device="cuda", dtype=torch.uint8)
    with torch.inference_mode():
        for i, case in enumerate(manifest["cases"]):
            seed, key = manifest["seed"] + i, case["case_id"]
            if key in panel_modes:
                rec = run_case(panel, case, panel_modes[key], seed, flush, args.repeats, include_cpu_stack=True)
                rec["compiler_key"] = "native_panel"
            else:
                measure = measure_max if case["op"] == "row_argmax" else measure_tile
                rec = measure(torch, case, modes[key], lib, flush, args.repeats, seed)
                rec["compiler_key"] = "other_tiles"
            data["cases"].append(rec)
            with gzip.open(args.output, "wt") as f:
                json.dump(data, f, separators=(",", ":"))
            print(key, flush=True)


if __name__ == "__main__":
    main()
