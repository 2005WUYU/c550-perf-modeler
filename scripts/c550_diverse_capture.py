"""Run source-selected native tile schedules, an alternative, and eager on the same C550."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tile_binding(index, case, plan):
    strategy = plan["strategy"]
    if strategy:
        tile = [v for _, v in strategy["tile_sizes"]]
        threads = strategy["block_threads"]
        width = strategy["row_vector_elements"] or strategy["axis_vector_elements"] or strategy["vector_width_bytes"] // 4
    op = case["op"]
    public_wave = next((s["wave_reduction"] for s in plan.get("stages", []) if s.get("wave_reduction")), None)
    if plan.get("wave_rows_control") or public_wave:
        from math import prod
        shape = case["inputs"]["x"]["shape"]
        m, n = prod(shape[:-1]), shape[-1]
        control = public_wave or plan["wave_rows_control"]
        waves = control.get("rows_per_cta") or control["waves_per_cta"]
        width = control["vector_elements"]
        threads = 64 * waves
        primitive = control.get("primitive", "softmax")
        kernel = "wave_softmax" if primitive == "softmax" else "wave_sum"
        if control.get("load_lowering") == "fp32_aligned_vector_with_lane_tail":
            kernel = "wave_packed_sum"
        args, pointers = [m, n, waves, width], "x, out"
        if primitive != "softmax":
            args.append(int(primitive == "mean"))
        layout = control.get("outer_shape_strides", [])
        if any(stride != prod(shape[i + 1:]) for i, (_, stride) in enumerate(layout)):
            args.extend(v for pair in layout for v in pair)
    elif op in ("row_softmax", "column_sum"):
        shape = case["inputs"]["x"]["shape"]
        kernel = {"row_softmax": "row_softmax_tile", "column_sum": "column_sum_tile"}[op]
        args = [*shape, *tile, threads, width]
        pointers = "x, out"
    else:
        shape = case["outputs"][0]["shape"]
        kernel = "indexed_tile"
        args = [int(op == "embedding_rows"), *shape, *tile, threads, width, int(bool(strategy["row_vector_elements"]))]
        if plan.get("transposed_output"):
            args.append(1)
        pointers = "x, side, channel, out"
    grid, = plan["stage_ctas"]
    params = ",".join(map(str, args))
    definition = f"""
extern "C" int run_{index}(const float* x, const void* side, const float* channel, float* out, mcStream_t stream){{
    {kernel}<{params}><<<{grid}, {threads}, 0, stream>>>({pointers});
    return mcGetLastError();
}}
"""
    return definition, {"kernel": kernel, "specialization": args, "grid": grid, "threads": threads,
                        "vector_elements": width, "definition_sha256": hashlib.sha256(definition.encode()).hexdigest()}


def compile_tiles(contracts, plans, binding=tile_binding, source_name="operator_diverse_tiles.cu",
                  include_name="diverse_bindings.inc", compiler_flags=()):
    bindings, variants = [], {}
    for case in contracts:
        names = {}
        for name, plan in plans[case["case_id"]].items():
            index = len(bindings)
            text, configuration = binding(index, case, plan)
            bindings.append(text)
            names[name] = (index, configuration, plan)
        variants[case["case_id"]] = names
    Path(include_name).write_text("".join(bindings))
    source = Path(__file__).with_name(source_name).resolve()
    library, ir = Path("diverse-tiles.so"), Path("diverse-tiles.ll")
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    flags = ["mxcc", f"-gcc-version={gcc_major}", "-x", "maca", "-std=c++17", "-O3", *compiler_flags, "-I", str(Path.cwd())]
    subprocess.run(flags + ["-shared", "-fPIC", str(source), "-lmcruntime", "-o", str(library)], check=True)
    subprocess.run(flags + ["-maca-device-only", "-S", "-emit-llvm", str(source), "-o", str(ir)], check=True)
    evidence = {"ir_sha256": digest(ir), "binary_sha256": digest(library), "source_sha256": digest(source),
                "target_functions": re.findall(r"^define[^\n]*?@([^ (]+)\(", ir.read_text(), re.M),
                "target_intrinsics": sorted(set(re.findall(r"@llvm\.mxc\.[\w.]+", ir.read_text())))}
    return ctypes.CDLL(str(library.resolve())), evidence, variants


def cpu_inputs(torch, case, seed):
    generator = torch.Generator().manual_seed(seed)
    cpu = {}
    for name, sig in case["inputs"].items():
        if sig["dtype"] == "int64":
            upper = case["inputs"]["table"]["shape"][0]
            cpu[name] = torch.randint(upper, sig["shape"], dtype=torch.int64, generator=generator)
        elif sig["dtype"] == "int8":
            cpu[name] = torch.randint(-128, 128, sig["shape"], dtype=torch.int8, generator=generator)
        else:
            cpu[name] = torch.randn(sig["shape"], generator=generator)
    return cpu


def measure_tile(torch, case, variants, library, flush, repeats, seed, fp64_reference=None,
                 additional_check=None):
    from c550_native_panel import COUNTERS
    from c550_source_candidates import quality, trace_pair
    from operator_pmu_control import sample_pmu
    from perf_modeler.c550_harness.operator_trace import extract_invocations

    cpu = cpu_inputs(torch, case, seed)
    gpu = {k: v.cuda() for k, v in cpu.items()}
    scope = {"torch": torch}
    exec(compile(case["code"], case["op"], "exec"), scope)
    fn = scope[case["op"]]
    eager = lambda: fn(**gpu)
    reference = eager()
    expected = fn(**cpu)
    double_inputs = {k: v.double() if v.is_floating_point() else v for k, v in cpu.items()}
    oracle = (fp64_reference(case["op"], fn, double_inputs) if fp64_reference
              else fn(**double_inputs).float())
    out = torch.empty(case["outputs"][0]["shape"], dtype=reference.dtype, device=reference.device)
    pointers = [v.data_ptr() for v in gpu.values()]
    pointers += [None] * (3 - len(pointers))
    pointers += [out.data_ptr(), torch.cuda.current_stream().cuda_stream]
    precision = case["precision"]
    operations = {"eager": eager}
    rows = {"eager": {"vs_cpu": quality(reference.cpu(), expected, precision), "output_stride": list(reference.stride())}}
    for name, (index, cfg, plan) in variants.items():
        entry = getattr(library, f"run_{index}")
        entry.argtypes = [ctypes.c_void_p] * 5
        entry.restype = ctypes.c_int

        def run(entry=entry):
            status = entry(*pointers)
            if status:
                raise RuntimeError(f"Native tile launch returned {status}")
        out.fill_(float("nan"))
        run()
        view = out.as_strided(out.shape, (1, out.shape[0])) if plan.get("transposed_output") else out
        value = view.cpu()
        rows[name] = {"native_tile": cfg, "plan": plan, "output_stride": list(view.stride()),
                      "vs_eager": quality(view, reference, precision), "vs_cpu": quality(value, expected, precision),
                      "vs_fp64": quality(value, oracle, precision)}
        if additional_check:
            rows[name].update(additional_check(case["op"], gpu, run, out))
        operations[name] = run
    markers, raw = trace_pair(operations, repeats)
    events = extract_invocations(raw, [tag for group in markers.values() for tag in group], include_cpu_stack=True)

    def clear_l2():
        flush.fill_(1)
        torch.cuda.synchronize()

    runtime = ctypes.CDLL("libmcruntime.so")
    for name, run in operations.items():
        # MCPTI's counter read can leave a runtime error on this host thread.
        # The native wrapper reports its own launch status via mcGetLastError.
        def replay(run=run):
            runtime.mcGetLastError()
            return run()

        rows[name]["invocations"] = [events[tag] for tag in markers[name]]
        rows[name]["pmu"] = sample_pmu(torch, replay, clear_l2, 3, metrics=COUNTERS)
    data = {"case_id": case["case_id"], "contract": case, "implementations": rows,
            "input_strides": {k: list(v.stride()) for k, v in gpu.items()}}
    if "ids" in cpu:
        data["observed_unique_ids"] = len(cpu["ids"].unique())
    return data


def main():
    from c550_native_epilogues import OPERATIONS, compile_plans, run_case
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "plans", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest, plans = (json.loads(path.read_bytes()) for path in (args.manifest, args.plans))
    by_id = {c["case_id"]: c["implementations"] for c in plans["cases"]}
    dense_cases = [c for c in manifest["cases"] if c["op"] in OPERATIONS]
    tile_cases = [c for c in manifest["cases"] if c["op"] not in OPERATIONS]
    panels, dense_compiler = {}, {}
    if dense_cases:
        (dense_lib, dense_compiler), panels = compile_plans({"cases": dense_cases}, plans)
    tile_lib, tile_compiler, tiles = compile_tiles(tile_cases, by_id)
    prop = torch.cuda.get_device_properties(0)
    result = {"device": prop.name, "uuid": str(prop.uuid), "torch": torch.__version__,
              "manifest_sha256": digest(args.manifest), "plans_sha256": digest(args.plans),
              "captured_at": datetime.now(timezone.utc).isoformat(), "cases": [],
              "compiler": {"native_panel": dense_compiler, "other_tiles": tile_compiler}}
    flush = torch.empty(32 * 1024**2, device="cuda", dtype=torch.uint8)
    with torch.inference_mode():
        for i, case in enumerate(manifest["cases"]):
            key, seed = case["case_id"], manifest["seed"] + i
            if key in panels:
                row = run_case(dense_lib, case, panels[key], seed, flush, args.repeats, include_cpu_stack=True)
                row["compiler_key"] = "native_panel"
            else:
                row = measure_tile(torch, case, tiles[key], tile_lib, flush, args.repeats, seed)
                row["compiler_key"] = "other_tiles"
            result["cases"].append(row)
            with gzip.open(args.out, "wt") as dest:
                json.dump(result, dest, separators=(",", ":"))
            print(key, flush=True)


if __name__ == "__main__":
    main()
