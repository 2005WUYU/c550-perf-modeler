"""Realize prospective register and materialized epilogue choices on identical BF16 buffers."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import torch
from c550_native_panel import COUNTERS, compile_library, instantiation, launcher
from c550_source_candidates import quality, trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


OPERATIONS = {"rectified_projection": 1, "scaled_projection": 2, "channel_projection": 3,
              "row_centered_projection": 4}


def post_launch(lib, index, tmp, channel, out, grid, stream):
    entry = getattr(lib, f"post_{index}")
    entry.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    entry.restype = ctypes.c_int
    params = (tmp.data_ptr(), channel.data_ptr() if channel is not None else None,
              out.data_ptr(), out.shape[1], out.numel(), grid, stream)

    def run():
        status = entry(*params)
        if status:
            raise RuntimeError(f"MACA epilogue launch returned {status}")
    return run


def append_index(values, item):
    if item not in values:
        values.append(item)
    return values.index(item)


def compile_plans(manifest, plans):
    by_id = {p["case_id"]: p["implementations"] for p in plans["cases"]}
    panels, posts, configurations = [], [], {}
    for case in manifest["cases"]:
        operation = OPERATIONS[case["op"]]
        m, k = case["inputs"]["x"]["shape"]
        n = case["inputs"]["weight"]["shape"][0]
        variants = {}
        for name, plan in by_id[case["case_id"]].items():
            strategy = plan["strategy"]
            base = instantiation(strategy)
            edges = [policy for _, policy in strategy["edge_residences"]]
            shared = "smem_tile" in edges
            fused = "register_retain" in edges or shared
            if not fused and "materialize_global" not in edges:
                raise ValueError(f"Unsupported epilogue placement {edges}")
            config = base[:8] + (operation if fused else 0, m, n, k, int(shared),
                                 int(strategy["wave_role_mode"] == "pingpong_wave_group"))
            panel = append_index(panels, config)
            epilogue = None
            if not fused:
                threads = strategy["block_threads"]
                elems = min(4, max(1, strategy["vector_width_bytes"] // 2))
                epilogue = append_index(posts, (operation, threads, elems))
            variants[name] = (panel, epilogue, config, plan)
        configurations[case["case_id"]] = variants
    return compile_library(panels, posts), configurations


def run_case(lib, case, variants, seed, flush, repeats, *, include_cpu_stack=False):
    generator = torch.Generator().manual_seed(seed)
    cpu = {key: torch.randn(spec["shape"], generator=generator).bfloat16()
           for key, spec in case["inputs"].items()}
    gpu = {key: value.cuda() for key, value in cpu.items()}
    x, weight, channel = gpu["x"], gpu["weight"], gpu.get("channel", gpu.get("row"))
    scope = {"torch": torch}
    exec(compile(case["code"], case["op"], "exec"), scope)
    source = scope[case["op"]]

    def eager():
        return source(**gpu)

    reference = eager()
    cpu_result = source(**cpu)
    rounded = (cpu["x"].double() @ cpu["weight"].double().T).bfloat16()
    if case["op"] == "scaled_projection":
        oracle = (rounded.double() * 0.5).bfloat16()
    elif case["op"] == "channel_projection":
        oracle = (rounded.double() + cpu["channel"].double()).bfloat16()
    elif case["op"] == "row_centered_projection":
        oracle = (rounded.double() - cpu["row"].double()).bfloat16().relu()
    else:
        oracle = rounded.relu()
    stream = torch.cuda.current_stream().cuda_stream
    operations = {"eager": eager}
    rows = {"eager": {"vs_cpu": quality(reference.cpu(), cpu_result, case["precision"])}}
    out = torch.empty_like(reference)
    tmp = torch.empty_like(reference)
    for name, (panel, epilogue, config, plan) in variants.items():
        fused = epilogue is None
        gemm = launcher(lib, panel, x, weight, out if fused else tmp, stream,
                        channel=channel if fused and config[8] in (3, 4) else None)
        calls = [gemm]
        if not fused:
            grid = plan["stage_ctas"][-1]
            calls.append(post_launch(lib, epilogue, tmp, channel, out, grid, stream))

        def run(calls=calls):
            for fn in calls:
                fn()
        out.fill_(float("nan"))
        run()
        result = out.cpu()
        rows[name] = {"plan": plan, "configuration": config,
                      "placement": plan["strategy"]["edge_residences"][0][1],
                      "vs_eager": quality(out, reference, case["precision"]),
                      "vs_cpu": quality(result, cpu_result, case["precision"]),
                      "vs_fp64_with_intermediate_rounding": quality(result, oracle, case["precision"])}
        operations[name] = run
    markers, raw = trace_pair(operations, repeats)
    events = extract_invocations(raw, [tag for group in markers.values() for tag in group],
                                 include_cpu_stack=include_cpu_stack)

    def clear_l2():
        flush.fill_(1)
        torch.cuda.synchronize()

    for name, run in operations.items():
        rows[name]["invocations"] = [events[tag] for tag in markers[name]]
        rows[name]["pmu"] = sample_pmu(torch, run, clear_l2, 3, metrics=COUNTERS)
    return {"case_id": case["case_id"], "contract": case, "implementations": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "plans", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads(args.manifest.read_bytes())
    plans = json.loads(args.plans.read_bytes())
    (lib, compiler), variants = compile_plans(manifest, plans)
    prop = torch.cuda.get_device_properties(0)
    data = {"device": prop.name, "uuid": str(prop.uuid), "torch": torch.__version__, "compiler": compiler,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "plans_sha256": hashlib.sha256(args.plans.read_bytes()).hexdigest(), "cases": []}
    flush = torch.empty(32 * 1024**2, device="cuda", dtype=torch.uint8)
    for index, case in enumerate(manifest["cases"]):
        data["cases"].append(run_case(lib, case, variants[case["case_id"]], manifest["seed"] + index,
                                      flush, args.repeats))
        print(case["case_id"], flush=True)
        with gzip.open(args.out, "wt") as stream:
            json.dump(data, stream, separators=(",", ":"))


if __name__ == "__main__":
    main()
