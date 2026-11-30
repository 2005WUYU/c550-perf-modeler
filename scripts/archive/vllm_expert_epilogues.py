"""Materialize source-selected MoE epilogues and profile against the installed vLLM kernels."""

import ctypes
import gzip
import json
import sys
from pathlib import Path
from statistics import median

import torch
from vllm import _custom_ops
from c550_source_candidates import trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


def tensor(spec):
    shape, stride, offset = spec["shape"], spec["strides"], spec["offset_elements"]
    capacity = offset + 1 + sum((d - 1) * s for d, s in zip(shape, stride))
    return torch.empty(capacity, device="cuda", dtype=torch.bfloat16).as_strided(shape, stride, offset)


def run_case(item, launch):
    contract = item["contract"]
    x, out = (tensor(contract["inputs"][s]) for s in ("x", "out"))
    x.normal_()
    tmp = torch.empty_like(out)
    rows, cols = out.shape
    summing = item["op"] == "_moe_C::moe_sum"
    routes = x.shape[1] if summing else 1
    strategy = item["selected"]["strategy"]
    tiles = dict(strategy["tile_sizes"])
    tile_rows = tiles["P0_" + str(rows)]
    col_axis = ("P2_" if summing else "P1_") + str(cols)
    tile_cols = tiles[col_axis]
    stream = torch.cuda.current_stream().cuda_stream

    def compute(dest):
        err = launch(
            summing,
            x.data_ptr(),
            dest.data_ptr(),
            rows,
            cols,
            routes,
            tile_rows,
            tile_cols,
            strategy["block_threads"],
            strategy["vector_width_bytes"],
            stream,
        )
        if err:
            raise RuntimeError(f"MACA launch {err}")

    def selected():
        compute(tmp)
        out.copy_(tmp)

    def direct_store():
        compute(out)

    if summing:

        def native():
            torch.ops._moe_C.moe_sum(x, out)

        ref = x.float().sum(1).bfloat16()
    else:

        def native():
            torch.ops._C.silu_and_mul(out, x)

        g, u = x.chunk(2, -1)
        ref = torch.nn.functional.silu(g.float()).bfloat16() * u
    ops = {"native": native, "selected": selected, "direct_store": direct_store}
    markers, events = trace_pair(ops, 9)
    samples = extract_invocations(events, [m for seq in markers.values() for m in seq])
    results = {}
    for name, fn in ops.items():
        fn()
        delta = (out.float() - ref.float()).abs()
        calls = [samples[m] for m in markers[name]]
        pmu = sample_pmu(
            torch,
            fn,
            lambda: (fn(), torch.cuda.synchronize()),
            2,
            ("global_store_requests", "l2_read_transactions", "dram_read_transactions"),
        )
        results[name] = {
            "us": median(sum(e["duration_us"] for e in call) for call in calls),
            "activities": calls,
            "pmu": pmu,
            "different": torch.count_nonzero(delta).item(),
            "max_abs": delta.max().item(),
            "pytorch_default": torch.allclose(out, ref, rtol=0.016, atol=1.0e-5),
        }
    return results


def main():
    plans, output = map(Path, sys.argv[1:])
    records = json.load(gzip.open(plans))["forecasts"]
    lib = ctypes.CDLL(str(Path("expert.so").resolve()))
    launch = lib.launch
    i, p = ctypes.c_int, ctypes.c_void_p
    launch.argtypes = [i, p, p, i, i, i, i, i, i, i, p]
    launch.restype = i
    scenarios, results = {}, {}
    torch.manual_seed(98908)
    for key, item in records.items():
        if item.get("device_body_us") is None:
            continue
        contract = json.dumps([item["contract"], item["selected"]["strategy"]], sort_keys=True)
        if contract not in scenarios:
            scenarios[contract] = run_case(item, launch)
        results[key] = {"op": item["op"], "P_us": item["device_body_us"], "profiles": scenarios[contract]}
        with gzip.open(output, "wt") as f:
            json.dump(results, f, separators=(",", ":"))
    print(len(results), len(scenarios), flush=True)


if __name__ == "__main__":
    main()
