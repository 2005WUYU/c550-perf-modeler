"""Run prospective single-slice copies with independently varied source and destination pitches."""

import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl
from c550_source_candidates import compiler_record, trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


COUNTERS = (
    "global_load_requests",
    "global_store_requests",
    "l2_read_transactions",
    "l2_write_transactions",
    "dram_read_transactions",
    "dram_write_transactions",
    "inst_executed",
)


@triton.jit
def slice_copy(
    src,
    dst,
    slots,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    O0: tl.constexpr,
    O1: tl.constexpr,
    O2: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    LANES: tl.constexpr,
):
    lane = tl.arange(0, LANES)
    t = tl.program_id(2) * BT + lane // (BH * BD)
    h = tl.program_id(1) * BH + lane // BD % BH
    d = tl.program_id(0) * BD + lane % BD
    live = (lane < BT * BH * BD) & (t < T) & (h < H) & (d < D)
    index = tl.load(slots + t, live, other=0).to(tl.int64)
    datum = tl.load(src + t * S0 + h * S1 + d * S2, live, other=0.0)
    tl.store(dst + index * O0 + h * O1 + d * O2, datum, live)


def backed(fields):
    span = 1 + sum((n - 1) * s for n, s in zip(fields["shape"], fields["strides"]))
    raw = torch.full((span,), 7.0, dtype=torch.bfloat16, device="cuda")
    return raw, raw.as_strided(fields["shape"], fields["strides"])


def sample(case, dense_strategy, address_pattern):
    fields = case["contract"]["inputs"]
    dim = case["indexed_dim"]
    _, src = backed(fields["src"])
    back_a, a = backed(fields["dst"])
    back_b, b = backed(fields["dst"])
    gen = torch.Generator().manual_seed(30923)
    src.copy_(torch.randn(src.shape, generator=gen).bfloat16())
    t = src.shape[dim]
    if address_pattern == "contiguous":
        slots = torch.arange(3, 3 + t, device="cuda")
    else:
        slots = torch.randperm(a.shape[dim], generator=gen)[:t].contiguous().to("cuda")
    policy = case["selected"]["strategy"]

    def native():
        return a.index_copy_(dim, slots, src)

    def launch(strat):
        source = src.movedim(dim, 0)
        dest = b.movedim(dim, 0)
        sizes = [v for _, v in strat["tile_sizes"]]
        tiles = [sizes[dim]] + [v for i, v in enumerate(sizes) if i != dim]
        grid = tuple(reversed([triton.cdiv(n, s) for n, s in zip(source.shape, tiles)]))
        return slice_copy[grid](
            source,
            dest,
            slots,
            *source.shape,
            *source.stride(),
            *dest.stride(),
            *tiles,
            triton.next_power_of_2(tiles[0] * tiles[1] * tiles[2]),
            num_warps=strat["block_threads"] // 64,
            num_stages=strat["pipeline_stages"]
        )

    native()
    compiled = launch(policy)
    correct = bool(torch.equal(back_a, back_b)) and bool(torch.equal(b.index_select(dim, slots), src))
    routes = {"native": native, "selected": lambda: launch(policy)}
    same = (policy["tile_sizes"], policy["block_threads"], policy["pipeline_stages"]) == (
        dense_strategy["tile_sizes"],
        dense_strategy["block_threads"],
        dense_strategy["pipeline_stages"],
    )
    if not same:
        routes["matched_geometry"] = lambda: launch(dense_strategy)
    marks, trace = trace_pair(routes, 11)
    linked = extract_invocations(
        trace, [tag for tags in marks.values() for tag in tags], include_cpu_stack=True
    )
    impl = {}
    for name, call in routes.items():
        invs = [linked[v] for v in marks[name]]
        times = [sum(e["duration_us"] for e in inv) for inv in invs]

        def prepare():
            call()
            torch.cuda.synchronize()

        impl[name] = {
            "device_us": median(times),
            "samples_us": times,
            "events": invs,
            "pmu": sample_pmu(
                torch,
                call,
                prepare,
                3,
                metrics=COUNTERS,
            ),
        }
    return {
        "case_id": case["id"],
        "address_pattern": address_pattern,
        "correct": correct,
        "equal_dense_geometry": same,
        "indices": slots.cpu().tolist(),
        "implementations": impl,
        "compiler": compiler_record(compiled),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plans", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    cases = json.loads(args.plans.read_text())["cases"]
    dense = {c["shape_group"]: c["selected"]["strategy"] for c in cases if c["layout"] == "dense"}
    raw = {
        "time": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "cases": [],
    }
    for c in cases:
        for address_pattern in ("contiguous", "scattered"):
            result = sample(c, dense[c["shape_group"]], address_pattern)
            raw["cases"].append(result)
            args.output.write_bytes(gzip.compress(json.dumps(raw, separators=(",", ":")).encode()))
            print(result["case_id"], address_pattern, result["correct"], flush=True)
