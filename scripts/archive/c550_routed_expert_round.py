"""Profile the three pre-priced pack/dot schedules and the registered vLLM operator on identical data."""

import ctypes
import gzip
import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from vllm import _custom_ops  # noqa: F401 - loads the registered _moe_C operators
from c550_vllm_grouped_routes import (
    group_projection,
)  # also registers the vLLM BF16 expert kernel
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative


@triton.jit
def count_routes(owners, counts, A: tl.constexpr, V: tl.constexpr):
    e = tl.program_id(0)
    lane = tl.arange(0, V)
    count = 0
    for segment in range(tl.cdiv(A, V)):
        i = segment * V + lane
        group = tl.load(owners + i, i < A, -1)
        count += tl.sum((group == e).to(tl.int32), 0)
    tl.store(counts + e, count)


@triton.jit
def scatter_routes(
    owners,
    counts,
    slots,
    blocks,
    padded,
    A: tl.constexpr,
    E: tl.constexpr,
    B: tl.constexpr,
    V: tl.constexpr,
    EV: tl.constexpr,
):
    e = tl.program_id(0)
    groups = tl.arange(0, EV)
    population = tl.load(counts + groups, groups < E, 0)
    limits = tl.cdiv(population, B) * B
    start = tl.sum(tl.where(groups < e, limits, 0), 0)
    count = tl.load(counts + e)
    capacity = tl.cdiv(count, B) * B
    lane = tl.arange(0, V)
    seen = 0
    for segment in range(tl.cdiv(A, V)):
        i = segment * V + lane
        member = tl.load(owners + i, i < A, -1) == e
        rank = tl.cumsum(member.to(tl.int32), 0)
        tl.store(slots + start + seen + rank - 1, i, member)
        seen += tl.sum(member.to(tl.int32), 0)
    tail = tl.arange(0, B)
    tl.store(slots + start + count + tail, A, count + tail < capacity)
    for offset in range(tl.cdiv(tl.cdiv(A, B), V)):
        idx = offset * V + lane
        tl.store(blocks + start // B + idx, e, idx < capacity // B)
    if e == E - 1:
        tl.store(padded, start + capacity)


def capture(case, exact_library=None):
    t, e, r, k, n = case["shapes"]
    b = case["row_block"]
    a = t * r
    cap = a + e * (b - 1)
    weighted = case["weighted"]
    torch.manual_seed(case["seed"])
    owners = case["owners"]
    ids = torch.tensor(owners, device="cuda", dtype=torch.int32).reshape(t, r)
    counts = torch.empty(e, device="cuda", dtype=torch.int32)
    slots = torch.empty(cap, device="cuda", dtype=torch.int32)
    blocks = torch.empty(triton.cdiv(cap, b), device="cuda", dtype=torch.int32)
    padded = torch.empty(1, device="cuda", dtype=torch.int32)
    checks, methods = {}, {}
    configs = case["prediction"]["routed_experts"]["candidates"]
    if case["op"] == "align":

        def native():
            torch.ops._moe_C.moe_align_block_size(
                ids, e, b, slots, blocks, padded, None
            )

        def make(config):
            width = config["width"]

            def run():
                count_routes[(e,)](ids, counts, a, width, num_warps=1, num_stages=1)
                scatter_routes[(e,)](
                    ids,
                    counts,
                    slots,
                    blocks,
                    padded,
                    a,
                    e,
                    b,
                    width,
                    triton.next_power_of_2(e),
                    num_warps=1,
                    num_stages=1,
                )

            return run

        def check():
            limit = int(padded.cpu().item())
            host_slots = slots.cpu().tolist()[:limit]
            host_blocks = blocks.cpu().tolist()[: triton.cdiv(limit, b)]
            actual = sorted(i for i in host_slots if 0 <= i < a)
            complete = actual == list(range(a))
            expected = sum(triton.cdiv(owners.count(ex), b) * b for ex in range(e))
            groups_ok = all(
                v == a or 0 <= v < a and owners[v] == host_blocks[i // b]
                for i, v in enumerate(host_slots)
            )
            # The contract permits permutations of a single expert's slots and slack after 'padded'.
            return dict(
                correct=complete
                and limit == expected
                and groups_ok
                and len(host_slots) == expected,
                padded=limit,
                expected_padded=expected,
                assignment_permutation_exact=complete,
                experts_match=groups_ok,
            )

        def invalidate():
            slots.fill_(-9)
            blocks.fill_(-9)
            padded.fill_(-1)
    else:
        for key, tensor in (("slots", slots), ("blocks", blocks), ("padded", padded)):
            tensor.copy_(
                torch.tensor(
                    case["contract"]["inputs"][key]["sample_indices"], dtype=torch.int32
                )
            )
        m = a if weighted else t
        topk = 1 if weighted else r
        x = torch.randint(-3, 4, (m, k), device="cuda").bfloat16()
        w = torch.randint(-3, 4, (e, n, k), device="cuda").bfloat16()
        weights = torch.randint(1, 9, (t, r), device="cuda").float() / 16
        out = torch.empty(t, r, n, device="cuda", dtype=torch.bfloat16)

        def native():
            torch.ops.vllm.mctlassEx_fused_moe_bf16_gemm(
                m,
                n,
                k,
                e,
                cap,
                topk,
                x,
                w,
                out,
                None,
                None,
                None,
                weights,
                slots,
                blocks,
                padded,
                weighted,
                False,
            )

        def make(config):
            if config.get("arithmetic") == "exact_wave_fma32":
                fn = exact_library.evaluate
                fn.argtypes = (
                    [ctypes.c_void_p] * 7
                    + [ctypes.c_int] * 5
                    + [ctypes.c_bool, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
                )
                fn.restype = ctypes.c_int
                pointers = [
                    v.data_ptr() for v in (x, w, out, weights, slots, blocks, padded)
                ]
                stream = torch.cuda.current_stream().cuda_stream

                def run_exact():
                    code = fn(
                        *pointers,
                        a,
                        topk,
                        n,
                        k,
                        b,
                        weighted,
                        config["warps"],
                        cap,
                        stream,
                    )
                    if code:
                        raise RuntimeError(f"MACA routed FP32 FMA launch {code}")

                return run_exact
            bn, bk = config["block_n"], config["block_k"]

            def run():
                group_projection[(triton.cdiv(cap, b), triton.cdiv(n, bn))](
                    x,
                    w,
                    out,
                    weights,
                    slots,
                    blocks,
                    padded,
                    n,
                    k,
                    a,
                    topk,
                    b,
                    bn,
                    bk,
                    weighted,
                    num_warps=config["warps"],
                    num_stages=config["stages"],
                )

            return run

        oracle = torch.empty(a, n, dtype=torch.bfloat16)
        host_x, host_w, host_rw = (
            x.cpu().double(),
            w.cpu().double(),
            weights.cpu().double().flatten(),
        )
        for ex in range(e):
            take = [i for i, v in enumerate(owners) if v == ex]
            values = host_x[[i // topk for i in take]] @ host_w[ex].T
            if weighted:
                values *= host_rw[take, None]
            oracle[take] = values.bfloat16()

        def check():
            values = out.cpu().reshape(a, n)
            bad = values != oracle
            finite = values.isfinite()
            return dict(
                correct=torch.equal(values, oracle),
                elements=a * n,
                differing=int(bad.sum()),
                nonfinite=int((~finite).sum()),
                differing_zero_oracle=int((bad & (oracle == 0)).sum()),
                max_abs=float((oracle.float() - values.float()).abs().max()),
            )

        def invalidate():
            out.fill_(float("nan"))

    methods.update((c["name"], make(c)) for c in configs)
    methods["native"] = native
    for name, fn in methods.items():
        invalidate()
        fn()
        torch.cuda.synchronize()
        checks[name] = check()
    prepare = None
    if exact_library is not None:
        flush = torch.empty(64 * 1024**2, dtype=torch.uint8, device="cuda")

        def prepare():
            flush.fill_(17)
            torch.cuda.synchronize()

    runs = profile(methods, 11, prepare=prepare)
    physical = {}
    for name, inv in runs.items():
        p50, samples, events = representative(inv)
        pmu = sample_pmu(
            torch,
            methods[name],
            prepare or (lambda: None),
            2,
            ("global_load_requests", "l2_read_transactions", "global_store_requests"),
        )
        physical[name] = dict(
            median_us=p50, samples_us=samples, events=events, pmu=pmu, **checks[name]
        )
    return dict(case_id=case["case_id"], paths=physical)


if __name__ == "__main__":
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "The experiment should have only the allocated device visible"
        )
    report = dict(
        device=str(torch.cuda.get_device_properties(0)),
        torch=torch.__version__,
        triton=triton.__version__,
        cases=[],
    )
    for case in json.load(gzip.open(sys.argv[1]))["cases"]:
        library = (
            ctypes.CDLL(str(Path("exact.so").resolve()))
            if case.get("exact_lattice")
            else None
        )
        row = capture(case, library)
        report["cases"].append(row)
        with gzip.open(sys.argv[2], "wt") as f:
            json.dump(report, f, separators=(",", ":"))
        print(
            row["case_id"],
            {n: (r["median_us"], r["correct"]) for n, r in row["paths"].items()},
            flush=True,
        )
