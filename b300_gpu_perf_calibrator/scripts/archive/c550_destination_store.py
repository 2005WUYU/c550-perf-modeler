"""Profile direct stores and the identical kernels with an explicit temporary."""

import ctypes
import gzip
import json
from pathlib import Path
from statistics import median
import torch
import triton
import triton.language as tl
from vllm import _custom_ops
from c550_source_candidates import trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


@triton.jit
def product(
    a,
    b,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    i = tl.arange(0, BM)
    j = tl.arange(0, BN)
    r = tl.program_id(0) * TM + i
    c = tl.program_id(1) * TN + j
    ptr = r[:, None] * N + c[None, :]
    mask = (r[:, None] < M) & (c[None, :] < N) & (i[:, None] < TM) & (j[None, :] < TN)
    tl.store(out + ptr, tl.load(a + ptr, mask, other=0) * tl.load(b + ptr, mask, other=0), mask)


@triton.jit
def project(
    a,
    b,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
):
    r = tl.program_id(0) * TM + tl.arange(0, TM)
    c = tl.program_id(1) * TN + tl.arange(0, TN)
    depth = tl.arange(0, TK)
    value = tl.full((TM, TN), 0, tl.float32)
    for begin in range(0, K, TK):
        k = begin + depth
        left = tl.load(a + r[:, None] * K + k[None, :], (r[:, None] < M) & (k[None, :] < K), 0.0)
        right = tl.load(b + k[:, None] * N + c[None, :], (k[:, None] < K) & (c[None, :] < N), 0.0)
        value = tl.dot(left, right, value)
    tl.store(out + r[:, None] * N + c[None, :], value, (r[:, None] < M) & (c[None, :] < N))


def measure(case, launch):
    kind = case["id"]
    c = case["contract"]
    v = {
        name: torch.randn(s["shape"], device="cuda", dtype=torch.bfloat16) for name, s in c["inputs"].items()
    }
    out = v["out"]
    temp = torch.empty_like(out)
    m, n = out.shape
    s = case["selected"]["strategy"]
    t = dict(s["tile_sizes"])
    kw = {
        "num_warps": s["block_threads"] // torch.cuda.get_device_properties(0).warp_size,
        "num_stages": s["pipeline_stages"],
    }
    if kind in {"channel_gate", "sum_heads"}:
        x = v["x"]
        reduce = kind == "sum_heads"

        def compute(target):
            code = launch(
                reduce,
                x.data_ptr(),
                target.data_ptr(),
                m,
                n,
                x.shape[1] if reduce else 1,
                t[f"P0_{m}"],
                t[("P2_" if reduce else "P1_") + str(n)],
                s["block_threads"],
                s["vector_width_bytes"],
                torch.cuda.current_stream().cuda_stream,
            )
            if code:
                raise RuntimeError(f"MACA launch {code}")

        if reduce:

            def native():
                torch.ops._moe_C.moe_sum(x, out)

            expected = x.cpu().float().sum(1).bfloat16().cuda()
        else:

            def native():
                torch.ops._C.silu_and_mul(out, x)

            g, u = x.cpu().chunk(2, -1)
            expected = (torch.nn.functional.silu(g.float()).bfloat16() * u).cuda()
    else:
        a, b = v["a"], v["b"]
        if kind == "element_product":
            tm, tn = t[f"P0_{m}"], t[f"P1_{n}"]

            def compute(target):
                product[(triton.cdiv(m, tm), triton.cdiv(n, tn))](
                    a, b, target, m, n, tm, tn, triton.next_power_of_2(tm), triton.next_power_of_2(tn), **kw
                )

            def native():
                torch.mul(a, b, out=out)

            expected = (a.cpu().float() * b.cpu().float()).bfloat16().cuda()
        else:
            k = a.shape[1]
            tm, tn, tk = t[f"M0_{m}"], t[f"N1_{n}"], t[f"K2_{k}"]

            def compute(target):
                project[(triton.cdiv(m, tm), triton.cdiv(n, tn))](a, b, target, m, n, k, tm, tn, tk, **kw)

            def native():
                torch.mm(a, b, out=out)

            expected = (a.cpu().double() @ b.cpu().double()).bfloat16().cuda()

    def materialized():
        compute(temp)
        out.copy_(temp)

    methods = {"direct_store": lambda: compute(out), "materialized": materialized, "native": native}
    markers, events = trace_pair(methods, 11)
    inv = extract_invocations(events, [m for ls in markers.values() for m in ls])
    metrics = {}
    for name, fn in methods.items():
        fn()
        try:
            torch.testing.assert_close(out, expected)
            ok = True
        except AssertionError:
            ok = False
        calls = [inv[m] for m in markers[name]]
        metrics[name] = {
            "us": median(sum(e["duration_us"] for e in call) for call in calls),
            "invocations": calls,
            "torch_default_vs_cpu": ok,
            "max_abs": (out.float() - expected.float()).abs().max().item(),
            "pmu": sample_pmu(
                torch,
                fn,
                lambda: (fn(), torch.cuda.synchronize()),
                2,
                ("global_store_requests", "dram_read_transactions"),
            ),
        }
    return metrics


def main():
    lib = ctypes.CDLL(str(Path("expert.so").resolve()))
    launch = lib.launch
    p, i = ctypes.c_void_p, ctypes.c_int
    launch.argtypes = [i, p, p, i, i, i, i, i, i, i, p]
    launch.restype = i
    torch.manual_seed(98913)
    cases = {}
    for case in json.load(gzip.open("plans.json.gz"))["cases"]:
        try:
            cases[case["id"]] = measure(case, launch)
        except RuntimeError as e:
            cases[case["id"]] = {"error": str(e)}
        with gzip.open("results.json.gz", "wt") as f:
            json.dump(cases, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
