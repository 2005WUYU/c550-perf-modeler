"""Replay captured BF16 grouped-expert ABIs using identical synthetic rows and real route counts."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median
import random

import torch
import triton
import triton.language as tl
from vllm_metax.model_executor.layers.quantization import _python_api_ops  # registers the native vLLM operator
from c550_source_candidates import trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


@triton.jit
def group_projection(x, w, out, weights, token_ids, experts, padded, N: tl.constexpr, K: tl.constexpr,
                     ASSIGNMENTS: tl.constexpr, TOPK: tl.constexpr, BM: tl.constexpr,
                     BN: tl.constexpr, BK: tl.constexpr, WEIGHTED: tl.constexpr):
    block = tl.program_id(0)
    if block * BM >= tl.load(padded):
        return
    expert = tl.load(experts + block)
    routes = tl.load(token_ids + block * BM + tl.arange(0, BM))
    valid = routes < ASSIGNMENTS
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    result = tl.full((BM, BN), 0, tl.float32)
    for it in range(tl.cdiv(K, BK)):
        indices = it * BK + ks
        a = tl.load(x + (routes // TOPK)[:, None] * K + indices[None, :],
                    mask=valid[:, None] & (indices[None, :] < K), other=0.)
        b = tl.load(w + (expert * N + cols)[None, :] * K + indices[:, None],
                    mask=(cols[None, :] < N) & (indices[:, None] < K), other=0.)
        result += tl.dot(a, b)
    if WEIGHTED:
        values = tl.load(weights + routes, mask=valid, other=0.)
        result *= values[:, None]
    tl.store(out + routes[:, None] * N + cols[None, :], result, mask=valid[:, None] & (cols[None, :] < N))


def synthetic_routes(counts, tokens, routes_per_token, block, capacity, seed):
    # A token's top-k entries must be distinct. Choose the experts with largest
    # unassigned degree, randomize ties, then shuffle tokens and within-token slots.
    rng = random.Random(seed)
    pending = {int(e): v for e, v in counts.items()}
    choices = []
    for _ in range(tokens):
        ids = sorted(pending, key=lambda e: (-pending[e], rng.random()))[:routes_per_token]
        if any(pending[e] <= 0 for e in ids):
            raise ValueError("Expert histogram cannot form distinct top-k tokens")
        for e in ids:
            pending[e] -= 1
        rng.shuffle(ids)
        choices.append(ids)
    rng.shuffle(choices)
    flat = [e for token in choices for e in token]
    assignments = len(flat)
    slots, expert_blocks = [], []
    for e in sorted(map(int, counts)):
        members = [i for i, owner in enumerate(flat) if owner == e]
        slots.extend(members)
        slots.extend([assignments] * (-len(members) % block))
        expert_blocks.extend([e] * triton.cdiv(len(members), block))
    padded = len(slots)
    slots.extend([assignments] * (capacity - padded))
    expert_blocks.extend([-1] * (triton.cdiv(capacity, block) - len(expert_blocks)))
    return flat, slots, expert_blocks, padded


def make_matrices(contract):
    def size(t):
        return 1 + t["offset"] + sum((n-1)*s for n,s in zip(t["shape"], t["stride"]))
    specs = [contract[k] for k in ("a", "b", "c")]
    stores = {}
    for t in specs:
        alias = t["alias"]
        if alias not in stores:
            stores[alias] = torch.empty(max(size(u) for u in specs if u["alias"] == alias),
                                         device="cuda", dtype=torch.bfloat16)
    return [stores[t["alias"]].as_strided(t["shape"], t["stride"], t["offset"]) for t in specs]


def closest_trace(calls):
    samples = [sum(e["duration_us"] for e in c) for c in calls]
    p50 = median(samples)
    idx = min(range(len(samples)), key=lambda i: abs(samples[i]-p50))
    return {"p50_us": p50, "samples_us": samples, "representative": calls[idx]}


def capture(case, seed):
    config, contract = case["selected"], case["contract"]
    m, n, k, experts, capacity, topk = contract["operator_scalars"]
    tokens, per_token = contract["weights"]["shape"]
    flat, slots, blocks, padded = synthetic_routes(case["histogram"], tokens, per_token, config["block_m"], capacity, seed)
    ids, block_ids, limit = [torch.tensor(v, device="cuda", dtype=torch.int32) for v in (slots, blocks, [padded])]
    x, w, out = make_matrices(contract)
    torch.manual_seed(seed)
    # With integer BF16 operands the FP32 dot has an exact integral result.
    # Equal powers-of-two route weights preserve this property before the final BF16 rounding.
    torch.manual_seed(seed)
    x.random_(-2, 3)
    w.random_(-2, 3)
    weights = torch.full((tokens, per_token), 1 / per_token, device="cuda", dtype=torch.float32)
    native_op = torch.ops.vllm.mctlassEx_fused_moe_bf16_gemm.default

    def native():
        native_op(m, n, k, experts, capacity, topk, x, w, out, None, None, None, weights, ids, block_ids,
                  limit, case["mul_routed_weight"], contract["filter_expert"])

    def candidate():
        group_projection[(triton.cdiv(capacity, config["block_m"]), triton.cdiv(n, config["block_n"]))](
            x, w, out, weights, ids, block_ids, limit, n, k, len(flat), topk, config["block_m"],
            config["block_n"], config["block_k"], case["mul_routed_weight"], num_warps=config["warps"], num_stages=1)

    native()
    reference = out.clone()
    out.fill_(float("nan"))
    candidate()
    equal = (out == reference).sum().item()
    # Every exponent and mantissa of these small integer products and sums
    # fits in FP64. Compute all output elements with independent CPU GEMMs.
    host_x = x.cpu().double()
    oracle = torch.empty(len(flat), n, dtype=torch.bfloat16)
    for expert in sorted(map(int, case["histogram"])):
        route_indices = [i for i, owner in enumerate(flat) if owner == expert]
        tokens_i = [route // topk for route in route_indices]
        values = host_x[tokens_i] @ w[expert].cpu().double().T
        if case["mul_routed_weight"]:
            values *= 1 / per_token
        oracle[route_indices] = values.bfloat16()
    centers = {}
    for label, values in (("native", reference), ("candidate", out)):
        seen = values.view(-1, n).cpu()
        error = (seen.float() - oracle.float()).abs()
        # BF16 PyTorch defaults are an independent diagnostic. The captured
        # precision contract did not name an application tolerance.
        outside = error > 1e-5 + 0.016 * oracle.float().abs()
        centers[label] = {"oracle_elements": oracle.numel(), "differing": int((seen != oracle).sum()),
                          "nonfinite": int((~seen.isfinite()).sum()), "max_abs": float(error.max()),
                          "outside_torch_default": int(outside.sum())}
    methods = {"native": native, "candidate": candidate}
    markers, events = trace_pair(methods, 7)
    traces = extract_invocations(events, [mark for group in markers.values() for mark in group])
    flush = torch.empty(64 * 1024**2, dtype=torch.uint8, device="cuda")
    def cold():
        flush.fill_(7)
        torch.cuda.synchronize()
    profiles = {}
    for name, run in methods.items():
        pmu = sample_pmu(torch, run, cold, 2, ("dram_read_transactions", "l2_read_transactions", "global_store_requests"))
        profiles[name] = {**closest_trace([traces[mark] for mark in markers[name]]), "cold_pmu": pmu}
    return {"marker": case["marker"], "id": case["id"], "profiles": profiles, "checks": centers,
            "candidate_elements_equal_to_native": equal, "output_elements": out.numel(),
            "synthetic_routing_flat": flat, "padded_count": padded}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    plan = json.loads(args.plan.read_bytes())
    report = {"torch": torch.__version__, "triton": triton.__version__,
              "device_uuid": str(torch.cuda.get_device_properties(0).uuid), "cases": []}
    for i, case in enumerate(plan["cases"]):
        row = capture(case, 98909 + i // 2)
        report["cases"].append(row)
        with gzip.open(args.output, "wt") as f:
            json.dump(report, f, separators=(",", ":"))
        print(i + 1, row["marker"], {k:v["p50_us"] for k,v in row["profiles"].items()}, row["checks"], flush=True)
