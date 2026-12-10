"""Controlled-histogram MoE Grouped GEMM benchmark on MetaX C550 (GPU 2)."""
import argparse
import ctypes
import gzip
import json
import math
from pathlib import Path
import random
import subprocess

import torch
import triton
from vllm_metax.model_executor.layers.quantization import _python_api_ops  # noqa: F401
from probe_trace_utils import profile, representative


def _build_histogram(experts: int, assignments: int, mode: str, rng: random.Random):
    counts = [0] * experts
    if mode == "distinct":
        for i in range(assignments):
            counts[i % experts] += 1
        return counts
    if mode == "uniform":
        # Random multinomial over all E experts -> realistic balanced load
        for _ in range(assignments):
            counts[rng.randrange(experts)] += 1
        return counts
    if mode.startswith("skew_"):
        # Concentrate assignments onto `k_hot` experts (first 4 get extra heavy weight, rest spread over k_hot)
        k_hot = min(experts, int(mode.split("_")[1]))
        hot_experts = list(range(k_hot))
        for idx in range(assignments):
            if idx < (assignments * 2) // 3 and k_hot >= 4:
                counts[hot_experts[idx % max(1, k_hot // 4)]] += 1
            else:
                counts[hot_experts[rng.randrange(k_hot)]] += 1
        return counts
    raise ValueError(mode)


def _pack_routes(counts, tokens, topk, row_block, seed):
    rng = random.Random(seed)
    pending = {e: c for e, c in enumerate(counts) if c > 0}
    flat = []
    if topk == 1:
        for e, c in pending.items():
            flat.extend([e] * c)
        rng.shuffle(flat)
    else:
        # Ensure each token receives distinct top-k experts when possible
        for _ in range(tokens):
            avail = sorted(pending, key=lambda e: (-pending[e], rng.random()))
            chosen = avail[:topk]
            if len(chosen) < topk or any(pending[e] <= 0 for e in chosen):
                # Fallback if extreme skew exceeds unique-per-token feasibility
                break
            for e in chosen:
                pending[e] -= 1
                if pending[e] == 0:
                    del pending[e]
            rng.shuffle(chosen)
            flat.extend(chosen)
        while len(flat) < tokens * topk:
            rem = [e for e, c in pending.items() for _ in range(c)]
            if not rem:
                break
            flat.extend(rem)
            pending.clear()
    assignments = len(flat)
    slots, blocks = [], []
    for e, cnt in enumerate(counts):
        if cnt <= 0:
            continue
        members = [i for i, owner in enumerate(flat) if owner == e]
        slots.extend(members)
        pad = (-len(members)) % row_block
        slots.extend([assignments] * pad)
        blocks.extend([e] * math.ceil(len(members) / row_block))
    padded = len(slots)
    capacity = padded
    return flat, slots, blocks, padded, capacity


def compile_simt(build_dir: Path):
    build_dir.mkdir(parents=True, exist_ok=True)
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    src = Path(__file__).with_name("c550_probe_moe_simt_98991.cu").resolve()
    so = (build_dir / "moe_simt_98991.so").resolve()
    subprocess.run(
        [
            "mxcc",
            f"-gcc-version={gcc}",
            "-x",
            "maca",
            "-O3",
            "-std=c++17",
            str(src),
            "-fPIC",
            "-shared",
            "-lmcruntime",
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.launch_routed_simt_decode_98991.argtypes = (
        [ctypes.c_int] * 3
        + [ctypes.c_void_p] * 7
        + [ctypes.c_int] * 6
        + [ctypes.c_bool, ctypes.c_void_p]
    )
    lib.launch_routed_simt_decode_98991.restype = ctypes.c_int
    return lib


def build_cases():
    cases = []
    # 1. Decode stage1 (m=1,2,4; topk=8; N=768, K=2048, E=128) & stage2 (m=8,16,32; topk=1; N=2048, K=384, E=128)
    for m in (1, 2, 4):
        for hist_mode in ("distinct", "skew_8" if m >= 2 else "skew_4"):
            if m == 1 and hist_mode != "distinct":
                continue
            cases.append(("decode_s1", m, 768, 2048, 128, 8, 16, False, hist_mode, "llm_inference", False))
    for m in (8, 16, 32):
        modes = ["distinct"]
        if m >= 16:
            modes.append("skew_8")
        if m >= 32:
            modes.append("skew_16")
        for hist_mode in modes:
            cases.append(("decode_s2", m, 2048, 384, 128, 1, 16, True, hist_mode, "llm_inference", False))

    # 2. Prefill stage1 & stage2 under uniform, moderate skew, and heavy skew
    # Note: mctlassEx switches threadblock BM from 16 to 32 once m*topk exceeds ~1500 (e.g. m=282 -> BM=32).
    for m, rb in ((56, 16), (142, 16), (282, 32)):
        for hist_mode in ("uniform", "skew_64", "skew_16"):
            cases.append(("prefill_s1", m, 768, 2048, 128, 8, rb, False, hist_mode, "llm_inference", False))
            cases.append(("prefill_s2", m * 8, 2048, 384, 128, 1, rb, True, hist_mode, "llm_inference", False))

    # 3. 3 unseen cross-domain grouped-GEMM geometries
    cases.append(("unseen_cd_1", 16, 1024, 1024, 32, 4, 16, False, "uniform", "recsys", True))
    cases.append(("unseen_cd_2", 64, 512, 1536, 64, 2, 16, True, "skew_16", "recsys", True))
    cases.append(("unseen_cd_3", 32, 2048, 1024, 16, 2, 16, False, "uniform", "aigc_dit", True))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    simt_lib = compile_simt(Path("build_98991"))
    stream = torch.cuda.current_stream().cuda_stream
    native_op = torch.ops.vllm.mctlassEx_fused_moe_bf16_gemm.default
    flush = torch.empty(64 * 1024 ** 2, dtype=torch.uint8, device="cuda")

    def prepare():
        flush.fill_(5)
        torch.cuda.synchronize()

    out_cases = []
    for idx, (tag, m, n, k, E, topk, rb, weighted, hist_mode, domain, is_unseen) in enumerate(build_cases()):
        rng = random.Random(98991 + idx * 31)
        assignments = m * topk
        counts = _build_histogram(E, assignments, hist_mode, rng)
        flat, slots, blocks, padded, cap = _pack_routes(counts, m, topk, rb, seed=98991 + idx)
        # Ensure capacity is multiple of rb and large enough for EM
        cap = max(cap, math.ceil(padded / rb) * rb)

        gen = torch.Generator(device="cuda").manual_seed(98991 + idx)
        x = (torch.randn((m, k), dtype=torch.float32, device="cuda", generator=gen) * 0.25).bfloat16()
        w = (torch.randn((E, n, k), dtype=torch.float32, device="cuda", generator=gen) * 0.25).bfloat16()
        weights = torch.full((m, topk), 1.0 / float(topk), dtype=torch.float32, device="cuda")
        out = torch.empty((m, topk, n), dtype=torch.bfloat16, device="cuda")

        t_slots = torch.tensor(slots + [assignments] * (cap - len(slots)), dtype=torch.int32, device="cuda")
        t_blocks = torch.tensor(blocks + [-1] * (math.ceil(cap / rb) - len(blocks)), dtype=torch.int32, device="cuda")
        t_padded = torch.tensor([padded], dtype=torch.int32, device="cuda")

        # Exact FP64 CPU oracle on active assignments
        host_x = x.cpu().double()
        host_w = w.cpu().double()
        oracle = torch.empty((assignments, n), dtype=torch.bfloat16)
        for e_id, cnt in enumerate(counts):
            if cnt <= 0:
                continue
            r_idxs = [i for i, ow in enumerate(flat) if ow == e_id]
            toks = [r // topk for r in r_idxs]
            vals = host_x[toks] @ host_w[e_id].T
            if weighted:
                vals *= (1.0 / float(topk))
            oracle[r_idxs] = vals.bfloat16()

        has_filter_arg = len(native_op._schema.arguments) >= 18

        def run_native():
            args_call = (
                m, n, k, E, cap, topk, x, w, out, None, None, None,
                weights, t_slots, t_blocks, t_padded, weighted,
            )
            if has_filter_arg:
                args_call = (*args_call, False)
            native_op(*args_call)

        methods = {"native": run_native}

        if tag.startswith("decode_"):
            for name, thr, sw, np_sw in [
                ("simt_b256_sw64_np4", 256, 64, 4),
                ("simt_b256_sw64_np2", 256, 64, 2),
                ("simt_b256_sw32_np2", 256, 32, 2),
                ("simt_b512_sw64_np2", 512, 64, 2),
            ]:
                def make_simt(thr_=thr, sw_=sw, np_=np_sw):
                    def run():
                        code = simt_lib.launch_routed_simt_decode_98991(
                            thr_, sw_, np_,
                            x.data_ptr(), w.data_ptr(), out.data_ptr(), weights.data_ptr(),
                            t_slots.data_ptr(), t_blocks.data_ptr(), t_padded.data_ptr(),
                            padded, n, k, assignments, topk, rb, bool(weighted), stream,
                        )
                        if code:
                            raise RuntimeError(f"moe simt launch error {code}")
                    return run
                methods[name] = make_simt()

        checks = {}
        for name, fn in methods.items():
            out.fill_(float("nan"))
            fn()
            torch.cuda.synchronize()
            got = out.view(assignments, n).cpu().float()
            ref_f = oracle.float()
            ok = bool(torch.allclose(got, ref_f, atol=2e-2, rtol=2e-2))
            max_abs = float((got - ref_f).abs().max().item())
            checks[name] = {"correct": ok, "max_abs_diff": round(max_abs, 6)}

        traces = profile(methods, 9, prepare=prepare)
        timings = {}
        for name, inv in traces.items():
            p50, samples, evs = representative(inv)
            timings[name] = {
                "median_us": round(p50, 3),
                "samples_us": samples,
                "events": evs,
                **checks[name],
            }

        e_act = sum(1 for c in counts if c > 0)
        simt_str = ""
        if len(timings) > 1:
            b_simt = min((k2 for k2 in timings if k2 != "native" and timings[k2]["correct"]), key=lambda k2: timings[k2]["median_us"], default=None)
            if b_simt:
                simt_str = f" | {b_simt}={timings[b_simt]['median_us']:6.2f}us"
        print(
            f"{tag:10s} m={m:4d} n={n:4d} k={k:4d} rb={rb:2d} {hist_mode:8s} E_act={e_act:3d} pad={padded:4d} | "
            f"native={timings['native']['median_us']:7.2f}us (ok={timings['native']['correct']}){simt_str}",
            flush=True,
        )
        out_cases.append({
            "case_id": f"{tag}_m{m}_n{n}_k{k}_{hist_mode}",
            "tag": tag,
            "m": m,
            "n": n,
            "k": k,
            "experts": E,
            "topk": topk,
            "row_block": rb,
            "weighted": weighted,
            "hist_mode": hist_mode,
            "domain": domain,
            "is_unseen": is_unseen,
            "histogram": counts,
            "active_experts": e_act,
            "padded_rows": padded,
            "max_expert_load": max(counts),
            "timings": timings,
        })

    payload = {
        "probe": "c550_moe_grouped_98991",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cases": out_cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"SAVED {args.out} cases={len(out_cases)}", flush=True)


if __name__ == "__main__":
    main()
