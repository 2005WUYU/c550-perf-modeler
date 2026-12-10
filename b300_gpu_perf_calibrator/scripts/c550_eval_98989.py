"""Evaluate Round 98989 on MetaX C550: HBM active-CU probe, small-M GEMM, RoPE, ArgMax, RMS/SiLU/MoESum, packed TopK."""

import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import socket
import subprocess
import tempfile

from c550_eval_98987 import (
    allocate_strided,
    check_close,
    eval_moe_sum,
    eval_rms_norm,
    eval_silu_and_mul,
    invoke_native_rms,
    invoke_native_topk,
    resolve_native_ops,
)
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative


def compile_eval_lib(build_dir: Path):
    build_dir.mkdir(parents=True, exist_ok=True)
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    src989 = Path(__file__).with_name("c550_eval_98989.cu").resolve()
    src987 = Path(__file__).with_name("c550_fused_micro_98987.cu").resolve()
    so = (build_dir / "eval98989.so").resolve()
    subprocess.run(
        [
            "mxcc",
            f"-gcc-version={gcc}",
            "-x",
            "maca",
            "-O3",
            "-std=c++17",
            str(src989),
            str(src987),
            "-fPIC",
            "-shared",
            "-lmcruntime",
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so))

    lib.launch_empty_grid_probe.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.launch_empty_grid_probe.restype = ctypes.c_int

    lib.launch_hbm_cu_probe.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_hbm_cu_probe.restype = ctypes.c_int

    lib.launch_slim_gemm_bf16.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_slim_gemm_bf16.restype = ctypes.c_int

    lib.launch_rope_kq_bf16.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_rope_kq_bf16.restype = ctypes.c_int

    lib.launch_argmax_bf16.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_argmax_bf16.restype = ctypes.c_int

    lib.launch_rms_norm_ext.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_rms_norm_ext.restype = ctypes.c_int

    lib.launch_packed32_topk_softmax.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.launch_packed32_topk_softmax.restype = ctypes.c_int

    lib.launch_rms_norm.argtypes = lib.launch_rms_norm_ext.argtypes
    lib.launch_rms_norm.restype = ctypes.c_int

    lib.launch_silu_and_mul.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_silu_and_mul.restype = ctypes.c_int

    lib.launch_moe_sum.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_moe_sum.restype = ctypes.c_int
    return lib


def run_hbm_cu_probe(lib, flush):
    import torch

    total_bytes = 32 * 1024 * 1024
    src = torch.randn(total_bytes // 4, dtype=torch.float32, device="cuda")
    out = torch.empty((4096,), dtype=torch.float32, device="cuda")
    n_vec4 = total_bytes // 16
    stream = torch.cuda.current_stream().cuda_stream

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    fns = {}
    empty_grids = (1, 8, 32, 104, 208)
    for blk in (256, 512):
        for g in empty_grids:
            def _mk_e(gb=g, bt=blk):
                return lambda: lib.launch_empty_grid_probe(gb, bt, stream)
            fns[f"empty_g{g}_b{blk}"] = _mk_e()

    grid_list = (1, 2, 4, 8, 16, 26, 32, 52, 78, 104, 156, 208)
    for blk in (256, 512):
        for g in grid_list:
            def _mk_h(gb=g, bt=blk):
                def _call():
                    rc = lib.launch_hbm_cu_probe(gb, bt, n_vec4, src.data_ptr(), out.data_ptr(), stream)
                    if rc:
                        raise RuntimeError(f"launch_hbm_cu_probe({gb},{bt}) returned {rc}")
                return _call
            fns[f"hbm_g{g}_b{blk}"] = _mk_h()

    traced = profile(fns, 20, prepare=prep)
    meds = {k: round(representative(v)[0], 3) for k, v in traced.items()}

    rows = []
    for blk in (256, 512):
        for g in grid_list:
            raw_us = meds[f"hbm_g{g}_b{blk}"]
            nearest_e = min(empty_grids, key=lambda eg: abs(eg - g))
            empty_us = meds[f"empty_g{nearest_e}_b{blk}"]
            net_us = max(0.001, raw_us - empty_us)
            raw_bw = round(total_bytes / (raw_us * 1000.0), 2)
            net_bw = round(total_bytes / (net_us * 1000.0), 2)
            rows.append(
                {
                    "grid_blocks": g,
                    "block_threads": blk,
                    "active_cus": min(g, 104),
                    "total_bytes": total_bytes,
                    "raw_us": raw_us,
                    "empty_us": empty_us,
                    "net_us": round(net_us, 3),
                    "raw_bw_gbs": raw_bw,
                    "net_bw_gbs": net_bw,
                }
            )
    print(f"[hbm_cu_probe] {len(rows)} points collected (raw 1-blk={rows[0]['raw_bw_gbs']} -> 104-blk={next(r['raw_bw_gbs'] for r in rows if r['grid_blocks']==104 and r['block_threads']==256)} GB/s)", flush=True)
    return {"total_bytes": total_bytes, "raw_medians": meds, "points": rows}


def eval_dense_gemm(case, lib, flush, collect_pmu):
    import torch
    import torch.nn.functional as F

    m, k, n = int(case["m"]), int(case["k"]), int(case["n"])
    kind = case["gemm_kind"]
    gen = torch.Generator(device="cuda").manual_seed(98989)
    a = (torch.randn((m, k), dtype=torch.float32, device="cuda", generator=gen) * 0.05).to(torch.bfloat16)
    b_row = (torch.randn((n, k), dtype=torch.float32, device="cuda", generator=gen) * 0.05).to(torch.bfloat16)
    b_col = b_row.t()  # shape [k, n], strides [1, k]
    c = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    ws = torch.empty((8, m, n), dtype=torch.float32, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    def native_fn():
        if kind == "linear":
            return torch.ops.aten.linear.default(a, b_row)
        return torch.mm(a, b_col, out=c)

    def _mk(variant):
        def _call():
            rc = lib.launch_slim_gemm_bf16(
                variant, m, n, k,
                a.data_ptr(), b_row.data_ptr(), c.data_ptr(), ws.data_ptr(), stream,
            )
            if rc:
                raise RuntimeError(f"launch_slim_gemm_bf16({variant}) returned {rc}")
            return c
        return _call

    fns = {
        "native": native_fn,
        "cand_n16_b128": _mk(0),
        "cand_n16_b256": _mk(1),
        "cand_n16_b512": _mk(2),
        "cand_n8_b256": _mk(3),
        "cand_n4_b256": _mk(4),
        "cand_n16_b512_sk8": _mk(5),
    }

    with torch.no_grad():
        ref = torch.matmul(a.float(), b_row.t().float()).to(torch.bfloat16)
        nat_out = native_fn()
        nat_diff = float((nat_out.float() - ref.float()).abs().max().item())
        prec = {}
        for name, fn in fns.items():
            c.zero_()
            out = fn()
            diff = float((out.float() - ref.float()).abs().max().item())
            ok = bool(torch.allclose(out.float(), ref.float(), atol=1.6e-2, rtol=1.6e-2))
            prec[name] = {
                "precision_ok": ok,
                "max_abs_diff": round(diff, 6),
                "native_max_abs_diff": round(nat_diff, 6),
            }

    def prep_cold():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traced_cold = profile(fns, 25, prepare=prep_cold)
    timing = {}
    for name, trials in traced_cold.items():
        med, samples, typ = representative(trials)
        timing[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }

    warm_timing = {}
    if not case["is_unseen"]:
        traced_warm = profile(fns, 25, prepare=None)
        for name, trials in traced_warm.items():
            med, samples, _ = representative(trials)
            warm_timing[name] = {
                "median_us": round(med, 3),
                "samples_us": [round(float(v), 3) for v in samples],
            }

    pmu = {}
    if collect_pmu:
        best_cand = min(
            (k for k in timing if k != "native" and prec[k]["precision_ok"]),
            key=lambda k: timing[k]["median_us"],
        )
        for name in ("native", best_cand):
            pmu[name] = sample_pmu(
                torch,
                fns[name],
                prep_cold,
                2,
                metrics=("global_load_requests", "global_store_requests", "l2_read_transactions", "dram_read_bytes", "dram_write_bytes"),
            )
    return prec, timing, pmu, {"warm_timing": warm_timing}


def eval_rope_kq(case, lib, flush, collect_pmu):
    import torch

    b, hk, hq, d = int(case["b"]), int(case["hk"]), int(case["hq"]), int(case["d"])
    gen = torch.Generator(device="cuda").manual_seed(98989)
    k_in = (torch.randn((b, hk, d), dtype=torch.float32, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    q_in = (torch.randn((b, hq, d), dtype=torch.float32, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    cos_in = (torch.randn((b, d // 2), dtype=torch.float32, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    sin_in = (torch.randn((b, d // 2), dtype=torch.float32, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    k_out = torch.empty_like(k_in)
    q_out = torch.empty_like(q_in)
    stream = torch.cuda.current_stream().cuda_stream

    def _native_eager():
        c = cos_in.float().unsqueeze(1)
        s = sin_in.float().unsqueeze(1)
        kl, kr = k_in.float().chunk(2, dim=-1)
        ql, qr = q_in.float().chunk(2, dim=-1)
        ko = torch.cat((kl * c - kr * s, kr * c + kl * s), dim=-1).to(k_in.dtype)
        qo = torch.cat((ql * c - qr * s, qr * c + ql * s), dim=-1).to(q_in.dtype)
        return ko, qo

    def _mk(blk, vec_elems):
        def _call():
            rc = lib.launch_rope_kq_bf16(
                blk, vec_elems, b, hk, hq, d,
                k_in.data_ptr(), q_in.data_ptr(), cos_in.data_ptr(), sin_in.data_ptr(),
                k_out.data_ptr(), q_out.data_ptr(), stream,
            )
            if rc:
                raise RuntimeError(f"launch_rope_kq_bf16({blk},{vec_elems}) returned {rc}")
            return k_out, q_out
        return _call

    fns = {
        "native_eager": _native_eager,
        "cand_v4_b128": _mk(128, 4),
        "cand_v4_b256": _mk(256, 4),
        "cand_v4_b512": _mk(512, 4),
        "cand_v8_b128": _mk(128, 8),
        "cand_v8_b256": _mk(256, 8),
        "cand_v8_b512": _mk(512, 8),
    }
    try:
        def _rope_fn(k_t, q_t, cos_t, sin_t):
            c = cos_t.float().unsqueeze(1)
            s = sin_t.float().unsqueeze(1)
            kl, kr = k_t.float().chunk(2, dim=-1)
            ql, qr = q_t.float().chunk(2, dim=-1)
            ko = torch.cat((kl * c - kr * s, kr * c + kl * s), dim=-1).to(k_t.dtype)
            qo = torch.cat((ql * c - qr * s, qr * c + ql * s), dim=-1).to(q_t.dtype)
            return ko, qo
        compiled = torch.compile(_rope_fn)
        _ = compiled(k_in, q_in, cos_in, sin_in)
        torch.cuda.synchronize()
        fns["native"] = lambda: compiled(k_in, q_in, cos_in, sin_in)
    except Exception:
        fns["native"] = _native_eager

    with torch.no_grad():
        ref_k, ref_q = _native_eager()
        prec = {}
        for name, fn in fns.items():
            k_out.zero_()
            q_out.zero_()
            ko, qo = fn()
            ok_k, dk = check_close(ko, ref_k, atol=1.6e-2, rtol=1.6e-2)
            ok_q, dq = check_close(qo, ref_q, atol=1.6e-2, rtol=1.6e-2)
            prec[name] = {
                "precision_ok": bool(ok_k and ok_q),
                "max_abs_diff": max(dk, dq),
            }

    def prep_cold():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traced_cold = profile(fns, 30, prepare=prep_cold)
    timing = {}
    for name, trials in traced_cold.items():
        med, samples, typ = representative(trials)
        timing[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }

    traced_warm = profile(fns, 30, prepare=None)
    warm_timing = {name: round(representative(trials)[0], 3) for name, trials in traced_warm.items()}
    return prec, timing, {}, {"warm_timing": warm_timing}


def eval_argmax(case, lib, flush, collect_pmu):
    import torch

    rows, cols = int(case["rows"]), int(case["cols"])
    gen = torch.Generator(device="cuda").manual_seed(98989)
    x = torch.randn((rows, cols), dtype=torch.float32, device="cuda", generator=gen).to(torch.bfloat16)
    out_idx = torch.empty((rows,), dtype=torch.int64, device="cuda")
    ws_val = torch.empty((rows, 128), dtype=torch.float32, device="cuda")
    ws_idx = torch.empty((rows, 128), dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    def _mk(blk, slices):
        def _call():
            rc = lib.launch_argmax_bf16(
                blk, slices, rows, cols,
                x.data_ptr(), out_idx.data_ptr(), ws_val.data_ptr(), ws_idx.data_ptr(), stream,
            )
            if rc:
                raise RuntimeError(f"launch_argmax_bf16({blk},{slices}) returned {rc}")
            return out_idx
        return _call

    fns = {
        "native": lambda: torch.argmax(x, dim=-1),
        "cand_b512_s32": _mk(512, 32),
        "cand_b512_s38": _mk(512, 38),
        "cand_b256_s38": _mk(256, 38),
        "cand_b512_s16": _mk(512, 16),
    }

    with torch.no_grad():
        ref = torch.argmax(x, dim=-1)
        prec = {}
        for name, fn in fns.items():
            out_idx.fill_(-1)
            res = fn()
            ok, diff = check_close(res, ref, atol=0, rtol=0)
            prec[name] = {"precision_ok": ok, "max_abs_diff": diff}

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traced = profile(fns, 30, prepare=prep)
    timing = {}
    for name, trials in traced.items():
        med, samples, typ = representative(trials)
        timing[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }
    return prec, timing, {}, {}


def eval_rms_norm_ext(case, lib, native_op, flush):
    import torch

    inputs = case["contract"]["inputs"]
    dim = inputs["x"]["shape"][-1]
    if dim == 128:
        prec, timing, pmu = eval_rms_norm(case, lib, native_op, flush, False)
        if inputs["x"]["shape"] == [1, 2, 128]:
            gen = torch.Generator(device="cuda").manual_seed(98987)
            _, x = allocate_strided(inputs["x"], torch, gen)
            _, w = allocate_strided(inputs["weight"], torch, gen)
            _, out = allocate_strided(inputs["out"], torch, None)
            eps = float(case.get("eps", 1e-6))
            stream = torch.cuda.current_stream().cuda_stream
            def _b512():
                rc = lib.launch_rms_norm_ext(
                    0, 1, 2, 128, x.stride(0), x.stride(1), out.stride(0), out.stride(1),
                    eps, x.data_ptr(), w.data_ptr(), out.data_ptr(), stream,
                )
                if rc:
                    raise RuntimeError(f"launch_rms_norm_ext(0) returned {rc}")
            with torch.no_grad():
                f = x.float()
                ref = (f * torch.rsqrt((f * f).mean(-1, keepdim=True) + eps)).to(w.dtype) * w
                ref = ref.to(x.dtype)
                out.zero_()
                _b512()
                ok, diff = check_close(out, ref, atol=1.6e-2, rtol=1.6e-2)
                prec["cand_blk512"] = {"precision_ok": ok, "max_abs_diff": diff}
            def prep():
                flush.fill_(1.0)
                torch.cuda.synchronize()
            tr2 = profile({"native": lambda: invoke_native_rms(native_op, out, x, w, eps), "cand_blk512": _b512}, 30, prepare=prep)
            med, samples, typ = representative(tr2["cand_blk512"])
            timing["cand_blk512"] = {
                "median_us": round(med, 3),
                "samples_us": [round(float(v), 3) for v in samples],
                "trace": typ,
                "paired_native_us": round(representative(tr2["native"])[0], 3),
            }
        return prec, timing, pmu, {}

    # dim == 2048 block kernel
    gen = torch.Generator(device="cuda").manual_seed(98989)
    _, x = allocate_strided(inputs["x"], torch, gen)
    _, w = allocate_strided(inputs["weight"], torch, gen)
    _, out = allocate_strided(inputs["out"], torch, None)
    rows = x.shape[0]
    eps = float(case.get("eps", 1e-6))
    stream = torch.cuda.current_stream().cuda_stream

    def _blk2048():
        rc = lib.launch_rms_norm_ext(
            1, rows, 1, dim, x.stride(0), 0, out.stride(0), 0,
            eps, x.data_ptr(), w.data_ptr(), out.data_ptr(), stream,
        )
        if rc:
            raise RuntimeError(f"launch_rms_norm_ext(1) returned {rc}")

    fns = {
        "native": lambda: invoke_native_rms(native_op, out, x, w, eps),
        "cand_blk512": _blk2048,
    }
    with torch.no_grad():
        f = x.float()
        ref = ((f * torch.rsqrt((f * f).mean(-1, keepdim=True) + eps)).to(w.dtype) * w).to(x.dtype)
        prec = {}
        for name, fn in fns.items():
            out.zero_()
            fn()
            ok, diff = check_close(out, ref, atol=1.6e-2, rtol=1.6e-2)
            prec[name] = {"precision_ok": ok, "max_abs_diff": diff}
    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()
    traced = profile(fns, 30, prepare=prep)
    timing = {}
    for name, trials in traced.items():
        med, samples, typ = representative(trials)
        timing[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }
    return prec, timing, {}, {}


def eval_topk_packed32(case, lib, native_op, flush):
    import torch
    import torch.nn.functional as F

    rows, experts, k = int(case["rows"]), int(case["experts"]), int(case["k"])
    pool_vals = torch.linspace(-6.0, 6.0, 2048, dtype=torch.bfloat16, device="cuda").unique()
    assert int(pool_vals.numel()) >= experts
    gen = torch.Generator(device="cuda").manual_seed(98989)
    logits = torch.empty((rows, experts), dtype=torch.bfloat16, device="cuda")
    for r in range(rows):
        perm = torch.randperm(pool_vals.numel(), generator=gen, device="cuda")[:experts]
        logits[r].copy_(pool_vals[perm])

    weights = torch.empty((rows, k), dtype=torch.float32, device="cuda")
    ids = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    indices = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    padding = torch.zeros((rows,), dtype=torch.bool, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    def ref_fn():
        p = F.softmax(logits.float(), dim=-1)
        v, i = torch.topk(p, k, dim=-1)
        v = v / v.sum(dim=-1, keepdim=True)
        row_ax = torch.arange(rows, device=logits.device, dtype=torch.int32).unsqueeze(1)
        slot_ax = torch.arange(k, device=logits.device, dtype=torch.int32).unsqueeze(0)
        return v, i.to(torch.int32), row_ax + slot_ax * rows

    def _mk(gl, wpc):
        def _call():
            rc = lib.launch_packed32_topk_softmax(
                gl, wpc, rows, experts, k,
                logits.data_ptr(), padding.data_ptr(),
                weights.data_ptr(), ids.data_ptr(), indices.data_ptr(), stream,
            )
            if rc:
                raise RuntimeError(f"launch_packed32_topk_softmax({gl},{wpc}) returned {rc}")
        return _call

    if experts == 64:
        cands = {"packed32_g16_1w": _mk(16, 1), "packed32_g32_1w": _mk(32, 1)}
    elif experts == 128:
        cands = {"packed32_g16_1w": _mk(16, 1), "packed32_g32_1w": _mk(32, 1)}
        if k <= 8:
            cands["packed32_g32_4w"] = _mk(32, 4)
    else:
        cands = {"packed32_g32_4w": _mk(32, 4), "packed32_g64_4w": _mk(64, 4)}

    fns = {"native": lambda: invoke_native_topk(native_op, torch, weights, ids, indices, logits, padding), **cands}

    with torch.no_grad():
        ref_w, ref_id, ref_idx = ref_fn()
        prec = {}
        for name, fn in fns.items():
            weights.zero_()
            ids.fill_(-9)
            indices.fill_(-9)
            fn()
            ok_w, dw = check_close(weights, ref_w, atol=1e-4, rtol=1e-4)
            ok_id, did = check_close(ids, ref_id, atol=0, rtol=0)
            ok_ix, dix = check_close(indices, ref_idx, atol=0, rtol=0)
            prec[name] = {
                "precision_ok": bool(ok_w and ok_id and (ok_ix if name != "native" else True)),
                "weights_diff": dw,
                "ids_diff": did,
                "indices_diff": dix,
                "max_abs_diff": max(dw, did),
            }

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traced = profile(fns, 25, prepare=prep)
    timing = {}
    for name, trials in traced.items():
        med, samples, typ = representative(trials)
        timing[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }
    return prec, timing, {}, {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    import torch

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(98989)

    with gzip.open(args.plans, "rt", encoding="utf8") as stream:
        plans = json.load(stream)

    flush = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device="cuda")
    native_ops = resolve_native_ops(torch)
    pmu_cases = {"mm_4x2048x2048", "lin_4x2048x128"}

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_eval_lib(Path(tmp))
        hbm_probe = run_hbm_cu_probe(lib, flush)

        for case in plans["cases"]:
            fam = case["family"]
            collect_pmu = case["case_id"] in pmu_cases
            extra = {}
            if fam == "dense_gemm":
                prec, timing, pmu, extra = eval_dense_gemm(case, lib, flush, collect_pmu)
            elif fam == "rope_kq":
                prec, timing, pmu, extra = eval_rope_kq(case, lib, flush, collect_pmu)
            elif fam == "argmax":
                prec, timing, pmu, extra = eval_argmax(case, lib, flush, collect_pmu)
            elif fam == "rms_norm":
                prec, timing, pmu, extra = eval_rms_norm_ext(case, lib, native_ops["rms_norm"], flush)
            elif fam == "silu_and_mul":
                prec, timing, pmu = eval_silu_and_mul(case, lib, native_ops["silu_and_mul"], flush, False)
            elif fam == "moe_sum":
                prec, timing, pmu = eval_moe_sum(case, lib, native_ops["moe_sum"], flush, False)
            elif fam == "topk_softmax":
                prec, timing, pmu, extra = eval_topk_packed32(case, lib, native_ops["topk_softmax"], flush)
            else:
                raise ValueError(f"Unknown family: {fam}")

            row = {
                "case_id": case["case_id"],
                "family": fam,
                "op": case["op"],
                "domain": case["domain"],
                "is_unseen": case["is_unseen"],
                "predicted_us": case["predicted_us"],
                "precision": prec,
                "timing": timing,
                "counters": pmu,
                **extra,
            }
            rows.append(row)
            t_summary = {k: v["median_us"] for k, v in timing.items()}
            p_ok = all(v["precision_ok"] for v in prec.values())
            print(f"[{case['case_id']:24s}] P={case['predicted_us']:6.3f} ok={p_ok} | T={t_summary}", flush=True)

    props = torch.cuda.get_device_properties(0)
    payload = {
        "round": "eval-98989",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "device": props.name,
        "uuid": str(props.uuid),
        "torch_version": torch.__version__,
        "hbm_cu_probe": hbm_probe,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf8") as stream:
        json.dump(payload, stream, separators=(",", ":"))
    print("WROTE", args.out, "rows=", len(rows), flush=True)


if __name__ == "__main__":
    main()
