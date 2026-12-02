#!/usr/bin/env python3
"""Huawei Ascend 910C Deep C550/C600-Aligned Supplement Suite."""
import argparse
import json
import os
import subprocess
import time
from statistics import median
from typing import Any, Callable, Dict

import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import triton
import triton.language as tl


def bench_npu(fn: Callable[[], Any], prewarm_ms: float = 200.0, rounds: int = 9) -> Dict[str, float]:
    fn()
    torch.npu.synchronize()
    if prewarm_ms > 0:
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) * 1000.0 < prewarm_ms:
            fn()
            torch.npu.synchronize()
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    e0 = torch.npu.Event(enable_timing=True)
    e1 = torch.npu.Event(enable_timing=True)
    evs, walls = [], []
    for _ in range(rounds):
        torch.npu.synchronize()
        w0 = time.perf_counter()
        e0.record()
        fn()
        e1.record()
        torch.npu.synchronize()
        w1 = time.perf_counter()
        evs.append(max(0.05, e0.elapsed_time(e1) * 1000.0))
        walls.append(max(0.05, (w1 - w0) * 1e6))
    s_ev = sorted(evs)
    return {
        "event_us": round(median(evs), 2),
        "p95_us": round(s_ev[min(len(s_ev) - 1, int(0.95 * len(s_ev)))], 2),
        "wall_us": round(median(walls), 2),
    }


@triton.jit
def roof_ascend_k(src_ptr, dst_ptr, n_el, rounds, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    base = pid * BLOCK
    while base < n_el:
        offs = base + tl.arange(0, BLOCK)
        v = tl.load(src_ptr + offs)
        r = 0
        while r < rounds:
            v = v * 1.00001 + 0.0001
            v = v * 1.00001 + 0.0001
            v = v * 1.00001 + 0.0001
            v = v * 1.00001 + 0.0001
            r += 1
        tl.store(dst_ptr + offs, v)
        base += step


@triton.jit
def atomic13_ascend_k(bins_ptr, n_el, mask, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    base = pid * BLOCK
    while base < n_el:
        offs = base + tl.arange(0, BLOCK)
        b = (offs * 1664525 + 1013904223) & mask
        tl.atomic_add(bins_ptr + b, 1.0)
        base += step


def _hccl_4prim_worker(rank: int, world_size: int, port: int, out_file: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.npu.set_device(rank)
    dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)
    dev = torch.device(f"npu:{rank}")

    sizes = [1024, 65536, 1048576, 4194304, 16777216, 67108864]
    res: Dict[str, Any] = {"AllReduce": {}, "AllGather": {}, "ReduceScatter": {}, "AllToAll": {}}
    e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)

    for sz in sizes:
        nel = sz // 4
        sl = nel // world_size
        buf = torch.full((nel,), float(rank + 1), device=dev, dtype=torch.float32)
        inp = torch.full((sl,), float(rank + 1), device=dev, dtype=torch.float32)
        out = torch.empty((nel,), device=dev, dtype=torch.float32)

        for op_name, fn, bus_mult in [
            ("AllReduce", lambda: dist.all_reduce(buf), 2.0 * (world_size - 1) / world_size),
            ("AllGather", lambda: dist.all_gather_into_tensor(out, inp), 1.0 * (world_size - 1) / world_size),
            ("ReduceScatter", lambda: dist.reduce_scatter_tensor(inp, out), 1.0 * (world_size - 1) / world_size),
            ("AllToAll", lambda: dist.all_to_all_single(out, buf), 1.0 * (world_size - 1) / world_size),
        ]:
            dist.barrier()
            for _ in range(6):
                fn()
            torch.npu.synchronize()
            evs, walls = [], []
            for _ in range(7):
                dist.barrier(); torch.npu.synchronize()
                w0 = time.perf_counter()
                e0.record(); fn(); e1.record()
                torch.npu.synchronize()
                walls.append((time.perf_counter() - w0) * 1e6)
                evs.append(max(0.1, e0.elapsed_time(e1) * 1000.0))
            if rank == 0:
                eu, wu = median(evs), median(walls)
                alg = sz / (eu * 1e3)
                res[op_name][str(sz)] = {
                    "event_us": round(eu, 2),
                    "wall_us": round(wu, 2),
                    "algbw_gbs": round(alg, 2),
                    "busbw_gbs": round(alg * bus_mult, 2),
                }
        del buf, inp, out

    if world_size in (2, 4):
        ga = torch.randn((4096, 4096), device=dev, dtype=torch.float16)
        gb = torch.randn((4096, 4096), device=dev, dtype=torch.float16)
        gc = torch.empty_like(ga)
        ab = torch.ones((64 * 1024 * 1024) // 4, device=dev, dtype=torch.float32)
        sc = torch.npu.Stream(device=dev)
        sg = torch.npu.Stream(device=dev)
        for _ in range(4):
            dist.all_reduce(ab); torch.matmul(ga, gb, out=gc)
        torch.npu.synchronize()
        gf_l, cf_l, sg_l, sa_l = [], [], [], []
        for _ in range(7):
            dist.barrier(); torch.npu.synchronize()
            t0 = time.perf_counter(); torch.matmul(ga, gb, out=gc); torch.npu.synchronize()
            sg_l.append((time.perf_counter() - t0) * 1e6)
            dist.barrier(); torch.npu.synchronize()
            t0 = time.perf_counter(); dist.all_reduce(ab); torch.npu.synchronize()
            sa_l.append((time.perf_counter() - t0) * 1e6)
            dist.barrier(); torch.npu.synchronize()
            t0 = time.perf_counter()
            with torch.npu.stream(sg): torch.matmul(ga, gb, out=gc)
            with torch.npu.stream(sc): dist.all_reduce(ab)
            sg.synchronize(); sc.synchronize()
            gf_l.append((time.perf_counter() - t0) * 1e6)
            dist.barrier(); torch.npu.synchronize()
            t0 = time.perf_counter()
            with torch.npu.stream(sc): dist.all_reduce(ab)
            with torch.npu.stream(sg): torch.matmul(ga, gb, out=gc)
            sc.synchronize(); sg.synchronize()
            cf_l.append((time.perf_counter() - t0) * 1e6)
        if rank == 0:
            res["overlap_dual_order"] = {
                "solo_gemm_us": round(median(sg_l), 2),
                "solo_ar64m_us": round(median(sa_l), 2),
                "gemm_first_join_us": round(median(gf_l), 2),
                "comm_first_join_us": round(median(cf_l), 2),
            }

    if rank == 0:
        with open(out_file, "w", encoding="utf-8") as fp:
            json.dump(res, fp, indent=2)
    dist.destroy_process_group()


def main():
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/xuzc/reverse_calibrator/ascend910c_deep_align.json")
    ap.add_argument("--hccl-ws", type=int, default=0)
    ap.add_argument("--hccl-port", type=int, default=29651)
    ap.add_argument("--hccl-out", default="")
    args = ap.parse_args()
    if args.hccl_ws > 0:
        mp.spawn(_hccl_4prim_worker, args=(args.hccl_ws, args.hccl_port, args.hccl_out), nprocs=args.hccl_ws, join=True)
        return

    print("[PLAN] Ascend 910C Deep C550/C600 Alignment Suite: ~95 pts, est ~60s", flush=True)
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    out: Dict[str, Any] = {}

    # 1. Full BF16 Square + Decode M + Misaligned Offset Check
    bf_sq, bf_dec = {}, {}
    for n in [512, 1024, 2048, 4096, 8192]:
        a = torch.randn((n, n), device=dev, dtype=torch.bfloat16)
        b = torch.randn((n, n), device=dev, dtype=torch.bfloat16)
        c = torch.empty_like(a)
        st = bench_npu(lambda: torch.matmul(a, b, out=c), prewarm_ms=150.0)
        st["event_tflops"] = round((2.0 * n ** 3) / (st["event_us"] * 1e6), 2)
        bf_sq[str(n)] = st
        del a, b, c
    w_bf = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
    for m in [1, 4, 16, 64, 256, 1024]:
        x_bf = torch.randn((m, 4096), device=dev, dtype=torch.bfloat16)
        y_bf = torch.empty((m, 4096), device=dev, dtype=torch.bfloat16)
        st = bench_npu(lambda: torch.matmul(x_bf, w_bf, out=y_bf), prewarm_ms=120.0)
        st["event_tflops"] = round((2.0 * m * 4096 * 4096) / (st["event_us"] * 1e6), 2)
        bf_dec[str(m)] = st
    del w_bf

    mis_res = {}
    base_buf = torch.randn(1024 * 1024 + 64, device=dev, dtype=torch.float16)
    b_1k = torch.randn((1024, 1024), device=dev, dtype=torch.float16)
    for off in [0, 1, 2, 4, 8]:
        try:
            a_sub = base_buf[off:off + 1024 * 1024].view(1024, 1024)
            st = bench_npu(lambda a_sub=a_sub: torch.matmul(a_sub, b_1k), prewarm_ms=60.0, rounds=7)
            mis_res[str(off)] = {"ok": True, "event_us": st["event_us"], "tflops": round((2.0 * 1024 ** 3) / (st["event_us"] * 1e6), 2)}
        except Exception as exc:
            mis_res[str(off)] = {"ok": False, "error": str(exc)[:140]}
    del base_buf, b_1k
    out["bf16_and_misaligned_gemm"] = {"bf16_square": bf_sq, "bf16_decode_m": bf_dec, "fp16_1024_offset_elems": mis_res}

    # 1A & 1C: Small/Medium WS Roofline (4MiB & 32MiB in L2!) & SFU 4-Domains
    roof_ws = {}
    for lbl, total_b in [("4MiB", 4 * 1024 * 1024), ("32MiB", 32 * 1024 * 1024)]:
        nel = (total_b // 2) // 4
        rs = torch.randn(nel, device=dev, dtype=torch.float32)
        rd = torch.empty_like(rs)
        pts = []
        for r in [0, 2, 8, 32, 128]:
            st = bench_npu(lambda r=r: roof_ascend_k[(48,)](rs, rd, nel, r, BLOCK=1024), prewarm_ms=40.0, rounds=7)
            pts.append({
                "rounds": r,
                "ai": float(r),
                "us": st["event_us"],
                "bw_gbs": round(total_b / (st["event_us"] * 1e3), 2),
                "tflops": round((nel * 8.0 * r) / (st["event_us"] * 1e6), 2),
            })
        roof_ws[lbl] = pts
        del rs, rd
    out["roofline_l2_ws"] = roof_ws

    sfu_doms = []
    n_sfu = 1048576
    x_norm = torch.linspace(-3.0, 3.0, n_sfu, device=dev, dtype=torch.float32)
    x_lrg = torch.linspace(100.0, 100000.0, n_sfu, device=dev, dtype=torch.float32)
    x_sub = torch.full((n_sfu,), 1e-40, device=dev, dtype=torch.float32)
    x_nan = x_norm.clone(); x_nan[::4] = float("nan"); x_nan[1::4] = float("inf")
    for fn_name, torch_fn in [
        ("exp", torch.exp), ("exp2", torch.exp2), ("sin", torch.sin), ("cos", torch.cos),
        ("rsqrt", lambda z: torch.rsqrt(z.abs() + 1e-30)), ("tanh", torch.tanh),
    ]:
        sn = bench_npu(lambda: torch_fn(x_norm), 30.0, 7)
        sl = bench_npu(lambda: torch_fn(x_lrg), 30.0, 7)
        ss = bench_npu(lambda: torch_fn(x_sub), 30.0, 7)
        sx = bench_npu(lambda: torch_fn(x_nan), 30.0, 7)
        yn_err = float((torch_fn(x_norm).cpu().to(torch.float64) - torch_fn(x_norm.cpu().to(torch.float64))).nan_to_num(0.0).abs().max().item())
        yl_err = float((torch_fn(x_lrg).cpu().to(torch.float64) - torch_fn(x_lrg.cpu().to(torch.float64))).nan_to_num(0.0).abs().max().item()) if fn_name in ("sin", "cos", "tanh") else 0.0
        sfu_doms.append({
            "fn": fn_name,
            "norm_gs": round(n_sfu / (sn["event_us"] * 1e3), 2),
            "norm_err": yn_err,
            "large_gs": round(n_sfu / (sl["event_us"] * 1e3), 2),
            "large_err": yl_err,
            "sub_gs": round(n_sfu / (ss["event_us"] * 1e3), 2),
            "nan_gs": round(n_sfu / (sx["event_us"] * 1e3), 2),
        })
    out["sfu_4domains"] = sfu_doms
    del x_norm, x_lrg, x_sub, x_nan

    # 2.1: Prewarm Sensitivity (16MiB, 256MiB, 1GiB) & Width/Offset
    s0_1g = torch.randn((1024 * 1024 * 1024) // 4, device=dev, dtype=torch.float32)
    s1_1g = torch.empty_like(s0_1g)
    prew = []
    for lbl, b_sz in [("16MiB", 16 * 1024 * 1024), ("256MiB", 256 * 1024 * 1024), ("1GiB", 1024 * 1024 * 1024)]:
        el = b_sz // 4
        s1_1g[:256].copy_(s0_1g[:256])
        torch.npu.synchronize()
        time.sleep(1.5)
        e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        e0.record(); s1_1g[:el].copy_(s0_1g[:el]); e1.record(); torch.npu.synchronize()
        c_us = max(0.5, e0.elapsed_time(e1) * 1000.0)
        w_st = bench_npu(lambda el=el: s1_1g[:el].copy_(s0_1g[:el]), prewarm_ms=200.0, rounds=7)
        prew.append({
            "size": lbl,
            "cold_0ms_copy_gbs": round((2.0 * b_sz) / (c_us * 1e3), 2),
            "warm_200ms_copy_gbs": round((2.0 * b_sz) / (w_st["event_us"] * 1e3), 2),
        })
    out["prewarm_sensitivity"] = prew

    wo_tbl = {}
    b64m = s0_1g[:(64 * 1024 * 1024) // 4 + 64].view(torch.uint8)
    d64m = s1_1g[:(64 * 1024 * 1024) // 4 + 64].view(torch.uint8)
    sz64 = 64 * 1024 * 1024
    for off_b in [0, 4, 16, 32, 64]:
        st = bench_npu(lambda off_b=off_b: d64m[off_b:off_b + sz64].copy_(b64m[off_b:off_b + sz64]), 40.0, 7)
        wo_tbl[str(off_b)] = round((2.0 * sz64) / (st["event_us"] * 1e3), 2)
    out["copy_64mib_offset_gbs"] = wo_tbl
    del s0_1g, s1_1g
    torch.npu.empty_cache()

    # 3A: Multi-Size DMA & Dual-Order Overlap (H2D, D2H, D2D, GEMM)
    max_el = (64 * 1024 * 1024) // 4
    hp0 = torch.empty(max_el, dtype=torch.float32, pin_memory=True)
    hp1 = torch.empty(max_el, dtype=torch.float32, pin_memory=True)
    dx0 = torch.empty(max_el, dtype=torch.float32, device=dev)
    dx1 = torch.empty(max_el, dtype=torch.float32, device=dev)
    ga = torch.randn((4096, 4096), device=dev, dtype=torch.float16)
    gb = torch.randn((4096, 4096), device=dev, dtype=torch.float16)
    gc = torch.empty_like(ga)
    st0, st1 = torch.npu.Stream(device=dev), torch.npu.Stream(device=dev)
    dma_tbl = {}
    for b_sz in [4096, 1048576, 4194304, 16777216, 67108864]:
        el = b_sz // 4
        h2d = bench_npu(lambda el=el: dx0[:el].copy_(hp0[:el], non_blocking=False), 30.0, 7)
        d2h = bench_npu(lambda el=el: hp1[:el].copy_(dx0[:el], non_blocking=False), 30.0, 7)
        d2d = bench_npu(lambda el=el: dx1[:el].copy_(dx0[:el], non_blocking=False), 30.0, 7)
        bi_a, hg_a, hg_b, dg_a = [], [], [], []
        for _ in range(7):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            with torch.npu.stream(st0): dx0[:el].copy_(hp0[:el], non_blocking=True)
            with torch.npu.stream(st1): hp1[:el].copy_(dx1[:el], non_blocking=True)
            st0.synchronize(); st1.synchronize()
            bi_a.append((time.perf_counter() - t0) * 1e6)
            if b_sz in (4194304, 67108864):
                torch.npu.synchronize()
                t0 = time.perf_counter()
                with torch.npu.stream(st0): dx0[:el].copy_(hp0[:el], non_blocking=True)
                with torch.npu.stream(st1): torch.matmul(ga, gb, out=gc)
                st0.synchronize(); st1.synchronize()
                hg_a.append((time.perf_counter() - t0) * 1e6)
                torch.npu.synchronize()
                t0 = time.perf_counter()
                with torch.npu.stream(st1): torch.matmul(ga, gb, out=gc)
                with torch.npu.stream(st0): dx0[:el].copy_(hp0[:el], non_blocking=True)
                st1.synchronize(); st0.synchronize()
                hg_b.append((time.perf_counter() - t0) * 1e6)
                torch.npu.synchronize()
                t0 = time.perf_counter()
                with torch.npu.stream(st0): dx1[:el].copy_(dx0[:el], non_blocking=True)
                with torch.npu.stream(st1): torch.matmul(ga, gb, out=gc)
                st0.synchronize(); st1.synchronize()
                dg_a.append((time.perf_counter() - t0) * 1e6)
        entry: Dict[str, Any] = {
            "h2d_ms": round(h2d["wall_us"] / 1000.0, 4),
            "d2h_ms": round(d2h["wall_us"] / 1000.0, 4),
            "d2d_ms": round(d2d["event_us"] / 1000.0, 4),
            "bidir_ms": round(median(bi_a) / 1000.0, 4),
        }
        if hg_a:
            entry["h2d_plus_gemm4096_dma_first_ms"] = round(median(hg_a) / 1000.0, 4)
            entry["h2d_plus_gemm4096_gemm_first_ms"] = round(median(hg_b) / 1000.0, 4)
            entry["d2d_plus_gemm4096_ms"] = round(median(dg_a) / 1000.0, 4)
        dma_tbl[str(b_sz)] = entry
    out["dma_multisize_and_overlap"] = dma_tbl
    del hp0, hp1, dx0, dx1, ga, gb, gc

    # 5.1: 13-Bucket Atomics (B = 1..4096)
    abins = torch.zeros(65536, device=dev, dtype=torch.float32)
    n_at = 1048576
    at13 = {}
    for p in range(13):
        B = 1 << p
        nel = 262144 if B <= 16 else n_at
        st = bench_npu(lambda B=B, nel=nel: atomic13_ascend_k[(48,)](abins, nel, B - 1, BLOCK=1024), 25.0, 5)
        at13[str(B)] = round(nel / (st["event_us"] * 1e3), 4)
    out["atomic_13bucket_gops"] = at13
    del abins

    # 6.2 & 6.3: Extra Operators, Row Sum Width Scan, Conv3x3 & Resample
    n4m = 4 * 1048576
    xa = torch.randn(n4m, device=dev, dtype=torch.float32)
    xb = torch.randn(n4m, device=dev, dtype=torch.float32)
    xo = torch.empty_like(xa)
    add_st = bench_npu(lambda: torch.add(xa, xb, out=xo), 80.0)
    mul_st = bench_npu(lambda: torch.mul(xa, xb, out=xo), 80.0)
    tp1k = torch.randn((1024, 1024), device=dev, dtype=torch.float32)
    tp1k_o = torch.empty_like(tp1k)
    tp4k = torch.randn((4096, 4096), device=dev, dtype=torch.float32)
    tp4k_o = torch.empty_like(tp4k)
    s_tp1k = bench_npu(lambda: tp1k_o.copy_(tp1k.t()), 60.0)
    s_tp4k = bench_npu(lambda: tp4k_o.copy_(tp4k.t()), 60.0)
    del xa, xb, xo, tp1k, tp1k_o, tp4k, tp4k_o

    w_scan = {}
    for wv in [1023, 1024, 1025, 4095, 4096, 4097, 16384, 65536]:
        rx = torch.randn((128, wv), device=dev, dtype=torch.float32)
        w_scan[str(wv)] = bench_npu(lambda rx=rx: torch.sum(rx, dim=-1), 30.0, 7)["event_us"]
        del rx

    x_img = torch.randn((1, 8, 128, 128), device=dev, dtype=torch.float32)
    w_cv = torch.randn((8, 8, 3, 3), device=dev, dtype=torch.float32)
    conv_r = {}
    for sv in [1, 2]:
        c_d = bench_npu(lambda sv=sv: F.conv2d(x_img, w_cv, stride=sv, padding=1), 40.0)
        c_p = bench_npu(lambda sv=sv: F.unfold(x_img, 3, padding=1, stride=sv), 40.0)
        unf = F.unfold(x_img, 3, padding=1, stride=sv)
        wm = w_cv.view(8, -1)
        c_m = bench_npu(lambda: torch.matmul(wm, unf), 40.0)
        conv_r[f"stride_{sv}"] = {
            "pack_only_ms": round(c_p["event_us"] / 1000.0, 4),
            "packed_gemm_ms": round(c_m["event_us"] / 1000.0, 4),
            "native_conv2d_ms": round(c_d["event_us"] / 1000.0, 4),
        }
    out["m6_extra"] = {
        "add_4x1m": add_st,
        "mul_4x1m": mul_st,
        "transpose_1024_aten": s_tp1k,
        "transpose_4096_aten": s_tp4k,
        "row_sum_width_scan_us": w_scan,
        "conv3x3": conv_r,
        "up_nearest_2x_4x_ms": [
            round(bench_npu(lambda: F.interpolate(x_img, scale_factor=2, mode="nearest"), 30.0)["event_us"] / 1000.0, 4),
            round(bench_npu(lambda: F.interpolate(x_img, scale_factor=4, mode="nearest"), 30.0)["event_us"] / 1000.0, 4),
        ],
        "up_bilinear_2x_4x_ms": [
            round(bench_npu(lambda: F.interpolate(x_img, scale_factor=2, mode="bilinear", align_corners=False), 30.0)["event_us"] / 1000.0, 4),
            round(bench_npu(lambda: F.interpolate(x_img, scale_factor=4, mode="bilinear", align_corners=False), 30.0)["event_us"] / 1000.0, 4),
        ],
    }
    del x_img, w_cv
    torch.npu.empty_cache()

    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)

    # 4.3: 4-Primitive HCCL Collectives across 2-Die (SIO), 4-Die (2 cards), 8-Die (4 cards), 16-Die (8 cards)
    out["hccl_4primitives"] = {}
    cnt = torch.npu.device_count()
    for ws, port in [(2, 29651), (4, 29652), (8, 29653), (16, 29654)]:
        if cnt >= ws:
            tmp = f"{args.out}.hccl{ws}.tmp"
            cp = subprocess.run([sys.executable, os.path.abspath(__file__), "--hccl-ws", str(ws), "--hccl-port", str(port), "--hccl-out", tmp], timeout=150)
            if cp.returncode == 0 and os.path.exists(tmp):
                with open(tmp, "r", encoding="utf-8") as fp:
                    out["hccl_4primitives"][f"{ws}die"] = json.load(fp)
                os.remove(tmp)
                with open(args.out, "w", encoding="utf-8") as fp:
                    json.dump(out, fp, indent=2)

    print(f"[DONE] Saved Ascend 910C Deep Alignment -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
