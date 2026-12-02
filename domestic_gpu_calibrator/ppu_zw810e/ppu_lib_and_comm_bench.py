#!/usr/bin/env python3
"""Alibaba T-Head PPU-ZW810E Library GEMM, Power-Wall, Multi-GPU NV2 P2P & PCCL Collective Suite."""
import argparse
import json
import os
import subprocess
import threading
import time
from statistics import median
from typing import Any, Callable, Dict, List

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def query_smi(dev: int = 0) -> Dict[str, float]:
    cmd = [
        "/usr/local/PPU_SDK/CUDA_SDK/bin/nvidia-smi",
        "-i", str(dev),
        "--query-gpu=power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        parts = [float(x.strip()) for x in out.split(",")]
        return {
            "power_w": parts[0], "temp_c": parts[1],
            "sm_mhz": parts[2], "mem_mhz": parts[3], "util_pct": parts[4],
        }
    except Exception:
        return {"power_w": 0.0, "temp_c": 0.0, "sm_mhz": 0.0, "mem_mhz": 0.0, "util_pct": 0.0}


def bench_cuda_op(fn: Callable[[], Any], prewarm_ms: float = 200.0, max_rounds: int = 11) -> Dict[str, float]:
    fn()
    torch.cuda.synchronize()
    if prewarm_ms > 0:
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) * 1000.0 < prewarm_ms:
            fn()
            torch.cuda.synchronize()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()

    p0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    single_ms = max(0.01, (time.perf_counter() - p0) * 1000.0)
    rounds = max_rounds if single_ms <= 30.0 else max(5, min(max_rounds, int(350.0 / single_ms)))

    ev_us_list: List[float] = []
    wall_us_list: List[float] = []
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    for _ in range(rounds):
        torch.cuda.synchronize()
        w0 = time.perf_counter()
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        w1 = time.perf_counter()
        ev_us_list.append(e0.elapsed_time(e1) * 1000.0)
        wall_us_list.append((w1 - w0) * 1e6)

    ev_sorted = sorted(ev_us_list)
    p95 = ev_sorted[min(len(ev_sorted) - 1, int(0.95 * len(ev_sorted)))]
    return {
        "event_us": round(median(ev_us_list), 3),
        "p95_us": round(p95, 3),
        "wall_us": round(median(wall_us_list), 3),
        "rounds": rounds,
    }


def run_single_gpu_suite(dev: int = 0) -> Dict[str, Any]:
    torch.cuda.set_device(dev)
    device = torch.device(f"cuda:{dev}")
    print("[PLAN] Single-GPU Library & Sustained Power-Wall Suite: 48 grid points, est ~45s", flush=True)
    out: Dict[str, Any] = {}

    # 1. Multi-dtype GEMM Square & Decode M Sweep (Forward + Reverse)
    torch.backends.cuda.matmul.allow_tf32 = False
    square_sizes = [512, 1024, 2048, 4096, 8192]
    fp16_sq_fwd: Dict[str, Any] = {}
    for n in square_sizes:
        a = torch.randn((n, n), device=device, dtype=torch.float16)
        b = torch.randn((n, n), device=device, dtype=torch.float16)
        c = torch.empty((n, n), device=device, dtype=torch.float16)
        st = bench_cuda_op(lambda: torch.matmul(a, b, out=c), prewarm_ms=200.0)
        flops = 2.0 * n * n * n
        st["event_tflops"] = round(flops / (st["event_us"] * 1e6), 2)
        st["wall_tflops"] = round(flops / (st["wall_us"] * 1e6), 2)
        fp16_sq_fwd[str(n)] = st
        del a, b, c
    torch.cuda.empty_cache()

    fp16_sq_rev: Dict[str, Any] = {}
    for n in reversed(square_sizes):
        a = torch.randn((n, n), device=device, dtype=torch.float16)
        b = torch.randn((n, n), device=device, dtype=torch.float16)
        c = torch.empty((n, n), device=device, dtype=torch.float16)
        st = bench_cuda_op(lambda: torch.matmul(a, b, out=c), prewarm_ms=100.0)
        flops = 2.0 * n * n * n
        st["event_tflops"] = round(flops / (st["event_us"] * 1e6), 2)
        fp16_sq_rev[str(n)] = st
        del a, b, c
    torch.cuda.empty_cache()
    time.sleep(1.5)

    # Decode M sweep (N=K=4096, FP16 & BF16)
    m_list = [1, 4, 16, 64, 256, 1024]
    decode_fp16: Dict[str, Any] = {}
    b_w = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    for m in m_list:
        a_x = torch.randn((m, 4096), device=device, dtype=torch.float16)
        c_y = torch.empty((m, 4096), device=device, dtype=torch.float16)
        st = bench_cuda_op(lambda: torch.matmul(a_x, b_w, out=c_y), prewarm_ms=200.0)
        flops = 2.0 * m * 4096 * 4096
        w_bytes = 4096 * 4096 * 2.0 + m * 4096 * 4.0
        st["event_tflops"] = round(flops / (st["event_us"] * 1e6), 3)
        st["eff_bw_gbs"] = round(w_bytes / (st["event_us"] * 1e3), 2)
        decode_fp16[str(m)] = st
    del b_w
    torch.cuda.empty_cache()

    # Multi-dtype peaks at 4096^3 & 8192^3
    dtype_peaks: Dict[str, Any] = {}
    for label, dt, tf32_flag, n in [
        ("bf16_4096", torch.bfloat16, False, 4096),
        ("bf16_8192", torch.bfloat16, False, 8192),
        ("fp32_ieee_4096", torch.float32, False, 4096),
        ("tf32_4096", torch.float32, True, 4096),
        ("tf32_8192", torch.float32, True, 8192),
        ("fp64_2048", torch.float64, False, 2048),
    ]:
        torch.backends.cuda.matmul.allow_tf32 = tf32_flag
        a = torch.randn((n, n), device=device, dtype=dt)
        b = torch.randn((n, n), device=device, dtype=dt)
        c = torch.empty((n, n), device=device, dtype=dt)
        st = bench_cuda_op(lambda: torch.matmul(a, b, out=c), prewarm_ms=200.0)
        st["event_tflops"] = round((2.0 * n * n * n) / (st["event_us"] * 1e6), 2)
        dtype_peaks[label] = st
        del a, b, c
        torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = False

    # INT8 & FP8 GEMM check
    try:
        ai8 = torch.randint(-64, 64, (4096, 4096), device=device, dtype=torch.int8)
        bi8 = torch.randint(-64, 64, (4096, 4096), device=device, dtype=torch.int8).t().contiguous().t()
        st_i8 = bench_cuda_op(lambda: torch._int_mm(ai8, bi8), prewarm_ms=200.0)
        st_i8["event_tops"] = round((2.0 * 4096 ** 3) / (st_i8["event_us"] * 1e6), 2)
        st_i8["supported"] = True
        dtype_peaks["int8_4096"] = st_i8
        del ai8, bi8
    except Exception as exc:
        dtype_peaks["int8_4096"] = {"supported": False, "error": str(exc)[:200]}

    try:
        af8 = torch.randn((4096, 4096), device=device, dtype=torch.float16).to(torch.float8_e4m3fn)
        bf8 = torch.randn((4096, 4096), device=device, dtype=torch.float16).to(torch.float8_e4m3fn).t()
        sa = torch.tensor(1.0, device=device, dtype=torch.float32)
        sb = torch.tensor(1.0, device=device, dtype=torch.float32)
        st_f8 = bench_cuda_op(lambda: torch._scaled_mm(af8, bf8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16), prewarm_ms=200.0)
        st_f8["event_tflops"] = round((2.0 * 4096 ** 3) / (st_f8["event_us"] * 1e6), 2)
        st_f8["supported"] = True
        dtype_peaks["fp8_e4m3_4096"] = st_f8
        del af8, bf8
    except Exception as exc:
        dtype_peaks["fp8_e4m3_4096"] = {"supported": False, "error": str(exc)[:200]}
    torch.cuda.empty_cache()
    time.sleep(2.0)

    # 2. Sustained 6-second 8192^3 FP16 GEMM Power-Wall & Thermal Telemetry Check
    sustained: Dict[str, Any] = {}
    a8 = torch.randn((8192, 8192), device=device, dtype=torch.float16)
    b8 = torch.randn((8192, 8192), device=device, dtype=torch.float16)
    c8 = torch.empty((8192, 8192), device=device, dtype=torch.float16)
    smi_trace: List[Dict[str, float]] = []
    stop_flag = False

    def poll_smi():
        while not stop_flag:
            smi_trace.append(query_smi(dev))
            time.sleep(0.35)

    poller = threading.Thread(target=poll_smi, daemon=True)
    poller.start()
    # 200ms prewarm
    t_pre = time.perf_counter()
    while (time.perf_counter() - t_pre) < 0.25:
        torch.matmul(a8, b8, out=c8)
    torch.cuda.synchronize()

    iters_tflops: List[float] = []
    t_win0 = time.perf_counter()
    while (time.perf_counter() - t_win0) < 6.0:
        t0 = time.perf_counter()
        for _ in range(4):
            torch.matmul(a8, b8, out=c8)
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0
        iters_tflops.append((4.0 * 2.0 * 8192 ** 3) / (dt_s * 1e12))
    stop_flag = True
    poller.join(timeout=2.0)
    del a8, b8, c8
    torch.cuda.empty_cache()

    q_len = max(1, len(iters_tflops) // 4)
    sustained = {
        "window_sec": 6.0,
        "median_wall_tflops": round(median(iters_tflops), 2),
        "first_quarter_tflops": round(median(iters_tflops[:q_len]), 2),
        "last_quarter_tflops": round(median(iters_tflops[-q_len:]), 2),
        "max_power_w": max((x["power_w"] for x in smi_trace), default=0.0),
        "max_temp_c": max((x["temp_c"] for x in smi_trace), default=0.0),
        "sm_mhz_samples": [x["sm_mhz"] for x in smi_trace if x["sm_mhz"] > 0],
    }
    time.sleep(2.0)

    # 3. GEMM Misaligned Offset Check (offset = 0, 1, 2, 4, 8 elements on 1024^3 FP16)
    align_check: Dict[str, Any] = {}
    base_a = torch.randn(1024 * 1024 + 64, device=device, dtype=torch.float16)
    base_b = torch.randn(1024 * 1024 + 64, device=device, dtype=torch.float16)
    for off in [0, 1, 2, 4, 8]:
        try:
            va = base_a[off:off + 1024 * 1024].view(1024, 1024)
            vb = base_b[off:off + 1024 * 1024].view(1024, 1024)
            st = bench_cuda_op(lambda: torch.matmul(va, vb), prewarm_ms=80.0, max_rounds=9)
            align_check[str(off)] = {"ok": True, "event_us": st["event_us"],
                                     "tflops": round((2.0 * 1024 ** 3) / (st["event_us"] * 1e6), 2)}
        except Exception as exc:
            align_check[str(off)] = {"ok": False, "error": str(exc)[:180]}
    del base_a, base_b

    # 4. SFU Accuracy & CVT Throughput
    x_large = torch.linspace(100.0, 100000.0, 1048576, device=device, dtype=torch.float32)
    sin_gpu = torch.sin(x_large).cpu().to(torch.float64)
    sin_ref = torch.sin(x_large.cpu().to(torch.float64))
    sin_max_err = float((sin_gpu - sin_ref).abs().max().item())

    x_cvt = torch.randn(16 * 1048576, device=device, dtype=torch.float32)
    cvt_f16 = bench_cuda_op(lambda: x_cvt.to(torch.float16), prewarm_ms=150.0)
    cvt_bf16 = bench_cuda_op(lambda: x_cvt.to(torch.bfloat16), prewarm_ms=100.0)
    cvt_i8 = bench_cuda_op(lambda: x_cvt.to(torch.int8), prewarm_ms=100.0)
    cvt_res = {
        "fp32_to_fp16_gelem_s": round((16 * 1048576) / (cvt_f16["event_us"] * 1e3), 2),
        "fp32_to_bf16_gelem_s": round((16 * 1048576) / (cvt_bf16["event_us"] * 1e3), 2),
        "fp32_to_int8_gelem_s": round((16 * 1048576) / (cvt_i8["event_us"] * 1e3), 2),
        "sin_large_angle_max_err": sin_max_err,
    }
    del x_large, x_cvt

    # 5. Dual-Stream DMA (H2D / D2H / D2D) + Compute (4096^3 FP16 GEMM) Overlap
    h_pin = torch.empty((64 * 1024 * 1024 // 4,), dtype=torch.float32, pin_memory=True)
    d_xfer = torch.empty_like(h_pin, device=device)
    d_xfer2 = torch.empty_like(h_pin, device=device)
    ga = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    gb = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    gc = torch.empty((4096, 4096), device=device, dtype=torch.float16)
    s_comp = torch.cuda.Stream(device=device)
    s_dma = torch.cuda.Stream(device=device)

    solo_gemm = bench_cuda_op(lambda: torch.matmul(ga, gb, out=gc), prewarm_ms=150.0)
    solo_h2d = bench_cuda_op(lambda: d_xfer.copy_(h_pin, non_blocking=True), prewarm_ms=100.0)
    solo_d2d = bench_cuda_op(lambda: d_xfer2.copy_(d_xfer, non_blocking=True), prewarm_ms=100.0)

    def run_overlap_h2d():
        with torch.cuda.stream(s_dma):
            d_xfer.copy_(h_pin, non_blocking=True)
        with torch.cuda.stream(s_comp):
            for _ in range(4):
                torch.matmul(ga, gb, out=gc)
        s_dma.synchronize()
        s_comp.synchronize()

    ov_h2d = bench_cuda_op(run_overlap_h2d, prewarm_ms=100.0, max_rounds=9)

    def run_overlap_d2d():
        with torch.cuda.stream(s_dma):
            for _ in range(8):
                d_xfer2.copy_(d_xfer, non_blocking=True)
        with torch.cuda.stream(s_comp):
            for _ in range(4):
                torch.matmul(ga, gb, out=gc)
        s_dma.synchronize()
        s_comp.synchronize()

    ov_d2d = bench_cuda_op(run_overlap_d2d, prewarm_ms=100.0, max_rounds=9)
    del h_pin, d_xfer, d_xfer2, ga, gb, gc
    torch.cuda.empty_cache()

    out["gemm_fp16_square_fwd"] = fp16_sq_fwd
    out["gemm_fp16_square_rev"] = fp16_sq_rev
    out["gemm_fp16_decode_m"] = decode_fp16
    out["gemm_multi_dtype_peaks"] = dtype_peaks
    out["sustained_6s_power_wall_8192_fp16"] = sustained
    out["gemm_misaligned_offset_check"] = align_check
    out["sfu_and_cvt"] = cvt_res
    out["dma_compute_overlap"] = {
        "solo_gemm_4096_us": solo_gemm["event_us"],
        "solo_h2d_64mib_us": solo_h2d["wall_us"],
        "solo_d2d_64mib_us": solo_d2d["event_us"],
        "concurrent_h2d_plus_4xgemm_wall_us": ov_h2d["wall_us"],
        "concurrent_8xd2d_plus_4xgemm_wall_us": ov_d2d["wall_us"],
    }
    return out


def run_p2p_suite() -> Dict[str, Any]:
    if torch.cuda.device_count() < 2:
        return {"available": False}
    print("[PLAN] Dual-GPU NV2 P2P Suite (GPU0 <-> GPU1): 20 grid points, est ~12s", flush=True)
    d0 = torch.device("cuda:0")
    d1 = torch.device("cuda:1")
    can01 = bool(torch.cuda.can_device_access_peer(0, 1))
    can10 = bool(torch.cuda.can_device_access_peer(1, 0))

    s0 = torch.cuda.Stream(device=d0)
    s1 = torch.cuda.Stream(device=d1)
    sizes_mb = [1, 4, 16, 64, 256]
    p2p_table: Dict[str, Any] = {}

    for mb in sizes_mb:
        n_el = (mb * 1024 * 1024) // 4
        a0 = torch.randn(n_el, device=d0, dtype=torch.float32)
        b1 = torch.empty(n_el, device=d1, dtype=torch.float32)
        a1 = torch.randn(n_el, device=d1, dtype=torch.float32)
        b0 = torch.empty(n_el, device=d0, dtype=torch.float32)

        def uni_01():
            with torch.cuda.stream(s0):
                b1.copy_(a0, non_blocking=True)
            s0.synchronize()

        def uni_10():
            with torch.cuda.stream(s1):
                b0.copy_(a1, non_blocking=True)
            s1.synchronize()

        def bidir():
            with torch.cuda.stream(s0):
                b1.copy_(a0, non_blocking=True)
            with torch.cuda.stream(s1):
                b0.copy_(a1, non_blocking=True)
            s0.synchronize()
            s1.synchronize()

        # Prewarm 200ms
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < 0.2:
            bidir()

        u01_samples, u10_samples, bi_samples = [], [], []
        for _ in range(9):
            torch.cuda.synchronize()
            t = time.perf_counter(); uni_01(); u01_samples.append((time.perf_counter() - t) * 1e6)
            t = time.perf_counter(); uni_10(); u10_samples.append((time.perf_counter() - t) * 1e6)
            t = time.perf_counter(); bidir(); bi_samples.append((time.perf_counter() - t) * 1e6)

        err01 = float((b1.cpu() - a0.cpu()).abs().max().item())
        err10 = float((b0.cpu() - a1.cpu()).abs().max().item())
        bytes_dir = mb * 1024.0 * 1024.0
        u01_us = median(u01_samples)
        u10_us = median(u10_samples)
        bi_us = median(bi_samples)
        p2p_table[f"{mb}MiB"] = {
            "uni_0to1_us": round(u01_us, 2),
            "uni_1to0_us": round(u10_us, 2),
            "bidir_wall_us": round(bi_us, 2),
            "uni_0to1_gbs": round(bytes_dir / (u01_us * 1e3), 2),
            "uni_1to0_gbs": round(bytes_dir / (u10_us * 1e3), 2),
            "bidir_agg_gbs": round((2.0 * bytes_dir) / (bi_us * 1e3), 2),
            "bidir_gain_ratio": round(((2.0 * bytes_dir) / (bi_us * 1e3)) / (bytes_dir / (u01_us * 1e3)), 3),
            "max_err": max(err01, err10),
        }
        del a0, b1, a1, b0
    torch.cuda.empty_cache()
    return {"available": True, "can_access_peer_01": can01, "can_access_peer_10": can10, "p2p_nv2": p2p_table}


def _pccl_worker(rank: int, world_size: int, out_file: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29541"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, device_id=device)

    sizes_bytes = [1024, 65536, 1048576, 2097152, 4194304, 16777216, 67108864, 268435456]
    ar_results: Dict[str, Any] = {}

    for sz in sizes_bytes:
        n_el = sz // 4
        buf = torch.full((n_el,), float(rank + 1), device=device, dtype=torch.float32)
        # Deterministic warmup count identical on all ranks (prevents collective sequence mismatch!)
        w_iters = 200 if sz <= 1048576 else (48 if sz <= 16777216 else 14)
        dist.barrier()
        for _ in range(w_iters):
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        # Verify correctness on fresh tensor
        buf.fill_(float(rank + 1))
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        expected = float(world_size * (world_size + 1) // 2)
        max_err = float((buf - expected).abs().max().item())

        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        ev_us, wall_us = [], []
        for _ in range(11):
            dist.barrier()
            torch.cuda.synchronize()
            w0 = time.perf_counter()
            e0.record()
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            e1.record()
            torch.cuda.synchronize()
            w1 = time.perf_counter()
            ev_us.append(e0.elapsed_time(e1) * 1000.0)
            wall_us.append((w1 - w0) * 1e6)

        med_ev = median(ev_us)
        med_wall = median(wall_us)
        algbw_ev = sz / (med_ev * 1e3)
        algbw_wall = sz / (med_wall * 1e3)
        busbw_ev = algbw_ev * (2.0 * (world_size - 1) / world_size)
        if rank == 0:
            ar_results[str(sz)] = {
                "event_us": round(med_ev, 2),
                "wall_us": round(med_wall, 2),
                "event_algbw_gbs": round(algbw_ev, 2),
                "wall_algbw_gbs": round(algbw_wall, 2),
                "event_busbw_gbs": round(busbw_ev, 2),
                "max_err": max_err,
            }
        del buf

    # Compute + AllReduce Dual-Stream Overlap (4096^3 FP16 GEMM + 64 MiB AllReduce)
    ga = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    gb = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    gc = torch.empty((4096, 4096), device=device, dtype=torch.float16)
    comm_buf = torch.ones((67108864 // 4,), device=device, dtype=torch.float32)
    s_comp = torch.cuda.Stream(device=device)
    s_comm = torch.cuda.Stream(device=device)

    for _ in range(5):
        torch.matmul(ga, gb, out=gc)
        dist.all_reduce(comm_buf)
    torch.cuda.synchronize()

    solo_g, solo_c, ov_both = [], [], []
    for _ in range(9):
        dist.barrier(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        torch.matmul(ga, gb, out=gc)
        torch.cuda.synchronize()
        solo_g.append((time.perf_counter() - t0) * 1e6)

        dist.barrier(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        dist.all_reduce(comm_buf)
        torch.cuda.synchronize()
        solo_c.append((time.perf_counter() - t0) * 1e6)

        dist.barrier(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.cuda.stream(s_comm):
            dist.all_reduce(comm_buf)
        with torch.cuda.stream(s_comp):
            torch.matmul(ga, gb, out=gc)
        s_comm.synchronize()
        s_comp.synchronize()
        ov_both.append((time.perf_counter() - t0) * 1e6)

    if rank == 0:
        payload = {
            f"allreduce_{world_size}gpu": ar_results,
            "gemm4096_allreduce64m_overlap": {
                "solo_gemm_us": round(median(solo_g), 2),
                "solo_ar64m_us": round(median(solo_c), 2),
                "concurrent_wall_us": round(median(ov_both), 2),
                "stretch_vs_max": round(median(ov_both) / max(median(solo_g), median(solo_c)), 3),
            },
        }
        with open(out_file, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)

    dist.destroy_process_group()


def main():
    import subprocess
    import sys
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/xuzc/reverse_calibrator/ppu_lib_comm_results.json")
    parser.add_argument("--pccl-only", default="")
    args = parser.parse_args()

    if args.pccl_only:
        mp.spawn(_pccl_worker, args=(2, args.pccl_only), nprocs=2, join=True)
        return

    res: Dict[str, Any] = {}
    res["single_gpu"] = run_single_gpu_suite(0)
    res["p2p"] = run_p2p_suite()
    # Persist single-GPU & P2P results immediately before launching isolated PCCL child!
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=2)

    if torch.cuda.device_count() >= 2:
        print("[PLAN] 2-GPU PCCL/NCCL AllReduce & Overlap Suite: 9 grid points, est ~15s", flush=True)
        tmp_ar = args.out + ".ar.tmp"
        if os.path.exists(tmp_ar):
            os.remove(tmp_ar)
        torch.cuda.empty_cache()
        cp = subprocess.run([sys.executable, os.path.abspath(__file__), "--pccl-only", tmp_ar], timeout=120)
        if cp.returncode == 0 and os.path.exists(tmp_ar):
            with open(tmp_ar, "r", encoding="utf-8") as fp:
                res["collectives"] = json.load(fp)
            os.remove(tmp_ar)
        else:
            res["collectives_error"] = f"pccl subprocess rc={cp.returncode}"

    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=2)
    print(f"[DONE] PPU Library & Interconnect Suite -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
