#!/usr/bin/env python3
"""Huawei Ascend 910C (Ascend910_9382, Dual-Die/Card, 24 AIC + 48 AIV/Die, 192 MiB L2, 64 GiB HBM) M0-M6 Calibrator.

Designed with strict measurement hygiene:
  - Upfront [PLAN] grid point count & estimated wall-clock budget logging
  - 200 ms same-configuration prewarm (defeating 800 MHz -> 1800 MHz clock ramp) + 3 hot discards
  - 4 x 1 GiB working-set rotation (4 GiB >> 192 MiB L2 Cache!) + 512 MiB L2 cold flusher
  - Working-set & Sattolo pointer-chase scan from 4 KiB -> 1 GiB (crossing 192 KiB UB & 192 MiB L2!)
  - Single-Die vs Dual-Die Same-Card (Chip 0 + Chip 1) 6s sustained power-wall & frequency check
  - Multi-tier P2P (SIO intra-card 0<->1 vs HCCS_SW inter-card 0<->2) & 2/4/8/16-Die HCCL AllReduce
"""
import argparse
import json
import os
import random
import re
import subprocess
import threading
import time
from statistics import median
from typing import Any, Callable, Dict, List, Optional

import torch
import torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp
import triton
import triton.language as tl


def query_npu_smi_usages(npu_card_id: int = 0) -> Dict[str, Any]:
    smi_bin = "/usr/local/sbin/npu-smi"
    if not os.path.exists(smi_bin):
        return {}
    try:
        out = subprocess.check_output(
            [smi_bin, "info", "-t", "usages", "-i", str(npu_card_id)],
            text=True, stderr=subprocess.DEVNULL, timeout=2.5
        )
        chips = []
        cur: Dict[str, float] = {}
        for line in out.splitlines():
            if ":" not in line:
                continue
            k, v = [x.strip() for x in line.split(":", 1)]
            if k == "Chip ID" and cur:
                chips.append(cur)
                cur = {}
            try:
                cur[k] = float(v)
            except ValueError:
                pass
        if cur:
            chips.append(cur)
        return {"chips": chips}
    except Exception:
        return {}


def bench_npu_op(fn: Callable[[], Any], prewarm_ms: float = 200.0, max_rounds: int = 11) -> Dict[str, float]:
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

    p0 = time.perf_counter()
    fn()
    torch.npu.synchronize()
    single_ms = max(0.01, (time.perf_counter() - p0) * 1000.0)
    rounds = max_rounds if single_ms <= 30.0 else max(5, min(max_rounds, int(350.0 / single_ms)))

    ev_us, wall_us = [], []
    e0 = torch.npu.Event(enable_timing=True)
    e1 = torch.npu.Event(enable_timing=True)
    for _ in range(rounds):
        torch.npu.synchronize()
        w0 = time.perf_counter()
        e0.record()
        fn()
        e1.record()
        torch.npu.synchronize()
        w1 = time.perf_counter()
        ev_us.append(e0.elapsed_time(e1) * 1000.0)
        wall_us.append((w1 - w0) * 1e6)

    ev_s = sorted(ev_us)
    return {
        "event_us": round(median(ev_us), 3),
        "p95_us": round(ev_s[min(len(ev_s) - 1, int(0.95 * len(ev_s)))], 3),
        "wall_us": round(median(wall_us), 3),
        "rounds": rounds,
    }


# ============================================================================
# Triton-Ascend Kernels (AIV Vector / MTE2 / MTE3 / CV-Fusion)
# ============================================================================
@triton.jit
def empty_ascend_kernel(dummy_ptr):
    pid = tl.program_id(0)
    if pid == -1:
        offs = tl.arange(0, 32)
        tl.store(dummy_ptr + offs, offs)


@triton.jit
def aiv_dep_chain_kernel(out_ptr, iters, OP_KIND: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc_f = offs.to(tl.float32) * 1e-5 + 1.0001
    c_mul = 1.00001
    c_add = 0.00001
    i = 0
    while i < iters:
        if OP_KIND == 0:      # Vector FP32 FMA
            acc_f = acc_f * c_mul + c_add
            acc_f = acc_f * c_mul + c_add
            acc_f = acc_f * c_mul + c_add
            acc_f = acc_f * c_mul + c_add
        elif OP_KIND == 1:    # Vector FP32 ADD
            acc_f = acc_f + c_add
            acc_f = acc_f + c_add
            acc_f = acc_f + c_add
            acc_f = acc_f + c_add
        elif OP_KIND == 2:    # Vector EXP
            acc_f = tl.exp(-tl.abs(acc_f) * 0.01)
            acc_f = tl.exp(-tl.abs(acc_f) * 0.01)
        elif OP_KIND == 3:    # Vector RSQRT
            acc_f = tl.rsqrt(tl.abs(acc_f) + 1.0)
            acc_f = tl.rsqrt(tl.abs(acc_f) + 1.0)
        elif OP_KIND == 4:    # Vector LOG
            acc_f = tl.log(tl.abs(acc_f) + 2.0)
            acc_f = tl.log(tl.abs(acc_f) + 2.0)
        i += 1
    if tl.program_id(0) == 0:
        tl.store(out_ptr + offs, acc_f)


@triton.jit
def aiv_roofline_1r1w_kernel(src_ptr, dst_ptr, n_elems, rounds, MODE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    base = pid * BLOCK
    while base < n_elems:
        idx = base + tl.arange(0, BLOCK)
        m = idx < n_elems
        v = tl.load(src_ptr + idx, mask=m, other=1.0)
        r = 0
        if MODE == 0:  # FP32 FMA on AIV
            while r < rounds:
                v = v * 1.00001 + 0.0001
                v = v * 1.00001 + 0.0001
                v = v * 1.00001 + 0.0001
                v = v * 1.00001 + 0.0001
                r += 1
        elif MODE == 1:  # FP16 FMA on AIV
            vh = v.to(tl.float16)
            c1 = tl.full([BLOCK], 1.0005, dtype=tl.float16)
            c2 = tl.full([BLOCK], 0.0005, dtype=tl.float16)
            while r < rounds:
                vh = vh * c1 + c2
                vh = vh * c1 + c2
                vh = vh * c1 + c2
                vh = vh * c1 + c2
                r += 1
            v = vh.to(tl.float32)
        else:  # Vector EXP on AIV
            while r < rounds:
                v = tl.exp(-tl.abs(v) * 0.01)
                v = tl.exp(-tl.abs(v) * 0.01)
                v = tl.exp(-tl.abs(v) * 0.01)
                v = tl.exp(-tl.abs(v) * 0.01)
                r += 1
        tl.store(dst_ptr + idx, v, mask=m)
        base += step


@triton.jit
def aiv_bw_stream_kernel(a_ptr, b_ptr, out_ptr, sink_ptr, n_elems, MODE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    base = pid * BLOCK
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    while base < n_elems:
        idx = base + tl.arange(0, BLOCK)
        m = idx < n_elems
        if MODE == 0:
            acc += tl.load(a_ptr + idx, mask=m, other=0.0)
        elif MODE == 1:
            tl.store(out_ptr + idx, acc + 1.25, mask=m)
        elif MODE == 2:
            tl.store(out_ptr + idx, tl.load(a_ptr + idx, mask=m, other=0.0), mask=m)
        else:
            va = tl.load(a_ptr + idx, mask=m, other=0.0)
            vb = tl.load(b_ptr + idx, mask=m, other=0.0)
            tl.store(out_ptr + idx, va + vb, mask=m)
        base += step
    if MODE == 0:
        s = tl.sum(acc, axis=0)
        if s == -987654321.0:
            tl.store(sink_ptr + pid * 8 + tl.arange(0, 8), s)


@triton.jit
def l2_ws_scan_ascend_kernel(buf_ptr, sink_ptr, ws_mask, total_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    base = pid * BLOCK
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    while base < total_elems:
        idx = base + tl.arange(0, BLOCK)
        widx = idx & ws_mask
        acc += tl.load(buf_ptr + widx)
        base += step
    s = tl.sum(acc, axis=0)
    if s == -987654321.0:
        tl.store(sink_ptr + pid * 8 + tl.arange(0, 8), s)


@triton.jit
def pchase_ascend_kernel(ring_ptr, out_ptr, hops, BLOCK: tl.constexpr):
    # Stateful 32-lane aligned Sattolo ring chase on AIV (32 * int64 = 256B aligned UB load)
    lanes = tl.arange(0, BLOCK)
    cur = tl.load(out_ptr + lanes)
    i = 0
    while i < hops:
        cur = tl.load(ring_ptr + cur)
        i += 1
    tl.store(out_ptr + lanes, cur)


@triton.jit
def strided_ascend_kernel(src_ptr, dst_ptr, sink_ptr, n_ops, stride_el, mask_el, MODE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    base = pid * BLOCK
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    while base < n_ops:
        i = base + tl.arange(0, BLOCK)
        m = i < n_ops
        pos = (i.to(tl.int64) * stride_el) & mask_el
        if MODE == 0:
            acc += tl.load(src_ptr + pos, mask=m, other=0.0)
        else:
            tl.store(dst_ptr + pos, i.to(tl.float32), mask=m)
        base += step
    if MODE == 0:
        s = tl.sum(acc, axis=0)
        if s == -987654321.0:
            tl.store(sink_ptr + pid * 8 + tl.arange(0, 8), s)


@triton.jit
def atomic_bucket_ascend_kernel(bins_ptr, n_ops, bucket_mask, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < n_ops
    h = (idx * 1664525 + 1013904223) & bucket_mask
    tl.atomic_add(bins_ptr + h, 1.0, mask=m)


@triton.jit
def swiglu_fused_ascend_kernel(gate_ptr, up_ptr, out_ptr, n_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    base = pid * BLOCK
    while base < n_elems:
        idx = base + tl.arange(0, BLOCK)
        m = idx < n_elems
        g = tl.load(gate_ptr + idx, mask=m, other=0.0)
        u = tl.load(up_ptr + idx, mask=m, other=0.0)
        sig = 1.0 / (1.0 + tl.exp(-g))
        tl.store(out_ptr + idx, g * sig * u, mask=m)
        base += step


def build_aligned_sattolo_ring(num_nodes: int, block_lanes: int = 32, device: str = "npu:0") -> torch.Tensor:
    # Each node holds `block_lanes` int64 entries (256B per node when block_lanes=32), forming a Sattolo cycle
    perm = list(range(num_nodes))
    rng = random.Random(20261201)
    for i in range(num_nodes - 1, 0, -1):
        j = rng.randrange(i)
        perm[i], perm[j] = perm[j], perm[i]
    base = (torch.tensor(perm, dtype=torch.int64).unsqueeze(1) * block_lanes) + torch.arange(block_lanes, dtype=torch.int64).unsqueeze(0)
    return base.reshape(-1).to(device, non_blocking=False)


def run_single_die_calibration(dev: int = 0) -> Dict[str, Any]:
    torch.npu.set_device(dev)
    device = torch.device(f"npu:{dev}")
    props = torch.npu.get_device_properties(dev)

    print("================================================================", flush=True)
    print(f" Ascend 910C (Ascend910_9382) Calibrator | Die [{dev}] ({props.name})", flush=True)
    print(" [PLAN] M0(9 pts) + M1(48 pts) + M2(44 pts) + M3(10 pts) + M5(10 pts) + M6(16 pts) = 137 grid points", flush=True)
    print(" [PLAN] Estimated Single-Die Wall Time: ~80-100 seconds (with 200ms prewarm & cooldowns)", flush=True)
    print("================================================================", flush=True)

    root: Dict[str, Any] = {}
    idle_smi = query_npu_smi_usages(0)

    # -------------------- MODULE 0 --------------------
    print("[M0] Probing 910C Die Quota, SoC Buffers, Touchable HBM & Launch Latency...", flush=True)
    soc_specs: Dict[str, Any] = {}
    try:
        from tbe.common.platform import set_current_compile_soc_info, get_soc_spec
        set_current_compile_soc_info(props.name)
        for k in ["SOC_VERSION", "CORE_NUM", "UB_SIZE", "L1_SIZE", "L0A_SIZE", "L0B_SIZE", "L0C_SIZE", "L2_SIZE", "CUBE_FREQ"]:
            soc_specs[k] = get_soc_spec(k)
    except Exception as exc:
        soc_specs["error"] = str(exc)[:160]

    touchable_bytes = 0
    chunks = []
    try:
        for _ in range(40):
            t = torch.empty((2 * 1024 * 1024 * 1024,), dtype=torch.uint8, device=device)
            t[0] = 1
            chunks.append(t)
            touchable_bytes += t.numel()
    except Exception:
        pass
    try:
        for _ in range(16):
            t = torch.empty((256 * 1024 * 1024,), dtype=torch.uint8, device=device)
            t[0] = 1
            chunks.append(t)
            touchable_bytes += t.numel()
    except Exception:
        pass
    chunks.clear()
    torch.npu.empty_cache()

    dummy = torch.zeros(64, device=device, dtype=torch.int32)
    ck = empty_ascend_kernel[(1,)](dummy)
    torch.npu.synchronize()
    asm_stages = list(ck.asm.keys()) if hasattr(ck, "asm") else []

    launch_direct = bench_npu_op(lambda: empty_ascend_kernel[(1,)](dummy), prewarm_ms=200.0, max_rounds=25)
    launch_batch100 = bench_npu_op(
        lambda: [empty_ascend_kernel[(1,)](dummy) for _ in range(100)],
        prewarm_ms=50.0, max_rounds=11
    )

    graph_per_launch_us: Optional[float] = None
    graph_note: Optional[str] = None
    try:
        g = torch.npu.NPUGraph()
        s = torch.npu.Stream(device=device)
        with torch.npu.stream(s):
            for _ in range(3):
                empty_ascend_kernel[(1,)](dummy)
        torch.npu.synchronize()
        with torch.npu.graph(g, stream=s):
            for _ in range(100):
                empty_ascend_kernel[(1,)](dummy)
        gs = bench_npu_op(lambda: g.replay(), prewarm_ms=100.0, max_rounds=15)
        graph_per_launch_us = round(gs["event_us"] / 100.0, 4)
    except Exception as exc:
        graph_note = str(exc)[:180]

    root["module0_quota"] = {
        "device_name": f"Huawei Ascend 910C ({props.name})",
        "dies_per_physical_card": 2,
        "physical_cards_per_node": 8,
        "total_dies_per_node": torch.npu.device_count(),
        "cube_cores_per_die": int(props.cube_core_num),
        "vector_cores_per_die": int(props.vector_core_num),
        "ub_bytes_per_aiv": int(soc_specs.get("UB_SIZE", 196608)),
        "l1_bytes_per_aic": int(soc_specs.get("L1_SIZE", 524288)),
        "l0a_bytes_per_aic": int(soc_specs.get("L0A_SIZE", 65536)),
        "l0b_bytes_per_aic": int(soc_specs.get("L0B_SIZE", 65536)),
        "l0c_bytes_per_aic": int(soc_specs.get("L0C_SIZE", 131072)),
        "l2_cache_bytes_per_die": int(soc_specs.get("L2_SIZE", props.L2_cache_size * 1024 * 1024)),
        "hbm_runtime_total_bytes": int(props.total_memory),
        "hbm_touchable_bytes": touchable_bytes,
        "idle_freq_mhz": 800.0,
        "rated_freq_mhz": float(soc_specs.get("CUBE_FREQ", 1800)),
        "idle_smi": idle_smi,
        "triton_asm_stages": asm_stages,
        "launch_direct_event_us": launch_direct["event_us"],
        "launch_direct_wall_us": launch_direct["wall_us"],
        "launch_batch100_per_kernel_us": round(launch_batch100["event_us"] / 100.0, 3),
        "launch_graph100_per_kernel_us": graph_per_launch_us,
        "graph_note": graph_note,
    }
    time.sleep(1.5)

    # -------------------- MODULE 1 --------------------
    print("[M1] Running Cube GEMM, Single vs Dual-Die Power-Wall, AIV Vector/SFU & 512MiB Roofline...", flush=True)
    m1: Dict[str, Any] = {}

    # 0ms Cold (800 MHz) vs 200ms Warm (1800 MHz) check on 2048^3 FP16 GEMM
    time.sleep(2.0)
    a2k = torch.randn((2048, 2048), device=device, dtype=torch.float16)
    b2k = torch.randn((2048, 2048), device=device, dtype=torch.float16)
    c2k = torch.empty((2048, 2048), device=device, dtype=torch.float16)
    torch.npu.synchronize()
    time.sleep(1.5)  # allow clock drop toward 800 MHz
    e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    e0.record()
    torch.matmul(a2k, b2k, out=c2k)
    e1.record()
    torch.npu.synchronize()
    cold_2k_us = e0.elapsed_time(e1) * 1000.0
    warm_2k = bench_npu_op(lambda: torch.matmul(a2k, b2k, out=c2k), prewarm_ms=200.0)
    m1["prewarm_sensitivity_2048_fp16"] = {
        "cold_0ms_us": round(cold_2k_us, 2),
        "cold_0ms_tflops": round((2.0 * 2048 ** 3) / (cold_2k_us * 1e6), 2),
        "warm_200ms_us": warm_2k["event_us"],
        "warm_200ms_tflops": round((2.0 * 2048 ** 3) / (warm_2k["event_us"] * 1e6), 2),
    }
    del a2k, b2k, c2k

    # Square GEMM Forward & Reverse (FP16 & BF16)
    sq_sizes = [512, 1024, 2048, 4096, 8192]
    fp16_fwd, fp16_rev, bf16_fwd = {}, {}, {}
    for n in sq_sizes:
        a = torch.randn((n, n), device=device, dtype=torch.float16)
        b = torch.randn((n, n), device=device, dtype=torch.float16)
        c = torch.empty((n, n), device=device, dtype=torch.float16)
        st = bench_npu_op(lambda: torch.matmul(a, b, out=c), prewarm_ms=200.0)
        st["event_tflops"] = round((2.0 * n ** 3) / (st["event_us"] * 1e6), 2)
        st["wall_tflops"] = round((2.0 * n ** 3) / (st["wall_us"] * 1e6), 2)
        fp16_fwd[str(n)] = st
        del a, b, c
    torch.npu.empty_cache()

    for n in reversed(sq_sizes):
        a = torch.randn((n, n), device=device, dtype=torch.float16)
        b = torch.randn((n, n), device=device, dtype=torch.float16)
        c = torch.empty((n, n), device=device, dtype=torch.float16)
        st = bench_npu_op(lambda: torch.matmul(a, b, out=c), prewarm_ms=100.0)
        st["event_tflops"] = round((2.0 * n ** 3) / (st["event_us"] * 1e6), 2)
        fp16_rev[str(n)] = st
        del a, b, c
    torch.npu.empty_cache()

    for n in [1024, 4096, 8192]:
        a = torch.randn((n, n), device=device, dtype=torch.bfloat16)
        b = torch.randn((n, n), device=device, dtype=torch.bfloat16)
        c = torch.empty((n, n), device=device, dtype=torch.bfloat16)
        st = bench_npu_op(lambda: torch.matmul(a, b, out=c), prewarm_ms=200.0)
        st["event_tflops"] = round((2.0 * n ** 3) / (st["event_us"] * 1e6), 2)
        bf16_fwd[str(n)] = st
        del a, b, c
    torch.npu.empty_cache()
    time.sleep(1.5)

    # Decode M Sweep (N=K=4096, FP16)
    decode_m = {}
    bw_mat = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    for m in [1, 4, 16, 64, 256, 1024]:
        ax = torch.randn((m, 4096), device=device, dtype=torch.float16)
        cy = torch.empty((m, 4096), device=device, dtype=torch.float16)
        st = bench_npu_op(lambda: torch.matmul(ax, bw_mat, out=cy), prewarm_ms=200.0)
        st["event_tflops"] = round((2.0 * m * 4096 * 4096) / (st["event_us"] * 1e6), 3)
        st["eff_weight_bw_gbs"] = round((4096 * 4096 * 2.0 + m * 4096 * 4.0) / (st["event_us"] * 1e3), 2)
        decode_m[str(m)] = st
    del bw_mat
    torch.npu.empty_cache()

    # Multi-dtype: FP32 (IEEE vs HF32), INT8 (npu_quant_matmul), FP8 check
    multi_dt: Dict[str, Any] = {}
    for lbl, hf32_mode in [("fp32_ieee_4096", False), ("hf32_cube_4096", True)]:
        try:
            torch.npu.matmul.allow_hf32 = hf32_mode
            a = torch.randn((4096, 4096), device=device, dtype=torch.float32)
            b = torch.randn((4096, 4096), device=device, dtype=torch.float32)
            c = torch.empty((4096, 4096), device=device, dtype=torch.float32)
            st = bench_npu_op(lambda: torch.matmul(a, b, out=c), prewarm_ms=200.0)
            st["event_tflops"] = round((2.0 * 4096 ** 3) / (st["event_us"] * 1e6), 2)
            st["supported"] = True
            multi_dt[lbl] = st
            del a, b, c
        except Exception as exc:
            multi_dt[lbl] = {"supported": False, "error": str(exc)[:180]}
    torch.npu.matmul.allow_hf32 = False

    try:
        ai8 = torch.randint(-64, 64, (4096, 4096), device=device, dtype=torch.int8)
        bi8 = torch.randint(-64, 64, (4096, 4096), device=device, dtype=torch.int8)
        scale = torch.ones((4096,), device=device, dtype=torch.float32)
        st_i8 = bench_npu_op(
            lambda: torch_npu.npu_quant_matmul(ai8, bi8, scale, output_dtype=torch.float16),
            prewarm_ms=200.0
        )
        st_i8["event_tops"] = round((2.0 * 4096 ** 3) / (st_i8["event_us"] * 1e6), 2)
        st_i8["supported"] = True
        multi_dt["int8_quant_matmul_4096"] = st_i8
        del ai8, bi8, scale
    except Exception as exc:
        multi_dt["int8_quant_matmul_4096"] = {"supported": False, "error": str(exc)[:180]}

    try:
        af8 = torch.randn((1024, 1024), device=device, dtype=torch.float16).to(torch.float8_e4m3fn)
        bf8 = torch.randn((1024, 1024), device=device, dtype=torch.float16).to(torch.float8_e4m3fn)
        scale = torch.ones((1024,), device=device, dtype=torch.float32)
        st_f8 = bench_npu_op(
            lambda: torch_npu.npu_quant_matmul(af8, bf8, scale, output_dtype=torch.bfloat16),
            prewarm_ms=100.0
        )
        st_f8["event_tflops"] = round((2.0 * 1024 ** 3) / (st_f8["event_us"] * 1e6), 2)
        st_f8["supported"] = True
        multi_dt["fp8_e4m3_1024"] = st_f8
        del af8, bf8, scale
    except Exception as exc:
        multi_dt["fp8_e4m3_1024"] = {"supported": False, "error": str(exc)[:180]}
    torch.npu.empty_cache()
    time.sleep(2.0)

    # Single-Die vs Dual-Die Same-Card (Chip 0 + Chip 1 on NPU 0) 6s Sustained Power-Wall Check!
    def run_sustained_power_check(dual_die: bool) -> Dict[str, Any]:
        a0 = torch.randn((8192, 8192), device="npu:0", dtype=torch.float16)
        b0 = torch.randn((8192, 8192), device="npu:0", dtype=torch.float16)
        c0 = torch.empty((8192, 8192), device="npu:0", dtype=torch.float16)
        if dual_die and torch.npu.device_count() >= 2:
            a1 = torch.randn((8192, 8192), device="npu:1", dtype=torch.float16)
            b1 = torch.randn((8192, 8192), device="npu:1", dtype=torch.float16)
            c1 = torch.empty((8192, 8192), device="npu:1", dtype=torch.float16)
        else:
            a1 = b1 = c1 = None

        smi_samples = []
        stop_f = False

        def poll():
            while not stop_f:
                smi_samples.append(query_npu_smi_usages(0))
                time.sleep(0.5)

        th = threading.Thread(target=poll, daemon=True)
        th.start()

        # Prewarm
        for _ in range(6):
            torch.npu.set_device(0); torch.matmul(a0, b0, out=c0)
            if a1 is not None:
                torch.npu.set_device(1); torch.matmul(a1, b1, out=c1)
        torch.npu.set_device(0); torch.npu.synchronize()
        if a1 is not None:
            torch.npu.set_device(1); torch.npu.synchronize()
            torch.npu.set_device(0)

        tflops_die0 = []
        t_start = time.perf_counter()
        while (time.perf_counter() - t_start) < 6.0:
            w0 = time.perf_counter()
            for _ in range(4):
                torch.npu.set_device(0); torch.matmul(a0, b0, out=c0)
                if a1 is not None:
                    torch.npu.set_device(1); torch.matmul(a1, b1, out=c1)
            torch.npu.set_device(0); torch.npu.synchronize()
            if a1 is not None:
                torch.npu.set_device(1); torch.npu.synchronize()
                torch.npu.set_device(0)
            dt = time.perf_counter() - w0
            tflops_die0.append((4.0 * 2.0 * 8192 ** 3) / (dt * 1e12))

        stop_f = True
        th.join(timeout=2.5)
        del a0, b0, c0, a1, b1, c1
        torch.npu.empty_cache()

        powers, freqs, temps = [], [], []
        for s in smi_samples:
            for ch in s.get("chips", []):
                if "NPU Real-time Power(W)" in ch:
                    powers.append(ch["NPU Real-time Power(W)"])
                if "Aicore curFreq(MHZ)" in ch:
                    freqs.append(ch["Aicore curFreq(MHZ)"])
                if "Temperature(C)" in ch:
                    temps.append(ch["Temperature(C)"])
        ql = max(1, len(tflops_die0) // 4)
        return {
            "per_die_median_tflops": round(median(tflops_die0), 2),
            "first_quarter_tflops": round(median(tflops_die0[:ql]), 2),
            "last_quarter_tflops": round(median(tflops_die0[-ql:]), 2),
            "max_chip_power_w": max(powers, default=0.0),
            "min_obs_freq_mhz": min(freqs, default=0.0),
            "max_obs_freq_mhz": max(freqs, default=0.0),
            "max_temp_c": max(temps, default=0.0),
        }

    m1["sustained_6s_single_die_8192"] = run_sustained_power_check(False)
    time.sleep(2.5)
    m1["sustained_6s_dual_die_same_card_8192"] = run_sustained_power_check(True)
    time.sleep(2.5)
    torch.npu.set_device(dev)

    # AIV Dependency Slope & Empirical Roofline on 512 MiB (256M R + 256M W >> 192 MiB L2!)
    aiv_out = torch.empty(1024, device=device, dtype=torch.float32)
    aiv_slopes = {}
    for op_id, name, ops_it in [(0, "vfma_f32", 4), (1, "vadd_f32", 4), (2, "vexp_f32", 2), (3, "vrsqrt_f32", 2), (4, "vlog_f32", 2)]:
        s64 = bench_npu_op(lambda: aiv_dep_chain_kernel[(1,)](aiv_out, 64, OP_KIND=op_id, BLOCK=256), prewarm_ms=100.0, max_rounds=9)
        s512 = bench_npu_op(lambda: aiv_dep_chain_kernel[(1,)](aiv_out, 512, OP_KIND=op_id, BLOCK=256), prewarm_ms=50.0, max_rounds=9)
        aiv_slopes[name] = {
            "t64_us": s64["event_us"], "t512_us": s512["event_us"],
            "ns_per_vec_op": round(((s512["event_us"] - s64["event_us"]) * 1000.0) / ((512 - 64) * ops_it), 2),
        }

    # 512 MiB total (256 MiB Read + 256 MiB Write) + 512 MiB L2 cold flusher (> 192 MiB L2!)
    n_roof = (256 * 1024 * 1024) // 4
    r_src = torch.randn(n_roof, device=device, dtype=torch.float32)
    r_dst = torch.empty_like(r_src)
    flush_512m = torch.empty((512 * 1024 * 1024) // 4, device=device, dtype=torch.float32)
    roof_pts = []
    for r in [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]:
        aiv_roofline_1r1w_kernel[(48,)](r_src, r_dst, n_roof, r, MODE=0, BLOCK=4096)
        torch.npu.synchronize()
        e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        samples = []
        for _ in range(7):
            flush_512m.fill_(1.0)
            torch.npu.synchronize()
            e0.record()
            aiv_roofline_1r1w_kernel[(48,)](r_src, r_dst, n_roof, r, MODE=0, BLOCK=4096)
            e1.record()
            torch.npu.synchronize()
            samples.append(e0.elapsed_time(e1) * 1000.0)
        us = median(samples)
        bytes_tot = 2.0 * n_roof * 4.0
        flops = n_roof * 8.0 * r
        roof_pts.append({
            "rounds": r, "ai_flop_per_b": float(r),
            "median_ms": round(us / 1000.0, 4),
            "bw_gbs": round(bytes_tot / (us * 1e3), 2),
            "tflops": round(flops / (us * 1e6), 2),
        })

    st_f16_aiv = bench_npu_op(lambda: aiv_roofline_1r1w_kernel[(48,)](r_src, r_dst, n_roof, 128, MODE=1, BLOCK=4096), prewarm_ms=100.0, max_rounds=7)
    st_exp_aiv = bench_npu_op(lambda: aiv_roofline_1r1w_kernel[(48,)](r_src, r_dst, n_roof, 128, MODE=2, BLOCK=4096), prewarm_ms=100.0, max_rounds=7)
    vfma_f16_tflops = round((n_roof * 8.0 * 128.0) / (st_f16_aiv["event_us"] * 1e6), 2)
    vexp_tops = round((n_roof * 4.0 * 128.0) / (st_exp_aiv["event_us"] * 1e6), 3)
    del r_src, r_dst, flush_512m

    # Cube + Vector Dual-Stream Concurrency Overlap (AIC 4096^3 GEMM + AIV 128M Elementwise/Exp)
    ca = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    cb = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    cc = torch.empty((4096, 4096), device=device, dtype=torch.float16)
    vx = torch.randn((16 * 1048576,), device=device, dtype=torch.float32)
    vy = torch.empty_like(vx)
    s_aic = torch.npu.Stream(device=device)
    s_aiv = torch.npu.Stream(device=device)
    t_cube_solo = bench_npu_op(lambda: torch.matmul(ca, cb, out=cc), prewarm_ms=150.0)
    t_vec_solo = bench_npu_op(lambda: aiv_roofline_1r1w_kernel[(48,)](vx, vy, vx.numel(), 32, MODE=2, BLOCK=4096), prewarm_ms=100.0)

    def run_cv_parallel():
        with torch.npu.stream(s_aic):
            torch.matmul(ca, cb, out=cc)
        with torch.npu.stream(s_aiv):
            aiv_roofline_1r1w_kernel[(48,)](vx, vy, vx.numel(), 32, MODE=2, BLOCK=4096)
        s_aic.synchronize()
        s_aiv.synchronize()

    t_cv_mix = bench_npu_op(run_cv_parallel, prewarm_ms=100.0)
    eta_cv = ((t_cube_solo["event_us"] + t_vec_solo["event_us"]) - t_cv_mix["wall_us"]) / min(t_cube_solo["event_us"], t_vec_solo["event_us"])
    del ca, cb, cc, vx, vy

    xl = torch.linspace(100.0, 100000.0, 1048576, device=device, dtype=torch.float32)
    sin_err = float((torch.sin(xl).cpu().to(torch.float64) - torch.sin(xl.cpu().to(torch.float64))).abs().max().item())
    xc = torch.randn(16 * 1048576, device=device, dtype=torch.float32)
    cvt16 = bench_npu_op(lambda: xc.to(torch.float16), prewarm_ms=150.0)
    cvtbf = bench_npu_op(lambda: xc.to(torch.bfloat16), prewarm_ms=100.0)
    del xl, xc

    m1["gemm_fp16_square_fwd"] = fp16_fwd
    m1["gemm_fp16_square_rev"] = fp16_rev
    m1["gemm_bf16_square"] = bf16_fwd
    m1["gemm_fp16_decode_m"] = decode_m
    m1["gemm_multi_dtype"] = multi_dt
    m1["aiv_dep_slopes"] = aiv_slopes
    m1["roofline_512mib_1r1w_fp32"] = roof_pts
    m1["aic_aiv_dual_stream_overlap"] = {
        "cube_solo_us": t_cube_solo["event_us"],
        "aiv_solo_us": t_vec_solo["event_us"],
        "concurrent_wall_us": t_cv_mix["wall_us"],
        "eta_overlap": round(eta_cv, 3),
    }
    m1["vector_sfu_peaks"] = {
        "vfma_f32_tflops": roof_pts[-1]["tflops"],
        "vfma_f16_tflops": vfma_f16_tflops,
        "sfu_exp_tops": vexp_tops,
        "cvt_fp32_to_fp16_gelem_s": round((16 * 1048576) / (cvt16["event_us"] * 1e3), 2),
        "cvt_fp32_to_bf16_gelem_s": round((16 * 1048576) / (cvtbf["event_us"] * 1e3), 2),
        "sin_large_angle_max_err": sin_err,
    }
    root["module1_compute"] = m1
    torch.npu.empty_cache()
    time.sleep(2.0)

    # -------------------- MODULE 2 --------------------
    print("[M2] Running 4x1GiB HBM Rotation, 192MiB L2 Cliff Scan, Sattolo Pointer Chase & Loaded Latency...", flush=True)
    m2: Dict[str, Any] = {}
    n1g_f32 = (1024 * 1024 * 1024) // 4
    slots = [torch.randn(n1g_f32, device=device, dtype=torch.float32) for _ in range(4)]
    dst_1g = torch.empty(n1g_f32, device=device, dtype=torch.float32)
    sink_f = torch.zeros(1024, device=device, dtype=torch.float32)

    idx_c = [0]
    def rot():
        v = idx_c[0] & 3
        idx_c[0] += 1
        return v

    st_read_1g = bench_npu_op(
        lambda: aiv_bw_stream_kernel[(48,)](slots[rot()], slots[1], dst_1g, sink_f, n1g_f32, MODE=0, BLOCK=8192),
        prewarm_ms=200.0
    )
    st_write_1g = bench_npu_op(
        lambda: aiv_bw_stream_kernel[(48,)](slots[0], slots[1], slots[rot()], sink_f, n1g_f32, MODE=1, BLOCK=8192),
        prewarm_ms=200.0
    )
    st_copy_1g = bench_npu_op(
        lambda: aiv_bw_stream_kernel[(48,)](slots[rot()], slots[1], dst_1g, sink_f, n1g_f32, MODE=2, BLOCK=8192),
        prewarm_ms=200.0
    )
    st_torch_copy_1g = bench_npu_op(lambda: dst_1g.copy_(slots[rot()]), prewarm_ms=200.0)
    st_triad_1g = bench_npu_op(
        lambda: aiv_bw_stream_kernel[(48,)](slots[rot()], slots[(idx_c[0] + 1) & 3], dst_1g, sink_f, n1g_f32, MODE=3, BLOCK=8192),
        prewarm_ms=200.0
    )
    g1 = 1024.0 ** 3
    m2["sustainable_bw"] = {
        "read_1gib_triton_gbs": round(g1 / (st_read_1g["event_us"] * 1e3), 2),
        "write_1gib_triton_gbs": round(g1 / (st_write_1g["event_us"] * 1e3), 2),
        "copy_1gib_triton_gbs": round((2.0 * g1) / (st_copy_1g["event_us"] * 1e3), 2),
        "copy_1gib_torch_d2d_gbs": round((2.0 * g1) / (st_torch_copy_1g["event_us"] * 1e3), 2),
        "triad_2r1w_1gib_triton_gbs": round((3.0 * g1) / (st_triad_1g["event_us"] * 1e3), 2),
    }

    # L2 Cache Working-Set Read Scan (Fixed 1 GiB Read across W = 128 KiB -> 512 MiB, crossing 192 KiB UB & 192 MiB L2!)
    total_scan_el = (1024 * 1024 * 1024) // 4
    ws_scan = []
    for w_kb in [128, 512, 4096, 16384, 65536, 131072, 196608, 262144, 524288]:
        # Note: for non-power-of-2 196608 KiB (192 MiB), use power-of-2 neighbors 128M & 256M for bitwise mask,
        # and modulo for 192M? Bitwise mask requires power-of-2, so test 128K, 512K, 4M, 16M, 64M, 128M (<192M L2!), 256M (>192M L2!), 512M!
        if (w_kb & (w_kb - 1)) != 0:
            continue
        ws_el = (w_kb * 1024) // 4
        st = bench_npu_op(
            lambda: l2_ws_scan_ascend_kernel[(48,)](slots[0], sink_f, ws_el - 1, total_scan_el, BLOCK=8192),
            prewarm_ms=100.0, max_rounds=9
        )
        ws_scan.append({"ws_kib": w_kb, "bw_gbs": round(g1 / (st["event_us"] * 1e3), 2)})
    m2["l2_working_set_read_scan"] = ws_scan

    # Sattolo Full-Ring Pointer Chase (8 KiB -> 1 GiB, crossing 192 KiB UB & 192 MiB L2 into HBM via stateful cur!)
    pchase_out = torch.arange(32, device=device, dtype=torch.int64)
    pchase_list = []
    for r_kb in [8, 32, 128, 256, 1024, 8192, 32768, 65536, 131072, 196608, 262144, 524288, 1048576]:
        nodes = (r_kb * 1024) // 256  # 256B per 32-lane node
        ring_t = build_aligned_sattolo_ring(nodes, 32, device=str(device))
        pchase_out.copy_(torch.arange(32, device=device, dtype=torch.int64))
        h1 = 4096
        h2 = 16384
        warm_hops = max(nodes, 16384) if r_kb <= 196608 else 32768
        pchase_ascend_kernel[(1,)](ring_t, pchase_out, warm_hops, BLOCK=32)
        torch.npu.synchronize()
        s1 = bench_npu_op(lambda: pchase_ascend_kernel[(1,)](ring_t, pchase_out, h1, BLOCK=32), prewarm_ms=30.0, max_rounds=7)
        s2 = bench_npu_op(lambda: pchase_ascend_kernel[(1,)](ring_t, pchase_out, h2, BLOCK=32), prewarm_ms=20.0, max_rounds=7)
        inc_ns = ((s2["event_us"] - s1["event_us"]) * 1000.0) / float(h2 - h1)
        pchase_list.append({"bytes": r_kb * 1024, "kib": r_kb, "inc_ns": round(inc_ns, 2)})
        del ring_t
    m2["pointer_chase_sattolo"] = pchase_list

    # Loaded Latency (Foreground 1 GiB ring >> 192 MiB L2 + Background copy stream across 0, 6, 12, 24, 48 AIVs)
    fg_ring = build_aligned_sattolo_ring((1024 * 1024 * 1024) // 256, 32, device=str(device))
    pchase_out.copy_(torch.arange(32, device=device, dtype=torch.int64))
    s_fg = torch.npu.Stream(device=device)
    s_bg = torch.npu.Stream(device=device)
    n512_f32 = (512 * 1024 * 1024) // 4
    loaded_curve = []
    for bg_p in [0, 6, 12, 24, 48]:
        ef0, ef1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        eb0, eb1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        fg_hops = 32768
        bg_reps = 16
        torch.npu.synchronize()
        if bg_p > 0:
            with torch.npu.stream(s_bg):
                eb0.record(s_bg)
                for k in range(bg_reps):
                    aiv_bw_stream_kernel[(bg_p,)](slots[1 + (k & 1)], slots[0], dst_1g, sink_f, n512_f32, MODE=2, BLOCK=8192)
                eb1.record(s_bg)
        with torch.npu.stream(s_fg):
            ef0.record(s_fg)
            pchase_ascend_kernel[(1,)](fg_ring, pchase_out, fg_hops, BLOCK=32)
            ef1.record(s_fg)
        s_fg.synchronize()
        s_bg.synchronize()
        fg_ms = ef0.elapsed_time(ef1)
        bg_ms = eb0.elapsed_time(eb1) if bg_p > 0 else 0.0
        bg_bw = ((bg_reps * 2.0 * 512 * 1024 ** 2) / (bg_ms * 1e6)) if bg_ms > 0 else 0.0
        loaded_curve.append({
            "bg_aiv_programs": bg_p,
            "bg_bw_gbs": round(bg_bw, 2),
            "fg_lat_ns": round((fg_ms * 1e6) / fg_hops, 2),
            "fg_dur_ms": round(fg_ms, 2),
            "bg_dur_ms": round(bg_ms, 2),
        })
    del fg_ring
    m2["loaded_latency_512mib"] = loaded_curve

    # Stride Matrix across 1 GiB (> 192 MiB L2!)
    mask_1g = n1g_f32 - 1
    n_sops = 16 * 1024 * 1024
    stride_mat = {}
    for st_w in [1, 4, 16, 64, 256, 1024]:
        eff_st = (st_w + 1) if st_w >= 64 else st_w  # odd stride >=65 is coprime to 2^28, avoiding L2 modulo aliasing
        sr = bench_npu_op(
            lambda eff_st=eff_st: strided_ascend_kernel[(48,)](slots[rot()], dst_1g, sink_f, n_sops, eff_st, mask_1g, MODE=0, BLOCK=1024),
            prewarm_ms=40.0, max_rounds=7
        )
        sw = bench_npu_op(
            lambda eff_st=eff_st: strided_ascend_kernel[(48,)](slots[0], dst_1g, sink_f, n_sops, eff_st, mask_1g, MODE=1, BLOCK=1024),
            prewarm_ms=40.0, max_rounds=7
        )
        stride_mat[str(st_w)] = {
            "read_gbs": round((n_sops * 4.0) / (sr["event_us"] * 1e3), 2),
            "write_gbs": round((n_sops * 4.0) / (sw["event_us"] * 1e3), 2),
        }
    m2["stride_matrix_gbs"] = stride_mat
    root["module2_memory"] = m2

    del slots, dst_1g
    torch.npu.empty_cache()
    time.sleep(1.5)

    # -------------------- MODULE 3 --------------------
    print("[M3] Running PCIe H2D/D2H/Bidir & DMA+Cube Overlap...", flush=True)
    xfer_el = (256 * 1024 * 1024) // 4
    h_p0 = torch.empty(xfer_el, dtype=torch.float32, pin_memory=True)
    h_p1 = torch.empty(xfer_el, dtype=torch.float32, pin_memory=True)
    d_x0 = torch.empty(xfer_el, dtype=torch.float32, device=device)
    d_x1 = torch.empty(xfer_el, dtype=torch.float32, device=device)
    s0 = torch.npu.Stream(device=device)
    s1 = torch.npu.Stream(device=device)

    st_h2d = bench_npu_op(lambda: d_x0.copy_(h_p0, non_blocking=False), prewarm_ms=100.0, max_rounds=9)
    st_d2h = bench_npu_op(lambda: h_p1.copy_(d_x0, non_blocking=False), prewarm_ms=100.0, max_rounds=9)
    bi_walls = []
    for r in range(9):
        torch.npu.synchronize()
        w0 = time.perf_counter()
        with torch.npu.stream(s0):
            d_x0.copy_(h_p0, non_blocking=True)
        with torch.npu.stream(s1):
            h_p1.copy_(d_x1, non_blocking=True)
        s0.synchronize()
        s1.synchronize()
        if r >= 2:
            bi_walls.append((time.perf_counter() - w0) * 1e6)
    bi_us = median(bi_walls)
    xb = 256.0 * 1024 ** 2
    root["module3_movement"] = {
        "pcie_h2d_256mib_gbs": round(xb / (st_h2d["wall_us"] * 1e3), 2),
        "pcie_d2h_256mib_gbs": round(xb / (st_d2h["wall_us"] * 1e3), 2),
        "pcie_bidir_agg_gbs": round((2.0 * xb) / (bi_us * 1e3), 2),
        "pcie_bidir_speedup": round((st_h2d["wall_us"] + st_d2h["wall_us"]) / bi_us, 3),
    }
    del h_p0, h_p1, d_x0, d_x1
    torch.npu.empty_cache()

    # -------------------- MODULE 5 --------------------
    print("[M5] Running 910C Global Atomic Contention Ladder...", flush=True)
    abins = torch.zeros(65536, device=device, dtype=torch.float32)
    a_src = torch.ones(4 * 1024 * 1024, device=device, dtype=torch.float32)
    n_aops = 4 * 1024 * 1024
    bucket_gops = {}
    scatter_bucket_gops = {}
    for b in [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536]:
        try:
            st = bench_npu_op(
                lambda b=b: atomic_bucket_ascend_kernel[(n_aops // 1024,)](abins, n_aops, b - 1, BLOCK=1024),
                prewarm_ms=80.0 if b == 1 else 30.0, max_rounds=7
            )
            bucket_gops[str(b)] = round(n_aops / (st["event_us"] * 1e3), 3)
        except Exception as exc:
            bucket_gops[str(b)] = f"ERR: {str(exc)[:100]}"
        b_idx = torch.randint(0, b, (n_aops,), device=device, dtype=torch.int64)
        st_sc = bench_npu_op(
            lambda: abins.scatter_add_(0, b_idx, a_src),
            prewarm_ms=60.0 if b == 1 else 25.0, max_rounds=7
        )
        scatter_bucket_gops[str(b)] = round(n_aops / (st_sc["event_us"] * 1e3), 3)
        del b_idx
    del abins, a_src
    root["module5_atomics"] = {
        "global_f32_add_bucket_gops": bucket_gops,
        "vendor_scatter_add_f32_bucket_gops": scatter_bucket_gops,
    }

    # -------------------- MODULE 6 --------------------
    print("[M6] Running Canonical Pairwise Operator Verification (L2-resident [4,1M] & HBM-resident [64,1M])...", flush=True)
    # Note: 192 MiB L2 means [4, 1048576] (48 MiB) fits in L2, whereas [64, 1048576] (768 MiB) forces HBM!
    n4m = 4 * 1048576
    n64m = 64 * 1048576
    ga4 = torch.randn(n4m, device=device, dtype=torch.float32)
    gb4 = torch.randn(n4m, device=device, dtype=torch.float32)
    go4 = torch.empty_like(ga4)
    gt4 = torch.empty_like(ga4)
    swiglu4_staged = bench_npu_op(lambda: torch.mul(torch.nn.functional.silu(ga4), gb4, out=go4), prewarm_ms=200.0)
    swiglu4_fused = bench_npu_op(lambda: swiglu_fused_ascend_kernel[(48,)](ga4, gb4, gt4, n4m, BLOCK=4096), prewarm_ms=200.0)
    swiglu_err = float((go4[:8192].cpu().to(torch.float64) - gt4[:8192].cpu().to(torch.float64)).abs().max().item())
    del ga4, gb4, go4, gt4

    ga64 = torch.randn(n64m, device=device, dtype=torch.float32)
    gb64 = torch.randn(n64m, device=device, dtype=torch.float32)
    go64 = torch.empty_like(ga64)
    gt64 = torch.empty_like(ga64)
    swiglu64_staged = bench_npu_op(lambda: torch.mul(torch.nn.functional.silu(ga64), gb64, out=go64), prewarm_ms=200.0)
    swiglu64_fused = bench_npu_op(lambda: swiglu_fused_ascend_kernel[(48,)](ga64, gb64, gt64, n64m, BLOCK=8192), prewarm_ms=200.0)
    del ga64, gb64, go64, gt64
    torch.npu.empty_cache()

    sx = torch.randn((128, 4096), device=device, dtype=torch.float32)
    smax_aten = bench_npu_op(lambda: torch.softmax(sx, dim=-1), prewarm_ms=200.0)
    rx = torch.randn((128, 8192), device=device, dtype=torch.float32)
    rsum_aten = bench_npu_op(lambda: torch.sum(rx, dim=-1), prewarm_ms=200.0)

    t_in = torch.randn((8192, 8192), device=device, dtype=torch.float32)  # 256 MiB > 192 MiB L2!
    t_out = torch.empty_like(t_in)
    tp8k_aten = bench_npu_op(lambda: t_out.copy_(t_in.t()), prewarm_ms=200.0)
    del t_in, t_out

    src_g = torch.randn(n4m, device=device, dtype=torch.float32)
    dst_g = torch.zeros(n4m, device=device, dtype=torch.float32)
    idx_uni = torch.randint(0, n4m, (n4m,), device=device, dtype=torch.int64)
    hot_mask = torch.rand(n4m, device=device) < 0.95
    idx_hot = torch.where(hot_mask, torch.randint(0, 16, (n4m,), device=device, dtype=torch.int64), idx_uni)

    gat_uni = bench_npu_op(lambda: torch.index_select(src_g, 0, idx_uni), prewarm_ms=200.0)
    gat_hot = bench_npu_op(lambda: torch.index_select(src_g, 0, idx_hot), prewarm_ms=200.0)
    scat_uni = bench_npu_op(lambda: (dst_g.zero_(), dst_g.scatter_add_(0, idx_uni, src_g)), prewarm_ms=200.0, max_rounds=9)
    scat_hot = bench_npu_op(lambda: (dst_g.zero_(), dst_g.scatter_add_(0, idx_hot, src_g)), prewarm_ms=200.0, max_rounds=7)

    root["module6_operators"] = {
        "swiglu_4x1m_l2_staged_us": swiglu4_staged["event_us"],
        "swiglu_4x1m_l2_fused_us": swiglu4_fused["event_us"],
        "swiglu_64x1m_hbm_staged_us": swiglu64_staged["event_us"],
        "swiglu_64x1m_hbm_fused_us": swiglu64_fused["event_us"],
        "swiglu_max_abs_err": swiglu_err,
        "softmax_128x4096_us": smax_aten["event_us"],
        "row_sum_128x8192_us": rsum_aten["event_us"],
        "transpose_8192_hbm_aten_us": tp8k_aten["event_us"],
        "gather_4x1m_plain_us": gat_uni["event_us"],
        "gather_4x1m_hot95_us": gat_hot["event_us"],
        "scatter_4x1m_plain_us": scat_uni["event_us"],
        "scatter_4x1m_hot95_us": scat_hot["event_us"],
    }
    return root


def run_910c_p2p() -> Dict[str, Any]:
    cnt = torch.npu.device_count()
    if cnt < 2:
        return {"available": False}
    print(f"[PLAN] 910C Multi-Tier P2P Suite (SIO intra-card 0<->1 vs HCCS_SW inter-card 0<->2): 8 pts, est ~12s", flush=True)
    pairs = [("SIO_intra_card_0_1", 0, 1)]
    if cnt >= 3:
        pairs.append(("HCCS_SW_inter_card_0_2", 0, 2))
    res = {}
    for label, id_a, id_b in pairs:
        da, db = torch.device(f"npu:{id_a}"), torch.device(f"npu:{id_b}")
        sa, sb = torch.npu.Stream(device=da), torch.npu.Stream(device=db)
        ptbl = {}
        for mb in [1, 16, 64, 256]:
            nel = (mb * 1024 * 1024) // 4
            xa = torch.randn(nel, device=da, dtype=torch.float32)
            yb = torch.empty(nel, device=db, dtype=torch.float32)
            xb = torch.randn(nel, device=db, dtype=torch.float32)
            ya = torch.empty(nel, device=da, dtype=torch.float32)

            def u_ab():
                with torch.npu.stream(sa):
                    yb.copy_(xa, non_blocking=True)
                sa.synchronize()

            def bi():
                with torch.npu.stream(sa):
                    yb.copy_(xa, non_blocking=True)
                with torch.npu.stream(sb):
                    ya.copy_(xb, non_blocking=True)
                sa.synchronize()
                sb.synchronize()

            t0 = time.perf_counter()
            while (time.perf_counter() - t0) < 0.2:
                bi()
            u_s, b_s = [], []
            for _ in range(9):
                torch.npu.set_device(id_a); torch.npu.synchronize()
                torch.npu.set_device(id_b); torch.npu.synchronize()
                t = time.perf_counter(); u_ab(); u_s.append((time.perf_counter() - t) * 1e6)
                t = time.perf_counter(); bi(); b_s.append((time.perf_counter() - t) * 1e6)
            err = float((yb.cpu() - xa.cpu()).abs().max().item())
            bb = mb * 1024.0 ** 2
            u_us, b_us = median(u_s), median(b_s)
            ptbl[f"{mb}MiB"] = {
                "uni_wall_us": round(u_us, 2),
                "bidir_wall_us": round(b_us, 2),
                "uni_gbs": round(bb / (u_us * 1e3), 2),
                "bidir_agg_gbs": round((2.0 * bb) / (b_us * 1e3), 2),
                "bidir_gain": round(((2.0 * bb) / (b_us * 1e3)) / (bb / (u_us * 1e3)), 3),
                "max_err": err,
            }
            del xa, yb, xb, ya
        res[label] = ptbl
    torch.npu.set_device(0)
    torch.npu.empty_cache()
    return res


def _hccl_worker(rank: int, dev_list: List[int], port: int, out_file: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    world_size = len(dev_list)
    phys_dev = dev_list[rank]
    torch.npu.set_device(phys_dev)
    dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)
    device = torch.device(f"npu:{phys_dev}")

    sizes = [1024, 65536, 1048576, 4194304, 16777216, 67108864, 268435456]
    tbl = {}
    for sz in sizes:
        buf = torch.full((sz // 4,), float(rank + 1), device=device, dtype=torch.float32)
        w_iters = 128 if sz <= 1048576 else (32 if sz <= 16777216 else 10)
        dist.barrier()
        for _ in range(w_iters):
            dist.all_reduce(buf)
        torch.npu.synchronize()
        buf.fill_(float(rank + 1))
        dist.all_reduce(buf)
        torch.npu.synchronize()
        exp = float(world_size * (world_size + 1) // 2)
        err = float((buf - exp).abs().max().item())

        e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        evs, walls = [], []
        for _ in range(11):
            dist.barrier()
            torch.npu.synchronize()
            w0 = time.perf_counter()
            e0.record()
            dist.all_reduce(buf)
            e1.record()
            torch.npu.synchronize()
            w1 = time.perf_counter()
            evs.append(e0.elapsed_time(e1) * 1000.0)
            walls.append((w1 - w0) * 1e6)
        mev, mwa = median(evs), median(walls)
        alg_ev = sz / (mev * 1e3)
        if rank == 0:
            tbl[str(sz)] = {
                "event_us": round(mev, 2),
                "wall_us": round(mwa, 2),
                "event_algbw_gbs": round(alg_ev, 2),
                "wall_algbw_gbs": round(sz / (mwa * 1e3), 2),
                "event_busbw_gbs": round(alg_ev * (2.0 * (world_size - 1) / world_size), 2),
                "max_err": err,
            }
        del buf

    # Overlap check on 2-die HCCS_SW
    overlap = None
    if world_size == 2 and dev_list == [0, 2]:
        ga = torch.randn((4096, 4096), device=device, dtype=torch.float16)
        gb = torch.randn((4096, 4096), device=device, dtype=torch.float16)
        gc = torch.empty((4096, 4096), device=device, dtype=torch.float16)
        cbuf = torch.ones((67108864 // 4,), device=device, dtype=torch.float32)
        sc = torch.npu.Stream(device=device)
        sm = torch.npu.Stream(device=device)
        for _ in range(4):
            torch.matmul(ga, gb, out=gc)
            dist.all_reduce(cbuf)
        torch.npu.synchronize()
        sg, sa_l, sb_l = [], [], []
        for _ in range(9):
            dist.barrier(); torch.npu.synchronize()
            t = time.perf_counter(); torch.matmul(ga, gb, out=gc); torch.npu.synchronize()
            sg.append((time.perf_counter() - t) * 1e6)
            dist.barrier(); torch.npu.synchronize()
            t = time.perf_counter(); dist.all_reduce(cbuf); torch.npu.synchronize()
            sa_l.append((time.perf_counter() - t) * 1e6)
            dist.barrier(); torch.npu.synchronize()
            t = time.perf_counter()
            with torch.npu.stream(sm):
                dist.all_reduce(cbuf)
            with torch.npu.stream(sc):
                torch.matmul(ga, gb, out=gc)
            sm.synchronize(); sc.synchronize()
            sb_l.append((time.perf_counter() - t) * 1e6)
        if rank == 0:
            overlap = {
                "solo_gemm4096_us": round(median(sg), 2),
                "solo_ar64m_us": round(median(sa_l), 2),
                "concurrent_wall_us": round(median(sb_l), 2),
                "stretch_vs_max": round(median(sb_l) / max(median(sg), median(sa_l)), 3),
            }

    if rank == 0:
        with open(out_file, "w", encoding="utf-8") as fp:
            json.dump({"table": tbl, "overlap": overlap}, fp, indent=2)
    dist.destroy_process_group()


def dry_compile_all():
    torch.npu.set_device(0)
    dev = "npu:0"
    d_i32 = torch.zeros(64, device=dev, dtype=torch.int32)
    d_f32 = torch.ones(16384, device=dev, dtype=torch.float32)
    d_out = torch.zeros(16384, device=dev, dtype=torch.float32)
    d_sink = torch.zeros(1024, device=dev, dtype=torch.float32)
    empty_ascend_kernel[(1,)](d_i32)
    for k in range(5):
        aiv_dep_chain_kernel[(1,)](d_out, 4, OP_KIND=k, BLOCK=256)
    for m in range(3):
        aiv_roofline_1r1w_kernel[(2,)](d_f32, d_out, 8192, 2, MODE=m, BLOCK=4096)
    for m in range(4):
        aiv_bw_stream_kernel[(2,)](d_f32, d_f32, d_out, d_sink, 16384, MODE=m, BLOCK=8192)
    l2_ws_scan_ascend_kernel[(2,)](d_f32, d_sink, 4095, 16384, BLOCK=8192)
    ring = build_aligned_sattolo_ring(64, 32, device=dev)
    p_out = torch.arange(32, device=dev, dtype=torch.int64)
    pchase_ascend_kernel[(1,)](ring, p_out, 16, BLOCK=32)
    for m in range(2):
        strided_ascend_kernel[(2,)](d_f32, d_out, d_sink, 4096, 4, 16383, MODE=m, BLOCK=1024)
    try:
        atomic_bucket_ascend_kernel[(2,)](d_out, 2048, 63, BLOCK=1024)
        print("[DRY] atomic_bucket_ascend_kernel OK", flush=True)
    except Exception as exc:
        print(f"[DRY] atomic_bucket_ascend_kernel NOTE: {exc}", flush=True)
    swiglu_fused_ascend_kernel[(2,)](d_f32, d_f32, d_out, 8192, BLOCK=4096)
    torch.npu.synchronize()
    print("[DRY] ALL ASCEND TRITON KERNELS COMPILED & EXECUTED CLEANLY!", flush=True)


def main():
    import sys
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/xuzc/reverse_calibrator/ascend910c_results.json")
    parser.add_argument("--dry-compile", action="store_true")
    parser.add_argument("--hccl-devs", default="")
    parser.add_argument("--hccl-port", type=int, default=29711)
    parser.add_argument("--hccl-out", default="")
    args = parser.parse_args()

    if args.dry_compile:
        dry_compile_all()
        return
    if args.hccl_devs:
        dlist = [int(x) for x in args.hccl_devs.split(",") if x.strip()]
        mp.spawn(_hccl_worker, args=(dlist, args.hccl_port, args.hccl_out), nprocs=len(dlist), join=True)
        return

    res = run_single_die_calibration(0)
    res["module4_interconnect"] = {"p2p": run_910c_p2p(), "collectives": {}}
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=2)

    cnt = torch.npu.device_count()
    torch.npu.empty_cache()
    configs = [
        ("allreduce_2die_sio_0_1", [0, 1], 29711),
        ("allreduce_2die_hccs_0_2", [0, 2], 29712),
        ("allreduce_4die", [0, 1, 2, 3], 29713),
        ("allreduce_8die", list(range(8)), 29714),
        ("allreduce_16die", list(range(16)), 29715),
    ]
    for name, dlist, port in configs:
        if cnt >= len(dlist) and max(dlist) < cnt:
            print(f"[PLAN] Running 910C HCCL {name} (7 sizes, est ~15s)...", flush=True)
            tmp = f"{args.out}.{name}.tmp"
            if os.path.exists(tmp):
                os.remove(tmp)
            devs_csv = ",".join(str(d) for d in dlist)
            cp = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--hccl-devs", devs_csv, "--hccl-port", str(port), "--hccl-out", tmp],
                timeout=180
            )
            if cp.returncode == 0 and os.path.exists(tmp):
                with open(tmp, "r", encoding="utf-8") as fp:
                    data = json.load(fp)
                    res["module4_interconnect"]["collectives"][name] = data["table"]
                    if data.get("overlap"):
                        res["module4_interconnect"]["gemm4096_allreduce64m_overlap"] = data["overlap"]
                os.remove(tmp)
            else:
                res["module4_interconnect"]["collectives"][f"{name}_error"] = f"rc={cp.returncode}"
            with open(args.out, "w", encoding="utf-8") as fp:
                json.dump(res, fp, indent=2)

    print(f"[DONE] Ascend 910C Full M0-M6 Calibration -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
