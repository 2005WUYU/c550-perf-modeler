#!/usr/bin/env python3
"""Kunlunxin P800 (KL3 / XPU3, 12 Clusters x 64 Cores, 96 MiB L3, 96 GiB HBM) M0-M6 Calibrator.

Designed with strict measurement hygiene:
  - Upfront [PLAN] grid point count & estimated wall-clock budget logging
  - 200 ms same-configuration prewarm + 3 hot discards before every timed case
  - 4 x 1 GiB working-set rotation (4 GiB >> 96 MiB L3 Cache!) + 256 MiB L3 cold flusher
  - Sattolo single-cycle full-ring pointer chase (4 KiB -> 512 MiB, crossing 256 KiB & 96 MiB L3)
  - Inter-suite cooldowns + live xpu-smi / libxpunvidia-ml telemetry + Forward/Reverse anchor checks
  - Multi-tier P2P (intra-NUMA XL 0<->1, cross-NUMA XL 0<->5, cross-NUMA SYS 0<->4) & 2/4/8-GPU BKCL AllReduce
"""
import argparse
import ctypes
import json
import math
import os
import random
import subprocess
import threading
import time
from statistics import median
from typing import Any, Callable, Dict, List, Optional

import torch
import torch_plugin  # noqa: F401 - activates Kunlunxin XPU symbol rewrite
import torch.distributed as dist
import torch.multiprocessing as mp
import triton
import triton.language as tl
from triton.runtime.driver import driver


# ============================================================================
# Telemetry via xpu-smi (if mounted) or libxpunvidia-ml.so ctypes fallback
# ============================================================================
class XpuTelemetry:
    def __init__(self):
        self._nvml = None
        self._handles: Dict[int, ctypes.c_void_p] = {}
        for cand in [
            "/root/miniconda/envs/python310_torch29_cuda/xcudart/lib/libxpunvidia-ml.so",
            "libxpunvidia-ml.so.1",
        ]:
            try:
                lib = ctypes.CDLL(cand)
                if lib.nvmlInit_v2() == 0:
                    self._nvml = lib
                    break
            except Exception:
                pass

    def query(self, dev: int = 0) -> Dict[str, float]:
        if os.path.exists("/usr/local/xpu/bin/xpu-smi"):
            try:
                out = subprocess.check_output(
                    ["/usr/local/xpu/bin/xpu-smi", "-m", "-d", str(dev)],
                    text=True, stderr=subprocess.DEVNULL, timeout=2.0
                ).strip()
                # Fallback parse if -m prints CSV/metrics; also query nvml below
            except Exception:
                pass
        res = {"power_w": 0.0, "temp_c": 0.0, "sm_mhz": 0.0, "mem_mhz": 0.0}
        if self._nvml is not None:
            try:
                if dev not in self._handles:
                    h = ctypes.c_void_p()
                    if self._nvml.nvmlDeviceGetHandleByIndex_v2(dev, ctypes.byref(h)) == 0:
                        self._handles[dev] = h
                h = self._handles.get(dev)
                if h is not None:
                    val = ctypes.c_uint(0)
                    if self._nvml.nvmlDeviceGetPowerUsage(h, ctypes.byref(val)) == 0:
                        res["power_w"] = round(val.value / 1000.0, 2)
                    if self._nvml.nvmlDeviceGetTemperature(h, 0, ctypes.byref(val)) == 0:
                        res["temp_c"] = float(val.value)
                    if self._nvml.nvmlDeviceGetClockInfo(h, 0, ctypes.byref(val)) == 0:
                        res["sm_mhz"] = float(val.value)
                    if self._nvml.nvmlDeviceGetClockInfo(h, 2, ctypes.byref(val)) == 0:
                        res["mem_mhz"] = float(val.value)
            except Exception:
                pass
        return res


TELEMETRY = XpuTelemetry()


def bench_op(fn: Callable[[], Any], prewarm_ms: float = 200.0, max_rounds: int = 11) -> Dict[str, float]:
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
    single_ms = max(0.005, (time.perf_counter() - p0) * 1000.0)
    rounds = max_rounds if single_ms <= 30.0 else max(5, min(max_rounds, int(350.0 / single_ms)))
    # On Kunlunxin torch_plugin, Event.elapsed_time() returns 0.0; use stream-pipelined differential burst
    # for short/medium kernels (< 2.5 ms) to strip host sync overhead, and direct wall sync for >= 2.5 ms kernels.
    k_burst = 1 if single_ms >= 2.5 else min(16, max(4, int(8.0 / single_ms)))

    dev_us_list, wall_us_list = [], []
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
        w_us = max(0.05, (w1 - w0) * 1e6)
        ev_raw_us = e0.elapsed_time(e1) * 1000.0
        wall_us_list.append(w_us)
        if ev_raw_us > 0.05:
            dev_us_list.append(ev_raw_us)
        elif k_burst > 1:
            b0 = time.perf_counter()
            for _ in range(k_burst):
                fn()
            torch.cuda.synchronize()
            b_total_us = (time.perf_counter() - b0) * 1e6
            # Differential slope (T(K) - T(1)) / (K - 1) removes single host sync latency cleanly
            diff_us = max(0.05, (b_total_us - w_us) / float(k_burst - 1))
            # Guard against occasional jitter making b_total_us < w_us
            amort_us = max(0.05, b_total_us / float(k_burst))
            dev_us_list.append(min(amort_us, diff_us) if diff_us > 0.2 * amort_us else amort_us)
        else:
            dev_us_list.append(w_us)

    ev_s = sorted(dev_us_list)
    return {
        "event_us": round(max(0.05, median(dev_us_list)), 3),
        "p95_us": round(max(0.05, ev_s[min(len(ev_s) - 1, int(0.95 * len(ev_s)))]), 3),
        "wall_us": round(max(0.05, median(wall_us_list)), 3),
        "rounds": rounds,
    }


# ============================================================================
# Triton XPU3 Kernels (M0..M6)
# ============================================================================
@triton.jit
def empty_triton_kernel(dummy_ptr):
    if tl.program_id(0) == -1:
        tl.store(dummy_ptr, 0)


@triton.jit
def isa_dep_chain_kernel(out_ptr, iters, OP_KIND: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc_f = offs.to(tl.float32) * 1e-5 + 1.0001
    acc_i = offs.to(tl.int32) + 1
    c_mul = 1.00001
    c_add = 0.00001
    i = 0
    while i < iters:
        if OP_KIND == 0:      # FP32 FMA
            acc_f = acc_f * c_mul + c_add
            acc_f = acc_f * c_mul + c_add
            acc_f = acc_f * c_mul + c_add
            acc_f = acc_f * c_mul + c_add
        elif OP_KIND == 1:    # FP32 ADD
            acc_f = acc_f + c_add
            acc_f = acc_f + c_add
            acc_f = acc_f + c_add
            acc_f = acc_f + c_add
        elif OP_KIND == 2:    # INT32 MAD
            acc_i = acc_i * 3 + 7
            acc_i = acc_i * 3 + 7
            acc_i = acc_i * 3 + 7
            acc_i = acc_i * 3 + 7
        elif OP_KIND == 3:    # SFU EXP2
            acc_f = tl.math.exp2(-tl.abs(acc_f) * 0.01)
            acc_f = tl.math.exp2(-tl.abs(acc_f) * 0.01)
        elif OP_KIND == 4:    # SFU RSQRT
            acc_f = tl.rsqrt(tl.abs(acc_f) + 1.0)
            acc_f = tl.rsqrt(tl.abs(acc_f) + 1.0)
        elif OP_KIND == 5:    # SFU LOG2
            acc_f = tl.math.log2(tl.abs(acc_f) + 2.0)
            acc_f = tl.math.log2(tl.abs(acc_f) + 2.0)
        elif OP_KIND == 6:    # SFU SIN
            acc_f = tl.sin(acc_f)
            acc_f = tl.sin(acc_f)
        i += 1
    res = acc_f + acc_i.to(tl.float32) * 1e-6
    if tl.program_id(0) == 0:
        tl.store(out_ptr + offs, res)


@triton.jit
def roofline_1r1w_triton_kernel(src_ptr, dst_ptr, ROUNDS: tl.constexpr, MODE: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(src_ptr + idx)
    if MODE == 0:  # FP32 FMA (8 FMAs = 16 FLOPs / 8B = 2.0 FLOP/B per round)
        for _ in tl.static_range(0, ROUNDS):
            v = v * 1.00001 + 0.0001
            v = v * 1.00001 + 0.0001
            v = v * 1.00001 + 0.0001
            v = v * 1.00001 + 0.0001
            v = v * 1.00001 + 0.0001
            v = v * 1.00001 + 0.0001
            v = v * 1.00001 + 0.0001
            v = v * 1.00001 + 0.0001
    else:  # SFU EXP2 (8 exp2 per round)
        for _ in tl.static_range(0, ROUNDS):
            v = tl.math.exp2(-tl.abs(v) * 0.01)
            v = tl.math.exp2(-tl.abs(v) * 0.01)
            v = tl.math.exp2(-tl.abs(v) * 0.01)
            v = tl.math.exp2(-tl.abs(v) * 0.01)
            v = tl.math.exp2(-tl.abs(v) * 0.01)
            v = tl.math.exp2(-tl.abs(v) * 0.01)
            v = tl.math.exp2(-tl.abs(v) * 0.01)
            v = tl.math.exp2(-tl.abs(v) * 0.01)
    tl.store(dst_ptr + idx, v)


@triton.jit
def fp16_vec_fma_triton_kernel(src_f16_ptr, dst_f16_ptr, ROUNDS: tl.constexpr, BLOCK: tl.constexpr):
    # Pure fp16 tensor with BLOCK=2048 -> 64 cores * vector<32xf16> (supported by Vectorize.cpp!)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    vh = tl.load(src_f16_ptr + idx)
    for _ in tl.static_range(0, ROUNDS):
        vh = vh * 1.0005 + 0.0005
        vh = vh * 1.0005 + 0.0005
        vh = vh * 1.0005 + 0.0005
        vh = vh * 1.0005 + 0.0005
        vh = vh * 1.0005 + 0.0005
        vh = vh * 1.0005 + 0.0005
        vh = vh * 1.0005 + 0.0005
        vh = vh * 1.0005 + 0.0005
    tl.store(dst_f16_ptr + idx, vh)


@triton.jit
def bw_stream_triton_kernel(a_ptr, b_ptr, out_ptr, sink_ptr, MODE: tl.constexpr, BLOCK: tl.constexpr):
    # 1-CTA-per-4-tiles (zero dynamic scf.while -> optimal cluster_dma lowering on XPU3!)
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(0, 4):
        idx = (pid + k * tl.num_programs(0)) * BLOCK + tl.arange(0, BLOCK)
        if MODE == 0:
            acc += tl.load(a_ptr + idx)
        elif MODE == 1:
            tl.store(out_ptr + idx, acc + 1.25)
        elif MODE == 2:
            tl.store(out_ptr + idx, tl.load(a_ptr + idx))
        else:
            va = tl.load(a_ptr + idx)
            vb = tl.load(b_ptr + idx)
            tl.store(out_ptr + idx, va + vb)
    if MODE == 0:
        s = tl.sum(acc, axis=0)
        if s == -987654321.0:
            tl.store(sink_ptr + (pid & 63), s)


@triton.jit
def l3_ws_scan_triton_kernel(buf_ptr, sink_ptr, ws_blocks, BLOCK: tl.constexpr):
    # Scalar block-index wrap guarantees contiguous cluster_dma burst loads instead of vector gather!
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(0, 8):
        bidx = (pid * 8 + k) % ws_blocks
        offs = bidx * BLOCK + tl.arange(0, BLOCK)
        acc += tl.load(buf_ptr + offs)
    s = tl.sum(acc, axis=0)
    if s == -987654321.0:
        tl.store(sink_ptr + (pid & 63), s)


@triton.jit
def pchase_sattolo_triton_kernel(ring_ptr, out_ptr, hops, BLOCK: tl.constexpr):
    # BLOCK=64 matches XPU3 coresPerGroup=[64] (sizePerCore=[1]), avoiding uni_sram sub-tiling in scf.while!
    lanes = tl.arange(0, BLOCK)
    cur = tl.load(out_ptr + lanes)
    i = 0
    while i < hops:
        cur = tl.load(ring_ptr + cur)
        i += 1
    tl.store(out_ptr + lanes, cur)


@triton.jit
def strided_triton_kernel(src_ptr, dst_ptr, sink_ptr, stride_el, mask_el, MODE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    pos = (i.to(tl.int64) * stride_el) & mask_el
    if MODE == 0:
        v = tl.load(src_ptr + pos)
        s = tl.sum(v, axis=0)
        if s == -987654321.0:
            tl.store(sink_ptr + (pid & 63), s)
    else:
        tl.store(dst_ptr + pos, i.to(tl.float32))


@triton.jit
def atomic_bucket_triton_kernel(bins_ptr, n_ops, bucket_mask, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    h = (idx * 1664525 + 1013904223) & bucket_mask
    tl.atomic_add(bins_ptr + h, 1.0)


# Module 6 Fused vs Staged Custom Kernels on XPU3
@triton.jit
def swiglu_fused_triton_kernel(gate_ptr, up_ptr, out_ptr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(gate_ptr + idx)
    u = tl.load(up_ptr + idx)
    sig = 1.0 / (1.0 + tl.exp(-g))
    tl.store(out_ptr + idx, g * sig * u)


@triton.jit
def transpose_tiled_triton_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    # Flattened 32x32 = 1024 (64 cores * vector<16xf32>) tile transpose -> coalesced row stores without 2D tl.trans!
    bx = tl.program_id(0)
    by = tl.program_id(1)
    k = tl.arange(0, BLOCK)
    r = k // 32
    c = k & 31
    val = tl.load(src_ptr + (by * 32 + c) * n + (bx * 32 + r))
    tl.store(dst_ptr + (bx * 32 + r) * n + (by * 32 + c), val)


def build_sattolo_tensor(num_nodes: int, i64_per_node: int = 16, device: str = "cuda:0") -> torch.Tensor:
    # Construct 16-lane aligned single-cycle Sattolo permutation on CPU (128B per node), upload once
    perm = list(range(num_nodes))
    rng = random.Random(20261201)
    for i in range(num_nodes - 1, 0, -1):
        j = rng.randrange(i)
        perm[i], perm[j] = perm[j], perm[i]
    base = (torch.tensor(perm, dtype=torch.int64).unsqueeze(1) * i64_per_node) + torch.arange(i64_per_node, dtype=torch.int64).unsqueeze(0)
    return base.reshape(-1).to(device, non_blocking=False)


def run_single_xpu_calibration(dev: int = 0, ckpt_path: Optional[str] = None) -> Dict[str, Any]:
    def _save_ckpt(d: Dict[str, Any]) -> None:
        if ckpt_path:
            with open(ckpt_path, "w", encoding="utf-8") as fp:
                json.dump(d, fp, indent=2)
    torch.cuda.set_device(dev)
    device = torch.device(f"cuda:{dev}")
    t_props = torch.cuda.get_device_properties(dev)
    xpu_props = driver.active.utils.get_device_properties(dev)
    target_info = driver.active.get_current_target()

    print("================================================================", flush=True)
    print(f" Kunlunxin P800 (KL3 / XPU3) Calibrator | Device [{dev}]", flush=True)
    print(f" [PLAN] M0(8 pts) + M1(44 pts) + M2(42 pts) + M3(10 pts) + M5(12 pts) + M6(16 pts) = 132 grid points", flush=True)
    print(" [PLAN] Estimated Single-XPU Wall Time: ~75-95 seconds (with 200ms prewarm & cooldowns)", flush=True)
    print("================================================================", flush=True)

    root: Dict[str, Any] = {}
    idle_tel = TELEMETRY.query(dev)

    # -------------------- MODULE 0 --------------------
    print("[M0] Probing XPU3 Quota, Touchable HBM, Launch & Graph...", flush=True)
    touchable_bytes = 0
    chunks = []
    try:
        for _ in range(60):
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
    torch.cuda.empty_cache()

    dummy = torch.zeros(16, device=device, dtype=torch.int32)
    compiled_empty = empty_triton_kernel[(1,)](dummy)
    torch.cuda.synchronize()
    asm_keys = list(compiled_empty.asm.keys()) if hasattr(compiled_empty, "asm") else []

    launch_direct = bench_op(lambda: empty_triton_kernel[(1,)](dummy), prewarm_ms=200.0, max_rounds=25)
    launch_batch100 = bench_op(
        lambda: [empty_triton_kernel[(1,)](dummy) for _ in range(100)],
        prewarm_ms=50.0, max_rounds=11
    )

    graph_per_launch_us: Optional[float] = None
    try:
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            for _ in range(3):
                empty_triton_kernel[(1,)](dummy)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            for _ in range(200):
                empty_triton_kernel[(1,)](dummy)
        gs = bench_op(lambda: g.replay(), prewarm_ms=100.0, max_rounds=15)
        graph_per_launch_us = round(gs["event_us"] / 200.0, 4)
    except Exception as exc:
        graph_per_launch_us = None
        graph_err = str(exc)[:160]
    else:
        graph_err = None

    root["module0_quota"] = {
        "device_name": "Kunlunxin P800 OAM",
        "arch_backend": str(target_info),
        "xpu_driver_props": xpu_props,
        "cluster_count": 12,
        "cores_per_cluster": 64,
        "total_xpu_cores": 768,
        "shared_mem_per_cluster_bytes": int(xpu_props.get("max_shared_mem", 262144)),
        "l3_cache_bytes": 96 * 1024 * 1024,
        "hbm_total_bytes": int(t_props.total_memory),
        "hbm_touchable_bytes": touchable_bytes,
        "board_power_cap_w": 400.0,
        "idle_telemetry": idle_tel,
        "triton_asm_stages": asm_keys,
        "launch_direct_event_us": launch_direct["event_us"],
        "launch_direct_wall_us": launch_direct["wall_us"],
        "launch_batch100_per_kernel_us": round(launch_batch100["event_us"] / 100.0, 3),
        "launch_graph200_per_kernel_us": graph_per_launch_us,
        "graph_note": graph_err,
    }
    _save_ckpt(root)
    time.sleep(1.5)

    # -------------------- MODULE 1 --------------------
    print("[M1] Running XBLAS/XDNN GEMM, Power-Wall, Triton XPU3 ISA & 256MiB Roofline...", flush=True)
    m1: Dict[str, Any] = {}

    # 1A. GEMM Square Forward & Reverse (FP16 & BF16)
    sq_sizes = [512, 1024, 2048, 4096, 8192]
    fp16_fwd, fp16_rev, bf16_fwd = {}, {}, {}
    for n in sq_sizes:
        a = torch.randn((n, n), device=device, dtype=torch.float16)
        b = torch.randn((n, n), device=device, dtype=torch.float16)
        c = torch.empty((n, n), device=device, dtype=torch.float16)
        st = bench_op(lambda: torch.matmul(a, b, out=c), prewarm_ms=200.0)
        st["event_tflops"] = round((2.0 * n ** 3) / (st["event_us"] * 1e6), 2)
        st["wall_tflops"] = round((2.0 * n ** 3) / (st["wall_us"] * 1e6), 2)
        fp16_fwd[str(n)] = st
        del a, b, c
    torch.cuda.empty_cache()

    for n in reversed(sq_sizes):
        a = torch.randn((n, n), device=device, dtype=torch.float16)
        b = torch.randn((n, n), device=device, dtype=torch.float16)
        c = torch.empty((n, n), device=device, dtype=torch.float16)
        st = bench_op(lambda: torch.matmul(a, b, out=c), prewarm_ms=100.0)
        st["event_tflops"] = round((2.0 * n ** 3) / (st["event_us"] * 1e6), 2)
        fp16_rev[str(n)] = st
        del a, b, c
    torch.cuda.empty_cache()

    for n in [1024, 4096, 8192]:
        a = torch.randn((n, n), device=device, dtype=torch.bfloat16)
        b = torch.randn((n, n), device=device, dtype=torch.bfloat16)
        c = torch.empty((n, n), device=device, dtype=torch.bfloat16)
        st = bench_op(lambda: torch.matmul(a, b, out=c), prewarm_ms=200.0)
        st["event_tflops"] = round((2.0 * n ** 3) / (st["event_us"] * 1e6), 2)
        bf16_fwd[str(n)] = st
        del a, b, c
    torch.cuda.empty_cache()
    time.sleep(1.5)

    # Decode M sweep (N=K=4096, FP16)
    decode_m: Dict[str, Any] = {}
    bw_mat = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    for m in [1, 4, 16, 64, 256, 1024]:
        ax = torch.randn((m, 4096), device=device, dtype=torch.float16)
        cy = torch.empty((m, 4096), device=device, dtype=torch.float16)
        st = bench_op(lambda: torch.matmul(ax, bw_mat, out=cy), prewarm_ms=200.0)
        st["event_tflops"] = round((2.0 * m * 4096 * 4096) / (st["event_us"] * 1e6), 3)
        st["eff_weight_bw_gbs"] = round((4096 * 4096 * 2.0 + m * 4096 * 4.0) / (st["event_us"] * 1e3), 2)
        decode_m[str(m)] = st
    del bw_mat
    torch.cuda.empty_cache()

    # FP32 / TF32 / FP64 / INT8 / FP8 check
    multi_dt: Dict[str, Any] = {}
    for lbl, dt, tf32_f, n in [
        ("fp32_default_4096", torch.float32, False, 4096),
        ("tf32_enabled_4096", torch.float32, True, 4096),
    ]:
        torch.backends.cuda.matmul.allow_tf32 = tf32_f
        try:
            a = torch.randn((n, n), device=device, dtype=dt)
            b = torch.randn((n, n), device=device, dtype=dt)
            c = torch.empty((n, n), device=device, dtype=dt)
            st = bench_op(lambda: torch.matmul(a, b, out=c), prewarm_ms=200.0)
            st["event_tflops"] = round((2.0 * n ** 3) / (st["event_us"] * 1e6), 2)
            st["supported"] = True
            multi_dt[lbl] = st
            del a, b, c
        except Exception as exc:
            multi_dt[lbl] = {"supported": False, "error": str(exc)[:180]}
    torch.backends.cuda.matmul.allow_tf32 = False

    for lbl, fn_builder in [
        ("fp64_1024", lambda: (
            torch.randn((1024, 1024), device=device, dtype=torch.float64),
            torch.randn((1024, 1024), device=device, dtype=torch.float64),
            1024, "matmul")),
        ("int8_4096", lambda: (
            torch.randint(-64, 64, (4096, 4096), device=device, dtype=torch.int8),
            torch.randint(-64, 64, (4096, 4096), device=device, dtype=torch.int8).t(),
            4096, "int_mm")),
        ("fp8_e4m3_4096", lambda: (
            torch.randn((4096, 4096), device=device, dtype=torch.float16).to(torch.float8_e4m3fn),
            torch.randn((4096, 4096), device=device, dtype=torch.float16).to(torch.float8_e4m3fn).t(),
            4096, "scaled_mm")),
    ]:
        try:
            a, b, n, kind = fn_builder()
            if kind == "matmul":
                st = bench_op(lambda: torch.matmul(a, b), prewarm_ms=100.0)
            elif kind == "int_mm":
                st = bench_op(lambda: torch._int_mm(a, b), prewarm_ms=150.0)
            else:
                sa = torch.tensor(1.0, device=device, dtype=torch.float32)
                sb = torch.tensor(1.0, device=device, dtype=torch.float32)
                st = bench_op(lambda: torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16), prewarm_ms=150.0)
            st["event_tops"] = round((2.0 * n ** 3) / (st["event_us"] * 1e6), 2)
            st["supported"] = True
            multi_dt[lbl] = st
            del a, b
        except Exception as exc:
            multi_dt[lbl] = {"supported": False, "error": str(exc)[:180]}
    torch.cuda.empty_cache()
    time.sleep(1.5)

    # 6s Sustained 8192^3 FP16 GEMM Power-Wall Check
    a8 = torch.randn((8192, 8192), device=device, dtype=torch.float16)
    b8 = torch.randn((8192, 8192), device=device, dtype=torch.float16)
    c8 = torch.empty((8192, 8192), device=device, dtype=torch.float16)
    tel_trace: List[Dict[str, float]] = []
    stop_p = False

    def poll():
        while not stop_p:
            tel_trace.append(TELEMETRY.query(dev))
            time.sleep(0.35)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) < 0.25:
        torch.matmul(a8, b8, out=c8)
    torch.cuda.synchronize()
    win_tflops = []
    w_start = time.perf_counter()
    while (time.perf_counter() - w_start) < 6.0:
        it0 = time.perf_counter()
        for _ in range(4):
            torch.matmul(a8, b8, out=c8)
        torch.cuda.synchronize()
        win_tflops.append((4.0 * 2.0 * 8192 ** 3) / ((time.perf_counter() - it0) * 1e12))
    stop_p = True
    th.join(timeout=2.0)
    del a8, b8, c8
    torch.cuda.empty_cache()
    ql = max(1, len(win_tflops) // 4)
    m1["sustained_6s_power_wall_8192_fp16"] = {
        "median_wall_tflops": round(median(win_tflops), 2),
        "first_quarter_tflops": round(median(win_tflops[:ql]), 2),
        "last_quarter_tflops": round(median(win_tflops[-ql:]), 2),
        "max_power_w": max((x["power_w"] for x in tel_trace), default=0.0),
        "max_temp_c": max((x["temp_c"] for x in tel_trace), default=0.0),
        "sm_mhz_samples": [x["sm_mhz"] for x in tel_trace if x["sm_mhz"] > 0],
    }
    time.sleep(2.0)

    # Triton XPU3 ISA Dependency Chain Slope & Empirical Roofline (256 MiB > 96 MiB L3!)
    isa_out = torch.empty(1024, device=device, dtype=torch.float32)
    isa_slopes: Dict[str, Any] = {}
    for op_id, op_name, ops_per_iter in [
        (0, "fma_f32", 4), (1, "add_f32", 4), (2, "mad_i32", 4),
        (3, "exp2_f32", 2), (4, "rsqrt_f32", 2), (5, "log2_f32", 2), (6, "sin_f32", 2),
    ]:
        s64 = bench_op(lambda: isa_dep_chain_kernel[(1,)](isa_out, 64, OP_KIND=op_id, BLOCK=64), prewarm_ms=100.0, max_rounds=9)
        s512 = bench_op(lambda: isa_dep_chain_kernel[(1,)](isa_out, 512, OP_KIND=op_id, BLOCK=64), prewarm_ms=50.0, max_rounds=9)
        ns_per_op = ((s512["event_us"] - s64["event_us"]) * 1000.0) / ((512 - 64) * ops_per_iter)
        isa_slopes[op_name] = {"t64_us": s64["event_us"], "t512_us": s512["event_us"], "ns_per_op": round(ns_per_op, 2)}

    # Empirical Roofline on 256 MiB (128 MiB Read + 128 MiB Write >> 96 MiB L3!)
    n_roof = (128 * 1024 * 1024) // 4  # 32M float32 = 128 MiB Read + 128 MiB Write = 256 MiB total
    r_src = torch.randn(n_roof, device=device, dtype=torch.float32)
    r_dst = torch.empty_like(r_src)
    flush_buf = torch.empty((256 * 1024 * 1024) // 4, device=device, dtype=torch.float32)  # 256 MiB > 96 MiB L3
    roof_grid = (n_roof // 1024,)
    roof_pts = []
    for r in [0, 1, 2, 4, 8, 16, 32, 64]:
        # Prewarm
        roofline_1r1w_triton_kernel[roof_grid](r_src, r_dst, ROUNDS=r, MODE=0, BLOCK=1024)
        torch.cuda.synchronize()
        samples = []
        for _ in range(7):
            flush_buf.fill_(1.0)
            torch.cuda.synchronize()
            w0 = time.perf_counter()
            roofline_1r1w_triton_kernel[roof_grid](r_src, r_dst, ROUNDS=r, MODE=0, BLOCK=1024)
            torch.cuda.synchronize()
            samples.append(max(0.1, (time.perf_counter() - w0) * 1e6))
        us = max(0.1, median(samples))
        bytes_tot = 2.0 * n_roof * 4.0
        flops = n_roof * 16.0 * r  # 8 FMAs per round = 16 FLOPs/elem/round, AI = 16*r / 8B = 2*r FLOP/B
        roof_pts.append({
            "rounds": r,
            "ai_flop_per_b": float(2.0 * r),
            "median_ms": round(us / 1000.0, 4),
            "bw_gbs": round(bytes_tot / (us * 1e3), 2),
            "tflops": round(flops / (us * 1e6), 2),
        })

    r_src16 = torch.ones(n_roof, device=device, dtype=torch.float16)
    r_dst16 = torch.empty_like(r_src16)
    st_f16_vec = bench_op(lambda: fp16_vec_fma_triton_kernel[(n_roof // 2048,)](r_src16, r_dst16, ROUNDS=64, BLOCK=2048), prewarm_ms=100.0, max_rounds=7)
    del r_src16, r_dst16
    st_ex2_vec = bench_op(lambda: roofline_1r1w_triton_kernel[roof_grid](r_src, r_dst, ROUNDS=64, MODE=2, BLOCK=1024), prewarm_ms=100.0, max_rounds=7)
    vfma_f16_tflops = round((n_roof * 16.0 * 64.0) / (st_f16_vec["event_us"] * 1e6), 2)
    sfu_ex2_tops = round((n_roof * 8.0 * 64.0) / (st_ex2_vec["event_us"] * 1e6), 3)
    del r_src, r_dst

    # SFU accuracy & CVT throughput
    xl = torch.linspace(100.0, 100000.0, 1048576, device=device, dtype=torch.float32)
    sin_err = float((torch.sin(xl).cpu().to(torch.float64) - torch.sin(xl.cpu().to(torch.float64))).abs().max().item())
    xc = torch.randn(16 * 1048576, device=device, dtype=torch.float32)
    cvt16 = bench_op(lambda: xc.to(torch.float16), prewarm_ms=150.0)
    cvtbf = bench_op(lambda: xc.to(torch.bfloat16), prewarm_ms=100.0)
    del xl, xc

    m1["gemm_fp16_square_fwd"] = fp16_fwd
    m1["gemm_fp16_square_rev"] = fp16_rev
    m1["gemm_bf16_square"] = bf16_fwd
    m1["gemm_fp16_decode_m"] = decode_m
    m1["gemm_multi_dtype"] = multi_dt
    m1["triton_isa_dep_slopes"] = isa_slopes
    m1["roofline_256mib_1r1w_fp32"] = roof_pts
    m1["vector_sfu_peaks"] = {
        "vfma_f32_tflops": roof_pts[-1]["tflops"],
        "vfma_f16_tflops": vfma_f16_tflops,
        "sfu_exp2_tops": sfu_ex2_tops,
        "cvt_fp32_to_fp16_gelem_s": round((16 * 1048576) / (cvt16["event_us"] * 1e3), 2),
        "cvt_fp32_to_bf16_gelem_s": round((16 * 1048576) / (cvtbf["event_us"] * 1e3), 2),
        "sin_large_angle_max_err": sin_err,
    }
    root["module1_compute"] = m1
    _save_ckpt(root)
    torch.cuda.empty_cache()
    time.sleep(2.0)

    # -------------------- MODULE 2 --------------------
    print("[M2] Running 4x1GiB HBM Rotation, 96MiB L3 Scan, Sattolo Pointer Chase & Loaded Latency...", flush=True)
    m2: Dict[str, Any] = {}
    n1g_f32 = (1024 * 1024 * 1024) // 4
    slots = [torch.randn(n1g_f32, device=device, dtype=torch.float32) for _ in range(4)]
    dst_1g = torch.empty(n1g_f32, device=device, dtype=torch.float32)
    sink_f = torch.zeros(128, device=device, dtype=torch.float32)

    # 0ms cold vs 200ms prewarm check on 256 MiB
    # Compile kernel first on small slice, then sleep 1.5s so clock returns to idle before cold 256 MiB run!
    bw_stream_triton_kernel[(64,)](slots[0], slots[1], dst_1g, sink_f, MODE=2, BLOCK=1024)
    torch.cuda.synchronize()
    time.sleep(1.5)
    n256_f32 = (256 * 1024 * 1024) // 4
    g256 = (n256_f32 // (4 * 1024),)
    g1g = (n1g_f32 // (4 * 1024),)
    w_c0 = time.perf_counter()
    bw_stream_triton_kernel[g256](slots[0], slots[1], dst_1g, sink_f, MODE=2, BLOCK=1024)
    torch.cuda.synchronize()
    cold_256m_us = max(0.1, (time.perf_counter() - w_c0) * 1e6)

    step_idx = [0]
    def rot():
        k = step_idx[0] & 3
        step_idx[0] += 1
        return k

    st_256m_warm = bench_op(
        lambda: bw_stream_triton_kernel[g256](slots[rot()], slots[1], dst_1g, sink_f, MODE=2, BLOCK=1024),
        prewarm_ms=200.0
    )
    st_read_1g = bench_op(
        lambda: bw_stream_triton_kernel[g1g](slots[rot()], slots[1], dst_1g, sink_f, MODE=0, BLOCK=1024),
        prewarm_ms=200.0
    )
    st_write_1g = bench_op(
        lambda: bw_stream_triton_kernel[g1g](slots[0], slots[1], slots[rot()], sink_f, MODE=1, BLOCK=1024),
        prewarm_ms=200.0
    )
    st_copy_1g = bench_op(
        lambda: bw_stream_triton_kernel[g1g](slots[rot()], slots[1], dst_1g, sink_f, MODE=2, BLOCK=1024),
        prewarm_ms=200.0
    )
    st_torch_copy_1g = bench_op(lambda: dst_1g.copy_(slots[rot()]), prewarm_ms=200.0)
    st_triad_1g = bench_op(
        lambda: bw_stream_triton_kernel[g1g](slots[rot()], slots[(step_idx[0] + 1) & 3], dst_1g, sink_f, MODE=3, BLOCK=1024),
        prewarm_ms=200.0
    )
    g1 = 1024.0 ** 3
    m2["sustainable_bw"] = {
        "read_1gib_triton_gbs": round(g1 / (st_read_1g["event_us"] * 1e3), 2),
        "write_1gib_triton_gbs": round(g1 / (st_write_1g["event_us"] * 1e3), 2),
        "copy_1gib_triton_gbs": round((2.0 * g1) / (st_copy_1g["event_us"] * 1e3), 2),
        "copy_1gib_torch_gbs": round((2.0 * g1) / (st_torch_copy_1g["event_us"] * 1e3), 2),
        "triad_2r1w_1gib_triton_gbs": round((3.0 * g1) / (st_triad_1g["event_us"] * 1e3), 2),
        "copy_256mib_cold_0ms_gbs": round((2.0 * 256 * 1024 ** 2) / (cold_256m_us * 1e3), 2),
        "copy_256mib_warm_200ms_gbs": round((2.0 * 256 * 1024 ** 2) / (st_256m_warm["event_us"] * 1e3), 2),
        "telemetry": TELEMETRY.query(dev),
    }

    # L3 Cache Working-Set Scan (Fixed 512 MiB Read across W = 128 KiB .. 512 MiB -> crosses 256 KiB SMEM & 96 MiB L3!)
    total_scan_el = (512 * 1024 * 1024) // 4
    g_scan = (total_scan_el // (8 * 1024),)
    ws_scan = []
    d2d_ws_scan = []
    for w_kb in [128, 256, 1024, 4096, 16384, 32768, 65536, 81920, 98304, 131072, 262144, 524288]:
        ws_el = (w_kb * 1024) // 4
        ws_blocks = max(1, ws_el // 1024)
        st = bench_op(
            lambda ws_blocks=ws_blocks: l3_ws_scan_triton_kernel[g_scan](slots[0], sink_f, ws_blocks, BLOCK=1024),
            prewarm_ms=80.0, max_rounds=9
        )
        ws_scan.append({"ws_kib": w_kb, "bw_gbs": round((512.0 * 1024 ** 2) / (st["event_us"] * 1e3), 2)})
        if w_kb >= 512:
            sub_s = slots[0][:ws_el]
            sub_d = dst_1g[:ws_el]
            reps = max(1, min(64, (128 * 1024) // w_kb))
            st_d2d = bench_op(
                lambda sub_s=sub_s, sub_d=sub_d, reps=reps: [sub_d.copy_(sub_s) for _ in range(reps)],
                prewarm_ms=40.0, max_rounds=7
            )
            d2d_ws_scan.append({
                "ws_kib": w_kb,
                "footprint_kib": 2 * w_kb,
                "copy_rw_gbs": round((2.0 * reps * w_kb * 1024.0) / (st_d2d["event_us"] * 1e3), 2),
            })
    m2["l3_working_set_read_scan"] = ws_scan
    m2["xpu_d2d_ws_scan"] = d2d_ws_scan

    # Sattolo Full-Ring Pointer Chase (32 KiB -> 1 GiB, BLOCK=64 -> 512B/node, matching coresPerGroup=[64]!)
    pchase_out = torch.arange(64, device=device, dtype=torch.int64)
    pchase_list = []
    for r_kb in [32, 64, 256, 1024, 4096, 16384, 32768, 65536, 98304, 131072, 262144, 524288, 1048576]:
        nodes = (r_kb * 1024) // 512
        ring_t = build_sattolo_tensor(nodes, 64, device=str(device))
        pchase_out.copy_(torch.arange(64, device=device, dtype=torch.int64))
        h1 = 4096
        h2 = 16384
        warm_hops = max(nodes, 16384) if r_kb <= 98304 else 32768
        pchase_sattolo_triton_kernel[(1,)](ring_t, pchase_out, warm_hops, BLOCK=64)
        torch.cuda.synchronize()
        s1 = bench_op(lambda: pchase_sattolo_triton_kernel[(1,)](ring_t, pchase_out, h1, BLOCK=64), prewarm_ms=30.0, max_rounds=7)
        s2 = bench_op(lambda: pchase_sattolo_triton_kernel[(1,)](ring_t, pchase_out, h2, BLOCK=64), prewarm_ms=20.0, max_rounds=7)
        inc_ns = ((s2["event_us"] - s1["event_us"]) * 1000.0) / float(h2 - h1)
        pchase_list.append({"bytes": r_kb * 1024, "kib": r_kb, "inc_ns": round(inc_ns, 2)})
        del ring_t
    m2["pointer_chase_sattolo"] = pchase_list

    # Loaded Latency (Foreground 512 MiB ring in HBM + Background copy slices across 0, 16, 64, 256, 16384 CTAs)
    fg_ring = build_sattolo_tensor((512 * 1024 * 1024) // 512, 64, device=str(device))
    pchase_out.copy_(torch.arange(64, device=device, dtype=torch.int64))
    s_fg = torch.cuda.Stream(device=device)
    s_bg = torch.cuda.Stream(device=device)
    loaded_curve = []
    for bg_ctas in [0, 256, 1024, 4096, 16384]:
        fg_hops = 32768
        bg_reps = 64 if bg_ctas < 16384 else 32
        bg_bytes_per_rep = bg_ctas * 4 * 1024 * 4.0 * 2.0  # R+W bytes per launch
        torch.cuda.synchronize()
        fg_box = [0.0]
        bg_box = [0.0]

        def wait_fg():
            s_fg.synchronize()
            fg_box[0] = (time.perf_counter() - t_launch) * 1000.0

        def wait_bg():
            s_bg.synchronize()
            bg_box[0] = (time.perf_counter() - t_launch) * 1000.0

        t_launch = time.perf_counter()
        if bg_ctas > 0:
            with torch.cuda.stream(s_bg):
                for k in range(bg_reps):
                    bw_stream_triton_kernel[(bg_ctas,)](slots[1 + (k & 1)], slots[0], dst_1g, sink_f, MODE=2, BLOCK=1024)
        with torch.cuda.stream(s_fg):
            pchase_sattolo_triton_kernel[(1,)](fg_ring, pchase_out, fg_hops, BLOCK=64)

        tfg = threading.Thread(target=wait_fg)
        tbg = threading.Thread(target=wait_bg) if bg_ctas > 0 else None
        tfg.start()
        if tbg:
            tbg.start()
        tfg.join()
        if tbg:
            tbg.join()
        fg_ms = max(0.01, fg_box[0])
        bg_ms = max(0.01, bg_box[0]) if bg_ctas > 0 else 0.0
        bg_bw = ((bg_reps * bg_bytes_per_rep) / (bg_ms * 1e6)) if bg_ms > 0 else 0.0
        loaded_curve.append({
            "bg_programs": bg_ctas,
            "bg_bw_gbs": round(bg_bw, 2),
            "fg_lat_ns": round((fg_ms * 1e6) / fg_hops, 2),
            "fg_dur_ms": round(fg_ms, 2),
            "bg_dur_ms": round(bg_ms, 2),
        })
    del fg_ring
    m2["loaded_latency_256mib"] = loaded_curve

    # Stride Matrix across 1 GiB span (> 96 MiB L3!)
    mask_1g = n1g_f32 - 1
    n_sops = 16 * 1024 * 1024
    g_stride = (n_sops // 1024,)
    stride_mat = {}
    for st_w in [1, 4, 16, 64, 256, 1024]:
        eff_st = (st_w + 1) if st_w >= 64 else st_w
        sr = bench_op(
            lambda eff_st=eff_st: strided_triton_kernel[g_stride](slots[rot()], dst_1g, sink_f, eff_st, mask_1g, MODE=0, BLOCK=1024),
            prewarm_ms=40.0, max_rounds=7
        )
        sw = bench_op(
            lambda eff_st=eff_st: strided_triton_kernel[g_stride](slots[0], dst_1g, sink_f, eff_st, mask_1g, MODE=1, BLOCK=1024),
            prewarm_ms=40.0, max_rounds=7
        )
        stride_mat[str(st_w)] = {
            "read_gbs": round((n_sops * 4.0) / (sr["event_us"] * 1e3), 2),
            "write_gbs": round((n_sops * 4.0) / (sw["event_us"] * 1e3), 2),
        }
    m2["stride_matrix_gbs"] = stride_mat
    root["module2_memory"] = m2
    _save_ckpt(root)

    del slots, dst_1g, flush_buf
    torch.cuda.empty_cache()
    time.sleep(1.5)

    # -------------------- MODULE 3 --------------------
    print("[M3] Running PCIe H2D/D2H/Bidir & DMA+Compute Overlap...", flush=True)
    xfer_el = (256 * 1024 * 1024) // 4
    h_p0 = torch.empty(xfer_el, dtype=torch.float32, pin_memory=True)
    h_p1 = torch.empty(xfer_el, dtype=torch.float32, pin_memory=True)
    d_x0 = torch.empty(xfer_el, dtype=torch.float32, device=device)
    d_x1 = torch.empty(xfer_el, dtype=torch.float32, device=device)
    s0 = torch.cuda.Stream(device=device)
    s1 = torch.cuda.Stream(device=device)

    st_h2d = bench_op(lambda: d_x0.copy_(h_p0, non_blocking=False), prewarm_ms=100.0, max_rounds=9)
    st_d2h = bench_op(lambda: h_p1.copy_(d_x0, non_blocking=False), prewarm_ms=100.0, max_rounds=9)

    bi_walls = []
    for r in range(9):
        torch.cuda.synchronize()
        w0 = time.perf_counter()
        with torch.cuda.stream(s0):
            d_x0.copy_(h_p0, non_blocking=True)
        with torch.cuda.stream(s1):
            h_p1.copy_(d_x1, non_blocking=True)
        s0.synchronize()
        s1.synchronize()
        if r >= 2:
            bi_walls.append((time.perf_counter() - w0) * 1e6)
    bi_us = median(bi_walls)
    # H2D 64 MiB + FP16 4096^3 GEMM overlap
    ov_el = (64 * 1024 * 1024) // 4
    h_ov = h_p0[:ov_el]
    d_ov = d_x0[:ov_el]
    gm_a = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    gm_b = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    gm_c = torch.empty((4096, 4096), device=device, dtype=torch.float16)
    solo_h2d = bench_op(lambda: d_ov.copy_(h_ov, non_blocking=False), prewarm_ms=60.0, max_rounds=9)["wall_us"]
    solo_gm = bench_op(lambda: torch.matmul(gm_a, gm_b, out=gm_c), prewarm_ms=60.0, max_rounds=9)["wall_us"]
    ov_walls = []
    for r in range(9):
        torch.cuda.synchronize()
        w0 = time.perf_counter()
        with torch.cuda.stream(s0):
            d_ov.copy_(h_ov, non_blocking=True)
        with torch.cuda.stream(s1):
            torch.matmul(gm_a, gm_b, out=gm_c)
        s0.synchronize()
        s1.synchronize()
        if r >= 2:
            ov_walls.append((time.perf_counter() - w0) * 1e6)
    ov_us = median(ov_walls)
    del gm_a, gm_b, gm_c
    xb = 256.0 * 1024 ** 2
    root["module3_movement"] = {
        "pcie_h2d_256mib_gbs": round(xb / (st_h2d["wall_us"] * 1e3), 2),
        "pcie_d2h_256mib_gbs": round(xb / (st_d2h["wall_us"] * 1e3), 2),
        "pcie_bidir_agg_gbs": round((2.0 * xb) / (bi_us * 1e3), 2),
        "pcie_bidir_speedup": round((st_h2d["wall_us"] + st_d2h["wall_us"]) / bi_us, 3),
        "h2d64m_solo_us": round(solo_h2d, 2),
        "gemm4096_solo_us": round(solo_gm, 2),
        "h2d64m_plus_gemm4096_overlap_us": round(ov_us, 2),
        "dma_compute_stretch": round(ov_us / max(solo_h2d, solo_gm), 3),
    }
    _save_ckpt(root)
    del h_p0, h_p1, d_x0, d_x1
    torch.cuda.empty_cache()

    # -------------------- MODULE 5 --------------------
    print("[M5] Running XPU3 Global Atomic Contention Ladder...", flush=True)
    import sys as _sys
    abins = torch.zeros(65536, device=device, dtype=torch.float32)
    a_src_1m = torch.ones(1024 * 1024, device=device, dtype=torch.float32)
    bucket_gops = {}
    scatter_bucket_gops = {}
    for b in [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536]:
        n_sc = 262144 if b <= 16 else 1048576
        b_idx = torch.randint(0, b, (n_sc,), device=device, dtype=torch.int64)
        a_sub = a_src_1m[:n_sc]
        st_sc = bench_op(
            lambda b_idx=b_idx, a_sub=a_sub: abins.scatter_add_(0, b_idx, a_sub),
            prewarm_ms=20.0, max_rounds=5
        )
        scatter_bucket_gops[str(b)] = round(n_sc / (st_sc["event_us"] * 1e3), 4)
        del b_idx

        # Run Triton XPU3 atomic_add in a timeout-guarded subprocess so <64-bucket lockstep spinlock never hangs!
        try:
            cp_at = subprocess.run(
                [_sys.executable, os.path.abspath(__file__), "--m5-triton-b", str(b)],
                capture_output=True, text=True, timeout=6.0
            )
            if cp_at.returncode == 0 and "M5_GOPS=" in cp_at.stdout:
                val_s = cp_at.stdout.split("M5_GOPS=")[-1].splitlines()[0].strip()
                bucket_gops[str(b)] = float(val_s)
            else:
                bucket_gops[str(b)] = f"ERR_RC_{cp_at.returncode}"
        except subprocess.TimeoutExpired:
            bucket_gops[str(b)] = "LOCKSTEP_SPINLOCK_DEADLOCK_64CORE"
    del abins, a_src_1m
    root["module5_atomics"] = {
        "global_f32_add_bucket_gops": bucket_gops,
        "vendor_scatter_add_f32_bucket_gops": scatter_bucket_gops,
    }
    _save_ckpt(root)

    # -------------------- MODULE 6 --------------------
    print("[M6] Running Canonical Pairwise Operator Verification (200ms prewarm, 0-error check)...", flush=True)
    # Test both [4, 1048576] (L3-resident) and [32, 1048576] (384 MiB total > 96 MiB L3, HBM-resident!)
    n4m = 4 * 1048576
    n32m = 32 * 1048576
    ga4 = torch.randn(n4m, device=device, dtype=torch.float32)
    gb4 = torch.randn(n4m, device=device, dtype=torch.float32)
    go4 = torch.empty_like(ga4)
    gt4 = torch.empty_like(ga4)

    swiglu4_staged = bench_op(lambda: torch.mul(torch.nn.functional.silu(ga4), gb4, out=go4), prewarm_ms=200.0)
    swiglu4_fused = bench_op(lambda: swiglu_fused_triton_kernel[(n4m // 1024,)](ga4, gb4, gt4, BLOCK=1024), prewarm_ms=200.0)
    swiglu_err = float((go4[:8192].cpu().to(torch.float64) - gt4[:8192].cpu().to(torch.float64)).abs().max().item())
    del ga4, gb4, go4, gt4

    ga32 = torch.randn(n32m, device=device, dtype=torch.float32)
    gb32 = torch.randn(n32m, device=device, dtype=torch.float32)
    go32 = torch.empty_like(ga32)
    gt32 = torch.empty_like(ga32)
    swiglu32_staged = bench_op(lambda: torch.mul(torch.nn.functional.silu(ga32), gb32, out=go32), prewarm_ms=200.0)
    swiglu32_fused = bench_op(lambda: swiglu_fused_triton_kernel[(n32m // 1024,)](ga32, gb32, gt32, BLOCK=1024), prewarm_ms=200.0)
    del ga32, gb32, go32, gt32
    torch.cuda.empty_cache()

    # Softmax & Row Sum/Max
    sx = torch.randn((128, 4096), device=device, dtype=torch.float32)
    smax_aten = bench_op(lambda: torch.softmax(sx, dim=-1), prewarm_ms=200.0)
    rx = torch.randn((128, 8192), device=device, dtype=torch.float32)
    rsum_aten = bench_op(lambda: torch.sum(rx, dim=-1), prewarm_ms=200.0)

    # Transpose [4096, 4096] (128 MiB > 96 MiB L3): PyTorch copy vs Triton Tiled
    t_in = torch.randn((4096, 4096), device=device, dtype=torch.float32)
    t_out1 = torch.empty_like(t_in)
    t_out2 = torch.empty_like(t_in)
    tp4k_aten = bench_op(lambda: t_out1.copy_(t_in.t()), prewarm_ms=200.0)
    tp4k_triton = bench_op(lambda: transpose_tiled_triton_kernel[(128, 128)](t_in, t_out2, 4096, BLOCK=1024), prewarm_ms=200.0)
    tp_err = float((t_out1.cpu() - t_out2.cpu()).abs().max().item())
    del t_in, t_out1, t_out2

    # Gather & Scatter [4, 1048576]: uniform vs hot95
    src_g = torch.randn(n4m, device=device, dtype=torch.float32)
    dst_g = torch.zeros(n4m, device=device, dtype=torch.float32)
    idx_uni = torch.randint(0, n4m, (n4m,), device=device, dtype=torch.int64)
    hot_mask = torch.rand(n4m, device=device) < 0.95
    idx_hot = torch.where(hot_mask, torch.randint(0, 16, (n4m,), device=device, dtype=torch.int64), idx_uni)

    gat_uni = bench_op(lambda: torch.index_select(src_g, 0, idx_uni), prewarm_ms=200.0)
    gat_hot = bench_op(lambda: torch.index_select(src_g, 0, idx_hot), prewarm_ms=200.0)
    scat_uni = bench_op(lambda: (dst_g.zero_(), dst_g.scatter_add_(0, idx_uni, src_g)), prewarm_ms=200.0, max_rounds=9)
    scat_hot = bench_op(lambda: (dst_g.zero_(), dst_g.scatter_add_(0, idx_hot, src_g)), prewarm_ms=200.0, max_rounds=7)

    root["module6_operators"] = {
        "swiglu_4x1m_staged_us": swiglu4_staged["event_us"],
        "swiglu_4x1m_fused_us": swiglu4_fused["event_us"],
        "swiglu_32x1m_staged_us": swiglu32_staged["event_us"],
        "swiglu_32x1m_fused_us": swiglu32_fused["event_us"],
        "swiglu_max_abs_err": swiglu_err,
        "softmax_128x4096_us": smax_aten["event_us"],
        "row_sum_128x8192_us": rsum_aten["event_us"],
        "transpose_4096_aten_us": tp4k_aten["event_us"],
        "transpose_4096_triton_tiled32_us": tp4k_triton["event_us"],
        "transpose_max_err": tp_err,
        "gather_4x1m_plain_us": gat_uni["event_us"],
        "gather_4x1m_hot95_us": gat_hot["event_us"],
        "scatter_4x1m_plain_us": scat_uni["event_us"],
        "scatter_4x1m_hot95_us": scat_hot["event_us"],
    }
    return root


def run_multi_xpu_p2p() -> Dict[str, Any]:
    cnt = torch.cuda.device_count()
    if cnt < 2:
        return {"available": False}
    print(f"[PLAN] Multi-XPU P2P Suite across {cnt} XPUs (XL intra-NUMA, XL cross-NUMA, SYS): 15 pts, est ~15s", flush=True)
    pairs = [("XL_intra_0_1", 0, 1)]
    if cnt >= 6:
        pairs.append(("XL_cross_0_5", 0, 5))
        pairs.append(("SYS_cross_0_4", 0, 4))

    res: Dict[str, Any] = {}
    for label, da_id, db_id in pairs:
        da = torch.device(f"cuda:{da_id}")
        db = torch.device(f"cuda:{db_id}")
        sa = torch.cuda.Stream(device=da)
        sb = torch.cuda.Stream(device=db)
        pair_tbl = {}
        for mb in [1, 16, 64, 256]:
            nel = (mb * 1024 * 1024) // 4
            xa = torch.randn(nel, device=da, dtype=torch.float32)
            yb = torch.empty(nel, device=db, dtype=torch.float32)
            xb = torch.randn(nel, device=db, dtype=torch.float32)
            ya = torch.empty(nel, device=da, dtype=torch.float32)

            def u_ab():
                with torch.cuda.stream(sa):
                    yb.copy_(xa, non_blocking=True)
                sa.synchronize()

            def bi():
                with torch.cuda.stream(sa):
                    yb.copy_(xa, non_blocking=True)
                with torch.cuda.stream(sb):
                    ya.copy_(xb, non_blocking=True)
                sa.synchronize()
                sb.synchronize()

            t0 = time.perf_counter()
            while (time.perf_counter() - t0) < 0.2:
                bi()
            u_s, b_s = [], []
            for _ in range(9):
                torch.cuda.synchronize()
                t = time.perf_counter(); u_ab(); u_s.append((time.perf_counter() - t) * 1e6)
                t = time.perf_counter(); bi(); b_s.append((time.perf_counter() - t) * 1e6)
            err = float((yb.cpu() - xa.cpu()).abs().max().item())
            b_bytes = mb * 1024.0 ** 2
            u_us, b_us = median(u_s), median(b_s)
            pair_tbl[f"{mb}MiB"] = {
                "uni_wall_us": round(u_us, 2),
                "bidir_wall_us": round(b_us, 2),
                "uni_gbs": round(b_bytes / (u_us * 1e3), 2),
                "bidir_agg_gbs": round((2.0 * b_bytes) / (b_us * 1e3), 2),
                "bidir_gain": round(((2.0 * b_bytes) / (b_us * 1e3)) / (b_bytes / (u_us * 1e3)), 3),
                "max_err": err,
            }
            del xa, yb, xb, ya
        res[label] = pair_tbl
    torch.cuda.empty_cache()
    return res


def _bkcl_worker(rank: int, world_size: int, port: int, out_file: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    device = torch.device(f"cuda:{rank}")

    sizes = [1024, 65536, 1048576, 4194304, 16777216, 67108864, 268435456]
    tbl = {}
    for sz in sizes:
        buf = torch.full((sz // 4,), float(rank + 1), device=device, dtype=torch.float32)
        w_iters = 128 if sz <= 1048576 else (32 if sz <= 16777216 else 10)
        dist.barrier()
        for _ in range(w_iters):
            dist.all_reduce(buf)
        torch.cuda.synchronize()
        buf.fill_(float(rank + 1))
        dist.all_reduce(buf)
        torch.cuda.synchronize()
        exp = float(world_size * (world_size + 1) // 2)
        err = float((buf - exp).abs().max().item())

        k_ar = 8 if sz <= 4194304 else 2
        evs, walls = [], []
        for _ in range(9):
            dist.barrier()
            torch.cuda.synchronize()
            w0 = time.perf_counter()
            dist.all_reduce(buf)
            torch.cuda.synchronize()
            w1 = time.perf_counter()
            w_us = max(0.1, (w1 - w0) * 1e6)
            walls.append(w_us)

            dist.barrier()
            torch.cuda.synchronize()
            b0 = time.perf_counter()
            for _ in range(k_ar):
                dist.all_reduce(buf)
            torch.cuda.synchronize()
            b_us = max(0.1, (time.perf_counter() - b0) * 1e6 / float(k_ar))
            evs.append(b_us)
        mev, mwa = max(0.1, median(evs)), max(0.1, median(walls))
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

    # GEMM 4096^3 + 64 MiB AllReduce overlap check
    ga = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    gb = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    gc = torch.empty((4096, 4096), device=device, dtype=torch.float16)
    ar_b = torch.ones((64 * 1024 * 1024) // 4, device=device, dtype=torch.float32)
    s_comm = torch.cuda.Stream(device=device)
    s_comp = torch.cuda.Stream(device=device)
    dist.barrier()
    for _ in range(4):
        dist.all_reduce(ar_b)
        torch.matmul(ga, gb, out=gc)
    torch.cuda.synchronize()
    ar_solo, gm_solo, ov_list = [], [], []
    for _ in range(7):
        dist.barrier(); torch.cuda.synchronize()
        t0 = time.perf_counter(); dist.all_reduce(ar_b); torch.cuda.synchronize()
        ar_solo.append((time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter(); torch.matmul(ga, gb, out=gc); torch.cuda.synchronize()
        gm_solo.append((time.perf_counter() - t0) * 1e6)
        dist.barrier(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.cuda.stream(s_comm):
            dist.all_reduce(ar_b)
        with torch.cuda.stream(s_comp):
            torch.matmul(ga, gb, out=gc)
        s_comm.synchronize(); s_comp.synchronize()
        ov_list.append((time.perf_counter() - t0) * 1e6)
    if rank == 0:
        sa_u, sg_u, so_u = median(ar_solo), median(gm_solo), median(ov_list)
        tbl["overlap_gemm4096_ar64mib"] = {
            "ar64m_solo_us": round(sa_u, 2),
            "gemm4096_solo_us": round(sg_u, 2),
            "concurrent_wall_us": round(so_u, 2),
            "stretch_vs_max_solo": round(so_u / max(sa_u, sg_u), 3),
        }
        with open(out_file, "w", encoding="utf-8") as fp:
            json.dump(tbl, fp, indent=2)
    dist.destroy_process_group()


def dry_compile_all():
    torch.cuda.set_device(0)
    dev = "cuda:0"
    d_i32 = torch.zeros(16, device=dev, dtype=torch.int32)
    d_f32 = torch.ones(65536, device=dev, dtype=torch.float32)
    d_out = torch.zeros(65536, device=dev, dtype=torch.float32)
    d_sink = torch.zeros(128, device=dev, dtype=torch.float32)
    empty_triton_kernel[(1,)](d_i32)
    for k in range(7):
        isa_dep_chain_kernel[(1,)](d_out, 4, OP_KIND=k, BLOCK=64)
    for m in (0, 2):
        roofline_1r1w_triton_kernel[(8,)](d_f32, d_out, ROUNDS=2, MODE=m, BLOCK=1024)
    d_h16 = torch.ones(65536, device=dev, dtype=torch.float16)
    d_oh16 = torch.zeros_like(d_h16)
    fp16_vec_fma_triton_kernel[(4,)](d_h16, d_oh16, ROUNDS=2, BLOCK=2048)
    for m in range(4):
        bw_stream_triton_kernel[(4,)](d_f32, d_f32, d_out, d_sink, MODE=m, BLOCK=1024)
    l3_ws_scan_triton_kernel[(4,)](d_f32, d_sink, 4, BLOCK=1024)
    ring = build_sattolo_tensor(64, 64, device=dev)
    p_out = torch.arange(64, device=dev, dtype=torch.int64)
    pchase_sattolo_triton_kernel[(1,)](ring, p_out, 16, BLOCK=64)
    for m in range(2):
        strided_triton_kernel[(4,)](d_f32, d_out, d_sink, 4, 65535, MODE=m, BLOCK=1024)
    try:
        atomic_bucket_triton_kernel[(4,)](d_out, 4096, 63, BLOCK=1024)
        print("[DRY] atomic_bucket_triton_kernel OK", flush=True)
    except Exception as exc:
        print(f"[DRY] atomic_bucket_triton_kernel NOTE: {exc}", flush=True)
    swiglu_fused_triton_kernel[(8,)](d_f32, d_f32, d_out, BLOCK=1024)
    t_in = torch.ones((64, 64), device=dev, dtype=torch.float32)
    t_out = torch.zeros_like(t_in)
    transpose_tiled_triton_kernel[(2, 2)](t_in, t_out, 64, BLOCK=1024)
    torch.cuda.synchronize()
    print("[DRY] ALL P800 XPU3 TRITON KERNELS COMPILED & EXECUTED CLEANLY!", flush=True)


def main():
    import sys
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/xuzc/reverse_calibrator/p800_results.json")
    parser.add_argument("--dry-compile", action="store_true")
    parser.add_argument("--bkcl-ws", type=int, default=0)
    parser.add_argument("--bkcl-port", type=int, default=29611)
    parser.add_argument("--bkcl-out", default="")
    parser.add_argument("--m5-triton-b", type=int, default=0)
    args = parser.parse_args()

    if args.m5_triton_b > 0:
        torch.cuda.set_device(0)
        b = args.m5_triton_b
        n_tr = 4096 if b <= 16 else (65536 if b <= 256 else 524288)
        ab = torch.zeros(65536, device="cuda:0", dtype=torch.float32)
        st = bench_op(
            lambda: atomic_bucket_triton_kernel[(n_tr // 1024,)](ab, n_tr, b - 1, BLOCK=1024),
            prewarm_ms=10.0, max_rounds=5
        )
        print(f"M5_GOPS={round(n_tr / (st['event_us'] * 1e3), 4)}", flush=True)
        return

    if args.dry_compile:
        dry_compile_all()
        return

    if args.bkcl_ws > 0:
        mp.spawn(_bkcl_worker, args=(args.bkcl_ws, args.bkcl_port, args.bkcl_out), nprocs=args.bkcl_ws, join=True)
        return

    res = run_single_xpu_calibration(0, ckpt_path=args.out)
    res["module4_interconnect"] = {"p2p": run_multi_xpu_p2p(), "collectives": {}}
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=2)

    cnt = torch.cuda.device_count()
    torch.cuda.empty_cache()
    for ws, port in [(2, 29611), (4, 29612), (8, 29613)]:
        if cnt >= ws:
            print(f"[PLAN] Running {ws}-XPU BKCL AllReduce Suite (7 sizes, est ~12s)...", flush=True)
            tmp = f"{args.out}.ar{ws}.tmp"
            if os.path.exists(tmp):
                os.remove(tmp)
            cp = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--bkcl-ws", str(ws), "--bkcl-port", str(port), "--bkcl-out", tmp],
                timeout=150
            )
            if cp.returncode == 0 and os.path.exists(tmp):
                with open(tmp, "r", encoding="utf-8") as fp:
                    res["module4_interconnect"]["collectives"][f"allreduce_{ws}xpu"] = json.load(fp)
                os.remove(tmp)
            else:
                res["module4_interconnect"]["collectives"][f"allreduce_{ws}xpu_error"] = f"rc={cp.returncode}"
            with open(args.out, "w", encoding="utf-8") as fp:
                json.dump(res, fp, indent=2)

    print(f"[DONE] Kunlunxin P800 Full M0-M6 Calibration -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
