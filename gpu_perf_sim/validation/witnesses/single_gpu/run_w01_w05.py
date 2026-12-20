#!/usr/bin/env python3
"""Phase 3 Wave 3C-1 — Live Single-GPU Prospective Witnesses W01-W05 Runner & Scorer.

Executes all 60 sealed prospective single-GPU conditions (W01-W05) EXCLUSIVELY on GPU 0
per Astra Gate #2.5 §§6.3 & 8:
  - Enforces MACA_VISIBLE_DEVICES=0 and CUDA_VISIBLE_DEVICES=0 before any GPU init.
  - Verifies w01_w10_frozen_predictions.json SHA-256 BEFORE running and AFTER scoring.
  - Compiles handwritten MACA C++17 kernels (w01_w05_kernels_*.cu) to build/phase3_w01_w05/
    and extracts both xcore1000 `.s` compiler metadata (MT regs, ST regs, spills, max_warps_per_peu)
    and runtime occupancy diagnostics.
  - Allocates cold rotating ring buffers (`ring_size >= 2` covering `>= 96 MiB` total ring footprint
    = 12x C550's 8 MiB L2 cache) to strictly honor `cache_protocol="rotate_all"`.
  - Verifies independent numerical correctness against PyTorch FP32/FP64 reference on ALL 60
    conditions and ALL candidate schedule arms.
  - Measures BOTH `T_body_us` (`B=32` stream-amortized batch, zero intra-batch events) AND
    `T_full_us` (isolated single-launch `mcEventRecord` bracket) across 3 randomized blocks x 5 reps.
  - Writes `w01_w05_live_measurements.json` and `w01_w05_scorecard.json`.
"""

from __future__ import annotations

import os

# STRICT HARDWARE ISOLATION: MUST happen before importing torch or loading libmcruntime!
os.environ["MACA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import ctypes
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SINGLE_GPU_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SINGLE_GPU_DIR.parents[2]
BUILD_DIR = PROJECT_ROOT / "build" / "phase3_w01_w05"
FROZEN_JSON_PATH = SINGLE_GPU_DIR / "w01_w10_frozen_predictions.json"
LIVE_OUTPUT_PATH = SINGLE_GPU_DIR / "w01_w05_live_measurements.json"
SCORECARD_OUTPUT_PATH = SINGLE_GPU_DIR / "w01_w05_scorecard.json"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from validation.witnesses.single_gpu.w01_w05_scoring import (  # noqa: E402
    EXPECTED_FROZEN_SHA256,
    parse_asm_kernel_table,
    score_w01_w05,
    summarize_samples,
    verify_frozen_predictions_sha256,
)

MXCC_PATH = Path("/opt/maca/mxgpu_llvm/bin/mxcc")
MIN_RING_TOTAL_BYTES = 96 * 1024 * 1024  # 96 MiB = 12x C550 8 MiB L2 cache (>= 64 MiB required)
MAX_RING_SLOTS = 64
BATCH_B = 32
NUM_RANDOMIZED_BLOCKS = 3
TIMED_REPS_PER_BLOCK = 5
WARMUP_BLOCK0 = 5
WARMUP_LATER_BLOCKS = 2


# ============================================================================
# ctypes C-ABI Bindings to libw01_w05_kernels.so
# ============================================================================


class ContractionSlotPtrs(ctypes.Structure):
    _fields_ = [
        ("A", ctypes.c_void_p),
        ("B", ctypes.c_void_p),
        ("C", ctypes.c_void_p),
        ("scratch", ctypes.c_void_p),
    ]


class ContractionConfig(ctypes.Structure):
    _fields_ = [
        ("algo", ctypes.c_int),
        ("dtype", ctypes.c_int),
        ("M", ctypes.c_int),
        ("N", ctypes.c_int),
        ("K", ctypes.c_int),
        ("tile_m", ctypes.c_int),
        ("tile_n", ctypes.c_int),
        ("split_k", ctypes.c_int),
        ("mapping_mode", ctypes.c_int),
        ("residency_lim", ctypes.c_int),
        ("load_q", ctypes.c_int),
    ]


class KernelDiag(ctypes.Structure):
    _fields_ = [
        ("block_threads", ctypes.c_int),
        ("grid_ctas", ctypes.c_int),
        ("num_regs", ctypes.c_int),
        ("static_shared_bytes", ctypes.c_size_t),
        ("dynamic_shared_bytes", ctypes.c_size_t),
        ("local_bytes", ctypes.c_size_t),
        ("occupancy_blocks_per_cu", ctypes.c_int),
        ("kernel_launches", ctypes.c_int),
    ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "block_threads": int(self.block_threads),
            "grid_ctas": int(self.grid_ctas),
            "num_regs": int(self.num_regs),
            "static_shared_bytes": int(self.static_shared_bytes),
            "dynamic_shared_bytes": int(self.dynamic_shared_bytes),
            "total_shared_bytes": int(self.static_shared_bytes + self.dynamic_shared_bytes),
            "local_bytes": int(self.local_bytes),
            "occupancy_blocks_per_cu": int(self.occupancy_blocks_per_cu),
            "kernel_launches": int(self.kernel_launches),
        }


class GenericSlotPtrs(ctypes.Structure):
    _fields_ = [
        ("p0", ctypes.c_void_p),
        ("p1", ctypes.c_void_p),
        ("p2", ctypes.c_void_p),
        ("p3", ctypes.c_void_p),
        ("p4", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("scratch0", ctypes.c_void_p),
        ("scratch1", ctypes.c_void_p),
    ]


class GenericOpConfig(ctypes.Structure):
    _fields_ = [
        ("op_kind", ctypes.c_int),
        ("p_a", ctypes.c_int),
        ("p_b", ctypes.c_int),
        ("p_c", ctypes.c_int),
        ("p_d", ctypes.c_int),
        ("p_e", ctypes.c_int),
        ("p_f", ctypes.c_int),
        ("p_g", ctypes.c_int),
        ("p_h", ctypes.c_int),
        ("f_param", ctypes.c_float),
    ]


def compile_and_load_kernels() -> Tuple[ctypes.CDLL, Dict[str, Dict[str, Any]], str]:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cu1 = SINGLE_GPU_DIR / "w01_w05_kernels_w01_w02.cu"
    cu2 = SINGLE_GPU_DIR / "w01_w05_kernels_w03_w04_w05.cu"
    so_path = BUILD_DIR / "libw01_w05_kernels.so"
    s1_path = BUILD_DIR / "w01_w05_kernels_w01_w02.s"
    s2_path = BUILD_DIR / "w01_w05_kernels_w03_w04_w05.s"

    ver_proc = subprocess.run([str(MXCC_PATH), "--version"], capture_output=True, text=True, check=True)
    mxcc_ver = next((ln.strip() for ln in ver_proc.stdout.splitlines() if ln.strip()), "mxcc")

    need_build = (
        not so_path.is_file()
        or so_path.stat().st_mtime < cu1.stat().st_mtime
        or so_path.stat().st_mtime < cu2.stat().st_mtime
    )
    if need_build:
        cmd = [
            str(MXCC_PATH),
            "-gcc-version=11",
            "-x",
            "maca",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            "-I/opt/maca/include",
            str(cu1),
            str(cu2),
            "-L/opt/maca/lib",
            "-Wl,-rpath,/opt/maca/lib",
            "-lmcruntime",
            "-o",
            str(so_path),
        ]
        subprocess.run(cmd, check=True)

    # Emit xcore1000 device assembly `.s` if missing or stale
    src_root = str(PROJECT_ROOT / "src")
    if src_root not in sys.path:
        sys.path.insert(0, src_root)
    from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import compile_xcore1000_assembly

    for cu_p, s_p in ((cu1, s1_path), (cu2, s2_path)):
        if not s_p.is_file() or s_p.stat().st_mtime < cu_p.stat().st_mtime:
            compile_xcore1000_assembly(cu_p, s_p, mxcc_path=MXCC_PATH)

    asm_meta = parse_asm_kernel_table([s1_path, s2_path])

    lib = ctypes.CDLL(str(so_path))
    lib.w12_query_diag.argtypes = [ctypes.POINTER(ContractionConfig), ctypes.POINTER(KernelDiag)]
    lib.w12_query_diag.restype = ctypes.c_int
    lib.w12_launch_once.argtypes = [ctypes.POINTER(ContractionConfig), ctypes.POINTER(ContractionSlotPtrs)]
    lib.w12_launch_once.restype = ctypes.c_int
    lib.w12_measure_block.argtypes = [
        ctypes.POINTER(ContractionConfig),
        ctypes.POINTER(ContractionSlotPtrs),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.w12_measure_block.restype = ctypes.c_int

    lib.w35_query_diag.argtypes = [ctypes.POINTER(GenericOpConfig), ctypes.POINTER(KernelDiag)]
    lib.w35_query_diag.restype = ctypes.c_int
    lib.w35_launch_once.argtypes = [ctypes.POINTER(GenericOpConfig), ctypes.POINTER(GenericSlotPtrs)]
    lib.w35_launch_once.restype = ctypes.c_int
    lib.w35_measure_block.argtypes = [
        ctypes.POINTER(GenericOpConfig),
        ctypes.POINTER(GenericSlotPtrs),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.w35_measure_block.restype = ctypes.c_int

    return lib, asm_meta, mxcc_ver


# ============================================================================
# Helper: Torch Dtype, TF32 Rounding, Ring Size, and Sentinel Drift Check
# ============================================================================


def torch_dtype_of(dt: str) -> torch.dtype:
    if dt == "fp16":
        return torch.float16
    if dt == "bf16":
        return torch.bfloat16
    if dt == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dt}")


def round_to_tf32(x_f32: torch.Tensor) -> torch.Tensor:
    """Truncate IEEE FP32 tensor mantissa to 10-bit TF32 (hardware RTZ on bits [12:0])."""
    bits = x_f32.view(torch.int32)
    truncated = bits & ~0x1FFF
    return truncated.view(torch.float32)


def compute_ring_size(slot_bytes: int, min_total_bytes: int = MIN_RING_TOTAL_BYTES) -> int:
    eff_b = max(4096, int(slot_bytes))
    r = max(2, math.ceil(min_total_bytes / float(eff_b)))
    return min(MAX_RING_SLOTS, r)


def measure_sentinel_bandwidth_gbps() -> Dict[str, float]:
    """Measure 64 MiB streaming copy bandwidth on GPU 0 as a session clock/thermal sentinel."""
    n_bytes = 64 * 1024 * 1024
    src = torch.randn(n_bytes // 4, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(7):
        ev0.record()
        for _ in range(8):
            dst.copy_(src)
        ev1.record()
        torch.cuda.synchronize()
        us = (ev0.elapsed_time(ev1) * 1000.0) / 8.0
        samples.append(us)
    med_us = summarize_samples(samples)["median"]
    gbps = (2.0 * n_bytes) / (med_us * 1e-6) / 1e9
    del src, dst
    torch.cuda.empty_cache()
    return {"median_us": med_us, "achieved_gbps": gbps}


def match_asm_entry(asm_table: Mapping[str, Dict[str, Any]], substrings: Sequence[str]) -> Optional[Dict[str, Any]]:
    for sym, meta in asm_table.items():
        if all(sub in sym for sub in substrings):
            return {
                "symbol": sym,
                "num_mt_regs": meta["num_mt_regs"],
                "num_st_regs": meta["num_st_regs"],
                "max_warps_per_peu": meta["max_warps_per_peu"],
                "spill_ops": meta["spill_ops"],
                "mma_ops": meta["mma_ops"],
                "ldg_b128_ops": meta["ldg_b128_ops"],
                "ldg_bsm_ops": meta["ldg_bsm_ops"],
                "gvmcnt_ops": meta["gvmcnt_ops"],
            }
    return None


# ============================================================================
# Witness Execution Specs & Reference Verifiers
# ============================================================================


class ArmRunner:
    """Encapsulates one compiled kernel schedule arm on a rotating cold buffer ring."""

    def __init__(
        self,
        arm_id: str,
        diag: Dict[str, Any],
        asm_info: Optional[Dict[str, Any]],
        ring_size: int,
        slot_bytes: int,
        launch_once_fn: Callable[[], None],
        read_slot0_output_fn: Callable[[], torch.Tensor],
        measure_block_fn: Callable[[int, int], Tuple[List[float], List[float]]],
        keepalive: Any = None,
    ) -> None:
        self.arm_id = arm_id
        self.diag = diag
        self.asm_info = asm_info
        self.ring_size = ring_size
        self.slot_bytes = slot_bytes
        self.launch_once_fn = launch_once_fn
        self.read_slot0_output_fn = read_slot0_output_fn
        self.measure_block_fn = measure_block_fn
        self._keepalive = keepalive
        self.body_samples_us: List[float] = []
        self.full_samples_us: List[float] = []
        self.verified: bool = False
        self.max_abs_err: float = float("inf")
        self.extra_metrics: Dict[str, Any] = {}


def measure_witness_group(
    witness_id: str,
    cases: Sequence[Mapping[str, Any]],
    build_case_fn: Callable[[Mapping[str, Any]], Dict[str, Any]],
    rng_seed: int,
) -> List[Dict[str, Any]]:
    """Verify and measure all 12 cases of one witness (W01..W05) with 3 randomized blocks x 5 reps,
    releasing VRAM cleanly after each witness so peak GPU 0 memory stays < 4 GiB!"""
    print(f"\n[{witness_id}] Building & verifying {len(cases)} conditions on GPU 0...")
    prepared: List[Dict[str, Any]] = []
    all_arms: List[Tuple[str, ArmRunner]] = []

    for fc in cases:
        cid = str(fc["case_id"])
        ctx = build_case_fn(fc)
        ref_out: torch.Tensor = ctx["ref_out"]
        tol: float = float(ctx["tolerance"])
        arms: List[ArmRunner] = ctx["arms"]

        for arm in arms:
            arm.launch_once_fn()
            actual = arm.read_slot0_output_fn()
            finite_ok = bool(torch.isfinite(actual.float()).all().item())
            diff = (actual.float() - ref_out.float()).abs()
            max_err = float(diff.max().item()) if finite_ok else float("inf")
            arm.max_abs_err = max_err
            arm.verified = bool(finite_ok and max_err <= tol)
            if "extra_verify_fn" in ctx:
                arm.extra_metrics.update(ctx["extra_verify_fn"](actual))
            if not arm.verified:
                print(
                    f"  [WARN] Verification FAILED on {cid} arm={arm.arm_id}: "
                    f"max_abs_err={max_err:.6g} > tol={tol:.6g} (finite={finite_ok})"
                )
            all_arms.append((cid, arm))

        prepared.append(ctx)

    # 3 randomized complete blocks x 5 reps across all unique arms in this witness
    rng = random.Random(rng_seed)
    for blk in range(NUM_RANDOMIZED_BLOCKS):
        order = list(range(len(all_arms)))
        rng.shuffle(order)
        warmup = WARMUP_BLOCK0 if blk == 0 else WARMUP_LATER_BLOCKS
        for idx in order:
            _, arm = all_arms[idx]
            b_us, f_us = arm.measure_block_fn(warmup, TIMED_REPS_PER_BLOCK)
            arm.body_samples_us.extend(b_us)
            arm.full_samples_us.extend(f_us)

    # Optional vendor reference timing (e.g. W02 torch.matmul mcBLAS)
    results: List[Dict[str, Any]] = []
    for fc, ctx in zip(cases, prepared):
        cid = str(fc["case_id"])
        arms = ctx["arms"]
        target_arm_id = str(ctx["target_arm_id"])
        selected_arm_id = str(ctx["model_selected_arm_id"])

        arm_by_id = {a.arm_id: a for a in arms}
        target_arm = arm_by_id[target_arm_id]
        sel_arm = arm_by_id[selected_arm_id]

        arm_summaries: List[Dict[str, Any]] = []
        for a in arms:
            bs = summarize_samples(a.body_samples_us)
            fs = summarize_samples(a.full_samples_us)
            arm_summaries.append(
                {
                    "arm_id": a.arm_id,
                    "verified": a.verified,
                    "max_abs_err": a.max_abs_err,
                    "ring_size": a.ring_size,
                    "slot_bytes": a.slot_bytes,
                    "total_ring_bytes": a.ring_size * a.slot_bytes,
                    "T_body_us": bs["median"],
                    "T_body_stats_us": bs,
                    "T_body_samples_us": [round(x, 4) for x in a.body_samples_us],
                    "T_full_us": fs["median"],
                    "T_full_stats_us": fs,
                    "T_full_samples_us": [round(x, 4) for x in a.full_samples_us],
                    "runtime_kernel_diag": a.diag,
                    "compiler_asm_meta": a.asm_info,
                    "extra_metrics": a.extra_metrics,
                }
            )

        verified_arms = [s for s in arm_summaries if s["verified"]]
        best_summary = (
            min(verified_arms, key=lambda s: float(s["T_body_us"]))
            if verified_arms
            else arm_summaries[0]
        )
        target_summary = next(s for s in arm_summaries if s["arm_id"] == target_arm_id)
        sel_summary = next(s for s in arm_summaries if s["arm_id"] == selected_arm_id)

        vendor_body_us: Optional[float] = None
        vendor_full_us: Optional[float] = None
        if "vendor_bench_fn" in ctx:
            vendor_body_us, vendor_full_us = ctx["vendor_bench_fn"]()

        rec = {
            "witness_id": witness_id,
            "case_id": cid,
            "execution_mode": fc["witness_kind"]["execution_mode"],
            "verified": bool(target_arm.verified),
            "all_arms_verified": all(a.verified for a in arms),
            "max_abs_err": target_arm.max_abs_err,
            "tolerance": float(ctx["tolerance"]),
            "target_arm_id": target_arm_id,
            "T_body_us": float(target_summary["T_body_us"]),
            "T_full_us": float(target_summary["T_full_us"]),
            "T_body_iqr_us": float(target_summary["T_body_stats_us"]["iqr"]),
            "T_full_iqr_us": float(target_summary["T_full_stats_us"]["iqr"]),
            "model_selected_arm_id": selected_arm_id,
            "T_model_selected_arm_body_us": float(sel_summary["T_body_us"]),
            "T_model_selected_arm_full_us": float(sel_summary["T_full_us"]),
            "best_arm_id": str(best_summary["arm_id"]),
            "T_best_arm_body_us": float(best_summary["T_body_us"]),
            "T_best_arm_full_us": float(best_summary["T_full_us"]),
            "num_candidate_arms": len(arm_summaries),
            "T_vendor_optional_body_us": vendor_body_us,
            "T_vendor_optional_full_us": vendor_full_us,
            "runtime_kernel_diag": target_summary["runtime_kernel_diag"],
            "compiler_asm_meta": target_summary["compiler_asm_meta"],
            "arms": arm_summaries,
        }
        if "case_notes" in ctx:
            rec["notes"] = ctx["case_notes"]

        v_str = f" (mcBLAS={vendor_body_us:.2f} us)" if vendor_body_us is not None else ""
        print(
            f"  {cid:48s} | ver={str(rec['verified']):5s} err={rec['max_abs_err']:.4g} | "
            f"T_body={rec['T_body_us']:7.2f} us (best={rec['T_best_arm_body_us']:7.2f}) | "
            f"T_full={rec['T_full_us']:7.2f} us{v_str}"
        )
        results.append(rec)

    del prepared, all_arms
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return results


# ============================================================================
# Builders for W01, W02, W03, W04, W05
# ============================================================================


def make_contraction_arm(
    lib: ctypes.CDLL,
    asm_meta: Mapping[str, Dict[str, Any]],
    arm_id: str,
    cfg: ContractionConfig,
    ring_A: Sequence[torch.Tensor],
    ring_B: Sequence[torch.Tensor],
    ring_C: Sequence[torch.Tensor],
    ring_scratch: Sequence[Optional[torch.Tensor]],
    slot_bytes: int,
    asm_hints: Sequence[str],
) -> ArmRunner:
    diag = KernelDiag()
    rc = lib.w12_query_diag(ctypes.byref(cfg), ctypes.byref(diag))
    if rc != 0:
        raise RuntimeError(f"w12_query_diag failed ({rc}) for {arm_id}")

    ring_size = len(ring_A)
    c_slots = (ContractionSlotPtrs * ring_size)()
    for i in range(ring_size):
        sc_ptr = ring_scratch[i].data_ptr() if ring_scratch[i] is not None else 0
        c_slots[i] = ContractionSlotPtrs(
            ring_A[i].data_ptr(),
            ring_B[i].data_ptr(),
            ring_C[i].data_ptr(),
            sc_ptr,
        )

    cursor = ctypes.c_int(0)

    def launch_once() -> None:
        ring_C[0].zero_()
        rc0 = lib.w12_launch_once(ctypes.byref(cfg), ctypes.byref(c_slots[0]))
        if rc0 != 0:
            raise RuntimeError(f"w12_launch_once failed ({rc0}) for {arm_id}")

    def read_out0() -> torch.Tensor:
        return ring_C[0]

    def measure_blk(warmup: int, reps: int) -> Tuple[List[float], List[float]]:
        b_arr = (ctypes.c_double * reps)()
        f_arr = (ctypes.c_double * reps)()
        rc_m = lib.w12_measure_block(
            ctypes.byref(cfg),
            c_slots,
            ring_size,
            ctypes.byref(cursor),
            warmup,
            reps,
            BATCH_B,
            b_arr,
            f_arr,
        )
        if rc_m != 0:
            raise RuntimeError(f"w12_measure_block failed ({rc_m}) for {arm_id}")
        return [float(b_arr[i]) for i in range(reps)], [float(f_arr[i]) for i in range(reps)]

    return ArmRunner(
        arm_id=arm_id,
        diag=diag.to_dict(),
        asm_info=match_asm_entry(asm_meta, asm_hints),
        ring_size=ring_size,
        slot_bytes=slot_bytes,
        launch_once_fn=launch_once,
        read_slot0_output_fn=read_out0,
        measure_block_fn=measure_blk,
        keepalive=(ring_A, ring_B, ring_C, ring_scratch, c_slots, cfg),
    )


def build_w01_case(
    fc: Mapping[str, Any],
    lib: ctypes.CDLL,
    asm_meta: Mapping[str, Dict[str, Any]],
) -> Dict[str, Any]:
    cid = str(fc["case_id"])
    op = fc["operator_spec"]
    p = op["params"]
    m, n, k = int(p["M"]), int(p["N"]), int(p["K"])
    dt_str = str(op["numerical_contract"]["compute_dtype"])
    dt_code = 0 if dt_str == "fp16" else 1
    tdt = torch_dtype_of(dt_str)
    eb = 2

    gen = torch.Generator(device="cuda")
    gen.manual_seed(0x5101 + hash(cid) % 10000)
    a0 = (torch.rand((m, k), device="cuda", generator=gen, dtype=torch.float32) - 0.5).to(tdt)
    b0 = (torch.rand((n, k), device="cuda", generator=gen, dtype=torch.float32) - 0.5).to(tdt)
    ref_out = torch.matmul(a0.float(), b0.float().t()).to(tdt)
    tol = 0.06 if dt_str == "fp16" else 0.25

    mode = str(fc["witness_kind"]["execution_mode"])
    sp = fc["witness_kind"]["schedule_params"]

    max_sk = 12 if mode == "fixed_schedule_arm" else 4
    slot_bytes = (m * k + n * k + m * n) * eb + m * n * max_sk * 4
    ring_size = compute_ring_size(slot_bytes)

    ring_A = [a0.clone() for _ in range(ring_size)]
    ring_B = [b0.clone() for _ in range(ring_size)]
    ring_C = [torch.empty((m, n), device="cuda", dtype=tdt) for _ in range(ring_size)]
    ring_sc = [torch.empty((max_sk, m, n), device="cuda", dtype=torch.float32) for _ in range(ring_size)]

    arms: List[ArmRunner] = []
    dt_tag_sub = "TagFP16" if dt_code == 0 else "TagBF16"

    if mode == "fixed_schedule_arm":
        mp_str = str(sp["cta_index_mapping"])
        mp_code = 0 if mp_str == "split_fastest" else 1
        rl_val = int(sp["residency_limit"]) if sp["residency_limit"] is not None else 0
        q_val = int(sp["load_groups_q"])
        target_id = f"fixed_simt_sk12_tn32_{mp_str}_occ{rl_val or 16}_q{q_val}"
        cfg_fixed = ContractionConfig(0, dt_code, m, n, k, m, 32, 12, mp_code, rl_val, q_val)
        arms.append(
            make_contraction_arm(
                lib, asm_meta, target_id, cfg_fixed, ring_A, ring_B, ring_C, ring_sc, slot_bytes,
                ("w01_skinny_simt_kernel", dt_tag_sub, f"32, {q_val}"),
            )
        )
        # Also measure the model's auto-selected free schedule on M=2, N=7680, K=6144
        sel_id = "simt_sk1_w2_interleaved_rl4_q2"
        cfg_sel = ContractionConfig(0, dt_code, m, n, k, m, 64, 1, 2, 4, 2)
        arms.append(
            make_contraction_arm(
                lib, asm_meta, sel_id, cfg_sel, ring_A, ring_B, ring_C, ring_sc, slot_bytes,
                ("w01_skinny_simt_kernel", dt_tag_sub, "64, 2"),
            )
        )
        return {
            "ref_out": ref_out,
            "tolerance": tol,
            "arms": arms,
            "target_arm_id": target_id,
            "model_selected_arm_id": sel_id,
        }

    # Free-strategy W01 conditions (M in {1, 4, 8, 16, 32})
    sel_plan = str(fc["selected_plan_id"])
    if "_mma_" in sel_plan:
        # M=16 or M=32
        tm = 16 if m <= 16 else 32
        sel_id = f"mma_narrow_{tm}x64_sk1"
        arms.append(
            make_contraction_arm(
                lib, asm_meta, sel_id,
                ContractionConfig(2, dt_code, m, n, k, tm, 64, 1, 1, 0, 2),
                ring_A, ring_B, ring_C, ring_sc, slot_bytes,
                ("w02_mma_staged_2b_kernel", dt_tag_sub, f"{tm}, 64"),
            )
        )
        arms.append(
            make_contraction_arm(
                lib, asm_meta, f"mma_narrow_{tm}x64_sk4",
                ContractionConfig(2, dt_code, m, n, k, tm, 64, 4, 0, 0, 2),
                ring_A, ring_B, ring_C, ring_sc, slot_bytes,
                ("w02_mma_staged_2b_kernel", dt_tag_sub, f"{tm}, 64"),
            )
        )
        if m <= 16:
            arms.append(
                make_contraction_arm(
                    lib, asm_meta, "simt_sk1_w2_interleaved_rl4_q2",
                    ContractionConfig(0, dt_code, m, n, k, m, 64, 1, 2, 4, 2),
                    ring_A, ring_B, ring_C, ring_sc, slot_bytes,
                    ("w01_skinny_simt_kernel", dt_tag_sub, "64, 2"),
                )
            )
    else:
        # M in {1, 4, 8}: SIMT VFMA selected
        sk_sel = 4 if "_sk4_" in sel_plan else 1
        mp_sel = 0 if "_split_fastest_" in sel_plan else (2 if "_interleaved_" in sel_plan else 1)
        sel_id = f"simt_sk{sk_sel}_w2_rl4_q2"
        arms.append(
            make_contraction_arm(
                lib, asm_meta, sel_id,
                ContractionConfig(0, dt_code, m, n, k, m, 64, sk_sel, mp_sel, 4, 2),
                ring_A, ring_B, ring_C, ring_sc, slot_bytes,
                ("w01_skinny_simt_kernel", dt_tag_sub, "64, 2"),
            )
        )
        alt_sk = 1 if sk_sel == 4 else 4
        alt_mp = 2 if alt_sk == 1 else 0
        arms.append(
            make_contraction_arm(
                lib, asm_meta, f"simt_sk{alt_sk}_w2_rl4_q2",
                ContractionConfig(0, dt_code, m, n, k, m, 64, alt_sk, alt_mp, 4, 2),
                ring_A, ring_B, ring_C, ring_sc, slot_bytes,
                ("w01_skinny_simt_kernel", dt_tag_sub, "64, 2"),
            )
        )
        arms.append(
            make_contraction_arm(
                lib, asm_meta, "simt_sk1_w2_unclamped_q4",
                ContractionConfig(0, dt_code, m, n, k, m, 64, 1, 1, 0, 4),
                ring_A, ring_B, ring_C, ring_sc, slot_bytes,
                ("w01_skinny_simt_kernel", dt_tag_sub, "64, 4"),
            )
        )

    return {
        "ref_out": ref_out,
        "tolerance": tol,
        "arms": arms,
        "target_arm_id": sel_id,
        "model_selected_arm_id": sel_id,
    }


def build_w02_case(
    fc: Mapping[str, Any],
    lib: ctypes.CDLL,
    asm_meta: Mapping[str, Dict[str, Any]],
) -> Dict[str, Any]:
    cid = str(fc["case_id"])
    op = fc["operator_spec"]
    p = op["params"]
    nc = op["numerical_contract"]
    m, n, k = int(p["M"]), int(p["N"]), int(p["K"])
    dt_str = str(nc["compute_dtype"])
    allow_tf32 = bool(nc.get("allow_tf32", False))
    tdt = torch_dtype_of(dt_str)
    eb = 4 if dt_str == "fp32" else 2

    if dt_str == "fp16":
        dt_code = 0
        dt_sub = "TagFP16"
        tol = 0.08
    elif dt_str == "bf16":
        dt_code = 1
        dt_sub = "TagBF16"
        tol = 0.35 if k >= 16384 else 0.25
    elif dt_str == "fp32" and not allow_tf32:
        dt_code = 2
        dt_sub = "false"
        tol = 2e-3
    else:
        dt_code = 3
        dt_sub = "true"
        tol = 0.03

    gen = torch.Generator(device="cuda")
    gen.manual_seed(0x5202 + hash(cid) % 10000)
    a0 = (torch.rand((m, k), device="cuda", generator=gen, dtype=torch.float32) - 0.5).to(tdt)
    b0 = (torch.rand((n, k), device="cuda", generator=gen, dtype=torch.float32) - 0.5).to(tdt)

    ieee_ref = torch.matmul(a0.double(), b0.double().t()).float()
    if dt_code == 3:
        # Exact TF32 numerical contract reference (10-bit mantissa rounding + FP32 accumulate)
        a_tf32 = round_to_tf32(a0)
        b_tf32 = round_to_tf32(b0)
        ref_out = torch.matmul(a_tf32.double(), b_tf32.double().t()).float()
    elif dt_code == 2:
        ref_out = ieee_ref
    else:
        ref_out = ieee_ref.to(tdt)

    slot_bytes = (m * k + n * k + m * n) * eb + m * n * 4 * 4
    ring_size = compute_ring_size(slot_bytes)
    ring_A = [a0.clone() for _ in range(ring_size)]
    ring_B = [b0.clone() for _ in range(ring_size)]
    ring_C = [torch.empty((m, n), device="cuda", dtype=tdt) for _ in range(ring_size)]
    ring_sc = [torch.empty((4, m, n), device="cuda", dtype=torch.float32) for _ in range(ring_size)]

    mode = str(fc["witness_kind"]["execution_mode"])
    sp = fc["witness_kind"]["schedule_params"]
    sel_plan = str(fc["selected_plan_id"])
    arms: List[ArmRunner] = []

    if mode == "fixed_schedule_arm":
        is_staged = bool(sp["staged_shared_memory"])
        arms.append(
            make_contraction_arm(
                lib, asm_meta, "mma_staged_128x128_sk1",
                ContractionConfig(2, dt_code, m, n, k, 128, 128, 1, 1, 0, 2),
                ring_A, ring_B, ring_C, ring_sc, slot_bytes,
                ("w02_mma_staged_2b_kernel", dt_sub, "128, 128"),
            )
        )
        arms.append(
            make_contraction_arm(
                lib, asm_meta, "mma_direct_unstaged_128x128",
                ContractionConfig(1, dt_code, m, n, k, 128, 128, 1, 1, 0, 2),
                ring_A, ring_B, ring_C, ring_sc, slot_bytes,
                ("w02_mma_direct_unstaged_128x128_kernel", dt_sub),
            )
        )
        target_id = "mma_staged_128x128_sk1" if is_staged else "mma_direct_unstaged_128x128"
        sel_id = "mma_staged_128x128_sk1"
    elif dt_str == "fp32":
        tag_prefix = "tf32" if allow_tf32 else "f32_ieee"
        sel_sk = 4 if "_sk4_" in sel_plan else 1
        sel_id = f"mma_{tag_prefix}_64x64_sk{sel_sk}"
        for sk in (1, 4):
            mp = 0 if sk > 1 else 1
            arms.append(
                make_contraction_arm(
                    lib, asm_meta, f"mma_{tag_prefix}_64x64_sk{sk}",
                    ContractionConfig(2, dt_code, m, n, k, 64, 64, sk, mp, 0, 2),
                    ring_A, ring_B, ring_C, ring_sc, slot_bytes,
                    ("w02_mma_staged_f32_64x64_kernel", dt_sub),
                )
            )
        target_id = sel_id
    else:
        tm_sel = 64 if "_narrow_" in sel_plan or m <= 64 else 128
        tn_sel = 64 if tm_sel == 64 else 128
        sk_sel = 4 if "_sk4_" in sel_plan else 1
        sel_id = f"mma_staged_{tm_sel}x{tn_sel}_sk{sk_sel}"

        for sk in (1, 4):
            mp = 0 if sk > 1 else 1
            arms.append(
                make_contraction_arm(
                    lib, asm_meta, f"mma_staged_{tm_sel}x{tn_sel}_sk{sk}",
                    ContractionConfig(2, dt_code, m, n, k, tm_sel, tn_sel, sk, mp, 0, 2),
                    ring_A, ring_B, ring_C, ring_sc, slot_bytes,
                    ("w02_mma_staged_2b_kernel", dt_sub, f"{tm_sel}, {tn_sel}"),
                )
            )

        if mode == "pinned_alternative_arm":
            pin_sub = str(sp["pinned_plan_substring"])
            pin_sk = 4 if "sk4" in pin_sub else 1
            target_id = f"mma_staged_{tm_sel}x{tn_sel}_sk{pin_sk}"
        else:
            target_id = sel_id

    def vendor_bench() -> Tuple[float, float]:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        try:
            for w in range(3):
                torch.matmul(ring_A[w % ring_size], ring_B[w % ring_size].t(), out=ring_C[w % ring_size])
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            b_samps, f_samps = [], []
            cur_v = 0
            for _ in range(5):
                torch.cuda.synchronize()
                ev0.record()
                for _ in range(16):
                    s_i = cur_v % ring_size
                    cur_v += 1
                    torch.matmul(ring_A[s_i], ring_B[s_i].t(), out=ring_C[s_i])
                ev1.record()
                torch.cuda.synchronize()
                b_samps.append((ev0.elapsed_time(ev1) * 1000.0) / 16.0)
            for _ in range(5):
                torch.cuda.synchronize()
                s_i = cur_v % ring_size
                cur_v += 1
                ev0.record()
                torch.matmul(ring_A[s_i], ring_B[s_i].t(), out=ring_C[s_i])
                ev1.record()
                torch.cuda.synchronize()
                f_samps.append(ev0.elapsed_time(ev1) * 1000.0)
            return summarize_samples(b_samps)["median"], summarize_samples(f_samps)["median"]
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    out_ctx: Dict[str, Any] = {
        "ref_out": ref_out,
        "tolerance": tol,
        "arms": arms,
        "target_arm_id": target_id,
        "model_selected_arm_id": sel_id,
        "vendor_bench_fn": vendor_bench,
    }
    if dt_code == 3:
        out_ctx["extra_verify_fn"] = lambda act: {
            "max_abs_err_vs_ieee_fp64": float((act.float() - ieee_ref).abs().max().item())
        }
    return out_ctx


def make_w35_arm(
    lib: ctypes.CDLL,
    asm_meta: Mapping[str, Dict[str, Any]],
    arm_id: str,
    cfg: GenericOpConfig,
    c_slots: Any,
    ring_size: int,
    out_slot0: torch.Tensor,
    slot_bytes: int,
    asm_hints: Sequence[str],
) -> ArmRunner:
    diag = KernelDiag()
    rc = lib.w35_query_diag(ctypes.byref(cfg), ctypes.byref(diag))
    if rc != 0:
        raise RuntimeError(f"w35_query_diag failed ({rc}) for {arm_id}")

    cursor = ctypes.c_int(0)

    def launch_once() -> None:
        out_slot0.zero_()
        rc0 = lib.w35_launch_once(ctypes.byref(cfg), ctypes.byref(c_slots[0]))
        if rc0 != 0:
            raise RuntimeError(f"w35_launch_once failed ({rc0}) for {arm_id}")

    def read_out0() -> torch.Tensor:
        return out_slot0

    def measure_blk(warmup: int, reps: int) -> Tuple[List[float], List[float]]:
        b_arr = (ctypes.c_double * reps)()
        f_arr = (ctypes.c_double * reps)()
        rc_m = lib.w35_measure_block(
            ctypes.byref(cfg),
            c_slots,
            ring_size,
            ctypes.byref(cursor),
            warmup,
            reps,
            BATCH_B,
            b_arr,
            f_arr,
        )
        if rc_m != 0:
            raise RuntimeError(f"w35_measure_block failed ({rc_m}) for {arm_id}")
        return [float(b_arr[i]) for i in range(reps)], [float(f_arr[i]) for i in range(reps)]

    return ArmRunner(
        arm_id=arm_id,
        diag=diag.to_dict(),
        asm_info=match_asm_entry(asm_meta, asm_hints),
        ring_size=ring_size,
        slot_bytes=slot_bytes,
        launch_once_fn=launch_once,
        read_slot0_output_fn=read_out0,
        measure_block_fn=measure_blk,
        keepalive=(c_slots, cfg, out_slot0),
    )


def build_w03_case(
    fc: Mapping[str, Any],
    lib: ctypes.CDLL,
    asm_meta: Mapping[str, Dict[str, Any]],
) -> Dict[str, Any]:
    cid = str(fc["case_id"])
    op = fc["operator_spec"]
    p = op["params"]
    kind = str(p["attention_kind"])
    mode = str(fc["witness_kind"]["execution_mode"])
    sel_plan = str(fc["selected_plan_id"])

    gen = torch.Generator(device="cuda")
    gen.manual_seed(0x5303 + hash(cid) % 10000)

    if kind == "paged":
        b = int(p["batch_size"])
        hq = int(p["num_q_heads"])
        hkv = int(p["num_kv_heads"])
        d = int(p["head_dim"])
        page_sz = int(p["page_size"])
        seq_lens = [int(x) for x in p["seq_lens_kv"]]
        max_blk = int(p["max_num_blocks_per_seq"])
        num_phys = int(p["num_physical_blocks"])
        group_ratio = hq // hkv

        q0 = (torch.rand((b, hq, 1, d), device="cuda", generator=gen) - 0.5).to(torch.bfloat16)
        k_pool0 = (torch.rand((num_phys, page_sz, hkv, d), device="cuda", generator=gen) - 0.5).to(torch.bfloat16)
        v_pool0 = (torch.rand((num_phys, page_sz, hkv, d), device="cuda", generator=gen) - 0.5).to(torch.bfloat16)

        pages_per_req = [math.ceil(sl / float(page_sz)) for sl in seq_lens]
        tot_pages = sum(pages_per_req)
        perm_phys = torch.randperm(num_phys, device="cuda", generator=gen, dtype=torch.int32)
        bt0 = torch.zeros((b, max_blk), device="cuda", dtype=torch.int32)
        cur_p = 0
        for r_i, pg in enumerate(pages_per_req):
            bt0[r_i, :pg] = perm_phys[cur_p : cur_p + pg]
            cur_p += pg
        assert cur_p == tot_pages
        sl_t0 = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)

        # Exact PyTorch FP32 reference for Paged GQA Decode
        ref_out = torch.empty((b, hq, 1, d), device="cuda", dtype=torch.bfloat16)
        sm_scale = 1.0 / math.sqrt(d)
        for r_i, sl in enumerate(seq_lens):
            pg = pages_per_req[r_i]
            blks = bt0[r_i, :pg].long()
            # k_seq: [pg * page_sz, hkv, d][:sl] -> [hkv, sl, d]
            k_seq = k_pool0[blks].reshape(pg * page_sz, hkv, d)[:sl].permute(1, 0, 2).float()
            v_seq = v_pool0[blks].reshape(pg * page_sz, hkv, d)[:sl].permute(1, 0, 2).float()
            q_req = q0[r_i, :, 0, :].reshape(hkv, group_ratio, d).float()
            scores = torch.matmul(q_req, k_seq.transpose(-1, -2)) * sm_scale
            probs = torch.softmax(scores, dim=-1)
            out_r = torch.matmul(probs, v_seq).reshape(hq, 1, d).to(torch.bfloat16)
            ref_out[r_i] = out_r

        max_splits_cap = 64
        slot_bytes = (
            q0.numel() * 2 + k_pool0.numel() * 2 + v_pool0.numel() * 2 + bt0.numel() * 4 +
            ref_out.numel() * 2 + (b * hq * max_splits_cap * (8 + d * 4))
        )
        ring_size = compute_ring_size(slot_bytes)

        ring_Q = [q0.clone() for _ in range(ring_size)]
        ring_K = [k_pool0.clone() for _ in range(ring_size)]
        ring_V = [v_pool0.clone() for _ in range(ring_size)]
        ring_BT = [bt0.clone() for _ in range(ring_size)]
        ring_SL = [sl_t0.clone() for _ in range(ring_size)]
        ring_O = [torch.empty_like(ref_out) for _ in range(ring_size)]
        ring_ML = [torch.empty((b * hq, max_splits_cap, 2), device="cuda", dtype=torch.float32) for _ in range(ring_size)]
        ring_PO = [torch.empty((b * hq, max_splits_cap, d), device="cuda", dtype=torch.float32) for _ in range(ring_size)]

        c_slots = (GenericSlotPtrs * ring_size)()
        for i in range(ring_size):
            c_slots[i] = GenericSlotPtrs(
                ring_Q[i].data_ptr(), ring_K[i].data_ptr(), ring_V[i].data_ptr(),
                ring_BT[i].data_ptr(), ring_SL[i].data_ptr(), ring_O[i].data_ptr(),
                ring_ML[i].data_ptr(), ring_PO[i].data_ptr(),
            )

        arms: List[ArmRunner] = []

        def add_paged_arm(aid: str, s_mode: int, s_param: int) -> None:
            if s_mode == 0:
                tot_req_splits = sum(min(s_param, max(1, pg)) for pg in pages_per_req)
            else:
                tot_req_splits = sum(math.ceil(max(1, pg) / float(s_param)) for pg in pages_per_req)
            cfg = GenericOpConfig(30, b, hq, hkv, page_sz, max_blk, s_mode, s_param, tot_req_splits, 0.0)
            arms.append(
                make_w35_arm(
                    lib, asm_meta, aid, cfg, c_slots, ring_size, ring_O[0], slot_bytes,
                    ("w03_paged_gqa_decode_kernel", f"<{page_sz}>"),
                )
            )

        for skv in (1, 4, 8):
            if skv == 1 or max(pages_per_req) >= skv * 2:
                add_paged_arm(f"paged_static_skv{skv}", 0, skv)
        if max(pages_per_req) > 8:
            add_paged_arm("paged_dynamic_chunk8", 1, 8)

        if "_paged_dynamic_chunk8" in sel_plan:
            sel_id = "paged_dynamic_chunk8"
        elif "_paged_static_skv8" in sel_plan:
            sel_id = "paged_static_skv8"
        elif "_paged_static_skv4" in sel_plan:
            sel_id = "paged_static_skv4"
        else:
            sel_id = "paged_static_skv1"

        if mode == "pinned_alternative_arm":
            pin_sub = str(fc["witness_kind"]["target_plan_substring"])
            if "skv8" in pin_sub:
                target_id = "paged_static_skv8"
            elif "skv4" in pin_sub:
                target_id = "paged_static_skv4"
            else:
                target_id = "paged_static_skv1"
        else:
            target_id = sel_id

        return {
            "ref_out": ref_out,
            "tolerance": 0.05,
            "arms": arms,
            "target_arm_id": target_id,
            "model_selected_arm_id": sel_id,
            "_keepalive": (ring_Q, ring_K, ring_V, ring_BT, ring_SL, ring_O, ring_ML, ring_PO, c_slots),
        }

    # Standard GQA FlashAttention (Sq in {16, 256}, Skv = 4096)
    b = int(p["batch_size"])
    hq = int(p["num_q_heads"])
    hkv = int(p["num_kv_heads"])
    sq = int(p["seq_len_q"])
    skv = int(p["seq_len_kv"])
    d = int(p["head_dim"])
    is_causal = 1 if bool(p.get("is_causal", False)) else 0
    group_ratio = hq // hkv

    q0 = (torch.rand((b, hq, sq, d), device="cuda", generator=gen) - 0.5).to(torch.bfloat16)
    k0 = (torch.rand((b, hkv, skv, d), device="cuda", generator=gen) - 0.5).to(torch.bfloat16)
    v0 = (torch.rand((b, hkv, skv, d), device="cuda", generator=gen) - 0.5).to(torch.bfloat16)

    # Exact PyTorch FP32 GQA reference with bottom-right causal alignment (k <= (Skv - Sq) + q)
    sm_scale = 1.0 / math.sqrt(d)
    k_rep = k0.repeat_interleave(group_ratio, dim=1).float()
    v_rep = v0.repeat_interleave(group_ratio, dim=1).float()
    scores = torch.matmul(q0.float(), k_rep.transpose(-1, -2)) * sm_scale
    if is_causal:
        q_idx = torch.arange(sq, device="cuda").unsqueeze(1)
        k_idx = torch.arange(skv, device="cuda").unsqueeze(0)
        mask = k_idx > ((skv - sq) + q_idx)
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    ref_out = torch.matmul(probs, v_rep).to(torch.bfloat16)

    max_sk = 4
    slot_bytes = (
        (q0.numel() + k0.numel() + v0.numel() + ref_out.numel()) * 2 +
        (b * hq * sq * max_sk * (8 + d * 4))
    )
    ring_size = compute_ring_size(slot_bytes)

    ring_Q = [q0.clone() for _ in range(ring_size)]
    ring_K = [k0.clone() for _ in range(ring_size)]
    ring_V = [v0.clone() for _ in range(ring_size)]
    ring_O = [torch.empty_like(ref_out) for _ in range(ring_size)]
    ring_ML = [torch.empty((b * hq * sq, max_sk, 2), device="cuda", dtype=torch.float32) for _ in range(ring_size)]
    ring_PO = [torch.empty((b * hq * sq, max_sk, d), device="cuda", dtype=torch.float32) for _ in range(ring_size)]

    c_slots = (GenericSlotPtrs * ring_size)()
    for i in range(ring_size):
        c_slots[i] = GenericSlotPtrs(
            ring_Q[i].data_ptr(), ring_K[i].data_ptr(), ring_V[i].data_ptr(),
            0, 0, ring_O[i].data_ptr(), ring_ML[i].data_ptr(), ring_PO[i].data_ptr(),
        )

    arms = []
    for sk_cand in (1, 4):
        cfg = GenericOpConfig(31, b, hq, hkv, sq, skv, sk_cand, is_causal, 0, 0.0)
        arms.append(
            make_w35_arm(
                lib, asm_meta, f"gqa_flash_tq64_tkv64_skv{sk_cand}", cfg,
                c_slots, ring_size, ring_O[0], slot_bytes, ("w03_gqa_flash_kernel",),
            )
        )

    sel_sk = 4 if "_skv4" in sel_plan else 1
    sel_id = f"gqa_flash_tq64_tkv64_skv{sel_sk}"
    return {
        "ref_out": ref_out,
        "tolerance": 0.05,
        "arms": arms,
        "target_arm_id": sel_id,
        "model_selected_arm_id": sel_id,
        "_keepalive": (ring_Q, ring_K, ring_V, ring_O, ring_ML, ring_PO, c_slots),
    }


def build_w04_case(
    fc: Mapping[str, Any],
    lib: ctypes.CDLL,
    asm_meta: Mapping[str, Dict[str, Any]],
) -> Dict[str, Any]:
    cid = str(fc["case_id"])
    op = fc["operator_spec"]
    fam = str(op["family"])
    p = op["params"]
    mode = str(fc["witness_kind"]["execution_mode"])
    sel_plan = str(fc["selected_plan_id"])

    gen = torch.Generator(device="cuda")
    gen.manual_seed(0x5404 + hash(cid) % 10000)

    if mode == "fixed_schedule_arm":
        sp = fc["witness_kind"]["schedule_params"]
        ctas = int(sp["ctas"])
        hops = int(sp["hops"])
        v_rows = int(sp["vocab_rows"])
        cols = int(sp["cols"])  # 64
        is_chase = 1 if bool(sp["is_pointer_chase"]) else 0

        # Build single-cycle Hamiltonian Sattolo permutation across all v_rows
        cycle_seq = torch.randperm(v_rows, device="cuda", generator=gen, dtype=torch.int64)
        perm = torch.empty_like(cycle_seq)
        perm[cycle_seq] = torch.roll(cycle_seq, -1)

        # Build BF16 Table[v_rows, 64] with next_row encoded in lanes 0..2 mantissas (clean values in [1.0, 2.0))
        tbl_f32 = (torch.rand((v_rows, cols), device="cuda", generator=gen) - 0.5)
        tbl_i16 = tbl_f32.to(torch.bfloat16).view(torch.int16)
        nxt_i32 = perm.to(torch.int32)
        tbl_i16[:, 0] = (0x3F80 | (nxt_i32 & 0x7F)).to(torch.int16)
        tbl_i16[:, 1] = (0x3F80 | ((nxt_i32 >> 7) & 0x7F)).to(torch.int16)
        tbl_i16[:, 2] = (0x3F80 | ((nxt_i32 >> 14) & 0x7F)).to(torch.int16)
        tbl0 = tbl_i16.view(torch.bfloat16)

        # Build exact visited Idx[ctas, hops] along the Hamiltonian cycle for each CTA.
        # Use 2 Table allocations (`ring_size >= 2`) + 256 uniform cycle-offset Idx slots so
        # consecutive launches walk uniformly across the working set (`32 KiB` L1, `2 MiB` L2, `64 MiB` HBM)!
        num_table_bufs = 2
        ring_size = 256
        stride_cta = max(1, v_rows // max(1, ctas))
        hop_offs = torch.arange(hops, device="cuda", dtype=torch.int64).unsqueeze(0)
        gamma0 = (torch.rand((cols,), device="cuda", generator=gen) * 0.5 + 0.75).float()

        ring_T = [tbl0.clone() for _ in range(num_table_bufs)]
        ring_I: List[torch.Tensor] = []
        for s_i in range(ring_size):
            slot_shift = (s_i * max(1, v_rows // ring_size)) % v_rows
            starts = (torch.arange(ctas, device="cuda", dtype=torch.int64) * stride_cta + slot_shift).unsqueeze(1)
            ring_I.append(cycle_seq[(starts + hop_offs) % v_rows].to(torch.int32))
        idx0 = ring_I[0]

        # Exact FP32 reference on slot 0 (identical for BOTH independent gather and pointer chase!)
        acc_ref = tbl0[idx0.long()].float().sum(dim=1)
        inv_rms = torch.rsqrt(acc_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ref_out = (acc_ref * inv_rms * gamma0.unsqueeze(0)).to(torch.bfloat16)

        slot_bytes = tbl0.numel() * 2 + idx0.numel() * 4 + gamma0.numel() * 4 + ref_out.numel() * 2
        ring_G = [gamma0.clone() for _ in range(num_table_bufs)]
        ring_O = [torch.empty_like(ref_out) for _ in range(num_table_bufs)]

        c_slots = (GenericSlotPtrs * ring_size)()
        for i in range(ring_size):
            b_i = i % num_table_bufs
            c_slots[i] = GenericSlotPtrs(
                ring_T[b_i].data_ptr(), ring_I[i].data_ptr(), 0,
                ring_G[b_i].data_ptr(), 0, ring_O[b_i].data_ptr(), 0, 0,
            )

        target_id = "fixed_pointer_chase_rl1" if is_chase else "fixed_independent_gather_q4_rl1"
        cfg_t = GenericOpConfig(40, ctas, hops, v_rows, is_chase, 1, 0, 0, 0, 0.0)
        arm_t = make_w35_arm(
            lib, asm_meta, target_id, cfg_t, c_slots, ring_size, ring_O[0], slot_bytes,
            ("w04_fixed_gather_or_chase_kernel", "true" if is_chase else "false"),
        )

        # Informational warm-working-set diagnostic on single buffer (ring_size=1) for L1/L2 vs HBM chase analysis
        if is_chase:
            c_slot1 = (GenericSlotPtrs * 1)(c_slots[0])
            cur1 = ctypes.c_int(0)
            b1 = (ctypes.c_double * 5)()
            f1 = (ctypes.c_double * 5)()
            # Pre-touch the working set once into L2 (if <= 8 MiB) before timed chase
            _ = tbl0.float().sum().item()
            torch.cuda.synchronize()
            lib.w35_measure_block(ctypes.byref(cfg_t), c_slot1, 1, ctypes.byref(cur1), 3, 5, 16, b1, f1)
            arm_t.extra_metrics["T_body_warm_ws_diagnostic_us"] = summarize_samples([float(b1[j]) for j in range(5)])["median"]

        return {
            "ref_out": ref_out,
            "tolerance": 0.05,
            "arms": [arm_t],
            "target_arm_id": target_id,
            "model_selected_arm_id": target_id,
            "_keepalive": (ring_T, ring_I, ring_G, ring_O, c_slots),
        }

    if fam == "gather_norm":
        rows = int(p["rows"])
        cols = int(p["cols"])
        bag = int(p["bag_length"])
        v_rows = int(p["vocab_rows"])

        tbl0 = (torch.rand((v_rows, cols), device="cuda", generator=gen) - 0.5).to(torch.bfloat16)
        idx0 = torch.randint(0, v_rows, (rows, bag), device="cuda", generator=gen, dtype=torch.int32)
        wgt0 = (torch.rand((rows, bag), device="cuda", generator=gen) * 0.5 + 0.25).float()
        gamma0 = (torch.rand((cols,), device="cuda", generator=gen) * 0.5 + 0.75).float()

        gathered = tbl0[idx0.long()].float()  # [rows, bag, cols]
        bag_sum = (gathered * wgt0.unsqueeze(-1)).sum(dim=1)
        mean = bag_sum.mean(dim=-1, keepdim=True)
        var = bag_sum.var(dim=-1, unbiased=False, keepdim=True)
        ref_out = ((bag_sum - mean) * torch.rsqrt(var + 1e-5) * gamma0.unsqueeze(0)).to(torch.bfloat16)

        slot_bytes = tbl0.numel() * 2 + idx0.numel() * 4 + wgt0.numel() * 4 + gamma0.numel() * 4 + ref_out.numel() * 2
        ring_size = compute_ring_size(slot_bytes)

        ring_T = [tbl0.clone() for _ in range(ring_size)]
        ring_I = [idx0.clone() for _ in range(ring_size)]
        ring_W = [wgt0.clone() for _ in range(ring_size)]
        ring_G = [gamma0.clone() for _ in range(ring_size)]
        ring_O = [torch.empty_like(ref_out) for _ in range(ring_size)]

        c_slots = (GenericSlotPtrs * ring_size)()
        for i in range(ring_size):
            c_slots[i] = GenericSlotPtrs(
                ring_T[i].data_ptr(), ring_I[i].data_ptr(), ring_W[i].data_ptr(),
                ring_G[i].data_ptr(), 0, ring_O[i].data_ptr(), 0, 0,
            )

        arms = []
        for bt in (128, 256):
            w_cnt = bt // 64
            cfg = GenericOpConfig(41, rows, cols, bag, bt, 0, 0, 0, 0, 0.0)
            arms.append(
                make_w35_arm(
                    lib, asm_meta, f"gather_norm_register_retain_w{w_cnt}", cfg,
                    c_slots, ring_size, ring_O[0], slot_bytes,
                    ("w04_gather_layernorm_kernel", f"{bt}, {cols}"),
                )
            )

        sel_id = "gather_norm_register_retain_w2" if "_w2" in sel_plan else "gather_norm_register_retain_w4"
        return {
            "ref_out": ref_out,
            "tolerance": 0.05,
            "arms": arms,
            "target_arm_id": sel_id,
            "model_selected_arm_id": sel_id,
            "_keepalive": (ring_T, ring_I, ring_W, ring_G, ring_O, c_slots),
        }

    # Fused RMSNorm Broadcast (cols = 8192)
    rows = int(p["rows"])
    cols = int(p["cols"])
    eps = float(p.get("eps", 1e-6))

    x0 = (torch.rand((rows, cols), device="cuda", generator=gen) - 0.5).to(torch.bfloat16)
    g0 = (torch.rand((cols,), device="cuda", generator=gen) * 0.5 + 0.75).to(torch.bfloat16)
    xf = x0.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    ref_out = (xf * inv_rms * g0.float().unsqueeze(0)).to(torch.bfloat16)

    slot_bytes = (x0.numel() + g0.numel() + ref_out.numel()) * 2
    ring_size = compute_ring_size(slot_bytes)

    ring_X = [x0.clone() for _ in range(ring_size)]
    ring_G = [g0.clone() for _ in range(ring_size)]
    ring_Y = [torch.empty_like(ref_out) for _ in range(ring_size)]

    c_slots = (GenericSlotPtrs * ring_size)()
    for i in range(ring_size):
        c_slots[i] = GenericSlotPtrs(
            ring_X[i].data_ptr(), ring_G[i].data_ptr(), 0, 0, 0, ring_Y[i].data_ptr(), 0, 0,
        )

    arms = []
    for aid, bt, rl in (
        ("norm_fused_register_retain_w2_rl4", 128, 4),
        ("norm_fused_register_retain_w2_rlmax", 128, 0),
        ("norm_fused_register_retain_w4_rlmax", 256, 0),
    ):
        cfg = GenericOpConfig(42, rows, cols, 0, bt, rl, 0, 0, 0, eps)
        arms.append(
            make_w35_arm(
                lib, asm_meta, aid, cfg, c_slots, ring_size, ring_Y[0], slot_bytes,
                ("w04_rmsnorm_bcast_8192_kernel", f"<{bt}>"),
            )
        )

    sel_id = "norm_fused_register_retain_w2_rl4" if "_rl4" in sel_plan else "norm_fused_register_retain_w2_rlmax"
    return {
        "ref_out": ref_out,
        "tolerance": 0.05,
        "arms": arms,
        "target_arm_id": sel_id,
        "model_selected_arm_id": sel_id,
        "_keepalive": (ring_X, ring_G, ring_Y, c_slots),
    }


def build_w05_case(
    fc: Mapping[str, Any],
    lib: ctypes.CDLL,
    asm_meta: Mapping[str, Dict[str, Any]],
) -> Dict[str, Any]:
    cid = str(fc["case_id"])
    op = fc["operator_spec"]
    fam = str(op["family"])
    p = op["params"]
    sel_plan = str(fc["selected_plan_id"])

    gen = torch.Generator(device="cuda")
    gen.manual_seed(0x5505 + hash(cid) % 10000)

    if fam == "grouped_gemm":
        num_e = int(p["num_experts"])
        tpe = [int(x) for x in p["tokens_per_expert"]]
        k_dim = int(p["K"])
        n_dim = int(p["N"])
        tot_m = sum(tpe)

        offsets_list = [0]
        for m_e in tpe:
            offsets_list.append(offsets_list[-1] + m_e)

        tok0 = (torch.rand((tot_m, k_dim), device="cuda", generator=gen) - 0.5).to(torch.bfloat16)
        wgt0 = (torch.rand((num_e, n_dim, k_dim), device="cuda", generator=gen) - 0.5).to(torch.bfloat16)
        off0 = torch.tensor(offsets_list, device="cuda", dtype=torch.int32)

        ref_out = torch.empty((tot_m, n_dim), device="cuda", dtype=torch.bfloat16)
        for e_i in range(num_e):
            s0, s1 = offsets_list[e_i], offsets_list[e_i + 1]
            if s1 > s0:
                ref_out[s0:s1] = torch.matmul(tok0[s0:s1].float(), wgt0[e_i].float().t()).to(torch.bfloat16)

        # Ring size based on allocated expert pool + tokens + output (or >= 96 MiB)
        active_e = sum(1 for x in tpe if x > 0)
        touched_bytes = (tot_m * k_dim + active_e * n_dim * k_dim + tot_m * n_dim) * 2 + off0.numel() * 4
        alloc_slot_bytes = (tot_m * k_dim + num_e * n_dim * k_dim + tot_m * n_dim) * 2 + off0.numel() * 4
        # Ensure touched working set across the ring exceeds >= 96 MiB so active expert weights start cold in L2!
        ring_size = compute_ring_size(touched_bytes)
        # Cap total ring allocation at 1.5 GiB per case while keeping >= 2 slots & >= 96 MiB touched
        if ring_size * alloc_slot_bytes > 1536 * 1024 * 1024:
            ring_size = max(2, (1536 * 1024 * 1024) // max(1, alloc_slot_bytes))

        ring_Tok = [tok0.clone() for _ in range(ring_size)]
        ring_W = [wgt0.clone() for _ in range(ring_size)]
        ring_Off = [off0.clone() for _ in range(ring_size)]
        ring_Out = [torch.empty_like(ref_out) for _ in range(ring_size)]

        c_slots = (GenericSlotPtrs * ring_size)()
        for i in range(ring_size):
            c_slots[i] = GenericSlotPtrs(
                ring_Tok[i].data_ptr(), ring_W[i].data_ptr(), ring_Off[i].data_ptr(),
                0, 0, ring_Out[i].data_ptr(), 0, 0,
            )

        arms: List[ArmRunner] = []

        def add_gmma_arm(tm: int, tn: int) -> str:
            aid = f"grouped_mma_tm{tm}_tn{tn}"
            act_mt = sum(math.ceil(m_e / float(tm)) for m_e in tpe if m_e > 0)
            cfg = GenericOpConfig(50, num_e, n_dim, k_dim, tm, tn, act_mt, 0, 0, 0.0)
            arms.append(
                make_w35_arm(
                    lib, asm_meta, aid, cfg, c_slots, ring_size, ring_Out[0], touched_bytes,
                    ("w05_grouped_mma_kernel", f"{tm}, {tn}"),
                )
            )
            return aid

        def add_gsimt_arm(max_mt: int) -> str:
            aid = f"grouped_simt_vfma_tm{max_mt}"
            act_mt = sum(math.ceil(m_e / float(max_mt)) for m_e in tpe if m_e > 0)
            cfg = GenericOpConfig(51, num_e, n_dim, k_dim, max_mt, 64, act_mt, 0, 0, 0.0)
            arms.append(
                make_w35_arm(
                    lib, asm_meta, aid, cfg, c_slots, ring_size, ring_Out[0], touched_bytes,
                    ("w05_grouped_simt_kernel", f"<{max_mt}>"),
                )
            )
            return aid

        if tot_m <= 32:
            # Small-batch decode E=16, T=32
            a_mma = add_gmma_arm(32, 64)
            a_s8 = add_gsimt_arm(8)
            a_s2 = add_gsimt_arm(2)
            if "_simt_vfma_tm2" in sel_plan:
                sel_id = a_s2
            elif "_simt_vfma_tm8" in sel_plan:
                sel_id = a_s8
            else:
                sel_id = a_mma
        else:
            a_64 = add_gmma_arm(64, 128)
            a_128 = add_gmma_arm(128, 128)
            sel_id = a_64 if "_tm64_" in sel_plan else a_128

        return {
            "ref_out": ref_out,
            "tolerance": 0.25,
            "arms": arms,
            "target_arm_id": sel_id,
            "model_selected_arm_id": sel_id,
            "_keepalive": (ring_Tok, ring_W, ring_Off, ring_Out, c_slots),
        }

    # MoE Top-K SwiGLU Combine
    toks = int(p["tokens"])
    top_k = int(p["top_k"])
    cols = int(p["cols"])
    total_slots = toks * top_k

    u0 = (torch.rand((toks, top_k, cols), device="cuda", generator=gen) - 0.5).to(torch.bfloat16)
    v0 = (torch.rand((toks, top_k, cols), device="cuda", generator=gen) - 0.5).to(torch.bfloat16)
    r_idx0 = torch.randperm(total_slots, device="cuda", generator=gen, dtype=torch.int32).reshape(toks, top_k)
    raw_w = torch.rand((toks, top_k), device="cuda", generator=gen, dtype=torch.float32) + 0.1
    r_wgt0 = raw_w / raw_w.sum(dim=-1, keepdim=True)

    u_flat = u0.reshape(total_slots, cols).float()
    v_flat = v0.reshape(total_slots, cols).float()
    ug = u_flat[r_idx0.long()]  # [toks, top_k, cols]
    vg = v_flat[r_idx0.long()]
    swiglu = F.silu(ug) * vg
    ref_out = (swiglu * r_wgt0.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)

    slot_bytes = (u0.numel() + v0.numel() + ref_out.numel()) * 2 + r_idx0.numel() * 4 + r_wgt0.numel() * 4
    ring_size = compute_ring_size(slot_bytes)

    ring_U = [u0.clone() for _ in range(ring_size)]
    ring_V = [v0.clone() for _ in range(ring_size)]
    ring_I = [r_idx0.clone() for _ in range(ring_size)]
    ring_W = [r_wgt0.clone() for _ in range(ring_size)]
    ring_Y = [torch.empty_like(ref_out) for _ in range(ring_size)]

    c_slots = (GenericSlotPtrs * ring_size)()
    for i in range(ring_size):
        c_slots[i] = GenericSlotPtrs(
            ring_U[i].data_ptr(), ring_V[i].data_ptr(), ring_I[i].data_ptr(),
            ring_W[i].data_ptr(), 0, ring_Y[i].data_ptr(), 0, 0,
        )

    arms = [
        make_w35_arm(
            lib, asm_meta, "moe_combine_serial_w4",
            GenericOpConfig(52, toks, top_k, cols, 0, 0, 0, 0, 0, 0.0),
            c_slots, ring_size, ring_Y[0], slot_bytes, ("w05_moe_combine_serial_kernel",),
        ),
        make_w35_arm(
            lib, asm_meta, f"moe_combine_2d_shfl_e{top_k}_w4",
            GenericOpConfig(52, toks, top_k, cols, 1, 0, 0, 0, 0, 0.0),
            c_slots, ring_size, ring_Y[0], slot_bytes, ("w05_moe_combine_2d_shfl_kernel", f"<{top_k}>"),
        ),
    ]
    sel_id = "moe_combine_serial_w4"
    return {
        "ref_out": ref_out,
        "tolerance": 0.05,
        "arms": arms,
        "target_arm_id": sel_id,
        "model_selected_arm_id": sel_id,
        "_keepalive": (ring_U, ring_V, ring_I, ring_W, ring_Y, c_slots),
    }


# ============================================================================
# Main Orchestrator
# ============================================================================


def main() -> None:
    t_wall_start = time.time()

    # 1. Pre-run SHA-256 verification of frozen predictions JSON
    pre_sha = verify_frozen_predictions_sha256(FROZEN_JSON_PATH)
    print(f"[SEALED CHECK] Pre-run frozen JSON SHA-256 verified: {pre_sha}")

    # 2. Strict GPU 0 hardware isolation verification
    if not torch.cuda.is_available():
        raise RuntimeError("GPU 0 is not available under MACA_VISIBLE_DEVICES=0!")
    vis_cnt = torch.cuda.device_count()
    if vis_cnt != 1:
        raise RuntimeError(f"HARDWARE ISOLATION VIOLATION: expected 1 visible GPU (GPU 0), saw {vis_cnt}!")
    torch.cuda.set_device(0)
    dev_name = torch.cuda.get_device_name(0)
    dev_props = torch.cuda.get_device_properties(0)
    print(
        f"[GPU 0 ISOLATED] device={dev_name!r}, visible_count={vis_cnt}, "
        f"CUs={dev_props.multi_processor_count}, total_mem={dev_props.total_memory / (1024**3):.2f} GiB"
    )

    # 3. Compile MACA C++ kernels & extract xcore1000 `.s` assembly diagnostics
    lib, asm_meta, mxcc_ver = compile_and_load_kernels()
    total_spills = sum(int(v.get("spill_ops", 0)) for v in asm_meta.values())
    print(f"[COMPILER] {mxcc_ver} | parsed {len(asm_meta)} device kernels | total_spill_ops={total_spills}")

    # 4. Load frozen catalog entries for W01-W05
    frozen_payload = json.loads(FROZEN_JSON_PATH.read_text(encoding="utf-8"))
    target_wids = ("W01", "W02", "W03", "W04", "W05")
    cases_by_wid: Dict[str, List[Mapping[str, Any]]] = {
        w: [c for c in frozen_payload["cases"] if c["witness_id"] == w]
        for w in target_wids
    }

    # 5. Pre-session thermal/clock stabilization & sentinel baseline
    sentinel_start = measure_sentinel_bandwidth_gbps()
    print(
        f"[SENTINEL START] 64 MiB copy: {sentinel_start['median_us']:.2f} us "
        f"({sentinel_start['achieved_gbps']:.1f} GB/s)"
    )

    all_live_records: List[Dict[str, Any]] = []
    builders = {
        "W01": lambda fc: build_w01_case(fc, lib, asm_meta),
        "W02": lambda fc: build_w02_case(fc, lib, asm_meta),
        "W03": lambda fc: build_w03_case(fc, lib, asm_meta),
        "W04": lambda fc: build_w04_case(fc, lib, asm_meta),
        "W05": lambda fc: build_w05_case(fc, lib, asm_meta),
    }

    for idx_w, wid in enumerate(target_wids):
        recs = measure_witness_group(
            witness_id=wid,
            cases=cases_by_wid[wid],
            build_case_fn=builders[wid],
            rng_seed=20261219 + idx_w * 101,
        )
        all_live_records.extend(recs)

    sentinel_end = measure_sentinel_bandwidth_gbps()
    drift_pct = 100.0 * abs(sentinel_end["median_us"] - sentinel_start["median_us"]) / sentinel_start["median_us"]
    print(
        f"\n[SENTINEL END]   64 MiB copy: {sentinel_end['median_us']:.2f} us "
        f"({sentinel_end['achieved_gbps']:.1f} GB/s, drift={drift_pct:.2f}%)"
    )

    live_by_id = {r["case_id"]: r for r in all_live_records}
    scorecard_core = score_w01_w05(frozen_payload, live_by_id)

    # 6. Post-scoring SHA-256 verification BEFORE and AFTER writing outputs
    post_sha_pre_write = verify_frozen_predictions_sha256(FROZEN_JSON_PATH)

    elapsed_wall_s = time.time() - t_wall_start
    env_block = {
        "physical_gpu_index": 0,
        "MACA_VISIBLE_DEVICES": os.environ.get("MACA_VISIBLE_DEVICES"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_device_count": vis_cnt,
        "device_name": dev_name,
        "compute_unit_count": int(dev_props.multi_processor_count),
        "total_memory_bytes": int(dev_props.total_memory),
        "torch_version": torch.__version__,
        "mxcc_version": mxcc_ver,
        "measurement_protocol": {
            "cache_protocol": "rotate_all",
            "min_ring_total_bytes": MIN_RING_TOTAL_BYTES,
            "batch_size_B": BATCH_B,
            "randomized_blocks": NUM_RANDOMIZED_BLOCKS,
            "timed_reps_per_block": TIMED_REPS_PER_BLOCK,
            "total_samples_per_arm": NUM_RANDOMIZED_BLOCKS * TIMED_REPS_PER_BLOCK,
            "warmup_block0": WARMUP_BLOCK0,
            "warmup_later_blocks": WARMUP_LATER_BLOCKS,
        },
        "sentinel_start": sentinel_start,
        "sentinel_end": sentinel_end,
        "sentinel_relative_drift_pct": drift_pct,
        "wall_elapsed_seconds": elapsed_wall_s,
    }

    live_payload = {
        "schema_version": "1.0",
        "artifact_kind": "phase3_wave3c1_w01_w05_live_measurements",
        "gate_reference": "Astra Gate #2.5 §§6.3 & 8",
        "frozen_predictions_path": FROZEN_JSON_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "frozen_predictions_sha256_expected": EXPECTED_FROZEN_SHA256,
        "frozen_predictions_sha256_pre_run": pre_sha,
        "frozen_predictions_sha256_post_run": post_sha_pre_write,
        "environment": env_block,
        "compiler_kernel_table": asm_meta,
        "total_conditions": len(all_live_records),
        "verified_conditions": sum(1 for r in all_live_records if r["verified"]),
        "cases": all_live_records,
    }
    LIVE_OUTPUT_PATH.write_text(json.dumps(live_payload, indent=2) + "\n", encoding="utf-8")

    post_sha_final = verify_frozen_predictions_sha256(FROZEN_JSON_PATH)
    scorecard_payload = {
        "schema_version": "1.0",
        "artifact_kind": "phase3_wave3c1_w01_w05_prospective_scorecard",
        "gate_reference": "Astra Gate #2.5 §§6.3 & 8",
        "sealed_integrity": {
            "frozen_predictions_path": FROZEN_JSON_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "expected_sha256": EXPECTED_FROZEN_SHA256,
            "pre_run_sha256": pre_sha,
            "post_score_sha256": post_sha_final,
            "sha256_unchanged": (pre_sha == EXPECTED_FROZEN_SHA256 == post_sha_final),
            "zero_exclusions_enforced": True,
            "denominator_conditions": 60,
        },
        "environment": env_block,
        **scorecard_core,
    }
    SCORECARD_OUTPUT_PATH.write_text(json.dumps(scorecard_payload, indent=2) + "\n", encoding="utf-8")

    # Final post-write sealed check!
    final_check = verify_frozen_predictions_sha256(FROZEN_JSON_PATH)
    assert final_check == EXPECTED_FROZEN_SHA256

    pooled = scorecard_core["pooled_w01_w05"]
    b_free = pooled["blind_T_body"]["free_selection_best_vs_attainable"]
    b_match = pooled["blind_T_body"]["all_conditions_matched_target"]
    fs_ctrl = pooled["fixed_schedule_diagnostic_T_body"]["all_controlled_arms"]
    ip_acc = pooled["intervention_direction_accuracy"]

    print("\n======================================================================")
    print(f"WAVE 3C-1 (W01-W05) COMPLETE in {elapsed_wall_s:.1f}s | Sealed SHA-256 OK!")
    print(f"Verified Conditions                : {pooled['verified_conditions']} / {pooled['total_conditions']}")
    print(
        f"Pooled Matched-Target (60/60) APE  : median={b_match['median_ape_pct']:.2f}%, "
        f"p90={b_match['p90_ape_pct']:.2f}%"
    )
    print(
        f"Pooled Blind Free (40/40) APE      : median={b_free['median_ape_pct']:.2f}%, "
        f"p90={b_free['p90_ape_pct']:.2f}%"
    )
    print(
        f"Fixed/Pinned Diagnostic (20/20) APE: median={fs_ctrl['median_ape_pct']:.2f}%, "
        f"p90={fs_ctrl['p90_ape_pct']:.2f}%"
    )
    print(
        f"Multi-Arm Selection Regret         : median={pooled['selection_regret']['median_regret_pct']:.2f}%, "
        f"p90={pooled['selection_regret']['p90_regret_pct']:.2f}%"
    )
    print(
        f"Intervention Direction (>10% live) : "
        f"{ip_acc['gt_10pct_direction_matched']} / {ip_acc['pairs_with_live_effect_gt_10pct']} "
        f"(all pairs: {ip_acc['all_pairs_direction_matched']} / {ip_acc['total_pairs']})"
    )
    print("======================================================================")


if __name__ == "__main__":
    main()
