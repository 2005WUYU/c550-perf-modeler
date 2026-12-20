#!/usr/bin/env python3
"""Phase 3 Wave 3C-2 — Live Single-GPU Prospective Witness Runner & Scorer for W06-W10 on GPU 2.

Executes all 60 sealed prospective conditions across W06-W10 exclusively on GPU 2
(`MACA_VISIBLE_DEVICES=2`, `CUDA_VISIBLE_DEVICES=2`) per Astra Gate #2.5 §§6.3 & 8:
  - Pre-run and post-run cryptographic SHA-256 verification of `w01_w10_frozen_predictions.json`
    (`5e796500e49567a4112e974969a993a176f5b0e37372789110d9144e426440e5`),
  - Independent FP32/FP64 reference numerical correctness verification on all 56 supported cases,
  - Live hardware/compiler native-FP8 MMA capability gate verification on all 4 strict W09 cases,
  - Rotating cold buffer pools (>= 64 MiB ring footprint = 8x C550 8 MiB L2) + explicit L2 flush,
  - Both `T_body_us` (stream-amortized batch loop) and `T_full_us` (isolated single-launch event),
    median across 3 randomized blocks x 5 repetitions (`warmup=5`),
  - Writes `w06_w10_live_measurements.json` and `w06_w10_scorecard.json`.
"""

from __future__ import annotations

import os
import sys

# Enforce strict GPU 2 isolation BEFORE importing torch/triton!
if os.environ.get("MACA_VISIBLE_DEVICES") != "2" or os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
    raise RuntimeError(
        "STRICT HARDWARE ISOLATION VIOLATION: Both MACA_VISIBLE_DEVICES=2 and CUDA_VISIBLE_DEVICES=2 "
        f"must be set in the environment! Got MACA={os.environ.get('MACA_VISIBLE_DEVICES')!r}, "
        f"CUDA={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
    )

import ctypes
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SINGLE_GPU_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SINGLE_GPU_DIR.parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for _p in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import (  # noqa: E402
    DEFAULT_MXCC_PATH,
    XCORE1000_CC1_FLAGS,
    compile_xcore1000_assembly,
    get_mxcc_version,
    parse_xcore1000_asm_file,
)

EXPECTED_FROZEN_SHA256 = "5e796500e49567a4112e974969a993a176f5b0e37372789110d9144e426440e5"
FROZEN_PREDICTIONS_PATH = SINGLE_GPU_DIR / "w01_w10_frozen_predictions.json"
CU_SOURCE_PATH = SINGLE_GPU_DIR / "w06_w10_kernels.cu"
TRITON_SOURCE_PATH = SINGLE_GPU_DIR / "w06_w10_triton.py"
BUILD_DIR = PROJECT_ROOT / "build" / "phase3_w06_w10"
LIVE_MEASUREMENTS_OUT = SINGLE_GPU_DIR / "w06_w10_live_measurements.json"
SCORECARD_OUT = SINGLE_GPU_DIR / "w06_w10_scorecard.json"

TARGET_WITNESS_IDS: Tuple[str, ...] = ("W06", "W07", "W08", "W09", "W10")
MIN_RING_BYTES = 64 * 1024 * 1024  # 64 MiB = 8x MetaX C550 8 MiB L2 cache


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_frozen_predictions_intact(stage_label: str) -> str:
    if not FROZEN_PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(f"Missing frozen predictions file: {FROZEN_PREDICTIONS_PATH}")
    digest = sha256_file(FROZEN_PREDICTIONS_PATH)
    if digest != EXPECTED_FROZEN_SHA256:
        raise RuntimeError(
            f"[{stage_label}] Frozen predictions SHA-256 mismatch! "
            f"Expected {EXPECTED_FROZEN_SHA256}, got {digest}"
        )
    return digest


def percentile_linear(vals: Sequence[float], pct: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(float(v) for v in vals)
    if len(s) == 1:
        return s[0]
    pos = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def median_val(vals: Sequence[float]) -> float:
    res = percentile_linear(vals, 50.0)
    assert res is not None
    return res


def iqr_val(vals: Sequence[float]) -> float:
    if len(vals) < 2:
        return 0.0
    p75 = percentile_linear(vals, 75.0)
    p25 = percentile_linear(vals, 25.0)
    assert p75 is not None and p25 is not None
    return p75 - p25


def query_gpu2_telemetry() -> Dict[str, Any]:
    info: Dict[str, Any] = {"physical_gpu": 2, "clock_mhz": None, "temp_c": None, "driver_version": "", "sdk_version": ""}
    try:
        res = subprocess.run(
            ["mx-smi", "-i", "2", "--show-clock", "--show-temperature"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        txt = res.stdout or ""
        m_clk = re.search(r"XCORE\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*MHz", txt)
        if m_clk:
            info["clock_mhz"] = float(m_clk.group(1))
        m_tmp = re.search(r"hotspot\([^)]*\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*C", txt)
        if m_tmp:
            info["temp_c"] = float(m_tmp.group(1))

        res_v = subprocess.run(["mx-smi", "-i", "2"], capture_output=True, text=True, timeout=5, check=False)
        vtxt = res_v.stdout or ""
        m_drv = re.search(r"Kernel Mode Driver Version:\s*([^\s|]+)", vtxt)
        if m_drv:
            info["driver_version"] = m_drv.group(1).strip()
        m_sdk = re.search(r"MACA Version:\s*([^\s|]+)", vtxt)
        if m_sdk:
            info["sdk_version"] = m_sdk.group(1).strip()
    except Exception:
        pass
    return info


# ============================================================================
# Compilation, Assembly Metadata & Native-FP8 Capability Verification
# ============================================================================
class NativeKernelLib:
    """Compiled MACA C++ shared library wrapper + compiler/occupancy metadata."""

    def __init__(self, so_path: Path, asm_metadata: Dict[str, Any]) -> None:
        self.so_path = so_path
        self.asm_metadata = asm_metadata
        self.lib = ctypes.CDLL(str(so_path))

        vp = ctypes.c_void_p
        ci = ctypes.c_int
        cu = ctypes.c_size_t

        self.lib.launch_w06_prefill.argtypes = [ci, ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, cu]
        self.lib.launch_w06_prefill.restype = ci

        self.lib.launch_w07_decode.argtypes = [ci, ci, ci, vp, vp, vp, vp, vp, vp, vp, ci, ci, cu]
        self.lib.launch_w07_decode.restype = ci

        self.lib.launch_w07_mtp.argtypes = [ci, ci, ci, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, cu]
        self.lib.launch_w07_mtp.restype = ci

        self.lib.launch_w08_absorbed_attn.argtypes = [ci, ci, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, cu]
        self.lib.launch_w08_absorbed_attn.restype = ci

        self.lib.launch_w08_materialized_flash.argtypes = [ci, ci, vp, vp, vp, vp, vp, vp, ci, ci, ci, cu]
        self.lib.launch_w08_materialized_flash.restype = ci

        self.lib.launch_w09_fp8_fused.argtypes = [ci, ci, ci, ci, vp, vp, vp, vp, vp, vp, ci, ci, ci, cu]
        self.lib.launch_w09_fp8_fused.restype = ci

        self.lib.launch_w09_fp8_dequant_ws.argtypes = [ci, ci, vp, vp, vp, vp, vp, vp, ci, ci, ci, cu]
        self.lib.launch_w09_fp8_dequant_ws.restype = ci

        self.lib.launch_w10_dense_skinny.argtypes = [ci, vp, vp, vp, vp, ci, ci, ci, cu]
        self.lib.launch_w10_dense_skinny.restype = ci

        self.lib.launch_w10_w4a16_simt.argtypes = [ci, ci, ci, ci, vp, vp, vp, vp, vp, vp, ci, ci, ci, cu]
        self.lib.launch_w10_w4a16_simt.restype = ci

        self.lib.launch_w10_w4a16_mma.argtypes = [ci, ci, ci, ci, ci, vp, vp, vp, vp, vp, vp, ci, ci, ci, cu]
        self.lib.launch_w10_w4a16_mma.restype = ci

        self.lib.query_w06_w10_occupancy_api.argtypes = [ctypes.POINTER(ci)]
        self.lib.query_w06_w10_occupancy_api.restype = ci

    def query_occupancy_api(self) -> Dict[str, Dict[str, int]]:
        names = [
            "w06_gdn_wy_chunk_c64",
            "w06_gdn_recurrence_fp32_c64_onchip",
            "w06_gdn_recurrence_fp32_c64_hbm",
            "w06_gdn_parallel_out_c64",
            "w07_decode_step_fp32_tdv32_fused",
            "w07_decode_step_fp32_tdv64_fused",
            "w07_mtp_verify_fp32_tdv32_snapshot",
            "w07_mtp_snapshot_commit_fp32_tdv32",
            "w07_mtp_recompute_commit_fp32_tdv32",
            "w08_mla_absorbed_attn_skv8",
            "w08_mla_materialized_flash_skv1",
            "w09_fp8_fused_mma_e4m3_64x64_sk1",
            "w09_fp8_fused_mma_e4m3_64x128_sk1",
            "w09_fp8_dequant_ws_e4m3_grp128",
            "w10_w4a16_simt_m1_g128_sk4",
            "w10_w4a16_staged_mma_fp16_64x128_sk1",
        ]
        arr = (ctypes.c_int * (len(names) * 4))()
        self.lib.query_w06_w10_occupancy_api(arr)
        out: Dict[str, Dict[str, int]] = {}
        for idx, name in enumerate(names):
            out[name] = {
                "num_regs_attr": int(arr[idx * 4 + 0]),
                "shared_bytes_attr": int(arr[idx * 4 + 1]),
                "local_bytes_attr": int(arr[idx * 4 + 2]),
                "occupancy_api_max_active_blocks_per_cu": int(arr[idx * 4 + 3]),
            }
        return out


def build_and_introspect_native_kernels(build_dir: Path) -> NativeKernelLib:
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "libw06_w10_kernels.so"
    asm_path = build_dir / "w06_w10_kernels.s"

    cu_mtime = CU_SOURCE_PATH.stat().st_mtime
    if not (so_path.is_file() and so_path.stat().st_mtime >= cu_mtime):
        cmd = [
            str(DEFAULT_MXCC_PATH),
            "-gcc-version=11",
            "-x",
            "maca",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            str(CU_SOURCE_PATH),
            "-L/opt/maca/lib",
            "-Wl,-rpath,/opt/maca/lib",
            "-lmcruntime",
            "-o",
            str(so_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)

    if not (asm_path.is_file() and asm_path.stat().st_mtime >= cu_mtime):
        compile_xcore1000_assembly(CU_SOURCE_PATH, asm_path)
    parsed = parse_xcore1000_asm_file(asm_path, kernels_only=True)

    compact_kernels: Dict[str, Any] = {}
    total_spills = 0
    for sym, meta in sorted(parsed.items()):
        sp = int(meta["instruction_counts"]["spill_ops"])
        total_spills += sp
        compact_kernels[sym] = {
            "num_mt_regs": meta.get("num_mt_regs"),
            "allocated_mt_regs_per_thread": meta.get("allocated_mt_regs_per_thread"),
            "num_st_regs": meta.get("num_st_regs"),
            "allocated_st_regs_per_warp": meta.get("allocated_st_regs_per_warp"),
            "max_warps_per_peu": meta.get("max_warps_per_peu"),
            "bsm_allocated_bytes": meta.get("bsm_allocated_bytes"),
            "spill_ops": sp,
            "mma_insts": int(meta["instruction_counts"]["mma"]),
            "fma_insts": int(meta["instruction_counts"]["fma"]),
            "total_instructions": int(meta["instruction_counts"]["total_instructions"]),
        }

    if total_spills != 0:
        raise RuntimeError(f"Detected {total_spills} register spill instructions in w06_w10_kernels.cu!")

    asm_summary = {
        "compiler_version": get_mxcc_version(),
        "cu_source_path": CU_SOURCE_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "cu_source_sha256": sha256_file(CU_SOURCE_PATH),
        "so_path": so_path.relative_to(PROJECT_ROOT).as_posix(),
        "so_sha256": sha256_file(so_path),
        "asm_path": asm_path.relative_to(PROJECT_ROOT).as_posix(),
        "compiled_kernel_count": len(compact_kernels),
        "total_spill_ops": total_spills,
        "kernels": compact_kernels,
    }
    return NativeKernelLib(so_path, asm_summary)


def verify_native_fp8_mma_unsupported_live(build_dir: Path) -> Dict[str, Any]:
    """Live compiler + ISA + runtime capability gate check for native FP8 MMA on MetaX C550 (xcore1000)."""
    probe_cu = build_dir / "w09_fp8_mma_gate_check.cu"
    probe_s = build_dir / "w09_fp8_mma_gate_check.s"
    probe_cu.write_text(
        "#include <mc_runtime.h>\n"
        "using Int2 = int __attribute__((ext_vector_type(2)));\n"
        "using Float4 = float __attribute__((ext_vector_type(4)));\n"
        "__global__ void probe_native_fp8_mma(Float4* out, Int2 a, Int2 b, Float4 c) {\n"
        "    out[0] = __builtin_mxc_mma_16x16x32f8(a, b, c);\n"
        "}\n",
        encoding="utf-8",
    )
    cmd = [
        str(DEFAULT_MXCC_PATH),
        *XCORE1000_CC1_FLAGS,
        "-main-file-name",
        probe_cu.name,
        "-o",
        str(probe_s),
        "-x",
        "maca",
        str(probe_cu),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    rejected = res.returncode != 0
    emitted_native_fp8_mma = 0
    emitted_emulated_f16_mma = 0
    if not rejected and probe_s.is_file():
        parsed = parse_xcore1000_asm_file(probe_s, kernels_only=True)
        for meta in parsed.values():
            hist = meta["mnemonic_histogram"]
            emitted_native_fp8_mma += sum(cnt for mn, cnt in hist.items() if mn.startswith("mma_") and "f8" in mn)
            emitted_emulated_f16_mma += int(hist.get("mma_16x16x16f16", 0))

    header_path = Path("/opt/maca/include/mctlass/arch/maca_mma.h")
    header_gated_arch1600 = False
    if header_path.is_file():
        htxt = header_path.read_text(encoding="utf-8", errors="ignore")
        header_gated_arch1600 = "__MACA_ARCH__ == 1600" in htxt and "__builtin_mxc_mma_16x16x32f8" in htxt

    props = torch.cuda.get_device_properties(0)
    native_fp8_supported = not (rejected or (emitted_native_fp8_mma == 0))
    return {
        "device_name": props.name,
        "device_arch_major_minor": [int(props.major), int(props.minor)],
        "target_isa": "xcore1000",
        "compiler_rejected_builtin": rejected,
        "emitted_native_fp8_mma_insts": emitted_native_fp8_mma,
        "emitted_emulated_f16_mma_insts": emitted_emulated_f16_mma,
        "mctlass_header_gated_to_maca_arch_1600": header_gated_arch1600,
        "native_fp8_mma_supported": native_fp8_supported,
    }


# ============================================================================
# Rotating Cold-Buffer Timing Harness (Astra Gate #2.5 §8)
# ============================================================================
class RotatingTimingHarness:
    """Measures T_body_us (batched stream-amortized) and T_full_us (isolated + L2 flush) over 3x5 blocks."""

    def __init__(self, blocks: int = 3, reps: int = 5, warmup: int = 5, seed: int = 20260320) -> None:
        self.blocks = blocks
        self.reps = reps
        self.warmup = warmup
        self.rng = random.Random(seed)
        # 64 MiB L2 flush buffer (8x C550 8 MiB L2) touched outside isolated T_full event brackets
        self.l2_flush_buf = torch.ones((16 * 1024 * 1024,), device="cuda", dtype=torch.float32)
        self.ev_start = torch.cuda.Event(enable_timing=True)
        self.ev_end = torch.cuda.Event(enable_timing=True)

    def flush_l2(self) -> None:
        self.l2_flush_buf.add_(1.0)

    def benchmark_arms(
        self,
        arms: Mapping[str, Callable[[int], None]],
        ring_size: int,
        batch_b: int,
    ) -> Dict[str, Dict[str, Any]]:
        arm_names = list(arms.keys())
        slot_cursor = 0

        # Warmup every arm
        for name in arm_names:
            fn = arms[name]
            for _ in range(self.warmup):
                fn(slot_cursor % ring_size)
                slot_cursor += 1
        torch.cuda.synchronize()

        body_block_medians: Dict[str, List[float]] = {k: [] for k in arm_names}
        full_block_medians: Dict[str, List[float]] = {k: [] for k in arm_names}
        body_all_samples: Dict[str, List[float]] = {k: [] for k in arm_names}
        full_all_samples: Dict[str, List[float]] = {k: [] for k in arm_names}

        # 3 randomized complete blocks x 5 repetitions
        for _blk in range(self.blocks):
            order = list(arm_names)
            self.rng.shuffle(order)
            for name in order:
                fn = arms[name]
                # 1. T_body_us: batched stream-amortized loop over rotating slots
                rep_body: List[float] = []
                for _ in range(self.reps):
                    self.flush_l2()
                    torch.cuda.synchronize()
                    self.ev_start.record()
                    for _b in range(batch_b):
                        fn(slot_cursor % ring_size)
                        slot_cursor += 1
                    self.ev_end.record()
                    torch.cuda.synchronize()
                    elapsed_us = (self.ev_start.elapsed_time(self.ev_end) * 1000.0) / float(batch_b)
                    rep_body.append(elapsed_us)
                    body_all_samples[name].append(elapsed_us)
                body_block_medians[name].append(median_val(rep_body))

                # 2. T_full_us: isolated single-launch event bracket with cold L2 flush
                rep_full: List[float] = []
                for _ in range(self.reps):
                    self.flush_l2()
                    torch.cuda.synchronize()
                    slot_idx = slot_cursor % ring_size
                    slot_cursor += 1
                    self.ev_start.record()
                    fn(slot_idx)
                    self.ev_end.record()
                    torch.cuda.synchronize()
                    elapsed_full_us = self.ev_start.elapsed_time(self.ev_end) * 1000.0
                    rep_full.append(elapsed_full_us)
                    full_all_samples[name].append(elapsed_full_us)
                full_block_medians[name].append(median_val(rep_full))

        results: Dict[str, Dict[str, Any]] = {}
        for name in arm_names:
            results[name] = {
                "T_body_us": median_val(body_block_medians[name]),
                "T_full_us": median_val(full_block_medians[name]),
                "T_body_iqr_us": iqr_val(body_all_samples[name]),
                "T_full_iqr_us": iqr_val(full_all_samples[name]),
                "T_body_block_medians_us": body_block_medians[name],
                "T_full_block_medians_us": full_all_samples[name][:3] if not full_block_medians[name] else full_block_medians[name],
                "batch_size_B": batch_b,
                "ring_size": ring_size,
            }
        return results


def compute_ring_size(slot_bytes: int, max_slots: int = 48) -> int:
    needed = math.ceil(MIN_RING_BYTES / float(max(slot_bytes, 1)))
    return max(2, min(max_slots, needed))


# ============================================================================
# Independent FP32/FP64 Numerical References (W06-W10)
# ============================================================================
def ref_w06_gdn_prefill(
    qkv: torch.Tensor,      # [B, H, S, 384] bf16
    gb: torch.Tensor,       # [B, H, S, 2] fp32
    s0: torch.Tensor,       # [B, H, 128, 128] fp32 or bf16
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Token-by-token sequential FP32 Gated DeltaNet reference (chunk-size agnostic!)."""
    b, h, seq_len, _ = qkv.shape
    q_all = qkv[..., :128].float()
    k_all = qkv[..., 128:256].float()
    v_all = qkv[..., 256:384].float()
    alpha_all = torch.exp(gb[..., 0].float())
    beta_all = gb[..., 1].float()

    # Vectorize across B*H, step sequentially across t = 0..S-1 in exact FP32
    s = s0.float().clone()  # [B, H, 128, 128]
    outs: List[torch.Tensor] = []
    for t in range(seq_len):
        alpha = alpha_all[:, :, t].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        beta = beta_all[:, :, t].unsqueeze(-1)                  # [B, H, 1]
        qt = q_all[:, :, t, :]                                  # [B, H, 128]
        kt = k_all[:, :, t, :]                                  # [B, H, 128]
        vt = v_all[:, :, t, :]                                  # [B, H, 128]

        s = s * alpha
        ks = torch.einsum("bhk,bhkv->bhv", kt, s)
        v_new = beta * (vt - ks)
        s = s + torch.einsum("bhk,bhv->bhkv", kt, v_new)
        ot = torch.einsum("bhk,bhkv->bhv", qt, s)
        outs.append(ot)

    o_ref = torch.stack(outs, dim=2)  # [B, H, S, 128]
    return o_ref, s


def ref_w07_gdn_decode_or_mtp(
    qkv: torch.Tensor,          # [B, d_conv] or [B, q, d_conv] bf16
    conv_state: torch.Tensor,   # [B, d_conv, 3] bf16
    conv_w: torch.Tensor,       # [d_conv, 4] bf16
    gb: torch.Tensor,           # [B, q, H, 2] fp32
    s0: torch.Tensor,           # [B, H, 128, 128] fp32 or bf16
    h: int,
    q_tokens: int,
    replay_steps: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b = s0.shape[0]
    d_conv = h * 384
    qkv_3d = qkv.view(b, q_tokens, d_conv)
    # Concatenate history [B, 3, d_conv] with incoming [B, q, d_conv]
    hist = conv_state.permute(0, 2, 1)  # [B, 3, d_conv]
    full_seq_raw = torch.cat([hist, qkv_3d], dim=1)  # [B, 3 + q, d_conv] bf16
    full_f = full_seq_raw.float()
    w_f = conv_w.float()  # [d_conv, 4]

    s = s0.float().clone()
    s_committed: Optional[torch.Tensor] = None
    o_steps: List[torch.Tensor] = []

    for t in range(q_tokens):
        conv_acc = (
            full_f[:, t + 0, :] * w_f[:, 0]
            + full_f[:, t + 1, :] * w_f[:, 1]
            + full_f[:, t + 2, :] * w_f[:, 2]
            + full_f[:, t + 3, :] * w_f[:, 3]
        )
        act = F.silu(conv_acc)  # [B, d_conv]
        act_h = act.view(b, h, 384)
        qt = act_h[:, :, :128]
        kt = act_h[:, :, 128:256]
        vt = act_h[:, :, 256:384]

        alpha = torch.exp(gb[:, t, :, 0].float()).unsqueeze(-1).unsqueeze(-1)
        beta = gb[:, t, :, 1].float().unsqueeze(-1)
        s = s * alpha
        ks = torch.einsum("bhk,bhkv->bhv", kt, s)
        v_new = beta * (vt - ks)
        s = s + torch.einsum("bhk,bhv->bhkv", kt, v_new)
        ot = torch.einsum("bhk,bhkv->bhv", qt, s)
        o_steps.append(ot)
        if t == replay_steps - 1:
            s_committed = s.clone()

    assert s_committed is not None
    conv_committed = full_seq_raw[:, replay_steps : replay_steps + 3, :].permute(0, 2, 1).contiguous()
    if q_tokens == 1:
        return o_steps[0], s_committed, conv_committed
    return torch.stack(o_steps, dim=1), s_committed, conv_committed


def ref_w08_mla(
    q: torch.Tensor,      # [B, Sq, 32, 192] bf16
    ckv: torch.Tensor,    # [B, Skv, 512] bf16
    kpe: torch.Tensor,    # [B, Skv, 64] bf16
    w_uk: torch.Tensor,   # [32, 128, 512] bf16
    w_uv: torch.Tensor,   # [32, 512, 128] bf16
    is_causal: bool,
) -> torch.Tensor:
    b, sq, hq, _ = q.shape
    skv = ckv.shape[1]
    sm_scale = 1.0 / math.sqrt(192.0)

    qf = q.float()  # [B, Sq, 32, 192]
    ckvf = ckv.float()
    kpef = kpe.float()
    wukf = w_uk.float()
    wuvf = w_uv.float()

    # Compute per-head attention in FP32 to keep peak temporary memory small even at Skv=8192
    out = torch.empty((b, sq, hq, 128), device=q.device, dtype=torch.float32)
    if is_causal:
        q_idx = torch.arange(sq, device=q.device)[:, None]
        k_idx = torch.arange(skv, device=q.device)[None, :]
        causal_mask = ((skv - sq) + q_idx) >= k_idx  # [Sq, Skv]
    else:
        causal_mask = None

    for h_idx in range(hq):
        k_nope_h = torch.matmul(ckvf, wukf[h_idx].t())  # [B, Skv, 128]
        v_h = torch.matmul(ckvf, wuvf[h_idx])           # [B, Skv, 128]
        k_full_h = torch.cat([k_nope_h, kpef], dim=-1)  # [B, Skv, 192]
        q_h = qf[:, :, h_idx, :]                        # [B, Sq, 192]
        scores = torch.matmul(q_h, k_full_h.transpose(-1, -2)) * sm_scale  # [B, Sq, Skv]
        if causal_mask is not None:
            scores = scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[:, :, h_idx, :] = torch.matmul(probs, v_h)
    return out


def ref_w09_fp8_gemm(
    a_fp8: torch.Tensor,
    b_fp8: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    gran: str,
) -> torch.Tensor:
    af = a_fp8.float()
    bf = b_fp8.float()
    if gran == "per_tensor":
        a_deq = (af * sa[0]).to(torch.bfloat16)
        b_deq = (bf * sb[0]).to(torch.bfloat16)
    elif gran == "per_channel":
        a_deq = (af * sa[:, None]).to(torch.bfloat16)
        b_deq = (bf * sb[:, None]).to(torch.bfloat16)
    else:
        a_deq = (af * sa.repeat_interleave(128, dim=1)).to(torch.bfloat16)
        b_deq = (bf * sb.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)).to(torch.bfloat16)
    return torch.matmul(a_deq.float(), b_deq.float().t())


def unpack_uint32_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """Unpack [ROWS, COLS_DIV_8] int32/uint32 into [ROWS, COLS] float32 nibbles in {0..15}."""
    parts = [((packed >> (4 * r)) & 0xF).to(torch.float32) for r in range(8)]
    return torch.stack(parts, dim=-1).reshape(packed.shape[0], packed.shape[1] * 8)


def ref_w10_w4a16_gemm(
    a_act: torch.Tensor,             # [M, K] fp16 or bf16
    w_packed_i32: torch.Tensor,      # [N, K // 8] int32
    scales: torch.Tensor,            # [N, K // gs] fp16 or bf16
    zeros_packed_i32: Optional[torch.Tensor],
    group_size: int,
) -> torch.Tensor:
    q_nib = unpack_uint32_nibbles(w_packed_i32)  # [N, K] fp32
    sc_exp = scales.float().repeat_interleave(group_size, dim=1)  # [N, K]
    if zeros_packed_i32 is not None:
        zp_nib = unpack_uint32_nibbles(zeros_packed_i32)  # [N, num_groups]
        zp_exp = zp_nib.repeat_interleave(group_size, dim=1)
    else:
        zp_exp = 8.0
    w_deq = (q_nib - zp_exp) * sc_exp
    return torch.matmul(a_act.float(), w_deq.t())


# ============================================================================
# Per-Witness Case Execution & Strategy Benchmarking
# ============================================================================
def record_triton_meta(triton_meta_registry: Dict[str, Dict[str, Any]], tag: str, cks: Sequence[Any]) -> None:
    for idx, ck in enumerate(cks):
        if ck is None:
            continue
        kname = getattr(getattr(ck, "metadata", None), "name", f"{tag}_{idx}")
        key = f"{tag}:{kname}"
        if key not in triton_meta_registry:
            md = getattr(ck, "metadata", None)
            triton_meta_registry[key] = {
                "kernel_name": kname,
                "n_regs": getattr(ck, "n_regs", None),
                "n_spills": getattr(ck, "n_spills", None),
                "shared_bytes": getattr(md, "shared", None),
                "num_warps": getattr(md, "num_warps", None),
                "warp_size": getattr(md, "warp_size", None),
                "num_stages": getattr(md, "num_stages", None),
            }


def execute_w06_case(
    case_rec: Mapping[str, Any],
    harness: RotatingTimingHarness,
    nlib: NativeKernelLib,
) -> Dict[str, Any]:
    cid = str(case_rec["case_id"])
    p = case_rec["operator_spec"]["params"]
    b = int(p["batch_size"])
    h = int(p["num_heads"])
    seq_len = int(p["seq_len"])
    req_chunk = int(p["chunk_size"])
    st_dt_str = str(p["state_dtype"])
    is_bf16_st = 1 if st_dt_str == "bf16" else 0
    st_dtype = torch.bfloat16 if is_bf16_st else torch.float32
    stream_ptr = torch.cuda.current_stream().cuda_stream

    gen = torch.Generator(device="cuda").manual_seed(100600 + hash(cid) % 10000)
    q_t = torch.randn((b, h, seq_len, 128), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    k_raw = torch.randn((b, h, seq_len, 128), generator=gen, device="cuda", dtype=torch.float32)
    k_t = F.normalize(k_raw, dim=-1) * 0.75  # ||k_t||_2 = 0.75 < 1 for stable GDN delta rule
    v_t = torch.randn((b, h, seq_len, 128), generator=gen, device="cuda", dtype=torch.float32) * 0.35
    qkv0 = torch.cat([q_t, k_t, v_t], dim=-1).to(torch.bfloat16).contiguous()

    g_vals = -0.05 - 0.18 * torch.rand((b, h, seq_len, 1), generator=gen, device="cuda", dtype=torch.float32)
    beta_vals = 0.10 + 0.25 * torch.rand((b, h, seq_len, 1), generator=gen, device="cuda", dtype=torch.float32)
    gb0 = torch.cat([g_vals, beta_vals], dim=-1).contiguous()
    s0 = (torch.randn((b, h, 128, 128), generator=gen, device="cuda", dtype=torch.float32) * 0.05).to(st_dtype).contiguous()

    o_ref, s_ref = ref_w06_gdn_prefill(qkv0, gb0, s0)

    # Candidate arms: onchip at req_chunk, onchip at 32 (if req_chunk != 32), and hbm_state at req_chunk
    arm_specs: List[Tuple[str, str, int, bool]] = [
        (f"onchip_c{req_chunk}", "gdn_prefill_onchip_state", req_chunk, False),
    ]
    if req_chunk != 32:
        arm_specs.append(("onchip_c32", "gdn_prefill_onchip_state", 32, False))
    arm_specs.append((f"hbm_state_c{req_chunk}", "gdn_prefill_hbm_state_materialized", req_chunk, True))

    min_c = min(c for _, _, c, _ in arm_specs)
    max_c = max(c for _, _, c, _ in arm_specs)
    max_num_chunks = seq_len // min_c
    bh_total = b * h
    wy_w = torch.empty((bh_total * max_num_chunks, max_c, 128), device="cuda", dtype=torch.bfloat16)
    wy_u = torch.empty((bh_total * max_num_chunks, max_c, 128), device="cuda", dtype=torch.bfloat16)
    gamma_buf = torch.empty((bh_total * max_num_chunks, max_c), device="cuda", dtype=torch.float32)
    s_hist = torch.empty((bh_total * max_num_chunks, 128, 128), device="cuda", dtype=torch.bfloat16)
    vnew_hist = torch.empty((bh_total * max_num_chunks, max_c, 128), device="cuda", dtype=torch.bfloat16)

    arm_errs: Dict[str, Dict[str, Any]] = {}
    for arm_key, _strat_fam, chunk_c, hbm_st in arm_specs:
        s_test = s0.clone()
        o_test = torch.empty((b, h, seq_len, 128), device="cuda", dtype=torch.bfloat16)
        nlib.lib.launch_w06_prefill(
            chunk_c, 1 if hbm_st else 0, is_bf16_st,
            qkv0.data_ptr(), gb0.data_ptr(), s_test.data_ptr(),
            wy_w.data_ptr(), wy_u.data_ptr(), gamma_buf.data_ptr(),
            s_hist.data_ptr(), vnew_hist.data_ptr(), o_test.data_ptr(),
            b, h, seq_len, stream_ptr,
        )
        torch.cuda.synchronize()

        err_o = (o_test.float() - o_ref).abs().max().item()
        err_s = (s_test.float() - s_ref).abs().max().item()
        tol = 0.08 if st_dt_str == "bf16" else 0.05
        ok = bool(math.isfinite(err_o) and math.isfinite(err_s) and max(err_o, err_s) <= tol)
        if not ok:
            raise AssertionError(f"W06 correctness failed on {cid} arm {arm_key}: err_o={err_o}, err_s={err_s}")
        arm_errs[arm_key] = {"max_abs_err": float(max(err_o, err_s)), "max_abs_err_o": float(err_o), "max_abs_err_state": float(err_s), "verified": ok}

    slot_bytes = qkv0.nbytes + gb0.nbytes + s0.nbytes + (b * h * seq_len * 128 * 2)
    ring_size = compute_ring_size(slot_bytes, max_slots=32)
    qkv_ring = [qkv0.clone() for _ in range(ring_size)]
    gb_ring = [gb0.clone() for _ in range(ring_size)]
    s_ring = [s0.clone() for _ in range(ring_size)]
    o_ring = [torch.empty((b, h, seq_len, 128), device="cuda", dtype=torch.bfloat16) for _ in range(ring_size)]

    batch_b = 16 if seq_len >= 1024 else 32
    bench_fns: Dict[str, Callable[[int], None]] = {}
    for arm_key, _sf, chunk_c, hbm_st in arm_specs:
        hs_int = 1 if hbm_st else 0
        bench_fns[arm_key] = (
            lambda slot, cc=chunk_c, hs=hs_int: nlib.lib.launch_w06_prefill(
                cc, hs, is_bf16_st,
                qkv_ring[slot].data_ptr(), gb_ring[slot].data_ptr(), s_ring[slot].data_ptr(),
                wy_w.data_ptr(), wy_u.data_ptr(), gamma_buf.data_ptr(),
                s_hist.data_ptr(), vnew_hist.data_ptr(), o_ring[slot].data_ptr(),
                b, h, seq_len, stream_ptr,
            )
        )

    timings = harness.benchmark_arms(bench_fns, ring_size=ring_size, batch_b=batch_b)
    return _assemble_case_measurement(case_rec, arm_specs, timings, arm_errs, slot_bytes, ring_size)


def _resolve_w07_replay_steps(acc_raw: Any, q_tok: int) -> int:
    if acc_raw is None or str(acc_raw).strip().lower() == "worst_case":
        return max(1, q_tok - 1)
    return max(1, min(q_tok, int(acc_raw) + 1))


def execute_w07_case(
    case_rec: Mapping[str, Any],
    harness: RotatingTimingHarness,
    nlib: NativeKernelLib,
) -> Dict[str, Any]:
    cid = str(case_rec["case_id"])
    p = case_rec["operator_spec"]["params"]
    kind = str(p["recurrent_kind"])
    b = int(p["batch_size"])
    h = int(p["num_heads"])
    st_dt_str = str(p["state_dtype"])
    is_bf16_st = 1 if st_dt_str == "bf16" else 0
    st_dtype = torch.bfloat16 if is_bf16_st else torch.float32
    q_tok = 1 if kind == "gdn_decode" else int(p["num_spec_tokens"])
    replay_steps = 1 if kind == "gdn_decode" else _resolve_w07_replay_steps(p.get("accepted_prefix_len", "worst_case"), q_tok)
    d_conv = h * 384

    gen = torch.Generator(device="cuda").manual_seed(100700 + hash(cid) % 10000)
    qkv_shape = (b, d_conv) if kind == "gdn_decode" else (b, q_tok, d_conv)
    o_shape = (b, h, 128) if kind == "gdn_decode" else (b, q_tok, h, 128)

    qkv0 = (torch.randn(qkv_shape, generator=gen, device="cuda", dtype=torch.float32) * 0.15).to(torch.bfloat16).contiguous()
    cs0 = (torch.randn((b, d_conv, 3), generator=gen, device="cuda", dtype=torch.float32) * 0.15).to(torch.bfloat16).contiguous()
    cw0 = (torch.randn((d_conv, 4), generator=gen, device="cuda", dtype=torch.float32) * 0.15).to(torch.bfloat16).contiguous()
    g_vals = -0.05 - 0.15 * torch.rand((b, q_tok, h, 1), generator=gen, device="cuda", dtype=torch.float32)
    beta_vals = 0.08 + 0.15 * torch.rand((b, q_tok, h, 1), generator=gen, device="cuda", dtype=torch.float32)
    gb0 = torch.cat([g_vals, beta_vals], dim=-1).contiguous()
    s0 = (torch.randn((b, h, 128, 128), generator=gen, device="cuda", dtype=torch.float32) * 0.05).to(st_dtype).contiguous()

    o_ref, s_ref, cs_ref = ref_w07_gdn_decode_or_mtp(qkv0, cs0, cw0, gb0, s0, h, q_tok, replay_steps)

    sel_pid = str(case_rec["selected_plan_id"])
    stream_ptr = torch.cuda.current_stream().cuda_stream

    if kind == "gdn_decode":
        sel_tdv = 64 if "tdv64" in sel_pid else (32 if "tdv32" in sel_pid else 16)
        arm_specs_w07 = [
            (f"decode_fused_tdv{sel_tdv}", "gdn_decode_fused", 0, sel_tdv),
            ("decode_split_tdv32", "gdn_decode_split", 1, 32),
        ]
        conv_scratch = torch.empty((b, d_conv), device="cuda", dtype=torch.bfloat16)
        snap_scratch = torch.empty((1,), device="cuda", dtype=st_dtype)
    else:
        tdv_choice = 16 if "tdv16" in sel_pid else 32
        arm_specs_w07 = [
            (f"mtp_snapshot_tdv{tdv_choice}", "gdn_mtp4_snapshot_commit", 0, tdv_choice),
            (f"mtp_recompute_tdv{tdv_choice}", "gdn_mtp4_recompute_commit", 1, tdv_choice),
        ]
        conv_scratch = torch.empty((1,), device="cuda", dtype=torch.bfloat16)
        snap_scratch = torch.empty((q_tok, b, h, 128, 128), device="cuda", dtype=st_dtype)

    arm_errs: Dict[str, Dict[str, Any]] = {}
    for arm_key, _sf, mode_i, tdv in arm_specs_w07:
        s_test = s0.clone()
        cs_test = cs0.clone()
        o_test = torch.empty(o_shape, device="cuda", dtype=torch.bfloat16)
        if kind == "gdn_decode":
            nlib.lib.launch_w07_decode(
                mode_i, is_bf16_st, tdv,
                qkv0.data_ptr(), cs_test.data_ptr(), cw0.data_ptr(), gb0.data_ptr(),
                s_test.data_ptr(), conv_scratch.data_ptr(), o_test.data_ptr(),
                b, h, stream_ptr,
            )
        else:
            nlib.lib.launch_w07_mtp(
                mode_i, is_bf16_st, tdv,
                qkv0.data_ptr(), cs_test.data_ptr(), cw0.data_ptr(), gb0.data_ptr(),
                s_test.data_ptr(), snap_scratch.data_ptr(), o_test.data_ptr(),
                b, h, q_tok, replay_steps, stream_ptr,
            )
        torch.cuda.synchronize()
        err_o = (o_test.float() - o_ref).abs().max().item()
        err_s = (s_test.float() - s_ref).abs().max().item()
        err_cs = (cs_test.float() - cs_ref.float()).abs().max().item()
        o_mag = max(1.0, float(o_ref.abs().max().item()))
        tol_o = max(0.05, 0.02 * o_mag)
        tol_s = max(0.05, 0.02 * max(1.0, float(s_ref.abs().max().item()))) if is_bf16_st else 0.02
        ok = bool(err_o <= tol_o and err_s <= tol_s and err_cs <= 0.01)
        if not ok:
            raise AssertionError(f"W07 correctness failed on {cid} arm {arm_key}: err_o={err_o}, err_s={err_s}, err_cs={err_cs}")
        arm_errs[arm_key] = {
            "max_abs_err": float(max(err_o, err_s, err_cs)),
            "max_abs_err_o": float(err_o),
            "max_abs_err_state": float(err_s),
            "max_abs_err_conv_state": float(err_cs),
            "verified": ok,
        }

    slot_bytes = qkv0.nbytes + cs0.nbytes + s0.nbytes + (math.prod(o_shape) * 2)
    ring_size = compute_ring_size(slot_bytes, max_slots=64)
    qkv_ring = [qkv0.clone() for _ in range(ring_size)]
    cs_ring = [cs0.clone() for _ in range(ring_size)]
    s_ring = [s0.clone() for _ in range(ring_size)]
    o_ring = [torch.empty(o_shape, device="cuda", dtype=torch.bfloat16) for _ in range(ring_size)]
    snap_ring = (
        [torch.empty((q_tok, b, h, 128, 128), device="cuda", dtype=st_dtype) for _ in range(min(ring_size, 8))]
        if kind != "gdn_decode"
        else [snap_scratch]
    )

    bench_fns: Dict[str, Callable[[int], None]] = {}
    for arm_key, _sf, mode_i, tdv in arm_specs_w07:
        if kind == "gdn_decode":
            bench_fns[arm_key] = (
                lambda slot, m_i=mode_i, t_v=tdv: nlib.lib.launch_w07_decode(
                    m_i, is_bf16_st, t_v,
                    qkv_ring[slot].data_ptr(), cs_ring[slot].data_ptr(), cw0.data_ptr(), gb0.data_ptr(),
                    s_ring[slot].data_ptr(), conv_scratch.data_ptr(), o_ring[slot].data_ptr(),
                    b, h, stream_ptr,
                )
            )
        else:
            nsnap = len(snap_ring)
            bench_fns[arm_key] = (
                lambda slot, m_i=mode_i, t_v=tdv: nlib.lib.launch_w07_mtp(
                    m_i, is_bf16_st, t_v,
                    qkv_ring[slot].data_ptr(), cs_ring[slot].data_ptr(), cw0.data_ptr(), gb0.data_ptr(),
                    s_ring[slot].data_ptr(), snap_ring[slot % nsnap].data_ptr(), o_ring[slot].data_ptr(),
                    b, h, q_tok, replay_steps, stream_ptr,
                )
            )

    timings = harness.benchmark_arms(bench_fns, ring_size=ring_size, batch_b=32 if kind == "gdn_decode" else 16)
    meta_specs = [(k, sf, tdv, bool(m_i)) for k, sf, m_i, tdv in arm_specs_w07]
    return _assemble_case_measurement(case_rec, meta_specs, timings, arm_errs, slot_bytes, ring_size)


def _extract_skv_from_plan_id(plan_id: str, default_skv: int = 1) -> int:
    m = re.search(r"_skv(\d+)$", plan_id)
    return int(m.group(1)) if m else default_skv


def execute_w08_case(
    case_rec: Mapping[str, Any],
    harness: RotatingTimingHarness,
    nlib: NativeKernelLib,
) -> Dict[str, Any]:
    cid = str(case_rec["case_id"])
    p = case_rec["operator_spec"]["params"]
    b = int(p["batch_size"])
    hq = int(p["num_q_heads"])
    sq = int(p["seq_len_q"])
    skv = int(p["seq_len_kv"])
    is_causal = bool(p["is_causal"])
    causal_int = 1 if is_causal else 0
    stream_ptr = torch.cuda.current_stream().cuda_stream

    best_by_sf = case_rec["best_by_strategy_family"]
    pin_pred = case_rec.get("pinned_alternative_prediction")

    skv_abs = _extract_skv_from_plan_id(best_by_sf["mla_absorbed_latent"]["plan_id"], 1)
    skv_mat = _extract_skv_from_plan_id(best_by_sf["mla_materialized_kv"]["plan_id"], 1)
    if pin_pred is not None:
        if pin_pred["strategy_family"] == "mla_absorbed_latent":
            skv_abs = _extract_skv_from_plan_id(pin_pred["plan_id"], skv_abs)
        elif pin_pred["strategy_family"] == "mla_materialized_kv":
            skv_mat = _extract_skv_from_plan_id(pin_pred["plan_id"], skv_mat)
    if sq >= 16:
        skv_mat = 1

    gen = torch.Generator(device="cuda").manual_seed(100800 + hash(cid) % 10000)
    q0 = (torch.randn((b, sq, hq, 192), generator=gen, device="cuda", dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
    ckv0 = (torch.randn((b, skv, 512), generator=gen, device="cuda", dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
    kpe0 = (torch.randn((b, skv, 64), generator=gen, device="cuda", dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
    w_uk0 = (torch.randn((hq, 128, 512), generator=gen, device="cuda", dtype=torch.float32) * 0.06).to(torch.bfloat16).contiguous()
    w_uv0 = (torch.randn((hq, 512, 128), generator=gen, device="cuda", dtype=torch.float32) * 0.06).to(torch.bfloat16).contiguous()

    # Pre-pack static weights [W_UK^T, W_UV] -> [512, 32, 256] -> [512, 8192] for 1-GEMM KV up-projection
    w_uk_t = w_uk0.permute(2, 0, 1)  # [512, 32, 128]
    w_uv_p = w_uv0.permute(1, 0, 2)  # [512, 32, 128]
    w_uk_uv_packed0 = torch.cat([w_uk_t, w_uv_p], dim=-1).reshape(512, hq * 256).contiguous()

    o_ref = ref_w08_mla(q0, ckv0, kpe0, w_uk0, w_uv0, is_causal)

    bsq = b * sq
    total_rows = bsq * hq
    q_abs_ws = torch.empty((bsq, hq, 512), device="cuda", dtype=torch.bfloat16)
    o_lat_ws = torch.empty((bsq, hq, 512), device="cuda", dtype=torch.bfloat16)
    part_lat_ws = torch.empty((max(1, skv_abs), total_rows, 512), device="cuda", dtype=torch.float32)
    lse_lat_ws = torch.empty((max(1, skv_abs), total_rows), device="cuda", dtype=torch.float32)
    kv_mat_ws = torch.empty((b, skv, hq, 256), device="cuda", dtype=torch.bfloat16)
    part_mat_ws = torch.empty((max(1, skv_mat), total_rows, 128), device="cuda", dtype=torch.float32)
    lse_mat_ws = torch.empty((max(1, skv_mat), total_rows), device="cuda", dtype=torch.float32)

    def _run_abs(q_t: torch.Tensor, ckv_t: torch.Tensor, kpe_t: torch.Tensor, wuk_t: torch.Tensor, wuv_t: torch.Tensor, o_t: torch.Tensor, sk: int) -> None:
        q_nope_v = q_t[..., :128].view(bsq, hq, 128).transpose(0, 1)
        torch.bmm(q_nope_v, wuk_t, out=q_abs_ws.transpose(0, 1))
        nlib.lib.launch_w08_absorbed_attn(
            causal_int, sk,
            q_abs_ws.data_ptr(), q_t.data_ptr(), ckv_t.data_ptr(), kpe_t.data_ptr(),
            part_lat_ws.data_ptr(), lse_lat_ws.data_ptr(), o_lat_ws.data_ptr(),
            b, sq, skv, stream_ptr,
        )
        torch.bmm(o_lat_ws.transpose(0, 1), wuv_t, out=o_t.view(bsq, hq, 128).transpose(0, 1))

    def _run_mat(q_t: torch.Tensor, ckv_t: torch.Tensor, kpe_t: torch.Tensor, wpack_t: torch.Tensor, o_t: torch.Tensor, sk: int) -> None:
        torch.matmul(ckv_t.view(b * skv, 512), wpack_t, out=kv_mat_ws.view(b * skv, hq * 256))
        nlib.lib.launch_w08_materialized_flash(
            causal_int, sk,
            q_t.data_ptr(), kv_mat_ws.data_ptr(), kpe_t.data_ptr(),
            part_mat_ws.data_ptr(), lse_mat_ws.data_ptr(), o_t.data_ptr(),
            b, sq, skv, stream_ptr,
        )

    arm_specs = [
        (f"mla_absorbed_skv{skv_abs}", "mla_absorbed_latent", skv_abs, False),
        (f"mla_materialized_skv{skv_mat}", "mla_materialized_kv", skv_mat, True),
    ]

    arm_errs: Dict[str, Dict[str, Any]] = {}
    for arm_key, _sf, skv_k, is_mat in arm_specs:
        o_test = torch.empty((b, sq, hq, 128), device="cuda", dtype=torch.bfloat16)
        if not is_mat:
            _run_abs(q0, ckv0, kpe0, w_uk0, w_uv0, o_test, skv_k)
        else:
            _run_mat(q0, ckv0, kpe0, w_uk_uv_packed0, o_test, skv_k)
        torch.cuda.synchronize()

        err = (o_test.float() - o_ref).abs().max().item()
        tol = max(0.05, 0.025 * max(1.0, float(o_ref.abs().max().item())))
        ok = bool(math.isfinite(err) and err <= tol)
        if not ok:
            raise AssertionError(f"W08 correctness failed on {cid} arm {arm_key}: err={err}")
        arm_errs[arm_key] = {"max_abs_err": float(err), "verified": ok}

    slot_bytes = q0.nbytes + ckv0.nbytes + kpe0.nbytes + w_uk0.nbytes + w_uv0.nbytes + (total_rows * 128 * 2)
    ring_size = compute_ring_size(slot_bytes, max_slots=16)
    q_ring = [q0.clone() for _ in range(ring_size)]
    ckv_ring = [ckv0.clone() for _ in range(ring_size)]
    kpe_ring = [kpe0.clone() for _ in range(ring_size)]
    wuk_ring = [w_uk0.clone() for _ in range(ring_size)]
    wuv_ring = [w_uv0.clone() for _ in range(ring_size)]
    wpack_ring = [w_uk_uv_packed0.clone() for _ in range(ring_size)]
    o_ring = [torch.empty((b, sq, hq, 128), device="cuda", dtype=torch.bfloat16) for _ in range(ring_size)]

    batch_b = 8 if sq >= 256 else 16
    bench_fns: Dict[str, Callable[[int], None]] = {
        arm_specs[0][0]: (
            lambda slot, sk=skv_abs: _run_abs(
                q_ring[slot], ckv_ring[slot], kpe_ring[slot], wuk_ring[slot], wuv_ring[slot], o_ring[slot], sk
            )
        ),
        arm_specs[1][0]: (
            lambda slot, sk=skv_mat: _run_mat(
                q_ring[slot], ckv_ring[slot], kpe_ring[slot], wpack_ring[slot], o_ring[slot], sk
            )
        ),
    }

    timings = harness.benchmark_arms(bench_fns, ring_size=ring_size, batch_b=batch_b)
    return _assemble_case_measurement(case_rec, arm_specs, timings, arm_errs, slot_bytes, ring_size)


def execute_w09_case(
    case_rec: Mapping[str, Any],
    harness: RotatingTimingHarness,
    nlib: NativeKernelLib,
    fp8_cap_check: Mapping[str, Any],
) -> Dict[str, Any]:
    cid = str(case_rec["case_id"])
    p = case_rec["operator_spec"]["params"]
    allow_fb = bool(p["allow_dequant_fallback"])

    if not allow_fb:
        # Strict capability-gated native FP8 MMA check (no silent fallback!)
        is_unsup = not bool(fp8_cap_check["native_fp8_mma_supported"])
        return {
            "witness_id": "W09",
            "case_id": cid,
            "execution_mode": case_rec["witness_kind"]["execution_mode"],
            "frozen_support_status": case_rec["support_status"],
            "live_support_status": "unsupported" if is_unsup else "supported",
            "capability_gate_verified": bool(is_unsup and case_rec["support_status"] == "unsupported"),
            "native_fp8_mma_check": dict(fp8_cap_check),
            "verified": False,
            "max_abs_err": None,
            "live_oracle_best_arm": None,
            "live_oracle_best_T_body_us": None,
            "live_oracle_best_T_full_us": None,
            "live_model_selected_arm": None,
            "live_model_selected_T_body_us": None,
            "live_model_selected_T_full_us": None,
            "live_pinned_arm": None,
            "live_pinned_T_body_us": None,
            "live_pinned_T_full_us": None,
            "arms": {},
        }

    m = int(p["M"])
    n = int(p["N"])
    k = int(p["K"])
    fmt = str(p["fp8_format"])
    gran = str(p["scaling_granularity"])
    is_e5m2 = 1 if fmt == "fp8_e5m2" else 0
    gran_code = 0 if gran == "per_tensor" else (1 if gran == "per_channel" else 2)
    fp8_torch_dt = torch.float8_e5m2 if is_e5m2 else torch.float8_e4m3fn

    gen = torch.Generator(device="cuda").manual_seed(100900 + hash(cid) % 10000)
    a0 = (torch.randn((m, k), generator=gen, device="cuda", dtype=torch.float32) * 0.8).clamp(-3.5, 3.5).to(fp8_torch_dt).contiguous()
    b0 = (torch.randn((n, k), generator=gen, device="cuda", dtype=torch.float32) * 0.8).clamp(-3.5, 3.5).to(fp8_torch_dt).contiguous()

    if gran == "per_tensor":
        sa0 = (torch.rand((1,), generator=gen, device="cuda", dtype=torch.float32) * 0.04 + 0.02).contiguous()
        sb0 = (torch.rand((1,), generator=gen, device="cuda", dtype=torch.float32) * 0.04 + 0.02).contiguous()
    elif gran == "per_channel":
        sa0 = (torch.rand((m,), generator=gen, device="cuda", dtype=torch.float32) * 0.04 + 0.02).contiguous()
        sb0 = (torch.rand((n,), generator=gen, device="cuda", dtype=torch.float32) * 0.04 + 0.02).contiguous()
    else:
        sa0 = (torch.rand((m, k // 128), generator=gen, device="cuda", dtype=torch.float32) * 0.04 + 0.02).contiguous()
        sb0 = (torch.rand((n // 128, k // 128), generator=gen, device="cuda", dtype=torch.float32) * 0.04 + 0.02).contiguous()

    c_ref = ref_w09_fp8_gemm(a0, b0, sa0, sb0, gran)

    best_fused_pid = case_rec["best_by_strategy_family"]["fp8_dequant_fallback_mma"]["plan_id"]
    pin_pred = case_rec.get("pinned_alternative_prediction")
    fused_ref_pid = (
        pin_pred["plan_id"]
        if (pin_pred is not None and pin_pred["strategy_family"] == "fp8_dequant_fallback_mma")
        else best_fused_pid
    )
    tile_n_fused = 128 if "_wide_" in fused_ref_pid else 64
    sk_fused = 4 if "_sk4_" in fused_ref_pid else 1

    stream_ptr = torch.cuda.current_stream().cuda_stream
    part_scratch = torch.empty((max(1, sk_fused), m, n), device="cuda", dtype=torch.float32)
    a_ws = torch.empty((m, k), device="cuda", dtype=torch.bfloat16)
    b_ws = torch.empty((n, k), device="cuda", dtype=torch.bfloat16)

    arm_specs = [
        (f"fp8_fused_tn{tile_n_fused}_sk{sk_fused}", "fp8_dequant_fallback_mma", tile_n_fused, False),
        ("fp8_materialized_ws_mcblas", "fp8_dequant_fallback_workspace_mma", 128, True),
    ]

    def _run_mat_once(a_t: torch.Tensor, b_t: torch.Tensor, sa_t: torch.Tensor, sb_t: torch.Tensor, c_t: torch.Tensor) -> None:
        nlib.lib.launch_w09_fp8_dequant_ws(
            is_e5m2, gran_code,
            a_t.data_ptr(), b_t.data_ptr(), sa_t.data_ptr(), sb_t.data_ptr(),
            a_ws.data_ptr(), b_ws.data_ptr(), m, n, k, stream_ptr,
        )
        torch.matmul(a_ws, b_ws.t(), out=c_t)

    arm_errs: Dict[str, Dict[str, Any]] = {}
    for arm_key, _sf, _tn, is_mat in arm_specs:
        c_test = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        if not is_mat:
            nlib.lib.launch_w09_fp8_fused(
                is_e5m2, gran_code, tile_n_fused, sk_fused,
                a0.data_ptr(), b0.data_ptr(), sa0.data_ptr(), sb0.data_ptr(),
                part_scratch.data_ptr(), c_test.data_ptr(), m, n, k, stream_ptr,
            )
        else:
            _run_mat_once(a0, b0, sa0, sb0, c_test)
        torch.cuda.synchronize()
        err = (c_test.float() - c_ref).abs().max().item()
        tol = max(0.15, 0.02 * max(1.0, float(c_ref.abs().max().item())))
        ok = bool(math.isfinite(err) and err <= tol)
        if not ok:
            raise AssertionError(f"W09 correctness failed on {cid} arm {arm_key}: err={err}")
        arm_errs[arm_key] = {"max_abs_err": float(err), "verified": ok}

    slot_bytes = a0.nbytes + b0.nbytes + sa0.nbytes + sb0.nbytes + (m * n * 2)
    ring_size = compute_ring_size(slot_bytes, max_slots=16)
    a_ring = [a0.clone() for _ in range(ring_size)]
    b_ring = [b0.clone() for _ in range(ring_size)]
    sa_ring = [sa0.clone() for _ in range(ring_size)]
    sb_ring = [sb0.clone() for _ in range(ring_size)]
    c_ring = [torch.empty((m, n), device="cuda", dtype=torch.bfloat16) for _ in range(ring_size)]

    bench_fns: Dict[str, Callable[[int], None]] = {
        arm_specs[0][0]: (
            lambda slot: nlib.lib.launch_w09_fp8_fused(
                is_e5m2, gran_code, tile_n_fused, sk_fused,
                a_ring[slot].data_ptr(), b_ring[slot].data_ptr(), sa_ring[slot].data_ptr(), sb_ring[slot].data_ptr(),
                part_scratch.data_ptr(), c_ring[slot].data_ptr(), m, n, k, stream_ptr,
            )
        ),
        arm_specs[1][0]: (
            lambda slot: _run_mat_once(a_ring[slot], b_ring[slot], sa_ring[slot], sb_ring[slot], c_ring[slot])
        ),
    }

    timings = harness.benchmark_arms(bench_fns, ring_size=ring_size, batch_b=16)
    return _assemble_case_measurement(case_rec, arm_specs, timings, arm_errs, slot_bytes, ring_size)


def execute_w10_case(
    case_rec: Mapping[str, Any],
    harness: RotatingTimingHarness,
    nlib: NativeKernelLib,
) -> Dict[str, Any]:
    cid = str(case_rec["case_id"])
    op = case_rec["operator_spec"]
    p = op["params"]
    m = int(p["M"])
    n = int(p["N"])
    k = int(p["K"])
    stream_ptr = torch.cuda.current_stream().cuda_stream

    if op["family"] == "contraction":
        # Dense FP16 baseline (M in {1, 2, 128})
        gen = torch.Generator(device="cuda").manual_seed(101000 + hash(cid) % 10000)
        a0 = (torch.randn((m, k), generator=gen, device="cuda", dtype=torch.float32) * 0.1).to(torch.float16).contiguous()
        b0 = (torch.randn((n, k), generator=gen, device="cuda", dtype=torch.float32) * 0.1).to(torch.float16).contiguous()
        c_ref = torch.matmul(a0.float(), b0.float().t())

        part_scratch = torch.empty((4, m, n), device="cuda", dtype=torch.float32)
        if m <= 2:
            arm_specs = [
                ("dense_fp16_simt_sk1", "contraction_simt", 1, False),
                ("dense_fp16_mcblas", "contraction_matrix_staged", 1, True),
            ]
        else:
            arm_specs = [
                ("dense_fp16_mcblas", str(case_rec["selected_strategy_family"]), 1, True),
            ]

        arm_errs: Dict[str, Dict[str, Any]] = {}
        for arm_key, _sf, sk, use_blas in arm_specs:
            c_test = torch.empty((m, n), device="cuda", dtype=torch.float16)
            if not use_blas:
                nlib.lib.launch_w10_dense_skinny(
                    sk, a0.data_ptr(), b0.data_ptr(), part_scratch.data_ptr(), c_test.data_ptr(), m, n, k, stream_ptr
                )
            else:
                torch.matmul(a0, b0.t(), out=c_test)
            torch.cuda.synchronize()
            err = (c_test.float() - c_ref).abs().max().item()
            ok = bool(math.isfinite(err) and err <= 0.05)
            if not ok:
                raise AssertionError(f"W10 dense correctness failed on {cid} arm {arm_key}: err={err}")
            arm_errs[arm_key] = {"max_abs_err": float(err), "verified": ok}

        slot_bytes = a0.nbytes + b0.nbytes + (m * n * 2)
        ring_size = compute_ring_size(slot_bytes, max_slots=8)
        a_ring = [a0.clone() for _ in range(ring_size)]
        b_ring = [b0.clone() for _ in range(ring_size)]
        c_ring = [torch.empty((m, n), device="cuda", dtype=torch.float16) for _ in range(ring_size)]

        bench_fns: Dict[str, Callable[[int], None]] = {}
        for arm_key, _sf, sk, use_blas in arm_specs:
            if not use_blas:
                bench_fns[arm_key] = (
                    lambda slot, s_k=sk: nlib.lib.launch_w10_dense_skinny(
                        s_k, a_ring[slot].data_ptr(), b_ring[slot].data_ptr(),
                        part_scratch.data_ptr(), c_ring[slot].data_ptr(), m, n, k, stream_ptr
                    )
                )
            else:
                bench_fns[arm_key] = (lambda slot: torch.matmul(a_ring[slot], b_ring[slot].t(), out=c_ring[slot]))

        timings = harness.benchmark_arms(bench_fns, ring_size=ring_size, batch_b=16)
        return _assemble_case_measurement(case_rec, arm_specs, timings, arm_errs, slot_bytes, ring_size)

    # W4A16 Group-Quantized GEMM
    act_dt_str = str(p["activation_dtype"])
    is_bf16 = 1 if act_dt_str == "bf16" else 0
    act_dtype = torch.bfloat16 if is_bf16 else torch.float16
    gs = int(p["group_size"])
    has_zp = 1 if bool(p["has_zero_point"]) else 0
    num_groups = k // gs

    gen = torch.Generator(device="cuda").manual_seed(101050 + hash(cid) % 10000)
    a0 = (torch.randn((m, k), generator=gen, device="cuda", dtype=torch.float32) * 0.12).to(act_dtype).contiguous()
    w_pack0 = torch.randint(0, 2**31 - 1, (n, k // 8), generator=gen, device="cuda", dtype=torch.int32).contiguous()
    sc0 = ((torch.rand((n, num_groups), generator=gen, device="cuda", dtype=torch.float32) * 0.02 + 0.005)).to(act_dtype).contiguous()
    zp_pack0 = (
        torch.randint(0, 2**31 - 1, (n, num_groups // 8), generator=gen, device="cuda", dtype=torch.int32).contiguous()
        if has_zp
        else None
    )
    zp_ptr0 = zp_pack0.data_ptr() if zp_pack0 is not None else 0

    c_ref = ref_w10_w4a16_gemm(a0, w_pack0, sc0, zp_pack0, gs)

    sel_pid = str(case_rec["selected_plan_id"])
    pin_pred = case_rec.get("pinned_alternative_prediction")
    part_scratch = torch.empty((4, m, n), device="cuda", dtype=torch.float32)

    arm_specs_w4: List[Tuple[str, str, int, int, bool]] = []  # (key, sf, is_wide, sk, is_mma)
    if m <= 16:
        sk_simt = 4 if (m == 1 or "_sk4_" in sel_pid) else 1
        arm_specs_w4.append((f"w4a16_simt_sk{sk_simt}", "w4a16_simt_vfma", 0, sk_simt, False))
        if m == 16:
            if pin_pred is not None and "_narrow_sk1_" in pin_pred["plan_id"]:
                arm_specs_w4.append(("w4a16_mma_narrow_sk1", "w4a16_staged_mma", 0, 1, True))
            arm_specs_w4.append(("w4a16_mma_wide_sk4", "w4a16_staged_mma", 1, 4, True))
    else:
        arm_specs_w4.append(("w4a16_mma_wide_sk1", "w4a16_staged_mma", 1, 1, True))
        arm_specs_w4.append(("w4a16_mma_narrow_sk1", "w4a16_staged_mma", 0, 1, True))

    arm_errs = {}
    for arm_key, _sf, is_wide, sk, is_mma in arm_specs_w4:
        c_test = torch.empty((m, n), device="cuda", dtype=act_dtype)
        if not is_mma:
            nlib.lib.launch_w10_w4a16_simt(
                is_bf16, gs, has_zp, sk,
                a0.data_ptr(), w_pack0.data_ptr(), sc0.data_ptr(), zp_ptr0,
                part_scratch.data_ptr(), c_test.data_ptr(), m, n, k, stream_ptr,
            )
        else:
            nlib.lib.launch_w10_w4a16_mma(
                is_bf16, gs, has_zp, is_wide, sk,
                a0.data_ptr(), w_pack0.data_ptr(), sc0.data_ptr(), zp_ptr0,
                part_scratch.data_ptr(), c_test.data_ptr(), m, n, k, stream_ptr,
            )
        torch.cuda.synchronize()
        err = (c_test.float() - c_ref).abs().max().item()
        ref_mag = max(1.0, float(c_ref.abs().max().item()))
        tol = max(0.25, 0.025 * ref_mag) if is_bf16 else max(0.08, 0.008 * ref_mag)
        ok = bool(math.isfinite(err) and err <= tol)
        if not ok:
            raise AssertionError(f"W10 W4A16 correctness failed on {cid} arm {arm_key}: err={err}")
        arm_errs[arm_key] = {"max_abs_err": float(err), "verified": ok}

    slot_bytes = a0.nbytes + w_pack0.nbytes + sc0.nbytes + (zp_pack0.nbytes if zp_pack0 is not None else 0) + (m * n * 2)
    ring_size = compute_ring_size(slot_bytes, max_slots=12)
    a_ring = [a0.clone() for _ in range(ring_size)]
    w_ring = [w_pack0.clone() for _ in range(ring_size)]
    sc_ring = [sc0.clone() for _ in range(ring_size)]
    zp_ring = [zp_pack0.clone() for _ in range(ring_size)] if zp_pack0 is not None else None
    c_ring = [torch.empty((m, n), device="cuda", dtype=act_dtype) for _ in range(ring_size)]

    bench_fns = {}
    for arm_key, _sf, is_wide, sk, is_mma in arm_specs_w4:
        if not is_mma:
            bench_fns[arm_key] = (
                lambda slot, s_k=sk: nlib.lib.launch_w10_w4a16_simt(
                    is_bf16, gs, has_zp, s_k,
                    a_ring[slot].data_ptr(), w_ring[slot].data_ptr(), sc_ring[slot].data_ptr(),
                    zp_ring[slot].data_ptr() if zp_ring is not None else 0,
                    part_scratch.data_ptr(), c_ring[slot].data_ptr(), m, n, k, stream_ptr,
                )
            )
        else:
            bench_fns[arm_key] = (
                lambda slot, iw=is_wide, s_k=sk: nlib.lib.launch_w10_w4a16_mma(
                    is_bf16, gs, has_zp, iw, s_k,
                    a_ring[slot].data_ptr(), w_ring[slot].data_ptr(), sc_ring[slot].data_ptr(),
                    zp_ring[slot].data_ptr() if zp_ring is not None else 0,
                    part_scratch.data_ptr(), c_ring[slot].data_ptr(), m, n, k, stream_ptr,
                )
            )

    timings = harness.benchmark_arms(bench_fns, ring_size=ring_size, batch_b=16)
    meta_specs = [(k_a, sf_a, sk_a, im_a) for k_a, sf_a, _iw, sk_a, im_a in arm_specs_w4]
    return _assemble_case_measurement(case_rec, meta_specs, timings, arm_errs, slot_bytes, ring_size)


def _match_arm_for_plan(
    arm_specs: Sequence[Tuple[str, str, Any, Any]],
    timings: Mapping[str, Mapping[str, Any]],
    plan_id: Optional[str],
    strategy_family: Optional[str],
) -> str:
    if plan_id:
        # Exact chunk/narrow/wide/strategy substring matching first
        for arm_key, sf, meta_param, _flag in arm_specs:
            if sf == strategy_family:
                if f"_c{meta_param}" in plan_id and f"_c{meta_param}" in arm_key:
                    return arm_key
                if "_narrow_" in plan_id and "_narrow_" in arm_key:
                    return arm_key
                if "_wide_" in plan_id and "_wide_" in arm_key:
                    return arm_key
    if strategy_family:
        cands = [arm_key for arm_key, sf, _, _ in arm_specs if sf == strategy_family]
        if cands:
            return min(cands, key=lambda k: float(timings[k]["T_body_us"]))
    return min(timings.keys(), key=lambda k: float(timings[k]["T_body_us"]))


def _assemble_case_measurement(
    case_rec: Mapping[str, Any],
    arm_specs: Sequence[Tuple[str, str, Any, Any]],
    timings: Mapping[str, Mapping[str, Any]],
    arm_errs: Mapping[str, Mapping[str, Any]],
    slot_bytes: int,
    ring_size: int,
) -> Dict[str, Any]:
    arms_payload: Dict[str, Any] = {}
    for arm_key, sf, meta_p, _flag in arm_specs:
        arms_payload[arm_key] = {
            "strategy_family": sf,
            "schedule_param": meta_p,
            **timings[arm_key],
            **arm_errs[arm_key],
        }

    oracle_best_arm = min(arms_payload.keys(), key=lambda k: float(arms_payload[k]["T_body_us"]))
    model_sel_arm = _match_arm_for_plan(
        arm_specs, timings, case_rec.get("selected_plan_id"), case_rec.get("selected_strategy_family")
    )

    pin_pred = case_rec.get("pinned_alternative_prediction")
    pinned_arm: Optional[str] = None
    if pin_pred is not None:
        pinned_arm = _match_arm_for_plan(
            arm_specs, timings, pin_pred.get("plan_id"), pin_pred.get("strategy_family")
        )

    max_err_all = max(float(v["max_abs_err"]) for v in arm_errs.values())
    all_verified = all(bool(v["verified"]) for v in arm_errs.values())

    oracle_body = float(arms_payload[oracle_best_arm]["T_body_us"])
    oracle_full = float(arms_payload[oracle_best_arm]["T_full_us"])
    model_sel_body = float(arms_payload[model_sel_arm]["T_body_us"])
    model_sel_full = float(arms_payload[model_sel_arm]["T_full_us"])
    regret_pct = 100.0 * max(0.0, model_sel_body - oracle_body) / oracle_body

    return {
        "witness_id": str(case_rec["witness_id"]),
        "case_id": str(case_rec["case_id"]),
        "execution_mode": str(case_rec["witness_kind"]["execution_mode"]),
        "frozen_support_status": str(case_rec["support_status"]),
        "live_support_status": "supported",
        "verified": all_verified,
        "max_abs_err": max_err_all,
        "slot_footprint_bytes": int(slot_bytes),
        "ring_size": int(ring_size),
        "ring_total_bytes": int(slot_bytes * ring_size),
        "frozen_selected_plan_id": case_rec.get("selected_plan_id"),
        "frozen_selected_strategy_family": case_rec.get("selected_strategy_family"),
        "frozen_T_body_us": case_rec.get("T_hw_attainable_body_us"),
        "frozen_T_full_us": case_rec.get("T_hw_attainable_full_us"),
        "frozen_pinned_plan_id": pin_pred["plan_id"] if pin_pred is not None else None,
        "frozen_pinned_T_body_us": pin_pred["predicted_body_us"] if pin_pred is not None else None,
        "frozen_pinned_T_full_us": pin_pred["predicted_full_us"] if pin_pred is not None else None,
        "live_oracle_best_arm": oracle_best_arm,
        "live_oracle_best_strategy_family": arms_payload[oracle_best_arm]["strategy_family"],
        "live_oracle_best_T_body_us": oracle_body,
        "live_oracle_best_T_full_us": oracle_full,
        "live_model_selected_arm": model_sel_arm,
        "live_model_selected_T_body_us": model_sel_body,
        "live_model_selected_T_full_us": model_sel_full,
        "selection_regret_body_pct": regret_pct,
        "live_pinned_arm": pinned_arm,
        "live_pinned_T_body_us": float(arms_payload[pinned_arm]["T_body_us"]) if pinned_arm is not None else None,
        "live_pinned_T_full_us": float(arms_payload[pinned_arm]["T_full_us"]) if pinned_arm is not None else None,
        "arms": arms_payload,
    }


# ============================================================================
# Independent Scorecard Computation (Astra Gate #2.5 §§6.3 & 8)
# ============================================================================
def _ape_stats(apes: Sequence[float]) -> Dict[str, Any]:
    if not apes:
        return {"count": 0, "median_ape_pct": None, "p90_ape_pct": None, "mean_ape_pct": None, "max_ape_pct": None}
    return {
        "count": len(apes),
        "median_ape_pct": percentile_linear(apes, 50.0),
        "p90_ape_pct": percentile_linear(apes, 90.0),
        "mean_ape_pct": sum(apes) / float(len(apes)),
        "max_ape_pct": max(apes),
    }


def _regret_stats(regrets: Sequence[float]) -> Dict[str, Any]:
    if not regrets:
        return {"count": 0, "zero_regret_count": 0, "median_regret_pct": None, "p90_regret_pct": None, "max_regret_pct": None}
    return {
        "count": len(regrets),
        "zero_regret_count": sum(1 for r in regrets if r <= 1e-9),
        "median_regret_pct": percentile_linear(regrets, 50.0),
        "p90_regret_pct": percentile_linear(regrets, 90.0),
        "mean_regret_pct": sum(regrets) / float(len(regrets)),
        "max_regret_pct": max(regrets),
    }


def _resolve_live_arm_for_selector(meas: Mapping[str, Any], selector: Optional[str]) -> Tuple[float, str]:
    if selector is None:
        return float(meas["live_oracle_best_T_body_us"]), str(meas["live_oracle_best_arm"])
    if meas.get("live_pinned_arm") is not None and meas.get("frozen_pinned_plan_id") and selector in str(meas["frozen_pinned_plan_id"]):
        arm = str(meas["live_pinned_arm"])
        return float(meas["arms"][arm]["T_body_us"]), arm
    for arm_key, arm_d in meas["arms"].items():
        if selector in arm_key or selector in str(arm_d["strategy_family"]):
            return float(arm_d["T_body_us"]), arm_key
    raise KeyError(f"Could not resolve live arm for selector {selector!r} on case {meas['case_id']}")


def build_scorecard(
    frozen_payload: Mapping[str, Any],
    measurements: Sequence[Mapping[str, Any]],
    frozen_sha_before: str,
) -> Dict[str, Any]:
    frozen_by_id = {str(c["case_id"]): c for c in frozen_payload["cases"] if c["witness_id"] in TARGET_WITNESS_IDS}
    meas_by_id = {str(m["case_id"]): m for m in measurements}

    per_witness_scores: Dict[str, Any] = {}
    pooled_blind_free_body: List[float] = []
    pooled_blind_free_full: List[float] = []
    pooled_blind_all56_body: List[float] = []
    pooled_blind_all56_full: List[float] = []
    pooled_blind_modelsel_body: List[float] = []
    pooled_pinned_body: List[float] = []
    pooled_pinned_full: List[float] = []
    pooled_all_arms_body: List[float] = []
    pooled_all_arms_full: List[float] = []
    pooled_regrets: List[float] = []
    per_case_diagnostics: List[Dict[str, Any]] = []

    for wid in TARGET_WITNESS_IDS:
        w_meas = [m for m in measurements if m["witness_id"] == wid]
        w_blind_free_b: List[float] = []
        w_blind_free_f: List[float] = []
        w_blind_all_b: List[float] = []
        w_blind_all_f: List[float] = []
        w_blind_ms_b: List[float] = []
        w_pin_b: List[float] = []
        w_pin_f: List[float] = []
        w_arms_b: List[float] = []
        w_arms_f: List[float] = []
        w_regrets: List[float] = []

        for m in w_meas:
            cid = str(m["case_id"])
            frec = frozen_by_id[cid]
            if m["live_support_status"] == "unsupported":
                per_case_diagnostics.append(
                    {
                        "witness_id": wid,
                        "case_id": cid,
                        "execution_mode": m["execution_mode"],
                        "frozen_support_status": frec["support_status"],
                        "live_support_status": "unsupported",
                        "capability_gate_verified": bool(m.get("capability_gate_verified", False)),
                    }
                )
                continue

            pred_b = float(frec["T_hw_attainable_body_us"])
            pred_f = float(frec["T_hw_attainable_full_us"])
            live_b = float(m["live_oracle_best_T_body_us"])
            live_f = float(m["live_oracle_best_T_full_us"])
            live_ms_b = float(m["live_model_selected_T_body_us"])

            ape_b = 100.0 * abs(pred_b - live_b) / live_b
            ape_f = 100.0 * abs(pred_f - live_f) / live_f
            ape_ms_b = 100.0 * abs(pred_b - live_ms_b) / live_ms_b

            w_blind_all_b.append(ape_b)
            w_blind_all_f.append(ape_f)
            w_blind_ms_b.append(ape_ms_b)
            pooled_blind_all56_body.append(ape_b)
            pooled_blind_all56_full.append(ape_f)
            pooled_blind_modelsel_body.append(ape_ms_b)

            if m["execution_mode"] == "free_strategy_selection":
                w_blind_free_b.append(ape_b)
                w_blind_free_f.append(ape_f)
                pooled_blind_free_body.append(ape_b)
                pooled_blind_free_full.append(ape_f)

            reg = float(m["selection_regret_body_pct"])
            w_regrets.append(reg)
            pooled_regrets.append(reg)

            pin_ape_b: Optional[float] = None
            pin_ape_f: Optional[float] = None
            if frec.get("pinned_alternative_prediction") is not None and m.get("live_pinned_T_body_us") is not None:
                p_pred_b = float(frec["pinned_alternative_prediction"]["predicted_body_us"])
                p_pred_f = float(frec["pinned_alternative_prediction"]["predicted_full_us"])
                p_live_b = float(m["live_pinned_T_body_us"])
                p_live_f = float(m["live_pinned_T_full_us"])
                pin_ape_b = 100.0 * abs(p_pred_b - p_live_b) / p_live_b
                pin_ape_f = 100.0 * abs(p_pred_f - p_live_f) / p_live_f
                w_pin_b.append(pin_ape_b)
                w_pin_f.append(pin_ape_f)
                pooled_pinned_body.append(pin_ape_b)
                pooled_pinned_full.append(pin_ape_f)

            # Strategy-family fixed-schedule diagnostic across all evaluated arms matching best_by_strategy_family
            best_sf = frec.get("best_by_strategy_family", {})
            for arm_key, arm_d in m["arms"].items():
                sf = str(arm_d["strategy_family"])
                # If this arm matches pinned_alternative_prediction directly, use pinned prediction; else best_by_strategy_family
                if (
                    frec.get("pinned_alternative_prediction") is not None
                    and arm_key == m.get("live_pinned_arm")
                ):
                    sf_pred_b = float(frec["pinned_alternative_prediction"]["predicted_body_us"])
                    sf_pred_f = float(frec["pinned_alternative_prediction"]["predicted_full_us"])
                elif sf in best_sf:
                    sf_pred_b = float(best_sf[sf]["predicted_body_us"])
                    sf_pred_f = float(best_sf[sf]["predicted_full_us"])
                else:
                    continue
                a_b = 100.0 * abs(sf_pred_b - float(arm_d["T_body_us"])) / float(arm_d["T_body_us"])
                a_f = 100.0 * abs(sf_pred_f - float(arm_d["T_full_us"])) / float(arm_d["T_full_us"])
                w_arms_b.append(a_b)
                w_arms_f.append(a_f)
                pooled_all_arms_body.append(a_b)
                pooled_all_arms_full.append(a_f)

            per_case_diagnostics.append(
                {
                    "witness_id": wid,
                    "case_id": cid,
                    "execution_mode": m["execution_mode"],
                    "verified": m["verified"],
                    "max_abs_err": m["max_abs_err"],
                    "frozen_T_body_us": pred_b,
                    "live_oracle_best_T_body_us": live_b,
                    "live_model_selected_T_body_us": live_ms_b,
                    "blind_ape_body_pct": ape_b,
                    "blind_ape_full_pct": ape_f,
                    "pinned_ape_body_pct": pin_ape_b,
                    "pinned_ape_full_pct": pin_ape_f,
                    "selection_regret_body_pct": reg,
                }
            )

        per_witness_scores[wid] = {
            "total_conditions": len(w_meas),
            "supported_verified_count": sum(1 for m in w_meas if m["live_support_status"] == "supported" and m["verified"]),
            "unsupported_capability_verified_count": sum(
                1 for m in w_meas if m["live_support_status"] == "unsupported" and m.get("capability_gate_verified")
            ),
            "blind_free_selection_T_body": _ape_stats(w_blind_free_b),
            "blind_free_selection_T_full": _ape_stats(w_blind_free_f),
            "blind_all_supported_T_body": _ape_stats(w_blind_all_b),
            "blind_all_supported_T_full": _ape_stats(w_blind_all_f),
            "blind_model_selected_arm_T_body": _ape_stats(w_blind_ms_b),
            "fixed_schedule_pinned_T_body": _ape_stats(w_pin_b),
            "fixed_schedule_pinned_T_full": _ape_stats(w_pin_f),
            "fixed_schedule_all_strategy_arms_T_body": _ape_stats(w_arms_b),
            "fixed_schedule_all_strategy_arms_T_full": _ape_stats(w_arms_f),
            "selection_regret_T_body": _regret_stats(w_regrets),
        }

    # Evaluate all 15 frozen W06-W10 InterventionPairs on live silicon
    w06_w10_pairs = [p for p in frozen_payload["intervention_pairs"] if p["witness_id"] in TARGET_WITNESS_IDS]
    live_pair_evals: List[Dict[str, Any]] = []
    for pair in w06_w10_pairs:
        b_meas = meas_by_id[str(pair["baseline_case_id"])]
        i_meas = meas_by_id[str(pair["intervention_case_id"])]

        if pair["metric"] == "support_status":
            b_st = str(b_meas["live_support_status"])
            i_st = str(i_meas["live_support_status"])
            passed = (
                pair["expected_direction"] == "unsupported_to_supported"
                and b_st == "unsupported"
                and i_st == "supported"
                and i_meas["live_oracle_best_T_body_us"] is not None
                and float(i_meas["live_oracle_best_T_body_us"]) > 0.0
            )
            live_pair_evals.append(
                {
                    "pair_id": pair["pair_id"],
                    "witness_id": pair["witness_id"],
                    "metric": pair["metric"],
                    "expected_direction": pair["expected_direction"],
                    "frozen_direction_verified": pair["direction_verified"],
                    "live_baseline_status": b_st,
                    "live_intervention_status": i_st,
                    "live_direction_realized": f"{b_st}_to_{i_st}",
                    "live_direction_verified": passed,
                }
            )
        else:
            b_us, b_arm = _resolve_live_arm_for_selector(b_meas, pair.get("baseline_plan_selector"))
            i_us, i_arm = _resolve_live_arm_for_selector(i_meas, pair.get("intervention_plan_selector"))
            realized_dir = "decrease" if i_us < b_us else ("increase" if i_us > b_us else "equal")
            live_eff_pct = 100.0 * abs(i_us - b_us) / b_us
            min_eff = float(pair.get("min_effect_pct", 10.0))
            passed = (realized_dir == pair["expected_direction"]) and (live_eff_pct > min_eff)
            live_pair_evals.append(
                {
                    "pair_id": pair["pair_id"],
                    "witness_id": pair["witness_id"],
                    "metric": pair["metric"],
                    "expected_direction": pair["expected_direction"],
                    "min_effect_pct": min_eff,
                    "frozen_baseline_us": pair["baseline_value_us"],
                    "frozen_intervention_us": pair["intervention_value_us"],
                    "frozen_effect_pct": pair.get("predicted_effect_pct"),
                    "live_baseline_arm": b_arm,
                    "live_intervention_arm": i_arm,
                    "live_baseline_us": b_us,
                    "live_intervention_us": i_us,
                    "live_speedup_baseline_over_intervention": b_us / i_us,
                    "live_effect_pct": live_eff_pct,
                    "live_direction_realized": realized_dir,
                    "live_direction_verified": passed,
                }
            )

    for wid in TARGET_WITNESS_IDS:
        wp = [p for p in live_pair_evals if p["witness_id"] == wid]
        per_witness_scores[wid]["intervention_direction_accuracy"] = {
            "passed": sum(1 for p in wp if p["live_direction_verified"]),
            "total": len(wp),
            "accuracy_pct": 100.0 * sum(1 for p in wp if p["live_direction_verified"]) / float(max(1, len(wp))),
        }

    total_supp_verified = sum(per_witness_scores[w]["supported_verified_count"] for w in TARGET_WITNESS_IDS)
    total_unsup_verified = sum(per_witness_scores[w]["unsupported_capability_verified_count"] for w in TARGET_WITNESS_IDS)
    pairs_passed = sum(1 for p in live_pair_evals if p["live_direction_verified"])

    return {
        "schema_version": "1.0",
        "artifact_kind": "phase3_wave3c2_live_single_gpu_w06_w10_scorecard",
        "gate_reference": "Astra Gate #2.5 §§6.3 & 8",
        "sealed_prospective_integrity": {
            "frozen_predictions_path": FROZEN_PREDICTIONS_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "expected_sha256": EXPECTED_FROZEN_SHA256,
            "verified_sha256_before_run": frozen_sha_before,
            "zero_exclusions": len(measurements) == 60,
        },
        "pooled_summary": {
            "total_conditions": len(measurements),
            "supported_conditions_verified": f"{total_supp_verified}/56",
            "unsupported_capability_checks_verified": f"{total_unsup_verified}/4",
            "blind_free_selection_T_body": _ape_stats(pooled_blind_free_body),
            "blind_free_selection_T_full": _ape_stats(pooled_blind_free_full),
            "blind_all_56_supported_T_body": _ape_stats(pooled_blind_all56_body),
            "blind_all_56_supported_T_full": _ape_stats(pooled_blind_all56_full),
            "blind_model_selected_arm_T_body": _ape_stats(pooled_blind_modelsel_body),
            "fixed_schedule_pinned_T_body": _ape_stats(pooled_pinned_body),
            "fixed_schedule_pinned_T_full": _ape_stats(pooled_pinned_full),
            "fixed_schedule_all_strategy_arms_T_body": _ape_stats(pooled_all_arms_body),
            "fixed_schedule_all_strategy_arms_T_full": _ape_stats(pooled_all_arms_full),
            "selection_regret_T_body": _regret_stats(pooled_regrets),
            "intervention_direction_accuracy": {
                "passed": pairs_passed,
                "total": len(live_pair_evals),
                "accuracy_pct": 100.0 * pairs_passed / float(max(1, len(live_pair_evals))),
            },
        },
        "per_witness": per_witness_scores,
        "intervention_pairs": live_pair_evals,
        "per_case_diagnostics": per_case_diagnostics,
    }


def main() -> None:
    t_wall_start = time.time()
    sha_before = assert_frozen_predictions_intact("PRE-RUN")

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected exactly 1 visible GPU (physical GPU 2), got {torch.cuda.device_count()}")
    props = torch.cuda.get_device_properties(0)
    telem_start = query_gpu2_telemetry()
    print(f"[Wave 3C-2] Sealed frozen JSON SHA-256 verified: {sha_before}")
    print(f"[Wave 3C-2] Physical GPU 2 isolated: {props.name} (pci_bus_id={props.pci_bus_id}, L2={props.L2_cache_size} B, CUs={props.multi_processor_count})")

    nlib = build_and_introspect_native_kernels(BUILD_DIR)
    occ_api = nlib.query_occupancy_api()
    fp8_cap_check = verify_native_fp8_mma_unsupported_live(BUILD_DIR)
    print(
        f"[Wave 3C-2] Compiled {nlib.asm_metadata['compiled_kernel_count']} C++ kernels "
        f"(total_spills={nlib.asm_metadata['total_spill_ops']}); native_fp8_mma_supported={fp8_cap_check['native_fp8_mma_supported']}"
    )

    frozen_payload = json.loads(FROZEN_PREDICTIONS_PATH.read_text(encoding="utf-8"))
    w06_w10_cases = [c for c in frozen_payload["cases"] if c["witness_id"] in TARGET_WITNESS_IDS]
    if len(w06_w10_cases) != 60:
        raise RuntimeError(f"Expected 60 W06-W10 conditions, found {len(w06_w10_cases)}")

    harness = RotatingTimingHarness(blocks=3, reps=5, warmup=5)
    triton_meta_registry: Dict[str, Dict[str, Any]] = {}
    measurements: List[Dict[str, Any]] = []

    for idx, case_rec in enumerate(w06_w10_cases, start=1):
        wid = str(case_rec["witness_id"])
        cid = str(case_rec["case_id"])
        if wid == "W06":
            m = execute_w06_case(case_rec, harness, nlib)
        elif wid == "W07":
            m = execute_w07_case(case_rec, harness, nlib)
        elif wid == "W08":
            m = execute_w08_case(case_rec, harness, nlib)
        elif wid == "W09":
            m = execute_w09_case(case_rec, harness, nlib, fp8_cap_check)
        elif wid == "W10":
            m = execute_w10_case(case_rec, harness, nlib)
        else:
            raise ValueError(f"Unexpected witness_id {wid}")

        measurements.append(m)
        torch.cuda.empty_cache()

        if m["live_support_status"] == "unsupported":
            print(f"[{idx:02d}/60] {wid} {cid}: UNSUPPORTED capability gate verified (native_fp8_mma=False)")
        else:
            print(
                f"[{idx:02d}/60] {wid} {cid}: verified={m['verified']} err={m['max_abs_err']:.4f} "
                f"pred={m['frozen_T_body_us']:.1f} us | live_best={m['live_oracle_best_T_body_us']:.1f} us ({m['live_oracle_best_arm']}) "
                f"| pin={m['live_pinned_T_body_us']}"
            )

    telem_end = query_gpu2_telemetry()
    wall_s = time.time() - t_wall_start

    live_bundle = {
        "schema_version": "1.0",
        "artifact_kind": "phase3_wave3c2_live_single_gpu_w06_w10_measurements",
        "gate_reference": "Astra Gate #2.5 §§6.3 & 8",
        "hardware_isolation": {
            "MACA_VISIBLE_DEVICES": os.environ.get("MACA_VISIBLE_DEVICES"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "physical_gpu_index": 2,
            "device_name": props.name,
            "device_uuid": str(props.uuid),
            "pci_bus_id": int(props.pci_bus_id),
            "multi_processor_count": int(props.multi_processor_count),
            "l2_cache_bytes": int(props.L2_cache_size),
            "telemetry_start": telem_start,
            "telemetry_end": telem_end,
        },
        "measurement_protocol": {
            "cache_protocol": "rotate_all",
            "min_ring_footprint_bytes": MIN_RING_BYTES,
            "explicit_l2_flush_bytes": int(harness.l2_flush_buf.nbytes),
            "randomized_blocks": harness.blocks,
            "reps_per_block": harness.reps,
            "warmup_launches": harness.warmup,
            "wall_clock_duration_s": wall_s,
        },
        "compiler_and_occupancy_metadata": {
            "maca_cpp_kernels": nlib.asm_metadata,
            "maca_occupancy_api": occ_api,
            "triton_kernels": triton_meta_registry,
            "triton_source_sha256": sha256_file(TRITON_SOURCE_PATH),
            "native_fp8_mma_capability_check": fp8_cap_check,
        },
        "measurements": measurements,
    }
    LIVE_MEASUREMENTS_OUT.write_text(json.dumps(live_bundle, indent=2) + "\n", encoding="utf-8")

    scorecard = build_scorecard(frozen_payload, measurements, sha_before)
    sha_after = assert_frozen_predictions_intact("POST-SCORING")
    scorecard["sealed_prospective_integrity"]["verified_sha256_after_scoring"] = sha_after
    SCORECARD_OUT.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")

    ps = scorecard["pooled_summary"]
    print("\n=== Phase 3 Wave 3C-2 (W06-W10) Complete ===")
    print(f"Post-scoring frozen JSON SHA-256 : {sha_after} (MATCH)")
    print(f"Supported verified               : {ps['supported_conditions_verified']}")
    print(f"Unsupported capability verified  : {ps['unsupported_capability_checks_verified']}")
    print(
        f"Pooled Blind Free T_body APE     : median={ps['blind_free_selection_T_body']['median_ape_pct']:.2f}%, "
        f"p90={ps['blind_free_selection_T_body']['p90_ape_pct']:.2f}%"
    )
    print(
        f"Pooled Fixed Pinned T_body APE   : median={ps['fixed_schedule_pinned_T_body']['median_ape_pct']:.2f}%, "
        f"p90={ps['fixed_schedule_pinned_T_body']['p90_ape_pct']:.2f}%"
    )
    print(
        f"Pooled All-Arms Fixed T_body APE : median={ps['fixed_schedule_all_strategy_arms_T_body']['median_ape_pct']:.2f}%, "
        f"p90={ps['fixed_schedule_all_strategy_arms_T_body']['p90_ape_pct']:.2f}%"
    )
    print(
        f"Intervention Direction Accuracy  : {ps['intervention_direction_accuracy']['passed']}/"
        f"{ps['intervention_direction_accuracy']['total']} "
        f"({ps['intervention_direction_accuracy']['accuracy_pct']:.1f}%)"
    )


if __name__ == "__main__":
    main()
