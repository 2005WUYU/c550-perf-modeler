"""Compile and execute Phase 1 Wave 2 Probes P2 & P4 (Fields 15–18, 24) on GPU 1.

Owned probes:
  - p20_arithmetic.cu  -> Fields 15 (`instruction_latency`) & 16 (`instruction_rate`)
  - p21_matrix_mix.cu  -> Fields 17 (`matrix_modes`) & 18 (`coissue_envelope`)
  - p40_staging.cu     -> Field 24 (`staged_transfer_modes`)

Compiles into `gpu_perf_sim/build/phase1_p2_p4/`, runs strictly with `MACA_VISIBLE_DEVICES=1`,
verifies xcore1000 `.s` assembly metadata (0 spills, expected ISA mnemonics, matched residency),
verifies `SentinelSessionMonitor` drift <= 5%, validates against `HardwareProfile` v1.0 schema,
and writes `gpu_perf_sim/build/phase1_capture/part_p2_p4.json`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from gpu_perf_sim.hw_probe.archive import (
    EvidenceArchiveWriter,
    ProbeRecord,
    build_hardware_profile_from_archive,
    verify_archive,
)
from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import (
    DEFAULT_MXCC_PATH,
    XCORE1000_CC1_FLAGS,
    compile_maca_binary,
    compile_xcore1000_assembly,
    get_mxcc_version,
    parse_xcore1000_asm_file,
    sha256_file,
)
from gpu_perf_sim.op_sim.profile import (
    CaptureEnvironment,
    CurvePayload,
    EvidenceValue,
    TargetIdentity,
    validate_hardware_profile,
)


PROBES_DIR = Path(__file__).resolve().parent
SRC_ROOT = PROBES_DIR.parents[2]
PROJECT_ROOT = SRC_ROOT.parent
DEFAULT_BUILD_DIR = PROJECT_ROOT / "build" / "phase1_p2_p4"
DEFAULT_OUT_JSON = PROJECT_ROOT / "build" / "phase1_capture" / "part_p2_p4.json"

PHYSICAL_GPU_ID = 1

_EXPECTED_P20_ISA_PREDICATES: Mapping[str, Tuple[str, ...]] = {
    "fp32_fma": ("fma_f32", "fmka_f32", "fmak_f32"),
    "fp16x2_fma": ("fma_f16", "pk_fma_f16"),
    "bf16_fma": ("fma_f32", "bfe_u32"),
    "bf16_cvt_fp32": ("bfe_u32", "add_u32"),
    "int32_add": ("add_u32", "add_co_u32"),
    "int32_mul": ("mul_u32", "mul_i32"),
    "int32_bit_unpack": ("shr_b32", "and_b32", "xor_b32"),
    "cvt_f16_to_f32": ("cvt_f16tof32",),
    "cvt_bf16_to_f32": ("shl_b32", "and_b32"),
    "sfu_exp2": ("exp_f32",),
    "sfu_rsqrt": ("rsq_f32",),
    "sfu_tanh": ("exp_f32", "rcp_f32"),
}


def _query_mxsmi_telemetry(physical_gpu: int = PHYSICAL_GPU_ID) -> Tuple[List[float], List[float], Dict[str, str]]:
    """Read-only query of XCORE clock (MHz), hotspot temperature (C), and driver/MACA version."""
    clocks: List[float] = []
    temps: List[float] = []
    info: Dict[str, str] = {"driver_version": "", "sdk_version": ""}
    try:
        res = subprocess.run(
            ["mx-smi", "-i", str(physical_gpu), "--show-clock", "--show-temperature"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        txt = res.stdout or ""
        m_clk = re.search(r"XCORE\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*MHz", txt)
        if m_clk:
            clocks.append(float(m_clk.group(1)))
        m_tmp = re.search(r"hotspot\([^)]*\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*C", txt)
        if m_tmp:
            temps.append(float(m_tmp.group(1)))

        res_ver = subprocess.run(
            ["mx-smi", "-i", str(physical_gpu)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        vtxt = res_ver.stdout or ""
        m_drv = re.search(r"Kernel Mode Driver Version:\s*([^\s|]+)", vtxt)
        if m_drv:
            info["driver_version"] = m_drv.group(1).strip()
        m_sdk = re.search(r"MACA Version:\s*([^\s|]+)", vtxt)
        if m_sdk:
            info["sdk_version"] = m_sdk.group(1).strip()
    except OSError:
        pass
    return clocks, temps, info


def _run_probe_with_telemetry(
    bin_path: Path,
    raw_json_out: Path,
    *,
    blocks: int,
    reps: int,
    warmup: int,
    physical_gpu: int = PHYSICAL_GPU_ID,
) -> Tuple[Dict[str, Any], Tuple[float, ...], Tuple[float, ...]]:
    """Run compiled probe binary strictly with `MACA_VISIBLE_DEVICES=<physical_gpu>` and sample read-only telemetry."""
    raw_json_out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["MACA_VISIBLE_DEVICES"] = str(physical_gpu)

    clock_samples: List[float] = []
    temp_samples: List[float] = []
    stop_flag = threading.Event()

    def _sampler() -> None:
        while not stop_flag.is_set():
            c, t, _ = _query_mxsmi_telemetry(physical_gpu)
            clock_samples.extend(c)
            temp_samples.extend(t)
            stop_flag.wait(0.35)

    c0, t0, _ = _query_mxsmi_telemetry(physical_gpu)
    clock_samples.extend(c0)
    temp_samples.extend(t0)

    sampler_thread = threading.Thread(target=_sampler, daemon=True)
    sampler_thread.start()
    try:
        cmd = [
            str(bin_path),
            "--device",
            "0",
            "--blocks",
            str(blocks),
            "--reps",
            str(reps),
            "--warmup",
            str(warmup),
            "--out",
            str(raw_json_out),
        ]
        subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
    finally:
        stop_flag.set()
        sampler_thread.join(timeout=2.0)

    c1, t1, _ = _query_mxsmi_telemetry(physical_gpu)
    clock_samples.extend(c1)
    temp_samples.extend(t1)

    payload = json.loads(raw_json_out.read_text(encoding="utf-8"))
    if not clock_samples:
        rep_khz = float(payload.get("reported_clock_rate_khz", 1600000))
        clock_samples.append(rep_khz * 1e-3)
    if not temp_samples:
        temp_samples.append(0.0)
    return payload, tuple(clock_samples), tuple(temp_samples)


def _verify_fp8_mma_unsupported_on_xcore1000(build_dir: Path) -> Dict[str, Any]:
    """Verify via xcore1000 compiler frontend & SDK headers that no native FP8 MMA builtin exists."""
    probe_cu = build_dir / "fp8_mma_capability_check.cu"
    probe_s = build_dir / "fp8_mma_capability_check.s"
    probe_cu.write_text(
        "#include <mc_runtime.h>\n"
        "using Int2 = int __attribute__((ext_vector_type(2)));\n"
        "using Float4 = float __attribute__((ext_vector_type(4)));\n"
        "__global__ void test_fp8_mma(Float4* out, Int2 a, Int2 b, Float4 c) {\n"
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
    diag_first_line = next(
        (ln.strip() for ln in (res.stderr or "").splitlines() if "error:" in ln),
        (res.stderr or "").strip()[:240],
    )

    emitted_native_fp8_mma = 0
    emitted_emulated_f16_mma = 0
    total_emitted_insts = 0
    if not rejected and probe_s.is_file():
        parsed_fp8 = parse_xcore1000_asm_file(probe_s, kernels_only=True)
        kmeta = _match_asm_kernel(parsed_fp8, "test_fp8_mma")
        hist = kmeta["mnemonic_histogram"]
        total_emitted_insts = int(kmeta["instruction_counts"]["total_instructions"])
        emitted_native_fp8_mma = sum(
            cnt for mn, cnt in hist.items() if mn.startswith("mma_") and "f8" in mn
        )
        emitted_emulated_f16_mma = int(hist.get("mma_16x16x16f16", 0))

    mctlass_maca_mma = Path("/opt/maca/include/mctlass/arch/maca_mma.h")
    header_gated_to_1600 = False
    if mctlass_maca_mma.is_file():
        htxt = mctlass_maca_mma.read_text(encoding="utf-8", errors="ignore")
        header_gated_to_1600 = (
            "__MACA_ARCH__ == 1600" in htxt and "__builtin_mxc_mma_16x16x32f8" in htxt
        )

    no_native_fp8_verified = bool(rejected or (emitted_native_fp8_mma == 0 and emitted_emulated_f16_mma > 0))
    verification_note = (
        f"Compiler rejected builtin ({diag_first_line})"
        if rejected
        else (
            f"xcore1000 backend emitted {emitted_native_fp8_mma} native FP8 MMA instructions and "
            f"lowered builtin to {total_emitted_insts}-instruction software FP8->FP16 emulation "
            f"+ {emitted_emulated_f16_mma}x mma_16x16x16f16"
        )
    )

    return {
        "target_cpu": "xcore1000",
        "tested_builtin": "__builtin_mxc_mma_16x16x32f8",
        "no_native_xcore1000_fp8_mma_verified": no_native_fp8_verified,
        "compiler_rejected_on_xcore1000": rejected,
        "compiler_returncode": res.returncode,
        "compiler_diagnostic": diag_first_line,
        "emitted_native_fp8_mma_count": emitted_native_fp8_mma,
        "emitted_emulated_f16_mma_count": emitted_emulated_f16_mma,
        "emitted_total_instructions": total_emitted_insts,
        "verification_summary": verification_note,
        "mctlass_header_gates_fp8_to_arch_1600": header_gated_to_1600,
        "source_hash": sha256_file(probe_cu),
    }


def _match_asm_kernel(parsed_asm: Mapping[str, Dict[str, Any]], token: str) -> Dict[str, Any]:
    matches = [meta for sym, meta in parsed_asm.items() if token in sym]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected unique xcore1000 kernel matching {token!r}, found {[m['symbol'] for m in matches]}"
        )
    return matches[0]


def _assert_zero_spills(parsed_asm: Mapping[str, Dict[str, Any]], label: str) -> None:
    spilling = [
        f"{sym}: {meta['spills']}"
        for sym, meta in sorted(parsed_asm.items())
        if meta["spills"]["has_spill"]
    ]
    if spilling:
        raise RuntimeError(f"Register spills detected in {label}:\n" + "\n".join(spilling))


def _verify_p20_asm(parsed_p20: Mapping[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    _assert_zero_spills(parsed_p20, "p20_arithmetic.s")
    out: Dict[str, Dict[str, Any]] = {}
    for fam_id, expected_mnemonics in _EXPECTED_P20_ISA_PREDICATES.items():
        lat_meta = _match_asm_kernel(parsed_p20, f"p20_lat_{fam_id}_kernel")
        tp_meta = _match_asm_kernel(parsed_p20, f"p20_tp_{fam_id}_kernel")
        for kind, km in (("lat", lat_meta), ("tp", tp_meta)):
            hist = km["mnemonic_histogram"]
            if not any(hist.get(mn, 0) > 0 for mn in expected_mnemonics):
                raise RuntimeError(
                    f"p20 {fam_id} ({kind}) did not emit any expected mnemonic {expected_mnemonics}; "
                    f"got histogram={hist}"
                )
        out[fam_id] = {"latency_asm": lat_meta, "throughput_asm": tp_meta}
    return out


def _verify_p21_asm(parsed_p21: Mapping[str, Dict[str, Any]]) -> Dict[str, Any]:
    _assert_zero_spills(parsed_p21, "p21_matrix_mix.s")
    mma_suffix_and_mnemonic = {
        "16x16x16_f16": ("f16", "mma_16x16x16f16"),
        "16x16x16_bf16": ("bf16", "mma_16x16x16bf16"),
        "16x16x16_i8": ("i8", "mma_16x16x16i8"),
        "16x16x8_tf32": ("tf32", "mma_16x16x8tf32"),
        "16x16x4_f32": ("f32", "mma_16x16x4f32"),
        "16x16x4_f64": ("f64", "mma_16x16x4f64"),
    }
    mma_asm: Dict[str, Dict[str, Any]] = {}
    for mode_key, (sfx, mnem) in mma_suffix_and_mnemonic.items():
        lat_m = _match_asm_kernel(parsed_p21, f"p21_mma_lat_{sfx}_kernel")
        tp_m = _match_asm_kernel(parsed_p21, f"p21_mma_tp_{sfx}_kernel")
        if lat_m["mnemonic_histogram"].get(mnem, 0) <= 0:
            raise RuntimeError(f"Missing {mnem} in {lat_m['symbol']}")
        if tp_m["mnemonic_histogram"].get(mnem, 0) <= 0:
            raise RuntimeError(f"Missing {mnem} in {tp_m['symbol']}")
        mma_asm[mode_key] = {"latency_asm": lat_m, "throughput_asm": tp_m}

    coissue_asm: Dict[str, Dict[str, Any]] = {}
    ratios = ((1, 4), (1, 2), (1, 1), (2, 1), (4, 1))
    for pair_id in range(5):
        for ra, rb in ratios:
            solo_a = _match_asm_kernel(parsed_p21, f"p21_coissue_kernelILi{pair_id}ELi{ra}ELi0EEE")
            solo_b = _match_asm_kernel(parsed_p21, f"p21_coissue_kernelILi{pair_id}ELi0ELi{rb}EEE")
            mixed = _match_asm_kernel(parsed_p21, f"p21_coissue_kernelILi{pair_id}ELi{ra}ELi{rb}EEE")
            if not (
                solo_a["max_warps_per_peu"] == solo_b["max_warps_per_peu"] == mixed["max_warps_per_peu"]
            ):
                raise RuntimeError(
                    f"Co-issue residency mismatch on pair {pair_id} ratio {ra}:{rb}: "
                    f"A={solo_a['max_warps_per_peu']}, B={solo_b['max_warps_per_peu']}, AB={mixed['max_warps_per_peu']}"
                )
            if pair_id == 4:
                if solo_b["instruction_counts"]["lds"] <= 0 or mixed["instruction_counts"]["lds"] <= 0:
                    raise RuntimeError(f"Pair 4 SMEM_load missing lds instructions at ratio {ra}:{rb}")
                if not (
                    solo_a["bsm_allocated_bytes"]
                    == solo_b["bsm_allocated_bytes"]
                    == mixed["bsm_allocated_bytes"]
                ):
                    raise RuntimeError(f"Pair 4 BSM allocation mismatch at ratio {ra}:{rb}")
            coissue_asm[f"p{pair_id}_{ra}:{rb}"] = {
                "soloA": solo_a,
                "soloB": solo_b,
                "mixedAB": mixed,
            }
    return {"mma_asm": mma_asm, "coissue_asm": coissue_asm}


def _verify_p40_asm(parsed_p40: Mapping[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    _assert_zero_spills(parsed_p40, "p40_staging.s")
    out: Dict[str, Dict[str, Any]] = {}
    for d in (1, 2, 3, 4, 8):
        comp_m = _match_asm_kernel(parsed_p40, f"p40_compute_only_kernelILi{d}EEE")
        sync_cp = _match_asm_kernel(parsed_p40, f"p40_sync_copy_only_kernelILi{d}EEE")
        sync_cb = _match_asm_kernel(parsed_p40, f"p40_sync_combined_kernelILi{d}EEE")
        async_cp = _match_asm_kernel(parsed_p40, f"p40_async_bsm_copy_only_kernelILi{d}EEE")
        async_cb = _match_asm_kernel(parsed_p40, f"p40_async_bsm_combined_kernelILi{d}EEE")

        if sync_cb["instruction_counts"]["mma"] <= 0 or sync_cb["instruction_counts"]["sts"] <= 0:
            raise RuntimeError(f"p40 sync combined D={d} missing mma or sts instructions")
        if async_cb["instruction_counts"]["mma"] <= 0 or async_cb["instruction_counts"]["ldg_bsm"] <= 0:
            raise RuntimeError(f"p40 async_bsm combined D={d} missing mma or ldg_bsm instructions")
        if async_cb["instruction_counts"]["sts"] != 0 or async_cp["instruction_counts"]["sts"] != 0:
            raise RuntimeError(f"p40 async_bsm D={d} unexpectedly emitted sts register-to-shared stores")

        out[f"sync_reg_shared_D{d}"] = {
            "copy_asm": sync_cp,
            "compute_asm": comp_m,
            "combined_asm": sync_cb,
        }
        out[f"async_bsm_128b_D{d}"] = {
            "copy_asm": async_cp,
            "compute_asm": comp_m,
            "combined_asm": async_cb,
        }
    return out


def _compact_asm_summary(meta: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "symbol": meta["symbol"],
        "num_mt_regs": meta["num_mt_regs"],
        "allocated_mt_regs_per_thread": meta["allocated_mt_regs_per_thread"],
        "num_st_regs": meta["num_st_regs"],
        "allocated_st_regs_per_warp": meta["allocated_st_regs_per_warp"],
        "max_warps_per_peu": meta["max_warps_per_peu"],
        "lds_raw_bytes": meta["lds_raw_bytes"],
        "bsm_allocated_bytes": meta["bsm_allocated_bytes"],
        "spills": dict(meta["spills"]),
        "instruction_counts": dict(meta["instruction_counts"]),
    }


def run_capture_p2_p4(
    *,
    build_dir: Path = DEFAULT_BUILD_DIR,
    out_json: Path = DEFAULT_OUT_JSON,
    blocks: int = 3,
    reps: int = 7,
    warmup: int = 3,
    physical_gpu: int = PHYSICAL_GPU_ID,
) -> Dict[str, Any]:
    """Compile and execute P20, P21, and P40 on GPU 1 and emit validated `part_p2_p4.json`."""
    build_dir = build_dir.resolve()
    out_json = out_json.resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # Clean up temporary exploratory scratch files if any exist in build_dir
    for scratch_name in (
        "_isa_check.cu",
        "_isa_check.s",
        "_mma_layout_check.cu",
        "_mma_layout_check",
        "p40_staging_smoke.json",
        "_p40_staging_smoke.json",
    ):
        sp = build_dir / scratch_name
        if sp.is_file():
            sp.unlink()

    compiler_ver = get_mxcc_version()
    _, _, host_smi_info = _query_mxsmi_telemetry(physical_gpu)
    compile_flags = ("-x", "maca", "-std=c++17", "-O3", "-target-cpu", "xcore1000")

    # 1. Compile all 3 probes to .s and executable binaries
    p20_cu = PROBES_DIR / "p20_arithmetic.cu"
    p21_cu = PROBES_DIR / "p21_matrix_mix.cu"
    p40_cu = PROBES_DIR / "p40_staging.cu"

    p20_s = compile_xcore1000_assembly(p20_cu, build_dir / "p20_arithmetic.s", include_dirs=[SRC_ROOT])
    p20_bin = compile_maca_binary(p20_cu, build_dir / "p20_arithmetic", include_dirs=[SRC_ROOT])

    p21_s = compile_xcore1000_assembly(p21_cu, build_dir / "p21_matrix_mix.s", include_dirs=[SRC_ROOT])
    p21_bin = compile_maca_binary(p21_cu, build_dir / "p21_matrix_mix", include_dirs=[SRC_ROOT])

    p40_s = compile_xcore1000_assembly(p40_cu, build_dir / "p40_staging.s", include_dirs=[SRC_ROOT])
    p40_bin = compile_maca_binary(p40_cu, build_dir / "p40_staging", include_dirs=[SRC_ROOT])

    # 2. Parse & strictly audit xcore1000 assembly metadata (0 spills, ISA mnemonics, matched residency)
    parsed_p20 = parse_xcore1000_asm_file(p20_s, kernels_only=True)
    parsed_p21 = parse_xcore1000_asm_file(p21_s, kernels_only=True)
    parsed_p40 = parse_xcore1000_asm_file(p40_s, kernels_only=True)

    p20_asm_map = _verify_p20_asm(parsed_p20)
    p21_asm_map = _verify_p21_asm(parsed_p21)
    p40_asm_map = _verify_p40_asm(parsed_p40)
    fp8_check = _verify_fp8_mma_unsupported_on_xcore1000(build_dir)
    if not fp8_check["no_native_xcore1000_fp8_mma_verified"]:
        raise RuntimeError(f"Unexpected native FP8 MMA emitted on xcore1000: {fp8_check}")

    # 3. Execute all 3 probes on GPU 1 (`MACA_VISIBLE_DEVICES=1`) with SentinelSessionMonitor
    t_start = time.time()
    p20_raw, p20_clocks, p20_temps = _run_probe_with_telemetry(
        p20_bin, build_dir / "p20_arithmetic_raw.json", blocks=blocks, reps=reps, warmup=warmup, physical_gpu=physical_gpu
    )
    p21_raw, p21_clocks, p21_temps = _run_probe_with_telemetry(
        p21_bin, build_dir / "p21_matrix_mix_raw.json", blocks=blocks, reps=reps, warmup=warmup, physical_gpu=physical_gpu
    )
    p40_raw, p40_clocks, p40_temps = _run_probe_with_telemetry(
        p40_bin, build_dir / "p40_staging_raw.json", blocks=blocks, reps=reps, warmup=warmup, physical_gpu=physical_gpu
    )
    elapsed_s = time.time() - t_start

    for pname, praw in (("p20_arithmetic", p20_raw), ("p21_matrix_mix", p21_raw), ("p40_staging", p40_raw)):
        if not praw.get("all_correct", False):
            raise RuntimeError(f"{pname} failed numerical correctness validation")
        if not praw.get("sentinel", {}).get("within_drift_budget", False):
            raise RuntimeError(f"{pname} exceeded 5% SentinelSessionMonitor drift budget: {praw.get('sentinel')}")

    # Cross-probe session sentinel drift verification (<= 5% across entire P2 + P4 capture)
    sentinel_medians = [
        float(p20_raw["sentinel"]["start"]["current_median_us"]),
        float(p20_raw["sentinel"]["mid"]["current_median_us"]),
        float(p20_raw["sentinel"]["end"]["current_median_us"]),
        float(p21_raw["sentinel"]["start"]["current_median_us"]),
        float(p21_raw["sentinel"]["mid"]["current_median_us"]),
        float(p21_raw["sentinel"]["end"]["current_median_us"]),
        float(p40_raw["sentinel"]["start"]["current_median_us"]),
        float(p40_raw["sentinel"]["end"]["current_median_us"]),
    ]
    session_baseline_us = sentinel_medians[0]
    cross_session_max_drift = max(
        abs(v - session_baseline_us) / max(1e-9, session_baseline_us) for v in sentinel_medians
    )
    if cross_session_max_drift > 0.05:
        raise RuntimeError(
            f"Cross-probe SentinelSessionMonitor drift {cross_session_max_drift:.4f} > 0.05: {sentinel_medians}"
        )

    # 4. Build immutable ProbeRecords + Fields 15, 16, 17, 18, 24 EvidenceValues
    p20_src_sha = sha256_file(p20_cu)
    p20_bin_sha = sha256_file(p20_bin)
    p21_src_sha = sha256_file(p21_cu)
    p21_bin_sha = sha256_file(p21_bin)
    p40_src_sha = sha256_file(p40_cu)
    p40_bin_sha = sha256_file(p40_bin)

    probe_records: List[ProbeRecord] = []

    # ---- P20: Fields 15 (`instruction_latency`) & 16 (`instruction_rate`) ----
    inst_latency_val: Dict[str, Any] = {}
    inst_latency_unc: Dict[str, Any] = {}
    inst_latency_eids: List[str] = []

    inst_rate_val: Dict[str, Any] = {}
    inst_rate_unc: Dict[str, Any] = {}
    inst_rate_eids: List[str] = []

    for fam in p20_raw["families"]:
        fid = str(fam["family_id"])
        lat = fam["latency"]
        tp = fam["throughput"]
        lat_asm = p20_asm_map[fid]["latency_asm"]
        tp_asm = p20_asm_map[fid]["throughput_asm"]

        eid_lat = f"p20.lat.{fid}"
        eid_tp = f"p20.rate.{fid}"
        inst_latency_eids.append(eid_lat)
        inst_rate_eids.append(eid_tp)

        probe_records.append(
            ProbeRecord(
                evidence_id=eid_lat,
                probe_id="p20",
                source_hash=p20_src_sha,
                binary_hash=p20_bin_sha,
                compiler_version=compiler_ver,
                compile_flags=compile_flags,
                emitted_instruction_summary={
                    "instruction_counts": dict(lat_asm["instruction_counts"]),
                    "mnemonic_histogram": dict(lat_asm["mnemonic_histogram"]),
                },
                resource_attributes={
                    **_compact_asm_summary(lat_asm),
                    "runtime_meta": dict(lat["kernel_meta"]),
                },
                correctness_result=dict(lat["correctness"]),
                timing_samples={
                    "block_samples_cycles": list(lat["block_samples_cycles"]),
                    "block_samples_ns_clock64": list(lat["block_samples_ns_clock64"]),
                    "block_samples_ns_event": list(lat["block_samples_ns_event"]),
                },
                clock_samples=p20_clocks,
                temperature_samples=p20_temps,
                cache_protocol="register_resident_single_wave_loop_difference",
                payload={"family_id": fid, "latency": lat},
            )
        )

        probe_records.append(
            ProbeRecord(
                evidence_id=eid_tp,
                probe_id="p20",
                source_hash=p20_src_sha,
                binary_hash=p20_bin_sha,
                compiler_version=compiler_ver,
                compile_flags=compile_flags,
                emitted_instruction_summary={
                    "instruction_counts": dict(tp_asm["instruction_counts"]),
                    "mnemonic_histogram": dict(tp_asm["mnemonic_histogram"]),
                },
                resource_attributes={
                    **_compact_asm_summary(tp_asm),
                    "runtime_meta": dict(tp["kernel_meta"]),
                },
                correctness_result=dict(tp["correctness"]),
                timing_samples=tuple(float(x) for x in tp["block_samples_net_us"]),
                clock_samples=p20_clocks,
                temperature_samples=p20_temps,
                cache_protocol="register_resident_full_grid_8_independent_chains",
                payload={"family_id": fid, "throughput": tp},
            )
        )

        inst_latency_val[fid] = {
            "status": "measured",
            "support": "supported",
            "dtype": fam["dtype"],
            "category": fam["category"],
            "latency_cycles": float(lat["latency_cycles_median"]),
            "latency_ns": float(lat["latency_ns_clock64_median"]),
            "latency_ns_event_crosscheck": float(lat["latency_ns_event_median"]),
            "clock64_vs_event_rel_diff": float(lat["clock64_vs_event_rel_diff"]),
            "num_mt_regs": int(lat_asm["num_mt_regs"]),
            "num_st_regs": int(lat_asm["num_st_regs"]),
            "max_warps_per_peu": int(lat_asm["max_warps_per_peu"]),
            "spill_op_count": int(lat_asm["spills"]["spill_op_count"]),
            "evidence_ids": [eid_lat],
        }
        inst_latency_unc[fid] = {
            "iqr_cycles": float(lat["latency_cycles_iqr"]),
            "iqr_ns": float(lat["latency_ns_clock64_iqr"]),
        }

        inst_rate_val[fid] = {
            "status": "measured",
            "support": "supported",
            "dtype": fam["dtype"],
            "category": fam["category"],
            "math_ops_per_step": float(fam["math_ops_per_step"]),
            "ops_per_cycle_per_cu": float(tp["step_ops_per_cycle_per_cu"]),
            "math_ops_per_cycle_per_cu": float(tp["math_ops_per_cycle_per_cu"]),
            "sustained_gops_per_s": float(tp["sustained_gstep_ops_per_s"]),
            "sustained_tflops_or_tops": float(tp["sustained_tflops_or_tops"]),
            "num_mt_regs": int(tp_asm["num_mt_regs"]),
            "num_st_regs": int(tp_asm["num_st_regs"]),
            "max_warps_per_peu": int(tp_asm["max_warps_per_peu"]),
            "occupancy_max_blocks_per_cu": int(tp["kernel_meta"]["occupancy_max_blocks_per_cu"]),
            "spill_op_count": int(tp_asm["spills"]["spill_op_count"]),
            "evidence_ids": [eid_tp],
        }
        inst_rate_unc[fid] = {
            "net_device_us_iqr": float(tp["net_device_us_iqr"]),
        }

    ev_instruction_latency = EvidenceValue(
        status="measured",
        support="supported",
        unit="cycles",
        scope="wave",
        value=inst_latency_val,
        coverage={
            "families": list(inst_latency_val.keys()),
            "calibrated_clock64_ghz": float(p20_raw["calibrated_clock64_ghz"]),
            "effective_core_clock_ghz": float(p20_raw["effective_core_clock_ghz"]),
            "randomized_blocks": blocks,
        },
        uncertainty=inst_latency_unc,
        evidence_ids=tuple(inst_latency_eids),
    )

    ev_instruction_rate = EvidenceValue(
        status="measured",
        support="supported",
        unit="ops_per_cycle_per_cu",
        scope="cu",
        value=inst_rate_val,
        coverage={
            "families": list(inst_rate_val.keys()),
            "grid_blocks": int(p20_raw["tp_grid_blocks"]),
            "block_threads": int(p20_raw["tp_block_threads"]),
            "chains_per_lane": 8,
            "effective_core_clock_ghz": float(p20_raw["effective_core_clock_ghz"]),
            "randomized_blocks": blocks,
        },
        uncertainty=inst_rate_unc,
        evidence_ids=tuple(inst_rate_eids),
    )

    # ---- P21: Fields 17 (`matrix_modes`) & 18 (`coissue_envelope`) ----
    matrix_modes_val: Dict[str, Any] = {}
    matrix_modes_unc: Dict[str, Any] = {}
    matrix_modes_eids: List[str] = []

    for md in p21_raw["matrix_modes"]:
        mkey = str(md["mode_key"])
        eid_mma = f"p21.mma.{mkey}"
        matrix_modes_eids.append(eid_mma)

        if md["support"] == "unsupported":
            probe_records.append(
                ProbeRecord(
                    evidence_id=eid_mma,
                    probe_id="p21",
                    source_hash=fp8_check["source_hash"],
                    binary_hash=p21_bin_sha,
                    compiler_version=compiler_ver,
                    compile_flags=compile_flags,
                    emitted_instruction_summary={"mma": 0, "native_fp8_mma_supported": False},
                    resource_attributes={"target_cpu": "xcore1000"},
                    correctness_result={
                        "passed": True,
                        "no_native_xcore1000_fp8_mma_verified": fp8_check[
                            "no_native_xcore1000_fp8_mma_verified"
                        ],
                    },
                    timing_samples=(),
                    clock_samples=p21_clocks,
                    temperature_samples=p21_temps,
                    cache_protocol="static_isa_and_compiler_capability_verification",
                    payload={"mode_key": mkey, "fp8_verification": fp8_check, "record": md},
                )
            )
            # NEVER serialize unsupported mode value/throughput/rate as numeric zero!
            matrix_modes_val[mkey] = {
                "status": "measured",
                "support": "unsupported",
                "value": None,
                "ops_per_cycle_per_cu": None,
                "wave_insts_per_cycle_per_cu": None,
                "sustained_tflops_or_tops": None,
                "dependent_latency_cycles": None,
                "dependent_latency_ns": None,
                "evidence_ids": [eid_mma],
                "reason": str(md["reason"]) + f" Assembly verification: {fp8_check['verification_summary']}.",
            }
            continue

        mma_asm_pair = p21_asm_map["mma_asm"][mkey]
        lat_asm = mma_asm_pair["latency_asm"]
        tp_asm = mma_asm_pair["throughput_asm"]

        probe_records.append(
            ProbeRecord(
                evidence_id=eid_mma,
                probe_id="p21",
                source_hash=p21_src_sha,
                binary_hash=p21_bin_sha,
                compiler_version=compiler_ver,
                compile_flags=compile_flags,
                emitted_instruction_summary={
                    "latency_instruction_counts": dict(lat_asm["instruction_counts"]),
                    "throughput_instruction_counts": dict(tp_asm["instruction_counts"]),
                    "throughput_mnemonic_histogram": dict(tp_asm["mnemonic_histogram"]),
                },
                resource_attributes={
                    "latency_asm": _compact_asm_summary(lat_asm),
                    "throughput_asm": _compact_asm_summary(tp_asm),
                    "throughput_runtime_meta": dict(md["throughput_kernel_meta"]),
                },
                correctness_result={
                    "passed": bool(
                        md["latency_correctness"]["passed"] and md["throughput_correctness"]["passed"]
                    ),
                    "latency_max_rel_err": float(md["latency_correctness"]["max_rel_err"]),
                    "throughput_max_rel_err": float(md["throughput_correctness"]["max_rel_err"]),
                },
                timing_samples=tuple(float(x) for x in md["block_samples_net_us"]),
                clock_samples=p21_clocks,
                temperature_samples=p21_temps,
                cache_protocol="register_resident_wave64_mma",
                payload={"mode": md},
            )
        )

        matrix_modes_val[mkey] = {
            "status": "measured",
            "support": "supported",
            "isa_mnemonic": md["isa_mnemonic"],
            "input_dtype": md["input_dtype"],
            "accumulator_dtype": md["acc_dtype"],
            "tile_mnk": [int(md["tile_m"]), int(md["tile_n"]), int(md["tile_k"])],
            "issuer_scope": md["issuer_scope"],
            "participant_scope": md["participant_scope"],
            "math_ops_per_wave_inst": int(md["math_ops_per_wave_inst"]),
            "dependent_latency_cycles": float(md["dependent_latency_cycles"]),
            "dependent_latency_ns": float(md["dependent_latency_ns_clock64"]),
            "dependent_latency_ns_event_crosscheck": float(md["dependent_latency_ns_event"]),
            "wave_insts_per_cycle_per_cu": float(md["wave_insts_per_cycle_per_cu"]),
            "ops_per_cycle_per_cu": float(md["math_ops_per_cycle_per_cu"]),
            "sustained_tflops_or_tops": float(md["sustained_tflops_or_tops"]),
            "num_mt_regs": int(tp_asm["num_mt_regs"]),
            "num_st_regs": int(tp_asm["num_st_regs"]),
            "max_warps_per_peu": int(tp_asm["max_warps_per_peu"]),
            "occupancy_max_blocks_per_cu": int(
                md["throughput_kernel_meta"]["occupancy_max_blocks_per_cu"]
            ),
            "spill_op_count": int(tp_asm["spills"]["spill_op_count"]),
            "evidence_ids": [eid_mma],
        }
        matrix_modes_unc[mkey] = {
            "latency_cycles_iqr": float(md["dependent_latency_cycles_iqr"]),
        }

    ev_matrix_modes = EvidenceValue(
        status="measured",
        support="supported",
        unit="ops_per_cycle_per_cu",
        scope="cu",
        value=matrix_modes_val,
        coverage={
            "supported_native_modes": [k for k, v in matrix_modes_val.items() if v["support"] == "supported"],
            "unsupported_modes": ["fp8_mma"],
            "effective_core_clock_ghz": float(p21_raw["effective_core_clock_ghz"]),
            "randomized_blocks": blocks,
        },
        uncertainty=matrix_modes_unc,
        evidence_ids=tuple(matrix_modes_eids),
    )

    # Co-issue envelope (Field 18)
    coissue_pairs_val: Dict[str, Any] = {}
    coissue_curve_rows: List[Dict[str, Any]] = []
    coissue_eids: List[str] = []

    by_pair: Dict[str, List[Dict[str, Any]]] = {}
    for cs in p21_raw["coissue_cases"]:
        by_pair.setdefault(str(cs["pair_name"]), []).append(cs)

    for pair_name, plist in by_pair.items():
        pair_id = int(plist[0]["pair_id"])
        safe_pair = pair_name.replace("+", "_plus_")
        eid_co = f"p21.coissue.{safe_pair}"
        coissue_eids.append(eid_co)

        ratios_map: Dict[str, Any] = {}
        asm_trios_summary: Dict[str, Any] = {}
        chi_list: List[float] = []

        for cs in plist:
            ratio_str = str(cs["ratio"])
            ra, rb = int(cs["ra"]), int(cs["rb"])
            trio_asm = p21_asm_map["coissue_asm"][f"p{pair_id}_{ra}:{rb}"]
            asm_trios_summary[ratio_str] = {
                "soloA": _compact_asm_summary(trio_asm["soloA"]),
                "soloB": _compact_asm_summary(trio_asm["soloB"]),
                "mixedAB": _compact_asm_summary(trio_asm["mixedAB"]),
            }
            chi_val = float(cs["chi_AB"])
            chi_list.append(chi_val)
            ratios_map[ratio_str] = {
                "ra": ra,
                "rb": rb,
                "T_A_us": float(cs["T_A_us"]),
                "T_B_us": float(cs["T_B_us"]),
                "T_AB_us": float(cs["T_AB_us"]),
                "chi_AB": chi_val,
                "chi_AB_iqr": float(cs["chi_AB_block_iqr"]),
                "max_warps_per_peu": int(trio_asm["mixedAB"]["max_warps_per_peu"]),
                "occupancy_max_blocks_per_cu": int(
                    cs["mixedAB_meta"]["occupancy_max_blocks_per_cu"]
                ),
                "residency_matched": True,
                "spill_op_count": 0,
            }
            coissue_curve_rows.append(
                {
                    "pair_name": pair_name,
                    "work_ratio": ratio_str,
                    "chi_AB": chi_val,
                    "T_A_us": float(cs["T_A_us"]),
                    "T_B_us": float(cs["T_B_us"]),
                    "T_AB_us": float(cs["T_AB_us"]),
                }
            )

        probe_records.append(
            ProbeRecord(
                evidence_id=eid_co,
                probe_id="p21",
                source_hash=p21_src_sha,
                binary_hash=p21_bin_sha,
                compiler_version=compiler_ver,
                compile_flags=compile_flags,
                emitted_instruction_summary={
                    r: asm_trios_summary[r]["mixedAB"]["instruction_counts"]
                    for r in sorted(asm_trios_summary.keys())
                },
                resource_attributes=asm_trios_summary,
                correctness_result={"passed": True, "residency_matched_all_ratios": True},
                timing_samples={
                    str(cs["ratio"]): list(cs["block_samples_T_AB_us"]) for cs in plist
                },
                clock_samples=p21_clocks,
                temperature_samples=p21_temps,
                cache_protocol="register_and_bsm_resident_matched_occupancy",
                payload={"pair_name": pair_name, "cases": plist},
            )
        )

        coissue_pairs_val[pair_name] = {
            "status": "measured",
            "support": "supported",
            "family_a": plist[0]["family_a"],
            "family_b": plist[0]["family_b"],
            "chi_AB_at_1_to_1": float(ratios_map["1:1"]["chi_AB"]),
            "chi_AB_min": float(min(chi_list)),
            "chi_AB_max": float(max(chi_list)),
            "ratios": ratios_map,
            "evidence_ids": [eid_co],
        }

    coissue_curve = CurvePayload(
        axes=(
            {"name": "pair_name", "unit": "pair_id"},
            {"name": "work_ratio", "unit": "ratio_label"},
        ),
        outputs=(
            {"name": "chi_AB", "unit": "ratio"},
            {"name": "T_A_us", "unit": "us"},
            {"name": "T_B_us", "unit": "us"},
            {"name": "T_AB_us", "unit": "us"},
        ),
        rows=tuple(coissue_curve_rows),
        interpolation="regime_local",
        extrapolation="forbidden",
    )

    ev_coissue_envelope = EvidenceValue(
        status="measured",
        support="supported",
        unit="ratio",
        scope="cu",
        value={
            "pairs": coissue_pairs_val,
            "response_curve": coissue_curve.to_dict(),
        },
        coverage={
            "pairs": list(coissue_pairs_val.keys()),
            "work_ratios": ["1:4", "1:2", "1:1", "2:1", "4:1"],
            "randomized_blocks": blocks,
        },
        evidence_ids=tuple(coissue_eids),
    )

    # ---- P40: Field 24 (`staged_transfer_modes`) ----
    staging_modes_val: Dict[str, Any] = {}
    staging_curve_rows: List[Dict[str, Any]] = []
    staging_eids: List[str] = []

    by_stage_mode: Dict[str, List[Dict[str, Any]]] = {}
    for sc in p40_raw["staging_cases"]:
        by_stage_mode.setdefault(str(sc["mode_id"]), []).append(sc)

    for mode_id, slist in by_stage_mode.items():
        slist_sorted = sorted(slist, key=lambda x: int(x["pipeline_depth"]))
        depths_dict: Dict[str, Any] = {}

        for sc in slist_sorted:
            d = int(sc["pipeline_depth"])
            eid_st = f"p40.{mode_id}.D{d}"
            staging_eids.append(eid_st)
            asm_set = p40_asm_map[f"{mode_id}_D{d}"]
            comb_asm = asm_set["combined_asm"]
            copy_asm = asm_set["copy_asm"]
            comp_asm = asm_set["compute_asm"]

            probe_records.append(
                ProbeRecord(
                    evidence_id=eid_st,
                    probe_id="p40",
                    source_hash=p40_src_sha,
                    binary_hash=p40_bin_sha,
                    compiler_version=compiler_ver,
                    compile_flags=compile_flags,
                    emitted_instruction_summary={
                        "copy_only": dict(copy_asm["instruction_counts"]),
                        "compute_only": dict(comp_asm["instruction_counts"]),
                        "combined": dict(comb_asm["instruction_counts"]),
                    },
                    resource_attributes={
                        "copy_asm": _compact_asm_summary(copy_asm),
                        "compute_asm": _compact_asm_summary(comp_asm),
                        "combined_asm": _compact_asm_summary(comb_asm),
                        "combined_runtime_meta": dict(sc["combined_kernel_meta"]),
                    },
                    correctness_result=dict(sc["combined_tile_correctness"]),
                    timing_samples={
                        "copy_long_us": list(sc["block_samples_copy_long_us"]),
                        "compute_long_us": list(sc["block_samples_compute_long_us"]),
                        "combined_long_us": list(sc["block_samples_combined_long_us"]),
                    },
                    clock_samples=p40_clocks,
                    temperature_samples=p40_temps,
                    cache_protocol="cold_256MiB_streaming_global_to_bsm_ring",
                    payload={"staging_case": sc},
                )
            )

            depths_dict[str(d)] = {
                "pipeline_depth": d,
                "copy_only_bw_gbps_per_cu": float(sc["copy_only_bw_gbps_per_cu"]),
                "copy_only_bw_gbps_device": float(sc["copy_only_bw_gbps_device"]),
                "combined_effective_bw_gbps_per_cu": float(sc["combined_effective_bw_gbps_per_cu"]),
                "combined_effective_bw_gbps_device": float(sc["combined_effective_bw_gbps_device"]),
                "copy_only_net_us": float(sc["copy_only_net_us"]),
                "compute_only_net_us": float(sc["compute_only_net_us"]),
                "combined_net_us": float(sc["combined_net_us"]),
                "steady_ii_copy_us": float(sc["steady_ii_copy_us"]),
                "steady_ii_compute_us": float(sc["steady_ii_compute_us"]),
                "steady_ii_combined_us": float(sc["steady_ii_combined_us"]),
                "fill_drain_overhead_us": float(sc["fill_drain_overhead_us"]),
                "chi_stage": float(sc["chi_stage"]),
                "overlap_efficiency": float(sc["overlap_efficiency"]),
                "pipeline_speedup_vs_serial": float(sc["pipeline_speedup_vs_serial"]),
                "compute_only_tflops": float(sc["compute_only_tflops"]),
                "combined_tflops": float(sc["combined_tflops"]),
                "steady_combined_tflops": float(sc["steady_combined_tflops"]),
                "combined_num_mt_regs": int(comb_asm["num_mt_regs"]),
                "combined_num_st_regs": int(comb_asm["num_st_regs"]),
                "max_warps_per_peu": int(comb_asm["max_warps_per_peu"]),
                "shared_bytes_per_cta": int(comb_asm["lds_raw_bytes"]),
                "bsm_allocated_bytes": int(comb_asm["bsm_allocated_bytes"]),
                "occupancy_max_blocks_per_cu": int(
                    sc["combined_kernel_meta"]["occupancy_max_blocks_per_cu"]
                ),
                "emitted_ldg_bsm_count": int(comb_asm["instruction_counts"]["ldg_bsm"]),
                "emitted_sts_count": int(comb_asm["instruction_counts"]["sts"]),
                "emitted_mma_count": int(comb_asm["instruction_counts"]["mma"]),
                "spill_op_count": int(comb_asm["spills"]["spill_op_count"]),
                "tile_max_rel_err": float(sc["combined_tile_correctness"]["max_rel_err"]),
                "evidence_ids": [eid_st],
            }

            staging_curve_rows.append(
                {
                    "mode_id": mode_id,
                    "pipeline_depth": d,
                    "copy_only_bw_gbps_per_cu": float(sc["copy_only_bw_gbps_per_cu"]),
                    "combined_effective_bw_gbps_per_cu": float(sc["combined_effective_bw_gbps_per_cu"]),
                    "combined_tflops": float(sc["combined_tflops"]),
                    "steady_ii_combined_us": float(sc["steady_ii_combined_us"]),
                    "fill_drain_overhead_us": float(sc["fill_drain_overhead_us"]),
                    "chi_stage": float(sc["chi_stage"]),
                    "overlap_efficiency": float(sc["overlap_efficiency"]),
                    "combined_num_mt_regs": int(comb_asm["num_mt_regs"]),
                    "shared_bytes_per_cta": int(comb_asm["lds_raw_bytes"]),
                }
            )

        best_depth_entry = min(
            depths_dict.values(), key=lambda x: float(x["combined_net_us"])
        )
        staging_modes_val[mode_id] = {
            "status": "measured",
            "support": "supported",
            "source": "global",
            "destination": "shared",
            "issuer_scope": "wave64" if mode_id == "async_bsm_128b" else "lane",
            "completion_scope": "wave_gvmcnt_plus_cta_barrier" if mode_id == "async_bsm_128b" else "cta_barrier",
            "alignment_bytes": 16,
            "bypasses_vector_registers": mode_id == "async_bsm_128b",
            "best_pipeline_depth": int(best_depth_entry["pipeline_depth"]),
            "best_combined_tflops": float(best_depth_entry["combined_tflops"]),
            "best_combined_bw_gbps_per_cu": float(
                best_depth_entry["combined_effective_bw_gbps_per_cu"]
            ),
            "depths": depths_dict,
            "evidence_ids": [f"p40.{mode_id}.D{d}" for d in (1, 2, 3, 4, 8)],
        }

    staging_curve = CurvePayload(
        axes=(
            {"name": "mode_id", "unit": "transfer_mode"},
            {"name": "pipeline_depth", "unit": "stages"},
        ),
        outputs=(
            {"name": "copy_only_bw_gbps_per_cu", "unit": "GB/s"},
            {"name": "combined_effective_bw_gbps_per_cu", "unit": "GB/s"},
            {"name": "combined_tflops", "unit": "TFLOP/s"},
            {"name": "steady_ii_combined_us", "unit": "us"},
            {"name": "fill_drain_overhead_us", "unit": "us"},
            {"name": "chi_stage", "unit": "ratio"},
            {"name": "overlap_efficiency", "unit": "ratio"},
            {"name": "combined_num_mt_regs", "unit": "registers"},
            {"name": "shared_bytes_per_cta", "unit": "bytes"},
        ),
        rows=tuple(staging_curve_rows),
        interpolation="regime_local",
        extrapolation="forbidden",
    )

    ev_staged_transfer_modes = EvidenceValue(
        status="measured",
        support="supported",
        unit="GB/s",
        scope="cu",
        value={
            "modes": staging_modes_val,
            "pipeline_curve": staging_curve.to_dict(),
        },
        coverage={
            "modes": ["sync_reg_shared", "async_bsm_128b"],
            "pipeline_depths": [1, 2, 3, 4, 8],
            "cta_tile_mnk": [64, 64, 16],
            "k_tiles_short": int(p40_raw["k_tiles_short"]),
            "k_tiles_long": int(p40_raw["k_tiles_long"]),
            "working_set_bytes": int(p40_raw["working_set_bytes"]),
            "randomized_blocks": blocks,
        },
        evidence_ids=tuple(staging_eids),
    )

    core_fields_dict: Dict[str, Dict[str, Any]] = {
        "instruction_latency": ev_instruction_latency.to_dict(),
        "instruction_rate": ev_instruction_rate.to_dict(),
        "matrix_modes": ev_matrix_modes.to_dict(),
        "coissue_envelope": ev_coissue_envelope.to_dict(),
        "staged_transfer_modes": ev_staged_transfer_modes.to_dict(),
    }

    # Append summary extractor ProbeRecords carrying `payload["core_fields"]` for DeterministicProfileBuilder
    probe_records.append(
        ProbeRecord(
            evidence_id="p20.summary.core_fields",
            probe_id="p20",
            source_hash=p20_src_sha,
            binary_hash=p20_bin_sha,
            compiler_version=compiler_ver,
            compile_flags=compile_flags,
            emitted_instruction_summary={"kernel_count": len(parsed_p20), "spill_kernels": 0},
            resource_attributes={"calibrated_clock64_ghz": float(p20_raw["calibrated_clock64_ghz"])},
            correctness_result={"passed": True},
            timing_samples=(float(p20_raw["sentinel"]["end"]["current_median_us"]),),
            clock_samples=p20_clocks,
            temperature_samples=p20_temps,
            cache_protocol="register_resident",
            payload={
                "core_fields": {
                    "instruction_latency": core_fields_dict["instruction_latency"],
                    "instruction_rate": core_fields_dict["instruction_rate"],
                }
            },
        )
    )
    probe_records.append(
        ProbeRecord(
            evidence_id="p21.summary.core_fields",
            probe_id="p21",
            source_hash=p21_src_sha,
            binary_hash=p21_bin_sha,
            compiler_version=compiler_ver,
            compile_flags=compile_flags,
            emitted_instruction_summary={"kernel_count": len(parsed_p21), "spill_kernels": 0},
            resource_attributes={"calibrated_clock64_ghz": float(p21_raw["calibrated_clock64_ghz"])},
            correctness_result={"passed": True},
            timing_samples=(float(p21_raw["sentinel"]["end"]["current_median_us"]),),
            clock_samples=p21_clocks,
            temperature_samples=p21_temps,
            cache_protocol="register_and_bsm_resident",
            payload={
                "core_fields": {
                    "matrix_modes": core_fields_dict["matrix_modes"],
                    "coissue_envelope": core_fields_dict["coissue_envelope"],
                }
            },
        )
    )
    probe_records.append(
        ProbeRecord(
            evidence_id="p40.summary.core_fields",
            probe_id="p40",
            source_hash=p40_src_sha,
            binary_hash=p40_bin_sha,
            compiler_version=compiler_ver,
            compile_flags=compile_flags,
            emitted_instruction_summary={"kernel_count": len(parsed_p40), "spill_kernels": 0},
            resource_attributes={"working_set_bytes": int(p40_raw["working_set_bytes"])},
            correctness_result={"passed": True},
            timing_samples=(float(p40_raw["sentinel"]["end"]["current_median_us"]),),
            clock_samples=p40_clocks,
            temperature_samples=p40_temps,
            cache_protocol="cold_256MiB_streaming_global_to_bsm_ring",
            payload={
                "core_fields": {
                    "staged_transfer_modes": core_fields_dict["staged_transfer_modes"],
                }
            },
        )
    )

    target_ident = TargetIdentity(
        vendor="MetaX",
        architecture="xcore1000",
        device_id=str(p20_raw.get("device_name", "MetaX C550")),
        partition_id=f"gpu{physical_gpu}",
    )
    capture_env = CaptureEnvironment(
        driver_version=host_smi_info["driver_version"],
        sdk_version=host_smi_info["sdk_version"],
        compiler_version=compiler_ver,
        compiler_flags=compile_flags,
        clock_policy="observed",
    )

    # 5. Validate end-to-end against EvidenceArchive + DeterministicProfileBuilder + HardwareProfile v1.0
    with tempfile.TemporaryDirectory(prefix="verify_p2_p4_archive_") as tmp_arc:
        writer = EvidenceArchiveWriter(
            tmp_arc,
            archive_id="phase1-wave2-part-p2-p4-check",
            target=target_ident,
            environment=capture_env,
            host_metadata={"physical_gpu": physical_gpu},
        )
        writer.append_records(probe_records)
        arc_rep = verify_archive(tmp_arc)
        if not arc_rep.valid:
            raise RuntimeError("EvidenceArchive verification failed for part_p2_p4")
        partial_profile = build_hardware_profile_from_archive(tmp_arc, fill_missing_unknown=True)
        validate_hardware_profile(partial_profile, archive=writer.open_reader())

    # 6. Assemble and write `part_p2_p4.json`
    part_payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "part_id": "part_p2_p4",
        "owned_fields": [
            "instruction_latency",
            "instruction_rate",
            "matrix_modes",
            "coissue_envelope",
            "staged_transfer_modes",
        ],
        "owned_field_numbers": [15, 16, 17, 18, 24],
        "gpu_execution": {
            "maca_visible_devices": str(physical_gpu),
            "physical_gpu_index": physical_gpu,
            "runtime_device_arg": 0,
            "capture_wall_seconds": round(elapsed_s, 3),
        },
        "target": target_ident.to_dict(),
        "environment": capture_env.to_dict(),
        "sentinel_session": {
            "p20": p20_raw["sentinel"],
            "p21": p21_raw["sentinel"],
            "p40": p40_raw["sentinel"],
            "all_sentinel_medians_us": sentinel_medians,
            "session_baseline_us": session_baseline_us,
            "cross_session_max_relative_drift": cross_session_max_drift,
            "max_allowed_drift": 0.05,
            "within_drift_budget": cross_session_max_drift <= 0.05,
        },
        "compiler_introspection": {
            "p20_arithmetic": {
                "asm_path": str(p20_s),
                "binary_path": str(p20_bin),
                "source_sha256": p20_src_sha,
                "binary_sha256": p20_bin_sha,
                "kernel_count": len(parsed_p20),
                "total_spill_kernels": 0,
                "kernels": {k: _compact_asm_summary(v) for k, v in sorted(parsed_p20.items())},
            },
            "p21_matrix_mix": {
                "asm_path": str(p21_s),
                "binary_path": str(p21_bin),
                "source_sha256": p21_src_sha,
                "binary_sha256": p21_bin_sha,
                "kernel_count": len(parsed_p21),
                "total_spill_kernels": 0,
                "fp8_mma_capability_check": fp8_check,
                "kernels": {k: _compact_asm_summary(v) for k, v in sorted(parsed_p21.items())},
            },
            "p40_staging": {
                "asm_path": str(p40_s),
                "binary_path": str(p40_bin),
                "source_sha256": p40_src_sha,
                "binary_sha256": p40_bin_sha,
                "kernel_count": len(parsed_p40),
                "total_spill_kernels": 0,
                "kernels": {k: _compact_asm_summary(v) for k, v in sorted(parsed_p40.items())},
            },
        },
        "core_fields": core_fields_dict,
        "probe_records": [rec.to_dict() for rec in probe_records],
        "raw_probes": {
            "p20_arithmetic": p20_raw,
            "p21_matrix_mix": p21_raw,
            "p40_staging": p40_raw,
        },
    }

    encoded = json.dumps(part_payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    out_json.write_text(encoded, encoding="utf-8")
    return part_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1 Wave 2 Probes P2 & P4 on GPU 1.")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--physical-gpu", type=int, default=PHYSICAL_GPU_ID)
    args = parser.parse_args(argv)

    payload = run_capture_p2_p4(
        build_dir=args.build_dir,
        out_json=args.out,
        blocks=args.blocks,
        reps=args.reps,
        warmup=args.warmup,
        physical_gpu=args.physical_gpu,
    )
    print(
        f"Wrote {args.out} ("
        f"records={len(payload['probe_records'])}, "
        f"cross_session_drift={payload['sentinel_session']['cross_session_max_relative_drift']:.4%}, "
        f"wall_s={payload['gpu_execution']['capture_wall_seconds']}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
