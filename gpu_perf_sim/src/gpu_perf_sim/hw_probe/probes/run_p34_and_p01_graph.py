#!/usr/bin/env python3
"""Compile, introspect, execute, and archive R3 independent micro-probes
(`p34_l2_reuse_survival` + `p01_graph_replay`) on GPU 0 into immutable
`c550_evidence_archive_v1_2/` and additive `c550_hw_profile_v1_2.json`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PROBES_DIR = Path(__file__).resolve().parent
SRC_ROOT = PROBES_DIR.parents[2]
PROJECT_ROOT = SRC_ROOT.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from gpu_perf_sim.hw_probe.archive import (  # noqa: E402
    EvidenceArchive,
    EvidenceArchiveWriter,
    ProbeRecord,
    verify_archive,
)
from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import (  # noqa: E402
    DEFAULT_MXCC_PATH,
    compile_maca_binary,
    compile_xcore1000_assembly,
    get_mxcc_version,
    parse_xcore1000_asm_file,
    sha256_file,
)
from gpu_perf_sim.op_sim.profile import (  # noqa: E402
    ArchiveReference,
    EvidenceValue,
    HardwareProfile,
    ProfileRefinements,
    dump_hardware_profile_json,
    ensure_compiled_profile,
    load_hardware_profile,
    load_hardware_profile_json,
    validate_hardware_profile,
)


EXPECTED_V1_1_HW_SHA256: str = "bf716bb3c7082f54919e1c4bbb4ebb24008148e15e6baeaa7ba0386565327878"
EXPECTED_V1_1_ARCHIVE_SHA256: str = "0c22688595d1bc14878b155a807af6df5447d08744ae33e3be013c8b2c0f7287"

DEFAULT_TEMP_BUILD_DIR: Path = Path("/tmp/gpu_perf_sim_p34_p01_build_v2")
METAX_PROFILES_DIR: Path = PROJECT_ROOT / "profiles" / "metax"
V1_1_PROFILE_PATH: Path = METAX_PROFILES_DIR / "c550_hw_profile_v1_1.json"
V1_1_ARCHIVE_DIR: Path = METAX_PROFILES_DIR / "c550_evidence_archive_v1_1"
V1_2_PROFILE_PATH: Path = METAX_PROFILES_DIR / "c550_hw_profile_v1_2.json"
V1_2_ARCHIVE_DIR: Path = METAX_PROFILES_DIR / "c550_evidence_archive_v1_2"

COMPILE_FLAGS: Tuple[str, ...] = ("-gcc-version=11", "-x", "maca", "-std=c++17", "-O3")


def query_mxsmi_telemetry(physical_gpu: int = 0) -> Dict[str, Any]:
    """Read non-intrusive temperature, power, driver, and SDK versions from mx-smi."""
    info: Dict[str, Any] = {
        "driver_version": "",
        "sdk_version": "",
        "temperature_c": None,
        "power_w": None,
        "pci_bus_id": "",
    }
    try:
        res = subprocess.run(
            ["mx-smi", "-i", str(physical_gpu)],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if res.returncode != 0:
            return info
        txt = res.stdout or ""
        m_drv = re.search(r"Kernel Mode Driver Version:\s*([0-9A-Za-z._-]+)", txt)
        if m_drv:
            info["driver_version"] = m_drv.group(1)
        m_sdk = re.search(r"MACA Version:\s*([0-9A-Za-z._-]+)", txt)
        if m_sdk:
            info["sdk_version"] = m_sdk.group(1)
        m_temp = re.search(r"\b(\d+(?:\.\d+)?)C\b", txt)
        if m_temp:
            info["temperature_c"] = float(m_temp.group(1))
        m_pwr = re.search(r"\b(\d+(?:\.\d+)?)W\s*/\s*\d+(?:\.\d+)?W\b", txt)
        if m_pwr:
            info["power_w"] = float(m_pwr.group(1))
        m_bus = re.search(r"\b([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.\d)\b", txt)
        if m_bus:
            info["pci_bus_id"] = m_bus.group(1)
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def summarize_asm_kernels(asm_kernels: Mapping[str, Mapping[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Aggregate instruction summary and compiler resource attributes while enforcing 0 spills."""
    tot_inst = 0
    tot_spill_ops = 0
    has_spill = False
    tot_ldg_b128 = 0
    tot_ldg_bsm = 0
    tot_gvmcnt = 0
    tot_barrier = 0
    tot_lds = 0
    max_mt = 0
    max_st = 0
    min_warps_peu = 999
    max_lds_bytes = 0
    max_priv_bytes = 0
    per_kernel: Dict[str, Any] = {}

    for sym, meta in sorted(asm_kernels.items()):
        sp = meta.get("spills") or {}
        if sp.get("has_spill") or int(sp.get("spill_op_count") or 0) != 0 or int(meta.get("private_size") or 0) != 0:
            raise RuntimeError(f"Forbidden register spill detected in {sym}: {sp}")
        ic = meta.get("instruction_counts") or {}
        tot_inst += int(ic.get("total_instructions", 0))
        tot_spill_ops += int(sp.get("spill_op_count", 0))
        tot_ldg_b128 += int(ic.get("ldg_b128", 0))
        tot_ldg_bsm += int(ic.get("ldg_bsm", 0))
        tot_gvmcnt += int(ic.get("gvmcnt", 0))
        tot_barrier += int(ic.get("barrier", 0))
        tot_lds += int(ic.get("lds", 0))
        mt = int(meta.get("num_mt_regs") or 0)
        st = int(meta.get("num_st_regs") or 0)
        w_peu = int(meta.get("max_warps_per_peu") or 0)
        lds_b = int(meta.get("lds_raw_bytes") or 0)
        priv_b = int(meta.get("private_size") or 0)
        max_mt = max(max_mt, mt)
        max_st = max(max_st, st)
        if w_peu > 0:
            min_warps_peu = min(min_warps_peu, w_peu)
        max_lds_bytes = max(max_lds_bytes, lds_b)
        max_priv_bytes = max(max_priv_bytes, priv_b)
        per_kernel[sym] = {
            "num_mt_regs": mt,
            "num_st_regs": st,
            "max_warps_per_peu": w_peu,
            "lds_raw_bytes": lds_b,
            "private_size": priv_b,
            "has_spill": False,
            "spill_op_count": 0,
            "ldg_b128": int(ic.get("ldg_b128", 0)),
            "ldg_bsm": int(ic.get("ldg_bsm", 0)),
            "gvmcnt": int(ic.get("gvmcnt", 0)),
        }

    emitted = {
        "kernel_count": len(asm_kernels),
        "total_instructions": tot_inst,
        "has_spill": has_spill,
        "spill_ops": tot_spill_ops,
        "ldg_b128_ops": tot_ldg_b128,
        "ldg_bsm_ops": tot_ldg_bsm,
        "gvmcnt_ops": tot_gvmcnt,
        "barrier_ops": tot_barrier,
        "lds_ops": tot_lds,
        "per_kernel": per_kernel,
    }
    resources = {
        "max_num_mt_regs": max_mt,
        "max_num_st_regs": max_st,
        "min_max_warps_per_peu": 0 if min_warps_peu == 999 else min_warps_peu,
        "max_static_shared_bytes": max_lds_bytes,
        "max_private_bytes": max_priv_bytes,
    }
    return emitted, resources


def compile_and_run_probe(
    probe_stem: str,
    *,
    build_dir: Path,
    visible_gpu: int,
    blocks: int = 3,
    reps: int = 7,
    timeout_sec: int = 600,
) -> Dict[str, Any]:
    """Compile `.s` + executable inside temporary `/tmp` build dir, verify 0 spills, and execute on GPU 0."""
    # Guard against recreating PROJECT_ROOT / "build"
    forbidden_build = (PROJECT_ROOT / "build").resolve()
    if build_dir.resolve() == forbidden_build or forbidden_build in build_dir.resolve().parents:
        raise ValueError(f"Forbidden build directory inside project tree: {build_dir}")

    cu_path = PROBES_DIR / f"{probe_stem}.cu"
    if not cu_path.is_file():
        raise FileNotFoundError(f"Missing probe source: {cu_path}")

    build_dir.mkdir(parents=True, exist_ok=True)
    asm_path = build_dir / f"{probe_stem}.s"
    bin_path = build_dir / probe_stem
    raw_json_path = build_dir / f"{probe_stem}_raw.json"

    t0 = time.monotonic()
    compile_xcore1000_assembly(cu_path, asm_path, include_dirs=(SRC_ROOT,))
    compile_maca_binary(cu_path, bin_path, include_dirs=(SRC_ROOT,))
    compile_sec = time.monotonic() - t0

    src_hash = sha256_file(cu_path)
    asm_hash = sha256_file(asm_path)
    bin_hash = sha256_file(bin_path)
    asm_kernels = parse_xcore1000_asm_file(asm_path, kernels_only=True)
    emitted_summary, resource_summary = summarize_asm_kernels(asm_kernels)

    if probe_stem == "p34_l2_reuse_survival":
        has_direct_b128 = any(
            "p34b_direct_shared_delivery_kernel" in sym
            and int(meta["instruction_counts"].get("ldg_b128", 0)) >= 4
            and int(meta["instruction_counts"].get("ldg_bsm", 0)) == 0
            for sym, meta in asm_kernels.items()
        )
        has_staged_bsm = any(
            "p34b_staged_bsm_delivery_kernel" in sym
            and int(meta["instruction_counts"].get("ldg_bsm", 0)) >= 2
            and int(meta["instruction_counts"].get("gvmcnt", 0)) >= 2
            for sym, meta in asm_kernels.items()
        )
        if not has_direct_b128 or not has_staged_bsm:
            raise RuntimeError(
                f"P34-B ISA verification failed: direct_ldg_b128={has_direct_b128}, staged_ldg_bsm={has_staged_bsm}"
            )

    telem_pre = query_mxsmi_telemetry(visible_gpu)
    env = dict(os.environ)
    env["MACA_VISIBLE_DEVICES"] = str(visible_gpu)
    env["HIP_VISIBLE_DEVICES"] = str(visible_gpu)

    cmd = [
        str(bin_path),
        "--device",
        "0",
        "--blocks",
        str(blocks),
        "--reps",
        str(reps),
        "--out",
        str(raw_json_path),
    ]
    t_run0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False, timeout=timeout_sec)
    run_sec = time.monotonic() - t_run0
    telem_post = query_mxsmi_telemetry(visible_gpu)

    if proc.returncode != 0:
        raise RuntimeError(
            f"Probe {probe_stem} exited with rc={proc.returncode}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    raw_bytes = raw_json_path.read_bytes()
    raw_output = json.loads(raw_bytes.decode("utf-8"))
    if not raw_output.get("all_verified", False):
        raise RuntimeError(f"Probe {probe_stem} failed internal verification gates")

    for skey in ("sentinel_pre", "sentinel_post"):
        srep = raw_output.get(skey) or {}
        if not srep.get("within_drift_budget", False) or not srep.get("numerical_valid", False):
            raise RuntimeError(f"Probe {probe_stem} {skey} failed sentinel drift/numerical gate: {srep}")
        if float(srep.get("relative_drift", 1.0)) > 0.05:
            raise RuntimeError(f"Probe {probe_stem} {skey} drift > 5%: {srep}")

    temps: List[float] = []
    for td in (telem_pre, telem_post):
        if td.get("temperature_c") is not None:
            temps.append(float(td["temperature_c"]))

    return {
        "probe_stem": probe_stem,
        "source_hash": src_hash,
        "asm_hash": asm_hash,
        "binary_hash": bin_hash,
        "compile_seconds": round(compile_sec, 4),
        "execute_seconds": round(run_sec, 4),
        "telemetry_pre": telem_pre,
        "telemetry_post": telem_post,
        "temperature_samples": temps,
        "asm_kernels": asm_kernels,
        "emitted_summary": emitted_summary,
        "resource_summary": resource_summary,
        "raw_output": raw_output,
    }


def _quantile_sorted(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def analyze_p34_output(p34_bundle: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate P34-A survival controls/knees and P34-B shared-block delivery + holdout accuracy."""
    raw = p34_bundle["raw_output"]
    temps = list(p34_bundle["temperature_samples"])
    mean_temp_c = round(sum(temps) / len(temps), 2) if temps else 35.0
    obs_clock_mhz = round(float(raw["observed_clock_mhz"]), 3)

    # 1. Analyze P34-A Reuse Survival Curve
    p34a = raw["p34a_survival"]
    ctrls_a = p34a["matched_controls"]
    l1_ns = float(ctrls_a["private_l1_control_ns"])
    hot_low_ns = float(ctrls_a["hot_l2_low_ns"])
    hot_high_ns = float(ctrls_a["hot_l2_high_ns"])
    cold_low_ns = float(ctrls_a["cold_hbm_low_ns"])
    cold_high_ns = float(ctrls_a["cold_hbm_high_ns"])

    if not (l1_ns < hot_low_ns < cold_low_ns and l1_ns < hot_high_ns < cold_high_ns):
        raise RuntimeError(
            f"P34-A cache hierarchy latency ordering violated: L1={l1_ns:.2f}ns, "
            f"hot=({hot_low_ns:.2f},{hot_high_ns:.2f})ns, cold=({cold_low_ns:.2f},{cold_high_ns:.2f})ns"
        )

    sweep_rows_a: List[Dict[str, Any]] = []
    control_rows_a: List[Dict[str, Any]] = []
    for r in p34a["rows"]:
        clean_r = {
            "row_kind": str(r["row_kind"]),
            "competing_footprint_bytes": int(r["competing_footprint_bytes"]),
            "competition_pattern": str(r["competition_pattern"]),
            "concurrency": str(r["concurrency"]),
            "active_ctas": int(r["active_ctas"]),
            "L_observed_median_ns": round(float(r["L_observed_median_ns"]), 6),
            "L_observed_iqr_ns": round(float(r["L_observed_iqr_ns"]), 6),
            "L_observed_p25_ns": round(float(r["L_observed_p25_ns"]), 6),
            "L_observed_p75_ns": round(float(r["L_observed_p75_ns"]), 6),
            "L_observed_p90_ns": round(float(r["L_observed_p90_ns"]), 6),
            "L_observed_cycles": round(float(r["L_observed_cycles"]), 4),
            "L_hot_matched_ns": round(float(r["L_hot_matched_ns"]), 6),
            "L_cold_matched_ns": round(float(r["L_cold_matched_ns"]), 6),
            "snr_separation_ns": round(float(r["snr_separation_ns"]), 6),
            "snr_gate_passed": bool(r["snr_gate_passed"]),
            "P_resident": (round(float(r["P_resident"]), 6) if r["P_resident"] is not None else None),
            "verified_trials": int(r["verified_trials"]),
            "xor_checksum_u32": int(r["xor_checksum_u32"]),
            "block_medians_ns": [round(float(v), 6) for v in r["block_medians_ns"]],
        }
        if clean_r["row_kind"] == "sweep":
            if not clean_r["snr_gate_passed"] or clean_r["P_resident"] is None:
                raise RuntimeError(f"P34-A sweep row failed SNR separation gate: {clean_r}")
            sweep_rows_a.append(clean_r)
        else:
            control_rows_a.append(clean_r)

    if len(sweep_rows_a) != 64:
        raise RuntimeError(f"Expected 64 P34-A sweep rows (16x2x2), got {len(sweep_rows_a)}")

    # Compute survival 50% knee (interpolated in log2 bytes) per (concurrency, competition_pattern)
    knees_by_regime: Dict[str, Dict[str, Any]] = {}
    knee_values_bytes: List[float] = []
    for conc in ("low", "high"):
        for pat in ("sequential", "permuted"):
            sub = sorted(
                (
                    r
                    for r in sweep_rows_a
                    if r["concurrency"] == conc and r["competition_pattern"] == pat
                ),
                key=lambda x: int(x["competing_footprint_bytes"]),
            )
            p_small = [float(r["P_resident"]) for r in sub if int(r["competing_footprint_bytes"]) <= 512 * 1024]
            p_large = [float(r["P_resident"]) for r in sub if int(r["competing_footprint_bytes"]) >= 24 * 1024 * 1024]
            if min(p_small) < 0.70 or max(p_large) > 0.25:
                raise RuntimeError(
                    f"P34-A survival endpoints failed sanity for ({conc}, {pat}): "
                    f"small={p_small}, large={p_large}"
                )

            # Find first crossing below 0.50
            knee_b = float(sub[len(sub) // 2]["competing_footprint_bytes"])
            for i in range(len(sub) - 1):
                p0 = float(sub[i]["P_resident"])
                p1 = float(sub[i + 1]["P_resident"])
                w0 = float(sub[i]["competing_footprint_bytes"])
                w1 = float(sub[i + 1]["competing_footprint_bytes"])
                if p0 >= 0.50 >= p1:
                    if p0 == p1:
                        knee_b = 0.5 * (w0 + w1)
                    else:
                        frac = (p0 - 0.50) / (p0 - p1)
                        knee_b = 2.0 ** (math.log2(w0) + frac * (math.log2(w1) - math.log2(w0)))
                    break
            knee_values_bytes.append(knee_b)
            knees_by_regime[f"{conc}_{pat}"] = {
                "concurrency": conc,
                "competition_pattern": pat,
                "survival_50pct_knee_bytes": round(knee_b, 2),
                "survival_50pct_knee_mib": round(knee_b / (1024.0 * 1024.0), 4),
                "p_resident_at_1mib": next(
                    float(r["P_resident"]) for r in sub if int(r["competing_footprint_bytes"]) == 1024 * 1024
                ),
                "p_resident_at_4mib": next(
                    float(r["P_resident"]) for r in sub if int(r["competing_footprint_bytes"]) == 4 * 1024 * 1024
                ),
                "p_resident_at_8mib": next(
                    float(r["P_resident"]) for r in sub if int(r["competing_footprint_bytes"]) == 8 * 1024 * 1024
                ),
                "p_resident_at_16mib": next(
                    float(r["P_resident"]) for r in sub if int(r["competing_footprint_bytes"]) == 16 * 1024 * 1024
                ),
            }

    median_knee_bytes = _quantile_sorted(knee_values_bytes, 0.50)

    # 2. Analyze P34-B Shared-Block L2 Delivery Bandwidth & Holdout Surface Validation
    p34b = raw["p34b_shared_delivery"]
    cal_rows_b: List[Dict[str, Any]] = []
    hold_rows_b: List[Dict[str, Any]] = []
    ctrl_rows_b: List[Dict[str, Any]] = []

    for r in p34b["rows"]:
        if not r.get("checksum_verified", False) or int(r.get("checksum_u64", 0)) == 0:
            raise RuntimeError(f"P34-B row failed non-zero checksum verification: {r}")
        if not r.get("bijective_sector_union_verified", False):
            raise RuntimeError(f"P34-B row failed small-domain sector-union verification: {r}")

        clean_b = {
            "split": str(r["split"]),
            "control_tag": str(r["control_tag"]),
            "movement": str(r["movement"]),
            "layout": str(r["layout"]),
            "residency_level": str(r["residency_level"]),
            "ctas_per_cu": int(r["ctas_per_cu"]),
            "dynamic_smem_bytes": int(r["dynamic_smem_bytes"]),
            "working_set_bytes": int(r["working_set_bytes"]),
            "distinct_working_set_bytes": int(r["distinct_working_set_bytes"]),
            "distinct_128b_sectors": int(r["distinct_128b_sectors"]),
            "cta_sharing_degree": int(r["cta_sharing_degree"]),
            "cta_sharing_label": str(r["cta_sharing_label"]),
            "realized_simultaneous_sharing": round(float(r["realized_simultaneous_sharing"]), 6),
            "row_span_bytes": int(r["row_span_bytes"]),
            "row_pitch_bytes": int(r["row_pitch_bytes"]),
            "progress": str(r["progress"]),
            "stagger_multiplier": int(r["stagger_multiplier"]),
            "base_col_offset_bytes": int(r["base_col_offset_bytes"]),
            "active_ctas": int(r["active_ctas"]),
            "active_waves": int(r["active_waves"]),
            "steps_per_cta": int(r["steps_per_cta"]),
            "sectors_per_wave_inst": int(r["sectors_per_wave_inst"]),
            "wave_sector_amplification": round(float(r["wave_sector_amplification"]), 4),
            "bijective_sector_union_verified": bool(r["bijective_sector_union_verified"]),
            "useful_issued_bytes": int(r["useful_issued_bytes"]),
            "sector_demand_bytes": int(r["sector_demand_bytes"]),
            "time_us": round(float(r["time_us"]), 6),
            "time_iqr_us": round(float(r["time_iqr_us"]), 6),
            "rel_iqr": round(float(r["rel_iqr"]), 6),
            "enqueue_time_us": round(float(r["enqueue_time_us"]), 6),
            "wall_time_us": round(float(r["wall_time_us"]), 6),
            "useful_delivery_gbps": round(float(r["useful_delivery_gbps"]), 6),
            "sector_delivery_gbps": round(float(r["sector_delivery_gbps"]), 6),
            "temp_c": mean_temp_c,
            "clock_mhz": obs_clock_mhz,
            "checksum_u64": int(r["checksum_u64"]),
            "checksum_verified": True,
            "block_medians_us": [round(float(v), 6) for v in r["block_medians_us"]],
        }
        if clean_b["split"] == "calibration":
            cal_rows_b.append(clean_b)
        elif clean_b["split"] == "holdout":
            hold_rows_b.append(clean_b)
        else:
            ctrl_rows_b.append(clean_b)

    # Evaluate hardware-agnostic regime-local inverse-distance log-space predictor from pitched calibration
    # onto strictly held-out points (unseen working sets 512KiB & 2MiB, unseen S={13,26,52}, unseen offset=128B, stagger=3)
    cal_pitched_direct = [
        r
        for r in cal_rows_b
        if r["movement"] == "direct_global" and r["layout"] == "pitched_8192B"
    ]

    def _pred_holdout_bw(q_row: Mapping[str, Any]) -> float:
        # Match discrete regime (row_span_bytes, progress, residency_level), interpolate smoothly in
        # (log2(working_set_bytes), log2(realized_simultaneous_sharing))
        peers = [
            r
            for r in cal_pitched_direct
            if int(r["row_span_bytes"]) == int(q_row["row_span_bytes"])
            and str(r["progress"]) == str(q_row["progress"])
            and str(r["residency_level"]) == str(q_row["residency_level"])
        ]
        qx0 = math.log2(float(q_row["working_set_bytes"]))
        qx1 = math.log2(max(1.0, float(q_row["realized_simultaneous_sharing"])))
        w_sum = 0.0
        y_sum = 0.0
        for p in peers:
            dx0 = (math.log2(float(p["working_set_bytes"])) - qx0) / 1.0
            dx1 = (math.log2(max(1.0, float(p["realized_simultaneous_sharing"]))) - qx1) / 1.0
            d2 = dx0 * dx0 + dx1 * dx1
            w = 1.0 / (d2 + 1e-4)
            w_sum += w
            y_sum += w * math.log(max(1e-9, float(p["useful_delivery_gbps"])))
        return math.exp(y_sum / max(1e-12, w_sum))

    hold_apes: List[float] = []
    hold_preds: List[float] = []
    for hr in hold_rows_b:
        pred_bw = _pred_holdout_bw(hr)
        hold_preds.append(pred_bw)
        act_bw = float(hr["useful_delivery_gbps"])
        ape = abs(pred_bw - act_bw) / max(1e-9, act_bw)
        hold_apes.append(ape)
        hr["predicted_useful_delivery_gbps"] = round(pred_bw, 6)
        hr["ape"] = round(ape, 6)

    dir_total = 0
    dir_correct = 0
    for i in range(len(hold_rows_b)):
        for j in range(i + 1, len(hold_rows_b)):
            bi = float(hold_rows_b[i]["useful_delivery_gbps"])
            bj = float(hold_rows_b[j]["useful_delivery_gbps"])
            if max(bi, bj) / max(1e-9, min(bi, bj)) > 1.10:
                dir_total += 1
                if (hold_preds[i] - hold_preds[j]) * (bi - bj) > 0.0:
                    dir_correct += 1

    hold_med_ape = _quantile_sorted(hold_apes, 0.50)
    hold_p90_ape = _quantile_sorted(hold_apes, 0.90)
    hold_dir_acc = (dir_correct / dir_total) if dir_total > 0 else 1.0

    # Extract key physical summaries for P34-B
    peak_direct_pitched_row = max(cal_pitched_direct, key=lambda r: float(r["useful_delivery_gbps"]))
    peak_all_cal_row = max(cal_rows_b, key=lambda r: float(r["useful_delivery_gbps"]))
    peak_sector_row = max(cal_rows_b, key=lambda r: float(r["sector_delivery_gbps"]))

    ctrl_summary: Dict[str, Any] = {}
    for cr in ctrl_rows_b:
        key = f"{cr['control_tag']}__{cr['residency_level']}"
        ctrl_summary[key] = {
            "control_tag": cr["control_tag"],
            "residency_level": cr["residency_level"],
            "working_set_bytes": cr["working_set_bytes"],
            "distinct_working_set_bytes": cr["distinct_working_set_bytes"],
            "row_span_bytes": cr["row_span_bytes"],
            "layout": cr["layout"],
            "useful_delivery_gbps": cr["useful_delivery_gbps"],
            "sector_delivery_gbps": cr["sector_delivery_gbps"],
            "time_us": cr["time_us"],
        }

    return {
        "mean_temp_c": mean_temp_c,
        "observed_clock_mhz": obs_clock_mhz,
        "calibrated_clock64_ghz": round(float(raw["calibrated_clock64_ghz"]), 8),
        "p34a": {
            "target_arena_bytes": int(p34a["target_arena_bytes"]),
            "target_touched_bytes": int(p34a["target_touched_bytes"]),
            "target_sector_count": int(p34a["target_sector_count"]),
            "private_l1_flush_bytes": int(p34a["private_l1_flush_bytes"]),
            "pre_trial_l2_scrub_bytes": int(p34a["pre_trial_l2_scrub_bytes"]),
            "inferred_l2_survival_50pct_knee_bytes": round(median_knee_bytes, 2),
            "inferred_l2_survival_50pct_knee_mib": round(median_knee_bytes / (1024.0 * 1024.0), 4),
            "knees_by_regime": knees_by_regime,
            "matched_controls": {
                k: round(float(v), 6) for k, v in ctrls_a.items()
            },
            "sweep_rows": sweep_rows_a,
            "control_rows": control_rows_a,
        },
        "p34b": {
            "peak_pitched_direct_useful_gbps": peak_direct_pitched_row["useful_delivery_gbps"],
            "peak_pitched_direct_config": {
                "working_set_bytes": peak_direct_pitched_row["working_set_bytes"],
                "cta_sharing_label": peak_direct_pitched_row["cta_sharing_label"],
                "row_span_bytes": peak_direct_pitched_row["row_span_bytes"],
                "progress": peak_direct_pitched_row["progress"],
                "residency_level": peak_direct_pitched_row["residency_level"],
            },
            "peak_overall_cal_useful_gbps": peak_all_cal_row["useful_delivery_gbps"],
            "peak_overall_cal_sector_gbps": peak_sector_row["sector_delivery_gbps"],
            "holdout_validation": {
                "holdout_row_count": len(hold_rows_b),
                "median_ape": round(hold_med_ape, 6),
                "p90_ape": round(hold_p90_ape, 6),
                "directional_pairs_gt10pct": dir_total,
                "directional_accuracy_gt10pct": round(hold_dir_acc, 6),
                "passes_astra_gate": (hold_med_ape <= 0.10 and hold_p90_ape <= 0.20 and hold_dir_acc >= 0.90),
            },
            "calibration_rows": cal_rows_b,
            "holdout_rows": hold_rows_b,
            "control_rows": ctrl_rows_b,
            "control_summary": ctrl_summary,
        },
    }


def analyze_p01_graph_output(p01g_bundle: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate P01-Graph stateful verification protocol and build serial-chain replay response table."""
    raw = p01g_bundle["raw_output"]
    supported = bool(raw.get("graph_api_supported", False))
    stateful_ok = bool(raw.get("stateful_verified", False))

    if not supported or not stateful_ok:
        return {
            "status": "measured",
            "support": "unsupported",
            "topology": "serial_chain",
            "stateful_verified": False,
            "reason": str(raw.get("global_graph_error") or "MACA graph API unsupported or failed stateful check"),
            "node_counts_measured": [],
            "holdout_node_counts": [],
            "rows": [],
            "holdout_rows": [],
            "capture_us": None,
            "instantiate_us": None,
            "first_replay_us": None,
        }

    cal_rows: List[Dict[str, Any]] = []
    hold_rows: List[Dict[str, Any]] = []
    for r in raw["rows"]:
        sv = r["stateful_verification"]
        if not sv.get("passed", False):
            raise RuntimeError(f"Stateful verification failed on row {r['work_mode']} N={r['node_count']}: {sv}")

        entry = {
            "work_mode": str(r["work_mode"]),
            "node_count": int(r["node_count"]),
            "split": str(r["split"]),
            "topology": str(r["topology"]),
            "replay_batch_size": int(r["replay_batch_size"]),
            "stateful_verified": True,
            "captured_node_count": int(sv["captured_node_count"]),
            "no_eager_exec_during_capture": bool(sv["no_eager_exec_during_capture"]),
            "mutated_v2_all_nodes_exact": bool(sv["mutated_v2_all_nodes_exact"]),
            "mutated_v3_all_nodes_exact": bool(sv["mutated_v3_all_nodes_exact"]),
            "fused_ref_matches_exact": bool(sv["fused_ref_matches_exact"]),
            "final_v2_checksum_u64": int(sv["final_v2_checksum_u64"]),
            "final_v3_checksum_u64": int(sv["final_v3_checksum_u64"]),
            "capture_us": round(float(r["capture_median_us"]), 4),
            "instantiate_us": round(float(r["instantiate_median_us"]), 4),
            "first_replay_device_us": round(float(r["first_replay_device_median_us"]), 4),
            "first_replay_enqueue_us": round(float(r["first_replay_enqueue_median_us"]), 4),
            "first_replay_wall_us": round(float(r["first_replay_wall_median_us"]), 4),
            "physical_dag_pure_device_us": round(float(r["physical_dag_pure_device_us"]), 6),
            "graph_replay_batched_device_us": round(float(r["graph_replay_batched_device_us"]), 6),
            "graph_replay_batched_device_iqr_us": round(float(r["graph_replay_batched_device_iqr_us"]), 6),
            "graph_replay_batched_enqueue_us": round(float(r["graph_replay_batched_enqueue_us"]), 6),
            "graph_replay_batched_wall_us": round(float(r["graph_replay_batched_wall_us"]), 6),
            "graph_replay_isolated_device_us": round(float(r["graph_replay_isolated_device_us"]), 6),
            "graph_replay_isolated_enqueue_us": round(float(r["graph_replay_isolated_enqueue_us"]), 6),
            "graph_replay_isolated_wall_us": round(float(r["graph_replay_isolated_wall_us"]), 6),
            "eager_batched_device_us": round(float(r["eager_batched_device_us"]), 6),
            "eager_batched_device_iqr_us": round(float(r["eager_batched_device_iqr_us"]), 6),
            "eager_batched_enqueue_us": round(float(r["eager_batched_enqueue_us"]), 6),
            "eager_batched_wall_us": round(float(r["eager_batched_wall_us"]), 6),
            "eager_isolated_device_us": round(float(r["eager_isolated_device_us"]), 6),
            "eager_isolated_enqueue_us": round(float(r["eager_isolated_enqueue_us"]), 6),
            "eager_isolated_wall_us": round(float(r["eager_isolated_wall_us"]), 6),
            "delta_replay_over_physical_us": round(float(r["delta_replay_over_physical_us"]), 6),
            "delta_eager_over_physical_us": round(float(r["delta_eager_over_physical_us"]), 6),
            "delta_replay_vs_eager_device_us": round(float(r["delta_replay_vs_eager_device_us"]), 6),
        }
        if entry["split"] == "calibration":
            cal_rows.append(entry)
        else:
            hold_rows.append(entry)

    cal_rows.sort(key=lambda x: (x["work_mode"], x["node_count"]))
    hold_rows.sort(key=lambda x: (x["work_mode"], x["node_count"]))

    # Piecewise log2(node_count) empirical interpolation of delta_replay_over_physical_us & graph_replay_batched_device_us
    # evaluated strictly on held-out node counts {3, 6, 12, 24} (no forced linear assumption!)
    fitted_by_mode: Dict[str, Any] = {}
    for wm in ("near_empty", "work_bearing"):
        c_sub = sorted(
            (r for r in cal_rows if r["work_mode"] == wm),
            key=lambda x: int(x["node_count"]),
        )
        h_sub = sorted(
            (r for r in hold_rows if r["work_mode"] == wm),
            key=lambda x: int(x["node_count"]),
        )

        def _interp_delta(n_q: int) -> float:
            lq = math.log2(float(n_q))
            for idx in range(len(c_sub) - 1):
                n0 = int(c_sub[idx]["node_count"])
                n1 = int(c_sub[idx + 1]["node_count"])
                if n0 <= n_q <= n1:
                    l0 = math.log2(float(n0))
                    l1 = math.log2(float(n1))
                    t = 0.0 if l1 == l0 else (lq - l0) / (l1 - l0)
                    d0 = float(c_sub[idx]["delta_replay_over_physical_us"])
                    d1 = float(c_sub[idx + 1]["delta_replay_over_physical_us"])
                    return d0 * (1.0 - t) + d1 * t
            return float(c_sub[-1]["delta_replay_over_physical_us"])

        abs_errs: List[float] = []
        rel_errs: List[float] = []
        for hr in h_sub:
            pred_delta = _interp_delta(int(hr["node_count"]))
            pred_total = float(hr["physical_dag_pure_device_us"]) + pred_delta
            act_total = float(hr["graph_replay_batched_device_us"])
            a_err = abs(pred_total - act_total)
            r_err = a_err / max(1e-9, act_total)
            abs_errs.append(a_err)
            rel_errs.append(r_err)
            hr["predicted_delta_replay_us"] = round(pred_delta, 6)
            hr["predicted_graph_replay_device_us"] = round(pred_total, 6)
            hr["holdout_abs_err_us"] = round(a_err, 6)
            hr["holdout_ape"] = round(r_err, 6)

        fitted_by_mode[wm] = {
            "interpolation_rule": "piecewise_linear_in_log2_node_count",
            "calibration_knots": [
                {
                    "node_count": int(r["node_count"]),
                    "delta_replay_over_physical_us": r["delta_replay_over_physical_us"],
                    "graph_replay_batched_device_us": r["graph_replay_batched_device_us"],
                    "eager_batched_device_us": r["eager_batched_device_us"],
                }
                for r in c_sub
            ],
            "holdout_median_abs_err_us": round(_quantile_sorted(abs_errs, 0.50), 6),
            "holdout_max_abs_err_us": round(max(abs_errs) if abs_errs else 0.0, 6),
            "holdout_median_ape": round(_quantile_sorted(rel_errs, 0.50), 6),
        }

    lifecycle_by_nodes: Dict[str, Any] = {}
    for r in cal_rows:
        key = f"{r['work_mode']}_N{r['node_count']}"
        lifecycle_by_nodes[key] = {
            "capture_us": r["capture_us"],
            "instantiate_us": r["instantiate_us"],
            "first_replay_device_us": r["first_replay_device_us"],
            "first_replay_enqueue_us": r["first_replay_enqueue_us"],
            "first_replay_wall_us": r["first_replay_wall_us"],
        }

    ne_n1 = next(r for r in cal_rows if r["work_mode"] == "near_empty" and r["node_count"] == 1)
    ne_n32 = next(r for r in cal_rows if r["work_mode"] == "near_empty" and r["node_count"] == 32)

    return {
        "status": "measured",
        "support": "supported",
        "topology": "serial_chain",
        "allowed_topologies": ["serial_chain"],
        "multi_stream_dag_authorized": False,
        "stateful_verified": True,
        "empty_launch_floor_session_device_us": round(float(raw["empty_launch_floor_batched64_device_us"]), 6),
        "calibrated_work_bearing_mix_rounds": int(raw["calibrated_work_bearing_mix_rounds"]),
        "node_counts_measured": [1, 2, 4, 8, 16, 32],
        "holdout_node_counts": [3, 6, 12, 24],
        "capture_us": {
            "near_empty_1node_us": ne_n1["capture_us"],
            "near_empty_32node_us": ne_n32["capture_us"],
            "by_config": {k: v["capture_us"] for k, v in lifecycle_by_nodes.items()},
        },
        "instantiate_us": {
            "near_empty_1node_us": ne_n1["instantiate_us"],
            "near_empty_32node_us": ne_n32["instantiate_us"],
            "by_config": {k: v["instantiate_us"] for k, v in lifecycle_by_nodes.items()},
        },
        "first_replay_us": {
            "near_empty_1node_device_us": ne_n1["first_replay_device_us"],
            "near_empty_32node_device_us": ne_n32["first_replay_device_us"],
            "near_empty_1node_wall_us": ne_n1["first_replay_wall_us"],
            "near_empty_32node_wall_us": ne_n32["first_replay_wall_us"],
            "by_config": lifecycle_by_nodes,
        },
        "fitted_response": fitted_by_mode,
        "rows": cal_rows,
        "holdout_rows": hold_rows,
    }


def write_v1_2_archive_and_profile(
    p34_bundle: Mapping[str, Any],
    p01g_bundle: Mapping[str, Any],
    p34_analysis: Mapping[str, Any],
    p01g_analysis: Mapping[str, Any],
    *,
    archive_out_dir: Path = V1_2_ARCHIVE_DIR,
    profile_out_path: Path = V1_2_PROFILE_PATH,
) -> Dict[str, Any]:
    """Create immutable `c550_evidence_archive_v1_2/` and additive `c550_hw_profile_v1_2.json`."""
    # 1. Verify v1_1 files are 100% untouched before starting
    if sha256_file(V1_1_PROFILE_PATH) != EXPECTED_V1_1_HW_SHA256:
        raise RuntimeError("CRITICAL: c550_hw_profile_v1_1.json SHA-256 mismatch!")
    v1_1_rep = verify_archive(V1_1_ARCHIVE_DIR)
    if v1_1_rep.manifest_sha256 != EXPECTED_V1_1_ARCHIVE_SHA256:
        raise RuntimeError("CRITICAL: c550_evidence_archive_v1_1/manifest.json SHA-256 mismatch!")

    v1_1_archive = EvidenceArchive.load(V1_1_ARCHIVE_DIR)
    v1_1_profile = load_hardware_profile(V1_1_PROFILE_PATH, archive=v1_1_archive)
    compiler_ver = get_mxcc_version(DEFAULT_MXCC_PATH)

    # 2. Prepare clean v1_2 archive directory
    if archive_out_dir.exists():
        shutil.rmtree(archive_out_dir)
    raw_dir = archive_out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    p34_raw_json_bytes = (
        json.dumps(p34_bundle["raw_output"], indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    )
    p01g_raw_json_bytes = (
        json.dumps(p01g_bundle["raw_output"], indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    )
    p34_raw_rel = "raw/p34_l2_reuse_survival_raw.json"
    p01g_raw_rel = "raw/p01_graph_replay_raw.json"
    (archive_out_dir / p34_raw_rel).write_bytes(p34_raw_json_bytes)
    (archive_out_dir / p01g_raw_rel).write_bytes(p01g_raw_json_bytes)

    p34_raw_sha = hashlib.sha256(p34_raw_json_bytes).hexdigest()
    p01g_raw_sha = hashlib.sha256(p01g_raw_json_bytes).hexdigest()

    def _thaw_plain(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            return {str(k): _thaw_plain(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_thaw_plain(v) for v in obj]
        return obj

    host_meta = _thaw_plain(v1_1_archive.host_metadata)
    host_meta["profile_version"] = "1.2"
    host_meta["parent_archive_id"] = v1_1_archive.archive_id
    host_meta["parent_archive_manifest_sha256"] = v1_1_archive.manifest_sha256
    host_meta["parent_profile_sha256"] = EXPECTED_V1_1_HW_SHA256
    host_meta["raw_probe_artifacts"] = {
        p34_raw_rel: {
            "sha256": p34_raw_sha,
            "byte_length": len(p34_raw_json_bytes),
        },
        p01g_raw_rel: {
            "sha256": p01g_raw_sha,
            "byte_length": len(p01g_raw_json_bytes),
        },
    }

    writer = EvidenceArchiveWriter(
        archive_out_dir,
        archive_id="metax-c550-evidence-v1_2",
        target=v1_1_archive.target,
        environment=v1_1_archive.environment,
        host_metadata=host_meta,
    )

    # Carry forward all immutable v1_1 ProbeRecords so every inherited core/refinement evidence_id resolves
    writer.append_records(v1_1_archive.all_records())

    # Build new R3 ProbeRecords for P01-Graph and P34
    p01g_eids = (
        "p01.graph_replay.serial_chain_calibration",
        "p01.graph_replay.serial_chain_holdout",
        "p01.graph_replay.stateful_lifecycle",
    )
    p34_eids = (
        "p34.l2_survival.prime_interfere_probe",
        "p34.shared_delivery.pitched_calibration",
        "p34.shared_delivery.packed_and_controls",
        "p34.shared_delivery.holdout_validation",
    )

    p01g_clock_mhz = float(p34_analysis["observed_clock_mhz"])
    p01g_temps = tuple(float(x) for x in p01g_bundle["temperature_samples"]) or (35.0,)
    p34_temps = tuple(float(x) for x in p34_bundle["temperature_samples"]) or (35.0,)

    new_records: List[ProbeRecord] = [
        ProbeRecord(
            evidence_id="p01.graph_replay.serial_chain_calibration",
            probe_id="p01_graph_replay",
            source_hash=str(p01g_bundle["source_hash"]),
            binary_hash=str(p01g_bundle["binary_hash"]),
            compiler_version=compiler_ver,
            compile_flags=COMPILE_FLAGS,
            emitted_instruction_summary=p01g_bundle["emitted_summary"],
            resource_attributes=p01g_bundle["resource_summary"],
            correctness_result={
                "passed": bool(p01g_bundle["raw_output"]["all_verified"]),
                "stateful_verified": bool(p01g_analysis["stateful_verified"]),
                "calibration_rows": len(p01g_analysis["rows"]),
            },
            timing_samples=tuple(
                float(r["graph_replay_batched_device_us"]) for r in p01g_analysis["rows"]
            )
            or (0.0,),
            clock_samples=(p01g_clock_mhz,),
            temperature_samples=p01g_temps,
            cache_protocol="warm_steady_state_serial_chain_replay",
            payload={"calibration_rows": p01g_analysis["rows"], "fitted_response": p01g_analysis.get("fitted_response", {})},
        ),
        ProbeRecord(
            evidence_id="p01.graph_replay.serial_chain_holdout",
            probe_id="p01_graph_replay",
            source_hash=str(p01g_bundle["source_hash"]),
            binary_hash=str(p01g_bundle["binary_hash"]),
            compiler_version=compiler_ver,
            compile_flags=COMPILE_FLAGS,
            emitted_instruction_summary=p01g_bundle["emitted_summary"],
            resource_attributes=p01g_bundle["resource_summary"],
            correctness_result={
                "passed": bool(p01g_bundle["raw_output"]["all_verified"]),
                "stateful_verified": bool(p01g_analysis["stateful_verified"]),
                "holdout_rows": len(p01g_analysis["holdout_rows"]),
            },
            timing_samples=tuple(
                float(r["graph_replay_batched_device_us"]) for r in p01g_analysis["holdout_rows"]
            )
            or (0.0,),
            clock_samples=(p01g_clock_mhz,),
            temperature_samples=p01g_temps,
            cache_protocol="warm_steady_state_serial_chain_holdout",
            payload={"holdout_rows": p01g_analysis["holdout_rows"]},
        ),
        ProbeRecord(
            evidence_id="p01.graph_replay.stateful_lifecycle",
            probe_id="p01_graph_replay",
            source_hash=str(p01g_bundle["source_hash"]),
            binary_hash=str(p01g_bundle["binary_hash"]),
            compiler_version=compiler_ver,
            compile_flags=COMPILE_FLAGS,
            emitted_instruction_summary=p01g_bundle["emitted_summary"],
            resource_attributes=p01g_bundle["resource_summary"],
            correctness_result={
                "passed": bool(p01g_bundle["raw_output"]["all_verified"]),
                "stateful_verified": bool(p01g_analysis["stateful_verified"]),
            },
            timing_samples={
                "sentinel_pre_us": float(p01g_bundle["raw_output"]["sentinel_pre"]["current_median_us"]),
                "sentinel_post_us": float(p01g_bundle["raw_output"]["sentinel_post"]["current_median_us"]),
            },
            clock_samples=(p01g_clock_mhz,),
            temperature_samples=p01g_temps,
            cache_protocol="outside_timed_bracket_capture_instantiate_and_input_mutation",
            payload={
                "capture_us": p01g_analysis["capture_us"],
                "instantiate_us": p01g_analysis["instantiate_us"],
                "first_replay_us": p01g_analysis["first_replay_us"],
            },
        ),
        ProbeRecord(
            evidence_id="p34.l2_survival.prime_interfere_probe",
            probe_id="p34_l2_reuse_survival",
            source_hash=str(p34_bundle["source_hash"]),
            binary_hash=str(p34_bundle["binary_hash"]),
            compiler_version=compiler_ver,
            compile_flags=COMPILE_FLAGS,
            emitted_instruction_summary=p34_bundle["emitted_summary"],
            resource_attributes=p34_bundle["resource_summary"],
            correctness_result={
                "passed": True,
                "sweep_rows": len(p34_analysis["p34a"]["sweep_rows"]),
                "control_rows": len(p34_analysis["p34a"]["control_rows"]),
            },
            timing_samples=tuple(
                float(r["L_observed_median_ns"]) for r in p34_analysis["p34a"]["sweep_rows"]
            ),
            clock_samples=(p01g_clock_mhz,),
            temperature_samples=p34_temps,
            cache_protocol="pre_scrub_128mib_then_prime_32kib_evict_l1_64kib_interfere_single_pass_probe",
            payload=p34_analysis["p34a"],
        ),
        ProbeRecord(
            evidence_id="p34.shared_delivery.pitched_calibration",
            probe_id="p34_l2_reuse_survival",
            source_hash=str(p34_bundle["source_hash"]),
            binary_hash=str(p34_bundle["binary_hash"]),
            compiler_version=compiler_ver,
            compile_flags=COMPILE_FLAGS,
            emitted_instruction_summary=p34_bundle["emitted_summary"],
            resource_attributes=p34_bundle["resource_summary"],
            correctness_result={
                "passed": True,
                "all_checksums_verified": True,
                "all_sector_unions_verified": True,
            },
            timing_samples=tuple(
                float(r["time_us"])
                for r in p34_analysis["p34b"]["calibration_rows"]
                if r["layout"] == "pitched_8192B"
            ),
            clock_samples=(p01g_clock_mhz,),
            temperature_samples=p34_temps,
            cache_protocol="warm_l2_shared_block_pitched_8192B",
            payload={
                "rows": [
                    r
                    for r in p34_analysis["p34b"]["calibration_rows"]
                    if r["layout"] == "pitched_8192B"
                ]
            },
        ),
        ProbeRecord(
            evidence_id="p34.shared_delivery.packed_and_controls",
            probe_id="p34_l2_reuse_survival",
            source_hash=str(p34_bundle["source_hash"]),
            binary_hash=str(p34_bundle["binary_hash"]),
            compiler_version=compiler_ver,
            compile_flags=COMPILE_FLAGS,
            emitted_instruction_summary=p34_bundle["emitted_summary"],
            resource_attributes=p34_bundle["resource_summary"],
            correctness_result={
                "passed": True,
                "all_checksums_verified": True,
            },
            timing_samples=tuple(
                float(r["time_us"]) for r in p34_analysis["p34b"]["control_rows"]
            ),
            clock_samples=(p01g_clock_mhz,),
            temperature_samples=p34_temps,
            cache_protocol="matched_disjoint_l2_private_l1_shared_l2_and_rotating_128mib_cold_hbm",
            payload={
                "packed_rows": [
                    r
                    for r in p34_analysis["p34b"]["calibration_rows"]
                    if r["layout"] == "packed_aligned"
                ],
                "control_rows": p34_analysis["p34b"]["control_rows"],
                "control_summary": p34_analysis["p34b"]["control_summary"],
            },
        ),
        ProbeRecord(
            evidence_id="p34.shared_delivery.holdout_validation",
            probe_id="p34_l2_reuse_survival",
            source_hash=str(p34_bundle["source_hash"]),
            binary_hash=str(p34_bundle["binary_hash"]),
            compiler_version=compiler_ver,
            compile_flags=COMPILE_FLAGS,
            emitted_instruction_summary=p34_bundle["emitted_summary"],
            resource_attributes=p34_bundle["resource_summary"],
            correctness_result={
                "passed": True,
                "holdout_validation": p34_analysis["p34b"]["holdout_validation"],
            },
            timing_samples=tuple(
                float(r["time_us"]) for r in p34_analysis["p34b"]["holdout_rows"]
            ),
            clock_samples=(p01g_clock_mhz,),
            temperature_samples=p34_temps,
            cache_protocol="strict_unseen_working_set_sharing_offset_and_stagger_holdout",
            payload={
                "holdout_validation": p34_analysis["p34b"]["holdout_validation"],
                "holdout_rows": p34_analysis["p34b"]["holdout_rows"],
            },
        ),
    ]

    v1_2_manifest_sha = writer.append_records(new_records)
    v1_2_archive = EvidenceArchive.load(archive_out_dir)
    if v1_2_archive.manifest_sha256 != v1_2_manifest_sha:
        raise RuntimeError("v1_2 archive manifest SHA-256 verification mismatch")

    # 3. Assemble additive `c550_hw_profile_v1_2.json` from a deep copy of `v1_1`
    v1_2_dict = copy.deepcopy(v1_1_profile.to_dict())
    v1_2_dict["profile_id"] = "metax_c550_v1_2"
    v1_2_dict["evidence_archive"] = ArchiveReference(
        uri=f"{archive_out_dir.name}/manifest.json",
        sha256=v1_2_manifest_sha,
    ).to_dict()

    # Add `core["launch_floor"].value["graph_replay"]`
    lf_dict = v1_2_dict["core"]["launch_floor"]
    graph_replay_entry = dict(p01g_analysis)
    graph_replay_entry["evidence_ids"] = list(p01g_eids)
    lf_dict["value"]["graph_replay"] = graph_replay_entry
    lf_dict["coverage"] = {
        **dict(lf_dict.get("coverage") or {}),
        "profile_version": "1.2",
        "graph_replay_topology": "serial_chain",
        "graph_replay_calibration_nodes": [1, 2, 4, 8, 16, 32],
        "graph_replay_holdout_nodes": [3, 6, 12, 24],
    }
    existing_lf_eids = list(lf_dict.get("evidence_ids") or [])
    for eid in p01g_eids:
        if eid not in existing_lf_eids:
            existing_lf_eids.append(eid)
    lf_dict["evidence_ids"] = existing_lf_eids

    # Add `refinements["locality_domains"]` using EvidenceValue schema
    locality_ev = EvidenceValue(
        status="measured",
        support="supported",
        unit="composite",
        scope="l2_cache_spatial_reuse",
        value={
            "p34_survival_curve": {
                "target_arena_bytes": p34_analysis["p34a"]["target_arena_bytes"],
                "target_touched_bytes": p34_analysis["p34a"]["target_touched_bytes"],
                "target_sector_count": p34_analysis["p34a"]["target_sector_count"],
                "private_l1_flush_bytes": p34_analysis["p34a"]["private_l1_flush_bytes"],
                "pre_trial_l2_scrub_bytes": p34_analysis["p34a"]["pre_trial_l2_scrub_bytes"],
                "inferred_l2_survival_50pct_knee_bytes": p34_analysis["p34a"]["inferred_l2_survival_50pct_knee_bytes"],
                "inferred_l2_survival_50pct_knee_mib": p34_analysis["p34a"]["inferred_l2_survival_50pct_knee_mib"],
                "knees_by_regime": p34_analysis["p34a"]["knees_by_regime"],
                "rows": p34_analysis["p34a"]["sweep_rows"],
            },
            "p34_shared_block_delivery": {
                "peak_pitched_direct_useful_gbps": p34_analysis["p34b"]["peak_pitched_direct_useful_gbps"],
                "peak_pitched_direct_config": p34_analysis["p34b"]["peak_pitched_direct_config"],
                "peak_overall_cal_useful_gbps": p34_analysis["p34b"]["peak_overall_cal_useful_gbps"],
                "peak_overall_cal_sector_gbps": p34_analysis["p34b"]["peak_overall_cal_sector_gbps"],
                "holdout_validation": p34_analysis["p34b"]["holdout_validation"],
                "rows": p34_analysis["p34b"]["calibration_rows"],
                "holdout_rows": p34_analysis["p34b"]["holdout_rows"],
            },
            "controls": {
                "p34a_latency_controls_ns": p34_analysis["p34a"]["matched_controls"],
                "p34a_control_rows": p34_analysis["p34a"]["control_rows"],
                "p34b_bandwidth_controls": p34_analysis["p34b"]["control_summary"],
                "p34b_control_rows": p34_analysis["p34b"]["control_rows"],
            },
        },
        coverage={
            "profile_version": "1.2",
            "randomized_blocks": int(p34_bundle["raw_output"]["randomized_blocks"]),
            "p34a_competing_footprints_count": 16,
            "p34a_patterns": ["sequential", "permuted"],
            "p34a_concurrencies": ["low", "high"],
            "p34b_working_sets_bytes": [262144, 1048576, 4194304],
            "p34b_holdout_working_sets_bytes": [524288, 2097152],
            "p34b_cta_sharing_labels": ["1", "2", "4", "8", "16", "device_wide"],
            "p34b_holdout_cta_sharing_degrees": [13, 26, 52],
            "p34b_row_spans_bytes": [64, 128, 256],
            "p34b_layouts": ["pitched_8192B", "packed_aligned"],
            "p34b_movements": ["direct_global", "staged_shared"],
            "p34b_progress_modes": ["synchronized", "staggered"],
            "p34b_residency_levels": ["low_2cta_per_cu", "high_4cta_per_cu"],
            "vendor_4096_cubed_used_for_calibration": False,
        },
        uncertainty={
            "max_sentinel_relative_drift": round(float(p34_bundle["raw_output"]["max_sentinel_relative_drift"]), 6),
            "p34b_holdout_median_ape": p34_analysis["p34b"]["holdout_validation"]["median_ape"],
            "p34b_holdout_p90_ape": p34_analysis["p34b"]["holdout_validation"]["p90_ape"],
        },
        evidence_ids=p34_eids,
    )
    v1_2_dict["refinements"]["locality_domains"] = locality_ev.to_dict()

    # Validate round-trip through HardwareProfile.from_json + archive traceability + CompiledProfile
    v1_2_profile_candidate = HardwareProfile.from_dict(v1_2_dict, archive=v1_2_archive)
    v1_2_json_text = dump_hardware_profile_json(v1_2_profile_candidate, indent=2)
    reloaded = load_hardware_profile_json(v1_2_json_text, archive=v1_2_archive)
    validate_hardware_profile(reloaded, archive=v1_2_archive)
    ensure_compiled_profile(reloaded)

    profile_out_path.parent.mkdir(parents=True, exist_ok=True)
    profile_out_path.write_text(v1_2_json_text, encoding="utf-8")
    v1_2_profile_sha = sha256_file(profile_out_path)

    # Re-verify v1_1 SHA-256 untouched after writing v1_2
    if sha256_file(V1_1_PROFILE_PATH) != EXPECTED_V1_1_HW_SHA256:
        raise RuntimeError("CRITICAL: c550_hw_profile_v1_1.json modified!")
    if verify_archive(V1_1_ARCHIVE_DIR).manifest_sha256 != EXPECTED_V1_1_ARCHIVE_SHA256:
        raise RuntimeError("CRITICAL: c550_evidence_archive_v1_1 modified!")
    if (PROJECT_ROOT / "build").exists():
        raise RuntimeError("CRITICAL: gpu_perf_sim/build/ must NOT exist!")

    return {
        "v1_2_profile_path": str(profile_out_path),
        "v1_2_profile_sha256": v1_2_profile_sha,
        "v1_2_archive_dir": str(archive_out_dir),
        "v1_2_archive_manifest_sha256": v1_2_manifest_sha,
        "v1_1_profile_sha256_verified": EXPECTED_V1_1_HW_SHA256,
    }


def run_all(
    *,
    visible_gpu: int = 0,
    build_dir: Path = DEFAULT_TEMP_BUILD_DIR,
    blocks: int = 3,
    reps: int = 7,
    keep_temp_build: bool = False,
) -> Dict[str, Any]:
    """End-to-end compile, execute, verify, archive, and clean up `/tmp` build artifacts."""
    try:
        p01g_bundle = compile_and_run_probe(
            "p01_graph_replay",
            build_dir=build_dir,
            visible_gpu=visible_gpu,
            blocks=blocks,
            reps=reps,
        )
        p34_bundle = compile_and_run_probe(
            "p34_l2_reuse_survival",
            build_dir=build_dir,
            visible_gpu=visible_gpu,
            blocks=blocks,
            reps=reps,
        )

        # Cross-probe session sentinel consistency (<= 5%)
        sentinels = [
            float(p01g_bundle["raw_output"]["sentinel_pre"]["baseline_median_us"]),
            float(p01g_bundle["raw_output"]["sentinel_post"]["current_median_us"]),
            float(p34_bundle["raw_output"]["sentinel_pre"]["baseline_median_us"]),
            float(p34_bundle["raw_output"]["sentinel_post"]["current_median_us"]),
        ]
        s0 = sentinels[0]
        cross_drift = max(abs(x - s0) / s0 for x in sentinels)
        if cross_drift > 0.05:
            raise RuntimeError(f"Cross-probe sentinel drift {cross_drift:.4%} > 5%: {sentinels}")

        p34_analysis = analyze_p34_output(p34_bundle)
        p01g_analysis = analyze_p01_graph_output(p01g_bundle)
        artifacts = write_v1_2_archive_and_profile(
            p34_bundle,
            p01g_bundle,
            p34_analysis,
            p01g_analysis,
        )
        return {
            "artifacts": artifacts,
            "cross_probe_sentinel_max_drift": round(cross_drift, 6),
            "p01_graph_summary": {
                "support": p01g_analysis["support"],
                "stateful_verified": p01g_analysis["stateful_verified"],
                "fitted_response": p01g_analysis.get("fitted_response"),
                "capture_us": p01g_analysis.get("capture_us"),
                "instantiate_us": p01g_analysis.get("instantiate_us"),
            },
            "p34_summary": {
                "p34a_knee_mib": p34_analysis["p34a"]["inferred_l2_survival_50pct_knee_mib"],
                "p34a_knees_by_regime": p34_analysis["p34a"]["knees_by_regime"],
                "p34a_controls": p34_analysis["p34a"]["matched_controls"],
                "p34b_peak_pitched_direct_gbps": p34_analysis["p34b"]["peak_pitched_direct_useful_gbps"],
                "p34b_peak_pitched_config": p34_analysis["p34b"]["peak_pitched_direct_config"],
                "p34b_peak_overall_useful_gbps": p34_analysis["p34b"]["peak_overall_cal_useful_gbps"],
                "p34b_peak_overall_sector_gbps": p34_analysis["p34b"]["peak_overall_cal_sector_gbps"],
                "p34b_holdout_validation": p34_analysis["p34b"]["holdout_validation"],
            },
        }
    finally:
        if not keep_temp_build and build_dir.exists():
            shutil.rmtree(build_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU index for MACA_VISIBLE_DEVICES (default: 0)")
    parser.add_argument("--blocks", type=int, default=3, help="Number of randomized blocks (>= 3)")
    parser.add_argument("--reps", type=int, default=7, help="Timed repetitions per block")
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=DEFAULT_TEMP_BUILD_DIR,
        help="Temporary build directory outside gpu_perf_sim/ (default: /tmp/gpu_perf_sim_p34_p01_build)",
    )
    parser.add_argument("--keep-temp-build", action="store_true", help="Keep temporary binaries in /tmp build-dir")
    args = parser.parse_args()

    if args.blocks < 3:
        raise ValueError("--blocks must be >= 3")

    summary = run_all(
        visible_gpu=args.gpu,
        build_dir=args.build_dir,
        blocks=args.blocks,
        reps=args.reps,
        keep_temp_build=args.keep_temp_build,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
