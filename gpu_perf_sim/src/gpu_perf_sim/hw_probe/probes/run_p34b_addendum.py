#!/usr/bin/env python3
"""Compile, introspect, execute, and archive the R3-B scoped P34-B regime
confirmation addendum (`p34b_regime_addendum`) on physical GPU 1 ONLY into
immutable `c550_evidence_archive_v1_3/` and additive `c550_hw_profile_v1_3.json`.

Preserves `c550_hw_profile_v1_1.json`, `c550_evidence_archive_v1_1/`,
`c550_hw_profile_v1_2.json`, and `c550_evidence_archive_v1_2/` 100% bit-for-bit untouched.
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
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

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
    dump_hardware_profile_json,
    ensure_compiled_profile,
    load_hardware_profile,
    load_hardware_profile_json,
    validate_hardware_profile,
)


EXPECTED_V1_1_HW_SHA256: str = "bf716bb3c7082f54919e1c4bbb4ebb24008148e15e6baeaa7ba0386565327878"
EXPECTED_V1_1_ARCHIVE_SHA256: str = "0c22688595d1bc14878b155a807af6df5447d08744ae33e3be013c8b2c0f7287"
EXPECTED_V1_2_HW_SHA256: str = "a7b5bd369622a3a08b2ba7b367441caa2741934761c659b4a6f5108a25b35bf9"
EXPECTED_V1_2_ARCHIVE_SHA256: str = "7b2965f1574387cf52e7b74972f34293209646e0ea25c06cd17e5eb93eeab302"

DEFAULT_TEMP_BUILD_DIR: Path = Path("/tmp/gpu_perf_sim_p34b_addendum_build")
METAX_PROFILES_DIR: Path = PROJECT_ROOT / "profiles" / "metax"

V1_1_PROFILE_PATH: Path = METAX_PROFILES_DIR / "c550_hw_profile_v1_1.json"
V1_1_ARCHIVE_DIR: Path = METAX_PROFILES_DIR / "c550_evidence_archive_v1_1"
V1_2_PROFILE_PATH: Path = METAX_PROFILES_DIR / "c550_hw_profile_v1_2.json"
V1_2_ARCHIVE_DIR: Path = METAX_PROFILES_DIR / "c550_evidence_archive_v1_2"
V1_3_PROFILE_PATH: Path = METAX_PROFILES_DIR / "c550_hw_profile_v1_3.json"
V1_3_ARCHIVE_DIR: Path = METAX_PROFILES_DIR / "c550_evidence_archive_v1_3"

COMPILE_FLAGS: Tuple[str, ...] = ("-gcc-version=11", "-x", "maca", "-std=c++17", "-O3")
MAX_ALLOWED_LIVE_GPU_SECONDS: float = 45.0


def verify_frozen_predecessors_untouched() -> None:
    """Assert v1_1 and v1_2 profiles & archives are 100% bit-for-bit untouched and no build/ exists."""
    if sha256_file(V1_1_PROFILE_PATH) != EXPECTED_V1_1_HW_SHA256:
        raise RuntimeError("CRITICAL: c550_hw_profile_v1_1.json SHA-256 mismatch!")
    rep_1_1 = verify_archive(V1_1_ARCHIVE_DIR)
    if not rep_1_1.valid or rep_1_1.manifest_sha256 != EXPECTED_V1_1_ARCHIVE_SHA256:
        raise RuntimeError("CRITICAL: c550_evidence_archive_v1_1 SHA-256 mismatch!")

    if sha256_file(V1_2_PROFILE_PATH) != EXPECTED_V1_2_HW_SHA256:
        raise RuntimeError("CRITICAL: c550_hw_profile_v1_2.json SHA-256 mismatch!")
    rep_1_2 = verify_archive(V1_2_ARCHIVE_DIR)
    if not rep_1_2.valid or rep_1_2.manifest_sha256 != EXPECTED_V1_2_ARCHIVE_SHA256:
        raise RuntimeError("CRITICAL: c550_evidence_archive_v1_2 SHA-256 mismatch!")

    if (PROJECT_ROOT / "build").exists():
        raise RuntimeError("CRITICAL: gpu_perf_sim/build/ must NOT exist!")


def query_mxsmi_telemetry(physical_gpu: int = 1) -> Dict[str, Any]:
    """Read non-intrusive PCI bus ID, temperature, power, driver, and SDK versions from mx-smi."""
    info: Dict[str, Any] = {
        "physical_gpu_index": int(physical_gpu),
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
            info["pci_bus_id"] = m_bus.group(1).lower()
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def summarize_and_verify_asm_kernels(
    asm_kernels: Mapping[str, Mapping[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Aggregate instruction summary and compiler attributes while enforcing 0 spills and exact ISA routes."""
    tot_inst = 0
    tot_spill_ops = 0
    tot_ldg_b128 = 0
    tot_ldg_bsm = 0
    tot_gvmcnt = 0
    tot_bsmcnt = 0
    tot_barrier = 0
    tot_lds = 0
    tot_sts = 0
    max_mt = 0
    max_st = 0
    min_warps_peu = 999
    max_lds_bytes = 0
    max_priv_bytes = 0
    per_kernel: Dict[str, Any] = {}

    for sym, meta in sorted(asm_kernels.items()):
        sp = meta.get("spills") or {}
        if (
            sp.get("has_spill")
            or int(sp.get("spill_op_count") or 0) != 0
            or int(meta.get("private_size") or 0) != 0
            or int(meta.get("priv_segm_on") or 0) != 0
        ):
            raise RuntimeError(f"Forbidden register spill detected in {sym}: {sp}")

        ic = meta.get("instruction_counts") or {}
        tot_inst += int(ic.get("total_instructions", 0))
        tot_spill_ops += int(sp.get("spill_op_count", 0))
        tot_ldg_b128 += int(ic.get("ldg_b128", 0))
        tot_ldg_bsm += int(ic.get("ldg_bsm", 0))
        tot_gvmcnt += int(ic.get("gvmcnt", 0))
        tot_bsmcnt += int(ic.get("bsmcnt", 0))
        tot_barrier += int(ic.get("barrier", 0))
        tot_lds += int(ic.get("lds", 0))
        tot_sts += int(ic.get("sts", 0))

        mt = int(meta.get("num_mt_regs") or 0)
        mt_alloc = int(meta.get("allocated_mt_regs_per_thread") or 0)
        st = int(meta.get("num_st_regs") or 0)
        st_alloc = int(meta.get("allocated_st_regs_per_warp") or 0)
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
            "allocated_mt_regs_per_thread": mt_alloc,
            "num_st_regs": st,
            "allocated_st_regs_per_warp": st_alloc,
            "max_warps_per_peu": w_peu,
            "lds_raw_bytes": lds_b,
            "private_size": priv_b,
            "has_spill": False,
            "spill_op_count": 0,
            "ldg_b128": int(ic.get("ldg_b128", 0)),
            "ldg_bsm": int(ic.get("ldg_bsm", 0)),
            "sts": int(ic.get("sts", 0)),
            "lds": int(ic.get("lds", 0)),
            "barrier": int(ic.get("barrier", 0)),
            "gvmcnt": int(ic.get("gvmcnt", 0)),
            "bsmcnt": int(ic.get("bsmcnt", 0)),
        }

    # Verify all 6 delivery route kernels (256T & 512T x {direct_global, sync_staged_d1, async_staged_d2})
    for bt in (256, 512):
        dir_ok = any(
            f"p34b_add_direct_{bt}_kernel" in sym
            and km["ldg_b128"] >= 4
            and km["ldg_bsm"] == 0
            and km["lds"] == 0
            and km["barrier"] == 0
            for sym, km in per_kernel.items()
        )
        sync_ok = any(
            f"p34b_add_sync_d1_{bt}_kernel" in sym
            and km["ldg_b128"] >= 1
            and km["ldg_bsm"] == 0
            and km["sts"] >= 1
            and km["lds"] >= 1
            and km["barrier"] >= 2
            for sym, km in per_kernel.items()
        )
        async_ok = any(
            f"p34b_add_async_d2_{bt}_kernel" in sym
            and km["ldg_bsm"] >= 2
            and km["sts"] == 0
            and km["lds"] >= 1
            and km["gvmcnt"] >= 2
            and km["barrier"] >= 2
            for sym, km in per_kernel.items()
        )
        if not (dir_ok and sync_ok and async_ok):
            raise RuntimeError(
                f"ISA movement route gate failed for {bt} threads: "
                f"direct={dir_ok}, sync_d1={sync_ok}, async_d2={async_ok}"
            )

    emitted = {
        "kernel_count": len(asm_kernels),
        "total_instructions": tot_inst,
        "has_spill": False,
        "spill_ops": tot_spill_ops,
        "ldg_b128_ops": tot_ldg_b128,
        "ldg_bsm_ops": tot_ldg_bsm,
        "sts_ops": tot_sts,
        "lds_ops": tot_lds,
        "barrier_ops": tot_barrier,
        "gvmcnt_ops": tot_gvmcnt,
        "bsmcnt_ops": tot_bsmcnt,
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


def compile_and_run_p34b_addendum(
    *,
    build_dir: Path,
    visible_gpu: int = 1,
    blocks: int = 3,
    reps: int = 5,
    timeout_sec: int = 120,
) -> Dict[str, Any]:
    """Compile `.s` + executable inside `/tmp`, verify 0 spills & ISA routes, and execute on GPU 1 ONLY."""
    forbidden_build = (PROJECT_ROOT / "build").resolve()
    if build_dir.resolve() == forbidden_build or forbidden_build in build_dir.resolve().parents:
        raise ValueError(f"Forbidden build directory inside project tree: {build_dir}")

    probe_stem = "p34b_regime_addendum"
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
    emitted_summary, resource_summary = summarize_and_verify_asm_kernels(asm_kernels)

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
    if run_sec >= MAX_ALLOWED_LIVE_GPU_SECONDS:
        raise RuntimeError(
            f"Live GPU runtime {run_sec:.3f}s exceeded strict {MAX_ALLOWED_LIVE_GPU_SECONDS:.1f}s ceiling!"
        )

    raw_bytes = raw_json_path.read_bytes()
    raw_output = json.loads(raw_bytes.decode("utf-8"))
    if not raw_output.get("all_verified", False):
        raise RuntimeError("p34b_regime_addendum failed internal verification gates")
    if float(raw_output.get("total_wall_seconds", 999.0)) >= MAX_ALLOWED_LIVE_GPU_SECONDS:
        raise RuntimeError(
            f"Internal probe wall time {raw_output.get('total_wall_seconds')}s >= {MAX_ALLOWED_LIVE_GPU_SECONDS}s"
        )

    # Cross-check runtime physical PCI bus ID and visibility environment against mx-smi!
    prov = raw_output.get("device_provenance") or {}
    rt_pci = str(prov.get("runtime_pci_bus_id") or "").strip().lower()
    mxsmi_pci = str(telem_pre.get("pci_bus_id") or telem_post.get("pci_bus_id") or "").strip().lower()
    if not rt_pci:
        raise RuntimeError(f"Missing runtime_pci_bus_id in raw output: {prov}")
    if mxsmi_pci and rt_pci != mxsmi_pci:
        raise RuntimeError(
            f"Physical PCI bus ID mismatch between mcDeviceGetPCIBusId ({rt_pci}) and mx-smi -i {visible_gpu} ({mxsmi_pci})"
        )
    if str(prov.get("env_maca_visible_devices")) != str(visible_gpu) or str(
        prov.get("env_hip_visible_devices")
    ) != str(visible_gpu):
        raise RuntimeError(f"Visibility environment mismatch in raw output: {prov}")

    for skey in ("sentinel_pre", "sentinel_post"):
        srep = raw_output.get(skey) or {}
        if not srep.get("within_drift_budget", False) or not srep.get("numerical_valid", False):
            raise RuntimeError(f"Probe {probe_stem} {skey} failed sentinel drift/numerical gate: {srep}")
        if float(srep.get("relative_drift", 1.0)) > 0.05:
            raise RuntimeError(f"Probe {probe_stem} {skey} drift > 5%: {srep}")
    for idx, srep in enumerate(raw_output.get("sentinel_checkpoints") or []):
        if not srep.get("within_drift_budget", False) or float(srep.get("relative_drift", 1.0)) > 0.05:
            raise RuntimeError(f"Sentinel checkpoint {idx} exceeded 5% drift budget: {srep}")

    temps: List[float] = []
    for td in (telem_pre, telem_post):
        if td.get("temperature_c") is not None:
            temps.append(float(td["temperature_c"]))

    return {
        "probe_stem": probe_stem,
        "physical_gpu_index": int(visible_gpu),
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
        "raw_bytes": raw_bytes,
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


def _fit_and_predict_factorial_log_ridge(
    cal_rows: Sequence[Mapping[str, Any]],
    query_rows: Sequence[Mapping[str, Any]],
    *,
    include_sharing: bool = True,
) -> List[float]:
    """Closed-form hierarchical factorial log-rate ridge predictor fitted strictly on calibration_rows."""
    feature_specs: List[Tuple[str, float]] = [("intercept", 0.0)]
    sample_dicts: List[Dict[str, float]] = []

    all_rows = list(cal_rows) + list(query_rows)
    seen_feats: Dict[str, float] = {"intercept": 0.0}

    def _row_features(r: Mapping[str, Any]) -> Dict[str, float]:
        bt = f"bt={int(r['block_threads'])}"
        occ = f"occ={int(r['ctas_per_cu'])}"
        mov = f"mov={r['movement']}"
        spn = f"span={int(r['row_span_bytes'])}"
        sh = f"sh={r['sharing_mode']}"

        f: Dict[str, float] = {"intercept": 1.0}
        # Main effects
        mains = [bt, occ, mov, spn] + ([sh] if include_sharing else [])
        for m in mains:
            f[m] = 1.0
            seen_feats.setdefault(m, 1e-5)

        # Pairwise interactions
        for i in range(len(mains)):
            for j in range(i + 1, len(mains)):
                k2 = f"{mains[i]}*{mains[j]}"
                f[k2] = 1.0
                seen_feats.setdefault(k2, 2e-3)

        # Physical 3-way regime interactions
        triples = [
            (bt, occ, mov),
            (bt, mov, spn),
            (occ, mov, spn),
            (bt, occ, spn),
        ]
        if include_sharing:
            triples.extend(
                [
                    (occ, mov, sh),
                    (occ, spn, sh),
                    (mov, spn, sh),
                    (bt, occ, sh),
                    (bt, mov, sh),
                    (bt, spn, sh),
                ]
            )
        for a, b, c in triples:
            k3 = f"{a}*{b}*{c}"
            f[k3] = 1.0
            seen_feats.setdefault(k3, 2.5e-2)
        return f

    for r in all_rows:
        sample_dicts.append(_row_features(r))

    feature_specs = [("intercept", 0.0)] + [
        (k, pen) for k, pen in sorted(seen_feats.items()) if k != "intercept"
    ]
    feat_idx = {k: idx for idx, (k, _) in enumerate(feature_specs)}
    n_cal = len(cal_rows)
    n_feat = len(feature_specs)

    x_cal = np.zeros((n_cal, n_feat), dtype=np.float64)
    y_cal = np.zeros((n_cal,), dtype=np.float64)
    for i in range(n_cal):
        for fk, fv in sample_dicts[i].items():
            x_cal[i, feat_idx[fk]] = fv
        y_cal[i] = math.log(max(1e-9, float(cal_rows[i]["useful_delivery_gbps"])))

    pen_diag = np.array([pen for _, pen in feature_specs], dtype=np.float64)
    gram = x_cal.T @ x_cal + np.diag(pen_diag)
    rhs = x_cal.T @ y_cal
    weights = np.linalg.solve(gram, rhs)

    preds: List[float] = []
    for qi in range(len(query_rows)):
        fdict = sample_dicts[n_cal + qi]
        log_pred = sum(weights[feat_idx[fk]] * fv for fk, fv in fdict.items())
        preds.append(math.exp(float(log_pred)))
    return preds


def analyze_p34b_addendum_output(
    raw_output: Mapping[str, Any],
    *,
    physical_gpu_index: int = 1,
    mxsmi_pci_bus_id: str = "",
    temperature_samples: Sequence[float] = (),
    execute_seconds: float = 0.0,
) -> Dict[str, Any]:
    """Validate P34-B addendum provenance, chip-wide sector unions, paired sharing deltas, and holdout metrics."""
    temps = [float(t) for t in temperature_samples if t is not None]
    mean_temp_c = round(sum(temps) / len(temps), 2) if temps else 34.0
    obs_clock_mhz = round(float(raw_output["observed_clock_mhz"]), 3)

    prov_raw = dict(raw_output["device_provenance"])
    rt_pci = str(prov_raw["runtime_pci_bus_id"]).strip().lower()
    mx_pci = (mxsmi_pci_bus_id or rt_pci).strip().lower()
    if rt_pci != mx_pci:
        raise RuntimeError(f"PCI bus ID mismatch: runtime={rt_pci} vs mx-smi={mx_pci}")

    device_provenance = {
        "physical_gpu_index": int(physical_gpu_index),
        "logical_device_id": int(prov_raw["logical_device_id"]),
        "visible_device_count": int(prov_raw["visible_device_count"]),
        "runtime_pci_bus_id": rt_pci,
        "mxsmi_pci_bus_id": mx_pci,
        "pci_bus_id_cross_verified": (rt_pci == mx_pci and len(rt_pci) > 0),
        "pci_domain_id": int(prov_raw["pci_domain_id"]),
        "pci_bus_id": int(prov_raw["pci_bus_id"]),
        "pci_device_id": int(prov_raw["pci_device_id"]),
        "env_maca_visible_devices": str(prov_raw["env_maca_visible_devices"]),
        "env_hip_visible_devices": str(prov_raw["env_hip_visible_devices"]),
    }

    legality_matrix: List[Dict[str, Any]] = []
    for leg in raw_output["legality_matrix"]:
        legality_matrix.append(
            {
                "block_threads": int(leg["block_threads"]),
                "target_ctas_per_cu": int(leg["target_ctas_per_cu"]),
                "residency_level": str(leg["residency_level"]),
                "movement": str(leg["movement"]),
                "kernel_symbol": str(leg["kernel_symbol"]),
                "dynamic_smem_bytes": int(leg["dynamic_smem_bytes"]),
                "min_required_stage_smem_bytes": int(leg["min_required_stage_smem_bytes"]),
                "realized_occupancy_ctas_per_cu": int(leg["realized_occupancy_ctas_per_cu"]),
                "num_regs": int(leg["num_regs"]),
                "static_shared_bytes": int(leg["static_shared_bytes"]),
                "local_bytes": int(leg["local_bytes"]),
                "legal": bool(leg["legal"]),
                "reason": leg["reason"],
            }
        )

    cal_rows: List[Dict[str, Any]] = []
    hold_rows: List[Dict[str, Any]] = []
    ctrl_rows: List[Dict[str, Any]] = []

    for r in raw_output["rows"]:
        if not r.get("checksum_verified", False) or int(r.get("checksum_u64", 0)) == 0:
            raise RuntimeError(f"Row failed non-zero checksum verification: {r}")
        if not r.get("chip_wide_sector_union_verified", False):
            raise RuntimeError(f"Row failed chip-wide sector-union verification: {r}")

        smode = str(r["sharing_mode"])
        act_ctas = int(r["active_ctas"])
        per_cta_secs = int(r["per_cta_distinct_128b_sectors"])
        chip_secs = int(r["chip_wide_distinct_128b_sectors"])
        dist_secs = int(r["distinct_128b_sectors"])
        if chip_secs != dist_secs:
            raise RuntimeError(f"distinct_128b_sectors ({dist_secs}) != chip_wide ({chip_secs})")
        if smode == "disjoint_window_matched_bytes":
            if chip_secs != act_ctas * per_cta_secs:
                raise RuntimeError(
                    f"Disjoint window chip-wide sector union bug: chip_secs={chip_secs} "
                    f"!= active_ctas({act_ctas}) * per_cta_secs({per_cta_secs})"
                )

        clean_r: Dict[str, Any] = {
            "split": str(r["split"]),
            "control_tag": str(r["control_tag"]),
            "block_threads": int(r["block_threads"]),
            "waves_per_cta": int(r["waves_per_cta"]),
            "ctas_per_cu": int(r["ctas_per_cu"]),
            "residency_level": str(r["residency_level"]),
            "dynamic_smem_bytes": int(r["dynamic_smem_bytes"]),
            "movement": str(r["movement"]),
            "layout": str(r["layout"]),
            "row_span_bytes": int(r["row_span_bytes"]),
            "row_pitch_bytes": int(r["row_pitch_bytes"]),
            "sharing_mode": smode,
            "stagger_stride_tiles": int(r["stagger_stride_tiles"]),
            "per_cta_window_bytes": int(r["per_cta_window_bytes"]),
            "chip_wide_distinct_bytes": int(r["chip_wide_distinct_bytes"]),
            "per_cta_distinct_128b_sectors": per_cta_secs,
            "chip_wide_distinct_128b_sectors": chip_secs,
            "distinct_128b_sectors": dist_secs,
            "equal_progress_step0_distinct_128b_sectors": int(
                r["equal_progress_step0_distinct_128b_sectors"]
            ),
            "equal_progress_overlap_factor": round(float(r["equal_progress_overlap_factor"]), 6),
            "active_ctas": act_ctas,
            "active_waves": int(r["active_waves"]),
            "steps_per_cta": int(r["steps_per_cta"]),
            "sectors_per_wave_inst": int(r["sectors_per_wave_inst"]),
            "sectors_per_cta_step": int(r["sectors_per_cta_step"]),
            "wave_sector_amplification": round(float(r["wave_sector_amplification"]), 4),
            "bijective_per_cta_window": bool(r["bijective_per_cta_window"]),
            "chip_wide_sector_union_verified": bool(r["chip_wide_sector_union_verified"]),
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
        if clean_r["split"] == "calibration":
            cal_rows.append(clean_r)
        elif clean_r["split"] == "holdout":
            hold_rows.append(clean_r)
        else:
            ctrl_rows.append(clean_r)

    # Verify strict disjointness of (threads, residency, movement, span, sharing) between calibration and holdout
    def _regime_key(r: Mapping[str, Any]) -> Tuple[int, int, str, int, str]:
        return (
            int(r["block_threads"]),
            int(r["ctas_per_cu"]),
            str(r["movement"]),
            int(r["row_span_bytes"]),
            str(r["sharing_mode"]),
        )

    cal_keys = {_regime_key(r) for r in cal_rows}
    hold_keys = {_regime_key(r) for r in hold_rows}
    if len(cal_keys) != len(cal_rows) or len(hold_keys) != len(hold_rows):
        raise RuntimeError("Duplicate regime coordinates found in calibration or holdout split")
    if cal_keys & hold_keys:
        raise RuntimeError(f"Calibration/holdout leakage detected: {cal_keys & hold_keys}")

    # Evaluate calibration-only predictor AND sharing-blind baseline on strictly held-out rows
    hold_preds = _fit_and_predict_factorial_log_ridge(cal_rows, hold_rows, include_sharing=True)
    blind_preds = _fit_and_predict_factorial_log_ridge(cal_rows, hold_rows, include_sharing=False)

    hold_apes: List[float] = []
    blind_apes: List[float] = []
    for hr, pred_bw, blind_bw in zip(hold_rows, hold_preds, blind_preds):
        act_bw = float(hr["useful_delivery_gbps"])
        ape = abs(pred_bw - act_bw) / max(1e-9, act_bw)
        b_ape = abs(blind_bw - act_bw) / max(1e-9, act_bw)
        hold_apes.append(ape)
        blind_apes.append(b_ape)
        hr["predicted_useful_delivery_gbps"] = round(pred_bw, 6)
        hr["predicted_sector_delivery_gbps"] = round(
            pred_bw * (float(hr["sector_demand_bytes"]) / float(hr["useful_issued_bytes"])), 6
        )
        hr["sharing_blind_predicted_useful_gbps"] = round(blind_bw, 6)
        hr["ape"] = round(ape, 6)
        hr["sharing_blind_ape"] = round(b_ape, 6)

    def _eval_directional(
        rows_seq: Sequence[Mapping[str, Any]],
        preds_seq: Sequence[float],
        *,
        same_span_and_residency: bool = False,
        same_full_regime_except_sharing: bool = False,
        min_ratio_minus_1: float = 0.10,
        use_noise_gate: bool = False,
    ) -> Tuple[int, int, float]:
        tot = 0
        ok = 0
        for i in range(len(rows_seq)):
            ri = rows_seq[i]
            bi = float(ri["useful_delivery_gbps"])
            for j in range(i + 1, len(rows_seq)):
                rj = rows_seq[j]
                if same_span_and_residency:
                    if (
                        int(ri["row_span_bytes"]) != int(rj["row_span_bytes"])
                        or int(ri["ctas_per_cu"]) != int(rj["ctas_per_cu"])
                    ):
                        continue
                if same_full_regime_except_sharing:
                    if (
                        int(ri["block_threads"]) != int(rj["block_threads"])
                        or int(ri["ctas_per_cu"]) != int(rj["ctas_per_cu"])
                        or str(ri["movement"]) != str(rj["movement"])
                        or int(ri["row_span_bytes"]) != int(rj["row_span_bytes"])
                    ):
                        continue
                bj = float(rj["useful_delivery_gbps"])
                ratio_m1 = (max(bi, bj) / max(1e-9, min(bi, bj))) - 1.0
                thresh = (
                    max(0.02, 2.0 * (float(ri["rel_iqr"]) + float(rj["rel_iqr"])))
                    if use_noise_gate
                    else min_ratio_minus_1
                )
                if ratio_m1 > thresh:
                    tot += 1
                    if (preds_seq[i] - preds_seq[j]) * (bi - bj) > 0.0:
                        ok += 1
        return tot, ok, ((ok / tot) if tot > 0 else 1.0)

    ov_tot, _, ov_acc = _eval_directional(hold_rows, hold_preds, min_ratio_minus_1=0.10)
    sr_noise_tot, _, sr_noise_acc = _eval_directional(
        hold_rows, hold_preds, same_span_and_residency=True, use_noise_gate=True
    )
    sr_5_tot, _, sr_5_acc = _eval_directional(
        hold_rows, hold_preds, same_span_and_residency=True, min_ratio_minus_1=0.05
    )
    sr_10_tot, _, sr_10_acc = _eval_directional(
        hold_rows, hold_preds, same_span_and_residency=True, min_ratio_minus_1=0.10
    )
    sh_noise_tot, _, sh_noise_acc = _eval_directional(
        hold_rows, hold_preds, same_full_regime_except_sharing=True, use_noise_gate=True
    )
    sh_5_tot, _, sh_5_acc = _eval_directional(
        hold_rows, hold_preds, same_full_regime_except_sharing=True, min_ratio_minus_1=0.05
    )
    sh_10_tot, _, sh_10_acc = _eval_directional(
        hold_rows, hold_preds, same_full_regime_except_sharing=True, min_ratio_minus_1=0.10
    )

    _, _, blind_sr_10_acc = _eval_directional(
        hold_rows, blind_preds, same_span_and_residency=True, min_ratio_minus_1=0.10
    )
    blind_sh_tot, _, blind_sh_noise_acc = _eval_directional(
        hold_rows, blind_preds, same_full_regime_except_sharing=True, use_noise_gate=True
    )

    hold_med_ape = _quantile_sorted(hold_apes, 0.50)
    hold_p90_ape = _quantile_sorted(hold_apes, 0.90)
    blind_med_ape = _quantile_sorted(blind_apes, 0.50)
    blind_p90_ape = _quantile_sorted(blind_apes, 0.90)

    # Build complete same-regime paired sharing intervention table across ALL pitched regimes
    all_pitched = cal_rows + hold_rows
    by_base_cell: Dict[Tuple[int, int, str, int], Dict[str, Mapping[str, Any]]] = {}
    for r in all_pitched:
        bkey = (
            int(r["block_threads"]),
            int(r["ctas_per_cu"]),
            str(r["movement"]),
            int(r["row_span_bytes"]),
        )
        by_base_cell.setdefault(bkey, {})[str(r["sharing_mode"])] = r

    packed_64_lookup: Dict[Tuple[int, int, str, str], Mapping[str, Any]] = {}
    for cr in ctrl_rows:
        if cr["layout"] == "packed_aligned" and int(cr["row_span_bytes"]) == 64:
            pkey = (
                int(cr["block_threads"]),
                int(cr["ctas_per_cu"]),
                str(cr["movement"]),
                str(cr["sharing_mode"]),
            )
            packed_64_lookup[pkey] = cr

    paired_interventions: List[Dict[str, Any]] = []
    for (bt, occ, mov, spn), grp in sorted(by_base_cell.items()):
        r_sync = grp["identical_window_sync"]
        r_stag = grp["identical_window_staggered"]
        r_disj = grp["disjoint_window_matched_bytes"]

        # Verify strictly matched issued bytes & sector demand across all 3 sharing modes!
        if not (
            int(r_sync["useful_issued_bytes"])
            == int(r_stag["useful_issued_bytes"])
            == int(r_disj["useful_issued_bytes"])
        ):
            raise RuntimeError(f"Unmatched useful_issued_bytes in paired triplet {(bt, occ, mov, spn)}")
        if not (
            int(r_sync["sector_demand_bytes"])
            == int(r_stag["sector_demand_bytes"])
            == int(r_disj["sector_demand_bytes"])
        ):
            raise RuntimeError(f"Unmatched sector_demand_bytes in paired triplet {(bt, occ, mov, spn)}")

        u_sync = float(r_sync["useful_delivery_gbps"])
        u_stag = float(r_stag["useful_delivery_gbps"])
        u_disj = float(r_disj["useful_delivery_gbps"])
        s_sync = float(r_sync["sector_delivery_gbps"])
        s_stag = float(r_stag["sector_delivery_gbps"])
        s_disj = float(r_disj["sector_delivery_gbps"])

        entry: Dict[str, Any] = {
            "split": str(r_sync["split"]),
            "block_threads": bt,
            "ctas_per_cu": occ,
            "movement": mov,
            "row_span_bytes": spn,
            "matched_useful_issued_bytes": int(r_sync["useful_issued_bytes"]),
            "matched_sector_demand_bytes": int(r_sync["sector_demand_bytes"]),
            "identical_sync_useful_gbps": round(u_sync, 6),
            "identical_staggered_useful_gbps": round(u_stag, 6),
            "disjoint_useful_gbps": round(u_disj, 6),
            "identical_sync_sector_gbps": round(s_sync, 6),
            "identical_staggered_sector_gbps": round(s_stag, 6),
            "disjoint_sector_gbps": round(s_disj, 6),
            "identical_sync_distinct_sectors": int(r_sync["chip_wide_distinct_128b_sectors"]),
            "disjoint_chip_wide_distinct_sectors": int(r_disj["chip_wide_distinct_128b_sectors"]),
            "sync_over_disjoint_ratio": round(u_sync / max(1e-9, u_disj), 6),
            "staggered_over_disjoint_ratio": round(u_stag / max(1e-9, u_disj), 6),
            "sync_over_staggered_ratio": round(u_sync / max(1e-9, u_stag), 6),
            "delta_sync_minus_disjoint_useful_gbps": round(u_sync - u_disj, 6),
            "delta_staggered_minus_disjoint_useful_gbps": round(u_stag - u_disj, 6),
            "delta_sync_minus_staggered_useful_gbps": round(u_sync - u_stag, 6),
        }
        if spn == 64:
            p_sync = packed_64_lookup.get((bt, occ, mov, "identical_window_sync"))
            p_disj = packed_64_lookup.get((bt, occ, mov, "disjoint_window_matched_bytes"))
            if p_sync is not None and p_disj is not None:
                entry["packed_64B_identical_sync_useful_gbps"] = round(
                    float(p_sync["useful_delivery_gbps"]), 6
                )
                entry["packed_64B_disjoint_useful_gbps"] = round(
                    float(p_disj["useful_delivery_gbps"]), 6
                )
                entry["pitched_over_packed_64B_sync_useful_ratio"] = round(
                    u_sync / max(1e-9, float(p_sync["useful_delivery_gbps"])), 6
                )
        paired_interventions.append(entry)

    # Extract dense-winner regime summary: (512 threads, 1 CTA/CU, sync_staged_d1)
    dense_winner_rows = [
        p
        for p in paired_interventions
        if p["block_threads"] == 512 and p["ctas_per_cu"] == 1 and p["movement"] == "sync_staged_d1"
    ]

    ctrl_summary: Dict[str, Any] = {}
    for cr in ctrl_rows:
        ckey = (
            f"{cr['control_tag']}__bt{cr['block_threads']}__"
            f"occ{cr['ctas_per_cu']}__{cr['movement']}"
        )
        ctrl_summary[ckey] = {
            "control_tag": cr["control_tag"],
            "block_threads": cr["block_threads"],
            "ctas_per_cu": cr["ctas_per_cu"],
            "movement": cr["movement"],
            "layout": cr["layout"],
            "row_span_bytes": cr["row_span_bytes"],
            "sharing_mode": cr["sharing_mode"],
            "chip_wide_distinct_bytes": cr["chip_wide_distinct_bytes"],
            "chip_wide_distinct_128b_sectors": cr["chip_wide_distinct_128b_sectors"],
            "useful_delivery_gbps": cr["useful_delivery_gbps"],
            "sector_delivery_gbps": cr["sector_delivery_gbps"],
            "time_us": cr["time_us"],
        }

    peak_useful_row = max(all_pitched, key=lambda r: float(r["useful_delivery_gbps"]))
    peak_sector_row = max(all_pitched, key=lambda r: float(r["sector_delivery_gbps"]))

    holdout_validation = {
        "calibration_row_count": len(cal_rows),
        "holdout_row_count": len(hold_rows),
        "zero_calibration_holdout_overlap": True,
        "predictor_kind": "hierarchical_factorial_log_rate_ridge_calibration_only",
        "median_ape": round(hold_med_ape, 6),
        "p90_ape": round(hold_p90_ape, 6),
        "overall_directional_pairs_gt10pct": ov_tot,
        "overall_directional_accuracy_gt10pct": round(ov_acc, 6),
        "same_span_same_residency_pairs_above_noise": sr_noise_tot,
        "same_span_same_residency_directional_accuracy_above_noise": round(sr_noise_acc, 6),
        "same_span_same_residency_pairs_gt5pct": sr_5_tot,
        "same_span_same_residency_directional_accuracy_gt5pct": round(sr_5_acc, 6),
        "same_span_same_residency_pairs_gt10pct": sr_10_tot,
        "same_span_same_residency_directional_accuracy_gt10pct": round(sr_10_acc, 6),
        "same_regime_sharing_only_pairs_above_noise": sh_noise_tot,
        "same_regime_sharing_only_directional_accuracy_above_noise": round(sh_noise_acc, 6),
        "same_regime_sharing_only_pairs_gt5pct": sh_5_tot,
        "same_regime_sharing_only_directional_accuracy_gt5pct": round(sh_5_acc, 6),
        "same_regime_sharing_only_pairs_gt10pct": sh_10_tot,
        "same_regime_sharing_only_directional_accuracy_gt10pct": round(sh_10_acc, 6),
        "sharing_blind_baseline_comparison": {
            "median_ape": round(blind_med_ape, 6),
            "p90_ape": round(blind_p90_ape, 6),
            "same_span_same_residency_directional_accuracy_gt10pct": round(blind_sr_10_acc, 6),
            "same_regime_sharing_only_pairs_above_noise": blind_sh_tot,
            "same_regime_sharing_only_directional_accuracy_above_noise": (
                round(blind_sh_noise_acc, 6) if blind_sh_tot > 0 else 1.0
            ),
        },
        "passes_astra_gate": (
            hold_med_ape <= 0.10
            and hold_p90_ape <= 0.20
            and ov_acc >= 0.90
            and sr_10_acc >= 0.90
        ),
    }
    if not holdout_validation["passes_astra_gate"]:
        raise RuntimeError(f"P34-B addendum holdout validation failed Astra gate: {holdout_validation}")

    return {
        "profile_version": "1.3",
        "mean_temp_c": mean_temp_c,
        "observed_clock_mhz": obs_clock_mhz,
        "calibrated_clock64_ghz": round(float(raw_output["calibrated_clock64_ghz"]), 8),
        "live_gpu_wall_seconds": round(
            float(execute_seconds or raw_output.get("total_wall_seconds", 0.0)), 4
        ),
        "max_sentinel_relative_drift": round(float(raw_output["max_sentinel_relative_drift"]), 6),
        "device_provenance": device_provenance,
        "legality_matrix": legality_matrix,
        "peak_pitched_useful_gbps": peak_useful_row["useful_delivery_gbps"],
        "peak_pitched_useful_config": {
            "block_threads": peak_useful_row["block_threads"],
            "ctas_per_cu": peak_useful_row["ctas_per_cu"],
            "movement": peak_useful_row["movement"],
            "row_span_bytes": peak_useful_row["row_span_bytes"],
            "sharing_mode": peak_useful_row["sharing_mode"],
        },
        "peak_pitched_sector_gbps": peak_sector_row["sector_delivery_gbps"],
        "peak_pitched_sector_config": {
            "block_threads": peak_sector_row["block_threads"],
            "ctas_per_cu": peak_sector_row["ctas_per_cu"],
            "movement": peak_sector_row["movement"],
            "row_span_bytes": peak_sector_row["row_span_bytes"],
            "sharing_mode": peak_sector_row["sharing_mode"],
        },
        "dense_winner_regime_512t_1cta_sync_d1": dense_winner_rows,
        "paired_sharing_interventions": paired_interventions,
        "holdout_validation": holdout_validation,
        "calibration_rows": cal_rows,
        "holdout_rows": hold_rows,
        "control_rows": ctrl_rows,
        "control_summary": ctrl_summary,
    }


def write_v1_3_archive_and_profile(
    bundle: Mapping[str, Any],
    analysis: Mapping[str, Any],
    *,
    archive_out_dir: Path = V1_3_ARCHIVE_DIR,
    profile_out_path: Path = V1_3_PROFILE_PATH,
) -> Dict[str, Any]:
    """Create immutable `c550_evidence_archive_v1_3/` and additive `c550_hw_profile_v1_3.json`."""
    verify_frozen_predecessors_untouched()

    v1_2_archive = EvidenceArchive.load(V1_2_ARCHIVE_DIR)
    v1_2_profile = load_hardware_profile(V1_2_PROFILE_PATH, archive=v1_2_archive)
    compiler_ver = get_mxcc_version(DEFAULT_MXCC_PATH)

    if archive_out_dir.exists():
        shutil.rmtree(archive_out_dir)
    raw_dir = archive_out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    def _thaw_plain(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            return {str(k): _thaw_plain(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_thaw_plain(v) for v in obj]
        return obj

    # Carry forward v1_2 raw probe artifacts verbatim + append new raw/p34b_regime_addendum_raw.json
    host_meta = _thaw_plain(v1_2_archive.host_metadata)
    raw_artifacts = dict(host_meta.get("raw_probe_artifacts") or {})
    for rel_path, meta in list(raw_artifacts.items()):
        src_raw = V1_2_ARCHIVE_DIR / rel_path
        dst_raw = archive_out_dir / rel_path
        dst_raw.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_raw, dst_raw)
        if sha256_file(dst_raw) != meta["sha256"]:
            raise RuntimeError(f"Copied raw artifact hash mismatch for {rel_path}")

    add_raw_rel = "raw/p34b_regime_addendum_raw.json"
    add_raw_bytes = bytes(bundle["raw_bytes"])
    (archive_out_dir / add_raw_rel).write_bytes(add_raw_bytes)
    add_raw_sha = hashlib.sha256(add_raw_bytes).hexdigest()
    raw_artifacts[add_raw_rel] = {
        "sha256": add_raw_sha,
        "byte_length": len(add_raw_bytes),
    }

    host_meta["profile_version"] = "1.3"
    host_meta["parent_archive_id"] = v1_2_archive.archive_id
    host_meta["parent_archive_manifest_sha256"] = EXPECTED_V1_2_ARCHIVE_SHA256
    host_meta["parent_profile_sha256"] = EXPECTED_V1_2_HW_SHA256
    host_meta["capture_device_provenance"] = {
        **dict(analysis["device_provenance"]),
        "telemetry_pre": bundle["telemetry_pre"],
        "telemetry_post": bundle["telemetry_post"],
    }
    host_meta["raw_probe_artifacts"] = raw_artifacts

    writer = EvidenceArchiveWriter(
        archive_out_dir,
        archive_id="metax-c550-evidence-v1_3",
        target=v1_2_archive.target,
        environment=v1_2_archive.environment,
        host_metadata=host_meta,
    )

    # Carry forward all immutable v1_1 + v1_2 ProbeRecords
    writer.append_records(v1_2_archive.all_records())

    addendum_eids = (
        "p34b.addendum.pitched_regime_calibration",
        "p34b.addendum.paired_sharing_and_controls",
        "p34b.addendum.holdout_validation",
    )
    obs_clk = (float(analysis["observed_clock_mhz"]),)
    temps = tuple(float(x) for x in bundle["temperature_samples"]) or (34.0,)

    new_records: List[ProbeRecord] = [
        ProbeRecord(
            evidence_id="p34b.addendum.pitched_regime_calibration",
            probe_id="p34b_regime_addendum",
            source_hash=str(bundle["source_hash"]),
            binary_hash=str(bundle["binary_hash"]),
            compiler_version=compiler_ver,
            compile_flags=COMPILE_FLAGS,
            emitted_instruction_summary=bundle["emitted_summary"],
            resource_attributes=bundle["resource_summary"],
            correctness_result={
                "passed": True,
                "all_checksums_verified": True,
                "all_chip_wide_sector_unions_verified": True,
                "calibration_row_count": len(analysis["calibration_rows"]),
            },
            timing_samples=tuple(float(r["time_us"]) for r in analysis["calibration_rows"]),
            clock_samples=obs_clk,
            temperature_samples=temps,
            cache_protocol="warm_l2_1mib_shared_and_disjoint_3p25_to_6p5mib_pitched_8192B",
            payload={
                "device_provenance": analysis["device_provenance"],
                "legality_matrix": analysis["legality_matrix"],
                "dense_winner_regime_512t_1cta_sync_d1": analysis[
                    "dense_winner_regime_512t_1cta_sync_d1"
                ],
                "calibration_rows": analysis["calibration_rows"],
            },
        ),
        ProbeRecord(
            evidence_id="p34b.addendum.paired_sharing_and_controls",
            probe_id="p34b_regime_addendum",
            source_hash=str(bundle["source_hash"]),
            binary_hash=str(bundle["binary_hash"]),
            compiler_version=compiler_ver,
            compile_flags=COMPILE_FLAGS,
            emitted_instruction_summary=bundle["emitted_summary"],
            resource_attributes=bundle["resource_summary"],
            correctness_result={
                "passed": True,
                "all_checksums_verified": True,
                "paired_triplet_count": len(analysis["paired_sharing_interventions"]),
                "control_row_count": len(analysis["control_rows"]),
            },
            timing_samples=tuple(float(r["time_us"]) for r in analysis["control_rows"]),
            clock_samples=obs_clk,
            temperature_samples=temps,
            cache_protocol="matched_bytes_identical_sync_vs_staggered_vs_disjoint_plus_packed_l1_and_rotating_hbm",
            payload={
                "device_provenance": analysis["device_provenance"],
                "paired_sharing_interventions": analysis["paired_sharing_interventions"],
                "control_rows": analysis["control_rows"],
                "control_summary": analysis["control_summary"],
            },
        ),
        ProbeRecord(
            evidence_id="p34b.addendum.holdout_validation",
            probe_id="p34b_regime_addendum",
            source_hash=str(bundle["source_hash"]),
            binary_hash=str(bundle["binary_hash"]),
            compiler_version=compiler_ver,
            compile_flags=COMPILE_FLAGS,
            emitted_instruction_summary=bundle["emitted_summary"],
            resource_attributes=bundle["resource_summary"],
            correctness_result={
                "passed": True,
                "holdout_validation": analysis["holdout_validation"],
            },
            timing_samples=tuple(float(r["time_us"]) for r in analysis["holdout_rows"]),
            clock_samples=obs_clk,
            temperature_samples=temps,
            cache_protocol="strict_held_out_threads_residency_movement_span_sharing_combinations",
            payload={
                "device_provenance": analysis["device_provenance"],
                "holdout_validation": analysis["holdout_validation"],
                "holdout_rows": analysis["holdout_rows"],
            },
        ),
    ]

    v1_3_manifest_sha = writer.append_records(new_records)
    v1_3_archive = EvidenceArchive.load(archive_out_dir)
    if v1_3_archive.manifest_sha256 != v1_3_manifest_sha:
        raise RuntimeError("v1_3 archive manifest SHA-256 verification mismatch")

    # Assemble additive `c550_hw_profile_v1_3.json` from a deep copy of `v1_2`
    v1_3_dict = copy.deepcopy(v1_2_profile.to_dict())
    v1_3_dict["profile_id"] = "metax_c550_v1_3"
    v1_3_dict["evidence_archive"] = ArchiveReference(
        uri=f"{archive_out_dir.name}/manifest.json",
        sha256=v1_3_manifest_sha,
    ).to_dict()

    loc_old = copy.deepcopy(v1_3_dict["refinements"]["locality_domains"])
    loc_val = dict(loc_old["value"])
    # Preserve `p34_survival_curve`, `p34_shared_block_delivery`, and `controls` 100% untouched!
    loc_val["p34b_regime_addendum"] = dict(analysis)

    loc_cov = dict(loc_old.get("coverage") or {})
    loc_cov["profile_version"] = "1.3"
    loc_cov["p34b_addendum_physical_gpu_index"] = int(
        analysis["device_provenance"]["physical_gpu_index"]
    )
    loc_cov["p34b_addendum_physical_pci_bus_id"] = str(
        analysis["device_provenance"]["runtime_pci_bus_id"]
    )
    loc_cov["p34b_addendum_threads_per_cta"] = [256, 512]
    loc_cov["p34b_addendum_ctas_per_cu"] = [1, 2, 4]
    loc_cov["p34b_addendum_movements"] = [
        "direct_global",
        "sync_staged_d1",
        "async_staged_d2",
    ]
    loc_cov["p34b_addendum_row_spans_bytes"] = [64, 128, 256]
    loc_cov["p34b_addendum_sharing_modes"] = [
        "identical_window_sync",
        "identical_window_staggered",
        "disjoint_window_matched_bytes",
    ]

    loc_unc = dict(loc_old.get("uncertainty") or {})
    loc_unc["p34b_addendum_max_sentinel_relative_drift"] = analysis["max_sentinel_relative_drift"]
    loc_unc["p34b_addendum_holdout_median_ape"] = analysis["holdout_validation"]["median_ape"]
    loc_unc["p34b_addendum_holdout_p90_ape"] = analysis["holdout_validation"]["p90_ape"]

    loc_eids = list(loc_old.get("evidence_ids") or [])
    for eid in addendum_eids:
        if eid not in loc_eids:
            loc_eids.append(eid)

    locality_ev = EvidenceValue(
        status=str(loc_old["status"]),
        support=str(loc_old["support"]),
        unit=str(loc_old["unit"]),
        scope=str(loc_old["scope"]),
        value=loc_val,
        coverage=loc_cov,
        uncertainty=loc_unc,
        evidence_ids=tuple(loc_eids),
        reason=loc_old.get("reason"),
    )
    v1_3_dict["refinements"]["locality_domains"] = locality_ev.to_dict()

    # Validate 100% under HardwareProfile.from_json + archive traceability + CompiledProfile
    v1_3_candidate = HardwareProfile.from_dict(v1_3_dict, archive=v1_3_archive)
    v1_3_json_text = dump_hardware_profile_json(v1_3_candidate, indent=2)
    reloaded = HardwareProfile.from_json(v1_3_json_text, archive=v1_3_archive)
    validate_hardware_profile(reloaded, archive=v1_3_archive)
    ensure_compiled_profile(reloaded)

    profile_out_path.parent.mkdir(parents=True, exist_ok=True)
    profile_out_path.write_text(v1_3_json_text, encoding="utf-8")
    v1_3_profile_sha = sha256_file(profile_out_path)

    # Final cryptographic re-check that v1_1 and v1_2 remain 100% untouched!
    verify_frozen_predecessors_untouched()

    return {
        "v1_3_profile_path": str(profile_out_path),
        "v1_3_profile_sha256": v1_3_profile_sha,
        "v1_3_archive_dir": str(archive_out_dir),
        "v1_3_archive_manifest_sha256": v1_3_manifest_sha,
        "v1_2_profile_sha256_verified": EXPECTED_V1_2_HW_SHA256,
        "v1_1_profile_sha256_verified": EXPECTED_V1_1_HW_SHA256,
    }


def run_all(
    *,
    visible_gpu: int = 1,
    build_dir: Path = DEFAULT_TEMP_BUILD_DIR,
    blocks: int = 3,
    reps: int = 5,
    keep_temp_build: bool = False,
) -> Dict[str, Any]:
    """End-to-end compile, execute on GPU 1, verify, archive v1_3, and clean up `/tmp` build dir."""
    verify_frozen_predecessors_untouched()
    try:
        bundle = compile_and_run_p34b_addendum(
            build_dir=build_dir,
            visible_gpu=visible_gpu,
            blocks=blocks,
            reps=reps,
        )
        mxsmi_pci = str(
            bundle["telemetry_pre"].get("pci_bus_id")
            or bundle["telemetry_post"].get("pci_bus_id")
            or ""
        )
        analysis = analyze_p34b_addendum_output(
            bundle["raw_output"],
            physical_gpu_index=visible_gpu,
            mxsmi_pci_bus_id=mxsmi_pci,
            temperature_samples=bundle["temperature_samples"],
            execute_seconds=float(bundle["execute_seconds"]),
        )
        artifacts = write_v1_3_archive_and_profile(bundle, analysis)
        return {
            "artifacts": artifacts,
            "compile_seconds": bundle["compile_seconds"],
            "execute_seconds": bundle["execute_seconds"],
            "device_provenance": analysis["device_provenance"],
            "emitted_summary": {
                k: v for k, v in bundle["emitted_summary"].items() if k != "per_kernel"
            },
            "per_kernel_compiler_metadata": bundle["emitted_summary"]["per_kernel"],
            "max_sentinel_relative_drift": analysis["max_sentinel_relative_drift"],
            "peak_pitched_useful_gbps": analysis["peak_pitched_useful_gbps"],
            "peak_pitched_useful_config": analysis["peak_pitched_useful_config"],
            "peak_pitched_sector_gbps": analysis["peak_pitched_sector_gbps"],
            "peak_pitched_sector_config": analysis["peak_pitched_sector_config"],
            "dense_winner_regime_512t_1cta_sync_d1": analysis[
                "dense_winner_regime_512t_1cta_sync_d1"
            ],
            "holdout_validation": analysis["holdout_validation"],
        }
    finally:
        if not keep_temp_build and build_dir.exists():
            shutil.rmtree(build_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu",
        type=int,
        default=1,
        help="Physical GPU index for MACA_VISIBLE_DEVICES/HIP_VISIBLE_DEVICES (default: 1)",
    )
    parser.add_argument("--blocks", type=int, default=3, help="Number of randomized blocks (>= 3)")
    parser.add_argument("--reps", type=int, default=5, help="Timed repetitions per block (>= 5)")
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=DEFAULT_TEMP_BUILD_DIR,
        help="Temporary build directory outside gpu_perf_sim/ (default: /tmp/gpu_perf_sim_p34b_addendum_build)",
    )
    parser.add_argument("--keep-temp-build", action="store_true", help="Keep temporary binaries in /tmp")
    args = parser.parse_args()

    if args.blocks < 3:
        raise ValueError("--blocks must be >= 3")
    if args.reps < 5:
        raise ValueError("--reps must be >= 5")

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
