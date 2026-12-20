"""Phase 1 Wave 2 P3 runner: memory bandwidth, cache hierarchy, transaction response,
loaded dependent-chase latency, and concurrent memory locality (Fields 19-23 + Gates G7 & G8).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from gpu_perf_sim.hw_probe.archive import ProbeRecord
from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import (
    compile_maca_binary,
    compile_xcore1000_assembly,
    get_mxcc_version,
    parse_xcore1000_asm_file,
    sha256_file,
)
from gpu_perf_sim.op_sim.profile import (
    CurvePayload,
    EvidenceValue,
    HardwareProfile,
    ProfileRefinements,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = PROJECT_ROOT / "src"
PROBES_DIR = Path(__file__).resolve().parent
DEFAULT_BUILD_DIR = PROJECT_ROOT / "build" / "phase1_p3_v1_1"
DEFAULT_OUT_JSON = PROJECT_ROOT / "build" / "phase1_capture" / "part_p3_v1_1.json"

P3_PROBE_NAMES: Tuple[str, ...] = (
    "p30_stream_cache",
    "p31_transactions",
    "p32_loaded_chase",
    "p33_memory_parallelism",
)

_GVMCNT_ARG_RE = re.compile(r"\bgvmcnt\s*\(\s*(\d+)\s*\)")


def query_gpu_telemetry(physical_gpu_id: str) -> Dict[str, Any]:
    """Read non-invasive temperature, clock, power, and driver info from mx-smi if available."""
    out: Dict[str, Any] = {
        "temperature_c": None,
        "clock_mhz": None,
        "driver_version": "",
        "sdk_version": "",
        "pci_bus_id": "",
    }
    if not physical_gpu_id.isdigit():
        return out
    try:
        res = subprocess.run(
            ["mx-smi", "-i", physical_gpu_id],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        txt = res.stdout or ""
        m_drv = re.search(r"Kernel Mode Driver Version:\s*([0-9A-Za-z._-]+)", txt)
        if m_drv:
            out["driver_version"] = m_drv.group(1)
        m_sdk = re.search(r"MACA Version:\s*([0-9A-Za-z._-]+)", txt)
        if m_sdk:
            out["sdk_version"] = m_sdk.group(1)
        m_temp = re.search(r"\|\s*\d+W\s*/\s*\d+W\s*\|\s*(\d+)C\b", txt)
        if m_temp:
            out["temperature_c"] = float(m_temp.group(1))
        m_bus = re.search(r"\b([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.\d)\b", txt)
        if m_bus:
            out["pci_bus_id"] = m_bus.group(1)
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def analyze_p33_gvmcnt_bursts(asm_text: str) -> Dict[int, Dict[str, Any]]:
    """Verify emitted load width (`ldg_b128`) and outstanding wait depth (`arrive gvmcnt(k)`) for Q in {1,2,4,8}."""
    report: Dict[int, Dict[str, Any]] = {}
    for q in (1, 2, 4, 8):
        m = re.search(rf"^([A-Za-z0-9_.$]*p33_stream_kernelILi{q}EE[A-Za-z0-9_.$]*):.*$", asm_text, re.M)
        if not m:
            raise RuntimeError(f"Failed to locate p33_stream_kernel<{q}> symbol in assembly")
        sym = m.group(1)
        end_m = re.search(rf"^\s*\.size\s+{re.escape(sym)}\s*,", asm_text[m.start() :], re.M)
        body = asm_text[m.start() : (m.start() + end_m.start() if end_m else len(asm_text))]

        cur_burst = 0
        max_burst = 0
        ldg_b128_total = 0
        other_ldg_total = 0
        gvmcnt_args: List[int] = []

        for raw_ln in body.splitlines():
            s = raw_ln.split(";", 1)[0].strip()
            if not s or s.startswith(".") or s.endswith(":"):
                if s.endswith(":"):
                    cur_burst = 0
                continue
            tok = s.replace(",", " ").split()[0]
            if tok == "ldg_b128":
                ldg_b128_total += 1
                cur_burst += 1
                max_burst = max(max_burst, cur_burst)
            elif tok.startswith("ldg_"):
                other_ldg_total += 1
            gm = _GVMCNT_ARG_RE.search(s)
            if gm:
                gvmcnt_args.append(int(gm.group(1)))
                cur_burst = 0

        max_gvm_arg = max(gvmcnt_args) if gvmcnt_args else -1
        verified = (
            max_burst == q
            and max_gvm_arg == (q - 1)
            and ldg_b128_total == q
            and other_ldg_total == 0
        )
        report[q] = {
            "symbol": sym,
            "q_groups": q,
            "ldg_b128_count": ldg_b128_total,
            "non_128b_ldg_count": other_ldg_total,
            "max_consecutive_ldg_b128_before_wait": max_burst,
            "gvmcnt_wait_args": gvmcnt_args,
            "max_gvmcnt_wait_arg": max_gvm_arg,
            "verified_exact_inflight_depth": verified,
        }
    return report


def infer_cache_transitions(cache_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Infer empirical L1 and L2 transition boundaries from latency and bandwidth step derivatives."""
    ordered = sorted(cache_rows, key=lambda r: int(r["working_set_bytes"]))
    if len(ordered) < 4:
        return {}

    # 1. L1 latency knee: steepest log-latency jump in [4 KiB .. 256 KiB]
    l1_candidates = [r for r in ordered if int(r["working_set_bytes"]) <= 256 * 1024]
    best_l1_jump = -1.0
    l1_capacity_bytes = int(l1_candidates[0]["working_set_bytes"])
    for i in range(len(l1_candidates) - 1):
        lat0 = float(l1_candidates[i]["chase_latency_ns_clock64"])
        lat1 = float(l1_candidates[i + 1]["chase_latency_ns_clock64"])
        ratio = lat1 / max(1e-9, lat0)
        if ratio > best_l1_jump:
            best_l1_jump = ratio
            l1_capacity_bytes = int(l1_candidates[i]["working_set_bytes"])

    # 2. L2 streaming bandwidth midpoint between warm-cache plateau (<= 2 MiB) and HBM plateau (>= 32 MiB)
    warm_bws = sorted(
        float(r["streaming_read_bandwidth_gbps"])
        for r in ordered
        if 16 * 1024 <= int(r["working_set_bytes"]) <= 2 * 1024 * 1024
    )
    hbm_bws = sorted(
        float(r["streaming_read_bandwidth_gbps"])
        for r in ordered
        if int(r["working_set_bytes"]) >= 32 * 1024 * 1024
    )
    cache_plateau_bw = warm_bws[len(warm_bws) // 2] if warm_bws else 0.0
    hbm_plateau_bw = hbm_bws[len(hbm_bws) // 2] if hbm_bws else 0.0
    mid_bw = 0.5 * (cache_plateau_bw + hbm_plateau_bw)

    l2_midpoint_bytes = 8 * 1024 * 1024
    best_mid_dist = 1e30
    for r in ordered:
        ws = int(r["working_set_bytes"])
        if 1024 * 1024 <= ws <= 32 * 1024 * 1024:
            dist = abs(float(r["streaming_read_bandwidth_gbps"]) - mid_bw)
            if dist < best_mid_dist:
                best_mid_dist = dist
                l2_midpoint_bytes = ws

    l1_lat_rows = [
        float(r["chase_latency_ns_clock64"])
        for r in ordered
        if int(r["working_set_bytes"]) <= l1_capacity_bytes
    ]
    l2_local_rows = [
        float(r["chase_latency_ns_clock64"])
        for r in ordered
        if l1_capacity_bytes * 2 <= int(r["working_set_bytes"]) <= 512 * 1024
    ]
    hbm_lat_rows = [
        float(r["chase_latency_ns_clock64"])
        for r in ordered
        if 16 * 1024 * 1024 <= int(r["working_set_bytes"]) <= 64 * 1024 * 1024
    ]

    return {
        "inferred_l1_capacity_bytes": l1_capacity_bytes,
        "inferred_l2_bandwidth_midpoint_bytes": l2_midpoint_bytes,
        "cache_streaming_plateau_gbps": cache_plateau_bw,
        "hbm_streaming_plateau_gbps": hbm_plateau_bw,
        "l1_chase_latency_ns": l1_lat_rows[len(l1_lat_rows) // 2] if l1_lat_rows else 0.0,
        "mid_cache_chase_latency_ns": l2_local_rows[len(l2_local_rows) // 2] if l2_local_rows else 0.0,
        "hbm_chase_latency_ns": hbm_lat_rows[len(hbm_lat_rows) // 2] if hbm_lat_rows else 0.0,
    }


def infer_transaction_model(
    p31_rows: Sequence[Mapping[str, Any]],
    evidence_ids: Sequence[str],
) -> Dict[str, Any]:
    """Infer Tier-2 `transaction_model` (`status='inferred'`) from stride-plateau knees & alignment offsets."""
    rot_4b = [
        r
        for r in p31_rows
        if r["working_set_mode"] == "rotating"
        and r["pattern"] == "affine"
        and int(r["element_bytes"]) == 4
        and int(r["active_lanes"]) == 64
    ]

    def _infer_for_op(op: str) -> Dict[str, Any]:
        by_stride = {
            int(r["stride_elements"]): float(r["useful_bandwidth_gbps"])
            for r in rot_4b
            if r["op"] == op and int(r["delta_bytes"]) == 0 and int(r["stride_elements"]) >= 1
        }
        by_delta = {
            int(r["delta_bytes"]): float(r["useful_bandwidth_gbps"])
            for r in rot_4b
            if r["op"] == op and int(r["stride_elements"]) == 1
        }

        # Criterion 1: stride doubling plateau knee (step_bytes = stride * 4)
        # While step_bytes < sector_bytes, doubling stride doubles touched sectors (~0.5x BW).
        # Once step_bytes >= sector_bytes, every lane already occupies its own sector (~0.85-1.0x BW).
        stride_knee_bytes = 128
        stride_ratios: Dict[str, float] = {}
        for s in (1, 2, 4, 8, 16, 32):
            if s in by_stride and (2 * s) in by_stride and by_stride[s] > 0:
                ratio = by_stride[2 * s] / by_stride[s]
                stride_ratios[f"{s * 4}B_to_{2 * s * 4}B"] = ratio
        for cand_sec in (32, 64, 128):
            s = cand_sec // 4
            if s in by_stride and (2 * s) in by_stride:
                if (by_stride[2 * s] / max(1e-9, by_stride[s])) >= 0.75:
                    stride_knee_bytes = cand_sec
                    break

        # Criterion 2: alignment periodicity recovery delta where BW(delta) / BW(0) >= 0.95
        base_bw = by_delta.get(0, 0.0)
        align_recover_bytes = 128
        delta_ratios: Dict[str, float] = {}
        for d in sorted(by_delta.keys()):
            if base_bw > 0:
                delta_ratios[f"{d}B"] = by_delta[d] / base_bw
        for cand_d in (32, 64, 128):
            if cand_d in by_delta and base_bw > 0 and (by_delta[cand_d] / base_bw) >= 0.95:
                align_recover_bytes = cand_d
                break

        inferred_bytes = (
            stride_knee_bytes
            if stride_knee_bytes == align_recover_bytes
            else max(stride_knee_bytes, align_recover_bytes)
        )
        misaligned_penalty = (
            (base_bw / max(1e-9, by_delta[4])) if (4 in by_delta and base_bw > 0) else 1.0
        )
        return {
            "inferred_sector_bytes": inferred_bytes,
            "stride_plateau_sector_bytes": stride_knee_bytes,
            "alignment_period_sector_bytes": align_recover_bytes,
            "criteria_agree": (stride_knee_bytes == align_recover_bytes),
            "coalesced_4b_bandwidth_gbps": base_bw,
            "misaligned_4b_penalty_ratio": misaligned_penalty,
            "stride_doubling_bw_ratios": stride_ratios,
            "alignment_offset_bw_ratios": delta_ratios,
        }

    read_inf = _infer_for_op("read")
    write_inf = _infer_for_op("write")

    return {
        "status": "inferred",
        "support": "supported",
        "read_sector_bytes": read_inf["inferred_sector_bytes"],
        "write_sector_bytes": write_inf["inferred_sector_bytes"],
        "asymmetric_read_write_granularity": (
            read_inf["inferred_sector_bytes"] != write_inf["inferred_sector_bytes"]
        ),
        "partial_write_sector_amplification_ratio": write_inf["misaligned_4b_penalty_ratio"],
        "read_analysis": read_inf,
        "write_analysis": write_inf,
        "evidence_ids": list(evidence_ids),
    }


def _solve_linear_system(mat: List[List[float]], rhs: List[float]) -> List[float]:
    """Pure-Python Gaussian elimination with partial pivoting."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-15:
            continue
        inv_d = 1.0 / diag
        for j in range(col, n + 1):
            aug[col][j] *= inv_d
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _concurrency_only_features(row: Mapping[str, Any]) -> List[float]:
    return [
        1.0 if row["working_set_mode"] == "warm" else 0.0,
        math.log2(max(1.0, float(row["useful_bytes"]))),
        math.log2(max(1.0, float(row["active_waves_device"]))),
        math.log2(max(1.0, float(row["load_groups_q"]))),
    ]


def _locality_regime_features(row: Mapping[str, Any]) -> List[float]:
    wq = max(1.0, float(row["active_waves_device"]) * float(row["load_groups_q"]))
    d2k = max(1.0, float(row["D_2KiB"]))
    d8k = max(1.0, float(row["D_8KiB"]))
    d64k = max(1.0, float(row["D_64KiB"]))
    return [
        1.0 if row["working_set_mode"] == "warm" else 0.0,
        math.log2(max(1.0, float(row["useful_bytes"]))),
        math.log2(max(1.0, float(row["active_waves_device"]))),
        math.log2(max(1.0, float(row["load_groups_q"]))),
        math.log2(max(1.0, float(row["cta_span_bytes"]))),
        math.log2(max(1.0, float(row["row_pitch_bytes"]))),
        math.log2(d2k / wq),
        math.log2(d8k / wq),
        math.log2(d64k / wq),
    ]


P33_FEATURE_VERSION: str = "p33_multiscale_local_linear_ridge_v1_1"
P33_FEATURE_DEFINITIONS: Tuple[Dict[str, Any], ...] = (
    {
        "index": 0,
        "name": "is_warm_working_set",
        "formula": "1.0 if working_set_mode == 'warm' else 0.0",
        "role": "hard_regime_indicator",
    },
    {
        "index": 1,
        "name": "log2_useful_bytes",
        "formula": "log2(max(1.0, useful_bytes))",
        "role": "concurrency_continuous",
    },
    {
        "index": 2,
        "name": "log2_active_waves_device",
        "formula": "log2(max(1.0, active_waves_device))",
        "role": "concurrency_continuous",
    },
    {
        "index": 3,
        "name": "log2_load_groups_q",
        "formula": "log2(max(1.0, load_groups_q))",
        "role": "concurrency_continuous",
    },
    {
        "index": 4,
        "name": "log2_cta_span_bytes",
        "formula": "log2(max(1.0, cta_span_bytes))",
        "role": "locality_continuous",
    },
    {
        "index": 5,
        "name": "log2_row_pitch_bytes",
        "formula": "log2(max(1.0, row_pitch_bytes))",
        "role": "locality_continuous",
    },
    {
        "index": 6,
        "name": "log2_D_2KiB_over_WQ",
        "formula": "log2(max(1.0, D_2KiB) / max(1.0, active_waves_device * load_groups_q))",
        "role": "locality_continuous",
    },
    {
        "index": 7,
        "name": "log2_D_8KiB_over_WQ",
        "formula": "log2(max(1.0, D_8KiB) / max(1.0, active_waves_device * load_groups_q))",
        "role": "locality_continuous",
    },
    {
        "index": 8,
        "name": "log2_D_64KiB_over_WQ",
        "formula": "log2(max(1.0, D_64KiB) / max(1.0, active_waves_device * load_groups_q))",
        "role": "locality_continuous",
    },
)


def _local_linear_ridge_predict_one(
    z_train: Sequence[Sequence[float]],
    y_train: Sequence[float],
    z_query: Sequence[float],
    bandwidth_h_conc: float,
    bandwidth_h_loc: float,
    ridge: float,
    skip_index: int = -1,
    skip_indices: Optional[Set[int]] = None,
) -> float:
    dim = len(z_query)
    p = dim  # intercept + (dim - 1) local tangent terms (z_0 is hard working-set-mode regime indicator)
    inv_2hc2 = 1.0 / (2.0 * bandwidth_h_conc * bandwidth_h_conc)
    inv_2hl2 = 1.0 / (2.0 * bandwidth_h_loc * bandwidth_h_loc)
    xtwx = [[0.0] * p for _ in range(p)]
    xtwy = [0.0] * p

    for k, zk in enumerate(z_train):
        if k == skip_index or (skip_indices is not None and k in skip_indices) or zk[0] != z_query[0]:
            continue
        diffs = [zk[j] - z_query[j] for j in range(1, dim)]
        # First 3 continuous axes are concurrency (WS, W, Q); remaining axes (if present) are locality descriptors
        d2_conc = sum(df * df for df in diffs[:3]) * inv_2hc2
        d2_loc = sum(df * df for df in diffs[3:]) * inv_2hl2 if len(diffs) > 3 else 0.0
        w = math.exp(-(d2_conc + d2_loc)) + 1e-12
        basis = [1.0] + diffs
        yk = y_train[k]
        for a in range(p):
            wa = w * basis[a]
            xtwy[a] += wa * yk
            for b_idx in range(a, p):
                xtwx[a][b_idx] += wa * basis[b_idx]

    for a in range(p):
        for b_idx in range(a):
            xtwx[a][b_idx] = xtwx[b_idx][a]
        xtwx[a][a] += ridge if a >= 1 else 1e-12

    beta = _solve_linear_system(xtwx, xtwy)
    return beta[0]


def fit_and_predict_local_regime_model(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    feature_fn: Callable[[Mapping[str, Any]], List[float]],
) -> Tuple[List[float], Dict[str, Any]]:
    """Hardware-agnostic locally-weighted linear ridge estimator trained strictly on `train_rows`
    with genuinely blocked Leave-One-Block-Out cross-validation grouped by `(active_waves_per_cu, row_pitch_bytes)`.
    """
    x_tr = [feature_fn(r) for r in train_rows]
    y_tr = [math.log(max(1e-9, float(r["useful_bandwidth_gbps"]))) for r in train_rows]
    dim = len(x_tr[0])
    has_locality_axes = dim > 4
    means = [sum(x[j] for x in x_tr) / len(x_tr) for j in range(dim)]
    stds = [
        math.sqrt(max(1e-12, sum((x[j] - means[j]) ** 2 for x in x_tr) / len(x_tr)))
        for j in range(dim)
    ]
    z_tr = [[(x[j] - means[j]) / stds[j] for j in range(dim)] for x in x_tr]

    # Group training rows into disjoint (active_waves_per_cu, row_pitch_bytes) blocks for leak-free blocked CV!
    blocks_map: Dict[Tuple[int, int], Set[int]] = {}
    for idx, r in enumerate(train_rows):
        w_cu = int(r.get("active_waves_per_cu") or r.get("active_waves_device") or 0)
        pitch = int(r["row_pitch_bytes"])
        blocks_map.setdefault((w_cu, pitch), set()).add(idx)
    ordered_blocks: List[Set[int]] = [blocks_map[k] for k in sorted(blocks_map.keys())]

    # Pre-group training indices by hard regime indicator z_0 and precompute pairwise (d2_conc, d2_loc)
    # so full Leave-One-Block-Out cross-validation runs in <2s while staying 100% pure-Python deterministic!
    n_tr = len(z_tr)
    peer_indices_by_row: List[List[int]] = []
    pair_d2_conc: List[List[float]] = []
    pair_d2_loc: List[List[float]] = []
    pair_diffs: List[List[List[float]]] = []
    row_block_map: Dict[int, Set[int]] = {}
    for blk_set in ordered_blocks:
        for idx in blk_set:
            row_block_map[idx] = blk_set

    for idx in range(n_tr):
        blk_set = row_block_map[idx]
        z0 = z_tr[idx][0]
        has_peer = any(k not in blk_set and z_tr[k][0] == z0 for k in range(n_tr))
        skip_set = blk_set if has_peer else {idx}
        peers: List[int] = []
        d2c_list: List[float] = []
        d2l_list: List[float] = []
        df_list: List[List[float]] = []
        zi = z_tr[idx]
        for k in range(n_tr):
            if k in skip_set or z_tr[k][0] != z0:
                continue
            zk = z_tr[k]
            diffs = [zk[j] - zi[j] for j in range(1, dim)]
            peers.append(k)
            d2c_list.append(sum(df * df for df in diffs[:3]))
            d2l_list.append(sum(df * df for df in diffs[3:]) if len(diffs) > 3 else 0.0)
            df_list.append([1.0] + diffs)
        peer_indices_by_row.append(peers)
        pair_d2_conc.append(d2c_list)
        pair_d2_loc.append(d2l_list)
        pair_diffs.append(df_list)

    best_hc = 0.45
    best_hl = 0.70
    best_ridge = 0.01
    best_cv_mae = 1e30
    hc_grid = (0.35, 0.45, 0.60, 0.85)
    hl_grid = (0.70, 1.00, 1.40, 2.00) if has_locality_axes else (1.0,)
    p_dim = dim
    for hc in hc_grid:
        inv_2hc2 = 1.0 / (2.0 * hc * hc)
        for hl in hl_grid:
            inv_2hl2 = 1.0 / (2.0 * hl * hl)
            # Compute unregularized weighted normal equations once per (hc, hl) and reuse across ridge values!
            normal_mats: List[Tuple[List[List[float]], List[float]]] = []
            for idx in range(n_tr):
                xtwx = [[0.0] * p_dim for _ in range(p_dim)]
                xtwy = [0.0] * p_dim
                peers = peer_indices_by_row[idx]
                d2cs = pair_d2_conc[idx]
                d2ls = pair_d2_loc[idx]
                bases = pair_diffs[idx]
                for m_i, k in enumerate(peers):
                    w = math.exp(-(d2cs[m_i] * inv_2hc2 + d2ls[m_i] * inv_2hl2)) + 1e-12
                    basis = bases[m_i]
                    yk = y_tr[k]
                    for a in range(p_dim):
                        wa = w * basis[a]
                        xtwy[a] += wa * yk
                        for b_idx in range(a, p_dim):
                            xtwx[a][b_idx] += wa * basis[b_idx]
                for a in range(p_dim):
                    for b_idx in range(a):
                        xtwx[a][b_idx] = xtwx[b_idx][a]
                normal_mats.append((xtwx, xtwy))

            for ridge in (0.01, 0.05):
                err_sum = 0.0
                for blk_set in ordered_blocks:
                    for idx in sorted(blk_set):
                        base_mat, base_rhs = normal_mats[idx]
                        mat = [row[:] for row in base_mat]
                        for a in range(p_dim):
                            mat[a][a] += ridge if a >= 1 else 1e-12
                        pred_log = _solve_linear_system(mat, base_rhs)[0]
                        err_sum += abs(pred_log - y_tr[idx])
                mae = err_sum / max(1, n_tr)
                if mae < best_cv_mae:
                    best_cv_mae = mae
                    best_hc = hc
                    best_hl = hl
                    best_ridge = ridge

    preds: List[float] = []
    for r in eval_rows:
        x = feature_fn(r)
        z = [(x[j] - means[j]) / stds[j] for j in range(dim)]
        pred_log = _local_linear_ridge_predict_one(z_tr, y_tr, z, best_hc, best_hl, best_ridge)
        preds.append(math.exp(pred_log))

    return preds, {
        "selected_bandwidth_h_conc": best_hc,
        "selected_bandwidth_h_loc": best_hl,
        "selected_ridge": best_ridge,
        "train_cv_log_mae": best_cv_mae,
        "cv_scheme": "leave_one_wave_pitch_block_out",
        "cv_group_keys": ["active_waves_per_cu", "row_pitch_bytes"],
        "cv_block_count": len(ordered_blocks),
        "feature_means": means,
        "feature_stds": stds,
    }


def predict_p33_bandwidth_from_profile(
    profile_or_ev: Union[HardwareProfile, EvidenceValue, Mapping[str, Any]],
    query_row: Mapping[str, Any],
) -> float:
    """Reconstruct and evaluate the exact P33 locality estimator cardlessly from `HardwareProfile` alone."""
    if isinstance(profile_or_ev, HardwareProfile):
        ev = profile_or_ev.core["memory_concurrency_curve"]
        ev_val = ev.value
        ev_cov = ev.coverage
    elif isinstance(profile_or_ev, EvidenceValue):
        ev_val = profile_or_ev.value
        ev_cov = profile_or_ev.coverage
    else:
        ev_val = profile_or_ev["value"]
        ev_cov = profile_or_ev.get("coverage") or {}

    contract = dict(ev_val.get("estimator_contract") or ev_cov)
    if contract.get("feature_version") != P33_FEATURE_VERSION:
        raise ValueError(
            f"Unsupported P33 feature_version {contract.get('feature_version')!r}; expected {P33_FEATURE_VERSION!r}"
        )

    hc = float(contract["selected_bandwidth_h_conc"])
    hl = float(contract["selected_bandwidth_h_loc"])
    ridge = float(contract["selected_ridge"])
    norm = dict(contract["feature_normalization"])
    means = [float(v) for v in norm["means"]]
    stds = [float(v) for v in norm["stds"]]

    curve_obj = ev_val["curve"]
    curve_rows = curve_obj.rows if isinstance(curve_obj, CurvePayload) else curve_obj["rows"]
    dim = len(means)

    z_tr: List[List[float]] = []
    y_tr: List[float] = []
    for r in curve_rows:
        row_for_feat = {
            "working_set_mode": r["working_set_mode"],
            "useful_bytes": r["useful_bytes"],
            "active_waves_device": r["active_waves_device"],
            "load_groups_q": r["load_groups_q"],
            "cta_span_bytes": r["cta_span_bytes"],
            "row_pitch_bytes": r["row_pitch_bytes"],
            "D_2KiB": r["D_2KiB"],
            "D_8KiB": r["D_8KiB"],
            "D_64KiB": r["D_64KiB"],
        }
        x = _locality_regime_features(row_for_feat)
        z_tr.append([(x[j] - means[j]) / stds[j] for j in range(dim)])
        bw = float(r.get("useful_bandwidth") if "useful_bandwidth" in r else r["useful_bandwidth_gbps"])
        y_tr.append(math.log(max(1e-9, bw)))

    xq = _locality_regime_features(query_row)
    zq = [(xq[j] - means[j]) / stds[j] for j in range(dim)]
    pred_ln = _local_linear_ridge_predict_one(z_tr, y_tr, zq, hc, hl, ridge)
    return math.exp(pred_ln)


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_p33_locality_findings(p33_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Extract headline nonmonotonic occupancy reversals, same-binary permutation speedups, and pad controls."""
    train = [r for r in p33_rows if r["split"] == "train" and r["working_set_mode"] == "rotating"]

    # 1. Strongest same-binary permutation speedup at matched (useful_bytes, active_waves_device, Q, span, pitch)
    by_matched_perm: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = {}
    for r in train:
        key = (
            int(r["useful_bytes"]),
            int(r["active_waves_device"]),
            int(r["load_groups_q"]),
            int(r["cta_span_bytes"]),
            int(r["row_pitch_bytes"]),
            int(r["logical_row_used_bytes"]),
        )
        by_matched_perm.setdefault(key, []).append(r)

    best_perm_ratio = 1.0
    best_perm_example: Dict[str, Any] = {}
    for key, grp in by_matched_perm.items():
        if len(grp) < 2:
            continue
        hi = max(grp, key=lambda x: float(x["useful_bandwidth_gbps"]))
        lo = min(grp, key=lambda x: float(x["useful_bandwidth_gbps"]))
        ratio = float(hi["useful_bandwidth_gbps"]) / max(1e-9, float(lo["useful_bandwidth_gbps"]))
        if ratio > best_perm_ratio:
            best_perm_ratio = ratio
            best_perm_example = {
                "useful_bytes": key[0],
                "active_waves_device": key[1],
                "load_groups_q": key[2],
                "cta_span_bytes": key[3],
                "row_pitch_bytes": key[4],
                "fast_permutation": hi["task_permutation"],
                "fast_bandwidth_gbps": float(hi["useful_bandwidth_gbps"]),
                "fast_D_8KiB": float(hi["D_8KiB"]),
                "fast_D_64KiB": float(hi["D_64KiB"]),
                "slow_permutation": lo["task_permutation"],
                "slow_bandwidth_gbps": float(lo["useful_bandwidth_gbps"]),
                "slow_D_8KiB": float(lo["D_8KiB"]),
                "slow_D_64KiB": float(lo["D_64KiB"]),
                "speedup_ratio": ratio,
            }

    # 2. Strongest nonmonotonic occupancy speedup (lower active_waves_device achieving HIGHER bandwidth!)
    by_curve: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = {}
    for r in train:
        if int(r["grid_ctas"]) != int(r["total_tasks"]) or int(r["base_offset_bytes"]) != 0:
            continue
        key = (
            int(r["useful_bytes"]),
            int(r["load_groups_q"]),
            int(r["cta_span_bytes"]),
            int(r["row_pitch_bytes"]),
            int(r["logical_row_used_bytes"]),
            str(r["task_permutation"]),
        )
        by_curve.setdefault(key, []).append(r)

    best_occ_reversal_ratio = 1.0
    best_occ_reversal: Dict[str, Any] = {}
    nonmonotonic_curve_count = 0
    for key, grp in by_curve.items():
        ordered = sorted(grp, key=lambda x: int(x["active_waves_device"]))
        curve_has_rev = False
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                lo_occ = ordered[i]
                hi_occ = ordered[j]
                if int(hi_occ["active_waves_device"]) <= int(lo_occ["active_waves_device"]):
                    continue
                bw_lo = float(lo_occ["useful_bandwidth_gbps"])
                bw_hi = float(hi_occ["useful_bandwidth_gbps"])
                if bw_lo > bw_hi * 1.05:
                    curve_has_rev = True
                ratio = bw_lo / max(1e-9, bw_hi)
                if ratio > best_occ_reversal_ratio:
                    best_occ_reversal_ratio = ratio
                    best_occ_reversal = {
                        "load_groups_q": key[1],
                        "cta_span_bytes": key[2],
                        "row_pitch_bytes": key[3],
                        "task_permutation": key[5],
                        "lower_active_waves_device": int(lo_occ["active_waves_device"]),
                        "lower_occ_bandwidth_gbps": bw_lo,
                        "higher_active_waves_device": int(hi_occ["active_waves_device"]),
                        "higher_occ_bandwidth_gbps": bw_hi,
                        "occupancy_reduction_speedup_ratio": ratio,
                    }
        if curve_has_rev:
            nonmonotonic_curve_count += 1

    return {
        "nonmonotonic_occupancy_curves_detected": nonmonotonic_curve_count,
        "max_same_binary_permutation_speedup_ratio": best_perm_ratio,
        "best_permutation_speedup_example": best_perm_example,
        "max_same_binary_occupancy_reduction_speedup_ratio": best_occ_reversal_ratio,
        "best_occupancy_reversal_example": best_occ_reversal,
        "headline_calibration_cells_audit": summarize_p33_headline_calibration_cells(p33_rows),
    }


def summarize_p33_headline_calibration_cells(p33_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Audit stability of the low-MLP narrow-span calibration triad (cells 248, 296, 297 in T256/Q=1/span=128/pitch=8192)."""
    fam = [
        r
        for r in p33_rows
        if r.get("split") == "train"
        and r.get("working_set_mode") == "rotating"
        and int(r.get("block_threads", 0)) == 256
        and int(r.get("load_groups_q", 0)) == 1
        and int(r.get("cta_span_bytes", 0)) == 128
        and int(r.get("row_pitch_bytes", 0)) == 8192
        and int(r.get("logical_row_used_bytes", 0)) == 8192
    ]
    by_tag: Dict[Tuple[int, str], Mapping[str, Any]] = {
        (int(r["target_blocks_per_cu"]), str(r["task_permutation"])): r for r in fam
    }
    c_low_wr = by_tag.get((2, "within_row_fastest"))
    c_max_wr = by_tag.get((8, "within_row_fastest"))
    c_max_rf = by_tag.get((8, "row_fastest"))

    def _cell_summary(r: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
        if r is None:
            return None
        return {
            "condition_id": int(r["condition_id"]),
            "target_blocks_per_cu": int(r["target_blocks_per_cu"]),
            "active_waves_device": int(r["active_waves_device"]),
            "task_permutation": str(r["task_permutation"]),
            "measured_blocks": int(r.get("measured_blocks", len(r.get("block_medians_us", ())))),
            "median_us": float(r["median_us"]),
            "useful_bandwidth_gbps": float(r["useful_bandwidth_gbps"]),
            "rel_iqr": float(r["rel_iqr"]),
            "block_median_rel_iqr": float(r.get("block_median_rel_iqr", r["rel_iqr"])),
            "unstable_cell": bool(r.get("unstable_cell")),
            "block_medians_us": [float(v) for v in r.get("block_medians_us", ())],
        }

    occ_rev = (
        float(c_low_wr["useful_bandwidth_gbps"]) / max(1e-9, float(c_max_wr["useful_bandwidth_gbps"]))
        if (c_low_wr is not None and c_max_wr is not None)
        else None
    )
    perm_spd = (
        float(c_max_rf["useful_bandwidth_gbps"]) / max(1e-9, float(c_max_wr["useful_bandwidth_gbps"]))
        if (c_max_rf is not None and c_max_wr is not None)
        else None
    )
    return {
        "cell_248_low_occ_within_row": _cell_summary(c_low_wr),
        "cell_296_max_occ_within_row": _cell_summary(c_max_wr),
        "cell_297_max_occ_row_fastest": _cell_summary(c_max_rf),
        "all_three_cells_stable": bool(
            c_low_wr is not None
            and c_max_wr is not None
            and c_max_rf is not None
            and not bool(c_low_wr.get("unstable_cell"))
            and not bool(c_max_wr.get("unstable_cell"))
            and not bool(c_max_rf.get("unstable_cell"))
        ),
        "stabilized_occupancy_reversal_ratio": occ_rev,
        "stabilized_permutation_speedup_ratio": perm_spd,
    }


def _score_holdout_split(
    rows: Sequence[Mapping[str, Any]],
    preds_full: Sequence[float],
    preds_conc: Sequence[float],
) -> Dict[str, Any]:
    """Compute APE quantiles and >10%-effect intervention directional accuracy on a held-out split."""
    if not rows:
        return {
            "count": 0,
            "locality_median_ape": 0.0,
            "locality_p90_ape": 0.0,
            "locality_mean_ape": 0.0,
            "locality_max_ape": 0.0,
            "concurrency_only_median_ape": 0.0,
            "concurrency_only_p90_ape": 0.0,
            "concurrency_only_mean_ape": 0.0,
            "concurrency_only_max_ape": 0.0,
            "direction_pairs_gt10pct_count": 0,
            "direction_pairs_correct_count": 0,
            "concurrency_only_direction_correct_count": 0,
            "direction_accuracy_gt10pct": 1.0,
            "concurrency_only_direction_accuracy_gt10pct": 0.0,
            "matched_occupancy_permutation_pairs_gt10pct": 0,
            "matched_occupancy_locality_correct": 0,
            "matched_occupancy_concurrency_only_correct": 0,
            "matched_permutation_occupancy_pairs_gt10pct": 0,
            "matched_permutation_occupancy_locality_correct": 0,
            "matched_permutation_occupancy_concurrency_only_correct": 0,
            "predictions": [],
            "intervention_pairs": [],
        }

    apes_conc = sorted(
        abs(p - float(r["useful_bandwidth_gbps"])) / max(1e-9, float(r["useful_bandwidth_gbps"]))
        for p, r in zip(preds_conc, rows)
    )
    apes_full = sorted(
        abs(p - float(r["useful_bandwidth_gbps"])) / max(1e-9, float(r["useful_bandwidth_gbps"]))
        for p, r in zip(preds_full, rows)
    )

    pair_records: List[Dict[str, Any]] = []
    full_dir_correct = 0
    conc_dir_correct = 0
    matched_perm_pairs = 0
    matched_perm_full_correct = 0
    matched_perm_conc_correct = 0
    matched_occ_pairs = 0
    matched_occ_full_correct = 0
    matched_occ_conc_correct = 0

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            ri = rows[i]
            rj = rows[j]
            if (
                ri["working_set_mode"],
                int(ri["useful_bytes"]),
                int(ri.get("block_threads", 256)),
                int(ri["load_groups_q"]),
                int(ri["row_pitch_bytes"]),
                int(ri["cta_span_bytes"]),
            ) != (
                rj["working_set_mode"],
                int(rj["useful_bytes"]),
                int(rj.get("block_threads", 256)),
                int(rj["load_groups_q"]),
                int(rj["row_pitch_bytes"]),
                int(rj["cta_span_bytes"]),
            ):
                continue

            bwi = float(ri["useful_bandwidth_gbps"])
            bwj = float(rj["useful_bandwidth_gbps"])
            rel_effect = abs(bwi - bwj) / max(1e-9, min(bwi, bwj))
            if rel_effect <= 0.10:
                continue

            actual_diff = bwi - bwj
            full_diff = preds_full[i] - preds_full[j]
            conc_diff = preds_conc[i] - preds_conc[j]
            full_ok = (full_diff * actual_diff) > 0.0
            conc_ok = (conc_diff * actual_diff) > 0.0
            if full_ok:
                full_dir_correct += 1
            if conc_ok:
                conc_dir_correct += 1

            same_occ = int(ri["active_waves_device"]) == int(rj["active_waves_device"])
            same_perm = str(ri["task_permutation"]) == str(rj["task_permutation"])
            if same_occ:
                matched_perm_pairs += 1
                if full_ok:
                    matched_perm_full_correct += 1
                if conc_ok:
                    matched_perm_conc_correct += 1
            if same_perm and not same_occ:
                matched_occ_pairs += 1
                if full_ok:
                    matched_occ_full_correct += 1
                if conc_ok:
                    matched_occ_conc_correct += 1

            pair_records.append(
                {
                    "cond_a": int(ri["condition_id"]),
                    "cond_b": int(rj["condition_id"]),
                    "block_threads": int(ri.get("block_threads", 256)),
                    "perm_a": ri["task_permutation"],
                    "perm_b": rj["task_permutation"],
                    "waves_a": int(ri["active_waves_device"]),
                    "waves_b": int(rj["active_waves_device"]),
                    "cta_span_bytes": int(ri["cta_span_bytes"]),
                    "row_pitch_bytes": int(ri["row_pitch_bytes"]),
                    "measured_bw_a_gbps": bwi,
                    "measured_bw_b_gbps": bwj,
                    "relative_effect": rel_effect,
                    "pred_full_a_gbps": preds_full[i],
                    "pred_full_b_gbps": preds_full[j],
                    "pred_conc_a_gbps": preds_conc[i],
                    "pred_conc_b_gbps": preds_conc[j],
                    "full_direction_correct": full_ok,
                    "concurrency_only_direction_correct": conc_ok,
                }
            )

    n_pairs = len(pair_records)
    preds_list = []
    for idx, r in enumerate(rows):
        meas = float(r["useful_bandwidth_gbps"])
        preds_list.append(
            {
                "condition_id": int(r["condition_id"]),
                "group_tag": r["group_tag"],
                "working_set_mode": r["working_set_mode"],
                "useful_bytes": int(r["useful_bytes"]),
                "block_threads": int(r.get("block_threads", 256)),
                "active_waves_per_cu": int(r["active_waves_per_cu"]),
                "active_waves_device": int(r["active_waves_device"]),
                "load_groups_q": int(r["load_groups_q"]),
                "cta_span_bytes": int(r["cta_span_bytes"]),
                "row_pitch_bytes": int(r["row_pitch_bytes"]),
                "task_permutation": r["task_permutation"],
                "D_128B": float(r["D_128B"]),
                "D_2KiB": float(r["D_2KiB"]),
                "D_8KiB": float(r["D_8KiB"]),
                "D_64KiB": float(r["D_64KiB"]),
                "measured_bandwidth_gbps": meas,
                "predicted_locality_bandwidth_gbps": preds_full[idx],
                "predicted_concurrency_only_bandwidth_gbps": preds_conc[idx],
                "locality_ape": abs(preds_full[idx] - meas) / max(1e-9, meas),
                "concurrency_only_ape": abs(preds_conc[idx] - meas) / max(1e-9, meas),
            }
        )

    return {
        "count": len(rows),
        "locality_median_ape": _quantile_sorted(apes_full, 0.50),
        "locality_p90_ape": _quantile_sorted(apes_full, 0.90),
        "locality_mean_ape": sum(apes_full) / len(apes_full),
        "locality_max_ape": apes_full[-1],
        "concurrency_only_median_ape": _quantile_sorted(apes_conc, 0.50),
        "concurrency_only_p90_ape": _quantile_sorted(apes_conc, 0.90),
        "concurrency_only_mean_ape": sum(apes_conc) / len(apes_conc),
        "concurrency_only_max_ape": apes_conc[-1],
        "direction_pairs_gt10pct_count": n_pairs,
        "direction_pairs_correct_count": full_dir_correct,
        "concurrency_only_direction_correct_count": conc_dir_correct,
        "direction_accuracy_gt10pct": (full_dir_correct / n_pairs) if n_pairs > 0 else 1.0,
        "concurrency_only_direction_accuracy_gt10pct": (conc_dir_correct / n_pairs) if n_pairs > 0 else 0.0,
        "matched_occupancy_permutation_pairs_gt10pct": matched_perm_pairs,
        "matched_occupancy_locality_correct": matched_perm_full_correct,
        "matched_occupancy_concurrency_only_correct": matched_perm_conc_correct,
        "matched_permutation_occupancy_pairs_gt10pct": matched_occ_pairs,
        "matched_permutation_occupancy_locality_correct": matched_occ_full_correct,
        "matched_permutation_occupancy_concurrency_only_correct": matched_occ_conc_correct,
        "predictions": preds_list,
        "intervention_pairs": pair_records,
    }


def evaluate_gates_g7_g8(p33_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Fit locality vs concurrency-only regime models on `train` ONLY and evaluate Gates G7 & G8 on
    `holdout_synthetic` AND the sealed narrow T128/T256 transfer block `holdout_narrow_transfer`.
    """
    train_rows = [r for r in p33_rows if r["split"] == "train"]
    holdout_rows = [r for r in p33_rows if r["split"] == "holdout_synthetic"]
    narrow_rows = [r for r in p33_rows if r["split"] == "holdout_narrow_transfer"]
    if not train_rows or not holdout_rows:
        raise ValueError("p33_rows must contain non-empty 'train' and 'holdout_synthetic' splits")

    # Verify strict block disjointness on holdout_synthetic: zero (active_waves_per_cu, row_pitch_bytes) pairs appear in train!
    train_wave_pitch_pairs = {
        (int(r["active_waves_per_cu"]), int(r["row_pitch_bytes"])) for r in train_rows
    }
    holdout_overlap = [
        r
        for r in holdout_rows
        if (int(r["active_waves_per_cu"]), int(r["row_pitch_bytes"])) in train_wave_pitch_pairs
    ]
    if holdout_overlap:
        raise ValueError(
            f"Holdout block leakage detected on {len(holdout_overlap)} rows; expected strictly unseen blocked coordinates"
        )

    all_eval_rows = list(holdout_rows) + list(narrow_rows)
    all_preds_conc, meta_conc = fit_and_predict_local_regime_model(
        train_rows, all_eval_rows, _concurrency_only_features
    )
    all_preds_full, meta_full = fit_and_predict_local_regime_model(
        train_rows, all_eval_rows, _locality_regime_features
    )

    n_hold = len(holdout_rows)
    synth_score = _score_holdout_split(
        holdout_rows,
        all_preds_full[:n_hold],
        all_preds_conc[:n_hold],
    )

    narrow_preds_full = all_preds_full[n_hold:]
    narrow_preds_conc = all_preds_conc[n_hold:]
    narrow_score = _score_holdout_split(narrow_rows, narrow_preds_full, narrow_preds_conc)

    t128_indices = [i for i, r in enumerate(narrow_rows) if int(r.get("block_threads", 0)) == 128]
    t256_indices = [i for i, r in enumerate(narrow_rows) if int(r.get("block_threads", 0)) == 256]
    t128_score = _score_holdout_split(
        [narrow_rows[i] for i in t128_indices],
        [narrow_preds_full[i] for i in t128_indices],
        [narrow_preds_conc[i] for i in t128_indices],
    )
    t256_score = _score_holdout_split(
        [narrow_rows[i] for i in t256_indices],
        [narrow_preds_full[i] for i in t256_indices],
        [narrow_preds_conc[i] for i in t256_indices],
    )

    med_full = synth_score["locality_median_ape"]
    p90_full = synth_score["locality_p90_ape"]
    mean_full = synth_score["locality_mean_ape"]
    max_full = synth_score["locality_max_ape"]
    med_conc = synth_score["concurrency_only_median_ape"]
    p90_conc = synth_score["concurrency_only_p90_ape"]
    mean_conc = synth_score["concurrency_only_mean_ape"]
    max_conc = synth_score["concurrency_only_max_ape"]
    n_pairs = synth_score["direction_pairs_gt10pct_count"]
    full_dir_correct = synth_score["direction_pairs_correct_count"]
    dir_acc_full = synth_score["direction_accuracy_gt10pct"]
    dir_acc_conc = synth_score["concurrency_only_direction_accuracy_gt10pct"]

    narrow_transfer_passed = True
    if narrow_rows:
        narrow_transfer_passed = (
            narrow_score["locality_median_ape"] <= 0.15
            and narrow_score["locality_p90_ape"] <= 0.30
            and narrow_score["direction_pairs_gt10pct_count"] > 0
            and narrow_score["direction_accuracy_gt10pct"] >= 0.75
            and t128_score["count"] > 0
            and t128_score["locality_median_ape"] <= 0.15
            and t128_score["direction_accuracy_gt10pct"] >= 0.75
        )

    # Gate G7 criteria: median APE <= 15%, p90 APE <= 30%, >=75% directional accuracy on >10% effects
    # across BOTH blocked synthetic interpolation AND sealed narrow T128/T256 transfer holdout!
    g7_passed = (
        med_full <= 0.15
        and p90_full <= 0.30
        and n_pairs > 0
        and dir_acc_full >= 0.75
        and narrow_transfer_passed
    )

    # Gate G8 criteria: beats concurrency-only baseline on held-out error AND matched locality/order interventions
    narrow_g8_ok = True
    if narrow_rows:
        narrow_g8_ok = (
            narrow_score["locality_p90_ape"] < narrow_score["concurrency_only_p90_ape"]
            and narrow_score["direction_accuracy_gt10pct"] > narrow_score["concurrency_only_direction_accuracy_gt10pct"]
        )
    g8_passed = (
        med_full < med_conc
        and p90_full < p90_conc
        and mean_full < mean_conc
        and dir_acc_full > dir_acc_conc
        and narrow_g8_ok
    )

    narrow_transfer_summary = {
        "present": bool(narrow_rows),
        "passed": narrow_transfer_passed,
        "gemv_endpoint_timings_excluded": True,
        "strictly_excluded_from_training": True,
        "total_count": narrow_score["count"],
        "locality_median_ape": narrow_score["locality_median_ape"],
        "locality_p90_ape": narrow_score["locality_p90_ape"],
        "locality_mean_ape": narrow_score["locality_mean_ape"],
        "locality_max_ape": narrow_score["locality_max_ape"],
        "concurrency_only_median_ape": narrow_score["concurrency_only_median_ape"],
        "concurrency_only_p90_ape": narrow_score["concurrency_only_p90_ape"],
        "direction_pairs_gt10pct_count": narrow_score["direction_pairs_gt10pct_count"],
        "direction_pairs_correct_count": narrow_score["direction_pairs_correct_count"],
        "direction_accuracy_gt10pct": narrow_score["direction_accuracy_gt10pct"],
        "concurrency_only_direction_accuracy_gt10pct": narrow_score["concurrency_only_direction_accuracy_gt10pct"],
        "matched_occupancy_permutation_pairs_gt10pct": narrow_score["matched_occupancy_permutation_pairs_gt10pct"],
        "matched_occupancy_locality_correct": narrow_score["matched_occupancy_locality_correct"],
        "matched_occupancy_concurrency_only_correct": narrow_score["matched_occupancy_concurrency_only_correct"],
        "matched_permutation_occupancy_pairs_gt10pct": narrow_score["matched_permutation_occupancy_pairs_gt10pct"],
        "matched_permutation_occupancy_locality_correct": narrow_score["matched_permutation_occupancy_locality_correct"],
        "matched_permutation_occupancy_concurrency_only_correct": narrow_score["matched_permutation_occupancy_concurrency_only_correct"],
        "t128_subset": {
            "count": t128_score["count"],
            "locality_median_ape": t128_score["locality_median_ape"],
            "locality_p90_ape": t128_score["locality_p90_ape"],
            "concurrency_only_median_ape": t128_score["concurrency_only_median_ape"],
            "concurrency_only_p90_ape": t128_score["concurrency_only_p90_ape"],
            "direction_pairs_gt10pct_count": t128_score["direction_pairs_gt10pct_count"],
            "direction_pairs_correct_count": t128_score["direction_pairs_correct_count"],
            "direction_accuracy_gt10pct": t128_score["direction_accuracy_gt10pct"],
            "concurrency_only_direction_accuracy_gt10pct": t128_score["concurrency_only_direction_accuracy_gt10pct"],
        },
        "t256_subset": {
            "count": t256_score["count"],
            "locality_median_ape": t256_score["locality_median_ape"],
            "locality_p90_ape": t256_score["locality_p90_ape"],
            "concurrency_only_median_ape": t256_score["concurrency_only_median_ape"],
            "concurrency_only_p90_ape": t256_score["concurrency_only_p90_ape"],
            "direction_pairs_gt10pct_count": t256_score["direction_pairs_gt10pct_count"],
            "direction_pairs_correct_count": t256_score["direction_pairs_correct_count"],
            "direction_accuracy_gt10pct": t256_score["direction_accuracy_gt10pct"],
            "concurrency_only_direction_accuracy_gt10pct": t256_score["concurrency_only_direction_accuracy_gt10pct"],
        },
    }

    return {
        "G7_memory_generalization": {
            "passed": g7_passed,
            "train_count": len(train_rows),
            "holdout_synthetic_count": len(holdout_rows),
            "holdout_narrow_transfer_count": len(narrow_rows),
            "gemv_endpoint_timings_excluded": True,
            "strict_unseen_wave_pitch_disjoint": True,
            "median_bandwidth_ape": med_full,
            "median_ape_budget": 0.15,
            "p90_bandwidth_ape": p90_full,
            "p90_ape_budget": 0.30,
            "mean_bandwidth_ape": mean_full,
            "max_bandwidth_ape": max_full,
            "direction_pairs_gt10pct_count": n_pairs,
            "direction_pairs_correct_count": full_dir_correct,
            "direction_accuracy_gt10pct": dir_acc_full,
            "narrow_transfer_holdout": narrow_transfer_summary,
            "estimator_hyperparams": {
                k: v for k, v in meta_full.items() if k not in {"feature_means", "feature_stds"}
            },
            "estimator_full_metadata": meta_full,
        },
        "G8_locality_contribution": {
            "passed": g8_passed,
            "locality_median_ape": med_full,
            "concurrency_only_median_ape": med_conc,
            "locality_p90_ape": p90_full,
            "concurrency_only_p90_ape": p90_conc,
            "locality_mean_ape": mean_full,
            "concurrency_only_mean_ape": mean_conc,
            "locality_max_ape": max_full,
            "concurrency_only_max_ape": max_conc,
            "locality_direction_accuracy_gt10pct": dir_acc_full,
            "concurrency_only_direction_accuracy_gt10pct": dir_acc_conc,
            "matched_occupancy_permutation_pairs_gt10pct": synth_score["matched_occupancy_permutation_pairs_gt10pct"],
            "matched_occupancy_locality_correct": synth_score["matched_occupancy_locality_correct"],
            "matched_occupancy_concurrency_only_correct": synth_score["matched_occupancy_concurrency_only_correct"],
            "narrow_transfer_locality_median_ape": narrow_score["locality_median_ape"],
            "narrow_transfer_concurrency_only_median_ape": narrow_score["concurrency_only_median_ape"],
            "narrow_transfer_locality_p90_ape": narrow_score["locality_p90_ape"],
            "narrow_transfer_concurrency_only_p90_ape": narrow_score["concurrency_only_p90_ape"],
            "narrow_transfer_locality_direction_accuracy": narrow_score["direction_accuracy_gt10pct"],
            "narrow_transfer_concurrency_only_direction_accuracy": narrow_score["concurrency_only_direction_accuracy_gt10pct"],
            "baseline_hyperparams": {
                k: v for k, v in meta_conc.items() if k not in {"feature_means", "feature_stds"}
            },
        },
        "holdout_predictions": synth_score["predictions"],
        "intervention_pairs_gt10pct": synth_score["intervention_pairs"],
        "narrow_transfer_predictions": narrow_score["predictions"],
        "narrow_transfer_intervention_pairs_gt10pct": narrow_score["intervention_pairs"],
    }


def _aggregate_asm_summary(asm_kernels: Mapping[str, Mapping[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    inst_totals: Dict[str, int] = {}
    max_mt = 0
    max_st = 0
    min_warps = 999
    total_spills = 0
    kernel_map: Dict[str, Any] = {}
    for sym, meta in sorted(asm_kernels.items()):
        for k, cnt in dict(meta.get("instruction_counts") or {}).items():
            inst_totals[k] = inst_totals.get(k, 0) + int(cnt)
        mt = int(meta.get("num_mt_regs") or 0)
        st = int(meta.get("num_st_regs") or 0)
        wp = int(meta.get("max_warps_per_peu") or 0)
        sp = int(meta.get("spill_op_count") or 0)
        max_mt = max(max_mt, mt)
        max_st = max(max_st, st)
        if wp > 0:
            min_warps = min(min_warps, wp)
        total_spills += sp
        kernel_map[sym] = {
            "num_mt_regs": mt,
            "allocated_mt_regs_per_thread": meta.get("allocated_mt_regs_per_thread"),
            "num_st_regs": st,
            "allocated_st_regs_per_warp": meta.get("allocated_st_regs_per_warp"),
            "max_warps_per_peu": wp,
            "bsm_allocated_bytes": int(meta.get("bsm_allocated_bytes") or 0),
            "has_spill": bool(meta.get("has_spill")),
            "spill_op_count": sp,
        }
    return (
        inst_totals,
        {
            "kernel_count": len(asm_kernels),
            "max_num_mt_regs": max_mt,
            "max_num_st_regs": max_st,
            "min_max_warps_per_peu": 0 if min_warps == 999 else min_warps,
            "total_spill_ops": total_spills,
            "kernels": kernel_map,
        },
    )


def assemble_part_p3_payload(
    *,
    raw_outputs: Mapping[str, Mapping[str, Any]],
    compiler_meta: Mapping[str, Mapping[str, Any]],
    p33_burst_report: Mapping[int, Mapping[str, Any]],
    compiler_version: str,
    compile_flags: Sequence[str],
    telemetry_samples: Sequence[Mapping[str, Any]],
    physical_gpu_env: str,
    elapsed_wall_s: float,
) -> Dict[str, Any]:
    """Build schema-validated `part_p3.json` containing ProbeRecords, Fields 19-23, Tier-2 transaction_model, and Gates."""
    p30 = raw_outputs["p30_stream_cache"]
    p31 = raw_outputs["p31_transactions"]
    p32 = raw_outputs["p32_loaded_chase"]
    p33 = raw_outputs["p33_memory_parallelism"]

    dev = dict(p30["device"])
    clock_khz = float(dev.get("clock_rate_khz") or 0.0)
    cal_ghz = float(p30["config"].get("calibrated_clock64_ghz") or (clock_khz * 1e-6))
    clock_mhz_samples = [
        round(cal_ghz * 1000.0, 3),
        round(float(p32["config"].get("calibrated_clock64_ghz") or cal_ghz) * 1000.0, 3),
    ]
    temp_c_samples = [
        float(t["temperature_c"])
        for t in telemetry_samples
        if t.get("temperature_c") is not None
    ] or [35.0]

    # Cross-probe session SentinelSessionMonitor audit (all 4 probes run identical 64 MiB SentinelSessionMonitor)
    session_base_us = float(p30["sentinel"]["baseline_median_us"])
    all_sentinel_us: List[float] = []
    for p_name in P3_PROBE_NAMES:
        s_obj = raw_outputs[p_name]["sentinel"]
        all_sentinel_us.append(float(s_obj["baseline_median_us"]))
        for cp in s_obj.get("checkpoints", ()):
            all_sentinel_us.append(float(cp["current_median_us"]))

    max_intra_probe_drift = max(
        float(raw_outputs[p_name]["sentinel"]["max_relative_drift"]) for p_name in P3_PROBE_NAMES
    )
    max_session_cross_probe_drift = max(
        abs(u - session_base_us) / max(1e-9, session_base_us) for u in all_sentinel_us
    )
    sentinel_session_ok = (
        all(bool(raw_outputs[p_name]["sentinel"]["within_drift_budget"]) for p_name in P3_PROBE_NAMES)
        and max_intra_probe_drift <= 0.05
        and max_session_cross_probe_drift <= 0.05
    )

    # -------------------------------------------------------------------------
    # Construct immutable ProbeRecords for EvidenceArchive traceability
    # -------------------------------------------------------------------------
    records: List[ProbeRecord] = []

    def _make_rec(
        eid: str,
        probe_id: str,
        timing: Any,
        cache_proto: str,
        payload: Mapping[str, Any],
    ) -> None:
        cm = compiler_meta[probe_id]
        raw_corr = dict(raw_outputs[probe_id]["correctness"])
        rec = ProbeRecord(
            evidence_id=eid,
            probe_id=probe_id,
            source_hash=str(cm["source_hash"]),
            binary_hash=str(cm["binary_hash"]),
            compiler_version=compiler_version,
            compile_flags=tuple(compile_flags),
            emitted_instruction_summary=cm["instruction_totals"],
            resource_attributes=cm["resource_summary"],
            correctness_result=raw_corr,
            timing_samples=timing,
            clock_samples=tuple(clock_mhz_samples),
            temperature_samples=tuple(temp_c_samples),
            cache_protocol=cache_proto,
            payload=payload,
        )
        # Round-trip validate ProbeRecord serialization
        ProbeRecord.from_dict(json.loads(rec.to_canonical_json_line()))
        records.append(rec)

    # P30 records (stream_bandwidth by mode + cache_transition_curve)
    eid_p30_modes: List[str] = []
    for mode in ("read", "write", "copy", "triad"):
        mode_rows = [r for r in p30["stream_bandwidth_rows"] if r["mode"] == mode]
        sat_256 = [
            r
            for r in mode_rows
            if int(r["working_set_target_bytes"]) == 256 * 1024 * 1024
        ]
        peak_row = max(sat_256, key=lambda r: float(r["aggregate_rw_bandwidth_gbps"]))
        eid = f"p30.stream.{mode}"
        eid_p30_modes.append(eid)
        _make_rec(
            eid=eid,
            probe_id="p30_stream_cache",
            timing=tuple(float(x) for x in peak_row["T_device_samples_us"]),
            cache_proto="rotating_cold_buffers_4x256MiB",
            payload={"mode": mode, "rows": mode_rows},
        )

    eid_p30_cache = "p30.cache.transition_ladder"
    _make_rec(
        eid=eid_p30_cache,
        probe_id="p30_stream_cache",
        timing={
            f"ws_{int(r['working_set_bytes'])}": float(r["stream_median_us"])
            for r in p30["cache_transition_rows"]
        },
        cache_proto="warm_steady_state_ring_and_sattolo_chase",
        payload={"rows": p30["cache_transition_rows"]},
    )

    # P31 records (grouped by family)
    eid_p31_list: List[str] = []
    for fam in ("stride_sweep", "alignment_sweep", "mask_sweep", "indirect_spread"):
        f_rows = [r for r in p31["access_response_rows"] if r["family"] == fam]
        eid = f"p31.tx.{fam}"
        eid_p31_list.append(eid)
        _make_rec(
            eid=eid,
            probe_id="p31_transactions",
            timing=tuple(float(r["median_us"]) for r in f_rows),
            cache_proto="rotating_2GiB_quadrants_and_warm_1p5MiB",
            payload={"family": fam, "rows": f_rows},
        )

    # P32 records (grouped by working-set regime)
    eid_p32_list: List[str] = []
    for regime in ("L1_8KiB", "L2_local_512KiB", "L2_2MiB", "HBM_64MiB"):
        reg_rows = [r for r in p32["loaded_latency_rows"] if r["regime_label"] == regime]
        eid = f"p32.chase.{regime.lower()}"
        eid_p32_list.append(eid)
        _make_rec(
            eid=eid,
            probe_id="p32_loaded_chase",
            timing=tuple(float(r["dependent_load_latency_ns"]) for r in reg_rows),
            cache_proto="isolated_cu0_sattolo_under_disjoint_16MiB_per_cta_hbm_load",
            payload={"regime": regime, "rows": reg_rows},
        )

    # P33 records (training block + synthetic holdout block + sealed narrow T128/T256 transfer holdout block)
    p33_train_rows = [r for r in p33["memory_parallelism_rows"] if r["split"] == "train"]
    p33_hold_rows = [r for r in p33["memory_parallelism_rows"] if r["split"] == "holdout_synthetic"]
    p33_narrow_rows = [r for r in p33["memory_parallelism_rows"] if r["split"] == "holdout_narrow_transfer"]
    eid_p33_train = "p33.mempar.train_fractional"
    eid_p33_hold = "p33.mempar.holdout_synthetic"
    eid_p33_narrow = "p33.mempar.holdout_narrow_transfer"
    _make_rec(
        eid=eid_p33_train,
        probe_id="p33_memory_parallelism",
        timing=tuple(float(r["median_us"]) for r in p33_train_rows),
        cache_proto="rotating_4x256MiB_and_warm_l2_transition",
        payload={
            "split": "train",
            "gvmcnt_burst_verification": {str(k): dict(v) for k, v in p33_burst_report.items()},
            "rows": p33_train_rows,
        },
    )
    _make_rec(
        eid=eid_p33_hold,
        probe_id="p33_memory_parallelism",
        timing=tuple(float(r["median_us"]) for r in p33_hold_rows),
        cache_proto="rotating_4x256MiB_and_warm_l2_transition_blocked_holdout",
        payload={"split": "holdout_synthetic", "rows": p33_hold_rows},
    )
    if p33_narrow_rows:
        _make_rec(
            eid=eid_p33_narrow,
            probe_id="p33_memory_parallelism",
            timing=tuple(float(r["median_us"]) for r in p33_narrow_rows),
            cache_proto="rotating_4x256MiB_sealed_narrow_t128_t256_transfer_holdout",
            payload={"split": "holdout_narrow_transfer", "rows": p33_narrow_rows},
        )

    # -------------------------------------------------------------------------
    # Extract Fields 19-23 (HardwareProfile v1.0 EvidenceValue + CurvePayload)
    # -------------------------------------------------------------------------

    # Field 19: stream_bandwidth
    sustained_agg_256: Dict[str, float] = {}
    sustained_useful_256: Dict[str, float] = {}
    peak_ctas_256: Dict[str, int] = {}
    for mode in ("read", "write", "copy", "triad"):
        m256 = [
            r
            for r in p30["stream_bandwidth_rows"]
            if r["mode"] == mode and int(r["working_set_target_bytes"]) == 256 * 1024 * 1024
        ]
        best_r = max(m256, key=lambda r: float(r["aggregate_rw_bandwidth_gbps"]))
        sustained_agg_256[mode] = float(best_r["aggregate_rw_bandwidth_gbps"])
        sustained_useful_256[mode] = float(best_r["useful_payload_bandwidth_gbps"])
        peak_ctas_256[mode] = int(best_r["grid_ctas"])

    stream_curve = CurvePayload(
        axes=(
            {"name": "mode", "unit": "category"},
            {"name": "working_set_target_bytes", "unit": "bytes"},
            {"name": "grid_ctas", "unit": "count"},
        ),
        outputs=(
            {"name": "aggregate_rw_bandwidth", "unit": "GB/s"},
            {"name": "useful_payload_bandwidth", "unit": "GB/s"},
            {"name": "rfo_traffic_bandwidth", "unit": "GB/s"},
            {"name": "read_bytes", "unit": "bytes"},
            {"name": "write_bytes", "unit": "bytes"},
            {"name": "median_latency", "unit": "us"},
        ),
        rows=tuple(
            {
                "mode": str(r["mode"]),
                "working_set_target_bytes": int(r["working_set_target_bytes"]),
                "grid_ctas": int(r["grid_ctas"]),
                "aggregate_rw_bandwidth": float(r["aggregate_rw_bandwidth_gbps"]),
                "useful_payload_bandwidth": float(r["useful_payload_bandwidth_gbps"]),
                "rfo_traffic_bandwidth": float(r["rfo_traffic_bandwidth_gbps"]),
                "read_bytes": int(r["read_bytes"]),
                "write_bytes": int(r["write_bytes"]),
                "median_latency": float(r["median_us"]),
            }
            for r in p30["stream_bandwidth_rows"]
        ),
        interpolation="regime_local",
        extrapolation="forbidden",
    )
    ev_stream_bandwidth = EvidenceValue(
        status="measured",
        support="supported",
        unit="GB/s",
        scope="device",
        value={
            "read": sustained_agg_256["read"],
            "write": sustained_agg_256["write"],
            "copy": sustained_agg_256["copy"],
            "triad": sustained_agg_256["triad"],
            "sustained_256mib_aggregate_rw_gbps": sustained_agg_256,
            "sustained_256mib_useful_payload_gbps": sustained_useful_256,
            "peak_grid_ctas_256mib": peak_ctas_256,
            "curve": stream_curve.to_dict(),
        },
        coverage={
            "modes": ["read", "write", "copy", "triad"],
            "working_sets_bytes": [33554432, 134217728, 268435456],
            "grid_ctas": sorted({int(r["grid_ctas"]) for r in p30["stream_bandwidth_rows"]}),
        },
        uncertainty={
            "max_rel_iqr_256mib": max(
                float(r["rel_iqr"])
                for r in p30["stream_bandwidth_rows"]
                if int(r["working_set_target_bytes"]) == 256 * 1024 * 1024
            )
        },
        evidence_ids=tuple(eid_p30_modes),
    )

    # Field 20: cache_transition_curve
    cache_summary = infer_cache_transitions(p30["cache_transition_rows"])
    cache_curve = CurvePayload(
        axes=({"name": "working_set_bytes", "unit": "bytes"},),
        outputs=(
            {"name": "streaming_read_bandwidth", "unit": "GB/s"},
            {"name": "dependent_chase_latency_ns", "unit": "ns"},
            {"name": "dependent_chase_latency_cycles", "unit": "cycles"},
        ),
        rows=tuple(
            {
                "working_set_bytes": int(r["working_set_bytes"]),
                "streaming_read_bandwidth": float(r["streaming_read_bandwidth_gbps"]),
                "dependent_chase_latency_ns": float(r["chase_latency_ns_clock64"]),
                "dependent_chase_latency_cycles": float(r["chase_latency_cycles"]),
            }
            for r in p30["cache_transition_rows"]
        ),
        interpolation="regime_local",
        extrapolation="forbidden",
    )
    ev_cache_transition = EvidenceValue(
        status="measured",
        support="supported",
        unit="GB/s",
        scope="device",
        value={
            "transitions": cache_summary,
            "calibrated_clock64_ghz": cal_ghz,
            "curve": cache_curve.to_dict(),
        },
        coverage={
            "min_working_set_bytes": int(p30["cache_transition_rows"][0]["working_set_bytes"]),
            "max_working_set_bytes": int(p30["cache_transition_rows"][-1]["working_set_bytes"]),
            "point_count": len(p30["cache_transition_rows"]),
        },
        uncertainty={
            "max_stream_rel_iqr": max(float(r["stream_rel_iqr"]) for r in p30["cache_transition_rows"]),
            "max_chase_rel_iqr": max(float(r["chase_rel_iqr"]) for r in p30["cache_transition_rows"]),
        },
        evidence_ids=(eid_p30_cache,),
    )

    # Field 21: access_response + Tier-2 transaction_model
    # Build coalesced reference map by (working_set_mode, op, element_bytes)
    coal_ref: Dict[Tuple[str, str, int], float] = {}
    for r in p31["access_response_rows"]:
        if (
            r["pattern"] == "affine"
            and int(r["delta_bytes"]) == 0
            and int(r["active_lanes"]) == 64
            and int(r["stride_elements"]) == 1
        ):
            coal_ref[(str(r["working_set_mode"]), str(r["op"]), int(r["element_bytes"]))] = float(
                r["useful_bandwidth_gbps"]
            )

    access_curve = CurvePayload(
        axes=(
            {"name": "working_set_mode", "unit": "category"},
            {"name": "op", "unit": "category"},
            {"name": "pattern", "unit": "category"},
            {"name": "element_bytes", "unit": "bytes"},
            {"name": "delta_bytes", "unit": "bytes"},
            {"name": "active_lanes", "unit": "threads"},
            {"name": "stride_elements", "unit": "elements"},
            {"name": "unique_64b_lines_per_wave", "unit": "count"},
        ),
        outputs=(
            {"name": "useful_bandwidth", "unit": "GB/s"},
            {"name": "relative_to_coalesced", "unit": "ratio"},
        ),
        rows=tuple(
            {
                "working_set_mode": str(r["working_set_mode"]),
                "op": str(r["op"]),
                "pattern": str(r["pattern"]),
                "element_bytes": int(r["element_bytes"]),
                "delta_bytes": int(r["delta_bytes"]),
                "active_lanes": int(r["active_lanes"]),
                "stride_elements": int(r["stride_elements"]),
                "unique_64b_lines_per_wave": int(r["unique_64b_lines_per_wave"]),
                "useful_bandwidth": float(r["useful_bandwidth_gbps"]),
                "relative_to_coalesced": float(r["useful_bandwidth_gbps"])
                / max(
                    1e-9,
                    coal_ref.get(
                        (str(r["working_set_mode"]), str(r["op"]), int(r["element_bytes"])),
                        float(r["useful_bandwidth_gbps"]),
                    ),
                ),
            }
            for r in p31["access_response_rows"]
        ),
        interpolation="regime_local",
        extrapolation="forbidden",
    )
    ev_access_response = EvidenceValue(
        status="measured",
        support="supported",
        unit="GB/s",
        scope="device",
        value=access_curve,
        coverage={
            "element_bytes": [1, 2, 4, 8, 16],
            "delta_bytes": [0, 4, 16, 32, 64, 128],
            "active_lanes": [64, 32, 16, 8, 1],
            "stride_elements": [0, 1, 2, 4, 8, 16, 32, 64],
            "indirect_unique_64b_lines": [1, 2, 4, 8, 16, 32, 64],
            "ops": ["read", "write"],
            "working_set_modes": ["rotating", "warm"],
        },
        uncertainty={
            "median_rel_iqr": _quantile_sorted(
                sorted(float(r["rel_iqr"]) for r in p31["access_response_rows"]), 0.50
            )
        },
        evidence_ids=tuple(eid_p31_list),
    )

    tx_model = infer_transaction_model(p31["access_response_rows"], eid_p31_list)
    # Validate refinement envelope compatibility
    ProfileRefinements.from_dict({"transaction_model": tx_model})

    # Field 22: dependent_load_latency
    by_regime_target: Dict[Tuple[str, float], Mapping[str, Any]] = {
        (str(r["regime_label"]), round(float(r["target_bw_fraction"]), 2)): r
        for r in p32["loaded_latency_rows"]
    }
    loaded_curve = CurvePayload(
        axes=(
            {"name": "regime_label", "unit": "category"},
            {"name": "working_set_bytes", "unit": "bytes"},
            {"name": "target_bw_fraction", "unit": "ratio"},
        ),
        outputs=(
            {"name": "dependent_load_latency_ns", "unit": "ns"},
            {"name": "dependent_load_latency_cycles", "unit": "cycles"},
            {"name": "concurrent_hbm_bandwidth", "unit": "GB/s"},
            {"name": "achieved_bw_fraction", "unit": "ratio"},
        ),
        rows=tuple(
            {
                "regime_label": str(r["regime_label"]),
                "working_set_bytes": int(r["working_set_bytes"]),
                "target_bw_fraction": float(r["target_bw_fraction"]),
                "dependent_load_latency_ns": float(r["dependent_load_latency_ns"]),
                "dependent_load_latency_cycles": float(r["dependent_load_latency_cycles"]),
                "concurrent_hbm_bandwidth": float(r["concurrent_hbm_bandwidth_gbps"]),
                "achieved_bw_fraction": float(r["achieved_bw_fraction"]),
            }
            for r in p32["loaded_latency_rows"]
        ),
        interpolation="regime_local",
        extrapolation="forbidden",
    )
    ev_dependent_latency = EvidenceValue(
        status="measured",
        support="supported",
        unit="ns",
        scope="device",
        value={
            "unloaded_l1_8kib_ns": float(by_regime_target[("L1_8KiB", 0.0)]["dependent_load_latency_ns"]),
            "unloaded_l2_2mib_ns": float(by_regime_target[("L2_2MiB", 0.0)]["dependent_load_latency_ns"]),
            "unloaded_hbm_64mib_ns": float(by_regime_target[("HBM_64MiB", 0.0)]["dependent_load_latency_ns"]),
            "loaded_95pct_l1_8kib_ns": float(by_regime_target[("L1_8KiB", 0.95)]["dependent_load_latency_ns"]),
            "loaded_95pct_l2_2mib_ns": float(by_regime_target[("L2_2MiB", 0.95)]["dependent_load_latency_ns"]),
            "loaded_95pct_hbm_64mib_ns": float(by_regime_target[("HBM_64MiB", 0.95)]["dependent_load_latency_ns"]),
            "reference_peak_hbm_read_bw_gbps": float(p32["config"]["reference_peak_hbm_read_bw_gbps"]),
            "curve": loaded_curve.to_dict(),
        },
        coverage={
            "working_sets_bytes": [8192, 524288, 2097152, 67108864],
            "target_bw_fractions": [0.0, 0.25, 0.5, 0.75, 0.95],
        },
        uncertainty={
            "max_rel_iqr": max(float(r["rel_iqr"]) for r in p32["loaded_latency_rows"]),
        },
        evidence_ids=tuple(eid_p32_list),
    )

    # Evaluate Gates G7 & G8 FIRST so the exact frozen blocked-CV hyperparameters, training z-score
    # normalization statistics, row quality flags, and coverage policy are serialized inside
    # HardwareProfile.core["memory_concurrency_curve"] for exact cardless reconstruction by op_sim/memory.py!
    g7_g8 = evaluate_gates_g7_g8(p33["memory_parallelism_rows"])
    est_meta = g7_g8["G7_memory_generalization"]["estimator_full_metadata"]

    feature_normalization = {
        "convention": "population_zscore_over_training_rows",
        "std_floor": 1e-12,
        "kernel_weight_epsilon": 1e-12,
        "intercept_ridge_epsilon": 1e-12,
        "hard_regime_axis_index": 0,
        "concurrency_continuous_axis_indices": [1, 2, 3],
        "locality_continuous_axis_indices": [4, 5, 6, 7, 8],
        "target_transform": "ln(max(1e-9, useful_bandwidth))",
        "inverse_target_transform": "exp(pred_ln_bandwidth)",
        "means": [float(v) for v in est_meta["feature_means"]],
        "stds": [float(v) for v in est_meta["feature_stds"]],
        "cv_selection": {
            "cv_scheme": str(est_meta["cv_scheme"]),
            "cv_group_keys": list(est_meta["cv_group_keys"]),
            "cv_block_count": int(est_meta["cv_block_count"]),
            "train_cv_log_mae": float(est_meta["train_cv_log_mae"]),
        },
    }
    row_quality_flags = {
        "unstable_rel_iqr_threshold": 0.10,
        "total_training_rows": len(p33_train_rows),
        "stable_training_rows": sum(1 for r in p33_train_rows if not bool(r.get("unstable_cell"))),
        "unstable_training_rows": sum(1 for r in p33_train_rows if bool(r.get("unstable_cell"))),
        "unstable_row_indices": [
            idx for idx, r in enumerate(p33_train_rows) if bool(r.get("unstable_cell"))
        ],
        "per_row_flags": [
            "unstable_high_iqr" if bool(r.get("unstable_cell")) else "stable"
            for r in p33_train_rows
        ],
    }
    coverage_policy = {
        "extrapolation": "forbidden",
        "out_of_coverage_action": "fallback_analytical_or_insufficient_evidence",
        "byte_basis": "useful_logical_bytes",
        "timing_scope": "batched_stream_inclusive",
        "supported_working_set_modes": sorted({str(r["working_set_mode"]) for r in p33_train_rows}),
        "useful_bytes_range": [
            min(int(r["useful_bytes"]) for r in p33_train_rows),
            max(int(r["useful_bytes"]) for r in p33_train_rows),
        ],
        "active_waves_device_range": [
            min(int(r["active_waves_device"]) for r in p33_train_rows),
            max(int(r["active_waves_device"]) for r in p33_train_rows),
        ],
        "load_groups_q_range": [
            min(int(r["load_groups_q"]) for r in p33_train_rows),
            max(int(r["load_groups_q"]) for r in p33_train_rows),
        ],
        "cta_span_bytes_range": [
            min(int(r["cta_span_bytes"]) for r in p33_train_rows),
            max(int(r["cta_span_bytes"]) for r in p33_train_rows),
        ],
        "row_pitch_bytes_range": [
            min(int(r["row_pitch_bytes"]) for r in p33_train_rows),
            max(int(r["row_pitch_bytes"]) for r in p33_train_rows),
        ],
    }
    estimator_contract = {
        "feature_version": P33_FEATURE_VERSION,
        "selected_bandwidth_h_conc": float(est_meta["selected_bandwidth_h_conc"]),
        "selected_bandwidth_h_loc": float(est_meta["selected_bandwidth_h_loc"]),
        "selected_ridge": float(est_meta["selected_ridge"]),
        "feature_definitions": [dict(d) for d in P33_FEATURE_DEFINITIONS],
        "feature_normalization": feature_normalization,
        "row_quality_flags": row_quality_flags,
        "coverage_policy": coverage_policy,
    }

    # Field 23: memory_concurrency_curve (training curve + locality summary + frozen cardless estimator contract)
    locality_summary = summarize_p33_locality_findings(p33["memory_parallelism_rows"])
    mempar_curve = CurvePayload(
        axes=(
            {"name": "working_set_mode", "unit": "category"},
            {"name": "useful_bytes", "unit": "bytes"},
            {"name": "block_threads", "unit": "threads"},
            {"name": "target_blocks_per_cu", "unit": "blocks_per_cu"},
            {"name": "active_waves_device", "unit": "count"},
            {"name": "load_groups_q", "unit": "count"},
            {"name": "cta_span_bytes", "unit": "bytes"},
            {"name": "row_pitch_bytes", "unit": "bytes"},
            {"name": "logical_row_used_bytes", "unit": "bytes"},
            {"name": "task_permutation", "unit": "category"},
            {"name": "grid_ctas", "unit": "count"},
            {"name": "base_offset_bytes", "unit": "bytes"},
        ),
        outputs=(
            {"name": "useful_bandwidth", "unit": "GB/s"},
            {"name": "D_128B", "unit": "bins"},
            {"name": "D_2KiB", "unit": "bins"},
            {"name": "D_8KiB", "unit": "bins"},
            {"name": "D_64KiB", "unit": "bins"},
            {"name": "delta_cta_median_bytes", "unit": "bytes"},
            {"name": "median_latency", "unit": "us"},
        ),
        rows=tuple(
            {
                "working_set_mode": str(r["working_set_mode"]),
                "useful_bytes": int(r["useful_bytes"]),
                "block_threads": int(r["block_threads"]),
                "target_blocks_per_cu": int(r["target_blocks_per_cu"]),
                "active_waves_device": int(r["active_waves_device"]),
                "active_waves_per_cu": int(r["active_waves_per_cu"]),
                "load_groups_q": int(r["load_groups_q"]),
                "cta_span_bytes": int(r["cta_span_bytes"]),
                "row_pitch_bytes": int(r["row_pitch_bytes"]),
                "logical_row_used_bytes": int(r["logical_row_used_bytes"]),
                "task_permutation": str(r["task_permutation"]),
                "grid_ctas": int(r["grid_ctas"]),
                "base_offset_bytes": int(r["base_offset_bytes"]),
                "useful_bandwidth": float(r["useful_bandwidth_gbps"]),
                "D_128B": float(r["D_128B"]),
                "D_2KiB": float(r["D_2KiB"]),
                "D_8KiB": float(r["D_8KiB"]),
                "D_64KiB": float(r["D_64KiB"]),
                "delta_cta_median_bytes": float(r["delta_cta_median_bytes"]),
                "median_latency": float(r["median_us"]),
                "rel_iqr": float(r["rel_iqr"]),
                "unstable_cell": bool(r.get("unstable_cell")),
                "quality_flag": "unstable_high_iqr" if bool(r.get("unstable_cell")) else "stable",
            }
            for r in p33_train_rows
        ),
        interpolation="regime_local",
        extrapolation="forbidden",
    )
    ev_mem_concurrency = EvidenceValue(
        status="measured",
        support="supported",
        unit="GB/s",
        scope="device",
        value={
            "locality_summary": locality_summary,
            "gvmcnt_inflight_verified": all(
                bool(v["verified_exact_inflight_depth"]) for v in p33_burst_report.values()
            ),
            "estimator_contract": estimator_contract,
            "curve": mempar_curve.to_dict(),
        },
        coverage={
            "resident_fractions": sorted({round(float(r["resident_fraction"]), 4) for r in p33_train_rows}),
            "load_groups_q": [1, 2, 4, 8],
            "cta_span_bytes": [128, 256, 512, 1024],
            "row_pitch_bytes": sorted({int(r["row_pitch_bytes"]) for r in p33_train_rows}),
            "task_permutations": sorted({str(r["task_permutation"]) for r in p33_train_rows}),
            "useful_bytes": sorted({int(r["useful_bytes"]) for r in p33_train_rows}),
            "selected_bandwidth_h_conc": float(est_meta["selected_bandwidth_h_conc"]),
            "selected_bandwidth_h_loc": float(est_meta["selected_bandwidth_h_loc"]),
            "selected_ridge": float(est_meta["selected_ridge"]),
            "feature_version": P33_FEATURE_VERSION,
            "feature_definitions": [dict(d) for d in P33_FEATURE_DEFINITIONS],
            "feature_normalization": feature_normalization,
            "row_quality_flags": row_quality_flags,
            "coverage_policy": coverage_policy,
        },
        uncertainty={
            "median_rel_iqr": _quantile_sorted(
                sorted(float(r["rel_iqr"]) for r in p33_train_rows), 0.50
            )
        },
        evidence_ids=(eid_p33_train,),
    )

    # Verify exact cardless reconstruction from `ev_mem_concurrency` alone across every held-out row!
    for hp in list(g7_g8["holdout_predictions"]) + list(g7_g8["narrow_transfer_predictions"]):
        replayed_bw = predict_p33_bandwidth_from_profile(ev_mem_concurrency, hp)
        if not math.isclose(replayed_bw, float(hp["predicted_locality_bandwidth_gbps"]), rel_tol=1e-11):
            raise RuntimeError(
                f"Cardless P33 profile reconstruction mismatch on condition {hp['condition_id']}: "
                f"{replayed_bw} != {hp['predicted_locality_bandwidth_gbps']}"
            )

    core_fields = {
        "stream_bandwidth": ev_stream_bandwidth.to_dict(),
        "cache_transition_curve": ev_cache_transition.to_dict(),
        "access_response": ev_access_response.to_dict(),
        "dependent_load_latency": ev_dependent_latency.to_dict(),
        "memory_concurrency_curve": ev_mem_concurrency.to_dict(),
    }
    # Round-trip validate all 5 EvidenceValues
    for k, ev_dict in core_fields.items():
        EvidenceValue.from_dict(ev_dict)

    # -------------------------------------------------------------------------
    # Evaluate Gates G3, G4, G7, G8
    # -------------------------------------------------------------------------
    p31_corr = dict(p31.get("correctness") or {})
    p31_warm_writes_ok = (
        bool(p31_corr.get("all_warm_writes_verified", True))
        and int(p31_corr.get("warm_write_aliasing_conflicts", 0)) == 0
    )

    zero_spills_all = all(
        int(compiler_meta[p]["resource_summary"]["total_spill_ops"]) == 0
        and all(
            not bool(kinfo["has_spill"])
            for kinfo in compiler_meta[p]["resource_summary"]["kernels"].values()
        )
        for p in P3_PROBE_NAMES
    )
    all_probes_correct = (
        all(bool(raw_outputs[p]["correctness"]["passed"]) for p in P3_PROBE_NAMES)
        and p31_warm_writes_ok
    )
    all_gvmcnt_verified = all(
        bool(v["verified_exact_inflight_depth"]) for v in p33_burst_report.values()
    )

    unstable_counts = {
        "p30_stream": sum(1 for r in p30["stream_bandwidth_rows"] if r.get("unstable_cell")),
        "p30_cache": sum(1 for r in p30["cache_transition_rows"] if r.get("unstable_cell")),
        "p31_transactions": sum(1 for r in p31["access_response_rows"] if r.get("unstable_cell")),
        "p32_loaded_chase": sum(1 for r in p32["loaded_latency_rows"] if r.get("unstable_cell")),
        "p33_memory_parallelism": sum(1 for r in p33["memory_parallelism_rows"] if r.get("unstable_cell")),
    }
    min_blocks_all = min(int(raw_outputs[p]["config"]["blocks"]) for p in P3_PROBE_NAMES)

    t0_meta = telemetry_samples[0] if telemetry_samples else {}
    dev_name_raw = str(dev.get("name") or "gpu").strip()
    vendor_id = "metax" if ("metax" in dev_name_raw.lower() or "mxc" in dev_name_raw.lower()) else "generic"
    env_dict = {
        "driver_version": str(t0_meta.get("driver_version") or ""),
        "sdk_version": str(t0_meta.get("sdk_version") or ""),
        "compiler_version": compiler_version,
        "compiler_flags": list(compile_flags),
        "clock_policy": "observed",
    }
    return {
        "schema_version": "1.0",
        "part_id": "part_p3_v1_1",
        "probe_family": "P3",
        "probe_group": "P3",
        "target": {
            "vendor": vendor_id,
            "architecture": "xcore1000" if vendor_id == "metax" else dev_name_raw,
            "device_id": "mxc550" if "c550" in dev_name_raw.lower() else dev_name_raw.lower().replace(" ", "_"),
            "partition_id": "default",
        },
        "environment": env_dict,
        "fields_covered": [
            "stream_bandwidth",
            "cache_transition_curve",
            "access_response",
            "dependent_load_latency",
            "memory_concurrency_curve",
        ],
        "refinements_covered": ["transaction_model"],
        "capture_metadata": {
            "physical_gpu_env": physical_gpu_env,
            "visible_device_index": 0,
            "pci_bus_id": t0_meta.get("pci_bus_id", ""),
            "elapsed_wall_seconds": round(elapsed_wall_s, 3),
            "device": dev,
            "environment": env_dict,
            "clock_samples_mhz": clock_mhz_samples,
            "temperature_samples_c": temp_c_samples,
        },
        "sentinel_session": {
            "within_drift_budget": sentinel_session_ok,
            "max_allowed_drift": 0.05,
            "session_baseline_us": session_base_us,
            "max_intra_probe_relative_drift": max_intra_probe_drift,
            "max_cross_probe_session_relative_drift": max_session_cross_probe_drift,
            "per_probe": {p: raw_outputs[p]["sentinel"] for p in P3_PROBE_NAMES},
        },
        "compiler_introspection": {
            "probes": dict(compiler_meta),
            "p33_gvmcnt_burst_verification": {str(k): dict(v) for k, v in p33_burst_report.items()},
        },
        "core_fields": core_fields,
        "refinements": {
            "transaction_model": tx_model,
        },
        "locality_findings": locality_summary,
        "gates": {
            "G3_correctness": {
                "passed": all_probes_correct and zero_spills_all and all_gvmcnt_verified,
                "all_probes_numerical_passed": all_probes_correct,
                "p31_all_warm_writes_verified": p31_warm_writes_ok,
                "p31_warm_write_verified_conditions": int(p31_corr.get("warm_write_verified_conditions", 0)),
                "p31_warm_write_aliasing_conflicts": int(p31_corr.get("warm_write_aliasing_conflicts", 0)),
                "zero_spills_across_all_kernels": zero_spills_all,
                "p33_gvmcnt_inflight_verified": all_gvmcnt_verified,
            },
            "G4_measurement_stability": {
                "passed": (min_blocks_all >= 3) and sentinel_session_ok,
                "min_randomized_blocks": min_blocks_all,
                "sentinel_within_5pct": sentinel_session_ok,
                "max_intra_probe_drift": max_intra_probe_drift,
                "max_cross_probe_session_drift": max_session_cross_probe_drift,
                "unstable_cell_counts": unstable_counts,
            },
            "G7_memory_generalization": g7_g8["G7_memory_generalization"],
            "G8_locality_contribution": g7_g8["G8_locality_contribution"],
            "p33_holdout_evaluation": {
                "holdout_predictions": g7_g8["holdout_predictions"],
                "intervention_pairs_gt10pct": g7_g8["intervention_pairs_gt10pct"],
                "narrow_transfer_predictions": g7_g8["narrow_transfer_predictions"],
                "narrow_transfer_intervention_pairs_gt10pct": g7_g8["narrow_transfer_intervention_pairs_gt10pct"],
            },
        },
        "probe_records": [r.to_dict() for r in records],
        "raw_probe_outputs": {p: raw_outputs[p] for p in P3_PROBE_NAMES},
    }


def _atomic_write_json(target_path: Path, data: Mapping[str, Any]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(target_path))
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def run_p3_suite(
    *,
    build_dir: Path = DEFAULT_BUILD_DIR,
    out_json: Path = DEFAULT_OUT_JSON,
    physical_gpu: str = "2",
    blocks: int = 3,
    reps: int = 5,
    warmup: int = 2,
    seed: int = 20261219,
) -> Dict[str, Any]:
    """Compile all 4 P3 probes, inspect assembly, execute on isolated GPU, and write `part_p3.json`."""
    t_start = time.monotonic()
    build_dir = build_dir.resolve()
    build_dir.mkdir(parents=True, exist_ok=True)

    compiler_version = get_mxcc_version()
    compile_flags = ("-gcc-version=11", "-x", "maca", "-std=c++17", "-O3")
    include_dirs = (SRC_ROOT,)

    compiler_meta: Dict[str, Dict[str, Any]] = {}
    p33_burst_report: Dict[int, Dict[str, Any]] = {}

    for probe_name in P3_PROBE_NAMES:
        cu_path = PROBES_DIR / f"{probe_name}.cu"
        asm_path = build_dir / f"{probe_name}.s"
        bin_path = build_dir / probe_name

        compile_xcore1000_assembly(cu_path, asm_path, include_dirs=include_dirs)
        compile_maca_binary(cu_path, bin_path, include_dirs=include_dirs)

        asm_kernels = parse_xcore1000_asm_file(asm_path, kernels_only=True)
        inst_totals, res_summary = _aggregate_asm_summary(asm_kernels)
        if int(res_summary["total_spill_ops"]) != 0 or any(
            bool(k["has_spill"]) for k in res_summary["kernels"].values()
        ):
            raise RuntimeError(f"Register spill detected in {probe_name}: {res_summary}")

        if probe_name == "p33_memory_parallelism":
            p33_burst_report = analyze_p33_gvmcnt_bursts(asm_path.read_text(encoding="utf-8"))
            for q, rep in p33_burst_report.items():
                if not rep["verified_exact_inflight_depth"]:
                    raise RuntimeError(f"p33 Q={q} failed assembly gvmcnt burst check: {rep}")

        compiler_meta[probe_name] = {
            "source_path": str(cu_path),
            "asm_path": str(asm_path),
            "binary_path": str(bin_path),
            "source_hash": sha256_file(cu_path),
            "asm_hash": sha256_file(asm_path),
            "binary_hash": sha256_file(bin_path),
            "instruction_totals": inst_totals,
            "resource_summary": res_summary,
            "runtime_kernels": [],
        }

    env = dict(os.environ)
    env["MACA_VISIBLE_DEVICES"] = str(physical_gpu)

    telemetry_samples: List[Dict[str, Any]] = [query_gpu_telemetry(str(physical_gpu))]
    raw_outputs: Dict[str, Dict[str, Any]] = {}

    for probe_name in P3_PROBE_NAMES:
        bin_path = Path(compiler_meta[probe_name]["binary_path"])
        raw_json_path = build_dir / f"{probe_name}_raw.json"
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
            "--seed",
            str(seed),
            "--out",
            str(raw_json_path),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"Probe {probe_name} exited with code {res.returncode}.\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        parsed_raw = json.loads(raw_json_path.read_text(encoding="utf-8"))
        raw_outputs[probe_name] = parsed_raw
        compiler_meta[probe_name]["runtime_kernels"] = parsed_raw.get("runtime_kernels", [])
        telemetry_samples.append(query_gpu_telemetry(str(physical_gpu)))

    elapsed_s = time.monotonic() - t_start
    payload = assemble_part_p3_payload(
        raw_outputs=raw_outputs,
        compiler_meta=compiler_meta,
        p33_burst_report=p33_burst_report,
        compiler_version=compiler_version,
        compile_flags=compile_flags,
        telemetry_samples=telemetry_samples,
        physical_gpu_env=str(physical_gpu),
        elapsed_wall_s=elapsed_s,
    )
    _atomic_write_json(out_json.resolve(), payload)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compile and run Phase 1 P3 memory & locality probes.")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument(
        "--gpu",
        type=str,
        default=os.environ.get("MACA_VISIBLE_DEVICES", "2"),
        help="Physical GPU index assigned to MACA_VISIBLE_DEVICES (default: 2)",
    )
    parser.add_argument("--device", type=int, default=None, help="Alias for --gpu when invoked by capture.py.")
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args(argv)
    resolved_gpu = str(args.device) if args.device is not None else str(args.gpu)

    payload = run_p3_suite(
        build_dir=args.build_dir,
        out_json=args.out,
        physical_gpu=resolved_gpu,
        blocks=args.blocks,
        reps=args.reps,
        warmup=args.warmup,
        seed=args.seed,
    )
    g3 = payload["gates"]["G3_correctness"]["passed"]
    g4 = payload["gates"]["G4_measurement_stability"]["passed"]
    g7 = payload["gates"]["G7_memory_generalization"]["passed"]
    g8 = payload["gates"]["G8_locality_contribution"]["passed"]
    print(
        f"[P3] Wrote {args.out} in {payload['capture_metadata']['elapsed_wall_seconds']:.2f}s | "
        f"G3={g3} G4={g4} G7={g7} (med_APE={payload['gates']['G7_memory_generalization']['median_bandwidth_ape']:.4f}, "
        f"p90_APE={payload['gates']['G7_memory_generalization']['p90_bandwidth_ape']:.4f}) "
        f"G8={g8} | session_drift={payload['sentinel_session']['max_cross_probe_session_relative_drift']:.4f}"
    )
    return 0 if (g3 and g4 and g7 and g8) else 1


if __name__ == "__main__":
    raise SystemExit(main())
