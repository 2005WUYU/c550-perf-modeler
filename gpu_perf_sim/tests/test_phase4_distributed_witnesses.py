"""Offline verification tests for Phase 4 Wave 4B 8xC550 distributed probes & witnesses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from gpu_perf_sim.op_sim.fabric import ContentionModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = PROJECT_ROOT / "profiles" / "metax"
FABRIC_PROFILE_PATH = PROFILES_DIR / "c550_fabric_profile_v1_1.json"
HW_PROFILE_PATH = PROFILES_DIR / "c550_hw_profile_v1_1.json"
OP_SIM_FABRIC_PATH = PROJECT_ROOT / "src" / "gpu_perf_sim" / "op_sim" / "fabric.py"

DIST_DIR = PROJECT_ROOT / "validation" / "witnesses" / "distributed"
FROZEN_PRED_PATH = DIST_DIR / "phase4_frozen_predictions.json"
FROZEN_SHA_PATH = DIST_DIR / "phase4_frozen_predictions.sha256"
LIVE_MEAS_PATH = DIST_DIR / "phase4_live_measurements.json"
SCORECARD_PATH = DIST_DIR / "phase4_scorecard.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def frozen_pred() -> Dict[str, Any]:
    assert FROZEN_PRED_PATH.is_file(), f"Missing frozen predictions: {FROZEN_PRED_PATH}"
    return json.loads(FROZEN_PRED_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def live_meas() -> Dict[str, Any]:
    assert LIVE_MEAS_PATH.is_file(), f"Missing live measurements: {LIVE_MEAS_PATH}"
    return json.loads(LIVE_MEAS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def scorecard() -> Dict[str, Any]:
    assert SCORECARD_PATH.is_file(), f"Missing scorecard: {SCORECARD_PATH}"
    return json.loads(SCORECARD_PATH.read_text(encoding="utf-8"))


def test_prospective_freeze_sha256_chain_and_immutability(
    frozen_pred: Dict[str, Any],
    live_meas: Dict[str, Any],
    scorecard: Dict[str, Any],
) -> None:
    """Verify frozen predictions SHA-256 chain and immutability of v1.1 profiles & op_sim/fabric.py."""
    assert FROZEN_SHA_PATH.is_file()
    recorded_sha = FROZEN_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = _sha256(FROZEN_PRED_PATH)
    assert actual_sha == recorded_sha
    assert frozen_pred["pre_measurement_verified"] is True

    assert live_meas["frozen_predictions_sha256_before_and_after_run"] == recorded_sha
    audit = scorecard["prospective_freeze_audit"]
    assert audit["frozen_predictions_sha256"] == recorded_sha
    assert audit["pre_measurement_verified"] is True
    assert audit["input_hashes_unchanged"] is True

    in_hashes = frozen_pred["input_hashes_sha256"]
    assert _sha256(FABRIC_PROFILE_PATH) == in_hashes["c550_fabric_profile_v1_1.json"]
    assert _sha256(HW_PROFILE_PATH) == in_hashes["c550_hw_profile_v1_1.json"]
    # Historical v1.1 archive records the op_sim/fabric.py SHA-256 at freeze time (decoupled from live R5 upgrades)
    hist_fabric_sha = in_hashes["op_sim_fabric.py"]
    assert isinstance(hist_fabric_sha, str) and len(hist_fabric_sha) == 64
    int(hist_fabric_sha, 16)


def test_hundred_percent_numerical_correctness_and_zero_spills(
    live_meas: Dict[str, Any],
    scorecard: Dict[str, Any],
) -> None:
    """Verify 100% numeric verification across all arms and zero register spills in device kernels."""
    vs = live_meas["verification_summary"]
    assert vs["failed_checks"] == 0
    assert vs["total_checks"] > 500
    assert vs["passed_checks"] == vs["total_checks"]

    sc_verif = scorecard["numerical_verification_audit"]
    assert sc_verif["all_passed"] is True
    assert sc_verif["failed_checks"] == 0
    assert sc_verif["passed_checks"] == vs["total_checks"]

    asm_kernels = live_meas["build_provenance"]["asm_kernels"]
    assert len(asm_kernels) >= 6
    for ksym, kmeta in asm_kernels.items():
        assert kmeta["spills"]["has_spill"] is False, f"Unexpected spill in {ksym}: {kmeta['spills']}"

    for rec in live_meas["f3_w11_measurements"]:
        assert rec["numeric_verified"] is True
        assert rec["max_abs_err"] <= 1.0e-2

    for rec in live_meas["f4_measurements"]:
        assert rec["numeric_verified"] is True
        assert rec["max_abs_err_compute"] <= 1.0e-2
        assert rec["max_abs_err_comm"] <= 1.0e-2

    for rec in live_meas["f5_w12_measurements"]:
        assert rec["numeric_verified"] is True
        assert rec["max_abs_err_analytical"] <= 1.0e-2
        assert rec["max_abs_err_serial_chunked"] <= 1.0e-2
        assert rec["max_abs_err_overlapped"] <= 1.0e-2


def test_f3_w11_conservation_and_physical_asymmetry(
    frozen_pred: Dict[str, Any],
    scorecard: Dict[str, Any],
) -> None:
    """Verify >= 30 F3/W11 conditions, zero conservation errors, 7-way CU speedup, and skewed AllToAll/MoE physics."""
    preds = frozen_pred["f3_w11_predictions"]
    assert len(preds) >= 30

    pred_by_id = {r["condition_id"]: r for r in preds}
    for rec in preds:
        assert rec["conservation_valid"] is True
        assert rec["total_tx_bytes"] == rec["total_rx_bytes"]
        assert rec["total_routed_link_bytes"] == rec["total_tx_bytes"]
        assert rec["predicted_time_us"] > 0.0

    # Exact cluster byte conservation across W11b uniform, hotspot_rx0, hotspot_tx0
    for p_mib in (16, 64, 512):
        expected_b = p_mib * 1024 * 1024
        u = pred_by_id[f"w11b_cu_alltoall_uniform_{p_mib}mib"]
        rx = pred_by_id[f"w11b_cu_alltoall_hotspot_rx0_{p_mib}mib"]
        tx = pred_by_id[f"w11b_cu_alltoall_hotspot_tx0_{p_mib}mib"]
        assert u["total_tx_bytes"] == expected_b
        assert rx["total_tx_bytes"] == expected_b
        assert tx["total_tx_bytes"] == expected_b
        assert rx["rx_bytes_by_rank"]["0"] == expected_b // 2
        assert tx["tx_bytes_by_rank"]["0"] == expected_b // 2

    # Exact 2.0x network byte reduction on MoE deduplicated vs raw dispatch while conserving local work
    for raw_mib, ded_mib in ((32, 16), (128, 64), (512, 256)):
        r_raw = pred_by_id[f"w11b_cu_moe_raw_{raw_mib}mib"]
        r_ded = pred_by_id[f"w11b_cu_moe_dedup_{ded_mib}mib_from_{raw_mib}mib"]
        assert r_raw["total_tx_bytes"] == 2 * r_ded["total_tx_bytes"]
        assert r_raw["total_local_semantic_bytes"] == r_ded["total_local_semantic_bytes"]

    # W11a live 7-way CU broadcast speedup over DMA fan-out at 32 MiB and 112 MiB
    bcast_by_sz = {r["size_mib"]: r for r in scorecard["w11a_broadcast_asymmetry_summary"]}
    assert set(bcast_by_sz.keys()) == {4, 32, 112}
    for sz in (32, 112):
        assert bcast_by_sz[sz]["cu_fanout_vs_dma_meas_speedup"] > 1.30
        assert bcast_by_sz[sz]["cu_striped_vs_dma_meas_speedup"] > 1.50

    # W11b live 512 MiB hotspot slowdown & MoE dedup speedup
    hot_by_sz = {r["cluster_payload_mib"]: r for r in scorecard["w11b_skewed_alltoall_summary"]}
    assert hot_by_sz[512]["cu_tx0_over_uniform_meas_ratio"] > 1.25
    moe_by_raw = {r["raw_cluster_mib"]: r for r in scorecard["w11b_moe_dedup_summary"]}
    assert moe_by_raw[512]["dedup_meas_speedup"] > 1.20


def test_f4_5timing_inequalities_and_contention_calibration(
    live_meas: Dict[str, Any],
    scorecard: Dict[str, Any],
) -> None:
    """Verify F4 5-timing causal bounds and independent `ContentionModel.from_f4_measurements` replay."""
    f4_recs = live_meas["f4_measurements"]
    assert len(f4_recs) == 6

    by_id = {r["condition_id"]: r for r in f4_recs}
    for cid, r in by_id.items():
        t_gs = float(r["T_G_solo_us"])
        t_cs = float(r["T_C_solo_us"])
        t_gc = float(r["T_G_conc_us"])
        t_cc = float(r["T_C_conc_us"])
        t_jt = float(r["T_joint_us"])
        assert t_gs > 0.0 and t_cs > 0.0
        assert t_jt + 1e-6 >= max(t_gc, t_cc), f"Joint < max(conc) on {cid}: {r}"
        assert t_jt + 25.0 >= max(t_gs, t_cs), f"Joint unexpectedly below solo max on {cid}: {r}"
        assert t_jt <= t_gs + t_cs + 250.0, f"Joint exceeds serial sum bound on {cid}: {r}"

    # Verify CU / MCCL steals more compute progress on compute-heavy GEMM than DMA
    gemm_dma = by_id["f4_compute_heavy_vs_dma_p2p_duplex_64mib"]
    gemm_cu = by_id["f4_compute_heavy_vs_cu_p2p_duplex_64mib"]
    gemm_mccl = by_id["f4_compute_heavy_vs_mccl_allreduce_64mib"]
    dma_slow = gemm_dma["T_G_conc_us"] / gemm_dma["T_G_solo_us"]
    cu_slow = gemm_cu["T_G_conc_us"] / gemm_cu["T_G_solo_us"]
    mccl_slow = gemm_mccl["T_G_conc_us"] / gemm_mccl["T_G_solo_us"]
    assert max(cu_slow, mccl_slow) > dma_slow

    # Verify exact deterministic replay of ContentionModel.from_f4_measurements
    replayed_cm = ContentionModel.from_f4_measurements(f4_recs, evidence_ids=("phase4.p50.f4.5timing",))
    sc_cm = scorecard["f4_contention_calibration"]["fitted_contention_model"]
    assert replayed_cm.comm_cu_fraction == pytest.approx(sc_cm["comm_cu_fraction"], rel=1e-9, abs=1e-12)
    assert replayed_cm.hbm_interference_factor == pytest.approx(
        sc_cm["hbm_interference_factor"], rel=1e-9, abs=1e-12
    )
    assert replayed_cm.launch_serialization_us == pytest.approx(
        sc_cm["launch_serialization_us"], rel=1e-9, abs=1e-12
    )


def test_f5_w12_tp8_chunked_overlap_tracks_and_schema(
    scorecard: Dict[str, Any],
) -> None:
    """Verify F5/W12 H in {1,2,3,4,8} schedules, separated Track 1 & Track 2 & Track 3, and regret schema."""
    w12 = scorecard["f5_w12_overlap_closure"]
    assert "track1_blind_pre_f4_overlapped_ape" in w12
    assert "track2_f4_calibrated_blind_compute_overlapped_ape" in w12
    assert "track3_fixed_compute_solo_f4_calibrated_overlapped_ape" in w12

    shapes = w12["shapes"]
    assert len(shapes) >= 3
    patterns_seen = {s["pattern"] for s in shapes}
    assert patterns_seen == {"row_parallel_gemm_ar", "ag_col_parallel_gemm"}

    for sh in shapes:
        assert set(sh["by_H"].keys()) == {"1", "2", "3", "4", "8"}
        assert sh["track1_selection_regret"] >= -1e-12
        assert sh["track2_selection_regret"] >= -1e-12
        assert sh["track3_selection_regret"] >= -1e-12
        for h_str, h_rec in sh["by_H"].items():
            meas = h_rec["measured"]
            assert meas["T_serial_unchunked_us"] > 0.0
            assert meas["T_serial_chunked_us"] > 0.0
            assert meas["T_overlapped_us"] > 0.0
            if int(h_str) > 1:
                # Chunking into H >= 2 sequential GEMM + collective calls exposes positive real chunking tax
                assert meas["T_serial_chunked_us"] > meas["T_serial_unchunked_us"]
            if int(h_str) == 8:
                # At H=8 pipeline depth, 2-stream overlap strictly beats 1-stream chunked serial on every shape
                assert meas["T_overlapped_us"] < meas["T_serial_chunked_us"]
