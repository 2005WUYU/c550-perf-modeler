"""Verification tests for Phase 1 Wave 2 P3 memory/locality probes (Fields 19-23 + Gates G7 & G8)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict

import pytest

from gpu_perf_sim.hw_probe.archive import (
    DeterministicProfileBuilder,
    EvidenceArchive,
    EvidenceArchiveWriter,
    ProbeRecord,
    verify_archive,
)
from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import (
    parse_xcore1000_asm_file,
)
from gpu_perf_sim.hw_probe.probes.run_p3 import (
    P33_FEATURE_VERSION,
    P3_PROBE_NAMES,
    analyze_p33_gvmcnt_bursts,
    evaluate_gates_g7_g8,
    infer_transaction_model,
    predict_p33_bandwidth_from_profile,
)
from gpu_perf_sim.op_sim.profile import (
    CaptureEnvironment,
    CurvePayload,
    EvidenceValue,
    ProfileRefinements,
    TargetIdentity,
    load_hardware_profile,
    validate_curve_payload,
    validate_hardware_profile,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_ROOT = PROJECT_ROOT / "validation" / "fixtures" / "phase1_v1_1"
FIXTURE_P3_BUILD_DIR = FIXTURES_ROOT / "phase1_p3_v1_1"
PART_P3_V1_1_JSON = FIXTURES_ROOT / "phase1_capture" / "part_p3_v1_1.json"


def _reject_nonfinite(tok: str) -> Any:
    raise AssertionError(f"Non-finite JSON token {tok!r} found in part_p3.json")


@pytest.fixture(scope="module")
def part_p3() -> Dict[str, Any]:
    assert PART_P3_V1_1_JSON.is_file(), f"Expected captured P3 artifact at {PART_P3_V1_1_JSON}"
    raw_text = PART_P3_V1_1_JSON.read_text(encoding="utf-8")
    return json.loads(raw_text, parse_constant=_reject_nonfinite)


def test_part_p3_archive_and_hardware_profile_schema_integration(
    part_p3: Dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify every ProbeRecord, EvidenceValue (Fields 19-23), and Tier-2 transaction_model validate end-to-end."""
    expected_fields = {
        "stream_bandwidth",
        "cache_transition_curve",
        "access_response",
        "dependent_load_latency",
        "memory_concurrency_curve",
    }
    assert set(part_p3["core_fields"].keys()) == expected_fields
    assert "transaction_model" in part_p3["refinements"]

    archive_dir = tmp_path / "p3_evidence_archive"
    dev = part_p3["capture_metadata"]["device"]
    env_meta = part_p3["capture_metadata"]["environment"]

    writer = EvidenceArchiveWriter(
        archive_dir,
        archive_id="p3-validation-archive",
        target=TargetIdentity(
            vendor="metax",
            architecture="xcore1000",
            device_id=str(dev.get("name") or "gpu-device"),
            partition_id="default",
        ),
        environment=CaptureEnvironment.from_dict(env_meta),
    )

    records = [ProbeRecord.from_dict(r) for r in part_p3["probe_records"]]
    assert len(records) >= 15
    writer.append_records(records)
    rep = verify_archive(archive_dir)
    assert rep.valid

    reader = writer.open_reader()
    core_overrides = {
        k: EvidenceValue.from_dict(v) for k, v in part_p3["core_fields"].items()
    }
    refinements = ProfileRefinements.from_dict(part_p3["refinements"])

    builder = DeterministicProfileBuilder(reader)
    profile = builder.build_hardware_profile(
        profile_id="p3-partial-validated-profile",
        core_overrides=core_overrides,
        refinements=refinements,
        fill_missing_unknown=True,
    )
    validate_hardware_profile(profile, archive=reader)

    for key in expected_fields:
        assert profile.core[key].status == "measured"
        assert profile.core[key].support == "supported"
    assert profile.refinements.transaction_model["status"] == "inferred"


def test_zero_register_spills_and_p33_gvmcnt_inflight_depth(part_p3: Dict[str, Any]) -> None:
    """Verify 0 spills across all compiled P3 kernels in .s and exact Q={1,2,4,8} ldg_b128/gvmcnt bursts."""
    for probe_name in P3_PROBE_NAMES:
        asm_path = FIXTURE_P3_BUILD_DIR / f"{probe_name}.s"
        assert asm_path.is_file(), f"Missing assembly file {asm_path}"
        kernels = parse_xcore1000_asm_file(asm_path, kernels_only=True)
        assert kernels, f"No kernels parsed from {asm_path}"
        for sym, meta in kernels.items():
            assert not meta["has_spill"], f"Unexpected spill in {probe_name}:{sym}: {meta['spills']}"
            assert meta["spill_op_count"] == 0
            assert meta["private_size"] == 0
            assert meta["priv_segm_on"] == 0
            assert (meta["num_mt_regs"] or 0) > 0
            assert (meta["num_st_regs"] or 0) > 0
            assert (meta["max_warps_per_peu"] or 0) >= 6

    p33_asm_text = (FIXTURE_P3_BUILD_DIR / "p33_memory_parallelism.s").read_text(encoding="utf-8")
    burst_rep = analyze_p33_gvmcnt_bursts(p33_asm_text)
    assert set(burst_rep.keys()) == {1, 2, 4, 8}
    for q in (1, 2, 4, 8):
        info = burst_rep[q]
        assert info["verified_exact_inflight_depth"], f"Q={q} failed gvmcnt burst verification: {info}"
        assert info["ldg_b128_count"] == q
        assert info["non_128b_ldg_count"] == 0
        assert info["max_consecutive_ldg_b128_before_wait"] == q
        assert info["max_gvmcnt_wait_arg"] == q - 1


def test_correctness_checksums_and_sentinel_drift_gates(part_p3: Dict[str, Any]) -> None:
    """Verify Gate G3 (numerical/checksums + 0 spills) and Gate G4 (3 blocks + <= 5% sentinel drift)."""
    g3 = part_p3["gates"]["G3_correctness"]
    assert g3["passed"] is True
    assert g3["all_probes_numerical_passed"] is True
    assert g3["zero_spills_across_all_kernels"] is True
    assert g3["p33_gvmcnt_inflight_verified"] is True

    raw = part_p3["raw_probe_outputs"]
    assert raw["p30_stream_cache"]["correctness"]["passed"] is True
    assert raw["p30_stream_cache"]["correctness"]["ring_u64_checksum_exact"] is True
    assert raw["p30_stream_cache"]["correctness"]["sattolo_all_cycles_verified"] is True
    assert raw["p31_transactions"]["correctness"]["passed"] is True
    assert raw["p31_transactions"]["correctness"]["verified_condition_count"] >= 50
    assert raw["p32_loaded_chase"]["correctness"]["passed"] is True
    assert all(
        c["non_degenerate"] for c in raw["p32_loaded_chase"]["correctness"]["sattolo_cycles"]
    )
    assert raw["p33_memory_parallelism"]["correctness"]["passed"] is True
    assert raw["p33_memory_parallelism"]["correctness"]["exact_u64_verified_conditions"] >= 40

    g4 = part_p3["gates"]["G4_measurement_stability"]
    assert g4["passed"] is True
    assert g4["min_randomized_blocks"] >= 3
    assert g4["max_intra_probe_drift"] <= 0.05
    assert g4["max_cross_probe_session_drift"] <= 0.05

    sentinel = part_p3["sentinel_session"]
    assert sentinel["within_drift_budget"] is True
    assert sentinel["max_intra_probe_relative_drift"] <= 0.05
    assert sentinel["max_cross_probe_session_relative_drift"] <= 0.05


def test_fields_19_to_22_and_transaction_model_physics(part_p3: Dict[str, Any]) -> None:
    """Verify physical invariants on stream_bandwidth, cache_transition_curve, access_response, and dependent_load_latency."""
    # Field 19: stream_bandwidth
    f19 = part_p3["core_fields"]["stream_bandwidth"]["value"]
    stream_curve = CurvePayload.from_dict(f19["curve"])
    validate_curve_payload(stream_curve)
    modes_seen = {r["mode"] for r in stream_curve.rows}
    ws_seen = {int(r["working_set_target_bytes"]) for r in stream_curve.rows}
    ctas_seen = {int(r["grid_ctas"]) for r in stream_curve.rows}
    assert modes_seen == {"read", "write", "copy", "triad"}
    assert ws_seen == {32 * 1024 * 1024, 128 * 1024 * 1024, 256 * 1024 * 1024}
    assert {13, 26, 52, 104, 208, 416}.issubset(ctas_seen)

    # Check explicit useful-payload vs aggregate-traffic accounting ratios
    for r in stream_curve.rows:
        agg = float(r["aggregate_rw_bandwidth"])
        use = float(r["useful_payload_bandwidth"])
        assert agg > 100.0 and use > 50.0
        if r["mode"] in ("read", "write"):
            assert math.isclose(agg, use, rel_tol=1e-6)
        elif r["mode"] == "copy":
            assert math.isclose(agg, 2.0 * use, rel_tol=1e-6)
        elif r["mode"] == "triad":
            assert math.isclose(agg, 3.0 * use, rel_tol=1e-6)

    # Saturation check: 208 CTAs outperforms 13 CTAs significantly on 256 MiB read
    r256_by_cta = {
        int(r["grid_ctas"]): float(r["aggregate_rw_bandwidth"])
        for r in stream_curve.rows
        if r["mode"] == "read" and int(r["working_set_target_bytes"]) == 256 * 1024 * 1024
    }
    assert r256_by_cta[208] > r256_by_cta[13] * 2.5

    # Field 20: cache_transition_curve
    f20 = part_p3["core_fields"]["cache_transition_curve"]["value"]
    cache_curve = CurvePayload.from_dict(f20["curve"])
    validate_curve_payload(cache_curve)
    assert len(cache_curve.rows) >= 32
    assert int(cache_curve.rows[0]["working_set_bytes"]) == 4096
    assert int(cache_curve.rows[-1]["working_set_bytes"]) == 128 * 1024 * 1024
    tr = f20["transitions"]
    assert tr["l1_chase_latency_ns"] < tr["mid_cache_chase_latency_ns"] < tr["hbm_chase_latency_ns"]
    assert tr["cache_streaming_plateau_gbps"] > tr["hbm_streaming_plateau_gbps"] * 1.35

    # Field 21: access_response + Tier-2 transaction_model
    f21_curve = CurvePayload.from_dict(part_p3["core_fields"]["access_response"]["value"])
    validate_curve_payload(f21_curve)
    assert {int(r["element_bytes"]) for r in f21_curve.rows} == {1, 2, 4, 8, 16}
    assert {int(r["delta_bytes"]) for r in f21_curve.rows} == {0, 4, 16, 32, 64, 128}
    assert {int(r["active_lanes"]) for r in f21_curve.rows} == {1, 8, 16, 32, 64}
    assert {0, 1, 2, 4, 8, 16, 32, 64}.issubset({int(r["stride_elements"]) for r in f21_curve.rows})
    assert {r["op"] for r in f21_curve.rows} == {"read", "write"}
    assert {r["working_set_mode"] for r in f21_curve.rows} == {"rotating", "warm"}

    tx = part_p3["refinements"]["transaction_model"]
    recomputed_tx = infer_transaction_model(
        part_p3["raw_probe_outputs"]["p31_transactions"]["access_response_rows"],
        tx["evidence_ids"],
    )
    assert tx == recomputed_tx
    assert tx["status"] == "inferred"
    assert tx["read_sector_bytes"] in {32, 64, 128}
    assert tx["write_sector_bytes"] in {32, 64, 128}

    # Field 22: dependent_load_latency
    f22 = part_p3["core_fields"]["dependent_load_latency"]["value"]
    lat_curve = CurvePayload.from_dict(f22["curve"])
    validate_curve_payload(lat_curve)
    assert f22["unloaded_l1_8kib_ns"] < f22["unloaded_l2_2mib_ns"] < f22["unloaded_hbm_64mib_ns"]
    # Private L1 on isolated CU stays invariant under background HBM traffic, while HBM queuing rises!
    assert abs(f22["loaded_95pct_l1_8kib_ns"] - f22["unloaded_l1_8kib_ns"]) / f22["unloaded_l1_8kib_ns"] < 0.05
    assert f22["loaded_95pct_hbm_64mib_ns"] > f22["unloaded_hbm_64mib_ns"] * 1.15


def test_p33_multiscale_dispersion_and_gates_g7_g8(part_p3: Dict[str, Any]) -> None:
    """Verify Gate-0 multiscale dispersion descriptors D_b, nonmonotonic locality, and Gates G7 & G8."""
    p33_raw = part_p3["raw_probe_outputs"]["p33_memory_parallelism"]
    assert p33_raw["config"]["gemv_endpoint_timings_included"] is False
    p33_rows = p33_raw["memory_parallelism_rows"]

    for r in p33_rows:
        d128 = float(r["D_128B"])
        d2k = float(r["D_2KiB"])
        d8k = float(r["D_8KiB"])
        d64k = float(r["D_64KiB"])
        # Finer spatial bins cannot have lower inverse-Simpson dispersion than aligned coarser parent bins!
        assert d128 + 1e-6 >= d2k
        assert d2k + 1e-6 >= d8k
        assert d8k + 1e-6 >= d64k
        assert d64k >= 1.0 - 1e-9

    loc = part_p3["locality_findings"]
    assert loc["nonmonotonic_occupancy_curves_detected"] >= 1
    assert loc["max_same_binary_permutation_speedup_ratio"] > 1.20
    assert loc["max_same_binary_occupancy_reduction_speedup_ratio"] > 1.10

    # Re-evaluate Gates G7 & G8 deterministically from raw p33 rows
    recomputed = evaluate_gates_g7_g8(p33_rows)
    g7 = part_p3["gates"]["G7_memory_generalization"]
    g8 = part_p3["gates"]["G8_locality_contribution"]

    assert math.isclose(g7["median_bandwidth_ape"], recomputed["G7_memory_generalization"]["median_bandwidth_ape"], rel_tol=1e-9)
    assert math.isclose(g7["p90_bandwidth_ape"], recomputed["G7_memory_generalization"]["p90_bandwidth_ape"], rel_tol=1e-9)

    assert g7["passed"] is True
    assert g7["gemv_endpoint_timings_excluded"] is True
    assert g7["strict_unseen_wave_pitch_disjoint"] is True
    assert g7["median_bandwidth_ape"] <= 0.15
    assert g7["p90_bandwidth_ape"] <= 0.30
    assert g7["direction_pairs_gt10pct_count"] >= 5
    assert g7["direction_accuracy_gt10pct"] >= 0.75

    assert g8["passed"] is True
    assert g8["locality_median_ape"] < g8["concurrency_only_median_ape"]
    assert g8["locality_p90_ape"] < g8["concurrency_only_p90_ape"]
    assert g8["locality_mean_ape"] < g8["concurrency_only_mean_ape"]
    assert g8["locality_direction_accuracy_gt10pct"] > g8["concurrency_only_direction_accuracy_gt10pct"]


def test_p31_errata_b_exclusive_warm_write_ownership_and_zero_aliasing(part_p3: Dict[str, Any]) -> None:
    """Verify Gate-1 Finding B: all 89/89 warm-write configs have exclusive wave-slot ownership and 0 aliasing."""
    p31 = part_p3["raw_probe_outputs"]["p31_transactions"]
    corr = p31["correctness"]
    assert corr["passed"] is True
    assert corr["all_warm_writes_verified"] is True
    assert corr["warm_write_total_conditions"] == 89
    assert corr["warm_write_verified_conditions"] == 89
    assert corr["warm_write_aliasing_conflicts"] == 0
    assert corr["rotating_write_verified_conditions"] == 32
    assert corr["verified_condition_count"] >= 170

    warm_writes = [
        r
        for r in p31["access_response_rows"]
        if r["working_set_mode"] == "warm" and r["op"] == "write"
    ]
    assert len(warm_writes) == 89
    for row in warm_writes:
        assert row["exclusive_wave_slot_ownership"] is True
        active_waves = int(row["active_waves"])
        private_depth = int(row["private_ring_depth"])
        ring_waves = int(row["ring_waves"])
        wave_pitch = int(row["wave_pitch_bytes"])
        assert active_waves >= 4
        assert private_depth >= 1
        assert active_waves * private_depth == ring_waves
        assert ring_waves * wave_pitch <= 1536 * 1024


def test_p33_errata_c_blocked_cv_narrow_t128_transfer_and_cardless_profile_reconstruction(
    part_p3: Dict[str, Any],
) -> None:
    """Verify Gate-1 Finding C: 9-block cell stability, narrow T128/T256 transfer holdout, blocked LOBO CV, and cardless estimator."""
    project_root = Path(__file__).resolve().parents[1]
    legacy_v1_part_p3 = FIXTURES_ROOT / "phase1_capture" / "part_p3.json"
    assert legacy_v1_part_p3.is_file(), f"Missing legacy v1 part_p3 fixture: {legacy_v1_part_p3}"
    assert (
        hashlib.sha256(legacy_v1_part_p3.read_bytes()).hexdigest()
        == "7a702234411cf94f935e01450baa1d56249c97b9867c27b53e6e92e428a5236a"
    )

    p33_rows = part_p3["raw_probe_outputs"]["p33_memory_parallelism"]["memory_parallelism_rows"]
    by_cell = {int(r["condition_id"]): r for r in p33_rows if "condition_id" in r}
    for cid in (248, 296, 297):
        assert cid in by_cell
        assert len(by_cell[cid]["block_medians_us"]) == 9
        assert len(by_cell[cid]["T_device_samples_us"]) == 63
        assert float(by_cell[cid]["block_median_rel_iqr"]) < 0.10
    assert by_cell[248]["unstable_cell"] is False
    assert by_cell[297]["unstable_cell"] is False
    # Stabilized occupancy reversal (248 vs 296) and permutation speedup (297 vs 296)
    assert float(by_cell[248]["useful_bandwidth_gbps"]) / float(by_cell[296]["useful_bandwidth_gbps"]) > 2.0
    assert float(by_cell[297]["useful_bandwidth_gbps"]) / float(by_cell[296]["useful_bandwidth_gbps"]) > 1.65
    assert max(by_cell[248]["block_medians_us"]) < min(by_cell[296]["block_medians_us"])
    assert max(by_cell[297]["block_medians_us"]) < min(by_cell[296]["block_medians_us"])

    g7 = part_p3["gates"]["G7_memory_generalization"]
    est_meta = g7["estimator_full_metadata"]
    assert est_meta["cv_scheme"] == "leave_one_wave_pitch_block_out"
    assert est_meta["cv_group_keys"] == ["active_waves_per_cu", "row_pitch_bytes"]
    assert int(est_meta["cv_block_count"]) == 35

    narrow = g7["narrow_transfer_holdout"]
    assert narrow["present"] is True
    assert narrow["passed"] is True
    assert narrow["gemv_endpoint_timings_excluded"] is True
    assert narrow["strictly_excluded_from_training"] is True
    assert narrow["total_count"] == 180
    assert narrow["locality_median_ape"] <= 0.15
    assert narrow["locality_p90_ape"] <= 0.30
    assert narrow["direction_accuracy_gt10pct"] >= 0.75
    assert narrow["locality_p90_ape"] < narrow["concurrency_only_p90_ape"]
    assert narrow["direction_accuracy_gt10pct"] > narrow["concurrency_only_direction_accuracy_gt10pct"]
    assert narrow["t128_subset"]["count"] == 90
    assert narrow["t128_subset"]["locality_median_ape"] <= 0.15
    assert narrow["t128_subset"]["direction_accuracy_gt10pct"] >= 0.75
    assert narrow["t256_subset"]["count"] == 90
    assert narrow["t256_subset"]["locality_p90_ape"] <= 0.15

    # Cardless reconstruction strictly from c550_hw_profile_v1_1.json alone!
    arc_v1_1 = EvidenceArchive.load(project_root / "profiles" / "metax" / "c550_evidence_archive_v1_1")
    hw_v1_1 = load_hardware_profile(
        project_root / "profiles" / "metax" / "c550_hw_profile_v1_1.json",
        archive=arc_v1_1,
    )
    validate_hardware_profile(hw_v1_1, archive=arc_v1_1)
    cov = hw_v1_1.core["memory_concurrency_curve"].coverage
    for req_key in (
        "selected_bandwidth_h_conc",
        "selected_bandwidth_h_loc",
        "selected_ridge",
        "feature_version",
        "feature_normalization",
        "row_quality_flags",
        "coverage_policy",
    ):
        assert req_key in cov
    assert cov["feature_version"] == P33_FEATURE_VERSION

    hold_rows = [r for r in p33_rows if r["split"] == "holdout_synthetic"]
    narrow_rows = [r for r in p33_rows if r["split"] == "holdout_narrow_transfer"]
    hold_preds = part_p3["gates"]["p33_holdout_evaluation"]["holdout_predictions"]
    narrow_preds = part_p3["gates"]["p33_holdout_evaluation"]["narrow_transfer_predictions"]
    assert len(hold_rows) == len(hold_preds) == 108
    assert len(narrow_rows) == len(narrow_preds) == 180

    for row, expected in zip(hold_rows, hold_preds):
        pred_gbps = predict_p33_bandwidth_from_profile(hw_v1_1, row)
        assert math.isclose(
            pred_gbps,
            float(expected["predicted_locality_bandwidth_gbps"]),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    for row, expected in zip(narrow_rows, narrow_preds):
        pred_gbps = predict_p33_bandwidth_from_profile(hw_v1_1, row)
        assert math.isclose(
            pred_gbps,
            float(expected["predicted_locality_bandwidth_gbps"]),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
