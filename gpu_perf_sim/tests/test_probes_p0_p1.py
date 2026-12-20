"""Verification tests for Phase 1 Wave 2 Probes P0 & P1 (Fields 01-14 + residency_topology, Gates G1-G6)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from gpu_perf_sim.hw_probe.archive import (
    DeterministicProfileBuilder,
    EvidenceArchiveWriter,
    ProbeRecord,
    verify_archive,
)
from gpu_perf_sim.hw_probe.capture import (
    _extract_part_components,
    generate_commissioning_audit_report,
)
from gpu_perf_sim.hw_probe.probes.run_p0_p1 import (
    predict_blocks_from_residency_topology,
)
from gpu_perf_sim.op_sim.profile import (
    CurvePayload,
    MANDATORY_CORE_KEYS,
    ResidencyTopology,
    dump_hardware_profile_json,
    validate_hardware_profile,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_ROOT = PROJECT_ROOT / "validation" / "fixtures" / "phase1_v1_1"
PART_P0_P1_JSON = FIXTURES_ROOT / "phase1_capture" / "part_p0_p1.json"
BUILD_P0_P1_DIR = FIXTURES_ROOT / "phase1_p0_p1"
EXPECTED_P0_P1_KEYS = MANDATORY_CORE_KEYS[:14]


@pytest.fixture(scope="module")
def part_data() -> Dict[str, Any]:
    assert PART_P0_P1_JSON.is_file(), f"Missing P0/P1 capture output: {PART_P0_P1_JSON}"
    return json.loads(PART_P0_P1_JSON.read_text(encoding="utf-8"))


def test_part_p0_p1_schema_archive_and_capture_gates(part_data: Dict[str, Any], tmp_path: Path) -> None:
    assert part_data["schema_version"] == "1.0"
    assert part_data["part_id"] == "part_p0_p1"
    assert tuple(part_data["core_fields"].keys()) == EXPECTED_P0_P1_KEYS

    tgt, env, records, sentinel_reports, _ = _extract_part_components(PART_P0_P1_JSON, part_data)
    assert tgt is not None
    assert env is not None
    assert len(records) == 13
    assert len(sentinel_reports) == 1

    archive_dir = tmp_path / "p0_p1_archive"
    writer = EvidenceArchiveWriter(
        archive_dir,
        archive_id="test-p0-p1-archive",
        target=tgt,
        environment=env,
    )
    writer.append_records(records)
    rep = verify_archive(archive_dir)
    assert rep.valid is True
    assert rep.total_records == 13

    reader = writer.open_reader()
    prof_a = DeterministicProfileBuilder(reader).build_hardware_profile(
        profile_id="test-p0-p1-hw",
        fill_missing_unknown=True,
    )
    prof_b = DeterministicProfileBuilder(reader).build_hardware_profile(
        profile_id="test-p0-p1-hw",
        fill_missing_unknown=True,
    )
    validate_hardware_profile(prof_a, archive=reader)
    assert dump_hardware_profile_json(prof_a) == dump_hardware_profile_json(prof_b)

    for key in EXPECTED_P0_P1_KEYS:
        ev = prof_a.core[key]
        assert ev.status in {"measured", "documented", "inferred"}, f"Field {key} not populated: {ev}"
        assert ev.support == "supported"

    assert prof_a.refinements.residency_topology is not None

    audit = generate_commissioning_audit_report(
        archive=reader,
        archive_report=rep,
        hw_profile=prof_a,
        fabric_profile=None,
        hw_deterministic_match=True,
        fabric_deterministic_match=True,
        sentinel_reports=sentinel_reports,
        ingested_parts=[{"part_file": "part_p0_p1.json"}],
    )
    gates_by_id = {g["gate_id"]: g for g in audit["gates"]}
    for gid in ("G1", "G2", "G3", "G4", "G10"):
        assert gates_by_id[gid]["status"] == "passed", f"Gate {gid} failed: {gates_by_id[gid]}"
    assert gates_by_id["G3"]["extra_checks"]["has_residency_topology_refinement"] is True
    assert gates_by_id["G3"]["extra_checks"]["unaccounted_spills_in_gate_records"] == []


def test_compiler_metadata_spills_and_sentinel_drift(part_data: Dict[str, Any]) -> None:
    probes_meta = part_data["compiler_metadata"]["probes"]
    assert set(probes_meta.keys()) == {
        "p00_inventory",
        "p01_dispatch",
        "p10_residency",
        "p11_sync_shared",
    }
    for stem, pmeta in probes_meta.items():
        asm_fixture = BUILD_P0_P1_DIR / Path(pmeta["asm_path"]).name
        bin_fixture = BUILD_P0_P1_DIR / Path(pmeta["binary_path"]).name
        assert asm_fixture.is_file(), f"Missing .s for {stem}: {asm_fixture}"
        assert bin_fixture.is_file(), f"Missing binary for {stem}: {bin_fixture}"
        assert pmeta["kernel_count"] >= 4
        for sym, kmeta in pmeta["asm_kernels"].items():
            if "p10_spill_witness_kernel" not in sym:
                assert kmeta["has_spill"] is False, f"Unintended spill in {stem}::{sym}"
                assert kmeta["spill_op_count"] == 0
                assert kmeta["private_size"] == 0

    # Verify intentional ceiling-spill witness (N=264 > 256 architectural MT ceiling) was detected & verified
    spill_witnesses = part_data["p10_spill_witnesses"]
    assert len(spill_witnesses) >= 3
    n264 = [w for w in spill_witnesses if w["n_mt_chains"] == 264]
    assert len(n264) == 1
    assert n264[0]["verified"] is True
    assert n264[0]["max_rel_err"] <= 1e-5
    assert n264[0]["compiler_metadata"]["spills"]["has_spill"] is True

    # Verify SentinelSessionMonitor <= 5% drift across all 4 probes
    sd = part_data["sentinel_drift"]
    assert sd["within_drift_budget"] is True
    assert sd["numerical_valid"] is True
    assert sd["cross_session_max_relative_drift"] <= 0.05
    for stem, s_pair in sd["per_probe"].items():
        for phase in ("pre", "post"):
            rep = s_pair[phase]
            assert rep["within_drift_budget"] is True, f"{stem} {phase} sentinel failed"
            assert rep["numerical_valid"] is True
            assert rep["relative_drift"] <= 0.05


def test_p00_inventory_subgroup_and_timebase(part_data: Dict[str, Any]) -> None:
    cf = part_data["core_fields"]
    assert cf["compute_unit_count"]["value"] == 104
    assert cf["wave_width"]["value"] == 64
    assert cf["max_threads_per_block"]["value"] == 1024
    assert cf["device_memory_bytes"]["value"] > 60 * (1024**3)

    sg = cf["subgroup_contract"]["value"]
    assert sg["wave_width"] == 64
    assert sg["lockstep_wave"] is True
    assert sg["ballot_bits"] == 64
    assert sg["supported_shuffle_widths"] == [2, 4, 8, 16, 32, 64]
    assert sg["partial_active_mask_supported"] is True
    assert sg["tail_partial_wave_supported"] is True
    assert sg["cross_wave_isolation_verified"] is True

    tb = cf["timebase"]["value"]
    assert tb["reported_shader_clock_khz"] == 1600000
    assert 1_000_000.0 <= tb["measured_clock64_event_khz"] <= 1_700_000.0
    assert 0.95 <= tb["event_vs_wall_slope"] <= 1.05
    assert 0.0 < tb["event_resolution_quantum_us"] < 1.0
    assert tb["sentinel_reference_bandwidth_gbps"] > 500.0


def test_p01_launch_floor_and_grid_dispatch_curve(part_data: Dict[str, Any]) -> None:
    cf = part_data["core_fields"]
    lf = cf["launch_floor"]["value"]
    assert 0.5 <= lf["empty_batched64_device_us"] <= 15.0
    assert 0.5 <= lf["empty_batched64_enqueue_us"] <= 15.0
    assert lf["empty_batched64_wall_us"] < lf["empty_isolated_wall_us"]
    assert lf["minimal_batched64_wall_us"] < lf["minimal_isolated_wall_us"]

    curve = CurvePayload.from_dict(cf["grid_dispatch_curve"]["value"])
    assert len(curve.rows) == 32
    coords = {(r["grid_ctas"], r["block_threads"]) for r in curve.rows}
    expected_coords = {
        (g, b)
        for g in (1, 16, 104, 208, 512, 1024, 4096, 16384)
        for b in (64, 128, 256, 512)
    }
    assert coords == expected_coords
    by_coord = {(r["grid_ctas"], r["block_threads"]): r for r in curve.rows}
    assert by_coord[(16384, 512)]["batched64_device_us"] > by_coord[(1, 64)]["batched64_device_us"] * 5.0


def test_gate_g6_mixed_static_dynamic_smem_discriminator(part_data: Dict[str, Any]) -> None:
    g6 = part_data["gate_g6_mixed_smem"]
    assert g6["completed"] is True
    assert g6["confirmed_combine_rule"] == "sum_then_round"
    assert g6["allocation_quantum_bytes"] == 512

    # Control A: 0B static + 2048B dynamic -> 32 CTAs/CU
    assert g6["control_0b_plus_2048b"]["B_observed_peak_per_cu"] == 32
    assert g6["control_0b_plus_2048b"]["B_observed_peak_device"] > 31 * 104

    # Discriminator: 8B static + 2040B dynamic -> 32 CTAs/CU (falsifies round_separately = 25 CTAs/CU)
    disc = g6["discriminator_8b_plus_2040b"]
    assert disc["B_observed_peak_per_cu"] == 32
    assert disc["B_observed_peak_device"] > 25 * 104
    assert disc["B_model_capacity"] == 32

    # Secondary check at MT=62: 8B static + 2040B dynamic -> 32 CTAs/CU
    assert g6["secondary_mt62_8b_plus_2040b"]["B_observed_peak_per_cu"] == 32

    # Control B: 8B static + 2048B dynamic (2056B -> 2560B) -> 25 CTAs/CU
    assert g6["control_8b_plus_2048b"]["B_observed_peak_per_cu"] == 25
    assert g6["control_8b_plus_2048b"]["B_observed_peak_device"] <= 25 * 104

    topo = ResidencyTopology.from_dict(part_data["refinements"]["residency_topology"])
    assert topo.shared_memory_pools[0].combine_rule == "sum_then_round"
    assert topo.shared_memory_pools[0].allocation_quantum_bytes == 512


def test_gate_g5_residency_model_four_quantities_and_undersaturated_cases(part_data: Dict[str, Any]) -> None:
    topo = ResidencyTopology.from_dict(part_data["refinements"]["residency_topology"])
    wave_width = int(part_data["core_fields"]["wave_width"]["value"])

    # 1. All ladder points have exact 4 residency quantities and 0 .csdata mismatches
    ladders = part_data["p10_enriched_ladders"]
    assert len(ladders) >= 320
    for pt in ladders:
        assert pt["verified"] is True
        rq = pt["residency_quantities"]
        assert {"B_api_max", "B_metadata", "B_observed_peak", "B_model_capacity"}.issubset(rq.keys())
        assert rq["B_metadata"] == rq["B_model_capacity"]

    # 2. Verify ST capacity equivalence range (672..752 -> 42..47 chunks of 16)
    scalar_pool = next(rp for rp in topo.register_pools if rp.pool_id == "scalar_0")
    assert tuple(scalar_pool.capacity_candidates) == (672, 688, 704, 720, 736, 752)
    st_pts = [pt for pt in ladders if pt["suite"].startswith("st_ladder")]
    assert len(st_pts) >= 25
    for cand_cap in scalar_pool.capacity_candidates:
        alt_pools = tuple(
            replace(rp, capacity_per_partition=cand_cap) if rp.pool_id == "scalar_0" else rp
            for rp in topo.register_pools
        )
        alt_topo = replace(topo, register_pools=alt_pools)
        for pt in st_pts:
            cm = pt["compiler_metadata"]
            pred = predict_blocks_from_residency_topology(
                alt_topo,
                wave_width=wave_width,
                threads_per_cta=pt["threads"],
                register_demands={"vector_0": cm["num_mt_regs"], "scalar_0": cm["num_st_regs"]},
                static_smem_bytes=pt["runtime_shared_bytes"],
                dynamic_smem_bytes=pt["dynamic_smem_bytes"],
            )
            assert pred["B_model_capacity"] == pt["residency_quantities"]["B_model_capacity"]

    # 3. Verify all 21 cliff saturation configs ran 2x/4x * 2 holds * 3 reps = 12 trials with 0 contradictions
    cliffs = part_data["p10_enriched_cliffs"]
    assert len(cliffs) == 21
    cliffs_by_id = {c["cliff_id"]: c for c in cliffs}
    for c in cliffs:
        assert c["verified"] is True
        assert len(c["trials"]) == 12
        assert {t["oversub_factor"] for t in c["trials"]} == {2, 4}
        assert {t["hold_level"] for t in c["trials"]} == {"short", "long"}
        rq = c["residency_quantities"]
        assert rq["B_observed_peak"] <= rq["B_model_capacity"], f"Capacity contradiction on {c['cliff_id']}"
        assert rq["B_metadata"] == rq["B_model_capacity"]

    # Verify live-silicon ST cliffs beat SDK occupancy API assumption (800 vs 704 ST pool)
    assert cliffs_by_id["g5_t64_st88_cliff"]["residency_quantities"]["B_api_max"] == 32
    assert cliffs_by_id["g5_t64_st88_cliff"]["residency_quantities"]["B_observed_peak"] == 28
    assert cliffs_by_id["g5_t64_st88_cliff"]["residency_quantities"]["B_model_capacity"] == 28

    assert cliffs_by_id["g5_t64_st108_cliff"]["residency_quantities"]["B_api_max"] == 28
    assert cliffs_by_id["g5_t64_st108_cliff"]["residency_quantities"]["B_observed_peak"] == 24
    assert cliffs_by_id["g5_t64_st108_cliff"]["residency_quantities"]["B_model_capacity"] == 24

    # 4. Verify resolution/censoring of both historical undersaturated cases (T=128 MT=59 and T=256 MT=59)
    g5 = part_data["gate_g5_residency"]
    assert g5["observed_capacity_contradictions"] == 0
    hist = g5["historical_undersaturated_resolution"]

    assert hist["t128_mt59"]["same_t128_lowmt_witnessed_per_cu"] == 16
    assert hist["t128_mt59"]["same_mt_chunk8_t512_witnessed_warps_per_cu"] == 32
    assert hist["t128_mt59"]["phase1_max_peak_device"] > 14 * 104  # Strictly exceeds MT=67 cliff (14 CTAs/CU)
    assert hist["t128_mt59"]["phase1_witnessed_per_cu"] <= hist["t128_mt59"]["B_model_capacity"]
    assert hist["t128_mt59"]["resolution"] in {"saturated_exact_match", "scheduler_undersaturated_censored"}

    assert hist["t256_mt59"]["same_t256_lowmt_witnessed_per_cu"] == 8
    assert hist["t256_mt59"]["same_mt_chunk8_t512_witnessed_warps_per_cu"] == 32
    assert hist["t256_mt59"]["phase1_witnessed_per_cu"] <= hist["t256_mt59"]["B_model_capacity"]
    assert hist["t256_mt59"]["resolution"] in {"saturated_exact_match", "scheduler_undersaturated_censored"}


def test_p11_barrier_shuffle_and_shared_access_profile(part_data: Dict[str, Any]) -> None:
    cf = part_data["core_fields"]

    # Field 12: barrier_cost across W in {1, 2, 4, 8, 16} x {balanced, skewed}
    bar_curve = CurvePayload.from_dict(cf["barrier_cost"]["value"])
    assert len(bar_curve.rows) == 10
    bar_by_key = {(r["participating_waves"], r["arrival_mode"]): r for r in bar_curve.rows}
    for w in (1, 2, 4, 8, 16):
        for mode in ("balanced", "skewed"):
            assert (w, mode) in bar_by_key
            assert bar_by_key[(w, mode)]["net_barrier_clock64_cycles"] > 2.0
            assert bar_by_key[(w, mode)]["net_barrier_ns"] > 1.0
    assert (
        bar_by_key[(16, "balanced")]["net_barrier_clock64_cycles"]
        > bar_by_key[(1, "balanced")]["net_barrier_clock64_cycles"]
    )

    # Field 13: shuffle_cost across widths {2, 4, 8, 16, 32, 64}
    shfl_curve = CurvePayload.from_dict(cf["shuffle_cost"]["value"])
    assert [r["subgroup_width"] for r in shfl_curve.rows] == [2, 4, 8, 16, 32, 64]
    for r in shfl_curve.rows:
        assert 20.0 <= r["dependent_latency_clock64_cycles"] <= 120.0
        assert r["single_wave_cycles_per_shuffle"] < r["dependent_latency_clock64_cycles"]
        assert r["cu_shuffles_per_cycle_clock64"] > 0.05

    # Field 14: shared_access_profile (pointer chase + streaming BW + bank-stride {1,2,4,8,16,32,64})
    sap = cf["shared_access_profile"]["value"]
    assert 20.0 <= sap["pointer_chase_latency_clock64_cycles"] <= 150.0
    assert sap["streaming_lds_b32_bytes_per_cycle_per_cu"] > 40.0
    assert sap["streaming_lds_b128_bytes_per_cycle_per_cu"] > sap["streaming_lds_b32_bytes_per_cycle_per_cu"]
    assert 100.0 <= sap["streaming_lds_b128_bytes_per_cycle_per_cu"] <= 132.0

    bs_curve = CurvePayload.from_dict(sap["bank_stride_curve"])
    assert [r["stride_words_4b"] for r in bs_curve.rows] == [1, 2, 4, 8, 16, 32, 64]
    bs_by_s = {r["stride_words_4b"]: r for r in bs_curve.rows}
    assert bs_by_s[32]["conflict_slowdown_vs_stride1"] > 10.0
    assert bs_by_s[64]["conflict_slowdown_vs_stride1"] > 10.0
