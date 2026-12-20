"""Verification tests for Phase 1 Wave 2 Probes P2 & P4 (Fields 15–18, 24)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import pytest

from gpu_perf_sim.hw_probe.archive import (
    EvidenceArchiveWriter,
    ProbeRecord,
    build_hardware_profile_from_archive,
    verify_archive,
)
from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import (
    parse_xcore1000_asm_file,
)
from gpu_perf_sim.op_sim.profile import (
    CaptureEnvironment,
    CurvePayload,
    EvidenceValue,
    TargetIdentity,
    dump_hardware_profile_json,
    load_hardware_profile_json,
    validate_curve_payload,
    validate_hardware_profile,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_ROOT = PROJECT_ROOT / "validation" / "fixtures" / "phase1_v1_1"
BUILD_P2_P4_DIR = FIXTURES_ROOT / "phase1_p2_p4"
PART_P2_P4_JSON = FIXTURES_ROOT / "phase1_capture" / "part_p2_p4.json"

EXPECTED_ARITH_FAMILIES = (
    "fp32_fma",
    "fp16x2_fma",
    "bf16_fma",
    "bf16_cvt_fp32",
    "int32_add",
    "int32_mul",
    "int32_bit_unpack",
    "cvt_f16_to_f32",
    "cvt_bf16_to_f32",
    "sfu_exp2",
    "sfu_rsqrt",
    "sfu_tanh",
)

EXPECTED_NATIVE_MMA_MODES = (
    "16x16x16_f16",
    "16x16x16_bf16",
    "16x16x16_i8",
    "16x16x8_tf32",
    "16x16x4_f32",
    "16x16x4_f64",
)

EXPECTED_COISSUE_PAIRS = (
    "MMA_bf16+VFMA_fp32",
    "MMA_bf16+INT32_unpack",
    "MMA_bf16+CVT_bf16_f32",
    "VFMA_fp32+SFU_exp2",
    "MMA_bf16+SMEM_load",
)

EXPECTED_WORK_RATIOS = ("1:4", "1:2", "1:1", "2:1", "4:1")
EXPECTED_STAGING_DEPTHS = ("1", "2", "3", "4", "8")


@pytest.fixture(scope="module")
def part_payload() -> Dict[str, Any]:
    assert PART_P2_P4_JSON.is_file(), f"Missing capture artifact: {PART_P2_P4_JSON}"
    raw_text = PART_P2_P4_JSON.read_text(encoding="utf-8")
    data = json.loads(
        raw_text,
        parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(f"Non-finite JSON token: {tok}")),
    )
    assert isinstance(data, dict)
    return data


def test_part_p2_p4_metadata_gpu1_and_sentinel_drift(part_payload: Dict[str, Any]) -> None:
    assert part_payload["schema_version"] == "1.0"
    assert part_payload["part_id"] == "part_p2_p4"
    assert part_payload["owned_field_numbers"] == [15, 16, 17, 18, 24]
    assert set(part_payload["core_fields"].keys()) == {
        "instruction_latency",
        "instruction_rate",
        "matrix_modes",
        "coissue_envelope",
        "staged_transfer_modes",
    }

    gpu_exec = part_payload["gpu_execution"]
    assert gpu_exec["maca_visible_devices"] == "1"
    assert gpu_exec["physical_gpu_index"] == 1
    assert gpu_exec["runtime_device_arg"] == 0

    sentinel = part_payload["sentinel_session"]
    assert sentinel["within_drift_budget"] is True
    assert 0.0 <= float(sentinel["cross_session_max_relative_drift"]) <= 0.05
    for pkey in ("p20", "p21", "p40"):
        ps = sentinel[pkey]
        assert ps["within_drift_budget"] is True
        assert 0.0 <= float(ps["max_relative_drift"]) <= 0.05
        assert ps["start"]["numerical_valid"] is True
        assert ps["end"]["numerical_valid"] is True


def test_p20_arithmetic_latencies_rates_asm_and_correctness(part_payload: Dict[str, Any]) -> None:
    asm_path = BUILD_P2_P4_DIR / "p20_arithmetic.s"
    assert asm_path.is_file(), f"Missing assembly file: {asm_path}"
    parsed_asm = parse_xcore1000_asm_file(asm_path, kernels_only=True)
    assert len(parsed_asm) >= 26
    for sym, meta in parsed_asm.items():
        assert meta["spills"]["has_spill"] is False, f"Unexpected spill in {sym}: {meta['spills']}"
        assert meta["spills"]["spill_op_count"] == 0

    ev_lat = EvidenceValue.from_dict(part_payload["core_fields"]["instruction_latency"])
    ev_rate = EvidenceValue.from_dict(part_payload["core_fields"]["instruction_rate"])
    assert ev_lat.status == "measured" and ev_lat.support == "supported" and ev_lat.unit == "cycles"
    assert ev_rate.status == "measured" and ev_rate.support == "supported" and ev_rate.unit == "ops_per_cycle_per_cu"

    for fam in EXPECTED_ARITH_FAMILIES:
        assert fam in ev_lat.value, f"Missing {fam} in instruction_latency"
        assert fam in ev_rate.value, f"Missing {fam} in instruction_rate"

        lf = ev_lat.value[fam]
        rf = ev_rate.value[fam]
        assert lf["latency_cycles"] > 0.5
        assert lf["latency_ns"] > 0.2
        assert lf["latency_ns_event_crosscheck"] > 0.2
        assert lf["clock64_vs_event_rel_diff"] < 0.05
        assert lf["spill_op_count"] == 0

        assert rf["ops_per_cycle_per_cu"] > 0.5
        assert rf["math_ops_per_cycle_per_cu"] >= rf["ops_per_cycle_per_cu"]
        assert rf["sustained_tflops_or_tops"] > 0.1
        assert rf["spill_op_count"] == 0
        assert rf["max_warps_per_peu"] == 8

    for raw_fam in part_payload["raw_probes"]["p20_arithmetic"]["families"]:
        assert raw_fam["latency"]["correctness"]["passed"] is True
        assert raw_fam["throughput"]["correctness"]["passed"] is True


def test_p21_matrix_modes_and_fp8_unsupported_contract(part_payload: Dict[str, Any]) -> None:
    asm_path = BUILD_P2_P4_DIR / "p21_matrix_mix.s"
    assert asm_path.is_file(), f"Missing assembly file: {asm_path}"
    parsed_asm = parse_xcore1000_asm_file(asm_path, kernels_only=True)
    total_mma_insts = sum(m["instruction_counts"]["mma"] for m in parsed_asm.values())
    assert total_mma_insts > 100
    for sym, meta in parsed_asm.items():
        assert meta["spills"]["has_spill"] is False, f"Unexpected spill in {sym}: {meta['spills']}"

    ev_mma = EvidenceValue.from_dict(part_payload["core_fields"]["matrix_modes"])
    assert ev_mma.status == "measured" and ev_mma.support == "supported"

    for mkey in EXPECTED_NATIVE_MMA_MODES:
        assert mkey in ev_mma.value, f"Missing native MMA mode {mkey}"
        m = ev_mma.value[mkey]
        assert m["status"] == "measured"
        assert m["support"] == "supported"
        assert m["dependent_latency_cycles"] > 4.0
        assert m["dependent_latency_ns"] > 2.0
        assert m["wave_insts_per_cycle_per_cu"] > 0.0
        assert m["ops_per_cycle_per_cu"] > 10.0
        assert m["sustained_tflops_or_tops"] > 1.0
        assert m["spill_op_count"] == 0

    # Strict unsupported FP8 contract: status="measured", support="unsupported", value=None, NEVER 0!
    assert "fp8_mma" in ev_mma.value
    fp8 = ev_mma.value["fp8_mma"]
    assert fp8["status"] == "measured"
    assert fp8["support"] == "unsupported"
    assert fp8["value"] is None
    assert fp8["ops_per_cycle_per_cu"] is None
    assert fp8["wave_insts_per_cycle_per_cu"] is None
    assert fp8["sustained_tflops_or_tops"] is None
    assert fp8["dependent_latency_cycles"] is None
    assert isinstance(fp8["reason"], str) and "xcore1000" in fp8["reason"]
    for k, v in fp8.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            assert v != 0, f"fp8_mma field {k!r} must never be serialized as numeric zero"

    fp8_cap = part_payload["compiler_introspection"]["p21_matrix_mix"]["fp8_mma_capability_check"]
    assert fp8_cap["no_native_xcore1000_fp8_mma_verified"] is True
    assert fp8_cap["emitted_native_fp8_mma_count"] == 0

    for raw_m in part_payload["raw_probes"]["p21_matrix_mix"]["matrix_modes"]:
        if raw_m["support"] == "supported":
            assert raw_m["latency_correctness"]["passed"] is True
            assert raw_m["throughput_correctness"]["passed"] is True


def test_p21_coissue_envelope_chi_ab_and_matched_residency(part_payload: Dict[str, Any]) -> None:
    ev_co = EvidenceValue.from_dict(part_payload["core_fields"]["coissue_envelope"])
    assert ev_co.status == "measured" and ev_co.support == "supported" and ev_co.unit == "ratio"

    pairs = ev_co.value["pairs"]
    curve = CurvePayload.from_dict(ev_co.value["response_curve"])
    validate_curve_payload(curve)
    assert len(curve.rows) == 25

    for pname in EXPECTED_COISSUE_PAIRS:
        assert pname in pairs, f"Missing priority co-issue pair {pname}"
        pentry = pairs[pname]
        ratios = pentry["ratios"]
        for r in EXPECTED_WORK_RATIOS:
            assert r in ratios, f"Missing ratio {r} on {pname}"
            rv = ratios[r]
            ta, tb, tab = float(rv["T_A_us"]), float(rv["T_B_us"]), float(rv["T_AB_us"])
            chi = float(rv["chi_AB"])
            assert ta > 0.0 and tb > 0.0 and tab > 0.0
            expected_chi = (tab - max(ta, tb)) / min(ta, tb)
            assert math.isclose(chi, expected_chi, rel_tol=1e-6, abs_tol=1e-6)
            assert -0.15 <= chi <= 2.0, f"Unphysical chi_AB={chi} on {pname} ({r})"
            assert rv["residency_matched"] is True
            assert rv["max_warps_per_peu"] == 8
            assert rv["occupancy_max_blocks_per_cu"] == 8
            assert rv["spill_op_count"] == 0


def test_p40_staging_modes_bsm_isa_and_fp64_tile_correctness(part_payload: Dict[str, Any]) -> None:
    asm_path = BUILD_P2_P4_DIR / "p40_staging.s"
    assert asm_path.is_file(), f"Missing assembly file: {asm_path}"
    parsed_asm = parse_xcore1000_asm_file(asm_path, kernels_only=True)
    total_ldg_bsm = sum(m["instruction_counts"]["ldg_bsm"] for m in parsed_asm.values())
    total_mma = sum(m["instruction_counts"]["mma"] for m in parsed_asm.values())
    assert total_ldg_bsm >= 50
    assert total_mma >= 150
    for sym, meta in parsed_asm.items():
        assert meta["spills"]["has_spill"] is False, f"Unexpected spill in {sym}: {meta['spills']}"

    ev_st = EvidenceValue.from_dict(part_payload["core_fields"]["staged_transfer_modes"])
    assert ev_st.status == "measured" and ev_st.support == "supported" and ev_st.unit == "GB/s"

    modes = ev_st.value["modes"]
    assert set(modes.keys()) == {"sync_reg_shared", "async_bsm_128b"}
    curve = CurvePayload.from_dict(ev_st.value["pipeline_curve"])
    validate_curve_payload(curve)
    assert len(curve.rows) == 10

    sync_depths = modes["sync_reg_shared"]["depths"]
    async_depths = modes["async_bsm_128b"]["depths"]
    for d in EXPECTED_STAGING_DEPTHS:
        assert d in sync_depths and d in async_depths
        sd = sync_depths[d]
        ad = async_depths[d]

        assert sd["emitted_ldg_bsm_count"] == 0
        assert sd["emitted_sts_count"] > 0
        assert sd["emitted_mma_count"] > 0
        assert sd["spill_op_count"] == 0
        assert sd["tile_max_rel_err"] < 1e-4

        assert ad["emitted_ldg_bsm_count"] > 0
        assert ad["emitted_sts_count"] == 0
        assert ad["emitted_mma_count"] > 0
        assert ad["spill_op_count"] == 0
        assert ad["tile_max_rel_err"] < 1e-4

        for entry in (sd, ad):
            assert entry["copy_only_bw_gbps_per_cu"] > 0.1
            assert entry["combined_effective_bw_gbps_per_cu"] > 0.1
            assert entry["combined_tflops"] > 1.0
            assert entry["steady_ii_combined_us"] > 0.0
            assert entry["fill_drain_overhead_us"] >= 0.0
            assert math.isfinite(entry["chi_stage"])
            assert math.isfinite(entry["overlap_efficiency"])

    # Direct async global->BSM bypasses vector payload registers, saving MT regs at deep staging (D=8)
    assert async_depths["8"]["combined_num_mt_regs"] < sync_depths["8"]["combined_num_mt_regs"]

    for raw_sc in part_payload["raw_probes"]["p40_staging"]["staging_cases"]:
        assert raw_sc["combined_tile_correctness"]["passed"] is True
        assert raw_sc["combined_tile_correctness"]["max_rel_err"] < 1e-4


def test_part_p2_p4_archive_and_hardware_profile_v1_round_trip(
    part_payload: Dict[str, Any],
    tmp_path: Path,
) -> None:
    archive_dir = tmp_path / "p2_p4_archive"
    writer = EvidenceArchiveWriter(
        archive_dir,
        archive_id="test-part-p2-p4-archive",
        target=TargetIdentity.from_dict(part_payload["target"]),
        environment=CaptureEnvironment.from_dict(part_payload["environment"]),
        host_metadata={"gpu": 1},
    )
    records = [ProbeRecord.from_dict(r) for r in part_payload["probe_records"]]
    assert len(records) >= 40
    writer.append_records(records)

    rep = verify_archive(archive_dir)
    assert rep.valid is True
    assert rep.total_records == len(records)

    reader = writer.open_reader()
    profile = build_hardware_profile_from_archive(archive_dir, fill_missing_unknown=True)
    validate_hardware_profile(profile, archive=reader)

    for key in (
        "instruction_latency",
        "instruction_rate",
        "matrix_modes",
        "coissue_envelope",
        "staged_transfer_modes",
    ):
        assert profile.core[key].status == "measured"
        assert profile.core[key].support == "supported"

    encoded = dump_hardware_profile_json(profile)
    reloaded = load_hardware_profile_json(encoded, archive=reader)
    assert reloaded == profile
