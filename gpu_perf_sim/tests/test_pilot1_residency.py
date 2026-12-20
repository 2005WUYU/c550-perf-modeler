"""Unit and forensic verification tests for Pilot 1 residency identification results."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PILOT1_RESULTS = PROJECT_ROOT / "validation" / "pilots" / "pilot1_residency_results.json"


@pytest.fixture(scope="module")
def pilot1_data() -> dict:
    assert PILOT1_RESULTS.is_file(), f"Missing Pilot 1 results JSON: {PILOT1_RESULTS}"
    return json.loads(PILOT1_RESULTS.read_text(encoding="utf-8"))


def test_pilot1_all_kernels_numerically_verified_and_zero_spills(pilot1_data: dict) -> None:
    points = pilot1_data["points"]
    assert len(points) >= 350
    for pt in points:
        assert pt["verified"] is True, f"Unverified kernel point: {pt['template_tag']}"
        assert pt["max_rel_err"] <= 1e-5
        assert pt["runtime_local_bytes"] == 0
        assert pt["asm"]["has_spill"] is False
        assert pt["asm"]["private_size"] == 0
        assert pt["asm"]["spill_op_count"] == 0


def test_pilot1_required_sweeps_present(pilot1_data: dict) -> None:
    points = pilot1_data["points"]
    mt_t_values = {pt["threads"] for pt in points if pt["suite"] == "mt_ladder"}
    assert mt_t_values == {64, 128, 192, 256, 512}

    t64_mts = sorted({pt["asm"]["num_mt_regs"] for pt in points if pt["suite"] == "mt_ladder" and pt["threads"] == 64})
    # Verify dense 1-reg boundary coverage across 40..96 (especially 56..72 and 76..90) plus 100..128
    for target_mt in (56, 59, 61, 62, 63, 64, 65, 67, 72, 73, 77, 80, 81, 85, 88, 89, 96, 97, 104, 105, 128, 129):
        assert target_mt in t64_mts, f"Expected realized MT={target_mt} in T=64 ladder, got {t64_mts}"

    dyn_smem_0b = {
        pt["dynamic_smem_bytes"]
        for pt in points
        if pt["suite"] == "smem_dyn_on_static0b"
    }
    for req_b in (0, 8, 64, 512, 1024, 4096):
        assert req_b in dyn_smem_0b

    conc_pts = [pt for pt in points if pt["suite"] == "concurrent_cta"]
    assert len(conc_pts) >= 20
    # Verify live silicon hardware ST and BSM findings
    by_key = {
        (pt["template_tag"], pt["dynamic_smem_bytes"]): pt
        for pt in conc_pts
    }
    assert by_key[("T64_N56_S4_SF0_H1", 2048)]["b_observed_pigeonhole_per_cu"] == 32
    assert by_key[("T64_N56_S4_SF0_H1", 2056)]["b_observed_pigeonhole_per_cu"] == 25
    assert by_key[("T64_N56_S22_SF0_H1", 0)]["b_observed_pigeonhole_per_cu"] == 28
    assert by_key[("T64_N56_S32_SF0_H1", 0)]["b_observed_pigeonhole_per_cu"] == 24


def test_pilot1_exact_residency_law_zero_mismatches(pilot1_data: dict) -> None:
    fit = pilot1_data["identified_residency_law"]["model_fit_verification"]
    assert fit["best_bsm_model"]["mismatch_count"] == 0, (
        f"Expected 0 model mismatches, got: {fit['best_bsm_model']}"
    )
    for pt in pilot1_data["points"]:
        assert pt["model_api"]["predicted_blocks_per_cu"] == pt["b_api_max"]


def test_w4_forensic_integrity_and_62_mt_reg_explanation(pilot1_data: dict) -> None:
    integrity = pilot1_data["w4_forensic_integrity"]
    assert integrity["files_checked"] == 9
    assert integrity["pre_equals_post_sha256"] is True
    assert integrity["all_match_v3_frozen_manifest"] is True

    sixty_two_kernels = []
    for cand in pilot1_data["w4_forensic_candidates"]:
        for k in cand["kernels"]:
            assert k["model_api"]["predicted_blocks_per_cu"] == k["max_blocks_per_cu"]
            if k["block_threads"] == 64 and k["num_mt_regs"] == 62:
                sixty_two_kernels.append((cand["cand_id"], k))

    assert len(sixty_two_kernels) == 4
    for cand_id, k in sixty_two_kernels:
        assert k["num_st_regs"] == 102, f"{cand_id} expected 102 ST regs, got {k['num_st_regs']}"
        assert k["streg_size_units"] == 7
        assert k["max_blocks_per_cu"] == 28
        assert k["csdata_max_warps_per_peu"] == 6
        assert k["has_spill"] is False
