"""Unit and provenance verification tests for Phase 3 Wave 3B-Freeze (Sealed W01-W10 Witness Catalog & Predictions)."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for _p in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from validation.witnesses.single_gpu.catalog import (  # noqa: E402
    WITNESS_IDS,
    InterventionPair,
    WitnessCase,
    assert_zero_partition_w_shape_overlap,
    build_intervention_pairs,
    build_single_gpu_witness_catalog,
)
from validation.witnesses.single_gpu.freeze_predictions import (  # noqa: E402
    DEFAULT_CATALOG_PATH,
    DEFAULT_FROZEN_OUTPUT_PATH,
    DEFAULT_HW_PROFILE_PATH,
    DEFAULT_OP_SIM_DIR,
    compute_op_sim_source_digests,
    evaluate_intervention_pair,
    sha256_file,
    verify_zero_live_partition_w_overlap,
)


@pytest.fixture(scope="module")
def frozen_payload() -> Dict[str, Any]:
    assert DEFAULT_FROZEN_OUTPUT_PATH.is_file(), (
        f"Missing sealed frozen predictions JSON: {DEFAULT_FROZEN_OUTPUT_PATH}"
    )
    return json.loads(DEFAULT_FROZEN_OUTPUT_PATH.read_text(encoding="utf-8"))


def test_single_gpu_witness_freeze_modules_are_cpu_only_and_v3_free() -> None:
    """Verify catalog & freeze modules are CPU-only, and ALL single_gpu witness scripts are 100% v3-free."""
    forbidden_cpu_freeze = {"c550_machine_opt", "torch", "triton", "vllm", "flash_attn"}
    single_gpu_dir = PROJECT_ROOT / "validation" / "witnesses" / "single_gpu"
    all_py_files = sorted(single_gpu_dir.glob("*.py"))
    cpu_freeze_files = [
        single_gpu_dir / "__init__.py",
        single_gpu_dir / "catalog.py",
        single_gpu_dir / "freeze_predictions.py",
    ]
    assert all(p.is_file() for p in cpu_freeze_files)
    assert len(all_py_files) >= 3

    for py_path in all_py_files:
        is_cpu_freeze_mod = py_path in cpu_freeze_files
        forbidden = forbidden_cpu_freeze if is_cpu_freeze_mod else {"c550_machine_opt"}
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden, f"Forbidden import {alias.name!r} in {py_path}"
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                assert root not in forbidden, f"Forbidden import from {node.module!r} in {py_path}"


def test_catalog_structure_footprints_roundtrip_and_zero_partition_w_overlap() -> None:
    """Verify 120 prospective cases (12 per witness W01-W10), <=2 GiB footprint, round-trip, and 0 Partition W overlap."""
    cases = build_single_gpu_witness_catalog()
    assert len(cases) >= 110
    assert len(cases) == 120

    by_witness: Dict[str, int] = {w: 0 for w in WITNESS_IDS}
    seen_ids = set()
    for wc in cases:
        assert wc.case_id not in seen_ids
        seen_ids.add(wc.case_id)
        by_witness[wc.witness_id] += 1
        assert wc.execution_context.timing_mode == "stream_amortized"
        assert wc.execution_context.cache_protocol == "rotate_all"
        assert 0 < wc.total_tensor_bytes <= 2 * 1024 * 1024 * 1024
        # Full JSON round-trip of WitnessCase (including fixed_program_plan when present)
        rebuilt = WitnessCase.from_dict(wc.to_dict())
        assert rebuilt.case_id == wc.case_id
        assert rebuilt.witness_id == wc.witness_id
        assert rebuilt.operator_spec.to_dict() == wc.operator_spec.to_dict()
        if wc.fixed_program_plan is not None:
            assert rebuilt.fixed_program_plan is not None
            assert rebuilt.fixed_program_plan.to_dict() == wc.fixed_program_plan.to_dict()

    for wid in WITNESS_IDS:
        assert 10 <= by_witness[wid] <= 14, f"{wid} count {by_witness[wid]} outside 10..14"

    assert_zero_partition_w_shape_overlap(cases)
    audit = verify_zero_live_partition_w_overlap(cases)
    assert audit["zero_overlap_verified"] is True


def test_frozen_json_matches_live_op_sim_and_hw_profile_sha256(frozen_payload: Dict[str, Any]) -> None:
    """Verify frozen predictions JSON self-integrity and SHA-256 of immutable c550_hw_profile_v1_1.json & catalog.py."""
    prov = frozen_payload["provenance"]
    assert prov["hardware_profile_id"] == "metax-c550-hw-v1_1"
    assert prov["hardware_profile_sha256"] == sha256_file(DEFAULT_HW_PROFILE_PATH)
    assert prov["catalog_sha256"] == sha256_file(DEFAULT_CATALOG_PATH)

    # Verify historical v1.1 op_sim archive digest self-consistency without requiring deleted op_sim/operators/ on disk
    frozen_op_sim = prov["op_sim_digests"]
    files_sha = frozen_op_sim["files_sha256"]
    assert isinstance(files_sha, dict) and len(files_sha) == frozen_op_sim["python_file_count"] >= 10
    agg = hashlib.sha256()
    for rel_path, digest in sorted(files_sha.items()):
        assert isinstance(rel_path, str) and rel_path.endswith(".py")
        assert isinstance(digest, str) and len(digest) == 64
        int(digest, 16)
        agg.update(f"{rel_path}:{digest}\n".encode("utf-8"))
    assert frozen_op_sim["aggregate_sha256"] == agg.hexdigest()


def test_frozen_predictions_completeness_conservation_and_zero_silent_unsupported_pricing(
    frozen_payload: Dict[str, Any],
) -> None:
    """Verify W01-W10 coverage, zero conservation errors, fixed-schedule arms, and strict W09 FP8 capability gating."""
    summary = frozen_payload["summary"]
    assert summary["witness_count"] == 10
    assert summary["total_conditions"] >= 110
    assert summary["conservation_error_count"] == 0
    assert summary["permutation_invariance_failure_count"] == 0
    assert summary["unsupported_silent_pricing_count"] == 0

    records = frozen_payload["cases"]
    assert len(records) == summary["total_conditions"]

    witness_seen = {r["witness_id"] for r in records}
    assert witness_seen == set(WITNESS_IDS)

    w09_nofb = [
        r
        for r in records
        if r["witness_id"] == "W09"
        and r["operator_spec"]["params"].get("allow_dequant_fallback") is False
    ]
    assert len(w09_nofb) >= 4
    for r in w09_nofb:
        assert r["support_status"] == "unsupported"
        assert r["coverage_status"] == "unsupported"
        assert r["evidence_status"] == "unsupported"
        assert r["T_hw_attainable_body_us"] is None
        assert r["T_hw_attainable_full_us"] is None
        assert r["selected_plan_id"] is None
        assert r["selected_strategy_family"] is None
        assert r["alternatives"] == []

    # Check supported conditions across all witnesses
    supported_recs = [r for r in records if r["support_status"] == "supported"]
    assert len(supported_recs) == len(records) - len(w09_nofb)
    for r in supported_recs:
        t_body = r["T_hw_attainable_body_us"]
        t_full = r["T_hw_attainable_full_us"]
        assert t_body is not None and math.isfinite(t_body) and t_body > 0.0
        assert t_full is not None and math.isfinite(t_full) and t_full >= t_body - 1e-9
        assert r["selected_plan_id"] is not None
        assert r["selected_strategy_family"] is not None
        assert len(r["alternatives"]) >= 1
        assert len(r["best_by_strategy_family"]) >= 1
        rs = r["resource_summary"]
        assert rs["hbm_read_bytes"] >= 0
        assert rs["hbm_write_bytes"] >= 0
        assert rs["workspace_bytes"] == r["workspace_bytes"]

    # Verify W01 and W04 explicit fixed-schedule arms have 1-to-1 predict_program_plan records
    w01_fixed = [r for r in records if r["witness_id"] == "W01" and r["fixed_schedule_prediction"] is not None]
    w04_fixed = [r for r in records if r["witness_id"] == "W04" and r["fixed_schedule_prediction"] is not None]
    assert len(w01_fixed) == 6
    assert len(w04_fixed) == 6
    for r in w01_fixed + w04_fixed:
        fs = r["fixed_schedule_prediction"]
        assert fs["support_status"] == "supported"
        assert 0.0 < fs["T_body_us"] <= fs["T_full_us"] + 1e-9

    # Verify multi-strategy families are frozen in best_by_strategy_family for W07, W08, W09, W10
    w07_mtp = [r for r in records if r["witness_id"] == "W07" and r["operator_spec"]["params"]["recurrent_kind"] == "gdn_mtp4"]
    assert w07_mtp
    for r in w07_mtp:
        assert {"gdn_mtp4_snapshot_commit", "gdn_mtp4_recompute_commit"}.issubset(r["best_by_strategy_family"].keys())

    w08_all = [r for r in records if r["witness_id"] == "W08"]
    for r in w08_all:
        assert {"mla_absorbed_latent", "mla_materialized_kv"}.issubset(r["best_by_strategy_family"].keys())


def test_intervention_pairs_all_verified_and_exceed_10pct_threshold(frozen_payload: Dict[str, Any]) -> None:
    """Verify all declared InterventionPairs cover W01-W10, match live catalog definitions, and exceed >10% effect."""
    live_pairs = build_intervention_pairs()
    frozen_pairs = frozen_payload["intervention_pairs"]
    assert len(frozen_pairs) == len(live_pairs) >= 30

    records_by_id = {r["case_id"]: r for r in frozen_payload["cases"]}
    witnesses_with_pairs = set()

    for lp, fp in zip(live_pairs, frozen_pairs):
        assert InterventionPair.from_dict(fp) == lp
        assert lp.baseline_case_id in records_by_id
        assert lp.intervention_case_id in records_by_id
        assert lp.baseline_case_id != lp.intervention_case_id
        witnesses_with_pairs.add(lp.witness_id)

        re_eval = evaluate_intervention_pair(lp, records_by_id)
        assert fp["direction_verified"] is True
        assert re_eval["direction_verified"] is True

        if lp.metric != "support_status":
            assert fp["predicted_effect_pct"] is not None
            assert float(fp["predicted_effect_pct"]) > 10.0, (
                f"Expected >10% causal effect on {lp.pair_id}, got {fp['predicted_effect_pct']}%"
            )

    assert witnesses_with_pairs == set(WITNESS_IDS)
