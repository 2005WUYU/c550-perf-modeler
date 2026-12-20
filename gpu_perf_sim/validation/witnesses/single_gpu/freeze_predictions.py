#!/usr/bin/env python3
"""CPU-only Pre-Silicon Prediction Freezer for Sealed Prospective Single-GPU Witnesses (W01-W10).

Loads immutable `profiles/metax/c550_hw_profile_v1_1.json`, hashes every `.py` file in
`src/gpu_perf_sim/op_sim/`, evaluates every prospective condition in `catalog.py` for BOTH
`stream_amortized` (`T_body`) and `standalone_event` (`T_full`) while enforcing permutation
invariance and directional HBM byte conservation, evaluates fixed-schedule `ProgramPlan`s and
causal `InterventionPair`s, and writes `w01_w10_frozen_predictions.json`.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SINGLE_GPU_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SINGLE_GPU_DIR.parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for _p in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_perf_sim.op_sim.plans import ProgramPlan  # noqa: E402
from gpu_perf_sim.op_sim.predict import (  # noqa: E402
    build_default_candidate_plans,
    predict_program_plan,
    simulate,
)
from gpu_perf_sim.op_sim.profile import HardwareProfile  # noqa: E402
from gpu_perf_sim.op_sim.specs import ExecutionContext, OperatorResult  # noqa: E402

from validation.witnesses.single_gpu.catalog import (  # noqa: E402
    CATALOG_SCHEMA_VERSION,
    WITNESS_IDS,
    InterventionPair,
    WitnessCase,
    assert_zero_partition_w_shape_overlap,
    build_intervention_pairs,
    build_single_gpu_witness_catalog,
)

DEFAULT_HW_PROFILE_PATH = PROJECT_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_1.json"
DEFAULT_OP_SIM_DIR = SRC_ROOT / "gpu_perf_sim" / "op_sim"
DEFAULT_CATALOG_PATH = SINGLE_GPU_DIR / "catalog.py"
DEFAULT_PARTITION_W_BLIND_PATH = (
    PROJECT_ROOT / "validation" / "regression" / "manifests" / "partition_w_blind_manifest.json"
)
DEFAULT_FROZEN_OUTPUT_PATH = SINGLE_GPU_DIR / "w01_w10_frozen_predictions.json"


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file on disk."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_op_sim_source_digests(op_sim_dir: Path = DEFAULT_OP_SIM_DIR) -> Dict[str, Any]:
    """Compute SHA-256 of every `.py` file under `src/gpu_perf_sim/op_sim/` and a combined tree digest."""
    if not op_sim_dir.is_dir():
        raise FileNotFoundError(f"Missing op_sim directory: {op_sim_dir}")
    py_files = sorted(op_sim_dir.rglob("*.py"))
    if not py_files:
        raise RuntimeError(f"Found zero .py files under {op_sim_dir}")

    file_hashes: Dict[str, str] = {}
    agg = hashlib.sha256()
    for py_path in py_files:
        rel = py_path.relative_to(PROJECT_ROOT).as_posix()
        digest = sha256_file(py_path)
        file_hashes[rel] = digest
        agg.update(f"{rel}:{digest}\n".encode("utf-8"))

    return {
        "op_sim_root": op_sim_dir.relative_to(PROJECT_ROOT).as_posix(),
        "python_file_count": len(file_hashes),
        "aggregate_sha256": agg.hexdigest(),
        "files_sha256": file_hashes,
    }


def verify_zero_live_partition_w_overlap(
    cases: Sequence[WitnessCase],
    partition_w_manifest_path: Path = DEFAULT_PARTITION_W_BLIND_PATH,
) -> Dict[str, Any]:
    """Verify zero shape overlap against BOTH hardcoded Partition W signatures and live manifest JSON."""
    assert_zero_partition_w_shape_overlap(cases)
    checked_manifest = False
    pw_case_count = 0

    if partition_w_manifest_path.is_file():
        pw_data = json.loads(partition_w_manifest_path.read_text(encoding="utf-8"))
        pw_cases = pw_data.get("cases", ())
        pw_case_count = len(pw_cases)
        checked_manifest = True

        pw_tensor_shape_tuples = set()
        for entry in pw_cases:
            op_d = entry["operator_spec"]
            fam = str(op_d["family"])
            shape_sig = (
                fam,
                tuple((str(t["name"]), tuple(int(x) for x in t["shape"])) for t in op_d["tensors"]),
            )
            pw_tensor_shape_tuples.add(shape_sig)

        for wc in cases:
            op = wc.operator_spec
            cand_sig = (
                op.family,
                tuple((t.name, tuple(t.shape)) for t in op.tensors),
            )
            if cand_sig in pw_tensor_shape_tuples:
                raise ValueError(
                    f"Prospective case {wc.case_id} matches exact tensor-shape signature of Partition W: {cand_sig}"
                )

    return {
        "zero_overlap_verified": True,
        "checked_partition_w_manifest": checked_manifest,
        "partition_w_cases_checked": pw_case_count,
    }


def _verify_result_conservation(res: OperatorResult, case_id: str) -> int:
    """Return conservation error count (0 if exact directional phase-to-program HBM byte conservation holds)."""
    if res.support_status == "unsupported":
        if (
            res.T_hw_attainable_us is not None
            or res.selected_plan is not None
            or res.coverage_status != "unsupported"
            or res.evidence_status != "unsupported"
        ):
            return 1
        return 0

    if res.T_hw_attainable_us is None or not math.isfinite(res.T_hw_attainable_us) or res.T_hw_attainable_us <= 0.0:
        return 1
    if res.selected_plan is None or not res.phases:
        return 1

    sum_r = 0
    sum_w = 0
    for ph in res.phases:
        r_b = int(ph["hbm_read_bytes"])
        w_b = int(ph["hbm_write_bytes"])
        if r_b < 0 or w_b < 0:
            return 1
        sum_r += r_b
        sum_w += w_b

    if sum_r != res.resource_usage.hbm_read_bytes or sum_w != res.resource_usage.hbm_write_bytes:
        return 1
    _ = case_id
    return 0


def _verify_plan_pred_conservation(pred: Mapping[str, Any]) -> int:
    if pred["support_status"] != "supported":
        return 1
    t_b = float(pred["T_body_us"])
    t_f = float(pred["T_full_us"])
    if not (math.isfinite(t_b) and math.isfinite(t_f) and 0.0 < t_b <= t_f + 1e-9):
        return 1
    rs = pred["resource_summary"]
    phases = pred["phase_breakdowns"]
    if not phases:
        return 1
    sum_r = sum(int(ph["hbm_read_bytes"]) for ph in phases)
    sum_w = sum(int(ph["hbm_write_bytes"]) for ph in phases)
    if sum_r < 0 or sum_w < 0 or sum_r != rs.hbm_read_bytes or sum_w != rs.hbm_write_bytes:
        return 1
    return 0


def _verify_permutation_invariance(
    op_case: WitnessCase,
    hw: HardwareProfile,
    ctx: ExecutionContext,
    cands: Sequence[ProgramPlan],
    baseline_res: OperatorResult,
    seed: int = 202603,
) -> bool:
    if len(cands) <= 1:
        return True
    rng = random.Random(seed)
    for _ in range(2):
        shuffled = list(cands)
        rng.shuffle(shuffled)
        res_shuf = simulate(op_case.operator_spec, hw, ctx, candidate_plans=shuffled)
        if res_shuf.support_status != baseline_res.support_status:
            return False
        if baseline_res.selected_plan is not None:
            if res_shuf.selected_plan is None:
                return False
            if res_shuf.selected_plan.plan_id != baseline_res.selected_plan.plan_id:
                return False
            assert baseline_res.T_hw_attainable_us is not None and res_shuf.T_hw_attainable_us is not None
            if not math.isclose(res_shuf.T_hw_attainable_us, baseline_res.T_hw_attainable_us, rel_tol=1e-12):
                return False
        if [a.plan_id for a in res_shuf.alternatives] != [a.plan_id for a in baseline_res.alternatives]:
            return False
    return True


def _serialize_fixed_schedule_prediction(pred: Mapping[str, Any]) -> Dict[str, Any]:
    rs = pred["resource_summary"]
    return {
        "plan_id": str(pred["plan_id"]),
        "strategy_family": str(pred["strategy_family"]),
        "support_status": str(pred["support_status"]),
        "coverage_status": str(pred["coverage_status"]),
        "evidence_status": str(pred["evidence_status"]),
        "T_body_us": float(pred["T_body_us"]),
        "T_full_us": float(pred["T_full_us"]),
        "T_body_occupancy_sensitivity_interval_us": list(pred["T_body_occupancy_sensitivity_interval_us"]),
        "T_full_occupancy_sensitivity_interval_us": list(pred["T_full_occupancy_sensitivity_interval_us"]),
        "device_body_us": float(pred["device_body_us"]),
        "body_boundary_overhead_us": float(pred["body_boundary_overhead_us"]),
        "full_boundary_overhead_us": float(pred["full_boundary_overhead_us"]),
        "dominant_bottleneck": str(pred["dominant_bottleneck"]),
        "kernel_launches": int(pred["kernel_launches"]),
        "workspace_bytes": int(pred["workspace_bytes"]),
        "residency_by_kernel": dict(pred["residency_by_kernel"]),
        "resource_summary": rs.to_dict() if hasattr(rs, "to_dict") else dict(rs),
        "evidence_ids": list(pred["evidence_ids"]),
    }


def _resolve_plan_alternative(
    alternatives: Sequence[Mapping[str, Any]],
    selector: str,
    case_id: str,
) -> Mapping[str, Any]:
    matches = [
        a
        for a in alternatives
        if selector == a["plan_id"]
        or selector == a["strategy_family"]
        or selector in str(a["plan_id"])
    ]
    supported_matches = [a for a in matches if a.get("evidence_status") != "unsupported" and float(a["predicted_total_us"]) > 0.0]
    pool = supported_matches if supported_matches else matches
    if not pool:
        avail = [a["plan_id"] for a in alternatives]
        raise KeyError(f"No alternative matching selector {selector!r} on case {case_id}; available={avail}")
    return min(pool, key=lambda a: (float(a["predicted_total_us"]), str(a["plan_id"])))


def evaluate_intervention_pair(
    pair: InterventionPair,
    records_by_id: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Evaluate and freeze predicted direction, ratio, and effect percentage for one InterventionPair."""
    if pair.baseline_case_id not in records_by_id:
        raise KeyError(f"Missing baseline_case_id {pair.baseline_case_id!r} for {pair.pair_id}")
    if pair.intervention_case_id not in records_by_id:
        raise KeyError(f"Missing intervention_case_id {pair.intervention_case_id!r} for {pair.pair_id}")

    base_rec = records_by_id[pair.baseline_case_id]
    intv_rec = records_by_id[pair.intervention_case_id]

    if pair.metric == "support_status":
        b_st = str(base_rec["support_status"])
        i_st = str(intv_rec["support_status"])
        passed = (
            pair.expected_direction == "unsupported_to_supported"
            and b_st == "unsupported"
            and base_rec["T_hw_attainable_body_us"] is None
            and i_st == "supported"
            and intv_rec["T_hw_attainable_body_us"] is not None
            and float(intv_rec["T_hw_attainable_body_us"]) > 0.0
        )
        return {
            **pair.to_dict(),
            "baseline_status": b_st,
            "intervention_status": i_st,
            "baseline_value_us": base_rec["T_hw_attainable_body_us"],
            "intervention_value_us": intv_rec["T_hw_attainable_body_us"],
            "predicted_ratio_intervention_over_baseline": None,
            "predicted_speedup_baseline_over_intervention": None,
            "predicted_effect_pct": None,
            "predicted_direction_realized": f"{b_st}_to_{i_st}",
            "direction_verified": passed,
        }

    def _extract_us(rec: Mapping[str, Any], selector: Optional[str]) -> Tuple[float, str]:
        if pair.metric == "fixed_schedule_T_body_us":
            fs = rec.get("fixed_schedule_prediction")
            if fs is None:
                raise ValueError(f"Case {rec['case_id']} missing fixed_schedule_prediction for {pair.pair_id}")
            return float(fs["T_body_us"]), str(fs["plan_id"])
        if selector is not None:
            alt = _resolve_plan_alternative(rec["alternatives"], selector, str(rec["case_id"]))
            return float(alt["predicted_total_us"]), str(alt["plan_id"])
        val = rec.get("T_hw_attainable_body_us")
        if val is None:
            raise ValueError(f"Case {rec['case_id']} is unsupported (T_hw_attainable_body_us=None) in {pair.pair_id}")
        return float(val), str(rec["selected_plan_id"])

    b_us, b_plan = _extract_us(base_rec, pair.baseline_plan_selector)
    i_us, i_plan = _extract_us(intv_rec, pair.intervention_plan_selector)
    if b_us <= 0.0 or i_us <= 0.0:
        raise ValueError(f"Non-positive latency in {pair.pair_id}: baseline={b_us}, intervention={i_us}")

    ratio = i_us / b_us
    speedup = b_us / i_us
    realized_dir = "decrease" if i_us < b_us else ("increase" if i_us > b_us else "equal")
    # Symmetric multiplicative effect magnitude: max(b/i, i/b) - 1 in percent, AND relative delta |i-b|/b * 100
    rel_delta_vs_base_pct = 100.0 * abs(i_us - b_us) / b_us
    mult_effect_pct = 100.0 * (max(ratio, speedup) - 1.0)
    passed = (realized_dir == pair.expected_direction) and (rel_delta_vs_base_pct > pair.min_effect_pct)

    return {
        **pair.to_dict(),
        "baseline_resolved_plan_id": b_plan,
        "intervention_resolved_plan_id": i_plan,
        "baseline_value_us": b_us,
        "intervention_value_us": i_us,
        "predicted_ratio_intervention_over_baseline": ratio,
        "predicted_speedup_baseline_over_intervention": speedup,
        "predicted_effect_pct": rel_delta_vs_base_pct,
        "predicted_multiplicative_effect_pct": mult_effect_pct,
        "predicted_direction_realized": realized_dir,
        "direction_verified": passed,
    }


def generate_frozen_predictions(
    hw_profile_path: Path = DEFAULT_HW_PROFILE_PATH,
    output_path: Path = DEFAULT_FROZEN_OUTPUT_PATH,
) -> Dict[str, Any]:
    """Run CPU-only pre-silicon prediction freeze across all 120 W01-W10 cases and write sealed JSON."""
    if not hw_profile_path.is_file():
        raise FileNotFoundError(f"Missing HardwareProfile JSON: {hw_profile_path}")

    hw_sha256 = sha256_file(hw_profile_path)
    hw = HardwareProfile.from_json(hw_profile_path.read_text(encoding="utf-8"))
    op_sim_digests = compute_op_sim_source_digests(DEFAULT_OP_SIM_DIR)
    catalog_sha256 = sha256_file(DEFAULT_CATALOG_PATH)

    cases = build_single_gpu_witness_catalog()
    pairs = build_intervention_pairs()
    pw_audit = verify_zero_live_partition_w_overlap(cases)

    case_records: List[Dict[str, Any]] = []
    records_by_id: Dict[str, Dict[str, Any]] = {}
    conservation_error_count = 0
    permutation_failure_count = 0
    unsupported_silent_pricing_count = 0

    for wc in cases:
        ctx_stream: ExecutionContext = wc.execution_context
        ctx_full: ExecutionContext = replace(
            ctx_stream,
            context_id=f"{wc.case_id}_standalone_rot_ctx",
            timing_mode="standalone_event",
        )

        cands_stream = build_default_candidate_plans(wc.operator_spec, hw, ctx_stream)
        res_body = simulate(wc.operator_spec, hw, ctx_stream, candidate_plans=None)
        res_full = simulate(wc.operator_spec, hw, ctx_full, candidate_plans=None)

        conservation_error_count += _verify_result_conservation(res_body, wc.case_id)
        conservation_error_count += _verify_result_conservation(res_full, wc.case_id)

        if not _verify_permutation_invariance(wc, hw, ctx_stream, cands_stream, res_body):
            permutation_failure_count += 1
        if not _verify_permutation_invariance(wc, hw, ctx_full, cands_stream, res_full):
            permutation_failure_count += 1

        if res_body.support_status == "unsupported":
            if res_body.T_hw_attainable_us is not None or res_full.T_hw_attainable_us is not None:
                unsupported_silent_pricing_count += 1
        else:
            assert res_body.T_hw_attainable_us is not None and res_full.T_hw_attainable_us is not None
            if res_full.T_hw_attainable_us + 1e-9 < res_body.T_hw_attainable_us:
                conservation_error_count += 1

        full_alt_by_id = {a.plan_id: a.predicted_total_us for a in res_full.alternatives}
        serialized_alts: List[Dict[str, Any]] = []
        best_by_strategy: Dict[str, Dict[str, Any]] = {}

        for alt in res_body.alternatives:
            alt_full_us = full_alt_by_id.get(alt.plan_id)
            alt_entry = {
                "plan_id": alt.plan_id,
                "strategy_family": alt.strategy_family,
                "predicted_total_us": alt.predicted_total_us,
                "predicted_body_us": alt.predicted_total_us,
                "predicted_full_us": alt_full_us,
                "device_body_us": alt.device_body_us,
                "boundary_overhead_us": alt.boundary_overhead_us,
                "kernel_launches": alt.kernel_launches,
                "workspace_bytes": alt.workspace_bytes,
                "dominant_bottleneck": alt.dominant_bottleneck,
                "evidence_status": alt.evidence_status,
                "notes": alt.notes,
            }
            serialized_alts.append(alt_entry)
            if alt.evidence_status != "unsupported" and alt.predicted_total_us > 0.0:
                prev_best = best_by_strategy.get(alt.strategy_family)
                if prev_best is None or alt.predicted_total_us < float(prev_best["predicted_body_us"]):
                    best_by_strategy[alt.strategy_family] = {
                        "plan_id": alt.plan_id,
                        "predicted_body_us": alt.predicted_total_us,
                        "predicted_full_us": alt_full_us,
                        "workspace_bytes": alt.workspace_bytes,
                        "kernel_launches": alt.kernel_launches,
                    }

        pinned_sub = wc.witness_kind.get("target_plan_substring")
        pinned_alt_pred: Optional[Dict[str, Any]] = None
        if pinned_sub:
            matched_alt = _resolve_plan_alternative(serialized_alts, str(pinned_sub), wc.case_id)
            pinned_alt_pred = dict(matched_alt)

        fixed_sched_pred: Optional[Dict[str, Any]] = None
        if wc.fixed_program_plan is not None:
            raw_fixed = predict_program_plan(
                wc.fixed_program_plan,
                wc.operator_spec,
                hw,
                ctx_stream,
                compiled_resources_by_kernel=None,
            )
            conservation_error_count += _verify_plan_pred_conservation(raw_fixed)
            fixed_sched_pred = _serialize_fixed_schedule_prediction(raw_fixed)

        sel_plan = res_body.selected_plan
        sel_full_plan = res_full.selected_plan
        rec: Dict[str, Any] = {
            "witness_id": wc.witness_id,
            "case_id": wc.case_id,
            "description": wc.description,
            "total_tensor_bytes": wc.total_tensor_bytes,
            "operator_spec": wc.operator_spec.to_dict(),
            "execution_context": wc.execution_context.to_dict(),
            "witness_kind": dict(wc.witness_kind),
            "support_status": res_body.support_status,
            "coverage_status": res_body.coverage_status,
            "evidence_status": res_body.evidence_status,
            "L_bound_strict_us": res_body.L_bound_strict_us,
            "L_ref_empirical_us": res_body.L_ref_empirical_us,
            "T_hw_attainable_body_us": res_body.T_hw_attainable_us,
            "T_hw_attainable_full_us": res_full.T_hw_attainable_us,
            "occupancy_sensitivity_interval_body_us": (
                list(res_body.occupancy_sensitivity_interval_us)
                if res_body.occupancy_sensitivity_interval_us is not None
                else None
            ),
            "occupancy_sensitivity_interval_full_us": (
                list(res_full.occupancy_sensitivity_interval_us)
                if res_full.occupancy_sensitivity_interval_us is not None
                else None
            ),
            "device_body_us": res_body.device_body_us,
            "body_boundary_overhead_us": res_body.boundary_overhead_us,
            "full_boundary_overhead_us": res_full.boundary_overhead_us,
            "selected_plan_id": sel_plan.plan_id if sel_plan is not None else None,
            "selected_strategy_family": sel_plan.strategy_family if sel_plan is not None else None,
            "selected_plan_id_standalone_event": sel_full_plan.plan_id if sel_full_plan is not None else None,
            "workspace_bytes": res_body.workspace_bytes,
            "resource_summary": res_body.resource_usage.to_dict(),
            "alternatives": serialized_alts,
            "best_by_strategy_family": best_by_strategy,
            "pinned_alternative_prediction": pinned_alt_pred,
            "fixed_schedule_prediction": fixed_sched_pred,
            "evidence_ids": list(res_body.evidence_ids),
            "assumptions": list(res_body.assumptions),
            "limitations": list(res_body.limitations),
        }
        case_records.append(rec)
        records_by_id[wc.case_id] = rec

    if conservation_error_count != 0:
        raise RuntimeError(f"Detected {conservation_error_count} byte/timing conservation errors during freeze!")
    if permutation_failure_count != 0:
        raise RuntimeError(f"Detected {permutation_failure_count} permutation-invariance failures during freeze!")
    if unsupported_silent_pricing_count != 0:
        raise RuntimeError(f"Detected {unsupported_silent_pricing_count} silent unsupported pricings during freeze!")

    evaluated_pairs: List[Dict[str, Any]] = []
    failed_pairs: List[str] = []
    for pair in pairs:
        ev = evaluate_intervention_pair(pair, records_by_id)
        evaluated_pairs.append(ev)
        if not ev["direction_verified"]:
            failed_pairs.append(
                f"{pair.pair_id}: expected={pair.expected_direction} (>{pair.min_effect_pct}%), "
                f"got baseline={ev['baseline_value_us']} -> intervention={ev['intervention_value_us']} "
                f"(effect={ev.get('predicted_effect_pct')}%)"
            )

    if failed_pairs:
        raise RuntimeError("Intervention pair verification failed:\n  " + "\n  ".join(failed_pairs))

    per_witness_summary: Dict[str, Dict[str, Any]] = {}
    for wid in WITNESS_IDS:
        w_cases = [r for r in case_records if r["witness_id"] == wid]
        w_pairs = [p for p in evaluated_pairs if p["witness_id"] == wid]
        per_witness_summary[wid] = {
            "total_conditions": len(w_cases),
            "supported_conditions": sum(1 for r in w_cases if r["support_status"] == "supported"),
            "unsupported_conditions": sum(1 for r in w_cases if r["support_status"] == "unsupported"),
            "fixed_schedule_conditions": sum(1 for r in w_cases if r["fixed_schedule_prediction"] is not None),
            "pinned_alternative_conditions": sum(
                1 for r in w_cases if r["pinned_alternative_prediction"] is not None
            ),
            "intervention_pair_count": len(w_pairs),
        }

    payload: Dict[str, Any] = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "artifact_kind": "phase3_wave3b_sealed_prospective_single_gpu_frozen_predictions",
        "gate_reference": "Astra Gate #2.5 §§6.3 & 8",
        "execution_environment": {
            "mode": "cpu_only_pre_silicon_freeze",
            "gpu_invocations": 0,
            "compilations": 0,
        },
        "provenance": {
            "hardware_profile_path": hw_profile_path.relative_to(PROJECT_ROOT).as_posix(),
            "hardware_profile_id": hw.profile_id,
            "hardware_profile_sha256": hw_sha256,
            "catalog_path": DEFAULT_CATALOG_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "catalog_sha256": catalog_sha256,
            "op_sim_digests": op_sim_digests,
            "partition_w_isolation_audit": pw_audit,
        },
        "summary": {
            "witness_count": len(WITNESS_IDS),
            "total_conditions": len(case_records),
            "supported_conditions": sum(1 for r in case_records if r["support_status"] == "supported"),
            "unsupported_conditions": sum(1 for r in case_records if r["support_status"] == "unsupported"),
            "fixed_schedule_conditions": sum(
                1 for r in case_records if r["fixed_schedule_prediction"] is not None
            ),
            "intervention_pair_count": len(evaluated_pairs),
            "all_intervention_pairs_verified": True,
            "conservation_error_count": conservation_error_count,
            "permutation_invariance_failure_count": permutation_failure_count,
            "unsupported_silent_pricing_count": unsupported_silent_pricing_count,
            "per_witness": per_witness_summary,
        },
        "cases": case_records,
        "intervention_pairs": evaluated_pairs,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    output_path.write_text(serialized, encoding="utf-8")
    frozen_sha = sha256_file(output_path)

    print(f"Wrote sealed frozen predictions: {output_path}")
    print(f"Frozen JSON SHA-256            : {frozen_sha}")
    print(f"HardwareProfile SHA-256        : {hw_sha256} ({hw.profile_id})")
    print(
        f"op_sim aggregate SHA-256       : {op_sim_digests['aggregate_sha256']} "
        f"({op_sim_digests['python_file_count']} .py files)"
    )
    print(
        f"Total conditions               : {payload['summary']['total_conditions']} "
        f"(supported={payload['summary']['supported_conditions']}, "
        f"unsupported={payload['summary']['unsupported_conditions']}, "
        f"fixed_schedule={payload['summary']['fixed_schedule_conditions']})"
    )
    print(f"Intervention pairs verified    : {len(evaluated_pairs)} / {len(evaluated_pairs)}")
    for wid in WITNESS_IDS:
        ws = per_witness_summary[wid]
        print(
            f"  {wid}: conditions={ws['total_conditions']:2d} "
            f"(supported={ws['supported_conditions']:2d}, unsupported={ws['unsupported_conditions']:1d}, "
            f"fixed={ws['fixed_schedule_conditions']:1d}, pinned={ws['pinned_alternative_conditions']:1d}), "
            f"pairs={ws['intervention_pair_count']:2d}"
        )

    return payload


if __name__ == "__main__":
    generate_frozen_predictions()
