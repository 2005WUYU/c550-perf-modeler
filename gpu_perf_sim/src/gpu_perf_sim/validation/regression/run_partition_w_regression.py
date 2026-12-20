"""Gate P2.3 strictly separated Partition W Blind Runner, Diagnostic Runner, and Independent Scorer."""

from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from gpu_perf_sim.op_sim.memory import estimate_phase_memory_service
from gpu_perf_sim.op_sim.plans import GridPlan, MemoryAccess, ProgramPlan
from gpu_perf_sim.op_sim.predict import predict_program_plan, simulate
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.residency import evaluate_residency
from gpu_perf_sim.op_sim.specs import ExecutionContext, OperatorSpec
from gpu_perf_sim.validation.regression.partition_w_importer import (
    BLIND_MANIFEST_FILENAME,
    DEFAULT_MANIFEST_OUT_DIR,
    DEFAULT_V3_FROZEN_MANIFEST_PATH,
    DEFAULT_V3_REPO_ROOT,
    SCORER_KEY_FILENAME,
    audit_blind_manifest_zero_leakage,
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_HW_PROFILE_PATH = PROJECT_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_1.json"
DEFAULT_REGRESSION_DIR = PROJECT_ROOT / "validation" / "regression"
DEFAULT_BLIND_MANIFEST_PATH = DEFAULT_MANIFEST_OUT_DIR / BLIND_MANIFEST_FILENAME
DEFAULT_SCORER_KEY_PATH = DEFAULT_MANIFEST_OUT_DIR / SCORER_KEY_FILENAME

DEFAULT_BLIND_PREDICTIONS_PATH = DEFAULT_REGRESSION_DIR / "partition_w_blind_predictions.json"
DEFAULT_DIAGNOSTIC_PREDICTIONS_PATH = DEFAULT_REGRESSION_DIR / "partition_w_diagnostic_predictions.json"
DEFAULT_REGRESSION_REPORT_PATH = DEFAULT_REGRESSION_DIR / "partition_w_regression_report.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _quantile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * float(len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    alpha = pos - float(lo)
    return ordered[lo] * (1.0 - alpha) + ordered[hi] * alpha


def _compute_error_summary(rows: Sequence[Mapping[str, Any]], pred_key: str, meas_key: str) -> Dict[str, Any]:
    apes: List[float] = []
    ratios: List[float] = []
    gt_2x = 0
    within_10 = 0
    within_15 = 0
    within_25 = 0

    for r in rows:
        p_val = r.get(pred_key)
        m_val = r.get(meas_key)
        if p_val is None or m_val is None or float(m_val) <= 0.0:
            continue
        p = float(p_val)
        m = float(m_val)
        ape = 100.0 * abs(p - m) / m
        apes.append(ape)
        mult_err = max(p / max(1e-12, m), m / max(1e-12, p))
        ratios.append(p / m)
        if mult_err > 2.0:
            gt_2x += 1
        if ape <= 10.0:
            within_10 += 1
        if ape <= 15.0:
            within_15 += 1
        if ape <= 25.0:
            within_25 += 1

    n = len(apes)
    if n == 0:
        return {
            "count": 0,
            "median_ape_pct": None,
            "p90_ape_pct": None,
            "mean_ape_pct": None,
            "max_ape_pct": None,
            "median_pred_to_meas_ratio": None,
            "within_10pct_count": 0,
            "within_15pct_count": 0,
            "within_25pct_count": 0,
            "gt_2x_error_count": 0,
        }

    return {
        "count": n,
        "median_ape_pct": _quantile(apes, 0.50),
        "p90_ape_pct": _quantile(apes, 0.90),
        "mean_ape_pct": sum(apes) / float(n),
        "max_ape_pct": max(apes),
        "median_pred_to_meas_ratio": _quantile(ratios, 0.50),
        "within_10pct_count": within_10,
        "within_15pct_count": within_15,
        "within_25pct_count": within_25,
        "gt_2x_error_count": gt_2x,
    }


def _serialize_plan_prediction(pred: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(pred)
    rs = out.get("resource_summary")
    if hasattr(rs, "to_dict"):
        out["resource_summary"] = rs.to_dict()
    for iv_key in (
        "prediction_interval_us",
        "occupancy_sensitivity_interval_us",
        "T_body_occupancy_sensitivity_interval_us",
        "T_full_occupancy_sensitivity_interval_us",
    ):
        if isinstance(out.get(iv_key), tuple):
            out[iv_key] = list(out[iv_key])
    # Omit bulky internal ServiceEstimate objects inside kernel_schedules for compact JSON output
    compact_k_scheds = []
    for ks in out.get("kernel_schedules", ()):
        ks_copy = {k: v for k, v in ks.items() if k != "phases"}
        compact_k_scheds.append(ks_copy)
    out["kernel_schedules"] = compact_k_scheds
    return out


def _audit_blind_runner_ast() -> Dict[str, Any]:
    """Audit `run_blind_predictions` AST to prove it never reads or references scorer-key data."""
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=src_path.name)
    blind_fn: Optional[ast.FunctionDef] = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run_blind_predictions":
            blind_fn = node
            break

    if blind_fn is None:
        return {
            "blind_runner_ast_clean": False,
            "blind_runner_ast_violations": ["Function run_blind_predictions not found in AST"],
        }

    violations: List[str] = []
    for arg in list(blind_fn.args.args) + list(blind_fn.args.kwonlyargs):
        if "scorer" in arg.arg.lower():
            violations.append(f"line {blind_fn.lineno}: parameter {arg.arg!r} references scorer")

    forbidden_names = {
        "DEFAULT_SCORER_KEY_PATH",
        "scorer_key",
        "scorer_key_path",
        "key_programs",
        "run_diagnostic_predictions",
        "score_partition_w_regression",
    }
    scorer_filename_refs = 0
    allowed_guard_ids: set[int] = set()
    doc_node_ids: set[int] = set()
    if (
        blind_fn.body
        and isinstance(blind_fn.body[0], ast.Expr)
        and isinstance(blind_fn.body[0].value, ast.Constant)
        and isinstance(blind_fn.body[0].value.value, str)
    ):
        doc_node_ids.add(id(blind_fn.body[0].value))

    for stmt in blind_fn.body:
        if isinstance(stmt, ast.If):
            has_raise = any(isinstance(sub, ast.Raise) for sub in ast.walk(stmt))
            if has_raise:
                for t_node in ast.walk(stmt.test):
                    if isinstance(t_node, ast.Name) and t_node.id == "SCORER_KEY_FILENAME":
                        allowed_guard_ids.add(id(t_node))

    for sub in ast.walk(blind_fn):
        if isinstance(sub, ast.Name):
            if sub.id in forbidden_names:
                violations.append(f"line {getattr(sub, 'lineno', 0)}: forbidden identifier {sub.id!r}")
            elif sub.id == "SCORER_KEY_FILENAME":
                scorer_filename_refs += 1
                if id(sub) not in allowed_guard_ids:
                    violations.append(
                        f"line {getattr(sub, 'lineno', 0)}: SCORER_KEY_FILENAME used outside refusal guard"
                    )
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if id(sub) in doc_node_ids or sub.value == "scorer_key_accessed":
                continue
            low_s = sub.value.lower()
            if "scorer_key" in low_s or "partition_w_scorer_key" in low_s:
                violations.append(
                    f"line {getattr(sub, 'lineno', 0)}: forbidden scorer_key literal {sub.value!r}"
                )

    return {
        "blind_runner_ast_clean": len(violations) == 0,
        "scorer_key_filename_refusal_guards": scorer_filename_refs,
        "blind_runner_ast_violations": violations,
    }


def run_blind_predictions(
    blind_manifest_path: Path = DEFAULT_BLIND_MANIFEST_PATH,
    hw_profile_path: Path = DEFAULT_HW_PROFILE_PATH,
    out_path: Path = DEFAULT_BLIND_PREDICTIONS_PATH,
    *,
    verify_permutation_invariance: bool = True,
) -> Dict[str, Any]:
    """Execute Gate-P2.3 Blind Runner using ONLY `partition_w_blind_manifest.json` + `HardwareProfile`.

    Never reads, imports, or accepts `partition_w_scorer_key.json`.
    Verifies zero leakage on input manifest AND candidate-order permutation invariance across all 22 cases,
    then writes frozen `partition_w_blind_predictions.json`.
    """
    if SCORER_KEY_FILENAME in blind_manifest_path.name:
        raise ValueError("Gate P2.3 violation: blind runner refused scorer key path!")

    blind_manifest = json.loads(blind_manifest_path.read_text(encoding="utf-8"))
    leakage = audit_blind_manifest_zero_leakage(blind_manifest)
    if leakage:
        raise ValueError(
            f"Gate P2.3 violation: blind manifest failed zero-leakage audit ({len(leakage)} violations):\n"
            + "\n".join(leakage[:10])
        )

    hw = HardwareProfile.from_json(hw_profile_path.read_text(encoding="utf-8"))
    rng = random.Random(20261219)

    case_results: List[Dict[str, Any]] = []
    programs_by_id: Dict[str, Dict[str, Any]] = {}
    invariance_checks_passed = 0

    for case_entry in blind_manifest["cases"]:
        case_id = str(case_entry["case_id"])
        op_spec = OperatorSpec.from_dict(case_entry["operator_spec"])
        ctx_body = ExecutionContext.from_dict(case_entry["execution_context"])
        ctx_full = replace(ctx_body, timing_mode="standalone_event")

        plans: List[ProgramPlan] = [
            ProgramPlan.from_dict(c["program_plan"]) for c in case_entry["candidates"]
        ]

        sim_body = simulate(op_spec, hw, ctx_body, candidate_plans=plans)
        sim_full = simulate(op_spec, hw, ctx_full, candidate_plans=plans)

        if verify_permutation_invariance and len(plans) >= 2:
            rev_plans = list(reversed(plans))
            shuf_plans = rng.sample(plans, len(plans))
            for perm_plans in (rev_plans, shuf_plans):
                perm_body = simulate(op_spec, hw, ctx_body, candidate_plans=perm_plans)
                perm_full = simulate(op_spec, hw, ctx_full, candidate_plans=perm_plans)
                if (
                    (sim_body.selected_plan.plan_id if sim_body.selected_plan else None)
                    != (perm_body.selected_plan.plan_id if perm_body.selected_plan else None)
                    or sim_body.T_hw_attainable_us != perm_body.T_hw_attainable_us
                    or sim_body.alternatives != perm_body.alternatives
                    or (sim_full.selected_plan.plan_id if sim_full.selected_plan else None)
                    != (perm_full.selected_plan.plan_id if perm_full.selected_plan else None)
                    or sim_full.T_hw_attainable_us != perm_full.T_hw_attainable_us
                    or sim_full.alternatives != perm_full.alternatives
                ):
                    raise AssertionError(f"Gate P2.3 permutation invariance failed on case {case_id}")
            invariance_checks_passed += 1
        elif verify_permutation_invariance:
            invariance_checks_passed += 1

        for plan in plans:
            pred = predict_program_plan(plan, op_spec, hw, ctx_body, compiled_resources_by_kernel=None)
            programs_by_id[plan.plan_id] = _serialize_plan_prediction(pred)

        case_results.append(
            {
                "case_id": case_id,
                "hardware_profile_id": hw.profile_id,
                "cache_protocol": ctx_body.cache_protocol,
                "L_bound_strict_us": sim_body.L_bound_strict_us,
                "L_ref_empirical_body_us": sim_body.L_ref_empirical_us,
                "L_ref_empirical_full_us": sim_full.L_ref_empirical_us,
                "bound_certificate": sim_body.bound_certificate.to_dict() if sim_body.bound_certificate else None,
                "selected_plan_id_body": sim_body.selected_plan.plan_id if sim_body.selected_plan else None,
                "selected_T_body_us": sim_body.T_hw_attainable_us,
                "selected_plan_id_full": sim_full.selected_plan.plan_id if sim_full.selected_plan else None,
                "selected_T_full_us": sim_full.T_hw_attainable_us,
                "ranked_plan_ids_body": [a.plan_id for a in sim_body.alternatives],
                "ranked_plan_ids_full": [a.plan_id for a in sim_full.alternatives],
            }
        )

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "prediction_track": "blind",
        "hardware_profile_id": hw.profile_id,
        "blind_manifest_sha256": _sha256_file(blind_manifest_path),
        "hardware_profile_sha256": _sha256_file(hw_profile_path),
        "zero_leakage_audit_passed": True,
        "scorer_key_accessed": False,
        "permutation_invariance_verified": verify_permutation_invariance,
        "permutation_invariance_cases_checked": invariance_checks_passed,
        "total_cases": len(case_results),
        "total_programs": len(programs_by_id),
        "cases": case_results,
        "programs": dict(sorted(programs_by_id.items())),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_diagnostic_predictions(
    blind_manifest_path: Path = DEFAULT_BLIND_MANIFEST_PATH,
    scorer_key_path: Path = DEFAULT_SCORER_KEY_PATH,
    hw_profile_path: Path = DEFAULT_HW_PROFILE_PATH,
    out_path: Path = DEFAULT_DIAGNOSTIC_PREDICTIONS_PATH,
    *,
    frozen_blind_predictions_path: Path = DEFAULT_BLIND_PREDICTIONS_PATH,
) -> Dict[str, Any]:
    """Execute Diagnostic Runner AFTER blind predictions are frozen on disk.

    Unlocks ONLY per-kernel realized compiled resource metadata (`num_regs`/`mt_regs`,
    `st_regs`, `shared_bytes`, `launched_ctas`) — NEVER measured timings or occupancy API labels.
    """
    if not frozen_blind_predictions_path.is_file():
        raise RuntimeError(
            "Gate P2.3 violation: frozen blind predictions file must exist before diagnostic runner executes!"
        )
    frozen_blind_sha = _sha256_file(frozen_blind_predictions_path)

    blind_manifest = json.loads(blind_manifest_path.read_text(encoding="utf-8"))
    scorer_key = json.loads(scorer_key_path.read_text(encoding="utf-8"))
    hw = HardwareProfile.from_json(hw_profile_path.read_text(encoding="utf-8"))
    key_programs: Mapping[str, Any] = scorer_key["programs"]

    programs_by_id: Dict[str, Dict[str, Any]] = {}
    case_results: List[Dict[str, Any]] = []

    for case_entry in blind_manifest["cases"]:
        case_id = str(case_entry["case_id"])
        op_spec = OperatorSpec.from_dict(case_entry["operator_spec"])
        ctx_body = ExecutionContext.from_dict(case_entry["execution_context"])

        case_preds: List[Tuple[str, Dict[str, Any]]] = []
        for cand_entry in case_entry["candidates"]:
            plan = ProgramPlan.from_dict(cand_entry["program_plan"])
            s_meta = key_programs[plan.plan_id]
            per_k_meta: Sequence[Mapping[str, Any]] = s_meta.get("per_kernel") or ()

            compiled_map: Dict[str, Optional[Dict[str, Any]]] = {}
            all_kernels_have_regs = True
            for k_idx, kp in enumerate(plan.kernels):
                km = per_k_meta[k_idx] if k_idx < len(per_k_meta) else {}
                vec_r = km.get("num_regs") if km.get("num_regs") is not None else km.get("mt_regs")
                if vec_r is not None:
                    compiled_map[kp.kernel_id] = {
                        "vector_regs": int(vec_r),
                        "scalar_regs": km.get("st_regs"),
                        "shared_bytes": km.get("shared_bytes"),
                        "launched_ctas": km.get("launched_ctas"),
                    }
                else:
                    compiled_map[kp.kernel_id] = None
                    all_kernels_have_regs = False

            pred = predict_program_plan(
                plan,
                op_spec,
                hw,
                ctx_body,
                compiled_resources_by_kernel=compiled_map,
            )
            ser_pred = _serialize_plan_prediction(pred)
            ser_pred["all_kernels_compiled_metadata_available"] = all_kernels_have_regs
            programs_by_id[plan.plan_id] = ser_pred
            case_preds.append((plan.plan_id, ser_pred))

        ranked_body = sorted(
            case_preds,
            key=lambda item: (
                0 if item[1]["support_status"] == "supported" else 1,
                float(item[1]["T_body_us"]),
                float(item[1]["device_body_us"]),
                item[0],
            ),
        )
        ranked_full = sorted(
            case_preds,
            key=lambda item: (
                0 if item[1]["support_status"] == "supported" else 1,
                float(item[1]["T_full_us"]),
                float(item[1]["device_body_us"]),
                item[0],
            ),
        )
        case_results.append(
            {
                "case_id": case_id,
                "selected_plan_id_body": ranked_body[0][0],
                "selected_T_body_us": ranked_body[0][1]["T_body_us"],
                "selected_plan_id_full": ranked_full[0][0],
                "selected_T_full_us": ranked_full[0][1]["T_full_us"],
                "ranked_plan_ids_body": [pid for pid, _ in ranked_body],
                "ranked_plan_ids_full": [pid for pid, _ in ranked_full],
            }
        )

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "prediction_track": "diagnostic",
        "hardware_profile_id": hw.profile_id,
        "pre_existing_frozen_blind_predictions_sha256": frozen_blind_sha,
        "blind_manifest_sha256": _sha256_file(blind_manifest_path),
        "hardware_profile_sha256": _sha256_file(hw_profile_path),
        "unlocked_fields": ["num_regs/mt_regs", "st_regs", "shared_bytes", "launched_ctas"],
        "timing_labels_passed_to_predictor": False,
        "occupancy_labels_passed_to_predictor": False,
        "total_cases": len(case_results),
        "total_programs": len(programs_by_id),
        "cases": case_results,
        "programs": dict(sorted(programs_by_id.items())),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _verify_op_sim_ast_and_frozen_v3_integrity(
    v3_manifest_path: Path = DEFAULT_V3_FROZEN_MANIFEST_PATH,
    v3_repo_root: Path = DEFAULT_V3_REPO_ROOT,
) -> Dict[str, Any]:
    """Audit Gate P2.10: zero vendor tokens/imports in `op_sim/` + 154/154 frozen v3 `.cu` SHA-256 intact."""
    op_sim_dir = PROJECT_ROOT / "src" / "gpu_perf_sim" / "op_sim"
    forbidden_tokens = ("c550", "c600", "h100", "mi300", "bsm_direct", "async_bsm_128b", "xcore1000")
    forbidden_imports = ("c550_machine_opt", "torch", "vllm", "triton", "flash_attn", "hw_probe")

    ast_violations: List[str] = []
    for py_path in sorted(op_sim_dir.rglob("*.py")):
        rel = py_path.relative_to(PROJECT_ROOT).as_posix()
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if any(fi in parts for fi in forbidden_imports):
                        ast_violations.append(f"{rel}:{node.lineno} forbidden import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                parts = (node.module or "").split(".")
                if any(fi in parts for fi in forbidden_imports):
                    ast_violations.append(f"{rel}:{node.lineno} forbidden from-import {node.module}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                low_v = node.value.lower()
                for tok in forbidden_tokens:
                    if tok in low_v:
                        ast_violations.append(f"{rel}:{getattr(node, 'lineno', 0)} forbidden token {tok!r}")
            elif isinstance(node, ast.Name):
                low_id = node.id.lower()
                for tok in forbidden_tokens:
                    if tok in low_id:
                        ast_violations.append(f"{rel}:{getattr(node, 'lineno', 0)} forbidden identifier {node.id!r}")

    frozen = json.loads(v3_manifest_path.read_text(encoding="utf-8"))
    cu_checked = 0
    cu_mismatches: List[str] = []
    for cands in frozen["frozen_w3_w4_candidate_pools"].values():
        for fc in cands:
            cu_checked += 1
            cu_file = v3_repo_root / str(fc["cu_rel_path"])
            if not cu_file.is_file() or _sha256_file(cu_file) != str(fc["cu_sha256"]):
                cu_mismatches.append(str(fc["cand_id"]))

    return {
        "op_sim_ast_violations": ast_violations,
        "frozen_cu_files_checked": cu_checked,
        "frozen_cu_hash_mismatches": cu_mismatches,
        "passed": (len(ast_violations) == 0 and cu_checked == 154 and len(cu_mismatches) == 0),
    }


def _evaluate_partial_write_alignment_cliff(hw: HardwareProfile) -> Dict[str, Any]:
    """Targeted regression #7: verify partial-write / alignment cliff direction without duplicate penalties."""
    grid = GridPlan((416, 1, 1), 256, (416,), productive_ctas=416)
    from gpu_perf_sim.op_sim.plans import LiveValueEstimate

    res = evaluate_residency(grid, LiveValueEstimate(8, 8, 0, 0, 4, 4), hw)
    ctx = ExecutionContext("partial_write_check", timing_mode="stream_amortized", cache_protocol="rotate_all")

    total_bytes = 64 * 1024 * 1024
    acc_vec16_aligned = MemoryAccess(
        access_id="store_16b_aligned",
        allocation_id="Y",
        direction="write",
        element_bytes=4,
        vector_bytes_per_lane=16,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        row_pitch_bytes=4096,
        cta_contiguous_span_bytes=4096,
        unique_bytes=total_bytes,
        issued_bytes_per_cta=total_bytes // 416,
    )
    acc_4b_partial = MemoryAccess(
        access_id="store_4b_partial",
        allocation_id="Y",
        direction="write",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        row_pitch_bytes=1024,
        cta_contiguous_span_bytes=1024,
        unique_bytes=total_bytes,
        issued_bytes_per_cta=total_bytes // 416,
    )
    acc_16b_misaligned = replace(acc_vec16_aligned, access_id="store_16b_misaligned", cache_policy="align_4b")

    est_16b_aligned = estimate_phase_memory_service((acc_vec16_aligned,), grid, res, hw, ctx)
    est_4b_aligned = estimate_phase_memory_service((acc_4b_partial,), grid, res, hw, ctx, alignment_offset_bytes=0)
    est_4b_misaligned = estimate_phase_memory_service((acc_4b_partial,), grid, res, hw, ctx, alignment_offset_bytes=4)
    est_16b_misaligned = estimate_phase_memory_service((acc_16b_misaligned,), grid, res, hw, ctx)

    # Anti-double-counting check: Path B applies P31 response ONCE (includes_transaction_loss=True),
    # and slowdowns remain finite physical ratios (not 15.95 * 4 * 3 = 191x double-multiplied!)
    ratio_4b_aligned_vs_16b = est_4b_aligned.time_us / max(1e-9, est_16b_aligned.time_us)
    ratio_4b_misaligned_vs_4b_aligned = est_4b_misaligned.time_us / max(1e-9, est_4b_aligned.time_us)
    ratio_4b_misaligned_vs_16b = est_4b_misaligned.time_us / max(1e-9, est_16b_aligned.time_us)
    ratio_16b_misaligned_vs_aligned = est_16b_misaligned.time_us / max(1e-9, est_16b_aligned.time_us)

    direction_ok = (
        ratio_4b_misaligned_vs_4b_aligned > 5.0
        and ratio_4b_misaligned_vs_4b_aligned < 25.0
        and ratio_16b_misaligned_vs_aligned > 5.0
        and ratio_16b_misaligned_vs_aligned < 25.0
        and est_4b_misaligned.includes_transaction_loss
    )
    return {
        "store_16b_aligned_us": est_16b_aligned.time_us,
        "store_4b_aligned_us": est_4b_aligned.time_us,
        "store_4b_partial_misaligned_4b_us": est_4b_misaligned.time_us,
        "store_16b_misaligned_4b_us": est_16b_misaligned.time_us,
        "slowdown_4b_aligned_vs_16b": ratio_4b_aligned_vs_16b,
        "slowdown_4b_misaligned_vs_4b_aligned": ratio_4b_misaligned_vs_4b_aligned,
        "slowdown_4b_misaligned_vs_16b": ratio_4b_misaligned_vs_16b,
        "slowdown_16b_misaligned_vs_aligned": ratio_16b_misaligned_vs_aligned,
        "anti_double_counting_flag_set": est_4b_misaligned.includes_transaction_loss,
        "passed": direction_ok,
    }


def _classify_outlier_cause(row: Mapping[str, Any], pred_us: float, meas_us: float) -> str:
    ratio = pred_us / max(1e-12, meas_us)
    cid = str(row["case_id"])
    prov = str(row["execution_provenance"])
    n_k = int(row["n_kernels"])
    b_blind = row.get("blind_k0_blocks_per_cu")
    b_rt = row.get("runtime_k0_blocks_per_cu")
    bottleneck = str(row.get("blind_bottleneck", ""))
    if b_rt is not None and b_blind is not None and abs(int(b_blind) - int(b_rt)) >= 4:
        return f"residency_cliff_mismatch (pred_blocks={b_blind} vs runtime_blocks={b_rt}, ratio={ratio:.2f}x)"
    if "gather" in cid:
        return f"indirect_gather_cache_and_recomputation_regime (n_kernels={n_k}, bottleneck={bottleneck}, ratio={ratio:.2f}x)"
    if "gemm" in cid:
        return f"contraction_schedule_or_locality_regime (n_kernels={n_k}, prov={prov}, bottleneck={bottleneck}, ratio={ratio:.2f}x)"
    if "gqa" in cid:
        return f"attention_recurrence_or_split_combine_regime (n_kernels={n_k}, bottleneck={bottleneck}, ratio={ratio:.2f}x)"
    return f"service_rate_or_schedule_abstraction_gap (n_kernels={n_k}, prov={prov}, bottleneck={bottleneck}, ratio={ratio:.2f}x)"


def score_partition_w_regression(
    blind_predictions_path: Path = DEFAULT_BLIND_PREDICTIONS_PATH,
    diagnostic_predictions_path: Path = DEFAULT_DIAGNOSTIC_PREDICTIONS_PATH,
    scorer_key_path: Path = DEFAULT_SCORER_KEY_PATH,
    hw_profile_path: Path = DEFAULT_HW_PROFILE_PATH,
    out_report_path: Path = DEFAULT_REGRESSION_REPORT_PATH,
    *,
    blind_manifest_path: Path = DEFAULT_BLIND_MANIFEST_PATH,
    expected_blind_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Independently score frozen Blind and Diagnostic predictions against `partition_w_scorer_key.json`."""
    actual_blind_sha = _sha256_file(blind_predictions_path)
    if expected_blind_sha256 is not None and actual_blind_sha != expected_blind_sha256:
        raise ValueError(
            f"Gate P2.3 violation: blind predictions SHA-256 changed after freeze "
            f"({actual_blind_sha} != {expected_blind_sha256})"
        )

    blind_data = json.loads(blind_predictions_path.read_text(encoding="utf-8"))
    diag_data = json.loads(diagnostic_predictions_path.read_text(encoding="utf-8"))
    scorer_key = json.loads(scorer_key_path.read_text(encoding="utf-8"))
    blind_manifest = json.loads(blind_manifest_path.read_text(encoding="utf-8"))
    hw = HardwareProfile.from_json(hw_profile_path.read_text(encoding="utf-8"))

    actual_manifest_sha = _sha256_file(blind_manifest_path)
    manifest_leakage_violations = audit_blind_manifest_zero_leakage(blind_manifest)
    blind_ast_audit = _audit_blind_runner_ast()

    if diag_data.get("pre_existing_frozen_blind_predictions_sha256") != actual_blind_sha:
        raise ValueError("Gate P2.3 violation: diagnostic predictions do not match frozen blind SHA-256!")

    plans_by_oid: Dict[str, ProgramPlan] = {}
    access_allocation_invariant_violations: List[str] = []
    input_charged_as_scratch_violations: List[str] = []
    total_accesses_checked = 0

    for m_case in blind_manifest["cases"]:
        for m_cand in m_case["candidates"]:
            raw_plan_dict = m_cand["program_plan"]
            raw_oid = str(raw_plan_dict.get("plan_id", m_cand.get("opaque_id", "")))
            for raw_k in raw_plan_dict.get("kernels", ()):
                for ph_field in ("prologue_phases", "loop_phases", "epilogue_phases"):
                    for raw_ph in raw_k.get(ph_field, ()):
                        for raw_acc in raw_ph.get("memory_accesses", ()):
                            raw_ub = raw_acc.get("unique_bytes", 0)
                            raw_ab = raw_acc.get("allocated_bytes")
                            if (
                                raw_ab is None
                                or int(raw_ub) < 0
                                or int(raw_ab) < 0
                                or int(raw_ub) > int(raw_ab)
                            ):
                                access_allocation_invariant_violations.append(
                                    f"{raw_oid}:{raw_acc.get('access_id')}:raw_unique({raw_ub})>alloc({raw_ab})"
                                )
            p_obj = ProgramPlan.from_dict(raw_plan_dict)
            plans_by_oid[p_obj.plan_id] = p_obj

            input_alloc_ids: set[str] = set()
            non_input_scratch_by_id: Dict[str, int] = {}
            for kp_chk in p_obj.kernels:
                for ph_chk in kp_chk.all_phases:
                    for acc_chk in ph_chk.memory_accesses:
                        total_accesses_checked += 1
                        alloc_b_chk = acc_chk.allocated_bytes
                        if (
                            alloc_b_chk is None
                            or acc_chk.unique_bytes < 0
                            or alloc_b_chk < 0
                            or acc_chk.unique_bytes > alloc_b_chk
                        ):
                            access_allocation_invariant_violations.append(
                                f"{p_obj.plan_id}:{acc_chk.access_id}:unique({acc_chk.unique_bytes})>alloc({alloc_b_chk})"
                            )
                        if acc_chk.allocation_ownership == "input":
                            input_alloc_ids.add(acc_chk.allocation_id)
                            if acc_chk.access_role == "scratch":
                                input_charged_as_scratch_violations.append(
                                    f"{p_obj.plan_id}:{acc_chk.access_id}:input_has_scratch_role"
                                )
                        elif acc_chk.direction not in {"shared_read", "shared_write"} and (
                            acc_chk.allocation_ownership == "scratch"
                            or (
                                acc_chk.allocation_ownership == "unspecified"
                                and acc_chk.access_role == "scratch"
                            )
                        ):
                            non_input_scratch_by_id[acc_chk.allocation_id] = max(
                                non_input_scratch_by_id.get(acc_chk.allocation_id, 0),
                                int(alloc_b_chk or 0),
                            )

            if (
                p_obj.declared_scratch_allocated_bytes != sum(non_input_scratch_by_id.values())
                or bool(input_alloc_ids & set(non_input_scratch_by_id.keys()))
            ):
                input_charged_as_scratch_violations.append(
                    f"{p_obj.plan_id}:declared_scratch_includes_input_allocation"
                )

    blind_progs: Mapping[str, Any] = blind_data["programs"]
    diag_progs: Mapping[str, Any] = diag_data["programs"]
    key_progs: Mapping[str, Any] = scorer_key["programs"]
    blind_cases_map = {str(c["case_id"]): c for c in blind_data["cases"]}
    diag_cases_map = {str(c["case_id"]): c for c in diag_data["cases"]}

    joined_rows: List[Dict[str, Any]] = []
    strict_bound_applicable_count = 0
    strict_bound_violations: List[Dict[str, Any]] = []
    conservation_failures: List[str] = []
    program_tracks_conservation_checked = 0
    phases_conservation_checked = 0

    # Residency trackers (separating physical silicon occupancy vs SDK occupancy API agreement)
    res_primary_blind_exact = 0
    res_primary_blind_within1 = 0
    res_primary_blind_in_alts = 0
    res_primary_blind_under = 0
    res_primary_blind_over = 0
    res_primary_diag_exact = 0
    res_primary_diag_within1 = 0
    res_primary_v3_exact = 0
    res_primary_total = 0
    primary_st_regs_observed_count = 0
    physical_occupancy_verified_count = 0
    physical_occupancy_diag_exact_count = 0
    res_diag_mismatches: List[Dict[str, Any]] = []

    res_all_launches_blind_exact = 0
    res_all_launches_blind_within1 = 0
    res_all_launches_diag_exact = 0
    res_all_launches_diag_within1 = 0
    res_all_launches_total = 0
    all_launches_st_regs_observed_count = 0
    all_launches_physical_occupancy_verified_count = 0

    for oid, k_rec in sorted(key_progs.items()):
        b_rec = blind_progs[oid]
        d_rec = diag_progs[oid]
        cid = str(k_rec["case_id"])
        b_case = blind_cases_map[cid]
        plan_obj = plans_by_oid.get(oid)
        expected_decl_scratch = plan_obj.declared_scratch_allocated_bytes if plan_obj is not None else None

        verified = bool(k_rec["verified"])
        executed = bool(k_rec["executed"])
        isa_ok = bool(k_rec["mandatory_isa_passed"])
        meas_body = k_rec.get("T_body_us")
        meas_full = k_rec.get("T_full_us")

        b_body = float(b_rec["T_body_us"])
        b_full = float(b_rec["T_full_us"])
        d_body = float(d_rec["T_body_us"])
        d_full = float(d_rec["T_full_us"])

        # End-to-end per-program AND per-phase directional byte & timing conservation checks
        for track_label, rec_chk in (("blind", b_rec), ("diagnostic", d_rec)):
            program_tracks_conservation_checked += 1
            rs = rec_chk["resource_summary"]
            t_b_chk = float(rec_chk["T_body_us"])
            t_f_chk = float(rec_chk["T_full_us"])
            dev_b_chk = float(rec_chk["device_body_us"])
            ws_chk = int(rec_chk["workspace_bytes"])
            decl_sc_chk = rec_chk.get("declared_scratch_allocated_bytes", expected_decl_scratch)

            prog_ok = (
                math.isfinite(t_b_chk)
                and math.isfinite(t_f_chk)
                and math.isfinite(dev_b_chk)
                and dev_b_chk >= 0.0
                and t_b_chk + 1e-9 >= dev_b_chk
                and t_f_chk + 1e-9 >= t_b_chk
                and int(rs["hbm_read_bytes"]) >= 0
                and int(rs["hbm_write_bytes"]) >= 0
                and int(rs["l2_service_bytes"]) >= 0
                and int(rs["shared_service_bytes"]) >= 0
                and int(rs["workspace_bytes"]) >= 0
                and ws_chk == int(rs["workspace_bytes"])
                and (decl_sc_chk is None or ws_chk >= int(decl_sc_chk))
                and (expected_decl_scratch is None or ws_chk >= int(expected_decl_scratch))
            )
            if not prog_ok:
                conservation_failures.append(f"{oid}:{track_label}:program_envelope")
            if (
                plan_obj is not None
                and plan_obj.declared_scratch_allocated_bytes == 0
                and plan_obj.total_scratch_read_bytes == 0
                and plan_obj.total_scratch_write_bytes == 0
                and ws_chk > 0
            ):
                input_charged_as_scratch_violations.append(
                    f"{oid}:{track_label}:workspace_bytes({ws_chk})_nonzero_on_scratchless_plan"
                )

            ph_list = rec_chk.get("phase_breakdowns") or ()
            if not ph_list:
                conservation_failures.append(f"{oid}:{track_label}:empty_phases")
            sum_ph_hbm_r = 0
            sum_ph_hbm_w = 0
            sum_ph_l2 = 0
            sum_ph_sh = 0
            for ph_idx, ph_bd in enumerate(ph_list):
                phases_conservation_checked += 1
                ph_t = float(ph_bd.get("time_us", -1.0))
                ph_ur = int(ph_bd.get("useful_read_bytes", -1))
                ph_uw = int(ph_bd.get("useful_write_bytes", -1))
                ph_hr = int(ph_bd.get("hbm_read_bytes", -1))
                ph_hw = int(ph_bd.get("hbm_write_bytes", -1))
                ph_l2 = int(ph_bd.get("l2_bytes", -1))
                ph_sh = int(ph_bd.get("shared_bytes", -1))
                if (
                    not math.isfinite(ph_t)
                    or ph_t < 0.0
                    or ph_ur < 0
                    or ph_uw < 0
                    or ph_hr < 0
                    or ph_hw < 0
                    or ph_l2 < 0
                    or ph_sh < 0
                ):
                    conservation_failures.append(f"{oid}:{track_label}:phase[{ph_idx}]_negative")
                sum_ph_hbm_r += max(0, ph_hr)
                sum_ph_hbm_w += max(0, ph_hw)
                sum_ph_l2 += max(0, ph_l2)
                sum_ph_sh += max(0, ph_sh)

            if (
                abs(sum_ph_hbm_r - int(rs["hbm_read_bytes"])) > 1
                or abs(sum_ph_hbm_w - int(rs["hbm_write_bytes"])) > 1
                or abs(sum_ph_l2 - int(rs["l2_service_bytes"])) > 1
                or abs(sum_ph_sh - int(rs["shared_service_bytes"])) > 1
            ):
                conservation_failures.append(f"{oid}:{track_label}:phase_to_program_byte_sum_mismatch")

        # Strict lower-bound check on verified programs
        strict_lb = b_case.get("L_bound_strict_us")
        if verified and strict_lb is not None:
            strict_bound_applicable_count += 1
            if meas_body is not None and float(strict_lb) > float(meas_body) + 1e-6:
                strict_bound_violations.append(
                    {
                        "opaque_id": oid,
                        "cand_name": k_rec["cand_name"],
                        "L_bound_strict_us": float(strict_lb),
                        "measured_T_body_us": float(meas_body),
                    }
                )

        # Residency comparison across verified programs & launches
        per_k = k_rec.get("per_kernel") or []
        b_res_list = b_rec.get("residency_list") or []
        d_res_list = d_rec.get("residency_list") or []

        rt_b0 = per_k[0].get("runtime_occupancy_max_blocks_per_cu") if per_k else None
        blind_b0 = b_res_list[0].get("effective_blocks_per_cu") if b_res_list else None
        blind_alts0 = b_res_list[0].get("alternative_capacities", []) if b_res_list else []
        diag_b0 = d_res_list[0].get("effective_blocks_per_cu") if d_res_list else None
        v3_b0 = k_rec.get("v3_modeled_blocks_per_cu")

        if verified and per_k:
            km0 = per_k[0]
            has_mt0 = (km0.get("num_regs") is not None) or (km0.get("mt_regs") is not None)
            has_st0 = km0.get("st_regs") is not None
            has_sh0 = km0.get("shared_bytes") is not None
            if has_st0:
                primary_st_regs_observed_count += 1
            if has_mt0 and has_st0 and has_sh0:
                physical_occupancy_verified_count += 1
                if rt_b0 is not None and diag_b0 is not None and int(diag_b0) == int(rt_b0):
                    physical_occupancy_diag_exact_count += 1

        if verified and rt_b0 is not None and blind_b0 is not None and diag_b0 is not None:
            rt_i = int(rt_b0)
            bl_i = int(blind_b0)
            dg_i = int(diag_b0)
            res_primary_total += 1
            if bl_i == rt_i:
                res_primary_blind_exact += 1
            elif bl_i < rt_i:
                res_primary_blind_under += 1
            else:
                res_primary_blind_over += 1
            if abs(bl_i - rt_i) <= 1:
                res_primary_blind_within1 += 1
            if rt_i in [int(x) for x in blind_alts0]:
                res_primary_blind_in_alts += 1

            if dg_i == rt_i:
                res_primary_diag_exact += 1
            else:
                res_diag_mismatches.append(
                    {
                        "cand_name": k_rec["cand_name"],
                        "case_id": cid,
                        "threads_per_cta": per_k[0].get("threads_per_cta"),
                        "num_regs": per_k[0].get("num_regs"),
                        "mt_regs": per_k[0].get("mt_regs"),
                        "st_regs": per_k[0].get("st_regs"),
                        "shared_bytes": per_k[0].get("shared_bytes"),
                        "runtime_sdk_blocks_per_cu": rt_i,
                        "diagnostic_blocks_per_cu": dg_i,
                    }
                )
            if abs(dg_i - rt_i) <= 1:
                res_primary_diag_within1 += 1
            if v3_b0 is not None and int(v3_b0) == rt_i:
                res_primary_v3_exact += 1

        if verified:
            for k_idx, km in enumerate(per_k):
                has_mt_k = (km.get("num_regs") is not None) or (km.get("mt_regs") is not None)
                has_st_k = km.get("st_regs") is not None
                has_sh_k = km.get("shared_bytes") is not None
                if has_st_k:
                    all_launches_st_regs_observed_count += 1
                if has_mt_k and has_st_k and has_sh_k:
                    all_launches_physical_occupancy_verified_count += 1

                rt_bk = km.get("runtime_occupancy_max_blocks_per_cu")
                if rt_bk is None or k_idx >= len(b_res_list) or k_idx >= len(d_res_list):
                    continue
                res_all_launches_total += 1
                bl_k = int(b_res_list[k_idx]["effective_blocks_per_cu"])
                dg_k = int(d_res_list[k_idx]["effective_blocks_per_cu"])
                rt_k_i = int(rt_bk)
                if bl_k == rt_k_i:
                    res_all_launches_blind_exact += 1
                if abs(bl_k - rt_k_i) <= 1:
                    res_all_launches_blind_within1 += 1
                if dg_k == rt_k_i:
                    res_all_launches_diag_exact += 1
                if abs(dg_k - rt_k_i) <= 1:
                    res_all_launches_diag_within1 += 1

        any_kernel_res_diff = len(b_res_list) == len(d_res_list) and any(
            int(b_res_list[idx]["effective_blocks_per_cu"]) != int(d_res_list[idx]["effective_blocks_per_cu"])
            for idx in range(len(b_res_list))
        )

        row = {
            "opaque_id": oid,
            "case_id": cid,
            "cand_name": k_rec["cand_name"],
            "original_v3_rank": k_rec["original_v3_rank"],
            "executed": executed,
            "verified": verified,
            "mandatory_isa_passed": isa_ok,
            "n_kernels": int(k_rec["n_kernels"]),
            "execution_provenance": str(k_rec["execution_provenance"]),
            "launched_ctas": k_rec["launched_ctas"],
            "productive_ctas": k_rec["productive_ctas"],
            "measured_T_body_us": meas_body,
            "measured_T_full_us": meas_full,
            "blind_T_body_us": b_body,
            "blind_T_full_us": b_full,
            "blind_T_body_occupancy_sensitivity_interval_us": b_rec.get(
                "T_body_occupancy_sensitivity_interval_us"
            ),
            "blind_T_full_occupancy_sensitivity_interval_us": b_rec.get(
                "T_full_occupancy_sensitivity_interval_us"
            ),
            "blind_device_body_us": b_rec["device_body_us"],
            "blind_boundary_overhead_us": b_rec["boundary_overhead_us"],
            "blind_bottleneck": b_rec["dominant_bottleneck"],
            "blind_coverage_status": b_rec["coverage_status"],
            "blind_evidence_status": b_rec["evidence_status"],
            "diag_T_body_us": d_body,
            "diag_T_full_us": d_full,
            "diag_T_body_occupancy_sensitivity_interval_us": d_rec.get(
                "T_body_occupancy_sensitivity_interval_us"
            ),
            "diag_T_full_occupancy_sensitivity_interval_us": d_rec.get(
                "T_full_occupancy_sensitivity_interval_us"
            ),
            "diag_device_body_us": d_rec["device_body_us"],
            "diag_bottleneck": d_rec["dominant_bottleneck"],
            "diag_coverage_status": d_rec["coverage_status"],
            "diag_evidence_status": d_rec["evidence_status"],
            "any_kernel_residency_blind_vs_diag_diff": any_kernel_res_diff,
            "v3_pred_body_us": k_rec.get("v3_pred_body_us"),
            "v3_pred_full_us": k_rec.get("v3_pred_full_us"),
            "L_bound_strict_us": strict_lb,
            "L_ref_empirical_body_us": b_case.get("L_ref_empirical_body_us"),
            "runtime_k0_blocks_per_cu": rt_b0,
            "blind_k0_blocks_per_cu": blind_b0,
            "blind_k0_alt_blocks_per_cu": blind_alts0,
            "diag_k0_blocks_per_cu": diag_b0,
            "v3_k0_blocks_per_cu": v3_b0,
            "blind_ape_body_pct": (
                100.0 * abs(b_body - float(meas_body)) / float(meas_body)
                if (verified and meas_body)
                else None
            ),
            "diag_ape_body_pct": (
                100.0 * abs(d_body - float(meas_body)) / float(meas_body)
                if (verified and meas_body)
                else None
            ),
            "blind_ape_full_pct": (
                100.0 * abs(b_full - float(meas_full)) / float(meas_full)
                if (verified and meas_full)
                else None
            ),
            "diag_ape_full_pct": (
                100.0 * abs(d_full - float(meas_full)) / float(meas_full)
                if (verified and meas_full)
                else None
            ),
        }
        joined_rows.append(row)

    verified_138 = [r for r in joined_rows if r["verified"]]
    realization_136 = [r for r in verified_138 if r["mandatory_isa_passed"]]
    decl_only_ver = [r for r in verified_138 if r["execution_provenance"] == "declaration_only"]
    src_cond_ver = [r for r in verified_138 if r["execution_provenance"] == "source_conditioned"]
    one_k_ver = [r for r in verified_138 if r["n_kernels"] == 1]
    two_k_ver = [r for r in verified_138 if r["n_kernels"] == 2]

    strata_map = {
        "verified_138": verified_138,
        "realization_matched_136": realization_136,
        "declaration_only_verified": decl_only_ver,
        "source_conditioned_verified": src_cond_ver,
        "single_kernel_verified_76": one_k_ver,
        "two_kernel_verified_62": two_k_ver,
    }

    accuracy_by_stratum: Dict[str, Any] = {}
    for s_name, s_rows in strata_map.items():
        accuracy_by_stratum[s_name] = {
            "count": len(s_rows),
            "blind_T_body": _compute_error_summary(s_rows, "blind_T_body_us", "measured_T_body_us"),
            "blind_T_full": _compute_error_summary(s_rows, "blind_T_full_us", "measured_T_full_us"),
            "diagnostic_T_body": _compute_error_summary(s_rows, "diag_T_body_us", "measured_T_body_us"),
            "diagnostic_T_full": _compute_error_summary(s_rows, "diag_T_full_us", "measured_T_full_us"),
            "historical_v3_T_body": _compute_error_summary(s_rows, "v3_pred_body_us", "measured_T_body_us"),
            "historical_v3_T_full": _compute_error_summary(s_rows, "v3_pred_full_us", "measured_T_full_us"),
        }

    def _summarize_occ_intervals(rows: Sequence[Mapping[str, Any]], iv_key: str) -> Dict[str, int]:
        zero_w = 0
        nonzero_w = 0
        for r in rows:
            iv = r.get(iv_key)
            if isinstance(iv, (list, tuple)) and len(iv) == 2:
                if abs(float(iv[1]) - float(iv[0])) > 1e-9:
                    nonzero_w += 1
                else:
                    zero_w += 1
        return {
            "zero_width_count": zero_w,
            "nonzero_width_count": nonzero_w,
        }

    occupancy_sensitivity_summary = {
        "semantics": "occupancy_sensitivity_not_prediction_interval",
        "verified_programs": len(verified_138),
        "blind_T_body": _summarize_occ_intervals(
            verified_138, "blind_T_body_occupancy_sensitivity_interval_us"
        ),
        "blind_T_full": _summarize_occ_intervals(
            verified_138, "blind_T_full_occupancy_sensitivity_interval_us"
        ),
        "diagnostic_T_body": _summarize_occ_intervals(
            verified_138, "diag_T_body_occupancy_sensitivity_interval_us"
        ),
        "diagnostic_T_full": _summarize_occ_intervals(
            verified_138, "diag_T_full_occupancy_sensitivity_interval_us"
        ),
    }

    def _count_evidence_statuses(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, int]:
        counts = {
            "witnessed": 0,
            "validated": 0,
            "interpolated": 0,
            "extrapolated": 0,
            "unsupported": 0,
        }
        for r in rows:
            st = str(r.get(key, "extrapolated"))
            counts[st] = counts.get(st, 0) + 1
        return counts

    evidence_status_counts = {
        "verified_programs": len(verified_138),
        "blind": _count_evidence_statuses(verified_138, "blind_evidence_status"),
        "diagnostic": _count_evidence_statuses(verified_138, "diag_evidence_status"),
    }

    blind_vs_diagnostic_diff_summary = {
        "verified_total": len(verified_138),
        "verified_T_body_diff_count": sum(
            1 for r in verified_138 if abs(float(r["blind_T_body_us"]) - float(r["diag_T_body_us"])) > 1e-6
        ),
        "single_kernel_verified_total": len(one_k_ver),
        "single_kernel_T_body_diff_count": sum(
            1 for r in one_k_ver if abs(float(r["blind_T_body_us"]) - float(r["diag_T_body_us"])) > 1e-6
        ),
        "two_kernel_verified_total": len(two_k_ver),
        "two_kernel_T_body_diff_count": sum(
            1 for r in two_k_ver if abs(float(r["blind_T_body_us"]) - float(r["diag_T_body_us"])) > 1e-6
        ),
        "any_kernel_residency_diff_count": sum(
            1 for r in verified_138 if bool(r["any_kernel_residency_blind_vs_diag_diff"])
        ),
    }

    # Per-case accuracy & selection regret across 20 multi-choice cases
    # CRITICAL (Gate P2.7): Freeze blind & diagnostic selections BEFORE consulting `verified` outcomes!
    rows_by_case: Dict[str, List[Dict[str, Any]]] = {}
    rows_by_oid: Dict[str, Dict[str, Any]] = {}
    for r in joined_rows:
        rows_by_case.setdefault(str(r["case_id"]), []).append(r)
        rows_by_oid[str(r["opaque_id"])] = r

    per_case_summary: Dict[str, Any] = {}

    uncond_tracks: Dict[str, Dict[str, Any]] = {
        t_name: {
            "verified_regrets": [],
            "verified_pick_count": 0,
            "unverified_pick_count": 0,
            "unverified_picks": [],
        }
        for t_name in ("blind_T_body", "blind_T_full", "diagnostic_T_body", "diagnostic_T_full")
    }
    cond_blind_body_regrets_20: List[float] = []
    cond_blind_full_regrets_20: List[float] = []
    cond_diag_body_regrets_20: List[float] = []
    cond_diag_full_regrets_20: List[float] = []
    cond_v3_body_regrets_20: List[float] = []

    for cid, c_rows in sorted(rows_by_case.items()):
        b_case = blind_cases_map[cid]
        d_case = diag_cases_map[cid]

        # 1. Read frozen blind & diagnostic picks BEFORE consulting `verified`
        frozen_b_body_row = rows_by_oid[str(b_case["selected_plan_id_body"])]
        frozen_b_full_row = rows_by_oid[str(b_case["selected_plan_id_full"])]
        frozen_d_body_row = rows_by_oid[str(d_case["selected_plan_id_body"])]
        frozen_d_full_row = rows_by_oid[str(d_case["selected_plan_id_full"])]

        v_rows = [r for r in c_rows if r["verified"] and r["measured_T_body_us"] is not None]
        if not v_rows:
            per_case_summary[cid] = {
                "verified_candidates": 0,
                "total_candidates": len(c_rows),
                "is_multi_choice": False,
                "frozen_blind_selected_body": frozen_b_body_row["cand_name"],
                "frozen_blind_selected_body_verified": bool(frozen_b_body_row["verified"]),
                "frozen_diag_selected_body": frozen_d_body_row["cand_name"],
                "frozen_diag_selected_body_verified": bool(frozen_d_body_row["verified"]),
            }
            continue

        oracle_body = min(v_rows, key=lambda r: (float(r["measured_T_body_us"]), str(r["opaque_id"])))
        oracle_full = min(v_rows, key=lambda r: (float(r["measured_T_full_us"]), str(r["opaque_id"])))

        def _eval_uncond_pick(
            pick_row: Mapping[str, Any],
            oracle_row: Mapping[str, Any],
            meas_k: str,
            pred_k: str,
            track_k: Optional[str],
        ) -> Optional[float]:
            if bool(pick_row["verified"]) and pick_row.get(meas_k) is not None:
                reg = (
                    100.0
                    * (float(pick_row[meas_k]) - float(oracle_row[meas_k]))
                    / float(oracle_row[meas_k])
                )
                if track_k is not None:
                    uncond_tracks[track_k]["verified_pick_count"] += 1
                    uncond_tracks[track_k]["verified_regrets"].append(reg)
                return reg
            if track_k is not None:
                uncond_tracks[track_k]["unverified_pick_count"] += 1
                uncond_tracks[track_k]["unverified_picks"].append(
                    {
                        "case_id": cid,
                        "selected_opaque_id": pick_row["opaque_id"],
                        "selected_cand_name": pick_row["cand_name"],
                        "executed": bool(pick_row["executed"]),
                        "verified": bool(pick_row["verified"]),
                        "selected_pred_us": float(pick_row[pred_k]),
                    }
                )
            return None

        is_mc = len(v_rows) >= 2
        uncond_reg_b_body = _eval_uncond_pick(
            frozen_b_body_row,
            oracle_body,
            "measured_T_body_us",
            "blind_T_body_us",
            "blind_T_body" if is_mc else None,
        )
        uncond_reg_b_full = _eval_uncond_pick(
            frozen_b_full_row,
            oracle_full,
            "measured_T_full_us",
            "blind_T_full_us",
            "blind_T_full" if is_mc else None,
        )
        uncond_reg_d_body = _eval_uncond_pick(
            frozen_d_body_row,
            oracle_body,
            "measured_T_body_us",
            "diag_T_body_us",
            "diagnostic_T_body" if is_mc else None,
        )
        uncond_reg_d_full = _eval_uncond_pick(
            frozen_d_full_row,
            oracle_full,
            "measured_T_full_us",
            "diag_T_full_us",
            "diagnostic_T_full" if is_mc else None,
        )

        # 2. Secondary post-hoc conditional selection restricted to `verified` candidates
        cond_sel_blind_body = min(v_rows, key=lambda r: (float(r["blind_T_body_us"]), str(r["opaque_id"])))
        cond_sel_blind_full = min(v_rows, key=lambda r: (float(r["blind_T_full_us"]), str(r["opaque_id"])))
        cond_sel_diag_body = min(v_rows, key=lambda r: (float(r["diag_T_body_us"]), str(r["opaque_id"])))
        cond_sel_diag_full = min(v_rows, key=lambda r: (float(r["diag_T_full_us"]), str(r["opaque_id"])))
        cond_sel_v3_body = min(
            v_rows,
            key=lambda r: (
                float(r["v3_pred_body_us"]) if r["v3_pred_body_us"] is not None else float("inf"),
                int(r["original_v3_rank"]),
            ),
        )

        cond_reg_b_body = (
            100.0
            * (float(cond_sel_blind_body["measured_T_body_us"]) - float(oracle_body["measured_T_body_us"]))
            / float(oracle_body["measured_T_body_us"])
        )
        cond_reg_b_full = (
            100.0
            * (float(cond_sel_blind_full["measured_T_full_us"]) - float(oracle_full["measured_T_full_us"]))
            / float(oracle_full["measured_T_full_us"])
        )
        cond_reg_d_body = (
            100.0
            * (float(cond_sel_diag_body["measured_T_body_us"]) - float(oracle_body["measured_T_body_us"]))
            / float(oracle_body["measured_T_body_us"])
        )
        cond_reg_d_full = (
            100.0
            * (float(cond_sel_diag_full["measured_T_full_us"]) - float(oracle_full["measured_T_full_us"]))
            / float(oracle_full["measured_T_full_us"])
        )
        cond_reg_v3_body = (
            100.0
            * (float(cond_sel_v3_body["measured_T_body_us"]) - float(oracle_body["measured_T_body_us"]))
            / float(oracle_body["measured_T_body_us"])
        )

        if is_mc:
            cond_blind_body_regrets_20.append(cond_reg_b_body)
            cond_blind_full_regrets_20.append(cond_reg_b_full)
            cond_diag_body_regrets_20.append(cond_reg_d_body)
            cond_diag_full_regrets_20.append(cond_reg_d_full)
            cond_v3_body_regrets_20.append(cond_reg_v3_body)

        per_case_summary[cid] = {
            "verified_candidates": len(v_rows),
            "total_candidates": len(c_rows),
            "is_multi_choice": is_mc,
            "oracle_winner_body": oracle_body["cand_name"],
            "oracle_T_body_us": oracle_body["measured_T_body_us"],
            "frozen_blind_selected_body": frozen_b_body_row["cand_name"],
            "frozen_blind_selected_body_verified": bool(frozen_b_body_row["verified"]),
            "frozen_blind_selected_pred_T_body_us": frozen_b_body_row["blind_T_body_us"],
            "frozen_blind_selected_meas_T_body_us": frozen_b_body_row["measured_T_body_us"],
            "unconditional_blind_regret_body_pct": uncond_reg_b_body,
            "unconditional_blind_regret_full_pct": uncond_reg_b_full,
            "frozen_diag_selected_body": frozen_d_body_row["cand_name"],
            "frozen_diag_selected_body_verified": bool(frozen_d_body_row["verified"]),
            "unconditional_diag_regret_body_pct": uncond_reg_d_body,
            "unconditional_diag_regret_full_pct": uncond_reg_d_full,
            "conditional_verified_blind_selected_body": cond_sel_blind_body["cand_name"],
            "conditional_verified_blind_regret_body_pct": cond_reg_b_body,
            "conditional_verified_blind_regret_full_pct": cond_reg_b_full,
            "conditional_verified_diag_selected_body": cond_sel_diag_body["cand_name"],
            "conditional_verified_diag_regret_body_pct": cond_reg_d_body,
            "conditional_verified_diag_regret_full_pct": cond_reg_d_full,
            "historical_v3_conditional_selected_body": cond_sel_v3_body["cand_name"],
            "historical_v3_conditional_regret_body_pct": cond_reg_v3_body,
            "blind_T_body_ape": _compute_error_summary(v_rows, "blind_T_body_us", "measured_T_body_us"),
            "diag_T_body_ape": _compute_error_summary(v_rows, "diag_T_body_us", "measured_T_body_us"),
        }

    def _regret_stats(vals: Sequence[float]) -> Dict[str, Any]:
        return {
            "cases": len(vals),
            "median_regret_pct": _quantile(vals, 0.50),
            "p90_regret_pct": _quantile(vals, 0.90),
            "mean_regret_pct": (sum(vals) / float(len(vals))) if vals else None,
            "max_regret_pct": max(vals) if vals else None,
            "zero_regret_exact_winner_count": sum(1 for v in vals if v <= 1e-9),
            "le_5pct_count": sum(1 for v in vals if v <= 5.0),
            "le_10pct_count": sum(1 for v in vals if v <= 10.0),
        }

    multi_choice_count = len(cond_blind_body_regrets_20)
    unconditional_frozen_selection = {
        t_name: {
            "multi_choice_cases": multi_choice_count,
            "verified_pick_count": int(t_info["verified_pick_count"]),
            "unverified_pick_count": int(t_info["unverified_pick_count"]),
            "unverified_picks": list(t_info["unverified_picks"]),
            "regret_over_verified_picks": _regret_stats(t_info["verified_regrets"]),
        }
        for t_name, t_info in uncond_tracks.items()
    }
    conditional_verified_pool_selection = {
        "qualification": "secondary_post_hoc_restricted_to_verified_candidates",
        "blind_T_body": _regret_stats(cond_blind_body_regrets_20),
        "blind_T_full": _regret_stats(cond_blind_full_regrets_20),
        "diagnostic_T_body": _regret_stats(cond_diag_body_regrets_20),
        "diagnostic_T_full": _regret_stats(cond_diag_full_regrets_20),
        "historical_v3_T_body": _regret_stats(cond_v3_body_regrets_20),
    }

    selection_summary = {
        "multi_choice_cases_count": multi_choice_count,
        "unconditional_frozen_selection": unconditional_frozen_selection,
        "conditional_verified_pool_selection": conditional_verified_pool_selection,
    }

    # -------------------------------------------------------------------------
    # Evaluate ALL 7 Mandatory Targeted Regressions
    # -------------------------------------------------------------------------
    def _find_cand(case_id: str, sub: str) -> Dict[str, Any]:
        for r in rows_by_case[case_id]:
            if sub in str(r["cand_name"]):
                return r
        raise KeyError(f"Candidate {sub!r} not found in {case_id!r}")

    # 1. M=1 VFMA GEMV (`w3_gemm_fp16_1x6144x4096`)
    gemv_c0 = _find_cand("w3_gemm_fp16_1x6144x4096", "cand0_k0_64")
    gemv_c2 = _find_cand("w3_gemm_fp16_1x6144x4096", "cand2_k0_349")
    gemv_case = per_case_summary["w3_gemm_fp16_1x6144x4096"]
    gemv_blind_dir_ok = float(gemv_c0["blind_T_body_us"]) > float(gemv_c2["blind_T_body_us"])
    gemv_diag_dir_ok = float(gemv_c0["diag_T_body_us"]) > float(gemv_c2["diag_T_body_us"])
    gemv_uncond_reg = gemv_case["unconditional_blind_regret_body_pct"]
    tr_m1_gemv = {
        "case_id": "w3_gemm_fp16_1x6144x4096",
        "cand0_split16_t128": {
            "measured_T_body_us": gemv_c0["measured_T_body_us"],
            "blind_T_body_us": gemv_c0["blind_T_body_us"],
            "diag_T_body_us": gemv_c0["diag_T_body_us"],
            "v3_pred_body_us": gemv_c0["v3_pred_body_us"],
        },
        "cand2_split8_t256": {
            "measured_T_body_us": gemv_c2["measured_T_body_us"],
            "blind_T_body_us": gemv_c2["blind_T_body_us"],
            "diag_T_body_us": gemv_c2["diag_T_body_us"],
            "v3_pred_body_us": gemv_c2["v3_pred_body_us"],
        },
        "measured_ratio_c0_over_c2": float(gemv_c0["measured_T_body_us"]) / float(gemv_c2["measured_T_body_us"]),
        "blind_pred_ratio_c0_over_c2": float(gemv_c0["blind_T_body_us"]) / float(gemv_c2["blind_T_body_us"]),
        "diag_pred_ratio_c0_over_c2": float(gemv_c0["diag_T_body_us"]) / float(gemv_c2["diag_T_body_us"]),
        "blind_direction_recovered": gemv_blind_dir_ok,
        "diag_direction_recovered": gemv_diag_dir_ok,
        "frozen_blind_winner_verified": gemv_case["frozen_blind_selected_body_verified"],
        "unconditional_blind_winner_regret_pct": gemv_uncond_reg,
        "conditional_blind_winner_regret_pct": gemv_case["conditional_verified_blind_regret_body_pct"],
        "unconditional_diag_winner_regret_pct": gemv_case["unconditional_diag_regret_body_pct"],
        "passed": bool(
            gemv_blind_dir_ok
            and gemv_uncond_reg is not None
            and float(gemv_uncond_reg) <= 10.0
        ),
    }

    # 2. GQA 8:1 (`w4_gqa_8to1_kv3072_bf16`) — all 6 pairwise orderings & winner regret
    gqa_ver = sorted(
        [r for r in rows_by_case["w4_gqa_8to1_kv3072_bf16"] if r["verified"]],
        key=lambda r: float(r["measured_T_body_us"]),
    )
    gqa_pairs_blind_ok = 0
    gqa_pairs_diag_ok = 0
    gqa_pairs_total = 0
    gqa_pair_details: List[Dict[str, Any]] = []
    for i in range(len(gqa_ver)):
        for j in range(i + 1, len(gqa_ver)):
            ri, rj = gqa_ver[i], gqa_ver[j]
            gqa_pairs_total += 1
            b_ok = float(ri["blind_T_body_us"]) < float(rj["blind_T_body_us"])
            d_ok = float(ri["diag_T_body_us"]) < float(rj["diag_T_body_us"])
            if b_ok:
                gqa_pairs_blind_ok += 1
            if d_ok:
                gqa_pairs_diag_ok += 1
            gqa_pair_details.append(
                {
                    "faster_measured": ri["cand_name"],
                    "slower_measured": rj["cand_name"],
                    "meas_us": [ri["measured_T_body_us"], rj["measured_T_body_us"]],
                    "blind_us": [ri["blind_T_body_us"], rj["blind_T_body_us"]],
                    "diag_us": [ri["diag_T_body_us"], rj["diag_T_body_us"]],
                    "blind_order_correct": b_ok,
                    "diag_order_correct": d_ok,
                }
            )
    gqa_case = per_case_summary["w4_gqa_8to1_kv3072_bf16"]
    gqa_uncond_reg = gqa_case["unconditional_blind_regret_body_pct"]
    tr_gqa_8to1 = {
        "case_id": "w4_gqa_8to1_kv3072_bf16",
        "verified_candidates": [
            {
                "cand_name": r["cand_name"],
                "measured_T_body_us": r["measured_T_body_us"],
                "blind_T_body_us": r["blind_T_body_us"],
                "diag_T_body_us": r["diag_T_body_us"],
                "measured_T_full_us": r["measured_T_full_us"],
                "blind_T_full_us": r["blind_T_full_us"],
                "diag_T_full_us": r["diag_T_full_us"],
            }
            for r in gqa_ver
        ],
        "pairwise_total": gqa_pairs_total,
        "blind_pairwise_correct": gqa_pairs_blind_ok,
        "diag_pairwise_correct": gqa_pairs_diag_ok,
        "pairwise_details": gqa_pair_details,
        "frozen_blind_winner_verified": gqa_case["frozen_blind_selected_body_verified"],
        "unconditional_blind_winner_regret_pct": gqa_uncond_reg,
        "conditional_blind_winner_regret_pct": gqa_case["conditional_verified_blind_regret_body_pct"],
        "unconditional_diag_winner_regret_pct": gqa_case["unconditional_diag_regret_body_pct"],
        "passed": bool(
            gqa_pairs_total == 6
            and gqa_pairs_blind_ok == 6
            and gqa_uncond_reg is not None
            and float(gqa_uncond_reg) <= 10.0
        ),
    }

    # 3. GQA split-8 (`w4_gqa_8to1_kv3072_bf16` `cand3_k0_8`) — geometry + explicit scratch & LSE metadata
    gqa_s8 = _find_cand("w4_gqa_8to1_kv3072_bf16", "cand3_k0_8")
    gqa_s8_b_prog = blind_progs[gqa_s8["opaque_id"]]
    gqa_s8_plan = plans_by_oid[gqa_s8["opaque_id"]]
    gqa_prod_alloc_map: Dict[str, int] = {}
    gqa_cons_alloc_map: Dict[str, int] = {}
    gqa_prod_lse_bytes = 0
    gqa_cons_lse_bytes = 0
    for ph0 in gqa_s8_plan.kernels[0].all_phases:
        for acc0 in ph0.memory_accesses:
            if acc0.access_role in {"scratch", "metadata"} and acc0.direction == "write":
                gqa_prod_alloc_map[acc0.allocation_id] = max(
                    gqa_prod_alloc_map.get(acc0.allocation_id, 0),
                    acc0.allocated_bytes,
                )
                if acc0.access_role == "metadata":
                    gqa_prod_lse_bytes += acc0.unique_bytes
    if gqa_s8_plan.num_kernels >= 2:
        for ph1 in gqa_s8_plan.kernels[1].all_phases:
            for acc1 in ph1.memory_accesses:
                if acc1.access_role in {"scratch", "metadata"} and acc1.direction == "read":
                    gqa_cons_alloc_map[acc1.allocation_id] = max(
                        gqa_cons_alloc_map.get(acc1.allocation_id, 0),
                        acc1.allocated_bytes,
                    )
                    if acc1.access_role == "metadata":
                        gqa_cons_lse_bytes = max(gqa_cons_lse_bytes, acc1.unique_bytes)
    gqa_prod_scratch_alloc = sum(gqa_prod_alloc_map.values())
    gqa_cons_scratch_alloc = sum(gqa_cons_alloc_map.values())
    gqa_decl_scratch_alloc = gqa_s8_plan.declared_scratch_allocated_bytes
    gqa_modeled_ws = int(gqa_s8_b_prog["workspace_bytes"])
    gqa_modeled_hbm_w = int(gqa_s8_b_prog["resource_summary"]["hbm_write_bytes"])
    gqa_modeled_hbm_r = int(gqa_s8_b_prog["resource_summary"]["hbm_read_bytes"])

    tr_gqa_split8 = {
        "cand_name": gqa_s8["cand_name"],
        "n_kernels": gqa_s8["n_kernels"],
        "launched_ctas": gqa_s8["launched_ctas"],
        "productive_ctas": gqa_s8["productive_ctas"],
        "declared_scratch_allocated_bytes": gqa_decl_scratch_alloc,
        "producer_scratch_allocated_bytes": gqa_prod_scratch_alloc,
        "consumer_scratch_allocated_bytes": gqa_cons_scratch_alloc,
        "producer_lse_metadata_unique_bytes": gqa_prod_lse_bytes,
        "consumer_lse_metadata_unique_bytes": gqa_cons_lse_bytes,
        "modeled_workspace_bytes": gqa_modeled_ws,
        "modeled_hbm_write_bytes": gqa_modeled_hbm_w,
        "modeled_hbm_read_bytes": gqa_modeled_hbm_r,
        "measured_T_body_us": gqa_s8["measured_T_body_us"],
        "blind_T_body_us": gqa_s8["blind_T_body_us"],
        "diag_T_body_us": gqa_s8["diag_T_body_us"],
        "kernel_stream_us": [ks["kernel_stream_us"] for ks in gqa_s8_b_prog["kernel_schedules"]],
        "passed": bool(
            gqa_s8["n_kernels"] == 2
            and gqa_s8["launched_ctas"] == [1024, 128]
            and gqa_s8["productive_ctas"] == [512, 128]
            and gqa_decl_scratch_alloc >= 17_039_360
            and gqa_prod_scratch_alloc >= 17_039_360
            and gqa_cons_scratch_alloc >= 17_039_360
            and gqa_prod_lse_bytes > 0
            and gqa_cons_lse_bytes > 0
            and gqa_modeled_ws >= 17_039_360
            and gqa_modeled_hbm_w >= 17_039_360
            and gqa_modeled_hbm_r >= 17_039_360
        ),
    }

    # 4. AdaLN & Gated-RMS (`w4_dit_adaln_gelu_res_bf16` & `w4_gated_residual_rmsnorm_bf16`)
    adaln_rows = [r for r in rows_by_case["w4_dit_adaln_gelu_res_bf16"] if r["verified"]]
    grms_rows = [r for r in rows_by_case["w4_gated_residual_rmsnorm_bf16"] if r["verified"]]
    adaln_grms_combined = adaln_rows + grms_rows
    adaln_blind_st = _compute_error_summary(adaln_rows, "blind_T_body_us", "measured_T_body_us")
    adaln_diag_st = _compute_error_summary(adaln_rows, "diag_T_body_us", "measured_T_body_us")
    grms_blind_st = _compute_error_summary(grms_rows, "blind_T_body_us", "measured_T_body_us")
    grms_diag_st = _compute_error_summary(grms_rows, "diag_T_body_us", "measured_T_body_us")
    comb_blind_st = _compute_error_summary(adaln_grms_combined, "blind_T_body_us", "measured_T_body_us")
    comb_diag_st = _compute_error_summary(adaln_grms_combined, "diag_T_body_us", "measured_T_body_us")
    tr_adaln_grms = {
        "adaln_blind_median_ape_pct": adaln_blind_st["median_ape_pct"],
        "adaln_diag_median_ape_pct": adaln_diag_st["median_ape_pct"],
        "gated_rms_blind_median_ape_pct": grms_blind_st["median_ape_pct"],
        "gated_rms_diag_median_ape_pct": grms_diag_st["median_ape_pct"],
        "combined_family_blind_median_ape_pct": comb_blind_st["median_ape_pct"],
        "combined_family_diag_median_ape_pct": comb_diag_st["median_ape_pct"],
        "passed": bool(
            float(adaln_blind_st["median_ape_pct"]) <= 15.0
            and float(grms_blind_st["median_ape_pct"]) <= 15.0
            and float(comb_blind_st["median_ape_pct"]) <= 15.0
        ),
    }

    # 5. Weighted Gather+LN (`w4_weighted_gather_layernorm_bf16`)
    wg_rows = [r for r in rows_by_case["w4_weighted_gather_layernorm_bf16"] if r["verified"]]
    wg_case = per_case_summary["w4_weighted_gather_layernorm_bf16"]
    wg_blind_st = _compute_error_summary(wg_rows, "blind_T_body_us", "measured_T_body_us")
    wg_diag_st = _compute_error_summary(wg_rows, "diag_T_body_us", "measured_T_body_us")
    wg_patho = sorted(
        [r for r in wg_rows if any(tag in str(r["cand_name"]) for tag in ("cand5", "cand6", "cand7", "cand8"))],
        key=lambda r: str(r["cand_name"]),
    )
    patho_all_ms = len(wg_patho) == 4 and all(float(r["blind_T_body_us"]) >= 1000.0 for r in wg_patho)
    wg_uncond_reg = wg_case["unconditional_blind_regret_body_pct"]
    tr_weighted_gather = {
        "oracle_winner": wg_case["oracle_winner_body"],
        "frozen_blind_selected_winner": wg_case["frozen_blind_selected_body"],
        "frozen_blind_selected_verified": wg_case["frozen_blind_selected_body_verified"],
        "frozen_diag_selected_winner": wg_case["frozen_diag_selected_body"],
        "unconditional_blind_winner_regret_pct": wg_uncond_reg,
        "conditional_blind_winner_regret_pct": wg_case["conditional_verified_blind_regret_body_pct"],
        "unconditional_diag_winner_regret_pct": wg_case["unconditional_diag_regret_body_pct"],
        "family_blind_median_ape_pct": wg_blind_st["median_ape_pct"],
        "family_diag_median_ape_pct": wg_diag_st["median_ape_pct"],
        "candidates": [
            {
                "cand_name": r["cand_name"],
                "measured_T_body_us": r["measured_T_body_us"],
                "blind_T_body_us": r["blind_T_body_us"],
                "diag_T_body_us": r["diag_T_body_us"],
                "blind_ape_body_pct": r["blind_ape_body_pct"],
            }
            for r in sorted(wg_rows, key=lambda x: int(x["original_v3_rank"]))
        ],
        "pathological_split_candidates_all_millisecond": patho_all_ms,
        "passed": bool(
            wg_uncond_reg is not None
            and float(wg_uncond_reg) == 0.0
            and float(wg_blind_st["median_ape_pct"]) <= 15.0
            and patho_all_ms
        ),
    }

    # 6. Residency (Blind vs Diagnostic — explicitly separating physical silicon occupancy vs SDK occupancy API)
    sdk_diag_exact_pct = 100.0 * res_primary_diag_exact / max(1, res_primary_total)
    sdk_blind_exact_pct = 100.0 * res_primary_blind_exact / max(1, res_primary_total)
    sdk_v3_exact_pct = 100.0 * res_primary_v3_exact / max(1, res_primary_total)
    sdk_occupancy_agreement = {
        "sdk_diagnostic_exact_count": res_primary_diag_exact,
        "sdk_diagnostic_exact_pct": sdk_diag_exact_pct,
        "sdk_diagnostic_within_1_block_count": res_primary_diag_within1,
        "sdk_diagnostic_within_1_block_pct": 100.0 * res_primary_diag_within1 / max(1, res_primary_total),
        "sdk_blind_exact_count": res_primary_blind_exact,
        "sdk_blind_exact_pct": sdk_blind_exact_pct,
        "sdk_blind_within_1_block_count": res_primary_blind_within1,
        "sdk_blind_within_1_block_pct": 100.0 * res_primary_blind_within1 / max(1, res_primary_total),
        "sdk_blind_alternatives_contain_sdk_count": res_primary_blind_in_alts,
        "sdk_blind_alternatives_contain_sdk_pct": 100.0 * res_primary_blind_in_alts / max(1, res_primary_total),
        "legacy_v3_sdk_exact_count": res_primary_v3_exact,
        "legacy_v3_sdk_exact_pct": sdk_v3_exact_pct,
        "all_launches_count": res_all_launches_total,
        "all_launches_sdk_blind_exact_pct": 100.0 * res_all_launches_blind_exact / max(1, res_all_launches_total),
        "all_launches_sdk_blind_within_1_pct": 100.0 * res_all_launches_blind_within1 / max(1, res_all_launches_total),
        "all_launches_sdk_diagnostic_exact_pct": 100.0 * res_all_launches_diag_exact / max(1, res_all_launches_total),
        "all_launches_sdk_diagnostic_within_1_pct": 100.0 * res_all_launches_diag_within1 / max(1, res_all_launches_total),
    }
    tr_residency = {
        "comparison_basis": (
            f"sdk_occupancy_agreement (st_regs_observed={primary_st_regs_observed_count}/{res_primary_total})"
        ),
        "primary_kernel_verified_count": res_primary_total,
        "primary_st_regs_observed_count": primary_st_regs_observed_count,
        "all_verified_launches_count": res_all_launches_total,
        "all_launches_st_regs_observed_count": all_launches_st_regs_observed_count,
        "physical_occupancy_verified_count": physical_occupancy_verified_count,
        "all_launches_physical_occupancy_verified_count": all_launches_physical_occupancy_verified_count,
        "physical_occupancy_status": (
            "N/A (0/138 st_regs observed; scalar register usage censored in Partition W metadata)"
            if physical_occupancy_verified_count == 0
            else f"{physical_occupancy_diag_exact_count}/{physical_occupancy_verified_count} exact"
        ),
        "sdk_diagnostic_exact_pct": sdk_diag_exact_pct,
        "sdk_blind_exact_pct": sdk_blind_exact_pct,
        "legacy_v3_sdk_exact_pct": sdk_v3_exact_pct,
        "sdk_occupancy_agreement": sdk_occupancy_agreement,
        "blind_underestimate_vs_sdk_count": res_primary_blind_under,
        "blind_overestimate_vs_sdk_count": res_primary_blind_over,
        "diagnostic_remaining_sdk_mismatches": res_diag_mismatches,
        "passed": bool(
            res_primary_total == 138
            and sdk_diag_exact_pct >= 90.0
        ),
    }

    # 7. Partial writes & strided RoPE KV scatter
    partial_cliff = _evaluate_partial_write_alignment_cliff(hw)
    rope_case = per_case_summary["w4_strided_rope_kv_scatter_aligned"]
    rope_blind_med_ape = rope_case["blind_T_body_ape"]["median_ape_pct"]
    rope_uncond_reg = rope_case["unconditional_blind_regret_body_pct"]
    tr_partial_writes = {
        "synthetic_partial_write_cliff": partial_cliff,
        "strided_rope_kv_scatter_blind_median_ape_pct": rope_blind_med_ape,
        "strided_rope_kv_scatter_frozen_blind_verified": rope_case["frozen_blind_selected_body_verified"],
        "strided_rope_kv_scatter_unconditional_blind_regret_pct": rope_uncond_reg,
        "strided_rope_kv_scatter_conditional_blind_regret_pct": rope_case[
            "conditional_verified_blind_regret_body_pct"
        ],
        "passed": bool(
            partial_cliff["passed"]
            and rope_blind_med_ape is not None
            and float(rope_blind_med_ape) <= 15.0
            and rope_uncond_reg is not None
            and float(rope_uncond_reg) <= 10.0
        ),
    }

    targeted_regressions = {
        "1_m1_vfma_gemv": tr_m1_gemv,
        "2_gqa_8to1": tr_gqa_8to1,
        "3_gqa_split8_geometry": tr_gqa_split8,
        "4_adaln_and_gated_rms": tr_adaln_grms,
        "5_weighted_gather_layernorm": tr_weighted_gather,
        "6_residency_blind_vs_diagnostic": tr_residency,
        "7_partial_writes_alignment_cliff": tr_partial_writes,
    }

    # -------------------------------------------------------------------------
    # Gate P2.9: Explicit enumeration & diagnosis of EVERY >2x error program
    # -------------------------------------------------------------------------
    outliers_gt_2x: Dict[str, List[Dict[str, Any]]] = {
        "blind_T_body": [],
        "diagnostic_T_body": [],
        "blind_T_full": [],
        "diagnostic_T_full": [],
    }
    for r in verified_138:
        for label, pk, mk in (
            ("blind_T_body", "blind_T_body_us", "measured_T_body_us"),
            ("diagnostic_T_body", "diag_T_body_us", "measured_T_body_us"),
            ("blind_T_full", "blind_T_full_us", "measured_T_full_us"),
            ("diagnostic_T_full", "diag_T_full_us", "measured_T_full_us"),
        ):
            pv = float(r[pk])
            mv = float(r[mk])
            mult = max(pv / max(1e-12, mv), mv / max(1e-12, pv))
            if mult > 2.0:
                outliers_gt_2x[label].append(
                    {
                        "cand_name": r["cand_name"],
                        "case_id": r["case_id"],
                        "opaque_id": r["opaque_id"],
                        "execution_provenance": r["execution_provenance"],
                        "n_kernels": r["n_kernels"],
                        "predicted_us": pv,
                        "measured_us": mv,
                        "pred_over_meas": pv / mv,
                        "multiplicative_error": mult,
                        "ape_pct": 100.0 * abs(pv - mv) / mv,
                        "dominant_bottleneck": r["blind_bottleneck"] if "blind" in label else r["diag_bottleneck"],
                        "suspected_cause": _classify_outlier_cause(r, pv, mv),
                    }
                )

    # Reconcile tail-failure enumeration directly against verified_138 with 0 silent exclusions
    v138_stratum = accuracy_by_stratum["verified_138"]
    track_scored_counts = {
        tr_k: int(v138_stratum[tr_k]["count"])
        for tr_k in ("blind_T_body", "diagnostic_T_body", "blind_T_full", "diagnostic_T_full")
    }
    total_verified_scored = min(track_scored_counts.values())
    silent_exclusions_count = sum(max(0, len(verified_138) - cnt) for cnt in track_scored_counts.values())
    counts_reconciled = all(
        len(outliers_gt_2x[tr_k]) == int(v138_stratum[tr_k]["gt_2x_error_count"])
        for tr_k in ("blind_T_body", "diagnostic_T_body", "blind_T_full", "diagnostic_T_full")
    )
    missing_diagnoses_count = sum(
        1
        for tr_items in outliers_gt_2x.values()
        for item in tr_items
        if not str(item.get("suspected_cause", "")).strip()
        or not str(item.get("dominant_bottleneck", "")).strip()
        or not str(item.get("cand_name", "")).strip()
    )
    tail_audit_complete = (
        len(verified_138) == 138
        and total_verified_scored == 138
        and silent_exclusions_count == 0
        and missing_diagnoses_count == 0
        and counts_reconciled
    )
    zero_gt_2x_tails = (
        len(outliers_gt_2x["blind_T_body"]) == 0
        and len(outliers_gt_2x["diagnostic_T_body"]) == 0
    )

    # -------------------------------------------------------------------------
    # Evaluate ALL 10 Phase-2 Gates (P2.1 - P2.10)
    # -------------------------------------------------------------------------
    s_sum = scorer_key["summary"]
    arch_audit = _verify_op_sim_ast_and_frozen_v3_integrity()

    b138_body = accuracy_by_stratum["verified_138"]["blind_T_body"]
    d136_body = accuracy_by_stratum["realization_matched_136"]["diagnostic_T_body"]
    b_decl_body = accuracy_by_stratum["declaration_only_verified"]["blind_T_body"]
    b_src_body = accuracy_by_stratum["source_conditioned_verified"]["blind_T_body"]

    uncond_b_body = selection_summary["unconditional_frozen_selection"]["blind_T_body"]
    uncond_b_reg = uncond_b_body["regret_over_verified_picks"]
    cond_b_body = selection_summary["conditional_verified_pool_selection"]["blind_T_body"]

    if strict_bound_applicable_count == 0:
        strict_bound_status = "N/A (0 applicable strict certificates)"
    else:
        strict_bound_status = (
            f"{strict_bound_applicable_count - len(strict_bound_violations)}/"
            f"{strict_bound_applicable_count} applicable strict certificates satisfied"
        )

    gates = {
        "P2.1_corpus_accounting": {
            "passed": (
                len(joined_rows) == 154
                and len(verified_138) == 138
                and len(realization_136) == 136
                and int(s_sum["unexecuted_programs"]) == 9
                and int(s_sum["verification_failed_programs"]) == 7
            ),
            "threshold": "154 total, 138 verified, 136 realization-matched, 9 unexecuted, 7 verify-failed",
            "observed": {
                "total": len(joined_rows),
                "verified": len(verified_138),
                "realization_matched": len(realization_136),
                "unexecuted": s_sum["unexecuted_programs"],
                "verification_failed": s_sum["verification_failed_programs"],
            },
        },
        "P2.2_program_reconstruction": {
            "passed": (
                sum(int(r["n_kernels"]) for r in verified_138) == 200
                and len(one_k_ver) == 76
                and len(two_k_ver) == 62
                and (len(decl_only_ver) + len(src_cond_ver) == 138)
            ),
            "threshold": "All 200 verified launches represented with explicit declaration_only vs source_conditioned flags",
            "observed": {
                "verified_launches": sum(int(r["n_kernels"]) for r in verified_138),
                "single_kernel_verified": len(one_k_ver),
                "two_kernel_verified": len(two_k_ver),
                "declaration_only_verified": len(decl_only_ver),
                "source_conditioned_verified": len(src_cond_ver),
            },
        },
        "P2.3_leakage_isolation": {
            "passed": (
                bool(blind_ast_audit["blind_runner_ast_clean"])
                and len(manifest_leakage_violations) == 0
                and bool(blind_data["zero_leakage_audit_passed"])
                and not bool(blind_data["scorer_key_accessed"])
                and blind_data.get("blind_manifest_sha256") == actual_manifest_sha
                and diag_data.get("blind_manifest_sha256") == actual_manifest_sha
                and bool(blind_data["permutation_invariance_verified"])
                and int(blind_data["permutation_invariance_cases_checked"]) == 22
                and diag_data.get("pre_existing_frozen_blind_predictions_sha256") == actual_blind_sha
            ),
            "threshold": "AST-verified blind runner isolation, zero manifest leakage, matching blind_manifest_sha256, 22/22 permutation invariance, frozen SHA-256",
            "observed": {
                "blind_runner_ast_clean": blind_ast_audit["blind_runner_ast_clean"],
                "blind_runner_ast_violations": blind_ast_audit["blind_runner_ast_violations"],
                "manifest_leakage_violations_count": len(manifest_leakage_violations),
                "blind_manifest_sha256": actual_manifest_sha,
                "blind_predictions_sha256": actual_blind_sha,
                "diagnostic_pre_existing_blind_sha256_matches": (
                    diag_data.get("pre_existing_frozen_blind_predictions_sha256") == actual_blind_sha
                ),
                "permutation_invariance_cases_checked": blind_data["permutation_invariance_cases_checked"],
            },
        },
        "P2.4_physical_correctness": {
            "passed": (
                len(strict_bound_violations) == 0
                and len(conservation_failures) == 0
                and len(access_allocation_invariant_violations) == 0
                and len(input_charged_as_scratch_violations) == 0
            ),
            "threshold": (
                "0 strict-bound violations, 0 directional conservation failures, "
                "0 unique_bytes > allocated_bytes violations, and 0 input allocations charged as scratch"
            ),
            "observed": {
                "strict_bound_applicable_count": strict_bound_applicable_count,
                "strict_bound_status": strict_bound_status,
                "strict_bound_violations": len(strict_bound_violations),
                "conservation_failures": len(conservation_failures),
                "conservation_failure_details": conservation_failures[:20],
                "accesses_checked": total_accesses_checked,
                "access_allocation_invariant_violations": len(access_allocation_invariant_violations),
                "access_allocation_invariant_violation_details": access_allocation_invariant_violations[:20],
                "input_charged_as_scratch_violations": len(input_charged_as_scratch_violations),
                "input_charged_as_scratch_violation_details": input_charged_as_scratch_violations[:20],
                "program_tracks_checked": program_tracks_conservation_checked,
                "phases_checked": phases_conservation_checked,
            },
        },
        "P2.5_blind_accuracy": {
            "passed": (
                b138_body["median_ape_pct"] is not None
                and float(b138_body["median_ape_pct"]) <= 15.0
                and float(b138_body["p90_ape_pct"]) <= 30.0
            ),
            "threshold": "138-program blind T_body median APE <= 15%, p90 <= 30% (qualified by declaration_only coverage)",
            "observed": {
                "verified_138_median_ape_pct": b138_body["median_ape_pct"],
                "verified_138_p90_ape_pct": b138_body["p90_ape_pct"],
                "declaration_only_coverage_fraction": f"{len(decl_only_ver)}/138",
                "declaration_only_median_ape_pct": b_decl_body["median_ape_pct"],
                "declaration_only_p90_ape_pct": b_decl_body["p90_ape_pct"],
                "source_conditioned_coverage_fraction": f"{len(src_cond_ver)}/138",
                "source_conditioned_median_ape_pct": b_src_body["median_ape_pct"],
                "source_conditioned_p90_ape_pct": b_src_body["p90_ape_pct"],
                "qualification": "partial_declaration_coverage_explicitly_stratified",
            },
        },
        "P2.6_diagnostic_accuracy": {
            "passed": (
                d136_body["median_ape_pct"] is not None
                and float(d136_body["median_ape_pct"]) <= 10.0
                and float(d136_body["p90_ape_pct"]) <= 25.0
            ),
            "threshold": "136-program realization-matched diagnostic T_body median APE <= 10%, p90 <= 25%",
            "observed": {
                "realization_136_median_ape_pct": d136_body["median_ape_pct"],
                "realization_136_p90_ape_pct": d136_body["p90_ape_pct"],
                "primary_st_regs_observed_count": primary_st_regs_observed_count,
                "all_launches_st_regs_observed_count": all_launches_st_regs_observed_count,
                "physical_occupancy_verified_count": physical_occupancy_verified_count,
                "sdk_occupancy_agreement": {
                    "sdk_diagnostic_exact_pct": sdk_diag_exact_pct,
                    "sdk_blind_exact_pct": sdk_blind_exact_pct,
                },
            },
        },
        "P2.7_selection_quality": {
            "passed": (
                uncond_b_body["multi_choice_cases"] == 20
                and uncond_b_body["unverified_pick_count"] == 0
                and uncond_b_body["verified_pick_count"] == 20
                and uncond_b_reg["median_regret_pct"] is not None
                and float(uncond_b_reg["median_regret_pct"]) <= 5.0
                and float(uncond_b_reg["p90_regret_pct"]) <= 15.0
            ),
            "threshold": "20 multi-choice cases unconditional frozen blind selection: 0 unverified picks, median regret <= 5%, p90 <= 15%",
            "observed": {
                "unconditional_frozen_blind_T_body": uncond_b_body,
                "conditional_verified_pool_blind_T_body": cond_b_body,
            },
        },
        "P2.8_historical_failures": {
            "passed": all(bool(tr["passed"]) for tr in targeted_regressions.values()),
            "threshold": "All 7 mandatory targeted regressions passed",
            "observed": {k: bool(v["passed"]) for k, v in targeted_regressions.items()},
        },
        "P2.9_tail_failures": {
            "passed": bool(tail_audit_complete and zero_gt_2x_tails),
            "threshold": "0 silent exclusions, 100% >2x outliers diagnosed, AND 0 >2x T_body tail failures (blind & diagnostic)",
            "observed": {
                "audit_complete": tail_audit_complete,
                "zero_gt_2x_tails": zero_gt_2x_tails,
                "total_verified_scored": total_verified_scored,
                "silent_exclusions_count": silent_exclusions_count,
                "missing_diagnoses_count": missing_diagnoses_count,
                "missing_suspected_causes_count": missing_diagnoses_count,
                "counts_reconciled_with_strata": counts_reconciled,
                "blind_T_body_gt_2x_count": len(outliers_gt_2x["blind_T_body"]),
                "diagnostic_T_body_gt_2x_count": len(outliers_gt_2x["diagnostic_T_body"]),
                "blind_T_full_gt_2x_count": len(outliers_gt_2x["blind_T_full"]),
                "diagnostic_T_full_gt_2x_count": len(outliers_gt_2x["diagnostic_T_full"]),
            },
        },
        "P2.10_architecture": {
            "passed": arch_audit["passed"],
            "threshold": "Zero vendor tokens/imports in op_sim/, 154/154 frozen v3 .cu SHA-256 unchanged, CPU-only replay",
            "observed": arch_audit,
        },
    }

    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "report_kind": "partition_w_phase2_regression_scorecard",
        "hardware_profile_id": hw.profile_id,
        "blind_manifest_sha256": actual_manifest_sha,
        "frozen_blind_predictions_sha256": actual_blind_sha,
        "diagnostic_predictions_sha256": _sha256_file(diagnostic_predictions_path),
        "scorer_key_sha256": _sha256_file(scorer_key_path),
        "corpus_summary": s_sum,
        "gates": gates,
        "all_gates_passed": all(bool(g["passed"]) for g in gates.values()),
        "accuracy_by_stratum": accuracy_by_stratum,
        "occupancy_sensitivity_summary": occupancy_sensitivity_summary,
        "evidence_status_counts": evidence_status_counts,
        "blind_vs_diagnostic_diff_summary": blind_vs_diagnostic_diff_summary,
        "selection_summary": selection_summary,
        "targeted_regressions": targeted_regressions,
        "outliers_gt_2x": outliers_gt_2x,
        "per_case_summary": per_case_summary,
        "programs": joined_rows,
    }

    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    out_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_all_partition_w_regression(
    blind_manifest_path: Path = DEFAULT_BLIND_MANIFEST_PATH,
    scorer_key_path: Path = DEFAULT_SCORER_KEY_PATH,
    hw_profile_path: Path = DEFAULT_HW_PROFILE_PATH,
    out_dir: Path = DEFAULT_REGRESSION_DIR,
) -> Dict[str, Any]:
    """Run strictly ordered Blind -> Freeze -> Diagnostic -> Independent Scorer pipeline."""
    blind_out = out_dir / "partition_w_blind_predictions.json"
    diag_out = out_dir / "partition_w_diagnostic_predictions.json"
    report_out = out_dir / "partition_w_regression_report.json"

    _ = run_blind_predictions(
        blind_manifest_path=blind_manifest_path,
        hw_profile_path=hw_profile_path,
        out_path=blind_out,
        verify_permutation_invariance=True,
    )
    frozen_sha = _sha256_file(blind_out)

    _ = run_diagnostic_predictions(
        blind_manifest_path=blind_manifest_path,
        scorer_key_path=scorer_key_path,
        hw_profile_path=hw_profile_path,
        out_path=diag_out,
        frozen_blind_predictions_path=blind_out,
    )

    report = score_partition_w_regression(
        blind_predictions_path=blind_out,
        diagnostic_predictions_path=diag_out,
        scorer_key_path=scorer_key_path,
        hw_profile_path=hw_profile_path,
        out_report_path=report_out,
        blind_manifest_path=blind_manifest_path,
        expected_blind_sha256=frozen_sha,
    )
    return report


if __name__ == "__main__":
    rep = run_all_partition_w_regression()
    print("=== Phase 2 Partition W Regression Gates ===")
    for gk, gv in rep["gates"].items():
        status = "PASS" if gv["passed"] else "FAIL"
        print(f"  {gk:32s}: {status} | {gv['observed']}")
    print("\n=== Accuracy by Stratum (T_body & T_full) ===")
    for sk_name, sv_obj in rep["accuracy_by_stratum"].items():
        bb = sv_obj["blind_T_body"]
        db = sv_obj["diagnostic_T_body"]
        bf = sv_obj["blind_T_full"]
        df = sv_obj["diagnostic_T_full"]
        print(
            f"  {sk_name:28s} (n={sv_obj['count']:3d}): "
            f"Blind T_body med={bb['median_ape_pct']:.2f}% p90={bb['p90_ape_pct']:.2f}% (>2x={bb['gt_2x_error_count']}) | "
            f"Diag T_body med={db['median_ape_pct']:.2f}% p90={db['p90_ape_pct']:.2f}% (>2x={db['gt_2x_error_count']}) | "
            f"Blind T_full med={bf['median_ape_pct']:.2f}% p90={bf['p90_ape_pct']:.2f}% | "
            f"Diag T_full med={df['median_ape_pct']:.2f}% p90={df['p90_ape_pct']:.2f}%"
        )
    print("\n=== Blind vs Diagnostic Diff Summary ===")
    print(f"  {rep['blind_vs_diagnostic_diff_summary']}")
    print("\n=== Evidence Status Counts & Occupancy Sensitivity ===")
    print(f"  evidence_status_counts: {rep['evidence_status_counts']}")
    print(f"  occupancy_sensitivity:  {rep['occupancy_sensitivity_summary']}")
    print("\n=== Selection Quality (Unconditional Frozen vs Conditional Verified Pool) ===")
    print(f"  unconditional_frozen:      {rep['selection_summary']['unconditional_frozen_selection']}")
    print(f"  conditional_verified_pool: {rep['selection_summary']['conditional_verified_pool_selection']}")
    print("\n=== Targeted Regressions ===")
    for tk, tv in rep["targeted_regressions"].items():
        status = "PASS" if tv["passed"] else "FAIL"
        print(f"  {tk:36s}: {status}")
