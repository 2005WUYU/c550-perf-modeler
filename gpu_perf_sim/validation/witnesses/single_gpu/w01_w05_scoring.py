"""Scoring, statistics, and xcore1000 compiler metadata helpers for Wave 3C-1 (W01-W05)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

EXPECTED_FROZEN_SHA256 = "5e796500e49567a4112e974969a993a176f5b0e37372789110d9144e426440e5"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_predictions_sha256(frozen_path: Path) -> str:
    actual = sha256_file(frozen_path)
    if actual != EXPECTED_FROZEN_SHA256:
        raise RuntimeError(
            f"SEALED INTEGRITY VIOLATION: {frozen_path} SHA-256 is {actual}, "
            f"expected {EXPECTED_FROZEN_SHA256}!"
        )
    return actual


def percentile_linear(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_samples(samples: Sequence[float]) -> Dict[str, float]:
    vals = sorted(float(x) for x in samples)
    if not vals:
        return {"median": float("nan"), "mean": float("nan"), "iqr": float("nan"), "min": float("nan"), "max": float("nan")}
    med = percentile_linear(vals, 0.50)
    q25 = percentile_linear(vals, 0.25)
    q75 = percentile_linear(vals, 0.75)
    return {
        "median": med,
        "mean": sum(vals) / float(len(vals)),
        "iqr": q75 - q25,
        "p10": percentile_linear(vals, 0.10),
        "p90": percentile_linear(vals, 0.90),
        "min": vals[0],
        "max": vals[-1],
    }


def compute_ape_pct(pred_us: Optional[float], meas_us: Optional[float]) -> float:
    if pred_us is None or meas_us is None or not math.isfinite(pred_us) or not math.isfinite(meas_us) or meas_us <= 0.0:
        return float("inf")
    return 100.0 * abs(float(pred_us) - float(meas_us)) / float(meas_us)


def summarize_ape_list(apes: Sequence[float], total_denominator: int) -> Dict[str, Any]:
    """Summarize APE (%) keeping ALL `total_denominator` cases in the denominator (failed/inf stay at +inf!)."""
    padded = list(float(x) for x in apes)
    while len(padded) < total_denominator:
        padded.append(float("inf"))
    vals = sorted(padded)
    finite_vals = [x for x in vals if math.isfinite(x)]
    return {
        "denominator_count": total_denominator,
        "finite_scored_count": len(finite_vals),
        "non_finite_or_failed_count": total_denominator - len(finite_vals),
        "median_ape_pct": percentile_linear(vals, 0.50) if all(math.isfinite(x) for x in vals[: (len(vals) // 2) + 1]) else float("inf"),
        "p90_ape_pct": percentile_linear(vals, 0.90) if all(math.isfinite(x) for x in vals[: int(math.ceil((len(vals) - 1) * 0.90)) + 1]) else float("inf"),
        "mean_finite_ape_pct": (sum(finite_vals) / float(len(finite_vals))) if finite_vals else None,
        "max_ape_pct": vals[-1] if vals else None,
        "within_15pct_count": sum(1 for x in vals if x <= 15.0),
        "within_25pct_count": sum(1 for x in vals if x <= 25.0),
        "within_35pct_count": sum(1 for x in vals if x <= 35.0),
    }


def parse_asm_kernel_table(asm_paths: Sequence[Path]) -> Dict[str, Dict[str, Any]]:
    """Extract MT regs, ST regs, max_warps_per_peu, and instruction/spill counts from xcore1000 `.s`."""
    proj_src = Path(__file__).resolve().parents[3] / "src"
    import sys as _sys
    if str(proj_src) not in _sys.path:
        _sys.path.insert(0, str(proj_src))
    from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import parse_xcore1000_asm

    out: Dict[str, Dict[str, Any]] = {}
    for p in asm_paths:
        if not p.is_file():
            continue
        parsed = parse_xcore1000_asm(p.read_text(encoding="utf-8", errors="replace"))
        for sym, v in parsed.items():
            if not v.get("is_kernel"):
                continue
            ic = v.get("instruction_counts", {})
            out[sym] = {
                "symbol": sym,
                "is_kernel": True,
                "num_mt_regs": v.get("num_mt_regs"),
                "num_st_regs": v.get("num_st_regs"),
                "max_warps_per_peu": v.get("max_warps_per_peu"),
                "bsm_allocated_bytes": v.get("bsm_allocated_bytes"),
                "private_size": v.get("private_size"),
                "spill_ops": int(ic.get("spill_ops", 0)),
                "mma_ops": int(ic.get("mma", 0)),
                "ldg_b128_ops": int(ic.get("ldg_b128", 0)),
                "ldg_bsm_ops": int(ic.get("ldg_bsm", 0)),
                "fma_ops": int(ic.get("fma", 0)),
                "gvmcnt_ops": int(ic.get("gvmcnt", 0)),
                "total_instructions": int(ic.get("total_instructions", 0)),
            }
    return out


def score_w01_w05(
    frozen_payload: Mapping[str, Any],
    live_records_by_id: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Score ALL 60 W01-W05 conditions and ALL 22 W01-W05 intervention pairs with zero exclusions."""
    target_wids = ("W01", "W02", "W03", "W04", "W05")
    frozen_cases = [c for c in frozen_payload["cases"] if c["witness_id"] in target_wids]
    frozen_pairs = [p for p in frozen_payload["intervention_pairs"] if p["witness_id"] in target_wids]

    if len(frozen_cases) != 60:
        raise RuntimeError(f"Expected 60 frozen cases in W01-W05, found {len(frozen_cases)}")

    per_case_scores: List[Dict[str, Any]] = []

    # Buckets for pooled & per-witness metrics
    by_wid_cases: Dict[str, List[Dict[str, Any]]] = {w: [] for w in target_wids}

    for fc in frozen_cases:
        cid = str(fc["case_id"])
        wid = str(fc["witness_id"])
        mode = str(fc["witness_kind"]["execution_mode"])
        live = live_records_by_id.get(cid)

        verified = bool(live and live.get("verified", False))
        t_live_target_body = float(live["T_body_us"]) if (live and verified) else None
        t_live_target_full = float(live["T_full_us"]) if (live and verified) else None
        t_live_best_body = float(live["T_best_arm_body_us"]) if (live and verified) else None
        t_live_best_full = float(live["T_best_arm_full_us"]) if (live and verified) else None
        t_live_sel_body = float(live["T_model_selected_arm_body_us"]) if (live and verified) else None
        t_live_sel_full = float(live["T_model_selected_arm_full_us"]) if (live and verified) else None

        pred_att_body = float(fc["T_hw_attainable_body_us"])
        pred_att_full = float(fc["T_hw_attainable_full_us"])

        fs_pred = fc.get("fixed_schedule_prediction")
        pa_pred = fc.get("pinned_alternative_prediction")

        if mode == "fixed_schedule_arm" and fs_pred is not None:
            pred_target_body = float(fs_pred["T_body_us"])
            pred_target_full = float(fs_pred["T_full_us"])
            pred_target_plan = str(fs_pred["plan_id"])
            is_controlled_schedule = True
        elif mode == "pinned_alternative_arm" and pa_pred is not None:
            pred_target_body = float(pa_pred["predicted_body_us"])
            pred_target_full = float(pa_pred["predicted_full_us"])
            pred_target_plan = str(pa_pred["plan_id"])
            is_controlled_schedule = True
        else:
            pred_target_body = pred_att_body
            pred_target_full = pred_att_full
            pred_target_plan = str(fc["selected_plan_id"])
            is_controlled_schedule = False

        ape_matched_body = compute_ape_pct(pred_target_body, t_live_target_body)
        ape_matched_full = compute_ape_pct(pred_target_full, t_live_target_full)

        # Blind attainable comparison: live best attainable operator latency vs frozen T_hw_attainable
        ape_blind_best_body = compute_ape_pct(pred_att_body, t_live_best_body)
        ape_blind_best_full = compute_ape_pct(pred_att_full, t_live_best_full)

        # Blind model-selected comparison: live model-selected arm latency vs frozen T_hw_attainable
        ape_blind_sel_body = compute_ape_pct(pred_att_body, t_live_sel_body)
        ape_blind_sel_full = compute_ape_pct(pred_att_full, t_live_sel_full)

        regret_body_us = (
            max(0.0, t_live_sel_body - t_live_best_body)
            if (t_live_sel_body is not None and t_live_best_body is not None)
            else None
        )
        regret_body_pct = (
            100.0 * regret_body_us / t_live_best_body
            if (regret_body_us is not None and t_live_best_body and t_live_best_body > 0.0)
            else None
        )

        entry = {
            "witness_id": wid,
            "case_id": cid,
            "execution_mode": mode,
            "is_controlled_schedule": is_controlled_schedule,
            "verified": verified,
            "max_abs_err": live.get("max_abs_err") if live else None,
            "tolerance": live.get("tolerance") if live else None,
            "frozen_selected_plan_id": fc["selected_plan_id"],
            "frozen_target_plan_id": pred_target_plan,
            "frozen_T_hw_attainable_body_us": pred_att_body,
            "frozen_T_hw_attainable_full_us": pred_att_full,
            "frozen_target_body_us": pred_target_body,
            "frozen_target_full_us": pred_target_full,
            "live_target_arm_id": live.get("target_arm_id") if live else None,
            "live_target_body_us": t_live_target_body,
            "live_target_full_us": t_live_target_full,
            "live_best_arm_id": live.get("best_arm_id") if live else None,
            "live_best_body_us": t_live_best_body,
            "live_best_full_us": t_live_best_full,
            "live_model_selected_arm_id": live.get("model_selected_arm_id") if live else None,
            "live_model_selected_body_us": t_live_sel_body,
            "live_model_selected_full_us": t_live_sel_full,
            "num_candidate_arms_measured": int(live.get("num_candidate_arms", 1)) if live else 0,
            "selection_regret_body_us": regret_body_us,
            "selection_regret_body_pct": regret_body_pct,
            "ape_matched_target_body_pct": ape_matched_body,
            "ape_matched_target_full_pct": ape_matched_full,
            "ape_blind_best_vs_attainable_body_pct": ape_blind_best_body,
            "ape_blind_best_vs_attainable_full_pct": ape_blind_best_full,
            "ape_blind_selected_vs_attainable_body_pct": ape_blind_sel_body,
            "ape_blind_selected_vs_attainable_full_pct": ape_blind_sel_full,
            "T_vendor_optional_body_us": live.get("T_vendor_optional_body_us") if live else None,
            "T_vendor_optional_full_us": live.get("T_vendor_optional_full_us") if live else None,
        }
        per_case_scores.append(entry)
        by_wid_cases[wid].append(entry)

    score_by_cid = {e["case_id"]: e for e in per_case_scores}

    # Evaluate all 22 frozen intervention pairs in W01-W05
    scored_pairs: List[Dict[str, Any]] = []
    by_wid_pairs: Dict[str, List[Dict[str, Any]]] = {w: [] for w in target_wids}

    for fp in frozen_pairs:
        pid = str(fp["pair_id"])
        wid = str(fp["witness_id"])
        b_cid = str(fp["baseline_case_id"])
        i_cid = str(fp["intervention_case_id"])
        b_sc = score_by_cid[b_cid]
        i_sc = score_by_cid[i_cid]

        # Extract live values matching the pair's metric!
        if fp["metric"] in ("fixed_schedule_T_body_us", "selected_plan_alternative_T_body_us"):
            b_live = b_sc["live_target_body_us"]
            i_live = i_sc["live_target_body_us"]
        else:
            b_live = b_sc["live_model_selected_body_us"]
            i_live = i_sc["live_model_selected_body_us"]

        both_valid = (
            b_sc["verified"]
            and i_sc["verified"]
            and b_live is not None
            and i_live is not None
            and b_live > 0.0
            and i_live > 0.0
        )
        if both_valid:
            assert b_live is not None and i_live is not None
            live_dir = "decrease" if i_live < b_live else ("increase" if i_live > b_live else "equal")
            live_rel_delta_pct = 100.0 * abs(i_live - b_live) / b_live
            live_mult_effect_pct = 100.0 * (max(i_live / b_live, b_live / i_live) - 1.0)
            live_ratio = i_live / b_live
            live_speedup = b_live / i_live
            gt_10pct = live_rel_delta_pct > 10.0 or live_mult_effect_pct > 10.0
            dir_match = live_dir == str(fp["expected_direction"])
        else:
            live_dir = "invalid"
            live_rel_delta_pct = 0.0
            live_mult_effect_pct = 0.0
            live_ratio = None
            live_speedup = None
            gt_10pct = False
            dir_match = False

        p_entry = {
            "pair_id": pid,
            "witness_id": wid,
            "mechanism": fp["mechanism"],
            "metric": fp["metric"],
            "baseline_case_id": b_cid,
            "intervention_case_id": i_cid,
            "expected_direction": fp["expected_direction"],
            "frozen_baseline_us": fp["baseline_value_us"],
            "frozen_intervention_us": fp["intervention_value_us"],
            "frozen_effect_pct": fp["predicted_effect_pct"],
            "live_baseline_us": b_live,
            "live_intervention_us": i_live,
            "live_ratio_intervention_over_baseline": live_ratio,
            "live_speedup_baseline_over_intervention": live_speedup,
            "live_rel_delta_vs_base_pct": live_rel_delta_pct,
            "live_multiplicative_effect_pct": live_mult_effect_pct,
            "live_direction": live_dir,
            "live_effect_gt_10pct": gt_10pct,
            "direction_matched": dir_match,
            "direction_and_gt10pct_matched": bool(dir_match and gt_10pct),
        }
        scored_pairs.append(p_entry)
        by_wid_pairs[wid].append(p_entry)

    def summarize_group(cases_g: Sequence[Dict[str, Any]], pairs_g: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        n_all = len(cases_g)
        free_g = [c for c in cases_g if c["execution_mode"] == "free_strategy_selection"]
        ctrl_g = [c for c in cases_g if c["is_controlled_schedule"]]
        fixed_only_g = [c for c in cases_g if c["execution_mode"] == "fixed_schedule_arm"]
        pinned_only_g = [c for c in cases_g if c["execution_mode"] == "pinned_alternative_arm"]

        multi_arm_g = [
            c for c in cases_g
            if c["num_candidate_arms_measured"] >= 2 and c["selection_regret_body_pct"] is not None
        ]
        regrets_pct = sorted(float(c["selection_regret_body_pct"]) for c in multi_arm_g)
        regrets_us = sorted(float(c["selection_regret_body_us"]) for c in multi_arm_g)

        gt10_pairs = [p for p in pairs_g if p["live_effect_gt_10pct"]]

        return {
            "total_conditions": n_all,
            "verified_conditions": sum(1 for c in cases_g if c["verified"]),
            "free_strategy_conditions": len(free_g),
            "controlled_schedule_conditions": len(ctrl_g),
            "fixed_schedule_arm_conditions": len(fixed_only_g),
            "pinned_alternative_arm_conditions": len(pinned_only_g),
            # 1. Blind accuracy:
            #    - all_60_best_vs_T_hw_attainable (all 60 conditions in denominator!)
            #    - free_selection_best_vs_T_hw_attainable (all free-strategy conditions)
            #    - matched_target_all_conditions (all 60 conditions vs their pre-frozen target schedule/attainable)
            "blind_T_body": {
                "free_selection_best_vs_attainable": summarize_ape_list(
                    [c["ape_blind_best_vs_attainable_body_pct"] for c in free_g], len(free_g)
                ) if free_g else None,
                "free_selection_selected_vs_attainable": summarize_ape_list(
                    [c["ape_blind_selected_vs_attainable_body_pct"] for c in free_g], len(free_g)
                ) if free_g else None,
                "all_conditions_best_vs_attainable": summarize_ape_list(
                    [c["ape_blind_best_vs_attainable_body_pct"] for c in cases_g], n_all
                ),
                "all_conditions_matched_target": summarize_ape_list(
                    [c["ape_matched_target_body_pct"] for c in cases_g], n_all
                ),
            },
            "blind_T_full": {
                "free_selection_best_vs_attainable": summarize_ape_list(
                    [c["ape_blind_best_vs_attainable_full_pct"] for c in free_g], len(free_g)
                ) if free_g else None,
                "free_selection_selected_vs_attainable": summarize_ape_list(
                    [c["ape_blind_selected_vs_attainable_full_pct"] for c in free_g], len(free_g)
                ) if free_g else None,
                "all_conditions_best_vs_attainable": summarize_ape_list(
                    [c["ape_blind_best_vs_attainable_full_pct"] for c in cases_g], n_all
                ),
                "all_conditions_matched_target": summarize_ape_list(
                    [c["ape_matched_target_full_pct"] for c in cases_g], n_all
                ),
            },
            # 2. Fixed-schedule / pinned-alternative diagnostic accuracy
            "fixed_schedule_diagnostic_T_body": {
                "all_controlled_arms": summarize_ape_list(
                    [c["ape_matched_target_body_pct"] for c in ctrl_g], len(ctrl_g)
                ) if ctrl_g else None,
                "fixed_schedule_arms_only": summarize_ape_list(
                    [c["ape_matched_target_body_pct"] for c in fixed_only_g], len(fixed_only_g)
                ) if fixed_only_g else None,
                "pinned_alternative_arms_only": summarize_ape_list(
                    [c["ape_matched_target_body_pct"] for c in pinned_only_g], len(pinned_only_g)
                ) if pinned_only_g else None,
            },
            "fixed_schedule_diagnostic_T_full": {
                "all_controlled_arms": summarize_ape_list(
                    [c["ape_matched_target_full_pct"] for c in ctrl_g], len(ctrl_g)
                ) if ctrl_g else None,
                "fixed_schedule_arms_only": summarize_ape_list(
                    [c["ape_matched_target_full_pct"] for c in fixed_only_g], len(fixed_only_g)
                ) if fixed_only_g else None,
                "pinned_alternative_arms_only": summarize_ape_list(
                    [c["ape_matched_target_full_pct"] for c in pinned_only_g], len(pinned_only_g)
                ) if pinned_only_g else None,
            },
            # 3. Multi-arm selection regret
            "selection_regret": {
                "multi_arm_case_count": len(multi_arm_g),
                "median_regret_pct": percentile_linear(regrets_pct, 0.50) if regrets_pct else 0.0,
                "p90_regret_pct": percentile_linear(regrets_pct, 0.90) if regrets_pct else 0.0,
                "max_regret_pct": regrets_pct[-1] if regrets_pct else 0.0,
                "median_regret_us": percentile_linear(regrets_us, 0.50) if regrets_us else 0.0,
                "max_regret_us": regrets_us[-1] if regrets_us else 0.0,
                "zero_or_sub2pct_regret_count": sum(1 for r in regrets_pct if r <= 2.0),
            },
            # 4. Causal intervention direction accuracy
            "intervention_direction_accuracy": {
                "total_pairs": len(pairs_g),
                "all_pairs_direction_matched": sum(1 for p in pairs_g if p["direction_matched"]),
                "all_pairs_accuracy": (
                    sum(1 for p in pairs_g if p["direction_matched"]) / float(len(pairs_g))
                    if pairs_g
                    else None
                ),
                "pairs_with_live_effect_gt_10pct": len(gt10_pairs),
                "gt_10pct_direction_matched": sum(1 for p in gt10_pairs if p["direction_matched"]),
                "gt_10pct_direction_accuracy": (
                    sum(1 for p in gt10_pairs if p["direction_matched"]) / float(len(gt10_pairs))
                    if gt10_pairs
                    else None
                ),
                "pairs_direction_and_gt10pct_matched": sum(
                    1 for p in pairs_g if p["direction_and_gt10pct_matched"]
                ),
            },
        }

    per_witness = {w: summarize_group(by_wid_cases[w], by_wid_pairs[w]) for w in target_wids}
    pooled = summarize_group(per_case_scores, scored_pairs)

    return {
        "pooled_w01_w05": pooled,
        "per_witness": per_witness,
        "cases": per_case_scores,
        "intervention_pairs": scored_pairs,
    }
