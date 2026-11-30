#!/usr/bin/env python3
"""实卡 (.110) 评测结果与 C550 事前盲测仿真预测一键对标脚本。

用法示例：
  python3 scripts/compare_c550_serving_scenarios.py \
      --sim-json build/c550_realistic_serving_suite/simulation_predictions.json \
      --real-dir build/real_c550_results \
      --out-md build/c550_real_vs_sim_comparison.md \
      --out-json build/c550_real_vs_sim_comparison.json
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple


DEFAULT_SIM_JSON = (
    Path(__file__).resolve().parents[1]
    / "build/c550_realistic_serving_suite/simulation_predictions.json"
)

CORE_COMPARE_METRICS: Tuple[Tuple[str, str], ...] = (
    ("ttft_p50_ms", "TTFT P50 (ms)"),
    ("ttft_p90_ms", "TTFT P90 (ms)"),
    ("ttft_mean_ms", "TTFT Mean (ms)"),
    ("tpot_p50_ms", "TPOT P50 (ms)"),
    ("tpot_p90_ms", "TPOT P90 (ms)"),
    ("tpot_mean_ms", "TPOT Mean (ms)"),
    ("max_itl_ms", "Max ITL (ms)"),
    ("e2e_p50_ms", "E2E P50 (ms)"),
    ("e2e_p90_ms", "E2E P90 (ms)"),
    ("output_tok_per_s", "Out Throughput (tok/s)"),
    ("total_tok_per_s", "Total Throughput (tok/s)"),
)


def _signed_pct_err(pred: float, real: float) -> Optional[float]:
    if abs(real) < 1e-6:
        return None
    return round(100.0 * (float(pred) - float(real)) / float(real), 2)


def _abs_pct_err(pred: float, real: float) -> Optional[float]:
    s = _signed_pct_err(pred, real)
    return abs(s) if s is not None else None


def compare_simulation_vs_real(
    sim_doc: Mapping[str, Any],
    real_docs_by_case: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """将实卡 `*.real.json` 字典与 `simulation_predictions.json` 逐场景、逐分位数、逐请求对标。"""
    cases_index: Dict[str, Mapping[str, Any]] = {}
    if "cases_by_id" in sim_doc and isinstance(sim_doc["cases_by_id"], Mapping):
        for cid, cobj in sim_doc["cases_by_id"].items():
            cases_index[str(cid)] = cobj
    else:
        for sc in sim_doc.get("scenarios", ()):
            for cobj in sc.get("cases", ()):
                cases_index[str(cobj["case_id"])] = cobj

    predictor_keys = (
        ("ours_inproc", "Ours-InProc (LLMEngine)"),
        ("uni3sim_c500_naive_scaled_inproc", "Uni3Sim-C500*(1125/1371)"),
        ("uni3sim_hwspec_1371_inproc", "Uni3Sim-HWSpec(1371MHz)"),
        ("ours_server", "Ours-Server (HTTP)"),
    )

    matched_cases: List[Dict[str, Any]] = []
    unmatched_real: List[str] = []
    agg_apes: Dict[str, Dict[str, List[float]]] = {pk: {} for pk, _ in predictor_keys}

    for cid in sorted(real_docs_by_case):
        if cid not in cases_index:
            unmatched_real.append(cid)
            continue
        sim_case = cases_index[cid]
        real_case = real_docs_by_case[cid]
        real_sum = real_case["summary"]
        modes = sim_case["predictions"]

        metric_rows: List[Dict[str, Any]] = []
        for m_key, m_label in CORE_COMPARE_METRICS:
            r_val = float(real_sum.get(m_key, 0.0))
            row: Dict[str, Any] = {
                "metric": m_key,
                "label": m_label,
                "real": round(r_val, 2),
                "predictors": {},
            }
            for pk, _plabel in predictor_keys:
                if pk not in modes:
                    continue
                p_val = float(modes[pk].get(m_key, 0.0))
                s_err = _signed_pct_err(p_val, r_val)
                a_err = abs(s_err) if s_err is not None else None
                row["predictors"][pk] = {
                    "pred": round(p_val, 2),
                    "signed_err_pct": s_err,
                    "abs_err_pct": a_err,
                }
                if a_err is not None:
                    agg_apes[pk].setdefault(m_key, []).append(a_err)
            metric_rows.append(row)

        # 调度机制指标对标（步数、混批步、抢占次数）
        ours_sum = modes["ours_inproc"]
        mechanism_cmp = {
            "num_steps": {"sim_ours": int(ours_sum.get("num_steps", 0)), "real": int(real_sum.get("num_steps", 0))},
            "mixed_steps": {"sim_ours": int(ours_sum.get("mixed_steps", 0)), "real": int(real_sum.get("mixed_steps", 0))},
            "preemption_count": {
                "sim_ours": int(ours_sum.get("preemption_count", 0)),
                "real": int(real_sum.get("preemption_count", 0)),
            },
        }

        sim_sub = dict(ours_sum.get("subcohorts") or {})
        real_sub = dict(real_sum.get("subcohorts") or {})
        subcohort_cmp: Dict[str, Any] = {}
        for sk in sorted(set(sim_sub) & set(real_sub)):
            sv = float(sim_sub[sk])
            rv = float(real_sub[sk])
            subcohort_cmp[sk] = {
                "sim_ours": sv,
                "real": rv,
                "signed_err_pct": _signed_pct_err(sv, rv),
                "abs_err_pct": _abs_pct_err(sv, rv),
            }

        # 逐请求误差 (Request-level MAPE)
        sim_reqs = sim_case.get("ours_inproc_requests") or {}
        real_reqs = real_case.get("requests") or {}
        req_ttft_apes: List[float] = []
        req_tpot_apes: List[float] = []
        req_e2e_apes: List[float] = []
        per_req_diffs: List[Dict[str, Any]] = []
        for rid in sorted(set(sim_reqs) & set(real_reqs)):
            sr = sim_reqs[rid]
            rr = real_reqs[rid]
            t_ape = _abs_pct_err(float(sr["ttft_ms"]), float(rr["ttft_ms"]))
            d_ape = _abs_pct_err(float(sr["tpot_ms"]), float(rr["tpot_ms"]))
            e_ape = _abs_pct_err(float(sr["e2e_ms"]), float(rr["e2e_ms"]))
            if t_ape is not None:
                req_ttft_apes.append(t_ape)
            if d_ape is not None:
                req_tpot_apes.append(d_ape)
            if e_ape is not None:
                req_e2e_apes.append(e_ape)
            per_req_diffs.append(
                {
                    "request_id": rid,
                    "sim_ttft_ms": sr["ttft_ms"],
                    "real_ttft_ms": rr["ttft_ms"],
                    "ttft_abs_err_pct": t_ape,
                    "sim_tpot_ms": sr["tpot_ms"],
                    "real_tpot_ms": rr["tpot_ms"],
                    "tpot_abs_err_pct": d_ape,
                    "sim_e2e_ms": sr["e2e_ms"],
                    "real_e2e_ms": rr["e2e_ms"],
                    "e2e_abs_err_pct": e_ape,
                }
            )

        matched_cases.append(
            {
                "case_id": cid,
                "scenario_id": sim_case.get("scenario_id"),
                "title": sim_case.get("title", cid),
                "metrics": metric_rows,
                "mechanism_comparison": mechanism_cmp,
                "subcohort_comparison": subcohort_cmp,
                "request_level_ours_inproc": {
                    "matched_requests": len(per_req_diffs),
                    "ttft_mape_pct": round(sum(req_ttft_apes) / len(req_ttft_apes), 2) if req_ttft_apes else None,
                    "tpot_mape_pct": round(sum(req_tpot_apes) / len(req_tpot_apes), 2) if req_tpot_apes else None,
                    "e2e_mape_pct": round(sum(req_e2e_apes) / len(req_e2e_apes), 2) if req_e2e_apes else None,
                    "details": per_req_diffs,
                },
            }
        )

    leaderboard: Dict[str, Dict[str, Optional[float]]] = {}
    for pk, _plabel in predictor_keys:
        m_map: Dict[str, Optional[float]] = {}
        all_vals: List[float] = []
        for m_key, _mlabel in CORE_COMPARE_METRICS:
            vals = agg_apes[pk].get(m_key, [])
            m_map[m_key] = round(sum(vals) / len(vals), 2) if vals else None
            all_vals.extend(vals)
        m_map["overall_mape_pct"] = round(sum(all_vals) / len(all_vals), 2) if all_vals else None
        leaderboard[pk] = m_map

    return {
        "matched_case_count": len(matched_cases),
        "unmatched_real_cases": unmatched_real,
        "predictor_mape_leaderboard": leaderboard,
        "cases": matched_cases,
    }


def render_comparison_markdown(cmp_doc: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# 沐曦 C550 多场景真机实测 vs 事前零窥探仿真对标报告")
    lines.append("")
    lines.append(f"- 匹配评测用例数：**`{cmp_doc['matched_case_count']}`**")
    if cmp_doc.get("unmatched_real_cases"):
        lines.append(f"- 未匹配实测文件：`{cmp_doc['unmatched_real_cases']}`")
    lines.append("")

    lines.append("## 1. 跨场景总体平均绝对百分比误差 (MAPE) 汇总")
    lines.append("")
    lines.append("| 预测口径 | TTFT P50 MAPE | TTFT P90 MAPE | TPOT P50 MAPE | TPOT P90 MAPE | Max ITL MAPE | E2E P50 MAPE | Out tok/s MAPE | 全指标综合 MAPE |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lb = cmp_doc["predictor_mape_leaderboard"]
    display_names = [
        ("ours_inproc", "**Ours-InProc (LLMEngine 同口径)**"),
        ("uni3sim_c500_naive_scaled_inproc", "Uni3Sim-C500*(1125/1371)"),
        ("uni3sim_hwspec_1371_inproc", "Uni3Sim-HWSpec(1371MHz)"),
        ("ours_server", "Ours-Server (含 HTTP 渲染)"),
    ]

    def _fmt_pct(v: Optional[float]) -> str:
        return f"{v:.2f}%" if v is not None else "-"

    for pk, label in display_names:
        if pk not in lb:
            continue
        row = lb[pk]
        lines.append(
            f"| {label} | {_fmt_pct(row.get('ttft_p50_ms'))} | {_fmt_pct(row.get('ttft_p90_ms'))} | "
            f"{_fmt_pct(row.get('tpot_p50_ms'))} | {_fmt_pct(row.get('tpot_p90_ms'))} | "
            f"{_fmt_pct(row.get('max_itl_ms'))} | {_fmt_pct(row.get('e2e_p50_ms'))} | "
            f"{_fmt_pct(row.get('output_tok_per_s'))} | **{_fmt_pct(row.get('overall_mape_pct'))}** |"
        )
    lines.append("")

    lines.append("## 2. 逐场景分位数、吞吐与调度机制详细对标")
    lines.append("")
    for case in cmp_doc["cases"]:
        cid = case["case_id"]
        lines.append(f"### `{cid}` — {case.get('title', cid)}")
        lines.append("")
        mech = case["mechanism_comparison"]
        req_lv = case["request_level_ours_inproc"]
        lines.append(
            f"- **调度行为对标**：总步数 `Sim={mech['num_steps']['sim_ours']}` vs `Real={mech['num_steps']['real']}`；"
            f"混批步数 `Sim={mech['mixed_steps']['sim_ours']}` vs `Real={mech['mixed_steps']['real']}`；"
            f"抢占次数 `Sim={mech['preemption_count']['sim_ours']}` vs `Real={mech['preemption_count']['real']}`。"
        )
        if req_lv["matched_requests"] > 0:
            lines.append(
                f"- **逐请求粒度误差 (`n={req_lv['matched_requests']}`)**："
                f"`TTFT MAPE = {_fmt_pct(req_lv['ttft_mape_pct'])}`，"
                f"`TPOT MAPE = {_fmt_pct(req_lv['tpot_mape_pct'])}`，"
                f"`E2E MAPE = {_fmt_pct(req_lv['e2e_mape_pct'])}`。"
            )
        lines.append("")
        lines.append("| 指标 | 真机实测 (Real) | Ours-InProc (误差) | Uni3Sim-C500*频比 (误差) | Uni3Sim-HWSpec1371 (误差) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for m in case["metrics"]:
            preds = m["predictors"]

            def _cell(pkey: str) -> str:
                if pkey not in preds:
                    return "-"
                pv = preds[pkey]["pred"]
                se = preds[pkey]["signed_err_pct"]
                return f"{pv:.2f} ({se:+.1f}%)" if se is not None else f"{pv:.2f}"

            lines.append(
                f"| {m['label']} | **{m['real']:.2f}** | {_cell('ours_inproc')} | "
                f"{_cell('uni3sim_c500_naive_scaled_inproc')} | {_cell('uni3sim_hwspec_1371_inproc')} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def load_real_results_dir(real_dir: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if real_dir.is_file():
        doc = json.loads(real_dir.read_text(encoding="utf-8"))
        out[str(doc["case_id"])] = doc
        return out
    for p in sorted(real_dir.glob("*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and "case_id" in doc and "summary" in doc:
            out[str(doc["case_id"])] = doc
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-json", type=Path, default=DEFAULT_SIM_JSON, help="事前仿真预测 JSON 路径")
    parser.add_argument("--real-dir", type=Path, required=True, help="实卡跑回的 *.real.json 目录或单文件路径")
    parser.add_argument("--out-md", type=Path, default=None, help="可选输出对标 Markdown 路径")
    parser.add_argument("--out-json", type=Path, default=None, help="可选输出对标 JSON 路径")
    args = parser.parse_args()

    sim_doc = json.loads(args.sim_json.read_text(encoding="utf-8"))
    real_docs = load_real_results_dir(args.real_dir)
    if not real_docs:
        raise ValueError(f"No valid *.json real benchmark files found in {args.real_dir}")

    cmp_doc = compare_simulation_vs_real(sim_doc, real_docs)
    md_text = render_comparison_markdown(cmp_doc)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(cmp_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    else:
        print(md_text)


if __name__ == "__main__":
    main()
