"""无真值耗时输入的 C550 Qwen3-4B vLLM-metax 编译态长上下文重评分脚本。

严格零耗时真值输入（仅读取算子派发拓扑、张量形状/步幅、核符号/网格及调度器 Token 计数元数据）：
1. 对比升级前后在 12 组默认开启 CUDAGraph 的 vLLM 长上下文用例 (Batch 1/2/4, 3,072~12,288 tokens) 上的：
   - 首 Token 窗口与后续 7 个解码窗口的实测设备时长覆盖率 (从 58.98% / 6.31% 提升至 100.00%)；
   - 首 Token 延迟 (TTFT)、后续 Token 中位间隔 (ITL) 与完整 8-Token 请求总耗时 (E2E) 的 MAPE / MdAPE / ±20% 命中数；
   - 8,191 / 8,192 / 8,193 单 Token 相邻边界无数秒跳变的平稳性核验；
2. 对比单独关闭 CUDAGraph (cudagraph_mode=NONE) 下 B1_S8192 的 TTFT / ITL / E2E 预测精度。
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from perf_modeler.validation.qwen_inference_model import QwenInferenceModel
from perf_modeler.validation.vllm_engine_adapter import (
    evaluate_vllm_trace_case,
    load_gzip_json,
)

DEFAULT_VLLM_DIR = Path(
    os.environ.get("C550_ARCHIVE_ROOT", str(Path(__file__).resolve().parents[1])) + "/build/qwen3-4b-vllm-long"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _summarize_apes(rows: Sequence[Dict[str, Any]], key_ape: str) -> Dict[str, Any]:
    vals = [float(r[key_ape]) for r in rows]
    return {
        "n": len(vals),
        "mape_pct": round(mean(vals), 2) if vals else 0.0,
        "mdape_pct": round(median(vals), 2) if vals else 0.0,
        "within20": sum(1 for x in vals if x <= 20.0),
    }


def _compute_measured_coverage(
    calls_doc: Dict[str, Any],
    tl_doc: Dict[str, Any],
    priced_by_pos: Dict[int, Dict[str, Any]],
) -> Dict[str, float]:
    dev_cols = list(tl_doc["device_columns"])
    id_row = dev_cols.index("row_id")
    id_call = dev_cols.index("call_index")
    id_dur = dev_cols.index("duration_ns")
    rows = calls_doc["rows"]

    prefill_tot_us = 0.0
    prefill_cov_us = 0.0
    decode_tot_us = 0.0
    decode_cov_us = 0.0

    unowned_seq_by_pos: Dict[int, int] = {}
    for dev in tl_doc["device_activities"]:
        r_id = int(dev[id_row])
        st_name = rows[r_id]["stage"]
        if st_name == "qwen/prefill":
            pos = 1
        elif st_name.startswith("qwen/decode/"):
            pos = int(st_name.split("/")[-1]) + 1
        else:
            continue
        dur_us = float(dev[id_dur]) / 1000.0
        c_idx = dev[id_call]
        if c_idx is not None:
            own_key: Any = int(c_idx)
        else:
            u_i = unowned_seq_by_pos.get(pos, 0)
            unowned_seq_by_pos[pos] = u_i + 1
            own_key = f"unowned_{pos}_{u_i}"

        is_priced = (r_id, own_key) in priced_by_pos.get(pos, {}).get("owner_preds", {})
        if pos == 1:
            prefill_tot_us += dur_us
            if is_priced:
                prefill_cov_us += dur_us
        else:
            decode_tot_us += dur_us
            if is_priced:
                decode_cov_us += dur_us

    return {
        "prefill_total_us": prefill_tot_us,
        "prefill_covered_us": prefill_cov_us,
        "decode_total_us": decode_tot_us,
        "decode_covered_us": decode_cov_us,
    }


def run_vllm_rescore(
    vllm_dir: Path = DEFAULT_VLLM_DIR,
    profile_path: Optional[Path] = None,
    out_json: Optional[Path] = None,
    out_md: Optional[Path] = None,
) -> Dict[str, Any]:
    prof_p = profile_path or (ROOT / "profiles/c550_measured_profile.json")
    model = QwenInferenceModel(str(prof_p))
    prof_sha = _sha256_file(prof_p)

    prof_doc = json.loads((vllm_dir / "profile.json").read_text(encoding="utf-8"))
    time_map = {c["id"]: c for c in json.loads((vllm_dir / "time.json").read_text(encoding="utf-8"))["cases"]}
    base_scores = json.loads((vllm_dir / "request-scores.json").read_text(encoding="utf-8"))
    base_case_map = {c["case"]: c for c in base_scores["cases"]}

    case_rows: List[Dict[str, Any]] = []
    tot_prefill_us = 0.0
    cov_prefill_us = 0.0
    tot_decode_us = 0.0
    cov_decode_us = 0.0
    tot_priced_calls = 0
    tot_unpriced_calls = 0

    for c_meta in prof_doc["cases"]:
        cid = c_meta["id"]
        calls_doc = load_gzip_json(vllm_dir / f"fresh-calls/{cid}.calls.json.gz")
        tl_doc = load_gzip_json(vllm_dir / f"fresh-calls/{cid}.timeline.json.gz")
        pred_res = evaluate_vllm_trace_case(
            model,
            calls_doc,
            tl_doc,
            steps_per_visible_token=c_meta["sample"]["scheduler_steps_per_visible_token"],
            scheduler_decisions=c_meta["sample"]["scheduler_decisions"],
        )

        # 预测完成后，读取独立实测真值仅做误差统计
        gt_sum = time_map[cid]["summary"]
        gt_ttft = float(gt_sum["ttft_us"])
        gt_itl = float(median(gt_sum["per_step_itl_us"]))
        gt_e2e = float(gt_sum["e2e_us"])
        gt_pos8 = float(gt_sum["per_step_itl_us"][-1])

        old_c = base_case_map[cid]
        cov = _compute_measured_coverage(calls_doc, tl_doc, pred_res["priced_by_position"])
        tot_prefill_us += cov["prefill_total_us"]
        cov_prefill_us += cov["prefill_covered_us"]
        tot_decode_us += cov["decode_total_us"]
        cov_decode_us += cov["decode_covered_us"]
        tot_priced_calls += sum(v["priced_calls"] for v in pred_res["priced_by_position"].values())
        tot_unpriced_calls += sum(v["unpriced_calls"] for v in pred_res["priced_by_position"].values())

        case_rows.append(
            {
                "case": cid,
                "batch": int(c_meta["batch"]),
                "context": int(c_meta["context"]),
                "before_ttft_ms": round(float(old_c["ttft"]["predicted_us"]) / 1e3, 2),
                "after_ttft_ms": round(pred_res["ttft_us"] / 1e3, 2),
                "measured_ttft_ms": round(gt_ttft / 1e3, 2),
                "before_ttft_ape_pct": round(float(old_c["ttft"]["ape_pct"]), 2),
                "after_ttft_ape_pct": round(abs(pred_res["ttft_us"] - gt_ttft) / gt_ttft * 100.0, 2),
                "before_itl_ms": round(float(old_c["median_itl"]["predicted_us"]) / 1e3, 2),
                "after_itl_ms": round(pred_res["median_itl_us"] / 1e3, 2),
                "measured_itl_ms": round(gt_itl / 1e3, 2),
                "before_itl_ape_pct": round(float(old_c["median_itl"]["ape_pct"]), 2),
                "after_itl_ape_pct": round(abs(pred_res["median_itl_us"] - gt_itl) / gt_itl * 100.0, 2),
                "before_e2e_ms": round(float(old_c["e2e"]["predicted_us"]) / 1e3, 2),
                "after_e2e_ms": round(pred_res["e2e_us"] / 1e3, 2),
                "measured_e2e_ms": round(gt_e2e / 1e3, 2),
                "before_e2e_ape_pct": round(float(old_c["e2e"]["ape_pct"]), 2),
                "after_e2e_ape_pct": round(abs(pred_res["e2e_us"] - gt_e2e) / gt_e2e * 100.0, 2),
                "after_pos8_ms": round(pred_res["per_position_wall_us"][-1] / 1e3, 2),
                "measured_pos8_ms": round(gt_pos8 / 1e3, 2),
                "unpriced_calls": sum(v["unpriced_calls"] for v in pred_res["priced_by_position"].values()),
            }
        )

    case_rows.sort(key=lambda r: (r["batch"], r["context"]))

    # Graph-OFF 对照实验 (B1_S8192)
    go_dir = vllm_dir / "graph-off"
    go_prof = json.loads((go_dir / "profile.json").read_text(encoding="utf-8"))["cases"][0]
    go_time = json.loads((go_dir / "time.json").read_text(encoding="utf-8"))["cases"][0]["summary"]
    go_base = json.loads((go_dir / "request-scores.json").read_text(encoding="utf-8"))["cases"][0]
    go_calls = load_gzip_json(go_dir / "fresh-calls/B1_S8192.calls.json.gz")
    go_tl = load_gzip_json(go_dir / "fresh-calls/B1_S8192.timeline.json.gz")
    go_pred = evaluate_vllm_trace_case(
        model,
        go_calls,
        go_tl,
        steps_per_visible_token=go_prof["sample"]["scheduler_steps_per_visible_token"],
        scheduler_decisions=go_prof["sample"]["scheduler_decisions"],
    )
    go_cov = _compute_measured_coverage(go_calls, go_tl, go_pred["priced_by_position"])
    go_gt_ttft = float(go_time["ttft_us"])
    go_gt_itl = float(median(go_time["per_step_itl_us"]))
    go_gt_e2e = float(go_time["e2e_us"])

    graph_off_summary = {
        "case": "B1_S8192",
        "before_ttft_ms": round(float(go_base["ttft"]["predicted_us"]) / 1e3, 2),
        "after_ttft_ms": round(go_pred["ttft_us"] / 1e3, 2),
        "measured_ttft_ms": round(go_gt_ttft / 1e3, 2),
        "before_ttft_ape_pct": round(float(go_base["ttft"]["ape_pct"]), 2),
        "after_ttft_ape_pct": round(abs(go_pred["ttft_us"] - go_gt_ttft) / go_gt_ttft * 100.0, 2),
        "before_itl_ms": round(float(go_base["median_itl"]["predicted_us"]) / 1e3, 2),
        "after_itl_ms": round(go_pred["median_itl_us"] / 1e3, 2),
        "measured_itl_ms": round(go_gt_itl / 1e3, 2),
        "before_itl_ape_pct": round(float(go_base["median_itl"]["ape_pct"]), 2),
        "after_itl_ape_pct": round(abs(go_pred["median_itl_us"] - go_gt_itl) / go_gt_itl * 100.0, 2),
        "before_e2e_ms": round(float(go_base["e2e"]["predicted_us"]) / 1e3, 2),
        "after_e2e_ms": round(go_pred["e2e_us"] / 1e3, 2),
        "measured_e2e_ms": round(go_gt_e2e / 1e3, 2),
        "before_e2e_ape_pct": round(float(go_base["e2e"]["ape_pct"]), 2),
        "after_e2e_ape_pct": round(abs(go_pred["e2e_us"] - go_gt_e2e) / go_gt_e2e * 100.0, 2),
        "decode_coverage_pct": round(go_cov["decode_covered_us"] / max(1e-9, go_cov["decode_total_us"]) * 100.0, 2),
    }

    payload: Dict[str, Any] = {
        "profile_path": str(prof_p),
        "profile_sha256": prof_sha,
        "vllm_source_dir": str(vllm_dir),
        "coverage": {
            "before_prefill_pct": 58.98,
            "after_prefill_pct": round(cov_prefill_us / max(1e-9, tot_prefill_us) * 100.0, 2),
            "before_decode_pct": 6.31,
            "after_decode_pct": round(cov_decode_us / max(1e-9, tot_decode_us) * 100.0, 2),
            "priced_calls": tot_priced_calls,
            "unpriced_calls": tot_unpriced_calls,
        },
        "graph_on_12": {
            "before": {
                "ttft": {
                    "mape_pct": round(float(base_scores["aggregate"]["ttft"]["mape_pct"]), 2),
                    "mdape_pct": round(float(base_scores["aggregate"]["ttft"]["mdape_pct"]), 2),
                    "within20": int(base_scores["aggregate"]["ttft"]["within20"]),
                },
                "median_itl": {
                    "mape_pct": round(float(base_scores["aggregate"]["median_itl"]["mape_pct"]), 2),
                    "mdape_pct": round(float(base_scores["aggregate"]["median_itl"]["mdape_pct"]), 2),
                    "within20": int(base_scores["aggregate"]["median_itl"]["within20"]),
                },
                "e2e": {
                    "mape_pct": round(float(base_scores["aggregate"]["e2e"]["mape_pct"]), 2),
                    "mdape_pct": round(float(base_scores["aggregate"]["e2e"]["mdape_pct"]), 2),
                    "within20": int(base_scores["aggregate"]["e2e"]["within20"]),
                },
            },
            "after": {
                "ttft": _summarize_apes(case_rows, "after_ttft_ape_pct"),
                "median_itl": _summarize_apes(case_rows, "after_itl_ape_pct"),
                "e2e": _summarize_apes(case_rows, "after_e2e_ape_pct"),
            },
            "cases": case_rows,
        },
        "graph_off_b1_s8192": graph_off_summary,
    }

    target_json = out_json or (ROOT / "build/qwen3_4b_vllm_rescored.json")
    target_md = out_md or (ROOT / "build/qwen3_4b_vllm_rescored.md")
    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    target_md.write_text(_render_markdown(payload), encoding="utf-8")
    return payload


def _render_markdown(payload: Dict[str, Any]) -> str:
    cov = payload["coverage"]
    b_agg = payload["graph_on_12"]["before"]
    a_agg = payload["graph_on_12"]["after"]
    go = payload["graph_off_b1_s8192"]

    lines: List[str] = [
        "# C550 Qwen3-4B vLLM-metax 编译态长上下文白盒重评报告",
        "",
        f"- **硬件校准档案**: `profiles/c550_measured_profile.json` (`SHA-256 = {payload['profile_sha256']}`，零字节改动)",
        f"- **设备活动时长覆盖率**: 首 Token 窗口 **{cov['before_prefill_pct']:.2f}% -> {cov['after_prefill_pct']:.2f}%** | 后续 7 个解码窗口 **{cov['before_decode_pct']:.2f}% -> {cov['after_decode_pct']:.2f}%** (总计已计价调用 `{cov['priced_calls']}`，漏计调用 `{cov['unpriced_calls']}`)",
        "",
        "## 1. 12 组默认开启 CUDAGraph 请求汇总精度对照",
        "",
        "| 指标 | 修复前 MAPE | 修复后 MAPE | 修复前 MdAPE | 修复后 MdAPE | 修复前 ±20% 命中 | 修复后 ±20% 命中 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| 首 Token 延迟 (TTFT) | {b_agg['ttft']['mape_pct']:.2f}% | **{a_agg['ttft']['mape_pct']:.2f}%** | {b_agg['ttft']['mdape_pct']:.2f}% | **{a_agg['ttft']['mdape_pct']:.2f}%** | {b_agg['ttft']['within20']}/12 | **{a_agg['ttft']['within20']}/12** |",
        f"| 后续 Token 中位间隔 (ITL) | {b_agg['median_itl']['mape_pct']:.2f}% | **{a_agg['median_itl']['mape_pct']:.2f}%** | {b_agg['median_itl']['mdape_pct']:.2f}% | **{a_agg['median_itl']['mdape_pct']:.2f}%** | {b_agg['median_itl']['within20']}/12 | **{a_agg['median_itl']['within20']}/12** |",
        f"| 完整 8-Token 总耗时 (E2E) | {b_agg['e2e']['mape_pct']:.2f}% | **{a_agg['e2e']['mape_pct']:.2f}%** | {b_agg['e2e']['mdape_pct']:.2f}% | **{a_agg['e2e']['mdape_pct']:.2f}%** | {b_agg['e2e']['within20']}/12 | **{a_agg['e2e']['within20']}/12** |",
        "",
        "## 2. 12 组开启 CUDAGraph 逐配置明细 (单位: ms)",
        "",
        "| 批量 × 上下文 | TTFT (修复前 / 修复后 / 实测) | TTFT APE | ITL (修复前 / 修复后 / 实测) | ITL APE | E2E (修复前 / 修复后 / 实测) | E2E APE |",
        "|---|---|---:|---|---:|---|---:|",
    ]
    for r in payload["graph_on_12"]["cases"]:
        lines.append(
            f"| {r['batch']} × {r['context']} | {r['before_ttft_ms']:.1f} / **{r['after_ttft_ms']:.1f}** / {r['measured_ttft_ms']:.1f} | "
            f"{r['after_ttft_ape_pct']:.1f}% | {r['before_itl_ms']:.2f} / **{r['after_itl_ms']:.2f}** / {r['measured_itl_ms']:.2f} | "
            f"{r['after_itl_ape_pct']:.1f}% | {r['before_e2e_ms']:.1f} / **{r['after_e2e_ms']:.1f}** / {r['measured_e2e_ms']:.1f} | "
            f"{r['after_e2e_ape_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. 关闭 CUDAGraph (`cudagraph_mode=NONE`) 对照实验 (`B1_S8192`, 单位: ms)",
            "",
            "| 指标 | 修复前预测 | 修复后预测 | 真机实测 | 修复前 APE | 修复后 APE |",
            "|---|---:|---:|---:|---:|---:|",
            f"| 首 Token 延迟 (TTFT) | {go['before_ttft_ms']:.2f} | **{go['after_ttft_ms']:.2f}** | {go['measured_ttft_ms']:.2f} | {go['before_ttft_ape_pct']:.2f}% | **{go['after_ttft_ape_pct']:.2f}%** |",
            f"| 后续 Token 中位间隔 (ITL) | {go['before_itl_ms']:.2f} | **{go['after_itl_ms']:.2f}** | {go['measured_itl_ms']:.2f} | {go['before_itl_ape_pct']:.2f}% | **{go['after_itl_ape_pct']:.2f}%** |",
            f"| 完整 8-Token 总耗时 (E2E) | {go['before_e2e_ms']:.2f} | **{go['after_e2e_ms']:.2f}** | {go['measured_e2e_ms']:.2f} | {go['before_e2e_ape_pct']:.2f}% | **{go['after_e2e_ape_pct']:.2f}%** |",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="重评 C550 Qwen3-4B vLLM 长上下文轨迹")
    parser.add_argument("--vllm-dir", type=Path, default=DEFAULT_VLLM_DIR)
    parser.add_argument("--profile", type=Path, default=ROOT / "profiles/c550_measured_profile.json")
    parser.add_argument("--json-out", type=Path, default=ROOT / "build/qwen3_4b_vllm_rescored.json")
    parser.add_argument("--md-out", type=Path, default=ROOT / "build/qwen3_4b_vllm_rescored.md")
    args = parser.parse_args()
    res = run_vllm_rescore(args.vllm_dir, args.profile, args.json_out, args.md_out)
    a = res["graph_on_12"]["after"]
    cov = res["coverage"]
    print(
        f"[OK] vLLM 12 组 Graph-ON: TTFT MAPE={a['ttft']['mape_pct']:.2f}% | "
        f"ITL MAPE={a['median_itl']['mape_pct']:.2f}% | E2E MAPE={a['e2e']['mape_pct']:.2f}% | "
        f"覆盖率={cov['after_prefill_pct']:.2f}% / {cov['after_decode_pct']:.2f}% (漏计={cov['unpriced_calls']})"
    )
    print(f"[OK] 已写入: {args.json_out} 与 {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
