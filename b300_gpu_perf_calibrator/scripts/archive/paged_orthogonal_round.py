"""Forecast, validate, and publish Step 4 holdout round paged-orthogonal-service-98981."""

import argparse
import gzip
import json
from math import prod
from statistics import mean

from c550_paged_fragment import shape_of
from c550_paged_token_owner import request_counts
from paged_residency_round import EVIDENCE, forecast, read_json, write_json
from paged_token_owner_round import launch_plan, measured_case
from source_operator_round import DEFAULT_PROFILE, ROOT, fingerprint, predictor_fingerprint, timestamp
from vllm_decode_holdout import contract

ROUND = "paged-orthogonal-service-98981"

# (kv_len, heads, kv_heads, depth, page_size, new_shape)
CASES = (
    (149, 12, 3, 32, 16, True),
    (307, 8, 2, 64, 16, True),
    (601, 16, 4, 128, 64, True),
    (941, 12, 3, 128, 32, True),
    (233, 6, 2, 64, 16, False),
    (797, 12, 3, 128, 32, False),
)


def run_forecast():
    started = timestamp()
    forecasts = {}
    plans = []
    cases = []
    for n, h, hk, d, pg, is_new in CASES:
        _, report = forecast((n, contract(n, h, hk, d, pg)))
        forecasts[str(n)] = report
        plans.append(launch_plan(n, report))
        cases.append({
            "kv_len": n, "heads": h, "kv_heads": hk, "depth": d, "page_size": pg, "new_shape": is_new
        })
    owner_requests = {
        str(p["seq_lens"][0]): {str(w): request_counts(p, w, packed_output=True) for w in (1, 2, 4, 8)}
        for p in plans
    }
    record = dict(
        round=ROUND,
        phase="after",
        started=started,
        completed=timestamp(),
        model_sha256=predictor_fingerprint(),
        profile_sha256=fingerprint(DEFAULT_PROFILE.read_bytes()),
        cases=cases,
        forecasts=forecasts,
        owner_requests=owner_requests,
    )
    with gzip.open(EVIDENCE / f"{ROUND}-predictions.json.gz", "wt") as stream:
        json.dump(record, stream, separators=(",", ":"))
    write_json(EVIDENCE / f"{ROUND}-plans.json", plans)

    before = read_json(EVIDENCE / f"{ROUND}-before.json.gz")
    print(f"model_sha256={record['model_sha256']} profile_sha256={record['profile_sha256']}")
    print("kv_len | new_shape | before_us | after_us | dag                  | panel/stripe/threads")
    for item in cases:
        k = str(item["kv_len"])
        b_rep = before["forecasts"][k]
        a_rep = forecasts[k]
        pan, stp, thr = shape_of(a_rep["selected"]["strategy"])
        print(
            f"{item['kv_len']:6d} | {str(item['new_shape']):9s} | "
            f"{b_rep['device_body_us']:9.4f} | {a_rep['device_body_us']:8.4f} | "
            f"{a_rep['selected']['dag']:20s} | {pan}/{stp}/{thr}"
        )


def run_publish():
    before = read_json(EVIDENCE / f"{ROUND}-before.json.gz")
    fresh = read_json(EVIDENCE / f"{ROUND}-predictions.json.gz")
    rows = read_json(EVIDENCE / f"{ROUND}-physical.json.gz")
    cleanup_path = EVIDENCE / f"{ROUND}-cleanup.json"
    cleanup = read_json(cleanup_path) if cleanup_path.exists() else None
    meta_by_len = {str(c["kv_len"]): c for c in fresh["cases"]}

    cases = []
    holdout_apes_before = []
    holdout_apes_after = []
    all_apes_after = []
    revisit_apes_before = []
    revisit_apes_after = []

    for row in rows:
        key = str(row["tiles"][0][2])
        is_new = meta_by_len[key]["new_shape"]
        report = fresh["forecasts"][key]
        before_report = before["forecasts"][key]
        case = measured_case(row, report, fresh["owner_requests"][key], is_new)
        details = case["actual"]["details"]
        metrics = details["预测与实作"]
        c_us = metrics["C_us"]
        b_us = before_report["device_body_us"]
        a_us = report["device_body_us"]
        b_ape = abs(c_us - b_us) / c_us * 100.0
        a_ape = abs(c_us - a_us) / c_us * 100.0
        all_apes_after.append(a_ape)
        if is_new:
            holdout_apes_before.append(b_ape)
            holdout_apes_after.append(a_ape)
        else:
            revisit_apes_before.append(b_ape)
            revisit_apes_after.append(a_ape)

        metrics["before_P_us"] = b_us
        metrics["before_relative_error_pct"] = b_ape
        details["修改前后对比"] = {
            "修改前预测_us": b_us,
            "修改后预测_us": a_us,
            "实测_chosen_us": c_us,
            "修改前相对误差_pct": b_ape,
            "修改后相对误差_pct": a_ape,
            "是否全新未见形状": is_new,
        }
        policy = case["prediction"]["policy"]
        waves = policy["block_threads"] // 64
        fastest = metrics["fastest"]
        rank = metrics["rank"]
        qualified = metrics["qualified"]
        case["analysis"] = (
            f"{'全新未见形状' if is_new else '历史低估复测'} KV {key}：所选路径 {report['selected']['dag']}（{waves} wave/CTA），"
            f"精度检查{'通过' if case['precision_evaluation'][0] else '未通过'}，"
            f"合格候选排序第 {rank}/{qualified}（最快合格实现 {fastest['name']} = {fastest['median_us']:.3f} µs）。"
            f"耗时期望：改前 {b_us:.3f} µs（相对误差 {b_ape:.1f}%）-> 改后 {a_us:.3f} µs（实测 chosen {c_us:.3f} µs，"
            f"绝对差 {abs(c_us - a_us):.3f} µs，相对误差 {a_ape:.1f}%）。"
        )
        cases.append(case)

    metrics_list = [c["actual"]["details"]["预测与实作"] for c in cases]
    precision_ok = sum(
        any(p["implementation"] == "chosen" and p["outside"] == 0 for p in c["precision_evaluation"])
        for c in cases
    )
    ranked_ok = sum(m["rank"] is not None for m in metrics_list)
    rank1 = sum(m["rank"] == 1 for m in metrics_list)
    reads = [pt for c in cases for pt in c["stage_model_comparison"] if "全局读请求" in pt["metric"]]
    stores = [pt for c in cases for pt in c["stage_model_comparison"] if "全局写请求" in pt["metric"]]
    max_read_err = max(abs(r["model"] - r["measured"]) / r["measured"] for r in reads) if reads else 0.0
    store_exact = sum(s["model"] == s["measured"] for s in stores)

    summary = (
        f"4 组全新未见形状与 2 组历史低估复测共计 6 组完整分页解码在 .110 实卡对照："
        f"精度核对 {precision_ok}/6 通过（chosen 越界元素均为 0）；"
        f"启动几何一致且排名有效 {ranked_ok}/6，其中第 1 名 {rank1}/6。"
        f"4 组全新盲测相对误差均值由改前 {mean(holdout_apes_before):.1f}% 降至 {mean(holdout_apes_after):.1f}%；"
        f"2 组复测由 {mean(revisit_apes_before):.1f}% 降至 {mean(revisit_apes_after):.1f}%；"
        f"全 6 组均值 {mean(all_apes_after):.1f}%。"
        f"MCPTI {len(reads)} 次全局读预测最大相对误差 {100 * max_read_err:.2f}%，"
        f"{len(stores)} 次打包写预测精确命中 {store_exact}/{len(stores)}。"
    )

    evidence_paths = {
        "改前基线预测": f"{ROUND}-before.json.gz",
        "改后事前预测": f"{ROUND}-predictions.json.gz",
        "本轮启动计划": f"{ROUND}-plans.json",
        "五阶段因果消融实测": f"{ROUND}-ablation.json.gz",
        "多通道正交归约微探针": f"{ROUND}-fold-channels.json.gz",
        "扩量程操作数链微探针": f"{ROUND}-long-trains.json.gz",
        "阶段与探针编译 IR": f"{ROUND}-diag-ir.tgz",
        "完整核实测与 MCPTI 记录": f"{ROUND}-physical.json.gz",
        "完整核设备编译产物": f"{ROUND}-compiler.tgz",
    }
    if cleanup is not None:
        evidence_paths["远端目录清理校验"] = f"{ROUND}-cleanup.json"

    record = dict(
        round_id=ROUND,
        device=f"C550 .110 · {rows[0]['torch_version']}",
        description="分页解码正交归约与扩量程操作数链修正及全新形状盲测",
        summary=summary,
        operator_evidence={k: f"build/operator_evidence/{v}" for k, v in evidence_paths.items()},
        before_vs_after={
            "before_model_sha256": before["model_sha256"],
            "before_profile_sha256": before["profile_sha256"],
            "after_model_sha256": fresh["model_sha256"],
            "after_profile_sha256": fresh["profile_sha256"],
            "holdout_mape_before_pct": mean(holdout_apes_before),
            "holdout_mape_after_pct": mean(holdout_apes_after),
            "revisit_mape_before_pct": mean(revisit_apes_before),
            "revisit_mape_after_pct": mean(revisit_apes_after),
            "all_mape_after_pct": mean(all_apes_after),
        },
        cases=cases,
    )
    write_json(ROOT / "build/operator_rounds" / f"{ROUND}.json", record)

    journal_path = EVIDENCE / "iteration-journal.json"
    journal = json.loads(journal_path.read_text())
    journal[ROUND] = summary
    journal_path.write_text(json.dumps(journal, indent=2, ensure_ascii=False) + "\n")

    print(summary)
    for c in cases:
        print(" ", c["analysis"])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("forecast", "publish"))
    args = parser.parse_args()
    if args.phase == "forecast":
        run_forecast()
    else:
        run_publish()
