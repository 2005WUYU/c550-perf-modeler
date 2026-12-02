"""Join predictions to the original measurement *after* search and retain per-contract evidence."""

import argparse
import gzip
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from perf_modeler.vllm_audit_view import AUDIT_STORE as STORE
from scripts.vllm_pool_comparison import compare_pools, under_limit
from scripts.vllm_pool_programs import content_key, hardware, program_for


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "build/operator_evidence"


def family(op):
    if op in {"aten::linear", "aten::mm.out", "aten::bmm.out", "aten::matmul.out"}:
        return "稠密 GEMM"
    if op == "vllm::unified_attention_with_output":
        return "分页注意力"
    if op == "vllm::mctlassEx_fused_moe_bf16_gemm":
        return "MoE 分组 GEMM"
    if op == "_moe_C::moe_align_block_size":
        return "专家分桶对齐"
    if op == "_C_cache_ops::reshape_and_cache_flash":
        return "KV cache 写入"
    return "其余算子"


def errors(p, n):
    if p is None or n is None or n <= 0:
        return None, None
    absolute = abs(p - n)
    return absolute, absolute / n * 100


def inference_axes(spec):
    tags = (spec or {}).get("tags", {})
    paged = tags.get("paged_kv")
    if paged:
        return f"Q={paged['query_length']} · KV={paged['priced_seq_lens']} · Hq={paged['query_heads']}"
    if tags.get("masked_row_capacities"):
        inputs = {tensor["name"]: tensor for tensor in tags.get("input_contracts", ())}
        if {"slots", "key"} <= inputs.keys():
            return f"T={inputs['slots']['shape'][0]} · K={inputs['key']['shape']}"
    return None


FIVE_CATEGORY_ORDER = (
    "cat1_strategy_match",
    "cat2_faster_verified",
    "cat3_closed_time_match",
    "cat4_non_strategy_limit",
    "cat5a_wrong_prediction",
    "cat5b_unmodeled",
)

FIVE_CATEGORY_LABELS = {
    "cat1_strategy_match": ("类别1", "策略一致且误差≤15%", True),
    "cat2_faster_verified": ("类别2", "写核实测快于原生 (P<N, C<N)", True),
    "cat3_closed_time_match": ("类别3", "闭源库策略未知但误差≤15%", True),
    "cat4_non_strategy_limit": ("类别4", "P<N误差≤15%未超实测非策略原因", True),
    "cat5a_wrong_prediction": ("类别5A", "预测失败 (策略/误差>15%或待写核)", False),
    "cat5b_unmodeled": ("类别5B", "尚未建模 (无点预测)", False),
    "excluded_host_dma": ("范围外 · PCIe搬运", "PCIe HtoD/DtoH/HtoA 主机显存拷贝（已标记排除，留待通信专项拟合）", False),
}


def is_host_dma_transfer(record):
    """Identify host-device PCIe DMA transfers outside single-GPU kernel compute scope."""
    native_sym = (record.get("native_symbol") or "").strip()
    return native_sym.startswith(("Memcpy HtoD", "Memcpy DtoH", "Memcpy HtoA"))


def classify_pool_row(record):
    """Classify a single GPU contract row under the unified 5-category standard."""
    if is_host_dma_transfer(record):
        record["scope_excluded"] = True
        record["scope_exclusion_reason"] = "host_pcie_dma_transfer"
        record["category"] = "excluded_host_dma"
        record["pending_faster_verify"] = False
        return
    record["scope_excluded"] = False

    op = record["op"]
    p_us = record["current_us"]
    n_us = record["native_us"]
    ape_pct = record["ape_pct"]
    native_sym = record.get("native_symbol") or ""

    replays = (record.get("reference_details") or {}).get("replays") or ()
    eligible = [
        t
        for t in replays
        if t.get("geometry_matches") is True
        and t.get("precision_verified") is True
        and t.get("candidate_us") is not None
    ]
    c_us = statistics.median(float(t["candidate_us"]) for t in eligible) if eligible else None
    n_cmp = (
        statistics.median(
            float(t.get("native_replay_us") or t.get("historical_native_replay_us") or n_us)
            for t in eligible
        )
        if (eligible and n_us is not None)
        else n_us
    )
    if c_us is not None:
        record["verified_c_us"] = round(c_us, 3)
        if p_us is not None:
            record["diff_p_c_us"] = round(p_us - c_us, 3)
        if c_us > 0 and p_us is not None:
            record["ape_p_c_pct"] = round(abs(p_us - c_us) / c_us * 100.0, 2)
        if n_cmp is not None and c_us > 0:
            record["speedup_n_over_c"] = round(n_cmp / c_us, 2)

    if p_us is None:
        record["category"] = "cat5b_unmodeled"
        record["pending_faster_verify"] = False
        return

    if c_us is not None and n_us is not None and n_cmp is not None and p_us < n_us and c_us < n_cmp:
        record["category"] = "cat2_faster_verified"
        record["pending_faster_verify"] = False
        return

    is_closed = op in {
        "aten::mm.out",
        "aten::linear",
        "vllm::all_reduce",
        "vllm::all_gather",
    } or native_sym.startswith(("mcblas", "mccl"))
    if is_closed:
        if ape_pct is not None and ape_pct <= 15.0:
            record["category"] = "cat3_closed_time_match"
        else:
            record["category"] = "cat5a_wrong_prediction"
        record["pending_faster_verify"] = False
        return

    if op != "vllm::unified_attention_with_output" and ape_pct is not None and ape_pct <= 15.0:
        hist_c = record.get("historical_selected_us")
        if (
            record.get("historical_category") == "cat4_non_strategy_limit"
            and n_us is not None
            and p_us < n_us
            and hist_c is not None
            and hist_c >= n_us
        ):
            record["verified_c_us"] = round(float(hist_c), 3)
            record["diff_p_c_us"] = round(p_us - float(hist_c), 3)
            record["ape_p_c_pct"] = round(abs(p_us - float(hist_c)) / float(hist_c) * 100.0, 2) if hist_c > 0 else None
            record["speedup_n_over_c"] = round(n_us / float(hist_c), 2) if hist_c > 0 else None
            record["category"] = "cat4_non_strategy_limit"
        else:
            record["category"] = "cat1_strategy_match"
        record["pending_faster_verify"] = False
        return

    record["category"] = "cat5a_wrong_prediction"
    record["pending_faster_verify"] = bool(n_us is not None and p_us < n_us)


def summarize_five_categories(rows):
    in_scope = [r for r in rows if not r.get("scope_excluded")]
    excluded = [r for r in rows if r.get("scope_excluded")]
    total = len(in_scope)
    total_calls = sum(r["calls"] for r in in_scope)
    raw_total = len(rows)
    raw_total_calls = sum(r["calls"] for r in rows)
    categories = []
    accurate_count = 0
    accurate_calls = 0
    for key in FIVE_CATEGORY_ORDER:
        code, short, is_acc = FIVE_CATEGORY_LABELS[key]
        sub = [r for r in in_scope if r["category"] == key]
        sub_calls = sum(r["calls"] for r in sub)
        aes = [r["abs_us"] for r in sub if r["abs_us"] is not None]
        apes = [r["ape_pct"] for r in sub if r["ape_pct"] is not None]
        if is_acc:
            accurate_count += len(sub)
            accurate_calls += sub_calls
        row = {
            "key": key,
            "code": code,
            "short": short,
            "is_accurate": is_acc,
            "contracts": len(sub),
            "pct": round(100.0 * len(sub) / total, 2) if total else 0.0,
            "calls": sub_calls,
            "calls_pct": round(100.0 * sub_calls / total_calls, 2) if total_calls else 0.0,
            "median_abs_us": round(statistics.median(aes), 3) if aes else None,
            "median_ape_pct": round(statistics.median(apes), 2) if apes else None,
        }
        if key == "cat5a_wrong_prediction":
            pending = [r for r in sub if r.get("pending_faster_verify")]
            row["pending_faster_contracts"] = len(pending)
            row["pending_faster_calls"] = sum(r["calls"] for r in pending)
        categories.append(row)

    excluded_categories = []
    if excluded:
        ex_code, ex_short, ex_acc = FIVE_CATEGORY_LABELS["excluded_host_dma"]
        ex_calls = sum(r["calls"] for r in excluded)
        ex_aes = [r["abs_us"] for r in excluded if r["abs_us"] is not None]
        ex_apes = [r["ape_pct"] for r in excluded if r["ape_pct"] is not None]
        excluded_categories.append({
            "key": "excluded_host_dma",
            "code": ex_code,
            "short": ex_short,
            "is_accurate": ex_acc,
            "contracts": len(excluded),
            "pct": round(100.0 * len(excluded) / raw_total, 2) if raw_total else 0.0,
            "calls": ex_calls,
            "calls_pct": round(100.0 * ex_calls / raw_total_calls, 2) if raw_total_calls else 0.0,
            "median_abs_us": round(statistics.median(ex_aes), 3) if ex_aes else None,
            "median_ape_pct": round(statistics.median(ex_apes), 2) if ex_apes else None,
        })

    return {
        "total_contracts": total,
        "total_calls": total_calls,
        "raw_total_contracts": raw_total,
        "raw_total_calls": raw_total_calls,
        "excluded_host_dma_contracts": len(excluded),
        "excluded_host_dma_calls": sum(r["calls"] for r in excluded),
        "accurate_contracts": accurate_count,
        "accurate_pct": round(100.0 * accurate_count / total, 2) if total else 0.0,
        "accurate_calls": accurate_calls,
        "accurate_calls_pct": round(100.0 * accurate_calls / total_calls, 2) if total_calls else 0.0,
        "categories": categories,
        "excluded_categories": excluded_categories,
    }


def describe(rows, label):
    aes = [r["abs_us"] for r in rows if r["abs_us"] is not None]
    apes = [r["ape_pct"] for r in rows if r["ape_pct"] is not None]
    return {
        "label": label,
        "total": len(rows),
        "priced": len(aes),
        "pass": sum(v <= 15 for v in apes),
        "accurate_five_cat": sum(FIVE_CATEGORY_LABELS[r["category"]][2] for r in rows),
        "cat2_count": sum(r["category"] == "cat2_faster_verified" for r in rows),
        "pending_faster_count": sum(bool(r.get("pending_faster_verify")) for r in rows),
        "excluded_host_dma_count": sum(bool(r.get("scope_excluded")) for r in rows),
        "median_abs": statistics.median(aes) if aes else None,
        "median_ape": statistics.median(apes) if apes else None,
    }


def attach_replays(record, details):
    record["reference_details"] = details
    aligned = [trial for trial in details.get("replays", ()) if trial.get("geometry_matches") is True]
    eligible = [trial for trial in aligned if trial.get("precision_verified") is True]
    if eligible:
        record["precision"] = f"{len(eligible)}/{len(aligned)} 个对齐重放满足容差"
        ranked = [trial for trial in eligible if trial.get("rank") is not None]
        if ranked:
            first = sum(trial["rank"] == 1 for trial in ranked)
            record["rank"] = f"{first}/{len(ranked)} 个重放选中最快候选"
    if aligned and not eligible and all(trial.get("precision_verified") is False for trial in aligned):
        record["precision"] = "所选实作在对齐重放中超差"


def publish(directory, archive_dir=EVIDENCE, *, round_number=98971, previous=None, references=None):
    STORE.ensure_loaded()
    ids = json.loads((directory / "bindings.json").read_bytes())
    if set(ids) != set(STORE.gpu_contract_ids):
        raise ValueError("Current run and historical GPU contract IDs differ")
    archive_dir.mkdir(parents=True, exist_ok=True)
    name = f"vllm-pool-{round_number}"
    previous_rows = {}
    if previous is not None:
        with gzip.open(archive_dir / f"vllm-pool-{previous}.json.gz", "rt") as stream:
            previous_rows = {row["id"]: row for row in json.load(stream)["rows"]}
    bundle = archive_dir / (name + "-programs.zip")
    forecasts = {}
    rows = []
    from perf_modeler.core.host_dma import graph_copy_activity_us

    profile = hardware(str(ROOT / "profiles/c550_operator_profile.json"))
    with ZipFile(bundle.with_suffix(".tmp"), "w", compression=ZIP_DEFLATED, compresslevel=5) as zf:
        for cid in STORE.gpu_contract_ids:
            old = STORE.contracts[cid]
            key = ids[cid]
            if key not in forecasts:
                program = program_for(STORE, cid)
                if content_key(program) != key:
                    raise ValueError("The saved program differs from the original operator input")
                with gzip.open(directory / (key + ".json.gz"), "rt") as f:
                    fcast = json.load(f)
                zf.writestr(
                    key + ".json", json.dumps(dict(input=program, report=fcast), separators=(",", ":"))
                )
                forecasts[key] = dict(
                    p=fcast.get("device_body_us"),
                    status=fcast.get("prediction_status") or fcast.get("status"),
                    reason=fcast.get("reason"),
                    dag=(fcast.get("selected") or {}).get("dag"),
                    axes=inference_axes(fcast.get("kernel_spec")),
                    precision=(fcast.get("numerical_admission") or {}).get("status"),
                    copy=bool(fcast.get("precision_evidence")),
                )
            forecast = forecasts[key]
            n, p = old["N_us"], forecast["p"]
            absolute, relative = errors(p, n)
            record = dict(
                id=cid,
                program=key,
                op=old["op"],
                shape=old["shape"],
                inference_axes=forecast["axes"],
                calls=old["calls"],
                old_us=old.get("P_us"),
                preceding_us=previous_rows.get(cid, {}).get("current_us"),
                native_us=n,
                native_raw_us=old.get("N_raw_us"),
                native_scope=old["reference_scope"],
                native_trace=old.get("round_link"),
                native_symbol=old.get("native_symbol"),
                historical_selected_us=old.get("C_us"),
                historical_eval_ref=old.get("eval_ape_ref"),
                historical_category=old["category"],
                fixed_reference_us=old.get("C_us") if old.get("eval_ape_ref") == "C" else n,
                current_us=p,
                abs_us=absolute,
                ape_pct=relative,
                dag=forecast["dag"],
                status=forecast["status"],
                reason=forecast["reason"],
                precision=(
                    "等 dtype 原样复制"
                    if forecast["copy"]
                    else ("事前证明" if forecast["precision"] == "certified" else "待同输入验证")
                ),
                rank="本契约未重跑同容差候选",
                family=family(old["op"]),
            )
            kernels = old["native_kernels"]
            record["native_activities"] = kernels
            if references and cid in references:
                attach_replays(record, references[cid])
            classify_pool_row(record)
            if (
                old["op"] == "aten::copy_"
                and len(kernels) == 1
                and kernels[0]["name"] == "Memcpy HtoA (Device -> Device)"
            ):
                raw = STORE._raw_captures.get(cid, (None, {}))[1]
                src, dest = (raw.get("args") or [None, None])[:2]
                if (
                    isinstance(src, dict)
                    and isinstance(dest, dict)
                    and src["dtype"] == dest["dtype"]
                    and src["shape"] == dest["shape"]
                ):
                    from math import prod
                    from perf_modeler.extractor.pytorch_extractor import parse_dtype

                    size = int(prod(src["shape"]) * parse_dtype(src["dtype"]).bytes_exact)
                    record["graph_replay_reference_us"] = graph_copy_activity_us(profile, "d2d", size)
                    record["graph_replay_scope"] = (
                        "独立单拷贝 graph 重放的条件对照，原契约硬件寻优仍用直接提交"
                    )
            rows.append(record)
    bundle.with_suffix(".tmp").replace(bundle)
    old_pass = sum(under_limit(r["old_us"], r["native_us"]) for r in rows)
    current = describe(rows, "全量")
    five_categories = summarize_five_categories(rows)
    counts = Counter(r["family"] for r in rows)
    families = [describe([r for r in rows if r["family"] == f], f) for f in counts]
    total = len(rows)
    same_ref_old = sum(under_limit(r["old_us"], r["fixed_reference_us"]) for r in rows)
    same_ref_new = sum(under_limit(r["current_us"], r["fixed_reference_us"]) for r in rows)
    historical_c = sum(r["historical_eval_ref"] == "C" for r in rows)
    historical = STORE.summary_payload["accurate_gpu_contracts"]
    notes = [
        f"沿用历史逐项参照的时间命中数：{same_ref_old} → {same_ref_new} / {total}（{100*same_ref_new/total:.2f}%）。其中 {historical_c} 行参照旧实作 C；当前策略发生变化时，这个数字只说明接近旧实作耗时。",
        f"同一原生参照、同一分母的时间对比：历史预测 {old_pass}/{total}（{100*old_pass/total:.2f}%），本轮 {current['pass']}/{total}（{100*current['pass']/total:.2f}%）在 ±15% 内。条件预测计入总分母。",
        f"历史五类统计为 {historical}/{total}（{100*historical/total:.2f}%）。其中部分契约用历史自写核 C 计分。当前策略的数值和排名见各轮实作记录，旧实作 C 保留在明细。",
        "本轮用历史真实契约重算。原生 N 沿用历史设备参照，包括已标明的集合通信对端到齐口径。近期新输入的事前预测见单算子迭代。",
    ]
    if references:
        from scripts.vllm_pool_replay_references import replay_notes

        notes.extend(replay_notes(rows))
    formerly_missing = [r for r in rows if r["historical_category"] == "cat5b_unmodeled"]
    recovered = sum(r["current_us"] is not None for r in formerly_missing)
    missing_calls = sum(r["calls"] for r in formerly_missing)
    conditional_calls = sum(r["calls"] for r in rows if r["current_us"] is None)
    notes.append(
        f"原有 {len(formerly_missing)} 个无点预测契约，涉及 {missing_calls:,} 次调用。本轮有 {recovered} 个获得点预测。"
        f"余下 {conditional_calls:,} 次调用缺少同次专家路由。可在分组投影明细查看工作量范围和条件。"
    )
    summary = dict(
        round_number=round_number,
        preceding_round=previous,
        run=[json.loads(path.read_bytes()) for path in sorted(directory.glob("receipt-*.json"))],
        formerly_missing=len(formerly_missing),
        formerly_missing_calls=missing_calls,
        conditional_calls=conditional_calls,
        recovered_point_forecasts=recovered,
        total=total,
        reference_scopes=dict(Counter(r["native_scope"] for r in rows)),
        rows_with_service_calls=sum(r["calls"] > 0 for r in rows),
        calls=sum(r["calls"] for r in rows),
        priced=current["priced"],
        within15=current["pass"],
        five_categories=five_categories,
        historical_same_native_within15=old_pass,
        historical_five_categories_within15=historical,
        fixed_reference_old=same_ref_old,
        fixed_reference_new=same_ref_new,
        historical_c_references=historical_c,
        distinct_programs=len(forecasts),
        families=families,
        notes=notes,
    )
    if previous_rows:
        summary["comparison"] = compare_pools(list(previous_rows.values()), rows)
    dest = archive_dir / (name + ".json.gz")
    with gzip.open(dest.with_suffix(".tmp"), "wt") as f:
        json.dump(
            dict(repriced_at=datetime.now(timezone.utc).isoformat(), summary=summary, rows=rows),
            f,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    dest.with_suffix(".tmp").replace(dest)
    active = archive_dir / "vllm-pool-current.json"
    active.with_suffix(".tmp").write_text(json.dumps({"bundle": name}) + "\n")
    active.with_suffix(".tmp").replace(active)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--round", type=int, default=98971)
    p.add_argument("--previous", type=int)
    p.add_argument("--references", type=Path, help="按历史服务契约 ID 关联的独立实作与原生分段证据")
    args = p.parse_args()
    refs = json.loads(args.references.read_bytes()) if args.references else None
    publish(args.directory, round_number=args.round, previous=args.previous, references=refs)
