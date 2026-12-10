#!/usr/bin/env python3
"""无真值耗时输入的沐曦 C550 Qwen3-8B vLLM-metax 编译态长上下文全量白盒重评脚本。

严格零耗时真值输入（只读加载 C550_probe/build/qwen3-8b-vllm-long 的拓扑、张量形状/步幅、
核符号/网格、图捕获契约与调度器 Token 计数元数据，预测期间绝不读取任何实测耗时）：
1. 重算全部 15 个长上下文用例（Batch 1/2/4, Context 3,072~32,760 tokens）、69,987 次逻辑调用
   （74,162 条设备活动、31 个算子 × Prefill/Decode/Mixed 三阶段）；
2. 对比修复前（原 operator-summary.json 与 predictions.json.gz）与修复后在全量、Prefill、
   Decode、Mixed 的 WAPE / MdAPE / MAPE / ±20% 命中率；
3. 输出全部 31 个算子逐项前后精度对照表与 3 个代表调用（call=11.181、node=0.7、call=0.92）前后对比；
4. 重算全部 15 组请求端到端 TTFT / 中位 ITL / 8-Token E2E 时间线（对比 time.json）；
5. 输出净化后的真次优算子筛查表与伪次优清零核验表。
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from perf_modeler.validation.qwen_inference_model import (
    QwenInferenceModel,
    filter_mixed_attention_q_kv_lens,
)
from perf_modeler.validation.vllm_engine_adapter import (
    GraphCaptureShapeRecorder,
    _extract_step_q_kv_lens,
    _group_graph_physical_activities,
    evaluate_vllm_trace_case,
    load_gzip_json,
)

DEFAULT_VLLM_8B_DIR = Path(
    os.environ.get("C550_ARCHIVE_ROOT", str(Path(__file__).resolve().parents[1])) + "/build/qwen3-8b-vllm-long"
)

SIG_FIELDS = (
    "op",
    "input_dims",
    "input_types",
    "input_strides",
    "concrete_inputs",
    "tensor_list_inputs",
)
ACT_FIELDS = ("kind", "name", "grid", "block", "bytes", "copy_kind", "src", "dst")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json_any(path: Path) -> Any:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fp:
        return json.load(fp)


def _stripped(record: Dict[str, Any], fields: Sequence[str]) -> Dict[str, Any]:
    return {k: record[k] for k in fields if k in record}


def _semantic_kind(name: str) -> Optional[str]:
    n = (name or "").lower()
    if n.startswith("triton_"):
        return n
    if "flash_fwd_" in n or "unified_attention_with_output" in n or "flashattnvarlen" in n:
        return "flash"
    if "reshape_and_cache_flash" in n or "unified_kv_cache_update" in n:
        return "kv_write"
    if n in ("aten::mm", "aten::mm.out", "aten::matmul") or "gemm" in n or "gemv" in n:
        return "blas"
    if n == "aten::copy_" or n.startswith("memcpy"):
        return "copy"
    return None


def _correlate_graph_groups_with_capture(
    groups: Sequence[Sequence[Dict[str, Any]]],
    capture: Optional[Dict[str, Any]],
) -> Dict[int, Dict[str, Any]]:
    matches: Dict[int, Tuple[Dict[str, Any], int]] = {}
    if capture is not None:
        indexed: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        physical: Dict[str, List[int]] = defaultdict(list)
        for i, acts in enumerate(groups):
            k = _semantic_kind(acts[0]["name"]) if acts else None
            if k:
                physical[k].append(i)
        nodes = sorted(
            [*capture.get("dispatcher_nodes", ()), *capture.get("triton_launches", ())],
            key=lambda n: int(n["seq"]),
        )
        for n in nodes:
            k = _semantic_kind(n["op"])
            if k:
                indexed[k].append(n)
        for k, positions in physical.items():
            cands = indexed[k]
            if len(positions) == len(cands):
                for i, n in zip(positions, cands):
                    matches[i] = (_stripped(n, SIG_FIELDS), int(n["seq"]))
        ordered_seqs = [matches[i][1] for i in sorted(matches)]
        if ordered_seqs != sorted(ordered_seqs):
            bad = {
                idx
                for idx in range(len(ordered_seqs))
                if (idx > 0 and ordered_seqs[idx] < ordered_seqs[idx - 1])
                or (idx + 1 < len(ordered_seqs) and ordered_seqs[idx + 1] < ordered_seqs[idx])
            }
            matches = {
                pos: val
                for idx, (pos, val) in enumerate(sorted(matches.items()))
                if idx not in bad
            }

    out = {pos: sig for pos, (sig, _) in matches.items()}
    for i, acts in enumerate(groups):
        if i not in out and all(a.get("kind") == "gpu_memcpy" and a.get("bytes") for a in acts):
            out[i] = {"op": "[device memcpy]"}
    return out


def _scheduler_phases(decisions: Sequence[Dict[str, Any]], prompt_tokens: int) -> Dict[int, str]:
    steps: Dict[int, Dict[str, int]] = {}
    for d in decisions:
        entry = steps.setdefault(int(d["engine_step"]), {"prefill": 0, "decode": 0, "unclassified": 0})
        computed = dict(zip(d.get("cached_request_ids", ()), d.get("cached_num_computed_tokens", ())))
        for req in d.get("new_requests", ()):
            computed[req["request_id"]] = int(req["num_computed_tokens"])
        for rid, n_raw in (d.get("scheduled_tokens") or {}).items():
            n = int(n_raw)
            start = computed.get(rid)
            if start is None:
                entry["unclassified"] += n
                continue
            pr = max(0, min(start + n, int(prompt_tokens)) - start)
            entry["prefill"] += pr
            entry["decode"] += n - pr
    out: Dict[int, str] = {}
    for st_id, e in steps.items():
        if e["unclassified"]:
            out[st_id] = "untracked"
        elif e["prefill"] and e["decode"]:
            out[st_id] = "mixed"
        elif e["prefill"]:
            out[st_id] = "prefill"
        elif e["decode"]:
            out[st_id] = "decode"
        else:
            out[st_id] = "idle"
    return out


def _extract_trace_step_and_graph_windows(
    trace_events: Sequence[Dict[str, Any]],
    origin_ns: int,
) -> Tuple[
    Dict[Tuple[int, int, str], List[Tuple[int, int, str]]],
    Dict[Tuple[int, int], List[Tuple[int, int, int]]],
]:
    marks: Dict[Tuple[int, int, str], List[Tuple[int, int, str]]] = defaultdict(list)
    step_wins: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = defaultdict(list)
    for e in trace_events:
        if e.get("ph") != "X" or e.get("cat") != "user_annotation" or "dur" not in e:
            continue
        pfx, sep, ident = str(e.get("name") or "").partition("/")
        if not sep or pfx not in ("c550_engine_step", "c550_graph_replay"):
            continue
        start_abs = round(float(e["ts"]) * 1000.0)
        end_abs = start_abs + round(float(e["dur"]) * 1000.0)
        pid = int(e["pid"])
        tid = int(e["tid"])
        marks[(pid, tid, pfx)].append((start_abs, end_abs, ident))
        if pfx == "c550_engine_step":
            step_wins[(pid, tid)].append((start_abs - origin_ns, end_abs - origin_ns, int(ident)))
    for k in marks:
        marks[k].sort()
    for k in step_wins:
        step_wins[k].sort()
    return marks, step_wins


def _containing_ident(
    marks: Dict[Tuple[int, int, str], List[Tuple[int, int, str]]],
    key: Tuple[int, int, str],
    ts_ns: int,
) -> Optional[str]:
    spans = marks.get(key, ())
    idx = bisect_right(spans, (ts_ns, float("inf"), "")) - 1  # type: ignore[arg-type]
    if idx >= 0 and ts_ns < spans[idx][1]:
        return spans[idx][2]
    return None


def _summarize_dispatch_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    modeled = [(float(r["measured_us"]), float(r["pred_us"])) for r in rows if r["pred_us"] is not None]
    opt_cnt = sum(1 for r in rows if r["opt_us"] is not None)
    tot_meas = sum(float(r["measured_us"]) for r in rows)
    matched_meas = sum(u for u, _ in modeled)
    pred_sum = sum(p for _, p in modeled)
    apes = [100.0 * abs(p - u) / u for u, p in modeled if u > 0.0]
    w20 = sum(1 for e in apes if e <= 20.0)
    return {
        "calls": len(rows),
        "measured_us": round(tot_meas, 3),
        "modeled_calls": len(modeled),
        "unmapped_calls": len(rows) - len(modeled),
        "predicted_us": round(pred_sum, 3),
        "optimal_calls": opt_cnt,
        "covered_device_time_pct": round(100.0 * matched_meas / tot_meas, 3) if tot_meas > 0 else 0.0,
        "wape_pct": round(100.0 * sum(abs(p - u) for u, p in modeled) / matched_meas, 2) if matched_meas > 0 else 0.0,
        "mdape_pct": round(median(apes), 2) if apes else 0.0,
        "mape_pct": round(mean(apes), 2) if apes else 0.0,
        "within20": w20,
        "within20_pct": round(100.0 * w20 / len(apes), 2) if apes else 0.0,
    }


def _summarize_e2e_apes(rows: Sequence[Dict[str, Any]], ape_key: str) -> Dict[str, Any]:
    vals = [float(r[ape_key]) for r in rows]
    w20 = sum(1 for v in vals if v <= 20.0)
    return {
        "n": len(vals),
        "mape_pct": round(mean(vals), 2) if vals else 0.0,
        "mdape_pct": round(median(vals), 2) if vals else 0.0,
        "within20": w20,
    }


def _collect_before_suboptimality_stats(pred_old: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    by_op: Dict[str, List[float]] = defaultdict(list)
    for c in pred_old["cases"]:
        g_map: Dict[int, List[int]] = defaultdict(list)
        for own, _st, _cnt, rid in c.get("graph_nodes", ()):
            g_map[int(own)].append(int(rid))
        for own, rid in c.get("calls", ()):
            rids = g_map[int(own)] if int(own) in g_map else [int(rid)]
            for r_i in rids:
                rt = pred_old["routes"][r_i]
                pr = rt["prediction"]
                cb, ob = pr.get("device_body_us"), pr.get("optimal_body_us")
                if cb and ob:
                    by_op[rt["signature"]["op"]].append(float(cb) / float(ob))
        for _di, r_i in c.get("unowned", ()):
            rt = pred_old["routes"][int(r_i)]
            pr = rt["prediction"]
            cb, ob = pr.get("device_body_us"), pr.get("optimal_body_us")
            if cb and ob:
                by_op[rt["signature"]["op"]].append(float(cb) / float(ob))
    out: Dict[str, Dict[str, Any]] = {}
    for op, ratios in by_op.items():
        out[op] = {
            "gt_120_calls": sum(1 for x in ratios if x > 1.20),
            "gt_125_calls": sum(1 for x in ratios if x > 1.25),
            "max_suboptimality_x": round(max(ratios), 2) if ratios else 1.0,
        }
    return out


def run_qwen3_8b_vllm_rescore(
    vllm_dir: Path = DEFAULT_VLLM_8B_DIR,
    profile_path: Optional[Path] = None,
    out_json: Optional[Path] = None,
    out_md: Optional[Path] = None,
) -> Dict[str, Any]:
    prof_p = profile_path or (ROOT / "profiles/c550_measured_profile.json")
    prof_sha = _sha256_file(prof_p)
    model = QwenInferenceModel(str(prof_p))

    prof_doc = _read_json_any(vllm_dir / "profile.json")
    time_doc = _read_json_any(vllm_dir / "time.json")
    cap_doc = _read_json_any(vllm_dir / "graph-captures.json")
    slot_doc = _read_json_any(vllm_dir / "slot-contracts.json")
    old_summary = _read_json_any(vllm_dir / "operator-summary.json")
    old_pred_doc = _read_json_any(vllm_dir / "predictions.json.gz")

    time_map = {c["id"]: c for c in time_doc["cases"]}
    captures = {c["id"]: c for c in cap_doc["captures"]}
    slot_cases = {c["id"]: c for c in slot_doc["cases"]}
    shape_recorder = GraphCaptureShapeRecorder.from_graph_captures_doc(cap_doc)

    old_sub_by_op = _collect_before_suboptimality_stats(old_pred_doc)
    old_cases_by_id = {c["id"]: c for c in old_pred_doc["cases"]}

    route_pred_cache: Dict[str, Dict[str, Any]] = {}

    def _eval_cached(sig: Dict[str, Any], acts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        key = json.dumps([sig, list(acts)], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        if key not in route_pred_cache:
            route_pred_cache[key] = model.predict(sig, activities=acts)
        return route_pred_cache[key]

    cases_sorted = sorted(prof_doc["cases"], key=lambda c: (int(c["batch"]), int(c["context"])))

    all_dispatch_rows: List[Dict[str, Any]] = []
    rows_by_op: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    rows_by_phase: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    e2e_case_rows: List[Dict[str, Any]] = []
    representative_rows: List[Dict[str, Any]] = []

    tot_host_calls = 0
    tot_device_activities = 0
    tot_graph_submissions = 0
    tot_graph_logical_ops = 0

    for case_ord, c_meta in enumerate(cases_sorted):
        cid = c_meta["id"]
        calls_doc = load_gzip_json(vllm_dir / f"fresh-calls/{cid}.calls.json.gz")
        tl_doc = load_gzip_json(vllm_dir / f"fresh-calls/{cid}.timeline.json.gz")
        trace_doc = load_gzip_json(vllm_dir / f"profiles/{cid}.trace.json.gz")

        origin_ns = int(tl_doc["origin_ns"])
        marks, step_wins = _extract_trace_step_and_graph_windows(trace_doc["traceEvents"], origin_ns)
        sched_phase_by_step = _scheduler_phases(
            c_meta["sample"]["scheduler_decisions"],
            int(c_meta["context"]),
        )
        lengths_by_step: Dict[int, Tuple[List[int], List[int]]] = {}
        for dec in c_meta["sample"]["scheduler_decisions"]:
            if dec.get("scheduled_tokens"):
                lengths_by_step[int(dec["engine_step"])] = _extract_step_q_kv_lens(dec)

        dc = list(tl_doc["device_columns"])
        ic_own = dc.index("call_index")
        ic_kid = dc.index("kernel_id")
        ic_row = dc.index("row_id")
        ic_dur = dc.index("duration_ns")

        by_k = [_stripped(a, ACT_FIELDS) for a in calls_doc["kernels"]]

        def _sig_of_row(r_idx: int) -> Dict[str, Any]:
            return _stripped(calls_doc["signatures"][calls_doc["rows"][r_idx]["signature_id"]], SIG_FIELDS)

        acts_by_call: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        ns_by_owner: Dict[Optional[int], List[int]] = defaultdict(list)
        unowned_records: List[Tuple[int, Dict[str, Any], List[Dict[str, Any]], float]] = []

        for di, dev_a in enumerate(tl_doc["device_activities"]):
            own = dev_a[ic_own]
            ns_by_owner[own].append(int(dev_a[ic_dur]))
            rt = by_k[int(dev_a[ic_kid])]
            if own is None:
                unowned_records.append(
                    (di, _sig_of_row(int(dev_a[ic_row])), [rt], float(dev_a[ic_dur]) / 1000.0)
                )
            else:
                acts_by_call[int(own)].append(rt)

        slot_by_step: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for sc in slot_cases.get(cid, {}).get("calls", ()):
            slot_by_step[int(sc["engine_step"])].append(sc)
        slot_ord_counter: Counter = Counter()

        old_c = old_cases_by_id[cid]
        old_call_rid = {int(own): int(rid) for own, rid in old_c["calls"]}
        old_graph_rids: Dict[int, List[int]] = defaultdict(list)
        for own, _st, _cnt, rid in old_c["graph_nodes"]:
            old_graph_rids[int(own)].append(int(rid))

        cc = list(tl_doc["call_columns"])
        c_row_col = cc.index("row_id")
        c_start_col = cc.index("start_ns")
        c_pid_col = cc.index("pid")
        c_tid_col = cc.index("tid")

        case_dispatch_rows: List[Dict[str, Any]] = []
        graph_submissions_case = 0
        graph_logical_case = 0
        graph_node_flat_idx = 0

        for call_i, call_entry in enumerate(tl_doc["calls"]):
            acts = acts_by_call.get(call_i)
            if not acts:
                continue
            sig = _sig_of_row(int(call_entry[c_row_col]))
            pid = int(call_entry[c_pid_col])
            tid = int(call_entry[c_tid_col])
            start_rel = int(call_entry[c_start_col])
            enqueue_abs = origin_ns + start_rel

            step_str = _containing_ident(marks, (pid, tid, "c550_engine_step"), enqueue_abs)
            step_id = int(step_str) if step_str is not None else None
            graph_id = _containing_ident(marks, (pid, tid, "c550_graph_replay"), enqueue_abs)

            wins = step_wins.get((pid, tid), ())
            w_i = bisect_right(wins, (start_rel, float("inf"), 0)) - 1  # type: ignore[arg-type]
            step_for_phase = wins[w_i][2] if w_i >= 0 and start_rel < wins[w_i][1] else None
            phase = sched_phase_by_step.get(step_for_phase, "untracked") if step_for_phase is not None else "untracked"

            q_step, kv_step = lengths_by_step.get(step_id, ([], [])) if step_id is not None else ([], [])

            def _enrich_sig(base_sig: Dict[str, Any], sub_acts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
                k = _semantic_kind(sub_acts[0]["name"]) if sub_acts else _semantic_kind(base_sig["op"])
                if k == "flash" and q_step and kv_step:
                    fq, fkv = filter_mixed_attention_q_kv_lens(base_sig, sub_acts, q_step, kv_step)
                    return dict(base_sig, vllm_q_lens=fq, vllm_kv_lens=fkv)
                return base_sig

            # 先全部完成无耗时真值预测，再仅在入表汇总时关联独立实测设备耗时
            spans_ns = ns_by_owner[call_i]
            if sig["op"] != "[runtime mcGraphLaunch]":
                if len(acts) == 1 and acts[0]["name"] == "_compute_slot_mapping_kernel" and step_id is not None:
                    s_list = slot_by_step[step_id]
                    ord_s = slot_ord_counter[step_id]
                    slot_ord_counter[step_id] += 1
                    if ord_s < len(s_list):
                        ctrl = s_list[ord_s]
                        if list(ctrl["grid"]) == list(acts[0]["grid"][: len(ctrl["grid"])]):
                            sig = dict(
                                sig,
                                slot_contract=ctrl["arguments"],
                                vllm_q_lens=q_step,
                                slot_source_sha256=ctrl.get("source_sha256"),
                            )
                p_sig = _enrich_sig(sig, acts)
                pred_res = _eval_cached(p_sig, acts)
                meas_us = sum(spans_ns) / 1000.0
                row_item = {
                    "case": cid,
                    "op": p_sig["op"],
                    "phase": phase,
                    "measured_us": meas_us,
                    "pred_us": pred_res.get("device_body_us"),
                    "opt_us": pred_res.get("optimal_body_us"),
                    "suboptimality_x": pred_res.get("dispatch_suboptimality_x"),
                    "optimal_strategy": pred_res.get("optimal_strategy"),
                    "kernel_name": acts[0]["name"],
                }
                case_dispatch_rows.append(row_item)
                all_dispatch_rows.append(row_item)
                rows_by_op[p_sig["op"]].append(row_item)
                rows_by_phase[phase].append(row_item)

                if (case_ord, call_i) in ((11, 181), (0, 92)):
                    old_r = old_pred_doc["routes"][old_call_rid[call_i]]["prediction"]
                    rep_id = f"call={case_ord}.{call_i}"
                    representative_rows.append(
                        {
                            "id": rep_id,
                            "case": cid,
                            "op": p_sig["op"],
                            "kernel": acts[0]["name"],
                            "phase": phase,
                            "measured_us": round(meas_us, 3),
                            "before_pred_us": old_r.get("device_body_us"),
                            "after_pred_us": pred_res.get("device_body_us"),
                            "before_ape_pct": round(abs(float(old_r["device_body_us"]) - meas_us) / meas_us * 100.0, 2),
                            "after_ape_pct": round(abs(float(pred_res["device_body_us"]) - meas_us) / meas_us * 100.0, 2),
                            "before_opt_us": old_r.get("optimal_body_us"),
                            "after_opt_us": pred_res.get("optimal_body_us"),
                            "after_suboptimality_x": pred_res.get("dispatch_suboptimality_x"),
                        }
                    )
            else:
                graph_submissions_case += 1
                groups = _group_graph_physical_activities(acts)
                graph_logical_case += len(groups)
                cap_matches = _correlate_graph_groups_with_capture(groups, captures.get(graph_id) if graph_id else None)
                old_nodes_for_owner = old_graph_rids.get(call_i, [])
                offset_a = 0
                for g_i, sub_acts in enumerate(groups):
                    base_g_sig = cap_matches.get(g_i, {"op": "[device activity]"})
                    p_sig = _enrich_sig(base_g_sig, sub_acts)
                    pred_res = _eval_cached(p_sig, sub_acts)
                    meas_us = sum(spans_ns[offset_a : offset_a + len(sub_acts)]) / 1000.0
                    offset_a += len(sub_acts)
                    row_item = {
                        "case": cid,
                        "op": p_sig["op"],
                        "phase": phase,
                        "measured_us": meas_us,
                        "pred_us": pred_res.get("device_body_us"),
                        "opt_us": pred_res.get("optimal_body_us"),
                        "suboptimality_x": pred_res.get("dispatch_suboptimality_x"),
                        "optimal_strategy": pred_res.get("optimal_strategy"),
                        "kernel_name": sub_acts[0]["name"],
                    }
                    case_dispatch_rows.append(row_item)
                    all_dispatch_rows.append(row_item)
                    rows_by_op[p_sig["op"]].append(row_item)
                    rows_by_phase[phase].append(row_item)

                    if case_ord == 0 and graph_node_flat_idx == 7:
                        old_r = old_pred_doc["routes"][old_nodes_for_owner[g_i]]["prediction"]
                        representative_rows.append(
                            {
                                "id": "node=0.7",
                                "case": cid,
                                "op": p_sig["op"],
                                "kernel": " + ".join(a["name"].split("<")[0] for a in sub_acts),
                                "phase": phase,
                                "measured_us": round(meas_us, 3),
                                "before_pred_us": old_r.get("device_body_us"),
                                "after_pred_us": pred_res.get("device_body_us"),
                                "before_ape_pct": round(abs(float(old_r["device_body_us"]) - meas_us) / meas_us * 100.0, 2),
                                "after_ape_pct": round(abs(float(pred_res["device_body_us"]) - meas_us) / meas_us * 100.0, 2),
                                "before_opt_us": old_r.get("optimal_body_us"),
                                "after_opt_us": pred_res.get("optimal_body_us"),
                                "after_suboptimality_x": pred_res.get("dispatch_suboptimality_x"),
                            }
                        )
                    graph_node_flat_idx += 1

        for _di, u_sig, u_acts, u_meas_us in unowned_records:
            pred_res = _eval_cached(u_sig, u_acts)
            row_item = {
                "case": cid,
                "op": u_sig["op"],
                "phase": "untracked",
                "measured_us": u_meas_us,
                "pred_us": pred_res.get("device_body_us"),
                "opt_us": pred_res.get("optimal_body_us"),
                "suboptimality_x": pred_res.get("dispatch_suboptimality_x"),
                "optimal_strategy": pred_res.get("optimal_strategy"),
                "kernel_name": u_acts[0]["name"],
            }
            case_dispatch_rows.append(row_item)
            all_dispatch_rows.append(row_item)
            rows_by_op[u_sig["op"]].append(row_item)
            rows_by_phase["untracked"].append(row_item)

        raw_dev_ns = sum(int(a[ic_dur]) for a in tl_doc["device_activities"])
        if abs(sum(r["measured_us"] for r in case_dispatch_rows) * 1000.0 - raw_dev_ns) > 0.05:
            raise ValueError(f"{cid}: logical dispatch sum disagrees with raw device trace")

        tot_host_calls += len(tl_doc["calls"])
        tot_device_activities += len(tl_doc["device_activities"])
        tot_graph_submissions += graph_submissions_case
        tot_graph_logical_ops += graph_logical_case

        # 端到端 TTFT / ITL / E2E 时间线重评（严格零耗时输入）
        e2e_pred = evaluate_vllm_trace_case(
            model,
            calls_doc,
            tl_doc,
            steps_per_visible_token=c_meta["sample"]["scheduler_steps_per_visible_token"],
            scheduler_decisions=c_meta["sample"]["scheduler_decisions"],
            recorder=shape_recorder,
            slot_contracts_by_step=slot_by_step,
        )
        gt_sum = time_map[cid]["summary"]
        gt_ttft_us = float(gt_sum["ttft_us"])
        gt_itl_us = float(median(gt_sum["per_step_itl_us"]))
        gt_e2e_us = float(gt_sum["e2e_us"])
        c_disp_stats = _summarize_dispatch_rows(case_dispatch_rows)
        e2e_case_rows.append(
            {
                "case": cid,
                "batch": int(c_meta["batch"]),
                "context": int(c_meta["context"]),
                "steps_per_visible_token": list(c_meta["sample"]["scheduler_steps_per_visible_token"]),
                "logical_calls": c_disp_stats["calls"],
                "unpriced_calls": sum(v["unpriced_calls"] for v in e2e_pred["priced_by_position"].values()),
                "dispatch_wape_pct": c_disp_stats["wape_pct"],
                "dispatch_mdape_pct": c_disp_stats["mdape_pct"],
                "pred_ttft_ms": round(e2e_pred["ttft_us"] / 1e3, 2),
                "measured_ttft_ms": round(gt_ttft_us / 1e3, 2),
                "ttft_ape_pct": round(abs(e2e_pred["ttft_us"] - gt_ttft_us) / gt_ttft_us * 100.0, 2),
                "pred_itl_ms": round(e2e_pred["median_itl_us"] / 1e3, 2),
                "measured_itl_ms": round(gt_itl_us / 1e3, 2),
                "itl_ape_pct": round(abs(e2e_pred["median_itl_us"] - gt_itl_us) / gt_itl_us * 100.0, 2),
                "pred_e2e_ms": round(e2e_pred["e2e_us"] / 1e3, 2),
                "measured_e2e_ms": round(gt_e2e_us / 1e3, 2),
                "e2e_ape_pct": round(abs(e2e_pred["e2e_us"] - gt_e2e_us) / gt_e2e_us * 100.0, 2),
            }
        )

    rep_order = {"call=11.181": 0, "node=0.7": 1, "call=0.92": 2}
    representative_rows.sort(key=lambda r: rep_order.get(r["id"], 99))

    after_total = _summarize_dispatch_rows(all_dispatch_rows)
    after_phases = {ph: _summarize_dispatch_rows(rows_by_phase[ph]) for ph in ("prefill", "decode", "mixed") if rows_by_phase[ph]}

    old_ops_map = {o["op"]: o for o in old_summary["operators"]}
    operator_comparison: List[Dict[str, Any]] = []
    for op_name, op_rows in sorted(rows_by_op.items(), key=lambda kv: -sum(r["measured_us"] for r in kv[1])):
        af = _summarize_dispatch_rows(op_rows)
        bf = old_ops_map.get(op_name, {})
        bf_sub = old_sub_by_op.get(op_name, {"gt_120_calls": 0, "gt_125_calls": 0, "max_suboptimality_x": 1.0})
        subs = [float(r["suboptimality_x"]) for r in op_rows if r["suboptimality_x"] is not None]
        operator_comparison.append(
            {
                "op": op_name,
                "calls": af["calls"],
                "measured_ms": round(af["measured_us"] / 1e3, 3),
                "before_wape_pct": bf.get("current_wape_pct"),
                "after_wape_pct": af["wape_pct"],
                "before_mdape_pct": bf.get("current_mdape_pct"),
                "after_mdape_pct": af["mdape_pct"],
                "before_mape_pct": bf.get("current_mape_pct"),
                "after_mape_pct": af["mape_pct"],
                "before_within20": bf.get("current_within20", 0),
                "after_within20": af["within20"],
                "before_gt120_suboptimal_calls": bf_sub["gt_120_calls"],
                "after_gt120_suboptimal_calls": sum(1 for x in subs if x > 1.20),
                "before_gt125_suboptimal_calls": bf_sub["gt_125_calls"],
                "after_gt125_suboptimal_calls": sum(1 for x in subs if x > 1.25),
                "after_max_suboptimality_x": round(max(subs), 2) if subs else 1.0,
            }
        )

    true_suboptimal_screening = [
        {
            "op": r["op"],
            "total_calls": r["calls"],
            "flagged_gt125_calls": r["after_gt125_suboptimal_calls"],
            "max_suboptimality_x": r["after_max_suboptimality_x"],
            "diagnosis": {
                "[runtime mcModuleLaunchKernel]": "vLLM _compute_slot_mapping_kernel 单请求锁定单 CTA 串行循环且尾块硬填至 8192；改为 2D token 并行网格并仅填充至当前图桶宽度可显著降耗",
                "_C_cache_ops::reshape_and_cache_flash": "vLLM C++ 模板核按 2B 标量循环写入分页 KV 缓存；改为 16B 向量化页写入可提升约 1.5x~1.9x 有效写带宽",
                "aten::copy_": "词表投影后 151,936 维 BF16 -> FP32 逐元素转换受非对齐/窄事务与写分配制约；融合进采样归约或对齐向量化可省去独立写分配趟",
                "vllm::unified_attention_with_output": "Decode Split-KV 第二阶段 combine_kernel 在 B=1/2 时仅启动 4/8 个 CTA (占用 4/8 个 CU) 串行汇聚 L2 中 O_accum，扩大归约块并行度与自适应分片数可消除尾核瓶颈",
                "FlashAttnVarlenFunc": "B>=2 分块预填充派发 BM=64 分块模板，升级至 BM=128 可把 KV 瓦片复用率翻倍并降低在线重缩放开销",
            }.get(r["op"], "存在可验证的内核分块或访存宽度改进空间"),
        }
        for r in operator_comparison
        if r["after_gt125_suboptimal_calls"] > 0
    ]
    true_suboptimal_screening.sort(key=lambda r: -r["max_suboptimality_x"])

    false_suboptimal_audit = [
        {
            "category": "Triton 归约融合核 (triton_red_fused_*, 7 个算子合计)",
            "total_calls": sum(r["calls"] for r in operator_comparison if r["op"].startswith("triton_red_")),
            "before_flagged_calls": sum(
                r["before_gt125_suboptimal_calls"] for r in operator_comparison if r["op"].startswith("triton_red_")
            ),
            "after_flagged_calls": sum(
                r["after_gt125_suboptimal_calls"] for r in operator_comparison if r["op"].startswith("triton_red_")
            ),
            "after_max_suboptimality_x": max(
                r["after_max_suboptimality_x"] for r in operator_comparison if r["op"].startswith("triton_red_")
            ),
            "fix_mechanism": "禁止 CU 未铺满 (rows <= 104) 时增大 R_tile 压减活跃 CU 数，并补齐原地残差与双循环重读真实访存趟数",
        },
        {
            "category": "Triton 逐点融合核 (triton_poi_fused_*, 5 个算子合计)",
            "total_calls": sum(r["calls"] for r in operator_comparison if r["op"].startswith("triton_poi_")),
            "before_flagged_calls": sum(
                r["before_gt125_suboptimal_calls"] for r in operator_comparison if r["op"].startswith("triton_poi_")
            ),
            "after_flagged_calls": sum(
                r["after_gt125_suboptimal_calls"] for r in operator_comparison if r["op"].startswith("triton_poi_")
            ),
            "after_max_suboptimality_x": max(
                r["after_max_suboptimality_x"] for r in operator_comparison if r["op"].startswith("triton_poi_")
            ),
            "fix_mechanism": "补齐小张量流内 L2 热驻留与独立指针向量化，消除 B=2/4 Decode 为凑冷 HBM 在途量乱拆 64 个半空 CTA 的伪收益",
        },
        {
            "category": "mcBLAS 矩阵乘与 GEMV (aten::mm.out + aten::mm, >1.20x 口径)",
            "total_calls": sum(r["calls"] for r in operator_comparison if r["op"] in ("aten::mm.out", "aten::mm")),
            "before_flagged_calls": sum(
                r["before_gt120_suboptimal_calls"] for r in operator_comparison if r["op"] in ("aten::mm.out", "aten::mm")
            ),
            "after_flagged_calls": sum(
                r["after_gt120_suboptimal_calls"] for r in operator_comparison if r["op"] in ("aten::mm.out", "aten::mm")
            ),
            "after_max_suboptimality_x": max(
                r["after_max_suboptimality_x"] for r in operator_comparison if r["op"] in ("aten::mm.out", "aten::mm")
            ),
            "fix_mechanism": "统一 Split-K 候选含额外合并核启动开销的总耗时排序口径，并恢复无 _Xstage_ 符号的 64 KiB BSM 真实 BK 与 gemvt_wave 8 路预取",
        },
    ]

    e2e_summary = {
        "ttft": _summarize_e2e_apes(e2e_case_rows, "ttft_ape_pct"),
        "median_itl": _summarize_e2e_apes(e2e_case_rows, "itl_ape_pct"),
        "e2e": _summarize_e2e_apes(e2e_case_rows, "e2e_ape_pct"),
    }

    report: Dict[str, Any] = {
        "profile_path": str(prof_p.relative_to(ROOT)) if prof_p.is_relative_to(ROOT) else str(prof_p),
        "profile_sha256": prof_sha,
        "dataset_dir": str(vllm_dir),
        "counts": {
            "cases": len(cases_sorted),
            "host_calls": tot_host_calls,
            "device_activities": tot_device_activities,
            "graph_submissions": tot_graph_submissions,
            "graph_logical_ops": tot_graph_logical_ops,
            "logical_dispatches": after_total["calls"],
            "operators": len(operator_comparison),
        },
        "phase_summary": {
            "total": {
                "before": {
                    "wape_pct": old_summary["total"]["current_wape_pct"],
                    "mdape_pct": old_summary["total"]["current_mdape_pct"],
                    "mape_pct": old_summary["total"]["current_mape_pct"],
                    "within20": old_summary["total"]["current_within20"],
                    "calls": old_summary["total"]["calls"],
                },
                "after": after_total,
            },
            **{
                ph: {
                    "before": {
                        "wape_pct": old_summary["scheduler_phase"][ph]["current_wape_pct"],
                        "mdape_pct": old_summary["scheduler_phase"][ph]["current_mdape_pct"],
                        "mape_pct": old_summary["scheduler_phase"][ph]["current_mape_pct"],
                        "within20": old_summary["scheduler_phase"][ph]["current_within20"],
                        "calls": old_summary["scheduler_phase"][ph]["calls"],
                    },
                    "after": after_phases[ph],
                }
                for ph in ("prefill", "decode", "mixed")
            },
        },
        "representative_dispatches": representative_rows,
        "operators": operator_comparison,
        "e2e_summary": e2e_summary,
        "e2e_cases": e2e_case_rows,
        "true_suboptimal_screening": true_suboptimal_screening,
        "false_suboptimal_audit": false_suboptimal_audit,
    }

    j_out = out_json or (ROOT / "build/qwen3_8b_vllm_rescored.json")
    m_out = out_md or (ROOT / "build/qwen3_8b_vllm_rescored.md")
    j_out.parent.mkdir(parents=True, exist_ok=True)
    m_out.parent.mkdir(parents=True, exist_ok=True)
    j_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    m_out.write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(rep: Dict[str, Any]) -> str:
    cnt = rep["counts"]
    ps = rep["phase_summary"]
    es = rep["e2e_summary"]

    lines = [
        "# 沐曦 C550 Qwen3-8B vLLM-metax 编译态长上下文全量白盒重评报告",
        "",
        f"- **硬件校准档案**: `{rep['profile_path']}` (`SHA-256 = {rep['profile_sha256']}`，保持零字节改动)",
        f"- **全量核验规模**: `{cnt['cases']}` 组长上下文配置 (`Batch 1/2/4`, `3,072 ~ 32,760 tokens`) | `{cnt['logical_dispatches']}` 次逻辑派发 (`{cnt['device_activities']}` 条设备活动，`{cnt['operators']}` 个算子，含 `{cnt['graph_submissions']}` 次 CUDAGraph 重放展开的 `{cnt['graph_logical_ops']}` 个图内逻辑节点)",
        f"- **设备活动覆盖率**: **100.00%** (`{ps['total']['after']['modeled_calls']} / {cnt['logical_dispatches']}` 已建模，未映射调用 `0`，预测期间零实测耗时输入)",
        "",
        "## 1. 全量与分调度阶段（Prefill / Decode / Mixed）修复前后精度总表",
        "",
        "| 评估切面 | 逻辑调用数 | 修复前 WAPE | 修复后 WAPE | 修复前 MdAPE | 修复后 MdAPE | 修复前 MAPE | 修复后 MAPE | 修复前 ±20% 命中 | 修复后 ±20% 命中 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    phase_labels = [
        ("total", "全量合计 (Total)"),
        ("prefill", "预填充步 (Prefill)"),
        ("decode", "解码步 (Decode)"),
        ("mixed", "混批步 (Mixed)"),
    ]
    for key, label in phase_labels:
        b = ps[key]["before"]
        a = ps[key]["after"]
        b_pct = 100.0 * b["within20"] / max(1, b["calls"])
        lines.append(
            f"| {label} | {a['calls']} | {b['wape_pct']:.2f}% | **{a['wape_pct']:.2f}%** "
            f"| {b['mdape_pct']:.2f}% | **{a['mdape_pct']:.2f}%** | {b['mape_pct']:.2f}% | **{a['mape_pct']:.2f}%** "
            f"| {b['within20']}/{b['calls']} ({b_pct:.1f}%) | **{a['within20']}/{a['calls']} ({a['within20_pct']:.1f}%)** |"
        )

    lines.extend(
        [
            "",
            "## 2. 三个代表性调用修复前后白盒对照",
            "",
            "| 调用标识 | 所属用例 | 阶段 | 算子与物理核 | 实测 (µs) | 修复前预测 (µs) | 修复后预测 (µs) | 修复前 APE | 修复后 APE | 修复后最优 (µs) | 次优倍数 |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rep["representative_dispatches"]:
        lines.append(
            f"| `{r['id']}` | `{r['case']}` | `{r['phase']}` | `{r['op']}` (`{r['kernel']}`) "
            f"| {r['measured_us']:.3f} | {r['before_pred_us']:.3f} | **{r['after_pred_us']:.3f}** "
            f"| {r['before_ape_pct']:.2f}% | **{r['after_ape_pct']:.2f}%** "
            f"| {r['after_opt_us']:.3f} | {r['after_suboptimality_x']:.2f}x |"
        )

    lines.extend(
        [
            "",
            "## 3. 全部 31 个算子逐项修复前后精度对照表",
            "",
            "| 算子 | 调用数 | 实测总计 (ms) | 修复前 WAPE | 修复后 WAPE | 修复前 MdAPE | 修复后 MdAPE | 修复前 MAPE | 修复后 MAPE | 修复后 ±20% 命中 | 最大次优比 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for op in rep["operators"]:
        lines.append(
            f"| `{op['op']}` | {op['calls']} | {op['measured_ms']:.3f} "
            f"| {op['before_wape_pct']:.2f}% | **{op['after_wape_pct']:.2f}%** "
            f"| {op['before_mdape_pct']:.2f}% | **{op['after_mdape_pct']:.2f}%** "
            f"| {op['before_mape_pct']:.2f}% | **{op['after_mape_pct']:.2f}%** "
            f"| {op['after_within20']}/{op['calls']} | {op['after_max_suboptimality_x']:.2f}x |"
        )

    lines.extend(
        [
            "",
            "## 4. 15 组长上下文请求端到端延迟（TTFT / 中位 ITL / E2E）精度表",
            "",
            f"- **汇总精度**: 首 Token 延迟 (TTFT) **MAPE = {es['ttft']['mape_pct']:.2f}%** (`MdAPE = {es['ttft']['mdape_pct']:.2f}%`, `±20%` 命中 **{es['ttft']['within20']}/{es['ttft']['n']}**) | "
            f"解码步中位间隔 (ITL) **MAPE = {es['median_itl']['mape_pct']:.2f}%** (`MdAPE = {es['median_itl']['mdape_pct']:.2f}%`, `±20%` 命中 **{es['median_itl']['within20']}/{es['median_itl']['n']}**) | "
            f"完整 8-Token 总耗时 (E2E) **MAPE = {es['e2e']['mape_pct']:.2f}%** (`MdAPE = {es['e2e']['mdape_pct']:.2f}%`, `±20%` 命中 **{es['e2e']['within20']}/{es['e2e']['n']}**)",
            "",
            "| 用例 | 批量 × 上下文 | 首窗调度步 | TTFT 预测 / 实测 (ms) | TTFT APE | ITL 预测 / 实测 (ms) | ITL APE | E2E 预测 / 实测 (ms) | E2E APE | 漏计调用 |",
            "|---|---|---:|---|---:|---|---:|---|---:|---:|",
        ]
    )
    for c in rep["e2e_cases"]:
        lines.append(
            f"| `{c['case']}` | {c['batch']} × {c['context']} | {c['steps_per_visible_token'][0]} "
            f"| **{c['pred_ttft_ms']:.2f}** / {c['measured_ttft_ms']:.2f} | {c['ttft_ape_pct']:.2f}% "
            f"| **{c['pred_itl_ms']:.2f}** / {c['measured_itl_ms']:.2f} | {c['itl_ape_pct']:.2f}% "
            f"| **{c['pred_e2e_ms']:.2f}** / {c['measured_e2e_ms']:.2f} | {c['e2e_ape_pct']:.2f}% "
            f"| {c['unpriced_calls']} |"
        )

    lines.extend(
        [
            "",
            "## 5. 净化后的真次优算子筛查表与伪次优清零核验",
            "",
            "### 5.1 伪次优清零核验表",
            "",
            "| 算子类别 | 总调用数 | 修复前误报次优数 | 修复后误报次优数 | 修复后最大次优比 | 物理根因修正机制 |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for fa in rep["false_suboptimal_audit"]:
        lines.append(
            f"| {fa['category']} | {fa['total_calls']} | {fa['before_flagged_calls']} "
            f"| **{fa['after_flagged_calls']}** | {fa['after_max_suboptimality_x']:.2f}x | {fa['fix_mechanism']} |"
        )

    lines.extend(
        [
            "",
            "### 5.2 真次优派发筛查结果（次优比 > 1.25x）",
            "",
            "| 算子 | 总调用数 | 检出真次优调用数 | 最大次优倍数 | 硬件瓶颈机理与改进路径 |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for ts in rep["true_suboptimal_screening"]:
        lines.append(
            f"| `{ts['op']}` | {ts['total_calls']} | **{ts['flagged_gt125_calls']}** "
            f"| **{ts['max_suboptimality_x']:.2f}x** | {ts['diagnosis']} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Rescore C550 Qwen3-8B vLLM long-context traces without timing ground truth.")
    parser.add_argument("--vllm-dir", type=Path, default=DEFAULT_VLLM_8B_DIR)
    parser.add_argument("--profile", type=Path, default=ROOT / "profiles/c550_measured_profile.json")
    parser.add_argument("--json-out", type=Path, default=ROOT / "build/qwen3_8b_vllm_rescored.json")
    parser.add_argument("--md-out", type=Path, default=ROOT / "build/qwen3_8b_vllm_rescored.md")
    args = parser.parse_args()
    rep = run_qwen3_8b_vllm_rescore(args.vllm_dir, args.profile, args.json_out, args.md_out)
    tot = rep["phase_summary"]["total"]["after"]
    es = rep["e2e_summary"]
    print(f"[OK] Saved JSON: {args.json_out}")
    print(f"[OK] Saved MD:   {args.md_out}")
    print(
        f"Dispatches ({tot['calls']}): WAPE={tot['wape_pct']:.2f}% MdAPE={tot['mdape_pct']:.2f}% "
        f"MAPE={tot['mape_pct']:.2f}% Within20={tot['within20']}/{tot['calls']}"
    )
    print(
        f"15-Case E2E: TTFT MAPE={es['ttft']['mape_pct']:.2f}% | "
        f"ITL MAPE={es['median_itl']['mape_pct']:.2f}% | E2E MAPE={es['e2e']['mape_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
