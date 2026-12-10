#!/usr/bin/env python3
"""沐曦 C550 Qwen3-4B 真实推理轨迹（短中序列 4 组 + 长上下文 12 组）逐调用与端到端时间线重评脚本。

评估内容（严格零耗时真值输入、只读读取 C550_probe 原始轨迹）：
1. 布局对照微探针 9 组实验 (layout-control/layout-measurements.json)：
   验证联合输入-输出物理连续轴判定与强制行连续核内重排预测精度；
2. 原四组短中序列请求 (128~2,048 tokens, 83,612 次 ATen 设备调用)：
   对比原基线与升级物理模型的逐调用精度及 TTFT / TPOT / 8-Token 总耗时；
3. 新增 12 组长上下文请求 (3,072~12,288 tokens, Batch 1/2/4, 250,728 次 ATen 设备调用)：
   验证 TensorIterator 32 位有符号字节偏移溢出递归二分、非对齐矩阵读写与行归约回退物理建模，
   核验直接触发设备调用覆盖率 (250,728 / 250,728 = 100%)、逐调用误差及相邻单 Token 边界跳变复现。
"""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from perf_modeler.core.host_device_timeline import HostDeviceKernelEvent
from perf_modeler.validation.qwen_inference_model import QwenInferenceModel

_TORCH_TO_C10_DTYPE = {
    "torch.float32": "float",
    "torch.bfloat16": "c10::BFloat16",
    "torch.float16": "c10::Half",
    "torch.float64": "double",
    "torch.int64": "long int",
    "torch.int32": "int",
    "torch.bool": "bool",
}


def _load_json(path: Path) -> Any:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _stage_position(stage_name: str) -> Optional[int]:
    if stage_name == "qwen/prefill":
        return 1
    if stage_name.startswith("qwen/decode/"):
        return 1 + int(stage_name.split("/")[-1])
    return None


def _group_owners(timeline: Dict[str, Any]) -> Tuple[Dict[Tuple[int, int], List[int]], Counter]:
    cols = timeline["device_columns"]
    owner_col, kernel_col = cols.index("call_index"), cols.index("kernel_id")
    row_col, duration_col = cols.index("row_id"), cols.index("duration_ns")
    routes: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    durations: Counter = Counter()
    for event_id, activity in enumerate(timeline["device_activities"]):
        owner = activity[owner_col]
        owner_key = (int(activity[row_col]), int(owner) if owner is not None else -1 - event_id)
        routes[owner_key].append(int(activity[kernel_col]))
        durations[owner_key] += int(activity[duration_col])
    return routes, durations


def _point_err(pred_us: float, actual_us: float) -> Dict[str, float]:
    err = pred_us - actual_us
    return {
        "predicted_us": round(pred_us, 3),
        "measured_us": round(actual_us, 3),
        "error_us": round(err, 3),
        "signed_pct": round(100.0 * err / actual_us, 2),
        "ape_pct": 100.0 * abs(err) / actual_us,
    }


def _agg_err(points: List[Dict[str, float]]) -> Dict[str, Any]:
    if not points:
        return {"n": 0}
    apes = [p["ape_pct"] for p in points]
    act_sum = sum(p["measured_us"] for p in points)
    err_sum = sum(p["error_us"] for p in points)
    abs_err_sum = sum(abs(p["error_us"]) for p in points)
    w20 = sum(1 for a in apes if a <= 20.0)
    return {
        "n": len(apes),
        "mape_pct": round(mean(apes), 2),
        "mdape_pct": round(median(apes), 2),
        "wape_pct": round(100.0 * abs_err_sum / max(1e-9, act_sum), 2),
        "within20_count": w20,
        "within20_pct": round(100.0 * w20 / len(apes), 2),
        "signed_total_pct": round(100.0 * err_sum / max(1e-9, act_sum), 2),
    }


def _summarize_groups(gmap: Dict[str, List[Dict[str, float]]]) -> List[Dict[str, Any]]:
    rows_out = []
    for k_name, pts in gmap.items():
        act_s = sum(p["measured_us"] for p in pts)
        prd_s = sum(p["predicted_us"] for p in pts)
        rows_out.append({
            "name": k_name,
            "actual_ms": round(act_s / 1000.0, 2),
            "predicted_ms": round(prd_s / 1000.0, 2),
            "abs_error_ms": round(sum(abs(p["error_us"]) for p in pts) / 1000.0, 2),
            **_agg_err(pts),
        })
    return sorted(rows_out, key=lambda r: -r["abs_error_ms"])


def _evaluate_layout_control(model: QwenInferenceModel, layout_path: Path) -> List[Dict[str, Any]]:
    if not layout_path.exists():
        return []
    raw = _load_json(layout_path)
    out_rows: List[Dict[str, Any]] = []
    for case in raw.get("cases", []):
        inp = case["input"]
        outp = case["output"]
        dev0 = case["device_only"][0]
        sig = {
            "op": "aten::mul.Tensor",
            "input_dims": [inp["shape"], []],
            "input_types": [_TORCH_TO_C10_DTYPE[inp["dtype"]], "double"],
            "input_strides": [inp["stride"], []],
            "concrete_inputs": ["", ""],
        }
        act_meta = [{
            "kind": "kernel",
            "name": dev0["name"],
            "grid": dev0["grid"],
            "block": dev0["block"],
            "bytes": None,
        }]
        pred = model.predict(sig, activities=act_meta, output_strides=outp["stride"])
        body_us = float(pred["device_body_us"])
        meas_us = float(case["device_sum_per_call_us"])
        out_rows.append({
            "length": int(case["length"]),
            "mode": case["mode"],
            "input_stride": inp["stride"],
            "output_stride": outp["stride"],
            "kernel_symbol": dev0["name"].split("<")[0],
            "measured_device_us": round(meas_us, 2),
            "predicted_device_us": round(body_us, 2),
            "ape_pct": round(abs(body_us - meas_us) / meas_us * 100.0, 2),
        })
    return out_rows


def _evaluate_cohort_dirs(
    model: QwenInferenceModel,
    cohort_dirs: Sequence[Tuple[str, Path]],
    route_pred_cache: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    all_samples: List[Dict[str, float]] = []
    by_family_pts: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    by_op_pts: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    request_cases: List[Dict[str, Any]] = []
    stream_only_cases: List[Dict[str, Any]] = []

    total_aten_calls = 0
    total_device_activities = 0
    total_device_owners = 0
    unpriced_calls = 0
    unpriced_actual_us = 0.0
    priced_actual_us = 0.0
    priced_pred_us = 0.0
    unpriced_by_op: Dict[str, Counter] = defaultdict(Counter)
    prefill_op_totals_by_case: Dict[str, Dict[str, Dict[str, float]]] = {}

    for cohort_name, c_dir in cohort_dirs:
        contract = _load_json(c_dir / "route-contract.json.gz")
        timing = _load_json(c_dir / "time.json")
        baseline_req = _load_json(c_dir / "request-scores.json")
        calls_dir = c_dir / "fresh-calls"

        timing_by_case = {c["id"]: c for c in timing["cases"]}
        baseline_req_by_case = {c["case"]: c for c in baseline_req["cases"]}

        for c_entry in contract["cases"]:
            cid = c_entry["case"]
            sigs = c_entry["signatures"]
            kerns = c_entry["kernels"]

            trace = _load_json(calls_dir / f"{cid}.calls.json.gz")
            timeline = _load_json(calls_dir / f"{cid}.timeline.json.gz")
            total_aten_calls += int(trace.get("aten_calls", 0))
            owner_routes, owner_durations = _group_owners(timeline)

            obs_times_us: Dict[Tuple[int, Tuple[int, ...]], List[float]] = defaultdict(list)
            for (r_id, own_id), kid_list in owner_routes.items():
                obs_times_us[(r_id, tuple(kid_list))].append(owner_durations[(r_id, own_id)] / 1000.0)

            route_body_lookup: Dict[Tuple[int, Tuple[int, ...]], Tuple[float, float, List[float]]] = {}
            step_stream_sum_us: Counter = Counter()
            prefill_ops: Dict[str, Dict[str, float]] = defaultdict(lambda: {"actual_ms": 0.0, "predicted_ms": 0.0, "calls": 0})

            for route in c_entry["routes"]:
                sig = {k: v for k, v in sigs[route["signature_id"]].items() if k != "id"}
                acts = [{k: v for k, v in kerns[i].items() if k != "id"} for i in route["kernel_ids"]]
                ckey = json.dumps([sig, acts], sort_keys=True, separators=(",", ":"))
                if ckey not in route_pred_cache:
                    route_pred_cache[ckey] = model.predict(sig, component=route["component"], activities=acts)
                pred = route_pred_cache[ckey]
                r_tuple = (int(route["row_id"]), tuple(int(x) for x in route["kernel_ids"]))
                times = obs_times_us[r_tuple]
                n_calls = len(times)
                n_sub = max(1, len(route["kernel_ids"]))
                pos = int(route["position"])
                op_name = str(sig["op"])

                total_device_owners += n_calls
                total_device_activities += n_calls * len(route["kernel_ids"])
                sum_t = sum(times)

                if pred.get("device_body_us") is None or pred.get("stream_total_us") is None:
                    unpriced_calls += n_calls
                    unpriced_actual_us += sum_t
                    unpriced_by_op[op_name]["calls"] += n_calls
                    unpriced_by_op[op_name]["actual_us"] += sum_t
                    if pos == 1:
                        prefill_ops[op_name]["actual_ms"] += sum_t / 1000.0
                        prefill_ops[op_name]["calls"] += n_calls
                    continue

                body_us = float(pred["device_body_us"])
                stream_us = float(pred["stream_total_us"])
                raw_subs = pred.get("sub_kernel_body_us") or []
                sub_bodies = (
                    [float(x) for x in raw_subs]
                    if len(raw_subs) == n_sub
                    else [body_us / float(n_sub)] * n_sub
                )
                route_body_lookup[r_tuple] = (body_us, stream_us, sub_bodies)
                step_stream_sum_us[pos] += stream_us * n_calls
                priced_actual_us += sum_t
                priced_pred_us += body_us * n_calls

                if pos == 1:
                    prefill_ops[op_name]["actual_ms"] += sum_t / 1000.0
                    prefill_ops[op_name]["predicted_ms"] += (body_us * n_calls) / 1000.0
                    prefill_ops[op_name]["calls"] += n_calls

                pts = [_point_err(body_us, t_val) for t_val in times if t_val > 0.0]
                all_samples.extend(pts)
                by_family_pts[str(pred["family"])].extend(pts)
                by_op_pts[op_name].extend(pts)

            prefill_op_totals_by_case[cid] = dict(prefill_ops)

            row_pos_map = {
                idx: _stage_position(r_obj["stage"])
                for idx, r_obj in enumerate(trace["rows"])
            }
            call_owner_routes: Dict[int, Tuple[int, Tuple[int, ...]]] = {}
            unowned_by_pos: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = defaultdict(list)
            for (r_id, own_id), kid_list in owner_routes.items():
                rk = (r_id, tuple(kid_list))
                if own_id >= 0:
                    call_owner_routes[own_id] = rk
                else:
                    p_un = row_pos_map.get(r_id)
                    if p_un is not None:
                        unowned_by_pos[p_un].append(rk)

            step_events: Dict[int, List[HostDeviceKernelEvent]] = defaultdict(list)
            step_pending_meta: Counter = Counter()
            for call_idx, call_rec in enumerate(timeline["calls"]):
                r_id = int(call_rec[0])
                pos_c = row_pos_map.get(r_id)
                if pos_c is None:
                    continue
                owned_rk = call_owner_routes.get(call_idx)
                if owned_rk is not None and owned_rk in route_body_lookup:
                    _, _, sub_bodies = route_body_lookup[owned_rk]
                    step_events[pos_c].append(
                        HostDeviceKernelEvent(
                            body_us=sub_bodies[0],
                            preceding_metadata_calls=int(step_pending_meta[pos_c]),
                        )
                    )
                    step_pending_meta[pos_c] = 0
                    for sb in sub_bodies[1:]:
                        step_events[pos_c].append(HostDeviceKernelEvent(body_us=sb, preceding_metadata_calls=0))
                else:
                    step_pending_meta[pos_c] += 1

            for pos_u, rk_list in unowned_by_pos.items():
                for rk in rk_list:
                    if rk in route_body_lookup:
                        b_us, _, _ = route_body_lookup[rk]
                        step_events[pos_u].append(HostDeviceKernelEvent(body_us=b_us, preceding_metadata_calls=0))

            t_case = timing_by_case[cid]
            raw_stage_samples = [s["stage_us"] for s in t_case["samples"]]
            num_steps = len(raw_stage_samples[0])
            actual_step_med_us = [median(x[i] for x in raw_stage_samples) for i in range(num_steps)]
            actual_e2e_med_us = median(s["batch_elapsed_us"] for s in t_case["samples"])

            tl_step_results = [
                model.predict_step_timeline(
                    step_events[p_i],
                    trailing_metadata_calls=int(step_pending_meta[p_i]),
                    is_prefill_first_step=(p_i == 1),
                )
                for p_i in range(1, num_steps + 1)
            ]
            pred_tl_steps_us = [res.predicted_wall_us for res in tl_step_results]
            pred_stream_steps_us = [float(step_stream_sum_us[p_i]) for p_i in range(1, num_steps + 1)]

            request_cases.append({
                "case": cid,
                "cohort": cohort_name,
                "batch": int(t_case["batch"]),
                "context": int(t_case["context"]),
                "baseline_ttft_ms": round(baseline_req_by_case[cid]["ttft"]["predicted_us"] / 1000.0, 2),
                "baseline_tpot_ms": round(baseline_req_by_case[cid]["median_itl"]["predicted_us"] / 1000.0, 2),
                "baseline_e2e_ms": round(baseline_req_by_case[cid]["e2e"]["predicted_us"] / 1000.0, 2),
                "stream_only_ttft_ms": round(pred_stream_steps_us[0] / 1000.0, 2),
                "stream_only_tpot_ms": round(median(pred_stream_steps_us[1:]) / 1000.0, 2),
                "stream_only_e2e_ms": round(sum(pred_stream_steps_us) / 1000.0, 2),
                "ttft": _point_err(pred_tl_steps_us[0], actual_step_med_us[0]),
                "median_itl": _point_err(median(pred_tl_steps_us[1:]), median(actual_step_med_us[1:])),
                "e2e": _point_err(sum(pred_tl_steps_us), actual_e2e_med_us),
                "prefill_regime": tl_step_results[0].bottleneck_regime,
                "decode_regime": tl_step_results[1].bottleneck_regime,
                "decode_step2_breakdown_ms": {
                    "predicted_wall_ms": round(tl_step_results[1].predicted_wall_us / 1000.0, 2),
                    "gpu_busy_ms": round(tl_step_results[1].gpu_busy_us / 1000.0, 2),
                    "host_dispatch_total_ms": round(tl_step_results[1].host_dispatch_total_us / 1000.0, 2),
                    "exposed_host_starvation_ms": round(tl_step_results[1].exposed_host_starvation_us / 1000.0, 2),
                    "exposed_cp_gap_ms": round(tl_step_results[1].exposed_cp_gap_us / 1000.0, 2),
                },
            })
            stream_only_cases.append({
                "case": cid,
                "batch": int(t_case["batch"]),
                "context": int(t_case["context"]),
                "ttft": _point_err(pred_stream_steps_us[0], actual_step_med_us[0]),
                "median_itl": _point_err(median(pred_stream_steps_us[1:]), median(actual_step_med_us[1:])),
                "e2e": _point_err(sum(pred_stream_steps_us), actual_e2e_med_us),
            })

    request_cases.sort(key=lambda c: (c["batch"], c["context"]))
    stream_only_cases.sort(key=lambda c: (c["batch"], c["context"]))

    total_actual_us = priced_actual_us + unpriced_actual_us
    per_call_priced = _agg_err(all_samples)
    per_call_summary = {
        **per_call_priced,
        "aten_calls": total_aten_calls,
        "device_activities": total_device_activities,
        "device_owners": total_device_owners,
        "unpriced_calls": unpriced_calls,
        "actual_priced_ms": round(priced_actual_us / 1000.0, 2),
        "predicted_priced_ms": round(priced_pred_us / 1000.0, 2),
        "unpriced_actual_ms": round(unpriced_actual_us / 1000.0, 2),
        "total_actual_ms": round(total_actual_us / 1000.0, 2),
        "time_coverage_pct": round(100.0 * priced_actual_us / max(1e-9, total_actual_us), 2),
        "unpriced_by_op": [
            {"op": op_k, "calls": int(cnt["calls"]), "actual_ms": round(cnt["actual_us"] / 1000.0, 2)}
            for op_k, cnt in sorted(unpriced_by_op.items(), key=lambda x: -x[1]["actual_us"])
        ],
    }

    timeline_req_agg = {
        metric: _agg_err([c[metric] for c in request_cases])
        for metric in ("ttft", "median_itl", "e2e")
    }
    stream_req_agg = {
        metric: _agg_err([c[metric] for c in stream_only_cases])
        for metric in ("ttft", "median_itl", "e2e")
    }
    return {
        "per_call": per_call_summary,
        "timeline_aggregate": timeline_req_agg,
        "stream_aggregate": stream_req_agg,
        "cases": request_cases,
        "by_family": _summarize_groups(by_family_pts),
        "by_op": _summarize_groups(by_op_pts),
        "prefill_op_totals_by_case": prefill_op_totals_by_case,
    }


def _evaluate_boundary_recheck(
    long_eval: Dict[str, Any],
    recheck_path: Path,
) -> Dict[str, Any]:
    if not recheck_path.exists():
        return {}
    raw = _load_json(recheck_path)
    by_ctx_samples: Dict[int, List[float]] = defaultdict(list)
    for row in raw.get("rows", []):
        by_ctx_samples[int(row["context"])].append(float(row["ttft_us"]))

    case_by_ctx = {c["context"]: c for c in long_eval["cases"] if c["batch"] == 1}
    points_out: List[Dict[str, Any]] = []
    for ctx in sorted(by_ctx_samples):
        med_us = median(by_ctx_samples[ctx])
        c_obj = case_by_ctx.get(ctx)
        if c_obj is None:
            continue
        pred_us = float(c_obj["ttft"]["predicted_us"])
        prior_ms = float(c_obj["baseline_ttft_ms"])
        points_out.append({
            "context": ctx,
            "interleaved_measured_ttft_ms": round(med_us / 1000.0, 2),
            "prior_predicted_ttft_ms": prior_ms,
            "upgraded_predicted_ttft_ms": round(pred_us / 1000.0, 2),
            "prior_ape_pct": round(abs(prior_ms * 1000.0 - med_us) / med_us * 100.0, 2),
            "upgraded_ape_pct": round(abs(pred_us - med_us) / med_us * 100.0, 2),
        })

    pts_map = {p["context"]: p for p in points_out}
    prefill_ops = long_eval["prefill_op_totals_by_case"]
    deltas_out: List[Dict[str, Any]] = []
    for left_ctx, right_ctx in ((4096, 4097), (8191, 8192), (8192, 8193)):
        if left_ctx not in pts_map or right_ctx not in pts_map:
            continue
        lp, rp = pts_map[left_ctx], pts_map[right_ctx]
        l_ops = prefill_ops.get(f"B1_S{left_ctx}", {})
        r_ops = prefill_ops.get(f"B1_S{right_ctx}", {})
        top_op_deltas = []
        for op_k in sorted(set(l_ops) | set(r_ops)):
            act_d = r_ops.get(op_k, {}).get("actual_ms", 0.0) - l_ops.get(op_k, {}).get("actual_ms", 0.0)
            prd_d = r_ops.get(op_k, {}).get("predicted_ms", 0.0) - l_ops.get(op_k, {}).get("predicted_ms", 0.0)
            if abs(act_d) >= 20.0 or abs(prd_d) >= 20.0:
                top_op_deltas.append({
                    "op": op_k,
                    "measured_delta_ms": round(act_d, 2),
                    "predicted_delta_ms": round(prd_d, 2),
                })
        top_op_deltas.sort(key=lambda x: -abs(x["measured_delta_ms"]))
        deltas_out.append({
            "pair": f"1x{left_ctx} -> 1x{right_ctx}",
            "measured_ttft_delta_ms": round(rp["interleaved_measured_ttft_ms"] - lp["interleaved_measured_ttft_ms"], 2),
            "prior_ttft_delta_ms": round(rp["prior_predicted_ttft_ms"] - lp["prior_predicted_ttft_ms"], 2),
            "upgraded_ttft_delta_ms": round(rp["upgraded_predicted_ttft_ms"] - lp["upgraded_predicted_ttft_ms"], 2),
            "top_operator_deltas": top_op_deltas,
        })
    return {"points": points_out, "boundary_deltas": deltas_out}


def _build_markdown(payload: Dict[str, Any]) -> str:
    layout_results = payload["layout_control_verification"]
    base_pc = payload["per_call_comparison"]["baseline"]
    up_pc = payload["per_call_comparison"]["upgraded"]
    req_comp = payload["request_level_comparison"]
    base_req = req_comp["baseline_aggregate"]
    stream_req = req_comp["upgraded_stream_sum_aggregate"]
    tl_req = req_comp["upgraded_host_device_timeline_aggregate"]

    md_lines = [
        "# 沐曦 C550 Qwen3-4B (BF16) 短中序列与长上下文端到端重评报告",
        "",
        "## 1. 布局对照微探针实测验证 (`layout-control/layout-measurements.json`)",
        "",
        "| 序列长度 K | 物理布局模式 | 输入步幅 | 输出步幅 | 派发核函数模板 | 实测设备耗时 (us) | 预测设备耗时 (us) | APE (%) |",
        "| ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
    ]
    for lr in layout_results:
        md_lines.append(
            f"| {lr['length']} | `{lr['mode']}` | `{lr['input_stride']}` | `{lr['output_stride']}` | "
            f"`{lr['kernel_symbol']}` | {lr['measured_device_us']:.2f} | **{lr['predicted_device_us']:.2f}** | {lr['ape_pct']:.2f}% |"
        )

    md_lines.extend([
        "",
        "## 2. 原四组短中序列请求端到端耗时对比（128–2,048 tokens, 83,612 次调用）",
        "",
        f"- **首 Token (TTFT) MAPE**：原基线 `{base_req['ttft']['mape_pct']:.2f}%` $\\rightarrow$ 升级流累加 `{stream_req['ttft']['mape_pct']:.2f}%` $\\rightarrow$ **升级主机-设备时间线 `{tl_req['ttft']['mape_pct']:.2f}%`**（`{tl_req['ttft']['within20_count']}/{tl_req['ttft']['n']}` 落入 `±20%`）",
        f"- **后续 Token 间隔 (TPOT) MAPE**：原基线 `{base_req['median_itl']['mape_pct']:.2f}%` $\\rightarrow$ 升级流累加 `{stream_req['median_itl']['mape_pct']:.2f}%` $\\rightarrow$ **升级主机-设备时间线 `{tl_req['median_itl']['mape_pct']:.2f}%`**（`{tl_req['median_itl']['within20_count']}/{tl_req['median_itl']['n']}` 落入 `±20%`）",
        f"- **完整 8 Token 请求总耗时 MAPE**：原基线 `{base_req['e2e']['mape_pct']:.2f}%` $\\rightarrow$ 升级流累加 `{stream_req['e2e']['mape_pct']:.2f}%` $\\rightarrow$ **升级主机-设备时间线 `{tl_req['e2e']['mape_pct']:.2f}%`**（`{tl_req['e2e']['within20_count']}/{tl_req['e2e']['n']}` 落入 `±20%`）",
        "",
        "| 批量 × 输入长度 | 首 Token (TTFT, ms：原基线 / 流累加 / **升级时间线** / 实测) | TPOT (ms) | 8 Token 总耗时 (ms) | Decode 主导体制 |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for rc in req_comp["cases"]:
        label = f"{rc['batch']} × {rc['context']}"
        ttft_act, ttft_tl = rc["ttft"]["measured_us"] / 1000.0, rc["ttft"]["predicted_us"] / 1000.0
        tpot_act, tpot_tl = rc["median_itl"]["measured_us"] / 1000.0, rc["median_itl"]["predicted_us"] / 1000.0
        e2e_act, e2e_tl = rc["e2e"]["measured_us"] / 1000.0, rc["e2e"]["predicted_us"] / 1000.0
        md_lines.append(
            f"| `{label}` | {rc['baseline_ttft_ms']:.2f} / {rc['stream_only_ttft_ms']:.2f} / **{ttft_tl:.2f}** / {ttft_act:.2f} "
            f"| {rc['baseline_tpot_ms']:.2f} / {rc['stream_only_tpot_ms']:.2f} / **{tpot_tl:.2f}** / {tpot_act:.2f} "
            f"| {rc['baseline_e2e_ms']:.2f} / {rc['stream_only_e2e_ms']:.2f} / **{e2e_tl:.2f}** / {e2e_act:.2f} "
            f"| `{rc['decode_regime']}` |"
        )

    md_lines.extend([
        "",
        "| 模型版本 (短中序列 83,612 次调用) | 计价覆盖率 | ±20% 命中数 (命中率) | MdAPE | MAPE | WAPE |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| 原基线 (`device-scores.json`) | 100.00% ({base_pc['n']}/{base_pc['n']}) | {base_pc['within20_count']} ({base_pc['within20_pct']:.2f}%) | {base_pc['mdape_pct']:.2f}% | {base_pc['mape_pct']:.2f}% | {base_pc['wape_pct']:.2f}% |",
        f"| **升级物理模型** | **{up_pc['time_coverage_pct']:.2f}% ({up_pc['n']}/{up_pc['device_owners']})** | **{up_pc['within20_count']} ({up_pc['within20_pct']:.2f}%)** | **{up_pc['mdape_pct']:.2f}%** | **{up_pc['mape_pct']:.2f}%** | **{up_pc['wape_pct']:.2f}%** |",
    ])

    long_sec = payload.get("long_context_evaluation")
    if long_sec:
        lp_base_req = long_sec["prior_baseline"]["request"]
        lp_base_pc = long_sec["prior_baseline"]["per_call"]
        lp_base_all = lp_base_pc["all_calls_unpriced_as_zero"]
        lp_tl_req = long_sec["upgraded_host_device_timeline_aggregate"]
        lp_up_pc = long_sec["per_call_upgraded"]

        md_lines.extend([
            "",
            "## 3. 新增 12 组长上下文请求端到端与逐调用对比（3,072–12,288 tokens, Batch 1/2/4, 250,728 次调用）",
            "",
            "| 评估指标 | 前版模型 (`combined.json`) | **升级物理模型（零参数微调盲测）** |",
            "| :--- | ---: | ---: |",
            f"| 直接设备调用计价数 / 总数 | `{lp_base_pc['n']} / {lp_base_pc['device_owners']}` (漏计 `{lp_base_pc['unpriced_calls']}` 次) | **`{lp_up_pc['n']} / {lp_up_pc['device_owners']}` (漏计 `{lp_up_pc['unpriced_calls']}` 次)** |",
            f"| 已计价设备耗时覆盖率 | `{lp_base_pc['time_coverage_pct']:.2f}%` | **`{lp_up_pc['time_coverage_pct']:.2f}%`** |",
            f"| 全量 250,728 次调用 WAPE / MdAPE / MAPE | `{lp_base_all['wape_pct']:.2f}%` / `{lp_base_all['mdape_pct']:.2f}%` / `{lp_base_all['mape_pct']:.2f}%` | **`{lp_up_pc['wape_pct']:.2f}%` / `{lp_up_pc['mdape_pct']:.2f}%` / `{lp_up_pc['mape_pct']:.2f}%`** |",
            f"| 全量 250,728 次调用 ±20% 命中率 | `{lp_base_all['within20_pct']:.2f}%` (`{lp_base_all['within20']}`) | **`{lp_up_pc['within20_pct']:.2f}%` (`{lp_up_pc['within20_count']}`)** |",
            f"| 12 组首 Token (TTFT) MAPE / MdAPE (±20% 命中) | `{lp_base_req['ttft']['mape_pct']:.2f}%` / `{lp_base_req['ttft']['mdape_pct']:.2f}%` (`{lp_base_req['ttft']['within20']}/12`) | **`{lp_tl_req['ttft']['mape_pct']:.2f}%` / `{lp_tl_req['ttft']['mdape_pct']:.2f}%` (`{lp_tl_req['ttft']['within20_count']}/12`)** |",
            f"| 12 组后续 Token 间隔 (TPOT) MAPE / MdAPE (±20% 命中) | `{lp_base_req['median_itl']['mape_pct']:.2f}%` / `{lp_base_req['median_itl']['mdape_pct']:.2f}%` (`{lp_base_req['median_itl']['within20']}/12`) | **`{lp_tl_req['median_itl']['mape_pct']:.2f}%` / `{lp_tl_req['median_itl']['mdape_pct']:.2f}%` (`{lp_tl_req['median_itl']['within20_count']}/12`)** |",
            f"| 12 组完整 8 Token 总耗时 MAPE / MdAPE (±20% 命中) | `{lp_base_req['e2e']['mape_pct']:.2f}%` / `{lp_base_req['e2e']['mdape_pct']:.2f}%` (`{lp_base_req['e2e']['within20']}/12`) | **`{lp_tl_req['e2e']['mape_pct']:.2f}%` / `{lp_tl_req['e2e']['mdape_pct']:.2f}%` (`{lp_tl_req['e2e']['within20_count']}/12`)** |",
            "",
            "### 12 组长上下文逐请求明细（前版预测 / **升级预测** / 真机实测）",
            "",
            "| 批量 × 输入长度 | 首 Token (TTFT, s) | TTFT APE | 后续 Token 间隔 (TPOT, ms) | TPOT APE | 8 Token 总耗时 (s) | E2E APE |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for lc in long_sec["cases"]:
            lbl = f"{lc['batch']} × {lc['context']}"
            ttft_p0 = lc["baseline_ttft_ms"] / 1000.0
            ttft_p1 = lc["ttft"]["predicted_us"] / 1e6
            ttft_ac = lc["ttft"]["measured_us"] / 1e6
            tpot_p0 = lc["baseline_tpot_ms"]
            tpot_p1 = lc["median_itl"]["predicted_us"] / 1000.0
            tpot_ac = lc["median_itl"]["measured_us"] / 1000.0
            e2e_p0 = lc["baseline_e2e_ms"] / 1000.0
            e2e_p1 = lc["e2e"]["predicted_us"] / 1e6
            e2e_ac = lc["e2e"]["measured_us"] / 1e6
            md_lines.append(
                f"| `{lbl}` | {ttft_p0:.3f} / **{ttft_p1:.3f}** / {ttft_ac:.3f} | **{lc['ttft']['ape_pct']:.2f}%** "
                f"| {tpot_p0:.1f} / **{tpot_p1:.1f}** / {tpot_ac:.1f} | **{lc['median_itl']['ape_pct']:.2f}%** "
                f"| {e2e_p0:.3f} / **{e2e_p1:.3f}** / {e2e_ac:.3f} | **{lc['e2e']['ape_pct']:.2f}%** |"
            )

        recheck = long_sec.get("boundary_recheck", {})
        if recheck.get("boundary_deltas"):
            md_lines.extend([
                "",
                "### 相邻单 Token 边界交错复测对比 (`boundary-recheck.json`)",
                "",
                "| 相邻边界对 | 交错复测实测 TTFT 差值 (ms) | 前版预测 TTFT 差值 (ms) | **升级物理模型 TTFT 差值 (ms)** |",
                "| :--- | ---: | ---: | ---: |",
            ])
            for bd in recheck["boundary_deltas"]:
                md_lines.append(
                    f"| `{bd['pair']}` | {bd['measured_ttft_delta_ms']:+.2f} | {bd['prior_ttft_delta_ms']:+.2f} | **{bd['upgraded_ttft_delta_ms']:+.2f}** |"
                )

        md_lines.extend([
            "",
            "### 长上下文 250,728 次调用按算子族分解",
            "",
            "| 算子族 | 调用次数 | ±20% 命中率 | MdAPE | MAPE | WAPE | 实测总和 (ms) | 预测总和 (ms) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for fam in long_sec["by_family"]:
            md_lines.append(
                f"| `{fam['name']}` | {fam['n']} | {fam['within20_pct']:.2f}% ({fam['within20_count']}/{fam['n']}) | "
                f"{fam['mdape_pct']:.2f}% | {fam['mape_pct']:.2f}% | {fam['wape_pct']:.2f}% | "
                f"{fam['actual_ms']:.2f} | {fam['predicted_ms']:.2f} |"
            )

    return "\n".join(md_lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Rescore Qwen3-4B C550 short/medium and long-context replay metrics.")
    parser.add_argument(
        "--replay-dir",
        default=os.path.join(os.environ.get("C550_ARCHIVE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "build/qwen3-4b-replay"),
    )
    parser.add_argument(
        "--long-context-dir",
        default=os.path.join(os.environ.get("C550_ARCHIVE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "build/qwen3-4b-long-context"),
    )
    parser.add_argument("--profile", default=os.path.join(ROOT, "profiles", "c550_measured_profile.json"))
    parser.add_argument("--json-out", default=os.path.join(ROOT, "build", "qwen3_4b_replay_rescored.json"))
    parser.add_argument("--md-out", default=os.path.join(ROOT, "build", "qwen3_4b_replay_rescored.md"))
    args = parser.parse_args()

    t0 = time.time()
    replay_dir = Path(args.replay_dir)
    baseline_dev = _load_json(replay_dir / "device-scores.json")
    baseline_req = _load_json(replay_dir / "request-scores.json")

    model = QwenInferenceModel(args.profile)
    layout_results = _evaluate_layout_control(model, replay_dir / "layout-control" / "layout-measurements.json")

    route_pred_cache: Dict[str, Dict[str, Any]] = {}
    short_eval = _evaluate_cohort_dirs(model, [("short_medium", replay_dir)], route_pred_cache)

    long_dir = Path(args.long_context_dir)
    long_payload: Optional[Dict[str, Any]] = None
    if long_dir.exists() and (long_dir / "route-contract.json.gz").exists():
        cohorts: List[Tuple[str, Path]] = [("initial", long_dir)]
        if (long_dir / "extended" / "route-contract.json.gz").exists():
            cohorts.append(("extended", long_dir / "extended"))
        long_eval = _evaluate_cohort_dirs(model, cohorts, route_pred_cache)
        prior_combined = _load_json(long_dir / "combined.json") if (long_dir / "combined.json").exists() else {"all": {}}
        recheck_res = _evaluate_boundary_recheck(long_eval, long_dir / "boundary-recheck.json")
        long_payload = {
            "prior_baseline": prior_combined.get("all", {}),
            "per_call_upgraded": long_eval["per_call"],
            "upgraded_stream_sum_aggregate": long_eval["stream_aggregate"],
            "upgraded_host_device_timeline_aggregate": long_eval["timeline_aggregate"],
            "cases": long_eval["cases"],
            "boundary_recheck": recheck_res,
            "by_family": long_eval["by_family"],
            "by_op": long_eval["by_op"],
        }

    elapsed = round(time.time() - t0, 2)
    payload: Dict[str, Any] = {
        "elapsed_seconds": elapsed,
        "layout_control_verification": layout_results,
        "per_call_comparison": {
            "baseline": {
                "n": baseline_dev["per_call"]["n"],
                "mape_pct": round(baseline_dev["per_call"]["mape_pct"], 2),
                "mdape_pct": round(baseline_dev["per_call"]["mdape_pct"], 2),
                "wape_pct": round(baseline_dev["per_call"]["wape_pct"], 2),
                "within20_count": baseline_dev["per_call"]["within20"],
                "within20_pct": round(100.0 * baseline_dev["per_call"]["within20"] / baseline_dev["per_call"]["n"], 2),
            },
            "upgraded": short_eval["per_call"],
        },
        "request_level_comparison": {
            "baseline_aggregate": {
                k: {
                    "mape_pct": round(baseline_req["aggregate"][k]["mape_pct"], 2),
                    "mdape_pct": round(baseline_req["aggregate"][k]["mdape_pct"], 2),
                }
                for k in ("ttft", "median_itl", "e2e")
            },
            "upgraded_stream_sum_aggregate": short_eval["stream_aggregate"],
            "upgraded_host_device_timeline_aggregate": short_eval["timeline_aggregate"],
            "cases": short_eval["cases"],
        },
        "by_family": short_eval["by_family"],
        "by_op": short_eval["by_op"],
    }
    if long_payload is not None:
        payload["long_context_evaluation"] = long_payload

    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    md_text = _build_markdown(payload)
    with open(args.md_out, "w", encoding="utf-8") as f:
        f.write(md_text)

    spc = short_eval["per_call"]
    stl = short_eval["timeline_aggregate"]
    print(f"[OK] Saved Qwen3-4B rescored report -> {args.json_out} ({elapsed}s)")
    print(
        f"Short/Medium (4 cases, N={spc['n']}): unpriced={spc['unpriced_calls']}, "
        f"within20={spc['within20_pct']:.2f}%, MdAPE={spc['mdape_pct']:.2f}%, WAPE={spc['wape_pct']:.2f}% | "
        f"TTFT={stl['ttft']['mape_pct']:.2f}%, TPOT={stl['median_itl']['mape_pct']:.2f}%, E2E={stl['e2e']['mape_pct']:.2f}%"
    )
    if long_payload is not None:
        lpc = long_payload["per_call_upgraded"]
        ltl = long_payload["upgraded_host_device_timeline_aggregate"]
        print(
            f"Long-Context (12 cases, N={lpc['n']}/{lpc['device_owners']}): "
            f"unpriced={lpc['unpriced_calls']} (coverage={lpc['time_coverage_pct']:.2f}%), "
            f"within20={lpc['within20_pct']:.2f}%, MdAPE={lpc['mdape_pct']:.2f}%, WAPE={lpc['wape_pct']:.2f}% | "
            f"TTFT={ltl['ttft']['mape_pct']:.2f}% ({ltl['ttft']['within20_count']}/12), "
            f"TPOT={ltl['median_itl']['mape_pct']:.2f}% ({ltl['median_itl']['within20_count']}/12), "
            f"E2E={ltl['e2e']['mape_pct']:.2f}% ({ltl['e2e']['within20_count']}/12)"
        )
        for lc in long_payload["cases"]:
            print(
                f"  {lc['case']:9s} TTFT={lc['ttft']['predicted_us']/1e6:6.3f}/{lc['ttft']['measured_us']/1e6:6.3f}s ({lc['ttft']['ape_pct']:5.2f}%) | "
                f"TPOT={lc['median_itl']['predicted_us']/1e3:6.2f}/{lc['median_itl']['measured_us']/1e3:6.2f}ms ({lc['median_itl']['ape_pct']:5.2f}%) | "
                f"E2E={lc['e2e']['predicted_us']/1e6:6.3f}/{lc['e2e']['measured_us']/1e6:6.3f}s ({lc['e2e']['ape_pct']:5.2f}%)"
            )


if __name__ == "__main__":
    main()
