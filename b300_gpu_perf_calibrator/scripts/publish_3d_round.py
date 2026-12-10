"""Publish a 3-dimension operator evaluation JSON into build/operator_rounds/
so both /pipeline-3d and /operator-timeline display synchronized 3D pipelines.
"""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROUNDS_DIR = ROOT / "build" / "operator_rounds"
JOURNAL_PATH = ROOT / "build" / "operator_evidence" / "iteration-journal.json"


def _normalize_kineto_events(kernels, lane_name):
    if not kernels:
        return []
    starts = [float(k.get("start_us") or 0.0) for k in kernels]
    t0 = min(starts) if starts else 0.0
    out = []
    for k in kernels:
        rel_start = round(max(0.0, float(k.get("start_us") or 0.0) - t0), 3)
        dur = round(max(0.0, float(k.get("duration_us") or 0.0)), 3)
        out.append({
            "name": k.get("name", "kernel"),
            "lane_name": lane_name,
            "source": "device",
            "start_us": rel_start,
            "duration_us": dur,
            "details": {
                "grid": k.get("grid"),
                "block": k.get("block"),
                "registers_per_thread": k.get("registers_per_thread"),
                "shared_memory_bytes": k.get("shared_memory_bytes"),
                "occupancy_pct": k.get("occupancy_pct"),
            },
        })
    return out


def _build_predicted_events(dim1):
    pred_total = max(0.001, float(dim1.get("predicted_us") or 0.0))
    stages = dim1.get("stages") or []
    if not stages:
        return [{
            "name": dim1.get("dag") or "fused_kernel",
            "lane_name": "① 预测阶段包络",
            "start_us": 0.0,
            "duration_us": round(pred_total, 3),
            "details": {"bottleneck": dim1.get("bottleneck")},
        }]

    weights = []
    for idx, st in enumerate(stages):
        raw_tot = float(st.get("stage_total_us") or 0.0)
        launch = float(st.get("launch_sync_us") or 0.0)
        body_est = max(0.05, raw_tot - min(launch, raw_tot * 0.85)) if idx == 0 else max(0.05, raw_tot)
        weights.append(body_est)
    w_sum = sum(weights) or 1.0

    events = []
    cursor = 0.0
    for idx, st in enumerate(stages):
        slot = pred_total * (weights[idx] / w_sum)
        events.append({
            "name": f"{st.get('stage_id')}: {st.get('stage_name') or ''}",
            "lane_name": "① 预测阶段包络",
            "start_us": round(cursor, 3),
            "duration_us": round(slot, 3),
            "details": {
                "grid_blocks": st.get("grid_blocks"),
                "hbm_bytes": st.get("hbm_bytes"),
                "effective_hbm_bw_gbs": st.get("effective_hbm_bw_gbs"),
                "mem_net_us": st.get("mem_net_us"),
                "comp_net_us": st.get("comp_net_us"),
                "dominant_compute_unit": st.get("dominant_compute_unit"),
            },
        })
        mem_u = float(st.get("mem_net_us") or 0.0)
        comp_u = float(st.get("comp_net_us") or 0.0)
        max_sub = max(slot, mem_u, comp_u, 0.001)
        scale = slot / max_sub
        if mem_u > 0:
            events.append({
                "name": f"HBM {int(st.get('hbm_bytes') or 0)}B @ {st.get('effective_hbm_bw_gbs')}GB/s",
                "lane_name": "① 预测访存 (LSU/HBM)",
                "start_us": round(cursor, 3),
                "duration_us": round(min(slot, mem_u * scale), 3),
                "details": {"raw_mem_net_us": mem_u, "hbm_bytes": st.get("hbm_bytes")},
            })
        if comp_u > 0:
            events.append({
                "name": f"{st.get('dominant_compute_unit') or 'compute'} ({comp_u:.3f}µs)",
                "lane_name": "① 预测计算单元",
                "start_us": round(cursor, 3),
                "duration_us": round(min(slot, comp_u * scale), 3),
                "details": {"raw_comp_net_us": comp_u, "work_by_unit": st.get("work_by_unit")},
            })
        cursor += slot
    return events


def publish_round(src_json: Path, round_id: str, description: str):
    raw = json.loads(src_json.read_text(encoding="utf-8"))
    rows = raw.get("rows") or []
    cases = []
    prec_ok_cnt = 0
    beat_eager_cnt = 0

    for r in rows:
        cid = r["case_id"]
        d1 = r.get("dim1_predictor") or {}
        d2 = (r.get("dim2_existing_pytorch") or {}).get("implementations") or {}
        d3 = r.get("dim3_strategy_maca") or r.get("dim3_strategy_impl") or {}

        pred_us = float(d1.get("predicted_us") or 0.0)
        hand_us = float(d3.get("median_us") or 0.0)
        hand_ok = d3.get("precision_ok", True) is not False
        if hand_ok:
            prec_ok_cnt += 1

        eager_us = float((d2.get("pytorch_eager") or {}).get("median_us") or 0.0)
        if hand_ok and eager_us > 0 and hand_us < eager_us:
            beat_eager_cnt += 1

        comp_events = []
        for ikey, lane_lbl in (
            ("torch_compile", "② torch.compile (Inductor)"),
            ("torch_compile_inductor", "② torch.compile (Inductor)"),
            ("vllm_custom", "② vLLM 定制算子"),
            ("pytorch_native_opt", "② 原生最优 API"),
            ("pytorch_eager", "② PyTorch Eager"),
        ):
            if ikey in d2 and not d2[ikey].get("unavailable"):
                comp_events.extend(_normalize_kineto_events(d2[ikey].get("kernels"), lane_lbl))

        prec_eval = []
        cands = []
        for ikey, im in d2.items():
            if im.get("unavailable"):
                continue
            ok = im.get("precision_ok", True) is not False
            err = float(im.get("max_err") or 0.0)
            prec_eval.append({
                "implementation": ikey,
                "within_tolerance": ok,
                "max_abs_diff": err,
                "outside": 0 if ok else 1,
            })
            if im.get("median_us"):
                cands.append({
                    "name": ikey,
                    "median_us": round(float(im["median_us"]), 3),
                    "correct": ok,
                    "max_abs_diff": err,
                })
        prec_eval.append({
            "implementation": "strategy_maca",
            "within_tolerance": hand_ok,
            "max_abs_diff": float(d3.get("max_err") or 0.0),
            "outside": 0 if hand_ok else 1,
        })
        cands.append({
            "name": "strategy_maca",
            "median_us": round(hand_us, 3),
            "correct": hand_ok,
            "max_abs_diff": float(d3.get("max_err") or 0.0),
        })

        qualified = [c for c in cands if c["correct"] and c["median_us"] > 0]
        fastest = min(qualified, key=lambda c: c["median_us"]) if qualified else {"name": "strategy_maca", "median_us": hand_us, "correct": hand_ok}
        rank = 1 + sum(1 for c in qualified if c["median_us"] < hand_us)
        ape = round(abs(pred_us - hand_us) / hand_us * 100.0, 2) if hand_us > 0 else None

        cases.append({
            "case_id": cid,
            "op": r.get("archetype") or cid,
            "domain": "llm_inference",
            "dtype": "bf16",
            "shapes": r.get("inputs") or {"shape": r.get("shape_desc")},
            "new_shape": True,
            "contract": {
                "code": r.get("code") or r.get("source") or "",
                "inputs": r.get("inputs", {}),
                "outputs": r.get("outputs", {}),
            },
            "prediction": {
                "predicted_us": round(pred_us, 3),
                "policy": {
                    "DAG": d1.get("dag"),
                    "瓶颈": d1.get("bottleneck"),
                    "策略": d1.get("strategy"),
                    "驻留资源": d1.get("occupancy"),
                },
                "events": _build_predicted_events(d1),
            },
            "actual": {
                "events": _normalize_kineto_events(d3.get("kernels"), "③ 按策略手写核 (C550)"),
                "comparison_events": comp_events,
                "samples_us": [round(hand_us, 3)],
                "details": {
                    "三维度汇总": {
                        "预测_T_hat_us": round(pred_us, 3),
                        "手写策略核_T_meas_us": round(hand_us, 3),
                        "预测相对手写APE_pct": ape,
                        "最快合格实现": f"{fastest['name']} ({fastest['median_us']} µs)",
                        "手写核有效带宽_GBs": d3.get("achieved_hbm_bw_gbs"),
                    }
                },
            },
            "precision_evaluation": prec_eval,
            "strategy_evaluation": {
                "selected": "strategy_maca",
                "implemented_as_selected": True,
                "rank": rank,
                "qualified": len(qualified),
                "fastest": fastest,
                "candidates": cands,
            },
            "analysis": (
                f"{cid} ({r.get('shape_desc', '')}): 预测 T_hat={pred_us:.3f} µs ({d1.get('dag')}, {d1.get('bottleneck')}), "
                f"按策略手写核 T_meas={hand_us:.3f} µs (APE={ape}%), 最快合格实现={fastest['name']} ({fastest['median_us']} µs)."
            ),
        })

    ROUNDS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ROUNDS_DIR / f"{round_id}.json"
    out_payload = {
        "round_id": round_id,
        "device": raw.get("device", "MetaX C550"),
        "description": description,
        "summary": f"共 {len(cases)} 个算子完成三维度闭环实测：{prec_ok_cnt}/{len(cases)} 精度通过，{beat_eager_cnt}/{len(cases)} 严格快于 PyTorch Eager。",
        "contract_count": len(cases),
        "cases": cases,
    }
    out_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if JOURNAL_PATH.is_file():
        journal = json.loads(JOURNAL_PATH.read_text(encoding="utf-8"))
    else:
        journal = {}
    new_journal = {round_id: description}
    for k, v in journal.items():
        if k != round_id:
            new_journal[k] = v
    JOURNAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    JOURNAL_PATH.write_text(json.dumps(new_journal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[PUBLISHED] {out_path} ({len(cases)} cases)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--round-id", required=True)
    ap.add_argument("--desc", required=True)
    args = ap.parse_args()
    publish_round(args.src, args.round_id, args.desc)


if __name__ == "__main__":
    main()
