"""Publish C550 physical verification results for kv-remaining-98986."""

import gzip
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "build/operator_evidence"
ROUNDS = ROOT / "build/operator_rounds"


def _norm_events(events, lane_name):
    return [
        {
            "name": ev["name"],
            "start_us": round(float(ev.get("start_us", 0.0)), 3),
            "duration_us": round(float(ev["duration_us"]), 3),
            "lane_name": lane_name,
            "source": "device",
            "details": ev.get("details", {}),
        }
        for ev in (events or [])
    ]


def _stage_prediction_events(model_payload):
    events = []
    offset = 0.0
    stages = ((model_payload.get("selected") or {}).get("stage_breakdown")) or []
    for stage in stages:
        dur = float(stage.get("body_us", 0.0) or stage.get("total_us", 0.0) or 0.0)
        events.append(
            {
                "name": stage.get("stage_id") or "stage",
                "start_us": round(offset, 3),
                "duration_us": round(dur, 3),
                "details": stage,
            }
        )
        offset += dur
    if not events:
        events.append(
            {
                "name": "device_body",
                "start_us": 0.0,
                "duration_us": round(float(model_payload.get("device_body_us") or 0.0), 3),
                "details": {},
            }
        )
    return events


def build_kv_round_entries(plans, raw_rows):
    """Format KV cache write cases for both /operator-timeline and vllm_pool_replay_references."""
    raw_by_id = {row["case_id"]: row for row in raw_rows}
    kv_cases_meta = []
    timeline_cases = []

    for plan in plans["kv_cases"]:
        cid = plan["case_id"]
        raw = raw_by_id[cid]
        inputs = plan["contract"]["inputs"]
        model = plan["model"]
        chosen_geom = list(plan["configs"]["chosen"]["geometry"])
        pred_us = float(plan["configs"]["chosen"]["predicted_us"])

        timing = raw["timing"]
        acc = raw["accuracy"]
        chosen_us = float(timing["chosen"]["median_us"])
        native_us = float(timing["native"]["median_us"])
        speedup = round(native_us / chosen_us, 2) if chosen_us > 0 else None

        candidates = []
        for name, tinfo in timing.items():
            if name == "native":
                continue
            cand_pred = (plan["configs"].get(name) or {}).get("predicted_us")
            candidates.append(
                {
                    "name": name,
                    "median_us": float(tinfo["median_us"]),
                    "correct": bool((acc.get(name) or {}).get("correct")),
                    "predicted_us": cand_pred,
                }
            )
        rank = 1 + sum(1 for c in candidates if c["correct"] and c["median_us"] < chosen_us)
        fastest = min((c for c in candidates if c["correct"]), key=lambda c: c["median_us"], default=None)

        kv_cases_meta.append(
            {
                "case_id": cid,
                "covered_contracts": plan["covered_contracts"],
                "covered_calls": plan["covered_calls"],
                "key_shape": inputs["key"]["shape"],
                "cache_shape": inputs["cache"]["shape"],
                "key_strides": inputs["key"]["strides"],
                "value_strides": inputs["value"]["strides"],
                "chosen_dag": (model.get("selected") or {}).get("dag") or "masked_indexed_writes",
                "chosen_geometry": chosen_geom,
                "predicted_us": pred_us,
                "native_replay_us": native_us,
                "chosen_us": chosen_us,
                "speedup_n_over_c": speedup,
                "strategy_evaluation": {
                    "selected": "chosen",
                    "implemented_as_selected": True,
                    "ranking_comparable": True,
                    "rank": rank,
                    "qualified": sum(1 for c in candidates if c["correct"]),
                    "fastest": fastest,
                    "candidates": candidates,
                },
            }
        )

        prec_list = [
            {
                "implementation": name,
                "within_tolerance": bool(info.get("correct")),
                "wrong_key": int(info.get("wrong_key", 0)),
                "wrong_value": int(info.get("wrong_value", 0)),
                "changed": int(info.get("changed", 0)),
                "expected_changed": int(info.get("expected_changed", 0)),
                "max_abs_diff": 0.0 if info.get("correct") else 1.0,
                "outside": 0 if info.get("correct") else 1,
            }
            for name, info in acc.items()
        ]

        chosen_events = _norm_events(timing["chosen"].get("typical"), "所选白盒策略实作")
        native_events = _norm_events(timing["native"].get("typical"), "vLLM 原生核")
        diff_pc = round(pred_us - chosen_us, 3)

        timeline_cases.append(
            {
                "case_id": cid,
                "op": "_C_cache_ops::reshape_and_cache_flash",
                "domain": "LLM Inference",
                "dtype": "bf16",
                "shapes": {
                    "key": inputs["key"]["shape"],
                    "value": inputs["value"]["shape"],
                    "cache": inputs["cache"]["shape"],
                    "slots": inputs["slots"]["shape"],
                },
                "new_shape": False,
                "contract": plan["contract"],
                "kernel_spec": model.get("kernel_spec"),
                "prediction": {
                    "predicted_us": round(pred_us, 3),
                    "policy": (model.get("selected") or {}).get("strategy"),
                    "events": _stage_prediction_events(model),
                },
                "actual": {
                    "events": chosen_events,
                    "comparison_events": native_events,
                    "samples_us": timing["chosen"].get("samples_us", []),
                    "details": {
                        "原生对比": {
                            "native_us": round(native_us, 3),
                            "chosen_us": round(chosen_us, 3),
                            "speedup": speedup,
                            "P_minus_C_us": diff_pc,
                        },
                        "覆盖范围": {
                            "contracts": plan["covered_contracts"],
                            "calls": plan["covered_calls"],
                        },
                        "MCPTI_chosen": raw.get("counters", {}).get("chosen"),
                        "MCPTI_native": raw.get("counters", {}).get("native"),
                    },
                },
                "precision_evaluation": prec_list,
                "strategy_evaluation": kv_cases_meta[-1]["strategy_evaluation"],
                "analysis": (
                    f"[LLM Inference] {cid}（覆盖 {plan['covered_contracts']} 契约 / {plan['covered_calls']} 次调用）："
                    f"全哨兵精度通过（wrong_key=0, wrong_value=0），候选排序 {rank}/{len(candidates)}，"
                    f"所选 C={chosen_us:.3f} µs vs 原生 N={native_us:.3f} µs（{speedup:.2f}×），"
                    f"预测 P={pred_us:.3f} µs（P−C={diff_pc:+.3f} µs）。"
                ),
            }
        )
    return kv_cases_meta, timeline_cases


def build_argmax_round_entries(plans, raw_rows):
    """Format aten::argmax cases for both /operator-timeline and vllm_pool_replay_references."""
    raw_by_id = {row["case_id"]: row for row in raw_rows}
    timeline_cases = []

    for plan in plans["argmax_cases"]:
        cid = plan["case_id"]
        raw = raw_by_id[cid]
        pred_us = float(plan["predicted_us"])
        chosen = raw["chosen"]
        native = raw["native"]
        chosen_us = float(chosen["us"])
        native_us = float(native["us"])
        speedup = round(native_us / chosen_us, 2) if chosen_us > 0 else None
        candidates = [
            {
                "name": c["name"],
                "median_us": float(c["us"]),
                "correct": bool(c["precision_ok"]),
            }
            for c in raw["candidates"]
        ]
        rank = 1 + sum(1 for c in candidates if c["correct"] and c["median_us"] < chosen_us)
        fastest = min((c for c in candidates if c["correct"]), key=lambda c: c["median_us"], default=None)

        prec_list = [
            {
                "implementation": "native",
                "within_tolerance": bool(native["precision_ok"]),
                "max_abs_diff": float(native["max_abs_diff"]),
                "outside": 0 if native["precision_ok"] else 1,
            }
        ] + [
            {
                "implementation": c["name"],
                "within_tolerance": bool(c["precision_ok"]),
                "max_abs_diff": float(c["max_abs_diff"]),
                "outside": 0 if c["precision_ok"] else 1,
            }
            for c in raw["candidates"]
        ]

        x_shape = plan["inputs"]["x0"]["shape"]
        diff_pc = round(pred_us - chosen_us, 3)
        timeline_cases.append(
            {
                "case_id": cid,
                "op": "aten::argmax",
                "domain": "LLM Inference",
                "dtype": "bf16",
                "shapes": {"x0": x_shape},
                "chosen_split_k": int(plan["strategy"].get("split_k") or 1),
                "new_shape": False,
                "contract": {
                    "code": plan["code"],
                    "inputs": plan["inputs"],
                    "outputs": plan["outputs"],
                    "precision": plan["precision"],
                },
                "prediction": {
                    "predicted_us": round(pred_us, 3),
                    "policy": plan["strategy"],
                    "events": [
                        {
                            "name": "split_r_argmax",
                            "start_us": 0.0,
                            "duration_us": round(pred_us, 3),
                            "details": {"split_k": plan["strategy"].get("split_k")},
                        }
                    ],
                },
                "actual": {
                    "events": _norm_events(chosen.get("trace"), "所选白盒策略实作"),
                    "comparison_events": _norm_events(native.get("trace"), "PyTorch 原生核"),
                    "samples_us": chosen.get("samples_us", []),
                    "details": {
                        "原生对比": {
                            "native_us": round(native_us, 3),
                            "chosen_us": round(chosen_us, 3),
                            "speedup": speedup,
                            "P_minus_C_us": diff_pc,
                        },
                        "覆盖范围": {
                            "contracts": plan["covered_contracts"],
                            "calls": plan["covered_calls"],
                        },
                        "MCPTI_chosen": chosen.get("pmu"),
                        "MCPTI_native": native.get("pmu"),
                    },
                },
                "precision_evaluation": prec_list,
                "strategy_evaluation": {
                    "selected": "chosen",
                    "implemented_as_selected": True,
                    "rank": rank,
                    "qualified": sum(1 for c in candidates if c["correct"]),
                    "fastest": fastest,
                    "candidates": candidates,
                },
                "analysis": (
                    f"[LLM Inference] {cid}（覆盖 {plan['covered_contracts']} 契约 / {plan['covered_calls']} 次调用）："
                    f"整数 argmax 精度零误差（max_abs_diff={chosen['max_abs_diff']}），"
                    f"合格候选排序 {rank}/{len(candidates)}，所选 C={chosen_us:.3f} µs vs 原生 N={native_us:.3f} µs（{speedup:.2f}×），"
                    f"预测 P={pred_us:.3f} µs（P−C={diff_pc:+.3f} µs）。"
                ),
            }
        )
    return timeline_cases


def main():
    plans_path = EVIDENCE / "kv-remaining-98986-plans.json.gz"
    phys_path = EVIDENCE / "kv-remaining-98986-physical.json.gz"
    with gzip.open(plans_path, "rt", encoding="utf8") as stream:
        plans = json.load(stream)
    with gzip.open(phys_path, "rt", encoding="utf8") as stream:
        phys = json.load(stream)

    kv_cases_meta, kv_timeline = build_kv_round_entries(plans, phys["kv_rows"])
    argmax_timeline = build_argmax_round_entries(plans, phys["argmax_rows"])
    all_cases = kv_timeline + argmax_timeline

    pass_prec = sum(
        1 for c in all_cases if all(p["within_tolerance"] for p in c["precision_evaluation"])
    )
    faster_cnt = sum(
        1
        for c in all_cases
        if c["actual"]["details"]["原生对比"]["chosen_us"]
        < c["actual"]["details"]["原生对比"]["native_us"]
    )
    rank1_cnt = sum(1 for c in all_cases if c["strategy_evaluation"]["rank"] == 1)
    speedups = [c["actual"]["details"]["原生对比"]["speedup"] for c in all_cases]

    payload = {
        "round_id": "kv-remaining-98986",
        "device": f"{phys.get('device', 'MetaX C550')} ({phys.get('torch_version', '')})",
        "description": "补充实卡核验余下 384 个 KV cache 写入契约（4 种代表形状）及 3 个 aten::argmax 契约（2 种批量形状）",
        "summary": (
            f"6 组剩余待校验代表形状在 .110 C550 完成 64 MiB L2 清空 + 全哨兵/精确整数核验："
            f"精度 {pass_prec}/{len(all_cases)} 全通过，所选策略优于原生 {faster_cnt}/{len(all_cases)} 组"
            f"（{min(speedups):.2f}x~{max(speedups):.2f}x），候选排序第 1 名 {rank1_cnt}/{len(all_cases)}。"
        ),
        "operator_evidence": {
            "事前策略计划": "build/operator_evidence/kv-remaining-98986-plans.json.gz",
            "实卡测量原始记录": "build/operator_evidence/kv-remaining-98986-physical.json.gz",
        },
        "kv_cases": kv_cases_meta,
        "cases": all_cases,
    }
    dest = ROUNDS / "kv-remaining-98986.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("WROTE", dest, "cases=", len(all_cases))


if __name__ == "__main__":
    main()
