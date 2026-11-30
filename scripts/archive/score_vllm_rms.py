"""Publish the same-card RMSNorm strategy, direct native comparison and Kineto activities."""

import argparse
from pathlib import Path
from hashlib import sha256
from statistics import mean, median

from source_operator_round import ROOT, read_json, write_json


def typical(trials):
    durations = [sum(event["duration_us"] for event in inv) for inv in trials]
    middle = median(durations)
    index = min(range(len(trials)), key=lambda i: abs(durations[i] - middle))
    return trials[index]


def publish(plans_path, raw_path, round_id):
    plans, raw = read_json(plans_path), read_json(raw_path)
    cases, comparisons, unsupported = [], [], []
    for plan, actual in zip(plans["cases"], raw["rows"], strict=True):
        rows, width = plan["rows"], plan["width"]
        if "reason" in actual:
            unsupported.append({"rows": rows, "width": width, "reason": actual["reason"]})
            continue
        p = plan["P_us"]
        n, c = (actual["device_us"][k] for k in ("native", "candidate"))
        cid = plan.get("capture_id") or f"rms_{rows}x{width}"
        fused = "output_aliases" in plan
        opname = "fused_add_rms_norm" if fused else "rms_norm"
        numeric = actual["accuracy"].values()
        if fused:
            numeric = [q[field] for q in numeric for field in ("x", "residual")]
        ok = all(q["outside_tolerance"] == 0 for q in numeric)
        comparisons.append(
            {
                "case_id": cid,
                "rank": plan.get("rank"),
                "op": opname,
                "output_aliases": plan.get("output_aliases"),
                "P_us": p,
                "N_us": n,
                "C_us": c if ok else None,
                "candidate_body_us": c,
                "numeric_ok": ok,
                "abs_C_minus_P_us": abs(c - p),
                "abs_N_minus_P_us": abs(n - p),
                "N_minus_C_us": n - c,
                "accuracy": actual["accuracy"],
            }
        )
        cases.append(
            {
                "case_id": cid,
                "op": opname,
                "dtype": "bf16",
                "rank": plan.get("rank"),
                "contract": plan["contract"],
                "shapes": {k: v["shape"] for k, v in plan["contract"]["inputs"].items()},
                "prediction": {
                    "predicted_us": p,
                    "policy": plan["strategy"],
                    "events": [
                        {
                            "start_us": 0,
                            "duration_us": p,
                            "name": "行内平方和、归一化和缩放",
                            "details": plan["stages"][0],
                        }
                    ],
                },
                "actual": {
                    "events": typical(actual["traces"]["candidate"]),
                    "comparison_events": [
                        dict(e, lane_name="vLLM 原生") for e in typical(actual["traces"]["native"])
                    ],
                    "samples_us": actual["samples_us"]["candidate"],
                    "details": {
                        "正确性": actual["accuracy"],
                        "PMU": actual["counters"],
                        "两实现输出不同的元素数": actual["candidate_native_different"],
                        "写入的输入": plan.get("writes"),
                        "输出对应的输入": plan.get("output_aliases"),
                    },
                },
                "analysis": f"同一流交替测量 11 次设备活动中位数，原生 {n:.3f} µs、所选实现 {c:.3f} µs。",
            }
        )
    rows = [r for r in comparisons if r["numeric_ok"]]
    roundings = {c.get("rounding", "normalized_then_weight") for c in plans["cases"]}
    semantics = {
        "normalized_then_weight": "FP32 归一化后先舍入 BF16，再乘 BF16 权重。",
        "weighted_then_round": "FP32 归一化与缩放相乘后统一转 BF16；此项为单次舍入对照。",
    }
    note = f"{plans['scope']} {''.join(semantics[k] for k in sorted(roundings))} 同卡原生、所选实现和事前策略逐项对照，可按约定精度比较 {len(rows)}/{len(comparisons)} 组。"
    record = {
        "round_id": round_id,
        "description": note,
        "device": ".112 C550 GPU2 · " + raw["uuid"],
        "torch": raw["torch"],
        "vllm": raw["vllm"],
        "forecast_file": str(plans_path.relative_to(ROOT)),
        "raw_file": str(raw_path.relative_to(ROOT)),
        "forecast_completed_at": plans["completed"],
        "measured_at": raw["finished"],
        "rounding_semantics": sorted(roundings),
        "cases": cases,
        "contract_comparison": comparisons,
        "evaluation_tolerances": raw.get(
            "comparison_tolerances",
            plans["cases"][0]["contract"]["precision"] if plans["cases"] else {},
        ),
        "unsupported": unsupported,
        "outside_materialized_scope": plans.get("excluded", {}),
        "summary": {
            "paired": len(rows),
            "candidate_faster": sum(r["C_us"] < r["N_us"] for r in rows),
            "candidate_equal": sum(r["C_us"] == r["N_us"] for r in rows),
            "mae_candidate_us": mean(r["abs_C_minus_P_us"] for r in rows) if rows else None,
        },
    }
    source_archive = ROOT / "build/operator_evidence" / (round_id + "-source.cu.gz")
    if round_id in ("vllm-rms-rounding-98903", "vllm-rms-holdout-98904"):
        source_archive = ROOT / "build/operator_evidence/vllm-rms-vector-98902-source.cu.gz"
    if source_archive.exists():
        record["measured_source_archive"] = str(source_archive.relative_to(ROOT))
        record["measured_source_archive_sha256"] = sha256(source_archive.read_bytes()).hexdigest()
    write_json(ROOT / "build/operator_rounds" / (round_id + ".json"), record)
    journal = ROOT / "build/operator_evidence/iteration-journal.json"
    write_json(
        journal, {round_id: note, **{k: v for k, v in read_json(journal).items() if k != round_id}}
    )
    print(record["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--round-id", default="vllm-moe-rms-98902")
    args = parser.parse_args()
    publish(args.plans.resolve(), args.raw.resolve(), args.round_id)
