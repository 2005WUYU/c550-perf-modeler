"""Publish measured slot vectors, partial writes and independently profiled device lanes."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean, median

from source_operator_round import ROOT, read_json, write_json


def typical(trials):
    times = [sum(e["duration_us"] for e in events) for events in trials]
    return trials[min(range(len(times)), key=lambda i: abs(times[i] - median(times)))]


def save(plans_path, raw_path, round_id):
    plans = read_json(plans_path)
    raw = read_json(raw_path)
    case_table = {r["case_id"]: r for r in raw["cases"]}
    cases = []
    comparisons = []
    missing = []
    for plan in plans["cases"]:
        cid = plan["case_id"]
        obs = case_table.get(cid)
        if not obs or not obs.get("traces"):
            missing.append(
                {"case_id": cid, "reason": (obs or {}).get("reason", "未采到设备对照")}
            )
            continue
        p = plan["P_us"]
        n = obs["device_us"]["native"]
        c = obs["device_us"]["candidate"]
        good = obs["correct"]
        row = {
            "case_id": cid,
            "P_us": p,
            "N_us": n,
            "C_us": c if good else None,
            "prototype_us": c,
            "abs_C_minus_P_us": abs(c - p),
            "abs_N_minus_P_us": abs(n - p),
            "N_minus_C_us": n - c,
            "correct": good,
            "capture_ids": list(plan["handles"]),
            "paired_calls": sum(plan["handles"].values()),
        }
        comparisons.append(row)
        entry = plans["layouts"][plan["layout"]]
        cases.append(
            {
                "case_id": cid,
                "op": "unified_kv_cache_update",
                "dtype": "bf16",
                "contract": entry["contract"],
                "shapes": {
                    k: v["shape"] for k, v in entry["contract"]["inputs"].items()
                },
                "prediction": {
                    "predicted_us": p,
                    "policy": plan["strategy"],
                    "events": [
                        {
                            "name": "按实际槽号写入 K/V 两个目的视图",
                            "start_us": 0,
                            "duration_us": p,
                            "details": entry["stages"][0],
                        }
                    ],
                },
                "actual": {
                    "events": typical(obs["traces"]["candidate"]),
                    "comparison_events": [
                        dict(e, lane_name="vLLM 缓存写回")
                        for e in typical(obs["traces"]["native"])
                    ],
                    "samples_us": obs["samples_us"]["candidate"],
                    "details": {
                        "数值与未写区": obs["accuracy"],
                        "PMU": obs["counters"],
                        "slot": plan["slots"],
                        "输入来源": plan["slot_source"],
                        "地址来源": plans["address_basis"],
                    },
                },
                "analysis": f"设备活动中位数，原生 {n:.3f} µs，所选实现 {c:.3f} µs，预测 {p:.3f} µs。",
            }
        )
    measured = [r for r in comparisons if r["correct"] and r["capture_ids"]]
    note = f"C550 vLLM 分页 KV 写回，实测 {len(measured)} 组运行期 slots 与布局；两片缓存逐位比较，未写入的位置单独检查。"
    data = {
        "round_id": round_id,
        "device": ".112 GPU2 C550",
        "description": note,
        "forecast_file": str(plans_path.relative_to(ROOT)),
        "raw_file": str(raw_path.relative_to(ROOT)),
        "forecast_completed_at": plans["created"],
        "cases": cases,
        "contract_comparison": comparisons,
        "missing": missing,
        "address_basis": plans["address_basis"],
        "summary": {
            "with_measured_slots": len(measured),
            "candidate_faster": sum(r["C_us"] < r["N_us"] for r in measured),
            "mae_candidate_us": mean(r["abs_C_minus_P_us"] for r in measured)
            if measured
            else None,
        },
        "graph_or_unobserved_slot_contracts": len(plans["missing_slot_ids"]),
    }
    write_json(ROOT / "build/operator_rounds" / (round_id + ".json"), data)
    journal = ROOT / "build/operator_evidence/iteration-journal.json"
    write_json(
        journal,
        {
            round_id: note,
            **{k: v for k, v in read_json(journal).items() if k != round_id},
        },
    )
    print(data["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("measured", type=Path)
    a = parser.parse_args()
    save(a.plan.resolve(), a.measured.resolve(), "vllm-kv-write-98907")
