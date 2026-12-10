"""Publish trace contracts, source-only forecasts, and paired candidates to the operator timeline."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from source_operator_round import ROOT, read_json, write_json


def counts_by_phase(spans):
    counts = defaultdict(Counter)
    for path in spans:
        data = read_json(path)
        phase = data["phase"]
        for call in data["calls"]:
            counts[call["id"]][phase] += 1
    return counts


def collect_measurements(round_paths):
    by_contract = {}
    for path in round_paths:
        data = read_json(path)
        cases = {case["case_id"]: case for case in data["cases"]}
        for row in data.get("contract_comparison", []):
            key = row["case_id"]
            if key in cases:
                by_contract[key] = (data["round_id"], row, cases[key])
    return by_contract


def publish(forecast_path, spans, measurements, output, service_runs):
    predictions = read_json(forecast_path)
    contracts = predictions["forecasts"]
    counts = counts_by_phase(spans)
    implementations = collect_measurements(measurements)
    ledger, cases, linked = [], [], []
    unresolved = Counter()
    for key, item in contracts.items():
        pred = item.get("device_body_us")
        op = item["op"]
        if pred is None:
            unresolved[op, item.get("reason", item["status"])] += 1
            continue
        case_id = key
        contract = item["contract"]
        sources = contract["inputs"]
        selected = item.get("selected", {})
        strategy = selected.get("strategy", {})
        policy = dict(
            strategy,
            source_objective=predictions["objective"],
            body_scope=item.get("body_scope"),
            stages=selected.get("stages"),
        )
        model = {
            "predicted_us": pred,
            "events": [{"name": selected.get("dag", op), "start_us": 0, "duration_us": pred}],
            "policy": policy,
        }
        actual = {"events": [], "details": {"采集调用次数": dict(counts[key])}}
        row = {"case_id": case_id, "predicted_us": pred}
        if key in implementations:
            subround, measure, measured_case = implementations[key]
            realized_strategy = measured_case["prediction"].get("policy")
            if realized_strategy == strategy:
                actual = dict(measured_case["actual"])
                actual["details"] = {
                    **actual["details"],
                    "采集调用次数": dict(counts[key]),
                    "单卡配对记录": "?round=" + subround,
                }
                native, candidate = measure.get("N_us"), measure.get("C_us")
                row.update(
                    native_us=native, prototype_us=candidate, within_tolerance=measure.get("numeric_ok")
                )
                if native is not None and candidate is not None:
                    row["realized_gain_us"] = native - candidate
                linked.append(subround)
        shapes = {n: t["shape"] for n, t in sources.items() if isinstance(t, dict) and "shape" in t}
        cases.append(
            {
                "case_id": case_id,
                "op": op,
                "contract": contract,
                "shapes": shapes,
                "dtype": ", ".join(
                    sorted({s["dtype"] for s in sources.values() if isinstance(s, dict) and "dtype" in s})
                ),
                "prediction": model,
                "actual": actual,
            }
        )
        ledger.append(row)
    case_phases = {
        phase: {
            "采集签名": sum(phase in c for c in counts.values()),
            "有核体预测": sum(phase in counts[c["case_id"]] for c in cases),
            "调用": sum(c[phase] for c in counts.values()),
        }
        for phase in sorted({p for c in counts.values() for p in c})
    }
    unmodeled = [{"算子": k[0], "状态": k[1], "签名数": n} for k, n in unresolved.most_common()]
    result = {
        "round_id": output.stem,
        "device": "MetaX C550 · TP2 · Qwen3-VL-30B-A3B-Instruct / BF16",
        "description": "vLLM-MetaX 0.29.0 文本推理。从真实 I/O 提取 KernelSpec 并搜索硬件策略。"
        "同卡独立候选实测和原位服务 trace 分别计量。",
        "预测完成时间": predictions["completed"],
        "预测与 KernelSpec": str(forecast_path.relative_to(ROOT)),
        "各阶段": case_phases,
        "首批及后续待补签名": unmodeled,
        "配对签名": len(linked),
        "配对实验": [f"?round={s}" for s in sorted(set(linked))],
        "cases": cases,
        "contract_comparison": ledger,
    }
    if service_runs:
        result["service_runs"] = [read_json(p) for p in service_runs]
    write_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--spans", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, nargs="*", default=[])
    parser.add_argument("--service-runs", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(
        args.forecasts.resolve(),
        args.spans.glob("contracts-*.json.gz"),
        args.measurements,
        args.output.resolve(),
        args.service_runs,
    )
