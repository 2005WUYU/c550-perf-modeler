"""Predict public PyTorch contracts and compare stored eager profiles to the eager reference."""
import argparse
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
import sys
import re

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perf_modeler.c550_harness.operator_trace import extract_invocations
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile

DEFAULT_PROFILE = ROOT / "profiles/c550_operator_profile.json"


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as stream:
        return json.load(stream)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def predictor_fingerprint():
    model_files = []
    for part in ("core", "extractor", "schemas"):
        model_files.extend(sorted((ROOT / "perf_modeler" / part).glob("*.py")))
    model_files += [ROOT / "perf_modeler/operator_entry.py"]
    model_sha = hashlib.sha256()
    for file in model_files:
        model_sha.update(str(file.relative_to(ROOT)).encode() + b"\0" + file.read_bytes() + b"\0")
    return model_sha.hexdigest()


def forecast(manifest_path, profile_path=DEFAULT_PROFILE):
    manifest = read_json(manifest_path)
    inputs_sha = fingerprint(manifest_path.read_bytes())
    hardware = HardwareProfile.load_json(str(profile_path))
    model_sha = predictor_fingerprint()
    before = timestamp()
    records = []
    for case in manifest["cases"]:
        result = evaluate_source(case["code"], case["inputs"], outputs=case["outputs"], precision=case["precision"], profile=hardware)
        records.append({"case_id": case["case_id"], "evaluated_at": timestamp(), "report": result})
    written_at = datetime.fromtimestamp(manifest_path.stat().st_mtime, timezone.utc).isoformat()
    return {"seed": manifest["seed"], "manifest_sha256": inputs_sha, "manifest_written_at": written_at,
            "profile_sha256": fingerprint(profile_path.read_bytes()), "profile_id": hardware.profile_id,
            "model_sha256": model_sha, "started_at": before, "completed_at": timestamp(), "cases": records}


def _reference_timeline(report):
    estimate = report["eager_reference"]
    events = []
    offset = 0.0
    if estimate["device_body_us"] is not None:
        for stage in estimate["stages"]:
            duration = round(stage["stage_total_us"] - stage["launch_sync_us"], 3)
            if events:
                offset += stage["launch_sync_us"]
            events.append({"name": stage["stage_name"], "duration_us": duration,
                           "start_us": round(offset, 3), "details": stage})
            offset += duration
    return {"events": events, "predicted_us": estimate["device_body_us"],
            "amortized_us": estimate["predicted_us"], "policy": "未融合 PyTorch 参考图的分阶段预测；每段扣除一次设备派发"}


def _observed_call(case, path="PyTorch eager"):
    calls = extract_invocations(case["trace_events"], case["markers"])
    populated = {mark: calls[mark] for mark in case["markers"] if calls[mark]}
    if not populated:
        raise ValueError(f"{case['case_id']}: no Kineto device activity correlated to a sampled invocation")
    totals = {mark: sum(event["duration_us"] for event in events) for mark, events in populated.items()}
    middle = median(totals.values())
    selected = min(populated, key=lambda mark: abs(totals[mark] - middle))
    events = populated[selected]
    details = dict(case["details"], representative=selected, uncorrelated_markers=sorted(set(calls)-set(populated)),
                   observed_path=path, metric="每次调用中关联设备活动的时长之和",
                   launch_counts={mark: len(call) for mark, call in populated.items()},
                   device_span_samples_us=[max(e["start_us"] + e["duration_us"] for e in call)
                                           for call in populated.values()])
    cpu_ops = [e for e in case["trace_events"] if e.get("cat") == "cpu_op" and e.get("ph") == "X"]
    runtimes = {e["args"]["correlation"]: e for e in case["trace_events"]
                if e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {})}
    samples_by_symbol = {}
    for event in events:
        symbol = event["name"]
        samples = [[e["duration_us"] for e in call if e["name"] == symbol] for call in populated.values()]
        if all(len(sample) == 1 for sample in samples):
            samples_by_symbol[symbol] = [sample[0] for sample in samples]
        rt = runtimes.get(event["details"].get("correlation"))
        if rt is None:
            continue
        parents = [op for op in cpu_ops if (op.get("pid"), op.get("tid")) == (rt.get("pid"), rt.get("tid"))
                   and op["ts"] <= rt["ts"] and rt["ts"] + rt.get("dur", 0) <= op["ts"] + op.get("dur", 0)]
        event["details"]["cpu_operator_stack"] = [op["name"] for op in sorted(parents, key=lambda e: -e["dur"])]
    for event in events:
        samples = samples_by_symbol.get(event["name"])
        if samples:
            event["details"]["samples_us"] = samples
            event["details"]["median_us"] = median(samples)
    return {"samples_us": list(totals.values()), "events": events, "details": details}


def _aligned_stages(report, actual):
    primitives = {p["id"]: p["op"] for p in report["primitive_contracts"]}
    aligned = []
    for stage in report["eager_reference"]["stages"]:
        stage_id = re.fullmatch(r"st_(\d+)_\w+", stage["stage_id"])
        if stage_id is None:
            continue
        primitive = primitives[int(stage_id[1])]
        parents = {"aten::" + primitive}
        if primitive == "matmul":
            parents.update({"aten::mm", "aten::addmm", "aten::bmm", "aten::linear"})
        matches = [event for event in actual["events"] if
                   parents.intersection(event["details"].get("cpu_operator_stack", []))]
        if len(matches) != 1 or "median_us" not in matches[0]["details"]:
            continue
        event = matches[0]
        info = event["details"]
        body = round(stage["stage_total_us"] - stage["launch_sync_us"], 3)
        info["eager_reference_stage"] = {"name": stage["stage_name"], "body_us": body}
        aligned.append({"stage": stage["stage_name"], "cpu_operator_stack": info["cpu_operator_stack"],
                        "symbol": event["name"], "actual_median_us": info["median_us"],
                        "eager_reference_us": body, "actual_minus_eager_reference_us": round(info["median_us"]-body,3),
                        "grid": info.get("grid"), "block": info.get("block"),
                        "registers_per_thread": info.get("registers per thread"), "shared_memory": info.get("shared memory")})
    return aligned


def _summary(cases, index):
    comparable = [(median(c["actual"]["samples_us"]), c["model_revisions"][index]["eager_body_us"])
                  for c in cases if c["model_revisions"][index]["eager_body_us"] is not None]
    if not comparable:
        return {"comparable_cases": 0}
    absolute = sum(abs(estimate - observed) for observed, estimate in comparable)
    return {"comparable_cases": len(comparable),
            "mean_absolute_error_us": absolute / len(comparable),
            "mape_pct": 100 * sum(abs(estimate / observed - 1) for observed, estimate in comparable) / len(comparable),
            "wape_pct": 100 * absolute / sum(observed for observed, _ in comparable)}


def compare(manifest_path, captures, forecasts, round_id):
    manifest = read_json(manifest_path)
    digest = fingerprint(manifest_path.read_bytes())
    observations = read_json(captures)
    if observations.get("manifest_sha256") != digest:
        raise ValueError("The capture and the supplied tensor/source manifest do not match")
    predictions = [read_json(path) for path in forecasts]
    if any(p["manifest_sha256"] != digest for p in predictions):
        raise ValueError("Forecasts and capture refer to different sources or signatures")
    by_capture = {c["case_id"]: c for c in observations["cases"]}
    by_forecast = [{c["case_id"]: c["report"] for c in run["cases"]} for run in predictions]
    cases = []
    for contract in manifest["cases"]:
        key = contract["case_id"]
        actual = _observed_call(by_capture[key])
        median_body = median(actual["samples_us"])
        last = by_forecast[-1][key]
        aligned = _aligned_stages(last, actual)
        actual["details"]["eager_stage_alignment"] = aligned
        revisions = []
        for run, cases_by_id in zip(predictions, by_forecast):
            result = cases_by_id[key]
            estimate = result["eager_reference"]["device_body_us"]
            revisions.append({
                "predicted_at": run["completed_at"], "eager_body_us": estimate,
                "eager_stages": [s["stage_name"] for s in result["eager_reference"]["stages"]],
                "eager_error_pct": None if estimate is None else round((estimate / median_body - 1) * 100, 3),
                "candidate_dag": result["selected"]["dag"], "candidate_body_us": result["device_body_us"],
                "candidate_amortized_us": result["predicted_us"],
            })
        shape_list = [i["shape"] for i in contract["inputs"].values()]
        comparison = "、".join(f"{stage['stage']} {stage['actual_median_us']:.3f}/{stage['eager_reference_us']:.3f}"
                              for stage in aligned)
        analysis = f"真机 eager 代表调用含 {len(actual['events'])} 个设备活动，未融合参考图含 {len(last['eager_reference']['stages'])} 个预测阶段。"
        if aligned:
            analysis += f"按 CPU 算子关联，各阶段真机中位数/参考核体（µs）为 {comparison}。"
        broadcasts = [s for s in aligned if "_broadcast" in s["symbol"].split("<", 1)[0]]
        for stage in broadcasts:
            symbol = stage["symbol"].split("<", 1)[0].split("::")[-1]
            analysis += f"{stage['stage']} 实际调用 {symbol}，grid {stage['grid']}，block {stage['block']}。"
        cases.append({
            "case_id": key, "op": contract["op"], "shapes": shape_list, "dtype": contract["outputs"][0]["dtype"],
            "actual": actual, "prediction": _reference_timeline(last), "contract": contract,
            "model_revisions": revisions, "unmeasured_candidate": last["selected"],
            "analysis": analysis + "此轮 trace 执行的是 eager 源码，优化候选的预测另存于 model_revisions。",
        })
    return {"round_id": round_id, "seed": manifest["seed"], "device": observations["device"],
            "description": "PyTorch 源码事前预测与 C550 eager Kineto 对照", "captured_at": observations["captured_at"],
            "manifest_sha256": digest, "forecast_times": [run["completed_at"] for run in predictions],
            "eager_error_summary": [_summary(cases, i) for i in range(len(predictions))],
            "notes": "时间轴比较相同的 eager 路径，实际 kernel 按运行时关联保留真实符号和发射资源。",
            "cases": cases}


def compare_candidates(manifest_path, capture_path, forecast_path, round_id):
    manifest = read_json(manifest_path)
    capture = read_json(capture_path)
    run = read_json(forecast_path)
    if (capture["manifest_sha256"] != fingerprint(manifest_path.read_bytes()) or
            capture["forecast_sha256"] != fingerprint(forecast_path.read_bytes()) or
            capture["manifest_sha256"] != run["manifest_sha256"]):
        raise ValueError("Paired trace, submitted plan and input signatures must refer to the same files")
    contracts = {case["case_id"]: case for case in manifest["cases"]}
    reports = {case["case_id"]: case["report"] for case in run["cases"]}
    cases = []
    for pair in capture["cases"]:
        key = pair["case_id"]
        contract = contracts[key]
        report = reports[key]
        selected = report["selected"]
        paths = {
            label: _observed_call({"case_id": key, "markers": markers, "trace_events": pair["trace_events"],
                                   "details": {}}, path=label)
            for label, markers in pair["markers"].items()
        }
        eager_us = median(paths["eager"]["samples_us"])
        candidate_us = median(paths["candidate"]["samples_us"])
        quality = pair["accuracy"]
        summary = (f"同卡交替采集，PyTorch eager 设备活动时长中位数为 {eager_us:.3f} µs，"
                   f"候选为 {candidate_us:.3f} µs，eager/候选为 {eager_us / candidate_us:.3f}。"
                   f"候选与 eager 有 {quality['differing_elements']} 个元素数值不同，"
                   f"最大绝对误差为 {quality['max_abs_error']:.6g}。")
        for label, actual in paths.items():
            if label == "eager":
                prediction = _reference_timeline(report)
                actual["details"]["eager_stage_alignment"] = _aligned_stages(report, actual)
            else:
                before = report["device_body_us"]
                stages = selected["stages"]
                events = []
                if before is not None and len(stages) == 1:
                    events.append({"name": stages[0]["stage_name"], "start_us": 0, "duration_us": before,
                                   "details": stages[0]})
                prediction = {"predicted_us": before, "amortized_us": report["predicted_us"],
                              "events": events, "policy": {"计时口径": report["body_scope"],
                              "预报流内耗时 (µs)": report["predicted_us"], "提交策略": pair["source_plan"]}}
                actual["details"]["compiler"] = pair["compiler"]
                actual["details"]["implementation_scope"] = pair.get("implementation_scope")
                actual["details"]["rounding_evidence"] = pair["rounding_evidence"]
            actual["details"].update({"eager_median_us": eager_us, "candidate_median_us": candidate_us,
                                      "eager_over_candidate": eager_us / candidate_us,
                                      "candidate_accuracy_vs_eager": quality})
            cases.append({"case_id": f"{key}-{label}", "op": f"{contract['op']} · {label}",
                          "shapes": [s["shape"] for s in contract["inputs"].values()],
                          "dtype": contract["outputs"][0]["dtype"], "contract": contract,
                          "actual": actual, "prediction": prediction, "analysis": summary})
    return {"round_id": round_id, "seed": manifest["seed"], "device": capture["device"],
            "description": "同一输入下 C550 实测 eager 与所选 Triton 实现",
            "notes": "每组分别展示两条路径；实际采样交替提交，按 CPU 作用域与运行时关联提取设备活动。",
            "manifest_sha256": capture["manifest_sha256"], "forecast_sha256": capture["forecast_sha256"],
            "captured_at": capture["captured_at"], "forecast_times": [run["completed_at"]], "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    predict = command.add_parser("predict")
    predict.add_argument("manifest", type=Path)
    predict.add_argument("--out", required=True, type=Path)
    predict.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    score = command.add_parser("score")
    score.add_argument("manifest", type=Path)
    score.add_argument("--capture", type=Path, required=True)
    score.add_argument("--forecasts", type=Path, nargs="+", required=True, help="按预测时间先后排列")
    score.add_argument("--round-id", required=True)
    score.add_argument("--out", type=Path, required=True)
    candidates = command.add_parser("score-candidates")
    candidates.add_argument("manifest", type=Path)
    candidates.add_argument("--capture", type=Path, required=True)
    candidates.add_argument("--forecast", type=Path, required=True)
    candidates.add_argument("--round-id", required=True)
    candidates.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "predict":
        result = forecast(args.manifest, args.profile)
    elif args.command == "score-candidates":
        result = compare_candidates(args.manifest, args.capture, args.forecast, args.round_id)
    else:
        result = compare(args.manifest, args.capture, args.forecasts, args.round_id)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
