"""Compare source-selected batch tiles and an unpriced wave-private shared-memory control."""
import argparse
from collections import Counter
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import tarfile

from c550_batch_panel import configuration
from forecast_wave_softmax import public_plan
from score_diverse_operator_round import error_pct, measured
from score_operator_choices import timeline
from source_operator_round import _reference_timeline, fingerprint, read_json, write_json


def binary_evidence(path, expected_binary):
    with tarfile.open(path, "r:gz") as f:
        files = {p.name: f.extractfile(p).read() for p in f if p.isfile()}
    hashes = {n: fingerprint(blob) for n, blob in files.items()}
    if hashes["batch-panel.so"] != expected_binary:
        raise ValueError("Captured launch and saved batch-panel binary differ")
    symbols = {}
    for mangled, body in re.findall(r"(?ms)^define [^\n]*?@([^ (]+)\([^\n]*?\) [^\n]*?\{\n(.*?)\n\}", files["batch-panel.ll"].decode()):
        if "batch_panel" not in mangled:
            continue
        symbol = subprocess.check_output(["c++filt", "-n", mangled], text=True).strip().split("(")[0]
        intrinsics = Counter(re.findall(r"call[^\n]*?@(llvm\.mxc\.[\w.]+)\(", body))
        symbols[symbol] = {"mangled": mangled, "ir_function_sha256": fingerprint(body.encode()),
                           "target_intrinsic_sites": {k:v for k,v in intrinsics.items() if any(
                               op in k for op in ("mma.", ".bsm.", ".barrier", ".arrive"))}}
    return {"artifact": str(path), "sha256": fingerprint(path.read_bytes()), "files": hashes}, symbols


def score(manifest_path, forecast_path, raw_path, compiler_path, round_id, before=None):
    manifest, forecast, raw = map(read_json, (manifest_path, forecast_path, raw_path))
    if fingerprint(manifest_path.read_bytes()) != raw["manifest_sha256"] or fingerprint(forecast_path.read_bytes()) != raw["forecast_sha256"]:
        raise ValueError("Source contract or forecast differs from the captured plans")
    if before and raw.get("before_sha256") and fingerprint(before.read_bytes()) != raw["before_sha256"]:
        raise ValueError("Previous forecast differs from the plan used by the batch replay")
    compiler, symbols = binary_evidence(compiler_path, raw["binary_sha256"])
    specs = {c["case_id"]: c for c in manifest["cases"]}
    forecasts = {c["case_id"]: c["report"] for c in forecast["cases"]}
    earlier = {c["case_id"]: c["report"] for c in read_json(before)["cases"]} if before else {}
    cases, ranking = [], []
    for case in raw["cases"]:
        case_id, impls = case["case_id"], case["implementations"]
        report, spec = forecasts[case_id], specs[case_id]
        records, times, valid = {}, {}, []
        for name, data in impls.items():
            actual = measured(data)
            center = median(actual["samples_us"])
            details = actual["details"]
            details.update({k:v for k,v in data.items() if k.startswith("vs_")})
            details.update(counters=data["pmu"]["sdk_counts"], counter_issues=data["pmu"]["issues"])
            if name == "eager":
                prediction = _reference_timeline(report)
                analysis = "PyTorch 源码与原生实现在相同输入上交错采集。"
            else:
                cfg = data["config"]
                labels = ("batch","m","n","k","tile_b","tile_m","tile_n","tile_k","threads","pipeline_stages",
                          "group_m","xor","pingpong","movement","wave_private","channel_bias")
                details["native_parameters"] = dict(zip(labels, cfg))
                details["native_tile"] = {"kernel": "batch_panel", "grid": data["grid"], "threads": cfg[8],
                                          "vector_elements": 8, "specialization": cfg, "shared_bytes": data["shared_bytes"]}
                details["target_functions"] = [symbols[e["name"].split("(")[0]] for e in actual["events"]
                                               if e["name"].split("(")[0] in symbols]
                if all(data[k]["matches_contract"] and data[k]["allclose"] for k in ("vs_eager","vs_fp64")):
                    valid.append(name)
                if name in ("selected", "previous"):
                    priced = earlier[case_id] if name == "previous" else report
                    plan = public_plan(priced)
                    plan["stage_ctas"] = [plan["occupancy"]["grid_blocks"]] * len(plan["stages"])
                    prediction = timeline(plan)
                    label = "旧版" if name == "previous" else "本版"
                    analysis = f"实现{label}公共模型所选策略，事前核体估计 {priced['device_body_us']:.3f} µs。"
                else:
                    prediction = {"predicted_us": None, "amortized_us": None, "events": [],
                                  "policy": {"策略": {}, "独立对照": "每个 wave 维护私有 A、B 共享内存分块；此实现未独立定价。"}}
                    analysis = "每个 wave 在共享内存中保留自己的 A、B 分块，独立对照仅列实测。"
                analysis += f"动态共享内存 {data['shared_bytes']:,} B，CTA 数 {data['grid']}。"
            body = prediction["predicted_us"]
            details["body_error_pct"] = error_pct(body, center)
            counts = details["counters"]
            analysis += (f"设备活动累计中位数 {center:.3f} µs，另行采集到 {counts['global_load_requests']:,} 次全局读请求、"
                         f"{counts['inst_executed']:,} 条执行指令。")
            records[name] = {"case_id": case_id + "-" + name, "op": spec["op"] + " · " + name, "dtype": "bf16",
                "shapes": [s["shape"] for s in spec["inputs"].values()], "contract": spec,
                "actual": actual, "prediction": prediction, "analysis": analysis}
            times[name] = center
        best = min((times[k] for k in valid), default=None)
        all_valid = valid + (["eager"] if impls["eager"]["vs_fp64"]["allclose"] else [])
        bound = min((times[k] for k in all_valid), default=None)
        summary = {"case_id": case_id, "candidate_medians_us": {k:v for k,v in times.items() if k != "eager"},
                   "within_tolerance": valid, "eager_median_us": times["eager"],
                   "fastest_observed_candidates": [k for k in valid if times[k] == best],
                   "best_measured_us_including_eager": bound,
                   "best_measured_implementations_including_eager": [k for k in all_valid if times[k] == bound]}
        for version, snapshot in (("new", report), ("old", earlier.get(case_id))):
            if snapshot is None:
                continue
            expected = configuration(spec, snapshot["selected"]["strategy"], False)
            matched = next((n for n in valid if all(impls[n][k] == v for k,v in expected.items())), None)
            if matched:
                summary[version + "_selection"] = {"implementation": matched, "predicted_body_us": snapshot["device_body_us"],
                    "measured_body_us": times[matched], "rank": 1 + sum(times[n] < times[matched] for n in valid),
                    "compared_candidates": len(valid), "body_error_pct": error_pct(snapshot["device_body_us"], times[matched])}
            else:
                summary[version + "_unmeasured_selection"] = {"configuration": expected, "predicted_body_us":snapshot["device_body_us"]}
        if "previous" in records:
            old_cfg = records["previous"]["actual"]["details"]["native_parameters"]
            chosen = records["selected"]
            new_cfg = chosen["actual"]["details"]["native_parameters"]
            changed = {k: [v, new_cfg[k]] for k, v in old_cfg.items() if new_cfg[k] != v}
            summary["changed_native_parameters"] = changed
            settings = "、".join(f"{key} {old}→{new}" for key, (old, new) in changed.items())
            chosen["analysis"] += (f"与旧选相比的模板参数变化为 {settings}。"
                                   f"旧选使用 {impls['previous']['grid']} 个 CTA，"
                                   f"每 CTA 共享内存 {impls['previous']['shared_bytes']:,} B。")
        cases.extend(records.values())
        ranking.append(summary)
    return {"round_id":round_id, "seed":manifest["seed"], "device":raw["device"], "uuid":raw["uuid"], "captured_at":raw["captured_at"],
        "planned_at":forecast["completed_at"], "description":"批处理投影的共享 CTA 分块与 wave 私有分块实测",
        "notes":"按11次交错调用的关联设备活动累计时长取中位数。PMU 另行回放同一闭包。两种原生实现都和 eager、FP64 舍入参考比较。",
        "manifest":str(manifest_path), "forecast":str(forecast_path), "raw":str(raw_path), "compiler":str(compiler_path),
        **({"before":str(before),"after":str(forecast_path)} if before else {}),
        "selection_body_errors": {key: {"cases": len(values), "mape_pct":mean(abs(x) for x in values)}
            for key in ("old_selection","new_selection")
            if (values := [r[key]["body_error_pct"] for r in ranking if key in r])},
        "compiled_source_provenance":compiler, "rank_results":ranking, "cases":cases}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","forecast","raw","compiler","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--before",type=Path)
    args = p.parse_args()
    write_json(args.out,score(args.manifest,args.forecast,args.raw,args.compiler,args.out.stem,args.before))
