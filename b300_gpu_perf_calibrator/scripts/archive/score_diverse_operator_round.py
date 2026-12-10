"""Score each held-out native schedule and its eager reference against its prospective model."""
import argparse
import json
from collections import Counter
from math import prod
import re
import subprocess
import tarfile
from pathlib import Path
from statistics import mean, median

from score_operator_choices import timeline
from source_operator_round import _reference_timeline, fingerprint, read_json, write_json


def measured(implementation):
    populated = [events for events in implementation["invocations"] if events]
    times = [sum(e["duration_us"] for e in events) for events in populated]
    center = median(times)
    representative = min(range(len(times)), key=lambda i: abs(times[i] - center))
    return {"events": populated[representative], "samples_us": times, "details": {
        "uncorrelated_invocations": len(implementation["invocations"]) - len(populated),
        "device_span_samples_us": [max(e["start_us"] + e["duration_us"] for e in events) for events in populated],
        "per_kernel_median_us": {event["name"]: median(durations) for event in populated[representative]
                                 if len(durations := [e["duration_us"] for call in populated for e in call
                                                      if e["name"] == event["name"]]) == len(times)}}}


def native_signature(impl):
    tiles = impl.get("native_tile")
    if tiles:
        return tiles["kernel"], tuple(tiles["specialization"]), tiles["grid"]
    return tuple(impl["configuration"]), tuple(impl["plan"]["stage_ctas"])


def logical_storage(contract, capture):
    size = {"fp32": 4, "bf16": 2, "int64": 8, "int8": 1}
    inputs = {k: prod(s["shape"]) * size[s["dtype"]] for k, s in contract["inputs"].items()}
    out = contract["outputs"][0]
    data = {"declared_input_buffer_bytes": inputs, "returned_value_bytes": prod(out["shape"]) * size[out["dtype"]]}
    if "observed_unique_ids" in capture:
        row_bytes = contract["inputs"]["table"]["shape"][1] * size[out["dtype"]]
        data["distinct_table_rows_observed"] = capture["observed_unique_ids"]
        data["observed_distinct_table_data_bytes"] = capture["observed_unique_ids"] * row_bytes
        data["requested_table_data_bytes_including_repeated_ids"] = out["shape"][0] * row_bytes
    return data


def error_pct(pred, actual):
    return round(100 * (pred / actual - 1), 3) if pred is not None else None


def pool_changes(before_path, after_path):
    old, new = read_json(before_path), read_json(after_path)
    summaries = {}
    for previous, current in zip(old, new):
        before = {json.dumps(p["strategy"], sort_keys=True): (i, p["device_body_us"])
                  for i, p in enumerate(previous["ranked"])}
        matches = []
        for i, plan in enumerate(current["ranked"]):
            prior = before.get(json.dumps(plan["strategy"], sort_keys=True))
            if prior:
                matches.append(((i, plan["device_body_us"]), prior))
        summaries[current["case_id"]] = {"ranked_before": len(before), "ranked_after": len(current["ranked"]),
            "ranking_scope": "按事前全表中的排序位置比较，保留同价候选的原始顺序。",
            "same_strategies": len(matches), "changed_rank": sum(a[0] != b[0] for a, b in matches),
            "changed_body_estimate": sum(a[1] != b[1] for a, b in matches)}
    return summaries


def compiled_archive(path, raw):
    """Match per-function target-IR call sites to the symbols reported by Kineto."""
    if path is None:
        return {}, {}
    with tarfile.open(path, "r:gz") as archive:
        files = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
    file_hashes = {name: fingerprint(blob) for name, blob in files.items()}
    symbols = {}
    for tag, prefix in (("native_panel", "native-panel"), ("other_tiles", "diverse-tiles")):
        if not raw["compiler"].get(tag):
            continue
        evidence = raw["compiler"][tag]
        if evidence["ir_sha256"] != file_hashes[prefix + ".ll"] or evidence["binary_sha256"] != file_hashes[prefix + ".so"]:
            raise ValueError("Target IR or executable differs from the files used at capture")
        ir = files[prefix + ".ll"].decode()
        for name, definition in re.findall(r"(?ms)^define [^\n]*?@([^ (]+)\([^\n]*?\) [^\n]*?\{\n(.*?)\n\}", ir):
            if not name.startswith("_Z"):
                continue
            label = subprocess.check_output(["c++filt", "-n", name], text=True).strip().split("(")[0]
            ops = Counter(re.findall(r"call[^\n]*?@(llvm\.[\w.]+)\(", definition))
            loads = Counter(re.findall(r"\bload ([^,\n]+), ptr addrspace\(1\) [^\n]*?align (\d+)", definition))
            addresses = len(re.findall(r"\bptrtoint\b", definition))
            symbols[label] = {"global_load_sites_by_type_alignment": {f"{kind} align {align}": n for (kind, align), n in loads.items()},
                              "ptrtoint_sites": addresses, "conditional_branch_sites": len(re.findall(r"\bbr i1 ", definition)),
                              "target_symbol": name, "ir_file": prefix + ".ll", "ir_function_sha256": fingerprint(definition.encode()),
                              "intrinsic_call_sites": {k: v for k, v in ops.items() if any(token in k for token in
                                  ("bpermute", "barrier", "exp2.", ".mma.", ".bsm.", ".arrive"))}}
    return {"artifact": str(path), "sha256": fingerprint(path.read_bytes()), "files": file_hashes}, symbols


def score(manifest_path, plans_path, before_path, after_path, raw_path, round_id, before_pool=None, pool=None, compiler_archive=None):
    manifest, plans, before, after, raw = map(read_json, (manifest_path, plans_path, before_path, after_path, raw_path))
    expected = ((before_path, plans["before_sha256"]), (after_path, plans["after_sha256"]),
                (manifest_path, raw["manifest_sha256"]), (plans_path, raw["plans_sha256"]))
    for artifact, sha in expected:
        if fingerprint(artifact.read_bytes()) != sha:
            raise ValueError(f"Source, prediction or execution plan mismatch: {artifact}")
    if pool and fingerprint(pool.read_bytes()) != plans["pool_sha256"]:
        raise ValueError("Ranked candidates and saved execution plans refer to different forecasts")
    compiler, symbols = compiled_archive(compiler_archive, raw)
    changes = pool_changes(before_pool, pool) if before_pool and pool else {}
    contracts = {c["case_id"]: c for c in manifest["cases"]}
    same_forecast = (before["model_sha256"] == after["model_sha256"]
                     and before["profile_sha256"] == after["profile_sha256"]
                     and [(c["case_id"], c["report"]) for c in before["cases"]]
                     == [(c["case_id"], c["report"]) for c in after["cases"]])
    versions = (("new", after),) if same_forecast else (("old", before), ("new", after))
    reports = {label: {c["case_id"]: c["report"] for c in bundle["cases"]} for label, bundle in versions}
    result, ranking = [], []
    for c in raw["cases"]:
        key = c["case_id"]
        contract = contracts[key]
        candidates, eligible, seen = {}, [], {}
        rows = {}
        for name, implementation in c["implementations"].items():
            actual = measured(implementation)
            center = median(actual["samples_us"])
            details = actual["details"]
            details.update({k: v for k, v in implementation.items() if k not in ("plan", "pmu", "invocations")})
            details.update(counters=implementation["pmu"]["sdk_counts"], pmu_issues=implementation["pmu"]["issues"],
                           pmu_raw_file=raw_path.name, measured_input_strides=c.get("input_strides"),
                           logical_storage=logical_storage(contract, c))
            if "observed_unique_ids" in c:
                details["observed_unique_ids"] = c["observed_unique_ids"]
            if name == "eager":
                prediction = _reference_timeline(reports["new"][key])
                analysis = "以源码的 PyTorch eager 派发作为基线。"
            else:
                plan = implementation["plan"]
                prediction = timeline(plan)
                details["compiler"] = raw["compiler"][c["compiler_key"]]
                details["measured_kernel_lowering"] = [symbols[e["name"].split("(")[0]] for e in actual["events"]
                                                        if e["name"].split("(")[0] in symbols]
                signature = native_signature(implementation)
                same = seen.setdefault(signature, name)
                checks = [v for k, v in implementation.items() if k.startswith("vs_")]
                accurate = all(v["allclose"] and v["matches_contract"] for v in checks)
                if accurate and same == name:
                    eligible.append(name)
                candidates[name] = center
                details["declared_precision_met"] = accurate
                row_model = next((stage["wave_reduction"] for stage in plan["stages"] if stage.get("wave_reduction")), None)
                if row_model:
                    details["load_request_comparison"] = {
                        "source_wave_requests": row_model["wave_load_requests"],
                        "source_groups_by_bytes_per_lane": row_model["source_load_requests_by_lane_bytes"],
                        "observed_wave_requests": implementation["pmu"]["sdk_counts"].get("global_load_requests"),
                        "scope": "源码向量访问与标量回退的请求估计；MCPTI 统计目标程序执行的请求。"}
                details["inference_grid_ctas"] = plan["stage_ctas"]
                details["measured_launch_count"] = len(actual["events"])
                analysis = (f"原生实现启动 {len(actual['events'])} 个核，"
                            f"与 eager 有 {implementation['vs_eager']['differing_elements']} 个输出值不同，"
                            f"最大绝对差 {implementation['vs_eager']['max_abs_error']:.6g}。")
                if same != name:
                    details["same_compiled_launch_as"] = same
                    analysis += f"与 {same} 共用同一特化和网格，单独记录重复计时。"
            comp = details.get("load_request_comparison")
            if comp:
                analysis += (f"源码估计 {comp['source_wave_requests']} 次 wave 读请求，"
                             f"MCPTI 实测 {comp['observed_wave_requests']} 次。")
                lowering = details["measured_kernel_lowering"]
                if lowering and comp["source_wave_requests"] != comp["observed_wave_requests"]:
                    ir = lowering[0]
                    loads = "、".join(f"{kind} 共 {count} 处" for kind, count in ir["global_load_sites_by_type_alignment"].items())
                    analysis += f"目标 LLVM 的全局读取为 {loads}，地址转整数 {ir['ptrtoint_sites']} 处；最终机器载入宽度尚待指令反汇编确认。"
            if name != "eager" and contract["op"] == "transposed_affine":
                eager_stride = c["implementations"]["eager"]["output_stride"]
                analysis += f"转置视图按原始列跨步读取，原生返回步长 {implementation['output_stride']}，eager 返回步长 {eager_stride}。"
            if "observed_unique_ids" in c:
                analysis += f"实测输入抽到 {c['observed_unique_ids']} 个不同表行；该索引分布在预测之后生成。"
            details["body_error_pct"] = error_pct(prediction["predicted_us"], center)
            analysis += f"设备活动累计中位数 {center:.3f} µs。"
            if prediction["predicted_us"] is not None:
                analysis += f"事前核体估计 {prediction['predicted_us']} µs。"
            else:
                analysis += "这是独立实现的设备实测，公共搜索尚未给它单独计价。"
            if name == "selected" and (peak := reports["new"][key].get("search", {}).get("peak_compute_reference")):
                prediction["peak_compute_reference"] = peak
            rows[name] = {"case_id": key + "-" + name, "op": contract["op"] + " · " + name,
                          "dtype": contract["outputs"][0]["dtype"], "shapes": [v["shape"] for v in contract["inputs"].values()],
                          "contract": contract, "actual": actual, "prediction": prediction, "analysis": analysis}
        eager = median(rows["eager"]["actual"]["samples_us"])
        best = min((candidates[n] for n in eligible), default=None)
        summary = {"case_id": key, "sample_role": contract.get("sample_role", "previously unmeasured source contract"),
                   "candidate_medians_us": candidates, "eager_median_us": eager,
                   "within_tolerance": eligible, "fastest_observed_candidates": [n for n in eligible if candidates[n] == best]}
        for label, bundle in reports.items():
            report = bundle[key]
            names = [n for n, impl in c["implementations"].items() if n != "eager" and
                     impl["plan"]["strategy"] == report["selected"]["strategy"]]
            if names:
                n = names[0]
                center = candidates[n]
                summary[label + "_selection"] = {"implementation": n, "predicted_body_us": report["device_body_us"],
                    "measured_body_us": center, "body_error_pct": error_pct(report["device_body_us"], center),
                    "rank": 1 + sum(candidates[e] < center for e in eligible) if n in eligible else None,
                    "compared_candidates": len(eligible)}
        qualified = {n: candidates[n] for n in eligible}
        if c["implementations"]["eager"]["vs_cpu"]["allclose"]:
            qualified["eager"] = eager
        upper = min(qualified.values())
        summary["best_measured_us_including_eager"] = upper
        summary["best_measured_implementations_including_eager"] = [n for n, v in qualified.items() if v == upper]
        summary["eager_over_selected"] = round(eager / candidates["selected"], 5)
        summary["selected_over_best_valid_candidate"] = round(candidates["selected"] / best, 5) if best else None
        if key in changes:
            summary["full_pool_ranking_changes"] = changes[key]
        summary["eager_body_error_pct"] = rows["eager"]["actual"]["details"]["body_error_pct"]
        ranking.append(summary)
        result.extend(rows.values())
    for_summary = {}
    for version in ("old_selection", "new_selection"):
        errors = [r[version]["body_error_pct"] for r in ranking if r.get(version, {}).get("body_error_pct") is not None]
        if errors:
            for_summary[version] = {"cases": len(errors), "mape_pct": mean(map(abs, errors))}
            if any("sample_role" in c for c in contracts.values()):
                held_out = [r[version]["body_error_pct"] for r in ranking if r["sample_role"].startswith("previously unmeasured")
                            and r.get(version, {}).get("body_error_pct") is not None]
                for_summary[version]["previously_unmeasured_only"] = {"cases": len(held_out), "mape_pct": mean(map(abs, held_out))}
    artifacts = {"raw": str(raw_path), "plans": str(plans_path), "before": str(before_path), "after": str(after_path)}
    if same_forecast:
        artifacts.pop("before")
        artifacts["forecast"] = artifacts.pop("after")
    if compiler_archive:
        artifacts["compiler"] = str(compiler_archive)
    if pool:
        artifacts["pool"] = str(pool)
    if before_pool:
        artifacts["before_pool"] = str(before_pool)
    operations = {c["op"] for c in contracts.values()}
    if operations == {"row_softmax"}:
        description = ("每 wave 一行的 softmax：两组新形状与一组历史诊断" if any("diagnostic" in k for k in contracts)
                       else "行 softmax 新形状：公开模型新旧选型与每 CTA 四个 wave 对照")
    elif operations == {"row_sum", "row_mean"}:
        description = "每 wave 一行的 FP32 求和与均值：求解器所选实现、四 wave 对照和 eager"
    else:
        description = f"{len(operations)} 种推理算子的源码事前预测与 C550 原生实现"
    return {"round_id": round_id, **artifacts, "manifest": str(manifest_path), "description": description,
            "seed": manifest["seed"], "device": raw["device"], "uuid": raw["uuid"], "planned_at": plans["created_at"],
            "captured_at": raw["captured_at"], "notes": "同一算子的 eager 与原生候选交错采样。主时间为每次调用关联的设备活动时长之和，PMU 使用同一闭包单独测量。",
            "source_sha256": raw["manifest_sha256"], "plans_sha256": raw["plans_sha256"], "pool_sha256": plans["pool_sha256"],
            "compiled_source_provenance": compiler, "before_model": before["model_sha256"], "after_model": after["model_sha256"],
            "selection_body_errors": for_summary, "rank_results": ranking, "cases": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "plans", "before", "after", "raw", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--compiler", type=Path)
    p.add_argument("--before-pool", type=Path)
    p.add_argument("--pool", type=Path)
    args = p.parse_args()
    result = score(args.manifest, args.plans, args.before, args.after, args.raw, args.output.stem,
                   before_pool=args.before_pool, pool=args.pool, compiler_archive=args.compiler)
    write_json(args.output, result)
