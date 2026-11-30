"""Compare the two K64/K128 production-template specializations with their original forecasts."""
import argparse
import gzip
import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import median
import tarfile

from score_k64_attribution import target_functions
from score_operator_choices import timeline
from score_batch_panel import score as score_batch


def score(evidence):
    prefix = "k128-production-98213"
    compiler = evidence / (prefix + "-compiler.tgz")
    raw = evidence / (prefix + "-raw.json.gz")
    plans_path = evidence / (prefix + "-plans.json")
    plans = json.loads(plans_path.read_bytes())
    with gzip.open(raw) as f:
        capture = json.load(f)
    assert hashlib.sha256(plans_path.read_bytes()).hexdigest() == capture["plans_sha256"]
    binary_hash = capture["compiler"]["binary_sha256"]
    targets = target_functions(compiler, "native-panel.ll", "native-panel.so", binary_hash)
    with tarfile.open(compiler) as tf:
        source_sha = hashlib.sha256(tf.extractfile("scripts/operator_native_panel.cu").read()).hexdigest()
    isa_path = evidence / (prefix + "-isa.json.gz")
    isa = {}
    if isa_path.exists():
        with gzip.open(isa_path) as f:
            assembly = json.load(f)
        assert assembly["library_sha256"] == binary_hash
        isa = assembly["functions"]
    rows, summaries, captions = [], [], []
    for case, plans_case in zip(capture["cases"], plans["cases"]):
        assert case["case_id"] == plans_case["case_id"]
        op = case["contract"]["op"]
        group = {}
        for name, impl in case["implementations"].items():
            invocations = impl["invocations"]
            times = [sum(e["duration_us"] for e in launch) for launch in invocations]
            center = median(times)
            events = min(invocations, key=lambda l: abs(sum(e["duration_us"] for e in l) - center))
            precisions = {k: v for k, v in impl.items() if k.startswith("vs_")}
            valid = all(p["matches_contract"] and p["allclose"] for p in precisions.values())
            details = {"precision": precisions, "within_tolerance": valid, "counters": impl["pmu"]["sdk_counts"]}
            record = {"median_us": center, "samples_us": times, "within_tolerance": valid}
            if name == "eager":
                prediction = {"predicted_us": None, "events": [], "policy": {"范围": "同批 eager"}}
                text = f"同批 eager 的设备活动累计 {center:.3f} µs。"
            else:
                cfg = tuple(impl["configuration"])
                plan = plans_case["implementations"][name]
                assert cfg == tuple(plan["configuration"][:len(cfg)]) and not any(plan["configuration"][len(cfg):])
                target = next(v for k, v in targets.items() if k[:len(cfg)] == cfg and not any(k[len(cfg):]))
                binary = isa.get(target["symbol"])
                if binary and binary["matching_bytes"]:
                    target["matching_isa_sites"] = binary["mnemonics"]
                assert all(len(l) == 1 and l[0]["details"]["grid"][0] == plan["stage_ctas"][0]
                           and l[0]["details"]["shared memory"] == (cfg[0]+cfg[1])*cfg[2]*cfg[4]*2 for l in invocations)
                details.update(configuration=cfg, compiler=target)
                prediction = timeline(plan)
                record.update(tile=cfg[:3], predicted_us=prediction["predicted_us"],
                              registers=events[0]["details"]["registers per thread"],
                              shared_bytes=events[0]["details"]["shared memory"],
                              max_abs_error=precisions["vs_fp64_with_intermediate_rounding"]["max_abs_error"])
                # In this aligned BSM lowering the last wave still issues if its inputs are all padding.
                # Every 16-byte transfer is one instruction per wave; the cache may service repeated zeros.
                tile_m, tile_n, tile_k = cfg[:3]
                grid = plan["stage_ctas"][0]
                requests = grid * ceil(cfg[11] / tile_k) * sum(
                    ceil(ceil(extent / 16) * 16 * tile_k / 8 / 64) for extent in (tile_m, tile_n))
                reads = details["counters"]["global_load_requests"]
                record.update(panel_vector_wave_loads=requests, total_measured_global_loads=reads,
                              global_loads_outside_panel_estimate=reads - requests)
                details["panel_load_issue"] = {
                    "source_estimate": requests, "all_global_measured": reads,
                    "other_global_reads": reads - requests,
                    "scope": "每个面板包含补零向量的 BSM 发射，所有 CTA 和所有 K 轮次。总读计数还包括通道加法。",
                }
                text = (f"生产模板 TK{cfg[2]} 实测 {center:.3f} µs，原候选预测 {record['predicted_us']:.3f} µs。"
                        f"分步舍入 FP64 最大绝对误差 {record['max_abs_error']:.8g}，"
                        + ("满足声明容差。" if valid else "超出容差。"))
            group[name] = record
            rows.append({"case_id": case["case_id"] + "-" + name, "op": op + " / " + name, "dtype": "bf16",
                         "shapes": [v["shape"] for v in case["contract"]["inputs"].values()], "contract": case["contract"],
                         "actual": {"events": events, "samples_us": times, "details": details},
                         "prediction": prediction, "analysis": text})
        diff = [round(a-b, 3) for a, b in zip(group["selected"]["samples_us"], group["previous"]["samples_us"])]
        summaries.append({"case_id": case["case_id"], "implementations": group,
                          "k128_minus_k64_paired_us": diff, "median_paired_delta_us": median(diff)})
        captions.append(f"{op} 的 K64/K128/eager 分别为 " +
                        "/".join(f"{group[n]['median_us']:.3f}" for n in ("previous","selected","eager")) + " µs")
    return {"round_id": prefix, "device": capture["device"], "uuid": capture["uuid"],
            "captured_at": capture["captured_at"], "source": str(raw), "compiler": str(compiler),
            "plans": str(plans_path), "source_sha256": source_sha, "isa": str(isa_path) if isa else None,
            "description": "使用生产 MACA 模板，完整面板保留原搬运，边界整向量在全波发起 BSM。"
                           + "；".join(captions) + "。",
            "notes": ["两组输入是历史 81947 投影。K128 的资源估计来自此前独立微基准驱动的候选搜索。此次只改变了实际边界搬运的源指针选择。",
                      "原生实现使用相同输入、同一输出地址，逐项检查 GPU eager、CPU 和分步舍入 FP64 参考。"
                      "原始时间保留 11 次交错记录，独立三个 PMU 重放。"],
            "comparisons": summaries, "cases": rows}


def batch_regression(evidence):
    prefix = "batch-production-98213"
    round_data = score_batch(evidence / "batch-98475-manifest.json", evidence / "batch-98475-after.json",
                             evidence / (prefix + "-raw.json.gz"), evidence / (prefix + "-compiler.tgz"),
                             prefix, evidence / "batch-98475-before.json")
    prior_path = evidence / "batch-98475-raw.json.gz"
    with gzip.open(prior_path) as f:
        prior = json.load(f)
    captions = []
    for result, prior_case in zip(round_data["rank_results"], prior["cases"]):
        assert prior_case["case_id"] == result["case_id"]
        result["historical_medians_us"] = {
            k: median(sum(e["duration_us"] for e in launch) for launch in v["invocations"])
            for k, v in prior_case["implementations"].items()
        }
        times = result["candidate_medians_us"]
        captions.append(f"当前所选/每 wave 私有/同批 eager 为 {times['selected']:.3f}/"
                        f"{times['wave_private']:.3f}/{result['eager_median_us']:.3f} µs")
    round_data["historical_raw"] = str(prior_path)
    round_data["description"] = ("批矩阵与单矩阵复用同一个 BSM 边界搬运函数。两组旧输入的三种原生策略均满足数值契约。"
                                 + "；".join(captions) + "。")
    round_data["notes"] += " 本轮是先前两个 BMM 输入的生产代码回归。每组保存旧批次的历史中位数，各批次独立采样。"
    return round_data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, default=Path("build/operator_evidence"))
    p.add_argument("--rounds", type=Path, default=Path("build/operator_rounds"))
    args = p.parse_args()
    additions = {}
    for report in (score(args.evidence), batch_regression(args.evidence)):
        key = report["round_id"]
        (args.rounds / (key + ".json")).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        additions[key] = report["description"]
    journal = args.evidence / "iteration-journal.json"
    previous = json.loads(journal.read_bytes())
    journal.write_text(json.dumps({**additions, **{k:v for k,v in previous.items() if k not in additions}},
                                  ensure_ascii=False, indent=2) + "\n")
