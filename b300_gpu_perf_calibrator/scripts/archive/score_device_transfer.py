"""Compare archived first-device predictions and native binaries with their second-device replay."""
import argparse
from collections import defaultdict
import json
from statistics import mean, median
import tarfile

from score_diverse_operator_round import measured
from score_operator_choices import timeline
from source_operator_round import ROOT, fingerprint, read_json, write_json

EVIDENCE = ROOT / "build/operator_evidence"
ROUND_ID = "device-transfer-98629"
CAMPAIGNS = ("inference-98624", "row-max-98626")


def relative(new, baseline):
    return (new / baseline - 1) * 100


def summarize(observations):
    predicted, first, second = zip(*observations)
    return {
        "observations": len(observations),
        "card1_mape_pct": mean(abs(relative(p, a)) for p, a in zip(predicted, first)),
        "card3_mape_pct": mean(abs(relative(p, b)) for p, b in zip(predicted, second)),
        "card3_wape_pct": sum(abs(p - b) for p, b in zip(predicted, second)) / sum(second) * 100,
        "mean_absolute_card_drift_pct": mean(abs(relative(b, a)) for a, b in zip(first, second)),
        "signed_card_drift_of_total_body_pct": relative(sum(second), sum(first)),
    }


def device_record(number, raw, case):
    implementation = case["implementations"]["selected"]
    actual = measured(implementation)
    counters = implementation["pmu"]["sdk_counts"]
    for event in actual["events"]:
        event["lane_name"] = f"卡 {number} · Stream {event['stream']}"
        event["details"] = {**event["details"], "physical_gpu": number, "uuid": raw["uuid"],
                            "mcpti_separate_replay": counters}
    return {
        "physical_gpu": number, "uuid": raw["uuid"], "captured_at": raw["captured_at"],
        "events": actual["events"], "samples_us": actual["samples_us"],
        "body_median_us": median(actual["samples_us"]), "counters": counters,
        "pmu_issues": implementation["pmu"]["issues"], "input_strides": case["input_strides"],
        "output_stride": implementation["output_stride"],
        "numerical_checks": {k: v for k, v in implementation.items()
                             if k.startswith("vs_") or k == "nonfinite_rows_match"},
    }


def score_campaign(prefix):
    origin_path = EVIDENCE / (prefix + "-raw.json.gz")
    replay_path = EVIDENCE / (prefix + "-card3-raw.json.gz")
    manifest_path = EVIDENCE / (prefix + "-manifest.json")
    plans_path = EVIDENCE / (prefix + "-plans.json")
    archive_path = EVIDENCE / (prefix + "-compiler.tgz")
    first, second, manifest, plans = map(read_json, (origin_path, replay_path, manifest_path, plans_path))
    with tarfile.open(archive_path) as archive:
        binary_sha = fingerprint(archive.extractfile("diverse-tiles.so").read())
    for raw in (first, second):
        if (raw["manifest_sha256"], raw["plans_sha256"], raw["compiler"]["other_tiles"]["binary_sha256"]) != (
                fingerprint(manifest_path.read_bytes()), fingerprint(plans_path.read_bytes()), binary_sha):
            raise ValueError(f"Input, schedule, or loaded binary differs in {prefix}")
    if (first["uuid"], fingerprint(origin_path.read_bytes())) != (second["origin_uuid"], second["original_trace_sha256"]):
        raise ValueError(f"Replay does not identify the first trace in {prefix}")
    provenance = {
        "source_trace": origin_path.name, "source_trace_sha256": second["original_trace_sha256"],
        "transfer_trace": replay_path.name, "transfer_trace_sha256": fingerprint(replay_path.read_bytes()),
        "compiler_archive": archive_path.name, "archive_sha256": fingerprint(archive_path.read_bytes()),
        "binary": "diverse-tiles.so", "binary_sha256": binary_sha, "manifest": manifest_path.name,
        "plans": plans_path.name, "manifest_sha256": first["manifest_sha256"], "plans_sha256": first["plans_sha256"],
        "model_sha256": plans["model_sha256"], "profile_sha256": plans["profile_sha256"],
        "forecast_saved_at": plans["created_at"], "manifest_seed": manifest["seed"],
        "device_identities": [{"physical_gpu": number, **{k: raw[k] for k in ("uuid", "device", "torch", "captured_at")}}
                              for number, raw in ((1, first), (3, second))],
    }

    cases = []
    for i, (contract, binding, source, replay) in enumerate(zip(
            manifest["cases"], plans["cases"], first["cases"], second["cases"], strict=True)):
        key = contract["case_id"]
        original, transferred = [c["implementations"]["selected"] for c in (source, replay)]
        plan = binding["implementations"]["selected"]
        if (contract != source["contract"] or contract != replay["contract"] or binding["case_id"] != key
                or not (plan == original["plan"] == transferred["plan"])
                or original["native_tile"] != transferred["native_tile"]):
            raise ValueError(f"Selected binding or contract differs for {prefix}/{key}")
        pred = plan["device_body_us"]
        a, b = device_record(1, first, source), device_record(3, second, replay)
        t1, t3 = a["body_median_us"], b["body_median_us"]
        wave = next((s["wave_reduction"] for s in plan["stages"] if s.get("wave_reduction")), {})
        prior_requests = {key: wave[key] for key in ("wave_load_requests", "wave_store_requests",
                          "source_load_requests_by_lane_bytes", "source_store_requests_by_lane_bytes") if key in wave}
        comparable = ("global_load_requests", "global_store_requests", "inst_executed")
        comparison = {
            "predicted_body_us": pred, "card1_median_body_us": t1, "card3_median_body_us": t3,
            "card1_signed_error_pct": relative(pred, t1), "card3_signed_error_pct": relative(pred, t3),
            "card3_minus_card1_body_us": t3 - t1, "card3_vs_card1_pct": relative(t3, t1),
            "exact_counter_matches": {k: a["counters"][k] == b["counters"][k] for k in comparable},
            "source_wave_request_estimate": prior_requests,
        }
        note = (f"同一计划预报 {pred:.3f} µs，卡 1、卡 3 的核体中位数分别为 {t1:.3f}、{t3:.3f} µs，"
                f"预测相对误差分别为 {relative(pred,t1):+.2f}%、{relative(pred,t3):+.2f}%。"
                f"卡 3 相对卡 1 的实测变化为 {relative(t3,t1):+.2f}%。")
        if prior_requests:
            note += (f" 事前每核 wave 全局读/写请求为 {wave['wave_load_requests']}/{wave['wave_store_requests']}，"
                     f"卡 1 计数为 {a['counters']['global_load_requests']}/{a['counters']['global_store_requests']}，"
                     f"卡 3 为 {b['counters']['global_load_requests']}/{b['counters']['global_store_requests']}。")
        inputs = contract["inputs"]
        cases.append({
            "case_id": f"{prefix}-{key}", "op": contract["op"], "contract": contract,
            "shapes": {name: spec["shape"] for name, spec in inputs.items()},
            "dtype": " / ".join(dict.fromkeys(spec["dtype"] for spec in inputs.values())),
            "prediction": timeline(plan), "analysis": note,
            "actual": {"events": b["events"], "comparison_events": a["events"], "samples_us": b["samples_us"],
                       "details": {"origin_round": prefix, "paired_input_seed": manifest["seed"] + i,
                                   "comparison": comparison, "counters": b["counters"],
                                   "card1": {k: v for k, v in a.items() if k != "events"},
                                   "card3": {k: v for k, v in b.items() if k != "events"},
                                   "native_tile": original["native_tile"], "plans_sha256": first["plans_sha256"],
                                   "binary_sha256": binary_sha}},
        })
    return provenance, cases


def build():
    provenance, cases, campaigns, contracts = {}, [], {}, defaultdict(list)
    for prefix in CAMPAIGNS:
        provenance[prefix], group = score_campaign(prefix)
        cases.extend(group)
        timings = []
        for case in group:
            contract = case["contract"]
            identity = json.dumps([contract[k] for k in ("op", "inputs", "outputs")], sort_keys=True)
            comparison = case["actual"]["details"]["comparison"]
            row = tuple(comparison[k] for k in ("predicted_body_us", "card1_median_body_us", "card3_median_body_us"))
            timings.append(row)
            contracts[identity].append(row)
        campaigns[prefix] = summarize(timings)
    observations = summarize([row for group in contracts.values() for row in group])
    contract_summaries = [summarize(group) for group in contracts.values()]
    keys = ("card1_mape_pct", "card3_mape_pct", "mean_absolute_card_drift_pct")
    macro = {"contracts": len(contracts), **{k: mean(s[k] for s in contract_summaries) for k in keys}}
    by_campaign = {k: mean(s[k] for s in campaigns.values()) for k in keys}
    all_counters = set.intersection(*(set(c["actual"]["details"]["card1"]["counters"]) for c in cases))
    counter_changes = {}
    for counter in sorted(all_counters):
        pairs = [(c["actual"]["details"]["card1"]["counters"][counter],
                  c["actual"]["details"]["card3"]["counters"][counter]) for c in cases]
        counter_changes[counter] = sum(x != y for x, y in pairs)
    matched = sum(all(c["actual"]["details"]["comparison"]["exact_counter_matches"].values()) for c in cases)
    journal = (
        f"同节点同架构 C550 复现性检验。机器 .111 的两张卡使用相同计划、输入种子和原始二进制。按 {len(cases)} 条已选实现等权，"
        f"核体预测 MAPE 在卡 1 为 {observations['card1_mape_pct']:.2f}%，卡 3 为 "
        f"{observations['card3_mape_pct']:.2f}%。两卡实测核体的平均绝对相对变化为 "
        f"{observations['mean_absolute_card_drift_pct']:.2f}%。按 {len(contracts)} 种输入契约等权，"
        f"卡 3 MAPE 为 {macro['card3_mape_pct']:.2f}%。有 {matched}/{len(cases)} 组的全局读请求、写请求和执行指令计数在两卡逐项相等。")
    return {
        "round_id": ROUND_ID, "device": ".111 MetaX C550 · 物理卡 1 / 3", "description": journal,
        "notes": [
            "每张卡取各自 11 次 Kineto 调用的核体时长中位数。每条实测时间线取离本卡中位数最近的一次调用，首核各自归零。硬件计数来自独立的 MCPTI 回放。",
            "每一对卡使用同一输入种子和编译件。89×977 的 FP32 amax 在两次原始实验中使用了不同种子和两种实现。按契约等权时先取这两条的百分误差均值，再与其余九种契约等权平均。",
            "MAPE 按条平均绝对百分误差，WAPE 用所有绝对微秒误差之和除以实测微秒总和。两轮等权则先各自算 MAPE。各项均以原始签署预测为准。",
            f"在 {len(cases)} 组中，L2 读事务数有 {counter_changes['l2_read_transactions']} 组变化，DRAM 读事务数有 {counter_changes['dram_read_transactions']} 组变化。这些是 MCPTI 原始事务计数。",
            "范围限于两张同节点、同架构、同 PyTorch 版本的 C550。此轮未重新编译、搜索策略或标定。"],
        "source_campaigns": provenance, "pairs_with_different_mcpti_counts": counter_changes, "aggregation": {
            "each_original_campaign": campaigns, "each_selected_implementation_equal_weight": observations,
            "each_distinct_contract_equal_weight": macro, "each_campaign_equal_weight": by_campaign,
        }, "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", action="store_true")
    args = parser.parse_args()
    result = build()
    write_json(ROOT / "build/operator_rounds" / (ROUND_ID + ".json"), result)
    if args.journal:
        journal = EVIDENCE / "iteration-journal.json"
        entries = read_json(journal)
        entries.pop(ROUND_ID, None)
        write_json(journal, {ROUND_ID: result["description"], **entries})
    print(json.dumps(result["aggregation"], ensure_ascii=False, indent=2))
