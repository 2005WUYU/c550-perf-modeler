"""Reprice archived vLLM slot writes and compare wave requests to the same compiled schedules."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import json

from source_operator_round import ROOT, predictor_fingerprint, read_json, timestamp, write_json
from vllm_context_forecast import score
from vllm_campaign_report import predicted_timeline
from perf_modeler.core.indexed_store_issue import wave_groups
from perf_modeler.validation.kv_verification import kv_write_verification, _source_schedule


ROUND = "audit-kv-issue-98934"
EVIDENCE = ROOT / "build/operator_evidence"
ROUNDS = ROOT / "build/operator_rounds"


def main():
    plans = read_json(EVIDENCE / "vllm-kv-write-98907-plans.json.gz")
    source = read_json(ROUNDS / "vllm-kv-write-98907.json")
    raw = read_json(EVIDENCE / "vllm-kv-write-98907-raw.json.gz")
    physical = {c["case_id"]: c for c in raw["cases"]}
    previous = {c["case_id"]: c for c in source["cases"]}
    profile = read_json(ROOT / "profiles/c550_operator_profile.json")
    tasks = []
    for plan in plans["cases"]:
        contract = deepcopy(plans["layouts"][plan["layout"]]["contract"])
        contract["inputs"]["slots"]["sample_indices"] = plan["slots"]
        tasks.append((plan["case_id"], contract))

    started = timestamp()
    digest = predictor_fingerprint()
    with ProcessPoolExecutor(max_workers=4) as pool:
        forecasts = dict(pool.map(score, tasks))
    reports = []
    for case in plans["cases"]:
        key = case["case_id"]
        measured = physical[key]
        prices = forecasts[key]
        strategy = prices["selected"]["strategy"]
        groups = wave_groups(tuple(case["key"]["shape"]), _source_schedule(case["strategy"])[:3],
                             case["strategy"]["vector_width_bytes"] // 2, profile["quota"]["wave_size"])
        active = tuple((i,i+1) for i, slot in enumerate(case["slots"]) if slot >= 0)
        live = wave_groups(tuple(case["key"]["shape"]), _source_schedule(case["strategy"])[:3],
                           case["strategy"]["vector_width_bytes"] // 2, profile["quota"]["wave_size"], active)
        counts = measured["counters"]["candidate"]["sdk_counts"]
        same = _source_schedule(strategy) == _source_schedule(case["strategy"])
        result = deepcopy(previous[key])
        details = dict(result["actual"]["details"])
        result["contract"] = prices["contract"]
        duration = prices["device_body_us"]
        result["prediction"] = {"predicted_us": duration, "policy": strategy,
                                "events": predicted_timeline(prices, duration, "按槽写回")}
        details.update({"上轮实作的选参": case["strategy"], "本次选参匹配实作": same,
                        "上轮实作的请求账本与实测": {"模型读请求": groups + 2*live,
                            "MCPTI 读请求": counts["global_load_requests"], "模型写请求": 2*live,
                            "MCPTI 写请求": counts["global_store_requests"]},
                        "原生设备 µs": measured["device_us"]["native"], "已实现策略设备 µs": measured["device_us"]["candidate"],
                        "本轮对老样本重定价 µs": duration, "老预测 µs": case["P_us"],
                        "本轮所选策略账本": [s.get("row_lookup") for s in prices["selected"]["stages"] if s.get("row_lookup")]})
        if same:
            details["同策略实现减本轮预测 µs"] = round(measured["device_us"]["candidate"] - duration, 3)
        result["actual"]["details"] = details
        result["analysis"] = ("原始配对实测使用同一组 K/V 数据和 slot。按实际 wave 发射而计，"
                              "每组一条 slot 加载，predicate 为真的组执行 K、V 两次读和两次写。")
        reports.append(result)
    matches = kv_write_verification(EVIDENCE, ROUNDS)
    svc = read_json(ROUNDS / "vllm-moe-service-98901.json")
    ids = {r["case_id"] for r in svc["service_comparisons"] if r["family"] == "_C_cache_ops::reshape_and_cache_flash"}
    counts = {str(n): sum(len(matches.get(k, {}).get("cases", [])) == n for k in ids) for n in (0,1,2)}
    filename = EVIDENCE / (ROUND + "-forecasts.json.gz")
    with gzip.open(filename, "wt") as stream:
        json.dump(dict(started=started, completed=timestamp(), model_sha256=digest, forecasts=forecasts),
                  stream, separators=(",", ":"))
    write_json(ROUNDS / (ROUND + ".json"), {"round_id": ROUND, "device": "MetaX C550",
                "description": "按真实 slot 和嵌套调用连接到既有实测；对历史捕获重新定价。末项为独立负槽与末页对照。",
                "service_evidence": {"逐阶段重新定价": str(filename.relative_to(ROOT)),
                                     "原始设备调用与计数器": "build/operator_evidence/vllm-kv-write-98907-raw.json.gz"},
                "contract_evidence_count": counts, "cases": reports})
    print("cases", len(reports), "service bindings", counts, flush=True)


if __name__ == "__main__":
    main()
