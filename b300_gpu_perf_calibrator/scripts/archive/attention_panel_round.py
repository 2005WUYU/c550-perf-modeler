"""Price packed-pool attention from source and export physical panel and paging controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, read_json, timestamp, write_json
from vllm_context_forecast import score
from vllm_decode_holdout import attention_policy, contract


ROUND = "attention-panels-98924"
EVIDENCE = ROOT / "build/operator_evidence"
PLANS = EVIDENCE / f"{ROUND}-plans.json.gz"
PHYSICAL = EVIDENCE / f"{ROUND}-physical.json.gz"
FRESH = ((109, 6, 2, 64), (227, 8, 2, 128), (389, 12, 3, 64))
HISTORY = {76: "vllm-decode-paged-98915-plans", 301: "vllm-decode-blind-98921-plans"}


def predict():
    started = timestamp()
    source_hash = predictor_fingerprint()
    tasks = [(n, contract(n, h, hk, d)) for n, h, hk, d in FRESH]
    for n, name in HISTORY.items():
        archived = read_json(EVIDENCE / f"{name}.json.gz")["forecasts"][str(n)]
        tasks.append((n, archived["contract"]))
    with ProcessPoolExecutor(max_workers=4) as pool:
        forecasts = dict(pool.map(score, tasks))
    batch = {"started": started, "completed": timestamp(), "predictor_hash": source_hash,
             "forecasts": forecasts, "fresh_lengths": [r[0] for r in FRESH]}
    with gzip.open(PLANS, "wt") as stream:
        json.dump(batch, stream, separators=(",", ":"))
    export(batch)


def export(batch):
    atom = read_json(DEFAULT_PROFILE)["compute"]["units"]["mma_bf16"]["mma_tile_mnk"]
    plans = []
    for length, forecast in batch["forecasts"].items():
        n = int(length)
        selected = forecast["selected"]
        strategy = attention_policy(selected)
        historical = None
        if n in HISTORY:
            previous = read_json(EVIDENCE / f"{HISTORY[n]}.json.gz")["forecasts"][str(n)]
            historical = previous["selected"]["strategy"]
        plans.append({"contract": forecast["contract"], "seq_lens": [n], "offsets": [0, 1],
                      "strategy": strategy, "selected_dag": selected["dag"],
                      "launch_groups": [item["stages"] for item in selected["launches"]],
                      "P_us": forecast["device_body_us"], "atom_mnk": atom,
                      "probability_terms": forecast["kernel_spec"]["tags"]["paged_kv"].get("pv_probability_components", 1),
                      "historical_strategy": historical})
        print(n, selected["dag"], forecast["device_body_us"], strategy["tile_sizes"], flush=True)
    write_json(EVIDENCE / f"{ROUND}-tiles.json", plans)


def publish():
    from vllm_campaign_report import predicted_timeline
    from vllm_decode_attention import add_measurements

    batch = read_json(PLANS)
    modes = (("native", "同卡原生"), ("mma_direct", "MMA · BF16 概率"),
             ("mma_fp32_probability", "MMA · 三项 BF16 概率"), ("mma_page_panel", "MMA · 每页一面板"),
             ("vector_direct", "FP32 向量 · 所选分块"), ("vector_page_panel", "FP32 向量 · 每页一面板"),
             ("vector_two_panels", "FP32 向量 · 两面板"), ("vector_one_panel", "FP32 向量 · 单面板"),
             ("identity_table", "连续页 · 恒等页表"), ("linear_addresses", "连续页 · 直接寻址"),
             ("historical_mma", "上轮分块 · MMA"), ("historical_vector", "上轮分块 · FP32 向量"))
    cases = []
    for physical in read_json(PHYSICAL):
        length = physical["tiles"][0][2]
        forecast = batch["forecasts"][str(length)]
        selected = forecast["selected"]
        stage, = selected["stages"]
        issue = stage["matrix_loop"]["attention_issue"]
        lowered = ("vector_direct" if issue["mode"] == "simt" else
                   "mma_fp32_probability" if issue.get("pv_probability_components", 1) > 1 else "mma_direct")
        candidate = physical[lowered]
        native = physical["native"]
        p = forecast["device_body_us"]
        proper_controls = {method: physical[method]["us"] for method in
                           ("mma_direct", "mma_fp32_probability", "vector_direct", "vector_one_panel",
                            "vector_two_panels", "vector_page_panel") if physical.get(method, {}).get("within_default")}
        fastest = min(proper_controls, key=proper_controls.get)
        classification = ("所选实现超出逐元素精度" if not candidate["within_default"] else
                          "合格对照快于所选策略" if proper_controls[fastest] < candidate["us"] else
                          "本轮已测合格实现中所选策略最快")
        occupancy = selected["occupancy"]
        details = {"原生及所选实现": {"预测设备时间 µs": p, "所选实现": lowered,
                                  "分类": classification, "实测最快的合格候选": fastest,
                                  "实测最快合格候选 µs": proper_controls[fastest],
                                  "实现减预测 µs": round(candidate["us"] - p, 3),
                                  "实现与预测绝对差 µs": round(abs(candidate["us"] - p), 3),
                                  "预测减原生 µs": round(p - native["us"], 3),
                                  "所选实现超容差元素": candidate["outside_bf16_default"],
                                  "原生超容差元素": native["outside_bf16_default"]},
                   "设备 UUID": physical["uuid"], "输入 SHA256": physical["input_sha256"],
                   "首测": length in batch["fresh_lengths"], "预测指令账本": issue,
                   "所选策略": attention_policy(selected),
                   "预测资源": {k: occupancy[k] for k in ("live_registers_per_thread", "spill_bytes_per_thread",
                                                       "shared_mem_bytes_per_block")},
                   "资源证据": "编译结果记录具体 Triton 实现的寄存器、spill、shared。依据源图可确定每个跨面板输出条带的在线状态含该条带的 FP32 累加量、行最大值与归一化和；寄存器归属、跨 wave 传值和临时 shared 布局仍依赖落地指令。",
                   "数据范围": "每个输入固定。独立 CPU FP32 参考舍入 BF16。设备时间为七次交错执行的活动之和中位数。"}
        events = add_measurements(physical, modes, details)
        for key, label in modes:
            if key in physical and "compiled" in physical[key]:
                details[label]["编译器资源"] = physical[key]["compiled"]
        policy_error = ("所选实现超出逐元素精度要求。" if not candidate["within_default"]
                        else "所选实现通过逐元素精度对照。")
        contract_data = forecast["contract"]
        cases.append({"case_id": f"kv_{length}", "op": "paged_gqa_decode", "dtype": "bf16",
                      "shapes": {k: v["shape"] for k, v in contract_data["inputs"].items()},
                      "contract": contract_data, "prediction": {"predicted_us": p,
                          "policy": attention_policy(selected), "events": predicted_timeline(forecast, p, "分页注意力")},
                      "actual": {"events": [e for e in events if e["lane_name"] == "同卡原生"],
                                 "comparison_events": [e for e in events if e["lane_name"] != "同卡原生"],
                                 "details": details},
                      "analysis": f"{policy_error}所选实现 {candidate['us']:.3f} µs，预测 {p:.3f} µs。"
                                  "同池同数据的页表对照保持 K/V 物理地址相同。向量面板对照仅改变 K 方向分块。"})
    write_json(ROOT / "build/operator_rounds" / f"{ROUND}.json",
               {"round_id": ROUND, "device": "MetaX C550", "cases": cases,
                "description": "源图选择分页策略，逐项核验分块、概率精度、编译资源及页表读依赖。",
                "service_evidence": {"事前源码、KernelSpec、逐阶段定价": str(PLANS.relative_to(ROOT)),
                                     "七次 Kineto、逐项误差及 MCPTI": str(PHYSICAL.relative_to(ROOT)),
                                     "两轮取回及清理": "build/operator_evidence/attention-panels-98924-cleanup.json"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--probability-round", action="store_true")
    args = parser.parse_args()
    if args.probability_round:
        ROUND = "attention-probability-98925"
        PLANS = EVIDENCE / f"{ROUND}-plans.json.gz"
        PHYSICAL = EVIDENCE / f"{ROUND}-physical.json.gz"
        FRESH = ((143, 8, 2, 64), (263, 12, 3, 128))
        HISTORY = {227: "attention-panels-98924-plans"}
    if args.publish:
        publish()
    elif args.export:
        export(read_json(PLANS))
    else:
        predict()
