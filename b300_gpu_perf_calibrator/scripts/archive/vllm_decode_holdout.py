"""Price new decode geometries from tensor contracts, then export the selected tiles for C550."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import gzip
import json
from math import ceil

from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, read_json, timestamp, write_json
from vllm_context_forecast import score
from vllm_paged_attention_source import paged_attention_source


def contract(length, heads, cache_heads, width, page=16):
    used_pages = ceil(length / page)
    pool_pages = 2 * used_pages + 1

    def tensor(shape, strides, dtype="bf16"):
        return {"shape": shape, "stride": strides, "dtype": dtype, "offset": 0}

    query = tensor([1, heads, width], [heads * width, width, 1])
    cache = tensor([pool_pages, cache_heads, page, 2 * width],
                   [page * cache_heads * 2 * width, 2 * width, cache_heads * 2 * width, 1])
    table = tensor([1, used_pages], [used_pages, 1], "int32")
    state = {"kv_cache": cache, "block_table": table, "head_size": width, "head_size_v": width,
             "num_kv_heads": cache_heads, "causal": True}
    return paged_attention_source({"args": [query, None, None, query, None], "context_inputs": state,
                                   "precision": {"rtol": 0.016, "atol": 1e-5}}, [length], [0, 1])


ROUND = "vllm-decode-blind-98921"
EVIDENCE = ROOT / "build/operator_evidence"


def predict():
    cases = ((59, 8, 1, 64), (186, 12, 3, 128), (301, 16, 4, 64))
    tasks = [(length, contract(length, heads, groups, width)) for length, heads, groups, width in cases]
    started = timestamp()
    digest = predictor_fingerprint()
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        forecasts = dict(pool.map(score, tasks))
    with gzip.open(EVIDENCE / (ROUND + "-plans.json.gz"), "wt") as stream:
        json.dump({"started": started, "completed": timestamp(), "predictor_hash": digest,
                   "forecasts": forecasts}, stream, separators=(",", ":"))
    export_tiles(forecasts)


def attention_policy(selected):
    stage = next(s["stage_id"] for s in selected["stages"] if (s.get("matrix_loop") or {}).get("attention_issue"))
    return next((launch["strategy"] for launch in selected["launches"] if stage in launch["stages"]),
                selected["strategy"])


def export_tiles(forecasts):
    profile = read_json(DEFAULT_PROFILE)
    atom = profile["compute"]["units"]["mma_bf16"]["mma_tile_mnk"]
    plans = []
    for length, forecast in forecasts.items():
        selected = forecast["selected"]
        plans.append({"contract": forecast["contract"], "seq_lens": [int(length)], "offsets": [0, 1],
                      "strategy": attention_policy(selected),
                      "launch_groups": [l["stages"] for l in selected["launches"]],
                      "P_us": forecast["device_body_us"], "atom_mnk": atom})
    (EVIDENCE / (ROUND + "-tiles.json")).write_text(json.dumps(plans, separators=(",", ":")))


def publish():
    from vllm_decode_attention import LOWERING_NAMES, add_measurements
    from vllm_campaign_report import predicted_timeline

    plans = EVIDENCE / (ROUND + "-plans.json.gz")
    raw = EVIDENCE / (ROUND + "-physical.json.gz")
    forecasts = read_json(plans)["forecasts"]
    cases = []
    for row in read_json(raw):
        length = row["tiles"][0][2]
        forecast = forecasts[str(length)]
        contract = forecast["contract"]
        details = {"KV 长度": length, "输入 SHA256": row["input_sha256"],
                   "比较口径": "同一 BF16 输入与页表，独立 CPU FP32 参考舍入到 BF16。"}
        modes = (*LOWERING_NAMES, ("materialized_mma_tmp_copy", "按四个落盘阶段执行 · MMA"),
                 ("materialized_vector_tmp_copy", "按四个落盘阶段执行 · FP32 向量"))
        events = add_measurements(row, modes, details)
        selected = forecast["selected"]
        details["QK 和 PV 各自发出的矩阵指令（预测）"] = [
            s["matrix_loop"]["attention_issue"] for s in selected["stages"]
            if (s.get("matrix_loop") or {}).get("attention_issue")
        ]
        if row.get("launch_groups"):
            details["预测为各阶段独立选参"] = [
                {"阶段": launch["stages"], "分块": launch["strategy"]["tile_sizes"],
                 "线程数": launch["strategy"]["block_threads"]} for launch in selected["launches"]
            ]
        p = forecast["device_body_us"]
        cases.append({"case_id": f"tokens_{length}", "op": "paged_gqa_decode", "dtype": "bf16",
                      "shapes": {k: v["shape"] for k, v in contract["inputs"].items()}, "contract": contract,
                      "prediction": {"predicted_us": p, "policy": attention_policy(selected),
                                     "events": predicted_timeline(forecast, p, "分页 decode")},
                      "actual": {"events": [e for e in events if e["lane_name"] == "同卡原生"],
                                 "comparison_events": [e for e in events if e["lane_name"] != "同卡原生"],
                                 "details": details},
                      "analysis": "源码预测先于上机。矩阵核沿用所选注意力分块。向量计算、直接写出和整 V 宽度用于单独测量实现选择。"
                                  "四阶段方案另列 cast、gather、SDPA 与写回。Triton 的底层指令分工仍取决于编译器。"})
    write_json(ROOT / "build/operator_rounds" / (ROUND + ".json"),
               {"round_id": ROUND, "device": "MetaX C550",
                "description": "未测的长度、头数、KV 共享比例和头维度，比较事前定价与同卡实现。",
                "service_evidence": {"事前预测和源码": str(plans.relative_to(ROOT)),
                                     "逐次 Kineto 与 PMU": str(raw.relative_to(ROOT))}, "cases": cases})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--export-tiles", action="store_true")
    args = parser.parse_args()
    if args.publish:
        publish()
    elif args.export_tiles:
        export_tiles(read_json(EVIDENCE / (ROUND + "-plans.json.gz"))["forecasts"])
    else:
        predict()
