"""Attach the paired input-cache experiment to its previously forecast KernelSpec."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "build/operator_evidence"
ROUND = "gemm-cache-inputs-98951"
LABELS = {"unconditioned": "常规交替预热", "decoys": "预读两份替身",
          "activation": "预读真实激活", "weight": "预读真实权重", "both": "预读两份真实输入"}


def publish():
    capture_path = EVIDENCE / f"{ROUND}-capture.json.gz"
    raw = json.load(gzip.open(capture_path))
    previous = raw["manifest"]["plan_round"]
    plan_path = EVIDENCE / f"{previous}-plans.json.gz"
    if hashlib.sha256(plan_path.read_bytes()).hexdigest() != raw["contract_sha256"]:
        raise ValueError("Capture and archived forecast use different plans")
    saved = json.load(gzip.open(plan_path))["cases"][raw["manifest"]["case_index"]]
    old_round = json.loads((ROOT / "build/operator_rounds" / f"{previous}.json").read_text())
    case = next(c for c in old_round["cases"] if c["shapes"] == saved["dims"])
    base = raw["treatments"]["unconditioned"]
    points, comparisons, paired = [], [], {}
    predicted = case["prediction"]["predicted_us"]
    for state, runs in raw["treatments"].items():
        label = LABELS[state]
        native, chosen = runs["native"], runs["selected"]
        gaps = [round(a - b, 3) for a, b in zip(chosen["samples_us"], native["samples_us"], strict=True)]
        paired[state] = {"selected_minus_native_us": gaps, "paired_median_us": median(gaps),
                         "separate_medians_difference_us": round(chosen["median_us"] - native["median_us"], 3)}
        points.append({"metric": label + " · 同卡完整核", "model": predicted, "unit": "µs",
                       "measured": f"原生 {native['median_us']:.3f}，所选 {chosen['median_us']:.3f}",
                       "scope": "同一归档预测，未输入缓存状态。两个时间分别为 21 次 Kineto 核体中位数。"})
        for name, run in runs.items():
            if state == "unconditioned" and name == "selected":
                continue
            comparisons.extend({**e, "lane_name": f"{label} · {name}"} for e in run["events"])
    controls = raw["treatments"]["both"]
    for counter, model in [("global_load_requests", sum(saved["report"]["selected"]["stages"][0]["matrix_loop"]
                                                        ["global_wave_loads_by_lane_bytes"].values())),
                           ("shared_load_transactions", saved["report"]["selected"]["stages"][0]["matrix_loop"]
                            ["shared_operand_issue"]["feed_candidates"][saved["selected_feed"]]["wave_reads"])]:
        values = [controls[k]["pmu"]["sdk_counts"][counter] for k in ("native", "selected")]
        points.append({"metric": counter, "model": model, "measured": f"原生 {values[0]}，所选 {values[1]}",
                       "unit": "wave 请求", "scope": "模型列为归档的所选策略。实测为各自的完整核，同输入 MCPTI 独立重放。"})
    reprice_path = EVIDENCE / f"{ROUND}-repricing.json.gz"
    repriced = json.load(gzip.open(reprice_path))["independent_hardware"]
    envelope = repriced["stage"]["native_activity_envelope"]
    stage = saved["report"]["selected"]["stages"][0]
    sequential = stage["mem_net_us"] + stage["comp_net_us"] + stage["pipe_fill_drain_us"]
    writes = stage["matrix_loop"]["global_output_store_issue"]["outputs"][0]
    points.append({"metric": "写回发射的候选下界", "model": round(writes["packed_issue_us_without_shuffle"], 3),
                   "measured": None, "unit": "µs",
                   "scope": f"当时的写回下界取打包存储，忽略打包 shuffle；实际所选二进制写标量，模型单算标量为 {writes['scalar_issue_us']:.3f}。"
                   f"两者均低于访存主项 {stage['mem_net_us']:.3f}，按原合成公式改用标量不改变原核体预测。"})
    points.append({"metric": "原成本项完全串行的算术对照", "model": round(sequential, 3),
                   "measured": base["selected"]["median_us"], "unit": "µs",
                   "scope": f"原模型访存 {stage['mem_net_us']:.3f}、计算 {stage['comp_net_us']:.3f}、流水填排 {stage['pipe_fill_drain_us']:.3f}。"
                   "此行仅将三个模型项相加，未含设备入口。实测列为不加标记的完整核。"})
    points.append({"metric": "同一策略按独立硬件核重算", "model": repriced["device_body_us"],
                   "measured": base["selected"]["median_us"], "unit": "µs",
                   "scope": f"事后核对。原预测 {predicted:.3f}；采用同网格空核微探针插值 {envelope['estimate_us']:.3f}，取代框架通用底噪。"})
    candidates = [{"name": name, "median_us": run["median_us"], "correct": raw["numeric"][name]["outside"] == 0}
                  for name, run in base.items()]
    case.update(case_id="gemm-input-residency", new_shape=False,
                actual={"lane_name": "常规交替预热 · selected", "events": base["selected"]["events"],
                        "samples_us": base["selected"]["samples_us"], "comparison_events": comparisons,
                        "details": {"数值复测": raw["numeric"], "相同重放轮次配对差": paired,
                                    "各条件硬件计数": {s: {name: run["pmu"]["sdk_counts"] for name, run in runs.items()}
                                                   for s, runs in raw["treatments"].items() if s != "unconditioned"},
                                    "设备与运行时": [raw["device"], raw["torch"]]}},
                strategy_evaluation={"selected": "selected", "implemented_as_selected": True, "candidates": candidates,
                                     "scope": "原始 KernelSpec 和相同所选二进制。排名采用本机常规交替预热的数据。核体预测中写回的下界取打包形式，实作写标量；该项在此例未主导合成。"},
                stage_model_comparison=points,
                analysis="每次条件干预前顺序扫过 64 MiB，再以相同的整数归约读取同形真实输入或其替身。"
                         "模型未针对这四种起始状态单独定价。两份真实输入均预读后，所选实现仍慢于本机原生。")
    round_data = {"round_id": ROUND, "description": "GEMM 已选二进制的输入缓存对照", "device": "C550 .112 · GPU 0 · 0000:2b:00.0",
                  "notes": ["沿用 .110 原种子和所选二进制。此轮两路性能均取 .112 的同一块卡；两个节点的库版本分别归档。",
                            "计数器分别重放，dram_read_transactions 保留 SDK 单位，未换算成字节或命中率。"],
                  "cases": [case], "operator_evidence": {
                      "设备轨迹、配对样本与 PMU 原始计数": str(capture_path.relative_to(ROOT)),
                      "原始 KernelSpec 和预测": str(plan_path.relative_to(ROOT)),
                      "相同策略的计时口径重算": str(reprice_path.relative_to(ROOT)),
                      "对应二进制": f"build/operator_evidence/{previous}-device.so.gz",
                      "临时资源清理": f"build/operator_evidence/{ROUND}-cleanup.json"}}
    (ROOT / "build/operator_rounds" / f"{ROUND}.json").write_text(json.dumps(round_data, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    publish()
