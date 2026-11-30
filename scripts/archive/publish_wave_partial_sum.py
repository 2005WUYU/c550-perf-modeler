"""Publish paired device times and counters for cross-wave partial-sum microprobes."""
import gzip
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
ROUND = "wave-partials-98940"
LABELS = {"local": "本 wave 累加", "rendezvous": "加入两次 CTA 屏障",
          "publish": "各 wave 写出部分和", "reduce": "输出 wave 读取并归约"}


def publish():
    evidence = ROOT / "build/operator_evidence" / (ROUND + "-physical.json.gz")
    with gzip.open(evidence, "rt") as source:
        raw = json.load(source)
    cases = []
    for point in raw["cases"]:
        w, f, grid, trips = (point[key] for key in ("waves", "fragments", "grid", "trips"))
        typical, samples = {}, {}
        for mode, invocations in point["traces"].items():
            values = [sum(e["duration_us"] for e in call) for call in invocations]
            samples[mode] = values
            idx = min(range(len(values)), key=lambda i: abs(values[i] - median(values)))
            typical[mode] = [dict(event, lane_name=LABELS[mode]) for event in invocations[idx]]
        counts = {name: probe["sdk_counts"] for name, probe in point["counters"].items()}
        details = {"部分和 FP32 分量数 / lane": f, "参与 wave 数": w, "CTA 数": grid, "重复步数": trips,
                   "每个 CTA 四路共同预留的 shared 字节": (w - 1) * 64 * f * 4,
                   "各路径的核体样本 (µs)": {LABELS[k]: v for k, v in samples.items()},
                   "发布与完整归约的 MCPTI 实测": counts,
                   "按源码标量槽位展开的 wave 读操作数": grid * (w - 1) * f * trips,
                   "逐元素精确核验": point["exact_outputs"]}
        reduction_us = median(samples["reduce"])
        publish_us = median(samples["publish"])
        cases.append({"case_id": f"waves{w}_elements{f}_grid{grid}_trips{trips}",
                      "op": "CTA 内跨 wave 部分和归约微探针", "shapes": [grid, w, 64, f], "dtype": "fp32",
                      "prediction": {"predicted_us": None, "events": [], "policy": "独立硬件微探针"},
                      "actual": {"events": typical["reduce"], "samples_us": samples["reduce"],
                                 "comparison_events": [e for k in ("local", "rendezvous", "publish") for e in typical[k]],
                                 "details": details},
                      "analysis": f"相同 grid、线程数、shared 配额。发布路径中位 {publish_us:.3f} µs，"
                                  f"完整归约中位 {reduction_us:.3f} µs；差值包含读取、FP32 加法与指令调度。"})
    result = {"round_id": ROUND, "device": raw["device"], "cases": cases,
              "description": "FP32 部分和在 CTA 内从多个 wave 交给输出 wave，逐项观察屏障、发布与归约。",
              "operator_evidence": {"逐次 Kineto、计数器与构建版本": str(evidence.relative_to(ROOT))},
              "compiler": raw["compiler"], "uuid": raw["uuid"]}
    dest = ROOT / "build/operator_rounds" / (ROUND + ".json")
    dest.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    publish()
