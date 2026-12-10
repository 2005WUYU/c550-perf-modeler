"""Record the explicitly shared gate and recover its single-launch timing scope."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from source_operator_round import _reference_timeline, read_json


def score(raw_path, forecast_path):
    with gzip.open(raw_path, "rt") as stream:
        data = json.load(stream)
    contract = data["contract"]
    report = next(case["report"] for case in read_json(forecast_path)["cases"]
                  if case["case_id"] == contract["case_id"])
    plan = data["plan"]
    # The saved first stage pays for the only external launch. The shared-memory
    # barrier belongs to the kernel and was already present in the forecast.
    body = round(plan["predicted_us"] - plan["stages"][0]["launch_sync_us"], 3)
    cases = []
    for name, impl in data["implementations"].items():
        calls = impl["invocations"]
        samples = [sum(e["duration_us"] for e in call) for call in calls]
        middle = median(samples)
        index = min(range(len(samples)), key=lambda i: abs(samples[i] - middle))
        if name == "eager":
            pred = _reference_timeline(report)
            analysis = f"PyTorch eager 两个核的设备时长之和，中位数 {middle:.3f} µs。"
        else:
            pred = {"predicted_us": body, "events": [{"name": "sigmoid → shared → mul", "duration_us": body,
                    "start_us": 0, "details": {"producer": plan["stages"][0], "consumer": plan["stages"][1]}}],
                    "policy": {"同流事前预测 (µs)": plan["predicted_us"], "事后拆分的核体 (µs)": body,
                               "策略": plan["strategy"]}}
            analysis = (f"保存的同流预测 {plan['predicted_us']:.3f} µs，实测 MACA 共享中间态单核 {middle:.3f} µs。"
                        f"核体口径事后从保存的分解中扣除一次轮间派发，得到 {body:.3f} µs，保留块内同步。"
                        "按候选分块、线程数和共享中间态施工，输入输出访问宽度由编译器生成。")
        details = {"numerics": impl.get("numerics"), "counters": impl["pmu"]["sdk_counts"], "pmu": impl["pmu"]}
        cases.append({"case_id": name, "op": "channel_gate · " + name, "contract": contract,
                      "shapes": [sig["shape"] for sig in contract["inputs"].values()], "dtype": "fp32",
                      "actual": {"samples_us": samples, "events": calls[index], "details": details},
                      "prediction": pred, "analysis": analysis})
    return {"round_id": "native-shared-gate-79143", "device": data["device"], "captured_at": data["captured_at"],
            "planned_at": data["planned_at"], "description": "按新门控算子的已选 CTA 分块，以 256 B 共享内存实现门值复用。",
            "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "forecast", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(score(args.raw, args.forecast), ensure_ascii=False, indent=2) + "\n")
