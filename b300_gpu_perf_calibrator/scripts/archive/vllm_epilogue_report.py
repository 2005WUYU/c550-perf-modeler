"""Publish the selected MoE epilogues and the direct-store single-variable control."""

from pathlib import Path
from statistics import mean
from source_operator_round import ROOT, read_json, write_json


def main():
    rawname = "vllm-expert-epilogues-98908-packed-raw.json.gz"
    data = read_json(ROOT / "build/operator_evidence" / rawname)
    plans = read_json(ROOT / "build/operator_evidence/vllm-moe-98908-activation-forecasts.json.gz")
    cases, rows = [], []
    for key, r in data.items():
        p = plans["forecasts"][key]
        n, c, d = (r["profiles"][s] for s in ("native", "selected", "direct_store"))
        t = r["P_us"]
        rows.append(
            {
                "case_id": key,
                "P_us": t,
                "predicted_us": t,
                "N_us": n["us"],
                "native_us": n["us"],
                "C_us": c["us"],
                "prototype_us": c["us"],
                "numeric_ok": c["pytorch_default"],
                "within_tolerance": c["pytorch_default"],
                "realized_gain_us": n["us"] - c["us"],
            }
        )
        cases.append(
            {
                "case_id": key,
                "op": r["op"],
                "dtype": "bf16",
                "contract": p["contract"],
                "shapes": {k: v["shape"] for k, v in p["contract"]["inputs"].items()},
                "prediction": {
                    "predicted_us": t,
                    "policy": p["selected"]["strategy"],
                    "events": [{"name": p["selected"]["dag"], "start_us": 0, "duration_us": t}],
                },
                "actual": {
                    "events": c["activities"][len(c["activities"]) // 2],
                    "details": {
                        "策略实现中位数 (µs)": c["us"],
                        "原生中位数 (µs)": n["us"],
                        "直接写目标缓冲区 (µs)": d["us"],
                        "原生 PMU": n["pmu"]["sdk_counts"],
                        "策略 PMU": c["pmu"]["sdk_counts"],
                        "BF16 参考最大绝对误差": c["max_abs"],
                    },
                },
            }
        )
    identifier = "vllm-expert-epilogues-98908"
    write_json(
        ROOT / f"build/operator_rounds/{identifier}.json",
        {
            "round_id": identifier,
            "device": "MetaX C550",
            "description": "从真实 MoE 选取激活、专家归约两个设备子项。同一输入交替跑默认原生、含显存落盘的所选策略和去掉最后一次拷贝的对照。",
            "事前预测完成时间": plans["completed"],
            "原始设备活动与 PMU": f"build/operator_evidence/{rawname}",
            "精度": "BF16；独立以 FP32 参考按源语义舍入，报告 rtol=0.016、atol=0.00001 及最大绝对误差。",
            "cases": cases,
            "contract_comparison": rows,
        },
    )


if __name__ == "__main__":
    main()
