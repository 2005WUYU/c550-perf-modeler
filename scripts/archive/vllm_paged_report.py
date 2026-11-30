"""Publish tile feasibility, CPU-reference deviations and native paged-attention measurements."""

import json
from source_operator_round import ROOT, read_json, write_json


def main():
    evidence = ROOT / "build/operator_evidence"
    parent = read_json(evidence / "vllm-moe-98901-context-forecasts.json.gz")
    native = read_json(evidence / "vllm-paged-98912-physical.json.gz")
    cases = []
    requests = {}
    for binding in parent["bindings"]:
        if binding["op"] == "vllm::unified_attention_with_output":
            work = binding["work"]
            requests.setdefault(tuple(work["seq_lens"]), parent["forecasts"][binding["forecast_id"]])
    for row in native:
        lens = tuple(t[2] for t in row["tiles"])
        prec = requests[lens]
        contract = prec["contract"]
        n = row["native"]
        c = row["tile_candidate"]
        ctrl = row["register_atom_control"]
        name = "kv-" + "-".join(map(str, lens))
        cases.append(
            {
                "case_id": name,
                "op": "vllm::unified_attention_with_output",
                "dtype": "bf16",
                "contract": contract,
                "shapes": {k: v["shape"] for k, v in contract["inputs"].items()},
                "prediction": {
                    "predicted_us": row["P_us"],
                    "policy": prec["selected"]["strategy"],
                    "events": [{"name": "完整分页语义的所选方案", "start_us": 0, "duration_us": row["P_us"]}],
                },
                "actual": {
                    "events": n["activities"][len(n["activities"]) // 2],
                    "details": {
                        "原生 FA 与输出写回中位数 (µs)": n["us"],
                        "所选注意力分块的实现中位数 (µs)": c.get("us"),
                        "编译诊断": c.get("error"),
                        "原子分块对照 (µs)": ctrl.get("us"),
                        "输入位置": "实际长度、形状和 stride；页号与输入值由固定种子构造，所有实现共用。",
                        "精度": "BF16 输入，独立 CPU FP32 softmax 后舍入到 BF16。",
                        "原生数值 RMS 绝对差": n["rms_abs"],
                        "分块实现数值 RMS 绝对差": c.get("rms_abs"),
                        "原生计数": n["pmu"]["sdk_counts"],
                    },
                },
                "analysis": "实现沿用所选 Q/K/V 外层分块，直接加载页内 K/V。其余跨阶段落盘安排与完整预测有差异。",
            }
        )
    rid = "vllm-paged-98912"
    write_json(
        ROOT / f"build/operator_rounds/{rid}.json",
        {
            "round_id": rid,
            "device": "MetaX C550",
            "description": "真实服务两种变长分页输入。对比默认 FA 分阶段 API、所选分块和原子分块，并记录编译器 Shared 需求。",
            "完整原始活动和计数": "build/operator_evidence/vllm-paged-98912-physical.json.gz",
            "cases": cases,
        },
    )


if __name__ == "__main__":
    main()
