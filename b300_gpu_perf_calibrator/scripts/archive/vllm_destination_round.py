"""Forecast four independent destination-writing programs before profiling the new DAG."""

import argparse
import gzip
import json
from source_operator_round import (
    ROOT,
    evaluate_source,
    timestamp,
    predictor_fingerprint,
    read_json,
    write_json,
)


def forecast():
    start = timestamp()
    specs = [
        (
            "channel_gate",
            "def f(x,out):\n    gate, up=x.chunk(2,dim=-1)\n    return out.copy_(F.silu(gate)*up)",
            {"x": [47, 640], "out": [47, 320]},
        ),
        (
            "sum_heads",
            "def f(x,out):\n    return out.copy_(x.float().sum(dim=1).to(out.dtype))",
            {"x": [39, 6, 224], "out": [39, 224]},
        ),
        (
            "element_product",
            "def f(a,b,out):\n    return out.copy_(a*b)",
            {"a": [83, 488], "b": [83, 488], "out": [83, 488]},
        ),
        (
            "contract_projection",
            "def f(a,b,out):\n    return out.copy_(a @ b)",
            {"a": [73, 416], "b": [416, 272], "out": [73, 272]},
        ),
    ]
    cases = []
    for name, code, shapes in specs:
        fields = {k: {"shape": s, "dtype": "bf16"} for k, s in shapes.items()}
        contract = {"code": code, "inputs": fields, "outputs": fields["out"], "precision": {}}
        r = evaluate_source(**contract, include_kernel_spec=True)
        cases.append(
            {
                "id": name,
                "contract": contract,
                "P_us": r["device_body_us"],
                "selected": r["selected"],
                "kernel_spec": r["kernel_spec"],
                "candidate_graphs": r["candidate_graphs"],
            }
        )
    return {
        "started": start,
        "completed": timestamp(),
        "predictor_hash": predictor_fingerprint(),
        "cases": cases,
    }


def publish(evidence, round_id):
    plans = read_json(evidence / f"{round_id}-plans.json.gz")
    measured = read_json(evidence / f"{round_id}-raw.json.gz")
    cases, comparisons = [], []
    for plan in plans["cases"]:
        name = plan["id"]
        results = measured[name]
        selected = results["direct_store"]
        native, copied = results["native"]["us"], results["materialized"]["us"]
        comparison = {
            "case_id": name,
            "P_us": plan["P_us"],
            "C_us": selected["us"],
            "N_us": native,
            "same_kernel_with_copy_us": copied,
            "numeric_ok": all(run["torch_default_vs_cpu"] for run in results.values()),
        }
        comparisons.append(comparison)
        cases.append(
            {
                "case_id": name,
                "op": name,
                "dtype": "bf16",
                "contract": plan["contract"],
                "shapes": {k: v["shape"] for k, v in plan["contract"]["inputs"].items()},
                "prediction": {
                    "predicted_us": plan["P_us"],
                    "policy": plan["selected"]["strategy"],
                    "events": [{"name": plan["selected"]["dag"], "start_us": 0, "duration_us": plan["P_us"]}],
                },
                "actual": {
                    "events": selected["invocations"][len(selected["invocations"]) // 2],
                    "details": {**comparison, "PMU": selected["pmu"]},
                },
                "analysis": "直接写目标和写临时张量再复制使用同一计算核。矩阵乘实现复用所选分块，指令调度由编译器决定。",
            }
        )
    write_json(
        ROOT / f"build/operator_rounds/{round_id}.json",
        {
            "round_id": round_id,
            "device": "MetaX C550",
            "cases": cases,
            "description": "四个新算子契约验证直接写回。固定每个计算核，测量中间张量及复制的额外用时。",
            "service_evidence": {
                "上机前所选分块与 KernelSpec": f"build/operator_evidence/{round_id}-plans.json.gz",
                "三种实现的时间线与计数": f"build/operator_evidence/{round_id}-raw.json.gz",
            },
            "contract_comparison": comparisons,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publish", action="store_true", help="Read saved predictions and device measurements"
    )
    evidence = ROOT / "build/operator_evidence"
    round_id = "vllm-destination-98913"
    if parser.parse_args().publish:
        publish(evidence, round_id)
    else:
        with gzip.open(evidence / f"{round_id}-plans.json.gz", "wt") as f:
            json.dump(forecast(), f, separators=(",", ":"))
