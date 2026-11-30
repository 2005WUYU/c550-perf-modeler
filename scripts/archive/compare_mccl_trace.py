#!/usr/bin/env python3
"""Compare rank-local MCCL kernels from a decode window with the dispatched algorithm.

Each graph in this capture starts with the embedding AllReduce. Compare the next
AllReduce (first layer) and the corresponding vocabulary AllGather across steps.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median
import sys

PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(__file__).resolve().parents[2]
KINETO = ARCHIVE / "realistic_suite/kineto"
sys.path.insert(0, str(PROJECT))

from perf_modeler.core.comm_overlap_model import estimate_comm_device_kernel_us
from perf_modeler.schemas.kernel_schema import StageNode
from perf_modeler.schemas.types import StageKind
from perf_modeler.validation.qwen_inference_model import QwenInferenceModel


def decode_collectives(events):
    graph_reductions = defaultdict(list)
    gathers = []
    for event in sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"]):
        symbol = event["name"].lower()
        if symbol.startswith("mcclkernel_allreduce_"):
            graph_reductions[event["args"]["correlation"]].append(event)
        elif symbol.startswith("mcclkernel_allgather_"):
            gathers.append(event)
    return {"all_reduce": [calls[1] for calls in graph_reductions.values()], "all_gather": gathers}


def compare_case(model, trace, rank, world, operation, calls, steps, config):
    if len(calls) != len(steps):
        raise ValueError(f"{trace.name}: {len(calls)} {operation} calls for {len(steps)} decode steps")
    middle = len(calls) // 2
    event = calls[middle]
    attrs = event["args"]
    step = steps[middle]
    shape = [sum(step["q_lens"]), config["hidden_size"]]
    message = {"Group size": world, "In msg nelems": shape[0] * shape[1], "dtype": config["torch_dtype"]}
    if operation == "all_gather":
        shape = [attrs["In msg nelems"]]
        message = {key: attrs[key] for key in ("Group size", "In msg nelems", "Out msg nelems", "dtype")}
    signature = {"op": "vllm::" + operation, "world_size": world, "device_collective": message}
    geometry = {"kind": "kernel", "name": event["name"], "grid": attrs["grid"], "block": attrs["block"]}
    result = model.predict(signature, activities=[geometry])
    predicted = result["device_body_us"]
    shape_only = model.predict(signature)
    contract = result["geometry"]
    stage = StageNode("comm", operation, StageKind.COLLECTIVE_COMM, (),
                      comm_primitive=operation.replace("_", ""), comm_world_size=signature["world_size"])
    old_us = estimate_comm_device_kernel_us(stage, contract["payload_bytes"], model.profile, protocol="ll")
    samples = []
    for candidate, candidate_step in zip(calls, steps):
        if operation == "all_reduce":
            same_shape = sum(candidate_step["q_lens"]) == shape[0]
        else:
            same_shape = candidate["args"]["In msg nelems"] == shape[0]
        if same_shape and candidate["name"] == event["name"]:
            samples.append(candidate["dur"])
    observed = {"name": event["name"], "stream": attrs["stream"], "start_us": 0,
                "duration_us": event["dur"], "details": {"Kineto ts (μs)": event["ts"], **attrs}}
    conditional = {"协议与拓扑": contract["protocol"], "每卡输入 (B)": contract["raw_bytes"],
                   "独立派发探针的事前判断": shape_only["geometry"]["protocol"],
                   "无核名的事前预测 (μs)": shape_only["device_body_us"],
                   "模型载荷 (B)": contract["payload_bytes"], "旧 LL 环估算 (μs)": round(old_us, 3)}
    first_layer = operation == "all_reduce"
    return {
        "case_id": f"rank{rank}-{operation}", "op": "MCCL " + ("AllReduce" if first_layer else "AllGather"),
        "dtype": config["torch_dtype"], "shapes": {"单卡输入": shape},
        "actual": {"events": [observed], "samples_us": samples, "details": {
            "轨迹文件": str(trace), "rank": rank, "展示步": step["step"],
            "取样": "按步排序取中间一步。计时样本为各步相同位置、输入量和内核符号的设备活动。",
            "调用位置": "图内第二次 AllReduce，对应首层 Attention 输出" if first_layer else "词表分片 AllGather",
            "输入依据": "模型配置的 hidden_size 及 decode 步的 q_lens" if first_layer else "Kineto 集合通信消息元数据"}},
        "prediction": {"events": [{"name": contract["protocol"] + " " + operation,
                                    "start_us": 0, "duration_us": predicted, "details": conditional}],
                       "predicted_us": predicted,
                       "policy": {"依据": "以实际派发符号确定算法与协议，链路时间来自独立微探针。",
                                  **conditional}},
        "analysis": f"{len(samples)} 个同位置样本的中位数为 {median(samples):.3f} μs。"
                    f"采用记录的全连接低延迟算法后，设备核估算从 {old_us:.3f} 变为 {predicted:.3f} μs。"
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, default=KINETO / "results/traces/S5A_tp4_c1")
    parser.add_argument("--model-config", type=Path, default=ARCHIVE / "build/qwen3-32b-vllm-tp2/model-config.json")
    parser.add_argument("--schedule", type=Path, default=KINETO / "tp4-decode-comparison.json")
    parser.add_argument("--output", type=Path, default=PROJECT / "build/operator_rounds/tp4-kineto.json")
    args = parser.parse_args()
    model = QwenInferenceModel(str(PROJECT / "profiles/c550_measured_profile.json"))
    config = json.loads(args.model_config.read_text())
    steps = json.loads(args.schedule.read_text())["schedule"]
    traces = sorted(args.trace_dir.glob("rank*.trace.json.gz"))
    files = {"ranks": [t.name for t in traces], "模型配置": str(args.model_config), "步记录": str(args.schedule)}
    cases = []
    for path in traces:
        with gzip.open(path, "rt") as f:
            trace = json.load(f)
        rank = trace["distributedInfo"]["rank"]
        world = trace["distributedInfo"]["world_size"]
        for operation, calls in decode_collectives(trace["traceEvents"]).items():
            cases.append(compare_case(model, path, rank, world, operation, calls, steps, config))
    report = {
        "round_id": "tp4-kineto", "device": "MetaX C550 · TP4", "sources": files,
        "description": "归档的 TP4 decode 设备轨迹。每个 rank 独立呈现一次层内规约和一次词表分片收集。",
        "notes": ["模型已知派发符号。图中每条真机事件保留原始时间戳和启动几何，横轴从本次 kernel 开始归零。",
                  "AllReduce 的输入形状来自同模型配置与调度记录，AllGather 的消息大小直接来自 Kineto。"],
        "cases": cases
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{args.output}: {len(cases)} rank-local operator cases")


if __name__ == "__main__":
    main()
