"""Replay S5A collective input contracts through the public PyTorch source API."""
import argparse
import json
from math import prod
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perf_modeler.operator_entry import evaluate_source

ALL_REDUCE = """import torch.distributed as dist
def layer_all_reduce(x):
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x
"""
ALL_GATHER = """import torch.distributed as dist
def gather_vocab(x):
    out = x.new_empty((dist.get_world_size() * x.shape[0], *x.shape[1:]))
    dist.all_gather_into_tensor(out, x)
    return out
"""


def compare(record, world):
    shape = record["shapes"]["单卡输入"]
    tensor = {"shape": shape, "dtype": "bf16"}
    gather = record["op"] == "MCCL AllGather"
    output = {"shape": [world * shape[0], *shape[1:]], "dtype": "bf16"} if gather else tensor
    inputs = {"x": tensor}
    source = ALL_GATHER if gather else ALL_REDUCE
    deployment = None if gather else {"world_size": world}
    precision = {"min_acc_dtype": "bf16"}
    report = evaluate_source(source, inputs, outputs=output, precision=precision, deployment=deployment)
    group = report["communication_groups"][0]
    stage = report["selected"]["stages"][0]
    policy = {
        "源码": source, "输入": inputs, "输出": output, "精度要求": precision,
        "部署": deployment, "有效通信组": group, "预测协议": stage["comm_protocol"],
        "同流摊销 (μs)": report["predicted_us"], "设备派发 (μs)": stage["launch_sync_us"],
        "设备核 (μs)": report["device_body_us"], "设备核计时口径": report["body_scope"],
        "档案": report["profile_id"],
    }
    event = {"name": f"{stage['comm_protocol']} {group['primitive']}", "start_us": 0,
             "duration_us": report["device_body_us"], "details": policy}
    samples = record["actual"]["samples_us"]
    rank = record["actual"]["details"]["rank"]
    return {
        **record, "prediction": {"predicted_us": report["device_body_us"], "events": [event], "policy": policy},
        "analysis": (f"rank {rank} 的 {len(samples)} 个同位置设备事件中位数为 {median(samples):.3f} μs。"
                     f"每卡输入 {prod(shape)} 个 BF16 元素，公共源码入口预测设备核 {report['device_body_us']:.3f} μs。"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "build/operator_rounds/tp4-kineto.json")
    parser.add_argument("--out", type=Path, default=ROOT / "build/operator_rounds/tp4-public-source.json")
    args = parser.parse_args()
    archive = json.loads(args.archive.read_text())
    world = len({case["actual"]["details"]["rank"] for case in archive["cases"]})
    report = {"round_id": args.out.stem, "device": archive["device"], "sources": archive["sources"],
              "description": "S5A 四卡 decode 的首层输出 AllReduce 和词表 AllGather，经公共 PyTorch 源码入口预测。",
              "notes": ["AllReduce 使用 S5A 已知的 TP 部署。AllGather 从声明的输入分片和返回张量的元素数推算进程组规模。",
                        "每个 rank 的 15 个设备事件取自原 Kineto 归档。预测输入只含源码、签名、精度和相应的部署上下文。",
                        "时间线显示设备核服务时间。同流摊销和设备派发时间分别列在预测事件详情中。"],
              "cases": [compare(case, world) for case in archive["cases"]]}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
