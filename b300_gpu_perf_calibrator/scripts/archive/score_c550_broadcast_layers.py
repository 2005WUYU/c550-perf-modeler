"""Summarize physical binary broadcast controls without fitting their durations."""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import re
import tarfile


def compact_counts(pmu):
    return {name: {"totals": [sample["total"] for sample in event["samples"]],
                   "after": [sum(sample["after"]) for sample in event["samples"]],
                   "before": [sum(sample["before"]) for sample in event["samples"]]}
            for name, event in pmu.get("events", {}).items()}


def compiler_branches(path):
    with tarfile.open(path) as archive:
        source = archive.extractfile("broadcast.ll").read().decode()
    counts = {}
    for name, body in re.findall(r"^define [^\n]*metaxgpu_kernel void @([^ (]+)[^\n]*\{\n(.*?)^\}",
                                 source, re.MULTILINE | re.DOTALL):
        counts[name] = {opcode: len(re.findall(r"^\s*(?:%[\w.]+ = )?" + opcode + r"\b", body, re.MULTILINE))
                        for opcode in ("mul", "add", "shl", "getelementptr", "load", "store", "br")}
    return counts


def summarize(raw_path, compiler, before_path):
    raw = json.load(gzip.open(raw_path, "rt"))
    before = json.loads(before_path.read_text())["cases"]
    cases = []
    for group in raw["groups"]:
        grouped = defaultdict(list)
        for marker, activities in group["invocations"].items():
            impl, temperature, _ = marker.split("/")
            event, = activities
            grouped[(impl, temperature)].append(event)
        for (impl, temperature), events in grouped.items():
            durations = [e["duration_us"] for e in events]
            time_us = median(durations)
            closest = min(events, key=lambda e: abs(e["duration_us"] - time_us))
            pmu = group["counters"].get(f"{impl}/{temperature}", {})
            details = {key: group[key] for key in ("rows","cols","pitch","vector_stride","dense_stride",
                                                     "input_ptr","output_ptr","vector_ptr","max_abs_error")}
            details.update(preparation=temperature, median_us=time_us,
                           range_us=[min(durations), max(durations)], raw_events=compact_counts(pmu),
                           metric_counts=pmu.get("sdk_counts", {}), metric_issues=pmu.get("issues", []))
            ref = before.get(f"{group['operation']}/{impl}", {}) if group["layout"] == "base" else {}
            pred = ref.get("eager_reference", {}).get("device_body_us")
            cases.append({"case_id": f"{group['operation']}-{group['layout']}-{impl}-{temperature}",
                          "op": f"{group['operation']} / {impl} / {temperature}", "shapes": [[group["rows"],group["cols"]]],
                          "dtype":"fp32", "actual":{"events":[closest], "samples_us":durations, "details":details},
                          "prediction":{"predicted_us":pred, "events": [
                              {"name":group["operation"],"start_us":0,"duration_us":pred}] if pred is not None else [],
                                        "policy":ref.get("eager_reference", {})}})
    return {"round_id":"broadcast-layer-control","device":raw["device"],"uuid":raw["uuid"],
            "description":"行加法、列乘法逐个发射，输入值和输出地址配对。热态先执行同一核，冲刷态先写 64 MiB 并同步。",
            "notes":["ATen 的稠密对照事先物化等值右输入。native_runtime 与 native_dense 调用相同设备符号，仅右输入步幅和地址变化。",
                     "native_special 固定右输入的行列步幅，native_wider 调整线程块大小和网格。基准组各 native 对照共用原 ATen 的二维发射几何，native_wider 单独改变几何。",
                     "padded 保持有效形状，将 x 和输出行距改到 1280 个元素。last_lane 与 padded 共用同一对底层地址，去掉每行末尾一个元素。ATen 可随布局切换派发。",
                     "PMU 在每次独立重放前后读数；报告保留有符号差值和复位后的原始值。SDK DRAM 单位尚未校准成真实字节。"],
            "captured_at":raw["captured_at"],"source":str(raw_path),"forecast":str(before_path),
            "compiler":{"source":str(compiler),"device_llvm_static_opcode_counts":compiler_branches(compiler)},
            "metric_descriptions":raw["metric_descriptions"],"cases":cases}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--compiler",type=Path,required=True)
    parser.add_argument("--before",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=summarize(args.raw,args.compiler,args.before)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
