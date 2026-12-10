"""Compare RMS device launches in the same fixed native and replacement workloads."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re


def rms_family(symbol):
    selected = re.search(r"\brow_rms<([^>]+)>", symbol)
    if selected:
        arguments = [value.strip() for value in selected[1].split(",")]
        fused = len(arguments) == 5 and arguments[-1] == "true"
        return "selected_fused" if fused else "selected_plain"
    if "FusedAddRMSNormKernel" in symbol:
        return "native_fused"
    if "vllm::rms_norm_" in symbol:
        return "native_plain"
    return None


def rank_windows(path):
    with gzip.open(path, "rt") as stream:
        windows = json.load(stream)["windows"]
    results = {}
    for trace, rows in windows.items():
        match = re.search(r"(b\d+)/.*_rank(\d+)\.", trace)
        counts = defaultdict(int)
        device_us = defaultdict(float)
        names = defaultdict(list)
        for row in rows:
            family = rms_family(row["name"]) if row["category"] == "kernel" else None
            if family:
                counts[family] += row["calls"]
                device_us[family] += row["total_us"]
                names[family].append(row["name"])
        results[f"{match[1]}/rank{match[2]}"] = {
            "calls": counts, "summed_kernel_us": device_us, "symbols": names,
        }
    return results


def activity_gaps(path):
    with gzip.open(path, "rt") as stream:
        trace = json.load(stream)
    intervals = sorted((e["ts"], e["ts"] + e["dur"]) for e in trace["traceEvents"]
                       if e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"})
    end = intervals[0][1]
    gaps = []
    for start, stop in intervals[1:]:
        if start > end:
            gaps.append(start - end)
        end = max(end, stop)
    return {
        "span_us": end - intervals[0][0],
        "no_recorded_gpu_activity_us": sum(gaps),
        "longest_gaps_us": sorted(gaps, reverse=True)[:5],
    }


def add_timeline(arm, root):
    for path in root.rglob("*_rank*.pt.trace.json.gz"):
        batch = path.parent.name.rsplit("-", 1)[-1]
        rank = path.name.split("_rank", 1)[1].split(".", 1)[0]
        arm[f"{batch}/rank{rank}"]["device_timeline"] = activity_gaps(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native-traces", type=Path)
    parser.add_argument("--candidate-traces", type=Path)
    args = parser.parse_args()
    report = {"native": rank_windows(args.native), "candidate": rank_windows(args.candidate)}
    for name, traces in (("native", args.native_traces), ("candidate", args.candidate_traces)):
        if traces:
            add_timeline(report[name], traces)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
