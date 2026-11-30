"""Count actual replacement kernels and their following device copies per rank and stream."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

from vllm_rms_service_profile import rms_family


def device_to_device(event):
    name = event["name"].lower()
    return event["cat"] == "gpu_memcpy" and ("device -> device" in name or "dtod" in name)


def family(name):
    rms = rms_family(name)
    if rms:
        return rms
    symbols = (
        ("vllm::reshape_and_cache_flash_kernel", "native_kv"),
        ("write_slots<", "selected_kv"),
        ("vllm::silu_and_mul_", "native_silu"),
        ("silu_gate<", "selected_silu"),
        ("vllm::moe::moe_sum_", "native_sum"),
        ("sum_routes<", "selected_sum"),
    )
    return next((group for token, group in symbols if token in name), None)


def summarize(path):
    with gzip.open(path, "rt") as src:
        trace = json.load(src)
    streams = defaultdict(list)
    for event in trace["traceEvents"]:
        if event.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}:
            streams[event["args"].get("stream", event["tid"])].append(event)
    groups = {}
    for events in streams.values():
        events.sort(key=lambda e: e["ts"])
        for index, event in enumerate(events):
            op = family(event["name"]) if event["cat"] == "kernel" else None
            if not op:
                continue
            row = groups.setdefault(op, {"kernels": 0, "kernel_us": 0.,
                                         "following_d2d": 0, "following_d2d_us": 0.})
            row["kernels"] += 1
            row["kernel_us"] += event["dur"]
            if op not in {"selected_silu", "selected_sum"} or index + 1 == len(events):
                continue
            following = events[index + 1]
            if device_to_device(following):
                row["following_d2d"] += 1
                row["following_d2d_us"] += following["dur"]
    return groups


def windows(directory):
    result = {}
    for path in sorted(directory.rglob("*_rank*.pt.trace.json.gz")):
        batch = path.parent.name.rsplit("-", 1)[-1]
        rank = path.name.split("_rank", 1)[1].split(".", 1)[0]
        result[f"{batch}/rank{rank}"] = summarize(path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("combined", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--label", default="combined")
    args = parser.parse_args()
    result = {
        "scope": "GPU symbols only. D2D counts are immediate successors on the same stream.",
        "native": windows(args.native), args.label: windows(args.combined),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
