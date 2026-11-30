"""Inventory GPU activities from each vLLM Kineto window and rank without merging ranks."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median


def inventory(path):
    open_trace = gzip.open if path.suffix == ".gz" else open
    with open_trace(path, "rt") as stream:
        trace = json.load(stream)
    samples = defaultdict(list)
    for event in trace["traceEvents"]:
        category = event.get("cat")
        if event.get("ph") == "X" and category in {"kernel", "gpu_memcpy", "gpu_memset"}:
            samples[category, event["name"]].append(event["dur"])
    return [
        {"category": category, "name": name, "calls": len(times), "total_us": sum(times),
         "p50_us": median(times), "min_us": min(times), "max_us": max(times)}
        for (category, name), times in sorted(samples.items(), key=lambda item: -sum(item[1]))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    windows = {}
    for path in sorted(args.windows.rglob("*.pt.trace.json.gz")):
        activities = inventory(path)
        if activities:
            windows[str(path.relative_to(args.windows))] = activities
    with gzip.open(args.output, "wt", encoding="utf-8") as output:
        json.dump({"scope": "Per-worker GPU activities. Durations may overlap.", "windows": windows},
                  output, separators=(",", ":"))


if __name__ == "__main__":
    main()
