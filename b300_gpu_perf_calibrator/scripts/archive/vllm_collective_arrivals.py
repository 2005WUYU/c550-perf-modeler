"""Compare both TP ranks' MCCL arrival and completion on one host's Kineto time base."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median


def collectives(path):
    with gzip.open(path, "rt") as stream:
        trace = json.load(stream)
    base = trace["baseTimeNanoseconds"]
    events = [
        event for event in trace["traceEvents"]
        if event.get("cat") == "kernel" and "mccl" in event["name"].lower()
    ]
    return base, sorted(events, key=lambda event: event["ts"])


def compare(directory):
    paths = sorted(directory.glob("*_rank*.pt.trace.json.gz"))
    (base0, seq0), (base1, seq1) = [collectives(path) for path in paths]
    geometry = lambda event: (event["name"], event["args"]["grid"], event["args"]["block"])
    if list(map(geometry, seq0)) != list(map(geometry, seq1)):
        return {"matched": False, "rank_counts": [len(seq0), len(seq1)]}
    by_name = defaultdict(list)
    for a, b in zip(seq0, seq1):
        start0 = a["ts"]
        start1 = b["ts"] + (base1 - base0) / 1000
        end0 = start0 + a["dur"]
        end1 = start1 + b["dur"]
        latest_start = max(start0, start1)
        by_name[a["name"]].append({
            "arrival_skew_us": abs(start0 - start1),
            "later_rank_duration_us": a["dur"] if start0 > start1 else b["dur"],
            "all_ranks_complete_after_arrival_us": max(end0, end1) - latest_start,
            "rank0_us": a["dur"], "rank1_us": b["dur"],
            "intervals_overlap": min(end0, end1) >= latest_start,
        })
    families = {}
    for name, pairs in by_name.items():
        families[name] = {
            "pairs": len(pairs),
            "overlapping_pairs": sum(pair["intervals_overlap"] for pair in pairs),
            "median": {field: round(median(p[field] for p in pairs), 3)
                       for field in pairs[0] if field != "intervals_overlap"},
        }
    return {"matched": True, "pairs": len(seq0), "families": families}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_windows", type=Path)
    parser.add_argument("marked_windows", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = {"scope": (
        "One host, per window. Rank sequences must match on the ordered kernel name, "
        "grid and block. Device duration on the later-arriving rank still includes kernel execution and synchronization."
    )}
    for key, root in (("native", args.native_windows), ("marked", args.marked_windows)):
        report[key] = {p.name: compare(p) for p in sorted(root.iterdir()) if p.is_dir()}
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
