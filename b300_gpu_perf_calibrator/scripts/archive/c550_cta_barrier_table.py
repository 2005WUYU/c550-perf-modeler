"""Derive ready/reuse pair costs from independent barrier vs scaffold microprobes."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from source_operator_round import ROOT, read_json, write_json


def paired_us(kineto, first, second):
    def totals(label):
        return [sum(event["duration_us"] for event in invocation) for invocation in kineto[label]]

    return [a - b for a, b in zip(totals(first), totals(second), strict=True)]


def table(raw_path):
    raw = read_json(raw_path)
    groups = defaultdict(dict)
    for case in raw["cases"]:
        n = case["rounds"]
        k = (case["block_threads"], case["grid_ctas"])
        times = case["kineto"]
        groups[k][n] = {}
        for name, control in (("barrier", "scaffold"), ("handoff", "barrier")):
            samples = paired_us(times, name, control)
            groups[k][n][name] = {
                "median_us": median(samples),
                "min_us": min(samples),
                "max_us": max(samples),
                "samples": len(samples),
            }
    raw_digest = sha256(raw_path.read_bytes()).hexdigest()
    rows = []
    for (threads, grid), levels in sorted(groups.items()):
        counts = sorted(levels)
        # Differences between paired curves remove a width-specific constant.
        # Use the two longest sequences to resolve the Kineto clock quantum.
        a, b = counts[-2:]
        slopes = {
            name: (levels[b][name]["median_us"] - levels[a][name]["median_us"]) / (b - a)
            for name in ("barrier", "handoff")
        }
        rows.append(
            {
                "conditions": {"block_threads": threads, "grid_ctas": grid},
                "activity_median_us": {
                    "barrier_pair": max(0.0, slopes["barrier"]),
                    "shared_handoff_increment": max(0.0, slopes["handoff"]),
                },
                "signed_pair_slopes_us": slopes,
                "finite_loop_observations": levels,
                "estimator_counts": [a, b],
                "uuid": raw["uuid"],
                "raw": str(raw_path.relative_to(ROOT)),
                "raw_sha256": raw_digest,
                "source_sha256": raw["source_sha256"],
            }
        )
    return rows


def install(rows, profile_path):
    data = read_json(profile_path)
    data["supplement"]["transient_probes"]["tables"]["cta_barrier_pairs"] = rows
    write_json(profile_path, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument("--profile", type=Path)
    args = p.parse_args()
    rows = table(args.raw.resolve())
    write_json(args.table, rows)
    if args.profile:
        install(rows, args.profile)
