"""Pair complete native and replacement GPU graph executions and interleaved eager spans."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from vllm_combined_service_profile import device_to_device, family


def segments(path):
    with gzip.open(path, "rt") as source:
        events = json.load(source)["traceEvents"]
    graphs = {e["args"]["correlation"] for e in events
              if "graphlaunch" in e.get("name", "").lower() and "correlation" in e.get("args", {})}
    streams = defaultdict(list)
    for event in events:
        if event.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}:
            streams[event["args"].get("stream", event["tid"])].append(event)
    result = {}
    for stream, activity in streams.items():
        activity.sort(key=lambda e: e["ts"])
        spans = []
        for i, event in enumerate(activity):
            if event["cat"] != "kernel":
                continue
            correlation = event["args"].get("correlation")
            group = correlation if correlation in graphs else None
            if not spans or spans[-1][0] != group:
                spans.append((group, []))
            role = family(event["name"])
            copy_us = 0.
            if role in {"selected_silu", "selected_sum"} and i + 1 < len(activity):
                next_event = activity[i + 1]
                if device_to_device(next_event):
                    copy_us = next_event["dur"]
            spans[-1][1].append((event, role, copy_us))
        if spans:
            result[stream] = spans
    return result


def same_operation(a, b):
    e, left, _ = a
    f, right, _ = b
    if left and right and right.startswith("selected_"):
        return left == right.replace("selected_", "native_", 1)
    return e["name"] == f["name"]


def geometry(event):
    args = event["args"]
    return [args.get("grid"), args.get("block"), args.get("shared memory")]


def compare(native_path, changed_path):
    native, changed = segments(native_path), segments(changed_path)
    counts = Counter()
    paired = []
    changes = {}
    for stream, spans in native.items():
        other = changed.get(stream, [])
        if len(spans) != len(other):
            counts["native_kernels_unmatched_stream_structure"] += sum(len(items) for _, items in spans)
            continue
        for i, ((graph, left), (alternative, right)) in enumerate(zip(spans, other)):
            kind = "graph" if graph is not None else "eager"
            counts[kind + "_native_spans"] += 1
            if ((graph is None) != (alternative is None) or len(left) != len(right)
                    or not all(same_operation(a, b) for a, b in zip(left, right))):
                continue
            counts[kind + "_matched_spans"] += 1
            aligned_geometry = True
            for (n, _, _), (c, role, _) in zip(left, right):
                if (role and role.startswith("selected_")) or geometry(n) == geometry(c):
                    continue
                aligned_geometry = False
                key = json.dumps([n["name"], geometry(n), geometry(c)], separators=(",", ":"))
                row = changes.setdefault(key, {"symbol": n["name"], "native_geometry": geometry(n),
                                               "candidate_geometry": geometry(c), "calls": 0,
                                               "native_us": 0., "candidate_us": 0.})
                row["calls"] += 1
                row["native_us"] += n["dur"]
                row["candidate_us"] += c["dur"]
            if aligned_geometry:
                counts[kind + "_identical_unchanged_geometry"] += 1
            for j, ((n, _, _), (c, role, copy_us)) in enumerate(zip(left, right)):
                if role and role.startswith("selected_"):
                    paired.append([stream, i, j, n["ts"], c["ts"], n["dur"], c["dur"], copy_us, role,
                                   aligned_geometry])
    return {"segments": counts, "unmodified_symbols_with_geometry_changes": list(changes.values()),
            "matched_replacements": paired}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("replacement", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = {
        "columns": ["stream", "span_order", "kernel_order", "native_ts", "candidate_ts",
                    "native_us", "candidate_kernel_us", "following_d2d_us", "role",
                    "unchanged_geometry_identical"], "windows": {},
        "scope": "Pair whole consecutive graph-launch kernel bodies and complete intervening spans, "
                 "matching stream and span order, every unchanged kernel name, and the semantic "
                 "family for replacements. The final column identifies spans whose unchanged "
                 "kernels also match every launch geometry.",
    }
    for path in sorted(args.replacement.rglob("*_rank*.pt.trace.json.gz")):
        batch = path.parent.name.rsplit("-", 1)[-1]
        rank = path.name.split("_rank", 1)[1].split(".", 1)[0]
        native_path, = args.native.rglob(f"native-{batch}/*_rank{rank}.*.pt.trace.json.gz")
        report["windows"][f"{batch}/rank{rank}"] = compare(native_path, path)
    with gzip.open(args.output, "wt") as result:
        json.dump(report, result, separators=(",", ":"))
