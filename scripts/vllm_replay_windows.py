"""Join tagged vLLM calls to their kernel launches and replay measured stream work."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

from source_operator_round import read_json

DEVICE_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}


def launch_owners(events, calls):
    """Match CPU launches inside nested record_function intervals on the same thread."""
    threads = defaultdict(list)
    for event in events:
        if event.get("ph") != "X":
            continue
        name = event.get("name")
        marker = event.get("cat") == "user_annotation" and name in calls
        if marker or event.get("cat") in {"cuda_runtime", "hip_runtime"}:
            threads[event["pid"], event["tid"]].append((event["ts"], not marker, -event["dur"], event))
    owners, graphs = {}, set()
    for sequence in threads.values():
        stack = []
        for start, runtime, neg_duration, event in sorted(sequence, key=lambda t: t[:3]):
            end = start - neg_duration
            while stack and stack[-1][1] <= start:
                stack.pop()
            if not runtime:
                stack.append((event["name"], end))
                continue
            correlation = event.get("args", {}).get("correlation")
            if correlation is None:
                continue
            if "graphlaunch" in event["name"].lower():
                graphs.add(correlation)
            else:
                for marker, stop in reversed(stack):
                    if end <= stop:
                        owners[correlation] = marker
                        break
    return owners, graphs


def union_us(intervals):
    total = 0.0
    right = float("-inf")
    for begin, end in sorted(intervals):
        total += max(0.0, end - max(begin, right))
        right = max(right, end)
    return total


def load_calls(directory):
    calls = {}
    for path in directory.rglob("contracts-*.json.gz"):
        span = read_json(path)
        for call in span["calls"]:
            entry = span["contracts"][call["id"]]
            calls[call["marker"]] = (call["id"], entry["schema"].split("(", 1)[0], call.get("parent"))
    return calls


def load_prices(paths, rounds, gemms):
    plans, candidates = {}, {}
    for path in paths:
        data = read_json(path)
        for key, item in data["forecasts"].items():
            if item.get("device_body_us") is not None:
                plans.setdefault(key, item["device_body_us"])
    for path in rounds:
        data = read_json(path)
        for row in data.get("contract_comparison", []):
            if row.get("P_us") is not None:
                plans.setdefault(row["case_id"], row["P_us"])
            if row.get("numeric_ok") is True and row.get("C_us") is not None:
                candidates[row["case_id"]] = row["C_us"]
    for gemm in gemms:
        for row in read_json(gemm)["cases"]:
            plans.setdefault(row["id"], row["predicted_us"])
            if row["matches_strategy"] and row["torch_defaults"]["candidate_vs_fp64"]["matches"]:
                candidates[row["id"]] = row["candidate_us"]
    return plans, candidates


def transfer_markers(tagged, native, owners):
    """Pair whole ordered per-stream kernel sequences, then verify each launch geometry."""

    def sequences(events):
        result = defaultdict(list)
        for event in sorted(
            (e for e in events if e.get("ph") == "X" and e.get("cat") in DEVICE_CATEGORIES),
            key=lambda e: e["ts"],
        ):
            result[event["args"].get("stream", event["tid"]), event["cat"]].append(event)
        return result

    right = sequences(native)
    matches = {}
    for stream, left in sequences(tagged).items():
        other = right.get(stream, [])
        if [e["name"] for e in left] != [e["name"] for e in other]:
            continue
        for a, b in zip(left, other):
            x, y = a["args"], b["args"]
            if all(x.get(k) == y.get(k) for k in ("grid", "block", "shared memory", "bytes")):
                marker = owners.get(x.get("correlation"))
                if marker:
                    matches[id(b)] = marker
    return matches


def replay(
    events, calls, predicted, measured, clean_events=None, graph_labels=None, service_samples=None, regions=()
):
    owner, graph = launch_owners(events, calls)
    direct = None
    if clean_events is not None:
        direct = transfer_markers(events, clean_events, owner)
        events = clean_events
        _, graph = launch_owners(events, {})
    calls, predicted, measured = dict(calls), dict(predicted), dict(measured)
    region_by_event = {}
    for i, region in enumerate(regions):
        key, marker = region["key"], f"verified-device-region/{i}"
        calls[marker] = key, region["family"], None
        if region["P_us"] is not None:
            predicted[key] = region["P_us"]
        if region["C_us"] is not None:
            measured[key] = region["C_us"]
        for member in region["members"]:
            region_by_event[member] = marker
    streams, activities, marker_events = defaultdict(list), [], defaultdict(list)
    for event in events:
        if event.get("cat") not in DEVICE_CATEGORIES or event.get("ph") != "X":
            continue
        args = event.get("args", {})
        correlation = args.get("correlation")
        marker = direct.get(id(event)) if direct is not None else owner.get(correlation)
        if marker is None and graph_labels is not None:
            marker = graph_labels.get(id(event))
        stream = args.get("stream", event["tid"])
        marker = region_by_event.get((stream, event["ts"]), marker)
        record = {
            "name": event["name"],
            "stream": stream,
            "ts": event["ts"],
            "dur": event["dur"],
            "marker": marker,
            "geometry": {k: args[k] for k in ("grid", "block", "registers per thread", "shared memory", "bytes")
                         if k in args},
            "graph": correlation in graph,
            "cat": event["cat"],
        }
        activities.append(record)
        streams[stream].append(record)
        if marker:
            marker_events[marker].append(record)
    for stream_events in streams.values():
        stream_events.sort(key=lambda e: e["ts"])
        for idx, record in enumerate(stream_events):
            record["index"] = idx
    child_parents = set()
    descendants = defaultdict(set)
    for marker in marker_events:
        parent = calls[marker][2]
        while parent:
            child_parents.add(parent)
            descendants[parent].add(marker)
            parent = calls[parent][2]
    replaceable = {}
    by_signature = defaultdict(list)
    op_for, trace_for = {}, {}
    for marker, group in marker_events.items():
        key, op, _ = calls[marker]
        # Exclusive child accounting. A parent's residual launches are left intact.
        if marker in child_parents:
            continue
        # A wrapper with precisely one launching child and no exclusive activity
        # has the same device body. This recovers the visible cache-write contract.
        parent = calls[marker][2]
        while (
            key not in predicted
            and parent
            and parent not in marker_events
            and descendants[parent] == {marker}
        ):
            parent_key, parent_op, next_parent = calls[parent]
            if parent_key in predicted:
                key, op = parent_key, parent_op
            parent = next_parent
        group.sort(key=lambda e: e["ts"])
        duration = union_us((e["ts"], e["ts"] + e["dur"]) for e in group)
        by_signature[key].append(duration)
        op_for[key] = op
        if key not in trace_for:
            origin = group[0]["ts"]
            trace_for[key] = [
                {
                    "name": e["name"],
                    "start_us": round(e["ts"] - origin, 3),
                    "duration_us": e["dur"],
                    "stream": e["stream"],
                    "details": e["geometry"],
                }
                for e in group
            ]
        if any("mccl" in e["name"].lower() for e in group):
            # Arrivals depend on both ranks; independent streams cannot replay a collective.
            continue
        if (
            len({e["stream"] for e in group}) == 1
            and group[-1]["index"] - group[0]["index"] + 1 == len(group)
            and all(a["ts"] + a["dur"] <= b["ts"] + 0.001 for a, b in zip(group, group[1:]))
        ):
            replaceable[marker] = (key, op)
    origin = min((e["ts"] for e in activities), default=0)
    symbols = Counter(e["name"] for e in activities)
    unresolved = defaultdict(lambda: {"calls": 0, "device_us": 0.0})
    for event in activities:
        if not event["marker"]:
            row = unresolved[event["name"]]
            row["calls"] += 1
            row["device_us"] += event["dur"]
    summary = {
        "device_activities": len(activities),
        "unique_symbols": len(symbols),
        "additional_verified_regions": len(regions),
        "additional_region_members": len(region_by_event),
        "unassigned_symbols": dict(sorted(unresolved.items(), key=lambda x: -x[1]["device_us"])),
        "tagged_activities": sum(map(len, marker_events.values())),
        "graph_activities": sum(e["graph"] for e in activities),
        "tagged_invocations": len(marker_events),
        "calls_with_contiguous_exclusive_work": len(replaceable),
        "observed_span_us": max((e["ts"] + e["dur"] for e in activities), default=origin) - origin,
        "signatures": {
            key: {
                "op": op_for[key],
                "calls": len(v),
                "native_samples_us": v,
                "first_sample": trace_for[key],
                "observed_median_us": median(v),
                "predicted_us": predicted.get(key),
                "measured_candidate_us": measured.get(key),
            }
            for key, v in by_signature.items()
        },
    }
    lanes = []
    scenarios = [("native", {}), ("source_prediction", predicted), ("measured_implementation", measured)]
    vector_control = {r["key"]: r["vector_control_us"] for r in regions if r.get("vector_control_us") is not None}
    if vector_control:
        scenarios.append(("fp32_vector_decode", vector_control))
    scenarios.extend((name, None) for name in (service_samples or {}))
    for lane_pid, (lane, values) in enumerate(scenarios, 1):
        lanes.append({"ph": "M", "name": "process_name", "pid": lane_pid, "tid": 0, "args": {"name": lane}})
        for stream in streams:
            lanes.append(
                {
                    "ph": "M",
                    "name": "thread_name",
                    "pid": lane_pid,
                    "tid": stream,
                    "args": {"name": f"stream {stream}"},
                }
            )
        changes, priced = [], set()
        all_intervals = []
        for stream, records in streams.items():
            shift = 0.0
            for event in records:
                marker = event["marker"]
                pair = replaceable.get(marker)
                key = pair[0] if pair else None
                time, duration, label = event["ts"] - origin + shift, event["dur"], event["name"]
                # Keep original inter-event gaps; substitute the sum of native kernel
                # bodies once per call. Host release and cross-stream sync are not rescheduled.
                if values is None:
                    observed = service_samples[lane].get((stream, event["ts"]))
                    if observed:
                        duration, label = observed
                        shift += duration - event["dur"]
                        priced.add((stream, event["ts"]))
                        changes.append(duration - event["dur"])
                elif key in values:
                    group = marker_events[marker]
                    if event is not group[0]:
                        shift -= duration
                        continue
                    duration = values[key]
                    shift += duration - event["dur"]
                    priced.add(marker)
                    changes.append(duration - sum(e["dur"] for e in group))
                    label = pair[1]
                all_intervals.append((time, time + duration))
                lanes.append(
                    {
                        "ph": "X",
                        "name": label,
                        "cat": event["cat"],
                        "pid": lane_pid,
                        "tid": stream,
                        "ts": round(time, 3),
                        "dur": round(duration, 3),
                        "args": {"contract": key} if key else {},
                    }
                )
        summary[lane] = {
            "replaced_calls": len(priced),
            "sum_device_time_us": round(sum(end - start for start, end in all_intervals), 3),
            "sum_change_us": round(sum(changes), 3),
            "device_busy_union_us": round(union_us(all_intervals), 3),
            "span_at_fixed_stream_gaps_us": round(max((end for _, end in all_intervals), default=0), 3),
        }
    return summary, lanes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("windows", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--predictions", nargs="+", type=Path, required=True)
    p.add_argument("--measurements", nargs="*", type=Path, default=[])
    p.add_argument("--gemm", type=Path, nargs="*", default=[])
    p.add_argument(
        "--native", type=Path, help="Use these clean-window timings, matching kernels by order and geometry"
    )
    p.add_argument(
        "--decode-mapping", type=Path, help="Compile-enabled, graph-disabled metadata and worker traces"
    )
    p.add_argument("--service-pairs", nargs="*", type=Path, default=[])
    p.add_argument("--region-evidence", type=Path, help="Matched M-RoPE and length-resolved decode regions")
    args = p.parse_args()
    calls = load_calls(args.windows)
    forecast, measured = load_prices(args.predictions, args.measurements, args.gemm)
    from vllm_replay_regions import operation_regions

    full_regions = operation_regions(args.region_evidence) if args.region_evidence else {}
    measured_services = {}
    for path in args.service_pairs:
        artifact = read_json(path)
        name = path.name.split("-")[-2]
        windows = {}
        for window, w in artifact["windows"].items():
            events = {}
            for sample in w["matched_replacements"]:
                row = dict(zip(artifact["columns"], sample))
                duration = row["candidate_kernel_us"] + row["following_d2d_us"]
                events[row["stream"], row["native_ts"]] = (duration, row["role"])
            windows[window] = events
        measured_services["service_" + name] = windows
    templates = defaultdict(list)
    if args.decode_mapping:
        from vllm_graph_mapping import step_sequences, match_decode_graphs

        decode_calls = load_calls(args.decode_mapping)
        for pth in args.decode_mapping.rglob("*.pt.trace.json.gz"):
            if "_rank" in pth.name:
                rank = pth.name.split("_rank", 1)[1].split(".", 1)[0]
                templates[rank].extend(
                    step_sequences(read_json(pth)["traceEvents"], decode_calls, launch_owners)
                )
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for path in sorted(args.windows.rglob("*.pt.trace.json.gz")):
        clean = None
        graph_labels, synthetic, mapping = {}, {}, {}
        if args.native and "_rank" in path.name:
            rank = path.name.split("_rank", 1)[1].split(".", 1)[0]
            batch = path.parent.name.rsplit("-", 1)[-1]
            (clean_path,) = args.native.glob(f"**/native-{batch}/*_rank{rank}.*.pt.trace.json.gz")
            native_trace = read_json(clean_path)
            clean = native_trace["traceEvents"]
            if args.decode_mapping:
                graph_labels, synthetic, mapping = match_decode_graphs(
                    clean, templates[rank], decode_calls, launch_owners
                )
        if clean is None and measured_services:
            continue
        samples = {name: values.get(f"{batch}/rank{rank}", {}) for name, values in measured_services.items()}
        rows, lanes = replay(
            read_json(path)["traceEvents"],
            {**calls, **synthetic},
            forecast,
            measured,
            clean,
            graph_labels,
            samples,
            full_regions.get(f"{batch}/rank{rank}", []) if clean is not None else [],
        )
        rows["graph_mapping"] = mapping
        if clean is not None:
            first_activity = min(e["ts"] for e in clean if e.get("ph") == "X")
            rows["native_start_unix_s"] = native_trace["baseTimeNanoseconds"] / 1e9 + first_activity / 1e6
        if not rows["device_activities"]:
            continue
        tag = path.parent.name + "-" + path.name.removesuffix(".pt.trace.json.gz")
        target = args.output / (tag + ".json.gz")
        with gzip.open(target, "wt", compresslevel=3) as f:
            json.dump({"traceEvents": lanes, "displayTimeUnit": "ms"}, f, separators=(",", ":"))
        results[tag] = rows
        print(
            tag,
            rows["tagged_activities"],
            rows["source_prediction"]["replaced_calls"],
            rows["measured_implementation"]["replaced_calls"],
            flush=True,
        )
    with gzip.open(args.output / "summary.json.gz", "wt") as f:
        json.dump(
            {
                "scope": "Separate per-rank stream replay with observed inter-event gaps; private graph nodes retain native durations. No cross-rank or host rescheduling.",
                "windows": results,
            },
            f,
            separators=(",", ":"),
        )


if __name__ == "__main__":
    main()
