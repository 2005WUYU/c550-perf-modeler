"""Isolate pinned D2H device activity and the synchronous Python scalar return on the same stream."""

import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import median
import time

import torch
from c550_source_candidates import trace_pair
from perf_modeler.c550_harness.operator_trace import extract_invocations


def dma_operations():
    operations = {}
    for size in (1, 2, 4, 8, 16, 32, 64):
        src = torch.arange(size, device="cuda", dtype=torch.uint8)
        dst = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        operations[str(size)] = lambda src=src, dst=dst: dst.copy_(src, non_blocking=True)
    return operations


def scalar_operations(cases):
    operations = {}
    expected = {}
    for case in cases:
        meta = case["inputs"]["x"]
        dtype = getattr(torch, case["torch_dtype"])
        offset = meta["offset_elements"]
        src = torch.full((offset + 1,), case["value"], dtype=dtype, device="cuda")
        view = src.as_strided(meta["shape"], meta["strides"], offset)
        dst = torch.empty(meta["shape"], dtype=dtype, pin_memory=True)
        done = torch.cuda.Event()

        def read_pinned(src=view, host=dst, event=done):
            host.copy_(src, non_blocking=True)
            event.record()
            event.synchronize()
            return host.item()

        for route, op in (("native", view.item), ("pinned", read_pinned)):
            label = case["id"] + "-" + route
            operations[label] = op
            expected[label] = torch.tensor(case["value"], dtype=dtype).item()
    return operations, expected


def measure(operations, repeats):
    marks, events = trace_pair(operations, repeats)
    tags = [item for batch in marks.values() for item in batch]
    owned = extract_invocations(events, tags, include_cpu_stack=True)
    spans = {e["name"]: e["dur"] for e in events if e.get("cat") == "user_annotation"}
    rows = {}
    for name, values in marks.items():
        invocations = [owned[v] for v in values]
        if not all(
            len(call) == 1 and call[0]["details"]["kind"] == "gpu_memcpy" and "DtoH" in call[0]["name"]
            for call in invocations
        ):
            raise ValueError(f"Expected exactly one DtoH device activity for {name}")
        durations = [call[0]["duration_us"] for call in invocations]
        rows[name] = {
            "device_median_us": median(durations),
            "device_samples_us": durations,
            "host_annotation_us": [spans[v] for v in values],
            "invocations": invocations,
        }
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "validate"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--repeats", type=int, default=19)
    args = parser.parse_args()
    expected = {}
    if args.mode == "calibrate":
        operations = dma_operations()
    else:
        cases = json.loads(args.manifest.read_text())["cases"]
        operations, expected = scalar_operations(cases)
    rows = measure(operations, args.repeats)
    for name, value in expected.items():
        actual = operations[name]()
        rows[name]["value_matches"] = type(actual) is type(value) and actual == value
        host = []
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            operations[name]()
            host.append((time.perf_counter_ns() - start) / 1000)
        rows[name]["unprofiled_idle_host_wall_us"] = host
    result = {
        "mode": args.mode,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "measurements": rows,
    }
    args.output.write_bytes(gzip.compress(json.dumps(result).encode()))
    print({k: v["device_median_us"] for k, v in rows.items()})
