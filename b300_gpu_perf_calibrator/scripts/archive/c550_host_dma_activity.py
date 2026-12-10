"""Measure same-stream DMA device activities; the host enqueue interval is excluded."""

import argparse
import gzip
import json
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory

import torch


def measure(direction, size, route, repeats):
    pinned = route != "pageable"
    host = torch.empty(size, dtype=torch.uint8, pin_memory=pinned)
    device = torch.empty(size, dtype=torch.uint8, device="cuda")
    src, dst = (host, device) if direction == "h2d" else (device, host)
    src.copy_(torch.arange(size, dtype=torch.uint8, device=src.device))
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    graph = None
    with torch.cuda.stream(stream):
        for _ in range(3):
            dst.copy_(src, non_blocking=True)
        stream.synchronize()
        if route == "graph_pinned":
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            dst.copy_(src, non_blocking=True)
            graph.capture_end()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            for _ in range(repeats):
                if graph is None:
                    dst.copy_(src, non_blocking=True)
                else:
                    graph.replay()
            stream.synchronize()
    with TemporaryDirectory(dir=".") as tmp:
        trace = Path(tmp) / "dma.json"
        prof.export_chrome_trace(str(trace))
        events = [
            e for e in json.loads(trace.read_bytes())["traceEvents"] if e.get("cat") == "gpu_memcpy"
        ]
    if len(events) != repeats:
        raise RuntimeError(
            f"{direction}/{size}/{route}: expected {repeats} DMA activities, got {len(events)}"
        )
    samples = [{k: event[k] for k in ("name", "ts", "dur", "args")} for event in events]
    return {
        "direction": direction,
        "route": route,
        "payload_bytes": size,
        "events": samples,
        "median_us": median(e["dur"] for e in samples),
        "bitwise_equal": torch.equal(src.cpu(), dst.cpu()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=13)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    cases = [
        (d, n, r)
        for d in ("h2d", "d2h")
        for n in args.sizes
        for r in ("pinned", "pageable", "graph_pinned")
    ]
    Random(714).shuffle(cases)
    rows = [measure(*case, args.repeats) for case in cases]
    with gzip.open(args.output, "wt") as stream:
        json.dump(
            {"torch": torch.__version__, "device": torch.cuda.get_device_name(0), "cases": rows}, stream
        )
