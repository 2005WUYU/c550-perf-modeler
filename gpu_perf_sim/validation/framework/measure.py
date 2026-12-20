"""Measure the two frozen torch forwards on one idle physical C550 (explicit opt-in)."""
from __future__ import annotations

import argparse
import ctypes as c
import json
import os
from pathlib import Path
import subprocess
import time

from gpu_perf_sim.validation.plan_check.fold_overlap import PCI, check_idle
from gpu_perf_sim.validation.plan_check.freeze import digest, encode, write_new


# MACA mcr/mc_runtime_types.h, mcKernelNodeParams. No device argument access.
class _Kernel(c.Structure):
    _fields_ = [("func", c.c_void_p), ("grid", c.c_uint * 3), ("block", c.c_uint * 3),
                ("shared", c.c_uint), ("args", c.c_void_p), ("extra", c.c_void_p)]


def _checked(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{fn.__name__} returned {rc}")


def _nodes(rt, graph):
    """Enumerate the live graph's launches. Enumeration does not imply execution order."""
    ptr = c.c_void_p(graph.raw_cuda_graph())
    n = c.c_size_t()
    _checked(rt.mcGraphGetNodes, ptr, None, c.byref(n))
    if not 0 < n.value < 1024:
        raise ValueError("unexpected node count")
    nodes = (c.c_void_p * n.value)()
    _checked(rt.mcGraphGetNodes, ptr, nodes, c.byref(n))
    out = []
    for addr in nodes:
        kind = c.c_int()
        node = c.c_void_p(addr)
        _checked(rt.mcGraphNodeGetType, node, c.byref(kind))
        item = {"kind": kind.value}
        if kind.value == 0:
            params = _Kernel()
            _checked(rt.mcGraphKernelNodeGetParams, node, c.byref(params))
            item.update(grid=list(params.grid), block=list(params.block), shared_bytes=params.shared)
        out.append(item)
    return out


def _time(torch, stream, start, end, call, batch):
    stream.synchronize()
    start.record(stream)
    t0 = time.perf_counter_ns()
    for _ in range(batch):
        call()
    t1 = time.perf_counter_ns()
    end.record(stream)
    end.synchronize()
    t2 = time.perf_counter_ns()
    return {"device_us": start.elapsed_time(end) * 1e3 / batch,
            "submit_us": (t1 - t0) / (1e3 * batch), "wall_us": (t2 - t0) / (1e3 * batch)}


def _case(torch, rt, stream, shape, placement, design):
    from .forecast import Reduction, inputs
    model = Reduction(placement, design).eval()
    x = inputs(shape, 0, design)[0].to("cuda")

    def eager():
        return model(x)

    for _ in range(design["warmup"]):
        eager()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        result = eager()
    graph.instantiate()
    report = {"nodes": None, "checks": [], "samples": {"eager": [], "graph": []}}
    try:
        report["nodes"] = _nodes(rt, graph)
    except (AttributeError, RuntimeError, ValueError) as exc:
        report["node_error"] = str(exc)
    for version in (0, 1):
        host, answer = inputs(shape, version, design)
        x.copy_(host)
        report["checks"].append(torch.equal(eager().cpu(), answer))
        graph.replay()
        report["checks"].append(torch.equal(result.cpu(), answer))
    if not all(report["checks"]):
        return dict(report, error="reference mismatch")
    calls = {"eager": eager, "graph": graph.replay}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for call in calls.values():
        _time(torch, stream, start, end, call, design["warmup"])
    for i in range(design["rounds"]):
        for mode in tuple(calls)[::1 if i % 2 == 0 else -1]:
            sample = _time(torch, stream, start, end, calls[mode], design["batch"])
            report["samples"][mode].append(sample)
    return report


def collect(path):
    raw = path.read_bytes()
    frozen = json.loads(raw)
    check_idle(subprocess.check_output(["mx-smi", "-i", "2"], text=True))
    os.environ.update(MACA_VISIBLE_DEVICES="2", HIP_VISIBLE_DEVICES="2", CUDA_VISIBLE_DEVICES="2")
    import torch
    from . import forecast
    if (frozen["source_sha256"] != forecast.source_hash()
            or frozen["forecast_script_sha256"] != digest(Path(forecast.__file__).read_bytes())
            or frozen["torch"] != str(torch.__version__)
            or encode(frozen["design"]) not in (encode(forecast.DESIGN), encode(forecast.TRANSFER))):
        raise ValueError("forecast source, runtime or design changed")
    design = frozen["design"]
    if [(r["shape"], r["placement"]) for r in frozen["cases"]] != [
        (s, p) for s in design["shapes"] for p in design["placements"]
    ]:
        raise ValueError("unexpected case list")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible device")
    rt = c.CDLL("libmcruntime.so")
    bus = c.create_string_buffer(64)
    _checked(rt.mcDeviceGetPCIBusId, bus, len(bus), 0)
    if bus.value.decode().lower() != PCI:
        raise RuntimeError("unexpected PCI address")
    torch.set_num_threads(1)
    stream = torch.cuda.Stream()
    records = []
    with torch.inference_mode(), torch.cuda.stream(stream):
        for row in frozen["cases"]:
            shape, placement = row["shape"], row["placement"]
            print(shape, placement, flush=True)
            record = dict(shape=shape, placement=placement)
            try:
                record.update(_case(torch, rt, stream, shape, placement, design))
            except (ValueError, RuntimeError, AttributeError) as exc:
                record["error"] = str(exc)
                print("measurement error", exc, flush=True)
            records.append(record)
            if "error" in record:
                break  # Do not reuse a potentially invalid capture context.
    return {"forecast_sha256": digest(raw), "measure_script_sha256": digest(Path(__file__).read_bytes()),
            "torch": str(torch.__version__), "pci": PCI, "device": torch.cuda.get_device_name(),
            "cases": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecast", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu-2", action="store_true", required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("provide a new output file")
    report = collect(args.forecast)
    write_new(args.output, encode(report))
    if any("error" in r for r in report["cases"]):
        raise SystemExit(1)
