"""Compare pinned scalar readback after a DMA or a known kernel on the same device stream."""

import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import random
from statistics import median
import tempfile
import time

import torch
from perf_modeler.c550_harness.operator_trace import extract_invocations


def operands(case):
    spec = case["inputs"]["x"]
    dt = getattr(torch, case["torch_dtype"])
    size = spec["offset_elements"] + 1
    # Work outside the scalar's logical view changes the producer duration without changing the read contract.
    backing = torch.ones(max(size, 262144), device="cuda", dtype=dt)
    src = backing.as_strided(spec["shape"], spec["strides"], spec["offset_elements"])
    other = torch.ones_like(backing)
    host = torch.empty(spec["shape"], dtype=dt, pin_memory=True)
    return backing, src, other, host


def measure(cases, repeats):
    bundles = {case["id"]: operands(case) for case in cases}
    names = [
        (k, mode, route)
        for k in bundles
        for mode in (
            "previous_d2h",
            "independent",
            "dependent",
            "independent_synchronized",
            "dependent_synchronized",
        )
        for route in ("native", "pinned")
    ]
    stream = torch.cuda.current_stream()
    trials = {}
    rng = random.Random(197206)
    for backing, src, other, host in bundles.values():
        backing.add_(1)
        other.add_(1)
        host.copy_(src, non_blocking=True)
        src.item()
    torch.cuda.synchronize()
    acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=acts) as prof:
        for step in range(repeats):
            order = list(names)
            rng.shuffle(order)
            for case, mode, route in order:
                backing, src, other, host = bundles[case]
                key = f"{case}/{mode}/{route}/{step}"
                with torch.profiler.record_function("pre/" + key):
                    if mode == "previous_d2h":
                        host.copy_(src, non_blocking=True)
                    else:
                        (other if mode.startswith("independent") else backing).add_(1)
                if mode.endswith("_synchronized"):
                    stream.synchronize()
                with torch.profiler.record_function("read/" + key):
                    start = time.perf_counter_ns()
                    if route == "native":
                        value = src.item()
                    else:
                        host.copy_(src, non_blocking=True)
                        stream.synchronize()
                        value = host.item()
                    end = time.perf_counter_ns()
                trials[key] = {"value": value, "host_wall_us": (end - start) / 1000}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "scalar.json"
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    owned = extract_invocations(events, [f"{kind}/{key}" for key in trials for kind in ("pre", "read")])
    groups = {}
    for key, row in trials.items():
        row.update(predecessor=owned["pre/" + key], read=owned["read/" + key])
        (event,) = row["read"]
        assert "DtoH" in event["name"] and event["details"]["kind"] == "gpu_memcpy"
        token = key.rsplit("/", 1)[0]
        groups.setdefault(token, []).append(row)
    return {
        name: {
            "device_p50_us": median(x["read"][0]["duration_us"] for x in rows),
            "host_p50_us": median(x["host_wall_us"] for x in rows),
            "samples": rows,
        }
        for name, rows in groups.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=13)
    args = p.parse_args()
    cases = json.loads(args.manifest.read_text())["cases"]
    result = {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "groups": measure(cases, args.repeats),
    }
    args.output.write_bytes(gzip.compress(json.dumps(result, separators=(",", ":")).encode()))
    print({k: v["device_p50_us"] for k, v in result["groups"].items() if k.endswith("/native")})
