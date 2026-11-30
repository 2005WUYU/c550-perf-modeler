"""Shared Kineto capture and representative-sample helpers for device probes.

`profile` runs a set of callables under rotating record_function markers and
groups the asynchronous device activities each one launched; `timed` and
`representative` turn those grouped invocations into a median-centred sample.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from statistics import median
import tempfile

from perf_modeler.c550_harness.operator_trace import extract_invocations


def profile(fns, repeats, prepare=None):
    """Capture paired Kineto invocations for each callable.

    Every callable is warmed up four times, then measured for `repeats` rounds
    whose call order rotates so no callable keeps a fixed position. `prepare`
    can be a common callback or a mapping of names to callbacks run outside
    the timed marker, for example to condition cache residency. Returns
    one list of device invocations per measured round for each callable name.
    """
    import torch

    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    preparation = prepare if isinstance(prepare, Mapping) else dict.fromkeys(fns, prepare)
    for name, f in fns.items():
        for _ in range(4):
            if preparation[name]:
                preparation[name]()
            f()
    torch.cuda.synchronize()
    markers = {key: [] for key in fns}
    with torch.profiler.profile(activities=activities) as p:
        keys = list(fns)
        for i in range(repeats):
            for name in keys[i % len(keys):] + keys[:i % len(keys)]:
                label = f"probe_{name}_{i}"
                if preparation[name]:
                    preparation[name]()
                with torch.profiler.record_function(label):
                    fns[name]()
                markers[name].append(label)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        path = Path(tmp) / "kineto.json"
        p.export_chrome_trace(str(path))
        events = json.loads(path.read_bytes())["traceEvents"]
    groups = extract_invocations(events, sum(markers.values(), []), include_cpu_stack=True)
    return {name: [groups[tag] for tag in tags] for name, tags in markers.items()}


def timed(run):
    """Median device time of one implementation record.

    Returns the rounded median in microseconds, the per-invocation sums and the
    invocation list closest to the median.
    """
    samples = [sum(e["duration_us"] for e in inv) for inv in run["invocations"]]
    center = median(samples)
    typical = min(range(len(samples)), key=lambda i: abs(samples[i] - center))
    return round(center, 3), samples, run["invocations"][typical]


def representative(samples):
    """The invocation list whose summed duration is closest to the median.

    Chrome reports decimal microseconds. Remove binary addition residue before
    comparing tied sums. Returns the median in microseconds, the per-invocation
    sums and the chosen invocation list.
    """
    times = [round(sum(e["duration_us"] for e in run), 9) for run in samples]
    center = median(times)
    return center, times, samples[min(range(len(times)), key=lambda i: abs(times[i] - center))]
