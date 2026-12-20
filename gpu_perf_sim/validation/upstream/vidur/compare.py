"""Exercise Microsoft's Vidur stage scheduler from a pinned local checkout."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import simpy


# microsoft/vidur abae7f63aa857300f5cdc6f5e0d27860cd24721b (MIT).
FILES = {
    "entities/base_entity.py": "c49ba989ad1c5aee228eebbab90b9cb3b5a84500ae2d5d3bf18523023c49d1cb",
    "entities/request.py": "cfd33ca52a3b148b02e533feab9d50245ecc0d8104a56d9872e7386090b04545",
    "entities/batch.py": "c0fd31e81b63534f3d55577f119d23cb03bd102f0a37963eec092946468f25be",
    "entities/batch_stage.py": "402cafe9e92ba9dcd8e64b332f5b4d03cd7b9df3d7e47067a24d50d791d8d092",
    "scheduler/replica_stage_scheduler/replica_stage_schduler.py":
        "d5808eac58cb8338788bdca0a7c64a043d71d572461f7e1341b29b26f7c369dc",
}


def load_classes(root):
    """Load unchanged definitions, skipping package imports and global logger setup."""
    namespace = {"logger": logging.getLogger(__name__), "__name__": __name__}
    for rel, digest in FILES.items():
        path = root / "vidur" / rel
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"unexpected Vidur source {path}")
        tree = ast.parse(source, filename=str(path))
        tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
        exec(compile(tree, str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


def vidur_times(api, durations, gap):
    """Use seconds for the Vidur clock. One batch carries one whole forward."""
    env = simpy.Environment()
    arrivals = (0, gap * 1e-6)
    jobs = [api.Batch(0, [api.Request(t, 1, 1)], [1]) for t in arrivals]

    class Forecast:
        def get_execution_time(self, batch, stage_id):
            seconds = durations[jobs.index(batch)] * 1e-6
            return SimpleNamespace(model_time=seconds, total_time=seconds)

    queue = api.ReplicaStageScheduler(0, 0, True, Forecast())
    completed = []

    def dispatch():
        batch, stage, _ = queue.on_schedule()
        if batch is None:
            return
        batch.on_schedule(env.now)
        stage.on_schedule(env.now)
        yield env.timeout(stage.execution_time)
        stage.on_stage_end(env.now)
        queue.on_stage_end()
        batch.on_batch_end(env.now)
        completed.append(batch)
        env.process(dispatch())

    def arrivals_process():
        queue.add_batch(jobs[0])
        if gap:
            env.process(dispatch())
            yield env.timeout(arrivals[1])
        queue.add_batch(jobs[1])
        env.process(dispatch())

    env.process(arrivals_process())
    env.run()
    if completed != jobs or not queue.is_empty() or not all(b.all_requests_completed for b in jobs):
        raise AssertionError("FIFO or completion mismatch")
    return [(r.scheduled_at * 1e6, r.completed_at * 1e6) for b in jobs for r in b.requests]


def reference(durations, gap):
    """Independent SimPy Resource using microseconds throughout."""
    env = simpy.Environment()
    stage = simpy.Resource(env, capacity=1)
    times = []

    def forward(arrival, duration):
        yield env.timeout(arrival)
        with stage.request() as slot:
            yield slot
            start = env.now
            yield env.timeout(duration)
            times.append((start, env.now))

    for t, cost in zip((0, gap), durations):
        env.process(forward(t, cost))
    env.run()
    return times


def main(root):
    api = load_classes(root)
    raw = (Path(__file__).resolve().parents[2] / "framework/forecast.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "4cd260811cd833ac699977bd45e4f2ff50866f01f66b3880f7176279045a3a55":
        raise ValueError("expected first sealed forecast")
    costs = {}
    for case in json.loads(raw)["cases"]:
        durations = [c["chained_us"] for c in case["calls"]]
        if len(durations) != 3 or sum(durations) != case["eager_us"]:
            raise ValueError("incomplete forward")
        costs.setdefault(tuple(case["shape"]), {})[case["placement"]] = sum(durations)
    print("shape gap_us A_done_us B_start_us B_done_us max_delta_us")
    for shape, pair in costs.items():
        durations = pair["after"], pair["before"]
        for gap in (0, 5, 100):
            actual = vidur_times(api, durations, gap)
            expected = reference(durations, gap)
            diffs = [abs(a-b) for x, y in zip(actual, expected) for a, b in zip(x, y)]
            if len(diffs) != 4 or not all(math.isfinite(d) and d < 1e-9 for d in diffs):
                raise AssertionError((shape, gap, actual, expected))
            print("x".join(map(str, shape)), gap, f"{actual[0][1]:.6f}",
                  f"{actual[1][0]:.6f}", f"{actual[1][1]:.6f}", f"{max(diffs):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vidur_checkout", type=Path)
    main(parser.parse_args().vidur_checkout)
