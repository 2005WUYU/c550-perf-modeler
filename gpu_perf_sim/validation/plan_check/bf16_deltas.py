"""Classify strict numerical rejections without changing the pass criterion."""
import json
from pathlib import Path

import numpy as np

from gpu_perf_sim.validation.plan_check.experiment import inputs
from gpu_perf_sim.validation.plan_check.freeze import digest, encode
from gpu_perf_sim.validation.plan_check.replay import restore_output


def _values(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def _rank(x):
    # Treat signed zeros as the same value, and order adjacent finite BF16 numbers.
    return np.where(x >= 32768, 32768 - x.astype(np.int32), x.astype(np.int32))


def classify(ref, actual):
    different = actual != ref
    x, y = actual[different], ref[different]
    if not np.isfinite(_values(x)).all() or not np.isfinite(_values(y)).all():
        raise ValueError("nonfinite value")
    delta = np.abs(_rank(x) - _rank(y))
    far = delta > 1
    return dict(zero_sign_only=int((delta == 0).sum()), adjacent=int((delta == 1).sum()),
                more_than_one_step=int(far.sum()),
                far_max_abs_error=float(np.abs(_values(x[far]) - _values(y[far])).max(initial=0.)),
                far_max_abs_reference=float(np.abs(_values(y[far])).max(initial=0.)))


if __name__ == "__main__":
    groups = {}
    for case in ("tail_nt", "tail_nn", "square_nt", "square_nn"):
        _, _, ref = inputs(case)
        folder = Path(__file__).parent / "round1" / "live" / case
        report = json.loads((folder / "report.json").read_bytes())
        if digest(ref.tobytes()) != report["reference_sha256"]:
            raise ValueError("CPU reference changed")
        groups[case] = {}
        for row in report["rows"]:
            key = row["preflight"]["output_sha256"]
            patch = (folder / "outputs" / f"report-{key}.npz").read_bytes()
            raw = restore_output(ref, patch)
            if digest(raw) != key:
                raise ValueError("output mismatch")
            groups[case][row["slot"]] = classify(ref, np.frombuffer(raw, np.uint16).reshape(ref.shape))
    print(encode(groups).decode(), end="")
