"""Compare sealed per-call forecasts with device event medians. Emit JSON on stdout."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


DEFAULT_DIR = Path(__file__).resolve().parent
MODES = ("eager", "graph")


def _index(rows, source):
    result = {}
    for row in rows:
        key = tuple(row["shape"]), row["placement"]
        if key in result:
            raise ValueError(f"duplicate {source} case {key}")
        result[key] = row
    return result


def _direction(left, right, names):
    def faster(metric):
        a, b = left.get(metric), right.get(metric)
        if a is None or b is None:
            return None
        return "tie" if a == b else names[0] if a < b else names[1]

    p, m = faster("predicted_us"), faster("device_median_us")
    return {"predicted": p, "measured": m, "match": None if None in (p, m) else p == m}


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _case(pred, obs, rounds):
    issues = []
    row = {"shape": pred["shape"], "placement": pred["placement"], "issues": issues}
    if "unsupported" in pred:
        issues.append(f"unsupported: {pred['unsupported']}")
    if "error" in obs:
        issues.append(f"measurement error: {obs['error']}")
    checks = obs.get("checks") or []
    valid = len(checks) == 4 and all(c is True for c in checks) and "error" not in obs
    if not valid and "error" not in obs:
        issues.append(f"missing or failed checks: {checks}")

    for mode in MODES:
        p = pred.get(mode + "_us")
        if not _positive(p) or "unsupported" in pred:
            p = None
            issues.append(f"{mode} prediction unavailable")
        samples = (obs.get("samples") or {}).get(mode) or []
        values = [s.get("device_us") for s in samples]
        m = None
        if valid:
            if values and (rounds is None or len(values) == rounds) and all(map(_positive, values)):
                m = median(values)
            else:
                issues.append(f"{mode} incomplete or invalid device samples")
        row[mode] = {"predicted_us": p, "device_median_us": m, "sample_count": len(values),
                     "ape_pct": None if None in (p, m) else 100 * abs(p - m) / m}
    row["faster_mode"] = _direction(row["eager"], row["graph"], MODES)
    if "device_only_us" in pred:
        baseline = pred["device_only_us"]
        observed = row["eager"]["device_median_us"]
        if not _positive(baseline):
            raise ValueError("missing device-only counterfactual")
        row["device_only"] = dict(predicted_us=baseline, device_median_us=observed,
                                  ape_pct=None if observed is None else 100 * abs(baseline-observed)/observed)
        row["device_only_faster_mode"] = _direction(row["device_only"], row["graph"], MODES)

    # A graph node listing may not be in execution order. Preserve multiplicities.
    kernels = [k for call in pred.get("calls", []) for k in call["kernels"]]
    nodes = obs.get("nodes")
    row["kernel_match"] = row["kernel_order_match"] = None
    if not kernels or nodes is None:
        issues.append(obs.get("node_error") or "missing predicted or captured kernels")
    else:
        expected = [(k["grid"], k["threads"]) for k in kernels]
        actual = [(n["grid"], math.prod(n["block"])) for n in nodes if n["kind"] == 0]
        row["kernel_match"] = sorted(expected) == sorted(actual)
        row["kernel_order_match"] = expected == actual
    return row


def compare(forecast_bytes: bytes, measurements: dict) -> dict:
    """Reject unrelated or incomplete runs before scoring any timing results."""
    digest = hashlib.sha256(forecast_bytes).hexdigest()
    if measurements.get("forecast_sha256") != digest:
        raise ValueError("forecast_sha256 mismatch")
    forecast = json.loads(forecast_bytes)
    design = forecast.get("design", {})
    pred = _index(forecast["cases"], "forecast")
    obs = _index(measurements["cases"], "measurement")
    if not pred or pred.keys() != obs.keys():
        raise ValueError(f"case mismatch: missing={pred.keys()-obs.keys()}, extra={obs.keys()-pred.keys()}")
    if "shapes" in design and "placements" in design:
        expected = {(tuple(s), p) for s in design["shapes"] for p in design["placements"]}
        if expected != pred.keys():
            raise ValueError(f"design mismatch: missing={expected-pred.keys()}, extra={pred.keys()-expected}")

    cases = {k: _case(p, obs[k], design.get("rounds")) for k, p in pred.items()}
    summary = {}
    for mode in (*MODES, "device_only"):
        if not any(mode in r for r in cases.values()):
            continue
        errors = [r[mode]["ape_pct"] for r in cases.values() if r.get(mode, {}).get("ape_pct") is not None]
        summary[mode] = {"scored": len(errors), "mdape_pct": median(errors) if errors else None}
    placements = []
    for shape in dict.fromkeys(s for s, _ in cases):
        a, b = (cases.get((shape, p), {}) for p in ("after", "before"))
        placements.append({"shape": list(shape), **{
            m: _direction(a.get(m, {}), b.get(m, {}), ("after", "before")) for m in MODES
        }})
    return {"forecast_sha256": digest, "summary": summary, "cases": list(cases.values()),
            "faster_placement": placements}


def score(directory=DEFAULT_DIR) -> dict:
    root = Path(directory)
    return compare((root / "forecast.json").read_bytes(),
                   json.loads((root / "measurements.json").read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DEFAULT_DIR)
    print(json.dumps(score(parser.parse_args().directory), indent=2, allow_nan=False))
