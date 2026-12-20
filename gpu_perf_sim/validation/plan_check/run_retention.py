"""Confirm a paired memory mechanism, scored separately from the main six cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from gpu_perf_sim.validation.plan_check import retention
from gpu_perf_sim.validation.plan_check.retention_forecast import _accesses
from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.validation.plan_check.experiment import measure
from gpu_perf_sim.validation.plan_check.freeze import PROFILE, SEED, digest, encode, write_new


MODES = {"retain": "retained_register", "shared": "retained_shared", "reload": "two_pass_recompute"}


def load_controls(forecast: Path, expected_sha: str) -> dict:
    raw = forecast.read_bytes()
    if digest(raw) != expected_sha:
        raise ValueError("forecast digest mismatch")
    spec = json.loads(raw)
    if spec.get("scope") == "matched_controls_only":
        if len(spec["records"]) != 3:
            raise ValueError("incomplete controls")
        by_mode = {r["mode"]: r["evaluated"] for r in spec["records"]}
        spec = dict(**spec["args"], threads=256, profile_sha256=spec["profile_hash"],
                    records={tag: by_mode[mode] for tag, mode in MODES.items()})
    if spec["profile_sha256"] != digest(PROFILE.read_bytes()) or (
            spec["rows"], spec["width"], spec["threads"]) != (1024, 4096, 256):
        raise ValueError("unexpected profile or shape")
    for tag, strategy in MODES.items():
        plan = spec["records"][tag]["plan"]
        _accesses(ProgramPlan.from_dict(plan), strategy)
        grid = plan["kernels"][0]["grid"]
        if (len(plan["kernels"]) != 1 or grid["threads_per_cta"] != 256 or
                grid["grid_shape"] != [1024, 1, 1] or not plan["strategy_family"].endswith(strategy)):
            raise ValueError("incompatible retention control")
    return spec


def run(forecast: Path, expected_sha: str, out: Path, device: int, pci: str) -> dict:
    load_controls(forecast, expected_sha)
    out.mkdir(parents=True, exist_ok=False)
    pair = retention.compile_pair(out)
    pair["shared"] = retention.compile_shared(out)
    pair["verified"] &= pair["shared"]["verified"]
    write_new(out / "pair.json", encode(pair))
    if not pair["verified"]:
        raise ValueError("could not verify the two load schedules, see pair.json")
    a, b, y = retention.inputs(seed=SEED)
    rows = [dict(role="control", slot=name, binary=pair[name]["binary"], status="compiled", runs=[])
            for name in ("retain", "shared", "reload")]
    measure(rows, out, a, b, y, device, rounds=4, repeats=7, expected_pci=pci)
    result = dict(scope="paired_mechanism_only", forecast_sha256=expected_sha, seed=SEED,
                  pair_sha256=digest(encode(pair)), device=device, rounds=4, repeats=7,
                  reference_sha256=digest(y.tobytes()), rows=rows)
    for row in rows:
        if row["status"] != "compiled":
            continue
        for context in ("rotate_all", "reuse"):
            group = [x["samples_us"] for x in row["runs"] if x["cache_protocol"] == context]
            if len(group) != 4 or any(len(x) != 7 for x in group):
                raise ValueError("incomplete round")
            row[context] = dict(median_us=median(t for x in group for t in x),
                                round_medians_us=[median(x) for x in group])
        row["status"] = "numeric_pass"
    write_new(out / "report.json", encode(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecast", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--pci", required=True)
    args = parser.parse_args()
    data = run(args.forecast, args.sha256, args.directory, args.device, args.pci)
    print(json.dumps([{key: row.get(key) for key in ("slot", "status", "rotate_all", "reuse")}
                      for row in data["rows"]], indent=2))
