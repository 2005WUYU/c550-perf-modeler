"""Offline provenance checks for a trusted plan_check audit directory.

No timing or search is performed. Recompilation compares the measured image
with the source. It cannot prove the source implements the complete schedule.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median

from gpu_perf_sim.op_sim.plans import ProgramPlan
from .experiment import _emit, inputs, read_forecast
from .freeze import SEED, digest, encode, write_new
from .traffic import audit_requests
from .verify_isa import verify


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _observations(row: dict, report: dict, inputs_sha: tuple[str, str], pci: set[str]) -> None:
    pre = row.get("preflight")
    runs = row["runs"]
    if row["status"] in ("numeric_pass", "numeric_failed"):
        _require(pre is not None, "missing preflight")
    observed = ([pre] if pre else []) + runs
    for run in observed:
        pci.add(run["pci_bus_id"])
        _require((run["a_sha256"], run["b_sha256"]) == inputs_sha, "changed input")
        meta = row["binary"]
        _require(run["device"] == report["device"] and all(
            run[k] == meta[k] for k in ("host_sha256", "device_sha256", "entry")
        ), "executable or device changed")
        if row["role"] != "library":
            _require(all(run[k] == meta[k] for k in ("grid", "threads", "dynamic_shared_bytes"))
                     and run["runtime_regs"] == meta["mt_regs"]
                     and run["runtime_static_shared_bytes"] == meta["static_shared_bytes"],
                     "launch changed")
        _require(run["timing_scope"] == "stream_amortized" and
                 run["cache_protocol"] == ("reuse" if run["rings"] == 1 else "rotate_all")
                 and run["batch"] % run["rings"] == 0, "scope mismatch")
        times = run["samples_us"]
        _require(len(times) == (1 if run is pre else report["repeats"]) and
                 all(math.isfinite(t) and t > 0 for t in times), "invalid timing sample")
        _require(run["numeric"]["passed"] == (run["numeric"]["mismatches"] == 0),
                 "invalid numerical status")
    if row["status"] == "numeric_pass":
        _require(all(run["numeric"]["passed"] for run in observed), "invalid acceptance")
        for scope in ("rotate_all", "reuse"):
            group = [x for x in runs if x["cache_protocol"] == scope]
            _require(len(group) == report["rounds"] and
                     median(t for x in group for t in x["samples_us"]) == row[scope]["median_us"],
                     "missing or changed round")
    if row["status"] == "numeric_failed":
        _require(any(not x["numeric"]["passed"] for x in observed)
                 and "rotate_all" not in row and "reuse" not in row, "invalid rejection")


def check_report(report: dict, forecast: dict, sha: str, *, absolute: bool = False) -> set[str]:
    """Check recorded inputs, prices and timing scopes. Does not execute a binary."""
    case = forecast["case"]
    _require(report["case"] == case and report["forecast_sha256"] == sha and report["seed"] == SEED,
             "report not linked to forecast")
    a, b, y = inputs(case, absolute=absolute)
    _require(digest(y.tobytes()) == report["reference_sha256"], "reference changed")
    hashes = digest(a), digest(b)
    pci: set[str] = set()
    roles = ["pick", "control", "control"] + (["library"] if "nt" in forecast["args"] else [])
    _require([r["role"] for r in report["rows"]] == roles, "missing or substituted role")
    for i, row in enumerate(report["rows"]):
        _require(row["slot"] == ("lib" if row["role"] == "library" else str(i)), "slot changed")
        if row["role"] != "library":
            rec = forecast["records"][i]
            ev = rec["evaluated"]
            _require(row["plan_hash"] == rec["plan_hash"] and row["plan_id"] == ev["plan"]["plan_id"]
                     and row["predicted_us"] == ev["composition"]["timing"]["T_stream_chained_us"]
                     and row["strategy"] == rec["strategy"]["region_0"], "substituted plan or price")
        _observations(row, report, hashes, pci)
    _require(len(pci) <= 1, "multiple physical devices")
    return pci


def audit_evidence(path: Path, sha: str, work: Path) -> dict:
    forecast = read_forecast(path, sha)
    raw = (work / "report.json").read_bytes()
    report = json.loads(raw)
    pci = check_report(report, forecast, sha)
    result = dict(case=forecast["case"], forecast_sha256=sha, report_sha256=digest(raw),
                  devices=sorted(pci), rows=[])
    if (work / "absolute.json").exists():
        diagnostic = (work / "absolute.json").read_bytes()
        post = json.loads(diagnostic)
        _require(post["signed_report_sha256"] == digest(raw) and post["input_transform"] == "abs_both"
                 and check_report(post, forecast, sha, absolute=True) == pci,
                 "diagnostic not paired to original")
        for primary, alternate in zip(report["rows"], post["rows"]):
            _require(primary.get("binary") == alternate.get("binary"), "changed diagnostic binary")
        result["absolute_sha256"] = digest(diagnostic)
    if (work / "capture.json").exists():
        trace = (work / "capture.json").read_bytes()
        cap = json.loads(trace)
        chosen = report["rows"][0]
        _require(cap["forecast_sha256"] == sha and
                 cap["original_device_sha256"] == chosen["binary"]["device_sha256"] and
                 cap["observed"]["signed"]["output_sha256"] == chosen["preflight"]["output_sha256"],
                 "unpaired accumulation trace")
        result["capture_sha256"] = digest(trace)
        result["capture_isa"] = verify(work / "capture")
        _require(cap["trace_device_sha256"] == result["capture_isa"]["device_sha256"],
                 "changed instrumented device")
    for row in report["rows"]:
        slot = row["slot"]
        folder = work / slot
        item = dict(slot=slot, status=row["status"], role=row["role"])
        result["rows"].append(item)
        if "binary" not in row:
            item["unavailable"] = row.get("error", row["status"])
            continue
        meta = row["binary"]
        _require(json.loads((folder / "compile.json").read_bytes()) == meta, "compile metadata changed")
        if row["role"] == "library":
            for name, attr in (("plan", "host"), ("kernel.cuh", "source"), ("host.cu", "wrapper")):
                _require(digest((folder / name).read_bytes()) == meta[attr + "_sha256"],
                         "changed library wrapper")
            item["wrapper_verified"] = True
            continue
        rec = forecast["records"][int(slot)]
        plan = ProgramPlan.from_dict(rec["evaluated"]["plan"])
        source, info = _emit(plan, forecast["args"])
        grid = plan.kernels[0].grid
        _require(meta["source_sha256"] == digest(source.encode()) and
                 encode(info) == encode(row["emission"]) and meta["grid"] == list(grid.grid_shape)
                 and meta["threads"] == grid.threads_per_cta and meta["dynamic_shared_bytes"] == info["shared_bytes"]
                 and meta["profile_sha256"] == forecast["profile_hash"], "emitter or launch changed")
        item.update(plan_hash=rec["plan_hash"], emission_reproduced=True)
        if "isa" in meta:
            item["isa"] = verify(folder)
        else:
            item["isa_unavailable"] = meta.get("isa_error", "missing compiler output")
        if "nt" in forecast["args"]:
            item["traffic"] = audit_requests(plan, sector_bytes=128)
    write_new(work / "evidence.json", encode(result))
    return result
