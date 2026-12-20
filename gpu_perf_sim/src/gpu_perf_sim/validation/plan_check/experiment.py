"""Run an immutable forecast against a separate implementation. No feedback into search."""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from gpu_perf_sim.op_sim.plans import ProgramPlan
from .freeze import CASES, COLD, PROFILE, SEED, digest, encode, workload, write_new


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round finite FP32 values to BF16, nearest-even, without relying on a GPU library."""
    words = x.astype(np.float32, copy=False).view(np.uint32)
    return ((words + 0x7FFF + ((words >> 16) & 1)) >> 16).astype(np.uint16)


def inputs(case: str, *, absolute: bool = False) -> tuple[bytes, bytes, np.ndarray]:
    args = CASES[case]
    if "rows" in args:
        if absolute:
            raise ValueError("sign diagnostic applies to matrix inputs only")
        from .fold import fold_inputs
        a, b, y = fold_inputs(**args, seed=SEED)
    else:
        m, n, k = (args[x] for x in ("m", "n", "k"))
        # Products and every partial sum are exact binary fractions:
        # k * 31**2 < 2**24. Only the final cast rounds, even with reassociation.
        if k * 31**2 >= 2**24:
            raise ValueError("input scale no longer guarantees exact FP32 partial sums")
        rng = np.random.default_rng(SEED)
        x = rng.integers(-31, 32, (m, k), dtype=np.int16).astype(np.float32) / 16
        w = rng.integers(-31, 32, (k, n), dtype=np.int16).astype(np.float32) / 16
        if absolute:
            x, w = np.abs(x), np.abs(w)
        y = bf16_bits(x @ w)
        a, b = bf16_bits(x), bf16_bits(w.T if args["nt"] else w)
    return a.tobytes(), b.tobytes(), y


def check_output(data: bytes, ref: np.ndarray) -> dict:
    if len(data) != ref.nbytes:
        raise ValueError("incorrect output size")
    actual = np.frombuffer(data, dtype=ref.dtype).reshape(ref.shape)
    def unpack(t):
        return (t.astype(np.uint32) << 16).view(np.float32) if t.dtype == np.uint16 else t
    x, y = unpack(actual), unpack(ref)
    good = np.isfinite(x) & (x == y)
    mismatches = int(good.size - good.sum())
    return {
        "elements": int(good.size), "mismatches": mismatches, "passed": mismatches == 0,
        "first_mismatch": int(np.argmin(good)) if mismatches else None,
        "max_abs": float(np.max(np.abs(x-y))) if np.isfinite(x).all() else None,
    }


def read_forecast(path: Path, expected_hash: str) -> dict:
    raw = path.read_bytes()
    if digest(raw) != expected_hash:
        raise ValueError("forecast digest mismatch")
    d = json.loads(raw)
    case = d["case"]
    if (d["schema"] != 1 or d["profile_hash"] != digest(PROFILE.read_bytes())
            or CASES[case] != d["args"] or d["seed"] != SEED or d["math"] != repr(workload(case))
            or d["context"] != COLD.to_dict()):
        raise ValueError("changed workload, environment or profile")
    rows = d["records"]
    if [r["role"] for r in rows] != ["pick", "control", "control"]:
        raise ValueError("pick and controls must be retained")
    for r in rows:
        p = r["evaluated"]["plan"]
        if digest(encode(p)) != r["plan_hash"] or encode(ProgramPlan.from_dict(p).to_dict()) != encode(p):
            raise ValueError("plan changed during serialization")
    return d


def _emit(plan, dims):
    if "rows" in dims:
        from .fold import emit_fold
        return emit_fold(plan, **dims)
    from .matrix import emit_matrix
    return emit_matrix(plan, **dims)


def _build(forecast, work: Path, size: int) -> list[dict]:
    from .backend import compile_kernel
    from .library import compile_library
    rows = []
    for i, r in enumerate(forecast["records"]):
        ev = r["evaluated"]
        plan = ProgramPlan.from_dict(ev["plan"])
        row = {
            "role": r["role"], "slot": str(i), "plan_hash": r["plan_hash"], "plan_id": plan.plan_id,
            "predicted_us": ev["composition"]["timing"]["T_stream_chained_us"],
            "estimated_vector_registers": r["estimated_vector_registers"],
            "estimated_shared_bytes": plan.kernels[0].live_values.total_shared_bytes,
            "strategy": r["strategy"]["region_0"], "status": "unsupported", "runs": [],
        }
        rows.append(row)
        try:
            source, info = _emit(plan, forecast["args"])
            row["emission"] = info
            grid = plan.kernels[0].grid
            row["status"] = "compile_failed"
            meta = compile_kernel(source, work / row["slot"], grid=grid.grid_shape,
                                  threads=grid.threads_per_cta, shared_bytes=info["shared_bytes"],
                                  output_bytes=size)
            row["binary"] = meta
            if meta["profile_sha256"] != forecast["profile_hash"]:
                raise ValueError("compiler profile differs from forecast")
            row["status"] = "compiled" if meta["runnable"] else "resource_rejected"
            row["shared_matches"] = (
                meta["static_shared_bytes"] == plan.kernels[0].live_values.shared_static_bytes
                and meta["dynamic_shared_bytes"] == plan.kernels[0].live_values.shared_dynamic_bytes)
            # On this D1 path every thread copies exactly one 16 B pack per
            # unrolled transfer. Reject a compiler substitution before launch.
            if info.get("staging_mode") == "async_global_to_shared":
                counts = meta.get("isa", {}).get("instruction_counts", {})
                if (counts.get("ldg_bsm", 0) * grid.threads_per_cta * 16 != info["shared_bytes"]
                        or counts.get("spill_ops") != 0 or not counts.get("mma")
                        or counts.get("barrier") != 2 or counts.get("sts") != 0):
                    row.update(status="isa_rejected", error="could not verify native one-sided copy")
        except Exception as exc:
            # Errors belong in the denominator. No fallback tile or replacement pick.
            row["error"] = f"{type(exc).__name__}: {exc}"
    if "nt" in forecast["args"]:
        row = {"role": "library", "slot": "lib", "runs": [], "status": "compile_failed"}
        rows.append(row)
        try:
            row["binary"] = compile_library(work / row["slot"], **forecast["args"])
            row["status"] = "compiled"
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
    return rows


def _round(rows, work, a, b, y, *, device, rings, repeats, expected_pci):
    from .backend import run_kernel
    from .library import run_library
    for r in rows:
        if r["status"] != "compiled":
            continue
        try:
            launch = run_library if r["role"] == "library" else run_kernel
            data, run = launch(work / r["slot"], a, b, device=device, rings=rings, repeats=repeats)
            check = check_output(data, y)
            r["runs"].append(dict(run, numeric=check))
            if run["host_sha256"] != r["binary"]["host_sha256"]:
                raise ValueError("executable identity changed")
            if expected_pci and run["pci_bus_id"].lower() != expected_pci.lower():
                raise ValueError("unexpected physical device")
            if r["role"] != "library" and (
                run["runtime_regs"] != r["binary"]["mt_regs"]
                or run["runtime_static_shared_bytes"] != r["binary"]["static_shared_bytes"]
                or run["device_sha256"] != r["binary"]["device_sha256"]
            ):
                raise ValueError("device image or runtime resource mismatch")
            if not check["passed"]:
                r["status"] = "numeric_failed"
        except Exception as exc:
            r.update(status="run_failed", error=f"{type(exc).__name__}: {exc}")


def score(rows: list[dict], rounds: int) -> dict:
    """Separate cross-implementation diagnostics from same-plan accuracy."""
    identities = {}
    for r in rows:
        if r["status"] != "compiled" or not r["runs"]:
            continue
        for scope in ("reuse", "rotate_all"):
            series = [x for x in r["runs"] if x["cache_protocol"] == scope]
            if len(series) != rounds or any(not x["numeric"]["passed"] or
                                            x["timing_scope"] != "stream_amortized" for x in series):
                raise ValueError("missing or invalid timing observation")
            times = [t for x in series for t in x["samples_us"]]
            medians = [median(x["samples_us"]) for x in series]
            r[scope] = {"median_us": median(times), "iqr_us": float(np.diff(np.percentile(times, [25,75]))[0]),
                        "round_medians_us": medians, "round_spread_pct": 100*(max(medians)/min(medians)-1)}
        r["status"] = "numeric_pass"
        if r["role"] == "library":
            continue
        meta = r["binary"]
        key = (meta["device_sha256"], tuple(meta["grid"]), meta["threads"], meta["dynamic_shared_bytes"])
        identities.setdefault(key, []).append(r)
        r["diagnostic_ape_pct"] = abs(r["predicted_us"] / r["rotate_all"]["median_us"] - 1) * 100
        r["scope"] = "known_difference" if r["emission"]["differences"] or not r["shared_matches"] else "unverified"
    for peers in identities.values():
        if len(peers) > 1:
            for r in peers:
                r["identical_launch_slots"] = [other["slot"] for other in peers if other is not r]
    valid = [r for r in rows if r["role"] != "library" and r["status"] == "numeric_pass"]
    pick, = (r for r in rows if r["role"] == "pick")
    # No claim of full schedule equivalence based only on a compile, separate
    # assembly file and resource counts. Include every attempted candidate.
    summary = {"attempts": sum(r["role"] != "library" for r in rows),
               "numeric_pass": len(valid), "pick_status": pick["status"],
               "known_differences": sum(r["scope"] == "known_difference" for r in valid),
               "unverified": sum(r["scope"] == "unverified" for r in valid),
               "same_plan_ape_pct": None, "same_plan_regret_pct": None,
               "exclusion": "The emitted code or compiled instruction schedule lacks a full identity proof.",
               "diagnostic_regret_pct": None}
    if pick["status"] == "numeric_pass" and len(valid) >= 2:
        fastest = min(valid, key=lambda r: r["rotate_all"]["median_us"])
        summary["fastest_observed_slot"] = fastest["slot"]
        summary["diagnostic_regret_pct"] = (
            pick["rotate_all"]["median_us"] / fastest["rotate_all"]["median_us"] - 1
        ) * 100
    return summary


def run_case(path: Path, expected_hash: str, work: Path, device: int | None = None,
             *, expected_pci: str | None = None, rounds: int = 2, repeats: int = 5) -> dict:
    forecast = read_forecast(path, expected_hash)
    if not (1 <= rounds <= 5 and 1 <= repeats <= 31):
        raise ValueError("invalid measurement budget")
    work.mkdir(parents=True, exist_ok=False)
    case = forecast["case"]
    a, b, y = inputs(case)
    rows = _build(forecast, work, y.nbytes)
    if device is not None:
        measure(rows, work, a, b, y, device, rounds, repeats, expected_pci)
    result = {"case": case, "forecast_sha256": expected_hash, "reference_sha256": digest(y.tobytes()),
              "seed": SEED, "device": device, "rounds": rounds, "repeats": repeats,
              "summary": score(rows, rounds), "rows": rows}
    write_new(work / "report.json", encode(result))
    return result


def measure(rows, work: Path, a: bytes, b: bytes, y: np.ndarray, device: int, rounds: int,
            repeats: int, expected_pci: str | None):
    rings = max(2, math.ceil((32 * 1024**2) / (len(a) + len(b))))
    if rings > 32 or rings * (len(a) + len(b) + y.nbytes) > 512 * 1024**2:
        raise ValueError("input ring exceeds measurement budget")
    # Discard pilot times before the timing loop. Validate every participant
    # against the independent reference, keeping failures in the report.
    _round(rows, work, a, b, y, device=device, rings=1, repeats=1, expected_pci=expected_pci)
    for row in rows:
        if row["runs"]:
            row["preflight"] = row["runs"].pop()
    for j in range(rounds):
        for count in ((1, rings) if j % 2 == 0 else (rings, 1)):
            _round(rows if j % 2 == 0 else rows[::-1], work, a, b, y,
                   device=device, rings=count, repeats=repeats, expected_pci=expected_pci)
