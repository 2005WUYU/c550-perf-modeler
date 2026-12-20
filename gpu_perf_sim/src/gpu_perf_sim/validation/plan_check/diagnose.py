"""Supplemental sign and rounding experiments. Preserve every primary rejection."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .backend import compile_kernel, run_kernel
from .experiment import bf16_bits, inputs, measure, read_forecast, score
from .freeze import digest, encode, write_new


def unpack(x: bytes) -> np.ndarray:
    return (np.frombuffer(x, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def positive_control(path: Path, expected_hash: str, work: Path, device: int, pci: str | None):
    """Use |A| and |B| on the original executable. Never change the signed result."""
    forecast = read_forecast(path, expected_hash)
    original = (work / "report.json").read_bytes()
    report = json.loads(original)
    case = forecast["case"]
    if (report["case"] != case or report["forecast_sha256"] != expected_hash
            or "nt" not in forecast["args"] or report["device"] != device):
        raise ValueError("diagnostic requires the original on-device contraction test")
    if (work / "absolute.json").exists():
        raise FileExistsError("diagnostic already recorded")
    a, b, reference = inputs(case, absolute=True)
    rows = report["rows"]
    for r in rows:
        if r["status"] in {"numeric_failed", "numeric_pass"}:
            r["signed_status"] = r["status"]
            r["status"] = "compiled"
            for key in ("preflight", "diagnostic_ape_pct", "rotate_all", "reuse", "scope"):
                r.pop(key, None)
            r["runs"] = []
            if json.loads((work / r["slot"] / "compile.json").read_bytes()) != r["binary"]:
                raise ValueError("binary identity changed")
    measure(rows, work, a, b, reference, device, report["rounds"], report["repeats"], pci)
    report.update(reference_sha256=digest(reference.tobytes()), input_transform="abs_both",
                  scope="post_hoc_diagnostic_only", signed_report_sha256=digest(original),
                  summary=score(rows, report["rounds"]))
    write_new(work / "absolute.json", encode(report))
    return report["summary"]


def trace_accumulation(path: Path, expected_hash: str, work: Path, device: int, pci: str | None):
    """Instrument the selected source with a different output ABI. Never use its time."""
    spec = read_forecast(path, expected_hash)
    report = json.loads((work / "report.json").read_bytes())
    if report["forecast_sha256"] != expected_hash or report["device"] != device:
        raise ValueError("forecast or device mismatch")
    chosen = report["rows"][0]
    if chosen["role"] != "pick" or chosen["status"] not in ("numeric_failed", "numeric_pass"):
        raise ValueError("only a measured pick can be instrumented")
    original = work / chosen["slot"]
    meta = chosen["binary"]
    src = (original / "kernel.cuh").read_text()
    if digest(src.encode()) != meta["source_sha256"]:
        raise ValueError("source changed")
    marker = "                HalfPack result;"
    if src.count(marker) != 1:
        raise ValueError("the expected matrix output conversion was not found")
    trace = src.split(marker)[0] + """                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    if (x + r < N) static_cast<float*>(Out)[uint64_t(y)*N+x+r] = acc[i][j][r];
            }
        }
    }
}
"""
    target = work / "capture"
    alt = compile_kernel(trace, target, grid=tuple(meta["grid"]), threads=meta["threads"],
                         shared_bytes=meta["dynamic_shared_bytes"], output_bytes=meta["output_bytes"]*2)
    args = spec["args"]
    m, n, k = args["m"], args["n"], args["k"]
    observations = {}
    for absolute in (False, True):
        a, b, rounded = inputs(spec["case"], absolute=absolute)
        mat = unpack(b).reshape(n, k).T if args["nt"] else unpack(b).reshape(k, n)
        exact = unpack(a).reshape(m, k) @ mat
        raw, sample = run_kernel(target, a, b, device=device, rings=1, repeats=1)
        out, actual = run_kernel(original, a, b, device=device, rings=1, repeats=1)
        if pci and any(r["pci_bus_id"].lower() != pci.lower() for r in (sample, actual)):
            raise ValueError("unexpected physical device")
        if not absolute and digest(out) != chosen["preflight"]["output_sha256"]:
            raise ValueError("primary output changed on repeat")
        fp = np.frombuffer(raw, dtype=np.float32).reshape(m, n)
        y = np.frombuffer(out, dtype=np.uint16).reshape(m, n)
        errors = y != rounded
        tie = (exact.view(np.uint32) & 65535) == 32768
        observations["absolute" if absolute else "signed"] = {
            "elements": m*n, "fp32_mismatches": int((fp != exact).sum()),
            "max_abs_fp32": float(np.abs(fp - exact).max()),
            "bf16_mismatches": int(errors.sum()),
            "bf16_mismatches_at_midpoint": int((errors & tie).sum()),
            "different_after_rounding_capture": int((bf16_bits(fp) != y).sum()),
            "output_sha256": digest(out), "captured_sha256": digest(raw),
            "examples": [[int(i), float(exact.flat[i]), float(fp.flat[i]), int(y.flat[i])]
                         for i in np.flatnonzero(errors)[:5]],
        }
    out = dict(scope="diagnostic_recompile_no_timing", forecast_sha256=expected_hash,
               original_device_sha256=meta["device_sha256"], trace_device_sha256=alt["device_sha256"],
               observed=observations)
    write_new(work / "capture.json", encode(out))
    return observations
