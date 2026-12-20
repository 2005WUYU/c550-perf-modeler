"""Lossless numerical replay of trusted measurements, with no tolerance changes."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

from .experiment import check_output, inputs, read_forecast
from .freeze import digest, encode, write_new


def _bits(ref: np.ndarray) -> np.ndarray:
    if ref.dtype not in (np.uint16, np.float32):
        raise ValueError("unexpected reference format")
    return ref.view(np.uint16 if ref.itemsize == 2 else np.uint32).reshape(-1)


def pack_output(ref: np.ndarray, output: bytes) -> bytes:
    """Keep bit differences, including signed zero. Empty patches are valid."""
    base = _bits(ref)
    if len(output) != ref.nbytes or base.size >= 2**32:
        raise ValueError("unexpected output extent")
    actual = np.frombuffer(output, dtype=base.dtype)
    ix = np.flatnonzero(base != actual).astype(np.uint32)
    buf = io.BytesIO()
    np.savez_compressed(buf, index=ix, value=actual[ix])
    return buf.getvalue()


def restore_output(ref: np.ndarray, patch: bytes) -> bytes:
    base = _bits(ref).copy()
    with np.load(io.BytesIO(patch), allow_pickle=False) as z:
        ix, val = z["index"], z["value"]
        if (ix.dtype != np.uint32 or val.dtype != base.dtype or ix.ndim != 1 or ix.shape != val.shape
                or ix.size > base.size or (ix.size and ix[-1] >= base.size) or np.any(ix[1:] <= ix[:-1])):
            raise ValueError("invalid output patch")
        base[ix] = val
    return base.tobytes()


def replay(path: Path, sha: str, work: Path, *, device: int | None = None, pci: str | None = None) -> list:
    """With device: recapture original preflights, no scores. Otherwise: reconstruct offline."""
    case = read_forecast(path, sha)["case"]
    target = work / "outputs"
    if device is not None:
        from .backend import run_kernel
        from .library import run_library
        target.mkdir(exist_ok=False)
    records = []
    for tag in ("report", "absolute"):
        file = work / (tag + ".json")
        if tag == "absolute" and not file.exists():
            continue
        report = json.loads(file.read_bytes())
        if report["case"] != case or report["forecast_sha256"] != sha:
            raise ValueError("forecast mismatch")
        a, b, ref = inputs(case, absolute=tag == "absolute")
        if digest(ref.tobytes()) != report["reference_sha256"]:
            raise ValueError("reference changed")
        saved = set()
        for i, row in enumerate(report["rows"]):
            if "preflight" not in row:
                continue
            slot = row["slot"]
            if slot != ("lib" if row["role"] == "library" else str(i)):
                raise ValueError("changed slot")
            orig = row["preflight"]
            expected = orig["output_sha256"]
            if len(expected) != 64 or any(x not in "0123456789abcdef" for x in expected):
                raise ValueError("invalid output hash")
            dest = target / (tag + "-" + expected + ".npz")
            if device is not None:
                folder = work / slot
                launch = run_library if row["role"] == "library" else run_kernel
                if json.loads((folder / "compile.json").read_bytes()) != row["binary"]:
                    raise ValueError("compile metadata changed")
                out, sample = launch(folder, a, b, device=device, rings=1, repeats=1)
                if (any(sample[k] != orig[k] for k in ("pci_bus_id", "host_sha256", "device_sha256",
                                                       "a_sha256", "b_sha256", "output_sha256"))
                        or (pci and sample["pci_bus_id"].lower() != pci.lower())):
                    raise ValueError(f"{case} {tag} slot {slot} did not reproduce preflight")
                if expected not in saved:
                    write_new(dest, pack_output(ref, out))
                    saved.add(expected)
            patch = dest.read_bytes()
            out = restore_output(ref, patch)
            check = check_output(out, ref)
            if digest(out) != expected or check != orig["numeric"]:
                raise ValueError("reconstructed output mismatch")
            actual = np.frombuffer(out, dtype=_bits(ref).dtype)
            bit_count = int(np.count_nonzero(actual != _bits(ref)))
            records.append(dict(report=tag, slot=slot, output_sha256=expected, patch_sha256=digest(patch),
                                mismatches=check["mismatches"], bit_mismatches=bit_count))
    payload = encode(dict(case=case, forecast_sha256=sha, records=records))
    if device is not None:
        write_new(target / "index.json", payload)
    elif (target / "index.json").read_bytes() != payload:
        raise ValueError("output index changed")
    return records
