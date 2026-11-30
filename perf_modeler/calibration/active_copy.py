"""Calibrate the queued SDMA descriptor startup from a standalone byte-copy microprobe."""
from pathlib import Path
from statistics import median
import hashlib

from ..schemas.profile_schema import FittedParameterRecord


def apply_active_copy_probe(profile, probe, source_path):
    row = min(probe["samples"], key=lambda sample: sample["bytes"])
    durations = [e["dur"] for e in row["activities"] if e.get("cat") == "gpu_memcpy"]
    startup_us = median(durations)
    profile.movement.d2d_active_startup_us = startup_us
    profile.fitted_records = [r for r in profile.fitted_records
                              if r.param_name != "movement.d2d_active_startup_us"]
    path = Path(source_path)
    profile.fitted_records.append(FittedParameterRecord(
        param_name="movement.d2d_active_startup_us", value=startup_us, unit="us", tier="S1",
        formula_desc=f"Smallest contiguous mcMemcpyAsync D2D payload ({row['bytes']} B), median of {len(durations)} Kineto device activities, host {probe['host']}, sha256={hashlib.sha256(path.read_bytes()).hexdigest()}",
        source_probes=[path.name],
    ))
