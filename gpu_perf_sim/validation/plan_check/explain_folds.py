"""Recompute model service demands for frozen picks and controls, with no GPU."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import sys

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.memory import prepare_phase_memory_service
from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.op_sim.residency import evaluate_residency
from gpu_perf_sim.strategy import verify_plan_legality
from gpu_perf_sim.validation.plan_check.fold import build_fold
from gpu_perf_sim.validation.plan_check.freeze import COLD, PROFILE, digest, encode

DATA = Path(__file__).resolve().parent / "r3/folds"


def breakdown():
    hw = compile_profile(HardwareProfile.from_json(PROFILE.read_text()))
    for case, summary in json.loads((DATA / "results.json").read_bytes()).items():
        raw = gzip.decompress((DATA / (case + ".json.gz")).read_bytes())
        if digest(raw) != summary["forecast_sha256"]:
            raise ValueError("forecast hash mismatch")
        forecast = json.loads(raw)
        spec = build_fold(**summary["shape"])
        if (repr(spec) != forecast["math"] or forecast["profile_hash"] != digest(PROFILE.read_bytes())
                or forecast["context"] != COLD.to_dict()):
            raise ValueError("changed input or profile")
        aw = analyze_workload(spec)
        for r, observed in zip(forecast["records"], summary["records"], strict=True):
            plan = ProgramPlan.from_dict(r["evaluated"]["plan"])
            if digest(encode(plan.to_dict())) != observed["plan_hash"]:
                raise ValueError("plan mismatch")
            cert = verify_plan_legality(aw, plan, hw.hw, COLD)
            if not cert.is_legal or cert.certificate_digest != r["legality_certificate"]:
                raise ValueError((case, cert.violations, "changed certificate"))
            kernel, = plan.kernels
            phase, = kernel.loop_phases
            read, = phase.memory_accesses
            res = evaluate_residency(kernel.grid, kernel.live_values, hw.hw)
            est, _, _ = prepare_phase_memory_service(
                phase.memory_accesses, kernel.grid, res, hw, COLD, iterations=phase.iterations,
            )
            d = est.resource_demands
            paths = [k for k, label in (("p33", "a"), ("p30_p31", "b"), ("sector", "c"))
                     if d["path_" + label + "_count"] > 0]
            yield dict(case=case, slot=observed["slot"], prospective=summary["prospective"],
                       threads=kernel.grid.threads_per_cta, rows_per_cta=kernel.grid.task_mapping.tile_extents[0],
                       cta_span_bytes=read.cta_contiguous_span_bytes,
                       p33_span_limit_bytes=int(hw.p33.cta_span_range[1]),
                       iterations=phase.iterations, vector_bytes=read.vector_bytes_per_lane,
                       loads_before_wait=observed["first_loads_before_wait"], memory_path="+".join(paths),
                       read_requests_B=round(d["b_request_bytes"]), modeled_fills_B=round(d["b_fill_bytes"]),
                       modeled_hbm_us=round(d["hbm_service_ns"]/1000, 6),
                       predicted_chained_us=round(observed["predicted_us"], 6),
                       measured_chained_us=round(observed["rotate_all_us"], 6),
                       diagnostic_ape_pct=round(observed["diagnostic_ape_pct"], 4))


if __name__ == "__main__":
    rows = list(breakdown())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
