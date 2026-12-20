"""CPU-only matched controls for retaining a row versus loading it again.

Run with python -m gpu_perf_sim.validation.plan_check.retention_forecast OUTPUT.
This experiment compares three declared schedules. It never ranks the rest of
the search space, emits device code or consumes observed times.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.predict import evaluate_program_plan
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.spec import (
    Axis, DType, Domain, LetBinding, Load, NumericalContract, Reduce, StoreOutput,
    TensorView, Unary, Var, WorkloadSpec, ax,
)
from gpu_perf_sim.strategy import lower_workload_to_plans
from .freeze import COLD, PROFILE, digest, encode, write_new

ROWS, WIDTH, THREADS = 1024, 4096, 256
MODES = ("retained_register", "two_pass_recompute", "retained_shared")


def build_spec(rows: int = ROWS, width: int = WIDTH) -> WorkloadSpec:
    i, j = ax("i"), ax("j")
    denominator = Reduce("j", "sum", Unary("abs", Load("X", (i, j))))
    value = Load("X", (i, j)) / Var("D", (i,))
    return WorkloadSpec(
        name="normalization", axes=(Axis("i", rows), Axis("j", width)),
        tensors=(TensorView("X", (rows, width), DType.FP32, "input"),
                 TensorView("Y", (rows, width), DType.FP32, "output")),
        body=(LetBinding("D", Domain(("i",)), denominator),
              StoreOutput("Y", (i, j), value, Domain(("i", "j")))),
        numerics=NumericalContract.standard(DType.FP32, DType.FP32, allow_split_reduction=False),
    )


def _accesses(plan: ProgramPlan, mode: str) -> dict:
    """Check the lowered memory operations independently of the strategy label."""
    if plan.num_kernels != 1 or plan.temporary_allocations:
        raise ValueError("expected one fused kernel without workspace")
    k = plan.kernels[0]
    steps = WIDTH // THREADS
    if (k.grid.grid_shape != (ROWS, 1, 1) or k.grid.threads_per_cta != THREADS
            or k.grid.productive_ctas != ROWS or k.grid.task_mapping.tile_extents != (1,)
            or tuple(p.iterations for p in k.all_phases) != (steps, 1, steps)):
        raise ValueError("expected one CTA per row and two scalar sweeps")
    expected = [[("read", "X")], [], [("write", "Y")]]
    if mode == "two_pass_recompute":
        expected[2].insert(0, ("read", "X"))
    elif mode == "retained_shared":
        expected[0].append(("shared_write", "smem_retained_tile"))
        expected[2].insert(0, ("shared_read", "smem_retained_tile"))
    actual = [[(a.direction, a.allocation_id) for a in p.memory_accesses] for p in k.all_phases]
    if actual != expected:
        raise ValueError("phase access sequence does not realize the declared control")
    live = k.live_values
    if (live.shared_dynamic_bytes != (4 * WIDTH if mode == "retained_shared" else 0)
            or (mode == "retained_register" and live.fragment_words < steps)):
        raise ValueError("insufficient declared retention storage")
    reads = []
    for p in k.all_phases:
        for a in p.memory_accesses:
            if a.direction not in ("read", "write"):
                continue
            if (a.vector_bytes_per_lane != 4 or a.issued_bytes_per_cta != THREADS * 4
                    or a.issued_byte_scope != "per_cta_per_iteration"):
                raise ValueError("global access is not one FP32 value per thread and iteration")
            if a.direction == "read":
                reads.append({
                    "phase": p.phase_id, "cache_policy": a.cache_policy,
                    "index_site_count": len(a.access_relation.index_sites),
                    "issued_bytes": a.issued_bytes_per_cta * p.iterations * k.grid.productive_ctas,
                })
    return {"global_reads": reads, "issued_read_bytes": sum(r["issued_bytes"] for r in reads),
            "fragment_words": live.fragment_words, "prefetch_words": live.prefetch_words,
            "static_shared_bytes": live.shared_static_bytes, "dynamic_shared_bytes": live.shared_dynamic_bytes}


def forecast() -> dict:
    raw = PROFILE.read_bytes()
    hw = compile_profile(HardwareProfile.from_json(raw.decode()))
    spec = build_spec()
    lower = lower_workload_to_plans(analyze_workload(spec), hw.hw, COLD)
    matches = {}
    for c in lower.candidates:
        params = c.strategy_params["region_0"]
        mode = params.get("post_reduction_mode")
        if (mode in MODES and params["threads"] == THREADS and params["rows_per_cta"] == 1
                and params["vec_bytes"] == 4 and params["split_factor"] == 1):
            if mode in matches or not c.legality.is_legal:
                raise ValueError(f"ambiguous or illegal schedule for {mode}")
            matches[mode] = c
    if set(matches) != set(MODES):
        raise ValueError(f"missing controls: {sorted(set(MODES) - set(matches))}")
    records = []
    for mode in MODES:
        c = matches[mode]
        access = _accesses(c.plan, mode)
        ev = evaluate_program_plan(c.plan, lower.operator_spec, hw, COLD).to_dict()
        records.append({
            "mode": mode, "plan_hash": digest(encode(c.plan.to_dict())),
            "legality_certificate": c.legality.certificate_digest,
            "strategy": dict(c.strategy_params), "access": access,
            "estimated_hbm_read_bytes": sum(p["hbm_read_bytes"] for p in ev["composition"]["phases"]),
            "timing": ev["composition"]["timing"], "evaluated": ev,
        })
    return {
        "schema": 1, "scope": "matched_controls_only", "global_optimality_proven": False,
        "math": repr(spec), "formula": "D[i] = sum_j abs(X[i,j]), Y[i,j] = X[i,j] / D[i]",
        "args": {"rows": ROWS, "width": WIDTH}, "context": COLD.to_dict(),
        "profile_hash": digest(raw), "profile_id": hw.hw.profile_id,
        "legal_candidates_returned": len(lower.candidates), "evaluated_count": len(records),
        "limitations": [
            "Global read instructions and HBM fills are different quantities.",
            "Each physical read is scoped to its own traversal. A second traversal may reuse a cached sector.",
            "Retention is inferred from declared live storage and accesses. No physical register "
            "allocation, cache hit, prefetch instruction or executable identity is proven.",
        ],
        "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    payload = encode(forecast())
    write_new(path, payload)
    print(digest(payload), path)
