"""CPU-only experiment design. No code generation, compilation or access to labels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.predict import evaluate_program_plan
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.op_sim.residency import estimate_live_register_realization
from gpu_perf_sim.op_sim.specs import ExecutionContext
from gpu_perf_sim.search import SearchResult, simulate_workload
from gpu_perf_sim.spec import (
    Axis, DType, Domain, Load, NumericalContract, Reduce, StoreOutput, TensorView,
    Unary, WorkloadSpec, ax,
)

# This is a validation corpus, not a dispatch table in the predictor. Same A and
# mathematical B in each pair. Their storage layouts differ. The odd sizes
# exercise residues in output space, contraction space and vector loads.
CASES = {
    "square_nt": dict(m=4096, n=4096, k=4096, nt=True),
    "square_nn": dict(m=4096, n=4096, k=4096, nt=False),
    "tail_nt": dict(m=1009, n=1031, k=1021, nt=True),
    "tail_nn": dict(m=1009, n=1031, k=1021, nt=False),
    "reduce": dict(rows=1024, width=4096),
    "reduce_tail": dict(rows=997, width=4093),
}
PROFILE = Path(__file__).resolve().parents[4] / "profiles/metax/c550_hw_profile_v1_3.json"
COLD = ExecutionContext("cold", timing_mode="stream_amortized", cache_protocol="rotate_all")
SEED = 1729


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(record: Any) -> bytes:
    return (json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def write_new(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)


def matrix_spec(m: int, n: int, k: int, nt: bool) -> WorkloadSpec:
    coords = (ax("n"), ax("k")) if nt else (ax("k"), ax("n"))
    lhs = Unary("cast", Load("A", (ax("m"), ax("k"))), DType.FP32)
    rhs = Unary("cast", Load("B", coords), DType.FP32)
    expr = Unary("cast", Reduce("k", "sum", lhs * rhs), DType.BF16)
    return WorkloadSpec(
        name="contraction",
        axes=(Axis("m", m), Axis("n", n), Axis("k", k)),
        tensors=(
            TensorView("A", (m, k), DType.BF16, "input"),
            TensorView("B", (n, k) if nt else (k, n), DType.BF16, "input"),
            TensorView("Y", (m, n), DType.BF16, "output"),
        ),
        body=(StoreOutput("Y", (ax("m"), ax("n")), expr, Domain(("m", "n"))),),
        numerics=NumericalContract.standard(DType.BF16, DType.FP32, allow_split_reduction=False),
    )


def workload(case: str) -> WorkloadSpec:
    args = CASES[case]
    if "rows" in args:
        from .fold import build_fold
        return build_fold(**args)
    return matrix_spec(**args)


def matrix_controls(result: SearchResult) -> list[ProgramPlan]:
    """Predeclare a pair differing only in staging. Never substitute for the winner."""
    assert result.lowering_result is not None
    choices = {}
    for c in result.lowering_result.candidates:
        p = c.strategy_params["region_0"]
        if p["residency_limit"] is not None or p["split_k"] != 1:
            continue
        if not any(g.unit_kind == "matrix_math_op" for g in c.plan.kernels[0].loop_phases[0].instructions):
            continue
        if p["staging_mode"] is None:
            route = "direct"
        elif (p["staging_mode"] == "sync_global_to_shared" and
              p["staging_depth"] == 1 and p["staging_scope"] == "stage_both"):
            route = "shared"
        else:
            continue
        key = tuple(p[k] for k in ("tile_m", "tile_n", "tile_k", "threads",
                                    "swizzle_group", "swizzle_order"))
        choices.setdefault(key, {})[route] = c.plan
    first = result.operator_result.selected_plan
    pairs = [key for key, routes in choices.items() if len(routes) == 2 and
             all(p.plan_id != first.plan_id for p in routes.values())]
    if not pairs:
        raise ValueError("no paired direct/synchronous control in the declared space")
    # Fixed low-pressure comparison point, unrelated to either score or timing.
    key = min(pairs, key=lambda k: (sum(abs(x-y) for x, y in zip(k, (128,128,64,256,4))), k))
    return [choices[key]["direct"], choices[key]["shared"]]


def freeze_case(case: str, profile: Path = PROFILE, budget: int = 512) -> dict:
    raw = profile.read_bytes()
    hw = compile_profile(HardwareProfile.from_json(raw.decode()))
    spec = workload(case)
    result = simulate_workload(spec, hw, COLD, search_mode="auto", evaluation_budget=budget)
    first = result.operator_result.selected_plan
    lower = result.lowering_result
    if first is None or lower is None:
        raise ValueError(f"no supported search pick for {case}")
    if "rows" in CASES[case]:
        from .fold import fold_controls
        controls = fold_controls(result)
    else:
        controls = matrix_controls(result)
    candidates = {c.plan.plan_id: c for c in lower.candidates}
    selected = [first, *controls]
    if len(selected) != 3 or len({p.plan_id for p in selected}) != 3:
        raise ValueError("the pick and two controls must be distinct")
    records = []
    for plan in selected:
        cand = candidates[plan.plan_id]
        if cand.plan != plan or not cand.legality.is_legal:
            raise ValueError("selected control is not in the approved search space")
        ev = evaluate_program_plan(plan, lower.operator_spec, hw, COLD)
        if not records and ev.composition.timing.T_stream_chained_us != result.selected_objective_us:
            raise ValueError("pick does not reproduce frozen search objective")
        estimate = estimate_live_register_realization(plan.kernels[0].live_values, hw.hw)
        records.append({
            "role": "control" if records else "pick",
            "strategy": dict(cand.strategy_params),
            "plan_hash": digest(encode(plan.to_dict())),
            "legality_certificate": cand.legality.certificate_digest,
            "estimated_vector_registers": estimate[0], "estimated_register_range": estimate[2],
            "evaluated": ev.to_dict(),
        })
    coverage = result.search_coverage.to_dict()
    # Exclude host timings so identical forecasts have stable hashes.
    coverage = {k:v for k,v in coverage.items() if "_ms" not in k}
    return {
        "schema": 1, "case": case, "args": CASES[case], "seed": SEED,
        "math": repr(spec), "profile_hash": digest(raw), "profile_id": hw.hw.profile_id,
        "context": COLD.to_dict(), "search_budget": budget, "coverage": coverage,
        "records": records,
    }


def save_forecast(case: str, directory: Path, profile: Path = PROFILE, budget: int = 512) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    payload = encode(freeze_case(case, profile, budget))
    write_new(directory / (case + ".json"), payload)
    return digest(payload)
