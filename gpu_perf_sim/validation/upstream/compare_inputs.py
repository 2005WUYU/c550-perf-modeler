"""Compare three spellings of a row normalization. Run from gpu_perf_sim with PYTHONPATH=src."""
import argparse
import json
from pathlib import Path
import numpy as np

from gpu_perf_sim.analysis.affine_folds import normalize_affine_folds
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.specs import ExecutionContext
from gpu_perf_sim.search import simulate_workload
from gpu_perf_sim.spec import (
    Axis, DType, Domain, LetBinding, Load, NumericalContract, Reduce, StoreOutput,
    TensorView, Unary, Var, WorkloadSpec, ax, evaluate_workload,
)


FORMS = ("inline", "named_distinct_axis", "named_shared_axis")


def definition(rows, width, form):
    i, j, k = ax("i"), ax("j"), ax("k")
    x = Load("X", (i, j))
    # The bound reduction index can use the same axis as the later
    # output column, or a distinct index over exactly the same range.
    axis, column = ("j", j) if form == "named_shared_axis" else ("k", k)
    denominator = Reduce(axis, "sum", Unary("abs", Load("X", (i, column))))
    body = ()
    if form != "inline":
        body = (LetBinding("D", Domain(("i",)), denominator),)
        denominator = Var("D", (i,))
    return WorkloadSpec(
        name="compare_inputs",
        axes=(Axis("i", rows), Axis("j", width), Axis("k", width)),
        tensors=(TensorView("X", (rows, width), DType.FP32, "input"),
                 TensorView("Y", (rows, width), DType.FP32, "output")),
        body=body + (StoreOutput("Y", (i, j), x / denominator, Domain(("i", "j"))),),
        numerics=NumericalContract.standard(DType.FP32, DType.FP32, allow_split_reduction=False),
    )


def check_math():
    count = 0
    rng = np.random.default_rng(16)
    for m, n in [(1, 3), (3, 5), (4, 8), (5, 13)]:
        for _ in range(4):
            x = rng.integers(-8, 9, (m, n)).astype("float32")
            x[:, 0] = 1
            reference = x / np.abs(x).sum(axis=1, keepdims=True)
            for form in FORMS:
                original = definition(m, n, form)
                for spec in (original, normalize_affine_folds(original)):
                    actual = evaluate_workload(spec, {"X": x})["Y"]
                    np.testing.assert_array_equal(reference, actual)
            count += 1
    return count


def predict(spec, hw, ctx, budget):
    result = simulate_workload(spec, hw, ctx, evaluation_budget=budget)
    cov, out = result.search_coverage, result.operator_result
    chosen = result.selected_evaluated_plan
    if not chosen or cov.unresolved_count or not cov.declared_space_optimum_proven:
        raise ValueError("No complete search. Increase the budget or check support.")
    return dict(signatures=cov.enumeration_certificate.canonical_equivalence_digest,
                logical_ops=result.analyzed_workload.total_logical_op_counts,
                evaluated=cov.evaluated_unique_count, legal=cov.legal_unique_count,
                completeness=cov.search_completeness, unresolved=cov.unresolved_count,
                pure_kernel_us=chosen.composition.timing.T_kernel_pure_us if chosen else None,
                scope=out.witness_status, supported=out.support_status,
                interval=out.prediction_interval_us, selected_objective_us=result.selected_objective_us,
                modes=sorted({str(v.get("post_reduction_mode")) for c in result.lowering_result.candidates
                              for v in c.strategy_params.values() if hasattr(v, "get") and v.get("post_reduction_mode")}),
                kernels=len(chosen.plan.kernels) if chosen else None,
                chosen_grid=[k.grid.grid_shape for k in chosen.plan.kernels] if chosen else None,
                limitations=out.limitations)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", type=Path, default=Path("profiles/metax/c550_hw_profile_v1_3.json"))
    p.add_argument("--rows", type=int, default=16)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--budget", type=int, default=2048)
    a = p.parse_args()
    hw = HardwareProfile.from_json(a.profile.read_text())
    ctx = ExecutionContext("cold", timing_mode="stream_amortized", cache_protocol="rotate_all")
    report = dict(shape=(a.rows, a.width), budget=a.budget, profile=hw.profile_id,
                  context=ctx.to_dict(), cpu_inputs_checked=check_math())
    for form in FORMS:
        spec = definition(a.rows, a.width, form)
        normalized = normalize_affine_folds(spec)
        baseline = predict(spec, hw, ctx, a.budget)
        report[form] = dict(original=baseline, normalized=(
            baseline if spec == normalized else predict(normalized, hw, ctx, a.budget)
        ))
    if any(report[f]["normalized"] != report[FORMS[0]]["normalized"] for f in FORMS):
        raise AssertionError("Normalized inputs produced different search results")
    print(json.dumps(report, indent=2, allow_nan=False))
