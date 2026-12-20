"""A reduction with no combine semantics must never acquire a timing estimate."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.op_sim.specs import ExecutionContext
from gpu_perf_sim.search import simulate_workload
from gpu_perf_sim.spec import (
    Axis, ConstVal, DType, Domain, LetBinding, Load, NumericalContract, Reduce,
    StoreOutput, TensorView, Unary, Update, WorkloadSpec, ax,
    evaluate_multi_rank_workload, evaluate_workload,
)


@pytest.fixture(scope="module")
def hw():
    path = Path(__file__).resolve().parents[1] / "profiles/metax/c550_hw_profile_v1_3.json"
    return compile_profile(HardwareProfile.from_json(path.read_text()))


def _rows(combine, dtype, init=None):
    i, j = ax("i"), ax("j")
    value = Reduce("j", combine, Unary("abs", Load("X", (i, j))), init=init)
    return WorkloadSpec(
        "rows", (Axis("i", 2), Axis("j", 8)),
        (TensorView("X", (2, 8), dtype, "input"), TensorView("Y", (2,), dtype, "output")),
        (StoreOutput("Y", (i,), value, Domain(("i",))),),
        NumericalContract(accum_dtype=dtype, allow_split_reduction=False),
    )


@pytest.mark.parametrize("dtype", [DType.FP32, DType.INT32])
@pytest.mark.parametrize("initialized", [False, True])
def test_custom_reduction_rejected_at_all_workload_boundaries(hw, dtype, initialized):
    spec = _rows("custom", dtype, ConstVal(0, dtype) if initialized else None)
    inputs = {"X": np.ones((2, 8), dtype=np.float32 if dtype.is_floating else np.int32)}
    for run in (
        spec.validate,
        lambda: evaluate_workload(spec, inputs),
        lambda: evaluate_multi_rank_workload(spec, [inputs]),
        lambda: analyze_workload(spec),
        lambda: simulate_workload(spec, hw, ExecutionContext("test")),
    ):
        with pytest.raises(ValueError, match=r"Unsupported Fold\.combine 'custom'"):
            run()


def test_reject_custom_fold_in_prefix_or_nested_update():
    spec = _rows("custom", DType.FP32)
    store, = spec.body
    prefix = LetBinding("prefix", store.domain, replace(store.expr, emit="prefix"))
    update = Update("Y", store.indices, Unary("abs", store.expr), "sum", store.domain)
    for statement in (prefix, update):
        with pytest.raises(ValueError, match=r"Unsupported Fold\.combine 'custom'"):
            analyze_workload(replace(spec, body=(statement,)))
    with pytest.raises(ValueError, match=r"Unsupported Update\.combine 'custom'"):
        replace(update, combine="custom")
    # A restored object can bypass the dataclass constructor.
    restored = replace(update, expr=ConstVal(1, DType.FP32))
    object.__setattr__(restored, "combine", "custom")
    with pytest.raises(ValueError, match=r"Unsupported Update\.combine 'custom'"):
        analyze_workload(replace(spec, body=(restored,)))


@pytest.mark.parametrize("dtype", [DType.FP32, DType.INT32])
@pytest.mark.parametrize("combine,fp_key,int_key", [
    ("sum", "add", "int_alu"), ("prod", "mul", "int_mul"),
    ("min", "max_min", "int_alu"), ("max", "max_min", "int_alu"),
])
def test_defined_reductions_keep_their_counts_and_results(dtype, combine, fp_key, int_key):
    spec = _rows(combine, dtype)
    x = np.arange(-8, 8, dtype=np.float32 if dtype.is_floating else np.int32).reshape(2, 8)
    expected = getattr(np, combine)(np.abs(x), axis=1)
    np.testing.assert_array_equal(evaluate_workload(spec, {"X": x})["Y"], expected)
    counts = analyze_workload(spec).total_logical_op_counts
    # Each input contributes an absolute value and a combine. Both can use the integer ALU.
    expected_counts = {"neg_abs" if dtype.is_floating else "int_alu": 16}
    kind = fp_key if dtype.is_floating else int_key
    expected_counts[kind] = expected_counts.get(kind, 0) + 16
    assert counts == expected_counts


@pytest.mark.parametrize("combine,expected", [
    ("sum", [4, 8]), ("cas_inc", [4, 8]), ("min", [1, 3]), ("max", [3, 5]),
])
def test_update_combinations_keep_their_own_semantics(combine, expected):
    stmt = Update("Y", (ax("i"),), ConstVal(3, DType.INT32), combine, Domain(("i",)))
    spec = WorkloadSpec(
        "updates", (Axis("i", 2),), (TensorView("Y", (2,), DType.INT32, "inout"),),
        (stmt,), NumericalContract(accum_dtype=DType.INT32),
    )
    assert analyze_workload(spec).updates[0].combine == combine
    result = evaluate_workload(spec, {"Y": np.array([1, 5], dtype=np.int32)})
    np.testing.assert_array_equal(result["Y"], expected)
