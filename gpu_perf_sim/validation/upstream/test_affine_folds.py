"""CPU reference checks and negative witnesses for the optional ISL front end."""

from dataclasses import replace

import numpy as np
import pytest

from compare_inputs import FORMS, check_math, definition
from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.analysis.affine_folds import normalize_affine_folds as normalize
from gpu_perf_sim.spec import (
    AffinePredicate, Axis, ConstInt, ConstVal, DType, Guard, Load, Reduce,
    Unary, Var, alpha_rename_workload, ax, evaluate_workload, lin,
)

pytest.importorskip("islpy")


def test_three_forms_and_idempotence():
    assert check_math() == 16
    normalized = [normalize(definition(16, 128, f)) for f in FORMS]
    named = normalized[-1]
    assert normalize(named) == named
    assert named == normalized[1]
    temp = normalized[0].body[0].name
    assert named == alpha_rename_workload(normalized[0], var_map={temp: "D"}, new_name=named.name)
    assert analyze_workload(named).total_logical_op_counts["add"] == 2048


def test_scope_renaming_and_unusual_labels():
    spec = alpha_rename_workload(definition(3, 7, "inline"),
                                 axis_map={"k": "a b", "j": "2*c", "i": "r]"},
                                 tensor_map={"X": "_invariant_0", "Y": "out"})
    normalized = normalize(spec)
    first, last = normalized.body
    assert first.expr.axes == ("2*c",) and first.name != "_invariant_0"
    assert last.expr.rhs.name == first.name
    x = np.arange(1, 22, dtype="float32").reshape(3, 7)
    for program in (spec, normalized):
        np.testing.assert_array_equal(evaluate_workload(program, {"_invariant_0": x})["out"],
                                      x / x.sum(axis=1, keepdims=True))


def test_unrelated_expression_and_repeated_reference():
    spec = definition(2, 5, "inline")
    step, = spec.body
    peak = Reduce("k", "max", Load("X", (ax("i"), ax("k"))))
    expr = Unary("abs", peak - step.expr.lhs) + peak
    spec = replace(spec, body=(replace(step, expr=expr),))
    normalized = normalize(spec)
    first, _ = normalized.body
    assert first.expr.combine == "max" and first.expr.axes == ("j",)
    x = np.arange(-6, 4, dtype="float32").reshape(2, 5)
    np.testing.assert_array_equal(evaluate_workload(spec, {"X": x})["Y"],
                                  evaluate_workload(normalized, {"X": x})["Y"])


@pytest.mark.parametrize("index", [
    lin(j=-1, offset=6), ax("j")+1, (ax("j")+1) % 7, ConstInt(0), ax("i"),
])
def test_nonidentical_read_not_aligned(index):
    spec = definition(3, 7, "named_distinct_axis")
    first, last = spec.body
    read = Load("X", (ax("i"), index))
    spec = replace(spec, body=(first, replace(last, expr=read / last.expr.rhs)))
    assert normalize(spec) == spec


def test_both_reads_reversed_are_pointwise_identical():
    spec = definition(3, 7, "named_distinct_axis")
    first, last = spec.body
    read = Load("X", (ax("i"), lin(j=-1, offset=6)))
    fold = replace(first.expr, expr=Load("X", (ax("i"), lin(k=-1, offset=6))))
    spec = replace(spec, body=(replace(first, expr=fold), replace(last, expr=read + last.expr.rhs)))
    assert normalize(spec).body[0].expr.axes == ("j",)


def test_column_dependent_denominator_is_not_hoisted():
    spec = definition(3, 7, "inline")
    step, = spec.body
    expr = step.expr
    denominator = replace(expr.rhs, expr=expr.rhs.expr * expr.lhs)
    spec = replace(spec, body=(replace(step, expr=expr.lhs / denominator),))
    assert normalize(spec) == spec


def test_no_crossing_guards_masks_aliases_or_mutation():
    spec = definition(3, 7, "inline")
    step, = spec.body
    pred = AffinePredicate((("k", 1),), 4)
    masked = replace(step.expr.rhs, predicates=(pred,))
    guarded = Guard(ConstVal(False, DType.BOOL), step.expr, step.expr.lhs)
    source, target = spec.tensors
    for variant in (
        replace(spec, body=(replace(step, expr=guarded),)),
        replace(spec, body=(replace(step, expr=step.expr.lhs / masked),)),
        replace(spec, tensors=(source, replace(target, base=source.name))),
        replace(spec, tensors=(source, replace(target, role="inout"))),
        replace(spec, tensors=(replace(source, strides_bits=(256, 32)), target)),
    ):
        assert normalize(variant) is variant or normalize(variant) == variant


def test_no_renaming_across_multiple_users_or_remapped_variables():
    spec = definition(3, 7, "named_distinct_axis")
    first, last = spec.body
    shifted = replace(last, expr=last.expr.lhs / Var(first.name, (lin(i=-1, offset=2),)))
    other = replace(last, tensor="Z")
    for variant in (
        replace(spec, body=(first, shifted)),
        replace(spec, body=(first, last, other),
                tensors=spec.tensors + (replace(spec.tensors[1], name="Z", base="Z"),)),
        replace(spec, axes=spec.axes[:-1]+(Axis("k", 6),)),
    ):
        assert normalize(variant) == variant
