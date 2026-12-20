"""Phase-local read accounting and rejected dataflow mutations. CPU lowering only."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.specs import ExecutionContext
from gpu_perf_sim.spec import (
    Axis, DType, Domain, LetBinding, Load, NumericalContract, Reduce, StoreOutput,
    TensorView, Unary, Var, WorkloadSpec, ax,
)
from gpu_perf_sim.strategy import lower_workload_to_plans, verify_plan_legality


CTX = ExecutionContext("phase_reads", cache_protocol="rotate_all")
HEIGHT, WIDTH = 2, 259
MODES = {"retained_register", "retained_shared", "two_pass_recompute"}


@pytest.fixture(scope="module")
def hw():
    path = Path(__file__).resolve().parents[1] / "profiles/metax/c550_hw_profile_v1_3.json"
    return HardwareProfile.from_json(path.read_text())


def _expression(*, bias=False, chain=False, column=None):
    i, j = ax("i"), ax("j")
    coords = i, j
    sweep = i, j if column is None else column
    grid, rows = Domain(("i", "j")), Domain(("i",))
    shape = HEIGHT, WIDTH
    tensors = [TensorView("data", shape, DType.FP32, "input")]
    body = []
    first, last = Load("data", coords), Load("data", sweep)
    if chain:
        tensors.append(TensorView("factor", (WIDTH,), DType.FP32, "input"))
        body.extend((
            LetBinding("magnitude", grid, Unary("abs", first)),
            LetBinding("value", grid, Var("magnitude", coords) + Load("factor", (j,))),
        ))
        first, last = Var("value", coords), Var("value", sweep)
    body.append(LetBinding("total", rows, Reduce("j", "sum", Unary("abs", first))))
    denominator = Var("total", (i,))
    if bias:
        tensors.append(TensorView("bias", (HEIGHT,), DType.FP32, "input"))
        body.append(LetBinding("adjusted", rows, denominator + Load("bias", (i,))))
        denominator = Var("adjusted", (i,))
    body.append(StoreOutput("result", coords, last / denominator, grid))
    return analyze_workload(WorkloadSpec(
        name="sample", axes=(Axis("i", HEIGHT), Axis("j", WIDTH)),
        tensors=(*tensors, TensorView("result", shape, DType.FP32, "output")),
        body=tuple(body),
        numerics=NumericalContract.standard(DType.FP32, DType.FP32, allow_split_reduction=False),
    ))


def _representatives(analyzed, hw, budget=192):
    lowered = lower_workload_to_plans(analyzed, hw, CTX, max_candidates=budget)
    by_mode = {}
    for candidate in lowered.candidates:
        if candidate.plan.num_kernels == 1:
            mode = candidate.strategy_params["region_0"]["post_reduction_mode"]
            by_mode.setdefault(mode, candidate.plan)
    for p in by_mode.values():
        assert verify_plan_legality(analyzed, replace(p, realization_obligations=()), hw, CTX).is_legal
    return by_mode


def _reads(phase):
    return {a.allocation_id for a in phase.memory_accesses if a.direction == "read"}


def _reject(analyzed, hw, plan, first, scalar, sweep, expected):
    kernel = replace(plan.kernels[0], loop_phases=(first, scalar), epilogue_phases=(sweep,))
    changed = replace(plan, kernels=(kernel,), realization_obligations=(), strategy_family="opaque")
    result = verify_plan_legality(analyzed, changed, hw, CTX)
    assert not result.is_legal
    assert any(expected in reason for reason in result.violations), result.violations


def test_scalar_only_input_must_be_loaded_after_reduction_and_before_sweep(hw):
    analyzed = _expression(bias=True)
    plans = _representatives(analyzed, hw)
    assert set(plans) == MODES
    for mode, plan in plans.items():
        first, scalar, sweep = plan.kernels[0].all_phases
        assert _reads(first) == {"data"}
        assert _reads(scalar) == {"bias"}
        assert _reads(sweep) == ({"data"} if mode == "two_pass_recompute" else set())
        bias, = scalar.memory_accesses
        assert bias.issued_bytes_per_cta > 0
        assert bias.access_relation.tensor_shape == (HEIGHT,)
        absent = replace(scalar, memory_accesses=())
        _reject(analyzed, hw, plan, first, absent, sweep, "scalar input")
        for n in (0, 2):
            phases = [first, absent, sweep]
            phases[n] = replace(phases[n], memory_accesses=(*phases[n].memory_accesses, bias))
            _reject(analyzed, hw, plan, *phases, "scalar input")


@pytest.mark.parametrize("column,kind", [
    (WIDTH - 1 - ax("j"), "affine"),
    ((ax("j") + 1) % WIDTH, "mod"),
    ((ax("j") % 7) * 37 + ax("j") // 7, "add"),
], ids=["reversed", "circular-shift", "permuted"])
def test_same_tensor_different_coordinates_cannot_reuse_a_lane_local_value(hw, column, kind):
    analyzed = _expression(column=column)
    plans = _representatives(analyzed, hw)
    assert set(plans) == {"two_pass_recompute"}
    plan = plans["two_pass_recompute"]
    first, scalar, sweep = plan.kernels[0].all_phases
    read, = first.memory_accesses
    reread, output = sweep.memory_accesses
    assert read.allocation_id == reread.allocation_id == "data"
    assert read.access_relation.index_sites != reread.access_relation.index_sites
    dim = reread.access_relation.index_sites[0]["dims"][1]
    assert dim["kind"] == kind
    if kind == "mod":
        assert dim["modulus"] == WIDTH and dim["dividend"]["offset"] == 1
        # Keeping the operator and divisor but changing only a nested
        # coefficient must also invalidate the address proof.
        site, = reread.access_relation.index_sites
        altered = {**dim, "dividend": {**dim["dividend"], "offset": 2}}
        sites = ({**site, "dims": (site["dims"][0], altered)},)
        changed = replace(reread, access_relation=replace(reread.access_relation, index_sites=sites))
        _reject(analyzed, hw, plan, first, scalar, replace(sweep, memory_accesses=(changed, output)),
                "consumer read")
    if kind == "affine":
        assert dim["terms"] == (("j", -1),) and dim["offset"] == WIDTH - 1
    wrong = replace(reread, access_relation=read.access_relation)
    for accesses in ((output,), (wrong, output)):
        _reject(analyzed, hw, plan, first, scalar, replace(sweep, memory_accesses=accesses), "consumer read")


def test_replay_of_a_derived_value_requires_its_transitive_inputs_and_correct_indices(hw):
    analyzed = _expression(chain=True)
    plans = _representatives(analyzed, hw, budget=512)
    assert set(plans) == MODES
    remapped = _expression(chain=True, column=WIDTH - 1 - ax("j"))
    for mode, plan in plans.items():
        first, scalar, sweep = plan.kernels[0].all_phases
        assert _reads(first) == {"data", "factor"}
        assert not _reads(scalar)
        if mode == "two_pass_recompute":
            assert _reads(sweep) == {"data", "factor"}
            for name in _reads(sweep):
                accesses = tuple(a for a in sweep.memory_accesses if a.allocation_id != name)
                _reject(analyzed, hw, plan, first, scalar, replace(sweep, memory_accesses=accesses),
                        "second-pass producer input")
        else:
            assert not _reads(sweep)
        # The original plan has neither a cross-lane permutation nor a
        # substituted traversal through the producer chain.
        _reject(remapped, hw, plan, first, scalar, sweep, "coordinate remapping")
    rejected = lower_workload_to_plans(remapped, hw, CTX, max_candidates=192)
    assert rejected.candidates and all(c.plan.num_kernels > 1 for c in rejected.candidates)
    assert any("coordinate remapping" in v for v in rejected.rejected_reasons_sample)
