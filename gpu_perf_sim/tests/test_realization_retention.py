"""CPU-only physical dataflow checks for values spanning a reduction."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.specs import ExecutionContext
from gpu_perf_sim.search import search_candidates
from gpu_perf_sim.spec import (
    Axis, DType, Domain, LetBinding, Load, NumericalContract, Reduce, StoreOutput,
    TensorView, Unary, Var, WorkloadSpec, ax,
)
from gpu_perf_sim.strategy import (
    canonical_plan_signature, lower_workload_to_plans, verify_plan_legality, workload_to_operator_spec,
)


CTX = ExecutionContext("crossing", cache_protocol="rotate_all")


@pytest.fixture(scope="module")
def hw():
    path = Path(__file__).resolve().parents[1] / "profiles/metax/c550_hw_profile_v1_3.json"
    return HardwareProfile.from_json(path.read_text())


def _lower(hw, *, multiple=False, ordered=False):
    rows, width = 8, 1027
    coords = ax("row"), ax("col")
    row = (coords[0],)
    shape = rows, width
    tensors = [TensorView("source", shape, DType.FP32, "input")]
    operand = Load("source", coords)
    if multiple:
        tensors += [TensorView("extra", shape, DType.FP32, "input"),
                    TensorView("bias", (width,), DType.FP32, "input")]
        operand = operand + Load("extra", coords)
    result = operand / Var("statistic", row)
    if multiple:
        result = result + Load("bias", (coords[1],))
    spec = WorkloadSpec(
        name="opaque",
        axes=(Axis("row", rows), Axis("col", width)),
        tensors=(*tensors, TensorView("dest", shape, DType.FP32, "output")),
        body=(LetBinding("statistic", Domain(("row",)), Reduce("col", "sum", Unary("abs", operand))),
              StoreOutput("dest", coords, result, Domain(("row", "col")))),
        numerics=NumericalContract.standard(DType.FP32, DType.FP32, allow_split_reduction=False,
                                            require_deterministic_reduction=ordered),
    )
    analyzed = analyze_workload(spec)
    lower = lower_workload_to_plans(analyzed, hw, CTX, max_candidates=200)
    return analyzed, lower.candidates


def _single(candidates, vector=4):
    result = {}
    for c in candidates:
        p = c.strategy_params["region_0"]
        if (c.plan.num_kernels == 1 and p["threads"] == 256
                and p["rows_per_cta"] == 1 and p["vec_bytes"] == vector):
            result[p["post_reduction_mode"]] = c.plan
    assert set(result) == {"retained_register", "retained_shared", "two_pass_recompute"}
    return result


@pytest.fixture(scope="module")
def direct(hw):
    return _lower(hw)


def _check(analyzed, hw, plan, kernel, *, legal=False):
    # Remove every declared obligation and replace cosmetic identifiers. The
    # verifier must recover requirements from the math and physical actions.
    changed = replace(plan, kernels=(kernel,), strategy_family="unrelated",
                      plan_id="new-id", realization_obligations=())
    cert = verify_plan_legality(analyzed, changed, hw, CTX)
    assert cert.is_legal == legal, cert.violations
    if not legal:
        assert any("retained" in reason or "second-pass" in reason for reason in cert.violations)


def _remove_access(phase, allocation):
    return replace(phase, memory_accesses=tuple(
        a for a in phase.memory_accesses if a.allocation_id != allocation
    ))


def test_real_plans_round_trip_and_unfused_read_is_not_a_fused_consumer(hw, direct):
    analyzed, candidates = direct
    for mode, plan in _single(candidates).items():
        restored = ProgramPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
        assert restored == plan
        k, = restored.kernels
        _check(analyzed, hw, restored, k, legal=True)
        assert bool(k.live_values.retained_fragment_words) == (mode == "retained_register")
        for ph in k.all_phases:
            for a in ph.memory_accesses:
                if a.allocation_id == "source":
                    assert len(a.access_relation.index_sites) == 1
    # A second kernel reading the materialized reduction and the original
    # input is allowed to write its result in the first phase.
    split = next(c.plan for c in candidates if c.plan.num_kernels == 2)
    assert verify_plan_legality(analyzed, replace(split, realization_obligations=()), hw, CTX).is_legal
    producer, consumer = split.kernels
    phase, = consumer.all_phases
    scratch, = [a for a in phase.memory_accesses if a.direction == "read" and a.allocation_id != "source"]
    altered = replace(consumer, loop_phases=(_remove_access(phase, scratch.allocation_id),))
    missing = replace(split, kernels=(producer, altered), realization_obligations=())
    assert not verify_plan_legality(analyzed, missing, hw, CTX).is_legal


def test_second_pass_cannot_be_faked_by_extra_iterations_or_a_wrong_read(hw, direct):
    analyzed, candidates = direct
    plan = _single(candidates)["two_pass_recompute"]
    k, = plan.kernels
    first, middle = k.loop_phases
    final, = k.epilogue_phases
    read, write = final.memory_accesses
    missing = _remove_access(final, "source")
    bad = replace(k, epilogue_phases=(missing,))
    # The original obligations are still present and point to active phases.
    assert not verify_plan_legality(analyzed, replace(plan, kernels=(bad,)), hw, CTX).is_legal
    _check(analyzed, hw, plan, bad)
    _check(analyzed, hw, plan, replace(bad, loop_phases=(
        replace(first, recomputation_multiplier=2), replace(middle, memory_accesses=(read,)),
    )))
    _check(analyzed, hw, plan, replace(k, loop_phases=(_remove_access(first, "source"), middle)))
    for short in (
        replace(read, issued_bytes_per_cta=4), replace(read, active_lanes_per_wave=0),
        replace(read, access_relation=replace(read.access_relation, dim_loop_step=(0, 0))),
        replace(read, access_relation=replace(read.access_relation, index_sites=())),
    ):
        phase = replace(final, memory_accesses=(short, write), recomputation_multiplier=100)
        _check(analyzed, hw, plan, replace(k, epilogue_phases=(phase,)))


def test_recomputed_plan_signature_does_not_authorize_a_stale_certificate(hw, direct):
    analyzed, candidates = direct
    p = _single(candidates)["two_pass_recompute"]
    candidate = next(c for c in candidates if c.plan is p)
    k, = p.kernels
    missing = _remove_access(k.epilogue_phases[0], "source")
    changed = replace(p, kernels=(replace(k, epilogue_phases=(missing,)),), realization_obligations=())
    stale = replace(candidate, plan=changed, canonical_signature=canonical_plan_signature(changed),
                    applied_rewrites=())
    result = search_candidates((stale,), workload_to_operator_spec(analyzed), hw, CTX, analyzed=analyzed)
    assert result.operator_result.selected_plan is None
    assert result.search_coverage.evaluated_unique_count == 0
    assert any("retained" in v for v in result.lowering_result.rejected_reasons_sample)


def test_live_registers_must_cover_the_busiest_lane_and_fit_the_fragment(hw, direct):
    analyzed, candidates = direct
    plan = _single(candidates, vector=16)["retained_register"]
    k, = plan.kernels
    live = k.live_values
    # 1024 elements occupy 4 words per lane. The last 3 belong to one lane.
    assert live.retained_fragment_words == 7
    for value in (
        replace(live, fragment_words=2), replace(live, retained_fragment_words=5),
        replace(live, retained_fragment_words=0, prefetch_words=16, fragment_words=16),
        replace(live, retained_fragment_words=live.fragment_words + 1),
    ):
        _check(analyzed, hw, plan, replace(k, live_values=value))
    original = plan.to_dict()
    original["kernels"][0]["live_values"].pop("retained_fragment_words")
    assert not verify_plan_legality(analyzed, ProgramPlan.from_dict(original), hw, CTX).is_legal


def test_shared_retention_requires_paired_transfers_synchronization_and_capacity(hw, direct):
    analyzed, candidates = direct
    plan = _single(candidates)["retained_shared"]
    k, = plan.kernels
    first, middle = k.loop_phases
    final, = k.epilogue_phases
    load, write = final.memory_accesses
    _check(analyzed, hw, plan, replace(k, loop_phases=(_remove_access(first, load.allocation_id), middle)))
    _check(analyzed, hw, plan, replace(k, loop_phases=(first, replace(middle, barriers_per_iter=0))))
    _check(analyzed, hw, plan, replace(k, epilogue_phases=(_remove_access(final, load.allocation_id),)))
    _check(analyzed, hw, plan, replace(k, live_values=replace(
        k.live_values, shared_dynamic_bytes=k.live_values.shared_dynamic_bytes - 1,
    )))
    for replacement in (replace(load, buffer_id="unrelated"), replace(load, issued_bytes_per_cta=4)):
        _check(analyzed, hw, plan, replace(k, epilogue_phases=(replace(
            final, memory_accesses=(replacement, write),
        ),)))


def test_no_phase_can_be_elided_by_discarding_certificates(hw, direct):
    analyzed, candidates = direct
    for plan in _single(candidates).values():
        k, = plan.kernels
        first, middle = k.loop_phases
        final, = k.epilogue_phases
        for loops in ((first,), (middle,), (first, replace(middle, instructions=()))):
            _check(analyzed, hw, plan, replace(k, loop_phases=loops))
        _check(analyzed, hw, plan, replace(k, epilogue_phases=(replace(final, instructions=()),)))
        deleted = replace(plan, kernels=(replace(k, epilogue_phases=()),), realization_obligations=())
        assert not verify_plan_legality(analyzed, deleted, hw, CTX).is_legal


def test_two_values_cannot_share_a_single_reservation_and_late_only_load_is_required(hw):
    analyzed, candidates = _lower(hw, multiple=True)
    plans = _single(candidates)
    for plan in plans.values():
        k, = plan.kernels
        _check(analyzed, hw, plan, k, legal=True)
        final, = k.epilogue_phases
        _check(analyzed, hw, plan, replace(k, epilogue_phases=(_remove_access(final, "bias"),)))
    p = plans["retained_register"]
    k, = p.kernels
    assert k.live_values.retained_fragment_words == 10
    _check(analyzed, hw, p, replace(k, live_values=replace(k.live_values, retained_fragment_words=5)))
    p = plans["two_pass_recompute"]
    k, = p.kernels
    _check(analyzed, hw, p, replace(k, epilogue_phases=(_remove_access(k.epilogue_phases[0], "extra"),)))


def test_serial_reduction_still_requires_a_second_traversal(hw):
    analyzed, candidates = _lower(hw, ordered=True)
    p = next(c.plan for c in candidates if c.plan.num_kernels == 1)
    k, = p.kernels
    _check(analyzed, hw, p, k, legal=True)
    _check(analyzed, hw, p, replace(k, epilogue_phases=(_remove_access(k.epilogue_phases[0], "source"),)))
