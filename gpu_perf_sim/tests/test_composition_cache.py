"""Cross-invocation cache budgets and conservative rejection cases."""

from dataclasses import replace
from pathlib import Path

import pytest

from gpu_perf_sim.composition.cache import CacheEdge, carry_l2
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.op_sim.specs import ExecutionContext, L2CacheInterface, L2ResidentRegion
from gpu_perf_sim.search import simulate_workload
from gpu_perf_sim.spec import (
    Axis, DType, Domain, Load, NumericalContract, Reduce, StoreOutput, TensorView,
    WorkloadSpec, ax,
)


CTX = ExecutionContext("next", cache_protocol="stage2_carried", workspace_limit_bytes=4096)
REGION = L2ResidentRegion(
    "result", 1, "gpu:0:l2",
    {"role": "output", "allocated_bytes": 512, "resident_fraction": 1.0},
    512, "newly_resident_output",
)
STATE = L2CacheInterface({}, 0, {"result": 512}, (REGION,))
EDGE = CacheEdge("result", "view", 1, (0, 512), (0, 512))


def test_intersections_are_deduplicated_in_allocation_coordinates():
    edges = [
        replace(EDGE, produced=(0, 384), consumed=(128, 512)),
        replace(EDGE, produced=(256, 512), consumed=(128, 448)),
        replace(EDGE, consumed=(0, 64)),
    ]
    for sequence in (edges, edges[::-1] + edges):
        actual = carry_l2(STATE, CTX, sequence)
        assert actual.context == replace(CTX, input_l2_warm_bytes={"view": 384})
        assert not actual.limitations
    assert not CTX.input_l2_warm_bytes

    for produced, consumed in [((0, 256), (256, 512)), ((0, 256), (10, 10))]:
        cold = carry_l2(STATE, CTX, [replace(EDGE, produced=produced, consumed=consumed)])
        assert not cold.context.input_l2_warm_bytes and not cold.limitations


@pytest.mark.parametrize("state,edge", [
    (STATE, replace(EDGE, version=2)),
    (STATE, replace(EDGE, consumed=None)),
    (STATE, replace(EDGE, produced=(0, 513))),
    (replace(STATE, coverage_status="unsupported"), EDGE),
    (replace(STATE, surviving_regions=()), EDGE),
    (replace(STATE, surviving_regions=(REGION, replace(REGION, version=2))), EDGE),
    (replace(STATE, output_l2_warm_bytes=512), EDGE),
    (replace(STATE, output_l2_warm_bytes={"result": 256}), EDGE),
    (replace(STATE, surviving_regions=(replace(REGION, region_desc="unknown"),)), EDGE),
    (replace(STATE, surviving_regions=(replace(REGION, survival_status="newly_resident_input"),)), EDGE),
])
def test_insufficient_or_stale_evidence_is_explicit(state, edge):
    transfer = carry_l2(state, CTX, [edge])
    assert transfer.limitations
    assert transfer.context == CTX


def test_partial_residency_does_not_prove_a_matching_prefix():
    region = replace(REGION, resident_bytes=256, region_desc={
        **REGION.region_desc, "resident_fraction": 0.5,
    })
    partial = L2CacheInterface({}, 0, {"result": 256}, (region,))
    transfer = carry_l2(partial, CTX, [replace(EDGE, consumed=(0, 256))])
    assert transfer.limitations == ("view:unknown_resident_locations",)
    assert transfer.context == CTX


def test_different_devices_and_domains_cannot_share_heat():
    for options in ({"consumer_device": "gpu:1"}, {"cache_domain_id": "gpu:0:l2_b"}):
        transfer = carry_l2(STATE, CTX, [EDGE], **options)
        assert transfer.limitations
        assert not transfer.context.input_l2_warm_bytes


def test_one_allocation_cannot_create_two_warm_copies():
    for alternate in (replace(EDGE, consumer_id="copy"), replace(EDGE, producer_id="other")):
        transfer = carry_l2(STATE, CTX, [EDGE, alternate])
        assert transfer.limitations
        assert not transfer.context.input_l2_warm_bytes


def test_fresh_context_and_well_formed_intervals_are_required():
    with pytest.raises(ValueError):
        replace(EDGE, consumed=(256, 128))
    for ctx in (ExecutionContext("cold"), replace(CTX, input_l2_warm_bytes={"view": 64})):
        with pytest.raises(ValueError):
            carry_l2(STATE, ctx, [EDGE])


def test_two_real_predictions_reuse_a_reshaped_output():
    path = Path(__file__).resolve().parents[1] / "profiles/metax/c550_hw_profile_v1_3.json"
    hw = compile_profile(HardwareProfile.from_json(path.read_text()))

    def run(rows, ctx):
        i, j = ax("i"), ax("j")
        spec = WorkloadSpec(
            name="fold",
            axes=(Axis("i", rows), Axis("j", 32)),
            tensors=(
                TensorView("view", (rows, 32), DType.FP32, "input"),
                TensorView("result", (rows,), DType.FP32, "output"),
            ),
            body=(StoreOutput("result", (i,), Reduce("j", "sum", Load("view", (i, j))),
                              Domain(("i",))),),
            numerics=NumericalContract.standard(DType.FP32, DType.FP32, allow_split_reduction=False),
        )
        result = simulate_workload(spec, hw, ctx, evaluation_budget=8)
        return result.selected_evaluated_plan.composition.l2

    before = run(128, CTX)
    transfer = carry_l2(L2CacheInterface.from_dict(before.to_dict()), CTX, [EDGE])
    assert transfer.to_dict()["context"]["input_l2_warm_bytes"] == {"view": 512}
    assert run(4, transfer.context).input_l2_warm_bytes_applied == {"view": 512}
    assert run(4, CTX).total_input_l2_warm_bytes_applied == 0
