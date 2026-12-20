"""Independent CPU checks of full-CTA issue and sector accounting."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from gpu_perf_sim.op_sim.plans import (
    AccessRelation, GridPlan, InstructionGroup, KernelPlan, LiveValueEstimate,
    LoopPhase, MemoryAccess, ProgramPlan, TaskMapping,
)
from gpu_perf_sim.validation.plan_check import traffic


def _plan(*, nt=True, staged=(), pitch=4096, offset=0, origin=0):
    # 8 waves arranged 2x4. A wave owns a 128x64 output subtile.
    tm = TaskMapping(("x", "y"), (16, 16), (256, 256), order="swizzle_group", swizzle_group_size=4)
    grid = GridPlan((16, 16, 1), 512, (16, 16), 256, task_mapping=tm)

    def operand(name, axes, width):
        shared = name in staged
        widths = {"x": 256 if shared else width, "y": 256 if shared else width, "k": 64}
        terms = tuple(((axis, 1),) for axis in axes)
        dims = [{"kind": "affine", "offset": offset if i == 1 else 0, "terms": terms[i]}
                for i in range(2)]
        r = AccessRelation(
            name, (4096, pitch), (16 * pitch, 16), 16, origin_bits=origin,
            dim_axis_strides=terms, dim_window_extents=tuple(widths[x] for x in axes),
            dim_loop_step=tuple(64 if x == "k" else 0 for x in axes),
            movement_contract="staged_shared" if shared else "direct_register",
            wave_lane_mapping={"wave_replication_factor": 1 if shared else 8},
            index_sites=({"dims": dims},),
        )
        return MemoryAccess(
            "read_" + name, name, "staged_global_to_shared" if shared else "read",
            2, 16, "contiguous", 64, access_relation=r,
            issued_bytes_per_cta=(256 if shared else 8 * width) * 64 * 2,
        )

    reads = (operand("right", "yk" if nt else "ky", 64), operand("left", "xk", 128))
    op = InstructionGroup("f", "16x16x16_bf16", 1048576, "matrix_math_op", "bf16")
    mode = (None, "async_global_to_shared", "sync_global_to_shared")[len(staged)]
    loop = LoopPhase("loop", 64, (op,), reads, staging_mode=mode)
    live = LiveValueEstimate(16, 16, 0, 0, 8, 4)
    return ProgramPlan("p", "op", "s", (KernelPlan("k", "main", grid, live, loop_phases=(loop,)),))


@pytest.mark.parametrize("nt", [False, True])
@pytest.mark.parametrize("staged", [(), ("left",), ("right",), ("left", "right")])
def test_direct_and_cooperative_waves(nt, staged):
    plan = _plan(nt=nt, staged=staged)
    original = plan.to_dict()
    report = traffic.audit_requests(plan)
    assert report["supported"] and report["nt"] == nt and report["wave_grid"] == [2, 4]
    assert json.loads(json.dumps(report)) == report and plan.to_dict() == original
    for name, replicas in (("left", 4), ("right", 2)):
        r = report["accesses"][name]
        issued = 32768 * (1 if name in staged else replicas)
        assert r["issued_matches"] and r["geometry_matches"]
        assert r["wave_issued_bytes"] == r["wave_request_lower_bound"] == issued
        assert r["distinct_bytes"] == r["model_B_distinct"] == 32768
        assert r["request_shortfall_bytes"] == max(0, issued - r["model_B_request"])


@pytest.mark.parametrize("nt", [False, True])
def test_physical_view_offsets_and_non_aligned_pitch(nt):
    report = traffic.audit_requests(_plan(nt=nt, pitch=4099, offset=2, origin=16))
    for name, replicas in (("left", 4), ("right", 2)):
        r = report["accesses"][name]
        assert r["first_bit"] == 48
        # Brute-force every element, including a different starting byte in each row.
        h, w = (64, 256) if not nt and name == "right" else (256, 64)
        all_ids = {(3 + y * 4099 + x) // 64 for x in range(w) for y in range(h)}
        assert r["distinct_bytes"] == len(all_ids) * 128
        if w == 256:  # Each wave spans only 64 columns. Adjacent waves can share a sector.
            assert r["wave_request_lower_bound"] > replicas * r["distinct_bytes"]
        else:
            assert r["wave_request_lower_bound"] == replicas * r["distinct_bytes"]


def test_oracle_does_not_trust_plan_or_simulator_byte_counts(monkeypatch):
    p = _plan()
    k = p.kernels[0]
    loop = k.loop_phases[0]
    b, a = loop.memory_accesses
    a = replace(a, issued_bytes_per_cta=42,
                access_relation=replace(a.access_relation, wave_lane_mapping={"wave_replication_factor": 1}))
    altered = replace(p, kernels=(replace(k, loop_phases=(replace(loop, memory_accesses=(a, b)),)),))
    monkeypatch.setattr(traffic, "compute_cohort_sector_union",
                        lambda *_: SimpleNamespace(B_request=32768, B_distinct=32000, union_proof="exact"))
    row = traffic.audit_requests(altered)["accesses"]["left"]
    assert not row["issued_matches"] and not row["geometry_matches"]
    assert row["wave_issued_bytes"] == row["wave_request_lower_bound"] == 131072
    assert row["request_shortfall_bytes"] == 98304 and row["distinct_delta_bytes"] == -768


def test_incomplete_first_iteration_is_not_counted_as_full():
    assert not traffic.audit_requests(_plan(pitch=63))["supported"]
    with pytest.raises(ValueError, match="sector_bytes"):
        traffic.audit_requests(_plan(), sector_bytes=0)
