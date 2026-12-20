"""Per-wave issue counts from real CPU lowering. No search or hardware execution."""
from __future__ import annotations

import json
import math

import pytest

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.strategy import lower_workload_to_plans
from gpu_perf_sim.validation.plan_check.freeze import COLD, PROFILE, matrix_spec
from gpu_perf_sim.validation.plan_check.matrix import emit_matrix
from gpu_perf_sim.validation.plan_check.traffic import audit_requests


# Each pair fixes the same CTA geometry for the direct and cooperative paths.
# The short output dimension fits one CTA. The adjacent operand therefore
# has no replication over CTAs along that dimension, but may have wave reuse.
@pytest.fixture(scope="module", params=[
    ((64, 384, 320, True), ((64, 128, 32, 128, 1, 2), (64, 128, 64, 256, 1, 4))),
    ((640, 64, 192, False), ((128, 64, 16, 256, 2, 2), (128, 64, 32, 128, 2, 1))),
], ids=["single-row-tile", "single-column-tile"])
def schedules(request):
    shape, geometries = request.param
    dims = dict(zip(("m", "n", "k", "nt"), shape))
    hardware = HardwareProfile.from_json(PROFILE.read_text())
    task = analyze_workload(matrix_spec(**dims))
    plans = {}
    targets = {g[:4] for g in geometries}
    for candidate in lower_workload_to_plans(task, hardware, COLD).candidates:
        p = candidate.strategy_params["region_0"]
        key = tuple(p[name] for name in ("tile_m", "tile_n", "tile_k", "threads"))
        if (key not in targets or p["split_k"] != 1
                or p["residency_limit"] is not None or p["swizzle_group"] != 1
                or p["swizzle_order"] != "lexicographic" or p["staging_depth"] != 1):
            continue
        mode = p["staging_mode"], p["staging_scope"]
        if mode not in ((None, "direct_register"), ("sync_global_to_shared", "stage_both")):
            continue
        loop = candidate.plan.kernels[0].loop_phases[0]
        if not any(g.unit_kind == "matrix_math_op" for g in loop.instructions):
            continue
        assert candidate.legality.is_legal and candidate.plan.num_kernels == 1
        index = key, mode[0] is not None
        assert index not in plans
        plans[index] = candidate.plan
    return dims, geometries, plans


@pytest.mark.parametrize("geometry", [0, 1])
@pytest.mark.parametrize("staged", [False, True], ids=["direct", "cooperative"])
def test_issue_counts_are_per_cta_not_per_wave_minima(schedules, geometry, staged):
    dims, geometries, plans = schedules
    bm, bn, bk, threads, wm, wn = geometries[geometry]
    original = plans[(bm, bn, bk, threads), staged]
    plan = ProgramPlan.from_dict(json.loads(json.dumps(original.to_dict())))
    assert plan == original
    kernel = plan.kernels[0]
    loop = kernel.loop_phases[0]
    assert kernel.grid.threads_per_cta == threads == 64 * wm * wn
    assert kernel.grid.task_mapping.tile_extents == (bm, bn)
    assert loop.iterations * bk == dims["k"]
    audit = audit_requests(plan)
    assert audit["supported"] and audit["wave_grid"] == [wm, wn]
    reads = {a.allocation_id: a for a in loop.memory_accesses
             if a.direction in ("read", "staged_global_to_shared")}
    assert set(reads) == {"A", "B"}

    for name, extent, replicas in (("A", bm, wn), ("B", bn, wm)):
        a = reads[name]
        ar = a.access_relation
        meta = ar.wave_lane_mapping
        assert a.issued_byte_scope == "per_cta_per_iteration"
        # Within a CTA, copies of A vary across column waves, copies of B
        # across row waves. Cooperative reads move those copies to shared.
        full = extent * bk * 2
        expected = full if staged else full * replicas
        assert a.issued_bytes_per_cta == expected, name
        assert expected == math.prod(ar.dim_window_extents) * 2 * meta["wave_replication_factor"]
        assert expected * loop.iterations * kernel.grid.productive_ctas >= a.unique_bytes
        row = audit["accesses"][name]
        assert row["wave_issued_bytes"] == expected and row["geometry_matches"]
        assert row["model_B_request"] == row["wave_request_lower_bound"]
        assert row["model_union_proof"] == "exact" and row["distinct_delta_bytes"] == 0
        if staged:
            assert meta["wave_replication_factor"] == 1
            assert {s.direction: s.issued_bytes_per_cta for s in loop.memory_accesses
                    if s.allocation_id == a.buffer_id} == {
                        "shared_write": full, "shared_read": full * replicas,
                    }
        else:
            assert tuple(meta["wave_axis_partitions"]) == (wm, wn)
            assert meta["wave_width"] == 64 and meta["wave_replication_factor"] == wm * wn
            expected_window = (bm // wm, bk) if name == "A" else (bn // wn, bk)
            if name == "B" and not dims["nt"]:
                expected_window = expected_window[::-1]
            assert ar.dim_window_extents == expected_window

    # The independent witness must accept the unchanged schedule.
    _, details = emit_matrix(plan, **dims)
    assert details["wave_grid"] == [wm, wn]
