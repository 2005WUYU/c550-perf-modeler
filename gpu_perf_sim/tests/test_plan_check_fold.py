"""CPU checks of the separate row-fold witness and its two schedule controls."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.op_sim.specs import ExecutionContext
from gpu_perf_sim.search import simulate_workload
from gpu_perf_sim.spec import evaluate_workload
from gpu_perf_sim.validation.plan_check.fold import build_fold, emit_fold, fold_controls, fold_inputs


def test_fold_reference_matches_independent_scalar_interpreter():
    x, b, ref = fold_inputs(7, 53, 2026)
    assert b.shape == (1,) and x.dtype == b.dtype == ref.dtype == np.float32
    assert np.any(x < 0) and np.any(x > 0)
    y = evaluate_workload(build_fold(7, 53), {"X": x})["Y"]
    np.testing.assert_array_equal(y, ref)


@pytest.mark.parametrize("rows,width", [(1024, 4096), (997, 4093)])
def test_fold_winner_controls_and_bad_geometry(rows, width):
    profile = Path(__file__).resolve().parents[1] / "profiles/metax/c550_hw_profile_v1_3.json"
    hw = compile_profile(HardwareProfile.from_json(profile.read_text()))
    result = simulate_workload(build_fold(rows, width), hw, ExecutionContext("cold", cache_protocol="rotate_all"))
    pick = result.operator_result.selected_plan
    plans = [pick, *fold_controls(result)]
    assert len({p.plan_id for p in plans}) == 3
    assert all(any(c.plan == p and c.legality.is_legal for c in result.lowering_result.candidates) for p in plans)
    geometries = set()
    for plan in plans:
        restored = ProgramPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
        source, details = emit_fold(restored, rows=rows, width=width)
        geo = plan.kernels[0].grid
        tile = geo.task_mapping.tile_extents[0]
        assert details["rows_per_cta"] == tile
        assert details["static_shared_bytes"] == plan.kernels[0].live_values.shared_static_bytes
        assert details["shared_bytes"] == 0
        assert "__shfl_down_sync" in source
        # Every logical position is visited exactly once, including partial vectors.
        lanes = geo.threads_per_cta // tile
        vec = details["input_vector_bytes"] // 4
        packets = details.get("packets_per_lane_step", 1)
        read, = plan.kernels[0].loop_phases[0].memory_accesses
        assert read.vector_bytes_per_lane == vec * 4
        assert read.issued_bytes_per_cta == geo.threads_per_cta * vec * 4 * packets
        if packets > 1:
            assert f"packet < {packets}" in source
            assert f"(k * {packets} + packet) * ThreadsPerRow" in source
        else:
            assert "int packet" not in source
        geometries.add((geo.threads_per_cta, tile, vec))
        visits = [
            ((step * packets + packet) * lanes + lane) * vec + v
            for step in range(details["iterations"]) for packet in range(packets)
            for lane in range(lanes) for v in range(vec)
        ]
        assert [j for j in visits if j < width] == list(range(width))
        assert len(visits) - width < lanes * vec * packets
    assert len(geometries) == 3
    assert emit_fold(replace(pick, plan_id="opaque", operator_id="opaque", strategy_family="opaque"),
                     rows=rows, width=width) == emit_fold(pick, rows=rows, width=width)
    kp = pick.kernels[0]
    loop = kp.loop_phases[0]
    altered = replace(kp, loop_phases=(replace(loop, iterations=loop.iterations - 1),))
    with pytest.raises(ValueError, match="iteration"):
        emit_fold(replace(pick, kernels=(altered,)), rows=rows, width=width)
    with pytest.raises(ValueError):
        emit_fold(pick, rows=rows + 1, width=width)
    read, = loop.memory_accesses
    invalid = replace(read, issued_bytes_per_cta=read.issued_bytes_per_cta + 4)
    bad = replace(kp, loop_phases=(replace(loop, memory_accesses=(invalid,)),))
    with pytest.raises(ValueError, match="packet"):
        emit_fold(replace(pick, kernels=(bad,)), rows=rows, width=width)
