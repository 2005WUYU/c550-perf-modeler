"""Logical live words checked from issued atoms, without compiler or benchmark labels."""

import pytest

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.residency import evaluate_residency
from gpu_perf_sim.strategy import lower_workload_to_plans
from gpu_perf_sim.strategy.register_pressure import matrix_lane_words
from gpu_perf_sim.validation.plan_check.freeze import COLD, PROFILE, matrix_spec


def demand(**kw):
    args = dict(tile=(256, 128, 64), instruction=(16, 16, 16), wave_grid=(2, 2),
                wave_width=64, operand_bits=16, accumulator_bits=32)
    return matrix_lane_words(**(args | kw))


def test_fragment_counts_and_independent_rounding():
    assert demand() == (128, 24)
    assert demand(tile=(256, 128, 16)) == demand()
    tiny = demand(tile=(1, 1, 1), wave_grid=(4, 2))
    assert (tiny.accumulator, tiny.fragment) == (4, 4)
    odd = demand(tile=(33, 17, 8), instruction=(8, 8, 2), wave_grid=(2, 2),
                 operand_bits=8, wave_width=32)
    assert (odd.accumulator, odd.fragment) == (12, 5)


@pytest.fixture(scope="module")
def hw():
    return HardwareProfile.from_json(PROFILE.read_text())


@pytest.mark.parametrize("size, nt", [(1, True), (512, True), (512, False), (103, True)])
def test_live_words_follow_issued_atoms_and_keep_synchronous_transfer_buffers(hw, size, nt):
    spec = matrix_spec(size, size, size, nt)
    candidates = lower_workload_to_plans(analyze_workload(spec), hw, COLD, max_candidates=72).candidates
    seen = set()
    for c in candidates:
        kernel = c.plan.kernels[0]
        phase = kernel.loop_phases[0]
        groups = [g for g in phase.instructions if g.unit_kind == "matrix_math_op"]
        if not groups:
            continue
        live = kernel.live_values
        seen.add(live.unroll_factor)
        # Every issued atom carries 16x16 FP32 outputs. The K dimension
        # contributes repeated updates, not additional accumulators.
        ops = groups[0].count_per_wave
        assert live.accumulator_words == ops // (2 * 16 * groups[0].dependency_depth * hw.wave_width)
        p = c.strategy_params["region_0"]
        if p["staging_mode"] == "sync_global_to_shared" and p["staging_scope"] == "stage_both":
            tile_bytes = (p["tile_m"] + p["tile_n"]) * p["tile_k"] * 2
            assert live.prefetch_words * p["threads"] * 4 >= tile_bytes
        assert ProgramPlan.from_dict(c.plan.to_dict()).kernels[0].live_values == live
    assert seen == {1}


def test_accumulators_alone_can_exhaust_the_pool(hw):
    from gpu_perf_sim.op_sim.plans import GridPlan, LiveValueEstimate
    pressure = demand(tile=(256, 256, 64))
    live = LiveValueEstimate(pressure.accumulator, pressure.fragment, 0, 0, 0, 0)
    assert pressure.accumulator == 256
    result = evaluate_residency(GridPlan((1, 1, 1), 256, (1,), 1), live, hw)
    assert result.capacity_blocks_per_cu == 0 and result.spill_risk
