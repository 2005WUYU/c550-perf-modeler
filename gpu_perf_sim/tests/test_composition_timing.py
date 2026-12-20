"""One capture boundary may span multiple independently evaluated records."""

from dataclasses import replace
from pathlib import Path

import pytest

from gpu_perf_sim.composition.timing import compose_serial_timing
from gpu_perf_sim.op_sim.plans import (
    GridPlan, InstructionGroup, KernelPlan, LiveValueEstimate, LoopPhase, ProgramPlan,
)
from gpu_perf_sim.op_sim.predict import evaluate_program_plan
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.op_sim.specs import (
    CompositionRecord, ExecutionContext, L2CacheInterface, NumericalContract,
    OperatorSpec, TensorSpec, TimingBoundaries,
)


def _profile(version):
    path = Path(__file__).resolve().parents[1] / "profiles/metax" / f"c550_hw_profile_{version}.json"
    return HardwareProfile.from_json(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def hw():
    return compile_profile(_profile("v1_3"))


def _record(pure):
    # Deliberately unrelated local overheads must not enter a new capture.
    timing = TimingBoundaries(pure, 80.0, 90.0, 100.0, evidence_ids=("body",))
    return CompositionRecord(timing, (), L2CacheInterface({}, 0, {}), 0)


def test_grouping_is_independent_of_capture_partition(hw):
    left, right = _record(11.0), _record(13.0)
    split = compose_serial_timing([left, right], [1, 1], hw)
    merged = compose_serial_timing([_record(24.0)], [2], hw.hw, work_mode="work_bearing")
    assert split == merged
    assert split.T_kernel_pure_us == 24.0
    assert split.T_stream_chained_us is split.T_standalone_event_us is None
    assert split.T_graph_replay_us == pytest.approx(24.0 + 14.736)
    assert split.graph_segments == 1 and split.graph_coverage == "scoped_measured_work_bearing"
    assert split.evidence_ids.count("body") == 1
    assert "p01.graph_replay.serial_chain_calibration" in split.evidence_ids
    separate = sum(compose_serial_timing([r], [1], hw).T_graph_replay_us for r in (left, right))
    assert separate - split.T_graph_replay_us == pytest.approx(12.496002)


@pytest.mark.parametrize("mode", [None, "near_empty", "work_bearing"])
def test_replay_matches_single_plan_evaluation(hw, mode):
    # Compute-only kernels isolate the timing boundary from changes in cache state.
    op = OperatorSpec(
        "body", "generic",
        (TensorSpec("x", (64,), "fp32"), TensorSpec("y", (64,), "fp32", is_input=False, is_output=True)),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    grid = GridPlan((1, 1, 1), 64, (1,), 1)
    lv = LiveValueEstimate(16, 8, 0, 0, 8, 4)
    ph = LoopPhase("p", 1, (InstructionGroup("i", "fma", 8.0, "lane_step", "fp32", 4),), ())
    kernels = tuple(KernelPlan(f"k{i}", "main", grid, lv, loop_phases=(ph,)) for i in range(3))
    ctx = ExecutionContext("test", timing_mode="graph_replay")

    def score(ks):
        meta = {"graph_work_mode": mode} if mode else {}
        plan = ProgramPlan(f"plan{len(ks)}", op.operator_id, "chain", ks, metadata=meta)
        return evaluate_program_plan(plan, op, hw, ctx).composition

    whole = score(kernels)
    parts = [score(kernels[:1]), score(kernels[1:])]
    result = compose_serial_timing(parts, [1, 2], hw, work_mode=mode)
    assert result.T_kernel_pure_us == pytest.approx(whole.timing.T_kernel_pure_us)
    assert result.T_graph_replay_us == pytest.approx(whole.timing.T_graph_replay_us)
    assert "interpolated" in result.graph_coverage
    assert result.graph_coverage == whole.timing.graph_coverage
    assert result.limitations == whole.timing.limitations
    assert whole.timing.graph_segments is None and result.graph_segments == 1
    if mode == "work_bearing":
        assert "approximate_body_match" in result.graph_coverage
    if mode is None:
        assert "near_empty" in result.graph_coverage
        phase = replace(parts[0].phases[0], device_id="other")
        other = replace(parts[0], phases=(phase,))
        assert compose_serial_timing([other, parts[1]], [1, 2], hw).T_graph_replay_us is None


@pytest.mark.parametrize("n,kwargs,reason", [
    (1, {"topology": "diamond_dag"}, "unsupported_graph_topology"),
    (1, {"work_mode": "unknown"}, "unsupported_graph_work_mode"),
    (33, {}, "out_of_coverage_graph_node_count"),
])
def test_out_of_scope_has_no_replay_fallback(hw, n, kwargs, reason):
    result = compose_serial_timing([_record(12.0)], [n], hw, **kwargs)
    assert result.T_kernel_pure_us == 12.0
    assert result.T_graph_replay_us is result.graph_segments is None
    assert result.graph_coverage == reason and result.limitations


def test_unmeasured_and_unknown_are_distinct(hw):
    old = compose_serial_timing([_record(12.0)], [1], _profile("v1_1"))
    assert old.graph_coverage == "unmeasured_graph_replay" and old.limitations
    assert old.T_kernel_pure_us == 12.0 and old.T_graph_replay_us is None
    missing = compose_serial_timing([_record(12.0), _record(None)], [1, 1], hw)
    assert missing.graph_coverage == "missing_kernel_pure_time" and missing.limitations
    assert missing.T_kernel_pure_us is missing.T_graph_replay_us is None


@pytest.mark.parametrize("counts", [[], [1, 1], [0], [-1], [True], [1.0]])
def test_missing_or_invalid_launch_count(hw, counts):
    with pytest.raises(ValueError, match="count"):
        compose_serial_timing([_record(1.0)], counts, hw)
