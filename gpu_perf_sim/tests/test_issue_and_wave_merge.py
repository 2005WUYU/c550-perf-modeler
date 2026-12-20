"""Check plans and independent hardware controls without needing a MACA runtime."""
from dataclasses import replace
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.predict import evaluate_program_plan
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.strategy import lower_workload_to_plans, verify_plan_legality
from gpu_perf_sim.validation.plan_check import fold, freeze


DATA = Path(__file__).resolve().parents[1] / "validation/plan_check/r3"


@pytest.fixture(scope="module")
def schedules():
    hw = compile_profile(HardwareProfile.from_json(freeze.PROFILE.read_text()))
    aw = analyze_workload(fold.build_fold(997, 4093))
    lower = lower_workload_to_plans(aw, hw.hw, freeze.COLD)
    return hw, aw, lower


def _read(plan):
    return plan.kernels[0].loop_phases[0].memory_accesses[0]


def _pair(lower):
    return sorted((c.plan for c in lower.candidates
                   if c.plan.kernels[0].grid.threads_per_cta == 256
                   and c.plan.kernels[0].grid.task_mapping.tile_extents == (4,)
                   and _read(c.plan).load_packets_per_lane == 2),
                  key=lambda p: _read(p).independent_load_groups)


def test_issue_choices_keep_math_and_bytes_fixed(schedules):
    hw, _, lower = schedules
    first, second = _pair(lower)
    reads = [_read(p) for p in (first, second)]
    assert [a.independent_load_groups for a in reads] == [1, 2]
    assert reads[0] == replace(reads[1], independent_load_groups=1)
    assert first.kernels[0].live_values.fragment_words + 1 == second.kernels[0].live_values.fragment_words
    times = []
    for plan in (first, second):
        assert ProgramPlan.from_dict(plan.to_dict()) == plan
        result = evaluate_program_plan(plan, lower.operator_spec, hw, freeze.COLD)
        times.append(result.composition.timing.T_stream_chained_us)
        src, info = fold.emit_fold(plan, rows=997, width=4093)
        if info["load_issue_width"] == 2:
            assert info["complete_steps"] == 31 and "constexpr int k = 31;" in src
            assert src.index("values[packet] =") < src.index("mxc_arrive") < src.index("acc += fabsf(values")
        else:
            assert "mxc_arrive" not in src
    assert times[1] < times[0]
    assert evaluate_program_plan(first, lower.operator_spec, hw, freeze.COLD).composition.timing.T_stream_chained_us == times[0]


def test_undeclared_group_or_missing_wait_rejected(schedules):
    hw, aw, lower = schedules
    _, plan = _pair(lower)
    k = plan.kernels[0]
    ph, = k.loop_phases
    a = _read(plan)
    for kwargs in ({"independent_load_groups": 3}, {"load_packets_per_lane": 0},
                   {"direction": "write"}, {"is_indirect": True}):
        with pytest.raises(ValueError):
            replace(a, **kwargs)
    for broken in (
        replace(k, loop_phases=(replace(ph, edges=()),)),
        replace(k, loop_phases=(replace(ph, memory_accesses=(replace(a, load_packets_per_lane=3),)),)),
        replace(k, live_values=replace(k.live_values, fragment_words=1)),
    ):
        bad = replace(plan, kernels=(broken,), realization_obligations=())
        cert = verify_plan_legality(aw, bad, hw.hw, freeze.COLD)
        assert not cert.is_legal and any("packet" in v for v in cert.violations)
        with pytest.raises(ValueError, match="packet"):
            fold.emit_fold(bad, rows=997, width=4093)


def test_cross_wave_combines_are_necessary(schedules):
    hw, aw, lower = schedules
    plan = next(c.plan for c in lower.candidates
                if c.plan.kernels[0].grid.threads_per_cta == 512
                and c.plan.kernels[0].grid.task_mapping.tile_extents == (1,))
    k = plan.kernels[0]
    ph, = k.epilogue_phases
    assert [(i.op_class, i.count_per_wave) for i in ph.instructions] == [
        ("add", 6), ("shared_store", 1), ("shared_load", 8), ("add", 7)]
    assert ph.instructions[-1].active_waves_per_cta == 1
    assert verify_plan_legality(aw, plan, hw.hw, freeze.COLD).is_legal
    mutations = [replace(ph, barriers_per_iter=0)]
    for index in (1, 2, 3):
        mutations.append(replace(ph, instructions=ph.instructions[:index] + ph.instructions[index+1:]))
    for altered in mutations:
        bad = replace(plan, kernels=(replace(k, epilogue_phases=(altered,)),), realization_obligations=())
        cert = verify_plan_legality(aw, bad, hw.hw, freeze.COLD)
        assert not cert.is_legal and any("cross-wave" in v for v in cert.violations)
        with pytest.raises(ValueError):
            fold.emit_fold(bad, rows=997, width=4093)


def test_legacy_packet_serialization_stays_byte_identical():
    raw = gzip.decompress((DATA/"reduce_tail.json.gz").read_bytes())
    record = json.loads(raw)["records"][0]
    p = ProgramPlan.from_dict(record["evaluated"]["plan"])
    assert _read(p).load_packets_per_lane is None
    assert freeze.digest(freeze.encode(p.to_dict())) == record["plan_hash"]


def test_one_atom_cancellation_controls():
    data = json.loads((DATA / "precision/atom.json").read_bytes())
    assert data["isa"]["verified"] and data["isa"]["source_verified"]
    assert data["counts"]["mma"] == 1 and data["counts"]["spill_ops"] == 0
    pairs = data["rows"][:240]
    assert {(x[1], x[2]) for x in pairs} == {(i, j) for i in range(16) for j in range(16) if i != j}
    assert all(x[-2] == 0 and abs(x[-1]) == 2**-26 for x in pairs)
    assert all(x[-2] == x[-1] for x in data["rows"] if x[0] in ("one", "same"))
    assert np.count_nonzero([x[-1] > 0 for x in pairs]) == 64
