"""Single-stream event and attribution invariants, exercised with optional SimPy."""
from dataclasses import FrozenInstanceError, replace
import json

import pytest

from gpu_perf_sim.composition.stream import StreamCosts, schedule_stream

@pytest.fixture
def simpy_runtime():
    pytest.importorskip("simpy")


def test_empty_stream_has_no_launch_or_sync(simpy_runtime):
    result = schedule_stream([], StreamCosts(1, 2, 3, 4))
    assert result.events == ()
    assert result.wall_us == result.gpu_busy_us == result.host_dispatch_total_us == 0
    assert result.exposed_host_starvation_us == result.exposed_cp_gap_us == result.sync_tail_us == 0


def test_queued_commands_overlap_host_dispatch_and_sync_once(simpy_runtime):
    costs = StreamCosts(submit_us=3, transit_us=2, queued_gap_us=1, sync_us=4)
    bodies = [8, 1, 2]
    result = schedule_stream(bodies, costs)
    assert [(e.index, e.submit_start_us, e.submit_end_us, e.arrival_us) for e in result.events] == [
        (0, 0, 3, 5), (1, 3, 6, 8), (2, 6, 9, 11),
    ]
    assert [(e.device_start_us, e.device_end_us) for e in result.events] == [(5, 13), (14, 15), (16, 18)]
    assert [(e.exposed_host_starvation_us, e.exposed_cp_gap_us) for e in result.events] == [
        (5, 0), (0, 1), (0, 1),
    ]
    assert result.host_dispatch_total_us == 9
    assert result.gpu_busy_us == 11
    assert result.wall_us == 5 + 11 + 2 + 4
    bodies[0] = 0
    snapshot = result.to_dict()
    assert json.loads(json.dumps(snapshot, allow_nan=False)) == snapshot
    snapshot["events"][0]["device_end_us"] = 0
    assert result.events[0].kernel_pure_us == 8
    assert result.events[0].device_end_us == 13
    with pytest.raises(FrozenInstanceError):
        result.wall_us = 0


@pytest.mark.parametrize("body,starvation,gap", [(1, 6, 0), (2, 5, 0), (3, 4, 1)])
def test_arrival_late_tied_or_early(simpy_runtime, body, starvation, gap):
    result = schedule_stream((body, 1), StreamCosts(3, 1, 1, 2))
    assert result.exposed_host_starvation_us == starvation
    assert result.exposed_cp_gap_us == gap
    assert result.wall_us == starvation + gap + body + 1 + 2


def test_zero_time_launch_still_has_a_fifo_position(simpy_runtime):
    result = schedule_stream((0, 0, 0), StreamCosts(0, 0, 0.125, 0.03125))
    assert [e.index for e in result.events] == [0, 1, 2]
    assert result.gpu_busy_us == 0
    assert result.wall_us == 0.28125


def test_overflow_during_execution_rejected(simpy_runtime):
    with pytest.raises(ValueError, match="finite"):
        schedule_stream([1e308, 1e308], StreamCosts(0, 0, 0, 0))


def test_input_order_and_explicit_costs_are_required():
    for invalid in ({1, 2}, {1: 2}, b"34", ""):
        with pytest.raises(TypeError, match="ordered sequence"):
            schedule_stream(invalid, StreamCosts(0, 0, 0, 0))
    with pytest.raises(TypeError, match="StreamCosts"):
        schedule_stream([], None)
    with pytest.raises(ValueError, match="submit_us"):
        StreamCosts(10**400, 0, 0, 0)


@pytest.mark.parametrize("bad", [True, "1", None, -0.01, float("nan"), float("inf"), -float("inf")])
def test_invalid_microseconds_never_enter_the_simulation(bad):
    costs = StreamCosts(0, 0, 0, 0)
    for name in ("submit_us", "transit_us", "queued_gap_us", "sync_us"):
        with pytest.raises((TypeError, ValueError), match=name):
            replace(costs, **{name: bad})
    with pytest.raises((TypeError, ValueError), match=r"kernel_pure_us\[1\]"):
        schedule_stream([0, bad], costs)
