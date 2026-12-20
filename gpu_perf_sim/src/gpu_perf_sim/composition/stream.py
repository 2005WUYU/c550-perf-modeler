"""Inputs and event records for optional single-stream scheduling with SimPy."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence, Set
from dataclasses import asdict, dataclass, fields
from numbers import Real


def _duration(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real duration in microseconds")
    try:
        us = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the finite clock range") from exc
    if not math.isfinite(us) or us < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return us


@dataclass(frozen=True, slots=True)
class StreamCosts:
    """Host submission per kernel, transit, queued switch and one final sync."""

    submit_us: float
    transit_us: float
    queued_gap_us: float
    sync_us: float

    def __post_init__(self) -> None:
        for field in fields(self):
            object.__setattr__(self, field.name, _duration(getattr(self, field.name), field.name))


@dataclass(frozen=True, slots=True)
class StreamEvent:
    index: int
    submit_start_us: float
    submit_end_us: float
    arrival_us: float
    device_start_us: float
    device_end_us: float
    kernel_pure_us: float
    exposed_host_starvation_us: float
    exposed_cp_gap_us: float


@dataclass(frozen=True, slots=True)
class StreamTimeline:
    wall_us: float
    gpu_busy_us: float
    host_dispatch_total_us: float
    exposed_host_starvation_us: float
    exposed_cp_gap_us: float
    sync_tail_us: float
    costs: StreamCosts
    events: tuple[StreamEvent, ...]

    def to_dict(self) -> dict:
        record = asdict(self)
        record["events"] = list(record["events"])
        return record


def schedule_stream(kernel_pure_us: Sequence[float], costs: StreamCosts) -> StreamTimeline:
    """Submit each kernel once in order, then synchronize a nonempty stream.

    Use one pure duration per physical launch. Chained and graph replay times
    already include boundary charges. Submission can overlap earlier device
    work. The later of command arrival and queued readiness determines the
    exposed idle interval, with ties attributed to arrival (including transit).
    """
    if not isinstance(costs, StreamCosts):
        raise TypeError("costs must be StreamCosts")
    if isinstance(kernel_pure_us, (str, bytes, bytearray, Mapping, Set)):
        raise TypeError("kernel_pure_us must be an ordered sequence of durations")
    values = tuple(_duration(v, f"kernel_pure_us[{i}]") for i, v in enumerate(kernel_pure_us))
    from .simpy_stream import run_stream

    return run_stream(values, costs)
