"""Device timing for one capture of an ordered, single-device kernel chain."""

from __future__ import annotations

import math
from typing import Sequence

from ..op_sim.predict import GraphReplayEstimate, estimate_graph_replay
from ..op_sim.profile import CompiledProfile, HardwareProfile, compile_profile
from ..op_sim.specs import CompositionRecord, TimingBoundaries


def compose_serial_timing(
    records: Sequence[CompositionRecord],
    kernel_counts: Sequence[int],
    hw: HardwareProfile | CompiledProfile,
    *,
    work_mode: str | None = None,
    topology: str = "serial_chain",
) -> TimingBoundaries:
    """Price a single graph replay over already evaluated, nonoverlapping bodies.

    Each count is the number of physical kernel launches in its record. Callers
    must supply bodies evaluated with the same profile and matching entry state.
    Local graph, stream and standalone timings do not describe this new boundary.
    Stream submission and host scheduling are outside this calculation.
    """
    if not records or len(records) != len(kernel_counts):
        raise ValueError("Each record in a nonempty chain needs one kernel count")
    if any(not isinstance(r, CompositionRecord) for r in records):
        raise TypeError("Expected CompositionRecord entries")
    if any(type(n) is not int or n < 1 for n in kernel_counts):
        raise ValueError("Kernel counts must be positive integers")

    devices = {phase.device_id for r in records for phase in r.phases}
    bodies = [r.timing.T_kernel_pure_us for r in records]
    pure = None if None in bodies else math.fsum(b for b in bodies if b is not None)
    if pure is None:
        reason = "missing_kernel_pure_time"
    elif len(devices) > 1:
        reason = "unsupported_graph_device_count"
    elif not isinstance(topology, str) or topology.strip().lower() != "serial_chain":
        reason = "unsupported_graph_topology"
    elif work_mode is not None and (not isinstance(work_mode, str) or not work_mode.strip()):
        reason = "unsupported_graph_work_mode"
    else:
        reason = None

    if reason is None:
        replay = estimate_graph_replay(
            compile_profile(hw), pure, sum(kernel_counts), work_mode=work_mode, topology=topology
        )
    else:
        replay = GraphReplayEstimate(
            None, reason, limitations=(f"Serial graph replay unavailable ({reason}).",)
        )
    evidence = [e for r in records for e in r.timing.evidence_ids]
    evidence.extend(replay.evidence_ids)
    return TimingBoundaries(
        T_kernel_pure_us=pure,
        T_stream_chained_us=None,
        T_graph_replay_us=replay.total_us,
        T_standalone_event_us=None,
        graph_coverage=replay.coverage,
        graph_segments=1 if replay.total_us is not None else None,
        evidence_ids=tuple(dict.fromkeys(evidence)),
        limitations=replay.limitations,
    )
