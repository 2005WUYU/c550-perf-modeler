"""Single FIFO with overlapping submission, transport and execution, using SimPy."""

from __future__ import annotations

import math

from .stream import StreamCosts, StreamEvent, StreamTimeline


def run_stream(bodies: tuple[float, ...], costs: StreamCosts) -> StreamTimeline:
    """Execute validated inputs in microseconds. No per-launch device surcharge."""
    try:
        import simpy
    except ModuleNotFoundError as exc:
        if exc.name == "simpy":
            raise ModuleNotFoundError("Stream scheduling requires the 'stream' extra (simpy==4.1.1)") from exc
        raise

    env = simpy.Environment()
    queue = simpy.Store(env)
    events: list[StreamEvent] = []

    def delay(us):
        if not math.isfinite(env.now + us):
            raise ValueError("Timeline exceeds finite clock range")
        return env.timeout(us)

    def transport(index, start, submitted):
        yield delay(costs.transit_us)
        yield queue.put((index, start, submitted, env.now))

    def submit():
        for index in range(len(bodies)):
            start = env.now
            yield delay(costs.submit_us)
            env.process(transport(index, start, env.now))

    def execute():
        for index, duration in enumerate(bodies):
            previous = env.now
            gap = costs.queued_gap_us if index else 0.0
            ready = queue.get()
            # Command transit can overlap the preceding kernel and switch.
            yield env.all_of([ready, delay(gap)])
            sequence, start, submitted, arrival = ready.value
            if sequence != index:
                raise RuntimeError("FIFO order lost")
            begin = env.now
            yield delay(duration)
            late = arrival >= previous + gap
            events.append(StreamEvent(
                index, start, submitted, arrival, begin, env.now, duration,
                begin - previous if late else 0.0, 0.0 if late else gap,
            ))
        if bodies:
            yield delay(costs.sync_us)

    env.process(submit())
    env.run(until=env.process(execute()))
    return StreamTimeline(
        wall_us=env.now,
        gpu_busy_us=math.fsum(bodies),
        host_dispatch_total_us=events[-1].submit_end_us if events else 0.0,
        exposed_host_starvation_us=math.fsum(e.exposed_host_starvation_us for e in events),
        exposed_cp_gap_us=math.fsum(e.exposed_cp_gap_us for e in events),
        sync_tail_us=costs.sync_us if bodies else 0.0,
        costs=costs, events=tuple(events),
    )
