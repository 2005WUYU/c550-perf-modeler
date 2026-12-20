"""Run the SimPy stream against the existing CPU timeline on synthetic cases.

Run from gpu_perf_sim with SimPy installed and PYTHONPATH=src:.. .
"""

import json
from random import Random

from gpu_perf_sim.composition.stream import StreamCosts, schedule_stream
from perf_modeler.core.host_device_timeline import (
    HostDeviceKernelEvent, HostDeviceTimelineConfig, simulate_ordered_stream_timeline,
)


def _cases(seed, count):
    yield (), StreamCosts(1, 2, 3, 4)
    yield (0, 0, 0), StreamCosts(0, 0, 0, 0)
    yield (2, 1), StreamCosts(3, 1, 1, 2)  # arrival and queued readiness tie
    yield (10, 0, 0), StreamCosts(0, 2, 3, 0)
    rng = Random(seed)
    for _ in range(count):
        costs = StreamCosts(*(rng.uniform(0, 12) for _ in range(4)))
        bodies = tuple(rng.uniform(0, 24) for _ in range(rng.randint(1, 32)))
        yield bodies, costs


def compare(seed=20261220, count=512):
    """Compare only shared output quantities at the reference precision."""
    metrics = (
        "gpu_busy_us", "host_dispatch_total_us", "exposed_host_starvation_us",
        "exposed_cp_gap_us", "sync_tail_us", "wall_us",
    )
    errors = dict.fromkeys(metrics, 0.0)
    launches = cases = 0
    for bodies, costs in _cases(seed, count):
        actual = schedule_stream(bodies, costs)
        config = HostDeviceTimelineConfig(
            driver_launch_host_us=costs.submit_us,
            python_dispatch_per_launch_us=0.0,
            aten_metadata_call_us=0.0,
            cp_queued_gap_us=costs.queued_gap_us,
            doorbell_transit_us=costs.transit_us,
            first_step_setup_us=0.0,
            token_sync_overhead_us=costs.sync_us,
        )
        reference = simulate_ordered_stream_timeline(
            [HostDeviceKernelEvent(body) for body in bodies], config,
        )
        if len(actual.events) != reference.num_launches:
            raise AssertionError(f"Launch count differs for case {cases}")
        for metric in metrics:
            ref_name = "predicted_wall_us" if metric == "wall_us" else metric
            expected = getattr(reference, ref_name)
            got = getattr(actual, metric)
            # The reference rounds each reported total to 0.001 us.
            if round(got, 3) != expected:
                raise AssertionError(f"Case {cases} {metric} got {got}, expected {expected}")
            errors[metric] = max(errors[metric], abs(got - expected))
        launches += len(actual.events)
        cases += 1
    return {
        "seed": seed, "cases": cases, "random_cases": count, "launches": launches,
        "matched_at_reference_precision_us": 0.001,
        "max_abs_delta_vs_rounded_reference_us": errors,
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
