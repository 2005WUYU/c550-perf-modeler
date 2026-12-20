"""Check two synthetic steady-state schedules. No GPU measurements or model changes."""
import json
from math import isclose
from pathlib import Path

from gpu_perf_sim.op_sim.plans import DependencyEdge
from gpu_perf_sim.op_sim.scheduler import DAGNode, evaluate_repeated_dag
from tilesight.modeling._pipeline import periodic_schedule as ts


def _compare(name, nodes, edges, use_by_phase, expected):
    # The project routine measures recurrence, not resource reservations.
    # Supply the latter only to TileSight, explicitly for these two examples.
    latency = {node.node_id: node.steady_iter_latency_ns for node in nodes}
    if set(use_by_phase) != set(latency) or any(n.serial_stream_group for n in nodes):
        raise ValueError("Expected explicit reservations and no implicit stream dependencies")
    project = evaluate_repeated_dag(nodes, edges)["ii_recurrence_ns"]
    dag = ts.PeriodicDAG(
        phases=tuple(ts.Phase(key, ns, tuple(ts.ResourceUse(r, t) for r, t in use_by_phase[key]))
                     for key, ns in latency.items()),
        dependencies=tuple(
            ts.Dependency(e.src_id, e.dst_id, iteration_distance=e.iter_distance,
                          min_delay=latency[e.src_id] + (e.min_delay_ns or 0.0))
            for e in edges
        ),
    )
    config = ts.SearchConfig(strategy="exact", fixed_order_solver="difference")
    result = ts.schedule_periodic_dag(dag, config)
    if not result.search_complete:
        raise RuntimeError(f"{name}: incomplete resource order search")
    bounds = result.lower_bounds
    actual = (project, bounds.recurrence_ii, bounds.resource_ii, result.best.ii)
    if not all(isclose(x, y, abs_tol=1e-8) for x, y in zip(actual, expected, strict=True)):
        raise AssertionError((name, actual, expected))
    return dict(case=name, project_recurrence_ns=project,
                tilesight_recurrence_ns=bounds.recurrence_ii,
                tilesight_resource_bound_ns=bounds.resource_ii,
                tilesight_best_ii_ns=result.best.ii,
                phase_starts_ns=dict(result.best.phase_starts),
                search_complete=result.search_complete)


def main():
    # Each pair of phases needs a common exclusive resource. The maximum
    # per-resource demand alone cannot see that all three must serialize.
    triangle = _compare(
        "coupled_resources",
        tuple(DAGNode(p, "compute", 1.0, 1.0) for p in ("ab", "bc", "ca")),
        (),
        {p: [(r, 1.0) for r in p] for p in ("ab", "bc", "ca")},
        (0.0, 0.0, 2.0, 3.0),
    )
    # A cycle of delays (5+1) + (3+3) over two iterations gives II >= 6.
    # Both independent engines are reserved for only two units per iteration.
    cycle = _compare(
        "two_iteration_cycle",
        (DAGNode("x", "memory", 5.0, 5.0), DAGNode("y", "compute", 3.0, 3.0)),
        (DependencyEdge("x", "y", min_delay_ns=1.0),
         DependencyEdge("y", "x", iter_distance=2, min_delay_ns=3.0)),
        {"x": [("a", 2.0)], "y": [("b", 2.0)]},
        (6.0, 6.0, 2.0, 6.0),
    )
    print(json.dumps([triangle, cycle], indent=2, allow_nan=False))


if __name__ == "__main__":
    if not Path(ts.__file__).resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ImportError("Expected the pinned local TileSight module")
    main()
