"""Compose mathematical calls on a single device without importing a runtime."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

from ..analysis.affine_folds import proves_full_store
from ..op_sim.predict import predict_program_plan
from ..op_sim.profile import CompiledProfile, HardwareProfile, compile_profile
from ..op_sim.specs import ExecutionContext, PhaseResourceVector, TimingBoundaries
from ..search import SearchResult, simulate_workload
from ..spec import TensorView, WorkloadBinding, WorkloadSpec
from ..strategy.lowering import workload_to_operator_spec
from .cache import CacheEdge, carry_l2
from .timing import compose_serial_timing


@dataclass(frozen=True)
class SerialPrediction:
    """One local search per call. No claim about a deployed runtime or global optimum."""

    results: tuple[SearchResult, ...]
    contexts: tuple[ExecutionContext, ...]
    timing: TimingBoundaries
    kernel_pure_us: tuple[float, ...]
    phases: tuple[PhaseResourceVector, ...]
    peak_workspace_bytes: int
    peak_intermediate_bytes: int
    peak_transient_bytes: int
    limitations: tuple[str, ...]


def _lifetimes(specs: tuple[WorkloadSpec, ...]) -> dict[str, tuple[int, int, int]]:
    """Tensor identities are global to the sequence. Each output has one writer."""
    views: dict[str, TensorView] = {}
    written: dict[str, int] = {}
    live: dict[str, tuple[int, int, int]] = {}
    for index, spec in enumerate(specs):
        spec.validate()
        if spec.mesh.world_size != 1:
            raise ValueError("Serial composition requires one device")
        for t in spec.tensors:
            if (t.role == "inout" or t.base != t.name or t.origin_bits or
                    t.strides_bits is not None or t.required_space != "device"):
                raise ValueError(f"Expected independent packed contiguous device storage for {t.name!r}")
            old = views.get(t.name)
            if t.role == "output":
                if old is not None:
                    raise ValueError(f"Output {t.name!r} would overwrite an earlier allocation")
                written[t.name] = index
            elif old is not None:
                if replace(old, role=t.role) != t:
                    raise ValueError(f"Incompatible storage or view for {t.name!r}")
                if t.name in written:
                    live[t.name] = (written[t.name], index, t.storage_bytes_ceil())
            views[t.name] = t
    for name, (writer, _, _) in live.items():
        if not proves_full_store(specs[writer], name):
            raise ValueError(f"Cannot prove complete initialization of intermediate {name!r}")
    return live


def _output_version(result: SearchResult, name: str, size: int) -> int | None:
    """Require a single whole-allocation producer and an explicit write version."""
    plan = result.selected_evaluated_plan.plan
    writes = [
        a for kernel in plan.kernels for phase in kernel.all_phases for a in phase.memory_accesses
        if a.allocation_id == name and a.direction in ("write", "rmw")
    ]
    if len(writes) != 1:
        return None
    write = writes[0]
    rel = write.access_relation
    if (rel is None or rel.allocation_id != name or rel.storage_base != name
            or rel.origin_bits != 0 or write.direction != "write" or rel.allocation_version < 1
            or write.unique_bytes != size or write.allocated_bytes != size):
        return None
    return rel.allocation_version


def _bodies(result: SearchResult, compiled: CompiledProfile, ctx: ExecutionContext) -> tuple[float, ...]:
    selected = result.selected_evaluated_plan
    pure = selected.composition.timing.T_kernel_pure_us
    if selected.plan.num_kernels == 1:
        return (pure,)
    # Reuse the solver's kernel durations. Phase vectors alone omit dispatch
    # floors and are not a partition of the complete device time.
    op = workload_to_operator_spec(result.analyzed_workload)
    report = predict_program_plan(selected.plan, op, compiled, ctx)
    durations = tuple(k["kernel_pure_us"] for k in report["kernel_schedules"])
    if len(durations) != selected.plan.num_kernels or not math.isclose(
        math.fsum(durations), pure, rel_tol=1e-10, abs_tol=1e-10
    ):
        raise ValueError("Kernel durations do not reproduce the selected plan")
    return durations


def simulate_serial(
    workloads: Sequence[WorkloadSpec],
    hw: HardwareProfile | CompiledProfile,
    *,
    bindings: Sequence[WorkloadBinding | None] | None = None,
    evaluation_budget: int = 512,
    carry_outputs: bool = True,
    work_mode: str | None = None,
) -> SerialPrediction:
    """Price an ordered sequence of mathematical definitions as one capture.

    Inputs with the same tensor identity as an earlier output use its storage.
    Entry is cold. Only adjacent, versioned, fully resident outputs can transfer
    heat. Every intermediate requires a complete affine write proven with ISL.
    Calls are optimized locally for stream time, then priced without fusion.
    Workspaces are released at call completion.
    Non-final outputs used by later calls live through their last consumer.
    External inputs and terminal outputs are outside transient memory.
    """
    if not isinstance(workloads, Sequence) or isinstance(workloads, (str, bytes)):
        raise TypeError("Expected an ordered sequence of workloads")
    specs = tuple(workloads)
    if not specs:
        raise ValueError("Expected at least one workload")
    if type(carry_outputs) is not bool:
        raise TypeError("carry_outputs must be a boolean")
    bound = tuple(bindings) if bindings is not None else (None,) * len(specs)
    if len(bound) != len(specs):
        raise ValueError("Expected one binding per workload")
    live = _lifetimes(specs)
    # Charge each materialized intermediate once, including both endpoint calls.
    changes = [0] * (len(specs) + 1)
    for begin, end, size in live.values():
        changes[begin] += size
        changes[end + 1] -= size
    compiled = compile_profile(hw)
    steps, records, contexts, durations, phases = [], [], [], [], []
    gaps: list[str] = []
    active = peak_temp = peak_live = peak_total = 0
    offset = 0.0
    for i, (spec, binding) in enumerate(zip(specs, bound)):
        ctx = ExecutionContext(str(i), timing_mode="stream_amortized", cache_protocol="stage2_carried")
        edges = []
        for t in spec.tensors:
            if t.role != "input" or t.name not in live:
                continue
            writer, _, size = live[t.name]
            version = _output_version(steps[writer], t.name, size)
            if version is None:
                raise ValueError(f"Cannot verify the physical write to intermediate {t.name!r}")
            if not carry_outputs or writer != i - 1:
                gaps.append(f"{i}:{t.name}:cold_assumption")
                continue
            edges.append(CacheEdge(t.name, t.name, version, (0, size), (0, size)))
        if edges:
            transfer = carry_l2(records[-1].l2, ctx, edges)
            ctx = transfer.context
            gaps.extend(f"{i}:{reason}" for reason in transfer.limitations)
        result = simulate_workload(
            spec, compiled, ctx, binding=binding, evaluation_budget=evaluation_budget
        )
        selected = result.selected_evaluated_plan
        if selected is None or selected.composition.timing.T_kernel_pure_us is None:
            raise ValueError(f"Call {i} has no priced plan: {result.operator_result.limitations}")
        record = selected.composition
        steps.append(result)
        contexts.append(ctx)
        records.append(record)
        durations.extend(_bodies(result, compiled, ctx))
        phases.extend(
            replace(p, kernel_id=f"{i}/{p.kernel_id}", phase_id=f"{i}/{p.phase_id}",
                    start_us=p.start_us + offset) for p in record.phases
        )
        offset += record.timing.T_kernel_pure_us
        active += changes[i]
        peak_temp = max(peak_temp, record.peak_workspace_bytes)
        peak_live = max(peak_live, active)
        peak_total = max(peak_total, active + record.peak_workspace_bytes)
    timing = compose_serial_timing(
        records, [r.selected_evaluated_plan.plan.num_kernels for r in steps],
        compiled, work_mode=work_mode,
    )
    return SerialPrediction(
        tuple(steps), tuple(contexts), timing, tuple(durations), tuple(phases),
        peak_temp, peak_live, peak_total, tuple(gaps) + timing.limitations,
    )
