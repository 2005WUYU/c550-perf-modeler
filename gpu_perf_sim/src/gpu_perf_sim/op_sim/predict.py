"""End-to-end operator plan evaluation, Stage-2 composition contract, and strategy selection."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
import hashlib
import itertools
import json
import math
import re
import threading
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple, Union

from gpu_perf_sim.op_sim.bounds import (
    canonicalize_dtype,
    compute_empirical_reference,
    compute_strict_bounds,
    extract_canonical_dtypes_from_label,
)
from gpu_perf_sim.op_sim.compute import estimate_phase_compute_service, lookup_staged_transfer_mode
from gpu_perf_sim.op_sim.memory import (
    L2CacheState,
    build_initial_l2_cache_state,
    build_initial_warm_l2_budget,
    compute_l2_cache_interface,
    estimate_phase_memory_service,
    make_cohort_memory_estimator,
    prepare_phase_memory_service,
    transition_l2_cache_state,
    validate_warm_cache_protocol,
)
from gpu_perf_sim.op_sim.plans import (
    VALID_COVERAGE_STATUSES,
    DependencyEdge,
    GridPlan,
    InstructionGroup,
    KernelPlan,
    LiveValueEstimate,
    LoopPhase,
    MemoryAccess,
    ProgramPlan,
    ServiceEstimate,
)
from gpu_perf_sim.op_sim.profile import (
    CompiledGraphReplayModel,
    CompiledProfile,
    HardwareProfile,
    context_digest,
    ensure_compiled_profile,
)
from gpu_perf_sim.op_sim.residency import ResidencyResult, evaluate_residency
from gpu_perf_sim.op_sim.scheduler import (
    _extract_launch_floors_ns,
    _lookup_grid_dispatch_ns,
    build_phase_resource_vectors,
    estimate_kernel_launch_and_dispatch_ns,
    schedule_loop_phase,
    schedule_program_plan,
)
from gpu_perf_sim.op_sim.specs import (
    SUPPORTED_TIMING_MODES,
    BoundCertificate,
    CompositionRecord,
    EvaluatedProgramPlan,
    ExecutionContext,
    L2CacheInterface,
    OperatorResult,
    OperatorSpec,
    PhaseResourceVector,
    PlanSummary,
    ResourceSummary,
    TemporaryAllocation,
    TensorGuarantee,
    TensorRequirement,
    TimingBoundaries,
    dtype_bitwidth,
)


@dataclass(frozen=True)
class PredictionResult:
    """Compact prediction record retained for compatibility."""

    lower_bound_us: float
    predicted_stream_us: float
    predicted_standalone_us: float
    bottleneck: str


@dataclass(frozen=True)
class OutputReadinessEvent:
    """Full output readiness provenance preserving `(device_id, kernel_id, phase_id, version)`."""

    tensor_name: str
    device_id: Any
    kernel_id: Optional[str]
    phase_id: Optional[str]
    version: int
    qualified_phase_id: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tensor_name": self.tensor_name,
            "device_id": self.device_id,
            "kernel_id": self.kernel_id,
            "phase_id": self.phase_id,
            "version": self.version,
            "qualified_phase_id": self.qualified_phase_id,
        }


@dataclass(frozen=True)
class NumericPlanScore:
    """Compact full-physics numeric evaluation record for fast candidate search and report materialization."""

    plan_id: str
    operator_id: str
    strategy_family: str
    execution_provenance: str
    plan_digest: str
    operator_digest: str
    profile_digest: str
    context_digest: str
    realization_mode: str
    mode: str
    timing_mode: str
    support_status: str
    coverage_status: str
    evidence_status: str
    T_kernel_pure_us: Optional[float]
    T_body_us: float
    T_full_us: float
    T_graph_replay_us: Optional[float]
    predicted_total_us: Optional[float]
    device_body_us: float
    boundary_overhead_us: Optional[float]
    body_boundary_overhead_us: float
    full_boundary_overhead_us: float
    occupancy_sensitivity_interval_us: Optional[Tuple[float, float]]
    T_body_occupancy_sensitivity_interval_us: Tuple[float, float]
    T_full_occupancy_sensitivity_interval_us: Tuple[float, float]
    compute_time_us: float
    memory_time_us: float
    dependency_time_us: float
    hbm_read_bytes: int
    hbm_write_bytes: int
    l2_service_bytes: int
    shared_service_bytes: int
    peak_workspace_bytes: int
    per_device_peak_workspace_bytes: Tuple[Tuple[Any, int], ...]
    declared_scratch_allocated_bytes: int
    kernel_launches: int
    peak_active_blocks_per_cu: int
    peak_active_waves_per_cu: int
    dominant_bottleneck: str
    limiting_resources: Tuple[str, ...]
    input_l2_warm_bytes_applied: Mapping[str, int]
    graph_coverage: str
    graph_segments: Optional[Any]
    timing_limitations: Tuple[str, ...]
    evidence_ids: Tuple[str, ...]
    _internal_payload: Any = field(default=None, repr=False, compare=False)


_COVERAGE_RANK: Dict[str, int] = {st: idx for idx, st in enumerate(VALID_COVERAGE_STATUSES)}
_EVENT_INT_SUFFIX_RE = re.compile(r"^(?:[A-Za-z_]+)?(\d+)$")
_DIGEST_CACHE_LOCK = threading.RLock()
_PLAN_DIGEST_CACHE: Dict[Tuple[Any, ...], str] = {}
_KERNEL_BODY_DIGEST_CACHE: Dict[Tuple[Any, ...], str] = {}
_OPERATOR_DIGEST_CACHE: Dict[Tuple[Any, ...], str] = {}
_WORKSPACE_SCRATCH_CACHE: Dict[Tuple[Any, ...], Tuple[int, Tuple[Tuple[Any, int], ...], int]] = {}


def _kernel_body_digest(kp: KernelPlan) -> str:
    body_key = (kp.grid, kp.prologue_phases, kp.loop_phases, kp.epilogue_phases)
    with _DIGEST_CACHE_LOCK:
        cached = _KERNEL_BODY_DIGEST_CACHE.get(body_key)
        if cached is not None:
            return cached
    digest = hashlib.sha256(repr(body_key).encode("utf-8")).hexdigest()
    with _DIGEST_CACHE_LOCK:
        if len(_KERNEL_BODY_DIGEST_CACHE) >= 2048:
            _KERNEL_BODY_DIGEST_CACHE.clear()
        _KERNEL_BODY_DIGEST_CACHE[body_key] = digest
    return digest


def _plan_digest(plan: ProgramPlan) -> str:
    """Compute value-based deterministic SHA-256 digest of a `ProgramPlan` across every structural field."""
    if not isinstance(plan, ProgramPlan):
        raise TypeError(f"Expected ProgramPlan, got {type(plan).__name__}")
    meta_canon = (
        json.dumps(dict(plan.metadata), sort_keys=True, separators=(",", ":"), allow_nan=False)
        if plan.metadata
        else ""
    )
    if (
        not meta_canon
        and not plan.temporary_allocations
        and not plan.output_producer_events
        and not plan.realization_obligations
        and len(plan.kernels) == 1
    ):
        kp0 = plan.kernels[0]
        lv0 = kp0.live_values
        body_d0 = _kernel_body_digest(kp0)
        preimage_1k = (
            f"1k|{plan.plan_id}|{plan.operator_id}|{plan.strategy_family}|{plan.execution_provenance}|"
            f"{kp0.kernel_id}|{kp0.role}|{body_d0}|{lv0!r}|"
            f"{kp0.scratch_read_bytes}|{kp0.scratch_write_bytes}|{kp0.execution_provenance}|{kp0.produced_tensors!r}|"
            f"{plan.realization_obligations!r}"
        )
        return hashlib.sha256(preimage_1k.encode("utf-8")).hexdigest()

    if not meta_canon:
        fast_key = (
            plan.plan_id,
            plan.operator_id,
            plan.strategy_family,
            plan.execution_provenance,
            plan.kernels,
            plan.temporary_allocations,
            plan.output_producer_events,
            plan.realization_obligations,
        )
        with _DIGEST_CACHE_LOCK:
            cached = _PLAN_DIGEST_CACHE.get(fast_key)
            if cached is not None:
                return cached
        kernels_sig = tuple(
            (
                kp.kernel_id,
                kp.role,
                _kernel_body_digest(kp),
                kp.live_values,
                kp.scratch_read_bytes,
                kp.scratch_write_bytes,
                kp.execution_provenance,
                kp.produced_tensors,
            )
            for kp in plan.kernels
        )
        struct_preimage = repr(
            (
                plan.plan_id,
                plan.operator_id,
                plan.strategy_family,
                plan.execution_provenance,
                kernels_sig,
                plan.temporary_allocations,
                plan.output_producer_events,
                plan.realization_obligations,
                meta_canon,
            )
        )
        digest = hashlib.sha256(struct_preimage.encode("utf-8")).hexdigest()
        with _DIGEST_CACHE_LOCK:
            if len(_PLAN_DIGEST_CACHE) >= 2048:
                _PLAN_DIGEST_CACHE.clear()
            _PLAN_DIGEST_CACHE[fast_key] = digest
        return digest

    kernels_sig_meta = tuple(
        (
            kp.kernel_id,
            kp.role,
            _kernel_body_digest(kp),
            kp.live_values,
            kp.scratch_read_bytes,
            kp.scratch_write_bytes,
            kp.execution_provenance,
            kp.produced_tensors,
        )
        for kp in plan.kernels
    )
    struct_preimage_meta = repr(
        (
            plan.plan_id,
            plan.operator_id,
            plan.strategy_family,
            plan.execution_provenance,
            kernels_sig_meta,
            plan.temporary_allocations,
            plan.output_producer_events,
            plan.realization_obligations,
            meta_canon,
        )
    )
    return hashlib.sha256(struct_preimage_meta.encode("utf-8")).hexdigest()


def _operator_digest(op: OperatorSpec) -> str:
    """Compute value-based deterministic SHA-256 digest of an `OperatorSpec`."""
    if not isinstance(op, OperatorSpec):
        raise TypeError(f"Expected OperatorSpec, got {type(op).__name__}")
    fast_op_key: Optional[Tuple[Any, ...]] = None
    try:
        params_tup = tuple(sorted((str(k), v) for k, v in op.params.items()))
        hash(params_tup)
        fast_op_key = (
            op.operator_id,
            op.family,
            op.tensors,
            op.numerical_contract,
            op.compulsory_flops,
            op.compulsory_read_bytes,
            op.compulsory_write_bytes,
            params_tup,
        )
    except TypeError:
        fast_op_key = None

    if fast_op_key is not None:
        with _DIGEST_CACHE_LOCK:
            cached = _OPERATOR_DIGEST_CACHE.get(fast_op_key)
            if cached is not None:
                return cached
        canonical = json.dumps(op.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        with _DIGEST_CACHE_LOCK:
            if len(_OPERATOR_DIGEST_CACHE) >= 512:
                _OPERATOR_DIGEST_CACHE.clear()
            _OPERATOR_DIGEST_CACHE[fast_op_key] = digest
        return digest

    canonical = json.dumps(op.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _dedup_strings(items: Sequence[str]) -> Tuple[str, ...]:
    if not items:
        return ()
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        s = item if (isinstance(item, str) and item and item[0] > " " and item[-1] > " ") else str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _worst_coverage(statuses: Sequence[str]) -> str:
    if not statuses:
        return "covered"
    best_st = "covered"
    best_rk = -1
    for st in statuses:
        rk = _COVERAGE_RANK.get(st, 0)
        if rk > best_rk:
            best_rk = rk
            best_st = st
    return best_st


def _coverage_to_evidence_status(
    coverage_status: str,
    *,
    externally_validated: bool = False,
) -> str:
    if coverage_status == "unsupported":
        return "unsupported"
    if coverage_status == "covered":
        return "validated" if externally_validated else "interpolated"
    if coverage_status == "interpolated":
        return "interpolated"
    if coverage_status in (
        "extrapolated",
        "analytical_fallback",
        "quarantined_fallback",
        "insufficient_evidence",
    ):
        return "extrapolated"
    return "extrapolated"


def _device_sort_key(dev_id: Any) -> Tuple[int, Any]:
    if isinstance(dev_id, int) and not isinstance(dev_id, bool):
        return (0, dev_id)
    return (1, str(dev_id))


def _build_plan_event_timeline_map(plan: Optional[ProgramPlan]) -> Dict[str, int]:
    if plan is None:
        return {}
    timeline: Dict[str, int] = {
        "start": 0,
        "entry": 0,
        "plan_start": 0,
    }
    phase_idx = 0
    for kp in plan.kernels:
        k_start = phase_idx
        timeline.setdefault(kp.kernel_id, k_start)
        timeline[f"{kp.kernel_id}:start"] = k_start
        timeline[f"before_{kp.kernel_id}"] = k_start
        for ph in kp.all_phases:
            timeline[ph.phase_id] = phase_idx
            timeline[f"{ph.phase_id}:start"] = phase_idx
            timeline[f"before_{ph.phase_id}"] = phase_idx
            timeline[f"{kp.kernel_id}:{ph.phase_id}"] = phase_idx
            timeline[f"{kp.kernel_id}:{ph.phase_id}:start"] = phase_idx
            timeline[f"{ph.phase_id}:end"] = phase_idx + 1
            timeline[f"after_{ph.phase_id}"] = phase_idx + 1
            timeline[f"{kp.kernel_id}:{ph.phase_id}:end"] = phase_idx + 1
            timeline[f"after_{kp.kernel_id}:{ph.phase_id}"] = phase_idx + 1
            phase_idx += 1
        if phase_idx == k_start:
            phase_idx += 1
        timeline[f"{kp.kernel_id}:end"] = phase_idx
        timeline[f"after_{kp.kernel_id}"] = phase_idx
    end_coord = max(1, phase_idx)
    timeline["end"] = end_coord
    timeline["exit"] = end_coord
    timeline["plan_end"] = end_coord
    return timeline


def resolve_allocation_event_coord(
    event: Any,
    timeline: Mapping[str, int],
    *,
    symbolic_fallback_map: Optional[Mapping[str, int]] = None,
) -> int:
    """Resolve an integer or string temporary-allocation event marker onto a canonical timeline coordinate."""
    if isinstance(event, bool):
        raise TypeError("TemporaryAllocation event marker cannot be bool")
    if isinstance(event, int):
        if event < 0:
            raise ValueError(f"TemporaryAllocation event int must be >= 0, got {event!r}")
        return int(event)
    if isinstance(event, str) and event:
        if event in timeline:
            return int(timeline[event])
        m = _EVENT_INT_SUFFIX_RE.match(event)
        if m is not None:
            return int(m.group(1))
        if not timeline and symbolic_fallback_map is not None and event in symbolic_fallback_map:
            return int(symbolic_fallback_map[event])
        raise ValueError(
            f"Unrecognized TemporaryAllocation event marker {event!r}; not present in ProgramPlan timeline"
        )
    raise ValueError(f"TemporaryAllocation event must be nonnegative int or non-empty str, got {event!r}")


def resolve_temporary_allocation_intervals(
    allocs: Sequence[TemporaryAllocation],
    plan: Optional[ProgramPlan] = None,
) -> List[Tuple[TemporaryAllocation, int, int]]:
    """Resolve `(TemporaryAllocation, acquire_order, release_order)` with unified int/str semantics and strict order checks."""
    timeline = _build_plan_event_timeline_map(plan)
    symbolic_fallback: Optional[Dict[str, int]] = None
    if not timeline:
        unresolved_strs: Set[str] = set()
        for a in allocs:
            for ev in (a.acquire_event, a.release_event):
                if isinstance(ev, str) and _EVENT_INT_SUFFIX_RE.match(ev) is None:
                    unresolved_strs.add(ev)
        if unresolved_strs:
            symbolic_fallback = {tok: idx for idx, tok in enumerate(sorted(unresolved_strs))}

    normalized: List[Tuple[TemporaryAllocation, int, int]] = []
    for a in allocs:
        acq = resolve_allocation_event_coord(a.acquire_event, timeline, symbolic_fallback_map=symbolic_fallback)
        rel = resolve_allocation_event_coord(a.release_event, timeline, symbolic_fallback_map=symbolic_fallback)
        if rel < acq:
            raise ValueError(
                f"Reversed TemporaryAllocation interval for {a.allocation_id!r}: "
                f"release_event {a.release_event!r} (order={rel}) precedes "
                f"acquire_event {a.acquire_event!r} (order={acq})"
            )
        normalized.append((a, acq, rel))
    return normalized


def _normalize_device_temp_events(
    allocs: Sequence[TemporaryAllocation],
    plan: Optional[ProgramPlan] = None,
) -> List[Tuple[TemporaryAllocation, int, int]]:
    return resolve_temporary_allocation_intervals(allocs, plan=plan)


def _compute_storage_region_interval_union_peak(
    temporary_allocations: Sequence[TemporaryAllocation],
    plan: Optional[ProgramPlan] = None,
) -> Tuple[int, Tuple[Tuple[Any, int], ...]]:
    """Compute exact per-device storage-region liveness-interval union peak:

        W_peak_d = max_t | union_{a in A_d(t)} StorageRegion(a) |
    """
    alloc_seq = tuple(temporary_allocations)
    if not alloc_seq:
        return 0, ()

    by_device: Dict[Any, List[TemporaryAllocation]] = {}
    for a in alloc_seq:
        by_device.setdefault(a.device_id, []).append(a)

    per_device_peaks: List[Tuple[Any, int]] = []
    for dev_id in sorted(by_device.keys(), key=_device_sort_key):
        dev_allocs = _normalize_device_temp_events(by_device[dev_id], plan=plan)
        coords: Set[int] = set()
        instant_points: Set[int] = set()
        for a, acq, rel in dev_allocs:
            if a.aligned_bytes <= 0:
                continue
            coords.add(acq)
            coords.add(rel)
            if acq == rel:
                instant_points.add(acq)

        sorted_coords = sorted(coords)
        peak_d = 0

        for idx in range(len(sorted_coords) - 1):
            t_lo = sorted_coords[idx]
            t_hi = sorted_coords[idx + 1]
            region_sizes: Dict[str, int] = {}
            for a, acq, rel in dev_allocs:
                if a.aligned_bytes <= 0:
                    continue
                if acq <= t_lo and t_hi <= rel and acq < rel:
                    prev_sz = region_sizes.get(a.storage_region, 0)
                    if a.aligned_bytes > prev_sz:
                        region_sizes[a.storage_region] = a.aligned_bytes
            cur_union = sum(region_sizes.values())
            if cur_union > peak_d:
                peak_d = cur_union

        for pt in sorted(instant_points):
            region_sizes_pt: Dict[str, int] = {}
            for a, acq, rel in dev_allocs:
                if a.aligned_bytes <= 0:
                    continue
                if (acq <= pt < rel) or (acq == pt and rel == pt):
                    prev_sz = region_sizes_pt.get(a.storage_region, 0)
                    if a.aligned_bytes > prev_sz:
                        region_sizes_pt[a.storage_region] = a.aligned_bytes
            cur_union_pt = sum(region_sizes_pt.values())
            if cur_union_pt > peak_d:
                peak_d = cur_union_pt

        per_device_peaks.append((dev_id, peak_d))

    overall_peak = max((w for _, w in per_device_peaks), default=0)
    return overall_peak, tuple(per_device_peaks)


def compute_peak_workspace_liveness(
    plan: ProgramPlan,
    op: Optional[OperatorSpec] = None,
    *,
    default_device_id: Any = "gpu:0",
) -> Tuple[int, Tuple[Tuple[Any, int], ...]]:
    """Compute non-cumulative peak workspace capacity (`bytes`) and per-device peaks.

    - When `plan.temporary_allocations` is populated, evaluates the exact storage-region
      lifetime-interval union `W_peak_d = max_t | union_{a in A_d(t)} StorageRegion(a) |`.
    - For legacy plans without `plan.temporary_allocations`, computes the deduplicated
      non-cumulative capacity across unique scratch `allocation_id`s (NEVER summing
      `total_scratch_read_bytes` or `total_scratch_write_bytes`).
    """
    if plan.temporary_allocations:
        return _compute_storage_region_interval_union_peak(plan.temporary_allocations, plan=plan)

    input_names = {t.name for t in op.inputs} if op is not None else set()
    output_names = {t.name for t in op.outputs} if op is not None else set()
    state_names = {t.name for t in op.persistent_states} if op is not None else set()

    explicit_alloc_caps: Dict[str, int] = {}
    explicit_first_step: Dict[str, int] = {}
    explicit_last_step: Dict[str, int] = {}
    max_single_implicit_bytes = 0
    step_idx = 0

    for kp in plan.kernels:
        k_has_explicit_r = False
        k_has_explicit_w = False
        for ph in kp.all_phases:
            for acc in ph.memory_accesses:
                if acc.direction in ("shared_read", "shared_write") or acc.access_role == "reduction_shared":
                    continue
                if acc.allocation_ownership in ("input", "output", "persistent_state"):
                    continue
                if acc.allocation_ownership == "scratch":
                    is_scratch = True
                else:
                    is_scratch = acc.access_role == "scratch" or (
                        acc.access_role == "metadata"
                        and acc.allocation_ownership == "unspecified"
                        and acc.allocation_id not in input_names
                        and acc.allocation_id not in output_names
                        and acc.allocation_id not in state_names
                    )
                if not is_scratch:
                    continue

                cap_b = max(int(acc.allocated_bytes or 0), int(acc.unique_bytes))
                aid = acc.allocation_id
                if cap_b > explicit_alloc_caps.get(aid, 0):
                    explicit_alloc_caps[aid] = cap_b
                if aid not in explicit_first_step:
                    explicit_first_step[aid] = step_idx
                explicit_last_step[aid] = step_idx

                if acc.direction in ("read", "rmw", "staged_global_to_shared"):
                    k_has_explicit_r = True
                if acc.direction in ("write", "rmw"):
                    k_has_explicit_w = True
            step_idx += 1

        if not explicit_alloc_caps:
            if kp.scratch_read_bytes > 0 and not k_has_explicit_r:
                max_single_implicit_bytes = max(max_single_implicit_bytes, int(kp.scratch_read_bytes))
            if kp.scratch_write_bytes > 0 and not k_has_explicit_w:
                max_single_implicit_bytes = max(max_single_implicit_bytes, int(kp.scratch_write_bytes))

    if explicit_alloc_caps:
        if len(explicit_alloc_caps) == 1:
            only_cap = next(iter(explicit_alloc_caps.values()))
            if only_cap > 0:
                return only_cap, ((default_device_id, only_cap),)
            return 0, ()
        synth_temps = [
            TemporaryAllocation(
                allocation_id=aid,
                device_id=default_device_id,
                aligned_bytes=cap_b,
                storage_region=aid,
                acquire_event=explicit_first_step[aid],
                release_event=explicit_last_step[aid] + 1,
            )
            for aid, cap_b in explicit_alloc_caps.items()
            if cap_b > 0
        ]
        peak_b, per_dev = _compute_storage_region_interval_union_peak(synth_temps)
        return peak_b, per_dev

    if max_single_implicit_bytes > 0:
        return max_single_implicit_bytes, ((default_device_id, max_single_implicit_bytes),)
    return 0, ()


def resolve_output_readiness_events(
    plan: ProgramPlan,
    op: OperatorSpec,
    ordered_phase_ids_by_kernel: Sequence[Tuple[str, Sequence[str]]],
    *,
    device_id: Any = "gpu:0",
) -> Dict[str, OutputReadinessEvent]:
    """Resolve full `(device_id, kernel_id, phase_id, version)` readiness provenance for each output tensor."""
    ordered_pairs: List[Tuple[str, str]] = [
        (str(kid), str(pid))
        for kid, pids in ordered_phase_ids_by_kernel
        for pid in pids
    ]
    last_pair: Tuple[Optional[str], Optional[str]] = (
        ordered_pairs[-1] if ordered_pairs else (plan.kernels[-1].kernel_id if plan.kernels else None, None)
    )
    phase_ids_by_kernel_map: Dict[str, Tuple[str, ...]] = {
        str(kid): tuple(str(p) for p in pids)
        for kid, pids in ordered_phase_ids_by_kernel
    }

    explicit_event_by_tensor: Dict[str, Tuple[str, str]] = {}
    for t_name, k_id, p_id in plan.output_producer_events:
        explicit_event_by_tensor[str(t_name)] = (str(k_id), str(p_id))

    write_phase_by_kernel_and_alloc: Dict[Tuple[str, str], str] = {}
    write_pair_global_by_alloc: Dict[str, Tuple[str, str]] = {}
    write_version_by_alloc: Dict[str, int] = {}
    produced_kernel_by_tensor: Dict[str, str] = {}

    for kp in plan.kernels:
        for pt in kp.produced_tensors:
            produced_kernel_by_tensor[str(pt)] = kp.kernel_id
        for ph in kp.all_phases:
            for acc in ph.memory_accesses:
                if acc.direction in ("write", "rmw"):
                    write_phase_by_kernel_and_alloc[(kp.kernel_id, acc.allocation_id)] = ph.phase_id
                    write_pair_global_by_alloc[acc.allocation_id] = (kp.kernel_id, ph.phase_id)
                    write_version_by_alloc[acc.allocation_id] = write_version_by_alloc.get(acc.allocation_id, 0) + 1

    events_map: Dict[str, OutputReadinessEvent] = {}
    for out_t in op.outputs:
        tname = out_t.name
        ver = max(1, write_version_by_alloc.get(tname, 1)) if (ordered_pairs or plan.kernels) else 0
        resolved_kid: Optional[str] = None
        resolved_pid: Optional[str] = None

        if tname in explicit_event_by_tensor:
            resolved_kid, resolved_pid = explicit_event_by_tensor[tname]
        else:
            prod_kid = produced_kernel_by_tensor.get(tname)
            if prod_kid is not None:
                resolved_kid = prod_kid
                if (prod_kid, tname) in write_phase_by_kernel_and_alloc:
                    resolved_pid = write_phase_by_kernel_and_alloc[(prod_kid, tname)]
                else:
                    k_pids = phase_ids_by_kernel_map.get(prod_kid, ())
                    if k_pids:
                        resolved_pid = k_pids[-1]
            if resolved_pid is None and tname in write_pair_global_by_alloc:
                resolved_kid, resolved_pid = write_pair_global_by_alloc[tname]
            if resolved_pid is None:
                resolved_kid, resolved_pid = last_pair

        qual_pid = (
            f"{resolved_kid}:{resolved_pid}"
            if (resolved_kid is not None and resolved_pid is not None)
            else resolved_pid
        )
        events_map[tname] = OutputReadinessEvent(
            tensor_name=tname,
            device_id=device_id,
            kernel_id=resolved_kid,
            phase_id=resolved_pid,
            version=ver,
            qualified_phase_id=qual_pid,
        )

    return events_map


def resolve_output_ready_phase_ids(
    plan: ProgramPlan,
    op: OperatorSpec,
    ordered_phase_ids_by_kernel: Sequence[Tuple[str, Sequence[str]]],
    *,
    device_id: Any = "gpu:0",
) -> Dict[str, Optional[str]]:
    """Resolve each output tensor's producer `ready_phase_id`, disambiguating with `kernel_id:phase_id` whenever `phase_id` collides across kernels."""
    events_map = resolve_output_readiness_events(
        plan,
        op,
        ordered_phase_ids_by_kernel,
        device_id=device_id,
    )
    kernels_per_phase_id: Dict[str, Set[str]] = {}
    for kid, pids in ordered_phase_ids_by_kernel:
        for pid in pids:
            kernels_per_phase_id.setdefault(str(pid), set()).add(str(kid))

    ready_map: Dict[str, Optional[str]] = {}
    for tname, ev in events_map.items():
        if ev.phase_id is None:
            ready_map[tname] = None
        elif len(kernels_per_phase_id.get(ev.phase_id, set())) > 1 and ev.kernel_id is not None:
            ready_map[tname] = f"{ev.kernel_id}:{ev.phase_id}"
        else:
            ready_map[tname] = ev.phase_id
    return ready_map


def _resolve_kernel_compiled_entry(
    compiled_resources_by_kernel: Optional[Mapping[Any, Any]],
    kernel_id: str,
    kernel_index: int,
) -> Optional[Dict[str, Any]]:
    if compiled_resources_by_kernel is None:
        return None
    if not isinstance(compiled_resources_by_kernel, Mapping):
        raise TypeError("compiled_resources_by_kernel must be a mapping or None")
    for candidate_key in (kernel_id, kernel_index, str(kernel_index)):
        if candidate_key in compiled_resources_by_kernel:
            entry = compiled_resources_by_kernel[candidate_key]
            if entry is None:
                return None
            if not isinstance(entry, Mapping):
                raise TypeError(f"compiled_resources_by_kernel[{candidate_key!r}] must be a mapping or None")
            return dict(entry)
    return None


def _evaluate_residency_memoized(
    eff_grid: GridPlan,
    lv: LiveValueEstimate,
    comp: CompiledProfile,
    k_comp: Optional[Mapping[str, Any]],
) -> ResidencyResult:
    comp_tuple = (
        tuple(sorted((str(k), v) for k, v in k_comp.items() if not isinstance(v, (dict, list))))
        if k_comp is not None
        else None
    )
    if k_comp is not None and any(isinstance(v, (dict, list)) for v in k_comp.values()):
        return evaluate_residency(eff_grid, lv, comp.hw, compiled_resources=k_comp)

    res_key = (
        eff_grid.threads_per_cta,
        eff_grid.residency_limit,
        lv,
        comp_tuple,
    )
    cached = comp.memo.get_readonly(comp.memo.residency, res_key)
    if cached is not None:
        return cached
    res = evaluate_residency(eff_grid, lv, comp.hw, compiled_resources=k_comp)
    return comp.memo.put_readonly(comp.memo.residency, res_key, res)


def _estimate_compute_phase_memoized(
    ph: LoopPhase,
    eff_grid: GridPlan,
    b_eff: int,
    comp: CompiledProfile,
) -> ServiceEstimate:
    inst_ids_set = {g.group_id for g in ph.instructions}
    inst_key = tuple(
        (
            g.group_id,
            g.op_class,
            g.count_per_wave,
            g.unit_kind,
            g.dtype,
            g.dependency_depth,
            g.active_waves_per_cta,
        )
        for g in ph.instructions
    )
    comp_d0_edges_key = tuple(
        (e.src_id, e.dst_id, e.min_delay_ns)
        for e in ph.edges
        if e.iter_distance == 0 and e.src_id in inst_ids_set and e.dst_id in inst_ids_set
    )
    is_nonempty = eff_grid.productive_ctas > 0 and ph.iterations > 0
    comp_key = (
        is_nonempty,
        eff_grid.threads_per_cta,
        eff_grid.active_predicate_fraction,
        ph.recomputation_multiplier,
        ph.barriers_per_iter,
        ph.barrier_waves,
        ph.shuffles_per_iter,
        ph.shuffle_instruction_count,
        ph.shuffle_dependency_depth,
        ph.shuffle_width,
        inst_key,
        comp_d0_edges_key,
    )
    cached = comp.memo.get_readonly(comp.memo.compute_phase, comp_key)
    if cached is not None:
        return cached
    if is_nonempty:
        cu_c = max(1, comp.cu_count)
        canon_grid = GridPlan(
            (cu_c, 1, 1),
            eff_grid.threads_per_cta,
            (cu_c,),
            productive_ctas=cu_c,
            active_predicate_fraction=eff_grid.active_predicate_fraction,
        )
        canon_ph = replace(ph, iterations=1) if ph.iterations > 1 else ph
        est = estimate_phase_compute_service(canon_ph, canon_grid, 1, comp.hw)
    else:
        est = estimate_phase_compute_service(ph, eff_grid, max(1, b_eff), comp.hw)
    return comp.memo.put_readonly(comp.memo.compute_phase, comp_key, est)


def _build_implicit_scratch_phases(
    kp: KernelPlan,
    eff_grid: GridPlan,
    op: OperatorSpec,
    comp: CompiledProfile,
) -> Tuple[List[Tuple[str, LoopPhase]], int]:
    """Synthesize implicit scratch read/write phases ONLY when not already modeled in `kp.all_phases`."""
    input_names = {t.name for t in op.inputs}
    output_names = {t.name for t in op.outputs}

    has_explicit_scratch_read = False
    has_explicit_scratch_write = False
    max_explicit_scratch_unique = 0
    explicit_scratch_alloc_by_id: Dict[str, int] = {}

    for ph in kp.all_phases:
        for acc in ph.memory_accesses:
            if acc.direction in ("shared_read", "shared_write") or acc.access_role == "reduction_shared":
                continue
            if acc.allocation_ownership in ("input", "output", "persistent_state"):
                continue
            if acc.allocation_ownership == "scratch":
                is_explicit_scratch = True
            else:
                is_explicit_scratch = acc.access_role in ("scratch", "metadata")
                if not is_explicit_scratch and acc.access_role in ("payload", "general"):
                    is_explicit_scratch = (
                        acc.allocation_id not in input_names
                        and acc.allocation_id not in output_names
                    )
            if not is_explicit_scratch:
                continue

            acc_bytes = max(acc.unique_bytes, int(acc.allocated_bytes or 0))
            explicit_scratch_alloc_by_id[acc.allocation_id] = max(
                explicit_scratch_alloc_by_id.get(acc.allocation_id, 0),
                acc_bytes,
            )
            if acc.direction in ("read", "rmw", "staged_global_to_shared"):
                has_explicit_scratch_read = True
                max_explicit_scratch_unique = max(max_explicit_scratch_unique, acc_bytes)
            if acc.direction in ("write", "rmw"):
                has_explicit_scratch_write = True
                max_explicit_scratch_unique = max(max_explicit_scratch_unique, acc_bytes)

    extra_phases: List[Tuple[str, LoopPhase]] = []
    wave_w = comp.wave_width if comp.wave_width >= 1 else 64
    prod = max(1, eff_grid.productive_ctas)

    if kp.scratch_read_bytes > 0 and not has_explicit_scratch_read:
        per_cta_r = max(4, math.ceil(kp.scratch_read_bytes / float(prod)))
        lanes_r = min(wave_w, max(1, per_cta_r // 4))
        vec_r = 16 if per_cta_r >= lanes_r * 16 else 4
        acc_r = MemoryAccess(
            access_id=f"{kp.kernel_id}_implicit_scratch_read",
            allocation_id="implicit_scratch_buffer",
            direction="read",
            element_bytes=4,
            vector_bytes_per_lane=vec_r,
            lane_address_pattern="contiguous",
            active_lanes_per_wave=lanes_r,
            row_pitch_bytes=max(vec_r, per_cta_r),
            cta_contiguous_span_bytes=max(vec_r, min(per_cta_r, eff_grid.threads_per_cta * vec_r)),
            unique_bytes=kp.scratch_read_bytes,
            allocated_bytes=kp.scratch_read_bytes,
            issued_bytes_per_cta=per_cta_r,
            issued_byte_scope="per_cta_per_phase",
            access_role="scratch",
            allocation_ownership="scratch",
        )
        extra_phases.append(
            (
                "implicit_scratch_read",
                LoopPhase(
                    phase_id=f"{kp.kernel_id}_implicit_scratch_read_phase",
                    iterations=1,
                    instructions=(),
                    memory_accesses=(acc_r,),
                ),
            )
        )

    if kp.scratch_write_bytes > 0 and not has_explicit_scratch_write:
        per_cta_w = max(4, math.ceil(kp.scratch_write_bytes / float(prod)))
        lanes_w = min(wave_w, max(1, per_cta_w // 4))
        vec_w = 16 if per_cta_w >= lanes_w * 16 else 4
        acc_w = MemoryAccess(
            access_id=f"{kp.kernel_id}_implicit_scratch_write",
            allocation_id="implicit_scratch_buffer",
            direction="write",
            element_bytes=4,
            vector_bytes_per_lane=vec_w,
            lane_address_pattern="contiguous",
            active_lanes_per_wave=lanes_w,
            row_pitch_bytes=max(vec_w, per_cta_w),
            cta_contiguous_span_bytes=max(vec_w, min(per_cta_w, eff_grid.threads_per_cta * vec_w)),
            unique_bytes=kp.scratch_write_bytes,
            allocated_bytes=kp.scratch_write_bytes,
            issued_bytes_per_cta=per_cta_w,
            issued_byte_scope="per_cta_per_phase",
            access_role="scratch",
            allocation_ownership="scratch",
        )
        extra_phases.append(
            (
                "implicit_scratch_write",
                LoopPhase(
                    phase_id=f"{kp.kernel_id}_implicit_scratch_write_phase",
                    iterations=1,
                    instructions=(),
                    memory_accesses=(acc_w,),
                ),
            )
        )

    ws_kernel = max(
        max_explicit_scratch_unique,
        sum(explicit_scratch_alloc_by_id.values()),
    )
    return extra_phases, ws_kernel


def _evaluate_single_kernel_fast(
    kp: KernelPlan,
    eff_grid: GridPlan,
    residency: ResidencyResult,
    op: OperatorSpec,
    comp: CompiledProfile,
    ctx: ExecutionContext,
    *,
    cache_state: L2CacheState,
    numeric_only: bool = True,
    collect_evidence: bool = True,
) -> Tuple[Dict[str, Any], L2CacheState]:
    """Evaluate all prologue, loop, epilogue, and non-duplicated scratch phases of one kernel while advancing `L2CacheState`."""
    can_memo_kernel = (
        numeric_only
        and not cache_state.carries_cross_phase_residency
        and not cache_state.tracks_intra_invocation_aliases
        and not ctx.input_l2_warm_bytes
        and kp.scratch_read_bytes == 0
        and kp.scratch_write_bytes == 0
    )
    kernel_memo_key: Optional[Tuple[Any, ...]] = None
    if can_memo_kernel:
        kernel_memo_key = (
            eff_grid,
            residency.effective_blocks_per_cu,
            kp.prologue_phases,
            kp.loop_phases,
            kp.epilogue_phases,
            ctx.cache_protocol,
            tuple(t.name for t in op.inputs),
            tuple(t.name for t in op.outputs),
        )
        cached_ke = comp.memo.get_readonly(comp.memo.kernel_eval, kernel_memo_key)
        if cached_ke is not None:
            cloned_ke = dict(cached_ke)
            cloned_ke["kernel_id"] = kp.kernel_id
            cloned_ke["role"] = kp.role
            cloned_ke["residency"] = residency
            if residency.effective_blocks_per_cu <= 0:
                ded_z = _dedup_strings(residency.evidence_ids) or ("unsupported.residency",)
                z_sched = dict(cached_ke["phase_schedules"][0])
                z_sched["phase_id"] = f"{kp.kernel_id}_zero_residency"
                z_sched["evidence_ids"] = list(ded_z)
                cloned_ke["phase_schedules"] = [z_sched]
                cloned_ke["evidence_ids"] = ded_z
                return cloned_ke, cache_state
            if collect_evidence:
                if residency.evidence_ids == cached_ke["residency"].evidence_ids:
                    cloned_ke["evidence_ids"] = cached_ke["evidence_ids"]
                else:
                    cloned_ke["evidence_ids"] = _dedup_strings(
                        tuple(residency.evidence_ids) + tuple(cached_ke.get("body_evidence_ids") or cached_ke["evidence_ids"])
                    )
            return cloned_ke, cache_state

    eids: List[str] = list(residency.evidence_ids) if collect_evidence else []
    body_eids: List[str] = []

    if residency.effective_blocks_per_cu <= 0:
        _, ws_kernel = _build_implicit_scratch_phases(kp, eff_grid, op, comp) if (kp.scratch_read_bytes > 0 or kp.scratch_write_bytes > 0 or any(acc.access_role in ("scratch", "metadata") or acc.allocation_ownership == "scratch" for ph in kp.all_phases for acc in ph.memory_accesses)) else ([], 0)
        ded_eids = _dedup_strings(eids) or ("unsupported.residency",)
        unsup_sched = {
            "phase_id": f"{kp.kernel_id}_zero_residency",
            "phase_kind": "unsupported",
            "iterations": 0,
            "recomputation_multiplier": 1,
            "time_ns": 0.0,
            "time_us": 0.0,
            "compute_resource_ns": 0.0,
            "memory_resource_ns": 0.0,
            "dependency_bound_ns": 0.0,
            "dominant_regime": "unsupported",
            "active_blocks_per_cu": 0,
            "active_cus": 0,
            "cohorts": 0,
            "compressed_cohort_slices": [],
            "memory_paths": [],
            "useful_read_bytes": 0,
            "useful_write_bytes": 0,
            "transaction_read_bytes": 0,
            "transaction_write_bytes": 0,
            "hbm_read_bytes": 0,
            "hbm_write_bytes": 0,
            "l2_bytes": 0,
            "shared_read_bytes": 0,
            "shared_write_bytes": 0,
            "shared_bytes": 0,
            "service_estimate": None,
            "coverage_status": "unsupported",
            "evidence_ids": list(ded_eids),
        }
        zero_ke = {
            "kernel_id": kp.kernel_id,
            "role": kp.role,
            "effective_grid": eff_grid,
            "residency": residency,
            "active_blocks_per_cu": 1,
            "phase_schedules": [unsup_sched],
            "ordered_phases": [],
            "net_body_ns": 0.0,
            "compute_resource_ns": 0.0,
            "memory_resource_ns": 0.0,
            "dependency_bound_ns": 0.0,
            "hbm_read_bytes": 0,
            "hbm_write_bytes": 0,
            "l2_service_bytes": 0,
            "shared_service_bytes": 0,
            "workspace_bytes": ws_kernel,
            "applied_warm_by_alloc": {},
            "coverage_status": "unsupported",
            "body_evidence_ids": (),
            "evidence_ids": ded_eids,
        }
        if kernel_memo_key is not None and collect_evidence:
            zero_ke = comp.memo.put_readonly(comp.memo.kernel_eval, kernel_memo_key, zero_ke)
        return zero_ke, cache_state

    extra_scratch_phases, ws_kernel = _build_implicit_scratch_phases(kp, eff_grid, op, comp)

    ordered_phases: List[Tuple[str, LoopPhase]] = []
    for ph in kp.prologue_phases:
        ordered_phases.append(("prologue", ph))
    if extra_scratch_phases:
        for kind_s, ph_s in extra_scratch_phases:
            if kind_s == "implicit_scratch_read":
                ordered_phases.append((kind_s, ph_s))
    for ph in kp.loop_phases:
        ordered_phases.append(("loop", ph))
    for ph in kp.epilogue_phases:
        ordered_phases.append(("epilogue", ph))
    if extra_scratch_phases:
        for kind_s, ph_s in extra_scratch_phases:
            if kind_s == "implicit_scratch_write":
                ordered_phases.append((kind_s, ph_s))

    b_eff = residency.effective_blocks_per_cu
    cu_cnt = max(1, comp.cu_count)
    phase_schedules: List[Dict[str, Any]] = []
    covs: List[str] = []
    applied_warm_kernel: Dict[str, int] = {}
    cur_cache_state = cache_state

    k_net_ns = 0.0
    k_comp_ns = 0.0
    k_mem_ns = 0.0
    k_dep_ns = 0.0
    k_hbm_read = 0
    k_hbm_write = 0
    k_l2_bytes = 0
    k_shared_bytes = 0

    can_memo_phase_sched = (
        numeric_only
        and not cur_cache_state.carries_cross_phase_residency
        and not cur_cache_state.tracks_intra_invocation_aliases
        and not ctx.input_l2_warm_bytes
    )

    for ph_kind, ph in ordered_phases:
        ph_sched_key: Optional[Tuple[Any, ...]] = None
        sched: Optional[Dict[str, Any]] = None
        if can_memo_phase_sched:
            ph_sched_key = (
                ph_kind,
                ph,
                eff_grid,
                b_eff,
                ctx.cache_protocol,
            )
            sched = comp.memo.get_readonly(comp.memo.phase_schedule, ph_sched_key)

        if sched is None:
            mem_est, cohort_mem_est, ph_warm_applied, cur_cache_state = prepare_phase_memory_service(
                ph.memory_accesses,
                eff_grid,
                residency,
                comp,
                ctx,
                iterations=ph.iterations,
                recomputation_multiplier=ph.recomputation_multiplier,
                include_residency_alternatives=False,
                lightweight=numeric_only,
                cache_state=cur_cache_state,
                return_next_cache_state=True,
                staging_mode=ph.staging_mode,
                staging_depth=ph.staging_depth,
            )
            if ph_warm_applied:
                for pid_w, wb_used in ph_warm_applied.items():
                    if wb_used > 0:
                        applied_warm_kernel[pid_w] = applied_warm_kernel.get(pid_w, 0) + int(wb_used)

            comp_est = _estimate_compute_phase_memoized(ph, eff_grid, b_eff, comp)
            sched = schedule_loop_phase(
                ph,
                comp_est,
                mem_est,
                eff_grid,
                b_eff,
                comp,
                cohort_memory_estimator=cohort_mem_est,
                numeric_only=numeric_only,
            )
            sched["phase_kind"] = ph_kind
            if not sched.get("memory_paths") and mem_est.alternatives and isinstance(mem_est.alternatives[0], Mapping):
                sched["memory_paths"] = [str(x) for x in (mem_est.alternatives[0].get("selected_path_names") or ())]
            if ph_sched_key is not None:
                sched = comp.memo.put_readonly(comp.memo.phase_schedule, ph_sched_key, sched)

        phase_schedules.append(sched)
        covs.append(str(sched["coverage_status"]))
        if collect_evidence:
            ph_eids = sched.get("evidence_ids") or ()
            eids.extend(ph_eids)
            body_eids.extend(ph_eids)

        k_net_ns += float(sched["time_ns"])
        k_comp_ns += float(sched["compute_resource_ns"])
        k_mem_ns += float(sched["memory_resource_ns"])
        k_dep_ns += float(sched["dependency_bound_ns"])

        ph_hbm_r = int(round(float(sched.get("hbm_read_bytes", 0.0))))
        ph_hbm_w = int(round(float(sched.get("hbm_write_bytes", 0.0))))
        ph_l2 = int(round(float(sched.get("l2_bytes", 0.0))))
        ph_sh = int(round(float(sched.get("shared_bytes", 0.0))))

        k_hbm_read += ph_hbm_r
        k_hbm_write += ph_hbm_w
        k_l2_bytes += ph_l2
        k_shared_bytes += ph_sh

    # Multi-cohort empty-CTA dispatch retirement
    if (
        ordered_phases
        and comp.batched64_device_us is not None
        and eff_grid.launched_ctas > eff_grid.productive_ctas > 0
        and eff_grid.productive_ctas >= cu_cnt * b_eff
    ):
        d_launched_ns, _, disp_eids = estimate_kernel_launch_and_dispatch_ns(
            eff_grid, 0.0, "stream_amortized", comp
        )
        prod_only_grid = replace(eff_grid, grid_shape=(eff_grid.productive_ctas, 1, 1))
        d_prod_ns, _, _ = estimate_kernel_launch_and_dispatch_ns(
            prod_only_grid, 0.0, "stream_amortized", comp
        )
        empty_retire_ns = max(0.0, d_launched_ns - d_prod_ns)
        if empty_retire_ns > 0.0:
            eids.extend(disp_eids)
            body_eids.extend(disp_eids)
            covs.append("covered")
            empty_cohorts = math.ceil(
                (eff_grid.launched_ctas - eff_grid.productive_ctas) / float(max(1, cu_cnt * b_eff))
            )
            k_net_ns += empty_retire_ns
            k_dep_ns += empty_retire_ns
            phase_schedules.append(
                {
                    "phase_id": f"{kp.kernel_id}_empty_cta_retirement",
                    "phase_kind": "grid_retirement",
                    "iterations": 1,
                    "recomputation_multiplier": 1,
                    "time_ns": empty_retire_ns,
                    "time_us": empty_retire_ns / 1000.0,
                    "compute_resource_ns": 0.0,
                    "memory_resource_ns": 0.0,
                    "dependency_bound_ns": empty_retire_ns,
                    "dominant_regime": "grid_dispatch",
                    "active_blocks_per_cu": b_eff,
                    "active_cus": 0,
                    "cohorts": empty_cohorts,
                    "compressed_cohort_slices": [
                        {
                            "slice_kind": "single",
                            "start_cohort_index": 0,
                            "repetition_count": max(1, empty_cohorts),
                            "start_cta": eff_grid.productive_ctas,
                            "ctas_per_cohort": 0,
                            "active_cus": 0,
                            "max_blocks_on_cu": b_eff,
                            "cu_utilization": 0.0,
                            "slot_fill_fraction": 0.0,
                            "single_cohort_time_ns": empty_retire_ns / float(max(1, empty_cohorts)),
                            "total_slice_time_ns": empty_retire_ns,
                            "hbm_read_bytes": 0,
                            "hbm_write_bytes": 0,
                        }
                    ],
                    "memory_paths": [],
                    "useful_read_bytes": 0,
                    "useful_write_bytes": 0,
                    "transaction_read_bytes": 0,
                    "transaction_write_bytes": 0,
                    "hbm_read_bytes": 0,
                    "hbm_write_bytes": 0,
                    "l2_bytes": 0,
                    "shared_read_bytes": 0,
                    "shared_write_bytes": 0,
                    "shared_bytes": 0,
                    "coverage_status": "covered",
                    "evidence_ids": list(disp_eids),
                }
            )

    res_ke = {
        "kernel_id": kp.kernel_id,
        "role": kp.role,
        "effective_grid": eff_grid,
        "residency": residency,
        "active_blocks_per_cu": b_eff,
        "phase_schedules": phase_schedules,
        "ordered_phases": [(eff_grid, ph) for _, ph in ordered_phases],
        "net_body_ns": k_net_ns,
        "compute_resource_ns": k_comp_ns,
        "memory_resource_ns": k_mem_ns,
        "dependency_bound_ns": k_dep_ns,
        "hbm_read_bytes": k_hbm_read,
        "hbm_write_bytes": k_hbm_write,
        "l2_service_bytes": k_l2_bytes,
        "shared_service_bytes": k_shared_bytes,
        "workspace_bytes": ws_kernel,
        "applied_warm_by_alloc": applied_warm_kernel,
        "coverage_status": _worst_coverage(covs),
        "body_evidence_ids": _dedup_strings(body_eids) if collect_evidence else (),
        "evidence_ids": _dedup_strings(eids) if collect_evidence else (),
    }
    if kernel_memo_key is not None and collect_evidence:
        res_ke = comp.memo.put_readonly(comp.memo.kernel_eval, kernel_memo_key, res_ke)
    return res_ke, cur_cache_state


def _evaluate_graph_replay_delta_us(
    graph_model: Union[CompiledGraphReplayModel, Mapping[str, Any]],
    num_nodes: int,
    *,
    work_mode: Optional[str] = None,
    topology: str = "serial_chain",
) -> Optional[float]:
    if isinstance(num_nodes, bool) or not isinstance(num_nodes, int) or num_nodes < 1:
        return None
    if isinstance(graph_model, CompiledGraphReplayModel):
        return graph_model.query_delta_us(num_nodes, work_mode=work_mode, topology=topology)

    if (
        "status" in graph_model
        or "support" in graph_model
        or "stateful_verified" in graph_model
    ):
        if (
            graph_model.get("status") != "measured"
            or graph_model.get("support") != "supported"
            or graph_model.get("stateful_verified") is not True
        ):
            return None

    raw_allowed = graph_model.get("allowed_topologies")
    if raw_allowed is None:
        raw_allowed = graph_model.get("supported_topologies")
    norm_topo = str(topology or "").strip().lower()
    if isinstance(raw_allowed, (list, tuple, set, frozenset)) and raw_allowed:
        norm_topos = {str(t).strip().lower() for t in raw_allowed if str(t).strip()}
        if not norm_topo or norm_topo not in norm_topos:
            return None
    elif isinstance(graph_model.get("topology"), str) and str(graph_model["topology"]).strip():
        if norm_topo != str(graph_model["topology"]).strip().lower():
            return None
    elif norm_topo != "serial_chain":
        return None

    def _extract_row_delta(r: Mapping[str, Any]) -> Optional[float]:
        for dk in (
            "delta_replay_over_physical_us",
            "delta_replay_us",
            "replay_delta_us",
            "replay_residual_us",
            "replay_overhead_us",
        ):
            rv = r.get(dk)
            if not isinstance(rv, bool) and isinstance(rv, (int, float)) and math.isfinite(float(rv)) and float(rv) >= 0.0:
                return float(rv)
        rep_dev = r.get(
            "graph_replay_batched_device_us",
            r.get("graph_replay_device_us", r.get("replay_device_us")),
        )
        dag_dev = r.get(
            "physical_dag_pure_device_us",
            r.get("physical_dag_device_us", r.get("pure_dag_device_us", 0.0)),
        )
        if (
            not isinstance(rep_dev, bool)
            and isinstance(rep_dev, (int, float))
            and not isinstance(dag_dev, bool)
            and isinstance(dag_dev, (int, float))
            and math.isfinite(float(rep_dev))
            and math.isfinite(float(dag_dev))
        ):
            return max(0.0, float(rep_dev) - float(dag_dev))
        return None

    def _interp_log2_knots(pts_map: Mapping[int, float], q_n: int) -> Optional[float]:
        if not pts_map:
            return None
        ord_ns = sorted(pts_map.keys())
        if q_n < ord_ns[0] or q_n > ord_ns[-1]:
            return None
        if q_n in pts_map:
            return max(0.0, float(pts_map[q_n]))
        lq = math.log2(float(q_n))
        for idx in range(len(ord_ns) - 1):
            n0 = ord_ns[idx]
            n1 = ord_ns[idx + 1]
            if n0 <= q_n <= n1:
                l0 = math.log2(float(n0))
                l1 = math.log2(float(n1))
                t = ((lq - l0) / (l1 - l0)) if (l1 - l0) > 1e-15 else 0.0
                return max(0.0, (1.0 - t) * float(pts_map[n0]) + t * float(pts_map[n1]))
        return None

    fitted = graph_model.get("fitted_response")
    if isinstance(fitted, Mapping) and fitted:
        mode_q = str(work_mode).strip().lower() if work_mode is not None else ("work_bearing" if "work_bearing" in fitted else next(iter(fitted.keys())))
        mode_payload = fitted.get(mode_q)
        if not isinstance(mode_payload, Mapping):
            return None
        raw_knots = mode_payload.get("calibration_knots")
        if isinstance(raw_knots, (list, tuple)) and raw_knots:
            knots_map: Dict[int, float] = {}
            for kn in raw_knots:
                if not isinstance(kn, Mapping):
                    continue
                if str(kn.get("split", "calibration")).strip().lower() == "holdout":
                    continue
                nk = kn.get("node_count", kn.get("nodes", kn.get("num_nodes")))
                if isinstance(nk, bool) or not isinstance(nk, int) or nk < 1:
                    continue
                dv = _extract_row_delta(kn)
                if dv is not None:
                    knots_map[int(nk)] = dv
            return _interp_log2_knots(knots_map, int(num_nodes))

    raw_rows = graph_model.get("rows")
    if isinstance(raw_rows, (list, tuple)) and raw_rows:
        by_wm: Dict[str, Dict[int, List[float]]] = {}
        for r in raw_rows:
            if not isinstance(r, Mapping):
                continue
            if str(r.get("split", "calibration")).strip().lower() == "holdout":
                continue
            n_val = r.get("node_count", r.get("nodes", r.get("num_nodes")))
            if isinstance(n_val, bool) or not isinstance(n_val, int) or n_val < 1:
                continue
            wm_r = str(r.get("work_mode", "default")).strip().lower() or "default"
            dv = _extract_row_delta(r)
            if dv is not None:
                by_wm.setdefault(wm_r, {}).setdefault(int(n_val), []).append(dv)
        if by_wm:
            if work_mode is not None:
                wm_sel = str(work_mode).strip().lower()
                if wm_sel not in by_wm and not (len(by_wm) == 1 and "default" in by_wm):
                    return None
                if wm_sel not in by_wm:
                    wm_sel = "default"
            else:
                wm_sel = "work_bearing" if "work_bearing" in by_wm else ("default" if "default" in by_wm else next(iter(by_wm.keys())))
            mean_pts = {nk: sum(vs) / float(len(vs)) for nk, vs in by_wm[wm_sel].items()}
            return _interp_log2_knots(mean_pts, int(num_nodes))

    if "base_replay_us" in graph_model or "per_node_us" in graph_model:
        base_us = float(graph_model.get("base_replay_us", 0.0))
        per_node = float(graph_model.get("per_node_us", 0.0))
        if math.isfinite(base_us) and math.isfinite(per_node) and base_us >= 0.0 and per_node >= 0.0:
            return base_us + per_node * float(max(1, num_nodes))
    if "replay_overhead_us" in graph_model:
        ovh = float(graph_model["replay_overhead_us"])
        if math.isfinite(ovh) and ovh >= 0.0:
            return ovh
    return None


class GraphReplayEstimate(NamedTuple):
    total_us: Optional[float]
    coverage: str
    evidence_ids: Tuple[str, ...] = ()
    limitations: Tuple[str, ...] = ()


def estimate_graph_replay(
    comp: CompiledProfile,
    pure_us: float,
    kernel_count: int,
    *,
    topology: str = "serial_chain",
    work_mode: Optional[str] = None,
) -> GraphReplayEstimate:
    """Apply one calibrated replay residual to a physical graph body."""
    gm = comp.graph_replay_model
    if gm is None:
        return GraphReplayEstimate(
            None, "unmeasured_graph_replay",
            limitations=(
                "Graph replay invocation overhead is unmeasured in HardwareProfile; "
                "T_graph_replay_us is None without silent stream-timing fallback.",
            ),
        )
    if kernel_count < 1:
        return GraphReplayEstimate(None, "unmeasured_graph_replay")

    topology = str(topology).strip().lower()
    mode = work_mode.strip().lower() if isinstance(work_mode, str) and work_mode.strip() else None
    average = pure_us / kernel_count
    if isinstance(gm, CompiledGraphReplayModel):
        if mode is None and "near_empty" in gm.knots_by_mode and "work_bearing" in gm.knots_by_mode:
            light = gm.calibrated_body_per_node_us("near_empty", kernel_count) or 0.5
            heavy = gm.calibrated_body_per_node_us("work_bearing", kernel_count) or 12.0
            threshold = math.sqrt(max(1e-6, light) * max(1e-6, heavy))
            mode = "near_empty" if average <= threshold else "work_bearing"
        delta, status, matched = gm.query_response(kernel_count, work_mode=mode, topology=topology)
    else:
        delta = _evaluate_graph_replay_delta_us(gm, kernel_count, work_mode=mode, topology=topology)
        status = str(gm.get("coverage_status", "covered")) if delta is not None else "unmeasured_graph_replay"
        matched = mode

    if delta is None:
        coverage = status or "unmeasured_graph_replay"
        return GraphReplayEstimate(
            None, coverage,
            limitations=(
                f"Graph replay estimate unavailable ({coverage}); "
                "T_graph_replay_us is None without extrapolation or stream-timing fallback.",
            ),
        )

    coverage = "covered" if status == "measured" else status
    if matched and matched != "default":
        coverage = f"scoped_{status}_{matched}"
    limitations: Tuple[str, ...] = ()
    if isinstance(gm, CompiledGraphReplayModel) and matched is not None:
        reference = gm.calibrated_body_per_node_us(matched, kernel_count)
        if reference is not None and reference > 0 and not 0.25 * reference <= average <= 4.0 * reference:
            coverage = f"scoped_{status}_{matched}_approximate_body_match"
            limitations = (
                "Graph replay residual was calibrated against a fused physical-DAG reference; "
                "physical-body duration differs from the calibrated node body regime.",
            )
    raw_ids = gm.get("evidence_ids")
    evidence = tuple(str(x) for x in raw_ids) if isinstance(raw_ids, (tuple, list)) else ()
    return GraphReplayEstimate(pure_us + delta, coverage, evidence, limitations)


def _summarize_program_timings(
    kernel_evals: Sequence[Mapping[str, Any]],
    comp: CompiledProfile,
    timing_mode: str,
    *,
    plan: Optional[ProgramPlan] = None,
) -> Dict[str, Any]:
    """Compute exact 4-boundary timings and active schedule summary in one O(K) pass without cross-clock fallbacks."""
    has_stream_floor = comp.batched64_device_us is not None
    has_isolated_floor = has_stream_floor and (comp.isolated_device_us is not None)
    a_stream_ns = float(comp.batched64_device_us) * 1000.0 if has_stream_floor else 0.0
    a_isolated_ns = float(comp.isolated_device_us) * 1000.0 if has_isolated_floor else 0.0
    standalone_addon_ns = max(0.0, a_isolated_ns - a_stream_ns) if has_isolated_floor else 0.0
    wave_w = max(1, comp.wave_width)
    cu_cnt = max(1, comp.cu_count)

    all_covs: List[str] = []
    launch_eids_all: List[str] = list(comp.launch_floor_evidence_ids) if has_stream_floor else []

    total_pure_ns = 0.0
    total_stream_ns = 0.0
    total_net_body_ns = 0.0
    total_comp_ns = 0.0
    total_mem_ns = 0.0
    total_dep_ns = 0.0
    peak_blocks_cu = 0
    peak_waves_cu = 0
    kernel_schedules: List[Dict[str, Any]] = []

    for ke in kernel_evals:
        k_cov = str(ke["coverage_status"])
        all_covs.append(k_cov)
        eff_grid: GridPlan = ke["effective_grid"]
        b_per_cu = int(ke["active_blocks_per_cu"])
        k_net_ns = float(ke["net_body_ns"])
        k_comp_ns = float(ke["compute_resource_ns"])
        k_mem_ns = float(ke["memory_resource_ns"])
        k_dep_ns = float(ke["dependency_bound_ns"])

        if k_cov == "unsupported":
            k_pure_ns = 0.0
            k_stream_ns = 0.0
            gd_eids: List[str] = []
        elif has_stream_floor:
            d_grid_ns, gd_eids = _lookup_grid_dispatch_ns(
                eff_grid.launched_ctas,
                eff_grid.threads_per_cta,
                comp,
                a_stream_ns,
            )
            launch_eids_all.extend(gd_eids)
            k_pure_ns = max(k_net_ns, max(0.0, d_grid_ns - a_stream_ns))
            k_stream_ns = k_pure_ns + a_stream_ns
        else:
            gd_eids = []
            k_pure_ns = max(0.0, k_net_ns)
            k_stream_ns = k_pure_ns

        cta_waves = max(1, math.ceil(eff_grid.threads_per_cta / float(wave_w)))
        if eff_grid.productive_ctas > 0:
            achieved_b = min(b_per_cu, math.ceil(eff_grid.productive_ctas / float(cu_cnt)))
        else:
            achieved_b = 0
        peak_blocks_cu = max(peak_blocks_cu, achieved_b)
        peak_waves_cu = max(peak_waves_cu, achieved_b * cta_waves)

        total_pure_ns += k_pure_ns
        total_stream_ns += k_stream_ns
        total_net_body_ns += k_net_ns
        total_comp_ns += k_comp_ns
        total_mem_ns += k_mem_ns
        total_dep_ns += k_dep_ns

        k_active_ns = k_pure_ns if timing_mode == "pure_kernel" else k_stream_ns
        k_addon_ns = (
            standalone_addon_ns
            if (timing_mode == "standalone_event" and has_isolated_floor and k_cov != "unsupported")
            else 0.0
        )
        kernel_schedules.append(
            {
                "kernel_id": ke["kernel_id"],
                "role": ke["role"],
                "timing_mode": timing_mode,
                "launched_ctas": eff_grid.launched_ctas,
                "productive_ctas": eff_grid.productive_ctas,
                "threads_per_cta": eff_grid.threads_per_cta,
                "active_blocks_per_cu": b_per_cu,
                "achieved_peak_blocks_per_cu": achieved_b,
                "body_includes_launch": False,
                "net_body_ns": k_net_ns,
                "net_body_us": k_net_ns / 1000.0,
                "kernel_pure_ns": k_pure_ns,
                "kernel_pure_us": k_pure_ns / 1000.0,
                "kernel_stream_ns": k_active_ns,
                "kernel_stream_us": k_active_ns / 1000.0,
                "launch_and_dispatch_overhead_ns": max(0.0, k_active_ns - k_net_ns),
                "standalone_boundary_addon_ns": k_addon_ns,
                "compute_resource_ns": k_comp_ns,
                "memory_resource_ns": k_mem_ns,
                "dependency_bound_ns": k_dep_ns,
                "phases": ke["phase_schedules"],
                "coverage_status": k_cov,
                "evidence_ids": list(_dedup_strings(list(ke["evidence_ids"]) + gd_eids)),
            }
        )

    final_cov = _worst_coverage(all_covs)
    if final_cov == "unsupported":
        return {
            "coverage_status": "unsupported",
            "T_kernel_pure_us": None,
            "T_stream_chained_us": 0.0,
            "T_standalone_event_us": 0.0,
            "T_stream_valid": False,
            "T_standalone_valid": False,
            "T_graph_replay_us": None,
            "graph_coverage": "unmeasured_graph_replay",
            "graph_segments": None,
            "timing_limitations": (),
            "device_body_us": 0.0,
            "body_boundary_overhead_us": 0.0,
            "full_boundary_overhead_us": 0.0,
            "active_total_us": 0.0 if timing_mode != "graph_replay" else None,
            "active_boundary_overhead_us": 0.0 if timing_mode != "graph_replay" else None,
            "graph_mode_unsupported": timing_mode == "graph_replay",
            "compute_resource_ns": total_comp_ns,
            "memory_resource_ns": total_mem_ns,
            "dependency_bound_ns": total_dep_ns,
            "peak_active_blocks_per_cu": peak_blocks_cu,
            "peak_active_waves_per_cu": peak_waves_cu,
            "dominant_bottleneck": "unsupported",
            "kernels": kernel_schedules,
            "launch_evidence_ids": _dedup_strings(launch_eids_all),
        }

    t_pure_us = total_pure_ns / 1000.0
    t_stream_us = (total_stream_ns / 1000.0) if has_stream_floor else 0.0
    t_full_us = ((total_stream_ns + standalone_addon_ns) / 1000.0) if has_isolated_floor else 0.0
    device_body_us = total_net_body_ns / 1000.0
    body_ovh_us = (max(0.0, total_stream_ns - total_net_body_ns) / 1000.0) if has_stream_floor else 0.0
    full_ovh_us = (
        ((max(0.0, total_stream_ns - total_net_body_ns) + standalone_addon_ns) / 1000.0)
        if has_isolated_floor
        else 0.0
    )

    plan_meta = plan.metadata if plan is not None and isinstance(plan.metadata, Mapping) else {}
    replay = estimate_graph_replay(
        comp, t_pure_us, len(kernel_evals),
        topology=plan_meta.get("graph_topology", "serial_chain"),
        work_mode=plan_meta.get("graph_work_mode"),
    )
    t_graph_us = replay.total_us
    graph_cov = replay.coverage
    # Only explicit capture boundaries establish a segment count.
    graph_segs = plan_meta.get("graph_segments") if t_graph_us is not None else None
    launch_eids_all.extend(replay.evidence_ids)
    timing_lims_list = list(replay.limitations)
    if not has_stream_floor:
        timing_lims_list.append(
            "Device-event stream launch floor is absent in HardwareProfile; "
            "host enqueue/wall fallbacks are prohibited."
        )
    elif not has_isolated_floor:
        timing_lims_list.append(
            "Device-event isolated launch floor is absent in HardwareProfile; "
            "host enqueue/wall fallbacks are prohibited."
        )

    timing_mode_unsupported = False
    if timing_mode == "pure_kernel":
        active_total_us: Optional[float] = t_pure_us
        active_ovh_us: Optional[float] = max(0.0, total_pure_ns - total_net_body_ns) / 1000.0
        active_ovh_ns = max(0.0, total_pure_ns - total_net_body_ns)
    elif timing_mode == "standalone_event":
        if has_isolated_floor:
            active_total_us = t_full_us
            active_ovh_us = full_ovh_us
            active_ovh_ns = max(0.0, total_stream_ns - total_net_body_ns) + standalone_addon_ns
        else:
            timing_mode_unsupported = True
            active_total_us = None
            active_ovh_us = None
            active_ovh_ns = 0.0
    elif timing_mode == "graph_replay":
        if t_graph_us is not None:
            active_total_us = t_graph_us
            active_ovh_us = max(0.0, t_graph_us - device_body_us)
            active_ovh_ns = active_ovh_us * 1000.0
        else:
            timing_mode_unsupported = True
            active_total_us = None
            active_ovh_us = None
            active_ovh_ns = 0.0
    else:
        if has_stream_floor:
            active_total_us = t_stream_us
            active_ovh_us = body_ovh_us
            active_ovh_ns = max(0.0, total_stream_ns - total_net_body_ns)
        else:
            timing_mode_unsupported = True
            active_total_us = None
            active_ovh_us = None
            active_ovh_ns = 0.0

    if timing_mode_unsupported:
        dominant_bottleneck = "unsupported"
    elif active_ovh_ns > total_net_body_ns:
        dominant_bottleneck = "launch_dispatch"
    elif total_dep_ns >= max(total_comp_ns, total_mem_ns) and total_dep_ns > 0.0:
        dominant_bottleneck = "recurrence_latency"
    elif total_mem_ns >= total_comp_ns:
        dominant_bottleneck = "memory_bandwidth"
    else:
        dominant_bottleneck = "compute_throughput"

    return {
        "coverage_status": final_cov,
        "T_kernel_pure_us": t_pure_us,
        "T_stream_chained_us": t_stream_us,
        "T_standalone_event_us": t_full_us,
        "T_stream_valid": has_stream_floor,
        "T_standalone_valid": has_isolated_floor,
        "T_graph_replay_us": t_graph_us,
        "graph_coverage": graph_cov,
        "graph_segments": graph_segs,
        "timing_limitations": tuple(timing_lims_list),
        "device_body_us": device_body_us,
        "body_boundary_overhead_us": body_ovh_us,
        "full_boundary_overhead_us": full_ovh_us,
        "active_total_us": active_total_us,
        "active_boundary_overhead_us": active_ovh_us,
        "graph_mode_unsupported": timing_mode_unsupported,
        "compute_resource_ns": total_comp_ns,
        "memory_resource_ns": total_mem_ns,
        "dependency_bound_ns": total_dep_ns,
        "peak_active_blocks_per_cu": peak_blocks_cu,
        "peak_active_waves_per_cu": peak_waves_cu,
        "dominant_bottleneck": dominant_bottleneck,
        "kernels": kernel_schedules,
        "launch_evidence_ids": _dedup_strings(launch_eids_all),
    }


def evaluate_numeric(
    plan: ProgramPlan,
    op: OperatorSpec,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    compiled_resources_by_kernel: Optional[Mapping[Any, Any]] = None,
) -> NumericPlanScore:
    """Fast full-physics numeric plan evaluator returning `NumericPlanScore` with zero heuristic approximations."""
    if not isinstance(plan, ProgramPlan):
        raise TypeError("plan must be a ProgramPlan")
    if not isinstance(op, OperatorSpec):
        raise TypeError("op must be an OperatorSpec")
    comp = ensure_compiled_profile(hw)
    if not isinstance(ctx, ExecutionContext):
        raise TypeError("ctx must be an ExecutionContext")

    validate_warm_cache_protocol(ctx)
    input_plan_digest = _plan_digest(plan)
    input_op_digest = _operator_digest(op)
    realization_mode = "blind" if compiled_resources_by_kernel is None else "diagnostic"

    validate_warm_cache_protocol(ctx)
    p_low = (ctx.cache_protocol or "").strip().lower()
    has_plan_aliases_or_rel = bool(plan.metadata and "allocation_aliases" in plan.metadata)
    if not has_plan_aliases_or_rel:
        for kp_i in plan.kernels:
            for ph_seq in (kp_i.prologue_phases, kp_i.loop_phases, kp_i.epilogue_phases):
                for ph_i in ph_seq:
                    for acc in ph_i.memory_accesses:
                        if acc.access_relation is not None:
                            has_plan_aliases_or_rel = True
                            break
                    if has_plan_aliases_or_rel:
                        break
                if has_plan_aliases_or_rel:
                    break
            if has_plan_aliases_or_rel:
                break
    needs_live_cache_walk = (
        bool(ctx.input_l2_warm_bytes)
        or has_plan_aliases_or_rel
        or not (
            p_low in ("rotate_all", "cold", "cold_uncached", "cold_ring", "warm_cache", "warm", "l2_warm", "hot_cache")
        )
    )
    if needs_live_cache_walk:
        live_cache_state = build_initial_l2_cache_state(ctx, comp, op=op, plan=plan)
    else:
        live_cache_state = build_initial_l2_cache_state(ctx, comp)

    kernel_evals: List[Dict[str, Any]] = []
    effective_kernels: List[KernelPlan] = []
    pre_kernel_cache_states: List[L2CacheState] = []

    for k_idx, kp in enumerate(plan.kernels):
        k_comp = _resolve_kernel_compiled_entry(compiled_resources_by_kernel, kp.kernel_id, k_idx)
        eff_grid = kp.grid
        if k_comp is not None and k_comp.get("launched_ctas") is not None:
            real_launched = int(k_comp["launched_ctas"])
            if real_launched > 0 and real_launched != kp.grid.launched_ctas:
                eff_grid = replace(
                    kp.grid,
                    grid_shape=(real_launched, 1, 1),
                    productive_ctas=min(kp.grid.productive_ctas, real_launched),
                )

        res = _evaluate_residency_memoized(eff_grid, kp.live_values, comp, k_comp)
        eff_kp = replace(kp, grid=eff_grid) if eff_grid is not kp.grid else kp
        effective_kernels.append(eff_kp)

        pre_kernel_cache_states.append(live_cache_state)
        k_eval, live_cache_state = _evaluate_single_kernel_fast(
            eff_kp,
            eff_grid,
            res,
            op,
            comp,
            ctx,
            cache_state=live_cache_state,
            numeric_only=True,
        )
        kernel_evals.append(k_eval)

    total_applied_warm = {
        str(k): int(v)
        for k, v in live_cache_state.applied_entry_warm_by_phys.items()
        if int(v) > 0
    }

    eff_program = (
        replace(plan, kernels=tuple(effective_kernels))
        if any(ek is not pk for ek, pk in zip(effective_kernels, plan.kernels))
        else plan
    )

    timing_sum = _summarize_program_timings(kernel_evals, comp, ctx.timing_mode, plan=eff_program)
    t_body_us = float(timing_sum["T_stream_chained_us"])
    t_full_us = float(timing_sum["T_standalone_event_us"])
    t_pure_us: Optional[float] = timing_sum["T_kernel_pure_us"]
    t_graph_us: Optional[float] = timing_sum["T_graph_replay_us"]
    pred_total_us: Optional[float] = timing_sum["active_total_us"]
    device_body_us = float(timing_sum["device_body_us"])
    boundary_ovh_us: Optional[float] = timing_sum["active_boundary_overhead_us"]

    # Discrete occupancy-cliff sensitivity across ALL kernels with len(alternative_capacities) > 1
    alt_bodies: List[float] = [t_body_us]
    alt_fulls: List[float] = [t_full_us]
    alt_actives: List[float] = [pred_total_us] if pred_total_us is not None else []

    if timing_sum["coverage_status"] != "unsupported":
        wave_w = max(1, comp.wave_width)
        per_kernel_eval_options: List[List[Dict[str, Any]]] = []
        has_any_multi_alt = False

        for k_idx, kp_k in enumerate(effective_kernels):
            res_k: ResidencyResult = kernel_evals[k_idx]["residency"]
            opts_k: List[Dict[str, Any]] = [kernel_evals[k_idx]]
            if len(res_k.alternative_capacities) > 1:
                waves_cta_k = math.ceil(kp_k.grid.threads_per_cta / float(wave_w))
                seen_caps: Set[int] = {res_k.effective_blocks_per_cu}
                snap_cs_k = pre_kernel_cache_states[k_idx]
                for alt_b in res_k.alternative_capacities:
                    if alt_b <= 0 or alt_b in seen_caps:
                        continue
                    seen_caps.add(alt_b)
                    alt_res_k = replace(
                        res_k,
                        capacity_blocks_per_cu=max(alt_b, res_k.capacity_blocks_per_cu),
                        effective_blocks_per_cu=alt_b,
                        active_waves_per_cu=alt_b * waves_cta_k,
                        alternative_capacities=(alt_b,),
                    )
                    alt_ke, _ = _evaluate_single_kernel_fast(
                        kp_k,
                        kp_k.grid,
                        alt_res_k,
                        op,
                        comp,
                        ctx,
                        cache_state=snap_cs_k,
                        numeric_only=True,
                        collect_evidence=True,
                    )
                    if alt_ke["coverage_status"] == "unsupported":
                        continue
                    opts_k.append(alt_ke)
            if len(opts_k) > 1:
                has_any_multi_alt = True
            per_kernel_eval_options.append(opts_k)

        if has_any_multi_alt:
            total_combos = 1
            for opts_k in per_kernel_eval_options:
                total_combos *= len(opts_k)

            def _record_alt_evals(alt_ke_seq: Sequence[Dict[str, Any]]) -> None:
                alt_ts = _summarize_program_timings(alt_ke_seq, comp, ctx.timing_mode)
                ab = float(alt_ts["T_stream_chained_us"])
                af = float(alt_ts["T_standalone_event_us"])
                alt_bodies.append(ab)
                alt_fulls.append(af)
                if alt_ts["active_total_us"] is not None:
                    alt_actives.append(float(alt_ts["active_total_us"]))

            if total_combos <= 16:
                for combo in itertools.product(*per_kernel_eval_options):
                    if all(combo[i] is per_kernel_eval_options[i][0] for i in range(len(combo))):
                        continue
                    _record_alt_evals(combo)
            else:
                min_combo = list(kernel_evals)
                max_combo = list(kernel_evals)
                for k_idx, opts_k in enumerate(per_kernel_eval_options):
                    if len(opts_k) <= 1:
                        continue
                    best_k = opts_k[0]
                    best_t = t_body_us
                    worst_k = opts_k[0]
                    worst_t = t_body_us
                    for opt_cand in opts_k[1:]:
                        probe_in = list(kernel_evals)
                        probe_in[k_idx] = opt_cand
                        alt_ts = _summarize_program_timings(probe_in, comp, ctx.timing_mode)
                        ab = float(alt_ts["T_stream_chained_us"])
                        af = float(alt_ts["T_standalone_event_us"])
                        alt_bodies.append(ab)
                        alt_fulls.append(af)
                        if alt_ts["active_total_us"] is not None:
                            alt_actives.append(float(alt_ts["active_total_us"]))
                        if ab < best_t:
                            best_t = ab
                            best_k = opt_cand
                        if ab > worst_t:
                            worst_t = alt_cand_b = ab
                            _ = alt_cand_b
                            worst_k = opt_cand
                    min_combo[k_idx] = best_k
                    max_combo[k_idx] = worst_k
                _record_alt_evals(min_combo)
                _record_alt_evals(max_combo)

    body_occ_interval = (min(alt_bodies), max(alt_bodies))
    full_occ_interval = (min(alt_fulls), max(alt_fulls))
    occ_interval: Optional[Tuple[float, float]] = (
        (min(alt_actives), max(alt_actives)) if alt_actives else None
    )

    tot_hbm_r = 0
    tot_hbm_w = 0
    tot_l2 = 0
    tot_shared = 0
    limiting_res: List[str] = []
    all_eids: List[str] = list(timing_sum["launch_evidence_ids"])

    for ke in kernel_evals:
        r_obj: ResidencyResult = ke["residency"]
        limiting_res.append(r_obj.limiting_resource)
        tot_hbm_r += int(ke["hbm_read_bytes"])
        tot_hbm_w += int(ke["hbm_write_bytes"])
        tot_l2 += int(ke["l2_service_bytes"])
        tot_shared += int(ke["shared_service_bytes"])
        all_eids.extend(ke["evidence_ids"])

    if not eff_program.temporary_allocations:
        ws_cache_key = (
            tuple(
                (_kernel_body_digest(kp), kp.scratch_read_bytes, kp.scratch_write_bytes)
                for kp in eff_program.kernels
            ),
            tuple(t.name for t in op.inputs),
            tuple(t.name for t in op.outputs),
            tuple(t.name for t in op.persistent_states),
        )
        with _DIGEST_CACHE_LOCK:
            cached_ws = _WORKSPACE_SCRATCH_CACHE.get(ws_cache_key)
        if cached_ws is not None:
            peak_ws_bytes, per_dev_ws, declared_scratch_alloc = cached_ws
        else:
            peak_ws_bytes, per_dev_ws = compute_peak_workspace_liveness(eff_program, op)
            declared_scratch_alloc = eff_program.declared_scratch_allocated_bytes
            with _DIGEST_CACHE_LOCK:
                if len(_WORKSPACE_SCRATCH_CACHE) >= 2048:
                    _WORKSPACE_SCRATCH_CACHE.clear()
                _WORKSPACE_SCRATCH_CACHE[ws_cache_key] = (peak_ws_bytes, per_dev_ws, declared_scratch_alloc)
    else:
        peak_ws_bytes, per_dev_ws = compute_peak_workspace_liveness(eff_program, op)
        declared_scratch_alloc = eff_program.declared_scratch_allocated_bytes

    cov_status = str(timing_sum["coverage_status"])
    graph_unsup = bool(timing_sum["graph_mode_unsupported"])
    if graph_unsup:
        is_supported = False
        ev_status = "unsupported"
    else:
        is_supported = cov_status != "unsupported"
        ev_status = _coverage_to_evidence_status(cov_status)

    if ctx.workspace_limit_bytes is not None and peak_ws_bytes > ctx.workspace_limit_bytes:
        is_supported = False

    internal_payload = MappingProxyType(
        {
            "eff_program": eff_program,
            "kernel_evals": tuple(kernel_evals),
            "kernel_schedules": tuple(timing_sum["kernels"]),
            "final_cache_state": live_cache_state if needs_live_cache_walk else None,
            "T_stream_valid": bool(timing_sum.get("T_stream_valid", True)),
            "T_standalone_valid": bool(timing_sum.get("T_standalone_valid", True)),
        }
    )

    return NumericPlanScore(
        plan_id=eff_program.plan_id,
        operator_id=eff_program.operator_id,
        strategy_family=eff_program.strategy_family,
        execution_provenance=eff_program.execution_provenance,
        plan_digest=input_plan_digest,
        operator_digest=input_op_digest,
        profile_digest=comp.profile_digest,
        context_digest=context_digest(ctx),
        realization_mode=realization_mode,
        mode=realization_mode,
        timing_mode=ctx.timing_mode,
        support_status="supported" if is_supported else "unsupported",
        coverage_status="unsupported" if graph_unsup else cov_status,
        evidence_status=ev_status,
        T_kernel_pure_us=t_pure_us,
        T_body_us=t_body_us,
        T_full_us=t_full_us,
        T_graph_replay_us=t_graph_us,
        predicted_total_us=pred_total_us,
        device_body_us=device_body_us,
        boundary_overhead_us=boundary_ovh_us,
        body_boundary_overhead_us=float(timing_sum["body_boundary_overhead_us"]),
        full_boundary_overhead_us=float(timing_sum["full_boundary_overhead_us"]),
        occupancy_sensitivity_interval_us=occ_interval,
        T_body_occupancy_sensitivity_interval_us=body_occ_interval,
        T_full_occupancy_sensitivity_interval_us=full_occ_interval,
        compute_time_us=float(timing_sum["compute_resource_ns"]) / 1000.0,
        memory_time_us=float(timing_sum["memory_resource_ns"]) / 1000.0,
        dependency_time_us=float(timing_sum["dependency_bound_ns"]) / 1000.0,
        hbm_read_bytes=tot_hbm_r,
        hbm_write_bytes=tot_hbm_w,
        l2_service_bytes=tot_l2,
        shared_service_bytes=tot_shared,
        peak_workspace_bytes=peak_ws_bytes,
        per_device_peak_workspace_bytes=per_dev_ws,
        declared_scratch_allocated_bytes=declared_scratch_alloc,
        kernel_launches=eff_program.num_kernels,
        peak_active_blocks_per_cu=int(timing_sum["peak_active_blocks_per_cu"]),
        peak_active_waves_per_cu=int(timing_sum["peak_active_waves_per_cu"]),
        dominant_bottleneck=str(timing_sum["dominant_bottleneck"]),
        limiting_resources=_dedup_strings(limiting_res),
        input_l2_warm_bytes_applied=MappingProxyType(dict(total_applied_warm)),
        graph_coverage=str(timing_sum["graph_coverage"]),
        graph_segments=timing_sum["graph_segments"],
        timing_limitations=tuple(timing_sum["timing_limitations"]),
        evidence_ids=_dedup_strings(all_eids),
        _internal_payload=internal_payload,
    )


def _validate_score_binding(
    plan: ProgramPlan,
    score: NumericPlanScore,
    op: OperatorSpec,
    comp: CompiledProfile,
    ctx: ExecutionContext,
    *,
    expected_realization_mode: str = "blind",
) -> None:
    """Reject stale or cross-context/cross-plan/cross-profile/cross-mode `NumericPlanScore` reuse."""
    if not isinstance(plan, ProgramPlan):
        raise TypeError(f"plan must be a ProgramPlan, got {type(plan).__name__}")
    if not isinstance(score, NumericPlanScore):
        raise TypeError(f"score must be a NumericPlanScore, got {type(score).__name__}")
    if not isinstance(op, OperatorSpec):
        raise TypeError(f"op must be an OperatorSpec, got {type(op).__name__}")
    if not isinstance(ctx, ExecutionContext):
        raise TypeError(f"ctx must be an ExecutionContext, got {type(ctx).__name__}")

    req_plan_digest = _plan_digest(plan)
    if score.plan_digest != req_plan_digest:
        raise ValueError(
            f"Stale or mismatched NumericPlanScore: score.plan_digest ({score.plan_digest[:12]}) "
            f"!= ProgramPlan digest ({req_plan_digest[:12]}) for plan_id={plan.plan_id!r}"
        )
    req_op_digest = _operator_digest(op)
    if score.operator_digest != req_op_digest:
        raise ValueError(
            f"Stale or mismatched NumericPlanScore: score.operator_digest ({score.operator_digest[:12]}) "
            f"!= OperatorSpec digest ({req_op_digest[:12]}) for operator_id={op.operator_id!r}"
        )
    if score.profile_digest != comp.profile_digest:
        raise ValueError(
            f"Stale or mismatched NumericPlanScore: score.profile_digest ({score.profile_digest[:12]}) "
            f"!= CompiledProfile digest ({comp.profile_digest[:12]})"
        )
    req_ctx_digest = context_digest(ctx)
    if score.context_digest != req_ctx_digest:
        raise ValueError(
            f"Stale or mismatched NumericPlanScore: score.context_digest ({score.context_digest[:12]}) "
            f"!= ExecutionContext digest ({req_ctx_digest[:12]}) for context_id={ctx.context_id!r}"
        )
    if score.realization_mode != expected_realization_mode:
        raise ValueError(
            f"Stale or mismatched NumericPlanScore: score.realization_mode ({score.realization_mode!r}) "
            f"!= expected realization_mode ({expected_realization_mode!r})"
        )


def _materialize_composition_from_score(
    plan: ProgramPlan,
    score: NumericPlanScore,
    op: OperatorSpec,
    comp: CompiledProfile,
    ctx: ExecutionContext,
    *,
    device_id: Any = "gpu:0",
) -> CompositionRecord:
    payload = score._internal_payload or {}
    eff_program: ProgramPlan = payload.get("eff_program", plan)
    kernel_evals: Sequence[Mapping[str, Any]] = payload.get("kernel_evals", ())
    kernel_schedules: Sequence[Mapping[str, Any]] = payload.get("kernel_schedules", ())
    final_cache_state: Optional[L2CacheState] = payload.get("final_cache_state")
    stream_valid = bool(payload.get("T_stream_valid", comp.batched64_device_us is not None))
    standalone_valid = bool(
        payload.get(
            "T_standalone_valid",
            comp.batched64_device_us is not None and comp.isolated_device_us is not None,
        )
    )

    is_body_valid = score.T_kernel_pure_us is not None
    timing = TimingBoundaries(
        T_kernel_pure_us=score.T_kernel_pure_us,
        T_stream_chained_us=score.T_body_us if (is_body_valid and stream_valid) else None,
        T_graph_replay_us=score.T_graph_replay_us,
        T_standalone_event_us=score.T_full_us if (is_body_valid and standalone_valid) else None,
        graph_coverage=score.graph_coverage,
        graph_segments=score.graph_segments if score.graph_coverage != "unmeasured_graph_replay" else None,
        evidence_ids=score.evidence_ids,
        limitations=score.timing_limitations,
    )

    phases_vec: Tuple[PhaseResourceVector, ...] = build_phase_resource_vectors(
        kernel_schedules,
        comp,
        device_id=device_id,
    )

    ordered_kernel_phases: List[Tuple[str, Any]] = []
    for ke in kernel_evals:
        kid = str(ke["kernel_id"])
        for g_ph_pair in ke.get("ordered_phases") or ():
            ordered_kernel_phases.append((kid, g_ph_pair))

    l2_iface: L2CacheInterface = compute_l2_cache_interface(
        eff_program,
        op,
        comp,
        ctx,
        final_cache_state=final_cache_state,
        applied_warm_by_alloc=score.input_l2_warm_bytes_applied,
        total_hbm_write_bytes=score.hbm_write_bytes,
        ordered_kernel_phases=ordered_kernel_phases,
        device_id=device_id,
    )

    return CompositionRecord(
        timing=timing,
        phases=phases_vec,
        l2=l2_iface,
        peak_workspace_bytes=score.peak_workspace_bytes,
        per_device_peak_workspace_bytes=score.per_device_peak_workspace_bytes,
        temporary_allocations=eff_program.temporary_allocations,
    )


def evaluate_program_plan(
    plan: ProgramPlan,
    op: OperatorSpec,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    compiled_resources_by_kernel: Optional[Mapping[Any, Any]] = None,
) -> EvaluatedProgramPlan:
    """Evaluate a `ProgramPlan` and return an immutable `EvaluatedProgramPlan` with 4-field `CompositionRecord`."""
    comp = ensure_compiled_profile(hw)
    score = evaluate_numeric(
        plan,
        op,
        comp,
        ctx,
        compiled_resources_by_kernel=compiled_resources_by_kernel,
    )
    composition = _materialize_composition_from_score(plan, score, op, comp, ctx)
    return EvaluatedProgramPlan(
        plan=plan,
        profile_digest=comp.profile_digest,
        context_digest=score.context_digest,
        composition=composition,
    )


def _clone_report_structure(val: Any) -> Any:
    """Deep-clone mutable report containers so mutating a returned report never corrupts internal state."""
    if val is None or isinstance(val, (int, float, str, bool, frozenset)):
        return val
    if isinstance(val, list) or type(val).__name__ == "_FrozenList":
        return [_clone_report_structure(x) for x in val]
    if isinstance(val, tuple):
        return tuple(_clone_report_structure(x) for x in val)
    if isinstance(val, (dict, MappingProxyType)):
        return {k: _clone_report_structure(v) for k, v in val.items()}
    if isinstance(val, set):
        return {_clone_report_structure(x) for x in val}
    if hasattr(val, "__dataclass_fields__"):
        updates = {}
        for fname in val.__dataclass_fields__:
            fval = getattr(val, fname)
            cfval = _clone_report_structure(fval)
            if cfval is not fval:
                updates[fname] = cfval
        return replace(val, **updates) if updates else val
    if hasattr(val, "alternatives") and hasattr(val, "resource_demands") and hasattr(val, "time_ns"):
        cls_v = type(val)
        return cls_v(
            time_ns=val.time_ns,
            byte_basis=val.byte_basis,
            timing_scope=val.timing_scope,
            includes_launch=val.includes_launch,
            includes_transaction_loss=val.includes_transaction_loss,
            includes_concurrency_loss=val.includes_concurrency_loss,
            includes_compute_overlap=val.includes_compute_overlap,
            resource_demands=dict(val.resource_demands),
            evidence_ids=tuple(val.evidence_ids),
            coverage_status=val.coverage_status,
            alternatives=_clone_report_structure(val.alternatives),
        )
    return copy.deepcopy(val)


def materialize_report(
    plan: ProgramPlan,
    score: NumericPlanScore,
    op: OperatorSpec,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    *,
    expected_realization_mode: str = "blind",
) -> Dict[str, Any]:
    """Materialize an unaliased audit report dictionary and 4-field `CompositionRecord` from a validated `NumericPlanScore`."""
    comp = ensure_compiled_profile(hw)
    _validate_score_binding(
        plan,
        score,
        op,
        comp,
        ctx,
        expected_realization_mode=expected_realization_mode,
    )
    payload = score._internal_payload
    if payload is None:
        score = evaluate_numeric(plan, op, comp, ctx)
        payload = score._internal_payload
    assert payload is not None

    eff_program: ProgramPlan = payload["eff_program"]
    kernel_evals: Sequence[Mapping[str, Any]] = payload["kernel_evals"]
    kernel_schedules: Sequence[Mapping[str, Any]] = payload["kernel_schedules"]

    composition = _materialize_composition_from_score(eff_program, score, op, comp, ctx)

    all_phase_breakdowns: List[Dict[str, Any]] = []
    residency_by_kernel: Dict[str, Dict[str, Any]] = {}
    residency_list: List[Dict[str, Any]] = []
    ordered_pids_by_kernel: List[Tuple[str, List[str]]] = []

    for ke in kernel_evals:
        kid = str(ke["kernel_id"])
        r_obj: ResidencyResult = ke["residency"]
        r_dict = r_obj.to_dict()
        residency_by_kernel[kid] = r_dict
        residency_list.append({"kernel_id": kid, **r_dict})

        k_pids: List[str] = []
        for ps in ke["phase_schedules"]:
            pid = str(ps["phase_id"])
            k_pids.append(pid)
            p_kind = str(ps.get("phase_kind", "loop"))
            if p_kind == "unsupported":
                all_phase_breakdowns.append(
                    {
                        "kernel_id": kid,
                        "phase_id": pid,
                        "phase_kind": "unsupported",
                        "iterations": 0,
                        "time_us": 0.0,
                        "compute_time_us": 0.0,
                        "memory_time_us": 0.0,
                        "dependency_time_us": 0.0,
                        "dominant_regime": "unsupported",
                        "active_blocks_per_cu": 0,
                        "cohorts": 0,
                        "memory_paths": [],
                        "useful_read_bytes": 0,
                        "useful_write_bytes": 0,
                        "transaction_read_bytes": 0,
                        "transaction_write_bytes": 0,
                        "hbm_read_bytes": 0,
                        "hbm_write_bytes": 0,
                        "l2_bytes": 0,
                        "shared_read_bytes": 0,
                        "shared_write_bytes": 0,
                        "shared_bytes": 0,
                        "coverage_status": "unsupported",
                        "evidence_ids": list(ps.get("evidence_ids") or ()),
                    }
                )
            else:
                all_phase_breakdowns.append(
                    {
                        "kernel_id": kid,
                        "phase_id": pid,
                        "phase_kind": p_kind,
                        "iterations": int(ps.get("iterations", 1)),
                        "recomputation_multiplier": int(ps.get("recomputation_multiplier", 1)),
                        "time_us": float(ps["time_us"]),
                        "compute_time_us": float(ps.get("compute_resource_ns", 0.0)) / 1000.0,
                        "memory_time_us": float(ps.get("memory_resource_ns", 0.0)) / 1000.0,
                        "dependency_time_us": float(ps.get("dependency_bound_ns", 0.0)) / 1000.0,
                        "dominant_regime": str(ps["dominant_regime"]),
                        "active_blocks_per_cu": int(ps["active_blocks_per_cu"]),
                        "cohorts": int(ps["cohorts"]),
                        "memory_paths": [str(x) for x in (ps.get("memory_paths") or ())],
                        "useful_read_bytes": int(round(float(ps.get("useful_read_bytes", 0.0)))),
                        "useful_write_bytes": int(round(float(ps.get("useful_write_bytes", 0.0)))),
                        "transaction_read_bytes": int(round(float(ps.get("transaction_read_bytes", 0.0)))),
                        "transaction_write_bytes": int(round(float(ps.get("transaction_write_bytes", 0.0)))),
                        "hbm_read_bytes": int(round(float(ps.get("hbm_read_bytes", 0.0)))),
                        "hbm_write_bytes": int(round(float(ps.get("hbm_write_bytes", 0.0)))),
                        "l2_bytes": int(round(float(ps.get("l2_bytes", 0.0)))),
                        "shared_read_bytes": int(round(float(ps.get("shared_read_bytes", 0.0)))),
                        "shared_write_bytes": int(round(float(ps.get("shared_write_bytes", 0.0)))),
                        "shared_bytes": int(round(float(ps.get("shared_bytes", 0.0)))),
                        "coverage_status": str(ps["coverage_status"]),
                        "evidence_ids": list(ps.get("evidence_ids") or ()),
                    }
                )
        ordered_pids_by_kernel.append((kid, k_pids))

    output_readiness_events = resolve_output_readiness_events(eff_program, op, ordered_pids_by_kernel)
    output_ready_map = resolve_output_ready_phase_ids(eff_program, op, ordered_pids_by_kernel)

    res_summary = ResourceSummary(
        compute_time_us=score.compute_time_us,
        memory_time_us=score.memory_time_us,
        communication_time_us=0.0,
        dependency_time_us=score.dependency_time_us,
        hbm_read_bytes=score.hbm_read_bytes,
        hbm_write_bytes=score.hbm_write_bytes,
        l2_service_bytes=score.l2_service_bytes,
        shared_service_bytes=score.shared_service_bytes,
        communication_bytes=0,
        workspace_bytes=composition.peak_workspace_bytes,
        kernel_launches=score.kernel_launches,
        peak_active_blocks_per_cu=score.peak_active_blocks_per_cu,
        peak_active_waves_per_cu=score.peak_active_waves_per_cu,
        limiting_resources=score.limiting_resources,
    )

    return {
        "plan_id": score.plan_id,
        "operator_id": score.operator_id,
        "strategy_family": score.strategy_family,
        "execution_provenance": score.execution_provenance,
        "mode": score.mode,
        "realization_mode": score.realization_mode,
        "timing_mode": score.timing_mode,
        "support_status": score.support_status,
        "coverage_status": score.coverage_status,
        "evidence_status": score.evidence_status,
        "T_kernel_pure_us": score.T_kernel_pure_us,
        "T_body_us": score.T_body_us,
        "T_full_us": score.T_full_us,
        "T_graph_replay_us": score.T_graph_replay_us,
        "predicted_total_us": score.predicted_total_us,
        "prediction_interval_us": None,
        "occupancy_sensitivity_interval_us": score.occupancy_sensitivity_interval_us,
        "T_body_occupancy_sensitivity_interval_us": score.T_body_occupancy_sensitivity_interval_us,
        "T_full_occupancy_sensitivity_interval_us": score.T_full_occupancy_sensitivity_interval_us,
        "device_body_us": score.device_body_us,
        "boundary_overhead_us": score.boundary_overhead_us,
        "body_boundary_overhead_us": score.body_boundary_overhead_us,
        "full_boundary_overhead_us": score.full_boundary_overhead_us,
        "dominant_bottleneck": score.dominant_bottleneck,
        "kernel_launches": score.kernel_launches,
        "workspace_bytes": composition.peak_workspace_bytes,
        "declared_scratch_allocated_bytes": score.declared_scratch_allocated_bytes,
        "residency_by_kernel": _clone_report_structure(residency_by_kernel),
        "residency_list": _clone_report_structure(residency_list),
        "phase_breakdowns": _clone_report_structure(all_phase_breakdowns),
        "kernel_schedules": _clone_report_structure(list(kernel_schedules)),
        "resource_summary": res_summary,
        "composition": composition,
        "output_ready_phase_ids": dict(output_ready_map),
        "output_readiness_events": {k: v.to_dict() for k, v in output_readiness_events.items()},
        "evidence_ids": list(score.evidence_ids),
    }


def predict_program_plan(
    program: ProgramPlan,
    op: OperatorSpec,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    compiled_resources_by_kernel: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate a complete single-kernel or multi-kernel `ProgramPlan` in blind or diagnostic mode."""
    comp = ensure_compiled_profile(hw)
    score = evaluate_numeric(
        program,
        op,
        comp,
        ctx,
        compiled_resources_by_kernel=compiled_resources_by_kernel,
    )
    exp_mode = "blind" if compiled_resources_by_kernel is None else "diagnostic"
    return materialize_report(program, score, op, comp, ctx, expected_realization_mode=exp_mode)


def _has_supported_matrix_mode(dtype: str, allow_tf32: bool, hw: Union[HardwareProfile, CompiledProfile]) -> bool:
    comp = ensure_compiled_profile(hw)
    ev_mm = comp.hw.core.get("matrix_modes")
    if ev_mm is None or ev_mm.support != "supported" or not isinstance(ev_mm.value, Mapping):
        return False
    dt_canon = canonicalize_dtype(dtype)
    if dt_canon is None:
        return False
    allowed_canon: Set[str] = {dt_canon}
    if dt_canon == "fp32" and allow_tf32:
        allowed_canon.add("tf32")

    for k, rec in ev_mm.value.items():
        if isinstance(rec, Mapping) and str(rec.get("support", "supported")) == "supported":
            in_dt_raw = str(rec.get("input_dtype", "")).strip()
            if in_dt_raw:
                in_canon = canonicalize_dtype(in_dt_raw)
                if in_canon is not None and in_canon in allowed_canon:
                    return True
            else:
                mode_dtypes = extract_canonical_dtypes_from_label(str(k))
                if bool(mode_dtypes) and mode_dtypes.issubset(allowed_canon):
                    return True
    return False


def build_default_candidate_plans(
    op: OperatorSpec,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
) -> Tuple[ProgramPlan, ...]:
    """Return default candidate plans when no explicit `candidate_plans` are supplied.

    Closed per-family operator templates were deleted in R0; generic mathematical lowering (R2)
    is not yet attached, so this returns an empty tuple without silent dense/FMA approximations.
    """
    _ = (op, hw, ctx)
    return ()


def simulate(
    op: OperatorSpec,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    candidate_plans: Optional[Sequence[ProgramPlan]] = None,
) -> OperatorResult:
    """Evaluate candidate plans, compute bounds, and return frozen `OperatorResult` with `CompositionRecord`."""
    if not isinstance(op, OperatorSpec):
        raise TypeError("op must be an OperatorSpec")
    comp = ensure_compiled_profile(hw)
    if not isinstance(ctx, ExecutionContext):
        raise TypeError("ctx must be an ExecutionContext")

    validate_warm_cache_protocol(ctx)

    if candidate_plans is not None:
        plans: Tuple[ProgramPlan, ...] = tuple(candidate_plans)
        if not plans:
            raise ValueError("candidate_plans must not be empty when explicitly supplied")
    else:
        plans = build_default_candidate_plans(op, comp, ctx)

    if not all(isinstance(p, ProgramPlan) for p in plans):
        raise TypeError("candidate_plans must contain ProgramPlan instances")

    strict_cert = compute_strict_bounds(op, comp, ctx)
    emp_ref = compute_empirical_reference(op, comp, ctx)

    combined_terms = tuple(strict_cert.terms) + tuple(emp_ref["terms"])
    combined_eids = _dedup_strings(list(strict_cert.evidence_ids) + list(emp_ref["evidence_ids"]))
    combined_cert = BoundCertificate(
        strict_bound_us=strict_cert.strict_bound_us,
        empirical_ref_us=emp_ref["L_ref_empirical_us"],
        dominant_strict_term_id=strict_cert.dominant_strict_term_id,
        dominant_empirical_term_id=emp_ref["dominant_term_id"],
        terms=combined_terms,
        certificate_status=strict_cert.certificate_status,
        assumptions=strict_cert.assumptions,
        evidence_ids=combined_eids,
    )

    has_warm_inputs = bool(ctx.input_l2_warm_bytes) and any(int(v) > 0 for v in ctx.input_l2_warm_bytes.values())
    proto_warm = any(tok in ctx.cache_protocol.lower() for tok in ("warm", "l2_resident", "stage2_carried"))
    in_reqs = tuple(
        TensorRequirement(
            tensor_name=t.name,
            required_layout=t.layout,
            min_alignment_bytes=min(16, t.alignment_bytes),
            expected_cache_state=(
                "warm"
                if (int(ctx.input_l2_warm_bytes.get(t.name, 0)) > 0 or (proto_warm and not has_warm_inputs))
                else "cold"
            ),
        )
        for t in op.inputs
    )

    if not plans:
        out_guars_unsup = tuple(
            TensorGuarantee(
                tensor_name=t.name,
                produced_layout=t.layout,
                alignment_bytes=min(16, t.alignment_bytes),
                ready_phase_id=None,
            )
            for t in op.outputs
        )
        unsup_lims: List[str] = []
        if strict_cert.strict_bound_us is None:
            unsup_lims.append(
                "L_bound_strict_us is None because HardwareProfile provides empirical measured envelopes rather than documented architectural upper bounds."
            )
        unsup_lims.append(
            "No candidate_plans supplied and generic lowering (R2) not yet attached."
        )
        return OperatorResult(
            operator_id=op.operator_id,
            hardware_profile_id=comp.profile_id,
            context_id=ctx.context_id,
            timing_mode=ctx.timing_mode,
            L_bound_strict_us=strict_cert.strict_bound_us,
            L_ref_empirical_us=emp_ref["L_ref_empirical_us"],
            T_hw_attainable_us=None,
            prediction_interval_us=None,
            occupancy_sensitivity_interval_us=None,
            device_body_us=None,
            boundary_overhead_us=None,
            selected_plan=None,
            phases=(),
            alternatives=(),
            input_requirements=in_reqs,
            output_guarantees=out_guars_unsup,
            workspace_bytes=0,
            resource_usage=ResourceSummary(),
            composition=None,
            bound_certificate=combined_cert,
            support_status="unsupported",
            coverage_status="unsupported",
            evidence_status="unsupported",
            witness_status="not_applicable",
            T_vendor_optional_us=None,
            evidence_ids=combined_eids,
            assumptions=tuple(strict_cert.assumptions),
            limitations=tuple(unsup_lims),
        )

    scored: List[Tuple[ProgramPlan, NumericPlanScore]] = [
        (plan, evaluate_numeric(plan, op, comp, ctx, compiled_resources_by_kernel=None))
        for plan in plans
    ]

    def _rank_key(item: Tuple[ProgramPlan, NumericPlanScore]) -> Tuple[int, float, float, str]:
        p_obj, sc = item
        unsup_flag = 0 if sc.support_status == "supported" else 1
        tgt_us = float(sc.predicted_total_us) if sc.predicted_total_us is not None else float(sc.T_body_us)
        return (unsup_flag, tgt_us, float(sc.device_body_us), p_obj.plan_id)

    ranked = sorted(scored, key=_rank_key)
    win_plan, win_score = ranked[0]
    win_pred = materialize_report(win_plan, win_score, op, comp, ctx)
    win_composition: CompositionRecord = win_pred["composition"]

    plan_summaries: List[PlanSummary] = []
    for p_obj, sc in ranked:
        note_str = f"provenance={p_obj.execution_provenance}"
        if sc.predicted_total_us is None:
            note_str = f"{note_str}; unmeasured_graph_replay (predicted_total_us=None)"
        plan_summaries.append(
            PlanSummary(
                plan_id=p_obj.plan_id,
                strategy_family=p_obj.strategy_family,
                predicted_total_us=float(sc.predicted_total_us) if sc.predicted_total_us is not None else 0.0,
                device_body_us=float(sc.device_body_us),
                boundary_overhead_us=float(sc.boundary_overhead_us) if sc.boundary_overhead_us is not None else None,
                kernel_launches=int(sc.kernel_launches),
                workspace_bytes=int(sc.peak_workspace_bytes),
                dominant_bottleneck=str(sc.dominant_bottleneck),
                evidence_status=str(sc.evidence_status),
                notes=note_str,
            )
        )

    output_ready_map: Mapping[str, Optional[str]] = win_pred["output_ready_phase_ids"]
    out_guars = tuple(
        TensorGuarantee(
            tensor_name=t.name,
            produced_layout=t.layout,
            alignment_bytes=min(16, t.alignment_bytes),
            ready_phase_id=output_ready_map.get(t.name),
        )
        for t in op.outputs
    )

    all_eids = _dedup_strings(list(combined_eids) + list(win_pred["evidence_ids"]))
    assumptions = list(strict_cert.assumptions)
    limitations: List[str] = list(win_score.timing_limitations)
    if strict_cert.strict_bound_us is None:
        limitations.append(
            "L_bound_strict_us is None because HardwareProfile provides empirical measured envelopes rather than documented architectural upper bounds."
        )
    if win_plan.execution_provenance == "source_conditioned":
        limitations.append(
            "Selected plan contains source_conditioned schedule geometry not recoverable from high-level strategy declarations alone."
        )

    is_win_supported = (
        win_pred["support_status"] == "supported"
        and win_pred["predicted_total_us"] is not None
        and win_pred["T_kernel_pure_us"] is not None
    )
    return OperatorResult(
        operator_id=op.operator_id,
        hardware_profile_id=comp.profile_id,
        context_id=ctx.context_id,
        timing_mode=ctx.timing_mode,
        L_bound_strict_us=strict_cert.strict_bound_us,
        L_ref_empirical_us=emp_ref["L_ref_empirical_us"],
        T_hw_attainable_us=float(win_pred["T_kernel_pure_us"]) if is_win_supported else None,
        prediction_interval_us=None,
        occupancy_sensitivity_interval_us=(
            win_pred["occupancy_sensitivity_interval_us"] if is_win_supported else None
        ),
        device_body_us=float(win_pred["device_body_us"]) if is_win_supported else None,
        boundary_overhead_us=(
            float(win_pred["boundary_overhead_us"])
            if (is_win_supported and win_pred["boundary_overhead_us"] is not None)
            else None
        ),
        selected_plan=win_plan if is_win_supported else None,
        phases=tuple(win_pred["phase_breakdowns"]),
        alternatives=tuple(plan_summaries),
        input_requirements=in_reqs,
        output_guarantees=out_guars,
        workspace_bytes=int(win_composition.peak_workspace_bytes),
        resource_usage=win_pred["resource_summary"],
        composition=win_composition,
        bound_certificate=combined_cert,
        support_status=str(win_pred["support_status"]),
        coverage_status=str(win_pred["coverage_status"]),
        evidence_status=str(win_pred["evidence_status"]),
        witness_status="unwitnessed",
        T_vendor_optional_us=None,
        evidence_ids=all_eids,
        assumptions=tuple(assumptions),
        limitations=tuple(limitations),
    )
