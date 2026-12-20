"""Independent complete semantic coverage, resource feasibility, and workspace liveness verifier."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from gpu_perf_sim.analysis import AnalyzedWorkload, ContractionInfo, ReductionInfo, StatementAnalysis, simplify_index
from gpu_perf_sim.analysis.semantics import _infer_expr_dtype
from gpu_perf_sim.op_sim.compute import lookup_instruction_service, lookup_staged_transfer_mode
from gpu_perf_sim.op_sim.plans import (
    InstructionGroup,
    KernelPlan,
    LoopPhase,
    MemoryAccess,
    ProgramPlan,
    RealizationObligation,
    ReductionAssociationContract,
    _hashable_nested_value,
)
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.residency import evaluate_residency
from gpu_perf_sim.op_sim.specs import ExecutionContext, TemporaryAllocation
from gpu_perf_sim.spec import (
    AddIndex,
    AxisRef,
    Binary,
    Collective,
    DType,
    Expr,
    FloorDivIndex,
    Fold,
    IndexExpr,
    IndirectIndex,
    LetBinding,
    Load,
    ModIndex,
    MulIndex,
    NumericalContract,
    StoreOutput,
    TensorView,
    Unary,
    Update,
    Var,
    free_axes_ordered,
    walk_ast_scoped,
)
from gpu_perf_sim.spec.expressions import _try_to_affine_terms
from gpu_perf_sim.strategy.transforms import (
    ASSOCIATIVE_COMBINE_OPS,
    Rewrite,
    RewriteSite,
    SiteId,
    SiteIdentifier,
    verify_rewrite_certificate,
)

_EVENT_INT_SUFFIX_RE = re.compile(r"^(?:[A-Za-z_]+)?(\d+)$")

DISTRIBUTED_UNSUPPORTED_MSG: str = (
    "Distributed multi-rank collective lowering is unsupported until R5 connects the fabric plan builder"
)
LEGALITY_VERIFIER_VERSION: str = "legality_verifier_v2.5d"

_HW_RESIDENCY_CACHE: Dict[Tuple[int, int, Optional[int], Any], Tuple[Any, Any]] = {}
_HW_INST_SVC_CACHE: Dict[Tuple[int, str, str, str, Optional[int]], Tuple[Any, Dict[str, Any]]] = {}
_HW_STAGING_CACHE: Dict[Tuple[int, str, int], Tuple[Any, Optional[str], int]] = {}
_HW_DIGEST_CACHE: Dict[int, Tuple[Any, str]] = {}
_ANALYZED_DIGEST_CACHE: Dict[int, Tuple[Any, str, str, str]] = {}


def _cached_evaluate_residency(grid: Any, live_values: Any, hw: HardwareProfile) -> Any:
    key = (id(hw), grid.threads_per_cta, grid.residency_limit, live_values)
    hit = _HW_RESIDENCY_CACHE.get(key)
    if hit is not None and hit[0] is hw:
        return hit[1]
    probe_res = evaluate_residency(grid, live_values, hw)
    if len(_HW_RESIDENCY_CACHE) > 8192:
        _HW_RESIDENCY_CACHE.clear()
    _HW_RESIDENCY_CACHE[key] = (hw, probe_res)
    return probe_res


def _cached_lookup_inst_svc(grp: InstructionGroup, hw: HardwareProfile) -> Dict[str, Any]:
    key = (id(hw), grp.op_class, grp.unit_kind, grp.dtype, grp.active_waves_per_cta)
    hit = _HW_INST_SVC_CACHE.get(key)
    if hit is not None and hit[0] is hw:
        return hit[1]
    svc = lookup_instruction_service(grp, hw)
    if len(_HW_INST_SVC_CACHE) > 4096:
        _HW_INST_SVC_CACHE.clear()
    _HW_INST_SVC_CACHE[key] = (hw, svc)
    return svc


def _ceil_div(num: int, den: int) -> int:
    if num <= 0:
        return 0
    return (num + den - 1) // den


def _device_sort_key(dev_id: Any) -> Tuple[int, Any]:
    if isinstance(dev_id, int) and not isinstance(dev_id, bool):
        return (0, dev_id)
    return (1, str(dev_id))


def _build_plan_event_timeline_map(plan: Optional[ProgramPlan]) -> Dict[str, int]:
    """Canonical event-token-to-timeline coordinate map shared with `op_sim.predict`."""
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
        for ph in kp.all_phases:
            timeline[ph.phase_id] = phase_idx
            timeline[f"{kp.kernel_id}:{ph.phase_id}"] = phase_idx
            timeline[f"{ph.phase_id}:start"] = phase_idx
            timeline[f"{ph.phase_id}:end"] = phase_idx + 1
            timeline[f"after_{ph.phase_id}"] = phase_idx + 1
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


def _normalize_device_events(
    allocs: Sequence[TemporaryAllocation],
    plan: Optional[ProgramPlan] = None,
) -> List[Tuple[TemporaryAllocation, int, int]]:
    """Map acquire/release event markers onto monotone integer time coordinates, rejecting reversed intervals."""
    if all(
        isinstance(a.acquire_event, int)
        and not isinstance(a.acquire_event, bool)
        and isinstance(a.release_event, int)
        and not isinstance(a.release_event, bool)
        for a in allocs
    ):
        out_int: List[Tuple[TemporaryAllocation, int, int]] = []
        for a in allocs:
            acq_i = int(a.acquire_event)
            rel_i = int(a.release_event)
            if rel_i < acq_i:
                raise ValueError(
                    f"Reversed TemporaryAllocation interval [{a.acquire_event!r}, {a.release_event!r}) "
                    f"on allocation_id={a.allocation_id!r}"
                )
            out_int.append((a, acq_i, rel_i))
        return out_int

    timeline = _build_plan_event_timeline_map(plan)
    raw_tokens: Set[str] = set()
    for a in allocs:
        if not (isinstance(a.acquire_event, int) and not isinstance(a.acquire_event, bool)):
            raw_tokens.add(str(a.acquire_event))
        if not (isinstance(a.release_event, int) and not isinstance(a.release_event, bool)):
            raw_tokens.add(str(a.release_event))

    token_map: Dict[str, int] = {}
    if raw_tokens and all(tok in timeline for tok in raw_tokens):
        token_map = {tok: timeline[tok] for tok in raw_tokens}
    else:
        all_numeric = True
        for tok in raw_tokens:
            m = _EVENT_INT_SUFFIX_RE.match(tok)
            if m is None:
                all_numeric = False
                break
            token_map[tok] = int(m.group(1))
        if not all_numeric:
            next_idx = (max(timeline.values()) + 1) if timeline else 0
            for tok in sorted(raw_tokens):
                if tok in timeline:
                    token_map[tok] = timeline[tok]
                else:
                    token_map[tok] = next_idx
                    next_idx += 1

    normalized: List[Tuple[TemporaryAllocation, int, int]] = []
    for a in allocs:
        acq = (
            int(a.acquire_event)
            if isinstance(a.acquire_event, int) and not isinstance(a.acquire_event, bool)
            else token_map[str(a.acquire_event)]
        )
        rel = (
            int(a.release_event)
            if isinstance(a.release_event, int) and not isinstance(a.release_event, bool)
            else token_map[str(a.release_event)]
        )
        if rel < acq:
            raise ValueError(
                f"Reversed TemporaryAllocation interval [{a.acquire_event!r} -> {acq}, "
                f"{a.release_event!r} -> {rel}) on allocation_id={a.allocation_id!r}"
            )
        normalized.append((a, acq, rel))
    return normalized


def compute_peak_workspace_bytes(
    temporary_allocations: Sequence[TemporaryAllocation],
    plan: Optional[ProgramPlan] = None,
) -> Tuple[int, Tuple[Tuple[Any, int], ...]]:
    """Compute exact per-device storage-region liveness-interval union peak workspace bytes.

    Implements:
        W_peak_d = max_t | union_{a in A_d(t)} StorageRegion(a) |
    with half-open `[acquire_event, release_event)` reuse, `storage_region` deduplication,
    and strict rejection of reversed intervals (`release_event < acquire_event`).
    """
    alloc_seq = tuple(temporary_allocations)
    if not alloc_seq:
        return 0, ()

    for a in alloc_seq:
        if not isinstance(a, TemporaryAllocation):
            raise TypeError(
                f"temporary_allocations must contain TemporaryAllocation instances, got {type(a).__name__}"
            )

    by_device: Dict[Any, List[TemporaryAllocation]] = {}
    for a in alloc_seq:
        by_device.setdefault(a.device_id, []).append(a)

    per_device_peaks: List[Tuple[Any, int]] = []
    for dev_id in sorted(by_device.keys(), key=_device_sort_key):
        dev_allocs = _normalize_device_events(by_device[dev_id], plan=plan)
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


@dataclass(frozen=True)
class LegalityCertificate:
    """Auditable semantic coverage, hardware feasibility, workspace liveness, and digest-bound proof record."""

    is_legal: bool
    violations: Tuple[str, ...]
    coverage_proof: Mapping[str, Any]
    peak_workspace_bytes: int
    per_device_peak_workspace_bytes: Tuple[Tuple[Any, int], ...]
    checked_rewrites: int
    certificate_digest: str = ""
    bound_plan_digest: str = ""
    verifier_version: str = LEGALITY_VERIFIER_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.is_legal, bool):
            raise TypeError("LegalityCertificate.is_legal must be bool")
        object.__setattr__(self, "violations", tuple(str(v) for v in self.violations))
        if not isinstance(self.coverage_proof, Mapping):
            raise TypeError("LegalityCertificate.coverage_proof must be a Mapping")
        object.__setattr__(self, "coverage_proof", MappingProxyType(dict(self.coverage_proof)))
        if (
            isinstance(self.peak_workspace_bytes, bool)
            or not isinstance(self.peak_workspace_bytes, int)
            or self.peak_workspace_bytes < 0
        ):
            raise ValueError("LegalityCertificate.peak_workspace_bytes must be a non-negative int")
        norm_pd = tuple((pair[0], int(pair[1])) for pair in self.per_device_peak_workspace_bytes)
        object.__setattr__(self, "per_device_peak_workspace_bytes", norm_pd)
        if (
            isinstance(self.checked_rewrites, bool)
            or not isinstance(self.checked_rewrites, int)
            or self.checked_rewrites < 0
        ):
            raise ValueError("LegalityCertificate.checked_rewrites must be a non-negative int")
        if not isinstance(self.certificate_digest, str):
            raise TypeError("LegalityCertificate.certificate_digest must be str")
        if not isinstance(self.bound_plan_digest, str):
            raise TypeError("LegalityCertificate.bound_plan_digest must be str")
        if not isinstance(self.verifier_version, str) or not self.verifier_version:
            raise ValueError("LegalityCertificate.verifier_version must be a non-empty str")


def _canonical_access_tuple(acc: MemoryAccess) -> Tuple[Any, ...]:
    ar_tup: Any = None
    if acc.access_relation is not None:
        ar = acc.access_relation
        ar_tup = (
            ar.allocation_id,
            ar.storage_base,
            ar.tensor_shape,
            ar.tensor_strides_bits,
            ar.element_bits,
            ar.origin_bits,
            ar.dim_axis_strides,
            ar.dim_axis_divisors,
            ar.dim_window_extents,
            ar.dim_loop_step,
            ar.access_class,
            ar.allocation_version,
            _hashable_nested_value(ar.index_sites),
            _hashable_nested_value(ar.wave_lane_mapping),
            ar.movement_contract,
            ar.cache_domain_id,
            ar.dim_distinct_counts,
            ar.cta_distinct_elements,
            ar.segment_lengths,
        )
    return (
        acc.access_id,
        acc.allocation_id,
        acc.direction,
        acc.element_bytes,
        acc.vector_bytes_per_lane,
        acc.lane_address_pattern,
        acc.active_lanes_per_wave,
        acc.row_pitch_bytes,
        acc.cta_contiguous_span_bytes,
        acc.wave_stride_bytes,
        acc.cta_stride_bytes,
        acc.unique_bytes,
        acc.allocated_bytes,
        acc.issued_bytes_per_cta,
        acc.issued_byte_scope,
        acc.buffer_id,
        acc.access_role,
        acc.independent_load_groups,
        acc.dependency_group,
        acc.cache_policy,
        acc.is_indirect,
        acc.gather_unique_lines_per_wave,
        round(float(acc.broadcast_factor), 10),
        acc.allocation_ownership,
        acc.address_dependency_kind,
        acc.lane_local_pattern,
        ar_tup,
    )


def _canonical_phase_tuple(ph: LoopPhase) -> Tuple[Any, ...]:
    return (
        ph.phase_id,
        ph.iterations,
        tuple(
            (
                g.group_id,
                g.op_class,
                round(float(g.count_per_wave), 10),
                g.unit_kind,
                g.dtype,
                g.dependency_depth,
                g.active_waves_per_cta,
                g.resource_hint,
            )
            for g in ph.instructions
        ),
        tuple(_canonical_access_tuple(m) for m in ph.memory_accesses),
        tuple(
            (
                e.src_id,
                e.dst_id,
                e.iter_distance,
                e.kind,
                round(float(e.min_delay_ns), 10) if e.min_delay_ns is not None else None,
            )
            for e in ph.edges
        ),
        ph.barriers_per_iter,
        ph.barrier_waves,
        ph.shuffles_per_iter,
        ph.shuffle_instruction_count,
        ph.shuffle_dependency_depth,
        ph.shuffle_width,
        ph.staging_mode,
        ph.staging_depth,
        ph.recomputation_multiplier,
    )


def compute_structural_plan_digest(plan: ProgramPlan) -> str:
    """Compute SHA-256 structural digest over `plan` including `realization_obligations` (invariant to cosmetic `plan_id`)."""
    if not isinstance(plan, ProgramPlan):
        raise TypeError(f"Expected ProgramPlan, got {type(plan).__name__}")
    kernels_tup = tuple(
        (
            kp.kernel_id,
            kp.role,
            (
                kp.grid.grid_shape,
                kp.grid.threads_per_cta,
                kp.grid.logical_task_shape,
                kp.grid.productive_ctas,
                kp.grid.cta_index_mapping,
                round(float(kp.grid.active_predicate_fraction), 10),
                kp.grid.residency_limit,
                kp.grid.placement_assumption,
                kp.grid.task_mapping,
            ),
            kp.live_values,
            tuple(_canonical_phase_tuple(p) for p in kp.prologue_phases),
            tuple(_canonical_phase_tuple(p) for p in kp.loop_phases),
            tuple(_canonical_phase_tuple(p) for p in kp.epilogue_phases),
            kp.scratch_read_bytes,
            kp.scratch_write_bytes,
            kp.execution_provenance,
            kp.produced_tensors,
        )
        for kp in plan.kernels
    )
    obls_tup = tuple(
        (
            o.semantic_site_id,
            o.statement_index,
            o.result_name,
            o.required_domain_points,
            o.required_reduction_points,
            o.input_tensor_names,
            o.physical_kernel_ids,
            o.physical_phase_ids,
            o.expected_combine_op,
            round(float(o.expected_min_compute_ops), 8),
            o.transformation_certificate_ids,
            o.reduction_association,
        )
        for o in plan.realization_obligations
    )
    meta_tup = _hashable_nested_value(plan.metadata) if plan.metadata else ()
    preimage = repr(
        (
            plan.operator_id,
            plan.strategy_family,
            plan.execution_provenance,
            kernels_tup,
            plan.temporary_allocations,
            plan.output_producer_events,
            obls_tup,
            meta_tup,
        )
    )
    return hashlib.sha256(preimage.encode("utf-8")).hexdigest()


def _cached_profile_digest(hw: HardwareProfile) -> str:
    hit = _HW_DIGEST_CACHE.get(id(hw))
    if hit is not None and hit[0] is hw:
        return hit[1]
    canon = json.dumps(hw.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    dig = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    if len(_HW_DIGEST_CACHE) > 256:
        _HW_DIGEST_CACHE.clear()
    _HW_DIGEST_CACHE[id(hw)] = (hw, dig)
    return dig


def _cached_analyzed_digests(analyzed: AnalyzedWorkload) -> Tuple[str, str, str]:
    hit = _ANALYZED_DIGEST_CACHE.get(id(analyzed))
    if hit is not None and hit[0] is analyzed:
        return hit[1], hit[2], hit[3]
    d_math = hashlib.sha256(
        repr(
            (
                analyzed.spec.name,
                analyzed.spec.all_axes(),
                analyzed.spec.tensors,
                analyzed.spec.body,
                analyzed.spec.mesh,
                analyzed.spec.global_predicates,
            )
        ).encode("utf-8")
    ).hexdigest()
    if analyzed.binding is None:
        d_bind = hashlib.sha256(b"binding:none").hexdigest()
    else:
        b = analyzed.binding
        inc_items = (
            None
            if b.token_destination_incidence is None
            else tuple(sorted(b.token_destination_incidence.items()))
        )
        d_bind = hashlib.sha256(
            repr(
                (
                    tuple(sorted(b.segment_lengths.items())),
                    tuple(sorted(b.scalar_bindings.items())),
                    inc_items,
                )
            ).encode("utf-8")
        ).hexdigest()
    d_num = hashlib.sha256(repr(analyzed.spec.numerics).encode("utf-8")).hexdigest()
    if len(_ANALYZED_DIGEST_CACHE) > 1024:
        _ANALYZED_DIGEST_CACHE.clear()
    _ANALYZED_DIGEST_CACHE[id(analyzed)] = (analyzed, d_math, d_bind, d_num)
    return d_math, d_bind, d_num


def compute_legality_certificate_digest(
    analyzed: AnalyzedWorkload,
    plan: ProgramPlan,
    hw: HardwareProfile,
    ctx: ExecutionContext,
    *,
    is_legal: bool,
    violations: Sequence[str],
    verifier_version: str = LEGALITY_VERIFIER_VERSION,
) -> Tuple[str, str]:
    """Compute `(certificate_digest, bound_plan_digest)` over `(D_math | D_binding | D_plan | D_profile | D_numerics | D_obligations | V_verifier)`."""
    d_math, d_binding, d_numerics = _cached_analyzed_digests(analyzed)
    d_plan = compute_structural_plan_digest(plan)
    d_profile = _cached_profile_digest(hw)
    d_obligations = hashlib.sha256(
        repr(tuple(o.to_dict() for o in plan.realization_obligations)).encode("utf-8")
    ).hexdigest()
    v_tag = (
        f"{verifier_version}|ws_limit={ctx.workspace_limit_bytes}|"
        f"is_legal={int(bool(is_legal))}|violations={tuple(str(v) for v in violations)!r}"
    )
    combined = f"{d_math}|{d_binding}|{d_plan}|{d_profile}|{d_numerics}|{d_obligations}|{v_tag}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest(), d_plan


def _tensor_shard_factor(tv: TensorView, analyzed: AnalyzedWorkload) -> int:
    if not tv.ownership.sharding:
        return 1
    factor = 1
    for m_ax in tv.ownership.sharding:
        if m_ax is not None:
            factor *= analyzed.spec.mesh.axis_size(m_ax)
    return factor


def _required_output_bounds_bytes(
    tv: TensorView,
    analyzed: AnalyzedWorkload,
) -> Tuple[int, int, int, int]:
    """Return `(min_bytes, expected_bytes, max_bytes, local_capacity_bytes)` for an output TensorView."""
    shard_factor = _tensor_shard_factor(tv, analyzed)
    local_cap_elems = _ceil_div(tv.num_elements(), shard_factor)
    eb = tv.element_bits()
    local_cap_bytes = _ceil_div(local_cap_elems * eb, 8)

    write_infos = []
    has_store_output = False
    has_collective_write = False
    saw_writer_stmt = False
    writer_active_points = 0
    for sa, stmt in zip(analyzed.statements, analyzed.spec.body):
        if sa.is_collective and isinstance(stmt, Collective):
            if stmt.output_ref == tv.name:
                has_collective_write = True
            continue
        is_stmt_writer = (isinstance(stmt, StoreOutput) and stmt.tensor == tv.name) or (
            isinstance(stmt, Update) and stmt.target == tv.name
        )
        if isinstance(stmt, StoreOutput) and stmt.tensor == tv.name:
            has_store_output = True
        if is_stmt_writer:
            saw_writer_stmt = True
            writer_active_points += sa.domain_stats.active_points
        for acc in sa.accesses:
            if acc.tensor_name == tv.name and acc.role in ("write", "update"):
                write_infos.append(acc)

    if has_collective_write and not write_infos:
        return local_cap_bytes, local_cap_bytes, local_cap_bytes, local_cap_bytes

    if saw_writer_stmt and writer_active_points == 0 and not has_collective_write:
        return 0, 0, 0, local_cap_bytes

    if not write_infos:
        if tv.role == "output":
            return local_cap_bytes, local_cap_bytes, local_cap_bytes, local_cap_bytes
        return 0, 0, local_cap_bytes, local_cap_bytes

    if len(write_infos) == 1:
        acc0 = write_infos[0]
        min_el = min(local_cap_elems, _ceil_div(acc0.cardinality.lower_bound, shard_factor))
        est_el = min(local_cap_elems, _ceil_div(acc0.distinct_elements, shard_factor))
        max_el = min(local_cap_elems, _ceil_div(acc0.cardinality.upper_bound, shard_factor))
    else:
        per_min = [_ceil_div(a.cardinality.lower_bound, shard_factor) for a in write_infos]
        per_est = [_ceil_div(a.distinct_elements, shard_factor) for a in write_infos]
        per_max = [_ceil_div(a.cardinality.upper_bound, shard_factor) for a in write_infos]
        if has_store_output:
            min_el = min(local_cap_elems, max(per_min))
            est_el = min(local_cap_elems, sum(per_est))
            max_el = min(local_cap_elems, sum(per_max))
        else:
            min_el = min(local_cap_elems, max(per_min))
            est_el = min(local_cap_elems, max(per_est))
            max_el = min(local_cap_elems, min(local_cap_elems, sum(per_max)))

    min_b = _ceil_div(min_el * eb, 8)
    est_b = _ceil_div(est_el * eb, 8)
    max_b = _ceil_div(max_el * eb, 8)
    return min_b, est_b, max_b, local_cap_bytes


def _is_matrix_instruction_group(grp_op_class: str, grp_unit_kind: str) -> bool:
    op_low = grp_op_class.strip().lower()
    return (
        grp_unit_kind in {"matrix_wave_inst", "matrix_math_op"}
        or op_low.startswith(("mma", "matrix", "wgmma", "mfma", "tensor"))
        or "mma" in op_low
    )


def _matrix_issue_per_wave(grp: InstructionGroup, svc: Mapping[str, Any]) -> Optional[Tuple[int, int]]:
    """Return whole instructions and physical math operations, or None for an unrealizable count.

    Validate before multiplying by waves, iterations or CTAs. Fractional instructions
    on separate waves cannot be pooled into one instruction.
    """
    per_atom = float(svc.get("math_ops_per_step") or 0)
    if not per_atom.is_integer() or per_atom <= 0 or not float(grp.count_per_wave).is_integer():
        return None
    count = int(grp.count_per_wave)
    atom_ops = int(per_atom)
    if grp.unit_kind in {"matrix_math_op", "math_op"}:
        count, remainder = divmod(count, atom_ops)
        if remainder:
            return None
    return count, count * atom_ops


def _dense_matrix_atom_floor(
    analyzed: AnalyzedWorkload, statements: Set[int], hw: HardwareProfile, mode: str
) -> int:
    """Minimum grid of whole instruction tiles for dense, rectangular contractions.

    The product of per-axis ceilings matters. Padding on one axis cannot
    supply missing iterations on another. Masked and segmented sites retain
    their separate logical coverage checks.
    """
    modes = hw.core["matrix_modes"].value
    tile = modes[mode].get("tile_mnk")
    if not tile or len(tile) != 3 or not all(isinstance(x, int) and x > 0 for x in tile):
        return 0
    required = 0
    for s_idx in statements:
        for site in analyzed.statements[s_idx].contractions:
            extents = (site.m_extent, site.n_extent, site.k_extent)
            if site.has_segmented_domain or site.active_macs.lower_bound != site.batch_extent * math.prod(extents):
                continue
            required += site.batch_extent * math.prod(_ceil_div(n, t) for n, t in zip(extents, tile))
    return required


def _staging_capability(phase: LoopPhase, hw: HardwareProfile) -> Tuple[Optional[str], int]:
    """Cache only the profile lookup. Each phase must prove its own geometry."""
    mode = phase.staging_mode
    if mode is None:
        return None, 0
    ckey = (id(hw), mode, phase.staging_depth)
    hit = _HW_STAGING_CACHE.get(ckey)
    if hit is not None and hit[0] is hw:
        return hit[1], hit[2]

    reason_tmpl: Optional[str] = None
    alignment = 0
    if mode == "async_global_to_shared":
        info = lookup_staged_transfer_mode(
            "global",
            "shared",
            phase.staging_depth,
            hw,
            prefer_async=True,
            async_capable=True,
        )
        if info is None or not bool(info.get("is_async", False)):
            reason_tmpl = (
                f"LoopPhase {{phase_id!r}} requests staging_mode={mode!r} "
                f"(depth={phase.staging_depth}), which is unsupported by HardwareProfile"
            )
        else:
            # The service lookup supplies a default alignment for costing.
            # Only the matched descriptor can establish a physical constraint.
            modes = hw.core["staged_transfer_modes"].value["modes"]
            alignment = int(modes[info["mode_id"]].get("alignment_bytes") or 0)
    elif mode in {"sync_global_to_shared", "shared_stage"}:
        info = lookup_staged_transfer_mode(
            "global",
            "shared",
            phase.staging_depth,
            hw,
            prefer_async=False,
            async_capable=False,
        )
        if info is None:
            reason_tmpl = (
                f"LoopPhase {{phase_id!r}} requests staging_mode={mode!r} "
                f"(depth={phase.staging_depth}), which is unsupported by HardwareProfile"
            )
    elif mode == "register_prefetch":
        info = lookup_staged_transfer_mode(
            "global",
            "register",
            phase.staging_depth,
            hw,
            prefer_async=False,
        )
        if info is None:
            reason_tmpl = (
                f"LoopPhase {{phase_id!r}} requests staging_mode={mode!r} "
                f"(depth={phase.staging_depth}), which is unsupported by HardwareProfile"
            )
    else:
        reason_tmpl = f"LoopPhase {{phase_id!r}} uses unrecognized staging_mode={mode!r}"

    if len(_HW_STAGING_CACHE) > 1024:
        _HW_STAGING_CACHE.clear()
    _HW_STAGING_CACHE[ckey] = (hw, reason_tmpl, alignment)
    return reason_tmpl, alignment


def _check_phase_staging_supported(
    phase: LoopPhase, hw: HardwareProfile, analyzed: Optional[AnalyzedWorkload] = None,
) -> Optional[str]:
    reason, alignment = _staging_capability(phase, hw)
    if reason is not None:
        return reason.format(phase_id=phase.phase_id)
    if alignment <= 0:
        return None
    # A native asynchronous copy cannot silently use a scalar register path.
    # Check only the staged operands: independent direct loads may be narrower.
    for acc in phase.memory_accesses:
        if acc.direction != "staged_global_to_shared":
            continue
        strides = (acc.vector_bytes_per_lane, acc.row_pitch_bytes, acc.cta_contiguous_span_bytes,
                   acc.wave_stride_bytes, acc.cta_stride_bytes, acc.issued_bytes_per_cta)
        incompatible = any(n % alignment for n in strides)
        bits = alignment * 8
        tv = analyzed.tensor_map.get(acc.allocation_id) if analyzed is not None else None
        if tv is not None:
            incompatible |= tv.effective_alignment_bits() % bits != 0
        ar = acc.access_relation
        if ar is not None:
            incompatible |= ar.origin_bits % bits != 0
            for extent, stride, step in zip(ar.tensor_shape, ar.tensor_strides_bits, ar.dim_loop_step):
                if extent > 1 and stride != ar.element_bits and stride % bits:
                    incompatible = True
                if phase.iterations > 1 and step * stride % bits:
                    incompatible = True
        if incompatible:
            return (
                f"LoopPhase {phase.phase_id!r} {phase.staging_mode} access {acc.access_id!r} "
                f"violates {alignment} B alignment or transfer granularity "
                f"(lane={acc.vector_bytes_per_lane} B, pitch={acc.row_pitch_bytes} B)"
            )
    return None


def _phase_compute_ops(
    kp: KernelPlan,
    ph: LoopPhase,
    wave_width: int,
    hw: HardwareProfile,
    svc_cache: Dict[Tuple[str, str, str, Optional[int]], Dict[str, Any]],
) -> Tuple[float, float]:
    """Return `(contraction_capable_flops, total_math_and_alu_ops)` realized by `(kp, ph)`."""
    if kp.grid.productive_ctas <= 0 or ph.iterations <= 0:
        return 0.0, 0.0

    waves_cta = max(1, _ceil_div(kp.grid.threads_per_cta, wave_width))
    phase_waves = float(kp.grid.productive_ctas * ph.iterations * waves_cta * ph.recomputation_multiplier)
    con_flops = 0.0
    tot_ops = 0.0

    for grp in ph.instructions:
        op_low = grp.op_class.strip().lower()
        if op_low in {"shared_load", "shared_store", "smem_load", "smem_store", "lds", "sts"}:
            continue
        is_mat = _is_matrix_instruction_group(grp.op_class, grp.unit_kind)
        cache_k = (grp.op_class, grp.unit_kind, grp.dtype, grp.active_waves_per_cta)
        svc = svc_cache.get(cache_k)
        if svc is None:
            svc = _cached_lookup_inst_svc(grp, hw)
            svc_cache[cache_k] = svc

        eff_w = (
            float(grp.active_waves_per_cta)
            if grp.active_waves_per_cta is not None
            else float(waves_cta)
        )
        eff_phase_waves = float(kp.grid.productive_ctas * ph.iterations * ph.recomputation_multiplier) * eff_w

        if is_mat:
            issue = _matrix_issue_per_wave(grp, svc)
            if issue is None or eff_w > waves_cta:
                continue
            ops = eff_phase_waves * issue[1]
            con_flops += ops
            tot_ops += ops
        elif grp.unit_kind == "math_op":
            ops = eff_phase_waves * float(grp.count_per_wave)
            if op_low in {"fma", "vfma", "mad", "fp32_fma", "fp16x2_fma", "bf16_fma", "mul", "add", "int32_mul", "int32_add"}:
                con_flops += ops
            tot_ops += ops
        elif grp.unit_kind == "wave_op":
            ops = eff_phase_waves * float(grp.count_per_wave) * float(wave_width)
            tot_ops += ops
        else:
            lane_ops = eff_phase_waves * float(wave_width) * float(grp.count_per_wave)
            is_fma = ("fma" in op_low or op_low in {"vfma", "mad"})
            flop_mult = 2.0 if is_fma else 1.0
            if is_fma or op_low in {"mul", "add", "vector_fp", "int32_mul", "int32_add"}:
                con_flops += lane_ops * flop_mult
            tot_ops += lane_ops * flop_mult

    if ph.shuffle_instruction_count > 0:
        tot_ops += phase_waves * float(wave_width) * float(ph.shuffle_instruction_count)

    return con_flops, tot_ops


def _required_statement_contraction_flops(
    s_idx: int,
    sa: StatementAnalysis,
    analyzed: AnalyzedWorkload,
) -> float:
    """Compute mandatory contraction FLOPs for statement `s_idx`, including all Fold reduction axes."""
    if sa.domain_stats.active_points <= 0 or not sa.contractions:
        return 0.0

    stmt = analyzed.spec.body[s_idx]
    fold_axes_sets: List[Tuple[str, ...]] = []
    if not isinstance(stmt, Collective):
        for node, _ in walk_ast_scoped(stmt.expr):
            if isinstance(node, Fold) and node.combine == "sum" and node.emit == "final":
                fold_axes_sets.append(node.axes)

    total_flops = 0.0
    for c_idx, c_info in enumerate(sa.contractions):
        req_macs = max(float(c_info.active_macs.lower_bound), float(c_info.active_macs.estimate))
        if not c_info.has_segmented_domain and sa.domain_stats.cardinality.proof == "exact":
            matched_fold_axes = c_info.k_axes
            if c_idx < len(fold_axes_sets):
                cand_axes = fold_axes_sets[c_idx]
                if set(c_info.k_axes).issubset(set(cand_axes)):
                    matched_fold_axes = cand_axes
            elif len(sa.contractions) == 1 and len(fold_axes_sets) == 1:
                matched_fold_axes = fold_axes_sets[0]
            full_red_vol = math.prod(
                max(1, analyzed.axis_map[a].extent)
                for a in matched_fold_axes
                if a in analyzed.axis_map
            )
            geom_macs = float(sa.domain_stats.active_points * full_red_vol)
            if geom_macs > req_macs:
                req_macs = geom_macs
        total_flops += 2.0 * req_macs
    return total_flops


def _exact_int_ops_covered(phys_ops: float, req_ops: float) -> Tuple[bool, int, int]:
    """Exact integer semantic coverage comparison (ZERO 1% / 0.99 deficit tolerance)."""
    req_exact = int(math.ceil(float(req_ops) - 1e-9))
    phys_exact = int(math.floor(float(phys_ops) + 1e-6))
    return (phys_exact >= req_exact), phys_exact, req_exact


def _is_reduction_reassoc_permitted(
    r_info: ReductionInfo,
    numerics: NumericalContract,
) -> bool:
    acc_pol = numerics.accumulation
    return bool(
        r_info.order == "permutable"
        and r_info.emit == "final"
        and r_info.combine in ASSOCIATIVE_COMBINE_OPS
        and acc_pol.allow_reassociation
        and not acc_pol.require_deterministic_reduction
        and not acc_pol.require_bitwise_determinism
    )


def _is_contraction_reassoc_permitted(
    c_info: ContractionInfo,
    numerics: NumericalContract,
) -> bool:
    acc_pol = numerics.accumulation
    return bool(
        c_info.reassociation_permitted
        and acc_pol.allow_reassociation
        and not acc_pol.require_deterministic_reduction
        and not acc_pol.require_bitwise_determinism
    )


def _op_class_matches_combine_op(op_class: str, dtype: str, expected_combine: str) -> bool:
    """Strictly verify physical InstructionGroup.op_class compatibility with `expected_combine`."""
    op_low = op_class.strip().lower()
    dt_low = dtype.strip().lower()
    exp = expected_combine.strip().lower()
    if exp == "sum":
        if op_low in {"add", "sum", "fma", "vfma", "mad", "fp32_fma", "fp16x2_fma", "bf16_fma", "int32_add"}:
            return True
        if op_low == "vector_fp" and dt_low in {"fp16", "f16", "fp16x2", "bf16"}:
            return True
        return False
    if exp == "prod":
        if op_low in {"mul", "prod", "int32_mul"}:
            return True
        if op_low == "vector_fp" and dt_low in {"fp16", "f16", "fp16x2", "bf16"}:
            return True
        return False
    if exp == "max":
        return op_low in {"max", "fmax", "imax", "vector_fp", "int_alu", "int32_alu", "alu"}
    if exp == "min":
        return op_low in {"min", "fmin", "imin", "vector_fp", "int_alu", "int32_alu", "alu"}
    if exp in {"and", "or", "xor"}:
        return op_low in {exp, "int_alu", "int32_alu", "alu"}
    return op_low == exp


def _merge_kernel_matches_combine_op(mkp: KernelPlan, expected_combine: str) -> Tuple[bool, str]:
    """Verify a split-reduction Pass-2 merge kernel executes a combine op matching `expected_combine`."""
    exp = expected_combine.strip().lower()
    all_grps: List[InstructionGroup] = [
        grp
        for ph in mkp.all_phases
        for grp in ph.instructions
        if not grp.group_id.endswith("_addr_step")
    ]
    if not all_grps:
        return False, f"Split-merge kernel {mkp.kernel_id!r} has no combine InstructionGroup"

    hinted = [
        g for g in all_grps if g.resource_hint is not None and g.resource_hint.startswith("combine:")
    ]
    if hinted:
        for g in hinted:
            hint_op = str(g.resource_hint).split(":", 1)[1].strip().lower()
            if hint_op != exp:
                return (
                    False,
                    f"Split-merge kernel {mkp.kernel_id!r} has combine hint {g.resource_hint!r}, "
                    f"expected 'combine:{exp}'",
                )
            if not _op_class_matches_combine_op(g.op_class, g.dtype, exp):
                return (
                    False,
                    f"Split-merge kernel {mkp.kernel_id!r} uses incompatible op_class={g.op_class!r} "
                    f"(dtype={g.dtype!r}) for combine={exp!r} despite resource_hint={g.resource_hint!r}",
                )
        return True, ""

    if any(_op_class_matches_combine_op(g.op_class, g.dtype, exp) for g in all_grps):
        return True, ""
    op_classes = sorted({g.op_class.strip().lower() for g in all_grps})
    return (
        False,
        f"Split-merge kernel {mkp.kernel_id!r} uses op_classes={op_classes} without "
        f"matching combine op {exp!r}",
    )


def _is_pure_linear_homogeneous_sum_expr(
    expr: Expr,
    contractions: Sequence[ContractionInfo],
) -> bool:
    """Return True iff `expr` is strictly a linear `add` tree of top-level sum Folds with identical `acc_dtype`."""
    if len(contractions) < 2:
        return True
    first_acc = contractions[0].acc_dtype
    if any(c.acc_dtype != first_acc for c in contractions):
        return False

    cur = expr
    while isinstance(cur, Unary) and cur.op == "cast":
        cur = cur.x

    seen_folds: List[Fold] = []

    def _check_sum_tree(node: Expr) -> bool:
        if isinstance(node, Fold):
            if node.combine != "sum" or node.emit != "final":
                return False
            for sub, _ in walk_ast_scoped(node.expr):
                if isinstance(sub, Fold):
                    return False
            seen_folds.append(node)
            return True
        if isinstance(node, Binary) and node.op == "add":
            return _check_sum_tree(node.lhs) and _check_sum_tree(node.rhs)
        return False

    if not _check_sum_tree(cur):
        return False
    return len(seen_folds) == len(contractions)


def _expr_has_nested_folds_or_outer_reduction_dep(
    expr: Expr,
    domain_axes: Sequence[str],
) -> Tuple[bool, int]:
    """Return `(is_disjoint_top_level_folds, outer_op_count_per_point)` for `expr`."""
    dom_set = set(domain_axes)
    outer_ops_per_pt = 0
    valid = True

    def _walk_outer(node: Expr) -> None:
        nonlocal outer_ops_per_pt, valid
        if not valid:
            return
        if isinstance(node, Fold):
            for sub, _ in walk_ast_scoped(node.expr):
                if isinstance(sub, Fold):
                    valid = False
                    return
            return
        node_free = set(free_axes_ordered(node))
        if not node_free.issubset(dom_set):
            # Check non-Fold children directly
            pass
        if isinstance(node, Unary):
            if node.op != "cast":
                outer_ops_per_pt += 1
            _walk_outer(node.x)
        elif isinstance(node, Binary):
            outer_ops_per_pt += 1
            _walk_outer(node.lhs)
            _walk_outer(node.rhs)
        else:
            if not set(free_axes_ordered(node)).issubset(dom_set):
                valid = False

    _walk_outer(expr)
    return valid, outer_ops_per_pt


def _infer_statement_Map_for_plan(
    analyzed: AnalyzedWorkload,
    plan: ProgramPlan,
) -> Dict[str, Set[int]]:
    """Map `kernel_id -> set of realized statement indices` via obligations and written allocations."""
    k_to_stmts: Dict[str, Set[int]] = {kp.kernel_id: set() for kp in plan.kernels}
    for obl in plan.realization_obligations:
        if 0 <= obl.statement_index < len(analyzed.statements):
            for kid in obl.physical_kernel_ids:
                if kid in k_to_stmts:
                    k_to_stmts[kid].add(obl.statement_index)

    writer_stmts_by_alloc: Dict[str, Set[int]] = {}
    for s_idx, stmt in enumerate(analyzed.spec.body):
        if isinstance(stmt, StoreOutput):
            writer_stmts_by_alloc.setdefault(stmt.tensor, set()).add(s_idx)
        elif isinstance(stmt, LetBinding):
            writer_stmts_by_alloc.setdefault(f"tmp_let_{stmt.name}", set()).add(s_idx)
            writer_stmts_by_alloc.setdefault(stmt.name, set()).add(s_idx)
        else:
            sa = analyzed.statements[s_idx]
            for wb in sa.writes_bases:
                writer_stmts_by_alloc.setdefault(wb, set()).add(s_idx)

    # Map direct global writers and split-pass1 -> pass2 merge chains
    scratch_to_merge_stmts: Dict[str, Set[int]] = {}
    for kp in reversed(plan.kernels):
        direct_stmts: Set[int] = set(k_to_stmts.get(kp.kernel_id, set()))
        for ph in kp.all_phases:
            for acc in ph.memory_accesses:
                if acc.direction in {"write", "rmw"}:
                    if acc.allocation_id in writer_stmts_by_alloc:
                        direct_stmts |= writer_stmts_by_alloc[acc.allocation_id]
                    elif acc.allocation_id in scratch_to_merge_stmts:
                        direct_stmts |= scratch_to_merge_stmts[acc.allocation_id]
        k_to_stmts[kp.kernel_id] |= direct_stmts
        if direct_stmts:
            for ph in kp.all_phases:
                for acc in ph.memory_accesses:
                    if acc.direction in {"read", "rmw", "staged_global_to_shared"} and (
                        acc.allocation_ownership == "scratch" or acc.access_role == "scratch"
                    ):
                        scratch_to_merge_stmts.setdefault(acc.allocation_id, set()).update(direct_stmts)

    if len(analyzed.statements) == 1:
        for kid in k_to_stmts:
            k_to_stmts[kid].add(0)

    return k_to_stmts


def _traversal_bytes(ph: LoopPhase, access: MemoryAccess) -> int:
    """One traversal. A recomputation multiplier cannot create a later use."""
    if ph.iterations <= 0 or access.active_lanes_per_wave <= 0:
        return 0
    steps = ph.iterations if access.issued_byte_scope == "per_cta_per_iteration" else 1
    return steps * access.issued_bytes_per_cta


def _matches_index(expr: IndexExpr, node: Any) -> bool:
    """Compare a semantic coordinate to a serialized address, recursively."""
    if not isinstance(node, Mapping):
        return False
    expr = simplify_index(expr)
    kind = node.get("kind")
    affine = _try_to_affine_terms(expr)
    if affine is not None:
        return (kind == "affine" and node.get("offset") == affine[1]
                and tuple(map(tuple, node.get("terms", ()))) == tuple(affine[0].items()))
    if isinstance(expr, FloorDivIndex):
        return (kind == "floordiv" and node.get("divisor") == expr.divisor
                and _matches_index(expr.expr, node.get("dividend")))
    if isinstance(expr, ModIndex):
        return (kind == "mod" and node.get("modulus") == expr.modulus
                and _matches_index(expr.expr, node.get("dividend")))
    if isinstance(expr, (AddIndex, MulIndex)):
        return (kind == ("add" if isinstance(expr, AddIndex) else "mul")
                and _matches_index(expr.left, node.get("left"))
                and _matches_index(expr.right, node.get("right")))
    if isinstance(expr, IndirectIndex):
        args = node.get("args", ())
        return (kind == "indirect" and expr.table == node.get("table") and len(args) == len(expr.args)
                and all(_matches_index(ix, value) for ix, value in zip(expr.args, args)))
    # An axis list without the underlying value expression is insufficient.
    return False


def _covers_input(
    kp: KernelPlan, phase: LoopPhase, load: Load, min_bytes: int,
    analyzed: AnalyzedWorkload, reduction: ReductionInfo,
) -> bool:
    """Require an active load of this value, at this use, with sufficient traversal."""
    tv = analyzed.tensor_map.get(load.tensor)
    for acc in phase.memory_accesses:
        if acc.allocation_id != load.tensor or acc.direction not in {"read", "rmw", "staged_global_to_shared"}:
            continue
        if (acc.unique_bytes < min_bytes
                or kp.grid.productive_ctas * _traversal_bytes(phase, acc) < max(1, min_bytes)):
            continue
        ar = acc.access_relation
        if ar is None or ar.allocation_id != load.tensor:
            continue
        if tv and (ar.tensor_shape != tv.shape or ar.origin_bits != tv.origin_bits
                   or ar.element_bits != tv.element_bits()):
            continue
        # Byte counts alone cannot distinguish shifted, transposed or repeated
        # windows. All coordinates must match within a single tap.
        strides = tv.effective_strides_bits() if tv else ar.tensor_strides_bits
        if load.indices and not any(
            len(site["dims"]) == len(load.indices) == len(strides) and all(
                _matches_index(ix, dim) and dim.get("signed_stride_bits") == stride
                for ix, dim, stride in zip(load.indices, site["dims"], strides)
            )
            for site in ar.index_sites if "dims" in site
        ):
            continue
        if (len(ar.index_sites) == 1 and not reduction.has_segmented_domain
                and len(load.indices) == len(ar.tensor_shape)):
            # A full, unit-stride reduced dimension must advance without holes.
            valid = True
            for ix, extent, window, step in zip(
                load.indices, ar.tensor_shape, ar.dim_window_extents, ar.dim_loop_step,
            ):
                if (isinstance(ix, AxisRef) and ix.name in reduction.reduction_axes
                        and analyzed.axis_map[ix.name].extent == extent and window < extent
                        and (step <= 0 or step > window or window + (phase.iterations - 1) * step < extent)):
                    valid = False
            if not valid:
                continue
        return True
    return False


def _shared_carry_bytes(first: LoopPhase, middle: Sequence[LoopPhase], last: LoopPhase) -> int:
    """Count each synchronized buffer once, bounded by both transfers and its allocation."""
    if not any(ph.iterations and ph.barriers_per_iter for ph in middle):
        return 0

    def buffers(ph: LoopPhase, direction: str) -> Dict[Tuple[str, str], int]:
        result: Dict[Tuple[str, str], int] = {}
        for acc in ph.memory_accesses:
            if acc.direction != direction or not acc.buffer_id:
                continue
            key = (acc.allocation_id, acc.buffer_id)
            covered = min(int(acc.allocated_bytes or 0), _traversal_bytes(ph, acc),
                          acc.unique_bytes * ph.iterations)
            result[key] = max(result.get(key, 0), covered)
        return result

    written = buffers(first, "shared_write")
    consumed = buffers(last, "shared_read")
    return sum(min(count, consumed.get(key, 0)) for key, count in written.items())


def _lane_live_items(kp: KernelPlan, red: ReductionInfo, rows: int, item_bytes: int) -> int:
    """Bound the busiest lane using the realized window, including masked vector tails."""
    lanes = max(1, kp.grid.threads_per_cta // rows)
    items = _ceil_div(red.reduction_volume, lanes)
    if len(red.reduction_axes) != 1:
        return items
    axis, = red.reduction_axes
    for acc in kp.all_phases[0].memory_accesses:
        ar = acc.access_relation
        if ar is None or acc.direction != "read":
            continue
        for terms, step in zip(ar.dim_axis_strides, ar.dim_loop_step):
            if terms != ((axis, 1),) or not step:
                continue
            # Even if misalignment forces scalar instructions, the loop can
            # still assign several logical values to one lane at each step.
            if step < red.reduction_volume:
                vector = max(1, step // lanes)
            else:
                vector = max(1, acc.vector_bytes_per_lane // max(acc.element_bytes, item_bytes))
            full, tail = divmod(red.reduction_volume, vector * lanes)
            items = max(items, full * vector + min(vector, tail))
    return items


def _check_sweep(
    analyzed: AnalyzedWorkload, kp: KernelPlan, red: ReductionInfo, out_idx: int,
    local: Set[int], descendants: Set[int], materialized: Set[str], hw: HardwareProfile,
    violations: List[str],
) -> None:
    """Recover the live values cut by a reduction from its semantic dependencies."""
    prefix = f"Kernel {kp.kernel_id!r} post-reduction sweep (retained value or second-pass)"
    phases = kp.all_phases
    if out_idx < 2 or any(ph.iterations <= 0 for ph in phases[:out_idx + 1]):
        violations.append(f"{prefix} lacks an active traversal, completion phase or consumer")
        return
    first, middle, last = phases[0], phases[1:out_idx], phases[out_idx]
    if not any(g.count_per_wave > 0 for g in first.instructions):
        violations.append(f"{prefix} has no active reduction instructions")
    serial = first.iterations >= red.reduction_volume and any(
        e.iter_distance > 0 and e.kind == "reduction" for e in first.edges
    )
    if not serial and not any(
        ph.shuffle_instruction_count and any(
            g.count_per_wave > 0 and _op_class_matches_combine_op(g.op_class, g.dtype, red.combine)
            for g in ph.instructions
        ) for ph in middle
    ):
        violations.append(f"{prefix} lacks a completed reduction before its consumer")

    body, facts = analyzed.spec.body, analyzed.statements
    early = local - descendants
    sweep = {i for i in local & descendants if set(facts[i].domain_stats.axes).intersection(red.reduction_axes)}
    scalar = local - early - sweep
    outputs = {body[i].tensor for i in local if isinstance(body[i], StoreOutput)}
    producers = {body[i].name: i for i in early if isinstance(body[i], LetBinding) and i != red.stmt_index}

    def loads(indices: Set[int]) -> Dict[Load, int]:
        # Key by physical input and mathematical coordinates, independent of
        # phase labels, plan metadata, rewrite certificates or op counts.
        required: Dict[Load, int] = {}
        for idx in indices:
            stmt = body[idx]
            if isinstance(stmt, Collective):
                continue
            minima: Dict[str, int] = {}
            for a in facts[idx].accesses:
                if a.role in {"read", "indirect_table"} and a.tensor_name not in outputs:
                    n = _ceil_div(a.cardinality.lower_bound * analyzed.tensor_map[a.tensor_name].element_bits(), 8)
                    minima[a.tensor_name] = max(n, minima.get(a.tensor_name, 0))
            for node, _ in walk_ast_scoped(stmt.expr):
                if isinstance(node, Var) and f"tmp_let_{node.name}" in materialized:
                    required[Load(f"tmp_let_{node.name}", node.indices)] = 1
                    continue
                if isinstance(node, Var) and node.name in producers:
                    # Retention and local producer replay both preserve the
                    # producer's coordinates. A remapped use would need a
                    # proven permutation or substituted producer addresses.
                    axes = facts[producers[node.name]].domain_stats.axes
                    if tuple(map(simplify_index, node.indices)) != tuple(map(AxisRef, axes)):
                        violations.append(f"{prefix} unproven coordinate remapping of {node.name!r}")
                if isinstance(node, IndirectIndex):
                    node = Load(node.table, node.args)
                if isinstance(node, Load) and minima.get(node.tensor, 0):
                    required[node] = max(minima[node.tensor], required.get(node, 0))
        return required

    early_loads = loads(early)
    for load, minimum in early_loads.items():
        if not _covers_input(kp, first, load, minimum, analyzed, red):
            violations.append(f"{prefix} missing complete pre-reduction read of {load.tensor!r}")
    for load, minimum in loads(scalar).items():
        if not any(_covers_input(kp, ph, load, minimum, analyzed, red) for ph in middle):
            violations.append(f"{prefix} missing scalar input {load.tensor!r}")

    # Count carried values jointly. One buffer cannot pay independently for
    # every input. A late-only input cannot be supplied by any earlier storage.
    widths = []
    for load, minimum in loads(sweep).items():
        if _covers_input(kp, last, load, minimum, analyzed, red):
            continue
        if load not in early_loads or load.tensor not in analyzed.tensor_map:
            violations.append(f"{prefix} missing consumer read of {load.tensor!r}")
        else:
            widths.append(_ceil_div(analyzed.tensor_map[load.tensor].dtype.bits, 8))

    live = kp.live_values
    carry = {producers[name] for i in sweep for name in facts[i].reads_vars if name in producers}
    shared = min(live.shared_dynamic_bytes, _shared_carry_bytes(first, middle, last))
    reg_words = min(live.fragment_words, live.retained_fragment_words)
    if carry and (shared or reg_words):
        dtypes: Dict[str, DType] = {}
        for stmt in body:
            if isinstance(stmt, LetBinding):
                dtypes[stmt.name] = stmt.value_dtype or _infer_expr_dtype(stmt.expr, analyzed.tensor_map, dtypes)
        widths.extend(_ceil_div(dtypes[body[i].name].bits, 8) for i in carry)
    elif carry:
        # Recomputing a value requires all its transitive inputs, in this
        # traversal, and the producer's arithmetic as well as the consumer's.
        pending = list(carry)
        while pending:
            for name in facts[pending.pop()].reads_vars:
                if name in producers and producers[name] not in carry:
                    carry.add(producers[name])
                    pending.append(producers[name])
        for load, minimum in loads(carry).items():
            if not _covers_input(kp, last, load, minimum, analyzed, red):
                violations.append(f"{prefix} missing second-pass producer input {load.tensor!r}")
        sweep.update(carry)
    required_ops = sum(
        count for i in sweep for op, count in facts[i].logical_op_counts.items()
        if op in {"add", "mul", "div", "max_min", "neg_abs", "exp", "rsqrt", "rcp", "sqrt", "log", "tanh"}
    )
    if required_ops:
        _, actual_ops = _phase_compute_ops(kp, last, int(hw.wave_width or 64), hw, {})
        if not _exact_int_ops_covered(actual_ops / last.recomputation_multiplier, required_ops)[0]:
            violations.append(f"{prefix} insufficient consumer or recomputation instructions")
    if widths:
        tm = kp.grid.task_mapping
        if tm is None:
            violations.append(f"{prefix} lacks a task mapping for retained storage")
            return
        rows = math.prod(t for ax, t in zip(tm.task_axes, tm.tile_extents) if ax in red.parallel_axes)
        if not red.has_segmented_domain:
            rows = max(rows, _ceil_div(red.parallel_volume, max(kp.grid.productive_ctas, 1)))
        needed = rows * red.reduction_volume * sum(widths)
        per_lane = _lane_live_items(kp, red, rows, _ceil_div(analyzed.spec.numerics.accum_dtype.bits, 8))
        needed_words = sum(_ceil_div(per_lane * width, 4) for width in widths)
        if shared < needed and reg_words < needed_words:
            violations.append(
                f"{prefix} requires {needed} B of synchronized shared storage per CTA "
                f"or {needed_words} retained fragment words per thread"
            )


def _verify_post_reduction_uses(
    analyzed: AnalyzedWorkload, plan: ProgramPlan, hw: HardwareProfile, violations: List[str],
) -> None:
    """Trace output dependencies backwards to actual inter-kernel materializations."""
    if not analyzed.dependencies.edges or not analyzed.reductions:
        return
    parents: Dict[int, Set[int]] = {}
    for src, dst in analyzed.dependencies.edges:
        parents.setdefault(dst, set()).add(src)
    bindings = {
        i: f"tmp_let_{stmt.name}" if isinstance(stmt, LetBinding) else stmt.tensor
        for i, stmt in enumerate(analyzed.spec.body) if isinstance(stmt, (LetBinding, StoreOutput))
    }
    for red in analyzed.reductions:
        if red.is_contraction or red.reduction_volume <= 1 or not red.active_points:
            continue
        downstream: Set[int] = set()
        for i in range(len(analyzed.statements)):
            if red.stmt_index in parents.get(i, ()) or downstream.intersection(parents.get(i, ())):
                downstream.add(i)
        consumers = {i for i in downstream if i in bindings and analyzed.statements[i].domain_stats.active_points
                     and set(red.reduction_axes).intersection(analyzed.statements[i].domain_stats.axes)}
        if not consumers:
            continue
        previous: Set[str] = set()
        for kp in plan.kernels:
            writes: Dict[str, int] = {}
            for n, ph in enumerate(kp.all_phases):
                for acc in ph.memory_accesses:
                    if acc.direction in {"write", "rmw"}:
                        writes.setdefault(acc.allocation_id, n)
            incoming = {a.allocation_id for ph in kp.all_phases for a in ph.memory_accesses
                        if a.direction in {"read", "rmw", "staged_global_to_shared"}
                        and a.allocation_id in previous and _traversal_bytes(ph, a)}
            uses: Dict[int, Set[int]] = {}
            for post in consumers:
                if bindings[post] not in writes:
                    continue
                local = {post}
                pending = [post]
                while pending:
                    for source in parents.get(pending.pop(), ()):
                        if source not in local and bindings.get(source) not in incoming:
                            local.add(source)
                            pending.append(source)
                if red.stmt_index in local:
                    uses.setdefault(writes[bindings[post]], set()).update(local)
            for pi, local in uses.items():
                _check_sweep(analyzed, kp, red, pi, local, downstream, incoming, hw, violations)
            previous.update(a.allocation_id for ph in kp.all_phases for a in ph.memory_accesses
                            if a.direction in {"write", "rmw"} and _traversal_bytes(ph, a))


def _verify_issue_and_merge(
    kp: KernelPlan, wave_width: int, violations: List[str],
) -> None:
    """Check data dependencies and live storage against physical packet and tree geometry."""
    threads = kp.grid.threads_per_cta
    waves = _ceil_div(threads, wave_width)
    tm = kp.grid.task_mapping
    for ph in kp.all_phases:
        prefix = f"{kp.kernel_id}/{ph.phase_id}"
        wait_sources = {
            e.src_id for e in ph.edges if e.kind == "memory_wait" and e.iter_distance == 0
            and any(e.dst_id == g.group_id and g.count_per_wave > 0 for g in ph.instructions)
        }
        live = 0
        for a in ph.memory_accesses:
            if a.load_packets_per_lane is None:
                continue
            if (a.access_id not in wait_sources or a.active_lanes_per_wave != wave_width
                    or a.issued_bytes_per_cta != threads * a.vector_bytes_per_lane * a.load_packets_per_lane):
                violations.append(f"{prefix} incomplete packet coverage or missing consumer wait")
            live += _ceil_div(a.vector_bytes_per_lane, 4) * a.independent_load_groups
        if live > kp.live_values.fragment_words - kp.live_values.retained_fragment_words:
            violations.append(f"{prefix} insufficient live registers for outstanding load packets")

        if not ph.shuffle_instruction_count or tm is None:
            continue
        # A CTA with several producers per output must carry every partial
        # through shared storage before the writer wave can combine them.
        rows = math.prod(tm.tile_extents)
        if not rows or waves <= rows or waves % rows:
            continue
        parts = waves // rows
        depth = max(1, wave_width.bit_length() - 1)
        states = _ceil_div(ph.shuffle_instruction_count, depth)
        writers = _ceil_div(rows, wave_width)
        stores = sum(g.count_per_wave for g in ph.instructions
                     if g.op_class == "shared_store" and g.active_waves_per_cta in (None, waves))
        loads = sum(g.count_per_wave for g in ph.instructions
                    if g.op_class == "shared_load" and g.active_waves_per_cta == writers)
        merges = sum(g.count_per_wave for g in ph.instructions
                     if (g.resource_hint or "").startswith("combine:") and g.active_waves_per_cta == writers)
        if (not ph.barriers_per_iter or stores < states or loads < states * parts
                or merges < states * (parts - 1)
                or kp.live_values.shared_static_bytes < waves * states * 4):
            violations.append(f"{prefix} incomplete cross-wave partial merge")


def verify_plan_legality(
    analyzed: AnalyzedWorkload,
    plan: ProgramPlan,
    hw: HardwareProfile,
    ctx: ExecutionContext,
    applied_rewrites: Sequence[Rewrite] = (),
    rewrite_sites: Optional[Mapping[SiteIdentifier, RewriteSite]] = None,
) -> LegalityCertificate:
    """Independently verify semantic coverage, rewrite proofs, numerics, resources, and workspace."""
    if not isinstance(analyzed, AnalyzedWorkload):
        raise TypeError("analyzed must be an AnalyzedWorkload")
    if not isinstance(plan, ProgramPlan):
        raise TypeError("plan must be a ProgramPlan")
    if not isinstance(hw, HardwareProfile):
        raise TypeError("hw must be a HardwareProfile")
    if not isinstance(ctx, ExecutionContext):
        raise TypeError("ctx must be an ExecutionContext")

    violations: List[str] = []
    sites_map: Mapping[SiteIdentifier, RewriteSite] = rewrite_sites or {}

    # -----------------------------------------------------------------------
    # Pillar 0: Fail Closed on Distributed Collectives / Multi-Rank Mesh
    # -----------------------------------------------------------------------
    if (
        bool(analyzed.collectives)
        or any(sa.is_collective for sa in analyzed.statements)
        or analyzed.spec.mesh.world_size > 1
    ):
        violations.append(DISTRIBUTED_UNSUPPORTED_MSG)
        dist_viols = tuple(violations)
        dist_dig, dist_pdig = compute_legality_certificate_digest(
            analyzed,
            plan,
            hw,
            ctx,
            is_legal=False,
            violations=dist_viols,
        )
        return LegalityCertificate(
            is_legal=False,
            violations=dist_viols,
            coverage_proof={"status": "unsupported_distributed"},
            peak_workspace_bytes=0,
            per_device_peak_workspace_bytes=(),
            checked_rewrites=0,
            certificate_digest=dist_dig,
            bound_plan_digest=dist_pdig,
        )

    wave_width = int(hw.wave_width or 64)
    svc_cache: Dict[Tuple[str, str, str, Optional[int]], Dict[str, Any]] = {}

    kernel_by_id: Dict[str, Tuple[int, KernelPlan]] = {}
    phase_by_qualified_id: Dict[Tuple[str, str], Tuple[int, KernelPlan, LoopPhase]] = {}
    phases_by_bare_id: Dict[str, List[Tuple[int, KernelPlan, LoopPhase]]] = {}

    for k_idx, kp in enumerate(plan.kernels):
        if kp.kernel_id in kernel_by_id:
            violations.append(f"Duplicate KernelPlan.kernel_id {kp.kernel_id!r} in ProgramPlan")
        kernel_by_id[kp.kernel_id] = (k_idx, kp)
        for ph in kp.all_phases:
            phase_by_qualified_id[(kp.kernel_id, ph.phase_id)] = (k_idx, kp, ph)
            phases_by_bare_id.setdefault(ph.phase_id, []).append((k_idx, kp, ph))

    # -----------------------------------------------------------------------
    # Pillar 1: Output Completeness (D_produced == D_required)
    # -----------------------------------------------------------------------
    required_outputs: List[TensorView] = []
    for tv in analyzed.spec.tensors:
        if tv.role == "output":
            required_outputs.append(tv)
        elif tv.role == "inout":
            is_written = any(
                (
                    not sa.is_collective
                    and any(a.tensor_name == tv.name and a.role in ("write", "update") for a in sa.accesses)
                )
                or (sa.is_collective and isinstance(stmt, Collective) and stmt.output_ref == tv.name)
                for sa, stmt in zip(analyzed.statements, analyzed.spec.body)
            )
            if is_written:
                required_outputs.append(tv)

    ope_by_tensor: Dict[str, List[Tuple[str, str]]] = {}
    for t_name, k_id, p_id in plan.output_producer_events:
        ope_by_tensor.setdefault(t_name, []).append((k_id, p_id))
        if k_id not in kernel_by_id:
            violations.append(
                f"output_producer_events entry ({t_name!r}, {k_id!r}, {p_id!r}) references missing kernel {k_id!r}"
            )
        else:
            _, prod_kp = kernel_by_id[k_id]
            if t_name not in prod_kp.produced_tensors:
                violations.append(
                    f"Output {t_name!r} declared in output_producer_events for kernel {k_id!r} "
                    f"is missing from KernelPlan.produced_tensors"
                )
            phase_ids = {ph.phase_id for ph in prod_kp.all_phases}
            if p_id not in phase_ids:
                violations.append(
                    f"output_producer_events entry ({t_name!r}, {k_id!r}, {p_id!r}) references "
                    f"missing phase {p_id!r} in kernel {k_id!r}"
                )

    coverage_details: Dict[str, Any] = {}
    for tv in required_outputs:
        min_b, est_b, max_b, cap_b = _required_output_bounds_bytes(tv, analyzed)
        if tv.name not in ope_by_tensor:
            violations.append(
                f"Required output tensor {tv.name!r} is missing from ProgramPlan.output_producer_events"
            )

        writer_records: List[Tuple[int, KernelPlan, LoopPhase, MemoryAccess]] = []
        for k_idx, kp in enumerate(plan.kernels):
            for ph in kp.all_phases:
                for acc in ph.memory_accesses:
                    if acc.allocation_id == tv.name and acc.direction in {"write", "rmw"}:
                        writer_records.append((k_idx, kp, ph, acc))

        if not writer_records:
            violations.append(
                f"Required output tensor {tv.name!r} has no global write/rmw MemoryAccess in ProgramPlan"
            )
            coverage_details[tv.name] = {
                "status": "missing_write",
                "required_bytes": est_b,
                "produced_bytes": 0,
            }
            continue

        if tv.name in ope_by_tensor:
            for decl_kid, decl_pid in ope_by_tensor[tv.name]:
                has_phase_write = any(
                    kp.kernel_id == decl_kid and ph.phase_id == decl_pid
                    for _, kp, ph, _ in writer_records
                )
                if not has_phase_write and decl_kid in kernel_by_id:
                    violations.append(
                        f"Declared producer event ({tv.name!r}, {decl_kid!r}, {decl_pid!r}) "
                        f"contains no write/rmw MemoryAccess to {tv.name!r}"
                    )

        produced_unique_bytes = sum(acc.unique_bytes for _, _, _, acc in writer_records)
        if min_b == max_b:
            max_single_unique = max(acc.unique_bytes for _, _, _, acc in writer_records)
            if len(writer_records) == 1:
                if max_single_unique != est_b:
                    violations.append(
                        f"Output {tv.name!r} coverage mismatch: produced unique_bytes={max_single_unique} "
                        f"!= required_bytes={est_b}"
                    )
            else:
                if max_single_unique < min_b and produced_unique_bytes < min_b:
                    violations.append(
                        f"Output {tv.name!r} incomplete slice coverage: produced_bytes={produced_unique_bytes} "
                        f"< required_bytes={min_b}"
                    )
                if max_single_unique > cap_b:
                    violations.append(
                        f"Output {tv.name!r} write unique_bytes={max_single_unique} exceeds tensor capacity {cap_b}"
                    )
        else:
            if produced_unique_bytes < min_b or max(acc.unique_bytes for _, _, _, acc in writer_records) > cap_b:
                violations.append(
                    f"Output {tv.name!r} bounded coverage [{min_b}, {cap_b}] violated by "
                    f"produced_unique_bytes={produced_unique_bytes}"
                )

        total_issued_write_bytes = 0
        max_ar_covered_bytes = 0
        for _, kp, ph, acc in writer_records:
            iter_mult = max(1, ph.iterations) if acc.issued_byte_scope == "per_cta_per_iteration" else 1
            if kp.grid.productive_ctas > 0 and (ph.iterations > 0 or acc.issued_byte_scope == "per_cta_per_phase"):
                total_issued_write_bytes += kp.grid.productive_ctas * acc.issued_bytes_per_cta * iter_mult
            if acc.access_relation is not None:
                ar = acc.access_relation
                ar_shape_elems = math.prod(ar.tensor_shape) if ar.tensor_shape else 1
                ar_shape_bytes = _ceil_div(ar_shape_elems * ar.element_bits, 8)
                if ar_shape_bytes < acc.unique_bytes:
                    violations.append(
                        f"Output {tv.name!r} AccessRelation.tensor_shape capacity ({ar_shape_bytes} B) "
                        f"is smaller than written unique_bytes ({acc.unique_bytes} B)"
                    )
                if kp.grid.task_mapping is not None and ar.dim_window_extents:
                    win_elems = math.prod(max(1, w) for w in ar.dim_window_extents)
                    tasks_eff = min(kp.grid.productive_ctas, kp.grid.task_mapping.total_tasks)
                    cov_elems = tasks_eff * win_elems * max(1, ph.iterations)
                    max_ar_covered_bytes += _ceil_div(cov_elems * ar.element_bits, 8)

        if est_b > 0 and total_issued_write_bytes < min_b:
            violations.append(
                f"Output {tv.name!r} total CTA issued write bytes ({total_issued_write_bytes} B) "
                f"cannot cover required output domain ({min_b} B)"
            )
        if est_b > 0 and max_ar_covered_bytes > 0 and max_ar_covered_bytes < min_b:
            violations.append(
                f"Output {tv.name!r} TaskMapping x AccessRelation window covers {max_ar_covered_bytes} B "
                f"< required output domain ({min_b} B)"
            )

        coverage_details[tv.name] = {
            "status": "covered",
            "required_min_bytes": min_b,
            "required_bytes": est_b,
            "required_max_bytes": max_b,
            "produced_unique_bytes": produced_unique_bytes,
            "total_issued_write_bytes": total_issued_write_bytes,
        }

    # -----------------------------------------------------------------------
    # Pillar 2: Rewrite Certificate Verification (Exact SiteId, Zero Prefix Match)
    # -----------------------------------------------------------------------
    rewrites_seq = tuple(applied_rewrites)
    verified_reassoc_stmts: Set[int] = set()
    for rw in rewrites_seq:
        if not isinstance(rw, Rewrite):
            violations.append(f"Invalid Rewrite object {rw!r} in applied_rewrites")
            continue
        site = sites_map.get(rw.site_id)
        if site is None:
            violations.append(
                f"Applied Rewrite {rw.rule_id!r} references unknown site_id {rw.site_id!r}"
            )
            continue
        ok_rw, rw_reasons = verify_rewrite_certificate(site, rw)
        if not ok_rw:
            for r_msg in rw_reasons:
                violations.append(f"Rewrite {rw.rule_id!r}@{rw.site_id!r} invalid: {r_msg}")
        elif rw.rule_id == "reduction_reassociation":
            if isinstance(site.site_id, SiteId):
                verified_reassoc_stmts.add(site.site_id.statement_index)

    # -----------------------------------------------------------------------
    # Pillar 3: Complete Physical Realization Coverage (P0-2 + P0-4.3)
    # -----------------------------------------------------------------------
    # 3A. Verify declared RealizationObligations (when present)
    if plan.realization_obligations:
        covered_stmt_indices = {obl.statement_index for obl in plan.realization_obligations}
        for s_idx, sa in enumerate(analyzed.statements):
            if sa.domain_stats.active_points > 0 and s_idx not in covered_stmt_indices:
                violations.append(
                    f"Statement {s_idx} has {sa.domain_stats.active_points} active points "
                    f"but is missing from ProgramPlan.realization_obligations"
                )

        for obl in plan.realization_obligations:
            obl_phases: List[Tuple[int, KernelPlan, LoopPhase]] = []
            for kid in obl.physical_kernel_ids:
                if kid not in kernel_by_id:
                    violations.append(
                        f"RealizationObligation {obl.semantic_site_id!r} references missing kernel {kid!r}"
                    )
            for pref in obl.physical_phase_ids:
                if ":" in pref:
                    p_kid, p_pid = pref.split(":", 1)
                    hit = phase_by_qualified_id.get((p_kid, p_pid))
                    if hit is None:
                        violations.append(
                            f"RealizationObligation {obl.semantic_site_id!r} references missing phase {pref!r}"
                        )
                    else:
                        obl_phases.append(hit)
                else:
                    hits = phases_by_bare_id.get(pref, [])
                    if obl.physical_kernel_ids:
                        hits = [h for h in hits if h[1].kernel_id in set(obl.physical_kernel_ids)]
                    if not hits:
                        violations.append(
                            f"RealizationObligation {obl.semantic_site_id!r} references missing phase {pref!r}"
                        )
                    else:
                        obl_phases.extend(hits)

            if obl.required_domain_points > 0:
                if not obl_phases:
                    violations.append(
                        f"RealizationObligation {obl.semantic_site_id!r} has zero existing realizing phases"
                    )
                else:
                    obl_read_allocs = {
                        acc.allocation_id
                        for _, kp_o, ph_o in obl_phases
                        if kp_o.grid.productive_ctas > 0
                        and (ph_o.iterations > 0 or any(m.issued_byte_scope == "per_cta_per_phase" for m in ph_o.memory_accesses))
                        for acc in ph_o.memory_accesses
                        if acc.direction in {"read", "rmw", "staged_global_to_shared"}
                        and acc.issued_bytes_per_cta > 0
                    }
                    for req_in in obl.input_tensor_names:
                        if req_in not in obl_read_allocs:
                            violations.append(
                                f"RealizationObligation {obl.semantic_site_id!r} missing physical read of "
                                f"required input tensor {req_in!r} in realizing phases"
                            )
                    if obl.expected_min_compute_ops > 0.0:
                        obl_tot_ops = 0.0
                        for _, kp_o, ph_o in obl_phases:
                            _, ph_ops = _phase_compute_ops(kp_o, ph_o, wave_width, hw, svc_cache)
                            obl_tot_ops += ph_ops
                        ok_obl, phys_obl_i, req_obl_i = _exact_int_ops_covered(
                            obl_tot_ops, obl.expected_min_compute_ops
                        )
                        if not ok_obl:
                            violations.append(
                                f"RealizationObligation {obl.semantic_site_id!r} physical compute ops "
                                f"({phys_obl_i}) < expected_min_compute_ops ({req_obl_i})"
                            )
                    if obl.reduction_association is not None and 0 <= obl.statement_index < len(analyzed.statements):
                        sa_obl = analyzed.statements[obl.statement_index]
                        site_forbids_reassoc = any(
                            not _is_contraction_reassoc_permitted(c_i, analyzed.spec.numerics)
                            for c_i in sa_obl.contractions
                        ) or any(
                            not _is_reduction_reassoc_permitted(r_i, analyzed.spec.numerics)
                            for r_i in sa_obl.reductions
                            if not r_i.is_contraction
                        )
                        if site_forbids_reassoc and obl.reduction_association.permits_any_reassociation:
                            violations.append(
                                f"RealizationObligation {obl.semantic_site_id!r} ReductionAssociationContract "
                                f"permits parallel reassociation on a fixed-order or deterministic site"
                            )

    # 3B. Independent AST/Analysis-driven physical realization coverage (cannot be bypassed by omitting obligations!)
    internally_written_tensors = {
        stmt.tensor for stmt in analyzed.spec.body if isinstance(stmt, StoreOutput)
    }
    active_global_reads_by_alloc: Dict[str, List[Tuple[KernelPlan, LoopPhase, MemoryAccess, int]]] = {}
    total_phys_contraction_flops = 0.0
    total_phys_all_ops = 0.0

    for kp in plan.kernels:
        for ph in kp.all_phases:
            c_fl, t_op = _phase_compute_ops(kp, ph, wave_width, hw, svc_cache)
            total_phys_contraction_flops += c_fl
            total_phys_all_ops += t_op
            if kp.grid.productive_ctas <= 0:
                continue
            for acc in ph.memory_accesses:
                if acc.direction not in {"read", "rmw", "staged_global_to_shared"}:
                    continue
                if acc.issued_byte_scope == "per_cta_per_iteration":
                    if ph.iterations <= 0:
                        continue
                    issued_tot = kp.grid.productive_ctas * ph.iterations * acc.issued_bytes_per_cta * ph.recomputation_multiplier
                else:
                    issued_tot = kp.grid.productive_ctas * acc.issued_bytes_per_cta * ph.recomputation_multiplier
                if issued_tot > 0:
                    active_global_reads_by_alloc.setdefault(acc.allocation_id, []).append(
                        (kp, ph, acc, issued_tot)
                    )

    # Verify compulsory external input reads exist and cover lower-bound bytes
    req_ext_read_min_bytes: Dict[str, int] = {}
    for s_idx, sa in enumerate(analyzed.statements):
        if sa.domain_stats.active_points <= 0:
            continue
        for ai in sa.accesses:
            if ai.role not in ("read", "indirect_table"):
                continue
            if ai.tensor_name in internally_written_tensors:
                continue
            tv = analyzed.tensor_map.get(ai.tensor_name)
            if tv is None or tv.role == "output":
                continue
            shard_f = _tensor_shard_factor(tv, analyzed)
            min_elems = _ceil_div(ai.cardinality.lower_bound, shard_f)
            if min_elems <= 0:
                continue
            min_b = _ceil_div(min_elems * tv.element_bits(), 8)
            if min_b > req_ext_read_min_bytes.get(ai.tensor_name, 0):
                req_ext_read_min_bytes[ai.tensor_name] = min_b

    for t_name, req_min_b in req_ext_read_min_bytes.items():
        read_recs = active_global_reads_by_alloc.get(t_name, [])
        if not read_recs:
            violations.append(
                f"Compulsory input tensor {t_name!r} (required >= {req_min_b} B) has no active global read "
                f"MemoryAccess in ProgramPlan"
            )
            continue
        tot_issued_r = sum(item[3] for item in read_recs)
        if tot_issued_r < req_min_b:
            violations.append(
                f"Compulsory input tensor {t_name!r} total issued read bytes ({tot_issued_r} B) "
                f"< required compulsory read bytes ({req_min_b} B)"
            )

    # Verify mandatory contraction FLOP coverage across all statements & reduction axes (exact integer accounting)
    required_contraction_flops = sum(
        _required_statement_contraction_flops(s_idx, sa, analyzed)
        for s_idx, sa in enumerate(analyzed.statements)
    )
    if required_contraction_flops > 0.0:
        ok_con, phys_con_i, req_con_i = _exact_int_ops_covered(
            total_phys_contraction_flops, required_contraction_flops
        )
        if not ok_con:
            violations.append(
                f"Incomplete contraction compute realization: physical matrix/MAC ops "
                f"({phys_con_i}) < required mathematical contraction ops ({req_con_i})"
            )

    # Verify strict FP32 contraction work cannot be hijacked by lower-precision BF16/FP16 matrix instructions
    if not analyzed.spec.numerics.allow_tf32 and DType.TF32 not in analyzed.spec.numerics.allowed_mul_dtypes:
        req_fp32_con_flops = 0.0
        for s_idx, sa in enumerate(analyzed.statements):
            if sa.domain_stats.active_points <= 0:
                continue
            for c_info in sa.contractions:
                if c_info.mul_dtype == DType.FP32:
                    req_fp32_con_flops += 2.0 * max(
                        float(c_info.active_macs.lower_bound),
                        float(c_info.active_macs.estimate),
                    )
        if req_fp32_con_flops > 0.0:
            phys_fp32_con_flops = 0.0
            for kp in plan.kernels:
                if kp.grid.productive_ctas <= 0:
                    continue
                waves_cta_k = max(1, _ceil_div(kp.grid.threads_per_cta, wave_width))
                for ph in kp.all_phases:
                    if ph.iterations <= 0:
                        continue
                    for grp in ph.instructions:
                        if grp.dtype not in {"fp32", "f32", "fp64", "f64"}:
                            continue
                        op_low = grp.op_class.strip().lower()
                        eff_w = float(grp.active_waves_per_cta) if grp.active_waves_per_cta is not None else float(waves_cta_k)
                        eff_pw = float(kp.grid.productive_ctas * ph.iterations * ph.recomputation_multiplier) * eff_w
                        if _is_matrix_instruction_group(grp.op_class, grp.unit_kind):
                            issue = _matrix_issue_per_wave(grp, _cached_lookup_inst_svc(grp, hw))
                            if issue is not None and eff_w <= waves_cta_k:
                                phys_fp32_con_flops += eff_pw * issue[1]
                        elif grp.unit_kind == "math_op" and op_low in {"fma", "vfma", "mad", "fp32_fma", "mul", "add"}:
                            phys_fp32_con_flops += eff_pw * float(grp.count_per_wave)
                        elif grp.unit_kind == "lane_step":
                            is_fma_g = ("fma" in op_low or op_low in {"vfma", "mad"})
                            if is_fma_g or op_low in {"mul", "add", "vector_fp"}:
                                phys_fp32_con_flops += eff_pw * float(wave_width) * float(grp.count_per_wave) * (2.0 if is_fma_g else 1.0)
            ok_fp32_con, phys_fp32_i, req_fp32_i = _exact_int_ops_covered(
                phys_fp32_con_flops, req_fp32_con_flops
            )
            if not ok_fp32_con:
                violations.append(
                    f"Incomplete FP32 contraction compute realization: physical FP32 MAC ops "
                    f"({phys_fp32_i}) < required FP32 contraction ops ({req_fp32_i})"
                )

    # Verify mandatory non-contraction reduction combine work (exact integer accounting)
    required_reduction_combines = sum(
        max(0, r.active_points - r.parallel_volume)
        for sa in analyzed.statements
        if sa.domain_stats.active_points > 0
        for r in sa.reductions
        if not r.is_contraction and r.reduction_volume > 1
    )
    if required_reduction_combines > 0:
        ok_red, phys_red_i, req_red_i = _exact_int_ops_covered(
            total_phys_all_ops, float(required_reduction_combines)
        )
        if not ok_red:
            violations.append(
                f"Incomplete reduction realization: physical compute ops ({phys_red_i}) "
                f"< required reduction combine steps ({req_red_i})"
            )

    # Verify mandatory Scan recurrence loop steps
    for sc_info in analyzed.scans:
        sa_sc = analyzed.statements[sc_info.stmt_index]
        if sa_sc.domain_stats.active_points <= 0 or sc_info.active_steps.lower_bound <= 0:
            continue
        outer_pts = max(1, sa_sc.domain_stats.active_points)
        min_steps_per_slice = max(1, int(sc_info.active_steps.lower_bound // outer_pts))
        has_valid_scan_phase = any(
            kp.grid.productive_ctas > 0
            and ph.iterations >= min_steps_per_slice
            and (min_steps_per_slice <= 1 or any(e.iter_distance >= 1 for e in ph.edges))
            for kp in plan.kernels
            for ph in kp.all_phases
        )
        if not has_valid_scan_phase:
            violations.append(
                f"Scan {sc_info.target_name!r} (stmt {sc_info.stmt_index}) requires >= {min_steps_per_slice} "
                f"loop-carried recurrence iterations, but no active LoopPhase realizes it"
            )

    # 3C. Reconstruct cross-phase value dependencies without trusting obligations.
    _verify_post_reduction_uses(analyzed, plan, hw, violations)

    # -----------------------------------------------------------------------
    # Pillar 3D: Per-Statement Numerical Contract, Fixed-Order Association,
    #            Compound Split Partial-State Proof & Merge Combine Op
    # -----------------------------------------------------------------------
    k_to_stmts = _infer_statement_Map_for_plan(analyzed, plan)
    acc_pol = analyzed.spec.numerics.accumulation

    # Enforce ReductionAssociationContract across ALL kernels & phases (not only split kernels!)
    for kp in plan.kernels:
        mapped_stmts = sorted(k_to_stmts.get(kp.kernel_id, set()))
        for s_idx in mapped_stmts:
            sa_s = analyzed.statements[s_idx]
            if sa_s.domain_stats.active_points <= 0:
                continue
            for r_info in sa_s.reductions:
                if r_info.is_contraction:
                    continue
                if not _is_reduction_reassoc_permitted(r_info, analyzed.spec.numerics):
                    if kp.grid.task_mapping is not None and kp.grid.task_mapping.split_factor > 1:
                        violations.append(
                            f"Kernel {kp.kernel_id!r} illegally uses split_factor="
                            f"{kp.grid.task_mapping.split_factor} > 1 on non-reassociable reduction "
                            f"{r_info.target_name!r} at statement {s_idx}"
                        )
                    if kp.role in {"reduction_pass1", "reduction_pass2", "merge", "combine"}:
                        violations.append(
                            f"Kernel {kp.kernel_id!r} illegally uses split/merge role={kp.role!r} on "
                            f"non-reassociable reduction {r_info.target_name!r} at statement {s_idx}"
                        )
                    for ph in kp.all_phases:
                        if (
                            ph.shuffles_per_iter > 0
                            or ph.shuffle_instruction_count > 0
                            or ph.shuffle_dependency_depth > 0
                        ):
                            violations.append(
                                f"Kernel {kp.kernel_id!r} phase {ph.phase_id!r} illegally uses subgroup "
                                f"shuffle tree (shuffles={ph.shuffle_instruction_count}) on non-reassociable "
                                f"reduction {r_info.target_name!r} at statement {s_idx}"
                            )
                        has_cross_wave_red = (
                            any(acc.access_role == "reduction_shared" for acc in ph.memory_accesses)
                            or any(
                                g.op_class.strip().lower()
                                in {"shared_load", "shared_store", "smem_load", "smem_store", "lds", "sts"}
                                or "tree_combine" in g.group_id
                                or "smem_reduce" in g.group_id
                                for g in ph.instructions
                            )
                            or (ph.staging_mode is None and ph.barriers_per_iter > 0)
                        )
                        if has_cross_wave_red or (
                            kp.live_values.shared_static_bytes > 0
                            and all(p.staging_mode is None for p in kp.all_phases)
                        ):
                            violations.append(
                                f"Kernel {kp.kernel_id!r} phase {ph.phase_id!r} illegally uses cross-wave "
                                f"tree/shared reduction on non-reassociable reduction "
                                f"{r_info.target_name!r} at statement {s_idx}"
                            )
                    if r_info.reduction_volume > 1 and not any(
                        ph.iterations >= r_info.reduction_volume for ph in kp.loop_phases
                    ):
                        violations.append(
                            f"Kernel {kp.kernel_id!r} fails to preserve sequential reduction order of length "
                            f"{r_info.reduction_volume} on non-reassociable reduction {r_info.target_name!r} "
                            f"at statement {s_idx}"
                        )
            for c_info in sa_s.contractions:
                if not _is_contraction_reassoc_permitted(c_info, analyzed.spec.numerics):
                    for ph in kp.all_phases:
                        if ph.shuffles_per_iter > 0 or ph.shuffle_instruction_count > 0:
                            violations.append(
                                f"Kernel {kp.kernel_id!r} phase {ph.phase_id!r} illegally uses shuffle "
                                f"reassociation on non-reassociable contraction {c_info.target_name!r} "
                                f"at statement {s_idx}"
                            )
                        if any(acc.access_role == "reduction_shared" for acc in ph.memory_accesses):
                            violations.append(
                                f"Kernel {kp.kernel_id!r} phase {ph.phase_id!r} illegally uses cross-wave "
                                f"shared reduction on non-reassociable contraction {c_info.target_name!r} "
                                f"at statement {s_idx}"
                            )

    split_kernels: List[Tuple[int, KernelPlan]] = []
    has_split_role = False
    for k_idx, kp in enumerate(plan.kernels):
        tm = kp.grid.task_mapping
        if tm is not None and tm.split_factor > 1:
            split_kernels.append((k_idx, kp))
        if kp.role in {"reduction_pass1", "reduction_pass2", "merge", "combine"} or (
            kp.grid.cta_index_mapping == "split_fastest"
        ):
            has_split_role = True

    uses_split_reduction = bool(split_kernels) or has_split_role
    if uses_split_reduction:
        if not acc_pol.allow_split_reduction:
            violations.append("Split-reduction plan violates NumericalContract.allow_split_reduction==False")
        if not acc_pol.allow_reassociation:
            violations.append("Split-reduction plan violates NumericalContract.allow_reassociation==False")
        if acc_pol.require_deterministic_reduction:
            violations.append(
                "Split-reduction plan violates NumericalContract.require_deterministic_reduction==True"
            )
        if acc_pol.require_bitwise_determinism:
            violations.append(
                "Split-reduction plan violates NumericalContract.require_bitwise_determinism==True"
            )

        ta_region_by_id = {ta.allocation_id: ta.storage_region for ta in plan.temporary_allocations}

        for k_idx, skp in split_kernels:
            split_stmts = sorted(k_to_stmts.get(skp.kernel_id, set()))
            if not split_stmts:
                violations.append(
                    f"Split-reduction kernel {skp.kernel_id!r} does not map to any valid reduction/contraction statement"
                )
            expected_combine_ops: Set[str] = set()
            req_distinct_partial_buffers = 1
            req_finalizer_ops_in_merge = 0
            split_f_cur = skp.grid.task_mapping.split_factor if skp.grid.task_mapping is not None else 1

            for s_idx in split_stmts:
                sa_s = analyzed.statements[s_idx]
                stmt_s = analyzed.spec.body[s_idx]
                non_con_r = [r for r in sa_s.reductions if not r.is_contraction]
                if not sa_s.contractions and not non_con_r:
                    violations.append(
                        f"Split-reduction kernel {skp.kernel_id!r} splits statement {s_idx} which has no reduction"
                    )
                for c_info in sa_s.contractions:
                    expected_combine_ops.add("sum")
                    if not _is_contraction_reassoc_permitted(c_info, analyzed.spec.numerics):
                        violations.append(
                            f"Split-reduction kernel {skp.kernel_id!r} illegally splits fixed-order contraction "
                            f"{c_info.target_name!r} at statement {s_idx}"
                        )
                for r_info in non_con_r:
                    expected_combine_ops.add(r_info.combine)
                    if not _is_reduction_reassoc_permitted(r_info, analyzed.spec.numerics):
                        violations.append(
                            f"Split-reduction kernel {skp.kernel_id!r} illegally splits {r_info.order}-order "
                            f"({r_info.emit}) reduction {r_info.target_name!r} at statement {s_idx}"
                        )
                    if r_info.combine not in ASSOCIATIVE_COMBINE_OPS:
                        violations.append(
                            f"Split-reduction kernel {skp.kernel_id!r} illegally splits non-associative "
                            f"combine={r_info.combine!r} at statement {s_idx}"
                        )

                n_sites_s = len(sa_s.contractions) + len(non_con_r)
                if n_sites_s >= 2 and not isinstance(stmt_s, Collective):
                    disjoint_ok, outer_ops_pt = _expr_has_nested_folds_or_outer_reduction_dep(
                        stmt_s.expr, sa_s.domain_stats.axes
                    )
                    if not disjoint_ok:
                        violations.append(
                            f"Split-reduction kernel {skp.kernel_id!r} illegally splits nested or "
                            f"reduction-coupled compound expression at statement {s_idx}"
                        )
                    is_lin_hom_sum = (
                        len(sa_s.contractions) == n_sites_s
                        and _is_pure_linear_homogeneous_sum_expr(stmt_s.expr, sa_s.contractions)
                    )
                    if not is_lin_hom_sum:
                        req_distinct_partial_buffers = max(req_distinct_partial_buffers, n_sites_s)
                        req_finalizer_ops_in_merge += outer_ops_pt * max(0, sa_s.domain_stats.active_points)

                if sites_map and s_idx not in verified_reassoc_stmts:
                    has_site_for_stmt = any(
                        isinstance(sid, SiteId)
                        and sid.statement_index == s_idx
                        and site.site_kind in {"reduction", "bilinear_reduction"}
                        for sid, site in sites_map.items()
                    )
                    if has_site_for_stmt:
                        violations.append(
                            f"Split-reduction kernel {skp.kernel_id!r} lacks a verified reduction_reassociation "
                            f"Rewrite certificate for statement {s_idx}"
                        )

            scratch_writes = {
                acc.allocation_id
                for ph in skp.all_phases
                for acc in ph.memory_accesses
                if acc.direction == "write"
                and (acc.allocation_ownership == "scratch" or acc.access_role == "scratch")
            }
            has_atomic_direct = any(
                acc.direction == "rmw" and acc.allocation_id in {tv.name for tv in required_outputs}
                for ph in skp.all_phases
                for acc in ph.memory_accesses
            )
            if req_distinct_partial_buffers >= 2:
                distinct_sregs = {ta_region_by_id.get(aid, aid) for aid in scratch_writes}
                if len(scratch_writes) < req_distinct_partial_buffers or len(distinct_sregs) < req_distinct_partial_buffers:
                    violations.append(
                        f"Compound split-reduction kernel {skp.kernel_id!r} requires >= "
                        f"{req_distinct_partial_buffers} distinct partial-result buffers/regions for non-linear "
                        f"or heterogeneous outer combination, found {len(scratch_writes)} buffer(s) "
                        f"across {len(distinct_sregs)} storage region(s)"
                    )

            if scratch_writes:
                downstream_readers: List[KernelPlan] = [
                    later_kp
                    for later_kp in plan.kernels[k_idx + 1 :]
                    if any(
                        acc.allocation_id in scratch_writes
                        and acc.direction in {"read", "rmw", "staged_global_to_shared"}
                        for ph in later_kp.all_phases
                        for acc in ph.memory_accesses
                    )
                ]
                downstream_reads = {
                    acc.allocation_id
                    for later_kp in downstream_readers
                    for ph in later_kp.all_phases
                    for acc in ph.memory_accesses
                    if acc.direction in {"read", "rmw", "staged_global_to_shared"}
                }
                unmerged = scratch_writes - downstream_reads
                if unmerged:
                    violations.append(
                        f"Split-reduction kernel {skp.kernel_id!r} writes partial scratch {sorted(unmerged)} "
                        f"with no downstream reduction merge kernel"
                    )
                elif downstream_readers:
                    if len(expected_combine_ops) == 1:
                        exp_comb = next(iter(expected_combine_ops))
                        for mkp in downstream_readers:
                            ok_comb, comb_err = _merge_kernel_matches_combine_op(mkp, exp_comb)
                            if not ok_comb:
                                violations.append(comb_err)
                    if req_finalizer_ops_in_merge > 0:
                        merge_tot_ops = 0.0
                        for mkp in downstream_readers:
                            for mph in mkp.all_phases:
                                _, m_ops = _phase_compute_ops(mkp, mph, wave_width, hw, svc_cache)
                                merge_tot_ops += m_ops
                        active_pts_sum = sum(
                            max(0, analyzed.statements[s].domain_stats.active_points) for s in split_stmts
                        )
                        req_merge_plus_fin = (
                            req_distinct_partial_buffers * active_pts_sum * max(1, split_f_cur - 1)
                            + req_finalizer_ops_in_merge
                        )
                        ok_fin, phys_fin_i, req_fin_i = _exact_int_ops_covered(
                            merge_tot_ops, float(req_merge_plus_fin)
                        )
                        if not ok_fin:
                            violations.append(
                                f"Compound split-merge kernel(s) {[m.kernel_id for m in downstream_readers]} "
                                f"missing post-merge finalizer work: physical ops ({phys_fin_i}) < "
                                f"required merge+finalizer ops ({req_fin_i})"
                            )
            elif not has_atomic_direct:
                violations.append(
                    f"Split-reduction kernel {skp.kernel_id!r} "
                    f"(split_factor={skp.grid.task_mapping.split_factor if skp.grid.task_mapping else 1}) "
                    f"neither writes partial scratch for pass-2 merge nor performs atomic rmw accumulation"
                )

    for kp in plan.kernels:
        matrix_modes: Set[str] = set()
        issued_atoms = 0
        has_scalar_products = False
        for ph in kp.all_phases:
            for grp in ph.instructions:
                cache_k = (grp.op_class, grp.unit_kind, grp.dtype, grp.active_waves_per_cta)
                svc = svc_cache.get(cache_k)
                if svc is None:
                    svc = _cached_lookup_inst_svc(grp, hw)
                    svc_cache[cache_k] = svc
                is_mat = _is_matrix_instruction_group(grp.op_class, grp.unit_kind)
                if not svc.get("supported", False):
                    kind_label = "matrix instruction" if is_mat else "instruction"
                    violations.append(
                        f"Unsupported {kind_label} {grp.group_id!r} (op_class={grp.op_class!r}, "
                        f"dtype={grp.dtype!r}, unit_kind={grp.unit_kind!r}) on profile {hw.profile_id!r}: "
                        f"{svc.get('reason')}"
                    )
                elif is_mat:
                    if (
                        grp.dtype == "tf32"
                        and not analyzed.spec.numerics.allow_tf32
                        and DType.TF32 not in analyzed.spec.numerics.allowed_mul_dtypes
                    ):
                        violations.append(
                            f"Matrix instruction {grp.group_id!r} uses tf32 when NumericalContract.allow_tf32 is False"
                        )
                    if kp.grid.productive_ctas > 0 and ph.iterations > 0:
                        waves = _ceil_div(kp.grid.threads_per_cta, wave_width)
                        if grp.active_waves_per_cta is not None and grp.active_waves_per_cta > waves:
                            violations.append(
                                f"Matrix instruction {grp.group_id!r} in kernel {kp.kernel_id!r} "
                                f"claims {grp.active_waves_per_cta} active waves but the CTA has {waves}"
                            )
                        issue = _matrix_issue_per_wave(grp, svc)
                        if issue is None:
                            violations.append(
                                f"Matrix instruction {grp.group_id!r} in kernel {kp.kernel_id!r} "
                                f"issues fractional or undefined physical instruction atoms "
                                f"(count_per_wave={grp.count_per_wave}, unit={grp.unit_kind}, "
                                f"atom_ops={svc.get('math_ops_per_step')})"
                            )
                        else:
                            matrix_modes.add(svc["resolved_op"])
                            active = waves if grp.active_waves_per_cta is None else grp.active_waves_per_cta
                            issued_atoms += kp.grid.productive_ctas * ph.iterations * active * issue[0]
                elif grp.count_per_wave > 0 and ph.iterations > 0:
                    op = grp.op_class.lower()
                    has_scalar_products |= "fma" in op or op in {"mad", "mul", "int32_mul", "vector_fp"}

        # A uniform matrix mode fixes the instruction geometry. Mixed engines
        # have no single such grid. Recomputing an existing tile adds no coverage.
        if len(matrix_modes) == 1 and not has_scalar_products:
            required_atoms = _dense_matrix_atom_floor(
                analyzed, k_to_stmts[kp.kernel_id], hw, next(iter(matrix_modes))
            )
            if issued_atoms < required_atoms:
                violations.append(
                    f"Incomplete contraction coverage in kernel {kp.kernel_id!r}: "
                    f"{issued_atoms} matrix instruction atoms < required {required_atoms}"
                )

    # -----------------------------------------------------------------------
    # Pillar 4: Hardware Resource, Residency & Per-Region Emptiness Feasibility
    # -----------------------------------------------------------------------
    max_threads_ev = hw.core.get("max_threads_per_block")
    max_shared_ev = hw.core.get("max_shared_bytes_per_block")
    if max_threads_ev is None or not isinstance(max_threads_ev.value, int):
        raise ValueError("HardwareProfile.core['max_threads_per_block'] must carry an integer value")
    if max_shared_ev is None or not isinstance(max_shared_ev.value, int):
        raise ValueError("HardwareProfile.core['max_shared_bytes_per_block'] must carry an integer value")
    max_threads_per_block = int(max_threads_ev.value)
    max_shared_bytes_per_block = int(max_shared_ev.value)

    any_workload_work = any(
        sa.domain_stats.active_points > 0 for sa in analyzed.statements if not sa.is_collective
    )

    for kp in plan.kernels:
        _verify_issue_and_merge(kp, wave_width, violations)
        if kp.live_values.retained_fragment_words > kp.live_values.fragment_words:
            violations.append(f"Kernel {kp.kernel_id!r} retained words exceed fragment capacity")
        if kp.grid.threads_per_cta > max_threads_per_block:
            violations.append(
                f"Kernel {kp.kernel_id!r} threads_per_cta ({kp.grid.threads_per_cta}) "
                f"exceeds max_threads_per_block ({max_threads_per_block})"
            )
        if kp.live_values.total_shared_bytes > max_shared_bytes_per_block:
            violations.append(
                f"Kernel {kp.kernel_id!r} total_shared_bytes ({kp.live_values.total_shared_bytes}) "
                f"exceeds max_shared_bytes_per_block ({max_shared_bytes_per_block})"
            )

        # Verify declared shared memory covers all distinct staged shared-memory buffer regions * staging_depth
        staged_buf_req: Dict[str, int] = {}
        for ph in kp.loop_phases:
            if ph.staging_mode in {"async_global_to_shared", "sync_global_to_shared", "shared_stage"}:
                for acc in ph.memory_accesses:
                    if acc.direction == "staged_global_to_shared":
                        b_key = acc.buffer_id if acc.buffer_id else acc.access_id
                        req_b = int(acc.issued_bytes_per_cta) * int(ph.staging_depth)
                        if req_b > staged_buf_req.get(b_key, 0):
                            staged_buf_req[b_key] = req_b
        min_req_staged_smem = sum(staged_buf_req.values())
        if min_req_staged_smem > kp.live_values.total_shared_bytes:
            violations.append(
                f"Kernel {kp.kernel_id!r} declared total_shared_bytes ({kp.live_values.total_shared_bytes}) "
                f"< required staged shared-memory allocation ({min_req_staged_smem}) across "
                f"{len(staged_buf_req)} distinct staged buffer(s)"
            )

        # Exact hardware residency & register-overflow verification
        res = _cached_evaluate_residency(kp.grid, kp.live_values, hw)
        if res.capacity_blocks_per_cu < 1 or res.effective_blocks_per_cu < 1 or res.spill_risk:
            violations.append(
                f"Kernel {kp.kernel_id!r} exceeds hardware residency capacity on {hw.profile_id!r}: "
                f"capacity_blocks_per_cu={res.capacity_blocks_per_cu}, "
                f"vector_regs_used={res.vector_regs_used}, "
                f"limiting_resource={res.limiting_resource!r}, spill_risk={res.spill_risk}"
            )

        # Per-region emptiness check (empty regions allow productive_ctas == 0)
        assoc_stmts = k_to_stmts.get(kp.kernel_id, set())
        if assoc_stmts:
            region_has_work = any(
                analyzed.statements[s].domain_stats.active_points > 0
                for s in assoc_stmts
                if not analyzed.statements[s].is_collective
            )
        else:
            region_has_work = any_workload_work

        if region_has_work and kp.grid.productive_ctas < 1:
            violations.append(
                f"Kernel {kp.kernel_id!r} has productive_ctas={kp.grid.productive_ctas} < 1 on non-empty region"
            )
        if kp.grid.task_mapping is None:
            violations.append(f"Kernel {kp.kernel_id!r} is missing mandatory GridPlan.task_mapping")

        for ph in kp.all_phases:
            stage_err = _check_phase_staging_supported(ph, hw, analyzed)
            if stage_err is not None:
                violations.append(stage_err)
            for acc in ph.memory_accesses:
                if acc.direction not in {"shared_read", "shared_write"} and acc.access_relation is None:
                    violations.append(
                        f"Global MemoryAccess {acc.access_id!r} in kernel {kp.kernel_id!r} "
                        f"is missing mandatory AccessRelation"
                    )

    # -----------------------------------------------------------------------
    # Pillar 5: Verified Lifetime-Interval Workspace Feasibility
    # -----------------------------------------------------------------------
    peak_ws = 0
    per_dev_ws: Tuple[Tuple[Any, int], ...] = ()
    norm_ta_intervals: Dict[str, List[Tuple[TemporaryAllocation, int, int]]] = {}
    uses_int_kernel_events = bool(plan.temporary_allocations) and all(
        isinstance(a.acquire_event, int)
        and not isinstance(a.acquire_event, bool)
        and isinstance(a.release_event, int)
        and not isinstance(a.release_event, bool)
        for a in plan.temporary_allocations
    )
    timeline_map = _build_plan_event_timeline_map(plan)

    try:
        peak_ws, per_dev_ws = compute_peak_workspace_bytes(plan.temporary_allocations, plan=plan)
        if plan.temporary_allocations:
            for ta, acq_c, rel_c in _normalize_device_events(plan.temporary_allocations, plan=plan):
                norm_ta_intervals.setdefault(ta.allocation_id, []).append((ta, acq_c, rel_c))
    except ValueError as exc:
        violations.append(str(exc))

    for k_idx, kp in enumerate(plan.kernels):
        for ph in kp.all_phases:
            ph_coord = (
                k_idx
                if uses_int_kernel_events
                else timeline_map.get(f"{kp.kernel_id}:{ph.phase_id}", timeline_map.get(ph.phase_id, k_idx))
            )
            for acc in ph.memory_accesses:
                if acc.direction in {"shared_read", "shared_write"}:
                    continue
                is_scratch = (
                    acc.allocation_ownership == "scratch"
                    or (acc.allocation_ownership == "unspecified" and acc.access_role == "scratch")
                )
                if not is_scratch:
                    continue
                req_scratch_b = max(acc.unique_bytes, int(acc.allocated_bytes or 0))
                matching_entries = norm_ta_intervals.get(acc.allocation_id, [])
                if not matching_entries:
                    violations.append(
                        f"Scratch MemoryAccess {acc.access_id!r} (allocation_id={acc.allocation_id!r}) "
                        f"is not declared in ProgramPlan.temporary_allocations"
                    )
                    continue

                # Require a SINGLE TemporaryAllocation entry that covers BOTH capacity AND liveness simultaneously!
                has_joint_coverage = any(
                    ta.aligned_bytes >= req_scratch_b and (acq_c <= ph_coord < rel_c)
                    for ta, acq_c, rel_c in matching_entries
                )
                if not has_joint_coverage:
                    any_liveness = any(acq_c <= ph_coord < rel_c for _, acq_c, rel_c in matching_entries)
                    max_ta_bytes = max(ta.aligned_bytes for ta, _, _ in matching_entries)
                    if not any_liveness:
                        violations.append(
                            f"Scratch allocation {acc.allocation_id!r} live interval does not cover "
                            f"kernel {kp.kernel_id!r} phase {ph.phase_id!r} (coord={ph_coord})"
                        )
                    elif max_ta_bytes < req_scratch_b:
                        violations.append(
                            f"Scratch allocation {acc.allocation_id!r} aligned_bytes ({max_ta_bytes}) "
                            f"< MemoryAccess required bytes ({req_scratch_b})"
                        )
                    else:
                        violations.append(
                            f"Scratch allocation {acc.allocation_id!r} has no single TemporaryAllocation "
                            f"simultaneously covering bytes>={req_scratch_b} and phase {ph.phase_id!r}"
                        )

    if ctx.workspace_limit_bytes is not None and peak_ws > ctx.workspace_limit_bytes:
        violations.append(
            f"Verified peak workspace ({peak_ws} B) exceeds ExecutionContext.workspace_limit_bytes "
            f"({ctx.workspace_limit_bytes} B)"
        )

    dev_mem_ev = hw.core.get("device_memory_bytes")
    if (
        dev_mem_ev is not None
        and isinstance(dev_mem_ev.value, int)
        and not isinstance(dev_mem_ev.value, bool)
        and dev_mem_ev.value > 0
        and peak_ws > int(dev_mem_ev.value)
    ):
        violations.append(
            f"Verified peak workspace ({peak_ws} B) exceeds HardwareProfile device_memory_bytes "
            f"({int(dev_mem_ev.value)} B)"
        )

    final_viols = tuple(violations)
    is_leg = len(final_viols) == 0
    cert_dig, plan_dig = compute_legality_certificate_digest(
        analyzed,
        plan,
        hw,
        ctx,
        is_legal=is_leg,
        violations=final_viols,
    )
    return LegalityCertificate(
        is_legal=is_leg,
        violations=final_viols,
        coverage_proof=coverage_details,
        peak_workspace_bytes=peak_ws,
        per_device_peak_workspace_bytes=per_dev_ws,
        checked_rewrites=len(rewrites_seq),
        certificate_digest=cert_dig,
        bound_plan_digest=plan_dig,
    )


__all__ = [
    "DISTRIBUTED_UNSUPPORTED_MSG",
    "LEGALITY_VERIFIER_VERSION",
    "LegalityCertificate",
    "compute_legality_certificate_digest",
    "compute_peak_workspace_bytes",
    "compute_structural_plan_digest",
    "verify_plan_legality",
]
