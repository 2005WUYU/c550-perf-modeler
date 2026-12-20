"""Unified LoopPhase dependency-DAG, cohort, and multi-kernel execution scheduler."""

from __future__ import annotations

from dataclasses import dataclass, replace
import inspect
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from gpu_perf_sim.op_sim.compute import (
    estimate_phase_compute_service,
    lookup_barrier_ns,
    lookup_instruction_service,
    lookup_shuffle_ns,
    lookup_staged_transfer_mode,
    timer_frequency_ghz,
)
from gpu_perf_sim.op_sim.memory import compute_access_dependency_map
from gpu_perf_sim.op_sim.plans import (
    VALID_COVERAGE_STATUSES,
    DependencyEdge,
    GridPlan,
    KernelPlan,
    LoopPhase,
    MemoryAccess,
    ProgramPlan,
    ServiceEstimate,
)
from gpu_perf_sim.op_sim.profile import (
    CompiledProfile,
    CurvePayload,
    HardwareProfile,
    ensure_compiled_profile,
)
from gpu_perf_sim.op_sim.specs import (
    SUPPORTED_TIMING_MODES,
    CommOccupancy,
    ExecutionContext,
    PhaseResourceVector,
)


@dataclass(frozen=True)
class ScheduleEstimate:
    """Compact wave-cohort quantization and launch overhead summary."""

    wave_steps: int
    launch_overhead_us: float


@dataclass(frozen=True)
class DAGNode:
    """Generic execution node for intra-phase or cross-engine (compute/memory/collective) DAG scheduling."""

    node_id: str
    kind: str
    first_iter_latency_ns: float
    steady_iter_latency_ns: float
    resource_demand_ns: float = 0.0
    serial_stream_group: Optional[str] = None


_COVERAGE_SEVERITY: Dict[str, int] = {
    status: idx for idx, status in enumerate(VALID_COVERAGE_STATUSES)
}

_COHORT_BYTE_DEMAND_KEYS: Tuple[str, ...] = (
    "hbm_read_bytes",
    "hbm_write_bytes",
    "hbm_bytes",
    "l2_read_bytes",
    "l2_write_bytes",
    "l2_bytes",
    "shared_read_bytes",
    "shared_write_bytes",
    "shared_bytes",
    "useful_read_bytes",
    "useful_write_bytes",
    "transaction_read_bytes",
    "transaction_write_bytes",
)


def _zero_phase_byte_totals() -> Dict[str, int]:
    return {bk: 0 for bk in _COHORT_BYTE_DEMAND_KEYS}


def _format_byte_total(val: float) -> int | float:
    rounded = round(val)
    if math.isclose(val, float(rounded), rel_tol=0.0, abs_tol=1e-6):
        return int(rounded)
    return float(val)


def _is_true_pointer_chase(acc: MemoryAccess) -> bool:
    """Return True strictly for serial pointer-chase dependencies (never for `indexed_lookup`)."""
    if acc.address_dependency_kind == "pointer_chase":
        return True
    if acc.address_dependency_kind == "indexed_lookup":
        return False
    return bool(acc.dependency_group)


def _inspect_cohort_estimator_signature(
    estimator: Callable[..., ServiceEstimate],
) -> Tuple[bool, bool]:
    """Return `(accepts_start_kw, accepts_three_positional)` for `cohort_memory_estimator`."""
    try:
        sig = inspect.signature(estimator)
    except (TypeError, ValueError):
        return False, False
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return True, False
    for p in params:
        if p.name == "cohort_start_cta" and p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True, False
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return False, True
    pos_params = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return False, (len(pos_params) >= 3)


def _require_wave_width(hw: Union[HardwareProfile, CompiledProfile]) -> int:
    ww = hw.wave_width
    if ww is None or isinstance(ww, bool) or ww < 1:
        raise ValueError("HardwareProfile.wave_width must be a positive integer")
    return int(ww)


def _require_cu_count(hw: Union[HardwareProfile, CompiledProfile]) -> int:
    cu = hw.cu_count if isinstance(hw, CompiledProfile) else hw.compute_unit_count
    if cu is None or isinstance(cu, bool) or cu < 1:
        raise ValueError("HardwareProfile.compute_unit_count must be >= 1")
    return int(cu)


def _merge_coverage_statuses(statuses: Sequence[str]) -> str:
    if not statuses:
        return "covered"
    worst = "covered"
    worst_rank = -1
    for st in statuses:
        rank = _COVERAGE_SEVERITY.get(st, 0)
        if rank > worst_rank:
            worst_rank = rank
            worst = st
    return worst


def _dedupe_eids(eids: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in eids:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _is_finite_nonneg(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) >= 0.0
    )


def _is_finite_pos(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) > 0.0
    )


def _extract_curve_rows(curve: Any) -> List[Dict[str, Any]]:
    if isinstance(curve, CurvePayload):
        axis_names = [str(a["name"]) for a in curve.axes]
        output_names = [str(o["name"]) for o in curve.outputs]
        raw_rows = curve.rows
    elif isinstance(curve, Mapping) and "rows" in curve:
        axis_names = [str(a["name"]) for a in curve.get("axes", ())]
        output_names = [str(o["name"]) for o in curve.get("outputs", ())]
        raw_rows = curve.get("rows", ())
    else:
        return []
    cols = axis_names + output_names
    rows: List[Dict[str, Any]] = []
    for r in raw_rows:
        if isinstance(r, Mapping):
            rows.append({str(k): v for k, v in r.items()})
        elif isinstance(r, (tuple, list)) and len(r) == len(cols):
            rows.append({cols[i]: r[i] for i in range(len(cols))})
    return rows


def _interp_premerged_1d(
    merged: Sequence[Tuple[float, float]],
    x: float,
    *,
    allow_linear_upper_tail: bool = False,
) -> Tuple[float, bool]:
    if not merged:
        raise ValueError("Cannot interpolate empty point sequence")
    if x <= merged[0][0] or len(merged) == 1:
        return merged[0][1], (x < merged[0][0])
    if x > merged[-1][0]:
        if allow_linear_upper_tail and len(merged) >= 2:
            x_prev, y_prev = merged[-2]
            x_last, y_last = merged[-1]
            dx = x_last - x_prev
            slope = max(0.0, (y_last - y_prev) / dx) if dx > 0.0 else 0.0
            return y_last + (x - x_last) * slope, True
        return merged[-1][1], True
    for i in range(len(merged) - 1):
        xa, ya = merged[i]
        xb, yb = merged[i + 1]
        if xa <= x <= xb:
            span = xb - xa
            if span <= 0.0:
                return ya, False
            alpha = (x - xa) / span
            return ya + alpha * (yb - ya), False
    return merged[-1][1], False


def _interp_1d_with_asymptotic_tail(
    points: Sequence[Tuple[float, float]],
    x: float,
    *,
    allow_linear_upper_tail: bool = False,
) -> Tuple[float, bool]:
    """Piecewise-linear 1D interpolation with optional positive asymptotic throughput tail."""
    if not points:
        raise ValueError("Cannot interpolate empty point sequence")
    sorted_pts = sorted((float(px), float(py)) for px, py in points)
    merged: List[Tuple[float, float]] = []
    idx = 0
    while idx < len(sorted_pts):
        x0 = sorted_pts[idx][0]
        ys = [sorted_pts[idx][1]]
        idx += 1
        while idx < len(sorted_pts) and math.isclose(sorted_pts[idx][0], x0, rel_tol=1e-12, abs_tol=1e-12):
            ys.append(sorted_pts[idx][1])
            idx += 1
        merged.append((x0, sum(ys) / float(len(ys))))
    return _interp_premerged_1d(merged, x, allow_linear_upper_tail=allow_linear_upper_tail)


def _lookup_default_memory_dependency_latency_ns(
    access: MemoryAccess,
    hw: HardwareProfile,
) -> Tuple[float, List[str]]:
    """Lookup unloaded baseline dependent-load latency (`ns`) when `memory_est` omits per-access maps."""
    if access.direction in {"write", "shared_write"} and not _is_true_pointer_chase(access):
        return 0.0, []

    if access.direction in {"shared_read", "shared_write"}:
        smem_ev = hw.core.get("shared_access_profile")
        if smem_ev is not None and isinstance(smem_ev.value, Mapping):
            sval = smem_ev.value
            if _is_finite_pos(sval.get("pointer_chase_latency_ns")):
                return float(sval["pointer_chase_latency_ns"]), _dedupe_eids(smem_ev.evidence_ids)
            if _is_finite_pos(sval.get("pointer_chase_latency_clock64_cycles")):
                ns = float(sval["pointer_chase_latency_clock64_cycles"]) / timer_frequency_ghz(hw)
                return ns, _dedupe_eids(smem_ev.evidence_ids)
        return 0.0, []

    dep_ev = hw.core.get("dependent_load_latency")
    if dep_ev is None or not isinstance(dep_ev.value, Mapping):
        return 0.0, []

    dval = dep_ev.value
    eids = _dedupe_eids(dep_ev.evidence_ids)
    curve_rows = _extract_curve_rows(dval.get("curve"))
    unloaded_pts: List[Tuple[float, float]] = []
    for r in curve_rows:
        tbw = float(r.get("target_bw_fraction", 0.0))
        if tbw <= 1e-6 and _is_finite_pos(r.get("working_set_bytes")):
            ws = float(r["working_set_bytes"])
            if _is_finite_pos(r.get("dependent_load_latency_ns")):
                lat = float(r["dependent_load_latency_ns"])
            elif _is_finite_pos(r.get("dependent_load_latency_cycles")):
                lat = float(r["dependent_load_latency_cycles"]) / timer_frequency_ghz(hw)
            else:
                continue
            unloaded_pts.append((math.log(max(1.0, ws)), lat))

    ws_query = float(max(1, access.unique_bytes if access.unique_bytes > 0 else access.cta_contiguous_span_bytes))
    if unloaded_pts:
        base_lat, _ = _interp_1d_with_asymptotic_tail(
            unloaded_pts,
            math.log(max(1.0, ws_query)),
            allow_linear_upper_tail=False,
        )
        return base_lat, eids

    for summary_k in ("unloaded_hbm_64mib_ns", "unloaded_l2_2mib_ns", "unloaded_l1_8kib_ns"):
        if _is_finite_pos(dval.get(summary_k)):
            return float(dval[summary_k]), eids
    return 0.0, []


def _longest_acyclic_path_ns(
    node_order: Sequence[str],
    node_latencies: Mapping[str, float],
    d0_edges: Sequence[Tuple[str, str, float]],
) -> float:
    """Compute critical-path span (`ns`) on a zero-distance DAG, safely breaking any malformed d=0 cycles."""
    if not node_order:
        return 0.0
    adj: Dict[str, List[Tuple[str, float]]] = {nid: [] for nid in node_order}
    indeg: Dict[str, int] = {nid: 0 for nid in node_order}
    for u, v, delay in d0_edges:
        if u in adj and v in adj and u != v:
            adj[u].append((v, delay))
            indeg[v] += 1

    ready = [nid for nid in node_order if indeg[nid] == 0]
    visited: Set[str] = set()
    topo: List[str] = []
    while len(visited) < len(node_order):
        if not ready:
            for cand in node_order:
                if cand not in visited:
                    ready.append(cand)
                    break
        cur = ready.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        topo.append(cur)
        for nxt, _ in adj[cur]:
            if nxt not in visited:
                indeg[nxt] -= 1
                if indeg[nxt] <= 0:
                    ready.append(nxt)

    pos = {nid: i for i, nid in enumerate(topo)}
    start_ns: Dict[str, float] = {nid: 0.0 for nid in topo}
    finish_ns: Dict[str, float] = {}
    for nid in topo:
        f_t = start_ns[nid] + float(node_latencies.get(nid, 0.0))
        finish_ns[nid] = f_t
        for nxt, delay in adj[nid]:
            if pos[nxt] > pos[nid]:
                cand_start = f_t + delay
                if cand_start > start_ns[nxt]:
                    start_ns[nxt] = cand_start
    return max(finish_ns.values()) if finish_ns else 0.0


def _maximum_cycle_ratio_ns(
    node_ids: Sequence[str],
    node_latencies: Mapping[str, float],
    edges: Sequence[Tuple[str, str, int, float]],
) -> float:
    """Compute exact maximum cycle ratio `max_c (sum_{e in c} l_e / sum_{e in c} d_e)` for `sum d_e > 0`."""
    if not node_ids or not any(d > 0 for _, _, d, _ in edges):
        return 0.0

    valid_set = set(node_ids)
    weighted_edges: List[Tuple[int, int, int, float]] = []
    idx_map = {nid: i for i, nid in enumerate(node_ids)}
    max_possible_ratio = 0.0
    for u, v, dist, extra_delay in edges:
        if u not in valid_set or v not in valid_set:
            continue
        if dist == 0 and u == v:
            continue
        w = float(node_latencies.get(u, 0.0)) + float(extra_delay)
        weighted_edges.append((idx_map[u], idx_map[v], int(dist), w))
        max_possible_ratio += max(0.0, w)

    if not weighted_edges or max_possible_ratio <= 0.0:
        return 0.0

    n = len(node_ids)

    def _has_positive_cycle(lam: float) -> bool:
        dist_arr = [0.0] * n
        for _ in range(n - 1):
            updated = False
            for ui, vi, d_iter, w_val in weighted_edges:
                cand = dist_arr[ui] + (w_val - lam * float(d_iter))
                if cand > dist_arr[vi] + 1e-12:
                    dist_arr[vi] = cand
                    updated = True
            if not updated:
                return False
        for ui, vi, d_iter, w_val in weighted_edges:
            if dist_arr[ui] + (w_val - lam * float(d_iter)) > dist_arr[vi] + 1e-10:
                return True
        return False

    if not _has_positive_cycle(0.0):
        return 0.0

    lo = 0.0
    hi = max_possible_ratio
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        if _has_positive_cycle(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def evaluate_repeated_dag(
    nodes: Sequence[DAGNode],
    edges: Sequence[DependencyEdge],
    *,
    sync_serial_ns: float = 0.0,
    max_inflight_iters: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate intra-iteration critical path and loop-carried recurrence interval for a repeated DAG.

    `ii_recurrence_ns` comes strictly from true loop-carried cycles (`sum d_e >= 1`),
    per-iteration synchronization serial latency (`sync_serial_ns`), and optional finite
    in-flight iteration/buffer capacity (`(steady_dag_span + sync_serial_ns) / max_inflight_iters`).
    Independent iterations (`d=0` only, unbounded in-flight) are never forced into `ii_recurrence_ns`.
    """
    if max_inflight_iters is not None and (
        isinstance(max_inflight_iters, bool) or not isinstance(max_inflight_iters, int) or max_inflight_iters < 1
    ):
        raise ValueError(f"max_inflight_iters must be None or int >= 1, got {max_inflight_iters!r}")

    node_order = [n.node_id for n in nodes]
    node_set = set(node_order)
    first_lat = {n.node_id: n.first_iter_latency_ns for n in nodes}
    steady_lat = {n.node_id: n.steady_iter_latency_ns for n in nodes}

    d0_edges: List[Tuple[str, str, float]] = []
    all_edges: List[Tuple[str, str, int, float]] = []
    for e in edges:
        if e.src_id in node_set and e.dst_id in node_set:
            delay = float(e.min_delay_ns or 0.0)
            if e.iter_distance == 0:
                d0_edges.append((e.src_id, e.dst_id, delay))
            all_edges.append((e.src_id, e.dst_id, e.iter_distance, delay))

    streams: Dict[str, List[str]] = {}
    for n in nodes:
        if n.serial_stream_group is not None:
            streams.setdefault(n.serial_stream_group, []).append(n.node_id)

    multi_node_streams = [seq_ids for seq_ids in streams.values() if len(seq_ids) >= 2]
    if not d0_edges and not all_edges:
        # Fast exact O(V) path when zero explicit edges exist
        stream_first_max = 0.0
        stream_steady_max = 0.0
        streamed_nids: Set[str] = set()
        for seq_ids in streams.values():
            sf = 0.0
            ss = 0.0
            for nid in seq_ids:
                streamed_nids.add(nid)
                sf += first_lat[nid]
                ss += steady_lat[nid]
            if sf > stream_first_max:
                stream_first_max = sf
            if ss > stream_steady_max:
                stream_steady_max = ss
        first_dag_span = stream_first_max
        steady_dag_span = stream_steady_max
        for nid in node_order:
            if nid not in streamed_nids:
                if first_lat[nid] > first_dag_span:
                    first_dag_span = first_lat[nid]
                if steady_lat[nid] > steady_dag_span:
                    steady_dag_span = steady_lat[nid]
        explicit_cycle_ns = 0.0
    else:
        if multi_node_streams:
            if not d0_edges:
                for seq_ids in multi_node_streams:
                    for idx in range(len(seq_ids) - 1):
                        u_id = seq_ids[idx]
                        v_id = seq_ids[idx + 1]
                        d0_edges.append((u_id, v_id, 0.0))
                        all_edges.append((u_id, v_id, 0, 0.0))
            else:
                reach: Dict[str, Set[str]] = {nid: {nid} for nid in node_order}
                for u, v, _ in d0_edges:
                    reach[u].add(v)
                for k_id in node_order:
                    for i_id in node_order:
                        if k_id in reach[i_id]:
                            reach[i_id].update(reach[k_id])

                for seq_ids in multi_node_streams:
                    for idx in range(len(seq_ids) - 1):
                        u_id = seq_ids[idx]
                        v_id = seq_ids[idx + 1]
                        if u_id not in reach[v_id] and v_id not in reach[u_id]:
                            d0_edges.append((u_id, v_id, 0.0))
                            all_edges.append((u_id, v_id, 0, 0.0))
                            for anc in node_order:
                                if u_id in reach[anc]:
                                    reach[anc].update(reach[v_id])

        first_dag_span = _longest_acyclic_path_ns(node_order, first_lat, d0_edges)
        steady_dag_span = _longest_acyclic_path_ns(node_order, steady_lat, d0_edges)
        explicit_cycle_ns = _maximum_cycle_ratio_ns(node_order, steady_lat, all_edges)

    first_iter_ns = first_dag_span + sync_serial_ns
    steady_iter_span_ns = steady_dag_span + sync_serial_ns

    loop_carried_ii_ns = (explicit_cycle_ns + sync_serial_ns) if explicit_cycle_ns > 0.0 else 0.0
    inflight_ii_ns = (
        steady_iter_span_ns / float(max_inflight_iters)
        if max_inflight_iters is not None
        else 0.0
    )
    ii_recurrence_ns = max(loop_carried_ii_ns, inflight_ii_ns, sync_serial_ns)

    return {
        "first_iter_ns": first_iter_ns,
        "steady_body_dag_ns": steady_dag_span,
        "explicit_cycle_mean_ns": explicit_cycle_ns,
        "inflight_capacity_ii_ns": inflight_ii_ns,
        "sync_serial_ns": sync_serial_ns,
        "ii_recurrence_ns": ii_recurrence_ns,
    }


def _resolve_phase_staged_mode(
    phase: LoopPhase,
    hw: Union[HardwareProfile, CompiledProfile],
) -> Optional[Dict[str, Any]]:
    """Resolve P40 staged-transfer overlap info ONLY when `phase.staging_mode` matches `hw`."""
    if phase.staging_mode is None:
        return None
    comp = ensure_compiled_profile(hw)
    raw_hw = comp.hw
    has_shared_transfer = (
        any(
            m.direction in ("staged_global_to_shared", "shared_write", "shared_read")
            for m in phase.memory_accesses
        )
        if phase.staging_mode == "shared_stage"
        else True
    )
    stage_key = (phase.staging_mode, int(phase.staging_depth), bool(has_shared_transfer))
    if stage_key in comp.memo.staged_mode:
        return comp.memo.staged_mode[stage_key]

    res_info: Optional[Dict[str, Any]] = None
    if phase.staging_mode == "async_global_to_shared":
        info = lookup_staged_transfer_mode(
            "global",
            "shared",
            phase.staging_depth,
            raw_hw,
            prefer_async=True,
        )
        res_info = info if (info is not None and bool(info.get("is_async", False))) else None
    elif phase.staging_mode == "sync_global_to_shared":
        info = lookup_staged_transfer_mode(
            "global",
            "shared",
            phase.staging_depth,
            raw_hw,
            prefer_async=False,
        )
        res_info = info if (info is not None and not bool(info.get("is_async", False))) else None
    elif phase.staging_mode == "shared_stage":
        if has_shared_transfer:
            info = lookup_staged_transfer_mode(
                "global",
                "shared",
                phase.staging_depth,
                raw_hw,
                prefer_async=False,
            )
            res_info = info if (info is not None and not bool(info.get("is_async", False))) else None
    elif phase.staging_mode == "register_prefetch":
        res_info = lookup_staged_transfer_mode(
            "global",
            "register",
            phase.staging_depth,
            raw_hw,
            prefer_async=False,
        )
    comp.memo.put(comp.memo.staged_mode, stage_key, res_info)
    return res_info


def _derive_explicit_buffer_reuse_edges(
    phase: LoopPhase,
) -> Tuple[List[DependencyEdge], Set[str]]:
    """Derive stage-slot buffer-reuse edges (`lastRead(b, i) -> firstOverwrite(b, i + D)`) and intra-iter reuse edges."""
    effective_edges: List[DependencyEdge] = list(phase.edges)
    aliased_ids: Set[str] = set()

    for e in effective_edges:
        if e.kind == "buffer_reuse" and e.iter_distance == 0:
            aliased_ids.add(e.src_id)
            aliased_ids.add(e.dst_id)

    producers_by_buf: Dict[str, List[MemoryAccess]] = {}
    readers_by_buf: Dict[str, List[MemoryAccess]] = {}
    for acc in phase.memory_accesses:
        bid = acc.buffer_id.strip()
        if not bid:
            continue
        if acc.direction in ("staged_global_to_shared", "shared_write"):
            producers_by_buf.setdefault(bid, []).append(acc)
        elif acc.direction == "shared_read":
            readers_by_buf.setdefault(bid, []).append(acc)

    if not producers_by_buf:
        return effective_edges, aliased_ids

    stage_depth = max(1, int(phase.staging_depth))
    has_multi_prod = any(len(prods) >= 2 for prods in producers_by_buf.values())
    if not has_multi_prod and phase.iterations <= stage_depth:
        return effective_edges, aliased_ids

    node_order = [g.group_id for g in phase.instructions] + [m.access_id for m in phase.memory_accesses]
    comp_pos = {g.group_id: idx for idx, g in enumerate(phase.instructions)}
    mem_pos = {m.access_id: idx for idx, m in enumerate(phase.memory_accesses)}

    direct_d0: Dict[str, Set[str]] = {nid: set() for nid in node_order}
    reach_d0: Dict[str, Set[str]] = {nid: {nid} for nid in node_order}
    for e in effective_edges:
        if e.iter_distance == 0 and e.src_id in reach_d0 and e.dst_id in reach_d0:
            direct_d0[e.src_id].add(e.dst_id)
            reach_d0[e.src_id].add(e.dst_id)
    for k_id in node_order:
        for i_id in node_order:
            if k_id in reach_d0[i_id]:
                reach_d0[i_id].update(reach_d0[k_id])

    def _add_d0_edge(u_id: str, v_id: str) -> None:
        if u_id == v_id:
            return
        if v_id in reach_d0.get(u_id, set()) or u_id in reach_d0.get(v_id, set()):
            return
        effective_edges.append(DependencyEdge(u_id, v_id, iter_distance=0, kind="buffer_reuse"))
        for anc in node_order:
            if u_id in reach_d0[anc]:
                reach_d0[anc].update(reach_d0[v_id])

    for bid, prods in producers_by_buf.items():
        # Group paired `staged_global_to_shared -> shared_write` of the SAME stage transfer into one write group
        write_groups: List[List[MemoryAccess]] = []
        for p_acc in prods:
            if (
                write_groups
                and write_groups[-1][-1].direction == "staged_global_to_shared"
                and p_acc.direction == "shared_write"
                and (
                    p_acc.access_id in direct_d0.get(write_groups[-1][-1].access_id, set())
                    or (
                        p_acc.access_id in reach_d0.get(write_groups[-1][-1].access_id, set())
                        and not any(
                            cid in comp_pos and p_acc.access_id in reach_d0.get(cid, set())
                            for cid in reach_d0.get(write_groups[-1][-1].access_id, set())
                        )
                    )
                )
            ):
                write_groups[-1].append(p_acc)
            else:
                write_groups.append([p_acc])

        buf_readers = readers_by_buf.get(bid, [])

        def _find_group_last_read(
            grp_prods: List[MemoryAccess],
            next_grp_prods: Optional[List[MemoryAccess]],
        ) -> str:
            grp_ids = {p.access_id for p in grp_prods}
            grp_exit_id = grp_prods[-1].access_id
            next_entry_ids = {p.access_id for p in next_grp_prods} if next_grp_prods else set()

            # Compute earliest compute consumer position of `next_grp_prods` (if any)
            next_comp_positions: List[int] = []
            if next_grp_prods:
                for np_acc in next_grp_prods:
                    for dst_c, c_idx in comp_pos.items():
                        if dst_c in reach_d0.get(np_acc.access_id, set()):
                            next_comp_positions.append(c_idx)
            next_first_pos = min(next_comp_positions) if next_comp_positions else len(phase.instructions)

            # Identify shared_read nodes on `bid` associated with this write group
            assoc_readers: List[MemoryAccess] = []
            grp_max_mpos = max(mem_pos.get(p.access_id, -1) for p in grp_prods)
            next_min_mpos = (
                min(mem_pos.get(p.access_id, len(phase.memory_accesses)) for p in next_grp_prods)
                if next_grp_prods
                else len(phase.memory_accesses)
            )
            for r_acc in buf_readers:
                rid = r_acc.access_id
                if any(nid in reach_d0.get(rid, set()) for nid in grp_ids):
                    continue
                if any(rid in reach_d0.get(nid, set()) for nid in next_entry_ids):
                    continue
                r_mpos = mem_pos.get(rid, -1)
                if any(rid in reach_d0.get(gid, set()) for gid in grp_ids) or (
                    len(write_groups) == 1 or (grp_max_mpos < r_mpos < next_min_mpos)
                ):
                    assoc_readers.append(r_acc)

            seed_ids = set(grp_ids) | {r.access_id for r in assoc_readers}
            comp_candidates: List[Tuple[int, str]] = []
            for sid in seed_ids:
                for dst_c, c_idx in comp_pos.items():
                    if dst_c in reach_d0.get(sid, set()) and c_idx < next_first_pos:
                        if not any(dst_c in reach_d0.get(nid, set()) for nid in next_entry_ids):
                            comp_candidates.append((c_idx, dst_c))

            if comp_candidates:
                comp_candidates.sort(key=lambda item: item[0])
                return comp_candidates[-1][1]
            if assoc_readers:
                assoc_readers.sort(key=lambda r_a: mem_pos.get(r_a.access_id, 0))
                return assoc_readers[-1].access_id
            return grp_exit_id

        if len(write_groups) >= 2:
            for wg in write_groups:
                for p_acc in wg:
                    aliased_ids.add(p_acc.access_id)
            for idx_g in range(len(write_groups) - 1):
                wg_prev = write_groups[idx_g]
                wg_next = write_groups[idx_g + 1]
                next_entry = wg_next[0].access_id
                if next_entry in reach_d0.get(wg_prev[-1].access_id, set()):
                    continue
                rel_src = _find_group_last_read(wg_prev, wg_next)
                _add_d0_edge(rel_src, next_entry)

        if phase.iterations > stage_depth:
            for wg in write_groups:
                for p_acc in wg:
                    aliased_ids.add(p_acc.access_id)
            first_overwrite_id = write_groups[0][0].access_id
            last_read_id = _find_group_last_read(write_groups[-1], None)
            has_slot_reuse_edge = any(
                0 < e.iter_distance <= stage_depth
                and e.dst_id in reach_d0.get(first_overwrite_id, {first_overwrite_id})
                and (e.src_id == last_read_id or e.src_id in reach_d0.get(last_read_id, {last_read_id}))
                for e in effective_edges
            )
            if not has_slot_reuse_edge and first_overwrite_id != last_read_id:
                effective_edges.append(
                    DependencyEdge(
                        last_read_id,
                        first_overwrite_id,
                        iter_distance=stage_depth,
                        kind="buffer_reuse",
                    )
                )

    return effective_edges, aliased_ids


def _resolve_access_iter_dependency_ns(
    acc: MemoryAccess,
    mem_est: ServiceEstimate,
    dep_map: Mapping[str, float],
    dag_mem_ids: Set[str],
    iterations: int,
    recomputation_multiplier: int,
    hw: HardwareProfile,
) -> Tuple[float, List[str]]:
    """Resolve per-iteration dependent latency (`ns`) for a memory node from `mem_est`.

    Distinguishes true serial pointer chains (`address_dependency_kind == 'pointer_chase'`)
    from `indexed_lookup` / indirect gathers: `is_indirect` alone never implies a serial
    pointer chain, while true `pointer_chase` preserves undiscounted single-hop latency.
    """
    is_ptr_chase = _is_true_pointer_chase(acc)
    if acc.access_id not in dag_mem_ids and not is_ptr_chase:
        return 0.0, []

    rd = mem_est.resource_demands
    recomp_scale = float(max(1, recomputation_multiplier))

    if is_ptr_chase:
        fr_key = f"first_response_ns.{acc.access_id}"
        undiscounted_hop = 0.0
        if fr_key in rd:
            undiscounted_hop = float(rd[fr_key]) * recomp_scale
        elif "first_response_ns" in rd and len(dep_map) <= 1:
            undiscounted_hop = float(rd["first_response_ns"]) * recomp_scale

        cand_dep = 0.0
        if acc.access_id in dep_map:
            cand_dep = float(dep_map[acc.access_id])
        else:
            for key in (
                f"access_dependency_ns.{acc.access_id}",
                f"access_latency_ns.{acc.access_id}",
                f"node_serial_ns.{acc.access_id}",
            ):
                if key in rd:
                    cand_dep = float(rd[key])
                    break
            else:
                if "iter_dependency_latency_ns" in rd:
                    cand_dep = float(rd["iter_dependency_latency_ns"])
                elif "dependency_latency_ns" in rd and float(rd["dependency_latency_ns"]) > 0.0 and not dep_map:
                    cand_dep = float(rd["dependency_latency_ns"]) / float(max(1, iterations))

        best_chase = max(cand_dep, undiscounted_hop)
        if best_chase > 0.0:
            return best_chase, []
        if not dep_map and "resource_service_ns" not in rd:
            lat_fb, eids_fb = _lookup_default_memory_dependency_latency_ns(acc, hw)
            return lat_fb * recomp_scale, eids_fb
        return 0.0, []

    if acc.access_id in dep_map:
        return float(dep_map[acc.access_id]), []

    for key in (
        f"access_dependency_ns.{acc.access_id}",
        f"access_latency_ns.{acc.access_id}",
        f"node_serial_ns.{acc.access_id}",
        f"first_response_ns.{acc.access_id}",
    ):
        if key in rd:
            return float(rd[key]), []

    if "iter_dependency_latency_ns" in rd:
        return float(rd["iter_dependency_latency_ns"]), []

    if "dependency_latency_ns" in rd and float(rd["dependency_latency_ns"]) > 0.0 and not dep_map:
        return float(rd["dependency_latency_ns"]) / float(max(1, iterations)), []

    # Fallback ONLY for synthetic/stubbed `ServiceEstimate` inputs (e.g. `_zero_mem_est()` in unit tests)
    if not dep_map and "resource_service_ns" not in rd:
        lat_fb, eids_fb = _lookup_default_memory_dependency_latency_ns(acc, hw)
        return lat_fb * recomp_scale, eids_fb

    return 0.0, []


def _resolve_default_max_inflight_iters(
    phase: LoopPhase,
    waited_mem_accesses: Sequence[MemoryAccess],
    aliased_access_ids: Set[str],
    hw: HardwareProfile,
) -> Optional[int]:
    """Determine finite in-flight iteration capacity per context when not explicitly specified."""
    credit_cap: Optional[int] = None
    mc = hw.refinements.memory_credit_model
    if isinstance(mc, Mapping) and str(mc.get("support", "supported")) == "supported":
        raw_cap = mc.get("max_inflight_iters", mc.get("max_outstanding_groups_per_wave"))
        if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) and raw_cap >= 1:
            credit_cap = raw_cap

    if aliased_access_ids:
        cap = max(1, phase.staging_depth)
    elif phase.staging_mode is not None or phase.staging_depth > 1:
        cap = max(1, phase.staging_depth)
    elif waited_mem_accesses:
        max_q = max(1 if a.load_packets_per_lane is not None else a.independent_load_groups
                    for a in waited_mem_accesses)
        cap = max(1, phase.staging_depth, max_q)
    elif phase.barriers_per_iter > 0:
        cap = max(1, phase.staging_depth)
    else:
        return credit_cap

    if credit_cap is not None:
        return min(cap, credit_cap)
    return cap


def schedule_loop_phase(
    phase: LoopPhase,
    compute_est: ServiceEstimate,
    memory_est: ServiceEstimate,
    grid: GridPlan,
    active_blocks_per_cu: int,
    hw: Union[HardwareProfile, CompiledProfile],
    *,
    cohort_memory_estimator: Optional[Callable[..., ServiceEstimate]] = None,
    max_inflight_iters: Optional[int] = None,
    numeric_only: bool = False,
) -> Dict[str, Any]:
    """Schedule one `LoopPhase(V, E, I)` across CU cohorts under resource and recurrence constraints."""
    if isinstance(active_blocks_per_cu, bool) or not isinstance(active_blocks_per_cu, int) or active_blocks_per_cu < 1:
        raise ValueError(f"active_blocks_per_cu must be an int >= 1, got {active_blocks_per_cu!r}")

    comp = ensure_compiled_profile(hw)
    raw_hw = comp.hw
    cu_count = _require_cu_count(comp)
    wave_width = _require_wave_width(comp)

    b_per_cu = min(active_blocks_per_cu, grid.residency_limit) if grid.residency_limit is not None else active_blocks_per_cu
    b_per_cu = max(1, b_per_cu)

    cta_waves = max(1, math.ceil(grid.threads_per_cta / float(wave_width)))
    predicated_waves_default = max(1, math.ceil(cta_waves * grid.active_predicate_fraction))
    if phase.instructions:
        active_waves_per_cta = max(
            (g.active_waves_per_cta if g.active_waves_per_cta is not None else predicated_waves_default)
            for g in phase.instructions
        )
    else:
        active_waves_per_cta = predicated_waves_default
    active_waves_per_cta = max(1, int(active_waves_per_cta))

    sync_scope = "cta_barrier" if phase.barriers_per_iter > 0 else "wave_local"
    resident_context_ceiling = b_per_cu if phase.barriers_per_iter > 0 else (b_per_cu * active_waves_per_cta)

    cov_list: List[str] = [compute_est.coverage_status, memory_est.coverage_status]
    merged_cov = _merge_coverage_statuses(cov_list)
    eids: List[str] = list(compute_est.evidence_ids) + list(memory_est.evidence_ids)

    if merged_cov == "unsupported":
        dedup_eids = _dedupe_eids(eids) or ["unsupported.phase"]
        se_unsup = (
            None
            if numeric_only
            else ServiceEstimate(
                time_ns=0.0,
                byte_basis=memory_est.byte_basis,
                timing_scope="net_service",
                includes_launch=False,
                includes_transaction_loss=memory_est.includes_transaction_loss,
                includes_concurrency_loss=memory_est.includes_concurrency_loss,
                includes_compute_overlap=True,
                resource_demands={"unsupported": 1.0},
                evidence_ids=tuple(dedup_eids),
                coverage_status="unsupported",
            )
        )
        return {
            "phase_id": phase.phase_id,
            "time_ns": 0.0,
            "time_us": 0.0,
            "iterations": phase.iterations,
            "launched_ctas": grid.launched_ctas,
            "productive_ctas": grid.productive_ctas,
            "active_cus": 0,
            "active_blocks_per_cu": b_per_cu,
            "active_waves_per_cta": active_waves_per_cta,
            "active_predicate_fraction": grid.active_predicate_fraction,
            "recomputation_multiplier": phase.recomputation_multiplier,
            "cohorts": 0,
            "cohort_details": [],
            "compressed_cohort_slices": [],
            "sync_scope": sync_scope,
            "independent_contexts_per_cu": 0,
            "resident_context_ceiling_per_cu": resident_context_ceiling,
            "ii_resource_ns": 0.0,
            "ii_cohort_resource_ns": 0.0,
            "ii_recurrence_ns": 0.0,
            "ii_effective_per_chain_ns": 0.0,
            "first_iter_ns": 0.0,
            "drain_ns": 0.0,
            "compute_resource_ns": 0.0,
            "memory_resource_ns": 0.0,
            "dependency_bound_ns": 0.0,
            "dominant_regime": "unsupported",
            "staging_mode_resolved": None,
            "memory_paths": [],
            **_zero_phase_byte_totals(),
            "service_estimate": se_unsup,
            "coverage_status": "unsupported",
            "evidence_ids": dedup_eids,
        }

    if grid.productive_ctas == 0 or phase.iterations == 0:
        dedup_eids = _dedupe_eids(eids) or ["empty.phase"]
        se_empty = (
            None
            if numeric_only
            else ServiceEstimate(
                time_ns=0.0,
                byte_basis=memory_est.byte_basis,
                timing_scope="net_service",
                includes_launch=False,
                includes_transaction_loss=memory_est.includes_transaction_loss,
                includes_concurrency_loss=memory_est.includes_concurrency_loss,
                includes_compute_overlap=True,
                resource_demands={"compute_resource_ns": 0.0, "memory_resource_ns": 0.0},
                evidence_ids=tuple(dedup_eids),
                coverage_status=merged_cov,
            )
        )
        return {
            "phase_id": phase.phase_id,
            "time_ns": 0.0,
            "time_us": 0.0,
            "iterations": phase.iterations,
            "launched_ctas": grid.launched_ctas,
            "productive_ctas": grid.productive_ctas,
            "active_cus": 0,
            "active_blocks_per_cu": b_per_cu,
            "active_waves_per_cta": active_waves_per_cta,
            "active_predicate_fraction": grid.active_predicate_fraction,
            "recomputation_multiplier": phase.recomputation_multiplier,
            "cohorts": 0,
            "cohort_details": [],
            "compressed_cohort_slices": [],
            "sync_scope": sync_scope,
            "independent_contexts_per_cu": 0,
            "resident_context_ceiling_per_cu": resident_context_ceiling,
            "ii_resource_ns": 0.0,
            "ii_cohort_resource_ns": 0.0,
            "ii_recurrence_ns": 0.0,
            "ii_effective_per_chain_ns": 0.0,
            "first_iter_ns": 0.0,
            "drain_ns": 0.0,
            "compute_resource_ns": 0.0,
            "memory_resource_ns": 0.0,
            "dependency_bound_ns": 0.0,
            "dominant_regime": "empty",
            "staging_mode_resolved": None,
            "memory_paths": [],
            **_zero_phase_byte_totals(),
            "service_estimate": se_empty,
            "coverage_status": merged_cov,
            "evidence_ids": dedup_eids,
        }

    productive_ctas = grid.productive_ctas
    active_cus = min(productive_ctas, cu_count)
    cohort_capacity = cu_count * b_per_cu
    num_cohorts = math.ceil(productive_ctas / float(cohort_capacity))
    max_ctas_on_any_cu = math.ceil(productive_ctas / float(cu_count))
    recomp = float(phase.recomputation_multiplier)

    # 1. Resolve P40 staged transfer mode ONLY when `phase.staging_mode` matches `hw` (never on unstaged phases!)
    stage_info = _resolve_phase_staged_mode(phase, comp)
    if stage_info is not None:
        eids.extend(stage_info.get("evidence_ids") or ())
        st_cov = stage_info.get("coverage_status")
        if isinstance(st_cov, str) and st_cov in _COVERAGE_SEVERITY:
            cov_list.append(st_cov)

    # 2. Construct compute DAG nodes and explicit buffer-reuse edges (zero 4-barrier heuristic!)
    compute_dag_nodes: List[DAGNode] = []
    for grp in phase.instructions:
        n_ser_key = f"node_serial_ns.{grp.group_id}"
        n_res_key = f"node_cta_res_ns.{grp.group_id}"
        if n_ser_key in compute_est.resource_demands:
            c_lat = float(compute_est.resource_demands[n_ser_key])
            c_res = float(compute_est.resource_demands.get(n_res_key, 0.0))
        else:
            svc = lookup_instruction_service(grp, raw_hw)
            eids.extend(svc.get("evidence_ids") or ())
            eff_w = grp.active_waves_per_cta if grp.active_waves_per_cta is not None else active_waves_per_cta
            w_svc = float(svc.get("wave_service_ns_per_cu") or 0.0)
            c_res = float(eff_w) * w_svc * recomp
            c_lat = max(
                float(svc.get("serial_chain_ns") or 0.0),
                w_svc if (eff_w > 0 and grp.count_per_wave > 0.0 and grp.dependency_depth > 0) else 0.0,
            ) * recomp

        compute_dag_nodes.append(
            DAGNode(
                node_id=grp.group_id,
                kind="compute",
                first_iter_latency_ns=c_lat,
                steady_iter_latency_ns=c_lat,
                resource_demand_ns=c_res,
                serial_stream_group="simt_pc",
            )
        )

    effective_edges, aliased_access_ids = _derive_explicit_buffer_reuse_edges(phase)

    # Loop-carried matrix accumulator recurrence (`iter_distance = 1`): reduction loops accumulating into
    # matrix registers carry an explicit sequential accumulator dependency across consecutive iterations.
    if phase.iterations > 1:
        comp_ids = {g.group_id for g in phase.instructions}
        for grp in phase.instructions:
            if grp.unit_kind in ("matrix_wave_inst", "matrix_math_op"):
                has_comp_succ_d0 = any(
                    e.iter_distance == 0 and e.src_id == grp.group_id and e.dst_id != grp.group_id and e.dst_id in comp_ids
                    for e in effective_edges
                )
                has_accum_carry = any(
                    e.iter_distance == 1
                    and (e.src_id == grp.group_id or e.dst_id == grp.group_id)
                    and e.kind in ("reduction", "data")
                    for e in effective_edges
                )
                if not has_accum_carry and not has_comp_succ_d0:
                    effective_edges.append(
                        DependencyEdge(grp.group_id, grp.group_id, iter_distance=1, kind="reduction")
                    )

    # True pointer-chase accesses (`address_dependency_kind == "pointer_chase"`) carry an
    # intrinsic `iter_distance=1` self-dependency across loop iterations regardless of credits.
    for acc in phase.memory_accesses:
        if _is_true_pointer_chase(acc) and phase.iterations > 1:
            has_loop_edge = any(
                e.iter_distance >= 1 and (e.src_id == acc.access_id or e.dst_id == acc.access_id)
                for e in effective_edges
            )
            if not has_loop_edge:
                effective_edges.append(
                    DependencyEdge(acc.access_id, acc.access_id, iter_distance=1, kind="data")
                )

    mem_id_set = {m.access_id for m in phase.memory_accesses}
    dag_mem_ids = {
        nid
        for e in effective_edges
        if e.kind in {"data", "barrier", "memory_wait", "reduction", "control", "buffer_reuse"}
        for nid in (e.src_id, e.dst_id)
        if nid in mem_id_set
    }

    # Direct non-indirect SIMT compute memory_wait edges (`mem -> compute`) reflect explicit wave-PC
    # load batch waits (`independent_load_groups`). Indirect/`indexed_lookup` accesses NEVER force
    # serial iteration locking or double-apply credit discounts on top of `memory.py`.
    inst_id_set = {g.group_id for g in phase.instructions}
    explicit_compute_mem_wait_ids = {
        e.src_id
        for e in effective_edges
        if e.kind == "memory_wait" and e.dst_id in inst_id_set
    }
    waited_mem_accesses = [
        m
        for m in phase.memory_accesses
        if m.access_id in explicit_compute_mem_wait_ids
        and not _is_true_pointer_chase(m)
        and m.address_dependency_kind == "independent"
        and not m.is_indirect
        and m.lane_address_pattern not in ("indirect_gather", "indirect_scatter")
    ]

    if "barrier_serial_iter_ns" in compute_est.resource_demands:
        barrier_serial_ns = float(compute_est.resource_demands["barrier_serial_iter_ns"])
    elif phase.barriers_per_iter > 0:
        b_waves = phase.barrier_waves if phase.barrier_waves is not None else cta_waves
        one_b_ns, b_eids = lookup_barrier_ns(b_waves, raw_hw)
        barrier_serial_ns = float(phase.barriers_per_iter) * one_b_ns
        eids.extend(b_eids)
    else:
        barrier_serial_ns = 0.0

    shfl_dep_depth = (
        phase.shuffle_dependency_depth
        if phase.shuffle_dependency_depth > 0
        else phase.shuffles_per_iter
    )
    if "shuffle_serial_iter_ns" in compute_est.resource_demands:
        shuffle_serial_ns = float(compute_est.resource_demands["shuffle_serial_iter_ns"])
    elif shfl_dep_depth > 0:
        s_width = phase.shuffle_width if phase.shuffle_width is not None else wave_width
        shuffle_serial_ns, s_eids = lookup_shuffle_ns(
            s_width,
            shfl_dep_depth,
            dependent=True,
            active_waves_per_cu=1,
            hw=raw_hw,
        )
        eids.extend(s_eids)
    else:
        shuffle_serial_ns = 0.0

    sync_serial_ns = barrier_serial_ns + shuffle_serial_ns
    eff_max_inflight = (
        max(1, int(max_inflight_iters))
        if max_inflight_iters is not None
        else _resolve_default_max_inflight_iters(phase, waited_mem_accesses, aliased_access_ids, raw_hw)
    )

    def _eval_dag_for_mem_est(m_est: ServiceEstimate) -> Tuple[Dict[str, float], float, float]:
        dep_map = compute_access_dependency_map(m_est)
        nodes_all: List[DAGNode] = list(compute_dag_nodes)
        for acc in phase.memory_accesses:
            m_lat, m_eids = _resolve_access_iter_dependency_ns(
                acc,
                m_est,
                dep_map,
                dag_mem_ids,
                phase.iterations,
                phase.recomputation_multiplier,
                raw_hw,
            )
            eids.extend(m_eids)
            # An issue group can hide the latency of another packet but cannot
            # skip the wait separating two batches. The byte ledger already
            # describes the whole iteration, so only the dependency path scales.
            if acc.load_packets_per_lane is not None and acc.access_id in explicit_compute_mem_wait_ids:
                m_lat *= math.ceil(acc.load_packets_per_lane / acc.independent_load_groups)
            nodes_all.append(
                DAGNode(
                    node_id=acc.access_id,
                    kind="memory",
                    first_iter_latency_ns=m_lat,
                    steady_iter_latency_ns=m_lat,
                    resource_demand_ns=0.0,
                    serial_stream_group=None,
                )
            )
        d_metrics = evaluate_repeated_dag(
            nodes_all,
            effective_edges,
            sync_serial_ns=sync_serial_ns,
            max_inflight_iters=eff_max_inflight,
        )
        ii_rec = float(d_metrics["ii_recurrence_ns"])
        stub_intra_ns = (
            float(compute_est.resource_demands.get("intra_iter_serial_ns", 0.0))
            if not phase.instructions
            else 0.0
        )
        first_dag = max(float(d_metrics["first_iter_ns"]), stub_intra_ns, ii_rec)
        return d_metrics, ii_rec, first_dag

    _, base_ii_recurrence_ns, base_first_iter_dag_ns = _eval_dag_for_mem_est(memory_est)

    # 3. Extract per-CTA per-iteration compute resource demand (`ns` on 1 CU)
    if "cta_iter_resource_ns" in compute_est.resource_demands:
        cta_iter_comp_ns = float(compute_est.resource_demands["cta_iter_resource_ns"])
    else:
        cta_iter_comp_ns = compute_est.time_ns / float(max(1, max_ctas_on_any_cu * phase.iterations))

    whole_compute_res_ns = float(max_ctas_on_any_cu) * float(phase.iterations) * cta_iter_comp_ns
    base_memory_res_ns = float(memory_est.resource_demands.get("resource_service_ns", memory_est.time_ns))
    per_cta_local_mem_iter_ns = float(memory_est.resource_demands.get("cta_iter_local_resource_ns", 0.0))

    total_drain_ns = (
        float(stage_info["fill_drain_overhead_ns"])
        if (stage_info is not None and phase.iterations > 1)
        else 0.0
    )

    # 4. Schedule cohort by cohort with equivalent interior cohort compression when `num_cohorts >= 3`
    cohort_details: List[Dict[str, Any]] = []
    compressed_cohort_slices: List[Dict[str, Any]] = []
    cohort_eval_cache: Dict[Tuple[int, int, int], Tuple[ServiceEstimate, float, float]] = {}
    has_cohort_estimator = callable(cohort_memory_estimator)
    accepts_start_kw, accepts_three_pos = (
        _inspect_cohort_estimator_signature(cohort_memory_estimator)
        if has_cohort_estimator and cohort_memory_estimator is not None
        else (False, False)
    )

    interior_invariant = False
    if num_cohorts >= 3:
        if not has_cohort_estimator:
            interior_invariant = True
        elif not (accepts_start_kw or accepts_three_pos):
            interior_invariant = True
        elif cohort_memory_estimator is not None:
            inv_checker = getattr(cohort_memory_estimator, "_check_shift_invariance_for_capacity", None)
            if callable(inv_checker):
                interior_invariant = bool(inv_checker(cohort_capacity))
            else:
                interior_invariant = bool(getattr(cohort_memory_estimator, "_is_interior_shift_invariant", False))

    total_phase_ns = 0.0
    total_dep_bound_ns = 0.0
    accumulated_cohort_mem_res_ns = 0.0
    accumulated_byte_demands: Dict[str, float] = {bk: 0.0 for bk in _COHORT_BYTE_DEMAND_KEYS}
    cohort_mem_paths_seen: List[str] = []

    def _record_mem_paths_from_est(est_obj: ServiceEstimate) -> None:
        if est_obj.alternatives and isinstance(est_obj.alternatives[0], Mapping):
            for p_name in est_obj.alternatives[0].get("selected_path_names") or ():
                s_name = str(p_name)
                if s_name and s_name not in cohort_mem_paths_seen:
                    cohort_mem_paths_seen.append(s_name)

    def _evaluate_cohort_slice(
        c_idx: int,
        c_start_cta: int,
        c_ctas: int,
        rep_count: int,
        slice_kind: str,
    ) -> Tuple[Optional[Dict[str, Any]], float, float, float, int]:
        nonlocal total_phase_ns, total_dep_bound_ns, accumulated_cohort_mem_res_ns

        if grid.placement_assumption == "contiguous_cu":
            c_active_cus = math.ceil(c_ctas / float(b_per_cu))
            b_c = min(b_per_cu, c_ctas)
        else:
            c_active_cus = min(c_ctas, cu_count)
            b_c = math.ceil(c_ctas / float(cu_count))

        k_c = b_c if phase.barriers_per_iter > 0 else (b_c * active_waves_per_cta)
        k_c = max(1, int(k_c))

        comp_iter_c = float(b_c) * cta_iter_comp_ns
        cohort_byte_slice: Dict[str, float] = {}
        rep_f = float(rep_count)

        if has_cohort_estimator and cohort_memory_estimator is not None:
            cache_key = (c_start_cta if (accepts_start_kw or accepts_three_pos) else 0, c_ctas, b_c)
            if cache_key not in cohort_eval_cache:
                c_grid = grid if c_ctas == grid.productive_ctas else replace(grid, productive_ctas=c_ctas)
                if accepts_start_kw:
                    c_mem_est = cohort_memory_estimator(c_grid, b_c, cohort_start_cta=c_start_cta)
                elif accepts_three_pos:
                    c_mem_est = cohort_memory_estimator(c_grid, b_c, c_start_cta)
                else:
                    c_mem_est = cohort_memory_estimator(c_grid, b_c)
                if c_mem_est is memory_est:
                    c_ii_rec = base_ii_recurrence_ns
                    c_first_dag = base_first_iter_dag_ns
                else:
                    eids.extend(c_mem_est.evidence_ids)
                    cov_list.append(c_mem_est.coverage_status)
                    _, c_ii_rec, c_first_dag = _eval_dag_for_mem_est(c_mem_est)
                cohort_eval_cache[cache_key] = (c_mem_est, c_ii_rec, c_first_dag)
            c_mem_est, ii_recurrence_c, first_iter_dag_c = cohort_eval_cache[cache_key]
            _record_mem_paths_from_est(c_mem_est)
            c_mem_total_ns = float(c_mem_est.resource_demands.get("resource_service_ns", c_mem_est.time_ns))
            c_local_iter_ns = float(c_mem_est.resource_demands.get("cta_iter_local_resource_ns", per_cta_local_mem_iter_ns))
            mem_iter_c = max(c_mem_total_ns / float(phase.iterations), float(b_c) * c_local_iter_ns)
            accumulated_cohort_mem_res_ns += rep_f * mem_iter_c * float(phase.iterations)
            mem_inc_overlap = c_mem_est.includes_compute_overlap
            c_rd = c_mem_est.resource_demands
            for bk in _COHORT_BYTE_DEMAND_KEYS:
                bv = float(c_rd.get(bk, 0.0))
                cohort_byte_slice[bk] = bv
                accumulated_byte_demands[bk] += rep_f * bv
        else:
            ii_recurrence_c = base_ii_recurrence_ns
            first_iter_dag_c = base_first_iter_dag_ns
            share_c = float(c_ctas) / float(productive_ctas)
            mem_iter_chip_c = (base_memory_res_ns * share_c) / float(phase.iterations)
            mem_iter_c = max(mem_iter_chip_c, float(b_c) * per_cta_local_mem_iter_ns)
            accumulated_cohort_mem_res_ns += rep_f * mem_iter_c * float(phase.iterations)
            mem_inc_overlap = memory_est.includes_compute_overlap
            _record_mem_paths_from_est(memory_est)
            base_rd = memory_est.resource_demands
            for bk in _COHORT_BYTE_DEMAND_KEYS:
                bv = float(base_rd.get(bk, 0.0)) * share_c
                cohort_byte_slice[bk] = bv
                accumulated_byte_demands[bk] += rep_f * bv

        if cohort_byte_slice.get("hbm_bytes", 0.0) == 0.0:
            hbm_sum_c = cohort_byte_slice.get("hbm_read_bytes", 0.0) + cohort_byte_slice.get("hbm_write_bytes", 0.0)
            if hbm_sum_c > 0.0:
                cohort_byte_slice["hbm_bytes"] = hbm_sum_c
                accumulated_byte_demands["hbm_bytes"] += rep_f * hbm_sum_c
        if cohort_byte_slice.get("l2_bytes", 0.0) == 0.0:
            l2_sum_c = cohort_byte_slice.get("l2_read_bytes", 0.0) + cohort_byte_slice.get("l2_write_bytes", 0.0)
            if l2_sum_c > 0.0:
                cohort_byte_slice["l2_bytes"] = l2_sum_c
                accumulated_byte_demands["l2_bytes"] += rep_f * l2_sum_c
        if cohort_byte_slice.get("shared_bytes", 0.0) == 0.0:
            sh_sum_c = cohort_byte_slice.get("shared_read_bytes", 0.0) + cohort_byte_slice.get("shared_write_bytes", 0.0)
            if sh_sum_c > 0.0:
                cohort_byte_slice["shared_bytes"] = sh_sum_c
                accumulated_byte_demands["shared_bytes"] += rep_f * sh_sum_c

        used_p34b_composite_staged = bool(
            (has_cohort_estimator and float(c_rd.get("p34b_composite_staged_envelope", 0.0)) > 0.0)
            or (not has_cohort_estimator and float(memory_est.resource_demands.get("p34b_composite_staged_envelope", 0.0)) > 0.0)
        )
        if mem_inc_overlap:
            combined_iter_res_c = mem_iter_c
        elif compute_est.includes_compute_overlap:
            combined_iter_res_c = comp_iter_c
        elif stage_info is not None and not used_p34b_composite_staged:
            chi_stage = float(stage_info["chi_stage"])
            combined_iter_res_c = max(comp_iter_c, mem_iter_c) + chi_stage * min(comp_iter_c, mem_iter_c)
        else:
            combined_iter_res_c = max(comp_iter_c, mem_iter_c)

        ii_res_per_ctx_ns = combined_iter_res_c / float(k_c)
        ii_eff_per_chain_ns = max(ii_res_per_ctx_ns * float(k_c), ii_recurrence_c)
        ii_agg_per_ctx_ns = ii_eff_per_chain_ns / float(k_c)

        t_first_c = max(combined_iter_res_c, first_iter_dag_c)
        t_drain_c = total_drain_ns / float(num_cohorts)
        t_steady_c = float(phase.iterations - 1) * float(k_c) * ii_agg_per_ctx_ns
        t_cohort_ns = t_first_c + t_steady_c + t_drain_c

        dep_cohort_ns = first_iter_dag_c + float(phase.iterations - 1) * ii_recurrence_c
        total_dep_bound_ns += rep_f * dep_cohort_ns
        total_phase_ns += rep_f * t_cohort_ns

        cu_util = float(c_active_cus) / float(cu_count)
        slot_fill = min(1.0, float(c_ctas) / float(cohort_capacity))
        compressed_cohort_slices.append(
            {
                "slice_kind": slice_kind,
                "start_cohort_index": c_idx,
                "repetition_count": rep_count,
                "start_cta": c_start_cta,
                "ctas_per_cohort": c_ctas,
                "active_cus": c_active_cus,
                "max_blocks_on_cu": b_c,
                "cu_utilization": cu_util,
                "slot_fill_fraction": slot_fill,
                "single_cohort_time_ns": t_cohort_ns,
                "total_slice_time_ns": rep_f * t_cohort_ns,
                "hbm_read_bytes": int(round(rep_f * cohort_byte_slice["hbm_read_bytes"])),
                "hbm_write_bytes": int(round(rep_f * cohort_byte_slice["hbm_write_bytes"])),
            }
        )

        detail_dict: Optional[Dict[str, Any]] = None
        if not numeric_only or c_idx == 0:
            detail_dict = {
                "cohort_index": c_idx,
                "start_cta": c_start_cta,
                "ctas": c_ctas,
                "active_cus": c_active_cus,
                "max_blocks_on_cu": b_c,
                "active_waves_device": c_ctas * cta_waves,
                "cu_utilization": cu_util,
                "slot_fill_fraction": slot_fill,
                "independent_contexts_per_cu": k_c,
                "compute_iter_resource_ns": comp_iter_c,
                "memory_iter_resource_ns": mem_iter_c,
                "ii_resource_ns": ii_res_per_ctx_ns,
                "ii_cohort_resource_ns": combined_iter_res_c,
                "ii_recurrence_ns": ii_recurrence_c,
                "ii_effective_per_chain_ns": ii_eff_per_chain_ns,
                "ii_aggregate_per_context_ns": ii_agg_per_ctx_ns,
                "first_iter_ns": t_first_c,
                "drain_ns": t_drain_c,
                "time_ns": t_cohort_ns,
                "hbm_read_bytes": _format_byte_total(cohort_byte_slice["hbm_read_bytes"]),
                "hbm_write_bytes": _format_byte_total(cohort_byte_slice["hbm_write_bytes"]),
                "l2_bytes": _format_byte_total(cohort_byte_slice["l2_bytes"]),
                "shared_bytes": _format_byte_total(cohort_byte_slice["shared_bytes"]),
                "useful_read_bytes": _format_byte_total(cohort_byte_slice["useful_read_bytes"]),
                "useful_write_bytes": _format_byte_total(cohort_byte_slice["useful_write_bytes"]),
                "transaction_read_bytes": _format_byte_total(cohort_byte_slice["transaction_read_bytes"]),
                "transaction_write_bytes": _format_byte_total(cohort_byte_slice["transaction_write_bytes"]),
            }
        return detail_dict, first_iter_dag_c, ii_recurrence_c, combined_iter_res_c, k_c

    c0_detail: Optional[Dict[str, Any]] = None
    last_first_iter_dag = base_first_iter_dag_ns

    if interior_invariant:
        # First cohort (index 0)
        d0, f0, _, _, _ = _evaluate_cohort_slice(0, 0, cohort_capacity, 1, "first")
        c0_detail = d0
        last_first_iter_dag = f0
        if not numeric_only and d0 is not None:
            cohort_details.append(d0)

        # Compressed interior cohorts (indices 1 .. num_cohorts - 2)
        interior_rep = num_cohorts - 2
        d_int, _, _, _, _ = _evaluate_cohort_slice(1, cohort_capacity, cohort_capacity, interior_rep, "interior")
        if not numeric_only and d_int is not None:
            cohort_details.append(d_int)
            for k_rep in range(2, num_cohorts - 1):
                cloned = dict(d_int)
                cloned["cohort_index"] = k_rep
                cloned["start_cta"] = k_rep * cohort_capacity
                cohort_details.append(cloned)

        # Tail cohort (index num_cohorts - 1)
        tail_start = (num_cohorts - 1) * cohort_capacity
        tail_ctas = productive_ctas - tail_start
        d_tail, _, _, _, _ = _evaluate_cohort_slice(num_cohorts - 1, tail_start, tail_ctas, 1, "tail")
        if not numeric_only and d_tail is not None:
            cohort_details.append(d_tail)
    else:
        remaining_ctas = productive_ctas
        next_start_cta = 0
        for c_idx in range(num_cohorts):
            c_start_cta = next_start_cta
            c_ctas = min(remaining_ctas, cohort_capacity)
            remaining_ctas -= c_ctas
            next_start_cta += c_ctas
            s_kind = (
                "single"
                if num_cohorts == 1
                else ("first" if c_idx == 0 else ("tail" if c_idx == num_cohorts - 1 else "interior"))
            )
            d_cur, f_cur, _, _, _ = _evaluate_cohort_slice(c_idx, c_start_cta, c_ctas, 1, s_kind)
            if c_idx == 0:
                c0_detail = d_cur
            last_first_iter_dag = f_cur
            if not numeric_only and d_cur is not None:
                cohort_details.append(d_cur)

    whole_memory_res_ns = accumulated_cohort_mem_res_ns if has_cohort_estimator else base_memory_res_ns
    merged_cov = _merge_coverage_statuses(cov_list)

    if merged_cov == "unsupported":
        dedup_eids = _dedupe_eids(eids) or ["unsupported.phase"]
        se_unsup = (
            None
            if numeric_only
            else ServiceEstimate(
                time_ns=0.0,
                byte_basis=memory_est.byte_basis,
                timing_scope="net_service",
                includes_launch=False,
                includes_transaction_loss=memory_est.includes_transaction_loss,
                includes_concurrency_loss=memory_est.includes_concurrency_loss,
                includes_compute_overlap=True,
                resource_demands={"unsupported": 1.0},
                evidence_ids=tuple(dedup_eids),
                coverage_status="unsupported",
            )
        )
        return {
            "phase_id": phase.phase_id,
            "time_ns": 0.0,
            "time_us": 0.0,
            "iterations": phase.iterations,
            "launched_ctas": grid.launched_ctas,
            "productive_ctas": productive_ctas,
            "active_cus": 0,
            "active_blocks_per_cu": b_per_cu,
            "active_waves_per_cta": active_waves_per_cta,
            "active_predicate_fraction": grid.active_predicate_fraction,
            "recomputation_multiplier": phase.recomputation_multiplier,
            "cohorts": 0,
            "cohort_details": [],
            "compressed_cohort_slices": [],
            "sync_scope": sync_scope,
            "independent_contexts_per_cu": 0,
            "resident_context_ceiling_per_cu": resident_context_ceiling,
            "ii_resource_ns": 0.0,
            "ii_cohort_resource_ns": 0.0,
            "ii_recurrence_ns": 0.0,
            "ii_effective_per_chain_ns": 0.0,
            "first_iter_ns": 0.0,
            "drain_ns": 0.0,
            "compute_resource_ns": 0.0,
            "memory_resource_ns": 0.0,
            "dependency_bound_ns": 0.0,
            "dominant_regime": "unsupported",
            "staging_mode_resolved": None,
            "memory_paths": [],
            **_zero_phase_byte_totals(),
            "service_estimate": se_unsup,
            "coverage_status": "unsupported",
            "evidence_ids": dedup_eids,
        }

    assert c0_detail is not None
    c0 = c0_detail
    c0_ii_rec = float(c0["ii_recurrence_ns"])
    c0_first_dag = last_first_iter_dag if num_cohorts == 1 else base_first_iter_dag_ns

    if total_dep_bound_ns >= max(whole_compute_res_ns, whole_memory_res_ns) and total_dep_bound_ns > 0.0:
        dominant_regime = "recurrence_latency"
    elif whole_memory_res_ns >= whole_compute_res_ns:
        dominant_regime = "memory_bandwidth"
    else:
        dominant_regime = "compute_throughput"

    formatted_byte_totals = {
        bk: _format_byte_total(accumulated_byte_demands[bk])
        for bk in _COHORT_BYTE_DEMAND_KEYS
    }
    dedup_eids = _dedupe_eids(eids) or ["profile.scheduler"]
    if numeric_only:
        scheduled_se = None
    else:
        scheduled_demands: Dict[str, float] = {
            "compute_resource_ns": whole_compute_res_ns,
            "memory_resource_ns": whole_memory_res_ns,
            "dependency_bound_ns": total_dep_bound_ns,
            "ii_recurrence_ns": c0_ii_rec,
            "ii_cohort_resource_ns": float(c0["ii_cohort_resource_ns"]),
        }
        for bk in _COHORT_BYTE_DEMAND_KEYS:
            scheduled_demands[bk] = float(accumulated_byte_demands[bk])

        scheduled_se = ServiceEstimate(
            time_ns=total_phase_ns,
            byte_basis=memory_est.byte_basis,
            timing_scope="net_service",
            includes_launch=False,
            includes_transaction_loss=memory_est.includes_transaction_loss,
            includes_concurrency_loss=True,
            includes_compute_overlap=True,
            resource_demands=scheduled_demands,
            evidence_ids=tuple(dedup_eids),
            coverage_status=merged_cov,
        )

    return {
        "phase_id": phase.phase_id,
        "time_ns": total_phase_ns,
        "time_us": total_phase_ns / 1000.0,
        "iterations": phase.iterations,
        "launched_ctas": grid.launched_ctas,
        "productive_ctas": productive_ctas,
        "active_cus": active_cus,
        "active_blocks_per_cu": b_per_cu,
        "active_waves_per_cta": active_waves_per_cta,
        "active_predicate_fraction": grid.active_predicate_fraction,
        "recomputation_multiplier": phase.recomputation_multiplier,
        "cohorts": num_cohorts,
        "cohort_details": cohort_details,
        "compressed_cohort_slices": compressed_cohort_slices,
        "sync_scope": sync_scope,
        "independent_contexts_per_cu": int(c0["independent_contexts_per_cu"]),
        "resident_context_ceiling_per_cu": resident_context_ceiling,
        "ii_resource_ns": float(c0["ii_resource_ns"]),
        "ii_cohort_resource_ns": float(c0["ii_cohort_resource_ns"]),
        "ii_recurrence_ns": c0_ii_rec,
        "ii_effective_per_chain_ns": float(c0["ii_effective_per_chain_ns"]),
        "first_iter_ns": c0_first_dag,
        "drain_ns": total_drain_ns,
        "compute_resource_ns": whole_compute_res_ns,
        "memory_resource_ns": whole_memory_res_ns,
        "dependency_bound_ns": total_dep_bound_ns,
        "dominant_regime": dominant_regime,
        "staging_mode_resolved": stage_info,
        "memory_paths": cohort_mem_paths_seen,
        **formatted_byte_totals,
        "service_estimate": scheduled_se,
        "coverage_status": merged_cov,
        "evidence_ids": dedup_eids,
    }


def _extract_launch_floors_ns(
    hw: Union[HardwareProfile, CompiledProfile],
    *,
    require_isolated: bool = False,
) -> Tuple[float, float, List[str]]:
    comp = ensure_compiled_profile(hw)
    if comp.batched64_device_us is None:
        raw_hw = comp.hw
        lf_ev = raw_hw.core.get("launch_floor")
        if lf_ev is None or not isinstance(lf_ev.value, Mapping):
            raise ValueError("HardwareProfile.core missing valid 'launch_floor' mapping")
        raise ValueError("HardwareProfile.core['launch_floor'] missing explicit device-event stream launch floor")
    if comp.isolated_device_us is None:
        if require_isolated:
            raise ValueError(
                "HardwareProfile.core['launch_floor'] missing explicit device-event isolated launch floor"
            )
        return (
            comp.batched64_device_us * 1000.0,
            comp.batched64_device_us * 1000.0,
            list(comp.launch_floor_evidence_ids),
        )
    return (
        comp.batched64_device_us * 1000.0,
        comp.isolated_device_us * 1000.0,
        list(comp.launch_floor_evidence_ids),
    )


def _lookup_grid_dispatch_ns(
    launched_ctas: int,
    threads_per_cta: int,
    hw: Union[HardwareProfile, CompiledProfile],
    a_stream_ns: float,
) -> Tuple[float, List[str]]:
    comp = ensure_compiled_profile(hw)
    gd_comp = comp.grid_dispatch_curve
    if not bool(gd_comp.get("present")):
        return a_stream_ns, []
    eids = list(gd_comp.get("evidence_ids") or ())
    if not bool(gd_comp.get("has_points")):
        return a_stream_ns, eids

    memo_key = (int(launched_ctas), int(threads_per_cta))
    cached_ns = comp.memo.get(comp.memo.grid_dispatch, memo_key)
    if cached_ns is not None:
        return float(cached_ns), eids

    by_threads: Sequence[Tuple[float, Tuple[Tuple[float, float], ...]]] = gd_comp["by_threads"]
    bt_pts: List[Tuple[float, float]] = []
    q_grid = float(launched_ctas)
    for bt, merged_gc_pts in by_threads:
        d_at_bt, _ = _interp_premerged_1d(
            merged_gc_pts,
            q_grid,
            allow_linear_upper_tail=True,
        )
        bt_pts.append((bt, d_at_bt))

    d_grid_ns, _ = _interp_premerged_1d(
        bt_pts,
        float(threads_per_cta),
        allow_linear_upper_tail=True,
    )
    res_ns = max(0.0, d_grid_ns)
    comp.memo.put(comp.memo.grid_dispatch, memo_key, res_ns)
    return res_ns, eids


def estimate_kernel_launch_and_dispatch_ns(
    grid: GridPlan,
    net_body_ns: float,
    timing_mode: str,
    hw: Union[HardwareProfile, CompiledProfile],
    body_includes_launch: bool = False,
) -> Tuple[float, float, List[str]]:
    """Evaluate anti-double-counting kernel stream launch + grid dispatch time (`ns`)."""
    if timing_mode not in SUPPORTED_TIMING_MODES:
        raise ValueError(f"timing_mode must be in {SUPPORTED_TIMING_MODES}, got {timing_mode!r}")
    if not _is_finite_nonneg(net_body_ns):
        raise ValueError(f"net_body_ns must be finite and >= 0, got {net_body_ns!r}")
    if not isinstance(body_includes_launch, bool):
        raise TypeError("body_includes_launch must be bool")

    comp = ensure_compiled_profile(hw)
    body_val = float(net_body_ns)
    if timing_mode == "pure_kernel" and comp.batched64_device_us is None:
        gd_comp = comp.grid_dispatch_curve
        if not bool(gd_comp.get("has_points")):
            return max(0.0, body_val), 0.0, list(comp.launch_floor_evidence_ids)
    a_stream_ns, a_isolated_ns, lf_eids = _extract_launch_floors_ns(
        comp,
        require_isolated=(timing_mode == "standalone_event"),
    )
    d_grid_ns, gd_eids = _lookup_grid_dispatch_ns(
        grid.launched_ctas,
        grid.threads_per_cta,
        comp,
        a_stream_ns,
    )

    if not body_includes_launch:
        kernel_stream_ns = a_stream_ns + max(d_grid_ns - a_stream_ns, body_val)
    else:
        kernel_stream_ns = max(body_val, d_grid_ns, a_stream_ns)

    if timing_mode == "pure_kernel":
        kernel_stream_ns = max(0.0, d_grid_ns - a_stream_ns, body_val) if not body_includes_launch else max(0.0, body_val - a_stream_ns)

    standalone_addon_ns = (
        max(0.0, a_isolated_ns - a_stream_ns) if timing_mode == "standalone_event" else 0.0
    )
    return kernel_stream_ns, standalone_addon_ns, _dedupe_eids(lf_eids + gd_eids)


def _zero_memory_estimate() -> ServiceEstimate:
    return ServiceEstimate(
        time_ns=0.0,
        byte_basis="none",
        timing_scope="net_service",
        includes_launch=False,
        includes_transaction_loss=False,
        includes_concurrency_loss=False,
        includes_compute_overlap=False,
        resource_demands={},
        evidence_ids=("empty.memory",),
        coverage_status="covered",
    )


def _resolve_kernel_phases(
    kp: KernelPlan,
    k_est: Mapping[str, Any],
    hw: Union[HardwareProfile, CompiledProfile],
    *,
    numeric_only: bool = False,
) -> Tuple[List[Dict[str, Any]], float, bool, int, List[str], str]:
    """Resolve or schedule all phases of a `KernelPlan` from flexible pre-computed inputs or callbacks."""
    comp = ensure_compiled_profile(hw)
    raw_hw = comp.hw
    residency_cb: Optional[Callable[[KernelPlan, HardwareProfile], int]] = k_est.get("residency_fn")
    if "active_blocks_per_cu" in k_est and k_est["active_blocks_per_cu"] is not None:
        b_per_cu = int(k_est["active_blocks_per_cu"])
    elif callable(residency_cb):
        b_per_cu = int(residency_cb(kp, raw_hw))
    else:
        b_per_cu = kp.grid.residency_limit if kp.grid.residency_limit is not None else 1
    b_per_cu = max(1, b_per_cu)

    if "phase_schedules" in k_est and k_est["phase_schedules"] is not None:
        scheds = list(k_est["phase_schedules"]) if numeric_only else [dict(ps) for ps in k_est["phase_schedules"]]
        net_ns = sum(float(ps["time_ns"]) for ps in scheds)
        inc_launch = bool(k_est.get("body_includes_launch", False))
        eids: List[str] = list(k_est.get("evidence_ids") or ())
        covs: List[str] = []
        for ps in scheds:
            eids.extend(ps.get("evidence_ids") or ())
            covs.append(str(ps.get("coverage_status", "covered")))
            se = ps.get("service_estimate")
            if isinstance(se, ServiceEstimate) and se.includes_launch:
                if inc_launch:
                    se.assert_can_add_launch()
                inc_launch = True
        return scheds, net_ns, inc_launch, b_per_cu, _dedupe_eids(eids), _merge_coverage_statuses(covs)

    all_phases = kp.all_phases
    raw_phases = k_est.get("phases", k_est.get("phase_estimates"))

    if not all_phases and not raw_phases:
        net_ns = float(k_est.get("net_body_ns", 0.0))
        inc_launch = bool(k_est.get("body_includes_launch", False))
        eids = _dedupe_eids(k_est.get("evidence_ids") or ())
        cov = str(k_est.get("coverage_status", "covered"))
        return [], net_ns, inc_launch, b_per_cu, eids, cov

    if "net_body_ns" in k_est and raw_phases is None:
        net_ns = float(k_est["net_body_ns"])
        inc_launch = bool(k_est.get("body_includes_launch", False))
        eids = _dedupe_eids(k_est.get("evidence_ids") or ())
        cov = str(k_est.get("coverage_status", "covered"))
        return [], net_ns, inc_launch, b_per_cu, eids, cov

    compute_cb: Optional[Callable[[LoopPhase, GridPlan, int, HardwareProfile], ServiceEstimate]] = k_est.get(
        "compute_fn"
    )
    memory_cb: Optional[Callable[[LoopPhase, GridPlan, int, HardwareProfile], ServiceEstimate]] = k_est.get(
        "memory_fn"
    )

    phase_lookup_by_id: Dict[str, Mapping[str, Any]] = {}
    phase_list: List[Mapping[str, Any]] = []
    if isinstance(raw_phases, Mapping):
        for pid, pval in raw_phases.items():
            if isinstance(pval, Mapping):
                phase_lookup_by_id[str(pid)] = pval
    elif isinstance(raw_phases, Sequence):
        for item in raw_phases:
            if isinstance(item, Mapping):
                phase_list.append(item)
                if "phase_id" in item:
                    phase_lookup_by_id[str(item["phase_id"])] = item

    if phase_list and all_phases and len(phase_list) != len(all_phases) and not phase_lookup_by_id:
        raise ValueError(
            f"Kernel {kp.kernel_id!r} has {len(all_phases)} phases, but got {len(phase_list)} phase estimates"
        )

    scheds = []
    inc_launch = bool(k_est.get("body_includes_launch", False))
    launch_inclusive_count = 1 if inc_launch else 0

    for idx, ph in enumerate(all_phases):
        p_spec: Mapping[str, Any] = {}
        if ph.phase_id in phase_lookup_by_id:
            p_spec = phase_lookup_by_id[ph.phase_id]
        elif idx < len(phase_list):
            p_spec = phase_list[idx]

        if "time_ns" in p_spec and "compute_est" not in p_spec and "memory_est" not in p_spec:
            scheds.append(dict(p_spec))
            continue

        ph_b = int(p_spec.get("active_blocks_per_cu", b_per_cu))
        comp_est = p_spec.get("compute_est")
        if comp_est is None:
            if callable(compute_cb):
                comp_est = compute_cb(ph, kp.grid, ph_b, raw_hw)
            else:
                comp_est = estimate_phase_compute_service(ph, kp.grid, ph_b, raw_hw)
        elif isinstance(comp_est, Mapping):
            comp_est = ServiceEstimate.from_dict(comp_est)

        cohort_cb: Optional[Callable[[GridPlan, int], ServiceEstimate]] = p_spec.get("cohort_memory_estimator")
        mem_est = p_spec.get("memory_est")
        if mem_est is None:
            if callable(memory_cb):
                mem_est = memory_cb(ph, kp.grid, ph_b, raw_hw)
                if cohort_cb is None:
                    cohort_cb = lambda c_grid, c_b, _ph=ph, _mcb=memory_cb: _mcb(_ph, c_grid, c_b, raw_hw)
            else:
                mem_est = _zero_memory_estimate()
        elif isinstance(mem_est, Mapping):
            mem_est = ServiceEstimate.from_dict(mem_est)

        if comp_est.includes_launch or mem_est.includes_launch:
            launch_inclusive_count += 1
            if launch_inclusive_count > 1 or len(all_phases) > 1:
                if comp_est.includes_launch:
                    comp_est.assert_can_add_launch()
                if mem_est.includes_launch:
                    mem_est.assert_can_add_launch()
            inc_launch = True

        ps = schedule_loop_phase(
            ph,
            comp_est,
            mem_est,
            kp.grid,
            ph_b,
            comp,
            cohort_memory_estimator=cohort_cb,
            numeric_only=numeric_only,
        )
        scheds.append(ps)

    net_ns = sum(float(ps["time_ns"]) for ps in scheds)
    eids = list(k_est.get("evidence_ids") or ())
    covs = []
    for ps in scheds:
        eids.extend(ps.get("evidence_ids") or ())
        covs.append(str(ps.get("coverage_status", "covered")))
    return scheds, net_ns, inc_launch, b_per_cu, _dedupe_eids(eids), _merge_coverage_statuses(covs)


def schedule_program_plan(
    program: ProgramPlan,
    kernel_phase_estimates: Sequence[Mapping[str, Any]],
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    *,
    numeric_only: bool = False,
) -> Dict[str, Any]:
    """Schedule an ordered single-kernel or multi-kernel `ProgramPlan`."""
    if len(kernel_phase_estimates) != len(program.kernels):
        raise ValueError(
            f"kernel_phase_estimates length ({len(kernel_phase_estimates)}) must match "
            f"program.num_kernels ({program.num_kernels})"
        )

    comp = ensure_compiled_profile(hw)
    wave_width = _require_wave_width(comp)
    cu_count = _require_cu_count(comp)
    kernel_schedules: List[Dict[str, Any]] = []
    all_eids: List[str] = []
    all_covs: List[str] = []

    total_net_body_ns = 0.0
    total_stream_ns = 0.0
    total_comp_res_ns = 0.0
    total_mem_res_ns = 0.0
    total_dep_bound_ns = 0.0
    peak_blocks_cu = 0
    peak_waves_cu = 0
    program_standalone_addon_ns = 0.0

    for k_idx, (kp, k_est) in enumerate(zip(program.kernels, kernel_phase_estimates)):
        phase_scheds, k_net_ns, body_inc_launch, b_per_cu, k_eids, k_cov = _resolve_kernel_phases(
            kp,
            k_est,
            comp,
            numeric_only=numeric_only,
        )
        all_covs.append(k_cov)
        all_eids.extend(k_eids)

        if k_cov == "unsupported":
            k_pure_ns = 0.0
            k_stream_ns = 0.0
            k_addon_ns = 0.0
            launch_eids: List[str] = []
        else:
            k_pure_ns, _, _ = estimate_kernel_launch_and_dispatch_ns(
                kp.grid,
                k_net_ns,
                "pure_kernel",
                comp,
                body_includes_launch=body_inc_launch,
            )
            k_stream_ns, k_addon_ns, launch_eids = estimate_kernel_launch_and_dispatch_ns(
                kp.grid,
                k_net_ns,
                ctx.timing_mode,
                comp,
                body_includes_launch=body_inc_launch,
            )
            all_eids.extend(launch_eids)

        if k_idx == 0:
            program_standalone_addon_ns = k_addon_ns
        else:
            program_standalone_addon_ns = max(program_standalone_addon_ns, k_addon_ns)

        k_comp_ns = sum(float(ps.get("compute_resource_ns", 0.0)) for ps in phase_scheds)
        k_mem_ns = sum(float(ps.get("memory_resource_ns", 0.0)) for ps in phase_scheds)
        k_dep_ns = sum(float(ps.get("dependency_bound_ns", 0.0)) for ps in phase_scheds)

        cta_waves = max(1, math.ceil(kp.grid.threads_per_cta / float(wave_width)))
        if kp.grid.productive_ctas > 0:
            achieved_b = min(b_per_cu, math.ceil(kp.grid.productive_ctas / float(cu_count)))
        else:
            achieved_b = 0
        peak_blocks_cu = max(peak_blocks_cu, achieved_b)
        peak_waves_cu = max(peak_waves_cu, achieved_b * cta_waves)

        k_launch_ovh_ns = max(0.0, k_stream_ns - k_net_ns)
        total_net_body_ns += k_net_ns
        total_stream_ns += k_stream_ns
        total_comp_res_ns += k_comp_ns
        total_mem_res_ns += k_mem_ns
        total_dep_bound_ns += k_dep_ns

        kernel_schedules.append(
            {
                "kernel_id": kp.kernel_id,
                "role": kp.role,
                "timing_mode": ctx.timing_mode,
                "launched_ctas": kp.grid.launched_ctas,
                "productive_ctas": kp.grid.productive_ctas,
                "threads_per_cta": kp.grid.threads_per_cta,
                "active_blocks_per_cu": b_per_cu,
                "achieved_peak_blocks_per_cu": achieved_b,
                "body_includes_launch": body_inc_launch,
                "net_body_ns": k_net_ns,
                "net_body_us": k_net_ns / 1000.0,
                "kernel_pure_ns": k_pure_ns,
                "kernel_pure_us": k_pure_ns / 1000.0,
                "kernel_stream_ns": k_stream_ns,
                "kernel_stream_us": k_stream_ns / 1000.0,
                "launch_and_dispatch_overhead_ns": k_launch_ovh_ns,
                "standalone_boundary_addon_ns": k_addon_ns,
                "compute_resource_ns": k_comp_ns,
                "memory_resource_ns": k_mem_ns,
                "dependency_bound_ns": k_dep_ns,
                "phases": phase_scheds,
                "coverage_status": k_cov,
                "evidence_ids": [] if numeric_only else _dedupe_eids(k_eids + launch_eids),
            }
        )

    final_cov = _merge_coverage_statuses(all_covs)
    if final_cov == "unsupported":
        standalone_addon_ns = 0.0
        total_stream_ns = 0.0
        total_net_body_ns = 0.0
    else:
        standalone_addon_ns = program_standalone_addon_ns if ctx.timing_mode == "standalone_event" else 0.0

    total_time_ns = total_stream_ns + standalone_addon_ns
    launch_and_dispatch_overhead_ns = max(0.0, total_stream_ns - total_net_body_ns)
    boundary_overhead_ns = launch_and_dispatch_overhead_ns + standalone_addon_ns

    if final_cov == "unsupported":
        dominant_bottleneck = "unsupported"
    elif boundary_overhead_ns > total_net_body_ns:
        dominant_bottleneck = "launch_dispatch"
    elif total_dep_bound_ns >= max(total_comp_res_ns, total_mem_res_ns) and total_dep_bound_ns > 0.0:
        dominant_bottleneck = "recurrence_latency"
    elif total_mem_res_ns >= total_comp_res_ns:
        dominant_bottleneck = "memory_bandwidth"
    else:
        dominant_bottleneck = "compute_throughput"

    return {
        "plan_id": program.plan_id,
        "operator_id": program.operator_id,
        "strategy_family": program.strategy_family,
        "timing_mode": ctx.timing_mode,
        "kernel_launches": program.num_kernels,
        "total_launched_ctas": program.total_launched_ctas,
        "total_productive_ctas": program.total_productive_ctas,
        "total_time_ns": total_time_ns,
        "total_time_us": total_time_ns / 1000.0,
        "stream_time_ns": total_stream_ns,
        "stream_time_us": total_stream_ns / 1000.0,
        "device_body_ns": total_net_body_ns,
        "device_body_us": total_net_body_ns / 1000.0,
        "launch_and_dispatch_overhead_ns": launch_and_dispatch_overhead_ns,
        "standalone_boundary_addon_ns": standalone_addon_ns,
        "boundary_overhead_ns": boundary_overhead_ns,
        "boundary_overhead_us": boundary_overhead_ns / 1000.0,
        "compute_resource_ns": total_comp_res_ns,
        "memory_resource_ns": total_mem_res_ns,
        "dependency_bound_ns": total_dep_bound_ns,
        "peak_active_blocks_per_cu": peak_blocks_cu,
        "peak_active_waves_per_cu": peak_waves_cu,
        "dominant_bottleneck": dominant_bottleneck,
        "kernels": kernel_schedules,
        "coverage_status": final_cov,
        "evidence_ids": _dedupe_eids(all_eids),
    }


def _stoichiometric_p30_ref_bw_gbps(
    r_bytes: int,
    w_bytes: int,
    ref_rates: Mapping[str, float],
) -> Optional[float]:
    if not ref_rates:
        return None
    bw_r = float(ref_rates.get("read") or max(ref_rates.values()))
    bw_w = float(ref_rates.get("write") or bw_r)
    bw_copy = float(ref_rates.get("copy") or min(bw_r, bw_w))
    if bw_r <= 0.0:
        return None
    if r_bytes > 0 and w_bytes == 0:
        return bw_r
    if w_bytes > 0 and r_bytes == 0:
        return bw_w if bw_w > 0.0 else bw_r
    if r_bytes > 0 and w_bytes > 0:
        paired = float(min(r_bytes, w_bytes))
        excess_r = float(max(0, r_bytes - w_bytes))
        excess_w = float(max(0, w_bytes - r_bytes))
        eff_w = bw_w if bw_w > 0.0 else bw_r
        eff_c = bw_copy if bw_copy > 0.0 else min(bw_r, eff_w)
        t_stoich = (2.0 * paired) / eff_c + excess_r / bw_r + excess_w / eff_w
        t_sep = max(float(r_bytes) / bw_r, float(w_bytes) / eff_w)
        t_ref = max(t_stoich, t_sep)
        return (float(r_bytes + w_bytes) / t_ref) if t_ref > 0.0 else eff_c
    return bw_r


def build_phase_resource_vectors(
    kernel_schedules: Sequence[Mapping[str, Any]],
    hw: Union[HardwareProfile, CompiledProfile],
    device_id: Any = "gpu:0",
) -> Tuple[PhaseResourceVector, ...]:
    """Build Stage-2 `PhaseResourceVector` slices (first / compressed-interior / tail) across scheduled kernels."""
    comp = ensure_compiled_profile(hw)
    cu_count = max(1, comp.cu_count)
    sb_info = comp.stream_bandwidth
    ref_rates: Mapping[str, float] = (
        sb_info.get("ref_gbps", {})
        if (isinstance(sb_info, Mapping) and bool(sb_info.get("supported")))
        else {}
    )

    zero_comm = CommOccupancy(
        copy_engine_frac=0.0,
        compute_comm_cu_frac=0.0,
        nic_egress_frac=0.0,
        nic_ingress_frac=0.0,
    )
    dom_ids = (f"{device_id}:cu", f"{device_id}:hbm")

    vectors: List[PhaseResourceVector] = []
    cursor_us = 0.0
    prev_kernel_end_us = 0.0

    for ks in kernel_schedules:
        k_id = str(ks.get("kernel_id", "kernel"))
        k_b_cu = max(1, int(ks.get("active_blocks_per_cu", 1)))
        k_prod_ctas = max(0, int(ks.get("productive_ctas", 0)))
        k_cohort_cap = max(1, cu_count * k_b_cu)
        k_start_us = max(cursor_us, prev_kernel_end_us)
        cursor_us = k_start_us

        for ps in ks.get("phases") or ():
            p_id = str(ps.get("phase_id", "phase"))
            slices = ps.get("compressed_cohort_slices")
            if slices:
                for sl in slices:
                    dur_us = max(0.0, float(sl.get("total_slice_time_ns", 0.0)) / 1000.0)
                    occ_cus = max(0, min(cu_count, int(sl.get("active_cus", 0))))
                    cu_frac = min(1.0, max(0.0, float(occ_cus) / float(cu_count)))
                    slot_frac = min(1.0, max(0.0, float(sl.get("slot_fill_fraction", 0.0))))
                    r_b = max(0, int(round(float(sl.get("hbm_read_bytes", 0)))))
                    w_b = max(0, int(round(float(sl.get("hbm_write_bytes", 0)))))
                    rep = max(1, int(sl.get("repetition_count", 1)))

                    if dur_us > 0.0:
                        bw_r_obs = float(r_b) / (1000.0 * dur_us)
                        bw_w_obs = float(w_b) / (1000.0 * dur_us)
                    else:
                        bw_r_obs = 0.0
                        bw_w_obs = 0.0

                    ref_bw = _stoichiometric_p30_ref_bw_gbps(r_b, w_b, ref_rates)
                    hbm_frac = ((bw_r_obs + bw_w_obs) / ref_bw) if (ref_bw is not None and ref_bw > 0.0) else None

                    vectors.append(
                        PhaseResourceVector(
                            kernel_id=k_id,
                            phase_id=p_id,
                            device_id=device_id,
                            start_us=cursor_us,
                            duration_us=dur_us,
                            occupied_cus=occ_cus,
                            active_cu_fraction=cu_frac,
                            resident_slot_fraction=slot_frac,
                            hbm_read_bytes=r_b,
                            hbm_write_bytes=w_b,
                            hbm_read_bw_GBps=bw_r_obs,
                            hbm_write_bw_GBps=bw_w_obs,
                            hbm_bw_fraction=hbm_frac,
                            comm_engine_occupancy=zero_comm,
                            resource_domain_ids=dom_ids,
                            repetition_count=rep,
                        )
                    )
                    cursor_us += dur_us
            else:
                dur_us = max(
                    0.0,
                    float(ps["time_us"])
                    if "time_us" in ps
                    else float(ps.get("time_ns", 0.0)) / 1000.0,
                )
                raw_cus = ps.get("active_cus")
                occ_cus = (
                    max(0, min(cu_count, int(raw_cus)))
                    if raw_cus is not None
                    else min(cu_count, k_prod_ctas)
                )
                cu_frac = min(1.0, max(0.0, float(occ_cus) / float(cu_count)))
                slot_frac = min(1.0, max(0.0, float(min(k_prod_ctas, k_cohort_cap)) / float(k_cohort_cap)))
                r_b = max(0, int(round(float(ps.get("hbm_read_bytes", 0)))))
                w_b = max(0, int(round(float(ps.get("hbm_write_bytes", 0)))))

                if dur_us > 0.0:
                    bw_r_obs = float(r_b) / (1000.0 * dur_us)
                    bw_w_obs = float(w_b) / (1000.0 * dur_us)
                else:
                    bw_r_obs = 0.0
                    bw_w_obs = 0.0

                ref_bw = _stoichiometric_p30_ref_bw_gbps(r_b, w_b, ref_rates)
                hbm_frac = ((bw_r_obs + bw_w_obs) / ref_bw) if (ref_bw is not None and ref_bw > 0.0) else None

                vectors.append(
                    PhaseResourceVector(
                        kernel_id=k_id,
                        phase_id=p_id,
                        device_id=device_id,
                        start_us=cursor_us,
                        duration_us=dur_us,
                        occupied_cus=occ_cus,
                        active_cu_fraction=cu_frac,
                        resident_slot_fraction=slot_frac,
                        hbm_read_bytes=r_b,
                        hbm_write_bytes=w_b,
                        hbm_read_bw_GBps=bw_r_obs,
                        hbm_write_bw_GBps=bw_w_obs,
                        hbm_bw_fraction=hbm_frac,
                        comm_engine_occupancy=zero_comm,
                        resource_domain_ids=dom_ids,
                        repetition_count=1,
                    )
                )
                cursor_us += dur_us

        if "kernel_pure_us" in ks and ks["kernel_pure_us"] is not None:
            k_pure_us = max(0.0, float(ks["kernel_pure_us"]))
        elif "kernel_pure_ns" in ks and ks["kernel_pure_ns"] is not None:
            k_pure_us = max(0.0, float(ks["kernel_pure_ns"]) / 1000.0)
        else:
            k_net_us = max(0.0, float(ks.get("net_body_us", float(ks.get("net_body_ns", 0.0)) / 1000.0)))
            k_stream_us = max(0.0, float(ks.get("kernel_stream_us", float(ks.get("kernel_stream_ns", 0.0)) / 1000.0)))
            if str(ks.get("timing_mode", "")) == "pure_kernel":
                k_pure_us = max(k_net_us, k_stream_us)
            else:
                batched_us = float(comp.batched64_device_us) if comp.batched64_device_us is not None else 0.0
                k_pure_us = max(k_net_us, max(0.0, k_stream_us - batched_us))

        k_end_us = max(cursor_us, k_start_us + k_pure_us)
        cursor_us = k_end_us
        prev_kernel_end_us = k_end_us

    # Verify non-overlapping serial kernel timeline invariant: end(K_i) <= start(K_{i+1})
    for idx_v in range(1, len(vectors)):
        if vectors[idx_v].start_us < vectors[idx_v - 1].end_us - 1e-12:
            raise AssertionError(
                f"Timeline overlap between {vectors[idx_v - 1].kernel_id}:{vectors[idx_v - 1].phase_id} "
                f"(end={vectors[idx_v - 1].end_us}) and {vectors[idx_v].kernel_id}:{vectors[idx_v].phase_id} "
                f"(start={vectors[idx_v].start_us})"
            )

    return tuple(vectors)
