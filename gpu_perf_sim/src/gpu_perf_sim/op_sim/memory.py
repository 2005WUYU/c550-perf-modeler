"""Memory hierarchy traffic, cache residency, locality dispersion, and service-time models."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from gpu_perf_sim.op_sim.plans import AccessRelation, GridPlan, MemoryAccess, ProgramPlan, ServiceEstimate, TaskMapping
from gpu_perf_sim.op_sim.profile import (
    CompiledP33Surface,
    CompiledProfile,
    CurvePayload,
    EvidenceValue,
    HardwareProfile,
    ensure_compiled_profile,
)
from gpu_perf_sim.op_sim.residency import ResidencyResult
from gpu_perf_sim.op_sim.specs import ExecutionContext, L2CacheInterface, L2ResidentRegion, OperatorSpec

P33_SUPPORTED_FEATURE_VERSION: str = "p33_multiscale_local_linear_ridge_v1_1"

PATH_A_BIT: int = 1
PATH_B_BIT: int = 2
PATH_C_BIT: int = 4
PATH_D_BIT: int = 8

_OFFSET_POLICY_RE = re.compile(r"(?:align|offset|delta)[_=:](\d+)b?", re.IGNORECASE)

_WARM_CACHE_PROTOCOLS: Tuple[str, ...] = (
    "warm_single",
    "warm",
    "warm_cache",
    "l2_resident",
)

_COLD_CACHE_PROTOCOLS: Tuple[str, ...] = (
    "rotate_all",
    "rotating",
    "cold",
    "cold_ring",
    "cold_uncached",
)

_BYPASS_CACHE_POLICY_TOKENS: FrozenSet[str] = frozenset(
    {
        "bypass",
        "streaming",
        "uncached",
        "nocache",
        "cs",
        "cg",
    }
)


_WRITE_BACK_POLICY_TOKENS: FrozenSet[str] = frozenset(
    {
        "write_back",
        "writeback",
        "wb",
    }
)

_WRITE_THROUGH_POLICY_TOKENS: FrozenSet[str] = frozenset(
    {
        "write_through",
        "writethrough",
        "wt",
    }
)


def _align_up_sector_bytes(logical_bytes: int, sector_bytes: int) -> int:
    """Round positive logical bytes up to an integer multiple of `sector_bytes`."""
    lb = int(logical_bytes)
    if lb <= 0:
        return 0
    sb = max(1, int(sector_bytes))
    return ((lb + sb - 1) // sb) * sb


def _classify_write_policy(cache_policy: Optional[str]) -> str:
    """Classify store cache policy into `'bypass'`, `'write_through'`, `'write_back'`, or `'default'`."""
    if not cache_policy or cache_policy == "default":
        return "default"
    pol = cache_policy.strip().lower()
    if not pol or pol == "default":
        return "default"
    if pol in _BYPASS_CACHE_POLICY_TOKENS:
        return "bypass"
    if pol in _WRITE_THROUGH_POLICY_TOKENS:
        return "write_through"
    if pol in _WRITE_BACK_POLICY_TOKENS:
        return "write_back"
    tokens = [tok for tok in re.split(r"[^a-z0-9_]+", pol) if tok]
    if any(tok in _BYPASS_CACHE_POLICY_TOKENS for tok in tokens):
        return "bypass"
    if any(tok in _WRITE_THROUGH_POLICY_TOKENS for tok in tokens):
        return "write_through"
    if any(tok in _WRITE_BACK_POLICY_TOKENS for tok in tokens):
        return "write_back"
    return "default"


def _symmetric_proportional_allocation(
    capacities: Mapping[Any, int],
    target_total: int,
) -> Dict[Any, int]:
    """Allocate `target_total` bytes proportionally without any alphabetical key tie-breaking."""
    cap = max(0, int(target_total))
    pos_items = {k: int(v) for k, v in capacities.items() if int(v) > 0}
    total_in = sum(pos_items.values())
    if not pos_items or cap <= 0:
        return {k: 0 for k in capacities}
    if total_in <= cap:
        return {k: pos_items.get(k, 0) for k in capacities}

    out: Dict[Any, int] = {k: 0 for k in capacities}
    rem_classes: Dict[Tuple[int, int], List[Any]] = {}
    allocated_sum = 0
    for k, val in pos_items.items():
        num = cap * val
        fl = min(val, num // total_in)
        rem_num = num - fl * total_in
        out[k] = fl
        allocated_sum += fl
        if fl < val and rem_num > 0:
            rem_classes.setdefault((rem_num, val), []).append(k)

    rem = cap - allocated_sum
    for class_key in sorted(rem_classes.keys(), reverse=True):
        if rem <= 0:
            break
        members = rem_classes[class_key]
        if len(members) <= rem:
            for mk in members:
                out[mk] += 1
            rem -= len(members)
        else:
            # Never break an exact numerical tie by string/alphabetical name!
            break
    return out


def _merge_sector_intervals(intervals: Sequence[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    """Compress half-open sector intervals `[lo, hi)` into sorted disjoint non-adjacent intervals."""
    valid = sorted((int(lo), int(hi)) for lo, hi in intervals if int(hi) > int(lo))
    if not valid:
        return ()
    merged: List[Tuple[int, int]] = [valid[0]]
    for lo, hi in valid[1:]:
        p_lo, p_hi = merged[-1]
        if lo <= p_hi:
            merged[-1] = (p_lo, max(p_hi, hi))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _count_sector_intervals(intervals: Sequence[Tuple[int, int]]) -> int:
    return sum(max(0, int(hi) - int(lo)) for lo, hi in intervals)


def _intersect_sector_intervals(
    a_ivs: Sequence[Tuple[int, int]],
    b_ivs: Sequence[Tuple[int, int]],
) -> Tuple[Tuple[int, int], ...]:
    """Exact O(|A| + |B|) intersection of two sorted disjoint half-open interval sequences."""
    if not a_ivs or not b_ivs:
        return ()
    out: List[Tuple[int, int]] = []
    i = 0
    j = 0
    na = len(a_ivs)
    nb = len(b_ivs)
    while i < na and j < nb:
        a_lo, a_hi = a_ivs[i]
        b_lo, b_hi = b_ivs[j]
        lo = max(a_lo, b_lo)
        hi = min(a_hi, b_hi)
        if hi > lo:
            out.append((lo, hi))
        if a_hi < b_hi:
            i += 1
        elif b_hi < a_hi:
            j += 1
        else:
            i += 1
            j += 1
    return tuple(out)


def _derive_access_physical_sector_intervals(
    acc: MemoryAccess,
    sector_bytes: int,
    d_sector_bytes: int,
) -> Tuple[Tuple[int, int], ...]:
    """Derive exact physical `[sec_lo, sec_hi)` interval(s) when `AccessRelation` defines contiguous storage bounds."""
    ar = acc.access_relation
    if ar is None or d_sector_bytes <= 0:
        return ()
    sb = max(1, int(sector_bytes))
    if ar.access_class in ("indirect", "unstructured", "segmented"):
        return ()
    for site in ar.index_sites:
        if isinstance(site, Mapping):
            for dd in site.get("dims", ()):
                if isinstance(dd, Mapping) and str(dd.get("kind", "")) in ("indirect", "value_to_index", "general"):
                    return ()
    origin_b = int(ar.origin_bits) // 8
    rank = len(ar.tensor_shape)
    if rank == 0:
        sec0 = origin_b // sb
        sec1 = (origin_b + max(1, (int(ar.element_bits) + 7) // 8) - 1) // sb + 1
        return ((sec0, sec1),)
    # Check dense positive-strided storage span from origin_bits
    signed_strides: List[int] = []
    if ar.index_sites and isinstance(ar.index_sites[0], Mapping):
        dims0 = ar.index_sites[0].get("dims", ())
        if isinstance(dims0, (tuple, list)) and len(dims0) == rank:
            for d_i in range(rank):
                dm = dims0[d_i]
                if isinstance(dm, Mapping) and "signed_stride_bits" in dm:
                    signed_strides.append(int(dm["signed_stride_bits"]))
    if len(signed_strides) != rank:
        signed_strides = [int(s) for s in ar.tensor_strides_bits]
    min_bit = int(ar.origin_bits)
    max_bit = int(ar.origin_bits)
    for d_i in range(rank):
        ext = max(0, int(ar.tensor_shape[d_i]) - 1)
        st = signed_strides[d_i]
        if st >= 0:
            max_bit += ext * st
        else:
            min_bit += ext * st
    max_bit += int(ar.element_bits)
    span_sec_lo = (min_bit // 8) // sb
    span_sec_hi = ((max_bit - 1) // 8) // sb + 1
    span_bytes = max(0, span_sec_hi - span_sec_lo) * sb
    if span_bytes > 0 and span_bytes == _align_up_sector_bytes(d_sector_bytes, sb):
        return ((span_sec_lo, span_sec_hi),)
    return ()


def _access_bypasses_l2(cache_policy: Optional[str]) -> bool:
    """Return True iff `cache_policy` declares an L2-bypassing / streaming access."""
    if not cache_policy or cache_policy == "default":
        return False
    pol = cache_policy.strip().lower()
    if not pol or pol == "default":
        return False
    if pol in _BYPASS_CACHE_POLICY_TOKENS:
        return True
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", pol) if tok]
    return any(tok in _BYPASS_CACHE_POLICY_TOKENS for tok in tokens)


def _is_warm_cache_protocol(cache_protocol: str) -> bool:
    return (cache_protocol or "").strip().lower() in _WARM_CACHE_PROTOCOLS


def _is_cold_cache_protocol(cache_protocol: str) -> bool:
    return (cache_protocol or "").strip().lower() in _COLD_CACHE_PROTOCOLS


def validate_warm_cache_protocol(ctx: ExecutionContext) -> None:
    """Reject contradictory assumptions pairing non-zero `input_l2_warm_bytes` with a cold/flushed cache protocol."""
    if not isinstance(ctx, ExecutionContext):
        raise TypeError("ctx must be an ExecutionContext")
    if any(int(v) > 0 for v in ctx.input_l2_warm_bytes.values()) and _is_cold_cache_protocol(ctx.cache_protocol):
        raise ValueError(
            f"Contradictory ExecutionContext: cache_protocol={ctx.cache_protocol!r} asserts a cold/flushed L2 state, "
            f"but non-zero input_l2_warm_bytes={dict(ctx.input_l2_warm_bytes)!r} was supplied."
        )


def _resolve_alias_chain(raw_id: str, alias_to_phys: Optional[Mapping[str, str]]) -> str:
    cur = str(raw_id)
    if not alias_to_phys:
        return cur
    seen: Set[str] = set()
    while cur in alias_to_phys and alias_to_phys[cur] != cur and cur not in seen:
        seen.add(cur)
        cur = str(alias_to_phys[cur])
    return cur


def _physical_allocation_id(acc: MemoryAccess, alias_to_phys: Optional[Mapping[str, str]] = None) -> str:
    if acc.access_relation is not None:
        if acc.access_relation.storage_base:
            return _resolve_alias_chain(acc.access_relation.storage_base, alias_to_phys)
        if acc.access_relation.allocation_id:
            return _resolve_alias_chain(acc.access_relation.allocation_id, alias_to_phys)
    return _resolve_alias_chain(acc.allocation_id, alias_to_phys)


def _access_cache_domain_id(acc: MemoryAccess) -> str:
    if acc.access_relation is not None and acc.access_relation.cache_domain_id:
        return str(acc.access_relation.cache_domain_id)
    return "l2:0"


def resolve_allocation_alias_map(
    op: Optional[OperatorSpec] = None,
    plan: Optional[ProgramPlan] = None,
) -> Tuple[Dict[str, str], Dict[str, int]]:
    """Build `(alias_to_physical_id, allocated_bytes_by_physical_id)` deduplicating physical storage bases and views."""
    alias_to_phys: Dict[str, str] = {}
    alloc_bytes_by_phys: Dict[str, int] = {}

    has_meta_aliases = False
    if plan is not None and plan.metadata:
        raw_aliases = plan.metadata.get("allocation_aliases")
        if isinstance(raw_aliases, Mapping) and raw_aliases:
            has_meta_aliases = True
            for al_k, phys_v in raw_aliases.items():
                if isinstance(al_k, str) and al_k and isinstance(phys_v, str) and phys_v:
                    alias_to_phys[al_k] = phys_v
            for k_al in list(alias_to_phys.keys()):
                alias_to_phys[k_al] = _resolve_alias_chain(k_al, alias_to_phys)

    if op is not None:
        for t in op.tensors:
            phys = _resolve_alias_chain(t.name, alias_to_phys) if has_meta_aliases else t.name
            alias_to_phys.setdefault(t.name, phys)
            cap = max(int(t.logical_bytes), int(t.address_span_bytes))
            if cap > alloc_bytes_by_phys.get(phys, 0):
                alloc_bytes_by_phys[phys] = cap

    if plan is not None:
        for kp in plan.kernels:
            for ph in kp.all_phases:
                for acc in ph.memory_accesses:
                    if acc.direction in ("shared_read", "shared_write"):
                        continue
                    ar = acc.access_relation
                    if ar is not None:
                        raw_base = ar.storage_base or ar.allocation_id
                        phys = _resolve_alias_chain(raw_base, alias_to_phys) if (has_meta_aliases or alias_to_phys) else raw_base
                        alias_to_phys[acc.allocation_id] = phys
                        if ar.allocation_id:
                            alias_to_phys[ar.allocation_id] = phys
                        alias_to_phys.setdefault(phys, phys)
                    else:
                        aid = acc.allocation_id
                        phys = _resolve_alias_chain(aid, alias_to_phys) if has_meta_aliases else alias_to_phys.get(aid, aid)
                        alias_to_phys.setdefault(aid, phys)
                    cap_a = max(int(acc.allocated_bytes or 0), int(acc.unique_bytes))
                    if ar is not None and ar.tensor_shape and ar.origin_bits > 0:
                        cap_a = max(cap_a, (int(ar.origin_bits) // 8) + cap_a)
                    if cap_a > alloc_bytes_by_phys.get(phys, 0):
                        alloc_bytes_by_phys[phys] = cap_a

    return alias_to_phys, alloc_bytes_by_phys


def build_initial_warm_l2_budget(
    ctx: ExecutionContext,
    *,
    op: Optional[OperatorSpec] = None,
    plan: Optional[ProgramPlan] = None,
    accesses: Optional[Sequence[MemoryAccess]] = None,
    l2_capacity_bytes: Optional[int] = None,
) -> Tuple[Dict[str, int], Dict[str, str], Dict[str, int]]:
    """Deduplicate `ctx.input_l2_warm_bytes` by physical allocation id and cap total residency symmetrically at `C_L2`."""
    validate_warm_cache_protocol(ctx)
    alias_to_phys, alloc_bytes_by_phys = resolve_allocation_alias_map(op=op, plan=plan)

    if accesses is not None:
        for acc in accesses:
            if acc.direction in ("shared_read", "shared_write"):
                continue
            if acc.access_relation is not None:
                raw_base = acc.access_relation.storage_base or acc.access_relation.allocation_id
                if raw_base:
                    phys = _resolve_alias_chain(raw_base, alias_to_phys)
                    alias_to_phys[acc.allocation_id] = phys
                    if acc.access_relation.allocation_id:
                        alias_to_phys[acc.access_relation.allocation_id] = phys
                    alias_to_phys.setdefault(phys, phys)
                else:
                    phys = _resolve_alias_chain(acc.allocation_id, alias_to_phys)
                    alias_to_phys.setdefault(acc.allocation_id, phys)
            else:
                phys = _resolve_alias_chain(acc.allocation_id, alias_to_phys)
                alias_to_phys.setdefault(acc.allocation_id, phys)
            cap_a = max(int(acc.allocated_bytes or 0), int(acc.unique_bytes))
            if acc.access_relation is not None and acc.access_relation.tensor_shape:
                cap_a = max(cap_a, max(0, int(acc.access_relation.origin_bits) // 8) + cap_a)
            if cap_a > alloc_bytes_by_phys.get(phys, 0):
                alloc_bytes_by_phys[phys] = cap_a

    if not ctx.input_l2_warm_bytes:
        return {}, alias_to_phys, alloc_bytes_by_phys

    dedup_warm: Dict[str, int] = {}
    for raw_name, raw_bytes in ctx.input_l2_warm_bytes.items():
        wb = int(raw_bytes)
        if wb <= 0:
            continue
        phys = _resolve_alias_chain(raw_name, alias_to_phys)
        alias_to_phys.setdefault(raw_name, phys)
        n_cap = alloc_bytes_by_phys.get(phys, 0)
        clamped = min(wb, n_cap) if n_cap > 0 else wb
        if l2_capacity_bytes is not None and l2_capacity_bytes >= 0:
            clamped = min(clamped, int(l2_capacity_bytes))
        if clamped > dedup_warm.get(phys, 0):
            dedup_warm[phys] = clamped

    if l2_capacity_bytes is not None and l2_capacity_bytes >= 0:
        c_l2 = int(l2_capacity_bytes)
        total_w = sum(dedup_warm.values())
        if total_w > c_l2:
            scaled = _symmetric_proportional_allocation(dedup_warm, c_l2)
            dedup_warm = {k: v for k, v in scaled.items() if v > 0}

    return {k: v for k, v in dedup_warm.items() if v > 0}, alias_to_phys, alloc_bytes_by_phys


def compute_warm_overlap_interval(
    warm_bytes: int,
    distinct_accessed_bytes: int,
    allocated_bytes: int,
) -> Tuple[int, int, int]:
    """Return `(min_overlap, max_overlap, expected_conserved_overlap)` for `[max(0, w + d - N), min(w, d)]`."""
    n_b = max(0, int(allocated_bytes), int(distinct_accessed_bytes), int(warm_bytes))
    if n_b <= 0:
        return 0, 0, 0
    w_b = min(max(0, int(warm_bytes)), n_b)
    d_b = min(max(0, int(distinct_accessed_bytes)), n_b)
    lo_ov = max(0, w_b + d_b - n_b)
    hi_ov = min(w_b, d_b)
    exp_ov = min(hi_ov, max(lo_ov, int(round(float(w_b) * float(d_b) / float(n_b)))))
    return lo_ov, hi_ov, exp_ov


@dataclass(frozen=True)
class L2CacheEntry:
    """Immutable L2 residency slice for a single physical `(storage_base, version, cache_domain_id)`."""

    phys_id: str
    version: int
    resident_bytes: int
    entry_warm_bytes: int
    uncredited_entry_warm_bytes: int
    allocated_bytes: int
    role: str
    cache_domain_id: str = "l2:0"
    recency_epoch: int = 0
    dirty_bytes: int = 0
    write_policy: str = "clean"
    resident_sector_intervals: Tuple[Tuple[int, int], ...] = ()
    sector_bytes: int = 128


@dataclass(frozen=True)
class L2CacheState:
    """Single authoritative L2 cache state carried across phases and kernels for both pricing and reporting."""

    l2_capacity_bytes: int
    cache_protocol: str
    carries_cross_phase_residency: bool
    entries: Tuple[L2CacheEntry, ...]
    initial_entry_warm_by_phys: Mapping[str, int]
    applied_entry_warm_by_phys: Mapping[str, int]
    version_by_phys: Mapping[str, int]
    cumulative_replacement_bytes: int
    dirty_writeback_bytes: int
    alias_to_phys: Mapping[str, str]
    alloc_bytes_by_phys: Mapping[str, int]
    input_only_phys_ids: FrozenSet[str]
    output_phys_ids: FrozenSet[str]
    state_phys_ids: FrozenSet[str]
    scratch_phys_ids: FrozenSet[str]
    next_recency_epoch: int = 1
    tracks_intra_invocation_aliases: bool = False
    has_unresolved_default_writes: bool = False

    def pricing_memo_key(self) -> Tuple[Any, ...]:
        if not self.carries_cross_phase_residency and not self.tracks_intra_invocation_aliases:
            return (self.l2_capacity_bytes, self.cache_protocol, False)
        return (
            self.l2_capacity_bytes,
            self.cache_protocol,
            self.carries_cross_phase_residency,
            self.tracks_intra_invocation_aliases,
            self.entries,
        )


@dataclass(frozen=True)
class AccessCacheDemand:
    """Authoritative per-access sector-interface and logical-byte demand produced by `transition_l2_cache_state`."""

    access_id: str
    phys_id: str
    bypasses_l2: bool
    is_cache_resident_read: bool
    u_r_full: float
    u_w_full: float
    u_cold_r_full: float
    u_hot_r_full: float
    x_r_full: float
    x_w_full: float
    x_resident_hit_full: float
    hbm_r_full: float
    hbm_w_full: float
    l2_hit_r_full: float
    hot_ws_bytes: float
    ws_bytes: float
    ws_mode: str
    entry_warm_hit_bytes: int
    dirty_writeback_bytes: int
    replacement_bytes: int


@dataclass(frozen=True)
class PhaseCacheDemand:
    """Authoritative phase-wide cache demand summary produced by `transition_l2_cache_state`."""

    by_index: Tuple[Optional[AccessCacheDemand], ...]
    by_access_id: Mapping[str, AccessCacheDemand]
    entry_warm_applied_by_phys: Mapping[str, int]
    total_entry_warm_applied_bytes: int
    total_resident_hit_sector_bytes: float
    dirty_writeback_bytes_delta: int
    replacement_bytes_delta: int


def build_initial_l2_cache_state(
    ctx: ExecutionContext,
    hw: Union[HardwareProfile, CompiledProfile],
    *,
    op: Optional[OperatorSpec] = None,
    plan: Optional[ProgramPlan] = None,
    accesses: Optional[Sequence[MemoryAccess]] = None,
    warm_budget_override: Optional[Mapping[str, int]] = None,
    alias_to_phys_override: Optional[Mapping[str, str]] = None,
    alloc_bytes_by_phys_override: Optional[Mapping[str, int]] = None,
) -> L2CacheState:
    """Construct initial `L2CacheState` at program/phase entry from `ExecutionContext` and allocation metadata."""
    comp = ensure_compiled_profile(hw)
    validate_warm_cache_protocol(ctx)
    c_l2 = int(comp.l2_capacity_bytes or 0)
    if c_l2 <= 0 and comp.l2_bandwidth_midpoint_bytes is not None and comp.l2_bandwidth_midpoint_bytes > 0:
        c_l2 = int(round(comp.l2_bandwidth_midpoint_bytes))

    entry_warm_by_phys, alias_to_phys, alloc_caps = build_initial_warm_l2_budget(
        ctx,
        op=op,
        plan=plan,
        accesses=accesses,
        l2_capacity_bytes=c_l2,
    )
    if alias_to_phys_override:
        for ak, pv in alias_to_phys_override.items():
            alias_to_phys[str(ak)] = str(pv)
    if alloc_bytes_by_phys_override:
        for pk, bv in alloc_bytes_by_phys_override.items():
            if int(bv) > alloc_caps.get(str(pk), 0):
                alloc_caps[str(pk)] = int(bv)
    if warm_budget_override is not None:
        entry_warm_by_phys = {}
        for wk, wv in warm_budget_override.items():
            wb_ov = int(wv)
            if wb_ov <= 0:
                continue
            phys_ov = alias_to_phys.get(str(wk), str(wk))
            n_cap_ov = alloc_caps.get(phys_ov, 0)
            clamped_ov = min(wb_ov, n_cap_ov) if n_cap_ov > 0 else wb_ov
            if c_l2 >= 0:
                clamped_ov = min(clamped_ov, c_l2)
            if clamped_ov > entry_warm_by_phys.get(phys_ov, 0):
                entry_warm_by_phys[phys_ov] = clamped_ov

    input_only_ids: Set[str] = set()
    output_ids: Set[str] = set()
    state_ids: Set[str] = set()
    scratch_ids: Set[str] = set()
    has_alias_or_rel = any(ak != pv for ak, pv in alias_to_phys.items())
    phys_dom_by_id: Dict[str, str] = {}

    if op is not None:
        for t in op.tensors:
            phys = alias_to_phys.get(t.name, t.name)
            if t.is_persistent_state:
                state_ids.add(phys)
            if t.is_output:
                output_ids.add(phys)
            elif t.is_input:
                input_only_ids.add(phys)

    if plan is not None:
        for ta in plan.temporary_allocations:
            scratch_ids.add(alias_to_phys.get(ta.allocation_id, ta.allocation_id))
        for kp in plan.kernels:
            for pt in kp.produced_tensors:
                phys_pt = alias_to_phys.get(str(pt), str(pt))
                if phys_pt not in scratch_ids and phys_pt not in input_only_ids:
                    output_ids.add(phys_pt)
            for ph in kp.all_phases:
                for acc in ph.memory_accesses:
                    if acc.direction in ("shared_read", "shared_write"):
                        continue
                    phys_a = _physical_allocation_id(acc, alias_to_phys)
                    if acc.access_relation is not None:
                        has_alias_or_rel = True
                        if entry_warm_by_phys:
                            phys_dom_by_id.setdefault(phys_a, _access_cache_domain_id(acc))
                    if acc.allocation_ownership == "scratch" or (
                        acc.allocation_ownership == "unspecified" and acc.access_role == "scratch"
                    ):
                        scratch_ids.add(phys_a)
                    elif acc.allocation_ownership == "persistent_state":
                        state_ids.add(phys_a)
                    elif acc.allocation_ownership == "output" and phys_a not in input_only_ids:
                        output_ids.add(phys_a)
                    elif acc.allocation_ownership == "input" and phys_a not in output_ids:
                        input_only_ids.add(phys_a)

    if accesses is not None and op is None and plan is None:
        written_standalone: Set[str] = set()
        read_standalone: Set[str] = set()
        for acc in accesses:
            if acc.direction in ("shared_read", "shared_write"):
                continue
            phys_a = _physical_allocation_id(acc, alias_to_phys)
            if acc.access_relation is not None:
                has_alias_or_rel = True
                if entry_warm_by_phys:
                    phys_dom_by_id.setdefault(phys_a, _access_cache_domain_id(acc))
            if acc.allocation_ownership == "scratch" or (
                acc.allocation_ownership == "unspecified" and acc.access_role == "scratch"
            ):
                scratch_ids.add(phys_a)
            elif acc.allocation_ownership == "persistent_state":
                state_ids.add(phys_a)
            elif acc.allocation_ownership == "output":
                output_ids.add(phys_a)
            elif acc.allocation_ownership == "input":
                input_only_ids.add(phys_a)
            if acc.direction in ("write", "rmw"):
                written_standalone.add(phys_a)
            if acc.direction in ("read", "staged_global_to_shared"):
                read_standalone.add(phys_a)
        for pw in written_standalone:
            if pw not in scratch_ids and pw not in input_only_ids and pw not in state_ids:
                output_ids.add(pw)
        for pr in read_standalone:
            if pr not in written_standalone and pr not in output_ids and pr not in scratch_ids:
                input_only_ids.add(pr)
    elif accesses is not None and not has_alias_or_rel:
        for acc in accesses:
            if acc.direction not in ("shared_read", "shared_write") and acc.access_relation is not None:
                has_alias_or_rel = True
                break

    # Read-only operator inputs can NEVER be classified as outputs
    output_ids.difference_update(input_only_ids)
    output_ids.difference_update(scratch_ids)

    proto_norm = (ctx.cache_protocol or "").strip().lower()
    has_explicit_warm = bool(entry_warm_by_phys) or bool(ctx.input_l2_warm_bytes) or (warm_budget_override is not None)

    if _is_cold_cache_protocol(proto_norm):
        carries_residency = False
    elif _is_warm_cache_protocol(proto_norm) and not has_explicit_warm:
        # Implicit steady-state warm benchmark loop without explicit Stage-2 carried L2 state
        carries_residency = False
    else:
        carries_residency = True

    read_sec = max(1, int(comp.read_sector_bytes or comp.cache_line_bytes or 128))

    # All entry-warm inputs without relative arrival timestamps share identical recency_epoch=0
    # (eliminating alphabetical name-sorted LRU bias!).
    raw_sec_warm: Dict[str, int] = {}
    for phys_id, wb_val in entry_warm_by_phys.items():
        wb = int(wb_val)
        if wb > 0 and c_l2 > 0:
            raw_sec_warm[phys_id] = min(c_l2, _align_up_sector_bytes(wb, read_sec))
    capped_sec_warm = _symmetric_proportional_allocation(raw_sec_warm, c_l2) if (c_l2 > 0 and sum(raw_sec_warm.values()) > c_l2) else raw_sec_warm

    init_entries: List[L2CacheEntry] = []
    version_map: Dict[str, int] = {}
    for phys_id in sorted(entry_warm_by_phys.keys()):
        wb = int(entry_warm_by_phys[phys_id])
        version_map[phys_id] = 0
        res_sec_b = int(capped_sec_warm.get(phys_id, 0))
        if wb > 0 and res_sec_b > 0 and c_l2 > 0:
            role = (
                "scratch"
                if phys_id in scratch_ids
                else (
                    "output"
                    if phys_id in output_ids
                    else ("persistent_state" if phys_id in state_ids else "input")
                )
            )
            n_logical_init = max(wb, int(alloc_caps.get(phys_id, wb)))
            n_sec_cap = max(res_sec_b, _align_up_sector_bytes(n_logical_init, read_sec))
            ew_logical = min(wb, res_sec_b)
            full_warm_ivs: Tuple[Tuple[int, int], ...] = (
                ((0, n_sec_cap // read_sec),) if res_sec_b >= n_sec_cap and (n_sec_cap // read_sec) > 0 else ()
            )
            init_entries.append(
                L2CacheEntry(
                    phys_id=phys_id,
                    version=0,
                    resident_bytes=res_sec_b,
                    entry_warm_bytes=ew_logical,
                    uncredited_entry_warm_bytes=ew_logical,
                    allocated_bytes=n_sec_cap,
                    role=role,
                    cache_domain_id=phys_dom_by_id.get(phys_id, "l2:0"),
                    recency_epoch=0,
                    dirty_bytes=0,
                    write_policy="clean",
                    resident_sector_intervals=full_warm_ivs,
                    sector_bytes=read_sec,
                )
            )

    return L2CacheState(
        l2_capacity_bytes=c_l2,
        cache_protocol=ctx.cache_protocol,
        carries_cross_phase_residency=carries_residency,
        entries=tuple(init_entries),
        initial_entry_warm_by_phys=MappingProxyType(dict(entry_warm_by_phys)),
        applied_entry_warm_by_phys=MappingProxyType({}),
        version_by_phys=MappingProxyType(version_map),
        cumulative_replacement_bytes=0,
        dirty_writeback_bytes=0,
        alias_to_phys=MappingProxyType(dict(alias_to_phys)),
        alloc_bytes_by_phys=MappingProxyType(dict(alloc_caps)),
        input_only_phys_ids=frozenset(input_only_ids),
        output_phys_ids=frozenset(output_ids),
        state_phys_ids=frozenset(state_ids),
        scratch_phys_ids=frozenset(scratch_ids),
        next_recency_epoch=1,
        tracks_intra_invocation_aliases=bool(has_alias_or_rel),
        has_unresolved_default_writes=False,
    )


def _evict_lru_entries_to_capacity(
    entries: Sequence[L2CacheEntry],
    target_capacity_bytes: int,
) -> Tuple[List[L2CacheEntry], int, int]:
    """Evict oldest epochs first and evict proportionally/symmetrically within equal-recency epochs.

    Returns `(kept_entries, evicted_total_bytes, evicted_dirty_bytes)`.
    """
    cap = max(0, int(target_capacity_bytes))
    pos_entries = [e for e in entries if int(e.resident_bytes) > 0]
    occ = sum(int(e.resident_bytes) for e in pos_entries)
    overflow = occ - cap
    if overflow <= 0:
        return pos_entries, 0, 0

    by_epoch: Dict[int, List[Tuple[int, L2CacheEntry]]] = {}
    for idx, e in enumerate(pos_entries):
        by_epoch.setdefault(int(e.recency_epoch), []).append((idx, e))

    kept_by_idx: Dict[int, L2CacheEntry] = {}
    evicted_dirty = 0
    rem_overflow = overflow

    for ep in sorted(by_epoch.keys()):
        group = by_epoch[ep]
        if rem_overflow <= 0:
            for idx, e in group:
                kept_by_idx[idx] = e
            continue
        group_occ = sum(int(e.resident_bytes) for _, e in group)
        if group_occ <= rem_overflow:
            for _, e in group:
                evicted_dirty += max(0, int(e.dirty_bytes))
            rem_overflow -= group_occ
            continue

        # Partial eviction of an equal-recency epoch group: symmetric size-proportional retention (zero name bias!)
        keep_target = group_occ - rem_overflow
        cap_map = {idx: int(e.resident_bytes) for idx, e in group}
        kept_shares = _symmetric_proportional_allocation(cap_map, keep_target)
        rem_overflow = 0
        for idx, e in group:
            old_res = int(e.resident_bytes)
            new_res = int(kept_shares.get(idx, 0))
            if new_res <= 0:
                evicted_dirty += max(0, int(e.dirty_bytes))
                continue
            new_ew = min(
                new_res,
                int(math.floor(float(e.entry_warm_bytes) * float(new_res) / float(max(1, old_res)))),
            )
            new_uncred = min(int(e.uncredited_entry_warm_bytes), new_ew)
            new_dirty = min(
                new_res,
                int(math.floor(float(e.dirty_bytes) * float(new_res) / float(max(1, old_res)))),
            )
            evicted_dirty += max(0, int(e.dirty_bytes) - new_dirty)
            kept_ivs = e.resident_sector_intervals if new_res == old_res else ()
            kept_by_idx[idx] = replace(
                e,
                resident_bytes=new_res,
                entry_warm_bytes=new_ew,
                uncredited_entry_warm_bytes=new_uncred,
                dirty_bytes=new_dirty,
                resident_sector_intervals=kept_ivs,
            )

    kept_ordered = [kept_by_idx[idx] for idx in sorted(kept_by_idx.keys())]
    actual_evicted = max(0, occ - sum(int(e.resident_bytes) for e in kept_ordered))
    return kept_ordered, actual_evicted, evicted_dirty


def transition_l2_cache_state(
    cache_state: L2CacheState,
    accesses: Sequence[MemoryAccess],
    grid: GridPlan,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    *,
    iterations: int = 1,
    recomputation_multiplier: int = 1,
    active_ctas: Optional[int] = None,
    alignment_offset_bytes: Optional[int] = None,
    skip_residency_entries: bool = False,
) -> Tuple[L2CacheState, PhaseCacheDemand]:
    """Single authoritative L2 cache-state transition `(next_cache_state, phase_demand)` for pricing and reporting."""
    comp = ensure_compiled_profile(hw)
    norm_accesses = tuple(accesses)
    if not norm_accesses or iterations <= 0 or grid.productive_ctas <= 0:
        empty_demand = PhaseCacheDemand(
            by_index=tuple(None for _ in norm_accesses),
            by_access_id=MappingProxyType({}),
            entry_warm_applied_by_phys=MappingProxyType({}),
            total_entry_warm_applied_bytes=0,
            total_resident_hit_sector_bytes=0.0,
            dirty_writeback_bytes_delta=0,
            replacement_bytes_delta=0,
        )
        return cache_state, empty_demand

    wave_width = max(1, comp.wave_width or 64)
    cu_count = max(1, comp.cu_count or 1)
    waves_per_cta = math.ceil(grid.threads_per_cta / float(wave_width))
    eff_active_ctas = (
        int(active_ctas)
        if (active_ctas is not None and active_ctas > 0)
        else min(grid.launched_ctas, grid.productive_ctas, cu_count)
    )
    c_l2 = max(0, int(cache_state.l2_capacity_bytes))
    l2_thresh = comp.l2_bandwidth_midpoint_bytes
    read_sec = max(1, int(comp.read_sector_bytes or comp.cache_line_bytes or 128))
    write_sec = max(1, int(comp.write_sector_bytes or comp.cache_line_bytes or 64))
    has_explicit_warm_ctx = bool(ctx.input_l2_warm_bytes) or bool(cache_state.initial_entry_warm_by_phys)
    residency_enabled = bool(
        cache_state.carries_cross_phase_residency
        or cache_state.tracks_intra_invocation_aliases
        or any(
            a.direction not in ("shared_read", "shared_write") and a.access_relation is not None
            for a in norm_accesses
        )
    )
    eff_proto_for_mode = "stage2_carried" if (has_explicit_warm_ctx or cache_state.carries_cross_phase_residency) else ctx.cache_protocol

    lru_entries: List[L2CacheEntry] = list(cache_state.entries)
    cur_replacements = int(cache_state.cumulative_replacement_bytes)
    cur_dirty_wb = int(cache_state.dirty_writeback_bytes)
    cur_applied_entry: Dict[str, int] = dict(cache_state.applied_entry_warm_by_phys)
    cur_versions: Dict[str, int] = dict(cache_state.version_by_phys)
    cur_epoch = max(1, int(cache_state.next_recency_epoch))
    unresolved_default_writes = bool(cache_state.has_unresolved_default_writes)

    phase_entry_warm_applied: Dict[str, int] = {}
    by_index_list: List[Optional[AccessCacheDemand]] = []
    by_access_map: Dict[str, AccessCacheDemand] = {}
    total_res_hit_sec = 0.0
    start_replacements = cur_replacements
    start_dirty_wb = cur_dirty_wb

    for acc in norm_accesses:
        if acc.direction in ("shared_read", "shared_write"):
            by_index_list.append(None)
            continue

        try:
            tx_info = compute_access_transactions(acc, comp, alignment_offset_bytes=alignment_offset_bytes)
        except ValueError:
            by_index_list.append(None)
            continue

        u_j = int(tx_info["U_j"])
        u_bytes = _resolve_phase_access_useful_bytes(
            acc,
            grid,
            waves_per_cta,
            u_j,
            iterations,
            recomputation_multiplier,
            full_productive_ctas=grid.productive_ctas,
        )
        if u_bytes <= 0.0:
            by_index_list.append(None)
            continue

        amp = float(tx_info["amplification_ratio"])
        uniq_amp = float(tx_info["unique_amplification_ratio"])
        if acc.direction == "rmw":
            u_r = u_bytes
            u_w = u_bytes
            x_r = u_bytes * (float(tx_info["X_read_j"]) / float(max(1, u_j)))
            x_w = u_bytes * (float(tx_info["X_write_j"]) / float(max(1, u_j)))
        elif acc.direction == "write":
            u_r = 0.0
            u_w = u_bytes
            x_r = 0.0
            x_w = u_bytes * amp
        else:
            u_r = u_bytes
            u_w = 0.0
            dedup_factor = float(tx_info["unique_requested_bytes"]) / float(max(1, u_j))
            x_r = u_bytes * dedup_factor * uniq_amp
            x_w = 0.0

        phys_id = _physical_allocation_id(acc, cache_state.alias_to_phys)
        dom_id = _access_cache_domain_id(acc)
        bypasses_l2 = _access_bypasses_l2(acc.cache_policy)
        write_pol = _classify_write_policy(acc.cache_policy)

        is_scratch = (
            phys_id in cache_state.scratch_phys_ids
            or acc.allocation_ownership == "scratch"
            or (acc.allocation_ownership == "unspecified" and acc.access_role == "scratch")
        )
        role = (
            "scratch"
            if is_scratch
            else (
                "output"
                if (phys_id in cache_state.output_phys_ids or (acc.allocation_ownership == "output" and phys_id not in cache_state.input_only_phys_ids))
                else ("persistent_state" if phys_id in cache_state.state_phys_ids else "input")
            )
        )

        # Physical allocation size N (logical) vs sector-accounted physical capacity (rounded up to sector quantum!)
        known_phys_cap = max(
            int(cache_state.alloc_bytes_by_phys.get(phys_id, 0)),
            int(acc.allocated_bytes or 0),
            int(acc.unique_bytes),
        )
        if known_phys_cap > 0:
            n_logical = known_phys_cap
        else:
            single_iter_u = int(round(u_bytes / float(max(1, iterations * recomputation_multiplier))))
            n_logical = max(1, single_iter_u)

        d_logical = int(acc.unique_bytes) if acc.unique_bytes > 0 else min(n_logical, int(round(u_bytes)))
        if n_logical > 0:
            d_logical = min(d_logical, n_logical)

        init_warm_logical = int(cache_state.initial_entry_warm_by_phys.get(phys_id, 0))
        n_sector_read = max(
            _align_up_sector_bytes(n_logical, read_sec),
            _align_up_sector_bytes(init_warm_logical, read_sec),
        )
        n_sector_write = max(
            _align_up_sector_bytes(n_logical, write_sec),
            _align_up_sector_bytes(init_warm_logical, write_sec),
        )
        read_sec_amp = (float(tx_info["X_read_j"]) / float(max(1, u_j))) if acc.direction == "rmw" else uniq_amp
        write_sec_amp = (float(tx_info["X_write_j"]) / float(max(1, u_j))) if acc.direction == "rmw" else amp
        d_sector_read = (
            min(
                n_sector_read,
                int(round(x_r)),
                _align_up_sector_bytes(
                    max(d_logical, int(round(float(d_logical) * max(1.0, read_sec_amp)))),
                    read_sec,
                ),
            )
            if x_r > 0.0
            else 0
        )
        d_sector_write = (
            min(
                n_sector_write,
                int(round(x_w)),
                _align_up_sector_bytes(
                    max(d_logical, int(round(float(d_logical) * max(1.0, write_sec_amp)))),
                    write_sec,
                ),
            )
            if x_w > 0.0
            else 0
        )

        ws_bytes = float(acc.unique_bytes) if acc.unique_bytes > 0 else u_bytes
        ws_mode = _infer_working_set_mode(
            ws_bytes,
            comp,
            cache_policy=acc.cache_policy,
            cache_protocol=eff_proto_for_mode,
        )

        # Bug 1 fix: Apply L2 bypass BEFORE evaluating any cache reuse branch!
        is_cache_resident_read = (
            not bypasses_l2
            and not cache_state.carries_cross_phase_residency
            and not residency_enabled
            and acc.direction in ("read", "staged_global_to_shared")
            and l2_thresh is not None
            and ws_bytes <= l2_thresh
            and ws_mode == "warm"
        )
        per_cta_single_pass_u = (u_bytes / float(recomputation_multiplier)) / float(max(1, grid.productive_ctas))
        concurrent_recomp_ws = (
            min(ws_bytes, float(eff_active_ctas) * per_cta_single_pass_u)
            if ws_bytes > 0.0
            else float(eff_active_ctas) * per_cta_single_pass_u
        )
        has_within_launch_footprint_reuse = (
            not bypasses_l2
            and not is_cache_resident_read
            and acc.direction in ("read", "staged_global_to_shared")
            and l2_thresh is not None
            and 0 < acc.unique_bytes <= l2_thresh
            and u_bytes > float(acc.unique_bytes) + 1e-9
        )
        has_l2_resident_recomp = (
            not bypasses_l2
            and not is_cache_resident_read
            and not has_within_launch_footprint_reuse
            and recomputation_multiplier > 1
            and acc.direction in ("read", "staged_global_to_shared")
            and l2_thresh is not None
            and 0.0 < concurrent_recomp_ws <= l2_thresh
        )

        if bypasses_l2:
            u_cold_base = u_r
            u_hot_base = 0.0
            hot_ws = ws_bytes
            x_cold_base = x_r
        elif is_cache_resident_read:
            if _is_warm_cache_protocol(eff_proto_for_mode):
                x_cold_base = 0.0
            else:
                cold_ws_sec = float(_align_up_sector_bytes(max(1, int(math.ceil(ws_bytes * uniq_amp - 1e-9))), read_sec))
                x_cold_base = min(x_r, cold_ws_sec)
            u_cold_base = 0.0
            u_hot_base = u_r
            hot_ws = ws_bytes
        elif has_within_launch_footprint_reuse:
            u_cold_base = min(u_r, float(acc.unique_bytes))
            u_hot_base = max(0.0, u_r - u_cold_base)
            hot_ws = (
                min(float(acc.unique_bytes), concurrent_recomp_ws)
                if (recomputation_multiplier > 1 and concurrent_recomp_ws > 0.0)
                else float(acc.unique_bytes)
            )
            cold_tx_raw = u_cold_base * (x_r / u_r) if u_r > 0.0 else 0.0
            cold_tx_est = (
                float(_align_up_sector_bytes(max(1, int(math.ceil(cold_tx_raw - 1e-9))), read_sec))
                if cold_tx_raw > 0.0
                else 0.0
            )
            alloc_cap = float(n_sector_read) if n_sector_read > 0 else cold_tx_est
            x_cold_base = min(x_r, cold_tx_est, alloc_cap)
        elif has_l2_resident_recomp:
            u_cold_base = u_r / float(recomputation_multiplier)
            u_hot_base = max(0.0, u_r - u_cold_base)
            hot_ws = concurrent_recomp_ws
            cold_recomp_raw = x_r / float(recomputation_multiplier)
            x_cold_base = (
                min(
                    x_r,
                    float(_align_up_sector_bytes(max(1, int(math.ceil(cold_recomp_raw - 1e-9))), read_sec)),
                )
                if cold_recomp_raw > 0.0
                else 0.0
            )
        else:
            u_cold_base = u_r
            u_hot_base = 0.0
            hot_ws = ws_bytes
            x_cold_base = x_r

        prev_e: Optional[L2CacheEntry] = next(
            (e for e in lru_entries if e.phys_id == phys_id and e.cache_domain_id == dom_id),
            None,
        )
        if (
            prev_e is not None
            and acc.access_relation is not None
            and acc.direction in ("read", "staged_global_to_shared")
            and int(acc.access_relation.allocation_version) != int(prev_e.version)
            and int(acc.access_relation.allocation_version) > int(prev_e.version)
        ):
            # Explicit newer allocation_version declared on AccessRelation invalidates stale version
            prev_e = None
        other_entries: List[L2CacheEntry] = [
            e for e in lru_entries if not (e.phys_id == phys_id and e.cache_domain_id == dom_id)
        ]
        other_occ = sum(int(e.resident_bytes) for e in other_entries)
        prev_res = int(prev_e.resident_bytes) if prev_e is not None else 0

        acc_sec_ivs_read = _derive_access_physical_sector_intervals(acc, read_sec, d_sector_read)

        x_resident_hit = 0.0
        entry_warm_hit = 0
        acc_replacements = 0
        acc_dirty_wb = 0

        # 1. Read hit / miss resolution at the L2 sector interface
        if (
            not bypasses_l2
            and residency_enabled
            and acc.direction in ("read", "rmw", "staged_global_to_shared")
            and prev_e is not None
            and prev_e.resident_bytes > 0
            and x_cold_base > 0.0
        ):
            if (
                acc_sec_ivs_read
                and prev_e.resident_sector_intervals
                and prev_e.sector_bytes == read_sec
            ):
                inter_ivs = _intersect_sector_intervals(prev_e.resident_sector_intervals, acc_sec_ivs_read)
                ov_res = _count_sector_intervals(inter_ivs) * read_sec
            else:
                _, _, ov_res = compute_warm_overlap_interval(prev_e.resident_bytes, d_sector_read, n_sector_read)
            x_resident_hit = min(x_cold_base, float(ov_res))
            if (
                prev_e.version == 0
                and prev_e.entry_warm_bytes > 0
                and prev_e.uncredited_entry_warm_bytes > 0
                and not is_scratch
            ):
                _, _, ov_entry = compute_warm_overlap_interval(prev_e.entry_warm_bytes, d_logical, n_logical)
                entry_warm_hit = min(
                    prev_e.uncredited_entry_warm_bytes,
                    ov_entry,
                    int(round(x_resident_hit)),
                )
                if entry_warm_hit > 0:
                    cur_applied_entry[phys_id] = cur_applied_entry.get(phys_id, 0) + entry_warm_hit
                    phase_entry_warm_applied[phys_id] = phase_entry_warm_applied.get(phys_id, 0) + entry_warm_hit

        if x_resident_hit > 0.0 and x_cold_base > 0.0:
            hit_frac = min(1.0, x_resident_hit / x_cold_base)
            hbm_r = max(0.0, x_cold_base - x_resident_hit)
            u_hit_res = u_cold_base * hit_frac
            u_cold_r = max(0.0, u_cold_base - u_hit_res)
            u_hot_r = u_hot_base + u_hit_res
            cap_hot = float(l2_thresh) if l2_thresh is not None else max(1.0, x_resident_hit)
            hot_ws = min(max(1.0, x_resident_hit), cap_hot)
        else:
            hbm_r = x_cold_base
            u_cold_r = u_cold_base
            u_hot_r = u_hot_base

        # Consistent sector-interface conservation: l2_read_bytes == hbm_read_bytes + l2_hit_read_bytes
        if bypasses_l2:
            l2_hit_r = 0.0
        else:
            l2_hit_r = max(0.0, x_r - hbm_r)

        hbm_w = 0.0 if (acc.direction in ("write", "rmw") and write_pol == "write_back") else x_w
        total_res_hit_sec += x_resident_hit

        # 2. Advance L2 residency, replacement counter, allocation version, and explicit write-policy dirty writeback
        if skip_residency_entries and not residency_enabled and write_pol == "default":
            pass
        elif bypasses_l2:
            if acc.direction in ("write", "rmw"):
                cur_versions[phys_id] = cur_versions.get(phys_id, 0) + 1
                # Bypass store writes directly to HBM (dirty_writeback_bytes += 0) and invalidates stale L2 lines
                lru_entries = other_entries
        else:
            this_epoch = cur_epoch
            cur_epoch += 1
            if acc.direction in ("read", "staged_global_to_shared"):
                if c_l2 <= 0:
                    lru_entries = []
                else:
                    if d_sector_read > c_l2:
                        read_stream_inserts = max(d_sector_read, int(round(hbm_r)))
                        evicted_r = max(0, (other_occ + prev_res) + max(0, read_stream_inserts - prev_res) - c_l2)
                        evicted_dirty_all = sum(max(0, int(e.dirty_bytes)) for e in lru_entries)
                        acc_replacements += evicted_r
                        cur_replacements += evicted_r
                        if evicted_dirty_all > 0:
                            acc_dirty_wb += evicted_dirty_all
                            cur_dirty_wb += evicted_dirty_all
                            hbm_w += float(evicted_dirty_all)
                        eff_ver_r = (
                            int(acc.access_relation.allocation_version)
                            if acc.access_relation is not None
                            else cur_versions.get(phys_id, prev_e.version if prev_e is not None else 0)
                        )
                        lru_entries = [
                            L2CacheEntry(
                                phys_id=phys_id,
                                version=eff_ver_r,
                                resident_bytes=c_l2,
                                entry_warm_bytes=0,
                                uncredited_entry_warm_bytes=0,
                                allocated_bytes=max(n_sector_read, c_l2),
                                role=role,
                                cache_domain_id=dom_id,
                                recency_epoch=this_epoch,
                                dirty_bytes=0,
                                write_policy="clean",
                                resident_sector_intervals=(),
                                sector_bytes=read_sec,
                            )
                        ]
                    else:
                        if is_cache_resident_read and hbm_r == 0.0:
                            new_inserts_r = max(0, d_sector_read - prev_res)
                        else:
                            new_inserts_r = max(0, int(round(hbm_r)))
                        merged_ivs_r: Tuple[Tuple[int, int], ...] = ()
                        if acc_sec_ivs_read:
                            if prev_e is not None and prev_e.resident_sector_intervals and prev_e.sector_bytes == read_sec:
                                merged_ivs_r = _merge_sector_intervals(list(prev_e.resident_sector_intervals) + list(acc_sec_ivs_read))
                            elif prev_e is None or prev_res == 0:
                                merged_ivs_r = acc_sec_ivs_read
                        if merged_ivs_r:
                            new_res_r = min(c_l2, _count_sector_intervals(merged_ivs_r) * read_sec)
                            if new_res_r < _count_sector_intervals(merged_ivs_r) * read_sec:
                                merged_ivs_r = ()
                        else:
                            new_res_r = min(c_l2, max(n_sector_read, d_sector_read), prev_res + new_inserts_r)
                        kept_ew = prev_e.entry_warm_bytes if (prev_e is not None and prev_e.version == 0) else 0
                        kept_ew = min(kept_ew, new_res_r)
                        kept_uncred = (
                            max(0, prev_e.uncredited_entry_warm_bytes - entry_warm_hit)
                            if (prev_e is not None and prev_e.version == 0)
                            else 0
                        )
                        kept_uncred = min(kept_uncred, kept_ew)
                        kept_dirty = min(new_res_r, int(prev_e.dirty_bytes)) if prev_e is not None else 0
                        eff_ver_r = (
                            int(acc.access_relation.allocation_version)
                            if (acc.access_relation is not None and prev_e is None)
                            else cur_versions.get(phys_id, prev_e.version if prev_e is not None else 0)
                        )
                        updated_e = L2CacheEntry(
                            phys_id=phys_id,
                            version=eff_ver_r,
                            resident_bytes=new_res_r,
                            entry_warm_bytes=kept_ew,
                            uncredited_entry_warm_bytes=kept_uncred,
                            allocated_bytes=max(n_sector_read, new_res_r),
                            role=role,
                            cache_domain_id=dom_id,
                            recency_epoch=this_epoch,
                            dirty_bytes=kept_dirty,
                            write_policy=prev_e.write_policy if prev_e is not None else "clean",
                            resident_sector_intervals=merged_ivs_r,
                            sector_bytes=read_sec,
                        )
                        next_candidates = other_entries + ([updated_e] if new_res_r > 0 else [])
                        lru_entries, evicted_r, evicted_dirty_r = _evict_lru_entries_to_capacity(next_candidates, c_l2)
                        acc_replacements += evicted_r
                        cur_replacements += evicted_r
                        if evicted_dirty_r > 0:
                            acc_dirty_wb += evicted_dirty_r
                            cur_dirty_wb += evicted_dirty_r
                            hbm_w += float(evicted_dirty_r)

            elif acc.direction in ("write", "rmw"):
                new_ver = (
                    max(cur_versions.get(phys_id, 0) + 1, int(acc.access_relation.allocation_version))
                    if acc.access_relation is not None
                    else (cur_versions.get(phys_id, 0) + 1)
                )
                cur_versions[phys_id] = new_ver
                if write_pol == "default":
                    unresolved_default_writes = True

                if c_l2 <= 0:
                    if write_pol == "write_back":
                        hbm_w = x_w
                    lru_entries = []
                elif int(round(x_w)) > c_l2 and d_sector_write >= c_l2:
                    write_stream_inserts = max(d_sector_write, int(round(x_w)))
                    evicted_w = max(0, (other_occ + prev_res) + max(0, write_stream_inserts - prev_res) - c_l2)
                    other_dirty_ev = sum(max(0, int(e.dirty_bytes)) for e in other_entries)
                    acc_replacements += evicted_w
                    cur_replacements += evicted_w
                    if write_pol == "write_back":
                        prev_dirty_here = max(0, int(prev_e.dirty_bytes)) if prev_e is not None else 0
                        total_dirty_created = prev_dirty_here + max(0, int(round(x_w)))
                        self_flushed_dirty = max(0, total_dirty_created - c_l2)
                        wb_flush = other_dirty_ev + self_flushed_dirty
                        acc_dirty_wb += wb_flush
                        cur_dirty_wb += wb_flush
                        hbm_w = float(wb_flush)
                        res_dirty_w = min(c_l2, total_dirty_created)
                    elif write_pol == "write_through":
                        if other_dirty_ev > 0:
                            acc_dirty_wb += other_dirty_ev
                            cur_dirty_wb += other_dirty_ev
                            hbm_w += float(other_dirty_ev)
                        res_dirty_w = 0
                    else:
                        # Default streaming overflow > C_L2 flushes overflowing dirty lines
                        wb_stream = max(0, int(round(x_w))) + other_dirty_ev
                        acc_dirty_wb += wb_stream
                        cur_dirty_wb += wb_stream
                        if other_dirty_ev > 0:
                            hbm_w += float(other_dirty_ev)
                        res_dirty_w = 0
                    lru_entries = [
                        L2CacheEntry(
                            phys_id=phys_id,
                            version=new_ver,
                            resident_bytes=c_l2,
                            entry_warm_bytes=0,
                            uncredited_entry_warm_bytes=0,
                            allocated_bytes=max(n_sector_write, c_l2),
                            role=role,
                            cache_domain_id=dom_id,
                            recency_epoch=this_epoch,
                            dirty_bytes=res_dirty_w,
                            write_policy=write_pol,
                            resident_sector_intervals=(),
                            sector_bytes=read_sec,
                        )
                    ]
                else:
                    # Overwriting phys_id in L2 invalidates obsolete entry warmth (entry_warm_bytes = 0)
                    # and NEVER charges dirty_writeback_bytes unless dirty lines are actually evicted!
                    new_res_w = min(c_l2, max(prev_res, _align_up_sector_bytes(d_sector_write, read_sec)))
                    acc_sec_ivs_w = _derive_access_physical_sector_intervals(
                        acc,
                        read_sec,
                        _align_up_sector_bytes(d_sector_write, read_sec),
                    )
                    if acc_sec_ivs_w and (prev_e is None or prev_res <= _count_sector_intervals(acc_sec_ivs_w) * read_sec):
                        merged_ivs_w = acc_sec_ivs_w
                    elif acc_sec_ivs_w and prev_e is not None and prev_e.resident_sector_intervals and prev_e.sector_bytes == read_sec:
                        merged_ivs_w = _merge_sector_intervals(list(prev_e.resident_sector_intervals) + list(acc_sec_ivs_w))
                        new_res_w = min(c_l2, _count_sector_intervals(merged_ivs_w) * read_sec)
                    else:
                        merged_ivs_w = ()
                    if write_pol == "write_back":
                        prev_dirty_here = max(0, int(prev_e.dirty_bytes)) if prev_e is not None else 0
                        new_dirty_w = min(new_res_w, max(prev_dirty_here, _align_up_sector_bytes(d_sector_write, write_sec)))
                    else:
                        new_dirty_w = 0
                    updated_w = L2CacheEntry(
                        phys_id=phys_id,
                        version=new_ver,
                        resident_bytes=new_res_w,
                        entry_warm_bytes=0,
                        uncredited_entry_warm_bytes=0,
                        allocated_bytes=max(n_sector_write, new_res_w),
                        role=role,
                        cache_domain_id=dom_id,
                        recency_epoch=this_epoch,
                        dirty_bytes=new_dirty_w,
                        write_policy=write_pol,
                        resident_sector_intervals=merged_ivs_w,
                        sector_bytes=read_sec,
                    )
                    next_candidates_w = other_entries + ([updated_w] if new_res_w > 0 else [])
                    lru_entries, evicted_w, evicted_dirty_w = _evict_lru_entries_to_capacity(next_candidates_w, c_l2)
                    acc_replacements += evicted_w
                    cur_replacements += evicted_w
                    if evicted_dirty_w > 0:
                        acc_dirty_wb += evicted_dirty_w
                        cur_dirty_wb += evicted_dirty_w
                        hbm_w += float(evicted_dirty_w)

        acd = AccessCacheDemand(
            access_id=acc.access_id,
            phys_id=phys_id,
            bypasses_l2=bypasses_l2,
            is_cache_resident_read=is_cache_resident_read,
            u_r_full=u_r,
            u_w_full=u_w,
            u_cold_r_full=u_cold_r,
            u_hot_r_full=u_hot_r,
            x_r_full=x_r,
            x_w_full=x_w,
            x_resident_hit_full=x_resident_hit,
            hbm_r_full=hbm_r,
            hbm_w_full=hbm_w,
            l2_hit_r_full=l2_hit_r,
            hot_ws_bytes=hot_ws,
            ws_bytes=ws_bytes,
            ws_mode=ws_mode,
            entry_warm_hit_bytes=entry_warm_hit,
            dirty_writeback_bytes=acc_dirty_wb,
            replacement_bytes=acc_replacements,
        )
        by_index_list.append(acd)
        by_access_map[acc.access_id] = acd

    if (ctx.cache_protocol or "").strip().lower() == "cold_uncached":
        lru_entries = []

    next_state = replace(
        cache_state,
        entries=tuple(lru_entries),
        applied_entry_warm_by_phys=MappingProxyType(cur_applied_entry),
        version_by_phys=MappingProxyType(cur_versions),
        cumulative_replacement_bytes=cur_replacements,
        dirty_writeback_bytes=cur_dirty_wb,
        next_recency_epoch=cur_epoch,
        tracks_intra_invocation_aliases=residency_enabled and not cache_state.carries_cross_phase_residency,
        has_unresolved_default_writes=unresolved_default_writes,
    )
    phase_demand = PhaseCacheDemand(
        by_index=tuple(by_index_list),
        by_access_id=MappingProxyType(by_access_map),
        entry_warm_applied_by_phys=MappingProxyType(phase_entry_warm_applied),
        total_entry_warm_applied_bytes=sum(phase_entry_warm_applied.values()),
        total_resident_hit_sector_bytes=total_res_hit_sec,
        dirty_writeback_bytes_delta=max(0, cur_dirty_wb - start_dirty_wb),
        replacement_bytes_delta=max(0, cur_replacements - start_replacements),
    )
    return next_state, phase_demand


def materialize_l2_cache_interface(
    final_cache_state: L2CacheState,
    *,
    device_id: Any = "gpu:0",
) -> L2CacheInterface:
    """Derive Stage-2 `L2CacheInterface` directly from the authoritative `L2CacheState`."""
    c_l2 = max(0, int(final_cache_state.l2_capacity_bytes))
    entry_total_warm = sum(int(v) for v in final_cache_state.initial_entry_warm_by_phys.values())
    surviving_entry_warm = sum(int(e.entry_warm_bytes) for e in final_cache_state.entries)
    eviction_cap = min(entry_total_warm, c_l2) if c_l2 > 0 else 0
    l2_eviction_bytes = max(0, min(eviction_cap, entry_total_warm - surviving_entry_warm))

    applied_map = {
        str(k): int(v)
        for k, v in final_cache_state.applied_entry_warm_by_phys.items()
        if int(v) > 0
    }

    cache_dom_id = f"{device_id}:l2"
    surviving_regions_list: List[L2ResidentRegion] = []
    output_warm_by_alloc: Dict[str, int] = {}

    for e in final_cache_state.entries:
        rb = min(c_l2, int(e.resident_bytes)) if c_l2 > 0 else 0
        if rb <= 0 or e.role == "scratch" or e.phys_id in final_cache_state.scratch_phys_ids:
            continue

        is_actual_output = (
            e.phys_id in final_cache_state.output_phys_ids
            and e.phys_id not in final_cache_state.input_only_phys_ids
        )
        if is_actual_output or e.phys_id in final_cache_state.state_phys_ids or e.version > 0:
            surv_status = "newly_resident_output"
        elif e.entry_warm_bytes > 0:
            surv_status = "survived_entry_warm"
        else:
            surv_status = "newly_resident_input"

        cache_dom_id_entry = e.cache_domain_id if (e.cache_domain_id and ":" in e.cache_domain_id and e.cache_domain_id != "l2:0") else cache_dom_id
        n_cap_full = max(rb, int(e.allocated_bytes), int(final_cache_state.alloc_bytes_by_phys.get(e.phys_id, rb)))
        surviving_regions_list.append(
            L2ResidentRegion(
                allocation_id=e.phys_id,
                version=int(e.version),
                cache_domain_id=cache_dom_id_entry,
                region_desc={
                    "role": e.role,
                    "allocated_bytes": n_cap_full,
                    "resident_fraction": min(1.0, float(rb) / float(max(1, n_cap_full))),
                    "write_policy": e.write_policy,
                    "dirty_bytes": int(e.dirty_bytes),
                },
                resident_bytes=rb,
                survival_status=surv_status,
            )
        )
        # output_l2_warm_bytes contains ONLY actual operator outputs — NEVER read-only inputs!
        if is_actual_output:
            output_warm_by_alloc[e.phys_id] = output_warm_by_alloc.get(e.phys_id, 0) + rb

    return L2CacheInterface(
        input_l2_warm_bytes_applied=applied_map,
        l2_eviction_bytes=l2_eviction_bytes,
        output_l2_warm_bytes=output_warm_by_alloc,
        surviving_regions=tuple(surviving_regions_list),
        cumulative_replacement_bytes=max(0, int(final_cache_state.cumulative_replacement_bytes)),
        dirty_writeback_bytes=max(0, int(final_cache_state.dirty_writeback_bytes)),
        coverage_status="inferred",
    )


def _is_true_pointer_chase(acc: MemoryAccess) -> bool:
    """Return True strictly for serial pointer-chase dependencies (never for `indexed_lookup`)."""
    if acc.address_dependency_kind == "pointer_chase":
        return True
    if acc.address_dependency_kind == "indexed_lookup":
        return False
    return bool(acc.dependency_group)


@dataclass(frozen=True)
class MemoryServiceEstimate:
    """Compact summary of memory traffic by hierarchy level."""

    dram_bytes: int
    l2_bytes: int
    shared_bytes: int
    service_time_us: float


def _dedup_ids(items: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _require_wave_width(hw: Union[HardwareProfile, CompiledProfile]) -> int:
    if isinstance(hw, CompiledProfile):
        ww = hw.wave_width
    else:
        ww = hw.wave_width or 0
    if isinstance(ww, bool) or ww < 1:
        raise ValueError("HardwareProfile.wave_width must be a positive integer")
    return int(ww)


def _require_cu_count(hw: Union[HardwareProfile, CompiledProfile]) -> int:
    if isinstance(hw, CompiledProfile):
        cu = hw.cu_count
    else:
        cu = hw.compute_unit_count or 0
    if isinstance(cu, bool) or cu < 1:
        raise ValueError("HardwareProfile.compute_unit_count must be a positive integer")
    return int(cu)


def _require_transaction_sectors(hw: Union[HardwareProfile, CompiledProfile]) -> Tuple[int, int, List[str]]:
    comp = ensure_compiled_profile(hw)
    if comp.read_sector_bytes is None or comp.write_sector_bytes is None:
        raise ValueError("HardwareProfile.refinements.transaction_model is missing or unsupported")
    return comp.read_sector_bytes, comp.write_sector_bytes, list(comp.transaction_evidence_ids)


def _extract_curve_rows(val: Any) -> Tuple[Mapping[str, Any], ...]:
    if isinstance(val, CurvePayload):
        return tuple(r for r in val.rows if isinstance(r, Mapping))
    if isinstance(val, Mapping):
        if "rows" in val and isinstance(val["rows"], (list, tuple)):
            return tuple(r for r in val["rows"] if isinstance(r, Mapping))
        sub = val.get("curve")
        if isinstance(sub, CurvePayload):
            return tuple(r for r in sub.rows if isinstance(r, Mapping))
        if isinstance(sub, Mapping) and "rows" in sub:
            return tuple(r for r in sub["rows"] if isinstance(r, Mapping))
    return ()


def _interp_1d(xs: Sequence[float], ys: Sequence[float], xq: float) -> float:
    """Monotone-domain 1D piecewise-linear interpolation clamped at boundaries."""
    if not xs:
        return 0.0
    if len(xs) == 1 or xq <= xs[0]:
        return float(ys[0])
    if xq >= xs[-1]:
        return float(ys[-1])
    for i in range(len(xs) - 1):
        x0, x1 = float(xs[i]), float(xs[i + 1])
        if x0 <= xq <= x1:
            if abs(x1 - x0) < 1e-15:
                return float(ys[i])
            t = (xq - x0) / (x1 - x0)
            return float(ys[i]) * (1.0 - t) + float(ys[i + 1]) * t
    return float(ys[-1])


def _inferred_l2_threshold_bytes(hw: Union[HardwareProfile, CompiledProfile]) -> Optional[float]:
    return ensure_compiled_profile(hw).l2_bandwidth_midpoint_bytes


def _inferred_cache_streaming_plateau_gbps(hw: Union[HardwareProfile, CompiledProfile]) -> Optional[float]:
    return ensure_compiled_profile(hw).cache_streaming_plateau_gbps


def _infer_alignment_offset_bytes(
    access: MemoryAccess,
    explicit_offset: Optional[int],
    sector_period_bytes: Optional[int] = None,
) -> int:
    if explicit_offset is not None:
        if isinstance(explicit_offset, bool) or not isinstance(explicit_offset, int) or explicit_offset < 0:
            raise ValueError(f"alignment_offset_bytes must be a non-negative int, got {explicit_offset!r}")
        return explicit_offset

    m = _OFFSET_POLICY_RE.search(access.cache_policy or "")
    if m:
        return int(m.group(1))

    if sector_period_bytes is not None and sector_period_bytes > 0:
        wave_span = access.active_lanes_per_wave * access.vector_bytes_per_lane
        if (
            access.lane_address_pattern == "contiguous"
            and access.wave_stride_bytes > 0
            and wave_span >= sector_period_bytes
            and (access.wave_stride_bytes % sector_period_bytes) != 0
        ):
            return access.wave_stride_bytes % sector_period_bytes
    return 0


def _infer_working_set_mode(
    working_set_bytes: float,
    hw: HardwareProfile,
    *,
    cache_policy: str = "default",
    cache_protocol: str = "rotate_all",
    explicit_mode: Optional[str] = None,
) -> str:
    """Resolve working-set residence mode while canonicalizing warm/cold cache protocols."""
    if explicit_mode in ("warm", "rotating"):
        return explicit_mode
    if _access_bypasses_l2(cache_policy):
        return "rotating"
    pol = (cache_policy or "").lower()
    if _is_cold_cache_protocol(cache_protocol):
        return "rotating"
    l2_thresh = _inferred_l2_threshold_bytes(hw)
    if l2_thresh is None or working_set_bytes <= 0.0:
        return "rotating"
    if ("warm" in pol or "persistent" in pol) and working_set_bytes <= l2_thresh:
        return "warm"
    if _is_warm_cache_protocol(cache_protocol) and working_set_bytes <= l2_thresh:
        return "warm"
    return "rotating"


def _build_wave_lane_intervals(
    access: MemoryAccess,
    active_lanes: int,
    alignment_offset_bytes: int,
    sector_bytes: int,
) -> List[Tuple[int, int]]:
    """Construct byte intervals `[a_l, a_l + v_l)` for `l in [0, active_lanes)` in one wave."""
    v_l = access.vector_bytes_per_lane
    pat = access.lane_address_pattern
    off = alignment_offset_bytes

    if active_lanes <= 0:
        return []

    if access.is_indirect or pat in ("indirect_gather", "indirect_scatter"):
        k_eff = min(active_lanes, max(1, access.gather_unique_lines_per_wave))
        ll_pat = access.lane_local_pattern
        if ll_pat in ("contiguous", "predicated_partial"):
            lanes_per_base = max(1, math.ceil(active_lanes / float(k_eff)))
            base_pitch = (((lanes_per_base * v_l) // sector_bytes) + 2) * sector_bytes
            intervals_ind: List[Tuple[int, int]] = []
            for lane in range(active_lanes):
                b_idx = lane // lanes_per_base
                loc_l = lane % lanes_per_base
                a0 = off + b_idx * base_pitch + loc_l * v_l
                intervals_ind.append((a0, a0 + v_l))
            return intervals_ind
        if ll_pat == "broadcast":
            lanes_per_base = max(1, math.ceil(active_lanes / float(k_eff)))
            span = access.cta_contiguous_span_bytes
            distinct_local = 1 if span <= v_l else min(lanes_per_base, max(1, span // v_l))
            base_pitch = (((distinct_local * v_l) // sector_bytes) + 2) * sector_bytes
            intervals_ind = []
            for lane in range(active_lanes):
                b_idx = lane // lanes_per_base
                loc_l = (lane % lanes_per_base) % distinct_local
                a0 = off + b_idx * base_pitch + loc_l * v_l
                intervals_ind.append((a0, a0 + v_l))
            return intervals_ind
        if ll_pat in ("strided", "swizzled"):
            lanes_per_base = max(1, math.ceil(active_lanes / float(k_eff)))
            if access.wave_stride_bytes > 0:
                loc_stride = max(v_l, access.wave_stride_bytes // max(1, lanes_per_base))
            elif access.row_pitch_bytes > 0 and k_eff == 1:
                loc_stride = max(v_l, access.row_pitch_bytes)
            else:
                loc_stride = 2 * v_l
            base_pitch = (((lanes_per_base * loc_stride) // sector_bytes) + 2) * sector_bytes
            intervals_ind = []
            for lane in range(active_lanes):
                b_idx = lane // lanes_per_base
                loc_l = lane % lanes_per_base
                a0 = off + b_idx * base_pitch + loc_l * loc_stride
                intervals_ind.append((a0, a0 + v_l))
            return intervals_ind
        if pat == "indirect_scatter" and k_eff == 1 and access.cta_contiguous_span_bytes > v_l:
            span_lanes = min(active_lanes, max(1, access.cta_contiguous_span_bytes // v_l))
            return [
                (off + (lane % span_lanes) * v_l, off + ((lane % span_lanes) + 1) * v_l)
                for lane in range(active_lanes)
            ]
        spacing = max(sector_bytes, v_l)
        return [(off + (lane % k_eff) * spacing, off + (lane % k_eff) * spacing + v_l) for lane in range(active_lanes)]

    if pat == "broadcast":
        span = access.cta_contiguous_span_bytes
        distinct_lanes = 1 if span <= v_l else min(active_lanes, max(1, span // v_l))
        return [(off + (lane % distinct_lanes) * v_l, off + (lane % distinct_lanes) * v_l + v_l) for lane in range(active_lanes)]

    if pat in ("contiguous", "predicated_partial"):
        return [(off + lane * v_l, off + (lane + 1) * v_l) for lane in range(active_lanes)]

    if pat == "swizzled":
        if not (
            0 < access.cta_contiguous_span_bytes < (active_lanes * v_l)
            and access.row_pitch_bytes > access.cta_contiguous_span_bytes
        ):
            return [(off + lane * v_l, off + (lane + 1) * v_l) for lane in range(active_lanes)]

    k_lanes = (
        max(1, min(active_lanes, access.cta_contiguous_span_bytes // v_l))
        if access.cta_contiguous_span_bytes >= v_l
        else 1
    )
    if access.row_pitch_bytes > 0:
        group_pitch = access.row_pitch_bytes
    elif access.wave_stride_bytes > 0:
        if k_lanes == 1:
            group_pitch = max(v_l, access.wave_stride_bytes // max(1, active_lanes))
        else:
            group_pitch = max(k_lanes * v_l, access.wave_stride_bytes)
    else:
        group_pitch = (2 * v_l) if k_lanes == 1 else (k_lanes * v_l)

    intervals: List[Tuple[int, int]] = []
    for lane in range(active_lanes):
        a0 = off + (lane // k_lanes) * group_pitch + (lane % k_lanes) * v_l
        intervals.append((a0, a0 + v_l))
    return intervals


def _union_byte_length_and_sectors(
    intervals: Sequence[Tuple[int, int]],
    sector_bytes: int,
) -> Tuple[int, int, bool]:
    """Return `(unique_bytes, num_sectors, has_partial_sector)` from `[a0, a1)` intervals."""
    if not intervals:
        return 0, 0, False

    ordered = sorted(intervals)
    merged: List[Tuple[int, int]] = []
    cur_lo, cur_hi = ordered[0]
    for lo, hi in ordered[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            merged.append((cur_lo, cur_hi))
            cur_lo, cur_hi = lo, hi
    merged.append((cur_lo, cur_hi))

    unique_bytes = sum(hi - lo for lo, hi in merged)
    sector_covered_bytes: Dict[int, int] = {}
    for lo, hi in merged:
        first_s = lo // sector_bytes
        last_s = (hi - 1) // sector_bytes
        for s_idx in range(first_s, last_s + 1):
            s_lo = max(lo, s_idx * sector_bytes)
            s_hi = min(hi, (s_idx + 1) * sector_bytes)
            sector_covered_bytes[s_idx] = sector_covered_bytes.get(s_idx, 0) + (s_hi - s_lo)

    num_sectors = len(sector_covered_bytes)
    has_partial = any(cov < sector_bytes for cov in sector_covered_bytes.values())
    return unique_bytes, num_sectors, has_partial


def compute_access_transactions(
    access: MemoryAccess,
    hw: Union[HardwareProfile, CompiledProfile],
    *,
    alignment_offset_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute per-wave lane-request bytes `U_j` and sector-union transaction bytes `X_j = N_{j,b} * b`."""
    if not isinstance(access, MemoryAccess):
        raise TypeError("access must be a MemoryAccess")
    comp = ensure_compiled_profile(hw)
    wave_width = _require_wave_width(comp)

    tx_key = (
        comp.profile_digest,
        access.direction,
        access.element_bytes,
        access.vector_bytes_per_lane,
        access.lane_address_pattern,
        access.active_lanes_per_wave,
        access.row_pitch_bytes,
        access.cta_contiguous_span_bytes,
        access.wave_stride_bytes,
        access.cache_policy,
        access.is_indirect,
        access.gather_unique_lines_per_wave,
        access.lane_local_pattern,
        alignment_offset_bytes,
    )
    if alignment_offset_bytes is None or (not isinstance(alignment_offset_bytes, bool) and isinstance(alignment_offset_bytes, int) and alignment_offset_bytes >= 0):
        cached_tx = comp.memo.transactions.get(tx_key)
        if cached_tx is not None:
            return dict(cached_tx)

    active_lanes = min(wave_width, max(0, access.active_lanes_per_wave))
    v_l = access.vector_bytes_per_lane
    u_j = active_lanes * v_l

    if access.direction in ("shared_read", "shared_write"):
        sh_word = max(1, min(4, access.element_bytes))
        offset_b = _infer_alignment_offset_bytes(access, alignment_offset_bytes, sh_word)
        intervals = _build_wave_lane_intervals(access, active_lanes, offset_b, sh_word)
        uniq_b, n_words, has_partial = _union_byte_length_and_sectors(intervals, sh_word)
        x_j = n_words * sh_word
        sh_eids = _dedup_ids(comp.shared_access_profile.get("evidence_ids") or ())
        res_sh = {
            "U_j": u_j,
            "lane_request_bytes": u_j,
            "unique_requested_bytes": uniq_b,
            "N_sectors": n_words,
            "sector_bytes": sh_word,
            "X_j": x_j,
            "transaction_bytes": x_j,
            "amplification_ratio": (x_j / float(u_j)) if u_j > 0 else 1.0,
            "unique_amplification_ratio": (x_j / float(uniq_b)) if uniq_b > 0 else 1.0,
            "has_partial_sector": has_partial,
            "hierarchy_scope": "shared",
            "direction": access.direction,
            "alignment_offset_bytes": offset_b,
            "evidence_ids": tuple(sh_eids),
        }
        comp.memo.put(comp.memo.transactions, tx_key, res_sh)
        return dict(res_sh)

    read_sec, write_sec, eids = _require_transaction_sectors(comp)
    period_b = write_sec if access.direction == "write" else read_sec
    offset_b = _infer_alignment_offset_bytes(access, alignment_offset_bytes, period_b)

    if access.direction == "rmw":
        iv_r = _build_wave_lane_intervals(access, active_lanes, offset_b, read_sec)
        uniq_r, n_sec_r, part_r = _union_byte_length_and_sectors(iv_r, read_sec)
        iv_w = _build_wave_lane_intervals(access, active_lanes, offset_b, write_sec)
        _, n_sec_w, part_w = _union_byte_length_and_sectors(iv_w, write_sec)
        x_r = n_sec_r * read_sec
        x_w = n_sec_w * write_sec
        x_j = x_r + x_w
        res_rmw = {
            "U_j": u_j,
            "lane_request_bytes": u_j,
            "unique_requested_bytes": uniq_r,
            "N_sectors": n_sec_r + n_sec_w,
            "N_read_sectors": n_sec_r,
            "N_write_sectors": n_sec_w,
            "sector_bytes": read_sec,
            "write_sector_bytes": write_sec,
            "X_read_j": x_r,
            "X_write_j": x_w,
            "X_j": x_j,
            "transaction_bytes": x_j,
            "amplification_ratio": (x_j / float(u_j)) if u_j > 0 else 1.0,
            "unique_amplification_ratio": (x_j / float(uniq_r)) if uniq_r > 0 else 1.0,
            "has_partial_sector": part_r or part_w,
            "hierarchy_scope": "global",
            "direction": access.direction,
            "alignment_offset_bytes": offset_b,
            "evidence_ids": tuple(eids),
        }
        comp.memo.put(comp.memo.transactions, tx_key, res_rmw)
        return dict(res_rmw)

    sec_b = write_sec if access.direction == "write" else read_sec
    intervals = _build_wave_lane_intervals(access, active_lanes, offset_b, sec_b)
    uniq_b, n_sec, has_partial = _union_byte_length_and_sectors(intervals, sec_b)
    x_j = n_sec * sec_b
    res_gl = {
        "U_j": u_j,
        "lane_request_bytes": u_j,
        "unique_requested_bytes": uniq_b,
        "N_sectors": n_sec,
        "sector_bytes": sec_b,
        "X_j": x_j,
        "transaction_bytes": x_j,
        "amplification_ratio": (x_j / float(u_j)) if u_j > 0 else 1.0,
        "unique_amplification_ratio": (x_j / float(uniq_b)) if uniq_b > 0 else 1.0,
        "has_partial_sector": has_partial,
        "hierarchy_scope": "global",
        "direction": access.direction,
        "alignment_offset_bytes": offset_b,
        "evidence_ids": tuple(eids),
    }
    comp.memo.put(comp.memo.transactions, tx_key, res_gl)
    return dict(res_gl)


def _find_coprime_stride(n: int) -> int:
    if n <= 1:
        return 1
    cand = max(3, (n * 3) // 7 + 1)
    while math.gcd(cand, n) != 1:
        cand += 1
    return cand


def _decode_cta_task_mapping(
    task: int,
    total_tasks: int,
    num_row_tiles: int,
    num_col_splits: int,
    mapping: str,
    perm_a: int,
    perm_b: int,
    interleave_g: int = 4,
) -> Tuple[int, int]:
    """Map linear task index to `(row_tile, col_split)` under `GridPlan.cta_index_mapping`."""
    t_mod = task % max(1, total_tasks)
    if mapping in ("within_row_fastest", "split_fastest", "linear"):
        return (t_mod // num_col_splits) % num_row_tiles, t_mod % num_col_splits
    if mapping in ("row_fastest", "tile_fastest"):
        return t_mod % num_row_tiles, (t_mod // num_row_tiles) % num_col_splits
    if mapping == "interleaved":
        g = interleave_g if interleave_g > 0 else 4
        if g > num_col_splits:
            g = num_col_splits
        c_full = (num_col_splits // g) * g
        full_tasks = num_row_tiles * c_full
        if t_mod < full_tasks:
            strip_span = num_row_tiles * g
            strip = t_mod // strip_span
            rem = t_mod % strip_span
            return rem // g, strip * g + (rem % g)
        rem = t_mod - full_tasks
        tail_w = max(1, num_col_splits - c_full)
        return rem // tail_w, c_full + (rem % tail_w)
    if mapping == "permuted":
        pi = (perm_a * t_mod + perm_b) % max(1, total_tasks)
        return (pi // num_col_splits) % num_row_tiles, pi % num_col_splits
    return t_mod % num_row_tiles, (t_mod // num_row_tiles) % num_col_splits


def _derive_cta_tile_geometry(
    access: MemoryAccess,
    grid: GridPlan,
    iterations: int = 1,
) -> Dict[str, int]:
    """Derive `(num_row_tiles, num_col_splits, total_tasks, r_tile, c_split_bytes, r_sub, b_span, s_row)`."""
    v_l = max(1, access.vector_bytes_per_lane)
    b_span = (
        access.cta_contiguous_span_bytes
        if access.cta_contiguous_span_bytes > 0
        else max(v_l, access.active_lanes_per_wave * v_l)
    )
    k_lanes = max(1, min(grid.threads_per_cta, b_span // v_l))
    r_sub = max(1, grid.threads_per_cta // k_lanes)

    lts = grid.logical_task_shape
    if len(lts) >= 2:
        num_row_tiles = max(1, int(lts[0]))
        num_col_splits = 1
        for dim in lts[1:]:
            num_col_splits *= max(1, int(dim))
        total_tasks = num_row_tiles * num_col_splits
    else:
        total_tasks = max(1, int(lts[0]))
        s_tmp = access.row_pitch_bytes
        if s_tmp > 0 and access.cta_stride_bytes > 0 and access.cta_stride_bytes < s_tmp:
            num_col_splits = max(1, min(total_tasks, s_tmp // max(1, access.cta_stride_bytes)))
        else:
            num_col_splits = 1
        while total_tasks % num_col_splits != 0 and num_col_splits > 1:
            num_col_splits -= 1
        num_row_tiles = max(1, total_tasks // num_col_splits)

    if access.issued_bytes_per_cta > 0:
        if access.issued_byte_scope == "per_cta_per_iteration":
            tile_bytes = access.issued_bytes_per_cta * max(1, int(iterations))
        elif access.issued_byte_scope == "per_cta_per_phase":
            tile_bytes = access.issued_bytes_per_cta
        else:
            raise ValueError(f"Unsupported MemoryAccess.issued_byte_scope: {access.issued_byte_scope!r}")
    elif access.unique_bytes >= total_tasks:
        tile_bytes = access.unique_bytes // total_tasks
    else:
        tile_bytes = r_sub * b_span

    s_row = (
        access.row_pitch_bytes
        if access.row_pitch_bytes > 0
        else max(b_span * num_col_splits, tile_bytes // max(1, r_sub))
    )

    max_c_split = max(b_span, s_row // max(1, num_col_splits))
    best_c_split: Optional[int] = None
    max_mult = max(1, max_c_split // b_span)
    for mult in range(max_mult, 0, -1):
        cand_c = mult * b_span
        if tile_bytes >= cand_c and (tile_bytes % cand_c) == 0:
            cand_r = tile_bytes // cand_c
            if cand_r >= r_sub and (cand_r % r_sub) == 0:
                best_c_split = cand_c
                break
    if best_c_split is None:
        for mult in range(max_mult, 0, -1):
            cand_c = mult * b_span
            if tile_bytes >= cand_c and (tile_bytes % cand_c) == 0:
                best_c_split = cand_c
                break
    if best_c_split is None:
        best_c_split = max(b_span, (max_c_split // b_span) * b_span)

    r_tile = max(r_sub, tile_bytes // max(1, best_c_split))
    return {
        "num_row_tiles": num_row_tiles,
        "num_col_splits": num_col_splits,
        "total_tasks": total_tasks,
        "r_tile": r_tile,
        "c_split_bytes": best_c_split,
        "r_sub": r_sub,
        "b_span": b_span,
        "s_row": s_row,
        "tile_bytes": tile_bytes,
    }


_DISPERSION_GLOBAL_CACHE: Dict[Tuple[Any, ...], Tuple[Tuple[Tuple[int, float], ...], float]] = {}


def _decode_cta_task_mapping_vec(
    tasks_raw: np.ndarray,
    total_tasks: int,
    num_row_tiles: int,
    num_col_splits: int,
    mapping: str,
    perm_a: int,
    perm_b: int,
    interleave_g: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    t_mod = tasks_raw % max(1, total_tasks)
    if mapping in ("within_row_fastest", "split_fastest", "linear"):
        return (t_mod // num_col_splits) % num_row_tiles, t_mod % num_col_splits
    if mapping in ("row_fastest", "tile_fastest"):
        return t_mod % num_row_tiles, (t_mod // num_row_tiles) % num_col_splits
    if mapping == "interleaved":
        g = interleave_g if interleave_g > 0 else 4
        if g > num_col_splits:
            g = num_col_splits
        c_full = (num_col_splits // g) * g
        full_tasks = num_row_tiles * c_full
        strip_span = max(1, num_row_tiles * g)
        strip = t_mod // strip_span
        rem_full = t_mod % strip_span
        rt_full = rem_full // max(1, g)
        cs_full = strip * g + (rem_full % max(1, g))
        rem_tail = t_mod - full_tasks
        tail_w = max(1, num_col_splits - c_full)
        rt_tail = rem_tail // tail_w
        cs_tail = c_full + (rem_tail % tail_w)
        mask = t_mod < full_tasks
        return np.where(mask, rt_full, rt_tail), np.where(mask, cs_full, cs_tail)
    if mapping == "permuted":
        pi = (perm_a * t_mod + perm_b) % max(1, total_tasks)
        return (pi // num_col_splits) % num_row_tiles, pi % num_col_splits
    return t_mod % num_row_tiles, (t_mod // num_row_tiles) % num_col_splits


def _sorted_run_sum_sq(sorted_bins: np.ndarray) -> float:
    n = int(sorted_bins.shape[0])
    if n <= 1:
        return float(n)
    changes = np.flatnonzero(sorted_bins[1:] != sorted_bins[:-1]) + 1
    if changes.size == 0:
        return float(n) * float(n)
    edges = np.empty(changes.size + 2, dtype=np.int64)
    edges[0] = 0
    edges[1:-1] = changes
    edges[-1] = n
    counts = np.diff(edges).astype(np.float64)
    return float(np.dot(counts, counts))


def _sample_dispersion_and_deltas(
    access: MemoryAccess,
    grid: GridPlan,
    active_ctas: int,
    scales: Sequence[int],
    *,
    iterations: int = 1,
    window_start_cta: Optional[int] = None,
    need_deltas: bool = True,
) -> Tuple[Dict[int, float], float]:
    """Compute multiscale address dispersion `{scale: D_b}` and median `Delta_CTA` bytes."""
    norm_scales = tuple(int(s) for s in scales)
    if any(s <= 0 for s in norm_scales):
        raise ValueError(f"scales must be positive integers, got {scales!r}")

    if active_ctas <= 0 or grid.productive_ctas <= 0:
        return ({s: 1.0 for s in norm_scales}, 0.0)

    disp_cache_key = (
        int(active_ctas),
        norm_scales,
        int(iterations),
        window_start_cta,
        bool(need_deltas),
        grid.threads_per_cta,
        grid.launched_ctas,
        grid.productive_ctas,
        grid.logical_task_shape,
        grid.cta_index_mapping,
        access.vector_bytes_per_lane,
        access.cta_contiguous_span_bytes,
        access.active_lanes_per_wave,
        access.row_pitch_bytes,
        access.cta_stride_bytes,
        access.issued_bytes_per_cta,
        access.issued_byte_scope,
        access.unique_bytes,
        access.independent_load_groups,
    )
    cached_disp = _DISPERSION_GLOBAL_CACHE.get(disp_cache_key)
    if cached_disp is not None:
        return dict(cached_disp[0]), cached_disp[1]

    geom = _derive_cta_tile_geometry(access, grid, iterations=iterations)
    total_tasks = geom["total_tasks"]
    num_row_tiles = geom["num_row_tiles"]
    num_col_splits = geom["num_col_splits"]
    r_tile = geom["r_tile"]
    c_split_bytes = geom["c_split_bytes"]
    r_sub = geom["r_sub"]
    b_span = geom["b_span"]
    s_row = geom["s_row"]
    q_groups = max(1, access.independent_load_groups)
    sub_cols = max(1, c_split_bytes // max(1, b_span))

    perm_a = _find_coprime_stride(total_tasks)
    perm_b = min(17, max(0, total_tasks - 1))

    eff_prod = grid.productive_ctas if grid.productive_ctas > 0 else total_tasks
    win_len = max(1, min(int(active_ctas), total_tasks, grid.launched_ctas, eff_prod))

    if window_start_cta is not None:
        ws0_clamped = min(max(0, int(window_start_cta)), max(0, total_tasks - win_len))
        win_starts: List[int] = [ws0_clamped]
    else:
        win_starts = [0]
        if total_tasks >= 2 * win_len:
            win_starts.append((total_tasks - win_len) // 2)
            win_starts.append(total_tasks - win_len)

    local_row_offs: List[int] = []
    local_col_offs: List[int] = []
    for q in range(q_groups):
        c_sub = q % sub_cols
        r_sub_idx = q // sub_cols
        col_off_q = c_sub * b_span
        for r_loc in range(r_sub):
            row_off = r_sub_idx * r_sub + r_loc
            if r_tile > 0 and row_off >= r_tile:
                row_off = row_off % r_tile
            local_row_offs.append(row_off)
            local_col_offs.append(col_off_q)

    row_offs_arr = np.asarray(local_row_offs, dtype=np.int64)
    col_offs_arr = np.asarray(local_col_offs, dtype=np.int64)
    base_idx_arr = np.arange(win_len, dtype=np.int64)

    sum_disp: Dict[int, float] = {s: 0.0 for s in norm_scales}
    delta_chunks: List[np.ndarray] = []

    for ws0 in win_starts:
        tasks = ws0 + base_idx_arr
        rt_arr, cs_arr = _decode_cta_task_mapping_vec(
            tasks,
            total_tasks,
            num_row_tiles,
            num_col_splits,
            grid.cta_index_mapping,
            perm_a,
            perm_b,
        )
        tile_row_base = rt_arr * r_tile
        tile_col_base = cs_arr * c_split_bytes
        if need_deltas and win_len > 1:
            cta_base = tile_row_base * s_row + tile_col_base
            delta_chunks.append(np.abs(np.diff(cta_base)))

        seg_starts = (
            (tile_row_base[:, None] + row_offs_arr[None, :]) * s_row
            + (tile_col_base[:, None] + col_offs_arr[None, :])
        ).ravel()
        n_seg = int(seg_starts.shape[0])
        win_bytes = float(n_seg) * float(b_span)

        if win_bytes > 0.0 and b_span > 0:
            inv_n2 = 1.0 / (float(n_seg) * float(n_seg))
            inv_wb2 = 1.0 / (win_bytes * win_bytes)
            seg_end_m1 = seg_starts + (b_span - 1)
            s_min_val = int(seg_starts.min())
            s_max_val = int(seg_end_m1.max())
            s_sorted: Optional[np.ndarray] = None
            s_sorted_end_m1: Optional[np.ndarray] = None

            for sc in norm_scales:
                b_min = s_min_val // sc
                b_max = s_max_val // sc
                bin_span = b_max - b_min
                if bin_span == 0:
                    sum_sq = 1.0
                elif bin_span <= 524288:
                    # Linear-time O(N) C histogram without sorting!
                    b0 = seg_starts // sc
                    b1 = seg_end_m1 // sc
                    if np.array_equal(b0, b1):
                        cnts = np.bincount(b0 - b_min).astype(np.float64)
                        sum_sq = float(np.dot(cnts, cnts)) * inv_n2
                    elif b_span <= sc:
                        straddle = b1 > b0
                        b0_non = b0[~straddle] - b_min
                        s_str = seg_starts[straddle]
                        b0_str = b0[straddle]
                        b1_str = b1[straddle]
                        boundary = b1_str * sc
                        w_left = (boundary - s_str).astype(np.float64)
                        w_right = ((s_str + b_span) - boundary).astype(np.float64)
                        bins_comb = np.concatenate((b0_non, b0_str - b_min, b1_str - b_min))
                        weights_comb = np.concatenate(
                            (np.full(b0_non.shape[0], float(b_span), dtype=np.float64), w_left, w_right)
                        )
                        bin_sums = np.bincount(bins_comb, weights=weights_comb)
                        sum_sq = float(np.dot(bin_sums, bin_sums)) * inv_wb2
                    elif (b_span % sc) == 0 and bool(np.all((seg_starts % sc) == 0)):
                        k_bins = b_span // sc
                        all_bins = ((b0 - b_min)[:, None] + np.arange(k_bins, dtype=np.int64)[None, :]).ravel()
                        cnts = np.bincount(all_bins).astype(np.float64)
                        sum_sq = float(np.dot(cnts, cnts)) * (float(sc) * float(sc)) * inv_wb2
                    else:
                        s_map_b: Dict[int, int] = {}
                        for seg_s in seg_starts.tolist():
                            seg_e = seg_s + b_span
                            sb0 = seg_s // sc
                            sb1 = (seg_e - 1) // sc
                            if sb0 == sb1:
                                s_map_b[sb0] = s_map_b.get(sb0, 0) + b_span
                            else:
                                for b_idx in range(sb0, sb1 + 1):
                                    lo = max(seg_s, b_idx * sc)
                                    hi = min(seg_e, (b_idx + 1) * sc)
                                    s_map_b[b_idx] = s_map_b.get(b_idx, 0) + (hi - lo)
                        sum_sq = sum(float(v) * float(v) for v in s_map_b.values()) * inv_wb2
                else:
                    if s_sorted is None:
                        s_sorted = np.sort(seg_starts)
                        s_sorted_end_m1 = s_sorted + (b_span - 1)
                    assert s_sorted_end_m1 is not None
                    b0 = s_sorted // sc
                    b1 = s_sorted_end_m1 // sc
                    if np.array_equal(b0, b1):
                        sum_sq = _sorted_run_sum_sq(b0) * inv_n2
                    elif (b_span % sc) == 0 and bool(np.all((s_sorted % sc) == 0)):
                        k_bins = b_span // sc
                        all_bins = (b0[:, None] + np.arange(k_bins, dtype=np.int64)[None, :]).ravel()
                        all_bins_sorted = np.sort(all_bins)
                        sum_sq = _sorted_run_sum_sq(all_bins_sorted) * (float(sc) * float(sc)) * inv_wb2
                    elif b_span <= sc:
                        straddle_mask = b1 > b0
                        s_str = s_sorted[straddle_mask]
                        b0_str = b0[straddle_mask]
                        b1_str = b1[straddle_mask]
                        boundary = b1_str * sc
                        w_left = boundary - s_str
                        w_right = (s_str + b_span) - boundary
                        b0_non = b0[~straddle_mask]
                        w_non = np.full(b0_non.shape[0], b_span, dtype=np.int64)
                        bins_all = np.concatenate((b0_non, b0_str, b1_str))
                        weights_all = np.concatenate((w_non, w_left, w_right)).astype(np.float64)
                        if bins_all.shape[0] == 0:
                            sum_sq = 0.0
                        else:
                            order = np.argsort(bins_all, kind="mergesort")
                            bins_ord = bins_all[order]
                            weights_ord = weights_all[order]
                            diffs_b = np.flatnonzero(bins_ord[1:] != bins_ord[:-1]) + 1
                            group_starts = np.empty(diffs_b.shape[0] + 1, dtype=np.int64)
                            group_starts[0] = 0
                            if diffs_b.shape[0] > 0:
                                group_starts[1:] = diffs_b
                            bin_sums = np.add.reduceat(weights_ord, group_starts)
                            sum_sq = float(np.dot(bin_sums, bin_sums)) * inv_wb2
                    else:
                        s_map: Dict[int, int] = {}
                        for seg_s in s_sorted.tolist():
                            seg_e = seg_s + b_span
                            sb0 = seg_s // sc
                            sb1 = (seg_e - 1) // sc
                            if sb0 == sb1:
                                s_map[sb0] = s_map.get(sb0, 0) + b_span
                            else:
                                for b_idx in range(sb0, sb1 + 1):
                                    lo = max(seg_s, b_idx * sc)
                                    hi = min(seg_e, (b_idx + 1) * sc)
                                    s_map[b_idx] = s_map.get(b_idx, 0) + (hi - lo)
                        sum_sq = sum(float(v) * float(v) for v in s_map.values()) * inv_wb2
                sum_disp[sc] += (1.0 / sum_sq) if sum_sq > 0.0 else 1.0
        else:
            for sc in norm_scales:
                sum_disp[sc] += 1.0

    inv_w = 1.0 / float(len(win_starts))
    disp_out = {sc: sum_disp[sc] * inv_w for sc in norm_scales}

    if need_deltas and delta_chunks:
        all_d = np.sort(np.concatenate(delta_chunks))
        n_d = int(all_d.shape[0])
        mid = n_d // 2
        if n_d % 2 == 1:
            med_delta = float(all_d[mid])
        else:
            med_delta = 0.5 * (float(all_d[mid - 1]) + float(all_d[mid]))
    else:
        med_delta = 0.0

    if len(_DISPERSION_GLOBAL_CACHE) >= 16384:
        _DISPERSION_GLOBAL_CACHE.clear()
    _DISPERSION_GLOBAL_CACHE[disp_cache_key] = (tuple(disp_out.items()), med_delta)
    return disp_out, med_delta


def compute_multiscale_dispersion(
    access: MemoryAccess,
    grid: GridPlan,
    active_ctas: int,
    scales: Tuple[int, ...] = (128, 2048, 8192, 65536),
    *,
    iterations: int = 1,
    cohort_start_cta: Optional[int] = None,
) -> Dict[int, float]:
    """Sample active CTA window under `grid.cta_index_mapping` and return `{scale: D_b}`."""
    if not isinstance(access, MemoryAccess):
        raise TypeError("access must be a MemoryAccess")
    if not isinstance(grid, GridPlan):
        raise TypeError("grid must be a GridPlan")
    if isinstance(active_ctas, bool) or not isinstance(active_ctas, int) or active_ctas < 0:
        raise ValueError(f"active_ctas must be a non-negative int, got {active_ctas!r}")
    disp, _ = _sample_dispersion_and_deltas(
        access,
        grid,
        active_ctas,
        scales,
        iterations=iterations,
        window_start_cta=cohort_start_cta,
        need_deltas=False,
    )
    return disp


def derive_locality_descriptors(
    access: MemoryAccess,
    grid: GridPlan,
    residency: ResidencyResult,
    hw: Union[HardwareProfile, CompiledProfile],
    *,
    useful_bytes: Optional[float] = None,
    working_set_mode: Optional[str] = None,
    cache_protocol: str = "rotate_all",
    scales: Tuple[int, ...] = (128, 2048, 8192, 65536),
    iterations: int = 1,
    cohort_start_cta: Optional[int] = None,
) -> Dict[str, Any]:
    """Derive locality descriptors `(W, Q, B_span, S_row, D_b, WS)` for P33."""
    comp = ensure_compiled_profile(hw)
    cu_count = _require_cu_count(comp)
    wave_width = _require_wave_width(comp)
    waves_per_cta = math.ceil(grid.threads_per_cta / wave_width)
    max_res_ctas = cu_count * residency.effective_blocks_per_cu
    eff_prod = grid.productive_ctas if grid.productive_ctas > 0 else grid.launched_ctas
    active_ctas = min(grid.launched_ctas, eff_prod, max_res_ctas)
    active_waves = active_ctas * waves_per_cta

    geom = _derive_cta_tile_geometry(access, grid, iterations=iterations)
    req_scales = tuple(sorted(set(scales) | {128, 2048, 8192, 65536}))
    disp_all, med_delta = _sample_dispersion_and_deltas(
        access,
        grid,
        active_ctas,
        req_scales,
        iterations=iterations,
        window_start_cta=cohort_start_cta,
    )
    disp_req = {s: disp_all[s] for s in scales}

    per_cta_phase_issued = (
        access.issued_bytes_per_cta * max(1, int(iterations))
        if access.issued_byte_scope == "per_cta_per_iteration"
        else access.issued_bytes_per_cta
    )
    ws_val = (
        float(useful_bytes)
        if useful_bytes is not None
        else float(
            access.unique_bytes
            if access.unique_bytes > 0
            else per_cta_phase_issued * max(1, grid.productive_ctas)
        )
    )
    ws_mode = _infer_working_set_mode(
        ws_val,
        hw,
        cache_policy=access.cache_policy,
        cache_protocol=cache_protocol,
        explicit_mode=working_set_mode,
    )
    b_span = (
        access.cta_contiguous_span_bytes
        if access.cta_contiguous_span_bytes > 0
        else access.active_lanes_per_wave * access.vector_bytes_per_lane
    )

    return {
        "working_set_mode": ws_mode,
        "useful_bytes": ws_val,
        "WS": ws_val,
        "tile_bytes": geom["tile_bytes"],
        "active_ctas_device": active_ctas,
        "active_waves_device": active_waves,
        "W": active_waves,
        "load_groups_q": access.independent_load_groups,
        "Q": access.independent_load_groups,
        "cta_span_bytes": b_span,
        "B_span": b_span,
        "row_pitch_bytes": access.row_pitch_bytes,
        "S_row": access.row_pitch_bytes,
        "D_b": disp_req,
        "D_128B": disp_all[128],
        "D_2KiB": disp_all[2048],
        "D_8KiB": disp_all[8192],
        "D_64KiB": disp_all[65536],
        "delta_cta_median_bytes": med_delta,
    }


def _solve_linear_system(mat: List[List[float]], rhs: List[float]) -> List[float]:
    """Pure-Python Gaussian elimination with partial pivoting."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-15:
            continue
        inv_d = 1.0 / diag
        for j in range(col, n + 1):
            aug[col][j] *= inv_d
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _p33_feature_vector(
    *,
    working_set_mode: str,
    useful_bytes: float,
    active_waves_device: float,
    load_groups_q: float,
    cta_span_bytes: float,
    row_pitch_bytes: float,
    d_2kib: float,
    d_8kib: float,
    d_64kib: float,
) -> List[float]:
    wq = max(1.0, float(active_waves_device) * float(load_groups_q))
    d2k = max(1.0, float(d_2kib))
    d8k = max(1.0, float(d_8kib))
    d64k = max(1.0, float(d_64kib))
    return [
        1.0 if working_set_mode == "warm" else 0.0,
        math.log2(max(1.0, float(useful_bytes))),
        math.log2(max(1.0, float(active_waves_device))),
        math.log2(max(1.0, float(load_groups_q))),
        math.log2(max(1.0, float(cta_span_bytes))),
        math.log2(max(1.0, float(row_pitch_bytes))),
        math.log2(d2k / wq),
        math.log2(d8k / wq),
        math.log2(d64k / wq),
    ]


def _get_compiled_p33_model(hw: Union[HardwareProfile, CompiledProfile]) -> CompiledP33Surface:
    """Return pre-compiled immutable P33 surface from `CompiledProfile`."""
    comp = ensure_compiled_profile(hw)
    if comp.p33 is None:
        raise ValueError(comp.p33_error or "HardwareProfile.core['memory_concurrency_curve'] is unavailable or unsupported")
    return comp.p33


def _local_linear_ridge_eval_scalar_reference(
    z_train: Sequence[Sequence[float]],
    y_train: Sequence[float],
    z_query: Sequence[float],
    hc: float,
    hl: float,
    ridge: float,
    weight_eps: float = 1e-12,
    intercept_eps: float = 1e-12,
) -> Tuple[float, float, int, Optional[int]]:
    """Reference scalar local-linear ridge evaluator retained for exact numerical equivalence testing."""
    dim = len(z_query)
    p = dim
    inv_2hc2 = 1.0 / (2.0 * hc * hc)
    inv_2hl2 = 1.0 / (2.0 * hl * hl)
    xtwx = [[0.0] * p for _ in range(p)]
    xtwy = [0.0] * p
    min_dist_sq = float("inf")
    nearest_idx: Optional[int] = None
    peer_count = 0

    for k, zk in enumerate(z_train):
        if zk[0] != z_query[0]:
            continue
        peer_count += 1
        diffs = [zk[j] - z_query[j] for j in range(1, dim)]
        raw_d2 = sum(df * df for df in diffs)
        if raw_d2 < min_dist_sq:
            min_dist_sq = raw_d2
            nearest_idx = k
        d2_conc = sum(df * df for df in diffs[:3]) * inv_2hc2
        d2_loc = sum(df * df for df in diffs[3:]) * inv_2hl2 if len(diffs) > 3 else 0.0
        w = math.exp(-(d2_conc + d2_loc)) + weight_eps
        basis = [1.0] + diffs
        yk = y_train[k]
        for a in range(p):
            wa = w * basis[a]
            xtwy[a] += wa * yk
            for b_idx in range(a, p):
                xtwx[a][b_idx] += wa * basis[b_idx]

    for a in range(p):
        for b_idx in range(a):
            xtwx[a][b_idx] = xtwx[b_idx][a]
        xtwx[a][a] += ridge if a >= 1 else intercept_eps

    beta = _solve_linear_system(xtwx, xtwy)
    min_dist = math.sqrt(min_dist_sq) if math.isfinite(min_dist_sq) else float("inf")
    return beta[0], min_dist, peer_count, nearest_idx


def _local_linear_ridge_eval_mode_arrays(
    z_rest: np.ndarray,
    y: np.ndarray,
    z_q_rest: np.ndarray,
    inv_2hc2: float,
    inv_2hl2: float,
    ridge: float,
    weight_eps: float = 1e-12,
    intercept_eps: float = 1e-12,
) -> Tuple[float, float, int, Optional[int]]:
    """Vectorized FP64 local-linear ridge solve over pre-grouped per-mode `(z_rest, y)` matrices."""
    n_m = int(z_rest.shape[0])
    if n_m == 0:
        return 0.0, float("inf"), 0, None

    diffs = z_rest - z_q_rest
    raw_d2 = np.einsum("ij,ij->i", diffs, diffs)
    nearest_local_idx = int(np.argmin(raw_d2))
    min_dist_sq = float(raw_d2[nearest_local_idx])
    min_dist = math.sqrt(min_dist_sq) if math.isfinite(min_dist_sq) else float("inf")

    d2_conc = np.einsum("ij,ij->i", diffs[:, :3], diffs[:, :3]) * inv_2hc2
    if diffs.shape[1] > 3:
        d2_loc = np.einsum("ij,ij->i", diffs[:, 3:], diffs[:, 3:]) * inv_2hl2
        w = np.exp(-(d2_conc + d2_loc)) + weight_eps
    else:
        w = np.exp(-d2_conc) + weight_eps

    dim = int(diffs.shape[1]) + 1
    b_mat = np.empty((n_m, dim), dtype=np.float64)
    b_mat[:, 0] = 1.0
    b_mat[:, 1:] = diffs
    bw_mat = b_mat * w[:, None]
    xtwx = bw_mat.T @ b_mat
    xtwy = bw_mat.T @ y
    xtwx[0, 0] += intercept_eps
    if dim > 1:
        diag_idx = np.arange(1, dim)
        xtwx[diag_idx, diag_idx] += ridge

    try:
        beta = np.linalg.solve(xtwx, xtwy)
        pred_ln = float(beta[0])
    except np.linalg.LinAlgError:
        beta_fb = _solve_linear_system(xtwx.tolist(), xtwy.tolist())
        pred_ln = float(beta_fb[0])

    return pred_ln, min_dist, n_m, nearest_local_idx


def _local_linear_ridge_eval(
    z_train: Sequence[Sequence[float]],
    y_train: Sequence[float],
    z_query: Sequence[float],
    hc: float,
    hl: float,
    ridge: float,
    weight_eps: float = 1e-12,
    intercept_eps: float = 1e-12,
) -> Tuple[float, float, int, Optional[int]]:
    """Vectorized FP64 local-linear ridge surface evaluator returning `(pred_ln_bw, min_z_dist, peer_count, nearest_idx)`."""
    z_arr = np.asarray(z_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64)
    zq_arr = np.asarray(z_query, dtype=np.float64)
    if z_arr.ndim != 2 or z_arr.shape[0] == 0:
        return 0.0, float("inf"), 0, None

    peer_mask = z_arr[:, 0] == zq_arr[0]
    peer_indices = np.flatnonzero(peer_mask)
    if peer_indices.size == 0:
        return 0.0, float("inf"), 0, None

    z_rest = z_arr[peer_indices, 1:]
    y_sub = y_arr[peer_indices]
    inv_2hc2 = 1.0 / (2.0 * hc * hc)
    inv_2hl2 = 1.0 / (2.0 * hl * hl)
    pred_ln, min_dist, peer_count, nearest_local = _local_linear_ridge_eval_mode_arrays(
        z_rest,
        y_sub,
        zq_arr[1:],
        inv_2hc2,
        inv_2hl2,
        ridge,
        weight_eps=weight_eps,
        intercept_eps=intercept_eps,
    )
    nearest_global = int(peer_indices[nearest_local]) if nearest_local is not None else None
    return pred_ln, min_dist, peer_count, nearest_global


def predict_p33_locality_bandwidth(
    query_features: Mapping[str, Any],
    hw: Union[HardwareProfile, CompiledProfile],
) -> Tuple[float, str, List[str]]:
    """Evaluate cardless P33 multiscale local-linear ridge bandwidth estimator from `HardwareProfile` or `CompiledProfile`.

    Enforces strict axis coverage (`extrapolation == 'forbidden'` -> `out_of_coverage`)
    and labels smoothed ridge predictions `interpolated` (never `measured` unless the exact
    training anchor value is returned directly).
    """
    if not isinstance(query_features, Mapping):
        raise TypeError("query_features must be a mapping")
    comp = ensure_compiled_profile(hw)
    p33 = _get_compiled_p33_model(comp)
    eids = list(p33.evidence_ids)

    useful_bytes = float(
        query_features["useful_bytes"]
        if "useful_bytes" in query_features
        else query_features.get("WS", 0.0)
    )
    ws_mode_raw = query_features.get("working_set_mode")
    ws_mode = (
        str(ws_mode_raw)
        if ws_mode_raw is not None
        else _infer_working_set_mode(useful_bytes, comp)
    )
    active_waves = float(
        query_features["active_waves_device"]
        if "active_waves_device" in query_features
        else query_features.get("W", 0.0)
    )
    load_groups_q = float(
        query_features["load_groups_q"]
        if "load_groups_q" in query_features
        else query_features.get("Q", 0.0)
    )
    cta_span = float(
        query_features["cta_span_bytes"]
        if "cta_span_bytes" in query_features
        else query_features.get("B_span", 0.0)
    )
    row_pitch = float(
        query_features["row_pitch_bytes"]
        if "row_pitch_bytes" in query_features
        else query_features.get("S_row", 0.0)
    )

    d_map = query_features.get("D_b") if isinstance(query_features.get("D_b"), Mapping) else {}
    d_2k = float(query_features["D_2KiB"] if "D_2KiB" in query_features else d_map.get(2048, 1.0))
    d_8k = float(query_features["D_8KiB"] if "D_8KiB" in query_features else d_map.get(8192, 1.0))
    d_64k = float(query_features["D_64KiB"] if "D_64KiB" in query_features else d_map.get(65536, 1.0))

    p33_cache_key = (
        comp.profile_digest,
        ws_mode,
        useful_bytes,
        active_waves,
        load_groups_q,
        cta_span,
        row_pitch,
        d_2k,
        d_8k,
        d_64k,
    )
    cached_res = comp.memo.p33.get(p33_cache_key)
    if cached_res is not None:
        return cached_res[0], cached_res[1], list(cached_res[2])

    if (
        ws_mode not in p33.supported_modes
        or useful_bytes <= 0.0
        or active_waves <= 0.0
        or load_groups_q <= 0.0
        or cta_span <= 0.0
        or row_pitch <= 0.0
    ):
        comp.memo.put(comp.memo.p33, p33_cache_key, (0.0, "out_of_coverage", p33.evidence_ids))
        return 0.0, "out_of_coverage", eids

    u_lo, u_hi = p33.useful_bytes_range
    w_lo, w_hi = p33.active_waves_range
    q_lo, q_hi = p33.load_groups_range
    s_lo, s_hi = p33.cta_span_range
    p_lo, p_hi = p33.row_pitch_range

    in_bounds = (
        u_lo <= useful_bytes <= u_hi
        and w_lo <= active_waves <= w_hi
        and q_lo <= load_groups_q <= q_hi
        and s_lo <= cta_span <= s_hi
        and p_lo <= row_pitch <= p_hi
    )
    if not in_bounds and p33.extrapolation_policy == "forbidden":
        comp.memo.put(comp.memo.p33, p33_cache_key, (0.0, "out_of_coverage", p33.evidence_ids))
        return 0.0, "out_of_coverage", eids

    z_rest_mode = p33.z_rest_by_mode.get(ws_mode)
    y_mode = p33.y_by_mode.get(ws_mode)
    raw_bw_mode = p33.raw_bw_by_mode.get(ws_mode)
    if z_rest_mode is None or y_mode is None or raw_bw_mode is None or z_rest_mode.shape[0] == 0:
        comp.memo.put(comp.memo.p33, p33_cache_key, (0.0, "out_of_coverage", p33.evidence_ids))
        return 0.0, "out_of_coverage", eids

    xq = _p33_feature_vector(
        working_set_mode=ws_mode,
        useful_bytes=useful_bytes,
        active_waves_device=active_waves,
        load_groups_q=load_groups_q,
        cta_span_bytes=cta_span,
        row_pitch_bytes=row_pitch,
        d_2kib=d_2k,
        d_8kib=d_8k,
        d_64kib=d_64k,
    )
    xq_rest = np.asarray(xq[1:], dtype=np.float64)
    zq_rest = (xq_rest - p33.means[1:]) / p33.stds[1:]

    pred_ln, min_z_dist, peer_count, nearest_local_idx = _local_linear_ridge_eval_mode_arrays(
        z_rest_mode,
        y_mode,
        zq_rest,
        p33.inv_2hc2,
        p33.inv_2hl2,
        p33.ridge,
        weight_eps=p33.weight_eps,
        intercept_eps=p33.intercept_eps,
    )
    if peer_count == 0 or not math.isfinite(pred_ln):
        comp.memo.put(comp.memo.p33, p33_cache_key, (0.0, "out_of_coverage", p33.evidence_ids))
        return 0.0, "out_of_coverage", eids

    pred_bw = math.exp(pred_ln)

    if not in_bounds:
        cov_status = "extrapolated"
    elif (
        nearest_local_idx is not None
        and min_z_dist <= 1e-12
        and math.isclose(pred_bw, float(raw_bw_mode[nearest_local_idx]), rel_tol=1e-12, abs_tol=1e-12)
    ):
        cov_status = "measured"
    else:
        cov_status = "interpolated"

    comp.memo.put(comp.memo.p33, p33_cache_key, (pred_bw, cov_status, p33.evidence_ids))
    return pred_bw, cov_status, eids


def interpolate_stream_and_cache_bandwidth(
    working_set_bytes: float,
    active_ctas: int,
    mode: str,
    hw: Union[HardwareProfile, CompiledProfile],
    *,
    byte_basis: str = "aggregate_rw",
    allow_cache_gain: bool = True,
) -> Tuple[float, List[str]]:
    """Interpolate P30 `stream_bandwidth` (working-set & grid saturation) + optional warm `cache_transition_curve`."""
    comp = ensure_compiled_profile(hw)
    if working_set_bytes < 0.0 or not math.isfinite(working_set_bytes):
        raise ValueError(f"working_set_bytes must be finite and >= 0, got {working_set_bytes!r}")
    if isinstance(active_ctas, bool) or not isinstance(active_ctas, int) or active_ctas < 0:
        raise ValueError(f"active_ctas must be a non-negative int, got {active_ctas!r}")
    if mode not in ("read", "write", "copy", "triad"):
        raise ValueError(f"mode must be one of ('read', 'write', 'copy', 'triad'), got {mode!r}")
    if byte_basis not in ("aggregate_rw", "useful_logical", "useful_payload"):
        raise ValueError(
            f"byte_basis must be 'aggregate_rw' or 'useful_logical'/'useful_payload', got {byte_basis!r}"
        )
    if active_ctas == 0:
        return 0.0, []

    sb = comp.stream_bandwidth
    if not sb.get("supported", False):
        raise ValueError("HardwareProfile.core['stream_bandwidth'] is unavailable or unsupported")

    p30_key = (comp.profile_digest, float(working_set_bytes), int(active_ctas), mode, byte_basis, bool(allow_cache_gain))
    cached_p30 = comp.memo.p30.get(p30_key)
    if cached_p30 is not None:
        return cached_p30[0], list(cached_p30[1])

    eids: List[str] = list(sb["evidence_ids"])
    stoich_div = 2.0 if mode == "copy" else (3.0 if mode == "triad" else 1.0)
    mode_slice = sb["slices_by_mode"][mode]
    min_stream_ws: Optional[float] = sb["min_ws_by_mode"][mode]

    if mode_slice["has_rows"]:
        ws_levels = mode_slice["ws_levels"]
        ws_log2 = mode_slice["ws_log2"]
        per_ws = mode_slice["per_ws"]
        log_ctas = math.log2(float(active_ctas))

        def _bw_at_idx(idx_ws: int) -> float:
            min_g, xs_g, ys_bw = per_ws[idx_ws]
            if active_ctas < min_g:
                return ys_bw[0] * (float(active_ctas) / float(max(1, min_g)))
            return _interp_1d(xs_g, ys_bw, log_ctas)

        if len(ws_levels) == 1 or working_set_bytes <= ws_levels[0]:
            bw_stream = _bw_at_idx(0)
        elif working_set_bytes >= ws_levels[-1]:
            bw_stream = _bw_at_idx(len(ws_levels) - 1)
        else:
            ys_ws = [_bw_at_idx(i) for i in range(len(ws_levels))]
            bw_stream = _interp_1d(ws_log2, ys_ws, math.log2(max(1.0, float(working_set_bytes))))

        if byte_basis in ("useful_logical", "useful_payload"):
            bw_stream /= stoich_div
    else:
        bw_raw = float(mode_slice["scalar_bw"])
        bw_stream = (bw_raw / stoich_div) if byte_basis in ("useful_logical", "useful_payload") else bw_raw

    cache_info = comp.cache_transition_curve
    if (
        allow_cache_gain
        and min_stream_ws is not None
        and working_set_bytes > 0.0
        and working_set_bytes < min_stream_ws
        and cache_info.get("supported", False)
    ):
        xs_c = cache_info["xs_log2"]
        ys_c = cache_info["ys_bw"]
        if xs_c and ys_c:
            eids.extend(cache_info["evidence_ids"])
            bw_c_ws = _interp_1d(xs_c, ys_c, math.log2(max(1.0, float(working_set_bytes))))
            bw_c_join = _interp_1d(xs_c, ys_c, math.log2(max(1.0, min_stream_ws)))
            if bw_c_join > 0.0:
                gain = max(1.0, bw_c_ws / bw_c_join)
                bw_stream *= gain

    dedup_e = tuple(_dedup_ids(eids))
    comp.memo.put(comp.memo.p30, p30_key, (bw_stream, dedup_e))
    return bw_stream, list(dedup_e)


def _eval_compiled_p31_slice(
    c_slice: Mapping[str, Any],
    *,
    is_indirect: bool,
    gather_lines: int,
    delta_bytes: int,
    active_lanes: int,
    stride_elems: float,
    wave_width: int,
    extrapolation_forbidden: bool,
) -> Tuple[float, str]:
    """Fast pre-indexed P31 width-slice evaluator matching `_eval_p31_for_width` identically."""
    if is_indirect:
        if not c_slice["has_indirect"]:
            return 0.0, "out_of_coverage"
        u_vals = c_slice["ind_u_vals"]
        if gather_lines < u_vals[0] or gather_lines > u_vals[-1]:
            if extrapolation_forbidden or gather_lines < max(1, u_vals[0] // 2) or gather_lines > u_vals[-1] * 2:
                return 0.0, "out_of_coverage"
            status = "extrapolated"
        elif gather_lines in c_slice["ind_u_set"]:
            status = "measured"
        else:
            status = "interpolated"
        return _interp_1d(c_slice["ind_xs_log2"], c_slice["ind_etas"], math.log2(max(1.0, float(gather_lines)))), status

    if not c_slice["has_affine"]:
        return 0.0, "out_of_coverage"

    period_delta = int(c_slice["period_delta"])
    if delta_bytes == 0:
        delta_norm = 0
        delta_wrapped = False
    elif (delta_bytes % period_delta) == 0:
        delta_norm = period_delta
        delta_wrapped = delta_bytes != period_delta
    else:
        delta_norm = delta_bytes % period_delta
        delta_wrapped = delta_bytes > period_delta

    if stride_elems == 0.0:
        b_exact = c_slice["bcast_exact"].get((delta_norm, active_lanes))
        if b_exact is not None:
            return float(b_exact), ("interpolated" if delta_wrapped else "measured")
        if delta_norm == 0 and c_slice["bcast_wave0_eta"] is not None:
            return float(c_slice["bcast_wave0_eta"]), (
                "measured" if (active_lanes == wave_width and not delta_wrapped) else "interpolated"
            )
        return 0.0, "out_of_coverage"

    if not c_slice["has_pos_affine"]:
        return 0.0, "out_of_coverage"

    stride_is_int = abs(stride_elems - round(stride_elems)) < 1e-9
    stride_int = int(round(stride_elems))

    if stride_is_int:
        exact_hit = c_slice["pos_exact"].get((active_lanes, stride_int, delta_norm))
        if exact_hit is not None:
            return float(exact_hit), ("interpolated" if delta_wrapped else "measured")

    if stride_elems < 1.0 or stride_elems > float(c_slice["max_cov_stride"]):
        return 0.0, "out_of_coverage"
    if active_lanes < int(c_slice["min_cov_lanes"]) or active_lanes > int(c_slice["max_cov_lanes"]):
        return 0.0, "out_of_coverage"

    ld_rec = c_slice["fixed_ld"].get((active_lanes, delta_norm))
    if ld_rec is not None:
        s_vals, xs_ld, etas_ld = ld_rec
        if float(s_vals[0]) <= stride_elems <= float(s_vals[-1]):
            return _interp_1d(xs_ld, etas_ld, math.log2(max(1.0, float(stride_elems)))), "interpolated"

    if stride_is_int:
        sd_rec = c_slice["fixed_sd"].get((stride_int, delta_norm))
        if sd_rec is not None:
            l_vals, xs_sd, etas_sd = sd_rec
            if l_vals[0] <= active_lanes <= l_vals[-1]:
                return _interp_1d(xs_sd, etas_sd, math.log2(max(1.0, float(active_lanes)))), "interpolated"

        ls_rec = c_slice["fixed_ls"].get((active_lanes, stride_int))
        if ls_rec is not None:
            d_vals, xs_ls, etas_ls = ls_rec
            if d_vals[0] <= delta_norm <= d_vals[-1]:
                return _interp_1d(xs_ls, etas_ls, float(delta_norm)), "interpolated"

    if delta_norm == 0:
        joint_strides: List[Tuple[int, float]] = []
        log_lanes = math.log2(max(1.0, float(active_lanes)))
        for sv, l_sv, xs_sv, etas_sv in c_slice["d0_stride_slices"]:
            if len(l_sv) >= 2 and l_sv[0] <= active_lanes <= l_sv[-1]:
                joint_strides.append((sv, _interp_1d(xs_sv, etas_sv, log_lanes)))
            elif len(l_sv) == 1 and l_sv[0] == active_lanes:
                joint_strides.append((sv, etas_sv[0]))
        if len(joint_strides) >= 2 and float(joint_strides[0][0]) <= stride_elems <= float(joint_strides[-1][0]):
            eta_2d = _interp_1d(
                [math.log2(float(sv)) for sv, _ in joint_strides],
                [ev for _, ev in joint_strides],
                math.log2(max(1.0, float(stride_elems))),
            )
            return eta_2d, "interpolated"

    if extrapolation_forbidden:
        return 0.0, "out_of_coverage"

    d_pts_f = c_slice["d_pts_float"]
    s_xs = c_slice["stride_slice_xs_log2"]
    if not d_pts_f or not s_xs:
        return 0.0, "out_of_coverage"
    eta_delta = _interp_1d(d_pts_f, c_slice["d_slice_etas"], float(delta_norm))
    if active_lanes == wave_width:
        eta_mask = 1.0
    elif len(c_slice["mask_slice_xs_log2"]) >= 2:
        eta_mask = _interp_1d(
            c_slice["mask_slice_xs_log2"],
            c_slice["mask_slice_etas"],
            math.log2(max(1.0, float(active_lanes))),
        )
    else:
        eta_mask = float(active_lanes) / float(max(1, wave_width))
    eta_stride = _interp_1d(s_xs, c_slice["stride_slice_etas"], math.log2(max(1.0, float(stride_elems))))
    return eta_delta * eta_mask * eta_stride, "extrapolated"


def interpolate_p31_efficiency(
    access: MemoryAccess,
    hw: Union[HardwareProfile, CompiledProfile],
    *,
    working_set_mode: Optional[str] = None,
    cache_protocol: str = "rotate_all",
    alignment_offset_bytes: Optional[int] = None,
) -> Tuple[float, str, List[str]]:
    """Compute matched P31 relative access efficiency `eta_31(x) = BW_31(x) / BW_31(x_ref)`."""
    if not isinstance(access, MemoryAccess):
        raise TypeError("access must be a MemoryAccess")
    comp = ensure_compiled_profile(hw)
    p31 = comp.access_response
    if not p31.get("supported", False):
        return 0.0, "out_of_coverage", []

    eids_tup = p31["evidence_ids"]
    eids = list(eids_tup)
    if not p31.get("has_rows", False):
        return 0.0, "out_of_coverage", eids

    wave_width = _require_wave_width(comp)
    active_lanes = min(wave_width, max(0, access.active_lanes_per_wave))
    if active_lanes == 0 or access.direction in ("shared_read", "shared_write"):
        return 0.0, "out_of_coverage", eids

    ws_est = float(
        access.unique_bytes
        if access.unique_bytes > 0
        else access.issued_bytes_per_cta
    )
    ws_mode = _infer_working_set_mode(
        ws_est,
        comp,
        cache_policy=access.cache_policy,
        cache_protocol=cache_protocol,
        explicit_mode=working_set_mode,
    )

    try:
        read_sec, write_sec, _ = _require_transaction_sectors(comp)
    except ValueError:
        return 0.0, "out_of_coverage", eids

    op_period = write_sec if access.direction == "write" else read_sec
    offset_b = _infer_alignment_offset_bytes(access, alignment_offset_bytes, op_period)

    p31_cache_key = (
        comp.profile_digest,
        access.direction,
        access.vector_bytes_per_lane,
        access.lane_address_pattern,
        active_lanes,
        access.row_pitch_bytes,
        access.cta_contiguous_span_bytes,
        access.wave_stride_bytes,
        access.is_indirect,
        access.gather_unique_lines_per_wave,
        access.lane_local_pattern,
        ws_mode,
        offset_b,
    )
    cached_p31 = comp.memo.p31.get(p31_cache_key)
    if cached_p31 is not None:
        return cached_p31[0], cached_p31[1], list(eids_tup)

    if access.direction == "rmw":
        rd_acc = replace(access, direction="read")
        wr_acc = replace(access, direction="write")
        eta_r, st_r, _ = interpolate_p31_efficiency(
            rd_acc,
            comp,
            working_set_mode=ws_mode,
            cache_protocol=cache_protocol,
            alignment_offset_bytes=offset_b,
        )
        eta_w, st_w, _ = interpolate_p31_efficiency(
            wr_acc,
            comp,
            working_set_mode=ws_mode,
            cache_protocol=cache_protocol,
            alignment_offset_bytes=offset_b,
        )
        if st_r == "out_of_coverage" or st_w == "out_of_coverage" or eta_r <= 0.0 or eta_w <= 0.0:
            comp.memo.put(comp.memo.p31, p31_cache_key, (0.0, "out_of_coverage"))
            return 0.0, "out_of_coverage", eids
        eta_rmw = 2.0 / ((1.0 / eta_r) + (1.0 / eta_w))
        st_comb = "extrapolated" if "extrapolated" in (st_r, st_w) else "interpolated"
        comp.memo.put(comp.memo.p31, p31_cache_key, (eta_rmw, st_comb))
        return eta_rmw, st_comb, eids

    extrap_forbidden = bool(p31["extrapolation_forbidden"])
    op = "write" if access.direction == "write" else "read"
    sec_b = write_sec if op == "write" else read_sec
    v_l = access.vector_bytes_per_lane
    raw_indirect = access.is_indirect or access.lane_address_pattern in ("indirect_gather", "indirect_scatter")
    k_eff_wave = min(active_lanes, max(1, access.gather_unique_lines_per_wave))
    has_wave_uniform_base_affine_lanes = (
        raw_indirect
        and k_eff_wave == 1
        and access.lane_local_pattern in ("contiguous", "predicated_partial", "broadcast", "strided", "swizzled")
    )
    is_indirect = raw_indirect and not has_wave_uniform_base_affine_lanes

    stride_elems = 1.0
    if not is_indirect:
        pat = str(access.lane_local_pattern) if has_wave_uniform_base_affine_lanes else access.lane_address_pattern
        if pat == "broadcast":
            stride_elems = 0.0 if access.cta_contiguous_span_bytes <= v_l else 1.0
        elif pat in ("contiguous", "predicated_partial"):
            stride_elems = 1.0
        elif pat == "swizzled":
            if 0 < access.cta_contiguous_span_bytes < sec_b and access.row_pitch_bytes >= sec_b:
                comp.memo.put(comp.memo.p31, p31_cache_key, (0.0, "out_of_coverage"))
                return 0.0, "out_of_coverage", eids
            stride_elems = 1.0
        elif pat == "strided":
            if access.cta_contiguous_span_bytes >= sec_b:
                stride_elems = 1.0
            elif access.cta_contiguous_span_bytes > v_l and access.row_pitch_bytes >= sec_b:
                comp.memo.put(comp.memo.p31, p31_cache_key, (0.0, "out_of_coverage"))
                return 0.0, "out_of_coverage", eids
            else:
                if access.row_pitch_bytes > 0:
                    byte_st = float(access.row_pitch_bytes)
                elif access.wave_stride_bytes > 0:
                    byte_st = float(max(v_l, access.wave_stride_bytes // max(1, active_lanes)))
                else:
                    byte_st = float(2 * v_l)
                stride_elems = max(1.0, byte_st / float(v_l))

    pat_key = "indirect" if is_indirect else "affine"
    avail_widths = p31["avail_widths"].get((ws_mode, op, pat_key))
    if not avail_widths:
        comp.memo.put(comp.memo.p31, p31_cache_key, (0.0, "out_of_coverage"))
        return 0.0, "out_of_coverage", eids

    if extrap_forbidden and (v_l < avail_widths[0] or v_l > avail_widths[-1]):
        comp.memo.put(comp.memo.p31, p31_cache_key, (0.0, "out_of_coverage"))
        return 0.0, "out_of_coverage", eids
    if v_l < avail_widths[0] // 2 or v_l > avail_widths[-1] * 2:
        comp.memo.put(comp.memo.p31, p31_cache_key, (0.0, "out_of_coverage"))
        return 0.0, "out_of_coverage", eids

    width_slices = p31["width_slices"]
    if v_l in avail_widths:
        eta, status = _eval_compiled_p31_slice(
            width_slices[(ws_mode, op, v_l)],
            is_indirect=is_indirect,
            gather_lines=access.gather_unique_lines_per_wave,
            delta_bytes=offset_b,
            active_lanes=active_lanes,
            stride_elems=stride_elems,
            wave_width=wave_width,
            extrapolation_forbidden=extrap_forbidden,
        )
        comp.memo.put(comp.memo.p31, p31_cache_key, (eta, status))
        return eta, status, eids

    etas_w: List[float] = []
    xs_w: List[float] = []
    statuses_w: List[str] = []
    for wb in avail_widths:
        ew, stw = _eval_compiled_p31_slice(
            width_slices[(ws_mode, op, wb)],
            is_indirect=is_indirect,
            gather_lines=access.gather_unique_lines_per_wave,
            delta_bytes=offset_b,
            active_lanes=active_lanes,
            stride_elems=stride_elems,
            wave_width=wave_width,
            extrapolation_forbidden=extrap_forbidden,
        )
        if stw != "out_of_coverage" and ew > 0.0:
            xs_w.append(math.log2(float(wb)))
            etas_w.append(ew)
            statuses_w.append(stw)

    if not xs_w:
        comp.memo.put(comp.memo.p31, p31_cache_key, (0.0, "out_of_coverage"))
        return 0.0, "out_of_coverage", eids

    eta_interp = _interp_1d(xs_w, etas_w, math.log2(max(1.0, float(v_l))))
    if v_l < avail_widths[0] or v_l > avail_widths[-1] or "extrapolated" in statuses_w:
        st_final = "extrapolated"
    else:
        st_final = "interpolated"
    comp.memo.put(comp.memo.p31, p31_cache_key, (eta_interp, st_final))
    return eta_interp, st_final, eids


def _lookup_stream_launch_floor_ns_if_p33_inclusive(hw: Union[HardwareProfile, CompiledProfile]) -> float:
    """Return `a_stream_ns` when P33 `memory_concurrency_curve` declares `batched_stream_inclusive` timing."""
    return ensure_compiled_profile(hw).p33_stream_launch_deduct_ns


def interpolate_loaded_latency_ns(
    working_set_bytes: float,
    load_fraction: float,
    hw: Union[HardwareProfile, CompiledProfile],
) -> Tuple[float, List[str]]:
    """Interpolate P32 `dependent_load_latency` `L_dep(WS, rho)` in nanoseconds."""
    comp = ensure_compiled_profile(hw)
    if working_set_bytes < 0.0 or not math.isfinite(working_set_bytes):
        raise ValueError(f"working_set_bytes must be finite and >= 0, got {working_set_bytes!r}")
    if not math.isfinite(load_fraction):
        raise ValueError(f"load_fraction must be finite, got {load_fraction!r}")

    p32 = comp.dependent_load_latency
    if not p32.get("supported", False):
        raise ValueError("HardwareProfile.core['dependent_load_latency'] is unavailable or unsupported")

    eids_tup = p32["evidence_ids"]
    rho = min(max(0.0, float(load_fraction)), 1.0)
    p32_key = (comp.profile_digest, float(working_set_bytes), rho)
    cached_p32 = comp.memo.p32.get(p32_key)
    if cached_p32 is not None:
        return cached_p32, list(eids_tup)

    if not p32.get("has_rows", False):
        base_ns = p32.get("summary_base_ns")
        if base_ns is None or base_ns <= 0.0:
            raise ValueError("dependent_load_latency missing both curve rows and summary latency fields")
        loaded_ns = float(p32.get("summary_loaded_ns", base_ns))
        lat_out = float(base_ns) + rho * (loaded_ns - float(base_ns))
        comp.memo.put(comp.memo.p32, p32_key, lat_out)
        return lat_out, list(eids_tup)

    lat_by_ws = [_interp_1d(xs_rho, ys_lat, rho) for xs_rho, ys_lat in p32["rho_slices"]]
    lat_ns = _interp_1d(p32["ws_log2"], lat_by_ws, math.log2(max(1.0, float(working_set_bytes))))
    comp.memo.put(comp.memo.p32, p32_key, lat_ns)
    return lat_ns, list(eids_tup)


def _profile_load_fraction(
    working_set_bytes: float,
    active_ctas: int,
    active_waves_device: int,
    num_accesses: int,
    load_groups_q: int,
    hw: Union[HardwareProfile, CompiledProfile],
) -> float:
    """Derive memory-system load fraction `rho in [0, 1]` purely from `HardwareProfile` saturation curves."""
    if active_waves_device <= 1 and num_accesses <= 1 and load_groups_q <= 1:
        return 0.0

    comp = ensure_compiled_profile(hw)
    ref_peak_bw: Optional[float] = comp.dependent_load_latency.get("reference_peak_hbm_read_bw_gbps")

    sb = comp.stream_bandwidth
    if sb.get("supported", False):
        bw_active, _ = interpolate_stream_and_cache_bandwidth(
            max(1.0, working_set_bytes),
            max(1, active_ctas),
            "read",
            comp,
            byte_basis="useful_logical",
            allow_cache_gain=False,
        )
        if ref_peak_bw is None:
            rd_peak = sb["ref_gbps"].get("read")
            if isinstance(rd_peak, (int, float)) and rd_peak > 0.0:
                ref_peak_bw = float(rd_peak)
        if ref_peak_bw is not None and ref_peak_bw > 0.0:
            return min(1.0, max(0.0, bw_active / ref_peak_bw))

    topo = comp.residency_topology
    if topo is not None:
        cu_count = _require_cu_count(comp)
        part_cnt = min((rp.partition_count for rp in topo.register_pools), default=1)
        max_dev_waves = max(1, cu_count * part_cnt * topo.max_waves_per_partition)
        return min(1.0, max(0.0, float(active_waves_device - 1) / float(max(1, max_dev_waves - 1))))

    rf_val = comp.residency_frontier.get("value")
    if isinstance(rf_val, Mapping):
        mw_cu = rf_val.get("max_waves_per_cu")
        if isinstance(mw_cu, int) and mw_cu > 0:
            cu_count = _require_cu_count(comp)
            max_dev_waves = max(1, cu_count * mw_cu)
            return min(1.0, max(0.0, float(active_waves_device - 1) / float(max(1, max_dev_waves - 1))))

    return 0.0


def _resolve_phase_access_useful_bytes(
    access: MemoryAccess,
    grid: GridPlan,
    waves_per_cta: int,
    u_j: int,
    iterations: int,
    recomputation_multiplier: int,
    full_productive_ctas: Optional[int] = None,
) -> float:
    """Resolve total phase logical useful bytes directly from `access.issued_byte_scope` (zero guessing)."""
    prod_ctas = float(grid.productive_ctas)
    if prod_ctas <= 0.0 or iterations <= 0:
        return 0.0

    if access.issued_bytes_per_cta > 0:
        cta_sum = float(access.issued_bytes_per_cta) * prod_ctas
        if access.issued_byte_scope == "per_cta_per_phase":
            phase_base = cta_sum
        elif access.issued_byte_scope == "per_cta_per_iteration":
            phase_base = cta_sum * float(iterations)
        else:
            raise ValueError(f"Unsupported MemoryAccess.issued_byte_scope: {access.issued_byte_scope!r}")
        return phase_base * float(recomputation_multiplier)

    if access.unique_bytes > 0:
        total_prod = float(full_productive_ctas) if (full_productive_ctas is not None and full_productive_ctas > 0) else prod_ctas
        cohort_share = min(1.0, prod_ctas / max(1.0, total_prod))
        return float(access.unique_bytes) * float(access.broadcast_factor) * cohort_share * float(recomputation_multiplier)

    active_waves_cta = max(1.0, float(waves_per_cta) * float(grid.active_predicate_fraction))
    return prod_ctas * active_waves_cta * float(u_j) * float(iterations) * float(recomputation_multiplier)


def _shared_memory_bandwidth_gbps(
    access: MemoryAccess,
    hw: Union[HardwareProfile, CompiledProfile],
    active_ctas: int,
) -> Tuple[Optional[float], List[str]]:
    """Lookup profile-driven shared-memory bandwidth (`GB/s`), returning `None` if unsupported."""
    comp = ensure_compiled_profile(hw)
    sh_sec = comp.shared_access_profile
    if not sh_sec.get("supported", False) or sh_sec.get("value") is None:
        return None, []
    cu_count = _require_cu_count(comp)
    active_cus = min(cu_count, max(1, active_ctas))
    cu_scale = float(active_cus) / float(max(1, cu_count))
    eids = _dedup_ids(sh_sec.get("evidence_ids") or ())
    val = sh_sec["value"]

    b_curve = val.get("bank_stride_curve") if isinstance(val, Mapping) else val
    rows = _extract_curve_rows(b_curve)
    if rows:
        stride_words = 1
        if access.lane_address_pattern == "strided" and access.row_pitch_bytes >= 4:
            stride_words = max(1, access.row_pitch_bytes // 4)
        ordered = sorted(rows, key=lambda r: int(r.get("stride_words_4b", 1)))
        xs = [float(r.get("stride_words_4b", 1)) for r in ordered]
        ys = [float(r["device_bandwidth_gbps"]) for r in ordered]
        base_bw = _interp_1d(xs, ys, float(stride_words))
        if (
            stride_words == 1
            and access.vector_bytes_per_lane >= 16
            and isinstance(val, Mapping)
            and isinstance(val.get("streaming_lds_b128_device_gbps"), (int, float))
            and float(val["streaming_lds_b128_device_gbps"]) > 0.0
        ):
            base_bw = float(val["streaming_lds_b128_device_gbps"])
        return base_bw * cu_scale, eids

    if isinstance(val, Mapping):
        for k in ("streaming_lds_b128_device_gbps", "streaming_lds_b32_device_gbps"):
            v_bw = val.get(k)
            if isinstance(v_bw, (int, float)) and not isinstance(v_bw, bool) and v_bw > 0:
                return float(v_bw) * cu_scale, eids

    return None, eids


def _shared_memory_latency_ns(hw: Union[HardwareProfile, CompiledProfile]) -> Tuple[float, List[str]]:
    comp = ensure_compiled_profile(hw)
    sh_sec = comp.shared_access_profile
    sval = sh_sec.get("value")
    if not sh_sec.get("supported", False) or not isinstance(sval, Mapping):
        return 0.0, []
    eids = _dedup_ids(sh_sec.get("evidence_ids") or ())
    lat_ns = sval.get("pointer_chase_latency_ns")
    if isinstance(lat_ns, (int, float)) and not isinstance(lat_ns, bool) and lat_ns > 0:
        return float(lat_ns), eids
    cyc = sval.get("pointer_chase_latency_clock64_cycles")
    if isinstance(cyc, (int, float)) and not isinstance(cyc, bool) and cyc > 0 and comp.clock_ghz > 0.0:
        return float(cyc) / comp.clock_ghz, eids
    return 0.0, eids


def _combine_coverage_statuses(statuses: Sequence[str]) -> str:
    if not statuses:
        return "covered"
    priority = (
        "unsupported",
        "insufficient_evidence",
        "quarantined_fallback",
        "analytical_fallback",
        "extrapolated",
        "interpolated",
        "covered",
    )
    mapped: Set[str] = set()
    for st in statuses:
        if st == "measured":
            mapped.add("covered")
        elif st == "out_of_coverage":
            mapped.add("analytical_fallback")
        else:
            mapped.add(st)
    for p in priority:
        if p in mapped:
            return p
    return "covered"


class _FastMemoryEstimate:
    """Lightweight internal `ServiceEstimate`-compatible record skipping repeated 35-field `__post_init__` checks."""

    __slots__ = (
        "time_ns",
        "byte_basis",
        "timing_scope",
        "includes_launch",
        "includes_transaction_loss",
        "includes_concurrency_loss",
        "includes_compute_overlap",
        "resource_demands",
        "evidence_ids",
        "coverage_status",
        "alternatives",
    )

    def __init__(
        self,
        *,
        time_ns: float,
        byte_basis: str,
        timing_scope: str,
        includes_launch: bool,
        includes_transaction_loss: bool,
        includes_concurrency_loss: bool,
        includes_compute_overlap: bool,
        resource_demands: Mapping[str, float],
        evidence_ids: Tuple[str, ...],
        coverage_status: str,
        alternatives: Tuple[Any, ...] = (),
    ) -> None:
        self.time_ns = time_ns
        self.byte_basis = byte_basis
        self.timing_scope = timing_scope
        self.includes_launch = includes_launch
        self.includes_transaction_loss = includes_transaction_loss
        self.includes_concurrency_loss = includes_concurrency_loss
        self.includes_compute_overlap = includes_compute_overlap
        self.resource_demands = resource_demands
        self.evidence_ids = evidence_ids
        self.coverage_status = coverage_status
        self.alternatives = alternatives


def compute_access_dependency_map(memory_est: Any) -> Dict[str, float]:
    """Extract per-access per-iteration dependent latency map `{access_id: latency_ns}` from `ServiceEstimate`."""
    if not isinstance(memory_est, (ServiceEstimate, _FastMemoryEstimate)):
        raise TypeError("memory_est must be a ServiceEstimate")
    if memory_est.alternatives and isinstance(memory_est.alternatives[0], Mapping):
        raw_map = memory_est.alternatives[0].get("access_dependency_ns")
        if isinstance(raw_map, Mapping):
            return {str(k): float(v) for k, v in raw_map.items()}
    prefix = "access_dependency_ns."
    out: Dict[str, float] = {}
    for rk, rv in memory_est.resource_demands.items():
        if rk.startswith(prefix) and len(rk) > len(prefix):
            out[rk[len(prefix) :]] = float(rv)
    return out


def _evaluate_phase_single_residency(
    accesses: Tuple[MemoryAccess, ...],
    grid: GridPlan,
    residency: ResidencyResult,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    iterations: int,
    recomputation_multiplier: int,
    alignment_offset_bytes: Optional[int],
    full_productive_ctas: Optional[int] = None,
    calibration_working_set_bytes: Optional[float] = None,
    cohort_start_cta: int = 0,
    warm_budget_by_alloc: Optional[Dict[str, int]] = None,
    alias_to_phys: Optional[Mapping[str, str]] = None,
    alloc_bytes_by_phys: Optional[Mapping[str, int]] = None,
    consume_warm_budget: bool = True,
    fixed_warm_overlap: bool = False,
    lightweight: bool = False,
    *,
    phase_cache_demand: Optional[PhaseCacheDemand] = None,
    cache_state: Optional[L2CacheState] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Core single-residency phase memory service evaluator separating throughput and dependency latency."""
    comp = ensure_compiled_profile(hw)
    validate_warm_cache_protocol(ctx)
    est_cls = _FastMemoryEstimate if lightweight else ServiceEstimate

    is_cold_or_steady_noncarried = (
        _is_cold_cache_protocol(ctx.cache_protocol)
        or (_is_warm_cache_protocol(ctx.cache_protocol) and not ctx.input_l2_warm_bytes)
    )
    can_memo_phase = (
        is_cold_or_steady_noncarried
        and warm_budget_by_alloc is None
        and not ctx.input_l2_warm_bytes
        and (cache_state is None or not cache_state.carries_cross_phase_residency)
        and (phase_cache_demand is None or phase_cache_demand.total_resident_hit_sector_bytes == 0.0)
    )
    mem_phase_key: Optional[Tuple[Any, ...]] = None
    if can_memo_phase:
        mem_phase_key = (
            bool(lightweight),
            accesses,
            grid,
            residency.effective_blocks_per_cu,
            residency.evidence_ids,
            ctx.cache_protocol,
            iterations,
            recomputation_multiplier,
            alignment_offset_bytes,
            full_productive_ctas,
            calibration_working_set_bytes,
            cohort_start_cta,
        )
        cached_mp = (
            comp.memo.get_readonly(comp.memo.memory_phase, mem_phase_key)
            if lightweight
            else comp.memo.get(comp.memo.memory_phase, mem_phase_key)
        )
        if cached_mp is not None:
            return cached_mp

    zero_demands = {
        "resource_service_ns": 0.0,
        "dependency_latency_ns": 0.0,
        "first_response_ns": 0.0,
        "outstanding_groups": 0.0,
        "useful_read_bytes": 0.0,
        "useful_write_bytes": 0.0,
        "transaction_read_bytes": 0.0,
        "transaction_write_bytes": 0.0,
        "hbm_read_bytes": 0.0,
        "hbm_write_bytes": 0.0,
        "hbm_bytes": 0.0,
        "l2_read_bytes": 0.0,
        "l2_write_bytes": 0.0,
        "l2_hit_read_bytes": 0.0,
        "l2_bytes": 0.0,
        "input_l2_warm_bytes_applied": 0.0,
        "shared_read_bytes": 0.0,
        "shared_write_bytes": 0.0,
        "shared_bytes": 0.0,
        "selected_paths": 0.0,
        "path_a_count": 0.0,
        "path_b_count": 0.0,
        "path_c_count": 0.0,
        "path_d_count": 0.0,
        "effective_bw_gbps": 0.0,
    }
    fallback_eids = _dedup_ids(
        list(residency.evidence_ids)
        + list(comp.stream_bandwidth.get("evidence_ids") or ())
    ) or ["profile.memory.zero_work"]

    if (
        not accesses
        or iterations == 0
        or grid.productive_ctas == 0
        or residency.effective_blocks_per_cu == 0
    ):
        est_zero = ServiceEstimate(
            time_ns=0.0,
            byte_basis="none",
            timing_scope="net_service",
            includes_launch=False,
            includes_transaction_loss=False,
            includes_concurrency_loss=False,
            includes_compute_overlap=False,
            resource_demands=zero_demands,
            evidence_ids=tuple(fallback_eids),
            coverage_status="covered",
        )
        return est_zero, {
            "resource_service_ns": 0.0,
            "access_dependency_ns": {},
            "first_response_ns": 0.0,
            "outstanding_groups": {},
            "coverage_status": "covered",
            "selected_path_names": [],
            "access_paths": {},
            "input_l2_warm_bytes_applied_by_alloc": {},
        }

    try:
        cu_count = _require_cu_count(comp)
        wave_width = _require_wave_width(comp)
    except ValueError:
        est_unsup = ServiceEstimate(
            time_ns=0.0,
            byte_basis="none",
            timing_scope="net_service",
            includes_launch=False,
            includes_transaction_loss=False,
            includes_concurrency_loss=False,
            includes_compute_overlap=False,
            resource_demands=zero_demands,
            evidence_ids=tuple(fallback_eids),
            coverage_status="unsupported",
        )
        return est_unsup, {
            "resource_service_ns": 0.0,
            "access_dependency_ns": {},
            "first_response_ns": 0.0,
            "outstanding_groups": {},
            "coverage_status": "unsupported",
            "selected_path_names": [],
            "access_paths": {},
            "input_l2_warm_bytes_applied_by_alloc": {},
        }

    waves_per_cta = math.ceil(grid.threads_per_cta / wave_width)
    max_resident_ctas = cu_count * residency.effective_blocks_per_cu
    active_ctas = min(grid.launched_ctas, grid.productive_ctas, max_resident_ctas)
    active_waves_device = active_ctas * waves_per_cta
    l2_thresh = comp.l2_bandwidth_midpoint_bytes
    c_l2 = comp.l2_capacity_bytes
    total_prod_ctas = (
        int(full_productive_ctas)
        if (full_productive_ctas is not None and full_productive_ctas >= grid.productive_ctas)
        else grid.productive_ctas
    )
    cohort_share = float(grid.productive_ctas) / float(max(1, total_prod_ctas))
    is_cohort_slice = (
        full_productive_ctas is not None and grid.productive_ctas < full_productive_ctas
    ) or (cohort_start_cta > 0)
    disp_window_start: Optional[int] = int(cohort_start_cta) if is_cohort_slice else None
    queried_dispersion = False

    p33_model: Optional[CompiledP33Surface] = comp.p33
    has_explicit_warm_ctx = bool(ctx.input_l2_warm_bytes) or (
        cache_state is not None and bool(cache_state.initial_entry_warm_by_phys)
    )
    carries_stateful_l2 = bool(
        has_explicit_warm_ctx
        or (cache_state is not None and cache_state.carries_cross_phase_residency)
    )
    _ = (c_l2, fixed_warm_overlap)

    eff_phase_demand = phase_cache_demand
    if eff_phase_demand is None:
        eff_state = (
            cache_state
            if cache_state is not None
            else build_initial_l2_cache_state(
                ctx,
                comp,
                accesses=accesses,
                warm_budget_override=warm_budget_by_alloc,
                alias_to_phys_override=alias_to_phys,
                alloc_bytes_by_phys_override=alloc_bytes_by_phys,
            )
        )
        full_grid_for_transition = (
            replace(grid, grid_shape=(max(grid.launched_ctas, total_prod_ctas), 1, 1), productive_ctas=total_prod_ctas)
            if total_prod_ctas != grid.productive_ctas
            else grid
        )
        full_active_for_transition = min(
            full_grid_for_transition.launched_ctas,
            full_grid_for_transition.productive_ctas,
            max_resident_ctas,
        )
        next_state_local, eff_phase_demand = transition_l2_cache_state(
            eff_state,
            accesses,
            full_grid_for_transition,
            comp,
            ctx,
            iterations=iterations,
            recomputation_multiplier=recomputation_multiplier,
            active_ctas=full_active_for_transition,
            alignment_offset_bytes=alignment_offset_bytes,
        )
        if consume_warm_budget and warm_budget_by_alloc is not None:
            warm_budget_by_alloc.clear()
            for entry_rem in next_state_local.entries:
                if entry_rem.uncredited_entry_warm_bytes > 0:
                    warm_budget_by_alloc[entry_rem.phys_id] = int(entry_rem.uncredited_entry_warm_bytes)

    warm_applied_by_alloc: Dict[str, int] = dict(eff_phase_demand.entry_warm_applied_by_phys)
    phase_warm_applied_cohort = float(eff_phase_demand.total_entry_warm_applied_bytes) * cohort_share

    useful_read = 0.0
    useful_write = 0.0
    tx_read = 0.0
    tx_write = 0.0
    hbm_read_bytes = 0.0
    hbm_write_bytes = 0.0
    l2_read_bytes = 0.0
    l2_write_bytes = 0.0
    l2_hit_read_bytes = 0.0
    shared_read_bytes = 0.0
    shared_write_bytes = 0.0

    path_bits = 0
    path_counts = {"A": 0, "B": 0, "C": 0, "D": 0}
    access_path_map: Dict[str, str] = {}
    access_dep_map: Dict[str, float] = {}
    access_first_resp_map: Dict[str, float] = {}
    access_q_map: Dict[str, int] = {}
    cov_statuses: List[str] = []
    eids_all: List[str] = []

    hbm_pipe_time_ns = 0.0
    cache_only_pipe_time_ns = 0.0
    shared_pipe_time_ns = 0.0
    stateful_self_reuse_ns = 0.0
    phase_dep_max_ns = 0.0
    phase_first_resp_max_ns = 0.0
    total_outstanding_groups = 0
    has_p32 = bool(comp.dependent_load_latency.get("supported", False))

    path_b_items: List[Dict[str, Any]] = []

    for acc_idx, acc in enumerate(accesses):
        access_q_map[acc.access_id] = acc.independent_load_groups
        total_outstanding_groups += acc.independent_load_groups

        try:
            tx_info = compute_access_transactions(acc, comp, alignment_offset_bytes=alignment_offset_bytes)
        except ValueError:
            est_unsup = ServiceEstimate(
                time_ns=0.0,
                byte_basis="none",
                timing_scope="net_service",
                includes_launch=False,
                includes_transaction_loss=False,
                includes_concurrency_loss=False,
                includes_compute_overlap=False,
                resource_demands=zero_demands,
                evidence_ids=tuple(_dedup_ids(eids_all) or fallback_eids),
                coverage_status="unsupported",
            )
            return est_unsup, {
                "resource_service_ns": 0.0,
                "access_dependency_ns": {},
                "first_response_ns": 0.0,
                "outstanding_groups": access_q_map,
                "coverage_status": "unsupported",
                "selected_path_names": [],
                "access_paths": access_path_map,
                "input_l2_warm_bytes_applied_by_alloc": {},
            }

        eids_all.extend(tx_info["evidence_ids"])
        u_j = int(tx_info["U_j"])
        u_bytes = _resolve_phase_access_useful_bytes(
            acc,
            grid,
            waves_per_cta,
            u_j,
            iterations,
            recomputation_multiplier,
            full_productive_ctas=total_prod_ctas,
        )
        if u_bytes <= 0.0:
            access_dep_map[acc.access_id] = 0.0
            access_first_resp_map[acc.access_id] = 0.0
            continue

        # 1. Shared memory hierarchy branch (strictly profile-driven, no invented bandwidth fallback)
        if acc.direction in ("shared_read", "shared_write"):
            sh_bw, sh_eids = _shared_memory_bandwidth_gbps(acc, comp, active_ctas)
            eids_all.extend(sh_eids)
            if sh_bw is None or sh_bw <= 0.0:
                est_unsup = ServiceEstimate(
                    time_ns=0.0,
                    byte_basis="none",
                    timing_scope="net_service",
                    includes_launch=False,
                    includes_transaction_loss=False,
                    includes_concurrency_loss=False,
                    includes_compute_overlap=False,
                    resource_demands=zero_demands,
                    evidence_ids=tuple(_dedup_ids(eids_all) or fallback_eids),
                    coverage_status="unsupported",
                )
                return est_unsup, {
                    "resource_service_ns": 0.0,
                    "access_dependency_ns": {},
                    "first_response_ns": 0.0,
                    "outstanding_groups": access_q_map,
                    "coverage_status": "unsupported",
                    "selected_path_names": [],
                    "access_paths": access_path_map,
                    "input_l2_warm_bytes_applied_by_alloc": {},
                }
            if acc.direction == "shared_read":
                shared_read_bytes += u_bytes
                sh_lat, sh_lat_eids = _shared_memory_latency_ns(comp)
                eids_all.extend(sh_lat_eids)
                acc_iter_dep = sh_lat * float(recomputation_multiplier)
                access_first_resp_map[acc.access_id] = sh_lat
                phase_first_resp_max_ns = max(phase_first_resp_max_ns, sh_lat)
            else:
                shared_write_bytes += u_bytes
                acc_iter_dep = 0.0
                access_first_resp_map[acc.access_id] = 0.0

            access_dep_map[acc.access_id] = acc_iter_dep
            shared_pipe_time_ns += u_bytes / sh_bw
            access_path_map[acc.access_id] = "shared_sram"
            cov_statuses.append("covered")
            continue

        # Global hierarchy directional byte & cache demand from authoritative `transition_l2_cache_state`
        acd = eff_phase_demand.by_index[acc_idx]
        assert acd is not None
        u_r = acd.u_r_full * cohort_share
        u_w = acd.u_w_full * cohort_share
        x_r = acd.x_r_full * cohort_share
        x_w = acd.x_w_full * cohort_share
        u_cold_r = acd.u_cold_r_full * cohort_share
        u_hot_r = acd.u_hot_r_full * cohort_share
        hbm_r_acc = acd.hbm_r_full * cohort_share
        hbm_w_acc = acd.hbm_w_full * cohort_share
        cold_fill_hbm_r = hbm_r_acc
        l2_hit_r_acc = acd.l2_hit_r_full * cohort_share
        ws_bytes = acd.ws_bytes
        ws_mode = acd.ws_mode
        hot_ws = acd.hot_ws_bytes
        is_cache_resident_read = acd.is_cache_resident_read
        full_phase_u_bytes = u_bytes / max(1e-12, cohort_share)
        eff_proto_for_mode = (
            "stage2_carried"
            if (has_explicit_warm_ctx or (cache_state is not None and cache_state.carries_cross_phase_residency))
            else ctx.cache_protocol
        )

        assert u_r >= 0.0 and u_w >= 0.0 and x_r >= 0.0 and x_w >= 0.0
        assert hbm_r_acc >= 0.0 and hbm_w_acc >= 0.0 and u_cold_r >= 0.0 and u_hot_r >= 0.0 and l2_hit_r_acc >= 0.0
        useful_read += u_r
        useful_write += u_w
        tx_read += x_r
        tx_write += x_w
        l2_read_bytes += x_r
        l2_write_bytes += x_w
        hbm_read_bytes += hbm_r_acc
        hbm_write_bytes += hbm_w_acc
        l2_hit_read_bytes += l2_hit_r_acc

        # Evaluate P32 loaded single-response latency `lat_hop_ns`; strictly separate true `pointer_chase`
        # from independent `indexed_lookup` / indirect gathers & scatters.
        is_pointer_chase = _is_true_pointer_chase(acc)
        is_indexed_lookup = (not is_pointer_chase) and (
            acc.address_dependency_kind == "indexed_lookup"
            or acc.is_indirect
            or acc.lane_address_pattern in ("indirect_gather", "indirect_scatter")
        )
        rho = _profile_load_fraction(
            ws_bytes,
            active_ctas,
            active_waves_device,
            len(accesses),
            acc.independent_load_groups,
            comp,
        )

        if acc.direction == "write" and not is_pointer_chase:
            lat_hop_ns = 0.0
        elif has_p32:
            lat_hop_ns, eids_32 = interpolate_loaded_latency_ns(max(1.0, ws_bytes), rho, comp)
            eids_all.extend(eids_32)
        else:
            lat_hop_ns = 0.0

        access_first_resp_map[acc.access_id] = lat_hop_ns
        if lat_hop_ns > 0.0:
            phase_first_resp_max_ns = max(phase_first_resp_max_ns, lat_hop_ns)

        wave_batches = math.ceil(float(grid.productive_ctas) / float(max(1, active_ctas)))

        if is_pointer_chase:
            # PATH D: True serial pointer-chase chain (`p_{k+1} = M[p_k]`)
            path_bits |= PATH_D_BIT
            path_counts["D"] += 1
            access_path_map[acc.access_id] = "path_d_p32_dependent"

            explicit_steps = max(1, iterations * recomputation_multiplier)
            serial_hops_cta = math.ceil(float(explicit_steps) / float(max(1, acc.independent_load_groups)))
            per_batch_dep = float(serial_hops_cta) * lat_hop_ns
            t_dep_phase_ns = float(wave_batches) * per_batch_dep
            acc_iter_dep_ns = per_batch_dep / float(max(1, iterations))

            access_dep_map[acc.access_id] = acc_iter_dep_ns
            phase_dep_max_ns = max(phase_dep_max_ns, t_dep_phase_ns)

            op_mode_d = "write" if acc.direction == "write" else "read"
            allow_cg_d = bool(is_cache_resident_read)
            bw_30_d, eids_30_d = interpolate_stream_and_cache_bandwidth(
                max(1.0, ws_bytes),
                active_ctas,
                op_mode_d,
                comp,
                byte_basis="useful_logical",
                allow_cache_gain=allow_cg_d,
            )
            eids_all.extend(eids_30_d)
            eta_d, st_31_d, eids_31_d = interpolate_p31_efficiency(
                acc,
                comp,
                working_set_mode=ws_mode,
                cache_protocol=eff_proto_for_mode,
                alignment_offset_bytes=alignment_offset_bytes,
            )
            u_cold_d = u_bytes if is_cache_resident_read else (u_cold_r if acc.direction != "write" else u_w)
            u_hot_d = 0.0 if is_cache_resident_read else u_hot_r

            if st_31_d != "out_of_coverage" and eta_d > 0.0:
                eids_all.extend(eids_31_d)
                t_cold_ns = u_cold_d / max(1e-9, bw_30_d * eta_d)
                cov_statuses.append(st_31_d)
            else:
                x_cold_d = (x_r + x_w) if is_cache_resident_read else (hbm_r_acc + hbm_w_acc)
                t_cold_ns = x_cold_d / max(1e-9, bw_30_d)
                cov_statuses.append("analytical_fallback")

            if u_hot_d > 0.0:
                bw_hot_d, eids_hot_d = interpolate_stream_and_cache_bandwidth(
                    max(1.0, hot_ws),
                    active_ctas,
                    "read",
                    comp,
                    byte_basis="useful_logical",
                    allow_cache_gain=True,
                )
                eids_all.extend(eids_hot_d)
                eff_eta_hot = eta_d if (st_31_d != "out_of_coverage" and eta_d > 0.0) else 1.0
                t_hot_d = u_hot_d / max(1e-9, bw_hot_d * eff_eta_hot)
                cache_only_pipe_time_ns += t_hot_d
                if carries_stateful_l2 and not is_cache_resident_read and u_cold_d > 0.0:
                    t_cold_l2_d = u_cold_d / max(1e-9, bw_hot_d * eff_eta_hot)
                    stateful_self_reuse_ns = max(stateful_self_reuse_ns, max(t_cold_ns, t_cold_l2_d) + t_hot_d)

            if is_cache_resident_read:
                cache_only_pipe_time_ns += t_cold_ns
            else:
                hbm_pipe_time_ns += t_cold_ns
            continue

        # Independent `indexed_lookup` or regular direct load: single-iteration dependent lookup latency
        if is_indexed_lookup:
            acc_iter_dep_regular = 0.0 if acc.direction == "write" else lat_hop_ns
            if acc_iter_dep_regular > 0.0:
                phase_dep_max_ns = max(phase_dep_max_ns, acc_iter_dep_regular)
        else:
            acc_iter_dep_regular = lat_hop_ns * float(recomputation_multiplier) if lat_hop_ns > 0.0 else 0.0
        access_dep_map[acc.access_id] = acc_iter_dep_regular

        # Check strict PATH A eligibility (exact supported P33 axis bounds; zero extrapolation, zero P30 clamp!)
        eligible_path_a = False
        if (
            p33_model is not None
            and not is_indexed_lookup
            and u_hot_r == 0.0
            and acc.direction in ("read", "staged_global_to_shared")
            and acc.lane_address_pattern in ("strided", "contiguous", "swizzled")
            and (l2_thresh is None or ws_bytes >= l2_thresh)
            and ws_mode == "rotating"
            and active_ctas >= cu_count
            and acc.row_pitch_bytes > 0
            and acc.cta_contiguous_span_bytes > 0
        ):
            u_lo, u_hi = p33_model.useful_bytes_range
            w_lo, w_hi = p33_model.active_waves_range
            q_lo, q_hi = p33_model.load_groups_range
            s_lo, s_hi = p33_model.cta_span_range
            p_lo, p_hi = p33_model.row_pitch_range
            p33_ws_query = (
                float(calibration_working_set_bytes)
                if (
                    calibration_working_set_bytes is not None
                    and calibration_working_set_bytes > 0.0
                    and len(accesses) == 1
                )
                else full_phase_u_bytes
            )
            if (
                u_lo <= p33_ws_query <= u_hi
                and w_lo <= float(active_waves_device) <= w_hi
                and q_lo <= float(acc.independent_load_groups) <= q_hi
                and s_lo <= float(acc.cta_contiguous_span_bytes) <= s_hi
                and p_lo <= float(acc.row_pitch_bytes) <= p_hi
            ):
                eligible_path_a = True

        if eligible_path_a:
            queried_dispersion = True
            disp = compute_multiscale_dispersion(
                acc,
                grid,
                active_ctas,
                scales=(2048, 8192, 65536),
                iterations=iterations,
                cohort_start_cta=disp_window_start,
            )
            q_feat = {
                "working_set_mode": "rotating",
                "useful_bytes": p33_ws_query,
                "active_waves_device": active_waves_device,
                "load_groups_q": acc.independent_load_groups,
                "cta_span_bytes": acc.cta_contiguous_span_bytes,
                "row_pitch_bytes": acc.row_pitch_bytes,
                "D_2KiB": disp[2048],
                "D_8KiB": disp[8192],
                "D_64KiB": disp[65536],
            }
            bw_33, st_33, eids_33 = predict_p33_locality_bandwidth(q_feat, comp)
            if st_33 != "out_of_coverage" and bw_33 > 0.0:
                path_bits |= PATH_A_BIT
                path_counts["A"] += 1
                access_path_map[acc.access_id] = "path_a_p33"
                eids_all.extend(eids_33)
                cov_statuses.append(st_33)
                raw_p33_ns = u_bytes / bw_33
                p33_launch_deduct_ns = comp.p33_stream_launch_deduct_ns * cohort_share
                t_33_exclusive_ns = max(1e-9, raw_p33_ns - p33_launch_deduct_ns)
                hbm_pipe_time_ns += t_33_exclusive_ns
                continue

        # Check PATH B (P30 * eta_31) vs PATH C (Analytical sector transactions)
        eta_31, st_31, eids_31 = interpolate_p31_efficiency(
            acc,
            comp,
            working_set_mode=ws_mode,
            cache_protocol=eff_proto_for_mode,
            alignment_offset_bytes=alignment_offset_bytes,
        )
        if st_31 != "out_of_coverage" and eta_31 > 0.0:
            path_bits |= PATH_B_BIT
            path_counts["B"] += 1
            access_path_map[acc.access_id] = "path_b_p30_p31"
            eids_all.extend(eids_31)
            cov_statuses.append(st_31)
            path_b_items.append(
                {
                    "access": acc,
                    "u_r": u_r,
                    "u_w": u_w,
                    "u_cold_r": u_cold_r,
                    "u_hot_r": u_hot_r,
                    "hot_ws": hot_ws,
                    "ws_bytes": ws_bytes,
                    "eta_31": eta_31,
                    "is_cache_resident_read": is_cache_resident_read,
                    "cold_fill_hbm_r": cold_fill_hbm_r,
                }
            )
        else:
            path_bits |= PATH_C_BIT
            path_counts["C"] += 1
            access_path_map[acc.access_id] = "path_c_analytical"
            cov_statuses.append("analytical_fallback")
            total_x = x_r + x_w
            mode_c = "copy" if acc.direction == "rmw" else ("write" if acc.direction == "write" else "read")
            if is_cache_resident_read:
                bw_c, eids_c = interpolate_stream_and_cache_bandwidth(
                    max(1.0, ws_bytes),
                    active_ctas,
                    mode_c,
                    comp,
                    byte_basis="aggregate_rw",
                    allow_cache_gain=True,
                )
                eids_all.extend(eids_c)
                cache_only_pipe_time_ns += total_x / max(1e-9, bw_c)
            else:
                cold_x = hbm_r_acc + hbm_w_acc
                hot_x = max(0.0, total_x - cold_x)
                ws_c_cold = (
                    float(calibration_working_set_bytes)
                    if (calibration_working_set_bytes is not None and calibration_working_set_bytes > 0.0)
                    else max(1.0, ws_bytes)
                )
                bw_c_cold, eids_c = interpolate_stream_and_cache_bandwidth(
                    max(1.0, ws_c_cold),
                    active_ctas,
                    mode_c,
                    comp,
                    byte_basis="aggregate_rw",
                    allow_cache_gain=False,
                )
                eids_all.extend(eids_c)
                t_cold_c = cold_x / max(1e-9, bw_c_cold)
                hbm_pipe_time_ns += t_cold_c
                if hot_x > 0.0:
                    bw_c_hot, eids_c_hot = interpolate_stream_and_cache_bandwidth(
                        max(1.0, hot_ws),
                        active_ctas,
                        "read",
                        comp,
                        byte_basis="aggregate_rw",
                        allow_cache_gain=True,
                    )
                    eids_all.extend(eids_c_hot)
                    t_hot_c = hot_x / max(1e-9, bw_c_hot)
                    cache_only_pipe_time_ns += t_hot_c
                    if carries_stateful_l2 and cold_x > 0.0:
                        t_cold_l2_c = cold_x / max(1e-9, bw_c_hot)
                        stateful_self_reuse_ns = max(stateful_self_reuse_ns, max(t_cold_c, t_cold_l2_c) + t_hot_c)

    # Evaluate Path-B accesses with strictly nonnegative directional conservation
    eff_proto_top = (
        "stage2_carried"
        if (has_explicit_warm_ctx or (cache_state is not None and cache_state.carries_cross_phase_residency))
        else ctx.cache_protocol
    )
    allow_cg_cold = _is_warm_cache_protocol(eff_proto_top) and l2_thresh is not None
    used_aggregate_rw_basis = False
    path_b_calibration_ws_bytes: Optional[float] = None
    for item in path_b_items:
        if item["is_cache_resident_read"]:
            bw_cache, eids_c = interpolate_stream_and_cache_bandwidth(
                max(1.0, item["ws_bytes"]),
                active_ctas,
                "read",
                comp,
                byte_basis="useful_logical",
                allow_cache_gain=True,
            )
            eids_all.extend(eids_c)
            cache_only_pipe_time_ns += item["u_r"] / max(1e-9, bw_cache * item["eta_31"])
            if item["cold_fill_hbm_r"] > 0.0:
                cold_ws_ref = max(item["ws_bytes"], (l2_thresh * 4.0) if l2_thresh is not None else item["ws_bytes"])
                bw_hbm_fill, _ = interpolate_stream_and_cache_bandwidth(
                    max(1.0, cold_ws_ref),
                    active_ctas,
                    "read",
                    comp,
                    byte_basis="aggregate_rw",
                    allow_cache_gain=False,
                )
                hbm_pipe_time_ns += item["cold_fill_hbm_r"] / max(1e-9, bw_hbm_fill)

    hbm_b_items = [it for it in path_b_items if not it["is_cache_resident_read"]]
    if hbm_b_items:
        b_r = 0.0
        b_w = 0.0
        weighted_inv_eta_r = 0.0
        weighted_inv_eta_w = 0.0

        for it in hbm_b_items:
            it_ur = float(it["u_cold_r"])
            it_hot_ur = float(it["u_hot_r"])
            it_uw = float(it["u_w"])
            it_eta = float(it["eta_31"])
            if it_hot_ur > 0.0:
                bw_hot, eids_hot = interpolate_stream_and_cache_bandwidth(
                    max(1.0, float(it["hot_ws"])),
                    active_ctas,
                    "read",
                    comp,
                    byte_basis="useful_logical",
                    allow_cache_gain=True,
                )
                eids_all.extend(eids_hot)
                t_hot_it = it_hot_ur / max(1e-9, bw_hot * it_eta)
                cache_only_pipe_time_ns += t_hot_it
                if carries_stateful_l2 and it_ur > 0.0:
                    bw_cold_it, eids_cold_it = interpolate_stream_and_cache_bandwidth(
                        max(1.0, float(it["ws_bytes"])),
                        active_ctas,
                        "read",
                        comp,
                        byte_basis="useful_logical",
                        allow_cache_gain=False,
                    )
                    eids_all.extend(eids_cold_it)
                    t_cold_hbm_it = it_ur / max(1e-9, bw_cold_it * it_eta)
                    t_cold_l2_it = it_ur / max(1e-9, bw_hot * it_eta)
                    stateful_self_reuse_ns = max(
                        stateful_self_reuse_ns,
                        max(t_cold_hbm_it, t_cold_l2_it) + t_hot_it,
                    )

            b_r += it_ur
            b_w += it_uw
            if it_ur > 0.0:
                weighted_inv_eta_r += it_ur / max(1e-9, it_eta)
            if it_uw > 0.0:
                weighted_inv_eta_w += it_uw / max(1e-9, it_eta)

        assert b_r >= 0.0 and b_w >= 0.0
        full_hbm_b_rw = (b_r + b_w) / max(1e-12, cohort_share)
        natural_ws_b = max(sum(float(it["ws_bytes"]) for it in hbm_b_items), full_hbm_b_rw)
        ws_b = (
            float(calibration_working_set_bytes)
            if (calibration_working_set_bytes is not None and calibration_working_set_bytes > 0.0)
            else natural_ws_b
        )
        path_b_calibration_ws_bytes = ws_b
        allow_cg_ws_b = bool(allow_cg_cold and l2_thresh is not None and ws_b <= l2_thresh)

        if b_r > 0.0 and b_w == 0.0:
            eta_r_eff = b_r / max(1e-9, weighted_inv_eta_r)
            bw_30, eids_30 = interpolate_stream_and_cache_bandwidth(
                ws_b,
                active_ctas,
                "read",
                comp,
                byte_basis="useful_logical",
                allow_cache_gain=allow_cg_ws_b,
            )
            eids_all.extend(eids_30)
            hbm_pipe_time_ns += b_r / max(1e-9, bw_30 * eta_r_eff)
        elif b_w > 0.0 and b_r == 0.0:
            eta_w_eff = b_w / max(1e-9, weighted_inv_eta_w)
            bw_30, eids_30 = interpolate_stream_and_cache_bandwidth(
                ws_b,
                active_ctas,
                "write",
                comp,
                byte_basis="useful_logical",
                allow_cache_gain=allow_cg_ws_b,
            )
            eids_all.extend(eids_30)
            hbm_pipe_time_ns += b_w / max(1e-9, bw_30 * eta_w_eff)
        elif b_r > 0.0 and b_w > 0.0:
            # Strictly nonnegative directional conservation for mixed Read + Write Path B
            used_aggregate_rw_basis = True
            eta_r_eff = b_r / max(1e-9, weighted_inv_eta_r)
            eta_w_eff = b_w / max(1e-9, weighted_inv_eta_w)

            if b_r >= 2.0 * b_w:
                u_triad = min(0.5 * b_r, b_w)
                triad_agg_bytes = 3.0 * u_triad
                residual_read = max(0.0, b_r - 2.0 * u_triad)
                residual_write = 0.0
                copy_agg_bytes = 0.0
            else:
                u_copy = min(b_r, b_w)
                copy_agg_bytes = 2.0 * u_copy
                residual_read = max(0.0, b_r - b_w)
                residual_write = max(0.0, b_w - b_r)
                triad_agg_bytes = 0.0

            assert copy_agg_bytes >= 0.0
            assert triad_agg_bytes >= 0.0
            assert residual_read >= 0.0
            assert residual_write >= 0.0
            assert math.isclose(
                copy_agg_bytes + triad_agg_bytes + residual_read + residual_write,
                b_r + b_w,
                rel_tol=1e-12,
                abs_tol=1e-9,
            )

            if copy_agg_bytes > 0.0:
                eta_copy_eff = 2.0 / ((1.0 / max(1e-9, eta_r_eff)) + (1.0 / max(1e-9, eta_w_eff)))
                bw_copy_agg, eids_c = interpolate_stream_and_cache_bandwidth(
                    ws_b,
                    active_ctas,
                    "copy",
                    comp,
                    byte_basis="aggregate_rw",
                    allow_cache_gain=allow_cg_ws_b,
                )
                eids_all.extend(eids_c)
                hbm_pipe_time_ns += copy_agg_bytes / max(1e-9, bw_copy_agg * eta_copy_eff)

            if triad_agg_bytes > 0.0:
                eta_triad_eff = 3.0 / ((2.0 / max(1e-9, eta_r_eff)) + (1.0 / max(1e-9, eta_w_eff)))
                bw_triad_agg, eids_t = interpolate_stream_and_cache_bandwidth(
                    ws_b,
                    active_ctas,
                    "triad",
                    comp,
                    byte_basis="aggregate_rw",
                    allow_cache_gain=allow_cg_ws_b,
                )
                eids_all.extend(eids_t)
                hbm_pipe_time_ns += triad_agg_bytes / max(1e-9, bw_triad_agg * eta_triad_eff)

            if residual_read > 0.0:
                bw_read_agg, eids_r = interpolate_stream_and_cache_bandwidth(
                    ws_b,
                    active_ctas,
                    "read",
                    comp,
                    byte_basis="aggregate_rw",
                    allow_cache_gain=allow_cg_ws_b,
                )
                eids_all.extend(eids_r)
                hbm_pipe_time_ns += residual_read / max(1e-9, bw_read_agg * eta_r_eff)

            if residual_write > 0.0:
                bw_write_agg, eids_w = interpolate_stream_and_cache_bandwidth(
                    ws_b,
                    active_ctas,
                    "write",
                    comp,
                    byte_basis="aggregate_rw",
                    allow_cache_gain=allow_cg_ws_b,
                )
                eids_all.extend(eids_w)
                hbm_pipe_time_ns += residual_write / max(1e-9, bw_write_agg * eta_w_eff)

    l2_bytes = l2_read_bytes + l2_write_bytes
    hbm_bytes = hbm_read_bytes + hbm_write_bytes
    shared_bytes = shared_read_bytes + shared_write_bytes

    l2_port_time_ns = 0.0
    l2_plateau_gbps = comp.cache_streaming_plateau_gbps
    if cache_only_pipe_time_ns > 0.0 and hbm_pipe_time_ns > 0.0 and l2_bytes > 0.0 and l2_plateau_gbps is not None:
        l2_port_time_ns = l2_bytes / l2_plateau_gbps

    # Pure throughput service time ONLY — never combined with dependency latency inside memory.py!
    resource_service_ns = max(
        hbm_pipe_time_ns,
        cache_only_pipe_time_ns,
        l2_port_time_ns,
        shared_pipe_time_ns,
        stateful_self_reuse_ns,
    )

    if path_bits == PATH_C_BIT:
        byte_basis = "transaction_sector"
        num_bytes_for_bw = tx_read + tx_write + shared_bytes
    elif used_aggregate_rw_basis and path_counts["A"] == 0:
        byte_basis = "aggregate_rw"
        num_bytes_for_bw = useful_read + useful_write + shared_bytes
    else:
        byte_basis = "useful_logical"
        num_bytes_for_bw = useful_read + useful_write + shared_bytes

    eff_bw_gbps = (num_bytes_for_bw / resource_service_ns) if resource_service_ns > 0.0 else 0.0

    selected_names: List[str] = []
    if path_counts["A"] > 0:
        selected_names.append("path_a_p33")
    if path_counts["B"] > 0:
        selected_names.append("path_b_p30_p31")
    if path_counts["C"] > 0:
        selected_names.append("path_c_analytical")
    if path_counts["D"] > 0:
        selected_names.append("path_d_p32_dependent")

    demands: Dict[str, float] = {
        "resource_service_ns": resource_service_ns,
        "dependency_latency_ns": phase_dep_max_ns,
        "first_response_ns": phase_first_resp_max_ns,
        "outstanding_groups": float(total_outstanding_groups),
        "useful_read_bytes": useful_read,
        "useful_write_bytes": useful_write,
        "transaction_read_bytes": tx_read,
        "transaction_write_bytes": tx_write,
        "hbm_read_bytes": hbm_read_bytes,
        "hbm_write_bytes": hbm_write_bytes,
        "hbm_bytes": hbm_bytes,
        "l2_read_bytes": l2_read_bytes,
        "l2_write_bytes": l2_write_bytes,
        "l2_hit_read_bytes": l2_hit_read_bytes,
        "l2_bytes": l2_bytes,
        "input_l2_warm_bytes_applied": phase_warm_applied_cohort,
        "shared_read_bytes": shared_read_bytes,
        "shared_write_bytes": shared_write_bytes,
        "shared_bytes": shared_bytes,
        "selected_paths": float(path_bits),
        "path_a_count": float(path_counts["A"]),
        "path_b_count": float(path_counts["B"]),
        "path_c_count": float(path_counts["C"]),
        "path_d_count": float(path_counts["D"]),
        "effective_bw_gbps": eff_bw_gbps,
    }
    for aid, dep_v in access_dep_map.items():
        demands[f"access_dependency_ns.{aid}"] = float(dep_v)
    for aid, fr_v in access_first_resp_map.items():
        demands[f"first_response_ns.{aid}"] = float(fr_v)
    for aid, q_v in access_q_map.items():
        demands[f"outstanding_groups.{aid}"] = float(q_v)

    final_cov = _combine_coverage_statuses(cov_statuses)
    final_eids = _dedup_ids(eids_all) or fallback_eids
    meta = {
        "resource_service_ns": resource_service_ns,
        "access_dependency_ns": dict(access_dep_map),
        "first_response_ns": phase_first_resp_max_ns,
        "access_first_response_ns": dict(access_first_resp_map),
        "outstanding_groups": dict(access_q_map),
        "coverage_status": final_cov,
        "selected_path_names": selected_names,
        "access_paths": access_path_map,
        "active_ctas_device": active_ctas,
        "active_waves_device": active_waves_device,
        "path_b_calibration_ws_bytes": path_b_calibration_ws_bytes,
        "queried_dispersion": queried_dispersion,
        "cohort_start_cta": cohort_start_cta,
        "input_l2_warm_bytes_applied_by_alloc": dict(warm_applied_by_alloc),
    }
    est = est_cls(
        time_ns=resource_service_ns,
        byte_basis=byte_basis,
        timing_scope="net_service",
        includes_launch=False,
        includes_transaction_loss=(path_bits != 0),
        includes_concurrency_loss=(path_bits != 0),
        includes_compute_overlap=False,
        resource_demands=demands,
        evidence_ids=tuple(final_eids),
        coverage_status=final_cov,
        alternatives=(meta,),
    )
    if mem_phase_key is not None:
        if lightweight:
            comp.memo.put_readonly(comp.memo.memory_phase, mem_phase_key, (est, meta))
        else:
            comp.memo.put(comp.memo.memory_phase, mem_phase_key, (est, meta))
    return est, meta


@dataclass(frozen=True)
class SectorUnionResult:
    """Exact or conservatively bounded cross-CTA physical sector-demand union for one cohort step."""

    B_request: int
    B_distinct: int
    distinct_sectors: int
    sharing_factor: float
    union_proof: str
    requested_sectors: int = 0
    B_distinct_lower: int = 0
    B_distinct_upper: int = 0
    physical_key: Tuple[str, int, str] = ("", 0, "l2:0")
    sector_intervals: Tuple[Tuple[int, int], ...] = ()
    # An older relation may prove the physical union while leaving the
    # per-wave request multiplicity unspecified.
    sector_footprint_exact: bool = True

    @property
    def b_request_bytes(self) -> int:
        return self.B_request

    @property
    def b_distinct_bytes(self) -> int:
        return self.B_distinct


def _collect_serialized_expr_axes(node: Mapping[str, Any], out: List[str], seen: Set[str]) -> bool:
    """Collect referenced axis names in order; return False if any dynamic/unprovable node is encountered."""
    kind = str(node.get("kind", ""))
    if kind == "affine":
        for pair in node.get("terms", ()):
            if isinstance(pair, (tuple, list)) and len(pair) == 2:
                ax_n = str(pair[0])
                if ax_n and ax_n not in seen:
                    seen.add(ax_n)
                    out.append(ax_n)
        return True
    if kind in ("floordiv", "mod"):
        div_n = node.get("dividend")
        return isinstance(div_n, Mapping) and _collect_serialized_expr_axes(div_n, out, seen)
    if kind in ("add", "mul"):
        ln = node.get("left")
        rn = node.get("right")
        return (
            isinstance(ln, Mapping)
            and isinstance(rn, Mapping)
            and _collect_serialized_expr_axes(ln, out, seen)
            and _collect_serialized_expr_axes(rn, out, seen)
        )
    if kind == "const":
        return True
    if kind == "axis":
        ax_n = str(node.get("name", ""))
        if ax_n and ax_n not in seen:
            seen.add(ax_n)
            out.append(ax_n)
        return True
    return False


def _eval_serialized_index_expr(node: Mapping[str, Any], env: Mapping[str, int]) -> Optional[int]:
    """Evaluate a serialized quasi-affine index AST node at integer coordinate environment `env`."""
    kind = str(node.get("kind", ""))
    if kind == "affine":
        acc = int(node.get("offset", 0))
        for pair in node.get("terms", ()):
            acc += int(pair[1]) * int(env.get(str(pair[0]), 0))
        return acc
    if kind == "const":
        return int(node.get("value", 0))
    if kind == "axis":
        return int(env.get(str(node.get("name", "")), 0))
    if kind == "floordiv":
        div_v = int(node.get("divisor", 0))
        if div_v == 0:
            return None
        sub = node.get("dividend")
        ev = _eval_serialized_index_expr(sub, env) if isinstance(sub, Mapping) else None
        return (ev // div_v) if ev is not None else None
    if kind == "mod":
        mod_v = int(node.get("modulus", 0))
        if mod_v == 0:
            return None
        sub = node.get("dividend")
        ev = _eval_serialized_index_expr(sub, env) if isinstance(sub, Mapping) else None
        return (ev % mod_v) if ev is not None else None
    if kind == "add":
        ln = node.get("left")
        rn = node.get("right")
        lv = _eval_serialized_index_expr(ln, env) if isinstance(ln, Mapping) else None
        rv = _eval_serialized_index_expr(rn, env) if isinstance(rn, Mapping) else None
        return (lv + rv) if (lv is not None and rv is not None) else None
    if kind == "mul":
        ln = node.get("left")
        rn = node.get("right")
        lv = _eval_serialized_index_expr(ln, env) if isinstance(ln, Mapping) else None
        rv = _eval_serialized_index_expr(rn, env) if isinstance(rn, Mapping) else None
        return (lv * rv) if (lv is not None and rv is not None) else None
    return None


def _synthesize_canonical_taps(
    ar: AccessRelation,
) -> Optional[Tuple[Tuple[Tuple[Mapping[str, Any], ...], Tuple[int, ...]], ...]]:
    """Extract or synthesize `((dim_expr_nodes, signed_strides_bits), ...)` across tap sites; None if unprovable."""
    rank = len(ar.tensor_shape)
    if ar.index_sites:
        taps_out: List[Tuple[Tuple[Mapping[str, Any], ...], Tuple[int, ...]]] = []
        for site in ar.index_sites:
            if not isinstance(site, Mapping):
                return None
            raw_dims = site.get("dims", ())
            if not isinstance(raw_dims, (tuple, list)) or len(raw_dims) != rank:
                return None
            d_nodes: List[Mapping[str, Any]] = []
            s_strides: List[int] = []
            for d_i in range(rank):
                dm = raw_dims[d_i]
                if not isinstance(dm, Mapping):
                    return None
                d_nodes.append(dm)
                s_strides.append(
                    int(dm["signed_stride_bits"])
                    if "signed_stride_bits" in dm
                    else int(ar.tensor_strides_bits[d_i])
                )
            taps_out.append((tuple(d_nodes), tuple(s_strides)))
        return tuple(taps_out)

    # Synthesize 1 canonical tap from dim_axis_strides + dim_axis_divisors
    synth_dims: List[Mapping[str, Any]] = []
    for d_i in range(rank):
        st_pairs = ar.dim_axis_strides[d_i] if d_i < len(ar.dim_axis_strides) else ()
        dv_pairs = ar.dim_axis_divisors[d_i] if d_i < len(ar.dim_axis_divisors) else ()
        st_map: Dict[str, int] = {}
        for ax_n, c_v in st_pairs:
            st_map[str(ax_n)] = st_map.get(str(ax_n), 0) + int(c_v)
        if not dv_pairs:
            synth_dims.append(
                {
                    "kind": "affine",
                    "terms": tuple((ax_n, c_v) for ax_n, c_v in st_map.items() if c_v != 0),
                    "offset": 0,
                }
            )
        else:
            dv_axes = {str(ax_n) for ax_n, _ in dv_pairs}
            cur_node: Optional[Mapping[str, Any]] = None
            rem_aff = tuple((ax_n, c_v) for ax_n, c_v in st_map.items() if ax_n not in dv_axes and c_v != 0)
            if rem_aff:
                cur_node = {"kind": "affine", "terms": rem_aff, "offset": 0}
            for ax_n, div_r in dv_pairs:
                if int(div_r) == 0:
                    return None
                c_num = st_map.get(str(ax_n), 1)
                if c_num == 0:
                    c_num = 1
                q_node: Mapping[str, Any] = {
                    "kind": "floordiv",
                    "dividend": {"kind": "affine", "terms": ((str(ax_n), int(c_num)),), "offset": 0},
                    "divisor": int(div_r),
                }
                cur_node = q_node if cur_node is None else {"kind": "add", "left": cur_node, "right": q_node}
            synth_dims.append(cur_node if cur_node is not None else {"kind": "affine", "terms": (), "offset": 0})

    return ((tuple(synth_dims), tuple(int(s) for s in ar.tensor_strides_bits)),)


def _eval_1d_dim_coords(
    node: Mapping[str, Any],
    dim_axes: Sequence[str],
    ax_bounds_map: Mapping[str, Tuple[int, int]],
    dim_extent: int,
) -> Optional[Tuple[int, ...]]:
    """Return sorted distinct valid tensor coordinates in `[0, dim_extent)` for a separable 1D expression."""
    if dim_extent <= 0:
        return ()
    kind = str(node.get("kind", ""))
    # Closed-form O(1) / O(W) fast paths for affine and affine//divisor
    if kind == "affine":
        terms = tuple((str(p[0]), int(p[1])) for p in node.get("terms", ()) if int(p[1]) != 0)
        off = int(node.get("offset", 0))
        if not terms:
            return (off,) if 0 <= off < dim_extent else ()
        if len(terms) == 1:
            ax0, c0 = terms[0]
            lo0, hi0 = ax_bounds_map[ax0]
            if hi0 <= lo0:
                return ()
            if c0 == 1:
                v_lo = max(0, lo0 + off)
                v_hi = min(dim_extent, hi0 + off)
                return tuple(range(v_lo, v_hi)) if v_hi > v_lo else ()
            if c0 == -1:
                v_lo = max(0, -(hi0 - 1) + off)
                v_hi = min(dim_extent, -lo0 + off + 1)
                return tuple(range(v_lo, v_hi)) if v_hi > v_lo else ()
            pts_1 = [c0 * x + off for x in range(lo0, hi0)]
            valid_1 = sorted({v for v in pts_1 if 0 <= v < dim_extent})
            return tuple(valid_1)
        # Multi-axis 1D Minkowski sum (e.g., strided + dilated stencil `o * s + r * d + off`)
        vol_m = 1
        for ax_n, _ in terms:
            b_lo, b_hi = ax_bounds_map[ax_n]
            if b_hi <= b_lo:
                return ()
            vol_m *= (b_hi - b_lo)
            if vol_m > 262144:
                return None
        pts_set: Set[int] = {off}
        for ax_n, c_v in terms:
            b_lo, b_hi = ax_bounds_map[ax_n]
            pts_set = {p + c_v * x for p in pts_set for x in range(b_lo, b_hi)}
        return tuple(sorted(v for v in pts_set if 0 <= v < dim_extent))

    if kind == "floordiv":
        div_r = int(node.get("divisor", 0))
        sub = node.get("dividend")
        if div_r > 0 and isinstance(sub, Mapping) and str(sub.get("kind", "")) == "affine":
            sub_terms = tuple((str(p[0]), int(p[1])) for p in sub.get("terms", ()) if int(p[1]) != 0)
            sub_off = int(sub.get("offset", 0))
            if len(sub_terms) == 1 and sub_terms[0][1] == 1:
                ax0 = sub_terms[0][0]
                lo0, hi0 = ax_bounds_map[ax0]
                if hi0 <= lo0:
                    return ()
                # Exact Astra Section 3.2 grouped quotient formula handling misaligned group starts!
                q_lo = max(0, (lo0 + sub_off) // div_r)
                q_hi = min(dim_extent - 1, (hi0 - 1 + sub_off) // div_r)
                return tuple(range(q_lo, q_hi + 1)) if q_hi >= q_lo else ()

    # General 1D quasi-affine evaluation
    vol = 1
    ranges_list: List[range] = []
    for ax_n in dim_axes:
        b_lo, b_hi = ax_bounds_map[ax_n]
        if b_hi <= b_lo:
            return ()
        vol *= (b_hi - b_lo)
        if vol > 262144:
            return None
        ranges_list.append(range(b_lo, b_hi))

    if not dim_axes:
        ev0 = _eval_serialized_index_expr(node, {})
        if ev0 is None:
            return None
        return (ev0,) if 0 <= ev0 < dim_extent else ()

    import itertools

    vals_set: Set[int] = set()
    for pt in itertools.product(*ranges_list):
        env_d = dict(zip(dim_axes, pt))
        ev = _eval_serialized_index_expr(node, env_d)
        if ev is None:
            return None
        if 0 <= ev < dim_extent:
            vals_set.add(ev)
    return tuple(sorted(vals_set))


def _bounded_fallback_sector_union(
    access: MemoryAccess,
    cohort_ctas: int,
    sector_bytes: int,
    phys_key: Tuple[str, int, str],
) -> SectorUnionResult:
    sb = max(1, int(sector_bytes))
    ar = access.access_relation
    elem_b = max(1, (int(ar.element_bits) + 7) // 8) if ar is not None else max(1, int(access.element_bytes))
    per_cta_b = int(access.issued_bytes_per_cta)
    if per_cta_b <= 0 and ar is not None and ar.cta_distinct_elements is not None:
        per_cta_b = int(ar.cta_distinct_elements) * elem_b
    if per_cta_b <= 0:
        per_cta_b = max(sb, int(access.active_lanes_per_wave) * elem_b)
    per_cta_sec_b = _align_up_sector_bytes(per_cta_b, sb)
    b_req = max(0, int(cohort_ctas)) * per_cta_sec_b
    req_secs = b_req // sb

    alloc_cap = int(access.allocated_bytes or 0)
    if ar is not None and ar.tensor_shape and all(d > 0 for d in ar.tensor_shape):
        alloc_cap = max(alloc_cap, math.prod(int(d) for d in ar.tensor_shape) * elem_b)
    if access.unique_bytes > 0:
        alloc_cap = max(alloc_cap, int(access.unique_bytes))
    b_upper = min(b_req, _align_up_sector_bytes(alloc_cap, sb)) if alloc_cap > 0 else b_req
    b_lower = min(b_upper, sb) if b_req > 0 else 0
    dist_secs = b_upper // sb
    sh_fac = (float(b_req) / float(b_upper)) if b_upper > 0 else 1.0
    return SectorUnionResult(
        B_request=b_req,
        B_distinct=b_upper,
        distinct_sectors=dist_secs,
        sharing_factor=sh_fac,
        union_proof="bounded",
        requested_sectors=req_secs,
        B_distinct_lower=b_lower,
        B_distinct_upper=b_upper,
        physical_key=phys_key,
        sector_intervals=(),
        sector_footprint_exact=False,
    )


def _wave_task_windows(
    ar: AccessRelation, grid: GridPlan, tm: TaskMapping, access: MemoryAccess, axes: Set[str],
) -> Tuple[Tuple[int, ...], int, str]:
    """Return per-axis widths, multiplicity of identical projections and proof.

    A full wave grid describes independent reads. A partition on an axis
    absent from the address repeats the read, even on a partial output tile.
    Referenced axes must be partitioned *before* applying the address map.
    Older total wave counts cannot prove either the wave grid or repeats.
    """
    meta = ar.wave_lane_mapping or {}
    old = meta.get("wave_replication", meta.get("intra_cta_replication", 1))
    repeats = old if type(old) is int and old >= 1 else 1
    factor = meta.get("wave_replication_factor", 1)
    if "wave_axis_partitions" not in meta:
        proven = type(factor) is int and factor == 1 and type(old) is int and old >= 1
        return tm.tile_extents, repeats, "exact" if proven else "bounded"

    parts = meta["wave_axis_partitions"]
    width = meta.get("wave_width")
    if (ar.movement_contract != "direct_register" or access.direction != "read"
            or "wave_replication" in meta or "intra_cta_replication" in meta
            or not isinstance(parts, (tuple, list)) or len(parts) != len(tm.task_axes)
            or any(type(p) is not int or p < 1 or tile % p for tile, p in zip(tm.tile_extents, parts))
            or type(width) is not int or width < 1 or type(factor) is not int
            or access.active_lanes_per_wave > width or grid.active_predicate_fraction != 1.0
            or math.prod(parts) != factor or factor * width != grid.threads_per_cta):
        return tm.tile_extents, repeats, "bounded"
    windows = tuple(tile // p for tile, p in zip(tm.tile_extents, parts))
    # Equal products alone cannot distinguish two different wave grids.
    # A single affine coordinate supplies an independent projected span.
    if len(ar.index_sites) <= 1 and ar.access_class == "affine" and not any(ar.dim_axis_divisors):
        for d, terms in enumerate(ar.dim_axis_strides):
            if len(terms) != 1 or terms[0][0] not in tm.task_axes:
                continue
            axis, stride = terms[0]
            span = (windows[tm.task_axes.index(axis)] - 1) * abs(stride) + 1
            if ar.dim_window_extents[d] != min(span, ar.tensor_shape[d]):
                return tm.tile_extents, repeats, "bounded"
    repeats = math.prod(p for axis, p in zip(tm.task_axes, parts) if axis not in axes)
    return windows, repeats, "exact"


def compute_cohort_sector_union(
    access: MemoryAccess,
    grid: GridPlan,
    cohort_start_cta: int,
    cohort_ctas: int,
    iter_idx: int,
    sector_bytes: int,
) -> SectorUnionResult:
    """Count projected sector requests and physical addresses for one cohort iteration.

    Each declared wave window and direct index site requests each sector once.
    This is a lower bound on instruction-level traffic when a window is split
    across instructions. The allocation union never counts a sector twice.
    """
    sb = max(1, int(sector_bytes))
    ar = access.access_relation
    phys_key: Tuple[str, int, str] = (
        (
            str(ar.storage_base or ar.allocation_id),
            int(ar.allocation_version),
            str(ar.cache_domain_id or "l2:0"),
        )
        if ar is not None
        else (str(access.allocation_id), 0, "l2:0")
    )

    if cohort_ctas <= 0 or grid.productive_ctas <= 0:
        return SectorUnionResult(
            B_request=0,
            B_distinct=0,
            distinct_sectors=0,
            sharing_factor=1.0,
            union_proof="exact",
            requested_sectors=0,
            B_distinct_lower=0,
            B_distinct_upper=0,
            physical_key=phys_key,
            sector_intervals=(),
        )

    tm = grid.task_mapping
    if tm is None or ar is None:
        return _bounded_fallback_sector_union(access, cohort_ctas, sb, phys_key)

    cta_lo = max(0, int(cohort_start_cta))
    tm_total = tm.total_tasks
    if grid.productive_ctas >= cta_lo + int(cohort_ctas):
        grid_cap = min(grid.launched_ctas, grid.productive_ctas, tm_total)
    else:
        grid_cap = min(cta_lo + min(int(cohort_ctas), grid.productive_ctas), tm_total)
    cta_hi = min(grid_cap, cta_lo + int(cohort_ctas))
    if cta_hi <= cta_lo:
        return SectorUnionResult(
            B_request=0,
            B_distinct=0,
            distinct_sectors=0,
            sharing_factor=1.0,
            union_proof="exact",
            requested_sectors=0,
            B_distinct_lower=0,
            B_distinct_upper=0,
            physical_key=phys_key,
            sector_intervals=(),
        )

    if access.is_indirect or ar.access_class in (
        "indirect",
        "unstructured",
        "value_dependent_bounded",
        "general_value_dependent",
    ):
        return _bounded_fallback_sector_union(access, cta_hi - cta_lo, sb, phys_key)

    seg_map: Dict[str, Tuple[int, ...]] = dict(tm.segment_lengths)
    for ax_s, lens_s in ar.segment_lengths:
        seg_map[ax_s] = lens_s
    if (tm.segment_binding_ref is not None or ar.access_class == "segmented") and not seg_map:
        return _bounded_fallback_sector_union(access, cta_hi - cta_lo, sb, phys_key)

    taps = _synthesize_canonical_taps(ar)
    if taps is None:
        return _bounded_fallback_sector_union(access, cta_hi - cta_lo, sb, phys_key)

    rank = len(ar.tensor_shape)
    if any(int(ext) <= 0 for ext in ar.tensor_shape):
        return SectorUnionResult(
            B_request=0,
            B_distinct=0,
            distinct_sectors=0,
            sharing_factor=1.0,
            union_proof="exact",
            requested_sectors=0,
            B_distinct_lower=0,
            B_distinct_upper=0,
            physical_key=phys_key,
            sector_intervals=(),
        )

    all_ref_axes_list: List[str] = []
    seen_axes: Set[str] = set()
    dim_axes_list: List[List[str]] = [[] for _ in range(rank)]
    dim_seen_list: List[Set[str]] = [set() for _ in range(rank)]
    for d_nodes, _ in taps:
        for d_i in range(rank):
            if not _collect_serialized_expr_axes(d_nodes[d_i], dim_axes_list[d_i], dim_seen_list[d_i]):
                return _bounded_fallback_sector_union(access, cta_hi - cta_lo, sb, phys_key)
            for ax_n in dim_axes_list[d_i]:
                if ax_n not in seen_axes:
                    seen_axes.add(ax_n)
                    all_ref_axes_list.append(ax_n)
    all_ref_axes = tuple(all_ref_axes_list)

    task_ax_idx: Dict[str, int] = {ax_n: idx for idx, ax_n in enumerate(tm.task_axes)}
    non_task_axes = tuple(ax_n for ax_n in all_ref_axes if ax_n not in task_ax_idx)
    wave_windows, intra_cta_rep, proof = _wave_task_windows(ar, grid, tm, access, seen_axes)

    # Precompute non-task (loop/filter) axis window rules per split_idx
    non_task_spec: Dict[str, Tuple[int, int, int]] = {}
    for nt_ax in non_task_axes:
        found_d = -1
        coeff_nt = 1
        other_task_span = 0
        for d_i in range(rank):
            if nt_ax in dim_seen_list[d_i]:
                found_d = d_i
                node_d0 = taps[0][0][d_i]
                if str(node_d0.get("kind", "")) == "affine":
                    for p in node_d0.get("terms", ()):
                        p_ax = str(p[0])
                        p_c = int(p[1])
                        if p_ax == nt_ax and p_c != 0:
                            coeff_nt = abs(p_c)
                        elif p_ax in task_ax_idx and p_c != 0:
                            other_task_span += (wave_windows[task_ax_idx[p_ax]] - 1) * abs(p_c)
                break
        if found_d >= 0:
            step_d = int(ar.dim_loop_step[found_d]) if found_d < len(ar.dim_loop_step) else 0
            win_d = int(ar.dim_window_extents[found_d]) if found_d < len(ar.dim_window_extents) else 1
            shape_d = int(ar.tensor_shape[found_d])
            if step_d > 0:
                ax_step = max(1, step_d // max(1, coeff_nt))
                rem_w = max(0, win_d - 1 - other_task_span)
                ax_win = (rem_w // max(1, coeff_nt)) + 1 if other_task_span > 0 else max(1, win_d // max(1, coeff_nt))
                non_task_spec[nt_ax] = (ax_step, ax_win, max(1, shape_d // max(1, coeff_nt)))
            else:
                rem_w = max(0, win_d - 1 - other_task_span)
                ax_win = (rem_w // max(1, coeff_nt)) + 1
                non_task_spec[nt_ax] = (0, max(1, ax_win), max(1, shape_d))
        else:
            non_task_spec[nt_ax] = (1, 1, 0)

    # Identify parent axis for any segmented axis in `seg_map`
    seg_parent_idx: Dict[str, Optional[int]] = {}
    for s_ax in seg_map:
        p_found: Optional[int] = None
        for idx_p, cand_p in enumerate(tm.task_axes):
            if cand_p != s_ax and tm.tile_extents[idx_p] == 1:
                p_found = idx_p
                break
        if p_found is None:
            for idx_p, cand_p in enumerate(tm.task_axes):
                if cand_p != s_ax:
                    p_found = idx_p
                    break
        seg_parent_idx[s_ax] = p_found

    # Deduplicate active axis boxes across CTAs in [cta_lo, cta_hi)
    box_counts: Dict[Tuple[Tuple[int, int], ...], int] = {}
    has_adb = bool(tm.active_domain_bounds)
    sf = tm.split_factor
    it_i = int(iter_idx)

    for cid in range(cta_lo, cta_hi):
        t_coords, split_idx = tm.cta_to_task_coords(cid)
        # Check if any task axis (even one not referenced directly in `ar`) predicates off this CTA
        cta_active = True
        task_ranges: List[Tuple[int, int]] = []
        for ax_i, ax_n in enumerate(tm.task_axes):
            t_ext = tm.tile_extents[ax_i]
            d_lo = tm.active_domain_bounds[ax_i][0] if has_adb else 0
            a_lo = d_lo + t_coords[ax_i] * t_ext
            a_hi = a_lo + t_ext
            if has_adb:
                a_hi = min(a_hi, tm.active_domain_bounds[ax_i][1])
            if ax_n in seg_map:
                p_idx = seg_parent_idx.get(ax_n)
                s_lens = seg_map[ax_n]
                if p_idx is None:
                    return _bounded_fallback_sector_union(access, cta_hi - cta_lo, sb, phys_key)
                p_lo_c = (tm.active_domain_bounds[p_idx][0] if has_adb else 0) + t_coords[p_idx] * tm.tile_extents[p_idx]
                p_hi_c = p_lo_c + tm.tile_extents[p_idx]
                if has_adb:
                    p_hi_c = min(p_hi_c, tm.active_domain_bounds[p_idx][1])
                if p_hi_c <= p_lo_c:
                    cta_active = False
                    break
                if p_hi_c - p_lo_c == 1:
                    seg_len = s_lens[p_lo_c] if 0 <= p_lo_c < len(s_lens) else 0
                    a_hi = min(a_hi, d_lo + seg_len)
                else:
                    distinct_sl = {s_lens[pv] if 0 <= pv < len(s_lens) else 0 for pv in range(p_lo_c, p_hi_c)}
                    if len(distinct_sl) == 1:
                        a_hi = min(a_hi, d_lo + next(iter(distinct_sl)))
                    else:
                        return _bounded_fallback_sector_union(access, cta_hi - cta_lo, sb, phys_key)
            if a_hi <= a_lo:
                cta_active = False
                break
            task_ranges.append((a_lo, a_hi))

        if not cta_active:
            continue

        box_list: List[Tuple[int, int]] = []
        for ax_n in all_ref_axes:
            if ax_n in task_ax_idx:
                box_list.append(task_ranges[task_ax_idx[ax_n]])
            else:
                ax_step, ax_win, total_ext = non_task_spec[ax_n]
                if ax_step > 0:
                    if sf > 1 and (tm.split_axis is None or tm.split_axis == ax_n):
                        if total_ext > 0:
                            total_steps = (total_ext + ax_step - 1) // ax_step
                            steps_per_split = max(1, (total_steps + sf - 1) // sf)
                            chunk = steps_per_split * ax_step
                            k_lo = split_idx * chunk + it_i * ax_step
                            k_hi = min((split_idx + 1) * chunk, k_lo + ax_win)
                        else:
                            k_lo = (split_idx + it_i * sf) * ax_step
                            k_hi = k_lo + ax_win
                    else:
                        k_lo = it_i * ax_step
                        k_hi = k_lo + ax_win
                else:
                    k_lo = 0
                    k_hi = ax_win
                if k_hi <= k_lo:
                    cta_active = False
                    break
                box_list.append((k_lo, k_hi))

        if cta_active:
            box_tup = tuple(box_list)
            box_counts[box_tup] = box_counts.get(box_tup, 0) + 1

    if not box_counts:
        return SectorUnionResult(
            B_request=0,
            B_distinct=0,
            distinct_sectors=0,
            sharing_factor=1.0,
            union_proof="exact",
            requested_sectors=0,
            B_distinct_lower=0,
            B_distinct_upper=0,
            physical_key=phys_key,
            sector_intervals=(),
        )

    # Split the unique boxes, not every CTA. Each partition is anchored at
    # the original tile boundary. Never rebalance a clipped tail over waves.
    if wave_windows != tm.tile_extents:
        for pos, axis in enumerate(all_ref_axes):
            if axis not in task_ax_idx:
                continue
            idx = task_ax_idx[axis]
            step = wave_windows[idx]
            if step == tm.tile_extents[idx]:
                continue
            projected: Dict[Tuple[Tuple[int, int], ...], int] = {}
            for box, mult in box_counts.items():
                lo, hi = box[pos]
                for start in range(lo, hi, step):
                    part = box[:pos] + ((start, min(start + step, hi)),) + box[pos + 1:]
                    projected[part] = projected.get(part, 0) + mult
            box_counts = projected

    # Check Fast Path 1: single-tap, separable single-axis unit-stride contiguous inner dim + sector-aligned outer rows
    is_separable_single_tap = len(taps) == 1 and (
        sum(len(s) for s in dim_seen_list) == len(seen_axes)
    )
    if (
        is_separable_single_tap
        and rank >= 2
        and (ar.element_bits % 8) == 0
        and (ar.origin_bits % 8) == 0
    ):
        d_nodes0, s_strides0 = taps[0]
        elem_b = ar.element_bits // 8
        origin_b = ar.origin_bits // 8
        inner_node = d_nodes0[rank - 1]
        inner_terms = (
            tuple((str(p[0]), int(p[1])) for p in inner_node.get("terms", ()) if int(p[1]) != 0)
            if str(inner_node.get("kind", "")) == "affine"
            else ()
        )
        outer_strides_b = [s_strides0[d] // 8 for d in range(rank - 1)]
        if (
            len(inner_terms) == 1
            and inner_terms[0][1] == 1
            and s_strides0[rank - 1] == ar.element_bits
            and all((s_strides0[d] % 8) == 0 and outer_strides_b[d] > 0 and (outer_strides_b[d] % sb) == 0 for d in range(rank - 1))
            and (origin_b % sb) == 0
            and ar.tensor_shape[rank - 1] * elem_b <= min(outer_strides_b)
        ):
            # Exact aligned-row decomposition: distinct outer row tuples map to 100% disjoint sector sets!
            inner_ax = inner_terms[0][0]
            inner_off = int(inner_node.get("offset", 0))
            inner_ax_pos = all_ref_axes.index(inner_ax)
            origin_sec = origin_b // sb
            outer_pitch_secs = [st_b // sb for st_b in outer_strides_b]

            # Ultra-fast 2D unit-stride affine row-interval specialization (`A[m, k]`, `B[n, k]`)
            outer0 = d_nodes0[0]
            outer0_terms = (
                tuple((str(p[0]), int(p[1])) for p in outer0.get("terms", ()) if int(p[1]) != 0)
                if (rank == 2 and str(outer0.get("kind", "")) == "affine")
                else ()
            )
            if rank == 2 and len(outer0_terms) == 1 and outer0_terms[0][1] == 1:
                row_ax = outer0_terms[0][0]
                row_off = int(outer0.get("offset", 0))
                row_ax_pos = all_ref_axes.index(row_ax)
                row_shape = ar.tensor_shape[0]
                col_shape = ar.tensor_shape[1]
                row_pitch_sec = outer_pitch_secs[0]

                req_secs_total = 0
                by_inner_sec: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
                for box, mult in box_counts.items():
                    r_lo_raw, r_hi_raw = box[row_ax_pos]
                    c_lo_raw, c_hi_raw = box[inner_ax_pos]
                    r_lo = max(0, r_lo_raw + row_off)
                    r_hi = min(row_shape, r_hi_raw + row_off)
                    c_lo = max(0, c_lo_raw + inner_off)
                    c_hi = min(col_shape, c_hi_raw + inner_off)
                    if r_hi <= r_lo or c_hi <= c_lo:
                        continue
                    in_sec_lo = (c_lo * elem_b) // sb
                    in_sec_hi = ((c_hi * elem_b - 1) // sb) + 1
                    secs_per_row = in_sec_hi - in_sec_lo
                    req_secs_total += mult * (r_hi - r_lo) * secs_per_row * intra_cta_rep
                    by_inner_sec.setdefault((in_sec_lo, in_sec_hi), []).append((r_lo, r_hi))

                # Subtiles of the contiguous axis often share the same row
                # ranges. Merge their columns after counting all requests.
                if len(by_inner_sec) > 1 and wave_windows != tm.tile_extents:
                    common = next(iter(by_inner_sec.values()))
                    if all(rows == common for rows in by_inner_sec.values()):
                        by_inner_sec = {iv: common for iv in _merge_sector_intervals(list(by_inner_sec))}
                if len(by_inner_sec) == 1:
                    (in_s0, in_s1), r_ivs_raw = next(iter(by_inner_sec.items()))
                    merged_rows = _merge_sector_intervals(r_ivs_raw)
                    dist_rows = _count_sector_intervals(merged_rows)
                    secs_per_r = in_s1 - in_s0
                    dist_secs = dist_rows * secs_per_r
                    if in_s0 == 0 and secs_per_r == row_pitch_sec:
                        sec_ivs = tuple(
                            (origin_sec + rl * row_pitch_sec, origin_sec + rh * row_pitch_sec)
                            for rl, rh in merged_rows
                        )
                    elif dist_rows <= 65536:
                        sec_ivs = tuple(
                            (origin_sec + r_i * row_pitch_sec + in_s0, origin_sec + r_i * row_pitch_sec + in_s1)
                            for rl, rh in merged_rows
                            for r_i in range(rl, rh)
                        )
                    else:
                        sec_ivs = ()
                    b_req = req_secs_total * sb
                    b_dist = dist_secs * sb
                    sh_f = (float(b_req) / float(b_dist)) if b_dist > 0 else 1.0
                    return SectorUnionResult(
                        B_request=b_req,
                        B_distinct=b_dist,
                        distinct_sectors=dist_secs,
                        sharing_factor=sh_f,
                        union_proof=proof,
                        requested_sectors=req_secs_total,
                        B_distinct_lower=b_dist,
                        B_distinct_upper=b_dist,
                        physical_key=phys_key,
                        sector_intervals=sec_ivs,
                    )

    # General Exact Path (handles 1D/2D/3D/ND tiles, dilated/multi-tap stencils, quotients, diagonals, aliases, tails)
    import itertools

    is_multi_tap_direct = (
        len(taps) > 1
        and ar.movement_contract == "direct_register"
        and access.direction != "staged_global_to_shared"
    )
    # Equal coordinate maps touch the same sectors. Reuse the separable
    # interval union, preserving request multiplicity for independent loads
    # and the original point-enumeration proof budget for each box.
    repeated = (
        len(taps) > 1
        and all(t == taps[0] for t in taps[1:])
        and sum(map(len, dim_seen_list)) == len(seen_axes)
        and all(d.get("kind") == "affine" and len(d.get("terms", ())) <= 1 for d in taps[0][0])
    )
    req_secs_acc = 0
    all_cohort_sec_ivs: List[Tuple[int, int]] = []

    for box, mult in box_counts.items():
        ax_map = dict(zip(all_ref_axes, box))
        if repeated and len(taps) * math.prod(hi - lo for lo, hi in box) > 262144:
            return _bounded_fallback_sector_union(access, cta_hi - cta_lo, sb, phys_key)
        if is_separable_single_tap or repeated:
            d_nodes0, s_strides0 = taps[0]
            per_dim_coords: List[Tuple[int, ...]] = []
            empty_box = False
            coord_prod = 1
            for d_i in range(rank):
                coords_d = _eval_1d_dim_coords(
                    d_nodes0[d_i],
                    dim_axes_list[d_i],
                    ax_map,
                    int(ar.tensor_shape[d_i]),
                )
                if coords_d is None:
                    return _bounded_fallback_sector_union(access, cta_hi - cta_lo, sb, phys_key)
                if not coords_d:
                    empty_box = True
                    break
                per_dim_coords.append(coords_d)
                coord_prod *= len(coords_d)
            if empty_box:
                continue
            if rank == 0:
                b0 = int(ar.origin_bits)
                b1 = b0 + int(ar.element_bits)
                s0 = (b0 // 8) // sb
                s1 = ((b1 - 1) // 8) // sb + 1
                box_ivs = ((s0, s1),)
            else:
                # Compress innermost dimension runs into contiguous byte/sector spans when inner stride == element_bits
                last_st = s_strides0[rank - 1]
                last_coords = per_dim_coords[rank - 1]
                inner_runs: List[Tuple[int, int]] = []
                if last_st == ar.element_bits and len(last_coords) > 1:
                    run_start = last_coords[0]
                    run_prev = last_coords[0]
                    for cv in last_coords[1:]:
                        if cv == run_prev + 1:
                            run_prev = cv
                        else:
                            inner_runs.append((run_start * last_st, (run_prev + 1) * last_st))
                            run_start = cv
                            run_prev = cv
                    inner_runs.append((run_start * last_st, (run_prev + 1) * last_st))
                else:
                    for cv in last_coords:
                        b_off = cv * last_st
                        inner_runs.append((b_off, b_off + int(ar.element_bits)))

                outer_prod = math.prod(len(per_dim_coords[d]) for d in range(rank - 1)) if rank > 1 else 1
                if outer_prod * len(inner_runs) > 262144:
                    return _bounded_fallback_sector_union(access, cta_hi - cta_lo, sb, phys_key)

                raw_box_ivs: List[Tuple[int, int]] = []
                if rank == 1:
                    for r_b0, r_b1 in inner_runs:
                        bit0 = int(ar.origin_bits) + r_b0
                        bit1 = int(ar.origin_bits) + r_b1
                        raw_box_ivs.append(((bit0 // 8) // sb, ((bit1 - 1) // 8) // sb + 1))
                elif rank == 2 and len(inner_runs) == 1:
                    # One contiguous run per row, possibly crossing a
                    # sector boundary or sharing a sector with another row.
                    start, stop = inner_runs[0]
                    sector_bits = sb * 8
                    first = ar.origin_bits + start
                    last = ar.origin_bits + stop - 1
                    raw_box_ivs = [((first + off) // sector_bits, (last + off) // sector_bits + 1)
                                   for off in (y * s_strides0[0] for y in per_dim_coords[0])]
                else:
                    outer_strides = s_strides0[: rank - 1]
                    for outer_pt in itertools.product(*per_dim_coords[: rank - 1]):
                        base_bit = int(ar.origin_bits) + sum(
                            outer_pt[d] * outer_strides[d] for d in range(rank - 1)
                        )
                        for r_b0, r_b1 in inner_runs:
                            bit0 = base_bit + r_b0
                            bit1 = base_bit + r_b1
                            raw_box_ivs.append(((bit0 // 8) // sb, ((bit1 - 1) // 8) // sb + 1))
                box_ivs = _merge_sector_intervals(raw_box_ivs)

            box_sec_cnt = _count_sector_intervals(box_ivs)
            requests = len(taps) if is_multi_tap_direct else 1
            req_secs_acc += mult * box_sec_cnt * intra_cta_rep * requests
            all_cohort_sec_ivs.extend(box_ivs)
        else:
            # Coupled multi-dim (e.g. X[i, i]) or multi-tap access: joint evaluation over active axis box
            box_vol = 1
            ax_ranges_iter: List[range] = []
            for lo_b, hi_b in box:
                box_vol *= (hi_b - lo_b)
                if box_vol * max(1, len(taps)) > 262144:
                    return _bounded_fallback_sector_union(access, cta_hi - cta_lo, sb, phys_key)
                ax_ranges_iter.append(range(lo_b, hi_b))

            per_tap_ivs: List[Tuple[Tuple[int, int], ...]] = []
            union_tap_raw: List[Tuple[int, int]] = []
            pts_iter = [()] if not all_ref_axes else itertools.product(*ax_ranges_iter)
            pts_list = list(pts_iter)
            for d_nodes_t, s_strides_t in taps:
                tap_raw: List[Tuple[int, int]] = []
                for pt in pts_list:
                    env_pt = dict(zip(all_ref_axes, pt))
                    bit_pos = int(ar.origin_bits)
                    in_bounds = True
                    for d_i in range(rank):
                        ev_d = _eval_serialized_index_expr(d_nodes_t[d_i], env_pt)
                        if ev_d is None:
                            return _bounded_fallback_sector_union(access, cta_hi - cta_lo, sb, phys_key)
                        if ev_d < 0 or ev_d >= int(ar.tensor_shape[d_i]):
                            in_bounds = False
                            break
                        bit_pos += ev_d * s_strides_t[d_i]
                    if in_bounds:
                        bit_end = bit_pos + int(ar.element_bits)
                        tap_raw.append(((bit_pos // 8) // sb, ((bit_end - 1) // 8) // sb + 1))
                merged_t = _merge_sector_intervals(tap_raw)
                per_tap_ivs.append(merged_t)
                union_tap_raw.extend(merged_t)

            merged_box_union = _merge_sector_intervals(union_tap_raw)
            if is_multi_tap_direct:
                box_req_s = sum(_count_sector_intervals(t_iv) for t_iv in per_tap_ivs) * intra_cta_rep
            else:
                box_req_s = _count_sector_intervals(merged_box_union) * intra_cta_rep
            req_secs_acc += mult * box_req_s
            all_cohort_sec_ivs.extend(merged_box_union)

    final_ivs = _merge_sector_intervals(all_cohort_sec_ivs)
    dist_secs_final = _count_sector_intervals(final_ivs)
    b_req_final = req_secs_acc * sb
    b_dist_final = dist_secs_final * sb
    sh_final = (float(b_req_final) / float(b_dist_final)) if b_dist_final > 0 else 1.0
    return SectorUnionResult(
        B_request=b_req_final,
        B_distinct=b_dist_final,
        distinct_sectors=dist_secs_final,
        sharing_factor=sh_final,
        union_proof=proof,
        requested_sectors=req_secs_acc,
        B_distinct_lower=b_dist_final,
        B_distinct_upper=b_dist_final,
        physical_key=phys_key,
        sector_intervals=final_ivs,
    )


class _TimeFenwickTree:
    """1-indexed Fenwick tree over event timestamps `[1 .. max_t]` for exact O(log T) Mattson stack distance."""

    def __init__(self, max_t: int) -> None:
        self._n = max(1, int(max_t))
        self._tree = [0.0] * (self._n + 2)

    def add(self, idx: int, delta: float) -> None:
        i = int(idx)
        if i <= 0:
            return
        n = self._n + 1
        tree = self._tree
        while i <= n:
            tree[i] += delta
            i += i & (-i)

    def prefix_sum(self, idx: int) -> float:
        i = min(self._n + 1, int(idx))
        acc = 0.0
        tree = self._tree
        while i > 0:
            acc += tree[i]
            i -= i & (-i)
        return acc

    def range_sum(self, lo_inclusive: int, hi_inclusive: int) -> float:
        if hi_inclusive < lo_inclusive or hi_inclusive <= 0:
            return 0.0
        return max(0.0, self.prefix_sum(hi_inclusive) - self.prefix_sum(max(0, lo_inclusive - 1)))


@dataclass(frozen=True)
class _R3AccessCohortLedger:
    """Exact per-(cohort, access) R3 byte conservation & P34 delivery summary."""

    access_id: str
    phys_id: str
    bypasses_l2: bool
    union_proof: str
    u_r: float
    u_w: float
    b_request: float
    b_distinct_cohort: float
    b_hit_central: float
    b_merged_central: float
    b_fill_central: float
    b_hit_opt: float
    b_merged_opt: float
    b_fill_opt: float
    b_hit_cons: float
    b_merged_cons: float
    b_fill_cons: float
    b_write_tx: float
    b_write_hbm: float
    mean_sharing_factor: float
    row_span_bytes: int
    pitch_layout: str
    movement_route: str
    entry_warm_hit_bytes: int
    dirty_writeback_bytes: int
    sector_footprint_exact: bool = True

    @property
    def requires_sector_pricing(self) -> bool:
        """Partial fills of amplified reads do not identify useful miss bytes.

        Two reads of different halves of a sector can deliver one sector of
        useful data with just one fill. Dividing that fill by the request
        amplification would lose half the work. The same sector counts can
        also describe two reads of the same half, so use physical bytes.
        """
        return (0.0 < self.u_r < self.b_request
                and any(0.0 < fill < self.b_request
                        for fill in (self.b_fill_central, self.b_fill_opt, self.b_fill_cons)))


def _infer_p34_row_span_and_layout(acc: MemoryAccess) -> Tuple[int, str]:
    ar = acc.access_relation
    span_b = int(acc.cta_contiguous_span_bytes)
    if span_b <= 0 and ar is not None and ar.dim_window_extents:
        if ar.tensor_strides_bits[-1] != ar.element_bits:
            return 0, "unsupported"
        span_b = (ar.dim_window_extents[-1] * ar.element_bits + 7) // 8
    if span_b <= 0:
        if acc.lane_address_pattern != "contiguous":
            return 0, "unsupported"
        span_b = acc.active_lanes_per_wave * acc.vector_bytes_per_lane

    pitch_b = int(acc.row_pitch_bytes)
    if pitch_b <= 0 and ar is not None and len(ar.tensor_strides_bits) >= 2:
        pitch_bits = ar.tensor_strides_bits[-2]
        if pitch_bits <= 0 or pitch_bits % 8:
            return span_b, "unsupported"
        pitch_b = pitch_bits // 8
    # The profile names each calibrated pitch explicitly. An unmeasured
    # stride must miss the table, even if it also separates adjacent rows.
    if pitch_b > span_b:
        return span_b, f"pitched_{pitch_b}B"
    if pitch_b and pitch_b < span_b:
        return span_b, "unsupported"
    return span_b, "packed_aligned"


def _infer_p34_movement_route(
    acc: MemoryAccess,
    staging_mode: Optional[str],
    staging_depth: int,
) -> Tuple[str, Optional[int]]:
    ar = acc.access_relation
    mc = str(ar.movement_contract).strip().lower() if ar is not None else ""
    sm = str(staging_mode or "").strip().lower()
    # A phase can stage only one operand. Its mode describes *how* to
    # service a staged access, and cannot turn a direct read into one.
    if mc == "shared_broadcast":
        return "unsupported", None
    if acc.direction != "staged_global_to_shared" and mc != "staged_shared":
        return "direct_global", None
    if sm in ("sync_global_to_shared", "shared_stage") or (not sm and staging_depth == 1):
        return "sync_global_to_shared", staging_depth
    if sm in ("", "async_global_to_shared"):
        return "async_global_to_shared", staging_depth
    return "unsupported", None


def _overlapping_sectors(groups: Sequence[Sequence[Tuple[int, int]]]) -> int:
    """Subtract only proven overlap across views, preserving each view's requests."""
    runs = [iv for group in groups for iv in group]
    return _count_sector_intervals(runs) - _count_sector_intervals(_merge_sector_intervals(runs))


def _execute_r3_cohort_spatial_plan(
    eff_cache_state: L2CacheState,
    norm_accesses: Tuple[MemoryAccess, ...],
    full_grid: GridPlan,
    residency: ResidencyResult,
    comp: CompiledProfile,
    ctx: ExecutionContext,
    *,
    iterations: int,
    recomputation_multiplier: int,
    cohort_cap: int,
    alignment_offset_bytes: Optional[int],
    staging_mode: Optional[str],
    staging_depth: int,
) -> Tuple[
    L2CacheState,
    PhaseCacheDemand,
    Mapping[Tuple[int, int], Tuple[ServiceEstimate, Mapping[str, Any]]],
    ServiceEstimate,
    Mapping[str, Any],
    bool,
]:
    """Execute cohort-ordered P34-A survival + fill-merging ledger and P34-B hierarchical service equation."""
    assert comp.p34_survival is not None
    p34_surv = comp.p34_survival
    p34_deliv = comp.p34_delivery
    read_sec = max(1, int(comp.read_sector_bytes or comp.cache_line_bytes or 128))
    write_sec = max(1, int(comp.write_sector_bytes or comp.cache_line_bytes or 64))
    wave_width = max(1, int(comp.wave_width or 64))
    cu_count = max(1, int(comp.cu_count or 1))
    waves_per_cta = math.ceil(full_grid.threads_per_cta / float(wave_width))
    total_prod = full_grid.productive_ctas
    eff_cap = max(1, int(cohort_cap))

    cohorts_bounds: List[Tuple[int, int]] = []
    for c_st in range(0, total_prod, eff_cap):
        cohorts_bounds.append((c_st, min(eff_cap, total_prod - c_st)))
    num_cohorts = len(cohorts_bounds)
    eff_iters = max(1, int(iterations) * max(1, int(recomputation_multiplier)))

    # 1. Pre-evaluate exact cohort-step sector unions across (cohort, iter, access)
    step_unions: Dict[Tuple[int, int, int], SectorUnionResult] = {}
    endpoints_by_phys: Dict[Tuple[str, int, str], Set[int]] = {}
    read_acc_indices: List[int] = []
    read_keys: Dict[int, Tuple[str, int, str]] = {}
    reads_by_key: Dict[Tuple[str, int, str], List[int]] = {}
    for a_idx, acc in enumerate(norm_accesses):
        if acc.direction in ("read", "staged_global_to_shared", "rmw"):
            read_acc_indices.append(a_idx)
            key = (_physical_allocation_id(acc, eff_cache_state.alias_to_phys),
                   acc.access_relation.allocation_version if acc.access_relation is not None else 0,
                   _access_cache_domain_id(acc))
            read_keys[a_idx] = key
            if not _access_bypasses_l2(acc.cache_policy):
                reads_by_key.setdefault(key, []).append(a_idx)
    alias_groups = [group for group in reads_by_key.values() if len(group) > 1]
    cohort_overlap: Dict[int, int] = {}

    for c_idx, (c_st, c_cnt) in enumerate(cohorts_bounds):
        for it_i in range(eff_iters):
            base_iter = it_i % max(1, int(iterations))
            for a_idx in read_acc_indices:
                acc = norm_accesses[a_idx]
                u_res = compute_cohort_sector_union(acc, full_grid, c_st, c_cnt, base_iter, read_sec)
                if u_res.physical_key != read_keys[a_idx]:
                    u_res = replace(u_res, physical_key=read_keys[a_idx])
                step_unions[(c_idx, it_i, a_idx)] = u_res
                if not _access_bypasses_l2(acc.cache_policy) and u_res.sector_intervals:
                    ep_set = endpoints_by_phys.setdefault(u_res.physical_key, set())
                    for s_lo, s_hi in u_res.sector_intervals:
                        ep_set.add(s_lo)
                        ep_set.add(s_hi)

    # Seed entry-warm intervals into coordinate compression so incoming L2 warmth participates in stack distance
    entry_by_phys_dom: Dict[Tuple[str, str], L2CacheEntry] = {
        (e.phys_id, e.cache_domain_id): e for e in eff_cache_state.entries if int(e.resident_bytes) > 0
    }
    for p_key, ep_set in endpoints_by_phys.items():
        phys_alias_id = _resolve_alias_chain(p_key[0], eff_cache_state.alias_to_phys)
        warm_e = entry_by_phys_dom.get((phys_alias_id, p_key[2])) or entry_by_phys_dom.get((p_key[0], p_key[2]))
        if warm_e is not None and warm_e.resident_sector_intervals and warm_e.sector_bytes == read_sec:
            for w_lo, w_hi in warm_e.resident_sector_intervals:
                ep_set.add(w_lo)
                ep_set.add(w_hi)

    # Build elementary compressed sector blocks per physical key (`100%` exact for any address span up to TiBs!)
    elem_starts_by_phys: Dict[Tuple[str, int, str], np.ndarray] = {}
    elem_bytes_by_phys: Dict[Tuple[str, int, str], np.ndarray] = {}
    elem_last_t_by_phys: Dict[Tuple[str, int, str], np.ndarray] = {}
    entry_warm_frac_by_phys: Dict[Tuple[str, int, str], float] = {}

    for p_key, ep_set in endpoints_by_phys.items():
        if len(ep_set) < 2:
            continue
        sorted_eps = np.asarray(sorted(ep_set), dtype=np.int64)
        starts = sorted_eps[:-1]
        widths_bytes = (sorted_eps[1:] - starts).astype(np.float64) * float(read_sec)
        last_t = np.full(len(starts), -1, dtype=np.int32)

        phys_alias_id = _resolve_alias_chain(p_key[0], eff_cache_state.alias_to_phys)
        warm_e = entry_by_phys_dom.get((phys_alias_id, p_key[2])) or entry_by_phys_dom.get((p_key[0], p_key[2]))
        w_frac = 0.0
        if warm_e is not None and int(warm_e.resident_bytes) > 0 and int(warm_e.version) == p_key[1]:
            if warm_e.resident_sector_intervals and warm_e.sector_bytes == read_sec:
                w_frac = 1.0
                for w_lo, w_hi in warm_e.resident_sector_intervals:
                    i0 = int(np.searchsorted(starts, w_lo, side="left"))
                    i1 = int(np.searchsorted(starts, w_hi, side="left"))
                    if i1 > i0:
                        last_t[i0:i1] = 0
            else:
                n_alloc_b = max(int(warm_e.allocated_bytes), int(warm_e.resident_bytes), 1)
                w_frac = min(1.0, float(warm_e.resident_bytes) / float(n_alloc_b))
                last_t[:] = 0

        elem_starts_by_phys[p_key] = starts
        elem_bytes_by_phys[p_key] = widths_bytes
        elem_last_t_by_phys[p_key] = last_t
        entry_warm_frac_by_phys[p_key] = w_frac

    max_events = num_cohorts * eff_iters * max(1, len(norm_accesses)) + 4
    fenwick = _TimeFenwickTree(max_events)
    cur_t = 0

    # Accumulators per (cohort, access_idx)
    cohort_acc_ledgers: Dict[Tuple[int, int], _R3AccessCohortLedger] = {}
    acc_distinct_total_bytes: Dict[int, float] = {a_i: 0.0 for a_i in range(len(norm_accesses))}
    uncredited_warm_rem: Dict[str, int] = {
        e.phys_id: int(e.uncredited_entry_warm_bytes)
        for e in eff_cache_state.entries
        if e.version == 0 and int(e.uncredited_entry_warm_bytes) > 0
    }
    phase_warm_applied_by_phys: Dict[str, int] = {}

    # Precompute tx_info per access
    tx_by_acc: Dict[int, Mapping[str, Any]] = {}
    for a_idx, acc in enumerate(norm_accesses):
        if acc.direction in ("shared_read", "shared_write"):
            continue
        tx_by_acc[a_idx] = compute_access_transactions(acc, comp, alignment_offset_bytes=alignment_offset_bytes)

    for c_idx, (c_st, c_cnt) in enumerate(cohorts_bounds):
        c_grid = replace(full_grid, productive_ctas=c_cnt)
        # Running read accumulators across iterations for cohort `c_idx`
        c_req = {a_i: 0.0 for a_i in read_acc_indices}
        c_dist_step_sum = {a_i: 0.0 for a_i in read_acc_indices}
        c_hit_c = {a_i: 0.0 for a_i in read_acc_indices}
        c_mrg_c = {a_i: 0.0 for a_i in read_acc_indices}
        c_fil_c = {a_i: 0.0 for a_i in read_acc_indices}
        c_hit_o = {a_i: 0.0 for a_i in read_acc_indices}
        c_mrg_o = {a_i: 0.0 for a_i in read_acc_indices}
        c_fil_o = {a_i: 0.0 for a_i in read_acc_indices}
        c_hit_k = {a_i: 0.0 for a_i in read_acc_indices}
        c_mrg_k = {a_i: 0.0 for a_i in read_acc_indices}
        c_fil_k = {a_i: 0.0 for a_i in read_acc_indices}
        c_warm_hit = {a_i: 0 for a_i in read_acc_indices}
        c_proof = {a_i: "exact" for a_i in read_acc_indices}
        c_footprint_exact = {a_i: True for a_i in read_acc_indices}
        c_cohort_ivs: Dict[int, List[Tuple[int, int]]] = {a_i: [] for a_i in read_acc_indices}

        for it_i in range(eff_iters):
            d_step_bytes = 0.0
            for a_i in read_acc_indices:
                u_step = step_unions[(c_idx, it_i, a_i)]
                if not _access_bypasses_l2(norm_accesses[a_i].cache_policy):
                    d_step_bytes += float(u_step.B_distinct)
            for group in alias_groups:
                d_step_bytes -= read_sec * _overlapping_sectors(
                    [step_unions[(c_idx, it_i, a_i)].sector_intervals for a_i in group]
                )

            if d_step_bytes > 0.0:
                p_st_c, p_st_lo, p_st_hi = p34_surv.query_survival(max(float(read_sec), d_step_bytes))
            else:
                p_st_c, p_st_lo, p_st_hi = 1.0, 1.0, 1.0

            for a_i in read_acc_indices:
                acc = norm_accesses[a_i]
                u_res = step_unions[(c_idx, it_i, a_i)]
                if u_res.union_proof != "exact":
                    c_proof[a_i] = u_res.union_proof
                if not u_res.sector_footprint_exact:
                    c_footprint_exact[a_i] = False
                b_req_s = float(u_res.B_request)
                b_dist_s = float(u_res.B_distinct)
                c_req[a_i] += b_req_s
                c_dist_step_sum[a_i] += b_dist_s
                if u_res.sector_intervals:
                    c_cohort_ivs[a_i].extend(u_res.sector_intervals)

                if b_req_s <= 0.0:
                    continue

                if _access_bypasses_l2(acc.cache_policy):
                    c_fil_c[a_i] += b_req_s
                    c_fil_o[a_i] += b_req_s
                    c_fil_k[a_i] += b_req_s
                    continue

                cur_t += 1
                p_key = u_res.physical_key
                phys_id = _physical_allocation_id(acc, eff_cache_state.alias_to_phys)

                lead_hit_c = 0.0
                lead_fil_c = 0.0
                lead_hit_o = 0.0
                lead_fil_o = 0.0
                lead_hit_k = 0.0
                lead_fil_k = 0.0

                if u_res.sector_intervals and p_key in elem_starts_by_phys:
                    starts = elem_starts_by_phys[p_key]
                    w_bytes = elem_bytes_by_phys[p_key]
                    last_t = elem_last_t_by_phys[p_key]
                    w_frac = entry_warm_frac_by_phys.get(p_key, 0.0)

                    # Every endpoint participated in coordinate compression. Map all
                    # intervals in one pass, including the exclusive final endpoint.
                    bounds = np.searchsorted(starts, u_res.sector_intervals)
                    left = bounds[:, 0]
                    widths = bounds[:, 1] - left
                    if np.all(widths == 1):
                        act_idx = left
                    else:
                        # Offset each run by its starting index in the expanded list.
                        offsets = left - (np.cumsum(widths) - widths)
                        act_idx = np.repeat(offsets, widths) + np.arange(widths.sum())
                    if act_idx.size:
                        prev_ts = last_t[act_idx]
                        act_wb = w_bytes[act_idx]
                        uniq_prev = np.unique(prev_ts)
                        for pt_val in uniq_prev:
                            pt_int = int(pt_val)
                            grp_b = float(np.sum(act_wb[prev_ts == pt_val]))
                            if grp_b <= 0.0:
                                continue
                            if pt_int < 0:
                                # First cold touch across entire invocation!
                                acc_distinct_total_bytes[a_i] += grp_b
                                lead_fil_c += grp_b
                                lead_fil_o += grp_b
                                lead_fil_k += grp_b
                            elif pt_int == 0:
                                # Entry-warm sectors from incoming L2CacheState
                                acc_distinct_total_bytes[a_i] += grp_b * (1.0 - w_frac)
                                d_ent = fenwick.range_sum(1, cur_t - 1)
                                if d_ent <= 0.0:
                                    pc_e, plo_e, phi_e = 1.0, 1.0, 1.0
                                else:
                                    pc_e, plo_e, phi_e = p34_surv.query_survival(d_ent)
                                eff_pc = w_frac * pc_e
                                eff_plo = w_frac * plo_e
                                eff_phi = w_frac * phi_e
                                lead_hit_c += grp_b * eff_pc
                                lead_fil_c += grp_b * (1.0 - eff_pc)
                                lead_hit_o += grp_b * eff_phi
                                lead_fil_o += grp_b * (1.0 - eff_phi)
                                lead_hit_k += grp_b * eff_plo
                                lead_fil_k += grp_b * (1.0 - eff_plo)

                                rem_uw = uncredited_warm_rem.get(phys_id, 0)
                                if rem_uw > 0:
                                    cred_b = min(rem_uw, int(round(grp_b * eff_pc)))
                                    if cred_b > 0:
                                        uncredited_warm_rem[phys_id] = rem_uw - cred_b
                                        c_warm_hit[a_i] += cred_b
                                        phase_warm_applied_by_phys[phys_id] = (
                                            phase_warm_applied_by_phys.get(phys_id, 0) + cred_b
                                        )
                            else:
                                # Inter-cohort or inter-iteration reuse: exact Mattson stack distance!
                                fenwick.add(pt_int, -grp_b)
                                d_inter = fenwick.range_sum(pt_int + 1, cur_t - 1)
                                if d_inter <= 0.0:
                                    pc_r, plo_r, phi_r = 1.0, 1.0, 1.0
                                else:
                                    pc_r, plo_r, phi_r = p34_surv.query_survival(d_inter)
                                lead_hit_c += grp_b * pc_r
                                lead_fil_c += grp_b * (1.0 - pc_r)
                                lead_hit_o += grp_b * phi_r
                                lead_fil_o += grp_b * (1.0 - phi_r)
                                lead_hit_k += grp_b * plo_r
                                lead_fil_k += grp_b * (1.0 - plo_r)

                        last_t[act_idx] = cur_t
                        fenwick.add(cur_t, b_dist_s)
                    else:
                        acc_distinct_total_bytes[a_i] += b_dist_s
                        lead_fil_c = b_dist_s
                        lead_fil_o = b_dist_s
                        lead_fil_k = b_dist_s
                else:
                    # Conservative bounded union without exact sector intervals: treat distinct upper bound as cold fills
                    acc_distinct_total_bytes[a_i] += b_dist_s
                    lead_fil_c = b_dist_s
                    lead_fil_o = b_dist_s
                    lead_fil_k = b_dist_s
                    fenwick.add(cur_t, b_dist_s)

                # Intra-step peer follower requests (cross-CTA / cross-wave sharing within `(cohort, iter)`)
                b_intra_rep = max(0.0, b_req_s - b_dist_s)
                if b_intra_rep > 0.0 and b_dist_s > 0.0:
                    p_lead_c = min(1.0, max(0.0, lead_hit_c / b_dist_s))
                    p_lead_o = min(1.0, max(0.0, lead_hit_o / b_dist_s))
                    p_lead_k = min(1.0, max(0.0, lead_hit_k / b_dist_s))

                    # Optimistic (m = 1.0): all non-resident intra-step followers merge into leader fill
                    pf_o = min(1.0, p_lead_o * p_st_hi + (1.0 - p_lead_o) * 0.5 * p_st_hi)
                    hf_o = b_intra_rep * pf_o
                    mf_o = b_intra_rep * (1.0 - pf_o)
                    ff_o = 0.0

                    # Central (m = p_st_c): profile-driven survival & MSHR merge probability
                    pf_c = min(1.0, p_lead_c * p_st_c + (1.0 - p_lead_c) * 0.5 * p_st_c)
                    mf_prob_c = p_st_c
                    hf_c = b_intra_rep * pf_c
                    mf_c = b_intra_rep * (1.0 - pf_c) * mf_prob_c
                    ff_c = b_intra_rep * (1.0 - pf_c) * (1.0 - mf_prob_c)

                    # Conservative (m = 0.0): zero outstanding-fill merging
                    pf_k = min(1.0, p_lead_k * p_st_lo)
                    hf_k = b_intra_rep * pf_k
                    mf_k = 0.0
                    ff_k = b_intra_rep * (1.0 - pf_k)
                else:
                    hf_o = mf_o = ff_o = 0.0
                    hf_c = mf_c = ff_c = 0.0
                    hf_k = mf_k = ff_k = 0.0

                c_hit_c[a_i] += lead_hit_c + hf_c
                c_mrg_c[a_i] += mf_c
                c_fil_c[a_i] += lead_fil_c + ff_c

                c_hit_o[a_i] += lead_hit_o + hf_o
                c_mrg_o[a_i] += mf_o
                c_fil_o[a_i] += lead_fil_o + ff_o

                c_hit_k[a_i] += lead_hit_k + hf_k
                c_mrg_k[a_i] += mf_k
                c_fil_k[a_i] += lead_fil_k + ff_k

        if alias_groups:
            cohort_overlap[c_idx] = read_sec * sum(
                _overlapping_sectors([_merge_sector_intervals(c_cohort_ivs[a_i]) for a_i in group])
                for group in alias_groups
            )

        # Account for writes in cohort `c_idx` (and advance Fenwick competing footprint for non-bypass stores)
        for a_idx, acc in enumerate(norm_accesses):
            if acc.direction in ("shared_read", "shared_write"):
                continue
            tx_info = tx_by_acc[a_idx]
            u_j = int(tx_info["U_j"])
            u_bytes_c = _resolve_phase_access_useful_bytes(
                acc,
                c_grid,
                waves_per_cta,
                u_j,
                iterations,
                recomputation_multiplier,
                full_productive_ctas=total_prod,
            )
            phys_id = _physical_allocation_id(acc, eff_cache_state.alias_to_phys)
            byp = _access_bypasses_l2(acc.cache_policy)
            w_pol = _classify_write_policy(acc.cache_policy)
            sp_b, lay_s = _infer_p34_row_span_and_layout(acc)
            mov_s, _ = _infer_p34_movement_route(acc, staging_mode, staging_depth)

            if acc.direction in ("read", "staged_global_to_shared"):
                merged_c_ivs = _merge_sector_intervals(c_cohort_ivs[a_idx]) if c_cohort_ivs[a_idx] else ()
                b_dist_coh = (
                    float(_count_sector_intervals(merged_c_ivs) * read_sec)
                    if merged_c_ivs
                    else c_dist_step_sum[a_idx]
                )
                mean_sh = (c_req[a_idx] / c_dist_step_sum[a_idx]) if c_dist_step_sum[a_idx] > 0.0 else 1.0
                # Enforce exact floating-point byte conservation: B_request == B_hit + B_merged + B_fill
                b_req_tot = c_req[a_idx]
                b_fil_tot = min(b_req_tot, max(0.0, c_fil_c[a_idx]))
                b_mrg_tot = min(max(0.0, b_req_tot - b_fil_tot), max(0.0, c_mrg_c[a_idx]))
                b_hit_tot = max(0.0, b_req_tot - b_fil_tot - b_mrg_tot)

                cohort_acc_ledgers[(c_idx, a_idx)] = _R3AccessCohortLedger(
                    access_id=acc.access_id,
                    phys_id=phys_id,
                    bypasses_l2=byp,
                    union_proof=c_proof[a_idx],
                    sector_footprint_exact=c_footprint_exact[a_idx],
                    u_r=u_bytes_c,
                    u_w=0.0,
                    b_request=b_req_tot,
                    b_distinct_cohort=b_dist_coh,
                    b_hit_central=b_hit_tot,
                    b_merged_central=b_mrg_tot,
                    b_fill_central=b_fil_tot,
                    b_hit_opt=c_hit_o[a_idx],
                    b_merged_opt=c_mrg_o[a_idx],
                    b_fill_opt=c_fil_o[a_idx],
                    b_hit_cons=c_hit_k[a_idx],
                    b_merged_cons=c_mrg_k[a_idx],
                    b_fill_cons=c_fil_k[a_idx],
                    b_write_tx=0.0,
                    b_write_hbm=0.0,
                    mean_sharing_factor=mean_sh,
                    row_span_bytes=sp_b,
                    pitch_layout=lay_s,
                    movement_route=mov_s,
                    entry_warm_hit_bytes=c_warm_hit[a_idx],
                    dirty_writeback_bytes=0,
                )
            elif acc.direction == "write":
                amp_w = float(tx_info["amplification_ratio"])
                xw_c = u_bytes_c * amp_w
                if not byp and xw_c > 0.0:
                    cur_t += 1
                    fenwick.add(cur_t, float(_align_up_sector_bytes(int(round(xw_c)), write_sec)))
                hbm_w_c = 0.0 if (w_pol == "write_back" and int(round(xw_c)) <= eff_cache_state.l2_capacity_bytes) else xw_c
                cohort_acc_ledgers[(c_idx, a_idx)] = _R3AccessCohortLedger(
                    access_id=acc.access_id,
                    phys_id=phys_id,
                    bypasses_l2=byp,
                    union_proof="exact",
                    u_r=0.0,
                    u_w=u_bytes_c,
                    b_request=0.0,
                    b_distinct_cohort=0.0,
                    b_hit_central=0.0,
                    b_merged_central=0.0,
                    b_fill_central=0.0,
                    b_hit_opt=0.0,
                    b_merged_opt=0.0,
                    b_fill_opt=0.0,
                    b_hit_cons=0.0,
                    b_merged_cons=0.0,
                    b_fill_cons=0.0,
                    b_write_tx=xw_c,
                    b_write_hbm=hbm_w_c,
                    mean_sharing_factor=1.0,
                    row_span_bytes=sp_b,
                    pitch_layout=lay_s,
                    movement_route="direct_global",
                    entry_warm_hit_bytes=0,
                    dirty_writeback_bytes=0,
                )
            else:
                # rmw
                xw_c = u_bytes_c * (float(tx_info["X_write_j"]) / float(max(1, u_j)))
                hbm_w_c = 0.0 if (w_pol == "write_back" and int(round(xw_c)) <= eff_cache_state.l2_capacity_bytes) else xw_c
                b_req_tot = c_req[a_idx]
                b_fil_tot = min(b_req_tot, max(0.0, c_fil_c[a_idx]))
                b_mrg_tot = min(max(0.0, b_req_tot - b_fil_tot), max(0.0, c_mrg_c[a_idx]))
                b_hit_tot = max(0.0, b_req_tot - b_fil_tot - b_mrg_tot)
                mean_sh = (b_req_tot / c_dist_step_sum[a_idx]) if c_dist_step_sum[a_idx] > 0.0 else 1.0
                cohort_acc_ledgers[(c_idx, a_idx)] = _R3AccessCohortLedger(
                    access_id=acc.access_id,
                    phys_id=phys_id,
                    bypasses_l2=byp,
                    union_proof=c_proof[a_idx],
                    sector_footprint_exact=c_footprint_exact[a_idx],
                    u_r=u_bytes_c,
                    u_w=u_bytes_c,
                    b_request=b_req_tot,
                    b_distinct_cohort=c_dist_step_sum[a_idx],
                    b_hit_central=b_hit_tot,
                    b_merged_central=b_mrg_tot,
                    b_fill_central=b_fil_tot,
                    b_hit_opt=c_hit_o[a_idx],
                    b_merged_opt=c_mrg_o[a_idx],
                    b_fill_opt=c_fil_o[a_idx],
                    b_hit_cons=c_hit_k[a_idx],
                    b_merged_cons=c_mrg_k[a_idx],
                    b_fill_cons=c_fil_k[a_idx],
                    b_write_tx=xw_c,
                    b_write_hbm=hbm_w_c,
                    mean_sharing_factor=mean_sh,
                    row_span_bytes=sp_b,
                    pitch_layout=lay_s,
                    movement_route=mov_s,
                    entry_warm_hit_bytes=c_warm_hit[a_idx],
                    dirty_writeback_bytes=0,
                )

    # 2. Advance authoritative L2CacheState for cross-phase / Stage-2 interface reporting,
    # reconciling applied entry warmth and fill volumes with our exact cohort-ordered ledger!
    base_next_state, _ = transition_l2_cache_state(
        eff_cache_state,
        norm_accesses,
        full_grid,
        comp,
        ctx,
        iterations=iterations,
        recomputation_multiplier=recomputation_multiplier,
        active_ctas=min(full_grid.launched_ctas, total_prod, eff_cap),
        alignment_offset_bytes=alignment_offset_bytes,
    )
    merged_applied_warm = dict(eff_cache_state.applied_entry_warm_by_phys)
    for pk, pv in phase_warm_applied_by_phys.items():
        if pv > 0:
            merged_applied_warm[pk] = merged_applied_warm.get(pk, 0) + pv
    next_cache_state = replace(
        base_next_state,
        applied_entry_warm_by_phys=MappingProxyType(merged_applied_warm),
    )

    # Build PhaseCacheDemand aggregated from the exact cohort-ordered ledgers
    by_idx_demands: List[Optional[AccessCacheDemand]] = []
    by_id_demands: Dict[str, AccessCacheDemand] = {}
    p33_phase_bytes: Dict[int, float] = {}
    tot_res_hit_sec = 0.0
    for a_idx, acc in enumerate(norm_accesses):
        if acc.direction in ("shared_read", "shared_write"):
            by_idx_demands.append(None)
            continue
        c_items = [cohort_acc_ledgers[(c_i, a_idx)] for c_i in range(num_cohorts) if (c_i, a_idx) in cohort_acc_ledgers]
        if not c_items:
            by_idx_demands.append(None)
            continue
        # P33 queries use the full phase. A single ambiguous cohort precludes
        # a logical-byte query, even if the current cohort itself is disjoint.
        if not any(x.requires_sector_pricing for x in c_items):
            p33_phase_bytes[a_idx] = sum(
                x.b_fill_central / max(1.0, x.b_request / x.u_r) if x.u_r else x.b_fill_central
                for x in c_items
            )
        ur_sum = sum(x.u_r for x in c_items)
        uw_sum = sum(x.u_w for x in c_items)
        xr_sum = sum(x.b_request for x in c_items)
        xw_sum = sum(x.b_write_tx for x in c_items)
        hbm_r_sum = sum(x.b_fill_central for x in c_items)
        hbm_w_sum = sum(x.b_write_hbm for x in c_items)
        hit_sum = sum(x.b_hit_central for x in c_items)
        mrg_sum = sum(x.b_merged_central for x in c_items)
        l2_served_sum = hit_sum + mrg_sum
        sec_amp_a = (xr_sum / ur_sum) if ur_sum > 0.0 else 1.0
        u_cold_sum = min(ur_sum, hbm_r_sum / max(1.0, sec_amp_a)) if ur_sum > 0.0 else 0.0
        u_hot_sum = max(0.0, ur_sum - u_cold_sum)
        ew_sum = sum(x.entry_warm_hit_bytes for x in c_items)
        ws_a = max(acc_distinct_total_bytes.get(a_idx, 0.0), float(acc.unique_bytes))
        tot_res_hit_sec += hit_sum
        acd_r3 = AccessCacheDemand(
            access_id=acc.access_id,
            phys_id=c_items[0].phys_id,
            bypasses_l2=c_items[0].bypasses_l2,
            is_cache_resident_read=False,
            u_r_full=ur_sum,
            u_w_full=uw_sum,
            u_cold_r_full=u_cold_sum,
            u_hot_r_full=u_hot_sum,
            x_r_full=xr_sum,
            x_w_full=xw_sum,
            x_resident_hit_full=hit_sum,
            hbm_r_full=hbm_r_sum,
            hbm_w_full=hbm_w_sum,
            l2_hit_r_full=l2_served_sum,
            hot_ws_bytes=min(ws_a, float(comp.l2_capacity_bytes or ws_a)),
            ws_bytes=ws_a,
            ws_mode="rotating" if (comp.l2_bandwidth_midpoint_bytes and ws_a > comp.l2_bandwidth_midpoint_bytes) else "warm",
            entry_warm_hit_bytes=ew_sum,
            dirty_writeback_bytes=0,
            replacement_bytes=0,
        )
        by_idx_demands.append(acd_r3)
        by_id_demands[acc.access_id] = acd_r3

    phase_demand = PhaseCacheDemand(
        by_index=tuple(by_idx_demands),
        by_access_id=MappingProxyType(by_id_demands),
        entry_warm_applied_by_phys=MappingProxyType(phase_warm_applied_by_phys),
        total_entry_warm_applied_bytes=sum(phase_warm_applied_by_phys.values()),
        total_resident_hit_sector_bytes=tot_res_hit_sec,
        dirty_writeback_bytes_delta=max(0, next_cache_state.dirty_writeback_bytes - eff_cache_state.dirty_writeback_bytes),
        replacement_bytes_delta=max(0, next_cache_state.cumulative_replacement_bytes - eff_cache_state.cumulative_replacement_bytes),
    )

    # 3. Evaluate hierarchical service equation `T_memory = max(T_HBM, T_L2_delivery, T_shared, T_issue, T_credit)` per cohort!
    num_global_read_operands = max(1, len(read_acc_indices))
    surv_knee = float(p34_surv.inferred_survival_50pct_knee_bytes or (comp.l2_capacity_bytes or 16777216))
    per_op_l2_window_cap = max(1048576.0, surv_knee / float(max(1, num_global_read_operands)))
    has_p32 = bool(comp.dependent_load_latency.get("supported", False))
    p33_model = comp.p33
    fallback_eids = _dedup_ids(
        list(residency.evidence_ids)
        + list(comp.stream_bandwidth.get("evidence_ids") or ())
        + list(p34_surv.evidence_ids)
    ) or ["profile.memory.r3_spatial"]

    cohort_results: Dict[Tuple[int, int], Tuple[ServiceEstimate, Mapping[str, Any]]] = {}
    cohort_sigs: List[Tuple[Any, ...]] = []

    for c_idx, (c_st, c_cnt) in enumerate(cohorts_bounds):
        c_grid = replace(full_grid, productive_ctas=c_cnt)
        b_sched_c = (
            min(residency.effective_blocks_per_cu, full_grid.residency_limit)
            if full_grid.residency_limit is not None
            else residency.effective_blocks_per_cu
        )
        eff_b_c = max(1, min(residency.capacity_blocks_per_cu, b_sched_c))
        active_ctas_c = min(c_grid.launched_ctas, c_cnt, cu_count * eff_b_c)
        active_waves_c = active_ctas_c * waves_per_cta
        realized_ctas_per_cu = float(active_ctas_c) / float(cu_count)
        occ_ctas_query = max(1, int(round(realized_ctas_per_cu))) if active_ctas_c >= cu_count else max(1, eff_b_c)

        hbm_pipe_ns = 0.0
        hbm_pipe_opt_ns = 0.0
        hbm_pipe_cons_ns = 0.0
        l2_delivery_ns = 0.0
        l2_fallback_port_ns = 0.0
        shared_pipe_ns = 0.0
        issue_credit_ns = 0.0
        used_p34b_staged = False

        u_read_c = 0.0
        u_write_c = 0.0
        tx_read_c = 0.0
        tx_write_c = 0.0
        b_hit_c_sum = 0.0
        b_mrg_c_sum = 0.0
        b_fil_c_sum = 0.0
        b_fil_o_sum = 0.0
        b_fil_k_sum = 0.0
        b_dist_coh_sum = -float(cohort_overlap.get(c_idx, 0))
        hbm_w_c_sum = 0.0
        sh_r_c = 0.0
        sh_w_c = 0.0
        warm_app_c = 0.0
        q_tot_c = 0
        dep_max_ns = 0.0
        first_resp_max_ns = 0.0

        path_bits_c = 0
        path_counts_c = {"A": 0, "B": 0, "C": 0, "D": 0}
        acc_paths_c: Dict[str, str] = {}
        acc_dep_c: Dict[str, float] = {}
        acc_fr_c: Dict[str, float] = {}
        acc_q_c: Dict[str, int] = {}
        cov_c: List[str] = ["covered"]
        eids_c: List[str] = list(p34_surv.evidence_ids)

        hbm_b_items_c: List[Dict[str, Any]] = []

        for a_idx, acc in enumerate(norm_accesses):
            acc_q_c[acc.access_id] = acc.independent_load_groups
            q_tot_c += acc.independent_load_groups

            if acc.direction in ("shared_read", "shared_write"):
                tx_sh = compute_access_transactions(acc, comp, alignment_offset_bytes=alignment_offset_bytes)
                u_sh = _resolve_phase_access_useful_bytes(
                    acc,
                    c_grid,
                    waves_per_cta,
                    int(tx_sh["U_j"]),
                    iterations,
                    recomputation_multiplier,
                    full_productive_ctas=total_prod,
                )
                sh_bw, sh_eids = _shared_memory_bandwidth_gbps(acc, comp, active_ctas_c)
                eids_c.extend(sh_eids)
                if sh_bw is not None and sh_bw > 0.0:
                    shared_pipe_ns += u_sh / sh_bw
                if acc.direction == "shared_read":
                    sh_r_c += u_sh
                    sh_lat, sh_lat_eids = _shared_memory_latency_ns(comp)
                    eids_c.extend(sh_lat_eids)
                    acc_dep_c[acc.access_id] = sh_lat * float(recomputation_multiplier)
                    acc_fr_c[acc.access_id] = sh_lat
                    first_resp_max_ns = max(first_resp_max_ns, sh_lat)
                else:
                    sh_w_c += u_sh
                    acc_dep_c[acc.access_id] = 0.0
                    acc_fr_c[acc.access_id] = 0.0
                acc_paths_c[acc.access_id] = "shared_sram"
                continue

            led = cohort_acc_ledgers.get((c_idx, a_idx))
            if led is None:
                acc_dep_c[acc.access_id] = 0.0
                acc_fr_c[acc.access_id] = 0.0
                continue

            tx_info = tx_by_acc[a_idx]
            eids_c.extend(tx_info["evidence_ids"])
            if led.union_proof != "exact":
                cov_c.append("analytical_fallback")

            u_read_c += led.u_r
            u_write_c += led.u_w
            tx_read_c += led.b_request
            tx_write_c += led.b_write_tx
            b_hit_c_sum += led.b_hit_central
            b_mrg_c_sum += led.b_merged_central
            b_fil_c_sum += led.b_fill_central
            b_fil_o_sum += led.b_fill_opt
            b_fil_k_sum += led.b_fill_cons
            b_dist_coh_sum += led.b_distinct_cohort
            hbm_w_c_sum += led.b_write_hbm
            warm_app_c += float(led.entry_warm_hit_bytes)

            ws_acc = max(1.0, led.b_distinct_cohort if led.b_distinct_cohort > 0.0 else led.u_w)
            rho_c = _profile_load_fraction(
                ws_acc,
                active_ctas_c,
                active_waves_c,
                len(norm_accesses),
                acc.independent_load_groups,
                comp,
            )
            if acc.direction == "write" and not _is_true_pointer_chase(acc):
                lat_hop = 0.0
            elif has_p32:
                lat_hop, eids_32 = interpolate_loaded_latency_ns(ws_acc, rho_c, comp)
                eids_c.extend(eids_32)
            else:
                lat_hop = 0.0
            acc_fr_c[acc.access_id] = lat_hop
            first_resp_max_ns = max(first_resp_max_ns, lat_hop)
            acc_dep_c[acc.access_id] = lat_hop * float(recomputation_multiplier) if lat_hop > 0.0 else 0.0

            # A. L2 Delivery Service Time `T_L2_r = B_request_r / beta_delivery_sector(r)` (ONE consistent convention!)
            if led.b_request > 0.0 and not led.bypasses_l2:
                p34_matched = False
                # Legacy plans can still price a known sector footprint. An
                # unproven request count retains analytical_fallback coverage.
                if p34_deliv is not None and led.sector_footprint_exact:
                    mov_q, depth_q = _infer_p34_movement_route(acc, staging_mode, staging_depth)
                    active_l2_ws = min(max(led.b_distinct_cohort, 1.0), per_op_l2_window_cap)
                    if p34_deliv.addendum_calibration_row_count > 0 and p34_deliv.addendum_ws_range[1] > 0:
                        if active_l2_ws > float(p34_deliv.addendum_ws_range[1]) and mov_q != "direct_global":
                            active_l2_ws = min(active_l2_ws, float(p34_deliv.addendum_ws_range[1]))
                    sh_cap = active_ctas_c if active_ctas_c >= 1 else 1
                    q_sh_deg = min(float(sh_cap), max(1.0, led.mean_sharing_factor))
                    u_deliv_bw, s_deliv_bw, deliv_st = p34_deliv.query_delivery(
                        mov_q,
                        led.pitch_layout,
                        led.row_span_bytes,
                        occ_ctas_query,
                        active_l2_ws,
                        q_sh_deg,
                        "synchronized",
                        threads_per_cta=int(full_grid.threads_per_cta),
                        ctas_per_cu=occ_ctas_query,
                        staging_depth=depth_q,
                    )
                    if deliv_st != "out_of_coverage" and s_deliv_bw > 0.0:
                        p34_matched = True
                        eids_c.extend(p34_deliv.evidence_ids)
                        cov_c.append("covered" if deliv_st == "measured" else "interpolated")
                        # Consistent sector numerator / sector delivery rate (identical to B_useful / u_deliv_bw!)
                        l2_delivery_ns += led.b_request / s_deliv_bw
                        if mov_q != "direct_global":
                            used_p34b_staged = True
                    else:
                        cov_c.append("analytical_fallback")
                if not p34_matched:
                    l2_served_b = led.b_hit_central + led.b_merged_central
                    if l2_served_b > 0.0:
                        bw_l2_fb, eids_fb = interpolate_stream_and_cache_bandwidth(
                            min(ws_acc, float(comp.l2_capacity_bytes or ws_acc)),
                            active_ctas_c,
                            "read",
                            comp,
                            byte_basis="aggregate_rw",
                            allow_cache_gain=True,
                        )
                        eids_c.extend(eids_fb)
                        l2_fallback_port_ns += l2_served_b / max(1e-9, bw_l2_fb)

            # B. HBM Miss Fill & Write Service Time `S_P30_P31_P33(B_fill, B_write, miss_geometry)`
            sec_amp = (led.b_request / led.u_r) if (led.u_r > 0.0 and led.b_request > 0.0) else 1.0
            u_fill_c = (led.b_fill_central / max(1.0, sec_amp)) if led.b_fill_central > 0.0 else 0.0
            u_fill_o = (led.b_fill_opt / max(1.0, sec_amp)) if led.b_fill_opt > 0.0 else 0.0
            u_fill_k = (led.b_fill_cons / max(1.0, sec_amp)) if led.b_fill_cons > 0.0 else 0.0
            u_w_hbm = (
                (led.b_write_hbm / max(1.0, (led.b_write_tx / led.u_w)))
                if (led.u_w > 0.0 and led.b_write_tx > 0.0 and led.b_write_hbm > 0.0)
                else 0.0
            )

            # Check P33 eligibility strictly on the unshared rotating miss stream
            full_phase_u_fill = p33_phase_bytes.get(a_idx, 0.0)
            eligible_p33 = False
            if (
                p33_model is not None
                and full_phase_u_fill > 0.0
                and u_fill_c > 0.0
                and u_w_hbm == 0.0
                and led.mean_sharing_factor <= 1.0 + 1e-6
                and acc.direction in ("read", "staged_global_to_shared")
                and acc.lane_address_pattern in ("strided", "contiguous", "swizzled")
                and (comp.l2_bandwidth_midpoint_bytes is None or full_phase_u_fill >= comp.l2_bandwidth_midpoint_bytes)
                and active_ctas_c >= cu_count
                and acc.row_pitch_bytes > 0
                and acc.cta_contiguous_span_bytes > 0
            ):
                u_lo, u_hi = p33_model.useful_bytes_range
                w_lo, w_hi = p33_model.active_waves_range
                q_lo, q_hi = p33_model.load_groups_range
                s_lo, s_hi = p33_model.cta_span_range
                p_lo, p_hi = p33_model.row_pitch_range
                if (
                    u_lo <= full_phase_u_fill <= u_hi
                    and w_lo <= float(active_waves_c) <= w_hi
                    and q_lo <= float(acc.independent_load_groups) <= q_hi
                    and s_lo <= float(acc.cta_contiguous_span_bytes) <= s_hi
                    and p_lo <= float(acc.row_pitch_bytes) <= p_hi
                ):
                    eligible_p33 = True

            if eligible_p33 and p33_model is not None:
                disp = compute_multiscale_dispersion(
                    acc,
                    c_grid,
                    active_ctas_c,
                    scales=(2048, 8192, 65536),
                    iterations=iterations,
                    cohort_start_cta=c_st,
                )
                q_feat = {
                    "working_set_mode": "rotating",
                    "useful_bytes": full_phase_u_fill,
                    "active_waves_device": active_waves_c,
                    "load_groups_q": acc.independent_load_groups,
                    "cta_span_bytes": acc.cta_contiguous_span_bytes,
                    "row_pitch_bytes": acc.row_pitch_bytes,
                    "D_2KiB": disp[2048],
                    "D_8KiB": disp[8192],
                    "D_64KiB": disp[65536],
                }
                bw_33, st_33, eids_33 = predict_p33_locality_bandwidth(q_feat, comp)
                if st_33 != "out_of_coverage" and bw_33 > 0.0:
                    path_bits_c |= PATH_A_BIT
                    path_counts_c["A"] += 1
                    acc_paths_c[acc.access_id] = "path_a_p33"
                    eids_c.extend(eids_33)
                    cov_c.append(st_33)
                    c_share = float(c_cnt) / float(max(1, total_prod))
                    ded_ns = comp.p33_stream_launch_deduct_ns * c_share
                    hbm_pipe_ns += max(1e-9, (u_fill_c / bw_33) - ded_ns)
                    hbm_pipe_opt_ns += max(1e-9, (u_fill_o / bw_33) - ded_ns) if u_fill_o > 0.0 else 0.0
                    hbm_pipe_cons_ns += max(1e-9, (u_fill_k / bw_33) - ded_ns)
                    continue

            # P31 would use the same unproven useful-byte conversion. Route
            # this cohort directly to the sector-based service below.
            if led.requires_sector_pricing:
                eta_31, st_31, eids_31 = 0.0, "out_of_coverage", []
            else:
                eta_31, st_31, eids_31 = interpolate_p31_efficiency(
                    acc,
                    comp,
                    working_set_mode="rotating",
                    cache_protocol="rotate_all",
                    alignment_offset_bytes=alignment_offset_bytes,
                )
            if st_31 != "out_of_coverage" and eta_31 > 0.0:
                path_bits_c |= PATH_B_BIT
                path_counts_c["B"] += 1
                acc_paths_c[acc.access_id] = "path_b_p30_p31"
                eids_c.extend(eids_31)
                cov_c.append(st_31)
                hbm_b_items_c.append(
                    {
                        "u_fill_c": u_fill_c,
                        "u_fill_o": u_fill_o,
                        "u_fill_k": u_fill_k,
                        "u_w": u_w_hbm,
                        "eta": eta_31,
                        "ws": max(ws_acc, float(comp.l2_capacity_bytes or 0) * 2.0),
                    }
                )
            else:
                path_bits_c |= PATH_C_BIT
                path_counts_c["C"] += 1
                acc_paths_c[acc.access_id] = "path_c_analytical"
                cov_c.append("analytical_fallback")
                mode_c = "write" if (led.b_fill_central == 0.0 and led.b_write_hbm > 0.0) else "read"
                bw_c_cold, eids_cc = interpolate_stream_and_cache_bandwidth(
                    max(ws_acc, float(comp.l2_capacity_bytes or 0) * 2.0),
                    active_ctas_c,
                    mode_c,
                    comp,
                    byte_basis="aggregate_rw",
                    allow_cache_gain=False,
                )
                eids_c.extend(eids_cc)
                hbm_pipe_ns += (led.b_fill_central + led.b_write_hbm) / max(1e-9, bw_c_cold)
                hbm_pipe_opt_ns += (led.b_fill_opt + led.b_write_hbm) / max(1e-9, bw_c_cold)
                hbm_pipe_cons_ns += (led.b_fill_cons + led.b_write_hbm) / max(1e-9, bw_c_cold)

        if hbm_b_items_c:
            ws_hbm_q = max(float(it["ws"]) for it in hbm_b_items_c)
            for scen_key, target_acc_name in (("u_fill_c", "central"), ("u_fill_o", "opt"), ("u_fill_k", "cons")):
                br_s = sum(float(it[scen_key]) for it in hbm_b_items_c)
                bw_s = sum(float(it["u_w"]) for it in hbm_b_items_c)
                w_inv_r = sum(float(it[scen_key]) / max(1e-9, float(it["eta"])) for it in hbm_b_items_c if float(it[scen_key]) > 0.0)
                w_inv_w = sum(float(it["u_w"]) / max(1e-9, float(it["eta"])) for it in hbm_b_items_c if float(it["u_w"]) > 0.0)
                t_scen = 0.0
                if br_s > 0.0:
                    eta_r = br_s / max(1e-9, w_inv_r)
                    bw_30_r, eids_30r = interpolate_stream_and_cache_bandwidth(
                        ws_hbm_q,
                        active_ctas_c,
                        "read",
                        comp,
                        byte_basis="useful_logical",
                        allow_cache_gain=False,
                    )
                    if target_acc_name == "central":
                        eids_c.extend(eids_30r)
                    t_scen += br_s / max(1e-9, bw_30_r * eta_r)
                if bw_s > 0.0:
                    eta_w = bw_s / max(1e-9, w_inv_w)
                    bw_30_w, eids_30w = interpolate_stream_and_cache_bandwidth(
                        ws_hbm_q,
                        active_ctas_c,
                        "write",
                        comp,
                        byte_basis="useful_logical",
                        allow_cache_gain=False,
                    )
                    if target_acc_name == "central":
                        eids_c.extend(eids_30w)
                    t_scen += bw_s / max(1e-9, bw_30_w * eta_w)
                if target_acc_name == "central":
                    hbm_pipe_ns += t_scen
                elif target_acc_name == "opt":
                    hbm_pipe_opt_ns += t_scen
                else:
                    hbm_pipe_cons_ns += t_scen

        # When P34-B matched a composite staged envelope, its measured time already embeds global->shared->reg delivery!
        eff_shared_ns = 0.0 if (used_p34b_staged and l2_delivery_ns > 0.0) else shared_pipe_ns
        t_mem_central = max(hbm_pipe_ns, l2_delivery_ns, l2_fallback_port_ns, eff_shared_ns, issue_credit_ns)
        t_mem_opt = max(hbm_pipe_opt_ns, l2_delivery_ns, l2_fallback_port_ns, eff_shared_ns, issue_credit_ns)
        t_mem_cons = max(hbm_pipe_cons_ns, l2_delivery_ns, l2_fallback_port_ns, eff_shared_ns, issue_credit_ns)

        l2_tot_c = tx_read_c + tx_write_c
        hbm_tot_c = b_fil_c_sum + hbm_w_c_sum
        sh_tot_c = sh_r_c + sh_w_c
        l2_hit_plus_mrg_c = b_hit_c_sum + b_mrg_c_sum
        num_bw_c = u_read_c + u_write_c + sh_tot_c
        eff_bw_c = (num_bw_c / t_mem_central) if t_mem_central > 0.0 else 0.0

        sel_names_c: List[str] = []
        if path_counts_c["A"] > 0:
            sel_names_c.append("path_a_p33")
        if path_counts_c["B"] > 0:
            sel_names_c.append("path_b_p30_p31")
        if path_counts_c["C"] > 0:
            sel_names_c.append("path_c_analytical")
        if l2_delivery_ns > 0.0:
            sel_names_c.append("p34b_l2_delivery")

        demands_c: Dict[str, float] = {
            "resource_service_ns": t_mem_central,
            "hbm_service_ns": hbm_pipe_ns,
            "l2_delivery_service_ns": l2_delivery_ns,
            "p34b_composite_staged_envelope": 1.0 if used_p34b_staged else 0.0,
            "dependency_latency_ns": dep_max_ns,
            "first_response_ns": first_resp_max_ns,
            "outstanding_groups": float(q_tot_c),
            "useful_read_bytes": u_read_c,
            "useful_write_bytes": u_write_c,
            "transaction_read_bytes": tx_read_c,
            "transaction_write_bytes": tx_write_c,
            "hbm_read_bytes": b_fil_c_sum,
            "hbm_write_bytes": hbm_w_c_sum,
            "hbm_bytes": hbm_tot_c,
            "l2_read_bytes": tx_read_c,
            "l2_write_bytes": tx_write_c,
            "l2_hit_read_bytes": l2_hit_plus_mrg_c,
            "l2_bytes": l2_tot_c,
            "b_request_bytes": tx_read_c,
            "b_hit_bytes": b_hit_c_sum,
            "b_merged_bytes": b_mrg_c_sum,
            "b_fill_bytes": b_fil_c_sum,
            "b_distinct_cohort_bytes": b_dist_coh_sum,
            "b_fill_optimistic_bytes": b_fil_o_sum,
            "b_fill_conservative_bytes": b_fil_k_sum,
            "resource_service_optimistic_ns": t_mem_opt,
            "resource_service_conservative_ns": t_mem_cons,
            "fill_merge_time_sensitivity_ns": max(0.0, t_mem_cons - t_mem_opt),
            "input_l2_warm_bytes_applied": warm_app_c,
            "shared_read_bytes": sh_r_c,
            "shared_write_bytes": sh_w_c,
            "shared_bytes": sh_tot_c,
            "selected_paths": float(path_bits_c),
            "path_a_count": float(path_counts_c["A"]),
            "path_b_count": float(path_counts_c["B"]),
            "path_c_count": float(path_counts_c["C"]),
            "path_d_count": float(path_counts_c["D"]),
            "effective_bw_gbps": eff_bw_c,
        }
        for aid_k, dep_v in acc_dep_c.items():
            demands_c[f"access_dependency_ns.{aid_k}"] = float(dep_v)
        for aid_k, fr_v in acc_fr_c.items():
            demands_c[f"first_response_ns.{aid_k}"] = float(fr_v)
        for aid_k, q_v in acc_q_c.items():
            demands_c[f"outstanding_groups.{aid_k}"] = float(q_v)

        final_cov_c = _combine_coverage_statuses(cov_c)
        final_eids_c = _dedup_ids(eids_c) or fallback_eids
        meta_c: Dict[str, Any] = {
            "resource_service_ns": t_mem_central,
            "access_dependency_ns": dict(acc_dep_c),
            "first_response_ns": first_resp_max_ns,
            "access_first_response_ns": dict(acc_fr_c),
            "outstanding_groups": dict(acc_q_c),
            "coverage_status": final_cov_c,
            "selected_path_names": sel_names_c,
            "access_paths": acc_paths_c,
            "active_ctas_device": active_ctas_c,
            "active_waves_device": active_waves_c,
            "cohort_start_cta": c_st,
            "cohort_ctas": c_cnt,
            "fill_merging_scenarios": {
                "optimistic_m1": {"b_fill_bytes": b_fil_o_sum, "time_ns": t_mem_opt},
                "central": {
                    "b_hit_bytes": b_hit_c_sum,
                    "b_merged_bytes": b_mrg_c_sum,
                    "b_fill_bytes": b_fil_c_sum,
                    "time_ns": t_mem_central,
                },
                "conservative_m0": {"b_fill_bytes": b_fil_k_sum, "time_ns": t_mem_cons},
            },
            "input_l2_warm_bytes_applied_by_alloc": dict(phase_warm_applied_by_phys),
        }
        est_c = ServiceEstimate(
            time_ns=t_mem_central,
            byte_basis="useful_logical",
            timing_scope="net_service",
            includes_launch=False,
            includes_transaction_loss=True,
            includes_concurrency_loss=True,
            includes_compute_overlap=False,
            resource_demands=demands_c,
            evidence_ids=tuple(final_eids_c),
            coverage_status=final_cov_c,
            alternatives=(meta_c,),
        )
        cohort_results[(c_st, c_cnt)] = (est_c, meta_c)
        cohort_sigs.append(
            (
                c_cnt,
                round(tx_read_c, 3),
                round(b_dist_coh_sum, 3),
                round(b_fil_c_sum, 3),
                round(t_mem_central, 6),
            )
        )

    # Check interior cohort shift invariance across cohorts 1 .. N-2
    interior_invariant = True
    if num_cohorts >= 3:
        ref_sig = cohort_sigs[1]
        for s_i in cohort_sigs[2 : num_cohorts - 1]:
            if s_i != ref_sig:
                interior_invariant = False
                break
        if cohort_sigs[0] != ref_sig:
            interior_invariant = False

    # Aggregate whole-phase ServiceEstimate across all cohorts 0 .. N-1
    all_c_ests = [cohort_results[cb][0] for cb in cohorts_bounds]
    all_c_metas = [cohort_results[cb][1] for cb in cohorts_bounds]
    sum_keys = (
        "resource_service_ns",
        "hbm_service_ns",
        "l2_delivery_service_ns",
        "useful_read_bytes",
        "useful_write_bytes",
        "transaction_read_bytes",
        "transaction_write_bytes",
        "hbm_read_bytes",
        "hbm_write_bytes",
        "hbm_bytes",
        "l2_read_bytes",
        "l2_write_bytes",
        "l2_hit_read_bytes",
        "l2_bytes",
        "b_request_bytes",
        "b_hit_bytes",
        "b_merged_bytes",
        "b_fill_bytes",
        "b_distinct_cohort_bytes",
        "b_fill_optimistic_bytes",
        "b_fill_conservative_bytes",
        "resource_service_optimistic_ns",
        "resource_service_conservative_ns",
        "fill_merge_time_sensitivity_ns",
        "input_l2_warm_bytes_applied",
        "shared_read_bytes",
        "shared_write_bytes",
        "shared_bytes",
    )
    agg_demands: Dict[str, float] = dict(all_c_ests[0].resource_demands)
    for sk in sum_keys:
        agg_demands[sk] = sum(float(ce.resource_demands.get(sk, 0.0)) for ce in all_c_ests)
    b_dist_total_phase = sum(acc_distinct_total_bytes.values())
    agg_demands["b_distinct_total_bytes"] = b_dist_total_phase
    agg_demands["p34b_composite_staged_envelope"] = max(
        float(ce.resource_demands.get("p34b_composite_staged_envelope", 0.0)) for ce in all_c_ests
    )
    agg_t_ns = agg_demands["resource_service_ns"]
    agg_num_bw = agg_demands["useful_read_bytes"] + agg_demands["useful_write_bytes"] + agg_demands["shared_bytes"]
    agg_demands["effective_bw_gbps"] = (agg_num_bw / agg_t_ns) if agg_t_ns > 0.0 else 0.0

    agg_cov = _combine_coverage_statuses([ce.coverage_status for ce in all_c_ests])
    agg_eids = _dedup_ids([eid for ce in all_c_ests for eid in ce.evidence_ids]) or fallback_eids
    agg_meta: Dict[str, Any] = dict(all_c_metas[0])
    agg_meta["resource_service_ns"] = agg_t_ns
    agg_meta["coverage_status"] = agg_cov
    agg_meta["b_distinct_total_bytes"] = b_dist_total_phase
    agg_meta["cohort_count"] = num_cohorts
    agg_meta["fill_merging_scenarios"] = {
        "optimistic_m1": {
            "b_fill_bytes": agg_demands["b_fill_optimistic_bytes"],
            "time_ns": agg_demands["resource_service_optimistic_ns"],
        },
        "central": {
            "b_hit_bytes": agg_demands["b_hit_bytes"],
            "b_merged_bytes": agg_demands["b_merged_bytes"],
            "b_fill_bytes": agg_demands["b_fill_bytes"],
            "time_ns": agg_t_ns,
        },
        "conservative_m0": {
            "b_fill_bytes": agg_demands["b_fill_conservative_bytes"],
            "time_ns": agg_demands["resource_service_conservative_ns"],
        },
    }
    full_est = ServiceEstimate(
        time_ns=agg_t_ns,
        byte_basis="useful_logical",
        timing_scope="net_service",
        includes_launch=False,
        includes_transaction_loss=True,
        includes_concurrency_loss=True,
        includes_compute_overlap=False,
        resource_demands=agg_demands,
        evidence_ids=tuple(agg_eids),
        coverage_status=agg_cov,
        alternatives=(agg_meta,),
    )
    return next_cache_state, phase_demand, cohort_results, full_est, agg_meta, interior_invariant


def _check_cohort_interior_shift_invariance(
    accesses: Tuple[MemoryAccess, ...],
    full_meta: Mapping[str, Any],
    full_grid: GridPlan,
    cohort_capacity: int,
    iterations: int,
    *,
    incoming_cache_state: Optional[L2CacheState] = None,
    phase_cache_demand: Optional[PhaseCacheDemand] = None,
    l2_capacity_bytes: Optional[int] = None,
) -> bool:
    """Prove whether interior cohorts (`1 .. N-2`) share invariant `(mapping, address_class, progress, resource_state, cache_transition)`."""
    if cohort_capacity <= 0 or full_grid.productive_ctas <= 2 * cohort_capacity:
        return True

    # 1. Cache-transition invariance: disable compression when incoming L2 state is being consumed/evicted
    # or when carried L2 residency crosses C_L2 mid-kernel across cohorts.
    if phase_cache_demand is not None and phase_cache_demand.total_resident_hit_sector_bytes > 0.0:
        return False
    if incoming_cache_state is not None and incoming_cache_state.carries_cross_phase_residency:
        if incoming_cache_state.entries:
            return False
        c_l2 = int(l2_capacity_bytes if l2_capacity_bytes is not None else incoming_cache_state.l2_capacity_bytes)
        if c_l2 > 0:
            for acc in accesses:
                if acc.direction in ("shared_read", "shared_write") or _access_bypasses_l2(acc.cache_policy):
                    continue
                iter_mult = max(1, iterations) if acc.issued_byte_scope == "per_cta_per_iteration" else 1
                per_cohort_u = float(acc.issued_bytes_per_cta * cohort_capacity * iter_mult)
                full_distinct = (
                    float(acc.unique_bytes)
                    if acc.unique_bytes > 0
                    else per_cohort_u * (float(full_grid.productive_ctas) / float(max(1, cohort_capacity)))
                )
                if 0.0 < per_cohort_u <= float(c_l2) < full_distinct:
                    return False
                if acc.direction in ("read", "rmw", "staged_global_to_shared") and 0 < acc.unique_bytes <= c_l2:
                    if per_cohort_u * (float(full_grid.productive_ctas) / float(max(1, cohort_capacity))) > float(acc.unique_bytes) + 1e-9:
                        return False

    # 2. Task mapping & progress invariance across interior cohorts
    mapping = full_grid.cta_index_mapping
    if mapping in ("permuted", "interleaved"):
        return False
    if full_grid.task_mapping is not None:
        tm = full_grid.task_mapping
        if tm.swizzle_group_size > 1 and (cohort_capacity % tm.swizzle_group_size) != 0:
            return False

    # 3. Address-class invariance
    for acc in accesses:
        if acc.direction in ("shared_read", "shared_write"):
            continue
        if _is_true_pointer_chase(acc):
            return False
        if acc.access_relation is not None and acc.access_relation.access_class in ("indirect", "segmented"):
            return False

    # 4. Path-A P33 dispersion shift invariance
    access_paths = full_meta.get("access_paths")
    if not isinstance(access_paths, Mapping):
        return True
    if "path_a_p33" not in access_paths.values():
        return True
    for acc in accesses:
        if access_paths.get(acc.access_id) != "path_a_p33":
            continue
        geom = _derive_cta_tile_geometry(acc, full_grid, iterations=iterations)
        if mapping in ("within_row_fastest", "split_fastest", "linear"):
            ncs = max(1, geom["num_col_splits"])
            if (cohort_capacity % ncs) != 0:
                return False
            byte_shift = (cohort_capacity // ncs) * geom["r_tile"] * geom["s_row"]
            if (byte_shift % 65536) != 0:
                return False
        else:
            nrt = max(1, geom["num_row_tiles"])
            if (cohort_capacity % nrt) != 0:
                return False
            byte_shift = (cohort_capacity // nrt) * geom["c_split_bytes"]
            if (byte_shift % 65536) != 0:
                return False
    return True


def prepare_phase_memory_service(
    accesses: Sequence[MemoryAccess],
    grid: GridPlan,
    residency: ResidencyResult,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    iterations: int = 1,
    recomputation_multiplier: int = 1,
    *,
    alignment_offset_bytes: Optional[int] = None,
    warm_budget_by_alloc: Optional[Dict[str, int]] = None,
    alias_to_phys: Optional[Mapping[str, str]] = None,
    alloc_bytes_by_phys: Optional[Mapping[str, int]] = None,
    include_residency_alternatives: bool = False,
    lightweight: bool = False,
    cache_state: Optional[L2CacheState] = None,
    return_next_cache_state: bool = False,
    staging_mode: Optional[str] = None,
    staging_depth: int = 1,
) -> Any:
    """Evaluate full-phase memory service and construct a consolidated per-cohort estimator from one `transition_l2_cache_state`."""
    comp = ensure_compiled_profile(hw)
    validate_warm_cache_protocol(ctx)
    norm_accesses = tuple(accesses)
    total_prod = grid.productive_ctas
    wave_width = max(1, comp.wave_width)
    cu_count = max(1, comp.cu_count)
    waves_per_cta = math.ceil(grid.threads_per_cta / wave_width)

    b_sched_raw = (
        min(residency.effective_blocks_per_cu, grid.residency_limit)
        if grid.residency_limit is not None
        else residency.effective_blocks_per_cu
    )
    b_sched = max(1, b_sched_raw) if residency.effective_blocks_per_cu > 0 else 0
    cohort_cap_est = cu_count * b_sched

    eff_cache_state = (
        cache_state
        if cache_state is not None
        else build_initial_l2_cache_state(
            ctx,
            comp,
            accesses=norm_accesses,
            warm_budget_override=warm_budget_by_alloc,
            alias_to_phys_override=alias_to_phys,
            alloc_bytes_by_phys_override=alloc_bytes_by_phys,
        )
    )

    # R3 Cohort-Ordered P34 Spatial Reuse & Delivery Path (strictly active when P34 is compiled + geometry present;
    # v1.1 where `comp.p34_survival is None` keeps the frozen v1.1 path 100% intact!)
    use_r3_p34_spatial = bool(
        comp.p34_survival is not None
        and residency.effective_blocks_per_cu > 0
        and total_prod > 0
        and iterations > 0
        and cohort_cap_est > 0
        and grid.task_mapping is not None
        and any(
            a.direction not in ("shared_read", "shared_write") and a.access_relation is not None
            for a in norm_accesses
        )
    )
    if use_r3_p34_spatial:
        (
            r3_next_state,
            r3_phase_demand,
            r3_cohort_map,
            r3_full_est,
            r3_full_meta,
            r3_interior_inv,
        ) = _execute_r3_cohort_spatial_plan(
            eff_cache_state,
            norm_accesses,
            grid,
            residency,
            comp,
            ctx,
            iterations=iterations,
            recomputation_multiplier=recomputation_multiplier,
            cohort_cap=cohort_cap_est,
            alignment_offset_bytes=alignment_offset_bytes,
            staging_mode=staging_mode,
            staging_depth=staging_depth,
        )
        if warm_budget_by_alloc is not None:
            warm_budget_by_alloc.clear()
            for entry_rem in r3_next_state.entries:
                if entry_rem.uncredited_entry_warm_bytes > 0:
                    warm_budget_by_alloc[entry_rem.phys_id] = int(entry_rem.uncredited_entry_warm_bytes)

        r3_alts: List[Any] = [r3_full_meta]
        if include_residency_alternatives and comp.wave_width >= 1 and len(residency.alternative_capacities) > 1:
            for alt_blocks in residency.alternative_capacities:
                if alt_blocks == residency.effective_blocks_per_cu or alt_blocks <= 0:
                    continue
                alt_res = replace(
                    residency,
                    capacity_blocks_per_cu=max(alt_blocks, residency.capacity_blocks_per_cu),
                    effective_blocks_per_cu=alt_blocks,
                    active_waves_per_cu=alt_blocks * waves_per_cta,
                    alternative_capacities=(alt_blocks,),
                )
                alt_cap = cu_count * max(1, min(alt_blocks, grid.residency_limit) if grid.residency_limit is not None else alt_blocks)
                _, _, _, alt_full_est, _, _ = _execute_r3_cohort_spatial_plan(
                    eff_cache_state,
                    norm_accesses,
                    grid,
                    alt_res,
                    comp,
                    ctx,
                    iterations=iterations,
                    recomputation_multiplier=recomputation_multiplier,
                    cohort_cap=alt_cap,
                    alignment_offset_bytes=alignment_offset_bytes,
                    staging_mode=staging_mode,
                    staging_depth=staging_depth,
                )
                r3_alts.append(alt_full_est)

        r3_full_with_alts = replace(r3_full_est, alternatives=tuple(r3_alts)) if len(r3_alts) > 1 else r3_full_est
        r3_applied_warm = dict(r3_phase_demand.entry_warm_applied_by_phys)

        def _eval_r3_cohort(
            cohort_grid: GridPlan,
            active_blocks_per_cu: int,
            *,
            cohort_start_cta: int = 0,
        ) -> ServiceEstimate:
            key_c = (int(cohort_start_cta), int(cohort_grid.productive_ctas))
            hit_c = r3_cohort_map.get(key_c)
            # The scheduler reports the occupied slots of the tail, not the
            # capacity that partitioned the phase. Repartitioning at the tail's
            # occupancy changes the preceding stack distances and can even
            # return the cost of the entire phase for the last slice.
            tail_blocks = (
                min(b_sched, key_c[1])
                if grid.placement_assumption == "contiguous_cu"
                else math.ceil(key_c[1] / cu_count)
            )
            if hit_c is not None and int(active_blocks_per_cu) in (b_sched, tail_blocks):
                return hit_c[0]
            eff_b_alt = max(1, min(residency.capacity_blocks_per_cu, int(active_blocks_per_cu)))
            c_res_alt = replace(
                residency,
                effective_blocks_per_cu=eff_b_alt,
                active_waves_per_cu=eff_b_alt * waves_per_cta,
                alternative_capacities=(eff_b_alt,),
            )
            _, _, sub_map, sub_full, _, _ = _execute_r3_cohort_spatial_plan(
                eff_cache_state,
                norm_accesses,
                grid,
                c_res_alt,
                comp,
                ctx,
                iterations=iterations,
                recomputation_multiplier=recomputation_multiplier,
                cohort_cap=max(1, cu_count * eff_b_alt),
                alignment_offset_bytes=alignment_offset_bytes,
                staging_mode=staging_mode,
                staging_depth=staging_depth,
            )
            if key_c in sub_map:
                return sub_map[key_c][0]
            return sub_full

        setattr(_eval_r3_cohort, "_is_interior_shift_invariant", bool(r3_interior_inv))
        setattr(
            _eval_r3_cohort,
            "_check_shift_invariance_for_capacity",
            lambda cap_q: bool(r3_interior_inv and int(cap_q) == cohort_cap_est),
        )
        if return_next_cache_state:
            return r3_full_with_alts, _eval_r3_cohort, r3_applied_warm, r3_next_state
        return r3_full_with_alts, _eval_r3_cohort, r3_applied_warm
    primary_active_ctas = min(grid.launched_ctas, total_prod, cohort_cap_est) if residency.effective_blocks_per_cu > 0 else 0
    if residency.effective_blocks_per_cu > 0 and total_prod > 0 and iterations > 0:
        can_skip_entries = bool(
            lightweight
            and not eff_cache_state.carries_cross_phase_residency
            and not eff_cache_state.tracks_intra_invocation_aliases
            and not eff_cache_state.initial_entry_warm_by_phys
        )
        next_cache_state, phase_cache_demand = transition_l2_cache_state(
            eff_cache_state,
            norm_accesses,
            grid,
            comp,
            ctx,
            iterations=iterations,
            recomputation_multiplier=recomputation_multiplier,
            active_ctas=primary_active_ctas,
            alignment_offset_bytes=alignment_offset_bytes,
            skip_residency_entries=can_skip_entries,
        )
    else:
        next_cache_state = eff_cache_state
        phase_cache_demand = PhaseCacheDemand(
            by_index=tuple(None for _ in norm_accesses),
            by_access_id=MappingProxyType({}),
            entry_warm_applied_by_phys=MappingProxyType({}),
            total_entry_warm_applied_bytes=0,
            total_resident_hit_sector_bytes=0.0,
            dirty_writeback_bytes_delta=0,
            replacement_bytes_delta=0,
        )

    if warm_budget_by_alloc is not None:
        warm_budget_by_alloc.clear()
        for entry_rem in next_cache_state.entries:
            if entry_rem.uncredited_entry_warm_bytes > 0:
                warm_budget_by_alloc[entry_rem.phys_id] = int(entry_rem.uncredited_entry_warm_bytes)

    pre_evaluated_c0 = (
        not include_residency_alternatives
        and cohort_cap_est > 0
        and total_prod > cohort_cap_est
    )
    if pre_evaluated_c0:
        init_grid = replace(grid, productive_ctas=cohort_cap_est)
        eff_b_c0 = min(residency.capacity_blocks_per_cu, b_sched)
        init_res = (
            residency
            if (eff_b_c0 == residency.effective_blocks_per_cu and residency.alternative_capacities == (eff_b_c0,))
            else replace(
                residency,
                effective_blocks_per_cu=eff_b_c0,
                active_waves_per_cu=eff_b_c0 * waves_per_cta,
                alternative_capacities=(eff_b_c0,),
            )
        )
    else:
        init_grid = grid
        init_res = residency

    primary_est, full_meta = _evaluate_phase_single_residency(
        norm_accesses,
        init_grid,
        init_res,
        comp,
        ctx,
        iterations,
        recomputation_multiplier,
        alignment_offset_bytes,
        full_productive_ctas=total_prod,
        cohort_start_cta=0,
        consume_warm_budget=False,
        lightweight=lightweight and not include_residency_alternatives,
        phase_cache_demand=phase_cache_demand,
        cache_state=eff_cache_state,
    )

    alts: List[Any] = [full_meta]
    if include_residency_alternatives and comp.wave_width >= 1 and len(residency.alternative_capacities) > 1:
        waves_per_cta_alt = math.ceil(grid.threads_per_cta / comp.wave_width)
        for alt_blocks in residency.alternative_capacities:
            if alt_blocks == residency.effective_blocks_per_cu:
                continue
            alt_res = replace(
                residency,
                capacity_blocks_per_cu=max(alt_blocks, residency.capacity_blocks_per_cu),
                effective_blocks_per_cu=alt_blocks,
                active_waves_per_cu=alt_blocks * waves_per_cta_alt,
                alternative_capacities=(alt_blocks,),
            )
            alt_active_ctas = min(grid.launched_ctas, total_prod, cu_count * max(0, alt_blocks))
            _, alt_phase_demand = transition_l2_cache_state(
                eff_cache_state,
                norm_accesses,
                grid,
                comp,
                ctx,
                iterations=iterations,
                recomputation_multiplier=recomputation_multiplier,
                active_ctas=alt_active_ctas,
                alignment_offset_bytes=alignment_offset_bytes,
            )
            alt_est, _ = _evaluate_phase_single_residency(
                norm_accesses,
                grid,
                alt_res,
                comp,
                ctx,
                iterations,
                recomputation_multiplier,
                alignment_offset_bytes,
                full_productive_ctas=total_prod,
                consume_warm_budget=False,
                phase_cache_demand=alt_phase_demand,
                cache_state=eff_cache_state,
            )
            alts.append(alt_est)

    full_est_with_meta = replace(primary_est, alternatives=tuple(alts)) if len(alts) > 1 else primary_est
    single_cohort_est = primary_est
    phase_applied_warm: Dict[str, int] = dict(phase_cache_demand.entry_warm_applied_by_phys)
    full_phase_ws_bytes: Optional[float] = full_meta.get("path_b_calibration_ws_bytes")
    has_mixed_b_and_c_cal = bool(
        full_phase_ws_bytes is not None
        and "path_c_analytical" in (full_meta.get("selected_path_names") or ())
    )
    full_active_ctas = int(full_meta.get("active_ctas_device", 0))
    init_prod_ctas = init_grid.productive_ctas

    def _eval_cohort(
        cohort_grid: GridPlan,
        active_blocks_per_cu: int,
        *,
        cohort_start_cta: int = 0,
    ) -> ServiceEstimate:
        eff_b = max(0, min(residency.capacity_blocks_per_cu, int(active_blocks_per_cu)))
        c_active_ctas = min(cohort_grid.launched_ctas, cohort_grid.productive_ctas, cu_count * eff_b)
        if (
            not has_mixed_b_and_c_cal
            and cohort_start_cta == 0
            and cohort_grid.productive_ctas == init_prod_ctas
            and cohort_grid.launched_ctas == grid.launched_ctas
            and c_active_ctas == full_active_ctas
            and (eff_b > 0 or residency.effective_blocks_per_cu == 0)
        ):
            return single_cohort_est

        if eff_b == residency.effective_blocks_per_cu and residency.alternative_capacities == (eff_b,):
            c_res = residency
        else:
            c_res = replace(
                residency,
                effective_blocks_per_cu=eff_b,
                active_waves_per_cu=eff_b * waves_per_cta,
                alternative_capacities=(eff_b,),
            )
        # Authoritative `phase_cache_demand` is ALWAYS passed directly (NEVER `None` rebuilding from ctx!)
        c_est, _ = _evaluate_phase_single_residency(
            norm_accesses,
            cohort_grid,
            c_res,
            comp,
            ctx,
            iterations,
            recomputation_multiplier,
            alignment_offset_bytes,
            full_productive_ctas=total_prod,
            calibration_working_set_bytes=full_phase_ws_bytes,
            cohort_start_cta=cohort_start_cta,
            consume_warm_budget=False,
            lightweight=lightweight,
            phase_cache_demand=phase_cache_demand,
            cache_state=eff_cache_state,
        )
        return c_est

    def _invariant_for_capacity(cap_q: int) -> bool:
        # In the non-spatial service path only the P33 dispersion query
        # consumes the starting CTA. Its eligibility is offset-independent.
        # Require a full-sized first cohort with the same calibration inputs;
        # a failed P33 query still counts as an offset-dependent attempt.
        if (
            pre_evaluated_c0 and cap_q == cohort_cap_est
            and _is_cold_cache_protocol(ctx.cache_protocol)
            and not eff_cache_state.carries_cross_phase_residency
            and not phase_cache_demand.total_resident_hit_sector_bytes
            and full_meta.get("queried_dispersion") is False
            and (
                full_phase_ws_bytes is None or len(norm_accesses) > 1
                or all(a.direction not in ("read", "staged_global_to_shared") for a in norm_accesses)
            )
        ):
            return True
        return _check_cohort_interior_shift_invariance(
            norm_accesses,
            full_meta,
            grid,
            int(cap_q),
            iterations,
            incoming_cache_state=eff_cache_state,
            phase_cache_demand=phase_cache_demand,
            l2_capacity_bytes=eff_cache_state.l2_capacity_bytes,
        )

    setattr(_eval_cohort, "_is_interior_shift_invariant", _invariant_for_capacity(cohort_cap_est))
    setattr(_eval_cohort, "_check_shift_invariance_for_capacity", _invariant_for_capacity)

    if return_next_cache_state:
        return full_est_with_meta, _eval_cohort, phase_applied_warm, next_cache_state
    return full_est_with_meta, _eval_cohort, phase_applied_warm


def make_cohort_memory_estimator(
    accesses: Sequence[MemoryAccess],
    full_grid: GridPlan,
    base_residency: ResidencyResult,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    iterations: int = 1,
    recomputation_multiplier: int = 1,
    *,
    alignment_offset_bytes: Optional[int] = None,
) -> Callable[..., ServiceEstimate]:
    """Create a per-cohort callback `(cohort_grid, active_blocks_per_cu, *, cohort_start_cta=0) -> ServiceEstimate`."""
    _, cohort_fn, _ = prepare_phase_memory_service(
        accesses,
        full_grid,
        base_residency,
        hw,
        ctx,
        iterations=iterations,
        recomputation_multiplier=recomputation_multiplier,
        alignment_offset_bytes=alignment_offset_bytes,
        include_residency_alternatives=False,
    )
    return cohort_fn


def estimate_phase_memory_service(
    accesses: Tuple[MemoryAccess, ...],
    grid: GridPlan,
    residency: ResidencyResult,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    iterations: int = 1,
    recomputation_multiplier: int = 1,
    *,
    alignment_offset_bytes: Optional[int] = None,
    full_productive_ctas: Optional[int] = None,
    calibration_working_set_bytes: Optional[float] = None,
    cohort_start_cta: int = 0,
    warm_budget_by_alloc: Optional[Dict[str, int]] = None,
    alias_to_phys: Optional[Mapping[str, str]] = None,
    alloc_bytes_by_phys: Optional[Mapping[str, int]] = None,
    staging_mode: Optional[str] = None,
    staging_depth: int = 1,
) -> ServiceEstimate:
    """Estimate phase memory throughput service time using mutually exclusive Paths A/B/C/D."""
    if not isinstance(grid, GridPlan):
        raise TypeError("grid must be a GridPlan")
    if not isinstance(residency, ResidencyResult):
        raise TypeError("residency must be a ResidencyResult")
    comp = ensure_compiled_profile(hw)
    if not isinstance(ctx, ExecutionContext):
        raise TypeError("ctx must be an ExecutionContext")
    validate_warm_cache_protocol(ctx)
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError(f"iterations must be a non-negative int, got {iterations!r}")
    if (
        isinstance(recomputation_multiplier, bool)
        or not isinstance(recomputation_multiplier, int)
        or recomputation_multiplier < 1
    ):
        raise ValueError(f"recomputation_multiplier must be an int >= 1, got {recomputation_multiplier!r}")
    if (
        calibration_working_set_bytes is not None
        and (
            isinstance(calibration_working_set_bytes, bool)
            or not isinstance(calibration_working_set_bytes, (int, float))
            or not math.isfinite(float(calibration_working_set_bytes))
            or float(calibration_working_set_bytes) < 0.0
        )
    ):
        raise ValueError(
            f"calibration_working_set_bytes must be None or finite >= 0, got {calibration_working_set_bytes!r}"
        )
    if isinstance(cohort_start_cta, bool) or not isinstance(cohort_start_cta, int) or cohort_start_cta < 0:
        raise ValueError(f"cohort_start_cta must be a non-negative int, got {cohort_start_cta!r}")

    norm_accesses = tuple(accesses)
    if not all(isinstance(a, MemoryAccess) for a in norm_accesses):
        raise TypeError("accesses must contain MemoryAccess instances")

    if (
        comp.p34_survival is not None
        and full_productive_ctas is None
        and cohort_start_cta == 0
        and grid.task_mapping is not None
        and any(
            a.direction not in ("shared_read", "shared_write") and a.access_relation is not None
            for a in norm_accesses
        )
    ):
        r3_est, _, _ = prepare_phase_memory_service(
            norm_accesses,
            grid,
            residency,
            comp,
            ctx,
            iterations=iterations,
            recomputation_multiplier=recomputation_multiplier,
            alignment_offset_bytes=alignment_offset_bytes,
            warm_budget_by_alloc=warm_budget_by_alloc,
            alias_to_phys=alias_to_phys,
            alloc_bytes_by_phys=alloc_bytes_by_phys,
            include_residency_alternatives=True,
            staging_mode=staging_mode,
            staging_depth=staging_depth,
        )
        return r3_est

    eff_state_single = build_initial_l2_cache_state(
        ctx,
        comp,
        accesses=norm_accesses,
        warm_budget_override=warm_budget_by_alloc,
        alias_to_phys_override=alias_to_phys,
        alloc_bytes_by_phys_override=alloc_bytes_by_phys,
    )
    total_prod_single = (
        int(full_productive_ctas)
        if (full_productive_ctas is not None and full_productive_ctas >= grid.productive_ctas)
        else grid.productive_ctas
    )
    full_grid_single = (
        replace(
            grid,
            grid_shape=(max(grid.launched_ctas, total_prod_single), 1, 1),
            productive_ctas=total_prod_single,
        )
        if total_prod_single != grid.productive_ctas
        else grid
    )
    cu_cnt_s = max(1, comp.cu_count or 1)
    act_ctas_s = min(
        full_grid_single.launched_ctas,
        full_grid_single.productive_ctas,
        cu_cnt_s * max(0, residency.effective_blocks_per_cu),
    )
    next_state_single, phase_demand_single = transition_l2_cache_state(
        eff_state_single,
        norm_accesses,
        full_grid_single,
        comp,
        ctx,
        iterations=iterations,
        recomputation_multiplier=recomputation_multiplier,
        active_ctas=act_ctas_s,
        alignment_offset_bytes=alignment_offset_bytes,
    )
    if warm_budget_by_alloc is not None:
        warm_budget_by_alloc.clear()
        for entry_rem in next_state_single.entries:
            if entry_rem.uncredited_entry_warm_bytes > 0:
                warm_budget_by_alloc[entry_rem.phys_id] = int(entry_rem.uncredited_entry_warm_bytes)

    primary_est, meta = _evaluate_phase_single_residency(
        norm_accesses,
        grid,
        residency,
        comp,
        ctx,
        iterations,
        recomputation_multiplier,
        alignment_offset_bytes,
        full_productive_ctas=full_productive_ctas,
        calibration_working_set_bytes=calibration_working_set_bytes,
        cohort_start_cta=cohort_start_cta,
        consume_warm_budget=False,
        phase_cache_demand=phase_demand_single,
        cache_state=eff_state_single,
    )

    alts: List[Any] = [meta]
    if comp.wave_width >= 1 and len(residency.alternative_capacities) > 1:
        waves_per_cta = math.ceil(grid.threads_per_cta / comp.wave_width)
        for alt_blocks in residency.alternative_capacities:
            if alt_blocks == residency.effective_blocks_per_cu:
                continue
            alt_res = replace(
                residency,
                capacity_blocks_per_cu=max(alt_blocks, residency.capacity_blocks_per_cu),
                effective_blocks_per_cu=alt_blocks,
                active_waves_per_cu=alt_blocks * waves_per_cta,
                alternative_capacities=(alt_blocks,),
            )
            alt_act_ctas = min(
                full_grid_single.launched_ctas,
                full_grid_single.productive_ctas,
                cu_cnt_s * max(0, alt_blocks),
            )
            _, alt_demand = transition_l2_cache_state(
                eff_state_single,
                norm_accesses,
                full_grid_single,
                comp,
                ctx,
                iterations=iterations,
                recomputation_multiplier=recomputation_multiplier,
                active_ctas=alt_act_ctas,
                alignment_offset_bytes=alignment_offset_bytes,
            )
            alt_est, _ = _evaluate_phase_single_residency(
                norm_accesses,
                grid,
                alt_res,
                comp,
                ctx,
                iterations,
                recomputation_multiplier,
                alignment_offset_bytes,
                full_productive_ctas=full_productive_ctas,
                calibration_working_set_bytes=calibration_working_set_bytes,
                cohort_start_cta=cohort_start_cta,
                consume_warm_budget=False,
                phase_cache_demand=alt_demand,
                cache_state=eff_state_single,
            )
            alts.append(alt_est)

    return replace(primary_est, alternatives=tuple(alts))


def compute_l2_cache_interface(
    plan: ProgramPlan,
    op: OperatorSpec,
    hw: Union[HardwareProfile, CompiledProfile],
    ctx: ExecutionContext,
    *,
    final_cache_state: Optional[L2CacheState] = None,
    applied_warm_by_alloc: Optional[Mapping[str, int]] = None,
    total_hbm_write_bytes: int = 0,
    ordered_kernel_phases: Optional[Sequence[Tuple[str, Any]]] = None,
    device_id: Any = "gpu:0",
) -> L2CacheInterface:
    """Compute Stage-2 `L2CacheInterface` exclusively from `transition_l2_cache_state` (zero dual-model drift)."""
    _ = (applied_warm_by_alloc, total_hbm_write_bytes)
    comp = ensure_compiled_profile(hw)
    validate_warm_cache_protocol(ctx)

    if final_cache_state is not None:
        return materialize_l2_cache_interface(final_cache_state, device_id=device_id)

    state = build_initial_l2_cache_state(ctx, comp, op=op, plan=plan)
    phases_seq: List[Tuple[GridPlan, Any]] = []
    if ordered_kernel_phases is not None:
        for _, ph_item in ordered_kernel_phases:
            if isinstance(ph_item, tuple) and len(ph_item) == 2:
                phases_seq.append((ph_item[0], ph_item[1]))
    if not phases_seq:
        for kp in plan.kernels:
            for ph in kp.all_phases:
                phases_seq.append((kp.grid, ph))

    for g_ph, ph in phases_seq:
        if ph.iterations <= 0 or g_ph.productive_ctas <= 0:
            continue
        state, _ = transition_l2_cache_state(
            state,
            ph.memory_accesses,
            g_ph,
            comp,
            ctx,
            iterations=ph.iterations,
            recomputation_multiplier=ph.recomputation_multiplier,
        )

    return materialize_l2_cache_interface(state, device_id=device_id)

