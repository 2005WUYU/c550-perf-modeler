"""Hardware-parameterized CTA and wave residency model."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from gpu_perf_sim.op_sim.plans import GridPlan, LiveValueEstimate
from gpu_perf_sim.op_sim.profile import (
    CurvePayload,
    HardwareProfile,
    RegisterPool,
    ResidencyTopology,
    SharedMemoryPool,
)

VALID_RESIDENCY_EVIDENCE_STATUSES: Tuple[str, ...] = (
    "measured",
    "documented",
    "inferred",
    "validated",
    "witnessed",
    "extrapolated",
    "unknown",
    "unsupported",
)


def _check_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be int, got {type(val).__name__}")
    if val < 0:
        raise ValueError(f"{name} must be >= 0, got {val!r}")
    return val


def _opt_pos_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int) and val > 0:
        return val
    return None


def _opt_nonneg_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int) and val >= 0:
        return val
    return None


@dataclass(frozen=True)
class ResidencyEstimate:
    """Compact active block and wave summary per compute unit."""

    active_blocks_per_cu: int
    active_waves_per_cu: int
    limiting_resource: str


@dataclass(frozen=True)
class ResidencyResult:
    """Immutable compute-unit residency evaluation with cliff alternatives and provenance."""

    capacity_blocks_per_cu: int
    effective_blocks_per_cu: int
    active_waves_per_cu: int
    limiting_resource: str
    alternative_capacities: Tuple[int, ...]
    vector_regs_used: int
    scalar_regs_used: Optional[int]
    shared_bytes_allocated: int
    evidence_status: str
    evidence_ids: Tuple[str, ...]
    notes: Tuple[str, ...] = ()
    spill_risk: bool = False

    def __post_init__(self) -> None:
        cap = _check_nonneg_int(self.capacity_blocks_per_cu, "ResidencyResult.capacity_blocks_per_cu")
        eff = _check_nonneg_int(self.effective_blocks_per_cu, "ResidencyResult.effective_blocks_per_cu")
        if eff > cap:
            raise ValueError(
                f"ResidencyResult.effective_blocks_per_cu ({eff}) cannot exceed "
                f"capacity_blocks_per_cu ({cap})"
            )
        _check_nonneg_int(self.active_waves_per_cu, "ResidencyResult.active_waves_per_cu")

        if not self.limiting_resource or not isinstance(self.limiting_resource, str):
            raise ValueError("ResidencyResult.limiting_resource must be a non-empty string")

        norm_alts = tuple(
            _check_nonneg_int(x, f"ResidencyResult.alternative_capacities[{idx}]")
            for idx, x in enumerate(self.alternative_capacities)
        )
        if not norm_alts:
            norm_alts = (eff,)
        object.__setattr__(self, "alternative_capacities", norm_alts)

        _check_nonneg_int(self.vector_regs_used, "ResidencyResult.vector_regs_used")
        if self.scalar_regs_used is not None:
            _check_nonneg_int(self.scalar_regs_used, "ResidencyResult.scalar_regs_used")
        _check_nonneg_int(self.shared_bytes_allocated, "ResidencyResult.shared_bytes_allocated")

        if self.evidence_status not in VALID_RESIDENCY_EVIDENCE_STATUSES:
            raise ValueError(
                f"ResidencyResult.evidence_status must be in {VALID_RESIDENCY_EVIDENCE_STATUSES}, "
                f"got {self.evidence_status!r}"
            )

        norm_eids = tuple(str(e) for e in self.evidence_ids if str(e))
        object.__setattr__(self, "evidence_ids", norm_eids)

        if isinstance(self.notes, str):
            norm_notes = (self.notes,) if self.notes else ()
        else:
            norm_notes = tuple(str(n) for n in self.notes if str(n))
        object.__setattr__(self, "notes", norm_notes)

        if not isinstance(self.spill_risk, bool):
            raise TypeError("ResidencyResult.spill_risk must be bool")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "capacity_blocks_per_cu": self.capacity_blocks_per_cu,
            "effective_blocks_per_cu": self.effective_blocks_per_cu,
            "active_waves_per_cu": self.active_waves_per_cu,
            "limiting_resource": self.limiting_resource,
            "alternative_capacities": list(self.alternative_capacities),
            "vector_regs_used": self.vector_regs_used,
            "scalar_regs_used": self.scalar_regs_used,
            "shared_bytes_allocated": self.shared_bytes_allocated,
            "evidence_status": self.evidence_status,
            "evidence_ids": list(self.evidence_ids),
            "notes": list(self.notes),
            "spill_risk": self.spill_risk,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ResidencyResult":
        sr = data.get("scalar_regs_used")
        return cls(
            capacity_blocks_per_cu=int(data["capacity_blocks_per_cu"]),
            effective_blocks_per_cu=int(data["effective_blocks_per_cu"]),
            active_waves_per_cu=int(data["active_waves_per_cu"]),
            limiting_resource=str(data["limiting_resource"]),
            alternative_capacities=tuple(int(x) for x in data.get("alternative_capacities", ())),
            vector_regs_used=int(data["vector_regs_used"]),
            scalar_regs_used=int(sr) if sr is not None else None,
            shared_bytes_allocated=int(data["shared_bytes_allocated"]),
            evidence_status=str(data["evidence_status"]),
            evidence_ids=tuple(str(e) for e in data.get("evidence_ids", ())),
            notes=tuple(str(n) for n in data.get("notes", ())),
            spill_risk=bool(data.get("spill_risk", False)),
        )


def _dedup_preserve_order(items: Sequence[str]) -> Tuple[str, ...]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _extract_realization_calibration(hw: HardwareProfile) -> Dict[str, Any]:
    """Extract profile-driven vector and scalar realization parameters without hardcoded quanta."""
    ev_rr = hw.core.get("resource_realization")
    has_rr = (
        ev_rr is not None
        and ev_rr.support == "supported"
        and isinstance(ev_rr.value, Mapping)
    )
    rr_val: Mapping[str, Any] = ev_rr.value if has_rr else {}  # type: ignore[assignment]

    vec_quantum = _opt_pos_int(
        rr_val.get("vector_allocation_quantum_regs")
        if "vector_allocation_quantum_regs" in rr_val
        else rr_val.get("mt_allocation_quantum_regs")
    )
    scalar_quantum = _opt_pos_int(
        rr_val.get("scalar_allocation_quantum_regs")
        if "scalar_allocation_quantum_regs" in rr_val
        else rr_val.get("st_allocation_quantum_regs")
    )
    vec_arch_max = _opt_pos_int(
        rr_val.get("vector_architectural_max_regs")
        if "vector_architectural_max_regs" in rr_val
        else rr_val.get("mt_architectural_max_regs_per_thread")
    )
    scalar_arch_max = _opt_pos_int(
        rr_val.get("scalar_max_regs_per_wave")
        if "scalar_max_regs_per_wave" in rr_val
        else rr_val.get("st_observed_compiler_max_regs_per_wave")
    )

    topo = hw.refinements.residency_topology
    if topo is not None:
        for rp in topo.register_pools:
            if "scalar" in rp.consumers and "vector" not in rp.consumers:
                if scalar_quantum is None:
                    scalar_quantum = rp.allocation_quantum
                if scalar_arch_max is None:
                    scalar_arch_max = rp.capacity_per_partition
            elif "vector" in rp.consumers or rp.accounting_unit == "lane_register":
                if vec_quantum is None:
                    vec_quantum = rp.allocation_quantum
                if vec_arch_max is None and rp.accounting_unit == "lane_register":
                    vec_arch_max = rp.capacity_per_partition

    vec_samples = (
        rr_val.get("vector_realization_samples")
        or rr_val.get("t64_mt_realization_samples")
        or ()
    )
    residuals: List[int] = []
    for sample in vec_samples:
        if isinstance(sample, Mapping):
            chains = sample.get("logical_chains", sample.get("n_mt_chains"))
            realized = sample.get("realized_regs", sample.get("num_mt_regs"))
            if isinstance(chains, int) and isinstance(realized, int):
                residuals.append(max(0, realized - chains))

    raw_ovh_min = _opt_nonneg_int(
        rr_val.get("vector_overhead_regs_min")
        if "vector_overhead_regs_min" in rr_val
        else rr_val.get("mt_live_chain_overhead_regs_min")
    )
    raw_ovh_max = _opt_nonneg_int(
        rr_val.get("vector_overhead_regs_max")
        if "vector_overhead_regs_max" in rr_val
        else rr_val.get("mt_live_chain_overhead_regs_max")
    )

    if residuals:
        residuals_sorted = sorted(residuals)
        ovh_min = raw_ovh_min if raw_ovh_min is not None else residuals_sorted[0]
        ovh_max = raw_ovh_max if raw_ovh_max is not None else residuals_sorted[-1]
        ovh_med = residuals_sorted[len(residuals_sorted) // 2]
        has_vec_ovh = True
    elif raw_ovh_min is not None or raw_ovh_max is not None:
        ovh_min = raw_ovh_min if raw_ovh_min is not None else 0
        ovh_max = raw_ovh_max if raw_ovh_max is not None else ovh_min
        ovh_med = (ovh_min + ovh_max) // 2
        has_vec_ovh = True
    else:
        ovh_min = 0
        ovh_med = 0
        ovh_max = 0
        has_vec_ovh = False

    st_samples = (
        rr_val.get("scalar_realization_samples")
        or rr_val.get("t64_st_realization_samples")
        or ()
    )
    st_floors: List[int] = []
    for sample in st_samples:
        if isinstance(sample, Mapping):
            chains = sample.get("logical_chains", sample.get("n_st_chains"))
            realized = sample.get("realized_regs", sample.get("num_st_regs"))
            if isinstance(chains, int) and isinstance(realized, int):
                st_floors.append(max(0, realized - chains))

    raw_scalar_floor = _opt_nonneg_int(rr_val.get("scalar_abi_floor_regs"))
    if st_floors:
        scalar_abi_floor = min(st_floors)
    elif raw_scalar_floor is not None:
        scalar_abi_floor = raw_scalar_floor
    elif scalar_quantum is not None:
        scalar_abi_floor = scalar_quantum
    else:
        scalar_abi_floor = 0

    has_calibration = bool(has_rr or topo is not None or has_vec_ovh)

    return {
        "has_calibration": has_calibration,
        "vec_quantum": vec_quantum,
        "scalar_quantum": scalar_quantum,
        "vec_arch_max": vec_arch_max,
        "scalar_arch_max": scalar_arch_max,
        "ovh_min": max(0, ovh_min),
        "ovh_med": max(0, ovh_med),
        "ovh_max": max(0, max(ovh_min, ovh_max)),
        "scalar_abi_floor": max(0, scalar_abi_floor),
    }


def estimate_live_register_realization(
    live_values: LiveValueEstimate,
    hw: HardwareProfile,
) -> Tuple[int, int, Tuple[int, int]]:
    """Estimate cardless `(expected_vec_regs, expected_scalar_regs, (vec_low, vec_high))`.

    Strictly profile-driven from `hw.core['resource_realization']`: no arbitrary prefetch
    discounts, no fixed staging overhead constants, and no silent clipping before spill checks.
    """
    if not isinstance(live_values, LiveValueEstimate):
        raise TypeError("live_values must be a LiveValueEstimate")
    if not isinstance(hw, HardwareProfile):
        raise TypeError("hw must be a HardwareProfile")

    cal = _extract_realization_calibration(hw)
    r_logical = live_values.total_vector_words
    idx_ctrl_words = live_values.index_words + live_values.control_words

    uncovered_med = max(0, cal["ovh_med"] - idx_ctrl_words)
    uncovered_min = max(0, cal["ovh_min"] - idx_ctrl_words)
    uncovered_max = max(0, cal["ovh_max"] - idx_ctrl_words)

    # Preserve true unclipped register demand so `R_logical > max_regs_per_thread` is never hidden
    expected_vec = max(1, r_logical + uncovered_med)

    vec_q = cal["vec_quantum"]
    coalesce_budget = (
        min(vec_q, max(0, idx_ctrl_words - cal["ovh_min"]))
        if vec_q is not None
        else 0
    )
    vec_low = max(1, min(r_logical + uncovered_min, expected_vec - coalesce_budget))

    q_spread = max(1, vec_q // 2) if vec_q is not None else 0
    sched_slack_hi = (cal["ovh_max"] - cal["ovh_med"]) + q_spread
    raw_high = max(expected_vec, r_logical + uncovered_max, expected_vec + sched_slack_hi)

    vec_arch_max = cal["vec_arch_max"]
    if vec_arch_max is not None and r_logical <= vec_arch_max and expected_vec <= vec_arch_max:
        vec_high = min(vec_arch_max, raw_high)
    else:
        vec_high = raw_high

    if live_values.scalar_words > 0:
        expected_scalar = max(cal["scalar_abi_floor"], live_values.scalar_words)
    else:
        expected_scalar = max(0, cal["scalar_abi_floor"])

    return expected_vec, expected_scalar, (vec_low, vec_high)


def _is_scalar_only_pool(rp: RegisterPool) -> bool:
    has_scalar = "scalar" in rp.consumers or rp.accounting_unit == "wave_register"
    has_vector = (
        "vector" in rp.consumers
        or "matrix" in rp.consumers
        or rp.accounting_unit == "lane_register"
    )
    return has_scalar and not has_vector


def _pool_waves_per_partition(
    rp: RegisterPool,
    *,
    max_waves_per_partition: int,
    wave_width: int,
    vector_regs: int,
    scalar_regs: Optional[int],
    vec_arch_max: Optional[int],
) -> Tuple[int, int]:
    """Return `(allocated_units, max_waves_in_partition)` for one `RegisterPool`."""
    q = max(1, rp.allocation_quantum)
    has_scalar = "scalar" in rp.consumers or rp.accounting_unit == "wave_register"
    has_vector = (
        "vector" in rp.consumers
        or "matrix" in rp.consumers
        or rp.accounting_unit == "lane_register"
    )

    if has_scalar and not has_vector:
        if scalar_regs is None or scalar_regs <= 0:
            return 0, max_waves_per_partition
        alloc = q * math.ceil(scalar_regs / q)
    elif has_vector and not has_scalar:
        if vec_arch_max is not None and vector_regs > vec_arch_max:
            return q * math.ceil(vector_regs / q), 0
        if vector_regs <= 0:
            return 0, max_waves_per_partition
        demand_units = (
            vector_regs * wave_width if rp.allocation_scope == "thread" else vector_regs
        )
        alloc = q * math.ceil(demand_units / q)
    else:
        if vec_arch_max is not None and vector_regs > vec_arch_max:
            return q * math.ceil(vector_regs / q), 0
        v_units = vector_regs if rp.accounting_unit == "lane_register" else vector_regs * wave_width
        s_val = scalar_regs or 0
        s_units = (
            math.ceil(s_val / max(1, wave_width))
            if rp.accounting_unit == "lane_register"
            else s_val
        )
        if rp.combine_rule == "round_separately":
            a_v = q * math.ceil(v_units / q) if v_units > 0 else 0
            a_s = q * math.ceil(s_units / q) if s_units > 0 else 0
            alloc = a_v + a_s
        else:
            tot = v_units + s_units
            alloc = q * math.ceil(tot / q) if tot > 0 else 0
        if alloc <= 0:
            return 0, max_waves_per_partition

    if alloc > rp.capacity_per_partition:
        return alloc, 0
    return alloc, min(max_waves_per_partition, rp.capacity_per_partition // alloc)


def _shared_pool_allocation_and_cap(
    sp: SharedMemoryPool,
    *,
    static_bytes: int,
    dynamic_bytes: int,
    max_blocks_per_cu: int,
) -> Tuple[int, int]:
    """Return `(allocated_bytes, max_blocks_per_cu_for_pool)` for one `SharedMemoryPool`."""
    avail = max(0, sp.capacity_bytes - sp.reserved_bytes)
    q = max(1, sp.allocation_quantum_bytes)
    if sp.combine_rule == "round_separately":
        s_stat = q * math.ceil(static_bytes / q) if static_bytes > 0 else 0
        s_dyn = q * math.ceil(dynamic_bytes / q) if dynamic_bytes > 0 else 0
        s_alloc = s_stat + s_dyn
    else:
        tot = static_bytes + dynamic_bytes
        s_alloc = q * math.ceil(tot / q) if tot > 0 else 0

    if s_alloc > avail:
        return s_alloc, 0
    if s_alloc == 0:
        return 0, max_blocks_per_cu
    return s_alloc, min(max_blocks_per_cu, avail // s_alloc)


def _evaluate_topology_once(
    topo: ResidencyTopology,
    *,
    wave_width: int,
    threads_per_cta: int,
    max_threads_per_block: Optional[int],
    max_shared_per_block: Optional[int],
    vector_regs: int,
    scalar_regs: Optional[int],
    static_smem: int,
    dynamic_smem: int,
    vec_arch_max: Optional[int],
) -> Dict[str, Any]:
    """Evaluate exact pool allocation capacity for a single resource point."""
    waves_per_cta = math.ceil(threads_per_cta / wave_width)

    if max_threads_per_block is not None and threads_per_cta > max_threads_per_block:
        return {
            "capacity": 0,
            "limiting_resource": "thread_slots",
            "shared_allocated": 0,
        }

    total_req_smem = static_smem + dynamic_smem
    if max_shared_per_block is not None and total_req_smem > max_shared_per_block:
        return {
            "capacity": 0,
            "limiting_resource": "shared_memory",
            "shared_allocated": total_req_smem,
        }

    b_block = topo.max_blocks_per_cu
    b_thread = topo.max_threads_per_cu // threads_per_cta

    per_pool_waves: Dict[str, int] = {}
    partition_counts: List[int] = []
    for rp in topo.register_pools:
        partition_counts.append(rp.partition_count)
        _, wp = _pool_waves_per_partition(
            rp,
            max_waves_per_partition=topo.max_waves_per_partition,
            wave_width=wave_width,
            vector_regs=vector_regs,
            scalar_regs=scalar_regs,
            vec_arch_max=vec_arch_max,
        )
        per_pool_waves[rp.pool_id] = wp

    part_count = min(partition_counts) if partition_counts else 1
    w_partition = min([topo.max_waves_per_partition, *per_pool_waves.values()])
    if w_partition <= 0:
        b_regs = 0
    elif topo.wave_placement_rule == "partition_confined":
        b_regs = part_count * (w_partition // waves_per_cta)
    else:
        b_regs = (part_count * w_partition) // waves_per_cta

    b_shared = b_block
    max_smem_alloc = 0
    for sp in topo.shared_memory_pools:
        s_alloc, b_pool = _shared_pool_allocation_and_cap(
            sp,
            static_bytes=static_smem,
            dynamic_bytes=dynamic_smem,
            max_blocks_per_cu=b_block,
        )
        max_smem_alloc = max(max_smem_alloc, s_alloc)
        b_shared = min(b_shared, b_pool)

    b_cap = max(0, min(b_block, b_thread, b_regs, b_shared))

    if b_cap == b_shared and b_shared < min(b_block, b_thread, b_regs):
        limiting = "shared_memory"
    elif b_cap == b_regs and b_regs < min(b_block, b_thread):
        min_pools = [
            pid
            for pid, wp in per_pool_waves.items()
            if wp == w_partition and wp < topo.max_waves_per_partition
        ]
        if len(min_pools) == 1:
            limiting = f"register_pool:{min_pools[0]}"
        else:
            limiting = "registers"
    elif b_cap == b_thread and b_thread < b_block:
        limiting = "thread_slots"
    else:
        limiting = "block_or_wave_slots"

    return {
        "capacity": b_cap,
        "limiting_resource": limiting,
        "shared_allocated": max_smem_alloc,
    }


def _collect_frontier_rows(
    rf_val: Any,
    rr_val: Mapping[str, Any],
    wave_width: int,
    include_scalar_samples: bool,
) -> List[Mapping[str, Any]]:
    frontier_rows: List[Mapping[str, Any]] = []
    if isinstance(rf_val, CurvePayload):
        frontier_rows.extend(r for r in rf_val.rows if isinstance(r, Mapping))
    elif isinstance(rf_val, Mapping):
        for obs in rf_val.get("cliff_observations", ()) or ():
            if isinstance(obs, Mapping):
                frontier_rows.append(obs)
        sub_curve = rf_val.get("curve")
        if isinstance(sub_curve, CurvePayload):
            frontier_rows.extend(r for r in sub_curve.rows if isinstance(r, Mapping))
        elif isinstance(sub_curve, Mapping) and "rows" in sub_curve:
            frontier_rows.extend(r for r in sub_curve["rows"] if isinstance(r, Mapping))

    for s_key in ("vector_realization_samples", "t64_mt_realization_samples"):
        for s in rr_val.get(s_key, ()) or ():
            if isinstance(s, Mapping) and "B_model_capacity" in s:
                frontier_rows.append(
                    {
                        "threads": wave_width,
                        "num_mt_regs": s.get("realized_regs", s.get("num_mt_regs", 0)),
                        "num_st_regs": 0,
                        "static_smem_bytes": 0,
                        "dynamic_smem_bytes": 0,
                        "B_model_capacity": s["B_model_capacity"],
                    }
                )
    if include_scalar_samples:
        for s_key in ("scalar_realization_samples", "t64_st_realization_samples"):
            for s in rr_val.get(s_key, ()) or ():
                if isinstance(s, Mapping) and "B_model_capacity" in s:
                    frontier_rows.append(
                        {
                            "threads": wave_width,
                            "num_mt_regs": 0,
                            "num_st_regs": s.get("realized_regs", s.get("num_st_regs", 0)),
                            "static_smem_bytes": 0,
                            "dynamic_smem_bytes": 0,
                            "B_model_capacity": s["B_model_capacity"],
                        }
                    )
    return frontier_rows


def _evaluate_tier1_frontier_once(
    hw: HardwareProfile,
    *,
    wave_width: int,
    threads_per_cta: int,
    max_threads_per_block: Optional[int],
    max_shared_per_block: Optional[int],
    vector_regs: int,
    scalar_regs: Optional[int],
    static_smem: int,
    dynamic_smem: int,
    vec_arch_max: Optional[int],
) -> Dict[str, Any]:
    """Empirical Tier-1 fallback using `hw.core['residency_frontier']` without hardcoded topology constants."""
    waves_per_cta = math.ceil(threads_per_cta / wave_width)
    if max_threads_per_block is not None and threads_per_cta > max_threads_per_block:
        return {
            "capacity": 0,
            "limiting_resource": "thread_slots",
            "shared_allocated": 0,
            "exact_match": False,
            "has_evidence": True,
        }

    total_req_smem = static_smem + dynamic_smem
    if max_shared_per_block is not None and total_req_smem > max_shared_per_block:
        return {
            "capacity": 0,
            "limiting_resource": "shared_memory",
            "shared_allocated": total_req_smem,
            "exact_match": False,
            "has_evidence": True,
        }

    ev_rf = hw.core.get("residency_frontier")
    has_rf = ev_rf is not None and ev_rf.support == "supported" and ev_rf.value is not None
    rf_val = ev_rf.value if has_rf else None

    ev_rr = hw.core.get("resource_realization")
    rr_val: Mapping[str, Any] = (
        ev_rr.value
        if (ev_rr is not None and ev_rr.support == "supported" and isinstance(ev_rr.value, Mapping))
        else {}
    )

    frontier_rows = _collect_frontier_rows(
        rf_val,
        rr_val,
        wave_width,
        include_scalar_samples=(scalar_regs is not None),
    )

    b_block_opt: Optional[int] = None
    max_threads_cu_opt: Optional[int] = None
    max_waves_cu_opt: Optional[int] = None

    if isinstance(rf_val, Mapping):
        b_block_opt = _opt_pos_int(rf_val.get("max_blocks_per_cu"))
        max_threads_cu_opt = _opt_pos_int(rf_val.get("max_threads_per_cu"))
        max_waves_cu_opt = _opt_pos_int(rf_val.get("max_waves_per_cu"))
        part_cnt = _opt_pos_int(rf_val.get("partitions_per_cu"))
        max_w_part = _opt_pos_int(rf_val.get("max_waves_per_partition"))
        if max_waves_cu_opt is None and part_cnt is not None and max_w_part is not None:
            max_waves_cu_opt = part_cnt * max_w_part
        if max_waves_cu_opt is None and max_threads_cu_opt is not None:
            max_waves_cu_opt = max_threads_cu_opt // wave_width
        if max_threads_cu_opt is None and max_waves_cu_opt is not None:
            max_threads_cu_opt = max_waves_cu_opt * wave_width
        if b_block_opt is None and max_waves_cu_opt is not None:
            b_block_opt = max_waves_cu_opt

    if frontier_rows and (b_block_opt is None or max_waves_cu_opt is None):
        obs_blocks = [
            int(
                r.get(
                    "B_model_capacity",
                    r.get("capacity_blocks_per_cu", r.get("B_observed_peak", 0)),
                )
            )
            for r in frontier_rows
        ]
        obs_waves = [
            int(
                r.get(
                    "B_model_capacity",
                    r.get("capacity_blocks_per_cu", r.get("B_observed_peak", 0)),
                )
            )
            * math.ceil(int(r.get("threads", r.get("threads_per_cta", wave_width))) / wave_width)
            for r in frontier_rows
        ]
        if b_block_opt is None and max(obs_blocks, default=0) > 0:
            b_block_opt = max(obs_blocks)
        if max_waves_cu_opt is None and max(obs_waves, default=0) > 0:
            max_waves_cu_opt = max(obs_waves)
        if max_threads_cu_opt is None and max_waves_cu_opt is not None:
            max_threads_cu_opt = max_waves_cu_opt * wave_width

    if b_block_opt is None or max_waves_cu_opt is None or max_threads_cu_opt is None:
        return {
            "capacity": 0,
            "limiting_resource": "unknown",
            "shared_allocated": total_req_smem,
            "exact_match": False,
            "has_evidence": False,
        }

    b_block = b_block_opt
    b_thread = max_threads_cu_opt // threads_per_cta
    b_wave_slots = max_waves_cu_opt // waves_per_cta

    smem_q = int(_opt_pos_int(rr_val.get("smem_allocation_quantum_bytes")) or 1)
    smem_rule = str(rr_val.get("smem_combine_rule", "sum_then_round"))
    if smem_rule == "round_separately":
        s_stat = smem_q * math.ceil(static_smem / smem_q) if static_smem > 0 else 0
        s_dyn = smem_q * math.ceil(dynamic_smem / smem_q) if dynamic_smem > 0 else 0
        s_alloc = s_stat + s_dyn
    else:
        s_alloc = smem_q * math.ceil(total_req_smem / smem_q) if total_req_smem > 0 else 0

    if max_shared_per_block is not None:
        if s_alloc > max_shared_per_block:
            b_shared = 0
        elif s_alloc > 0:
            b_shared = min(b_block, max_shared_per_block // s_alloc)
        else:
            b_shared = b_block
    else:
        b_shared = b_block

    exact_cap: Optional[int] = None
    exact_lim: Optional[str] = None
    w_dom_cap = max_waves_cu_opt
    w_vec_only_cap = max_waves_cu_opt
    w_sc_only_cap = max_waves_cu_opt
    any_dominated = False

    for row in frontier_rows:
        r_thr = int(row.get("threads", row.get("threads_per_cta", wave_width)))
        r_vec = int(row.get("vector_regs", row.get("num_mt_regs", 0)))
        r_sc = int(row.get("scalar_regs", row.get("num_st_regs", 0)))
        r_stat = int(row.get("static_smem_bytes", row.get("shared_static_bytes", 0)))
        r_dyn = int(row.get("dynamic_smem_bytes", row.get("shared_dynamic_bytes", 0)))
        r_cap = int(
            row.get(
                "B_model_capacity",
                row.get("capacity_blocks_per_cu", row.get("B_observed_peak", b_block)),
            )
        )

        if (
            r_thr == threads_per_cta
            and r_vec == vector_regs
            and (scalar_regs is None or r_sc == scalar_regs)
            and r_stat == static_smem
            and r_dyn == dynamic_smem
        ):
            exact_cap = r_cap
            exact_lim = str(row.get("limiting_resource") or "")
            break

        # Pure Pareto resource dominance: an observed configuration with ZERO shared memory and
        # no greater vector or scalar register demand cannot have smaller wave capacity than query.
        if (r_stat + r_dyn) == 0:
            r_waves_cu = r_cap * math.ceil(r_thr / wave_width)
            sc_ok = (r_sc == 0) if scalar_regs is None else (r_sc <= scalar_regs)
            if r_vec <= vector_regs and sc_ok:
                any_dominated = True
                w_dom_cap = min(w_dom_cap, r_waves_cu)
                if r_sc == 0:
                    w_vec_only_cap = min(w_vec_only_cap, r_waves_cu)
                if r_vec == 0 and scalar_regs is not None:
                    w_sc_only_cap = min(w_sc_only_cap, r_waves_cu)

    if vec_arch_max is not None and vector_regs > vec_arch_max:
        w_dom_cap = 0
        w_vec_only_cap = 0

    b_regs = w_dom_cap // waves_per_cta
    b_regs_vec = w_vec_only_cap // waves_per_cta
    b_regs_sc = (w_sc_only_cap // waves_per_cta) if scalar_regs is not None else b_wave_slots

    if exact_cap is not None:
        b_cap = exact_cap
    else:
        b_cap = max(0, min(b_block, b_thread, b_wave_slots, b_regs, b_shared))

    if exact_lim:
        limiting = exact_lim
    elif b_cap == b_shared and b_shared < min(b_block, b_thread, b_regs):
        limiting = "shared_memory"
    elif b_cap == b_regs and b_regs < min(b_block, b_thread, b_wave_slots):
        if b_regs_vec < b_regs_sc:
            limiting = "registers:vector"
        elif b_regs_sc < b_regs_vec:
            limiting = "registers:scalar"
        else:
            limiting = "registers"
    elif b_cap == b_thread and b_thread < b_block:
        limiting = "thread_slots"
    else:
        limiting = "block_or_wave_slots"

    has_ev = bool(exact_cap is not None or any_dominated or frontier_rows)
    return {
        "capacity": b_cap,
        "limiting_resource": limiting,
        "shared_allocated": s_alloc,
        "exact_match": exact_cap is not None,
        "has_evidence": has_ev,
    }


def _profile_has_scalar_register_pool(hw: HardwareProfile, cal: Mapping[str, Any]) -> bool:
    """Return True when `hw` declares a scalar register pool or scalar register constraint."""
    topo = hw.refinements.residency_topology
    if topo is not None:
        if any("scalar" in rp.consumers or rp.accounting_unit == "wave_register" for rp in topo.register_pools):
            return True
    if cal.get("scalar_quantum") is not None or cal.get("scalar_arch_max") is not None:
        return True
    ev_rr = hw.core.get("resource_realization")
    if ev_rr is not None and ev_rr.support == "supported" and isinstance(ev_rr.value, Mapping):
        if ev_rr.value.get("scalar_realization_samples") or ev_rr.value.get("t64_st_realization_samples"):
            return True
    ev_rf = hw.core.get("residency_frontier")
    if ev_rf is not None and ev_rf.support == "supported" and isinstance(ev_rf.value, Mapping):
        for obs in ev_rf.value.get("cliff_observations", ()) or ():
            if isinstance(obs, Mapping) and int(obs.get("scalar_regs", obs.get("num_st_regs", 0)) or 0) > 0:
                return True
    return False


def _profile_has_shared_memory_pool(hw: HardwareProfile, max_smem_block: Optional[int]) -> bool:
    """Return True when `hw` declares an on-chip shared-memory pool constraint."""
    topo = hw.refinements.residency_topology
    if topo is not None and len(topo.shared_memory_pools) > 0:
        return True
    return bool(max_smem_block is not None and max_smem_block > 0)


def _parse_compiled_resources(
    compiled_resources: Mapping[str, Any],
    live_values: LiveValueEstimate,
) -> Tuple[int, Optional[int], int, int, bool, bool, List[str]]:
    """Extract `(vector_regs, scalar_regs, static_smem, dynamic_smem, shared_observed, has_spills, notes)`."""
    notes: List[str] = ["diagnostic_mode: using compiled_resources"]

    raw_vec = None
    for vkey in ("vector_regs", "mt_regs", "num_mt_regs", "num_regs"):
        if vkey in compiled_resources and compiled_resources[vkey] is not None:
            raw_vec = compiled_resources[vkey]
            break
    if raw_vec is None:
        raise ValueError(
            "compiled_resources must provide 'vector_regs' (or 'mt_regs' / 'num_regs') in diagnostic mode"
        )
    vec_regs = _check_nonneg_int(int(raw_vec), "compiled_resources.vector_regs")

    raw_scalar = None
    for skey in ("scalar_regs", "st_regs", "num_st_regs"):
        if skey in compiled_resources:
            raw_scalar = compiled_resources[skey]
            break
    if raw_scalar is None:
        scalar_regs: Optional[int] = None
        notes.append("diagnostic_mode: scalar_regs is None (unobserved/censored); scalar register pool left unconstrained")
    else:
        scalar_regs = _check_nonneg_int(int(raw_scalar), "compiled_resources.scalar_regs")

    has_static = "static_shared_bytes" in compiled_resources and compiled_resources["static_shared_bytes"] is not None
    has_dynamic = "dynamic_shared_bytes" in compiled_resources and compiled_resources["dynamic_shared_bytes"] is not None
    has_total = "shared_bytes" in compiled_resources and compiled_resources["shared_bytes"] is not None

    shared_observed = bool(
        has_total
        or (has_static and has_dynamic)
        or (has_static and live_values.shared_dynamic_bytes == 0)
        or (has_dynamic and live_values.shared_static_bytes == 0)
    )

    if has_static or has_dynamic:
        static_smem = _check_nonneg_int(
            int(compiled_resources["static_shared_bytes"]) if has_static else live_values.shared_static_bytes,
            "compiled_resources.static_shared_bytes",
        )
        dynamic_smem = _check_nonneg_int(
            int(compiled_resources["dynamic_shared_bytes"]) if has_dynamic else live_values.shared_dynamic_bytes,
            "compiled_resources.dynamic_shared_bytes",
        )
    elif has_total:
        static_smem = _check_nonneg_int(int(compiled_resources["shared_bytes"]), "compiled_resources.shared_bytes")
        dynamic_smem = 0
    else:
        static_smem = live_values.shared_static_bytes
        dynamic_smem = live_values.shared_dynamic_bytes
        notes.append("diagnostic_mode: shared_bytes omitted; falling back to LiveValueEstimate shared memory")

    has_spills = False
    for sp_key in ("spill_bytes", "spills", "spill_op_count", "spill_stores", "spill_loads"):
        sp_val = compiled_resources.get(sp_key)
        if isinstance(sp_val, (int, float)) and not isinstance(sp_val, bool) and sp_val > 0:
            has_spills = True
            notes.append(f"diagnostic_mode: compiler reported {sp_key}={sp_val}")
            break

    return vec_regs, scalar_regs, static_smem, dynamic_smem, shared_observed, has_spills, notes


def evaluate_residency(
    grid: GridPlan,
    live_values: LiveValueEstimate,
    hw: HardwareProfile,
    compiled_resources: Optional[Dict[str, Any]] = None,
) -> ResidencyResult:
    """Evaluate cardless (blind) or compiler-informed (diagnostic) CTA/wave residency per CU."""
    if not isinstance(grid, GridPlan):
        raise TypeError("grid must be a GridPlan")
    if not isinstance(live_values, LiveValueEstimate):
        raise TypeError("live_values must be a LiveValueEstimate")
    if not isinstance(hw, HardwareProfile):
        raise TypeError("hw must be a HardwareProfile")

    wave_width = hw.wave_width
    if wave_width is None or wave_width < 1:
        raise ValueError("HardwareProfile.wave_width must be a positive integer")

    ev_max_thr = hw.core.get("max_threads_per_block")
    max_threads_block = (
        int(ev_max_thr.value)
        if (ev_max_thr is not None and isinstance(ev_max_thr.value, int) and not isinstance(ev_max_thr.value, bool))
        else None
    )
    ev_max_smem = hw.core.get("max_shared_bytes_per_block")
    max_smem_block = (
        int(ev_max_smem.value)
        if (ev_max_smem is not None and isinstance(ev_max_smem.value, int) and not isinstance(ev_max_smem.value, bool))
        else None
    )

    cal = _extract_realization_calibration(hw)
    vec_arch_max: Optional[int] = cal["vec_arch_max"]
    scalar_arch_max: Optional[int] = cal["scalar_arch_max"]

    notes: List[str] = []
    evidence_list: List[str] = []
    for ckey in ("residency_frontier", "resource_realization", "max_shared_bytes_per_block"):
        ev_c = hw.core.get(ckey)
        if ev_c is not None:
            evidence_list.extend(ev_c.evidence_ids)

    has_scalar_pool = _profile_has_scalar_register_pool(hw, cal)
    has_shared_pool = _profile_has_shared_memory_pool(hw, max_smem_block)

    spill_risk = False
    is_blind = compiled_resources is None
    diag_all_pools_observed = False
    if is_blind:
        vec_regs, scalar_regs, (vec_low, vec_high) = estimate_live_register_realization(live_values, hw)
        static_smem = live_values.shared_static_bytes
        dynamic_smem = live_values.shared_dynamic_bytes
        notes.append(
            f"blind_mode: estimated vector_regs={vec_regs} [{vec_low}, {vec_high}], scalar_regs={scalar_regs}"
        )
        r_logical = live_values.total_vector_words
        if vec_arch_max is not None and (r_logical > vec_arch_max or vec_regs > vec_arch_max):
            spill_risk = True
            notes.append(
                f"spill_risk: R_logical={r_logical} (estimated={vec_regs}) exceeds max_regs_per_thread={vec_arch_max}"
            )
        if scalar_arch_max is not None and scalar_regs > scalar_arch_max:
            spill_risk = True
            notes.append(
                f"spill_risk: scalar_words={live_values.scalar_words} exceeds max_scalar_regs_per_wave={scalar_arch_max}"
            )
    else:
        if not isinstance(compiled_resources, Mapping):
            raise TypeError("compiled_resources must be a mapping or None")
        (
            vec_regs,
            scalar_regs,
            static_smem,
            dynamic_smem,
            shared_observed,
            diag_spills,
            diag_notes,
        ) = _parse_compiled_resources(compiled_resources, live_values)
        vec_low, vec_high = vec_regs, vec_regs
        notes.extend(diag_notes)
        missing_pools: List[str] = []
        if has_scalar_pool and scalar_regs is None:
            missing_pools.append("scalar_regs")
        if has_shared_pool and not shared_observed:
            missing_pools.append("shared_bytes")
        diag_all_pools_observed = len(missing_pools) == 0
        if not diag_all_pools_observed:
            notes.append(
                f"diagnostic_mode: partial resource observation ({', '.join(missing_pools)} unobserved/censored) "
                "-> evidence_status='inferred'"
            )
        if diag_spills:
            spill_risk = True
        if vec_arch_max is not None and vec_regs > vec_arch_max:
            spill_risk = True
            notes.append(
                f"spill_risk: compiled vector_regs={vec_regs} exceeds max_regs_per_thread={vec_arch_max}"
            )

    topo = hw.refinements.residency_topology
    rf_ev = hw.core.get("residency_frontier")
    rf_status = (
        rf_ev.status
        if (rf_ev is not None and rf_ev.support == "supported")
        else "unknown"
    )

    def _clamp_eff(cap_val: int) -> int:
        if grid.residency_limit is not None:
            return min(cap_val, grid.residency_limit)
        return cap_val

    alt_eff_set: Set[int] = set()

    if topo is not None:
        for rp in topo.register_pools:
            evidence_list.extend(rp.evidence_ids)
        for sp in topo.shared_memory_pools:
            evidence_list.extend(sp.evidence_ids)

        primary = _evaluate_topology_once(
            topo,
            wave_width=wave_width,
            threads_per_cta=grid.threads_per_cta,
            max_threads_per_block=max_threads_block,
            max_shared_per_block=max_smem_block,
            vector_regs=vec_regs,
            scalar_regs=scalar_regs,
            static_smem=static_smem,
            dynamic_smem=dynamic_smem,
            vec_arch_max=vec_arch_max,
        )
        cap_blocks = int(primary["capacity"])
        phys_limiting = str(primary["limiting_resource"])
        smem_alloc = int(primary["shared_allocated"])

        for cand_vec in range(vec_low, vec_high + 1):
            ev_alt = _evaluate_topology_once(
                topo,
                wave_width=wave_width,
                threads_per_cta=grid.threads_per_cta,
                max_threads_per_block=max_threads_block,
                max_shared_per_block=max_smem_block,
                vector_regs=cand_vec,
                scalar_regs=scalar_regs,
                static_smem=static_smem,
                dynamic_smem=dynamic_smem,
                vec_arch_max=vec_arch_max,
            )
            alt_eff_set.add(_clamp_eff(int(ev_alt["capacity"])))

        for idx_p, rp in enumerate(topo.register_pools):
            if len(rp.capacity_candidates) > 1 and (not _is_scalar_only_pool(rp) or scalar_regs is not None):
                for cand_cap in rp.capacity_candidates:
                    alt_pools = tuple(
                        replace(p_obj, capacity_per_partition=cand_cap) if i == idx_p else p_obj
                        for i, p_obj in enumerate(topo.register_pools)
                    )
                    alt_topo = replace(topo, register_pools=alt_pools)
                    ev_cand = _evaluate_topology_once(
                        alt_topo,
                        wave_width=wave_width,
                        threads_per_cta=grid.threads_per_cta,
                        max_threads_per_block=max_threads_block,
                        max_shared_per_block=max_smem_block,
                        vector_regs=vec_regs,
                        scalar_regs=scalar_regs,
                        static_smem=static_smem,
                        dynamic_smem=dynamic_smem,
                        vec_arch_max=vec_arch_max,
                    )
                    alt_eff_set.add(_clamp_eff(int(ev_cand["capacity"])))

        if is_blind and not cal["has_calibration"]:
            evidence_status = "unknown"
        elif is_blind:
            evidence_status = "inferred"
            if len(alt_eff_set) > 1:
                notes.append(f"blind_mode: realization interval straddles discrete occupancy cliff {sorted(alt_eff_set)}")
        elif not diag_all_pools_observed:
            evidence_status = "inferred"
        else:
            evidence_status = rf_status if rf_status in VALID_RESIDENCY_EVIDENCE_STATUSES else "validated"
    else:
        notes.append("tier1_fallback: refinements.residency_topology is None; using core.residency_frontier")
        primary = _evaluate_tier1_frontier_once(
            hw,
            wave_width=wave_width,
            threads_per_cta=grid.threads_per_cta,
            max_threads_per_block=max_threads_block,
            max_shared_per_block=max_smem_block,
            vector_regs=vec_regs,
            scalar_regs=scalar_regs,
            static_smem=static_smem,
            dynamic_smem=dynamic_smem,
            vec_arch_max=vec_arch_max,
        )
        cap_blocks = int(primary["capacity"])
        phys_limiting = str(primary["limiting_resource"])
        smem_alloc = int(primary["shared_allocated"])
        has_tier1_ev = bool(primary.get("has_evidence", False))

        if has_tier1_ev:
            for cand_vec in range(vec_low, vec_high + 1):
                ev_alt = _evaluate_tier1_frontier_once(
                    hw,
                    wave_width=wave_width,
                    threads_per_cta=grid.threads_per_cta,
                    max_threads_per_block=max_threads_block,
                    max_shared_per_block=max_smem_block,
                    vector_regs=cand_vec,
                    scalar_regs=scalar_regs,
                    static_smem=static_smem,
                    dynamic_smem=dynamic_smem,
                    vec_arch_max=vec_arch_max,
                )
                alt_eff_set.add(_clamp_eff(int(ev_alt["capacity"])))

        if not has_tier1_ev or (is_blind and not cal["has_calibration"]):
            evidence_status = "unknown"
            notes.append("tier1_fallback: insufficient residency_frontier or realization evidence; status=unknown")
        elif not is_blind and diag_all_pools_observed and bool(primary["exact_match"]):
            evidence_status = "measured"
        else:
            evidence_status = "inferred"

    eff_blocks = _clamp_eff(cap_blocks)
    alt_eff_set.add(eff_blocks)

    if grid.residency_limit is not None and grid.residency_limit < cap_blocks:
        limiting_resource = "residency_limit"
        notes.append(
            f"residency_limit={grid.residency_limit} clamps physical capacity={cap_blocks} "
            f"(physical_limiting={phys_limiting})"
        )
    else:
        limiting_resource = phys_limiting

    waves_per_cta = math.ceil(grid.threads_per_cta / wave_width)
    active_waves = eff_blocks * waves_per_cta

    return ResidencyResult(
        capacity_blocks_per_cu=cap_blocks,
        effective_blocks_per_cu=eff_blocks,
        active_waves_per_cu=active_waves,
        limiting_resource=limiting_resource,
        alternative_capacities=tuple(sorted(alt_eff_set)),
        vector_regs_used=vec_regs,
        scalar_regs_used=scalar_regs,
        shared_bytes_allocated=smem_alloc,
        evidence_status=evidence_status,
        evidence_ids=_dedup_preserve_order(evidence_list),
        notes=tuple(notes),
        spill_risk=spill_risk,
    )
