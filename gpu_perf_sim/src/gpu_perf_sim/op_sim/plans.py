"""Constructive execution-plan schedules and anti-double-counting descriptors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from gpu_perf_sim.op_sim.specs import TemporaryAllocation, dtype_bitwidth

VALID_TASK_MAPPING_ORDERS: Tuple[str, ...] = (
    "lexicographic",
    "swizzle_group",
    "morton",
    "split_inner",
    "split_outer",
)

VALID_SPLIT_ORDERS: Tuple[str, ...] = (
    "split_inner",
    "split_outer",
)

VALID_MOVEMENT_CONTRACTS: Tuple[str, ...] = (
    "direct_register",
    "staged_shared",
    "shared_broadcast",
)

VALID_ACCESS_RELATION_CLASSES: Tuple[str, ...] = (
    "affine",
    "piecewise_quasi_affine",
    "value_dependent_bounded",
    "general_value_dependent",
)

VALID_BYTE_BASES: Tuple[str, ...] = (
    "none",
    "useful_logical",
    "issued_lane",
    "transaction_sector",
    "hbm_physical",
    "aggregate_rw",
    "rfo_scenario",
)

VALID_TIMING_SCOPES: Tuple[str, ...] = (
    "net_service",
    "stream_amortized",
    "standalone_event",
    "whole_grid_inclusive",
    "isolated_invocation",
)

VALID_COVERAGE_STATUSES: Tuple[str, ...] = (
    "covered",
    "interpolated",
    "analytical_fallback",
    "extrapolated",
    "quarantined_fallback",
    "insufficient_evidence",
    "unsupported",
)

VALID_CTA_INDEX_MAPPINGS: Tuple[str, ...] = (
    "row_fastest",
    "within_row_fastest",
    "split_fastest",
    "tile_fastest",
    "interleaved",
    "linear",
    "permuted",
)

VALID_PLACEMENT_ASSUMPTIONS: Tuple[str, ...] = (
    "round_robin_cu",
    "contiguous_cu",
    "locality_grouped_cu",
    "arbitrary",
)

VALID_MEMORY_DIRECTIONS: Tuple[str, ...] = (
    "read",
    "write",
    "rmw",
    "shared_read",
    "shared_write",
    "staged_global_to_shared",
)

VALID_LANE_ADDRESS_PATTERNS: Tuple[str, ...] = (
    "contiguous",
    "strided",
    "broadcast",
    "swizzled",
    "indirect_gather",
    "indirect_scatter",
    "predicated_partial",
)

VALID_ISSUED_BYTE_SCOPES: Tuple[str, ...] = (
    "per_cta_per_iteration",
    "per_cta_per_phase",
)

VALID_ACCESS_ROLES: Tuple[str, ...] = (
    "payload",
    "metadata",
    "reduction_shared",
    "scratch",
)

VALID_ALLOCATION_OWNERSHIPS: Tuple[str, ...] = (
    "input",
    "output",
    "scratch",
    "persistent_state",
    "unspecified",
)

VALID_ADDRESS_DEPENDENCY_KINDS: Tuple[str, ...] = (
    "independent",
    "indexed_lookup",
    "pointer_chase",
)

VALID_LANE_LOCAL_PATTERNS: Tuple[str, ...] = (
    "contiguous",
    "strided",
    "broadcast",
    "swizzled",
    "predicated_partial",
    "irregular",
)

VALID_INSTRUCTION_UNIT_KINDS: Tuple[str, ...] = (
    "lane_step",
    "math_op",
    "matrix_wave_inst",
    "matrix_math_op",
    "wave_op",
    "bundle_call",
)

VALID_DEPENDENCY_KINDS: Tuple[str, ...] = (
    "data",
    "barrier",
    "memory_wait",
    "buffer_reuse",
    "control",
    "reduction",
)

VALID_STAGING_MODES: Tuple[str, ...] = (
    "async_global_to_shared",
    "sync_global_to_shared",
    "shared_stage",
    "register_prefetch",
)

VALID_KERNEL_ROLES: Tuple[str, ...] = (
    "single",
    "primary",
    "main",
    "merge",
    "combine",
    "reduction_pass1",
    "reduction_pass2",
    "secondary",
)

VALID_EXECUTION_PROVENANCES: Tuple[str, ...] = (
    "declaration_only",
    "source_conditioned",
)


def _check_signed_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be int, got {type(val).__name__}")
    return val


def _check_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be int, got {type(val).__name__}")
    if val < 0:
        raise ValueError(f"{name} must be >= 0, got {val!r}")
    return val


def _check_pos_int(val: Any, name: str) -> int:
    v = _check_nonneg_int(val, name)
    if v < 1:
        raise ValueError(f"{name} must be >= 1, got {val!r}")
    return v


def _check_nonneg_finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


@dataclass(frozen=True)
class ServiceEstimate:
    """Anti-double-counting service time estimate with explicit consumption flags."""

    time_ns: float
    byte_basis: str
    timing_scope: str
    includes_launch: bool
    includes_transaction_loss: bool
    includes_concurrency_loss: bool
    includes_compute_overlap: bool
    resource_demands: Dict[str, float]
    evidence_ids: Tuple[str, ...]
    coverage_status: str
    alternatives: Tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_ns", _check_nonneg_finite(self.time_ns, "ServiceEstimate.time_ns"))
        if self.byte_basis not in VALID_BYTE_BASES:
            raise ValueError(
                f"ServiceEstimate.byte_basis must be in {VALID_BYTE_BASES}, got {self.byte_basis!r}"
            )
        if self.timing_scope not in VALID_TIMING_SCOPES:
            raise ValueError(
                f"ServiceEstimate.timing_scope must be in {VALID_TIMING_SCOPES}, got {self.timing_scope!r}"
            )
        for bname in (
            "includes_launch",
            "includes_transaction_loss",
            "includes_concurrency_loss",
            "includes_compute_overlap",
        ):
            if not isinstance(getattr(self, bname), bool):
                raise TypeError(f"ServiceEstimate.{bname} must be bool")

        if not isinstance(self.resource_demands, Mapping):
            raise TypeError("ServiceEstimate.resource_demands must be a mapping")
        cleaned_demands: Dict[str, float] = {}
        for rk, rv in self.resource_demands.items():
            if not rk or not isinstance(rk, str):
                raise ValueError("ServiceEstimate.resource_demands keys must be non-empty strings")
            cleaned_demands[rk] = _check_nonneg_finite(rv, f"resource_demands[{rk!r}]")
        object.__setattr__(self, "resource_demands", cleaned_demands)

        norm_eids = tuple(str(x) for x in self.evidence_ids)
        if any(not e for e in norm_eids):
            raise ValueError("ServiceEstimate.evidence_ids entries must be non-empty strings")
        object.__setattr__(self, "evidence_ids", norm_eids)

        if self.coverage_status not in VALID_COVERAGE_STATUSES:
            raise ValueError(
                f"ServiceEstimate.coverage_status must be in {VALID_COVERAGE_STATUSES}, "
                f"got {self.coverage_status!r}"
            )

        norm_alts = tuple(self.alternatives)
        for idx, alt in enumerate(norm_alts):
            if isinstance(alt, ServiceEstimate):
                continue
            if isinstance(alt, (int, float)) and not isinstance(alt, bool):
                _check_nonneg_finite(alt, f"alternatives[{idx}]")
            elif isinstance(alt, Mapping):
                continue
            else:
                raise TypeError(
                    f"ServiceEstimate.alternatives[{idx}] must be ServiceEstimate, non-negative float, or mapping"
                )
        object.__setattr__(self, "alternatives", norm_alts)

    @property
    def time_us(self) -> float:
        return self.time_ns / 1000.0

    def assert_can_add_launch(self) -> None:
        if self.includes_launch or self.timing_scope in {
            "stream_amortized",
            "standalone_event",
            "whole_grid_inclusive",
            "isolated_invocation",
        }:
            raise ValueError(
                f"Cannot add launch overhead to ServiceEstimate with includes_launch={self.includes_launch}, "
                f"timing_scope={self.timing_scope!r}"
            )

    def assert_can_apply_transaction_loss(self) -> None:
        if self.includes_transaction_loss:
            raise ValueError("Transaction amplification loss is already included in ServiceEstimate")

    def assert_can_apply_concurrency_loss(self) -> None:
        if self.includes_concurrency_loss:
            raise ValueError("Concurrency/locality loss is already included in ServiceEstimate")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "time_ns": self.time_ns,
            "byte_basis": self.byte_basis,
            "timing_scope": self.timing_scope,
            "includes_launch": self.includes_launch,
            "includes_transaction_loss": self.includes_transaction_loss,
            "includes_concurrency_loss": self.includes_concurrency_loss,
            "includes_compute_overlap": self.includes_compute_overlap,
            "resource_demands": dict(self.resource_demands),
            "evidence_ids": list(self.evidence_ids),
            "coverage_status": self.coverage_status,
            "alternatives": [
                a.to_dict() if isinstance(a, ServiceEstimate) else a
                for a in self.alternatives
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ServiceEstimate":
        raw_alts = data.get("alternatives", ())
        alts = []
        for a in raw_alts:
            if isinstance(a, Mapping) and "time_ns" in a and "byte_basis" in a:
                alts.append(cls.from_dict(a))
            else:
                alts.append(a)
        return cls(
            time_ns=float(data["time_ns"]),
            byte_basis=str(data["byte_basis"]),
            timing_scope=str(data["timing_scope"]),
            includes_launch=bool(data["includes_launch"]),
            includes_transaction_loss=bool(data["includes_transaction_loss"]),
            includes_concurrency_loss=bool(data["includes_concurrency_loss"]),
            includes_compute_overlap=bool(data["includes_compute_overlap"]),
            resource_demands={str(k): float(v) for k, v in dict(data.get("resource_demands", {})).items()},
            evidence_ids=tuple(data.get("evidence_ids", ())),
            coverage_status=str(data["coverage_status"]),
            alternatives=tuple(alts),
        )


def _normalize_segment_lengths(
    raw: Any,
    label: str,
) -> Tuple[Tuple[str, Tuple[int, ...]], ...]:
    if not raw:
        return ()
    items_list: list[Tuple[str, Tuple[int, ...]]] = []
    if isinstance(raw, Mapping):
        raw_pairs = list(raw.items())
    elif isinstance(raw, (tuple, list)):
        raw_pairs = list(raw)
    else:
        raise TypeError(f"{label} must be a Mapping or sequence of (axis_name, lengths) pairs")
    seen_axes: set[str] = set()
    for entry in raw_pairs:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(f"{label} entries must be (axis_name, lengths) pairs")
        ax_name, vals = entry[0], entry[1]
        if not isinstance(ax_name, str) or not ax_name:
            raise ValueError(f"{label} axis name must be a non-empty string")
        if ax_name in seen_axes:
            raise ValueError(f"Duplicate axis {ax_name!r} in {label}")
        seen_axes.add(ax_name)
        if not isinstance(vals, (tuple, list)):
            raise TypeError(f"{label}[{ax_name!r}] must be a sequence of non-negative integers")
        norm_vals = tuple(_check_nonneg_int(v, f"{label}[{ax_name!r}] item") for v in vals)
        items_list.append((ax_name, norm_vals))
    return tuple(items_list)


@dataclass(frozen=True)
class TaskMapping:
    """Explicit bijective/tiled mapping from launched CTA index to logical task coordinates."""

    task_axes: Tuple[str, ...]
    task_grid_shape: Tuple[int, ...]
    tile_extents: Tuple[int, ...]
    order: str = "lexicographic"
    swizzle_group_size: int = 1
    swizzle_major_axis: int = 0
    split_axis: Optional[str] = None
    split_factor: int = 1
    swizzle_minor_axis: Optional[int] = None
    split_order: str = "split_inner"
    active_domain_bounds: Tuple[Tuple[int, int], ...] = ()
    segment_binding_ref: Optional[str] = None
    segment_lengths: Tuple[Tuple[str, Tuple[int, ...]], ...] = ()

    def __post_init__(self) -> None:
        norm_axes = tuple(str(a) for a in self.task_axes)
        if not norm_axes or any(not a for a in norm_axes):
            raise ValueError("TaskMapping.task_axes must be a non-empty tuple of non-empty names")
        if len(set(norm_axes)) != len(norm_axes):
            raise ValueError(f"Duplicate axis names in TaskMapping.task_axes: {norm_axes}")
        object.__setattr__(self, "task_axes", norm_axes)

        norm_grid = tuple(_check_pos_int(d, "TaskMapping.task_grid_shape dim") for d in self.task_grid_shape)
        norm_tiles = tuple(_check_pos_int(d, "TaskMapping.tile_extents dim") for d in self.tile_extents)
        if len(norm_grid) != len(norm_axes) or len(norm_tiles) != len(norm_axes):
            raise ValueError(
                "TaskMapping.task_grid_shape and tile_extents must match task_axes length"
            )
        object.__setattr__(self, "task_grid_shape", norm_grid)
        object.__setattr__(self, "tile_extents", norm_tiles)

        if self.order not in VALID_TASK_MAPPING_ORDERS:
            raise ValueError(
                f"TaskMapping.order must be in {VALID_TASK_MAPPING_ORDERS}, got {self.order!r}"
            )
        _check_pos_int(self.swizzle_group_size, "TaskMapping.swizzle_group_size")
        maj = _check_nonneg_int(self.swizzle_major_axis, "TaskMapping.swizzle_major_axis")
        if maj >= len(norm_axes):
            raise ValueError(
                f"TaskMapping.swizzle_major_axis ({maj}) out of range for rank {len(norm_axes)}"
            )
        if self.swizzle_minor_axis is not None:
            min_ax = _check_nonneg_int(self.swizzle_minor_axis, "TaskMapping.swizzle_minor_axis")
            if min_ax >= len(norm_axes):
                raise ValueError(
                    f"TaskMapping.swizzle_minor_axis ({min_ax}) out of range for rank {len(norm_axes)}"
                )
            if len(norm_axes) >= 2 and min_ax == maj:
                raise ValueError(
                    f"TaskMapping.swizzle_minor_axis ({min_ax}) must differ from swizzle_major_axis ({maj})"
                )
        if self.split_axis is not None and (not isinstance(self.split_axis, str) or not self.split_axis):
            raise ValueError("TaskMapping.split_axis must be None or a non-empty string")
        _check_pos_int(self.split_factor, "TaskMapping.split_factor")

        eff_split_ord = self.split_order
        if self.order in VALID_SPLIT_ORDERS and eff_split_ord == "split_inner":
            eff_split_ord = self.order
        if eff_split_ord not in VALID_SPLIT_ORDERS:
            raise ValueError(
                f"TaskMapping.split_order must be in {VALID_SPLIT_ORDERS}, got {eff_split_ord!r}"
            )
        object.__setattr__(self, "split_order", eff_split_ord)

        if self.active_domain_bounds:
            norm_bounds: list[Tuple[int, int]] = []
            if len(self.active_domain_bounds) != len(norm_axes):
                raise ValueError(
                    f"TaskMapping.active_domain_bounds length ({len(self.active_domain_bounds)}) "
                    f"must match task_axes length ({len(norm_axes)})"
                )
            for pair in self.active_domain_bounds:
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError("TaskMapping.active_domain_bounds entries must be (lo, hi) pairs")
                lo = _check_nonneg_int(pair[0], "TaskMapping.active_domain_bounds lo")
                hi = _check_nonneg_int(pair[1], "TaskMapping.active_domain_bounds hi")
                if hi < lo:
                    raise ValueError(f"TaskMapping.active_domain_bounds hi ({hi}) < lo ({lo})")
                norm_bounds.append((lo, hi))
            object.__setattr__(self, "active_domain_bounds", tuple(norm_bounds))
        else:
            object.__setattr__(self, "active_domain_bounds", ())

        if self.segment_binding_ref is not None and (
            not isinstance(self.segment_binding_ref, str) or not self.segment_binding_ref
        ):
            raise ValueError("TaskMapping.segment_binding_ref must be None or a non-empty string")
        object.__setattr__(
            self,
            "segment_lengths",
            _normalize_segment_lengths(self.segment_lengths, "TaskMapping.segment_lengths"),
        )

    def segment_lengths_map(self) -> Dict[str, Tuple[int, ...]]:
        """Return immutable per-parent segment lengths keyed by segmented axis name."""
        return {ax_n: lens for ax_n, lens in self.segment_lengths}

    @property
    def total_tasks(self) -> int:
        prod = 1
        for d in self.task_grid_shape:
            prod *= d
        return prod * self.split_factor

    def cta_to_task_coords(self, cta_id: int) -> Tuple[Tuple[int, ...], int]:
        """Map linear `cta_id` to `(task_coords, split_idx)` under the declared traversal order."""
        cid = _check_nonneg_int(cta_id, "cta_id")
        sf = self.split_factor
        rank = len(self.task_grid_shape)
        eff_split_ord = self.order if self.order in VALID_SPLIT_ORDERS else self.split_order
        if eff_split_ord == "split_outer" and sf > 1:
            task_prod = 1
            for d in self.task_grid_shape:
                task_prod *= d
            split_idx = (cid // task_prod) % sf
            base_id = cid % task_prod
        elif sf > 1:
            split_idx = cid % sf
            base_id = cid // sf
        else:
            split_idx = 0
            base_id = cid

        if self.order == "swizzle_group" and rank >= 2 and self.swizzle_group_size > 1:
            maj = self.swizzle_major_axis
            if self.swizzle_minor_axis is not None:
                min_ax = self.swizzle_minor_axis
            else:
                min_ax = (maj + 1) if (maj + 1) < rank else 0
            outer_axes = [i for i in range(rank) if i not in (maj, min_ax)]
            m_tiles = self.task_grid_shape[maj]
            n_tiles = self.task_grid_shape[min_ax]
            plane_size = m_tiles * n_tiles
            plane_id = base_id % plane_size
            outer_rem = base_id // plane_size

            g = min(self.swizzle_group_size, m_tiles)
            group_stride = g * n_tiles
            group_idx = plane_id // group_stride
            first_m = group_idx * g
            group_m = min(g, m_tiles - first_m)
            in_group = plane_id % group_stride
            coord_m = first_m + (in_group % group_m)
            coord_n = in_group // group_m

            coords = [0] * rank
            coords[maj] = coord_m
            coords[min_ax] = coord_n
            for ax_i in reversed(outer_axes):
                dim = self.task_grid_shape[ax_i]
                coords[ax_i] = outer_rem % dim
                outer_rem //= dim
            return tuple(coords), split_idx

        coords = [0] * rank
        rem = base_id
        for i in range(rank - 1, -1, -1):
            dim = self.task_grid_shape[i]
            coords[i] = rem % dim
            rem //= dim
        return tuple(coords), split_idx

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_axes": list(self.task_axes),
            "task_grid_shape": list(self.task_grid_shape),
            "tile_extents": list(self.tile_extents),
            "order": self.order,
            "swizzle_group_size": self.swizzle_group_size,
            "swizzle_major_axis": self.swizzle_major_axis,
            "split_axis": self.split_axis,
            "split_factor": self.split_factor,
            "swizzle_minor_axis": self.swizzle_minor_axis,
            "split_order": self.split_order,
            "active_domain_bounds": [[lo, hi] for lo, hi in self.active_domain_bounds],
            "segment_binding_ref": self.segment_binding_ref,
            "segment_lengths": [[ax_n, list(lens)] for ax_n, lens in self.segment_lengths],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskMapping":
        sa = data.get("split_axis")
        sma = data.get("swizzle_minor_axis")
        sbr = data.get("segment_binding_ref")
        raw_adb = data.get("active_domain_bounds", ())
        raw_sl = data.get("segment_lengths", ())
        return cls(
            task_axes=tuple(str(x) for x in data["task_axes"]),
            task_grid_shape=tuple(int(x) for x in data["task_grid_shape"]),
            tile_extents=tuple(int(x) for x in data["tile_extents"]),
            order=str(data.get("order", "lexicographic")),
            swizzle_group_size=int(data.get("swizzle_group_size", 1)),
            swizzle_major_axis=int(data.get("swizzle_major_axis", 0)),
            split_axis=str(sa) if sa is not None else None,
            split_factor=int(data.get("split_factor", 1)),
            swizzle_minor_axis=int(sma) if sma is not None else None,
            split_order=str(data.get("split_order", "split_inner")),
            active_domain_bounds=tuple((int(p[0]), int(p[1])) for p in raw_adb),
            segment_binding_ref=str(sbr) if sbr is not None else None,
            segment_lengths=_normalize_segment_lengths(raw_sl, "TaskMapping.segment_lengths"),
        )


def _freeze_nested_mapping(val: Any) -> Any:
    if isinstance(val, Mapping):
        return MappingProxyType({str(k): _freeze_nested_mapping(v) for k, v in val.items()})
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_nested_mapping(x) for x in val)
    return val


def _thaw_nested_mapping(val: Any) -> Any:
    if isinstance(val, Mapping):
        return {str(k): _thaw_nested_mapping(v) for k, v in val.items()}
    if isinstance(val, tuple):
        return [_thaw_nested_mapping(x) for x in val]
    if isinstance(val, list):
        return [_thaw_nested_mapping(x) for x in val]
    return val


def _hashable_nested_value(val: Any) -> Any:
    if isinstance(val, Mapping):
        return tuple(sorted((str(k), _hashable_nested_value(v)) for k, v in val.items()))
    if isinstance(val, (tuple, list)):
        return tuple(_hashable_nested_value(x) for x in val)
    return val


@dataclass(frozen=True)
class AccessRelation:
    """Affine / quasi-affine / stencil / grouped-axis tensor coordinate projection per CTA."""

    allocation_id: str
    tensor_shape: Tuple[int, ...]
    tensor_strides_bits: Tuple[int, ...]
    element_bits: int
    origin_bits: int = 0
    dim_axis_strides: Tuple[Tuple[Tuple[str, int], ...], ...] = ()
    dim_axis_divisors: Tuple[Tuple[Tuple[str, int], ...], ...] = ()
    dim_window_extents: Tuple[int, ...] = ()
    dim_loop_step: Tuple[int, ...] = ()
    access_class: str = "affine"
    allocation_version: int = 0
    index_sites: Tuple[Mapping[str, Any], ...] = ()
    wave_lane_mapping: Optional[Mapping[str, Any]] = None
    movement_contract: str = "direct_register"
    cache_domain_id: str = "l2:0"
    dim_distinct_counts: Tuple[int, ...] = ()
    cta_distinct_elements: Optional[int] = None
    storage_base: Optional[str] = None
    segment_lengths: Tuple[Tuple[str, Tuple[int, ...]], ...] = ()

    def __post_init__(self) -> None:
        if not self.allocation_id or not isinstance(self.allocation_id, str):
            raise ValueError("AccessRelation.allocation_id must be a non-empty string")
        if self.storage_base is None:
            object.__setattr__(self, "storage_base", self.allocation_id)
        elif not isinstance(self.storage_base, str) or not self.storage_base:
            raise ValueError("AccessRelation.storage_base must be None or a non-empty string")
        norm_shape = tuple(_check_nonneg_int(d, "AccessRelation.tensor_shape dim") for d in self.tensor_shape)
        norm_strides = tuple(_check_nonneg_int(s, "AccessRelation.tensor_strides_bits dim") for s in self.tensor_strides_bits)
        if len(norm_strides) != len(norm_shape):
            raise ValueError(
                f"AccessRelation.tensor_strides_bits rank ({len(norm_strides)}) != tensor_shape rank ({len(norm_shape)})"
            )
        object.__setattr__(self, "tensor_shape", norm_shape)
        object.__setattr__(self, "tensor_strides_bits", norm_strides)
        _check_pos_int(self.element_bits, "AccessRelation.element_bits")
        _check_signed_int(self.origin_bits, "AccessRelation.origin_bits")
        object.__setattr__(
            self,
            "segment_lengths",
            _normalize_segment_lengths(self.segment_lengths, "AccessRelation.segment_lengths"),
        )
        rank = len(norm_shape)

        def _norm_axis_pairs(raw: Sequence[Sequence[Tuple[str, int]]], label: str) -> Tuple[Tuple[Tuple[str, int], ...], ...]:
            if not raw:
                return tuple(() for _ in range(rank))
            if len(raw) != rank:
                raise ValueError(f"AccessRelation.{label} length ({len(raw)}) must match tensor rank ({rank})")
            out = []
            for d_entries in raw:
                d_out = []
                for ax_name, coeff in d_entries:
                    if not isinstance(ax_name, str) or not ax_name:
                        raise ValueError(f"AccessRelation.{label} axis name must be non-empty str")
                    if isinstance(coeff, bool) or not isinstance(coeff, int):
                        raise TypeError(f"AccessRelation.{label} coeff must be int")
                    d_out.append((ax_name, coeff))
                out.append(tuple(d_out))
            return tuple(out)

        object.__setattr__(self, "dim_axis_strides", _norm_axis_pairs(self.dim_axis_strides, "dim_axis_strides"))
        object.__setattr__(self, "dim_axis_divisors", _norm_axis_pairs(self.dim_axis_divisors, "dim_axis_divisors"))

        if not self.dim_window_extents:
            norm_win = tuple(1 if d > 0 else 0 for d in norm_shape)
        else:
            norm_win = tuple(_check_nonneg_int(w, "AccessRelation.dim_window_extents") for w in self.dim_window_extents)
            if len(norm_win) != rank:
                raise ValueError(f"AccessRelation.dim_window_extents rank ({len(norm_win)}) != tensor rank ({rank})")
        object.__setattr__(self, "dim_window_extents", norm_win)

        if not self.dim_loop_step:
            norm_step = tuple(0 for _ in range(rank))
        else:
            norm_step = tuple(_check_nonneg_int(s, "AccessRelation.dim_loop_step") for s in self.dim_loop_step)
            if len(norm_step) != rank:
                raise ValueError(f"AccessRelation.dim_loop_step rank ({len(norm_step)}) != tensor rank ({rank})")
        object.__setattr__(self, "dim_loop_step", norm_step)

        if self.access_class not in VALID_ACCESS_RELATION_CLASSES:
            raise ValueError(
                f"AccessRelation.access_class must be in {VALID_ACCESS_RELATION_CLASSES}, got {self.access_class!r}"
            )

        _check_nonneg_int(self.allocation_version, "AccessRelation.allocation_version")
        norm_sites: list[Mapping[str, Any]] = []
        for idx, site_entry in enumerate(self.index_sites):
            if not isinstance(site_entry, Mapping):
                raise TypeError(f"AccessRelation.index_sites[{idx}] must be a Mapping")
            norm_sites.append(_freeze_nested_mapping(site_entry))
        object.__setattr__(self, "index_sites", tuple(norm_sites))

        if self.wave_lane_mapping is not None:
            if not isinstance(self.wave_lane_mapping, Mapping):
                raise TypeError("AccessRelation.wave_lane_mapping must be a Mapping or None")
            object.__setattr__(self, "wave_lane_mapping", _freeze_nested_mapping(self.wave_lane_mapping))

        if self.movement_contract not in VALID_MOVEMENT_CONTRACTS:
            raise ValueError(
                f"AccessRelation.movement_contract must be in {VALID_MOVEMENT_CONTRACTS}, "
                f"got {self.movement_contract!r}"
            )
        if not self.cache_domain_id or not isinstance(self.cache_domain_id, str):
            raise ValueError("AccessRelation.cache_domain_id must be a non-empty string")

        if not self.dim_distinct_counts:
            norm_dist = norm_win
        else:
            norm_dist = tuple(
                _check_nonneg_int(c, "AccessRelation.dim_distinct_counts") for c in self.dim_distinct_counts
            )
            if len(norm_dist) != rank:
                raise ValueError(
                    f"AccessRelation.dim_distinct_counts rank ({len(norm_dist)}) != tensor rank ({rank})"
                )
        object.__setattr__(self, "dim_distinct_counts", norm_dist)

        if self.cta_distinct_elements is None:
            calc_dist = math.prod(norm_dist) if norm_dist else 1
            object.__setattr__(self, "cta_distinct_elements", calc_dist)
        else:
            _check_nonneg_int(self.cta_distinct_elements, "AccessRelation.cta_distinct_elements")

    def __hash__(self) -> int:
        return hash(
            (
                self.allocation_id,
                self.storage_base,
                self.tensor_shape,
                self.tensor_strides_bits,
                self.element_bits,
                self.origin_bits,
                self.dim_axis_strides,
                self.dim_axis_divisors,
                self.dim_window_extents,
                self.dim_loop_step,
                self.access_class,
                self.allocation_version,
                _hashable_nested_value(self.index_sites),
                _hashable_nested_value(self.wave_lane_mapping),
                self.movement_contract,
                self.cache_domain_id,
                self.dim_distinct_counts,
                self.cta_distinct_elements,
                self.segment_lengths,
            )
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allocation_id": self.allocation_id,
            "storage_base": self.storage_base,
            "tensor_shape": list(self.tensor_shape),
            "tensor_strides_bits": list(self.tensor_strides_bits),
            "element_bits": self.element_bits,
            "origin_bits": self.origin_bits,
            "dim_axis_strides": [[[a, c] for a, c in dim_e] for dim_e in self.dim_axis_strides],
            "dim_axis_divisors": [[[a, c] for a, c in dim_e] for dim_e in self.dim_axis_divisors],
            "dim_window_extents": list(self.dim_window_extents),
            "dim_loop_step": list(self.dim_loop_step),
            "access_class": self.access_class,
            "allocation_version": self.allocation_version,
            "index_sites": [_thaw_nested_mapping(s) for s in self.index_sites],
            "wave_lane_mapping": (
                _thaw_nested_mapping(self.wave_lane_mapping)
                if self.wave_lane_mapping is not None
                else None
            ),
            "movement_contract": self.movement_contract,
            "cache_domain_id": self.cache_domain_id,
            "dim_distinct_counts": list(self.dim_distinct_counts),
            "cta_distinct_elements": self.cta_distinct_elements,
            "segment_lengths": [[ax_n, list(lens)] for ax_n, lens in self.segment_lengths],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AccessRelation":
        raw_as = data.get("dim_axis_strides", ())
        raw_ad = data.get("dim_axis_divisors", ())
        raw_wlm = data.get("wave_lane_mapping")
        raw_cde = data.get("cta_distinct_elements")
        raw_sb = data.get("storage_base")
        raw_sl = data.get("segment_lengths", ())
        return cls(
            allocation_id=str(data["allocation_id"]),
            tensor_shape=tuple(int(x) for x in data["tensor_shape"]),
            tensor_strides_bits=tuple(int(x) for x in data["tensor_strides_bits"]),
            element_bits=int(data["element_bits"]),
            origin_bits=int(data.get("origin_bits", 0)),
            dim_axis_strides=tuple(tuple((str(a), int(c)) for a, c in dim_e) for dim_e in raw_as),
            dim_axis_divisors=tuple(tuple((str(a), int(c)) for a, c in dim_e) for dim_e in raw_ad),
            dim_window_extents=tuple(int(x) for x in data.get("dim_window_extents", ())),
            dim_loop_step=tuple(int(x) for x in data.get("dim_loop_step", ())),
            access_class=str(data.get("access_class", "affine")),
            allocation_version=int(data.get("allocation_version", 0)),
            index_sites=tuple(data.get("index_sites", ())),
            wave_lane_mapping=dict(raw_wlm) if isinstance(raw_wlm, Mapping) else None,
            movement_contract=str(data.get("movement_contract", "direct_register")),
            cache_domain_id=str(data.get("cache_domain_id", "l2:0")),
            dim_distinct_counts=tuple(int(x) for x in data.get("dim_distinct_counts", ())),
            cta_distinct_elements=int(raw_cde) if raw_cde is not None else None,
            storage_base=str(raw_sb) if raw_sb is not None else None,
            segment_lengths=_normalize_segment_lengths(raw_sl, "AccessRelation.segment_lengths"),
        )


@dataclass(frozen=True)
class GridPlan:
    """Grid launch geometry separating launched CTAs from productive CTAs and task order."""

    grid_shape: Tuple[int, int, int]
    threads_per_cta: int
    logical_task_shape: Tuple[int, ...]
    productive_ctas: int
    cta_index_mapping: str = "row_fastest"
    active_predicate_fraction: float = 1.0
    residency_limit: Optional[int] = None
    placement_assumption: str = "round_robin_cu"
    task_mapping: Optional[TaskMapping] = None

    def __post_init__(self) -> None:
        if isinstance(self.grid_shape, int) and not isinstance(self.grid_shape, bool):
            raw_gs = (self.grid_shape, 1, 1)
        else:
            tup_gs = tuple(self.grid_shape)
            if len(tup_gs) == 1:
                raw_gs = (tup_gs[0], 1, 1)
            elif len(tup_gs) == 2:
                raw_gs = (tup_gs[0], tup_gs[1], 1)
            elif len(tup_gs) == 3:
                raw_gs = (tup_gs[0], tup_gs[1], tup_gs[2])
            else:
                raise ValueError(f"GridPlan.grid_shape must have 1..3 dims, got {tup_gs}")
        norm_gs = tuple(_check_pos_int(d, "grid_shape dim") for d in raw_gs)
        object.__setattr__(self, "grid_shape", norm_gs)

        _check_pos_int(self.threads_per_cta, "GridPlan.threads_per_cta")

        norm_lts = tuple(_check_pos_int(d, "logical_task_shape dim") for d in self.logical_task_shape)
        if not norm_lts:
            raise ValueError("GridPlan.logical_task_shape must be non-empty")
        object.__setattr__(self, "logical_task_shape", norm_lts)

        prod = _check_nonneg_int(self.productive_ctas, "GridPlan.productive_ctas")
        launched = norm_gs[0] * norm_gs[1] * norm_gs[2]
        if prod > launched:
            raise ValueError(
                f"GridPlan.productive_ctas ({prod}) cannot exceed launched_ctas ({launched})"
            )

        if self.cta_index_mapping not in VALID_CTA_INDEX_MAPPINGS:
            raise ValueError(
                f"GridPlan.cta_index_mapping must be in {VALID_CTA_INDEX_MAPPINGS}, "
                f"got {self.cta_index_mapping!r}"
            )

        apf = _check_nonneg_finite(self.active_predicate_fraction, "GridPlan.active_predicate_fraction")
        if apf <= 0.0 or apf > 1.0:
            raise ValueError(f"GridPlan.active_predicate_fraction must be in (0, 1], got {apf}")
        object.__setattr__(self, "active_predicate_fraction", apf)

        if self.residency_limit is not None:
            _check_pos_int(self.residency_limit, "GridPlan.residency_limit")

        if self.placement_assumption not in VALID_PLACEMENT_ASSUMPTIONS:
            raise ValueError(
                f"GridPlan.placement_assumption must be in {VALID_PLACEMENT_ASSUMPTIONS}, "
                f"got {self.placement_assumption!r}"
            )
        if self.task_mapping is not None and not isinstance(self.task_mapping, TaskMapping):
            raise TypeError("GridPlan.task_mapping must be TaskMapping or None")

    @property
    def launched_ctas(self) -> int:
        return self.grid_shape[0] * self.grid_shape[1] * self.grid_shape[2]

    @property
    def idle_ctas(self) -> int:
        return self.launched_ctas - self.productive_ctas

    @property
    def logical_task_count(self) -> int:
        prod = 1
        for dim in self.logical_task_shape:
            prod *= dim
        return prod

    @property
    def mean_tasks_per_productive_cta(self) -> float:
        if self.productive_ctas == 0:
            return 0.0
        return self.logical_task_count / float(self.productive_ctas)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "grid_shape": list(self.grid_shape),
            "threads_per_cta": self.threads_per_cta,
            "logical_task_shape": list(self.logical_task_shape),
            "productive_ctas": self.productive_ctas,
            "launched_ctas": self.launched_ctas,
            "cta_index_mapping": self.cta_index_mapping,
            "active_predicate_fraction": self.active_predicate_fraction,
            "residency_limit": self.residency_limit,
            "placement_assumption": self.placement_assumption,
            "task_mapping": self.task_mapping.to_dict() if self.task_mapping is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GridPlan":
        rl = data.get("residency_limit")
        tm = data.get("task_mapping")
        return cls(
            grid_shape=tuple(int(x) for x in data["grid_shape"]),  # type: ignore[arg-type]
            threads_per_cta=int(data["threads_per_cta"]),
            logical_task_shape=tuple(int(x) for x in data["logical_task_shape"]),
            productive_ctas=int(data["productive_ctas"]),
            cta_index_mapping=str(data.get("cta_index_mapping", "row_fastest")),
            active_predicate_fraction=float(data.get("active_predicate_fraction", 1.0)),
            residency_limit=int(rl) if rl is not None else None,
            placement_assumption=str(data.get("placement_assumption", "round_robin_cu")),
            task_mapping=TaskMapping.from_dict(tm) if isinstance(tm, Mapping) else None,
        )


@dataclass(frozen=True)
class MemoryAccess:
    """Per-access address geometry, transaction pattern, and locality features."""

    access_id: str
    allocation_id: str
    direction: str
    element_bytes: int
    vector_bytes_per_lane: int
    lane_address_pattern: str
    active_lanes_per_wave: int
    row_pitch_bytes: int = 0
    cta_contiguous_span_bytes: int = 0
    wave_stride_bytes: int = 0
    cta_stride_bytes: int = 0
    unique_bytes: int = 0
    allocated_bytes: Optional[int] = None
    issued_bytes_per_cta: int = 0
    issued_byte_scope: str = "per_cta_per_iteration"
    buffer_id: str = ""
    access_role: str = "payload"
    independent_load_groups: int = 1
    dependency_group: str = ""
    cache_policy: str = "default"
    is_indirect: bool = False
    gather_unique_lines_per_wave: int = 1
    broadcast_factor: float = 1.0
    allocation_ownership: str = "unspecified"
    address_dependency_kind: str = "independent"
    lane_local_pattern: Optional[str] = None
    access_relation: Optional[AccessRelation] = None
    # Explicit packet schedule for a direct, contiguous lane read. The group
    # count is then intra-iteration issue width, not lookahead across iterations.
    load_packets_per_lane: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.access_id or not isinstance(self.access_id, str):
            raise ValueError("MemoryAccess.access_id must be a non-empty string")
        if not self.allocation_id or not isinstance(self.allocation_id, str):
            raise ValueError("MemoryAccess.allocation_id must be a non-empty string")
        if self.direction not in VALID_MEMORY_DIRECTIONS:
            raise ValueError(
                f"MemoryAccess.direction must be in {VALID_MEMORY_DIRECTIONS}, got {self.direction!r}"
            )
        _check_pos_int(self.element_bytes, "MemoryAccess.element_bytes")
        _check_pos_int(self.vector_bytes_per_lane, "MemoryAccess.vector_bytes_per_lane")
        if self.lane_address_pattern not in VALID_LANE_ADDRESS_PATTERNS:
            raise ValueError(
                f"MemoryAccess.lane_address_pattern must be in {VALID_LANE_ADDRESS_PATTERNS}, "
                f"got {self.lane_address_pattern!r}"
            )
        _check_nonneg_int(self.active_lanes_per_wave, "MemoryAccess.active_lanes_per_wave")
        for iname in (
            "row_pitch_bytes",
            "cta_contiguous_span_bytes",
            "wave_stride_bytes",
            "cta_stride_bytes",
            "unique_bytes",
            "issued_bytes_per_cta",
        ):
            _check_nonneg_int(getattr(self, iname), f"MemoryAccess.{iname}")
        if self.allocated_bytes is None:
            object.__setattr__(self, "allocated_bytes", self.unique_bytes)
        else:
            alloc_b = _check_nonneg_int(self.allocated_bytes, "MemoryAccess.allocated_bytes")
            if self.unique_bytes > alloc_b:
                raise ValueError(
                    f"MemoryAccess.unique_bytes ({self.unique_bytes}) cannot exceed "
                    f"allocated_bytes ({alloc_b}) for access_id={self.access_id!r}"
                )
        if self.issued_byte_scope not in VALID_ISSUED_BYTE_SCOPES:
            raise ValueError(
                f"MemoryAccess.issued_byte_scope must be in {VALID_ISSUED_BYTE_SCOPES}, "
                f"got {self.issued_byte_scope!r}"
            )
        if not isinstance(self.buffer_id, str):
            raise TypeError("MemoryAccess.buffer_id must be str")
        if self.access_role not in VALID_ACCESS_ROLES:
            raise ValueError(
                f"MemoryAccess.access_role must be in {VALID_ACCESS_ROLES}, got {self.access_role!r}"
            )
        _check_pos_int(self.independent_load_groups, "MemoryAccess.independent_load_groups")
        if self.load_packets_per_lane is not None:
            _check_pos_int(self.load_packets_per_lane, "MemoryAccess.load_packets_per_lane")
            if (self.independent_load_groups > self.load_packets_per_lane
                    or self.direction != "read" or self.is_indirect
                    or self.address_dependency_kind != "independent"
                    or self.lane_address_pattern != "contiguous"
                    or self.issued_byte_scope != "per_cta_per_iteration"):
                raise ValueError("invalid direct packet schedule")
        if not isinstance(self.dependency_group, str):
            raise TypeError("MemoryAccess.dependency_group must be str")
        if not self.cache_policy or not isinstance(self.cache_policy, str):
            raise ValueError("MemoryAccess.cache_policy must be a non-empty string")
        if not isinstance(self.is_indirect, bool):
            raise TypeError("MemoryAccess.is_indirect must be bool")
        _check_pos_int(self.gather_unique_lines_per_wave, "MemoryAccess.gather_unique_lines_per_wave")
        bf = _check_nonneg_finite(self.broadcast_factor, "MemoryAccess.broadcast_factor")
        if bf <= 0.0:
            raise ValueError(f"MemoryAccess.broadcast_factor must be > 0, got {bf}")
        object.__setattr__(self, "broadcast_factor", bf)
        if self.allocation_ownership not in VALID_ALLOCATION_OWNERSHIPS:
            raise ValueError(
                f"MemoryAccess.allocation_ownership must be in {VALID_ALLOCATION_OWNERSHIPS}, "
                f"got {self.allocation_ownership!r}"
            )
        if self.address_dependency_kind not in VALID_ADDRESS_DEPENDENCY_KINDS:
            raise ValueError(
                f"MemoryAccess.address_dependency_kind must be in {VALID_ADDRESS_DEPENDENCY_KINDS}, "
                f"got {self.address_dependency_kind!r}"
            )
        if self.lane_local_pattern is not None:
            if not isinstance(self.lane_local_pattern, str) or self.lane_local_pattern not in VALID_LANE_LOCAL_PATTERNS:
                raise ValueError(
                    f"MemoryAccess.lane_local_pattern must be None or in {VALID_LANE_LOCAL_PATTERNS}, "
                    f"got {self.lane_local_pattern!r}"
                )
        if self.access_relation is not None and not isinstance(self.access_relation, AccessRelation):
            raise TypeError("MemoryAccess.access_relation must be AccessRelation or None")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "access_id": self.access_id,
            "allocation_id": self.allocation_id,
            "direction": self.direction,
            "element_bytes": self.element_bytes,
            "vector_bytes_per_lane": self.vector_bytes_per_lane,
            "lane_address_pattern": self.lane_address_pattern,
            "active_lanes_per_wave": self.active_lanes_per_wave,
            "row_pitch_bytes": self.row_pitch_bytes,
            "cta_contiguous_span_bytes": self.cta_contiguous_span_bytes,
            "wave_stride_bytes": self.wave_stride_bytes,
            "cta_stride_bytes": self.cta_stride_bytes,
            "unique_bytes": self.unique_bytes,
            "allocated_bytes": self.allocated_bytes,
            "issued_bytes_per_cta": self.issued_bytes_per_cta,
            "issued_byte_scope": self.issued_byte_scope,
            "buffer_id": self.buffer_id,
            "access_role": self.access_role,
            "independent_load_groups": self.independent_load_groups,
            **({"load_packets_per_lane": self.load_packets_per_lane}
               if self.load_packets_per_lane is not None else {}),
            "dependency_group": self.dependency_group,
            "cache_policy": self.cache_policy,
            "is_indirect": self.is_indirect,
            "gather_unique_lines_per_wave": self.gather_unique_lines_per_wave,
            "broadcast_factor": self.broadcast_factor,
            "allocation_ownership": self.allocation_ownership,
            "address_dependency_kind": self.address_dependency_kind,
            "lane_local_pattern": self.lane_local_pattern,
            "access_relation": self.access_relation.to_dict() if self.access_relation is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MemoryAccess":
        raw_alloc = data.get("allocated_bytes")
        raw_llp = data.get("lane_local_pattern")
        raw_ar = data.get("access_relation")
        return cls(
            access_id=str(data["access_id"]),
            allocation_id=str(data["allocation_id"]),
            direction=str(data["direction"]),
            element_bytes=int(data["element_bytes"]),
            vector_bytes_per_lane=int(data["vector_bytes_per_lane"]),
            lane_address_pattern=str(data["lane_address_pattern"]),
            active_lanes_per_wave=int(data["active_lanes_per_wave"]),
            row_pitch_bytes=int(data.get("row_pitch_bytes", 0)),
            cta_contiguous_span_bytes=int(data.get("cta_contiguous_span_bytes", 0)),
            wave_stride_bytes=int(data.get("wave_stride_bytes", 0)),
            cta_stride_bytes=int(data.get("cta_stride_bytes", 0)),
            unique_bytes=int(data.get("unique_bytes", 0)),
            allocated_bytes=int(raw_alloc) if raw_alloc is not None else None,
            issued_bytes_per_cta=int(data.get("issued_bytes_per_cta", 0)),
            issued_byte_scope=str(data.get("issued_byte_scope", "per_cta_per_iteration")),
            buffer_id=str(data.get("buffer_id", "")),
            access_role=str(data.get("access_role", "payload")),
            independent_load_groups=int(data.get("independent_load_groups", 1)),
            load_packets_per_lane=data.get("load_packets_per_lane"),
            dependency_group=str(data.get("dependency_group", "")),
            cache_policy=str(data.get("cache_policy", "default")),
            is_indirect=bool(data.get("is_indirect", False)),
            gather_unique_lines_per_wave=int(data.get("gather_unique_lines_per_wave", 1)),
            broadcast_factor=float(data.get("broadcast_factor", 1.0)),
            allocation_ownership=str(data.get("allocation_ownership", "unspecified")),
            address_dependency_kind=str(data.get("address_dependency_kind", "independent")),
            lane_local_pattern=str(raw_llp) if raw_llp is not None else None,
            access_relation=AccessRelation.from_dict(raw_ar) if isinstance(raw_ar, Mapping) else None,
        )


@dataclass(frozen=True)
class InstructionGroup:
    """Compute instruction demand with explicit unit semantics and dependency depth."""

    group_id: str
    op_class: str
    count_per_wave: float
    unit_kind: str = "lane_step"
    dtype: str = "fp32"
    dependency_depth: int = 1
    active_waves_per_cta: Optional[int] = None
    resource_hint: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.group_id or not isinstance(self.group_id, str):
            raise ValueError("InstructionGroup.group_id must be a non-empty string")
        if not self.op_class or not isinstance(self.op_class, str):
            raise ValueError("InstructionGroup.op_class must be a non-empty string")
        object.__setattr__(
            self,
            "count_per_wave",
            _check_nonneg_finite(self.count_per_wave, "InstructionGroup.count_per_wave"),
        )
        if self.unit_kind not in VALID_INSTRUCTION_UNIT_KINDS:
            raise ValueError(
                f"InstructionGroup.unit_kind must be in {VALID_INSTRUCTION_UNIT_KINDS}, "
                f"got {self.unit_kind!r}"
            )
        norm_dt = self.dtype.strip().lower()
        _ = dtype_bitwidth(norm_dt)
        object.__setattr__(self, "dtype", norm_dt)
        _check_nonneg_int(self.dependency_depth, "InstructionGroup.dependency_depth")
        if self.active_waves_per_cta is not None:
            _check_nonneg_int(self.active_waves_per_cta, "InstructionGroup.active_waves_per_cta")
        if self.resource_hint is not None and not isinstance(self.resource_hint, str):
            raise TypeError("InstructionGroup.resource_hint must be str or None")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group_id": self.group_id,
            "op_class": self.op_class,
            "count_per_wave": self.count_per_wave,
            "unit_kind": self.unit_kind,
            "dtype": self.dtype,
            "dependency_depth": self.dependency_depth,
            "active_waves_per_cta": self.active_waves_per_cta,
            "resource_hint": self.resource_hint,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InstructionGroup":
        aw = data.get("active_waves_per_cta")
        return cls(
            group_id=str(data["group_id"]),
            op_class=str(data["op_class"]),
            count_per_wave=float(data["count_per_wave"]),
            unit_kind=str(data.get("unit_kind", "lane_step")),
            dtype=str(data.get("dtype", "fp32")),
            dependency_depth=int(data.get("dependency_depth", 1)),
            active_waves_per_cta=int(aw) if aw is not None else None,
            resource_hint=data.get("resource_hint"),
        )


@dataclass(frozen=True)
class DependencyEdge:
    """Intra-iteration or loop-carried dependency edge inside a LoopPhase."""

    src_id: str
    dst_id: str
    iter_distance: int = 0
    kind: str = "data"
    min_delay_ns: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.src_id or not isinstance(self.src_id, str):
            raise ValueError("DependencyEdge.src_id must be a non-empty string")
        if not self.dst_id or not isinstance(self.dst_id, str):
            raise ValueError("DependencyEdge.dst_id must be a non-empty string")
        _check_nonneg_int(self.iter_distance, "DependencyEdge.iter_distance")
        if self.kind not in VALID_DEPENDENCY_KINDS:
            raise ValueError(
                f"DependencyEdge.kind must be in {VALID_DEPENDENCY_KINDS}, got {self.kind!r}"
            )
        if self.min_delay_ns is not None:
            object.__setattr__(
                self,
                "min_delay_ns",
                _check_nonneg_finite(self.min_delay_ns, "DependencyEdge.min_delay_ns"),
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "src_id": self.src_id,
            "dst_id": self.dst_id,
            "iter_distance": self.iter_distance,
            "kind": self.kind,
            "min_delay_ns": self.min_delay_ns,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DependencyEdge":
        md = data.get("min_delay_ns")
        return cls(
            src_id=str(data["src_id"]),
            dst_id=str(data["dst_id"]),
            iter_distance=int(data.get("iter_distance", 0)),
            kind=str(data.get("kind", "data")),
            min_delay_ns=float(md) if md is not None else None,
        )


@dataclass(frozen=True)
class LoopPhase:
    """Repeated execution phase with explicit dependency DAG, sync, staging, and recomputation."""

    phase_id: str
    iterations: int
    instructions: Tuple[InstructionGroup, ...]
    memory_accesses: Tuple[MemoryAccess, ...]
    edges: Tuple[DependencyEdge, ...] = ()
    barriers_per_iter: int = 0
    barrier_waves: Optional[int] = None
    shuffles_per_iter: int = 0
    shuffle_instruction_count: int = 0
    shuffle_dependency_depth: int = 0
    shuffle_width: Optional[int] = None
    staging_mode: Optional[str] = None
    staging_depth: int = 1
    recomputation_multiplier: int = 1

    def __post_init__(self) -> None:
        if not self.phase_id or not isinstance(self.phase_id, str):
            raise ValueError("LoopPhase.phase_id must be a non-empty string")
        _check_nonneg_int(self.iterations, "LoopPhase.iterations")

        norm_insts = tuple(self.instructions)
        if not all(isinstance(i, InstructionGroup) for i in norm_insts):
            raise TypeError("LoopPhase.instructions must contain InstructionGroup instances")
        object.__setattr__(self, "instructions", norm_insts)

        norm_mems = tuple(self.memory_accesses)
        if not all(isinstance(m, MemoryAccess) for m in norm_mems):
            raise TypeError("LoopPhase.memory_accesses must contain MemoryAccess instances")
        object.__setattr__(self, "memory_accesses", norm_mems)

        norm_edges = tuple(self.edges)
        if not all(isinstance(e, DependencyEdge) for e in norm_edges):
            raise TypeError("LoopPhase.edges must contain DependencyEdge instances")
        object.__setattr__(self, "edges", norm_edges)

        _check_nonneg_int(self.barriers_per_iter, "LoopPhase.barriers_per_iter")
        if self.barrier_waves is not None:
            _check_pos_int(self.barrier_waves, "LoopPhase.barrier_waves")
        _check_nonneg_int(self.shuffles_per_iter, "LoopPhase.shuffles_per_iter")
        _check_nonneg_int(self.shuffle_instruction_count, "LoopPhase.shuffle_instruction_count")
        _check_nonneg_int(self.shuffle_dependency_depth, "LoopPhase.shuffle_dependency_depth")

        shfl_cnt = self.shuffle_instruction_count
        shfl_dep = self.shuffle_dependency_depth
        shfl_legacy = self.shuffles_per_iter
        if shfl_cnt == 0 and shfl_legacy > 0:
            shfl_cnt = shfl_legacy
            if shfl_dep == 0:
                shfl_dep = shfl_legacy
        elif shfl_legacy == 0 and shfl_cnt > 0:
            shfl_legacy = shfl_dep if shfl_dep > 0 else shfl_cnt

        if shfl_dep > shfl_cnt:
            raise ValueError(
                f"LoopPhase.shuffle_dependency_depth ({shfl_dep}) cannot exceed "
                f"shuffle_instruction_count ({shfl_cnt})"
            )
        object.__setattr__(self, "shuffle_instruction_count", shfl_cnt)
        object.__setattr__(self, "shuffle_dependency_depth", shfl_dep)
        object.__setattr__(self, "shuffles_per_iter", shfl_legacy)

        if self.shuffle_width is not None:
            _check_pos_int(self.shuffle_width, "LoopPhase.shuffle_width")
        if self.staging_mode is not None and self.staging_mode not in VALID_STAGING_MODES:
            raise ValueError(
                f"LoopPhase.staging_mode must be None or in {VALID_STAGING_MODES}, "
                f"got {self.staging_mode!r}"
            )
        _check_pos_int(self.staging_depth, "LoopPhase.staging_depth")
        _check_pos_int(self.recomputation_multiplier, "LoopPhase.recomputation_multiplier")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phase_id": self.phase_id,
            "iterations": self.iterations,
            "instructions": [i.to_dict() for i in self.instructions],
            "memory_accesses": [m.to_dict() for m in self.memory_accesses],
            "edges": [e.to_dict() for e in self.edges],
            "barriers_per_iter": self.barriers_per_iter,
            "barrier_waves": self.barrier_waves,
            "shuffles_per_iter": self.shuffles_per_iter,
            "shuffle_instruction_count": self.shuffle_instruction_count,
            "shuffle_dependency_depth": self.shuffle_dependency_depth,
            "shuffle_width": self.shuffle_width,
            "staging_mode": self.staging_mode,
            "staging_depth": self.staging_depth,
            "recomputation_multiplier": self.recomputation_multiplier,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LoopPhase":
        bw = data.get("barrier_waves")
        sw = data.get("shuffle_width")
        return cls(
            phase_id=str(data["phase_id"]),
            iterations=int(data["iterations"]),
            instructions=tuple(InstructionGroup.from_dict(i) for i in data.get("instructions", ())),
            memory_accesses=tuple(MemoryAccess.from_dict(m) for m in data.get("memory_accesses", ())),
            edges=tuple(DependencyEdge.from_dict(e) for e in data.get("edges", ())),
            barriers_per_iter=int(data.get("barriers_per_iter", 0)),
            barrier_waves=int(bw) if bw is not None else None,
            shuffles_per_iter=int(data.get("shuffles_per_iter", 0)),
            shuffle_instruction_count=int(data.get("shuffle_instruction_count", 0)),
            shuffle_dependency_depth=int(data.get("shuffle_dependency_depth", 0)),
            shuffle_width=int(sw) if sw is not None else None,
            staging_mode=data.get("staging_mode"),
            staging_depth=int(data.get("staging_depth", 1)),
            recomputation_multiplier=int(data.get("recomputation_multiplier", 1)),
        )


@dataclass(frozen=True)
class LiveValueEstimate:
    """Analytical register liveness and shared-memory footprint estimate for cardless residency."""

    accumulator_words: int
    fragment_words: int
    prefetch_words: int
    reduction_words: int
    index_words: int
    control_words: int
    scalar_words: int = 24
    shared_static_bytes: int = 0
    shared_dynamic_bytes: int = 0
    working_dtype: str = "fp32"
    unroll_factor: int = 1
    pipeline_depth: int = 1
    # Subset of fragment_words whose values must survive a phase boundary.
    # Keep this separate from transient operands even if both have equal sizes.
    retained_fragment_words: int = 0

    def __post_init__(self) -> None:
        for iname in (
            "accumulator_words",
            "fragment_words",
            "retained_fragment_words",
            "prefetch_words",
            "reduction_words",
            "index_words",
            "control_words",
            "scalar_words",
            "shared_static_bytes",
            "shared_dynamic_bytes",
        ):
            _check_nonneg_int(getattr(self, iname), f"LiveValueEstimate.{iname}")
        norm_dt = self.working_dtype.strip().lower()
        _ = dtype_bitwidth(norm_dt)
        object.__setattr__(self, "working_dtype", norm_dt)
        _check_pos_int(self.unroll_factor, "LiveValueEstimate.unroll_factor")
        _check_pos_int(self.pipeline_depth, "LiveValueEstimate.pipeline_depth")

    @property
    def total_vector_words(self) -> int:
        return (
            self.accumulator_words
            + self.fragment_words
            + self.prefetch_words
            + self.reduction_words
            + self.index_words
            + self.control_words
        )

    @property
    def total_shared_bytes(self) -> int:
        return self.shared_static_bytes + self.shared_dynamic_bytes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accumulator_words": self.accumulator_words,
            "fragment_words": self.fragment_words,
            "prefetch_words": self.prefetch_words,
            "reduction_words": self.reduction_words,
            "index_words": self.index_words,
            "control_words": self.control_words,
            "scalar_words": self.scalar_words,
            "shared_static_bytes": self.shared_static_bytes,
            "shared_dynamic_bytes": self.shared_dynamic_bytes,
            "working_dtype": self.working_dtype,
            "unroll_factor": self.unroll_factor,
            "pipeline_depth": self.pipeline_depth,
            **({"retained_fragment_words": self.retained_fragment_words}
               if self.retained_fragment_words else {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LiveValueEstimate":
        return cls(
            accumulator_words=int(data["accumulator_words"]),
            fragment_words=int(data["fragment_words"]),
            prefetch_words=int(data["prefetch_words"]),
            reduction_words=int(data["reduction_words"]),
            index_words=int(data["index_words"]),
            control_words=int(data["control_words"]),
            scalar_words=int(data.get("scalar_words", 24)),
            shared_static_bytes=int(data.get("shared_static_bytes", 0)),
            shared_dynamic_bytes=int(data.get("shared_dynamic_bytes", 0)),
            working_dtype=str(data.get("working_dtype", "fp32")),
            unroll_factor=int(data.get("unroll_factor", 1)),
            pipeline_depth=int(data.get("pipeline_depth", 1)),
            retained_fragment_words=data.get("retained_fragment_words", 0),
        )


@dataclass(frozen=True)
class KernelPlan:
    """Single GPU kernel launch schedule with prologue, loop, and epilogue phases."""

    kernel_id: str
    role: str
    grid: GridPlan
    live_values: LiveValueEstimate
    prologue_phases: Tuple[LoopPhase, ...] = ()
    loop_phases: Tuple[LoopPhase, ...] = ()
    epilogue_phases: Tuple[LoopPhase, ...] = ()
    scratch_read_bytes: int = 0
    scratch_write_bytes: int = 0
    execution_provenance: str = "declaration_only"
    produced_tensors: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.kernel_id or not isinstance(self.kernel_id, str):
            raise ValueError("KernelPlan.kernel_id must be a non-empty string")
        if self.role not in VALID_KERNEL_ROLES:
            raise ValueError(f"KernelPlan.role must be in {VALID_KERNEL_ROLES}, got {self.role!r}")
        if not isinstance(self.grid, GridPlan):
            raise TypeError("KernelPlan.grid must be a GridPlan")
        if not isinstance(self.live_values, LiveValueEstimate):
            raise TypeError("KernelPlan.live_values must be a LiveValueEstimate")

        for pname in ("prologue_phases", "loop_phases", "epilogue_phases"):
            norm_p = tuple(getattr(self, pname))
            if not all(isinstance(p, LoopPhase) for p in norm_p):
                raise TypeError(f"KernelPlan.{pname} must contain LoopPhase instances")
            object.__setattr__(self, pname, norm_p)

        _check_nonneg_int(self.scratch_read_bytes, "KernelPlan.scratch_read_bytes")
        _check_nonneg_int(self.scratch_write_bytes, "KernelPlan.scratch_write_bytes")
        if self.execution_provenance not in VALID_EXECUTION_PROVENANCES:
            raise ValueError(
                f"KernelPlan.execution_provenance must be in {VALID_EXECUTION_PROVENANCES}, "
                f"got {self.execution_provenance!r}"
            )
        norm_prod = tuple(str(t) for t in self.produced_tensors)
        if any(not t for t in norm_prod):
            raise ValueError("KernelPlan.produced_tensors entries must be non-empty strings")
        object.__setattr__(self, "produced_tensors", norm_prod)

    @property
    def all_phases(self) -> Tuple[LoopPhase, ...]:
        return self.prologue_phases + self.loop_phases + self.epilogue_phases

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kernel_id": self.kernel_id,
            "role": self.role,
            "grid": self.grid.to_dict(),
            "live_values": self.live_values.to_dict(),
            "prologue_phases": [p.to_dict() for p in self.prologue_phases],
            "loop_phases": [p.to_dict() for p in self.loop_phases],
            "epilogue_phases": [p.to_dict() for p in self.epilogue_phases],
            "scratch_read_bytes": self.scratch_read_bytes,
            "scratch_write_bytes": self.scratch_write_bytes,
            "execution_provenance": self.execution_provenance,
            "produced_tensors": list(self.produced_tensors),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "KernelPlan":
        return cls(
            kernel_id=str(data["kernel_id"]),
            role=str(data["role"]),
            grid=GridPlan.from_dict(data["grid"]),
            live_values=LiveValueEstimate.from_dict(data["live_values"]),
            prologue_phases=tuple(LoopPhase.from_dict(p) for p in data.get("prologue_phases", ())),
            loop_phases=tuple(LoopPhase.from_dict(p) for p in data.get("loop_phases", ())),
            epilogue_phases=tuple(LoopPhase.from_dict(p) for p in data.get("epilogue_phases", ())),
            scratch_read_bytes=int(data.get("scratch_read_bytes", 0)),
            scratch_write_bytes=int(data.get("scratch_write_bytes", 0)),
            execution_provenance=str(data.get("execution_provenance", "declaration_only")),
            produced_tensors=tuple(str(t) for t in data.get("produced_tensors", ())),
        )


@dataclass(frozen=True)
class ReductionAssociationContract:
    """Explicit reduction association permissions across all physical combination levels."""

    intra_lane_ordered: bool = True
    inter_lane_shuffle_tree: bool = False
    cross_wave_tree: bool = False
    cross_cta_split: bool = False
    cross_kernel_merge: bool = False

    def __post_init__(self) -> None:
        for bname in (
            "intra_lane_ordered",
            "inter_lane_shuffle_tree",
            "cross_wave_tree",
            "cross_cta_split",
            "cross_kernel_merge",
        ):
            if not isinstance(getattr(self, bname), bool):
                raise TypeError(f"ReductionAssociationContract.{bname} must be bool")

    @classmethod
    def fixed_order(cls) -> "ReductionAssociationContract":
        return cls(
            intra_lane_ordered=True,
            inter_lane_shuffle_tree=False,
            cross_wave_tree=False,
            cross_cta_split=False,
            cross_kernel_merge=False,
        )

    @classmethod
    def permutable(cls, *, allow_split: bool = True) -> "ReductionAssociationContract":
        sp = bool(allow_split)
        return cls(
            intra_lane_ordered=False,
            inter_lane_shuffle_tree=True,
            cross_wave_tree=True,
            cross_cta_split=sp,
            cross_kernel_merge=sp,
        )

    @property
    def permits_any_reassociation(self) -> bool:
        return (
            (not self.intra_lane_ordered)
            or self.inter_lane_shuffle_tree
            or self.cross_wave_tree
            or self.cross_cta_split
            or self.cross_kernel_merge
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intra_lane_ordered": self.intra_lane_ordered,
            "inter_lane_shuffle_tree": self.inter_lane_shuffle_tree,
            "cross_wave_tree": self.cross_wave_tree,
            "cross_cta_split": self.cross_cta_split,
            "cross_kernel_merge": self.cross_kernel_merge,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReductionAssociationContract":
        return cls(
            intra_lane_ordered=bool(data.get("intra_lane_ordered", True)),
            inter_lane_shuffle_tree=bool(data.get("inter_lane_shuffle_tree", False)),
            cross_wave_tree=bool(data.get("cross_wave_tree", False)),
            cross_cta_split=bool(data.get("cross_cta_split", False)),
            cross_kernel_merge=bool(data.get("cross_kernel_merge", False)),
        )


@dataclass(frozen=True)
class RealizationObligation:
    """Auditable semantic-to-physical realization coverage certificate for one statement/site."""

    semantic_site_id: str
    statement_index: int
    result_name: str
    required_domain_points: int
    required_reduction_points: int
    input_tensor_names: Tuple[str, ...]
    physical_kernel_ids: Tuple[str, ...]
    physical_phase_ids: Tuple[str, ...]
    expected_combine_op: Optional[str] = None
    expected_min_compute_ops: float = 0.0
    transformation_certificate_ids: Tuple[str, ...] = ()
    reduction_association: Optional[ReductionAssociationContract] = None

    def __post_init__(self) -> None:
        if not self.semantic_site_id or not isinstance(self.semantic_site_id, str):
            raise ValueError("RealizationObligation.semantic_site_id must be a non-empty string")
        _check_nonneg_int(self.statement_index, "RealizationObligation.statement_index")
        if not self.result_name or not isinstance(self.result_name, str):
            raise ValueError("RealizationObligation.result_name must be a non-empty string")
        _check_nonneg_int(self.required_domain_points, "RealizationObligation.required_domain_points")
        _check_nonneg_int(self.required_reduction_points, "RealizationObligation.required_reduction_points")

        norm_inputs = tuple(str(x) for x in self.input_tensor_names)
        if any(not x for x in norm_inputs):
            raise ValueError("RealizationObligation.input_tensor_names entries must be non-empty strings")
        object.__setattr__(self, "input_tensor_names", norm_inputs)

        norm_kids = tuple(str(x) for x in self.physical_kernel_ids)
        if any(not x for x in norm_kids):
            raise ValueError("RealizationObligation.physical_kernel_ids entries must be non-empty strings")
        object.__setattr__(self, "physical_kernel_ids", norm_kids)

        norm_pids = tuple(str(x) for x in self.physical_phase_ids)
        if any(not x for x in norm_pids):
            raise ValueError("RealizationObligation.physical_phase_ids entries must be non-empty strings")
        object.__setattr__(self, "physical_phase_ids", norm_pids)

        if self.expected_combine_op is not None and (
            not isinstance(self.expected_combine_op, str) or not self.expected_combine_op
        ):
            raise ValueError("RealizationObligation.expected_combine_op must be None or a non-empty string")

        object.__setattr__(
            self,
            "expected_min_compute_ops",
            _check_nonneg_finite(
                self.expected_min_compute_ops,
                "RealizationObligation.expected_min_compute_ops",
            ),
        )
        norm_certs = tuple(str(x) for x in self.transformation_certificate_ids)
        if any(not x for x in norm_certs):
            raise ValueError(
                "RealizationObligation.transformation_certificate_ids entries must be non-empty strings"
            )
        object.__setattr__(self, "transformation_certificate_ids", norm_certs)
        if self.reduction_association is not None and not isinstance(
            self.reduction_association, ReductionAssociationContract
        ):
            raise TypeError(
                "RealizationObligation.reduction_association must be ReductionAssociationContract or None"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "semantic_site_id": self.semantic_site_id,
            "statement_index": self.statement_index,
            "result_name": self.result_name,
            "required_domain_points": self.required_domain_points,
            "required_reduction_points": self.required_reduction_points,
            "input_tensor_names": list(self.input_tensor_names),
            "physical_kernel_ids": list(self.physical_kernel_ids),
            "physical_phase_ids": list(self.physical_phase_ids),
            "expected_combine_op": self.expected_combine_op,
            "expected_min_compute_ops": self.expected_min_compute_ops,
            "transformation_certificate_ids": list(self.transformation_certificate_ids),
            "reduction_association": (
                self.reduction_association.to_dict()
                if self.reduction_association is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RealizationObligation":
        eco = data.get("expected_combine_op")
        raw_ra = data.get("reduction_association")
        return cls(
            semantic_site_id=str(data["semantic_site_id"]),
            statement_index=int(data["statement_index"]),
            result_name=str(data["result_name"]),
            required_domain_points=int(data["required_domain_points"]),
            required_reduction_points=int(data["required_reduction_points"]),
            input_tensor_names=tuple(str(x) for x in data.get("input_tensor_names", ())),
            physical_kernel_ids=tuple(str(x) for x in data.get("physical_kernel_ids", ())),
            physical_phase_ids=tuple(str(x) for x in data.get("physical_phase_ids", ())),
            expected_combine_op=str(eco) if eco is not None else None,
            expected_min_compute_ops=float(data.get("expected_min_compute_ops", 0.0)),
            transformation_certificate_ids=tuple(
                str(x) for x in data.get("transformation_certificate_ids", ())
            ),
            reduction_association=(
                ReductionAssociationContract.from_dict(raw_ra)
                if isinstance(raw_ra, Mapping)
                else None
            ),
        )


@dataclass(frozen=True)
class ProgramPlan:
    """Complete single-kernel or multi-kernel execution plan for one semantic operator."""

    plan_id: str
    operator_id: str
    strategy_family: str
    kernels: Tuple[KernelPlan, ...]
    description: str = ""
    metadata: Optional[Dict[str, Any]] = None
    temporary_allocations: Tuple[TemporaryAllocation, ...] = ()
    output_producer_events: Tuple[Tuple[str, str, str], ...] = ()
    realization_obligations: Tuple[RealizationObligation, ...] = ()

    def __post_init__(self) -> None:
        if not self.plan_id or not isinstance(self.plan_id, str):
            raise ValueError("ProgramPlan.plan_id must be a non-empty string")
        if not self.operator_id or not isinstance(self.operator_id, str):
            raise ValueError("ProgramPlan.operator_id must be a non-empty string")
        if not self.strategy_family or not isinstance(self.strategy_family, str):
            raise ValueError("ProgramPlan.strategy_family must be a non-empty string")

        norm_kernels = tuple(self.kernels)
        if not norm_kernels or not all(isinstance(k, KernelPlan) for k in norm_kernels):
            raise ValueError("ProgramPlan.kernels must be a non-empty sequence of KernelPlan")
        object.__setattr__(self, "kernels", norm_kernels)

        if not isinstance(self.description, str):
            raise TypeError("ProgramPlan.description must be str")
        if self.metadata is not None:
            if not isinstance(self.metadata, Mapping):
                raise TypeError("ProgramPlan.metadata must be a mapping or None")
            object.__setattr__(self, "metadata", dict(self.metadata))
        norm_temps = tuple(self.temporary_allocations)
        if not all(isinstance(a, TemporaryAllocation) for a in norm_temps):
            raise TypeError("ProgramPlan.temporary_allocations must contain TemporaryAllocation instances")
        object.__setattr__(self, "temporary_allocations", norm_temps)
        norm_ope: list[Tuple[str, str, str]] = []
        for entry in self.output_producer_events:
            if not isinstance(entry, (tuple, list)) or len(entry) != 3:
                raise ValueError("ProgramPlan.output_producer_events entries must be (tensor_name, kernel_id, phase_id)")
            t_name, k_id, p_id = str(entry[0]), str(entry[1]), str(entry[2])
            if not t_name or not k_id or not p_id:
                raise ValueError("ProgramPlan.output_producer_events fields must be non-empty strings")
            norm_ope.append((t_name, k_id, p_id))
        object.__setattr__(self, "output_producer_events", tuple(norm_ope))

        norm_obls = tuple(self.realization_obligations)
        if not all(isinstance(o, RealizationObligation) for o in norm_obls):
            raise TypeError("ProgramPlan.realization_obligations must contain RealizationObligation instances")
        object.__setattr__(self, "realization_obligations", norm_obls)

    @property
    def num_kernels(self) -> int:
        return len(self.kernels)

    @property
    def total_launched_ctas(self) -> int:
        return sum(k.grid.launched_ctas for k in self.kernels)

    @property
    def total_productive_ctas(self) -> int:
        return sum(k.grid.productive_ctas for k in self.kernels)

    @property
    def total_scratch_read_bytes(self) -> int:
        return sum(k.scratch_read_bytes for k in self.kernels)

    @property
    def total_scratch_write_bytes(self) -> int:
        return sum(k.scratch_write_bytes for k in self.kernels)

    @property
    def declared_scratch_allocated_bytes(self) -> int:
        alloc_by_id: Dict[str, int] = {}
        for k in self.kernels:
            for ph in k.all_phases:
                for acc in ph.memory_accesses:
                    if acc.direction in {"shared_read", "shared_write"}:
                        continue
                    is_scratch_alloc = (
                        acc.allocation_ownership == "scratch"
                        or (
                            acc.allocation_ownership == "unspecified"
                            and acc.access_role == "scratch"
                        )
                    )
                    if is_scratch_alloc:
                        alloc_by_id[acc.allocation_id] = max(
                            alloc_by_id.get(acc.allocation_id, 0),
                            int(acc.allocated_bytes or 0),
                        )
        return sum(alloc_by_id.values())

    @property
    def execution_provenance(self) -> str:
        if any(k.execution_provenance == "source_conditioned" for k in self.kernels):
            return "source_conditioned"
        return "declaration_only"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "operator_id": self.operator_id,
            "strategy_family": self.strategy_family,
            "kernels": [k.to_dict() for k in self.kernels],
            "description": self.description,
            "metadata": dict(self.metadata) if self.metadata is not None else None,
            "temporary_allocations": [a.to_dict() for a in self.temporary_allocations],
            "output_producer_events": [list(e) for e in self.output_producer_events],
            "realization_obligations": [o.to_dict() for o in self.realization_obligations],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProgramPlan":
        md = data.get("metadata")
        return cls(
            plan_id=str(data["plan_id"]),
            operator_id=str(data["operator_id"]),
            strategy_family=str(data["strategy_family"]),
            kernels=tuple(KernelPlan.from_dict(k) for k in data["kernels"]),
            description=str(data.get("description", "")),
            metadata=dict(md) if md is not None else None,
            temporary_allocations=tuple(
                TemporaryAllocation.from_dict(a) for a in data.get("temporary_allocations", ())
            ),
            output_producer_events=tuple(
                (str(e[0]), str(e[1]), str(e[2])) for e in data.get("output_producer_events", ())
            ),
            realization_obligations=tuple(
                RealizationObligation.from_dict(o)
                for o in data.get("realization_obligations", ())
            ),
        )
