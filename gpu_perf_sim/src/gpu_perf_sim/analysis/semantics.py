"""Target-independent algebraic semantic analyzer for WorkloadSpec."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
import itertools
import math
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from gpu_perf_sim.analysis.distributed import (
    CollectiveAnalysis,
    OwnershipMismatch,
    analyze_collective,
    analyze_ownership_mismatches,
)
from gpu_perf_sim.spec import (
    AddIndex,
    AffinePredicate,
    Axis,
    AxisDecl,
    AxisRef,
    Binary,
    BitExtract,
    Collective,
    ConstInt,
    ConstVal,
    Domain,
    DType,
    Expr,
    FloorDivIndex,
    Fold,
    Guard,
    IndexExpr,
    IndexToValue,
    IndirectIndex,
    LetBinding,
    LinearIndex,
    Load,
    ModIndex,
    MulIndex,
    NumericalContract,
    Prev,
    Scan,
    SegmentedAxis,
    SignExtend,
    StateAt,
    StateSlot,
    Statement,
    StoreOutput,
    TensorView,
    Unary,
    Update,
    ValueToIndex,
    Var,
    WorkloadBinding,
    WorkloadSpec,
    canonicalize_index,
    coerce_scalar,
    free_axes_ordered,
    index_referenced_axes,
    walk_ast_scoped,
)

IndexClass = Literal[
    "affine",
    "piecewise_quasi_affine",
    "value_dependent_bounded",
    "general_value_dependent",
]
CardinalityProof = Literal["exact", "bounded", "unknown"]

_INDEX_CLASS_RANK: Dict[IndexClass, int] = {
    "affine": 0,
    "piecewise_quasi_affine": 1,
    "value_dependent_bounded": 2,
    "general_value_dependent": 3,
}


def _join_index_classes(classes: Sequence[IndexClass]) -> IndexClass:
    best: IndexClass = "affine"
    best_r = 0
    for c in classes:
        r = _INDEX_CLASS_RANK[c]
        if r > best_r:
            best = c
            best_r = r
    return best


@dataclass(frozen=True)
class Cardinality:
    """Proof-carrying distinct-element or active-point cardinality descriptor."""

    lower_bound: int
    upper_bound: int
    estimate: float
    proof: CardinalityProof

    def __post_init__(self) -> None:
        if self.lower_bound < 0 or self.upper_bound < self.lower_bound:
            raise ValueError(
                f"Invalid Cardinality bounds [{self.lower_bound}, {self.upper_bound}]"
            )
        if not (float(self.lower_bound) - 1e-9 <= self.estimate <= float(self.upper_bound) + 1e-9):
            raise ValueError(
                f"Cardinality estimate {self.estimate} outside [{self.lower_bound}, {self.upper_bound}]"
            )

    @classmethod
    def exact(cls, count: int) -> Cardinality:
        return cls(lower_bound=count, upper_bound=count, estimate=float(count), proof="exact")


@dataclass(frozen=True)
class DomainStats:
    """Iteration-domain cardinality and per-slice work distribution."""

    axes: Tuple[str, ...]
    total_points: int
    active_points: int
    active_fraction: float
    min_slice_work: int
    mean_slice_work: float
    max_slice_work: int
    skew_ratio: float
    cardinality: Cardinality
    has_segmented_axes: bool = False


@dataclass(frozen=True)
class AccessInfo:
    """Target-independent physical and algebraic metadata for a tensor access site."""

    tensor_name: str
    role: str
    referenced_axes: Tuple[str, ...]
    reuse_axes: Tuple[str, ...]
    dim_axis_map: Tuple[Optional[str], ...]
    index_class: IndexClass
    has_indirect: bool
    indirect_depth: int
    has_stencil: bool
    grouped_divisors: Tuple[int, ...]
    is_bit_decoded: bool
    contiguous_axis: Optional[str]
    min_axis_stride_bits: Optional[int]
    alignment_bits: int
    cardinality: Cardinality
    distinct_elements: int
    total_access_points: int
    elem_dtype: DType
    is_compulsory: bool = True
    compulsory_bit_intervals: Tuple[Tuple[int, int], ...] = ()
    bounding_bit_span: Optional[Tuple[int, int]] = None
    compulsory_bit_progression: Optional[Tuple[int, int, int, int]] = None


@dataclass(frozen=True)
class ContractionInfo:
    """Target-independent algebraic bilinear sum-over-product contraction descriptor."""

    stmt_index: int
    target_name: str
    algebraic_class: Literal["bilinear_reduction"]
    batch_axes: Tuple[str, ...]
    m_axes: Tuple[str, ...]
    n_axes: Tuple[str, ...]
    k_axes: Tuple[str, ...]
    lhs_tensor_or_var: Optional[str]
    rhs_tensor_or_var: Optional[str]
    lhs_refs: Tuple[str, ...]
    rhs_refs: Tuple[str, ...]
    lhs_access_class: IndexClass
    rhs_access_class: IndexClass
    operand_access_class: IndexClass
    has_bit_decoded_operand: bool
    has_indirect_operand: bool
    has_segmented_domain: bool
    segmented_axes: Tuple[str, ...]
    mul_dtype: DType
    acc_dtype: DType
    m_extent: int
    n_extent: int
    k_extent: int
    batch_extent: int
    active_macs: Cardinality
    active_flops: float
    reassociation_permitted: bool
    shared_k_axes: Tuple[str, ...] = ()
    extra_lhs_reduction_axes: Tuple[str, ...] = ()
    extra_rhs_reduction_axes: Tuple[str, ...] = ()
    all_reduction_axes: Tuple[str, ...] = ()
    decoded_operand_distinct_elements: Tuple[Tuple[str, int], ...] = ()
    hoisted_decode_op_counts: Mapping[str, int] = field(default_factory=dict)
    unhoisted_operand_op_counts: Mapping[str, float] = field(default_factory=dict)
    hoisted_conversion_op_counts: Mapping[Tuple[str, str], int] = field(default_factory=dict)
    hoisted_vector_fp_flops_by_dtype: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ReductionInfo:
    """Target-independent Fold reduction or prefix fold descriptor."""

    stmt_index: int
    target_name: str
    parallel_axes: Tuple[str, ...]
    reduction_axes: Tuple[str, ...]
    combine: str
    order: str
    emit: str
    parallel_volume: int
    reduction_volume: int
    active_points: int
    is_contraction: bool
    has_segmented_domain: bool = False


@dataclass(frozen=True)
class ScanInfo:
    """Target-independent algebraic analysis of a tensor-slot state-transition Scan."""

    stmt_index: int
    target_name: str
    scan_axis: str
    outer_axes: Tuple[str, ...]
    slot_names: Tuple[str, ...]
    slot_ranks: Tuple[int, ...]
    slot_dtypes: Tuple[DType, ...]
    slot_dependence_graph: Dict[str, Tuple[str, ...]]
    slot_is_affine: Dict[str, bool]
    is_affine_in_prev_state: bool
    has_low_rank_update: bool
    slot_update_ranks: Dict[str, Optional[int]]
    max_update_rank: Optional[int]
    emit: str
    order: str
    reassociation_permitted: bool
    has_segmented_axis: bool
    active_steps: Cardinality


@dataclass(frozen=True)
class OnlineMonoidChain:
    """Detected normalized sufficient-statistics online reduction chain and legality."""

    reduction_axis: str
    max_binding: str
    sum_exp_binding: str
    exp_binding: Optional[str]
    payload_stmt_indices: Tuple[int, ...]
    consumer_stmt_indices: Tuple[int, ...]
    domain_matched: bool
    mask_matched: bool
    empty_domain_safe: bool
    numerically_legal: bool
    rejection_reason: Optional[str]


@dataclass(frozen=True)
class UpdateInfo:
    """Scatter/accumulate update collision and visibility properties."""

    stmt_index: int
    target_tensor: str
    combine: str
    domain_points: int
    collision_free: bool
    require_atomic_visibility: bool
    dtype: DType
    contiguous_width_elems: int
    index_class: IndexClass


@dataclass(frozen=True)
class StatementAnalysis:
    """Complete per-statement target-independent semantic, access, and dependence summary."""

    stmt_index: int
    stmt_kind: str
    domain_stats: DomainStats
    accesses: Tuple[AccessInfo, ...]
    contractions: Tuple[ContractionInfo, ...]
    reductions: Tuple[ReductionInfo, ...]
    scans: Tuple[ScanInfo, ...]
    updates: Tuple[UpdateInfo, ...]
    logical_op_counts: Dict[str, float]
    intra_iter_dep_depth: int
    serial_loop_steps: int
    reads_vars: Tuple[str, ...]
    writes_var: Optional[str]
    reads_bases: Tuple[str, ...]
    writes_bases: Tuple[str, ...]
    is_collective: bool
    collective_info: Optional[CollectiveAnalysis] = None


@dataclass(frozen=True)
class DependenceInfo:
    """Automatically inferred statement-to-statement data dependence graph."""

    edges: Tuple[Tuple[int, int], ...]
    independent_groups: Tuple[Tuple[int, ...], ...]
    parallel_chunk_axes: Dict[Tuple[int, int], Tuple[str, ...]]


@dataclass(frozen=True)
class AnalyzedWorkload:
    """Target-independent analyzed workload ready for hardware lowering and strategy synthesis."""

    spec: WorkloadSpec
    binding: Optional[WorkloadBinding]
    axis_map: Dict[str, AxisDecl]
    tensor_map: Dict[str, TensorView]
    statements: Tuple[StatementAnalysis, ...]
    contractions: Tuple[ContractionInfo, ...]
    reductions: Tuple[ReductionInfo, ...]
    scans: Tuple[ScanInfo, ...]
    online_chains: Tuple[OnlineMonoidChain, ...]
    updates: Tuple[UpdateInfo, ...]
    collectives: Tuple[CollectiveAnalysis, ...]
    ownership_mismatches: Tuple[OwnershipMismatch, ...]
    dependencies: DependenceInfo
    compulsory_read_bits: int
    compulsory_write_bits: int
    compulsory_read_bytes: float
    compulsory_write_bytes: float
    total_logical_op_counts: Dict[str, float]
    compulsory_read_exact: bool = True
    compulsory_read_upper_bits: Optional[int] = None
    compulsory_conversion_op_counts: Mapping[Tuple[str, str], int] = field(default_factory=dict)
    compulsory_vector_fp_flops_by_dtype: Mapping[str, int] = field(default_factory=dict)

    @property
    def legal_online_chains(self) -> Tuple[OnlineMonoidChain, ...]:
        """Return only online monoid chains that passed domain, mask, and numerical checks."""
        return tuple(c for c in self.online_chains if c.numerically_legal)

    def canonical_structure(self) -> Tuple[object, ...]:
        """Return alpha-renaming-invariant canonical structural representation."""
        ax_canon: Dict[str, str] = {}
        for pos, a in enumerate(self.spec.all_axes()):
            ax_canon[a.name] = f"ax#{pos}"

        slot_canon_by_stmt: Dict[int, Dict[str, str]] = {}
        var_canon: Dict[str, str] = {}
        let_counter = 0
        for s_idx, stmt in enumerate(self.spec.body):
            if isinstance(stmt, LetBinding):
                var_canon[stmt.name] = f"let#{let_counter}"
                let_counter += 1
                if isinstance(stmt.expr, Scan):
                    smap: Dict[str, str] = {}
                    for sp, sl in enumerate(stmt.expr.slots):
                        smap[sl.name] = f"slot#{s_idx}.{sp}"
                        for sap, sa in enumerate(sl.axes):
                            ax_canon[sa.name] = f"slot_ax#{s_idx}.{sp}.{sap}"
                    slot_canon_by_stmt[s_idx] = smap

        tv_canon: Dict[str, str] = {}
        base_canon: Dict[str, str] = {}
        for pos, tv in enumerate(self.spec.tensors):
            tv_canon[tv.name] = f"tv#{pos}"
            b = tv.base or tv.name
            if b not in base_canon:
                base_canon[b] = f"base#{len(base_canon)}"

        mesh_canon: Dict[str, str] = {
            m_name: f"mesh#{pos}" for pos, (m_name, _) in enumerate(self.spec.mesh.axes)
        }

        def _c_ax(name: Optional[str]) -> Optional[str]:
            if name is None:
                return None
            return ax_canon.get(name, name)

        def _c_ref(name: Optional[str]) -> Optional[str]:
            if name is None:
                return None
            if name in tv_canon:
                return tv_canon[name]
            if name in var_canon:
                return var_canon[name]
            return name

        canon_stmts = []
        for sa in self.statements:
            ds = sa.domain_stats
            c_ds = (
                tuple(_c_ax(a) for a in ds.axes),
                ds.total_points,
                ds.active_points,
                round(ds.active_fraction, 12),
                ds.min_slice_work,
                round(ds.mean_slice_work, 12),
                ds.max_slice_work,
                round(ds.skew_ratio, 12),
                ds.cardinality,
                ds.has_segmented_axes,
            )
            c_acc = tuple(
                (
                    _c_ref(acc.tensor_name),
                    acc.role,
                    tuple(_c_ax(a) for a in acc.referenced_axes),
                    tuple(_c_ax(a) for a in acc.reuse_axes),
                    tuple(_c_ax(a) for a in acc.dim_axis_map),
                    acc.index_class,
                    acc.has_indirect,
                    acc.indirect_depth,
                    acc.has_stencil,
                    acc.grouped_divisors,
                    acc.is_bit_decoded,
                    _c_ax(acc.contiguous_axis),
                    acc.min_axis_stride_bits,
                    acc.alignment_bits,
                    acc.cardinality,
                    acc.total_access_points,
                    acc.elem_dtype,
                    acc.is_compulsory,
                )
                for acc in sa.accesses
            )
            c_con = tuple(
                (
                    c.stmt_index,
                    _c_ref(c.target_name),
                    c.algebraic_class,
                    tuple(_c_ax(a) for a in c.batch_axes),
                    tuple(_c_ax(a) for a in c.m_axes),
                    tuple(_c_ax(a) for a in c.n_axes),
                    tuple(_c_ax(a) for a in c.k_axes),
                    _c_ref(c.lhs_tensor_or_var),
                    _c_ref(c.rhs_tensor_or_var),
                    tuple(_c_ref(r) for r in c.lhs_refs),
                    tuple(_c_ref(r) for r in c.rhs_refs),
                    c.lhs_access_class,
                    c.rhs_access_class,
                    c.operand_access_class,
                    c.has_bit_decoded_operand,
                    c.has_indirect_operand,
                    c.has_segmented_domain,
                    tuple(_c_ax(a) for a in c.segmented_axes),
                    c.mul_dtype,
                    c.acc_dtype,
                    c.m_extent,
                    c.n_extent,
                    c.k_extent,
                    c.batch_extent,
                    c.active_macs,
                    round(c.active_flops, 8),
                    c.reassociation_permitted,
                    tuple(_c_ax(a) for a in c.shared_k_axes),
                    tuple(_c_ax(a) for a in c.extra_lhs_reduction_axes),
                    tuple(_c_ax(a) for a in c.extra_rhs_reduction_axes),
                    tuple(_c_ax(a) for a in c.all_reduction_axes),
                    tuple((_c_ref(nm), cnt) for nm, cnt in c.decoded_operand_distinct_elements),
                    tuple(sorted((k, int(v)) for k, v in c.hoisted_decode_op_counts.items())),
                )
                for c in sa.contractions
            )
            c_red = tuple(
                (
                    r.stmt_index,
                    _c_ref(r.target_name),
                    tuple(_c_ax(a) for a in r.parallel_axes),
                    tuple(_c_ax(a) for a in r.reduction_axes),
                    r.combine,
                    r.order,
                    r.emit,
                    r.parallel_volume,
                    r.reduction_volume,
                    r.active_points,
                    r.is_contraction,
                    r.has_segmented_domain,
                )
                for r in sa.reductions
            )
            smap = slot_canon_by_stmt.get(sa.stmt_index, {})
            c_scans = tuple(
                (
                    sc.stmt_index,
                    _c_ref(sc.target_name),
                    _c_ax(sc.scan_axis),
                    tuple(_c_ax(a) for a in sc.outer_axes),
                    tuple(smap.get(s, s) for s in sc.slot_names),
                    sc.slot_ranks,
                    sc.slot_dtypes,
                    tuple(
                        (smap.get(k, k), tuple(smap.get(v, v) for v in sc.slot_dependence_graph[k]))
                        for k in sc.slot_names
                    ),
                    tuple((smap.get(k, k), sc.slot_is_affine[k]) for k in sc.slot_names),
                    sc.is_affine_in_prev_state,
                    sc.has_low_rank_update,
                    tuple((smap.get(k, k), sc.slot_update_ranks[k]) for k in sc.slot_names),
                    sc.max_update_rank,
                    sc.emit,
                    sc.order,
                    sc.reassociation_permitted,
                    sc.has_segmented_axis,
                    sc.active_steps,
                )
                for sc in sa.scans
            )
            c_upd = tuple(
                (
                    u.stmt_index,
                    _c_ref(u.target_tensor),
                    u.combine,
                    u.domain_points,
                    u.collision_free,
                    u.require_atomic_visibility,
                    u.dtype,
                    u.contiguous_width_elems,
                    u.index_class,
                )
                for u in sa.updates
            )
            c_coll = None
            if sa.collective_info is not None:
                ci = sa.collective_info
                c_coll = (
                    ci.stmt_index,
                    ci.op,
                    mesh_canon.get(ci.mesh_axis, ci.mesh_axis) if ci.mesh_axis else None,
                    ci.group_size,
                    _c_ref(ci.input_tensor),
                    _c_ref(ci.output_tensor),
                    base_canon.get(ci.input_base, ci.input_base),
                    base_canon.get(ci.output_base, ci.output_base),
                    ci.logical_input_bits_per_rank,
                    ci.logical_output_bits_per_rank,
                    round(ci.payload_bytes_per_rank, 8),
                    round(ci.algorithmic_volume_factor, 8),
                    round(ci.algorithmic_wire_bytes_per_rank, 8),
                    round(ci.remote_peer_fraction, 8),
                    round(ci.destination_skew_ratio, 8),
                    ci.requires_external_visibility,
                    ci.finegrained_space_satisfied,
                    ci.direction,
                )
            canon_stmts.append(
                (
                    sa.stmt_index,
                    sa.stmt_kind,
                    c_ds,
                    c_acc,
                    c_con,
                    c_red,
                    c_scans,
                    c_upd,
                    tuple(sorted((k, round(v, 8)) for k, v in sa.logical_op_counts.items())),
                    sa.intra_iter_dep_depth,
                    sa.serial_loop_steps,
                    tuple(_c_ref(v) for v in sa.reads_vars),
                    _c_ref(sa.writes_var),
                    tuple(base_canon.get(b, b) for b in sa.reads_bases),
                    tuple(base_canon.get(b, b) for b in sa.writes_bases),
                    sa.is_collective,
                    c_coll,
                )
            )

        c_chains = tuple(
            (
                _c_ax(ch.reduction_axis),
                _c_ref(ch.max_binding),
                _c_ref(ch.sum_exp_binding),
                _c_ref(ch.exp_binding),
                ch.payload_stmt_indices,
                ch.consumer_stmt_indices,
                ch.domain_matched,
                ch.mask_matched,
                ch.empty_domain_safe,
                ch.numerically_legal,
            )
            for ch in self.online_chains
        )

        c_deps = (
            self.dependencies.edges,
            self.dependencies.independent_groups,
            tuple(
                (edge, tuple(_c_ax(a) for a in self.dependencies.parallel_chunk_axes[edge]))
                for edge in self.dependencies.edges
            ),
        )

        c_mismatches = tuple(
            (
                mm.stmt_index,
                _c_ref(mm.target_name),
                mesh_canon.get(mm.mesh_axis, mm.mesh_axis),
                mm.mismatch_kind,
                mm.implied_collectives,
            )
            for mm in self.ownership_mismatches
        )

        return (
            tuple(canon_stmts),
            c_chains,
            c_deps,
            c_mismatches,
            self.compulsory_read_bits,
            self.compulsory_write_bits,
            self.compulsory_read_exact,
            self.compulsory_read_upper_bits,
            tuple(sorted((k, round(v, 8)) for k, v in self.total_logical_op_counts.items())),
        )


# ---------------------------------------------------------------------------
# Quasi-Affine Simplification & Index Classification
# ---------------------------------------------------------------------------


def _floor_div(num: int, den: int) -> int:
    return num // den


def _ceil_div(num: int, den: int) -> int:
    return -((-num) // den)


def _try_affine_terms(idx: IndexExpr) -> Optional[Tuple[Dict[str, int], int]]:
    norm = canonicalize_index(idx)
    if isinstance(norm, ConstInt):
        return {}, norm.value
    if isinstance(norm, AxisRef):
        return {norm.name: 1}, 0
    if isinstance(norm, LinearIndex):
        coeffs: Dict[str, int] = {}
        for name, c in norm.terms:
            nv = coeffs.get(name, 0) + c
            if nv == 0:
                coeffs.pop(name, None)
            else:
                coeffs[name] = nv
        return coeffs, norm.offset
    return None


def simplify_index(idx: IndexExpr) -> IndexExpr:
    """Apply exact algebraic and Euclidean div/mod identities to simplify an IndexExpr."""
    norm = canonicalize_index(idx)
    if isinstance(norm, (ConstInt, AxisRef, LinearIndex, ValueToIndex)):
        return norm
    if isinstance(norm, FloorDivIndex):
        sub = simplify_index(norm.expr)
        aff = _try_affine_terms(sub)
        if aff is not None:
            coeffs, off = aff
            d = norm.divisor
            if not coeffs:
                return ConstInt(off // d)
            if all(c % d == 0 for c in coeffs.values()):
                new_terms = tuple((k, c // d) for k, c in coeffs.items() if (c // d) != 0)
                return canonicalize_index(LinearIndex(new_terms, off // d))
        return FloorDivIndex(sub, norm.divisor)
    if isinstance(norm, ModIndex):
        sub = simplify_index(norm.expr)
        aff = _try_affine_terms(sub)
        if aff is not None:
            coeffs, off = aff
            m = norm.modulus
            if not coeffs:
                return ConstInt(off % m)
            rem_terms = tuple((k, c % m) for k, c in coeffs.items() if (c % m) != 0)
            if not rem_terms:
                return ConstInt(off % m)
        return ModIndex(sub, norm.modulus)
    if isinstance(norm, AddIndex):
        left_s = simplify_index(norm.left)
        right_s = simplify_index(norm.right)
        # Reconstruct exact Euclidean identity: d * (u // d) + (u % d) == u
        if (
            isinstance(left_s, MulIndex)
            and isinstance(left_s.left, ConstInt)
            and isinstance(left_s.right, FloorDivIndex)
            and isinstance(right_s, ModIndex)
            and left_s.left.value == left_s.right.divisor == right_s.modulus
            and left_s.right.expr == right_s.expr
        ):
            return left_s.right.expr
        return canonicalize_index(AddIndex(left_s, right_s))
    if isinstance(norm, MulIndex):
        left_s = simplify_index(norm.left)
        right_s = simplify_index(norm.right)
        return canonicalize_index(MulIndex(left_s, right_s))
    if isinstance(norm, IndirectIndex):
        return IndirectIndex(norm.table, tuple(simplify_index(a) for a in norm.args))
    return norm


def _expr_depends_on_runtime_values(expr: Expr) -> bool:
    for node, _ in walk_ast_scoped(expr):
        if isinstance(node, (Load, Var, Prev, StateAt, IndirectIndex)):
            return True
    return False


def classify_index(
    idx: IndexExpr,
    tensor_map: Mapping[str, TensorView],
    var_index_classes: Optional[Mapping[str, IndexClass]] = None,
) -> IndexClass:
    """Classify an IndexExpr into one of the 4 canonical algebraic index classes."""
    simp = simplify_index(idx)
    if _try_affine_terms(simp) is not None:
        return "affine"

    if isinstance(simp, (FloorDivIndex, ModIndex)):
        sub_cls = classify_index(simp.expr, tensor_map, var_index_classes)
        return "piecewise_quasi_affine" if sub_cls == "affine" else sub_cls

    if isinstance(simp, AddIndex):
        return _join_index_classes(
            [
                classify_index(simp.left, tensor_map, var_index_classes),
                classify_index(simp.right, tensor_map, var_index_classes),
            ]
        )

    if isinstance(simp, MulIndex):
        c_l = classify_index(simp.left, tensor_map, var_index_classes)
        c_r = classify_index(simp.right, tensor_map, var_index_classes)
        joined = _join_index_classes([c_l, c_r])
        return "piecewise_quasi_affine" if joined == "affine" else joined

    if isinstance(simp, IndirectIndex):
        arg_cls = _join_index_classes(
            [classify_index(a, tensor_map, var_index_classes) for a in simp.args]
        )
        if arg_cls == "general_value_dependent":
            return "general_value_dependent"
        tv = tensor_map[simp.table]
        if tv.index_contract is not None and tv.index_contract.upper_bound is not None:
            return "value_dependent_bounded"
        return "general_value_dependent"

    if isinstance(simp, ValueToIndex):
        if not _expr_depends_on_runtime_values(simp.expr):
            # Purely index/constant formula converted via ValueToIndex
            inner_idx_classes: List[IndexClass] = ["piecewise_quasi_affine"]
            for node, _ in walk_ast_scoped(simp.expr):
                if isinstance(node, IndexToValue):
                    inner_idx_classes.append(
                        classify_index(node.index_expr, tensor_map, var_index_classes)
                    )
            return _join_index_classes(inner_idx_classes)
        if simp.lower_bound is not None and simp.upper_bound is not None:
            return "value_dependent_bounded"
        return "general_value_dependent"

    return "general_value_dependent"


def classify_indices(
    indices: Sequence[IndexExpr],
    tensor_map: Mapping[str, TensorView],
    var_index_classes: Optional[Mapping[str, IndexClass]] = None,
) -> IndexClass:
    """Return the lattice join of `classify_index` across a tuple of coordinates."""
    if not indices:
        return "affine"
    return _join_index_classes(
        [classify_index(i, tensor_map, var_index_classes) for i in indices]
    )


# ---------------------------------------------------------------------------
# Domain & Affine/Segmented Lattice Counting
# ---------------------------------------------------------------------------


def _normalize_affine_ineq(
    coeffs_map: Mapping[str, int],
    rhs: int,
) -> Tuple[Tuple[Tuple[str, int], ...], int]:
    """Normalize an integer linear inequality `sum(c_i * x_i) <= rhs` by GCD division and floor rounding."""
    nz = sorted((a, c) for a, c in coeffs_map.items() if c != 0)
    if not nz:
        return (), rhs
    g = 0
    for _, c in nz:
        g = math.gcd(g, abs(c))
    if g <= 1:
        return tuple(nz), rhs
    return tuple((a, c // g) for a, c in nz), _floor_div(rhs, g)


def _dedup_normalized_preds(
    preds: Sequence[AffinePredicate],
    allowed_axes: Optional[Set[str]] = None,
) -> Tuple[Dict[Tuple[Tuple[str, int], ...], int], bool]:
    """Canonicalize a predicate sequence into a permutation-invariant map `norm_terms -> min_rhs`."""
    ineq_map: Dict[Tuple[Tuple[str, int], ...], int] = {}
    for pred in preds:
        merged: Dict[str, int] = {}
        skip = False
        for ax_name, coeff in pred.terms:
            if coeff == 0:
                continue
            if allowed_axes is not None and ax_name not in allowed_axes:
                skip = True
                break
            merged[ax_name] = merged.get(ax_name, 0) + coeff
        if skip:
            continue
        norm_terms, norm_rhs = _normalize_affine_ineq(merged, pred.rhs)
        if not norm_terms:
            if 0 > norm_rhs:
                return ineq_map, True
            continue
        prev = ineq_map.get(norm_terms)
        if prev is None or norm_rhs < prev:
            ineq_map[norm_terms] = norm_rhs
    return ineq_map, False


def _clamp_1d_bounds(
    axes: Sequence[str],
    axis_map: Mapping[str, AxisDecl],
    preds: Sequence[AffinePredicate],
) -> Tuple[Dict[str, Tuple[int, int]], bool]:
    """Compute permutation-invariant tightened 1D axis intervals via fixed-point propagation & difference closure."""
    bounds: Dict[str, Tuple[int, int]] = {}
    for a in axes:
        ext = axis_map[a].extent
        if ext <= 0:
            return bounds, True
        bounds[a] = (0, ext - 1)

    if not axes or not preds:
        for pred in preds:
            if not any(c != 0 for _, c in pred.terms) and 0 > pred.rhs:
                return bounds, True
        return bounds, False

    axis_set = set(axes)
    ineq_map, infeasible = _dedup_normalized_preds(preds, allowed_axes=axis_set)
    if infeasible:
        return bounds, True
    if not ineq_map:
        return bounds, False

    ordered_ineqs = sorted(ineq_map.items())

    def _propagate_intervals() -> bool:
        changed = True
        iters = 0
        while changed and iters < 64:
            changed = False
            iters += 1
            for terms, rhs in ordered_ineqs:
                for u_ax, c_u in terms:
                    min_other = 0
                    for a_o, c_o in terms:
                        if a_o == u_ax:
                            continue
                        lo_o, hi_o = bounds[a_o]
                        min_other += c_o * (lo_o if c_o > 0 else hi_o)
                    rem = rhs - min_other
                    lo_u, hi_u = bounds[u_ax]
                    if c_u > 0:
                        new_hi = min(hi_u, _floor_div(rem, c_u))
                        if new_hi < hi_u:
                            bounds[u_ax] = (lo_u, new_hi)
                            changed = True
                            if lo_u > new_hi:
                                return True
                    else:
                        new_lo = max(lo_u, _ceil_div(-rem, -c_u))
                        if new_lo > lo_u:
                            bounds[u_ax] = (new_lo, hi_u)
                            changed = True
                            if new_lo > hi_u:
                                return True
        return False

    if _propagate_intervals():
        return bounds, True

    # Difference-bound transitive closure (Floyd-Warshall over {0} U axes for unit difference inequalities)
    if len(axes) <= 64 and any(len(t) == 2 for t in ineq_map):
        inf_val = 1 << 60
        n_nodes = len(axes) + 1  # node 0 represents constant 0; node (i + 1) represents axes[i]
        ax_to_node = {a: idx + 1 for idx, a in enumerate(axes)}
        dist = [[inf_val] * n_nodes for _ in range(n_nodes)]
        for i in range(n_nodes):
            dist[i][i] = 0
        for a, (lo_a, hi_a) in bounds.items():
            u = ax_to_node[a]
            # x_u - 0 <= hi_a  and  0 - x_u <= -lo_a
            if hi_a < dist[u][0]:
                dist[u][0] = hi_a
            if -lo_a < dist[0][u]:
                dist[0][u] = -lo_a

        has_diff_edge = False
        for terms, rhs in ordered_ineqs:
            if len(terms) == 2:
                (a0, c0), (a1, c1) = terms
                if c0 == 1 and c1 == -1:
                    u, v = ax_to_node[a0], ax_to_node[a1]
                    if rhs < dist[u][v]:
                        dist[u][v] = rhs
                        has_diff_edge = True
                elif c0 == -1 and c1 == 1:
                    u, v = ax_to_node[a1], ax_to_node[a0]
                    if rhs < dist[u][v]:
                        dist[u][v] = rhs
                        has_diff_edge = True

        if has_diff_edge:
            for k in range(n_nodes):
                dk = dist[k]
                for i in range(n_nodes):
                    dik = dist[i][k]
                    if dik >= inf_val:
                        continue
                    di = dist[i]
                    for j in range(n_nodes):
                        dkj = dk[j]
                        if dkj < inf_val:
                            cand = dik + dkj
                            if cand < di[j]:
                                di[j] = cand
                    if di[i] < 0:
                        return bounds, True

            tightened = False
            for a in axes:
                u = ax_to_node[a]
                lo_a, hi_a = bounds[a]
                n_lo = max(lo_a, -dist[0][u])
                n_hi = min(hi_a, dist[u][0])
                if n_lo > n_hi:
                    return bounds, True
                if (n_lo, n_hi) != (lo_a, hi_a):
                    bounds[a] = (n_lo, n_hi)
                    tightened = True
            if tightened and _propagate_intervals():
                return bounds, True

    return bounds, False


def _project_existential_axes_fm(
    all_axes: Tuple[str, ...],
    keep_axes: Tuple[str, ...],
    preds: Sequence[AffinePredicate],
    bounds_1d: Mapping[str, Tuple[int, int]],
) -> Tuple[Optional[Tuple[AffinePredicate, ...]], bool, bool]:
    """Project `preds` + `bounds_1d` from `all_axes` onto `keep_axes` via integer Fourier-Motzkin elimination.

    Returns `(projected_preds_or_None_if_aborted, is_infeasible, is_exact_over_Z)`.
    Integer exactness (`is_exact_over_Z=True`) holds whenever every eliminated existential variable `e`
    has either all positive coefficients equal to `+1` or all negative coefficients equal to `-1`
    (guaranteeing zero dark-shadow integer rounding gap!).
    """
    keep_set = set(keep_axes)
    elim_axes = [a for a in all_axes if a not in keep_set]
    ineq_map, infeasible = _dedup_normalized_preds(preds, allowed_axes=set(all_axes))
    if infeasible:
        return (), True, True

    # Include explicit tightened 1D box bounds for every axis in `all_axes`
    for a in all_axes:
        lo_a, hi_a = bounds_1d[a]
        if lo_a > hi_a:
            return (), True, True
        t_pos = ((a, 1),)
        t_neg = ((a, -1),)
        if t_pos not in ineq_map or hi_a < ineq_map[t_pos]:
            ineq_map[t_pos] = hi_a
        if t_neg not in ineq_map or (-lo_a) < ineq_map[t_neg]:
            ineq_map[t_neg] = -lo_a

    is_exact_z = True
    remaining_elim = list(elim_axes)

    while remaining_elim:
        # Prefer eliminating an existential variable that satisfies the exact integer FM condition first
        chosen_idx = 0
        chosen_exact = False
        for idx_e, cand_e in enumerate(remaining_elim):
            pos_c = [dict(t)[cand_e] for t in ineq_map if cand_e in dict(t) and dict(t)[cand_e] > 0]
            neg_c = [dict(t)[cand_e] for t in ineq_map if cand_e in dict(t) and dict(t)[cand_e] < 0]
            if (not pos_c or all(c == 1 for c in pos_c)) or (not neg_c or all(c == -1 for c in neg_c)):
                chosen_idx = idx_e
                chosen_exact = True
                break

        e_ax = remaining_elim.pop(chosen_idx)
        if not chosen_exact:
            is_exact_z = False

        pos_list: List[Tuple[Dict[str, int], int, int]] = []
        neg_list: List[Tuple[Dict[str, int], int, int]] = []
        next_map: Dict[Tuple[Tuple[str, int], ...], int] = {}

        for terms, rhs in sorted(ineq_map.items()):
            t_dict = dict(terms)
            c_e = t_dict.pop(e_ax, 0)
            if c_e == 0:
                prev = next_map.get(terms)
                if prev is None or rhs < prev:
                    next_map[terms] = rhs
            elif c_e > 0:
                pos_list.append((t_dict, c_e, rhs))
            else:
                neg_list.append((t_dict, -c_e, rhs))

        if len(pos_list) * len(neg_list) > 512:
            # Cap combinatorial growth cleanly; caller will treat projection as uncertified
            return None, False, False

        for d_p, c_p, r_p in pos_list:
            for d_n, d_neg_abs, r_n in neg_list:
                # Combine d_neg_abs * (sum d_p + c_p * e <= r_p) + c_p * (sum d_n - d_neg_abs * e <= r_n)
                comb: Dict[str, int] = {}
                for k_ax, v_c in d_p.items():
                    nv = d_neg_abs * v_c
                    if nv != 0:
                        comb[k_ax] = nv
                for k_ax, v_c in d_n.items():
                    nv = comb.get(k_ax, 0) + c_p * v_c
                    if nv == 0:
                        comb.pop(k_ax, None)
                    else:
                        comb[k_ax] = nv
                comb_rhs = d_neg_abs * r_p + c_p * r_n
                norm_t, norm_r = _normalize_affine_ineq(comb, comb_rhs)
                if not norm_t:
                    if 0 > norm_r:
                        return (), True, True
                    continue
                prev = next_map.get(norm_t)
                if prev is None or norm_r < prev:
                    next_map[norm_t] = norm_r

        ineq_map = next_map

    proj_preds = tuple(AffinePredicate(terms, rhs) for terms, rhs in sorted(ineq_map.items()))
    return proj_preds, False, is_exact_z


def _solve_2d_linear_slices_analytic_residue(
    u_lo: int,
    u_hi: int,
    v_lo_box: int,
    v_hi_box: int,
    ineqs: Sequence[Tuple[int, int, int]],
) -> Tuple[int, int, int]:
    if u_lo > u_hi or v_lo_box > v_hi_box:
        return 0, 0, 0

    lcm_cv = 1
    for _, c_v, _ in ineqs:
        if c_v != 0:
            lcm_cv = math.lcm(lcm_cv, abs(c_v))

    span_u = u_hi - u_lo + 1
    if span_u <= 16384 or lcm_cv > 256:
        total = 0
        min_w: Optional[int] = None
        max_w = 0
        for u in range(u_lo, u_hi + 1):
            cur_lo = v_lo_box
            cur_hi = v_hi_box
            for c_u, c_v, rhs in ineqs:
                rem = rhs - c_u * u
                if c_v > 0:
                    cur_hi = min(cur_hi, _floor_div(rem, c_v))
                elif c_v < 0:
                    cur_lo = max(cur_lo, _ceil_div(-rem, -c_v))
            w = max(0, cur_hi - cur_lo + 1)
            total += w
            if min_w is None or w < min_w:
                min_w = w
            if w > max_w:
                max_w = w
        return total, (0 if min_w is None else min_w), max_w

    total = 0
    min_w_overall: Optional[int] = None
    max_w_overall = 0

    for r in range(lcm_cv):
        t_lo = _ceil_div(u_lo - r, lcm_cv)
        t_hi = _floor_div(u_hi - r, lcm_cv)
        if t_lo > t_hi:
            continue

        upper_lines: List[Tuple[int, int]] = [(0, v_hi_box)]
        lower_lines: List[Tuple[int, int]] = [(0, v_lo_box)]
        for c_u, c_v, rhs in ineqs:
            if c_v > 0:
                slope = -c_u * (lcm_cv // c_v)
                intercept = _floor_div(rhs - c_u * r, c_v)
                upper_lines.append((slope, intercept))
            elif c_v < 0:
                d = -c_v
                slope = c_u * (lcm_cv // d)
                intercept = _ceil_div(c_u * r - rhs, d)
                lower_lines.append((slope, intercept))

        bps: Set[int] = {t_lo, t_hi + 1}

        def _add_crossings(
            lines_a: Sequence[Tuple[int, int]],
            lines_b: Sequence[Tuple[int, int]],
            is_diff: bool,
        ) -> None:
            for a1, b1 in lines_a:
                for a2, b2 in lines_b:
                    da = a1 - a2
                    if da == 0:
                        continue
                    db = b2 - b1
                    t_floor = db // da
                    for cand in (t_floor - 1, t_floor, t_floor + 1, t_floor + 2):
                        if t_lo <= cand <= t_hi + 1:
                            bps.add(cand)
                    if is_diff:
                        t_z = (db - 1) // da
                        for cand in (t_z - 1, t_z, t_z + 1, t_z + 2):
                            if t_lo <= cand <= t_hi + 1:
                                bps.add(cand)

        _add_crossings(upper_lines, upper_lines, False)
        _add_crossings(lower_lines, lower_lines, False)
        _add_crossings(upper_lines, lower_lines, True)

        sorted_bps = sorted(bps)
        for idx in range(len(sorted_bps) - 1):
            seg_lo = sorted_bps[idx]
            seg_hi = sorted_bps[idx + 1] - 1
            if seg_lo > seg_hi:
                continue

            def _eval_w(t_val: int) -> int:
                hi_v = min(a * t_val + b for a, b in upper_lines)
                lo_v = max(a * t_val + b for a, b in lower_lines)
                return max(0, hi_v - lo_v + 1)

            w_start = _eval_w(seg_lo)
            w_end = _eval_w(seg_hi)
            n_pts = seg_hi - seg_lo + 1
            total += ((w_start + w_end) * n_pts) // 2
            seg_min = min(w_start, w_end)
            seg_max = max(w_start, w_end)
            if min_w_overall is None or seg_min < min_w_overall:
                min_w_overall = seg_min
            if seg_max > max_w_overall:
                max_w_overall = seg_max

    return total, (0 if min_w_overall is None else min_w_overall), max_w_overall


def analyze_domain(
    domain: Domain,
    axis_map: Mapping[str, AxisDecl],
    global_predicates: Tuple[AffinePredicate, ...] = (),
    binding: Optional[WorkloadBinding] = None,
) -> DomainStats:
    """Analyze active lattice count, proof-carrying Cardinality, and slice skew."""
    axes = domain.axes
    has_seg = any(isinstance(axis_map[a], SegmentedAxis) for a in axes)

    if not axes:
        for pred in tuple(global_predicates) + domain.predicates:
            if not pred.terms and pred.rhs < 0:
                return DomainStats(
                    axes=(),
                    total_points=1,
                    active_points=0,
                    active_fraction=0.0,
                    min_slice_work=0,
                    mean_slice_work=0.0,
                    max_slice_work=0,
                    skew_ratio=1.0,
                    cardinality=Cardinality.exact(0),
                    has_segmented_axes=False,
                )
        return DomainStats(
            axes=(),
            total_points=1,
            active_points=1,
            active_fraction=1.0,
            min_slice_work=1,
            mean_slice_work=1.0,
            max_slice_work=1,
            skew_ratio=1.0,
            cardinality=Cardinality.exact(1),
            has_segmented_axes=False,
        )

    total_points = math.prod(axis_map[a].extent for a in axes)
    axis_set = set(axes)
    active_preds = [
        p
        for p in tuple(global_predicates) + domain.predicates
        if all(ax_name in axis_set for ax_name, _ in p.terms)
    ]

    # Fast exact path when SegmentedAxis is present
    if has_seg:
        seg_axes = [a for a in axes if isinstance(axis_map[a], SegmentedAxis)]
        non_seg_axes = [a for a in axes if not isinstance(axis_map[a], SegmentedAxis)]
        non_seg_stats = analyze_domain(
            Domain(
                tuple(non_seg_axes),
                tuple(
                    p
                    for p in active_preds
                    if all(ax_n in non_seg_axes for ax_n, c in p.terms if c != 0)
                ),
            ),
            axis_map,
            (),
            None,
        )
        if non_seg_stats.active_points == 0:
            return DomainStats(
                axes=axes,
                total_points=total_points,
                active_points=0,
                active_fraction=0.0,
                min_slice_work=0,
                mean_slice_work=0.0,
                max_slice_work=0,
                skew_ratio=1.0,
                cardinality=Cardinality.exact(0),
                has_segmented_axes=True,
            )

        all_seg_bound = True
        seg_totals: List[int] = []
        seg_mins: List[int] = []
        seg_maxs: List[int] = []
        seg_means: List[float] = []
        seg_lowers: List[int] = []
        seg_uppers: List[int] = []

        for s_name in seg_axes:
            s_decl = axis_map[s_name]
            assert isinstance(s_decl, SegmentedAxis)
            parent_vol = math.prod(axis_map[p].extent for p in s_decl.parent_axes) if s_decl.parent_axes else 1
            other_non_seg_vol = max(1, non_seg_stats.active_points // max(1, parent_vol))

            if binding is not None and s_name in binding.segment_lengths:
                lengths = binding.segment_lengths[s_name][:parent_vol]
                s_sum = sum(lengths) * other_non_seg_vol
                s_min = min(lengths) if lengths else 0
                s_max = max(lengths) if lengths else 0
                s_mean = (sum(lengths) / float(len(lengths))) if lengths else 0.0
                seg_totals.append(s_sum)
                seg_mins.append(s_min)
                seg_maxs.append(s_max)
                seg_means.append(s_mean)
                seg_lowers.append(s_sum)
                seg_uppers.append(s_sum)
            elif isinstance(s_decl.lower, int) and isinstance(s_decl.upper, int):
                fixed_len = max(0, s_decl.upper - s_decl.lower)
                s_sum = fixed_len * non_seg_stats.active_points
                seg_totals.append(s_sum)
                seg_mins.append(fixed_len)
                seg_maxs.append(fixed_len)
                seg_means.append(float(fixed_len))
                seg_lowers.append(s_sum)
                seg_uppers.append(s_sum)
            else:
                all_seg_bound = False
                ub_sum = s_decl.static_upper_bound * non_seg_stats.active_points
                seg_totals.append(ub_sum)
                seg_mins.append(0)
                seg_maxs.append(s_decl.static_upper_bound)
                seg_means.append(float(s_decl.static_upper_bound))
                seg_lowers.append(0)
                seg_uppers.append(ub_sum)

        if len(seg_axes) == 1:
            act_pts = seg_totals[0]
            lb_pts = seg_lowers[0]
            ub_pts = seg_uppers[0]
            min_sl = seg_mins[0]
            max_sl = seg_maxs[0]
            mean_sl = seg_means[0]
        else:
            # Multiple segmented axes in one domain
            ub_pts = total_points
            lb_pts = 0 if not all_seg_bound else seg_totals[0]
            act_pts = min(ub_pts, seg_totals[0])
            min_sl = min(seg_mins)
            max_sl = max(seg_maxs)
            mean_sl = seg_means[-1]

        card = (
            Cardinality.exact(act_pts)
            if (all_seg_bound and not any(len(p.terms) >= 2 for p in active_preds))
            else Cardinality(
                lower_bound=min(lb_pts, ub_pts),
                upper_bound=ub_pts,
                estimate=float(min(act_pts, ub_pts)),
                proof="bounded",
            )
        )
        act_frac = float(act_pts) / float(total_points) if total_points > 0 else 1.0
        skew = (float(max_sl) / mean_sl) if mean_sl > 0.0 else 1.0
        return DomainStats(
            axes=axes,
            total_points=total_points,
            active_points=int(round(card.estimate)),
            active_fraction=act_frac,
            min_slice_work=min_sl,
            mean_slice_work=mean_sl,
            max_slice_work=max_sl,
            skew_ratio=skew,
            cardinality=card,
            has_segmented_axes=True,
        )

    bounds_1d, empty = _clamp_1d_bounds(axes, axis_map, active_preds)
    if empty:
        return DomainStats(
            axes=axes,
            total_points=total_points,
            active_points=0,
            active_fraction=0.0,
            min_slice_work=0,
            mean_slice_work=0.0,
            max_slice_work=0,
            skew_ratio=1.0,
            cardinality=Cardinality.exact(0),
            has_segmented_axes=False,
        )

    multi_preds: List[Tuple[Tuple[str, ...], AffinePredicate]] = []
    adj: Dict[str, Set[str]] = {a: set() for a in axes}
    for pred in active_preds:
        nz_axes = tuple(dict.fromkeys(ax_name for ax_name, coeff in pred.terms if coeff != 0))
        if len(nz_axes) >= 2:
            multi_preds.append((nz_axes, pred))
            for a in nz_axes:
                for b in nz_axes:
                    if a != b:
                        adj[a].add(b)

    visited: Set[str] = set()
    components: List[Tuple[str, ...]] = []
    axis_pos = {a: idx for idx, a in enumerate(axes)}
    for a in axes:
        if a in visited:
            continue
        if not adj[a]:
            visited.add(a)
            components.append((a,))
            continue
        stack = [a]
        comp: List[str] = []
        visited.add(a)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in sorted(adj[cur], key=lambda name: axis_pos[name], reverse=True):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        comp.sort(key=lambda name: axis_pos[name])
        components.append(tuple(comp))

    active_points = 1
    is_exact = True
    coupled_skew_stats: Optional[Tuple[int, float, int]] = None

    for comp in components:
        if len(comp) == 1:
            lo, hi = bounds_1d[comp[0]]
            active_points *= max(0, hi - lo + 1)
        elif len(comp) == 2:
            u_ax, v_ax = comp
            u_lo, u_hi = bounds_1d[u_ax]
            v_lo, v_hi = bounds_1d[v_ax]
            ineqs: List[Tuple[int, int, int]] = []
            for nz_axes, pred in multi_preds:
                if set(nz_axes).issubset({u_ax, v_ax}):
                    coeff_map: Dict[str, int] = {}
                    for ax_name, c in pred.terms:
                        coeff_map[ax_name] = coeff_map.get(ax_name, 0) + c
                    ineqs.append((coeff_map.get(u_ax, 0), coeff_map.get(v_ax, 0), pred.rhs))
            cnt, min_w, max_w = _solve_2d_linear_slices_analytic_residue(
                u_lo, u_hi, v_lo, v_hi, ineqs
            )
            ext_u = axis_map[u_ax].extent
            if u_lo > 0 or u_hi < ext_u - 1:
                min_w = 0
            mean_w = float(cnt) / float(ext_u) if ext_u > 0 else 0.0
            active_points *= cnt
            coupled_skew_stats = (min_w, mean_w, max_w)
        else:
            comp_preds = [pred for nz_axes, pred in multi_preds if set(nz_axes).issubset(set(comp))]
            comp_total = math.prod(max(0, bounds_1d[a][1] - bounds_1d[a][0] + 1) for a in comp)
            if comp_total <= 32768:
                ranges = [range(bounds_1d[a][0], bounds_1d[a][1] + 1) for a in comp]
                outer_counts: Dict[int, int] = {}
                cnt = 0

                for vals in itertools.product(*ranges):
                    assign = dict(zip(comp, vals))
                    if all(sum(c * assign[ax_n] for ax_n, c in p.terms) <= p.rhs for p in comp_preds):
                        cnt += 1
                        outer_counts[vals[0]] = outer_counts.get(vals[0], 0) + 1

                active_points *= cnt
                ext_outer = axis_map[comp[0]].extent
                slice_vals = [outer_counts.get(u, 0) for u in range(ext_outer)]
                coupled_skew_stats = (
                    min(slice_vals) if slice_vals else 0,
                    float(cnt) / float(ext_outer) if ext_outer > 0 else 0.0,
                    max(slice_vals) if slice_vals else 0,
                )
            else:
                is_exact = False
                active_points *= comp_total

    active_fraction = float(active_points) / float(total_points) if total_points > 0 else 1.0
    if coupled_skew_stats is not None:
        min_slice, mean_slice, max_slice = coupled_skew_stats
    else:
        last_ax = axes[-1]
        lo, hi = bounds_1d[last_ax]
        uniform_w = max(0, hi - lo + 1)
        min_slice = uniform_w
        max_slice = uniform_w
        mean_slice = float(uniform_w)

    skew_ratio = (float(max_slice) / mean_slice) if mean_slice > 0.0 else 1.0
    card = (
        Cardinality.exact(active_points)
        if is_exact
        else Cardinality(0, active_points, float(active_points), "bounded")
    )
    return DomainStats(
        axes=axes,
        total_points=total_points,
        active_points=active_points,
        active_fraction=active_fraction,
        min_slice_work=min_slice,
        mean_slice_work=mean_slice,
        max_slice_work=max_slice,
        skew_ratio=skew_ratio,
        cardinality=card,
        has_segmented_axes=False,
    )


# ---------------------------------------------------------------------------
# Proof-Carrying Coupled-Axis Distinct-Element Cardinality Solver
# ---------------------------------------------------------------------------


def _rational_matrix_rank(matrix: Sequence[Sequence[int]], num_cols: int) -> int:
    """Compute exact rank over Q of an integer matrix via Fraction Gaussian elimination."""
    if not matrix or num_cols == 0:
        return 0
    rows = [[Fraction(val) for val in row] for row in matrix]
    n_rows = len(rows)
    rank = 0
    for col in range(num_cols):
        pivot: Optional[int] = None
        for r in range(rank, n_rows):
            if rows[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        piv_val = rows[rank][col]
        for c in range(col, num_cols):
            rows[rank][c] /= piv_val
        for r in range(n_rows):
            if r != rank and rows[r][col] != 0:
                factor = rows[r][col]
                for c in range(col, num_cols):
                    rows[r][c] -= factor * rows[rank][c]
        rank += 1
        if rank == num_cols:
            break
    return rank


def _eval_static_index(idx: IndexExpr, env: Mapping[str, int]) -> int:
    if isinstance(idx, ConstInt):
        return idx.value
    if isinstance(idx, AxisRef):
        return env[idx.name]
    if isinstance(idx, LinearIndex):
        return idx.offset + sum(c * env[a] for a, c in idx.terms)
    if isinstance(idx, FloorDivIndex):
        return _eval_static_index(idx.expr, env) // idx.divisor
    if isinstance(idx, ModIndex):
        return _eval_static_index(idx.expr, env) % idx.modulus
    if isinstance(idx, AddIndex):
        return _eval_static_index(idx.left, env) + _eval_static_index(idx.right, env)
    if isinstance(idx, MulIndex):
        return _eval_static_index(idx.left, env) * _eval_static_index(idx.right, env)
    raise ValueError(f"Non-static index {type(idx).__name__} in static evaluator")


def _static_interval_of_index(
    idx: IndexExpr,
    bounds_1d: Mapping[str, Tuple[int, int]],
    tensor_map: Mapping[str, TensorView],
) -> Optional[Tuple[int, int]]:
    """Compute sound static [min_val, max_val] interval for an IndexExpr when bounded."""
    simp = simplify_index(idx)
    aff = _try_affine_terms(simp)
    if aff is not None:
        coeffs, off = aff
        lo_s = off
        hi_s = off
        for a, c in coeffs.items():
            if a not in bounds_1d:
                return None
            alo, ahi = bounds_1d[a]
            if c >= 0:
                lo_s += c * alo
                hi_s += c * ahi
            else:
                lo_s += c * ahi
                hi_s += c * alo
        return lo_s, hi_s

    if isinstance(simp, FloorDivIndex):
        sub = _static_interval_of_index(simp.expr, bounds_1d, tensor_map)
        if sub is None:
            return None
        return sub[0] // simp.divisor, sub[1] // simp.divisor

    if isinstance(simp, ModIndex):
        sub = _static_interval_of_index(simp.expr, bounds_1d, tensor_map)
        if sub is not None and (sub[1] - sub[0]) < simp.modulus:
            r0 = sub[0] % simp.modulus
            r1 = sub[1] % simp.modulus
            if r0 <= r1:
                return r0, r1
        return 0, simp.modulus - 1

    if isinstance(simp, AddIndex):
        il = _static_interval_of_index(simp.left, bounds_1d, tensor_map)
        ir = _static_interval_of_index(simp.right, bounds_1d, tensor_map)
        if il is None or ir is None:
            return None
        return il[0] + ir[0], il[1] + ir[1]

    if isinstance(simp, MulIndex):
        il = _static_interval_of_index(simp.left, bounds_1d, tensor_map)
        ir = _static_interval_of_index(simp.right, bounds_1d, tensor_map)
        if il is None or ir is None:
            return None
        prods = (il[0] * ir[0], il[0] * ir[1], il[1] * ir[0], il[1] * ir[1])
        return min(prods), max(prods)

    if isinstance(simp, IndirectIndex):
        tv = tensor_map[simp.table]
        if tv.index_contract is not None and tv.index_contract.upper_bound is not None:
            return tv.index_contract.lower_bound, tv.index_contract.upper_bound
        return None

    if isinstance(simp, ValueToIndex):
        if simp.lower_bound is not None and simp.upper_bound is not None:
            return simp.lower_bound, simp.upper_bound
        return None

    return None


def _combine_independent_cardinalities(cards: Sequence[Cardinality], cap: int) -> Cardinality:
    if not cards:
        return Cardinality.exact(min(1, cap))
    lb = 1
    ub = 1
    est = 1.0
    proof: CardinalityProof = "exact"
    for c in cards:
        if c.upper_bound == 0:
            return Cardinality.exact(0)
        lb *= c.lower_bound
        ub *= c.upper_bound
        est *= c.estimate
        if c.proof == "unknown":
            proof = "unknown"
        elif c.proof == "bounded" and proof == "exact":
            proof = "bounded"
    ub = min(ub, cap)
    lb = min(lb, ub)
    est = min(max(float(lb), est), float(ub))
    if lb == ub:
        proof = "exact"
    return Cardinality(lower_bound=lb, upper_bound=ub, estimate=est, proof=proof)


def compute_access_cardinality(
    tv: TensorView,
    indices: Tuple[IndexExpr, ...],
    active_axes: Tuple[str, ...],
    active_preds: Tuple[AffinePredicate, ...],
    domain_stats: DomainStats,
    axis_map: Mapping[str, AxisDecl],
    tensor_map: Mapping[str, TensorView],
    binding: Optional[WorkloadBinding] = None,
) -> Cardinality:
    """Compute proof-carrying distinct-element Cardinality for `tv[indices]` over `(active_axes, active_preds)`."""
    if domain_stats.active_points == 0:
        return Cardinality.exact(0)

    total_cap = tv.num_elements()
    simp_indices = tuple(simplify_index(ix) for ix in indices)
    if not simp_indices:
        return Cardinality.exact(1)

    bounds_1d, empty_dom = _clamp_1d_bounds(active_axes, axis_map, active_preds)
    if empty_dom:
        return Cardinality.exact(0)
    active_set = set(active_axes)

    # Canonicalize active predicates up front so predicate ordering NEVER alters analysis!
    canon_pred_map, canon_infeasible = _dedup_normalized_preds(active_preds, allowed_axes=active_set)
    if canon_infeasible:
        return Cardinality.exact(0)
    canon_active_preds: Tuple[AffinePredicate, ...] = tuple(
        AffinePredicate(terms, rhs) for terms, rhs in sorted(canon_pred_map.items())
    )

    # Build fixed-point transitive closure of coupled axes (segmented parents + multi-axis predicates)
    dim_axes: List[Tuple[str, ...]] = [
        tuple(a for a in active_axes if a in index_referenced_axes(ix)) for ix in simp_indices
    ]
    used_axes_set: Set[str] = set()
    for da in dim_axes:
        used_axes_set.update(da)

    relevant_preds_set: Set[AffinePredicate] = set()
    added = True
    while added:
        added = False
        for a in list(used_axes_set):
            decl = axis_map[a]
            if isinstance(decl, SegmentedAxis):
                for p_parent in decl.parent_axes:
                    if p_parent in active_set and p_parent not in used_axes_set:
                        used_axes_set.add(p_parent)
                        added = True
        for p in canon_active_preds:
            p_axes = [ax_n for ax_n, c in p.terms if c != 0 and ax_n in active_set]
            if any(a in used_axes_set for a in p_axes):
                if p not in relevant_preds_set:
                    relevant_preds_set.add(p)
                    added = True
                for a in p_axes:
                    if a not in used_axes_set:
                        used_axes_set.add(a)
                        added = True

    axis_pos = {a: i for i, a in enumerate(active_axes)}
    used_axes = sorted(used_axes_set, key=lambda a: axis_pos[a])
    relevant_preds = sorted(relevant_preds_set, key=lambda p: (p.terms, p.rhs))

    # Union-Find over (dims + used_axes) so shared or predicate-coupled axes NEVER multiply marginal extents!
    parent_uf: Dict[str, str] = {}

    def _find(x: str) -> str:
        while parent_uf.setdefault(x, x) != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    def _union(x: str, y: str) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent_uf[ry] = rx

    for d_idx, da in enumerate(dim_axes):
        d_node = f"dim#{d_idx}"
        _find(d_node)
        for a in da:
            _union(d_node, f"ax#{a}")

    for a in used_axes:
        decl = axis_map[a]
        if isinstance(decl, SegmentedAxis):
            for p_parent in decl.parent_axes:
                if p_parent in active_set:
                    _union(f"ax#{a}", f"ax#{p_parent}")

    for p in relevant_preds:
        p_axes = [ax_n for ax_n, c in p.terms if c != 0 and ax_n in used_axes_set]
        for i in range(1, len(p_axes)):
            _union(f"ax#{p_axes[0]}", f"ax#{p_axes[i]}")

    comp_dims: Dict[str, List[int]] = {}
    comp_axes: Dict[str, List[str]] = {}
    for d_idx in range(len(simp_indices)):
        r = _find(f"dim#{d_idx}")
        comp_dims.setdefault(r, []).append(d_idx)
        comp_axes.setdefault(r, [])
    for a in used_axes:
        r = _find(f"ax#{a}")
        if r in comp_axes:
            comp_axes[r].append(a)

    comp_cards: List[Cardinality] = []
    for root_key, d_list in comp_dims.items():
        c_axes = tuple(sorted(comp_axes[root_key], key=lambda a: axis_pos[a]))
        c_indices = tuple(simp_indices[d] for d in d_list)
        c_cap = math.prod(tv.shape[d] for d in d_list)
        c_cls = classify_indices(c_indices, tensor_map)

        if not c_axes and c_cls in ("affine", "piecewise_quasi_affine"):
            if all(0 <= _eval_static_index(c_indices[k], {}) < tv.shape[d_list[k]] for k in range(len(d_list))):
                comp_cards.append(Cardinality.exact(1))
            else:
                return Cardinality.exact(0)
            continue

        c_preds = tuple(
            p
            for p in canon_active_preds
            if all(ax_n in c_axes for ax_n, coeff in p.terms if coeff != 0)
        )
        c_dom_stats = analyze_domain(Domain(c_axes, c_preds), axis_map, (), binding)
        if c_dom_stats.active_points == 0:
            return Cardinality.exact(0)

        has_seg_in_c = any(isinstance(axis_map[a], SegmentedAxis) for a in c_axes)
        ref_in_c = tuple(
            a for a in c_axes if any(a in dim_axes[d] for d in d_list)
        )

        # Project existential coupled non-indexed axes (e.g. j, k in O[i,j,k]=A[i] under i<=j, j<=k-2)
        eff_axes = c_axes
        eff_preds = c_preds
        eff_dom_stats = c_dom_stats
        eff_bounds_1d = bounds_1d
        proj_uncertified = False

        if not has_seg_in_c and len(ref_in_c) < len(c_axes):
            if not ref_in_c and c_cls in ("affine", "piecewise_quasi_affine"):
                comp_cards.append(Cardinality.exact(1))
                continue
            proj_preds, proj_empty, proj_exact_z = _project_existential_axes_fm(
                c_axes, ref_in_c, c_preds, bounds_1d
            )
            if proj_empty:
                return Cardinality.exact(0)
            if proj_preds is not None:
                proj_stats = analyze_domain(Domain(ref_in_c, proj_preds), axis_map, (), binding)
                if proj_stats.active_points == 0:
                    return Cardinality.exact(0)
                p_b1d, p_emp = _clamp_1d_bounds(ref_in_c, axis_map, proj_preds)
                if p_emp:
                    return Cardinality.exact(0)
                eff_axes = ref_in_c
                eff_preds = proj_preds
                eff_dom_stats = proj_stats
                eff_bounds_1d = dict(bounds_1d)
                eff_bounds_1d.update(p_b1d)
                if not proj_exact_z:
                    proj_uncertified = True
            else:
                proj_uncertified = True

        # Check static in-bounds guarantee for eff_bounds_1d
        all_coords_in_bounds = True
        for k, ix in enumerate(c_indices):
            iv_chk = _static_interval_of_index(ix, eff_bounds_1d, tensor_map)
            if iv_chk is None or iv_chk[0] < 0 or iv_chk[1] >= tv.shape[d_list[k]]:
                all_coords_in_bounds = False
                break

        # Tier 1: Purely affine full-column-rank bijection/injection proof over projected axes!
        aff_list = [_try_affine_terms(ix) for ix in c_indices]
        if all(a is not None for a in aff_list) and not proj_uncertified:
            mat = [
                [aff[0].get(ax_n, 0) for ax_n in eff_axes]  # type: ignore[index]
                for aff in aff_list
            ]
            rk = _rational_matrix_rank(mat, len(eff_axes))
            if rk == len(eff_axes) and all_coords_in_bounds:
                dom_c = eff_dom_stats.cardinality
                ub = min(dom_c.upper_bound, c_cap)
                lb = min(dom_c.lower_bound, ub)
                est = min(dom_c.estimate, float(ub))
                comp_cards.append(
                    Cardinality(
                        lower_bound=lb,
                        upper_bound=ub,
                        estimate=est,
                        proof=(
                            "exact"
                            if (dom_c.proof == "exact" and dom_c.upper_bound <= c_cap)
                            else "bounded"
                        ),
                    )
                )
                continue

        # Tier 2: Single-axis quasi-affine exact rules (e.g. (u // P, c * (u % P)) or (a*u + b) // d)
        if (
            c_cls == "piecewise_quasi_affine"
            and len(eff_axes) == 1
            and not isinstance(axis_map[eff_axes[0]], SegmentedAxis)
            and not proj_uncertified
            and all_coords_in_bounds
        ):
            u_ax = eff_axes[0]
            u_lo, u_hi = eff_bounds_1d[u_ax]
            u_span = max(0, u_hi - u_lo + 1)
            # Check joint (u // P, c * (u % P)) Euclidean bijection (for any nonzero constant c)
            div_mods_div: Set[int] = set()
            div_mods_mod: Set[int] = set()
            for ix in c_indices:
                if isinstance(ix, FloorDivIndex) and ix.expr == AxisRef(u_ax):
                    div_mods_div.add(ix.divisor)
                elif isinstance(ix, ModIndex) and ix.expr == AxisRef(u_ax):
                    div_mods_mod.add(ix.modulus)
                elif isinstance(ix, MulIndex):
                    if (
                        isinstance(ix.left, ConstInt)
                        and ix.left.value != 0
                        and isinstance(ix.right, ModIndex)
                        and ix.right.expr == AxisRef(u_ax)
                    ):
                        div_mods_mod.add(ix.right.modulus)
                    elif (
                        isinstance(ix.right, ConstInt)
                        and ix.right.value != 0
                        and isinstance(ix.left, ModIndex)
                        and ix.left.expr == AxisRef(u_ax)
                    ):
                        div_mods_mod.add(ix.left.modulus)
            if div_mods_div & div_mods_mod:
                cnt = min(u_span, c_cap)
                comp_cards.append(Cardinality.exact(cnt))
                continue

            # Check 1D (a*u + b) // d exact monotonicity / interval coverage
            if len(c_indices) == 1 and isinstance(c_indices[0], FloorDivIndex):
                fd = c_indices[0]
                inner_aff = _try_affine_terms(fd.expr)
                if inner_aff is not None and set(inner_aff[0].keys()) == {u_ax}:
                    a_coeff = inner_aff[0][u_ax]
                    b_off = inner_aff[1]
                    if abs(a_coeff) >= fd.divisor:
                        comp_cards.append(Cardinality.exact(min(u_span, c_cap)))
                        continue
                    if abs(a_coeff) == 1:
                        q0 = (a_coeff * u_lo + b_off) // fd.divisor
                        q1 = (a_coeff * u_hi + b_off) // fd.divisor
                        cnt = abs(q1 - q0) + 1
                        comp_cards.append(Cardinality.exact(min(cnt, c_cap)))
                        continue

        # Tier 3: Exact static small-domain enumeration over unprojected coupled component (stencils, dark-shadow small domains)
        c_box_points = math.prod(max(0, bounds_1d[a][1] - bounds_1d[a][0] + 1) for a in c_axes)
        if (
            c_cls in ("affine", "piecewise_quasi_affine")
            and not has_seg_in_c
            and 0 < c_box_points <= 65536
            and c_dom_stats.active_points <= 65536
        ):
            ranges = [range(bounds_1d[a][0], bounds_1d[a][1] + 1) for a in c_axes]
            seen_coords: Set[Tuple[int, ...]] = set()
            for vals in itertools.product(*ranges):
                env = dict(zip(c_axes, vals))
                if all(sum(c * env[ax_n] for ax_n, c in p.terms) <= p.rhs for p in c_preds):
                    coord = tuple(_eval_static_index(ix, env) for ix in c_indices)
                    if all(0 <= coord[k] < tv.shape[d_list[k]] for k in range(len(d_list))):
                        seen_coords.add(coord)
            comp_cards.append(Cardinality.exact(len(seen_coords)))
            continue

        # Tier 4: Static affine/quasi-affine or value_dependent_bounded conservative interval bounding
        if c_cls in ("affine", "piecewise_quasi_affine", "value_dependent_bounded"):
            span_prod = 1
            all_bounded = True
            for k, ix in enumerate(c_indices):
                dim_ext = tv.shape[d_list[k]]
                iv = _static_interval_of_index(ix, eff_bounds_1d, tensor_map)
                if iv is None:
                    all_bounded = False
                    span_prod *= dim_ext
                else:
                    clamped_lo = max(0, iv[0])
                    clamped_hi = min(dim_ext - 1, iv[1])
                    span_prod *= max(0, clamped_hi - clamped_lo + 1)
            ub = min(c_cap, span_prod, eff_dom_stats.cardinality.upper_bound)
            lb = 0 if (ub == 0 or not all_coords_in_bounds or c_dom_stats.cardinality.lower_bound == 0) else 1
            # Check injective permutation/unique indirect table lower bound
            if (
                len(c_indices) == 1
                and isinstance(c_indices[0], IndirectIndex)
                and tensor_map[c_indices[0].table].index_contract is not None
                and (
                    tensor_map[c_indices[0].table].index_contract.unique  # type: ignore[union-attr]
                    or tensor_map[c_indices[0].table].index_contract.is_permutation  # type: ignore[union-attr]
                )
            ):
                ind = c_indices[0]
                t_tv = tensor_map[ind.table]
                arg_card = compute_access_cardinality(
                    t_tv, ind.args, c_axes, c_preds, c_dom_stats, axis_map, tensor_map, binding
                )
                lb = min(ub, max(lb, arg_card.lower_bound))
            proof: CardinalityProof = "exact" if lb == ub else ("bounded" if all_bounded else "unknown")
            est = float(ub) if c_cls != "general_value_dependent" else float(max(lb, ub))
            comp_cards.append(Cardinality(lower_bound=lb, upper_bound=ub, estimate=est, proof=proof))
            continue

        # Tier 5: General value-dependent (unbounded contract)
        ub = min(c_cap, eff_dom_stats.cardinality.upper_bound)
        lb = 1 if (c_dom_stats.cardinality.lower_bound > 0 and ub > 0 and all_coords_in_bounds) else 0
        proof = "exact" if lb == ub else "unknown"
        comp_cards.append(Cardinality(lower_bound=lb, upper_bound=ub, estimate=float(ub), proof=proof))

    return _combine_independent_cardinalities(comp_cards, total_cap)


# ---------------------------------------------------------------------------
# Type Inference & Access Analysis
# ---------------------------------------------------------------------------


def _bit_extract_dtype(bit_width: int, signed: bool) -> DType:
    if bit_width <= 4:
        return DType.INT4 if signed else DType.UINT4
    if bit_width <= 8:
        return DType.INT8 if signed else DType.UINT8
    if bit_width <= 16:
        return DType.INT16 if signed else DType.UINT16
    if bit_width <= 32:
        return DType.INT32 if signed else DType.UINT32
    return DType.INT64 if signed else DType.UINT64


def _promote_dtype(dt_a: DType, dt_b: DType) -> DType:
    if dt_a == dt_b:
        return dt_a
    if dt_a == DType.BOOL:
        return dt_b
    if dt_b == DType.BOOL:
        return dt_a
    if dt_a.is_floating and dt_b.is_floating:
        if DType.FP64 in (dt_a, dt_b):
            return DType.FP64
        if DType.FP32 in (dt_a, dt_b):
            return DType.FP32
        if DType.TF32 in (dt_a, dt_b):
            return DType.TF32
        if {dt_a, dt_b} == {DType.FP16, DType.BF16}:
            return DType.FP32
        return dt_a if dt_a.bits >= dt_b.bits else dt_b
    if dt_a.is_floating:
        return dt_a
    if dt_b.is_floating:
        return dt_b
    if dt_a.bits != dt_b.bits:
        return dt_a if dt_a.bits > dt_b.bits else dt_b
    if dt_a.is_signed != dt_b.is_signed:
        if dt_a.bits < 64:
            wider = {4: DType.INT8, 8: DType.INT16, 16: DType.INT32, 32: DType.INT64}[dt_a.bits]
            return wider
        return DType.INT64
    return dt_a


def _infer_expr_dtype(
    expr: Expr,
    tensor_map: Mapping[str, TensorView],
    var_dtypes: Mapping[str, DType],
    scan_slot_dtypes: Optional[Mapping[str, DType]] = None,
    state_at_dtypes: Optional[Mapping[Tuple[str, str], DType]] = None,
) -> DType:
    if isinstance(expr, Load):
        return tensor_map[expr.tensor].dtype
    if isinstance(expr, Var):
        return var_dtypes.get(expr.name, DType.FP32)
    if isinstance(expr, ConstVal):
        return expr.dtype
    if isinstance(expr, IndexToValue):
        return expr.dtype
    if isinstance(expr, BitExtract):
        return _bit_extract_dtype(expr.bit_width, expr.signed)
    if isinstance(expr, SignExtend):
        return expr.target_dtype
    if isinstance(expr, Prev):
        if scan_slot_dtypes and expr.slot in scan_slot_dtypes:
            return scan_slot_dtypes[expr.slot]
        return DType.FP32
    if isinstance(expr, StateAt):
        if state_at_dtypes and (expr.scan_ref, expr.slot) in state_at_dtypes:
            return state_at_dtypes[(expr.scan_ref, expr.slot)]
        return DType.FP32
    if isinstance(expr, Unary):
        if expr.op == "cast":
            assert expr.out_dtype is not None
            return expr.out_dtype
        return _infer_expr_dtype(expr.x, tensor_map, var_dtypes, scan_slot_dtypes, state_at_dtypes)
    if isinstance(expr, Binary):
        if expr.op in ("lt", "le", "eq"):
            return DType.BOOL
        dt_l = _infer_expr_dtype(expr.lhs, tensor_map, var_dtypes, scan_slot_dtypes, state_at_dtypes)
        dt_r = _infer_expr_dtype(expr.rhs, tensor_map, var_dtypes, scan_slot_dtypes, state_at_dtypes)
        if expr.op in ("and", "or", "xor") and dt_l == DType.BOOL and dt_r == DType.BOOL:
            return DType.BOOL
        return _promote_dtype(dt_l, dt_r)
    if isinstance(expr, Guard):
        dt_v = _infer_expr_dtype(expr.value, tensor_map, var_dtypes, scan_slot_dtypes, state_at_dtypes)
        dt_o = _infer_expr_dtype(expr.otherwise, tensor_map, var_dtypes, scan_slot_dtypes, state_at_dtypes)
        return _promote_dtype(dt_v, dt_o)
    if isinstance(expr, Fold):
        return _infer_expr_dtype(expr.expr, tensor_map, var_dtypes, scan_slot_dtypes, state_at_dtypes)
    if isinstance(expr, Scan):
        return expr.slots[0].dtype
    return DType.FP32


def _unwrap_cast(expr: Expr) -> Expr:
    cur = expr
    while isinstance(cur, Unary) and cur.op == "cast":
        cur = cur.x
    return cur


def _index_indirect_depth(idx: IndexExpr) -> int:
    if isinstance(idx, IndirectIndex):
        arg_depths = [_index_indirect_depth(a) for a in idx.args]
        return 1 + (max(arg_depths) if arg_depths else 0)
    if isinstance(idx, (FloorDivIndex, ModIndex)):
        return _index_indirect_depth(idx.expr)
    if isinstance(idx, (AddIndex, MulIndex)):
        return max(_index_indirect_depth(idx.left), _index_indirect_depth(idx.right))
    if isinstance(idx, ValueToIndex):
        depths = [0]
        for node, _ in walk_ast_scoped(idx.expr):
            if isinstance(node, Load):
                depths.append(1 + max((_index_indirect_depth(i) for i in node.indices), default=0))
            elif isinstance(node, IndirectIndex):
                depths.append(_index_indirect_depth(node))
        return max(depths)
    return 0


def _dim_single_axis(idx: IndexExpr) -> Optional[str]:
    simp = simplify_index(idx)
    if isinstance(simp, AxisRef):
        return simp.name
    if isinstance(simp, LinearIndex):
        nz = [(a, c) for a, c in simp.terms if c != 0]
        if len(nz) == 1:
            return nz[0][0]
        return None
    if isinstance(simp, (FloorDivIndex, ModIndex)):
        axes = free_axes_ordered(simp.expr)
        if len(axes) == 1 and _index_indirect_depth(simp) == 0:
            return axes[0]
    return None


def _contiguous_axis_from_unit_index(idx: IndexExpr) -> Optional[str]:
    simp = simplify_index(idx)
    if isinstance(simp, AxisRef):
        return simp.name
    if isinstance(simp, LinearIndex):
        nz = [(a, c) for a, c in simp.terms if c != 0]
        if len(nz) == 1 and abs(nz[0][1]) == 1:
            return nz[0][0]
        return None
    if isinstance(simp, ModIndex):
        return _contiguous_axis_from_unit_index(simp.expr)
    if isinstance(simp, AddIndex):
        # e.g. P * Table[b, t // P] + (t % P): unit stride within block along t!
        c_r = _contiguous_axis_from_unit_index(simp.right)
        if c_r is not None and isinstance(simp.right, ModIndex):
            return c_r
        c_l = _contiguous_axis_from_unit_index(simp.left)
        if c_l is not None and not index_referenced_axes(simp.right):
            return c_l
    return None


def _has_stencil_index(idx: IndexExpr) -> bool:
    simp = simplify_index(idx)
    for node, _ in walk_ast_scoped(simp):
        if isinstance(node, LinearIndex):
            if node.offset != 0:
                return True
            if any(abs(c) > 1 for _, c in node.terms):
                return True
    return False


def _merge_bit_intervals(intervals: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Return canonical sorted disjoint non-empty `[lo, hi)` bit intervals."""
    valid = sorted((lo, hi) for lo, hi in intervals if hi > lo)
    if not valid:
        return []
    merged: List[Tuple[int, int]] = [valid[0]]
    for lo, hi in valid[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            if hi > prev_hi:
                merged[-1] = (prev_lo, hi)
        else:
            merged.append((lo, hi))
    return merged


def _subtract_bit_intervals(
    a_intervals: Sequence[Tuple[int, int]],
    b_intervals: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Compute exact interval set difference `A \\ B` for canonical merged interval lists."""
    if not a_intervals or not b_intervals:
        return list(a_intervals)
    out: List[Tuple[int, int]] = []
    j = 0
    n_b = len(b_intervals)
    for a_lo, a_hi in a_intervals:
        cur = a_lo
        while j < n_b and b_intervals[j][1] <= cur:
            j += 1
        k = j
        while k < n_b and b_intervals[k][0] < a_hi:
            b_lo, b_hi = b_intervals[k]
            if b_lo > cur:
                out.append((cur, min(a_hi, b_lo)))
            cur = max(cur, b_hi)
            if cur >= a_hi:
                break
            k += 1
        if cur < a_hi:
            out.append((cur, a_hi))
    return out


def _intersect_bit_intervals_measure(
    a_intervals: Sequence[Tuple[int, int]],
    span: Tuple[int, int],
) -> int:
    """Return total bits in `a_intervals` intersecting `[span[0], span[1])`."""
    s_lo, s_hi = span
    if s_hi <= s_lo or not a_intervals:
        return 0
    total = 0
    for lo, hi in a_intervals:
        if hi <= s_lo:
            continue
        if lo >= s_hi:
            break
        total += min(hi, s_hi) - max(lo, s_lo)
    return total


def _total_interval_bits(intervals: Sequence[Tuple[int, int]]) -> int:
    return sum(hi - lo for lo, hi in intervals if hi > lo)


def _tensor_layout_non_overlapping(tv: TensorView) -> bool:
    """Return True if distinct coordinates of `tv` map to pairwise disjoint bit intervals."""
    eb = tv.element_bits()
    if eb <= 0:
        return False
    strides = tv.effective_strides_bits()
    active_dims = sorted(
        ((abs(s), ext) for s, ext in zip(strides, tv.shape) if ext > 1),
        key=lambda pair: pair[0],
    )
    req_stride = eb
    for abs_s, ext in active_dims:
        if abs_s < req_stride:
            return False
        req_stride = abs_s * ext
    return True


def _compute_access_bit_footprint(
    tv: TensorView,
    indices: Tuple[IndexExpr, ...],
    idx_class: IndexClass,
    active_axes: Tuple[str, ...],
    active_preds: Tuple[AffinePredicate, ...],
    cur_domain_stats: DomainStats,
    cardinality: Cardinality,
    is_compulsory: bool,
    axis_map: Mapping[str, AxisDecl],
    tensor_map: Mapping[str, TensorView],
) -> Tuple[
    Tuple[Tuple[int, int], ...],
    Optional[Tuple[int, int]],
    Optional[Tuple[int, int, int, int]],
]:
    """Derive exact physical bit intervals, bounding span, and 1D bit progression on `tv.base`."""
    if not is_compulsory or cardinality.lower_bound <= 0 or cur_domain_stats.active_points <= 0:
        return (), None, None

    eb = tv.element_bits()
    if not tv.shape or not indices:
        iv0 = (tv.origin_bits, tv.origin_bits + eb)
        return (iv0,), iv0, None

    simp_indices = tuple(simplify_index(ix) for ix in indices)
    bounds_1d, empty = _clamp_1d_bounds(active_axes, axis_map, active_preds)
    if empty:
        return (), None, None

    strides = tv.effective_strides_bits()
    dim_ivs: List[Tuple[int, int]] = []
    all_strictly_in_bounds = True
    for d, ix in enumerate(simp_indices):
        iv = _static_interval_of_index(ix, bounds_1d, tensor_map)
        if iv is None:
            all_strictly_in_bounds = False
            c_lo, c_hi = 0, tv.shape[d] - 1
        else:
            if iv[0] < 0 or iv[1] >= tv.shape[d]:
                all_strictly_in_bounds = False
            c_lo, c_hi = max(0, iv[0]), min(tv.shape[d] - 1, iv[1])
        if c_lo > c_hi:
            return (), None, None
        dim_ivs.append((c_lo, c_hi))

    min_off = tv.origin_bits + sum(
        (c_lo if s >= 0 else c_hi) * s for (c_lo, c_hi), s in zip(dim_ivs, strides)
    )
    max_off = tv.origin_bits + sum(
        (c_hi if s >= 0 else c_lo) * s for (c_lo, c_hi), s in zip(dim_ivs, strides)
    )
    bounding_span = (min_off, max_off + eb)

    # O(1) exact dense-span proof: non-overlapping layout whose exact distinct bit count fills bounding_span!
    if (
        cardinality.proof == "exact"
        and _tensor_layout_non_overlapping(tv)
        and cardinality.lower_bound * eb == (bounding_span[1] - bounding_span[0])
    ):
        return (bounding_span,), bounding_span, None

    # Enumerate over the coupled axis closure of `simp_indices` (excluding unrelated reuse axes)
    if idx_class in ("affine", "piecewise_quasi_affine"):
        active_set = set(active_axes)
        coupled: Set[str] = set()
        for ix in simp_indices:
            coupled.update(a for a in index_referenced_axes(ix) if a in active_set)
        rel_preds: List[AffinePredicate] = []
        changed = True
        while changed:
            changed = False
            for a in list(coupled):
                decl = axis_map[a]
                if isinstance(decl, SegmentedAxis):
                    for p_ax in decl.parent_axes:
                        if p_ax in active_set and p_ax not in coupled:
                            coupled.add(p_ax)
                            changed = True
            for pred in active_preds:
                p_axes = [ax_n for ax_n, c in pred.terms if c != 0 and ax_n in active_set]
                if any(a in coupled for a in p_axes):
                    if pred not in rel_preds:
                        rel_preds.append(pred)
                        changed = True
                    for a in p_axes:
                        if a not in coupled:
                            coupled.add(a)
                            changed = True

        axis_pos = {a: i for i, a in enumerate(active_axes)}
        c_axes = tuple(sorted(coupled, key=lambda a: axis_pos[a]))
        if not any(isinstance(axis_map[a], SegmentedAxis) for a in c_axes):
            if not c_axes:
                coord0 = tuple(_eval_static_index(ix, {}) for ix in simp_indices)
                if all(0 <= coord0[d] < tv.shape[d] for d in range(len(tv.shape))):
                    off0 = tv.origin_bits + sum(c * s for c, s in zip(coord0, strides))
                    return ((off0, off0 + eb),), (off0, off0 + eb), None
                return (), None, None
            box_vol = math.prod(max(0, bounds_1d[a][1] - bounds_1d[a][0] + 1) for a in c_axes)
            if 0 < box_vol <= 65536:
                c_preds = tuple(
                    p
                    for p in active_preds
                    if all(ax_n in coupled for ax_n, coeff in p.terms if coeff != 0)
                )
                ranges = [range(bounds_1d[a][0], bounds_1d[a][1] + 1) for a in c_axes]
                seen_offs: Set[int] = set()
                for vals in itertools.product(*ranges):
                    env = dict(zip(c_axes, vals))
                    if all(sum(c * env[ax_n] for ax_n, c in p.terms) <= p.rhs for p in c_preds):
                        coord = tuple(_eval_static_index(ix, env) for ix in simp_indices)
                        if all(0 <= coord[d] < tv.shape[d] for d in range(len(tv.shape))):
                            off = tv.origin_bits + sum(c * s for c, s in zip(coord, strides))
                            seen_offs.add(off)
                merged = tuple(_merge_bit_intervals([(off, off + eb) for off in seen_offs]))
                return merged, bounding_span, None

    # Exact O(1) 1D affine bit-offset arithmetic progression over arbitrarily large domains (> 65536):
    # `{lo_off + k * step_bits : 0 <= k < n_pts}` where each element occupies `[off, off + eb)`.
    if (
        cardinality.proof == "exact"
        and eb > 0
        and all_strictly_in_bounds
        and idx_class == "affine"
    ):
        aff_dims: List[Tuple[Dict[str, int], int]] = []
        all_aff_ok = True
        for ix in simp_indices:
            aff = _try_affine_terms(ix)
            if aff is None:
                all_aff_ok = False
                break
            aff_dims.append(aff)
        if all_aff_ok:
            idx_axes = {
                ax_n
                for terms_d, _ in aff_dims
                for ax_n, coeff in terms_d.items()
                if coeff != 0
            }
            if len(idx_axes) == 1:
                sole_ax = next(iter(idx_axes))
                if sole_ax in bounds_1d and not isinstance(axis_map.get(sole_ax), SegmentedAxis):
                    a_lo, a_hi = bounds_1d[sole_ax]
                    n_pts = a_hi - a_lo + 1
                    c_0 = tv.origin_bits + sum(
                        strides[d] * off_d for d, (_, off_d) in enumerate(aff_dims)
                    )
                    alpha = sum(
                        strides[d] * terms_d.get(sole_ax, 0)
                        for d, (terms_d, _) in enumerate(aff_dims)
                    )
                    step_bits = abs(alpha)
                    if (
                        n_pts > 0
                        and step_bits >= eb
                        and cardinality.lower_bound == n_pts
                        and cardinality.upper_bound == n_pts
                    ):
                        off_a = c_0 + alpha * a_lo
                        off_b = c_0 + alpha * a_hi
                        lo_off = min(off_a, off_b)
                        hi_off = max(off_a, off_b)
                        if n_pts == 1 or step_bits == eb:
                            dense_iv = (lo_off, hi_off + eb)
                            return (dense_iv,), dense_iv, None
                        return (), bounding_span, (step_bits, eb, lo_off, hi_off)

    return (), bounding_span, None


def _try_infer_pure_const_dtype(expr: Expr) -> Optional[DType]:
    if isinstance(expr, ConstVal):
        return expr.dtype
    if isinstance(expr, IndexToValue):
        return expr.dtype
    if isinstance(expr, BitExtract):
        return _bit_extract_dtype(expr.bit_width, expr.signed)
    if isinstance(expr, SignExtend):
        return expr.target_dtype
    if isinstance(expr, Unary):
        if expr.op == "cast":
            return expr.out_dtype
        return _try_infer_pure_const_dtype(expr.x)
    if isinstance(expr, Binary):
        if expr.op in ("lt", "le", "eq"):
            return DType.BOOL
        dl = _try_infer_pure_const_dtype(expr.lhs)
        dr = _try_infer_pure_const_dtype(expr.rhs)
        if dl is None or dr is None:
            return None
        if expr.op in ("and", "or", "xor") and dl == DType.BOOL and dr == DType.BOOL:
            return DType.BOOL
        return _promote_dtype(dl, dr)
    if isinstance(expr, Guard):
        dv = _try_infer_pure_const_dtype(expr.value)
        do = _try_infer_pure_const_dtype(expr.otherwise)
        if dv is None or do is None:
            return None
        return _promote_dtype(dv, do)
    return None


def _try_eval_static_const_index(idx: IndexExpr) -> Optional[int]:
    """Evaluate a pure compile-time constant `IndexExpr` matching `spec/interpreter.py`."""
    if isinstance(idx, ConstInt):
        return idx.value
    if isinstance(idx, (AxisRef, IndirectIndex)):
        return None
    if isinstance(idx, LinearIndex):
        return idx.offset if all(c == 0 for _, c in idx.terms) else None
    if isinstance(idx, FloorDivIndex):
        if idx.divisor == 0:
            return None
        sub = _try_eval_static_const_index(idx.expr)
        return (sub // idx.divisor) if sub is not None else None
    if isinstance(idx, ModIndex):
        if idx.modulus == 0:
            return None
        sub = _try_eval_static_const_index(idx.expr)
        return (sub % idx.modulus) if sub is not None else None
    if isinstance(idx, AddIndex):
        vl = _try_eval_static_const_index(idx.left)
        vr = _try_eval_static_const_index(idx.right)
        return (vl + vr) if (vl is not None and vr is not None) else None
    if isinstance(idx, MulIndex):
        vl = _try_eval_static_const_index(idx.left)
        vr = _try_eval_static_const_index(idx.right)
        return (vl * vr) if (vl is not None and vr is not None) else None
    if isinstance(idx, ValueToIndex):
        res = _try_eval_static_const_typed(idx.expr)
        if res is None:
            return None
        sval, dt = res
        if dt.is_integer or dt == DType.BOOL:
            ival = int(sval)
        else:
            fval = float(sval)
            if not math.isfinite(fval):
                return None
            if idx.rounding == "floor":
                ival = math.floor(fval)
            elif idx.rounding == "trunc":
                ival = math.trunc(fval)
            elif idx.rounding == "round":
                ival = int(round(fval))
            else:
                return None
        if idx.lower_bound is not None and ival < idx.lower_bound:
            ival = idx.lower_bound
        if idx.upper_bound is not None and ival > idx.upper_bound:
            ival = idx.upper_bound
        return ival
    return None


def _try_eval_static_const_typed(
    expr: Expr,
) -> Optional[Tuple[Union[int, float, bool], DType]]:
    """Evaluate pure compile-time constant `expr` using exact typed arithmetic & `coerce_scalar`.

    Returns `None` whenever `expr` depends on runtime data/axes or exact target/interpreter typed
    evaluation cannot be guaranteed, so callers conservatively retain both `Guard` branches.
    """
    try:
        if isinstance(expr, ConstVal):
            return coerce_scalar(expr.value, expr.dtype), expr.dtype

        if isinstance(expr, IndexToValue):
            ival = _try_eval_static_const_index(expr.index_expr)
            if ival is None:
                return None
            return coerce_scalar(ival, expr.dtype), expr.dtype

        if isinstance(expr, BitExtract):
            w_res = _try_eval_static_const_typed(expr.word_expr)
            off = _try_eval_static_const_index(expr.bit_offset)
            if w_res is None or off is None:
                return None
            w_val, w_dt = w_res
            if not w_dt.is_integer or off < 0 or off + expr.bit_width > w_dt.bits:
                return None
            w_unsigned = int(w_val) & ((1 << w_dt.bits) - 1)
            raw = (w_unsigned >> off) & ((1 << expr.bit_width) - 1)
            if expr.signed and (raw & (1 << (expr.bit_width - 1))):
                raw -= 1 << expr.bit_width
            out_dt = _bit_extract_dtype(expr.bit_width, expr.signed)
            return coerce_scalar(raw, out_dt), out_dt

        if isinstance(expr, SignExtend):
            v_res = _try_eval_static_const_typed(expr.val_expr)
            if v_res is None:
                return None
            v_val, v_dt = v_res
            if not v_dt.is_integer and v_dt != DType.BOOL:
                return None
            raw = int(v_val) & ((1 << expr.bit_width) - 1)
            if raw & (1 << (expr.bit_width - 1)):
                raw -= 1 << expr.bit_width
            return coerce_scalar(raw, expr.target_dtype), expr.target_dtype

        if isinstance(expr, Unary):
            x_res = _try_eval_static_const_typed(expr.x)
            if x_res is None:
                return None
            x_val, x_dt = x_res
            if expr.op == "cast":
                if expr.out_dtype is None:
                    return None
                return coerce_scalar(x_val, expr.out_dtype), expr.out_dtype
            if expr.op == "neg":
                res_n: Union[int, float] = (-float(x_val)) if x_dt.is_floating else (-int(x_val))
                return coerce_scalar(res_n, x_dt), x_dt
            if expr.op == "abs":
                res_a: Union[int, float] = abs(float(x_val)) if x_dt.is_floating else abs(int(x_val))
                return coerce_scalar(res_a, x_dt), x_dt
            # Elementary transcendental functions (`exp`, `log`, `rsqrt`, `tanh`, `sin`, `cos`, ...)
            # may vary by 1-2 ULPs across hardware SFU implementations: return None conservatively.
            return None

        if isinstance(expr, Binary):
            l_res = _try_eval_static_const_typed(expr.lhs)
            r_res = _try_eval_static_const_typed(expr.rhs)
            if l_res is None or r_res is None:
                return None
            l_val, l_dt = l_res
            r_val, r_dt = r_res

            if expr.op in ("lt", "le", "eq"):
                if l_dt.is_floating or r_dt.is_floating:
                    fl, fr = float(l_val), float(r_val)
                    ans_interp = (
                        (fl < fr)
                        if expr.op == "lt"
                        else ((fl <= fr) if expr.op == "le" else (fl == fr))
                    )
                    prom_dt = _promote_dtype(l_dt, r_dt)
                    pl = float(coerce_scalar(l_val, prom_dt))
                    pr = float(coerce_scalar(r_val, prom_dt))
                    ans_prom = (
                        (pl < pr)
                        if expr.op == "lt"
                        else ((pl <= pr) if expr.op == "le" else (pl == pr))
                    )
                    if ans_interp != ans_prom:
                        return None
                    return bool(ans_interp), DType.BOOL
                il, ir = int(l_val), int(r_val)
                if {l_dt, r_dt} == {DType.INT64, DType.UINT64} and (il < 0 or ir < 0):
                    return None
                ans_i = (
                    (il < ir)
                    if expr.op == "lt"
                    else ((il <= ir) if expr.op == "le" else (il == ir))
                )
                return bool(ans_i), DType.BOOL

            if expr.op in ("and", "or", "xor"):
                if l_dt == DType.BOOL and r_dt == DType.BOOL:
                    bl, br = bool(l_val), bool(r_val)
                    ans_b = (
                        (bl and br)
                        if expr.op == "and"
                        else ((bl or br) if expr.op == "or" else (bl ^ br))
                    )
                    return bool(ans_b), DType.BOOL
                if (l_dt.is_integer or l_dt == DType.BOOL) and (
                    r_dt.is_integer or r_dt == DType.BOOL
                ):
                    out_dt = _promote_dtype(l_dt, r_dt)
                    il, ir = int(l_val), int(r_val)
                    bw = (
                        (il & ir)
                        if expr.op == "and"
                        else ((il | ir) if expr.op == "or" else (il ^ ir))
                    )
                    return coerce_scalar(bw, out_dt), out_dt
                return None

            out_dt = _promote_dtype(l_dt, r_dt)
            if out_dt.is_floating:
                if out_dt not in (DType.FP16, DType.BF16, DType.FP32, DType.FP64):
                    return None
                fl = float(coerce_scalar(l_val, out_dt))
                fr = float(coerce_scalar(r_val, out_dt))
                np_dt = (
                    np.float16
                    if out_dt == DType.FP16
                    else (np.float64 if out_dt == DType.FP64 else np.float32)
                )
                with np.errstate(all="ignore"):
                    nl = np_dt(fl)
                    nr = np_dt(fr)
                    if expr.op == "add":
                        typed_raw = float(np_dt(nl + nr))
                        interp_raw = fl + fr
                    elif expr.op == "sub":
                        typed_raw = float(np_dt(nl - nr))
                        interp_raw = fl - fr
                    elif expr.op == "mul":
                        typed_raw = float(np_dt(nl * nr))
                        interp_raw = fl * fr
                    elif expr.op == "div":
                        typed_raw = float(np_dt(nl / nr))
                        if fr == 0.0:
                            interp_raw = (
                                float("nan")
                                if fl == 0.0
                                else math.copysign(float("inf"), fl * fr)
                            )
                        else:
                            interp_raw = fl / fr
                    elif expr.op == "max":
                        typed_raw = (
                            float("nan")
                            if (math.isnan(fl) or math.isnan(fr))
                            else (fl if fl >= fr else fr)
                        )
                        interp_raw = typed_raw
                    elif expr.op == "min":
                        typed_raw = (
                            float("nan")
                            if (math.isnan(fl) or math.isnan(fr))
                            else (fl if fl <= fr else fr)
                        )
                        interp_raw = typed_raw
                    else:
                        return None
                res_typed = coerce_scalar(typed_raw, out_dt)
                res_interp = coerce_scalar(interp_raw, out_dt)
                ft, fi = float(res_typed), float(res_interp)
                if math.isnan(ft) and math.isnan(fi):
                    return res_typed, out_dt
                if ft != fi or math.copysign(1.0, ft) != math.copysign(1.0, fi):
                    return None
                return res_typed, out_dt

            if out_dt.is_integer or out_dt == DType.BOOL:
                il, ir = int(l_val), int(r_val)
                if (
                    {l_dt, r_dt} == {DType.INT64, DType.UINT64}
                    and expr.op in ("div", "floordiv", "mod", "max", "min")
                    and (il < 0 or ir < 0)
                ):
                    return None
                if expr.op == "add":
                    res_i = il + ir
                elif expr.op == "sub":
                    res_i = il - ir
                elif expr.op == "mul":
                    res_i = il * ir
                elif expr.op == "div":
                    if ir == 0:
                        return None
                    q = abs(il) // abs(ir)
                    res_i = -q if ((il < 0) ^ (ir < 0)) else q
                elif expr.op == "floordiv":
                    if ir == 0:
                        return None
                    res_i = il // ir
                elif expr.op == "mod":
                    if ir == 0:
                        return None
                    res_i = il % ir
                elif expr.op == "max":
                    res_i = max(il, ir)
                elif expr.op == "min":
                    res_i = min(il, ir)
                else:
                    return None
                return coerce_scalar(res_i, out_dt), out_dt
            return None

        if isinstance(expr, Guard):
            c_res = _try_eval_static_const_typed(expr.condition)
            if c_res is None:
                return None
            c_val, _ = c_res
            chosen = expr.value if bool(c_val) else expr.otherwise
            other = expr.otherwise if bool(c_val) else expr.value
            b_res = _try_eval_static_const_typed(chosen)
            if b_res is None:
                return None
            b_val, b_dt = b_res
            o_dt = _try_infer_pure_const_dtype(other)
            out_dt = _promote_dtype(b_dt, o_dt) if o_dt is not None else b_dt
            return coerce_scalar(b_val, out_dt), out_dt
    except (ValueError, OverflowError, ZeroDivisionError, TypeError, IndexError):
        return None
    return None


def _try_eval_static_const_scalar(expr: Expr) -> Tuple[bool, Union[int, float, bool, None]]:
    """Evaluate `expr` with exact typed semantics if it is a pure compile-time constant."""
    res = _try_eval_static_const_typed(expr)
    if res is None:
        return False, None
    return True, res[0]


def _affine_fits_dtype_bounds(
    terms: Mapping[str, int],
    offset: int,
    dt: DType,
    bounds_1d: Optional[Mapping[str, Tuple[int, int]]],
) -> bool:
    """Return True iff `offset + sum(c * a)` cannot overflow `dt` over `bounds_1d`."""
    if not dt.is_integer:
        return False
    if bounds_1d is None:
        if terms:
            return False
        lo = hi = offset
    else:
        lo = offset
        hi = offset
        for ax_n, coeff in terms.items():
            if coeff == 0:
                continue
            if ax_n not in bounds_1d:
                return False
            b_lo, b_hi = bounds_1d[ax_n]
            if coeff > 0:
                lo += coeff * b_lo
                hi += coeff * b_hi
            else:
                lo += coeff * b_hi
                hi += coeff * b_lo
    return dt.int_min <= lo and hi <= dt.int_max


def _try_expr_to_affine_int(
    expr: Expr,
    bounds_1d: Optional[Mapping[str, Tuple[int, int]]] = None,
) -> Optional[Tuple[Dict[str, int], int, DType]]:
    """Extract `(axis -> coeff, offset, dtype)` if `expr` is an overflow-free integer affine expression."""
    if isinstance(expr, Unary) and expr.op == "cast":
        if expr.out_dtype is None or not expr.out_dtype.is_integer:
            return None
        sub = _try_expr_to_affine_int(expr.x, bounds_1d)
        if sub is None:
            return None
        if not _affine_fits_dtype_bounds(sub[0], sub[1], expr.out_dtype, bounds_1d):
            return None
        return sub[0], sub[1], expr.out_dtype
    if isinstance(expr, ConstVal):
        if isinstance(expr.value, bool):
            return {}, (1 if expr.value else 0), DType.BOOL
        if expr.dtype.is_integer:
            c_v = int(coerce_scalar(expr.value, expr.dtype))
            return {}, c_v, expr.dtype
        return None
    if isinstance(expr, IndexToValue):
        if not expr.dtype.is_integer:
            return None
        aff = _try_affine_terms(simplify_index(expr.index_expr))
        if aff is None:
            return None
        if not _affine_fits_dtype_bounds(aff[0], aff[1], expr.dtype, bounds_1d):
            return None
        return aff[0], aff[1], expr.dtype
    if isinstance(expr, Unary) and expr.op == "neg":
        sub = _try_expr_to_affine_int(expr.x, bounds_1d)
        if sub is None or not sub[2].is_integer:
            return None
        neg_t = {k: -v for k, v in sub[0].items()}
        neg_o = -sub[1]
        if not _affine_fits_dtype_bounds(neg_t, neg_o, sub[2], bounds_1d):
            return None
        return neg_t, neg_o, sub[2]
    if isinstance(expr, Binary) and expr.op in ("add", "sub", "mul"):
        al = _try_expr_to_affine_int(expr.lhs, bounds_1d)
        ar = _try_expr_to_affine_int(expr.rhs, bounds_1d)
        if al is None or ar is None:
            return None
        out_dt = _promote_dtype(al[2], ar[2])
        if not out_dt.is_integer:
            return None
        if expr.op in ("add", "sub"):
            sgn = 1 if expr.op == "add" else -1
            out = dict(al[0])
            for k, v in ar[0].items():
                nv = out.get(k, 0) + sgn * v
                if nv == 0:
                    out.pop(k, None)
                else:
                    out[k] = nv
            off_out = al[1] + sgn * ar[1]
            if not _affine_fits_dtype_bounds(out, off_out, out_dt, bounds_1d):
                return None
            return out, off_out, out_dt
        if not al[0]:
            s = al[1]
            mul_t = {} if s == 0 else {k: v * s for k, v in ar[0].items()}
            mul_o = ar[1] * s
            if not _affine_fits_dtype_bounds(mul_t, mul_o, out_dt, bounds_1d):
                return None
            return mul_t, mul_o, out_dt
        if not ar[0]:
            s = ar[1]
            mul_t = {} if s == 0 else {k: v * s for k, v in al[0].items()}
            mul_o = al[1] * s
            if not _affine_fits_dtype_bounds(mul_t, mul_o, out_dt, bounds_1d):
                return None
            return mul_t, mul_o, out_dt
    return None


def _is_guaranteed_bool_expr(expr: Expr) -> bool:
    """Return True if `expr` is structurally guaranteed to evaluate to `DType.BOOL`."""
    if isinstance(expr, ConstVal):
        return expr.dtype == DType.BOOL
    if isinstance(expr, Unary) and expr.op == "cast":
        return expr.out_dtype == DType.BOOL
    if isinstance(expr, Binary):
        if expr.op in ("lt", "le", "eq"):
            return True
        if expr.op in ("and", "or", "xor"):
            return _is_guaranteed_bool_expr(expr.lhs) and _is_guaranteed_bool_expr(expr.rhs)
    if isinstance(expr, Guard):
        return _is_guaranteed_bool_expr(expr.value) and _is_guaranteed_bool_expr(expr.otherwise)
    return False


def _unwrap_bool_cast(expr: Expr) -> Expr:
    cur = expr
    while isinstance(cur, Unary) and cur.op == "cast" and cur.out_dtype == DType.BOOL:
        if not _is_guaranteed_bool_expr(cur.x):
            break
        cur = cur.x
    return cur


def _try_extract_guard_affine_preds(
    cond: Expr,
    bounds_1d: Optional[Mapping[str, Tuple[int, int]]] = None,
) -> Tuple[Optional[Tuple[AffinePredicate, ...]], Optional[Tuple[AffinePredicate, ...]]]:
    """Return `(true_conjunction_preds_or_None, false_conjunction_preds_or_None)` for affine `cond`."""
    cur = _unwrap_bool_cast(cond)
    if isinstance(cur, Binary):
        if cur.op in ("lt", "le", "eq"):
            al = _try_expr_to_affine_int(cur.lhs, bounds_1d)
            ar = _try_expr_to_affine_int(cur.rhs, bounds_1d)
            if al is None or ar is None:
                return None, None
            if {al[2], ar[2]} == {DType.INT64, DType.UINT64}:
                return None, None
            diff: Dict[str, int] = dict(al[0])
            for k, v in ar[0].items():
                nv = diff.get(k, 0) - v
                if nv == 0:
                    diff.pop(k, None)
                else:
                    diff[k] = nv
            rhs_val = ar[1] - al[1]
            terms_pos = tuple(sorted(diff.items()))
            terms_neg = tuple((k, -v) for k, v in terms_pos)
            if cur.op == "le":
                return (
                    (AffinePredicate(terms_pos, rhs_val),),
                    (AffinePredicate(terms_neg, -rhs_val - 1),),
                )
            if cur.op == "lt":
                return (
                    (AffinePredicate(terms_pos, rhs_val - 1),),
                    (AffinePredicate(terms_neg, -rhs_val),),
                )
            # eq: true is convex conjunction (diff <= rhs and -diff <= -rhs); false is non-convex disjunction
            return (
                (AffinePredicate(terms_pos, rhs_val), AffinePredicate(terms_neg, -rhs_val)),
                None,
            )
        if cur.op == "and" and _is_guaranteed_bool_expr(cur.lhs) and _is_guaranteed_bool_expr(cur.rhs):
            tp1, fp1 = _try_extract_guard_affine_preds(cur.lhs, bounds_1d)
            tp2, fp2 = _try_extract_guard_affine_preds(cur.rhs, bounds_1d)
            _ = (fp1, fp2)
            tp = (tp1 + tp2) if (tp1 is not None and tp2 is not None) else None
            return tp, None
        if cur.op == "or" and _is_guaranteed_bool_expr(cur.lhs) and _is_guaranteed_bool_expr(cur.rhs):
            tp1, fp1 = _try_extract_guard_affine_preds(cur.lhs, bounds_1d)
            tp2, fp2 = _try_extract_guard_affine_preds(cur.rhs, bounds_1d)
            _ = (tp1, tp2)
            fp = (fp1 + fp2) if (fp1 is not None and fp2 is not None) else None
            return None, fp
    return None, None


GuardBranchStatus = Literal["always_true", "always_false", "affine_split", "dynamic"]


def _classify_guard_condition(
    cond: Expr,
    cur_axes: Tuple[str, ...],
    cur_preds: Tuple[AffinePredicate, ...],
    cur_stats: DomainStats,
    cur_amap: Mapping[str, AxisDecl],
    global_predicates: Tuple[AffinePredicate, ...],
    binding: Optional[WorkloadBinding],
) -> Tuple[
    GuardBranchStatus,
    Optional[Tuple[AffinePredicate, ...]],
    Optional[Tuple[AffinePredicate, ...]],
]:
    """Statically classify a `Guard.condition` over `(cur_axes, cur_preds)`."""
    is_const, c_val = _try_eval_static_const_scalar(cond)
    if is_const:
        if bool(c_val):
            return "always_true", (), None
        return "always_false", None, ()

    # Handle boolean `and` / `or` combining constant subexpressions with dynamic/affine conditions
    cur = _unwrap_bool_cast(cond)
    if (
        isinstance(cur, Binary)
        and cur.op == "and"
        and _is_guaranteed_bool_expr(cur.lhs)
        and _is_guaranteed_bool_expr(cur.rhs)
    ):
        s_l, tp_l, _ = _classify_guard_condition(
            cur.lhs, cur_axes, cur_preds, cur_stats, cur_amap, global_predicates, binding
        )
        _ = tp_l
        if s_l == "always_false":
            return "always_false", None, ()
        s_r, tp_r, _ = _classify_guard_condition(
            cur.rhs, cur_axes, cur_preds, cur_stats, cur_amap, global_predicates, binding
        )
        _ = tp_r
        if s_r == "always_false":
            return "always_false", None, ()
        if s_l == "always_true":
            return _classify_guard_condition(
                cur.rhs, cur_axes, cur_preds, cur_stats, cur_amap, global_predicates, binding
            )
        if s_r == "always_true":
            return _classify_guard_condition(
                cur.lhs, cur_axes, cur_preds, cur_stats, cur_amap, global_predicates, binding
            )
    elif (
        isinstance(cur, Binary)
        and cur.op == "or"
        and _is_guaranteed_bool_expr(cur.lhs)
        and _is_guaranteed_bool_expr(cur.rhs)
    ):
        s_l, _, fp_l = _classify_guard_condition(
            cur.lhs, cur_axes, cur_preds, cur_stats, cur_amap, global_predicates, binding
        )
        if s_l == "always_true":
            return "always_true", (), None
        s_r, _, fp_r = _classify_guard_condition(
            cur.rhs, cur_axes, cur_preds, cur_stats, cur_amap, global_predicates, binding
        )
        if s_r == "always_true":
            return "always_true", (), None
        if s_l == "always_false":
            return _classify_guard_condition(
                cur.rhs, cur_axes, cur_preds, cur_stats, cur_amap, global_predicates, binding
            )
        if s_r == "always_false":
            return _classify_guard_condition(
                cur.lhs, cur_axes, cur_preds, cur_stats, cur_amap, global_predicates, binding
            )
        _ = (fp_l, fp_r)

    if not _expr_depends_on_runtime_values(cond):
        bounds_1d, empty_dom = _clamp_1d_bounds(
            cur_axes, cur_amap, tuple(global_predicates) + cur_preds
        )
        if not empty_dom:
            tp, fp = _try_extract_guard_affine_preds(cond, bounds_1d)
            ax_set = set(cur_axes)
            if tp is not None and all(all(a in ax_set for a, c in p.terms if c != 0) for p in tp):
                t_stats = analyze_domain(
                    Domain(cur_axes, cur_preds + tp), cur_amap, global_predicates, binding
                )
                if t_stats.active_points == 0:
                    return "always_false", None, (fp if fp is not None else ())
                if (
                    t_stats.cardinality.proof == "exact"
                    and cur_stats.cardinality.proof == "exact"
                    and t_stats.active_points == cur_stats.active_points
                ):
                    return "always_true", tp, None
            else:
                tp = None

            if fp is not None and all(all(a in ax_set for a, c in p.terms if c != 0) for p in fp):
                f_stats = analyze_domain(
                    Domain(cur_axes, cur_preds + fp), cur_amap, global_predicates, binding
                )
                if f_stats.active_points == 0:
                    return "always_true", (tp if tp is not None else ()), None
                if (
                    f_stats.cardinality.proof == "exact"
                    and cur_stats.cardinality.proof == "exact"
                    and f_stats.active_points == cur_stats.active_points
                ):
                    return "always_false", None, fp
            else:
                fp = None

            if tp is not None or fp is not None:
                return "affine_split", tp, fp

    return "dynamic", None, None


def _unconditional_top_load_sigs(expr: Expr) -> Set[Tuple[str, Tuple[IndexExpr, ...]]]:
    """Return `(tensor_name, simplified_indices)` guaranteed to be read whenever `expr` executes."""
    out: Set[Tuple[str, Tuple[IndexExpr, ...]]] = set()

    def _collect_idx(ix: IndexExpr) -> None:
        if isinstance(ix, (FloorDivIndex, ModIndex)):
            _collect_idx(ix.expr)
        elif isinstance(ix, (AddIndex, MulIndex)):
            _collect_idx(ix.left)
            _collect_idx(ix.right)
        elif isinstance(ix, IndirectIndex):
            for a in ix.args:
                _collect_idx(a)
            out.add((ix.table, tuple(simplify_index(a) for a in ix.args)))
        elif isinstance(ix, ValueToIndex):
            out.update(_unconditional_top_load_sigs(ix.expr))

    if isinstance(expr, Load):
        for ix in expr.indices:
            _collect_idx(ix)
        out.add((expr.tensor, tuple(simplify_index(ix) for ix in expr.indices)))
    elif isinstance(expr, (Var, Prev)):
        for ix in expr.indices:
            _collect_idx(ix)
    elif isinstance(expr, StateAt):
        _collect_idx(expr.prefix_length)
        for ix in expr.indices:
            _collect_idx(ix)
    elif isinstance(expr, IndexToValue):
        _collect_idx(expr.index_expr)
    elif isinstance(expr, BitExtract):
        out.update(_unconditional_top_load_sigs(expr.word_expr))
        _collect_idx(expr.bit_offset)
    elif isinstance(expr, SignExtend):
        out.update(_unconditional_top_load_sigs(expr.val_expr))
    elif isinstance(expr, Unary):
        out.update(_unconditional_top_load_sigs(expr.x))
    elif isinstance(expr, Binary):
        out.update(_unconditional_top_load_sigs(expr.lhs))
        out.update(_unconditional_top_load_sigs(expr.rhs))
    elif isinstance(expr, Guard):
        out.update(_unconditional_top_load_sigs(expr.condition))
        is_c, c_v = _try_eval_static_const_scalar(expr.condition)
        if is_c:
            out.update(_unconditional_top_load_sigs(expr.value if bool(c_v) else expr.otherwise))
        else:
            out.update(
                _unconditional_top_load_sigs(expr.value)
                & _unconditional_top_load_sigs(expr.otherwise)
            )
    return out


def _build_access_info(
    tensor_name: str,
    indices: Tuple[IndexExpr, ...],
    role: str,
    active_axes_ordered: Tuple[str, ...],
    active_preds: Tuple[AffinePredicate, ...],
    cur_domain_stats: DomainStats,
    axis_map: Mapping[str, AxisDecl],
    tensor_map: Mapping[str, TensorView],
    multi_offset_stencil: bool,
    under_bit_decode: bool,
    binding: Optional[WorkloadBinding],
    is_compulsory: bool = True,
) -> AccessInfo:
    tv = tensor_map[tensor_name]
    ref_set: Set[str] = set()
    for idx in indices:
        ref_set.update(index_referenced_axes(idx))
    referenced_axes = tuple(a for a in active_axes_ordered if a in ref_set)
    reuse_axes = tuple(a for a in active_axes_ordered if a not in ref_set)
    dim_axis_map = tuple(_dim_single_axis(idx) for idx in indices)
    idx_class = classify_indices(indices, tensor_map)

    depths = [_index_indirect_depth(idx) for idx in indices]
    indirect_depth = max(depths, default=0)
    has_indirect = indirect_depth > 0 or idx_class in (
        "value_dependent_bounded",
        "general_value_dependent",
    )

    has_stencil = multi_offset_stencil or any(_has_stencil_index(idx) for idx in indices)

    divisors: List[int] = []
    for idx in indices:
        for node, _ in walk_ast_scoped(simplify_index(idx)):
            if isinstance(node, FloorDivIndex) and node.divisor not in divisors:
                divisors.append(node.divisor)

    strides_bits = tv.effective_strides_bits()
    eb = tv.element_bits()
    unit_dims = [d for d, s in enumerate(strides_bits) if abs(s) == eb]
    contiguous_axis: Optional[str] = None
    ordered_unit_dims = sorted(unit_dims, key=lambda d: (0 if tv.shape[d] > 1 else 1, d))
    for d in ordered_unit_dims:
        cand = _contiguous_axis_from_unit_index(indices[d])
        if cand is not None:
            contiguous_axis = cand
            break

    varying_strides = [
        abs(strides_bits[d])
        for d, idx in enumerate(indices)
        if strides_bits[d] != 0 and index_referenced_axes(idx)
    ]
    min_axis_stride_bits = min(varying_strides) if varying_strides else None

    alignment_bits = tv.effective_alignment_bits()
    is_bit_decoded = bool(
        under_bit_decode
        or tv.dtype.is_sub_byte
        or (tv.storage_encoding is not None and tv.storage_encoding.is_packed)
    )

    raw_cardinality = compute_access_cardinality(
        tv=tv,
        indices=indices,
        active_axes=active_axes_ordered,
        active_preds=active_preds,
        domain_stats=cur_domain_stats,
        axis_map=axis_map,
        tensor_map=tensor_map,
        binding=binding,
    )

    if is_compulsory:
        cardinality = raw_cardinality
    else:
        # Unproven dynamic guard branch: 0 compulsory lower bound, preserve working-set estimate & upper bound!
        ub_c = raw_cardinality.upper_bound
        cardinality = Cardinality(
            lower_bound=0,
            upper_bound=ub_c,
            estimate=raw_cardinality.estimate,
            proof=("exact" if ub_c == 0 else "bounded"),
        )

    bit_intervals, bit_span, bit_prog = _compute_access_bit_footprint(
        tv=tv,
        indices=indices,
        idx_class=idx_class,
        active_axes=active_axes_ordered,
        active_preds=active_preds,
        cur_domain_stats=cur_domain_stats,
        cardinality=cardinality,
        is_compulsory=is_compulsory,
        axis_map=axis_map,
        tensor_map=tensor_map,
    )

    return AccessInfo(
        tensor_name=tensor_name,
        role=role,
        referenced_axes=referenced_axes,
        reuse_axes=reuse_axes,
        dim_axis_map=dim_axis_map,
        index_class=idx_class,
        has_indirect=has_indirect,
        indirect_depth=indirect_depth,
        has_stencil=has_stencil,
        grouped_divisors=tuple(divisors),
        is_bit_decoded=is_bit_decoded,
        contiguous_axis=contiguous_axis,
        min_axis_stride_bits=min_axis_stride_bits,
        alignment_bits=alignment_bits,
        cardinality=cardinality,
        distinct_elements=int(round(cardinality.estimate)),
        total_access_points=cur_domain_stats.active_points,
        elem_dtype=tv.dtype,
        is_compulsory=is_compulsory,
        compulsory_bit_intervals=bit_intervals,
        bounding_bit_span=bit_span,
        compulsory_bit_progression=bit_prog,
    )


def _walk_live_expr_nodes(
    root_expr: Expr,
    root_axes: Tuple[str, ...],
    root_preds: Tuple[AffinePredicate, ...],
    root_stats: DomainStats,
    axis_map: Mapping[str, AxisDecl],
    global_predicates: Tuple[AffinePredicate, ...],
    binding: Optional[WorkloadBinding],
) -> List[Union[Expr, IndexExpr]]:
    """Collect live AST Expr/IndexExpr nodes while pruning statically dead `Guard` branches."""
    visited: List[Union[Expr, IndexExpr]] = []
    if root_stats.active_points == 0:
        return visited

    def _w_idx(
        ix: IndexExpr,
        c_axes: Tuple[str, ...],
        c_preds: Tuple[AffinePredicate, ...],
        c_stats: DomainStats,
        c_amap: Mapping[str, AxisDecl],
    ) -> None:
        visited.append(ix)
        if isinstance(ix, (FloorDivIndex, ModIndex)):
            _w_idx(ix.expr, c_axes, c_preds, c_stats, c_amap)
        elif isinstance(ix, (AddIndex, MulIndex)):
            _w_idx(ix.left, c_axes, c_preds, c_stats, c_amap)
            _w_idx(ix.right, c_axes, c_preds, c_stats, c_amap)
        elif isinstance(ix, IndirectIndex):
            for a in ix.args:
                _w_idx(a, c_axes, c_preds, c_stats, c_amap)
        elif isinstance(ix, ValueToIndex):
            _w_expr(ix.expr, c_axes, c_preds, c_stats, c_amap)

    def _w_expr(
        e: Expr,
        c_axes: Tuple[str, ...],
        c_preds: Tuple[AffinePredicate, ...],
        c_stats: DomainStats,
        c_amap: Mapping[str, AxisDecl],
    ) -> None:
        if c_stats.active_points == 0:
            return
        visited.append(e)
        if isinstance(e, (Load, Var, Prev)):
            for ix in e.indices:
                _w_idx(ix, c_axes, c_preds, c_stats, c_amap)
        elif isinstance(e, StateAt):
            _w_idx(e.prefix_length, c_axes, c_preds, c_stats, c_amap)
            for ix in e.indices:
                _w_idx(ix, c_axes, c_preds, c_stats, c_amap)
        elif isinstance(e, IndexToValue):
            _w_idx(e.index_expr, c_axes, c_preds, c_stats, c_amap)
        elif isinstance(e, BitExtract):
            _w_expr(e.word_expr, c_axes, c_preds, c_stats, c_amap)
            _w_idx(e.bit_offset, c_axes, c_preds, c_stats, c_amap)
        elif isinstance(e, SignExtend):
            _w_expr(e.val_expr, c_axes, c_preds, c_stats, c_amap)
        elif isinstance(e, Unary):
            _w_expr(e.x, c_axes, c_preds, c_stats, c_amap)
        elif isinstance(e, Binary):
            _w_expr(e.lhs, c_axes, c_preds, c_stats, c_amap)
            _w_expr(e.rhs, c_axes, c_preds, c_stats, c_amap)
        elif isinstance(e, Guard):
            _w_expr(e.condition, c_axes, c_preds, c_stats, c_amap)
            g_status, tp, fp = _classify_guard_condition(
                e.condition, c_axes, c_preds, c_stats, c_amap, global_predicates, binding
            )
            if g_status == "always_true":
                _w_expr(e.value, c_axes, c_preds, c_stats, c_amap)
            elif g_status == "always_false":
                _w_expr(e.otherwise, c_axes, c_preds, c_stats, c_amap)
            elif g_status == "affine_split":
                t_p = (c_preds + tp) if tp is not None else c_preds
                t_s = (
                    analyze_domain(Domain(c_axes, t_p), c_amap, global_predicates, binding)
                    if tp is not None
                    else c_stats
                )
                _w_expr(e.value, c_axes, t_p, t_s, c_amap)
                f_p = (c_preds + fp) if fp is not None else c_preds
                f_s = (
                    analyze_domain(Domain(c_axes, f_p), c_amap, global_predicates, binding)
                    if fp is not None
                    else c_stats
                )
                _w_expr(e.otherwise, c_axes, f_p, f_s, c_amap)
            else:
                _w_expr(e.value, c_axes, c_preds, c_stats, c_amap)
                _w_expr(e.otherwise, c_axes, c_preds, c_stats, c_amap)
        elif isinstance(e, Fold):
            if e.init is not None:
                _w_expr(e.init, c_axes, c_preds, c_stats, c_amap)
            n_ax = c_axes + e.axes
            n_pr = c_preds + e.predicates
            n_st = analyze_domain(Domain(n_ax, n_pr), c_amap, global_predicates, binding)
            _w_expr(e.expr, n_ax, n_pr, n_st, c_amap)
        elif isinstance(e, Scan):
            for slot in e.slots:
                loc_amap = dict(c_amap)
                for sa in slot.axes:
                    loc_amap[sa.name] = sa
                s_ax = tuple(sa.name for sa in slot.axes)
                i_ax = c_axes + s_ax
                i_st = analyze_domain(Domain(i_ax, c_preds), loc_amap, global_predicates, binding)
                _w_expr(slot.initial, i_ax, c_preds, i_st, loc_amap)
                tr_ax = c_axes + (e.axis,) + s_ax
                tr_pr = c_preds + e.predicates
                tr_st = analyze_domain(Domain(tr_ax, tr_pr), loc_amap, global_predicates, binding)
                _w_expr(slot.transition, tr_ax, tr_pr, tr_st, loc_amap)

    _w_expr(root_expr, root_axes, root_preds, root_stats, axis_map)
    return visited


def analyze_accesses(
    stmt: Statement,
    domain_stats: DomainStats,
    axis_map: Mapping[str, AxisDecl],
    tensor_map: Mapping[str, TensorView],
    global_predicates: Tuple[AffinePredicate, ...] = (),
    binding: Optional[WorkloadBinding] = None,
) -> Tuple[AccessInfo, ...]:
    """Extract target-independent AccessInfo descriptors across all live mutual Expr/IndexExpr sites."""
    if isinstance(stmt, Collective):
        return ()

    stmt_domain = stmt.domain
    live_nodes = _walk_live_expr_nodes(
        stmt.expr,
        stmt_domain.axes,
        stmt_domain.predicates,
        domain_stats,
        axis_map,
        global_predicates,
        binding,
    )
    site_signatures: Dict[str, Set[Tuple[IndexExpr, ...]]] = {}
    for node in live_nodes:
        if isinstance(node, Load):
            site_signatures.setdefault(node.tensor, set()).add(node.indices)
    multi_stencil_tensors = {t for t, sigs in site_signatures.items() if len(sigs) > 1}

    accesses: List[AccessInfo] = []

    def _walk_idx_accesses(
        idx: IndexExpr,
        cur_axes: Tuple[str, ...],
        cur_preds: Tuple[AffinePredicate, ...],
        cur_stats: DomainStats,
        cur_axis_map: Mapping[str, AxisDecl],
        compulsory_ctx: bool,
        shared_both_branches: Optional[Set[Tuple[str, Tuple[IndexExpr, ...]]]],
    ) -> None:
        if isinstance(idx, (FloorDivIndex, ModIndex)):
            _walk_idx_accesses(
                idx.expr, cur_axes, cur_preds, cur_stats, cur_axis_map, compulsory_ctx, shared_both_branches
            )
        elif isinstance(idx, (AddIndex, MulIndex)):
            _walk_idx_accesses(
                idx.left, cur_axes, cur_preds, cur_stats, cur_axis_map, compulsory_ctx, shared_both_branches
            )
            _walk_idx_accesses(
                idx.right, cur_axes, cur_preds, cur_stats, cur_axis_map, compulsory_ctx, shared_both_branches
            )
        elif isinstance(idx, IndirectIndex):
            for a in idx.args:
                _walk_idx_accesses(
                    a, cur_axes, cur_preds, cur_stats, cur_axis_map, compulsory_ctx, shared_both_branches
                )
            sig = (idx.table, tuple(simplify_index(a) for a in idx.args))
            eff_comp = compulsory_ctx or (shared_both_branches is not None and sig in shared_both_branches)
            accesses.append(
                _build_access_info(
                    tensor_name=idx.table,
                    indices=idx.args,
                    role="indirect_table",
                    active_axes_ordered=cur_axes,
                    active_preds=tuple(global_predicates) + cur_preds,
                    cur_domain_stats=cur_stats,
                    axis_map=cur_axis_map,
                    tensor_map=tensor_map,
                    multi_offset_stencil=False,
                    under_bit_decode=False,
                    binding=binding,
                    is_compulsory=eff_comp,
                )
            )
        elif isinstance(idx, ValueToIndex):
            _walk_expr_accesses(
                idx.expr, cur_axes, cur_preds, cur_stats, cur_axis_map, False, compulsory_ctx, shared_both_branches
            )

    def _walk_expr_accesses(
        expr: Expr,
        cur_axes: Tuple[str, ...],
        cur_preds: Tuple[AffinePredicate, ...],
        cur_stats: DomainStats,
        cur_axis_map: Mapping[str, AxisDecl],
        bit_decode_ctx: bool,
        compulsory_ctx: bool,
        shared_both_branches: Optional[Set[Tuple[str, Tuple[IndexExpr, ...]]]],
    ) -> None:
        if cur_stats.active_points == 0:
            return
        if isinstance(expr, Load):
            for ix in expr.indices:
                _walk_idx_accesses(
                    ix, cur_axes, cur_preds, cur_stats, cur_axis_map, compulsory_ctx, shared_both_branches
                )
            sig = (expr.tensor, tuple(simplify_index(ix) for ix in expr.indices))
            eff_comp = compulsory_ctx or (shared_both_branches is not None and sig in shared_both_branches)
            accesses.append(
                _build_access_info(
                    tensor_name=expr.tensor,
                    indices=expr.indices,
                    role="read",
                    active_axes_ordered=cur_axes,
                    active_preds=tuple(global_predicates) + cur_preds,
                    cur_domain_stats=cur_stats,
                    axis_map=cur_axis_map,
                    tensor_map=tensor_map,
                    multi_offset_stencil=(expr.tensor in multi_stencil_tensors),
                    under_bit_decode=bit_decode_ctx,
                    binding=binding,
                    is_compulsory=eff_comp,
                )
            )
            return
        if isinstance(expr, (Var, Prev)):
            for ix in expr.indices:
                _walk_idx_accesses(
                    ix, cur_axes, cur_preds, cur_stats, cur_axis_map, compulsory_ctx, shared_both_branches
                )
            return
        if isinstance(expr, StateAt):
            _walk_idx_accesses(
                expr.prefix_length, cur_axes, cur_preds, cur_stats, cur_axis_map, compulsory_ctx, shared_both_branches
            )
            for ix in expr.indices:
                _walk_idx_accesses(
                    ix, cur_axes, cur_preds, cur_stats, cur_axis_map, compulsory_ctx, shared_both_branches
                )
            return
        if isinstance(expr, ConstVal):
            return
        if isinstance(expr, IndexToValue):
            _walk_idx_accesses(
                expr.index_expr, cur_axes, cur_preds, cur_stats, cur_axis_map, compulsory_ctx, shared_both_branches
            )
            return
        if isinstance(expr, BitExtract):
            _walk_expr_accesses(
                expr.word_expr, cur_axes, cur_preds, cur_stats, cur_axis_map, True, compulsory_ctx, shared_both_branches
            )
            _walk_idx_accesses(
                expr.bit_offset, cur_axes, cur_preds, cur_stats, cur_axis_map, compulsory_ctx, shared_both_branches
            )
            return
        if isinstance(expr, SignExtend):
            _walk_expr_accesses(
                expr.val_expr, cur_axes, cur_preds, cur_stats, cur_axis_map, True, compulsory_ctx, shared_both_branches
            )
            return
        if isinstance(expr, Unary):
            _walk_expr_accesses(
                expr.x, cur_axes, cur_preds, cur_stats, cur_axis_map, bit_decode_ctx, compulsory_ctx, shared_both_branches
            )
            return
        if isinstance(expr, Binary):
            _walk_expr_accesses(
                expr.lhs, cur_axes, cur_preds, cur_stats, cur_axis_map, bit_decode_ctx, compulsory_ctx, shared_both_branches
            )
            _walk_expr_accesses(
                expr.rhs, cur_axes, cur_preds, cur_stats, cur_axis_map, bit_decode_ctx, compulsory_ctx, shared_both_branches
            )
            return
        if isinstance(expr, Guard):
            _walk_expr_accesses(
                expr.condition, cur_axes, cur_preds, cur_stats, cur_axis_map, False, compulsory_ctx, shared_both_branches
            )
            g_status, tp, fp = _classify_guard_condition(
                expr.condition, cur_axes, cur_preds, cur_stats, cur_axis_map, global_predicates, binding
            )
            if g_status == "always_true":
                # Lazy Guard: false_expr is statically dead — do NOT emit any reads from otherwise!
                _walk_expr_accesses(
                    expr.value,
                    cur_axes,
                    cur_preds,
                    cur_stats,
                    cur_axis_map,
                    bit_decode_ctx,
                    compulsory_ctx,
                    shared_both_branches,
                )
                return
            if g_status == "always_false":
                # Lazy Guard: true_expr is statically dead — do NOT emit any reads from value!
                _walk_expr_accesses(
                    expr.otherwise,
                    cur_axes,
                    cur_preds,
                    cur_stats,
                    cur_axis_map,
                    bit_decode_ctx,
                    compulsory_ctx,
                    shared_both_branches,
                )
                return
            if g_status == "affine_split":
                if tp is not None:
                    t_preds = cur_preds + tp
                    t_stats = analyze_domain(Domain(cur_axes, t_preds), cur_axis_map, global_predicates, binding)
                    _walk_expr_accesses(
                        expr.value,
                        cur_axes,
                        t_preds,
                        t_stats,
                        cur_axis_map,
                        bit_decode_ctx,
                        compulsory_ctx,
                        shared_both_branches,
                    )
                else:
                    _walk_expr_accesses(
                        expr.value,
                        cur_axes,
                        cur_preds,
                        cur_stats,
                        cur_axis_map,
                        bit_decode_ctx,
                        False,
                        None,
                    )
                if fp is not None:
                    f_preds = cur_preds + fp
                    f_stats = analyze_domain(Domain(cur_axes, f_preds), cur_axis_map, global_predicates, binding)
                    _walk_expr_accesses(
                        expr.otherwise,
                        cur_axes,
                        f_preds,
                        f_stats,
                        cur_axis_map,
                        bit_decode_ctx,
                        compulsory_ctx,
                        shared_both_branches,
                    )
                else:
                    _walk_expr_accesses(
                        expr.otherwise,
                        cur_axes,
                        cur_preds,
                        cur_stats,
                        cur_axis_map,
                        bit_decode_ctx,
                        False,
                        None,
                    )
                return

            # Runtime dynamic guard: branch reads are conservative (not compulsory) unless unconditionally in BOTH branches
            common_sigs: Optional[Set[Tuple[str, Tuple[IndexExpr, ...]]]] = None
            if compulsory_ctx:
                common_sigs = _unconditional_top_load_sigs(expr.value) & _unconditional_top_load_sigs(expr.otherwise)
            _walk_expr_accesses(
                expr.value, cur_axes, cur_preds, cur_stats, cur_axis_map, bit_decode_ctx, False, common_sigs
            )
            _walk_expr_accesses(
                expr.otherwise, cur_axes, cur_preds, cur_stats, cur_axis_map, bit_decode_ctx, False, common_sigs
            )
            return
        if isinstance(expr, Fold):
            if expr.init is not None:
                _walk_expr_accesses(
                    expr.init, cur_axes, cur_preds, cur_stats, cur_axis_map, bit_decode_ctx, compulsory_ctx, shared_both_branches
                )
            next_axes = cur_axes + expr.axes
            next_preds = cur_preds + expr.predicates
            next_stats = analyze_domain(Domain(next_axes, next_preds), cur_axis_map, global_predicates, binding)
            _walk_expr_accesses(
                expr.expr, next_axes, next_preds, next_stats, cur_axis_map, bit_decode_ctx, compulsory_ctx, None
            )
            return
        if isinstance(expr, Scan):
            for slot in expr.slots:
                local_amap = dict(cur_axis_map)
                for sa in slot.axes:
                    local_amap[sa.name] = sa
                slot_ax_names = tuple(sa.name for sa in slot.axes)
                init_axes = cur_axes + slot_ax_names
                init_stats = analyze_domain(Domain(init_axes, cur_preds), local_amap, global_predicates, binding)
                _walk_expr_accesses(slot.initial, init_axes, cur_preds, init_stats, local_amap, False, compulsory_ctx, None)

                trans_axes = cur_axes + (expr.axis,) + slot_ax_names
                trans_preds = cur_preds + expr.predicates
                trans_stats = analyze_domain(Domain(trans_axes, trans_preds), local_amap, global_predicates, binding)
                _walk_expr_accesses(
                    slot.transition, trans_axes, trans_preds, trans_stats, local_amap, False, compulsory_ctx, None
                )
            return

    _walk_expr_accesses(
        stmt.expr, stmt_domain.axes, stmt_domain.predicates, domain_stats, axis_map, False, True, None
    )

    if isinstance(stmt, (StoreOutput, Update)) and domain_stats.active_points > 0:
        for ix in stmt.indices:
            _walk_idx_accesses(ix, stmt_domain.axes, stmt_domain.predicates, domain_stats, axis_map, True, None)
        t_name = stmt.tensor if isinstance(stmt, StoreOutput) else stmt.target
        w_role = "write" if isinstance(stmt, StoreOutput) else "update"
        accesses.append(
            _build_access_info(
                tensor_name=t_name,
                indices=stmt.indices,
                role=w_role,
                active_axes_ordered=stmt_domain.axes,
                active_preds=tuple(global_predicates) + stmt_domain.predicates,
                cur_domain_stats=domain_stats,
                axis_map=axis_map,
                tensor_map=tensor_map,
                multi_offset_stencil=False,
                under_bit_decode=False,
                binding=binding,
                is_compulsory=True,
            )
        )

    return tuple(accesses)


# ---------------------------------------------------------------------------
# Bilinear Contraction Analysis (Supporting Indirect, Bit-Decoded, & Segmented)
# ---------------------------------------------------------------------------


def _flatten_mul_factors(expr: Expr) -> List[Expr]:
    cur = _unwrap_cast(expr)
    if isinstance(cur, Binary) and cur.op == "mul":
        return _flatten_mul_factors(cur.lhs) + _flatten_mul_factors(cur.rhs)
    return [expr]


def _rebuild_mul(factors: Sequence[Expr]) -> Expr:
    assert factors
    acc = factors[0]
    for f in factors[1:]:
        acc = Binary("mul", acc, f)
    return acc


def _expr_refs_ordered(expr: Expr) -> Tuple[str, ...]:
    refs: List[str] = []
    for node, _ in walk_ast_scoped(expr):
        name: Optional[str] = None
        if isinstance(node, Load):
            name = node.tensor
        elif isinstance(node, Var):
            name = node.name
        elif isinstance(node, StateAt):
            name = node.scan_ref
        if name is not None and name not in refs:
            refs.append(name)
    return tuple(refs)


def _expr_access_class(
    expr: Expr,
    tensor_map: Mapping[str, TensorView],
    var_access_classes: Mapping[str, IndexClass],
) -> IndexClass:
    classes: List[IndexClass] = ["affine"]
    for node, _ in walk_ast_scoped(expr):
        if isinstance(node, Load):
            classes.append(classify_indices(node.indices, tensor_map, var_access_classes))
        elif isinstance(node, Var):
            classes.append(classify_indices(node.indices, tensor_map, var_access_classes))
            classes.append(var_access_classes.get(node.name, "affine"))
        elif isinstance(node, StateAt):
            classes.append(classify_index(node.prefix_length, tensor_map, var_access_classes))
            classes.append(classify_indices(node.indices, tensor_map, var_access_classes))
    return _join_index_classes(classes)


def _expr_is_bit_decoded(
    expr: Expr,
    tensor_map: Mapping[str, TensorView],
    var_is_bit_decoded: Mapping[str, bool],
) -> bool:
    for node, _ in walk_ast_scoped(expr):
        if isinstance(node, (BitExtract, SignExtend)):
            return True
        if isinstance(node, Load):
            tv = tensor_map[node.tensor]
            if tv.dtype.is_sub_byte or (
                tv.storage_encoding is not None and tv.storage_encoding.is_packed
            ):
                return True
        if isinstance(node, Var) and var_is_bit_decoded.get(node.name, False):
            return True
    return False


def _compute_decoded_operand_distinct_elements(
    lhs_expr: Expr,
    rhs_expr: Expr,
    all_con_axes: Tuple[str, ...],
    all_con_preds: Tuple[AffinePredicate, ...],
    full_stats: DomainStats,
    axis_map: Mapping[str, AxisDecl],
    tensor_map: Mapping[str, TensorView],
    var_dtypes: Mapping[str, DType],
    var_shapes: Mapping[str, Tuple[int, ...]],
    var_is_bit_decoded: Mapping[str, bool],
    shard_divisors: Mapping[str, int],
    binding: Optional[WorkloadBinding],
) -> Tuple[Tuple[str, int], ...]:
    """Compute distinct decoded element count `|decoded_domain|` for each bit-decoded operand.

    Groups distinct `BitExtract` expressions by `(tensor_name, bit_slice_signature)` and sums
    distinct decoded domains across distinct bit slices of the same storage word rather than
    taking `max(distinct_count)` per tensor name.
    """
    if full_stats.active_points == 0:
        return ()

    order_names: List[str] = []
    bit_extract_word_loads: Set[int] = set()
    # tensor_name -> list of unique `(raw_word_indices, raw_bit_offset, simp_word_indices, simp_bit_offset, bit_width, signed)`
    be_specs_by_tensor: Dict[
        str,
        List[
            Tuple[
                Tuple[IndexExpr, ...],
                IndexExpr,
                Tuple[IndexExpr, ...],
                IndexExpr,
                int,
                bool,
            ]
        ],
    ] = {}
    seen_be_sigs: Set[Tuple[str, Tuple[IndexExpr, ...], IndexExpr, int, bool]] = set()
    non_be_max_by_name: Dict[str, int] = {}

    def _touch_name(name: str) -> None:
        if name not in order_names:
            order_names.append(name)

    def _collect_side(side_e: Expr) -> None:
        for node, _ in walk_ast_scoped(side_e):
            if isinstance(node, BitExtract):
                w_u = _unwrap_cast(node.word_expr)
                if isinstance(w_u, Load):
                    bit_extract_word_loads.add(id(w_u))
                    _touch_name(w_u.tensor)
                    simp_w_ix = tuple(simplify_index(ix) for ix in w_u.indices)
                    simp_b_off = simplify_index(node.bit_offset)
                    full_sig = (
                        w_u.tensor,
                        simp_w_ix,
                        simp_b_off,
                        int(node.bit_width),
                        bool(node.signed),
                    )
                    if full_sig not in seen_be_sigs:
                        seen_be_sigs.add(full_sig)
                        be_specs_by_tensor.setdefault(w_u.tensor, []).append(
                            (
                                w_u.indices,
                                node.bit_offset,
                                simp_w_ix,
                                simp_b_off,
                                int(node.bit_width),
                                bool(node.signed),
                            )
                        )

        for node, _ in walk_ast_scoped(side_e):
            if isinstance(node, Load) and id(node) not in bit_extract_word_loads:
                tv = tensor_map[node.tensor]
                is_packed = tv.storage_encoding is not None and tv.storage_encoding.is_packed
                if tv.dtype.is_sub_byte or is_packed:
                    _touch_name(node.tensor)
                    card = compute_access_cardinality(
                        tv=tv,
                        indices=node.indices,
                        active_axes=all_con_axes,
                        active_preds=all_con_preds,
                        domain_stats=full_stats,
                        axis_map=axis_map,
                        tensor_map=tensor_map,
                        binding=binding,
                    )
                    mult = (
                        tv.storage_encoding.elements_per_word
                        if (is_packed and tv.storage_encoding is not None)
                        else 1
                    )
                    ref_ax = {a for ix in node.indices for a in index_referenced_axes(ix)}
                    s_div = max(
                        1,
                        math.prod(shard_divisors.get(a, 1) for a in all_con_axes if a in ref_ax),
                    )
                    cnt = _ceil_div(int(round(card.estimate)) * mult, s_div)
                    if cnt > non_be_max_by_name.get(node.tensor, 0):
                        non_be_max_by_name[node.tensor] = cnt
            elif isinstance(node, Var) and var_is_bit_decoded.get(node.name, False):
                v_shape = var_shapes.get(node.name)
                if v_shape is not None:
                    _touch_name(node.name)
                    virt_v = TensorView(
                        name=node.name,
                        shape=v_shape,
                        dtype=var_dtypes.get(node.name, DType.FP32),
                        role="input",
                    )
                    card = compute_access_cardinality(
                        tv=virt_v,
                        indices=node.indices,
                        active_axes=all_con_axes,
                        active_preds=all_con_preds,
                        domain_stats=full_stats,
                        axis_map=axis_map,
                        tensor_map=tensor_map,
                        binding=binding,
                    )
                    ref_ax = {a for ix in node.indices for a in index_referenced_axes(ix)}
                    s_div = max(
                        1,
                        math.prod(shard_divisors.get(a, 1) for a in all_con_axes if a in ref_ax),
                    )
                    cnt = _ceil_div(int(round(card.estimate)), s_div)
                    if cnt > non_be_max_by_name.get(node.name, 0):
                        non_be_max_by_name[node.name] = cnt

    _collect_side(lhs_expr)
    _collect_side(rhs_expr)

    bounds_1d, empty_dom = _clamp_1d_bounds(all_con_axes, axis_map, all_con_preds)
    if empty_dom:
        return ()
    active_set = set(all_con_axes)
    axis_pos = {a: i for i, a in enumerate(all_con_axes)}

    results: Dict[str, int] = dict(non_be_max_by_name)
    for t_name, specs in be_specs_by_tensor.items():
        tv = tensor_map[t_name]
        word_bits = max(1, tv.dtype.bits)

        # Try exact finite set union of `(word_coord, bit_off, bit_width, signed)` when coupled volume <= 65536
        exact_union_cnt: Optional[int] = None
        all_ixs: List[IndexExpr] = []
        for _, _, sw_ix, sb_off, _, _ in specs:
            all_ixs.extend(sw_ix)
            all_ixs.append(sb_off)
        if classify_indices(tuple(all_ixs), tensor_map) in ("affine", "piecewise_quasi_affine"):
            coupled: Set[str] = {
                a for ix in all_ixs for a in index_referenced_axes(ix) if a in active_set
            }
            changed = True
            while changed:
                changed = False
                for a in list(coupled):
                    decl = axis_map[a]
                    if isinstance(decl, SegmentedAxis):
                        for p_ax in decl.parent_axes:
                            if p_ax in active_set and p_ax not in coupled:
                                coupled.add(p_ax)
                                changed = True
                for pred in all_con_preds:
                    p_axes = [ax_n for ax_n, c in pred.terms if c != 0 and ax_n in active_set]
                    if any(a in coupled for a in p_axes):
                        for a in p_axes:
                            if a not in coupled:
                                coupled.add(a)
                                changed = True
            c_axes = tuple(sorted(coupled, key=lambda a: axis_pos[a]))
            if not any(isinstance(axis_map[a], SegmentedAxis) for a in c_axes):
                box_vol = (
                    math.prod(max(0, bounds_1d[a][1] - bounds_1d[a][0] + 1) for a in c_axes)
                    if c_axes
                    else 1
                )
                if 0 < box_vol <= 65536:
                    c_preds = tuple(
                        p
                        for p in all_con_preds
                        if all(ax_n in coupled for ax_n, coeff in p.terms if coeff != 0)
                    )
                    ranges = [range(bounds_1d[a][0], bounds_1d[a][1] + 1) for a in c_axes]
                    seen_slices: Set[Tuple[Tuple[int, ...], int, int, bool]] = set()
                    for vals in (itertools.product(*ranges) if c_axes else [()]):
                        env = dict(zip(c_axes, vals)) if c_axes else {}
                        if all(
                            sum(c * env[ax_n] for ax_n, c in p.terms) <= p.rhs for p in c_preds
                        ):
                            for _, _, sw_ix, sb_off, bw, sgn in specs:
                                w_coord = tuple(_eval_static_index(ix, env) for ix in sw_ix)
                                b_off_v = _eval_static_index(sb_off, env)
                                if (
                                    all(0 <= w_coord[d] < tv.shape[d] for d in range(len(tv.shape)))
                                    and 0 <= b_off_v
                                    and b_off_v + bw <= word_bits
                                ):
                                    seen_slices.add((w_coord, b_off_v, bw, sgn))
                    ref_all = {a for ix in all_ixs for a in index_referenced_axes(ix)}
                    s_div = max(
                        1,
                        math.prod(shard_divisors.get(a, 1) for a in all_con_axes if a in ref_all),
                    )
                    exact_union_cnt = _ceil_div(len(seen_slices), s_div)

        if exact_union_cnt is not None:
            be_total = exact_union_cnt
        else:
            # Large domain (> 65536): group by `(bit_slice_signature)` = `(simp_bit_offset, bit_width, signed)`
            # and sum distinct decoded elements across distinct bit slices of the storage tensor!
            by_slice_sig: Dict[
                Tuple[IndexExpr, int, bool],
                List[Tuple[Tuple[IndexExpr, ...], IndexExpr]],
            ] = {}
            for raw_w_ix, raw_b_off, _, sb_off, bw, sgn in specs:
                by_slice_sig.setdefault((sb_off, bw, sgn), []).append((raw_w_ix, raw_b_off))

            virt_tv = TensorView(
                name=t_name,
                shape=tv.shape + (word_bits,),
                dtype=DType.UINT8,
                role="input",
            )
            be_total = 0
            for slice_sig, group_entries in by_slice_sig.items():
                _ = slice_sig
                # Within the exact same bit-slice signature, take max across shifted word indices
                # (or exact single count when unique) so identical bit slices aren't overcounted,
                # then sum across distinct bit-slice signatures!
                slice_cnt = 0
                for raw_w_ix, raw_b_off in group_entries:
                    virt_indices = raw_w_ix + (raw_b_off,)
                    card = compute_access_cardinality(
                        tv=virt_tv,
                        indices=virt_indices,
                        active_axes=all_con_axes,
                        active_preds=all_con_preds,
                        domain_stats=full_stats,
                        axis_map=axis_map,
                        tensor_map=tensor_map,
                        binding=binding,
                    )
                    ref_ax = {a for ix in virt_indices for a in index_referenced_axes(ix)}
                    s_div = max(
                        1,
                        math.prod(shard_divisors.get(a, 1) for a in all_con_axes if a in ref_ax),
                    )
                    c_est = _ceil_div(int(round(card.estimate)), s_div)
                    if c_est > slice_cnt:
                        slice_cnt = c_est
                be_total += slice_cnt

        results[t_name] = results.get(t_name, 0) + be_total

    return tuple((nm, results[nm]) for nm in order_names if results.get(nm, 0) > 0)


def _compute_hoisted_contraction_ops(
    lhs_unwrapped: Expr,
    rhs_unwrapped: Expr,
    dt_l: DType,
    dt_r: DType,
    mul_dtype: DType,
    all_con_axes: Tuple[str, ...],
    all_con_preds: Tuple[AffinePredicate, ...],
    full_stats: DomainStats,
    axis_map: Mapping[str, AxisDecl],
    tensor_map: Mapping[str, TensorView],
    var_dtypes: Mapping[str, DType],
    shard_divisors: Mapping[str, int],
    global_predicates: Tuple[AffinePredicate, ...],
    binding: Optional[WorkloadBinding],
) -> Tuple[Dict[str, int], Dict[Tuple[str, str], int], Dict[str, int]]:
    """Compute exact minimum compulsory evaluation counts over `|pi_{freeAxes(e)}(D_active)|`."""
    if full_stats.active_points == 0:
        return {}, {}, {}

    all_con_set = set(all_con_axes)
    proj_cache: Dict[Tuple[str, ...], int] = {}

    def _projected_domain_count(expr_node: Expr) -> int:
        f_set = set(free_axes_ordered(expr_node)) & all_con_set
        f_axes = tuple(a for a in all_con_axes if a in f_set)
        if f_axes in proj_cache:
            return proj_cache[f_axes]
        if not f_axes:
            cnt = 1 if full_stats.active_points > 0 else 0
            proj_cache[f_axes] = cnt
            return cnt
        virt_tv = TensorView(
            name="__proj_dom__",
            shape=tuple(max(1, axis_map[a].extent) for a in f_axes),
            dtype=DType.UINT8,
            role="input",
        )
        virt_ix = tuple(AxisRef(a) for a in f_axes)
        card = compute_access_cardinality(
            tv=virt_tv,
            indices=virt_ix,
            active_axes=all_con_axes,
            active_preds=all_con_preds,
            domain_stats=full_stats,
            axis_map=axis_map,
            tensor_map=tensor_map,
            binding=binding,
        )
        s_div = max(1, math.prod(shard_divisors.get(a, 1) for a in f_axes))
        cnt = _ceil_div(int(round(card.estimate)), s_div)
        proj_cache[f_axes] = cnt
        return cnt

    seen_pure: Set[Expr] = set()

    def _walk_idx_hoisted(
        ix: IndexExpr,
        parent_cnt: int,
    ) -> Tuple[Dict[str, int], Dict[Tuple[str, str], int], Dict[str, int]]:
        oc: Dict[str, int] = {}
        cp: Dict[Tuple[str, str], int] = {}
        vf: Dict[str, int] = {}
        if isinstance(ix, (FloorDivIndex, ModIndex)):
            return _walk_idx_hoisted(ix.expr, parent_cnt)
        if isinstance(ix, (AddIndex, MulIndex)):
            o1, c1, v1 = _walk_idx_hoisted(ix.left, parent_cnt)
            o2, c2, v2 = _walk_idx_hoisted(ix.right, parent_cnt)
            for k, v in o1.items():
                oc[k] = oc.get(k, 0) + v
            for k, v in o2.items():
                oc[k] = oc.get(k, 0) + v
            for k, v in c1.items():
                cp[k] = cp.get(k, 0) + v
            for k, v in c2.items():
                cp[k] = cp.get(k, 0) + v
            for k, v in v1.items():
                vf[k] = vf.get(k, 0) + v
            for k, v in v2.items():
                vf[k] = vf.get(k, 0) + v
            return oc, cp, vf
        if isinstance(ix, IndirectIndex):
            for a in ix.args:
                o1, c1, v1 = _walk_idx_hoisted(a, parent_cnt)
                for k, v in o1.items():
                    oc[k] = oc.get(k, 0) + v
                for k, v in c1.items():
                    cp[k] = cp.get(k, 0) + v
                for k, v in v1.items():
                    vf[k] = vf.get(k, 0) + v
            return oc, cp, vf
        if isinstance(ix, ValueToIndex):
            o1, c1, v1 = _walk_hoisted(ix.expr)
            for k, v in o1.items():
                oc[k] = oc.get(k, 0) + v
            for k, v in c1.items():
                cp[k] = cp.get(k, 0) + v
            for k, v in v1.items():
                vf[k] = vf.get(k, 0) + v
            v2i_cnt = _projected_domain_count(ix.expr)
            oc["value_to_index"] = oc.get("value_to_index", 0) + v2i_cnt
            return oc, cp, vf
        return oc, cp, vf

    def _add_into(
        dst_o: Dict[str, int],
        dst_c: Dict[Tuple[str, str], int],
        dst_v: Dict[str, int],
        src_o: Mapping[str, int],
        src_c: Mapping[Tuple[str, str], int],
        src_v: Mapping[str, int],
    ) -> None:
        for k, v in src_o.items():
            if v > 0:
                dst_o[k] = dst_o.get(k, 0) + v
        for k, v in src_c.items():
            if v > 0:
                dst_c[k] = dst_c.get(k, 0) + v
        for k, v in src_v.items():
            if v > 0:
                dst_v[k] = dst_v.get(k, 0) + v

    def _walk_hoisted(
        e: Expr,
        dedup: bool = True,
    ) -> Tuple[Dict[str, int], Dict[Tuple[str, str], int], Dict[str, int]]:
        oc: Dict[str, int] = {}
        cp: Dict[Tuple[str, str], int] = {}
        vf: Dict[str, int] = {}
        if dedup:
            if e in seen_pure:
                return oc, cp, vf
            seen_pure.add(e)

        d_cnt = _projected_domain_count(e)
        if d_cnt <= 0:
            return oc, cp, vf

        if isinstance(e, ConstVal):
            return oc, cp, vf
        if isinstance(e, (Load, Var, Prev)):
            for ix in e.indices:
                _add_into(oc, cp, vf, *_walk_idx_hoisted(ix, d_cnt))
            return oc, cp, vf
        if isinstance(e, StateAt):
            _add_into(oc, cp, vf, *_walk_idx_hoisted(e.prefix_length, d_cnt))
            for ix in e.indices:
                _add_into(oc, cp, vf, *_walk_idx_hoisted(ix, d_cnt))
            return oc, cp, vf
        if isinstance(e, IndexToValue):
            _add_into(oc, cp, vf, *_walk_idx_hoisted(e.index_expr, d_cnt))
            oc["cast"] = oc.get("cast", 0) + d_cnt
            if e.dtype != DType.INT64:
                p_key = ("int64", e.dtype.value)
                cp[p_key] = cp.get(p_key, 0) + d_cnt
            return oc, cp, vf
        if isinstance(e, BitExtract):
            _add_into(oc, cp, vf, *_walk_hoisted(e.word_expr, dedup))
            _add_into(oc, cp, vf, *_walk_idx_hoisted(e.bit_offset, d_cnt))
            oc["bit_extract"] = oc.get("bit_extract", 0) + d_cnt
            return oc, cp, vf
        if isinstance(e, SignExtend):
            _add_into(oc, cp, vf, *_walk_hoisted(e.val_expr, dedup))
            oc["sign_extend"] = oc.get("sign_extend", 0) + d_cnt
            return oc, cp, vf
        if isinstance(e, Unary):
            _add_into(oc, cp, vf, *_walk_hoisted(e.x, dedup))
            src_dt = _infer_expr_dtype(e.x, tensor_map, var_dtypes)
            if e.op == "cast":
                assert e.out_dtype is not None
                if src_dt != e.out_dtype:
                    oc["cast"] = oc.get("cast", 0) + d_cnt
                    p_key = (src_dt.value, e.out_dtype.value)
                    cp[p_key] = cp.get(p_key, 0) + d_cnt
            elif e.op in ("neg", "abs"):
                key = "int_alu" if src_dt.is_integer else "neg_abs"
                oc[key] = oc.get(key, 0) + d_cnt
                if not src_dt.is_integer:
                    vf[src_dt.value] = vf.get(src_dt.value, 0) + d_cnt
            elif e.op in ("sin", "cos"):
                oc["trig"] = oc.get("trig", 0) + d_cnt
            else:
                oc[e.op] = oc.get(e.op, 0) + d_cnt
            return oc, cp, vf
        if isinstance(e, Binary):
            dt_out = _infer_expr_dtype(e, tensor_map, var_dtypes)
            is_int = dt_out.is_integer or (
                _infer_expr_dtype(e.lhs, tensor_map, var_dtypes).is_integer
                and _infer_expr_dtype(e.rhs, tensor_map, var_dtypes).is_integer
            )
            if not is_int and e.op in ("add", "sub"):
                mul_sub: Optional[Binary] = None
                other_sub: Optional[Expr] = None
                if isinstance(e.lhs, Binary) and e.lhs.op == "mul":
                    mul_sub, other_sub = e.lhs, e.rhs
                elif e.op == "add" and isinstance(e.rhs, Binary) and e.rhs.op == "mul":
                    mul_sub, other_sub = e.rhs, e.lhs
                if (
                    mul_sub is not None
                    and other_sub is not None
                    and _projected_domain_count(mul_sub) == d_cnt
                ):
                    if dedup:
                        seen_pure.add(mul_sub)
                    _add_into(oc, cp, vf, *_walk_hoisted(mul_sub.lhs, dedup))
                    _add_into(oc, cp, vf, *_walk_hoisted(mul_sub.rhs, dedup))
                    _add_into(oc, cp, vf, *_walk_hoisted(other_sub, dedup))
                    oc["fma"] = oc.get("fma", 0) + 2 * d_cnt
                    vf[dt_out.value] = vf.get(dt_out.value, 0) + 2 * d_cnt
                    return oc, cp, vf

            _add_into(oc, cp, vf, *_walk_hoisted(e.lhs, dedup))
            _add_into(oc, cp, vf, *_walk_hoisted(e.rhs, dedup))
            if is_int:
                key = "int_mul" if e.op == "mul" else "int_alu"
                oc[key] = oc.get(key, 0) + d_cnt
            elif e.op in ("add", "sub"):
                oc["add"] = oc.get("add", 0) + d_cnt
                vf[dt_out.value] = vf.get(dt_out.value, 0) + d_cnt
            elif e.op == "mul":
                oc["mul"] = oc.get("mul", 0) + d_cnt
                vf[dt_out.value] = vf.get(dt_out.value, 0) + d_cnt
            elif e.op == "div":
                oc["div"] = oc.get("div", 0) + d_cnt
                vf[dt_out.value] = vf.get(dt_out.value, 0) + d_cnt
            elif e.op in ("max", "min"):
                oc["max_min"] = oc.get("max_min", 0) + d_cnt
                vf[dt_out.value] = vf.get(dt_out.value, 0) + d_cnt
            elif e.op in ("lt", "le", "eq"):
                oc["cmp"] = oc.get("cmp", 0) + d_cnt
            else:
                oc["int_alu"] = oc.get("int_alu", 0) + d_cnt
            return oc, cp, vf
        if isinstance(e, Guard):
            _add_into(oc, cp, vf, *_walk_hoisted(e.condition, dedup))
            g_status, _, _ = _classify_guard_condition(
                e.condition,
                all_con_axes,
                tuple(p for p in all_con_preds if p not in global_predicates),
                full_stats,
                axis_map,
                global_predicates,
                binding,
            )
            if g_status == "always_true":
                _add_into(oc, cp, vf, *_walk_hoisted(e.value, dedup))
                return oc, cp, vf
            if g_status == "always_false":
                _add_into(oc, cp, vf, *_walk_hoisted(e.otherwise, dedup))
                return oc, cp, vf
            v_triv = _is_trivial_const(e.value)
            o_triv = _is_trivial_const(e.otherwise)
            if o_triv and not v_triv:
                _add_into(oc, cp, vf, *_walk_hoisted(e.value, dedup))
            elif v_triv and not o_triv:
                _add_into(oc, cp, vf, *_walk_hoisted(e.otherwise, dedup))
            elif not v_triv and not o_triv:
                o_val, c_val, v_val = _walk_hoisted(e.value, False)
                o_oth, c_oth, v_oth = _walk_hoisted(e.otherwise, False)
                for k in set(o_val) & set(o_oth):
                    oc[k] = oc.get(k, 0) + min(o_val[k], o_oth[k])
                for k in set(c_val) & set(c_oth):
                    cp[k] = cp.get(k, 0) + min(c_val[k], c_oth[k])
                for k in set(v_val) & set(v_oth):
                    vf[k] = vf.get(k, 0) + min(v_val[k], v_oth[k])
            return oc, cp, vf
        return oc, cp, vf

    hoisted_ops: Dict[str, int] = {}
    hoisted_cvt: Dict[Tuple[str, str], int] = {}
    hoisted_vfp: Dict[str, int] = {}
    _add_into(hoisted_ops, hoisted_cvt, hoisted_vfp, *_walk_hoisted(lhs_unwrapped))
    _add_into(hoisted_ops, hoisted_cvt, hoisted_vfp, *_walk_hoisted(rhs_unwrapped))

    # If either unwrapped side has dtype != `mul_dtype`, converting `side_dt -> mul_dtype`
    # over `|pi_{freeAxes(side)}(D_active)|` is a compulsory operand conversion before MMA!
    if dt_l != mul_dtype:
        c_l = _projected_domain_count(lhs_unwrapped)
        if c_l > 0:
            hoisted_ops["cast"] = hoisted_ops.get("cast", 0) + c_l
            pk_l = (dt_l.value, mul_dtype.value)
            hoisted_cvt[pk_l] = hoisted_cvt.get(pk_l, 0) + c_l
    if dt_r != mul_dtype:
        c_r = _projected_domain_count(rhs_unwrapped)
        if c_r > 0:
            hoisted_ops["cast"] = hoisted_ops.get("cast", 0) + c_r
            pk_r = (dt_r.value, mul_dtype.value)
            hoisted_cvt[pk_r] = hoisted_cvt.get(pk_r, 0) + c_r

    return hoisted_ops, hoisted_cvt, hoisted_vfp


def _coalesce_nested_sum_fold(fold: Fold) -> Optional[Fold]:
    """Coalesce directly nested `Fold(..., combine='sum', emit='final')` chains for multi-axis contractions."""
    if fold.combine != "sum" or fold.emit != "final":
        return None
    if not isinstance(fold.expr, Fold):
        return None

    axes_acc = list(fold.axes)
    preds_acc = list(fold.predicates)
    has_fixed = fold.order == "fixed"
    cur = fold.expr

    while isinstance(cur, Fold):
        if cur.combine != "sum" or cur.emit != "final":
            return None
        if cur.init is not None:
            init_u = _unwrap_cast(cur.init)
            if not (isinstance(init_u, ConstVal) and float(init_u.value) == 0.0):
                return None
        axes_acc.extend(cur.axes)
        preds_acc.extend(cur.predicates)
        if cur.order == "fixed":
            has_fixed = True
        if isinstance(cur.expr, Fold):
            cur = cur.expr
        else:
            return Fold(
                axes=tuple(axes_acc),
                combine="sum",
                expr=cur.expr,
                init=fold.init,
                emit="final",
                order=("fixed" if has_fixed else "permutable"),
                predicates=tuple(preds_acc),
            )
    return None


def _try_parse_contraction(
    fold: Fold,
    stmt_index: int,
    target_name: str,
    enclosing_axes: Tuple[str, ...],
    enclosing_preds: Tuple[AffinePredicate, ...],
    axis_map: Mapping[str, AxisDecl],
    tensor_map: Mapping[str, TensorView],
    var_dtypes: Mapping[str, DType],
    var_is_bit_decoded: Mapping[str, bool],
    var_access_classes: Mapping[str, IndexClass],
    numerics: NumericalContract,
    global_predicates: Tuple[AffinePredicate, ...],
    shard_divisors: Mapping[str, int],
    binding: Optional[WorkloadBinding],
    var_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None,
) -> Optional[ContractionInfo]:
    """Recognize bilinear sum-over-product contractions including indirect, bit-decoded, and segmented operands."""
    if fold.combine != "sum" or fold.emit != "final":
        return None
    inner = _unwrap_cast(fold.expr)
    if not isinstance(inner, Binary) or inner.op != "mul":
        return None

    factors = _flatten_mul_factors(inner)
    if len(factors) < 2:
        return None

    fold_axes_set = set(fold.axes)
    enclosing_set = set(enclosing_axes)

    # Partition multiplicative factors into two bilinear sides (lhs_group, rhs_group)
    if len(factors) == 2:
        lhs_expr, rhs_expr = factors[0], factors[1]
    else:
        # Group factors by their non-k free outer axes so group-scaled decoded weights
        # like X[m, k] * decoded_W[n, k] * Scale[n, k // G] partition cleanly into (X) and (decoded_W * Scale)!
        factor_axes = [set(free_axes_ordered(f)) for f in factors]
        factor_outer = [fa & enclosing_set for fa in factor_axes]
        # Seed side A with the first factor referencing a contracted axis
        seed_idx = 0
        for idx_f, fa in enumerate(factor_axes):
            if fa & fold_axes_set:
                seed_idx = idx_f
                break
        seed_outer = factor_outer[seed_idx]
        lhs_group: List[Expr] = []
        rhs_group: List[Expr] = []
        for idx_f, f in enumerate(factors):
            fo = factor_outer[idx_f]
            if idx_f == seed_idx:
                lhs_group.append(f)
            elif fo and fo == seed_outer and len(rhs_group) + (len(factors) - idx_f - 1) >= 1:
                lhs_group.append(f)
            else:
                rhs_group.append(f)
        if not rhs_group:
            lhs_group = factors[:-1]
            rhs_group = [factors[-1]]
        lhs_expr = _rebuild_mul(lhs_group)
        rhs_expr = _rebuild_mul(rhs_group)

    lhs_unwrapped = _unwrap_cast(lhs_expr)
    rhs_unwrapped = _unwrap_cast(rhs_expr)

    lhs_axes = set(free_axes_ordered(lhs_unwrapped))
    rhs_axes = set(free_axes_ordered(rhs_unwrapped))

    shared_k_axes = tuple(a for a in fold.axes if a in lhs_axes and a in rhs_axes)
    if not shared_k_axes:
        return None

    extra_lhs_red_axes = tuple(a for a in fold.axes if a in lhs_axes and a not in rhs_axes)
    extra_rhs_red_axes = tuple(a for a in fold.axes if a in rhs_axes and a not in lhs_axes)
    all_red_axes = tuple(fold.axes)
    # Include ALL reduction axes of the contraction fold so NO reduction axis is ever dropped!
    k_axes = all_red_axes

    m_axes = tuple(a for a in enclosing_axes if a in lhs_axes and a not in rhs_axes)
    n_axes = tuple(a for a in enclosing_axes if a in rhs_axes and a not in lhs_axes)

    # Reject unary quadratic self-square sum_k (e^2) when m_axes and n_axes are both empty
    if not m_axes and not n_axes and lhs_unwrapped == rhs_unwrapped:
        return None

    batch_axes = tuple(
        a
        for a in enclosing_axes
        if (a in lhs_axes and a in rhs_axes) or (a not in lhs_axes and a not in rhs_axes)
    )

    def _local_extent(ax_name: str) -> int:
        ext = axis_map[ax_name].extent
        div = shard_divisors.get(ax_name, 1)
        return max(1, ext // div)

    batch_extent = math.prod(_local_extent(a) for a in batch_axes) if batch_axes else 1
    m_extent = math.prod(_local_extent(a) for a in m_axes) if m_axes else 1
    n_extent = math.prod(_local_extent(a) for a in n_axes) if n_axes else 1
    k_extent = math.prod(_local_extent(a) for a in all_red_axes)

    all_con_axes = enclosing_axes + all_red_axes
    all_con_preds = tuple(global_predicates) + enclosing_preds + fold.predicates
    seg_axes = tuple(a for a in all_con_axes if isinstance(axis_map[a], SegmentedAxis))

    full_domain = Domain(all_con_axes, enclosing_preds + fold.predicates)
    full_stats = analyze_domain(full_domain, axis_map, global_predicates, binding)
    local_shard_prod = max(1, math.prod(shard_divisors.get(a, 1) for a in all_con_axes))
    mac_card = Cardinality(
        lower_bound=full_stats.cardinality.lower_bound // local_shard_prod,
        upper_bound=_ceil_div(full_stats.cardinality.upper_bound, local_shard_prod),
        estimate=full_stats.cardinality.estimate / float(local_shard_prod),
        proof=full_stats.cardinality.proof,
    )
    active_flops = 2.0 * mac_card.estimate

    dt_l = _infer_expr_dtype(lhs_unwrapped, tensor_map, var_dtypes)
    dt_r = _infer_expr_dtype(rhs_unwrapped, tensor_map, var_dtypes)
    if dt_l == dt_r:
        mul_dtype = dt_l
    elif dt_l in numerics.allowed_mul_dtypes and dt_r.is_sub_byte:
        mul_dtype = dt_l
    elif dt_r in numerics.allowed_mul_dtypes and dt_l.is_sub_byte:
        mul_dtype = dt_r
    elif dt_l.is_floating and not dt_r.is_floating:
        mul_dtype = dt_l
    elif dt_r.is_floating and not dt_l.is_floating:
        mul_dtype = dt_r
    else:
        mul_dtype = dt_l if dt_l.bits >= dt_r.bits else dt_r

    acc_dtype = (
        numerics.accum_dtype
        if (mul_dtype.is_floating or numerics.accum_dtype.is_integer == mul_dtype.is_integer)
        else DType.INT32
    )

    lhs_refs = _expr_refs_ordered(lhs_expr)
    rhs_refs = _expr_refs_ordered(rhs_expr)
    lhs_cls = _expr_access_class(lhs_expr, tensor_map, var_access_classes)
    rhs_cls = _expr_access_class(rhs_expr, tensor_map, var_access_classes)
    op_cls = _join_index_classes([lhs_cls, rhs_cls])

    has_bit_dec = _expr_is_bit_decoded(lhs_expr, tensor_map, var_is_bit_decoded) or _expr_is_bit_decoded(
        rhs_expr, tensor_map, var_is_bit_decoded
    )
    decoded_distinct: Tuple[Tuple[str, int], ...] = ()
    if has_bit_dec:
        decoded_distinct = _compute_decoded_operand_distinct_elements(
            lhs_expr=lhs_expr,
            rhs_expr=rhs_expr,
            all_con_axes=all_con_axes,
            all_con_preds=all_con_preds,
            full_stats=full_stats,
            axis_map=axis_map,
            tensor_map=tensor_map,
            var_dtypes=var_dtypes,
            var_shapes=(var_shapes or {}),
            var_is_bit_decoded=var_is_bit_decoded,
            shard_divisors=shard_divisors,
            binding=binding,
        )

    hoisted_ops, hoisted_cvt, hoisted_vfp = _compute_hoisted_contraction_ops(
        lhs_unwrapped=lhs_unwrapped,
        rhs_unwrapped=rhs_unwrapped,
        dt_l=dt_l,
        dt_r=dt_r,
        mul_dtype=mul_dtype,
        all_con_axes=all_con_axes,
        all_con_preds=all_con_preds,
        full_stats=full_stats,
        axis_map=axis_map,
        tensor_map=tensor_map,
        var_dtypes=var_dtypes,
        shard_divisors=shard_divisors,
        global_predicates=global_predicates,
        binding=binding,
    )

    has_ind = op_cls in ("value_dependent_bounded", "general_value_dependent")
    reassoc_ok = bool(
        fold.order == "permutable"
        and numerics.allow_reassociation
        and not (mul_dtype.is_floating and numerics.require_bitwise_determinism)
    )

    return ContractionInfo(
        stmt_index=stmt_index,
        target_name=target_name,
        algebraic_class="bilinear_reduction",
        batch_axes=batch_axes,
        m_axes=m_axes,
        n_axes=n_axes,
        k_axes=k_axes,
        lhs_tensor_or_var=(lhs_refs[0] if lhs_refs else None),
        rhs_tensor_or_var=(rhs_refs[0] if rhs_refs else None),
        lhs_refs=lhs_refs,
        rhs_refs=rhs_refs,
        lhs_access_class=lhs_cls,
        rhs_access_class=rhs_cls,
        operand_access_class=op_cls,
        has_bit_decoded_operand=has_bit_dec,
        has_indirect_operand=has_ind,
        has_segmented_domain=bool(seg_axes),
        segmented_axes=seg_axes,
        mul_dtype=mul_dtype,
        acc_dtype=acc_dtype,
        m_extent=m_extent,
        n_extent=n_extent,
        k_extent=k_extent,
        batch_extent=batch_extent,
        active_macs=mac_card,
        active_flops=active_flops,
        reassociation_permitted=reassoc_ok,
        shared_k_axes=shared_k_axes,
        extra_lhs_reduction_axes=extra_lhs_red_axes,
        extra_rhs_reduction_axes=extra_rhs_red_axes,
        all_reduction_axes=all_red_axes,
        decoded_operand_distinct_elements=decoded_distinct,
        hoisted_decode_op_counts=hoisted_ops,
        hoisted_conversion_op_counts=hoisted_cvt,
        hoisted_vector_fp_flops_by_dtype=hoisted_vfp,
    )


# ---------------------------------------------------------------------------
# Recurrence, Affine-State, and Low-Rank Update Analysis on Tensor-Slot Scan
# ---------------------------------------------------------------------------


def _collect_local_prev_slots(expr: Expr, slot_order: Mapping[str, int]) -> Tuple[str, ...]:
    """Collect Prev(slot) references bound to the immediately enclosing Scan (ignoring nested Scans)."""
    found: Set[str] = set()

    def _walk_idx(ix: IndexExpr) -> None:
        if isinstance(ix, (FloorDivIndex, ModIndex)):
            _walk_idx(ix.expr)
        elif isinstance(ix, (AddIndex, MulIndex)):
            _walk_idx(ix.left)
            _walk_idx(ix.right)
        elif isinstance(ix, IndirectIndex):
            for a in ix.args:
                _walk_idx(a)
        elif isinstance(ix, ValueToIndex):
            _walk_e(ix.expr)

    def _walk_e(e: Expr) -> None:
        if isinstance(e, Prev):
            found.add(e.slot)
            for ix in e.indices:
                _walk_idx(ix)
        elif isinstance(e, (Load, Var)):
            for ix in e.indices:
                _walk_idx(ix)
        elif isinstance(e, StateAt):
            _walk_idx(e.prefix_length)
            for ix in e.indices:
                _walk_idx(ix)
        elif isinstance(e, IndexToValue):
            _walk_idx(e.index_expr)
        elif isinstance(e, BitExtract):
            _walk_e(e.word_expr)
            _walk_idx(e.bit_offset)
        elif isinstance(e, SignExtend):
            _walk_e(e.val_expr)
        elif isinstance(e, Unary):
            _walk_e(e.x)
        elif isinstance(e, Binary):
            _walk_e(e.lhs)
            _walk_e(e.rhs)
        elif isinstance(e, Guard):
            _walk_e(e.condition)
            _walk_e(e.value)
            _walk_e(e.otherwise)
        elif isinstance(e, Fold):
            if e.init is not None:
                _walk_e(e.init)
            _walk_e(e.expr)
        elif isinstance(e, Scan):
            # Nested Scan binds its own inner Prev; only initial expressions are in outer scope
            for s in e.slots:
                _walk_e(s.initial)

    _walk_e(expr)
    return tuple(sorted(found, key=lambda s: slot_order.get(s, 0)))


def _index_contains_prev(ix: IndexExpr, slot_order: Mapping[str, int]) -> bool:
    if isinstance(ix, (FloorDivIndex, ModIndex)):
        return _index_contains_prev(ix.expr, slot_order)
    if isinstance(ix, (AddIndex, MulIndex)):
        return _index_contains_prev(ix.left, slot_order) or _index_contains_prev(ix.right, slot_order)
    if isinstance(ix, IndirectIndex):
        return any(_index_contains_prev(a, slot_order) for a in ix.args)
    if isinstance(ix, ValueToIndex):
        return bool(_collect_local_prev_slots(ix.expr, slot_order))
    return False


def _is_expr_affine_in_prev(expr: Expr, slot_order: Mapping[str, int]) -> Tuple[bool, bool]:
    """Return `(is_affine, has_prev)` for `expr` with respect to immediately enclosing `Prev`."""
    if isinstance(expr, ConstVal):
        return True, False
    if isinstance(expr, Prev):
        if any(_index_contains_prev(ix, slot_order) for ix in expr.indices):
            return False, True
        return True, True
    if isinstance(expr, (Load, Var)):
        if any(_index_contains_prev(ix, slot_order) for ix in expr.indices):
            return False, True
        return True, False
    if isinstance(expr, StateAt):
        if _index_contains_prev(expr.prefix_length, slot_order) or any(
            _index_contains_prev(ix, slot_order) for ix in expr.indices
        ):
            return False, True
        return True, False
    if isinstance(expr, IndexToValue):
        if _index_contains_prev(expr.index_expr, slot_order):
            return False, True
        return True, False
    if isinstance(expr, BitExtract):
        has_p = bool(_collect_local_prev_slots(expr.word_expr, slot_order)) or _index_contains_prev(
            expr.bit_offset, slot_order
        )
        return (not has_p), has_p
    if isinstance(expr, SignExtend):
        has_p = bool(_collect_local_prev_slots(expr.val_expr, slot_order))
        return (not has_p), has_p
    if isinstance(expr, Unary):
        aff_x, has_p = _is_expr_affine_in_prev(expr.x, slot_order)
        if not has_p:
            return True, False
        if expr.op in ("neg", "cast"):
            return aff_x, True
        return False, True
    if isinstance(expr, Binary):
        aff_l, hp_l = _is_expr_affine_in_prev(expr.lhs, slot_order)
        aff_r, hp_r = _is_expr_affine_in_prev(expr.rhs, slot_order)
        has_p = hp_l or hp_r
        if not has_p:
            return True, False
        if not (aff_l and aff_r):
            return False, True
        if expr.op in ("add", "sub"):
            return True, True
        if expr.op == "mul":
            # Affine iff at most one side depends on Prev (degree <= 1)
            return (not (hp_l and hp_r)), True
        if expr.op == "div":
            # Affine iff denominator does not depend on Prev
            return (not hp_r), True
        return False, True
    if isinstance(expr, Guard):
        _, hp_c = _is_expr_affine_in_prev(expr.condition, slot_order)
        aff_v, hp_v = _is_expr_affine_in_prev(expr.value, slot_order)
        aff_o, hp_o = _is_expr_affine_in_prev(expr.otherwise, slot_order)
        has_p = hp_c or hp_v or hp_o
        if hp_c:
            return False, True
        return (aff_v and aff_o), has_p
    if isinstance(expr, Fold):
        hp_init = False
        if expr.init is not None:
            aff_i, hp_init = _is_expr_affine_in_prev(expr.init, slot_order)
            if not aff_i:
                return False, True
        aff_b, hp_b = _is_expr_affine_in_prev(expr.expr, slot_order)
        has_p = hp_init or hp_b
        if not has_p:
            return True, False
        if expr.combine == "sum":
            return aff_b, True
        return False, True
    if isinstance(expr, Scan):
        has_any = any(bool(_collect_local_prev_slots(s.initial, slot_order)) for s in expr.slots)
        return (not has_any), has_any
    return False, False


def _is_tropical_associative_slot(slot: StateSlot) -> bool:
    """Detect pure associative max/min transition `max(Prev(s), x_t)` or `min(Prev(s), x_t)`."""
    tr = _unwrap_cast(slot.transition)
    if not isinstance(tr, Binary) or tr.op not in ("max", "min"):
        return False
    id_indices = tuple(AxisRef(a.name) for a in slot.axes)
    l_u = _unwrap_cast(tr.lhs)
    r_u = _unwrap_cast(tr.rhs)
    s_ord = {slot.name: 0}
    if isinstance(l_u, Prev) and l_u.slot == slot.name and l_u.indices == id_indices:
        return not bool(_collect_local_prev_slots(r_u, s_ord))
    if isinstance(r_u, Prev) and r_u.slot == slot.name and r_u.indices == id_indices:
        return not bool(_collect_local_prev_slots(l_u, s_ord))
    return False


def _flatten_additive_terms(expr: Expr) -> List[Expr]:
    cur = _unwrap_cast(expr)
    if isinstance(cur, Binary) and cur.op in ("add", "sub"):
        rhs_terms = _flatten_additive_terms(cur.rhs)
        if cur.op == "sub":
            rhs_terms = [Unary("neg", t) for t in rhs_terms]
        return _flatten_additive_terms(cur.lhs) + rhs_terms
    if isinstance(cur, Unary) and cur.op == "neg":
        inner_terms = _flatten_additive_terms(cur.x)
        if len(inner_terms) > 1:
            return [Unary("neg", t) for t in inner_terms]
    return [expr]


def _is_pointwise_self_decay_term(
    term: Expr,
    slot: StateSlot,
    slot_order: Mapping[str, int],
) -> bool:
    """Return True if `term` is `c_t * Prev(slot.name, (ax(d0), ax(d1), ...))` with `c_t` Prev-free and separable."""
    cur = _unwrap_cast(term)
    if isinstance(cur, Unary) and cur.op == "neg":
        cur = _unwrap_cast(cur.x)
    factors = _flatten_mul_factors(cur)
    id_indices = tuple(AxisRef(a.name) for a in slot.axes)
    slot_ax_set = {a.name for a in slot.axes}

    prev_count = 0
    coeff_axes: Set[str] = set()
    for f in factors:
        fu = _unwrap_cast(f)
        if isinstance(fu, Unary) and fu.op == "neg":
            fu = _unwrap_cast(fu.x)
        if isinstance(fu, Prev) and fu.slot == slot.name and fu.indices == id_indices:
            prev_count += 1
        else:
            if _collect_local_prev_slots(fu, slot_order):
                return False
            f_slot_axes = set(free_axes_ordered(fu)) & slot_ax_set
            # Separable or scalar decay (cannot couple all >=2 dims in an arbitrary non-separable 2D tensor)
            if len(f_slot_axes) >= 2:
                return False
            coeff_axes.update(f_slot_axes)
    return prev_count == 1


def _detect_separable_term_rank(
    term: Expr,
    slot_axes: Tuple[Axis, ...],
    all_axes: Mapping[str, AxisDecl],
) -> Optional[int]:
    """Return algebraic rank `r` of an additive update term over a rank>=2 StateSlot, or None if full/coupled."""
    if len(slot_axes) < 2:
        return None
    d0 = slot_axes[0].name
    rest_dims = {a.name for a in slot_axes[1:]}

    cur = _unwrap_cast(term)
    if isinstance(cur, Unary) and cur.op == "neg":
        cur = _unwrap_cast(cur.x)

    # Sum over explicit low-rank axis: Fold((r_ax,), "sum", inner_term)
    if isinstance(cur, Fold) and cur.combine == "sum" and cur.emit == "final":
        inner_r = _detect_separable_term_rank(cur.expr, slot_axes, all_axes)
        if inner_r is None:
            return None
        fold_vol = 1
        for a in cur.axes:
            if a not in all_axes:
                return None
            fold_vol *= all_axes[a].extent
        return inner_r * fold_vol

    factors = _flatten_mul_factors(cur)
    for f in factors:
        f_free = set(free_axes_ordered(f))
        if (d0 in f_free) and bool(f_free & rest_dims):
            # Single factor couples d0 and another slot dimension simultaneously -> non-separable!
            return None
    return 1


def _analyze_scan_expr(
    scan: Scan,
    stmt_index: int,
    target_name: str,
    enclosing_axes: Tuple[str, ...],
    enclosing_preds: Tuple[AffinePredicate, ...],
    axis_map: Mapping[str, AxisDecl],
    numerics: NumericalContract,
    global_predicates: Tuple[AffinePredicate, ...],
    binding: Optional[WorkloadBinding],
) -> ScanInfo:
    slot_names = tuple(s.name for s in scan.slots)
    slot_ranks = tuple(len(s.axes) for s in scan.slots)
    slot_dtypes = tuple(s.dtype for s in scan.slots)
    slot_order = {s.name: idx for idx, s in enumerate(scan.slots)}

    dep_graph: Dict[str, Tuple[str, ...]] = {}
    slot_is_affine: Dict[str, bool] = {}
    slot_update_ranks: Dict[str, Optional[int]] = {}
    all_tropical = True

    for slot in scan.slots:
        dep_graph[slot.name] = _collect_local_prev_slots(slot.transition, slot_order)
        is_aff, _ = _is_expr_affine_in_prev(slot.transition, slot_order)
        slot_is_affine[slot.name] = is_aff
        if not _is_tropical_associative_slot(slot):
            all_tropical = False

        if len(slot.axes) >= 2 and is_aff:
            local_amap: Dict[str, AxisDecl] = dict(axis_map)
            for sa in slot.axes:
                local_amap[sa.name] = sa
            add_terms = _flatten_additive_terms(slot.transition)
            update_terms = [
                t for t in add_terms if not _is_pointwise_self_decay_term(t, slot, slot_order)
            ]
            if not update_terms:
                slot_update_ranks[slot.name] = 0
            else:
                total_r = 0
                separable_ok = True
                for ut in update_terms:
                    tr = _detect_separable_term_rank(ut, slot.axes, local_amap)
                    if tr is None:
                        separable_ok = False
                        break
                    total_r += tr
                min_dim = min(sa.extent for sa in slot.axes)
                if separable_ok and total_r < min_dim:
                    slot_update_ranks[slot.name] = total_r
                else:
                    slot_update_ranks[slot.name] = None
        else:
            slot_update_ranks[slot.name] = None

    is_affine_all = all(slot_is_affine.values())
    detected_ranks = [r for r in slot_update_ranks.values() if r is not None and r > 0]
    has_low_rank = len(detected_ranks) > 0
    max_rank = max(detected_ranks) if detected_ranks else None

    any_float_slot = any(dt.is_floating for dt in slot_dtypes)
    reassoc_ok = bool(
        scan.order == "associative_if_allowed"
        and numerics.allow_reassociation
        and (is_affine_all or all_tropical)
        and not (any_float_slot and numerics.require_bitwise_determinism)
    )

    step_dom = Domain(enclosing_axes + (scan.axis,), enclosing_preds + scan.predicates)
    step_stats = analyze_domain(step_dom, axis_map, global_predicates, binding)

    return ScanInfo(
        stmt_index=stmt_index,
        target_name=target_name,
        scan_axis=scan.axis,
        outer_axes=enclosing_axes,
        slot_names=slot_names,
        slot_ranks=slot_ranks,
        slot_dtypes=slot_dtypes,
        slot_dependence_graph=dep_graph,
        slot_is_affine=slot_is_affine,
        is_affine_in_prev_state=is_affine_all,
        has_low_rank_update=has_low_rank,
        slot_update_ranks=slot_update_ranks,
        max_update_rank=max_rank,
        emit=scan.emit,
        order=scan.order,
        reassociation_permitted=reassoc_ok,
        has_segmented_axis=isinstance(axis_map[scan.axis], SegmentedAxis),
        active_steps=step_stats.cardinality,
    )


# ---------------------------------------------------------------------------
# Normalized Sufficient-Statistics Online Monoid Chain Detection
# ---------------------------------------------------------------------------


def _canonicalize_predicates(preds: Sequence[AffinePredicate]) -> Tuple[Tuple[Tuple[Tuple[str, int], ...], int], ...]:
    norm_list = []
    for p in preds:
        merged: Dict[str, int] = {}
        for ax_n, c in p.terms:
            nv = merged.get(ax_n, 0) + c
            if nv == 0:
                merged.pop(ax_n, None)
            else:
                merged[ax_n] = nv
        norm_list.append((tuple(sorted(merged.items())), p.rhs))
    return tuple(sorted(norm_list))


def _simplify_indices_tuple(indices: Sequence[IndexExpr]) -> Tuple[IndexExpr, ...]:
    return tuple(simplify_index(ix) for ix in indices)


def _substitute_axis_in_index(
    idx: IndexExpr,
    subst: Mapping[str, IndexExpr],
) -> IndexExpr:
    """Substitute outer axis references in `idx` with `IndexExpr`s from `subst` and simplify."""
    simp = simplify_index(idx)
    if isinstance(simp, ConstInt):
        return simp
    if isinstance(simp, AxisRef):
        return simplify_index(subst[simp.name]) if simp.name in subst else simp
    if isinstance(simp, LinearIndex):
        acc: IndexExpr = ConstInt(simp.offset)
        for ax_n, coeff in simp.terms:
            if coeff == 0:
                continue
            sub_ax = subst[ax_n] if ax_n in subst else AxisRef(ax_n)
            acc = acc + (sub_ax * coeff)
        return simplify_index(acc)
    if isinstance(simp, FloorDivIndex):
        return simplify_index(FloorDivIndex(_substitute_axis_in_index(simp.expr, subst), simp.divisor))
    if isinstance(simp, ModIndex):
        return simplify_index(ModIndex(_substitute_axis_in_index(simp.expr, subst), simp.modulus))
    if isinstance(simp, AddIndex):
        return simplify_index(
            AddIndex(_substitute_axis_in_index(simp.left, subst), _substitute_axis_in_index(simp.right, subst))
        )
    if isinstance(simp, MulIndex):
        return simplify_index(
            MulIndex(_substitute_axis_in_index(simp.left, subst), _substitute_axis_in_index(simp.right, subst))
        )
    if isinstance(simp, IndirectIndex):
        return IndirectIndex(
            simp.table,
            tuple(_substitute_axis_in_index(a, subst) for a in simp.args),
        )
    if isinstance(simp, ValueToIndex):
        return ValueToIndex(
            _substitute_axis_in_expr(simp.expr, subst),
            simp.rounding,
            simp.lower_bound,
            simp.upper_bound,
        )
    return simp


def _substitute_axis_in_expr(
    expr: Expr,
    subst: Mapping[str, IndexExpr],
) -> Expr:
    """Substitute outer axis references in `expr` and normalize."""
    if isinstance(expr, Load):
        return Load(expr.tensor, tuple(_substitute_axis_in_index(ix, subst) for ix in expr.indices))
    if isinstance(expr, Var):
        return Var(expr.name, tuple(_substitute_axis_in_index(ix, subst) for ix in expr.indices))
    if isinstance(expr, Prev):
        return Prev(expr.slot, tuple(_substitute_axis_in_index(ix, subst) for ix in expr.indices))
    if isinstance(expr, StateAt):
        return StateAt(
            expr.scan_ref,
            expr.slot,
            _substitute_axis_in_index(expr.prefix_length, subst),
            tuple(_substitute_axis_in_index(ix, subst) for ix in expr.indices),
        )
    if isinstance(expr, IndexToValue):
        return IndexToValue(_substitute_axis_in_index(expr.index_expr, subst), expr.dtype)
    if isinstance(expr, BitExtract):
        return BitExtract(
            _substitute_axis_in_expr(expr.word_expr, subst),
            _substitute_axis_in_index(expr.bit_offset, subst),
            expr.bit_width,
            expr.signed,
        )
    if isinstance(expr, SignExtend):
        return SignExtend(_substitute_axis_in_expr(expr.val_expr, subst), expr.bit_width, expr.target_dtype)
    if isinstance(expr, Unary):
        return Unary(expr.op, _substitute_axis_in_expr(expr.x, subst), expr.out_dtype)
    if isinstance(expr, Binary):
        return Binary(
            expr.op,
            _substitute_axis_in_expr(expr.lhs, subst),
            _substitute_axis_in_expr(expr.rhs, subst),
        )
    if isinstance(expr, Guard):
        return Guard(
            _substitute_axis_in_expr(expr.condition, subst),
            _substitute_axis_in_expr(expr.value, subst),
            _substitute_axis_in_expr(expr.otherwise, subst),
        )
    return expr


def _normalize_score_expr(expr: Expr) -> Expr:
    """Normalize casts, index expressions, and commutative operators for exact structural matching."""
    cur = _unwrap_cast(expr)
    if isinstance(cur, Load):
        return Load(cur.tensor, _simplify_indices_tuple(cur.indices))
    if isinstance(cur, Var):
        return Var(cur.name, _simplify_indices_tuple(cur.indices))
    if isinstance(cur, Prev):
        return Prev(cur.slot, _simplify_indices_tuple(cur.indices))
    if isinstance(cur, StateAt):
        return StateAt(
            cur.scan_ref,
            cur.slot,
            simplify_index(cur.prefix_length),
            _simplify_indices_tuple(cur.indices),
        )
    if isinstance(cur, IndexToValue):
        return IndexToValue(simplify_index(cur.index_expr), cur.dtype)
    if isinstance(cur, BitExtract):
        return BitExtract(
            _normalize_score_expr(cur.word_expr),
            simplify_index(cur.bit_offset),
            cur.bit_width,
            cur.signed,
        )
    if isinstance(cur, SignExtend):
        return SignExtend(_normalize_score_expr(cur.val_expr), cur.bit_width, cur.target_dtype)
    if isinstance(cur, Unary):
        return Unary(cur.op, _normalize_score_expr(cur.x), cur.out_dtype)
    if isinstance(cur, Binary):
        nl = _normalize_score_expr(cur.lhs)
        nr = _normalize_score_expr(cur.rhs)
        if cur.op in ("add", "mul", "max", "min", "eq"):
            if repr(nr) < repr(nl):
                nl, nr = nr, nl
        return Binary(cur.op, nl, nr)
    if isinstance(cur, Guard):
        return Guard(
            _normalize_score_expr(cur.condition),
            _normalize_score_expr(cur.value),
            _normalize_score_expr(cur.otherwise),
        )
    return cur


def _unwrap_masked_max_fold(expr: Expr) -> Tuple[Optional[Fold], Optional[Expr], Optional[Expr]]:
    """Extract `(max_fold, score_expr, guard_cond_or_None)`."""
    cur = _unwrap_cast(expr)
    if isinstance(cur, Fold) and cur.combine == "max" and len(cur.axes) == 1 and cur.emit == "final":
        body = _unwrap_cast(cur.expr)
        if isinstance(body, Guard):
            oth = _unwrap_cast(body.otherwise)
            if isinstance(oth, ConstVal) and isinstance(oth.value, float) and math.isinf(oth.value) and oth.value < 0:
                return cur, _normalize_score_expr(body.value), _normalize_score_expr(body.condition)
        return cur, _normalize_score_expr(body), None
    return None, None, None


def _extract_normalized_exp_diff(
    expr: Expr,
    max_var_name: str,
    expected_max_indices: Optional[Tuple[IndexExpr, ...]] = None,
    red_axis: Optional[str] = None,
) -> Tuple[Optional[Expr], Optional[Expr], bool, Optional[Tuple[IndexExpr, ...]]]:
    """Match `exp(score - max_var[idx])` or `exp((-max_var[idx]) + score)` with exact indexed-read verification.

    Returns `(normalized_score, guard_cond_or_None, has_narrow_cast, simplified_max_indices_or_None)`.
    """
    narrow_cast = False
    cur = expr
    while isinstance(cur, Unary) and cur.op == "cast":
        if cur.out_dtype is not None and cur.out_dtype.bits < 32:
            narrow_cast = True
        cur = cur.x

    guard_cond: Optional[Expr] = None
    if isinstance(cur, Guard):
        oth = _unwrap_cast(cur.otherwise)
        if isinstance(oth, ConstVal) and float(oth.value) == 0.0:
            guard_cond = _normalize_score_expr(cur.condition)
            cur = cur.value
            while isinstance(cur, Unary) and cur.op == "cast":
                if cur.out_dtype is not None and cur.out_dtype.bits < 32:
                    narrow_cast = True
                cur = cur.x
        else:
            return None, None, narrow_cast, None

    if not (isinstance(cur, Unary) and cur.op == "exp"):
        return None, None, narrow_cast, None

    def _check_max_var(v_node: Expr) -> Optional[Tuple[IndexExpr, ...]]:
        if not (isinstance(v_node, Var) and v_node.name == max_var_name):
            return None
        simp_ix = _simplify_indices_tuple(v_node.indices)
        if red_axis is not None and any(red_axis in index_referenced_axes(ix) for ix in simp_ix):
            return None
        if expected_max_indices is not None and simp_ix != expected_max_indices:
            return None
        return simp_ix

    arg = _unwrap_cast(cur.x)
    if isinstance(arg, Binary) and arg.op == "sub":
        rhs_u = _unwrap_cast(arg.rhs)
        m_ix = _check_max_var(rhs_u)
        if m_ix is not None:
            return _normalize_score_expr(arg.lhs), guard_cond, narrow_cast, m_ix
    if isinstance(arg, Binary) and arg.op == "add":
        lhs_u = _unwrap_cast(arg.lhs)
        rhs_u = _unwrap_cast(arg.rhs)
        if isinstance(lhs_u, Unary) and lhs_u.op == "neg":
            neg_x = _unwrap_cast(lhs_u.x)
            m_ix = _check_max_var(neg_x)
            if m_ix is not None:
                return _normalize_score_expr(rhs_u), guard_cond, narrow_cast, m_ix
        if isinstance(rhs_u, Unary) and rhs_u.op == "neg":
            neg_x = _unwrap_cast(rhs_u.x)
            m_ix = _check_max_var(neg_x)
            if m_ix is not None:
                return _normalize_score_expr(lhs_u), guard_cond, narrow_cast, m_ix

    return None, None, narrow_cast, None


def _expr_has_narrow_weight_cast(
    expr: Expr,
    exp_binding_name: Optional[str],
    sum_binding_name: str,
    min_acc_bits: int,
    norm_binding_names: Set[str],
) -> bool:
    for node, _ in walk_ast_scoped(expr):
        if isinstance(node, Unary) and node.op == "cast" and node.out_dtype is not None:
            if node.out_dtype.bits < min_acc_bits:
                inner = node.x
                if isinstance(inner, Var) and (
                    inner.name == exp_binding_name or inner.name in norm_binding_names
                ):
                    return True
                if isinstance(inner, Binary) and inner.op == "div":
                    l_u = _unwrap_cast(inner.lhs)
                    r_u = _unwrap_cast(inner.rhs)
                    if isinstance(r_u, Var) and r_u.name == sum_binding_name:
                        if exp_binding_name is not None and isinstance(l_u, Var) and l_u.name == exp_binding_name:
                            return True
                        if isinstance(l_u, Unary) and l_u.op == "exp":
                            return True
    return False


def _build_expected_stage_indices(
    stage_axes: Tuple[str, ...],
    max_outer_axes: Tuple[str, ...],
    row_coords: Tuple[IndexExpr, ...],
    red_axis: str,
) -> Optional[Tuple[IndexExpr, ...]]:
    """Map `stage_axes` (comprising `max_outer_axes` and optionally `red_axis`) to `row_coords` + `AxisRef(red_axis)`."""
    if len(row_coords) != len(max_outer_axes):
        return None
    outer_map = dict(zip(max_outer_axes, row_coords))
    out: List[IndexExpr] = []
    for a in stage_axes:
        if a == red_axis:
            out.append(AxisRef(red_axis))
        elif a in outer_map:
            out.append(outer_map[a])
        else:
            return None
    return tuple(out)


def _fold_is_compatible_weighted_payload(
    fold: Fold,
    red_axis: str,
    max_outer_axes: Tuple[str, ...],
    exp_domain_axes: Optional[Tuple[str, ...]],
    sum_outer_axes: Tuple[str, ...],
    norm_weight_axes: Mapping[str, Tuple[str, ...]],
    expected_preds_canon: Tuple[Tuple[Tuple[Tuple[str, int], ...], int], ...],
    max_name: str,
    exp_name: Optional[str],
    sum_name: str,
    expected_score: Expr,
    expected_guard: Optional[Expr],
) -> Tuple[bool, bool]:
    """Check if `fold` is a compatible weighted payload reduction with exact indexed-read equivalence.

    Returns `(touches_chain_weights, is_structurally_and_domain_valid)`.
    """
    chain_var_names: Set[str] = {max_name, sum_name} | set(norm_weight_axes.keys())
    if exp_name is not None:
        chain_var_names.add(exp_name)

    fold_used_vars = {n.name for n, _ in walk_ast_scoped(fold.expr) if isinstance(n, Var)}
    touches_chain = bool(fold_used_vars & chain_var_names)

    if fold.combine != "sum" or len(fold.axes) != 1 or fold.axes[0] != red_axis or fold.emit != "final":
        if touches_chain:
            return True, False
        return False, True

    factors = _flatten_mul_factors(fold.expr)
    uses_weight = False
    weight_guard_ok = True
    indexed_read_ok = True

    def _score_and_guard_match_at_row(
        cand_score: Optional[Expr],
        cand_guard: Optional[Expr],
        row_coords: Tuple[IndexExpr, ...],
    ) -> Tuple[bool, bool]:
        if cand_score is None or len(row_coords) != len(max_outer_axes):
            return False, False
        if any(red_axis in index_referenced_axes(rc) for rc in row_coords):
            return False, False
        subst = dict(zip(max_outer_axes, row_coords))
        subst[red_axis] = AxisRef(red_axis)
        exp_sc_at_row = _normalize_score_expr(_substitute_axis_in_expr(expected_score, subst))
        exp_gd_at_row = (
            None
            if expected_guard is None
            else _normalize_score_expr(_substitute_axis_in_expr(expected_guard, subst))
        )
        return (cand_score == exp_sc_at_row), (cand_guard == exp_gd_at_row)

    for f in factors:
        fu = _unwrap_cast(f)
        f_vars = {n.name for n, _ in walk_ast_scoped(fu) if isinstance(n, Var)}
        f_touches = bool(f_vars & chain_var_names)

        if isinstance(fu, Var) and fu.name == exp_name and exp_domain_axes is not None:
            e_ix = _simplify_indices_tuple(fu.indices)
            # Extract row_coords along non-red_axis positions and verify red_axis position is AxisRef(red_axis)
            if len(e_ix) == len(exp_domain_axes):
                rc_list: List[IndexExpr] = []
                ok_e = True
                for ax_n, ix_val in zip(exp_domain_axes, e_ix):
                    if ax_n == red_axis:
                        if ix_val != AxisRef(red_axis):
                            ok_e = False
                    else:
                        if red_axis in index_referenced_axes(ix_val):
                            ok_e = False
                        rc_list.append(ix_val)
                exp_rebuilt = _build_expected_stage_indices(
                    exp_domain_axes, max_outer_axes, tuple(rc_list), red_axis
                )
                if ok_e and exp_rebuilt == e_ix:
                    uses_weight = True
                else:
                    indexed_read_ok = False
            else:
                indexed_read_ok = False
        elif isinstance(fu, Var) and fu.name in norm_weight_axes:
            w_axes = norm_weight_axes[fu.name]
            w_ix = _simplify_indices_tuple(fu.indices)
            if len(w_ix) == len(w_axes):
                rc_list = []
                ok_w = True
                for ax_n, ix_val in zip(w_axes, w_ix):
                    if ax_n == red_axis:
                        if ix_val != AxisRef(red_axis):
                            ok_w = False
                    else:
                        if red_axis in index_referenced_axes(ix_val):
                            ok_w = False
                        rc_list.append(ix_val)
                w_rebuilt = _build_expected_stage_indices(w_axes, max_outer_axes, tuple(rc_list), red_axis)
                if ok_w and w_rebuilt == w_ix:
                    uses_weight = True
                else:
                    indexed_read_ok = False
            else:
                indexed_read_ok = False
        elif isinstance(fu, Binary) and fu.op == "div":
            lu = _unwrap_cast(fu.lhs)
            ru = _unwrap_cast(fu.rhs)
            if isinstance(ru, Var) and ru.name == sum_name:
                row_coords = _simplify_indices_tuple(ru.indices)
                if len(row_coords) != len(sum_outer_axes) or any(
                    red_axis in index_referenced_axes(rc) for rc in row_coords
                ):
                    indexed_read_ok = False
                elif exp_name is not None and isinstance(lu, Var) and lu.name == exp_name:
                    if exp_domain_axes is None:
                        indexed_read_ok = False
                    else:
                        exp_expected = _build_expected_stage_indices(
                            exp_domain_axes, max_outer_axes, row_coords, red_axis
                        )
                        if exp_expected is not None and _simplify_indices_tuple(lu.indices) == exp_expected:
                            uses_weight = True
                        else:
                            indexed_read_ok = False
                else:
                    sc, gc, _, m_ix = _extract_normalized_exp_diff(
                        lu, max_name, expected_max_indices=row_coords, red_axis=red_axis
                    )
                    sc_ok, gd_ok = _score_and_guard_match_at_row(sc, gc, row_coords)
                    if m_ix is not None and sc_ok:
                        uses_weight = True
                        if not gd_ok:
                            weight_guard_ok = False
                    else:
                        indexed_read_ok = False
            elif f_touches:
                indexed_read_ok = False
        else:
            sc, gc, _, m_ix = _extract_normalized_exp_diff(fu, max_name, red_axis=red_axis)
            if m_ix is not None:
                sc_ok, gd_ok = _score_and_guard_match_at_row(sc, gc, m_ix)
                if sc_ok:
                    uses_weight = True
                    if not gd_ok:
                        weight_guard_ok = False
                else:
                    indexed_read_ok = False
            elif f_touches:
                indexed_read_ok = False

    if not uses_weight:
        if touches_chain:
            return True, False
        return False, True

    preds_ok = _canonicalize_predicates(fold.predicates) == expected_preds_canon
    init_ok = fold.init is None or (
        isinstance(_unwrap_cast(fold.init), ConstVal) and float(_unwrap_cast(fold.init).value) == 0.0  # type: ignore[union-attr]
    )
    return True, (preds_ok and weight_guard_ok and init_ok and indexed_read_ok)


def _detect_online_monoid_chains(
    spec: WorkloadSpec,
    axis_map: Mapping[str, AxisDecl],
    var_dtypes: Mapping[str, DType],
) -> Tuple[OnlineMonoidChain, ...]:
    """Detect normalized sufficient-statistics online reduction chains with strict indexed-read equivalence."""
    bindings: List[Tuple[int, LetBinding]] = [
        (idx, stmt) for idx, stmt in enumerate(spec.body) if isinstance(stmt, LetBinding)
    ]

    chains: List[OnlineMonoidChain] = []
    min_acc_bits = spec.numerics.accum_dtype.bits

    for max_idx, max_stmt in bindings:
        max_fold, max_score, max_guard = _unwrap_masked_max_fold(max_stmt.expr)
        if max_fold is None or max_score is None:
            continue
        red_axis = max_fold.axes[0]
        max_outer_axes = max_stmt.domain.axes
        expected_max_ix = tuple(AxisRef(a) for a in max_outer_axes)
        max_preds_canon = _canonicalize_predicates(max_fold.predicates)
        max_dom_preds_canon = _canonicalize_predicates(max_stmt.domain.predicates)

        # Candidate A: Separate exp_binding = exp(score - max_binding[outer_axes])
        matched_via_exp_binding: Set[int] = set()
        for exp_idx, exp_stmt in bindings:
            if exp_idx <= max_idx:
                continue
            exp_score, exp_guard, narrow_exp, exp_max_ix = _extract_normalized_exp_diff(
                exp_stmt.expr,
                max_stmt.name,
                red_axis=red_axis,
            )
            if exp_score is None:
                continue

            exp_axes = exp_stmt.domain.axes
            exp_non_red_axes = tuple(a for a in exp_axes if a != red_axis)
            exp_outer_preds = [
                p
                for p in exp_stmt.domain.predicates
                if not any(a == red_axis for a, c in p.terms if c != 0)
            ]
            exp_red_preds = [
                p
                for p in exp_stmt.domain.predicates
                if any(a == red_axis for a, c in p.terms if c != 0)
            ]
            exp_index_equiv = (
                red_axis in exp_axes
                and exp_non_red_axes == max_outer_axes
                and _canonicalize_predicates(exp_outer_preds) == max_dom_preds_canon
                and exp_max_ix == expected_max_ix
                and exp_score == max_score
            )
            if not exp_index_equiv:
                # If exp_stmt explicitly references Var(max_stmt.name, ...), check whether any subsequent
                # sum Fold reduces Var(exp_stmt.name, ...) so we record an explicit rejected chain if needed,
                # or skip non-matching unrelated bindings cleanly.
                continue

            if exp_stmt.value_dtype is not None and exp_stmt.value_dtype.bits < min_acc_bits:
                narrow_exp = True
            if var_dtypes.get(exp_stmt.name, DType.FP32).bits < min_acc_bits:
                narrow_exp = True

            expected_exp_ix = tuple(AxisRef(a) for a in exp_axes)

            for sum_idx, sum_stmt in bindings:
                if sum_idx <= exp_idx:
                    continue
                sum_cur = _unwrap_cast(sum_stmt.expr)
                if not (
                    isinstance(sum_cur, Fold)
                    and sum_cur.combine == "sum"
                    and len(sum_cur.axes) == 1
                    and sum_cur.emit == "final"
                ):
                    continue

                sum_body = _unwrap_cast(sum_cur.expr)
                body_guard: Optional[Expr] = exp_guard
                if isinstance(sum_body, Guard):
                    oth = _unwrap_cast(sum_body.otherwise)
                    if isinstance(oth, ConstVal) and float(oth.value) == 0.0:
                        body_guard = _normalize_score_expr(sum_body.condition)
                        sum_body = _unwrap_cast(sum_body.value)
                    else:
                        body_guard = ConstVal(False, DType.BOOL)

                if not (isinstance(sum_body, Var) and sum_body.name == exp_stmt.name):
                    continue

                sum_read_equiv = _simplify_indices_tuple(sum_body.indices) == expected_exp_ix

                matched_via_exp_binding.add(sum_idx)
                chain = _finalize_online_chain(
                    spec=spec,
                    axis_map=axis_map,
                    red_axis=red_axis,
                    max_idx=max_idx,
                    max_stmt=max_stmt,
                    max_fold=max_fold,
                    max_score=max_score,
                    max_guard=max_guard,
                    max_preds_canon=max_preds_canon,
                    max_dom_preds_canon=max_dom_preds_canon,
                    exp_idx=exp_idx,
                    exp_name=exp_stmt.name,
                    exp_domain_axes=exp_axes,
                    exp_red_preds=exp_red_preds,
                    sum_idx=sum_idx,
                    sum_stmt=sum_stmt,
                    sum_fold=sum_cur,
                    sum_indexed_read_ok=sum_read_equiv,
                    effective_sum_guard=body_guard,
                    has_narrow_exp_cast=narrow_exp,
                    min_acc_bits=min_acc_bits,
                )
                chains.append(chain)

        # Candidate B: Inline Fold(r, "sum", exp(score - max_binding[outer_axes])) without intermediate exp LetBinding
        for sum_idx, sum_stmt in bindings:
            if sum_idx <= max_idx or sum_idx in matched_via_exp_binding:
                continue
            sum_cur = _unwrap_cast(sum_stmt.expr)
            if not (
                isinstance(sum_cur, Fold)
                and sum_cur.combine == "sum"
                and len(sum_cur.axes) == 1
                and sum_cur.emit == "final"
            ):
                continue
            in_score, in_guard, narrow_in, in_max_ix = _extract_normalized_exp_diff(
                sum_cur.expr,
                max_stmt.name,
                red_axis=red_axis,
            )
            if in_score is None:
                continue
            # Require BOTH structurally identical indexed score expression AND exact Var(max_name, outer_axes) read!
            if in_score != max_score or in_max_ix != expected_max_ix:
                continue

            chain = _finalize_online_chain(
                spec=spec,
                axis_map=axis_map,
                red_axis=red_axis,
                max_idx=max_idx,
                max_stmt=max_stmt,
                max_fold=max_fold,
                max_score=max_score,
                max_guard=max_guard,
                max_preds_canon=max_preds_canon,
                max_dom_preds_canon=max_dom_preds_canon,
                exp_idx=sum_idx,
                exp_name=None,
                exp_domain_axes=None,
                exp_red_preds=(),
                sum_idx=sum_idx,
                sum_stmt=sum_stmt,
                sum_fold=sum_cur,
                sum_indexed_read_ok=True,
                effective_sum_guard=in_guard,
                has_narrow_exp_cast=narrow_in,
                min_acc_bits=min_acc_bits,
            )
            chains.append(chain)

    return tuple(chains)


def _is_valid_norm_weight_let(
    stmt: LetBinding,
    red_axis: str,
    max_stmt: LetBinding,
    max_score: Expr,
    max_guard: Optional[Expr],
    max_preds_canon: Tuple[Tuple[Tuple[Tuple[str, int], ...], int], ...],
    max_dom_preds_canon: Tuple[Tuple[Tuple[Tuple[str, int], ...], int], ...],
    exp_name: Optional[str],
    exp_domain_axes: Optional[Tuple[str, ...]],
    sum_stmt: LetBinding,
) -> bool:
    """Verify `stmt` is an exact normalized weight `E[outer, red] / L[outer]` or `exp(score - M[outer]) / L[outer]`."""
    w_axes = stmt.domain.axes
    if red_axis not in w_axes:
        return False
    if tuple(a for a in w_axes if a != red_axis) != max_stmt.domain.axes:
        return False
    w_outer_preds = [
        p for p in stmt.domain.predicates if not any(a == red_axis for a, c in p.terms if c != 0)
    ]
    w_red_preds = [
        p for p in stmt.domain.predicates if any(a == red_axis for a, c in p.terms if c != 0)
    ]
    if _canonicalize_predicates(w_outer_preds) != max_dom_preds_canon:
        return False
    if w_red_preds and _canonicalize_predicates(w_red_preds) != max_preds_canon:
        return False

    body = _unwrap_cast(stmt.expr)
    if not (isinstance(body, Binary) and body.op == "div"):
        return False
    num = _unwrap_cast(body.lhs)
    den = _unwrap_cast(body.rhs)
    expected_sum_ix = tuple(AxisRef(a) for a in sum_stmt.domain.axes)
    if not (
        isinstance(den, Var)
        and den.name == sum_stmt.name
        and _simplify_indices_tuple(den.indices) == expected_sum_ix
    ):
        return False

    if exp_name is not None and isinstance(num, Var) and num.name == exp_name:
        if exp_domain_axes is None:
            return False
        return _simplify_indices_tuple(num.indices) == tuple(AxisRef(a) for a in exp_domain_axes)

    expected_max_ix = tuple(AxisRef(a) for a in max_stmt.domain.axes)
    sc, gc, _, m_ix = _extract_normalized_exp_diff(
        num, max_stmt.name, expected_max_indices=expected_max_ix, red_axis=red_axis
    )
    return m_ix == expected_max_ix and sc == max_score and gc == max_guard


def _finalize_online_chain(
    *,
    spec: WorkloadSpec,
    axis_map: Mapping[str, AxisDecl],
    red_axis: str,
    max_idx: int,
    max_stmt: LetBinding,
    max_fold: Fold,
    max_score: Expr,
    max_guard: Optional[Expr],
    max_preds_canon: Tuple[Tuple[Tuple[Tuple[str, int], ...], int], ...],
    max_dom_preds_canon: Tuple[Tuple[Tuple[Tuple[str, int], ...], int], ...],
    exp_idx: int,
    exp_name: Optional[str],
    exp_domain_axes: Optional[Tuple[str, ...]],
    exp_red_preds: Sequence[AffinePredicate],
    sum_idx: int,
    sum_stmt: LetBinding,
    sum_fold: Fold,
    sum_indexed_read_ok: bool,
    effective_sum_guard: Optional[Expr],
    has_narrow_exp_cast: bool,
    min_acc_bits: int,
) -> OnlineMonoidChain:
    _ = (axis_map, max_idx)
    sum_preds_canon = _canonicalize_predicates(tuple(sum_fold.predicates) + tuple(exp_red_preds))
    sum_dom_preds_canon = _canonicalize_predicates(sum_stmt.domain.predicates)

    domain_matched = (
        sum_indexed_read_ok
        and sum_fold.axes[0] == red_axis
        and sum_stmt.domain.axes == max_stmt.domain.axes
        and sum_preds_canon == max_preds_canon
        and sum_dom_preds_canon == max_dom_preds_canon
    )
    mask_matched = effective_sum_guard == max_guard

    # Empty-reduction compatibility check (especially when SegmentedAxis can have 0 length!)
    max_init_ok = max_fold.init is None or (
        isinstance(_unwrap_cast(max_fold.init), ConstVal)
        and isinstance(_unwrap_cast(max_fold.init).value, float)  # type: ignore[union-attr]
        and math.isinf(_unwrap_cast(max_fold.init).value)  # type: ignore[union-attr]
        and _unwrap_cast(max_fold.init).value < 0  # type: ignore[union-attr]
    )
    sum_init_ok = sum_fold.init is None or (
        isinstance(_unwrap_cast(sum_fold.init), ConstVal)
        and float(_unwrap_cast(sum_fold.init).value) == 0.0  # type: ignore[union-attr]
    )
    empty_domain_safe = bool(max_init_ok and sum_init_ok)

    consumers: List[int] = [sum_idx]
    payload_stmts: List[int] = []
    tracked_vars: Set[str] = {sum_stmt.name}
    if exp_name is not None:
        tracked_vars.add(exp_name)
    norm_weight_axes: Dict[str, Tuple[str, ...]] = {}

    blocking_norm_cast = has_narrow_exp_cast
    if sum_stmt.value_dtype is not None and sum_stmt.value_dtype.bits < min_acc_bits:
        blocking_norm_cast = True

    payload_domain_mismatch = False
    indexed_read_mismatch = not sum_indexed_read_ok
    start_scan_idx = min(exp_idx, sum_idx)

    for c_idx, c_stmt in enumerate(spec.body):
        if c_idx <= start_scan_idx or c_idx == sum_idx or isinstance(c_stmt, Collective):
            continue
        used_vars = {
            n.name for n, _ in walk_ast_scoped(c_stmt.expr) if isinstance(n, Var)
        }
        touches_weights = bool(used_vars & tracked_vars) or (
            max_stmt.name in used_vars
            and any(isinstance(n, Fold) for n, _ in walk_ast_scoped(c_stmt.expr))
        )
        if not touches_weights:
            continue

        consumers.append(c_idx)
        is_norm_weight_binding = False
        if isinstance(c_stmt, LetBinding):
            tracked_vars.add(c_stmt.name)
            if _is_valid_norm_weight_let(
                stmt=c_stmt,
                red_axis=red_axis,
                max_stmt=max_stmt,
                max_score=max_score,
                max_guard=max_guard,
                max_preds_canon=max_preds_canon,
                max_dom_preds_canon=max_dom_preds_canon,
                exp_name=exp_name,
                exp_domain_axes=exp_domain_axes,
                sum_stmt=sum_stmt,
            ):
                is_norm_weight_binding = True
                norm_weight_axes[c_stmt.name] = c_stmt.domain.axes
                if c_stmt.value_dtype is not None and c_stmt.value_dtype.bits < min_acc_bits:
                    blocking_norm_cast = True

        norm_weight_set = set(norm_weight_axes.keys())
        if _expr_has_narrow_weight_cast(
            c_stmt.expr, exp_name, sum_stmt.name, min_acc_bits, norm_weight_set
        ):
            blocking_norm_cast = True

        has_fold_in_stmt = False
        for f_node, _ in walk_ast_scoped(c_stmt.expr):
            if isinstance(f_node, Fold):
                has_fold_in_stmt = True
                if _expr_has_narrow_weight_cast(
                    f_node.expr, exp_name, sum_stmt.name, min_acc_bits, norm_weight_set
                ):
                    blocking_norm_cast = True
                is_payload, payload_ok = _fold_is_compatible_weighted_payload(
                    fold=f_node,
                    red_axis=red_axis,
                    max_outer_axes=max_stmt.domain.axes,
                    exp_domain_axes=exp_domain_axes,
                    sum_outer_axes=sum_stmt.domain.axes,
                    norm_weight_axes=norm_weight_axes,
                    expected_preds_canon=max_preds_canon,
                    max_name=max_stmt.name,
                    exp_name=exp_name,
                    sum_name=sum_stmt.name,
                    expected_score=max_score,
                    expected_guard=max_guard,
                )
                if is_payload:
                    if c_idx not in payload_stmts:
                        payload_stmts.append(c_idx)
                    if not payload_ok:
                        payload_domain_mismatch = True

        # If a non-Fold consumer reads unreduced `exp_name` or `norm_weight_axes` directly
        # (other than a valid normalized-weight LetBinding), online fusion cannot elide materialization!
        if not has_fold_in_stmt and not is_norm_weight_binding:
            unreduced_names = set(norm_weight_axes.keys())
            if exp_name is not None:
                unreduced_names.add(exp_name)
            if used_vars & unreduced_names:
                indexed_read_mismatch = True

    if payload_domain_mismatch or indexed_read_mismatch:
        domain_matched = False

    legal = True
    reason: Optional[str] = None
    if indexed_read_mismatch:
        legal = False
        reason = "Non-equivalent indexed reads or unreduced intermediate escape across online chain stages"
    elif not domain_matched:
        legal = False
        reason = "Reduction domain, indexed reads, or affine predicates mismatch across online chain stages"
    elif not mask_matched:
        legal = False
        reason = "Guard mask condition mismatch between max stage and exponential sum stage"
    elif not empty_domain_safe:
        legal = False
        reason = "Incompatible non-identity Fold initializers break empty-domain monoid homomorphism"
    elif not spec.numerics.allow_online_rescaling:
        legal = False
        reason = "NumericalContract.allow_online_rescaling is False"
    elif not spec.numerics.allow_reassociation or max_fold.order == "fixed" or sum_fold.order == "fixed":
        legal = False
        reason = "Fixed reduction order or allow_reassociation=False forbids online monoid rescaling"
    elif spec.numerics.require_bitwise_determinism:
        legal = False
        reason = "require_bitwise_determinism=True forbids online rescaling reassociation"
    elif blocking_norm_cast:
        legal = False
        reason = (
            f"Intermediate narrow cast (< {min_acc_bits}-bit) on exponential or normalized "
            "weights blocks numerically legal online rescaling"
        )

    return OnlineMonoidChain(
        reduction_axis=red_axis,
        max_binding=max_stmt.name,
        sum_exp_binding=sum_stmt.name,
        exp_binding=exp_name,
        payload_stmt_indices=tuple(sorted(payload_stmts)),
        consumer_stmt_indices=tuple(sorted(set(consumers))),
        domain_matched=domain_matched,
        mask_matched=mask_matched,
        empty_domain_safe=empty_domain_safe,
        numerically_legal=legal,
        rejection_reason=reason,
    )


# ---------------------------------------------------------------------------
# Logical Op Counting & Update Analysis (Target-Independent)
# ---------------------------------------------------------------------------


def _is_trivial_const(expr: Expr) -> bool:
    return isinstance(_unwrap_cast(expr), ConstVal)


def _merge_op_counts(dst: Dict[str, float], src: Mapping[str, float], scale: float = 1.0) -> None:
    for k, v in src.items():
        if v != 0.0:
            dst[k] = dst.get(k, 0.0) + v * scale


def _merge_pair_counts(
    dst: Dict[Tuple[str, str], float],
    src: Mapping[Tuple[str, str], float],
    scale: float = 1.0,
) -> None:
    for k, v in src.items():
        if v != 0.0:
            dst[k] = dst.get(k, 0.0) + v * scale


def _count_statement_ops(
    stmt: Statement,
    stmt_index: int,
    domain_stats: DomainStats,
    axis_map: Mapping[str, AxisDecl],
    tensor_map: Mapping[str, TensorView],
    var_dtypes: Mapping[str, DType],
    var_is_bit_decoded: Mapping[str, bool],
    var_access_classes: Mapping[str, IndexClass],
    state_at_dtypes: Mapping[Tuple[str, str], DType],
    numerics: NumericalContract,
    global_predicates: Tuple[AffinePredicate, ...],
    shard_divisors: Mapping[str, int],
    binding: Optional[WorkloadBinding],
    var_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None,
) -> Tuple[
    Dict[str, float],
    Tuple[ContractionInfo, ...],
    Tuple[ReductionInfo, ...],
    Tuple[ScanInfo, ...],
    int,
    int,
    Dict[Tuple[str, str], int],
    Dict[str, int],
]:
    if isinstance(stmt, Collective):
        return {}, (), (), (), 0, 0, {}, {}

    target_name = (
        stmt.name
        if isinstance(stmt, LetBinding)
        else (stmt.tensor if isinstance(stmt, StoreOutput) else stmt.target)
    )
    contractions: List[ContractionInfo] = []
    reductions: List[ReductionInfo] = []
    scans: List[ScanInfo] = []
    serial_steps = 0
    max_dep_depth = 0

    local_shard_prod = max(1, math.prod(shard_divisors.get(a, 1) for a in stmt.domain.axes))
    root_points = float(domain_stats.active_points) / float(local_shard_prod)

    def _walk_idx_ops(
        ix: IndexExpr,
        cur_axes: Tuple[str, ...],
        cur_preds: Tuple[AffinePredicate, ...],
        cur_points: float,
        cur_amap: Mapping[str, AxisDecl],
        cur_slot_dts: Optional[Mapping[str, DType]],
    ) -> Tuple[Dict[str, float], Dict[Tuple[str, str], float], Dict[str, float]]:
        c: Dict[str, float] = {}
        cp: Dict[Tuple[str, str], float] = {}
        vf: Dict[str, float] = {}
        if cur_points <= 0.0:
            return c, cp, vf
        if isinstance(ix, (FloorDivIndex, ModIndex)):
            c1, cp1, vf1 = _walk_idx_ops(
                ix.expr, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
            )
            _merge_op_counts(c, c1)
            _merge_pair_counts(cp, cp1)
            _merge_op_counts(vf, vf1)
            c["index_alu"] = c.get("index_alu", 0.0) + cur_points
        elif isinstance(ix, (AddIndex, MulIndex)):
            c1, cp1, vf1 = _walk_idx_ops(
                ix.left, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
            )
            c2, cp2, vf2 = _walk_idx_ops(
                ix.right, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
            )
            _merge_op_counts(c, c1)
            _merge_op_counts(c, c2)
            _merge_pair_counts(cp, cp1)
            _merge_pair_counts(cp, cp2)
            _merge_op_counts(vf, vf1)
            _merge_op_counts(vf, vf2)
            c["index_alu"] = c.get("index_alu", 0.0) + cur_points
        elif isinstance(ix, IndirectIndex):
            for a in ix.args:
                c1, cp1, vf1 = _walk_idx_ops(
                    a, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
                )
                _merge_op_counts(c, c1)
                _merge_pair_counts(cp, cp1)
                _merge_op_counts(vf, vf1)
        elif isinstance(ix, ValueToIndex):
            c1, cp1, vf1 = _walk_ops(
                ix.expr, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
            )
            _merge_op_counts(c, c1)
            _merge_pair_counts(cp, cp1)
            _merge_op_counts(vf, vf1)
            c["value_to_index"] = c.get("value_to_index", 0.0) + cur_points
        return c, cp, vf

    def _walk_ops(
        expr: Expr,
        cur_axes: Tuple[str, ...],
        cur_preds: Tuple[AffinePredicate, ...],
        cur_points: float,
        cur_amap: Mapping[str, AxisDecl],
        cur_slot_dts: Optional[Mapping[str, DType]],
    ) -> Tuple[Dict[str, float], Dict[Tuple[str, str], float], Dict[str, float]]:
        nonlocal serial_steps, max_dep_depth
        counts: Dict[str, float] = {}
        cvt_pairs: Dict[Tuple[str, str], float] = {}
        vfp_by_dt: Dict[str, float] = {}
        if cur_points <= 0.0:
            return counts, cvt_pairs, vfp_by_dt

        if isinstance(expr, ConstVal):
            return counts, cvt_pairs, vfp_by_dt
        if isinstance(expr, (Load, Var, Prev)):
            for ix in expr.indices:
                c1, cp1, vf1 = _walk_idx_ops(
                    ix, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
                )
                _merge_op_counts(counts, c1)
                _merge_pair_counts(cvt_pairs, cp1)
                _merge_op_counts(vfp_by_dt, vf1)
            return counts, cvt_pairs, vfp_by_dt
        if isinstance(expr, StateAt):
            c0, cp0, vf0 = _walk_idx_ops(
                expr.prefix_length, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
            )
            _merge_op_counts(counts, c0)
            _merge_pair_counts(cvt_pairs, cp0)
            _merge_op_counts(vfp_by_dt, vf0)
            for ix in expr.indices:
                c1, cp1, vf1 = _walk_idx_ops(
                    ix, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
                )
                _merge_op_counts(counts, c1)
                _merge_pair_counts(cvt_pairs, cp1)
                _merge_op_counts(vfp_by_dt, vf1)
            return counts, cvt_pairs, vfp_by_dt
        if isinstance(expr, IndexToValue):
            c1, cp1, vf1 = _walk_idx_ops(
                expr.index_expr, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
            )
            _merge_op_counts(counts, c1)
            _merge_pair_counts(cvt_pairs, cp1)
            _merge_op_counts(vfp_by_dt, vf1)
            counts["cast"] = counts.get("cast", 0.0) + cur_points
            if expr.dtype != DType.INT64:
                pk = ("int64", expr.dtype.value)
                cvt_pairs[pk] = cvt_pairs.get(pk, 0.0) + cur_points
            return counts, cvt_pairs, vfp_by_dt
        if isinstance(expr, BitExtract):
            c1, cp1, vf1 = _walk_ops(
                expr.word_expr, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
            )
            c2, cp2, vf2 = _walk_idx_ops(
                expr.bit_offset, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
            )
            _merge_op_counts(counts, c1)
            _merge_op_counts(counts, c2)
            _merge_pair_counts(cvt_pairs, cp1)
            _merge_pair_counts(cvt_pairs, cp2)
            _merge_op_counts(vfp_by_dt, vf1)
            _merge_op_counts(vfp_by_dt, vf2)
            counts["bit_extract"] = counts.get("bit_extract", 0.0) + cur_points
            return counts, cvt_pairs, vfp_by_dt
        if isinstance(expr, SignExtend):
            c1, cp1, vf1 = _walk_ops(
                expr.val_expr, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
            )
            _merge_op_counts(counts, c1)
            _merge_pair_counts(cvt_pairs, cp1)
            _merge_op_counts(vfp_by_dt, vf1)
            counts["sign_extend"] = counts.get("sign_extend", 0.0) + cur_points
            return counts, cvt_pairs, vfp_by_dt

        if isinstance(expr, Unary):
            c1, cp1, vf1 = _walk_ops(
                expr.x, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
            )
            _merge_op_counts(counts, c1)
            _merge_pair_counts(cvt_pairs, cp1)
            _merge_op_counts(vfp_by_dt, vf1)
            src_dt = _infer_expr_dtype(
                expr.x, tensor_map, var_dtypes, cur_slot_dts, state_at_dtypes
            )
            if expr.op == "cast":
                assert expr.out_dtype is not None
                if src_dt != expr.out_dtype:
                    counts["cast"] = counts.get("cast", 0.0) + cur_points
                    pk = (src_dt.value, expr.out_dtype.value)
                    cvt_pairs[pk] = cvt_pairs.get(pk, 0.0) + cur_points
            elif expr.op in ("neg", "abs"):
                key = "int_alu" if src_dt.is_integer else "neg_abs"
                counts[key] = counts.get(key, 0.0) + cur_points
                if not src_dt.is_integer:
                    vfp_by_dt[src_dt.value] = vfp_by_dt.get(src_dt.value, 0.0) + cur_points
            elif expr.op in ("sin", "cos"):
                counts["trig"] = counts.get("trig", 0.0) + cur_points
            else:
                counts[expr.op] = counts.get(expr.op, 0.0) + cur_points
            return counts, cvt_pairs, vfp_by_dt

        if isinstance(expr, Binary):
            dt_out = _infer_expr_dtype(
                expr, tensor_map, var_dtypes, cur_slot_dts, state_at_dtypes
            )
            is_int = dt_out.is_integer or (
                _infer_expr_dtype(
                    expr.lhs, tensor_map, var_dtypes, cur_slot_dts, state_at_dtypes
                ).is_integer
                and _infer_expr_dtype(
                    expr.rhs, tensor_map, var_dtypes, cur_slot_dts, state_at_dtypes
                ).is_integer
            )

            if not is_int and expr.op in ("add", "sub"):
                mul_node: Optional[Binary] = None
                other_node: Optional[Expr] = None
                if isinstance(expr.lhs, Binary) and expr.lhs.op == "mul":
                    mul_node, other_node = expr.lhs, expr.rhs
                elif expr.op == "add" and isinstance(expr.rhs, Binary) and expr.rhs.op == "mul":
                    mul_node, other_node = expr.rhs, expr.lhs
                if mul_node is not None and other_node is not None:
                    for sub_e in (mul_node.lhs, mul_node.rhs, other_node):
                        cs, cps, vfs = _walk_ops(
                            sub_e, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
                        )
                        _merge_op_counts(counts, cs)
                        _merge_pair_counts(cvt_pairs, cps)
                        _merge_op_counts(vfp_by_dt, vfs)
                    counts["fma"] = counts.get("fma", 0.0) + 2.0 * cur_points
                    vfp_by_dt[dt_out.value] = vfp_by_dt.get(dt_out.value, 0.0) + 2.0 * cur_points
                    return counts, cvt_pairs, vfp_by_dt

            cl, cpl, vfl = _walk_ops(
                expr.lhs, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
            )
            cr, cpr, vfr = _walk_ops(
                expr.rhs, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
            )
            _merge_op_counts(counts, cl)
            _merge_op_counts(counts, cr)
            _merge_pair_counts(cvt_pairs, cpl)
            _merge_pair_counts(cvt_pairs, cpr)
            _merge_op_counts(vfp_by_dt, vfl)
            _merge_op_counts(vfp_by_dt, vfr)
            if is_int:
                key = "int_mul" if expr.op == "mul" else "int_alu"
                counts[key] = counts.get(key, 0.0) + cur_points
            elif expr.op in ("add", "sub"):
                counts["add"] = counts.get("add", 0.0) + cur_points
                vfp_by_dt[dt_out.value] = vfp_by_dt.get(dt_out.value, 0.0) + cur_points
            elif expr.op == "mul":
                counts["mul"] = counts.get("mul", 0.0) + cur_points
                vfp_by_dt[dt_out.value] = vfp_by_dt.get(dt_out.value, 0.0) + cur_points
            elif expr.op == "div":
                counts["div"] = counts.get("div", 0.0) + cur_points
                vfp_by_dt[dt_out.value] = vfp_by_dt.get(dt_out.value, 0.0) + cur_points
            elif expr.op in ("max", "min"):
                counts["max_min"] = counts.get("max_min", 0.0) + cur_points
                vfp_by_dt[dt_out.value] = vfp_by_dt.get(dt_out.value, 0.0) + cur_points
            elif expr.op in ("lt", "le", "eq"):
                counts["cmp"] = counts.get("cmp", 0.0) + cur_points
            else:
                counts["int_alu"] = counts.get("int_alu", 0.0) + cur_points
            return counts, cvt_pairs, vfp_by_dt

        if isinstance(expr, Guard):
            cc, cpc, vfc = _walk_ops(
                expr.condition, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
            )
            _merge_op_counts(counts, cc)
            _merge_pair_counts(cvt_pairs, cpc)
            _merge_op_counts(vfp_by_dt, vfc)
            cur_dom_st = analyze_domain(
                Domain(cur_axes, cur_preds), cur_amap, global_predicates, binding
            )
            g_status, _, _ = _classify_guard_condition(
                expr.condition, cur_axes, cur_preds, cur_dom_st, cur_amap, global_predicates, binding
            )
            if g_status == "always_true":
                cv, cpv, vfv = _walk_ops(
                    expr.value, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
                )
                _merge_op_counts(counts, cv)
                _merge_pair_counts(cvt_pairs, cpv)
                _merge_op_counts(vfp_by_dt, vfv)
                return counts, cvt_pairs, vfp_by_dt
            if g_status == "always_false":
                co, cpo, vfo = _walk_ops(
                    expr.otherwise, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
                )
                _merge_op_counts(counts, co)
                _merge_pair_counts(cvt_pairs, cpo)
                _merge_op_counts(vfp_by_dt, vfo)
                return counts, cvt_pairs, vfp_by_dt
            v_triv = _is_trivial_const(expr.value)
            o_triv = _is_trivial_const(expr.otherwise)
            if o_triv and not v_triv:
                cv, cpv, vfv = _walk_ops(
                    expr.value, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
                )
                _merge_op_counts(counts, cv)
                _merge_pair_counts(cvt_pairs, cpv)
                _merge_op_counts(vfp_by_dt, vfv)
            elif v_triv and not o_triv:
                co, cpo, vfo = _walk_ops(
                    expr.otherwise, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
                )
                _merge_op_counts(counts, co)
                _merge_pair_counts(cvt_pairs, cpo)
                _merge_op_counts(vfp_by_dt, vfo)
            elif not v_triv and not o_triv:
                c_val, cp_val, vf_val = _walk_ops(
                    expr.value, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
                )
                c_oth, cp_oth, vf_oth = _walk_ops(
                    expr.otherwise, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
                )
                for k in set(c_val) & set(c_oth):
                    counts[k] = counts.get(k, 0.0) + min(c_val[k], c_oth[k])
                for pk in set(cp_val) & set(cp_oth):
                    cvt_pairs[pk] = cvt_pairs.get(pk, 0.0) + min(cp_val[pk], cp_oth[pk])
                for dk in set(vf_val) & set(vf_oth):
                    vfp_by_dt[dk] = vfp_by_dt.get(dk, 0.0) + min(vf_val[dk], vf_oth[dk])
            return counts, cvt_pairs, vfp_by_dt

        if isinstance(expr, Fold):
            if expr.init is not None:
                ci, cpi, vfi = _walk_ops(
                    expr.init, cur_axes, cur_preds, cur_points, cur_amap, cur_slot_dts
                )
                _merge_op_counts(counts, ci)
                _merge_pair_counts(cvt_pairs, cpi)
                _merge_op_counts(vfp_by_dt, vfi)

            # Coalesce directly nested `sum` Folds if they realize a multi-axis bilinear contraction
            eff_fold = expr
            coalesced = _coalesce_nested_sum_fold(expr)
            contraction = None
            if coalesced is not None:
                contraction = _try_parse_contraction(
                    fold=coalesced,
                    stmt_index=stmt_index,
                    target_name=target_name,
                    enclosing_axes=cur_axes,
                    enclosing_preds=cur_preds,
                    axis_map=cur_amap,
                    tensor_map=tensor_map,
                    var_dtypes=var_dtypes,
                    var_is_bit_decoded=var_is_bit_decoded,
                    var_access_classes=var_access_classes,
                    numerics=numerics,
                    global_predicates=global_predicates,
                    shard_divisors=shard_divisors,
                    binding=binding,
                    var_shapes=var_shapes,
                )
                if contraction is not None:
                    eff_fold = coalesced

            next_axes = cur_axes + eff_fold.axes
            next_preds = cur_preds + eff_fold.predicates
            next_stats = analyze_domain(
                Domain(next_axes, next_preds), cur_amap, global_predicates, binding
            )
            red_vol = math.prod(cur_amap[a].extent for a in eff_fold.axes)
            par_stats = analyze_domain(
                Domain(cur_axes, cur_preds), cur_amap, global_predicates, binding
            )

            if contraction is None:
                contraction = _try_parse_contraction(
                    fold=eff_fold,
                    stmt_index=stmt_index,
                    target_name=target_name,
                    enclosing_axes=cur_axes,
                    enclosing_preds=cur_preds,
                    axis_map=cur_amap,
                    tensor_map=tensor_map,
                    var_dtypes=var_dtypes,
                    var_is_bit_decoded=var_is_bit_decoded,
                    var_access_classes=var_access_classes,
                    numerics=numerics,
                    global_predicates=global_predicates,
                    shard_divisors=shard_divisors,
                    binding=binding,
                    var_shapes=var_shapes,
                )

            reductions.append(
                ReductionInfo(
                    stmt_index=stmt_index,
                    target_name=target_name,
                    parallel_axes=cur_axes,
                    reduction_axes=eff_fold.axes,
                    combine=eff_fold.combine,
                    order=eff_fold.order,
                    emit=eff_fold.emit,
                    parallel_volume=par_stats.active_points,
                    reduction_volume=red_vol,
                    active_points=next_stats.active_points,
                    is_contraction=(contraction is not None),
                    has_segmented_domain=next_stats.has_segmented_axes,
                )
            )

            if eff_fold.order == "fixed" or not numerics.allow_reassociation:
                serial_steps += red_vol
                max_dep_depth = max(max_dep_depth, 1)

            local_inner_shard = max(1, math.prod(shard_divisors.get(a, 1) for a in next_axes))
            inner_points = float(next_stats.active_points) / float(local_inner_shard)

            if contraction is not None:
                mul_node = _unwrap_cast(eff_fold.expr)
                assert isinstance(mul_node, Binary)
                c_lhs, _, _ = _walk_ops(
                    mul_node.lhs, next_axes, next_preds, inner_points, cur_amap, cur_slot_dts
                )
                c_rhs, _, _ = _walk_ops(
                    mul_node.rhs, next_axes, next_preds, inner_points, cur_amap, cur_slot_dts
                )
                unhoisted_ops: Dict[str, float] = {}
                _merge_op_counts(unhoisted_ops, c_lhs)
                _merge_op_counts(unhoisted_ops, c_rhs)
                contraction = replace(contraction, unhoisted_operand_op_counts=unhoisted_ops)
                contractions.append(contraction)

                _merge_op_counts(counts, c_lhs)
                _merge_op_counts(counts, c_rhs)
                counts["contraction_flops"] = (
                    counts.get("contraction_flops", 0.0) + contraction.active_flops
                )
                for pk, pv in contraction.hoisted_conversion_op_counts.items():
                    if pv > 0:
                        cvt_pairs[pk] = cvt_pairs.get(pk, 0.0) + float(pv)
                for dk, dv in contraction.hoisted_vector_fp_flops_by_dtype.items():
                    if dv > 0:
                        vfp_by_dt[dk] = vfp_by_dt.get(dk, 0.0) + float(dv)
            else:
                cf, cpf, vff = _walk_ops(
                    eff_fold.expr, next_axes, next_preds, inner_points, cur_amap, cur_slot_dts
                )
                _merge_op_counts(counts, cf)
                _merge_pair_counts(cvt_pairs, cpf)
                _merge_op_counts(vfp_by_dt, vff)
                red_dt = _infer_expr_dtype(
                    eff_fold.expr, tensor_map, var_dtypes, cur_slot_dts, state_at_dtypes
                )
                if eff_fold.combine == "sum":
                    k = "int_alu" if red_dt.is_integer else "add"
                elif eff_fold.combine == "prod":
                    k = "int_mul" if red_dt.is_integer else "mul"
                elif eff_fold.combine in ("min", "max"):
                    k = "int_alu" if red_dt.is_integer else "max_min"
                else:
                    raise ValueError(f"Unsupported Fold.combine {eff_fold.combine!r} in operation counts")
                if not red_dt.is_integer:
                    vfp_by_dt[red_dt.value] = vfp_by_dt.get(red_dt.value, 0.0) + inner_points
                counts[k] = counts.get(k, 0.0) + inner_points
            return counts, cvt_pairs, vfp_by_dt

        if isinstance(expr, Scan):
            scan_info = _analyze_scan_expr(
                scan=expr,
                stmt_index=stmt_index,
                target_name=target_name,
                enclosing_axes=cur_axes,
                enclosing_preds=cur_preds,
                axis_map=cur_amap,
                numerics=numerics,
                global_predicates=global_predicates,
                binding=binding,
            )
            scans.append(scan_info)
            scan_ext = cur_amap[expr.axis].extent
            if not scan_info.reassociation_permitted:
                serial_steps += scan_ext
            max_dep_depth = max(max_dep_depth, 1)

            slot_dts = {s.name: s.dtype for s in expr.slots}
            for slot in expr.slots:
                local_amap = dict(cur_amap)
                for sa in slot.axes:
                    local_amap[sa.name] = sa
                slot_vol = math.prod(sa.extent for sa in slot.axes) if slot.axes else 1
                slot_ax_names = tuple(sa.name for sa in slot.axes)
                cs0, cps0, vfs0 = _walk_ops(
                    slot.initial,
                    cur_axes + slot_ax_names,
                    cur_preds,
                    cur_points * float(slot_vol),
                    local_amap,
                    None,
                )
                _merge_op_counts(counts, cs0)
                _merge_pair_counts(cvt_pairs, cps0)
                _merge_op_counts(vfp_by_dt, vfs0)
                trans_axes = cur_axes + (expr.axis,) + slot_ax_names
                trans_preds = cur_preds + expr.predicates
                trans_stats = analyze_domain(
                    Domain(trans_axes, trans_preds), local_amap, global_predicates, binding
                )
                local_trans_shard = max(
                    1, math.prod(shard_divisors.get(a, 1) for a in cur_axes + (expr.axis,))
                )
                trans_pts = float(trans_stats.active_points) / float(local_trans_shard)
                cst, cpst, vfst = _walk_ops(
                    slot.transition, trans_axes, trans_preds, trans_pts, local_amap, slot_dts
                )
                _merge_op_counts(counts, cst)
                _merge_pair_counts(cvt_pairs, cpst)
                _merge_op_counts(vfp_by_dt, vfst)
            return counts, cvt_pairs, vfp_by_dt

        return counts, cvt_pairs, vfp_by_dt

    op_counts, raw_cvt_pairs, raw_vfp_by_dt = _walk_ops(
        stmt.expr, stmt.domain.axes, stmt.domain.predicates, root_points, axis_map, None
    )
    stmt_cvt_int = {
        pk: max(0, int(round(pv))) for pk, pv in raw_cvt_pairs.items() if int(round(pv)) > 0
    }
    stmt_vfp_int = {
        dk: max(0, int(round(dv))) for dk, dv in raw_vfp_by_dt.items() if int(round(dv)) > 0
    }
    return (
        op_counts,
        tuple(contractions),
        tuple(reductions),
        tuple(scans),
        max_dep_depth,
        serial_steps,
        stmt_cvt_int,
        stmt_vfp_int,
    )


def _analyze_update_stmt(
    stmt: Update,
    stmt_index: int,
    domain_stats: DomainStats,
    axis_map: Mapping[str, AxisDecl],
    tensor_map: Mapping[str, TensorView],
) -> UpdateInfo:
    tv = tensor_map[stmt.target]
    idx_class = classify_indices(stmt.indices, tensor_map)
    has_indirect = idx_class in ("value_dependent_bounded", "general_value_dependent")
    collision_free = False
    if not has_indirect:
        covered: Set[str] = set()
        injective = True
        for idx in stmt.indices:
            simp = simplify_index(idx)
            if isinstance(simp, AxisRef):
                if simp.name in covered:
                    injective = False
                    break
                covered.add(simp.name)
            elif isinstance(simp, LinearIndex):
                nz = [(a, c) for a, c in simp.terms if c != 0]
                if len(nz) == 1 and abs(nz[0][1]) == 1 and nz[0][0] not in covered:
                    covered.add(nz[0][0])
        collision_free = injective and set(stmt.domain.axes).issubset(covered)
    else:
        covered_axes: Set[str] = set()
        all_tables_unique = True
        for idx in stmt.indices:
            simp = simplify_index(idx)
            if isinstance(simp, IndirectIndex):
                t_tv = tensor_map[simp.table]
                if t_tv.index_contract is None or not (
                    t_tv.index_contract.unique or t_tv.index_contract.is_permutation
                ):
                    all_tables_unique = False
                covered_axes.update(index_referenced_axes(simp))
            elif isinstance(simp, ValueToIndex):
                all_tables_unique = False
            elif isinstance(simp, AxisRef):
                covered_axes.add(simp.name)
            elif isinstance(simp, LinearIndex):
                covered_axes.update(a for a, c in simp.terms if c != 0)
        collision_free = all_tables_unique and set(stmt.domain.axes).issubset(covered_axes)

    strides_bits = tv.effective_strides_bits()
    eb = tv.element_bits()
    contig_width = 1
    for d, s in enumerate(strides_bits):
        if abs(s) == eb and tv.shape[d] > 1:
            ax_name = _contiguous_axis_from_unit_index(stmt.indices[d])
            if ax_name is not None and ax_name in axis_map:
                contig_width = axis_map[ax_name].extent
                break

    return UpdateInfo(
        stmt_index=stmt_index,
        target_tensor=stmt.target,
        combine=stmt.combine,
        domain_points=domain_stats.active_points,
        collision_free=collision_free,
        require_atomic_visibility=stmt.require_atomic_visibility,
        dtype=tv.dtype,
        contiguous_width_elems=contig_width,
        index_class=idx_class,
    )


# ---------------------------------------------------------------------------
# Automatic Statement Dependence Graph Extraction
# ---------------------------------------------------------------------------


def _infer_dependencies(statements: Sequence[StatementAnalysis]) -> DependenceInfo:
    n = len(statements)
    edges: List[Tuple[int, int]] = []
    parallel_chunk_axes: Dict[Tuple[int, int], Tuple[str, ...]] = {}

    for i in range(n):
        si = statements[i]
        wi_bases = set(si.writes_bases)
        ri_bases = set(si.reads_bases)
        for j in range(i + 1, n):
            sj = statements[j]
            wj_bases = set(sj.writes_bases)
            rj_bases = set(sj.reads_bases)

            var_dep = si.writes_var is not None and si.writes_var in sj.reads_vars
            raw_base = bool(wi_bases & rj_bases)
            waw_base = bool(wi_bases & wj_bases)
            war_base = bool(ri_bases & wj_bases)

            if var_dep or raw_base or waw_base or war_base:
                edge = (i, j)
                edges.append(edge)
                if si.is_collective or sj.is_collective:
                    parallel_chunk_axes[edge] = ()
                else:
                    si_axes = si.domain_stats.axes
                    sj_axes_set = set(sj.domain_stats.axes)
                    sj_reduced_axes: Set[str] = set()
                    for r in sj.reductions:
                        sj_reduced_axes.update(r.reduction_axes)
                    for sc in sj.scans:
                        sj_reduced_axes.add(sc.scan_axis)
                    shared = tuple(
                        a for a in si_axes if a in sj_axes_set and a not in sj_reduced_axes
                    )
                    parallel_chunk_axes[edge] = shared

    adj: Dict[int, Set[int]] = {i: set() for i in range(n)}
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    visited: Set[int] = set()
    groups: List[Tuple[int, ...]] = []
    for i in range(n):
        if i in visited:
            continue
        stack = [i]
        comp: List[int] = []
        visited.add(i)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        comp.sort()
        groups.append(tuple(comp))

    return DependenceInfo(
        edges=tuple(edges),
        independent_groups=tuple(groups),
        parallel_chunk_axes=parallel_chunk_axes,
    )


# ---------------------------------------------------------------------------
# Top-Level Target-Independent Workload Analyzer
# ---------------------------------------------------------------------------


def _infer_stmt_shard_divisors(
    stmt: Statement,
    spec: WorkloadSpec,
    tensor_map: Mapping[str, TensorView],
) -> Dict[str, int]:
    if isinstance(stmt, Collective) or not spec.mesh.axes:
        return {}

    axis_divisors: Dict[str, int] = {}

    def _record_sharding(t_name: str, indices: Tuple[IndexExpr, ...]) -> None:
        tv = tensor_map[t_name]
        if not tv.ownership.sharding:
            return
        for dim, m_ax in enumerate(tv.ownership.sharding):
            if m_ax is None:
                continue
            m_size = spec.mesh.axis_size(m_ax)
            ax_name = _dim_single_axis(indices[dim])
            if ax_name is not None:
                prev = axis_divisors.get(ax_name, 1)
                if m_size > prev:
                    axis_divisors[ax_name] = m_size

    for node, _ in walk_ast_scoped(stmt.expr):
        if isinstance(node, Load):
            _record_sharding(node.tensor, node.indices)
    if isinstance(stmt, StoreOutput):
        _record_sharding(stmt.tensor, stmt.indices)
    elif isinstance(stmt, Update):
        _record_sharding(stmt.target, stmt.indices)

    return axis_divisors


def _tensor_shard_factor(tv: TensorView, spec: WorkloadSpec) -> int:
    if not tv.ownership.sharding:
        return 1
    factor = 1
    for m_ax in tv.ownership.sharding:
        if m_ax is not None:
            factor *= spec.mesh.axis_size(m_ax)
    return factor


def _subtract_closed_int_range(
    ranges: Sequence[Tuple[int, int]],
    cut_lo: int,
    cut_hi: int,
) -> List[Tuple[int, int]]:
    if cut_lo > cut_hi or not ranges:
        return list(ranges)
    out: List[Tuple[int, int]] = []
    for ra, rb in ranges:
        if rb < cut_lo or ra > cut_hi:
            out.append((ra, rb))
            continue
        if ra < cut_lo:
            out.append((ra, cut_lo - 1))
        if rb > cut_hi:
            out.append((cut_hi + 1, rb))
    return out


def _subtract_intervals_from_bit_ap(
    ap: Tuple[int, int, int, int],
    ex_ivs: Sequence[Tuple[int, int]],
) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int]]]:
    """Subtract canonical merged bit intervals `ex_ivs` from `ap = (step_bits, elem_bits, lo_off, hi_off)`."""
    if not ex_ivs:
        return [ap], []
    step, eb, lo_off, hi_off = ap
    n_elems = (hi_off - lo_off) // step + 1
    k_ranges: List[Tuple[int, int]] = [(0, n_elems - 1)]
    partial_ivs: List[Tuple[int, int]] = []

    for w_lo, w_hi in ex_ivs:
        if w_hi <= lo_off or w_lo >= hi_off + eb or not k_ranges:
            continue
        k_first = max(0, _ceil_div(w_lo - eb + 1 - lo_off, step))
        k_last = min(n_elems - 1, (w_hi - 1 - lo_off) // step)
        if k_first > k_last:
            continue
        if k_first == k_last:
            if any(ra <= k_first <= rb for ra, rb in k_ranges):
                elem_lo = lo_off + k_first * step
                partial_ivs.extend(_subtract_bit_intervals([(elem_lo, elem_lo + eb)], ex_ivs))
                k_ranges = _subtract_closed_int_range(k_ranges, k_first, k_first)
        else:
            if w_lo > lo_off + k_first * step and any(ra <= k_first <= rb for ra, rb in k_ranges):
                elem_lo = lo_off + k_first * step
                partial_ivs.extend(_subtract_bit_intervals([(elem_lo, elem_lo + eb)], ex_ivs))
            if w_hi < lo_off + k_last * step + eb and any(ra <= k_last <= rb for ra, rb in k_ranges):
                elem_lo = lo_off + k_last * step
                partial_ivs.extend(_subtract_bit_intervals([(elem_lo, elem_lo + eb)], ex_ivs))
            k_ranges = _subtract_closed_int_range(k_ranges, k_first, k_last)

    rem_aps = [
        (step, eb, lo_off + ka * step, lo_off + kb * step)
        for ka, kb in k_ranges
        if kb >= ka
    ]
    return rem_aps, _merge_bit_intervals(partial_ivs)


def _merge_congruent_bit_aps(
    aps: Sequence[Tuple[int, int, int, int]],
) -> List[Tuple[int, int, int, int]]:
    """Merge overlapping or adjacent 1D bit progressions sharing `(step_bits, elem_bits, residue)`."""
    if not aps:
        return []
    groups: Dict[Tuple[int, int, int], List[Tuple[int, int]]] = {}
    for step, eb, lo_off, hi_off in aps:
        res = lo_off % step
        k_lo = (lo_off - res) // step
        k_hi = (hi_off - res) // step
        groups.setdefault((step, eb, res), []).append((k_lo, k_hi))

    merged_out: List[Tuple[int, int, int, int]] = []
    for (step, eb, res), k_list in groups.items():
        k_sorted = sorted(k_list)
        cur_lo, cur_hi = k_sorted[0]
        for nxt_lo, nxt_hi in k_sorted[1:]:
            if nxt_lo <= cur_hi + 1:
                if nxt_hi > cur_hi:
                    cur_hi = nxt_hi
            else:
                merged_out.append((step, eb, res + cur_lo * step, res + cur_hi * step))
                cur_lo, cur_hi = nxt_lo, nxt_hi
        merged_out.append((step, eb, res + cur_lo * step, res + cur_hi * step))
    return merged_out


def _bit_aps_provably_disjoint(
    ap_a: Tuple[int, int, int, int],
    ap_b: Tuple[int, int, int, int],
) -> bool:
    """Return True if two 1D bit progressions are provably bit-disjoint via spans or residue mod gcd."""
    step_a, eb_a, lo_a, hi_a = ap_a
    step_b, eb_b, lo_b, hi_b = ap_b
    if hi_a + eb_a <= lo_b or hi_b + eb_b <= lo_a:
        return True
    g = math.gcd(step_a, step_b)
    if eb_a + eb_b > g:
        return False
    ra = lo_a % g
    rb = lo_b % g
    if ra <= rb:
        return (ra + eb_a <= rb) and (rb + eb_b <= ra + g)
    return (rb + eb_b <= ra) and (ra + eb_a <= rb + g)


def _resolve_base_footprint_bounds(
    ex_ivs_init: Sequence[Tuple[int, int]],
    aps_init: Sequence[Tuple[int, int, int, int]],
    unplaced_items: Sequence[Tuple[Tuple[int, int], int, int, bool]],
    base_capacity_bits: Optional[int],
    extra_non_compulsory_upper_bits: int = 0,
    tainted_by_unplaced_prior_write: bool = False,
) -> Tuple[int, int, bool]:
    """Compute `(lower_bits, upper_bits, is_exact)` for a single physical base tensor."""
    ex_ivs = _merge_bit_intervals(ex_ivs_init)
    merged_aps = _merge_congruent_bit_aps(aps_init)

    # Subtract `ex_ivs` from every merged progression; if partial bit cuts arise, merge & re-subtract once
    rem_aps: List[Tuple[int, int, int, int]] = []
    extra_partials: List[Tuple[int, int]] = []
    for ap in merged_aps:
        r_list, p_list = _subtract_intervals_from_bit_ap(ap, ex_ivs)
        rem_aps.extend(r_list)
        extra_partials.extend(p_list)
    if extra_partials:
        ex_ivs = _merge_bit_intervals(list(ex_ivs) + extra_partials)
        rem_aps2: List[Tuple[int, int, int, int]] = []
        for ap in rem_aps:
            r_list2, _ = _subtract_intervals_from_bit_ap(ap, ex_ivs)
            rem_aps2.extend(r_list2)
        rem_aps = _merge_congruent_bit_aps(rem_aps2)

    ex_bits = _total_interval_bits(ex_ivs)

    # Build items `(kind, ap_or_None, span, net_floor_bits, net_upper_bits, is_exact)` disjoint from `ex_ivs`
    items: List[
        Tuple[
            str,
            Optional[Tuple[int, int, int, int]],
            Tuple[int, int],
            int,
            int,
            bool,
        ]
    ] = []
    for ap in rem_aps:
        step, eb, lo_off, hi_off = ap
        n_el = (hi_off - lo_off) // step + 1
        ap_bits = n_el * eb
        items.append(("ap", ap, (lo_off, hi_off + eb), ap_bits, ap_bits, True))

    for b_span, floor_b, upper_b, card_exact in unplaced_items:
        s_lo, s_hi = b_span
        span_len = max(0, s_hi - s_lo)
        already_ex = _intersect_bit_intervals_measure(ex_ivs, b_span)
        avail_out = max(0, span_len - already_ex)
        net_fl = min(avail_out, max(0, floor_b - already_ex))
        net_up = min(avail_out, max(net_fl, upper_b))
        item_exact = bool(card_exact and already_ex == 0 and net_fl == net_up)
        if net_up > 0 or not item_exact:
            items.append(("unplaced", None, b_span, net_fl, net_up, item_exact))

    # Connected components of potentially overlapping items
    n_it = len(items)
    adj: List[List[int]] = [[] for _ in range(n_it)]
    for i in range(n_it):
        ki, api, sp_i, _, _, _ = items[i]
        for j in range(i + 1, n_it):
            kj, apj, sp_j, _, _, _ = items[j]
            if sp_i[1] <= sp_j[0] or sp_j[1] <= sp_i[0]:
                disjoint = True
            elif ki == "ap" and kj == "ap" and api is not None and apj is not None:
                disjoint = _bit_aps_provably_disjoint(api, apj)
            else:
                disjoint = False
            if not disjoint:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * n_it
    total_lower = ex_bits
    total_upper = ex_bits
    all_exact = (extra_non_compulsory_upper_bits == 0) and (not tainted_by_unplaced_prior_write)

    for i in range(n_it):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp_idx: List[int] = []
        while stack:
            cur = stack.pop()
            comp_idx.append(cur)
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)

        if len(comp_idx) == 1:
            _, _, _, fl0, up0, ex0 = items[comp_idx[0]]
            c_lo = fl0
            c_up = up0
            c_ex = ex0 and (c_lo == c_up)
        else:
            span_lo = min(items[u][2][0] for u in comp_idx)
            span_hi = max(items[u][2][1] for u in comp_idx)
            comp_avail = max(
                0,
                (span_hi - span_lo)
                - _intersect_bit_intervals_measure(ex_ivs, (span_lo, span_hi)),
            )
            c_up = min(comp_avail, sum(items[u][4] for u in comp_idx))
            c_lo = min(c_up, max(items[u][3] for u in comp_idx))
            c_ex = all(items[u][5] for u in comp_idx) and (c_lo == c_up)

        total_lower += c_lo
        total_upper += c_up
        if not c_ex:
            all_exact = False

    total_upper += max(0, extra_non_compulsory_upper_bits)
    if base_capacity_bits is not None and base_capacity_bits >= 0:
        total_upper = min(base_capacity_bits, total_upper)
        total_lower = min(total_lower, total_upper)
    if total_lower != total_upper:
        all_exact = False
    return total_lower, total_upper, all_exact


def analyze_workload(
    spec: WorkloadSpec,
    binding: Optional[WorkloadBinding] = None,
) -> AnalyzedWorkload:
    """Perform 100% target-independent algebraic semantic analysis on `spec`."""
    spec.validate()
    spec.audit_purity()

    axis_map: Dict[str, AxisDecl] = {a.name: a for a in spec.all_axes()}
    tensor_map: Dict[str, TensorView] = {t.name: t for t in spec.tensors}

    var_dtypes: Dict[str, DType] = {}
    var_shapes: Dict[str, Tuple[int, ...]] = {}
    var_is_bit_decoded: Dict[str, bool] = {}
    var_access_classes: Dict[str, IndexClass] = {}
    state_at_dtypes: Dict[Tuple[str, str], DType] = {}

    statements: List[StatementAnalysis] = []
    all_contractions: List[ContractionInfo] = []
    all_reductions: List[ReductionInfo] = []
    all_scans: List[ScanInfo] = []
    all_updates: List[UpdateInfo] = []
    all_collectives: List[CollectiveAnalysis] = []
    total_ops: Dict[str, float] = {}
    total_cvt_pairs: Dict[Tuple[str, str], int] = {}
    total_vfp_by_dt: Dict[str, int] = {}

    for idx, stmt in enumerate(spec.body):
        if isinstance(stmt, Collective):
            coll_info = analyze_collective(
                stmt_index=idx,
                stmt=stmt,
                spec=spec,
                tensor_map=tensor_map,
                binding=binding,
            )
            all_collectives.append(coll_info)
            statements.append(
                StatementAnalysis(
                    stmt_index=idx,
                    stmt_kind="Collective",
                    domain_stats=DomainStats(
                        (), 1, 1, 1.0, 1, 1.0, 1, 1.0, Cardinality.exact(1), False
                    ),
                    accesses=(),
                    contractions=(),
                    reductions=(),
                    scans=(),
                    updates=(),
                    logical_op_counts={},
                    intra_iter_dep_depth=0,
                    serial_loop_steps=0,
                    reads_vars=(),
                    writes_var=None,
                    reads_bases=(coll_info.input_base,),
                    writes_bases=(coll_info.output_base,),
                    is_collective=True,
                    collective_info=coll_info,
                )
            )
            continue

        stmt_kind = type(stmt).__name__
        domain_stats = analyze_domain(stmt.domain, axis_map, spec.global_predicates, binding)
        accesses = analyze_accesses(
            stmt, domain_stats, axis_map, tensor_map, spec.global_predicates, binding
        )
        shard_divisors = _infer_stmt_shard_divisors(stmt, spec, tensor_map)

        (
            op_counts,
            contractions,
            reductions,
            scans,
            dep_depth,
            serial_steps,
            stmt_cvt_pairs,
            stmt_vfp_by_dt,
        ) = _count_statement_ops(
            stmt=stmt,
            stmt_index=idx,
            domain_stats=domain_stats,
            axis_map=axis_map,
            tensor_map=tensor_map,
            var_dtypes=var_dtypes,
            var_is_bit_decoded=var_is_bit_decoded,
            var_access_classes=var_access_classes,
            state_at_dtypes=state_at_dtypes,
            numerics=spec.numerics,
            global_predicates=spec.global_predicates,
            shard_divisors=shard_divisors,
            binding=binding,
            var_shapes=var_shapes,
        )

        max_ind = max((a.indirect_depth for a in accesses), default=0)
        if max_ind >= 2:
            dep_depth = max(dep_depth, max_ind)

        stmt_updates: Tuple[UpdateInfo, ...] = ()
        if isinstance(stmt, Update):
            u_info = _analyze_update_stmt(stmt, idx, domain_stats, axis_map, tensor_map)
            stmt_updates = (u_info,)
            all_updates.append(u_info)

        reads_vars_list: List[str] = []
        reads_bases_list: List[str] = []
        live_stmt_nodes = _walk_live_expr_nodes(
            stmt.expr,
            stmt.domain.axes,
            stmt.domain.predicates,
            domain_stats,
            axis_map,
            spec.global_predicates,
            binding,
        )
        for node in live_stmt_nodes:
            if isinstance(node, Var):
                if node.name not in reads_vars_list:
                    reads_vars_list.append(node.name)
            elif isinstance(node, StateAt):
                if node.scan_ref not in reads_vars_list:
                    reads_vars_list.append(node.scan_ref)
            elif isinstance(node, Load):
                b = tensor_map[node.tensor].base or node.tensor
                if b not in reads_bases_list:
                    reads_bases_list.append(b)
            elif isinstance(node, IndirectIndex):
                tb = tensor_map[node.table].base or node.table
                if tb not in reads_bases_list:
                    reads_bases_list.append(tb)

        # Also check SegmentedAxis bound expressions referenced by active axes in this statement
        for a_name in domain_stats.axes:
            a_decl = axis_map[a_name]
            if isinstance(a_decl, SegmentedAxis):
                for bound_e in (a_decl.lower, a_decl.upper):
                    if isinstance(bound_e, Expr):
                        for node, _ in walk_ast_scoped(bound_e):
                            if isinstance(node, Load):
                                b = tensor_map[node.tensor].base or node.tensor
                                if b not in reads_bases_list:
                                    reads_bases_list.append(b)

        writes_var: Optional[str] = None
        writes_bases: Tuple[str, ...] = ()
        if isinstance(stmt, LetBinding):
            writes_var = stmt.name
            inferred_dt = stmt.value_dtype or _infer_expr_dtype(
                stmt.expr, tensor_map, var_dtypes, None, state_at_dtypes
            )
            var_dtypes[stmt.name] = inferred_dt
            if isinstance(stmt.expr, Scan):
                slot0 = stmt.expr.slots[0]
                slot0_shape = tuple(sa.extent for sa in slot0.axes)
                if stmt.expr.emit == "prefix":
                    var_shapes[stmt.name] = (
                        tuple(axis_map[a].extent for a in stmt.domain.axes)
                        + (axis_map[stmt.expr.axis].extent,)
                        + slot0_shape
                    )
                else:
                    var_shapes[stmt.name] = tuple(axis_map[a].extent for a in stmt.domain.axes) + slot0_shape
            elif isinstance(stmt.expr, Fold) and stmt.expr.emit == "prefix":
                var_shapes[stmt.name] = tuple(axis_map[a].extent for a in stmt.domain.axes + stmt.expr.axes)
            else:
                var_shapes[stmt.name] = tuple(axis_map[a].extent for a in stmt.domain.axes)
            var_is_bit_decoded[stmt.name] = _expr_is_bit_decoded(
                stmt.expr, tensor_map, var_is_bit_decoded
            )
            var_access_classes[stmt.name] = _expr_access_class(
                stmt.expr, tensor_map, var_access_classes
            )
            if isinstance(stmt.expr, Scan):
                for sl in stmt.expr.slots:
                    state_at_dtypes[(stmt.name, sl.name)] = sl.dtype
        elif isinstance(stmt, StoreOutput):
            writes_bases = (tensor_map[stmt.tensor].base or stmt.tensor,)
            for index_e in stmt.indices:
                for node, _ in walk_ast_scoped(index_e):
                    if isinstance(node, (Load, IndirectIndex)):
                        t_n = node.tensor if isinstance(node, Load) else node.table
                        tb = tensor_map[t_n].base or t_n
                        if tb not in reads_bases_list:
                            reads_bases_list.append(tb)
        elif isinstance(stmt, Update):
            writes_bases = (tensor_map[stmt.target].base or stmt.target,)
            if writes_bases[0] not in reads_bases_list:
                reads_bases_list.append(writes_bases[0])
            for index_e in stmt.indices:
                for node, _ in walk_ast_scoped(index_e):
                    if isinstance(node, (Load, IndirectIndex)):
                        t_n = node.tensor if isinstance(node, Load) else node.table
                        tb = tensor_map[t_n].base or t_n
                        if tb not in reads_bases_list:
                            reads_bases_list.append(tb)

        all_contractions.extend(contractions)
        all_reductions.extend(reductions)
        all_scans.extend(scans)
        _merge_op_counts(total_ops, op_counts)
        for pk, pv in stmt_cvt_pairs.items():
            total_cvt_pairs[pk] = total_cvt_pairs.get(pk, 0) + pv
        for dk, dv in stmt_vfp_by_dt.items():
            total_vfp_by_dt[dk] = total_vfp_by_dt.get(dk, 0) + dv

        statements.append(
            StatementAnalysis(
                stmt_index=idx,
                stmt_kind=stmt_kind,
                domain_stats=domain_stats,
                accesses=accesses,
                contractions=contractions,
                reductions=reductions,
                scans=scans,
                updates=stmt_updates,
                logical_op_counts=op_counts,
                intra_iter_dep_depth=dep_depth,
                serial_loop_steps=serial_steps,
                reads_vars=tuple(reads_vars_list),
                writes_var=writes_var,
                reads_bases=tuple(reads_bases_list),
                writes_bases=writes_bases,
                is_collective=False,
                collective_info=None,
            )
        )

    online_chains = _detect_online_monoid_chains(spec, axis_map, var_dtypes)
    ownership_mismatches = analyze_ownership_mismatches(spec)
    dependencies = _infer_dependencies(statements)

    # Physical bit capacity per base tensor (for conservative upper-bound capping)
    base_tv_spans: Dict[str, List[Tuple[int, int]]] = {}
    for tv in spec.tensors:
        bname = tv.base or tv.name
        eb_tv = tv.element_bits()
        if not tv.shape:
            base_tv_spans.setdefault(bname, []).append((tv.origin_bits, tv.origin_bits + eb_tv))
        elif all(ext > 0 for ext in tv.shape):
            st_tv = tv.effective_strides_bits()
            lo_tv = tv.origin_bits + sum(
                min(0, (ext - 1) * st) for ext, st in zip(tv.shape, st_tv)
            )
            hi_tv = (
                tv.origin_bits
                + sum(max(0, (ext - 1) * st) for ext, st in zip(tv.shape, st_tv))
                + eb_tv
            )
            base_tv_spans.setdefault(bname, []).append((lo_tv, hi_tv))
    base_capacity_bits_map: Dict[str, int] = {
        b: _total_interval_bits(_merge_bit_intervals(ivs))
        for b, ivs in base_tv_spans.items()
    }

    # Compute exact alias-aware compulsory read and write bits via bit-interval + progression union per `base`
    exact_read_intervals_by_base: Dict[str, List[Tuple[int, int]]] = {}
    read_aps_by_base: Dict[str, List[Tuple[int, int, int, int]]] = {}
    unplaced_reads_by_base: Dict[str, List[Tuple[Tuple[int, int], int, int, bool]]] = {}
    non_compulsory_read_upper_by_base: Dict[str, int] = {}
    tainted_read_by_prior_unplaced_write: Set[str] = set()

    exact_written_intervals_by_base: Dict[str, List[Tuple[int, int]]] = {}
    unplaced_written_by_base: Dict[str, List[Tuple[Tuple[int, int], int]]] = {}
    exact_all_write_intervals_by_base: Dict[str, List[Tuple[int, int]]] = {}
    write_aps_by_base: Dict[str, List[Tuple[int, int, int, int]]] = {}
    unplaced_writes_by_base: Dict[str, List[Tuple[Tuple[int, int], int, int, bool]]] = {}
    base_shard_factors: Dict[str, int] = {}

    def _prior_unplaced_write_overlap(base_n: str, span: Optional[Tuple[int, int]]) -> int:
        if span is None:
            return 0
        s_lo, s_hi = span
        ov = 0
        for w_sp, w_up in unplaced_written_by_base.get(base_n, ()):
            inter = min(s_hi, w_sp[1]) - max(s_lo, w_sp[0])
            if inter > 0:
                ov += min(inter, w_up)
        return ov

    def _record_cold_read_access(acc_obj: AccessInfo, base_n: str, eb_n: int) -> None:
        if not acc_obj.is_compulsory:
            if acc_obj.cardinality.upper_bound > 0:
                non_compulsory_read_upper_by_base[base_n] = (
                    non_compulsory_read_upper_by_base.get(base_n, 0)
                    + acc_obj.cardinality.upper_bound * eb_n
                )
            return
        if acc_obj.cardinality.upper_bound <= 0:
            return

        acc_ivs = list(acc_obj.compulsory_bit_intervals)
        acc_ap = acc_obj.compulsory_bit_progression
        b_span = acc_obj.bounding_bit_span
        floor_bits = acc_obj.cardinality.lower_bound * eb_n
        upper_bits = acc_obj.cardinality.upper_bound * eb_n
        card_exact = acc_obj.cardinality.proof == "exact"
        prior_w_ivs = exact_written_intervals_by_base.get(base_n, [])
        unp_w_ov = _prior_unplaced_write_overlap(base_n, b_span)

        if acc_ivs and unp_w_ov == 0:
            cold_unread = _subtract_bit_intervals(acc_ivs, prior_w_ivs)
            if cold_unread:
                exact_read_intervals_by_base[base_n] = _merge_bit_intervals(
                    exact_read_intervals_by_base.get(base_n, []) + cold_unread
                )
            return

        if acc_ap is not None and unp_w_ov == 0:
            rem_aps, part_ivs = _subtract_intervals_from_bit_ap(acc_ap, prior_w_ivs)
            if part_ivs:
                exact_read_intervals_by_base[base_n] = _merge_bit_intervals(
                    exact_read_intervals_by_base.get(base_n, []) + part_ivs
                )
            if rem_aps:
                read_aps_by_base.setdefault(base_n, []).extend(rem_aps)
            return

        if unp_w_ov > 0:
            tainted_read_by_prior_unplaced_write.add(base_n)

        if b_span is not None and upper_bits > 0:
            written_in_span = _intersect_bit_intervals_measure(prior_w_ivs, b_span)
            rem_floor = max(0, floor_bits - written_in_span - unp_w_ov)
            rem_upper = max(rem_floor, upper_bits - (written_in_span if floor_bits == upper_bits and (b_span[1] - b_span[0]) == upper_bits else 0))
            is_ex_item = bool(card_exact and written_in_span == 0 and unp_w_ov == 0)
            if rem_upper > 0 or not is_ex_item:
                unplaced_reads_by_base.setdefault(base_n, []).append(
                    (b_span, rem_floor, rem_upper, is_ex_item)
                )

    def _record_write_access(acc_obj: AccessInfo, base_n: str, eb_n: int) -> None:
        if not acc_obj.is_compulsory or acc_obj.cardinality.upper_bound <= 0:
            return
        acc_ivs = list(acc_obj.compulsory_bit_intervals)
        acc_ap = acc_obj.compulsory_bit_progression
        b_span = acc_obj.bounding_bit_span
        floor_bits = acc_obj.cardinality.lower_bound * eb_n
        upper_bits = acc_obj.cardinality.upper_bound * eb_n
        card_exact = acc_obj.cardinality.proof == "exact"

        if acc_ivs:
            exact_all_write_intervals_by_base[base_n] = _merge_bit_intervals(
                exact_all_write_intervals_by_base.get(base_n, []) + acc_ivs
            )
            exact_written_intervals_by_base[base_n] = _merge_bit_intervals(
                exact_written_intervals_by_base.get(base_n, []) + acc_ivs
            )
        elif acc_ap is not None:
            write_aps_by_base.setdefault(base_n, []).append(acc_ap)
            if b_span is not None:
                unplaced_written_by_base.setdefault(base_n, []).append((b_span, upper_bits))
        elif b_span is not None and upper_bits > 0:
            unplaced_writes_by_base.setdefault(base_n, []).append(
                (b_span, floor_bits, upper_bits, card_exact)
            )
            unplaced_written_by_base.setdefault(base_n, []).append((b_span, upper_bits))

    for sa in statements:
        if sa.is_collective:
            continue
        for acc in sa.accesses:
            tv = tensor_map[acc.tensor_name]
            base = tv.base or tv.name
            eb = tv.element_bits()
            sf = _tensor_shard_factor(tv, spec)
            if sf > base_shard_factors.get(base, 1):
                base_shard_factors[base] = sf

            if acc.role in ("read", "indirect_table"):
                _record_cold_read_access(acc, base, eb)
            elif acc.role == "write":
                _record_write_access(acc, base, eb)
            elif acc.role == "update":
                _record_cold_read_access(acc, base, eb)
                _record_write_access(acc, base, eb)

    all_read_bases = (
        set(exact_read_intervals_by_base.keys())
        | set(read_aps_by_base.keys())
        | set(unplaced_reads_by_base.keys())
        | set(non_compulsory_read_upper_by_base.keys())
    )
    compulsory_read_bits = 0
    compulsory_read_upper_bits = 0
    compulsory_read_exact = True
    for base in sorted(all_read_bases):
        r_lo, r_up, r_ex = _resolve_base_footprint_bounds(
            ex_ivs_init=exact_read_intervals_by_base.get(base, []),
            aps_init=read_aps_by_base.get(base, []),
            unplaced_items=unplaced_reads_by_base.get(base, []),
            base_capacity_bits=base_capacity_bits_map.get(base),
            extra_non_compulsory_upper_bits=non_compulsory_read_upper_by_base.get(base, 0),
            tainted_by_unplaced_prior_write=(base in tainted_read_by_prior_unplaced_write),
        )
        sf = base_shard_factors.get(base, 1)
        compulsory_read_bits += _ceil_div(r_lo, sf)
        compulsory_read_upper_bits += _ceil_div(r_up, sf)
        if not r_ex:
            compulsory_read_exact = False

    all_write_bases = (
        set(exact_all_write_intervals_by_base.keys())
        | set(write_aps_by_base.keys())
        | set(unplaced_writes_by_base.keys())
    )
    compulsory_write_bits = 0
    for base in sorted(all_write_bases):
        w_lo, _, _ = _resolve_base_footprint_bounds(
            ex_ivs_init=exact_all_write_intervals_by_base.get(base, []),
            aps_init=write_aps_by_base.get(base, []),
            unplaced_items=unplaced_writes_by_base.get(base, []),
            base_capacity_bits=base_capacity_bits_map.get(base),
        )
        compulsory_write_bits += _ceil_div(w_lo, base_shard_factors.get(base, 1))

    return AnalyzedWorkload(
        spec=spec,
        binding=binding,
        axis_map=axis_map,
        tensor_map=tensor_map,
        statements=tuple(statements),
        contractions=tuple(all_contractions),
        reductions=tuple(all_reductions),
        scans=tuple(all_scans),
        online_chains=online_chains,
        updates=tuple(all_updates),
        collectives=tuple(all_collectives),
        ownership_mismatches=ownership_mismatches,
        dependencies=dependencies,
        compulsory_read_bits=compulsory_read_bits,
        compulsory_write_bits=compulsory_write_bits,
        compulsory_read_bytes=float(compulsory_read_bits) / 8.0,
        compulsory_write_bytes=float(compulsory_write_bits) / 8.0,
        total_logical_op_counts=total_ops,
        compulsory_read_exact=compulsory_read_exact,
        compulsory_read_upper_bits=compulsory_read_upper_bits,
        compulsory_conversion_op_counts=total_cvt_pairs,
        compulsory_vector_fp_flops_by_dtype=total_vfp_by_dt,
    )


__all__ = [
    "IndexClass",
    "CardinalityProof",
    "Cardinality",
    "DomainStats",
    "AccessInfo",
    "ContractionInfo",
    "ReductionInfo",
    "ScanInfo",
    "OnlineMonoidChain",
    "UpdateInfo",
    "StatementAnalysis",
    "DependenceInfo",
    "AnalyzedWorkload",
    "simplify_index",
    "classify_index",
    "classify_indices",
    "compute_access_cardinality",
    "analyze_domain",
    "analyze_accesses",
    "analyze_workload",
]
