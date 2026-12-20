"""Graph-free, template-free indexed workload specification, purity audit, and renaming."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, fields, is_dataclass
from types import MappingProxyType
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple, Union

from .dtypes import BitEncoding, DType
from .expressions import (
    AddIndex,
    AffinePredicate,
    Axis,
    Binary,
    BitExtract,
    ConstInt,
    ConstVal,
    Domain,
    Expr,
    FloorDivIndex,
    Fold,
    Guard,
    IndexExpr,
    IndexToValue,
    IndirectIndex,
    Load,
    ModIndex,
    MulIndex,
    Prev,
    Scan,
    SignExtend,
    StateAt,
    StateSlot,
    Unary,
    ValueToIndex,
    Var,
    index_referenced_axes,
    rename_domain,
    rename_expr,
    rename_index,
    rename_predicate,
)
from .numerics import NumericalContract

TensorRole = Literal["input", "output", "inout"]
MemorySpace = Literal["device", "device_finegrained", "host_pinned", "host_pageable", "peer"]
UpdateCombine = Literal["sum", "max", "min", "cas_inc"]
CollectiveOp = Literal[
    "allreduce",
    "allgather",
    "reducescatter",
    "alltoall",
    "broadcast",
    "p2p",
    "rdma_transfer",
    "host_transfer",
]
CollectiveReduction = Literal["sum", "max", "min"]
TransferDirection = Literal["h2d", "d2h", "write", "read"]

_TENSOR_ROLES = frozenset({"input", "output", "inout"})
_MEMORY_SPACES = frozenset({"device", "device_finegrained", "host_pinned", "host_pageable", "peer"})
_UPDATE_COMBINES = frozenset({"sum", "max", "min", "cas_inc"})
_COLLECTIVE_OPS = frozenset(
    {
        "allreduce",
        "allgather",
        "reducescatter",
        "alltoall",
        "broadcast",
        "p2p",
        "rdma_transfer",
        "host_transfer",
    }
)
_MESH_COLLECTIVE_OPS = frozenset({"allreduce", "allgather", "reducescatter", "alltoall", "broadcast"})
_COLLECTIVE_REDUCTIONS = frozenset({"sum", "max", "min"})
_TRANSFER_DIRECTIONS = frozenset({"h2d", "d2h", "write", "read"})

_FORBIDDEN_ATTR_NAMES = frozenset(
    {
        "tags",
        "candidates",
        "candidate_dags",
        "tile_candidates",
        "block_threads_candidates",
        "op_name",
        "op_type",
        "op_kind",
        "dag_id",
        "edges",
        "tensor_edges",
        "concurrent_blocks",
        "instruction_counts",
        "hw_hints",
        "schedule",
        "tiling",
    }
)

_FORBIDDEN_HW_INSTR_RE = re.compile(
    r"(?:^|[^a-z0-9])((?:mma|vfma|valu|ialu|imad|sfu)_[a-z0-9_]+|ldg_sts|shfl_xor|__shfl)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


def _check_non_empty_str(val: object, label: str) -> str:
    if not isinstance(val, str) or not val:
        raise ValueError(f"{label} must be a non-empty string, got {val!r}")
    return val


def _check_strict_int(val: object, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{label} must be an int (not bool), got {val!r}")
    return val


@dataclass(frozen=True)
class SegmentedAxis:
    """Variable-length half-open `[lower, upper)` axis parameterized by `parent_axes`."""

    name: str
    parent_axes: Tuple[str, ...]
    lower: Union[int, Expr]
    upper: Union[int, Expr]
    static_upper_bound: int

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "SegmentedAxis.name")
        if not isinstance(self.parent_axes, tuple):
            raise TypeError("SegmentedAxis.parent_axes must be a tuple of axis names")
        seen: Set[str] = set()
        for p in self.parent_axes:
            _check_non_empty_str(p, "SegmentedAxis.parent_axes element")
            if p == self.name:
                raise ValueError(f"SegmentedAxis({self.name!r}) cannot list itself as a parent axis")
            if p in seen:
                raise ValueError(f"Duplicate parent axis {p!r} in SegmentedAxis({self.name!r})")
            seen.add(p)

        if not isinstance(self.lower, Expr):
            _check_strict_int(self.lower, "SegmentedAxis.lower")
        if not isinstance(self.upper, Expr):
            _check_strict_int(self.upper, "SegmentedAxis.upper")

        sub = _check_strict_int(self.static_upper_bound, "SegmentedAxis.static_upper_bound")
        if sub <= 0:
            raise ValueError(f"SegmentedAxis({self.name!r}).static_upper_bound must be positive, got {sub}")

        if isinstance(self.lower, int) and isinstance(self.upper, int):
            span = max(0, self.upper - self.lower)
            if span > sub:
                raise ValueError(
                    f"SegmentedAxis({self.name!r}) constant span {span} exceeds static_upper_bound {sub}"
                )

    @property
    def extent(self) -> int:
        """Return static upper bound on segment length."""
        return self.static_upper_bound


AxisDecl = Union[Axis, SegmentedAxis]


@dataclass(frozen=True)
class WorkloadBinding:
    """Immutable concrete runtime workload facts kept strictly separate from math formulas."""

    segment_lengths: Mapping[str, Tuple[int, ...]] = field(default_factory=dict)
    scalar_bindings: Mapping[str, int] = field(default_factory=dict)
    token_destination_incidence: Optional[Mapping[int, Tuple[int, ...]]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.segment_lengths, Mapping):
            raise TypeError("WorkloadBinding.segment_lengths must be a Mapping")
        clean_seg: Dict[str, Tuple[int, ...]] = {}
        for k, vals in self.segment_lengths.items():
            ax_name = _check_non_empty_str(k, "WorkloadBinding.segment_lengths key")
            if not isinstance(vals, (tuple, list)):
                raise TypeError(f"segment_lengths[{ax_name!r}] must be a sequence of ints")
            tup: List[int] = []
            for v in vals:
                iv = _check_strict_int(v, f"segment_lengths[{ax_name!r}] element")
                if iv < 0:
                    raise ValueError(
                        f"segment_lengths[{ax_name!r}] must be >= 0 (0 for empty segment), got {iv}"
                    )
                tup.append(iv)
            clean_seg[ax_name] = tuple(tup)

        if not isinstance(self.scalar_bindings, Mapping):
            raise TypeError("WorkloadBinding.scalar_bindings must be a Mapping")
        clean_scalars: Dict[str, int] = {}
        for k, v in self.scalar_bindings.items():
            sk = _check_non_empty_str(k, "WorkloadBinding.scalar_bindings key")
            clean_scalars[sk] = _check_strict_int(v, f"scalar_bindings[{sk!r}]")

        clean_inc: Optional[Mapping[int, Tuple[int, ...]]] = None
        if self.token_destination_incidence is not None:
            if not isinstance(self.token_destination_incidence, Mapping):
                raise TypeError("WorkloadBinding.token_destination_incidence must be a Mapping or None")
            inc_dict: Dict[int, Tuple[int, ...]] = {}
            for src_tok, dst_seq in self.token_destination_incidence.items():
                tok_idx = _check_strict_int(src_tok, "token_destination_incidence key")
                if tok_idx < 0:
                    raise ValueError(f"token index must be >= 0, got {tok_idx}")
                if not isinstance(dst_seq, (tuple, list)):
                    raise TypeError("token_destination_incidence value must be a sequence of ints")
                dst_tup: List[int] = []
                for d in dst_seq:
                    di = _check_strict_int(d, "destination index")
                    if di < 0:
                        raise ValueError(f"destination index must be >= 0, got {di}")
                    dst_tup.append(di)
                inc_dict[tok_idx] = tuple(dst_tup)
            clean_inc = MappingProxyType(inc_dict)

        object.__setattr__(self, "segment_lengths", MappingProxyType(clean_seg))
        object.__setattr__(self, "scalar_bindings", MappingProxyType(clean_scalars))
        object.__setattr__(self, "token_destination_incidence", clean_inc)

    def __hash__(self) -> int:
        seg_items = tuple(sorted(self.segment_lengths.items()))
        scal_items = tuple(sorted(self.scalar_bindings.items()))
        inc_items = (
            None
            if self.token_destination_incidence is None
            else tuple(sorted(self.token_destination_incidence.items()))
        )
        return hash((seg_items, scal_items, inc_items))


@dataclass(frozen=True)
class LogicalMesh:
    """Logical multi-device mesh topology as named axes and sizes."""

    axes: Tuple[Tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.axes, tuple):
            raise TypeError("LogicalMesh.axes must be a tuple of (name, size) pairs")
        seen: Set[str] = set()
        for pair in self.axes:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(f"Invalid LogicalMesh axis entry {pair!r}")
            name = _check_non_empty_str(pair[0], "LogicalMesh axis name")
            size = _check_strict_int(pair[1], f"LogicalMesh axis {name!r} size")
            if size <= 0:
                raise ValueError(f"LogicalMesh axis {name!r} size must be positive, got {size}")
            if name in seen:
                raise ValueError(f"Duplicate LogicalMesh axis {name!r}")
            seen.add(name)

    @property
    def world_size(self) -> int:
        """Total number of logical ranks in the mesh."""
        result = 1
        for _, size in self.axes:
            result *= size
        return result

    @property
    def axis_names(self) -> Tuple[str, ...]:
        """Tuple of declared mesh axis names."""
        return tuple(name for name, _ in self.axes)

    def axis_size(self, name: str) -> int:
        """Return the size of a named mesh axis."""
        for ax_name, size in self.axes:
            if ax_name == name:
                return size
        raise KeyError(f"Unknown mesh axis {name!r}")


@dataclass(frozen=True)
class Ownership:
    """Logical distribution of a tensor across mesh axes."""

    sharding: Tuple[Optional[str], ...] = ()
    replicated_over: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.sharding, tuple):
            raise TypeError("Ownership.sharding must be a tuple")
        for s in self.sharding:
            if s is not None:
                _check_non_empty_str(s, "Ownership.sharding axis")
        if not isinstance(self.replicated_over, tuple):
            raise TypeError("Ownership.replicated_over must be a tuple")
        for r in self.replicated_over:
            _check_non_empty_str(r, "Ownership.replicated_over axis")


@dataclass(frozen=True)
class IndexContract:
    """Semantic bounds and uniqueness guarantees for an integer index table tensor."""

    lower_bound: int = 0
    upper_bound: Optional[int] = None
    unique: bool = False
    is_permutation: bool = False

    def __post_init__(self) -> None:
        lb = _check_strict_int(self.lower_bound, "IndexContract.lower_bound")
        if self.upper_bound is not None:
            ub = _check_strict_int(self.upper_bound, "IndexContract.upper_bound")
            if ub < lb:
                raise ValueError(f"IndexContract upper_bound ({ub}) < lower_bound ({lb})")
        if not isinstance(self.unique, bool) or not isinstance(self.is_permutation, bool):
            raise TypeError("IndexContract.unique and is_permutation must be bool")


@dataclass(frozen=True)
class TensorView:
    """Exact integer-bit addressed view over typed storage with optional BitEncoding."""

    name: str
    shape: Tuple[int, ...]
    dtype: DType
    role: TensorRole
    base: Optional[str] = None
    origin_bits: int = 0
    strides_bits: Optional[Tuple[int, ...]] = None
    storage_encoding: Optional[BitEncoding] = None
    base_alignment_bytes: int = 128
    required_space: MemorySpace = "device"
    ownership: Ownership = field(default_factory=Ownership)
    index_contract: Optional[IndexContract] = None

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "TensorView.name")
        if not isinstance(self.shape, tuple):
            raise TypeError("TensorView.shape must be a tuple of positive ints")
        for dim in self.shape:
            d = _check_strict_int(dim, "TensorView.shape dim")
            if d <= 0:
                raise ValueError(
                    f"TensorView({self.name!r}) shape dims must be positive, got {self.shape}"
                )
        if not isinstance(self.dtype, DType):
            raise TypeError(f"TensorView.dtype must be DType, got {type(self.dtype).__name__}")
        if self.role not in _TENSOR_ROLES:
            raise ValueError(f"Invalid TensorView.role {self.role!r}")

        if self.base is None:
            object.__setattr__(self, "base", self.name)
        else:
            _check_non_empty_str(self.base, "TensorView.base")

        ob = _check_strict_int(self.origin_bits, "TensorView.origin_bits")
        if ob < 0:
            raise ValueError(f"TensorView.origin_bits must be >= 0, got {ob}")

        if self.strides_bits is not None:
            if not isinstance(self.strides_bits, tuple):
                raise TypeError("TensorView.strides_bits must be a tuple of ints or None")
            if len(self.strides_bits) != len(self.shape):
                raise ValueError(
                    f"TensorView({self.name!r}) strides_bits length {len(self.strides_bits)} "
                    f"!= shape rank {len(self.shape)}"
                )
            for s in self.strides_bits:
                _check_strict_int(s, "TensorView.strides_bits element")

        if self.storage_encoding is not None:
            if not isinstance(self.storage_encoding, BitEncoding):
                raise TypeError("TensorView.storage_encoding must be BitEncoding or None")
            if self.dtype not in (
                self.storage_encoding.storage_dtype,
                self.storage_encoding.logical_dtype,
            ):
                raise ValueError(
                    f"TensorView({self.name!r}) dtype {self.dtype.value!r} matches neither "
                    f"storage_dtype {self.storage_encoding.storage_dtype.value!r} nor "
                    f"logical_dtype {self.storage_encoding.logical_dtype.value!r} of storage_encoding"
                )

        align = _check_strict_int(self.base_alignment_bytes, "TensorView.base_alignment_bytes")
        if align <= 0:
            raise ValueError(f"TensorView.base_alignment_bytes must be positive, got {align}")

        if self.required_space not in _MEMORY_SPACES:
            raise ValueError(f"Invalid TensorView.required_space {self.required_space!r}")
        if not isinstance(self.ownership, Ownership):
            raise TypeError("TensorView.ownership must be Ownership")
        if self.index_contract is not None and not isinstance(self.index_contract, IndexContract):
            raise TypeError("TensorView.index_contract must be IndexContract or None")

    def num_elements(self) -> int:
        """Return total number of addressed coordinates in `shape`."""
        return math.prod(self.shape)

    def element_bits(self) -> int:
        """Return exact integer bit width per addressed coordinate in `shape`."""
        if (
            self.storage_encoding is not None
            and self.dtype == self.storage_encoding.logical_dtype
            and self.dtype != self.storage_encoding.storage_dtype
        ):
            assert self.storage_encoding.bits_per_element is not None
            return self.storage_encoding.bits_per_element
        return self.dtype.bits

    def logical_bits(self) -> int:
        """Return exact logical volume in integer bits."""
        return self.num_elements() * self.element_bits()

    def storage_bytes_ceil(self) -> int:
        """Return minimum integer byte count spanning `logical_bits()`."""
        return (self.logical_bits() + 7) // 8

    def effective_strides_bits(self) -> Tuple[int, ...]:
        """Return explicit `strides_bits` or auto-computed contiguous row-major bit strides."""
        if self.strides_bits is not None:
            return self.strides_bits
        if not self.shape:
            return ()
        strides = [0] * len(self.shape)
        running = self.element_bits()
        for dim in range(len(self.shape) - 1, -1, -1):
            strides[dim] = running
            running *= self.shape[dim]
        return tuple(strides)

    def element_offset_bits(self, coords: Sequence[int]) -> int:
        """Return exact integer bit offset from storage base for integer coordinates."""
        if len(coords) != len(self.shape):
            raise ValueError(
                f"Expected {len(self.shape)} coordinates for {self.name!r}, got {len(coords)}"
            )
        strides = self.effective_strides_bits()
        offset = self.origin_bits
        for coord, stride in zip(coords, strides):
            c = _check_strict_int(coord, "coordinate")
            offset += c * stride
        return offset

    def is_contiguous_along(self, dim: int) -> bool:
        """Return True if dimension `dim` has unit-element bit stride."""
        ndim = len(self.shape)
        if ndim == 0:
            raise ValueError(f"0-D tensor {self.name!r} has no dimensions")
        norm_dim = dim + ndim if dim < 0 else dim
        if not (0 <= norm_dim < ndim):
            raise IndexError(f"Dimension {dim} out of range for rank-{ndim} tensor {self.name!r}")
        return self.effective_strides_bits()[norm_dim] == self.element_bits()

    def effective_alignment_bits(
        self, row_dim_strides: Optional[Union[int, Sequence[int]]] = None
    ) -> int:
        """Return guaranteed integer bit alignment across base, origin_bits, and outer strides."""
        base_bits = self.base_alignment_bytes * 8
        if self.storage_encoding is not None:
            assert self.storage_encoding.word_alignment_bits is not None
            base_bits = math.gcd(base_bits, self.storage_encoding.word_alignment_bits)

        strides_to_check: Sequence[int]
        if row_dim_strides is not None:
            if isinstance(row_dim_strides, int) and not isinstance(row_dim_strides, bool):
                strides_to_check = (row_dim_strides,)
            else:
                strides_to_check = tuple(
                    _check_strict_int(s, "row_dim_strides element") for s in row_dim_strides
                )
        else:
            eff_strides = self.effective_strides_bits()
            eb = self.element_bits()
            unit_dim: Optional[int] = None
            for d in range(len(self.shape) - 1, -1, -1):
                if abs(eff_strides[d]) == eb:
                    unit_dim = d
                    break
            strides_to_check = tuple(
                eff_strides[d]
                for d, extent in enumerate(self.shape)
                if d != unit_dim and extent > 1 and eff_strides[d] != 0
            )
        return math.gcd(base_bits, self.origin_bits, *(abs(s) for s in strides_to_check))

    def effective_alignment_bytes(
        self, row_dim_strides: Optional[Union[int, Sequence[int]]] = None
    ) -> int:
        """Return guaranteed integer byte alignment (0 if sub-byte unaligned)."""
        bits = self.effective_alignment_bits(row_dim_strides=row_dim_strides)
        return bits // 8 if bits % 8 == 0 else 0


@dataclass(frozen=True)
class Statement:
    """Base class for declarative workload statements."""


@dataclass(frozen=True)
class LetBinding(Statement):
    """Named intermediate expression evaluated over a domain."""

    name: str
    domain: Domain
    expr: Expr
    value_dtype: Optional[DType] = None

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "LetBinding.name")
        if not isinstance(self.domain, Domain):
            raise TypeError("LetBinding.domain must be Domain")
        if not isinstance(self.expr, Expr):
            raise TypeError("LetBinding.expr must be Expr")
        if self.value_dtype is not None and not isinstance(self.value_dtype, DType):
            raise TypeError("LetBinding.value_dtype must be DType or None")


@dataclass(frozen=True)
class StoreOutput(Statement):
    """Write expression values into an output or inout tensor over a domain."""

    tensor: str
    indices: Tuple[IndexExpr, ...]
    expr: Expr
    domain: Domain

    def __post_init__(self) -> None:
        _check_non_empty_str(self.tensor, "StoreOutput.tensor")
        if not isinstance(self.indices, tuple) or any(not isinstance(i, IndexExpr) for i in self.indices):
            raise TypeError("StoreOutput.indices must be a tuple of IndexExpr")
        if not isinstance(self.expr, Expr):
            raise TypeError("StoreOutput.expr must be Expr")
        if not isinstance(self.domain, Domain):
            raise TypeError("StoreOutput.domain must be Domain")


@dataclass(frozen=True)
class Update(Statement):
    """Associative accumulation or atomic update into a target tensor over a domain."""

    target: str
    indices: Tuple[IndexExpr, ...]
    expr: Expr
    combine: UpdateCombine
    domain: Domain
    require_atomic_visibility: bool = False

    def __post_init__(self) -> None:
        _check_non_empty_str(self.target, "Update.target")
        if not isinstance(self.indices, tuple) or any(not isinstance(i, IndexExpr) for i in self.indices):
            raise TypeError("Update.indices must be a tuple of IndexExpr")
        if not isinstance(self.expr, Expr):
            raise TypeError("Update.expr must be Expr")
        self.validate_combine()
        if not isinstance(self.domain, Domain):
            raise TypeError("Update.domain must be Domain")
        if not isinstance(self.require_atomic_visibility, bool):
            raise TypeError("Update.require_atomic_visibility must be bool")

    def validate_combine(self) -> None:
        if self.combine not in _UPDATE_COMBINES:
            raise ValueError(f"Unsupported Update.combine {self.combine!r}")


@dataclass(frozen=True)
class Collective(Statement):
    """Multi-device collective or inter-space data movement statement."""

    op: CollectiveOp
    input_ref: str
    output_ref: str
    mesh_axis: Optional[str]
    payload_bytes: Optional[int] = None
    reduction: CollectiveReduction = "sum"
    direction: Optional[TransferDirection] = None

    def __post_init__(self) -> None:
        if self.op not in _COLLECTIVE_OPS:
            raise ValueError(f"Unsupported Collective.op {self.op!r}")
        _check_non_empty_str(self.input_ref, "Collective.input_ref")
        _check_non_empty_str(self.output_ref, "Collective.output_ref")
        if self.mesh_axis is not None:
            _check_non_empty_str(self.mesh_axis, "Collective.mesh_axis")
        if self.payload_bytes is not None:
            pb = _check_strict_int(self.payload_bytes, "Collective.payload_bytes")
            if pb < 0:
                raise ValueError(f"Collective.payload_bytes must be >= 0, got {pb}")
        if self.reduction not in _COLLECTIVE_REDUCTIONS:
            raise ValueError(f"Unsupported Collective.reduction {self.reduction!r}")
        if self.direction is not None and self.direction not in _TRANSFER_DIRECTIONS:
            raise ValueError(f"Unsupported Collective.direction {self.direction!r}")


@dataclass(frozen=True)
class WorkloadSpec:
    """Pure, graph-free, template-free indexed specification of a mathematical workload."""

    name: str
    axes: Tuple[AxisDecl, ...]
    tensors: Tuple[TensorView, ...]
    body: Tuple[Statement, ...]
    numerics: NumericalContract
    mesh: LogicalMesh = field(default_factory=LogicalMesh)
    global_predicates: Tuple[AffinePredicate, ...] = ()
    segmented_axes: Tuple[SegmentedAxis, ...] = ()

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "WorkloadSpec.name")
        if not isinstance(self.axes, tuple) or any(
            not isinstance(a, (Axis, SegmentedAxis)) for a in self.axes
        ):
            raise TypeError("WorkloadSpec.axes must be a tuple of Axis or SegmentedAxis")
        if not isinstance(self.segmented_axes, tuple) or any(
            not isinstance(sa, SegmentedAxis) for sa in self.segmented_axes
        ):
            raise TypeError("WorkloadSpec.segmented_axes must be a tuple of SegmentedAxis")
        if not isinstance(self.tensors, tuple) or any(not isinstance(t, TensorView) for t in self.tensors):
            raise TypeError("WorkloadSpec.tensors must be a tuple of TensorView")
        if not isinstance(self.body, tuple) or any(not isinstance(s, Statement) for s in self.body):
            raise TypeError("WorkloadSpec.body must be a tuple of Statement")
        if not isinstance(self.numerics, NumericalContract):
            raise TypeError("WorkloadSpec.numerics must be NumericalContract")
        if not isinstance(self.mesh, LogicalMesh):
            raise TypeError("WorkloadSpec.mesh must be LogicalMesh")
        if not isinstance(self.global_predicates, tuple) or any(
            not isinstance(p, AffinePredicate) for p in self.global_predicates
        ):
            raise TypeError("WorkloadSpec.global_predicates must be a tuple of AffinePredicate")

    def all_axes(self) -> Tuple[AxisDecl, ...]:
        """Return all declared static and segmented axes in declaration order."""
        return self.axes + self.segmented_axes

    def validate(self) -> None:
        """Validate axes, segmented bounds, tensors, sharding, scoping, and def-before-use."""
        axis_map: Dict[str, AxisDecl] = {}
        for axis in self.all_axes():
            if axis.name in axis_map:
                raise ValueError(f"Duplicate axis {axis.name!r} in WorkloadSpec {self.name!r}")
            axis_map[axis.name] = axis

        tensor_map: Dict[str, TensorView] = {}
        for tv in self.tensors:
            if tv.name in tensor_map:
                raise ValueError(f"Duplicate tensor {tv.name!r} in WorkloadSpec {self.name!r}")
            tensor_map[tv.name] = tv
            self._validate_tensor_ownership(tv)

        # Validate SegmentedAxis parent acyclic dependencies and bound expressions
        visiting_seg: Set[str] = set()
        visited_seg: Set[str] = set()

        def _check_seg_dag(ax_name: str) -> None:
            if ax_name in visited_seg:
                return
            if ax_name in visiting_seg:
                raise ValueError(f"Cyclic SegmentedAxis parent dependency involving {ax_name!r}")
            ax_decl = axis_map[ax_name]
            if isinstance(ax_decl, SegmentedAxis):
                visiting_seg.add(ax_name)
                for p in ax_decl.parent_axes:
                    if p not in axis_map:
                        raise ValueError(
                            f"SegmentedAxis({ax_name!r}) references undeclared parent axis {p!r}"
                        )
                    _check_seg_dag(p)
                visiting_seg.remove(ax_name)
            visited_seg.add(ax_name)

        for axis in self.all_axes():
            _check_seg_dag(axis.name)
            if isinstance(axis, SegmentedAxis):
                parent_set = set(axis.parent_axes)
                if isinstance(axis.lower, Expr):
                    self._validate_expr(
                        axis.lower,
                        active_axes=parent_set,
                        all_axes=axis_map,
                        tensor_map=tensor_map,
                        bound_vars={},
                        active_scan=None,
                    )
                if isinstance(axis.upper, Expr):
                    self._validate_expr(
                        axis.upper,
                        active_axes=parent_set,
                        all_axes=axis_map,
                        tensor_map=tensor_map,
                        bound_vars={},
                        active_scan=None,
                    )

        for pred in self.global_predicates:
            self._validate_predicate(pred, axis_map, "global_predicates")

        bound_vars: Dict[str, LetBinding] = {}
        for stmt in self.body:
            if isinstance(stmt, LetBinding):
                if stmt.name in bound_vars:
                    raise ValueError(f"Duplicate LetBinding {stmt.name!r}")
                self._validate_domain(stmt.domain, axis_map, enclosing_axes=set())
                self._validate_expr(
                    stmt.expr,
                    active_axes=set(stmt.domain.axes),
                    all_axes=axis_map,
                    tensor_map=tensor_map,
                    bound_vars=bound_vars,
                    active_scan=None,
                    is_let_root=True,
                )
                bound_vars[stmt.name] = stmt
            elif isinstance(stmt, StoreOutput):
                self._validate_write_target(stmt.tensor, stmt.indices, tensor_map, "StoreOutput")
                self._validate_domain(stmt.domain, axis_map, enclosing_axes=set())
                domain_axes = set(stmt.domain.axes)
                for idx in stmt.indices:
                    self._validate_index(idx, domain_axes, axis_map, tensor_map, bound_vars, None)
                self._validate_expr(
                    stmt.expr,
                    active_axes=domain_axes,
                    all_axes=axis_map,
                    tensor_map=tensor_map,
                    bound_vars=bound_vars,
                    active_scan=None,
                )
            elif isinstance(stmt, Update):
                stmt.validate_combine()
                self._validate_write_target(stmt.target, stmt.indices, tensor_map, "Update")
                self._validate_domain(stmt.domain, axis_map, enclosing_axes=set())
                domain_axes = set(stmt.domain.axes)
                for idx in stmt.indices:
                    self._validate_index(idx, domain_axes, axis_map, tensor_map, bound_vars, None)
                self._validate_expr(
                    stmt.expr,
                    active_axes=domain_axes,
                    all_axes=axis_map,
                    tensor_map=tensor_map,
                    bound_vars=bound_vars,
                    active_scan=None,
                )
            elif isinstance(stmt, Collective):
                self._validate_collective(stmt, tensor_map)
            else:
                raise TypeError(f"Unknown statement type: {type(stmt).__name__}")

    def _validate_tensor_ownership(self, tv: TensorView) -> None:
        mesh_axes = set(self.mesh.axis_names)
        sharding = tv.ownership.sharding
        replicated = tv.ownership.replicated_over
        used_sharded: Set[str] = set()

        if sharding:
            if len(sharding) != len(tv.shape):
                raise ValueError(
                    f"Tensor {tv.name!r} sharding rank {len(sharding)} != shape rank {len(tv.shape)}"
                )
            for dim, m_ax in enumerate(sharding):
                if m_ax is None:
                    continue
                if m_ax not in mesh_axes:
                    raise ValueError(
                        f"Tensor {tv.name!r} sharding references unknown mesh axis {m_ax!r}"
                    )
                if m_ax in used_sharded:
                    raise ValueError(
                        f"Tensor {tv.name!r} shards multiple dimensions over mesh axis {m_ax!r}"
                    )
                used_sharded.add(m_ax)
                m_size = self.mesh.axis_size(m_ax)
                if tv.shape[dim] % m_size != 0:
                    raise ValueError(
                        f"Tensor {tv.name!r} dim {dim} extent {tv.shape[dim]} "
                        f"not divisible by mesh axis {m_ax!r} size {m_size}"
                    )

        for m_ax in replicated:
            if m_ax not in mesh_axes:
                raise ValueError(
                    f"Tensor {tv.name!r} replicated_over references unknown mesh axis {m_ax!r}"
                )
            if m_ax in used_sharded:
                raise ValueError(
                    f"Tensor {tv.name!r} cannot be both sharded and replicated over {m_ax!r}"
                )

    @staticmethod
    def _validate_predicate(
        pred: AffinePredicate, valid_axes: Union[Set[str], Mapping[str, AxisDecl]], context: str
    ) -> None:
        for name, _ in pred.terms:
            if name not in valid_axes:
                raise ValueError(f"Unknown axis {name!r} in {context} predicate")

    def _validate_segmented_parents_in_scope(
        self, ax_name: str, available_axes: Set[str], axis_map: Mapping[str, AxisDecl], context: str
    ) -> None:
        decl = axis_map[ax_name]
        if isinstance(decl, SegmentedAxis):
            missing = [p for p in decl.parent_axes if p not in available_axes]
            if missing:
                raise ValueError(
                    f"{context} uses SegmentedAxis {ax_name!r} without active parent axes {missing}"
                )

    def _validate_domain(
        self, domain: Domain, axis_map: Mapping[str, AxisDecl], enclosing_axes: Set[str]
    ) -> None:
        available = set(enclosing_axes) | set(domain.axes)
        for ax_name in domain.axes:
            if ax_name not in axis_map:
                raise ValueError(f"Domain references undeclared axis {ax_name!r}")
            self._validate_segmented_parents_in_scope(ax_name, available, axis_map, "Domain")
        for pred in domain.predicates:
            self._validate_predicate(pred, available, "Domain")

    @staticmethod
    def _validate_write_target(
        tensor_name: str,
        indices: Tuple[IndexExpr, ...],
        tensor_map: Mapping[str, TensorView],
        stmt_kind: str,
    ) -> None:
        if tensor_name not in tensor_map:
            raise ValueError(f"{stmt_kind} references undeclared tensor {tensor_name!r}")
        tv = tensor_map[tensor_name]
        if tv.role not in ("output", "inout"):
            raise ValueError(
                f"{stmt_kind} cannot write to tensor {tensor_name!r} with role {tv.role!r}"
            )
        if len(indices) != len(tv.shape):
            raise ValueError(
                f"{stmt_kind} index arity {len(indices)} != tensor {tensor_name!r} rank {len(tv.shape)}"
            )

    @staticmethod
    def _expected_var_arity(binding: LetBinding) -> int:
        base = len(binding.domain.axes)
        if isinstance(binding.expr, Fold) and binding.expr.emit == "prefix":
            return base + len(binding.expr.axes)
        if isinstance(binding.expr, Scan):
            if len(binding.expr.slots) != 1:
                raise ValueError(
                    f"Var({binding.name!r}) cannot directly read multi-slot Scan; use StateAt(...)"
                )
            slot_rank = len(binding.expr.slots[0].axes)
            prefix_rank = 1 if binding.expr.emit == "prefix" else 0
            return base + prefix_rank + slot_rank
        return base

    def _validate_index(
        self,
        idx: IndexExpr,
        active_axes: Set[str],
        all_axes: Mapping[str, AxisDecl],
        tensor_map: Mapping[str, TensorView],
        bound_vars: Mapping[str, LetBinding],
        active_scan: Optional[Scan],
    ) -> None:
        for ax_name in index_referenced_axes(idx):
            if ax_name not in active_axes:
                raise ValueError(f"Index expression references unbound axis {ax_name!r}")
        if isinstance(idx, (FloorDivIndex, ModIndex)):
            self._validate_index(idx.expr, active_axes, all_axes, tensor_map, bound_vars, active_scan)
        elif isinstance(idx, (AddIndex, MulIndex)):
            self._validate_index(idx.left, active_axes, all_axes, tensor_map, bound_vars, active_scan)
            self._validate_index(idx.right, active_axes, all_axes, tensor_map, bound_vars, active_scan)
        elif isinstance(idx, IndirectIndex):
            if idx.table not in tensor_map:
                raise ValueError(f"IndirectIndex references undeclared table {idx.table!r}")
            table_tv = tensor_map[idx.table]
            if len(idx.args) != len(table_tv.shape):
                raise ValueError(
                    f"IndirectIndex table {idx.table!r} expects {len(table_tv.shape)} args, "
                    f"got {len(idx.args)}"
                )
            for arg in idx.args:
                self._validate_index(arg, active_axes, all_axes, tensor_map, bound_vars, active_scan)
        elif isinstance(idx, ValueToIndex):
            self._validate_expr(
                idx.expr,
                active_axes=active_axes,
                all_axes=all_axes,
                tensor_map=tensor_map,
                bound_vars=bound_vars,
                active_scan=active_scan,
            )

    def _validate_expr(
        self,
        expr: Expr,
        active_axes: Set[str],
        all_axes: Mapping[str, AxisDecl],
        tensor_map: Mapping[str, TensorView],
        bound_vars: Mapping[str, LetBinding],
        active_scan: Optional[Scan],
        *,
        is_let_root: bool = False,
    ) -> None:
        if isinstance(expr, Load):
            if expr.tensor not in tensor_map:
                raise ValueError(f"Load references undeclared tensor {expr.tensor!r}")
            tv = tensor_map[expr.tensor]
            if len(expr.indices) != len(tv.shape):
                raise ValueError(
                    f"Load({expr.tensor!r}) index arity {len(expr.indices)} != rank {len(tv.shape)}"
                )
            for idx in expr.indices:
                self._validate_index(idx, active_axes, all_axes, tensor_map, bound_vars, active_scan)
        elif isinstance(expr, Var):
            if expr.name not in bound_vars:
                raise ValueError(f"Var({expr.name!r}) used before LetBinding definition")
            binding = bound_vars[expr.name]
            expected_arity = self._expected_var_arity(binding)
            if len(expr.indices) != expected_arity:
                raise ValueError(
                    f"Var({expr.name!r}) index arity {len(expr.indices)} != expected rank {expected_arity}"
                )
            for idx in expr.indices:
                self._validate_index(idx, active_axes, all_axes, tensor_map, bound_vars, active_scan)
        elif isinstance(expr, ConstVal):
            return
        elif isinstance(expr, IndexToValue):
            self._validate_index(
                expr.index_expr, active_axes, all_axes, tensor_map, bound_vars, active_scan
            )
        elif isinstance(expr, BitExtract):
            self._validate_expr(
                expr.word_expr, active_axes, all_axes, tensor_map, bound_vars, active_scan
            )
            self._validate_index(
                expr.bit_offset, active_axes, all_axes, tensor_map, bound_vars, active_scan
            )
        elif isinstance(expr, SignExtend):
            self._validate_expr(
                expr.val_expr, active_axes, all_axes, tensor_map, bound_vars, active_scan
            )
        elif isinstance(expr, Unary):
            self._validate_expr(expr.x, active_axes, all_axes, tensor_map, bound_vars, active_scan)
        elif isinstance(expr, Binary):
            self._validate_expr(expr.lhs, active_axes, all_axes, tensor_map, bound_vars, active_scan)
            self._validate_expr(expr.rhs, active_axes, all_axes, tensor_map, bound_vars, active_scan)
        elif isinstance(expr, Guard):
            self._validate_expr(
                expr.condition, active_axes, all_axes, tensor_map, bound_vars, active_scan
            )
            self._validate_expr(expr.value, active_axes, all_axes, tensor_map, bound_vars, active_scan)
            self._validate_expr(
                expr.otherwise, active_axes, all_axes, tensor_map, bound_vars, active_scan
            )
        elif isinstance(expr, Fold):
            expr.validate_combine()
            if expr.emit == "prefix" and not is_let_root:
                raise ValueError("Fold with emit='prefix' must be the root Expr of a LetBinding")
            inner_axes = set(active_axes)
            for ax_name in expr.axes:
                if ax_name not in all_axes:
                    raise ValueError(f"Fold references undeclared axis {ax_name!r}")
                if ax_name in active_axes:
                    raise ValueError(f"Fold axis {ax_name!r} shadows enclosing axis")
                inner_axes.add(ax_name)
            for ax_name in expr.axes:
                self._validate_segmented_parents_in_scope(ax_name, inner_axes, all_axes, "Fold")
            for pred in expr.predicates:
                self._validate_predicate(pred, inner_axes, "Fold")
            if expr.init is not None:
                self._validate_expr(
                    expr.init, active_axes, all_axes, tensor_map, bound_vars, active_scan
                )
            self._validate_expr(expr.expr, inner_axes, all_axes, tensor_map, bound_vars, active_scan)
        elif isinstance(expr, Prev):
            if active_scan is None:
                raise ValueError(f"Escaped Prev({expr.slot!r}) outside enclosing Scan transition")
            slot_lookup = {s.name: s for s in active_scan.slots}
            if expr.slot not in slot_lookup:
                raise ValueError(
                    f"Prev({expr.slot!r}) references unknown slot in enclosing Scan "
                    f"(available: {tuple(slot_lookup)})"
                )
            target_slot = slot_lookup[expr.slot]
            if len(expr.indices) != len(target_slot.axes):
                raise ValueError(
                    f"Prev({expr.slot!r}) index arity {len(expr.indices)} != "
                    f"StateSlot rank {len(target_slot.axes)}"
                )
            for idx in expr.indices:
                self._validate_index(idx, active_axes, all_axes, tensor_map, bound_vars, active_scan)
        elif isinstance(expr, Scan):
            if not is_let_root:
                if len(expr.slots) != 1 or expr.emit != "final" or expr.slots[0].axes:
                    raise ValueError(
                        "Inline Scan outside LetBinding root must be a single-slot rank-0 final Scan"
                    )
            if expr.axis not in all_axes:
                raise ValueError(f"Scan references undeclared axis {expr.axis!r}")
            if expr.axis in active_axes:
                raise ValueError(f"Scan axis {expr.axis!r} shadows enclosing axis")
            scan_axes = set(active_axes) | {expr.axis}
            self._validate_segmented_parents_in_scope(expr.axis, scan_axes, all_axes, "Scan")
            for pred in expr.predicates:
                self._validate_predicate(pred, scan_axes, "Scan")

            for slot in expr.slots:
                slot_ax_names: Set[str] = set()
                local_all_axes: Dict[str, AxisDecl] = dict(all_axes)
                for sa in slot.axes:
                    if sa.name in active_axes or sa.name == expr.axis:
                        raise ValueError(
                            f"StateSlot({slot.name!r}) axis {sa.name!r} shadows active or scan axis"
                        )
                    if sa.name in all_axes and all_axes[sa.name] != sa:
                        raise ValueError(
                            f"StateSlot({slot.name!r}) axis {sa.name!r} conflicts with declared WorkloadSpec axis"
                        )
                    slot_ax_names.add(sa.name)
                    local_all_axes[sa.name] = sa

                # Initial state is evaluated WITHOUT scan.axis and WITHOUT Prev!
                self._validate_expr(
                    slot.initial,
                    active_axes=set(active_axes) | slot_ax_names,
                    all_axes=local_all_axes,
                    tensor_map=tensor_map,
                    bound_vars=bound_vars,
                    active_scan=None,
                )
                # Transition is evaluated WITH scan.axis, slot.axes, and active_scan!
                self._validate_expr(
                    slot.transition,
                    active_axes=scan_axes | slot_ax_names,
                    all_axes=local_all_axes,
                    tensor_map=tensor_map,
                    bound_vars=bound_vars,
                    active_scan=expr,
                )
        elif isinstance(expr, StateAt):
            if expr.scan_ref not in bound_vars:
                raise ValueError(
                    f"StateAt({expr.scan_ref!r}) used before LetBinding definition"
                )
            scan_binding = bound_vars[expr.scan_ref]
            if not isinstance(scan_binding.expr, Scan):
                raise ValueError(
                    f"StateAt({expr.scan_ref!r}) requires target LetBinding to bind a Scan, "
                    f"got {type(scan_binding.expr).__name__}"
                )
            slot_lookup = {s.name: s for s in scan_binding.expr.slots}
            if expr.slot not in slot_lookup:
                raise ValueError(
                    f"StateAt({expr.scan_ref!r}, {expr.slot!r}) references unknown slot "
                    f"(available: {tuple(slot_lookup)})"
                )
            target_slot = slot_lookup[expr.slot]
            self._validate_index(
                expr.prefix_length, active_axes, all_axes, tensor_map, bound_vars, active_scan
            )
            outer_rank = len(scan_binding.domain.axes)
            slot_rank = len(target_slot.axes)
            explicit_ok = len(expr.indices) == outer_rank + slot_rank
            implicit_ok = (
                outer_rank > 0
                and len(expr.indices) == slot_rank
                and set(scan_binding.domain.axes).issubset(active_axes)
            )
            if not (explicit_ok or implicit_ok):
                raise ValueError(
                    f"StateAt({expr.scan_ref!r}, {expr.slot!r}) index arity {len(expr.indices)} "
                    f"expected {outer_rank + slot_rank} (explicit outer+slot)"
                    + (f" or {slot_rank} (implicit outer)" if outer_rank > 0 else "")
                )
            for idx in expr.indices:
                self._validate_index(idx, active_axes, all_axes, tensor_map, bound_vars, active_scan)
        else:
            raise TypeError(f"Unknown Expr node: {type(expr).__name__}")

    def _validate_collective(
        self, stmt: Collective, tensor_map: Mapping[str, TensorView]
    ) -> None:
        if stmt.input_ref not in tensor_map:
            raise ValueError(f"Collective input_ref references undeclared tensor {stmt.input_ref!r}")
        if stmt.output_ref not in tensor_map:
            raise ValueError(f"Collective output_ref references undeclared tensor {stmt.output_ref!r}")
        if stmt.op in _MESH_COLLECTIVE_OPS and stmt.mesh_axis is None:
            raise ValueError(f"Collective op {stmt.op!r} requires a non-None mesh_axis")
        if stmt.mesh_axis is not None and stmt.mesh_axis not in self.mesh.axis_names:
            raise ValueError(f"Collective references unknown mesh axis {stmt.mesh_axis!r}")

    def audit_purity(self) -> None:
        """Verify no forbidden non-semantic fields, mutable containers, or foreign nodes exist."""
        visited: Set[int] = set()

        def _audit_obj(obj: object, path: str) -> None:
            if obj is None or isinstance(obj, (int, float, bool, DType)):
                return
            if isinstance(obj, str):
                hit = _FORBIDDEN_HW_INSTR_RE.search(obj)
                if hit is not None:
                    raise ValueError(
                        f"Forbidden hardware instruction token {hit.group(1)!r} in spec string at {path}"
                    )
                return
            obj_id = id(obj)
            if obj_id in visited:
                return
            visited.add(obj_id)

            if isinstance(obj, tuple):
                for idx, item in enumerate(obj):
                    _audit_obj(item, f"{path}[{idx}]")
                return

            if isinstance(obj, (list, dict, set)):
                raise ValueError(f"Mutable container {type(obj).__name__} forbidden in spec at {path}")

            cls = type(obj)
            if not cls.__module__.startswith("gpu_perf_sim.spec"):
                raise ValueError(f"Foreign object {cls.__module__}.{cls.__name__} forbidden at {path}")

            if not is_dataclass(obj):
                raise ValueError(f"Non-dataclass object {cls.__name__} forbidden at {path}")

            declared_fields = {f.name for f in fields(obj)}
            actual_attrs = set(vars(obj).keys()) if hasattr(obj, "__dict__") else declared_fields
            extra_attrs = actual_attrs - declared_fields
            if extra_attrs:
                raise ValueError(f"Unexpected extra attributes {sorted(extra_attrs)} at {path}")

            for attr_name in actual_attrs:
                if attr_name in _FORBIDDEN_ATTR_NAMES or attr_name.endswith("_candidates"):
                    raise ValueError(f"Forbidden metadata attribute {attr_name!r} at {path}")
                _audit_obj(getattr(obj, attr_name), f"{path}.{attr_name}")

        _audit_obj(self, "WorkloadSpec")


def _rename_axis_decl(
    decl: AxisDecl,
    axis_map: Mapping[str, str],
    tensor_map: Mapping[str, str],
    var_map: Mapping[str, str],
    slot_map: Optional[Mapping[str, str]],
) -> AxisDecl:
    if isinstance(decl, Axis):
        return Axis(axis_map.get(decl.name, decl.name), decl.extent)
    if isinstance(decl, SegmentedAxis):
        new_lower = (
            rename_expr(decl.lower, axis_map, tensor_map, var_map, slot_map)
            if isinstance(decl.lower, Expr)
            else decl.lower
        )
        new_upper = (
            rename_expr(decl.upper, axis_map, tensor_map, var_map, slot_map)
            if isinstance(decl.upper, Expr)
            else decl.upper
        )
        return SegmentedAxis(
            name=axis_map.get(decl.name, decl.name),
            parent_axes=tuple(axis_map.get(p, p) for p in decl.parent_axes),
            lower=new_lower,
            upper=new_upper,
            static_upper_bound=decl.static_upper_bound,
        )
    raise TypeError(f"Unknown axis declaration type: {type(decl).__name__}")


def alpha_rename_workload(
    spec: WorkloadSpec,
    axis_map: Optional[Mapping[str, str]] = None,
    tensor_map: Optional[Mapping[str, str]] = None,
    var_map: Optional[Mapping[str, str]] = None,
    *,
    slot_map: Optional[Mapping[str, str]] = None,
    mesh_axis_map: Optional[Mapping[str, str]] = None,
    new_name: Optional[str] = None,
) -> WorkloadSpec:
    """Canonical alpha-renaming across axes, segmented axes, tensors, let-bindings, and slots."""
    amap = axis_map or {}
    tmap = tensor_map or {}
    vmap = var_map or {}
    smap = slot_map or {}
    mmap = mesh_axis_map or {}

    renamed_axes = tuple(_rename_axis_decl(a, amap, tmap, vmap, smap) for a in spec.axes)
    renamed_seg_axes = tuple(
        _rename_axis_decl(sa, amap, tmap, vmap, smap)  # type: ignore[misc]
        for sa in spec.segmented_axes
    )

    renamed_mesh = LogicalMesh(
        tuple((mmap.get(m_name, m_name), m_size) for m_name, m_size in spec.mesh.axes)
    )

    renamed_tensors: List[TensorView] = []
    for tv in spec.tensors:
        new_tv_name = tmap.get(tv.name, tv.name)
        new_base = tmap.get(tv.base, tv.base) if tv.base is not None else new_tv_name
        new_ownership = Ownership(
            sharding=tuple(mmap.get(s, s) if s is not None else None for s in tv.ownership.sharding),
            replicated_over=tuple(mmap.get(r, r) for r in tv.ownership.replicated_over),
        )
        renamed_tensors.append(
            TensorView(
                name=new_tv_name,
                shape=tv.shape,
                dtype=tv.dtype,
                role=tv.role,
                base=new_base,
                origin_bits=tv.origin_bits,
                strides_bits=tv.strides_bits,
                storage_encoding=tv.storage_encoding,
                base_alignment_bytes=tv.base_alignment_bytes,
                required_space=tv.required_space,
                ownership=new_ownership,
                index_contract=tv.index_contract,
            )
        )

    renamed_body: List[Statement] = []
    for stmt in spec.body:
        if isinstance(stmt, LetBinding):
            renamed_body.append(
                LetBinding(
                    name=vmap.get(stmt.name, stmt.name),
                    domain=rename_domain(stmt.domain, amap),
                    expr=rename_expr(stmt.expr, amap, tmap, vmap, smap),
                    value_dtype=stmt.value_dtype,
                )
            )
        elif isinstance(stmt, StoreOutput):
            renamed_body.append(
                StoreOutput(
                    tensor=tmap.get(stmt.tensor, stmt.tensor),
                    indices=tuple(rename_index(i, amap, tmap, vmap, smap) for i in stmt.indices),
                    expr=rename_expr(stmt.expr, amap, tmap, vmap, smap),
                    domain=rename_domain(stmt.domain, amap),
                )
            )
        elif isinstance(stmt, Update):
            renamed_body.append(
                Update(
                    target=tmap.get(stmt.target, stmt.target),
                    indices=tuple(rename_index(i, amap, tmap, vmap, smap) for i in stmt.indices),
                    expr=rename_expr(stmt.expr, amap, tmap, vmap, smap),
                    combine=stmt.combine,
                    domain=rename_domain(stmt.domain, amap),
                    require_atomic_visibility=stmt.require_atomic_visibility,
                )
            )
        elif isinstance(stmt, Collective):
            renamed_body.append(
                Collective(
                    op=stmt.op,
                    input_ref=tmap.get(stmt.input_ref, stmt.input_ref),
                    output_ref=tmap.get(stmt.output_ref, stmt.output_ref),
                    mesh_axis=(mmap.get(stmt.mesh_axis, stmt.mesh_axis) if stmt.mesh_axis else None),
                    payload_bytes=stmt.payload_bytes,
                    reduction=stmt.reduction,
                    direction=stmt.direction,
                )
            )
        else:
            raise TypeError(f"Unknown statement type: {type(stmt).__name__}")

    return WorkloadSpec(
        name=new_name if new_name is not None else f"{spec.name}_alpha",
        axes=renamed_axes,
        tensors=tuple(renamed_tensors),
        body=tuple(renamed_body),
        numerics=spec.numerics,
        mesh=renamed_mesh,
        global_predicates=tuple(rename_predicate(p, amap) for p in spec.global_predicates),
        segmented_axes=renamed_seg_axes,  # type: ignore[arg-type]
    )


def alpha_rename_binding(
    binding: WorkloadBinding,
    axis_map: Optional[Mapping[str, str]] = None,
    scalar_map: Optional[Mapping[str, str]] = None,
) -> WorkloadBinding:
    """Alpha-rename axis and scalar keys in an immutable WorkloadBinding."""
    amap = axis_map or {}
    smap = scalar_map or {}
    return WorkloadBinding(
        segment_lengths={amap.get(k, k): v for k, v in binding.segment_lengths.items()},
        scalar_bindings={smap.get(k, k): v for k, v in binding.scalar_bindings.items()},
        token_destination_incidence=binding.token_destination_incidence,
    )


__all__ = [
    "TensorRole",
    "MemorySpace",
    "UpdateCombine",
    "CollectiveOp",
    "CollectiveReduction",
    "TransferDirection",
    "Axis",
    "SegmentedAxis",
    "AxisDecl",
    "WorkloadBinding",
    "LogicalMesh",
    "Ownership",
    "IndexContract",
    "TensorView",
    "Statement",
    "LetBinding",
    "StoreOutput",
    "Update",
    "Collective",
    "WorkloadSpec",
    "alpha_rename_workload",
    "alpha_rename_binding",
]
