"""Pure algebraic index expressions, affine domains, state recurrences, and math ASTs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from .dtypes import DType

UnaryOp = Literal[
    "neg",
    "abs",
    "exp",
    "log",
    "sqrt",
    "rsqrt",
    "rcp",
    "tanh",
    "sin",
    "cos",
    "cast",
]
BinaryOp = Literal[
    "add",
    "sub",
    "mul",
    "div",
    "max",
    "min",
    "lt",
    "le",
    "eq",
    "and",
    "or",
    "xor",
]
CombineOp = Literal["sum", "max", "min", "prod", "custom"]
EmitMode = Literal["final", "prefix"]
FoldOrder = Literal["permutable", "fixed"]
ScanOrder = Literal["fixed", "associative_if_allowed"]
IndexRounding = Literal["floor", "trunc", "round"]

_UNARY_OPS = frozenset(
    {"neg", "abs", "exp", "log", "sqrt", "rsqrt", "rcp", "tanh", "sin", "cos", "cast"}
)
_BINARY_OPS = frozenset(
    {"add", "sub", "mul", "div", "max", "min", "lt", "le", "eq", "and", "or", "xor"}
)
_DEFINED_COMBINE_OPS = frozenset({"sum", "max", "min", "prod"})
_EMIT_MODES = frozenset({"final", "prefix"})
_FOLD_ORDERS = frozenset({"permutable", "fixed"})
_SCAN_ORDERS = frozenset({"fixed", "associative_if_allowed"})
_INDEX_ROUNDINGS = frozenset({"floor", "trunc", "round"})


def _check_non_empty_str(val: object, label: str) -> str:
    if not isinstance(val, str) or not val:
        raise ValueError(f"{label} must be a non-empty string, got {val!r}")
    return val


def _check_strict_int(val: object, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{label} must be an int (not bool), got {val!r}")
    return val


@dataclass(frozen=True)
class Axis:
    """Named iteration or tensor-slot axis with a positive integer extent."""

    name: str
    extent: int

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "Axis.name")
        ext = _check_strict_int(self.extent, "Axis.extent")
        if ext <= 0:
            raise ValueError(f"Axis({self.name!r}).extent must be positive, got {ext}")


def _as_index_expr(val: Union[IndexExpr, int]) -> IndexExpr:
    if isinstance(val, IndexExpr):
        return val
    if isinstance(val, int) and not isinstance(val, bool):
        return ConstInt(val)
    raise TypeError(f"Expected IndexExpr or int, got {type(val).__name__}")


def _try_to_affine_terms(idx: IndexExpr) -> Optional[Tuple[Dict[str, int], int]]:
    """Extract (axis -> coeff, offset) if `idx` is purely affine, else None."""
    if isinstance(idx, ConstInt):
        return {}, idx.value
    if isinstance(idx, AxisRef):
        return {idx.name: 1}, 0
    if isinstance(idx, LinearIndex):
        coeffs: Dict[str, int] = {}
        for name, coeff in idx.terms:
            new_coeff = coeffs.get(name, 0) + coeff
            if new_coeff == 0:
                coeffs.pop(name, None)
            else:
                coeffs[name] = new_coeff
        return coeffs, idx.offset
    if isinstance(idx, AddIndex):
        left_aff = _try_to_affine_terms(idx.left)
        if left_aff is None:
            return None
        right_aff = _try_to_affine_terms(idx.right)
        if right_aff is None:
            return None
        coeffs = dict(left_aff[0])
        for name, coeff in right_aff[0].items():
            updated = coeffs.get(name, 0) + coeff
            if updated == 0:
                coeffs.pop(name, None)
            else:
                coeffs[name] = updated
        return coeffs, left_aff[1] + right_aff[1]
    if isinstance(idx, MulIndex):
        left_aff = _try_to_affine_terms(idx.left)
        if left_aff is None:
            return None
        right_aff = _try_to_affine_terms(idx.right)
        if right_aff is None:
            return None
        if not left_aff[0]:
            scale = left_aff[1]
            if scale == 0:
                return {}, 0
            return {k: c * scale for k, c in right_aff[0].items()}, right_aff[1] * scale
        if not right_aff[0]:
            scale = right_aff[1]
            if scale == 0:
                return {}, 0
            return {k: c * scale for k, c in left_aff[0].items()}, left_aff[1] * scale
        return None
    return None


def _from_affine_terms(coeffs: Mapping[str, int], offset: int) -> IndexExpr:
    clean = tuple((k, c) for k, c in coeffs.items() if c != 0)
    if not clean:
        return ConstInt(offset)
    if len(clean) == 1 and clean[0][1] == 1 and offset == 0:
        return AxisRef(clean[0][0])
    return LinearIndex(clean, offset)


@dataclass(frozen=True)
class IndexExpr:
    """Base class for pure algebraic index expressions."""

    def __add__(self, other: Union[IndexExpr, int]) -> IndexExpr:
        if not isinstance(other, IndexExpr) and (isinstance(other, bool) or not isinstance(other, int)):
            return NotImplemented
        return idx_add(self, other)

    def __radd__(self, other: Union[IndexExpr, int]) -> IndexExpr:
        if not isinstance(other, IndexExpr) and (isinstance(other, bool) or not isinstance(other, int)):
            return NotImplemented
        return idx_add(other, self)

    def __sub__(self, other: Union[IndexExpr, int]) -> IndexExpr:
        if not isinstance(other, IndexExpr) and (isinstance(other, bool) or not isinstance(other, int)):
            return NotImplemented
        return idx_sub(self, other)

    def __rsub__(self, other: Union[IndexExpr, int]) -> IndexExpr:
        if not isinstance(other, IndexExpr) and (isinstance(other, bool) or not isinstance(other, int)):
            return NotImplemented
        return idx_sub(other, self)

    def __neg__(self) -> IndexExpr:
        return idx_mul(self, -1)

    def __mul__(self, other: Union[IndexExpr, int]) -> IndexExpr:
        if not isinstance(other, IndexExpr) and (isinstance(other, bool) or not isinstance(other, int)):
            return NotImplemented
        return idx_mul(self, other)

    def __rmul__(self, other: Union[IndexExpr, int]) -> IndexExpr:
        if not isinstance(other, IndexExpr) and (isinstance(other, bool) or not isinstance(other, int)):
            return NotImplemented
        return idx_mul(other, self)

    def __floordiv__(self, divisor: int) -> FloorDivIndex:
        if isinstance(divisor, bool) or not isinstance(divisor, int):
            return NotImplemented
        return floordiv(self, divisor)

    def __mod__(self, modulus: int) -> ModIndex:
        if isinstance(modulus, bool) or not isinstance(modulus, int):
            return NotImplemented
        return mod(self, modulus)


@dataclass(frozen=True)
class AxisRef(IndexExpr):
    """Reference to a named iteration axis."""

    name: str

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "AxisRef.name")


@dataclass(frozen=True)
class ConstInt(IndexExpr):
    """Integer constant index."""

    value: int

    def __post_init__(self) -> None:
        _check_strict_int(self.value, "ConstInt.value")


@dataclass(frozen=True)
class LinearIndex(IndexExpr):
    """Canonical affine linear combination sum(coeff * axis) + offset."""

    terms: Tuple[Tuple[str, int], ...]
    offset: int = 0

    def __post_init__(self) -> None:
        _check_strict_int(self.offset, "LinearIndex.offset")
        if not isinstance(self.terms, tuple):
            raise TypeError("LinearIndex.terms must be a tuple of (axis_name, coeff) pairs")
        for pair in self.terms:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(f"Invalid LinearIndex term {pair!r}")
            _check_non_empty_str(pair[0], "LinearIndex term axis")
            _check_strict_int(pair[1], "LinearIndex term coeff")


@dataclass(frozen=True)
class FloorDivIndex(IndexExpr):
    """Euclidean floor division expr // divisor."""

    expr: IndexExpr
    divisor: int

    def __post_init__(self) -> None:
        if not isinstance(self.expr, IndexExpr):
            raise TypeError(f"FloorDivIndex.expr must be IndexExpr, got {type(self.expr).__name__}")
        d = _check_strict_int(self.divisor, "FloorDivIndex.divisor")
        if d <= 0:
            raise ValueError(f"FloorDivIndex.divisor must be positive, got {d}")


@dataclass(frozen=True)
class ModIndex(IndexExpr):
    """Euclidean modulo index expression expr % modulus."""

    expr: IndexExpr
    modulus: int

    def __post_init__(self) -> None:
        if not isinstance(self.expr, IndexExpr):
            raise TypeError(f"ModIndex.expr must be IndexExpr, got {type(self.expr).__name__}")
        m = _check_strict_int(self.modulus, "ModIndex.modulus")
        if m <= 0:
            raise ValueError(f"ModIndex.modulus must be positive, got {m}")


@dataclass(frozen=True)
class IndirectIndex(IndexExpr):
    """Data-dependent indirect lookup into a named index table tensor."""

    table: str
    args: Tuple[IndexExpr, ...]

    def __post_init__(self) -> None:
        _check_non_empty_str(self.table, "IndirectIndex.table")
        if not isinstance(self.args, tuple) or any(not isinstance(a, IndexExpr) for a in self.args):
            raise TypeError("IndirectIndex.args must be a tuple of IndexExpr")


@dataclass(frozen=True)
class AddIndex(IndexExpr):
    """General sum of two IndexExpr nodes when non-affine subexpressions are present."""

    left: IndexExpr
    right: IndexExpr

    def __post_init__(self) -> None:
        if not isinstance(self.left, IndexExpr) or not isinstance(self.right, IndexExpr):
            raise TypeError("AddIndex.left and AddIndex.right must be IndexExpr")


@dataclass(frozen=True)
class MulIndex(IndexExpr):
    """General product of two IndexExpr nodes when non-affine subexpressions are present."""

    left: IndexExpr
    right: IndexExpr

    def __post_init__(self) -> None:
        if not isinstance(self.left, IndexExpr) or not isinstance(self.right, IndexExpr):
            raise TypeError("MulIndex.left and MulIndex.right must be IndexExpr")


@dataclass(frozen=True)
class ValueToIndex(IndexExpr):
    """Convert a scalar Expr to an integer coordinate with explicit rounding and bounds."""

    expr: Expr
    rounding: IndexRounding = "floor"
    lower_bound: Optional[int] = None
    upper_bound: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.expr, Expr):
            raise TypeError(f"ValueToIndex.expr must be Expr, got {type(self.expr).__name__}")
        if self.rounding not in _INDEX_ROUNDINGS:
            raise ValueError(f"Unsupported ValueToIndex.rounding {self.rounding!r}")
        lb: Optional[int] = None
        ub: Optional[int] = None
        if self.lower_bound is not None:
            lb = _check_strict_int(self.lower_bound, "ValueToIndex.lower_bound")
        if self.upper_bound is not None:
            ub = _check_strict_int(self.upper_bound, "ValueToIndex.upper_bound")
        if lb is not None and ub is not None and lb > ub:
            raise ValueError(f"ValueToIndex lower_bound ({lb}) > upper_bound ({ub})")


def ax(name: str) -> AxisRef:
    """Create an AxisRef for the named axis."""
    return AxisRef(name)


def lin(
    *args: Union[Tuple[str, int], Sequence[Tuple[str, int]], Mapping[str, int], int],
    offset: int = 0,
    **kwargs: int,
) -> LinearIndex:
    """Construct a LinearIndex concisely from pairs, mapping, or keyword arguments."""
    raw_terms: List[Tuple[str, int]] = []
    eff_offset = offset

    if args:
        first = args[0]
        if isinstance(first, Mapping):
            if len(args) > 2 or (len(args) == 2 and not isinstance(args[1], int)):
                raise ValueError("Invalid arguments to lin()")
            raw_terms.extend((str(k), _check_strict_int(v, "coeff")) for k, v in first.items())
            if len(args) == 2:
                eff_offset += _check_strict_int(args[1], "offset")
        elif (
            len(args) in (1, 2)
            and isinstance(first, (tuple, list))
            and (len(first) == 0 or isinstance(first[0], (tuple, list)))
        ):
            for pair in first:
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError(f"Invalid linear term {pair!r}")
                raw_terms.append(
                    (_check_non_empty_str(pair[0], "axis"), _check_strict_int(pair[1], "coeff"))
                )
            if len(args) == 2:
                eff_offset += _check_strict_int(args[1], "offset")
        else:
            for item in args:
                if isinstance(item, (tuple, list)) and len(item) == 2:
                    raw_terms.append(
                        (_check_non_empty_str(item[0], "axis"), _check_strict_int(item[1], "coeff"))
                    )
                else:
                    raise ValueError(f"Invalid term in lin(): {item!r}")

    for k, v in kwargs.items():
        raw_terms.append((_check_non_empty_str(k, "axis"), _check_strict_int(v, "coeff")))

    merged: Dict[str, int] = {}
    for axis_name, coeff in raw_terms:
        updated = merged.get(axis_name, 0) + coeff
        if updated == 0:
            merged.pop(axis_name, None)
        else:
            merged[axis_name] = updated

    return LinearIndex(tuple(merged.items()), eff_offset)


def canonicalize_index(idx: IndexExpr) -> IndexExpr:
    """Normalize an IndexExpr into canonical affine form whenever purely affine."""
    aff = _try_to_affine_terms(idx)
    if aff is not None:
        return _from_affine_terms(aff[0], aff[1])
    return idx


def idx_add(a: Union[IndexExpr, int], b: Union[IndexExpr, int]) -> IndexExpr:
    """Add two IndexExprs (or ints), reducing to canonical LinearIndex when affine."""
    ia = _as_index_expr(a)
    ib = _as_index_expr(b)
    aff_a = _try_to_affine_terms(ia)
    aff_b = _try_to_affine_terms(ib)
    if aff_a is not None and aff_b is not None:
        combined = dict(aff_a[0])
        for k, c in aff_b[0].items():
            val = combined.get(k, 0) + c
            if val == 0:
                combined.pop(k, None)
            else:
                combined[k] = val
        return _from_affine_terms(combined, aff_a[1] + aff_b[1])
    if aff_a is not None and not aff_a[0] and aff_a[1] == 0:
        return canonicalize_index(ib)
    if aff_b is not None and not aff_b[0] and aff_b[1] == 0:
        return canonicalize_index(ia)
    return AddIndex(canonicalize_index(ia), canonicalize_index(ib))


def idx_sub(a: Union[IndexExpr, int], b: Union[IndexExpr, int]) -> IndexExpr:
    """Subtract two IndexExprs (or ints), reducing to canonical LinearIndex when affine."""
    return idx_add(a, idx_mul(b, -1))


def idx_mul(a: Union[IndexExpr, int], b: Union[IndexExpr, int]) -> IndexExpr:
    """Multiply two IndexExprs (or ints), reducing to canonical LinearIndex when affine."""
    ia = _as_index_expr(a)
    ib = _as_index_expr(b)
    aff_a = _try_to_affine_terms(ia)
    aff_b = _try_to_affine_terms(ib)
    if aff_a is not None and aff_b is not None:
        if not aff_a[0]:
            f = aff_a[1]
            if f == 0:
                return ConstInt(0)
            return _from_affine_terms({k: c * f for k, c in aff_b[0].items()}, aff_b[1] * f)
        if not aff_b[0]:
            f = aff_b[1]
            if f == 0:
                return ConstInt(0)
            return _from_affine_terms({k: c * f for k, c in aff_a[0].items()}, aff_a[1] * f)
    if aff_a is not None and not aff_a[0] and aff_a[1] == 1:
        return canonicalize_index(ib)
    if aff_b is not None and not aff_b[0] and aff_b[1] == 1:
        return canonicalize_index(ia)
    return MulIndex(canonicalize_index(ia), canonicalize_index(ib))


def floordiv(expr: Union[IndexExpr, int], divisor: int) -> FloorDivIndex:
    """Create a FloorDivIndex node."""
    return FloorDivIndex(_as_index_expr(expr), divisor)


def mod(expr: Union[IndexExpr, int], modulus: int) -> ModIndex:
    """Create a ModIndex node."""
    return ModIndex(_as_index_expr(expr), modulus)


def indirect(table: str, *args: Union[IndexExpr, int, Sequence[Union[IndexExpr, int]]]) -> IndirectIndex:
    """Create an IndirectIndex lookup node."""
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        arg_seq: Sequence[Union[IndexExpr, int]] = args[0]
    else:
        arg_seq = args  # type: ignore[assignment]
    return IndirectIndex(table, tuple(_as_index_expr(a) for a in arg_seq))


@dataclass(frozen=True)
class AffinePredicate:
    """Linear inequality sum(coeff * axis_val) <= rhs."""

    terms: Tuple[Tuple[str, int], ...]
    rhs: int = 0

    def __post_init__(self) -> None:
        _check_strict_int(self.rhs, "AffinePredicate.rhs")
        if not isinstance(self.terms, tuple):
            raise TypeError("AffinePredicate.terms must be a tuple")
        for pair in self.terms:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(f"Invalid AffinePredicate term {pair!r}")
            _check_non_empty_str(pair[0], "AffinePredicate axis")
            _check_strict_int(pair[1], "AffinePredicate coeff")


@dataclass(frozen=True)
class Domain:
    """Iteration domain defined by axis names and optional affine predicates."""

    axes: Tuple[str, ...]
    predicates: Tuple[AffinePredicate, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.axes, tuple):
            raise TypeError("Domain.axes must be a tuple of axis names")
        seen: Set[str] = set()
        for a in self.axes:
            _check_non_empty_str(a, "Domain axis")
            if a in seen:
                raise ValueError(f"Duplicate axis {a!r} in Domain")
            seen.add(a)
        if not isinstance(self.predicates, tuple) or any(
            not isinstance(p, AffinePredicate) for p in self.predicates
        ):
            raise TypeError("Domain.predicates must be a tuple of AffinePredicate")


@dataclass(frozen=True)
class Expr:
    """Base class for pure side-effect-free mathematical expressions."""

    def __add__(self, other: Expr) -> Binary:
        if not isinstance(other, Expr):
            return NotImplemented
        return Binary("add", self, other)

    def __sub__(self, other: Expr) -> Binary:
        if not isinstance(other, Expr):
            return NotImplemented
        return Binary("sub", self, other)

    def __mul__(self, other: Expr) -> Binary:
        if not isinstance(other, Expr):
            return NotImplemented
        return Binary("mul", self, other)

    def __truediv__(self, other: Expr) -> Binary:
        if not isinstance(other, Expr):
            return NotImplemented
        return Binary("div", self, other)

    def __neg__(self) -> Unary:
        return Unary("neg", self)


@dataclass(frozen=True)
class Load(Expr):
    """Read an element from a declared TensorView at the given indices."""

    tensor: str
    indices: Tuple[IndexExpr, ...]

    def __post_init__(self) -> None:
        _check_non_empty_str(self.tensor, "Load.tensor")
        if not isinstance(self.indices, tuple) or any(not isinstance(i, IndexExpr) for i in self.indices):
            raise TypeError("Load.indices must be a tuple of IndexExpr")


@dataclass(frozen=True)
class Var(Expr):
    """Reference to an intermediate LetBinding value (scalar or indexed)."""

    name: str
    indices: Tuple[IndexExpr, ...] = ()

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "Var.name")
        if not isinstance(self.indices, tuple) or any(not isinstance(i, IndexExpr) for i in self.indices):
            raise TypeError("Var.indices must be a tuple of IndexExpr")


@dataclass(frozen=True)
class ConstVal(Expr):
    """Typed scalar constant value."""

    value: Union[float, int, bool]
    dtype: DType = DType.FP32

    def __post_init__(self) -> None:
        if not isinstance(self.dtype, DType):
            raise TypeError(f"ConstVal.dtype must be DType, got {type(self.dtype).__name__}")
        if not isinstance(self.value, (int, float, bool)):
            raise TypeError(f"ConstVal.value must be numeric/bool, got {type(self.value).__name__}")


@dataclass(frozen=True)
class IndexToValue(Expr):
    """Embed an integer IndexExpr as a typed scalar value inside an Expr."""

    index_expr: IndexExpr
    dtype: DType = DType.INT32

    def __post_init__(self) -> None:
        if not isinstance(self.index_expr, IndexExpr):
            raise TypeError(
                f"IndexToValue.index_expr must be IndexExpr, got {type(self.index_expr).__name__}"
            )
        if not isinstance(self.dtype, DType):
            raise TypeError(f"IndexToValue.dtype must be DType, got {type(self.dtype).__name__}")


@dataclass(frozen=True)
class BitExtract(Expr):
    """Extract `bit_width` bits starting at `bit_offset` from an integer word Expr."""

    word_expr: Expr
    bit_offset: IndexExpr
    bit_width: int
    signed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.word_expr, Expr):
            raise TypeError(f"BitExtract.word_expr must be Expr, got {type(self.word_expr).__name__}")
        if isinstance(self.bit_offset, int) and not isinstance(self.bit_offset, bool):
            object.__setattr__(self, "bit_offset", ConstInt(self.bit_offset))
        elif not isinstance(self.bit_offset, IndexExpr):
            raise TypeError(
                f"BitExtract.bit_offset must be IndexExpr, got {type(self.bit_offset).__name__}"
            )
        bw = _check_strict_int(self.bit_width, "BitExtract.bit_width")
        if not (1 <= bw <= 64):
            raise ValueError(f"BitExtract.bit_width must be in [1, 64], got {bw}")
        if not isinstance(self.signed, bool):
            raise TypeError("BitExtract.signed must be bool")


@dataclass(frozen=True)
class SignExtend(Expr):
    """Two's-complement sign-extend the low `bit_width` bits of `val_expr` to `target_dtype`."""

    val_expr: Expr
    bit_width: int
    target_dtype: DType

    def __post_init__(self) -> None:
        if not isinstance(self.val_expr, Expr):
            raise TypeError(f"SignExtend.val_expr must be Expr, got {type(self.val_expr).__name__}")
        bw = _check_strict_int(self.bit_width, "SignExtend.bit_width")
        if not (1 <= bw <= 64):
            raise ValueError(f"SignExtend.bit_width must be in [1, 64], got {bw}")
        if not isinstance(self.target_dtype, DType):
            raise TypeError(
                f"SignExtend.target_dtype must be DType, got {type(self.target_dtype).__name__}"
            )


@dataclass(frozen=True)
class Unary(Expr):
    """Unary scalar math or type conversion operation."""

    op: UnaryOp
    x: Expr
    out_dtype: Optional[DType] = None

    def __post_init__(self) -> None:
        if self.op not in _UNARY_OPS:
            raise ValueError(f"Unsupported Unary op {self.op!r}")
        if not isinstance(self.x, Expr):
            raise TypeError(f"Unary.x must be Expr, got {type(self.x).__name__}")
        if self.op == "cast" and self.out_dtype is None:
            raise ValueError("Unary('cast', ...) requires out_dtype")
        if self.out_dtype is not None and not isinstance(self.out_dtype, DType):
            raise TypeError("Unary.out_dtype must be DType or None")


@dataclass(frozen=True)
class Binary(Expr):
    """Binary scalar arithmetic, comparison, or bitwise/logical operation."""

    op: BinaryOp
    lhs: Expr
    rhs: Expr

    def __post_init__(self) -> None:
        if self.op not in _BINARY_OPS:
            raise ValueError(f"Unsupported Binary op {self.op!r}")
        if not isinstance(self.lhs, Expr) or not isinstance(self.rhs, Expr):
            raise TypeError("Binary lhs and rhs must be Expr")


@dataclass(frozen=True)
class Guard(Expr):
    """Lazy conditional expression: inactive branch is never evaluated or loaded."""

    condition: Expr
    value: Expr
    otherwise: Expr

    def __post_init__(self) -> None:
        if (
            not isinstance(self.condition, Expr)
            or not isinstance(self.value, Expr)
            or not isinstance(self.otherwise, Expr)
        ):
            raise TypeError("Guard fields must all be Expr")


@dataclass(frozen=True)
class Fold(Expr):
    """Associative/ordered reduction (emit='final') or scalar prefix fold (emit='prefix').

    The reserved "custom" spelling can be represented for import. It has no
    combine expression, so a workload containing it cannot be validated.
    """

    axes: Tuple[str, ...]
    combine: CombineOp
    expr: Expr
    init: Optional[Expr] = None
    emit: EmitMode = "final"
    order: FoldOrder = "permutable"
    predicates: Tuple[AffinePredicate, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.axes, tuple) or not self.axes:
            raise ValueError("Fold.axes must be a non-empty tuple of axis names")
        seen: Set[str] = set()
        for a in self.axes:
            _check_non_empty_str(a, "Fold axis")
            if a in seen:
                raise ValueError(f"Duplicate axis {a!r} in Fold.axes")
            seen.add(a)
        if self.combine != "custom":
            self.validate_combine()
        if not isinstance(self.expr, Expr):
            raise TypeError("Fold.expr must be Expr")
        if self.init is not None and not isinstance(self.init, Expr):
            raise TypeError("Fold.init must be Expr or None")
        if self.emit not in _EMIT_MODES:
            raise ValueError(f"Unsupported Fold.emit {self.emit!r}")
        if self.order not in _FOLD_ORDERS:
            raise ValueError(f"Unsupported Fold.order {self.order!r}")
        if not isinstance(self.predicates, tuple) or any(
            not isinstance(p, AffinePredicate) for p in self.predicates
        ):
            raise TypeError("Fold.predicates must be a tuple of AffinePredicate")

    def validate_combine(self) -> None:
        if self.combine not in _DEFINED_COMBINE_OPS:
            raise ValueError(f"Unsupported Fold.combine {self.combine!r} (undefined reduction semantics)")


@dataclass(frozen=True)
class StateSlot:
    """Typed tensor or scalar state slot inside a general state-transition Scan."""

    name: str
    axes: Tuple[Axis, ...]
    dtype: DType
    initial: Expr
    transition: Expr

    def __post_init__(self) -> None:
        _check_non_empty_str(self.name, "StateSlot.name")
        if not isinstance(self.axes, tuple) or any(not isinstance(a, Axis) for a in self.axes):
            raise TypeError("StateSlot.axes must be a tuple of Axis")
        seen: Set[str] = set()
        for a in self.axes:
            if a.name in seen:
                raise ValueError(f"Duplicate axis {a.name!r} in StateSlot({self.name!r}).axes")
            seen.add(a.name)
        if not isinstance(self.dtype, DType):
            raise TypeError(f"StateSlot.dtype must be DType, got {type(self.dtype).__name__}")
        if not isinstance(self.initial, Expr):
            raise TypeError("StateSlot.initial must be Expr")
        if not isinstance(self.transition, Expr):
            raise TypeError("StateSlot.transition must be Expr")


@dataclass(frozen=True)
class Prev(Expr):
    """Lexically bound reference to the previous step's immutable StateSlot value."""

    slot: str
    indices: Tuple[IndexExpr, ...] = ()

    def __post_init__(self) -> None:
        _check_non_empty_str(self.slot, "Prev.slot")
        if not isinstance(self.indices, tuple) or any(not isinstance(i, IndexExpr) for i in self.indices):
            raise TypeError("Prev.indices must be a tuple of IndexExpr")


@dataclass(frozen=True)
class Scan(Expr):
    """First-class multi-slot tensor state-transition recurrence over a single axis."""

    axis: str
    slots: Tuple[StateSlot, ...]
    emit: EmitMode = "final"
    order: ScanOrder = "fixed"
    predicates: Tuple[AffinePredicate, ...] = ()

    def __post_init__(self) -> None:
        _check_non_empty_str(self.axis, "Scan.axis")
        if not isinstance(self.slots, tuple) or not self.slots:
            raise ValueError("Scan.slots must be a non-empty tuple of StateSlot")
        seen_slots: Set[str] = set()
        for s in self.slots:
            if not isinstance(s, StateSlot):
                raise TypeError(f"Scan.slots elements must be StateSlot, got {type(s).__name__}")
            if s.name in seen_slots:
                raise ValueError(f"Duplicate StateSlot name {s.name!r} in Scan")
            seen_slots.add(s.name)
            for sa in s.axes:
                if sa.name == self.axis:
                    raise ValueError(
                        f"StateSlot({s.name!r}) axis {sa.name!r} collides with Scan.axis"
                    )
        if self.emit not in _EMIT_MODES:
            raise ValueError(f"Unsupported Scan.emit {self.emit!r}")
        if self.order not in _SCAN_ORDERS:
            raise ValueError(f"Unsupported Scan.order {self.order!r}")
        if not isinstance(self.predicates, tuple) or any(
            not isinstance(p, AffinePredicate) for p in self.predicates
        ):
            raise TypeError("Scan.predicates must be a tuple of AffinePredicate")

    def get_slot(self, name: str) -> StateSlot:
        """Look up a StateSlot by name."""
        for s in self.slots:
            if s.name == name:
                return s
        raise KeyError(f"Unknown StateSlot {name!r} in Scan over axis {self.axis!r}")


@dataclass(frozen=True)
class StateAt(Expr):
    """Select state version `prefix_length` (0..L, where 0 is initial) of a Scan binding's slot."""

    scan_ref: str
    slot: str
    prefix_length: IndexExpr
    indices: Tuple[IndexExpr, ...] = ()

    def __post_init__(self) -> None:
        _check_non_empty_str(self.scan_ref, "StateAt.scan_ref")
        _check_non_empty_str(self.slot, "StateAt.slot")
        if isinstance(self.prefix_length, int) and not isinstance(self.prefix_length, bool):
            object.__setattr__(self, "prefix_length", ConstInt(self.prefix_length))
        elif not isinstance(self.prefix_length, IndexExpr):
            raise TypeError(
                f"StateAt.prefix_length must be IndexExpr, got {type(self.prefix_length).__name__}"
            )
        if not isinstance(self.indices, tuple) or any(not isinstance(i, IndexExpr) for i in self.indices):
            raise TypeError("StateAt.indices must be a tuple of IndexExpr")


def Reduce(
    axes: Union[str, Tuple[str, ...]],
    op: CombineOp,
    expr: Expr,
    order: FoldOrder = "permutable",
    predicates: Tuple[AffinePredicate, ...] = (),
    init: Optional[Expr] = None,
) -> Fold:
    """Convenience constructor for a final-emitting reduction Fold."""
    axes_tuple = (axes,) if isinstance(axes, str) else axes
    return Fold(
        axes=axes_tuple,
        combine=op,
        expr=expr,
        init=init,
        emit="final",
        order=order,
        predicates=predicates,
    )


# ---------------------------------------------------------------------------
# Unified Scope-Aware Recursive AST Walker (Expr <-> IndexExpr <-> StateSlot)
# ---------------------------------------------------------------------------

ASTNode = Union[Expr, IndexExpr, StateSlot]


@dataclass(frozen=True)
class WalkScope:
    """Lexical binding context at each AST node during unified traversal."""

    bound_axes: Tuple[str, ...] = ()
    active_scan_slots: Tuple[str, ...] = ()
    enclosing_scan_axes: Tuple[str, ...] = ()


def walk_ast_scoped(
    root: ASTNode,
    initial_axes: Sequence[str] = (),
    initial_scan_slots: Sequence[str] = (),
) -> Iterator[Tuple[ASTNode, WalkScope]]:
    """Single unified scope-aware walker traversing Expr, IndexExpr, and StateSlot."""
    init_scope = WalkScope(
        bound_axes=tuple(initial_axes),
        active_scan_slots=tuple(initial_scan_slots),
        enclosing_scan_axes=(),
    )

    def _walk(node: ASTNode, scope: WalkScope) -> Iterator[Tuple[ASTNode, WalkScope]]:
        yield node, scope

        # IndexExpr nodes (including ValueToIndex -> Expr)
        if isinstance(node, (AxisRef, ConstInt, LinearIndex)):
            return
        if isinstance(node, (FloorDivIndex, ModIndex)):
            yield from _walk(node.expr, scope)
            return
        if isinstance(node, IndirectIndex):
            for arg in node.args:
                yield from _walk(arg, scope)
            return
        if isinstance(node, (AddIndex, MulIndex)):
            yield from _walk(node.left, scope)
            yield from _walk(node.right, scope)
            return
        if isinstance(node, ValueToIndex):
            yield from _walk(node.expr, scope)
            return

        # Expr nodes (including Load/Var/Prev/StateAt/BitExtract/IndexToValue -> IndexExpr)
        if isinstance(node, ConstVal):
            return
        if isinstance(node, Load):
            for idx in node.indices:
                yield from _walk(idx, scope)
            return
        if isinstance(node, Var):
            for idx in node.indices:
                yield from _walk(idx, scope)
            return
        if isinstance(node, Prev):
            for idx in node.indices:
                yield from _walk(idx, scope)
            return
        if isinstance(node, StateAt):
            yield from _walk(node.prefix_length, scope)
            for idx in node.indices:
                yield from _walk(idx, scope)
            return
        if isinstance(node, IndexToValue):
            yield from _walk(node.index_expr, scope)
            return
        if isinstance(node, BitExtract):
            yield from _walk(node.word_expr, scope)
            yield from _walk(node.bit_offset, scope)
            return
        if isinstance(node, SignExtend):
            yield from _walk(node.val_expr, scope)
            return
        if isinstance(node, Unary):
            yield from _walk(node.x, scope)
            return
        if isinstance(node, Binary):
            yield from _walk(node.lhs, scope)
            yield from _walk(node.rhs, scope)
            return
        if isinstance(node, Guard):
            yield from _walk(node.condition, scope)
            yield from _walk(node.value, scope)
            yield from _walk(node.otherwise, scope)
            return
        if isinstance(node, Fold):
            if node.init is not None:
                yield from _walk(node.init, scope)
            inner_scope = WalkScope(
                bound_axes=scope.bound_axes + node.axes,
                active_scan_slots=scope.active_scan_slots,
                enclosing_scan_axes=scope.enclosing_scan_axes,
            )
            yield from _walk(node.expr, inner_scope)
            return
        if isinstance(node, Scan):
            slot_names = tuple(s.name for s in node.slots)
            for slot in node.slots:
                yield slot, scope
                slot_ax_names = tuple(a.name for a in slot.axes)
                init_slot_scope = WalkScope(
                    bound_axes=scope.bound_axes + slot_ax_names,
                    active_scan_slots=(),
                    enclosing_scan_axes=scope.enclosing_scan_axes,
                )
                yield from _walk(slot.initial, init_slot_scope)
                trans_slot_scope = WalkScope(
                    bound_axes=scope.bound_axes + (node.axis,) + slot_ax_names,
                    active_scan_slots=slot_names,
                    enclosing_scan_axes=scope.enclosing_scan_axes + (node.axis,),
                )
                yield from _walk(slot.transition, trans_slot_scope)
            return
        if isinstance(node, StateSlot):
            slot_ax_names = tuple(a.name for a in node.axes)
            sub_scope = WalkScope(
                bound_axes=scope.bound_axes + slot_ax_names,
                active_scan_slots=scope.active_scan_slots,
                enclosing_scan_axes=scope.enclosing_scan_axes,
            )
            yield from _walk(node.initial, sub_scope)
            yield from _walk(node.transition, sub_scope)
            return
        raise TypeError(f"Unknown AST node: {type(node).__name__}")

    yield from _walk(root, init_scope)


def walk_ast(root: ASTNode) -> Iterator[ASTNode]:
    """Yield every Expr, IndexExpr, and StateSlot reachable from `root` in pre-order."""
    for node, _ in walk_ast_scoped(root):
        yield node


def walk_index(idx: IndexExpr) -> Iterator[IndexExpr]:
    """Yield every IndexExpr reachable from `idx` (including through ValueToIndex -> Expr)."""
    for node, _ in walk_ast_scoped(idx):
        if isinstance(node, IndexExpr):
            yield node


def walk_expr(expr: Expr) -> Iterator[Expr]:
    """Yield every Expr reachable from `expr` (including through IndexExpr -> ValueToIndex)."""
    for node, _ in walk_ast_scoped(expr):
        if isinstance(node, Expr):
            yield node


def free_axes_ordered(root: ASTNode) -> Tuple[str, ...]:
    """Return free (unbound) axis names referenced inside `root` in encounter order."""
    seen: Set[str] = set()
    ordered: List[str] = []

    def _record(ax_name: str, bound: Set[str]) -> None:
        if ax_name not in bound and ax_name not in seen:
            seen.add(ax_name)
            ordered.append(ax_name)

    for node, scope in walk_ast_scoped(root):
        bound_set = set(scope.bound_axes)
        if isinstance(node, AxisRef):
            _record(node.name, bound_set)
        elif isinstance(node, LinearIndex):
            for name, coeff in node.terms:
                if coeff != 0:
                    _record(name, bound_set)
        elif isinstance(node, Fold):
            fold_bound = bound_set | set(node.axes)
            for pred in node.predicates:
                for name, coeff in pred.terms:
                    if coeff != 0:
                        _record(name, fold_bound)
        elif isinstance(node, Scan):
            scan_bound = bound_set | {node.axis}
            for pred in node.predicates:
                for name, coeff in pred.terms:
                    if coeff != 0:
                        _record(name, scan_bound)

    return tuple(ordered)


def index_referenced_axes(idx: IndexExpr) -> Set[str]:
    """Return all free axis names referenced in an IndexExpr (including via ValueToIndex)."""
    return set(free_axes_ordered(idx))


def index_referenced_tables(idx: IndexExpr) -> Set[str]:
    """Return all tensor names referenced inside an IndexExpr (via IndirectIndex or ValueToIndex)."""
    tensors: Set[str] = set()
    for node, _ in walk_ast_scoped(idx):
        if isinstance(node, IndirectIndex):
            tensors.add(node.table)
        elif isinstance(node, Load):
            tensors.add(node.tensor)
    return tensors


def expr_referenced_tensors(expr: Expr) -> Set[str]:
    """Return all tensor names referenced via Load or IndirectIndex anywhere inside `expr`."""
    tensors: Set[str] = set()
    for node, _ in walk_ast_scoped(expr):
        if isinstance(node, Load):
            tensors.add(node.tensor)
        elif isinstance(node, IndirectIndex):
            tensors.add(node.table)
    return tensors


def expr_referenced_vars(expr: Expr) -> Tuple[str, ...]:
    """Return all LetBinding names referenced via Var or StateAt in encounter order."""
    seen: Set[str] = set()
    ordered: List[str] = []
    for node, _ in walk_ast_scoped(expr):
        ref: Optional[str] = None
        if isinstance(node, Var):
            ref = node.name
        elif isinstance(node, StateAt):
            ref = node.scan_ref
        if ref is not None and ref not in seen:
            seen.add(ref)
            ordered.append(ref)
    return tuple(ordered)


# ---------------------------------------------------------------------------
# Alpha-Renaming across Expr, IndexExpr, Domain, Predicate, and StateSlot
# ---------------------------------------------------------------------------


def rename_predicate(pred: AffinePredicate, axis_map: Mapping[str, str]) -> AffinePredicate:
    """Rename axis references in an AffinePredicate."""
    return AffinePredicate(
        tuple((axis_map.get(name, name), coeff) for name, coeff in pred.terms),
        pred.rhs,
    )


def rename_domain(domain: Domain, axis_map: Mapping[str, str]) -> Domain:
    """Rename axes and predicate references in a Domain."""
    return Domain(
        tuple(axis_map.get(a, a) for a in domain.axes),
        tuple(rename_predicate(p, axis_map) for p in domain.predicates),
    )


def rename_index(
    idx: IndexExpr,
    axis_map: Mapping[str, str],
    tensor_map: Optional[Mapping[str, str]] = None,
    var_map: Optional[Mapping[str, str]] = None,
    slot_map: Optional[Mapping[str, str]] = None,
) -> IndexExpr:
    """Pure alpha-renaming of axes, tensors, vars, and scan slots in an IndexExpr."""
    if isinstance(idx, AxisRef):
        return AxisRef(axis_map.get(idx.name, idx.name))
    if isinstance(idx, ConstInt):
        return idx
    if isinstance(idx, LinearIndex):
        return LinearIndex(
            tuple((axis_map.get(name, name), coeff) for name, coeff in idx.terms),
            idx.offset,
        )
    if isinstance(idx, FloorDivIndex):
        return FloorDivIndex(
            rename_index(idx.expr, axis_map, tensor_map, var_map, slot_map),
            idx.divisor,
        )
    if isinstance(idx, ModIndex):
        return ModIndex(
            rename_index(idx.expr, axis_map, tensor_map, var_map, slot_map),
            idx.modulus,
        )
    if isinstance(idx, IndirectIndex):
        tname = tensor_map.get(idx.table, idx.table) if tensor_map else idx.table
        return IndirectIndex(
            tname,
            tuple(rename_index(a, axis_map, tensor_map, var_map, slot_map) for a in idx.args),
        )
    if isinstance(idx, AddIndex):
        return AddIndex(
            rename_index(idx.left, axis_map, tensor_map, var_map, slot_map),
            rename_index(idx.right, axis_map, tensor_map, var_map, slot_map),
        )
    if isinstance(idx, MulIndex):
        return MulIndex(
            rename_index(idx.left, axis_map, tensor_map, var_map, slot_map),
            rename_index(idx.right, axis_map, tensor_map, var_map, slot_map),
        )
    if isinstance(idx, ValueToIndex):
        return ValueToIndex(
            expr=rename_expr(idx.expr, axis_map, tensor_map, var_map, slot_map),
            rounding=idx.rounding,
            lower_bound=idx.lower_bound,
            upper_bound=idx.upper_bound,
        )
    raise TypeError(f"Unknown IndexExpr node: {type(idx).__name__}")


def rename_expr(
    expr: Expr,
    axis_map: Mapping[str, str],
    tensor_map: Optional[Mapping[str, str]] = None,
    var_map: Optional[Mapping[str, str]] = None,
    slot_map: Optional[Mapping[str, str]] = None,
) -> Expr:
    """Pure alpha-renaming of axes, tensors, let-bound vars, and scan slots in an Expr."""
    if isinstance(expr, Load):
        tname = tensor_map.get(expr.tensor, expr.tensor) if tensor_map else expr.tensor
        return Load(
            tname,
            tuple(rename_index(i, axis_map, tensor_map, var_map, slot_map) for i in expr.indices),
        )
    if isinstance(expr, Var):
        vname = var_map.get(expr.name, expr.name) if var_map else expr.name
        return Var(
            vname,
            tuple(rename_index(i, axis_map, tensor_map, var_map, slot_map) for i in expr.indices),
        )
    if isinstance(expr, ConstVal):
        return expr
    if isinstance(expr, IndexToValue):
        return IndexToValue(
            rename_index(expr.index_expr, axis_map, tensor_map, var_map, slot_map),
            expr.dtype,
        )
    if isinstance(expr, BitExtract):
        return BitExtract(
            word_expr=rename_expr(expr.word_expr, axis_map, tensor_map, var_map, slot_map),
            bit_offset=rename_index(expr.bit_offset, axis_map, tensor_map, var_map, slot_map),
            bit_width=expr.bit_width,
            signed=expr.signed,
        )
    if isinstance(expr, SignExtend):
        return SignExtend(
            val_expr=rename_expr(expr.val_expr, axis_map, tensor_map, var_map, slot_map),
            bit_width=expr.bit_width,
            target_dtype=expr.target_dtype,
        )
    if isinstance(expr, Unary):
        return Unary(
            expr.op,
            rename_expr(expr.x, axis_map, tensor_map, var_map, slot_map),
            expr.out_dtype,
        )
    if isinstance(expr, Binary):
        return Binary(
            expr.op,
            rename_expr(expr.lhs, axis_map, tensor_map, var_map, slot_map),
            rename_expr(expr.rhs, axis_map, tensor_map, var_map, slot_map),
        )
    if isinstance(expr, Guard):
        return Guard(
            rename_expr(expr.condition, axis_map, tensor_map, var_map, slot_map),
            rename_expr(expr.value, axis_map, tensor_map, var_map, slot_map),
            rename_expr(expr.otherwise, axis_map, tensor_map, var_map, slot_map),
        )
    if isinstance(expr, Fold):
        return Fold(
            axes=tuple(axis_map.get(a, a) for a in expr.axes),
            combine=expr.combine,
            expr=rename_expr(expr.expr, axis_map, tensor_map, var_map, slot_map),
            init=(
                rename_expr(expr.init, axis_map, tensor_map, var_map, slot_map)
                if expr.init is not None
                else None
            ),
            emit=expr.emit,
            order=expr.order,
            predicates=tuple(rename_predicate(p, axis_map) for p in expr.predicates),
        )
    if isinstance(expr, Prev):
        sname = slot_map.get(expr.slot, expr.slot) if slot_map else expr.slot
        return Prev(
            sname,
            tuple(rename_index(i, axis_map, tensor_map, var_map, slot_map) for i in expr.indices),
        )
    if isinstance(expr, Scan):
        renamed_slots = tuple(
            StateSlot(
                name=(slot_map.get(s.name, s.name) if slot_map else s.name),
                axes=tuple(Axis(axis_map.get(a.name, a.name), a.extent) for a in s.axes),
                dtype=s.dtype,
                initial=rename_expr(s.initial, axis_map, tensor_map, var_map, slot_map),
                transition=rename_expr(s.transition, axis_map, tensor_map, var_map, slot_map),
            )
            for s in expr.slots
        )
        return Scan(
            axis=axis_map.get(expr.axis, expr.axis),
            slots=renamed_slots,
            emit=expr.emit,
            order=expr.order,
            predicates=tuple(rename_predicate(p, axis_map) for p in expr.predicates),
        )
    if isinstance(expr, StateAt):
        sref = var_map.get(expr.scan_ref, expr.scan_ref) if var_map else expr.scan_ref
        sname = slot_map.get(expr.slot, expr.slot) if slot_map else expr.slot
        return StateAt(
            scan_ref=sref,
            slot=sname,
            prefix_length=rename_index(expr.prefix_length, axis_map, tensor_map, var_map, slot_map),
            indices=tuple(
                rename_index(i, axis_map, tensor_map, var_map, slot_map) for i in expr.indices
            ),
        )
    raise TypeError(f"Unknown Expr node: {type(expr).__name__}")


__all__ = [
    "UnaryOp",
    "BinaryOp",
    "CombineOp",
    "EmitMode",
    "FoldOrder",
    "ScanOrder",
    "IndexRounding",
    "Axis",
    "IndexExpr",
    "AxisRef",
    "ConstInt",
    "LinearIndex",
    "FloorDivIndex",
    "ModIndex",
    "IndirectIndex",
    "AddIndex",
    "MulIndex",
    "ValueToIndex",
    "ax",
    "lin",
    "canonicalize_index",
    "idx_add",
    "idx_sub",
    "idx_mul",
    "floordiv",
    "mod",
    "indirect",
    "AffinePredicate",
    "Domain",
    "Expr",
    "Load",
    "Var",
    "ConstVal",
    "IndexToValue",
    "BitExtract",
    "SignExtend",
    "Unary",
    "Binary",
    "Guard",
    "Fold",
    "StateSlot",
    "Prev",
    "Scan",
    "StateAt",
    "Reduce",
    "ASTNode",
    "WalkScope",
    "walk_ast_scoped",
    "walk_ast",
    "walk_index",
    "walk_expr",
    "free_axes_ordered",
    "index_referenced_axes",
    "index_referenced_tables",
    "expr_referenced_tensors",
    "expr_referenced_vars",
    "rename_predicate",
    "rename_domain",
    "rename_index",
    "rename_expr",
]
