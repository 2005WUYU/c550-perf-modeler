"""Independent typed CPU reference interpreter for WorkloadSpec on small domains."""

from __future__ import annotations

import itertools
import math
import struct
from dataclasses import dataclass
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .dtypes import DType
from .expressions import (
    AddIndex,
    AffinePredicate,
    Axis,
    AxisRef,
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
    LinearIndex,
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
)
from .workload import (
    AxisDecl,
    Collective,
    LetBinding,
    SegmentedAxis,
    StoreOutput,
    TensorView,
    Update,
    WorkloadBinding,
    WorkloadSpec,
)

ScalarVal = Union[int, float, bool]
TypedScalar = Tuple[ScalarVal, DType]


# ---------------------------------------------------------------------------
# Exact Software DType Quantization & Bit Packing Helpers
# ---------------------------------------------------------------------------


def _quantize_bf16(val: float) -> float:
    f32 = float(np.float32(val))
    if math.isnan(f32) or math.isinf(f32):
        return f32
    bits32 = struct.unpack("<I", struct.pack("<f", f32))[0]
    lsb = (bits32 >> 16) & 1
    bias = 0x7FFF + lsb
    bf16_bits = ((bits32 + bias) & 0xFFFFFFFF) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", bf16_bits))[0])


def _quantize_tf32(val: float) -> float:
    f32 = float(np.float32(val))
    if math.isnan(f32) or math.isinf(f32):
        return f32
    bits32 = struct.unpack("<I", struct.pack("<f", f32))[0]
    lsb = (bits32 >> 13) & 1
    bias = 0x0FFF + lsb
    tf32_bits = ((bits32 + bias) & 0xFFFFFFFF) & 0xFFFFE000
    return float(struct.unpack("<f", struct.pack("<I", tf32_bits))[0])


def _quantize_mini_float(val: float, exp_bits: int, mant_bits: int) -> float:
    if math.isnan(val) or math.isinf(val):
        return float(val)
    if val == 0.0:
        return math.copysign(0.0, val)
    sign = -1.0 if math.copysign(1.0, val) < 0.0 else 1.0
    aval = abs(float(val))
    bias = (1 << (exp_bits - 1)) - 1
    max_exp = (1 << exp_bits) - 2 - bias
    min_exp = 1 - bias

    min_subnormal = math.ldexp(1.0, min_exp - mant_bits)
    if aval < min_subnormal * 0.5:
        return sign * 0.0

    exp = math.floor(math.log2(aval))
    if exp < min_exp:
        q = round(aval / min_subnormal) * min_subnormal
        return sign * float(q)
    if exp > max_exp:
        max_val = math.ldexp(2.0 - math.ldexp(1.0, -mant_bits), max_exp)
        return sign * float(max_val)

    step = math.ldexp(1.0, exp - mant_bits)
    q = round(aval / step) * step
    max_val = math.ldexp(2.0 - math.ldexp(1.0, -mant_bits), max_exp)
    if q > max_val:
        q = max_val
    return sign * float(q)


def coerce_scalar(val: ScalarVal, dtype: DType) -> ScalarVal:
    """Coerce a Python/NumPy scalar to the exact numerical representation of `dtype`."""
    if dtype == DType.BOOL:
        return bool(val)

    if dtype.is_integer:
        if isinstance(val, bool):
            ival = 1 if val else 0
        elif isinstance(val, (float, np.floating)):
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Cannot convert non-finite float {val!r} to integer {dtype.value}")
            ival = math.trunc(fval)
        else:
            ival = int(val)
        mask = (1 << dtype.bits) - 1
        raw = ival & mask
        if dtype.is_signed and (raw & (1 << (dtype.bits - 1))):
            return raw - (1 << dtype.bits)
        return raw

    f = float(val)
    if dtype == DType.FP64:
        return float(np.float64(f))
    if dtype == DType.FP32:
        return float(np.float32(f))
    if dtype == DType.FP16:
        return float(np.float16(f))
    if dtype == DType.BF16:
        return _quantize_bf16(f)
    if dtype == DType.TF32:
        return _quantize_tf32(f)
    if dtype == DType.FP8_E4M3:
        return _quantize_mini_float(f, exp_bits=4, mant_bits=3)
    if dtype == DType.FP8_E5M2:
        return _quantize_mini_float(f, exp_bits=5, mant_bits=2)
    raise ValueError(f"Unsupported DType {dtype!r}")


def _numpy_container_dtype(dtype: DType) -> np.dtype:
    table = {
        DType.BOOL: np.dtype(np.bool_),
        DType.INT4: np.dtype(np.int8),
        DType.UINT4: np.dtype(np.uint8),
        DType.INT8: np.dtype(np.int8),
        DType.UINT8: np.dtype(np.uint8),
        DType.INT16: np.dtype(np.int16),
        DType.UINT16: np.dtype(np.uint16),
        DType.INT32: np.dtype(np.int32),
        DType.UINT32: np.dtype(np.uint32),
        DType.INT64: np.dtype(np.int64),
        DType.UINT64: np.dtype(np.uint64),
        DType.FP8_E4M3: np.dtype(np.float32),
        DType.FP8_E5M2: np.dtype(np.float32),
        DType.FP16: np.dtype(np.float16),
        DType.BF16: np.dtype(np.float32),
        DType.TF32: np.dtype(np.float32),
        DType.FP32: np.dtype(np.float32),
        DType.FP64: np.dtype(np.float64),
    }
    return table[dtype]


def _scalar_to_bits(val: ScalarVal, dtype: DType, width_bits: int) -> int:
    cval = coerce_scalar(val, dtype)
    mask = (1 << width_bits) - 1
    if dtype == DType.BOOL:
        return 1 if cval else 0
    if dtype.is_integer:
        return int(cval) & mask
    if dtype == DType.FP16:
        return int(np.float16(cval).view(np.uint16)) & mask
    if dtype in (DType.FP32, DType.TF32):
        return int(struct.unpack("<I", struct.pack("<f", float(cval)))[0]) & mask
    if dtype == DType.BF16:
        bits32 = struct.unpack("<I", struct.pack("<f", float(cval)))[0]
        return (bits32 >> 16) & 0xFFFF
    if dtype == DType.FP64:
        return int(struct.unpack("<Q", struct.pack("<d", float(cval)))[0]) & mask
    if dtype in (DType.FP8_E4M3, DType.FP8_E5M2):
        # Pack via mini-float sign/exp/mantissa bit layout
        f = float(cval)
        exp_b = dtype.exponent_bits
        man_b = dtype.mantissa_bits
        bias = (1 << (exp_b - 1)) - 1
        sign_bit = 1 if math.copysign(1.0, f) < 0.0 else 0
        if math.isnan(f):
            return (sign_bit << 7) | (((1 << exp_b) - 1) << man_b) | 1
        if math.isinf(f):
            return (sign_bit << 7) | (((1 << exp_b) - 1) << man_b)
        af = abs(f)
        if af == 0.0:
            return sign_bit << 7
        min_exp = 1 - bias
        min_sub = math.ldexp(1.0, min_exp - man_b)
        exp = math.floor(math.log2(af))
        if exp < min_exp:
            m = int(round(af / min_sub)) & ((1 << man_b) - 1)
            return (sign_bit << 7) | m
        e_enc = min((1 << exp_b) - 2, max(1, exp + bias))
        frac = af / math.ldexp(1.0, e_enc - bias) - 1.0
        m = min((1 << man_b) - 1, max(0, int(round(frac * (1 << man_b)))))
        return (sign_bit << 7) | (e_enc << man_b) | m
    raise ValueError(f"Cannot bit-encode DType {dtype!r}")


def _bits_to_scalar(raw_bits: int, dtype: DType, width_bits: int) -> ScalarVal:
    mask = (1 << width_bits) - 1
    raw = raw_bits & mask
    if dtype == DType.BOOL:
        return bool(raw != 0)
    if dtype.is_integer:
        if dtype.is_signed and (raw & (1 << (width_bits - 1))):
            return raw - (1 << width_bits)
        return raw
    if dtype == DType.FP16:
        return float(np.uint16(raw).view(np.float16))
    if dtype in (DType.FP32, DType.TF32):
        return coerce_scalar(float(struct.unpack("<f", struct.pack("<I", raw))[0]), dtype)
    if dtype == DType.BF16:
        return float(struct.unpack("<f", struct.pack("<I", (raw & 0xFFFF) << 16))[0])
    if dtype == DType.FP64:
        return float(struct.unpack("<d", struct.pack("<Q", raw))[0])
    if dtype in (DType.FP8_E4M3, DType.FP8_E5M2):
        exp_b = dtype.exponent_bits
        man_b = dtype.mantissa_bits
        bias = (1 << (exp_b - 1)) - 1
        sign = -1.0 if ((raw >> 7) & 1) else 1.0
        e_enc = (raw >> man_b) & ((1 << exp_b) - 1)
        m = raw & ((1 << man_b) - 1)
        if e_enc == (1 << exp_b) - 1:
            return float("nan") if m != 0 else sign * float("inf")
        if e_enc == 0:
            return sign * math.ldexp(float(m), (1 - bias) - man_b)
        return sign * math.ldexp(1.0 + float(m) / float(1 << man_b), e_enc - bias)
    raise ValueError(f"Cannot bit-decode DType {dtype!r}")


class _BitBackedBuffer:
    """Bit-accurate raw memory backing for aliased or custom-strided TensorViews."""

    def __init__(self, total_bits: int) -> None:
        n_bytes = max(1, (total_bits + 7) // 8)
        self._buf = bytearray(n_bytes)
        self._total_bits = n_bytes * 8

    def read_bits(self, bit_offset: int, width: int) -> int:
        if bit_offset < 0 or bit_offset + width > self._total_bits:
            raise IndexError(
                f"Bit read [{bit_offset}, {bit_offset + width}) outside buffer [0, {self._total_bits})"
            )
        out = 0
        for b in range(width):
            pos = bit_offset + b
            byte_val = self._buf[pos >> 3]
            bit_val = (byte_val >> (pos & 7)) & 1
            out |= bit_val << b
        return out

    def write_bits(self, bit_offset: int, width: int, raw_val: int) -> None:
        if bit_offset < 0 or bit_offset + width > self._total_bits:
            raise IndexError(
                f"Bit write [{bit_offset}, {bit_offset + width}) outside buffer [0, {self._total_bits})"
            )
        for b in range(width):
            pos = bit_offset + b
            bit_val = (raw_val >> b) & 1
            byte_idx = pos >> 3
            shift = pos & 7
            if bit_val:
                self._buf[byte_idx] |= 1 << shift
            else:
                self._buf[byte_idx] &= ~(1 << shift)


class _TensorStorage:
    """Unified typed tensor storage supporting both fast ndarray and aliased bit views."""

    def __init__(
        self,
        tv: TensorView,
        shared_bit_buf: Optional[_BitBackedBuffer] = None,
    ) -> None:
        self.tv = tv
        self._bit_buf = shared_bit_buf
        self._arr: Optional[np.ndarray] = None
        if shared_bit_buf is None:
            self._arr = np.zeros(tv.shape, dtype=_numpy_container_dtype(tv.dtype))

    def _check_coords(self, coords: Tuple[int, ...]) -> None:
        if len(coords) != len(self.tv.shape):
            raise IndexError(
                f"Tensor {self.tv.name!r} expects {len(self.tv.shape)} indices, got {len(coords)}"
            )
        for d, (c, ext) in enumerate(zip(coords, self.tv.shape)):
            if c < 0 or c >= ext:
                raise IndexError(
                    f"Out-of-bounds access on tensor {self.tv.name!r} dim {d}: "
                    f"index {c} not in [0, {ext})"
                )

    def load_from_array(self, arr: np.ndarray) -> None:
        arr_np = np.asarray(arr)
        if tuple(arr_np.shape) != self.tv.shape:
            raise ValueError(
                f"Input tensor {self.tv.name!r} shape {tuple(arr_np.shape)} != expected {self.tv.shape}"
            )
        if self._arr is not None:
            it = np.ndindex(self.tv.shape)
            for coord in it:
                self._arr[coord] = coerce_scalar(arr_np[coord].item(), self.tv.dtype)
        else:
            assert self._bit_buf is not None
            eb = self.tv.element_bits()
            for coord in np.ndindex(self.tv.shape):
                off = self.tv.element_offset_bits(coord)
                raw = _scalar_to_bits(arr_np[coord].item(), self.tv.dtype, eb)
                self._bit_buf.write_bits(off, eb, raw)

    def read(self, coords: Tuple[int, ...]) -> TypedScalar:
        self._check_coords(coords)
        if self._arr is not None:
            return coerce_scalar(self._arr[coords].item(), self.tv.dtype), self.tv.dtype
        assert self._bit_buf is not None
        eb = self.tv.element_bits()
        off = self.tv.element_offset_bits(coords)
        raw = self._bit_buf.read_bits(off, eb)
        return _bits_to_scalar(raw, self.tv.dtype, eb), self.tv.dtype

    def write(self, coords: Tuple[int, ...], val: ScalarVal) -> None:
        self._check_coords(coords)
        cval = coerce_scalar(val, self.tv.dtype)
        if self._arr is not None:
            self._arr[coords] = cval
            return
        assert self._bit_buf is not None
        eb = self.tv.element_bits()
        off = self.tv.element_offset_bits(coords)
        raw = _scalar_to_bits(cval, self.tv.dtype, eb)
        self._bit_buf.write_bits(off, eb, raw)

    def to_numpy(self) -> np.ndarray:
        if self._arr is not None:
            return self._arr.copy()
        out = np.zeros(self.tv.shape, dtype=_numpy_container_dtype(self.tv.dtype))
        for coord in np.ndindex(self.tv.shape):
            out[coord], _ = self.read(coord)
        return out


# ---------------------------------------------------------------------------
# Intermediate LetBinding & Scan History Containers
# ---------------------------------------------------------------------------


@dataclass
class _LetValue:
    axes: Tuple[str, ...]
    shape: Tuple[int, ...]
    dtype: DType
    data: Dict[Tuple[int, ...], ScalarVal]


@dataclass
class _ScanHistory:
    outer_axes: Tuple[str, ...]
    outer_shape: Tuple[int, ...]
    scan_expr: Scan
    # outer_coord -> active_steps_count
    active_lengths: Dict[Tuple[int, ...], int]
    # outer_coord -> slot_name -> version (0..L) -> slot_coord -> ScalarVal
    versions: Dict[Tuple[int, ...], Dict[str, List[Dict[Tuple[int, ...], ScalarVal]]]]


# ---------------------------------------------------------------------------
# Core Reference Evaluator
# ---------------------------------------------------------------------------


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
    # Both integers
    if dt_a.bits != dt_b.bits:
        return dt_a if dt_a.bits > dt_b.bits else dt_b
    if dt_a.is_signed != dt_b.is_signed:
        if dt_a.bits < 64:
            wider = {4: DType.INT8, 8: DType.INT16, 16: DType.INT32, 32: DType.INT64}[dt_a.bits]
            return wider
        return DType.INT64
    return dt_a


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


class _SingleRankEvaluator:
    """Reference single-rank evaluator for WorkloadSpec."""

    def __init__(
        self,
        spec: WorkloadSpec,
        inputs: Mapping[str, np.ndarray],
        binding: Optional[WorkloadBinding] = None,
        local_shard_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None,
        axis_extent_overrides: Optional[Mapping[str, int]] = None,
    ) -> None:
        self.spec = spec
        self.binding = binding
        self.raw_inputs = inputs
        self.axis_map: Dict[str, AxisDecl] = {}
        for a in spec.all_axes():
            if axis_extent_overrides and a.name in axis_extent_overrides and isinstance(a, Axis):
                self.axis_map[a.name] = Axis(a.name, axis_extent_overrides[a.name])
            else:
                self.axis_map[a.name] = a

        self.tensor_views: Dict[str, TensorView] = {}
        for tv in spec.tensors:
            if local_shard_shapes and tv.name in local_shard_shapes:
                lshape = local_shard_shapes[tv.name]
                self.tensor_views[tv.name] = TensorView(
                    name=tv.name,
                    shape=lshape,
                    dtype=tv.dtype,
                    role=tv.role,
                    base=tv.base,
                    origin_bits=tv.origin_bits,
                    strides_bits=None if tv.strides_bits is None else tv.strides_bits,
                    storage_encoding=tv.storage_encoding,
                    base_alignment_bytes=tv.base_alignment_bytes,
                    required_space=tv.required_space,
                    ownership=tv.ownership,
                    index_contract=tv.index_contract,
                )
            else:
                self.tensor_views[tv.name] = tv

        # Detect shared base aliasing or custom bit strides/origins
        base_counts: Dict[str, int] = {}
        base_max_bit: Dict[str, int] = {}
        for tv in self.tensor_views.values():
            bname = tv.base or tv.name
            base_counts[bname] = base_counts.get(bname, 0) + 1
            strides = tv.effective_strides_bits()
            max_off = tv.origin_bits + sum(
                max(0, (ext - 1) * st) for ext, st in zip(tv.shape, strides)
            )
            min_off = tv.origin_bits + sum(
                min(0, (ext - 1) * st) for ext, st in zip(tv.shape, strides)
            )
            if min_off < 0:
                raise ValueError(f"Negative bit offset {min_off} in TensorView {tv.name!r}")
            end_bit = max_off + tv.element_bits()
            if end_bit > base_max_bit.get(bname, 0):
                base_max_bit[bname] = end_bit

        shared_buffers: Dict[str, _BitBackedBuffer] = {}
        for tv in self.tensor_views.values():
            bname = tv.base or tv.name
            needs_bit_buf = (
                base_counts[bname] > 1 or tv.origin_bits != 0 or tv.strides_bits is not None
            )
            if needs_bit_buf and bname not in shared_buffers:
                shared_buffers[bname] = _BitBackedBuffer(base_max_bit[bname])

        self.storages: Dict[str, _TensorStorage] = {}
        self.populated_bases: Set[str] = set()
        for tv in self.tensor_views.values():
            bname = tv.base or tv.name
            self.storages[tv.name] = _TensorStorage(tv, shared_buffers.get(bname))
            if tv.name in inputs:
                self.storages[tv.name].load_from_array(inputs[tv.name])
                self.populated_bases.add(bname)
            elif tv.role == "input":
                if bname in inputs:
                    self.storages[tv.name].load_from_array(inputs[bname])
                    self.populated_bases.add(bname)

        self.let_values: Dict[str, _LetValue] = {}
        self.scan_histories: Dict[str, _ScanHistory] = {}
        self.let_bindings: Dict[str, LetBinding] = {}

    def infer_dtype(self, expr: Expr, slot_dtypes: Optional[Mapping[str, DType]] = None) -> DType:
        if isinstance(expr, Load):
            return self.tensor_views[expr.tensor].dtype
        if isinstance(expr, Var):
            if expr.name in self.let_values:
                return self.let_values[expr.name].dtype
            lb = self.let_bindings[expr.name]
            if lb.value_dtype is not None:
                return lb.value_dtype
            return self.infer_dtype(lb.expr, slot_dtypes)
        if isinstance(expr, ConstVal):
            return expr.dtype
        if isinstance(expr, IndexToValue):
            return expr.dtype
        if isinstance(expr, BitExtract):
            return _bit_extract_dtype(expr.bit_width, expr.signed)
        if isinstance(expr, SignExtend):
            return expr.target_dtype
        if isinstance(expr, Prev):
            assert slot_dtypes is not None and expr.slot in slot_dtypes
            return slot_dtypes[expr.slot]
        if isinstance(expr, StateAt):
            hist = self.scan_histories[expr.scan_ref]
            return hist.scan_expr.get_slot(expr.slot).dtype
        if isinstance(expr, Unary):
            if expr.op == "cast":
                assert expr.out_dtype is not None
                return expr.out_dtype
            return self.infer_dtype(expr.x, slot_dtypes)
        if isinstance(expr, Binary):
            if expr.op in ("lt", "le", "eq"):
                return DType.BOOL
            return _promote_dtype(
                self.infer_dtype(expr.lhs, slot_dtypes),
                self.infer_dtype(expr.rhs, slot_dtypes),
            )
        if isinstance(expr, Guard):
            return _promote_dtype(
                self.infer_dtype(expr.value, slot_dtypes),
                self.infer_dtype(expr.otherwise, slot_dtypes),
            )
        if isinstance(expr, Fold):
            body_dt = self.infer_dtype(expr.expr, slot_dtypes)
            if body_dt.is_floating and expr.combine in ("sum", "prod"):
                return _promote_dtype(body_dt, self.spec.numerics.accum_dtype)
            return body_dt
        if isinstance(expr, Scan):
            return expr.slots[0].dtype
        return DType.FP32

    def _axis_range(self, ax_name: str, env: Mapping[str, int], local_axes: Mapping[str, AxisDecl]) -> range:
        decl = local_axes[ax_name]
        if isinstance(decl, Axis):
            return range(0, decl.extent)

        assert isinstance(decl, SegmentedAxis)
        parent_flat = 0
        for p in decl.parent_axes:
            p_decl = local_axes[p]
            parent_flat = parent_flat * p_decl.extent + env[p]

        has_bound_len = self.binding is not None and ax_name in self.binding.segment_lengths
        bound_len: Optional[int] = None
        if has_bound_len:
            assert self.binding is not None
            seg_tuple = self.binding.segment_lengths[ax_name]
            if parent_flat >= len(seg_tuple):
                raise IndexError(
                    f"WorkloadBinding.segment_lengths[{ax_name!r}] length {len(seg_tuple)} "
                    f"<= parent flat index {parent_flat}"
                )
            bound_len = seg_tuple[parent_flat]
            if bound_len > decl.static_upper_bound:
                raise ValueError(
                    f"Segment length {bound_len} for {ax_name!r} exceeds "
                    f"static_upper_bound {decl.static_upper_bound}"
                )

        if (
            has_bound_len
            and isinstance(decl.lower, int)
            and isinstance(decl.upper, int)
            and decl.lower == 0
            and decl.upper == decl.static_upper_bound
        ):
            assert bound_len is not None
            return range(0, bound_len)

        def _can_eval_bound(b: Union[int, Expr]) -> bool:
            if isinstance(b, int):
                return True
            from .expressions import expr_referenced_tensors

            return all(
                (self.tensor_views[t].base or t) in self.populated_bases
                or self.tensor_views[t].role != "input"
                for t in expr_referenced_tensors(b)
            )

        if has_bound_len and not (_can_eval_bound(decl.lower) and _can_eval_bound(decl.upper)):
            assert bound_len is not None
            lo_val = decl.lower if isinstance(decl.lower, int) else 0
            return range(lo_val, lo_val + bound_len)

        lo = (
            decl.lower
            if isinstance(decl.lower, int)
            else int(self.eval_expr(decl.lower, env, local_axes, None)[0])
        )
        hi = (
            decl.upper
            if isinstance(decl.upper, int)
            else int(self.eval_expr(decl.upper, env, local_axes, None)[0])
        )
        active_len = max(0, hi - lo)
        if active_len > decl.static_upper_bound:
            raise ValueError(
                f"Runtime segment [{lo}, {hi}) length {active_len} for {ax_name!r} "
                f"exceeds static_upper_bound {decl.static_upper_bound}"
            )
        if bound_len is not None and active_len != bound_len:
            raise ValueError(
                f"SegmentedAxis {ax_name!r} runtime length {active_len} != "
                f"WorkloadBinding length {bound_len} at parent index {parent_flat}"
            )
        return range(lo, hi) if hi > lo else range(0, 0)

    def _predicates_hold(
        self,
        preds: Sequence[AffinePredicate],
        env: Mapping[str, int],
    ) -> bool:
        for pred in preds:
            if any(ax_n not in env for ax_n, coeff in pred.terms if coeff != 0):
                continue
            lhs = sum(coeff * env[ax_n] for ax_n, coeff in pred.terms)
            if lhs > pred.rhs:
                return False
        return True

    def _topo_order_axes(
        self,
        axes: Sequence[str],
        already_bound: Set[str],
        local_axes: Mapping[str, AxisDecl],
    ) -> Tuple[str, ...]:
        remaining = list(axes)
        ordered: List[str] = []
        bound = set(already_bound)
        while remaining:
            progressed = False
            for a in list(remaining):
                decl = local_axes[a]
                if isinstance(decl, SegmentedAxis) and not set(decl.parent_axes).issubset(bound):
                    continue
                ordered.append(a)
                bound.add(a)
                remaining.remove(a)
                progressed = True
            if not progressed:
                raise ValueError(f"Unresolvable SegmentedAxis parent order among {remaining}")
        return tuple(ordered)

    def iter_domain(
        self,
        axes: Sequence[str],
        predicates: Sequence[AffinePredicate],
        base_env: Mapping[str, int],
        local_axes: Mapping[str, AxisDecl],
    ) -> Iterator[Dict[str, int]]:
        all_preds = tuple(self.spec.global_predicates) + tuple(predicates)
        topo_axes = self._topo_order_axes(axes, set(base_env.keys()), local_axes)

        def _recurse(depth: int, cur_env: Dict[str, int]) -> Iterator[Dict[str, int]]:
            if depth == len(topo_axes):
                if self._predicates_hold(all_preds, cur_env):
                    yield dict(cur_env)
                return
            ax_name = topo_axes[depth]
            for val in self._axis_range(ax_name, cur_env, local_axes):
                cur_env[ax_name] = val
                yield from _recurse(depth + 1, cur_env)
            cur_env.pop(ax_name, None)

        yield from _recurse(0, dict(base_env))

    def eval_index(
        self,
        idx: IndexExpr,
        env: Mapping[str, int],
        local_axes: Mapping[str, AxisDecl],
        prev_state: Optional[Mapping[str, Tuple[StateSlot, Mapping[Tuple[int, ...], ScalarVal]]]],
    ) -> int:
        if isinstance(idx, ConstInt):
            return idx.value
        if isinstance(idx, AxisRef):
            if idx.name not in env:
                raise KeyError(f"Unbound axis {idx.name!r} during index evaluation")
            return env[idx.name]
        if isinstance(idx, LinearIndex):
            total = idx.offset
            for name, coeff in idx.terms:
                if coeff != 0:
                    total += coeff * env[name]
            return total
        if isinstance(idx, FloorDivIndex):
            return self.eval_index(idx.expr, env, local_axes, prev_state) // idx.divisor
        if isinstance(idx, ModIndex):
            return self.eval_index(idx.expr, env, local_axes, prev_state) % idx.modulus
        if isinstance(idx, AddIndex):
            return self.eval_index(idx.left, env, local_axes, prev_state) + self.eval_index(
                idx.right, env, local_axes, prev_state
            )
        if isinstance(idx, MulIndex):
            return self.eval_index(idx.left, env, local_axes, prev_state) * self.eval_index(
                idx.right, env, local_axes, prev_state
            )
        if isinstance(idx, IndirectIndex):
            coords = tuple(self.eval_index(a, env, local_axes, prev_state) for a in idx.args)
            val, dt = self.storages[idx.table].read(coords)
            if not dt.is_integer:
                raise TypeError(
                    f"IndirectIndex table {idx.table!r} must have integer dtype, got {dt.value}"
                )
            return int(val)
        if isinstance(idx, ValueToIndex):
            sval, dt = self.eval_expr(idx.expr, env, local_axes, prev_state)
            if dt.is_integer or dt == DType.BOOL:
                ival = int(sval)
            else:
                fval = float(sval)
                if not math.isfinite(fval):
                    raise ValueError(f"Non-finite value {sval!r} encountered in ValueToIndex")
                if idx.rounding == "floor":
                    ival = math.floor(fval)
                elif idx.rounding == "trunc":
                    ival = math.trunc(fval)
                elif idx.rounding == "round":
                    ival = int(round(fval))
                else:
                    raise ValueError(f"Unsupported rounding {idx.rounding!r}")
            if idx.lower_bound is not None and ival < idx.lower_bound:
                ival = idx.lower_bound
            if idx.upper_bound is not None and ival > idx.upper_bound:
                ival = idx.upper_bound
            return ival
        raise TypeError(f"Unsupported IndexExpr {type(idx).__name__}")

    def _empty_fold_identity(self, combine: str, dtype: DType) -> ScalarVal:
        if combine == "sum":
            return coerce_scalar(0.0 if dtype.is_floating else 0, dtype)
        if combine == "prod":
            return coerce_scalar(1.0 if dtype.is_floating else 1, dtype)
        if combine == "max":
            if dtype.is_floating:
                return float("-inf")
            return dtype.int_min
        if combine == "min":
            if dtype.is_floating:
                return float("inf")
            return dtype.int_max
        raise ValueError(f"No empty-domain identity for combine={combine!r}")

    @staticmethod
    def _combine_values(combine: str, acc: ScalarVal, val: ScalarVal, dtype: DType) -> ScalarVal:
        if combine == "sum":
            return coerce_scalar((float(acc) + float(val)) if dtype.is_floating else (int(acc) + int(val)), dtype)
        if combine == "prod":
            return coerce_scalar((float(acc) * float(val)) if dtype.is_floating else (int(acc) * int(val)), dtype)
        if combine == "max":
            if dtype.is_floating:
                fa, fv = float(acc), float(val)
                if math.isnan(fa) or math.isnan(fv):
                    return float("nan")
                return coerce_scalar(fa if fa >= fv else fv, dtype)
            return coerce_scalar(max(int(acc), int(val)), dtype)
        if combine == "min":
            if dtype.is_floating:
                fa, fv = float(acc), float(val)
                if math.isnan(fa) or math.isnan(fv):
                    return float("nan")
                return coerce_scalar(fa if fa <= fv else fv, dtype)
            return coerce_scalar(min(int(acc), int(val)), dtype)
        raise ValueError(f"Unsupported combine operation {combine!r}")

    def eval_expr(
        self,
        expr: Expr,
        env: Mapping[str, int],
        local_axes: Mapping[str, AxisDecl],
        prev_state: Optional[Mapping[str, Tuple[StateSlot, Mapping[Tuple[int, ...], ScalarVal]]]],
    ) -> TypedScalar:
        if isinstance(expr, ConstVal):
            return coerce_scalar(expr.value, expr.dtype), expr.dtype

        if isinstance(expr, IndexToValue):
            ival = self.eval_index(expr.index_expr, env, local_axes, prev_state)
            return coerce_scalar(ival, expr.dtype), expr.dtype

        if isinstance(expr, Load):
            tv = self.tensor_views[expr.tensor]
            if tv.role == "input" and (tv.base or tv.name) not in self.populated_bases:
                raise KeyError(f"Missing input array for tensor {expr.tensor!r}")
            coords = tuple(self.eval_index(i, env, local_axes, prev_state) for i in expr.indices)
            return self.storages[expr.tensor].read(coords)

        if isinstance(expr, Var):
            lv = self.let_values[expr.name]
            coords = tuple(self.eval_index(i, env, local_axes, prev_state) for i in expr.indices)
            for d, (c, ext) in enumerate(zip(coords, lv.shape)):
                if c < 0 or c >= ext:
                    raise IndexError(
                        f"Out-of-bounds Var({expr.name!r}) dim {d}: index {c} not in [0, {ext})"
                    )
            if coords not in lv.data:
                raise IndexError(f"Inactive or uncomputed coordinate {coords} in Var({expr.name!r})")
            return lv.data[coords], lv.dtype

        if isinstance(expr, Prev):
            if prev_state is None or expr.slot not in prev_state:
                raise RuntimeError(f"Escaped or unbound Prev({expr.slot!r})")
            slot_decl, slot_data = prev_state[expr.slot]
            coords = tuple(self.eval_index(i, env, local_axes, prev_state) for i in expr.indices)
            for d, (c, sa) in enumerate(zip(coords, slot_decl.axes)):
                if c < 0 or c >= sa.extent:
                    raise IndexError(
                        f"Out-of-bounds Prev({expr.slot!r}) dim {d}: index {c} not in [0, {sa.extent})"
                    )
            return slot_data[coords], slot_decl.dtype

        if isinstance(expr, StateAt):
            hist = self.scan_histories[expr.scan_ref]
            slot_decl = hist.scan_expr.get_slot(expr.slot)
            k_ver = self.eval_index(expr.prefix_length, env, local_axes, prev_state)
            raw_coords = tuple(self.eval_index(i, env, local_axes, prev_state) for i in expr.indices)
            outer_rank = len(hist.outer_axes)
            slot_rank = len(slot_decl.axes)
            if len(raw_coords) == outer_rank + slot_rank:
                outer_coords = raw_coords[:outer_rank]
                slot_coords = raw_coords[outer_rank:]
            elif outer_rank > 0 and len(raw_coords) == slot_rank:
                outer_coords = tuple(env[a] for a in hist.outer_axes)
                slot_coords = raw_coords
            else:
                raise IndexError(
                    f"Invalid StateAt({expr.scan_ref!r}, {expr.slot!r}) index count {len(raw_coords)}"
                )

            for d, (c, ext) in enumerate(zip(outer_coords, hist.outer_shape)):
                if c < 0 or c >= ext:
                    raise IndexError(
                        f"Out-of-bounds outer coord in StateAt({expr.scan_ref!r}): dim {d} index {c}"
                    )
            if outer_coords not in hist.versions:
                raise IndexError(
                    f"Inactive outer coordinate {outer_coords} in StateAt({expr.scan_ref!r})"
                )
            max_ver = hist.active_lengths[outer_coords]
            if k_ver < 0 or k_ver > max_ver:
                raise IndexError(
                    f"StateAt({expr.scan_ref!r}, {expr.slot!r}) prefix_length {k_ver} "
                    f"out of range [0, {max_ver}]"
                )
            for d, (c, sa) in enumerate(zip(slot_coords, slot_decl.axes)):
                if c < 0 or c >= sa.extent:
                    raise IndexError(
                        f"Out-of-bounds slot coord in StateAt({expr.scan_ref!r}, {expr.slot!r}): "
                        f"dim {d} index {c} not in [0, {sa.extent})"
                    )
            return hist.versions[outer_coords][expr.slot][k_ver][slot_coords], slot_decl.dtype

        if isinstance(expr, BitExtract):
            w_val, w_dt = self.eval_expr(expr.word_expr, env, local_axes, prev_state)
            if not w_dt.is_integer:
                raise TypeError(
                    f"BitExtract word_expr must evaluate to an integer DType, got {w_dt.value}"
                )
            off = self.eval_index(expr.bit_offset, env, local_axes, prev_state)
            if off < 0 or off + expr.bit_width > w_dt.bits:
                raise IndexError(
                    f"BitExtract [{off}, {off + expr.bit_width}) exceeds {w_dt.bits}-bit word"
                )
            w_unsigned = int(w_val) & ((1 << w_dt.bits) - 1)
            raw = (w_unsigned >> off) & ((1 << expr.bit_width) - 1)
            if expr.signed and (raw & (1 << (expr.bit_width - 1))):
                raw -= 1 << expr.bit_width
            out_dt = _bit_extract_dtype(expr.bit_width, expr.signed)
            return coerce_scalar(raw, out_dt), out_dt

        if isinstance(expr, SignExtend):
            v_val, v_dt = self.eval_expr(expr.val_expr, env, local_axes, prev_state)
            if not v_dt.is_integer and v_dt != DType.BOOL:
                raise TypeError(
                    f"SignExtend val_expr must evaluate to an integer DType, got {v_dt.value}"
                )
            raw = int(v_val) & ((1 << expr.bit_width) - 1)
            if raw & (1 << (expr.bit_width - 1)):
                raw -= 1 << expr.bit_width
            return coerce_scalar(raw, expr.target_dtype), expr.target_dtype

        if isinstance(expr, Guard):
            cond_val, _ = self.eval_expr(expr.condition, env, local_axes, prev_state)
            slot_dts = (
                {k: v[0].dtype for k, v in prev_state.items()} if prev_state is not None else None
            )
            out_dt = self.infer_dtype(expr, slot_dts)
            if bool(cond_val):
                v, _ = self.eval_expr(expr.value, env, local_axes, prev_state)
            else:
                v, _ = self.eval_expr(expr.otherwise, env, local_axes, prev_state)
            return coerce_scalar(v, out_dt), out_dt

        if isinstance(expr, Unary):
            x_val, x_dt = self.eval_expr(expr.x, env, local_axes, prev_state)
            if expr.op == "cast":
                assert expr.out_dtype is not None
                return coerce_scalar(x_val, expr.out_dtype), expr.out_dtype
            if expr.op == "neg":
                res = (-float(x_val)) if x_dt.is_floating else (-int(x_val))
                return coerce_scalar(res, x_dt), x_dt
            if expr.op == "abs":
                res = abs(float(x_val)) if x_dt.is_floating else abs(int(x_val))
                return coerce_scalar(res, x_dt), x_dt
            # Elementary math executes in float64/float32 and casts back to floating dtype
            fx = float(x_val)
            out_dt = x_dt if x_dt.is_floating else DType.FP32
            if expr.op == "exp":
                r = math.exp(fx) if fx < 709.0 else float("inf")
            elif expr.op == "log":
                r = math.log(fx) if fx > 0.0 else (float("-inf") if fx == 0.0 else float("nan"))
            elif expr.op == "sqrt":
                r = math.sqrt(fx) if fx >= 0.0 else float("nan")
            elif expr.op == "rsqrt":
                r = (1.0 / math.sqrt(fx)) if fx > 0.0 else (float("inf") if fx == 0.0 else float("nan"))
            elif expr.op == "rcp":
                r = (1.0 / fx) if fx != 0.0 else math.copysign(float("inf"), fx)
            elif expr.op == "tanh":
                r = math.tanh(fx)
            elif expr.op == "sin":
                r = math.sin(fx)
            elif expr.op == "cos":
                r = math.cos(fx)
            else:
                raise ValueError(f"Unsupported Unary op {expr.op!r}")
            return coerce_scalar(r, out_dt), out_dt

        if isinstance(expr, Binary):
            l_val, l_dt = self.eval_expr(expr.lhs, env, local_axes, prev_state)
            r_val, r_dt = self.eval_expr(expr.rhs, env, local_axes, prev_state)

            if expr.op in ("lt", "le", "eq"):
                if l_dt.is_floating or r_dt.is_floating:
                    fl, fr = float(l_val), float(r_val)
                    ans = (fl < fr) if expr.op == "lt" else ((fl <= fr) if expr.op == "le" else (fl == fr))
                else:
                    il, ir = int(l_val), int(r_val)
                    ans = (il < ir) if expr.op == "lt" else ((il <= ir) if expr.op == "le" else (il == ir))
                return bool(ans), DType.BOOL

            if expr.op in ("and", "or", "xor"):
                if l_dt == DType.BOOL and r_dt == DType.BOOL:
                    bl, br = bool(l_val), bool(r_val)
                    ans = (bl and br) if expr.op == "and" else ((bl or br) if expr.op == "or" else (bl ^ br))
                    return bool(ans), DType.BOOL
                out_dt = _promote_dtype(l_dt, r_dt)
                il, ir = int(l_val), int(r_val)
                ans_i = (il & ir) if expr.op == "and" else ((il | ir) if expr.op == "or" else (il ^ ir))
                return coerce_scalar(ans_i, out_dt), out_dt

            out_dt = _promote_dtype(l_dt, r_dt)
            if out_dt.is_floating:
                fl = float(coerce_scalar(l_val, out_dt))
                fr = float(coerce_scalar(r_val, out_dt))
                if expr.op == "add":
                    res_f = fl + fr
                elif expr.op == "sub":
                    res_f = fl - fr
                elif expr.op == "mul":
                    res_f = fl * fr
                elif expr.op == "div":
                    if fr == 0.0:
                        res_f = float("nan") if fl == 0.0 else math.copysign(float("inf"), fl * fr)
                    else:
                        res_f = fl / fr
                elif expr.op == "max":
                    res_f = float("nan") if (math.isnan(fl) or math.isnan(fr)) else (fl if fl >= fr else fr)
                elif expr.op == "min":
                    res_f = float("nan") if (math.isnan(fl) or math.isnan(fr)) else (fl if fl <= fr else fr)
                else:
                    raise ValueError(f"Unsupported Binary op {expr.op!r}")
                return coerce_scalar(res_f, out_dt), out_dt
            else:
                il, ir = int(l_val), int(r_val)
                if expr.op == "add":
                    res_i = il + ir
                elif expr.op == "sub":
                    res_i = il - ir
                elif expr.op == "mul":
                    res_i = il * ir
                elif expr.op == "div":
                    if ir == 0:
                        raise ZeroDivisionError("Integer division by zero in Binary('div')")
                    q = abs(il) // abs(ir)
                    res_i = -q if ((il < 0) ^ (ir < 0)) else q
                elif expr.op == "floordiv":
                    if ir == 0:
                        raise ZeroDivisionError("Integer floor division by zero in Binary('floordiv')")
                    res_i = il // ir
                elif expr.op == "mod":
                    if ir == 0:
                        raise ZeroDivisionError("Integer modulo by zero in Binary('mod')")
                    res_i = il % ir
                elif expr.op == "max":
                    res_i = max(il, ir)
                elif expr.op == "min":
                    res_i = min(il, ir)
                else:
                    raise ValueError(f"Unsupported Binary op {expr.op!r}")
                return coerce_scalar(res_i, out_dt), out_dt

        if isinstance(expr, Fold):
            if expr.emit != "final":
                raise ValueError("Inline Fold evaluation requires emit='final'")
            slot_dts = (
                {k: v[0].dtype for k, v in prev_state.items()} if prev_state is not None else None
            )
            acc_dt = self.infer_dtype(expr, slot_dts)
            if expr.init is not None:
                init_v, _ = self.eval_expr(expr.init, env, local_axes, prev_state)
                acc = coerce_scalar(init_v, acc_dt)
            else:
                acc = self._empty_fold_identity(expr.combine, acc_dt)
            for inner_env in self.iter_domain(expr.axes, expr.predicates, env, local_axes):
                step_v, _ = self.eval_expr(expr.expr, inner_env, local_axes, prev_state)
                acc = self._combine_values(expr.combine, acc, step_v, acc_dt)
            return acc, acc_dt

        if isinstance(expr, Scan):
            # Inline rank-0 single-slot final Scan
            versions, active_len = self._execute_scan_instance(expr, env, local_axes)
            slot0 = expr.slots[0]
            return versions[slot0.name][active_len][()], slot0.dtype

        raise TypeError(f"Unsupported Expr {type(expr).__name__}")

    def _execute_scan_instance(
        self,
        scan: Scan,
        outer_env: Mapping[str, int],
        local_axes: Mapping[str, AxisDecl],
    ) -> Tuple[Dict[str, List[Dict[Tuple[int, ...], ScalarVal]]], int]:
        """Execute a Scan at fixed `outer_env`, recording all state versions 0..L."""
        # Version 0: initial state for every slot
        versions: Dict[str, List[Dict[Tuple[int, ...], ScalarVal]]] = {}
        cur_state: Dict[str, Dict[Tuple[int, ...], ScalarVal]] = {}

        for slot in scan.slots:
            slot_local_axes = dict(local_axes)
            for sa in slot.axes:
                slot_local_axes[sa.name] = sa
            slot_ranges = [range(sa.extent) for sa in slot.axes]
            init_map: Dict[Tuple[int, ...], ScalarVal] = {}
            for s_coords in itertools.product(*slot_ranges):
                s_env = dict(outer_env)
                for sa, c in zip(slot.axes, s_coords):
                    s_env[sa.name] = c
                ival, _ = self.eval_expr(slot.initial, s_env, slot_local_axes, None)
                init_map[s_coords] = coerce_scalar(ival, slot.dtype)
            versions[slot.name] = [init_map]
            cur_state[slot.name] = dict(init_map)

        scan_range = list(self._axis_range(scan.axis, outer_env, local_axes))
        all_scan_preds = tuple(self.spec.global_predicates) + scan.predicates

        for t_val in scan_range:
            step_base_env = dict(outer_env)
            step_base_env[scan.axis] = t_val
            if not self._predicates_hold(all_scan_preds, step_base_env):
                # Masked step preserves previous state simultaneously across all slots!
                for slot in scan.slots:
                    preserved = dict(cur_state[slot.name])
                    versions[slot.name].append(preserved)
                    cur_state[slot.name] = preserved
                continue

            # Simultaneous advance: freeze immutable view of previous version t
            frozen_prev = {
                slot.name: (slot, dict(cur_state[slot.name])) for slot in scan.slots
            }
            next_state_all: Dict[str, Dict[Tuple[int, ...], ScalarVal]] = {}
            for slot in scan.slots:
                slot_local_axes = dict(local_axes)
                for sa in slot.axes:
                    slot_local_axes[sa.name] = sa
                slot_ranges = [range(sa.extent) for sa in slot.axes]
                next_map: Dict[Tuple[int, ...], ScalarVal] = {}
                for s_coords in itertools.product(*slot_ranges):
                    s_env = dict(step_base_env)
                    for sa, c in zip(slot.axes, s_coords):
                        s_env[sa.name] = c
                    tval, _ = self.eval_expr(slot.transition, s_env, slot_local_axes, frozen_prev)
                    next_map[s_coords] = coerce_scalar(tval, slot.dtype)
                next_state_all[slot.name] = next_map

            for slot in scan.slots:
                versions[slot.name].append(next_state_all[slot.name])
                cur_state[slot.name] = next_state_all[slot.name]

        return versions, len(scan_range)

    def _eval_let_binding(self, stmt: LetBinding) -> None:
        self.let_bindings[stmt.name] = stmt
        outer_axes = stmt.domain.axes
        outer_shape = tuple(self.axis_map[a].extent for a in outer_axes)

        if isinstance(stmt.expr, Scan):
            scan = stmt.expr
            hist_versions: Dict[Tuple[int, ...], Dict[str, List[Dict[Tuple[int, ...], ScalarVal]]]] = {}
            active_lengths: Dict[Tuple[int, ...], int] = {}
            for o_env in self.iter_domain(outer_axes, stmt.domain.predicates, {}, self.axis_map):
                o_coord = tuple(o_env[a] for a in outer_axes)
                vers, act_len = self._execute_scan_instance(scan, o_env, self.axis_map)
                hist_versions[o_coord] = vers
                active_lengths[o_coord] = act_len

            self.scan_histories[stmt.name] = _ScanHistory(
                outer_axes=outer_axes,
                outer_shape=outer_shape,
                scan_expr=scan,
                active_lengths=active_lengths,
                versions=hist_versions,
            )

            # For single-slot Scan, also materialize Var-addressable _LetValue
            if len(scan.slots) == 1:
                slot0 = scan.slots[0]
                out_dt = stmt.value_dtype or slot0.dtype
                slot_shape = tuple(sa.extent for sa in slot0.axes)
                slot_ax_names = tuple(sa.name for sa in slot0.axes)
                data: Dict[Tuple[int, ...], ScalarVal] = {}
                if scan.emit == "final":
                    val_axes = outer_axes + slot_ax_names
                    val_shape = outer_shape + slot_shape
                    for o_coord, vers in hist_versions.items():
                        fin_map = vers[slot0.name][active_lengths[o_coord]]
                        for s_coord, v in fin_map.items():
                            data[o_coord + s_coord] = coerce_scalar(v, out_dt)
                else:
                    scan_decl = self.axis_map[scan.axis]
                    val_axes = outer_axes + (scan.axis,) + slot_ax_names
                    val_shape = outer_shape + (scan_decl.extent,) + slot_shape
                    for o_env in self.iter_domain(outer_axes, stmt.domain.predicates, {}, self.axis_map):
                        o_coord = tuple(o_env[a] for a in outer_axes)
                        vers = hist_versions[o_coord][slot0.name]
                        s_range = list(self._axis_range(scan.axis, o_env, self.axis_map))
                        for step_i, ax_coord in enumerate(s_range):
                            step_map = vers[step_i + 1]
                            for s_coord, v in step_map.items():
                                data[o_coord + (ax_coord,) + s_coord] = coerce_scalar(v, out_dt)
                self.let_values[stmt.name] = _LetValue(val_axes, val_shape, out_dt, data)
            return

        if isinstance(stmt.expr, Fold) and stmt.expr.emit == "prefix":
            fold = stmt.expr
            if len(fold.axes) != 1:
                raise ValueError("Prefix Fold requires exactly 1 fold axis")
            f_ax = fold.axes[0]
            acc_dt = self.infer_dtype(fold)
            out_dt = stmt.value_dtype or acc_dt
            val_axes = outer_axes + (f_ax,)
            val_shape = outer_shape + (self.axis_map[f_ax].extent,)
            data = {}
            all_fold_preds = tuple(self.spec.global_predicates) + fold.predicates
            for o_env in self.iter_domain(outer_axes, stmt.domain.predicates, {}, self.axis_map):
                o_coord = tuple(o_env[a] for a in outer_axes)
                if fold.init is not None:
                    iv, _ = self.eval_expr(fold.init, o_env, self.axis_map, None)
                    acc = coerce_scalar(iv, acc_dt)
                else:
                    acc = self._empty_fold_identity(fold.combine, acc_dt)
                for f_val in self._axis_range(f_ax, o_env, self.axis_map):
                    step_env = dict(o_env)
                    step_env[f_ax] = f_val
                    if self._predicates_hold(all_fold_preds, step_env):
                        sv, _ = self.eval_expr(fold.expr, step_env, self.axis_map, None)
                        acc = self._combine_values(fold.combine, acc, sv, acc_dt)
                    data[o_coord + (f_val,)] = coerce_scalar(acc, out_dt)
            self.let_values[stmt.name] = _LetValue(val_axes, val_shape, out_dt, data)
            return

        out_dt = stmt.value_dtype or self.infer_dtype(stmt.expr)
        data = {}
        for env in self.iter_domain(outer_axes, stmt.domain.predicates, {}, self.axis_map):
            coord = tuple(env[a] for a in outer_axes)
            val, _ = self.eval_expr(stmt.expr, env, self.axis_map, None)
            data[coord] = coerce_scalar(val, out_dt)
        self.let_values[stmt.name] = _LetValue(outer_axes, outer_shape, out_dt, data)

    def execute_statement(self, stmt: Union[LetBinding, StoreOutput, Update, Collective]) -> None:
        if isinstance(stmt, LetBinding):
            self._eval_let_binding(stmt)
            return

        if isinstance(stmt, StoreOutput):
            storage = self.storages[stmt.tensor]
            for env in self.iter_domain(stmt.domain.axes, stmt.domain.predicates, {}, self.axis_map):
                coords = tuple(self.eval_index(i, env, self.axis_map, None) for i in stmt.indices)
                val, _ = self.eval_expr(stmt.expr, env, self.axis_map, None)
                storage.write(coords, val)
            return

        if isinstance(stmt, Update):
            storage = self.storages[stmt.target]
            tv = self.tensor_views[stmt.target]
            for env in self.iter_domain(stmt.domain.axes, stmt.domain.predicates, {}, self.axis_map):
                coords = tuple(self.eval_index(i, env, self.axis_map, None) for i in stmt.indices)
                val, _ = self.eval_expr(stmt.expr, env, self.axis_map, None)
                old_val, _ = storage.read(coords)
                combine_op = "sum" if stmt.combine == "cas_inc" else stmt.combine
                new_val = self._combine_values(combine_op, old_val, val, tv.dtype)
                storage.write(coords, new_val)
            return

        if isinstance(stmt, Collective):
            # Single-rank semantic execution (world_size == 1 or local transfer)
            in_arr = self.storages[stmt.input_ref].to_numpy()
            out_tv = self.tensor_views[stmt.output_ref]
            if in_arr.size != out_tv.num_elements():
                raise ValueError(
                    f"Single-rank Collective({stmt.op!r}) element count mismatch: "
                    f"{in_arr.size} vs {out_tv.num_elements()}; use evaluate_multi_rank_workload for W>1"
                )
            self.storages[stmt.output_ref].load_from_array(in_arr.reshape(out_tv.shape))
            return

        raise TypeError(f"Unsupported statement {type(stmt).__name__}")

    def collect_outputs(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for tv in self.spec.tensors:
            if tv.role in ("output", "inout"):
                out[tv.name] = self.storages[tv.name].to_numpy()
        return out


def evaluate_workload(
    spec: WorkloadSpec,
    inputs: Mapping[str, np.ndarray],
    *,
    binding: Optional[WorkloadBinding] = None,
) -> Dict[str, np.ndarray]:
    """Execute `spec` on CPU with exact typed reference semantics and return output/inout arrays."""
    spec.validate()
    spec.audit_purity()
    evaluator = _SingleRankEvaluator(spec=spec, inputs=inputs, binding=binding)
    for stmt in spec.body:
        evaluator.execute_statement(stmt)  # type: ignore[arg-type]
    return evaluator.collect_outputs()


def _mesh_coords_from_rank(rank: int, mesh_sizes: Sequence[int]) -> Tuple[int, ...]:
    coords = [0] * len(mesh_sizes)
    rem = rank
    for i in range(len(mesh_sizes) - 1, -1, -1):
        coords[i] = rem % mesh_sizes[i]
        rem //= mesh_sizes[i]
    return tuple(coords)


def evaluate_multi_rank_workload(
    spec: WorkloadSpec,
    per_rank_inputs: Sequence[Mapping[str, np.ndarray]],
    *,
    binding: Optional[WorkloadBinding] = None,
) -> List[Dict[str, np.ndarray]]:
    """Execute `spec` across all `spec.mesh.world_size` logical ranks, including Collectives."""
    spec.validate()
    spec.audit_purity()
    world_size = spec.mesh.world_size
    if len(per_rank_inputs) != world_size:
        raise ValueError(f"Expected {world_size} per-rank input dicts, got {len(per_rank_inputs)}")

    mesh_names = spec.mesh.axis_names
    mesh_sizes = [spec.mesh.axis_size(m) for m in mesh_names]

    # Compute local per-rank tensor shard shapes and local axis extents if sharded
    local_shapes: Dict[str, Tuple[int, ...]] = {}
    for tv in spec.tensors:
        if tv.ownership.sharding:
            lshape = tuple(
                dim // (spec.mesh.axis_size(m_ax) if m_ax is not None else 1)
                for dim, m_ax in zip(tv.shape, tv.ownership.sharding)
            )
            local_shapes[tv.name] = lshape

    evaluators = [
        _SingleRankEvaluator(
            spec=spec,
            inputs=per_rank_inputs[r],
            binding=binding,
            local_shard_shapes=local_shapes,
        )
        for r in range(world_size)
    ]

    for stmt in spec.body:
        if not isinstance(stmt, Collective):
            for ev in evaluators:
                ev.execute_statement(stmt)  # type: ignore[arg-type]
            continue

        # Execute Collective across subgroups along stmt.mesh_axis
        if stmt.op == "host_transfer":
            for ev in evaluators:
                arr = ev.storages[stmt.input_ref].to_numpy()
                ev.storages[stmt.output_ref].load_from_array(
                    arr.reshape(ev.tensor_views[stmt.output_ref].shape)
                )
            continue

        if stmt.mesh_axis is None:
            # 2-rank p2p / rdma_transfer
            if world_size == 1:
                arr0 = evaluators[0].storages[stmt.input_ref].to_numpy()
                evaluators[0].storages[stmt.output_ref].load_from_array(arr0)
            else:
                for r in range(world_size):
                    src = (r - 1) % world_size
                    arr_src = evaluators[src].storages[stmt.input_ref].to_numpy()
                    evaluators[r].storages[stmt.output_ref].load_from_array(arr_src)
            continue

        ax_pos = mesh_names.index(stmt.mesh_axis)
        group_size = mesh_sizes[ax_pos]
        groups: Dict[Tuple[int, ...], List[Tuple[int, int]]] = {}
        for r in range(world_size):
            mc = _mesh_coords_from_rank(r, mesh_sizes)
            key = mc[:ax_pos] + mc[ax_pos + 1 :]
            groups.setdefault(key, []).append((mc[ax_pos], r))

        for grp in groups.values():
            grp.sort(key=lambda pair: pair[0])
            ranks = [r for _, r in grp]
            in_arrays = [evaluators[r].storages[stmt.input_ref].to_numpy() for r in ranks]
            out_shape = evaluators[ranks[0]].tensor_views[stmt.output_ref].shape

            if stmt.op == "allreduce":
                stacked = np.stack(in_arrays, axis=0)
                if stmt.reduction == "sum":
                    red = np.sum(stacked, axis=0)
                elif stmt.reduction == "max":
                    red = np.max(stacked, axis=0)
                elif stmt.reduction == "min":
                    red = np.min(stacked, axis=0)
                else:
                    raise ValueError(f"Unsupported Collective reduction {stmt.reduction!r}")
                for r in ranks:
                    evaluators[r].storages[stmt.output_ref].load_from_array(red.reshape(out_shape))
            elif stmt.op == "broadcast":
                root_arr = in_arrays[0].reshape(out_shape)
                for r in ranks:
                    evaluators[r].storages[stmt.output_ref].load_from_array(root_arr)
            elif stmt.op == "allgather":
                out_tv = spec.tensors[[t.name for t in spec.tensors].index(stmt.output_ref)]
                in_tv = spec.tensors[[t.name for t in spec.tensors].index(stmt.input_ref)]
                gather_dim = 0
                if in_tv.ownership.sharding:
                    for d, m_ax in enumerate(in_tv.ownership.sharding):
                        if m_ax == stmt.mesh_axis:
                            gather_dim = d
                            break
                elif len(out_tv.shape) == len(in_arrays[0].shape):
                    for d in range(len(out_shape)):
                        if out_shape[d] == in_arrays[0].shape[d] * group_size:
                            gather_dim = d
                            break
                gathered = np.concatenate(in_arrays, axis=gather_dim).reshape(out_shape)
                for r in ranks:
                    evaluators[r].storages[stmt.output_ref].load_from_array(gathered)
            elif stmt.op == "reducescatter":
                stacked = np.stack(in_arrays, axis=0)
                if stmt.reduction == "sum":
                    red = np.sum(stacked, axis=0)
                elif stmt.reduction == "max":
                    red = np.max(stacked, axis=0)
                else:
                    red = np.min(stacked, axis=0)
                scatter_dim = 0
                for d in range(len(out_shape)):
                    if red.shape[d] == out_shape[d] * group_size:
                        scatter_dim = d
                        break
                chunks = np.split(red, group_size, axis=scatter_dim)
                for idx_in_g, r in enumerate(ranks):
                    evaluators[r].storages[stmt.output_ref].load_from_array(
                        chunks[idx_in_g].reshape(out_shape)
                    )
            elif stmt.op == "alltoall":
                splits = [np.split(arr, group_size, axis=0) for arr in in_arrays]
                for dst_i, r in enumerate(ranks):
                    recv = np.concatenate([splits[src_i][dst_i] for src_i in range(group_size)], axis=0)
                    evaluators[r].storages[stmt.output_ref].load_from_array(recv.reshape(out_shape))
            else:
                for dst_i, r in enumerate(ranks):
                    src_i = (dst_i - 1) % group_size
                    evaluators[r].storages[stmt.output_ref].load_from_array(
                        in_arrays[src_i].reshape(out_shape)
                    )

    return [ev.collect_outputs() for ev in evaluators]


__all__ = [
    "coerce_scalar",
    "evaluate_workload",
    "evaluate_multi_rank_workload",
]
