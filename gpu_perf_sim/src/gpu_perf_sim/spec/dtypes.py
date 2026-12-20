"""Scalar data types and canonical integer-bit storage encodings."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Literal, NamedTuple, Optional

BitOrder = Literal["lsb_first", "msb_first"]
_BIT_ORDERS = frozenset({"lsb_first", "msb_first"})


class _DTypeSpec(NamedTuple):
    bits: int
    is_floating: bool
    is_integer: bool
    is_signed: bool
    exponent_bits: int
    mantissa_bits: int


class DType(str, Enum):
    """Supported scalar data types with exact integer bit-width metadata."""

    INT4 = "int4"
    UINT4 = "uint4"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"
    INT8 = "int8"
    UINT8 = "uint8"
    INT16 = "int16"
    UINT16 = "uint16"
    FP16 = "fp16"
    BF16 = "bf16"
    TF32 = "tf32"
    FP32 = "fp32"
    INT32 = "int32"
    UINT32 = "uint32"
    FP64 = "fp64"
    INT64 = "int64"
    UINT64 = "uint64"
    BOOL = "bool"

    @property
    def bits(self) -> int:
        """Return exact logical width in integer bits."""
        return _DTYPE_TABLE[self].bits

    @property
    def is_floating(self) -> bool:
        """Return True for floating-point formats."""
        return _DTYPE_TABLE[self].is_floating

    @property
    def is_integer(self) -> bool:
        """Return True for signed or unsigned integer formats (excluding BOOL)."""
        return _DTYPE_TABLE[self].is_integer

    @property
    def is_signed(self) -> bool:
        """Return True for signed integer or floating-point formats."""
        return _DTYPE_TABLE[self].is_signed

    @property
    def is_sub_byte(self) -> bool:
        """Return True if the type occupies fewer than 8 bits per element."""
        return _DTYPE_TABLE[self].bits < 8

    @property
    def mantissa_bits(self) -> int:
        """Return explicit significand bit count (0 for non-floating types)."""
        return _DTYPE_TABLE[self].mantissa_bits

    @property
    def exponent_bits(self) -> int:
        """Return exponent bit count (0 for non-floating types)."""
        return _DTYPE_TABLE[self].exponent_bits

    @property
    def int_min(self) -> int:
        """Return minimum representable value for integer or boolean types."""
        if self == DType.BOOL:
            return 0
        if not self.is_integer:
            raise ValueError(f"int_min is undefined for floating DType {self.value!r}")
        if self.is_signed:
            return -(1 << (self.bits - 1))
        return 0

    @property
    def int_max(self) -> int:
        """Return maximum representable value for integer or boolean types."""
        if self == DType.BOOL:
            return 1
        if not self.is_integer:
            raise ValueError(f"int_max is undefined for floating DType {self.value!r}")
        if self.is_signed:
            return (1 << (self.bits - 1)) - 1
        return (1 << self.bits) - 1


_DTYPE_TABLE: Dict[DType, _DTypeSpec] = {
    DType.INT4: _DTypeSpec(bits=4, is_floating=False, is_integer=True, is_signed=True, exponent_bits=0, mantissa_bits=0),
    DType.UINT4: _DTypeSpec(bits=4, is_floating=False, is_integer=True, is_signed=False, exponent_bits=0, mantissa_bits=0),
    DType.FP8_E4M3: _DTypeSpec(bits=8, is_floating=True, is_integer=False, is_signed=True, exponent_bits=4, mantissa_bits=3),
    DType.FP8_E5M2: _DTypeSpec(bits=8, is_floating=True, is_integer=False, is_signed=True, exponent_bits=5, mantissa_bits=2),
    DType.INT8: _DTypeSpec(bits=8, is_floating=False, is_integer=True, is_signed=True, exponent_bits=0, mantissa_bits=0),
    DType.UINT8: _DTypeSpec(bits=8, is_floating=False, is_integer=True, is_signed=False, exponent_bits=0, mantissa_bits=0),
    DType.INT16: _DTypeSpec(bits=16, is_floating=False, is_integer=True, is_signed=True, exponent_bits=0, mantissa_bits=0),
    DType.UINT16: _DTypeSpec(bits=16, is_floating=False, is_integer=True, is_signed=False, exponent_bits=0, mantissa_bits=0),
    DType.FP16: _DTypeSpec(bits=16, is_floating=True, is_integer=False, is_signed=True, exponent_bits=5, mantissa_bits=10),
    DType.BF16: _DTypeSpec(bits=16, is_floating=True, is_integer=False, is_signed=True, exponent_bits=8, mantissa_bits=7),
    DType.TF32: _DTypeSpec(bits=32, is_floating=True, is_integer=False, is_signed=True, exponent_bits=8, mantissa_bits=10),
    DType.FP32: _DTypeSpec(bits=32, is_floating=True, is_integer=False, is_signed=True, exponent_bits=8, mantissa_bits=23),
    DType.INT32: _DTypeSpec(bits=32, is_floating=False, is_integer=True, is_signed=True, exponent_bits=0, mantissa_bits=0),
    DType.UINT32: _DTypeSpec(bits=32, is_floating=False, is_integer=True, is_signed=False, exponent_bits=0, mantissa_bits=0),
    DType.FP64: _DTypeSpec(bits=64, is_floating=True, is_integer=False, is_signed=True, exponent_bits=11, mantissa_bits=52),
    DType.INT64: _DTypeSpec(bits=64, is_floating=False, is_integer=True, is_signed=True, exponent_bits=0, mantissa_bits=0),
    DType.UINT64: _DTypeSpec(bits=64, is_floating=False, is_integer=True, is_signed=False, exponent_bits=0, mantissa_bits=0),
    DType.BOOL: _DTypeSpec(bits=8, is_floating=False, is_integer=False, is_signed=False, exponent_bits=0, mantissa_bits=0),
}


def _check_strict_int(val: object, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{label} must be an int (not bool), got {val!r}")
    return val


@dataclass(frozen=True)
class BitEncoding:
    """Canonical integer-bit encoding mapping packed storage words to logical elements."""

    storage_dtype: DType
    logical_dtype: DType
    bits_per_element: Optional[int] = None
    signed: Optional[bool] = None
    elements_per_word: Optional[int] = None
    bit_order: BitOrder = "lsb_first"
    word_alignment_bits: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.storage_dtype, DType):
            raise TypeError(f"storage_dtype must be DType, got {type(self.storage_dtype).__name__}")
        if not isinstance(self.logical_dtype, DType):
            raise TypeError(f"logical_dtype must be DType, got {type(self.logical_dtype).__name__}")

        bpe = (
            self.logical_dtype.bits
            if self.bits_per_element is None
            else _check_strict_int(self.bits_per_element, "BitEncoding.bits_per_element")
        )
        if bpe <= 0:
            raise ValueError(f"BitEncoding.bits_per_element must be positive, got {bpe}")
        if bpe > self.storage_dtype.bits:
            raise ValueError(
                f"BitEncoding.bits_per_element ({bpe}) exceeds storage_dtype width ({self.storage_dtype.bits})"
            )

        sgn = self.logical_dtype.is_signed if self.signed is None else self.signed
        if not isinstance(sgn, bool):
            raise TypeError(f"BitEncoding.signed must be bool, got {type(sgn).__name__}")

        epw = (
            self.storage_dtype.bits // bpe
            if self.elements_per_word is None
            else _check_strict_int(self.elements_per_word, "BitEncoding.elements_per_word")
        )
        if epw <= 0:
            raise ValueError(f"BitEncoding.elements_per_word must be positive, got {epw}")
        if bpe * epw > self.storage_dtype.bits:
            raise ValueError(
                f"BitEncoding payload ({epw} * {bpe} = {epw * bpe} bits) exceeds "
                f"storage_dtype width ({self.storage_dtype.bits} bits)"
            )

        if self.bit_order not in _BIT_ORDERS:
            raise ValueError(f"Unsupported BitEncoding.bit_order {self.bit_order!r}")

        wab = (
            self.storage_dtype.bits
            if self.word_alignment_bits is None
            else _check_strict_int(self.word_alignment_bits, "BitEncoding.word_alignment_bits")
        )
        if wab <= 0:
            raise ValueError(f"BitEncoding.word_alignment_bits must be positive, got {wab}")

        object.__setattr__(self, "bits_per_element", bpe)
        object.__setattr__(self, "signed", sgn)
        object.__setattr__(self, "elements_per_word", epw)
        object.__setattr__(self, "word_alignment_bits", wab)

    @property
    def word_bits(self) -> int:
        """Return storage word width in exact integer bits."""
        return self.storage_dtype.bits

    @property
    def is_packed(self) -> bool:
        """Return True when multiple logical elements occupy a single storage word."""
        assert self.elements_per_word is not None
        return self.elements_per_word > 1

    def element_bit_offset(self, slot_in_word: int) -> int:
        """Return bit offset within a storage word for element index `slot_in_word`."""
        idx = _check_strict_int(slot_in_word, "slot_in_word")
        assert self.elements_per_word is not None
        assert self.bits_per_element is not None
        if not (0 <= idx < self.elements_per_word):
            raise IndexError(
                f"slot_in_word {idx} out of range [0, {self.elements_per_word})"
            )
        if self.bit_order == "lsb_first":
            return idx * self.bits_per_element
        return self.storage_dtype.bits - (idx + 1) * self.bits_per_element


__all__ = ["BitOrder", "DType", "BitEncoding"]
