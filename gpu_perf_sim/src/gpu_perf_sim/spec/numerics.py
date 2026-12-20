"""Hardware-agnostic numerical precision, accumulation, and consistency contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple, Union

from .dtypes import DType

ConsistencyScope = Literal["workgroup", "device", "system"]
MemoryOrder = Literal["relaxed", "acquire", "release", "acq_rel", "seq_cst"]
RoundingMode = Literal["nearest_even", "toward_zero", "down", "up", "stochastic"]

_CONSISTENCY_SCOPES = frozenset({"workgroup", "device", "system"})
_MEMORY_ORDERS = frozenset({"relaxed", "acquire", "release", "acq_rel", "seq_cst"})
_ROUNDING_MODES = frozenset({"nearest_even", "toward_zero", "down", "up", "stochastic"})

_DEFAULT_ALLOWED_MUL_DTYPES: Tuple[DType, ...] = (
    DType.FP8_E4M3,
    DType.FP8_E5M2,
    DType.FP16,
    DType.BF16,
    DType.FP32,
    DType.FP64,
    DType.INT8,
    DType.UINT8,
    DType.INT16,
    DType.UINT16,
    DType.INT32,
    DType.UINT32,
    DType.INT64,
    DType.UINT64,
)


@dataclass(frozen=True)
class ArithmeticPolicy:
    """Permitted multiplication precisions and elementary math approximations."""

    allowed_mul_dtypes: Tuple[DType, ...]
    allow_tf32: bool = False
    allow_fast_math: bool = False
    rounding_mode: RoundingMode = "nearest_even"

    def __post_init__(self) -> None:
        if not isinstance(self.allowed_mul_dtypes, tuple) or not self.allowed_mul_dtypes:
            raise ValueError("ArithmeticPolicy.allowed_mul_dtypes must be a non-empty tuple of DType")
        if any(not isinstance(dt, DType) for dt in self.allowed_mul_dtypes):
            raise TypeError("ArithmeticPolicy.allowed_mul_dtypes elements must be DType")
        if not isinstance(self.allow_tf32, bool):
            raise TypeError("ArithmeticPolicy.allow_tf32 must be bool")
        if not isinstance(self.allow_fast_math, bool):
            raise TypeError("ArithmeticPolicy.allow_fast_math must be bool")
        if self.rounding_mode not in _ROUNDING_MODES:
            raise ValueError(f"Unsupported ArithmeticPolicy.rounding_mode {self.rounding_mode!r}")


@dataclass(frozen=True)
class AccumulationPolicy:
    """Accumulation width, reduction reassociation, and determinism constraints."""

    accum_dtype: DType = DType.FP32
    allow_reassociation: bool = True
    allow_split_reduction: bool = True
    allow_online_rescaling: bool = True
    require_deterministic_reduction: bool = False
    require_bitwise_determinism: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.accum_dtype, DType):
            raise TypeError(
                f"AccumulationPolicy.accum_dtype must be DType, got {type(self.accum_dtype).__name__}"
            )
        for attr in (
            "allow_reassociation",
            "allow_split_reduction",
            "allow_online_rescaling",
            "require_deterministic_reduction",
            "require_bitwise_determinism",
        ):
            if not isinstance(getattr(self, attr), bool):
                raise TypeError(f"AccumulationPolicy.{attr} must be bool")


@dataclass(frozen=True)
class ConsistencyPolicy:
    """Memory visibility scope and ordering requirements for updates and atomics."""

    scope: ConsistencyScope = "device"
    memory_order: MemoryOrder = "relaxed"
    external_polling_visibility: bool = False

    def __post_init__(self) -> None:
        if self.scope not in _CONSISTENCY_SCOPES:
            raise ValueError(f"Invalid ConsistencyPolicy.scope {self.scope!r}")
        if self.memory_order not in _MEMORY_ORDERS:
            raise ValueError(f"Invalid ConsistencyPolicy.memory_order {self.memory_order!r}")
        if not isinstance(self.external_polling_visibility, bool):
            raise TypeError("ConsistencyPolicy.external_polling_visibility must be bool")


@dataclass(frozen=True)
class NumericalContract:
    """Complete hardware-agnostic numerical, accumulation, and consistency contract."""

    accum_dtype: DType = DType.FP32
    allowed_mul_dtypes: Tuple[DType, ...] = _DEFAULT_ALLOWED_MUL_DTYPES
    allow_reassociation: bool = True
    allow_split_reduction: bool = True
    allow_online_rescaling: bool = True
    require_deterministic_reduction: bool = False
    require_bitwise_determinism: bool = False
    allow_tf32: bool = False
    allow_fast_math: bool = False
    rounding_mode: RoundingMode = "nearest_even"
    consistency: ConsistencyPolicy = field(default_factory=ConsistencyPolicy)
    max_abs_error: Optional[float] = None
    max_rel_error: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.accum_dtype, DType):
            raise TypeError(
                f"NumericalContract.accum_dtype must be DType, got {type(self.accum_dtype).__name__}"
            )
        if not isinstance(self.allowed_mul_dtypes, tuple) or not self.allowed_mul_dtypes:
            raise ValueError("NumericalContract.allowed_mul_dtypes must be a non-empty tuple of DType")
        if any(not isinstance(dt, DType) for dt in self.allowed_mul_dtypes):
            raise TypeError("NumericalContract.allowed_mul_dtypes elements must be DType")
        for attr in (
            "allow_reassociation",
            "allow_split_reduction",
            "allow_online_rescaling",
            "require_deterministic_reduction",
            "require_bitwise_determinism",
            "allow_tf32",
            "allow_fast_math",
        ):
            if not isinstance(getattr(self, attr), bool):
                raise TypeError(f"NumericalContract.{attr} must be bool")
        if self.rounding_mode not in _ROUNDING_MODES:
            raise ValueError(f"Unsupported NumericalContract.rounding_mode {self.rounding_mode!r}")
        if not isinstance(self.consistency, ConsistencyPolicy):
            raise TypeError("NumericalContract.consistency must be ConsistencyPolicy")
        if self.max_abs_error is not None and self.max_abs_error < 0.0:
            raise ValueError(f"max_abs_error must be non-negative, got {self.max_abs_error}")
        if self.max_rel_error is not None and self.max_rel_error < 0.0:
            raise ValueError(f"max_rel_error must be non-negative, got {self.max_rel_error}")

    @property
    def arithmetic(self) -> ArithmeticPolicy:
        """Structured view of arithmetic precision and rounding policy."""
        return ArithmeticPolicy(
            allowed_mul_dtypes=self.allowed_mul_dtypes,
            allow_tf32=self.allow_tf32,
            allow_fast_math=self.allow_fast_math,
            rounding_mode=self.rounding_mode,
        )

    @property
    def accumulation(self) -> AccumulationPolicy:
        """Structured view of accumulation and reduction determinism policy."""
        return AccumulationPolicy(
            accum_dtype=self.accum_dtype,
            allow_reassociation=self.allow_reassociation,
            allow_split_reduction=self.allow_split_reduction,
            allow_online_rescaling=self.allow_online_rescaling,
            require_deterministic_reduction=self.require_deterministic_reduction,
            require_bitwise_determinism=self.require_bitwise_determinism,
        )

    @classmethod
    def standard(
        cls,
        mul_dtype: Union[DType, Tuple[DType, ...]] = DType.FP16,
        acc_dtype: DType = DType.FP32,
        *,
        allow_tf32: bool = False,
        allow_fast_math: bool = False,
        rounding_mode: RoundingMode = "nearest_even",
        allow_reassociation: bool = True,
        allow_split_reduction: bool = True,
        allow_online_rescaling: bool = True,
        require_deterministic_reduction: bool = False,
        require_bitwise_determinism: bool = False,
        scope: ConsistencyScope = "device",
        memory_order: MemoryOrder = "relaxed",
        external_polling_visibility: bool = False,
        max_abs_error: Optional[float] = None,
        max_rel_error: Optional[float] = None,
    ) -> NumericalContract:
        """Construct a NumericalContract from primary multiplication and accumulation dtypes."""
        mul_dtypes = (mul_dtype,) if isinstance(mul_dtype, DType) else mul_dtype
        return cls(
            accum_dtype=acc_dtype,
            allowed_mul_dtypes=mul_dtypes,
            allow_reassociation=allow_reassociation,
            allow_split_reduction=allow_split_reduction,
            allow_online_rescaling=allow_online_rescaling,
            require_deterministic_reduction=require_deterministic_reduction,
            require_bitwise_determinism=require_bitwise_determinism,
            allow_tf32=allow_tf32,
            allow_fast_math=allow_fast_math,
            rounding_mode=rounding_mode,
            consistency=ConsistencyPolicy(
                scope=scope,
                memory_order=memory_order,
                external_polling_visibility=external_polling_visibility,
            ),
            max_abs_error=max_abs_error,
            max_rel_error=max_rel_error,
        )


__all__ = [
    "ConsistencyScope",
    "MemoryOrder",
    "RoundingMode",
    "ArithmeticPolicy",
    "AccumulationPolicy",
    "ConsistencyPolicy",
    "NumericalContract",
]
