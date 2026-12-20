"""Hardware-agnostic operator semantic specifications and public prediction contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

DTYPE_BITS: Dict[str, int] = {
    "bool": 8,
    "int4": 4,
    "uint4": 4,
    "nf4": 4,
    "int8": 8,
    "uint8": 8,
    "fp8": 8,
    "fp8_e4m3": 8,
    "fp8_e5m2": 8,
    "int16": 16,
    "uint16": 16,
    "fp16": 16,
    "bf16": 16,
    "tf32": 32,
    "int32": 32,
    "uint32": 32,
    "fp32": 32,
    "int64": 64,
    "uint64": 64,
    "fp64": 64,
    "b128": 128,
}

SUPPORTED_TIMING_MODES: Tuple[str, ...] = (
    "pure_kernel",
    "stream_amortized",
    "graph_replay",
    "standalone_event",
)

SUPPORTED_EVIDENCE_STATUSES: Tuple[str, ...] = (
    "witnessed",
    "validated",
    "interpolated",
    "extrapolated",
    "unsupported",
)

SUPPORTED_WITNESS_STATUSES: Tuple[str, ...] = (
    "witnessed",
    "unwitnessed",
    "unwitnessed_headroom",
    "disputed",
    "not_applicable",
)

SUPPORTED_CERTIFICATE_STATUSES: Tuple[str, ...] = (
    "certified",
    "partial",
    "unavailable",
)


def dtype_bitwidth(dtype: str) -> int:
    """Return bit width for a canonical dtype string."""
    key = dtype.strip().lower()
    if key not in DTYPE_BITS:
        raise ValueError(f"Unsupported dtype {dtype!r}; supported={sorted(DTYPE_BITS)}")
    return DTYPE_BITS[key]


def _validate_nonneg_finite_opt(val: Optional[float], field_name: str) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{field_name} must be numeric or None, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0, got {val!r}")
    return fval


def _validate_nonneg_int_opt(val: Optional[int], field_name: str) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{field_name} must be int or None, got {type(val).__name__}")
    if val < 0:
        raise ValueError(f"{field_name} must be >= 0, got {val!r}")
    return val


def _validate_unit_fraction_opt(val: Optional[float], field_name: str) -> Optional[float]:
    norm = _validate_nonneg_finite_opt(val, field_name)
    if norm is not None and norm > 1.0:
        raise ValueError(f"{field_name} must be in [0.0, 1.0], got {val!r}")
    return norm


def _validate_warm_bytes_map(raw: Mapping[str, int], field_name: str) -> Dict[str, int]:
    if not isinstance(raw, Mapping):
        raise TypeError(f"{field_name} must be a mapping of str -> nonnegative int")
    out: Dict[str, int] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"{field_name} keys must be non-empty strings, got {k!r}")
        checked = _validate_nonneg_int_opt(v, f"{field_name}[{k!r}]")
        if checked is None:
            raise TypeError(f"{field_name}[{k!r}] must be a nonnegative int, got None")
        out[k] = checked
    return out


def _validate_device_id(val: Any, field_name: str) -> Any:
    if isinstance(val, bool):
        raise TypeError(f"{field_name} must be a non-empty str or nonnegative int, got bool")
    if isinstance(val, int):
        if val < 0:
            raise ValueError(f"{field_name} int must be >= 0, got {val!r}")
        return val
    if isinstance(val, str) and val:
        return val
    raise ValueError(f"{field_name} must be a non-empty str or nonnegative int, got {val!r}")


def _contiguous_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    running = 1
    for idx in range(len(shape) - 1, -1, -1):
        strides[idx] = running
        running *= max(shape[idx], 1)
    return tuple(strides)


@dataclass(frozen=True)
class TensorSpec:
    """Logical tensor shape, layout, stride, and state-role contract."""

    name: str
    shape: Tuple[int, ...]
    dtype: str
    strides: Optional[Tuple[int, ...]] = None
    layout: str = "contiguous"
    alignment_bytes: int = 128
    is_input: bool = True
    is_output: bool = False
    is_persistent_state: bool = False

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("TensorSpec.name must be a non-empty string")
        norm_shape = tuple(int(d) for d in self.shape)
        if any(d < 0 for d in norm_shape):
            raise ValueError(f"TensorSpec.shape dimensions must be >= 0, got {norm_shape}")
        object.__setattr__(self, "shape", norm_shape)

        norm_dtype = self.dtype.strip().lower()
        _ = dtype_bitwidth(norm_dtype)
        object.__setattr__(self, "dtype", norm_dtype)

        if self.strides is not None:
            norm_strides = tuple(int(s) for s in self.strides)
            if len(norm_strides) != len(norm_shape):
                raise ValueError(
                    f"TensorSpec.strides length {len(norm_strides)} must match shape rank {len(norm_shape)}"
                )
            if any(s < 0 for s in norm_strides):
                raise ValueError(f"TensorSpec.strides must be >= 0, got {norm_strides}")
            object.__setattr__(self, "strides", norm_strides)

        if not self.layout or not isinstance(self.layout, str):
            raise ValueError("TensorSpec.layout must be a non-empty string")
        if isinstance(self.alignment_bytes, bool) or not isinstance(self.alignment_bytes, int) or self.alignment_bytes <= 0:
            raise ValueError(f"TensorSpec.alignment_bytes must be a positive int, got {self.alignment_bytes!r}")
        for bname in ("is_input", "is_output", "is_persistent_state"):
            if not isinstance(getattr(self, bname), bool):
                raise TypeError(f"TensorSpec.{bname} must be bool")

    @property
    def element_bits(self) -> int:
        return dtype_bitwidth(self.dtype)

    @property
    def element_bytes(self) -> float:
        return self.element_bits / 8.0

    @property
    def num_elements(self) -> int:
        prod = 1
        for dim in self.shape:
            prod *= dim
        return prod

    @property
    def logical_bytes(self) -> int:
        return (self.num_elements * self.element_bits + 7) // 8

    @property
    def effective_strides(self) -> Tuple[int, ...]:
        if self.strides is not None:
            return self.strides
        return _contiguous_strides(self.shape)

    @property
    def address_span_bytes(self) -> int:
        if self.num_elements == 0:
            return 0
        if not self.shape:
            return (self.element_bits + 7) // 8
        eff = self.effective_strides
        max_offset = sum((dim - 1) * st for dim, st in zip(self.shape, eff) if dim > 1)
        return ((max_offset + 1) * self.element_bits + 7) // 8

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "strides": list(self.strides) if self.strides is not None else None,
            "layout": self.layout,
            "alignment_bytes": self.alignment_bytes,
            "is_input": self.is_input,
            "is_output": self.is_output,
            "is_persistent_state": self.is_persistent_state,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TensorSpec":
        strides_raw = data.get("strides")
        return cls(
            name=str(data["name"]),
            shape=tuple(int(x) for x in data["shape"]),
            dtype=str(data["dtype"]),
            strides=tuple(int(x) for x in strides_raw) if strides_raw is not None else None,
            layout=str(data.get("layout", "contiguous")),
            alignment_bytes=int(data.get("alignment_bytes", 128)),
            is_input=bool(data.get("is_input", True)),
            is_output=bool(data.get("is_output", False)),
            is_persistent_state=bool(data.get("is_persistent_state", False)),
        )


@dataclass(frozen=True)
class NumericalContract:
    """Precision, accumulation, and reduction determinism requirements."""

    compute_dtype: str
    accum_dtype: str
    output_dtype: str
    allow_tf32: bool = False
    require_deterministic_reduction: bool = False

    def __post_init__(self) -> None:
        for fname in ("compute_dtype", "accum_dtype", "output_dtype"):
            norm = getattr(self, fname).strip().lower()
            _ = dtype_bitwidth(norm)
            object.__setattr__(self, fname, norm)
        if not isinstance(self.allow_tf32, bool):
            raise TypeError("NumericalContract.allow_tf32 must be bool")
        if not isinstance(self.require_deterministic_reduction, bool):
            raise TypeError("NumericalContract.require_deterministic_reduction must be bool")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "compute_dtype": self.compute_dtype,
            "accum_dtype": self.accum_dtype,
            "output_dtype": self.output_dtype,
            "allow_tf32": self.allow_tf32,
            "require_deterministic_reduction": self.require_deterministic_reduction,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NumericalContract":
        return cls(
            compute_dtype=str(data["compute_dtype"]),
            accum_dtype=str(data["accum_dtype"]),
            output_dtype=str(data["output_dtype"]),
            allow_tf32=bool(data.get("allow_tf32", False)),
            require_deterministic_reduction=bool(data.get("require_deterministic_reduction", False)),
        )


@dataclass(frozen=True)
class ExecutionContext:
    """Invocation timing boundary, cache protocol, L2 warm-input state, and workspace constraints."""

    context_id: str
    timing_mode: str = "stream_amortized"
    cache_protocol: str = "rotate_all"
    workspace_limit_bytes: Optional[int] = None
    batch_amortize_hint: Optional[int] = None
    input_l2_warm_bytes: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.context_id or not isinstance(self.context_id, str):
            raise ValueError("ExecutionContext.context_id must be a non-empty string")
        if self.timing_mode not in SUPPORTED_TIMING_MODES:
            raise ValueError(
                f"ExecutionContext.timing_mode must be in {SUPPORTED_TIMING_MODES}, got {self.timing_mode!r}"
            )
        if not self.cache_protocol or not isinstance(self.cache_protocol, str):
            raise ValueError("ExecutionContext.cache_protocol must be a non-empty string")
        _validate_nonneg_int_opt(self.workspace_limit_bytes, "workspace_limit_bytes")
        if self.batch_amortize_hint is not None:
            if isinstance(self.batch_amortize_hint, bool) or not isinstance(self.batch_amortize_hint, int):
                raise TypeError("batch_amortize_hint must be int or None")
            if self.batch_amortize_hint < 1:
                raise ValueError(f"batch_amortize_hint must be >= 1, got {self.batch_amortize_hint!r}")
        norm_warm = _validate_warm_bytes_map(self.input_l2_warm_bytes, "input_l2_warm_bytes")
        object.__setattr__(self, "input_l2_warm_bytes", norm_warm)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "context_id": self.context_id,
            "timing_mode": self.timing_mode,
            "cache_protocol": self.cache_protocol,
            "workspace_limit_bytes": self.workspace_limit_bytes,
            "batch_amortize_hint": self.batch_amortize_hint,
            "input_l2_warm_bytes": dict(self.input_l2_warm_bytes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExecutionContext":
        ws = data.get("workspace_limit_bytes")
        bh = data.get("batch_amortize_hint")
        warm_raw = data.get("input_l2_warm_bytes")
        return cls(
            context_id=str(data["context_id"]),
            timing_mode=str(data.get("timing_mode", "stream_amortized")),
            cache_protocol=str(data.get("cache_protocol", "rotate_all")),
            workspace_limit_bytes=int(ws) if ws is not None else None,
            batch_amortize_hint=int(bh) if bh is not None else None,
            input_l2_warm_bytes=(
                {str(k): int(v) for k, v in warm_raw.items()}
                if isinstance(warm_raw, Mapping)
                else {}
            ),
        )


@dataclass(frozen=True)
class OperatorSpec:
    """Semantic operator invocation specification independent of target hardware."""

    operator_id: str
    family: str = "generic"
    tensors: Tuple[TensorSpec, ...] = ()
    params: Dict[str, Any] = field(default_factory=dict)
    numerical_contract: NumericalContract = field(
        default_factory=lambda: NumericalContract("fp32", "fp32", "fp32")
    )
    compulsory_flops: Optional[int] = None
    compulsory_read_bytes: Optional[int] = None
    compulsory_write_bytes: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.operator_id or not isinstance(self.operator_id, str):
            raise ValueError("OperatorSpec.operator_id must be a non-empty string")
        if not self.family or not isinstance(self.family, str):
            raise ValueError("OperatorSpec.family must be a non-empty string")
        norm_tensors = tuple(self.tensors)
        if not norm_tensors or not all(isinstance(t, TensorSpec) for t in norm_tensors):
            raise ValueError("OperatorSpec.tensors must be a non-empty sequence of TensorSpec")
        names = [t.name for t in norm_tensors]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate tensor names in OperatorSpec.tensors: {names}")
        object.__setattr__(self, "tensors", norm_tensors)

        if not isinstance(self.params, Mapping):
            raise TypeError("OperatorSpec.params must be a mapping")
        object.__setattr__(self, "params", dict(self.params))

        if not isinstance(self.numerical_contract, NumericalContract):
            raise TypeError("OperatorSpec.numerical_contract must be a NumericalContract")

        _validate_nonneg_int_opt(self.compulsory_flops, "compulsory_flops")
        _validate_nonneg_int_opt(self.compulsory_read_bytes, "compulsory_read_bytes")
        _validate_nonneg_int_opt(self.compulsory_write_bytes, "compulsory_write_bytes")

    @property
    def inputs(self) -> Tuple[TensorSpec, ...]:
        return tuple(t for t in self.tensors if t.is_input)

    @property
    def outputs(self) -> Tuple[TensorSpec, ...]:
        return tuple(t for t in self.tensors if t.is_output)

    @property
    def persistent_states(self) -> Tuple[TensorSpec, ...]:
        return tuple(t for t in self.tensors if t.is_persistent_state)

    @property
    def tensor_map(self) -> Dict[str, TensorSpec]:
        return {t.name: t for t in self.tensors}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operator_id": self.operator_id,
            "family": self.family,
            "tensors": [t.to_dict() for t in self.tensors],
            "params": dict(self.params),
            "numerical_contract": self.numerical_contract.to_dict(),
            "compulsory_flops": self.compulsory_flops,
            "compulsory_read_bytes": self.compulsory_read_bytes,
            "compulsory_write_bytes": self.compulsory_write_bytes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OperatorSpec":
        cf = data.get("compulsory_flops")
        cr = data.get("compulsory_read_bytes")
        cw = data.get("compulsory_write_bytes")
        return cls(
            operator_id=str(data["operator_id"]),
            family=str(data.get("family", "generic")),
            tensors=tuple(TensorSpec.from_dict(t) for t in data["tensors"]),
            params=dict(data.get("params", {})),
            numerical_contract=NumericalContract.from_dict(data["numerical_contract"]),
            compulsory_flops=int(cf) if cf is not None else None,
            compulsory_read_bytes=int(cr) if cr is not None else None,
            compulsory_write_bytes=int(cw) if cw is not None else None,
        )


@dataclass(frozen=True)
class TensorRequirement:
    """Input tensor preconditions assumed by a selected execution plan."""

    tensor_name: str
    required_layout: str = "contiguous"
    min_alignment_bytes: int = 16
    expected_cache_state: str = "cold"
    sharding: Optional[Tuple[Optional[str], ...]] = None

    def __post_init__(self) -> None:
        if not self.tensor_name:
            raise ValueError("TensorRequirement.tensor_name must be non-empty")
        if self.min_alignment_bytes <= 0:
            raise ValueError("TensorRequirement.min_alignment_bytes must be > 0")
        if self.sharding is not None:
            object.__setattr__(self, "sharding", tuple(self.sharding))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tensor_name": self.tensor_name,
            "required_layout": self.required_layout,
            "min_alignment_bytes": self.min_alignment_bytes,
            "expected_cache_state": self.expected_cache_state,
            "sharding": list(self.sharding) if self.sharding is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TensorRequirement":
        sh = data.get("sharding")
        return cls(
            tensor_name=str(data["tensor_name"]),
            required_layout=str(data.get("required_layout", "contiguous")),
            min_alignment_bytes=int(data.get("min_alignment_bytes", 16)),
            expected_cache_state=str(data.get("expected_cache_state", "cold")),
            sharding=tuple(sh) if sh is not None else None,
        )


@dataclass(frozen=True)
class TensorGuarantee:
    """Output tensor postconditions established by a selected execution plan."""

    tensor_name: str
    produced_layout: str = "contiguous"
    alignment_bytes: int = 16
    ready_phase_id: Optional[str] = None
    sharding: Optional[Tuple[Optional[str], ...]] = None

    def __post_init__(self) -> None:
        if not self.tensor_name:
            raise ValueError("TensorGuarantee.tensor_name must be non-empty")
        if self.alignment_bytes <= 0:
            raise ValueError("TensorGuarantee.alignment_bytes must be > 0")
        if self.sharding is not None:
            object.__setattr__(self, "sharding", tuple(self.sharding))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tensor_name": self.tensor_name,
            "produced_layout": self.produced_layout,
            "alignment_bytes": self.alignment_bytes,
            "ready_phase_id": self.ready_phase_id,
            "sharding": list(self.sharding) if self.sharding is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TensorGuarantee":
        sh = data.get("sharding")
        return cls(
            tensor_name=str(data["tensor_name"]),
            produced_layout=str(data.get("produced_layout", "contiguous")),
            alignment_bytes=int(data.get("alignment_bytes", 16)),
            ready_phase_id=data.get("ready_phase_id"),
            sharding=tuple(sh) if sh is not None else None,
        )


@dataclass(frozen=True)
class ResourceSummary:
    """Serializable summary of operator resource consumption and overlapping component demands."""

    compute_time_us: Optional[float] = None
    memory_time_us: Optional[float] = None
    communication_time_us: Optional[float] = None
    dependency_time_us: Optional[float] = None
    hbm_read_bytes: int = 0
    hbm_write_bytes: int = 0
    l2_service_bytes: int = 0
    shared_service_bytes: int = 0
    communication_bytes: int = 0
    workspace_bytes: int = 0
    kernel_launches: int = 0
    peak_active_blocks_per_cu: Optional[int] = None
    peak_active_waves_per_cu: Optional[int] = None
    limiting_resources: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for fname in ("compute_time_us", "memory_time_us", "communication_time_us", "dependency_time_us"):
            norm = _validate_nonneg_finite_opt(getattr(self, fname), fname)
            object.__setattr__(self, fname, norm)
        for iname in (
            "hbm_read_bytes",
            "hbm_write_bytes",
            "l2_service_bytes",
            "shared_service_bytes",
            "communication_bytes",
            "workspace_bytes",
            "kernel_launches",
        ):
            _validate_nonneg_int_opt(getattr(self, iname), iname)
        _validate_nonneg_int_opt(self.peak_active_blocks_per_cu, "peak_active_blocks_per_cu")
        _validate_nonneg_int_opt(self.peak_active_waves_per_cu, "peak_active_waves_per_cu")
        object.__setattr__(self, "limiting_resources", tuple(str(x) for x in self.limiting_resources))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "compute_time_us": self.compute_time_us,
            "memory_time_us": self.memory_time_us,
            "communication_time_us": self.communication_time_us,
            "dependency_time_us": self.dependency_time_us,
            "hbm_read_bytes": self.hbm_read_bytes,
            "hbm_write_bytes": self.hbm_write_bytes,
            "l2_service_bytes": self.l2_service_bytes,
            "shared_service_bytes": self.shared_service_bytes,
            "communication_bytes": self.communication_bytes,
            "workspace_bytes": self.workspace_bytes,
            "kernel_launches": self.kernel_launches,
            "peak_active_blocks_per_cu": self.peak_active_blocks_per_cu,
            "peak_active_waves_per_cu": self.peak_active_waves_per_cu,
            "limiting_resources": list(self.limiting_resources),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ResourceSummary":
        pab = data.get("peak_active_blocks_per_cu")
        paw = data.get("peak_active_waves_per_cu")
        return cls(
            compute_time_us=data.get("compute_time_us"),
            memory_time_us=data.get("memory_time_us"),
            communication_time_us=data.get("communication_time_us"),
            dependency_time_us=data.get("dependency_time_us"),
            hbm_read_bytes=int(data.get("hbm_read_bytes", 0)),
            hbm_write_bytes=int(data.get("hbm_write_bytes", 0)),
            l2_service_bytes=int(data.get("l2_service_bytes", 0)),
            shared_service_bytes=int(data.get("shared_service_bytes", 0)),
            communication_bytes=int(data.get("communication_bytes", 0)),
            workspace_bytes=int(data.get("workspace_bytes", 0)),
            kernel_launches=int(data.get("kernel_launches", 0)),
            peak_active_blocks_per_cu=int(pab) if pab is not None else None,
            peak_active_waves_per_cu=int(paw) if paw is not None else None,
            limiting_resources=tuple(data.get("limiting_resources", ())),
        )


@dataclass(frozen=True)
class BoundTerm:
    """Individual lower-bound or empirical-reference term with explicit provenance."""

    term_id: str
    resource: str
    value_us: float
    is_strict_certified: bool
    numerator_work: float = 0.0
    numerator_unit: str = ""
    capacity_rate: Optional[float] = None
    capacity_unit: str = ""
    evidence_ids: Tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.term_id:
            raise ValueError("BoundTerm.term_id must be non-empty")
        if not self.resource:
            raise ValueError("BoundTerm.resource must be non-empty")
        norm_val = _validate_nonneg_finite_opt(self.value_us, "value_us")
        assert norm_val is not None
        object.__setattr__(self, "value_us", norm_val)
        if not isinstance(self.is_strict_certified, bool):
            raise TypeError("BoundTerm.is_strict_certified must be bool")
        norm_work = _validate_nonneg_finite_opt(self.numerator_work, "numerator_work")
        assert norm_work is not None
        object.__setattr__(self, "numerator_work", norm_work)
        norm_cap = _validate_nonneg_finite_opt(self.capacity_rate, "capacity_rate")
        object.__setattr__(self, "capacity_rate", norm_cap)
        object.__setattr__(self, "evidence_ids", tuple(str(x) for x in self.evidence_ids))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "term_id": self.term_id,
            "resource": self.resource,
            "value_us": self.value_us,
            "is_strict_certified": self.is_strict_certified,
            "numerator_work": self.numerator_work,
            "numerator_unit": self.numerator_unit,
            "capacity_rate": self.capacity_rate,
            "capacity_unit": self.capacity_unit,
            "evidence_ids": list(self.evidence_ids),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BoundTerm":
        return cls(
            term_id=str(data["term_id"]),
            resource=str(data["resource"]),
            value_us=float(data["value_us"]),
            is_strict_certified=bool(data["is_strict_certified"]),
            numerator_work=float(data.get("numerator_work", 0.0)),
            numerator_unit=str(data.get("numerator_unit", "")),
            capacity_rate=data.get("capacity_rate"),
            capacity_unit=str(data.get("capacity_unit", "")),
            evidence_ids=tuple(data.get("evidence_ids", ())),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class BoundCertificate:
    """Separated strict mathematical lower-bound certificate and empirical reference."""

    strict_bound_us: Optional[float]
    empirical_ref_us: Optional[float] = None
    dominant_strict_term_id: Optional[str] = None
    dominant_empirical_term_id: Optional[str] = None
    terms: Tuple[BoundTerm, ...] = ()
    certificate_status: str = "certified"
    assumptions: Tuple[str, ...] = ()
    evidence_ids: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "strict_bound_us",
            _validate_nonneg_finite_opt(self.strict_bound_us, "strict_bound_us"),
        )
        object.__setattr__(
            self,
            "empirical_ref_us",
            _validate_nonneg_finite_opt(self.empirical_ref_us, "empirical_ref_us"),
        )
        norm_terms = tuple(self.terms)
        if not all(isinstance(t, BoundTerm) for t in norm_terms):
            raise TypeError("BoundCertificate.terms must contain BoundTerm instances")
        object.__setattr__(self, "terms", norm_terms)
        if self.certificate_status not in SUPPORTED_CERTIFICATE_STATUSES:
            raise ValueError(
                f"BoundCertificate.certificate_status must be in {SUPPORTED_CERTIFICATE_STATUSES}, "
                f"got {self.certificate_status!r}"
            )
        object.__setattr__(self, "assumptions", tuple(str(x) for x in self.assumptions))
        object.__setattr__(self, "evidence_ids", tuple(str(x) for x in self.evidence_ids))

    @property
    def L_bound_strict_us(self) -> Optional[float]:
        """Compatibility alias for `strict_bound_us`."""
        return self.strict_bound_us

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strict_bound_us": self.strict_bound_us,
            "empirical_ref_us": self.empirical_ref_us,
            "dominant_strict_term_id": self.dominant_strict_term_id,
            "dominant_empirical_term_id": self.dominant_empirical_term_id,
            "terms": [t.to_dict() for t in self.terms],
            "certificate_status": self.certificate_status,
            "assumptions": list(self.assumptions),
            "evidence_ids": list(self.evidence_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BoundCertificate":
        return cls(
            strict_bound_us=data.get("strict_bound_us"),
            empirical_ref_us=data.get("empirical_ref_us"),
            dominant_strict_term_id=data.get("dominant_strict_term_id"),
            dominant_empirical_term_id=data.get("dominant_empirical_term_id"),
            terms=tuple(BoundTerm.from_dict(t) for t in data.get("terms", ())),
            certificate_status=str(data.get("certificate_status", "certified")),
            assumptions=tuple(data.get("assumptions", ())),
            evidence_ids=tuple(data.get("evidence_ids", ())),
        )


@dataclass(frozen=True)
class PlanSummary:
    """Compact summary of an evaluated candidate execution plan."""

    plan_id: str
    strategy_family: str
    predicted_total_us: float
    device_body_us: Optional[float] = None
    boundary_overhead_us: Optional[float] = None
    kernel_launches: int = 1
    workspace_bytes: int = 0
    dominant_bottleneck: str = "unknown"
    evidence_status: str = "validated"
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.plan_id:
            raise ValueError("PlanSummary.plan_id must be non-empty")
        if not self.strategy_family:
            raise ValueError("PlanSummary.strategy_family must be non-empty")
        tot = _validate_nonneg_finite_opt(self.predicted_total_us, "predicted_total_us")
        assert tot is not None
        object.__setattr__(self, "predicted_total_us", tot)
        object.__setattr__(
            self,
            "device_body_us",
            _validate_nonneg_finite_opt(self.device_body_us, "device_body_us"),
        )
        object.__setattr__(
            self,
            "boundary_overhead_us",
            _validate_nonneg_finite_opt(self.boundary_overhead_us, "boundary_overhead_us"),
        )
        if isinstance(self.kernel_launches, bool) or not isinstance(self.kernel_launches, int) or self.kernel_launches < 1:
            raise ValueError(f"PlanSummary.kernel_launches must be >= 1, got {self.kernel_launches!r}")
        _validate_nonneg_int_opt(self.workspace_bytes, "workspace_bytes")
        if self.evidence_status not in SUPPORTED_EVIDENCE_STATUSES:
            raise ValueError(
                f"PlanSummary.evidence_status must be in {SUPPORTED_EVIDENCE_STATUSES}, got {self.evidence_status!r}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "strategy_family": self.strategy_family,
            "predicted_total_us": self.predicted_total_us,
            "device_body_us": self.device_body_us,
            "boundary_overhead_us": self.boundary_overhead_us,
            "kernel_launches": self.kernel_launches,
            "workspace_bytes": self.workspace_bytes,
            "dominant_bottleneck": self.dominant_bottleneck,
            "evidence_status": self.evidence_status,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlanSummary":
        return cls(
            plan_id=str(data["plan_id"]),
            strategy_family=str(data["strategy_family"]),
            predicted_total_us=float(data["predicted_total_us"]),
            device_body_us=data.get("device_body_us"),
            boundary_overhead_us=data.get("boundary_overhead_us"),
            kernel_launches=int(data.get("kernel_launches", 1)),
            workspace_bytes=int(data.get("workspace_bytes", 0)),
            dominant_bottleneck=str(data.get("dominant_bottleneck", "unknown")),
            evidence_status=str(data.get("evidence_status", "validated")),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class TimingBoundaries:
    """Four-boundary Stage-2 timing decomposition across execution invocation regimes."""

    T_kernel_pure_us: Optional[float]
    T_stream_chained_us: Optional[float]
    T_graph_replay_us: Optional[float]
    T_standalone_event_us: Optional[float]
    graph_coverage: str = "unmeasured_graph_replay"
    graph_segments: Optional[Any] = None
    evidence_ids: Tuple[str, ...] = ()
    limitations: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for fname in (
            "T_kernel_pure_us",
            "T_stream_chained_us",
            "T_graph_replay_us",
            "T_standalone_event_us",
        ):
            object.__setattr__(self, fname, _validate_nonneg_finite_opt(getattr(self, fname), fname))

        if (
            self.T_kernel_pure_us is not None
            and self.T_stream_chained_us is not None
            and self.T_kernel_pure_us > self.T_stream_chained_us + 1e-6
        ):
            raise ValueError(
                f"T_kernel_pure_us ({self.T_kernel_pure_us}) cannot exceed T_stream_chained_us ({self.T_stream_chained_us})"
            )
        if (
            self.T_stream_chained_us is not None
            and self.T_standalone_event_us is not None
            and self.T_stream_chained_us > self.T_standalone_event_us + 1e-6
        ):
            raise ValueError(
                f"T_stream_chained_us ({self.T_stream_chained_us}) cannot exceed "
                f"T_standalone_event_us ({self.T_standalone_event_us})"
            )
        if (
            self.T_kernel_pure_us is not None
            and self.T_graph_replay_us is not None
            and self.T_kernel_pure_us > self.T_graph_replay_us + 1e-6
        ):
            raise ValueError(
                f"T_kernel_pure_us ({self.T_kernel_pure_us}) cannot exceed T_graph_replay_us ({self.T_graph_replay_us})"
            )

        if not self.graph_coverage or not isinstance(self.graph_coverage, str):
            raise ValueError("TimingBoundaries.graph_coverage must be a non-empty string")

        if self.graph_segments is not None:
            if isinstance(self.graph_segments, bool):
                raise TypeError("TimingBoundaries.graph_segments cannot be bool")
            if isinstance(self.graph_segments, int):
                if self.graph_segments < 0:
                    raise ValueError(f"TimingBoundaries.graph_segments must be >= 0, got {self.graph_segments!r}")
            elif isinstance(self.graph_segments, Sequence) and not isinstance(self.graph_segments, (str, bytes)):
                object.__setattr__(self, "graph_segments", tuple(self.graph_segments))
            else:
                raise TypeError(
                    "TimingBoundaries.graph_segments must be None, nonnegative int, or a sequence of segment records"
                )

        object.__setattr__(self, "evidence_ids", tuple(str(x) for x in self.evidence_ids))
        object.__setattr__(self, "limitations", tuple(str(x) for x in self.limitations))

    def to_dict(self) -> Dict[str, Any]:
        segs_payload: Any = self.graph_segments
        if isinstance(self.graph_segments, tuple):
            segs_payload = [
                s.to_dict() if hasattr(s, "to_dict") else s
                for s in self.graph_segments
            ]
        return {
            "T_kernel_pure_us": self.T_kernel_pure_us,
            "T_stream_chained_us": self.T_stream_chained_us,
            "T_graph_replay_us": self.T_graph_replay_us,
            "T_standalone_event_us": self.T_standalone_event_us,
            "graph_coverage": self.graph_coverage,
            "graph_segments": segs_payload,
            "evidence_ids": list(self.evidence_ids),
            "limitations": list(self.limitations),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TimingBoundaries":
        segs_raw = data.get("graph_segments")
        segs_norm: Any = None
        if isinstance(segs_raw, int) and not isinstance(segs_raw, bool):
            segs_norm = int(segs_raw)
        elif isinstance(segs_raw, Sequence) and not isinstance(segs_raw, (str, bytes)):
            segs_norm = tuple(segs_raw)
        return cls(
            T_kernel_pure_us=data.get("T_kernel_pure_us"),
            T_stream_chained_us=data.get("T_stream_chained_us"),
            T_graph_replay_us=data.get("T_graph_replay_us"),
            T_standalone_event_us=data.get("T_standalone_event_us"),
            graph_coverage=str(data.get("graph_coverage", "unmeasured_graph_replay")),
            graph_segments=segs_norm,
            evidence_ids=tuple(data.get("evidence_ids", ())),
            limitations=tuple(data.get("limitations", ())),
        )


@dataclass(frozen=True)
class CommOccupancy:
    """Fractional communication engine occupancy (`0.0` for known absence, `None` for unknown)."""

    copy_engine_frac: Optional[float] = 0.0
    compute_comm_cu_frac: Optional[float] = 0.0
    nic_egress_frac: Optional[float] = 0.0
    nic_ingress_frac: Optional[float] = 0.0

    def __post_init__(self) -> None:
        for fname in (
            "copy_engine_frac",
            "compute_comm_cu_frac",
            "nic_egress_frac",
            "nic_ingress_frac",
        ):
            object.__setattr__(self, fname, _validate_unit_fraction_opt(getattr(self, fname), fname))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "copy_engine_frac": self.copy_engine_frac,
            "compute_comm_cu_frac": self.compute_comm_cu_frac,
            "nic_egress_frac": self.nic_egress_frac,
            "nic_ingress_frac": self.nic_ingress_frac,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CommOccupancy":
        return cls(
            copy_engine_frac=data["copy_engine_frac"] if "copy_engine_frac" in data else 0.0,
            compute_comm_cu_frac=data["compute_comm_cu_frac"] if "compute_comm_cu_frac" in data else 0.0,
            nic_egress_frac=data["nic_egress_frac"] if "nic_egress_frac" in data else 0.0,
            nic_ingress_frac=data["nic_ingress_frac"] if "nic_ingress_frac" in data else 0.0,
        )


@dataclass(frozen=True)
class PhaseResourceVector:
    """Time-windowed per-phase resource demand vector for Stage-2 multi-stream/distributed composition."""

    kernel_id: str
    phase_id: str
    device_id: Any
    start_us: float
    duration_us: float
    occupied_cus: int
    active_cu_fraction: float
    resident_slot_fraction: float
    hbm_read_bytes: int
    hbm_write_bytes: int
    hbm_read_bw_GBps: float
    hbm_write_bw_GBps: float
    hbm_bw_fraction: Optional[float]
    comm_engine_occupancy: CommOccupancy = field(default_factory=CommOccupancy)
    resource_domain_ids: Tuple[str, ...] = ()
    repetition_count: int = 1

    def __post_init__(self) -> None:
        if not self.kernel_id or not isinstance(self.kernel_id, str):
            raise ValueError("PhaseResourceVector.kernel_id must be a non-empty string")
        if not self.phase_id or not isinstance(self.phase_id, str):
            raise ValueError("PhaseResourceVector.phase_id must be a non-empty string")
        object.__setattr__(self, "device_id", _validate_device_id(self.device_id, "device_id"))

        st = _validate_nonneg_finite_opt(self.start_us, "start_us")
        dur = _validate_nonneg_finite_opt(self.duration_us, "duration_us")
        assert st is not None and dur is not None
        object.__setattr__(self, "start_us", st)
        object.__setattr__(self, "duration_us", dur)

        occ_cus = _validate_nonneg_int_opt(self.occupied_cus, "occupied_cus")
        if occ_cus is None:
            raise TypeError("occupied_cus must be a nonnegative int")

        act_frac = _validate_unit_fraction_opt(self.active_cu_fraction, "active_cu_fraction")
        slot_frac = _validate_unit_fraction_opt(self.resident_slot_fraction, "resident_slot_fraction")
        if act_frac is None or slot_frac is None:
            raise TypeError("active_cu_fraction and resident_slot_fraction must be finite floats in [0.0, 1.0]")
        object.__setattr__(self, "active_cu_fraction", act_frac)
        object.__setattr__(self, "resident_slot_fraction", slot_frac)

        for bname in ("hbm_read_bytes", "hbm_write_bytes"):
            if _validate_nonneg_int_opt(getattr(self, bname), bname) is None:
                raise TypeError(f"{bname} must be a nonnegative int")

        for rname in ("hbm_read_bw_GBps", "hbm_write_bw_GBps"):
            rv = _validate_nonneg_finite_opt(getattr(self, rname), rname)
            if rv is None:
                raise TypeError(f"{rname} must be a finite float >= 0")
            object.__setattr__(self, rname, rv)

        object.__setattr__(
            self,
            "hbm_bw_fraction",
            _validate_nonneg_finite_opt(self.hbm_bw_fraction, "hbm_bw_fraction"),
        )

        if not isinstance(self.comm_engine_occupancy, CommOccupancy):
            raise TypeError("PhaseResourceVector.comm_engine_occupancy must be a CommOccupancy")
        object.__setattr__(self, "resource_domain_ids", tuple(str(x) for x in self.resource_domain_ids))

        if isinstance(self.repetition_count, bool) or not isinstance(self.repetition_count, int) or self.repetition_count < 1:
            raise ValueError(f"PhaseResourceVector.repetition_count must be an int >= 1, got {self.repetition_count!r}")

    @property
    def end_us(self) -> float:
        return self.start_us + self.duration_us

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kernel_id": self.kernel_id,
            "phase_id": self.phase_id,
            "device_id": self.device_id,
            "start_us": self.start_us,
            "duration_us": self.duration_us,
            "occupied_cus": self.occupied_cus,
            "active_cu_fraction": self.active_cu_fraction,
            "resident_slot_fraction": self.resident_slot_fraction,
            "hbm_read_bytes": self.hbm_read_bytes,
            "hbm_write_bytes": self.hbm_write_bytes,
            "hbm_read_bw_GBps": self.hbm_read_bw_GBps,
            "hbm_write_bw_GBps": self.hbm_write_bw_GBps,
            "hbm_bw_fraction": self.hbm_bw_fraction,
            "comm_engine_occupancy": self.comm_engine_occupancy.to_dict(),
            "resource_domain_ids": list(self.resource_domain_ids),
            "repetition_count": self.repetition_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PhaseResourceVector":
        comm_raw = data.get("comm_engine_occupancy")
        return cls(
            kernel_id=str(data["kernel_id"]),
            phase_id=str(data["phase_id"]),
            device_id=data["device_id"],
            start_us=float(data["start_us"]),
            duration_us=float(data["duration_us"]),
            occupied_cus=int(data["occupied_cus"]),
            active_cu_fraction=float(data["active_cu_fraction"]),
            resident_slot_fraction=float(data["resident_slot_fraction"]),
            hbm_read_bytes=int(data["hbm_read_bytes"]),
            hbm_write_bytes=int(data["hbm_write_bytes"]),
            hbm_read_bw_GBps=float(data["hbm_read_bw_GBps"]),
            hbm_write_bw_GBps=float(data["hbm_write_bw_GBps"]),
            hbm_bw_fraction=(
                float(data["hbm_bw_fraction"]) if data.get("hbm_bw_fraction") is not None else None
            ),
            comm_engine_occupancy=(
                CommOccupancy.from_dict(comm_raw) if isinstance(comm_raw, Mapping) else CommOccupancy()
            ),
            resource_domain_ids=tuple(data.get("resource_domain_ids", ())),
            repetition_count=int(data.get("repetition_count", 1)),
        )


@dataclass(frozen=True)
class L2ResidentRegion:
    """Surviving L2 cache footprint record for a specific tensor allocation version and cache domain."""

    allocation_id: str
    version: Any
    cache_domain_id: str
    region_desc: Any
    resident_bytes: int
    survival_status: str

    def __post_init__(self) -> None:
        if not self.allocation_id or not isinstance(self.allocation_id, str):
            raise ValueError("L2ResidentRegion.allocation_id must be a non-empty string")
        if isinstance(self.version, bool):
            raise TypeError("L2ResidentRegion.version must be nonnegative int or non-empty str, got bool")
        if isinstance(self.version, int):
            if self.version < 0:
                raise ValueError(f"L2ResidentRegion.version int must be >= 0, got {self.version!r}")
        elif not (isinstance(self.version, str) and self.version):
            raise ValueError(f"L2ResidentRegion.version must be nonnegative int or non-empty str, got {self.version!r}")

        if not self.cache_domain_id or not isinstance(self.cache_domain_id, str):
            raise ValueError("L2ResidentRegion.cache_domain_id must be a non-empty string")
        if isinstance(self.region_desc, Mapping):
            object.__setattr__(self, "region_desc", dict(self.region_desc))
        elif not (isinstance(self.region_desc, str) and self.region_desc):
            raise ValueError("L2ResidentRegion.region_desc must be a non-empty str or mapping")

        if _validate_nonneg_int_opt(self.resident_bytes, "resident_bytes") is None:
            raise TypeError("L2ResidentRegion.resident_bytes must be a nonnegative int")
        if not self.survival_status or not isinstance(self.survival_status, str):
            raise ValueError("L2ResidentRegion.survival_status must be a non-empty string")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allocation_id": self.allocation_id,
            "version": self.version,
            "cache_domain_id": self.cache_domain_id,
            "region_desc": dict(self.region_desc) if isinstance(self.region_desc, Mapping) else self.region_desc,
            "resident_bytes": self.resident_bytes,
            "survival_status": self.survival_status,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "L2ResidentRegion":
        return cls(
            allocation_id=str(data["allocation_id"]),
            version=data["version"],
            cache_domain_id=str(data["cache_domain_id"]),
            region_desc=data["region_desc"],
            resident_bytes=int(data["resident_bytes"]),
            survival_status=str(data["survival_status"]),
        )


def _validate_warm_bytes_or_scalar(val: Any, field_name: str) -> Any:
    if isinstance(val, Mapping):
        return _validate_warm_bytes_map(val, field_name)
    checked = _validate_nonneg_int_opt(val, field_name)
    if checked is None:
        raise TypeError(f"{field_name} must be a nonnegative int or mapping of str -> nonnegative int")
    return checked


@dataclass(frozen=True)
class L2CacheInterface:
    """Inter-operator L2 cache state transfer interface for Stage-2 graph composition."""

    input_l2_warm_bytes_applied: Any
    l2_eviction_bytes: int
    output_l2_warm_bytes: Any
    surviving_regions: Tuple[L2ResidentRegion, ...] = ()
    cumulative_replacement_bytes: Optional[int] = None
    dirty_writeback_bytes: Optional[int] = None
    coverage_status: str = "inferred"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "input_l2_warm_bytes_applied",
            _validate_warm_bytes_or_scalar(self.input_l2_warm_bytes_applied, "input_l2_warm_bytes_applied"),
        )
        if _validate_nonneg_int_opt(self.l2_eviction_bytes, "l2_eviction_bytes") is None:
            raise TypeError("L2CacheInterface.l2_eviction_bytes must be a nonnegative int")
        object.__setattr__(
            self,
            "output_l2_warm_bytes",
            _validate_warm_bytes_or_scalar(self.output_l2_warm_bytes, "output_l2_warm_bytes"),
        )

        norm_regions = tuple(self.surviving_regions)
        if not all(isinstance(r, L2ResidentRegion) for r in norm_regions):
            raise TypeError("L2CacheInterface.surviving_regions must contain L2ResidentRegion instances")
        object.__setattr__(self, "surviving_regions", norm_regions)

        _validate_nonneg_int_opt(self.cumulative_replacement_bytes, "cumulative_replacement_bytes")
        _validate_nonneg_int_opt(self.dirty_writeback_bytes, "dirty_writeback_bytes")
        if not self.coverage_status or not isinstance(self.coverage_status, str):
            raise ValueError("L2CacheInterface.coverage_status must be a non-empty string")

    @property
    def total_input_l2_warm_bytes_applied(self) -> int:
        if isinstance(self.input_l2_warm_bytes_applied, Mapping):
            return sum(self.input_l2_warm_bytes_applied.values())
        return int(self.input_l2_warm_bytes_applied)

    @property
    def total_output_l2_warm_bytes(self) -> int:
        if isinstance(self.output_l2_warm_bytes, Mapping):
            return sum(self.output_l2_warm_bytes.values())
        return int(self.output_l2_warm_bytes)

    def to_dict(self) -> Dict[str, Any]:
        in_payload = (
            dict(self.input_l2_warm_bytes_applied)
            if isinstance(self.input_l2_warm_bytes_applied, Mapping)
            else self.input_l2_warm_bytes_applied
        )
        out_payload = (
            dict(self.output_l2_warm_bytes)
            if isinstance(self.output_l2_warm_bytes, Mapping)
            else self.output_l2_warm_bytes
        )
        return {
            "input_l2_warm_bytes_applied": in_payload,
            "l2_eviction_bytes": self.l2_eviction_bytes,
            "output_l2_warm_bytes": out_payload,
            "surviving_regions": [r.to_dict() for r in self.surviving_regions],
            "cumulative_replacement_bytes": self.cumulative_replacement_bytes,
            "dirty_writeback_bytes": self.dirty_writeback_bytes,
            "coverage_status": self.coverage_status,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "L2CacheInterface":
        in_raw = data["input_l2_warm_bytes_applied"]
        out_raw = data["output_l2_warm_bytes"]
        cr = data.get("cumulative_replacement_bytes")
        dw = data.get("dirty_writeback_bytes")
        return cls(
            input_l2_warm_bytes_applied=(
                {str(k): int(v) for k, v in in_raw.items()}
                if isinstance(in_raw, Mapping)
                else int(in_raw)
            ),
            l2_eviction_bytes=int(data["l2_eviction_bytes"]),
            output_l2_warm_bytes=(
                {str(k): int(v) for k, v in out_raw.items()}
                if isinstance(out_raw, Mapping)
                else int(out_raw)
            ),
            surviving_regions=tuple(L2ResidentRegion.from_dict(r) for r in data.get("surviving_regions", ())),
            cumulative_replacement_bytes=int(cr) if cr is not None else None,
            dirty_writeback_bytes=int(dw) if dw is not None else None,
            coverage_status=str(data.get("coverage_status", "inferred")),
        )


@dataclass(frozen=True)
class TemporaryAllocation:
    """Lifetime-bounded temporary workspace allocation for Stage-2 memory pool planning."""

    allocation_id: str
    device_id: Any
    aligned_bytes: int
    storage_region: str
    acquire_event: Any
    release_event: Any

    def __post_init__(self) -> None:
        if not self.allocation_id or not isinstance(self.allocation_id, str):
            raise ValueError("TemporaryAllocation.allocation_id must be a non-empty string")
        object.__setattr__(self, "device_id", _validate_device_id(self.device_id, "device_id"))
        if _validate_nonneg_int_opt(self.aligned_bytes, "aligned_bytes") is None:
            raise TypeError("TemporaryAllocation.aligned_bytes must be a nonnegative int")
        if not self.storage_region or not isinstance(self.storage_region, str):
            raise ValueError("TemporaryAllocation.storage_region must be a non-empty string")

        for ev_name in ("acquire_event", "release_event"):
            ev = getattr(self, ev_name)
            if isinstance(ev, bool):
                raise TypeError(f"TemporaryAllocation.{ev_name} cannot be bool")
            if isinstance(ev, int):
                if ev < 0:
                    raise ValueError(f"TemporaryAllocation.{ev_name} int must be >= 0, got {ev!r}")
            elif not (isinstance(ev, str) and ev):
                raise ValueError(f"TemporaryAllocation.{ev_name} must be a non-empty str or nonnegative int")

        if isinstance(self.acquire_event, int) and isinstance(self.release_event, int):
            if self.acquire_event > self.release_event:
                raise ValueError(
                    f"TemporaryAllocation.acquire_event ({self.acquire_event}) cannot exceed "
                    f"release_event ({self.release_event})"
                )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allocation_id": self.allocation_id,
            "device_id": self.device_id,
            "aligned_bytes": self.aligned_bytes,
            "storage_region": self.storage_region,
            "acquire_event": self.acquire_event,
            "release_event": self.release_event,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TemporaryAllocation":
        return cls(
            allocation_id=str(data["allocation_id"]),
            device_id=data["device_id"],
            aligned_bytes=int(data["aligned_bytes"]),
            storage_region=str(data["storage_region"]),
            acquire_event=data["acquire_event"],
            release_event=data["release_event"],
        )


def _normalize_per_device_workspace(raw: Any) -> Tuple[Any, ...]:
    if isinstance(raw, Mapping):
        items = []
        for dev_k, b_val in raw.items():
            dev_norm = _validate_device_id(dev_k, "per_device_peak_workspace_bytes.key")
            b_norm = _validate_nonneg_int_opt(b_val, f"per_device_peak_workspace_bytes[{dev_k!r}]")
            if b_norm is None:
                raise TypeError("per_device_peak_workspace_bytes values must be nonnegative ints")
            items.append((dev_norm, b_norm))
        return tuple(items)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        out = []
        for idx, elem in enumerate(raw):
            if isinstance(elem, (tuple, list)) and len(elem) == 2:
                dev_norm = _validate_device_id(elem[0], f"per_device_peak_workspace_bytes[{idx}][0]")
                b_norm = _validate_nonneg_int_opt(elem[1], f"per_device_peak_workspace_bytes[{idx}][1]")
                if b_norm is None:
                    raise TypeError("per_device_peak_workspace_bytes pair value must be nonnegative int")
                out.append((dev_norm, b_norm))
            else:
                b_norm = _validate_nonneg_int_opt(elem, f"per_device_peak_workspace_bytes[{idx}]")
                if b_norm is None:
                    raise TypeError(
                        "per_device_peak_workspace_bytes entries must be (device_id, bytes) pairs or nonnegative ints"
                    )
                out.append(b_norm)
        return tuple(out)
    raise TypeError("per_device_peak_workspace_bytes must be a sequence or mapping")


@dataclass(frozen=True)
class CompositionRecord:
    """Four-field Stage-2 composition contract: timing boundaries, phase vectors, L2 state, and workspace."""

    timing: TimingBoundaries
    phases: Tuple[PhaseResourceVector, ...]
    l2: L2CacheInterface
    peak_workspace_bytes: int
    per_device_peak_workspace_bytes: Tuple[Any, ...] = ()
    temporary_allocations: Tuple[TemporaryAllocation, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.timing, TimingBoundaries):
            raise TypeError("CompositionRecord.timing must be a TimingBoundaries")
        norm_phases = tuple(self.phases)
        if not all(isinstance(p, PhaseResourceVector) for p in norm_phases):
            raise TypeError("CompositionRecord.phases must contain PhaseResourceVector instances")
        object.__setattr__(self, "phases", norm_phases)
        if not isinstance(self.l2, L2CacheInterface):
            raise TypeError("CompositionRecord.l2 must be an L2CacheInterface")
        if _validate_nonneg_int_opt(self.peak_workspace_bytes, "peak_workspace_bytes") is None:
            raise TypeError("CompositionRecord.peak_workspace_bytes must be a nonnegative int")
        object.__setattr__(
            self,
            "per_device_peak_workspace_bytes",
            _normalize_per_device_workspace(self.per_device_peak_workspace_bytes),
        )
        norm_allocs = tuple(self.temporary_allocations)
        if not all(isinstance(a, TemporaryAllocation) for a in norm_allocs):
            raise TypeError("CompositionRecord.temporary_allocations must contain TemporaryAllocation instances")
        object.__setattr__(self, "temporary_allocations", norm_allocs)

    def to_dict(self) -> Dict[str, Any]:
        per_dev_payload = [
            list(item) if isinstance(item, tuple) else item
            for item in self.per_device_peak_workspace_bytes
        ]
        return {
            "timing": self.timing.to_dict(),
            "phases": [p.to_dict() for p in self.phases],
            "l2": self.l2.to_dict(),
            "peak_workspace_bytes": self.peak_workspace_bytes,
            "per_device_peak_workspace_bytes": per_dev_payload,
            "temporary_allocations": [a.to_dict() for a in self.temporary_allocations],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CompositionRecord":
        raw_per_dev = data.get("per_device_peak_workspace_bytes", ())
        norm_per_dev: Any = raw_per_dev
        if isinstance(raw_per_dev, Sequence) and not isinstance(raw_per_dev, (str, bytes)):
            parsed_items = []
            for item in raw_per_dev:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    parsed_items.append((item[0], int(item[1])))
                else:
                    parsed_items.append(int(item))
            norm_per_dev = tuple(parsed_items)
        return cls(
            timing=TimingBoundaries.from_dict(data["timing"]),
            phases=tuple(PhaseResourceVector.from_dict(p) for p in data.get("phases", ())),
            l2=L2CacheInterface.from_dict(data["l2"]),
            peak_workspace_bytes=int(data["peak_workspace_bytes"]),
            per_device_peak_workspace_bytes=norm_per_dev,
            temporary_allocations=tuple(
                TemporaryAllocation.from_dict(a) for a in data.get("temporary_allocations", ())
            ),
        )


@dataclass(frozen=True)
class EvaluatedProgramPlan:
    """Evaluated candidate execution plan paired with profile/context digests and Stage-2 composition contract."""

    plan: Any
    profile_digest: str
    context_digest: str
    composition: CompositionRecord

    def __post_init__(self) -> None:
        if self.plan is None:
            raise ValueError("EvaluatedProgramPlan.plan must not be None")
        if not self.profile_digest or not isinstance(self.profile_digest, str):
            raise ValueError("EvaluatedProgramPlan.profile_digest must be a non-empty string")
        if not self.context_digest or not isinstance(self.context_digest, str):
            raise ValueError("EvaluatedProgramPlan.context_digest must be a non-empty string")
        if not isinstance(self.composition, CompositionRecord):
            raise TypeError("EvaluatedProgramPlan.composition must be a CompositionRecord")

    def to_dict(self) -> Dict[str, Any]:
        plan_payload = self.plan.to_dict() if hasattr(self.plan, "to_dict") else self.plan
        return {
            "plan": plan_payload,
            "profile_digest": self.profile_digest,
            "context_digest": self.context_digest,
            "composition": self.composition.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvaluatedProgramPlan":
        raw_plan = data["plan"]
        parsed_plan: Any = raw_plan
        if isinstance(raw_plan, Mapping) and "plan_id" in raw_plan and "kernels" in raw_plan:
            from gpu_perf_sim.op_sim.plans import ProgramPlan

            parsed_plan = ProgramPlan.from_dict(raw_plan)
        return cls(
            plan=parsed_plan,
            profile_digest=str(data["profile_digest"]),
            context_digest=str(data["context_digest"]),
            composition=CompositionRecord.from_dict(data["composition"]),
        )


@dataclass(frozen=True)
class OperatorResult:
    """Public Stage-1/Stage-2 operator prediction, lower-bound, and constructive strategy record."""

    operator_id: str
    hardware_profile_id: str
    context_id: str
    schema_version: str = "1.0"
    timing_mode: str = "stream_amortized"

    # Primary scientific outputs
    L_bound_strict_us: Optional[float] = None
    L_ref_empirical_us: Optional[float] = None
    T_hw_attainable_us: Optional[float] = None
    prediction_interval_us: Optional[Tuple[float, float]] = None
    occupancy_sensitivity_interval_us: Optional[Tuple[float, float]] = None

    # Timing decomposition
    device_body_us: Optional[float] = None
    boundary_overhead_us: Optional[float] = None

    # Constructive execution description
    selected_plan: Optional[Any] = None
    phases: Tuple[Any, ...] = ()
    alternatives: Tuple[PlanSummary, ...] = ()

    # Composition interface
    input_requirements: Tuple[TensorRequirement, ...] = ()
    output_guarantees: Tuple[TensorGuarantee, ...] = ()
    workspace_bytes: int = 0
    resource_usage: ResourceSummary = field(default_factory=ResourceSummary)
    composition: Optional[CompositionRecord] = None

    # Scientific qualification
    bound_certificate: Optional[BoundCertificate] = None
    support_status: str = "supported"
    coverage_status: str = "covered"
    evidence_status: str = "validated"
    witness_status: str = "unwitnessed"
    T_vendor_optional_us: Optional[float] = None
    evidence_ids: Tuple[str, ...] = ()
    assumptions: Tuple[str, ...] = ()
    limitations: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for sname in ("operator_id", "hardware_profile_id", "context_id", "schema_version"):
            if not getattr(self, sname) or not isinstance(getattr(self, sname), str):
                raise ValueError(f"OperatorResult.{sname} must be a non-empty string")
        if self.timing_mode not in SUPPORTED_TIMING_MODES:
            raise ValueError(
                f"OperatorResult.timing_mode must be in {SUPPORTED_TIMING_MODES}, got {self.timing_mode!r}"
            )
        for fname in (
            "L_bound_strict_us",
            "L_ref_empirical_us",
            "T_hw_attainable_us",
            "device_body_us",
            "boundary_overhead_us",
            "T_vendor_optional_us",
        ):
            object.__setattr__(self, fname, _validate_nonneg_finite_opt(getattr(self, fname), fname))

        if self.prediction_interval_us is not None:
            if len(self.prediction_interval_us) != 2:
                raise ValueError("OperatorResult.prediction_interval_us must be a 2-tuple (low_us, high_us)")
            lo = _validate_nonneg_finite_opt(self.prediction_interval_us[0], "prediction_interval_us[0]")
            hi = _validate_nonneg_finite_opt(self.prediction_interval_us[1], "prediction_interval_us[1]")
            assert lo is not None and hi is not None
            if lo > hi:
                raise ValueError(f"prediction_interval_us lower bound {lo} exceeds upper bound {hi}")
            object.__setattr__(self, "prediction_interval_us", (lo, hi))

        if self.occupancy_sensitivity_interval_us is not None:
            if len(self.occupancy_sensitivity_interval_us) != 2:
                raise ValueError(
                    "OperatorResult.occupancy_sensitivity_interval_us must be a 2-tuple (low_us, high_us)"
                )
            lo_occ = _validate_nonneg_finite_opt(
                self.occupancy_sensitivity_interval_us[0], "occupancy_sensitivity_interval_us[0]"
            )
            hi_occ = _validate_nonneg_finite_opt(
                self.occupancy_sensitivity_interval_us[1], "occupancy_sensitivity_interval_us[1]"
            )
            assert lo_occ is not None and hi_occ is not None
            if lo_occ > hi_occ:
                raise ValueError(
                    f"occupancy_sensitivity_interval_us lower bound {lo_occ} exceeds upper bound {hi_occ}"
                )
            object.__setattr__(self, "occupancy_sensitivity_interval_us", (lo_occ, hi_occ))

        object.__setattr__(self, "phases", tuple(self.phases))
        norm_alts = tuple(self.alternatives)
        if not all(isinstance(a, PlanSummary) for a in norm_alts):
            raise TypeError("OperatorResult.alternatives must contain PlanSummary instances")
        object.__setattr__(self, "alternatives", norm_alts)

        norm_reqs = tuple(self.input_requirements)
        if not all(isinstance(r, TensorRequirement) for r in norm_reqs):
            raise TypeError("OperatorResult.input_requirements must contain TensorRequirement instances")
        object.__setattr__(self, "input_requirements", norm_reqs)

        norm_guars = tuple(self.output_guarantees)
        if not all(isinstance(g, TensorGuarantee) for g in norm_guars):
            raise TypeError("OperatorResult.output_guarantees must contain TensorGuarantee instances")
        object.__setattr__(self, "output_guarantees", norm_guars)

        _validate_nonneg_int_opt(self.workspace_bytes, "workspace_bytes")
        if not isinstance(self.resource_usage, ResourceSummary):
            raise TypeError("OperatorResult.resource_usage must be a ResourceSummary")
        if self.composition is not None and not isinstance(self.composition, CompositionRecord):
            raise TypeError("OperatorResult.composition must be CompositionRecord or None")
        if self.bound_certificate is not None and not isinstance(self.bound_certificate, BoundCertificate):
            raise TypeError("OperatorResult.bound_certificate must be BoundCertificate or None")
        if self.evidence_status not in SUPPORTED_EVIDENCE_STATUSES:
            raise ValueError(
                f"OperatorResult.evidence_status must be in {SUPPORTED_EVIDENCE_STATUSES}, got {self.evidence_status!r}"
            )
        if self.witness_status not in SUPPORTED_WITNESS_STATUSES:
            raise ValueError(
                f"OperatorResult.witness_status must be in {SUPPORTED_WITNESS_STATUSES}, got {self.witness_status!r}"
            )
        object.__setattr__(self, "evidence_ids", tuple(str(x) for x in self.evidence_ids))
        object.__setattr__(self, "assumptions", tuple(str(x) for x in self.assumptions))
        object.__setattr__(self, "limitations", tuple(str(x) for x in self.limitations))

    @property
    def L_bound_us(self) -> Optional[float]:
        """Compatibility alias for strict physical lower bound."""
        return self.L_bound_strict_us

    def to_dict(self) -> Dict[str, Any]:
        plan_payload: Any = None
        if self.selected_plan is not None:
            plan_payload = (
                self.selected_plan.to_dict()
                if hasattr(self.selected_plan, "to_dict")
                else self.selected_plan
            )
        phases_payload = [
            p.to_dict() if hasattr(p, "to_dict") else p
            for p in self.phases
        ]
        return {
            "schema_version": self.schema_version,
            "operator_id": self.operator_id,
            "hardware_profile_id": self.hardware_profile_id,
            "context_id": self.context_id,
            "timing_mode": self.timing_mode,
            "L_bound_strict_us": self.L_bound_strict_us,
            "L_ref_empirical_us": self.L_ref_empirical_us,
            "T_hw_attainable_us": self.T_hw_attainable_us,
            "prediction_interval_us": (
                list(self.prediction_interval_us) if self.prediction_interval_us is not None else None
            ),
            "occupancy_sensitivity_interval_us": (
                list(self.occupancy_sensitivity_interval_us)
                if self.occupancy_sensitivity_interval_us is not None
                else None
            ),
            "device_body_us": self.device_body_us,
            "boundary_overhead_us": self.boundary_overhead_us,
            "selected_plan": plan_payload,
            "phases": phases_payload,
            "alternatives": [a.to_dict() for a in self.alternatives],
            "input_requirements": [r.to_dict() for r in self.input_requirements],
            "output_guarantees": [g.to_dict() for g in self.output_guarantees],
            "workspace_bytes": self.workspace_bytes,
            "resource_usage": self.resource_usage.to_dict(),
            "composition": (
                self.composition.to_dict() if self.composition is not None else None
            ),
            "bound_certificate": (
                self.bound_certificate.to_dict() if self.bound_certificate is not None else None
            ),
            "support_status": self.support_status,
            "coverage_status": self.coverage_status,
            "evidence_status": self.evidence_status,
            "witness_status": self.witness_status,
            "T_vendor_optional_us": self.T_vendor_optional_us,
            "evidence_ids": list(self.evidence_ids),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
        }
