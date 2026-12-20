"""Frozen v1.0 HardwareProfile and FabricProfile schema definitions and validators."""

from __future__ import annotations

from collections.abc import Mapping as AbcMapping
import copy
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import threading
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, Mapping, Optional, Protocol, Sequence, Set, Tuple, Union

import numpy as np


SCHEMA_VERSION_V1: str = "1.0"
ALLOWED_SCHEMA_VERSIONS: FrozenSet[str] = frozenset({SCHEMA_VERSION_V1})

EVIDENCE_STATUS_VALUES: FrozenSet[str] = frozenset(
    {"measured", "documented", "inferred", "unknown", "invalid"}
)
EVIDENCE_SUPPORT_VALUES: FrozenSet[str] = frozenset(
    {"supported", "unsupported", "unverified"}
)

MANDATORY_CORE_KEYS: Tuple[str, ...] = (
    "compute_unit_count",
    "wave_width",
    "max_threads_per_block",
    "device_memory_bytes",
    "subgroup_contract",
    "timebase",
    "launch_floor",
    "grid_dispatch_curve",
    "max_shared_bytes_per_block",
    "residency_frontier",
    "resource_realization",
    "barrier_cost",
    "shuffle_cost",
    "shared_access_profile",
    "instruction_latency",
    "instruction_rate",
    "matrix_modes",
    "coissue_envelope",
    "stream_bandwidth",
    "cache_transition_curve",
    "access_response",
    "dependent_load_latency",
    "memory_concurrency_curve",
    "staged_transfer_modes",
)

ALLOWED_REFINEMENT_KEYS: Tuple[str, ...] = (
    "residency_topology",
    "transaction_model",
    "memory_credit_model",
    "locality_domains",
)

_THROUGHPUT_LIKE_SUBSTRINGS: Tuple[str, ...] = (
    "value",
    "throughput",
    "rate",
    "bandwidth",
    "bw",
    "gbps",
    "gb_per_s",
    "gibs",
    "flops",
    "tflops",
    "gflops",
    "tops",
    "ops",
    "ipc",
    "issue",
    "sustained",
    "certified_max",
)


class ProfileValidationError(ValueError):
    """Raised when a HardwareProfile or FabricProfile violates v1.0 schema invariants."""


class EvidenceLookupArchive(Protocol):
    """Protocol implemented by immutable EvidenceArchive readers."""

    def has_evidence(self, evidence_id: str) -> bool:
        ...


def _is_nonfinite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return not math.isfinite(val)
    return False


def _is_numeric_zero(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    return isinstance(val, (int, float)) and val == 0


def _assert_no_nonfinite(obj: Any, path: str) -> None:
    if _is_nonfinite_number(obj):
        raise ProfileValidationError(f"Non-finite numeric value (NaN/Inf) forbidden at {path}: {obj!r}")
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_no_nonfinite(k, f"{path}.<key>")
            _assert_no_nonfinite(v, f"{path}.{k}")
    elif isinstance(obj, (tuple, list, set, frozenset)):
        for idx, item in enumerate(obj):
            _assert_no_nonfinite(item, f"{path}[{idx}]")
    elif isinstance(obj, CurvePayload):
        _assert_no_nonfinite(obj.axes, f"{path}.axes")
        _assert_no_nonfinite(obj.outputs, f"{path}.outputs")
        _assert_no_nonfinite(obj.rows, f"{path}.rows")
    elif isinstance(obj, EvidenceValue):
        _assert_no_nonfinite(obj.value, f"{path}.value")
        _assert_no_nonfinite(obj.coverage, f"{path}.coverage")
        _assert_no_nonfinite(obj.uncertainty, f"{path}.uncertainty")


def _freeze_structure(obj: Any) -> Any:
    """Recursively freeze dicts/lists into immutable MappingProxyType/tuples."""
    if isinstance(obj, Mapping):
        return MappingProxyType({str(k): _freeze_structure(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze_structure(v) for v in obj)
    if isinstance(obj, set):
        return frozenset(_freeze_structure(v) for v in obj)
    return obj


def _thaw_structure(obj: Any) -> Any:
    """Recursively convert immutable mappings/tuples/dataclasses into plain JSON-ready types."""
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    if isinstance(obj, Mapping):
        return {str(k): _thaw_structure(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [_thaw_structure(v) for v in obj]
    if isinstance(obj, frozenset):
        return sorted(_thaw_structure(v) for v in obj)
    return obj


def _reject_json_constant(token: str) -> Any:
    raise ProfileValidationError(f"JSON non-finite constant {token!r} is forbidden by schema v1.0")


def _looks_like_curve_dict(obj: Any) -> bool:
    return isinstance(obj, Mapping) and {"axes", "outputs", "rows", "interpolation", "extrapolation"}.issubset(
        obj.keys()
    )


def _validate_curve_spec_entries(entries: Sequence[Mapping[str, Any]], label: str, path: str) -> Tuple[str, ...]:
    if not entries:
        raise ProfileValidationError(f"{path}.{label} must be a non-empty sequence of {{name, unit}} mappings")
    names: List[str] = []
    seen: Set[str] = set()
    for idx, item in enumerate(entries):
        if not isinstance(item, Mapping):
            raise ProfileValidationError(f"{path}.{label}[{idx}] must be a mapping with 'name' and 'unit'")
        name = item.get("name")
        unit = item.get("unit")
        if not isinstance(name, str) or not name.strip():
            raise ProfileValidationError(f"{path}.{label}[{idx}].name must be a non-empty string")
        if not isinstance(unit, str) or not unit.strip():
            raise ProfileValidationError(f"{path}.{label}[{idx}].unit must be an explicit non-empty unit string")
        if name in seen:
            raise ProfileValidationError(f"Duplicate {label} name {name!r} at {path}.{label}[{idx}]")
        seen.add(name)
        names.append(name)
    return tuple(names)


@dataclass(frozen=True)
class CurvePayload:
    """Common empirical curve payload with explicit units and replicate-aware coordinate uniqueness."""

    axes: Tuple[Mapping[str, Any], ...]
    outputs: Tuple[Mapping[str, Any], ...]
    rows: Tuple[Any, ...]
    interpolation: str = "regime_local"
    extrapolation: str = "forbidden"

    def __post_init__(self) -> None:
        frozen_axes = _freeze_structure(tuple(self.axes))
        frozen_outputs = _freeze_structure(tuple(self.outputs))
        frozen_rows = _freeze_structure(tuple(self.rows))
        object.__setattr__(self, "axes", frozen_axes)
        object.__setattr__(self, "outputs", frozen_outputs)
        object.__setattr__(self, "rows", frozen_rows)
        validate_curve_payload(self, path="CurvePayload")

    def to_dict(self) -> dict[str, Any]:
        return {
            "axes": _thaw_structure(self.axes),
            "outputs": _thaw_structure(self.outputs),
            "rows": _thaw_structure(self.rows),
            "interpolation": self.interpolation,
            "extrapolation": self.extrapolation,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CurvePayload:
        if not isinstance(data, Mapping):
            raise ProfileValidationError("CurvePayload data must be a mapping")
        required = {"axes", "outputs", "rows", "interpolation", "extrapolation"}
        missing = required - set(data.keys())
        if missing:
            raise ProfileValidationError(f"CurvePayload missing required keys: {sorted(missing)}")
        return cls(
            axes=tuple(data["axes"]),
            outputs=tuple(data["outputs"]),
            rows=tuple(data["rows"]),
            interpolation=data["interpolation"],
            extrapolation=data["extrapolation"],
        )


def validate_curve_payload(curve: CurvePayload, path: str = "curve") -> None:
    """Validate CurvePayload units, finiteness, and unique coordinates unless replicate_id is present."""
    _assert_no_nonfinite(curve.axes, f"{path}.axes")
    _assert_no_nonfinite(curve.outputs, f"{path}.outputs")
    _assert_no_nonfinite(curve.rows, f"{path}.rows")

    if not isinstance(curve.interpolation, str) or not curve.interpolation.strip():
        raise ProfileValidationError(f"{path}.interpolation must be a non-empty string")
    if not isinstance(curve.extrapolation, str) or not curve.extrapolation.strip():
        raise ProfileValidationError(f"{path}.extrapolation must be a non-empty string")

    axis_names = _validate_curve_spec_entries(curve.axes, "axes", path)
    output_names = _validate_curve_spec_entries(curve.outputs, "outputs", path)

    seen_unreplicated_coords: Set[Tuple[Any, ...]] = set()
    seen_replicated_coords: Set[Tuple[Tuple[Any, ...], Any]] = set()
    coords_with_replicates: Set[Tuple[Any, ...]] = set()

    for idx, row in enumerate(curve.rows):
        row_path = f"{path}.rows[{idx}]"
        if isinstance(row, Mapping):
            for ax in axis_names:
                if ax not in row:
                    raise ProfileValidationError(f"{row_path} missing axis key {ax!r}")
                if row[ax] is None or isinstance(row[ax], (Mapping, tuple, list)):
                    raise ProfileValidationError(f"{row_path}.{ax} must be a non-null scalar coordinate")
            for out_name in output_names:
                if out_name not in row:
                    raise ProfileValidationError(f"{row_path} missing output key {out_name!r}")

            coord = tuple(row[ax] for ax in axis_names)
            has_rep = "replicate_id" in row and row["replicate_id"] is not None
            if has_rep:
                rep_id = row["replicate_id"]
                if coord in seen_unreplicated_coords:
                    raise ProfileValidationError(
                        f"{row_path} mixes replicated and non-replicated rows at coordinate {coord!r}"
                    )
                rep_key = (coord, rep_id)
                if rep_key in seen_replicated_coords:
                    raise ProfileValidationError(
                        f"{row_path} has duplicate coordinate {coord!r} with identical replicate_id={rep_id!r}"
                    )
                seen_replicated_coords.add(rep_key)
                coords_with_replicates.add(coord)
            else:
                if coord in seen_unreplicated_coords or coord in coords_with_replicates:
                    raise ProfileValidationError(
                        f"{row_path} has duplicate curve coordinate {coord!r} without explicit replicate_id"
                    )
                seen_unreplicated_coords.add(coord)
        elif isinstance(row, (tuple, list)):
            expected_len = len(axis_names) + len(output_names)
            if len(row) != expected_len:
                raise ProfileValidationError(
                    f"{row_path} sequence length {len(row)} != len(axes)+len(outputs) ({expected_len})"
                )
            coord = tuple(row[: len(axis_names)])
            if any(c is None or isinstance(c, (Mapping, tuple, list)) for c in coord):
                raise ProfileValidationError(f"{row_path} contains invalid coordinate in {coord!r}")
            if coord in seen_unreplicated_coords:
                raise ProfileValidationError(
                    f"{row_path} has duplicate curve coordinate {coord!r} without explicit replicate_id"
                )
            seen_unreplicated_coords.add(coord)
        else:
            raise ProfileValidationError(f"{row_path} must be a mapping or sequence")


@dataclass(frozen=True)
class EvidenceValue:
    """Common evidence envelope for every HardwareProfile and FabricProfile observable."""

    status: str
    support: str
    unit: str
    scope: str
    value: Any
    coverage: Mapping[str, Any] = field(default_factory=dict)
    uncertainty: Optional[Any] = None
    evidence_ids: Tuple[str, ...] = ()
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.status not in EVIDENCE_STATUS_VALUES:
            raise ProfileValidationError(
                f"Invalid EvidenceValue.status {self.status!r}; expected one of {sorted(EVIDENCE_STATUS_VALUES)}"
            )
        if self.support not in EVIDENCE_SUPPORT_VALUES:
            raise ProfileValidationError(
                f"Invalid EvidenceValue.support {self.support!r}; expected one of {sorted(EVIDENCE_SUPPORT_VALUES)}"
            )
        if not isinstance(self.coverage, Mapping):
            raise ProfileValidationError("EvidenceValue.coverage must be a mapping")
        if isinstance(self.evidence_ids, (str, bytes)) or not isinstance(self.evidence_ids, Iterable):
            raise ProfileValidationError("EvidenceValue.evidence_ids must be a sequence of strings")

        val = self.value
        if _looks_like_curve_dict(val):
            val = CurvePayload.from_dict(val)
        elif not isinstance(val, CurvePayload):
            val = _freeze_structure(val)

        object.__setattr__(self, "value", val)
        object.__setattr__(self, "coverage", _freeze_structure(dict(self.coverage)))
        object.__setattr__(self, "uncertainty", _freeze_structure(self.uncertainty))
        object.__setattr__(self, "evidence_ids", tuple(str(eid) for eid in self.evidence_ids))

        _assert_no_nonfinite(self.value, "EvidenceValue.value")
        _assert_no_nonfinite(self.coverage, "EvidenceValue.coverage")
        _assert_no_nonfinite(self.uncertainty, "EvidenceValue.uncertainty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "support": self.support,
            "unit": self.unit,
            "scope": self.scope,
            "value": _thaw_structure(self.value),
            "coverage": _thaw_structure(self.coverage),
            "uncertainty": _thaw_structure(self.uncertainty),
            "evidence_ids": list(self.evidence_ids),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvidenceValue:
        if not isinstance(data, Mapping):
            raise ProfileValidationError("EvidenceValue data must be a mapping")
        required = {"status", "support", "unit", "scope", "value"}
        missing = required - set(data.keys())
        if missing:
            raise ProfileValidationError(f"EvidenceValue missing required keys: {sorted(missing)}")
        raw_val = data["value"]
        val = CurvePayload.from_dict(raw_val) if _looks_like_curve_dict(raw_val) else raw_val
        return cls(
            status=data["status"],
            support=data["support"],
            unit=data["unit"],
            scope=data["scope"],
            value=val,
            coverage=data.get("coverage") if data.get("coverage") is not None else {},
            uncertainty=data.get("uncertainty"),
            evidence_ids=tuple(data.get("evidence_ids") or ()),
            reason=data.get("reason"),
        )


@dataclass(frozen=True)
class RegisterPool:
    """Portable hardware register pool allocation contract (Gate 0 Section 1.3)."""

    pool_id: str
    consumers: tuple[str, ...]
    accounting_unit: str
    allocation_scope: str
    partition_count: int
    capacity_per_partition: int
    allocation_quantum: int
    combine_rule: str
    capacity_candidates: tuple[int, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "consumers", tuple(str(x) for x in self.consumers))
        object.__setattr__(self, "capacity_candidates", tuple(int(x) for x in self.capacity_candidates))
        object.__setattr__(self, "evidence_ids", tuple(str(x) for x in self.evidence_ids))

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "consumers": list(self.consumers),
            "accounting_unit": self.accounting_unit,
            "allocation_scope": self.allocation_scope,
            "partition_count": self.partition_count,
            "capacity_per_partition": self.capacity_per_partition,
            "allocation_quantum": self.allocation_quantum,
            "combine_rule": self.combine_rule,
            "capacity_candidates": list(self.capacity_candidates),
            "evidence_ids": list(self.evidence_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RegisterPool:
        if not isinstance(data, Mapping):
            raise ProfileValidationError("RegisterPool must be a mapping")
        return cls(
            pool_id=str(data["pool_id"]),
            consumers=tuple(data["consumers"]),
            accounting_unit=str(data["accounting_unit"]),
            allocation_scope=str(data["allocation_scope"]),
            partition_count=int(data["partition_count"]),
            capacity_per_partition=int(data["capacity_per_partition"]),
            allocation_quantum=int(data["allocation_quantum"]),
            combine_rule=str(data["combine_rule"]),
            capacity_candidates=tuple(data["capacity_candidates"]),
            evidence_ids=tuple(data.get("evidence_ids") or ()),
        )


@dataclass(frozen=True)
class SharedMemoryPool:
    """Portable shared/local data store allocation contract (Gate 0 Section 1.3)."""

    pool_id: str
    capacity_bytes: int
    allocation_scope: str
    allocation_quantum_bytes: int
    reserved_bytes: int
    combine_rule: str
    carveout_id: str
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_ids", tuple(str(x) for x in self.evidence_ids))

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "capacity_bytes": self.capacity_bytes,
            "allocation_scope": self.allocation_scope,
            "allocation_quantum_bytes": self.allocation_quantum_bytes,
            "reserved_bytes": self.reserved_bytes,
            "combine_rule": self.combine_rule,
            "carveout_id": self.carveout_id,
            "evidence_ids": list(self.evidence_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SharedMemoryPool:
        if not isinstance(data, Mapping):
            raise ProfileValidationError("SharedMemoryPool must be a mapping")
        return cls(
            pool_id=str(data["pool_id"]),
            capacity_bytes=int(data["capacity_bytes"]),
            allocation_scope=str(data["allocation_scope"]),
            allocation_quantum_bytes=int(data["allocation_quantum_bytes"]),
            reserved_bytes=int(data["reserved_bytes"]),
            combine_rule=str(data["combine_rule"]),
            carveout_id=str(data["carveout_id"]),
            evidence_ids=tuple(data.get("evidence_ids") or ()),
        )


@dataclass(frozen=True)
class ResidencyTopology:
    """Portable compute-unit residency topology refinement (Gate 0 Section 1.3)."""

    max_blocks_per_cu: int
    max_threads_per_cu: int
    max_waves_per_partition: int
    wave_placement_rule: str
    register_pools: tuple[RegisterPool, ...]
    shared_memory_pools: tuple[SharedMemoryPool, ...]

    def __post_init__(self) -> None:
        reg_pools = tuple(
            rp if isinstance(rp, RegisterPool) else RegisterPool.from_dict(rp)
            for rp in self.register_pools
        )
        smem_pools = tuple(
            sp if isinstance(sp, SharedMemoryPool) else SharedMemoryPool.from_dict(sp)
            for sp in self.shared_memory_pools
        )
        object.__setattr__(self, "register_pools", reg_pools)
        object.__setattr__(self, "shared_memory_pools", smem_pools)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_blocks_per_cu": self.max_blocks_per_cu,
            "max_threads_per_cu": self.max_threads_per_cu,
            "max_waves_per_partition": self.max_waves_per_partition,
            "wave_placement_rule": self.wave_placement_rule,
            "register_pools": [rp.to_dict() for rp in self.register_pools],
            "shared_memory_pools": [sp.to_dict() for sp in self.shared_memory_pools],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ResidencyTopology:
        if not isinstance(data, Mapping):
            raise ProfileValidationError("ResidencyTopology must be a mapping")
        return cls(
            max_blocks_per_cu=int(data["max_blocks_per_cu"]),
            max_threads_per_cu=int(data["max_threads_per_cu"]),
            max_waves_per_partition=int(data["max_waves_per_partition"]),
            wave_placement_rule=str(data["wave_placement_rule"]),
            register_pools=tuple(RegisterPool.from_dict(rp) for rp in data["register_pools"]),
            shared_memory_pools=tuple(SharedMemoryPool.from_dict(sp) for sp in data["shared_memory_pools"]),
        )


class _DictCompatibleMixin:
    """Provides read-only mapping compatibility on typed envelope dataclasses."""

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def __getitem__(self, key: str) -> Any:
        d = self.to_dict()
        if key not in d:
            raise KeyError(key)
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        d = self.to_dict()
        return getattr(self, key) if key in d else default

    def keys(self) -> Tuple[str, ...]:
        return tuple(self.to_dict().keys())

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self.to_dict())

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.to_dict()


@dataclass(frozen=True)
class TargetIdentity(_DictCompatibleMixin):
    """Hardware target identity envelope."""

    vendor: str
    architecture: str
    device_id: str
    partition_id: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "vendor": self.vendor,
            "architecture": self.architecture,
            "device_id": self.device_id,
            "partition_id": self.partition_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TargetIdentity:
        if not isinstance(data, Mapping):
            raise ProfileValidationError("target must be a mapping")
        required = {"vendor", "architecture", "device_id"}
        missing = required - set(data.keys())
        if missing:
            raise ProfileValidationError(f"target missing required keys: {sorted(missing)}")
        return cls(
            vendor=str(data["vendor"]),
            architecture=str(data["architecture"]),
            device_id=str(data["device_id"]),
            partition_id=str(data.get("partition_id", "default")),
        )


@dataclass(frozen=True)
class CaptureEnvironment(_DictCompatibleMixin):
    """Toolchain, driver, and clock-policy capture environment metadata."""

    driver_version: str = ""
    sdk_version: str = ""
    compiler_version: str = ""
    compiler_flags: Tuple[str, ...] = ()
    clock_policy: str = "observed"

    def __post_init__(self) -> None:
        if isinstance(self.compiler_flags, (str, bytes)):
            raise ProfileValidationError("environment.compiler_flags must be a sequence of strings")
        object.__setattr__(self, "compiler_flags", tuple(str(f) for f in self.compiler_flags))

    def to_dict(self) -> dict[str, Any]:
        return {
            "driver_version": self.driver_version,
            "sdk_version": self.sdk_version,
            "compiler_version": self.compiler_version,
            "compiler_flags": list(self.compiler_flags),
            "clock_policy": self.clock_policy,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CaptureEnvironment:
        if not isinstance(data, Mapping):
            raise ProfileValidationError("environment must be a mapping")
        return cls(
            driver_version=str(data.get("driver_version", "")),
            sdk_version=str(data.get("sdk_version", "")),
            compiler_version=str(data.get("compiler_version", "")),
            compiler_flags=tuple(data.get("compiler_flags") or ()),
            clock_policy=str(data.get("clock_policy", "observed")),
        )


@dataclass(frozen=True)
class ArchiveReference(_DictCompatibleMixin):
    """Cryptographic digest reference to an immutable EvidenceArchive manifest."""

    uri: str
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArchiveReference:
        if not isinstance(data, Mapping):
            raise ProfileValidationError("evidence_archive must be a mapping")
        if "uri" not in data or "sha256" not in data:
            raise ProfileValidationError("evidence_archive requires 'uri' and 'sha256'")
        return cls(uri=str(data["uri"]), sha256=str(data["sha256"]))


@dataclass(frozen=True)
class ProfileRefinements(_DictCompatibleMixin):
    """Optional evidence-backed physical refinements for HardwareProfile v1.0."""

    residency_topology: Optional[ResidencyTopology] = None
    transaction_model: Optional[Any] = None
    memory_credit_model: Optional[Any] = None
    locality_domains: Optional[Any] = None

    def __post_init__(self) -> None:
        rt = self.residency_topology
        if isinstance(rt, Mapping):
            rt = ResidencyTopology.from_dict(rt)
        object.__setattr__(self, "residency_topology", rt)
        object.__setattr__(self, "transaction_model", _freeze_structure(self.transaction_model))
        object.__setattr__(self, "memory_credit_model", _freeze_structure(self.memory_credit_model))
        object.__setattr__(self, "locality_domains", _freeze_structure(self.locality_domains))

    def to_dict(self) -> dict[str, Any]:
        return {
            "residency_topology": (
                self.residency_topology.to_dict() if self.residency_topology is not None else None
            ),
            "transaction_model": _thaw_structure(self.transaction_model),
            "memory_credit_model": _thaw_structure(self.memory_credit_model),
            "locality_domains": _thaw_structure(self.locality_domains),
        }

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> ProfileRefinements:
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ProfileValidationError("refinements must be a mapping")
        unknown = set(data.keys()) - set(ALLOWED_REFINEMENT_KEYS)
        if unknown:
            raise ProfileValidationError(
                f"Unknown refinements keys {sorted(unknown)}; allowed: {list(ALLOWED_REFINEMENT_KEYS)}"
            )
        rt_raw = data.get("residency_topology")
        rt = ResidencyTopology.from_dict(rt_raw) if isinstance(rt_raw, Mapping) else rt_raw
        return cls(
            residency_topology=rt,
            transaction_model=data.get("transaction_model"),
            memory_credit_model=data.get("memory_credit_model"),
            locality_domains=data.get("locality_domains"),
        )


@dataclass(frozen=True)
class HardwareProfile:
    """Frozen v1.0 single-device hardware capability and response-surface profile."""

    profile_id: str
    target: Union[TargetIdentity, Mapping[str, Any]]
    environment: Union[CaptureEnvironment, Mapping[str, Any]]
    evidence_archive: Union[ArchiveReference, Mapping[str, Any]]
    core: Mapping[str, Union[EvidenceValue, Mapping[str, Any]]]
    refinements: Union[ProfileRefinements, Mapping[str, Any], None] = field(
        default_factory=ProfileRefinements
    )
    schema_version: str = SCHEMA_VERSION_V1

    def __post_init__(self) -> None:
        tgt = (
            self.target
            if isinstance(self.target, TargetIdentity)
            else TargetIdentity.from_dict(self.target)
        )
        env = (
            self.environment
            if isinstance(self.environment, CaptureEnvironment)
            else CaptureEnvironment.from_dict(self.environment)
        )
        arc = (
            self.evidence_archive
            if isinstance(self.evidence_archive, ArchiveReference)
            else ArchiveReference.from_dict(self.evidence_archive)
        )
        if not isinstance(self.core, Mapping):
            raise ProfileValidationError("HardwareProfile.core must be a mapping")
        coerced_core = {
            str(k): (v if isinstance(v, EvidenceValue) else EvidenceValue.from_dict(v))
            for k, v in self.core.items()
        }
        ref = (
            self.refinements
            if isinstance(self.refinements, ProfileRefinements)
            else ProfileRefinements.from_dict(self.refinements)
        )

        object.__setattr__(self, "target", tgt)
        object.__setattr__(self, "environment", env)
        object.__setattr__(self, "evidence_archive", arc)
        object.__setattr__(self, "core", MappingProxyType(coerced_core))
        object.__setattr__(self, "refinements", ref)

    @property
    def wave_width(self) -> Optional[int]:
        """Canonical wave/subgroup execution width when present."""
        ev = self.core.get("wave_width")
        return int(ev.value) if ev is not None and isinstance(ev.value, int) and not isinstance(ev.value, bool) else None

    @property
    def warp_size(self) -> Optional[int]:
        """Compatibility property forwarding to canonical `wave_width`."""
        return self.wave_width

    @property
    def compute_unit_count(self) -> Optional[int]:
        """Active compute unit count convenience accessor."""
        ev = self.core.get("compute_unit_count")
        return int(ev.value) if ev is not None and isinstance(ev.value, int) and not isinstance(ev.value, bool) else None

    def to_dict(self) -> dict[str, Any]:
        core_dict: dict[str, Any] = {}
        for k in MANDATORY_CORE_KEYS:
            if k in self.core:
                core_dict[k] = self.core[k].to_dict()
        for k, v in self.core.items():
            if k not in core_dict:
                core_dict[k] = v.to_dict()
        return {
            "schema_version": self.schema_version,
            "profile_id": self.profile_id,
            "target": self.target.to_dict(),  # type: ignore[union-attr]
            "environment": self.environment.to_dict(),  # type: ignore[union-attr]
            "evidence_archive": self.evidence_archive.to_dict(),  # type: ignore[union-attr]
            "core": core_dict,
            "refinements": self.refinements.to_dict(),  # type: ignore[union-attr]
        }

    def to_json(self, *, indent: int = 2) -> str:
        return dump_hardware_profile_json(self, indent=indent)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        archive: Optional[EvidenceLookupArchive] = None,
    ) -> HardwareProfile:
        return hardware_profile_from_dict(data, archive=archive)

    @classmethod
    def from_json(
        cls,
        text: str,
        *,
        archive: Optional[EvidenceLookupArchive] = None,
    ) -> HardwareProfile:
        return load_hardware_profile_json(text, archive=archive)


@dataclass(frozen=True)
class DirectedLink:
    """Directed interconnect edge between two fabric endpoints."""

    source: str
    destination: str
    alpha_us: Optional[float]
    sustained_GBps: Optional[float]
    certified_max_GBps: Optional[float]
    domain_ids: Tuple[str, ...] = ()
    link_id: str = ""
    support: str = "supported"
    status: str = "measured"
    evidence_ids: Tuple[str, ...] = ()
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.support not in EVIDENCE_SUPPORT_VALUES:
            raise ProfileValidationError(f"Invalid DirectedLink.support: {self.support!r}")
        if self.status not in EVIDENCE_STATUS_VALUES:
            raise ProfileValidationError(f"Invalid DirectedLink.status: {self.status!r}")
        resolved_id = self.link_id if self.link_id else f"{self.source}->{self.destination}"
        object.__setattr__(self, "link_id", resolved_id)
        object.__setattr__(self, "domain_ids", tuple(str(d) for d in self.domain_ids))
        object.__setattr__(self, "evidence_ids", tuple(str(e) for e in self.evidence_ids))
        _assert_no_nonfinite(self.alpha_us, f"DirectedLink({resolved_id}).alpha_us")
        _assert_no_nonfinite(self.sustained_GBps, f"DirectedLink({resolved_id}).sustained_GBps")
        _assert_no_nonfinite(self.certified_max_GBps, f"DirectedLink({resolved_id}).certified_max_GBps")

    def to_dict(self) -> dict[str, Any]:
        return {
            "link_id": self.link_id,
            "source": self.source,
            "destination": self.destination,
            "alpha_us": self.alpha_us,
            "sustained_GBps": self.sustained_GBps,
            "certified_max_GBps": self.certified_max_GBps,
            "domain_ids": list(self.domain_ids),
            "support": self.support,
            "status": self.status,
            "evidence_ids": list(self.evidence_ids),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DirectedLink:
        if not isinstance(data, Mapping):
            raise ProfileValidationError("DirectedLink must be a mapping")
        return cls(
            source=str(data["source"]),
            destination=str(data["destination"]),
            alpha_us=float(data["alpha_us"]) if data.get("alpha_us") is not None else None,
            sustained_GBps=(
                float(data["sustained_GBps"]) if data.get("sustained_GBps") is not None else None
            ),
            certified_max_GBps=(
                float(data["certified_max_GBps"]) if data.get("certified_max_GBps") is not None else None
            ),
            domain_ids=tuple(data.get("domain_ids") or ()),
            link_id=str(data.get("link_id") or ""),
            support=str(data.get("support", "supported")),
            status=str(data.get("status", "measured")),
            evidence_ids=tuple(data.get("evidence_ids") or ()),
            reason=data.get("reason"),
        )


@dataclass(frozen=True)
class ContentionDomain:
    """Shared physical fabric resource constraining simultaneous directed link rates."""

    domain_id: str
    kind: str
    certified_capacity_GBps: Optional[float]
    sustained_capacity_GBps: Optional[float] = None
    member_links: Tuple[str, ...] = ()
    incidence_weights: Mapping[str, float] = field(default_factory=dict)
    status: str = "measured"
    evidence_ids: Tuple[str, ...] = ()
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.status not in EVIDENCE_STATUS_VALUES:
            raise ProfileValidationError(f"Invalid ContentionDomain.status: {self.status!r}")
        object.__setattr__(self, "member_links", tuple(str(m) for m in self.member_links))
        weights = {str(k): float(v) for k, v in dict(self.incidence_weights).items()}
        object.__setattr__(self, "incidence_weights", MappingProxyType(weights))
        object.__setattr__(self, "evidence_ids", tuple(str(e) for e in self.evidence_ids))
        _assert_no_nonfinite(
            self.certified_capacity_GBps, f"ContentionDomain({self.domain_id}).certified_capacity_GBps"
        )
        _assert_no_nonfinite(
            self.sustained_capacity_GBps, f"ContentionDomain({self.domain_id}).sustained_capacity_GBps"
        )
        _assert_no_nonfinite(weights, f"ContentionDomain({self.domain_id}).incidence_weights")

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "kind": self.kind,
            "certified_capacity_GBps": self.certified_capacity_GBps,
            "sustained_capacity_GBps": self.sustained_capacity_GBps,
            "member_links": list(self.member_links),
            "incidence_weights": dict(self.incidence_weights),
            "status": self.status,
            "evidence_ids": list(self.evidence_ids),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContentionDomain:
        if not isinstance(data, Mapping):
            raise ProfileValidationError("ContentionDomain must be a mapping")
        return cls(
            domain_id=str(data["domain_id"]),
            kind=str(data["kind"]),
            certified_capacity_GBps=(
                float(data["certified_capacity_GBps"])
                if data.get("certified_capacity_GBps") is not None
                else None
            ),
            sustained_capacity_GBps=(
                float(data["sustained_capacity_GBps"])
                if data.get("sustained_capacity_GBps") is not None
                else None
            ),
            member_links=tuple(data.get("member_links") or ()),
            incidence_weights=data.get("incidence_weights") or {},
            status=str(data.get("status", "measured")),
            evidence_ids=tuple(data.get("evidence_ids") or ()),
            reason=data.get("reason"),
        )


@dataclass(frozen=True)
class TransportMode:
    """Point-to-point or collective transport mechanism capability descriptor."""

    mode_id: str
    support: str
    status: str = "measured"
    alpha_us: Optional[float] = None
    sustained_GBps: Optional[float] = None
    alignment_bytes: Optional[int] = None
    coverage: Mapping[str, Any] = field(default_factory=dict)
    evidence_ids: Tuple[str, ...] = ()
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.support not in EVIDENCE_SUPPORT_VALUES:
            raise ProfileValidationError(f"Invalid TransportMode.support: {self.support!r}")
        if self.status not in EVIDENCE_STATUS_VALUES:
            raise ProfileValidationError(f"Invalid TransportMode.status: {self.status!r}")
        object.__setattr__(self, "coverage", _freeze_structure(dict(self.coverage)))
        object.__setattr__(self, "evidence_ids", tuple(str(e) for e in self.evidence_ids))
        _assert_no_nonfinite(self.alpha_us, f"TransportMode({self.mode_id}).alpha_us")
        _assert_no_nonfinite(self.sustained_GBps, f"TransportMode({self.mode_id}).sustained_GBps")
        _assert_no_nonfinite(self.coverage, f"TransportMode({self.mode_id}).coverage")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode_id": self.mode_id,
            "support": self.support,
            "status": self.status,
            "alpha_us": self.alpha_us,
            "sustained_GBps": self.sustained_GBps,
            "alignment_bytes": self.alignment_bytes,
            "coverage": _thaw_structure(self.coverage),
            "evidence_ids": list(self.evidence_ids),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TransportMode:
        if not isinstance(data, Mapping):
            raise ProfileValidationError("TransportMode must be a mapping")
        return cls(
            mode_id=str(data["mode_id"]),
            support=str(data["support"]),
            status=str(data.get("status", "measured")),
            alpha_us=float(data["alpha_us"]) if data.get("alpha_us") is not None else None,
            sustained_GBps=(
                float(data["sustained_GBps"]) if data.get("sustained_GBps") is not None else None
            ),
            alignment_bytes=(
                int(data["alignment_bytes"]) if data.get("alignment_bytes") is not None else None
            ),
            coverage=data.get("coverage") or {},
            evidence_ids=tuple(data.get("evidence_ids") or ()),
            reason=data.get("reason"),
        )


@dataclass(frozen=True)
class FabricProfile:
    """Frozen v1.0 multi-endpoint interconnect and collective fabric profile."""

    profile_id: str
    endpoints: Tuple[str, ...]
    directed_links: Tuple[DirectedLink, ...]
    contention_domains: Tuple[ContentionDomain, ...]
    routing_options: Tuple[Mapping[str, Any], ...]
    transport_modes: Tuple[TransportMode, ...]
    measured_service_curves: Mapping[str, EvidenceValue]
    certified_capacity_limits: Mapping[str, EvidenceValue]
    evidence_archive: Union[ArchiveReference, Mapping[str, Any]]
    schema_version: str = SCHEMA_VERSION_V1

    def __post_init__(self) -> None:
        links = tuple(
            dl if isinstance(dl, DirectedLink) else DirectedLink.from_dict(dl)
            for dl in self.directed_links
        )
        domains = tuple(
            cd if isinstance(cd, ContentionDomain) else ContentionDomain.from_dict(cd)
            for cd in self.contention_domains
        )
        modes = tuple(
            tm if isinstance(tm, TransportMode) else TransportMode.from_dict(tm)
            for tm in self.transport_modes
        )
        curves = {
            str(k): (v if isinstance(v, EvidenceValue) else EvidenceValue.from_dict(v))
            for k, v in dict(self.measured_service_curves).items()
        }
        limits = {
            str(k): (v if isinstance(v, EvidenceValue) else EvidenceValue.from_dict(v))
            for k, v in dict(self.certified_capacity_limits).items()
        }
        arc = (
            self.evidence_archive
            if isinstance(self.evidence_archive, ArchiveReference)
            else ArchiveReference.from_dict(self.evidence_archive)
        )

        object.__setattr__(self, "endpoints", tuple(str(e) for e in self.endpoints))
        object.__setattr__(self, "directed_links", links)
        object.__setattr__(self, "contention_domains", domains)
        object.__setattr__(self, "routing_options", _freeze_structure(tuple(self.routing_options)))
        object.__setattr__(self, "transport_modes", modes)
        object.__setattr__(self, "measured_service_curves", MappingProxyType(curves))
        object.__setattr__(self, "certified_capacity_limits", MappingProxyType(limits))
        object.__setattr__(self, "evidence_archive", arc)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "profile_id": self.profile_id,
            "endpoints": list(self.endpoints),
            "directed_links": [dl.to_dict() for dl in self.directed_links],
            "contention_domains": [cd.to_dict() for cd in self.contention_domains],
            "routing_options": _thaw_structure(self.routing_options),
            "transport_modes": [tm.to_dict() for tm in self.transport_modes],
            "measured_service_curves": {
                k: v.to_dict() for k, v in self.measured_service_curves.items()
            },
            "certified_capacity_limits": {
                k: v.to_dict() for k, v in self.certified_capacity_limits.items()
            },
            "evidence_archive": self.evidence_archive.to_dict(),  # type: ignore[union-attr]
        }

    def to_json(self, *, indent: int = 2) -> str:
        return dump_fabric_profile_json(self, indent=indent)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        archive: Optional[EvidenceLookupArchive] = None,
    ) -> FabricProfile:
        return fabric_profile_from_dict(data, archive=archive)

    @classmethod
    def from_json(
        cls,
        text: str,
        *,
        archive: Optional[EvidenceLookupArchive] = None,
    ) -> FabricProfile:
        return load_fabric_profile_json(text, archive=archive)


def _key_is_throughput_like(key: str) -> bool:
    low = key.lower()
    return any(tok in low for tok in _THROUGHPUT_LIKE_SUBSTRINGS)


def _inspect_nested_payload(
    obj: Any,
    path: str,
    collected_eids: List[Tuple[str, str]],
) -> None:
    """Validate nested mode payloads, curves, finiteness, and unsupported-as-zero prohibitions."""
    _assert_no_nonfinite(obj, path)

    if isinstance(obj, CurvePayload):
        validate_curve_payload(obj, path=path)
        return

    if isinstance(obj, EvidenceValue):
        _validate_evidence_value(obj, path, collected_eids)
        return

    if isinstance(obj, Mapping):
        if _looks_like_curve_dict(obj):
            curve = CurvePayload.from_dict(obj)
            validate_curve_payload(curve, path=path)
            return

        status = obj.get("status")
        support = obj.get("support")
        if status is not None and status not in EVIDENCE_STATUS_VALUES:
            raise ProfileValidationError(f"Invalid nested status {status!r} at {path}.status")
        if support is not None and support not in EVIDENCE_SUPPORT_VALUES:
            raise ProfileValidationError(f"Invalid nested support {support!r} at {path}.support")

        if status in {"unknown", "invalid"}:
            if "value" in obj and obj["value"] is not None:
                raise ProfileValidationError(
                    f"Nested record with status={status!r} at {path} must have value=None"
                )
            reason = obj.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ProfileValidationError(
                    f"Nested record with status={status!r} at {path} requires a non-empty reason"
                )

        is_unsupported = support == "unsupported" or obj.get("supported") is False
        if is_unsupported:
            for k, v in obj.items():
                if k in {"supported", "support", "status", "reason", "evidence_ids"}:
                    continue
                if _is_numeric_zero(v) and _key_is_throughput_like(str(k)):
                    raise ProfileValidationError(
                        f"Unsupported mode at {path}.{k} must never be serialized as numeric zero ({v!r})"
                    )

        nested_eids = obj.get("evidence_ids")
        if nested_eids is not None:
            if isinstance(nested_eids, (str, bytes)) or not isinstance(nested_eids, Iterable):
                raise ProfileValidationError(f"{path}.evidence_ids must be a sequence of strings")
            for eid in nested_eids:
                if not isinstance(eid, str) or not eid.strip():
                    raise ProfileValidationError(f"{path}.evidence_ids contains empty/non-string ID")
                collected_eids.append((path, eid))

        for k, v in obj.items():
            if k == "evidence_ids":
                continue
            _inspect_nested_payload(v, f"{path}.{k}", collected_eids)

    elif isinstance(obj, (tuple, list)):
        for idx, item in enumerate(obj):
            _inspect_nested_payload(item, f"{path}[{idx}]", collected_eids)


def _validate_evidence_value(
    ev: EvidenceValue,
    path: str,
    collected_eids: List[Tuple[str, str]],
) -> None:
    if not isinstance(ev, EvidenceValue):
        raise ProfileValidationError(f"{path} must be an EvidenceValue instance")
    if ev.status not in EVIDENCE_STATUS_VALUES:
        raise ProfileValidationError(f"{path}.status {ev.status!r} is not a valid status enum")
    if ev.support not in EVIDENCE_SUPPORT_VALUES:
        raise ProfileValidationError(f"{path}.support {ev.support!r} is not a valid support enum")
    if not isinstance(ev.unit, str) or not ev.unit.strip():
        raise ProfileValidationError(f"{path}.unit must be an explicit non-empty string")
    if not isinstance(ev.scope, str) or not ev.scope.strip():
        raise ProfileValidationError(f"{path}.scope must be an explicit non-empty string")

    _assert_no_nonfinite(ev, path)

    for idx, eid in enumerate(ev.evidence_ids):
        if not isinstance(eid, str) or not eid.strip():
            raise ProfileValidationError(f"{path}.evidence_ids[{idx}] must be a non-empty string")
        collected_eids.append((path, eid))

    if ev.status in {"unknown", "invalid"}:
        if ev.value is not None:
            raise ProfileValidationError(
                f"{path} has status={ev.status!r} so value must be None, got {ev.value!r}"
            )
        if not isinstance(ev.reason, str) or not ev.reason.strip():
            raise ProfileValidationError(
                f"{path} has status={ev.status!r} so reason must be a non-empty string"
            )

    if ev.support == "unsupported":
        if _is_numeric_zero(ev.value):
            raise ProfileValidationError(
                f"{path} has support='unsupported' and must never serialize value as numeric zero"
            )
        if isinstance(ev.value, (int, float)) and not isinstance(ev.value, bool):
            raise ProfileValidationError(
                f"{path} has support='unsupported' so scalar numeric value is forbidden (use None)"
            )
        if isinstance(ev.value, CurvePayload):
            out_names = [str(o["name"]) for o in ev.value.outputs]
            for r_idx, row in enumerate(ev.value.rows):
                if isinstance(row, Mapping):
                    if any(_is_numeric_zero(row.get(on)) for on in out_names):
                        raise ProfileValidationError(
                            f"{path}.value.rows[{r_idx}] encodes unsupported curve output as zero"
                        )
                elif isinstance(row, (tuple, list)):
                    if any(_is_numeric_zero(v) for v in row[len(ev.value.axes) :]):
                        raise ProfileValidationError(
                            f"{path}.value.rows[{r_idx}] encodes unsupported curve output as zero"
                        )

    before_nested = len(collected_eids)
    _inspect_nested_payload(ev.value, f"{path}.value", collected_eids)
    nested_count = len(collected_eids) - before_nested

    if ev.status in {"measured", "inferred"} and len(ev.evidence_ids) == 0 and nested_count == 0:
        raise ProfileValidationError(
            f"{path} has status={ev.status!r} and must reference at least one evidence_id"
        )


def _validate_residency_topology(
    topo: ResidencyTopology,
    path: str,
    collected_eids: List[Tuple[str, str]],
) -> None:
    if not isinstance(topo, ResidencyTopology):
        raise ProfileValidationError(f"{path} must be a ResidencyTopology instance")
    if topo.max_blocks_per_cu <= 0 or topo.max_threads_per_cu <= 0 or topo.max_waves_per_partition <= 0:
        raise ProfileValidationError(f"{path} capacities (blocks/threads/waves) must be positive integers")
    if not isinstance(topo.wave_placement_rule, str) or not topo.wave_placement_rule.strip():
        raise ProfileValidationError(f"{path}.wave_placement_rule must be a non-empty string")

    seen_reg_ids: Set[str] = set()
    for idx, rp in enumerate(topo.register_pools):
        rpath = f"{path}.register_pools[{idx}]"
        if not rp.pool_id.strip() or rp.pool_id in seen_reg_ids:
            raise ProfileValidationError(f"{rpath}.pool_id must be non-empty and unique")
        seen_reg_ids.add(rp.pool_id)
        if rp.partition_count <= 0 or rp.capacity_per_partition <= 0 or rp.allocation_quantum <= 0:
            raise ProfileValidationError(f"{rpath} partition_count, capacity, and quantum must be > 0")
        if rp.capacity_candidates and rp.capacity_per_partition not in rp.capacity_candidates:
            raise ProfileValidationError(
                f"{rpath}.capacity_per_partition ({rp.capacity_per_partition}) not in capacity_candidates"
            )
        for eid in rp.evidence_ids:
            if not eid.strip():
                raise ProfileValidationError(f"{rpath}.evidence_ids contains empty string")
            collected_eids.append((rpath, eid))

    seen_smem_ids: Set[str] = set()
    for idx, sp in enumerate(topo.shared_memory_pools):
        spath = f"{path}.shared_memory_pools[{idx}]"
        if not sp.pool_id.strip() or sp.pool_id in seen_smem_ids:
            raise ProfileValidationError(f"{spath}.pool_id must be non-empty and unique")
        seen_smem_ids.add(sp.pool_id)
        if sp.capacity_bytes < 0 or sp.allocation_quantum_bytes <= 0 or sp.reserved_bytes < 0:
            raise ProfileValidationError(f"{spath} has invalid byte capacity/quantum/reserved values")
        if sp.reserved_bytes > sp.capacity_bytes:
            raise ProfileValidationError(f"{spath}.reserved_bytes exceeds capacity_bytes")
        for eid in sp.evidence_ids:
            if not eid.strip():
                raise ProfileValidationError(f"{spath}.evidence_ids contains empty string")
            collected_eids.append((spath, eid))


def _verify_evidence_ids_against_archive(
    collected_eids: Sequence[Tuple[str, str]],
    archive_ref: ArchiveReference,
    archive: EvidenceLookupArchive,
) -> None:
    manifest_sha = getattr(archive, "manifest_sha256", None)
    if isinstance(manifest_sha, str) and manifest_sha and archive_ref.sha256:
        if archive_ref.sha256 != manifest_sha:
            raise ProfileValidationError(
                f"evidence_archive.sha256 ({archive_ref.sha256!r}) does not match archive manifest_sha256 ({manifest_sha!r})"
            )
    missing: List[str] = []
    for path, eid in collected_eids:
        if not archive.has_evidence(eid):
            missing.append(f"{path} -> {eid!r}")
    if missing:
        raise ProfileValidationError(
            "Unresolved evidence_ids not found in immutable EvidenceArchive: " + "; ".join(missing)
        )


def validate_hardware_profile(
    profile: HardwareProfile,
    archive: Optional[EvidenceLookupArchive] = None,
) -> None:
    """Strictly validate a HardwareProfile v1.0 instance and optional EvidenceArchive traceability."""
    if not isinstance(profile, HardwareProfile):
        raise ProfileValidationError("Expected a HardwareProfile instance")
    if profile.schema_version not in ALLOWED_SCHEMA_VERSIONS:
        raise ProfileValidationError(
            f"Unsupported schema_version {profile.schema_version!r}; supported: {sorted(ALLOWED_SCHEMA_VERSIONS)}"
        )
    if not isinstance(profile.profile_id, str) or not profile.profile_id.strip():
        raise ProfileValidationError("HardwareProfile.profile_id must be a non-empty string")

    if not isinstance(profile.target, TargetIdentity):
        raise ProfileValidationError("HardwareProfile.target must be a TargetIdentity")
    if (
        not profile.target.vendor.strip()
        or not profile.target.architecture.strip()
        or not profile.target.device_id.strip()
    ):
        raise ProfileValidationError("target.vendor, target.architecture, and target.device_id must be non-empty")

    if not isinstance(profile.evidence_archive, ArchiveReference):
        raise ProfileValidationError("HardwareProfile.evidence_archive must be an ArchiveReference")
    if not profile.evidence_archive.uri.strip() or not profile.evidence_archive.sha256.strip():
        raise ProfileValidationError("evidence_archive.uri and evidence_archive.sha256 must be non-empty")

    actual_keys = set(profile.core.keys())
    expected_keys = set(MANDATORY_CORE_KEYS)
    missing_keys = sorted(expected_keys - actual_keys)
    extra_keys = sorted(actual_keys - expected_keys)
    if missing_keys or extra_keys:
        details: List[str] = []
        if missing_keys:
            details.append(f"missing={missing_keys}")
        if extra_keys:
            details.append(f"unexpected={extra_keys}")
        raise ProfileValidationError(
            f"HardwareProfile.core must contain exact 24 mandatory keys ({', '.join(details)})"
        )

    collected_eids: List[Tuple[str, str]] = []
    for key in MANDATORY_CORE_KEYS:
        _validate_evidence_value(profile.core[key], f"core.{key}", collected_eids)

    if not isinstance(profile.refinements, ProfileRefinements):
        raise ProfileValidationError("HardwareProfile.refinements must be a ProfileRefinements")
    if profile.refinements.residency_topology is not None:
        _validate_residency_topology(
            profile.refinements.residency_topology,
            "refinements.residency_topology",
            collected_eids,
        )
    for rkey in ("transaction_model", "memory_credit_model", "locality_domains"):
        rval = getattr(profile.refinements, rkey)
        if rval is not None:
            _inspect_nested_payload(rval, f"refinements.{rkey}", collected_eids)

    if archive is not None:
        _verify_evidence_ids_against_archive(collected_eids, profile.evidence_archive, archive)


def validate_fabric_profile(
    profile: FabricProfile,
    archive: Optional[EvidenceLookupArchive] = None,
) -> None:
    """Strictly validate a FabricProfile v1.0 instance and optional EvidenceArchive traceability."""
    if not isinstance(profile, FabricProfile):
        raise ProfileValidationError("Expected a FabricProfile instance")
    if profile.schema_version not in ALLOWED_SCHEMA_VERSIONS:
        raise ProfileValidationError(
            f"Unsupported FabricProfile schema_version {profile.schema_version!r}; supported: {sorted(ALLOWED_SCHEMA_VERSIONS)}"
        )
    if not isinstance(profile.profile_id, str) or not profile.profile_id.strip():
        raise ProfileValidationError("FabricProfile.profile_id must be a non-empty string")
    if not profile.endpoints or any(not ep.strip() for ep in profile.endpoints):
        raise ProfileValidationError("FabricProfile.endpoints must be a non-empty tuple of endpoint IDs")
    if len(set(profile.endpoints)) != len(profile.endpoints):
        raise ProfileValidationError("FabricProfile.endpoints must not contain duplicates")

    if not isinstance(profile.evidence_archive, ArchiveReference):
        raise ProfileValidationError("FabricProfile.evidence_archive must be an ArchiveReference")
    if not profile.evidence_archive.uri.strip() or not profile.evidence_archive.sha256.strip():
        raise ProfileValidationError("evidence_archive.uri and evidence_archive.sha256 must be non-empty")

    endpoint_set = set(profile.endpoints)
    collected_eids: List[Tuple[str, str]] = []

    domain_ids_defined: Set[str] = set()
    for idx, cd in enumerate(profile.contention_domains):
        cpath = f"contention_domains[{idx}]"
        if not cd.domain_id.strip() or cd.domain_id in domain_ids_defined:
            raise ProfileValidationError(f"{cpath}.domain_id must be non-empty and unique")
        domain_ids_defined.add(cd.domain_id)
        if cd.status in {"unknown", "invalid"}:
            if cd.certified_capacity_GBps is not None or cd.sustained_capacity_GBps is not None:
                raise ProfileValidationError(f"{cpath} with status={cd.status!r} must have None capacities")
            if not isinstance(cd.reason, str) or not cd.reason.strip():
                raise ProfileValidationError(f"{cpath} with status={cd.status!r} requires a non-empty reason")
        else:
            if cd.certified_capacity_GBps is not None and cd.certified_capacity_GBps <= 0:
                raise ProfileValidationError(f"{cpath}.certified_capacity_GBps must be > 0")
            if cd.sustained_capacity_GBps is not None and cd.sustained_capacity_GBps <= 0:
                raise ProfileValidationError(f"{cpath}.sustained_capacity_GBps must be > 0")
        for eid in cd.evidence_ids:
            collected_eids.append((cpath, eid))

    seen_link_ids: Set[str] = set()
    for idx, dl in enumerate(profile.directed_links):
        lpath = f"directed_links[{idx}]"
        if dl.source not in endpoint_set or dl.destination not in endpoint_set:
            raise ProfileValidationError(
                f"{lpath} endpoints ({dl.source!r}, {dl.destination!r}) must exist in FabricProfile.endpoints"
            )
        if dl.link_id in seen_link_ids:
            raise ProfileValidationError(f"Duplicate DirectedLink.link_id {dl.link_id!r}")
        seen_link_ids.add(dl.link_id)
        if dl.support == "unsupported":
            if _is_numeric_zero(dl.sustained_GBps) or _is_numeric_zero(dl.certified_max_GBps):
                raise ProfileValidationError(f"{lpath} is unsupported and must not encode 0 GB/s throughput")
            if dl.sustained_GBps is not None or dl.certified_max_GBps is not None:
                raise ProfileValidationError(f"{lpath} is unsupported so bandwidth fields must be None")
        if dl.status in {"unknown", "invalid"}:
            if dl.alpha_us is not None or dl.sustained_GBps is not None or dl.certified_max_GBps is not None:
                raise ProfileValidationError(f"{lpath} with status={dl.status!r} must have None metrics")
            if not isinstance(dl.reason, str) or not dl.reason.strip():
                raise ProfileValidationError(f"{lpath} with status={dl.status!r} requires a non-empty reason")
        else:
            if dl.certified_max_GBps is not None and dl.certified_max_GBps <= 0:
                raise ProfileValidationError(f"{lpath}.certified_max_GBps must be > 0")
            if dl.sustained_GBps is not None and dl.sustained_GBps <= 0:
                raise ProfileValidationError(f"{lpath}.sustained_GBps must be > 0")
        for dom_id in dl.domain_ids:
            if domain_ids_defined and dom_id not in domain_ids_defined:
                raise ProfileValidationError(f"{lpath} references undefined contention domain {dom_id!r}")
        for eid in dl.evidence_ids:
            collected_eids.append((lpath, eid))

    seen_modes: Set[str] = set()
    for idx, tm in enumerate(profile.transport_modes):
        mpath = f"transport_modes[{idx}]"
        if not tm.mode_id.strip() or tm.mode_id in seen_modes:
            raise ProfileValidationError(f"{mpath}.mode_id must be non-empty and unique")
        seen_modes.add(tm.mode_id)
        if tm.support == "unsupported":
            if _is_numeric_zero(tm.sustained_GBps):
                raise ProfileValidationError(f"{mpath} is unsupported and must never serialize 0 throughput")
            if tm.sustained_GBps is not None:
                raise ProfileValidationError(f"{mpath} is unsupported so sustained_GBps must be None")
        if tm.status in {"unknown", "invalid"}:
            if tm.alpha_us is not None or tm.sustained_GBps is not None:
                raise ProfileValidationError(f"{mpath} with status={tm.status!r} must have None metrics")
            if not isinstance(tm.reason, str) or not tm.reason.strip():
                raise ProfileValidationError(f"{mpath} with status={tm.status!r} requires a non-empty reason")
        for eid in tm.evidence_ids:
            collected_eids.append((mpath, eid))

    _inspect_nested_payload(profile.routing_options, "routing_options", collected_eids)

    for k, ev in profile.measured_service_curves.items():
        _validate_evidence_value(ev, f"measured_service_curves.{k}", collected_eids)
    for k, ev in profile.certified_capacity_limits.items():
        _validate_evidence_value(ev, f"certified_capacity_limits.{k}", collected_eids)

    replay_audit = audit_fabric_certified_capacity_replay(profile)
    if replay_audit["violations"]:
        first = replay_audit["violations"][0]
        raise ProfileValidationError(
            f"FabricProfile certified capacity violated by measured workload replay "
            f"({replay_audit['violation_count']} violation(s); first: {first['summary']})"
        )

    if archive is not None:
        _verify_evidence_ids_against_archive(collected_eids, profile.evidence_archive, archive)


def audit_fabric_certified_capacity_replay(
    profile: FabricProfile,
    *,
    rel_tol: float = 1e-5,
) -> dict[str, Any]:
    """Replay all measured transfers, multi-peer fan-out/in, and striped flows against declared strict capacities."""
    link_by_id: dict[str, DirectedLink] = {dl.link_id: dl for dl in profile.directed_links}
    cd_members: dict[str, Set[str]] = {
        cd.domain_id: set(cd.member_links) for cd in profile.contention_domains
    }
    violations: List[dict[str, Any]] = []
    checks_evaluated = 0

    def _check_ceiling(
        *,
        kind: str,
        constraint_id: str,
        observed_gbps: float,
        certified_gbps: float,
        workload: str,
    ) -> None:
        nonlocal checks_evaluated
        checks_evaluated += 1
        if observed_gbps > certified_gbps * (1.0 + rel_tol):
            violations.append(
                {
                    "kind": kind,
                    "constraint_id": constraint_id,
                    "observed_gbps": round(observed_gbps, 6),
                    "certified_gbps": round(certified_gbps, 6),
                    "workload": workload,
                    "summary": (
                        f"{kind} {constraint_id!r} certified={certified_gbps:.6f} GB/s "
                        f"< observed={observed_gbps:.6f} GB/s in {workload}"
                    ),
                }
            )

    for dl in profile.directed_links:
        if dl.certified_max_GBps is not None and dl.sustained_GBps is not None:
            _check_ceiling(
                kind="directed_link",
                constraint_id=dl.link_id,
                observed_gbps=float(dl.sustained_GBps),
                certified_gbps=float(dl.certified_max_GBps),
                workload=f"directed_link_sustained({dl.link_id})",
            )

    for cd in profile.contention_domains:
        if cd.certified_capacity_GBps is None:
            continue
        cert_cap = float(cd.certified_capacity_GBps)
        if cd.sustained_capacity_GBps is not None:
            _check_ceiling(
                kind="contention_domain",
                constraint_id=cd.domain_id,
                observed_gbps=float(cd.sustained_capacity_GBps),
                certified_gbps=cert_cap,
                workload=f"domain_sustained({cd.domain_id})",
            )
        for lid in cd.member_links:
            dl_m = link_by_id.get(lid)
            if dl_m is not None and dl_m.sustained_GBps is not None:
                w = float(cd.incidence_weights.get(lid, 1.0))
                _check_ceiling(
                    kind="contention_domain",
                    constraint_id=cd.domain_id,
                    observed_gbps=w * float(dl_m.sustained_GBps),
                    certified_gbps=cert_cap,
                    workload=f"member_link_sustained({lid})",
                )

    n_ep = len(profile.endpoints)
    n_pairs = n_ep * (n_ep - 1)

    for curve_key, ev in sorted(profile.measured_service_curves.items()):
        if not isinstance(ev.value, CurvePayload):
            continue
        for r_idx, row in enumerate(ev.value.rows):
            if not isinstance(row, Mapping):
                continue
            wlabel = f"{curve_key}.rows[{r_idx}]"

            # 1. Directed pairwise rows
            if "src" in row and "dst" in row:
                lid = f"{row['src']}->{row['dst']}"
                obs_bw: Optional[float] = None
                if isinstance(row.get("bandwidth_gbps"), (int, float)):
                    obs_bw = float(row["bandwidth_gbps"])
                elif isinstance(row.get("bandwidth"), (int, float)):
                    obs_bw = float(row["bandwidth"])
                elif (
                    isinstance(row.get("message_bytes"), (int, float))
                    and isinstance(row.get("median_us"), (int, float))
                    and float(row["median_us"]) > 0.0
                ):
                    obs_bw = float(row["message_bytes"]) / (float(row["median_us"]) * 1e3)

                if obs_bw is not None:
                    dl_hit = link_by_id.get(lid)
                    if dl_hit is not None and dl_hit.certified_max_GBps is not None:
                        _check_ceiling(
                            kind="directed_link",
                            constraint_id=lid,
                            observed_gbps=obs_bw,
                            certified_gbps=float(dl_hit.certified_max_GBps),
                            workload=wlabel,
                        )
                    for cd in profile.contention_domains:
                        if cd.certified_capacity_GBps is not None and lid in cd_members[cd.domain_id]:
                            w = float(cd.incidence_weights.get(lid, 1.0))
                            _check_ceiling(
                                kind="contention_domain",
                                constraint_id=cd.domain_id,
                                observed_gbps=w * obs_bw,
                                certified_gbps=float(cd.certified_capacity_GBps),
                                workload=wlabel,
                            )

                if isinstance(row.get("duplex_gbps"), (int, float)):
                    dup_bw = float(row["duplex_gbps"])
                    rev_lid = f"{row['dst']}->{row['src']}"
                    dl_f = link_by_id.get(lid)
                    dl_r = link_by_id.get(rev_lid)
                    if (
                        dl_f is not None
                        and dl_r is not None
                        and dl_f.certified_max_GBps is not None
                        and dl_r.certified_max_GBps is not None
                    ):
                        _check_ceiling(
                            kind="bidirectional_pair",
                            constraint_id=f"{lid}<->{rev_lid}",
                            observed_gbps=dup_bw,
                            certified_gbps=float(dl_f.certified_max_GBps) + float(dl_r.certified_max_GBps),
                            workload=wlabel,
                        )
                    for cd in profile.contention_domains:
                        if (
                            cd.certified_capacity_GBps is not None
                            and lid in cd_members[cd.domain_id]
                            and rev_lid in cd_members[cd.domain_id]
                        ):
                            w_min = min(
                                float(cd.incidence_weights.get(lid, 1.0)),
                                float(cd.incidence_weights.get(rev_lid, 1.0)),
                            )
                            _check_ceiling(
                                kind="contention_domain",
                                constraint_id=cd.domain_id,
                                observed_gbps=w_min * dup_bw,
                                certified_gbps=float(cd.certified_capacity_GBps),
                                workload=wlabel,
                            )

            # 2. Multi-peer fan-out / fan-in rows
            if "root" in row:
                root = str(row["root"])
                if isinstance(row.get("aggregate_bout_gbps"), (int, float)):
                    agg_out = float(row["aggregate_bout_gbps"])
                    out_links = [dl.link_id for dl in profile.directed_links if dl.source == root]
                    for cd in profile.contention_domains:
                        if (
                            cd.certified_capacity_GBps is not None
                            and out_links
                            and all(l in cd_members[cd.domain_id] for l in out_links)
                        ):
                            w_min = min(float(cd.incidence_weights.get(l, 1.0)) for l in out_links)
                            _check_ceiling(
                                kind="contention_domain",
                                constraint_id=cd.domain_id,
                                observed_gbps=w_min * agg_out,
                                certified_gbps=float(cd.certified_capacity_GBps),
                                workload=wlabel,
                            )
                if isinstance(row.get("aggregate_bin_gbps"), (int, float)):
                    agg_in = float(row["aggregate_bin_gbps"])
                    in_links = [dl.link_id for dl in profile.directed_links if dl.destination == root]
                    for cd in profile.contention_domains:
                        if (
                            cd.certified_capacity_GBps is not None
                            and in_links
                            and all(l in cd_members[cd.domain_id] for l in in_links)
                        ):
                            w_min = min(float(cd.incidence_weights.get(l, 1.0)) for l in in_links)
                            _check_ceiling(
                                kind="contention_domain",
                                constraint_id=cd.domain_id,
                                observed_gbps=w_min * agg_in,
                                certified_gbps=float(cd.certified_capacity_GBps),
                                workload=wlabel,
                            )

            # 3. Simultaneous all-to-all striped bidirectional TX+RX rows
            has_striped_bytes = (
                isinstance(row.get("per_gpu_tx_bytes"), (int, float))
                and isinstance(row.get("median_us"), (int, float))
                and float(row["median_us"]) > 0.0
            )
            has_striped_agg = isinstance(row.get("cluster_aggregate_tx_gbps"), (int, float))
            if n_ep >= 2 and n_pairs > 0 and (has_striped_bytes or has_striped_agg):
                if has_striped_bytes:
                    bytes_per_link = float(row["per_gpu_tx_bytes"]) / float(n_ep - 1)
                    r_link = bytes_per_link / (float(row["median_us"]) * 1e3)
                else:
                    r_link = float(row["cluster_aggregate_tx_gbps"]) / float(n_pairs)

                for dl in profile.directed_links:
                    if dl.support == "supported" and dl.certified_max_GBps is not None:
                        _check_ceiling(
                            kind="directed_link",
                            constraint_id=dl.link_id,
                            observed_gbps=r_link,
                            certified_gbps=float(dl.certified_max_GBps),
                            workload=wlabel,
                        )
                for cd in profile.contention_domains:
                    if cd.certified_capacity_GBps is not None:
                        active_members = [
                            lid
                            for lid in cd.member_links
                            if lid not in link_by_id or link_by_id[lid].support == "supported"
                        ]
                        dom_load = sum(
                            float(cd.incidence_weights.get(lid, 1.0)) * r_link for lid in active_members
                        )
                        _check_ceiling(
                            kind="contention_domain",
                            constraint_id=cd.domain_id,
                            observed_gbps=dom_load,
                            certified_gbps=float(cd.certified_capacity_GBps),
                            workload=wlabel,
                        )

    return {
        "certified_directed_link_count": sum(
            1 for dl in profile.directed_links if dl.certified_max_GBps is not None
        ),
        "certified_contention_domain_count": sum(
            1 for cd in profile.contention_domains if cd.certified_capacity_GBps is not None
        ),
        "certified_capacity_limit_count": len(profile.certified_capacity_limits),
        "checks_evaluated": checks_evaluated,
        "violation_count": len(violations),
        "violations": violations,
    }


def hardware_profile_to_dict(profile: HardwareProfile) -> dict[str, Any]:
    validate_hardware_profile(profile)
    return profile.to_dict()


def hardware_profile_from_dict(
    data: Mapping[str, Any],
    *,
    archive: Optional[EvidenceLookupArchive] = None,
) -> HardwareProfile:
    if not isinstance(data, Mapping):
        raise ProfileValidationError("HardwareProfile JSON root must be an object")
    required_root = {
        "schema_version",
        "profile_id",
        "target",
        "environment",
        "evidence_archive",
        "core",
    }
    missing = required_root - set(data.keys())
    if missing:
        raise ProfileValidationError(f"HardwareProfile missing root keys: {sorted(missing)}")
    unknown_root = set(data.keys()) - (required_root | {"refinements"})
    if unknown_root:
        raise ProfileValidationError(f"HardwareProfile has unexpected root keys: {sorted(unknown_root)}")

    profile = HardwareProfile(
        schema_version=str(data["schema_version"]),
        profile_id=str(data["profile_id"]),
        target=TargetIdentity.from_dict(data["target"]),
        environment=CaptureEnvironment.from_dict(data["environment"]),
        evidence_archive=ArchiveReference.from_dict(data["evidence_archive"]),
        core={str(k): EvidenceValue.from_dict(v) for k, v in dict(data["core"]).items()},
        refinements=ProfileRefinements.from_dict(data.get("refinements")),
    )
    validate_hardware_profile(profile, archive=archive)
    return profile


def dump_hardware_profile_json(profile: HardwareProfile, *, indent: int = 2) -> str:
    payload = hardware_profile_to_dict(profile)
    return json.dumps(payload, indent=indent, sort_keys=False, allow_nan=False) + "\n"


def load_hardware_profile_json(
    text: str,
    *,
    archive: Optional[EvidenceLookupArchive] = None,
) -> HardwareProfile:
    try:
        raw = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ProfileValidationError(f"Invalid HardwareProfile JSON: {exc}") from exc
    return hardware_profile_from_dict(raw, archive=archive)


def save_hardware_profile(profile: HardwareProfile, path: Union[str, Path]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dump_hardware_profile_json(profile), encoding="utf-8")


def load_hardware_profile(
    path: Union[str, Path],
    *,
    archive: Optional[EvidenceLookupArchive] = None,
) -> HardwareProfile:
    return load_hardware_profile_json(Path(path).read_text(encoding="utf-8"), archive=archive)


def fabric_profile_to_dict(profile: FabricProfile) -> dict[str, Any]:
    validate_fabric_profile(profile)
    return profile.to_dict()


def fabric_profile_from_dict(
    data: Mapping[str, Any],
    *,
    archive: Optional[EvidenceLookupArchive] = None,
) -> FabricProfile:
    if not isinstance(data, Mapping):
        raise ProfileValidationError("FabricProfile JSON root must be an object")
    required_root = {
        "schema_version",
        "profile_id",
        "endpoints",
        "directed_links",
        "contention_domains",
        "routing_options",
        "transport_modes",
        "measured_service_curves",
        "certified_capacity_limits",
        "evidence_archive",
    }
    missing = required_root - set(data.keys())
    if missing:
        raise ProfileValidationError(f"FabricProfile missing root keys: {sorted(missing)}")
    unknown_root = set(data.keys()) - required_root
    if unknown_root:
        raise ProfileValidationError(f"FabricProfile has unexpected root keys: {sorted(unknown_root)}")

    profile = FabricProfile(
        schema_version=str(data["schema_version"]),
        profile_id=str(data["profile_id"]),
        endpoints=tuple(data["endpoints"]),
        directed_links=tuple(DirectedLink.from_dict(x) for x in data["directed_links"]),
        contention_domains=tuple(ContentionDomain.from_dict(x) for x in data["contention_domains"]),
        routing_options=tuple(data["routing_options"]),
        transport_modes=tuple(TransportMode.from_dict(x) for x in data["transport_modes"]),
        measured_service_curves={
            str(k): EvidenceValue.from_dict(v)
            for k, v in dict(data["measured_service_curves"]).items()
        },
        certified_capacity_limits={
            str(k): EvidenceValue.from_dict(v)
            for k, v in dict(data["certified_capacity_limits"]).items()
        },
        evidence_archive=ArchiveReference.from_dict(data["evidence_archive"]),
    )
    validate_fabric_profile(profile, archive=archive)
    return profile


def dump_fabric_profile_json(profile: FabricProfile, *, indent: int = 2) -> str:
    payload = fabric_profile_to_dict(profile)
    return json.dumps(payload, indent=indent, sort_keys=False, allow_nan=False) + "\n"


def load_fabric_profile_json(
    text: str,
    *,
    archive: Optional[EvidenceLookupArchive] = None,
) -> FabricProfile:
    try:
        raw = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ProfileValidationError(f"Invalid FabricProfile JSON: {exc}") from exc
    return fabric_profile_from_dict(raw, archive=archive)


def save_fabric_profile(profile: FabricProfile, path: Union[str, Path]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dump_fabric_profile_json(profile), encoding="utf-8")


def load_fabric_profile(
    path: Union[str, Path],
    *,
    archive: Optional[EvidenceLookupArchive] = None,
) -> FabricProfile:
    return load_fabric_profile_json(Path(path).read_text(encoding="utf-8"), archive=archive)


# ---------------------------------------------------------------------------
# Deterministic Digests, Pre-Indexed CompiledProfile, and Cross-Plan Memo Store
# ---------------------------------------------------------------------------

_P33_COMPILED_FEATURE_VERSION: str = "p33_multiscale_local_linear_ridge_v1_1"

_FREQ_SCALE_TO_GHZ: Mapping[str, float] = MappingProxyType(
    {
        "ghz": 1.0,
        "mhz": 1.0e-3,
        "khz": 1.0e-6,
        "hz": 1.0e-9,
    }
)

_PROFILE_DIGEST_LOCK = threading.RLock()
_PROFILE_DIGEST_BY_ID: Dict[int, Tuple[HardwareProfile, str]] = {}
_CONTEXT_DIGEST_CACHE: Dict[Tuple[Any, ...], str] = {}
_COMPILED_PROFILE_CACHE: Dict[Tuple[str, str], "CompiledProfile"] = {}


def _is_pos_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) > 0.0


def _is_nonneg_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) >= 0.0


def _dedup_str_tuple(items: Iterable[Any]) -> Tuple[str, ...]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _extract_rows_generic(val: Any) -> Tuple[Dict[str, Any], ...]:
    if isinstance(val, CurvePayload):
        axis_names = [str(a["name"]) for a in val.axes]
        output_names = [str(o["name"]) for o in val.outputs]
        raw_rows = val.rows
    elif isinstance(val, Mapping):
        if "rows" in val and isinstance(val["rows"], (list, tuple)):
            axis_names = [str(a["name"]) for a in val.get("axes", ())]
            output_names = [str(o["name"]) for o in val.get("outputs", ())]
            raw_rows = val["rows"]
        else:
            sub = val.get("curve")
            return _extract_rows_generic(sub) if sub is not None else ()
    else:
        return ()

    cols = axis_names + output_names
    rows: List[Dict[str, Any]] = []
    for r in raw_rows:
        if isinstance(r, Mapping):
            rows.append({str(k): v for k, v in r.items()})
        elif isinstance(r, (tuple, list)) and len(r) == len(cols):
            rows.append({cols[idx]: r[idx] for idx in range(len(cols))})
    return tuple(rows)


def _merge_sorted_1d_points(points: Sequence[Tuple[float, float]]) -> Tuple[Tuple[float, float], ...]:
    if not points:
        return ()
    sorted_pts = sorted((float(px), float(py)) for px, py in points)
    merged: List[Tuple[float, float]] = []
    idx = 0
    while idx < len(sorted_pts):
        x0 = sorted_pts[idx][0]
        ys = [sorted_pts[idx][1]]
        idx += 1
        while idx < len(sorted_pts) and math.isclose(sorted_pts[idx][0], x0, rel_tol=1e-12, abs_tol=1e-12):
            ys.append(sorted_pts[idx][1])
            idx += 1
        merged.append((x0, sum(ys) / float(len(ys))))
    return tuple(merged)


def profile_digest(hw: Union[HardwareProfile, "CompiledProfile"]) -> str:
    """Return deterministic SHA-256 hex digest of an immutable `HardwareProfile` payload."""
    if isinstance(hw, CompiledProfile):
        return hw.profile_digest
    if not isinstance(hw, HardwareProfile):
        raise TypeError(f"Expected HardwareProfile or CompiledProfile, got {type(hw).__name__}")

    obj_id = id(hw)
    with _PROFILE_DIGEST_LOCK:
        hit = _PROFILE_DIGEST_BY_ID.get(obj_id)
        if hit is not None and hit[0] is hw:
            return hit[1]

    canonical_json = json.dumps(
        hw.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    with _PROFILE_DIGEST_LOCK:
        if len(_PROFILE_DIGEST_BY_ID) >= 64:
            _PROFILE_DIGEST_BY_ID.clear()
        _PROFILE_DIGEST_BY_ID[obj_id] = (hw, digest)
    return digest


def context_digest(ctx: Any) -> str:
    """Return deterministic SHA-256 hex digest of an `ExecutionContext` or context mapping."""
    if hasattr(ctx, "context_id") and hasattr(ctx, "timing_mode") and hasattr(ctx, "cache_protocol"):
        warm_map = getattr(ctx, "input_l2_warm_bytes", None) or {}
        fast_key = (
            str(ctx.context_id),
            str(ctx.timing_mode),
            str(ctx.cache_protocol),
            getattr(ctx, "workspace_limit_bytes", None),
            getattr(ctx, "batch_amortize_hint", None),
            tuple(sorted((str(k), int(v)) for k, v in warm_map.items())),
        )
        with _PROFILE_DIGEST_LOCK:
            cached = _CONTEXT_DIGEST_CACHE.get(fast_key)
            if cached is not None:
                return cached
        payload = ctx.to_dict() if hasattr(ctx, "to_dict") else dict(ctx)
        canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
        with _PROFILE_DIGEST_LOCK:
            if len(_CONTEXT_DIGEST_CACHE) >= 256:
                _CONTEXT_DIGEST_CACHE.clear()
            _CONTEXT_DIGEST_CACHE[fast_key] = digest
        return digest

    if isinstance(ctx, Mapping):
        canonical_json = json.dumps(_thaw_structure(ctx), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    if hasattr(ctx, "to_dict") and callable(ctx.to_dict):
        canonical_json = json.dumps(ctx.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    raise TypeError(f"Unsupported context type for context_digest: {type(ctx).__name__}")


class _FrozenList(tuple):
    """Internal immutable marker tuple preserving original `list` container type on memo thaw."""


_PURE_IMMUTABLE_DATACLASS_NAMES: frozenset[str] = frozenset(
    {
        "GridPlan",
        "LiveValueEstimate",
        "InstructionGroup",
        "MemoryAccess",
        "DependencyEdge",
        "LoopPhase",
        "KernelPlan",
        "ResidencyResult",
        "CtaTaskMapping",
        "AccessAddressRelation",
        "TemporaryAllocation",
    }
)


def _is_already_frozen_leaf(x: Any) -> bool:
    return (
        x is None
        or isinstance(x, (int, float, str, bool, frozenset, _FrozenList))
        or type(x).__name__ in _PURE_IMMUTABLE_DATACLASS_NAMES
    )


def _freeze_memo_item(val: Any) -> Tuple[Any, bool]:
    """Recursively freeze mutable containers into immutable structures for `ProfileMemoStore`."""
    if val is None or isinstance(val, (int, float, str, bool, frozenset)):
        return val, False
    if isinstance(val, _FrozenList):
        return val, True
    if type(val).__name__ in _PURE_IMMUTABLE_DATACLASS_NAMES:
        return val, False
    if isinstance(val, tuple):
        if all(_is_already_frozen_leaf(x) for x in val):
            any_fl = any(isinstance(x, _FrozenList) for x in val)
            return val, any_fl
        frozen_elems: List[Any] = []
        any_thaw = False
        for x in val:
            fx, nt = _freeze_memo_item(x)
            frozen_elems.append(fx)
            if nt:
                any_thaw = True
        return tuple(frozen_elems), any_thaw
    if isinstance(val, list):
        frozen_list_elems = [_freeze_memo_item(x)[0] for x in val]
        return _FrozenList(frozen_list_elems), True
    if isinstance(val, MappingProxyType):
        if all(_is_already_frozen_leaf(v) for v in val.values()):
            return val, True
        frozen_mp = {k: _freeze_memo_item(v)[0] for k, v in val.items()}
        return MappingProxyType(frozen_mp), True
    if isinstance(val, dict):
        frozen_dict = {
            k: (v if (v is None or isinstance(v, (int, float, str, bool, frozenset, _FrozenList)) or type(v).__name__ in _PURE_IMMUTABLE_DATACLASS_NAMES) else _freeze_memo_item(v)[0])
            for k, v in val.items()
        }
        return MappingProxyType(frozen_dict), True
    if isinstance(val, set):
        return frozenset(_freeze_memo_item(x)[0] for x in val), True
    if isinstance(val, frozenset):
        return val, False
    if isinstance(val, np.ndarray):
        arr = val.copy()
        arr.flags.writeable = False
        return arr, False
    # Handle ServiceEstimate / _FastMemoryEstimate or frozen dataclasses carrying mutable dicts/lists
    if hasattr(val, "alternatives") and hasattr(val, "resource_demands") and hasattr(val, "time_ns"):
        f_dem, _ = _freeze_memo_item(val.resource_demands)
        f_alt, alt_nt = _freeze_memo_item(val.alternatives)
        if hasattr(val, "__dataclass_fields__"):
            return replace(val, resource_demands=f_dem, alternatives=f_alt), bool(alt_nt)
        cls_v = type(val)
        frozen_obj = cls_v(
            time_ns=val.time_ns,
            byte_basis=val.byte_basis,
            timing_scope=val.timing_scope,
            includes_launch=val.includes_launch,
            includes_transaction_loss=val.includes_transaction_loss,
            includes_concurrency_loss=val.includes_concurrency_loss,
            includes_compute_overlap=val.includes_compute_overlap,
            resource_demands=f_dem,
            evidence_ids=tuple(val.evidence_ids),
            coverage_status=val.coverage_status,
            alternatives=f_alt,
        )
        return frozen_obj, True
    if hasattr(val, "__dataclass_fields__"):
        updates: Dict[str, Any] = {}
        any_dc_thaw = False
        for fname in val.__dataclass_fields__:
            fval = getattr(val, fname)
            ffval, fnt = _freeze_memo_item(fval)
            if fnt:
                any_dc_thaw = True
            if ffval is not fval:
                updates[fname] = ffval
        if updates:
            return replace(val, **updates), any_dc_thaw
        return val, any_dc_thaw
    return copy.deepcopy(val), True


def _thaw_memo_item(val: Any) -> Any:
    """Materialize independent mutable containers from deeply frozen memo structures."""
    if val is None or isinstance(val, (int, float, str, bool, frozenset, np.ndarray)):
        return val
    if isinstance(val, _FrozenList):
        return [_thaw_memo_item(x) for x in val]
    if isinstance(val, tuple):
        return tuple(_thaw_memo_item(x) for x in val)
    if isinstance(val, MappingProxyType):
        return {k: _thaw_memo_item(v) for k, v in val.items()}
    if isinstance(val, dict):
        return {k: _thaw_memo_item(v) for k, v in val.items()}
    if hasattr(val, "alternatives") and hasattr(val, "resource_demands") and hasattr(val, "time_ns"):
        t_alt = _thaw_memo_item(val.alternatives)
        if hasattr(val, "__dataclass_fields__"):
            return replace(val, alternatives=t_alt)
        cls_v = type(val)
        return cls_v(
            time_ns=val.time_ns,
            byte_basis=val.byte_basis,
            timing_scope=val.timing_scope,
            includes_launch=val.includes_launch,
            includes_transaction_loss=val.includes_transaction_loss,
            includes_concurrency_loss=val.includes_concurrency_loss,
            includes_compute_overlap=val.includes_compute_overlap,
            resource_demands=dict(val.resource_demands),
            evidence_ids=tuple(val.evidence_ids),
            coverage_status=val.coverage_status,
            alternatives=t_alt,
        )
    if hasattr(val, "__dataclass_fields__"):
        updates: Dict[str, Any] = {}
        for fname in val.__dataclass_fields__:
            fval = getattr(val, fname)
            tfval = _thaw_memo_item(fval)
            if tfval is not fval:
                updates[fname] = tfval
        return replace(val, **updates) if updates else val
    return copy.deepcopy(val)


class _ImmutableMemoNamespace:
    """Bounded thread-safe memo namespace storing only deeply frozen values and returning unaliased copies."""

    def __init__(self, lock: threading.RLock, max_entries: int) -> None:
        self._lock = lock
        self._max_entries = max_entries
        self._data: Dict[Tuple[Any, ...], Tuple[Any, bool]] = {}

    def get(self, key: Tuple[Any, ...], default: Any = None) -> Any:
        with self._lock:
            entry = self._data.get(key)
        if entry is None:
            return default
        frozen_val, needs_thaw = entry
        return _thaw_memo_item(frozen_val) if needs_thaw else frozen_val

    def get_readonly(self, key: Tuple[Any, ...], default: Any = None) -> Any:
        with self._lock:
            entry = self._data.get(key)
        if entry is None:
            return default
        return entry[0]

    def put(self, key: Tuple[Any, ...], value: Any) -> Any:
        frozen_val, needs_thaw = _freeze_memo_item(value)
        with self._lock:
            if len(self._data) >= self._max_entries:
                self._data.clear()
            self._data[key] = (frozen_val, needs_thaw)
        return _thaw_memo_item(frozen_val) if needs_thaw else frozen_val

    def put_readonly(self, key: Tuple[Any, ...], value: Any) -> Any:
        frozen_val, needs_thaw = _freeze_memo_item(value)
        with self._lock:
            if len(self._data) >= self._max_entries:
                self._data.clear()
            self._data[key] = (frozen_val, needs_thaw)
        return frozen_val

    def __getitem__(self, key: Tuple[Any, ...]) -> Any:
        with self._lock:
            entry = self._data[key]
        frozen_val, needs_thaw = entry
        return _thaw_memo_item(frozen_val) if needs_thaw else frozen_val

    def __setitem__(self, key: Tuple[Any, ...], value: Any) -> None:
        self.put(key, value)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


class ProfileMemoStore:
    """Thread-safe bounded cross-plan memoization store with immutable internal storage."""

    def __init__(self, max_entries_per_namespace: int = 16384) -> None:
        self._max_entries = max(256, int(max_entries_per_namespace))
        self._lock = threading.RLock()
        self.p33 = _ImmutableMemoNamespace(self._lock, self._max_entries)
        self.p31 = _ImmutableMemoNamespace(self._lock, self._max_entries)
        self.p30 = _ImmutableMemoNamespace(self._lock, self._max_entries)
        self.p32 = _ImmutableMemoNamespace(self._lock, self._max_entries)
        self.dispersion = _ImmutableMemoNamespace(self._lock, self._max_entries)
        self.transactions = _ImmutableMemoNamespace(self._lock, self._max_entries)
        self.residency = _ImmutableMemoNamespace(self._lock, self._max_entries)
        self.compute_phase = _ImmutableMemoNamespace(self._lock, self._max_entries)
        self.memory_phase = _ImmutableMemoNamespace(self._lock, self._max_entries)
        self.phase_schedule = _ImmutableMemoNamespace(self._lock, self._max_entries)
        self.staged_mode = _ImmutableMemoNamespace(self._lock, self._max_entries)
        self.kernel_eval = _ImmutableMemoNamespace(self._lock, self._max_entries)
        self.grid_dispatch = _ImmutableMemoNamespace(self._lock, self._max_entries)

    def get(self, namespace_dict: Any, key: Tuple[Any, ...]) -> Any:
        if isinstance(namespace_dict, _ImmutableMemoNamespace):
            return namespace_dict.get(key)
        entry = namespace_dict.get(key)
        return _thaw_memo_item(entry) if entry is not None else None

    def get_readonly(self, namespace_dict: Any, key: Tuple[Any, ...]) -> Any:
        if isinstance(namespace_dict, _ImmutableMemoNamespace):
            return namespace_dict.get_readonly(key)
        return namespace_dict.get(key)

    def put(self, namespace_dict: Any, key: Tuple[Any, ...], value: Any) -> Any:
        if isinstance(namespace_dict, _ImmutableMemoNamespace):
            return namespace_dict.put(key, value)
        frozen_val, needs_thaw = _freeze_memo_item(value)
        with self._lock:
            if len(namespace_dict) >= self._max_entries:
                namespace_dict.clear()
            namespace_dict[key] = frozen_val
        return _thaw_memo_item(frozen_val) if needs_thaw else frozen_val

    def put_readonly(self, namespace_dict: Any, key: Tuple[Any, ...], value: Any) -> Any:
        if isinstance(namespace_dict, _ImmutableMemoNamespace):
            return namespace_dict.put_readonly(key, value)
        frozen_val, _ = _freeze_memo_item(value)
        with self._lock:
            if len(namespace_dict) >= self._max_entries:
                namespace_dict.clear()
            namespace_dict[key] = frozen_val
        return frozen_val


def _readonly_f64(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).copy()
    out.flags.writeable = False
    return out


def _p33_raw_feature_row(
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


@dataclass(frozen=True)
class CompiledP33Surface:
    """Pre-normalized FP64 NumPy matrices for P33 local-linear ridge grouped by `working_set_mode`."""

    feature_version: str
    dim: int
    hc: float
    hl: float
    ridge: float
    weight_eps: float
    intercept_eps: float
    inv_2hc2: float
    inv_2hl2: float
    means: np.ndarray
    stds: np.ndarray
    means_tuple: Tuple[float, ...]
    stds_tuple: Tuple[float, ...]
    z_rest_by_mode: Mapping[str, np.ndarray]
    y_by_mode: Mapping[str, np.ndarray]
    raw_bw_by_mode: Mapping[str, np.ndarray]
    global_indices_by_mode: Mapping[str, Tuple[int, ...]]
    z_tr: Tuple[Tuple[float, ...], ...]
    y_tr: Tuple[float, ...]
    raw_bw_tr: Tuple[float, ...]
    extrapolation_policy: str
    supported_modes: FrozenSet[str]
    useful_bytes_range: Tuple[float, float]
    active_waves_range: Tuple[float, float]
    load_groups_range: Tuple[float, float]
    cta_span_range: Tuple[float, float]
    row_pitch_range: Tuple[float, float]
    axis_bounds: Mapping[str, Tuple[float, float]]
    evidence_ids: Tuple[str, ...]

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            val = getattr(self, key)
            if key == "means":
                return self.means_tuple
            if key == "stds":
                return self.stds_tuple
            return val
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


@dataclass(frozen=True)
class CompiledGraphReplayModel(AbcMapping):
    """Immutable compiled graph-replay residual model with strict topology, mode, and log2 knot discipline."""

    allowed_topologies: FrozenSet[str]
    multi_stream_dag_authorized: bool
    knots_by_mode: Mapping[str, Tuple[Mapping[str, Any], ...]]
    work_modes: Tuple[str, ...]
    node_range_by_mode: Mapping[str, Tuple[int, int]]
    evidence_ids: Tuple[str, ...]
    raw_data: Mapping[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.raw_data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.raw_data)

    def __len__(self) -> int:
        return len(self.raw_data)

    def __contains__(self, key: object) -> bool:
        return key in self.raw_data

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw_data.get(key, default)

    def query_response(
        self,
        node_count: int,
        *,
        work_mode: Optional[str] = None,
        topology: str = "serial_chain",
    ) -> Tuple[Optional[float], str, Optional[str]]:
        """Evaluate piecewise-linear log2(node_count) replay residual (`delta_replay_over_physical_us`).

        Returns `(delta_us, coverage_status, matched_work_mode)`. Returns `(None, reason, mode)`
        whenever `topology` is not in `allowed_topologies`, `work_mode` is unsupported, or
        `node_count` falls outside the covered calibration knot interval `[min_n, max_n]`.
        """
        if isinstance(node_count, bool) or not isinstance(node_count, int) or node_count < 1:
            return None, "invalid_graph_node_count", None

        norm_topo = str(topology or "").strip().lower()
        if not norm_topo or norm_topo not in self.allowed_topologies:
            return None, "unsupported_graph_topology", None
        if norm_topo != "serial_chain" and not self.multi_stream_dag_authorized and norm_topo not in self.allowed_topologies:
            return None, "unsupported_graph_topology", None

        matched_mode: Optional[str] = None
        if work_mode is not None:
            wm_q = str(work_mode).strip().lower()
            if wm_q in self.knots_by_mode:
                matched_mode = wm_q
            elif len(self.knots_by_mode) == 1 and "default" in self.knots_by_mode:
                matched_mode = "default"
            else:
                return None, "unsupported_graph_work_mode", None
        else:
            if "work_bearing" in self.knots_by_mode:
                matched_mode = "work_bearing"
            elif "default" in self.knots_by_mode:
                matched_mode = "default"
            elif self.work_modes:
                matched_mode = self.work_modes[0]
            else:
                return None, "unmeasured_graph_replay", None

        knots = self.knots_by_mode.get(matched_mode, ())
        if not knots:
            return None, "unmeasured_graph_replay", matched_mode

        min_n, max_n = self.node_range_by_mode[matched_mode]
        if node_count < min_n or node_count > max_n:
            return None, "out_of_coverage_graph_node_count", matched_mode

        for k_entry in knots:
            if int(k_entry["node_count"]) == node_count:
                return max(0.0, float(k_entry["delta_replay_us"])), "measured", matched_mode

        lq = math.log2(float(node_count))
        for idx in range(len(knots) - 1):
            k0 = knots[idx]
            k1 = knots[idx + 1]
            n0 = int(k0["node_count"])
            n1 = int(k1["node_count"])
            if n0 <= node_count <= n1:
                l0 = float(k0["log2_node_count"])
                l1 = float(k1["log2_node_count"])
                span = l1 - l0
                t = ((lq - l0) / span) if span > 1e-15 else 0.0
                d0 = float(k0["delta_replay_us"])
                d1 = float(k1["delta_replay_us"])
                delta = (1.0 - t) * d0 + t * d1
                return max(0.0, delta), "interpolated", matched_mode

        return None, "out_of_coverage_graph_node_count", matched_mode

    def query_delta_us(
        self,
        node_count: int,
        *,
        work_mode: Optional[str] = None,
        topology: str = "serial_chain",
    ) -> Optional[float]:
        """Convenience wrapper returning `delta_replay_over_physical_us` or `None` when out of scope."""
        delta_us, _, _ = self.query_response(node_count, work_mode=work_mode, topology=topology)
        return delta_us

    def calibrated_body_per_node_us(self, work_mode: str, node_count: int) -> Optional[float]:
        """Return calibrated pure physical body per node (`us`) at `node_count` when recorded."""
        wm = str(work_mode).strip().lower()
        knots = self.knots_by_mode.get(wm)
        if not knots:
            return None
        pts: List[Tuple[float, float]] = []
        for k_entry in knots:
            phys = k_entry.get("physical_dag_pure_device_us")
            nc = int(k_entry["node_count"])
            if _is_nonneg_num(phys) and nc >= 1:
                pts.append((float(k_entry["log2_node_count"]), float(phys) / float(nc)))
        if not pts:
            return None
        lq = math.log2(float(max(1, node_count)))
        if lq <= pts[0][0] or len(pts) == 1:
            return pts[0][1]
        if lq >= pts[-1][0]:
            return pts[-1][1]
        for idx in range(len(pts) - 1):
            l0, v0 = pts[idx]
            l1, v1 = pts[idx + 1]
            if l0 <= lq <= l1:
                t = ((lq - l0) / (l1 - l0)) if (l1 - l0) > 1e-15 else 0.0
                return (1.0 - t) * v0 + t * v1
        return pts[-1][1]


def _eval_log2_survival_curve(pts: Sequence[Tuple[float, float]], competing_bytes: float) -> float:
    if not pts or competing_bytes <= 0.0:
        return 1.0
    x0, y0 = pts[0]
    if competing_bytes < x0:
        val = 1.0 + (competing_bytes / max(1.0, x0)) * (y0 - 1.0)
        return min(1.0, max(0.0, val))
    if competing_bytes >= pts[-1][0]:
        return min(1.0, max(0.0, pts[-1][1]))
    lq = math.log2(competing_bytes)
    for idx in range(len(pts) - 1):
        xa, ya = pts[idx]
        xb, yb = pts[idx + 1]
        if xa <= competing_bytes <= xb:
            if abs(xb - xa) <= 1e-12:
                return min(1.0, max(0.0, ya))
            la = math.log2(max(1.0, xa))
            lb = math.log2(max(1.0, xb))
            span = lb - la
            t = ((lq - la) / span) if span > 1e-15 else 0.0
            return min(1.0, max(0.0, (1.0 - t) * ya + t * yb))
    return min(1.0, max(0.0, pts[-1][1]))


@dataclass(frozen=True)
class CompiledP34Survival:
    """Immutable P34-A empirical L2 residency survival curves across all 4 `(concurrency, pattern)` regimes."""

    curves_by_regime: Mapping[str, Tuple[Tuple[float, float], ...]]
    monotone_curves_by_regime: Mapping[str, Tuple[Tuple[float, float], ...]]
    central_monotone_envelope: Tuple[Tuple[float, float], ...]
    spread_envelope: Tuple[Tuple[float, float, float], ...]
    raw_observations: Tuple[Mapping[str, Any], ...]
    knees_by_regime: Mapping[str, Mapping[str, Any]]
    inferred_survival_50pct_knee_bytes: Optional[float]
    target_arena_bytes: Optional[int]
    target_touched_bytes: Optional[int]
    evidence_ids: Tuple[str, ...]

    def query_survival(
        self,
        competing_bytes: float,
        concurrency: Optional[str] = None,
        pattern: Optional[str] = None,
    ) -> Tuple[float, float, float]:
        """Return `(p_central, p_low, p_high)` in `[0.0, 1.0]` for intervening competing footprint `competing_bytes`."""
        if isinstance(competing_bytes, bool) or not isinstance(competing_bytes, (int, float)):
            raise TypeError(f"competing_bytes must be numeric, got {type(competing_bytes).__name__}")
        d_val = float(competing_bytes)
        if not math.isfinite(d_val) or d_val < 0.0:
            raise ValueError(f"competing_bytes must be finite and >= 0, got {competing_bytes!r}")
        if d_val <= 0.0:
            return 1.0, 1.0, 1.0

        conc_q = str(concurrency).strip().lower() if concurrency is not None else None
        pat_q = str(pattern).strip().lower() if pattern is not None else None

        matched_keys: List[str] = []
        for rk in self.curves_by_regime:
            parts = rk.split("_", 1)
            r_conc = parts[0] if parts else ""
            r_pat = parts[1] if len(parts) > 1 else ""
            if conc_q is not None and r_conc != conc_q:
                continue
            if pat_q is not None and r_pat != pat_q:
                continue
            matched_keys.append(rk)

        if not matched_keys:
            raise ValueError(
                f"Unrecognized P34-A survival regime concurrency={concurrency!r}, pattern={pattern!r}; "
                f"available={sorted(self.curves_by_regime.keys())}"
            )

        raw_vals = [_eval_log2_survival_curve(self.curves_by_regime[rk], d_val) for rk in matched_keys]
        mono_vals = [_eval_log2_survival_curve(self.monotone_curves_by_regime[rk], d_val) for rk in matched_keys]

        if conc_q is None and pat_q is None and self.central_monotone_envelope:
            p_central = _eval_log2_survival_curve(self.central_monotone_envelope, d_val)
        else:
            s_mono = sorted(mono_vals)
            mid = len(s_mono) // 2
            p_central = s_mono[mid] if (len(s_mono) % 2 == 1) else 0.5 * (s_mono[mid - 1] + s_mono[mid])

        p_low = min(1.0, max(0.0, min(min(raw_vals), p_central)))
        p_high = min(1.0, max(0.0, max(max(raw_vals), p_central)))
        p_central = min(p_high, max(p_low, p_central))
        return p_central, p_low, p_high


@dataclass(frozen=True)
class CompiledP34Delivery:
    """Immutable P34-B shared-block L2 delivery lookup table built exclusively from calibration rows."""

    calibration_row_count: int
    exact_table: Mapping[Tuple[str, str, int, str, int, int, str], Tuple[float, float]]
    slices_table: Mapping[Tuple[str, str, int, str, str], Mapping[str, Any]]
    calibrated_movements: FrozenSet[str]
    calibrated_layouts_by_movement: Mapping[str, FrozenSet[str]]
    calibrated_progress_by_ml: Mapping[Tuple[str, str], FrozenSet[str]]
    calibrated_row_spans: Tuple[int, ...]
    row_span_range: Tuple[int, int]
    working_set_range: Tuple[int, int]
    ctas_per_cu_range: Tuple[int, int]
    occupancy_by_ctas_per_cu: Mapping[int, str]
    ctas_per_cu_by_occupancy: Mapping[str, int]
    threads_per_cta_range: Tuple[int, int]
    sharing_range_by_occupancy: Mapping[str, Tuple[int, int]]
    peak_pitched_direct_useful_gbps: Optional[float]
    peak_overall_cal_useful_gbps: Optional[float]
    peak_overall_cal_sector_gbps: Optional[float]
    evidence_ids: Tuple[str, ...]
    addendum_calibration_row_count: int = 0
    addendum_cells: Mapping[Tuple[int, int, str, str, int, str], Tuple[float, float, int, float]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    addendum_threads: Tuple[int, ...] = ()
    addendum_ctas_per_cu: Tuple[int, ...] = ()
    addendum_movements: FrozenSet[str] = frozenset()
    addendum_layouts_by_movement: Mapping[str, FrozenSet[str]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    addendum_row_spans: Tuple[int, ...] = ()
    addendum_ws_range: Tuple[int, int] = (0, 0)
    addendum_max_sharing_by_ctas: Mapping[int, int] = field(
        default_factory=lambda: MappingProxyType({})
    )
    addendum_ctas_by_occupancy: Mapping[str, int] = field(
        default_factory=lambda: MappingProxyType({})
    )

    @property
    def total_calibration_row_count(self) -> int:
        return self.calibration_row_count + self.addendum_calibration_row_count

    def _normalize_movement(self, movement_route: str, staging_depth: Optional[int]) -> Optional[str]:
        m_low = str(movement_route or "").strip().lower()
        if m_low in ("direct_global", "direct_register", "direct"):
            if staging_depth not in (None, 0):
                return None
            cand = "direct_global"
        elif m_low in ("staged_shared", "async_global_to_shared", "async_staged_d2"):
            # The calibration used a double buffer. Deeper pipelines have
            # different residency and synchronization costs.
            if staging_depth not in (None, 2):
                return None
            cand = "staged_shared"
        elif m_low in ("sync_global_to_shared", "shared_stage", "sync_staged_d1"):
            return None
        else:
            cand = m_low
        return cand if cand in self.calibrated_movements else None

    def _normalize_addendum_movement(self, movement_route: str, staging_depth: Optional[int]) -> Optional[str]:
        m_low = str(movement_route or "").strip().lower()
        if m_low in ("direct_global", "direct_register", "direct"):
            if staging_depth not in (None, 0):
                return None
            cand = "direct_global"
        elif m_low in ("sync_staged_d1", "sync_global_to_shared", "shared_stage"):
            if staging_depth not in (None, 1):
                return None
            cand = "sync_staged_d1"
        elif m_low == "staged_shared":
            if staging_depth == 1:
                cand = "sync_staged_d1"
            elif staging_depth in (None, 2):
                cand = "async_staged_d2"
            else:
                return None
        elif m_low in ("async_staged_d2", "async_global_to_shared"):
            if staging_depth not in (None, 2):
                return None
            cand = "async_staged_d2"
        else:
            cand = m_low
        return cand if cand in self.addendum_movements else None

    def _normalize_addendum_layout(self, pitch_layout: str, add_mov: str) -> Optional[str]:
        l_raw = str(pitch_layout or "").strip()
        l_low = l_raw.lower()
        avail = self.addendum_layouts_by_movement.get(add_mov, frozenset())
        if l_raw in avail:
            return l_raw
        if l_low in ("pitched_8192b", "pitched"):
            for cand_l in avail:
                if cand_l.lower().startswith("pitched"):
                    return cand_l
        if l_low in ("packed_aligned", "packed", "contiguous"):
            if "packed_aligned" in avail:
                return "packed_aligned"
        return None

    def _eval_addendum_mode_cell(
        self,
        t_c: int,
        c_c: int,
        add_mov: str,
        add_lay: str,
        sp_c: int,
        sh_mode: str,
    ) -> Optional[Tuple[float, float, int, bool]]:
        key = (t_c, c_c, add_mov, add_lay, sp_c, sh_mode)
        direct = self.addendum_cells.get(key)
        if direct is not None:
            return direct[0], direct[1], direct[2], True

        # Anchored factorial log-rate estimate exclusively from addendum calibration cells (zero holdout leakage)
        cal_sps = [
            s
            for s in self.addendum_row_spans
            if (t_c, c_c, add_mov, add_lay, s, sh_mode) in self.addendum_cells
        ]
        if not cal_sps:
            return None
        if len(cal_sps) >= 2 and cal_sps[0] < sp_c < cal_sps[-1]:
            s_lo = max(s for s in cal_sps if s < sp_c)
            s_hi = min(s for s in cal_sps if s > sp_c)
            c_lo = self.addendum_cells[(t_c, c_c, add_mov, add_lay, s_lo, sh_mode)]
            c_hi = self.addendum_cells[(t_c, c_c, add_mov, add_lay, s_hi, sh_mode)]
            alpha = (math.log2(float(sp_c)) - math.log2(float(s_lo))) / (
                math.log2(float(s_hi)) - math.log2(float(s_lo))
            )
            base_ln_u = (1.0 - alpha) * math.log(max(1e-9, c_lo[0])) + alpha * math.log(max(1e-9, c_hi[0]))
            base_ln_s = (1.0 - alpha) * math.log(max(1e-9, c_lo[1])) + alpha * math.log(max(1e-9, c_hi[1]))
            curv_u_list: List[Tuple[float, float]] = []
            curv_s_list: List[Tuple[float, float]] = []
            for t2 in self.addendum_threads:
                for c2 in self.addendum_ctas_per_cu:
                    k_mid = (t2, c2, add_mov, add_lay, sp_c, sh_mode)
                    k_lo2 = (t2, c2, add_mov, add_lay, s_lo, sh_mode)
                    k_hi2 = (t2, c2, add_mov, add_lay, s_hi, sh_mode)
                    if k_mid in self.addendum_cells and k_lo2 in self.addendum_cells and k_hi2 in self.addendum_cells:
                        wt = 2.0 if c2 == c_c else 1.0
                        ref_u = (1.0 - alpha) * math.log(max(1e-9, self.addendum_cells[k_lo2][0])) + alpha * math.log(
                            max(1e-9, self.addendum_cells[k_hi2][0])
                        )
                        ref_s = (1.0 - alpha) * math.log(max(1e-9, self.addendum_cells[k_lo2][1])) + alpha * math.log(
                            max(1e-9, self.addendum_cells[k_hi2][1])
                        )
                        curv_u_list.append((wt, math.log(max(1e-9, self.addendum_cells[k_mid][0])) - ref_u))
                        curv_s_list.append((wt, math.log(max(1e-9, self.addendum_cells[k_mid][1])) - ref_s))
            du = (
                sum(w * v for w, v in curv_u_list) / sum(w for w, _ in curv_u_list)
                if curv_u_list
                else 0.0
            )
            ds = (
                sum(w * v for w, v in curv_s_list) / sum(w for w, _ in curv_s_list)
                if curv_s_list
                else 0.0
            )
            return math.exp(base_ln_u + du), math.exp(base_ln_s + ds), c_lo[2], False

        near_sp = min(cal_sps, key=lambda s: abs(math.log2(float(s)) - math.log2(float(sp_c))))
        c_near = self.addendum_cells[(t_c, c_c, add_mov, add_lay, near_sp, sh_mode)]
        deltas_u: List[Tuple[float, float]] = []
        deltas_s: List[Tuple[float, float]] = []
        for t2 in self.addendum_threads:
            for c2 in self.addendum_ctas_per_cu:
                k_t = (t2, c2, add_mov, add_lay, sp_c, sh_mode)
                k_n = (t2, c2, add_mov, add_lay, near_sp, sh_mode)
                if k_t in self.addendum_cells and k_n in self.addendum_cells:
                    wt = 2.0 if c2 == c_c else 1.0
                    deltas_u.append(
                        (
                            wt,
                            math.log(max(1e-9, self.addendum_cells[k_t][0]))
                            - math.log(max(1e-9, self.addendum_cells[k_n][0])),
                        )
                    )
                    deltas_s.append(
                        (
                            wt,
                            math.log(max(1e-9, self.addendum_cells[k_t][1]))
                            - math.log(max(1e-9, self.addendum_cells[k_n][1])),
                        )
                    )
        if not deltas_u:
            return None
        du = sum(w * v for w, v in deltas_u) / sum(w for w, _ in deltas_u)
        ds = sum(w * v for w, v in deltas_s) / sum(w for w, _ in deltas_s)
        return (
            math.exp(math.log(max(1e-9, c_near[0])) + du),
            math.exp(math.log(max(1e-9, c_near[1])) + ds),
            c_near[2],
            False,
        )

    def _query_addendum(
        self,
        movement_route: str,
        pitch_layout: str,
        row_span_bytes: Union[int, float],
        occupancy_regime: Union[str, int, float],
        working_set_bytes: float,
        sharing_degree: Union[int, float, str],
        progress_mode: str,
        *,
        threads_per_cta: Optional[int],
        ctas_per_cu: Optional[Union[int, float]],
        staging_depth: Optional[int],
    ) -> Tuple[float, float, str]:
        if (
            self.addendum_calibration_row_count <= 0
            or not self.addendum_threads
            or not self.addendum_ctas_per_cu
            or not self.addendum_row_spans
        ):
            return 0.0, 0.0, "out_of_coverage"

        add_mov = self._normalize_addendum_movement(movement_route, staging_depth)
        if add_mov is None:
            return 0.0, 0.0, "out_of_coverage"
        add_lay = self._normalize_addendum_layout(pitch_layout, add_mov)
        if add_lay is None:
            return 0.0, 0.0, "out_of_coverage"

        norm_prog = str(progress_mode or "").strip().lower()
        if norm_prog not in ("synchronized", "staggered"):
            return 0.0, 0.0, "out_of_coverage"

        q_threads = 256 if threads_per_cta is None else threads_per_cta
        if isinstance(q_threads, bool) or not isinstance(q_threads, int):
            return 0.0, 0.0, "out_of_coverage"
        if q_threads < self.addendum_threads[0] or q_threads > self.addendum_threads[-1]:
            return 0.0, 0.0, "out_of_coverage"
        t_weights: List[Tuple[int, float]] = []
        t_exact = False
        if q_threads in self.addendum_threads:
            t_weights.append((q_threads, 1.0))
            t_exact = True
        else:
            t0 = max(t for t in self.addendum_threads if t <= q_threads)
            t1 = min(t for t in self.addendum_threads if t >= q_threads)
            tt = 0.0 if t1 == t0 else (math.log2(float(q_threads)) - math.log2(float(t0))) / (
                math.log2(float(t1)) - math.log2(float(t0))
            )
            t_weights.append((t0, 1.0 - tt))
            t_weights.append((t1, tt))

        if isinstance(row_span_bytes, bool) or not isinstance(row_span_bytes, (int, float)) or not math.isfinite(float(row_span_bytes)):
            return 0.0, 0.0, "out_of_coverage"
        q_span = float(row_span_bytes)
        if q_span < float(self.addendum_row_spans[0]) - 1e-9 or q_span > float(self.addendum_row_spans[-1]) + 1e-9:
            return 0.0, 0.0, "out_of_coverage"
        sp_weights: List[Tuple[int, float]] = []
        sp_exact = False
        q_span_int = int(round(q_span))
        if math.isclose(q_span, float(q_span_int), rel_tol=0.0, abs_tol=1e-9) and q_span_int in self.addendum_row_spans:
            sp_weights.append((q_span_int, 1.0))
            sp_exact = True
        else:
            s0 = max(s for s in self.addendum_row_spans if float(s) <= q_span)
            s1 = min(s for s in self.addendum_row_spans if float(s) >= q_span)
            ts = 0.0 if s1 == s0 else (math.log2(q_span) - math.log2(float(s0))) / (
                math.log2(float(s1)) - math.log2(float(s0))
            )
            sp_weights.append((s0, 1.0 - ts))
            sp_weights.append((s1, ts))

        if isinstance(working_set_bytes, bool) or not isinstance(working_set_bytes, (int, float)) or not math.isfinite(float(working_set_bytes)):
            return 0.0, 0.0, "out_of_coverage"
        q_ws = float(working_set_bytes)
        ws_lo, ws_hi = self.addendum_ws_range
        if q_ws < float(ws_lo) - 1e-9 or q_ws > float(ws_hi) + 1e-9:
            return 0.0, 0.0, "out_of_coverage"

        c_weights: List[Tuple[int, float]] = []
        c_exact = False
        if isinstance(occupancy_regime, str) and occupancy_regime.strip():
            occ_s = occupancy_regime.strip()
            occ_l = occ_s.lower()
            matched_c: Optional[int] = self.addendum_ctas_by_occupancy.get(occ_s)
            if matched_c is None:
                for ok, cv in self.addendum_ctas_by_occupancy.items():
                    if ok.lower() == occ_l:
                        matched_c = cv
                        break
            if matched_c is None:
                if occ_l in ("1", "res_1cta_per_cu", "low_1cta_per_cu"):
                    matched_c = 1 if 1 in self.addendum_ctas_per_cu else None
                elif occ_l in ("2", "low", "low_2cta_per_cu", "res_2cta_per_cu"):
                    matched_c = 2 if 2 in self.addendum_ctas_per_cu else None
                elif occ_l in ("4", "high", "high_4cta_per_cu", "res_4cta_per_cu"):
                    matched_c = 4 if 4 in self.addendum_ctas_per_cu else None
            if matched_c is None:
                return 0.0, 0.0, "out_of_coverage"
            if ctas_per_cu is not None:
                if isinstance(ctas_per_cu, bool) or not isinstance(ctas_per_cu, (int, float)) or not math.isfinite(float(ctas_per_cu)):
                    return 0.0, 0.0, "out_of_coverage"
                if not math.isclose(float(ctas_per_cu), float(matched_c), rel_tol=0.0, abs_tol=1e-9):
                    return 0.0, 0.0, "out_of_coverage"
            c_weights.append((matched_c, 1.0))
            c_exact = True
        else:
            raw_c = ctas_per_cu if ctas_per_cu is not None else occupancy_regime
            if isinstance(raw_c, bool) or not isinstance(raw_c, (int, float)) or not math.isfinite(float(raw_c)):
                return 0.0, 0.0, "out_of_coverage"
            qc = float(raw_c)
            if qc < float(self.addendum_ctas_per_cu[0]) - 1e-9 or qc > float(self.addendum_ctas_per_cu[-1]) + 1e-9:
                return 0.0, 0.0, "out_of_coverage"
            qc_int = int(round(qc))
            if math.isclose(qc, float(qc_int), rel_tol=0.0, abs_tol=1e-9) and qc_int in self.addendum_ctas_per_cu:
                c_weights.append((qc_int, 1.0))
                c_exact = True
            else:
                c0 = max(c for c in self.addendum_ctas_per_cu if float(c) <= qc)
                c1 = min(c for c in self.addendum_ctas_per_cu if float(c) >= qc)
                tc = 0.0 if c1 == c0 else (math.log2(qc) - math.log2(float(c0))) / (
                    math.log2(float(c1)) - math.log2(float(c0))
                )
                c_weights.append((c0, 1.0 - tc))
                c_weights.append((c1, tc))

        is_dev_wide = isinstance(sharing_degree, str) and sharing_degree.strip().lower() == "device_wide"
        q_sh_num: Optional[float] = None
        if not is_dev_wide:
            try:
                if isinstance(sharing_degree, bool):
                    return 0.0, 0.0, "out_of_coverage"
                q_sh_num = float(sharing_degree)
            except (TypeError, ValueError):
                return 0.0, 0.0, "out_of_coverage"
            if not math.isfinite(q_sh_num):
                return 0.0, 0.0, "out_of_coverage"

        ln_u_acc = 0.0
        ln_s_acc = 0.0
        all_exact = t_exact and c_exact and sp_exact
        hi_mode = "identical_window_sync" if norm_prog == "synchronized" else "identical_window_staggered"

        for t_c, wt_t in t_weights:
            if wt_t <= 0.0:
                continue
            for c_c, wt_c in c_weights:
                if wt_c <= 0.0:
                    continue
                sh_hi = self.addendum_max_sharing_by_ctas.get(c_c, 1)
                q_sh = float(sh_hi) if is_dev_wide else float(q_sh_num or 0.0)
                if q_sh < 1.0 - 1e-9 or q_sh > float(sh_hi) + 1e-9:
                    return 0.0, 0.0, "out_of_coverage"
                for sp_c, wt_sp in sp_weights:
                    if wt_sp <= 0.0:
                        continue
                    w_comb = wt_t * wt_c * wt_sp
                    res_disj = self._eval_addendum_mode_cell(
                        t_c, c_c, add_mov, add_lay, sp_c, "disjoint_window_matched_bytes"
                    )
                    res_shared = self._eval_addendum_mode_cell(
                        t_c, c_c, add_mov, add_lay, sp_c, hi_mode
                    )
                    if res_disj is None or res_shared is None:
                        return 0.0, 0.0, "out_of_coverage"
                    u_disj, s_disj, ws_disj, ex_disj = res_disj
                    u_shr, s_shr, ws_shr, ex_shr = res_shared

                    if norm_prog == "staggered" and math.isclose(q_ws, float(ws_shr), rel_tol=0.0, abs_tol=1e-6) and (
                        math.isclose(q_sh, 1.0, rel_tol=0.0, abs_tol=1e-9)
                        or math.isclose(q_sh, float(sh_hi), rel_tol=0.0, abs_tol=1e-9)
                    ):
                        u_pt, s_pt = u_shr, s_shr
                        pt_exact = ex_shr
                    elif math.isclose(q_sh, 1.0, rel_tol=0.0, abs_tol=1e-9) and norm_prog == "synchronized":
                        u_pt, s_pt = u_disj, s_disj
                        pt_exact = ex_disj and math.isclose(q_ws, float(ws_disj), rel_tol=0.0, abs_tol=1e-6)
                    elif math.isclose(q_sh, float(sh_hi), rel_tol=0.0, abs_tol=1e-9):
                        u_pt, s_pt = u_shr, s_shr
                        pt_exact = ex_shr and math.isclose(q_ws, float(ws_shr), rel_tol=0.0, abs_tol=1e-6)
                    else:
                        t_sh = (
                            0.0
                            if sh_hi <= 1
                            else min(1.0, max(0.0, math.log2(max(1.0, q_sh)) / math.log2(float(sh_hi))))
                        )
                        u_pt = math.exp((1.0 - t_sh) * math.log(max(1e-9, u_disj)) + t_sh * math.log(max(1e-9, u_shr)))
                        s_pt = math.exp((1.0 - t_sh) * math.log(max(1e-9, s_disj)) + t_sh * math.log(max(1e-9, s_shr)))
                        pt_exact = False

                    if not pt_exact:
                        all_exact = False
                    if t_exact and c_exact and sp_exact and pt_exact:
                        return u_pt, s_pt, "measured"
                    ln_u_acc += w_comb * math.log(max(1e-9, u_pt))
                    ln_s_acc += w_comb * math.log(max(1e-9, s_pt))

        return math.exp(ln_u_acc), math.exp(ln_s_acc), ("measured" if all_exact else "interpolated")

    def _normalize_layout(self, pitch_layout: str, norm_mov: str) -> Optional[str]:
        l_raw = str(pitch_layout or "").strip()
        l_low = l_raw.lower()
        avail = self.calibrated_layouts_by_movement.get(norm_mov, frozenset())
        if l_raw in avail:
            return l_raw
        if l_low in ("pitched_8192b", "pitched"):
            for cand_l in avail:
                if cand_l.lower().startswith("pitched"):
                    return cand_l
        if l_low in ("packed_aligned", "packed", "contiguous"):
            if "packed_aligned" in avail:
                return "packed_aligned"
        return None

    def _eval_single_slice(
        self,
        slice_key: Tuple[str, str, int, str, str],
        ws_val: float,
        sh_val: float,
    ) -> Optional[Tuple[float, float, bool]]:
        sl = self.slices_table.get(slice_key)
        if sl is None:
            return None
        ws_vals: Tuple[int, ...] = sl["ws_vals"]
        sh_vals: Tuple[int, ...] = sl["sh_vals"]
        grid_map: Mapping[Tuple[int, int], Tuple[float, float]] = sl["grid"]
        if not ws_vals or not sh_vals:
            return None
        if ws_val < float(ws_vals[0]) - 1e-9 or ws_val > float(ws_vals[-1]) + 1e-9:
            return None
        if sh_val < float(sh_vals[0]) - 1e-9 or sh_val > float(sh_vals[-1]) + 1e-9:
            return None

        ws_int = int(round(ws_val))
        sh_int = int(round(sh_val))
        if (
            math.isclose(ws_val, float(ws_int), rel_tol=0.0, abs_tol=1e-9)
            and math.isclose(sh_val, float(sh_int), rel_tol=0.0, abs_tol=1e-9)
            and (ws_int, sh_int) in grid_map
        ):
            u_exact, s_exact = grid_map[(ws_int, sh_int)]
            return u_exact, s_exact, True

        w0 = max((w for w in ws_vals if float(w) <= ws_val + 1e-9), default=ws_vals[0])
        w1 = min((w for w in ws_vals if float(w) >= ws_val - 1e-9), default=ws_vals[-1])
        s0 = max((s for s in sh_vals if float(s) <= sh_val + 1e-9), default=sh_vals[0])
        s1 = min((s for s in sh_vals if float(s) >= sh_val - 1e-9), default=sh_vals[-1])

        if all(corner in grid_map for corner in ((w0, s0), (w0, s1), (w1, s0), (w1, s1))):
            tw = (
                0.0
                if w1 == w0
                else min(1.0, max(0.0, (math.log2(ws_val) - math.log2(float(w0))) / (math.log2(float(w1)) - math.log2(float(w0)))))
            )
            ts = (
                0.0
                if s1 == s0
                else min(1.0, max(0.0, (math.log2(max(1.0, sh_val)) - math.log2(float(max(1, s0)))) / (math.log2(float(max(1, s1))) - math.log2(float(max(1, s0))))))
            )
            c00 = grid_map[(w0, s0)]
            c01 = grid_map[(w0, s1)]
            c10 = grid_map[(w1, s0)]
            c11 = grid_map[(w1, s1)]
            out_pair: List[float] = []
            for idx in (0, 1):
                ln00 = math.log(max(1e-9, c00[idx]))
                ln01 = math.log(max(1e-9, c01[idx]))
                ln10 = math.log(max(1e-9, c10[idx]))
                ln11 = math.log(max(1e-9, c11[idx]))
                ln0 = (1.0 - ts) * ln00 + ts * ln01
                ln1 = (1.0 - ts) * ln10 + ts * ln11
                out_pair.append(math.exp((1.0 - tw) * ln0 + tw * ln1))
            return out_pair[0], out_pair[1], False

        # Fallback inverse-distance log-space interpolation for irregular calibration grids inside bounds
        qx0 = math.log2(max(1.0, ws_val))
        qx1 = math.log2(max(1.0, sh_val))
        w_sum = 0.0
        u_ln_sum = 0.0
        s_ln_sum = 0.0
        for (pw, ps), (pu, psec) in grid_map.items():
            dx0 = math.log2(max(1.0, float(pw))) - qx0
            dx1 = math.log2(max(1.0, float(ps))) - qx1
            wt = 1.0 / (dx0 * dx0 + dx1 * dx1 + 1e-4)
            w_sum += wt
            u_ln_sum += wt * math.log(max(1e-9, pu))
            s_ln_sum += wt * math.log(max(1e-9, psec))
        if w_sum <= 0.0:
            return None
        return math.exp(u_ln_sum / w_sum), math.exp(s_ln_sum / w_sum), False

    def query_delivery(
        self,
        movement_route: str,
        pitch_layout: str,
        row_span_bytes: Union[int, float],
        occupancy_regime: Union[str, int, float],
        working_set_bytes: float,
        sharing_degree: Union[int, float, str],
        progress_mode: str = "synchronized",
        *,
        threads_per_cta: Optional[int] = None,
        ctas_per_cu: Optional[Union[int, float]] = None,
        staging_depth: Optional[int] = None,
    ) -> Tuple[float, float, str]:
        """Query `(useful_delivery_gbps, sector_delivery_gbps, coverage_status)` without extrapolation."""
        base_u, base_s, base_status = self._query_base_delivery(
            movement_route,
            pitch_layout,
            row_span_bytes,
            occupancy_regime,
            working_set_bytes,
            sharing_degree,
            progress_mode,
            threads_per_cta=threads_per_cta,
            ctas_per_cu=ctas_per_cu,
            staging_depth=staging_depth,
        )
        if base_status != "out_of_coverage":
            return base_u, base_s, base_status
        if self.addendum_calibration_row_count > 0:
            return self._query_addendum(
                movement_route,
                pitch_layout,
                row_span_bytes,
                occupancy_regime,
                working_set_bytes,
                sharing_degree,
                progress_mode,
                threads_per_cta=threads_per_cta,
                ctas_per_cu=ctas_per_cu,
                staging_depth=staging_depth,
            )
        return 0.0, 0.0, "out_of_coverage"

    def _query_base_delivery(
        self,
        movement_route: str,
        pitch_layout: str,
        row_span_bytes: Union[int, float],
        occupancy_regime: Union[str, int, float],
        working_set_bytes: float,
        sharing_degree: Union[int, float, str],
        progress_mode: str = "synchronized",
        *,
        threads_per_cta: Optional[int] = None,
        ctas_per_cu: Optional[Union[int, float]] = None,
        staging_depth: Optional[int] = None,
    ) -> Tuple[float, float, str]:
        if threads_per_cta is not None:
            if isinstance(threads_per_cta, bool) or not isinstance(threads_per_cta, int):
                return 0.0, 0.0, "out_of_coverage"
            t_lo, t_hi = self.threads_per_cta_range
            if t_hi > 0 and (threads_per_cta < t_lo or threads_per_cta > t_hi):
                return 0.0, 0.0, "out_of_coverage"

        norm_mov = self._normalize_movement(movement_route, staging_depth)
        if norm_mov is None:
            return 0.0, 0.0, "out_of_coverage"

        norm_lay = self._normalize_layout(pitch_layout, norm_mov)
        if norm_lay is None:
            return 0.0, 0.0, "out_of_coverage"

        norm_prog = str(progress_mode or "").strip().lower()
        if norm_prog not in self.calibrated_progress_by_ml.get((norm_mov, norm_lay), frozenset()):
            return 0.0, 0.0, "out_of_coverage"

        if isinstance(row_span_bytes, bool) or not isinstance(row_span_bytes, (int, float)) or not math.isfinite(float(row_span_bytes)):
            return 0.0, 0.0, "out_of_coverage"
        q_span = float(row_span_bytes)
        if q_span < float(self.row_span_range[0]) - 1e-9 or q_span > float(self.row_span_range[1]) + 1e-9:
            return 0.0, 0.0, "out_of_coverage"

        if isinstance(working_set_bytes, bool) or not isinstance(working_set_bytes, (int, float)) or not math.isfinite(float(working_set_bytes)):
            return 0.0, 0.0, "out_of_coverage"
        q_ws = float(working_set_bytes)
        if q_ws < float(self.working_set_range[0]) - 1e-9 or q_ws > float(self.working_set_range[1]) + 1e-9:
            return 0.0, 0.0, "out_of_coverage"

        # Resolve occupancy regime(s) and optional interpolation weight across `ctas_per_cu`
        occ_weights: List[Tuple[str, float]] = []
        occ_exact = False
        if isinstance(occupancy_regime, str) and occupancy_regime.strip():
            occ_raw = occupancy_regime.strip()
            occ_low = occ_raw.lower()
            matched_occ: Optional[str] = None
            if occ_raw in self.ctas_per_cu_by_occupancy:
                matched_occ = occ_raw
            else:
                for ok in self.ctas_per_cu_by_occupancy:
                    if ok.lower() == occ_low or (occ_low in ("low", "2") and ok.lower().startswith("low")) or (occ_low in ("high", "4") and ok.lower().startswith("high")):
                        matched_occ = ok
                        break
            if matched_occ is None:
                return 0.0, 0.0, "out_of_coverage"
            if ctas_per_cu is not None:
                if isinstance(ctas_per_cu, bool) or not isinstance(ctas_per_cu, (int, float)) or not math.isfinite(float(ctas_per_cu)):
                    return 0.0, 0.0, "out_of_coverage"
                qc = float(ctas_per_cu)
                if qc < float(self.ctas_per_cu_range[0]) - 1e-9 or qc > float(self.ctas_per_cu_range[1]) + 1e-9:
                    return 0.0, 0.0, "out_of_coverage"
                expected_c = self.ctas_per_cu_by_occupancy[matched_occ]
                if not math.isclose(qc, float(expected_c), rel_tol=0.0, abs_tol=1e-9):
                    return 0.0, 0.0, "out_of_coverage"
            occ_weights.append((matched_occ, 1.0))
            occ_exact = True
        else:
            raw_c = ctas_per_cu if ctas_per_cu is not None else occupancy_regime
            if isinstance(raw_c, bool) or not isinstance(raw_c, (int, float)) or not math.isfinite(float(raw_c)):
                return 0.0, 0.0, "out_of_coverage"
            qc = float(raw_c)
            c_lo_all, c_hi_all = self.ctas_per_cu_range
            if qc < float(c_lo_all) - 1e-9 or qc > float(c_hi_all) + 1e-9:
                return 0.0, 0.0, "out_of_coverage"
            cal_cs = sorted(self.occupancy_by_ctas_per_cu.keys())
            qc_int = int(round(qc))
            if math.isclose(qc, float(qc_int), rel_tol=0.0, abs_tol=1e-9) and qc_int in self.occupancy_by_ctas_per_cu:
                occ_weights.append((self.occupancy_by_ctas_per_cu[qc_int], 1.0))
                occ_exact = True
            else:
                c0 = max((c for c in cal_cs if float(c) <= qc), default=cal_cs[0])
                c1 = min((c for c in cal_cs if float(c) >= qc), default=cal_cs[-1])
                tc = 0.0 if c1 == c0 else (math.log2(qc) - math.log2(float(c0))) / (math.log2(float(c1)) - math.log2(float(c0)))
                occ_weights.append((self.occupancy_by_ctas_per_cu[c0], 1.0 - tc))
                occ_weights.append((self.occupancy_by_ctas_per_cu[c1], tc))
                occ_exact = False

        # Resolve row_span_bytes level(s)
        span_weights: List[Tuple[int, float]] = []
        span_exact = False
        q_span_int = int(round(q_span))
        if math.isclose(q_span, float(q_span_int), rel_tol=0.0, abs_tol=1e-9) and q_span_int in self.calibrated_row_spans:
            span_weights.append((q_span_int, 1.0))
            span_exact = True
        else:
            sp0 = max((sp for sp in self.calibrated_row_spans if float(sp) <= q_span), default=self.calibrated_row_spans[0])
            sp1 = min((sp for sp in self.calibrated_row_spans if float(sp) >= q_span), default=self.calibrated_row_spans[-1])
            tsp = 0.0 if sp1 == sp0 else (math.log2(q_span) - math.log2(float(sp0))) / (math.log2(float(sp1)) - math.log2(float(sp0)))
            span_weights.append((sp0, 1.0 - tsp))
            span_weights.append((sp1, tsp))
            span_exact = False

        is_dev_wide_str = isinstance(sharing_degree, str) and sharing_degree.strip().lower() == "device_wide"
        q_sh_num: Optional[float] = None
        if not is_dev_wide_str:
            try:
                if isinstance(sharing_degree, bool):
                    return 0.0, 0.0, "out_of_coverage"
                q_sh_num = float(sharing_degree)
            except (TypeError, ValueError):
                return 0.0, 0.0, "out_of_coverage"
            if not math.isfinite(q_sh_num):
                return 0.0, 0.0, "out_of_coverage"

        ln_u_acc = 0.0
        ln_s_acc = 0.0
        all_corners_exact = occ_exact and span_exact
        for occ_name, w_occ in occ_weights:
            if w_occ <= 0.0:
                continue
            sh_lo, sh_hi = self.sharing_range_by_occupancy[occ_name]
            q_sh = float(sh_hi) if is_dev_wide_str else float(q_sh_num or 0.0)
            if q_sh < float(sh_lo) - 1e-9 or q_sh > float(sh_hi) + 1e-9:
                return 0.0, 0.0, "out_of_coverage"
            for sp_val, w_sp in span_weights:
                if w_sp <= 0.0:
                    continue
                w_comb = w_occ * w_sp
                eval_res = self._eval_single_slice((norm_mov, norm_lay, sp_val, occ_name, norm_prog), q_ws, q_sh)
                if eval_res is None:
                    return 0.0, 0.0, "out_of_coverage"
                u_bw, s_bw, is_pt_exact = eval_res
                if not is_pt_exact:
                    all_corners_exact = False
                if occ_exact and span_exact and is_pt_exact:
                    return u_bw, s_bw, "measured"
                ln_u_acc += w_comb * math.log(max(1e-9, u_bw))
                ln_s_acc += w_comb * math.log(max(1e-9, s_bw))

        status = "measured" if all_corners_exact else "interpolated"
        return math.exp(ln_u_acc), math.exp(ln_s_acc), status


@dataclass(frozen=True)
class CompiledProfile:
    """Immutable pre-extracted and pre-indexed execution view of a `HardwareProfile`."""

    hw: HardwareProfile
    profile_id: str
    profile_digest: str

    # 1. Hardware scalar constants
    cu_count: int
    wave_width: int
    max_threads_per_block: int
    max_shared_bytes_per_block: int
    device_memory_bytes: int
    l2_capacity_bytes: Optional[int]
    l2_bandwidth_midpoint_bytes: Optional[float]
    cache_streaming_plateau_gbps: Optional[float]
    clock_ghz: float
    read_sector_bytes: Optional[int]
    write_sector_bytes: Optional[int]
    cache_line_bytes: int
    transaction_evidence_ids: Tuple[str, ...]

    # 2. Launch floor & invocation regime scalars (strictly device-event only; None when absent)
    batched64_device_us: Optional[float]
    isolated_device_us: Optional[float]
    standalone_delta_us: Optional[float]
    launch_floor_available: bool
    launch_floor_evidence_ids: Tuple[str, ...]
    p33_stream_launch_deduct_ns: float
    graph_replay_model: Optional[CompiledGraphReplayModel]

    # 3. Pre-indexed compute / residency / staging tables
    instruction_latency: Mapping[str, Any]
    instruction_rate: Mapping[str, Any]
    matrix_modes: Mapping[str, Any]
    coissue_envelope: Mapping[str, Any]
    staged_transfer_modes: Mapping[str, Any]
    residency_frontier: Mapping[str, Any]
    resource_realization: Mapping[str, Any]
    residency_topology: Optional[ResidencyTopology]
    barrier_cost: Mapping[str, Any]
    shuffle_cost: Mapping[str, Any]
    shared_access_profile: Mapping[str, Any]

    # 4. Pre-indexed stream, access-response, cache, loaded-latency, and grid-dispatch curves
    stream_bandwidth: Mapping[str, Any]
    access_response: Mapping[str, Any]
    cache_transition_curve: Mapping[str, Any]
    dependent_load_latency: Mapping[str, Any]
    grid_dispatch_curve: Mapping[str, Any]

    # 5. Pre-normalized FP64 NumPy matrices for P33 local-linear ridge
    p33: Optional[CompiledP33Surface]
    p33_error: Optional[str]
    z_rest_by_mode: Mapping[str, np.ndarray]
    y_by_mode: Mapping[str, np.ndarray]
    raw_bw_by_mode: Mapping[str, np.ndarray]

    # 6. Pre-compiled P34-A survival and P34-B shared-block L2 delivery models (None when absent, e.g. v1.1)
    p34_survival: Optional[CompiledP34Survival] = None
    p34_delivery: Optional[CompiledP34Delivery] = None

    # 7. Cross-plan memoization store (excluded from equality/hash)
    memo: ProfileMemoStore = field(default_factory=ProfileMemoStore, repr=False, compare=False)


def _compile_clock_ghz(hw: HardwareProfile) -> float:
    tb_ev = hw.core.get("timebase")
    if tb_ev is not None:
        val = tb_ev.value
        unit_scale = _FREQ_SCALE_TO_GHZ.get(str(tb_ev.unit).strip().lower(), 1.0e-6)
        if _is_pos_num(val):
            return float(val) * unit_scale
        if isinstance(val, Mapping):
            candidate_keys: Tuple[Tuple[str, float], ...] = (
                ("measured_timer_ghz", 1.0),
                ("calibrated_clock64_ghz", 1.0),
                ("measured_clock64_event_ghz", 1.0),
                ("measured_clock64_event_mhz", 1.0e-3),
                ("measured_clock64_event_khz", 1.0e-6),
                ("measured_timer_khz", 1.0e-6),
                ("measured_clock64_wall_ghz", 1.0),
                ("measured_clock64_wall_mhz", 1.0e-3),
                ("measured_clock64_wall_khz", 1.0e-6),
                ("effective_core_clock_ghz", 1.0),
                ("reported_shader_clock_ghz", 1.0),
                ("reported_shader_clock_mhz", 1.0e-3),
                ("reported_shader_clock_khz", 1.0e-6),
                ("reported_clock_khz", 1.0e-6),
            )
            for key, scale in candidate_keys:
                raw = val.get(key)
                if _is_pos_num(raw):
                    return float(raw) * scale

    for fallback_key in ("instruction_latency", "instruction_rate", "matrix_modes"):
        ev = hw.core.get(fallback_key)
        if ev is not None and isinstance(ev.coverage, Mapping):
            for cov_k in ("calibrated_clock64_ghz", "effective_core_clock_ghz"):
                raw = ev.coverage.get(cov_k)
                if _is_pos_num(raw):
                    return float(raw)
    return 1.0


def _extract_graph_delta_from_row(r: Mapping[str, Any]) -> Optional[float]:
    for dk in (
        "delta_replay_over_physical_us",
        "delta_replay_us",
        "replay_delta_us",
        "replay_residual_us",
        "replay_overhead_us",
    ):
        rv = r.get(dk)
        if _is_nonneg_num(rv):
            return float(rv)
    rep_dev = r.get(
        "graph_replay_batched_device_us",
        r.get("graph_replay_device_us", r.get("replay_device_us")),
    )
    dag_dev = r.get(
        "physical_dag_pure_device_us",
        r.get("physical_dag_device_us", r.get("pure_dag_device_us", 0.0)),
    )
    if _is_nonneg_num(rep_dev) and _is_nonneg_num(dag_dev):
        return max(0.0, float(rep_dev) - float(dag_dev))
    return None


def _compile_graph_replay_model(
    gr: Mapping[str, Any],
    fallback_eids: Tuple[str, ...],
) -> Optional[CompiledGraphReplayModel]:
    """Compile validated `CompiledGraphReplayModel`, strictly excluding any holdout rows."""
    if (
        gr.get("status") != "measured"
        or gr.get("support") != "supported"
        or gr.get("stateful_verified") is not True
    ):
        return None

    raw_allowed = gr.get("allowed_topologies")
    if raw_allowed is None:
        raw_allowed = gr.get("supported_topologies")
    if isinstance(raw_allowed, (list, tuple, set, frozenset)):
        allowed_topos = frozenset(str(t).strip().lower() for t in raw_allowed if str(t).strip())
    elif isinstance(gr.get("topology"), str) and str(gr["topology"]).strip():
        allowed_topos = frozenset({str(gr["topology"]).strip().lower()})
    else:
        allowed_topos = frozenset({"serial_chain"})

    if not allowed_topos:
        return None

    multi_dag_ok = bool(gr.get("multi_stream_dag_authorized", False))

    # Index non-holdout calibration rows for physical_dag_pure_device_us enrichment and fallback
    cal_rows_raw = _extract_rows_generic(gr)
    phys_by_mode_and_n: Dict[Tuple[str, int], float] = {}
    rep_by_mode_and_n: Dict[Tuple[str, int], float] = {}
    row_knots_by_mode: Dict[str, Dict[int, List[float]]] = {}

    for r in cal_rows_raw:
        if not isinstance(r, Mapping):
            continue
        split_tag = str(r.get("split", "calibration")).strip().lower()
        if split_tag == "holdout" or split_tag not in ("calibration", ""):
            continue
        n_raw = r.get("node_count", r.get("nodes", r.get("num_nodes")))
        if isinstance(n_raw, bool) or not isinstance(n_raw, int) or n_raw < 1:
            continue
        wm_r = str(r.get("work_mode", "default")).strip().lower() or "default"
        phys_v = r.get("physical_dag_pure_device_us", r.get("physical_dag_device_us", r.get("pure_dag_device_us")))
        if _is_nonneg_num(phys_v):
            phys_by_mode_and_n[(wm_r, int(n_raw))] = float(phys_v)
        rep_v = r.get("graph_replay_batched_device_us", r.get("graph_replay_device_us", r.get("replay_device_us")))
        if _is_nonneg_num(rep_v):
            rep_by_mode_and_n[(wm_r, int(n_raw))] = float(rep_v)
        d_val = _extract_graph_delta_from_row(r)
        if d_val is not None:
            row_knots_by_mode.setdefault(wm_r, {}).setdefault(int(n_raw), []).append(d_val)

    knots_by_mode: Dict[str, Tuple[Mapping[str, Any], ...]] = {}
    node_range_by_mode: Dict[str, Tuple[int, int]] = {}

    fitted = gr.get("fitted_response")
    if isinstance(fitted, Mapping) and fitted:
        for wm_key, wm_payload in fitted.items():
            if not isinstance(wm_payload, Mapping):
                continue
            wm_norm = str(wm_key).strip().lower()
            if not wm_norm:
                continue
            raw_knots = wm_payload.get("calibration_knots")
            if not isinstance(raw_knots, (list, tuple)):
                continue
            parsed_knots: Dict[int, Mapping[str, Any]] = {}
            for kn in raw_knots:
                if not isinstance(kn, Mapping):
                    continue
                kn_split = str(kn.get("split", "calibration")).strip().lower()
                if kn_split == "holdout" or kn_split not in ("calibration", ""):
                    continue
                n_k = kn.get("node_count", kn.get("nodes", kn.get("num_nodes")))
                if isinstance(n_k, bool) or not isinstance(n_k, int) or n_k < 1:
                    continue
                d_k = _extract_graph_delta_from_row(kn)
                if d_k is None:
                    continue
                rep_k = kn.get(
                    "graph_replay_batched_device_us",
                    kn.get("graph_replay_device_us", rep_by_mode_and_n.get((wm_norm, int(n_k)))),
                )
                phys_k = kn.get(
                    "physical_dag_pure_device_us",
                    kn.get("physical_dag_device_us", phys_by_mode_and_n.get((wm_norm, int(n_k)))),
                )
                if phys_k is None and _is_nonneg_num(rep_k):
                    phys_k = max(0.0, float(rep_k) - float(d_k))
                parsed_knots[int(n_k)] = MappingProxyType(
                    {
                        "node_count": int(n_k),
                        "log2_node_count": math.log2(float(n_k)),
                        "delta_replay_us": float(d_k),
                        "delta_replay_over_physical_us": float(d_k),
                        "graph_replay_batched_device_us": float(rep_k) if _is_nonneg_num(rep_k) else None,
                        "physical_dag_pure_device_us": float(phys_k) if _is_nonneg_num(phys_k) else None,
                    }
                )
            if parsed_knots:
                ord_ns = sorted(parsed_knots.keys())
                knots_by_mode[wm_norm] = tuple(parsed_knots[n_i] for n_i in ord_ns)
                node_range_by_mode[wm_norm] = (ord_ns[0], ord_ns[-1])

    if not knots_by_mode and row_knots_by_mode:
        for wm_norm, by_n in sorted(row_knots_by_mode.items()):
            ord_ns = sorted(by_n.keys())
            if not ord_ns:
                continue
            built_list: List[Mapping[str, Any]] = []
            for n_i in ord_ns:
                vals_n = by_n[n_i]
                mean_d = sum(vals_n) / float(len(vals_n))
                rep_k = rep_by_mode_and_n.get((wm_norm, n_i))
                phys_k = phys_by_mode_and_n.get((wm_norm, n_i))
                built_list.append(
                    MappingProxyType(
                        {
                            "node_count": n_i,
                            "log2_node_count": math.log2(float(n_i)),
                            "delta_replay_us": mean_d,
                            "delta_replay_over_physical_us": mean_d,
                            "graph_replay_batched_device_us": rep_k,
                            "physical_dag_pure_device_us": phys_k,
                        }
                    )
                )
            knots_by_mode[wm_norm] = tuple(built_list)
            node_range_by_mode[wm_norm] = (ord_ns[0], ord_ns[-1])

    if not knots_by_mode:
        return None

    gr_eids = _dedup_str_tuple(tuple(gr.get("evidence_ids") or ()) + fallback_eids)
    # Strip holdout_rows from frozen runtime view so holdouts can never leak into estimation
    sanitized_gr = {str(k): v for k, v in gr.items() if str(k) != "holdout_rows"}
    return CompiledGraphReplayModel(
        allowed_topologies=allowed_topos,
        multi_stream_dag_authorized=multi_dag_ok,
        knots_by_mode=MappingProxyType(knots_by_mode),
        work_modes=tuple(knots_by_mode.keys()),
        node_range_by_mode=MappingProxyType(node_range_by_mode),
        evidence_ids=gr_eids,
        raw_data=_freeze_structure(sanitized_gr),
    )


def _compile_p34_locality_domains(
    hw: HardwareProfile,
    wave_width: int,
) -> Tuple[Optional[CompiledP34Survival], Optional[CompiledP34Delivery]]:
    """Compile immutable `CompiledP34Survival` and `CompiledP34Delivery` from `refinements.locality_domains`."""
    loc_raw = hw.refinements.locality_domains if isinstance(hw.refinements, ProfileRefinements) else None
    if loc_raw is None:
        return None, None

    if isinstance(loc_raw, EvidenceValue):
        if loc_raw.status != "measured" or loc_raw.support != "supported" or not isinstance(loc_raw.value, Mapping):
            return None, None
        loc_val: Mapping[str, Any] = loc_raw.value
        loc_eids = _dedup_str_tuple(loc_raw.evidence_ids)
    elif isinstance(loc_raw, Mapping):
        if "value" in loc_raw and ("status" in loc_raw or "support" in loc_raw):
            if loc_raw.get("status") != "measured" or loc_raw.get("support") != "supported":
                return None, None
            if not isinstance(loc_raw.get("value"), Mapping):
                return None, None
            loc_val = loc_raw["value"]
            loc_eids = _dedup_str_tuple(loc_raw.get("evidence_ids") or ())
        else:
            if loc_raw.get("status", "measured") != "measured" or loc_raw.get("support", "supported") != "supported":
                return None, None
            loc_val = loc_raw
            loc_eids = _dedup_str_tuple(loc_raw.get("evidence_ids") or ())
    else:
        return None, None

    # 1. Compile P34-A Survival
    comp_survival: Optional[CompiledP34Survival] = None
    sc_raw = loc_val.get("p34_survival_curve")
    if isinstance(sc_raw, Mapping):
        sc_rows = sc_raw.get("rows")
        if isinstance(sc_rows, (list, tuple)) and sc_rows:
            raw_obs: List[Mapping[str, Any]] = []
            by_regime_pts: Dict[str, List[Tuple[float, float]]] = {}
            for r in sc_rows:
                if not isinstance(r, Mapping):
                    continue
                if str(r.get("split", "calibration")).strip().lower() == "holdout":
                    continue
                if str(r.get("row_kind", "sweep")).strip().lower() != "sweep":
                    continue
                p_res = r.get("P_resident")
                comp_b = r.get("competing_footprint_bytes")
                if not _is_nonneg_num(p_res) or not _is_pos_num(comp_b):
                    continue
                conc = str(r.get("concurrency", "low")).strip().lower()
                pat = str(r.get("competition_pattern", r.get("pattern", "sequential"))).strip().lower()
                rkey = f"{conc}_{pat}"
                p_clamped = min(1.0, max(0.0, float(p_res)))
                by_regime_pts.setdefault(rkey, []).append((float(comp_b), p_clamped))
                raw_obs.append(_freeze_structure(dict(r)))

            if by_regime_pts:
                curves_frozen: Dict[str, Tuple[Tuple[float, float], ...]] = {}
                mono_frozen: Dict[str, Tuple[Tuple[float, float], ...]] = {}
                all_x_set: Set[float] = set()
                for rk, pts_list in sorted(by_regime_pts.items()):
                    merged = _merge_sorted_1d_points(pts_list)
                    curves_frozen[rk] = merged
                    ys = [p[1] for p in merged]
                    n_pts = len(ys)
                    lo_env = [0.0] * n_pts
                    hi_env = [0.0] * n_pts
                    cur_min = 1.0
                    for idx in range(n_pts):
                        cur_min = min(cur_min, ys[idx])
                        lo_env[idx] = cur_min
                    cur_max = 0.0
                    for idx in range(n_pts - 1, -1, -1):
                        cur_max = max(cur_max, ys[idx])
                        hi_env[idx] = cur_max
                    mono_pts = tuple(
                        (merged[idx][0], min(1.0, max(0.0, 0.5 * (lo_env[idx] + hi_env[idx]))))
                        for idx in range(n_pts)
                    )
                    mono_frozen[rk] = mono_pts
                    for px, _ in merged:
                        all_x_set.add(px)

                sorted_xs = sorted(all_x_set)
                central_env_list: List[Tuple[float, float]] = []
                spread_env_list: List[Tuple[float, float, float]] = []
                for x_val in sorted_xs:
                    r_at_x = [_eval_log2_survival_curve(curves_frozen[rk], x_val) for rk in curves_frozen]
                    m_at_x = sorted(_eval_log2_survival_curve(mono_frozen[rk], x_val) for rk in mono_frozen)
                    mid_m = len(m_at_x) // 2
                    c_val = m_at_x[mid_m] if (len(m_at_x) % 2 == 1) else 0.5 * (m_at_x[mid_m - 1] + m_at_x[mid_m])
                    central_env_list.append((x_val, c_val))
                    spread_env_list.append((x_val, min(r_at_x), max(r_at_x)))

                knee_b_raw = sc_raw.get("inferred_l2_survival_50pct_knee_bytes")
                knee_b = float(knee_b_raw) if _is_pos_num(knee_b_raw) else None
                knees_map = (
                    _freeze_structure(dict(sc_raw["knees_by_regime"]))
                    if isinstance(sc_raw.get("knees_by_regime"), Mapping)
                    else MappingProxyType({})
                )
                t_arena = int(sc_raw["target_arena_bytes"]) if isinstance(sc_raw.get("target_arena_bytes"), int) else None
                t_touch = int(sc_raw["target_touched_bytes"]) if isinstance(sc_raw.get("target_touched_bytes"), int) else None
                surv_eids = tuple(e for e in loc_eids if "survival" in e) or loc_eids
                comp_survival = CompiledP34Survival(
                    curves_by_regime=MappingProxyType(curves_frozen),
                    monotone_curves_by_regime=MappingProxyType(mono_frozen),
                    central_monotone_envelope=tuple(central_env_list),
                    spread_envelope=tuple(spread_env_list),
                    raw_observations=tuple(raw_obs),
                    knees_by_regime=knees_map,
                    inferred_survival_50pct_knee_bytes=knee_b,
                    target_arena_bytes=t_arena,
                    target_touched_bytes=t_touch,
                    evidence_ids=surv_eids,
                )

    # 2. Compile P34-B Shared-Block Delivery (STRICTLY calibration rows ONLY — exclude all holdout/control rows!)
    comp_delivery: Optional[CompiledP34Delivery] = None
    bd_raw = loc_val.get("p34_shared_block_delivery")
    if isinstance(bd_raw, Mapping):
        bd_rows = bd_raw.get("rows")
        if isinstance(bd_rows, (list, tuple)) and bd_rows:
            eff_ww = wave_width if wave_width >= 1 else 64
            exact_tbl: Dict[Tuple[str, str, int, str, int, int, str], Tuple[float, float]] = {}
            slice_grids: Dict[Tuple[str, str, int, str, str], Dict[Tuple[int, int], Tuple[float, float]]] = {}
            movements_set: Set[str] = set()
            layouts_by_mov: Dict[str, Set[str]] = {}
            prog_by_ml: Dict[Tuple[str, str], Set[str]] = {}
            spans_set: Set[int] = set()
            ws_set: Set[int] = set()
            occ_to_ctas: Dict[str, int] = {}
            ctas_to_occ: Dict[int, str] = {}
            sh_by_occ: Dict[str, Set[int]] = {}
            threads_set: Set[int] = set()
            cal_count = 0

            for r in bd_rows:
                if not isinstance(r, Mapping):
                    continue
                split_s = str(r.get("split", "calibration")).strip().lower()
                if split_s != "calibration":
                    continue
                u_bw = r.get("useful_delivery_gbps")
                s_bw = r.get("sector_delivery_gbps")
                if not _is_pos_num(u_bw) or not _is_pos_num(s_bw):
                    continue
                mov = str(r.get("movement", r.get("movement_route", ""))).strip().lower()
                lay = str(r.get("layout", r.get("pitch_layout", ""))).strip()
                occ = str(r.get("residency_level", r.get("occupancy_regime", ""))).strip()
                prog = str(r.get("progress", r.get("progress_mode", "synchronized"))).strip().lower()
                if not mov or not lay or not occ or not prog:
                    continue
                sp_b = int(r["row_span_bytes"])
                ws_b = int(r["working_set_bytes"])
                sh_d = int(r.get("cta_sharing_degree", r.get("sharing_degree", 1)))
                ctas_cu = int(r.get("ctas_per_cu", 0))
                if isinstance(r.get("threads_per_cta"), int) and int(r["threads_per_cta"]) > 0:
                    threads_set.add(int(r["threads_per_cta"]))
                elif _is_pos_num(r.get("active_waves")) and _is_pos_num(r.get("active_ctas")):
                    act_w = int(r["active_waves"])
                    act_c = int(r["active_ctas"])
                    if act_c > 0 and (act_w % act_c) == 0:
                        threads_set.add((act_w // act_c) * eff_ww)

                cal_count += 1
                pair_bw = (float(u_bw), float(s_bw))
                exact_tbl[(mov, lay, sp_b, occ, ws_b, sh_d, prog)] = pair_bw
                slice_grids.setdefault((mov, lay, sp_b, occ, prog), {})[(ws_b, sh_d)] = pair_bw
                movements_set.add(mov)
                layouts_by_mov.setdefault(mov, set()).add(lay)
                prog_by_ml.setdefault((mov, lay), set()).add(prog)
                spans_set.add(sp_b)
                ws_set.add(ws_b)
                if ctas_cu > 0:
                    occ_to_ctas[occ] = ctas_cu
                    ctas_to_occ[ctas_cu] = occ
                sh_by_occ.setdefault(occ, set()).add(sh_d)

            if cal_count > 0 and spans_set and ws_set and sh_by_occ:
                slices_frozen: Dict[Tuple[str, str, int, str, str], Mapping[str, Any]] = {}
                for sk, gmap in slice_grids.items():
                    s_ws = tuple(sorted({k[0] for k in gmap}))
                    s_sh = tuple(sorted({k[1] for k in gmap}))
                    slices_frozen[sk] = MappingProxyType(
                        {
                            "ws_vals": s_ws,
                            "sh_vals": s_sh,
                            "grid": MappingProxyType(dict(gmap)),
                        }
                    )
                ord_spans = tuple(sorted(spans_set))
                ord_ws = sorted(ws_set)
                ord_ctas = sorted(ctas_to_occ.keys()) if ctas_to_occ else [0]
                t_rng = (min(threads_set), max(threads_set)) if threads_set else (0, 0)
                sh_rng_by_occ = {
                    ok: (min(sv), max(sv))
                    for ok, sv in sh_by_occ.items()
                }
                deliv_eids = tuple(e for e in loc_eids if "delivery" in e and "holdout" not in e) or loc_eids
                p_pd = bd_raw.get("peak_pitched_direct_useful_gbps")
                p_ou = bd_raw.get("peak_overall_cal_useful_gbps")
                p_os = bd_raw.get("peak_overall_cal_sector_gbps")

                # Optional v1.3+ P34-B regime addendum (STRICTLY calibration_rows only — exclude holdout/control rows!)
                add_count = 0
                add_cells: Dict[Tuple[int, int, str, str, int, str], Tuple[float, float, int, float]] = {}
                add_threads_set: Set[int] = set()
                add_ctas_set: Set[int] = set()
                add_mov_set: Set[str] = set()
                add_lay_by_mov: Dict[str, Set[str]] = {}
                add_spans_set: Set[int] = set()
                add_ws_set: Set[int] = set()
                add_max_sh_by_c: Dict[int, int] = {}
                add_ctas_by_occ: Dict[str, int] = {}

                add_raw = loc_val.get("p34b_regime_addendum")
                if isinstance(add_raw, Mapping):
                    add_cal_rows = add_raw.get("calibration_rows")
                    if isinstance(add_cal_rows, (list, tuple)):
                        for ar in add_cal_rows:
                            if not isinstance(ar, Mapping):
                                continue
                            if str(ar.get("split", "calibration")).strip().lower() != "calibration":
                                continue
                            if str(ar.get("control_tag", "")).strip():
                                continue
                            au_bw = ar.get("useful_delivery_gbps")
                            as_bw = ar.get("sector_delivery_gbps")
                            if not _is_pos_num(au_bw) or not _is_pos_num(as_bw):
                                continue
                            a_bt = ar.get("block_threads", ar.get("threads_per_cta"))
                            a_cc = ar.get("ctas_per_cu")
                            a_sp = ar.get("row_span_bytes")
                            a_ws = ar.get("chip_wide_distinct_bytes", ar.get("working_set_bytes"))
                            if (
                                not isinstance(a_bt, int)
                                or isinstance(a_bt, bool)
                                or not isinstance(a_cc, int)
                                or isinstance(a_cc, bool)
                                or not isinstance(a_sp, int)
                                or isinstance(a_sp, bool)
                                or not isinstance(a_ws, int)
                                or isinstance(a_ws, bool)
                            ):
                                continue
                            a_mov = str(ar.get("movement", ar.get("movement_route", ""))).strip().lower()
                            a_lay = str(ar.get("layout", ar.get("pitch_layout", ""))).strip()
                            a_sm = str(ar.get("sharing_mode", "")).strip().lower()
                            if not a_mov or not a_lay or not a_sm:
                                continue
                            a_ov = float(ar.get("equal_progress_overlap_factor", 1.0))
                            a_act = int(ar.get("active_ctas", max(1, int(round(a_ov)))))
                            a_occ = str(ar.get("residency_level", "")).strip()
                            add_count += 1
                            add_cells[(int(a_bt), int(a_cc), a_mov, a_lay, int(a_sp), a_sm)] = (
                                float(au_bw),
                                float(as_bw),
                                int(a_ws),
                                a_ov,
                            )
                            add_threads_set.add(int(a_bt))
                            add_ctas_set.add(int(a_cc))
                            add_mov_set.add(a_mov)
                            add_lay_by_mov.setdefault(a_mov, set()).add(a_lay)
                            add_spans_set.add(int(a_sp))
                            add_ws_set.add(int(a_ws))
                            add_max_sh_by_c[int(a_cc)] = max(
                                add_max_sh_by_c.get(int(a_cc), 1),
                                a_act,
                                int(round(a_ov)),
                            )
                            if a_occ:
                                add_ctas_by_occ[a_occ] = int(a_cc)

                add_eids = (
                    tuple(
                        e
                        for e in loc_eids
                        if ("delivery" in e or "p34b_addendum" in e) and "holdout" not in e
                    )
                    or deliv_eids
                )
                comp_delivery = CompiledP34Delivery(
                    calibration_row_count=cal_count,
                    exact_table=MappingProxyType(exact_tbl),
                    slices_table=MappingProxyType(slices_frozen),
                    calibrated_movements=frozenset(movements_set),
                    calibrated_layouts_by_movement=MappingProxyType(
                        {mk: frozenset(lv) for mk, lv in layouts_by_mov.items()}
                    ),
                    calibrated_progress_by_ml=MappingProxyType(
                        {mlk: frozenset(pv) for mlk, pv in prog_by_ml.items()}
                    ),
                    calibrated_row_spans=ord_spans,
                    row_span_range=(ord_spans[0], ord_spans[-1]),
                    working_set_range=(ord_ws[0], ord_ws[-1]),
                    ctas_per_cu_range=(ord_ctas[0], ord_ctas[-1]),
                    occupancy_by_ctas_per_cu=MappingProxyType(ctas_to_occ),
                    ctas_per_cu_by_occupancy=MappingProxyType(occ_to_ctas),
                    threads_per_cta_range=t_rng,
                    sharing_range_by_occupancy=MappingProxyType(sh_rng_by_occ),
                    peak_pitched_direct_useful_gbps=float(p_pd) if _is_pos_num(p_pd) else None,
                    peak_overall_cal_useful_gbps=float(p_ou) if _is_pos_num(p_ou) else None,
                    peak_overall_cal_sector_gbps=float(p_os) if _is_pos_num(p_os) else None,
                    evidence_ids=add_eids if add_count > 0 else deliv_eids,
                    addendum_calibration_row_count=add_count,
                    addendum_cells=MappingProxyType(add_cells),
                    addendum_threads=tuple(sorted(add_threads_set)),
                    addendum_ctas_per_cu=tuple(sorted(add_ctas_set)),
                    addendum_movements=frozenset(add_mov_set),
                    addendum_layouts_by_movement=MappingProxyType(
                        {mk: frozenset(lv) for mk, lv in add_lay_by_mov.items()}
                    ),
                    addendum_row_spans=tuple(sorted(add_spans_set)),
                    addendum_ws_range=(min(add_ws_set), max(add_ws_set)) if add_ws_set else (0, 0),
                    addendum_max_sharing_by_ctas=MappingProxyType(add_max_sh_by_c),
                    addendum_ctas_by_occupancy=MappingProxyType(add_ctas_by_occ),
                )

    return comp_survival, comp_delivery


def _compile_launch_floors(
    hw: HardwareProfile,
) -> Tuple[Optional[float], Optional[float], Optional[float], bool, Tuple[str, ...], Optional[CompiledGraphReplayModel]]:
    lf_ev = hw.core.get("launch_floor")
    if lf_ev is None or lf_ev.support != "supported" or not isinstance(lf_ev.value, Mapping):
        return None, None, None, False, (), None

    val = lf_ev.value
    unit_to_us = 1.0 if str(lf_ev.unit).strip().lower() in {"us", "usec", "microseconds"} else 1.0e-3
    # Strict clock discipline: ONLY explicit device-event measurements (NEVER host enqueue or wall clock!)
    stream_device_keys = (
        "empty_batched64_device_us",
        "minimal_batched64_device_us",
        "batched64_device_us",
    )
    iso_device_keys = (
        "empty_isolated_device_us",
        "minimal_isolated_device_us",
        "isolated_device_us",
    )

    batched_us: Optional[float] = None
    for k in stream_device_keys:
        if _is_nonneg_num(val.get(k)):
            batched_us = float(val[k]) * unit_to_us
            break

    isolated_us: Optional[float] = None
    for k in iso_device_keys:
        if _is_nonneg_num(val.get(k)):
            isolated_us = float(val[k]) * unit_to_us
            break

    eids = _dedup_str_tuple(lf_ev.evidence_ids)
    standalone_delta_us: Optional[float] = (
        max(0.0, isolated_us - batched_us)
        if (batched_us is not None and isolated_us is not None)
        else None
    )

    # Strict graph replay discipline: NEVER default status/support or accept unverified/rowless metadata
    graph_model: Optional[CompiledGraphReplayModel] = None
    gr = val.get("graph_replay") if "graph_replay" in val else val.get("graph_replay_model")
    if isinstance(gr, Mapping):
        graph_model = _compile_graph_replay_model(gr, eids)

    return batched_us, isolated_us, standalone_delta_us, (batched_us is not None), eids, graph_model


def _compile_stream_bandwidth(hw: HardwareProfile) -> Mapping[str, Any]:
    ev_sb = hw.core.get("stream_bandwidth")
    if ev_sb is None or ev_sb.support != "supported" or ev_sb.value is None:
        return MappingProxyType({"supported": False, "evidence_ids": (), "ref_gbps": MappingProxyType({})})

    eids = _dedup_str_tuple(ev_sb.evidence_ids)
    sval = ev_sb.value
    rows = _extract_rows_generic(sval)

    ref_rates: Dict[str, float] = {}
    if isinstance(sval, Mapping):
        agg = sval.get("sustained_256mib_aggregate_rw_gbps")
        src_map = agg if isinstance(agg, Mapping) else sval
        for m_name in ("read", "write", "copy", "triad"):
            if _is_pos_num(src_map.get(m_name)):
                ref_rates[m_name] = float(src_map[m_name])
            elif _is_pos_num(sval.get(m_name)):
                ref_rates[m_name] = float(sval[m_name])

    for r in rows:
        m_name = str(r.get("mode", ""))
        bw = r.get("aggregate_rw_bandwidth")
        if m_name in ("read", "write", "copy", "triad") and _is_pos_num(bw):
            ref_rates[m_name] = max(ref_rates.get(m_name, 0.0), float(bw))

    slices_by_mode: Dict[str, Any] = {}
    min_ws_by_mode: Dict[str, Optional[float]] = {}
    cov_ws = ev_sb.coverage.get("working_sets_bytes") if isinstance(ev_sb.coverage, Mapping) else None
    cov_min_ws = float(min(float(w) for w in cov_ws)) if (isinstance(cov_ws, (list, tuple)) and cov_ws) else None

    for mode in ("read", "write", "copy", "triad"):
        m_rows = [r for r in rows if str(r.get("mode")) == mode]
        if m_rows:
            ws_levels = tuple(sorted({float(r["working_set_target_bytes"]) for r in m_rows}))
            ws_log2 = tuple(math.log2(max(1.0, w)) for w in ws_levels)
            per_ws: List[Tuple[int, Tuple[float, ...], Tuple[float, ...]]] = []
            for target_ws in ws_levels:
                sub = sorted(
                    (r for r in m_rows if float(r["working_set_target_bytes"]) == target_ws),
                    key=lambda x: int(x["grid_ctas"]),
                )
                min_g = int(sub[0]["grid_ctas"])
                xs_g = tuple(math.log2(max(1.0, float(r["grid_ctas"]))) for r in sub)
                ys_bw = tuple(float(r["aggregate_rw_bandwidth"]) for r in sub)
                per_ws.append((min_g, xs_g, ys_bw))
            slices_by_mode[mode] = MappingProxyType(
                {
                    "has_rows": True,
                    "ws_levels": ws_levels,
                    "ws_log2": ws_log2,
                    "per_ws": tuple(per_ws),
                    "scalar_bw": float(sval.get(mode, 0.0)) if isinstance(sval, Mapping) else 0.0,
                }
            )
            min_ws_by_mode[mode] = ws_levels[0]
        else:
            slices_by_mode[mode] = MappingProxyType(
                {
                    "has_rows": False,
                    "ws_levels": (),
                    "ws_log2": (),
                    "per_ws": (),
                    "scalar_bw": float(sval.get(mode, 0.0)) if isinstance(sval, Mapping) else 0.0,
                }
            )
            min_ws_by_mode[mode] = cov_min_ws

    return MappingProxyType(
        {
            "supported": True,
            "status": ev_sb.status,
            "evidence_ids": eids,
            "ref_gbps": MappingProxyType(ref_rates),
            "slices_by_mode": MappingProxyType(slices_by_mode),
            "min_ws_by_mode": MappingProxyType(min_ws_by_mode),
            "raw_value": sval,
        }
    )


def _compile_cache_transition(
    hw: HardwareProfile,
) -> Tuple[Optional[int], Optional[float], Optional[float], Mapping[str, Any]]:
    ev_cache = hw.core.get("cache_transition_curve")
    if ev_cache is None or ev_cache.support != "supported" or ev_cache.value is None:
        return None, None, None, MappingProxyType({"supported": False, "evidence_ids": (), "xs_log2": (), "ys_bw": ()})

    eids = _dedup_str_tuple(ev_cache.evidence_ids)
    cval = ev_cache.value
    rows = sorted(_extract_rows_generic(cval), key=lambda r: float(r["working_set_bytes"]))
    xs_log2 = tuple(math.log2(max(1.0, float(r["working_set_bytes"]))) for r in rows)
    ys_bw = tuple(float(r["streaming_read_bandwidth"]) for r in rows if _is_pos_num(r.get("streaming_read_bandwidth")))
    if len(ys_bw) != len(xs_log2):
        valid_pairs = [
            (math.log2(max(1.0, float(r["working_set_bytes"]))), float(r["streaming_read_bandwidth"]))
            for r in rows
            if _is_pos_num(r.get("streaming_read_bandwidth"))
        ]
        xs_log2 = tuple(p[0] for p in valid_pairs)
        ys_bw = tuple(p[1] for p in valid_pairs)

    l2_mid: Optional[float] = None
    plateau_gbps: Optional[float] = None
    l2_cap_int: Optional[int] = None
    transitions_map: Mapping[str, Any] = MappingProxyType({})

    if isinstance(cval, Mapping):
        cert_cap = cval.get("certified_max_onchip_cache_bytes")
        if isinstance(cert_cap, int) and not isinstance(cert_cap, bool) and cert_cap > 0:
            l2_cap_int = int(cert_cap)
        trans = cval.get("transitions")
        if isinstance(trans, Mapping):
            transitions_map = _freeze_structure(dict(trans))
            mid = trans.get("inferred_l2_bandwidth_midpoint_bytes")
            if _is_pos_num(mid):
                l2_mid = float(mid)
            plat = trans.get("cache_streaming_plateau_gbps")
            if _is_pos_num(plat):
                plateau_gbps = float(plat)
            inf_cap = trans.get("inferred_l2_capacity_bytes")
            if l2_cap_int is None and _is_pos_num(inf_cap):
                l2_cap_int = int(round(float(inf_cap)))
        if l2_cap_int is None and l2_mid is not None:
            l2_cap_int = int(round(l2_mid))

    peak_bw = max(ys_bw) if ys_bw else (plateau_gbps or 0.0)
    compiled_cache = MappingProxyType(
        {
            "supported": True,
            "status": ev_cache.status,
            "evidence_ids": eids,
            "xs_log2": xs_log2,
            "ys_bw": ys_bw,
            "peak_streaming_bw_gbps": peak_bw,
            "l2_midpoint_bytes": l2_mid,
            "l2_capacity_bytes": l2_cap_int,
            "cache_streaming_plateau_gbps": plateau_gbps,
            "transitions": transitions_map,
        }
    )
    return l2_cap_int, l2_mid, plateau_gbps, compiled_cache


def _compile_p31_width_slice(rows_slice: Sequence[Mapping[str, Any]], wave_width: int) -> Mapping[str, Any]:
    ind_rows = sorted(
        (r for r in rows_slice if str(r.get("pattern")) == "indirect"),
        key=lambda r: int(r["unique_64b_lines_per_wave"]),
    )
    ind_u_vals = tuple(int(r["unique_64b_lines_per_wave"]) for r in ind_rows)
    ind_xs_log2 = tuple(math.log2(max(1.0, float(u))) for u in ind_u_vals)
    ind_etas = tuple(float(r["relative_to_coalesced"]) for r in ind_rows)
    ind_u_set = frozenset(ind_u_vals)

    aff_rows = [r for r in rows_slice if str(r.get("pattern")) == "affine"]
    delta_slice = sorted(
        (
            r
            for r in aff_rows
            if int(r["active_lanes"]) == wave_width and int(r["stride_elements"]) == 1
        ),
        key=lambda r: int(r["delta_bytes"]),
    )
    d_pts = tuple(int(r["delta_bytes"]) for r in delta_slice)
    d_pts_float = tuple(float(d) for d in d_pts)
    d_slice_etas = tuple(float(r["relative_to_coalesced"]) for r in delta_slice)
    period_delta = max(1, d_pts[-1]) if d_pts else 128

    bcast_exact: Dict[Tuple[int, int], float] = {}
    bcast_wave0_eta: Optional[float] = None
    for r in aff_rows:
        if int(r["stride_elements"]) == 0:
            key_b = (int(r["delta_bytes"]), int(r["active_lanes"]))
            if key_b not in bcast_exact:
                bcast_exact[key_b] = float(r["relative_to_coalesced"])
            if int(r["delta_bytes"]) == 0 and int(r["active_lanes"]) == wave_width and bcast_wave0_eta is None:
                bcast_wave0_eta = float(r["relative_to_coalesced"])

    pos_aff_rows = [r for r in aff_rows if int(r["stride_elements"]) >= 1]
    pos_exact: Dict[Tuple[int, int, int], float] = {}
    by_ld: Dict[Tuple[int, int], List[Mapping[str, Any]]] = {}
    by_sd: Dict[Tuple[int, int], List[Mapping[str, Any]]] = {}
    by_ls: Dict[Tuple[int, int], List[Mapping[str, Any]]] = {}
    by_d0_stride: Dict[int, List[Mapping[str, Any]]] = {}

    for r in pos_aff_rows:
        al = int(r["active_lanes"])
        se = int(r["stride_elements"])
        db = int(r["delta_bytes"])
        k3 = (al, se, db)
        if k3 not in pos_exact:
            pos_exact[k3] = float(r["relative_to_coalesced"])
        by_ld.setdefault((al, db), []).append(r)
        by_sd.setdefault((se, db), []).append(r)
        by_ls.setdefault((al, se), []).append(r)
        if db == 0:
            by_d0_stride.setdefault(se, []).append(r)

    max_cov_stride = max((int(r["stride_elements"]) for r in pos_aff_rows), default=0)
    min_cov_lanes = min((int(r["active_lanes"]) for r in pos_aff_rows), default=0)
    max_cov_lanes = max((int(r["active_lanes"]) for r in pos_aff_rows), default=0)

    fixed_ld: Dict[Tuple[int, int], Tuple[Tuple[int, ...], Tuple[float, ...], Tuple[float, ...]]] = {}
    for k_ld, sub_ld in by_ld.items():
        if len(sub_ld) >= 2:
            ord_ld = sorted(sub_ld, key=lambda r: int(r["stride_elements"]))
            s_vals = tuple(int(r["stride_elements"]) for r in ord_ld)
            fixed_ld[k_ld] = (
                s_vals,
                tuple(math.log2(float(s)) for s in s_vals),
                tuple(float(r["relative_to_coalesced"]) for r in ord_ld),
            )

    fixed_sd: Dict[Tuple[int, int], Tuple[Tuple[int, ...], Tuple[float, ...], Tuple[float, ...]]] = {}
    for k_sd, sub_sd in by_sd.items():
        if len(sub_sd) >= 2:
            ord_sd = sorted(sub_sd, key=lambda r: int(r["active_lanes"]))
            l_vals = tuple(int(r["active_lanes"]) for r in ord_sd)
            fixed_sd[k_sd] = (
                l_vals,
                tuple(math.log2(max(1.0, float(x))) for x in l_vals),
                tuple(float(r["relative_to_coalesced"]) for r in ord_sd),
            )

    fixed_ls: Dict[Tuple[int, int], Tuple[Tuple[int, ...], Tuple[float, ...], Tuple[float, ...]]] = {}
    for k_ls, sub_ls in by_ls.items():
        if len(sub_ls) >= 2:
            ord_ls = sorted(sub_ls, key=lambda r: int(r["delta_bytes"]))
            d_vals = tuple(int(r["delta_bytes"]) for r in ord_ls)
            fixed_ls[k_ls] = (
                d_vals,
                tuple(float(d) for d in d_vals),
                tuple(float(r["relative_to_coalesced"]) for r in ord_ls),
            )

    d0_stride_slices: List[Tuple[int, Tuple[int, ...], Tuple[float, ...], Tuple[float, ...]]] = []
    for sv in sorted(by_d0_stride.keys()):
        ord_sv = sorted(by_d0_stride[sv], key=lambda r: int(r["active_lanes"]))
        l_sv = tuple(int(r["active_lanes"]) for r in ord_sv)
        d0_stride_slices.append(
            (
                sv,
                l_sv,
                tuple(math.log2(max(1.0, float(x))) for x in l_sv),
                tuple(float(r["relative_to_coalesced"]) for r in ord_sv),
            )
        )

    stride_slice = sorted(
        (r for r in pos_aff_rows if int(r["delta_bytes"]) == 0 and int(r["active_lanes"]) == wave_width),
        key=lambda r: int(r["stride_elements"]),
    )
    mask_slice = sorted(
        (r for r in pos_aff_rows if int(r["delta_bytes"]) == 0 and int(r["stride_elements"]) == 1),
        key=lambda r: int(r["active_lanes"]),
    )

    return MappingProxyType(
        {
            "has_indirect": bool(ind_rows),
            "ind_u_vals": ind_u_vals,
            "ind_u_set": ind_u_set,
            "ind_xs_log2": ind_xs_log2,
            "ind_etas": ind_etas,
            "has_affine": bool(aff_rows),
            "has_pos_affine": bool(pos_aff_rows),
            "period_delta": period_delta,
            "d_pts_float": d_pts_float,
            "d_slice_etas": d_slice_etas,
            "bcast_exact": MappingProxyType(bcast_exact),
            "bcast_wave0_eta": bcast_wave0_eta,
            "pos_exact": MappingProxyType(pos_exact),
            "max_cov_stride": max_cov_stride,
            "min_cov_lanes": min_cov_lanes,
            "max_cov_lanes": max_cov_lanes,
            "fixed_ld": MappingProxyType(fixed_ld),
            "fixed_sd": MappingProxyType(fixed_sd),
            "fixed_ls": MappingProxyType(fixed_ls),
            "d0_stride_slices": tuple(d0_stride_slices),
            "stride_slice_xs_log2": tuple(math.log2(float(int(r["stride_elements"]))) for r in stride_slice),
            "stride_slice_etas": tuple(float(r["relative_to_coalesced"]) for r in stride_slice),
            "mask_slice_xs_log2": tuple(math.log2(max(1.0, float(int(r["active_lanes"])))) for r in mask_slice),
            "mask_slice_etas": tuple(float(r["relative_to_coalesced"]) for r in mask_slice),
        }
    )


def _compile_access_response(hw: HardwareProfile, wave_width: int) -> Mapping[str, Any]:
    ev_p31 = hw.core.get("access_response")
    if ev_p31 is None or ev_p31.support != "supported" or ev_p31.value is None:
        return MappingProxyType({"supported": False, "evidence_ids": (), "has_rows": False})

    eids = _dedup_str_tuple(ev_p31.evidence_ids)
    all_rows = _extract_rows_generic(ev_p31.value)
    if not all_rows:
        return MappingProxyType({"supported": True, "evidence_ids": eids, "has_rows": False})

    extrap_p31 = "forbidden"
    if isinstance(ev_p31.value, CurvePayload):
        extrap_p31 = str(ev_p31.value.extrapolation or "forbidden").lower()
    elif isinstance(ev_p31.value, Mapping):
        extrap_p31 = str(ev_p31.value.get("extrapolation", "forbidden")).lower()
    extrap_forbidden = extrap_p31 == "forbidden"

    avail_widths: Dict[Tuple[str, str, str], Tuple[int, ...]] = {}
    by_mode_op_pat: Dict[Tuple[str, str, str], Set[int]] = {}
    by_mode_op_width: Dict[Tuple[str, str, int], List[Mapping[str, Any]]] = {}

    for r in all_rows:
        wm = str(r.get("working_set_mode", ""))
        op = str(r.get("op", ""))
        pat = str(r.get("pattern", ""))
        eb = int(r["element_bytes"])
        by_mode_op_pat.setdefault((wm, op, pat), set()).add(eb)
        by_mode_op_width.setdefault((wm, op, eb), []).append(r)

    for k_mop, wset in by_mode_op_pat.items():
        avail_widths[k_mop] = tuple(sorted(wset))

    eff_ww = wave_width if wave_width >= 1 else 64
    compiled_slices: Dict[Tuple[str, str, int], Mapping[str, Any]] = {}
    for k_mow, r_list in by_mode_op_width.items():
        compiled_slices[k_mow] = _compile_p31_width_slice(r_list, eff_ww)

    return MappingProxyType(
        {
            "supported": True,
            "has_rows": True,
            "evidence_ids": eids,
            "extrapolation_forbidden": extrap_forbidden,
            "avail_widths": MappingProxyType(avail_widths),
            "width_slices": MappingProxyType(compiled_slices),
        }
    )


def _compile_dependent_load_latency(hw: HardwareProfile) -> Mapping[str, Any]:
    ev_lat = hw.core.get("dependent_load_latency")
    if ev_lat is None or ev_lat.support != "supported" or ev_lat.value is None:
        return MappingProxyType({"supported": False, "evidence_ids": ()})

    eids = _dedup_str_tuple(ev_lat.evidence_ids)
    rows = _extract_rows_generic(ev_lat.value)
    val_map = ev_lat.value if isinstance(ev_lat.value, Mapping) else {}
    ref_peak_bw = float(val_map["reference_peak_hbm_read_bw_gbps"]) if _is_pos_num(val_map.get("reference_peak_hbm_read_bw_gbps")) else None
    base_raw = val_map.get("unloaded_hbm_64mib_ns")
    summary_base_ns = float(base_raw) if _is_pos_num(base_raw) else None
    summary_loaded_ns = float(val_map.get("loaded_95pct_hbm_64mib_ns", summary_base_ns)) if summary_base_ns is not None else None

    if not rows:
        return MappingProxyType(
            {
                "supported": True,
                "has_rows": False,
                "evidence_ids": eids,
                "reference_peak_hbm_read_bw_gbps": ref_peak_bw,
                "summary_base_ns": summary_base_ns,
                "summary_loaded_ns": summary_loaded_ns,
                "ws_levels": (),
                "ws_log2": (),
                "rho_slices": (),
            }
        )

    ws_levels = tuple(sorted({float(r["working_set_bytes"]) for r in rows}))
    ws_log2 = tuple(math.log2(max(1.0, w)) for w in ws_levels)
    rho_slices: List[Tuple[Tuple[float, ...], Tuple[float, ...]]] = []
    for ws_lvl in ws_levels:
        sub = [r for r in rows if float(r["working_set_bytes"]) == ws_lvl]
        coord_key = "achieved_bw_fraction" if "achieved_bw_fraction" in sub[0] else "target_bw_fraction"
        sub_sorted = sorted(sub, key=lambda r: float(r[coord_key]))
        xs_rho = tuple(float(r[coord_key]) for r in sub_sorted)
        ys_lat = tuple(float(r["dependent_load_latency_ns"]) for r in sub_sorted)
        rho_slices.append((xs_rho, ys_lat))

    return MappingProxyType(
        {
            "supported": True,
            "has_rows": True,
            "evidence_ids": eids,
            "reference_peak_hbm_read_bw_gbps": ref_peak_bw,
            "summary_base_ns": summary_base_ns,
            "summary_loaded_ns": summary_loaded_ns,
            "ws_levels": ws_levels,
            "ws_log2": ws_log2,
            "rho_slices": tuple(rho_slices),
        }
    )


def _compile_grid_dispatch(hw: HardwareProfile) -> Mapping[str, Any]:
    gd_ev = hw.core.get("grid_dispatch_curve")
    if gd_ev is None:
        return MappingProxyType({"present": False, "has_points": False, "by_threads": (), "evidence_ids": ()})

    eids = _dedup_str_tuple(gd_ev.evidence_ids)
    rows = _extract_rows_generic(gd_ev.value)
    if not rows:
        return MappingProxyType({"present": True, "has_points": False, "by_threads": (), "evidence_ids": eids})

    unit_scale_ns = 1000.0 if str(gd_ev.unit).strip().lower() in {"us", "usec", "microseconds"} else 1.0
    by_threads_raw: Dict[float, List[Tuple[float, float]]] = {}
    for r in rows:
        if "grid_ctas" not in r or "block_threads" not in r:
            continue
        out_val = r.get("batched64_device_us", r.get("dispatch_us", r.get("dispatch_ns")))
        if not _is_nonneg_num(out_val):
            continue
        bt = float(r["block_threads"])
        gc = float(r["grid_ctas"])
        by_threads_raw.setdefault(bt, []).append((gc, float(out_val) * unit_scale_ns))

    if not by_threads_raw:
        return MappingProxyType({"present": True, "has_points": False, "by_threads": (), "evidence_ids": eids})

    by_threads = tuple(
        (bt, _merge_sorted_1d_points(by_threads_raw[bt]))
        for bt in sorted(by_threads_raw.keys())
    )
    return MappingProxyType(
        {
            "present": True,
            "has_points": True,
            "by_threads": by_threads,
            "evidence_ids": eids,
        }
    )


def _compile_p33_surface(
    hw: HardwareProfile,
    batched64_device_us: Optional[float],
) -> Tuple[Optional[CompiledP33Surface], Optional[str], float]:
    ev = hw.core.get("memory_concurrency_curve")
    if ev is None or ev.support != "supported" or ev.value is None:
        return None, "HardwareProfile.core['memory_concurrency_curve'] is unavailable or unsupported", 0.0

    ev_val = ev.value
    ev_cov = ev.coverage if isinstance(ev.coverage, Mapping) else {}
    contract = dict(
        (ev_val.get("estimator_contract") if isinstance(ev_val, Mapping) else None)
        or ev_cov
        or {}
    )
    cov_pol_top = ev_cov.get("coverage_policy") if isinstance(ev_cov.get("coverage_policy"), Mapping) else {}
    ec_pol = contract.get("coverage_policy") if isinstance(contract.get("coverage_policy"), Mapping) else {}
    t_scope = str(cov_pol_top.get("timing_scope") or ec_pol.get("timing_scope") or "")
    p33_deduct_ns = (
        (batched64_device_us * 1000.0)
        if (t_scope == "batched_stream_inclusive" and batched64_device_us is not None)
        else 0.0
    )

    fver = contract.get("feature_version")
    if fver != _P33_COMPILED_FEATURE_VERSION:
        return (
            None,
            f"Unsupported P33 feature_version {fver!r}; expected {_P33_COMPILED_FEATURE_VERSION!r}",
            p33_deduct_ns,
        )

    try:
        hc = float(contract["selected_bandwidth_h_conc"])
        hl = float(contract["selected_bandwidth_h_loc"])
        ridge = float(contract["selected_ridge"])
        norm = dict(contract["feature_normalization"])
        means_list = [float(v) for v in norm["means"]]
        stds_list = [float(v) for v in norm["stds"]]
        weight_eps = float(norm.get("kernel_weight_epsilon", 1e-12))
        intercept_eps = float(norm.get("intercept_ridge_epsilon", 1e-12))
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"Invalid P33 estimator_contract: {exc}", p33_deduct_ns

    cov_policy = dict(contract.get("coverage_policy") or ev_cov.get("coverage_policy") or {})
    extrap_raw = (
        cov_policy.get("extrapolation")
        or ev_cov.get("extrapolation")
        or (ev_val.get("extrapolation") if isinstance(ev_val, Mapping) else None)
        or (
            ev_val["curve"].get("extrapolation")
            if (isinstance(ev_val, Mapping) and isinstance(ev_val.get("curve"), Mapping))
            else None
        )
        or (ev_val.extrapolation if isinstance(ev_val, CurvePayload) else None)
        or "forbidden"
    )
    extrapolation_policy = str(extrap_raw).strip().lower()

    curve_rows = _extract_rows_generic(ev_val)
    if not curve_rows:
        return None, "memory_concurrency_curve contains zero training rows", p33_deduct_ns

    dim = len(means_list)
    z_tr_list: List[Tuple[float, ...]] = []
    y_tr_list: List[float] = []
    raw_bw_list: List[float] = []

    z_rest_buckets: Dict[str, List[List[float]]] = {}
    y_buckets: Dict[str, List[float]] = {}
    raw_bw_buckets: Dict[str, List[float]] = {}
    idx_buckets: Dict[str, List[int]] = {}

    for row_idx, r in enumerate(curve_rows):
        mode_str = str(r["working_set_mode"])
        x = _p33_raw_feature_row(
            working_set_mode=mode_str,
            useful_bytes=float(r["useful_bytes"]),
            active_waves_device=float(r["active_waves_device"]),
            load_groups_q=float(r["load_groups_q"]),
            cta_span_bytes=float(r["cta_span_bytes"]),
            row_pitch_bytes=float(r["row_pitch_bytes"]),
            d_2kib=float(r["D_2KiB"]),
            d_8kib=float(r["D_8KiB"]),
            d_64kib=float(r["D_64KiB"]),
        )
        z_row = tuple((x[j] - means_list[j]) / stds_list[j] for j in range(dim))
        bw = float(r["useful_bandwidth"] if "useful_bandwidth" in r else r["useful_bandwidth_gbps"])
        ln_bw = math.log(max(1e-9, bw))

        z_tr_list.append(z_row)
        y_tr_list.append(ln_bw)
        raw_bw_list.append(bw)

        z_rest_buckets.setdefault(mode_str, []).append(list(z_row[1:]))
        y_buckets.setdefault(mode_str, []).append(ln_bw)
        raw_bw_buckets.setdefault(mode_str, []).append(bw)
        idx_buckets.setdefault(mode_str, []).append(row_idx)

    def _range_or_derived(key: str, field_name: str) -> Tuple[float, float]:
        rng = cov_policy.get(key)
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            return float(rng[0]), float(rng[1])
        vals = [float(r[field_name]) for r in curve_rows]
        return min(vals), max(vals)

    u_rng = _range_or_derived("useful_bytes_range", "useful_bytes")
    w_rng = _range_or_derived("active_waves_device_range", "active_waves_device")
    q_rng = _range_or_derived("load_groups_q_range", "load_groups_q")
    s_rng = _range_or_derived("cta_span_bytes_range", "cta_span_bytes")
    p_rng = _range_or_derived("row_pitch_bytes_range", "row_pitch_bytes")

    supported_modes = frozenset(
        str(m)
        for m in (
            cov_policy.get("supported_working_set_modes")
            or {str(r["working_set_mode"]) for r in curve_rows}
        )
    )

    z_rest_by_mode = MappingProxyType(
        {m: _readonly_f64(np.asarray(rows_m, dtype=np.float64).reshape(len(rows_m), max(0, dim - 1))) for m, rows_m in z_rest_buckets.items()}
    )
    y_by_mode = MappingProxyType(
        {m: _readonly_f64(np.asarray(vals_m, dtype=np.float64)) for m, vals_m in y_buckets.items()}
    )
    raw_bw_by_mode = MappingProxyType(
        {m: _readonly_f64(np.asarray(bws_m, dtype=np.float64)) for m, bws_m in raw_bw_buckets.items()}
    )
    global_indices_by_mode = MappingProxyType(
        {m: tuple(idxs_m) for m, idxs_m in idx_buckets.items()}
    )
    axis_bounds = MappingProxyType(
        {
            "useful_bytes": u_rng,
            "active_waves_device": w_rng,
            "load_groups_q": q_rng,
            "cta_span_bytes": s_rng,
            "row_pitch_bytes": p_rng,
        }
    )

    surface = CompiledP33Surface(
        feature_version=str(fver),
        dim=dim,
        hc=hc,
        hl=hl,
        ridge=ridge,
        weight_eps=weight_eps,
        intercept_eps=intercept_eps,
        inv_2hc2=1.0 / (2.0 * hc * hc),
        inv_2hl2=1.0 / (2.0 * hl * hl),
        means=_readonly_f64(np.asarray(means_list, dtype=np.float64)),
        stds=_readonly_f64(np.asarray(stds_list, dtype=np.float64)),
        means_tuple=tuple(means_list),
        stds_tuple=tuple(stds_list),
        z_rest_by_mode=z_rest_by_mode,
        y_by_mode=y_by_mode,
        raw_bw_by_mode=raw_bw_by_mode,
        global_indices_by_mode=global_indices_by_mode,
        z_tr=tuple(z_tr_list),
        y_tr=tuple(y_tr_list),
        raw_bw_tr=tuple(raw_bw_list),
        extrapolation_policy=extrapolation_policy,
        supported_modes=supported_modes,
        useful_bytes_range=u_rng,
        active_waves_range=w_rng,
        load_groups_range=q_rng,
        cta_span_range=s_rng,
        row_pitch_range=p_rng,
        axis_bounds=axis_bounds,
        evidence_ids=_dedup_str_tuple(ev.evidence_ids),
    )
    return surface, None, p33_deduct_ns


def _extract_core_mapping_section(hw: HardwareProfile, key: str) -> Mapping[str, Any]:
    ev = hw.core.get(key)
    if ev is None:
        return MappingProxyType({"supported": False, "status": "unknown", "value": None, "evidence_ids": ()})
    return MappingProxyType(
        {
            "supported": ev.support == "supported",
            "support": ev.support,
            "status": ev.status,
            "unit": ev.unit,
            "scope": ev.scope,
            "value": ev.value,
            "coverage": ev.coverage,
            "evidence_ids": ev.evidence_ids,
        }
    )


def _extract_pos_int_core(hw: HardwareProfile, key: str, default: int = 0) -> int:
    ev = hw.core.get(key)
    if ev is not None and ev.support == "supported" and isinstance(ev.value, int) and not isinstance(ev.value, bool):
        return int(ev.value)
    return default


def compile_profile(hw: Union[HardwareProfile, CompiledProfile]) -> CompiledProfile:
    """Compile and cache an immutable `CompiledProfile` keyed by `(hw.profile_id, profile_digest)`."""
    if isinstance(hw, CompiledProfile):
        return hw
    if not isinstance(hw, HardwareProfile):
        raise TypeError(f"Expected HardwareProfile or CompiledProfile, got {type(hw).__name__}")

    digest = profile_digest(hw)
    cache_key = (hw.profile_id, digest)
    with _PROFILE_DIGEST_LOCK:
        cached = _COMPILED_PROFILE_CACHE.get(cache_key)
        if cached is not None:
            return cached

    cu_count = hw.compute_unit_count or 0
    wave_width = hw.wave_width or 0
    max_threads_per_block = _extract_pos_int_core(hw, "max_threads_per_block", 0)
    max_shared_bytes_per_block = _extract_pos_int_core(hw, "max_shared_bytes_per_block", 0)
    device_memory_bytes = _extract_pos_int_core(hw, "device_memory_bytes", 0)
    clock_ghz = _compile_clock_ghz(hw)

    read_sec: Optional[int] = None
    write_sec: Optional[int] = None
    cache_line_b = 64
    tx_eids: Tuple[str, ...] = ()
    tx_raw = hw.refinements.transaction_model if isinstance(hw.refinements, ProfileRefinements) else None
    if isinstance(tx_raw, Mapping) and str(tx_raw.get("support", "supported")) == "supported":
        rs = tx_raw.get("read_sector_bytes")
        ws = tx_raw.get("write_sector_bytes")
        cl = tx_raw.get("cache_line_bytes")
        if isinstance(rs, int) and not isinstance(rs, bool) and rs >= 1:
            read_sec = int(rs)
        if isinstance(ws, int) and not isinstance(ws, bool) and ws >= 1:
            write_sec = int(ws)
        if isinstance(cl, int) and not isinstance(cl, bool) and cl >= 1:
            cache_line_b = int(cl)
        elif read_sec is not None and write_sec is not None:
            cache_line_b = min(read_sec, write_sec)
        elif read_sec is not None:
            cache_line_b = read_sec
        tx_eids = _dedup_str_tuple(tx_raw.get("evidence_ids") or ())

    l2_cap_b, l2_mid_b, cache_plat_gbps, comp_cache = _compile_cache_transition(hw)
    batched_us, isolated_us, delta_us, lf_ok, lf_eids, graph_model = _compile_launch_floors(hw)
    comp_stream = _compile_stream_bandwidth(hw)
    comp_p31 = _compile_access_response(hw, wave_width)
    comp_p32 = _compile_dependent_load_latency(hw)
    comp_grid = _compile_grid_dispatch(hw)
    p33_surf, p33_err, p33_deduct_ns = _compile_p33_surface(hw, batched_us)
    comp_p34_surv, comp_p34_deliv = _compile_p34_locality_domains(hw, wave_width)

    empty_arr_map: Mapping[str, np.ndarray] = MappingProxyType({})
    compiled = CompiledProfile(
        hw=hw,
        profile_id=hw.profile_id,
        profile_digest=digest,
        cu_count=cu_count,
        wave_width=wave_width,
        max_threads_per_block=max_threads_per_block,
        max_shared_bytes_per_block=max_shared_bytes_per_block,
        device_memory_bytes=device_memory_bytes,
        l2_capacity_bytes=l2_cap_b,
        l2_bandwidth_midpoint_bytes=l2_mid_b,
        cache_streaming_plateau_gbps=cache_plat_gbps,
        clock_ghz=clock_ghz,
        read_sector_bytes=read_sec,
        write_sector_bytes=write_sec,
        cache_line_bytes=cache_line_b,
        transaction_evidence_ids=tx_eids,
        batched64_device_us=batched_us,
        isolated_device_us=isolated_us,
        standalone_delta_us=delta_us,
        launch_floor_available=lf_ok,
        launch_floor_evidence_ids=lf_eids,
        p33_stream_launch_deduct_ns=p33_deduct_ns,
        graph_replay_model=graph_model,
        instruction_latency=_extract_core_mapping_section(hw, "instruction_latency"),
        instruction_rate=_extract_core_mapping_section(hw, "instruction_rate"),
        matrix_modes=_extract_core_mapping_section(hw, "matrix_modes"),
        coissue_envelope=_extract_core_mapping_section(hw, "coissue_envelope"),
        staged_transfer_modes=_extract_core_mapping_section(hw, "staged_transfer_modes"),
        residency_frontier=_extract_core_mapping_section(hw, "residency_frontier"),
        resource_realization=_extract_core_mapping_section(hw, "resource_realization"),
        residency_topology=(
            hw.refinements.residency_topology if isinstance(hw.refinements, ProfileRefinements) else None
        ),
        barrier_cost=_extract_core_mapping_section(hw, "barrier_cost"),
        shuffle_cost=_extract_core_mapping_section(hw, "shuffle_cost"),
        shared_access_profile=_extract_core_mapping_section(hw, "shared_access_profile"),
        stream_bandwidth=comp_stream,
        access_response=comp_p31,
        cache_transition_curve=comp_cache,
        dependent_load_latency=comp_p32,
        grid_dispatch_curve=comp_grid,
        p33=p33_surf,
        p33_error=p33_err,
        z_rest_by_mode=p33_surf.z_rest_by_mode if p33_surf is not None else empty_arr_map,
        y_by_mode=p33_surf.y_by_mode if p33_surf is not None else empty_arr_map,
        raw_bw_by_mode=p33_surf.raw_bw_by_mode if p33_surf is not None else empty_arr_map,
        p34_survival=comp_p34_surv,
        p34_delivery=comp_p34_deliv,
    )

    with _PROFILE_DIGEST_LOCK:
        if len(_COMPILED_PROFILE_CACHE) >= 32:
            _COMPILED_PROFILE_CACHE.clear()
        _COMPILED_PROFILE_CACHE[cache_key] = compiled
    return compiled


def ensure_compiled_profile(hw: Union[HardwareProfile, CompiledProfile]) -> CompiledProfile:
    """Return `hw` if already a `CompiledProfile`, otherwise compile and cache `HardwareProfile`."""
    if isinstance(hw, CompiledProfile):
        return hw
    if isinstance(hw, HardwareProfile):
        return compile_profile(hw)
    raise TypeError(f"hw must be a HardwareProfile or CompiledProfile, got {type(hw).__name__}")

