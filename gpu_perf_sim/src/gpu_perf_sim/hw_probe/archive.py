"""Immutable EvidenceArchive writer/reader, SHA-256 verifier, and deterministic profile builder."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from gpu_perf_sim.op_sim.profile import (
    ALLOWED_REFINEMENT_KEYS,
    ArchiveReference,
    CaptureEnvironment,
    ContentionDomain,
    DirectedLink,
    EvidenceValue,
    FabricProfile,
    HardwareProfile,
    MANDATORY_CORE_KEYS,
    ProfileRefinements,
    SCHEMA_VERSION_V1,
    TargetIdentity,
    TransportMode,
    validate_fabric_profile,
    validate_hardware_profile,
)


ARCHIVE_SCHEMA_VERSION: str = "1.0"
_SAFE_PROBE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

# Canonical default (unit, scope) pairs for the 24 mandatory HardwareProfile core observables.
DEFAULT_CORE_FIELD_SPECS: Mapping[str, Tuple[str, str]] = MappingProxyType(
    {
        "compute_unit_count": ("count", "device"),
        "wave_width": ("threads", "wave"),
        "max_threads_per_block": ("threads", "cta"),
        "device_memory_bytes": ("bytes", "device"),
        "subgroup_contract": ("descriptor", "wave"),
        "timebase": ("kHz", "device"),
        "launch_floor": ("us", "device"),
        "grid_dispatch_curve": ("us", "device"),
        "max_shared_bytes_per_block": ("bytes", "cta"),
        "residency_frontier": ("blocks_per_cu", "cu"),
        "resource_realization": ("descriptor", "cu"),
        "barrier_cost": ("cycles", "cta"),
        "shuffle_cost": ("cycles", "wave"),
        "shared_access_profile": ("bytes_per_cycle", "cu"),
        "instruction_latency": ("cycles", "wave"),
        "instruction_rate": ("ops_per_cycle_per_cu", "cu"),
        "matrix_modes": ("ops_per_cycle_per_cu", "cu"),
        "coissue_envelope": ("ratio", "cu"),
        "stream_bandwidth": ("GB/s", "device"),
        "cache_transition_curve": ("GB/s", "device"),
        "access_response": ("GB/s", "device"),
        "dependent_load_latency": ("ns", "device"),
        "memory_concurrency_curve": ("GB/s", "device"),
        "staged_transfer_modes": ("GB/s", "cu"),
    }
)


class ArchiveIntegrityError(ValueError):
    """Raised when an EvidenceArchive fails SHA-256, schema, or evidence_id uniqueness checks."""


def _reject_json_nonfinite(token: str) -> Any:
    raise ArchiveIntegrityError(f"Non-finite JSON constant {token!r} forbidden in EvidenceArchive")


def _assert_finite_recursive(obj: Any, path: str) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(obj):
            raise ArchiveIntegrityError(f"Non-finite number at {path}: {obj!r}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_finite_recursive(k, f"{path}.<key>")
            _assert_finite_recursive(v, f"{path}.{k}")
    elif isinstance(obj, (tuple, list)):
        for idx, item in enumerate(obj):
            _assert_finite_recursive(item, f"{path}[{idx}]")


def _freeze(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return MappingProxyType({str(k): _freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    return obj


def _thaw(obj: Any) -> Any:
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    if isinstance(obj, Mapping):
        return {str(k): _thaw(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_thaw(v) for v in obj]
    return obj


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(target_path: Path, content: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(target_path))
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _validate_probe_id(probe_id: str) -> None:
    if not isinstance(probe_id, str) or not _SAFE_PROBE_ID_RE.match(probe_id):
        raise ArchiveIntegrityError(
            f"Invalid probe_id {probe_id!r}; must match {_SAFE_PROBE_ID_RE.pattern}"
        )


@dataclass(frozen=True)
class ProbeRecord:
    """Immutable raw probe execution record stored in `records/<probe_id>.jsonl`."""

    evidence_id: str
    probe_id: str
    source_hash: str
    binary_hash: str
    compiler_version: str
    compile_flags: Tuple[str, ...]
    emitted_instruction_summary: Mapping[str, Any]
    resource_attributes: Mapping[str, Any]
    correctness_result: Mapping[str, Any]
    timing_samples: Union[Tuple[float, ...], Mapping[str, Any]]
    clock_samples: Tuple[float, ...]
    temperature_samples: Tuple[float, ...]
    cache_protocol: str
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_id, str) or not self.evidence_id.strip():
            raise ArchiveIntegrityError("ProbeRecord.evidence_id must be a non-empty string")
        _validate_probe_id(self.probe_id)
        if not isinstance(self.source_hash, str) or not self.source_hash.strip():
            raise ArchiveIntegrityError("ProbeRecord.source_hash must be a non-empty string")
        if not isinstance(self.binary_hash, str) or not self.binary_hash.strip():
            raise ArchiveIntegrityError("ProbeRecord.binary_hash must be a non-empty string")
        if isinstance(self.compile_flags, (str, bytes)):
            raise ArchiveIntegrityError("ProbeRecord.compile_flags must be a sequence of strings")
        if not isinstance(self.cache_protocol, str) or not self.cache_protocol.strip():
            raise ArchiveIntegrityError("ProbeRecord.cache_protocol must be a non-empty string")

        for attr_name in (
            "emitted_instruction_summary",
            "resource_attributes",
            "correctness_result",
            "payload",
        ):
            val = getattr(self, attr_name)
            if not isinstance(val, Mapping):
                raise ArchiveIntegrityError(f"ProbeRecord.{attr_name} must be a mapping")
            object.__setattr__(self, attr_name, _freeze(dict(val)))

        if isinstance(self.timing_samples, Mapping):
            frozen_timing: Any = _freeze(dict(self.timing_samples))
        elif isinstance(self.timing_samples, Iterable) and not isinstance(
            self.timing_samples, (str, bytes)
        ):
            frozen_timing = tuple(float(x) for x in self.timing_samples)
        else:
            raise ArchiveIntegrityError("ProbeRecord.timing_samples must be a sequence of floats or mapping")

        object.__setattr__(self, "compile_flags", tuple(str(f) for f in self.compile_flags))
        object.__setattr__(self, "timing_samples", frozen_timing)
        object.__setattr__(self, "clock_samples", tuple(float(x) for x in self.clock_samples))
        object.__setattr__(self, "temperature_samples", tuple(float(x) for x in self.temperature_samples))

        _assert_finite_recursive(self.to_dict(), f"ProbeRecord({self.evidence_id})")

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "probe_id": self.probe_id,
            "source_hash": self.source_hash,
            "binary_hash": self.binary_hash,
            "compiler_version": self.compiler_version,
            "compile_flags": list(self.compile_flags),
            "emitted_instruction_summary": _thaw(self.emitted_instruction_summary),
            "resource_attributes": _thaw(self.resource_attributes),
            "correctness_result": _thaw(self.correctness_result),
            "timing_samples": _thaw(self.timing_samples),
            "clock_samples": list(self.clock_samples),
            "temperature_samples": list(self.temperature_samples),
            "cache_protocol": self.cache_protocol,
            "payload": _thaw(self.payload),
        }

    def to_canonical_json_line(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProbeRecord:
        if not isinstance(data, Mapping):
            raise ArchiveIntegrityError("ProbeRecord JSON line must decode to an object")
        required = {
            "evidence_id",
            "probe_id",
            "source_hash",
            "binary_hash",
            "compiler_version",
            "compile_flags",
            "emitted_instruction_summary",
            "resource_attributes",
            "correctness_result",
            "timing_samples",
            "clock_samples",
            "temperature_samples",
            "cache_protocol",
            "payload",
        }
        missing = required - set(data.keys())
        if missing:
            raise ArchiveIntegrityError(f"ProbeRecord missing required fields: {sorted(missing)}")
        return cls(
            evidence_id=str(data["evidence_id"]),
            probe_id=str(data["probe_id"]),
            source_hash=str(data["source_hash"]),
            binary_hash=str(data["binary_hash"]),
            compiler_version=str(data["compiler_version"]),
            compile_flags=tuple(data["compile_flags"]),
            emitted_instruction_summary=data["emitted_instruction_summary"],
            resource_attributes=data["resource_attributes"],
            correctness_result=data["correctness_result"],
            timing_samples=data["timing_samples"],
            clock_samples=tuple(data["clock_samples"]),
            temperature_samples=tuple(data["temperature_samples"]),
            cache_protocol=str(data["cache_protocol"]),
            payload=data["payload"],
        )


@dataclass(frozen=True)
class RecordFileDigest:
    """Manifest integrity entry for a single `records/<probe_id>.jsonl` file."""

    relative_path: str
    probe_id: str
    sha256: str
    byte_length: int
    record_count: int
    evidence_ids: Tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_ids", tuple(str(e) for e in self.evidence_ids))

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "probe_id": self.probe_id,
            "sha256": self.sha256,
            "byte_length": self.byte_length,
            "record_count": self.record_count,
            "evidence_ids": list(self.evidence_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RecordFileDigest:
        required = {"relative_path", "probe_id", "sha256", "byte_length", "record_count", "evidence_ids"}
        missing = required - set(data.keys())
        if missing:
            raise ArchiveIntegrityError(f"Manifest record_files entry missing keys: {sorted(missing)}")
        return cls(
            relative_path=str(data["relative_path"]),
            probe_id=str(data["probe_id"]),
            sha256=str(data["sha256"]),
            byte_length=int(data["byte_length"]),
            record_count=int(data["record_count"]),
            evidence_ids=tuple(data["evidence_ids"]),
        )


@dataclass(frozen=True)
class ArchiveVerificationReport:
    """Result of deterministic `verify_archive(archive_dir)` verification."""

    valid: bool
    manifest_sha256: str
    archive_id: str
    record_file_count: int
    total_records: int
    evidence_ids: Tuple[str, ...]
    file_digests: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_ids", tuple(self.evidence_ids))
        object.__setattr__(self, "file_digests", MappingProxyType(dict(self.file_digests)))

    def __bool__(self) -> bool:
        return self.valid


def _parse_and_verify_archive_bundle(
    archive_dir: Union[str, Path],
) -> Tuple[
    ArchiveVerificationReport,
    Dict[str, Any],
    Dict[str, ProbeRecord],
    Dict[str, Tuple[ProbeRecord, ...]],
]:
    root = Path(archive_dir)
    manifest_path = root / "manifest.json"
    records_dir = root / "records"

    if not root.is_dir():
        raise ArchiveIntegrityError(f"Archive directory does not exist: {root}")
    if not manifest_path.is_file():
        raise ArchiveIntegrityError(f"Missing manifest.json in archive: {root}")

    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = _sha256_bytes(manifest_bytes)

    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"), parse_constant=_reject_json_nonfinite)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArchiveIntegrityError(f"Corrupted manifest.json in {root}: {exc}") from exc

    if not isinstance(manifest, Mapping):
        raise ArchiveIntegrityError("manifest.json root must be a JSON object")
    if manifest.get("schema_version") != ARCHIVE_SCHEMA_VERSION:
        raise ArchiveIntegrityError(
            f"Unsupported archive schema_version {manifest.get('schema_version')!r}; expected {ARCHIVE_SCHEMA_VERSION!r}"
        )

    required_manifest_keys = {"schema_version", "archive_id", "target", "environment", "record_files"}
    missing_m = required_manifest_keys - set(manifest.keys())
    if missing_m:
        raise ArchiveIntegrityError(f"manifest.json missing keys: {sorted(missing_m)}")

    archive_id = str(manifest["archive_id"])
    if not archive_id.strip():
        raise ArchiveIntegrityError("manifest.json archive_id must be non-empty")

    # Validate target and environment schemas
    TargetIdentity.from_dict(manifest["target"])
    CaptureEnvironment.from_dict(manifest["environment"])
    _assert_finite_recursive(manifest.get("host_metadata", {}), "manifest.host_metadata")

    raw_record_files = manifest["record_files"]
    if not isinstance(raw_record_files, Mapping):
        raise ArchiveIntegrityError("manifest.json record_files must be a mapping")

    # Check for untracked files inside records/
    expected_rel_paths: Set[str] = set(raw_record_files.keys())
    if records_dir.exists():
        actual_files = {
            p.relative_to(root).as_posix()
            for p in sorted(records_dir.rglob("*"))
            if p.is_file() and not p.name.startswith(".")
        }
    else:
        actual_files = set()

    unlisted = sorted(actual_files - expected_rel_paths)
    if unlisted:
        raise ArchiveIntegrityError(f"Untracked record files found outside manifest.json: {unlisted}")

    missing_files = sorted(expected_rel_paths - actual_files)
    if missing_files:
        raise ArchiveIntegrityError(f"Record files listed in manifest.json are missing on disk: {missing_files}")

    records_by_eid: Dict[str, ProbeRecord] = {}
    records_by_probe: Dict[str, Tuple[ProbeRecord, ...]] = {}
    file_digests: Dict[str, str] = {}
    ordered_eids: List[str] = []

    for rel_path in sorted(raw_record_files.keys()):
        entry = RecordFileDigest.from_dict(raw_record_files[rel_path])
        if entry.relative_path != rel_path:
            raise ArchiveIntegrityError(
                f"Manifest key {rel_path!r} mismatches entry.relative_path {entry.relative_path!r}"
            )
        _validate_probe_id(entry.probe_id)
        expected_rel = f"records/{entry.probe_id}.jsonl"
        if rel_path != expected_rel:
            raise ArchiveIntegrityError(
                f"Record file path {rel_path!r} must match canonical layout {expected_rel!r}"
            )

        fpath = root / rel_path
        fbytes = fpath.read_bytes()
        actual_sha = _sha256_bytes(fbytes)
        if actual_sha != entry.sha256:
            raise ArchiveIntegrityError(
                f"SHA-256 mismatch for {rel_path}: manifest={entry.sha256}, actual={actual_sha}"
            )
        if len(fbytes) != entry.byte_length:
            raise ArchiveIntegrityError(
                f"Byte length mismatch for {rel_path}: manifest={entry.byte_length}, actual={len(fbytes)}"
            )
        file_digests[rel_path] = actual_sha

        text = fbytes.decode("utf-8")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) != entry.record_count:
            raise ArchiveIntegrityError(
                f"Record count mismatch in {rel_path}: manifest={entry.record_count}, actual={len(lines)}"
            )

        probe_records: List[ProbeRecord] = []
        file_eids: List[str] = []
        for line_no, raw_line in enumerate(lines, start=1):
            try:
                rec_dict = json.loads(raw_line, parse_constant=_reject_json_nonfinite)
            except json.JSONDecodeError as exc:
                raise ArchiveIntegrityError(f"Invalid JSON in {rel_path}:{line_no}: {exc}") from exc
            rec = ProbeRecord.from_dict(rec_dict)
            if rec.probe_id != entry.probe_id:
                raise ArchiveIntegrityError(
                    f"Record in {rel_path}:{line_no} has probe_id={rec.probe_id!r}, expected {entry.probe_id!r}"
                )
            if rec.evidence_id in records_by_eid:
                prev_probe = records_by_eid[rec.evidence_id].probe_id
                raise ArchiveIntegrityError(
                    f"Duplicate evidence_id {rec.evidence_id!r} found in {rel_path}:{line_no} "
                    f"(already defined in probe {prev_probe!r})"
                )
            records_by_eid[rec.evidence_id] = rec
            probe_records.append(rec)
            file_eids.append(rec.evidence_id)
            ordered_eids.append(rec.evidence_id)

        if tuple(file_eids) != entry.evidence_ids:
            raise ArchiveIntegrityError(
                f"Manifest evidence_ids list mismatch for {rel_path}: "
                f"manifest={list(entry.evidence_ids)}, actual={file_eids}"
            )
        records_by_probe[entry.probe_id] = tuple(probe_records)

    report = ArchiveVerificationReport(
        valid=True,
        manifest_sha256=manifest_sha256,
        archive_id=archive_id,
        record_file_count=len(file_digests),
        total_records=len(records_by_eid),
        evidence_ids=tuple(ordered_eids),
        file_digests=file_digests,
    )
    return report, dict(manifest), records_by_eid, records_by_probe


def verify_archive(archive_dir: Union[str, Path]) -> ArchiveVerificationReport:
    """Deterministically verify archive SHA-256 digests, schema, and global evidence_id uniqueness."""
    report, _, _, _ = _parse_and_verify_archive_bundle(archive_dir)
    return report


class EvidenceArchive:
    """Verified read-only view over an immutable EvidenceArchive bundle."""

    def __init__(
        self,
        archive_dir: Path,
        report: ArchiveVerificationReport,
        manifest: Mapping[str, Any],
        records_by_eid: Mapping[str, ProbeRecord],
        records_by_probe: Mapping[str, Tuple[ProbeRecord, ...]],
    ) -> None:
        self._archive_dir = archive_dir
        self._report = report
        self._target = TargetIdentity.from_dict(manifest["target"])
        self._environment = CaptureEnvironment.from_dict(manifest["environment"])
        self._host_metadata = _freeze(dict(manifest.get("host_metadata") or {}))
        self._records_by_eid = MappingProxyType(dict(records_by_eid))
        self._records_by_probe = MappingProxyType(dict(records_by_probe))

    @classmethod
    def load(cls, archive_dir: Union[str, Path]) -> EvidenceArchive:
        root = Path(archive_dir)
        report, manifest, by_eid, by_probe = _parse_and_verify_archive_bundle(root)
        return cls(root, report, manifest, by_eid, by_probe)

    @property
    def archive_dir(self) -> Path:
        return self._archive_dir

    @property
    def archive_id(self) -> str:
        return self._report.archive_id

    @property
    def manifest_sha256(self) -> str:
        return self._report.manifest_sha256

    @property
    def target(self) -> TargetIdentity:
        return self._target

    @property
    def environment(self) -> CaptureEnvironment:
        return self._environment

    @property
    def host_metadata(self) -> Mapping[str, Any]:
        return self._host_metadata

    @property
    def evidence_ids(self) -> FrozenSet[str]:
        return frozenset(self._records_by_eid.keys())

    @property
    def probe_ids(self) -> Tuple[str, ...]:
        return tuple(sorted(self._records_by_probe.keys()))

    def has_evidence(self, evidence_id: str) -> bool:
        return evidence_id in self._records_by_eid

    def get_record(self, evidence_id: str) -> ProbeRecord:
        if evidence_id not in self._records_by_eid:
            raise KeyError(f"Unknown evidence_id: {evidence_id!r}")
        return self._records_by_eid[evidence_id]

    def get_probe_records(self, probe_id: str) -> Tuple[ProbeRecord, ...]:
        return self._records_by_probe.get(probe_id, ())

    def all_records(self) -> Tuple[ProbeRecord, ...]:
        """Return all ProbeRecords in deterministic `(probe_id, evidence_id)` order."""
        ordered: List[ProbeRecord] = []
        for pid in sorted(self._records_by_probe.keys()):
            ordered.extend(sorted(self._records_by_probe[pid], key=lambda r: r.evidence_id))
        return tuple(ordered)

    def archive_reference(self, uri: str = "manifest.json") -> ArchiveReference:
        return ArchiveReference(uri=uri, sha256=self.manifest_sha256)


class EvidenceArchiveWriter:
    """Append-only atomic writer for EvidenceArchive directories."""

    def __init__(
        self,
        archive_dir: Union[str, Path],
        *,
        archive_id: str,
        target: Union[TargetIdentity, Mapping[str, Any]],
        environment: Union[CaptureEnvironment, Mapping[str, Any]],
        host_metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self._root = Path(archive_dir)
        self._records_dir = self._root / "records"
        self._manifest_path = self._root / "manifest.json"
        if not archive_id.strip():
            raise ArchiveIntegrityError("archive_id must be a non-empty string")
        self._archive_id = archive_id
        self._target = (
            target if isinstance(target, TargetIdentity) else TargetIdentity.from_dict(target)
        )
        self._environment = (
            environment
            if isinstance(environment, CaptureEnvironment)
            else CaptureEnvironment.from_dict(environment)
        )
        self._host_metadata = dict(host_metadata or {})
        _assert_finite_recursive(self._host_metadata, "host_metadata")

        self._root.mkdir(parents=True, exist_ok=True)
        self._records_dir.mkdir(parents=True, exist_ok=True)

        if self._manifest_path.exists():
            _, existing_manifest, _, _ = _parse_and_verify_archive_bundle(self._root)
            if existing_manifest["archive_id"] != self._archive_id:
                raise ArchiveIntegrityError(
                    f"Existing archive_id {existing_manifest['archive_id']!r} != {self._archive_id!r}"
                )
        else:
            self._write_manifest({})

    @property
    def archive_dir(self) -> Path:
        return self._root

    def _write_manifest(self, record_files: Mapping[str, RecordFileDigest]) -> str:
        manifest_obj = {
            "schema_version": ARCHIVE_SCHEMA_VERSION,
            "archive_id": self._archive_id,
            "target": self._target.to_dict(),
            "environment": self._environment.to_dict(),
            "host_metadata": self._host_metadata,
            "record_files": {
                rel: record_files[rel].to_dict() for rel in sorted(record_files.keys())
            },
        }
        encoded = (
            json.dumps(manifest_obj, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
            + b"\n"
        )
        _atomic_write_bytes(self._manifest_path, encoded)
        return _sha256_bytes(encoded)

    def append_record(self, record: ProbeRecord) -> str:
        """Atomically append a single immutable ProbeRecord and return new manifest SHA-256."""
        return self.append_records((record,))

    def append_records(self, records: Sequence[ProbeRecord]) -> str:
        """Atomically append a batch of ProbeRecords (preserving append-only immutability)."""
        if not records:
            return verify_archive(self._root).manifest_sha256

        _, existing_manifest, existing_by_eid, _ = _parse_and_verify_archive_bundle(self._root)

        batch_eids: Set[str] = set()
        by_probe_new: Dict[str, List[ProbeRecord]] = {}
        for rec in records:
            if not isinstance(rec, ProbeRecord):
                raise ArchiveIntegrityError("append_records requires ProbeRecord instances")
            if rec.evidence_id in existing_by_eid:
                raise ArchiveIntegrityError(
                    f"Cannot overwrite existing immutable evidence_id {rec.evidence_id!r}"
                )
            if rec.evidence_id in batch_eids:
                raise ArchiveIntegrityError(
                    f"Duplicate evidence_id {rec.evidence_id!r} inside append_records batch"
                )
            batch_eids.add(rec.evidence_id)
            by_probe_new.setdefault(rec.probe_id, []).append(rec)

        record_files: Dict[str, RecordFileDigest] = {
            rel: RecordFileDigest.from_dict(entry)
            for rel, entry in dict(existing_manifest["record_files"]).items()
        }

        for probe_id in sorted(by_probe_new.keys()):
            rel_path = f"records/{probe_id}.jsonl"
            target_file = self._root / rel_path
            existing_bytes = target_file.read_bytes() if target_file.exists() else b""
            if existing_bytes and not existing_bytes.endswith(b"\n"):
                existing_bytes += b"\n"

            appended_lines = "".join(
                r.to_canonical_json_line() + "\n" for r in by_probe_new[probe_id]
            ).encode("utf-8")
            combined_bytes = existing_bytes + appended_lines
            _atomic_write_bytes(target_file, combined_bytes)

            prev_eids = record_files[rel_path].evidence_ids if rel_path in record_files else ()
            prev_count = record_files[rel_path].record_count if rel_path in record_files else 0
            new_eids = prev_eids + tuple(r.evidence_id for r in by_probe_new[probe_id])

            record_files[rel_path] = RecordFileDigest(
                relative_path=rel_path,
                probe_id=probe_id,
                sha256=_sha256_bytes(combined_bytes),
                byte_length=len(combined_bytes),
                record_count=prev_count + len(by_probe_new[probe_id]),
                evidence_ids=new_eids,
            )

        manifest_sha = self._write_manifest(record_files)
        verify_archive(self._root)
        return manifest_sha

    def open_reader(self) -> EvidenceArchive:
        return EvidenceArchive.load(self._root)


class DeterministicProfileBuilder:
    """Deterministic HardwareProfile and FabricProfile reconstructor from an EvidenceArchive."""

    def __init__(self, archive: Union[EvidenceArchive, str, Path]) -> None:
        self._archive = (
            archive if isinstance(archive, EvidenceArchive) else EvidenceArchive.load(archive)
        )

    @property
    def archive(self) -> EvidenceArchive:
        return self._archive

    def build_hardware_profile(
        self,
        *,
        profile_id: Optional[str] = None,
        archive_uri: str = "manifest.json",
        extractors: Optional[Mapping[str, Callable[[EvidenceArchive], EvidenceValue]]] = None,
        core_overrides: Optional[Mapping[str, EvidenceValue]] = None,
        refinements: Optional[Union[ProfileRefinements, Mapping[str, Any]]] = None,
        fill_missing_unknown: bool = True,
    ) -> HardwareProfile:
        """Deterministically assemble and validate a HardwareProfile v1.0 from archive records."""
        resolved_id = profile_id or self._archive.archive_id
        core_map: Dict[str, EvidenceValue] = {}
        refinement_dict: Dict[str, Any] = {k: None for k in ALLOWED_REFINEMENT_KEYS}

        # 1. Deterministic replay of ProbeRecord payloads in (probe_id, evidence_id) order
        for rec in self._archive.all_records():
            payload_core = rec.payload.get("core_fields")
            if isinstance(payload_core, Mapping):
                for key in sorted(payload_core.keys()):
                    raw_ev = dict(payload_core[key])
                    if not raw_ev.get("evidence_ids"):
                        raw_ev["evidence_ids"] = [rec.evidence_id]
                    core_map[str(key)] = EvidenceValue.from_dict(raw_ev)

            payload_ref = rec.payload.get("refinements")
            if isinstance(payload_ref, Mapping):
                for rkey in sorted(payload_ref.keys()):
                    if rkey not in ALLOWED_REFINEMENT_KEYS:
                        raise ArchiveIntegrityError(
                            f"Record {rec.evidence_id!r} specifies unknown refinement {rkey!r}"
                        )
                    if payload_ref[rkey] is not None:
                        refinement_dict[rkey] = payload_ref[rkey]

        # 2. Pure deterministic extractor functions
        if extractors:
            for key in sorted(extractors.keys()):
                core_map[key] = extractors[key](self._archive)

        # 3. Explicit caller overrides
        if core_overrides:
            for key in sorted(core_overrides.keys()):
                core_map[key] = core_overrides[key]

        # 4. Deterministic unknown fallback for unprobed mandatory keys when requested
        if fill_missing_unknown:
            for key in MANDATORY_CORE_KEYS:
                if key not in core_map:
                    unit, scope = DEFAULT_CORE_FIELD_SPECS[key]
                    core_map[key] = EvidenceValue(
                        status="unknown",
                        support="unverified",
                        unit=unit,
                        scope=scope,
                        value=None,
                        coverage={},
                        uncertainty=None,
                        evidence_ids=(),
                        reason=f"Observable {key!r} not present in EvidenceArchive {self._archive.archive_id!r}",
                    )

        resolved_refinements = (
            refinements
            if isinstance(refinements, ProfileRefinements)
            else ProfileRefinements.from_dict(refinements if refinements is not None else refinement_dict)
        )

        profile = HardwareProfile(
            schema_version=SCHEMA_VERSION_V1,
            profile_id=resolved_id,
            target=self._archive.target,
            environment=self._archive.environment,
            evidence_archive=self._archive.archive_reference(uri=archive_uri),
            core=core_map,
            refinements=resolved_refinements,
        )
        validate_hardware_profile(profile, archive=self._archive)
        return profile

    def build_fabric_profile(
        self,
        *,
        profile_id: Optional[str] = None,
        archive_uri: str = "manifest.json",
        endpoints: Optional[Sequence[str]] = None,
    ) -> FabricProfile:
        """Deterministically assemble and validate a FabricProfile v1.0 from archive records."""
        resolved_id = profile_id or f"{self._archive.archive_id}-fabric"
        ep_list: List[str] = list(endpoints) if endpoints else []
        links: Dict[str, DirectedLink] = {}
        domains: Dict[str, ContentionDomain] = {}
        routing_opts: List[Mapping[str, Any]] = []
        modes: Dict[str, TransportMode] = {}
        service_curves: Dict[str, EvidenceValue] = {}
        cap_limits: Dict[str, EvidenceValue] = {}

        for rec in self._archive.all_records():
            fab = rec.payload.get("fabric")
            if not isinstance(fab, Mapping):
                continue
            for ep in fab.get("endpoints", ()):
                if str(ep) not in ep_list:
                    ep_list.append(str(ep))
            for raw_dl in fab.get("directed_links", ()):
                dl_d = dict(raw_dl)
                if not dl_d.get("evidence_ids"):
                    dl_d["evidence_ids"] = [rec.evidence_id]
                dl = DirectedLink.from_dict(dl_d)
                links[dl.link_id] = dl
            for raw_cd in fab.get("contention_domains", ()):
                cd_d = dict(raw_cd)
                if not cd_d.get("evidence_ids"):
                    cd_d["evidence_ids"] = [rec.evidence_id]
                cd = ContentionDomain.from_dict(cd_d)
                domains[cd.domain_id] = cd
            for ro in fab.get("routing_options", ()):
                routing_opts.append(dict(ro))
            for raw_tm in fab.get("transport_modes", ()):
                tm_d = dict(raw_tm)
                if not tm_d.get("evidence_ids"):
                    tm_d["evidence_ids"] = [rec.evidence_id]
                tm = TransportMode.from_dict(tm_d)
                modes[tm.mode_id] = tm
            for ck, raw_ev in dict(fab.get("measured_service_curves", {})).items():
                ev_d = dict(raw_ev)
                if not ev_d.get("evidence_ids"):
                    ev_d["evidence_ids"] = [rec.evidence_id]
                service_curves[str(ck)] = EvidenceValue.from_dict(ev_d)
            for lk, raw_ev in dict(fab.get("certified_capacity_limits", {})).items():
                ev_d = dict(raw_ev)
                if not ev_d.get("evidence_ids"):
                    ev_d["evidence_ids"] = [rec.evidence_id]
                cap_limits[str(lk)] = EvidenceValue.from_dict(ev_d)

        profile = FabricProfile(
            schema_version=SCHEMA_VERSION_V1,
            profile_id=resolved_id,
            endpoints=tuple(ep_list),
            directed_links=tuple(links[k] for k in sorted(links.keys())),
            contention_domains=tuple(domains[k] for k in sorted(domains.keys())),
            routing_options=tuple(routing_opts),
            transport_modes=tuple(modes[k] for k in sorted(modes.keys())),
            measured_service_curves={k: service_curves[k] for k in sorted(service_curves.keys())},
            certified_capacity_limits={k: cap_limits[k] for k in sorted(cap_limits.keys())},
            evidence_archive=self._archive.archive_reference(uri=archive_uri),
        )
        validate_fabric_profile(profile, archive=self._archive)
        return profile


def build_hardware_profile_from_archive(
    archive_dir: Union[str, Path, EvidenceArchive],
    *,
    profile_id: Optional[str] = None,
    archive_uri: str = "manifest.json",
    extractors: Optional[Mapping[str, Callable[[EvidenceArchive], EvidenceValue]]] = None,
    core_overrides: Optional[Mapping[str, EvidenceValue]] = None,
    refinements: Optional[Union[ProfileRefinements, Mapping[str, Any]]] = None,
    fill_missing_unknown: bool = True,
) -> HardwareProfile:
    """Convenience function reconstructing a deterministic HardwareProfile v1.0 from an archive."""
    return DeterministicProfileBuilder(archive_dir).build_hardware_profile(
        profile_id=profile_id,
        archive_uri=archive_uri,
        extractors=extractors,
        core_overrides=core_overrides,
        refinements=refinements,
        fill_missing_unknown=fill_missing_unknown,
    )
