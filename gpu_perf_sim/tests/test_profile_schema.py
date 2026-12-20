"""Unit tests for HardwareProfile v1.0, FabricProfile v1.0, EvidenceArchive, and maca_asm_parser."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import pytest

from gpu_perf_sim.hw_probe.archive import (
    ArchiveIntegrityError,
    EvidenceArchive,
    EvidenceArchiveWriter,
    ProbeRecord,
    build_hardware_profile_from_archive,
    verify_archive,
)
from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import (
    DEFAULT_MXCC_PATH,
    compile_maca_binary,
    compile_xcore1000_assembly,
    parse_xcore1000_asm,
    parse_xcore1000_asm_file,
)
from gpu_perf_sim.op_sim.profile import (
    ArchiveReference,
    CaptureEnvironment,
    ContentionDomain,
    CurvePayload,
    DirectedLink,
    EvidenceValue,
    FabricProfile,
    HardwareProfile,
    MANDATORY_CORE_KEYS,
    ProfileRefinements,
    ProfileValidationError,
    RegisterPool,
    ResidencyTopology,
    SharedMemoryPool,
    TargetIdentity,
    TransportMode,
    dump_fabric_profile_json,
    dump_hardware_profile_json,
    load_fabric_profile,
    load_fabric_profile_json,
    load_hardware_profile,
    load_hardware_profile_json,
    save_fabric_profile,
    save_hardware_profile,
    validate_fabric_profile,
    validate_hardware_profile,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_ROOT = PROJECT_ROOT / "validation" / "fixtures" / "phase1_v1_1"
PILOT1_W4_CAND0_ASM = (
    FIXTURES_ROOT
    / "pilot1"
    / "w4_forensic"
    / "w4_weighted_gather_layernorm_bf16__cand0_k0_14.s"
)
PILOT1_RESIDENCY_ASM = FIXTURES_ROOT / "pilot1" / "pilot1_residency.s"


def _make_sample_residency_topology() -> ResidencyTopology:
    vec_pool = RegisterPool(
        pool_id="vector_0",
        consumers=("vector", "matrix"),
        accounting_unit="lane_register",
        allocation_scope="wave",
        partition_count=4,
        capacity_per_partition=512,
        allocation_quantum=8,
        combine_rule="independent",
        capacity_candidates=(512,),
        evidence_ids=("p10.regs.vec.001",),
    )
    scalar_pool = RegisterPool(
        pool_id="scalar_0",
        consumers=("scalar",),
        accounting_unit="wave_register",
        allocation_scope="wave",
        partition_count=4,
        capacity_per_partition=704,
        allocation_quantum=16,
        combine_rule="independent",
        capacity_candidates=(672, 688, 704, 720, 736, 752),
        evidence_ids=("p10.regs.scalar.001",),
    )
    smem_pool = SharedMemoryPool(
        pool_id="shared_0",
        capacity_bytes=65536,
        allocation_scope="cta",
        allocation_quantum_bytes=512,
        reserved_bytes=0,
        combine_rule="sum_then_round",
        carveout_id="default",
        evidence_ids=("p10.shared.001",),
    )
    return ResidencyTopology(
        max_blocks_per_cu=32,
        max_threads_per_cu=2048,
        max_waves_per_partition=8,
        wave_placement_rule="pooled_partitions",
        register_pools=(vec_pool, scalar_pool),
        shared_memory_pools=(smem_pool,),
    )


def _make_valid_core() -> Dict[str, EvidenceValue]:
    mem_curve = CurvePayload(
        axes=(
            {"name": "active_waves", "unit": "count"},
            {"name": "load_groups", "unit": "count"},
            {"name": "cta_span", "unit": "bytes"},
        ),
        outputs=({"name": "useful_bandwidth", "unit": "GB/s"},),
        rows=(
            {"active_waves": 8, "load_groups": 2, "cta_span": 256, "useful_bandwidth": 1420.5, "replicate_id": 0},
            {"active_waves": 8, "load_groups": 2, "cta_span": 256, "useful_bandwidth": 1425.0, "replicate_id": 1},
            {"active_waves": 16, "load_groups": 2, "cta_span": 256, "useful_bandwidth": 1580.2, "replicate_id": 0},
        ),
        interpolation="regime_local",
        extrapolation="forbidden",
    )
    dispatch_curve = CurvePayload(
        axes=({"name": "grid_ctas", "unit": "count"},),
        outputs=({"name": "dispatch_us", "unit": "us"},),
        rows=(
            {"grid_ctas": 1, "dispatch_us": 3.4},
            {"grid_ctas": 1024, "dispatch_us": 4.9},
        ),
        interpolation="piecewise_linear",
        extrapolation="forbidden",
    )

    core: Dict[str, EvidenceValue] = {
        "compute_unit_count": EvidenceValue(
            status="measured",
            support="supported",
            unit="count",
            scope="device",
            value=104,
            evidence_ids=("p00.inv.001",),
        ),
        "wave_width": EvidenceValue(
            status="measured",
            support="supported",
            unit="threads",
            scope="wave",
            value=64,
            evidence_ids=("p00.inv.001",),
        ),
        "max_threads_per_block": EvidenceValue(
            status="documented",
            support="supported",
            unit="threads",
            scope="cta",
            value=1024,
            evidence_ids=("p00.inv.001",),
        ),
        "device_memory_bytes": EvidenceValue(
            status="measured",
            support="supported",
            unit="bytes",
            scope="device",
            value=68719476736,
            evidence_ids=("p00.inv.001",),
        ),
        "subgroup_contract": EvidenceValue(
            status="measured",
            support="supported",
            unit="descriptor",
            scope="wave",
            value={"lockstep_wave": True, "masked_cross_lane_ops": True},
            evidence_ids=("p00.inv.002",),
        ),
        "timebase": EvidenceValue(
            status="measured",
            support="supported",
            unit="kHz",
            scope="device",
            value=1600000,
            evidence_ids=("p00.inv.003",),
        ),
        "launch_floor": EvidenceValue(
            status="measured",
            support="supported",
            unit="us",
            scope="device",
            value=3.35,
            evidence_ids=("p01.disp.001",),
        ),
        "grid_dispatch_curve": EvidenceValue(
            status="measured",
            support="supported",
            unit="us",
            scope="device",
            value=dispatch_curve,
            evidence_ids=("p01.disp.002",),
        ),
        "max_shared_bytes_per_block": EvidenceValue(
            status="measured",
            support="supported",
            unit="bytes",
            scope="cta",
            value=65536,
            evidence_ids=("p10.shared.001",),
        ),
        "residency_frontier": EvidenceValue(
            status="measured",
            support="supported",
            unit="blocks_per_cu",
            scope="cu",
            value={"max_blocks_per_cu": 32, "max_waves_per_cu": 32},
            evidence_ids=("p10.regs.vec.001", "p10.regs.scalar.001"),
        ),
        "resource_realization": EvidenceValue(
            status="inferred",
            support="supported",
            unit="descriptor",
            scope="cu",
            value={"smem_combine_rule": "sum_then_round", "smem_quantum_bytes": 512},
            evidence_ids=("p10.shared.001",),
        ),
        "barrier_cost": EvidenceValue(
            status="measured",
            support="supported",
            unit="cycles",
            scope="cta",
            value=48.0,
            evidence_ids=("p11.sync.001",),
        ),
        "shuffle_cost": EvidenceValue(
            status="measured",
            support="supported",
            unit="cycles",
            scope="wave",
            value=16.0,
            evidence_ids=("p11.sync.002",),
        ),
        "shared_access_profile": EvidenceValue(
            status="measured",
            support="supported",
            unit="bytes_per_cycle",
            scope="cu",
            value={"contiguous_b128": 128.0, "broadcast_b128": 128.0},
            evidence_ids=("p11.sync.003",),
        ),
        "instruction_latency": EvidenceValue(
            status="measured",
            support="supported",
            unit="cycles",
            scope="wave",
            value={"fma_f32": 4.0, "iadd_u32": 4.0},
            evidence_ids=("p20.arith.001",),
        ),
        "instruction_rate": EvidenceValue(
            status="measured",
            support="supported",
            unit="ops_per_cycle_per_cu",
            scope="cu",
            value={"fma_f32": 256.0},
            evidence_ids=("p20.arith.002",),
        ),
        "matrix_modes": EvidenceValue(
            status="measured",
            support="supported",
            unit="TFLOP/s",
            scope="device",
            value={
                "f16_16x16x16": {
                    "status": "measured",
                    "support": "supported",
                    "throughput": 284.0,
                    "evidence_ids": ["p21.mma.001"],
                },
                "f8_e4m3_16x16x32": {
                    "status": "unknown",
                    "support": "unsupported",
                    "value": None,
                    "throughput": None,
                    "reason": "Mode not supported on target ISA",
                },
            },
            evidence_ids=("p21.mma.001",),
        ),
        "coissue_envelope": EvidenceValue(
            status="measured",
            support="supported",
            unit="ratio",
            scope="cu",
            value={"mma_plus_shared_load_chi": 0.08},
            evidence_ids=("p21.mma.002",),
        ),
        "stream_bandwidth": EvidenceValue(
            status="measured",
            support="supported",
            unit="GB/s",
            scope="device",
            value={"read": 1680.0, "write": 1590.0, "copy": 1640.0},
            evidence_ids=("p30.stream.001",),
        ),
        "cache_transition_curve": EvidenceValue(
            status="unknown",
            support="unverified",
            unit="GB/s",
            scope="device",
            value=None,
            reason="Cache working-set sweep pending",
        ),
        "access_response": EvidenceValue(
            status="measured",
            support="supported",
            unit="GB/s",
            scope="device",
            value={"stride_1": 1650.0, "stride_32": 210.0},
            evidence_ids=("p31.tx.001",),
        ),
        "dependent_load_latency": EvidenceValue(
            status="measured",
            support="supported",
            unit="ns",
            scope="device",
            value={"unloaded_dram_ns": 295.0},
            evidence_ids=("p32.chase.001",),
        ),
        "memory_concurrency_curve": EvidenceValue(
            status="measured",
            support="supported",
            unit="GB/s",
            scope="device",
            value=mem_curve,
            evidence_ids=("p33.mempar.001",),
        ),
        "staged_transfer_modes": EvidenceValue(
            status="measured",
            support="supported",
            unit="GB/s",
            scope="cu",
            value={"async_global_to_shared_128b": 15.8},
            evidence_ids=("p40.stage.001",),
        ),
    }
    return core


def _make_valid_hardware_profile(manifest_sha256: str = "a" * 64) -> HardwareProfile:
    return HardwareProfile(
        schema_version="1.0",
        profile_id="test-device-v1-capture",
        target=TargetIdentity(
            vendor="vendor-alpha",
            architecture="arch-gen1",
            device_id="gpu-0",
            partition_id="default",
        ),
        environment=CaptureEnvironment(
            driver_version="3.8.0",
            sdk_version="3.8.0",
            compiler_version="19.0.0",
            compiler_flags=("-O3", "-std=c++17"),
            clock_policy="observed",
        ),
        evidence_archive=ArchiveReference(
            uri="evidence/manifest.json",
            sha256=manifest_sha256,
        ),
        core=_make_valid_core(),
        refinements=ProfileRefinements(
            residency_topology=_make_sample_residency_topology(),
            transaction_model=None,
            memory_credit_model=None,
            locality_domains=None,
        ),
    )


def _make_probe_record(evidence_id: str, probe_id: str, payload: Dict[str, Any] | None = None) -> ProbeRecord:
    return ProbeRecord(
        evidence_id=evidence_id,
        probe_id=probe_id,
        source_hash="11" * 32,
        binary_hash="22" * 32,
        compiler_version="clang-19.0",
        compile_flags=("-O3", "-std=c++17"),
        emitted_instruction_summary={"total_instructions": 64, "spill_ops": 0},
        resource_attributes={"num_regs": 24, "shared_bytes": 512, "local_bytes": 0},
        correctness_result={"passed": True, "max_rel_err": 0.0},
        timing_samples=(20.1, 20.2, 20.0),
        clock_samples=(1600.0, 1600.0, 1600.0),
        temperature_samples=(52.0, 52.5, 52.5),
        cache_protocol="rotating_cold_buffers",
        payload=payload or {},
    )


def test_hardware_profile_round_trip_and_24_keys(tmp_path: Path) -> None:
    assert len(MANDATORY_CORE_KEYS) == 24
    profile = _make_valid_hardware_profile()
    validate_hardware_profile(profile)

    assert profile.wave_width == 64
    assert profile.warp_size == 64
    assert profile.compute_unit_count == 104

    json_str = dump_hardware_profile_json(profile)
    parsed_raw = json.loads(json_str)
    assert parsed_raw["schema_version"] == "1.0"
    assert list(parsed_raw["core"].keys()) == list(MANDATORY_CORE_KEYS)
    assert "wave_width" in parsed_raw["core"]
    assert "warp_size" not in parsed_raw["core"]
    assert "warp_size" not in parsed_raw

    reloaded = load_hardware_profile_json(json_str)
    assert reloaded == profile
    assert dump_hardware_profile_json(reloaded) == json_str

    file_path = tmp_path / "hw_profile.json"
    save_hardware_profile(profile, file_path)
    from_disk = load_hardware_profile(file_path)
    assert from_disk == profile


def test_fabric_profile_round_trip_and_validation(tmp_path: Path) -> None:
    service_curve = CurvePayload(
        axes=({"name": "message_bytes", "unit": "bytes"},),
        outputs=({"name": "bandwidth", "unit": "GB/s"},),
        rows=(
            {"message_bytes": 4096, "bandwidth": 3.2},
            {"message_bytes": 67108864, "bandwidth": 44.8},
        ),
        interpolation="piecewise_linear",
        extrapolation="forbidden",
    )
    fabric = FabricProfile(
        schema_version="1.0",
        profile_id="node8-fabric-v1",
        endpoints=("gpu0", "gpu1"),
        directed_links=(
            DirectedLink(
                source="gpu0",
                destination="gpu1",
                alpha_us=1.9,
                sustained_GBps=45.0,
                certified_max_GBps=64.0,
                domain_ids=("switch_0",),
                evidence_ids=("p50.p2p.001",),
            ),
            DirectedLink(
                source="gpu1",
                destination="gpu0",
                alpha_us=1.9,
                sustained_GBps=44.8,
                certified_max_GBps=64.0,
                domain_ids=("switch_0",),
                evidence_ids=("p50.p2p.002",),
            ),
        ),
        contention_domains=(
            ContentionDomain(
                domain_id="switch_0",
                kind="shared_bridge",
                certified_capacity_GBps=64.0,
                sustained_capacity_GBps=56.0,
                member_links=("gpu0->gpu1", "gpu1->gpu0"),
                incidence_weights={"gpu0->gpu1": 1.0, "gpu1->gpu0": 1.0},
                evidence_ids=("p50.cut.001",),
            ),
        ),
        routing_options=({"route_id": "direct_peer", "hops": 1},),
        transport_modes=(
            TransportMode(
                mode_id="peer_dma",
                support="supported",
                status="measured",
                alpha_us=1.9,
                sustained_GBps=45.0,
                alignment_bytes=16,
                evidence_ids=("p50.p2p.001",),
            ),
            TransportMode(
                mode_id="remote_rdma",
                support="unsupported",
                status="unknown",
                alpha_us=None,
                sustained_GBps=None,
                reason="Single-node capture without RDMA NIC",
            ),
        ),
        measured_service_curves={
            "p2p_unidirectional": EvidenceValue(
                status="measured",
                support="supported",
                unit="GB/s",
                scope="link",
                value=service_curve,
                evidence_ids=("p50.p2p.001",),
            )
        },
        certified_capacity_limits={
            "node_bisection": EvidenceValue(
                status="documented",
                support="supported",
                unit="GB/s",
                scope="fabric",
                value=128.0,
                evidence_ids=("p50.cut.001",),
            )
        },
        evidence_archive=ArchiveReference(uri="evidence/manifest.json", sha256="b" * 64),
    )

    validate_fabric_profile(fabric)
    encoded = dump_fabric_profile_json(fabric)
    reloaded = load_fabric_profile_json(encoded)
    assert reloaded == fabric

    out = tmp_path / "fabric_profile.json"
    save_fabric_profile(fabric, out)
    assert load_fabric_profile(out) == fabric


def test_hardware_profile_rejects_missing_or_extra_core_keys_and_bad_schema_version() -> None:
    base_dict = _make_valid_hardware_profile().to_dict()

    # Missing 1 of the 24 mandatory keys
    missing_one = json.loads(json.dumps(base_dict))
    del missing_one["core"]["staged_transfer_modes"]
    with pytest.raises(ProfileValidationError, match="24 mandatory keys"):
        load_hardware_profile_json(json.dumps(missing_one))

    # Extra 25th key
    extra_one = json.loads(json.dumps(base_dict))
    extra_one["core"]["nonexistent_25th_key"] = extra_one["core"]["wave_width"]
    with pytest.raises(ProfileValidationError, match="24 mandatory keys"):
        load_hardware_profile_json(json.dumps(extra_one))

    # Unknown schema_version
    bad_ver = json.loads(json.dumps(base_dict))
    bad_ver["schema_version"] = "2.0"
    with pytest.raises(ProfileValidationError, match="schema_version"):
        load_hardware_profile_json(json.dumps(bad_ver))

    # Unknown status with non-null value or missing reason
    bad_unknown_val = json.loads(json.dumps(base_dict))
    bad_unknown_val["core"]["cache_transition_curve"]["value"] = 123.0
    with pytest.raises(ProfileValidationError, match="value must be None"):
        load_hardware_profile_json(json.dumps(bad_unknown_val))

    bad_unknown_reason = json.loads(json.dumps(base_dict))
    bad_unknown_reason["core"]["cache_transition_curve"]["reason"] = "   "
    with pytest.raises(ProfileValidationError, match="non-empty string"):
        load_hardware_profile_json(json.dumps(bad_unknown_reason))


def test_nan_and_inf_rejected_in_objects_and_raw_json() -> None:
    with pytest.raises(ProfileValidationError, match="Non-finite"):
        EvidenceValue(
            status="measured",
            support="supported",
            unit="GB/s",
            scope="device",
            value=math.nan,
            evidence_ids=("e1",),
        )

    with pytest.raises(ProfileValidationError, match="Non-finite"):
        CurvePayload(
            axes=({"name": "x", "unit": "bytes"},),
            outputs=({"name": "y", "unit": "GB/s"},),
            rows=({"x": 64, "y": math.inf},),
        )

    raw_json_with_nan = (
        dump_hardware_profile_json(_make_valid_hardware_profile()).replace("3.35", "NaN", 1)
    )
    with pytest.raises(ProfileValidationError, match="non-finite"):
        load_hardware_profile_json(raw_json_with_nan)


def test_curve_payload_duplicate_coordinates_and_units() -> None:
    # Missing explicit unit
    with pytest.raises(ProfileValidationError, match="unit"):
        CurvePayload(
            axes=({"name": "active_waves", "unit": ""},),
            outputs=({"name": "bw", "unit": "GB/s"},),
            rows=({"active_waves": 4, "bw": 500.0},),
        )

    # Duplicate coordinate without replicate_id -> rejected
    with pytest.raises(ProfileValidationError, match="duplicate curve coordinate"):
        CurvePayload(
            axes=({"name": "active_waves", "unit": "count"},),
            outputs=({"name": "bw", "unit": "GB/s"},),
            rows=(
                {"active_waves": 8, "bw": 900.0},
                {"active_waves": 8, "bw": 905.0},
            ),
        )

    # Duplicate coordinate with identical replicate_id -> rejected
    with pytest.raises(ProfileValidationError, match="replicate_id"):
        CurvePayload(
            axes=({"name": "active_waves", "unit": "count"},),
            outputs=({"name": "bw", "unit": "GB/s"},),
            rows=(
                {"active_waves": 8, "bw": 900.0, "replicate_id": 1},
                {"active_waves": 8, "bw": 905.0, "replicate_id": 1},
            ),
        )


def test_unsupported_modes_never_serialized_as_zero_throughput() -> None:
    base = _make_valid_hardware_profile().to_dict()

    # Case 1: Top-level unsupported EvidenceValue with numeric 0
    bad_top = json.loads(json.dumps(base))
    bad_top["core"]["staged_transfer_modes"] = {
        "status": "documented",
        "support": "unsupported",
        "unit": "GB/s",
        "scope": "cu",
        "value": 0.0,
        "coverage": {},
        "uncertainty": None,
        "evidence_ids": ["p40.stage.001"],
        "reason": "No hardware async engine",
    }
    with pytest.raises(ProfileValidationError, match="numeric zero"):
        load_hardware_profile_json(json.dumps(bad_top))

    # Case 2: Nested mode entry inside matrix_modes with support="unsupported" and throughput=0
    bad_nested = json.loads(json.dumps(base))
    bad_nested["core"]["matrix_modes"]["value"]["f8_e4m3_16x16x32"] = {
        "status": "documented",
        "support": "unsupported",
        "throughput": 0.0,
        "reason": "Mode absent",
    }
    with pytest.raises(ProfileValidationError, match="numeric zero"):
        load_hardware_profile_json(json.dumps(bad_nested))

    # Case 3: Fabric TransportMode unsupported with sustained_GBps = 0.0
    bad_tm = FabricProfile(
        profile_id="bad-fab",
        endpoints=("g0", "g1"),
        directed_links=(),
        contention_domains=(),
        routing_options=(),
        transport_modes=(
            TransportMode(
                mode_id="nvlink_like",
                support="unsupported",
                status="documented",
                sustained_GBps=0.0,
                reason="Not wired",
            ),
        ),
        measured_service_curves={},
        certified_capacity_limits={},
        evidence_archive=ArchiveReference(uri="manifest.json", sha256="c" * 64),
    )
    with pytest.raises(ProfileValidationError, match="0 throughput"):
        validate_fabric_profile(bad_tm)


def test_evidence_archive_sha256_integrity_uniqueness_and_deterministic_builder(
    tmp_path: Path,
) -> None:
    archive_dir = tmp_path / "evidence_bundle"
    target = TargetIdentity(
        vendor="vendor-alpha",
        architecture="arch-gen1",
        device_id="gpu-0",
    )
    env = CaptureEnvironment(
        driver_version="3.8.0",
        sdk_version="3.8.0",
        compiler_version="clang-19.0",
        compiler_flags=("-O3", "-std=c++17"),
        clock_policy="observed",
    )
    writer = EvidenceArchiveWriter(
        archive_dir,
        archive_id="capture-session-001",
        target=target,
        environment=env,
        host_metadata={"kernel": "linux"},
    )

    # Populate all evidence IDs referenced by _make_valid_hardware_profile()
    sample_profile = _make_valid_hardware_profile()
    all_eids = set()
    for ev in sample_profile.core.values():
        all_eids.update(ev.evidence_ids)
    assert sample_profile.refinements.residency_topology is not None
    for rp in sample_profile.refinements.residency_topology.register_pools:
        all_eids.update(rp.evidence_ids)
    for sp in sample_profile.refinements.residency_topology.shared_memory_pools:
        all_eids.update(sp.evidence_ids)

    records = []
    for eid in sorted(all_eids):
        probe_prefix = eid.split(".")[0]
        payload: Dict[str, Any] = {}
        if eid == "p00.inv.001":
            payload["core_fields"] = {
                "compute_unit_count": {
                    "status": "measured",
                    "support": "supported",
                    "unit": "count",
                    "scope": "device",
                    "value": 104,
                },
                "wave_width": {
                    "status": "measured",
                    "support": "supported",
                    "unit": "threads",
                    "scope": "wave",
                    "value": 64,
                },
            }
        records.append(_make_probe_record(eid, probe_prefix, payload=payload))

    manifest_sha = writer.append_records(records)
    report = verify_archive(archive_dir)
    assert report.valid is True
    assert report.manifest_sha256 == manifest_sha
    assert report.total_records == len(all_eids)

    reader = EvidenceArchive.load(archive_dir)
    linked_profile = _make_valid_hardware_profile(manifest_sha256=reader.manifest_sha256)
    validate_hardware_profile(linked_profile, archive=reader)

    # Missing evidence_id must fail archive resolution
    bad_dict = linked_profile.to_dict()
    bad_dict["core"]["launch_floor"]["evidence_ids"] = ["p01.nonexistent.999"]
    with pytest.raises(ProfileValidationError, match="Unresolved evidence_ids"):
        load_hardware_profile_json(json.dumps(bad_dict), archive=reader)

    # Duplicate evidence_id append must be rejected by immutable writer
    with pytest.raises(ArchiveIntegrityError, match="immutable evidence_id"):
        writer.append_record(_make_probe_record("p00.inv.001", "p00"))

    # Deterministic profile reconstruction produces byte-identical JSON across runs
    built_a = build_hardware_profile_from_archive(archive_dir, fill_missing_unknown=True)
    built_b = build_hardware_profile_from_archive(archive_dir, fill_missing_unknown=True)
    assert dump_hardware_profile_json(built_a) == dump_hardware_profile_json(built_b)
    assert built_a.compute_unit_count == 104
    assert built_a.wave_width == 64

    # Tampering a single byte in records/p00.jsonl must fail SHA-256 verification
    p00_path = archive_dir / "records" / "p00.jsonl"
    orig_bytes = p00_path.read_bytes()
    p00_path.write_bytes(orig_bytes.replace(b"1600.0", b"1601.0", 1))
    with pytest.raises(ArchiveIntegrityError, match="SHA-256 mismatch"):
        verify_archive(archive_dir)
    p00_path.write_bytes(orig_bytes)
    assert verify_archive(archive_dir).valid is True


def test_maca_asm_parser_against_pilot1_assembly() -> None:
    if PILOT1_W4_CAND0_ASM.is_file():
        parsed = parse_xcore1000_asm_file(PILOT1_W4_CAND0_ASM, kernels_only=True)
        assert "c550_dvfs_clock_burn" in parsed
        assert "c550_k_0" in parsed

        burn = parsed["c550_dvfs_clock_burn"]
        assert burn["num_mt_regs"] == 10
        assert burn["num_st_regs"] == 12
        assert burn["max_warps_per_peu"] == 8
        assert burn["lds_raw_bytes"] == 0
        assert burn["bsm_size"] == 0
        assert burn["spills"]["has_spill"] is False
        assert burn["instruction_counts"]["mma"] == 36

        k0 = parsed["c550_k_0"]
        assert k0["num_mt_regs"] == 38
        assert k0["mtreg_size_units"] == 5
        assert k0["allocated_mt_regs_per_thread"] == 40
        assert k0["num_st_regs"] == 28
        assert k0["streg_size_units"] == 2
        assert k0["allocated_st_regs_per_warp"] == 32
        assert k0["max_warps_per_peu"] == 8
        assert k0["lds_raw_bytes"] == 32
        assert k0["bsm_size"] == 1
        assert k0["bsm_allocated_bytes"] == 512
        assert k0["spills"] == {
            "has_spill": False,
            "spill_op_count": 0,
            "private_size": 0,
            "priv_segm_on": 0,
            "streg_prvt_segm_size_on": 0,
        }
        ic = k0["instruction_counts"]
        assert ic["ldg_b128"] == 3
        assert ic["fma"] == 19
        assert ic["barrier"] == 5
        assert ic["bperm"] == 24
        assert ic["gvmcnt"] == 8
        assert ic["bsm"] == 8
        assert ic["spill_ops"] == 0
    elif PILOT1_RESIDENCY_ASM.is_file():
        parsed = parse_xcore1000_asm_file(PILOT1_RESIDENCY_ASM, kernels_only=True)
        assert len(parsed) >= 100
        sample = next(iter(parsed.values()))
        assert sample["num_mt_regs"] is not None
        assert sample["num_st_regs"] is not None
        assert sample["max_warps_per_peu"] is not None
        assert sample["spills"]["has_spill"] is False
    else:
        pytest.fail("Expected Pilot 1 .s artifact in validation/fixtures/phase1_v1_1/pilot1/ for parser verification")


@pytest.mark.skipif(not DEFAULT_MXCC_PATH.is_file(), reason="mxcc toolchain not installed")
def test_mxcc_compile_check_adapter_harness_mma_and_bsm(tmp_path: Path) -> None:
    src_cu = tmp_path / "check_wave1_compile.cu"
    asm_s = tmp_path / "check_wave1_compile.s"
    exe_bin = tmp_path / "check_wave1_compile"
    src_include = PROJECT_ROOT / "src"

    src_cu.write_text(
        """
#include "gpu_perf_sim/hw_probe/adapters/maca.hpp"
#include "gpu_perf_sim/hw_probe/common/harness.hpp"
#include "gpu_perf_sim/hw_probe/common/measurement.hpp"
#include "gpu_perf_sim/hw_probe/common/validation.hpp"
#include "gpu_perf_sim/hw_probe/extensions/native_matrix/maca_mma.hpp"
#include "gpu_perf_sim/hw_probe/extensions/native_transfer/maca_bsm.hpp"

__global__ __launch_bounds__(64) void tiny_compile_check_kernel(
    float* out,
    const gpu_probe::ext::maca_mma::Int4* in_vec,
    int gate) {
    __shared__ gpu_probe::ext::maca_mma::Int4 tile[64];
    int lane = gpu_probe::lane_id();
    gpu_probe::ext::maca_bsm::ldg_b128_bsm_async(&tile[lane], &in_vec[lane]);
    gpu_probe::ext::maca_bsm::wait_gvmcnt_and_sync_cta<0>();

    gpu_probe::ext::maca_mma::Int2 ab{0x3c003c00, 0x3c003c00};
    gpu_probe::ext::maca_mma::Float4 acc{0.0f, 0.0f, 0.0f, 0.0f};
    acc = gpu_probe::ext::maca_mma::mma_16x16x16_f16(ab, ab, acc);
    float v = gpu_probe::shfl_xor_f32(acc[0] + float(tile[lane][0]), 1);
    gpu_probe::anti_dce_conditional_sink(&out[lane], v, gate);
}

int main(int argc, char** argv) {
    auto opts = gpu_probe::parse_cli(argc, argv);
    return opts.reps > 0 ? 0 : 1;
}
""",
        encoding="utf-8",
    )

    compile_xcore1000_assembly(src_cu, asm_s, include_dirs=[src_include])
    compile_maca_binary(src_cu, exe_bin, include_dirs=[src_include])
    assert asm_s.is_file()
    assert exe_bin.is_file()

    kernels = parse_xcore1000_asm(asm_s.read_text(encoding="utf-8"))
    kmeta = next(v for k, v in kernels.items() if "tiny_compile_check_kernel" in k)
    assert kmeta["spills"]["has_spill"] is False
    assert kmeta["bsm_size"] == 2
    assert kmeta["lds_raw_bytes"] == 1024
    assert kmeta["instruction_counts"]["ldg_b128"] == 1
    assert kmeta["instruction_counts"]["ldg_bsm"] == 1
    assert kmeta["instruction_counts"]["mma"] == 1
    assert kmeta["instruction_counts"]["bperm"] == 1
    assert kmeta["instruction_counts"]["gvmcnt"] == 1
