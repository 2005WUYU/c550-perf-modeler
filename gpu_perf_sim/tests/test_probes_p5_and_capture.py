"""Unit and integration tests for Probe P5 (`p50_fabric` / `run_p5.py`) and `capture.py`."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from gpu_perf_sim.hw_probe.archive import ArchiveIntegrityError, EvidenceArchive, verify_archive
from gpu_perf_sim.hw_probe.capture import (
    assemble_capture_from_parts,
    execute_requested_probes,
    main as capture_cli_main,
    parse_requested_probes,
)
from gpu_perf_sim.hw_probe.probes.run_p5 import (
    _resolve_isolated_child_env_and_device_arg,
    parse_p50_raw_to_records_and_fabric,
    rebuild_p5_bundle_from_existing_part,
)
from gpu_perf_sim.op_sim.profile import (
    CurvePayload,
    DirectedLink,
    FabricProfile,
    HardwareProfile,
    MANDATORY_CORE_KEYS,
    ProfileValidationError,
    audit_fabric_certified_capacity_replay,
    load_fabric_profile,
    load_hardware_profile,
    validate_fabric_profile,
    validate_hardware_profile,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_ROOT = PROJECT_ROOT / "validation" / "fixtures" / "phase1_v1_1"
SMOKE_4GPU_PART_PATH = FIXTURES_ROOT / "phase1_capture" / "part_p5_4gpu_smoke.json"


def _make_synthetic_4gpu_raw_p50() -> Dict[str, Any]:
    """Create a deterministic 4-GPU raw `p50_fabric` payload matching the exact C++ JSON schema."""
    sizes = [4096, 65536, 1048576, 16777216, 67108864]
    endpoints = ["gpu0", "gpu1", "gpu2", "gpu3"]
    bdfs = ["0000:87:00.0", "0000:ae:00.0", "0000:c2:00.0", "0000:d7:00.0"]

    devices = [
        {
            "rank": r,
            "runtime_device_id": r,
            "endpoint_id": endpoints[r],
            "name": "MetaX C550",
            "compute_unit_count": 104,
            "wave_width": 64,
            "clock_rate_khz": 1600000,
            "device_memory_bytes": 68719476736,
            "l2_cache_bytes": 33554432,
            "async_engine_count": 2,
            "pci_domain": 0,
            "pci_bus": int(bdfs[r].split(":")[1], 16),
            "pci_device": 0,
            "pci_bdf": bdfs[r],
            "numa_node": 1,
            "local_cpulist": "48-95",
        }
        for r in range(4)
    ]

    matrix = [[0 if i == j else 1 for j in range(4)] for i in range(4)]

    def _build_f1_mode(mode: str, mech: str, bidir: bool, base_alpha: float, sust_bw: float) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                sweep = []
                for sz in sizes:
                    med_us = base_alpha + sz / (sust_bw * 1e3)
                    gbps = sz / (med_us * 1e3)
                    pt: Dict[str, Any] = {
                        "bytes": sz,
                        "median_us": med_us,
                        "iqr_us": 0.25,
                        "gbps": gbps,
                        "payload_verified": True,
                        "block_medians_us": [med_us * 0.999, med_us, med_us * 1.001],
                        "samples_us": [med_us] * 9,
                    }
                    if bidir:
                        pt["duplex_gbps"] = 2.0 * gbps
                    sweep.append(pt)
                entry: Dict[str, Any] = {
                    "mode": mode,
                    "mechanism": mech,
                    "directionality": "bidirectional" if bidir else "unidirectional",
                    "src": i,
                    "dst": j,
                    "src_endpoint": endpoints[i],
                    "dst_endpoint": endpoints[j],
                    "same_numa": True,
                    "supported": True,
                    "alpha_us": base_alpha,
                    "t_min_size_us": sweep[0]["median_us"],
                    "sustained_gbps": sweep[-1]["gbps"],
                    "peak_gbps": sweep[-1]["gbps"],
                    "size_sweep": sweep,
                }
                if bidir:
                    entry["duplex_sustained_gbps"] = 2.0 * sweep[-1]["gbps"]
                rows.append(entry)
        return rows

    fan_rows: List[Dict[str, Any]] = []
    for root in (0, 2):
        peers_all = [(root + s) % 4 for s in (1, 2, 3)]
        for direction in ("fanout", "fanin"):
            for mech in ("dma_peer_async", "cu_remote_store"):
                for sizing in ("fixed_aggregate_64mib", "fixed_per_peer_16mib"):
                    for k in (1, 2, 3):
                        bpp = ((64 * 1024 * 1024) // k) & ~4095 if sizing == "fixed_aggregate_64mib" else 16 * 1024 * 1024
                        tot = bpp * k
                        if direction == "fanout" and mech == "dma_peer_async":
                            agg_bw = 52.0
                        elif direction == "fanout":
                            agg_bw = 48.5 + 21.5 * (k - 1)
                        else:
                            agg_bw = (50.0 if mech == "dma_peer_async" else 45.0) * k
                        med_us = tot / (agg_bw * 1e3)
                        fan_rows.append(
                            {
                                "direction": direction,
                                "mechanism": mech,
                                "sizing_mode": sizing,
                                "root": root,
                                "root_endpoint": endpoints[root],
                                "peers": peers_all[:k],
                                "k": k,
                                "bytes_per_peer": bpp,
                                "total_bytes": tot,
                                "supported": True,
                                "median_us": med_us,
                                "iqr_us": 1.2,
                                "aggregate_gbps": agg_bw,
                                "per_peer_gbps": agg_bw / k,
                                "payload_verified": True,
                                "block_medians_us": [med_us] * 3,
                                "samples_us": [med_us] * 9,
                            }
                        )

    striped_rows: List[Dict[str, Any]] = []
    for mech, egress_64m in (("dma_peer_async", 49.75), ("cu_remote_store", 80.88)):
        for label, bpp, scale in (
            ("per_gpu_1mib", 349440, 0.15),
            ("per_gpu_16mib", 5592320, 0.72),
            ("per_gpu_64mib", 22369536, 1.00),
            ("fixed_16mib_per_peer", 16777216, 0.94),
        ):
            tx_b = bpp * 3
            eg_bw = egress_64m * scale
            med_us = tx_b / (eg_bw * 1e3)
            striped_rows.append(
                {
                    "label": label,
                    "mechanism": mech,
                    "ngpu": 4,
                    "peers_per_gpu": 3,
                    "target_per_gpu_bytes": tx_b,
                    "bytes_per_peer": bpp,
                    "per_gpu_tx_bytes": tx_b,
                    "per_gpu_tx_plus_rx_bytes": 2 * tx_b,
                    "cluster_total_tx_bytes": 4 * tx_b,
                    "supported": True,
                    "median_us": med_us,
                    "iqr_us": 2.0,
                    "per_gpu_egress_gbps": eg_bw,
                    "per_gpu_duplex_tx_rx_gbps": 2.0 * eg_bw,
                    "cluster_aggregate_tx_gbps": 4.0 * eg_bw,
                    "per_link_gbps": eg_bw / 3.0,
                    "payload_verified": True,
                    "block_medians_us": [med_us] * 3,
                    "samples_us": [med_us] * 9,
                }
            )

    return {
        "probe_id": "p50_fabric",
        "gate_id": "G9",
        "schema_version": "1.0",
        "ngpu": 4,
        "randomized_blocks": 3,
        "reps_per_block": 3,
        "total_timed_reps_per_condition": 9,
        "warmup_reps": 2,
        "seed": 123456789,
        "kernel_runtime_attributes": {
            "p2p_remote_copy_u4_kernel": {
                "block_threads": 256,
                "num_regs": 52,
                "shared_bytes": 0,
                "local_bytes": 0,
                "max_threads_per_block": 256,
                "occupancy_max_active_blocks_per_cu": 8,
            }
        },
        "f0_topology": {
            "ngpu": 4,
            "total_directed_pairs": 12,
            "supported_directed_pairs": 12,
            "full_mesh_p2p": True,
            "numa_exposed": True,
            "is_multi_numa": False,
            "devices": devices,
            "numa_groups": {"numa_1": [0, 1, 2, 3]},
            "representative_roots": [0, 2],
            "p2p_can_access": matrix,
            "p2p_enabled": matrix,
        },
        "f1_directed_pairs": {
            "message_sizes_bytes": sizes,
            "unidirectional_dma": _build_f1_mode("unidirectional_dma", "dma_peer_async", False, 9.4, 55.2),
            "unidirectional_cu": _build_f1_mode("unidirectional_cu", "cu_remote_store", False, 11.8, 49.5),
            "bidirectional_dma": _build_f1_mode("bidirectional_dma", "dma_peer_async", True, 11.0, 50.8),
            "bidirectional_cu": _build_f1_mode("bidirectional_cu", "cu_remote_store", True, 13.5, 45.4),
        },
        "f2_multi_peer": {
            "fanout_fanin": fan_rows,
            "striped_bidirectional_tx_rx": striped_rows,
        },
        "payload_verification": {
            "encoding_scheme": "src_rank_dst_rank_word_idx_splitmix64_u32",
            "all_passed": True,
            "checks_run": 552,
            "passed_checks": 552,
            "failed_checks": 0,
            "total_words_verified": 2404579840,
            "total_bytes_verified": 9618319360,
            "mismatch_words": 0,
        },
    }


def _make_mock_asm_kernels() -> Dict[str, Dict[str, Any]]:
    return {
        "p2p_remote_copy_u4_kernel": {
            "num_mt_regs": 52,
            "allocated_mt_regs_per_thread": 56,
            "num_st_regs": 16,
            "allocated_st_regs_per_warp": 16,
            "max_warps_per_peu": 8,
            "lds_raw_bytes": 0,
            "bsm_allocated_bytes": 0,
            "spills": {"has_spill": False, "spill_op_count": 0},
            "instruction_counts": {"total_instructions": 48, "ldg_b128": 4, "stg": 4, "spill_ops": 0},
        }
    }


def _build_mock_p0_to_p4_parts(parts_dir: Path) -> List[Path]:
    """Create deterministic mock `part_p0_p1.json`, `part_p2_p4.json`, and `part_p3.json`."""
    parts_dir.mkdir(parents=True, exist_ok=True)
    target = {
        "vendor": "metax",
        "architecture": "xcore1000",
        "device_id": "metax_c550",
        "partition_id": "default",
    }
    env = {
        "driver_version": "3.4.3",
        "sdk_version": "3.8.0.23",
        "compiler_version": "mxcc-19.0",
        "compiler_flags": ["-O3", "-std=c++17"],
        "clock_policy": "observed",
    }

    dispatch_curve = CurvePayload(
        axes=({"name": "grid_ctas", "unit": "count"},),
        outputs=({"name": "dispatch_us", "unit": "us"},),
        rows=({"grid_ctas": 1, "dispatch_us": 3.4}, {"grid_ctas": 1024, "dispatch_us": 4.8}),
        interpolation="piecewise_linear",
        extrapolation="forbidden",
    ).to_dict()

    mem_curve = CurvePayload(
        axes=({"name": "active_waves", "unit": "count"},),
        outputs=({"name": "useful_bandwidth", "unit": "GB/s"},),
        rows=({"active_waves": 8, "useful_bandwidth": 1410.0}, {"active_waves": 16, "useful_bandwidth": 1595.0}),
        interpolation="regime_local",
        extrapolation="forbidden",
    ).to_dict()

    cache_curve = CurvePayload(
        axes=({"name": "working_set_bytes", "unit": "bytes"},),
        outputs=({"name": "bandwidth", "unit": "GB/s"},),
        rows=(
            {"working_set_bytes": 4194304, "bandwidth": 3100.0},
            {"working_set_bytes": 134217728, "bandwidth": 1640.0},
        ),
        interpolation="regime_local",
        extrapolation="forbidden",
    ).to_dict()

    def _ev(unit: str, scope: str, val: Any, eid: str) -> Dict[str, Any]:
        return {
            "status": "measured",
            "support": "supported",
            "unit": unit,
            "scope": scope,
            "value": val,
            "coverage": {},
            "uncertainty": None,
            "evidence_ids": [eid],
            "reason": None,
        }

    p0_p1 = {
        "schema_version": "1.0",
        "part_id": "part_p0_p1",
        "probe_family": "P0_P1",
        "target": target,
        "environment": env,
        "capture_metadata": {"elapsed_wall_seconds": 35.0},
        "sentinel": {
            "within_drift_budget": True,
            "numerical_valid": True,
            "relative_drift": 0.008,
        },
        "records": [
            {
                "evidence_id": "p00.inv.001",
                "probe_id": "p00",
                "source_hash": "aa" * 32,
                "binary_hash": "bb" * 32,
                "compiler_version": "mxcc-19.0",
                "compile_flags": ["-O3", "-std=c++17"],
                "emitted_instruction_summary": {"total_instructions": 32, "spill_ops": 0},
                "resource_attributes": {"num_regs": 16},
                "correctness_result": {"passed": True},
                "timing_samples": [3.4, 3.41, 3.39],
                "clock_samples": [1600.0],
                "temperature_samples": [34.0],
                "cache_protocol": "cold",
                "payload": {
                    "core_fields": {
                        "compute_unit_count": _ev("count", "device", 104, "p00.inv.001"),
                        "wave_width": _ev("threads", "wave", 64, "p00.inv.001"),
                        "max_threads_per_block": _ev("threads", "cta", 1024, "p00.inv.001"),
                        "device_memory_bytes": _ev("bytes", "device", 68719476736, "p00.inv.001"),
                        "subgroup_contract": _ev("descriptor", "wave", {"lockstep_wave": True}, "p00.inv.001"),
                        "timebase": _ev("kHz", "device", 1600000, "p00.inv.001"),
                        "launch_floor": _ev("us", "device", 3.4, "p00.inv.001"),
                        "grid_dispatch_curve": _ev("us", "device", dispatch_curve, "p00.inv.001"),
                    }
                },
            },
            {
                "evidence_id": "p10.res.001",
                "probe_id": "p10",
                "source_hash": "cc" * 32,
                "binary_hash": "dd" * 32,
                "compiler_version": "mxcc-19.0",
                "compile_flags": ["-O3", "-std=c++17"],
                "emitted_instruction_summary": {"total_instructions": 64, "spill_ops": 0},
                "resource_attributes": {"num_regs": 24},
                "correctness_result": {"passed": True},
                "timing_samples": [12.0, 12.1, 11.9],
                "clock_samples": [1600.0],
                "temperature_samples": [35.0],
                "cache_protocol": "warm",
                "payload": {
                    "core_fields": {
                        "max_shared_bytes_per_block": _ev("bytes", "cta", 65536, "p10.res.001"),
                        "residency_frontier": _ev("blocks_per_cu", "cu", {"max_waves_per_cu": 32}, "p10.res.001"),
                        "resource_realization": _ev("descriptor", "cu", {"smem_quantum_bytes": 512}, "p10.res.001"),
                        "barrier_cost": _ev("cycles", "cta", 48.0, "p10.res.001"),
                        "shuffle_cost": _ev("cycles", "wave", 16.0, "p10.res.001"),
                        "shared_access_profile": _ev("bytes_per_cycle", "cu", {"b128": 128.0}, "p10.res.001"),
                    },
                    "refinements": {
                        "residency_topology": {
                            "max_blocks_per_cu": 32,
                            "max_threads_per_cu": 2048,
                            "max_waves_per_partition": 8,
                            "wave_placement_rule": "pooled_partitions",
                            "register_pools": [
                                {
                                    "pool_id": "vector_0",
                                    "consumers": ["vector", "matrix"],
                                    "accounting_unit": "lane_register",
                                    "allocation_scope": "wave",
                                    "partition_count": 4,
                                    "capacity_per_partition": 512,
                                    "allocation_quantum": 8,
                                    "combine_rule": "independent",
                                    "capacity_candidates": [512],
                                    "evidence_ids": ["p10.res.001"],
                                }
                            ],
                            "shared_memory_pools": [
                                {
                                    "pool_id": "shared_0",
                                    "capacity_bytes": 65536,
                                    "allocation_scope": "cta",
                                    "allocation_quantum_bytes": 512,
                                    "reserved_bytes": 0,
                                    "combine_rule": "sum_then_round",
                                    "carveout_id": "default",
                                    "evidence_ids": ["p10.res.001"],
                                }
                            ],
                        }
                    },
                },
            },
        ],
    }

    # Intentionally put `core_fields` at top-level of part_p2_p4 to test top-level folding in capture.py
    p2_p4 = {
        "schema_version": "1.0",
        "part_id": "part_p2_p4",
        "probe_family": "P2_P4",
        "target": target,
        "environment": {
            **env,
            "compiler_flags": ["-x", "maca", "-std=c++17", "-O3", "-target-cpu", "xcore1000"],
        },
        "capture_metadata": {"elapsed_wall_seconds": 25.0},
        "sentinel_session": {
            "within_drift_budget": True,
            "max_allowed_drift": 0.05,
            "max_intra_probe_relative_drift": 0.009,
            "max_cross_probe_session_relative_drift": 0.011,
        },
        "records": [
            {
                "evidence_id": "p20.compute.001",
                "probe_id": "p20",
                "source_hash": "ee" * 32,
                "binary_hash": "ff" * 32,
                "compiler_version": "mxcc-19.0",
                "compile_flags": ["-x", "maca", "-std=c++17", "-O3", "-target-cpu", "xcore1000"],
                "emitted_instruction_summary": {"total_instructions": 96, "spill_ops": 0},
                "resource_attributes": {"num_regs": 32},
                "correctness_result": {"passed": True},
                "timing_samples": [25.0, 25.1, 24.9],
                "clock_samples": [1600.0],
                "temperature_samples": [36.0],
                "cache_protocol": "register_resident",
                "payload": {},
            }
        ],
        "core_fields": {
            "instruction_latency": _ev("cycles", "wave", {"fma_f32": 4.0}, "p20.compute.001"),
            "instruction_rate": _ev("ops_per_cycle_per_cu", "cu", {"fma_f32": 256.0}, "p20.compute.001"),
            "matrix_modes": _ev(
                "TFLOP/s",
                "device",
                {
                    "bf16_16x16x16": {
                        "status": "measured",
                        "support": "supported",
                        "throughput": 284.0,
                        "evidence_ids": ["p20.compute.001"],
                    }
                },
                "p20.compute.001",
            ),
            "coissue_envelope": _ev("ratio", "cu", {"mma_shared_chi": 0.08}, "p20.compute.001"),
            "staged_transfer_modes": _ev("GB/s", "cu", {"ldg_b128_bsm_async": 15.9}, "p20.compute.001"),
        },
    }

    mem_ev = _ev("GB/s", "device", mem_curve, "p30.mem.001")
    mem_ev["coverage"] = {
        "selected_bandwidth_h_conc": 0.35,
        "selected_bandwidth_h_loc": 0.70,
        "selected_ridge": 0.05,
        "feature_version": "p33_multiscale_local_linear_ridge_v1_1",
        "feature_normalization": {"means": [0.0] * 9, "stds": [1.0] * 9},
        "row_quality_flags": {"unstable_training_rows": 0},
        "coverage_policy": {"extrapolation": "forbidden"},
    }

    p3 = {
        "schema_version": "1.0",
        "part_id": "part_p3",
        "probe_family": "P3",
        "target": target,
        "environment": env,
        "capture_metadata": {"elapsed_wall_seconds": 40.0},
        "sentinel_session": {
            "within_drift_budget": True,
            "max_allowed_drift": 0.05,
            "max_intra_probe_relative_drift": 0.012,
            "max_cross_probe_session_relative_drift": 0.015,
        },
        "records": [
            {
                "evidence_id": "p30.mem.001",
                "probe_id": "p30",
                "source_hash": "12" * 32,
                "binary_hash": "34" * 32,
                "compiler_version": "mxcc-19.0",
                "compile_flags": ["-O3", "-std=c++17"],
                "emitted_instruction_summary": {"total_instructions": 52, "spill_ops": 0},
                "resource_attributes": {"num_regs": 28},
                "correctness_result": {"passed": True},
                "timing_samples": [41.2, 41.3, 41.1],
                "clock_samples": [1600.0],
                "temperature_samples": [37.0],
                "cache_protocol": "rotating_cold_buffers",
                "payload": {
                    "core_fields": {
                        "stream_bandwidth": _ev("GB/s", "device", {"copy": 1640.0}, "p30.mem.001"),
                        "cache_transition_curve": _ev("GB/s", "device", cache_curve, "p30.mem.001"),
                        "access_response": _ev("GB/s", "device", {"stride_1": 1650.0}, "p30.mem.001"),
                        "dependent_load_latency": _ev("ns", "device", {"dram_ns": 295.0}, "p30.mem.001"),
                        "memory_concurrency_curve": mem_ev,
                    }
                },
            }
        ],
    }

    paths: List[Path] = []
    for fname, obj in (
        ("part_p0_p1.json", p0_p1),
        ("part_p2_p4.json", p2_p4),
        ("part_p3.json", p3),
    ):
        p = parts_dir / fname
        p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        paths.append(p)
    return paths


def test_p50_synthetic_and_live_4gpu_schema_payload_and_fabric_validation() -> None:
    raw = _make_synthetic_4gpu_raw_p50()
    records, fabric_profile, summary = parse_p50_raw_to_records_and_fabric(
        raw,
        source_hash="11" * 32,
        binary_hash="22" * 32,
        compiler_version="mxcc-19.0",
        compile_flags=("-O3", "-std=c++17"),
        asm_kernels=_make_mock_asm_kernels(),
        profile_id="test-4gpu-fabric-v1",
    )
    assert len(records) == 4
    validate_fabric_profile(fabric_profile)
    assert fabric_profile.endpoints == ("gpu0", "gpu1", "gpu2", "gpu3")
    assert len(fabric_profile.directed_links) == 12
    assert summary["payload_verification"]["passed"] is True
    assert summary["payload_verification"]["mismatch_words"] == 0

    if SMOKE_4GPU_PART_PATH.is_file():
        live = json.loads(SMOKE_4GPU_PART_PATH.read_text(encoding="utf-8"))
        assert live["schema_version"] == "1.0"
        assert live["gate_id"] == "G9"
        raw_live = live["raw_probe_output"]
        assert raw_live["ngpu"] == 4
        assert raw_live["randomized_blocks"] == 3

        # Verify payload verification passed across all 552 checks with 0 mismatch words
        pv = raw_live["payload_verification"]
        assert pv["encoding_scheme"] == "src_rank_dst_rank_word_idx_splitmix64_u32"
        assert pv["all_passed"] is True
        assert pv["failed_checks"] == 0
        assert pv["mismatch_words"] == 0
        assert pv["checks_run"] >= 500

        # Verify zero spills in compiled xcore1000 assembly metadata
        asm_kernels = live["compiler_metadata"]["asm_kernels"]
        assert asm_kernels
        for kmeta in asm_kernels.values():
            assert kmeta["spills"]["has_spill"] is False
            assert kmeta["spills"]["spill_op_count"] == 0
            assert kmeta["max_warps_per_peu"] == 8

        # Verify F1 has all 12 ordered pairs and 5 message sizes across all 4 modes
        f1 = raw_live["f1_directed_pairs"]
        assert f1["message_sizes_bytes"] == [4096, 65536, 1048576, 16777216, 67108864]
        for mkey in (
            "unidirectional_dma",
            "unidirectional_cu",
            "bidirectional_dma",
            "bidirectional_cu",
        ):
            assert len(f1[mkey]) == 12
            for pair_row in f1[mkey]:
                assert pair_row["supported"] is True
                assert pair_row["sustained_gbps"] > 0.0
                assert pair_row["alpha_us"] >= 0.0
                assert len(pair_row["size_sweep"]) == 5
                for pt in pair_row["size_sweep"]:
                    assert pt["payload_verified"] is True
                    assert len(pt["block_medians_us"]) == 3

        # Verify F2 fan-out/fan-in k=1..3 and striped TX+RX
        f2 = raw_live["f2_multi_peer"]
        ks_seen = {int(r["k"]) for r in f2["fanout_fanin"]}
        assert ks_seen == {1, 2, 3}
        assert len(f2["striped_bidirectional_tx_rx"]) == 8

        live_fab = FabricProfile.from_dict(live["fabric_profile"])
        validate_fabric_profile(live_fab)


def test_p50_parser_rejects_failed_payload_and_preserves_unsupported_null_throughput() -> None:
    bad_raw = _make_synthetic_4gpu_raw_p50()
    bad_raw["payload_verification"]["failed_checks"] = 1
    bad_raw["payload_verification"]["all_passed"] = False
    with pytest.raises(ValueError, match="payload verification failed"):
        parse_p50_raw_to_records_and_fabric(
            bad_raw,
            source_hash="11" * 32,
            binary_hash="22" * 32,
            compiler_version="mxcc-19.0",
            compile_flags=("-O3",),
            asm_kernels=_make_mock_asm_kernels(),
        )

    # Simulate a platform where CU remote store P2P is unsupported across all pairs
    no_cu_raw = _make_synthetic_4gpu_raw_p50()
    for mkey in ("unidirectional_cu", "bidirectional_cu"):
        for row in no_cu_raw["f1_directed_pairs"][mkey]:
            row["supported"] = False
            row["reason"] = "PCIe root complex lacks peer BAR aperture"
            row["alpha_us"] = None
            row["sustained_gbps"] = None
            row["peak_gbps"] = None
            row["size_sweep"] = []
    for row in no_cu_raw["f2_multi_peer"]["striped_bidirectional_tx_rx"]:
        if row["mechanism"] == "cu_remote_store":
            row["supported"] = False
            row["reason"] = "Full mesh direct P2P unavailable"
            row["per_gpu_egress_gbps"] = None

    _, fab, _ = parse_p50_raw_to_records_and_fabric(
        no_cu_raw,
        source_hash="11" * 32,
        binary_hash="22" * 32,
        compiler_version="mxcc-19.0",
        compile_flags=("-O3",),
        asm_kernels=_make_mock_asm_kernels(),
    )
    validate_fabric_profile(fab)
    cu_modes = [tm for tm in fab.transport_modes if "cu" in tm.mode_id]
    assert cu_modes
    for tm in cu_modes:
        assert tm.support == "unsupported"
        assert tm.sustained_GBps is None
        assert tm.reason


def test_run_p5_visible_device_isolation_guard() -> None:
    isolated_env = {"MACA_VISIBLE_DEVICES": "4,5,6,7"}

    # Default (all visible) preserves MACA_VISIBLE_DEVICES=4,5,6,7 untouched
    env_a, cli_a = _resolve_isolated_child_env_and_device_arg(None, base_env=isolated_env)
    assert env_a["MACA_VISIBLE_DEVICES"] == "4,5,6,7"
    assert cli_a is None

    # Physical subset within allowed 4,5,6,7 narrows MACA_VISIBLE_DEVICES safely
    env_b, cli_b = _resolve_isolated_child_env_and_device_arg("4,6", base_env=isolated_env)
    assert env_b["MACA_VISIBLE_DEVICES"] == "4,6"
    assert cli_b is None

    # Logical indices 0,1,2,3 inside the 4 visible GPUs pass --devices 0,1,2,3 without escaping
    env_c, cli_c = _resolve_isolated_child_env_and_device_arg("0,1,2,3", base_env=isolated_env)
    assert env_c["MACA_VISIBLE_DEVICES"] == "4,5,6,7"
    assert cli_c == "0,1,2,3"

    # Attempting to access physical GPU 0 alongside 4,5 must fail isolation guard
    with pytest.raises(ValueError, match="violates active visible device isolation"):
        _resolve_isolated_child_env_and_device_arg("0,4,5", base_env=isolated_env)


def test_capture_deterministic_archive_to_profile_assembly_and_g1_to_g11_audit(
    tmp_path: Path,
) -> None:
    parts_dir = tmp_path / "parts"
    part_paths = _build_mock_p0_to_p4_parts(parts_dir)

    p5_path = parts_dir / "part_p5.json"
    if SMOKE_4GPU_PART_PATH.is_file():
        rebuild_p5_bundle_from_existing_part(
            SMOKE_4GPU_PART_PATH,
            out_path=p5_path,
            profile_id="metax-c550-fabric-v1_1-smoke",
        )
    else:
        raw_p5 = _make_synthetic_4gpu_raw_p50()
        recs, fab, summ = parse_p50_raw_to_records_and_fabric(
            raw_p5,
            source_hash="55" * 32,
            binary_hash="66" * 32,
            compiler_version="mxcc-19.0",
            compile_flags=("-O3", "-std=c++17"),
            asm_kernels=_make_mock_asm_kernels(),
            profile_id="metax-c550-fabric-v1",
        )
        p5_data = {
            "schema_version": "1.0",
            "part_id": "part_p5",
            "probe_family": "P5",
            "gate_id": "G9",
            "target": {
                "vendor": "metax",
                "architecture": "xcore1000",
                "device_id": "metax_c550",
                "partition_id": "fabric_4gpu",
            },
            "environment": {
                "driver_version": "3.4.3",
                "sdk_version": "3.8.0.23",
                "compiler_version": "mxcc-19.0",
                "compiler_flags": ["-O3", "-std=c++17"],
                "clock_policy": "observed",
            },
            "records": [r.to_dict() for r in recs],
            "fabric_profile": fab.to_dict(),
            "summary": summ,
        }
        p5_path.write_text(json.dumps(p5_data, indent=2) + "\n", encoding="utf-8")
    part_paths.append(p5_path)

    # Run 1: full G1-G11 strict assembly
    out_a = tmp_path / "run_a"
    res_a = assemble_capture_from_parts(
        part_paths,
        archive_dir=out_a / "profiles" / "metax" / "c550_evidence_archive_v1",
        hw_profile_out=out_a / "profiles" / "metax" / "c550_hw_profile_v1.json",
        fabric_profile_out=out_a / "profiles" / "metax" / "c550_fabric_profile_v1.json",
        audit_report_out=out_a / "audit" / "commissioning_audit_report.json",
        fill_missing_unknown=False,
        strict_all_gates=True,
    )

    arc_a = EvidenceArchive.load(out_a / "profiles" / "metax" / "c550_evidence_archive_v1")
    assert verify_archive(arc_a.archive_dir).valid is True

    hw_a: HardwareProfile = load_hardware_profile(
        out_a / "profiles" / "metax" / "c550_hw_profile_v1.json",
        archive=arc_a,
    )
    validate_hardware_profile(hw_a, archive=arc_a)
    assert set(hw_a.core.keys()) == set(MANDATORY_CORE_KEYS)
    assert hw_a.compute_unit_count == 104
    assert hw_a.wave_width == 64

    fab_a: FabricProfile = load_fabric_profile(
        out_a / "profiles" / "metax" / "c550_fabric_profile_v1.json",
        archive=arc_a,
    )
    validate_fabric_profile(fab_a, archive=arc_a)
    assert len(fab_a.endpoints) == 4
    assert len(fab_a.directed_links) == 12

    audit_a = res_a["audit_report"]
    assert audit_a["all_11_gates_passed"] is True
    assert audit_a["zero_failed_gates"] is True
    assert [g["gate_id"] for g in audit_a["gates"]] == [f"G{i}" for i in range(1, 12)]
    assert (out_a / "audit" / "commissioning_audit_report.md").is_file()

    # Run 2 via CLI in reversed part input order -> must produce byte-identical profiles & manifest!
    out_b = tmp_path / "run_b"
    rc = capture_cli_main(
        [
            "--assemble-only",
            "--parts",
            *[str(p) for p in reversed(part_paths)],
            "--archive-dir",
            str(out_b / "profiles" / "metax" / "c550_evidence_archive_v1"),
            "--hw-profile-out",
            str(out_b / "profiles" / "metax" / "c550_hw_profile_v1.json"),
            "--fabric-profile-out",
            str(out_b / "profiles" / "metax" / "c550_fabric_profile_v1.json"),
            "--audit-report-out",
            str(out_b / "audit" / "commissioning_audit_report.json"),
            "--no-fill-unknown",
            "--strict-all-gates",
        ]
    )
    assert rc == 0

    assert (
        (out_a / "profiles" / "metax" / "c550_evidence_archive_v1" / "manifest.json").read_bytes()
        == (out_b / "profiles" / "metax" / "c550_evidence_archive_v1" / "manifest.json").read_bytes()
    )
    assert (
        (out_a / "profiles" / "metax" / "c550_hw_profile_v1.json").read_bytes()
        == (out_b / "profiles" / "metax" / "c550_hw_profile_v1.json").read_bytes()
    )
    assert (
        (out_a / "profiles" / "metax" / "c550_fabric_profile_v1.json").read_bytes()
        == (out_b / "profiles" / "metax" / "c550_fabric_profile_v1.json").read_bytes()
    )


def test_capture_resumability_and_partial_p5_only_assembly(tmp_path: Path) -> None:
    assert parse_requested_probes("none") == set()
    assert parse_requested_probes("p0,p5") == {"P0", "P5"}
    assert parse_requested_probes("all") == {"P0", "P1", "P2", "P3", "P4", "P5"}

    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True)
    fake_probes_dir = tmp_path / "fake_probes"
    fake_probes_dir.mkdir(parents=True)

    # Create a tiny mock runner `run_p3.py` that increments a counter file on every execution
    counter_file = tmp_path / "run_count.txt"
    (fake_probes_dir / "run_p3.py").write_text(
        f"""
import argparse, json
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--device", type=int, default=0)
args = parser.parse_args()
cnt_p = Path({str(counter_file)!r})
n = int(cnt_p.read_text()) + 1 if cnt_p.exists() else 1
cnt_p.write_text(str(n))
args.out.write_text(json.dumps({{
    "schema_version": "1.0",
    "records": [{{
        "evidence_id": "p30.mock.001",
        "probe_id": "p30",
        "correctness_result": {{"passed": True}},
        "payload": {{}}
    }}]
}}))
""",
        encoding="utf-8",
    )

    # First run executes run_p3.py -> counter == 1
    out1 = execute_requested_probes({"P3"}, work_dir=work_dir, force=False, probes_dir=fake_probes_dir)
    assert len(out1) == 1
    assert int(counter_file.read_text()) == 1

    # Second run without --force resumes cached part_p3.json -> counter remains 1!
    out2 = execute_requested_probes({"P3"}, work_dir=work_dir, force=False, probes_dir=fake_probes_dir)
    assert out2 == out1
    assert int(counter_file.read_text()) == 1

    # Third run with force=True re-executes run_p3.py -> counter == 2
    execute_requested_probes({"P3"}, work_dir=work_dir, force=True, probes_dir=fake_probes_dir)
    assert int(counter_file.read_text()) == 2

    # Partial P5-only assembly fills unknown HardwareProfile keys cleanly and passes G9, G10, G11
    raw_p5 = _make_synthetic_4gpu_raw_p50()
    recs, fab, _ = parse_p50_raw_to_records_and_fabric(
        raw_p5,
        source_hash="77" * 32,
        binary_hash="88" * 32,
        compiler_version="mxcc-19.0",
        compile_flags=("-O3",),
        asm_kernels=_make_mock_asm_kernels(),
    )
    only_p5_path = tmp_path / "only_part_p5.json"
    only_p5_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "records": [r.to_dict() for r in recs],
                "fabric_profile": fab.to_dict(),
            }
        ),
        encoding="utf-8",
    )
    partial_res = assemble_capture_from_parts(
        [only_p5_path],
        archive_dir=tmp_path / "partial_arc",
        hw_profile_out=tmp_path / "partial_hw.json",
        fabric_profile_out=tmp_path / "partial_fab.json",
        audit_report_out=tmp_path / "partial_audit.json",
        fill_missing_unknown=True,
        strict_all_gates=False,
    )
    gates_by_id = {g["gate_id"]: g["status"] for g in partial_res["audit_report"]["gates"]}
    assert gates_by_id["G9"] == "passed"
    assert gates_by_id["G10"] == "passed"
    assert gates_by_id["G11"] == "passed"
    assert partial_res["audit_report"]["zero_failed_gates"] is True


def test_errata_a_fabric_certified_capacity_nullification_and_replay_contradiction_guard() -> None:
    """Verify Gate-1 Finding A: empirical maxima never populate certified capacities, and replay audit rejects contradictions."""
    raw = _make_synthetic_4gpu_raw_p50()
    _, fab, _ = parse_p50_raw_to_records_and_fabric(
        raw,
        source_hash="11" * 32,
        binary_hash="22" * 32,
        compiler_version="mxcc-19.0",
        compile_flags=("-O3",),
        asm_kernels=_make_mock_asm_kernels(),
        profile_id="test-4gpu-errata-a",
    )
    validate_fabric_profile(fab)
    assert all(dl.certified_max_GBps is None for dl in fab.directed_links)
    assert all(cd.certified_capacity_GBps is None for cd in fab.contention_domains)
    assert dict(fab.certified_capacity_limits) == {}
    assert "empirical_capacity_envelope" in fab.measured_service_curves

    env_val = dict(fab.measured_service_curves["empirical_capacity_envelope"].value)
    assert env_val["per_endpoint_egress_envelope"]["gpu0"]["measurement_provenance"] == "dedicated_root_sweep"
    assert env_val["per_endpoint_egress_envelope"]["gpu2"]["measurement_provenance"] == "dedicated_root_sweep"
    assert env_val["per_endpoint_egress_envelope"]["gpu1"]["measurement_provenance"] == "striped_and_pairwise_inferred"
    assert env_val["per_endpoint_egress_envelope"]["gpu3"]["measurement_provenance"] == "striped_and_pairwise_inferred"

    # Injecting a fake certified_max_GBps below measured pairwise transfer must fail validate_fabric_profile
    bad_dict = fab.to_dict()
    bad_dict["directed_links"][0]["certified_max_GBps"] = 10.0
    with pytest.raises(ProfileValidationError, match="certified capacity violated by measured workload replay"):
        FabricProfile.from_dict(bad_dict)

    # Real legacy v1 8-GPU fabric profile MUST be rejected due to inter_numa_bridge 377.574 < 431.513 GB/s contradiction!
    v1_fab_path = PROJECT_ROOT / "profiles" / "metax" / "c550_fabric_profile_v1.json"
    if v1_fab_path.is_file():
        with pytest.raises(ProfileValidationError, match="inter_numa_bridge"):
            load_fabric_profile(v1_fab_path)

    # Published v1.1 8-GPU fabric profile MUST pass with 0 certified-capacity replay violations!
    arc_v1_1 = EvidenceArchive.load(PROJECT_ROOT / "profiles" / "metax" / "c550_evidence_archive_v1_1")
    fab_v1_1 = load_fabric_profile(
        PROJECT_ROOT / "profiles" / "metax" / "c550_fabric_profile_v1_1.json",
        archive=arc_v1_1,
    )
    validate_fabric_profile(fab_v1_1, archive=arc_v1_1)
    rep_audit = audit_fabric_certified_capacity_replay(fab_v1_1)
    assert rep_audit["violation_count"] == 0
    assert all(dl.certified_max_GBps is None for dl in fab_v1_1.directed_links)
    assert all(cd.certified_capacity_GBps is None for cd in fab_v1_1.contention_domains)
    assert dict(fab_v1_1.certified_capacity_limits) == {}
    v1_1_env = dict(fab_v1_1.measured_service_curves["empirical_capacity_envelope"].value)
    assert v1_1_env["routing_provenance"] == "hypothesized_by_numa_group"
    assert v1_1_env["cross_numa_striped_empirical_max_gbps"] > 430.0
    assert v1_1_env["per_endpoint_egress_envelope"]["gpu0"]["measurement_provenance"] == "dedicated_root_sweep"
    assert v1_1_env["per_endpoint_egress_envelope"]["gpu4"]["measurement_provenance"] == "dedicated_root_sweep"
    assert v1_1_env["per_endpoint_egress_envelope"]["gpu1"]["measurement_provenance"] == "striped_and_pairwise_inferred"


def test_errata_d_capture_gate_hardening_and_v1_1_commissioning_acceptance(tmp_path: Path) -> None:
    """Verify Gate-1 Finding D: sentinel/correctness/spill/flag-order/duplicate-id hardening and v1.1 G1-G11 report."""
    base_dir = tmp_path / "base_parts"
    part_paths = _build_mock_p0_to_p4_parts(base_dir)
    raw_p5 = _make_synthetic_4gpu_raw_p50()
    recs_p5, fab_p5, summ_p5 = parse_p50_raw_to_records_and_fabric(
        raw_p5,
        source_hash="55" * 32,
        binary_hash="66" * 32,
        compiler_version="mxcc-19.0",
        compile_flags=("-O3", "-std=c++17"),
        asm_kernels=_make_mock_asm_kernels(),
        profile_id="mock-fabric-v1_1",
    )
    p5_path = base_dir / "part_p5.json"
    p5_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "part_id": "part_p5",
                "probe_family": "P5",
                "records": [r.to_dict() for r in recs_p5],
                "fabric_profile": fab_p5.to_dict(),
                "summary": summ_p5,
            }
        ),
        encoding="utf-8",
    )
    all_parts = [*part_paths, p5_path]

    def _run_mutated_expect_fail(tag: str, mutator: Any) -> Dict[str, Any]:
        mdir = tmp_path / f"parts_{tag}"
        mdir.mkdir(parents=True, exist_ok=True)
        objs = [json.loads(p.read_text(encoding="utf-8")) for p in all_parts]
        mutator(objs)
        mpaths = []
        for idx, obj in enumerate(objs):
            mp = mdir / f"part_{idx}.json"
            mp.write_text(json.dumps(obj), encoding="utf-8")
            mpaths.append(mp)
        out_dir = tmp_path / f"out_{tag}"
        with pytest.raises(ValueError, match="Commissioning audit detected failed gates"):
            assemble_capture_from_parts(
                mpaths,
                archive_dir=out_dir / "arc",
                hw_profile_out=out_dir / "hw.json",
                fabric_profile_out=out_dir / "fab.json",
                audit_report_out=out_dir / "audit.json",
                fill_missing_unknown=False,
                strict_all_gates=False,
                overwrite_archive=True,
            )
        return json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))

    # 1. Missing sentinel on a single-GPU part (part_p2_p4) MUST fail probe G2 and original G4!
    aud_no_sent = _run_mutated_expect_fail("no_sentinel", lambda objs: objs[1].pop("sentinel_session", None))
    assert next(g for g in aud_no_sent["gates"] if g["gate_id"] == "G2")["status"] == "failed"
    assert (
        next(g for g in aud_no_sent["original_g1_g11_acceptance"]["gates"] if g["gate_id"] == "G4")["status"]
        == "failed"
    )

    # 2. Sentinel drift > 5% on part_p3 MUST fail probe G2 and original G4!
    def _mutate_drift(objs: List[Dict[str, Any]]) -> None:
        objs[2]["sentinel_session"]["max_cross_probe_session_relative_drift"] = 0.062

    aud_drift = _run_mutated_expect_fail("high_drift", _mutate_drift)
    assert (
        next(g for g in aud_drift["original_g1_g11_acceptance"]["gates"] if g["gate_id"] == "G4")["status"]
        == "failed"
    )

    # 3. Missing or non-boolean-True correctness_result MUST fail probe G10 and original G3!
    def _mutate_bad_corr(objs: List[Dict[str, Any]]) -> None:
        objs[1]["records"][0]["correctness_result"] = {}

    aud_corr = _run_mutated_expect_fail("bad_corr", _mutate_bad_corr)
    assert (
        next(g for g in aud_corr["original_g1_g11_acceptance"]["gates"] if g["gate_id"] == "G3")["status"]
        == "failed"
    )

    # 4. Unaccounted register spill MUST fail original G3, whereas documented_intentional_spill_diagnostic=True passes!
    def _mutate_unaccounted_spill(objs: List[Dict[str, Any]]) -> None:
        objs[1]["records"][0]["resource_attributes"]["has_spill"] = True

    aud_spill = _run_mutated_expect_fail("unaccounted_spill", _mutate_unaccounted_spill)
    assert (
        next(g for g in aud_spill["original_g1_g11_acceptance"]["gates"] if g["gate_id"] == "G3")["status"]
        == "failed"
    )

    diag_mdir = tmp_path / "parts_diagnostic_spill"
    diag_mdir.mkdir(parents=True, exist_ok=True)
    diag_objs = [json.loads(p.read_text(encoding="utf-8")) for p in all_parts]
    diag_objs[1]["records"][0]["resource_attributes"]["has_spill"] = True
    diag_objs[1]["records"][0]["payload"]["documented_intentional_spill_diagnostic"] = True
    diag_mpaths = []
    for idx, obj in enumerate(diag_objs):
        mp = diag_mdir / f"part_{idx}.json"
        mp.write_text(json.dumps(obj), encoding="utf-8")
        diag_mpaths.append(mp)
    diag_out = tmp_path / "out_diagnostic_spill"
    res_diag_spill = assemble_capture_from_parts(
        diag_mpaths,
        archive_dir=diag_out / "arc",
        hw_profile_out=diag_out / "hw.json",
        fabric_profile_out=diag_out / "fab.json",
        audit_report_out=diag_out / "audit.json",
        fill_missing_unknown=False,
        strict_all_gates=True,
        overwrite_archive=True,
    )
    assert (
        next(
            g
            for g in res_diag_spill["audit_report"]["original_g1_g11_acceptance"]["gates"]
            if g["gate_id"] == "G3"
        )["status"]
        == "passed"
    )

    # 5. Ordered compiler flags MUST preserve positional pairs ("-x", "maca", ..., "-target-cpu", "xcore1000")!
    flags = res_diag_spill["audit_report"]["environment"]["compiler_flags"]
    x_idx = flags.index("-x")
    assert flags[x_idx + 1] == "maca"
    t_idx = flags.index("-target-cpu")
    assert flags[t_idx + 1] == "xcore1000"

    # 6. Conflicting duplicate evidence_id against an existing archive MUST raise ArchiveIntegrityError!
    dup_out = tmp_path / "dup_arc_test"
    assemble_capture_from_parts(
        all_parts,
        archive_dir=dup_out / "arc",
        hw_profile_out=dup_out / "hw.json",
        fabric_profile_out=dup_out / "fab.json",
        audit_report_out=dup_out / "audit.json",
        fill_missing_unknown=False,
        strict_all_gates=True,
        overwrite_archive=True,
    )
    conflicting_p2 = json.loads(part_paths[1].read_text(encoding="utf-8"))
    conflicting_p2["records"][0] = copy.deepcopy(conflicting_p2["records"][0])
    conflicting_p2["records"][0]["source_hash"] = "99" * 32
    conflict_path = tmp_path / "conflict_part_p2_p4.json"
    conflict_path.write_text(json.dumps(conflicting_p2), encoding="utf-8")
    with pytest.raises(ArchiveIntegrityError, match="Conflicting duplicate evidence_id"):
        assemble_capture_from_parts(
            [part_paths[0], conflict_path, part_paths[2], p5_path],
            archive_dir=dup_out / "arc",
            hw_profile_out=dup_out / "hw2.json",
            fabric_profile_out=dup_out / "fab2.json",
            audit_report_out=dup_out / "audit2.json",
            fill_missing_unknown=False,
            strict_all_gates=False,
            overwrite_archive=False,
        )

    # 7. Verify published v1.1 commissioning audit report, erratum SHA-256 digests, and 11/11 original Gate-0 G1-G11!
    erratum_path = PROJECT_ROOT / "profiles" / "metax" / "erratum_v1_to_v1_1.json"
    assert erratum_path.is_file()
    erratum = json.loads(erratum_path.read_text(encoding="utf-8"))
    for rel_name, exp_sha in erratum["v1_artifacts_sha256"].items():
        target_p = (
            (FIXTURES_ROOT / rel_name[len("build/"):])
            if rel_name.startswith("build/")
            else (PROJECT_ROOT / "profiles" / "metax" / rel_name)
        )
        assert hashlib.sha256(target_p.read_bytes()).hexdigest() == exp_sha
    for rel_name, exp_sha in erratum["v1_1_artifacts_sha256"].items():
        target_p = (
            (FIXTURES_ROOT / rel_name[len("build/"):])
            if rel_name.startswith("build/")
            else (PROJECT_ROOT / "profiles" / "metax" / rel_name)
        )
        assert hashlib.sha256(target_p.read_bytes()).hexdigest() == exp_sha

    audit_v1_1 = json.loads(
        (FIXTURES_ROOT / "phase1_capture" / "commissioning_audit_report_v1_1.json").read_text(encoding="utf-8")
    )
    assert audit_v1_1["all_11_gates_passed"] is True
    orig = audit_v1_1["original_g1_g11_acceptance"]
    assert orig["all_11_original_gates_passed"] is True
    assert orig["zero_failed_original_gates"] is True
    assert [g["gate_id"] for g in orig["gates"]] == [f"G{i}" for i in range(1, 12)]
    assert all(g["status"] == "passed" for g in orig["gates"])
