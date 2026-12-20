"""CPU-only offline verification of R3 independent hardware micro-probes
(`p34_l2_reuse_survival` + `p01_graph_replay`), `c550_evidence_archive_v1_2/`,
and additive `c550_hw_profile_v1_2.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Set

import pytest

from gpu_perf_sim.hw_probe.archive import EvidenceArchive, verify_archive
from gpu_perf_sim.op_sim.profile import (
    HardwareProfile,
    MANDATORY_CORE_KEYS,
    dump_hardware_profile_json,
    ensure_compiled_profile,
    load_hardware_profile,
    load_hardware_profile_json,
    validate_hardware_profile,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = PROJECT_ROOT / "profiles" / "metax"
V1_1_HW_PATH = PROFILES_DIR / "c550_hw_profile_v1_1.json"
V1_1_ARCHIVE_DIR = PROFILES_DIR / "c550_evidence_archive_v1_1"
V1_2_HW_PATH = PROFILES_DIR / "c550_hw_profile_v1_2.json"
V1_2_ARCHIVE_DIR = PROFILES_DIR / "c550_evidence_archive_v1_2"

EXPECTED_V1_1_HW_SHA256 = "bf716bb3c7082f54919e1c4bbb4ebb24008148e15e6baeaa7ba0386565327878"
EXPECTED_V1_1_ARCHIVE_MANIFEST_SHA256 = (
    "0c22688595d1bc14878b155a807af6df5447d08744ae33e3be013c8b2c0f7287"
)


def _sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cpu_small_domain_wave_sectors(
    ws_bytes: int,
    row_span_bytes: int,
    is_pitched_8192: bool,
    base_col_rot_bytes: int = 0,
) -> Dict[str, Any]:
    """Independent Python small-domain enumeration of 128B sector unions for P34-B geometry."""
    n_tiles = ws_bytes // 4096
    seen_bytes: Set[int] = set()
    all_sectors: Set[int] = set()
    wave_sec_counts = []
    cta_sec_counts = []

    for tile_id in range(n_tiles):
        cta_secs: Set[int] = set()
        for w in range(4):
            wave_secs: Set[int] = set()
            for lane in range(64):
                tid = w * 64 + lane
                if not is_pitched_8192:
                    off = (tile_id * 4096 + tid * 16 + base_col_rot_bytes) % ws_bytes
                else:
                    rb = tile_id >> 6
                    local_tile = tile_id & 63
                    if row_span_bytes == 64:
                        half = tid >> 7
                        sub_tid = tid & 127
                        r_in_blk = sub_tid >> 2
                        lane_col = sub_tid & 3
                        seg64 = local_tile + half * 64
                        row = rb * 32 + r_in_blk
                        col_b = seg64 * 64 + lane_col * 16
                    elif row_span_bytes == 128:
                        r_in_blk = tid >> 3
                        lane_col = tid & 7
                        row = rb * 32 + r_in_blk
                        col_b = local_tile * 128 + lane_col * 16
                    else:
                        rh = local_tile >> 5
                        seg256 = local_tile & 31
                        r_in_half = tid >> 4
                        lane_col = tid & 15
                        row = rb * 32 + rh * 16 + r_in_half
                        col_b = seg256 * 256 + lane_col * 16
                    col_b = (col_b + base_col_rot_bytes) & 8191
                    off = row * 8192 + col_b

                assert 0 <= off and off + 16 <= ws_bytes
                assert off % 16 == 0
                for b in range(off, off + 16):
                    seen_bytes.add(b)
                sec = off // 128
                wave_secs.add(sec)
                cta_secs.add(sec)
                all_sectors.add(sec)
            wave_sec_counts.append(len(wave_secs))
        cta_sec_counts.append(len(cta_secs))

    assert len(seen_bytes) == ws_bytes
    assert len(set(wave_sec_counts)) == 1
    assert len(set(cta_sec_counts)) == 1
    return {
        "sectors_per_wave": wave_sec_counts[0],
        "sectors_per_cta": cta_sec_counts[0],
        "distinct_sectors": len(all_sectors),
    }


def test_v1_1_immutability_and_no_project_build_dir() -> None:
    assert V1_1_HW_PATH.is_file()
    assert _sha256_path(V1_1_HW_PATH) == EXPECTED_V1_1_HW_SHA256
    rep_v1_1 = verify_archive(V1_1_ARCHIVE_DIR)
    assert rep_v1_1.valid is True
    assert rep_v1_1.manifest_sha256 == EXPECTED_V1_1_ARCHIVE_MANIFEST_SHA256
    assert not (PROJECT_ROOT / "build").exists(), "gpu_perf_sim/build/ must not be recreated"


def test_v1_2_archive_integrity_and_hardware_profile_schema() -> None:
    assert V1_2_HW_PATH.is_file()
    assert V1_2_ARCHIVE_DIR.is_dir()

    rep_v1_2 = verify_archive(V1_2_ARCHIVE_DIR)
    assert rep_v1_2.valid is True
    archive_v1_2 = EvidenceArchive.load(V1_2_ARCHIVE_DIR)
    assert "p34_l2_reuse_survival" in archive_v1_2.probe_ids
    assert "p01_graph_replay" in archive_v1_2.probe_ids

    # Verify raw probe artifacts exist in archive and match recorded SHA-256 digests
    raw_artifacts = archive_v1_2.host_metadata.get("raw_probe_artifacts")
    assert isinstance(raw_artifacts, dict) or hasattr(raw_artifacts, "keys")
    for rel_path in ("raw/p34_l2_reuse_survival_raw.json", "raw/p01_graph_replay_raw.json"):
        assert rel_path in raw_artifacts
        fpath = V1_2_ARCHIVE_DIR / rel_path
        assert fpath.is_file()
        assert _sha256_path(fpath) == raw_artifacts[rel_path]["sha256"]
        assert fpath.stat().st_size == int(raw_artifacts[rel_path]["byte_length"])

    # Verify zero register spills across all archived P34 and P01-graph ProbeRecords
    for pid in ("p34_l2_reuse_survival", "p01_graph_replay"):
        recs = archive_v1_2.get_probe_records(pid)
        assert len(recs) >= 3
        for rec in recs:
            emitted = rec.emitted_instruction_summary
            assert emitted["has_spill"] is False
            assert int(emitted["spill_ops"]) == 0
            assert int(rec.resource_attributes["max_private_bytes"]) == 0
            for ksym, kmeta in emitted["per_kernel"].items():
                assert kmeta["has_spill"] is False, f"Spill in {pid}::{ksym}"
                assert int(kmeta["spill_op_count"]) == 0

    # Validate HardwareProfile.from_json with full archive evidence_id traceability
    raw_text = V1_2_HW_PATH.read_text(encoding="utf-8")
    hw_v1_2 = HardwareProfile.from_json(raw_text, archive=archive_v1_2)
    validate_hardware_profile(hw_v1_2, archive=archive_v1_2)
    assert hw_v1_2.profile_id == "metax_c550_v1_2"
    assert hw_v1_2.evidence_archive.sha256 == archive_v1_2.manifest_sha256

    # Round-trip equality & CompiledProfile compatibility
    reloaded = load_hardware_profile_json(dump_hardware_profile_json(hw_v1_2), archive=archive_v1_2)
    assert reloaded == hw_v1_2
    compiled = ensure_compiled_profile(hw_v1_2)
    assert compiled.cu_count == 104
    assert compiled.wave_width == 64

    # Verify additive invariance against v1_1 across all untouched core & refinement fields
    hw_v1_1 = load_hardware_profile(V1_1_HW_PATH)
    for key in MANDATORY_CORE_KEYS:
        if key == "launch_floor":
            for old_k, old_v in hw_v1_1.core["launch_floor"].value.items():
                assert hw_v1_2.core["launch_floor"].value[old_k] == old_v
        else:
            assert hw_v1_2.core[key] == hw_v1_1.core[key], f"Core key {key} was unexpectedly altered!"
    assert hw_v1_2.refinements.residency_topology == hw_v1_1.refinements.residency_topology
    assert hw_v1_2.refinements.transaction_model == hw_v1_1.refinements.transaction_model


def test_p34a_l2_reuse_survival_curve_and_controls() -> None:
    hw_v1_2 = load_hardware_profile(V1_2_HW_PATH)
    loc_dom = hw_v1_2.refinements.locality_domains
    assert loc_dom is not None
    assert loc_dom["status"] == "measured"
    assert loc_dom["support"] == "supported"
    assert loc_dom["unit"] == "composite"
    assert loc_dom["scope"] == "l2_cache_spatial_reuse"
    assert int(loc_dom["coverage"]["randomized_blocks"]) >= 3
    assert loc_dom["coverage"]["vendor_4096_cubed_used_for_calibration"] is False

    surv = loc_dom["value"]["p34_survival_curve"]
    ctrls = loc_dom["value"]["controls"]["p34a_latency_controls_ns"]

    # L1 < Hot L2 < Cold HBM separation
    l1_ns = float(ctrls["private_l1_control_ns"])
    hot_low = float(ctrls["hot_l2_low_ns"])
    hot_high = float(ctrls["hot_l2_high_ns"])
    cold_low = float(ctrls["cold_hbm_low_ns"])
    cold_high = float(ctrls["cold_hbm_high_ns"])
    assert 20.0 < l1_ns < hot_low < cold_low
    assert 20.0 < l1_ns < hot_high < cold_high
    assert (cold_low - hot_low) >= 80.0
    assert (cold_high - hot_high) >= 80.0

    # Exact 16 competing footprints x 2 patterns x 2 concurrency = 64 rows
    expected_footprints = {
        64 * 1024,
        128 * 1024,
        256 * 1024,
        512 * 1024,
        1 * 1024 * 1024,
        2 * 1024 * 1024,
        4 * 1024 * 1024,
        6 * 1024 * 1024,
        7 * 1024 * 1024,
        8 * 1024 * 1024,
        9 * 1024 * 1024,
        10 * 1024 * 1024,
        12 * 1024 * 1024,
        16 * 1024 * 1024,
        24 * 1024 * 1024,
        32 * 1024 * 1024,
    }
    rows = list(surv["rows"])
    assert len(rows) == 64
    assert {int(r["competing_footprint_bytes"]) for r in rows} == expected_footprints
    assert {str(r["competition_pattern"]) for r in rows} == {"sequential", "permuted"}
    assert {str(r["concurrency"]) for r in rows} == {"low", "high"}

    for r in rows:
        assert r["snr_gate_passed"] is True
        assert 0.0 <= float(r["P_resident"]) <= 1.0
        assert int(r["xor_checksum_u32"]) > 0
        assert len(r["block_medians_ns"]) >= 3

    # Verify survival drops across L2 capacity (~8 MiB) in all 4 regimes
    knee_mib = float(surv["inferred_l2_survival_50pct_knee_mib"])
    assert 2.0 <= knee_mib <= 14.0
    for rkey, rinfo in surv["knees_by_regime"].items():
        assert float(rinfo["p_resident_at_1mib"]) >= 0.70, f"Low 1MiB survival in {rkey}"
        assert float(rinfo["p_resident_at_16mib"]) <= 0.25, f"High 16MiB survival in {rkey}"
        assert 2.0 <= float(rinfo["survival_50pct_knee_mib"]) <= 14.0


def test_p34b_shared_block_delivery_completeness_and_sector_unions() -> None:
    hw_v1_2 = load_hardware_profile(V1_2_HW_PATH)
    loc_dom = hw_v1_2.refinements.locality_domains
    sbd = loc_dom["value"]["p34_shared_block_delivery"]
    cal_rows = list(sbd["rows"])
    hold_rows = list(sbd["holdout_rows"])
    ctrl_rows = list(loc_dom["value"]["controls"]["p34b_control_rows"])

    pitched_rows = [r for r in cal_rows if r["layout"] == "pitched_8192B"]
    assert {int(r["working_set_bytes"]) for r in pitched_rows} == {
        256 * 1024,
        1024 * 1024,
        4 * 1024 * 1024,
    }
    assert {str(r["cta_sharing_label"]) for r in pitched_rows} == {
        "1",
        "2",
        "4",
        "8",
        "16",
        "device_wide",
    }
    assert {int(r["row_span_bytes"]) for r in pitched_rows} == {64, 128, 256}
    assert {str(r["progress"]) for r in pitched_rows} == {"synchronized", "staggered"}
    assert {str(r["residency_level"]) for r in pitched_rows} == {"low_2cta_per_cu", "high_4cta_per_cu"}
    assert {str(r["movement"]) for r in pitched_rows} == {"direct_global", "staged_shared"}
    # Full 2 * 2 * 3 * 6 * 3 * 2 = 432 pitched calibration cells
    assert len(pitched_rows) == 432

    # Independent small-domain sector-union audit against Python enumeration
    checked_geoms: Set[Any] = set()
    for r in cal_rows + hold_rows:
        assert r["checksum_verified"] is True
        assert int(r["checksum_u64"]) > 0
        assert r["bijective_sector_union_verified"] is True
        assert len(r["block_medians_us"]) >= 3
        assert float(r["useful_delivery_gbps"]) > 100.0
        assert float(r["temp_c"]) > 10.0
        assert float(r["clock_mhz"]) > 500.0

        gkey = (
            int(r["working_set_bytes"]),
            int(r["row_span_bytes"]),
            r["layout"] == "pitched_8192B",
            int(r["base_col_offset_bytes"]),
        )
        if gkey not in checked_geoms:
            enum_g = _cpu_small_domain_wave_sectors(*gkey)
            assert int(r["sectors_per_wave_inst"]) == enum_g["sectors_per_wave"]
            assert int(r["distinct_128b_sectors"]) == enum_g["distinct_sectors"]
            checked_geoms.add(gkey)

        if r["layout"] == "pitched_8192B" and int(r["row_span_bytes"]) == 64:
            assert int(r["sector_demand_bytes"]) == 2 * int(r["useful_issued_bytes"])
            assert pytest.approx(float(r["sector_delivery_gbps"]), rel=1e-5) == (
                2.0 * float(r["useful_delivery_gbps"])
            )
        else:
            assert int(r["sector_demand_bytes"]) == int(r["useful_issued_bytes"])

    # Verify matched controls include disjoint L2, private L1, shared L2, and rotated cold HBM
    ctrl_tags = {str(r["control_tag"]) for r in ctrl_rows}
    assert "disjoint_l2_control" in ctrl_tags
    assert "private_l1_control" in ctrl_tags
    assert "shared_address_l2_control" in ctrl_tags
    assert "rotated_cold_hbm_64B_pitched" in ctrl_tags
    assert "rotated_cold_hbm_128B_pitched" in ctrl_tags

    # Verify held-out validation metrics
    hv = sbd["holdout_validation"]
    assert int(hv["holdout_row_count"]) == 72
    assert float(hv["median_ape"]) <= 0.10
    assert float(hv["p90_ape"]) <= 0.20
    assert float(hv["directional_accuracy_gt10pct"]) >= 0.90


def test_p01_graph_replay_stateful_verification_clocks_and_holdout() -> None:
    hw_v1_2 = load_hardware_profile(V1_2_HW_PATH)
    gr = hw_v1_2.core["launch_floor"].value["graph_replay"]
    assert gr["topology"] == "serial_chain"
    assert gr["support"] in {"supported", "unsupported"}

    if gr["support"] == "supported":
        assert gr["status"] == "measured"
        assert gr["stateful_verified"] is True
        assert gr["multi_stream_dag_authorized"] is False
        assert list(gr["node_counts_measured"]) == [1, 2, 4, 8, 16, 32]
        assert list(gr["holdout_node_counts"]) == [3, 6, 12, 24]
        assert gr["capture_us"] is not None
        assert gr["instantiate_us"] is not None
        assert gr["first_replay_us"] is not None

        cal_rows = list(gr["rows"])
        hold_rows = list(gr["holdout_rows"])
        assert len(cal_rows) == 12  # 6 calibration node counts x 2 work modes
        assert len(hold_rows) == 8  # 4 holdout node counts x 2 work modes

        for r in cal_rows + hold_rows:
            assert r["stateful_verified"] is True
            assert int(r["captured_node_count"]) == int(r["node_count"])
            assert r["no_eager_exec_during_capture"] is True
            assert r["mutated_v2_all_nodes_exact"] is True
            assert r["mutated_v3_all_nodes_exact"] is True
            assert r["fused_ref_matches_exact"] is True
            assert int(r["final_v2_checksum_u64"]) != int(r["final_v3_checksum_u64"])
            # Separate device, enqueue, and wall clocks all present and finite > 0
            for clk_key in (
                "graph_replay_batched_device_us",
                "graph_replay_batched_enqueue_us",
                "graph_replay_batched_wall_us",
                "eager_batched_device_us",
                "eager_batched_enqueue_us",
                "eager_batched_wall_us",
                "capture_us",
                "instantiate_us",
                "first_replay_device_us",
            ):
                assert float(r[clk_key]) > 0.0
    else:
        assert gr["stateful_verified"] is False
