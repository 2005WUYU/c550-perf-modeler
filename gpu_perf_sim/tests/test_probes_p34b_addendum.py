"""CPU-only offline verification of the R3-B scoped P34-B regime confirmation
addendum (`p34b_regime_addendum`), `c550_evidence_archive_v1_3/`, and additive
`c550_hw_profile_v1_3.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, Set, Tuple

import pytest

from gpu_perf_sim.hw_probe.archive import EvidenceArchive, verify_archive
from gpu_perf_sim.hw_probe.probes.run_p34b_addendum import (
    DEFAULT_TEMP_BUILD_DIR,
    EXPECTED_V1_1_ARCHIVE_SHA256,
    EXPECTED_V1_1_HW_SHA256,
    EXPECTED_V1_2_ARCHIVE_SHA256,
    EXPECTED_V1_2_HW_SHA256,
    analyze_p34b_addendum_output,
)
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
V1_3_HW_PATH = PROFILES_DIR / "c550_hw_profile_v1_3.json"
V1_3_ARCHIVE_DIR = PROFILES_DIR / "c550_evidence_archive_v1_3"

PCI_BUS_ID_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")


def _sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _py_thread_byte_offset(
    block_threads: int,
    cta_brick_start: int,
    k_bricks_per_cta: int,
    cta_packed_byte_base: int,
    tile_id: int,
    tid: int,
    row_span_bytes: int,
    is_pitched_8192: bool,
) -> int:
    tile_bytes = block_threads * 16
    if not is_pitched_8192:
        return cta_packed_byte_base + tile_id * tile_bytes + tid * 16

    cta_brick_mask = (k_bricks_per_cta - 1) if k_bricks_per_cta > 0 else 0
    cta_brick_shift = (k_bricks_per_cta.bit_length() - 1) if k_bricks_per_cta > 1 else 0
    b_local = tile_id & cta_brick_mask
    t_in_brick = tile_id >> cta_brick_shift
    brick_id = cta_brick_start + b_local

    brick_row_base = (brick_id >> 3) * 16
    brick_col_base = (brick_id & 7) * 1024
    wave = tid >> 6
    lane = tid & 63

    if block_threads == 256:
        if row_span_bytes == 64:
            half64 = (t_in_brick >> 1) & 1
            sec_grp = t_in_brick & 1
            s128 = sec_grp * 4 + wave
            r_in_win = lane >> 2
            col_in_brick = s128 * 128 + half64 * 64 + (lane & 3) * 16
        elif row_span_bytes == 128:
            s128 = (t_in_brick & 3) * 2 + (wave >> 1)
            r_in_win = (wave & 1) * 8 + (lane >> 3)
            col_in_brick = s128 * 128 + (lane & 7) * 16
        else:
            seg256 = t_in_brick & 3
            r_in_win = wave * 4 + (lane >> 4)
            col_in_brick = seg256 * 256 + (lane & 15) * 16
    else:
        t_bit = t_in_brick & 1
        if row_span_bytes == 64:
            s128 = wave
            r_in_win = lane >> 2
            col_in_brick = s128 * 128 + t_bit * 64 + (lane & 3) * 16
        elif row_span_bytes == 128:
            s128 = t_bit * 4 + (wave >> 1)
            r_in_win = (wave & 1) * 8 + (lane >> 3)
            col_in_brick = s128 * 128 + (lane & 7) * 16
        else:
            seg256 = t_bit * 2 + (wave >> 2)
            r_in_win = (wave & 3) * 4 + (lane >> 4)
            col_in_brick = seg256 * 256 + (lane & 15) * 16

    return (brick_row_base + r_in_win) * 8192 + (brick_col_base + col_in_brick)


def _cpu_chip_wide_sector_audit(
    block_threads: int,
    active_ctas: int,
    sharing_mode: str,
    per_cta_window_bytes: int,
    chip_wide_distinct_bytes: int,
    stagger_stride: int,
    row_span_bytes: int,
    is_pitched_8192: bool,
) -> Dict[str, Any]:
    """Independent Python enumeration of per-wave, per-CTA, and chip-wide 128B sector unions."""
    tile_bytes = block_threads * 16
    n_tiles = per_cta_window_bytes // tile_bytes
    k_bricks = per_cta_window_bytes // 16384 if per_cta_window_bytes >= 16384 else 0
    waves_per_cta = block_threads // 64

    cta0_word16: Set[int] = set()
    cta0_sectors: Set[int] = set()
    cta0_tile_sectors = []
    wave_sec_counts = []
    cta_sec_counts = []

    for t in range(n_tiles):
        c_secs: Set[int] = set()
        for w in range(waves_per_cta):
            w_secs: Set[int] = set()
            for lane in range(64):
                tid = w * 64 + lane
                off = _py_thread_byte_offset(
                    block_threads,
                    0,
                    k_bricks,
                    0,
                    t,
                    tid,
                    row_span_bytes,
                    is_pitched_8192,
                )
                assert 0 <= off and off + 16 <= chip_wide_distinct_bytes
                assert off % 16 == 0
                cta0_word16.add(off >> 4)
                sec = off >> 7
                w_secs.add(sec)
                c_secs.add(sec)
                cta0_sectors.add(sec)
            wave_sec_counts.append(len(w_secs))
        cta_sec_counts.append(len(c_secs))
        cta0_tile_sectors.append(c_secs)

    assert len(cta0_word16) * 16 == per_cta_window_bytes
    assert len(set(wave_sec_counts)) == 1
    assert len(set(cta_sec_counts)) == 1

    chip_sectors: Set[int] = set()
    step0_sectors: Set[int] = set()

    if sharing_mode == "disjoint_window_matched_bytes":
        chip_words16: Set[int] = set()
        for bid in range(active_ctas):
            b_start = bid * k_bricks
            p_base = bid * per_cta_window_bytes
            for step in range(n_tiles):
                for tid in range(block_threads):
                    off = _py_thread_byte_offset(
                        block_threads,
                        b_start,
                        k_bricks,
                        p_base,
                        step,
                        tid,
                        row_span_bytes,
                        is_pitched_8192,
                    )
                    assert 0 <= off and off + 16 <= chip_wide_distinct_bytes
                    w16 = off >> 4
                    assert w16 not in chip_words16, "Cross-CTA overlap in disjoint mode!"
                    chip_words16.add(w16)
                    sec = off >> 7
                    chip_sectors.add(sec)
                    if step == 0:
                        step0_sectors.add(sec)
        assert len(chip_words16) * 16 == chip_wide_distinct_bytes
        assert len(chip_sectors) == active_ctas * len(cta0_sectors)
    else:
        chip_sectors = set(cta0_sectors)
        for bid in range(active_ctas):
            s_tile = ((bid * stagger_stride) & (n_tiles - 1)) if sharing_mode == "identical_window_staggered" else 0
            step0_sectors.update(cta0_tile_sectors[s_tile])

    return {
        "sectors_per_wave": wave_sec_counts[0],
        "sectors_per_cta": cta_sec_counts[0],
        "per_cta_distinct_sectors": len(cta0_sectors),
        "chip_wide_distinct_sectors": len(chip_sectors),
        "step0_distinct_sectors": len(step0_sectors),
    }


def test_frozen_v1_1_and_v1_2_immutability_and_no_build_dir() -> None:
    assert V1_1_HW_PATH.is_file()
    assert _sha256_path(V1_1_HW_PATH) == EXPECTED_V1_1_HW_SHA256
    rep_1_1 = verify_archive(V1_1_ARCHIVE_DIR)
    assert rep_1_1.valid is True
    assert rep_1_1.manifest_sha256 == EXPECTED_V1_1_ARCHIVE_SHA256

    assert V1_2_HW_PATH.is_file()
    assert _sha256_path(V1_2_HW_PATH) == EXPECTED_V1_2_HW_SHA256
    rep_1_2 = verify_archive(V1_2_ARCHIVE_DIR)
    assert rep_1_2.valid is True
    assert rep_1_2.manifest_sha256 == EXPECTED_V1_2_ARCHIVE_SHA256

    assert not (PROJECT_ROOT / "build").exists(), "gpu_perf_sim/build/ must not be recreated"
    assert not DEFAULT_TEMP_BUILD_DIR.exists(), "/tmp addendum build dir must be cleaned up"


def test_v1_3_archive_provenance_spills_and_additive_profile_schema() -> None:
    assert V1_3_HW_PATH.is_file()
    assert V1_3_ARCHIVE_DIR.is_dir()

    rep_1_3 = verify_archive(V1_3_ARCHIVE_DIR)
    assert rep_1_3.valid is True
    archive_v1_3 = EvidenceArchive.load(V1_3_ARCHIVE_DIR)
    assert "p34b_regime_addendum" in archive_v1_3.probe_ids
    assert "p34_l2_reuse_survival" in archive_v1_3.probe_ids
    assert "p01_graph_replay" in archive_v1_3.probe_ids

    # Verify all raw probe artifacts exist and match SHA-256 digests
    assert archive_v1_3.host_metadata["profile_version"] == "1.3"
    assert archive_v1_3.host_metadata["parent_profile_sha256"] == EXPECTED_V1_2_HW_SHA256
    assert archive_v1_3.host_metadata["parent_archive_manifest_sha256"] == EXPECTED_V1_2_ARCHIVE_SHA256

    raw_artifacts = archive_v1_3.host_metadata["raw_probe_artifacts"]
    for rel_path in (
        "raw/p34_l2_reuse_survival_raw.json",
        "raw/p01_graph_replay_raw.json",
        "raw/p34b_regime_addendum_raw.json",
    ):
        assert rel_path in raw_artifacts
        fpath = V1_3_ARCHIVE_DIR / rel_path
        assert fpath.is_file()
        assert _sha256_path(fpath) == raw_artifacts[rel_path]["sha256"]
        assert fpath.stat().st_size == int(raw_artifacts[rel_path]["byte_length"])

    # Verify physical PCI bus ID and GPU 1 visibility provenance in raw JSON & archive manifest
    raw_add = json.loads((V1_3_ARCHIVE_DIR / "raw/p34b_regime_addendum_raw.json").read_text(encoding="utf-8"))
    assert raw_add["all_verified"] is True
    assert float(raw_add["total_wall_seconds"]) < 45.0
    assert float(raw_add["max_sentinel_relative_drift"]) <= 0.05

    raw_prov = raw_add["device_provenance"]
    assert int(raw_prov["logical_device_id"]) == 0
    assert int(raw_prov["visible_device_count"]) == 1
    assert str(raw_prov["env_maca_visible_devices"]) == "1"
    assert str(raw_prov["env_hip_visible_devices"]) == "1"
    assert PCI_BUS_ID_RE.match(str(raw_prov["runtime_pci_bus_id"]))

    manifest_prov = archive_v1_3.host_metadata["capture_device_provenance"]
    assert int(manifest_prov["physical_gpu_index"]) == 1
    assert manifest_prov["pci_bus_id_cross_verified"] is True
    assert manifest_prov["runtime_pci_bus_id"] == raw_prov["runtime_pci_bus_id"]
    assert manifest_prov["mxsmi_pci_bus_id"] == raw_prov["runtime_pci_bus_id"]

    # Verify 0 register spills and exact ISA routes across all archived ProbeRecords
    recs = archive_v1_3.get_probe_records("p34b_regime_addendum")
    assert len(recs) == 3
    for rec in recs:
        emitted = rec.emitted_instruction_summary
        assert emitted["has_spill"] is False
        assert int(emitted["spill_ops"]) == 0
        assert int(rec.resource_attributes["max_private_bytes"]) == 0
        for ksym, kmeta in emitted["per_kernel"].items():
            assert kmeta["has_spill"] is False, f"Spill in {ksym}"
            assert int(kmeta["spill_op_count"]) == 0
            assert int(kmeta["private_size"]) == 0

    per_k = recs[0].emitted_instruction_summary["per_kernel"]
    for bt in (256, 512):
        assert any(
            f"p34b_add_direct_{bt}_kernel" in s
            and int(m["ldg_b128"]) >= 4
            and int(m["ldg_bsm"]) == 0
            for s, m in per_k.items()
        )
        assert any(
            f"p34b_add_sync_d1_{bt}_kernel" in s
            and int(m["ldg_b128"]) >= 1
            and int(m["ldg_bsm"]) == 0
            and int(m["sts"]) >= 1
            and int(m["lds"]) >= 1
            and int(m["barrier"]) >= 2
            for s, m in per_k.items()
        )
        assert any(
            f"p34b_add_async_d2_{bt}_kernel" in s
            and int(m["ldg_bsm"]) >= 2
            and int(m["sts"]) == 0
            and int(m["lds"]) >= 1
            and int(m["gvmcnt"]) >= 2
            for s, m in per_k.items()
        )

    # Validate HardwareProfile.from_json + archive traceability + CompiledProfile
    raw_text = V1_3_HW_PATH.read_text(encoding="utf-8")
    hw_v1_3 = HardwareProfile.from_json(raw_text, archive=archive_v1_3)
    validate_hardware_profile(hw_v1_3, archive=archive_v1_3)
    assert hw_v1_3.profile_id == "metax_c550_v1_3"
    assert hw_v1_3.evidence_archive.sha256 == archive_v1_3.manifest_sha256

    reloaded = load_hardware_profile_json(dump_hardware_profile_json(hw_v1_3), archive=archive_v1_3)
    assert reloaded == hw_v1_3
    compiled = ensure_compiled_profile(hw_v1_3)
    assert compiled.cu_count == 104
    assert compiled.wave_width == 64

    # Verify strict additive invariance against v1_2 across ALL 24 core keys & prior refinements
    hw_v1_2 = load_hardware_profile(V1_2_HW_PATH)
    for key in MANDATORY_CORE_KEYS:
        assert hw_v1_3.core[key] == hw_v1_2.core[key], f"Core key {key} altered between v1_2 and v1_3!"
    assert hw_v1_3.refinements.residency_topology == hw_v1_2.refinements.residency_topology
    assert hw_v1_3.refinements.transaction_model == hw_v1_2.refinements.transaction_model
    assert hw_v1_3.refinements.memory_credit_model == hw_v1_2.refinements.memory_credit_model

    loc_v1_2 = hw_v1_2.refinements.locality_domains["value"]
    loc_v1_3 = hw_v1_3.refinements.locality_domains["value"]
    assert loc_v1_3["p34_survival_curve"] == loc_v1_2["p34_survival_curve"]
    assert loc_v1_3["p34_shared_block_delivery"] == loc_v1_2["p34_shared_block_delivery"]
    assert loc_v1_3["controls"] == loc_v1_2["controls"]
    assert "p34b_regime_addendum" in loc_v1_3
    assert hw_v1_3.refinements.locality_domains["coverage"]["profile_version"] == "1.3"


def test_p34b_addendum_regime_matrix_and_independent_chip_wide_sector_unions() -> None:
    hw_v1_3 = load_hardware_profile(V1_3_HW_PATH)
    add = hw_v1_3.refinements.locality_domains["value"]["p34b_regime_addendum"]
    assert add["profile_version"] == "1.3"

    leg_mat = list(add["legality_matrix"])
    assert len(leg_mat) == 18  # {256, 512} x {1, 2, 4} x 3 movements
    legal_tuples = {
        (int(l["block_threads"]), int(l["target_ctas_per_cu"]), str(l["movement"]))
        for l in leg_mat
        if l["legal"]
    }
    # Dense winner regime (512, 1, sync_staged_d1) + {256, 512} x {1, 2} + 256 x 4 must all be legal
    assert (512, 1, "sync_staged_d1") in legal_tuples
    for bt in (256, 512):
        for occ in (1, 2):
            for mov in ("direct_global", "sync_staged_d1", "async_staged_d2"):
                assert (bt, occ, mov) in legal_tuples
    for mov in ("direct_global", "sync_staged_d1", "async_staged_d2"):
        assert (256, 4, mov) in legal_tuples

    cal_rows = list(add["calibration_rows"])
    hold_rows = list(add["holdout_rows"])
    ctrl_rows = list(add["control_rows"])
    all_pitched = cal_rows + hold_rows

    assert {int(r["block_threads"]) for r in all_pitched} == {256, 512}
    assert {int(r["ctas_per_cu"]) for r in all_pitched} == {1, 2, 4}
    assert {str(r["movement"]) for r in all_pitched} == {
        "direct_global",
        "sync_staged_d1",
        "async_staged_d2",
    }
    assert {int(r["row_span_bytes"]) for r in all_pitched} == {64, 128, 256}
    assert {str(r["sharing_mode"]) for r in all_pitched} == {
        "identical_window_sync",
        "identical_window_staggered",
        "disjoint_window_matched_bytes",
    }
    # Every legal (threads, residency, movement) must have 3 spans x 3 sharing modes = 9 pitched rows
    assert len(all_pitched) == len(legal_tuples) * 9

    # Independent CPU small-domain chip-wide sector-union audit
    audited_keys: Set[Tuple[Any, ...]] = set()
    for r in all_pitched + [c for c in ctrl_rows if c["sharing_mode"] != "rotated_cold_hbm"]:
        assert r["checksum_verified"] is True
        assert int(r["checksum_u64"]) > 0
        assert r["chip_wide_sector_union_verified"] is True
        assert len(r["block_medians_us"]) >= 3
        assert float(r["useful_delivery_gbps"]) > 50.0

        # Verify distinct_128b_sectors records chip-wide distinct sectors (NOT per-slice union!)
        assert int(r["distinct_128b_sectors"]) == int(r["chip_wide_distinct_128b_sectors"])
        if r["sharing_mode"] == "disjoint_window_matched_bytes":
            assert int(r["distinct_128b_sectors"]) == (
                int(r["active_ctas"]) * int(r["per_cta_distinct_128b_sectors"])
            )
            assert int(r["distinct_128b_sectors"]) > int(r["per_cta_distinct_128b_sectors"])

        gkey = (
            int(r["block_threads"]),
            int(r["active_ctas"]),
            str(r["sharing_mode"]),
            int(r["per_cta_window_bytes"]),
            int(r["chip_wide_distinct_bytes"]),
            int(r["stagger_stride_tiles"]),
            int(r["row_span_bytes"]),
            r["layout"] == "pitched_8192B",
        )
        if gkey not in audited_keys:
            py_g = _cpu_chip_wide_sector_audit(*gkey)
            assert int(r["sectors_per_wave_inst"]) == py_g["sectors_per_wave"]
            assert int(r["sectors_per_cta_step"]) == py_g["sectors_per_cta"]
            assert int(r["per_cta_distinct_128b_sectors"]) == py_g["per_cta_distinct_sectors"]
            assert int(r["chip_wide_distinct_128b_sectors"]) == py_g["chip_wide_distinct_sectors"]
            assert int(r["equal_progress_step0_distinct_128b_sectors"]) == py_g["step0_distinct_sectors"]
            audited_keys.add(gkey)

        if r["layout"] == "pitched_8192B" and int(r["row_span_bytes"]) == 64:
            assert int(r["sector_demand_bytes"]) == 2 * int(r["useful_issued_bytes"])
            assert pytest.approx(float(r["sector_delivery_gbps"]), rel=1e-5) == (
                2.0 * float(r["useful_delivery_gbps"])
            )
        else:
            assert int(r["sector_demand_bytes"]) == int(r["useful_issued_bytes"])


def test_p34b_addendum_paired_sharing_isolation_holdout_and_reproducibility() -> None:
    hw_v1_3 = load_hardware_profile(V1_3_HW_PATH)
    add = hw_v1_3.refinements.locality_domains["value"]["p34b_regime_addendum"]

    cal_rows = list(add["calibration_rows"])
    hold_rows = list(add["holdout_rows"])

    cal_coords = {
        (
            int(r["block_threads"]),
            int(r["ctas_per_cu"]),
            str(r["movement"]),
            int(r["row_span_bytes"]),
            str(r["sharing_mode"]),
        )
        for r in cal_rows
    }
    hold_coords = {
        (
            int(r["block_threads"]),
            int(r["ctas_per_cu"]),
            str(r["movement"]),
            int(r["row_span_bytes"]),
            str(r["sharing_mode"]),
        )
        for r in hold_rows
    }
    assert len(cal_coords & hold_coords) == 0
    assert len(hold_rows) >= 30

    # Dense-winner regime (512 threads, 1 CTA/CU, sync_staged_d1) across 64/128/256 B
    dw = list(add["dense_winner_regime_512t_1cta_sync_d1"])
    assert {int(x["row_span_bytes"]) for x in dw} == {64, 128, 256}
    for x in dw:
        assert x["split"] == "calibration"
        assert int(x["matched_useful_issued_bytes"]) > 0
        assert float(x["identical_sync_useful_gbps"]) > 100.0
        assert float(x["identical_staggered_useful_gbps"]) > 100.0
        assert float(x["disjoint_useful_gbps"]) > 100.0

    # Holdout validation gates (including same-span/same-residency paired directional accuracy!)
    hv = add["holdout_validation"]
    assert hv["zero_calibration_holdout_overlap"] is True
    assert float(hv["median_ape"]) <= 0.10
    assert float(hv["p90_ape"]) <= 0.20
    assert float(hv["overall_directional_accuracy_gt10pct"]) >= 0.90
    assert int(hv["same_span_same_residency_pairs_gt10pct"]) > 0
    assert float(hv["same_span_same_residency_directional_accuracy_gt10pct"]) >= 0.90
    assert hv["passes_astra_gate"] is True

    # Offline deterministic reproduction from archived raw JSON
    raw_add = json.loads((V1_3_ARCHIVE_DIR / "raw/p34b_regime_addendum_raw.json").read_text(encoding="utf-8"))
    prov = add["device_provenance"]
    repro = analyze_p34b_addendum_output(
        raw_add,
        physical_gpu_index=int(prov["physical_gpu_index"]),
        mxsmi_pci_bus_id=str(prov["mxsmi_pci_bus_id"]),
        temperature_samples=(float(add["mean_temp_c"]),),
        execute_seconds=float(add["live_gpu_wall_seconds"]),
    )
    thawed_add = hw_v1_3.to_dict()["refinements"]["locality_domains"]["value"][
        "p34b_regime_addendum"
    ]
    assert repro["holdout_validation"] == thawed_add["holdout_validation"]
    assert repro["calibration_rows"] == thawed_add["calibration_rows"]
    assert repro["holdout_rows"] == thawed_add["holdout_rows"]
    assert repro["paired_sharing_interventions"] == thawed_add["paired_sharing_interventions"]
