"""Pytest verification suite for Phase 0 Part B (Pilots 2, 3, and 4 — Skinny GEMV Causal Identification)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import pytest

PILOTS_DIR = Path(__file__).resolve().parent
RESULTS_JSON = PILOTS_DIR / "pilots234_skinny_results.json"
RUNNER_PY = PILOTS_DIR / "run_pilots234_skinny.py"


@pytest.fixture(scope="module")
def results():
    assert RESULTS_JSON.exists(), f"Missing results artifact: {RESULTS_JSON}"
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))


def test_zero_v3_runtime_imports():
    tree = ast.parse(RUNNER_PY.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "c550_machine_opt" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "c550_machine_opt" not in mod


def test_gpu1_isolation_verified(results):
    iso = results["gpu_isolation"]
    assert iso["env_MACA_VISIBLE_DEVICES"] == "1"
    assert iso["verified_physical_gpu_index"] == 1
    assert iso["verified_pci_bus_id_hex"] == "0x34"
    assert iso["device_properties"]["pci_bus_id"] == 0x34
    assert iso["pilot2_bus"] if "pilot2_bus" in iso else results["pilot2_phase_dissection"]["device"]["pci_bus_id"] == 0x34
    assert results["pilot3_factorial16"]["device"]["pci_bus_id"] == 0x34
    assert results["pilot4_mechanism_controls"]["device"]["pci_bus_id"] == 0x34


def test_pilot2_phase_dissection_and_reproduction(results):
    p2 = results["pilot2_phase_dissection"]
    assert p2["config"]["blocks"] == 3
    assert len(p2["randomized_block_orders"]) == 3
    # Verify randomized blocks actually have distinct trial orders
    orders = [tuple(x) for x in p2["randomized_block_orders"]]
    assert len(set(orders)) == 3

    for cid in ("cand0_s16_t128_p1", "cand2_s8_t256_p16"):
        c = p2["candidates"][cid]
        assert c["accuracy"]["passed"] is True
        assert c["accuracy"]["max_abs_err"] < 0.015
        assert c["accuracy"]["max_rel_err"] < 0.002
        for rk in c["runtime_kernels"]:
            am = rk["asm_metadata"]
            assert am["num_mt_regs"] > 0
            assert am["num_st_regs"] > 0
            assert am["max_warps_per_peu"] > 0
            assert am["spills"] is False
            assert rk["active_blocks_per_cu"] > 0
        t = c["timings_us"]
        bnd = c["derived_us"]["t_boundary_batched16_us"]
        expected_bnd = t["full_batched16"]["pooled_median_us"] - (
            t["main_batched16"]["pooled_median_us"] + t["merge_batched16"]["pooled_median_us"]
        )
        assert abs(bnd - expected_bnd) < 1e-3

    cmp_d = p2["comparison_cand0_vs_cand2"]
    assert cmp_d["reproduces_within_10pct"] is True
    assert cmp_d["ratio_rel_err_vs_frozen"] <= 0.10


def test_template_isa_equivalence_with_frozen_kernels(results):
    p2_asm = results["pilot2_phase_dissection"]["asm_kernels"]
    p3_asm = results["pilot3_factorial16"]["asm_kernels"]

    pairs = [
        ("p2_cand0_main", "p3_main_s16_t128_p1_ld4096"),
        ("p2_cand2_main", "p3_main_s8_t256_p16_ld4096"),
        ("p2_cand0_merge", "p3_merge_s16_p1"),
        ("p2_cand2_merge", "p3_merge_s8_p16"),
    ]
    for sym_frozen, sym_tmpl in pairs:
        a = p2_asm[sym_frozen]
        b = p3_asm[sym_tmpl]
        for key in (
            "num_mt_regs",
            "num_st_regs",
            "max_warps_per_peu",
            "spills",
            "ldg_b128_count",
            "stg_total_count",
            "sm_bperm_b32_count",
            "fma_inst_count",
            "barrier_inst_count",
        ):
            assert a[key] == b[key], f"Mismatch on {key} between {sym_frozen} ({a[key]}) and {sym_tmpl} ({b[key]})"


def test_pilot3_factorial16_completeness_and_anova(results):
    p3 = results["pilot3_factorial16"]
    variants = p3["variants"]
    assert len(variants) == 16

    seen_combos = set()
    for v in variants:
        combo = (v["split_k"], v["threads_per_cta"], v["scratch_m_pitch"], v["b_ld"])
        seen_combos.add(combo)
        assert v["accuracy"]["passed"] is True
        assert v["accuracy"]["max_abs_err"] < 0.015
        assert v["accuracy"]["max_rel_err"] < 0.002
        assert v["asm_main"]["num_mt_regs"] > 0
        assert v["asm_main"]["max_warps_per_peu"] > 0
        assert v["asm_main"]["spills"] is False
        assert v["runtime_main"]["active_blocks_per_cu"] > 0
        assert len(v["timings_us"]["full_batched16"]["block_medians_us"]) == 3

    assert len(seen_combos) == 16

    for metric_name in ("log_T_main_batched16", "log_T_merge_batched16", "log_T_full_batched16"):
        fe = p3["factorial_effects"][metric_name]
        assert len(fe["main_effects"]) == 4
        assert len(fe["two_way_interactions"]) == 6
        assert len(fe["higher_order_interactions"]) == 5
        all_terms = [
            *fe["main_effects"].values(),
            *fe["two_way_interactions"].values(),
            *fe["higher_order_interactions"].values(),
        ]
        total_pct = sum(t["variance_share_pct"] for t in all_terms)
        assert abs(total_pct - 100.0) < 0.05
        decomp = fe["cand0_minus_cand2_ln_decomposition"]
        assert abs(decomp["actual_delta_ln"] - decomp["reconstructed_delta_ln"]) < 1e-4


def test_pilot4_mechanism_controls(results):
    p4 = results["pilot4_mechanism_controls"]
    assert p4["config"]["control3_sink_only_verified"] is True

    mod_map = p4["alignment_slot0_mod_65536"]
    assert mod_map["0B"] == 0
    assert mod_map["128B"] == 128
    assert mod_map["512B"] == 512
    assert mod_map["4096B"] == 4096
    assert mod_map["65536B"] == 0

    assert len(p4["accuracy_checks"]) >= 28
    for tag, acc in p4["accuracy_checks"].items():
        assert acc["passed"] is True, f"Accuracy failed on {tag}"
        assert acc["max_abs_err"] < 0.015

    controls = p4["controls"]
    expected_groups = {
        "control1_cta_indexing",
        "control2_base_alignment",
        "control3_scratch_write_suppression",
        "control4_merge_cta_geometry",
        "control5_warm_vs_cold_b",
        "control6_kspan_loop_depth",
    }
    assert set(controls.keys()) == expected_groups
    assert len(controls["control6_kspan_loop_depth"]) == 8
