"""Offline unit tests for Phase 2 Micro-Wave 2B-1: `op_sim/residency.py` and `op_sim/memory.py`."""

from __future__ import annotations

import ast
from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any, Dict

import pytest

from gpu_perf_sim.op_sim.memory import (
    PATH_A_BIT,
    PATH_B_BIT,
    PATH_C_BIT,
    PATH_D_BIT,
    _infer_working_set_mode,
    compute_access_dependency_map,
    compute_access_transactions,
    compute_multiscale_dispersion,
    derive_locality_descriptors,
    estimate_phase_memory_service,
    interpolate_loaded_latency_ns,
    interpolate_p31_efficiency,
    interpolate_stream_and_cache_bandwidth,
    make_cohort_memory_estimator,
    predict_p33_locality_bandwidth,
)
from gpu_perf_sim.op_sim.plans import GridPlan, LiveValueEstimate, MemoryAccess
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.residency import (
    ResidencyResult,
    estimate_live_register_realization,
    evaluate_residency,
)
from gpu_perf_sim.op_sim.specs import ExecutionContext

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_V1_1_PATH = PROJECT_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_1.json"
PART_P3_V1_1_PATH = (
    PROJECT_ROOT / "validation" / "fixtures" / "phase1_v1_1" / "phase1_capture" / "part_p3_v1_1.json"
)


@pytest.fixture(scope="module")
def hw_profile() -> HardwareProfile:
    assert PROFILE_V1_1_PATH.is_file(), f"Missing profile: {PROFILE_V1_1_PATH}"
    return HardwareProfile.from_json(PROFILE_V1_1_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def part_p3_data() -> Dict[str, Any]:
    assert PART_P3_V1_1_PATH.is_file(), f"Missing P3 capture artifact: {PART_P3_V1_1_PATH}"
    return json.loads(PART_P3_V1_1_PATH.read_text(encoding="utf-8"))


def _make_grid(
    threads: int = 64,
    launched: int = 832,
    task_shape: tuple[int, ...] = (832,),
    mapping: str = "row_fastest",
    residency_limit: int | None = None,
) -> GridPlan:
    prod = 1
    for d in task_shape:
        prod *= d
    return GridPlan(
        grid_shape=(launched, 1, 1),
        threads_per_cta=threads,
        logical_task_shape=task_shape,
        productive_ctas=min(launched, prod),
        cta_index_mapping=mapping,
        residency_limit=residency_limit,
    )


def test_extended_op_sim_forbidden_tokens_clean() -> None:
    """Ensure extra vendor/mode tokens (`async_bsm_128b`, `xcore1000`) and `hw_probe` imports never appear in `op_sim/`."""
    op_sim_dir = PROJECT_ROOT / "src" / "gpu_perf_sim" / "op_sim"
    extra_tokens = ("c550", "h100", "mi300", "bsm_direct", "async_bsm_128b", "xcore1000")
    violations = []
    for py_path in sorted(op_sim_dir.rglob("*.py")):
        rel = py_path.relative_to(PROJECT_ROOT).as_posix()
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "hw_probe" in alias.name.split("."):
                        violations.append(f"{rel}:{node.lineno} imports hw_probe via {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "hw_probe" in mod.split("."):
                    violations.append(f"{rel}:{node.lineno} imports hw_probe via {mod}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                low = node.value.lower()
                for tok in extra_tokens:
                    if tok in low:
                        violations.append(f"{rel}:{getattr(node, 'lineno', 0)} contains forbidden token {tok!r}")
            elif isinstance(node, ast.Name):
                low_id = node.id.lower()
                for tok in extra_tokens:
                    if tok in low_id:
                        violations.append(f"{rel}:{getattr(node, 'lineno', 0)} identifier contains {tok!r}: {node.id}")
    assert not violations, "Forbidden tokens/imports found in op_sim:\n" + "\n".join(violations)


def test_residency_mt_st_smem_t192_and_residency_limit_cliffs(hw_profile: HardwareProfile) -> None:
    """Verify exact MT, ST, mixed-SMEM, T=192, and deliberate `residency_limit` cliffs."""
    grid_t64 = _make_grid(threads=64)
    base_lv = LiveValueEstimate(16, 8, 0, 0, 4, 4, scalar_words=24)

    # 1. Vector register (MT) cliffs at T=64: 64->32, 65->28, 73->24, 81->20
    mt_expected = [
        (64, 32, "block_or_wave_slots"),
        (65, 28, "register_pool:vector_0"),
        (72, 28, "register_pool:vector_0"),
        (73, 24, "register_pool:vector_0"),
        (80, 24, "register_pool:vector_0"),
        (81, 20, "register_pool:vector_0"),
    ]
    for mt, exp_blocks, exp_lim in mt_expected:
        res = evaluate_residency(
            grid_t64,
            base_lv,
            hw_profile,
            compiled_resources={"vector_regs": mt, "scalar_regs": 28, "shared_bytes": 0},
        )
        assert res.capacity_blocks_per_cu == exp_blocks, f"MT={mt} expected {exp_blocks}, got {res}"
        assert res.effective_blocks_per_cu == exp_blocks
        assert res.active_waves_per_cu == exp_blocks
        assert res.limiting_resource == exp_lim
        assert res.vector_regs_used == mt
        assert res.scalar_regs_used == 28
        assert ResidencyResult.from_dict(res.to_dict()) == res

    # 2. Scalar register (ST) cliffs at T=64: 80->32, 88->28, 102->24 (across all 6 ST equivalence candidates!)
    st_expected = [
        (80, 32, "block_or_wave_slots"),
        (88, 28, "register_pool:scalar_0"),
        (102, 24, "register_pool:scalar_0"),
    ]
    for st, exp_blocks, exp_lim in st_expected:
        res = evaluate_residency(
            grid_t64,
            base_lv,
            hw_profile,
            compiled_resources={"vector_regs": 38, "scalar_regs": st, "shared_bytes": 0},
        )
        assert res.capacity_blocks_per_cu == exp_blocks, f"ST={st} expected {exp_blocks}, got {res}"
        assert res.effective_blocks_per_cu == exp_blocks
        assert res.limiting_resource == exp_lim
        assert res.alternative_capacities == (exp_blocks,)

    # Diagnostic mode with `scalar_regs=None` leaves scalar pool unconstrained + diagnostic note
    res_no_st = evaluate_residency(
        grid_t64,
        LiveValueEstimate(16, 8, 0, 0, 4, 4, scalar_words=104),
        hw_profile,
        compiled_resources={"vector_regs": 64, "scalar_regs": None, "shared_bytes": 0},
    )
    assert res_no_st.capacity_blocks_per_cu == 32
    assert res_no_st.scalar_regs_used is None
    assert any("unconstrained" in n for n in res_no_st.notes)

    # 3. Mixed static + dynamic SMEM discriminator (Gate G6): 8+2040 -> 32 (2048B), 8+2048 -> 25 (2560B)
    lv_8_2040 = LiveValueEstimate(16, 8, 0, 0, 4, 4, shared_static_bytes=8, shared_dynamic_bytes=2040)
    res_8_2040 = evaluate_residency(
        grid_t64,
        lv_8_2040,
        hw_profile,
        compiled_resources={"vector_regs": 38, "scalar_regs": 28},
    )
    assert res_8_2040.shared_bytes_allocated == 2048
    assert res_8_2040.capacity_blocks_per_cu == 32

    lv_8_2048 = LiveValueEstimate(16, 8, 0, 0, 4, 4, shared_static_bytes=8, shared_dynamic_bytes=2048)
    res_8_2048 = evaluate_residency(
        grid_t64,
        lv_8_2048,
        hw_profile,
        compiled_resources={"vector_regs": 38, "scalar_regs": 28},
    )
    assert res_8_2048.shared_bytes_allocated == 2560
    assert res_8_2048.capacity_blocks_per_cu == 25
    assert res_8_2048.limiting_resource == "shared_memory"

    # Also verify `round_separately` synthetic pool rule gives 25 on 8+2040 (512 + 2048 = 2560)
    topo = hw_profile.refinements.residency_topology
    assert topo is not None
    sep_smem_pool = replace(topo.shared_memory_pools[0], combine_rule="round_separately")
    hw_sep = replace(
        hw_profile,
        refinements=replace(hw_profile.refinements, residency_topology=replace(topo, shared_memory_pools=(sep_smem_pool,))),
    )
    res_sep = evaluate_residency(
        grid_t64,
        lv_8_2040,
        hw_sep,
        compiled_resources={"vector_regs": 38, "scalar_regs": 28},
    )
    assert res_sep.shared_bytes_allocated == 2560
    assert res_sep.capacity_blocks_per_cu == 25

    # 4. Non-power-of-two T=192 (3 waves/CTA, pooled 4 partitions): 10 / 9 / 8 / 6
    grid_t192 = _make_grid(threads=192)
    for mt, exp_b in ((64, 10), (65, 9), (73, 8), (81, 6)):
        res_192 = evaluate_residency(
            grid_t192,
            base_lv,
            hw_profile,
            compiled_resources={"vector_regs": mt, "scalar_regs": 28, "shared_bytes": 0},
        )
        assert res_192.capacity_blocks_per_cu == exp_b
        assert res_192.active_waves_per_cu == exp_b * 3

    # 5. Deliberate occupancy clamping (`grid.residency_limit = 5`)
    grid_clamped = _make_grid(threads=192, residency_limit=5)
    res_clamped = evaluate_residency(
        grid_clamped,
        base_lv,
        hw_profile,
        compiled_resources={"vector_regs": 64, "scalar_regs": 28, "shared_bytes": 0},
    )
    assert res_clamped.capacity_blocks_per_cu == 10
    assert res_clamped.effective_blocks_per_cu == 5
    assert res_clamped.active_waves_per_cu == 15
    assert res_clamped.limiting_resource == "residency_limit"


def test_residency_blind_cliff_alternatives_and_tier1_fallback(hw_profile: HardwareProfile) -> None:
    """Verify blind register realization uncertainty straddles cliffs and Tier-1 fallback matches."""
    grid_t64 = _make_grid(threads=64)

    # Far from any cliff: R_logical = 24 -> deterministic single capacity (32,)
    lv_low = LiveValueEstimate(8, 8, 0, 0, 4, 4, scalar_words=24)
    exp_v_low, exp_s_low, (lo_low, hi_low) = estimate_live_register_realization(lv_low, hw_profile)
    assert lo_low <= exp_v_low <= hi_low < 64
    assert exp_s_low == 24
    res_low = evaluate_residency(grid_t64, lv_low, hw_profile)
    assert res_low.capacity_blocks_per_cu == 32
    assert res_low.alternative_capacities == (32,)

    # Right on the 64->65 vector register cliff: blind mode propagates discrete (28, 32) scenarios!
    lv_cliff = LiveValueEstimate(32, 16, 4, 0, 8, 4, scalar_words=24)  # R_logical = 64
    exp_v, _, (v_lo, v_hi) = estimate_live_register_realization(lv_cliff, hw_profile)
    assert exp_v == 64
    assert v_lo <= 64 and v_hi >= 65
    res_cliff = evaluate_residency(grid_t64, lv_cliff, hw_profile)
    assert res_cliff.capacity_blocks_per_cu == 32
    assert res_cliff.alternative_capacities == (28, 32)
    assert res_cliff.evidence_status == "inferred"

    # Match all 21 archived cliff_observations in diagnostic mode AND Tier-1 fallback mode
    hw_tier1_only = replace(
        hw_profile,
        refinements=replace(hw_profile.refinements, residency_topology=None),
    )
    cliffs = hw_profile.core["residency_frontier"].value["cliff_observations"]
    assert len(cliffs) == 21
    for obs in cliffs:
        g_obs = _make_grid(threads=int(obs["threads"]))
        lv_obs = LiveValueEstimate(
            16,
            0,
            0,
            0,
            0,
            0,
            shared_static_bytes=int(obs["static_smem_bytes"]),
            shared_dynamic_bytes=int(obs["dynamic_smem_bytes"]),
        )
        comp = {
            "vector_regs": int(obs["num_mt_regs"]),
            "scalar_regs": int(obs["num_st_regs"]),
            "static_shared_bytes": int(obs["static_smem_bytes"]),
            "dynamic_shared_bytes": int(obs["dynamic_smem_bytes"]),
        }
        r_t2 = evaluate_residency(g_obs, lv_obs, hw_profile, compiled_resources=comp)
        r_t1 = evaluate_residency(g_obs, lv_obs, hw_tier1_only, compiled_resources=comp)
        assert r_t2.capacity_blocks_per_cu == int(obs["B_model_capacity"]), f"Tier-2 mismatch on {obs['cliff_id']}"
        assert r_t1.capacity_blocks_per_cu == int(obs["B_model_capacity"]), f"Tier-1 fallback mismatch on {obs['cliff_id']}"


def test_p33_cardless_estimator_and_dispersion_match_archive(
    hw_profile: HardwareProfile,
    part_p3_data: Dict[str, Any],
) -> None:
    """Verify cardless P33 estimator matches all 288 holdout rows to < 1e-12 and dispersion matches C++ probe."""
    eval_block = part_p3_data["gates"]["p33_holdout_evaluation"]
    hold_preds = eval_block["holdout_predictions"]
    narrow_preds = eval_block["narrow_transfer_predictions"]
    assert len(hold_preds) == 108
    assert len(narrow_preds) == 180

    for item in list(hold_preds) + list(narrow_preds):
        bw_pred, cov_status, eids = predict_p33_locality_bandwidth(item, hw_profile)
        expected_bw = float(item["predicted_locality_bandwidth_gbps"])
        assert math.isclose(bw_pred, expected_bw, rel_tol=1e-12, abs_tol=1e-12), (
            f"Condition {item['condition_id']} mismatch: {bw_pred} vs {expected_bw}"
        )
        assert cov_status in ("measured", "interpolated")
        assert "p33.mempar.train_fractional" in eids

    # Smoothed local-linear ridge estimate on training coordinate -> "interpolated" (never falsely "measured")
    train_row_0 = hw_profile.core["memory_concurrency_curve"].value["curve"]["rows"][0]
    bw_tr0, train_cov, _ = predict_p33_locality_bandwidth(train_row_0, hw_profile)
    assert bw_tr0 > 0.0 and not math.isclose(bw_tr0, float(train_row_0["useful_bandwidth"]), rel_tol=1e-6)
    assert train_cov == "interpolated"

    # Strict P33 coverage (`extrapolation == 'forbidden'`): ANY out-of-bounds query -> "out_of_coverage"
    extrap_q = dict(train_row_0)
    extrap_q["useful_bytes"] = 134217728  # 128 MiB (> 96 MiB supported max; zero 0.25x-8x extrapolation!)
    bw_ext, st_ext, _ = predict_p33_locality_bandwidth(extrap_q, hw_profile)
    assert bw_ext == 0.0 and st_ext == "out_of_coverage"

    ooc_q = dict(train_row_0)
    ooc_q["cta_span_bytes"] = 16  # Below 128B minimum supported P33 span
    _, st_ooc, _ = predict_p33_locality_bandwidth(ooc_q, hw_profile)
    assert st_ooc == "out_of_coverage"

    # Verify Python `compute_multiscale_dispersion` matches C++ P33 probe `D_128B, D_2KiB, D_8KiB, D_64KiB`
    raw_rows = part_p3_data["raw_probe_outputs"]["p33_memory_parallelism"]["memory_parallelism_rows"]
    for cid, mapping in (
        (707, "split_fastest"),
        (708, "tile_fastest"),
        (812, "within_row_fastest"),
        (813, "within_row_fastest"),
        (814, "row_fastest"),
        (818, "split_fastest"),
        (820, "tile_fastest"),
    ):
        r = next(x for x in raw_rows if int(x["condition_id"]) == cid)
        c_split = 512
        num_col_splits = int(r["logical_row_used_bytes"]) // c_split
        num_row_tiles = int(r["total_tasks"]) // num_col_splits
        active_ctas = int(r["active_waves_device"]) // (int(r["block_threads"]) // 64)
        grid = GridPlan(
            grid_shape=(int(r["grid_ctas"]), 1, 1),
            threads_per_cta=int(r["block_threads"]),
            logical_task_shape=(num_row_tiles, num_col_splits),
            productive_ctas=int(r["total_tasks"]),
            cta_index_mapping=mapping,
        )
        acc = MemoryAccess(
            access_id="stream_read",
            allocation_id="S",
            direction="read",
            element_bytes=4,
            vector_bytes_per_lane=16,
            lane_address_pattern="strided",
            active_lanes_per_wave=64,
            row_pitch_bytes=int(r["row_pitch_bytes"]),
            cta_contiguous_span_bytes=int(r["cta_span_bytes"]),
            unique_bytes=int(r["useful_bytes"]),
            issued_bytes_per_cta=int(r["useful_bytes"]) // int(r["total_tasks"]),
            independent_load_groups=int(r["load_groups_q"]),
        )
        disp = compute_multiscale_dispersion(acc, grid, active_ctas)
        assert math.isclose(disp[128], float(r["D_128B"]), rel_tol=1e-7), f"D_128B mismatch on cond {cid}"
        assert math.isclose(disp[2048], float(r["D_2KiB"]), rel_tol=1e-7), f"D_2KiB mismatch on cond {cid}"
        assert math.isclose(disp[8192], float(r["D_8KiB"]), rel_tol=1e-7), f"D_8KiB mismatch on cond {cid}"
        assert math.isclose(disp[65536], float(r["D_64KiB"]), rel_tol=1e-7), f"D_64KiB mismatch on cond {cid}"


def test_path_a_nonmonotonic_occupancy_reversal_and_tile_vs_split_ordering(
    hw_profile: HardwareProfile,
) -> None:
    """Verify Path A predicts nonmonotonic occupancy reversal AND `tile_fastest` faster than `split_fastest`
    on a generic narrow-span `T=128, Q=1, S_row=8KiB` plan purely from `c550_hw_profile_v1_1.json`.
    """
    ctx = ExecutionContext(context_id="ctx_stream", timing_mode="stream_amortized", cache_protocol="rotate_all")
    lv = LiveValueEstimate(16, 16, 8, 2, 8, 4, scalar_words=24)  # Unclamped T=128 capacity = 16 blocks/CU

    useful_bytes = 48 * 1024 * 1024  # 50,331,648 B
    total_tasks = 3072
    task_shape = (256, 12)

    def _eval_plan(mapping: str, residency_limit: int | None, span_bytes: int = 128):
        grid = GridPlan(
            grid_shape=(total_tasks, 1, 1),
            threads_per_cta=128,
            logical_task_shape=task_shape,
            productive_ctas=total_tasks,
            cta_index_mapping=mapping,
            residency_limit=residency_limit,
        )
        res = evaluate_residency(
            grid,
            lv,
            hw_profile,
            compiled_resources={"vector_regs": 56, "scalar_regs": 28, "shared_bytes": 0},
        )
        acc = MemoryAccess(
            access_id="narrow_strided_read",
            allocation_id="M",
            direction="read",
            element_bytes=2,
            vector_bytes_per_lane=16,
            lane_address_pattern="strided",
            active_lanes_per_wave=64,
            row_pitch_bytes=8192,
            cta_contiguous_span_bytes=span_bytes,
            unique_bytes=useful_bytes,
            issued_bytes_per_cta=useful_bytes // total_tasks,
            issued_byte_scope="per_cta_per_phase",
            independent_load_groups=1,
        )
        desc = derive_locality_descriptors(acc, grid, res, hw_profile)
        assert desc["Q"] == 1 and desc["S_row"] == 8192 and desc["B_span"] == span_bytes
        est = estimate_phase_memory_service((acc,), grid, res, hw_profile, ctx, iterations=8)
        return res, est

    res_sf_16, est_sf_16 = _eval_plan("split_fastest", residency_limit=None, span_bytes=128)
    res_sf_10, est_sf_10 = _eval_plan("split_fastest", residency_limit=10, span_bytes=128)
    res_sf_5, est_sf_5 = _eval_plan("split_fastest", residency_limit=5, span_bytes=128)

    res_tf_16, est_tf_16 = _eval_plan("tile_fastest", residency_limit=None, span_bytes=128)
    res_tf_10, est_tf_10 = _eval_plan("tile_fastest", residency_limit=10, span_bytes=128)
    res_tf_5, est_tf_5 = _eval_plan("tile_fastest", residency_limit=5, span_bytes=128)

    assert res_sf_16.effective_blocks_per_cu == 16
    assert res_sf_10.effective_blocks_per_cu == 10
    assert res_sf_5.effective_blocks_per_cu == 5

    # Anti-double-counting invariants on Path A
    for est in (est_sf_16, est_sf_10, est_sf_5, est_tf_16, est_tf_10, est_tf_5):
        assert est.resource_demands["selected_paths"] == float(PATH_A_BIT)
        assert est.resource_demands["path_a_count"] == 1.0
        assert est.resource_demands["useful_read_bytes"] == float(useful_bytes)
        assert est.resource_demands["dependency_latency_ns"] == 0.0
        assert est.includes_launch is False
        assert est.includes_transaction_loss is True
        assert est.includes_concurrency_loss is True
        est.assert_can_add_launch()
        with pytest.raises(ValueError):
            est.assert_can_apply_transaction_loss()
        with pytest.raises(ValueError):
            est.assert_can_apply_concurrency_loss()

    # 1. Nonmonotonic occupancy reversal: lower residency_limit (5 < 10 < 16 blocks/CU) is FASTER!
    assert est_sf_5.time_ns < est_sf_10.time_ns < est_sf_16.time_ns
    assert est_sf_5.resource_demands["effective_bw_gbps"] > est_sf_10.resource_demands["effective_bw_gbps"]
    assert est_sf_10.resource_demands["effective_bw_gbps"] > est_sf_16.resource_demands["effective_bw_gbps"]
    assert est_tf_10.time_ns < est_tf_16.time_ns

    # 2. Task-mapping reversal: `tile_fastest` is STRICTLY FASTER than `split_fastest` at matched occupancy!
    assert est_tf_16.time_ns < est_sf_16.time_ns
    assert est_tf_10.time_ns < est_sf_10.time_ns
    assert est_tf_5.time_ns < est_sf_5.time_ns

    # Also verify at B_span = 256B, T=128, Q=1, S_row=8192B (10 blocks/CU): tile_fastest < split_fastest
    _, est_sf_256 = _eval_plan("split_fastest", residency_limit=10, span_bytes=256)
    _, est_tf_256 = _eval_plan("tile_fastest", residency_limit=10, span_bytes=256)
    assert est_tf_256.time_ns < est_sf_256.time_ns


def test_path_b_copy_byte_basis_identity_and_asymmetric_128b_read_64b_write_alignment(
    hw_profile: HardwareProfile,
) -> None:
    """Verify Path B copy `2N / BW_agg == N / BW_useful` identity and asymmetric 128B/64B sector cliff."""
    ctx = ExecutionContext(context_id="ctx_path_b", timing_mode="stream_amortized", cache_protocol="rotate_all")
    n_bytes = 256 * 1024 * 1024
    grid = _make_grid(threads=256, launched=416, task_shape=(416,))
    lv = LiveValueEstimate(8, 8, 0, 0, 4, 4)
    res = evaluate_residency(grid, lv, hw_profile, compiled_resources={"vector_regs": 32, "scalar_regs": 24})

    # 1. Copy & Triad aggregate vs useful byte-basis identity
    bw_copy_agg, _ = interpolate_stream_and_cache_bandwidth(
        n_bytes, 416, "copy", hw_profile, byte_basis="aggregate_rw"
    )
    bw_copy_useful, _ = interpolate_stream_and_cache_bandwidth(
        n_bytes, 416, "copy", hw_profile, byte_basis="useful_logical"
    )
    assert math.isclose(bw_copy_agg, 2.0 * bw_copy_useful, rel_tol=1e-12)
    assert math.isclose((2.0 * n_bytes) / bw_copy_agg, float(n_bytes) / bw_copy_useful, rel_tol=1e-12)

    bw_triad_agg, _ = interpolate_stream_and_cache_bandwidth(
        n_bytes, 416, "triad", hw_profile, byte_basis="aggregate_rw"
    )
    bw_triad_useful, _ = interpolate_stream_and_cache_bandwidth(
        n_bytes, 416, "triad", hw_profile, byte_basis="useful_logical"
    )
    assert math.isclose(bw_triad_agg, 3.0 * bw_triad_useful, rel_tol=1e-12)

    copy_rd = MemoryAccess(
        access_id="copy_src",
        allocation_id="SRC",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=16,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        unique_bytes=n_bytes,
    )
    copy_wr = MemoryAccess(
        access_id="copy_dst",
        allocation_id="DST",
        direction="write",
        element_bytes=4,
        vector_bytes_per_lane=16,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        unique_bytes=n_bytes,
    )
    est_copy = estimate_phase_memory_service((copy_rd, copy_wr), grid, res, hw_profile, ctx)
    assert est_copy.resource_demands["selected_paths"] == float(PATH_B_BIT)
    assert est_copy.byte_basis == "aggregate_rw"
    assert est_copy.resource_demands["useful_read_bytes"] == float(n_bytes)
    assert est_copy.resource_demands["useful_write_bytes"] == float(n_bytes)
    assert math.isclose(est_copy.time_ns, (2.0 * n_bytes) / bw_copy_agg, rel_tol=1e-12)
    assert math.isclose(est_copy.time_ns, float(n_bytes) / bw_copy_useful, rel_tol=1e-12)

    # 2. Asymmetric 128B read / 64B write alignment cliff on 4B contiguous accesses (ZERO RFO double-counting!)
    rd_4b = MemoryAccess(
        access_id="rd_4b",
        allocation_id="R",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        unique_bytes=n_bytes,
    )
    wr_4b = MemoryAccess(
        access_id="wr_4b",
        allocation_id="W",
        direction="write",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        unique_bytes=n_bytes,
    )

    tx_r0 = compute_access_transactions(rd_4b, hw_profile, alignment_offset_bytes=0)
    tx_r64 = compute_access_transactions(rd_4b, hw_profile, alignment_offset_bytes=64)
    tx_r128 = compute_access_transactions(rd_4b, hw_profile, alignment_offset_bytes=128)
    assert (tx_r0["sector_bytes"], tx_r0["N_sectors"], tx_r0["X_j"]) == (128, 2, 256)
    assert (tx_r64["sector_bytes"], tx_r64["N_sectors"], tx_r64["X_j"]) == (128, 3, 384)
    assert (tx_r128["sector_bytes"], tx_r128["N_sectors"], tx_r128["X_j"]) == (128, 2, 256)

    tx_w0 = compute_access_transactions(wr_4b, hw_profile, alignment_offset_bytes=0)
    tx_w4 = compute_access_transactions(wr_4b, hw_profile, alignment_offset_bytes=4)
    tx_w64 = compute_access_transactions(wr_4b, hw_profile, alignment_offset_bytes=64)
    assert (tx_w0["sector_bytes"], tx_w0["N_sectors"], tx_w0["X_j"], tx_w0["has_partial_sector"]) == (64, 4, 256, False)
    assert (tx_w4["sector_bytes"], tx_w4["N_sectors"], tx_w4["X_j"], tx_w4["has_partial_sector"]) == (64, 5, 320, True)
    assert (tx_w64["sector_bytes"], tx_w64["N_sectors"], tx_w64["X_j"], tx_w64["has_partial_sector"]) == (64, 4, 256, False)

    eta_w0, st_w0, _ = interpolate_p31_efficiency(wr_4b, hw_profile, alignment_offset_bytes=0)
    eta_w4, st_w4, _ = interpolate_p31_efficiency(wr_4b, hw_profile, alignment_offset_bytes=4)
    eta_w64, st_w64, _ = interpolate_p31_efficiency(wr_4b, hw_profile, alignment_offset_bytes=64)
    assert st_w0 == st_w4 == st_w64 == "measured"
    assert math.isclose(eta_w0, 1.0, rel_tol=1e-9)
    assert eta_w4 < 0.10  # ~0.09024 (11.08x empirical partial-write slowdown!)
    assert eta_w64 > 0.99  # Full recovery at 64B write sector boundary!

    eta_r64, _, _ = interpolate_p31_efficiency(rd_4b, hw_profile, alignment_offset_bytes=64)
    eta_r128, _, _ = interpolate_p31_efficiency(rd_4b, hw_profile, alignment_offset_bytes=128)
    assert eta_r64 < 0.95  # Read is still misaligned at 64B (128B read sector!)
    assert eta_r128 > 0.99  # Read recovers at 128B!

    # Verify Path B applies ONLY eta_31 to P30 write BW (no double-counting of 5/4 sector ratio or 2x RFO bytes!)
    est_w0 = estimate_phase_memory_service((wr_4b,), grid, res, hw_profile, ctx, alignment_offset_bytes=0)
    est_w4 = estimate_phase_memory_service((wr_4b,), grid, res, hw_profile, ctx, alignment_offset_bytes=4)
    est_w64 = estimate_phase_memory_service((wr_4b,), grid, res, hw_profile, ctx, alignment_offset_bytes=64)
    assert est_w4.resource_demands["selected_paths"] == float(PATH_B_BIT)
    assert est_w4.resource_demands["useful_write_bytes"] == float(n_bytes)
    assert math.isclose(est_w4.time_ns / est_w0.time_ns, 1.0 / eta_w4, rel_tol=1e-9)
    assert math.isclose(est_w64.time_ns / est_w0.time_ns, 1.0 / eta_w64, rel_tol=1e-9)


def test_path_c_analytical_fallback_and_path_d_dependent_latency(
    hw_profile: HardwareProfile,
) -> None:
    """Verify Path C analytical sector fallback outside P31 coverage and Path D P32 dependent chase latency."""
    ctx = ExecutionContext(context_id="ctx_cd", timing_mode="stream_amortized", cache_protocol="rotate_all")
    grid_many = _make_grid(threads=256, launched=416, task_shape=(416,))
    lv = LiveValueEstimate(8, 8, 0, 0, 4, 4)
    res_many = evaluate_residency(grid_many, lv, hw_profile, compiled_resources={"vector_regs": 32, "scalar_regs": 24})

    # 1. Path C: 1D stride = 128 elements (512B stride on 4B elements, outside P31 max stride 64, cta_span=0)
    acc_extreme_stride = MemoryAccess(
        access_id="stride_128_elems",
        allocation_id="S",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="strided",
        active_lanes_per_wave=64,
        row_pitch_bytes=512,
        cta_contiguous_span_bytes=0,
        unique_bytes=64 * 1024 * 1024,
        issued_bytes_per_cta=(16 * 1024 * 1024) // 416,
    )
    _, p31_st, _ = interpolate_p31_efficiency(acc_extreme_stride, hw_profile)
    assert p31_st == "out_of_coverage"

    est_c = estimate_phase_memory_service((acc_extreme_stride,), grid_many, res_many, hw_profile, ctx)
    assert est_c.resource_demands["selected_paths"] == float(PATH_C_BIT)
    assert est_c.resource_demands["path_c_count"] == 1.0
    assert est_c.byte_basis == "transaction_sector"
    assert est_c.coverage_status == "analytical_fallback"
    # Each 4B lane spaced 512B apart touches its own 128B sector -> 32x transaction amplification!
    assert math.isclose(
        est_c.resource_demands["transaction_read_bytes"] / est_c.resource_demands["useful_read_bytes"],
        32.0,
        rel_tol=1e-9,
    )

    # 2. P32 loaded latency hierarchy monotonicity + Path D serial pointer chase
    lat_l1_0, _ = interpolate_loaded_latency_ns(8 * 1024, 0.0, hw_profile)
    lat_l2_0, _ = interpolate_loaded_latency_ns(2 * 1024 * 1024, 0.0, hw_profile)
    lat_hbm_0, _ = interpolate_loaded_latency_ns(64 * 1024 * 1024, 0.0, hw_profile)
    lat_hbm_95, _ = interpolate_loaded_latency_ns(64 * 1024 * 1024, 0.95, hw_profile)
    assert lat_l1_0 < lat_l2_0 < lat_hbm_0 < lat_hbm_95

    grid_1cta = _make_grid(threads=64, launched=1, task_shape=(1,))
    res_1cta = evaluate_residency(grid_1cta, lv, hw_profile, compiled_resources={"vector_regs": 32, "scalar_regs": 24})
    acc_chase = MemoryAccess(
        access_id="serial_ptr_chase",
        allocation_id="PTR",
        direction="read",
        element_bytes=8,
        vector_bytes_per_lane=8,
        lane_address_pattern="indirect_gather",
        active_lanes_per_wave=1,
        unique_bytes=64 * 1024 * 1024,
        issued_bytes_per_cta=8,
        independent_load_groups=1,
        dependency_group="serial_chase",
        is_indirect=True,
        gather_unique_lines_per_wave=1,
    )
    est_d = estimate_phase_memory_service((acc_chase,), grid_1cta, res_1cta, hw_profile, ctx, iterations=1000)
    assert est_d.resource_demands["selected_paths"] == float(PATH_D_BIT)
    assert est_d.resource_demands["path_d_count"] == 1.0
    assert math.isclose(est_d.resource_demands["dependency_latency_ns"], 1000.0 * lat_hbm_0, rel_tol=1e-9)
    assert math.isclose(compute_access_dependency_map(est_d)["serial_ptr_chase"], lat_hbm_0, rel_tol=1e-9)
    assert math.isclose(est_d.resource_demands["first_response_ns"], lat_hbm_0, rel_tol=1e-9)
    # Throughput service time (`time_ns == resource_service_ns`) is strictly separated from dependency latency!
    assert math.isclose(est_d.time_ns, est_d.resource_demands["resource_service_ns"], rel_tol=1e-12)
    assert 0.0 < est_d.time_ns < est_d.resource_demands["dependency_latency_ns"]


def test_broadcast_mask_indirect_transactions_triad_and_cliff_service_alternatives(
    hw_profile: HardwareProfile,
) -> None:
    """Verify broadcast deduplication, partial masks, indirect line spread, triad identity, and cliff alternatives."""
    ctx = ExecutionContext(context_id="ctx_extra", timing_mode="stream_amortized", cache_protocol="rotate_all")

    # 1. Uniform broadcast deduplication: 64 lanes reading same 4B address -> 1 read sector (128B), NOT 64 sectors
    acc_bcast = MemoryAccess(
        access_id="bcast_4b",
        allocation_id="B0",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="broadcast",
        active_lanes_per_wave=64,
        cta_contiguous_span_bytes=0,
    )
    tx_b = compute_access_transactions(acc_bcast, hw_profile)
    assert tx_b["U_j"] == 256
    assert tx_b["unique_requested_bytes"] == 4
    assert tx_b["N_sectors"] == 1
    assert tx_b["X_j"] == 128

    # 2. Subgroup broadcast: 64 lanes x 16B over 128B span -> unique 128B, 1 read sector (128B)
    acc_sub_bcast = MemoryAccess(
        access_id="sub_bcast_16b",
        allocation_id="B1",
        direction="read",
        element_bytes=2,
        vector_bytes_per_lane=16,
        lane_address_pattern="broadcast",
        active_lanes_per_wave=64,
        cta_contiguous_span_bytes=128,
    )
    tx_sb = compute_access_transactions(acc_sub_bcast, hw_profile)
    assert tx_sb["U_j"] == 1024
    assert tx_sb["unique_requested_bytes"] == 128
    assert tx_sb["N_sectors"] == 1
    assert tx_sb["X_j"] == 128

    # 3. Partial active-lane mask (16 lanes x 4B = 64B): 1 read sector (128B, partial) vs 1 write sector (64B, full!)
    acc_mask_r = MemoryAccess(
        access_id="mask_r",
        allocation_id="MR",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="predicated_partial",
        active_lanes_per_wave=16,
    )
    acc_mask_w = replace(acc_mask_r, access_id="mask_w", direction="write")
    tx_mr = compute_access_transactions(acc_mask_r, hw_profile)
    tx_mw = compute_access_transactions(acc_mask_w, hw_profile)
    assert (tx_mr["U_j"], tx_mr["X_j"], tx_mr["has_partial_sector"]) == (64, 128, True)
    assert (tx_mw["U_j"], tx_mw["X_j"], tx_mw["has_partial_sector"]) == (64, 64, False)

    # 4. Indirect unique lines: 16 unique lines -> 16 * 128B = 2048B read vs 16 * 64B = 1024B write
    acc_ind_r = MemoryAccess(
        access_id="ind_r",
        allocation_id="IR",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="indirect_gather",
        active_lanes_per_wave=64,
        is_indirect=True,
        gather_unique_lines_per_wave=16,
    )
    acc_ind_w = replace(
        acc_ind_r,
        access_id="ind_w",
        direction="write",
        lane_address_pattern="indirect_scatter",
    )
    assert compute_access_transactions(acc_ind_r, hw_profile)["X_j"] == 16 * 128
    assert compute_access_transactions(acc_ind_w, hw_profile)["X_j"] == 16 * 64

    # 5. Peak 208-CTA copy (1327.31 / 663.66 GB/s) and triad `3N / BW_agg == N / BW_useful`
    n_stream = 128 * 1024 * 1024
    grid_208 = _make_grid(threads=256, launched=208, task_shape=(208,))
    res_208 = evaluate_residency(
        grid_208,
        LiveValueEstimate(8, 8, 0, 0, 4, 4),
        hw_profile,
        compiled_resources={"vector_regs": 32, "scalar_regs": 24},
    )
    bw_c208_agg, _ = interpolate_stream_and_cache_bandwidth(2 * n_stream, 208, "copy", hw_profile, byte_basis="aggregate_rw")
    bw_c208_use, _ = interpolate_stream_and_cache_bandwidth(2 * n_stream, 208, "copy", hw_profile, byte_basis="useful_logical")
    assert math.isclose(bw_c208_agg, 1327.3113587, rel_tol=1e-9)
    assert math.isclose(bw_c208_use, 663.65567935, rel_tol=1e-9)

    tri_r0 = MemoryAccess("tr0", "A", "read", 4, 16, "contiguous", 64, unique_bytes=n_stream)
    tri_r1 = MemoryAccess("tr1", "B", "read", 4, 16, "contiguous", 64, unique_bytes=n_stream)
    tri_w0 = MemoryAccess("tw0", "C", "write", 4, 16, "contiguous", 64, unique_bytes=n_stream)
    est_triad = estimate_phase_memory_service((tri_r0, tri_r1, tri_w0), grid_208, res_208, hw_profile, ctx)
    bw_t208_agg, _ = interpolate_stream_and_cache_bandwidth(3 * n_stream, 208, "triad", hw_profile, byte_basis="aggregate_rw")
    bw_t208_use, _ = interpolate_stream_and_cache_bandwidth(3 * n_stream, 208, "triad", hw_profile, byte_basis="useful_logical")
    assert math.isclose(est_triad.time_ns, (3.0 * n_stream) / bw_t208_agg, rel_tol=1e-12)
    assert math.isclose(est_triad.time_ns, float(n_stream) / bw_t208_use, rel_tol=1e-12)

    # 6. Blind residency cliff propagation into `ServiceEstimate.alternatives` + serialization round-trip
    grid_cliff = GridPlan((3072, 1, 1), 128, (256, 12), productive_ctas=3072, cta_index_mapping="split_fastest")
    lv_cliff = LiveValueEstimate(32, 16, 4, 0, 8, 4, scalar_words=24)  # R_logical = 64 -> (14, 16) blocks/CU at T=128
    res_blind_cliff = evaluate_residency(grid_cliff, lv_cliff, hw_profile)
    assert res_blind_cliff.alternative_capacities == (14, 16)
    acc_p33 = MemoryAccess(
        "p33_rd",
        "M",
        "read",
        2,
        16,
        "strided",
        64,
        row_pitch_bytes=8192,
        cta_contiguous_span_bytes=128,
        unique_bytes=48 * 1024 * 1024,
        issued_bytes_per_cta=(48 * 1024 * 1024) // 3072,
        independent_load_groups=1,
    )
    est_with_alts = estimate_phase_memory_service((acc_p33,), grid_cliff, res_blind_cliff, hw_profile, ctx)
    from gpu_perf_sim.op_sim.plans import ServiceEstimate

    svc_alts = [a for a in est_with_alts.alternatives if isinstance(a, ServiceEstimate)]
    assert len(svc_alts) == 1
    assert ServiceEstimate.from_dict(est_with_alts.to_dict()) == est_with_alts


def test_all_154_partition_w_blind_plans_evaluate_cleanly_offline(hw_profile: HardwareProfile) -> None:
    """Smoke-verify `evaluate_residency` and `estimate_phase_memory_service` across all 154 blind ProgramPlans."""
    from gpu_perf_sim.op_sim.plans import ProgramPlan

    blind_manifest_path = (
        PROJECT_ROOT / "validation" / "regression" / "manifests" / "partition_w_blind_manifest.json"
    )
    if not blind_manifest_path.is_file():
        pytest.skip("partition_w_blind_manifest.json not present")

    blind = json.loads(blind_manifest_path.read_text(encoding="utf-8"))
    prog_count = 0
    phase_count = 0
    for case_entry in blind["cases"]:
        ctx = ExecutionContext.from_dict(case_entry["execution_context"])
        for cand_entry in case_entry["candidates"]:
            plan = ProgramPlan.from_dict(cand_entry["program_plan"])
            prog_count += 1
            for kp in plan.kernels:
                res = evaluate_residency(kp.grid, kp.live_values, hw_profile)
                assert res.capacity_blocks_per_cu >= 1
                assert 1 <= res.effective_blocks_per_cu <= res.capacity_blocks_per_cu
                for ph in kp.all_phases:
                    phase_count += 1
                    est = estimate_phase_memory_service(
                        ph.memory_accesses,
                        kp.grid,
                        res,
                        hw_profile,
                        ctx,
                        iterations=ph.iterations,
                        recomputation_multiplier=ph.recomputation_multiplier,
                    )
                    assert math.isfinite(est.time_ns) and est.time_ns >= 0.0
                    if ph.memory_accesses and ph.iterations > 0 and kp.grid.productive_ctas > 0:
                        assert est.time_ns > 0.0
    assert prog_count == 154
    assert phase_count >= 250


def test_repair2_nonnegative_mixed_rw_130_100_and_strict_p33_unclamped_physics(
    hw_profile: HardwareProfile,
) -> None:
    """Verify Gate #2 Repair 2 memory & residency requirements:
    1) R=130, W=100 produces strictly nonnegative directional bytes & valid timing,
    2) Covered P33 predictions are NEVER clamped against empirical P30 bandwidth,
    3) Out-of-bounds P33 queries never extrapolate 0.25x-8x (fall back cleanly to Path B/C),
    4) `rotate_all` never treats small cold tensors as warm L2, and `issued_byte_scope` has zero 0.8 guessing,
    5) `residency.py` flags `spill_risk=True` without silent clipping and falls back to `unknown` without magic quanta.
    """
    ctx_rot = ExecutionContext(context_id="ctx_rot", timing_mode="stream_amortized", cache_protocol="rotate_all")
    grid_1 = _make_grid(threads=64, launched=1, task_shape=(1,))
    lv_ok = LiveValueEstimate(8, 8, 0, 0, 4, 4, scalar_words=24)
    res_1 = evaluate_residency(grid_1, lv_ok, hw_profile, compiled_resources={"vector_regs": 32, "scalar_regs": 24})

    # 1. R=130, W=100 mixed Read + Write conservation (previously produced B_excess_write = -30 < 0!)
    mib = 1024 * 1024
    r_130 = 130 * mib
    w_100 = 100 * mib
    grid_208 = _make_grid(threads=256, launched=208, task_shape=(208,))
    res_208 = evaluate_residency(grid_208, lv_ok, hw_profile, compiled_resources={"vector_regs": 32, "scalar_regs": 24})

    acc_r130 = MemoryAccess(
        "rd_130",
        "SRC",
        "read",
        2,
        16,
        "contiguous",
        64,
        unique_bytes=r_130,
        issued_bytes_per_cta=0,
    )
    acc_w100 = MemoryAccess(
        "wr_100",
        "DST",
        "write",
        2,
        16,
        "contiguous",
        64,
        unique_bytes=w_100,
        issued_bytes_per_cta=0,
    )
    est_130_100 = estimate_phase_memory_service((acc_r130, acc_w100), grid_208, res_208, hw_profile, ctx_rot)
    rd_map = est_130_100.resource_demands
    assert rd_map["useful_read_bytes"] == float(r_130)
    assert rd_map["useful_write_bytes"] == float(w_100)
    assert rd_map["hbm_read_bytes"] == float(r_130)
    assert rd_map["hbm_write_bytes"] == float(w_100)
    assert rd_map["shared_read_bytes"] == 0.0 and rd_map["shared_write_bytes"] == 0.0

    # Check exact paired-copy (2 * min(R, W) = 200 MiB) + residual-read (max(0, R - W) = 30 MiB) timing!
    ws_comb = float(r_130 + w_100)
    bw_copy_agg, _ = interpolate_stream_and_cache_bandwidth(ws_comb, 208, "copy", hw_profile, byte_basis="aggregate_rw", allow_cache_gain=False)
    bw_read_agg, _ = interpolate_stream_and_cache_bandwidth(ws_comb, 208, "read", hw_profile, byte_basis="aggregate_rw", allow_cache_gain=False)
    expected_130_100_ns = (2.0 * float(w_100)) / bw_copy_agg + float(r_130 - w_100) / bw_read_agg
    assert math.isclose(est_130_100.time_ns, expected_130_100_ns, rel_tol=1e-9)

    # Also test exact literal byte counts R=130, W=100 on 1 CTA
    acc_r130_lit = MemoryAccess("r130_b", "A", "read", 2, 2, "contiguous", 1, issued_bytes_per_cta=130, issued_byte_scope="per_cta_per_phase", unique_bytes=130)
    acc_w100_lit = MemoryAccess("w100_b", "B", "write", 2, 2, "contiguous", 1, issued_bytes_per_cta=100, issued_byte_scope="per_cta_per_phase", unique_bytes=100)
    est_lit = estimate_phase_memory_service((acc_r130_lit, acc_w100_lit), grid_1, res_1, hw_profile, ctx_rot)
    assert est_lit.resource_demands["useful_read_bytes"] == 130.0
    assert est_lit.resource_demands["useful_write_bytes"] == 100.0
    assert est_lit.resource_demands["hbm_read_bytes"] >= 130.0
    assert est_lit.resource_demands["hbm_write_bytes"] >= 100.0
    assert all(v >= 0.0 for v in est_lit.resource_demands.values())
    assert est_lit.time_ns > 0.0

    # 2. Covered P33 prediction is NEVER clamped against P30 (M1-style occupancy sensitivity preserved!)
    raw_prof = hw_profile.to_dict()
    # Lower P30 read stream bandwidth below P33 (~1040 GB/s) to prove Path A NEVER hits a B / BW_30 floor!
    raw_prof["core"]["stream_bandwidth"]["value"]["read"] = 600.0
    for s_row in raw_prof["core"]["stream_bandwidth"]["value"]["curve"]["rows"]:
        if s_row["mode"] == "read":
            s_row["aggregate_rw_bandwidth"] = 600.0
            s_row["useful_payload_bandwidth"] = 600.0
    hw_low_p30 = HardwareProfile.from_dict(raw_prof)

    u_48m = 48 * mib
    acc_m1 = MemoryAccess(
        "m1_b_read",
        "B",
        "read",
        2,
        16,
        "strided",
        64,
        row_pitch_bytes=8192,
        cta_contiguous_span_bytes=512,
        unique_bytes=u_48m,
        issued_bytes_per_cta=u_48m // 1536,
        issued_byte_scope="per_cta_per_phase",
        independent_load_groups=2,
    )
    g_occ8 = GridPlan((1536, 1, 1), 128, (192, 8), productive_ctas=1536, cta_index_mapping="split_fastest", residency_limit=8)
    g_occ10 = GridPlan((1536, 1, 1), 128, (192, 8), productive_ctas=1536, cta_index_mapping="split_fastest", residency_limit=10)
    r_occ8 = evaluate_residency(g_occ8, lv_ok, hw_low_p30, compiled_resources={"vector_regs": 48, "scalar_regs": 24})
    r_occ10 = evaluate_residency(g_occ10, lv_ok, hw_low_p30, compiled_resources={"vector_regs": 48, "scalar_regs": 24})
    est_occ8 = estimate_phase_memory_service((acc_m1,), g_occ8, r_occ8, hw_low_p30, ctx_rot, iterations=32)
    est_occ10 = estimate_phase_memory_service((acc_m1,), g_occ10, r_occ10, hw_low_p30, ctx_rot, iterations=32)

    p30_floor_ns = float(u_48m) / 600.0
    assert est_occ8.resource_demands["selected_paths"] == float(PATH_A_BIT)
    assert est_occ10.resource_demands["selected_paths"] == float(PATH_A_BIT)
    assert est_occ8.time_ns < p30_floor_ns
    assert est_occ10.time_ns < p30_floor_ns
    assert est_occ8.time_ns != est_occ10.time_ns

    # 3. Out-of-bounds P33 queries (near-boundary W, Q, B_span, S_row, WS) do NOT extrapolate 0.25x-8x!
    base_p33_q = dict(hw_profile.core["memory_concurrency_curve"].value["curve"]["rows"][0])
    for axis_key, bad_val in (
        ("useful_bytes", 120 * mib),      # > 96 MiB max (formerly extrapolated up to 8x!)
        ("useful_bytes", 4 * mib),        # < 6 MiB min (formerly extrapolated down to 0.25x!)
        ("active_waves_device", 4096),    # > 3328 max (formerly extrapolated up to 1.5x!)
        ("active_waves_device", 512),     # < 768 min (formerly extrapolated down to 0.25x!)
        ("load_groups_q", 12),            # > 8 max
        ("cta_span_bytes", 2048),         # > 1024 max
        ("row_pitch_bytes", 1024),        # < 2048 min
        ("row_pitch_bytes", 65536),       # > 32896 max
    ):
        q_bad = dict(base_p33_q)
        q_bad[axis_key] = bad_val
        bw_bad, st_bad, _ = predict_p33_locality_bandwidth(q_bad, hw_profile)
        assert bw_bad == 0.0 and st_bad == "out_of_coverage", f"Expected out_of_coverage for {axis_key}={bad_val}"

    # Verify phase estimator cleanly falls back to Path B when useful_bytes exceeds P33 range (128 MiB > 96 MiB)
    u_128m = 128 * mib
    acc_oob_p33 = replace(acc_m1, unique_bytes=u_128m, allocated_bytes=u_128m, issued_bytes_per_cta=u_128m // 1536)
    est_fallback_b = estimate_phase_memory_service((acc_oob_p33,), g_occ8, r_occ8, hw_profile, ctx_rot, iterations=32)
    assert est_fallback_b.resource_demands["selected_paths"] == float(PATH_B_BIT)

    # 4. `rotate_all` keeps small tensors cold in HBM, and `issued_byte_scope` has zero 0.8 guessing
    small_bytes = 256 * 1024  # 256 KiB << 8 MiB L2 midpoint
    acc_small_iter = MemoryAccess(
        "small_cold",
        "X",
        "read",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=small_bytes,
        issued_bytes_per_cta=small_bytes // 64,
        issued_byte_scope="per_cta_per_iteration",
    )
    acc_small_phase = replace(acc_small_iter, issued_byte_scope="per_cta_per_phase")
    g_64 = _make_grid(threads=64, launched=64, task_shape=(64,))
    r_64 = evaluate_residency(g_64, lv_ok, hw_profile, compiled_resources={"vector_regs": 32, "scalar_regs": 24})
    est_iter_4 = estimate_phase_memory_service((acc_small_iter,), g_64, r_64, hw_profile, ctx_rot, iterations=4)
    est_phase_4 = estimate_phase_memory_service((acc_small_phase,), g_64, r_64, hw_profile, ctx_rot, iterations=4)
    assert est_iter_4.resource_demands["useful_read_bytes"] == float(small_bytes * 4)
    assert est_phase_4.resource_demands["useful_read_bytes"] == float(small_bytes)
    # Under `rotate_all`, even 256 KiB single-pass read must cross HBM (`hbm_read_bytes == small_bytes`), NOT 0!
    assert est_phase_4.resource_demands["hbm_read_bytes"] == float(small_bytes)

    # 5. Residency spill_risk detection without silent clipping + Tier-1 unknown status without hardcoded quanta
    lv_spill = LiveValueEstimate(200, 48, 16, 8, 8, 4, scalar_words=24)  # R_logical = 284 > 256
    exp_v_sp, _, _ = estimate_live_register_realization(lv_spill, hw_profile)
    assert exp_v_sp >= 284  # Not clipped to 256!
    res_spill = evaluate_residency(grid_1, lv_spill, hw_profile)
    assert res_spill.spill_risk is True
    assert res_spill.capacity_blocks_per_cu == 0

    raw_no_topo_no_rf = hw_profile.to_dict()
    raw_no_topo_no_rf["refinements"]["residency_topology"] = None
    raw_no_topo_no_rf["core"]["residency_frontier"]["support"] = "unsupported"
    raw_no_topo_no_rf["core"]["residency_frontier"]["value"] = None
    raw_no_topo_no_rf["core"]["resource_realization"]["support"] = "unsupported"
    raw_no_topo_no_rf["core"]["resource_realization"]["value"] = None
    hw_empty_res = HardwareProfile.from_dict(raw_no_topo_no_rf)
    res_unknown = evaluate_residency(grid_1, lv_ok, hw_empty_res)
    assert res_unknown.evidence_status == "unknown"


def test_gate25_residency_partial_diagnostic_observation_evidence_status(
    hw_profile: HardwareProfile,
) -> None:
    """Verify Gate #2.5 residency diagnostic evidence honesty:
    - Omitting `scalar_regs` (`None`) on a profile with a scalar register pool returns `evidence_status == 'inferred'` (NEVER `'measured'`),
    - Omitting `shared_bytes` on a profile with a shared-memory pool returns `evidence_status == 'inferred'`,
    - Supplying all hardware-relevant pools (`vector_regs` + `scalar_regs` + `shared_bytes`) returns `evidence_status == 'measured'`.
    """
    grid_t64 = _make_grid(threads=64)
    lv = LiveValueEstimate(16, 8, 0, 0, 4, 4, scalar_words=24, shared_static_bytes=0, shared_dynamic_bytes=0)

    # 1. Partial diagnostic observation (`scalar_regs` omitted or None) -> `"inferred"`, NOT `"measured"`
    res_vec_only = evaluate_residency(
        grid_t64,
        lv,
        hw_profile,
        compiled_resources={"vector_regs": 64, "shared_bytes": 0},
    )
    assert res_vec_only.scalar_regs_used is None
    assert res_vec_only.evidence_status == "inferred"
    assert any("unobserved/censored" in n for n in res_vec_only.notes)

    res_scalar_none = evaluate_residency(
        grid_t64,
        lv,
        hw_profile,
        compiled_resources={"vector_regs": 38, "scalar_regs": None, "shared_bytes": 0},
    )
    assert res_scalar_none.evidence_status == "inferred"

    # 2. Partial diagnostic observation (`shared_bytes` omitted) -> `"inferred"`, NOT `"measured"`
    res_no_smem = evaluate_residency(
        grid_t64,
        lv,
        hw_profile,
        compiled_resources={"vector_regs": 38, "scalar_regs": 32},
    )
    assert res_no_smem.evidence_status == "inferred"

    # 3. Complete diagnostic observation (`vector_regs` + `scalar_regs` + `shared_bytes`) -> `"measured"`
    res_complete = evaluate_residency(
        grid_t64,
        lv,
        hw_profile,
        compiled_resources={"vector_regs": 38, "scalar_regs": 32, "shared_bytes": 0},
    )
    assert res_complete.evidence_status == "measured"

    # 4. Tier-1 fallback (`residency_topology=None`) on exact archived cliff coordinate:
    # partial (`scalar_regs=None`) -> `"inferred"`, complete (`vector_regs` + `scalar_regs` + `shared_bytes`) -> `"measured"`
    hw_tier1 = replace(
        hw_profile,
        refinements=replace(hw_profile.refinements, residency_topology=None),
    )
    res_t1_partial = evaluate_residency(
        grid_t64,
        lv,
        hw_tier1,
        compiled_resources={"vector_regs": 38, "scalar_regs": None, "shared_bytes": 0},
    )
    assert res_t1_partial.evidence_status == "inferred"

    res_t1_complete = evaluate_residency(
        grid_t64,
        lv,
        hw_tier1,
        compiled_resources={"vector_regs": 38, "scalar_regs": 32, "static_shared_bytes": 0, "dynamic_shared_bytes": 0},
    )
    assert res_t1_complete.evidence_status == "measured"


def test_gate25_all_352_p31_positive_stride_affine_anchors_replay_exact(
    hw_profile: HardwareProfile,
) -> None:
    """Gate #2.5 Test 1: Replay ALL 352 unique positive-stride affine P31 anchors and assert 352/352 exact 'measured'."""
    ev_p31 = hw_profile.core["access_response"]
    val = ev_p31.value
    rows = val.rows if hasattr(val, "rows") else (val["rows"] if "rows" in val else val["curve"]["rows"])
    pos_aff_rows = [r for r in rows if str(r.get("pattern")) == "affine" and int(r["stride_elements"]) >= 1]
    assert len(pos_aff_rows) == 352

    seen_keys = set()
    for r in pos_aff_rows:
        ws_mode = str(r["working_set_mode"])
        op = str(r["op"])
        eb = int(r["element_bytes"])
        lanes = int(r["active_lanes"])
        stride = int(r["stride_elements"])
        delta = int(r["delta_bytes"])
        expected_eta = float(r["relative_to_coalesced"])

        key = (ws_mode, op, eb, lanes, stride, delta)
        assert key not in seen_keys, f"Duplicate P31 key {key}"
        seen_keys.add(key)

        acc = MemoryAccess(
            access_id="p31_anchor_replay",
            allocation_id="A",
            direction="write" if op == "write" else "read",
            element_bytes=eb,
            vector_bytes_per_lane=eb,
            lane_address_pattern="strided" if stride > 1 else "contiguous",
            active_lanes_per_wave=lanes,
            row_pitch_bytes=stride * eb,
            cta_contiguous_span_bytes=eb,
            unique_bytes=64 * 1024 if ws_mode == "warm" else 64 * 1024 * 1024,
        )
        proto = "warm_cache" if ws_mode == "warm" else "rotate_all"
        eta, status, _ = interpolate_p31_efficiency(
            acc,
            hw_profile,
            working_set_mode=ws_mode,
            cache_protocol=proto,
            alignment_offset_bytes=delta,
        )
        assert status == "measured", f"Expected 'measured' on P31 anchor {key}, got {status!r}"
        assert math.isclose(eta, expected_eta, rel_tol=1e-9, abs_tol=1e-12), (
            f"P31 anchor mismatch on {key}: got {eta} vs expected {expected_eta}"
        )

    assert len(seen_keys) == 352

    # Out-of-joint-regime query (active_lanes=16 < 64 AND stride=32 > max joint stride 8) -> out_of_coverage
    acc_ooj = MemoryAccess(
        access_id="p31_ooj",
        allocation_id="A",
        direction="write",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="strided",
        active_lanes_per_wave=16,
        row_pitch_bytes=32 * 4,
        cta_contiguous_span_bytes=4,
        unique_bytes=64 * 1024 * 1024,
    )
    eta_ooj, st_ooj, _ = interpolate_p31_efficiency(acc_ooj, hw_profile, working_set_mode="rotating")
    assert eta_ooj == 0.0 and st_ooj == "out_of_coverage"


def test_gate25_rope_indexed_base_plus_contiguous_lane_local_geometry(
    hw_profile: HardwareProfile,
) -> None:
    """Gate #2.5 Test 2: Indexed base + contiguous lane-local offsets produce 128B (2x64B sectors) & 524,288B output."""
    t_r, h_r, d_r = 512, 8, 64
    total_elems = t_r * h_r * d_r  # 262,144 BF16 elements = 524,288 B
    bt = 256
    prod_ctas = 256
    trips = total_elems // (prod_ctas * bt)  # 4 iterations

    acc_rope_scatter = MemoryAccess(
        access_id="scatter_KV_cache",
        allocation_id="KV_cache",
        direction="write",
        element_bytes=2,
        vector_bytes_per_lane=2,
        lane_address_pattern="indirect_scatter",
        active_lanes_per_wave=64,
        row_pitch_bytes=2048 * 2,
        cta_contiguous_span_bytes=d_r * 2,
        wave_stride_bytes=256 * 2,
        unique_bytes=total_elems * 2,
        allocated_bytes=t_r * 2048 * 2,
        issued_bytes_per_cta=bt * 2,
        issued_byte_scope="per_cta_per_iteration",
        access_role="payload",
        is_indirect=True,
        gather_unique_lines_per_wave=1,
        allocation_ownership="output",
        address_dependency_kind="indexed_lookup",
        lane_local_pattern="contiguous",
    )
    tx = compute_access_transactions(acc_rope_scatter, hw_profile)
    assert tx["U_j"] == 128
    assert tx["unique_requested_bytes"] == 128
    assert tx["sector_bytes"] == 64
    assert tx["N_sectors"] == 2
    assert tx["X_j"] == 128
    assert math.isclose(tx["amplification_ratio"], 1.0, rel_tol=1e-12)
    assert tx["has_partial_sector"] is False

    grid = GridPlan((prod_ctas, 1, 1), bt, (t_r, h_r, d_r), productive_ctas=prod_ctas, cta_index_mapping="linear")
    res = evaluate_residency(
        grid,
        LiveValueEstimate(2, 6, 0, 0, 8, 4, scalar_words=16),
        hw_profile,
        compiled_resources={"vector_regs": 32, "scalar_regs": 24, "shared_bytes": 0},
    )
    ctx = ExecutionContext("ctx_rope", timing_mode="stream_amortized", cache_protocol="rotate_all")
    est = estimate_phase_memory_service((acc_rope_scatter,), grid, res, hw_profile, ctx, iterations=trips)
    assert est.resource_demands["useful_write_bytes"] == 524_288.0
    assert est.resource_demands["transaction_write_bytes"] == 524_288.0
    assert est.resource_demands["hbm_write_bytes"] == 524_288.0


def test_gate25_indexed_lookup_vs_pointer_chase_no_false_serialization(
    hw_profile: HardwareProfile,
) -> None:
    """Gate #2.5 Test 3: Identical volume/geometry with recomputation_multiplier=515 separates pointer_chase >> indexed_lookup."""
    rows, bag_len, vocab_rows, cols = 512, 16, 4096, 256
    split_k = 4
    prod_ctas = rows * split_k  # 2048 CTAs
    bt = 64
    table_bytes = vocab_rows * cols * 2  # 2,097,152 B

    grid = GridPlan(
        (prod_ctas, 1, 1),
        bt,
        (rows, split_k),
        productive_ctas=prod_ctas,
        cta_index_mapping="split_fastest",
    )
    res = evaluate_residency(
        grid,
        LiveValueEstimate(4, 4, 0, 4, 10, 6, scalar_words=24),
        hw_profile,
        compiled_resources={"vector_regs": 40, "scalar_regs": 24, "shared_bytes": 0},
    )
    ctx = ExecutionContext("ctx_wg", timing_mode="stream_amortized", cache_protocol="rotate_all")

    acc_indexed = MemoryAccess(
        access_id="gather_indexed",
        allocation_id="Table",
        direction="read",
        element_bytes=2,
        vector_bytes_per_lane=2,
        lane_address_pattern="indirect_gather",
        active_lanes_per_wave=64,
        row_pitch_bytes=cols * 2,
        cta_contiguous_span_bytes=64 * 2,
        unique_bytes=table_bytes,
        allocated_bytes=table_bytes,
        issued_bytes_per_cta=64 * bag_len * 2,
        issued_byte_scope="per_cta_per_iteration",
        is_indirect=True,
        allocation_ownership="input",
        address_dependency_kind="indexed_lookup",
    )
    acc_chase = replace(
        acc_indexed,
        access_id="gather_ptr_chase",
        address_dependency_kind="pointer_chase",
    )

    est_indexed = estimate_phase_memory_service(
        (acc_indexed,), grid, res, hw_profile, ctx, iterations=1, recomputation_multiplier=515
    )
    est_chase = estimate_phase_memory_service(
        (acc_chase,), grid, res, hw_profile, ctx, iterations=1, recomputation_multiplier=515
    )

    dep_indexed_ns = est_indexed.resource_demands["dependency_latency_ns"]
    dep_chase_ns = est_chase.resource_demands["dependency_latency_ns"]
    iter_dep_indexed = compute_access_dependency_map(est_indexed)["gather_indexed"]
    iter_dep_chase = compute_access_dependency_map(est_chase)["gather_ptr_chase"]

    assert est_indexed.resource_demands["path_d_count"] == 0.0
    assert est_chase.resource_demands["path_d_count"] == 1.0
    assert 0.0 < dep_indexed_ns < 1_500.0  # Single lookup hop (~300-600 ns), NEVER 22 ms!
    assert dep_chase_ns > 100.0 * dep_indexed_ns
    assert iter_dep_chase > 100.0 * iter_dep_indexed


def test_gate25_within_launch_broadcast_reuse_under_rotate_all_and_canonical_protocols(
    hw_profile: HardwareProfile,
) -> None:
    """Gate #2.5 Tests 4 & 6: Within-launch broadcast reuse under rotate_all + canonical cache protocol equivalence."""
    # Test 6: Canonical cache protocol equivalence
    for warm_proto in ("warm_single", "warm_cache", "warm", "l2_resident"):
        assert _infer_working_set_mode(147_456, hw_profile, cache_protocol=warm_proto) == "warm"
    for cold_proto in ("rotate_all", "cold_ring", "cold", "cold_uncached"):
        assert _infer_working_set_mode(147_456, hw_profile, cache_protocol=cold_proto) == "rotating"

    grid = _make_grid(threads=256, launched=512, task_shape=(512,))
    res = evaluate_residency(
        grid,
        LiveValueEstimate(8, 16, 0, 0, 8, 4, scalar_words=20),
        hw_profile,
        compiled_resources={"vector_regs": 40, "scalar_regs": 24, "shared_bytes": 0},
    )

    small_distinct = 147_456  # 144 KiB <= L2
    issued_total = 256 * small_distinct  # 37,748,736 B (~37.75 MB)
    per_cta_issued = issued_total // 512  # 73,728 B per CTA

    acc_reused = MemoryAccess(
        access_id="read_Scale_Shift_Gate",
        allocation_id="Scale",
        direction="read",
        element_bytes=2,
        vector_bytes_per_lane=16,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        row_pitch_bytes=3072,
        cta_contiguous_span_bytes=3072,
        unique_bytes=small_distinct,
        allocated_bytes=small_distinct,
        issued_bytes_per_cta=per_cta_issued,
        issued_byte_scope="per_cta_per_phase",
        broadcast_factor=256.0,
        allocation_ownership="input",
    )
    acc_streaming_large = replace(
        acc_reused,
        access_id="read_Large_NoReuse",
        unique_bytes=issued_total,
        allocated_bytes=issued_total,
        broadcast_factor=1.0,
    )

    ctx_rot = ExecutionContext("ctx_rot", timing_mode="stream_amortized", cache_protocol="rotate_all")
    ctx_warm_single = ExecutionContext("ctx_ws", timing_mode="stream_amortized", cache_protocol="warm_single")
    ctx_warm_cache = ExecutionContext("ctx_wc", timing_mode="stream_amortized", cache_protocol="warm_cache")

    est_ws = estimate_phase_memory_service((acc_reused,), grid, res, hw_profile, ctx_warm_single)
    est_wc = estimate_phase_memory_service((acc_reused,), grid, res, hw_profile, ctx_warm_cache)
    assert math.isclose(est_ws.time_ns, est_wc.time_ns, rel_tol=1e-12)
    assert est_ws.resource_demands["hbm_read_bytes"] == 0.0

    # Test 4: Under cold `rotate_all`, 147,456 B distinct tensor charges 147,456 B to cold HBM and 37,601,280 B to L2!
    est_rot_reused = estimate_phase_memory_service((acc_reused,), grid, res, hw_profile, ctx_rot)
    est_rot_large = estimate_phase_memory_service((acc_streaming_large,), grid, res, hw_profile, ctx_rot)

    assert est_rot_reused.resource_demands["useful_read_bytes"] == float(issued_total)
    assert est_rot_reused.resource_demands["hbm_read_bytes"] == float(small_distinct)
    assert est_rot_reused.resource_demands["l2_hit_read_bytes"] == float(issued_total - small_distinct)

    assert est_rot_large.resource_demands["useful_read_bytes"] == float(issued_total)
    assert est_rot_large.resource_demands["hbm_read_bytes"] == float(issued_total)
    assert est_rot_large.resource_demands["l2_hit_read_bytes"] == 0.0
    assert est_rot_reused.time_ns < 0.65 * est_rot_large.time_ns


def test_gate25_cohort_subdivision_invariance_and_p33_tile_scope(
    hw_profile: HardwareProfile,
) -> None:
    """Gate #2.5 Test 5: Uniform 75.5 MB streaming phase is invariant across N equal full cohorts, while tail cohorts change rate."""
    from gpu_perf_sim.op_sim.compute import estimate_phase_compute_service
    from gpu_perf_sim.op_sim.plans import LoopPhase
    from gpu_perf_sim.op_sim.scheduler import schedule_loop_phase

    cu_count = hw_profile.compute_unit_count or 104
    b_per_cu = 4
    cohort_cap = cu_count * b_per_cu  # 416 CTAs per full cohort
    n_cohorts = 3
    total_ctas = n_cohorts * cohort_cap  # 1248 CTAs across 3 identical full cohorts

    # 75.5 MB total (50.33 MB read + 25.17 MB write = 75,497,472 B)
    per_cta_r = 40_330  # * 1248 = 50,331,840 B
    per_cta_w = 20_165  # * 1248 = 25,165,920 B
    tot_r = per_cta_r * total_ctas
    tot_w = per_cta_w * total_ctas

    grid_3c = GridPlan(
        (total_ctas, 1, 1),
        256,
        (total_ctas,),
        productive_ctas=total_ctas,
        cta_index_mapping="linear",
        residency_limit=b_per_cu,
    )
    lv = LiveValueEstimate(8, 16, 0, 0, 8, 4, scalar_words=20)
    res = evaluate_residency(
        grid_3c,
        lv,
        hw_profile,
        compiled_resources={"vector_regs": 48, "scalar_regs": 24, "shared_bytes": 0},
    )
    assert res.effective_blocks_per_cu == b_per_cu
    ctx = ExecutionContext("ctx_subdiv", timing_mode="stream_amortized", cache_protocol="rotate_all")

    acc_r = MemoryAccess(
        access_id="stream_r",
        allocation_id="X",
        direction="read",
        element_bytes=2,
        vector_bytes_per_lane=16,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        row_pitch_bytes=4096,
        cta_contiguous_span_bytes=4096,
        unique_bytes=tot_r // 2,
        allocated_bytes=tot_r,
        issued_bytes_per_cta=per_cta_r,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="input",
    )
    acc_w = MemoryAccess(
        access_id="stream_w",
        allocation_id="Y",
        direction="write",
        element_bytes=2,
        vector_bytes_per_lane=16,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        row_pitch_bytes=4096,
        cta_contiguous_span_bytes=4096,
        unique_bytes=tot_w,
        allocated_bytes=tot_w,
        issued_bytes_per_cta=per_cta_w,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="output",
    )

    est_full = estimate_phase_memory_service((acc_r, acc_w), grid_3c, res, hw_profile, ctx, iterations=1)
    cohort_fn = make_cohort_memory_estimator((acc_r, acc_w), grid_3c, res, hw_profile, ctx, iterations=1)

    sum_cohort_ns = 0.0
    sum_hbm_r = 0.0
    sum_hbm_w = 0.0
    for c_idx in range(n_cohorts):
        c_grid = replace(grid_3c, productive_ctas=cohort_cap)
        c_est = cohort_fn(c_grid, b_per_cu, cohort_start_cta=c_idx * cohort_cap)
        sum_cohort_ns += c_est.time_ns
        sum_hbm_r += c_est.resource_demands["hbm_read_bytes"]
        sum_hbm_w += c_est.resource_demands["hbm_write_bytes"]

    assert math.isclose(sum_cohort_ns, est_full.time_ns, rel_tol=1e-6)
    assert math.isclose(sum_hbm_r, est_full.resource_demands["hbm_read_bytes"], rel_tol=1e-9)
    assert math.isclose(sum_hbm_w, est_full.resource_demands["hbm_write_bytes"], rel_tol=1e-9)

    # Also verify via `schedule_loop_phase` with vs without `cohort_memory_estimator`
    ph = LoopPhase("stream_75m", iterations=1, instructions=(), memory_accesses=(acc_r, acc_w))
    comp_est = estimate_phase_compute_service(ph, grid_3c, b_per_cu, hw_profile)
    sched_with_cohort = schedule_loop_phase(
        ph, comp_est, est_full, grid_3c, b_per_cu, hw_profile, cohort_memory_estimator=cohort_fn
    )
    sched_unsub = schedule_loop_phase(
        ph, comp_est, est_full, grid_3c, b_per_cu, hw_profile, cohort_memory_estimator=None
    )
    assert sched_with_cohort["cohorts"] == 3
    assert math.isclose(sched_with_cohort["memory_resource_ns"], est_full.time_ns, rel_tol=1e-6)
    assert math.isclose(sched_with_cohort["time_ns"], sched_unsub["time_ns"], rel_tol=1e-6)

    # Genuine tail cohort with only 16 active CTAs (< 104 CUs) achieves lower chip BW (higher ns/CTA) than a full 416-CTA cohort
    c_full_est = cohort_fn(replace(grid_3c, productive_ctas=cohort_cap), b_per_cu, cohort_start_cta=0)
    c_tail_est = cohort_fn(replace(grid_3c, productive_ctas=16), 1, cohort_start_cta=2 * cohort_cap)
    ns_per_cta_full = c_full_est.time_ns / float(cohort_cap)
    ns_per_cta_tail = c_tail_est.time_ns / 16.0
    assert ns_per_cta_tail > ns_per_cta_full * 1.5

    # Verify P33 `derive_locality_descriptors` honors `issued_byte_scope == "per_cta_per_iteration"`
    acc_iter_scope = MemoryAccess(
        access_id="iter_tile",
        allocation_id="M",
        direction="read",
        element_bytes=2,
        vector_bytes_per_lane=16,
        lane_address_pattern="strided",
        active_lanes_per_wave=64,
        row_pitch_bytes=4096,
        cta_contiguous_span_bytes=512,
        unique_bytes=0,
        issued_bytes_per_cta=2048,
        issued_byte_scope="per_cta_per_iteration",
    )
    desc_1 = derive_locality_descriptors(acc_iter_scope, grid_3c, res, hw_profile, iterations=1)
    desc_8 = derive_locality_descriptors(acc_iter_scope, grid_3c, res, hw_profile, iterations=8)
    assert desc_1["tile_bytes"] == 2048
    assert desc_8["tile_bytes"] == 2048 * 8
    assert math.isclose(desc_8["WS"], 8.0 * desc_1["WS"], rel_tol=1e-12)




