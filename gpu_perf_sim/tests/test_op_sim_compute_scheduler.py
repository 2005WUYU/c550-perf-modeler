"""Offline CPU-only unit tests for Phase 2 Micro-Wave 2B-1 (`op_sim/compute.py` & `op_sim/scheduler.py`)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest

from gpu_perf_sim.op_sim.compute import (
    combine_coissue_ns,
    cycles_to_ns,
    estimate_phase_compute_service,
    lookup_barrier_ns,
    lookup_instruction_service,
    lookup_shuffle_ns,
    lookup_staged_transfer_mode,
    timer_frequency_ghz,
)
from gpu_perf_sim.op_sim.plans import (
    DependencyEdge,
    GridPlan,
    InstructionGroup,
    KernelPlan,
    LiveValueEstimate,
    LoopPhase,
    MemoryAccess,
    ProgramPlan,
    ServiceEstimate,
)
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.scheduler import (
    DAGNode,
    estimate_kernel_launch_and_dispatch_ns,
    evaluate_repeated_dag,
    schedule_loop_phase,
    schedule_program_plan,
)
from gpu_perf_sim.op_sim.specs import ExecutionContext


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_V1_1_PATH = PROJECT_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_1.json"
BLIND_MANIFEST_PATH = (
    PROJECT_ROOT / "validation" / "regression" / "manifests" / "partition_w_blind_manifest.json"
)
SCORER_KEY_PATH = (
    PROJECT_ROOT / "validation" / "regression" / "manifests" / "partition_w_scorer_key.json"
)


@pytest.fixture(scope="module")
def hw_profile() -> HardwareProfile:
    assert PROFILE_V1_1_PATH.is_file(), f"Missing HardwareProfile v1.1 at {PROFILE_V1_1_PATH}"
    return HardwareProfile.from_json(PROFILE_V1_1_PATH.read_text(encoding="utf-8"))


def _zero_mem_est() -> ServiceEstimate:
    return ServiceEstimate(
        time_ns=0.0,
        byte_basis="none",
        timing_scope="net_service",
        includes_launch=False,
        includes_transaction_loss=False,
        includes_concurrency_loss=False,
        includes_compute_overlap=False,
        resource_demands={},
        evidence_ids=("test.mem.zero",),
        coverage_status="covered",
    )


def test_extended_vendor_token_hygiene_in_compute_and_scheduler() -> None:
    extended_forbidden = (
        "C550",
        "C600",
        "H100",
        "MI300",
        "bsm_direct",
        "async_bsm_128b",
        "xcore1000",
    )
    for rel_mod in ("src/gpu_perf_sim/op_sim/compute.py", "src/gpu_perf_sim/op_sim/scheduler.py"):
        mod_path = PROJECT_ROOT / rel_mod
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_mod)
        low_src = src.lower()
        for tok in extended_forbidden:
            assert tok.lower() not in low_src, f"Forbidden token {tok!r} found in {rel_mod}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for tok in extended_forbidden:
                    assert tok.lower() not in node.value.lower()


def test_timebase_prefers_calibrated_timer_over_nominal_clock(hw_profile: HardwareProfile) -> None:
    freq_ghz = timer_frequency_ghz(hw_profile)
    # Calibrated clock64 event frequency is ~1.371371 GHz (NOT nominal 1.600 GHz!)
    assert math.isclose(freq_ghz, 1.37137117678902, rel_tol=1e-6)
    assert freq_ghz < 1.50

    tanh_ns = cycles_to_ns(88.50006104, hw_profile)
    assert math.isclose(tanh_ns, 64.534, rel_tol=1e-3)


def test_instruction_service_unit_semantics_atomic_bundle_and_unsupported_fp8(
    hw_profile: HardwareProfile,
) -> None:
    wave_w = float(hw_profile.wave_width or 64)

    # 1. P20 FP32 FMA: 1 SIMT wave step (64 lane-FMAs) == 128 mathematical FLOPs (no 2x FMA confusion!)
    g_fma_step = InstructionGroup("fma_step", "fp32_fma", count_per_wave=10.0, unit_kind="lane_step", dtype="fp32")
    g_fma_math = InstructionGroup(
        "fma_math",
        "fp32_fma",
        count_per_wave=10.0 * wave_w * 2.0,
        unit_kind="math_op",
        dtype="fp32",
    )
    svc_step = lookup_instruction_service(g_fma_step, hw_profile)
    svc_math = lookup_instruction_service(g_fma_math, hw_profile)

    assert svc_step["supported"] and svc_math["supported"]
    assert math.isclose(svc_step["rate_per_cycle_per_cu"], 65.69319788, rel_tol=1e-6)
    assert math.isclose(svc_math["rate_per_cycle_per_cu"], 131.38639575, rel_tol=1e-6)
    assert math.isclose(
        svc_math["rate_per_cycle_per_cu"] / svc_step["rate_per_cycle_per_cu"],
        2.0,
        rel_tol=1e-5,
    )
    assert math.isclose(
        svc_step["wave_service_ns_per_cu"],
        svc_math["wave_service_ns_per_cu"],
        rel_tol=1e-6,
    )
    assert math.isclose(svc_step["latency_ns"], 2.82552092, rel_tol=1e-6)

    # 2. P20 packed FP16x2 FMA: 1 packed step == 4 math ops/lane (no 4x confusion!)
    g_f16_step = InstructionGroup("f16_step", "fp16x2_fma", count_per_wave=4.0, unit_kind="lane_step", dtype="fp16")
    g_f16_math = InstructionGroup(
        "f16_math",
        "fp16x2_fma",
        count_per_wave=4.0 * wave_w * 4.0,
        unit_kind="math_op",
        dtype="fp16",
    )
    s16_step = lookup_instruction_service(g_f16_step, hw_profile)
    s16_math = lookup_instruction_service(g_f16_math, hw_profile)
    assert math.isclose(s16_math["rate_per_cycle_per_cu"] / s16_step["rate_per_cycle_per_cu"], 4.0, rel_tol=1e-5)
    assert math.isclose(s16_step["wave_service_ns_per_cu"], s16_math["wave_service_ns_per_cu"], rel_tol=1e-6)

    # 3. P21 BF16 16x16x16 MMA: 1 matrix_wave_inst == 8192 matrix_math_op
    g_mma_inst = InstructionGroup(
        "mma_inst",
        "16x16x16_bf16",
        count_per_wave=16.0,
        unit_kind="matrix_wave_inst",
        dtype="bf16",
        dependency_depth=8,
    )
    g_mma_math = InstructionGroup(
        "mma_math",
        "16x16x16_bf16",
        count_per_wave=16.0 * 8192.0,
        unit_kind="matrix_math_op",
        dtype="bf16",
        dependency_depth=8,
    )
    sm_inst = lookup_instruction_service(g_mma_inst, hw_profile)
    sm_math = lookup_instruction_service(g_mma_math, hw_profile)
    assert sm_inst["supported"] and sm_math["supported"]
    assert math.isclose(sm_inst["rate_per_cycle_per_cu"], 0.253652, rel_tol=1e-5)
    assert math.isclose(sm_math["rate_per_cycle_per_cu"], 2077.91719068, rel_tol=1e-5)
    assert math.isclose(sm_inst["wave_service_ns_per_cu"], sm_math["wave_service_ns_per_cu"], rel_tol=1e-5)
    assert math.isclose(sm_inst["latency_ns"], 10.93142715, rel_tol=1e-6)
    assert math.isclose(sm_inst["serial_chain_ns"], 8.0 * 10.93142715, rel_tol=1e-6)

    # 4. Calibrated composite bundle `sfu_tanh` (64.53 ns, 2.91 lane-calls/cyc/CU, atomic!)
    g_tanh = InstructionGroup(
        "gelu_tanh",
        "sfu_tanh",
        count_per_wave=8.0,
        unit_kind="bundle_call",
        dtype="fp32",
        dependency_depth=8,
    )
    stanh = lookup_instruction_service(g_tanh, hw_profile)
    assert stanh["supported"] is True
    assert stanh["is_atomic_bundle"] is True
    assert math.isclose(stanh["latency_ns"], 64.53129645, rel_tol=1e-6)
    assert math.isclose(stanh["rate_per_cycle_per_cu"], 2.91000634, rel_tol=1e-6)
    assert math.isclose(stanh["serial_chain_ns"], 8.0 * 64.53129645, rel_tol=1e-6)

    # Verify phase with `sfu_tanh` alone charges ONLY the calibrated bundle (no extra VFMA/exp)
    grid_1 = GridPlan((104, 1, 1), 64, (104,), productive_ctas=104)
    ph_tanh = LoopPhase("tanh_only", 1, (g_tanh,), ())
    est_tanh = estimate_phase_compute_service(ph_tanh, grid_1, active_blocks_per_cu=1, hw=hw_profile)
    assert math.isclose(est_tanh.time_ns, stanh["wave_service_ns_per_cu"], rel_tol=1e-9)

    # 5. P11 `wave_op` shuffle lookup
    g_shfl = InstructionGroup("wave_shfl", "shuffle", count_per_wave=6.0, unit_kind="wave_op", dependency_depth=6)
    sshfl = lookup_instruction_service(g_shfl, hw_profile)
    assert sshfl["supported"] is True
    assert math.isclose(sshfl["rate_per_cycle_per_cu"], 0.16651894, rel_tol=1e-5)
    assert math.isclose(sshfl["latency_ns"], 37.91663407, rel_tol=1e-6)

    # 6. Cleanly flags `fp8_mma` as unsupported rather than returning 0 as supported or crashing
    for fp8_grp in (
        InstructionGroup("fp8_direct", "fp8_mma", 16.0, "matrix_wave_inst", "fp8_e4m3"),
        InstructionGroup("fp8_generic", "mma", 16.0, "matrix_wave_inst", "fp8"),
    ):
        sfp8 = lookup_instruction_service(fp8_grp, hw_profile)
        assert sfp8["supported"] is False
        assert sfp8["support"] == "unsupported"
        assert sfp8["coverage_status"] == "unsupported"
        assert sfp8["wave_service_ns_per_cu"] is None
        assert sfp8["reason"] and "unsupported" in sfp8["reason"].lower()

        ph_fp8 = LoopPhase("fp8_phase", 4, (fp8_grp,), ())
        c_fp8 = estimate_phase_compute_service(ph_fp8, grid_1, active_blocks_per_cu=1, hw=hw_profile)
        assert c_fp8.coverage_status == "unsupported"
        sched_fp8 = schedule_loop_phase(ph_fp8, c_fp8, _zero_mem_est(), grid_1, 1, hw_profile)
        assert sched_fp8["coverage_status"] == "unsupported"

    # 7. Exact canonical co-issue family isolation ("f16" NEVER matches "bf16"!) and zero unsafe SIMT fallbacks
    s_mma_f16 = lookup_instruction_service(
        InstructionGroup("mma_f16", "16x16x16_f16", 8.0, "matrix_wave_inst", "fp16"),
        hw_profile,
    )
    s_cvt_f16 = lookup_instruction_service(
        InstructionGroup("cvt_f16", "cvt", 8.0, "lane_step", "fp16"),
        hw_profile,
    )
    assert s_mma_f16["supported"] is True and s_mma_f16["coissue_family"] == "MMA_fp16"
    assert s_cvt_f16["supported"] is True and s_cvt_f16["coissue_family"] == "CVT_fp16_f32"

    for unsup_grp in (
        InstructionGroup("bad_fp64_fma", "fma", 8.0, "lane_step", "fp64"),
        InstructionGroup("bad_int64_alu", "alu", 8.0, "lane_step", "int64"),
        InstructionGroup("bad_int16_add", "add", 8.0, "lane_step", "int16"),
        InstructionGroup("bad_int8_mul", "mul", 8.0, "lane_step", "int8"),
        InstructionGroup("bad_fp8_cvt", "cvt", 8.0, "lane_step", "fp8"),
        InstructionGroup("bad_sfu_sin", "sfu_sin", 4.0, "lane_step", "fp32"),
        InstructionGroup("bad_sfu_rcp", "sfu_rcp", 4.0, "lane_step", "fp32"),
        InstructionGroup("bad_div", "div", 4.0, "lane_step", "fp32"),
    ):
        s_u = lookup_instruction_service(unsup_grp, hw_profile)
        assert s_u["supported"] is False
        assert s_u["coverage_status"] == "unsupported"
        c_u = estimate_phase_compute_service(LoopPhase("u_ph", 1, (unsup_grp,), ()), grid_1, 1, hw_profile)
        assert c_u.coverage_status == "unsupported"


def test_coissue_preserves_chi_above_one_and_avoids_multi_family_double_penalties(
    hw_profile: HardwareProfile,
) -> None:
    # 1. Empirical profile `VFMA_fp32 + SFU_exp2` has chi ~ 1.134..1.142 > 1.0!
    t_ab_ns, eids = combine_coissue_ns({"VFMA_fp32": 10_000.0, "SFU_exp2": 10_000.0}, hw_profile)
    assert t_ab_ns > 21_300.0, f"Expected chi > 1.13 super-additive interference (>21.3 us), got {t_ab_ns} ns"
    assert math.isclose(t_ab_ns, 21_340.2, rel_tol=3e-3)
    assert "p21.coissue.VFMA_fp32_plus_SFU_exp2" in eids

    # Exact 1.14 synthetic check on cloned profile -> 10 us + 10 us == 21.4 us verbatim
    raw_prof = hw_profile.to_dict()
    for r_rec in raw_prof["core"]["coissue_envelope"]["value"]["pairs"]["VFMA_fp32+SFU_exp2"]["ratios"].values():
        r_rec["chi_AB"] = 1.14
    hw_chi_114 = HardwareProfile.from_dict(raw_prof)
    t_exact_214, _ = combine_coissue_ns({"VFMA_fp32": 10_000.0, "SFU_exp2": 10_000.0}, hw_chi_114)
    assert math.isclose(t_exact_214, 21_400.0, rel_tol=1e-12)

    # 2. Dict-order invariance and asymmetric ratio interpolation (`MMA_bf16 + VFMA_fp32`)
    # At 4:1 (MMA=40 us, VFMA=10 us), chi ~ 0.0005; at 1:4 (MMA=10 us, VFMA=40 us), chi ~ 0.287
    t_mma_dom_1, _ = combine_coissue_ns({"MMA_bf16": 40_000.0, "VFMA_fp32": 10_000.0}, hw_profile)
    t_mma_dom_2, _ = combine_coissue_ns({"VFMA_fp32": 10_000.0, "MMA_bf16": 40_000.0}, hw_profile)
    assert math.isclose(t_mma_dom_1, t_mma_dom_2, rel_tol=1e-12)
    assert 40_000.0 <= t_mma_dom_1 < 40_100.0

    t_vfma_dom, _ = combine_coissue_ns({"MMA_bf16": 10_000.0, "VFMA_fp32": 40_000.0}, hw_profile)
    assert math.isclose(t_vfma_dom, 40_000.0 + 0.287 * 10_000.0, rel_tol=1e-2)

    # 3. >= 3 families: pairs strongest-coupled (VFMA + SFU) first without summing C(4,2)=6 penalties
    four_fams = {
        "MMA_bf16": 20_000.0,
        "VFMA_fp32": 10_000.0,
        "SFU_exp2": 10_000.0,
        "CVT_bf16_f32": 10_000.0,
    }
    t_4fam, eids_4 = combine_coissue_ns(four_fams, hw_profile)
    assert t_4fam >= max(four_fams.values())
    # Must NOT sum every pairwise penalty repeatedly; stays strictly below sum of all solo times
    assert t_4fam < sum(four_fams.values())
    assert len(eids_4) >= 2

    # 4. Unmeasured co-issue pairs NEVER assume chi=0 (free overlap); conservatively serialize (chi=1.0)
    t_unmeas, eids_unmeas = combine_coissue_ns({"VFMA_fp32": 10_000.0, "INT32_alu": 5_000.0}, hw_profile)
    assert math.isclose(t_unmeas, 15_000.0, rel_tol=1e-12)
    assert "unmeasured_coissue_conservative_serial" in eids_unmeas

    t_f16_unmeas, eids_f16 = combine_coissue_ns({"MMA_fp16": 12_000.0, "CVT_fp16_f32": 4_000.0}, hw_profile)
    assert math.isclose(t_f16_unmeas, 16_000.0, rel_tol=1e-12)
    assert "unmeasured_coissue_conservative_serial" in eids_f16


def test_barrier_shuffle_and_capability_staged_transfer_lookups(hw_profile: HardwareProfile) -> None:
    b1, b_eids = lookup_barrier_ns(1, hw_profile)
    b4, _ = lookup_barrier_ns(4, hw_profile)
    b6, _ = lookup_barrier_ns(6, hw_profile)
    b8, _ = lookup_barrier_ns(8, hw_profile)
    b16, _ = lookup_barrier_ns(16, hw_profile)
    assert "p11.sync.barrier" in b_eids
    assert math.isclose(b1, 9.13280044, rel_tol=1e-6)
    assert math.isclose(b4, 12.41600029, rel_tol=1e-6)
    assert math.isclose(b6, 0.5 * (b4 + b8), rel_tol=1e-6)
    assert b1 < b4 < b8 < b16

    # Dependent shuffle chain latency `count * L_shfl` NEVER divided by resident waves!
    s_w1, s_eids = lookup_shuffle_ns(64, count=6, dependent=True, active_waves_per_cu=1, hw=hw_profile)
    s_w4, _ = lookup_shuffle_ns(64, count=6, dependent=True, active_waves_per_cu=4, hw=hw_profile)
    s_w8, _ = lookup_shuffle_ns(64, count=6, dependent=True, active_waves_per_cu=8, hw=hw_profile)
    s_w16, _ = lookup_shuffle_ns(64, count=6, dependent=True, active_waves_per_cu=16, hw=hw_profile)
    assert "p11.sync.shuffle" in s_eids
    expected_serial_6 = 6.0 * 37.91663407
    assert math.isclose(s_w1, expected_serial_6, rel_tol=1e-6)
    assert math.isclose(s_w4, expected_serial_6, rel_tol=1e-6)
    assert math.isclose(s_w8, expected_serial_6, rel_tol=1e-6)
    # At 16 concurrent waves on 1 CU, shared shuffle throughput saturates and exceeds single-chain latency
    assert s_w16 > s_w8

    # Separate shuffle_instruction_count (144) from shuffle_dependency_depth (3) in LoopPhase & compute.py!
    grid_shfl = GridPlan((104, 1, 1), 256, (104,), productive_ctas=104)
    ph_shfl_144_3 = LoopPhase(
        "vfma_epilogue_shfl",
        iterations=1,
        instructions=(),
        memory_accesses=(),
        barriers_per_iter=2,
        barrier_waves=4,
        shuffle_instruction_count=144,
        shuffle_dependency_depth=3,
        shuffle_width=8,
    )
    ph_shfl_3_3 = LoopPhase(
        "legacy_shfl_3",
        iterations=1,
        instructions=(),
        memory_accesses=(),
        barriers_per_iter=2,
        barrier_waves=4,
        shuffle_instruction_count=3,
        shuffle_dependency_depth=3,
        shuffle_width=8,
    )
    est_144_3 = estimate_phase_compute_service(ph_shfl_144_3, grid_shfl, active_blocks_per_cu=1, hw=hw_profile)
    est_3_3 = estimate_phase_compute_service(ph_shfl_3_3, grid_shfl, active_blocks_per_cu=1, hw=hw_profile)
    # Serial shuffle latency is strictly D_shfl * L_shfl (identical for depth=3 regardless of 144 vs 3 count!)
    assert math.isclose(
        est_144_3.resource_demands["shuffle_serial_iter_ns"],
        3.0 * 38.1111753,
        rel_tol=1e-6,
    )
    assert math.isclose(
        est_144_3.resource_demands["shuffle_serial_iter_ns"],
        est_3_3.resource_demands["shuffle_serial_iter_ns"],
        rel_tol=1e-12,
    )
    # Shuffle throughput demand scales 48x (144 / 3 == 48.0)!
    assert math.isclose(
        est_144_3.resource_demands["shuffle_resource_cta_iter_ns"]
        / est_3_3.resource_demands["shuffle_resource_cta_iter_ns"],
        48.0,
        rel_tol=1e-9,
    )

    # Capability-driven staged transfer lookup (async vs sync, exact, interpolated & extrapolated depths)
    async_d4 = lookup_staged_transfer_mode("global", "shared", depth=4, hw=hw_profile, prefer_async=True)
    sync_d4 = lookup_staged_transfer_mode("global", "shared", depth=4, hw=hw_profile, prefer_async=False)
    async_d6 = lookup_staged_transfer_mode("global", "shared", depth=6, hw=hw_profile, prefer_async=True)
    async_d12 = lookup_staged_transfer_mode("global", "shared", depth=12, hw=hw_profile, prefer_async=True)
    assert async_d4 is not None and sync_d4 is not None and async_d6 is not None and async_d12 is not None
    assert async_d4["is_async"] is True and async_d4["bypasses_vector_registers"] is True
    assert async_d4["coverage_status"] == "covered"
    assert sync_d4["is_async"] is False and sync_d4["bypasses_vector_registers"] is False
    assert sync_d4["coverage_status"] == "covered"
    assert math.isclose(async_d4["chi_stage"], 0.04985324, rel_tol=1e-5)
    assert math.isclose(sync_d4["chi_stage"], 0.49707606, rel_tol=1e-5)
    assert async_d6["depth_interpolated"] is True and async_d6["coverage_status"] == "interpolated"
    assert async_d4["chi_stage"] < async_d6["chi_stage"] < 0.082
    assert async_d12["depth_extrapolated"] is True and async_d12["coverage_status"] == "extrapolated"
    assert lookup_staged_transfer_mode("global", "shared", depth=4, hw=hw_profile, required_alignment_bytes=4) is None
    assert lookup_staged_transfer_mode("shared", "register_nonexistent", depth=2, hw=hw_profile) is None


def test_loop_phase_never_divides_cta_barrier_recurrence_by_waves_and_ranks_gqa_splits(
    hw_profile: HardwareProfile,
) -> None:
    # 1. Verify increasing intra-CTA waves (64 -> 256 -> 512 threads) NEVER divides CTA-barrier recurrence
    def _build_gqa_fold_phase(iters: int, waves_cta: int, include_parallel_v_edge: bool = True) -> LoopPhase:
        edges = [
            DependencyEdge("stage_K", "qk_mma", iter_distance=0, kind="barrier"),
            DependencyEdge("qk_mma", "online_softmax_exp", iter_distance=0, kind="data"),
            DependencyEdge("online_softmax_exp", "online_rescale_fma", iter_distance=0, kind="reduction"),
            DependencyEdge("online_rescale_fma", "pv_mma", iter_distance=0, kind="data"),
            DependencyEdge("pv_mma", "online_rescale_fma", iter_distance=1, kind="data"),
        ]
        if include_parallel_v_edge:
            # V-load overlaps online_softmax_exp + online_rescale_fma before joining at pv_mma
            edges.append(DependencyEdge("stage_V", "pv_mma", iter_distance=0, kind="barrier"))
        else:
            # Forced serialized V-load before softmax
            edges.append(DependencyEdge("stage_V", "online_softmax_exp", iter_distance=0, kind="barrier"))

        return LoopPhase(
            phase_id="gqa_online_fold",
            iterations=iters,
            instructions=(
                InstructionGroup("qk_mma", "mma", 16.0, "matrix_wave_inst", "bf16", 8, waves_cta),
                InstructionGroup("online_softmax_exp", "sfu_exp", 9.0, "lane_step", "fp32", 9, waves_cta),
                InstructionGroup("online_rescale_fma", "fma", 48.0, "lane_step", "fp32", 4, waves_cta),
                InstructionGroup("pv_mma", "mma", 16.0, "matrix_wave_inst", "bf16", 2, waves_cta),
            ),
            memory_accesses=(
                MemoryAccess(
                    access_id="stage_K",
                    allocation_id="K",
                    direction="staged_global_to_shared",
                    element_bytes=2,
                    vector_bytes_per_lane=16,
                    lane_address_pattern="swizzled",
                    active_lanes_per_wave=64,
                    unique_bytes=64 * 1024 * 1024,
                    issued_bytes_per_cta=8192,
                    buffer_id="smem_kv",
                ),
                MemoryAccess(
                    access_id="stage_V",
                    allocation_id="V",
                    direction="staged_global_to_shared",
                    element_bytes=2,
                    vector_bytes_per_lane=16,
                    lane_address_pattern="swizzled",
                    active_lanes_per_wave=64,
                    unique_bytes=64 * 1024 * 1024,
                    issued_bytes_per_cta=8192,
                    buffer_id="smem_kv",
                ),
            ),
            edges=tuple(edges),
            barriers_per_iter=4,
            barrier_waves=waves_cta,
            shuffles_per_iter=4,
            shuffle_width=64,
            staging_mode="async_global_to_shared",
            staging_depth=1,
        )

    grid_1w = GridPlan((64, 1, 1), 64, (64,), productive_ctas=64)
    grid_4w = GridPlan((64, 1, 1), 256, (64,), productive_ctas=64)
    grid_8w = GridPlan((64, 1, 1), 512, (64,), productive_ctas=64)

    ph_1w = _build_gqa_fold_phase(96, waves_cta=1)
    ph_4w = _build_gqa_fold_phase(96, waves_cta=4)
    ph_8w = _build_gqa_fold_phase(96, waves_cta=8)

    s_1w = schedule_loop_phase(
        ph_1w,
        estimate_phase_compute_service(ph_1w, grid_1w, 2, hw_profile),
        _zero_mem_est(),
        grid_1w,
        2,
        hw_profile,
    )
    s_4w = schedule_loop_phase(
        ph_4w,
        estimate_phase_compute_service(ph_4w, grid_4w, 2, hw_profile),
        _zero_mem_est(),
        grid_4w,
        2,
        hw_profile,
    )
    s_8w = schedule_loop_phase(
        ph_8w,
        estimate_phase_compute_service(ph_8w, grid_8w, 2, hw_profile),
        _zero_mem_est(),
        grid_8w,
        2,
        hw_profile,
    )

    assert s_4w["sync_scope"] == "cta_barrier"
    assert s_4w["resident_context_ceiling_per_cu"] == 2  # NEVER 2 * 4 = 8!
    assert s_4w["independent_contexts_per_cu"] == 1  # 64 CTAs across 104 CUs -> max 1 CTA on any CU!
    # Adding intra-CTA waves must NEVER shrink CTA-barrier recurrence latency
    assert s_8w["time_ns"] >= s_4w["time_ns"] >= s_1w["time_ns"]

    # 2. Verify DependencyEdge overlap: parallel `stage_V -> pv_mma` overlaps softmax vs serialized V->softmax
    ph_serial_v = _build_gqa_fold_phase(96, waves_cta=4, include_parallel_v_edge=False)
    s_serial_v = schedule_loop_phase(
        ph_serial_v,
        estimate_phase_compute_service(ph_serial_v, grid_4w, 2, hw_profile),
        _zero_mem_est(),
        grid_4w,
        2,
        hw_profile,
    )
    assert s_4w["ii_recurrence_ns"] < s_serial_v["ii_recurrence_ns"]

    # 3. GQA Split-1 (64 CTAs, 96 iters) vs Split-2 (128, 48) vs Split-4 (256, 24) vs Split-8 (1024 launched / 512 productive, 12 iters)
    def _eval_gqa_split(launched: int, productive: int, iters: int, waves_cta: int = 2, mem_ns: float = 0.0) -> dict:
        g = GridPlan(
            (launched, 1, 1),
            waves_cta * 64,
            (productive,),
            productive_ctas=productive,
            cta_index_mapping="split_fastest",
        )
        ph = _build_gqa_fold_phase(iters, waves_cta=waves_cta)
        c_est = estimate_phase_compute_service(ph, g, active_blocks_per_cu=2, hw=hw_profile)
        m_est = ServiceEstimate(
            time_ns=mem_ns,
            byte_basis="useful_logical" if mem_ns > 0.0 else "none",
            timing_scope="net_service",
            includes_launch=False,
            includes_transaction_loss=True,
            includes_concurrency_loss=True,
            includes_compute_overlap=False,
            resource_demands={},
            evidence_ids=("test.kv_traffic",),
            coverage_status="covered",
        )
        return schedule_loop_phase(ph, c_est, m_est, g, active_blocks_per_cu=2, hw=hw_profile)

    # Recurrence-dominated regime (waves_cta=2 -> 2 * cta_iter_resource_ns < ii_recurrence_ns):
    # reproduces exact Round-B Section 5.6 sequential tile rounds 96 : 48 : 48 : 36!
    gqa_s1 = _eval_gqa_split(64, 64, 96, waves_cta=2, mem_ns=0.0)
    gqa_s2 = _eval_gqa_split(128, 128, 48, waves_cta=2, mem_ns=0.0)
    gqa_s4 = _eval_gqa_split(256, 256, 24, waves_cta=2, mem_ns=0.0)
    gqa_s8 = _eval_gqa_split(1024, 512, 12, waves_cta=2, mem_ns=0.0)

    assert gqa_s1["active_cus"] == 64 and gqa_s1["cohorts"] == 1
    assert gqa_s2["active_cus"] == 104 and gqa_s2["cohorts"] == 1
    assert gqa_s4["active_cus"] == 104 and gqa_s4["cohorts"] == 2
    assert gqa_s8["active_cus"] == 104 and gqa_s8["cohorts"] == 3
    assert [c["ctas"] for c in gqa_s8["cohort_details"]] == [208, 208, 96]

    assert math.isclose(gqa_s1["time_ns"] / gqa_s2["time_ns"], 96.0 / 48.0, rel_tol=1e-9)
    assert math.isclose(gqa_s2["time_ns"], gqa_s4["time_ns"], rel_tol=1e-9)
    assert math.isclose(gqa_s1["time_ns"] / gqa_s8["time_ns"], 96.0 / 36.0, rel_tol=1e-9)
    assert gqa_s1["time_ns"] > 2.5 * gqa_s8["time_ns"]

    # At waves_cta=4, conservative chi=1.0 on unmeasured MMA_bf16+SFU_exp2 causes 2-CTA/CU cohorts
    # to reflect CU pipeline saturation while Split-8 still strongly beats Split-1 & Split-2.
    gqa4_s1 = _eval_gqa_split(64, 64, 96, waves_cta=4, mem_ns=0.0)
    gqa4_s2 = _eval_gqa_split(128, 128, 48, waves_cta=4, mem_ns=0.0)
    gqa4_s8 = _eval_gqa_split(1024, 512, 12, waves_cta=4, mem_ns=0.0)
    assert gqa4_s1["time_ns"] > gqa4_s2["time_ns"] > gqa4_s8["time_ns"]


def test_predicated_waves_and_recomputation_multiplier_preservation(hw_profile: HardwareProfile) -> None:
    # Weighted Gather + LN style: cand0 (512 CTAs, 256 threads, active_predicate_fraction=0.25 -> 1/4 waves active, 4 barriers)
    # vs cand1 (128 CTAs, 256 threads, active_predicate_fraction=1.0 -> 4/4 waves active, 0 barriers)
    grid_cand0 = GridPlan((512, 1, 1), 256, (512,), productive_ctas=512, active_predicate_fraction=0.25)
    grid_cand1 = GridPlan((128, 1, 1), 256, (512,), productive_ctas=128, active_predicate_fraction=1.0)

    # Omit explicit InstructionGroup.active_waves_per_cta to verify GridPlan.active_predicate_fraction inference (1 vs 4 waves)
    ph_cand0 = LoopPhase(
        "wg_1wave_4barriers",
        iterations=1,
        instructions=(InstructionGroup("bag_fma", "fma", 36.0, "lane_step", "fp32", 8),),
        memory_accesses=(),
        barriers_per_iter=4,
        barrier_waves=4,
        shuffles_per_iter=12,
        shuffle_width=64,
    )
    ph_cand1 = LoopPhase(
        "wg_4waves_0barriers",
        iterations=1,
        instructions=(InstructionGroup("bag_fma", "fma", 36.0, "lane_step", "fp32", 8),),
        memory_accesses=(),
        barriers_per_iter=0,
        shuffles_per_iter=6,
        shuffle_width=64,
    )

    c0 = estimate_phase_compute_service(ph_cand0, grid_cand0, active_blocks_per_cu=8, hw=hw_profile)
    c1 = estimate_phase_compute_service(ph_cand1, grid_cand1, active_blocks_per_cu=8, hw=hw_profile)
    assert math.isclose(c0.resource_demands["active_waves_per_cta"], 1.0)
    assert math.isclose(c1.resource_demands["active_waves_per_cta"], 4.0)

    s0 = schedule_loop_phase(ph_cand0, c0, _zero_mem_est(), grid_cand0, 8, hw_profile)
    s1 = schedule_loop_phase(ph_cand1, c1, _zero_mem_est(), grid_cand1, 8, hw_profile)
    assert s0["active_predicate_fraction"] == 0.25
    assert s1["active_predicate_fraction"] == 1.0
    assert s0["time_ns"] > s1["time_ns"]

    # Pathological nested recomputation (`recomputation_multiplier = 515`) scales work & latency 515x
    ph_recomp = LoopPhase(
        "wg_recomp_515",
        iterations=2,
        instructions=(InstructionGroup("split_body", "fma", 64.0, "lane_step", "fp32", 32, 1),),
        memory_accesses=(),
        barriers_per_iter=2,
        barrier_waves=2,
        shuffles_per_iter=24,
        shuffle_width=64,
        recomputation_multiplier=515,
    )
    ph_no_recomp = LoopPhase(
        "wg_recomp_1",
        iterations=2,
        instructions=(InstructionGroup("split_body", "fma", 64.0, "lane_step", "fp32", 32, 1),),
        memory_accesses=(),
        barriers_per_iter=2,
        barrier_waves=2,
        shuffles_per_iter=24,
        shuffle_width=64,
        recomputation_multiplier=1,
    )
    grid_split = GridPlan((8192, 1, 1), 128, (512, 16), productive_ctas=8192, active_predicate_fraction=0.125)
    c_515 = estimate_phase_compute_service(ph_recomp, grid_split, 8, hw_profile)
    c_1 = estimate_phase_compute_service(ph_no_recomp, grid_split, 8, hw_profile)
    assert math.isclose(
        c_515.resource_demands["coissued_inst_cta_iter_ns"] / c_1.resource_demands["coissued_inst_cta_iter_ns"],
        515.0,
        rel_tol=1e-9,
    )


def test_anti_double_counting_launch_equation_and_multikernel_program_scheduling(
    hw_profile: HardwareProfile,
) -> None:
    # 1. Small grid empty body: stream vs standalone_event never sums 3.2 + D_grid + 10.496 together!
    g_small = GridPlan((1, 1, 1), 256, (1,), productive_ctas=1)
    t_stream_0, addon_stream_0, eids_l = estimate_kernel_launch_and_dispatch_ns(
        g_small,
        net_body_ns=0.0,
        timing_mode="stream_amortized",
        hw=hw_profile,
        body_includes_launch=False,
    )
    t_iso_stream_0, addon_iso_0, _ = estimate_kernel_launch_and_dispatch_ns(
        g_small,
        net_body_ns=0.0,
        timing_mode="standalone_event",
        hw=hw_profile,
        body_includes_launch=False,
    )
    assert "p01.dispatch.launch_floor" in eids_l
    assert "p01.dispatch.grid_curve" in eids_l
    assert addon_stream_0 == 0.0
    # D_grid(1, 256) = 3.328 us, a_stream = 3.200 us -> T_stream = 3.328 us
    assert math.isclose(t_stream_0, 3_327.99996, rel_tol=1e-5)
    # addon_iso = 10.496 - 3.200 = 7.296 us -> T_total_isolated = 3.328 + 7.296 = 10.624 us (NEVER ~17.0 us!)
    assert math.isclose(addon_iso_0, 10_495.99983 - 3_199.99992, rel_tol=1e-6)
    assert (t_iso_stream_0 + addon_iso_0) < 11_000.0

    # 2. Grid dispatch MUST use `launched_ctas` (e.g. 16384 launched vs 64 productive!), NOT `productive_ctas`!
    g_16k_launched = GridPlan((16384, 1, 1), 256, (64,), productive_ctas=64)
    g_64_launched = GridPlan((64, 1, 1), 256, (64,), productive_ctas=64)
    t_16k, _, _ = estimate_kernel_launch_and_dispatch_ns(g_16k_launched, 1_000.0, "stream_amortized", hw_profile)
    t_64, _, _ = estimate_kernel_launch_and_dispatch_ns(g_64_launched, 1_000.0, "stream_amortized", hw_profile)
    # D_grid(16384, 256) = 53.100 us >> D_grid(64, 256) ~ 3.27 us
    assert math.isclose(t_16k, 53_100.00107, rel_tol=1e-5)
    assert t_16k > 10.0 * t_64

    # 3. `body_includes_launch=True` does NOT re-add `a_stream_ns`
    t_inc, _, _ = estimate_kernel_launch_and_dispatch_ns(
        g_small,
        net_body_ns=40_000.0,
        timing_mode="stream_amortized",
        hw=hw_profile,
        body_includes_launch=True,
    )
    t_exc, _, _ = estimate_kernel_launch_and_dispatch_ns(
        g_small,
        net_body_ns=40_000.0,
        timing_mode="stream_amortized",
        hw=hw_profile,
        body_includes_launch=False,
    )
    assert math.isclose(t_inc, 40_000.0, rel_tol=1e-9)
    assert math.isclose(t_exc - t_inc, 3_199.99992, rel_tol=1e-6)

    # 4. Multi-kernel ProgramPlan charges stream launch per kernel & standalone boundary ONCE per program!
    lv = LiveValueEstimate(8, 8, 4, 2, 8, 4)
    k0 = KernelPlan("k_main", "main", GridPlan((1024, 1, 1), 256, (512,), productive_ctas=512), lv)
    k1 = KernelPlan("k_combine", "combine", GridPlan((128, 1, 1), 128, (128,), productive_ctas=128), lv)
    prog = ProgramPlan("prog_2k", "op_attn", "split_kv", (k0, k1))

    est_inputs = [
        {"net_body_ns": 50_000.0, "active_blocks_per_cu": 2},
        {"net_body_ns": 15_000.0, "active_blocks_per_cu": 8},
    ]
    ctx_stream = ExecutionContext("ctx_s", timing_mode="stream_amortized")
    ctx_iso = ExecutionContext("ctx_i", timing_mode="standalone_event")

    res_stream = schedule_program_plan(prog, est_inputs, hw_profile, ctx_stream)
    res_iso = schedule_program_plan(prog, est_inputs, hw_profile, ctx_iso)

    a_stream = 3_199.99992
    a_iso_addon = 10_495.99983 - a_stream

    assert res_stream["kernel_launches"] == 2
    assert math.isclose(res_stream["device_body_ns"], 65_000.0, rel_tol=1e-9)
    assert math.isclose(res_stream["total_time_ns"], 65_000.0 + 2.0 * a_stream, rel_tol=1e-6)
    assert math.isclose(
        res_stream["device_body_us"] + res_stream["boundary_overhead_us"],
        res_stream["total_time_us"],
        rel_tol=1e-9,
    )

    # Standalone addon charged ONCE (1 * a_iso_addon), NOT 2 * a_iso_addon!
    assert math.isclose(res_iso["total_time_ns"] - res_stream["total_time_ns"], a_iso_addon, rel_tol=1e-6)
    assert math.isclose(res_iso["standalone_boundary_addon_ns"], a_iso_addon, rel_tol=1e-6)
    assert math.isclose(
        res_iso["device_body_us"] + res_iso["boundary_overhead_us"],
        res_iso["total_time_us"],
        rel_tol=1e-9,
    )


def test_reusable_dag_cycle_mean_and_full_partition_w_corpus_smoke(hw_profile: HardwareProfile) -> None:
    # 1. Reusable `evaluate_repeated_dag` handles multi-iteration loop-carried cycle `d = 2`
    nodes = (
        DAGNode("compute_chunk", "compute", 120.0, 120.0, serial_stream_group="simt_pc"),
        DAGNode("collective_ar", "collective", 300.0, 300.0, serial_stream_group=None),
    )
    edges = (
        DependencyEdge("compute_chunk", "collective_ar", iter_distance=0, kind="data"),
        DependencyEdge("collective_ar", "compute_chunk", iter_distance=2, kind="data"),
    )
    dag_res = evaluate_repeated_dag(nodes, edges, sync_serial_ns=0.0)
    # Cycle has total weight (120 + 300) = 420 ns across distance d = 2 -> cycle mean = 210 ns (AND ii_recurrence_ns = 210 ns!)
    assert math.isclose(dag_res["explicit_cycle_mean_ns"], 210.0, rel_tol=1e-4)
    assert math.isclose(dag_res["ii_recurrence_ns"], 210.0, rel_tol=1e-4)
    assert math.isclose(dag_res["first_iter_ns"], 420.0, rel_tol=1e-6)

    # 2. Smoke-test all 154 sanitized Partition W ProgramPlans offline & verify imported GQA split-1 vs split-8
    assert BLIND_MANIFEST_PATH.is_file() and SCORER_KEY_PATH.is_file()
    blind = json.loads(BLIND_MANIFEST_PATH.read_text(encoding="utf-8"))
    scorer = json.loads(SCORER_KEY_PATH.read_text(encoding="utf-8"))

    scheduled_count = 0
    gqa_times_by_cand: dict[str, float] = {}

    for case_entry in blind["cases"]:
        ctx = ExecutionContext.from_dict(case_entry["execution_context"])
        for cand_entry in case_entry["candidates"]:
            plan = ProgramPlan.from_dict(cand_entry["program_plan"])
            k_inputs = [{"active_blocks_per_cu": 2} for _ in plan.kernels]
            out = schedule_program_plan(plan, k_inputs, hw_profile, ctx)
            assert math.isfinite(out["total_time_us"]) and out["total_time_us"] > 0.0
            assert out["coverage_status"] in {"covered", "interpolated"}
            scheduled_count += 1

            if case_entry["case_id"] == "w4_gqa_8to1_kv3072_bf16":
                cname = scorer["programs"][cand_entry["opaque_id"]]["cand_name"]
                gqa_times_by_cand[cname] = out["kernels"][0]["net_body_us"]

    assert scheduled_count == 154
    gqa_split1_body = next(v for k, v in gqa_times_by_cand.items() if "cand0" in k)
    gqa_split2_body = next(v for k, v in gqa_times_by_cand.items() if "cand1" in k)
    gqa_split8_body = next(v for k, v in gqa_times_by_cand.items() if "cand3" in k)
    assert gqa_split1_body > gqa_split2_body > gqa_split8_body
    assert gqa_split1_body > 1.75 * gqa_split8_body


def test_repair2_scheduler_buffer_id_independent_ii_no_unstaged_p40_and_cohort_hook(
    hw_profile: HardwareProfile,
) -> None:
    """Verify Gate #2 Repair 2 scheduler requirements:
    1) Zero 4-barrier + 2-staged-loads attention heuristic: buffer aliasing comes strictly from `buffer_id` / `buffer_reuse`,
    2) Ordinary unstaged phases (`staging_mode=None`) never apply P40 `chi_stage`,
    3) Independent `d=0` iterations are NOT forced into `ii_recurrence_ns`,
    4) `access_dependency_ns` from `memory.py` wires cleanly without double-counting + `cohort_memory_estimator` re-evaluates tail cohorts.
    """
    from gpu_perf_sim.op_sim.memory import (
        estimate_phase_memory_service,
        interpolate_loaded_latency_ns,
        make_cohort_memory_estimator,
    )
    from gpu_perf_sim.op_sim.residency import evaluate_residency

    # 1. Explicit `buffer_id` vs 4-barrier magic test:
    # Two staged loads into DISTINCT buffers (`buf_a`, `buf_b`) with `barriers_per_iter=4` must NOT serialize!
    # Two staged loads into MATCHING buffer (`buf_shared`) EVEN WITH `barriers_per_iter=2` MUST serialize reuse!
    grid_single = GridPlan((64, 1, 1), 256, (64,), productive_ctas=64)

    def _make_two_stage_phase(buf_a: str, buf_b: str, barriers: int) -> LoopPhase:
        return LoopPhase(
            phase_id=f"two_stage_{buf_a}_{buf_b}_b{barriers}",
            iterations=16,
            instructions=(
                InstructionGroup("mma_0", "mma", 8.0, "matrix_wave_inst", "bf16", 4, 4),
                InstructionGroup("mma_1", "mma", 8.0, "matrix_wave_inst", "bf16", 4, 4),
            ),
            memory_accesses=(
                MemoryAccess("ld_0", "A", "staged_global_to_shared", 2, 16, "swizzled", 64, unique_bytes=64 * 1024 * 1024, issued_bytes_per_cta=4096, buffer_id=buf_a),
                MemoryAccess("ld_1", "B", "staged_global_to_shared", 2, 16, "swizzled", 64, unique_bytes=64 * 1024 * 1024, issued_bytes_per_cta=4096, buffer_id=buf_b),
            ),
            edges=(
                DependencyEdge("ld_0", "mma_0", iter_distance=0, kind="barrier"),
                DependencyEdge("ld_1", "mma_1", iter_distance=0, kind="barrier"),
            ),
            barriers_per_iter=barriers,
            barrier_waves=4,
            staging_mode="async_global_to_shared",
            staging_depth=1,
        )

    ph_distinct_b4 = _make_two_stage_phase("buf_a", "buf_b", barriers=4)
    ph_aliased_b4 = _make_two_stage_phase("buf_shared", "buf_shared", barriers=4)
    ph_distinct_b2 = _make_two_stage_phase("buf_a", "buf_b", barriers=2)
    ph_aliased_b2 = _make_two_stage_phase("buf_shared", "buf_shared", barriers=2)

    s_dist_b4 = schedule_loop_phase(ph_distinct_b4, estimate_phase_compute_service(ph_distinct_b4, grid_single, 2, hw_profile), _zero_mem_est(), grid_single, 2, hw_profile)
    s_alias_b4 = schedule_loop_phase(ph_aliased_b4, estimate_phase_compute_service(ph_aliased_b4, grid_single, 2, hw_profile), _zero_mem_est(), grid_single, 2, hw_profile)
    s_dist_b2 = schedule_loop_phase(ph_distinct_b2, estimate_phase_compute_service(ph_distinct_b2, grid_single, 2, hw_profile), _zero_mem_est(), grid_single, 2, hw_profile)
    s_alias_b2 = schedule_loop_phase(ph_aliased_b2, estimate_phase_compute_service(ph_aliased_b2, grid_single, 2, hw_profile), _zero_mem_est(), grid_single, 2, hw_profile)

    # Distinct buffers issue ld_0 and ld_1 in parallel even with 4 barriers; aliased `buf_shared` serializes ld_1 after mma_0 even with 2 barriers!
    assert s_dist_b4["ii_recurrence_ns"] < s_alias_b4["ii_recurrence_ns"]
    assert s_dist_b2["ii_recurrence_ns"] < s_alias_b2["ii_recurrence_ns"]

    # 2. Independent iterations (`d=0` only) are NOT forced into `ii_recurrence_ns`!
    indep_nodes = (
        DAGNode("async_load", "memory", 300.0, 300.0, serial_stream_group=None),
        DAGNode("simt_compute", "compute", 100.0, 100.0, serial_stream_group="simt_pc"),
    )
    indep_edges = (DependencyEdge("async_load", "simt_compute", iter_distance=0, kind="memory_wait"),)
    dag_unbounded = evaluate_repeated_dag(indep_nodes, indep_edges, sync_serial_ns=0.0)
    assert math.isclose(dag_unbounded["first_iter_ns"], 400.0, rel_tol=1e-9)
    assert dag_unbounded["explicit_cycle_mean_ns"] == 0.0
    assert dag_unbounded["ii_recurrence_ns"] == 0.0  # Independent iterations have ZERO loop-carried recurrence!

    dag_q4 = evaluate_repeated_dag(indep_nodes, indep_edges, sync_serial_ns=0.0, max_inflight_iters=4)
    assert math.isclose(dag_q4["ii_recurrence_ns"], 100.0, rel_tol=1e-9)  # 400 / 4 = 100 ns

    # In `schedule_loop_phase`, unrolling `independent_load_groups` Q=1 -> Q=4 overlaps independent waited iterations!
    grid_low_occ = GridPlan((104, 1, 1), 64, (104,), productive_ctas=104)
    lv_basic = LiveValueEstimate(8, 8, 0, 0, 4, 4, scalar_words=24)
    res_low_occ = evaluate_residency(grid_low_occ, lv_basic, hw_profile, compiled_resources={"vector_regs": 32, "scalar_regs": 24})
    ctx_rot = ExecutionContext("ctx_rot", timing_mode="stream_amortized", cache_protocol="rotate_all")

    def _eval_waited_q(q_val: int):
        acc_q = MemoryAccess(
            "waited_rd",
            "X",
            "read",
            4,
            16,
            "contiguous",
            64,
            unique_bytes=64 * 1024 * 1024,
            issued_bytes_per_cta=1024,
            issued_byte_scope="per_cta_per_iteration",
            independent_load_groups=q_val,
        )
        ph_q = LoopPhase(
            f"waited_q{q_val}",
            iterations=64,
            instructions=(InstructionGroup("fma_use", "fma", 4.0, "lane_step", "fp32", 2, 1),),
            memory_accesses=(acc_q,),
            edges=(DependencyEdge("waited_rd", "fma_use", iter_distance=0, kind="memory_wait"),),
            staging_mode=None,
            staging_depth=1,
        )
        c_est = estimate_phase_compute_service(ph_q, grid_low_occ, 1, hw_profile)
        m_est = estimate_phase_memory_service((acc_q,), grid_low_occ, res_low_occ, hw_profile, ctx_rot, iterations=64)
        return schedule_loop_phase(ph_q, c_est, m_est, grid_low_occ, 1, hw_profile)

    sched_q1 = _eval_waited_q(1)
    sched_q4 = _eval_waited_q(4)
    assert sched_q4["ii_recurrence_ns"] < sched_q1["ii_recurrence_ns"]
    assert sched_q4["time_ns"] < sched_q1["time_ns"]

    # 3. Ordinary unstaged phases (`staging_mode=None`) do NOT apply P40 `chi_stage`!
    grid_full = GridPlan((208, 1, 1), 256, (208,), productive_ctas=208)
    acc_unstaged = MemoryAccess("rd_u", "U", "read", 4, 16, "contiguous", 64, unique_bytes=64 * 1024 * 1024, issued_bytes_per_cta=65536)
    ph_unstaged = LoopPhase(
        "ordinary_unstaged",
        iterations=16,
        instructions=(InstructionGroup("fma_heavy", "fma", 256.0, "lane_step", "fp32", 4, 4),),
        memory_accesses=(acc_unstaged,),
        staging_mode=None,
        staging_depth=1,
    )
    ph_staged_sync = LoopPhase(
        "explicit_sync_staged",
        iterations=16,
        instructions=ph_unstaged.instructions,
        memory_accesses=(MemoryAccess("rd_s", "U", "staged_global_to_shared", 4, 16, "contiguous", 64, unique_bytes=64 * 1024 * 1024, issued_bytes_per_cta=65536),),
        staging_mode="sync_global_to_shared",
        staging_depth=4,
    )
    c_un = estimate_phase_compute_service(ph_unstaged, grid_full, 2, hw_profile)
    m_sym = ServiceEstimate(
        time_ns=c_un.time_ns,
        byte_basis="useful_logical",
        timing_scope="net_service",
        includes_launch=False,
        includes_transaction_loss=True,
        includes_concurrency_loss=True,
        includes_compute_overlap=False,
        resource_demands={"resource_service_ns": c_un.time_ns},
        evidence_ids=("test.mem.sym",),
        coverage_status="covered",
    )
    s_unstaged = schedule_loop_phase(ph_unstaged, c_un, m_sym, grid_full, 2, hw_profile)
    s_staged_sync = schedule_loop_phase(ph_staged_sync, c_un, m_sym, grid_full, 2, hw_profile)

    assert s_unstaged["staging_mode_resolved"] is None
    assert not any(eid.startswith("p40.") for eid in s_unstaged["evidence_ids"])
    assert math.isclose(
        s_unstaged["ii_cohort_resource_ns"],
        max(s_unstaged["cohort_details"][0]["compute_iter_resource_ns"], s_unstaged["cohort_details"][0]["memory_iter_resource_ns"]),
        rel_tol=1e-12,
    )
    assert s_staged_sync["staging_mode_resolved"] is not None
    assert s_staged_sync["ii_cohort_resource_ns"] > s_unstaged["ii_cohort_resource_ns"]

    # 4. Dependency latency wiring without double-counting (`serial_ptr_chase` 1000-iter loop)
    grid_1 = GridPlan((1, 1, 1), 64, (1,), productive_ctas=1)
    res_1 = evaluate_residency(grid_1, lv_basic, hw_profile, compiled_resources={"vector_regs": 32, "scalar_regs": 24})
    acc_chase = MemoryAccess(
        "serial_ptr_chase",
        "PTR",
        "read",
        8,
        8,
        "indirect_gather",
        1,
        unique_bytes=64 * 1024 * 1024,
        issued_bytes_per_cta=8,
        independent_load_groups=1,
        dependency_group="serial_chase",
        is_indirect=True,
        gather_unique_lines_per_wave=1,
    )
    ph_chase = LoopPhase(
        "ptr_chase_loop",
        iterations=1000,
        instructions=(),
        memory_accesses=(acc_chase,),
        edges=(DependencyEdge("serial_ptr_chase", "serial_ptr_chase", iter_distance=1, kind="data"),),
    )
    c_chase = estimate_phase_compute_service(ph_chase, grid_1, 1, hw_profile)
    m_chase = estimate_phase_memory_service((acc_chase,), grid_1, res_1, hw_profile, ctx_rot, iterations=1000)
    s_chase = schedule_loop_phase(ph_chase, c_chase, m_chase, grid_1, 1, hw_profile)
    lat_hbm_0, _ = interpolate_loaded_latency_ns(64 * 1024 * 1024, 0.0, hw_profile)
    assert math.isclose(s_chase["time_ns"], 1000.0 * lat_hbm_0, rel_tol=1e-9)

    # 5. Per-cohort concurrency re-evaluation (`cohort_memory_estimator`):
    # 221 CTAs at 2 blocks/CU across 104 CUs -> Cohort 0 has 208 CTAs (full chip), Cohort 1 has 13 CTAs (under-saturated tail!).
    grid_tail = GridPlan((221, 1, 1), 256, (221,), productive_ctas=221, residency_limit=2)
    res_tail = evaluate_residency(grid_tail, lv_basic, hw_profile, compiled_resources={"vector_regs": 32, "scalar_regs": 24})
    acc_stream = MemoryAccess(
        "stream_rd",
        "S",
        "read",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=221 * 1024 * 1024,
        issued_bytes_per_cta=1024 * 1024,
        issued_byte_scope="per_cta_per_phase",
    )
    ph_tail = LoopPhase("stream_tail_phase", iterations=8, instructions=(), memory_accesses=(acc_stream,))
    c_tail = estimate_phase_compute_service(ph_tail, grid_tail, 2, hw_profile)
    m_tail = estimate_phase_memory_service((acc_stream,), grid_tail, res_tail, hw_profile, ctx_rot, iterations=8)
    cohort_cb = make_cohort_memory_estimator((acc_stream,), grid_tail, res_tail, hw_profile, ctx_rot, iterations=8)

    s_prorated = schedule_loop_phase(ph_tail, c_tail, m_tail, grid_tail, 2, hw_profile)
    s_reeval = schedule_loop_phase(ph_tail, c_tail, m_tail, grid_tail, 2, hw_profile, cohort_memory_estimator=cohort_cb)

    assert len(s_reeval["cohort_details"]) == 2
    assert [c["ctas"] for c in s_reeval["cohort_details"]] == [208, 13]
    # 13-CTA tail cohort achieves much lower chip bandwidth than 208-CTA full cohort -> re-evaluated tail takes LONGER than 13/221 naive proration!
    tail_prorated_ns = s_prorated["cohort_details"][1]["memory_iter_resource_ns"]
    tail_reeval_ns = s_reeval["cohort_details"][1]["memory_iter_resource_ns"]
    assert tail_reeval_ns > 2.0 * tail_prorated_ns
    assert s_reeval["time_ns"] > s_prorated["time_ns"]


def test_gate25_tanh_independent_vs_loop_carried_recurrence_and_exact_key_dtype_rejection(
    hw_profile: HardwareProfile,
) -> None:
    """Verify Gate #2.5 synthetic correctness:
    1) 8 independent `sfu_tanh` iterations on 1 wave pipeline at ~176.8 ns vs explicit `distance=1` loop-carried chain at ~516.25 ns,
    2) Exact instruction-key / ISA-mnemonic matches with incompatible `dtype` are rejected as `unsupported`.
    """
    grid_1wave = GridPlan((1, 1, 1), 64, (1,), productive_ctas=1)
    tanh_grp = InstructionGroup(
        "tanh_op",
        "sfu_tanh",
        count_per_wave=1.0,
        unit_kind="bundle_call",
        dtype="fp32",
        dependency_depth=1,
    )
    svc_tanh = lookup_instruction_service(tanh_grp, hw_profile)
    ii_res_1wave = float(svc_tanh["wave_service_ns_per_cu"])
    lat_1wave = float(svc_tanh["latency_ns"])
    assert math.isclose(ii_res_1wave, 16.03662107, rel_tol=1e-6)
    assert math.isclose(lat_1wave, 64.53129645, rel_tol=1e-6)

    ph_indep = LoopPhase(
        "tanh_8_independent",
        iterations=8,
        instructions=(tanh_grp,),
        memory_accesses=(),
        edges=(),
    )
    ph_loop_carried = LoopPhase(
        "tanh_8_distance1",
        iterations=8,
        instructions=(tanh_grp,),
        memory_accesses=(),
        edges=(DependencyEdge("tanh_op", "tanh_op", iter_distance=1, kind="data"),),
    )

    c_indep = estimate_phase_compute_service(ph_indep, grid_1wave, active_blocks_per_cu=1, hw=hw_profile)
    c_loop = estimate_phase_compute_service(ph_loop_carried, grid_1wave, active_blocks_per_cu=1, hw=hw_profile)

    # `compute.py` exports `intra_iter_serial_ns` and NEVER exports intra-iteration span as `ii_recurrence_ns`!
    assert "ii_recurrence_ns" not in c_indep.resource_demands
    assert math.isclose(c_indep.resource_demands["intra_iter_serial_ns"], lat_1wave, rel_tol=1e-9)

    s_indep = schedule_loop_phase(ph_indep, c_indep, _zero_mem_est(), grid_1wave, 1, hw_profile)
    s_loop = schedule_loop_phase(ph_loop_carried, c_loop, _zero_mem_est(), grid_1wave, 1, hw_profile)

    expected_indep_ns = lat_1wave + 7.0 * ii_res_1wave  # ~176.7876 ns
    expected_loop_ns = 8.0 * lat_1wave  # ~516.2504 ns

    assert s_indep["ii_recurrence_ns"] == 0.0
    assert math.isclose(s_loop["ii_recurrence_ns"], lat_1wave, rel_tol=1e-9)
    assert math.isclose(s_indep["time_ns"], expected_indep_ns, rel_tol=1e-9)
    assert math.isclose(s_loop["time_ns"], expected_loop_ns, rel_tol=1e-9)
    assert math.isclose(s_indep["time_ns"], 176.7876, rel_tol=1e-4)
    assert math.isclose(s_loop["time_ns"], 516.2504, rel_tol=1e-4)
    assert s_indep["time_ns"] < 0.4 * s_loop["time_ns"]

    # 2. Exact instruction-key or ISA-mnemonic lookup MUST still reject incompatible dtypes!
    for mismatch_grp in (
        InstructionGroup("mma_bf16_key_fp8", "16x16x16_bf16", 16.0, "matrix_wave_inst", "fp8"),
        InstructionGroup("mma_bf16_mnem_fp8", "mma_16x16x16_bf16", 16.0, "matrix_wave_inst", "fp8_e4m3"),
        InstructionGroup("mma_bf16_key_fp16", "16x16x16_bf16", 16.0, "matrix_wave_inst", "fp16"),
        InstructionGroup("mma_i8_key_bf16", "16x16x16_i8", 16.0, "matrix_wave_inst", "bf16"),
        InstructionGroup("i32_add_key_i64", "int32_add", 8.0, "lane_step", "int64"),
        InstructionGroup("i32_mul_key_i16", "int32_mul", 8.0, "lane_step", "int16"),
        InstructionGroup("f32_fma_key_f64", "fp32_fma", 8.0, "lane_step", "fp64"),
        InstructionGroup("bf16_cvt_key_f16", "bf16_cvt_fp32", 8.0, "lane_step", "fp16"),
        InstructionGroup("tanh_key_f16", "sfu_tanh", 4.0, "bundle_call", "fp16"),
    ):
        svc_bad = lookup_instruction_service(mismatch_grp, hw_profile)
        assert svc_bad["supported"] is False, f"Expected unsupported for {mismatch_grp}"
        assert svc_bad["coverage_status"] == "unsupported"
        ph_bad = LoopPhase("bad_dt_phase", 2, (mismatch_grp,), ())
        est_bad = estimate_phase_compute_service(ph_bad, grid_1wave, 1, hw_profile)
        assert est_bad.coverage_status == "unsupported"


def test_gate25_indexed_lookup_vs_pointer_chase_and_cohort_consistent_traffic(
    hw_profile: HardwareProfile,
) -> None:
    """Verify Gate #2.5 scheduler requirements:
    1) Independent `indexed_lookup` indirect gathers are NOT serialized into a pointer chain, whereas `pointer_chase` stays serial,
    2) `schedule_loop_phase` keys cohort cache by dispatch window offset (`cohort_start_cta`) and aggregates cohort-consistent byte totals.
    """
    from gpu_perf_sim.op_sim.memory import (
        estimate_phase_memory_service,
        interpolate_loaded_latency_ns,
        make_cohort_memory_estimator,
    )
    from gpu_perf_sim.op_sim.residency import evaluate_residency

    ctx_rot = ExecutionContext("ctx_rot", timing_mode="stream_amortized", cache_protocol="rotate_all")
    lv_basic = LiveValueEstimate(8, 8, 0, 0, 4, 4, scalar_words=24)
    grid_1 = GridPlan((1, 1, 1), 64, (1,), productive_ctas=1)
    res_1 = evaluate_residency(
        grid_1,
        lv_basic,
        hw_profile,
        compiled_resources={"vector_regs": 32, "scalar_regs": 24, "shared_bytes": 0},
    )

    # 1. Controlled A/B test: `indexed_lookup` vs `pointer_chase` over 32 iterations on 1 wave
    # Identical byte & lane geometry, differing ONLY in `address_dependency_kind`!
    acc_idx = MemoryAccess(
        access_id="read_idx",
        allocation_id="Idx",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=16,
        unique_bytes=64 * 1024,
        allocated_bytes=64 * 1024,
        issued_bytes_per_cta=64,
        issued_byte_scope="per_cta_per_iteration",
        access_role="metadata",
        allocation_ownership="input",
    )
    acc_indexed_gather = MemoryAccess(
        access_id="indirect_rd",
        allocation_id="Table",
        direction="read",
        element_bytes=8,
        vector_bytes_per_lane=8,
        lane_address_pattern="indirect_gather",
        active_lanes_per_wave=16,
        unique_bytes=64 * 1024 * 1024,
        allocated_bytes=64 * 1024 * 1024,
        issued_bytes_per_cta=128,
        issued_byte_scope="per_cta_per_iteration",
        independent_load_groups=4,
        is_indirect=True,
        gather_unique_lines_per_wave=1,
        allocation_ownership="input",
        address_dependency_kind="indexed_lookup",
        lane_local_pattern="contiguous",
    )
    fma_use = InstructionGroup("fma_acc", "fma", 4.0, "lane_step", "fp32", 2, 1)

    ph_indexed = LoopPhase(
        "indexed_gather_loop",
        iterations=32,
        instructions=(fma_use,),
        memory_accesses=(acc_idx, acc_indexed_gather),
        edges=(
            DependencyEdge("read_idx", "indirect_rd", iter_distance=0, kind="data"),
            DependencyEdge("indirect_rd", "fma_acc", iter_distance=0, kind="memory_wait"),
        ),
    )
    c_indexed = estimate_phase_compute_service(ph_indexed, grid_1, 1, hw_profile)
    m_indexed = estimate_phase_memory_service(
        ph_indexed.memory_accesses, grid_1, res_1, hw_profile, ctx_rot, iterations=32
    )
    s_indexed = schedule_loop_phase(ph_indexed, c_indexed, m_indexed, grid_1, 1, hw_profile)

    # First iteration models `read_idx -> indirect_rd -> fma_acc`, while loop-carried recurrence is 0!
    assert s_indexed["ii_recurrence_ns"] == 0.0
    assert s_indexed["first_iter_ns"] > float(c_indexed.resource_demands["intra_iter_serial_ns"])
    iter_res_indexed = float(s_indexed["ii_cohort_resource_ns"])
    assert math.isclose(
        s_indexed["time_ns"],
        max(iter_res_indexed, s_indexed["first_iter_ns"]) + 31.0 * iter_res_indexed,
        rel_tol=1e-9,
    )

    # Now switch ONLY `address_dependency_kind` to `"pointer_chase"` (same geometry, `edges=()`, `Q=4`!):
    acc_ptr_chase = MemoryAccess(
        access_id="indirect_rd",
        allocation_id="Table",
        direction="read",
        element_bytes=8,
        vector_bytes_per_lane=8,
        lane_address_pattern="indirect_gather",
        active_lanes_per_wave=16,
        unique_bytes=64 * 1024 * 1024,
        allocated_bytes=64 * 1024 * 1024,
        issued_bytes_per_cta=128,
        issued_byte_scope="per_cta_per_iteration",
        independent_load_groups=4,
        is_indirect=True,
        gather_unique_lines_per_wave=1,
        allocation_ownership="input",
        address_dependency_kind="pointer_chase",
        lane_local_pattern="contiguous",
    )
    ph_ptr_chase = LoopPhase(
        "true_ptr_chase_loop",
        iterations=32,
        instructions=(fma_use,),
        memory_accesses=(acc_ptr_chase,),
        edges=(),
    )
    c_ptr = estimate_phase_compute_service(ph_ptr_chase, grid_1, 1, hw_profile)
    m_ptr = estimate_phase_memory_service(
        ph_ptr_chase.memory_accesses, grid_1, res_1, hw_profile, ctx_rot, iterations=32
    )
    s_ptr = schedule_loop_phase(ph_ptr_chase, c_ptr, m_ptr, grid_1, 1, hw_profile)

    lat_hbm_0, _ = interpolate_loaded_latency_ns(64 * 1024 * 1024, 0.0, hw_profile)
    # Pointer chase preserves undiscounted single-hop latency (ignoring Q=4 credits) and serializes all 32 hops!
    assert s_ptr["ii_recurrence_ns"] >= lat_hbm_0
    assert s_ptr["time_ns"] >= 32.0 * lat_hbm_0
    assert s_indexed["time_ns"] < 0.15 * s_ptr["time_ns"]

    # 2. Cohort cache key (`cohort_start_cta`) & cohort-consistent byte totals across 3 cohorts (208, 208, 52 CTAs)
    grid_3c = GridPlan(
        (468, 1, 1),
        256,
        (117, 4),
        productive_ctas=468,
        cta_index_mapping="split_fastest",
        residency_limit=2,
    )
    res_3c = evaluate_residency(
        grid_3c,
        lv_basic,
        hw_profile,
        compiled_resources={"vector_regs": 32, "scalar_regs": 24, "shared_bytes": 0},
    )
    acc_rd = MemoryAccess(
        "coh_rd",
        "Src",
        "read",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=468 * 65536,
        allocated_bytes=468 * 65536,
        issued_bytes_per_cta=65536,
        issued_byte_scope="per_cta_per_phase",
    )
    acc_wr = MemoryAccess(
        "coh_wr",
        "Dst",
        "write",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=468 * 16384,
        allocated_bytes=468 * 16384,
        issued_bytes_per_cta=16384,
        issued_byte_scope="per_cta_per_phase",
    )
    ph_3c = LoopPhase("coh_phase", iterations=4, instructions=(), memory_accesses=(acc_rd, acc_wr))
    c_3c = estimate_phase_compute_service(ph_3c, grid_3c, 2, hw_profile)
    m_3c = estimate_phase_memory_service(ph_3c.memory_accesses, grid_3c, res_3c, hw_profile, ctx_rot, iterations=4)
    base_cohort_cb = make_cohort_memory_estimator(
        ph_3c.memory_accesses, grid_3c, res_3c, hw_profile, ctx_rot, iterations=4
    )

    observed_windows: list[tuple[int, int, int]] = []

    def _window_aware_cohort_cb(c_grid: GridPlan, b_c: int, *, cohort_start_cta: int) -> ServiceEstimate:
        observed_windows.append((cohort_start_cta, c_grid.productive_ctas, b_c))
        est_c = base_cohort_cb(c_grid, b_c)
        # Simulate window-dependent L2 hit difference on Cohort 1 (`cohort_start_cta == 208`) to prove
        # Cohort 1 is NOT stale-cached onto Cohort 0 (`(208, 2)`) and byte totals match cohort evaluations!
        if cohort_start_cta == 208:
            rd_mod = dict(est_c.resource_demands)
            rd_mod["hbm_read_bytes"] = float(rd_mod["hbm_read_bytes"]) - 131072.0
            rd_mod["hbm_bytes"] = float(rd_mod["hbm_read_bytes"]) + float(rd_mod["hbm_write_bytes"])
            return ServiceEstimate(
                time_ns=est_c.time_ns * 0.9,
                byte_basis=est_c.byte_basis,
                timing_scope=est_c.timing_scope,
                includes_launch=est_c.includes_launch,
                includes_transaction_loss=est_c.includes_transaction_loss,
                includes_concurrency_loss=est_c.includes_concurrency_loss,
                includes_compute_overlap=est_c.includes_compute_overlap,
                resource_demands=rd_mod,
                evidence_ids=est_c.evidence_ids,
                coverage_status=est_c.coverage_status,
                alternatives=est_c.alternatives,
            )
        return est_c

    s_3c = schedule_loop_phase(
        ph_3c,
        c_3c,
        m_3c,
        grid_3c,
        2,
        hw_profile,
        cohort_memory_estimator=_window_aware_cohort_cb,
    )
    assert observed_windows == [(0, 208, 2), (208, 208, 2), (416, 52, 1)]
    assert [c["start_cta"] for c in s_3c["cohort_details"]] == [0, 208, 416]

    # Also verify backwards compatibility with legacy 2-arg `(cohort_grid, active_blocks)` callbacks
    s_3c_2arg = schedule_loop_phase(
        ph_3c,
        c_3c,
        m_3c,
        grid_3c,
        2,
        hw_profile,
        cohort_memory_estimator=base_cohort_cb,
    )
    assert s_3c_2arg["useful_read_bytes"] == 468 * 65536
    assert s_3c_2arg["hbm_read_bytes"] == 468 * 65536

    for bkey in (
        "hbm_read_bytes",
        "hbm_write_bytes",
        "l2_bytes",
        "shared_bytes",
        "useful_read_bytes",
        "useful_write_bytes",
        "transaction_read_bytes",
        "transaction_write_bytes",
    ):
        sum_cohorts = sum(c[bkey] for c in s_3c["cohort_details"])
        assert s_3c[bkey] == sum_cohorts, f"Cohort sum mismatch on {bkey}: {s_3c[bkey]} vs {sum_cohorts}"
        assert math.isclose(float(s_3c["service_estimate"].resource_demands[bkey]), float(sum_cohorts), rel_tol=1e-12)

    assert s_3c["useful_read_bytes"] == 468 * 65536
    assert s_3c["useful_write_bytes"] == 468 * 16384
    assert s_3c["hbm_read_bytes"] == (468 * 65536) - 131072


