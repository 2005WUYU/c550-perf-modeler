"""Permanent adversarial verification suite closing Astra R2 Forensic Audit P0-6 & P0-7:
- Unified L2 cache-state transition (`transition_l2_cache_state`) for both pricing and `L2CacheInterface`,
- Sector-interface unit conservation & safe cohort shift-invariance predicate,
- Device-clock discipline (zero host enqueue / wall-clock fallback) & verified graph-replay discipline,
- Pure-timeline multi-kernel conservation (`end(K_i) <= start(K_{i+1})`, zero `-3.2 us` overlap),
- Frozen `T_hw_attainable_us == T_kernel_pure_us` semantics,
- Canonical temporary-allocation event resolution (reversed string/int interval rejection) & full readiness provenance,
- Immutable `ProfileMemoStore`, unaliased report materialization, and mandatory 5-digest `materialize_report` validation,
- 100% Partition W regression preservation (`<= 1e-12`).
"""

from __future__ import annotations

import copy
from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from gpu_perf_sim.op_sim.compute import estimate_phase_compute_service
from gpu_perf_sim.op_sim.memory import (
    L2CacheState,
    build_initial_l2_cache_state,
    compute_l2_cache_interface,
    estimate_phase_memory_service,
    materialize_l2_cache_interface,
    prepare_phase_memory_service,
    transition_l2_cache_state,
)
from gpu_perf_sim.op_sim.plans import (
    AccessRelation,
    GridPlan,
    InstructionGroup,
    KernelPlan,
    LiveValueEstimate,
    LoopPhase,
    MemoryAccess,
    ProgramPlan,
    RealizationObligation,
    ServiceEstimate,
)
from gpu_perf_sim.op_sim.predict import (
    _plan_digest,
    compute_peak_workspace_liveness,
    evaluate_numeric,
    evaluate_program_plan,
    materialize_report,
    predict_program_plan,
    resolve_output_readiness_events,
    resolve_temporary_allocation_intervals,
    simulate,
)
from gpu_perf_sim.op_sim.profile import (
    CompiledProfile,
    HardwareProfile,
    ProfileMemoStore,
    compile_profile,
)
from gpu_perf_sim.op_sim.residency import evaluate_residency
from gpu_perf_sim.op_sim.scheduler import schedule_loop_phase
from gpu_perf_sim.op_sim.specs import (
    ExecutionContext,
    NumericalContract,
    OperatorSpec,
    TemporaryAllocation,
    TensorSpec,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HW_PROFILE_V1_1_PATH = PROJECT_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_1.json"
BLIND_MANIFEST_PATH = (
    PROJECT_ROOT / "validation" / "regression" / "manifests" / "partition_w_blind_manifest.json"
)
BLIND_PREDS_PATH = (
    PROJECT_ROOT / "validation" / "regression" / "partition_w_blind_predictions.json"
)
MIB = 1024 * 1024


@pytest.fixture(scope="module")
def hw_profile() -> HardwareProfile:
    assert HW_PROFILE_V1_1_PATH.is_file(), f"Missing HardwareProfile at {HW_PROFILE_V1_1_PATH}"
    return HardwareProfile.from_json(HW_PROFILE_V1_1_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def compiled_profile(hw_profile: HardwareProfile) -> CompiledProfile:
    return compile_profile(hw_profile)


def _simple_grid(ctas: int = 256, threads: int = 256) -> GridPlan:
    return GridPlan((ctas, 1, 1), threads, (ctas,), productive_ctas=ctas)


def _simple_lv() -> LiveValueEstimate:
    return LiveValueEstimate(8, 8, 0, 0, 4, 2)


def test_1_fully_warm_4mib_input_read_16x_credits_full_4mib_and_sector_unit_conservation(
    compiled_profile: CompiledProfile,
) -> None:
    """Astra Attack 1 + Unit Consistency: 4 MiB warm input read 16x credits full 4 MiB (NOT 256 KiB)
    and enforces `l2_read_bytes == hbm_read_bytes + l2_hit_read_bytes` across contiguous, broadcast, and strided loads.
    """
    four_mib = 4 * MIB
    op = OperatorSpec(
        operator_id="warm_4m_16x_op",
        family="contraction",
        tensors=(
            TensorSpec("A", (1024, 1024), "fp32", is_input=True, is_output=False),
            TensorSpec("Y", (1024, 1024), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    grid = _simple_grid(256, 256)
    lv = _simple_lv()

    acc_a_16x = MemoryAccess(
        access_id="rd_a_16x",
        allocation_id="A",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=16,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        unique_bytes=four_mib,
        allocated_bytes=four_mib,
        issued_bytes_per_cta=four_mib // 256,
        issued_byte_scope="per_cta_per_iteration",
        allocation_ownership="input",
    )
    acc_y = MemoryAccess(
        access_id="wr_y",
        allocation_id="Y",
        direction="write",
        element_bytes=4,
        vector_bytes_per_lane=16,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        unique_bytes=four_mib,
        allocated_bytes=four_mib,
        issued_bytes_per_cta=four_mib // 256,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="output",
    )
    loop_16x = LoopPhase(
        "loop_16x",
        iterations=16,
        instructions=(InstructionGroup("fma0", "fma", 32.0, "lane_step", "fp32", 4),),
        memory_accesses=(acc_a_16x,),
    )
    epi = LoopPhase("epi_store", iterations=1, instructions=(), memory_accesses=(acc_y,))
    plan = ProgramPlan("plan_warm_16x", op.operator_id, "reread_16x", (KernelPlan("k0", "single", grid, lv, loop_phases=(loop_16x,), epilogue_phases=(epi,)),))

    ctx_cold = ExecutionContext("ctx_cold_16x", cache_protocol="stage2_carried", input_l2_warm_bytes={})
    ctx_warm = ExecutionContext("ctx_warm_16x", cache_protocol="stage2_carried", input_l2_warm_bytes={"A": four_mib})

    ev_cold = evaluate_program_plan(plan, op, compiled_profile, ctx_cold)
    ev_warm = evaluate_program_plan(plan, op, compiled_profile, ctx_warm)
    sc_cold = evaluate_numeric(plan, op, compiled_profile, ctx_cold)
    sc_warm = evaluate_numeric(plan, op, compiled_profile, ctx_warm)

    # Full 4 MiB initial hit credited (NEVER 256 KiB!)
    assert dict(sc_warm.input_l2_warm_bytes_applied) == {"A": four_mib}
    assert ev_warm.composition.l2.input_l2_warm_bytes_applied == {"A": four_mib}
    assert sc_cold.hbm_read_bytes == four_mib
    assert sc_warm.hbm_read_bytes == 0
    assert sc_cold.hbm_read_bytes - sc_warm.hbm_read_bytes == four_mib
    assert sc_warm.T_kernel_pure_us is not None and sc_cold.T_kernel_pure_us is not None
    assert sc_warm.T_kernel_pure_us < sc_cold.T_kernel_pure_us

    # Verify strict sector-interface unit consistency (`l2_read_bytes == hbm_read_bytes + l2_hit_read_bytes`)
    # across contiguous, broadcast (x_r < u_r), and strided (x_r > u_r) accesses
    res = evaluate_residency(grid, lv, compiled_profile.hw)
    acc_bcast = MemoryAccess(
        access_id="rd_bcast",
        allocation_id="A",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="broadcast",
        active_lanes_per_wave=64,
        cta_contiguous_span_bytes=0,
        unique_bytes=4096,
        allocated_bytes=four_mib,
        issued_bytes_per_cta=1024,
        issued_byte_scope="per_cta_per_iteration",
        allocation_ownership="input",
    )
    acc_strided = MemoryAccess(
        access_id="rd_strided",
        allocation_id="A",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="strided",
        active_lanes_per_wave=64,
        row_pitch_bytes=256,
        cta_contiguous_span_bytes=0,
        unique_bytes=2 * MIB,
        allocated_bytes=four_mib,
        issued_bytes_per_cta=(2 * MIB) // 256,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="input",
    )
    for test_acc in (acc_a_16x, acc_bcast, acc_strided):
        for test_ctx in (ctx_cold, ctx_warm):
            est = estimate_phase_memory_service((test_acc,), grid, res, compiled_profile, test_ctx, iterations=4)
            d = est.resource_demands
            assert math.isclose(
                d["l2_read_bytes"],
                d["hbm_read_bytes"] + d["l2_hit_read_bytes"],
                rel_tol=1e-12,
                abs_tol=1e-6,
            ), f"Sector-interface conservation broken on {test_acc.access_id}: {d}"


def test_2_stream_16mib_evicts_warm_4mib_input_in_both_timing_and_l2_report(
    compiled_profile: CompiledProfile,
) -> None:
    """Astra Attack 2: Streaming 16 MiB unrelated data through 8 MiB L2 evicts warm 4 MiB input;
    subsequent read pays full cold HBM miss in BOTH timing/memory-service AND `L2CacheInterface`.
    """
    assert compiled_profile.l2_capacity_bytes == 8 * MIB
    four_mib = 4 * MIB
    sixteen_mib = 16 * MIB

    op = OperatorSpec(
        operator_id="evict_warm_input_op",
        family="contraction",
        tensors=(
            TensorSpec("WarmA", (1024, 1024), "fp32", is_input=True, is_output=False),  # 4 MiB
            TensorSpec("StreamS", (4096, 1024), "fp32", is_input=True, is_output=False),  # 16 MiB
            TensorSpec("OutY", (1024, 1024), "fp32", is_input=False, is_output=True),  # 4 MiB
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    grid = _simple_grid(256, 256)
    lv = _simple_lv()

    rd_stream_16m = MemoryAccess(
        "rd_stream_16m",
        "StreamS",
        "read",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=sixteen_mib,
        allocated_bytes=sixteen_mib,
        issued_bytes_per_cta=sixteen_mib // 256,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="input",
    )
    rd_warm_4m = MemoryAccess(
        "rd_warm_4m",
        "WarmA",
        "read",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=four_mib,
        allocated_bytes=four_mib,
        issued_bytes_per_cta=four_mib // 256,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="input",
    )
    wr_out_4m = MemoryAccess(
        "wr_out_4m",
        "OutY",
        "write",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=four_mib,
        allocated_bytes=four_mib,
        issued_bytes_per_cta=four_mib // 256,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="output",
    )

    ph_stream = LoopPhase("p0_stream_16m", 1, (InstructionGroup("alu0", "fma", 8.0, "lane_step", "fp32", 2),), (rd_stream_16m,))
    ph_read_a = LoopPhase("p1_read_evicted_a", 1, (InstructionGroup("alu1", "fma", 8.0, "lane_step", "fp32", 2),), (rd_warm_4m, wr_out_4m))

    # Verify both 1-kernel 2-phase AND 2-kernel plans
    plan_1k_2ph = ProgramPlan(
        "plan_evict_1k",
        op.operator_id,
        "two_phase",
        (KernelPlan("k0", "single", grid, lv, loop_phases=(ph_stream, ph_read_a)),),
    )
    plan_2k = ProgramPlan(
        "plan_evict_2k",
        op.operator_id,
        "two_kernel",
        (
            KernelPlan("k0_stream", "primary", grid, lv, loop_phases=(ph_stream,)),
            KernelPlan("k1_consume", "secondary", grid, lv, loop_phases=(ph_read_a,)),
        ),
    )

    ctx_cold = ExecutionContext("ctx_cold_ev", cache_protocol="stage2_carried", input_l2_warm_bytes={})
    ctx_warm = ExecutionContext("ctx_warm_ev", cache_protocol="stage2_carried", input_l2_warm_bytes={"WarmA": four_mib})

    for plan in (plan_1k_2ph, plan_2k):
        sc_cold = evaluate_numeric(plan, op, compiled_profile, ctx_cold)
        sc_warm = evaluate_numeric(plan, op, compiled_profile, ctx_warm)
        ev_warm = evaluate_program_plan(plan, op, compiled_profile, ctx_warm)
        l2 = ev_warm.composition.l2

        # WarmA was evicted before p1_read_evicted_a: ZERO warm hit credited in timing or L2 report!
        assert dict(sc_warm.input_l2_warm_bytes_applied) == {}
        assert l2.input_l2_warm_bytes_applied == {}
        assert l2.l2_eviction_bytes == four_mib
        assert sc_warm.hbm_read_bytes == sixteen_mib + four_mib == sc_cold.hbm_read_bytes
        assert sc_warm.T_kernel_pure_us is not None and sc_cold.T_kernel_pure_us is not None
        assert math.isclose(sc_warm.T_kernel_pure_us, sc_cold.T_kernel_pure_us, rel_tol=1e-12)


def test_3_overwrite_warm_allocation_invalidates_stale_entry_warmth_across_cohorts(
    compiled_profile: CompiledProfile,
) -> None:
    """Astra Attack 3: Overwriting a warm allocation invalidates its obsolete entry warmth (zero cohort resurrection!)."""
    four_mib = 4 * MIB
    op = OperatorSpec(
        operator_id="overwrite_warm_state_op",
        family="recurrent",
        tensors=(
            TensorSpec("StateBuf", (1024, 1024), "fp32", is_input=True, is_output=True, is_persistent_state=True),
            TensorSpec("OutY", (1024, 1024), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    # Multi-cohort grid (1024 CTAs at residency_limit=2 -> 5 cohorts, dividing 4 MiB evenly) to exercise cohort callback path directly!
    ctas = 1024
    grid_mc = GridPlan((ctas, 1, 1), 256, (ctas,), productive_ctas=ctas, residency_limit=2)
    lv = _simple_lv()

    for write_policy in ("default", "bypass"):
        wr_state = MemoryAccess(
            "wr_state",
            "StateBuf",
            "write",
            4,
            16,
            "contiguous",
            64,
            unique_bytes=four_mib,
            allocated_bytes=four_mib,
            issued_bytes_per_cta=four_mib // ctas,
            issued_byte_scope="per_cta_per_phase",
            cache_policy=write_policy,
            allocation_ownership="persistent_state",
        )
        rd_state = MemoryAccess(
            "rd_state",
            "StateBuf",
            "read",
            4,
            16,
            "contiguous",
            64,
            unique_bytes=four_mib,
            allocated_bytes=four_mib,
            issued_bytes_per_cta=four_mib // ctas,
            issued_byte_scope="per_cta_per_phase",
            allocation_ownership="persistent_state",
        )
        wr_out = MemoryAccess(
            "wr_out",
            "OutY",
            "write",
            4,
            16,
            "contiguous",
            64,
            unique_bytes=four_mib,
            allocated_bytes=four_mib,
            issued_bytes_per_cta=four_mib // ctas,
            issued_byte_scope="per_cta_per_phase",
            allocation_ownership="output",
        )

        ph_overwrite = LoopPhase("p0_overwrite", 1, (), (wr_state,))
        ph_reread = LoopPhase(
            "p1_reread_multicohort",
            1,
            (InstructionGroup("fma1", "fma", 16.0, "lane_step", "fp32", 2),),
            (rd_state, wr_out),
        )
        plan = ProgramPlan(
            f"plan_overwrite_{write_policy}",
            op.operator_id,
            "overwrite_then_reread",
            (KernelPlan("k0", "single", grid_mc, lv, loop_phases=(ph_overwrite, ph_reread)),),
        )

        ctx_cold = ExecutionContext(f"c_cold_{write_policy}", cache_protocol="stage2_carried", input_l2_warm_bytes={})
        ctx_warm = ExecutionContext(
            f"c_warm_{write_policy}",
            cache_protocol="stage2_carried",
            input_l2_warm_bytes={"StateBuf": four_mib},
        )

        sc_cold = evaluate_numeric(plan, op, compiled_profile, ctx_cold)
        sc_warm = evaluate_numeric(plan, op, compiled_profile, ctx_warm)
        ev_warm = evaluate_program_plan(plan, op, compiled_profile, ctx_warm)

        # Obsolete version-0 entry warmth was invalidated by p0_overwrite -> 0 entry warmth applied!
        assert dict(sc_warm.input_l2_warm_bytes_applied) == {}
        assert ev_warm.composition.l2.input_l2_warm_bytes_applied == {}
        assert sc_warm.hbm_read_bytes == sc_cold.hbm_read_bytes
        if write_policy == "bypass":
            # Bypass overwrite left 0 bytes of StateBuf in L2 -> p1_reread pays full 4 MiB cold HBM read!
            assert sc_warm.hbm_read_bytes == four_mib
        assert sc_warm.T_kernel_pure_us is not None and sc_cold.T_kernel_pure_us is not None
        assert math.isclose(sc_warm.T_kernel_pure_us, sc_cold.T_kernel_pure_us, rel_tol=1e-12)


def test_4_empty_cache_4mib_read_reports_zero_replacements_and_zero_evictions(
    compiled_profile: CompiledProfile,
) -> None:
    """Astra Attack 4: Reading 4 MiB into an empty 8 MiB L2 reports `cumulative_replacement_bytes == 0`."""
    assert compiled_profile.l2_capacity_bytes == 8 * MIB
    four_mib = 4 * MIB
    op = OperatorSpec(
        operator_id="empty_cache_4m_read_op",
        family="reduction",
        tensors=(
            TensorSpec("X", (1024, 1024), "fp32", is_input=True, is_output=False),
            TensorSpec("Y", (1024,), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    grid = _simple_grid(256, 256)
    lv = _simple_lv()
    rd_x = MemoryAccess(
        "rd_x",
        "X",
        "read",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=four_mib,
        allocated_bytes=four_mib,
        issued_bytes_per_cta=four_mib // 256,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="input",
    )
    wr_y_bypass = MemoryAccess(
        "wr_y",
        "Y",
        "write",
        4,
        16,
        "contiguous",
        4,
        unique_bytes=4096,
        allocated_bytes=4096,
        issued_bytes_per_cta=16,
        issued_byte_scope="per_cta_per_phase",
        cache_policy="bypass",
        allocation_ownership="output",
    )
    ph = LoopPhase("p0", 1, (InstructionGroup("add0", "fma", 8.0, "lane_step", "fp32", 2),), (rd_x, wr_y_bypass))
    plan = ProgramPlan("plan_empty_4m", op.operator_id, "single", (KernelPlan("k0", "single", grid, lv, loop_phases=(ph,)),))

    for proto in ("stage2_carried", "rotate_all"):
        ctx = ExecutionContext(f"ctx_empty_{proto}", cache_protocol=proto, input_l2_warm_bytes={})
        ev = evaluate_program_plan(plan, op, compiled_profile, ctx)
        l2 = ev.composition.l2
        assert l2.cumulative_replacement_bytes == 0
        assert l2.l2_eviction_bytes == 0


def test_5_cache_bypassing_4mib_store_reports_zero_dirty_writeback(
    compiled_profile: CompiledProfile,
) -> None:
    """Astra Attack 5: Cache-bypassing / streaming 4 MiB store writes directly to HBM and reports `dirty_writeback_bytes == 0`."""
    four_mib = 4 * MIB
    op = OperatorSpec(
        operator_id="bypass_store_op",
        family="parallel",
        tensors=(
            TensorSpec("InX", (1024, 1024), "fp32", is_input=True, is_output=False),
            TensorSpec("OutY", (1024, 1024), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    grid = _simple_grid(256, 256)
    lv = _simple_lv()
    rd_in = MemoryAccess(
        "rd_in",
        "InX",
        "read",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=four_mib,
        allocated_bytes=four_mib,
        issued_bytes_per_cta=four_mib // 256,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="input",
    )

    for bypass_policy in ("bypass", "streaming", "uncached", "cs", "cg"):
        wr_bypass = MemoryAccess(
            "wr_out_bypass",
            "OutY",
            "write",
            4,
            16,
            "contiguous",
            64,
            unique_bytes=four_mib,
            allocated_bytes=four_mib,
            issued_bytes_per_cta=four_mib // 256,
            issued_byte_scope="per_cta_per_phase",
            cache_policy=bypass_policy,
            allocation_ownership="output",
        )
        ph = LoopPhase("p_bypass", 1, (InstructionGroup("alu0", "fma", 4.0, "lane_step", "fp32", 1),), (rd_in, wr_bypass))
        plan = ProgramPlan(f"plan_{bypass_policy}", op.operator_id, "bypass_store", (KernelPlan("k0", "single", grid, lv, loop_phases=(ph,)),))
        ctx = ExecutionContext(f"ctx_{bypass_policy}", cache_protocol="stage2_carried")

        sc = evaluate_numeric(plan, op, compiled_profile, ctx)
        ev = evaluate_program_plan(plan, op, compiled_profile, ctx)
        l2 = ev.composition.l2

        assert sc.hbm_write_bytes == four_mib
        assert l2.dirty_writeback_bytes == 0
        assert l2.output_l2_warm_bytes == {}


def test_6_readonly_inputs_never_appear_in_output_l2_warm_bytes(
    compiled_profile: CompiledProfile,
) -> None:
    """Astra Attack 6: Read-only inputs (`ActIn`, `PackedW`, `GroupScale`) NEVER appear in `output_l2_warm_bytes`;
    only actual outputs (`OutProj`) do, while surviving inputs appear in `surviving_regions`.
    """
    op = OperatorSpec(
        operator_id="packed_projection_op",
        family="contraction",
        tensors=(
            TensorSpec("ActIn", (64, 1024), "bf16", is_input=True, is_output=False),  # 128 KiB
            TensorSpec("PackedW", (1024, 512), "uint8", is_input=True, is_output=False),  # 512 KiB
            TensorSpec("GroupScale", (1024, 8), "bf16", is_input=True, is_output=False),  # 16 KiB
            TensorSpec("OutProj", (64, 1024), "bf16", is_input=False, is_output=True),  # 128 KiB
        ),
        numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
    )
    grid = _simple_grid(64, 128)
    lv = _simple_lv()

    acc_act = MemoryAccess("rd_act", "ActIn", "read", 2, 16, "contiguous", 64, unique_bytes=128 * 1024, allocated_bytes=128 * 1024, issued_bytes_per_cta=2048, issued_byte_scope="per_cta_per_phase", allocation_ownership="input")
    acc_w = MemoryAccess("rd_w", "PackedW", "read", 1, 16, "contiguous", 64, unique_bytes=512 * 1024, allocated_bytes=512 * 1024, issued_bytes_per_cta=8192, issued_byte_scope="per_cta_per_phase", allocation_ownership="input")
    acc_sc = MemoryAccess("rd_sc", "GroupScale", "read", 2, 4, "contiguous", 64, unique_bytes=16 * 1024, allocated_bytes=16 * 1024, issued_bytes_per_cta=256, issued_byte_scope="per_cta_per_phase", allocation_ownership="input")
    acc_out = MemoryAccess("wr_out", "OutProj", "write", 2, 16, "contiguous", 64, unique_bytes=128 * 1024, allocated_bytes=128 * 1024, issued_bytes_per_cta=2048, issued_byte_scope="per_cta_per_phase", allocation_ownership="output")

    ph = LoopPhase("p_main", 1, (InstructionGroup("fma0", "fma", 32.0, "lane_step", "fp32", 4),), (acc_act, acc_w, acc_sc, acc_out))
    plan = ProgramPlan("plan_packed_io", op.operator_id, "single", (KernelPlan("k0", "single", grid, lv, loop_phases=(ph,)),))
    ctx = ExecutionContext("ctx_io_filter", cache_protocol="stage2_carried")

    ev = evaluate_program_plan(plan, op, compiled_profile, ctx)
    l2 = ev.composition.l2

    assert set(l2.output_l2_warm_bytes.keys()) == {"OutProj"}
    assert l2.output_l2_warm_bytes["OutProj"] == 128 * 1024
    for forbidden_input in ("ActIn", "PackedW", "GroupScale"):
        assert forbidden_input not in l2.output_l2_warm_bytes

    surv_by_id = {r.allocation_id: r for r in l2.surviving_regions}
    assert set(surv_by_id.keys()) == {"ActIn", "PackedW", "GroupScale", "OutProj"}
    for in_name in ("ActIn", "PackedW", "GroupScale"):
        assert surv_by_id[in_name].region_desc["role"] == "input"
        assert surv_by_id[in_name].survival_status == "newly_resident_input"
    assert surv_by_id["OutProj"].region_desc["role"] == "output"
    assert surv_by_id["OutProj"].survival_status == "newly_resident_output"


def test_7_cache_poisoning_attack_mutating_returned_reports_and_memo_entries(
    compiled_profile: CompiledProfile,
) -> None:
    """Astra Attack 7: Mutating returned report dicts/lists or `ProfileMemoStore` values NEVER corrupts subsequent calls."""
    op = OperatorSpec(
        operator_id="memo_poison_op",
        family="contraction",
        tensors=(
            TensorSpec("A", (256, 1024), "bf16", is_input=True, is_output=False),
            TensorSpec("C", (256, 1024), "bf16", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
    )
    grid = _simple_grid(128, 128)
    lv = _simple_lv()
    b_sz = 256 * 1024 * 2
    ph = LoopPhase(
        "p_poison",
        4,
        (InstructionGroup("fma0", "fma", 32.0, "lane_step", "fp32", 4),),
        (
            MemoryAccess("rd_a", "A", "read", 2, 16, "contiguous", 64, unique_bytes=b_sz, allocated_bytes=b_sz, issued_bytes_per_cta=b_sz // 128, issued_byte_scope="per_cta_per_phase", allocation_ownership="input"),
            MemoryAccess("wr_c", "C", "write", 2, 16, "contiguous", 64, unique_bytes=b_sz, allocated_bytes=b_sz, issued_bytes_per_cta=b_sz // 128, issued_byte_scope="per_cta_per_phase", allocation_ownership="output"),
        ),
    )
    plan = ProgramPlan("plan_poison", op.operator_id, "tiled", (KernelPlan("k0", "single", grid, lv, loop_phases=(ph,)),))
    ctx = ExecutionContext("ctx_poison", timing_mode="stream_amortized", cache_protocol="rotate_all")

    score = evaluate_numeric(plan, op, compiled_profile, ctx)
    report1 = materialize_report(plan, score, op, compiled_profile, ctx)
    orig_phase_us = float(report1["phase_breakdowns"][0]["time_us"])
    orig_ksched_phase_us = float(report1["kernel_schedules"][0]["phases"][0]["time_us"])
    orig_blocks = int(report1["residency_by_kernel"]["k0"]["effective_blocks_per_cu"])
    assert orig_phase_us > 0.0

    # Aggressive in-place cache poisoning mutations across every nested container in report1
    report1["phase_breakdowns"][0]["time_us"] = 123456.0
    report1["phase_breakdowns"][0]["memory_paths"].append("poisoned_path")
    report1["kernel_schedules"][0]["phases"][0]["time_us"] = 123456.0
    report1["kernel_schedules"][0]["phases"][0]["time_ns"] = 123456000.0
    report1["residency_by_kernel"]["k0"]["effective_blocks_per_cu"] = 999
    report1["output_ready_phase_ids"]["C"] = "poisoned_phase"

    # Re-materializing from the SAME score AND running fresh predict_program_plan must both be 100% uncorrupted!
    report2 = materialize_report(plan, score, op, compiled_profile, ctx)
    report3 = predict_program_plan(plan, op, compiled_profile, ctx)

    for rep in (report2, report3):
        assert math.isclose(float(rep["phase_breakdowns"][0]["time_us"]), orig_phase_us, rel_tol=1e-12)
        assert "poisoned_path" not in rep["phase_breakdowns"][0]["memory_paths"]
        assert math.isclose(float(rep["kernel_schedules"][0]["phases"][0]["time_us"]), orig_ksched_phase_us, rel_tol=1e-12)
        assert int(rep["residency_by_kernel"]["k0"]["effective_blocks_per_cu"]) == orig_blocks
        assert rep["output_ready_phase_ids"]["C"] == "p_poison"

    # Direct `ProfileMemoStore` immutability check: mutating put-input OR get-output never affects stored value
    store = ProfileMemoStore()
    src_payload = {"nested": {"time_us": 7.5}, "items": [1, 2, 3]}
    returned_put = store.put(store.phase_schedule, ("k", 1), src_payload)
    src_payload["nested"]["time_us"] = 999.0
    returned_put["nested"]["time_us"] = 888.0
    returned_put["items"].append(99)

    fetched1 = store.get(store.phase_schedule, ("k", 1))
    assert fetched1 == {"nested": {"time_us": 7.5}, "items": [1, 2, 3]}
    fetched1["nested"]["time_us"] = -1.0
    assert store.get(store.phase_schedule, ("k", 1)) == {"nested": {"time_us": 7.5}, "items": [1, 2, 3]}


def test_8_stale_context_plan_profile_operator_and_mode_rejected_in_materialize_report(
    hw_profile: HardwareProfile,
    compiled_profile: CompiledProfile,
) -> None:
    """Astra Attack 8: Passing a cold `NumericPlanScore` to `materialize_report(..., warm_ctx)` (or mismatched plan,
    operator, profile, or realization mode) raises `ValueError` immediately.
    """
    four_mib = 4 * MIB
    op = OperatorSpec(
        operator_id="stale_guard_op",
        family="contraction",
        tensors=(
            TensorSpec("A", (1024, 1024), "fp32", is_input=True, is_output=False),
            TensorSpec("C", (1024, 1024), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    grid = _simple_grid(256, 256)
    lv = _simple_lv()
    ph = LoopPhase(
        "p0",
        1,
        (InstructionGroup("fma0", "fma", 16.0, "lane_step", "fp32", 2),),
        (
            MemoryAccess("rd_a", "A", "read", 4, 16, "contiguous", 64, unique_bytes=four_mib, allocated_bytes=four_mib, issued_bytes_per_cta=four_mib // 256, issued_byte_scope="per_cta_per_phase", allocation_ownership="input"),
            MemoryAccess("wr_c", "C", "write", 4, 16, "contiguous", 64, unique_bytes=four_mib, allocated_bytes=four_mib, issued_bytes_per_cta=four_mib // 256, issued_byte_scope="per_cta_per_phase", allocation_ownership="output"),
        ),
    )
    plan = ProgramPlan("plan_a", op.operator_id, "s0", (KernelPlan("k0", "single", grid, lv, loop_phases=(ph,)),))

    cold_ctx = ExecutionContext("ctx_sg", cache_protocol="stage2_carried", input_l2_warm_bytes={})
    warm_ctx = ExecutionContext("ctx_sg", cache_protocol="stage2_carried", input_l2_warm_bytes={"A": four_mib})

    cold_score = evaluate_numeric(plan, op, compiled_profile, cold_ctx)
    warm_score = evaluate_numeric(plan, op, compiled_profile, warm_ctx)
    assert warm_score.T_body_us < cold_score.T_body_us

    # 1. Cold score passed to warm request -> ValueError!
    with pytest.raises(ValueError, match="context_digest"):
        materialize_report(plan, cold_score, op, compiled_profile, warm_ctx)

    # 2. Different plan passed with cold_score -> ValueError!
    other_plan = replace(plan, plan_id="plan_b")
    with pytest.raises(ValueError, match="plan_digest"):
        materialize_report(other_plan, cold_score, op, compiled_profile, cold_ctx)

    # 3. Different operator binding passed with cold_score -> ValueError!
    other_op = replace(op, compulsory_flops=123456)
    with pytest.raises(ValueError, match="operator_digest"):
        materialize_report(plan, cold_score, other_op, compiled_profile, cold_ctx)

    # 4. Different hardware profile passed with cold_score -> ValueError!
    raw_hw2 = copy.deepcopy(hw_profile.to_dict())
    raw_hw2["profile_id"] = "other-profile-digest"
    raw_hw2["core"]["compute_unit_count"]["value"] = 80
    comp2 = compile_profile(HardwareProfile.from_dict(raw_hw2))
    with pytest.raises(ValueError, match="profile_digest"):
        materialize_report(plan, cold_score, op, comp2, cold_ctx)

    # 5. Diagnostic score passed to default blind `materialize_report` -> ValueError!
    diag_score = evaluate_numeric(
        plan,
        op,
        compiled_profile,
        cold_ctx,
        compiled_resources_by_kernel={"k0": {"vector_regs": 32, "scalar_regs": 24}},
    )
    with pytest.raises(ValueError, match="realization_mode"):
        materialize_report(plan, diag_score, op, compiled_profile, cold_ctx)


def test_9_two_kernel_dispatch_dominated_pure_timeline_has_zero_overlap(
    compiled_profile: CompiledProfile,
) -> None:
    """Astra Attack 9: Two-kernel dispatch-dominated plan enforces `end(K_0) <= start(K_1)` across ALL timing modes
    (no `-3.2 us` launch-floor double-subtraction in `pure_kernel` mode!).
    """
    op = OperatorSpec(
        operator_id="two_kernel_dispatch_op",
        family="contraction",
        tensors=(
            TensorSpec("X", (64, 64), "fp32", is_input=True, is_output=False),
            TensorSpec("Y", (64, 64), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    # 4096 launched CTAs with only 64 productive CTAs -> grid dispatch dominates tiny net_body_ns!
    grid_disp = GridPlan((4096, 1, 1), 256, (64,), productive_ctas=64)
    grid_k1 = GridPlan((64, 1, 1), 128, (64,), productive_ctas=64)
    lv = _simple_lv()
    b_sz = 64 * 64 * 4

    ph0 = LoopPhase(
        "k0_tiny_phase",
        1,
        (InstructionGroup("fma0", "fma", 4.0, "lane_step", "fp32", 1),),
        (MemoryAccess("rd_x", "X", "read", 4, 16, "contiguous", 64, unique_bytes=b_sz, allocated_bytes=b_sz, issued_bytes_per_cta=b_sz // 64, issued_byte_scope="per_cta_per_phase", allocation_ownership="input"),),
    )
    ph1 = LoopPhase(
        "k1_epilogue_phase",
        1,
        (InstructionGroup("fma1", "fma", 4.0, "lane_step", "fp32", 1),),
        (MemoryAccess("wr_y", "Y", "write", 4, 16, "contiguous", 64, unique_bytes=b_sz, allocated_bytes=b_sz, issued_bytes_per_cta=b_sz // 64, issued_byte_scope="per_cta_per_phase", allocation_ownership="output"),),
    )
    k0 = KernelPlan("k0", "main", grid_disp, lv, loop_phases=(ph0,))
    k1 = KernelPlan("k1", "merge", grid_k1, lv, loop_phases=(ph1,))
    plan = ProgramPlan("plan_2k_disp", op.operator_id, "split_2k", (k0, k1))

    for t_mode in ("pure_kernel", "stream_amortized", "standalone_event", "graph_replay"):
        ctx = ExecutionContext(f"ctx_{t_mode}", timing_mode=t_mode, cache_protocol="rotate_all")
        rep = predict_program_plan(plan, op, compiled_profile, ctx)
        ks0 = rep["kernel_schedules"][0]
        k0_pure_us = float(ks0["kernel_pure_us"])
        assert k0_pure_us > 5.0  # Dispatch-dominated pure kernel duration (~10+ us)

        phases = rep["composition"].phases
        k0_vecs = [pv for pv in phases if pv.kernel_id == "k0"]
        k1_vecs = [pv for pv in phases if pv.kernel_id == "k1"]
        assert k0_vecs and k1_vecs

        k0_device_end_us = max(k0_vecs[-1].end_us, k0_vecs[0].start_us + k0_pure_us)
        k1_start_us = k1_vecs[0].start_us
        assert k1_start_us >= k0_device_end_us - 1e-12, (
            f"Timeline overlap in timing_mode={t_mode!r}: k1_start_us={k1_start_us} < k0_end_us={k0_device_end_us}"
        )
        assert math.isclose(k1_start_us, k0_pure_us, rel_tol=1e-12)


def test_10_cross_clock_fallback_prohibited_when_device_launch_floor_missing(
    hw_profile: HardwareProfile,
) -> None:
    """Astra Attack 10: Profile missing `*_device_us` (having only `*_enqueue_us` / `*_wall_us`) leaves
    `compiled.batched64_device_us is None` and `compiled.isolated_device_us is None` (zero cross-clock fallback!).
    """
    raw = copy.deepcopy(hw_profile.to_dict())
    raw["profile_id"] = "host-and-wall-clocks-only-profile"
    lf_val = raw["core"]["launch_floor"]["value"]
    for dev_key in (
        "empty_batched64_device_us",
        "minimal_batched64_device_us",
        "batched64_device_us",
        "empty_isolated_device_us",
        "minimal_isolated_device_us",
        "isolated_device_us",
    ):
        lf_val.pop(dev_key, None)
    # Host enqueue & wall clocks remain present — must NEVER be used as device-event timings!
    assert lf_val["empty_batched64_enqueue_us"] > 0.0
    assert lf_val["empty_isolated_wall_us"] > 0.0

    comp_no_dev = compile_profile(HardwareProfile.from_dict(raw))
    assert comp_no_dev.batched64_device_us is None
    assert comp_no_dev.isolated_device_us is None
    assert comp_no_dev.standalone_delta_us is None
    assert comp_no_dev.launch_floor_available is False

    op = OperatorSpec(
        operator_id="clock_check_op",
        family="parallel",
        tensors=(
            TensorSpec("X", (256,), "fp32", is_input=True, is_output=False),
            TensorSpec("Y", (256,), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    grid = _simple_grid(4, 64)
    lv = _simple_lv()
    ph = LoopPhase(
        "p0",
        1,
        (InstructionGroup("fma0", "fma", 4.0, "lane_step", "fp32", 1),),
        (
            MemoryAccess("rd_x", "X", "read", 4, 4, "contiguous", 64, unique_bytes=1024, allocated_bytes=1024, issued_bytes_per_cta=256, issued_byte_scope="per_cta_per_phase", allocation_ownership="input"),
            MemoryAccess("wr_y", "Y", "write", 4, 4, "contiguous", 64, unique_bytes=1024, allocated_bytes=1024, issued_bytes_per_cta=256, issued_byte_scope="per_cta_per_phase", allocation_ownership="output"),
        ),
    )
    plan = ProgramPlan("p_clk", op.operator_id, "s", (KernelPlan("k0", "single", grid, lv, loop_phases=(ph,)),))

    # Stream & standalone modes require device-event launch floor -> unsupported (never fabricated from host/wall!)
    for bad_mode in ("stream_amortized", "standalone_event"):
        res_unsup = simulate(op, comp_no_dev, ExecutionContext(f"c_{bad_mode}", timing_mode=bad_mode), candidate_plans=(plan,))
        assert res_unsup.support_status == "unsupported"
        assert res_unsup.T_hw_attainable_us is None
        assert res_unsup.composition is not None
        assert res_unsup.composition.timing.T_stream_chained_us is None
        assert res_unsup.composition.timing.T_standalone_event_us is None


def test_11_unverified_graph_metadata_rejected_and_graph_segments_not_equated_to_kernels(
    hw_profile: HardwareProfile,
) -> None:
    """Astra Attack 11: Graph metadata lacking `status='measured'`, `support='supported'`,
    `stateful_verified=True`, or non-empty `rows` leaves `compiled.graph_replay_model is None` and `graph_segments is None`.
    """
    invalid_graph_payloads = [
        # Missing status="measured" (defaulting prohibited!)
        {
            "support": "supported",
            "stateful_verified": True,
            "rows": [{"node_count": 1, "delta_replay_us": 1.2}],
        },
        # status="documented" / "inferred" instead of "measured"
        {
            "status": "documented",
            "support": "supported",
            "stateful_verified": True,
            "rows": [{"node_count": 1, "delta_replay_us": 1.2}],
        },
        # Missing stateful_verified=True
        {
            "status": "measured",
            "support": "supported",
            "stateful_verified": False,
            "rows": [{"node_count": 1, "delta_replay_us": 1.2}],
        },
        # Empty rows
        {
            "status": "measured",
            "support": "supported",
            "stateful_verified": True,
            "rows": [],
        },
        # Missing support="supported"
        {
            "status": "measured",
            "stateful_verified": True,
            "rows": [{"node_count": 1, "delta_replay_us": 1.2}],
        },
    ]

    op = OperatorSpec(
        operator_id="graph_guard_op",
        family="parallel",
        tensors=(
            TensorSpec("X", (1024,), "fp32", is_input=True, is_output=False),
            TensorSpec("Y", (1024,), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    grid = _simple_grid(16, 64)
    lv = _simple_lv()
    ph = LoopPhase(
        "p0",
        1,
        (InstructionGroup("fma0", "fma", 4.0, "lane_step", "fp32", 1),),
        (
            MemoryAccess("rd_x", "X", "read", 4, 4, "contiguous", 64, unique_bytes=4096, allocated_bytes=4096, issued_bytes_per_cta=256, issued_byte_scope="per_cta_per_phase", allocation_ownership="input"),
            MemoryAccess("wr_y", "Y", "write", 4, 4, "contiguous", 64, unique_bytes=4096, allocated_bytes=4096, issued_bytes_per_cta=256, issued_byte_scope="per_cta_per_phase", allocation_ownership="output"),
        ),
    )
    plan_2k = ProgramPlan(
        "p_2k_graph",
        op.operator_id,
        "s2",
        (
            KernelPlan("k0", "primary", grid, lv, loop_phases=(ph,)),
            KernelPlan("k1", "secondary", grid, lv, loop_phases=(replace(ph, phase_id="p1"),)),
        ),
    )
    ctx_graph = ExecutionContext("ctx_gr", timing_mode="graph_replay", cache_protocol="rotate_all")

    for idx, bad_gr in enumerate(invalid_graph_payloads):
        raw = copy.deepcopy(hw_profile.to_dict())
        raw["profile_id"] = f"bad-graph-profile-{idx}"
        raw["core"]["launch_floor"]["value"]["graph_replay"] = bad_gr
        comp_bad = compile_profile(HardwareProfile.from_dict(raw))
        assert comp_bad.graph_replay_model is None

        ev = evaluate_program_plan(plan_2k, op, comp_bad, ctx_graph)
        assert ev.composition.timing.T_graph_replay_us is None
        assert ev.composition.timing.graph_coverage == "unmeasured_graph_replay"
        assert ev.composition.timing.graph_segments is None


def test_12_reversed_string_and_mixed_temporary_allocation_intervals_raise_value_error_and_readiness_disambiguates(
    compiled_profile: CompiledProfile,
) -> None:
    """Astra Attack 12: Reversed string/mixed `TemporaryAllocation` intervals raise `ValueError`,
    and colliding phase names across kernels preserve full `(device_id, kernel_id, phase_id, version)` readiness.
    """
    op = OperatorSpec(
        operator_id="event_and_readiness_op",
        family="contraction",
        tensors=(
            TensorSpec("X", (64, 256), "fp32", is_input=True, is_output=False),
            TensorSpec("Y1", (64, 256), "fp32", is_input=False, is_output=True),
            TensorSpec("Y2", (64, 256), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    grid = _simple_grid(64, 128)
    lv = _simple_lv()
    b_sz = 64 * 256 * 4

    # Deliberately give BOTH k0 and k1 the EXACT SAME phase_id "epilogue"!
    k0_main = LoopPhase(
        "main",
        1,
        (InstructionGroup("fma0", "fma", 8.0, "lane_step", "fp32", 2),),
        (MemoryAccess("rd_x", "X", "read", 4, 16, "contiguous", 64, unique_bytes=b_sz, allocated_bytes=b_sz, issued_bytes_per_cta=b_sz // 64, issued_byte_scope="per_cta_per_phase", allocation_ownership="input"),),
    )
    k0_epi = LoopPhase(
        "epilogue",
        1,
        (),
        (MemoryAccess("wr_y1", "Y1", "write", 4, 16, "contiguous", 64, unique_bytes=b_sz, allocated_bytes=b_sz, issued_bytes_per_cta=b_sz // 64, issued_byte_scope="per_cta_per_phase", allocation_ownership="output"),),
    )
    k1_epi = LoopPhase(
        "epilogue",
        1,
        (),
        (MemoryAccess("wr_y2", "Y2", "write", 4, 16, "contiguous", 64, unique_bytes=b_sz, allocated_bytes=b_sz, issued_bytes_per_cta=b_sz // 64, issued_byte_scope="per_cta_per_phase", allocation_ownership="output"),),
    )
    kp0 = KernelPlan("k0", "primary", grid, lv, loop_phases=(k0_main,), epilogue_phases=(k0_epi,), produced_tensors=("Y1",))
    kp1 = KernelPlan("k1", "secondary", grid, lv, epilogue_phases=(k1_epi,), produced_tensors=("Y2",))
    base_plan = ProgramPlan("plan_collide_epi", op.operator_id, "two_stage", (kp0, kp1))

    # 1. Reversed string / mixed intervals MUST raise ValueError (NEVER collapse silently to 0!)
    reversed_allocs = [
        TemporaryAllocation("rev_k", "gpu:0", 4096, "reg0", "k1:start", "k0:start"),
        TemporaryAllocation("rev_end_start", "gpu:0", 4096, "reg0", "end", "start"),
        TemporaryAllocation("rev_step_str", "gpu:0", 4096, "reg0", "step_5", "step_2"),
        TemporaryAllocation("rev_mixed_int_str", "gpu:0", 4096, "reg0", 3, "step_1"),
        TemporaryAllocation("rev_mixed_str_int", "gpu:0", 4096, "reg0", "k1:end", 0),
    ]
    for bad_ta in reversed_allocs:
        bad_plan = replace(base_plan, temporary_allocations=(bad_ta,))
        with pytest.raises(ValueError, match="Reversed TemporaryAllocation interval"):
            compute_peak_workspace_liveness(bad_plan, op)
        with pytest.raises(ValueError, match="Reversed TemporaryAllocation interval"):
            resolve_temporary_allocation_intervals((bad_ta,), plan=bad_plan)

    # Unrecognized bogus event string on a plan must also raise ValueError
    bogus_ta = TemporaryAllocation("bogus", "gpu:0", 4096, "reg0", "nonexistent_phase_xyz", "end")
    with pytest.raises(ValueError, match="Unrecognized TemporaryAllocation event"):
        compute_peak_workspace_liveness(replace(base_plan, temporary_allocations=(bogus_ta,)), op)

    # 2. Colliding phase_id "epilogue" across k0 and k1 preserves kernel identity & full readiness tuple!
    ctx = ExecutionContext("ctx_rd", cache_protocol="rotate_all")
    rep = predict_program_plan(base_plan, op, compiled_profile, ctx)
    sim = simulate(op, compiled_profile, ctx, candidate_plans=(base_plan,))

    guar_map = {g.tensor_name: g.ready_phase_id for g in sim.output_guarantees}
    assert guar_map == {"Y1": "k0:epilogue", "Y2": "k1:epilogue"}

    ev_y1 = rep["output_readiness_events"]["Y1"]
    ev_y2 = rep["output_readiness_events"]["Y2"]
    assert (ev_y1["device_id"], ev_y1["kernel_id"], ev_y1["phase_id"], ev_y1["version"]) == ("gpu:0", "k0", "epilogue", 1)
    assert (ev_y2["device_id"], ev_y2["kernel_id"], ev_y2["phase_id"], ev_y2["version"]) == ("gpu:0", "k1", "epilogue", 1)


def test_13_cohort_compression_disabled_under_active_cache_transition_and_partition_w_frozen_baseline_preserved(
    hw_profile: HardwareProfile,
    compiled_profile: CompiledProfile,
) -> None:
    """Verify cohort compression disables when `L2CacheState` changes across cohorts AND all 154 Partition W
    blind predictions match frozen `partition_w_blind_predictions.json` within `<= 1e-12`.
    """
    # 1. Active incoming warm L2 state disables `_is_interior_shift_invariant`
    ctas_5c = 5 * 208
    grid_5c = GridPlan((ctas_5c, 1, 1), 256, (ctas_5c,), productive_ctas=ctas_5c, residency_limit=2)
    lv = _simple_lv()
    res = evaluate_residency(grid_5c, lv, compiled_profile.hw)
    acc_r = MemoryAccess(
        "rd_warm_5c",
        "A",
        "read",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=4 * MIB,
        allocated_bytes=4 * MIB,
        issued_bytes_per_cta=(4 * MIB) // ctas_5c,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="input",
    )
    ctx_warm = ExecutionContext("ctx_5c_warm", cache_protocol="stage2_carried", input_l2_warm_bytes={"A": 2 * MIB})
    cs_init = build_initial_l2_cache_state(ctx_warm, compiled_profile, accesses=(acc_r,))
    mem_est, cohort_cb, _ = prepare_phase_memory_service(
        (acc_r,),
        grid_5c,
        res,
        compiled_profile,
        ctx_warm,
        iterations=1,
        cache_state=cs_init,
    )
    assert getattr(cohort_cb, "_is_interior_shift_invariant") is False

    ph_5c = LoopPhase("p_5c_warm", 1, (InstructionGroup("fma0", "fma", 8.0, "lane_step", "fp32", 2),), (acc_r,))
    comp_est = estimate_phase_compute_service(ph_5c, grid_5c, 2, compiled_profile.hw)
    sched = schedule_loop_phase(ph_5c, comp_est, mem_est, grid_5c, 2, compiled_profile, cohort_memory_estimator=cohort_cb)
    assert sched["cohorts"] == 5
    # Uncompressed evaluation produces 5 individual slices of repetition_count == 1
    assert len(sched["compressed_cohort_slices"]) == 5
    assert all(sl["repetition_count"] == 1 for sl in sched["compressed_cohort_slices"])

    # 2. 100% Partition W frozen baseline regression check (`<= 1e-12` across all 154 plans!)
    assert BLIND_MANIFEST_PATH.is_file() and BLIND_PREDS_PATH.is_file()
    blind = json.loads(BLIND_MANIFEST_PATH.read_text(encoding="utf-8"))
    frozen_preds = json.loads(BLIND_PREDS_PATH.read_text(encoding="utf-8"))
    pred_map = (
        frozen_preds["programs"]
        if isinstance(frozen_preds.get("programs"), dict)
        else {p["opaque_id"]: p for p in frozen_preds["programs"]}
    )

    checked = 0
    max_rel_diff = 0.0
    for case_entry in blind["cases"]:
        op = OperatorSpec.from_dict(case_entry["operator_spec"])
        ctx = ExecutionContext.from_dict(case_entry["execution_context"])
        for cand_entry in case_entry["candidates"]:
            plan = ProgramPlan.from_dict(cand_entry["program_plan"])
            out = predict_program_plan(plan, op, compiled_profile, ctx)
            ref = pred_map[cand_entry["opaque_id"]]
            for k_metric in ("T_body_us", "T_full_us"):
                rel = abs(float(out[k_metric]) - float(ref[k_metric])) / max(1e-12, abs(float(ref[k_metric])))
                max_rel_diff = max(max_rel_diff, rel)
                assert rel <= 1e-12, f"Partition W drift on {cand_entry['opaque_id']} {k_metric}: {out[k_metric]} vs {ref[k_metric]}"
            checked += 1

    assert checked == 154
    assert max_rel_diff <= 1e-12


def test_14_bypass_read_repeated_16x_never_gets_within_launch_cache_reuse(
    compiled_profile: CompiledProfile,
) -> None:
    """Astra R2.5 Section 1.6 Bug 1: A 4 MiB bypass read repeated 16 times MUST report 64 MiB requested, 64 MiB HBM, 0 hits."""
    four_mib = 4 * MIB
    sixty_four_mib = 64 * MIB
    grid = _simple_grid(64, 128)
    lv = _simple_lv()
    op = OperatorSpec(
        operator_id="bypass_16x_op",
        family="contraction",
        tensors=(
            TensorSpec("X", (four_mib // 4,), "fp32", is_input=True, is_output=False),
            TensorSpec("Y", (4096 // 4,), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    for pol in ("bypass", "streaming", "uncached", "nocache", "cs", "cg"):
        acc_byp = MemoryAccess(
            f"rd_byp_{pol}",
            "X",
            "read",
            4,
            16,
            "contiguous",
            64,
            unique_bytes=four_mib,
            allocated_bytes=four_mib,
            issued_bytes_per_cta=four_mib // 64,
            issued_byte_scope="per_cta_per_iteration",
            cache_policy=pol,
            allocation_ownership="input",
        )
        ph = LoopPhase(
            "p_byp16",
            16,
            (InstructionGroup("fma0", "fma", 16.0, "lane_step", "fp32", 2),),
            (acc_byp,),
        )
        plan = ProgramPlan(f"plan_byp_{pol}", op.operator_id, "s1", (KernelPlan("k0", "single", grid, lv, loop_phases=(ph,)),))
        ctx = ExecutionContext(f"ctx_byp_{pol}", cache_protocol="stage2_carried")
        cs0 = build_initial_l2_cache_state(ctx, compiled_profile, op=op, plan=plan)
        _, ph_dem = transition_l2_cache_state(cs0, (acc_byp,), grid, compiled_profile, ctx, iterations=16)
        acd = ph_dem.by_access_id[acc_byp.access_id]
        assert acd.x_r_full == float(sixty_four_mib)
        assert acd.hbm_r_full == float(sixty_four_mib)
        assert acd.l2_hit_r_full == 0.0

        score = evaluate_numeric(plan, op, compiled_profile, ctx)
        assert score.hbm_read_bytes == sixty_four_mib


def test_15_aligned_4byte_scalar_loaded_twice_charges_128b_cold_sector_fill_plus_128b_l2_hit(
    compiled_profile: CompiledProfile,
) -> None:
    """Astra R2.5 Section 1.6 Bug 2: Aligned 4-byte scalar loaded twice touches ONE 128B sector twice:
    256 B sector requests, 128 B cold sector fill + 128 B L2 hit (NEVER 4 B cold fill!).
    """
    read_sec = int(compiled_profile.read_sector_bytes or 128)
    assert read_sec == 128
    grid_1 = _simple_grid(1, 64)
    lv = _simple_lv()
    op = OperatorSpec(
        operator_id="scalar_4b_op",
        family="pointwise",
        tensors=(
            TensorSpec("S", (1,), "fp32", is_input=True, is_output=False),
            TensorSpec("Out", (1,), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )

    # Case A: Single 1-lane access repeated across 2 iterations
    acc_1lane = MemoryAccess(
        "rd_scalar_1l",
        "S",
        "read",
        4,
        4,
        "contiguous",
        1,
        unique_bytes=4,
        allocated_bytes=4,
        issued_bytes_per_cta=4,
        issued_byte_scope="per_cta_per_iteration",
        allocation_ownership="input",
    )
    ctx = ExecutionContext("ctx_sc", cache_protocol="stage2_carried")
    cs0 = build_initial_l2_cache_state(ctx, compiled_profile, accesses=(acc_1lane,))
    _, dem_a = transition_l2_cache_state(cs0, (acc_1lane,), grid_1, compiled_profile, ctx, iterations=2)
    acd_a = dem_a.by_access_id["rd_scalar_1l"]
    assert acd_a.u_r_full == 8.0
    assert acd_a.x_r_full == 256.0
    assert acd_a.hbm_r_full == 128.0
    assert acd_a.l2_hit_r_full == 128.0

    # Case B: 64-lane wave broadcast of aligned 4-byte scalar repeated across 2 iterations
    acc_bcast = MemoryAccess(
        "rd_scalar_bcast",
        "S",
        "read",
        4,
        4,
        "broadcast",
        64,
        unique_bytes=4,
        allocated_bytes=4,
        issued_bytes_per_cta=256,
        issued_byte_scope="per_cta_per_iteration",
        allocation_ownership="input",
    )
    cs0_b = build_initial_l2_cache_state(ctx, compiled_profile, accesses=(acc_bcast,))
    _, dem_b = transition_l2_cache_state(cs0_b, (acc_bcast,), grid_1, compiled_profile, ctx, iterations=2)
    acd_b = dem_b.by_access_id["rd_scalar_bcast"]
    assert acd_b.x_r_full == 256.0
    assert acd_b.hbm_r_full == 128.0
    assert acd_b.l2_hit_r_full == 128.0

    # Case C: Two sequential single-load phases carrying L2CacheState across phases
    ph0 = LoopPhase("p0", 1, (InstructionGroup("fma0", "fma", 1.0, "lane_step", "fp32", 1),), (acc_1lane,))
    ph1 = LoopPhase("p1", 1, (InstructionGroup("fma1", "fma", 1.0, "lane_step", "fp32", 1),), (replace(acc_1lane, access_id="rd_scalar_p1"),))
    plan_2p = ProgramPlan("plan_scalar_2p", op.operator_id, "s1", (KernelPlan("k0", "single", grid_1, lv, loop_phases=(ph0, ph1)),))
    score_2p = evaluate_numeric(plan_2p, op, compiled_profile, ctx)
    assert score_2p.hbm_read_bytes == 128
    assert score_2p.l2_service_bytes == 256


def test_16_equal_recency_warm_inputs_alpha_renaming_invariance_a_vs_z(
    compiled_profile: CompiledProfile,
) -> None:
    """Astra R2.5 Section 1.6 Bug 3: Two 4 MiB warm inputs, then competing read, then first input:
    renaming `A` to `Z` MUST produce the EXACT SAME HBM traffic, L2 hits, and eviction bytes.
    """
    c_l2 = int(compiled_profile.l2_capacity_bytes or 16 * MIB)
    warm_each = c_l2 // 4  # 4 MiB on 16 MiB L2
    competing_bytes = c_l2 - warm_each  # 12 MiB -> 4 + 4 + 12 = 20 MiB > 16 MiB (4 MiB overflow!)
    grid = _simple_grid(64, 128)
    lv = _simple_lv()

    def _run_with_first_name(first_name: str) -> Tuple[int, int, int, int]:
        op = OperatorSpec(
            operator_id=f"alpha_inv_{first_name}",
            family="contraction",
            tensors=(
                TensorSpec(first_name, (warm_each // 4,), "fp32", is_input=True, is_output=False),
                TensorSpec("B", (warm_each // 4,), "fp32", is_input=True, is_output=False),
                TensorSpec("Comp", (competing_bytes // 4,), "fp32", is_input=True, is_output=False),
                TensorSpec("Out", (1024,), "fp32", is_input=False, is_output=True),
            ),
            numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
        )
        acc_comp = MemoryAccess(
            "rd_comp",
            "Comp",
            "read",
            4,
            16,
            "contiguous",
            64,
            unique_bytes=competing_bytes,
            allocated_bytes=competing_bytes,
            issued_bytes_per_cta=competing_bytes // 64,
            issued_byte_scope="per_cta_per_phase",
            allocation_ownership="input",
        )
        acc_first = MemoryAccess(
            "rd_first",
            first_name,
            "read",
            4,
            16,
            "contiguous",
            64,
            unique_bytes=warm_each,
            allocated_bytes=warm_each,
            issued_bytes_per_cta=warm_each // 64,
            issued_byte_scope="per_cta_per_phase",
            allocation_ownership="input",
        )
        p_comp = LoopPhase("p_comp", 1, (InstructionGroup("f0", "fma", 8.0, "lane_step", "fp32", 2),), (acc_comp,))
        p_first = LoopPhase("p_first", 1, (InstructionGroup("f1", "fma", 8.0, "lane_step", "fp32", 2),), (acc_first,))
        plan = ProgramPlan(f"plan_{first_name}", op.operator_id, "s1", (KernelPlan("k0", "single", grid, lv, loop_phases=(p_comp, p_first)),))
        ctx = ExecutionContext(
            f"ctx_{first_name}",
            cache_protocol="stage2_carried",
            input_l2_warm_bytes={first_name: warm_each, "B": warm_each},
        )
        ev = evaluate_program_plan(plan, op, compiled_profile, ctx)
        sc = evaluate_numeric(plan, op, compiled_profile, ctx)
        return (
            sc.hbm_read_bytes,
            ev.composition.l2.l2_eviction_bytes,
            ev.composition.l2.input_l2_warm_bytes_applied.get(first_name, 0),
            ev.composition.l2.cumulative_replacement_bytes or 0,
        )

    res_a = _run_with_first_name("A")
    res_z = _run_with_first_name("Z")
    assert res_a == res_z
    # Symmetric proportional eviction retains 2 MiB of first_name and 2 MiB of B -> 12 MiB + 2 MiB = 14 MiB HBM
    assert res_a[0] == competing_bytes + (warm_each // 2)
    assert res_a[2] == warm_each // 2


def test_17_physical_aliased_4kib_views_share_residency_and_non_evicted_overwrites_report_zero_dirty_writeback(
    compiled_profile: CompiledProfile,
) -> None:
    """Astra R2.5 Section 1.6 Bug 4:
    1) Two views of a shared 4 KiB physical allocation share one L2 entry (0 HBM when warm; 4 KiB HBM when cold).
    2) Twice-overwritten 4 MiB cacheable output inside 16 MiB L2 with NO eviction reports `dirty_writeback_bytes == 0`.
    """
    grid = _simple_grid(16, 64)
    lv = _simple_lv()
    four_kib = 4096

    ar_v1 = AccessRelation(
        allocation_id="view_1",
        storage_base="shared_phys_buf",
        tensor_shape=(1024,),
        tensor_strides_bits=(32,),
        element_bits=32,
        origin_bits=0,
        dim_axis_strides=((("i", 1),),),
        dim_window_extents=(64,),
    )
    ar_v2 = AccessRelation(
        allocation_id="view_2",
        storage_base="shared_phys_buf",
        tensor_shape=(512, 2),
        tensor_strides_bits=(64, 32),
        element_bits=32,
        origin_bits=0,
        dim_axis_strides=((("i", 1),), (("j", 1),)),
        dim_window_extents=(32, 2),
    )
    acc_v1 = MemoryAccess(
        "rd_v1",
        "view_1",
        "read",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=four_kib,
        allocated_bytes=four_kib,
        issued_bytes_per_cta=four_kib // 16,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="input",
        access_relation=ar_v1,
    )
    acc_v2 = MemoryAccess(
        "rd_v2",
        "view_2",
        "read",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=four_kib,
        allocated_bytes=four_kib,
        issued_bytes_per_cta=four_kib // 16,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="input",
        access_relation=ar_v2,
    )
    op_alias = OperatorSpec(
        operator_id="aliased_views_op",
        family="pointwise",
        tensors=(
            TensorSpec("view_1", (1024,), "fp32", is_input=True, is_output=False),
            TensorSpec("view_2", (512, 2), "fp32", is_input=True, is_output=False),
            TensorSpec("Out", (1024,), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    ph_alias = LoopPhase(
        "p_views",
        1,
        (InstructionGroup("f0", "fma", 4.0, "lane_step", "fp32", 1),),
        (acc_v1, acc_v2),
    )
    plan_alias = ProgramPlan("plan_aliased_4k", op_alias.operator_id, "s1", (KernelPlan("k0", "single", grid, lv, loop_phases=(ph_alias,)),))

    # 1a. Full physical warmth at entry -> 0 B HBM across both views!
    ctx_warm = ExecutionContext("ctx_warm_4k", cache_protocol="stage2_carried", input_l2_warm_bytes={"view_1": four_kib})
    ev_warm = evaluate_program_plan(plan_alias, op_alias, compiled_profile, ctx_warm)
    sc_warm = evaluate_numeric(plan_alias, op_alias, compiled_profile, ctx_warm)
    assert sc_warm.hbm_read_bytes == 0
    assert ev_warm.composition.l2.input_l2_warm_bytes_applied == {"shared_phys_buf": four_kib}

    # 1b. Cold entry -> first view fills 4 KiB once, second view hits L2 -> 4 KiB total HBM (NOT 8 KiB!)
    ctx_cold = ExecutionContext("ctx_cold_4k", cache_protocol="cold")
    sc_cold = evaluate_numeric(plan_alias, op_alias, compiled_profile, ctx_cold)
    assert sc_cold.hbm_read_bytes == four_kib

    # 2. Twice-overwritten 4 MiB output with NO eviction -> dirty_writeback_bytes == 0!
    four_mib = 4 * MIB
    grid_w = _simple_grid(64, 128)
    op_wb = OperatorSpec(
        operator_id="overwrite_2x_op",
        family="pointwise",
        tensors=(
            TensorSpec("X", (1024,), "fp32", is_input=True, is_output=False),
            TensorSpec("Out4M", (four_mib // 4,), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    for w_pol, expected_hbm_w_no_evict in (("write_back", 0), ("write_through", 2 * four_mib), ("default", 2 * four_mib)):
        wr1 = MemoryAccess(
            "wr1",
            "Out4M",
            "write",
            4,
            16,
            "contiguous",
            64,
            unique_bytes=four_mib,
            allocated_bytes=four_mib,
            issued_bytes_per_cta=four_mib // 64,
            issued_byte_scope="per_cta_per_phase",
            cache_policy=w_pol,
            allocation_ownership="output",
        )
        wr2 = replace(wr1, access_id="wr2")
        ph_w = LoopPhase("p_w2", 1, (), (wr1, wr2))
        plan_w = ProgramPlan(f"plan_w2_{w_pol}", op_wb.operator_id, "s1", (KernelPlan("k0", "single", grid_w, lv, loop_phases=(ph_w,)),))
        ctx_w = ExecutionContext(f"ctx_w2_{w_pol}", cache_protocol="stage2_carried")
        ev_w = evaluate_program_plan(plan_w, op_wb, compiled_profile, ctx_w)
        sc_w = evaluate_numeric(plan_w, op_wb, compiled_profile, ctx_w)
        assert ev_w.composition.l2.dirty_writeback_bytes == 0
        assert sc_w.hbm_write_bytes == expected_hbm_w_no_evict

    # Verify subsequent full-L2 eviction of twice-overwritten write_back output flushes 4 MiB ONCE (never 8 MiB!)
    c_l2 = int(compiled_profile.l2_capacity_bytes or 16 * MIB)
    wr_wb1 = MemoryAccess(
        "wr_wb1", "Out4M", "write", 4, 16, "contiguous", 64,
        unique_bytes=four_mib, allocated_bytes=four_mib, issued_bytes_per_cta=four_mib // 64,
        issued_byte_scope="per_cta_per_phase", cache_policy="write_back", allocation_ownership="output",
    )
    wr_wb2 = replace(wr_wb1, access_id="wr_wb2")
    rd_evict = MemoryAccess(
        "rd_evict", "BigIn", "read", 4, 16, "contiguous", 64,
        unique_bytes=2 * c_l2, allocated_bytes=2 * c_l2, issued_bytes_per_cta=(2 * c_l2) // 64,
        issued_byte_scope="per_cta_per_phase", allocation_ownership="input",
    )
    op_wb_ev = OperatorSpec(
        operator_id="overwrite_then_evict_op",
        family="pointwise",
        tensors=(
            TensorSpec("BigIn", ((2 * c_l2) // 4,), "fp32", is_input=True, is_output=False),
            TensorSpec("Out4M", (four_mib // 4,), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    plan_wb_ev = ProgramPlan(
        "plan_wb_ev",
        op_wb_ev.operator_id,
        "s1",
        (
            KernelPlan(
                "k0",
                "single",
                grid_w,
                lv,
                loop_phases=(
                    LoopPhase("p_stores", 1, (), (wr_wb1, wr_wb2)),
                    LoopPhase("p_evict", 1, (), (rd_evict,)),
                ),
            ),
        ),
    )
    ctx_ev = ExecutionContext("c_ev", cache_protocol="stage2_carried")
    ev_flushed = evaluate_program_plan(plan_wb_ev, op_wb_ev, compiled_profile, ctx_ev)
    sc_flushed = evaluate_numeric(plan_wb_ev, op_wb_ev, compiled_profile, ctx_ev)
    assert ev_flushed.composition.l2.dirty_writeback_bytes == four_mib
    assert sc_flushed.hbm_write_bytes == four_mib


def test_18_plan_digest_includes_realization_obligations_across_all_branches() -> None:
    """Astra R2.5 Section 1.3: Mutating `plan.realization_obligations` MUST change `_plan_digest(plan)` across
    1-kernel fast path, multi-kernel non-meta path, and metadata path.
    """
    grid = _simple_grid(16, 64)
    lv = _simple_lv()
    ph = LoopPhase("p0", 1, (InstructionGroup("f0", "fma", 4.0, "lane_step", "fp32", 1),), ())
    k0 = KernelPlan("k0", "primary", grid, lv, loop_phases=(ph,))
    k1 = KernelPlan("k1", "secondary", grid, lv, loop_phases=(ph,))

    obl_a = RealizationObligation(
        semantic_site_id="site_0",
        statement_index=0,
        result_name="Out",
        required_domain_points=1024,
        required_reduction_points=64,
        input_tensor_names=("X",),
        physical_kernel_ids=("k0",),
        physical_phase_ids=("p0",),
        expected_combine_op="add",
        expected_min_compute_ops=65536.0,
    )
    obl_b = replace(obl_a, required_reduction_points=128, expected_min_compute_ops=131072.0)

    for base_plan in (
        ProgramPlan("p_1k", "op0", "s1", (k0,)),
        ProgramPlan("p_2k", "op0", "s2", (k0, k1)),
        ProgramPlan("p_meta", "op0", "s1", (k0,), metadata={"tag": "v1"}),
    ):
        d_none = _plan_digest(base_plan)
        d_a = _plan_digest(replace(base_plan, realization_obligations=(obl_a,)))
        d_b = _plan_digest(replace(base_plan, realization_obligations=(obl_b,)))
        assert len({d_none, d_a, d_b}) == 3

