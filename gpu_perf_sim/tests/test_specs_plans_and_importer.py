"""Unit tests for op_sim/specs.py, op_sim/plans.py, and Partition W sanitized regression importer."""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path

import pytest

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
import gpu_perf_sim.op_sim.specs as specs_mod
from gpu_perf_sim.op_sim.specs import (
    SUPPORTED_TIMING_MODES,
    BoundCertificate,
    BoundTerm,
    CommOccupancy,
    CompositionRecord,
    EvaluatedProgramPlan,
    ExecutionContext,
    L2CacheInterface,
    L2ResidentRegion,
    NumericalContract,
    OperatorResult,
    OperatorSpec,
    PhaseResourceVector,
    PlanSummary,
    ResourceSummary,
    TemporaryAllocation,
    TensorGuarantee,
    TensorRequirement,
    TensorSpec,
    TimingBoundaries,
)
from gpu_perf_sim.validation.regression.partition_w_importer import (
    DEFAULT_MANIFEST_OUT_DIR,
    DEFAULT_V3_FROZEN_MANIFEST_PATH,
    DEFAULT_V3_LIVE_RESULTS_PATH,
    DEFAULT_V3_REPO_ROOT,
    audit_blind_manifest_zero_leakage,
    import_partition_w_corpus,
    write_partition_w_manifests,
)


def test_specs_dataclasses_and_all_families() -> None:
    t_in = TensorSpec("X", (16, 128), "bf16", is_input=True, is_output=False)
    t_state = TensorSpec(
        "State",
        (16, 64, 64),
        "fp32",
        is_input=True,
        is_output=True,
        is_persistent_state=True,
    )
    t_strided = TensorSpec(
        "KV",
        (8, 4, 64),
        "fp16",
        strides=(1024, 128, 1),
        layout="strided",
        alignment_bytes=128,
        is_input=False,
        is_output=True,
    )
    assert t_in.element_bits == 16
    assert t_in.logical_bytes == 16 * 128 * 2
    assert t_strided.address_span_bytes > t_strided.logical_bytes
    assert TensorSpec.from_dict(t_strided.to_dict()) == t_strided

    nc = NumericalContract("bf16", "fp32", "bf16", allow_tf32=False, require_deterministic_reduction=True)
    assert NumericalContract.from_dict(nc.to_dict()) == nc

    ctx_stream = ExecutionContext("ctx_0", timing_mode="stream_amortized", cache_protocol="rotate_all")
    ctx_event = ExecutionContext(
        "ctx_1",
        timing_mode="standalone_event",
        cache_protocol="warm_single",
        workspace_limit_bytes=16 * 1024 * 1024,
        batch_amortize_hint=16,
        input_l2_warm_bytes={"X": 4096, "State": 65536},
    )
    ctx_pure = ExecutionContext("ctx_pure", timing_mode="pure_kernel")
    ctx_graph = ExecutionContext("ctx_graph", timing_mode="graph_replay")
    assert set(SUPPORTED_TIMING_MODES) == {
        "pure_kernel",
        "stream_amortized",
        "graph_replay",
        "standalone_event",
    }
    assert ExecutionContext.from_dict(ctx_stream.to_dict()) == ctx_stream
    assert ExecutionContext.from_dict(ctx_event.to_dict()) == ctx_event
    assert ExecutionContext.from_dict(ctx_pure.to_dict()) == ctx_pure
    assert ExecutionContext.from_dict(ctx_graph.to_dict()) == ctx_graph
    assert ctx_event.input_l2_warm_bytes == {"X": 4096, "State": 65536}

    with pytest.raises(ValueError):
        ExecutionContext("bad_ctx", timing_mode="invalid_mode")
    with pytest.raises(ValueError):
        ExecutionContext("bad_warm", input_l2_warm_bytes={"X": -1})

    # Closed 11-family SUPPORTED_OPERATOR_FAMILIES enum was removed in R0; family is now an open string
    assert not hasattr(specs_mod, "SUPPORTED_OPERATOR_FAMILIES")

    default_fam_spec = OperatorSpec(
        operator_id="op_default_generic",
        tensors=(t_in, t_strided),
        numerical_contract=nc,
    )
    assert default_fam_spec.family == "generic"
    assert OperatorSpec.from_dict(default_fam_spec.to_dict()) == default_fam_spec

    for fam in (
        "generic",
        "contraction",
        "reduction",
        "collective",
        "arbitrary_math_expression_v2",
    ):
        spec = OperatorSpec(
            operator_id=f"op_{fam}",
            family=fam,
            tensors=(t_in, t_state, t_strided),
            params={"alpha": 1.0},
            numerical_contract=nc,
            compulsory_flops=4096,
            compulsory_read_bytes=t_in.logical_bytes,
            compulsory_write_bytes=t_strided.logical_bytes,
        )
        assert len(spec.inputs) == 2
        assert len(spec.outputs) == 2
        assert len(spec.persistent_states) == 1
        assert OperatorSpec.from_dict(spec.to_dict()) == spec

    with pytest.raises(ValueError):
        OperatorSpec("bad_empty_fam", "", (t_in,), {}, nc)


def test_operator_result_and_certificate_contracts() -> None:
    bt_strict = BoundTerm(
        term_id="compute_strict",
        resource="compute",
        value_us=12.5,
        is_strict_certified=True,
        numerator_work=1.0e9,
        numerator_unit="flops",
        capacity_rate=8.0e13,
        capacity_unit="flops/s",
        evidence_ids=("arch.spec.001",),
    )
    bt_emp = BoundTerm(
        term_id="hbm_emp",
        resource="hbm",
        value_us=33.4,
        is_strict_certified=False,
        numerator_work=5.0e7,
        numerator_unit="bytes",
        evidence_ids=("p30.stream.001",),
    )
    cert = BoundCertificate(
        strict_bound_us=12.5,
        empirical_ref_us=33.4,
        dominant_strict_term_id="compute_strict",
        dominant_empirical_term_id="hbm_emp",
        terms=(bt_strict, bt_emp),
        certificate_status="certified",
        assumptions=("aligned_128b",),
        evidence_ids=("arch.spec.001", "p30.stream.001"),
    )
    assert BoundCertificate.from_dict(cert.to_dict()) == cert

    alt = PlanSummary(
        plan_id="plan_alt",
        strategy_family="contraction_vfma",
        predicted_total_us=51.2,
        device_body_us=48.0,
        boundary_overhead_us=3.2,
        kernel_launches=2,
        workspace_bytes=393216,
        dominant_bottleneck="memory_locality",
        evidence_status="validated",
    )
    res = OperatorResult(
        operator_id="op_gemv",
        hardware_profile_id="hw_profile_v1",
        context_id="ctx_stream",
        timing_mode="stream_amortized",
        L_bound_strict_us=12.5,
        L_ref_empirical_us=33.4,
        T_hw_attainable_us=42.8,
        prediction_interval_us=(38.5, 47.1),
        device_body_us=39.6,
        boundary_overhead_us=3.2,
        selected_plan={"plan_id": "plan_win"},
        phases=({"phase_id": "main", "duration_us": 34.8},),
        alternatives=(alt,),
        input_requirements=(TensorRequirement("A"), TensorRequirement("B")),
        output_guarantees=(TensorGuarantee("C", ready_phase_id="merge"),),
        workspace_bytes=196608,
        resource_usage=ResourceSummary(
            compute_time_us=4.0,
            memory_time_us=35.6,
            hbm_read_bytes=50339840,
            hbm_write_bytes=12288,
            workspace_bytes=196608,
            kernel_launches=2,
            limiting_resources=("memory_concurrency",),
        ),
        bound_certificate=cert,
        evidence_status="validated",
        witness_status="witnessed",
        assumptions=("rotate_all_cold_cache",),
        limitations=("uncalibrated_tail_quantile",),
    )
    assert res.L_bound_us == 12.5
    dumped = res.to_dict()
    assert dumped["T_hw_attainable_us"] == 42.8
    assert dumped["L_ref_empirical_us"] == 33.4

    with pytest.raises(ValueError):
        OperatorResult(
            operator_id="op_bad_pi",
            hardware_profile_id="hw",
            context_id="ctx",
            prediction_interval_us=(50.0, 40.0),
        )


def test_stage2_composition_contract_dataclasses_roundtrip_and_validation() -> None:
    """Verify 4-field Stage-2 composition dataclasses validate invariants and round-trip JSON cleanly."""
    tb = TimingBoundaries(
        T_kernel_pure_us=20.0,
        T_stream_chained_us=24.5,
        T_graph_replay_us=22.0,
        T_standalone_event_us=31.0,
        graph_coverage="measured_graph_replay",
        graph_segments=1,
        evidence_ids=("p01.dispatch.001",),
        limitations=("single_stream_graph",),
    )
    assert TimingBoundaries.from_dict(tb.to_dict()) == tb

    # Ordering violation: T_kernel_pure_us > T_stream_chained_us must fail
    with pytest.raises(ValueError, match="cannot exceed"):
        TimingBoundaries(25.0, 20.0, None, 30.0)

    comm_known_zero = CommOccupancy()
    assert comm_known_zero.copy_engine_frac == 0.0
    comm_mixed = CommOccupancy(
        copy_engine_frac=0.5,
        compute_comm_cu_frac=None,
        nic_egress_frac=0.0,
        nic_ingress_frac=1.0,
    )
    assert CommOccupancy.from_dict(comm_mixed.to_dict()) == comm_mixed
    assert CommOccupancy.from_dict(comm_mixed.to_dict()).compute_comm_cu_frac is None
    with pytest.raises(ValueError):
        CommOccupancy(copy_engine_frac=1.25)

    prv = PhaseResourceVector(
        kernel_id="k0",
        phase_id="main_loop",
        device_id="gpu0",
        start_us=2.5,
        duration_us=18.0,
        occupied_cus=104,
        active_cu_fraction=1.0,
        resident_slot_fraction=0.5,
        hbm_read_bytes=16_777_216,
        hbm_write_bytes=1_048_576,
        hbm_read_bw_GBps=932.0,
        hbm_write_bw_GBps=58.2,
        hbm_bw_fraction=0.78,
        comm_engine_occupancy=comm_mixed,
        resource_domain_ids=("hbm_global", "cu_array"),
        repetition_count=1,
    )
    assert math.isclose(prv.end_us, 20.5)
    assert PhaseResourceVector.from_dict(prv.to_dict()) == prv

    reg = L2ResidentRegion(
        allocation_id="Y",
        version=1,
        cache_domain_id="l2_0",
        region_desc="bytes[0:1048576]",
        resident_bytes=1_048_576,
        survival_status="resident",
    )
    assert L2ResidentRegion.from_dict(reg.to_dict()) == reg

    l2_iface = L2CacheInterface(
        input_l2_warm_bytes_applied={"X": 524_288},
        l2_eviction_bytes=2_097_152,
        output_l2_warm_bytes={"Y": 1_048_576},
        surviving_regions=(reg,),
        cumulative_replacement_bytes=17_825_792,
        dirty_writeback_bytes=1_048_576,
        coverage_status="inferred",
    )
    assert l2_iface.total_input_l2_warm_bytes_applied == 524_288
    assert l2_iface.total_output_l2_warm_bytes == 1_048_576
    assert L2CacheInterface.from_dict(l2_iface.to_dict()) == l2_iface

    tmp_alloc = TemporaryAllocation(
        allocation_id="tmp_partial",
        device_id="gpu0",
        aligned_bytes=1_048_576,
        storage_region="hbm_workspace",
        acquire_event=0,
        release_event=1,
    )
    assert TemporaryAllocation.from_dict(tmp_alloc.to_dict()) == tmp_alloc
    with pytest.raises(ValueError, match="acquire_event"):
        TemporaryAllocation("bad_ev", "gpu0", 1024, "hbm_workspace", 3, 1)

    comp = CompositionRecord(
        timing=tb,
        phases=(prv,),
        l2=l2_iface,
        peak_workspace_bytes=1_048_576,
        per_device_peak_workspace_bytes=(("gpu0", 1_048_576),),
        temporary_allocations=(tmp_alloc,),
    )
    assert CompositionRecord.from_dict(comp.to_dict()) == comp

    grid = GridPlan((104, 1, 1), 128, (104,), productive_ctas=104)
    kp = KernelPlan("k0", "main", grid, LiveValueEstimate(4, 4, 0, 0, 4, 4))
    plan = ProgramPlan("p_eval", "op_eval", "tiled", (kp,))
    epp = EvaluatedProgramPlan(
        plan=plan,
        profile_digest="a" * 64,
        context_digest="b" * 64,
        composition=comp,
    )
    assert EvaluatedProgramPlan.from_dict(epp.to_dict()) == epp

    res_with_comp = OperatorResult(
        operator_id="op_eval",
        hardware_profile_id="hw_v1",
        context_id="ctx_graph",
        timing_mode="graph_replay",
        T_hw_attainable_us=22.0,
        composition=comp,
        evidence_status="interpolated",
    )
    dumped = res_with_comp.to_dict()
    assert dumped["composition"] == comp.to_dict()


def test_service_estimate_and_plan_validators() -> None:
    se = ServiceEstimate(
        time_ns=34800.0,
        byte_basis="useful_logical",
        timing_scope="net_service",
        includes_launch=False,
        includes_transaction_loss=True,
        includes_concurrency_loss=True,
        includes_compute_overlap=False,
        resource_demands={"hbm_bytes": 50331648.0},
        evidence_ids=("p33.loc.012",),
        coverage_status="covered",
        alternatives=(36100.0,),
    )
    assert math.isclose(se.time_us, 34.8)
    se.assert_can_add_launch()
    with pytest.raises(ValueError):
        se.assert_can_apply_transaction_loss()
    with pytest.raises(ValueError):
        se.assert_can_apply_concurrency_loss()
    assert ServiceEstimate.from_dict(se.to_dict()) == se

    for bad_time in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ServiceEstimate(
                time_ns=bad_time,
                byte_basis="useful_logical",
                timing_scope="net_service",
                includes_launch=False,
                includes_transaction_loss=False,
                includes_concurrency_loss=False,
                includes_compute_overlap=False,
                resource_demands={},
                evidence_ids=("e1",),
                coverage_status="covered",
            )

    with pytest.raises(ValueError):
        ServiceEstimate(
            time_ns=10.0,
            byte_basis="invalid_basis",
            timing_scope="net_service",
            includes_launch=False,
            includes_transaction_loss=False,
            includes_concurrency_loss=False,
            includes_compute_overlap=False,
            resource_demands={},
            evidence_ids=("e1",),
            coverage_status="covered",
        )

    grid = GridPlan(
        grid_shape=(1024, 1, 1),
        threads_per_cta=256,
        logical_task_shape=(64, 8),
        productive_ctas=512,
        cta_index_mapping="split_fastest",
        active_predicate_fraction=0.5,
    )
    assert grid.launched_ctas == 1024
    assert grid.productive_ctas == 512
    assert grid.idle_ctas == 512
    assert grid.logical_task_count == 512
    assert math.isclose(grid.mean_tasks_per_productive_cta, 1.0)

    with pytest.raises(ValueError):
        GridPlan((128, 1, 1), 256, (256,), productive_ctas=256)

    mem = MemoryAccess(
        access_id="ld_b",
        allocation_id="B",
        direction="read",
        element_bytes=2,
        vector_bytes_per_lane=16,
        lane_address_pattern="strided",
        active_lanes_per_wave=64,
        row_pitch_bytes=8192,
        cta_contiguous_span_bytes=512,
        unique_bytes=1048576,
        allocated_bytes=2097152,
        issued_bytes_per_cta=4096,
        issued_byte_scope="per_cta_per_iteration",
        buffer_id="smem_b",
        access_role="scratch",
    )
    assert mem.allocated_bytes == 2097152
    assert mem.unique_bytes == 1048576
    assert mem.issued_byte_scope == "per_cta_per_iteration"
    assert mem.buffer_id == "smem_b"
    assert mem.access_role == "scratch"
    assert MemoryAccess.from_dict(mem.to_dict()) == mem

    with pytest.raises(ValueError):
        MemoryAccess(
            access_id="bad_scope",
            allocation_id="B",
            direction="read",
            element_bytes=4,
            vector_bytes_per_lane=4,
            lane_address_pattern="contiguous",
            active_lanes_per_wave=64,
            issued_byte_scope="invalid_scope",
        )
    with pytest.raises(ValueError):
        MemoryAccess(
            access_id="bad_role",
            allocation_id="B",
            direction="read",
            element_bytes=4,
            vector_bytes_per_lane=4,
            lane_address_pattern="contiguous",
            active_lanes_per_wave=64,
            access_role="invalid_role",
        )

    inst = InstructionGroup("fma_main", "fma", 64.0, unit_kind="lane_step", dtype="fp32", dependency_depth=8)
    edge = DependencyEdge("ld_b", "fma_main", iter_distance=0, kind="memory_wait")
    loop = LoopPhase(
        phase_id="main_loop",
        iterations=16,
        instructions=(inst,),
        memory_accesses=(mem,),
        edges=(edge,),
        barriers_per_iter=2,
        barrier_waves=4,
        shuffle_instruction_count=144,
        shuffle_dependency_depth=3,
        shuffle_width=64,
        staging_mode="async_global_to_shared",
        staging_depth=2,
        recomputation_multiplier=1,
    )
    assert loop.shuffle_instruction_count == 144
    assert loop.shuffle_dependency_depth == 3
    assert loop.shuffles_per_iter == 3
    assert LoopPhase.from_dict(loop.to_dict()) == loop

    with pytest.raises(ValueError):
        LoopPhase(
            phase_id="bad_shfl",
            iterations=1,
            instructions=(),
            memory_accesses=(),
            shuffle_instruction_count=3,
            shuffle_dependency_depth=8,
        )
    lv = LiveValueEstimate(16, 16, 8, 4, 12, 8, scalar_words=24, shared_static_bytes=16384, pipeline_depth=2)
    kp0 = KernelPlan("k_main", "main", grid, lv, loop_phases=(loop,), scratch_write_bytes=65536)
    kp1 = KernelPlan(
        "k_merge",
        "merge",
        GridPlan((128, 1, 1), 128, (64,), productive_ctas=64),
        LiveValueEstimate(4, 8, 0, 2, 8, 4),
        scratch_read_bytes=65536,
        execution_provenance="source_conditioned",
    )
    prog = ProgramPlan("plan_2k", "op_test", "split_strategy", (kp0, kp1))
    assert prog.num_kernels == 2
    assert prog.total_launched_ctas == 1152
    assert prog.total_productive_ctas == 576
    assert prog.execution_provenance == "source_conditioned"
    assert ProgramPlan.from_dict(prog.to_dict()) == prog


def test_memory_access_allocation_invariant_ownership_and_address_dependency_fields() -> None:
    """Verify Gate #2.5 MemoryAccess invariants, allocation_ownership vs access_role, and indirect geometry."""
    # 1. `0 <= unique_bytes <= allocated_bytes` enforced on construction and deserialization
    with pytest.raises(ValueError, match="cannot exceed allocated_bytes"):
        MemoryAccess(
            access_id="impossible_gather",
            allocation_id="Table",
            direction="read",
            element_bytes=2,
            vector_bytes_per_lane=8,
            lane_address_pattern="indirect_gather",
            active_lanes_per_wave=64,
            unique_bytes=4_194_304,
            allocated_bytes=2_097_152,
        )

    with pytest.raises(ValueError, match="cannot exceed allocated_bytes"):
        MemoryAccess.from_dict(
            {
                "access_id": "impossible_json",
                "allocation_id": "Table",
                "direction": "read",
                "element_bytes": 2,
                "vector_bytes_per_lane": 8,
                "lane_address_pattern": "indirect_gather",
                "active_lanes_per_wave": 64,
                "unique_bytes": 4096,
                "allocated_bytes": 2048,
            }
        )

    # Omitting `allocated_bytes` defaults cleanly to `unique_bytes`
    acc_default_alloc = MemoryAccess(
        access_id="rd_auto_alloc",
        allocation_id="X",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=16,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        unique_bytes=65_536,
    )
    assert acc_default_alloc.allocated_bytes == 65_536
    assert acc_default_alloc.allocation_ownership == "unspecified"
    assert acc_default_alloc.address_dependency_kind == "independent"
    assert acc_default_alloc.lane_local_pattern is None

    # 2. `address_dependency_kind` & `lane_local_pattern` validation and round-trip serialization
    acc_indexed_row = MemoryAccess(
        access_id="gather_row",
        allocation_id="KV_Pages",
        direction="read",
        element_bytes=2,
        vector_bytes_per_lane=16,
        lane_address_pattern="indirect_gather",
        active_lanes_per_wave=64,
        unique_bytes=1_048_576,
        allocated_bytes=2_097_152,
        access_role="payload",
        is_indirect=True,
        allocation_ownership="input",
        address_dependency_kind="indexed_lookup",
        lane_local_pattern="contiguous",
    )
    assert MemoryAccess.from_dict(acc_indexed_row.to_dict()) == acc_indexed_row

    for bad_kwargs in (
        {"allocation_ownership": "invalid_owner"},
        {"address_dependency_kind": "invalid_dep"},
        {"lane_local_pattern": "invalid_local"},
    ):
        with pytest.raises(ValueError):
            MemoryAccess(
                access_id="bad_enum",
                allocation_id="A",
                direction="read",
                element_bytes=4,
                vector_bytes_per_lane=4,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=64,
                **bad_kwargs,
            )

    # 3. `ProgramPlan.declared_scratch_allocated_bytes` separates `allocation_ownership` from `access_role`
    acc_input_meta = MemoryAccess(
        access_id="read_idx",
        allocation_id="Idx",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        unique_bytes=65_536,
        allocated_bytes=65_536,
        access_role="metadata",
        allocation_ownership="input",
    )
    acc_state_meta = MemoryAccess(
        access_id="read_page_table",
        allocation_id="PageTable",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        unique_bytes=32_768,
        allocated_bytes=32_768,
        access_role="metadata",
        allocation_ownership="persistent_state",
    )
    acc_unspec_meta = MemoryAccess(
        access_id="read_slot",
        allocation_id="Slot",
        direction="read",
        element_bytes=4,
        vector_bytes_per_lane=4,
        lane_address_pattern="broadcast",
        active_lanes_per_wave=64,
        unique_bytes=4_096,
        allocated_bytes=4_096,
        access_role="metadata",
        allocation_ownership="unspecified",
    )
    acc_scratch_meta = MemoryAccess(
        access_id="write_lse",
        allocation_id="tmp_lse",
        direction="write",
        element_bytes=4,
        vector_bytes_per_lane=8,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=16,
        unique_bytes=262_144,
        allocated_bytes=262_144,
        access_role="metadata",
        allocation_ownership="scratch",
    )
    acc_scratch_payload = MemoryAccess(
        access_id="write_partial",
        allocation_id="tmp_partial",
        direction="write",
        element_bytes=4,
        vector_bytes_per_lane=16,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        unique_bytes=393_216,
        allocated_bytes=1_048_576,
        access_role="scratch",
        allocation_ownership="scratch",
    )
    ph = LoopPhase(
        "test_ph",
        1,
        (),
        (acc_input_meta, acc_state_meta, acc_unspec_meta, acc_scratch_meta, acc_scratch_payload),
    )
    kp = KernelPlan(
        "k0",
        "single",
        GridPlan((64, 1, 1), 64, (64,), productive_ctas=64),
        LiveValueEstimate(4, 4, 0, 0, 4, 4),
        loop_phases=(ph,),
    )
    plan_own = ProgramPlan("p_own", "op_own", "gather", (kp,))
    assert plan_own.declared_scratch_allocated_bytes == 262_144 + 1_048_576


def test_partition_w_importer_counts_leakage_and_schedules(tmp_path: Path) -> None:
    blind_path, scorer_path = write_partition_w_manifests(out_dir=tmp_path)
    assert blind_path.is_file()
    assert scorer_path.is_file()

    # Also verify canonical manifests in validation/regression/manifests/ match
    canon_blind = DEFAULT_MANIFEST_OUT_DIR / blind_path.name
    canon_scorer = DEFAULT_MANIFEST_OUT_DIR / scorer_path.name
    assert canon_blind.is_file()
    assert canon_scorer.is_file()

    blind = json.loads(blind_path.read_text(encoding="utf-8"))
    scorer = json.loads(scorer_path.read_text(encoding="utf-8"))

    # 1. Zero leakage audit on generated blind manifest + synthetic violation traps
    assert audit_blind_manifest_zero_leakage(blind) == []

    for leak_token in (
        "num_regs",
        "num_mt_regs",
        "num_st_regs",
        "max_warps_per_peu",
        "occupancy",
        "T_body",
        "T_full",
        "measured",
        "v3_pred",
        "cand0",
        "cand1",
        "k0_64",
        "batch_n",
        "mcblas",
        "regret",
        "bsm_direct",
        "C550",
    ):
        poisoned_val = copy.deepcopy(blind)
        poisoned_val["cases"][0]["candidates"][0]["program_plan"]["description"] = f"leak {leak_token}"
        assert audit_blind_manifest_zero_leakage(poisoned_val), f"Missed value leakage for {leak_token}"

        poisoned_key = copy.deepcopy(blind)
        poisoned_key["cases"][0][f"field_{leak_token}"] = 123
        assert audit_blind_manifest_zero_leakage(poisoned_key), f"Missed key leakage for {leak_token}"

    # 2. Exact Gate P2.1 & P2.2 corpus counts
    summary = scorer["summary"]
    assert summary["total_cases"] == 22
    assert summary["valid_cases"] == 21
    assert summary["multi_choice_cases"] == 20
    assert summary["total_programs"] == 154
    assert summary["verified_programs"] == 138
    assert summary["realization_matched_programs"] == 136
    assert summary["unexecuted_programs"] == 9
    assert summary["verification_failed_programs"] == 7
    assert summary["verified_single_kernel_programs"] == 76
    assert summary["verified_two_kernel_programs"] == 62
    assert summary["verified_kernel_launches"] == 200
    assert (
        summary["declaration_only_programs_verified"]
        + summary["source_conditioned_programs_verified"]
        == 138
    )
    assert (
        summary["declaration_only_launches_verified"]
        + summary["source_conditioned_launches_verified"]
        == 200
    )

    # 3. Round-trip deserialization of all 22 OperatorSpecs and all 154 ProgramPlans
    progs_key = scorer["programs"]
    assert len(progs_key) == 154

    reconstructed_verified_launches = 0
    for case_entry in blind["cases"]:
        op_spec = OperatorSpec.from_dict(case_entry["operator_spec"])
        _ = ExecutionContext.from_dict(case_entry["execution_context"])
        assert op_spec.operator_id == case_entry["case_id"]
        for cand_entry in case_entry["candidates"]:
            oid = cand_entry["opaque_id"]
            plan = ProgramPlan.from_dict(cand_entry["program_plan"])
            assert plan.plan_id == oid
            assert oid in progs_key
            if progs_key[oid]["verified"]:
                reconstructed_verified_launches += plan.num_kernels
    assert reconstructed_verified_launches == 200

    # 4. Verify targeted historical schedules (GQA split-8, M=1 GEMV, Weighted Gather+LN)
    case_by_id = {c["case_id"]: c for c in blind["cases"]}

    def _lookup_plan(cid: str, cand_sub: str) -> ProgramPlan:
        for item in case_by_id[cid]["candidates"]:
            if cand_sub in progs_key[item["opaque_id"]]["cand_name"]:
                return ProgramPlan.from_dict(item["program_plan"])
        raise AssertionError(f"Missing {cid} / {cand_sub}")

    gqa_split8 = _lookup_plan("w4_gqa_8to1_kv3072_bf16", "cand3_k0_8")
    assert gqa_split8.num_kernels == 2
    assert gqa_split8.kernels[0].grid.launched_ctas == 1024
    assert gqa_split8.kernels[0].grid.productive_ctas == 512
    assert gqa_split8.kernels[1].grid.launched_ctas == 128
    assert gqa_split8.kernels[1].grid.productive_ctas == 128
    assert gqa_split8.execution_provenance == "source_conditioned"

    gemv_sk16 = _lookup_plan("w3_gemm_fp16_1x6144x4096", "cand0_k0_64")
    gemv_sk8 = _lookup_plan("w3_gemm_fp16_1x6144x4096", "cand2_k0_349")
    assert gemv_sk16.num_kernels == 2 and gemv_sk8.num_kernels == 2
    assert gemv_sk16.kernels[0].loop_phases[0].memory_accesses[1].cta_contiguous_span_bytes == 256
    assert gemv_sk8.kernels[0].loop_phases[0].memory_accesses[1].cta_contiguous_span_bytes == 512
    assert gemv_sk16.kernels[1].grid.launched_ctas == 96
    assert gemv_sk16.kernels[1].grid.productive_ctas == 6

    wg_1wave = _lookup_plan("w4_weighted_gather_layernorm_bf16", "cand0_k0_14")
    wg_4wave = _lookup_plan("w4_weighted_gather_layernorm_bf16", "cand1_k0_24")
    wg_patho = _lookup_plan("w4_weighted_gather_layernorm_bf16", "cand8_k0_6")
    assert math.isclose(wg_1wave.kernels[0].grid.active_predicate_fraction, 0.25)
    assert math.isclose(wg_4wave.kernels[0].grid.active_predicate_fraction, 1.0)
    assert wg_1wave.execution_provenance == "declaration_only"
    assert wg_patho.num_kernels == 2
    assert wg_patho.kernels[0].loop_phases[0].recomputation_multiplier == 515
    assert wg_patho.kernels[1].grid.launched_ctas == 8192
    assert wg_patho.kernels[1].grid.productive_ctas == 512
    assert wg_patho.execution_provenance == "source_conditioned"

    # 5. Candidate order is genuinely permuted AND bit-for-bit permutation invariant
    concordant = 0
    discordant = 0
    for c_entry in blind["cases"]:
        ranks = [progs_key[it["opaque_id"]]["original_v3_rank"] for it in c_entry["candidates"]]
        if len(ranks) >= 2:
            assert ranks != list(range(len(ranks))), f"Unshuffled ascending cand0..N order in {c_entry['case_id']}"
            for i in range(len(ranks)):
                for j in range(i + 1, len(ranks)):
                    if ranks[i] < ranks[j]:
                        concordant += 1
                    elif ranks[i] > ranks[j]:
                        discordant += 1
    kendall_tau = (concordant - discordant) / float(concordant + discordant)
    assert abs(kendall_tau) < 0.15, f"Unexpected rank correlation with v3 candidate order: tau={kendall_tau}"

    # Shuffle input frozen manifest candidate lists randomly and verify identical blind manifest output
    raw_frozen = json.loads(DEFAULT_V3_FROZEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    rng = random.Random(20261219)
    for cid_k in raw_frozen["frozen_w3_w4_candidate_pools"]:
        rng.shuffle(raw_frozen["frozen_w3_w4_candidate_pools"][cid_k])
    shuffled_frozen_path = tmp_path / "shuffled_v3_frozen_manifest.json"
    shuffled_frozen_path.write_text(json.dumps(raw_frozen), encoding="utf-8")

    blind_from_shuffled, _ = import_partition_w_corpus(frozen_manifest_path=shuffled_frozen_path)
    assert blind_from_shuffled == blind

    # 6. Verify blind manifest cache_protocol comes strictly from Lock-1 design (zero live-results leakage!)
    mutated_live = json.loads(DEFAULT_V3_LIVE_RESULTS_PATH.read_text(encoding="utf-8"))
    for part_k in ("W3", "W4"):
        for c_obj in mutated_live[part_k].values():
            c_obj["cold_ring"] = 1 if int(c_obj.get("cold_ring", 1)) > 1 else 99
    mutated_live_path = tmp_path / "mutated_live_results.json"
    mutated_live_path.write_text(json.dumps(mutated_live), encoding="utf-8")
    blind_from_mutated_live, _ = import_partition_w_corpus(live_results_path=mutated_live_path)
    assert blind_from_mutated_live == blind

    # 7. Gate #2 Repair 1 conservation & exact issued-work reconstruction checks across all 154 programs:
    #    - Every MemoryAccess has explicit issued_byte_scope & allocated_bytes > 0 (and zero hardcoded 8 MiB warm policy)
    #    - 18/18 split-VFMA contractions have shared reduction bytes > 0 and exact shuffle counts (144 / 3 on cand3_k0_262)
    #    - 40/40 split contractions match exact declared mcMalloc scratch allocation (e.g. 1,048,576 B vs 393,216 B payload)
    #    - GQA split-8 producer & consumer metadata (262,144 B) + partial O (16,777,216 B) = 17,039,360 B + buffer_id/buffer_reuse
    #    - Every scratch consumer across all 2-kernel programs has a matching producer allocation & address range
    import re as _re

    f_cand_by_name = {
        str(fc["cand_id"]): fc
        for cands in raw_frozen["frozen_w3_w4_candidate_pools"].values()
        for fc in cands
    }

    split_vfma_count = 0
    split_contraction_count = 0
    padded_split_contraction_count = 0

    for c_entry in blind["cases"]:
        cid = c_entry["case_id"]
        for cand_entry in c_entry["candidates"]:
            oid = cand_entry["opaque_id"]
            p_meta = progs_key[oid]
            cname = p_meta["cand_name"]
            fc = f_cand_by_name[cname]
            cu_text = (DEFAULT_V3_REPO_ROOT / str(fc["cu_rel_path"])).read_text(encoding="utf-8")
            declared_mallocs = [
                int(m.group(2))
                for m in _re.finditer(r"mcMalloc\(&(d_tmp\d+),\s*(\d+)ULL\)", cu_text)
            ]

            plan = ProgramPlan.from_dict(cand_entry["program_plan"])
            for kp in plan.kernels:
                for ph in kp.all_phases:
                    assert ph.shuffle_dependency_depth <= ph.shuffle_instruction_count
                    for acc in ph.memory_accesses:
                        assert acc.issued_byte_scope in {"per_cta_per_iteration", "per_cta_per_phase"}
                        assert acc.allocated_bytes > 0
                        assert acc.cache_policy == "default"

            # Check producer <-> consumer scratch conservation on every 2-kernel program
            if plan.num_kernels == 2:
                produced_by_alloc: dict[str, tuple[int, int]] = {}
                for ph0 in plan.kernels[0].all_phases:
                    for acc0 in ph0.memory_accesses:
                        if acc0.access_role in {"scratch", "metadata"} and acc0.direction == "write":
                            produced_by_alloc[acc0.allocation_id] = (acc0.unique_bytes, acc0.allocated_bytes)
                assert produced_by_alloc, f"2-kernel producer {cname} emitted no scratch/metadata writes"
                consumed_allocs: set[str] = set()
                for ph1 in plan.kernels[1].all_phases:
                    for acc1 in ph1.memory_accesses:
                        if acc1.access_role in {"scratch", "metadata"} and acc1.direction == "read":
                            assert acc1.allocation_id in produced_by_alloc, (
                                f"Consumer {cname} reads unproduced scratch {acc1.allocation_id}"
                            )
                            assert (acc1.unique_bytes, acc1.allocated_bytes) == produced_by_alloc[acc1.allocation_id]
                            consumed_allocs.add(acc1.allocation_id)
                assert consumed_allocs == set(produced_by_alloc.keys())
                assert plan.declared_scratch_allocated_bytes == sum(declared_mallocs)

            # Check 40/40 split contractions and 18/18 split-VFMA contractions
            if cid.startswith("w3_gemm_") and plan.num_kernels == 2 and p_meta["verified"]:
                split_contraction_count += 1
                assert plan.declared_scratch_allocated_bytes == sum(declared_mallocs)
                w_acc = next(
                    a
                    for a in plan.kernels[0].epilogue_phases[0].memory_accesses
                    if a.access_id == "write_partial_or_out"
                )
                if w_acc.allocated_bytes > w_acc.unique_bytes:
                    padded_split_contraction_count += 1

                if not str(fc["strategy_sig"]["primary_unit"]).startswith("mma"):
                    split_vfma_count += 1
                    ep0 = plan.kernels[0].epilogue_phases[0]
                    sh_writes = [a for a in ep0.memory_accesses if a.direction == "shared_write"]
                    sh_reads = [a for a in ep0.memory_accesses if a.direction == "shared_read"]
                    assert len(sh_writes) == 1 and len(sh_reads) == 1
                    assert sh_writes[0].issued_bytes_per_cta > 0
                    assert sh_reads[0].issued_bytes_per_cta > 0
                    assert sh_writes[0].buffer_id == "smem_red" and sh_reads[0].buffer_id == "smem_red"
                    assert sh_writes[0].access_role == "reduction_shared"
                    assert ep0.barriers_per_iter == 2

                    m_shfl = _re.search(
                        r"for \(int _off = (\d+); _off >= 1; _off >>= 1\)\s*\{\s*#pragma unroll\s*"
                        r"for \(int _mi = 0; _mi < (\d+); \+\+_mi\)\s*\{\s*#pragma unroll\s*"
                        r"for \(int _ci = 0; _ci < (\d+); \+\+_ci\)",
                        cu_text,
                    )
                    assert m_shfl is not None
                    off0, mi_cnt, ci_cnt = int(m_shfl.group(1)), int(m_shfl.group(2)), int(m_shfl.group(3))
                    exp_dep = int(round(math.log2(off0 * 2)))
                    exp_cnt = mi_cnt * ci_cnt * exp_dep
                    assert ep0.shuffle_dependency_depth == exp_dep
                    assert ep0.shuffle_instruction_count == exp_cnt

    assert split_contraction_count == 40
    assert padded_split_contraction_count == 24
    assert split_vfma_count == 18

    # Exact spot-check on w3_gemm_bf16_6x4096x6144__cand3_k0_262
    bf16_cand3 = _lookup_plan("w3_gemm_bf16_6x4096x6144", "cand3_k0_262")
    ep_cand3 = bf16_cand3.kernels[0].epilogue_phases[0]
    assert ep_cand3.shuffle_dependency_depth == 3
    assert ep_cand3.shuffle_instruction_count == 144
    assert bf16_cand3.declared_scratch_allocated_bytes == 1_048_576
    w_cand3 = next(a for a in ep_cand3.memory_accesses if a.access_id == "write_partial_or_out")
    assert w_cand3.unique_bytes == 393_216
    assert w_cand3.allocated_bytes == 1_048_576

    # Exact spot-check on GQA split-8 (w4_gqa_8to1_kv3072_bf16__cand3_k0_8)
    assert gqa_split8.declared_scratch_allocated_bytes == 17_039_360
    gqa_loop0 = gqa_split8.kernels[0].loop_phases[0]
    stage_k = next(a for a in gqa_loop0.memory_accesses if a.access_id == "stage_K")
    stage_v = next(a for a in gqa_loop0.memory_accesses if a.access_id == "stage_V")
    assert stage_k.buffer_id == "smem_kv" and stage_v.buffer_id == "smem_kv"
    assert any(
        e.kind == "buffer_reuse" and e.src_id == "qk_smem_lds" and e.dst_id == "stage_V"
        for e in gqa_loop0.edges
    )
    gqa_ep0 = gqa_split8.kernels[0].epilogue_phases[0]
    prod_meta = next(a for a in gqa_ep0.memory_accesses if a.access_role == "metadata")
    prod_part = next(a for a in gqa_ep0.memory_accesses if a.access_role == "scratch")
    assert prod_meta.unique_bytes == 262_144 and prod_meta.allocated_bytes == 262_144
    assert prod_meta.active_lanes_per_wave == 16
    assert prod_meta.issued_bytes_per_cta * gqa_split8.kernels[0].grid.productive_ctas == 262_144
    assert prod_part.unique_bytes == 16_777_216 and prod_part.allocated_bytes == 16_777_216
    assert prod_part.issued_bytes_per_cta * gqa_split8.kernels[0].grid.productive_ctas == 16_777_216

    gqa_k1_meta_ph, gqa_k1_vec_ph = gqa_split8.kernels[1].loop_phases
    assert all(a.access_role == "metadata" and a.active_lanes_per_wave == 64 for a in gqa_k1_meta_ph.memory_accesses)
    cons_part = next(a for a in gqa_k1_vec_ph.memory_accesses if a.access_role == "scratch")
    assert cons_part.unique_bytes == 16_777_216 and cons_part.active_lanes_per_wave == 32
