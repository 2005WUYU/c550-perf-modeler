"""Unit tests for Phase 2.5 Repair 3 (`specs.py`, `bounds.py`, `predict.py`, and Partition W regression)."""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import pytest

from gpu_perf_sim.op_sim.bounds import (
    canonicalize_dtype,
    compute_empirical_reference,
    compute_strict_bounds,
    derive_compulsory_work,
    extract_canonical_dtypes_from_label,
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
)
from gpu_perf_sim.op_sim.predict import (
    _coverage_to_evidence_status,
    _has_supported_matrix_mode,
    build_default_candidate_plans,
    predict_program_plan,
    simulate,
)
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.specs import (
    SUPPORTED_EVIDENCE_STATUSES,
    ExecutionContext,
    NumericalContract,
    OperatorResult,
    OperatorSpec,
    TensorSpec,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HW_PROFILE_PATH = PROJECT_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_1.json"
BLIND_MANIFEST_PATH = PROJECT_ROOT / "validation" / "regression" / "manifests" / "partition_w_blind_manifest.json"
SCORER_KEY_PATH = PROJECT_ROOT / "validation" / "regression" / "manifests" / "partition_w_scorer_key.json"
BLIND_PREDS_PATH = PROJECT_ROOT / "validation" / "regression" / "partition_w_blind_predictions.json"
DIAG_PREDS_PATH = PROJECT_ROOT / "validation" / "regression" / "partition_w_diagnostic_predictions.json"
REPORT_PATH = PROJECT_ROOT / "validation" / "regression" / "partition_w_regression_report.json"


@pytest.fixture(scope="module")
def hw_profile() -> HardwareProfile:
    assert HW_PROFILE_PATH.is_file(), f"Missing HardwareProfile at {HW_PROFILE_PATH}"
    return HardwareProfile.from_json(HW_PROFILE_PATH.read_text(encoding="utf-8"))


def _make_gemm_spec(m: int = 16, n: int = 6144, k: int = 2048, dtype: str = "bf16") -> OperatorSpec:
    return OperatorSpec(
        operator_id="test_gemm_op",
        family="contraction",
        tensors=(
            TensorSpec(name="A", shape=(m, k), dtype=dtype, is_input=True, is_output=False),
            TensorSpec(name="B", shape=(n, k), dtype=dtype, is_input=True, is_output=False),
            TensorSpec(name="C", shape=(m, n), dtype=dtype, is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract(compute_dtype=dtype, accum_dtype="fp32", output_dtype=dtype),
        params={"M": m, "N": n, "K": k},
    )


def _make_documented_hw_profile(base_hw: HardwareProfile) -> HardwareProfile:
    """Construct a synthetic `status='documented'` architectural upper-bound profile with explicit certified fields."""
    raw = base_hw.to_dict()
    doc_core = dict(raw["core"])

    tb_entry = copy.deepcopy(doc_core["timebase"])
    tb_entry["status"] = "documented"
    if isinstance(tb_entry["value"], dict):
        tb_entry["value"]["certified_max_clock_ghz"] = 1.60
    doc_core["timebase"] = tb_entry

    lf_entry = copy.deepcopy(doc_core["launch_floor"])
    lf_entry["status"] = "documented"
    if isinstance(lf_entry["value"], dict):
        lf_entry["value"]["certified_min_stream_us"] = 1.0
        lf_entry["value"]["certified_min_isolated_us"] = 2.0
    doc_core["launch_floor"] = lf_entry

    sb_entry = copy.deepcopy(doc_core["stream_bandwidth"])
    sb_entry["status"] = "documented"
    if isinstance(sb_entry["value"], dict):
        sb_entry["value"]["certified_max_gbps"] = 2048.0
        sb_entry["value"]["certified_cold_rotating_hbm_proof"] = True
    doc_core["stream_bandwidth"] = sb_entry

    cache_entry = copy.deepcopy(doc_core["cache_transition_curve"])
    cache_entry["status"] = "documented"
    if isinstance(cache_entry["value"], dict):
        cache_entry["value"]["certified_max_onchip_cache_bytes"] = 4 * 1024 * 1024
    doc_core["cache_transition_curve"] = cache_entry

    ir_entry = copy.deepcopy(doc_core["instruction_rate"])
    ir_entry["status"] = "documented"
    if isinstance(ir_entry["value"], dict):
        ir_entry["value"]["certified_complete_admissible_route_coverage"] = True
    for mode_rec in ir_entry["value"].values():
        if isinstance(mode_rec, dict) and mode_rec.get("support", "supported") == "supported":
            mode_rec["status"] = "documented"
            ops_cyc = mode_rec.get("math_ops_per_cycle_per_cu") or mode_rec.get("ops_per_cycle_per_cu") or 64.0
            mode_rec["certified_ops_per_cycle_per_cu"] = float(ops_cyc)
    doc_core["instruction_rate"] = ir_entry

    mm_entry = copy.deepcopy(doc_core["matrix_modes"])
    mm_entry["status"] = "documented"
    for mode_rec in mm_entry["value"].values():
        if isinstance(mode_rec, dict) and mode_rec.get("support", "supported") == "supported":
            mode_rec["status"] = "documented"
            ops_cyc = mode_rec.get("ops_per_cycle_per_cu") or 2048.0
            mode_rec["certified_ops_per_cycle_per_cu"] = float(ops_cyc)
    doc_core["matrix_modes"] = mm_entry

    raw["profile_id"] = "synthetic-documented-arch-ceiling-v2"
    raw["core"] = doc_core
    return HardwareProfile.from_dict(raw)


def _make_bf16_only_matrix_hw(base_hw: HardwareProfile, *, include_input_dtype: bool = True) -> HardwareProfile:
    raw = base_hw.to_dict()
    doc_core = dict(raw["core"])
    mm_entry = copy.deepcopy(doc_core["matrix_modes"])
    bf16_rec = copy.deepcopy(mm_entry["value"]["16x16x16_bf16"])
    if not include_input_dtype:
        bf16_rec.pop("input_dtype", None)
    mm_entry["value"] = {"16x16x16_bf16": bf16_rec}
    doc_core["matrix_modes"] = mm_entry
    ir_entry = copy.deepcopy(doc_core["instruction_rate"])
    ir_entry["value"] = {
        "bf16_fma": copy.deepcopy(ir_entry["value"]["bf16_fma"]),
        "fp32_fma": copy.deepcopy(ir_entry["value"]["fp32_fma"]),
    }
    doc_core["instruction_rate"] = ir_entry
    raw["core"] = doc_core
    return HardwareProfile.from_dict(raw)


def test_strict_bounds_vs_empirical_reference_and_loophole_closures(hw_profile: HardwareProfile) -> None:
    """Verify strict `BoundCertificate` closes every Gate #2 loophole and stays separate from empirical references."""
    op = _make_gemm_spec(m=16, n=6144, k=2048, dtype="bf16")
    ctx_cold = ExecutionContext(context_id="ctx_cold", timing_mode="stream_amortized", cache_protocol="rotate_all")
    ctx_warm = ExecutionContext(context_id="ctx_warm", timing_mode="standalone_event", cache_protocol="warm_cache")

    # 1. Empirical profile (`status == "measured"`): strict bound MUST be omitted (`None`)
    cert_emp = compute_strict_bounds(op, hw_profile, ctx_cold)
    assert cert_emp.strict_bound_us is None
    assert cert_emp.L_bound_strict_us is None
    assert cert_emp.certificate_status == "unavailable"
    assert len(cert_emp.terms) == 3
    assert all(not t.is_strict_certified for t in cert_emp.terms)

    emp_ref = compute_empirical_reference(op, hw_profile, ctx_cold)
    assert emp_ref["evidence_class"] == "empirical_reference"
    assert emp_ref["is_strict_certified"] is False
    assert emp_ref["is_optimality_bound"] is False
    assert emp_ref["L_ref_empirical_us"] is not None and emp_ref["L_ref_empirical_us"] > 0.0

    # 2. Properly certified `documented` profile produces positive certified compute, HBM, and launch cuts
    doc_hw = _make_documented_hw_profile(hw_profile)
    cert_doc_cold = compute_strict_bounds(op, doc_hw, ctx_cold)
    assert cert_doc_cold.certificate_status == "certified"
    assert cert_doc_cold.strict_bound_us is not None and cert_doc_cold.strict_bound_us > 0.0
    assert all(t.is_strict_certified for t in cert_doc_cold.terms)

    # Under warm_cache with certified_max_onchip_cache_bytes=4 MiB, only overflow read bytes are certified (writes stay warm)
    cert_doc_warm = compute_strict_bounds(op, doc_hw, ctx_warm)
    hbm_term_warm = next(t for t in cert_doc_warm.terms if t.resource == "hbm_memory")
    hbm_term_cold = next(t for t in cert_doc_cold.terms if t.resource == "hbm_memory")
    assert hbm_term_warm.is_strict_certified is True
    assert hbm_term_warm.numerator_work < hbm_term_cold.numerator_work
    assert hbm_term_warm.value_us < hbm_term_cold.value_us

    # 3. Loophole closure A: reject nominal `reported_shader_clock_*` when `certified_max_clock_ghz` is absent
    raw_no_doc_clk = doc_hw.to_dict()
    raw_no_doc_clk["core"]["timebase"]["value"].pop("certified_max_clock_ghz", None)
    hw_no_doc_clk = HardwareProfile.from_dict(raw_no_doc_clk)
    cert_no_clk = compute_strict_bounds(op, hw_no_doc_clk, ctx_cold)
    comp_term_no_clk = next(t for t in cert_no_clk.terms if t.resource == "compute")
    assert comp_term_no_clk.is_strict_certified is False

    # 4. Loophole closure B: reject `sustained_tflops_or_tops` and empirical `ops_per_cycle_per_cu`
    raw_no_cert_ops = doc_hw.to_dict()
    for m_rec in raw_no_cert_ops["core"]["matrix_modes"]["value"].values():
        if isinstance(m_rec, dict):
            m_rec.pop("certified_ops_per_cycle_per_cu", None)
    hw_no_cert_ops = HardwareProfile.from_dict(raw_no_cert_ops)
    cert_no_ops = compute_strict_bounds(op, hw_no_cert_ops, ctx_cold)
    comp_term_no_ops = next(t for t in cert_no_ops.terms if t.resource == "compute")
    assert comp_term_no_ops.is_strict_certified is False

    # 5. Loophole closure C: reject ordinary `stream_bandwidth` read/write/copy/sustained fields
    raw_no_cert_bw = doc_hw.to_dict()
    raw_no_cert_bw["core"]["stream_bandwidth"]["value"].pop("certified_max_gbps", None)
    hw_no_cert_bw = HardwareProfile.from_dict(raw_no_cert_bw)
    cert_no_bw = compute_strict_bounds(op, hw_no_cert_bw, ctx_cold)
    hbm_term_no_bw = next(t for t in cert_no_bw.terms if t.resource == "hbm_memory")
    assert hbm_term_no_bw.is_strict_certified is False

    # 6. Loophole closure D: reject `rotate_all` HBM certification without cache-overflow or cold DRAM proof
    raw_no_cold_proof = doc_hw.to_dict()
    raw_no_cold_proof["core"]["cache_transition_curve"]["value"].pop("certified_max_onchip_cache_bytes", None)
    raw_no_cold_proof["core"]["stream_bandwidth"]["value"].pop("certified_cold_rotating_hbm_proof", None)
    raw_no_cold_proof["core"]["stream_bandwidth"]["value"].pop("certified_cold_hbm_protocol_proof", None)
    hw_no_cold_proof = HardwareProfile.from_dict(raw_no_cold_proof)
    cert_no_cold_proof = compute_strict_bounds(op, hw_no_cold_proof, ctx_cold)
    hbm_term_no_proof = next(t for t in cert_no_cold_proof.terms if t.resource == "hbm_memory")
    assert hbm_term_no_proof.is_strict_certified is False

    # Whereas explicit `certified_cold_hbm_protocol_proof=True` under cold protocol certifies full read+write bytes
    raw_with_cold_proof = copy.deepcopy(raw_no_cold_proof)
    raw_with_cold_proof["core"]["stream_bandwidth"]["value"]["certified_cold_hbm_protocol_proof"] = True
    hw_with_cold_proof = HardwareProfile.from_dict(raw_with_cold_proof)
    cert_with_cold_proof = compute_strict_bounds(op, hw_with_cold_proof, ctx_cold)
    hbm_term_with_proof = next(t for t in cert_with_cold_proof.terms if t.resource == "hbm_memory")
    assert hbm_term_with_proof.is_strict_certified is True
    work_op = derive_compulsory_work(op)
    assert hbm_term_with_proof.numerator_work == float(
        work_op["compulsory_read_bytes"] + work_op["compulsory_write_bytes"]
    )

    # 7. Loophole closure E: reject `empty_isolated_device_us` / `empty_batched64_device_us` in `launch_floor`
    raw_no_cert_lf = doc_hw.to_dict()
    raw_no_cert_lf["core"]["launch_floor"]["value"].pop("certified_min_stream_us", None)
    raw_no_cert_lf["core"]["launch_floor"]["value"].pop("certified_min_isolated_us", None)
    raw_no_cert_lf["core"]["launch_floor"]["value"].pop("certified_min_launch_us", None)
    hw_no_cert_lf = HardwareProfile.from_dict(raw_no_cert_lf)
    cert_no_lf = compute_strict_bounds(op, hw_no_cert_lf, ctx_cold)
    lf_term_no_lf = next(t for t in cert_no_lf.terms if t.resource == "launch_dispatch")
    assert lf_term_no_lf.is_strict_certified is False

    # 8. Loophole closure F: omit `minimal_output_element_floor` from strict compute certification
    norm_heuristic_op = OperatorSpec(
        operator_id="test_norm_unproven_flops",
        family="norm_fused",
        tensors=(
            TensorSpec("X", (128, 4096), "bf16", is_input=True, is_output=False),
            TensorSpec("Y", (128, 4096), "bf16", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
        params={"rows": 128, "cols": 4096},
    )
    cw_heur = derive_compulsory_work(norm_heuristic_op)
    assert cw_heur["flops_basis"] == "minimal_output_element_floor"
    assert cw_heur["flops_strict_certified"] is False
    cert_heur = compute_strict_bounds(norm_heuristic_op, doc_hw, ctx_cold)
    comp_term_heur = next(t for t in cert_heur.terms if t.resource == "compute")
    assert comp_term_heur.is_strict_certified is False

    # 9. Unconstrained gather_norm compulsory read floor only requires >= 1 distinct table row
    gather_op = OperatorSpec(
        operator_id="test_gather",
        family="gather_norm",
        tensors=(
            TensorSpec("Table", (32768, 256), "bf16", is_input=True, is_output=False),
            TensorSpec("Idx", (512, 16), "int32", is_input=True, is_output=False),
            TensorSpec("Y", (512, 256), "bf16", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
        params={"rows": 512, "cols": 256, "bag_length": 16},
    )
    cw = derive_compulsory_work(gather_op)
    assert cw["read_basis"] == "unconstrained_index_single_row_floor"
    assert cw["compulsory_read_bytes"] == (512 * 16 * 4) + (256 * 2)

    # 10. Gate #2.5 loophole closures:
    # (a) Reject strict compute ceiling without explicit `certified_complete_admissible_route_coverage=True`
    raw_no_route_cov = doc_hw.to_dict()
    raw_no_route_cov["core"]["instruction_rate"]["value"].pop("certified_complete_admissible_route_coverage", None)
    hw_no_route_cov = HardwareProfile.from_dict(raw_no_route_cov)
    cert_no_route_cov = compute_strict_bounds(op, hw_no_route_cov, ctx_cold)
    comp_term_no_route = next(t for t in cert_no_route_cov.terms if t.resource == "compute")
    assert comp_term_no_route.is_strict_certified is False

    # (b) Reject strict HBM read certification on `grouped_gemm` / `moe_combine` without explicit `compulsory_read_bytes`
    for moe_fam in ("grouped_gemm", "moe_combine"):
        moe_op = OperatorSpec(
            operator_id=f"test_{moe_fam}",
            family=moe_fam,
            tensors=(
                TensorSpec("Tokens", (128, 1024), "bf16", is_input=True, is_output=False),
                TensorSpec("Experts", (32, 1024, 1024), "bf16", is_input=True, is_output=False),
                TensorSpec("Y", (128, 1024), "bf16", is_input=False, is_output=True),
            ),
            numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
            params={"num_experts": 32, "top_k": 2},
        )
        cw_moe = derive_compulsory_work(moe_op)
        assert cw_moe["read_strict_certified"] is False
        cert_moe = compute_strict_bounds(moe_op, doc_hw, ctx_cold)
        hbm_term_moe = next(t for t in cert_moe.terms if t.resource == "hbm_memory")
        assert hbm_term_moe.is_strict_certified is False


def test_exact_dtype_matching_and_evidence_status_contracts(hw_profile: HardwareProfile) -> None:
    """Verify `'f16'`/`'fp16'` NEVER matches `'bf16'`, and `'covered'` is NOT auto-promoted to `'validated'` without external witness."""
    assert "interpolated" in SUPPORTED_EVIDENCE_STATUSES
    assert _coverage_to_evidence_status("covered") == "interpolated"
    assert _coverage_to_evidence_status("covered", externally_validated=True) == "validated"
    assert _coverage_to_evidence_status("interpolated") == "interpolated"
    assert _coverage_to_evidence_status("extrapolated") == "extrapolated"
    assert _coverage_to_evidence_status("analytical_fallback") == "extrapolated"
    assert _coverage_to_evidence_status("quarantined_fallback") == "extrapolated"
    assert _coverage_to_evidence_status("insufficient_evidence") == "extrapolated"
    assert _coverage_to_evidence_status("unsupported") == "unsupported"

    # Caller-supplied `op.params["externally_validated"]` or `plan.metadata["externally_validated"]`
    # must NEVER promote "covered"/"interpolated" to "validated" in predict_program_plan / simulate!
    op_spoof = _make_gemm_spec(m=16, n=64, k=64, dtype="bf16")
    op_spoof.params["externally_validated"] = True
    ctx_spoof = ExecutionContext("ctx_spoof", timing_mode="stream_amortized", cache_protocol="rotate_all")
    grid_spoof = GridPlan((16, 1, 1), 64, (16,), productive_ctas=16)
    loop_spoof = LoopPhase(
        phase_id="p_spoof",
        iterations=1,
        instructions=(InstructionGroup("fma0", "fma", 64.0, "lane_step", "fp32", 4),),
        memory_accesses=(
            MemoryAccess(
                access_id="rd_a",
                allocation_id="A",
                direction="read",
                element_bytes=2,
                vector_bytes_per_lane=8,
                lane_address_pattern="contiguous",
                active_lanes_per_wave=64,
                unique_bytes=16 * 64 * 2,
                allocated_bytes=16 * 64 * 2,
                issued_bytes_per_cta=64 * 2,
                issued_byte_scope="per_cta_per_phase",
            ),
        ),
    )
    kp_spoof = KernelPlan("k0", "main", grid_spoof, LiveValueEstimate(4, 4, 0, 0, 4, 4), loop_phases=(loop_spoof,))
    plan_spoof = ProgramPlan(
        "plan_spoof",
        op_spoof.operator_id,
        "generic_tiled",
        (kp_spoof,),
        metadata={"externally_validated": True},
    )
    pred_spoof = predict_program_plan(plan_spoof, op_spoof, hw_profile, ctx_spoof)
    assert pred_spoof["evidence_status"] != "validated"
    assert pred_spoof["evidence_status"] == "interpolated"
    res_spoof = simulate(op_spoof, hw_profile, ctx_spoof, candidate_plans=(plan_spoof,))
    assert res_spoof.evidence_status == "interpolated"

    assert canonicalize_dtype("f16") == "fp16"
    assert canonicalize_dtype("fp16x2") == "fp16"
    assert canonicalize_dtype("bf16") == "bf16"
    assert extract_canonical_dtypes_from_label("16x16x16_bf16") == {"bf16"}
    assert extract_canonical_dtypes_from_label("16x16x16_f16") == {"fp16"}
    assert "fp16" not in extract_canonical_dtypes_from_label("16x16x16_bf16")

    for with_input_dt in (True, False):
        bf16_only_hw = _make_bf16_only_matrix_hw(hw_profile, include_input_dtype=with_input_dt)
        assert _has_supported_matrix_mode("fp16", False, bf16_only_hw) is False
        assert _has_supported_matrix_mode("f16", False, bf16_only_hw) is False
        assert _has_supported_matrix_mode("bf16", False, bf16_only_hw) is True

        # Sustained empirical compute peak for fp16 op on bf16-only matrix HW must NOT select matrix:16x16x16_bf16!
        op_fp16 = OperatorSpec(
            operator_id="fp16_only_op",
            family="contraction",
            tensors=(
                TensorSpec("A", (64, 64), "fp16", is_input=True, is_output=False),
                TensorSpec("B", (64, 64), "fp16", is_input=True, is_output=False),
                TensorSpec("C", (64, 64), "fp16", is_input=False, is_output=True),
            ),
            numerical_contract=NumericalContract(compute_dtype="fp16", accum_dtype="fp16", output_dtype="fp16"),
            params={"M": 64, "N": 64, "K": 64},
        )
        ctx = ExecutionContext("ctx_dt", timing_mode="stream_amortized", cache_protocol="rotate_all")
        emp_fp16 = compute_empirical_reference(op_fp16, bf16_only_hw, ctx)
        assert emp_fp16["compute_ref_us"] is None

        # Strict ceiling on documented bf16-only HW with fp16-only op (and no SFU) must also reject bf16!
        doc_bf16 = _make_documented_hw_profile(bf16_only_hw)
        cert_fp16 = compute_strict_bounds(op_fp16, doc_bf16, ctx)
        comp_t = next(t for t in cert_fp16.terms if t.resource == "compute")
        assert comp_t.is_strict_certified is False


def test_predict_program_plan_scratch_roles_and_multikernel_occupancy_sensitivity(hw_profile: HardwareProfile) -> None:
    """Verify scratch `access_role`/`declared_scratch_allocated_bytes`, directional bytes, and multi-kernel cliff intervals."""
    op = _make_gemm_spec(m=1, n=6144, k=4096, dtype="fp16")
    ctx_stream = ExecutionContext(context_id="ctx_s", timing_mode="stream_amortized", cache_protocol="rotate_all")
    ctx_full = ExecutionContext(context_id="ctx_f", timing_mode="standalone_event", cache_protocol="rotate_all")

    # Near-cliff logical live values at T=128 (R_logical = 64 -> alternative_capacities = (14, 16))
    lv_cliff = LiveValueEstimate(32, 16, 4, 0, 8, 4, scalar_words=24)
    lv_stable = LiveValueEstimate(4, 8, 4, 0, 8, 4)
    grid0 = GridPlan((1536, 1, 1), 128, (96, 16), productive_ctas=1536, cta_index_mapping="split_fastest")
    mem_b = MemoryAccess(
        access_id="read_B",
        allocation_id="B",
        direction="read",
        element_bytes=2,
        vector_bytes_per_lane=16,
        lane_address_pattern="strided",
        active_lanes_per_wave=64,
        row_pitch_bytes=8192,
        cta_contiguous_span_bytes=128,
        unique_bytes=6144 * 4096 * 2,
        allocated_bytes=6144 * 4096 * 2,
        issued_bytes_per_cta=(6144 * 4096 * 2) // 1536,
        issued_byte_scope="per_cta_per_phase",
        independent_load_groups=1,
    )
    mem_scratch_w = MemoryAccess(
        access_id="write_scratch_explicit",
        allocation_id="scratch_partial",
        direction="write",
        element_bytes=4,
        vector_bytes_per_lane=16,
        lane_address_pattern="contiguous",
        active_lanes_per_wave=64,
        row_pitch_bytes=6144 * 4,
        cta_contiguous_span_bytes=256,
        unique_bytes=393_216,
        allocated_bytes=1_048_576,
        issued_bytes_per_cta=64 * 4,
        issued_byte_scope="per_cta_per_phase",
        access_role="scratch",
    )
    loop0 = LoopPhase(
        phase_id="main_k",
        iterations=2,
        instructions=(InstructionGroup("vfma", "fma", 64.0, "lane_step", "fp32", 8, 2),),
        memory_accesses=(mem_b,),
        edges=(DependencyEdge("read_B", "vfma", kind="memory_wait"),),
    )
    ep0_explicit = LoopPhase(
        phase_id="ep_store",
        iterations=1,
        instructions=(),
        memory_accesses=(mem_scratch_w,),
    )

    # Plan A: explicit scratch write (`access_role='scratch'`, `allocated_bytes=1_048_576`) + `scratch_write_bytes=393216`
    k0_explicit_with_meta = KernelPlan(
        "k0", "main", grid0, lv_cliff, loop_phases=(loop0,), epilogue_phases=(ep0_explicit,), scratch_write_bytes=393_216
    )
    k0_explicit_zero_meta = replace(k0_explicit_with_meta, scratch_write_bytes=0)
    k1_merge = KernelPlan(
        "k1",
        "merge",
        GridPlan((96, 1, 1), 256, (96,), productive_ctas=6),
        lv_stable,
        scratch_read_bytes=393_216,
    )

    prog_with_meta = ProgramPlan("p_meta", op.operator_id, "split_k", (k0_explicit_with_meta, k1_merge))
    prog_zero_meta = ProgramPlan("p_zero", op.operator_id, "split_k", (k0_explicit_zero_meta, k1_merge))

    pred_meta = predict_program_plan(prog_with_meta, op, hw_profile, ctx_stream)
    pred_zero = predict_program_plan(prog_zero_meta, op, hw_profile, ctx_stream)
    assert math.isclose(pred_meta["T_body_us"], pred_zero["T_body_us"], rel_tol=1e-12)
    assert pred_meta["resource_summary"].hbm_write_bytes == pred_zero["resource_summary"].hbm_write_bytes
    assert pred_meta["workspace_bytes"] >= 1_048_576
    assert pred_meta["declared_scratch_allocated_bytes"] == 1_048_576

    # Directional phase-to-program HBM byte conservation (zero subtraction hacks!)
    sum_ph_r = sum(int(ph["hbm_read_bytes"]) for ph in pred_meta["phase_breakdowns"])
    sum_ph_w = sum(int(ph["hbm_write_bytes"]) for ph in pred_meta["phase_breakdowns"])
    assert sum_ph_r == pred_meta["resource_summary"].hbm_read_bytes
    assert sum_ph_w == pred_meta["resource_summary"].hbm_write_bytes

    # Plan B: implicit scratch synthesis when no explicit scratch access is modeled
    k0_implicit_only = KernelPlan("k0", "main", grid0, lv_cliff, loop_phases=(loop0,), scratch_write_bytes=393_216)
    k0_none = KernelPlan("k0", "main", grid0, lv_cliff, loop_phases=(loop0,), scratch_write_bytes=0)
    pred_imp = predict_program_plan(ProgramPlan("p_imp", op.operator_id, "s", (k0_implicit_only,)), op, hw_profile, ctx_stream)
    pred_none = predict_program_plan(ProgramPlan("p_none", op.operator_id, "s", (k0_none,)), op, hw_profile, ctx_stream)
    assert pred_imp["T_body_us"] > pred_none["T_body_us"]
    assert pred_imp["resource_summary"].hbm_write_bytes > pred_none["resource_summary"].hbm_write_bytes

    # Standalone boundary addon charged ONCE per multi-kernel program
    pred_full_mode = predict_program_plan(prog_with_meta, op, hw_profile, ctx_full)
    assert math.isclose(pred_meta["T_full_us"], pred_full_mode["predicted_total_us"], rel_tol=1e-12)
    standalone_delta_2k = pred_meta["T_full_us"] - pred_meta["T_body_us"]
    standalone_delta_1k = pred_imp["T_full_us"] - pred_imp["T_body_us"]
    assert standalone_delta_2k > 0.0
    assert math.isclose(standalone_delta_2k, standalone_delta_1k, rel_tol=1e-9)

    # `prediction_interval_us` is None, while `occupancy_sensitivity_interval_us` captures cliff sensitivity
    assert pred_meta["prediction_interval_us"] is None
    lo_b, hi_b = pred_meta["occupancy_sensitivity_interval_us"]
    assert hi_b > lo_b
    pred_diag = predict_program_plan(
        prog_with_meta,
        op,
        hw_profile,
        ctx_stream,
        compiled_resources_by_kernel={"k0": {"vector_regs": 64, "scalar_regs": 24}, "k1": {"vector_regs": 32}},
    )
    assert pred_diag["prediction_interval_us"] is None
    lo_d, hi_d = pred_diag["occupancy_sensitivity_interval_us"]
    assert math.isclose(lo_d, hi_d, rel_tol=1e-12)

    # Multi-kernel occupancy cliff on secondary kernel `k1` (when `k0` has stable occupancy!)
    k0_stable = replace(k0_explicit_with_meta, live_values=lv_stable)
    k1_cliff = KernelPlan(
        "k1_cliff",
        "merge",
        grid0,
        lv_cliff,
        loop_phases=(loop0,),
        scratch_read_bytes=393_216,
    )
    prog_k1_cliff = ProgramPlan("p_k1_cliff", op.operator_id, "split_k", (k0_stable, k1_cliff))
    pred_k1_cliff = predict_program_plan(prog_k1_cliff, op, hw_profile, ctx_stream)
    assert len(pred_k1_cliff["residency_by_kernel"]["k0"]["alternative_capacities"]) == 1
    assert len(pred_k1_cliff["residency_by_kernel"]["k1_cliff"]["alternative_capacities"]) > 1
    lo_k1, hi_k1 = pred_k1_cliff["occupancy_sensitivity_interval_us"]
    assert hi_k1 > lo_k1


def test_simulate_default_candidates_and_permutation_invariance(hw_profile: HardwareProfile) -> None:
    """Verify `simulate` reports clean unsupported without `candidate_plans` (pre-R2) and is permutation-invariant on explicit plans."""
    ctx = ExecutionContext(context_id="ctx_sim", timing_mode="stream_amortized", cache_protocol="rotate_all")
    op = _make_gemm_spec(m=1, n=6144, k=4096, dtype="fp16")

    # 1. With closed operator templates deleted in R0 and generic lowering (R2) not yet attached:
    assert build_default_candidate_plans(op, hw_profile, ctx) == ()
    res_no_cands = simulate(op, hw_profile, ctx, candidate_plans=None)
    assert isinstance(res_no_cands, OperatorResult)
    assert res_no_cands.support_status == "unsupported"
    assert res_no_cands.coverage_status == "unsupported"
    assert res_no_cands.evidence_status == "unsupported"
    assert res_no_cands.T_hw_attainable_us is None
    assert res_no_cands.selected_plan is None
    assert any("generic lowering (R2) not yet attached" in lim for lim in res_no_cands.limitations)

    # 2. With explicit generic ProgramPlan candidates, selection is strictly permutation-invariant:
    cands = []
    for idx, (ctas, threads, span_b) in enumerate(((1536, 128, 128), (768, 256, 256), (384, 256, 512))):
        total_b = 6144 * 4096 * 2
        grid_i = GridPlan((ctas, 1, 1), threads, (ctas,), productive_ctas=ctas)
        mem_i = MemoryAccess(
            access_id=f"rd_b_{idx}",
            allocation_id="B",
            direction="read",
            element_bytes=2,
            vector_bytes_per_lane=16,
            lane_address_pattern="strided",
            active_lanes_per_wave=64,
            row_pitch_bytes=8192,
            cta_contiguous_span_bytes=span_b,
            unique_bytes=total_b,
            allocated_bytes=total_b,
            issued_bytes_per_cta=total_b // ctas,
            issued_byte_scope="per_cta_per_phase",
        )
        out_b = 1 * 6144 * 2
        mem_out = MemoryAccess(
            access_id=f"wr_c_{idx}",
            allocation_id="C",
            direction="write",
            element_bytes=2,
            vector_bytes_per_lane=8,
            lane_address_pattern="contiguous",
            active_lanes_per_wave=16,
            row_pitch_bytes=out_b,
            cta_contiguous_span_bytes=128,
            unique_bytes=out_b,
            allocated_bytes=out_b,
            issued_bytes_per_cta=max(16, out_b // ctas),
            issued_byte_scope="per_cta_per_phase",
        )
        loop_i = LoopPhase(
            phase_id=f"main_{idx}",
            iterations=1,
            instructions=(
                InstructionGroup(
                    f"fma_{idx}",
                    "fma",
                    float((2 * 6144 * 4096) // (ctas * threads)),
                    "lane_step",
                    "fp32",
                    8,
                    2,
                ),
            ),
            memory_accesses=(mem_i, mem_out),
            edges=(DependencyEdge(f"rd_b_{idx}", f"fma_{idx}", kind="memory_wait"),),
        )
        kp_i = KernelPlan(
            f"k0_{idx}",
            "main",
            grid_i,
            LiveValueEstimate(8, 8, 4, 0, 8, 4),
            loop_phases=(loop_i,),
        )
        cands.append(ProgramPlan(f"cand_plan_{idx}", op.operator_id, f"tiled_v{idx}", (kp_i,)))

    res_baseline = simulate(op, hw_profile, ctx, candidate_plans=cands)
    assert isinstance(res_baseline, OperatorResult)
    assert res_baseline.support_status == "supported"
    assert res_baseline.T_hw_attainable_us is not None and res_baseline.T_hw_attainable_us > 0.0
    assert res_baseline.L_bound_strict_us is None
    assert res_baseline.L_ref_empirical_us is not None and res_baseline.L_ref_empirical_us > 0.0
    assert res_baseline.prediction_interval_us is None
    assert res_baseline.occupancy_sensitivity_interval_us is not None
    assert res_baseline.occupancy_sensitivity_interval_us[0] <= res_baseline.occupancy_sensitivity_interval_us[1]
    assert res_baseline.selected_plan is not None
    assert len(res_baseline.alternatives) == 3

    rng = random.Random(42)
    for _ in range(5):
        shuffled = list(cands)
        rng.shuffle(shuffled)
        res_shuf = simulate(op, hw_profile, ctx, candidate_plans=shuffled)
        assert res_shuf.selected_plan.plan_id == res_baseline.selected_plan.plan_id
        assert math.isclose(res_shuf.T_hw_attainable_us, res_baseline.T_hw_attainable_us, rel_tol=1e-12)
        assert res_shuf.prediction_interval_us is None
        assert res_shuf.occupancy_sensitivity_interval_us == res_baseline.occupancy_sensitivity_interval_us
        assert [a.plan_id for a in res_shuf.alternatives] == [a.plan_id for a in res_baseline.alternatives]


def test_partition_w_regression_artifacts_and_binding_scorecard_schema() -> None:
    """Verify frozen Partition W artifacts satisfy P2.1-P2.4, P2.10 and honest binding scorecard schema."""
    assert BLIND_PREDS_PATH.is_file(), "Missing partition_w_blind_predictions.json"
    assert DIAG_PREDS_PATH.is_file(), "Missing partition_w_diagnostic_predictions.json"
    assert REPORT_PATH.is_file(), "Missing partition_w_regression_report.json"

    blind_preds = json.loads(BLIND_PREDS_PATH.read_text(encoding="utf-8"))
    diag_preds = json.loads(DIAG_PREDS_PATH.read_text(encoding="utf-8"))
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    # Blind isolation & permutation invariance
    assert blind_preds["zero_leakage_audit_passed"] is True
    assert blind_preds["scorer_key_accessed"] is False
    assert blind_preds["permutation_invariance_verified"] is True
    assert blind_preds["permutation_invariance_cases_checked"] == 22
    assert blind_preds["total_programs"] == 154

    # Diagnostic frozen-blind linkage
    assert diag_preds["total_programs"] == 154
    assert diag_preds["pre_existing_frozen_blind_predictions_sha256"] == report["frozen_blind_predictions_sha256"]

    # Structural & physical conservation gates (P2.1, P2.2, P2.3, P2.4, P2.10)
    gates = report["gates"]
    assert gates["P2.1_corpus_accounting"]["passed"] is True
    assert gates["P2.2_program_reconstruction"]["passed"] is True
    assert gates["P2.3_leakage_isolation"]["passed"] is True
    assert gates["P2.3_leakage_isolation"]["observed"]["blind_runner_ast_clean"] is True
    assert gates["P2.4_physical_correctness"]["passed"] is True
    assert gates["P2.10_architecture"]["passed"] is True

    # Honest strict bound applicability reporting (never implying 138 strict bounds passed when 0 apply!)
    p24_obs = gates["P2.4_physical_correctness"]["observed"]
    assert p24_obs["strict_bound_applicable_count"] == 0
    assert "N/A" in p24_obs["strict_bound_status"]
    assert p24_obs["conservation_failures"] == 0
    assert p24_obs["program_tracks_checked"] == 308
    assert p24_obs["phases_checked"] > 0

    # Honest evidence status, occupancy sensitivity (not prediction interval), and Blind vs Diagnostic diff summary
    assert "evidence_status_counts" in report
    assert sum(report["evidence_status_counts"]["blind"].values()) == 138
    assert sum(report["evidence_status_counts"]["diagnostic"].values()) == 138

    assert "occupancy_sensitivity_summary" in report
    assert report["occupancy_sensitivity_summary"]["semantics"] == "occupancy_sensitivity_not_prediction_interval"
    assert "exact_interval_containment_count" not in report["accuracy_by_stratum"]["verified_138"]["blind_T_body"]

    assert "blind_vs_diagnostic_diff_summary" in report
    assert report["blind_vs_diagnostic_diff_summary"]["verified_total"] == 138
    assert report["blind_vs_diagnostic_diff_summary"]["two_kernel_verified_total"] == 62

    # Unconditional frozen selection vs conditional verified-pool selection
    sel = report["selection_summary"]
    assert "unconditional_frozen_selection" in sel
    assert "conditional_verified_pool_selection" in sel
    uncond_b = sel["unconditional_frozen_selection"]["blind_T_body"]
    assert uncond_b["multi_choice_cases"] == 20
    assert uncond_b["verified_pick_count"] + uncond_b["unverified_pick_count"] == 20

    # Residency SDK vs physical separation
    res_reg = report["targeted_regressions"]["6_residency_blind_vs_diagnostic"]
    assert "sdk_occupancy_agreement" in res_reg["comparison_basis"]
    assert res_reg["primary_st_regs_observed_count"] == 0
    assert res_reg["all_launches_st_regs_observed_count"] == 0
    assert res_reg["physical_occupancy_verified_count"] == 0
    assert res_reg["sdk_diagnostic_exact_pct"] >= 97.0
    assert res_reg["sdk_blind_exact_pct"] >= 80.0

    # Gate P2.9 is genuinely computed (NOT hardcoded True!) with 100% tail audit completeness
    p29_obs = gates["P2.9_tail_failures"]["observed"]
    assert p29_obs["audit_complete"] is True
    assert p29_obs["total_verified_scored"] == 138
    assert p29_obs["silent_exclusions_count"] == 0
    assert p29_obs["missing_diagnoses_count"] == 0
    assert p29_obs["counts_reconciled_with_strata"] is True
    expected_p29 = bool(
        p29_obs["audit_complete"]
        and p29_obs["blind_T_body_gt_2x_count"] == 0
        and p29_obs["diagnostic_T_body_gt_2x_count"] == 0
    )
    assert gates["P2.9_tail_failures"]["passed"] is expected_p29
    for tr_outliers in report["outliers_gt_2x"].values():
        for item in tr_outliers:
            assert "suspected_cause" in item and str(item["suspected_cause"]).strip()
            assert "diagnosis" not in item


def test_gate25_importer_zero_impossible_allocations_zero_input_scratch_and_lock2_cold_ring(
    hw_profile: HardwareProfile,
) -> None:
    """Gate #2.5 Test 7: Verify 0 `unique_bytes > allocated_bytes`, 0 inputs charged as scratch, and Lock-2 `cold_ring` cache protocols."""
    from gpu_perf_sim.validation.regression.partition_w_importer import import_partition_w_corpus

    blind, scorer = import_partition_w_corpus()
    assert len(scorer["programs"]) == 154

    case_proto = {
        str(c["case_id"]): str(c["execution_context"]["cache_protocol"])
        for c in blind["cases"]
    }
    assert case_proto["w4_dit_adaln_gelu_res_bf16"] == "warm_cache"
    assert case_proto["w3_rmsnorm_fp32_96x12288"] == "rotate_all"
    assert case_proto["w3_layernorm_fp32_24x49152"] == "rotate_all"
    assert case_proto["w3_softmax_fp32_128x8192"] == "rotate_all"
    assert case_proto["w4_multihead_qk_rmsnorm_9600x128"] == "rotate_all"

    checked_plans = 0
    checked_accesses = 0
    for case_entry in blind["cases"]:
        cid = str(case_entry["case_id"])
        op_spec = OperatorSpec.from_dict(case_entry["operator_spec"])
        ctx = ExecutionContext.from_dict(case_entry["execution_context"])
        for cand_entry in case_entry["candidates"]:
            raw_plan = cand_entry["program_plan"]
            for rk in raw_plan["kernels"]:
                for pfield in ("prologue_phases", "loop_phases", "epilogue_phases"):
                    for rph in rk.get(pfield, ()):
                        for racc in rph.get("memory_accesses", ()):
                            assert racc["allocated_bytes"] is not None
                            assert 0 <= int(racc["unique_bytes"]) <= int(racc["allocated_bytes"]), (
                                f"Impossible byte record on {cid}: {racc}"
                            )
                            assert racc["allocation_ownership"] in {
                                "input",
                                "output",
                                "scratch",
                                "persistent_state",
                            }, f"Missing explicit allocation_ownership on {cid}: {racc}"

            plan = ProgramPlan.from_dict(raw_plan)
            checked_plans += 1
            scratch_allocs: dict[str, int] = {}
            for kp in plan.kernels:
                for ph in kp.all_phases:
                    for acc in ph.memory_accesses:
                        checked_accesses += 1
                        assert acc.allocated_bytes is not None
                        assert 0 <= acc.unique_bytes <= acc.allocated_bytes
                        if acc.allocation_ownership == "input":
                            assert acc.access_role != "scratch"
                        elif acc.allocation_ownership == "scratch" and acc.direction not in {
                            "shared_read",
                            "shared_write",
                        }:
                            scratch_allocs[acc.allocation_id] = max(
                                scratch_allocs.get(acc.allocation_id, 0),
                                int(acc.allocated_bytes),
                            )

            assert plan.declared_scratch_allocated_bytes == sum(scratch_allocs.values())

            # Spot-verify RoPE and Weighted Gather single-kernel plans charge 0 workspace_bytes for input metadata!
            if cid in {"w4_strided_rope_kv_scatter_aligned", "w4_weighted_gather_layernorm_bf16"} and plan.num_kernels == 1:
                pred = predict_program_plan(plan, op_spec, hw_profile, ctx)
                assert pred["declared_scratch_allocated_bytes"] == 0
                assert pred["workspace_bytes"] == 0
                if cid == "w4_strided_rope_kv_scatter_aligned":
                    assert pred["resource_summary"].hbm_write_bytes == 524_288

    assert checked_plans == 154
    assert checked_accesses >= 300

