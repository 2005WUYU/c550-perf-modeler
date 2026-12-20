"""CPU-only verification suite for R2-B: CompiledProfile, Vectorized P33, Cohort Compression,
Fast Full-Physics `evaluate_numeric`, Zero-Token `bounds.py`, and 4-Field Stage-2 Composition Contract.
"""

from __future__ import annotations

import copy
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
import pytest

from gpu_perf_sim.analysis.semantics import analyze_workload
from gpu_perf_sim.op_sim.bounds import (
    compute_empirical_reference,
    compute_strict_bounds,
    derive_compulsory_work,
)
from gpu_perf_sim.op_sim.compute import estimate_phase_compute_service
from gpu_perf_sim.op_sim.memory import (
    _DISPERSION_GLOBAL_CACHE,
    _local_linear_ridge_eval_mode_arrays,
    _local_linear_ridge_eval_scalar_reference,
    compute_l2_cache_interface,
    make_cohort_memory_estimator,
    prepare_phase_memory_service,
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
from gpu_perf_sim.op_sim.predict import (
    NumericPlanScore,
    compute_peak_workspace_liveness,
    evaluate_numeric,
    evaluate_program_plan,
    materialize_report,
    predict_program_plan,
    simulate,
)
from gpu_perf_sim.op_sim.profile import (
    CompiledProfile,
    HardwareProfile,
    compile_profile,
    context_digest,
    profile_digest,
)
from gpu_perf_sim.op_sim.residency import evaluate_residency
from gpu_perf_sim.op_sim.scheduler import build_phase_resource_vectors, schedule_loop_phase
from gpu_perf_sim.op_sim.specs import (
    CommOccupancy,
    CompositionRecord,
    EvaluatedProgramPlan,
    ExecutionContext,
    NumericalContract,
    OperatorSpec,
    TemporaryAllocation,
    TensorSpec,
)
from gpu_perf_sim.spec import (
    Axis,
    DType,
    Domain,
    Load,
    NumericalContract as SpecNumericalContract,
    Reduce,
    StoreOutput,
    TensorView,
    Unary,
    WorkloadSpec,
    ax,
)

_GATE2_PATH = Path(__file__).resolve().parent / "test_gate2_purity.py"
_GATE2_SPEC = importlib.util.spec_from_file_location("_gate2_purity_r2b", _GATE2_PATH)
assert _GATE2_SPEC is not None and _GATE2_SPEC.loader is not None
_GATE2_MOD = importlib.util.module_from_spec(_GATE2_SPEC)
_GATE2_SPEC.loader.exec_module(_GATE2_MOD)

FORBIDDEN_OPERATOR_FAMILY_TOKENS = _GATE2_MOD.FORBIDDEN_OPERATOR_FAMILY_TOKENS
FORBIDDEN_STRICT_ZERO_TOKENS = _GATE2_MOD.FORBIDDEN_STRICT_ZERO_TOKENS
TRANSITIONAL_OPERATOR_TOKEN_LINE_CAPS = _GATE2_MOD.TRANSITIONAL_OPERATOR_TOKEN_LINE_CAPS
scan_lexical_tokens = _GATE2_MOD.scan_lexical_tokens


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HW_PROFILE_V1_1_PATH = PROJECT_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_1.json"
BLIND_MANIFEST_PATH = (
    PROJECT_ROOT / "validation" / "regression" / "manifests" / "partition_w_blind_manifest.json"
)


@pytest.fixture(scope="module")
def hw_profile() -> HardwareProfile:
    assert HW_PROFILE_V1_1_PATH.is_file(), f"Missing HardwareProfile at {HW_PROFILE_V1_1_PATH}"
    return HardwareProfile.from_json(HW_PROFILE_V1_1_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def compiled_profile(hw_profile: HardwareProfile) -> CompiledProfile:
    return compile_profile(hw_profile)


def _make_bilinear_op(m: int = 16, n: int = 6144, k: int = 4096, dtype: str = "bf16") -> OperatorSpec:
    return OperatorSpec(
        operator_id=f"bilinear_{m}x{n}x{k}_{dtype}",
        family="contraction",
        tensors=(
            TensorSpec("A", (m, k), dtype, is_input=True, is_output=False),
            TensorSpec("B", (n, k), dtype, is_input=True, is_output=False),
            TensorSpec("C", (m, n), dtype, is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract(compute_dtype=dtype, accum_dtype="fp32", output_dtype=dtype),
        params={"M": m, "N": n, "K": k},
    )


def test_1_compiled_profile_caching_and_vectorized_p33_accuracy_and_speedup(
    hw_profile: HardwareProfile,
    compiled_profile: CompiledProfile,
) -> None:
    """Verify CompiledProfile immutability/caching and vectorized FP64 P33 `<= 1e-12` accuracy & massive speedup."""
    # Deterministic digests & singleton CompiledProfile caching
    d1 = profile_digest(hw_profile)
    d2 = profile_digest(compiled_profile)
    assert len(d1) == 64 and d1 == d2 == compiled_profile.profile_digest
    assert compile_profile(hw_profile) is compiled_profile
    assert compile_profile(compiled_profile) is compiled_profile

    ctx_a = ExecutionContext("ctx_a", timing_mode="stream_amortized", cache_protocol="stage2_carried", input_l2_warm_bytes={"A": 4096, "B": 8192})
    ctx_b = ExecutionContext("ctx_a", timing_mode="stream_amortized", cache_protocol="stage2_carried", input_l2_warm_bytes={"B": 8192, "A": 4096})
    assert context_digest(ctx_a) == context_digest(ctx_b)

    # Pre-extracted scalars & unmeasured v1.1 graph replay
    assert compiled_profile.cu_count == 104
    assert compiled_profile.wave_width == 64
    assert compiled_profile.l2_capacity_bytes is not None and compiled_profile.l2_capacity_bytes > 0
    assert compiled_profile.batched64_device_us > 0.0
    assert compiled_profile.isolated_device_us > compiled_profile.batched64_device_us
    assert math.isclose(
        compiled_profile.standalone_delta_us,
        compiled_profile.isolated_device_us - compiled_profile.batched64_device_us,
        rel_tol=1e-12,
    )
    assert compiled_profile.graph_replay_model is None

    # Compare vectorized FP64 P33 vs reference scalar local-linear ridge across ALL 596 anchors + 128 interpolated points
    p33 = compiled_profile.p33
    assert p33 is not None
    assert len(p33.z_tr) == 596

    z0_to_mode: Dict[float, str] = {}
    for m_name, idxs in p33.global_indices_by_mode.items():
        if idxs:
            z0_to_mode[round(p33.z_tr[idxs[0]][0], 6)] = m_name

    queries: List[Tuple[float, ...]] = list(p33.z_tr)
    for idx in range(128):
        za = p33.z_tr[(idx * 7) % len(p33.z_tr)]
        zb = p33.z_tr[(idx * 13 + 5) % len(p33.z_tr)]
        if za[0] != zb[0]:
            zb = next(z for z in p33.z_tr if z[0] == za[0] and z != za)
        alpha = float((idx % 7) + 1) / 8.0
        zq = tuple([za[0]] + [za[j] * (1.0 - alpha) + zb[j] * alpha for j in range(1, len(za))])
        queries.append(zq)
    assert len(queries) == 596 + 128

    prepared_queries = [
        (z0_to_mode[round(zq[0], 6)], np.asarray(zq[1:], dtype=np.float64), zq)
        for zq in queries
    ]

    max_rel_diff = 0.0
    for mode_str, zq_rest, zq in prepared_queries:
        pred_ln_vec, dist_vec, peers_vec, _ = _local_linear_ridge_eval_mode_arrays(
            p33.z_rest_by_mode[mode_str],
            p33.y_by_mode[mode_str],
            zq_rest,
            p33.inv_2hc2,
            p33.inv_2hl2,
            p33.ridge,
            weight_eps=p33.weight_eps,
            intercept_eps=p33.intercept_eps,
        )
        pred_ln_scl, dist_scl, peers_scl, _ = _local_linear_ridge_eval_scalar_reference(
            p33.z_tr,
            p33.y_tr,
            zq,
            p33.hc,
            p33.hl,
            p33.ridge,
            weight_eps=p33.weight_eps,
            intercept_eps=p33.intercept_eps,
        )
        assert peers_vec == peers_scl
        assert math.isclose(dist_vec, dist_scl, rel_tol=1e-12, abs_tol=1e-12)
        bw_vec = math.exp(pred_ln_vec)
        bw_scl = math.exp(pred_ln_scl)
        rel_diff = abs(bw_vec - bw_scl) / max(1e-12, abs(bw_scl))
        max_rel_diff = max(max_rel_diff, rel_diff)

    assert max_rel_diff <= 1e-12, f"Vectorized P33 max_rel_diff={max_rel_diff:.3e} exceeded 1e-12"

    # Benchmark scalar vs vectorized P33 us/query
    t_s0 = time.perf_counter()
    for _, _, zq in prepared_queries:
        _ = _local_linear_ridge_eval_scalar_reference(
            p33.z_tr,
            p33.y_tr,
            zq,
            p33.hc,
            p33.hl,
            p33.ridge,
            weight_eps=p33.weight_eps,
            intercept_eps=p33.intercept_eps,
        )
    scalar_us_per_query = (time.perf_counter() - t_s0) * 1.0e6 / float(len(prepared_queries))

    reps_vec = 8
    t_v0 = time.perf_counter()
    for _ in range(reps_vec):
        for mode_str, zq_rest, _ in prepared_queries:
            _ = _local_linear_ridge_eval_mode_arrays(
                p33.z_rest_by_mode[mode_str],
                p33.y_by_mode[mode_str],
                zq_rest,
                p33.inv_2hc2,
                p33.inv_2hl2,
                p33.ridge,
                weight_eps=p33.weight_eps,
                intercept_eps=p33.intercept_eps,
            )
    vec_us_per_query = (time.perf_counter() - t_v0) * 1.0e6 / float(reps_vec * len(prepared_queries))
    speedup = scalar_us_per_query / max(1e-9, vec_us_per_query)

    print(
        f"\n[P33 Benchmark] 724 queries: max_rel_diff={max_rel_diff:.3e}, "
        f"scalar={scalar_us_per_query:.2f} us/query, vectorized={vec_us_per_query:.2f} us/query, "
        f"speedup={speedup:.1f}x"
    )
    assert speedup >= 25.0, f"Expected >=25x P33 vectorization speedup, got {speedup:.2f}x"


@pytest.mark.parametrize("mapping", ("row_fastest", "interleaved"))
def test_2_compressed_interior_cohort_exact_equivalence_100_cohorts(
    compiled_profile: CompiledProfile,
    mapping: str,
) -> None:
    """Verify 100-cohort kernel (`num_cohorts = 100`) compressed vs uncompressed matches to `<= 1e-12`."""
    # At b=2 on 104 CUs, cohort_capacity = 208 CTAs.
    # 99 * 208 + 158 = 20,750 productive CTAs -> 100 cohorts (first=208, 98 interior=208, tail=158).
    productive_ctas = 99 * 208 + 158
    grid_100 = GridPlan(
        (productive_ctas, 1, 1),
        256,
        (productive_ctas,),
        productive_ctas=productive_ctas,
        cta_index_mapping=mapping,
        residency_limit=2,
    )
    lv = LiveValueEstimate(16, 16, 4, 0, 8, 4, scalar_words=24)
    res = evaluate_residency(
        grid_100,
        lv,
        compiled_profile.hw,
        compiled_resources={"vector_regs": 32, "scalar_regs": 24, "shared_bytes": 0},
    )
    ctx = ExecutionContext("ctx_100c", timing_mode="stream_amortized", cache_protocol="rotate_all")

    acc_r = MemoryAccess(
        "rd_x",
        "X",
        "read",
        4,
        16,
        "contiguous",
        64,
        row_pitch_bytes=65536,
        cta_contiguous_span_bytes=65536,
        unique_bytes=productive_ctas * 65536,
        allocated_bytes=productive_ctas * 65536,
        issued_bytes_per_cta=65536,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="input",
    )
    acc_w = MemoryAccess(
        "wr_y",
        "Y",
        "write",
        4,
        16,
        "contiguous",
        64,
        row_pitch_bytes=16384,
        cta_contiguous_span_bytes=16384,
        unique_bytes=productive_ctas * 16384,
        allocated_bytes=productive_ctas * 16384,
        issued_bytes_per_cta=16384,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="output",
    )
    phase_100 = LoopPhase(
        "loop_100_cohorts",
        iterations=8,
        instructions=(InstructionGroup("fma_body", "fma", 64.0, "lane_step", "fp32", 4, 4),),
        memory_accesses=(acc_r, acc_w),
        edges=(DependencyEdge("rd_x", "fma_body", kind="memory_wait"),),
    )

    comp_est = estimate_phase_compute_service(phase_100, grid_100, 2, compiled_profile.hw)
    mem_est, cohort_cb, _ = prepare_phase_memory_service(
        phase_100.memory_accesses,
        grid_100,
        res,
        compiled_profile,
        ctx,
        iterations=8,
    )

    # 1. Compressed evaluation (evaluates cohort 0, cohort 1 ONCE with rep=98, and cohort 99)
    compressed_calls: List[Tuple[int, int]] = []
    orig_cb = cohort_cb

    def _counting_compressed_cb(c_grid: GridPlan, b_c: int, *, cohort_start_cta: int = 0) -> ServiceEstimate:
        compressed_calls.append((cohort_start_cta, c_grid.productive_ctas))
        return orig_cb(c_grid, b_c, cohort_start_cta=cohort_start_cta)

    setattr(_counting_compressed_cb, "_is_interior_shift_invariant", True)

    sched_compressed = schedule_loop_phase(
        phase_100,
        comp_est,
        mem_est,
        grid_100,
        2,
        compiled_profile,
        cohort_memory_estimator=_counting_compressed_cb,
        numeric_only=False,
    )
    sched_compressed_num = schedule_loop_phase(
        phase_100,
        comp_est,
        mem_est,
        grid_100,
        2,
        compiled_profile,
        cohort_memory_estimator=cohort_cb,
        numeric_only=True,
    )

    assert len(compressed_calls) == 3
    assert compressed_calls == [(0, 208), (208, 208), (99 * 208, 158)]
    assert sched_compressed["cohorts"] == 100
    assert len(sched_compressed["cohort_details"]) == 100
    assert len(sched_compressed["compressed_cohort_slices"]) == 3
    assert [s["repetition_count"] for s in sched_compressed["compressed_cohort_slices"]] == [1, 98, 1]
    assert sched_compressed_num["cohort_details"] == []
    assert len(sched_compressed_num["compressed_cohort_slices"]) == 3

    # 2. Forced uncompressed evaluation across all 100 cohorts (no invariance attribute on callback)
    uncompressed_calls: List[Tuple[int, int]] = []

    def _uncompressed_cb(c_grid: GridPlan, b_c: int, *, cohort_start_cta: int = 0) -> ServiceEstimate:
        uncompressed_calls.append((cohort_start_cta, c_grid.productive_ctas))
        return orig_cb(c_grid, b_c, cohort_start_cta=cohort_start_cta)

    sched_uncompressed = schedule_loop_phase(
        phase_100,
        comp_est,
        mem_est,
        grid_100,
        2,
        compiled_profile,
        cohort_memory_estimator=_uncompressed_cb,
        numeric_only=False,
    )
    assert len(uncompressed_calls) == 100

    for metric_key in (
        "time_ns",
        "time_us",
        "compute_resource_ns",
        "memory_resource_ns",
        "dependency_bound_ns",
        "hbm_read_bytes",
        "hbm_write_bytes",
        "l2_bytes",
        "useful_read_bytes",
        "useful_write_bytes",
        "transaction_read_bytes",
        "transaction_write_bytes",
    ):
        v_comp = float(sched_compressed[metric_key])
        v_num = float(sched_compressed_num[metric_key])
        v_uncomp = float(sched_uncompressed[metric_key])
        assert math.isclose(v_comp, v_uncomp, rel_tol=1e-12, abs_tol=1e-12), (
            f"Compressed vs uncompressed mismatch on {metric_key}: {v_comp} vs {v_uncomp}"
        )
        assert math.isclose(v_num, v_uncomp, rel_tol=1e-12, abs_tol=1e-12)


def test_3_evaluate_numeric_equivalence_and_400_plan_benchmark(
    hw_profile: HardwareProfile,
    compiled_profile: CompiledProfile,
) -> None:
    """Verify `evaluate_numeric` matches `predict_program_plan` to `<= 1e-12` and benchmark 400 candidate plans."""
    assert BLIND_MANIFEST_PATH.is_file()
    blind = json.loads(BLIND_MANIFEST_PATH.read_text(encoding="utf-8"))

    corpus_plans: List[Tuple[ProgramPlan, OperatorSpec, ExecutionContext]] = []
    max_rel_diff = 0.0
    for case_entry in blind["cases"]:
        op = OperatorSpec.from_dict(case_entry["operator_spec"])
        ctx = ExecutionContext.from_dict(case_entry["execution_context"])
        for cand_entry in case_entry["candidates"]:
            plan = ProgramPlan.from_dict(cand_entry["program_plan"])
            corpus_plans.append((plan, op, ctx))
            score = evaluate_numeric(plan, op, compiled_profile, ctx)
            full_pred = predict_program_plan(plan, op, hw_profile, ctx)
            assert isinstance(score, NumericPlanScore)
            assert score.support_status == full_pred["support_status"]
            assert score.coverage_status == full_pred["coverage_status"]
            assert score.dominant_bottleneck == full_pred["dominant_bottleneck"]
            assert score.hbm_read_bytes == full_pred["resource_summary"].hbm_read_bytes
            assert score.hbm_write_bytes == full_pred["resource_summary"].hbm_write_bytes
            assert score.peak_workspace_bytes == full_pred["workspace_bytes"]
            for t_attr, t_key in (
                ("T_body_us", "T_body_us"),
                ("T_full_us", "T_full_us"),
                ("device_body_us", "device_body_us"),
                ("predicted_total_us", "predicted_total_us"),
            ):
                va = float(getattr(score, t_attr))
                vb = float(full_pred[t_key])
                rel = abs(va - vb) / max(1e-12, abs(vb))
                max_rel_diff = max(max_rel_diff, rel)
                assert rel <= 1e-12

    assert len(corpus_plans) == 154
    assert max_rel_diff <= 1e-12

    # Construct 400 realistic candidate plans for incremental strategy/beam search
    # (100 distinct base tiling/split/staging plans + 300 local rewrite mutations varying
    # register liveness, unroll, pipeline depth, barriers, epilogue fusion, or split merge)
    M, N, K = 16, 6144, 4096
    op_bench = _make_bilinear_op(M, N, K, "bf16")
    ctx_bench = ExecutionContext("ctx_bench_400", timing_mode="stream_amortized", cache_protocol="rotate_all")

    base_100: List[ProgramPlan] = []
    b_idx = 0
    for tile_n in (32, 64, 96, 128, 192):
        for threads in (64, 128, 256, 512):
            for split_k in (1, 2, 4, 8, 16):
                n_tiles = math.ceil(N / tile_n)
                ctas = n_tiles * split_k
                k_per_split = K // split_k
                iters = max(1, k_per_split // 64)
                stg_mode = "async_global_to_shared" if (b_idx % 2 == 1) else None
                stg_depth = 2 if stg_mode else 1
                grid_m = GridPlan(
                    (ctas, 1, 1),
                    threads,
                    (n_tiles, split_k),
                    productive_ctas=ctas,
                    cta_index_mapping="split_fastest" if split_k > 1 else "row_fastest",
                )
                lv_m = LiveValueEstimate(16, 16, 4, 0, 8, 4, shared_static_bytes=8192 if stg_mode else 0)
                acc_a = MemoryAccess(
                    "rd_a",
                    "A",
                    "staged_global_to_shared" if stg_mode else "read",
                    2,
                    16,
                    "broadcast",
                    min(64, threads),
                    row_pitch_bytes=K * 2,
                    cta_contiguous_span_bytes=128,
                    unique_bytes=M * K * 2,
                    allocated_bytes=M * K * 2,
                    issued_bytes_per_cta=(M * k_per_split * 2) // max(1, iters),
                    allocation_ownership="input",
                )
                acc_b = MemoryAccess(
                    "rd_b",
                    "B",
                    "staged_global_to_shared" if stg_mode else "read",
                    2,
                    16,
                    "strided",
                    64,
                    row_pitch_bytes=K * 2,
                    cta_contiguous_span_bytes=min(512, tile_n * 2),
                    unique_bytes=N * K * 2,
                    allocated_bytes=N * K * 2,
                    issued_bytes_per_cta=(tile_n * k_per_split * 2) // max(1, iters),
                    allocation_ownership="input",
                )
                mma_g = InstructionGroup(
                    "mma_main",
                    "16x16x16_bf16",
                    float(max(1, (2 * M * tile_n * 64) // (max(1, threads // 64) * 8192))),
                    "matrix_wave_inst",
                    "bf16",
                    4,
                )
                lp_m = LoopPhase(
                    "main_loop",
                    iters,
                    (mma_g,),
                    (acc_a, acc_b),
                    edges=(DependencyEdge("rd_b", "mma_main", kind="barrier" if stg_mode else "memory_wait"),),
                    barriers_per_iter=2 if stg_mode else 0,
                    staging_mode=stg_mode,
                    staging_depth=stg_depth,
                )
                acc_c = MemoryAccess(
                    "wr_c",
                    "C",
                    "write",
                    2,
                    8,
                    "contiguous",
                    min(64, tile_n),
                    row_pitch_bytes=N * 2,
                    cta_contiguous_span_bytes=tile_n * 2,
                    unique_bytes=M * N * 2,
                    allocated_bytes=M * N * 2,
                    issued_bytes_per_cta=M * tile_n * 2,
                    issued_byte_scope="per_cta_per_phase",
                    allocation_ownership="output",
                )
                ep_m = LoopPhase("epi_c", 1, (), (acc_c,))
                kp0 = KernelPlan(f"k0_{b_idx}", "single", grid_m, lv_m, loop_phases=(lp_m,), epilogue_phases=(ep_m,))
                base_100.append(ProgramPlan(f"cand_base_{b_idx}", op_bench.operator_id, "tiled_mma", (kp0,)))
                b_idx += 1

    candidates_400: List[ProgramPlan] = list(base_100)
    for m_idx in range(300):
        parent = base_100[m_idx % 100]
        pk0 = parent.kernels[0]
        mut_lv = replace(
            pk0.live_values,
            unroll_factor=1 + (m_idx % 4),
            pipeline_depth=1 + (m_idx % 3),
            fragment_words=8 + 4 * (m_idx % 4),
        )
        mut_k0 = replace(pk0, kernel_id=f"{pk0.kernel_id}_m{m_idx}", live_values=mut_lv)
        candidates_400.append(
            replace(parent, plan_id=f"cand_mut_{m_idx}", kernels=(mut_k0,))
        )
    assert len(candidates_400) == 400

    _DISPERSION_GLOBAL_CACHE.clear()
    fresh_raw = hw_profile.to_dict()
    fresh_raw["profile_id"] = "metax-v1_1-400plan-bench"
    comp_fresh = compile_profile(HardwareProfile.from_dict(fresh_raw))

    t0 = time.perf_counter()
    scores_400 = [evaluate_numeric(p, op_bench, comp_fresh, ctx_bench) for p in candidates_400]
    total_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_plan = total_ms / 400.0

    t1 = time.perf_counter()
    scores_400_warm = [evaluate_numeric(p, op_bench, comp_fresh, ctx_bench) for p in candidates_400]
    warm_ms = (time.perf_counter() - t1) * 1000.0
    warm_ms_per_plan = warm_ms / 400.0

    print(
        f"\n[evaluate_numeric 400-Plan Benchmark] cold-start search={total_ms:.2f} ms "
        f"({ms_per_plan:.4f} ms/plan), warm-memo={warm_ms:.2f} ms ({warm_ms_per_plan:.4f} ms/plan)"
    )
    assert len(scores_400) == 400
    assert all(s.T_body_us > 0.0 for s in scores_400)
    assert all(
        math.isclose(sa.T_body_us, sb.T_body_us, rel_tol=1e-12)
        for sa, sb in zip(scores_400, scores_400_warm)
    )
    assert ms_per_plan < 0.65, f"Expected < 0.65 ms/plan amortized over 400 plans, got {ms_per_plan:.4f} ms/plan"


def test_4_astra_r3_c4_five_workspace_liveness_scenarios(
    compiled_profile: CompiledProfile,
) -> None:
    """Verify all 5 Astra R3 C4 workspace liveness invariants and `workspace_limit_bytes` enforcement."""
    mib = 1024 * 1024
    op = _make_bilinear_op(16, 1024, 1024, "bf16")
    ctx = ExecutionContext("ctx_ws", timing_mode="stream_amortized", cache_protocol="rotate_all")
    grid = GridPlan((16, 1, 1), 128, (16,), productive_ctas=16)
    lv = LiveValueEstimate(8, 8, 0, 0, 4, 2)

    acc_in = MemoryAccess(
        "rd_a",
        "A",
        "read",
        2,
        8,
        "contiguous",
        64,
        unique_bytes=16 * 1024 * 2,
        allocated_bytes=16 * 1024 * 2,
        issued_bytes_per_cta=1024 * 2,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="input",
    )
    acc_out = MemoryAccess(
        "wr_c",
        "C",
        "write",
        2,
        8,
        "contiguous",
        64,
        unique_bytes=16 * 1024 * 2,
        allocated_bytes=16 * 1024 * 2,
        issued_bytes_per_cta=1024 * 2,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="output",
    )

    # Scenario 1: 8 MiB scratch read 100x -> peak_workspace_bytes == 8 MiB (NEVER 800 MiB!)
    acc_scratch_8m = MemoryAccess(
        "rd_scratch_100x",
        "tmp_8m",
        "read",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=8 * mib,
        allocated_bytes=8 * mib,
        issued_bytes_per_cta=(8 * mib) // 16,
        issued_byte_scope="per_cta_per_iteration",
        access_role="scratch",
        allocation_ownership="scratch",
    )
    ph_100x = LoopPhase(
        "loop_100x",
        iterations=100,
        instructions=(InstructionGroup("fma0", "fma", 16.0, "lane_step", "fp32", 2),),
        memory_accesses=(acc_in, acc_scratch_8m, acc_out),
    )
    kp_100x = KernelPlan(
        "k_100x",
        "single",
        grid,
        lv,
        loop_phases=(ph_100x,),
        scratch_read_bytes=800 * mib,  # Deliberate 800 MiB cumulative scratch read traffic!
    )
    ta_8m = TemporaryAllocation("tmp_8m", "gpu:0", 8 * mib, "reg_0", 0, 1)
    plan_s1_explicit = ProgramPlan("ws_s1_explicit", op.operator_id, "s1", (kp_100x,), temporary_allocations=(ta_8m,))
    plan_s1_legacy = ProgramPlan("ws_s1_legacy", op.operator_id, "s1_leg", (kp_100x,))

    for p_s1 in (plan_s1_explicit, plan_s1_legacy):
        ev_s1 = evaluate_program_plan(p_s1, op, compiled_profile, ctx)
        sim_s1 = simulate(op, compiled_profile, ctx, candidate_plans=(p_s1,))
        assert ev_s1.composition.peak_workspace_bytes == 8 * mib
        assert sim_s1.workspace_bytes == 8 * mib
        assert sim_s1.composition is not None and sim_s1.composition.peak_workspace_bytes == 8 * mib

    # Scenario 2: Sequential reusable 8 MiB [0, 1) and 12 MiB [1, 2) -> 12 MiB
    base_ph = LoopPhase("p_io", 1, (InstructionGroup("fma0", "fma", 8.0, "lane_step", "fp32", 2),), (acc_in, acc_out))
    base_kp = KernelPlan("k_io", "single", grid, lv, loop_phases=(base_ph,))
    plan_s2 = ProgramPlan(
        "ws_s2_seq",
        op.operator_id,
        "s2",
        (base_kp,),
        temporary_allocations=(
            TemporaryAllocation("buf_a", "gpu:0", 8 * mib, "reg_a", 0, 1),
            TemporaryAllocation("buf_b", "gpu:0", 12 * mib, "reg_b", 1, 2),
        ),
    )
    ev_s2 = evaluate_program_plan(plan_s2, op, compiled_profile, ctx)
    assert ev_s2.composition.peak_workspace_bytes == 12 * mib
    assert ev_s2.composition.per_device_peak_workspace_bytes == (("gpu:0", 12 * mib),)

    # Scenario 3: Simultaneously live 8 MiB [0, 2) and 12 MiB [1, 2) -> 20 MiB
    plan_s3 = ProgramPlan(
        "ws_s3_sim",
        op.operator_id,
        "s3",
        (base_kp,),
        temporary_allocations=(
            TemporaryAllocation("buf_a", "gpu:0", 8 * mib, "reg_a", 0, 2),
            TemporaryAllocation("buf_b", "gpu:0", 12 * mib, "reg_b", 1, 2),
        ),
    )
    ev_s3 = evaluate_program_plan(plan_s3, op, compiled_profile, ctx)
    assert ev_s3.composition.peak_workspace_bytes == 20 * mib

    # Verify workspace_limit_bytes enforcement (16 MiB allows plan_s2=12 MiB, rejects plan_s3=20 MiB)
    ctx_lim16 = replace(ctx, workspace_limit_bytes=16 * mib)
    assert evaluate_numeric(plan_s2, op, compiled_profile, ctx_lim16).support_status == "supported"
    assert evaluate_numeric(plan_s3, op, compiled_profile, ctx_lim16).support_status == "unsupported"
    res_sel = simulate(op, compiled_profile, ctx_lim16, candidate_plans=(plan_s3, plan_s2))
    assert res_sel.selected_plan is not None and res_sel.selected_plan.plan_id == "ws_s2_seq"
    assert res_sel.workspace_bytes == 12 * mib

    # Scenario 4: Two views of same 8 MiB storage_region -> 8 MiB
    plan_s4 = ProgramPlan(
        "ws_s4_aliased_views",
        op.operator_id,
        "s4",
        (base_kp,),
        temporary_allocations=(
            TemporaryAllocation("view_half", "gpu:0", 4 * mib, "shared_region_0", 0, 2),
            TemporaryAllocation("view_full", "gpu:0", 8 * mib, "shared_region_0", 0, 2),
        ),
    )
    ev_s4 = evaluate_program_plan(plan_s4, op, compiled_profile, ctx)
    assert ev_s4.composition.peak_workspace_bytes == 8 * mib

    # Scenario 5: Pure input/output/persistent-state plan -> 0
    op_state = OperatorSpec(
        operator_id="io_state_op",
        family="recurrent",
        tensors=(
            TensorSpec("X", (16, 1024), "bf16", is_input=True, is_output=False),
            TensorSpec("State", (16, 1024), "fp32", is_input=True, is_output=True, is_persistent_state=True),
            TensorSpec("Y", (16, 1024), "bf16", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
    )
    acc_x = replace(acc_in, allocation_id="X", allocation_ownership="input")
    acc_st = MemoryAccess(
        "rmw_state",
        "State",
        "rmw",
        4,
        16,
        "contiguous",
        64,
        unique_bytes=16 * 1024 * 4,
        allocated_bytes=16 * 1024 * 4,
        issued_bytes_per_cta=1024 * 4,
        issued_byte_scope="per_cta_per_phase",
        allocation_ownership="persistent_state",
    )
    acc_y = replace(acc_out, allocation_id="Y", allocation_ownership="output")
    ph_s5 = LoopPhase("p_s5", 1, (InstructionGroup("fma0", "fma", 8.0, "lane_step", "fp32", 2),), (acc_x, acc_st, acc_y))
    plan_s5 = ProgramPlan("ws_s5_zero", op_state.operator_id, "s5", (KernelPlan("k_s5", "single", grid, lv, loop_phases=(ph_s5,)),))
    ev_s5 = evaluate_program_plan(plan_s5, op_state, compiled_profile, ctx)
    assert ev_s5.composition.peak_workspace_bytes == 0
    assert compute_peak_workspace_liveness(plan_s5, op_state) == (0, ())


def test_5_two_kernel_output_readiness_phase_resolution(
    compiled_profile: CompiledProfile,
) -> None:
    """Verify 2-kernel plan resolves `Y1.ready_phase_id == 'k0_epi'` and `Y2.ready_phase_id == 'k1_epi'`."""
    op_2out = OperatorSpec(
        operator_id="two_output_op",
        family="contraction",
        tensors=(
            TensorSpec("X", (64, 256), "bf16", is_input=True, is_output=False),
            TensorSpec("Y1", (64, 256), "bf16", is_input=False, is_output=True),
            TensorSpec("Y2", (64, 256), "bf16", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("bf16", "fp32", "bf16"),
        compulsory_flops=64 * 256 * 8,
        compulsory_read_bytes=64 * 256 * 2,
        compulsory_write_bytes=2 * 64 * 256 * 2,
    )
    ctx = ExecutionContext("ctx_ready", timing_mode="stream_amortized", cache_protocol="rotate_all")
    grid = GridPlan((64, 1, 1), 128, (64,), productive_ctas=64)
    lv = LiveValueEstimate(8, 8, 0, 0, 4, 2)

    bytes_t = 64 * 256 * 2
    rd_x = MemoryAccess("rd_x", "X", "read", 2, 8, "contiguous", 64, unique_bytes=bytes_t, allocated_bytes=bytes_t, issued_bytes_per_cta=512, issued_byte_scope="per_cta_per_phase", allocation_ownership="input")
    wr_y1 = MemoryAccess("wr_y1", "Y1", "write", 2, 8, "contiguous", 64, unique_bytes=bytes_t, allocated_bytes=bytes_t, issued_bytes_per_cta=512, issued_byte_scope="per_cta_per_phase", allocation_ownership="output")
    rd_y1 = MemoryAccess("rd_y1", "Y1", "read", 2, 8, "contiguous", 64, unique_bytes=bytes_t, allocated_bytes=bytes_t, issued_bytes_per_cta=512, issued_byte_scope="per_cta_per_phase", allocation_ownership="output")
    wr_y2 = MemoryAccess("wr_y2", "Y2", "write", 2, 8, "contiguous", 64, unique_bytes=bytes_t, allocated_bytes=bytes_t, issued_bytes_per_cta=512, issued_byte_scope="per_cta_per_phase", allocation_ownership="output")

    k0_main = LoopPhase("k0_main", 1, (InstructionGroup("fma0", "fma", 8.0, "lane_step", "fp32", 2),), (rd_x,))
    k0_epi = LoopPhase("k0_epi", 1, (), (wr_y1,))
    k1_main = LoopPhase("k1_main", 1, (InstructionGroup("fma1", "fma", 8.0, "lane_step", "fp32", 2),), (rd_y1,))
    k1_epi = LoopPhase("k1_epi", 1, (), (wr_y2,))

    kp0 = KernelPlan("k0", "main", grid, lv, loop_phases=(k0_main,), epilogue_phases=(k0_epi,), produced_tensors=("Y1",))
    kp1 = KernelPlan("k1", "secondary", grid, lv, loop_phases=(k1_main,), epilogue_phases=(k1_epi,), produced_tensors=("Y2",))

    # Case A: Explicit `output_producer_events`
    plan_explicit = ProgramPlan(
        "p_ready_explicit",
        op_2out.operator_id,
        "two_stage",
        (kp0, kp1),
        output_producer_events=(("Y1", "k0", "k0_epi"), ("Y2", "k1", "k1_epi")),
    )
    res_exp = simulate(op_2out, compiled_profile, ctx, candidate_plans=(plan_explicit,))
    guar_exp = {g.tensor_name: g.ready_phase_id for g in res_exp.output_guarantees}
    assert guar_exp == {"Y1": "k0_epi", "Y2": "k1_epi"}

    # Case B: Inferred from `KernelPlan.produced_tensors` / global write `MemoryAccess.allocation_id`
    plan_inferred = ProgramPlan("p_ready_inferred", op_2out.operator_id, "two_stage", (kp0, kp1))
    res_inf = simulate(op_2out, compiled_profile, ctx, candidate_plans=(plan_inferred,))
    guar_inf = {g.tensor_name: g.ready_phase_id for g in res_inf.output_guarantees}
    assert guar_inf == {"Y1": "k0_epi", "Y2": "k1_epi"}


def test_6_four_timing_boundaries_unmeasured_graph_replay_and_single_standalone_bracket(
    hw_profile: HardwareProfile,
    compiled_profile: CompiledProfile,
) -> None:
    """Verify 4-boundary ordering, v1.1 unmeasured graph replay non-fabrication, and single standalone delta."""
    op = _make_bilinear_op(16, 1024, 1024, "bf16")
    grid = GridPlan((64, 1, 1), 128, (64,), productive_ctas=64)
    lv = LiveValueEstimate(8, 8, 0, 0, 4, 2)
    b_in = 16 * 1024 * 2
    ph = LoopPhase(
        "p0",
        2,
        (InstructionGroup("fma0", "fma", 32.0, "lane_step", "fp32", 4),),
        (
            MemoryAccess("rd_a", "A", "read", 2, 8, "contiguous", 64, unique_bytes=b_in, allocated_bytes=b_in, issued_bytes_per_cta=512, issued_byte_scope="per_cta_per_phase", allocation_ownership="input"),
            MemoryAccess("wr_c", "C", "write", 2, 8, "contiguous", 64, unique_bytes=b_in, allocated_bytes=b_in, issued_bytes_per_cta=512, issued_byte_scope="per_cta_per_phase", allocation_ownership="output"),
        ),
    )
    k0 = KernelPlan("k0", "main", grid, lv, loop_phases=(ph,))
    k1 = KernelPlan("k1", "merge", grid, lv, loop_phases=(replace(ph, phase_id="p1"),))
    plan_1k = ProgramPlan("plan_1k", op.operator_id, "s_1k", (k0,))
    plan_2k = ProgramPlan("plan_2k", op.operator_id, "s_2k", (k0, k1))

    ctx_stream = ExecutionContext("c_stream", timing_mode="stream_amortized", cache_protocol="rotate_all")
    ev_1k = evaluate_program_plan(plan_1k, op, compiled_profile, ctx_stream)
    ev_2k = evaluate_program_plan(plan_2k, op, compiled_profile, ctx_stream)

    tb1 = ev_1k.composition.timing
    tb2 = ev_2k.composition.timing
    assert tb1.T_kernel_pure_us is not None and tb1.T_stream_chained_us is not None and tb1.T_standalone_event_us is not None
    assert tb2.T_kernel_pure_us is not None and tb2.T_stream_chained_us is not None and tb2.T_standalone_event_us is not None
    assert 0.0 < tb1.T_kernel_pure_us <= tb1.T_stream_chained_us <= tb1.T_standalone_event_us
    assert 0.0 < tb2.T_kernel_pure_us <= tb2.T_stream_chained_us <= tb2.T_standalone_event_us

    # Stream chained adds batched launch floor `a` per kernel; standalone bracket adds `standalone_delta_us` ONCE!
    assert math.isclose(
        tb1.T_standalone_event_us - tb1.T_stream_chained_us,
        compiled_profile.standalone_delta_us,
        rel_tol=1e-9,
    )
    assert math.isclose(
        tb2.T_standalone_event_us - tb2.T_stream_chained_us,
        compiled_profile.standalone_delta_us,
        rel_tol=1e-9,
    )
    assert math.isclose(
        tb2.T_stream_chained_us - tb2.T_kernel_pure_us,
        2.0 * compiled_profile.batched64_device_us,
        rel_tol=1e-6,
    )

    # On v1.1, graph replay is unmeasured -> T_graph_replay_us MUST be None
    assert tb2.T_graph_replay_us is None
    assert tb2.graph_coverage == "unmeasured_graph_replay"
    assert tb2.graph_segments is None
    assert any("unmeasured" in lim.lower() for lim in tb2.limitations)

    # T_hw_attainable_us is ALWAYS pure device time (T_kernel_pure_us) across all supported timing modes
    for mode_name in ("pure_kernel", "stream_amortized", "standalone_event"):
        ctx_m = ExecutionContext(f"c_{mode_name}", timing_mode=mode_name, cache_protocol="rotate_all")
        res_m = simulate(op, compiled_profile, ctx_m, candidate_plans=(plan_2k,))
        assert res_m.support_status == "supported"
        assert res_m.T_hw_attainable_us is not None
        assert math.isclose(res_m.T_hw_attainable_us, tb2.T_kernel_pure_us, rel_tol=1e-12)

    # Respect timing_mode="graph_replay" on v1.1: NEVER fabricate a stream fallback!
    ctx_graph = ExecutionContext("c_graph", timing_mode="graph_replay", cache_protocol="rotate_all")
    sc_graph = evaluate_numeric(plan_2k, op, compiled_profile, ctx_graph)
    assert sc_graph.support_status == "unsupported"
    assert sc_graph.predicted_total_us is None
    assert sc_graph.T_graph_replay_us is None
    res_graph = simulate(op, compiled_profile, ctx_graph, candidate_plans=(plan_2k,))
    assert res_graph.support_status == "unsupported"
    assert res_graph.T_hw_attainable_us is None
    assert res_graph.selected_plan is None
    assert res_graph.composition is not None and res_graph.composition.timing.T_graph_replay_us is None

    # Synthetic v1.2+ profile with measured, stateful-verified graph replay rows computes T_pure + delta_graph(num_nodes)
    raw_v12 = copy.deepcopy(hw_profile.to_dict())
    raw_v12["profile_id"] = "synthetic-v1_2-with-graph-replay"
    raw_v12["core"]["launch_floor"]["value"]["graph_replay"] = {
        "status": "measured",
        "support": "supported",
        "stateful_verified": True,
        "supported_topologies": ["serial_chain"],
        "rows": [
            {"node_count": 1, "delta_replay_us": 1.65},
            {"node_count": 2, "delta_replay_us": 2.05},
            {"node_count": 4, "delta_replay_us": 2.85},
        ],
        "coverage_status": "covered",
        "evidence_ids": ["p01.dispatch.launch_floor"],
    }
    comp_v12 = compile_profile(HardwareProfile.from_dict(raw_v12))
    res_graph_v12 = simulate(op, comp_v12, ctx_graph, candidate_plans=(plan_2k,))
    assert res_graph_v12.support_status == "supported"
    assert res_graph_v12.T_hw_attainable_us is not None
    expected_graph_us = tb2.T_kernel_pure_us + 2.05
    assert math.isclose(res_graph_v12.T_hw_attainable_us, tb2.T_kernel_pure_us, rel_tol=1e-12)
    assert res_graph_v12.composition is not None
    assert res_graph_v12.composition.timing.T_graph_replay_us is not None
    assert math.isclose(res_graph_v12.composition.timing.T_graph_replay_us, expected_graph_us, rel_tol=1e-12)
    assert res_graph_v12.composition.timing.graph_segments is None


def test_7_l2_warm_residency_protocol_rejection_bounds_coupling_and_eviction_invariants(
    compiled_profile: CompiledProfile,
) -> None:
    """Verify cold-protocol + warm-input rejection, warm HBM read deduction, bounds adjustment, and `0 <= eviction <= C_L2`."""
    mib = 1024 * 1024
    c_l2 = int(compiled_profile.l2_capacity_bytes or (32 * mib))
    op = OperatorSpec(
        operator_id="l2_warm_stream_op",
        family="contraction",
        tensors=(
            TensorSpec("A", (1024, 1024), "fp32", is_input=True, is_output=False),  # 4 MiB
            TensorSpec("B", (1024, 1024), "fp32", is_input=True, is_output=False),  # 4 MiB
            TensorSpec("C", (1024, 1024), "fp32", is_input=False, is_output=True),  # 4 MiB
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
        params={"M": 1024, "N": 1024, "K": 1024},
    )

    grid = GridPlan((256, 1, 1), 256, (256,), productive_ctas=256)
    lv = LiveValueEstimate(8, 8, 0, 0, 4, 2)
    four_mib = 4 * mib
    acc_a_p0 = MemoryAccess("rd_a0", "A", "read", 4, 16, "contiguous", 64, unique_bytes=four_mib, allocated_bytes=four_mib, issued_bytes_per_cta=four_mib // 256, issued_byte_scope="per_cta_per_phase", allocation_ownership="input")
    acc_a_p1 = MemoryAccess("rd_a1", "A", "read", 4, 16, "contiguous", 64, unique_bytes=four_mib, allocated_bytes=four_mib, issued_bytes_per_cta=four_mib // 256, issued_byte_scope="per_cta_per_phase", allocation_ownership="input")
    acc_b = MemoryAccess("rd_b", "B", "read", 4, 16, "contiguous", 64, unique_bytes=four_mib, allocated_bytes=four_mib, issued_bytes_per_cta=four_mib // 256, issued_byte_scope="per_cta_per_phase", allocation_ownership="input")
    acc_c = MemoryAccess("wr_c", "C", "write", 4, 16, "contiguous", 64, unique_bytes=four_mib, allocated_bytes=four_mib, issued_bytes_per_cta=four_mib // 256, issued_byte_scope="per_cta_per_phase", allocation_ownership="output")

    # Two phases both reading A: incoming 3 MiB warm A must be applied ONCE (never double-counted as 6 MiB!)
    ph0 = LoopPhase("p0_read_a", 1, (InstructionGroup("fma0", "fma", 16.0, "lane_step", "fp32", 2),), (acc_a_p0, acc_b))
    ph1 = LoopPhase("p1_reread_a_write_c", 1, (InstructionGroup("fma1", "fma", 16.0, "lane_step", "fp32", 2),), (acc_a_p1, acc_c))
    plan = ProgramPlan("p_warm_2ph", op.operator_id, "two_phase", (KernelPlan("k0", "single", grid, lv, loop_phases=(ph0, ph1)),))

    # 1. Contradictory `rotate_all` / `cold_uncached` + non-empty `input_l2_warm_bytes` raises ValueError
    for bad_proto in ("rotate_all", "cold", "cold_uncached", "cold_ring"):
        ctx_bad = ExecutionContext("ctx_bad", cache_protocol=bad_proto, input_l2_warm_bytes={"A": 2 * mib})
        with pytest.raises(ValueError, match="contradict|cold|warm"):
            evaluate_numeric(plan, op, compiled_profile, ctx_bad)
        with pytest.raises(ValueError, match="contradict|cold|warm"):
            derive_compulsory_work(op, ctx_bad)

    # 2. Warm input under `stage2_carried` reduces HBM reads once and adjusts `bounds.py` cold-read certification
    ctx_cold_carried = ExecutionContext("ctx_cc", cache_protocol="stage2_carried", input_l2_warm_bytes={})
    ctx_warm_carried = ExecutionContext("ctx_wc", cache_protocol="stage2_carried", input_l2_warm_bytes={"A": 3 * mib})

    sc_cold = evaluate_numeric(plan, op, compiled_profile, ctx_cold_carried)
    sc_warm = evaluate_numeric(plan, op, compiled_profile, ctx_warm_carried)
    assert sc_warm.hbm_read_bytes < sc_cold.hbm_read_bytes
    assert sc_cold.hbm_read_bytes - sc_warm.hbm_read_bytes == 3 * mib
    assert dict(sc_warm.input_l2_warm_bytes_applied) == {"A": 3 * mib}

    cw_cold = derive_compulsory_work(op, ctx_cold_carried, l2_capacity_bytes=c_l2)
    cw_warm = derive_compulsory_work(op, ctx_warm_carried, l2_capacity_bytes=c_l2)
    assert cw_cold["compulsory_read_bytes"] == 8 * mib
    assert cw_cold["read_strict_certified"] is True
    assert cw_warm["compulsory_read_bytes"] == 5 * mib
    assert cw_warm["warm_read_overlap_bytes"] == 3 * mib
    assert cw_warm["read_strict_certified"] is False
    assert cw_warm["warm_certification_status"] == "adjusted_invalidated_without_exact_address_proof"

    emp_cold = compute_empirical_reference(op, compiled_profile, ctx_cold_carried)
    emp_warm = compute_empirical_reference(op, compiled_profile, ctx_warm_carried)
    assert emp_warm["reference_read_bytes"] == 5 * mib < emp_cold["reference_read_bytes"]

    # 3. Massive streaming replacement (> 4 * C_L2): `0 <= l2.l2_eviction_bytes <= min(entry_warm, C_L2) <= C_L2`
    huge_bytes = 4 * c_l2
    op_huge = OperatorSpec(
        operator_id="huge_stream_op",
        family="contraction",
        tensors=(
            TensorSpec("WarmIn", (c_l2 // 8,), "fp32", is_input=True, is_output=False),  # 0.5 * C_L2
            TensorSpec("HugeStream", (huge_bytes // 4,), "fp32", is_input=True, is_output=False),  # 4 * C_L2
            TensorSpec("HugeOut", (2 * c_l2 // 4,), "fp32", is_input=False, is_output=True),  # 2 * C_L2 (> C_L2!)
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    half_l2 = (c_l2 // 8) * 4
    out_2l2 = (2 * c_l2 // 4) * 4
    ph_huge = LoopPhase(
        "p_huge",
        1,
        (InstructionGroup("fma_h", "fma", 16.0, "lane_step", "fp32", 2),),
        (
            MemoryAccess("rd_w", "WarmIn", "read", 4, 16, "contiguous", 64, unique_bytes=half_l2, allocated_bytes=half_l2, issued_bytes_per_cta=half_l2 // 256, issued_byte_scope="per_cta_per_phase", allocation_ownership="input"),
            MemoryAccess("rd_h", "HugeStream", "read", 4, 16, "contiguous", 64, unique_bytes=huge_bytes, allocated_bytes=huge_bytes, issued_bytes_per_cta=huge_bytes // 256, issued_byte_scope="per_cta_per_phase", allocation_ownership="input"),
            MemoryAccess("wr_o", "HugeOut", "write", 4, 16, "contiguous", 64, unique_bytes=out_2l2, allocated_bytes=out_2l2, issued_bytes_per_cta=out_2l2 // 256, issued_byte_scope="per_cta_per_phase", allocation_ownership="output"),
        ),
    )
    plan_huge = ProgramPlan("plan_huge_l2", op_huge.operator_id, "stream_huge", (KernelPlan("kh", "single", grid, lv, loop_phases=(ph_huge,)),))
    ctx_huge = ExecutionContext("ctx_huge", cache_protocol="stage2_carried", input_l2_warm_bytes={"WarmIn": half_l2})

    ev_huge = evaluate_program_plan(plan_huge, op_huge, compiled_profile, ctx_huge)
    l2 = ev_huge.composition.l2
    assert l2.cumulative_replacement_bytes is not None and l2.cumulative_replacement_bytes > 4 * c_l2
    assert 0 <= l2.l2_eviction_bytes <= half_l2 <= c_l2
    assert l2.dirty_writeback_bytes == out_2l2
    assert 0 < l2.total_output_l2_warm_bytes <= c_l2
    assert l2.coverage_status == "inferred"


def test_8_phase_resource_vectors_composition_equivalence_and_bounds_gate2_zero_tokens(
    compiled_profile: CompiledProfile,
) -> None:
    """Verify `evaluate_program_plan` == `simulate(...).composition`, `PhaseResourceVector`, and 0 tokens in `bounds.py`."""
    # 1. Permanently verify `bounds.py` has 0 transitional cap and 0 Gate-2 tokens
    assert "src/gpu_perf_sim/op_sim/bounds.py" not in TRANSITIONAL_OPERATOR_TOKEN_LINE_CAPS
    bounds_src = (PROJECT_ROOT / "src" / "gpu_perf_sim" / "op_sim" / "bounds.py").read_text(encoding="utf-8")
    all_forbidden = set(FORBIDDEN_STRICT_ZERO_TOKENS) | set(FORBIDDEN_OPERATOR_FAMILY_TOKENS)
    assert scan_lexical_tokens(bounds_src, "src/gpu_perf_sim/op_sim/bounds.py", all_forbidden) == []

    # 2. Verify `bounds.py` derives exact work & matrix eligibility from `AnalyzedWorkload`
    wspec = WorkloadSpec(
        name="pure_bilinear_workload",
        axes=(Axis("m", 16), Axis("n", 64), Axis("k", 128)),
        tensors=(
            TensorView("A", (16, 128), DType.BF16, "input"),
            TensorView("B", (64, 128), DType.BF16, "input"),
            TensorView("C", (16, 64), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "C",
                (ax("m"), ax("n")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("A", (ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("B", (ax("n"), ax("k"))), DType.FP32),
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=SpecNumericalContract.standard(DType.BF16, DType.FP32),
    )
    analyzed = analyze_workload(wspec)
    op_minimal = OperatorSpec(
        operator_id="minimal_no_params",
        family="generic_math",
        tensors=(
            TensorSpec("A", (16, 128), "bf16", is_input=True, is_output=False),
            TensorSpec("B", (64, 128), "bf16", is_input=True, is_output=False),
            TensorSpec("C", (16, 64), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("bf16", "fp32", "fp32"),
    )
    ctx = ExecutionContext("ctx_comp", timing_mode="stream_amortized", cache_protocol="rotate_all")
    cw_analyzed = derive_compulsory_work(op_minimal, ctx, analyzed=analyzed)
    assert cw_analyzed["compulsory_flops"] == 2 * 16 * 64 * 128
    assert cw_analyzed["flops_strict_certified"] is True
    assert cw_analyzed["read_strict_certified"] is True
    emp_analyzed = compute_empirical_reference(op_minimal, compiled_profile, ctx, analyzed=analyzed)
    assert emp_analyzed["L_ref_empirical_us"] is not None and emp_analyzed["L_ref_empirical_us"] > 0.0
    assert any("matrix:" in t.notes for t in emp_analyzed["terms"] if t.resource == "compute")
    _ = compute_strict_bounds(op_minimal, compiled_profile, ctx, analyzed=analyzed)

    # 3. Verify `evaluate_program_plan` and `simulate(...).composition` produce identical `CompositionRecord`
    # on a 5-cohort plan (`5 * 208 - 50 = 990` CTAs -> first + compressed interior rep=3 + tail)
    ctas_5c = 4 * 208 + 158
    grid_5c = GridPlan((ctas_5c, 1, 1), 256, (ctas_5c,), productive_ctas=ctas_5c, residency_limit=2)
    lv = LiveValueEstimate(12, 12, 4, 0, 8, 4)
    op_5c = _make_bilinear_op(16, 6144, 2048, "bf16")
    ph_5c = LoopPhase(
        "main_5c",
        4,
        (InstructionGroup("fma_5c", "fma", 32.0, "lane_step", "fp32", 4, 4),),
        (
            MemoryAccess("rd_b", "B", "read", 2, 16, "contiguous", 64, unique_bytes=ctas_5c * 16384, allocated_bytes=ctas_5c * 16384, issued_bytes_per_cta=16384, issued_byte_scope="per_cta_per_phase", allocation_ownership="input"),
            MemoryAccess("wr_c", "C", "write", 2, 16, "contiguous", 64, unique_bytes=ctas_5c * 4096, allocated_bytes=ctas_5c * 4096, issued_bytes_per_cta=4096, issued_byte_scope="per_cta_per_phase", allocation_ownership="output"),
        ),
    )
    plan_5c = ProgramPlan("plan_5c", op_5c.operator_id, "tiled_5c", (KernelPlan("k_5c", "single", grid_5c, lv, loop_phases=(ph_5c,)),))

    ev_plan = evaluate_program_plan(plan_5c, op_5c, compiled_profile, ctx)
    sim_res = simulate(op_5c, compiled_profile, ctx, candidate_plans=(plan_5c,))
    score_5c = evaluate_numeric(plan_5c, op_5c, compiled_profile, ctx)
    mat_rep = materialize_report(plan_5c, score_5c, op_5c, compiled_profile, ctx)

    assert isinstance(ev_plan, EvaluatedProgramPlan)
    assert isinstance(ev_plan.composition, CompositionRecord)
    assert sim_res.composition == ev_plan.composition
    assert mat_rep["composition"] == ev_plan.composition

    pvecs = ev_plan.composition.phases
    assert len(pvecs) == 3
    assert [pv.repetition_count for pv in pvecs] == [1, 3, 1]
    for idx_v, pv in enumerate(pvecs):
        assert pv.duration_us > 0.0
        if idx_v > 0:
            assert pv.start_us >= pvecs[idx_v - 1].end_us - 1e-12
        assert pv.comm_engine_occupancy == CommOccupancy(0.0, 0.0, 0.0, 0.0)
        assert pv.resource_domain_ids == ("gpu:0:cu", "gpu:0:hbm")
        assert math.isclose(pv.hbm_read_bw_GBps, pv.hbm_read_bytes / (1000.0 * pv.duration_us), rel_tol=1e-12)
        assert math.isclose(pv.hbm_write_bw_GBps, pv.hbm_write_bytes / (1000.0 * pv.duration_us), rel_tol=1e-12)
        assert pv.hbm_bw_fraction is not None and pv.hbm_bw_fraction > 0.0

    # First & interior slices saturate all 104 CUs and 100% of 208 CTA slots; tail slice has 158/208 slots on 104 CUs
    assert pvecs[0].occupied_cus == 104 and math.isclose(pvecs[0].active_cu_fraction, 1.0)
    assert math.isclose(pvecs[0].resident_slot_fraction, 1.0)
    assert pvecs[2].occupied_cus == 104 and math.isclose(pvecs[2].active_cu_fraction, 1.0)
    assert math.isclose(pvecs[2].resident_slot_fraction, 158.0 / 208.0, rel_tol=1e-12)
    assert sum(pv.hbm_read_bytes for pv in pvecs) == score_5c.hbm_read_bytes
    assert sum(pv.hbm_write_bytes for pv in pvecs) == score_5c.hbm_write_bytes
