"""Comprehensive CPU-only verification suite for R2-C: Full-Physics Exhaustive/Multi-Start
Search (`gpu_perf_sim.search`) and End-to-End Pure-Math Vertical Slice (`simulate_workload`).
"""

from __future__ import annotations

import copy
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

import pytest

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.plans import (
    GridPlan,
    InstructionGroup,
    KernelPlan,
    LiveValueEstimate,
    LoopPhase,
    MemoryAccess,
    ProgramPlan,
    TaskMapping,
)
from gpu_perf_sim.op_sim.predict import evaluate_numeric, evaluate_program_plan
from gpu_perf_sim.op_sim.profile import CompiledProfile, HardwareProfile, compile_profile
from gpu_perf_sim.op_sim.specs import (
    CompositionRecord,
    EvaluatedProgramPlan,
    ExecutionContext,
    L2CacheInterface,
    NumericalContract as OpNumericalContract,
    OperatorSpec,
    PhaseResourceVector,
    TemporaryAllocation,
    TensorSpec,
    TimingBoundaries,
)
from gpu_perf_sim.search import (
    SearchCoverage,
    SearchResult,
    search_candidates,
    simulate_workload,
)
from gpu_perf_sim.spec import (
    Axis,
    BitEncoding,
    BitExtract,
    ConstInt,
    ConstVal,
    Domain,
    DType,
    IndexContract,
    LetBinding,
    Load,
    NumericalContract,
    Prev,
    Reduce,
    Scan,
    SegmentedAxis,
    SignExtend,
    StateAt,
    StateSlot,
    StoreOutput,
    TensorView,
    Unary,
    Var,
    WorkloadBinding,
    WorkloadSpec,
    alpha_rename_binding,
    alpha_rename_workload,
    ax,
    indirect,
)
from gpu_perf_sim.strategy import (
    GRAMMAR_VERSION,
    LegalityCertificate,
    LoweredCandidate,
    canonical_plan_signature,
    lower_workload_to_plans,
)

_GATE2_PATH = Path(__file__).resolve().parent / "test_gate2_purity.py"
_GATE2_SPEC = importlib.util.spec_from_file_location("_gate2_purity_r2c", _GATE2_PATH)
assert _GATE2_SPEC is not None and _GATE2_SPEC.loader is not None
_GATE2_MOD = importlib.util.module_from_spec(_GATE2_SPEC)
_GATE2_SPEC.loader.exec_module(_GATE2_MOD)

ALL_FORBIDDEN_LEXICAL_TOKENS = _GATE2_MOD.ALL_FORBIDDEN_LEXICAL_TOKENS
TRANSITIONAL_OPERATOR_TOKEN_LINE_CAPS = _GATE2_MOD.TRANSITIONAL_OPERATOR_TOKEN_LINE_CAPS
scan_directory_tree_gate2 = _GATE2_MOD.scan_directory_tree_gate2
scan_forbidden_imports = _GATE2_MOD.scan_forbidden_imports
scan_lexical_tokens = _GATE2_MOD.scan_lexical_tokens
scan_statement_count_dispatch = _GATE2_MOD.scan_statement_count_dispatch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_GPU_PERF_SIM = REPO_ROOT / "src" / "gpu_perf_sim"
SEARCH_DIR = SRC_GPU_PERF_SIM / "search"
C550_PROFILE_PATH = REPO_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_1.json"


@pytest.fixture(scope="module")
def c550_hw() -> HardwareProfile:
    assert C550_PROFILE_PATH.is_file(), f"Missing profile at {C550_PROFILE_PATH}"
    return HardwareProfile.from_json(C550_PROFILE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def c550_compiled(c550_hw: HardwareProfile) -> CompiledProfile:
    return compile_profile(c550_hw)


@pytest.fixture(scope="module")
def foreign_w32_fp8_hw(c550_hw: HardwareProfile) -> HardwareProfile:
    """Synthetic foreign GPU HardwareProfile (wave_width=32, CU=132, smem=232448 B, FP8 matrix supported)."""
    raw = copy.deepcopy(c550_hw.to_dict())
    raw["profile_id"] = "synthetic-foreign-w32-cu132-fp8-v1"
    raw["target"] = {
        "vendor": "synthetic_foreign",
        "architecture": "foreign_sm90_like",
        "device_id": "synthetic_w32_132cu",
        "partition_id": "default",
    }
    raw["core"]["compute_unit_count"]["value"] = 132
    raw["core"]["wave_width"]["value"] = 32
    raw["core"]["subgroup_contract"]["value"]["wave_width"] = 32
    raw["core"]["subgroup_contract"]["value"]["ballot_bits"] = 32
    raw["core"]["max_shared_bytes_per_block"]["value"] = 232448
    if (
        isinstance(raw.get("refinements"), dict)
        and isinstance(raw["refinements"].get("residency_topology"), dict)
    ):
        for sp in raw["refinements"]["residency_topology"].get("shared_memory_pools", ()):
            if isinstance(sp, dict):
                sp["capacity_bytes"] = 232448
    raw["core"]["matrix_modes"]["value"]["fp8_mma"] = {
        "accumulator_dtype": "fp32",
        "dependent_latency_cycles": 16.0,
        "dependent_latency_ns": 10.0,
        "evidence_ids": ["synthetic.mma.16x16x32_fp8"],
        "input_dtype": "fp8",
        "isa_mnemonic": "mma_16x16x32_fp8",
        "issuer_scope": "wave",
        "math_ops_per_wave_inst": 16384,
        "ops_per_cycle_per_cu": 4096.0,
        "participant_scope": "wave32",
        "status": "measured",
        "support": "supported",
        "sustained_tflops_or_tops": 980.0,
        "tile_mnk": [16, 16, 32],
        "wave_insts_per_cycle_per_cu": 0.25,
    }
    return HardwareProfile.from_dict(raw)


@pytest.fixture(scope="module")
def default_ctx() -> ExecutionContext:
    return ExecutionContext(
        context_id="r2c_vertical_slice_ctx",
        timing_mode="stream_amortized",
        cache_protocol="rotate_all",
    )


def _build_dense_4096_bf16() -> WorkloadSpec:
    return WorkloadSpec(
        name="dense_4096x4096x4096_bf16",
        axes=(Axis("m", 4096), Axis("n", 4096), Axis("k", 4096)),
        tensors=(
            TensorView("A", (4096, 4096), DType.BF16, "input"),
            TensorView("B", (4096, 4096), DType.BF16, "input"),
            TensorView("C", (4096, 4096), DType.BF16, "output"),
        ),
        body=(
            StoreOutput(
                "C",
                (ax("m"), ax("n")),
                Unary(
                    "cast",
                    Reduce(
                        "k",
                        "sum",
                        Unary("cast", Load("A", (ax("m"), ax("k"))), DType.FP32)
                        * Unary("cast", Load("B", (ax("n"), ax("k"))), DType.FP32),
                    ),
                    DType.BF16,
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.BF16, DType.FP32),
    )


def _build_six_mode_e_workloads() -> List[Tuple[str, WorkloadSpec, Optional[WorkloadBinding]]]:
    workloads: List[Tuple[str, WorkloadSpec, Optional[WorkloadBinding]]] = []

    # 1. Skinny contraction (M=16, N=4096, K=4096)
    w_skinny = WorkloadSpec(
        name="skinny_16x4096x4096_fp16",
        axes=(Axis("m", 16), Axis("n", 4096), Axis("k", 4096)),
        tensors=(
            TensorView("A", (16, 4096), DType.FP16, "input"),
            TensorView("B", (4096, 4096), DType.FP16, "input"),
            TensorView("C", (16, 4096), DType.FP16, "output"),
        ),
        body=(
            StoreOutput(
                "C",
                (ax("m"), ax("n")),
                Unary(
                    "cast",
                    Reduce(
                        "k",
                        "sum",
                        Unary("cast", Load("A", (ax("m"), ax("k"))), DType.FP32)
                        * Unary("cast", Load("B", (ax("n"), ax("k"))), DType.FP32),
                    ),
                    DType.FP16,
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.FP16, DType.FP32),
    )
    workloads.append(("skinny_16x4096x4096", w_skinny, None))

    # 2. 2D dilated strided stencil (stride=2, dilation=2, 3x3 window)
    s_stride, d_dil = 2, 2
    h_out, w_out = 64, 64
    kh, kw = 3, 3
    h_in = (h_out - 1) * s_stride + (kh - 1) * d_dil + 1
    w_in = (w_out - 1) * s_stride + (kw - 1) * d_dil + 1
    w_stencil = WorkloadSpec(
        name="dilated_strided_2d_stencil",
        axes=(Axis("oh", h_out), Axis("ow", w_out), Axis("kh", kh), Axis("kw", kw)),
        tensors=(
            TensorView("Signal", (h_in, w_in), DType.FP32, "input"),
            TensorView("KernelW", (kh, kw), DType.FP32, "input"),
            TensorView("Filtered", (h_out, w_out), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Filtered",
                (ax("oh"), ax("ow")),
                Reduce(
                    ("kh", "kw"),
                    "sum",
                    Load(
                        "Signal",
                        (ax("oh") * s_stride + ax("kh") * d_dil, ax("ow") * s_stride + ax("kw") * d_dil),
                    )
                    * Load("KernelW", (ax("kh"), ax("kw"))),
                ),
                Domain(("oh", "ow")),
            ),
        ),
        numerics=NumericalContract(),
    )
    workloads.append(("stencil_2d", w_stencil, None))

    # 3. Multi-statement elementwise + reduction DAG with two live outputs (early RowStat, late ScaledOut)
    w_dag = WorkloadSpec(
        name="multistmt_elem_reduction_dag",
        axes=(Axis("r", 256), Axis("c", 1024)),
        tensors=(
            TensorView("X", (256, 1024), DType.FP32, "input"),
            TensorView("Scale", (1024,), DType.FP32, "input"),
            TensorView("RowStat", (256,), DType.FP32, "output"),
            TensorView("ScaledOut", (256, 1024), DType.FP32, "output"),
        ),
        body=(
            LetBinding(
                "pre_act",
                Domain(("r", "c")),
                Unary("exp", Load("X", (ax("r"), ax("c"))) * Load("Scale", (ax("c"),))),
            ),
            LetBinding(
                "row_acc",
                Domain(("r",)),
                Reduce("c", "sum", Var("pre_act", (ax("r"), ax("c")))),
            ),
            StoreOutput(
                "RowStat",
                (ax("r"),),
                Unary("rsqrt", Var("row_acc", (ax("r"),)) + ConstVal(1e-5, DType.FP32)),
                Domain(("r",)),
            ),
            StoreOutput(
                "ScaledOut",
                (ax("r"), ax("c")),
                Var("pre_act", (ax("r"), ax("c"))) * Load("RowStat", (ax("r"),)),
                Domain(("r", "c")),
            ),
        ),
        numerics=NumericalContract(),
    )
    workloads.append(("multistmt_dag", w_dag, None))

    # 4. Indirect gather + reduction
    w_gather = WorkloadSpec(
        name="indirect_gather_reduction",
        axes=(Axis("b", 128), Axis("g", 16), Axis("d", 256)),
        tensors=(
            TensorView("Table", (4096, 256), DType.FP16, "input"),
            TensorView(
                "Indices",
                (128, 16),
                DType.INT32,
                "input",
                index_contract=IndexContract(lower_bound=0, upper_bound=4095),
            ),
            TensorView("Pooled", (128, 256), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Pooled",
                (ax("b"), ax("d")),
                Reduce(
                    "g",
                    "sum",
                    Unary("cast", Load("Table", (indirect("Indices", ax("b"), ax("g")), ax("d"))), DType.FP32),
                ),
                Domain(("b", "d")),
            ),
        ),
        numerics=NumericalContract.standard(DType.FP16, DType.FP32),
    )
    workloads.append(("indirect_gather_reduction", w_gather, None))

    # 5. Packed 4-bit BitExtract + SignExtend contraction
    enc4 = BitEncoding(
        storage_dtype=DType.UINT32,
        logical_dtype=DType.INT4,
        bits_per_element=4,
        signed=True,
        elements_per_word=8,
    )
    w_unpacked = Unary(
        "cast",
        SignExtend(
            BitExtract(Load("PackedW", (ax("n"), ax("k") // 8)), (ax("k") % 8) * 4, 4),
            4,
            DType.INT32,
        ),
        DType.FP16,
    ) * Load("GroupScale", (ax("n"), ax("k") // 64))
    w_int4 = WorkloadSpec(
        name="packed_4bit_contraction",
        axes=(Axis("m", 64), Axis("n", 1024), Axis("k", 1024)),
        tensors=(
            TensorView("ActIn", (64, 1024), DType.FP16, "input"),
            TensorView("PackedW", (1024, 128), DType.UINT32, "input", storage_encoding=enc4),
            TensorView("GroupScale", (1024, 16), DType.FP16, "input"),
            TensorView("OutProj", (64, 1024), DType.FP16, "output"),
        ),
        body=(
            StoreOutput(
                "OutProj",
                (ax("m"), ax("n")),
                Unary(
                    "cast",
                    Reduce(
                        "k",
                        "sum",
                        Unary("cast", Load("ActIn", (ax("m"), ax("k"))), DType.FP32)
                        * Unary("cast", w_unpacked, DType.FP32),
                    ),
                    DType.FP16,
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.FP16, DType.FP32),
    )
    workloads.append(("packed_4bit_contraction", w_int4, None))

    # 6. Segmented ragged contraction + multi-slot Scan
    seg_len = SegmentedAxis("s", ("b",), 0, 128, static_upper_bound=128)
    slot_a = StateSlot(
        name="StateA",
        axes=(Axis("d0", 8), Axis("d1", 8)),
        dtype=DType.FP32,
        initial=ConstVal(0.0, DType.FP32),
        transition=(
            Load("Decay", (ax("b"), ax("t"))) * Prev("StateA", (ax("d0"), ax("d1")))
            + Load("U", (ax("b"), ax("t"), ax("d0"))) * Load("V", (ax("b"), ax("t"), ax("d1")))
        ),
    )
    slot_b = StateSlot(
        name="StateB",
        axes=(Axis("q0", 8),),
        dtype=DType.FP32,
        initial=ConstVal(0.0, DType.FP32),
        transition=Prev("StateB", (ax("q0"),)) + Load("U", (ax("b"), ax("t"), ax("q0"))),
    )
    w_seg_scan = WorkloadSpec(
        name="segmented_contraction_and_multislot_scan",
        axes=(Axis("b", 4), seg_len, Axis("n", 64), Axis("k", 64), Axis("t", 32), Axis("d0", 8), Axis("d1", 8)),
        tensors=(
            TensorView("SegX", (4, 128, 64), DType.BF16, "input"),
            TensorView("SegW", (64, 64), DType.BF16, "input"),
            TensorView("SegOut", (4, 128, 64), DType.FP32, "output"),
            TensorView("Decay", (4, 32), DType.FP32, "input"),
            TensorView("U", (4, 32, 8), DType.FP32, "input"),
            TensorView("V", (4, 32, 8), DType.FP32, "input"),
            TensorView("FinalStateA", (4, 8, 8), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "SegOut",
                (ax("b"), ax("s"), ax("n")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("SegX", (ax("b"), ax("s"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("SegW", (ax("n"), ax("k"))), DType.FP32),
                ),
                Domain(("b", "s", "n")),
            ),
            LetBinding(
                "scan_state",
                Domain(("b",)),
                Scan(axis="t", slots=(slot_a, slot_b), emit="final", order="fixed"),
            ),
            StoreOutput(
                "FinalStateA",
                (ax("b"), ax("d0"), ax("d1")),
                StateAt("scan_state", "StateA", ConstInt(32), (ax("b"), ax("d0"), ax("d1"))),
                Domain(("b", "d0", "d1")),
            ),
        ),
        numerics=NumericalContract.standard(DType.BF16, DType.FP32),
    )
    b_seg_scan = WorkloadBinding(segment_lengths={"s": (16, 0, 48, 32)})
    workloads.append(("segmented_and_multislot_scan", w_seg_scan, b_seg_scan))

    return workloads


def _alpha_rename_full(
    spec: WorkloadSpec,
    binding: Optional[WorkloadBinding] = None,
) -> Tuple[WorkloadSpec, Optional[WorkloadBinding]]:
    ax_map = {a.name: f"zz_ax_{idx}_{a.name[::-1]}" for idx, a in enumerate(spec.all_axes())}
    tv_map = {t.name: f"qq_tv_{idx}_{t.name[::-1]}" for idx, t in enumerate(spec.tensors)}
    var_map: Dict[str, str] = {}
    slot_map: Dict[str, str] = {}
    for idx, st in enumerate(spec.body):
        if isinstance(st, LetBinding):
            var_map[st.name] = f"vv_let_{idx}"
            if isinstance(st.expr, Scan):
                for s_i, sl in enumerate(st.expr.slots):
                    slot_map[sl.name] = f"ss_slot_{idx}_{s_i}"
                    for sa_i, sa in enumerate(sl.axes):
                        ax_map[sa.name] = f"zz_slax_{idx}_{s_i}_{sa_i}"

    renamed_spec = alpha_rename_workload(
        spec,
        axis_map=ax_map,
        tensor_map=tv_map,
        var_map=var_map,
        slot_map=slot_map,
        new_name=f"renamed_{spec.name}",
    )
    renamed_bind = alpha_rename_binding(binding, axis_map=ax_map) if binding is not None else None
    return renamed_spec, renamed_bind


def _pareto_objective_us(ep: EvaluatedProgramPlan, timing_mode: str) -> float:
    tb = ep.composition.timing
    if timing_mode == "pure_kernel":
        assert tb.T_kernel_pure_us is not None
        return tb.T_kernel_pure_us
    if timing_mode == "stream_amortized":
        assert tb.T_stream_chained_us is not None
        return tb.T_stream_chained_us
    if timing_mode == "standalone_event":
        assert tb.T_standalone_event_us is not None
        return tb.T_standalone_event_us
    assert tb.T_graph_replay_us is not None
    return tb.T_graph_replay_us


# ===========================================================================
# 1. GATE-2 ARCHITECTURAL & LEXICAL PURITY ON search/ AND FULL TREE
# ===========================================================================


def test_1_search_package_and_repo_gate2_purity() -> None:
    expected_files = {"__init__.py", "optimizer.py"}
    py_files = sorted(SEARCH_DIR.glob("*.py"))
    assert {p.name for p in py_files} >= expected_files

    for py_path in py_files:
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        src = py_path.read_text(encoding="utf-8")
        assert scan_forbidden_imports(src, rel) == []
        assert scan_statement_count_dispatch(src, rel) == []
        assert scan_lexical_tokens(src, rel, ALL_FORBIDDEN_LEXICAL_TOKENS) == []

    all_violations = scan_directory_tree_gate2(
        REPO_ROOT,
        SRC_GPU_PERF_SIM,
        transitional_caps=TRANSITIONAL_OPERATOR_TOKEN_LINE_CAPS,
    )
    assert all_violations == [], "Gate-2 violations detected:\n" + "\n".join(all_violations)


# ===========================================================================
# 2. MODE E EXHAUSTIVE END-TO-END VERTICAL SLICE ACROSS 6 PURE-MATH WORKLOADS
# ===========================================================================


def test_2_mode_e_exhaustive_vertical_slice_across_six_workloads(
    c550_compiled: CompiledProfile,
    default_ctx: ExecutionContext,
) -> None:
    workloads = _build_six_mode_e_workloads()
    assert len(workloads) == 6
    mode_e_tags = {"stencil_2d", "indirect_gather_reduction"}
    print("\n[Certified Mode E / Mode M Vertical Slice — 6 Pure-Math Workloads on C550 v1.1]")

    for tag, spec, bind in workloads:
        res = simulate_workload(spec, c550_compiled, default_ctx, binding=bind)
        assert isinstance(res, SearchResult)

        cov = res.search_coverage
        assert isinstance(cov, SearchCoverage)
        assert cov.grammar_version == GRAMMAR_VERSION
        assert cov.unresolved_count == 0
        assert cov.global_optimality_proven is False
        assert cov.wall_time_ms >= 0.0
        assert cov.avg_eval_ms_per_plan >= 0.0
        assert cov.analysis_ms >= 0.0
        assert cov.generation_and_legality_ms >= 0.0
        assert cov.physical_evaluation_ms >= 0.0
        assert cov.ranking_and_materialization_ms >= 0.0

        if tag in mode_e_tags:
            assert cov.search_mode == "exhaustive_declared_space"
            assert cov.search_completeness == "exhaustive_declared_space"
            assert cov.legal_unique_count is not None and 1 <= cov.legal_unique_count <= 512
            assert cov.evaluated_unique_count == cov.legal_unique_count
            assert cov.legal_unique_count_lower_bound == cov.legal_unique_count
            assert cov.coverage_fraction == 1.0
            assert cov.declared_space_optimum_proven is True
        else:
            assert cov.search_mode == "multistart_full_physics"
            assert cov.search_completeness == "incomplete"
            assert cov.evaluated_unique_count == 512
            assert cov.legal_unique_count_lower_bound > 512
            assert cov.declared_space_optimum_proven is False

        op_res = res.operator_result
        assert op_res.support_status == "supported"
        assert op_res.T_hw_attainable_us is not None and op_res.T_hw_attainable_us > 0.0
        assert res.selection_objective == "stream_amortized"
        assert res.selected_objective_us is not None and res.selected_objective_us > 0.0
        assert op_res.L_ref_empirical_us is not None and op_res.L_ref_empirical_us > 0.0

        # Authoritative Stage-2 4-field CompositionRecord equality
        assert res.selected_evaluated_plan is not None
        assert op_res.composition is not None
        assert res.selected_evaluated_plan.composition is op_res.composition
        assert res.selected_evaluated_plan.composition == op_res.composition

        comp = op_res.composition
        assert isinstance(comp, CompositionRecord)
        assert isinstance(comp.timing, TimingBoundaries)
        assert comp.timing.T_kernel_pure_us is not None and comp.timing.T_kernel_pure_us > 0.0
        assert math.isclose(comp.timing.T_kernel_pure_us, op_res.T_hw_attainable_us, rel_tol=1e-12)
        assert comp.timing.T_stream_chained_us is not None
        assert math.isclose(comp.timing.T_stream_chained_us, res.selected_objective_us, rel_tol=1e-12)
        assert comp.timing.T_standalone_event_us is not None
        assert comp.timing.T_kernel_pure_us <= comp.timing.T_stream_chained_us <= comp.timing.T_standalone_event_us
        assert comp.timing.T_graph_replay_us is None

        assert len(comp.phases) >= 1
        assert all(isinstance(pv, PhaseResourceVector) for pv in comp.phases)
        assert isinstance(comp.l2, L2CacheInterface)
        assert isinstance(comp.peak_workspace_bytes, int) and comp.peak_workspace_bytes >= 0
        assert op_res.workspace_bytes == comp.peak_workspace_bytes

        # Continuation-aware non-dominated Pareto frontier validation
        assert len(res.pareto_frontier) >= 1
        assert res.pareto_frontier[0] == res.selected_evaluated_plan
        pareto_points = [
            (
                _pareto_objective_us(ep, default_ctx.timing_mode),
                ep.composition.peak_workspace_bytes,
                ep.plan.num_kernels,
                tuple(sorted((str(k), int(v) // 131072) for k, v in ep.composition.l2.output_l2_warm_bytes.items())),
            )
            for ep in res.pareto_frontier
        ]
        assert pareto_points == sorted(pareto_points)
        for idx_a, ta in enumerate(pareto_points):
            for idx_b, tb in enumerate(pareto_points):
                if idx_a == idx_b or ta[3] != tb[3] or ta[2] != tb[2]:
                    continue
                assert not (
                    tb[0] <= ta[0]
                    and tb[1] <= ta[1]
                    and (tb[0] < ta[0] or tb[1] < ta[1])
                ), f"Dominated point within continuation class on Pareto frontier for {tag}: {tb} dominates {ta}"

        # Full JSON serialization check
        serialized = json.dumps(res.to_dict())
        assert len(serialized) > 100
        assert SearchCoverage.from_dict(cov.to_dict()) == cov

        leg_str = str(cov.legal_unique_count) if cov.legal_unique_count is not None else f">={cov.legal_unique_count_lower_bound}"
        print(
            f"  - {tag:<28s}: mode={cov.search_mode:<24s} legal={leg_str:>6s}/{cov.evaluated_unique_count:3d}, "
            f"T_pure={op_res.T_hw_attainable_us:9.3f} us, T_stream={res.selected_objective_us:9.3f} us, "
            f"L_ref={op_res.L_ref_empirical_us:9.3f} us, ws={op_res.workspace_bytes:8d} B, "
            f"pareto={len(res.pareto_frontier):2d}, wall={cov.wall_time_ms:6.2f} ms"
        )


# ===========================================================================
# 3. MODE M MULTI-START vs EXHAUSTIVE_AUDIT ON 4096^3 BF16
# ===========================================================================


def test_3_mode_m_multistart_vs_exhaustive_audit_4096_bf16(
    c550_compiled: CompiledProfile,
    default_ctx: ExecutionContext,
) -> None:
    # 1. Mode M may evaluate only 512 plans, but the entire single-pass
    # space fits the materialization budget and must reach the search.
    spec_4096_full = _build_dense_4096_bf16()
    spec_4096_audit = replace(
        spec_4096_full,
        name="dense_4096x4096x4096_bf16_single_pass",
        numerics=NumericalContract.standard(DType.BF16, DType.FP32, allow_split_reduction=False),
    )

    res_m = simulate_workload(
        spec_4096_audit,
        c550_compiled,
        default_ctx,
        search_mode="auto",
        evaluation_budget=512,
    )
    res_audit = simulate_workload(
        spec_4096_audit,
        c550_compiled,
        default_ctx,
        search_mode="exhaustive_audit",
        evaluation_budget=512,
    )

    cov_m = res_m.search_coverage
    cov_a = res_audit.search_coverage

    assert cov_m.evaluated_unique_count == 512
    assert cov_m.legal_unique_count_lower_bound > 512
    assert cov_m.search_mode == "multistart_full_physics"
    assert cov_m.search_completeness == "incomplete"
    assert cov_m.declared_space_optimum_proven is False
    assert cov_m.global_optimality_proven is False
    assert cov_m.unresolved_count == 0

    assert cov_a.legal_unique_count is not None and cov_a.legal_unique_count > 512
    assert cov_m.legal_unique_count == cov_a.legal_unique_count
    assert cov_m.enumeration_certificate == cov_a.enumeration_certificate
    assert cov_m.coverage_fraction == 512 / cov_a.legal_unique_count
    assert cov_a.evaluated_unique_count == cov_a.legal_unique_count
    assert cov_a.search_mode == "exhaustive_audit"
    assert cov_a.search_completeness == "exhaustive_declared_space"
    assert cov_a.declared_space_optimum_proven is True
    assert cov_a.global_optimality_proven is False
    assert cov_a.coverage_fraction == 1.0

    t_mode_m = res_m.selected_objective_us
    t_true_opt = res_audit.selected_objective_us
    assert t_mode_m is not None and t_true_opt is not None and t_true_opt > 0.0
    assert t_mode_m >= t_true_opt - 1e-12
    assert res_m.operator_result.T_hw_attainable_us == res_m.selected_evaluated_plan.composition.timing.T_kernel_pure_us  # type: ignore[union-attr]
    assert res_audit.operator_result.T_hw_attainable_us == res_audit.selected_evaluated_plan.composition.timing.T_kernel_pure_us  # type: ignore[union-attr]

    rel_gap_pct = ((t_mode_m - t_true_opt) / t_true_opt) * 100.0
    assert rel_gap_pct <= 2.0, (
        f"Mode M latency {t_mode_m:.4f} us exceeded <=2.0% threshold vs exhaustive optimum "
        f"{t_true_opt:.4f} us (gap={rel_gap_pct:.4f}%)"
    )

    # 2. Full unrestricted 4096^3 BF16 Mode M winner audit & telemetry
    res_full = simulate_workload(
        spec_4096_full,
        c550_compiled,
        default_ctx,
        search_mode="auto",
        evaluation_budget=512,
    )
    assert res_full.selected_evaluated_plan is not None
    assert res_full.selected_evaluated_plan.composition == res_full.operator_result.composition
    win_plan = res_full.selected_evaluated_plan.plan
    win_cand = next(
        c for c in res_full.lowering_result.candidates if c.plan.plan_id == win_plan.plan_id  # type: ignore[union-attr]
    )
    r0_params = win_cand.strategy_params.get("region_0", {})
    tb = res_full.selected_evaluated_plan.composition.timing
    ru = res_full.operator_result.resource_usage

    print(
        f"\n[4096^3 BF16 Mode M (512/{cov_a.legal_unique_count}) vs Exhaustive Audit ({cov_a.legal_unique_count}/{cov_a.legal_unique_count})]\n"
        f"  Mode M selected T_stream  : {t_mode_m:.3f} us (wall={cov_m.wall_time_ms:.2f} ms)\n"
        f"  Exhaustive true optimum   : {t_true_opt:.3f} us (wall={cov_a.wall_time_ms:.2f} ms)\n"
        f"  Optimality gap            : {rel_gap_pct:.4f}%\n"
        f"  Full 4096^3 Winner Params : engine={r0_params.get('engine')}, "
        f"tile=({r0_params.get('tile_m')}, {r0_params.get('tile_n')}, {r0_params.get('tile_k')}), "
        f"threads={r0_params.get('threads')}, acc_words={win_plan.kernels[0].live_values.accumulator_words}, "
        f"staging=({r0_params.get('staging_mode')}, depth={r0_params.get('staging_depth')}), "
        f"swizzle=({r0_params.get('swizzle_order')}, group={r0_params.get('swizzle_group')}), "
        f"split_k={r0_params.get('split_k')}, res_limit={r0_params.get('residency_limit')}\n"
        f"  4-Boundary Timings (us)   : T_kernel_pure={tb.T_kernel_pure_us:.3f}, "
        f"T_stream_chained={tb.T_stream_chained_us:.3f}, "
        f"T_graph_replay={tb.T_graph_replay_us}, "
        f"T_standalone_event={tb.T_standalone_event_us:.3f}\n"
        f"  Memory & Reference        : hbm_read={ru.hbm_read_bytes} B, shared_service={ru.shared_service_bytes} B, "
        f"ws={res_full.operator_result.workspace_bytes} B, L_ref_empirical_us={res_full.operator_result.L_ref_empirical_us:.3f} us"
    )


def test_large_space_sampler_covers_sparse_groups_and_permutates_without_loss() -> None:
    from gpu_perf_sim.strategy.lowering import _LazyRegionOption, _iter_structurally_balanced_indices

    sizes = (173, 1, 2, 47, 1)
    options = [
        _LazyRegionOption(sort_key=(group, variant), structural_group=(group,))
        for group, count in enumerate(sizes)
        for variant in range(count)
    ]
    order = [idx for (idx,) in _iter_structurally_balanced_indices(options)]
    assert sorted(order) == list(range(len(options)))
    assert order == [idx for (idx,) in _iter_structurally_balanced_indices(options)]
    assert {options[i].structural_group for i in order[:len(sizes)]} == {
        (group,) for group in range(len(sizes))
    }


# ===========================================================================
# 4. ZERO HEURISTIC CHAMPION ELIMINATION TEST
# ===========================================================================


def test_4_zero_heuristic_champion_elimination(
    c550_compiled: CompiledProfile,
    default_ctx: ExecutionContext,
) -> None:
    # Part A: Pure-math skinny_16x4096x4096 where 2-kernel split_k > 1 (with extra launch & workspace!)
    # physically beats every 1-kernel split_k == 1 candidate (which a launch/workspace heuristic would pick).
    skinny_spec = dict((t, (s, b)) for t, s, b in _build_six_mode_e_workloads())["skinny_16x4096x4096"][0]
    res_skinny = simulate_workload(skinny_spec, c550_compiled, default_ctx)

    assert res_skinny.lowering_result is not None
    assert res_skinny.search_coverage.evaluated_unique_count == min(
        512, res_skinny.lowering_result.total_unique_legal
    )
    assert res_skinny.selected_evaluated_plan is not None

    win_plan = res_skinny.selected_evaluated_plan.plan
    win_cand = next(
        c for c in res_skinny.lowering_result.candidates if c.plan.plan_id == win_plan.plan_id
    )
    win_split_k = win_cand.strategy_params["region_0"]["split_k"]
    assert win_split_k > 1
    assert win_plan.num_kernels == 2
    assert res_skinny.operator_result.workspace_bytes > 0

    # Verify single-kernel split_k == 1 plans exist on the Pareto frontier (0 workspace, 1 launch)
    # yet have strictly higher latency than the physical 2-kernel split_k > 1 winner!
    split1_cands = [
        c for c in res_skinny.lowering_result.candidates if c.strategy_params["region_0"]["split_k"] == 1
    ]
    assert len(split1_cands) >= 3
    best_split1_us = min(
        evaluate_numeric(
            c.plan,
            res_skinny.lowering_result.operator_spec,
            c550_compiled,
            default_ctx,
        ).T_body_us
        for c in split1_cands
    )
    assert res_skinny.operator_result.T_hw_attainable_us is not None
    assert res_skinny.selected_objective_us is not None
    assert res_skinny.selected_objective_us < best_split1_us
    assert any(
        ep.composition.peak_workspace_bytes == 0 and ep.plan.num_kernels == 1
        for ep in res_skinny.pareto_frontier
    )

    # Part B: Constructed legal candidate set where a counter-intuitive candidate (smaller tile, 2 kernels,
    # coalesced access + high CU occupancy) beats a naive large-tile 1-kernel proxy candidate.
    op = OperatorSpec(
        operator_id="counter_intuitive_physics_test",
        family="generic",
        tensors=(
            TensorSpec("X", (1024, 1024), "fp32", is_input=True, is_output=False),
            TensorSpec("Y", (1024, 1024), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=OpNumericalContract("fp32", "fp32", "fp32"),
    )
    bytes_io = 1024 * 1024 * 4
    dummy_cert = LegalityCertificate(
        is_legal=True,
        violations=(),
        coverage_proof={"verified": True},
        peak_workspace_bytes=0,
        per_device_peak_workspace_bytes=(),
        checked_rewrites=0,
    )

    # Heuristic-favored decoy: 1 kernel, huge tile, 0 workspace, but severe register spill/low occupancy (4 CTAs total!)
    grid_decoy = GridPlan(
        (4, 1, 1),
        512,
        (4,),
        productive_ctas=4,
        task_mapping=TaskMapping(("r",), (4,), (262144,)),
    )
    ph_decoy = LoopPhase(
        "decoy_ph",
        1,
        (InstructionGroup("fma_d", "fma", 512.0, "lane_step", "fp32", 16),),
        (
            MemoryAccess("rd_d", "X", "read", 4, 4, "strided", 64, wave_stride_bytes=4096, unique_bytes=bytes_io, allocated_bytes=bytes_io, issued_bytes_per_cta=bytes_io // 4, issued_byte_scope="per_cta_per_phase", allocation_ownership="input"),
            MemoryAccess("wr_d", "Y", "write", 4, 4, "contiguous", 64, unique_bytes=bytes_io, allocated_bytes=bytes_io, issued_bytes_per_cta=bytes_io // 4, issued_byte_scope="per_cta_per_phase", allocation_ownership="output"),
        ),
    )
    plan_decoy = ProgramPlan(
        "plan_heuristic_decoy",
        op.operator_id,
        "large_tile_single",
        (KernelPlan("k_decoy", "single", grid_decoy, LiveValueEstimate(96, 32, 8, 0, 8, 4), loop_phases=(ph_decoy,), produced_tensors=("Y",)),),
        output_producer_events=(("Y", "k_decoy", "decoy_ph"),),
    )

    # Counter-intuitive physical winner: 2 kernels + 4 KiB scratch workspace, saturating all 104 CUs with vector_bytes=16
    grid_fast = GridPlan(
        (416, 1, 1),
        256,
        (416,),
        productive_ctas=416,
        task_mapping=TaskMapping(("r",), (416,), (2520,)),
    )
    ph_fast0 = LoopPhase(
        "fast_p0",
        1,
        (InstructionGroup("fma_f0", "fma", 4.0, "lane_step", "fp32", 1),),
        (
            MemoryAccess("rd_f", "X", "read", 4, 16, "contiguous", 64, unique_bytes=bytes_io, allocated_bytes=bytes_io, issued_bytes_per_cta=bytes_io // 416, issued_byte_scope="per_cta_per_phase", allocation_ownership="input"),
        ),
    )
    ph_fast1 = LoopPhase(
        "fast_p1",
        1,
        (InstructionGroup("fma_f1", "fma", 2.0, "lane_step", "fp32", 1),),
        (
            MemoryAccess("wr_f", "Y", "write", 4, 16, "contiguous", 64, unique_bytes=bytes_io, allocated_bytes=bytes_io, issued_bytes_per_cta=bytes_io // 416, issued_byte_scope="per_cta_per_phase", allocation_ownership="output"),
        ),
    )
    ta_small = TemporaryAllocation("tmp_meta", 0, 4096, "sreg_meta", 0, 2)
    plan_counter = ProgramPlan(
        "plan_counter_intuitive_winner",
        op.operator_id,
        "two_kernel_saturated",
        (
            KernelPlan("kf0", "primary", grid_fast, LiveValueEstimate(8, 8, 2, 0, 4, 2), loop_phases=(ph_fast0,)),
            KernelPlan("kf1", "secondary", grid_fast, LiveValueEstimate(8, 8, 2, 0, 4, 2), loop_phases=(ph_fast1,), produced_tensors=("Y",)),
        ),
        temporary_allocations=(ta_small,),
        output_producer_events=(("Y", "kf1", "fast_p1"),),
    )

    from gpu_perf_sim.strategy.legality import compute_structural_plan_digest

    cand_decoy = LoweredCandidate(
        plan=plan_decoy,
        canonical_signature=canonical_plan_signature(plan_decoy),
        applied_rewrites=(),
        legality=replace(dummy_cert, bound_plan_digest=compute_structural_plan_digest(plan_decoy)),
        strategy_params={"tile_m": 512, "tile_n": 512, "split_k": 1},
    )
    cand_counter = LoweredCandidate(
        plan=plan_counter,
        canonical_signature=canonical_plan_signature(plan_counter),
        applied_rewrites=(),
        legality=replace(
            dummy_cert,
            peak_workspace_bytes=4096,
            per_device_peak_workspace_bytes=((0, 4096),),
            bound_plan_digest=compute_structural_plan_digest(plan_counter),
        ),
        strategy_params={"tile_m": 16, "tile_n": 16, "split_k": 2},
    )

    sc_decoy = evaluate_numeric(plan_decoy, op, c550_compiled, default_ctx)
    sc_counter = evaluate_numeric(plan_counter, op, c550_compiled, default_ctx)
    assert sc_counter.T_body_us < sc_decoy.T_body_us

    res_custom = search_candidates((cand_decoy, cand_counter), op, c550_compiled, default_ctx)
    assert res_custom.search_coverage.evaluated_unique_count == 2
    assert res_custom.operator_result.selected_plan is not None
    assert res_custom.operator_result.selected_plan.plan_id == "plan_counter_intuitive_winner"
    assert res_custom.operator_result.T_hw_attainable_us is not None
    assert res_custom.selected_objective_us is not None
    assert math.isclose(res_custom.selected_objective_us, sc_counter.T_body_us, rel_tol=1e-12)
    assert math.isclose(res_custom.operator_result.T_hw_attainable_us, sc_counter.T_kernel_pure_us, rel_tol=1e-12)


# ===========================================================================
# 5. PERMUTATION & ALPHA-RENAMING INVARIANCE (MODE E & MODE M)
# ===========================================================================


def test_5_candidate_permutation_and_alpha_renaming_invariance(
    c550_compiled: CompiledProfile,
    default_ctx: ExecutionContext,
) -> None:
    # 1. Permutation invariance on both Mode E (multistmt_dag) and Mode M (4096^3 BF16, budget=128)
    by_tag = {t: (s, b) for t, s, b in _build_six_mode_e_workloads()}
    dag_spec, _ = by_tag["multistmt_dag"]
    aw_dag = analyze_workload(dag_spec)
    low_dag = lower_workload_to_plans(aw_dag, c550_compiled.hw, default_ctx)

    base_dag = search_candidates(
        low_dag.candidates,
        low_dag.operator_spec,
        c550_compiled,
        default_ctx,
        analyzed=aw_dag,
        lowering_result=low_dag,
    )
    assert base_dag.selected_evaluated_plan is not None
    base_dag_sig = canonical_plan_signature(base_dag.selected_evaluated_plan.plan)

    for seed in (7, 42, 999):
        rng = random.Random(seed)
        shuffled = list(low_dag.candidates)
        rng.shuffle(shuffled)
        # Rename cosmetic plan_ids in reverse order to prove tie-breaking NEVER depends on plan_id!
        relabeled = [
            replace(c, plan=replace(c.plan, plan_id=f"shuffled_id_{len(shuffled) - idx:04d}"))
            for idx, c in enumerate(shuffled)
        ]
        perm_res = search_candidates(
            relabeled,
            low_dag.operator_spec,
            c550_compiled,
            default_ctx,
            analyzed=aw_dag,
        )
        assert perm_res.selected_evaluated_plan is not None
        assert canonical_plan_signature(perm_res.selected_evaluated_plan.plan) == base_dag_sig
        assert perm_res.operator_result.T_hw_attainable_us == base_dag.operator_result.T_hw_attainable_us
        assert (
            perm_res.operator_result.T_hw_attainable_us - base_dag.operator_result.T_hw_attainable_us  # type: ignore[operator]
            == 0.0
        )

    # Mode M permutation invariance on 4096^3 BF16
    spec_4096 = _build_dense_4096_bf16()
    aw_4096 = analyze_workload(spec_4096)
    low_4096 = lower_workload_to_plans(aw_4096, c550_compiled.hw, default_ctx)
    base_m = search_candidates(
        low_4096.candidates,
        low_4096.operator_spec,
        c550_compiled,
        default_ctx,
        analyzed=aw_4096,
        search_mode="multistart",
        evaluation_budget=128,
    )
    assert base_m.selected_evaluated_plan is not None
    base_m_sig = canonical_plan_signature(base_m.selected_evaluated_plan.plan)

    rng_m = random.Random(2026)
    shuf_4096 = list(low_4096.candidates)
    rng_m.shuffle(shuf_4096)
    perm_m = search_candidates(
        shuf_4096,
        low_4096.operator_spec,
        c550_compiled,
        default_ctx,
        analyzed=aw_4096,
        search_mode="multistart",
        evaluation_budget=128,
    )
    assert perm_m.selected_evaluated_plan is not None
    assert canonical_plan_signature(perm_m.selected_evaluated_plan.plan) == base_m_sig
    assert perm_m.operator_result.T_hw_attainable_us == base_m.operator_result.T_hw_attainable_us

    # 2. End-to-end alpha-renaming invariance across Mode E workloads AND Mode M 4096^3 BF16!
    alpha_targets: List[Tuple[str, WorkloadSpec, Optional[WorkloadBinding], int]] = [
        ("skinny_16x4096x4096", by_tag["skinny_16x4096x4096"][0], None, 512),
        ("multistmt_dag", by_tag["multistmt_dag"][0], None, 512),
        ("segmented_and_multislot_scan", by_tag["segmented_and_multislot_scan"][0], by_tag["segmented_and_multislot_scan"][1], 512),
        ("dense_4096_mode_m", spec_4096, None, 512),
    ]
    for tag, spec_orig, bind_orig, budget in alpha_targets:
        spec_ren, bind_ren = _alpha_rename_full(spec_orig, bind_orig)
        res_orig = simulate_workload(
            spec_orig,
            c550_compiled,
            default_ctx,
            binding=bind_orig,
            evaluation_budget=budget,
        )
        res_ren = simulate_workload(
            spec_ren,
            c550_compiled,
            default_ctx,
            binding=bind_ren,
            evaluation_budget=budget,
        )

        assert res_orig.selected_evaluated_plan is not None
        assert res_ren.selected_evaluated_plan is not None
        sig_orig = canonical_plan_signature(res_orig.selected_evaluated_plan.plan)
        sig_ren = canonical_plan_signature(res_ren.selected_evaluated_plan.plan)
        assert sig_orig == sig_ren, f"Winning canonical_signature differed after alpha-renaming on {tag}"
        assert res_orig.operator_result.T_hw_attainable_us == res_ren.operator_result.T_hw_attainable_us
        assert res_orig.operator_result.workspace_bytes == res_ren.operator_result.workspace_bytes
        assert res_orig.operator_result.L_ref_empirical_us == res_ren.operator_result.L_ref_empirical_us
        assert res_orig.search_coverage.evaluated_unique_count == res_ren.search_coverage.evaluated_unique_count


# ===========================================================================
# 6. STAGE-2 COMPOSITION END-TO-END INVARIANTS
# ===========================================================================


def test_6_stage2_composition_end_to_end_invariants(
    c550_hw: HardwareProfile,
    c550_compiled: CompiledProfile,
    foreign_w32_fp8_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    by_tag = {t: (s, b) for t, s, b in _build_six_mode_e_workloads()}
    skinny_spec, _ = by_tag["skinny_16x4096x4096"]
    dag_spec, _ = by_tag["multistmt_dag"]

    # 6a. timing_mode="graph_replay" on C550 v1.1: T_graph_replay_us is None, no stream fabrication!
    ctx_graph = ExecutionContext(
        context_id="ctx_graph_v11",
        timing_mode="graph_replay",
        cache_protocol="rotate_all",
    )
    res_graph = simulate_workload(skinny_spec, c550_compiled, ctx_graph)
    assert res_graph.selection_objective == "graph_replay"
    assert res_graph.selected_objective_us is None
    assert res_graph.operator_result.T_hw_attainable_us is None
    assert res_graph.operator_result.support_status == "unsupported"
    assert res_graph.operator_result.selected_plan is None
    assert res_graph.operator_result.composition is not None
    assert res_graph.selected_evaluated_plan is not None
    assert res_graph.selected_evaluated_plan.composition == res_graph.operator_result.composition
    assert res_graph.operator_result.composition.timing.T_graph_replay_us is None
    assert res_graph.operator_result.composition.timing.graph_coverage == "unmeasured_graph_replay"
    assert res_graph.search_coverage.global_optimality_proven is False
    assert res_graph.search_coverage.unresolved_count == res_graph.search_coverage.evaluated_unique_count
    assert res_graph.pareto_frontier == ()

    # Also verify pure_kernel < stream_amortized < standalone_event end-to-end selection
    res_pure = simulate_workload(
        skinny_spec,
        c550_compiled,
        ExecutionContext("ctx_pure", timing_mode="pure_kernel", cache_protocol="rotate_all"),
    )
    res_stream = simulate_workload(skinny_spec, c550_compiled, default_ctx)
    res_standalone = simulate_workload(
        skinny_spec,
        c550_compiled,
        ExecutionContext("ctx_full", timing_mode="standalone_event", cache_protocol="rotate_all"),
    )
    assert (
        res_pure.selected_objective_us is not None
        and res_stream.selected_objective_us is not None
        and res_standalone.selected_objective_us is not None
    )
    assert res_pure.selected_objective_us < res_stream.selected_objective_us < res_standalone.selected_objective_us

    # 6b. input_l2_warm_bytes under cache_protocol="stage2_carried" reduces HBM read bytes & populates l2
    warm_b = 4 * 1024 * 1024  # 4 MiB of B (B is 4096*4096*2 = 32 MiB)
    ctx_carried_cold = ExecutionContext(
        context_id="ctx_stage2_cold",
        timing_mode="stream_amortized",
        cache_protocol="stage2_carried",
        input_l2_warm_bytes={},
    )
    ctx_carried_warm = ExecutionContext(
        context_id="ctx_stage2_warm",
        timing_mode="stream_amortized",
        cache_protocol="stage2_carried",
        input_l2_warm_bytes={"B": warm_b},
    )
    res_cc = simulate_workload(skinny_spec, c550_compiled, ctx_carried_cold)
    res_cw = simulate_workload(skinny_spec, c550_compiled, ctx_carried_warm)

    assert res_cw.operator_result.composition is not None
    assert res_cc.operator_result.composition is not None
    assert res_cw.operator_result.resource_usage.hbm_read_bytes < res_cc.operator_result.resource_usage.hbm_read_bytes
    l2_warm_iface = res_cw.operator_result.composition.l2
    assert l2_warm_iface.total_input_l2_warm_bytes_applied > 0
    assert isinstance(l2_warm_iface.input_l2_warm_bytes_applied, dict)
    assert l2_warm_iface.input_l2_warm_bytes_applied.get("B", 0) == warm_b
    req_by_name = {r.tensor_name: r for r in res_cw.operator_result.input_requirements}
    assert req_by_name["B"].expected_cache_state == "warm"
    assert req_by_name["A"].expected_cache_state == "cold"

    # 6c. Contradictory cache_protocol="rotate_all" + non-empty input_l2_warm_bytes raises ValueError!
    ctx_contradictory = ExecutionContext(
        context_id="ctx_bad_warm_rotate",
        timing_mode="stream_amortized",
        cache_protocol="rotate_all",
        input_l2_warm_bytes={"B": warm_b},
    )
    with pytest.raises(ValueError, match="contradict|cold|warm"):
        simulate_workload(skinny_spec, c550_compiled, ctx_contradictory)

    # 6d. Multi-output DAGs assign distinct true producer ready_phase_ids to early vs late outputs!
    # (i) On multistmt_dag, global optimum fuses all 4 statements into 1 kernel, while multi-kernel
    #     partitions produce RowStat in an earlier kernel/phase strictly before ScaledOut:
    res_dag = simulate_workload(dag_spec, c550_compiled, default_ctx)
    assert res_dag.lowering_result is not None
    assert res_dag.selected_evaluated_plan is not None
    assert res_dag.selected_evaluated_plan.plan.num_kernels == 1
    multi_k_dag_cands = [c for c in res_dag.lowering_result.candidates if c.plan.num_kernels >= 2]
    assert len(multi_k_dag_cands) >= 1
    res_dag_multik = search_candidates(
        multi_k_dag_cands,
        res_dag.lowering_result.operator_spec,
        c550_compiled,
        default_ctx,
        analyzed=res_dag.analyzed_workload,
    )
    guar_mk = {g.tensor_name: g.ready_phase_id for g in res_dag_multik.operator_result.output_guarantees}
    assert set(guar_mk.keys()) == {"RowStat", "ScaledOut"}
    assert guar_mk["RowStat"] is not None and guar_mk["ScaledOut"] is not None
    assert guar_mk["RowStat"] != guar_mk["ScaledOut"]
    mk_phase_ids = [p["phase_id"] for p in res_dag_multik.operator_result.phases]
    assert mk_phase_ids.index(guar_mk["RowStat"]) < mk_phase_ids.index(guar_mk["ScaledOut"])

    # (ii) End-to-end simulate_workload on 2-stage cross-axis multi-output multistmt_dag
    #      (RowScaled produced in Stage 1 -> ColSummary reduction over r produced in Stage 2):
    two_stage_dag = WorkloadSpec(
        name="two_stage_multi_output_dag",
        axes=(Axis("r", 256), Axis("c", 512)),
        tensors=(
            TensorView("X", (256, 512), DType.FP32, "input"),
            TensorView("Scale", (512,), DType.FP32, "input"),
            TensorView("RowScaled", (256, 512), DType.FP32, "output"),
            TensorView("ColSummary", (512,), DType.FP32, "output"),
        ),
        body=(
            LetBinding(
                "pre_act",
                Domain(("r", "c")),
                Unary("exp", Load("X", (ax("r"), ax("c"))) * Load("Scale", (ax("c"),))),
            ),
            LetBinding(
                "row_sum",
                Domain(("r",)),
                Reduce("c", "sum", Var("pre_act", (ax("r"), ax("c")))),
            ),
            StoreOutput(
                "RowScaled",
                (ax("r"), ax("c")),
                Var("pre_act", (ax("r"), ax("c")))
                * Unary("rsqrt", Var("row_sum", (ax("r"),)) + ConstVal(1e-5, DType.FP32)),
                Domain(("r", "c")),
            ),
            StoreOutput(
                "ColSummary",
                (ax("c"),),
                Reduce("r", "sum", Load("RowScaled", (ax("r"), ax("c")))),
                Domain(("c",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    res_2stage = simulate_workload(two_stage_dag, c550_compiled, default_ctx)
    guar_by_tensor = {g.tensor_name: g.ready_phase_id for g in res_2stage.operator_result.output_guarantees}
    assert set(guar_by_tensor.keys()) == {"RowScaled", "ColSummary"}
    ready_early = guar_by_tensor["RowScaled"]
    ready_late = guar_by_tensor["ColSummary"]
    assert ready_early is not None and ready_late is not None
    assert ready_early != ready_late

    ordered_phase_ids: List[str] = [p["phase_id"] for p in res_2stage.operator_result.phases]
    assert ready_early in ordered_phase_ids
    assert ready_late in ordered_phase_ids
    assert ordered_phase_ids.index(ready_early) < ordered_phase_ids.index(ready_late)

    # Also check segmented_and_multislot_scan end-to-end: SegOut (kernel 0) ready before FinalStateA (kernel 1)
    seg_spec, seg_bind = by_tag["segmented_and_multislot_scan"]
    res_seg = simulate_workload(seg_spec, c550_compiled, default_ctx, binding=seg_bind)
    guar_seg = {g.tensor_name: g.ready_phase_id for g in res_seg.operator_result.output_guarantees}
    seg_pids = [p["phase_id"] for p in res_seg.operator_result.phases]
    assert guar_seg["SegOut"] is not None and guar_seg["FinalStateA"] is not None
    assert guar_seg["SegOut"] != guar_seg["FinalStateA"]
    assert seg_pids.index(guar_seg["SegOut"]) < seg_pids.index(guar_seg["FinalStateA"])

    # 6e. FP8_E4M3 contraction: unsupported on C550 v1.1 vs supported on synthetic foreign w32 GPU!
    fp8_spec = WorkloadSpec(
        name="fp8_e4m3_contraction_512",
        axes=(Axis("m", 512), Axis("n", 512), Axis("k", 512)),
        tensors=(
            TensorView("A8", (512, 512), DType.FP8_E4M3, "input"),
            TensorView("B8", (512, 512), DType.FP8_E4M3, "input"),
            TensorView("Out32", (512, 512), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Out32",
                (ax("m"), ax("n")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("A8", (ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("B8", (ax("n"), ax("k"))), DType.FP32),
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.FP8_E4M3, DType.FP32),
    )

    res_fp8_c550 = simulate_workload(fp8_spec, c550_hw, default_ctx)
    assert res_fp8_c550.operator_result.support_status == "unsupported"
    assert res_fp8_c550.operator_result.T_hw_attainable_us is None
    assert res_fp8_c550.selected_evaluated_plan is None
    assert res_fp8_c550.selected_objective_us is None
    assert res_fp8_c550.pareto_frontier == ()
    assert res_fp8_c550.search_coverage.search_mode == "empty"
    assert res_fp8_c550.search_coverage.search_completeness == "empty"
    assert res_fp8_c550.search_coverage.legal_unique_count == 0
    assert res_fp8_c550.search_coverage.global_optimality_proven is False
    assert res_fp8_c550.operator_result.bound_certificate is not None

    res_fp8_foreign = simulate_workload(fp8_spec, foreign_w32_fp8_hw, default_ctx)
    assert res_fp8_foreign.operator_result.support_status == "supported"
    assert res_fp8_foreign.operator_result.T_hw_attainable_us is not None
    assert res_fp8_foreign.operator_result.T_hw_attainable_us > 0.0
    assert res_fp8_foreign.selected_evaluated_plan is not None
    assert res_fp8_foreign.selected_evaluated_plan.composition == res_fp8_foreign.operator_result.composition
    assert len(res_fp8_foreign.pareto_frontier) >= 1
