"""沐曦 C600-U 第 6 模块严格隔离算子实测数据盲测验证器。

防过拟合设计：
1. 全部真值仅源自 docs/02-C600.md 第 6 模块（L570-L652），与 calibration/c600_raw_microprobes.py 严格物理隔离。
2. 评测两类指标：
   (a) 策略方向与胜负翻转判别准确率（flip_checks / flip_accuracy_pct）：检验换入 C600 硬件档案后，
       融合 vs 未融合、向量化 vs 标量、片上分块转置 vs 直接跨步、热点读加速 vs 热点原子写劣化、
       行归约单阶段 vs 分段、Decode 带宽受限 vs 大矩阵计算受限等方向判断能否独立成立；
   (b) 耗时绝对误差与单调保序（MAPE / MdAPE / Spearman rho），同时附带缺口标注供后续真机收敛。
"""

from statistics import median
from typing import Any, Dict, List, Tuple

from ..core.constraint_pruner import check_constraints_and_occupancy
from ..core.cost_estimator import evaluate_strategy_cost
from ..core.engine import PerfModelingPlatform
from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    DynamicStats,
    KernelSpec,
    NumericalContract,
    StageNode,
    StageOpCounts,
    StrategyPoint,
    TensorAccessSpec,
    TensorContract,
    TensorEdge,
)
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import (
    AxisRole,
    Difficulty,
    Domain,
    DType,
    ExecutionMode,
    MovementEngine,
    ReductionPolicy,
    ResidencePolicy,
    StageKind,
    SwizzleMode,
    WaitPolicy,
    WaveRoleMode,
)
from .module6_blind_validator import _spearman_corr, build_gemm_spec


def _eval_pair_strategy(
    profile: HardwareProfile,
    spec: KernelSpec,
    dag: AlgorithmicDAG,
    strategy: StrategyPoint,
) -> float:
    ok, code, detail, occ = check_constraints_and_occupancy(spec, dag, strategy, profile)
    if not ok or occ is None:
        raise AssertionError(f"Strategy {strategy.dag_id} pruned unexpectedly on {profile.profile_id}: {code} ({detail})")
    pred_us, _, _ = evaluate_strategy_cost(spec, dag, strategy, occ, profile)
    return pred_us


def _build_pointwise_spec(name: str, rows: int, cols: int, num_reads: int, op_flops: float) -> KernelSpec:
    reads = [TensorContract(f"In{i}", (rows, cols), DType.FP32, role="input") for i in range(num_reads)]
    out = TensorContract("Out", (rows, cols), DType.FP32, role="output")
    dag = AlgorithmicDAG(
        dag_id=f"{name}_pointwise",
        name=name,
        description=f"Pointwise {name}",
        axes=[
            AxisSpec("R", rows, AxisRole.PARALLEL, (1, 4)),
            AxisSpec("C", cols, AxisRole.PARALLEL, (256, 512, 1024)),
        ],
        stages=[
            StageNode(
                stage_id="main",
                name="Elementwise",
                kind=StageKind.SIMT_LOOP,
                active_axes=("R", "C"),
                op_counts=StageOpCounts(per_iter_ops={"valu_f32": op_flops}),
                accesses=[
                    *[TensorAccessSpec(f"In{i}", "read", ("R", "C")) for i in range(num_reads)],
                    TensorAccessSpec("Out", "write", ("R", "C")),
                ],
            )
        ],
        block_threads_candidates=(256,),
        movement_candidates=(MovementEngine.LSU_SCALAR_VEC,),
        vector_width_bytes_candidates=(4, 16),
    )
    return KernelSpec(
        op_id=f"c600_blind_{name.lower()}",
        name=name,
        domain=Domain.LLM_INFERENCE,
        difficulty=Difficulty.SIMPLE,
        config_id=f"{rows}x{cols}_fp32",
        description="02-C600.md#6.2 pointwise blind case",
        tensors=[*reads, out],
        candidate_dags=[dag],
        numerical_contract=NumericalContract(min_mul_dtype=DType.FP32, min_acc_dtype=DType.FP32),
        execution_mode=ExecutionMode.STANDALONE_EVENT,
    )


def _build_swiglu_spec(rows: int, cols: int) -> KernelSpec:
    dag_fused = AlgorithmicDAG(
        dag_id="swiglu_fused",
        name="Fused SwiGLU",
        description="silu(gate) * up in single launch",
        axes=[
            AxisSpec("R", rows, AxisRole.PARALLEL, (1,)),
            AxisSpec("C", cols, AxisRole.PARALLEL, (1024,)),
        ],
        stages=[
            StageNode(
                stage_id="fused",
                name="Fused SwiGLU",
                kind=StageKind.SIMT_LOOP,
                active_axes=("R", "C"),
                op_counts=StageOpCounts(per_iter_ops={"sfu_exp2": 1.0, "vfma_f32": 3.0}),
                accesses=[
                    TensorAccessSpec("Gate", "read", ("R", "C")),
                    TensorAccessSpec("Up", "read", ("R", "C")),
                    TensorAccessSpec("Out", "write", ("R", "C")),
                ],
            )
        ],
        block_threads_candidates=(256,),
        movement_candidates=(MovementEngine.LSU_SCALAR_VEC,),
        vector_width_bytes_candidates=(16,),
    )
    dag_staged = AlgorithmicDAG(
        dag_id="swiglu_staged",
        name="Staged SwiGLU",
        description="Materialized intermediate between silu(gate) and multiply",
        axes=list(dag_fused.axes),
        stages=[
            StageNode(
                stage_id="act",
                name="SiLU Stage",
                kind=StageKind.SIMT_LOOP,
                active_axes=("R", "C"),
                op_counts=StageOpCounts(per_iter_ops={"sfu_exp2": 1.0, "vfma_f32": 2.0}),
                accesses=[TensorAccessSpec("Gate", "read", ("R", "C"))],
            ),
            StageNode(
                stage_id="mul",
                name="Gated Multiply Stage",
                kind=StageKind.SIMT_LOOP,
                active_axes=("R", "C"),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
                accesses=[
                    TensorAccessSpec("Up", "read", ("R", "C")),
                    TensorAccessSpec("Out", "write", ("R", "C")),
                ],
            ),
        ],
        edges=[
            TensorEdge(
                edge_id="act_out",
                src_stage_id="act",
                dst_stage_id="mul",
                indexed_axes=("R", "C"),
                elem_dtype=DType.FP32,
                allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
            )
        ],
        block_threads_candidates=(256,),
        movement_candidates=(MovementEngine.LSU_SCALAR_VEC,),
        vector_width_bytes_candidates=(16,),
    )
    return KernelSpec(
        op_id="c600_blind_swiglu",
        name="SwiGLU",
        domain=Domain.LLM_INFERENCE,
        difficulty=Difficulty.MEDIUM,
        config_id=f"{rows}x{cols}_fp32",
        description="02-C600.md#6.2 SwiGLU fused vs staged",
        tensors=[
            TensorContract("Gate", (rows, cols), DType.FP32, role="input"),
            TensorContract("Up", (rows, cols), DType.FP32, role="input"),
            TensorContract("Out", (rows, cols), DType.FP32, role="output"),
        ],
        candidate_dags=[dag_staged, dag_fused],
        numerical_contract=NumericalContract(min_mul_dtype=DType.FP32, min_acc_dtype=DType.FP32),
        execution_mode=ExecutionMode.STANDALONE_EVENT,
    )


def _build_transpose_spec(n: int) -> KernelSpec:
    dag_plain = AlgorithmicDAG(
        dag_id="transpose_plain",
        name="Plain Strided Transpose",
        description="Direct unbuffered strided global store",
        axes=[
            AxisSpec("R", n, AxisRole.PARALLEL, (16, 32)),
            AxisSpec("C", n, AxisRole.PARALLEL, (16, 32)),
        ],
        stages=[
            StageNode(
                stage_id="tp_plain",
                name="Transpose Plain",
                kind=StageKind.SIMT_LOOP,
                active_axes=("R", "C"),
                op_counts=StageOpCounts(per_iter_ops={"valu_f32": 1.0}),
                accesses=[
                    TensorAccessSpec("Src", "read", ("R", "C")),
                    TensorAccessSpec("Dst", "write", ("C", "R")),
                ],
            )
        ],
        block_threads_candidates=(256,),
        movement_candidates=(MovementEngine.LSU_SCALAR_VEC,),
        vector_width_bytes_candidates=(4,),
    )
    dag_tiled = AlgorithmicDAG(
        dag_id="transpose_tiled32",
        name="Shared Tiled Transpose",
        description="32x32 Shared tile with padding bank-conflict avoidance",
        axes=[
            AxisSpec("R", n, AxisRole.PARALLEL, (32,)),
            AxisSpec("C", n, AxisRole.PARALLEL, (32,)),
        ],
        stages=[
            StageNode(
                stage_id="tp_tiled",
                name="Transpose Tiled32",
                kind=StageKind.SIMT_LOOP,
                active_axes=("R", "C"),
                op_counts=StageOpCounts(per_iter_ops={"valu_f32": 1.0}),
                accesses=[
                    TensorAccessSpec("Src", "read", ("R", "C"), can_stage_in_smem=True),
                    TensorAccessSpec("Dst", "write", ("C", "R"), can_stage_in_smem=True),
                ],
            )
        ],
        block_threads_candidates=(256,),
        movement_candidates=(MovementEngine.LDG_STS,),
        vector_width_bytes_candidates=(4,),
        swizzle_candidates=(SwizzleMode.PADDING,),
    )
    return KernelSpec(
        op_id="c600_blind_transpose",
        name=f"Transpose_{n}x{n}",
        domain=Domain.AIGC,
        difficulty=Difficulty.MEDIUM,
        config_id=f"{n}x{n}_fp32",
        description="02-C600.md#6.2 Transpose plain vs tiled32",
        tensors=[
            TensorContract("Src", (n, n), DType.FP32, role="input", physical_strides=(n, 1)),
            TensorContract("Dst", (n, n), DType.FP32, role="output", physical_strides=(n, 1)),
        ],
        candidate_dags=[dag_plain, dag_tiled],
        numerical_contract=NumericalContract(min_mul_dtype=DType.FP32, min_acc_dtype=DType.FP32),
        execution_mode=ExecutionMode.STANDALONE_EVENT,
    )


def _build_gather_spec(rows: int, cols: int, hot_ratio: float, hot_buckets: int, label: str) -> KernelSpec:
    dag = AlgorithmicDAG(
        dag_id=f"gather_{label}",
        name=f"Gather {label}",
        description="Indirect feature lookup",
        axes=[
            AxisSpec("R", rows, AxisRole.PARALLEL, (1,)),
            AxisSpec("C", cols, AxisRole.PARALLEL, (256,)),
        ],
        stages=[
            StageNode(
                stage_id="gather",
                name="Indirect Gather",
                kind=StageKind.GATHER_SCATTER,
                active_axes=("R", "C"),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 1.0}),
                accesses=[
                    TensorAccessSpec("Table", "read", ("R", "C"), is_indirect_gather=True),
                    TensorAccessSpec("Idx", "read", ("C",)),
                    TensorAccessSpec("Out", "write", ("R", "C")),
                ],
            )
        ],
        block_threads_candidates=(256,),
        movement_candidates=(MovementEngine.LSU_SCALAR_VEC,),
        vector_width_bytes_candidates=(4,),
    )
    return KernelSpec(
        op_id=f"c600_blind_gather_{label}",
        name=f"Gather_{label}",
        domain=Domain.SEARCH_REC,
        difficulty=Difficulty.SIMPLE,
        config_id=f"{rows}x{cols}_{label}",
        description="02-C600.md#6.2 Gather plain vs hot95",
        tensors=[
            TensorContract("Table", (rows, cols), DType.FP32, role="input"),
            TensorContract("Idx", (cols,), DType.INT32, role="index"),
            TensorContract("Out", (rows, cols), DType.FP32, role="output"),
        ],
        candidate_dags=[dag],
        dynamic_stats=DynamicStats(
            working_set_hot_bytes=float(hot_buckets * 4) if hot_buckets > 0 else float(cols * 4),
            coalesced_sector_factor=1.0 if hot_ratio > 0.5 else 4.0,
        ),
        numerical_contract=NumericalContract(min_mul_dtype=DType.FP32, min_acc_dtype=DType.FP32),
        execution_mode=ExecutionMode.STANDALONE_EVENT,
    )


def _build_scatter_spec(rows: int, cols: int, hot_ratio: float, hot_buckets: int, unique_buckets: int, label: str) -> KernelSpec:
    total = rows * cols
    dag = AlgorithmicDAG(
        dag_id=f"scatter_{label}",
        name=f"ScatterAtomic {label}",
        description="Global scalar atomic scatter accumulation",
        axes=[
            AxisSpec("N", total, AxisRole.PARALLEL, (256,)),
        ],
        stages=[
            StageNode(
                stage_id="scatter",
                name="Scatter Atomic Add",
                kind=StageKind.GATHER_SCATTER,
                active_axes=("N",),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 1.0}),
                accesses=[
                    TensorAccessSpec("Src", "read", ("N",)),
                    TensorAccessSpec("Idx", "read", ("N",)),
                    TensorAccessSpec("Dst", "atomic_add", ("N",), bytes_per_point=4.0),
                ],
            )
        ],
        block_threads_candidates=(256,),
        movement_candidates=(MovementEngine.LSU_SCALAR_VEC,),
        vector_width_bytes_candidates=(4,),
        reduction_candidates=(ReductionPolicy.GLOBAL_ATOMIC_DIRECT,),
    )
    return KernelSpec(
        op_id=f"c600_blind_scatter_{label}",
        name=f"Scatter_{label}",
        domain=Domain.SEARCH_REC,
        difficulty=Difficulty.MEDIUM,
        config_id=f"{rows}x{cols}_{label}",
        description="02-C600.md#6.2 Scatter plain vs hot95",
        tensors=[
            TensorContract("Src", (total,), DType.FP32, role="input"),
            TensorContract("Idx", (total,), DType.INT32, role="index"),
            TensorContract("Dst", (total,), DType.FP32, role="inout"),
        ],
        candidate_dags=[dag],
        dynamic_stats=DynamicStats(
            atomic_unique_buckets=unique_buckets,
            atomic_hot_buckets=hot_buckets,
            atomic_hot_collision_ratio=hot_ratio,
        ),
        numerical_contract=NumericalContract(min_mul_dtype=DType.FP32, min_acc_dtype=DType.FP32),
        execution_mode=ExecutionMode.STANDALONE_EVENT,
    )


def run_c600_module6_blind_validation(profile: HardwareProfile) -> Dict[str, Any]:
    """在物理隔离的 docs/02-C600.md 第 6 模块真值上运行 C600 盲测与策略翻转验证。"""
    platform = PerfModelingPlatform(profile=profile)
    latency_pairs: List[Dict[str, Any]] = []
    flip_checks: List[Dict[str, Any]] = []

    def _record_latency(case: str, group: str, actual_us: float, pred_us: float) -> None:
        latency_pairs.append({
            "case": case,
            "group": group,
            "actual_us": round(actual_us, 3),
            "pred_us": round(pred_us, 3),
            "ape_pct": round(abs(pred_us - actual_us) / max(actual_us, 1e-6) * 100.0, 2),
        })

    # 1. mcBLAS FP16 Decode M 扫描 & Square (02-C600.md#§6.1)
    decode_m_gt: List[Tuple[int, float]] = [
        (1, 30.98), (4, 32.87), (16, 57.96), (64, 58.47), (256, 91.80), (1024, 237.88),
    ]
    for m_val, gt_us in decode_m_gt:
        spec = KernelSpec.from_dict(build_gemm_spec(m_val, 4096, 4096, DType.FP16).to_dict())
        spec = KernelSpec(
            **{
                **{k: getattr(spec, k) for k in spec.__dataclass_fields__},
                "execution_mode": ExecutionMode.STANDALONE_EVENT,
            }
        )
        rep = platform.evaluate_kernel(spec)
        _record_latency(f"GEMM_FP16_{m_val}x4096x4096", "gemm_decode_m", gt_us, rep.optimal_latency_us)

    square_gt: List[Tuple[int, float]] = [
        (512, 13.00), (1024, 33.18), (2048, 130.47), (4096, 777.57), (8192, 5510.91),
    ]
    for d_val, gt_us in square_gt:
        spec = KernelSpec.from_dict(build_gemm_spec(d_val, d_val, d_val, DType.FP16).to_dict())
        spec = KernelSpec(
            **{
                **{k: getattr(spec, k) for k in spec.__dataclass_fields__},
                "execution_mode": ExecutionMode.STANDALONE_EVENT,
            }
        )
        rep = platform.evaluate_kernel(spec)
        _record_latency(f"GEMM_FP16_{d_val}^3", "gemm_square", gt_us, rep.optimal_latency_us)

    # Check GEMM bottleneck shift: M=1 must stay HBM-dominated whereas 8192^3 is MatrixCore-dominated
    rep_m1 = platform.evaluate_kernel(build_gemm_spec(1, 4096, 4096, DType.FP16))
    rep_sq = platform.evaluate_kernel(build_gemm_spec(8192, 8192, 8192, DType.FP16))
    flip_checks.append({
        "case": "GEMM_M1_vs_8192^3_Regime",
        "family": "bottleneck_regime_flip",
        "actual_winner": "M1_memory_8192_compute",
        "pred_winner": (
            f"M1={rep_m1.optimal_strategy.attribution.primary_bottleneck.value}"
            f" / 8192={rep_sq.optimal_strategy.attribution.primary_bottleneck.value}"
        ),
        "correct": (
            rep_m1.optimal_strategy.attribution.memory_roofline_pct >= rep_m1.optimal_strategy.attribution.compute_roofline_pct
            and rep_sq.optimal_strategy.attribution.primary_bottleneck.value == "matrix_core"
        ),
        "detail": (
            f"M=1 mem_pct={rep_m1.optimal_strategy.attribution.memory_roofline_pct:.1f}% vs "
            f"comp_pct={rep_m1.optimal_strategy.attribution.compute_roofline_pct:.1f}% | "
            f"8192^3 primary={rep_sq.optimal_strategy.attribution.primary_bottleneck.value}"
        ),
    })

    # 2. Pointwise Add & Mul vectorization [4, 1048576] (02-C600.md#§6.2)
    for op_name, gt_plain, gt_vec4, n_reads, op_f in [
        ("Add", 66.69, 59.52, 2, 1.0),
        ("Mul", 64.26, 59.52, 2, 1.0),
    ]:
        sp = _build_pointwise_spec(op_name, 4, 1048576, n_reads, op_f)
        dag = sp.candidate_dags[0]
        p_plain = StrategyPoint(
            dag_id=dag.dag_id,
            tile_sizes=(("R", 1), ("C", 256)),
            block_threads=256,
            group_m=1,
            edge_residences=(),
            pipeline_stages=1,
            wave_role_mode=WaveRoleMode.SAME_WAVE,
            wait_policy=WaitPolicy.IMMEDIATE,
            movement_engine=MovementEngine.LSU_SCALAR_VEC,
            vector_width_bytes=4,
            swizzle_mode=SwizzleMode.NONE,
            mul_dtype=DType.FP32,
            acc_dtype=DType.FP32,
            reduction_policy=ReductionPolicy.WAVE_SHUFFLE,
        )
        p_vec4 = StrategyPoint(**{**p_plain.__dict__, "tile_sizes": (("R", 1), ("C", 1024)), "vector_width_bytes": 16})
        t_plain = _eval_pair_strategy(profile, sp, dag, p_plain)
        t_vec4 = _eval_pair_strategy(profile, sp, dag, p_vec4)
        _record_latency(f"{op_name}_plain_4x1M", "operator_pointwise", gt_plain, t_plain)
        _record_latency(f"{op_name}_packed4_4x1M", "operator_pointwise", gt_vec4, t_vec4)
        flip_checks.append({
            "case": f"{op_name}_packed4_vs_plain",
            "family": "vectorization_flip",
            "actual_winner": "packed4",
            "pred_winner": "packed4" if t_vec4 <= t_plain else "plain",
            "correct": t_vec4 <= t_plain,
            "detail": f"GT({gt_plain:.2f} -> {gt_vec4:.2f}us) | Pred({t_plain:.2f} -> {t_vec4:.2f}us)",
        })

    # 3. SwiGLU fused vs staged [4, 1048576]
    sp_sw = _build_swiglu_spec(4, 1048576)
    rep_sw = platform.evaluate_kernel(sp_sw)
    pred_staged = rep_sw.best_per_dag_comparison["swiglu_staged"]
    pred_fused = rep_sw.best_per_dag_comparison["swiglu_fused"]
    _record_latency("SwiGLU_staged_4x1M", "operator_fusion", 311.04, pred_staged)
    _record_latency("SwiGLU_fused_4x1M", "operator_fusion", 80.77, pred_fused)
    flip_checks.append({
        "case": "SwiGLU_fused_vs_staged",
        "family": "kernel_fusion_flip",
        "actual_winner": "swiglu_fused",
        "pred_winner": rep_sw.optimal_strategy.strategy.dag_id,
        "correct": pred_fused < pred_staged,
        "detail": f"GT(311.04 -> 80.77us, 3.85x) | Pred({pred_staged:.2f} -> {pred_fused:.2f}us)",
    })

    # 4. Transpose plain vs tiled32 [1024, 1024]
    sp_tp = _build_transpose_spec(1024)
    rep_tp = platform.evaluate_kernel(sp_tp)
    pred_tp_plain = rep_tp.best_per_dag_comparison["transpose_plain"]
    pred_tp_tiled = rep_tp.best_per_dag_comparison["transpose_tiled32"]
    _record_latency("Transpose_plain_1024", "operator_transpose", 354.43, pred_tp_plain)
    _record_latency("Transpose_tiled32_1024", "operator_transpose", 32.38, pred_tp_tiled)
    flip_checks.append({
        "case": "Transpose_tiled32_vs_plain",
        "family": "smem_tiling_flip",
        "actual_winner": "transpose_tiled32",
        "pred_winner": rep_tp.optimal_strategy.strategy.dag_id,
        "correct": pred_tp_tiled < pred_tp_plain,
        "detail": f"GT(354.43 -> 32.38us, 10.95x) | Pred({pred_tp_plain:.2f} -> {pred_tp_tiled:.2f}us)",
    })

    # 5. Gather plain vs hot95 [4, 1048576] & Scatter plain vs hot95 [4, 1048576]
    sp_gp = _build_gather_spec(4, 1048576, hot_ratio=0.05, hot_buckets=1048576, label="plain")
    sp_gh = _build_gather_spec(4, 1048576, hot_ratio=0.95, hot_buckets=64, label="hot95")
    t_gp = platform.evaluate_kernel(sp_gp).optimal_latency_us
    t_gh = platform.evaluate_kernel(sp_gh).optimal_latency_us
    _record_latency("Gather_plain_4x1M", "operator_gather", 303.49, t_gp)
    _record_latency("Gather_hot95_4x1M", "operator_gather", 155.01, t_gh)
    flip_checks.append({
        "case": "Gather_hot95_vs_plain",
        "family": "read_hot_skew_flip",
        "actual_winner": "hot95_faster",
        "pred_winner": "hot95_faster" if t_gh < t_gp else "plain_faster",
        "correct": t_gh < t_gp,
        "detail": f"GT(303.49 -> 155.01us, 1.96x) | Pred({t_gp:.2f} -> {t_gh:.2f}us)",
    })

    sp_scp = _build_scatter_spec(4, 1048576, hot_ratio=0.01, hot_buckets=4096, unique_buckets=1048576, label="plain")
    sp_sch = _build_scatter_spec(4, 1048576, hot_ratio=0.95, hot_buckets=1, unique_buckets=1048576, label="hot95")
    t_scp = platform.evaluate_kernel(sp_scp).optimal_latency_us
    t_sch = platform.evaluate_kernel(sp_sch).optimal_latency_us
    _record_latency("Scatter_plain_4x1M", "operator_scatter", 510.08, t_scp)
    _record_latency("Scatter_hot95_4x1M", "operator_scatter", 6336.00, t_sch)
    flip_checks.append({
        "case": "Scatter_hot95_collision_regression",
        "family": "write_hot_skew_flip",
        "actual_winner": "plain_faster_than_hot95",
        "pred_winner": "plain_faster_than_hot95" if t_sch > t_scp else "hot95_not_slower",
        "correct": t_sch > t_scp,
        "detail": f"GT(510.08 -> 6336.00us, -12.42x) | Pred({t_scp:.2f} -> {t_sch:.2f}us)",
    })

    # 6. Row Sum [128, 8192] & Row Max [128, 8192] single-stage vs split-K
    for r_name, op_unit, gt_row, gt_seg in [
        ("RowSum_128x8192", "valu_f32", 30.98, 35.97),
        ("RowMax_128x8192", "valu_f32", 30.98, 35.33),
    ]:
        dag_rs = AlgorithmicDAG(
            dag_id=f"{r_name}_dag",
            name=r_name,
            description="Single-stage row reduction vs segmented split-K",
            axes=[
                AxisSpec("Rows", 128, AxisRole.PARALLEL, (1,)),
                AxisSpec("Cols", 8192, AxisRole.REDUCTION, (8192,)),
            ],
            stages=[
                StageNode(
                    stage_id="sum",
                    name=r_name,
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=("Rows", "Cols"),
                    op_counts=StageOpCounts(per_iter_ops={op_unit: 1.0}),
                    accesses=[
                        TensorAccessSpec("X", "read", ("Rows", "Cols")),
                        TensorAccessSpec("Y", "write", ("Rows",)),
                    ],
                )
            ],
            block_threads_candidates=(256,),
            reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC),
            split_k_candidates=(1, 4),
        )
        spec_rs = KernelSpec(
            op_id=f"c600_blind_{r_name.lower()}",
            name=r_name,
            domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE,
            config_id="128x8192_fp32",
            description="02-C600.md#6.2 single-stage vs segmented",
            tensors=[
                TensorContract("X", (128, 8192), DType.FP32, role="input"),
                TensorContract("Y", (128,), DType.FP32, role="output"),
            ],
            candidate_dags=[dag_rs],
            numerical_contract=NumericalContract(min_mul_dtype=DType.FP32, min_acc_dtype=DType.FP32),
            execution_mode=ExecutionMode.STANDALONE_EVENT,
        )
        rep_rs = platform.evaluate_kernel(spec_rs)
        pred_w = rep_rs.optimal_strategy.strategy.reduction_policy.value
        _record_latency(r_name, "operator_row_reduction", gt_row, rep_rs.optimal_latency_us)
        flip_checks.append({
            "case": r_name,
            "family": "single_stage_vs_split",
            "actual_winner": "wave_shuffle",
            "pred_winner": pred_w,
            "correct": pred_w == "wave_shuffle",
            "detail": f"GT(row={gt_row:.2f}, seg={gt_seg:.2f}) | PredBest={rep_rs.optimal_latency_us:.2f}us ({pred_w})",
        })

    apes = [row["ape_pct"] for row in latency_pairs]
    actuals = [row["actual_us"] for row in latency_pairs]
    preds = [row["pred_us"] for row in latency_pairs]
    n_correct = sum(1 for item in flip_checks if item["correct"])
    gaps = (profile.supplement or {}).get("calibration_gaps", [])

    return {
        "profile_id": profile.profile_id,
        "arch_code": profile.quota.arch_code,
        "num_latency_cases": len(latency_pairs),
        "mape_pct": round(sum(apes) / max(1, len(apes)), 2),
        "mdape_pct": round(median(apes), 2) if apes else 0.0,
        "spearman_rho": round(_spearman_corr(actuals, preds), 4),
        "num_flip_checks": len(flip_checks),
        "flip_accuracy_pct": round(100.0 * n_correct / max(1, len(flip_checks)), 2),
        "calibration_gaps_summary": {
            "total": len(gaps),
            "p0": sum(1 for g in gaps if g["priority"] == "P0"),
            "p1_or_p2": sum(1 for g in gaps if g["priority"] != "P0"),
        },
        "latency_cases": latency_pairs,
        "flip_checks": flip_checks,
    }
