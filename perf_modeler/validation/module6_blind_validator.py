"""沐曦 C550 第 6 模块真实算子实测数据盲测验证器 (Module 6 Strictly Held-Out Blind Validator)。

防过拟合铁律：
1. 本验证器所使用的全部真实耗时真值来自 docs/02_沐曦C550硬件实测与逆向数据报告.md 第 6 模块（L629-L878），
   与 calibration/c550_raw_microprobes.py（L1-L625）严格物理隔离。
2. 同时评测两类核心工程指标：
   (a) 策略保序与胜负翻转判别准确率（Rank Correlation / Flip Classification Accuracy / Top-1 Regret）：
       直接检验模型能否在不跑真机的前提下选对最优策略，克服松散物理下界选反问题；
   (b) 最优可兑现耗时定量预测精度（MAPE / MdAPE）。
"""

import math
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
    MovementEngine,
    ReductionPolicy,
    ResidencePolicy,
    StageKind,
    SwizzleMode,
    WaitPolicy,
    WaveRoleMode,
)


def _spearman_corr(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 1.0

    def _ranks(vals: List[float]) -> List[float]:
        indexed = sorted(enumerate(vals), key=lambda t: t[1])
        res = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs(indexed[j + 1][1] - indexed[i][1]) <= 1e-12:
                j += 1
            avg_r = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                res[indexed[k][0]] = avg_r
            i = j + 1
        return res

    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 1e-12 else 0.0


def build_gemm_spec(m: int, n: int, k: int, dtype: DType, use_simt_only: bool = False, batch: int = 1) -> KernelSpec:
    """构造通用矩阵乘统一 KernelSpec。"""
    axes = []
    if batch > 1:
        axes.append(AxisSpec("B", batch, AxisRole.BATCH, (1,)))
    axes.extend([
        AxisSpec("M", m, AxisRole.PARALLEL, (16, 32, 64, 128, 256) if not use_simt_only else (16, 32)),
        AxisSpec("N", n, AxisRole.PARALLEL, (64, 128, 256) if (not use_simt_only and n >= 512) else ((16, 32, 64, 128) if not use_simt_only else (16, 32))),
        AxisSpec("K", k, AxisRole.REDUCTION, (32, 64) if not use_simt_only else (16,)),
    ])
    b_prefix = ("B",) if batch > 1 else ()
    unit_key = "vfma_f32" if use_simt_only else "mma_auto"
    st_kind = StageKind.SIMT_LOOP if use_simt_only else StageKind.MMA_LOOP

    dag = AlgorithmicDAG(
        dag_id="tiled_gemm",
        name="Tiled Matrix Multiplication",
        description="分块矩阵乘 P-HTDG",
        axes=axes,
        stages=[
            StageNode(
                stage_id="main_gemm",
                name="Main GEMM Loop",
                kind=st_kind,
                active_axes=b_prefix + ("M", "N", "K"),
                op_counts=StageOpCounts(per_iter_ops={unit_key: 2.0}),
                accesses=[
                    TensorAccessSpec("A", "read", b_prefix + ("M", "K"), can_stage_in_smem=True),
                    TensorAccessSpec("B", "read", b_prefix + ("K", "N"), can_stage_in_smem=True),
                    TensorAccessSpec("C", "write", b_prefix + ("M", "N"), can_stage_in_smem=False),
                ],
            )
        ],
        block_threads_candidates=(256,) if use_simt_only else ((128, 256, 512) if (m >= 256 and n >= 256) else (128, 256)),
        group_m_candidates=(1,) if use_simt_only else (1, 4, 8),
        pipeline_stages_candidates=(1,) if use_simt_only else (1, 2),
        wait_policy_candidates=(WaitPolicy.IMMEDIATE, WaitPolicy.DEFERRED),
        movement_candidates=(MovementEngine.LDG_STS,) if use_simt_only else (MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS),
        vector_width_bytes_candidates=(4,) if use_simt_only else (16,),
        swizzle_candidates=(SwizzleMode.PADDING,) if use_simt_only else (SwizzleMode.GLOBAL_SRC_XOR,),
        reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC) if not use_simt_only else (ReductionPolicy.WAVE_SHUFFLE,),
        split_k_candidates=(1, 2, 4, 8) if not use_simt_only else (1,),
    )
    return KernelSpec(
        op_id="blind_gemm",
        name=f"GEMM_{batch}x{m}x{n}x{k}_{dtype.value}",
        domain=Domain.LLM_INFERENCE,
        difficulty=Difficulty.SIMPLE,
        config_id=f"{batch}x{m}x{n}x{k}_{dtype.value}",
        description="Module 6.1 GEMM 盲测样本",
        tensors=[
            TensorContract("A", (batch, m, k) if batch > 1 else (m, k), dtype, role="input"),
            TensorContract("B", (batch, k, n) if batch > 1 else (k, n), dtype, role="weight"),
            TensorContract("C", (batch, m, n) if batch > 1 else (m, n), dtype, role="output"),
        ],
        candidate_dags=[dag],
        numerical_contract=NumericalContract(min_mul_dtype=dtype, min_acc_dtype=DType.FP32),
    )


def build_residual_rmsnorm_spec(rows: int, cols: int, dtype: DType = DType.FP32) -> KernelSpec:
    """构造模块 6.3 Residual RMSNorm 统一 KernelSpec（覆盖 retain / reread / split 三种正交策略）。"""
    dag = AlgorithmicDAG(
        dag_id="res_rmsnorm",
        name="Fused Residual + RMSNorm",
        description="h = x + residual -> var_sum -> rsqrt -> h * rsqrt * weight",
        axes=[
            AxisSpec("Rows", rows, AxisRole.PARALLEL, (1,)),
            AxisSpec("Cols", cols, AxisRole.REDUCTION, (cols,)),
        ],
        stages=[
            StageNode(
                stage_id="var_reduce",
                name="Residual Add & Variance Reduction",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("Rows", "Cols"),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 3.0}),
                accesses=[
                    TensorAccessSpec("X", "read", ("Rows", "Cols"), repeatable_on_reread=True),
                    TensorAccessSpec("Res", "read", ("Rows", "Cols"), repeatable_on_reread=True),
                ],
            ),
            StageNode(
                stage_id="norm_scale",
                name="Normalize & Scale Writeback",
                kind=StageKind.SIMT_LOOP,
                active_axes=("Rows", "Cols"),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 2.0}),
                accesses=[
                    TensorAccessSpec("Weight", "read", ("Cols",)),
                    TensorAccessSpec("Out", "write", ("Rows", "Cols")),
                    TensorAccessSpec("H_out", "write", ("Rows", "Cols")),
                ],
            ),
        ],
        edges=[
            TensorEdge(
                edge_id="h_sum",
                src_stage_id="var_reduce",
                dst_stage_id="norm_scale",
                indexed_axes=("Rows", "Cols"),
                elem_dtype=dtype,
                allowed_residences=(ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE),
            )
        ],
        block_threads_candidates=(256,),
        vector_width_bytes_candidates=(16,),
        reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC),
        split_k_candidates=(1, 4),
    )
    return KernelSpec(
        op_id="blind_res_rmsnorm",
        name=f"ResidualRMSNorm_{rows}x{cols}",
        domain=Domain.LLM_INFERENCE,
        difficulty=Difficulty.MEDIUM,
        config_id=f"{rows}x{cols}_{dtype.value}",
        description="Module 6.3 Residual RMSNorm 策略反转盲测样本",
        tensors=[
            TensorContract("X", (rows, cols), dtype, role="input"),
            TensorContract("Res", (rows, cols), dtype, role="input"),
            TensorContract("Weight", (cols,), dtype, role="weight"),
            TensorContract("Out", (rows, cols), dtype, role="output"),
            TensorContract("H_out", (rows, cols), dtype, role="output"),
        ],
        candidate_dags=[dag],
        numerical_contract=NumericalContract(min_mul_dtype=dtype, min_acc_dtype=DType.FP32),
    )


def run_module6_blind_validation(profile: HardwareProfile) -> Dict[str, Any]:
    """在完全隔离的第 6 模块真实 C550 算子数据上运行盲测评估。"""
    platform = PerfModelingPlatform(profile=profile)

    latency_pairs: List[Dict[str, Any]] = []
    flip_checks: List[Dict[str, Any]] = []

    # ==================== 1. GEMM 瘦矩阵 M 扩展与方阵扩展定量盲测 (6.1A L651-L670) ====================
    thin_m_fp16_gt = [
        (1, 41.22), (4, 43.78), (16, 44.16), (64, 47.36),
        (256, 68.99), (1024, 180.61), (4096, 516.10),
    ]
    for m_val, gt_us in thin_m_fp16_gt:
        spec = build_gemm_spec(m_val, 4096, 4096, DType.FP16)
        rep = platform.evaluate_kernel(spec)
        latency_pairs.append({
            "case": f"GEMM_FP16_{m_val}x4096x4096",
            "group": "gemm_thin_m",
            "actual_us": gt_us,
            "pred_us": rep.optimal_latency_us,
            "ape_pct": abs(rep.optimal_latency_us - gt_us) / gt_us * 100.0,
        })

    thin_m_fp32_gt = [
        (1, 59.39), (4, 81.54), (16, 83.46), (64, 118.02),
        (256, 296.45), (1024, 985.60), (4096, 3862.78),
    ]
    for m_val, gt_us in thin_m_fp32_gt:
        spec = build_gemm_spec(m_val, 4096, 4096, DType.FP32)
        rep = platform.evaluate_kernel(spec)
        latency_pairs.append({
            "case": f"GEMM_FP32_{m_val}x4096x4096",
            "group": "gemm_thin_m_fp32",
            "actual_us": gt_us,
            "pred_us": rep.optimal_latency_us,
            "ape_pct": abs(rep.optimal_latency_us - gt_us) / gt_us * 100.0,
        })

    square_fp16_gt = [
        (64, 14.59), (128, 13.82), (256, 14.08), (512, 17.15),
        (1024, 28.42), (2048, 103.81), (4096, 517.63), (8192, 4005.20),
    ]
    for d_val, gt_us in square_fp16_gt:
        spec = build_gemm_spec(d_val, d_val, d_val, DType.FP16)
        rep = platform.evaluate_kernel(spec)
        latency_pairs.append({
            "case": f"GEMM_FP16_{d_val}^3",
            "group": "gemm_square",
            "actual_us": gt_us,
            "pred_us": rep.optimal_latency_us,
            "ape_pct": abs(rep.optimal_latency_us - gt_us) / gt_us * 100.0,
        })

    # ==================== 2. Tile16 vs Tile32 跨长宽比 Batch 2->3 胜负翻转检验 (6.1C.1 L707-L709) ====================
    tile_flip_gt = [
        (256, 256, 1, 28.67, 43.52),
        (256, 256, 2, 36.86, 44.16),
        (256, 256, 3, 49.15, 46.59),
        (256, 256, 4, 58.11, 50.69),
        (256, 256, 8, 99.58, 83.20),
        (64, 1024, 1, 29.70, 43.78),
        (64, 1024, 2, 37.38, 44.54),
        (64, 1024, 3, 49.92, 47.36),
        (64, 1024, 8, 100.35, 85.50),
        (1024, 64, 1, 28.93, 43.26),
        (1024, 64, 2, 37.89, 45.06),
        (1024, 64, 3, 49.41, 46.98),
        (1024, 64, 8, 99.84, 84.86),
    ]
    for m_v, n_v, b_v, gt_t16, gt_t32 in tile_flip_gt:
        spec = build_gemm_spec(m_v, n_v, 256, DType.FP32, use_simt_only=True, batch=b_v)
        dag = spec.candidate_dags[0]

        def _eval_tile(t_sz: int) -> float:
            t_pairs = (("B", 1), ("M", t_sz), ("N", t_sz), ("K", 16)) if b_v > 1 else (("M", t_sz), ("N", t_sz), ("K", 16))
            pt = StrategyPoint(
                dag_id=dag.dag_id,
                tile_sizes=t_pairs,
                block_threads=256,
                movement_engine=MovementEngine.LDG_STS,
                vector_width_bytes=4,
                swizzle_mode=SwizzleMode.PADDING,
                mul_dtype=DType.FP32,
                acc_dtype=DType.FP32,
            )
            ok, _, _, occ = check_constraints_and_occupancy(spec, dag, pt, profile)
            assert ok and occ is not None
            pred, _, _ = evaluate_strategy_cost(spec, dag, pt, occ, profile)
            return pred

        p_t16 = _eval_tile(16)
        p_t32 = _eval_tile(32)
        actual_winner = "tile16" if gt_t16 < gt_t32 else "tile32"
        pred_winner = "tile16" if p_t16 < p_t32 else "tile32"
        flip_checks.append({
            "case": f"SIMT_GEMM_{m_v}x{n_v}_B{b_v}",
            "family": "Tile16_vs_Tile32",
            "actual_winner": actual_winner,
            "pred_winner": pred_winner,
            "correct": actual_winner == pred_winner,
            "detail": f"GT({gt_t16:.1f} vs {gt_t32:.1f}) | Pred({p_t16:.1f} vs {p_t32:.1f})",
        })

    # ==================== 3. Residual RMSNorm 三策略六尺寸胜负翻转与防松散下界选反检验 (6.3 L768-L773) ====================
    rmsnorm_gt = [
        (32,   1024,  {"reread": 15.87,  "retain": 14.85,  "split": 17.02}),
        (416,  1024,  {"reread": 20.48,  "retain": 18.94,  "split": 30.98}),
        (32,   8192,  {"reread": 53.76,  "retain": 46.46,  "split": 29.06}),
        (416,  8192,  {"reread": 94.98,  "retain": 60.93,  "split": 76.54}),
        (4096, 8192,  {"reread": 549.63, "retain": 514.56, "split": 568.45}),
        (32,   32768, {"reread": 212.61, "retain": 225.92, "split": 74.24}),
    ]
    for r_v, c_v, gt_map in rmsnorm_gt:
        spec = build_residual_rmsnorm_spec(r_v, c_v, DType.FP32)
        dag = spec.candidate_dags[0]

        preds_map: Dict[str, float] = {}
        for name_k, res_pol, red_pol, sk in [
            ("reread", ResidencePolicy.REREAD_SOURCE,   ReductionPolicy.WAVE_SHUFFLE, 1),
            ("retain", ResidencePolicy.REGISTER_RETAIN, ReductionPolicy.WAVE_SHUFFLE, 1),
            ("split",  ResidencePolicy.REREAD_SOURCE,   ReductionPolicy.SPLIT_K_DETERMINISTIC, 4),
        ]:
            pt = StrategyPoint(
                dag_id=dag.dag_id,
                tile_sizes=(("Rows", 1), ("Cols", c_v)),
                block_threads=256,
                edge_residences=(("h_sum", res_pol),),
                vector_width_bytes=16,
                mul_dtype=DType.FP32,
                acc_dtype=DType.FP32,
                reduction_policy=red_pol,
                split_k=sk,
            )
            ok, _, _, occ = check_constraints_and_occupancy(spec, dag, pt, profile)
            assert ok and occ is not None
            p_us, _, _ = evaluate_strategy_cost(spec, dag, pt, occ, profile)
            preds_map[name_k] = p_us

        actual_best = min(gt_map, key=lambda k: gt_map[k])
        pred_best = min(preds_map, key=lambda k: preds_map[k])
        regret_pct = (gt_map[pred_best] - gt_map[actual_best]) / gt_map[actual_best] * 100.0
        flip_checks.append({
            "case": f"ResRMSNorm_{r_v}x{c_v}",
            "family": "RMSNorm_reread_retain_split",
            "actual_winner": actual_best,
            "pred_winner": pred_best,
            "correct": actual_best == pred_best,
            "regret_pct": round(regret_pct, 2),
            "detail": f"GT={gt_map} | Pred={preds_map}",
        })
        latency_pairs.append({
            "case": f"ResRMSNorm_{r_v}x{c_v}_best",
            "group": "rmsnorm",
            "actual_us": gt_map[actual_best],
            "pred_us": preds_map[pred_best],
            "ape_pct": abs(preds_map[pred_best] - gt_map[actual_best]) / gt_map[actual_best] * 100.0,
        })

    # ==================== 4. Weighted Histogram 直写 vs 私有表热点翻转 (6.4 L803) ====================
    for mode_name, c_hot_val, gt_direct, gt_priv in [
        ("Uniform", 0.01, 38.14, 39.04),
        ("Hot25",   0.25, 48.38, 37.76),
    ]:
        dag = AlgorithmicDAG(
            dag_id="hist",
            name="Weighted Scatter Histogram",
            description="N=65536 -> 256 bins uint32",
            axes=[AxisSpec("N", 65536, AxisRole.PARALLEL, (256,))],
            stages=[
                StageNode(
                    stage_id="scatter_hist",
                    name="Histogram Scatter",
                    kind=StageKind.GATHER_SCATTER,
                    active_axes=("N",),
                    op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 2.0}),
                    accesses=[
                        TensorAccessSpec("Idx", "read", ("N",)),
                        TensorAccessSpec("W", "read", ("N",)),
                        TensorAccessSpec("Bins", "atomic_add", ("N",), bytes_per_point=4.0),
                    ],
                )
            ],
            block_threads_candidates=(256,),
            reduction_candidates=(ReductionPolicy.GLOBAL_ATOMIC_DIRECT, ReductionPolicy.SMEM_PRIVATE_ATOMIC),
        )
        spec = KernelSpec(
            op_id="blind_hist",
            name=f"Histogram_{mode_name}",
            domain=Domain.SEARCH_REC,
            difficulty=Difficulty.SIMPLE,
            config_id=mode_name,
            description="Module 6.4 直方图热点反转盲测",
            tensors=[
                TensorContract("Idx", (65536,), DType.UINT32, role="input"),
                TensorContract("W", (65536,), DType.UINT32, role="input"),
                TensorContract("Bins", (256,), DType.UINT32, role="output"),
            ],
            candidate_dags=[dag],
            numerical_contract=NumericalContract(min_mul_dtype=DType.UINT32, min_acc_dtype=DType.UINT32),
            dynamic_stats=DynamicStats(atomic_hot_collision_ratio=c_hot_val, atomic_unique_buckets=256),
        )
        rep = platform.evaluate_kernel(spec)
        actual_w = "global_atomic_direct" if gt_direct < gt_priv else "smem_private_atomic"
        pred_w = rep.optimal_strategy.strategy.reduction_policy.value
        flip_checks.append({
            "case": f"Histogram_{mode_name}",
            "family": "Histogram_direct_vs_private",
            "actual_winner": actual_w,
            "pred_winner": pred_w,
            "correct": actual_w == pred_w,
            "detail": f"GT(dir={gt_direct}, priv={gt_priv}) | PredBest={rep.optimal_latency_us:.1f}us ({pred_w})",
        })

    # ==================== 5. GROUP_M (0->8) 与 BSM_DIRECT vs LDG_STS 翻转检验 (6.1C.2 L717-L719) ====================
    spec_4k = build_gemm_spec(4096, 4096, 4096, DType.FP16)
    dag_4k = spec_4k.candidate_dags[0]
    pt_gm1 = StrategyPoint(
        dag_id=dag_4k.dag_id,
        tile_sizes=(("M", 32), ("N", 64), ("K", 32)),
        block_threads=256,
        group_m=1,
        pipeline_stages=2,
        wait_policy=WaitPolicy.DEFERRED,
        movement_engine=MovementEngine.LDG_STS,
        swizzle_mode=SwizzleMode.GLOBAL_SRC_XOR,
        mul_dtype=DType.FP16,
        acc_dtype=DType.FP32,
    )
    pt_gm8 = StrategyPoint(
        dag_id=dag_4k.dag_id,
        tile_sizes=(("M", 32), ("N", 64), ("K", 32)),
        block_threads=256,
        group_m=8,
        pipeline_stages=2,
        wait_policy=WaitPolicy.DEFERRED,
        movement_engine=MovementEngine.LDG_STS,
        swizzle_mode=SwizzleMode.GLOBAL_SRC_XOR,
        mul_dtype=DType.FP16,
        acc_dtype=DType.FP32,
    )
    _, _, _, occ1 = check_constraints_and_occupancy(spec_4k, dag_4k, pt_gm1, profile)
    _, _, _, occ8 = check_constraints_and_occupancy(spec_4k, dag_4k, pt_gm8, profile)
    assert occ1 and occ8
    t_gm1, _, _ = evaluate_strategy_cost(spec_4k, dag_4k, pt_gm1, occ1, profile)
    t_gm8, _, _ = evaluate_strategy_cost(spec_4k, dag_4k, pt_gm8, occ8, profile)
    flip_checks.append({
        "case": "GEMM_4096_BM32_BN64_GROUP_M_1_vs_8",
        "family": "L2_Swizzle_GROUP_M",
        "actual_winner": "group_m_8",
        "pred_winner": "group_m_8" if t_gm8 < t_gm1 else "group_m_1",
        "correct": t_gm8 < t_gm1,
        "detail": f"GT(9100us -> 2935us) | Pred({t_gm1:.1f}us -> {t_gm8:.1f}us)",
    })

    # ==================== 6. Row Sum 单阶段 vs Split 两阶段翻转 (6.3A L791) ====================
    for r_s, c_s, gt_single, gt_split in [
        (32,   12288, 28.03, 16.90),
        (1024, 127,   14.46, 21.76),
        (127,  1025,  13.06, 16.51),
    ]:
        dag_rs = AlgorithmicDAG(
            dag_id="row_sum",
            name="Row Sum Reduction",
            description="2D Row Sum",
            axes=[
                AxisSpec("Rows", r_s, AxisRole.PARALLEL, (1,)),
                AxisSpec("Cols", c_s, AxisRole.REDUCTION, (c_s,)),
            ],
            stages=[
                StageNode(
                    stage_id="sum",
                    name="Row Sum",
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=("Rows", "Cols"),
                    op_counts=StageOpCounts(per_iter_ops={"valu_f32": 1.0}),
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
            op_id="blind_row_sum",
            name=f"RowSum_{r_s}x{c_s}",
            domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE,
            config_id=f"{r_s}x{c_s}",
            description="Module 6.3A Row Sum",
            tensors=[
                TensorContract("X", (r_s, c_s), DType.FP32, role="input"),
                TensorContract("Y", (r_s,), DType.FP32, role="output"),
            ],
            candidate_dags=[dag_rs],
            numerical_contract=NumericalContract(min_mul_dtype=DType.FP32, min_acc_dtype=DType.FP32),
        )
        rep_rs = platform.evaluate_kernel(spec_rs)
        act_w = "wave_shuffle" if gt_single < gt_split else "split_k_deterministic"
        prd_w = rep_rs.optimal_strategy.strategy.reduction_policy.value
        flip_checks.append({
            "case": f"RowSum_{r_s}x{c_s}",
            "family": "RowSum_single_vs_split",
            "actual_winner": act_w,
            "pred_winner": prd_w,
            "correct": act_w == prd_w,
            "detail": f"GT(single={gt_single}, split={gt_split}) | PredBest={rep_rs.optimal_latency_us:.1f}us ({prd_w})",
        })

    # ==================== 7. Attention 显式物化 DAG vs Flash 在线重缩放 DAG 竞标 (6.2 L732-L735) ====================
    for s_len, dt_att, gt_flash, gt_explicit in [
        (512,  DType.FP16, 46.98,  117.76),
        (2048, DType.FP16, 130.56, 351.87),
        (4096, DType.BF16, 215.04, 3052.90),
    ]:
        bh = 8
        d_h = 64
        dag_explicit = AlgorithmicDAG(
            dag_id="explicit_attn",
            name="Materialized SxS Attention",
            description="QK -> HBM S^2 -> Softmax -> PV",
            axes=[
                AxisSpec("BH", bh, AxisRole.BATCH, (1,)),
                AxisSpec("S_q", s_len, AxisRole.PARALLEL, (64,)),
                AxisSpec("S_kv", s_len, AxisRole.PARALLEL, (64,)),
                AxisSpec("D", d_h, AxisRole.REDUCTION, (64,)),
            ],
            stages=[
                StageNode(
                    stage_id="qk_mat",
                    name="QK GEMM",
                    kind=StageKind.MMA_LOOP,
                    active_axes=("BH", "S_q", "S_kv", "D"),
                    op_counts=StageOpCounts(per_iter_ops={"mma_auto": 2.0}),
                    accesses=[
                        TensorAccessSpec("Q", "read", ("BH", "S_q", "D"), can_stage_in_smem=True),
                        TensorAccessSpec("K", "read", ("BH", "S_kv", "D"), can_stage_in_smem=True),
                    ],
                ),
                StageNode(
                    stage_id="softmax_mat",
                    name="Materialized Softmax",
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=("BH", "S_q", "S_kv"),
                    op_counts=StageOpCounts(per_iter_ops={"sfu_exp2": 1.0, "valu_f32": 3.0}),
                    accesses=[],
                ),
                StageNode(
                    stage_id="pv_mat",
                    name="PV GEMM",
                    kind=StageKind.MMA_LOOP,
                    active_axes=("BH", "S_q", "D", "S_kv"),
                    op_counts=StageOpCounts(per_iter_ops={"mma_auto": 2.0}),
                    accesses=[
                        TensorAccessSpec("V", "read", ("BH", "S_kv", "D"), can_stage_in_smem=True),
                        TensorAccessSpec("O", "write", ("BH", "S_q", "D")),
                    ],
                ),
            ],
            edges=[
                TensorEdge("scores", "qk_mat", "softmax_mat", ("BH", "S_q", "S_kv"), DType.FP32, allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,)),
                TensorEdge("probs", "softmax_mat", "pv_mat", ("BH", "S_q", "S_kv"), dt_att, allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,)),
            ],
            movement_candidates=(MovementEngine.BSM_DIRECT,),
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
        )
        dag_flash = AlgorithmicDAG(
            dag_id="flash_attn",
            name="Online FlashAttention",
            description="片上在线重缩放单核融合",
            axes=[
                AxisSpec("BH", bh, AxisRole.BATCH, (1,)),
                AxisSpec("S_q", s_len, AxisRole.PARALLEL, (64,)),
                AxisSpec("D", d_h, AxisRole.PARALLEL, (64,)),
                AxisSpec("S_kv", s_len, AxisRole.REDUCTION, (64,)),
            ],
            stages=[
                StageNode(
                    stage_id="flash_loop",
                    name="Fused QK + Online Softmax + PV",
                    kind=StageKind.MMA_LOOP,
                    active_axes=("BH", "S_q", "D", "S_kv"),
                    op_counts=StageOpCounts(
                        per_iter_ops={"mma_auto": 4.0, "sfu_exp2": 1.0 / d_h},
                        tile_rescaling_unit="valu_f32",
                        tile_rescaling_axis="S_kv",
                        tile_rescaling_ops_per_step=1.0,
                    ),
                    accesses=[
                        TensorAccessSpec("Q", "read", ("BH", "S_q", "D"), can_stage_in_smem=True),
                        TensorAccessSpec("K", "read", ("BH", "S_kv", "D"), can_stage_in_smem=True),
                        TensorAccessSpec("V", "read", ("BH", "S_kv", "D"), can_stage_in_smem=True),
                        TensorAccessSpec("O", "write", ("BH", "S_q", "D")),
                    ],
                )
            ],
            block_threads_candidates=(128, 256),
            pipeline_stages_candidates=(2,),
            wave_role_candidates=(WaveRoleMode.PINGPONG_WAVE_GROUP,),
            wait_policy_candidates=(WaitPolicy.DEFERRED,),
            movement_candidates=(MovementEngine.BSM_DIRECT,),
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
        )
        spec_att = KernelSpec(
            op_id="blind_attn",
            name=f"Attn_S{s_len}_{dt_att.value}",
            domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.COMPLEX,
            config_id=f"S{s_len}_{dt_att.value}",
            description="Module 6.2 Attention 双 DAG 竞标",
            tensors=[
                TensorContract("Q", (bh, s_len, d_h), dt_att, role="input"),
                TensorContract("K", (bh, s_len, d_h), dt_att, role="input"),
                TensorContract("V", (bh, s_len, d_h), dt_att, role="input"),
                TensorContract("O", (bh, s_len, d_h), dt_att, role="output"),
            ],
            candidate_dags=[dag_explicit, dag_flash],
            numerical_contract=NumericalContract(min_mul_dtype=dt_att, min_acc_dtype=DType.FP32),
        )
        rep_att = platform.evaluate_kernel(spec_att)
        flip_checks.append({
            "case": f"Attention_B1H8D64_S{s_len}_{dt_att.value}",
            "family": "Attention_Flash_vs_Explicit_DAG",
            "actual_winner": "flash_attn",
            "pred_winner": rep_att.optimal_strategy.strategy.dag_id,
            "correct": rep_att.optimal_strategy.strategy.dag_id == "flash_attn",
            "detail": f"GT(flash={gt_flash}, exp={gt_explicit}) | PredDAGs={rep_att.best_per_dag_comparison}",
        })

    # ==================== 8. Merge 编译宽度溢出台阶 BS=2048 vs BS=4096 (6.5A L852-L853) ====================
    def _eval_merge_width(pad_pow2: bool, s_val: int) -> Tuple[float, int]:
        dag_m = AlgorithmicDAG(
            dag_id="lse_merge",
            name="Vocab LogSumExp Merge",
            description="N=32768 x S=2048/2049 FP32 Merge (retain PartMax & PartSum)",
            axes=[
                AxisSpec("N", 32768, AxisRole.PARALLEL, (1,)),
                AxisSpec("S", s_val, AxisRole.REDUCTION, (s_val,)),
            ],
            stages=[
                StageNode(
                    stage_id="max_pass",
                    name="Max & SumExp Pass",
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=("N", "S"),
                    op_counts=StageOpCounts(per_iter_ops={"sfu_exp2": 1.0, "valu_f32": 4.0}),
                    accesses=[
                        TensorAccessSpec("PartMax", "read", ("N", "S")),
                        TensorAccessSpec("PartSum", "read", ("N", "S")),
                        TensorAccessSpec("PartLogP", "read", ("N", "S")),
                        TensorAccessSpec("OutLSE", "write", ("N",)),
                    ],
                )
            ],
            edges=[
                TensorEdge(
                    "retained_lse",
                    "max_pass",
                    "max_pass",
                    ("N", "S"),
                    DType.FP32,
                    elements_per_point=2.0,
                    allowed_residences=(ResidencePolicy.REGISTER_RETAIN,),
                )
            ],
            block_threads_candidates=(64,),
            vector_width_bytes_candidates=(4,),
        )
        sp_m = KernelSpec(
            op_id="blind_merge",
            name="Merge_Width_Spill",
            domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.MEDIUM,
            config_id=f"S{s_val}_pad{pad_pow2}",
            description="Module 6.5A Merge 编译宽度溢出台阶",
            tensors=[
                TensorContract("PartMax", (32768, s_val), DType.FP32, role="input"),
                TensorContract("PartSum", (32768, s_val), DType.FP32, role="input"),
                TensorContract("PartLogP", (32768, s_val), DType.FP32, role="input"),
                TensorContract("OutLSE", (32768,), DType.FP32, role="output"),
            ],
            candidate_dags=[dag_m],
            tags={"compiler_pad_pow2_reduction": pad_pow2},
        )
        rep_m = platform.evaluate_kernel(sp_m)
        return rep_m.optimal_latency_us, rep_m.optimal_strategy.occupancy.spill_bytes_per_thread

    (t_bs2048, spill_2048) = _eval_merge_width(False, 2048)
    (t_bs4096, spill_4096) = _eval_merge_width(True, 2049)
    flip_checks.append({
        "case": "Merge_N32768_BS2048_vs_BS4096_Spill",
        "family": "Compiler_Pow2_Spill_Cliff",
        "actual_winner": "bs2048_no_spill",
        "pred_winner": "bs2048_no_spill" if (t_bs2048 < t_bs4096 and spill_2048 == 0 and spill_4096 > 0) else "bs4096_spill",
        "correct": (t_bs2048 < t_bs4096) and (spill_2048 == 0) and (spill_4096 > 0),
        "detail": f"GT(2193us [0B] -> 4168us [588B]) | Pred({t_bs2048:.1f}us [{spill_2048}B] -> {t_bs4096:.1f}us [{spill_4096}B])",
    })

    # ==================== 汇总统计指标 ====================
    apes = [p["ape_pct"] for p in latency_pairs]
    apes_sorted = sorted(apes)
    mape = sum(apes) / len(apes)
    mdape = apes_sorted[len(apes_sorted) // 2]
    spearman = _spearman_corr(
        [p["actual_us"] for p in latency_pairs],
        [p["pred_us"] for p in latency_pairs],
    )
    flip_acc = sum(1 for f in flip_checks if f["correct"]) / len(flip_checks) * 100.0

    return {
        "num_latency_cases": len(latency_pairs),
        "mape_pct": round(mape, 2),
        "mdape_pct": round(mdape, 2),
        "spearman_rho": round(spearman, 4),
        "num_flip_checks": len(flip_checks),
        "flip_accuracy_pct": round(flip_acc, 2),
        "latency_pairs": latency_pairs,
        "flip_checks": flip_checks,
    }
