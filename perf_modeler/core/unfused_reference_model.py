"""未融合框架/基础算子库参考路径分解与耗时评估协调器 (Unfused Reference Orchestrator)。

模块化子系统划分：
- unfused_primitives.py      : 展开上下文管理、跨阶段边重定向与基础 SIMT 拆核计数；
- unfused_reductions.py      : 单矩 RMSNorm、带偏置/掩码 Softmax 阶段对与多输入源范数归约展开；
- unfused_attention.py       : 注意力双矩阵乘收缩拓扑、低比特反量化、潜向量拼接与 GQA 展开；
- unfused_mma.py             : 一般矩阵乘低比特分组权重反量化、非线性后处理与分离前缀合并图展开；
- unfused_irregular.py       : 间接聚集池化（含空间哈希坐标与低比特解包）、加权原子更新与基数 Top-K 展开；
- unfused_recurrence_simt.py : 循环携带状态递推、四点双线性采样与复合逐元素链展开；
- unfused_reference_model.py : 基准候选图定位、整图展开协调与统一硬件物理底座评估。
"""

from dataclasses import replace
import math
from typing import Dict, List, Tuple

from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    KernelSpec,
    OccupancyMetrics,
    StageNode,
    StrategyEvaluation,
    StrategyPoint,
)
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import (
    CommOrderPolicy,
    MovementEngine,
    ReductionPolicy,
    ResidencePolicy,
    StageKind,
    WaitPolicy,
    WaveRoleMode,
)
from .attribution import build_bottleneck_attribution
from .maca_eager_broadcast import TORCH_BUILD, maca_broadcast_launch, price_dimension_read
from .constraint_pruner import check_constraints_and_occupancy
from .cost_estimator import evaluate_strategy_cost
from .stage_graph import resolve_stage_axes
from .unfused_attention import try_expand_attention_mma_stage
from .unfused_irregular import (
    try_expand_indirect_gather_pool_stage,
    try_expand_multi_write_scatter_stage,
    try_expand_radix_topk_stage,
    try_expand_weighted_atomic_stage,
)
from .unfused_mma import (
    expand_general_mma_stage,
    try_expand_split_prefix_suffix_attn_dag,
)
from .unfused_primitives import UnfusedBuildContext
from .unfused_recurrence_simt import (
    try_expand_bilinear_or_composite_simt,
    try_expand_serial_recurrence_stage,
)
from .unfused_reductions import (
    try_expand_logprob_entropy_reduction,
    try_expand_masked_biased_softmax_pair,
    try_expand_multi_source_norm_reduction,
    try_expand_single_moment_rmsnorm_pair,
)


def select_unfused_reference_dag(spec: KernelSpec) -> AlgorithmicDAG:
    """从候选算法图中定位对应框架/算子库默认未融合参考路径的基准 DAG。"""
    if len(spec.candidate_dags) <= 1:
        return spec.candidate_dags[0]
    for d in spec.candidate_dags:
        if d.is_framework_baseline:
            return d
    for d in spec.candidate_dags:
        if ReductionPolicy.GLOBAL_ATOMIC_DIRECT in d.reduction_candidates:
            return d

    def _materialized_volume(d: AlgorithmicDAG) -> float:
        ax_m = d.axis_map()
        vol = 0.0
        for e in d.edges:
            if (
                e.src_stage_id != e.dst_stage_id
                and ResidencePolicy.MATERIALIZE_GLOBAL in e.allowed_residences
                and ReductionPolicy.ROW_EXCLUSIVE_GATHER not in d.reduction_candidates
            ):
                pts = e.elements_per_point
                for an in e.indexed_axes:
                    if an in ax_m:
                        pts *= ax_m[an].extent
                vol += pts * e.elem_dtype.bytes_exact
        return vol

    best_mat = max(spec.candidate_dags, key=_materialized_volume)
    if _materialized_volume(best_mat) > 0.0:
        return best_mat
    return spec.candidate_dags[0]


def _build_expanded_unfused_spec(
    spec: KernelSpec,
    base_dag: AlgorithmicDAG,
    base_sigma: StrategyPoint,
    cu_count: int = 104,
    l2_cache_total_bytes: int = 8 * 1024 * 1024,
) -> Tuple[KernelSpec, AlgorithmicDAG, StrategyPoint]:
    """基于声明式阶段拓扑将复合融合节点还原为标准算子库逐原语执行图。"""
    ctx = UnfusedBuildContext(
        tmap=spec.tensor_map(),
        tensors=list(spec.tensors),
        axes=list(base_dag.axes),
        axis_map={ax.name: ax for ax in base_dag.axes},
        edges=list(base_dag.edges),
        tile_overrides=dict(base_sigma.tile_dict()),
        cu_count=cu_count,
        l2_cache_total_bytes=l2_cache_total_bytes,
    )

    split_pref_stages = try_expand_split_prefix_suffix_attn_dag(ctx, base_dag)
    if split_pref_stages is not None:
        exp_dag = replace(base_dag, axes=ctx.axes, stages=split_pref_stages, edges=[])
        exp_spec = replace(spec, tensors=ctx.tensors, candidate_dags=[exp_dag])
        updated_tiles = tuple((ax.name, ctx.tile_overrides[ax.name]) for ax in ctx.axes)
        exp_sigma = replace(
            base_sigma,
            tile_sizes=updated_tiles,
            edge_residences=(),
            pipeline_stages=ctx.pipeline_stages_override or base_sigma.pipeline_stages,
            comm_order_policy=CommOrderPolicy.SERIAL,
            comm_pipeline_chunks=1,
            mul_dtype=ctx.mul_dt_override or base_sigma.mul_dtype,
        )
        return exp_spec, exp_dag, exp_sigma

    new_stages: List[StageNode] = []
    st_idx = 0
    while st_idx < len(base_dag.stages):
        st_pos = st_idx
        st = base_dag.stages[st_idx]
        st_idx += 1

        # A native pointwise loop can contain multiple ALU/SFU instructions
        # inside one launch. Index-range splitting still belongs to TensorIterator.
        if st.native_pointwise_loop:
            new_stages.append(st)
            continue

        if st_idx < len(base_dag.stages):
            rms_pair = try_expand_single_moment_rmsnorm_pair(ctx, base_dag, base_sigma, st, base_dag.stages[st_idx])
            if rms_pair is not None:
                st_idx += 1
                new_stages.extend(rms_pair)
                continue
            sm_pair = try_expand_masked_biased_softmax_pair(ctx, base_dag, base_sigma, st, base_dag.stages[st_idx])
            if sm_pair is not None:
                st_idx += 1
                new_stages.extend(sm_pair)
                continue

        if st.kind in {StageKind.COLLECTIVE_COMM, StageKind.P2P_RDMA, StageKind.DMA_COPY}:
            new_stages.append(st)
            continue

        par_axes, red_axes = resolve_stage_axes(base_dag, st, base_sigma, force_unfused_stages=True)
        par_names = tuple(ax.name for ax in par_axes)
        red_names = tuple(ax.name for ax in red_axes)
        par_vol = math.prod((ax.extent for ax in par_axes), start=1)
        red_vol = math.prod((ax.extent for ax in red_axes), start=1)

        attn_seq = try_expand_attention_mma_stage(ctx, st, par_axes, red_axes)
        if attn_seq is not None:
            new_stages.extend(attn_seq)
            continue

        if st.kind == StageKind.MMA_LOOP:
            new_stages.extend(expand_general_mma_stage(ctx, base_sigma, st, par_names, par_vol, red_names, red_vol))
            continue

        for expanded in (
            try_expand_serial_recurrence_stage(ctx, base_sigma, st, par_axes, red_axes, par_vol, red_vol),
            try_expand_multi_source_norm_reduction(ctx, st, par_names, red_names, par_vol, red_vol),
            try_expand_logprob_entropy_reduction(ctx, base_sigma, st, par_names, red_names, par_vol, red_vol),
            try_expand_indirect_gather_pool_stage(ctx, st, par_names, red_names, par_vol, red_vol),
            try_expand_multi_write_scatter_stage(ctx, st, par_names, red_vol),
            try_expand_weighted_atomic_stage(ctx, base_sigma, st, par_names, par_vol),
            try_expand_radix_topk_stage(ctx, st, par_names, red_names, par_vol, red_vol),
            try_expand_bilinear_or_composite_simt(ctx, base_dag, base_sigma, st, st_pos, par_names, red_names, par_vol, red_vol),
        ):
            if expanded is not None:
                new_stages.extend(expanded)
                break
        else:
            new_stages.append(st)

    exp_dag = replace(base_dag, axes=ctx.axes, stages=new_stages, edges=ctx.edges, mul_dtype_candidates=None)
    exp_spec = replace(spec, tensors=ctx.tensors, candidate_dags=[exp_dag])
    updated_tiles = tuple((ax.name, ctx.tile_overrides.get(ax.name, ax.tile_candidates[0])) for ax in ctx.axes)
    edge_map = {e.edge_id: e for e in ctx.edges}
    unfused_edge_res = tuple(
        (
            eid,
            ResidencePolicy.MATERIALIZE_GLOBAL
            if (
                eid in edge_map
                and edge_map[eid].src_stage_id != edge_map[eid].dst_stage_id
                and ResidencePolicy.MATERIALIZE_GLOBAL in edge_map[eid].allowed_residences
            )
            else (
                ResidencePolicy.REREAD_SOURCE
                if (
                    eid in edge_map
                    and edge_map[eid].src_stage_id != edge_map[eid].dst_stage_id
                    and ResidencePolicy.REREAD_SOURCE in edge_map[eid].allowed_residences
                )
                else pol
            ),
        )
        for eid, pol in base_sigma.edge_residences
        if eid in edge_map
    )
    exp_sigma = replace(
        base_sigma,
        tile_sizes=updated_tiles,
        edge_residences=unfused_edge_res,
        pipeline_stages=ctx.pipeline_stages_override if ctx.pipeline_stages_override is not None else base_sigma.pipeline_stages,
        comm_order_policy=CommOrderPolicy.SERIAL,
        comm_pipeline_chunks=1,
        mul_dtype=ctx.mul_dt_override if ctx.mul_dt_override is not None else base_sigma.mul_dtype,
    )
    return exp_spec, exp_dag, exp_sigma


def evaluate_unfused_reference(
    *,
    spec: KernelSpec,
    dag_lookup: Dict[str, AlgorithmicDAG],
    valid_evals: List[StrategyEvaluation],
    best_eval: StrategyEvaluation,
    profile: HardwareProfile,
) -> StrategyEvaluation:
    """基于同一套物理子系统评估未融合逐原语参考路径耗时 T_ref。"""
    ref_dag = select_unfused_reference_dag(spec)
    dag_evals = [e for e in valid_evals if e.strategy.dag_id == ref_dag.dag_id] or [best_eval]

    # Native source-selected wave geometry has no framework dispatch contract.
    dag_evals = [e for e in dag_evals if e.strategy.reduction_policy != ReductionPolicy.WAVE_PER_ROW
                 and not e.strategy.stage_tile_sizes and not e.strategy.gather_rows_per_cta
                 and not e.strategy.linear_vector_elements] or dag_evals
    serial_evals = [e for e in dag_evals if e.strategy.comm_order_policy == CommOrderPolicy.SERIAL] or dag_evals
    direct_atomic_evals = [e for e in serial_evals if e.strategy.reduction_policy == ReductionPolicy.GLOBAL_ATOMIC_DIRECT]
    pool_evals = direct_atomic_evals or serial_evals

    non_split = [e for e in pool_evals if e.strategy.split_k == 1]
    if non_split:
        pool_evals = non_split

    reread_evals = [
        e for e in pool_evals
        if all(pol != ResidencePolicy.REGISTER_RETAIN for _, pol in e.strategy.edge_residences)
    ] or pool_evals

    reread_evals_sorted = sorted(
        reread_evals,
        key=lambda e: (1 if e.occupancy.spill_bytes_per_thread > 0 else 0, e.predicted_latency_us),
    )
    base_ev = reread_evals_sorted[0]
    base_dag = dag_lookup[base_ev.strategy.dag_id]

    base_strategy = replace(base_ev.strategy,launch_strategies=())
    exp_spec, exp_dag, unfused_sigma = _build_expanded_unfused_spec(
        spec,
        base_dag,
        base_strategy,
        cu_count=profile.quota.cu_count,
        l2_cache_total_bytes=profile.quota.l2_cache_total_bytes,
    )
    if (profile.supplement or {}).get("framework_torch_build") == TORCH_BUILD:
        dispatches = {}
        calibration = profile.supplement.get("launch_dimension_microprobe")
        for primitive_id, operands in spec.tags.get("binary_iterators", {}).items():
            launch = maca_broadcast_launch(operands, profile.quota.cu_count)
            if launch is not None:
                dispatches[int(primitive_id)] = price_dimension_read(launch, calibration) if calibration else launch
        if dispatches:
            exp_spec = replace(exp_spec, tags={**exp_spec.tags, "eager_broadcast_dispatches": dispatches})
    if unfused_sigma.vector_width_bytes > 4 and any(t.alignment_bytes < unfused_sigma.vector_width_bytes for t in exp_spec.tensors):
        patched_tensors = [
            replace(t, alignment_bytes=max(t.alignment_bytes, unfused_sigma.vector_width_bytes))
            if t.name.startswith("__uf_")
            else t
            for t in exp_spec.tensors
        ]
        check_spec = replace(exp_spec, tensors=patched_tensors)
    else:
        check_spec = exp_spec

    if unfused_sigma.mul_dtype.precision_rank < check_spec.numerical_contract.min_mul_dtype.precision_rank:
        check_spec = replace(
            check_spec,
            numerical_contract=replace(check_spec.numerical_contract, min_mul_dtype=unfused_sigma.mul_dtype),
        )

    def _eval_unfused_candidate(cand_sigma: StrategyPoint) -> Tuple[StrategyPoint, OccupancyMetrics, float, float, List]:
        s_cur = cand_sigma
        ok_c, v_c, _, occ_c = check_constraints_and_occupancy(spec=check_spec, dag=exp_dag, strategy=s_cur, profile=profile)
        if (not ok_c or occ_c is None) and s_cur.pipeline_stages > 1:
            s_cur = replace(s_cur, pipeline_stages=1, wait_policy=WaitPolicy.IMMEDIATE)
            ok_c, v_c, _, occ_c = check_constraints_and_occupancy(spec=check_spec, dag=exp_dag, strategy=s_cur, profile=profile)
        if (not ok_c or occ_c is None) and v_c == "SHARED_MEM_EXCEEDED":
            s_cur = replace(s_cur, movement_engine=MovementEngine.LSU_SCALAR_VEC)
            ok_c, _, _, occ_c = check_constraints_and_occupancy(spec=check_spec, dag=exp_dag, strategy=s_cur, profile=profile)
        occ_use = occ_c if (ok_c and occ_c is not None) else base_ev.occupancy
        p_us, lb_us, brks = evaluate_strategy_cost(
            spec=exp_spec,
            dag=exp_dag,
            strategy=s_cur,
            occ=occ_use,
            profile=profile,
            force_unfused_stages=True,
        )
        return s_cur, occ_use, p_us, lb_us, brks

    orig_unfused_sigma = replace(
        unfused_sigma,
        wave_role_mode=WaveRoleMode.SAME_WAVE,
        reduction_policy=ReductionPolicy.WAVE_SHUFFLE if unfused_sigma.split_k > 1 else unfused_sigma.reduction_policy,
        split_k=1 if unfused_sigma.split_k > 1 else unfused_sigma.split_k,
    )
    unfused_sigma, unfused_occ, pred_ref_us, lb_ref_us, ref_breakdowns = _eval_unfused_candidate(orig_unfused_sigma)

    # 若前置独立反量化核已移除原压缩片上边，标准算子库通用矩阵乘主核恢复对齐异步直搬通道竞标
    if (
        orig_unfused_sigma.movement_engine == MovementEngine.LDG_STS
        and MovementEngine.BSM_DIRECT in base_dag.movement_candidates
        and orig_unfused_sigma.vector_width_bytes == 16
        and not exp_dag.edges
    ):
        alt_b = replace(orig_unfused_sigma, movement_engine=MovementEngine.BSM_DIRECT)
        s_alt, occ_alt, p_alt, lb_alt, brk_alt = _eval_unfused_candidate(alt_b)
        if p_alt < pred_ref_us:
            unfused_sigma, unfused_occ, pred_ref_us, lb_ref_us, ref_breakdowns = s_alt, occ_alt, p_alt, lb_alt, brk_alt

    pred_ref_us = round(max(best_eval.predicted_latency_us, pred_ref_us), 3)
    ref_attr = build_bottleneck_attribution(
        spec=exp_spec,
        dag=exp_dag,
        strategy=unfused_sigma,
        occ=unfused_occ,
        breakdowns=ref_breakdowns,
        total_us=pred_ref_us,
        profile=profile,
    )
    reported_sigma = replace(
        base_ev.strategy,
        comm_order_policy=CommOrderPolicy.SERIAL,
        comm_pipeline_chunks=1,
    )
    return StrategyEvaluation(
        strategy=reported_sigma,
        predicted_latency_us=pred_ref_us,
        naive_lower_bound_us=lb_ref_us,
        occupancy=unfused_occ,
        stage_breakdowns=ref_breakdowns,
        attribution=ref_attr,
    )
