"""未融合参考模型归约阶段对与多源范数展开模块 (Unfused Reductions Expansion)。

本模块严格基于 StageKind、StageOpCounts 指令配比及 TensorAccessSpec 轴投影关系推导单矩 RMSNorm、
带在线偏置/掩码的 Softmax 阶段对与多输入源联合内积/范数归约展开，零算子名与零特定张量名字面量。
"""

from dataclasses import replace
import math
from typing import List, Optional, Tuple

from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    StageNode,
    StageOpCounts,
    StrategyPoint,
    TensorAccessSpec,
    TensorContract,
)
from ..schemas.types import (
    AxisRole,
    DType,
    ResidencePolicy,
    StageKind,
)
from .stage_graph import resolve_stage_axes
from .unfused_primitives import UnfusedBuildContext, redirect_stage_edges


def try_expand_single_moment_rmsnorm_pair(
    ctx: UnfusedBuildContext,
    base_dag: AlgorithmicDAG,
    base_sigma: StrategyPoint,
    st: StageNode,
    st_app: StageNode,
) -> Optional[List[StageNode]]:
    """检测无偏置单矩均方根归一化阶段对 (REDUCTION_LOOP + SIMT_LOOP) 并还原逐算子 FP32 组合链。"""
    if st.kind != StageKind.REDUCTION_LOOP or st_app.kind != StageKind.SIMT_LOOP:
        return None
    if "sfu_rsqrt" not in st_app.op_counts.per_iter_ops:
        return None
    if "sfu_exp2" in st.op_counts.per_iter_ops or "sfu_exp2" in st_app.op_counts.per_iter_ops:
        return None
    if sum(st.op_counts.per_iter_ops.values()) > 3.5:
        return None

    par_r, red_r = resolve_stage_axes(base_dag, st, base_sigma, force_unfused_stages=True)
    par_r_names = tuple(ax.name for ax in par_r)
    red_r_names = tuple(ax.name for ax in red_r)
    if not par_r_names or not red_r_names:
        return None

    red_only_reads = [
        a for a in st_app.accesses
        if "read" in a.access_mode
        and a.indexed_axes
        and all(ax in red_r_names for ax in a.indexed_axes)
    ]
    if len(red_only_reads) != 1:
        return None

    p_vol_r = math.prod((ax.extent for ax in par_r), start=1)
    r_vol_r = math.prod((ax.extent for ax in red_r), start=1)
    tot_rms_elems = p_vol_r * r_vol_r

    rd_r = [a for a in st.accesses if "read" in a.access_mode and a.tensor_name in ctx.tmap]
    wr_a = [a for a in st_app.accesses if "write" in a.access_mode]
    scale_acc = red_only_reads[0]
    in_dt = ctx.tmap[rd_r[0].tensor_name].dtype if rd_r else base_sigma.mul_dtype

    ax_flat = f"__uf_rms_flat_{st.stage_id}"
    ctx.add_axis(AxisSpec(ax_flat, tot_rms_elems, AxisRole.PARALLEL, (512,)), 512)

    h_dt_n = f"__uf_rms_h_{st.stage_id}"
    h_f32_n = f"__uf_rms_hf32_{st.stage_id}"
    sq_f32_n = f"__uf_rms_sq_{st.stage_id}"
    rstd_n = f"__uf_rms_rstd_{st.stage_id}"
    norm_dt_n = f"__uf_rms_ndt_{st.stage_id}"
    ctx.add_aux_tensor(TensorContract(h_dt_n, (tot_rms_elems,), in_dt, role="workspace"))
    ctx.add_aux_tensor(TensorContract(h_f32_n, (tot_rms_elems,), DType.FP32, role="workspace"))
    ctx.add_aux_tensor(TensorContract(sq_f32_n, (tot_rms_elems,), DType.FP32, role="workspace"))
    ctx.add_aux_tensor(TensorContract(rstd_n, (p_vol_r,), DType.FP32, role="workspace"))
    ctx.add_aux_tensor(TensorContract(norm_dt_n, (tot_rms_elems,), in_dt, role="workspace"))

    rms_seq: List[StageNode] = []
    if len(rd_r) >= 2:
        rms_seq.append(
            StageNode(
                f"{st.stage_id}__res_add", "Unfused Residual Add", StageKind.SIMT_LOOP, (ax_flat,),
                StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
                [TensorAccessSpec(h_dt_n, "read", (ax_flat,), bytes_per_point=in_dt.bytes_exact * 2.0), TensorAccessSpec(h_dt_n, "write", (ax_flat,), bytes_per_point=in_dt.bytes_exact)],
            )
        )
    if in_dt.bytes_exact < 4.0:
        rms_seq.append(
            StageNode(
                f"{st.stage_id}__upcast_fp32", "Unfused RMSNorm Upcast to FP32", StageKind.SIMT_LOOP, (ax_flat,),
                StageOpCounts(per_iter_ops={"cvt": 1.0}),
                [TensorAccessSpec(h_dt_n, "read", (ax_flat,), bytes_per_point=in_dt.bytes_exact), TensorAccessSpec(h_f32_n, "write", (ax_flat,), bytes_per_point=4.0)],
            )
        )
    rms_seq.extend([
        StageNode(
            f"{st.stage_id}__pow2", "Unfused RMSNorm Square", StageKind.SIMT_LOOP, (ax_flat,),
            StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
            [TensorAccessSpec(h_f32_n, "read", (ax_flat,), bytes_per_point=4.0), TensorAccessSpec(sq_f32_n, "write", (ax_flat,), bytes_per_point=4.0)],
        ),
        StageNode(
            f"{st.stage_id}__mean_rsqrt", "Unfused RMSNorm Mean + Rsqrt Reduction", StageKind.REDUCTION_LOOP,
            par_r_names + red_r_names, StageOpCounts(per_iter_ops={"valu_f32": 1.0, "sfu_rsqrt": 1.0 / max(1, r_vol_r)}),
            [TensorAccessSpec(sq_f32_n, "read", par_r_names + red_r_names, bytes_per_point=4.0), TensorAccessSpec(rstd_n, "write", par_r_names, bytes_per_point=4.0)],
            reduction_axes=red_r_names,
        ),
        StageNode(
            f"{st.stage_id}__mul_rstd", "Unfused RMSNorm Broadcast Rstd Multiply", StageKind.SIMT_LOOP, (ax_flat,),
            StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
            [TensorAccessSpec(h_f32_n, "read", (ax_flat,), bytes_per_point=4.0 + 4.0 / max(1, r_vol_r)), TensorAccessSpec(h_f32_n, "write", (ax_flat,), bytes_per_point=4.0)],
        ),
    ])
    if in_dt.bytes_exact < 4.0:
        rms_seq.append(
            StageNode(
                f"{st.stage_id}__downcast", "Unfused RMSNorm Downcast from FP32", StageKind.SIMT_LOOP, (ax_flat,),
                StageOpCounts(per_iter_ops={"cvt": 1.0}),
                [TensorAccessSpec(h_f32_n, "read", (ax_flat,), bytes_per_point=4.0), TensorAccessSpec(norm_dt_n, "write", (ax_flat,), bytes_per_point=in_dt.bytes_exact)],
            )
        )
    scale_reads = [
        TensorAccessSpec(norm_dt_n, "read", (ax_flat,), bytes_per_point=in_dt.bytes_exact),
        TensorAccessSpec(scale_acc.tensor_name, "read", (ax_flat,), bytes_per_point=in_dt.bytes_exact / max(1, p_vol_r)),
    ]
    final_writes = (
        [TensorAccessSpec(wr_a[0].tensor_name, "write", (ax_flat,), bytes_per_point=in_dt.bytes_exact)]
        if wr_a
        else [TensorAccessSpec(norm_dt_n, "write", (ax_flat,), bytes_per_point=in_dt.bytes_exact)]
    )
    rms_seq.append(
        StageNode(
            f"{st_app.stage_id}__mul_scale", "Unfused RMSNorm Scale Writeback", StageKind.SIMT_LOOP,
            (ax_flat,), StageOpCounts(per_iter_ops={"vfma_f32": 1.0}), scale_reads + final_writes,
        )
    )
    ctx.edges = [
        e for e in ctx.edges
        if not (e.src_stage_id == st.stage_id and e.dst_stage_id == st_app.stage_id)
    ]
    ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, rms_seq[0].stage_id, rms_seq[-1].stage_id)
    ctx.edges = redirect_stage_edges(ctx.edges, st_app.stage_id, rms_seq[0].stage_id, rms_seq[-1].stage_id)
    return rms_seq


def try_expand_masked_biased_softmax_pair(
    ctx: UnfusedBuildContext,
    base_dag: AlgorithmicDAG,
    base_sigma: StrategyPoint,
    st: StageNode,
    st_app: StageNode,
) -> Optional[List[StageNode]]:
    """检测融合了在线偏置或因果掩码的 Softmax 阶段对，拆分为前置偏置/掩码逐元素核与两遍 Softmax 核。"""
    if st.kind != StageKind.REDUCTION_LOOP or st_app.kind != StageKind.SIMT_LOOP:
        return None
    ops = st.op_counts.per_iter_ops
    if "sfu_exp2" not in ops:
        return None
    has_bias_fma = ops.get("vfma_f32", 0.0) >= 1.0
    has_mask_int = ops.get("ialu_u32", 0.0) >= 1.0
    if not (has_bias_fma or has_mask_int):
        return None

    par_s, red_s = resolve_stage_axes(base_dag, st, base_sigma, force_unfused_stages=True)
    par_names = tuple(ax.name for ax in par_s)
    red_names = tuple(ax.name for ax in red_s)
    if not par_names or not red_names:
        return None
    tot_elems = math.prod((ax.extent for ax in par_s), start=1) * math.prod((ax.extent for ax in red_s), start=1)
    rd_accs = [a for a in st.accesses if "read" in a.access_mode and a.tensor_name in ctx.tmap]
    s_dt = ctx.tmap[rd_accs[0].tensor_name].dtype if rd_accs else base_sigma.mul_dtype

    ax_flat = f"__uf_sm_pre_{st.stage_id}"
    ctx.add_axis(AxisSpec(ax_flat, tot_elems, AxisRole.PARALLEL, (512,)), 512)
    buf_n = f"__uf_sm_scores_{st.stage_id}"
    ctx.add_aux_tensor(TensorContract(buf_n, (tot_elems,), s_dt, role="workspace"))

    pre_sm: List[StageNode] = []
    if has_bias_fma:
        pre_sm.append(
            StageNode(
                stage_id=f"{st.stage_id}__score_bias_add",
                name="Unfused Pre-Softmax Score Bias Add",
                kind=StageKind.SIMT_LOOP,
                active_axes=(ax_flat,),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
                accesses=[
                    TensorAccessSpec(buf_n, "read", (ax_flat,), bytes_per_point=s_dt.bytes_exact * 2.0),
                    TensorAccessSpec(buf_n, "write", (ax_flat,), bytes_per_point=s_dt.bytes_exact),
                ],
            )
        )
    if has_mask_int:
        pre_sm.append(
            StageNode(
                stage_id=f"{st.stage_id}__causal_mask_fill",
                name="Unfused Pre-Softmax Causal Mask Fill",
                kind=StageKind.SIMT_LOOP,
                active_axes=(ax_flat,),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 2.0}),
                accesses=[
                    TensorAccessSpec(buf_n, "read", (ax_flat,), bytes_per_point=s_dt.bytes_exact),
                    TensorAccessSpec(buf_n, "write", (ax_flat,), bytes_per_point=s_dt.bytes_exact),
                ],
            )
        )

    clean_sm_ops = {k: v for k, v in ops.items() if k in {"sfu_exp2", "valu_f32"}}
    st_sm_red = replace(
        st,
        op_counts=replace(st.op_counts, per_iter_ops=clean_sm_ops),
        accesses=[
            TensorAccessSpec(buf_n, "read", par_names + red_names, bytes_per_point=s_dt.bytes_exact, repeatable_on_reread=True),
        ],
    )
    ctx.edges = [
        replace(e, allowed_residences=(ResidencePolicy.REREAD_SOURCE,))
        if (e.src_stage_id == st.stage_id and e.dst_stage_id == st_app.stage_id)
        else e
        for e in ctx.edges
    ]
    seq_sm = pre_sm + [st_sm_red, st_app]
    for e_idx, edge in enumerate(ctx.edges):
        if edge.dst_stage_id == st.stage_id and edge.src_stage_id != st.stage_id:
            ctx.edges[e_idx] = replace(edge, dst_stage_id=seq_sm[0].stage_id)
    return seq_sm


def try_expand_multi_source_norm_reduction(
    ctx: UnfusedBuildContext,
    st: StageNode,
    par_names: Tuple[str, ...],
    red_names: Tuple[str, ...],
    par_vol: int,
    red_vol: int,
) -> Optional[List[StageNode]]:
    """将多输入源联合内积与各自范数单遍归约拆分为逐元素乘积、独立归约与除法阶段序列。"""
    full_rank_reads = [
        a for a in st.accesses
        if "read" in a.access_mode and len(a.indexed_axes) >= 2 and a.tensor_name in ctx.tmap
    ]
    if (
        st.kind != StageKind.REDUCTION_LOOP
        or red_vol <= 1
        or len(full_rank_reads) < 2
        or "sfu_rsqrt" not in st.op_counts.per_iter_ops
        or not any("write" in a.access_mode for a in st.accesses)
    ):
        return None

    c_dt = ctx.tmap[full_rank_reads[0].tensor_name].dtype
    all_cr_axes = par_names + red_names
    prod_n = f"__uf_cos_prod_{st.stage_id}"
    dot_n = f"__uf_cos_dot_{st.stage_id}"
    ctx.add_aux_tensor(TensorContract(prod_n, (par_vol * red_vol,), c_dt, role="workspace"))
    ctx.add_aux_tensor(TensorContract(dot_n, (par_vol,), DType.FP32, role="workspace"))
    out_cr_acc = next(a for a in st.accesses if "write" in a.access_mode)

    cos_seq: List[StageNode] = [
        StageNode(
            stage_id=f"{st.stage_id}__pairwise_mul",
            name=f"{st.name} Unfused Pairwise Multiply",
            kind=StageKind.SIMT_LOOP,
            active_axes=all_cr_axes,
            reduction_axes=(),
            op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
            accesses=full_rank_reads[:2] + [
                TensorAccessSpec(prod_n, "write", all_cr_axes, bytes_per_point=c_dt.bytes_exact),
            ],
        ),
        StageNode(
            stage_id=f"{st.stage_id}__dot_sum",
            name=f"{st.name} Unfused Dot Sum Reduction",
            kind=StageKind.REDUCTION_LOOP,
            active_axes=all_cr_axes,
            reduction_axes=red_names,
            op_counts=StageOpCounts(per_iter_ops={"valu_f32": 1.0}),
            accesses=[
                TensorAccessSpec(prod_n, "read", all_cr_axes, bytes_per_point=c_dt.bytes_exact),
                TensorAccessSpec(dot_n, "write", par_names, bytes_per_point=4.0),
            ],
        ),
    ]
    for s_idx_c, r_acc_c in enumerate(full_rank_reads[:2]):
        cos_seq.extend([
            StageNode(
                f"{st.stage_id}__norm_sq_{s_idx_c}", f"{st.name} Unfused Input {s_idx_c + 1} Square",
                StageKind.SIMT_LOOP, all_cr_axes, StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
                [r_acc_c, TensorAccessSpec(prod_n, "write", all_cr_axes, bytes_per_point=c_dt.bytes_exact)],
                reduction_axes=(),
            ),
            StageNode(
                f"{st.stage_id}__norm_sum_{s_idx_c}", f"{st.name} Unfused Input {s_idx_c + 1} L2-Norm Reduction",
                StageKind.REDUCTION_LOOP, all_cr_axes,
                StageOpCounts(per_iter_ops={"valu_f32": 1.0, "sfu_rsqrt": 1.0 / max(1, red_vol)}),
                [TensorAccessSpec(prod_n, "read", all_cr_axes, bytes_per_point=c_dt.bytes_exact), TensorAccessSpec(dot_n, "write", par_names, bytes_per_point=4.0)],
                reduction_axes=red_names,
            ),
        ])
    cos_seq.append(
        StageNode(
            f"{st.stage_id}__norm_div", f"{st.name} Unfused Norm Normalize Divide",
            StageKind.SIMT_LOOP, par_names, StageOpCounts(per_iter_ops={"vfma_f32": 2.0, "sfu_rcp": 1.0}),
            [TensorAccessSpec(dot_n, "read", par_names, bytes_per_point=12.0), out_cr_acc],
            reduction_axes=(),
        )
    )
    ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, cos_seq[0].stage_id, cos_seq[-1].stage_id)
    return cos_seq


def try_expand_logprob_entropy_reduction(
    ctx: UnfusedBuildContext,
    base_sigma: StrategyPoint,
    st: StageNode,
    par_names: Tuple[str, ...],
    red_names: Tuple[str, ...],
    par_vol: int,
    red_vol: int,
) -> Optional[List[StageNode]]:
    """展开同时输出多目标的对数概率与分布熵大宽度归约阶段为 FP32 log_softmax + exp + 乘积归约序列。"""
    ops = st.op_counts.per_iter_ops
    wr_accs = [a for a in st.accesses if "write" in a.access_mode]
    if (
        st.kind != StageKind.REDUCTION_LOOP
        or red_vol < 1024
        or len(wr_accs) < 2
        or ops.get("sfu_exp2", 0.0) < 0.5
        or ops.get("vfma_f32", 0.0) < 1.5
    ):
        return None
    rd_accs = [a for a in st.accesses if "read" in a.access_mode and a.tensor_name in ctx.tmap]
    in_dt = ctx.tmap[rd_accs[0].tensor_name].dtype if rd_accs else base_sigma.mul_dtype
    all_axes = par_names + red_names
    tot_elems = par_vol * red_vol
    lg_dt_n, lg_f32_n, lp_n = f"__uf_lse_in_{st.stage_id}", f"__uf_lse_f32_{st.stage_id}", f"__uf_logp_{st.stage_id}"
    ctx.add_aux_tensor(TensorContract(lg_dt_n, (tot_elems,), in_dt, role="workspace"))
    ctx.add_aux_tensor(TensorContract(lg_f32_n, (tot_elems,), DType.FP32, role="workspace"))
    ctx.add_aux_tensor(TensorContract(lp_n, (tot_elems,), DType.FP32, role="workspace"))
    seq: List[StageNode] = []
    if in_dt.bytes_exact < 4.0:
        seq.append(
            StageNode(
                f"{st.stage_id}__upcast_f32", f"{st.name} Unfused Logits Upcast FP32",
                StageKind.SIMT_LOOP, all_axes, StageOpCounts(per_iter_ops={"cvt": 1.0}),
                [TensorAccessSpec(lg_dt_n, "read", all_axes, bytes_per_point=in_dt.bytes_exact), TensorAccessSpec(lg_f32_n, "write", all_axes, bytes_per_point=4.0)],
                reduction_axes=(),
            )
        )
    seq.extend([
        StageNode(
            f"{st.stage_id}__log_softmax", f"{st.name} Unfused FP32 LogSoftmax",
            StageKind.REDUCTION_LOOP, all_axes, StageOpCounts(per_iter_ops={"sfu_exp2": 1.0, "valu_f32": 3.0}),
            [TensorAccessSpec(lg_f32_n, "read", all_axes, bytes_per_point=8.0), TensorAccessSpec(lp_n, "write", all_axes, bytes_per_point=4.0)],
            reduction_axes=red_names,
        ),
        StageNode(
            f"{st.stage_id}__prob_exp", f"{st.name} Unfused Prob Exp",
            StageKind.SIMT_LOOP, all_axes, StageOpCounts(per_iter_ops={"sfu_exp2": 1.0}),
            [TensorAccessSpec(lp_n, "read", all_axes, bytes_per_point=4.0), TensorAccessSpec(lg_f32_n, "write", all_axes, bytes_per_point=4.0)],
            reduction_axes=(),
        ),
        StageNode(
            f"{st.stage_id}__plogp_mul", f"{st.name} Unfused Neg Prob*LogProb",
            StageKind.SIMT_LOOP, all_axes, StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
            [TensorAccessSpec(lp_n, "read", all_axes, bytes_per_point=8.0), TensorAccessSpec(lg_f32_n, "write", all_axes, bytes_per_point=4.0)],
            reduction_axes=(),
        ),
        StageNode(
            f"{st.stage_id}__entropy_sum", f"{st.name} Unfused Entropy Sum Reduction",
            StageKind.REDUCTION_LOOP, all_axes, StageOpCounts(per_iter_ops={"valu_f32": 1.0}),
            [TensorAccessSpec(lg_f32_n, "read", all_axes, bytes_per_point=4.0)] + wr_accs,
            reduction_axes=red_names,
        ),
    ])
    ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, seq[0].stage_id, seq[-1].stage_id)
    return seq
