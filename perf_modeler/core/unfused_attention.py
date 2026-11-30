"""未融合参考模型注意力族展开模块 (Unfused Attention Expansion)。

本模块完全依据多维张量收缩拓扑（Query-Key-Value 共享轴投影、4D 张量维度比、在线重缩放标记与低比特精度属性）
推导标准算子库未融合执行图，严格零特定张量名与零特定坐标轴名字符串字面量。
"""

from dataclasses import replace
import math
from typing import List, Optional, Tuple

from ..schemas.kernel_schema import (
    AxisSpec,
    StageNode,
    StageOpCounts,
    TensorAccessSpec,
    TensorContract,
)
from ..schemas.types import (
    AxisRole,
    DType,
    StageKind,
)
from .unfused_primitives import UnfusedBuildContext, redirect_stage_edges


def _build_attention_pre_stages(
    ctx: UnfusedBuildContext,
    st: StageNode,
    par_axes: List[AxisSpec],
    m_ax: AxisSpec,
    d_ax: AxisSpec,
    q_t: TensorContract,
    k_t: TensorContract,
    v_t: TensorContract,
    f_dt: DType,
) -> List[StageNode]:
    """构建标准算子库在调用 SDPA 前的 RoPE、低比特反量化、尾维拼接与 GQA 展开前置阶段序列。"""
    pre_stages: List[StageNode] = []

    if "vfma_f32" in st.op_counts.per_iter_ops and st.op_counts.tile_rescaling_unit is not None:
        q_ax_n = f"__uf_{st.stage_id}_q_flat"
        ctx.add_axis(AxisSpec(q_ax_n, q_t.num_elements, AxisRole.PARALLEL, (512,)), 512)
        q_rope_buf = f"__uf_q_rope_{st.stage_id}"
        ctx.add_aux_tensor(TensorContract(q_rope_buf, (q_t.num_elements,), f_dt, role="workspace"))
        for r_i in range(4):
            pre_stages.append(
                StageNode(
                    stage_id=f"{st.stage_id}__rope_{r_i}",
                    name=f"{st.name} Unfused RoPE Step {r_i + 1}",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=(q_ax_n,),
                    op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
                    accesses=[
                        TensorAccessSpec(q_rope_buf, "read", (q_ax_n,)),
                        TensorAccessSpec(q_rope_buf, "write", (q_ax_n,)),
                    ],
                )
            )

    for op_i, tk_obj in enumerate((q_t, k_t, v_t)):
        if tk_obj.dtype in {DType.INT8, DType.UINT8, DType.FP8_E4M3, DType.FP8_E5M2}:
            ax_c = f"__uf_{st.stage_id}_cast_{op_i}"
            ctx.add_axis(AxisSpec(ax_c, tk_obj.num_elements, AxisRole.PARALLEL, (512,)), 512)
            raw_c_n = f"__uf_raw1b_{st.stage_id}_{op_i}"
            fp_c_n = f"__uf_fp_{st.stage_id}_{op_i}"
            ctx.add_aux_tensor(TensorContract(raw_c_n, (tk_obj.num_elements,), tk_obj.dtype, role="input", alignment_bytes=1))
            ctx.add_aux_tensor(TensorContract(fp_c_n, (tk_obj.num_elements,), f_dt, role="workspace"))
            pre_stages.extend([
                StageNode(
                    stage_id=f"{st.stage_id}__cast_{op_i}",
                    name=f"{st.name} Unfused Operand {op_i} Cast-to-Float",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=(ax_c,),
                    op_counts=StageOpCounts(per_iter_ops={"cvt": 1.0}),
                    accesses=[
                        TensorAccessSpec(raw_c_n, "read", (ax_c,), bytes_per_point=1.0),
                        TensorAccessSpec(fp_c_n, "write", (ax_c,), bytes_per_point=f_dt.bytes_exact),
                    ],
                ),
                StageNode(
                    stage_id=f"{st.stage_id}__scale_{op_i}",
                    name=f"{st.name} Unfused Operand {op_i} Dequant Scale",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=(ax_c,),
                    op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
                    accesses=[
                        TensorAccessSpec(fp_c_n, "read", (ax_c,), bytes_per_point=f_dt.bytes_exact),
                        TensorAccessSpec(fp_c_n, "write", (ax_c,), bytes_per_point=f_dt.bytes_exact),
                    ],
                ),
            ])
            if op_i == 1 and q_t.dtype == DType.INT8:
                pre_stages.append(
                    StageNode(
                        stage_id=f"{st.stage_id}__center_kv0",
                        name=f"{st.name} Unfused Key Mean-Center",
                        kind=StageKind.SIMT_LOOP,
                        active_axes=(ax_c,),
                        op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 2.0}),
                        accesses=[
                            TensorAccessSpec(fp_c_n, "read", (ax_c,), bytes_per_point=f_dt.bytes_exact * 2.0),
                            TensorAccessSpec(fp_c_n, "write", (ax_c,), bytes_per_point=f_dt.bytes_exact),
                        ],
                    )
                )

    aux_4d_tails = [
        ctx.tmap[a.tensor_name]
        for a in st.accesses
        if "read" in a.access_mode
        and a.tensor_name in ctx.tmap
        and len(ctx.tmap[a.tensor_name].shape) == 4
        and ctx.tmap[a.tensor_name].dtype.is_floating
        and d_ax.name not in a.indexed_axes
    ]
    if len(aux_4d_tails) >= 2:
        for cp_i, base_t in enumerate((q_t, k_t, v_t)):
            ax_p = f"__uf_{st.stage_id}_catpad_{cp_i}"
            ext_p = int(base_t.num_elements * 1.5)
            ctx.add_axis(AxisSpec(ax_p, ext_p, AxisRole.PARALLEL, (512,)), 512)
            cat_t_n = f"__uf_cat_{st.stage_id}_{cp_i}"
            ctx.add_aux_tensor(TensorContract(cat_t_n, (ext_p,), f_dt, role="workspace", alignment_bytes=2))
            pre_stages.append(
                StageNode(
                    stage_id=f"{st.stage_id}__catpad_{cp_i}",
                    name=f"{st.name} Unfused Head Tail Cat/Pad {cp_i}",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=(ax_p,),
                    op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 2.0}),
                    accesses=[
                        TensorAccessSpec(cat_t_n, "read", (ax_p,), bytes_per_point=f_dt.bytes_exact * 0.67),
                        TensorAccessSpec(cat_t_n, "write", (ax_p,), bytes_per_point=f_dt.bytes_exact),
                    ],
                )
            )

    rep_g = max(1, int(q_t.shape[2]) // max(1, int(k_t.shape[2])))
    if rep_g > 1:
        exp_kv_elems = k_t.num_elements * rep_g
        ax_rep = f"__uf_{st.stage_id}_kv_rep"
        ctx.add_axis(AxisSpec(ax_rep, exp_kv_elems, AxisRole.PARALLEL, (512,)), 512)
        rep_src_n, rep_dst_n = f"__uf_rep_src_{st.stage_id}", f"__uf_rep_dst_{st.stage_id}"
        rep_align_b = math.gcd(16, max(1, int(round(int(k_t.shape[-1]) * f_dt.bytes_exact))))
        ctx.add_aux_tensor(TensorContract(rep_src_n, (k_t.num_elements,), f_dt, role="workspace", alignment_bytes=rep_align_b))
        ctx.add_aux_tensor(TensorContract(rep_dst_n, (exp_kv_elems,), f_dt, role="workspace", alignment_bytes=rep_align_b))
        for tag_sfx in ("repeat_K", "repeat_V"):
            pre_stages.append(
                StageNode(
                    stage_id=f"{st.stage_id}__{tag_sfx}",
                    name=f"{st.name} Unfused GQA {tag_sfx}({rep_g})",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=(ax_rep,),
                    op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 4.0}),
                    accesses=[
                        TensorAccessSpec(rep_src_n, "read", (ax_rep,), bytes_per_point=f_dt.bytes_exact / float(rep_g)),
                        TensorAccessSpec(rep_dst_n, "write", (ax_rep,), bytes_per_point=f_dt.bytes_exact),
                    ],
                )
            )
        bg_name = par_axes[0].name
        if len(par_axes) >= 3 and bg_name in ctx.axis_map and m_ax.name in ctx.axis_map and ctx.axis_map[m_ax.name].extent >= rep_g:
            bg_old, mq_old = ctx.axis_map[bg_name], ctx.axis_map[m_ax.name]
            ctx.axis_map[bg_name] = replace(bg_old, extent=bg_old.extent * rep_g)
            new_mq_ext = max(1, mq_old.extent // rep_g)
            mq_cap_gqa = 32 if (f_dt == DType.FP32 or d_ax.extent > 128) else 64
            mq_t_gqa = 1 if new_mq_ext <= 1 else max(16, min(mq_cap_gqa, new_mq_ext))
            ctx.axis_map[m_ax.name] = replace(mq_old, extent=new_mq_ext, tile_candidates=(mq_t_gqa,))
            ctx.axes = [ctx.axis_map[ax.name] for ax in ctx.axes]
            ctx.tile_overrides[m_ax.name] = mq_t_gqa if new_mq_ext <= 1 else max(
                16, min(ctx.tile_overrides.get(m_ax.name, mq_cap_gqa), mq_t_gqa)
            )
            ctx.add_aux_tensor(replace(k_t, shape=(k_t.shape[0] * rep_g,) + k_t.shape[1:], dtype=f_dt))
            ctx.add_aux_tensor(replace(v_t, shape=(v_t.shape[0] * rep_g,) + v_t.shape[1:], dtype=f_dt))
    elif k_t.dtype != f_dt or v_t.dtype != f_dt:
        ctx.add_aux_tensor(replace(k_t, dtype=f_dt))
        ctx.add_aux_tensor(replace(v_t, dtype=f_dt))

    return pre_stages


def _build_materialized_pointwise_attn(
    ctx: UnfusedBuildContext,
    st: StageNode,
    par_axes: List[AxisSpec],
    par_names: Tuple[str, ...],
    m_ax: AxisSpec,
    d_ax: AxisSpec,
    skv_ax: AxisSpec,
    q_t: TensorContract,
    k_t: TensorContract,
    v_t: TensorContract,
    o_acc: TensorAccessSpec,
    score_bias_acc: TensorAccessSpec,
    f_dt: DType,
) -> List[StageNode]:
    """展开无在线重缩放的逐点激活注意力阶段为 QK Matmul + 偏置激活 + PV Matmul。"""
    skv_par_n, d_red_n = f"__uf_{st.stage_id}_skv_par", f"__uf_{st.stage_id}_d_red"
    d_ext = d_ax.extent
    skv_t_uf = 32 if f_dt == DType.FP32 else 64
    d_t_uf = min(d_ext, 32)
    ctx.add_axis(AxisSpec(skv_par_n, skv_ax.extent, AxisRole.PARALLEL, (skv_t_uf,)), skv_t_uf)
    ctx.add_axis(AxisSpec(d_red_n, d_ext, AxisRole.REDUCTION, (d_t_uf,)), d_t_uf)
    ctx.ensure_axis_tile(skv_ax.name, min(skv_ax.extent, 32))
    ctx.ensure_axis_tile(d_ax.name, min(d_ext, 64 if f_dt == DType.FP32 else 128))
    if f_dt == DType.FP32:
        ctx.ensure_axis_tile(m_ax.name, min(ctx.axis_map[m_ax.name].extent, 32))
    lead_pars = tuple(ax.name for ax in par_axes[:-1])
    s_elems = math.prod((ctx.axis_map[a].extent for a in lead_pars), start=1) * skv_ax.extent
    s_buf_n = f"__uf_scores_{st.stage_id}"
    ctx.add_aux_tensor(TensorContract(s_buf_n, (s_elems,), f_dt, role="workspace"))
    kv_lead = (lead_pars[0],) if len(lead_pars) >= 2 else ()

    return [
        StageNode(
            stage_id=f"{st.stage_id}__qk_mm",
            name=f"{st.name} Unfused QK Matmul",
            kind=StageKind.MMA_LOOP,
            active_axes=lead_pars + (skv_par_n, d_red_n),
            op_counts=StageOpCounts(per_iter_ops={"mma_auto": 2.0}),
            accesses=[
                TensorAccessSpec(q_t.name, "read", lead_pars + (d_red_n,), can_stage_in_smem=True),
                TensorAccessSpec(k_t.name, "read", kv_lead + (skv_par_n, d_red_n), can_stage_in_smem=True),
                TensorAccessSpec(s_buf_n, "write", lead_pars + (skv_par_n,)),
            ],
        ),
        StageNode(
            stage_id=f"{st.stage_id}__scale_bias",
            name=f"{st.name} Unfused Score Scale + Bias Add",
            kind=StageKind.SIMT_LOOP,
            active_axes=lead_pars + (skv_par_n,),
            op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 2.0}),
            accesses=[
                TensorAccessSpec(s_buf_n, "read", lead_pars + (skv_par_n,), bytes_per_point=f_dt.bytes_exact),
                TensorAccessSpec(score_bias_acc.tensor_name, "read", lead_pars + (skv_par_n,)),
                TensorAccessSpec(s_buf_n, "write", lead_pars + (skv_par_n,), bytes_per_point=f_dt.bytes_exact),
            ],
        ),
        StageNode(
            stage_id=f"{st.stage_id}__pointwise_act",
            name=f"{st.name} Unfused Pointwise Activation",
            kind=StageKind.SIMT_LOOP,
            active_axes=lead_pars + (skv_par_n,),
            op_counts=StageOpCounts(per_iter_ops={"sfu_exp2": 1.0, "sfu_rcp": 1.0, "vfma_f32": 1.0}),
            accesses=[
                TensorAccessSpec(s_buf_n, "read", lead_pars + (skv_par_n,), bytes_per_point=f_dt.bytes_exact),
                TensorAccessSpec(s_buf_n, "write", lead_pars + (skv_par_n,), bytes_per_point=f_dt.bytes_exact),
            ],
        ),
        StageNode(
            stage_id=f"{st.stage_id}__pv_mm",
            name=f"{st.name} Unfused PV Matmul",
            kind=StageKind.MMA_LOOP,
            active_axes=par_names + (skv_ax.name,),
            op_counts=StageOpCounts(per_iter_ops={"mma_auto": 2.0}),
            accesses=[
                TensorAccessSpec(s_buf_n, "read", lead_pars + (skv_ax.name,), can_stage_in_smem=True),
                TensorAccessSpec(v_t.name, "read", kv_lead + (skv_ax.name, d_ax.name), can_stage_in_smem=True),
                TensorAccessSpec(o_acc.tensor_name, "write", par_names),
            ],
        ),
        StageNode(
            stage_id=f"{st.stage_id}__out_scale",
            name=f"{st.name} Unfused Output Length Normalize",
            kind=StageKind.SIMT_LOOP,
            active_axes=par_names,
            op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
            accesses=[
                TensorAccessSpec(o_acc.tensor_name, "read", par_names),
                TensorAccessSpec(o_acc.tensor_name, "write", par_names),
            ],
        ),
    ]


def try_expand_attention_mma_stage(
    ctx: UnfusedBuildContext,
    st: StageNode,
    par_axes: List[AxisSpec],
    red_axes: List[AxisSpec],
) -> Optional[List[StageNode]]:
    """通过双矩阵乘收缩拓扑检测注意力阶段，还原前置变换与 SDPA 或逐点物化注意力序列。"""
    mma_ops = sum(v for k, v in st.op_counts.per_iter_ops.items() if k.startswith("mma"))
    if st.kind != StageKind.MMA_LOOP or mma_ops < 3.5 or len(par_axes) < 2 or not red_axes:
        return None

    m_ax, d_ax = par_axes[-2], par_axes[-1]
    skv_ax = red_axes[0]
    par_names = tuple(ax.name for ax in par_axes)

    q_acc = next(
        (
            a for a in st.accesses
            if "read" in a.access_mode
            and a.tensor_name in ctx.tmap
            and len(ctx.tmap[a.tensor_name].shape) == 4
            and m_ax.name in a.indexed_axes
            and d_ax.name in a.indexed_axes
        ),
        None,
    )
    o_acc = next(
        (
            a for a in st.accesses
            if "write" in a.access_mode
            and a.tensor_name in ctx.tmap
            and len(ctx.tmap[a.tensor_name].shape) == 4
            and m_ax.name in a.indexed_axes
            and d_ax.name in a.indexed_axes
        ),
        None,
    )
    if q_acc is None or o_acc is None:
        return None

    kv_accs = [
        a for a in st.accesses
        if "read" in a.access_mode
        and a.tensor_name in ctx.tmap
        and len(ctx.tmap[a.tensor_name].shape) == 4
        and skv_ax.name in a.indexed_axes
        and d_ax.name in a.indexed_axes
    ]
    if len(kv_accs) >= 2:
        kv_tensors = [ctx.tmap[kv_accs[0].tensor_name], ctx.tmap[kv_accs[1].tensor_name]]
    else:
        has_kv_edge = any(
            e.dst_stage_id == st.stage_id and skv_ax.name in e.indexed_axes and d_ax.name in e.indexed_axes
            for e in ctx.edges
        )
        cand_kv = [
            t for t in ctx.tensors
            if t.role == "input" and t.name != q_acc.tensor_name and len(t.shape) == 4 and int(t.shape[-1]) == d_ax.extent
        ]
        if not has_kv_edge or len(cand_kv) < 2:
            return None
        kv_tensors = cand_kv[:2]

    q_t, k_t, v_t = ctx.tmap[q_acc.tensor_name], kv_tensors[0], kv_tensors[1]
    f_dt = DType.FP16 if q_t.dtype in {DType.FP16, DType.INT8} else (
        DType.FP32 if q_t.dtype == DType.FP32 else DType.BF16
    )
    ctx.mul_dt_override = DType.TF32 if f_dt == DType.FP32 else f_dt
    pre_stages = _build_attention_pre_stages(ctx, st, par_axes, m_ax, d_ax, q_t, k_t, v_t, f_dt)

    score_bias_acc = next(
        (
            a for a in st.accesses
            if "read" in a.access_mode
            and m_ax.name in a.indexed_axes
            and skv_ax.name in a.indexed_axes
            and d_ax.name not in a.indexed_axes
        ),
        None,
    )
    if st.op_counts.tile_rescaling_unit is None and score_bias_acc is not None:
        seq_att = pre_stages + _build_materialized_pointwise_attn(
            ctx, st, par_axes, par_names, m_ax, d_ax, skv_ax, q_t, k_t, v_t, o_acc, score_bias_acc, f_dt
        )
        ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, seq_att[0].stage_id, seq_att[-1].stage_id)
        return seq_att

    qkv_names = {q_t.name, k_t.name, v_t.name}
    cleaned_accesses = [
        replace(a, bytes_per_point=f_dt.bytes_exact)
        if (a.tensor_name in qkv_names and a.bytes_per_point is not None and a.bytes_per_point < f_dt.bytes_exact)
        else a
        for a in st.accesses
        if not (
            "read" in a.access_mode
            and a.tensor_name in ctx.tmap
            and ctx.tmap[a.tensor_name].dtype in {DType.INT32, DType.UINT32, DType.INT64, DType.UINT64}
            and d_ax.name not in a.indexed_axes
        )
    ]
    sdpa_ops = {
        k: (min(v, 1.0 / max(1, d_ax.extent)) if (k == "cvt" and q_t.dtype == DType.INT8) else v)
        for k, v in st.op_counts.per_iter_ops.items()
        if k.startswith("mma") or k in {"sfu_exp2", "valu_f32", "cvt"}
    }
    st_sdpa = replace(st, op_counts=replace(st.op_counts, per_iter_ops=sdpa_ops), accesses=cleaned_accesses)
    ctx.edges = [e for e in ctx.edges if not (e.src_stage_id == st.stage_id and e.dst_stage_id == st.stage_id)]
    if pre_stages:
        seq_all = pre_stages + [st_sdpa]
        ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, seq_all[0].stage_id, seq_all[-1].stage_id)
        return seq_all
    return [st_sdpa]
