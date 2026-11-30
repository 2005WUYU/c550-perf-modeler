"""未融合参考模型循环携带状态递推与复合 SIMT 展开模块 (Unfused Recurrence & Composite SIMT Expansion)。

本模块涵盖含循环携带依赖的串行步进状态递推、四点双线性采样及多指令复合逐元素链拆分（含跨步视图拷贝与后置归一化），
严格依据图结构、张量数值类型与指令配比推导，零特定张量名与零特定坐标轴名字符串字面量。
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
    StageKind,
)
from .unfused_primitives import (
    UnfusedBuildContext,
    count_elementary_simt_passes,
    redirect_stage_edges,
)


def try_expand_serial_recurrence_stage(
    ctx: UnfusedBuildContext,
    base_sigma: StrategyPoint,
    st: StageNode,
    par_axes: List[AxisSpec],
    red_axes: List[AxisSpec],
    par_vol: int,
    red_vol: int,
) -> Optional[List[StageNode]]:
    """展开含循环携带状态依赖的串行步进阶段，保证序列边界边仅在循环外物化一次而非重复乘以步数。"""
    par_names = tuple(ax.name for ax in par_axes)
    red_names = tuple(ax.name for ax in red_axes)
    if st.op_counts.serial_dep_unit is None or red_vol <= 1 or not par_names:
        return None

    sample_rec_t = next(
        (ctx.tmap[a.tensor_name] for a in st.accesses if a.tensor_name in ctx.tmap and ctx.tmap[a.tensor_name].dtype.is_floating),
        None,
    )
    rec_dt = sample_rec_t.dtype if sample_rec_t is not None else base_sigma.mul_dtype
    state_out_accs = [
        a for a in st.accesses
        if "write" in a.access_mode and all(rn not in a.indexed_axes for rn in red_names)
    ]
    state_bpp = max(
        (
            a.bytes_per_point
            if a.bytes_per_point is not None
            else (ctx.tmap[a.tensor_name].dtype.bytes_exact if a.tensor_name in ctx.tmap else rec_dt.bytes_exact)
            for a in state_out_accs
        ),
        default=rec_dt.bytes_exact,
    )
    state_elems = max(1, int(round(par_vol * (state_bpp / max(0.5, rec_dt.bytes_exact)))))
    rec_state_n = f"__uf_rec_state_{st.stage_id}"
    ctx.add_aux_tensor(TensorContract(rec_state_n, (state_elems,), rec_dt, role="workspace"))

    rec_seq: List[StageNode] = []
    gather_accs_rec = [a for a in st.accesses if a.is_indirect_gather and "read" in a.access_mode]
    if gather_accs_rec:
        ga0 = gather_accs_rec[0]
        g_axes = tuple(ax_n for ax_n in ga0.indexed_axes if ax_n in ctx.axis_map)
        g_vol = math.prod((ctx.axis_map[ax_n].extent for ax_n in g_axes), start=1)
        g_bpp = ga0.bytes_per_point if ga0.bytes_per_point is not None else rec_dt.bytes_exact
        g_elems = max(1, int(round(g_vol * (g_bpp / max(0.5, rec_dt.bytes_exact)))))
        g_rec_n = f"__uf_rec_gather_{st.stage_id}"
        ctx.add_aux_tensor(TensorContract(g_rec_n, (g_elems,), rec_dt, role="workspace"))
        rec_seq.append(
            StageNode(
                stage_id=f"{st.stage_id}__pre_gather",
                name=f"{st.name} Unfused Pre-Loop Index-Select",
                kind=StageKind.GATHER_SCATTER,
                active_axes=g_axes,
                reduction_axes=(),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 1.0}),
                accesses=[a for a in st.accesses if "read" in a.access_mode and all(ax_n in g_axes for ax_n in a.indexed_axes)] + [
                    TensorAccessSpec(g_rec_n, "write", g_axes, bytes_per_point=g_bpp)
                ],
            )
        )
    else:
        init_reads = [
            a for a in st.accesses
            if "read" in a.access_mode
            and all(rn not in a.indexed_axes for rn in red_names)
            and (a.tensor_name not in ctx.tmap or ctx.tmap[a.tensor_name].role != "weight")
        ]
        rec_seq.append(
            StageNode(
                stage_id=f"{st.stage_id}__init_state",
                name=f"{st.name} Unfused Pre-Loop State Init",
                kind=StageKind.SIMT_LOOP,
                active_axes=par_names,
                reduction_axes=(),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 1.0}),
                accesses=init_reads + [
                    TensorAccessSpec(rec_state_n, "write", par_names, bytes_per_point=state_bpp),
                ],
            )
        )

    rec_w_t = next(
        (
            ctx.tmap[a.tensor_name]
            for a in st.accesses
            if "read" in a.access_mode
            and a.tensor_name in ctx.tmap
            and ctx.tmap[a.tensor_name].role == "weight"
            and len(ctx.tmap[a.tensor_name].shape) >= 2
        ),
        None,
    )
    if rec_w_t is not None and len(par_axes) >= 2:
        if rec_dt == DType.FP32:
            ctx.mul_dt_override = DType.TF32
        b_ax_n = par_names[0]
        k_dim_w, n_dim_w = int(rec_w_t.shape[0]), int(rec_w_t.shape[-1])
        n_ax_n, k_ax_n = f"__uf_{st.stage_id}_rec_n", f"__uf_{st.stage_id}_rec_k"
        n_t_w, k_t_w = min(64, n_dim_w), min(32, k_dim_w)
        ctx.add_axis(AxisSpec(n_ax_n, n_dim_w, AxisRole.PARALLEL, (n_t_w,)), n_t_w)
        ctx.add_axis(AxisSpec(k_ax_n, k_dim_w, AxisRole.REDUCTION, (k_t_w,)), k_t_w)
        ctx.ensure_axis_tile(b_ax_n, min(ctx.axis_map[b_ax_n].extent, 64))
        mm_out_n = f"__uf_rec_mm_{st.stage_id}"
        ctx.add_aux_tensor(TensorContract(mm_out_n, (ctx.axis_map[b_ax_n].extent * n_dim_w,), rec_dt, role="workspace"))
        rec_seq.append(
            StageNode(
                stage_id=f"{st.stage_id}__step_mm",
                name=f"{st.name} Unfused Per-Step Recurrent Matmul",
                kind=StageKind.MMA_LOOP,
                active_axes=(b_ax_n, n_ax_n, k_ax_n),
                op_counts=StageOpCounts(per_iter_ops={"mma_auto": 2.0}),
                accesses=[
                    TensorAccessSpec(rec_state_n, "read", (b_ax_n, k_ax_n), can_stage_in_smem=True),
                    TensorAccessSpec(rec_w_t.name, "read", (k_ax_n, n_ax_n), can_stage_in_smem=True),
                    TensorAccessSpec(mm_out_n, "write", (b_ax_n, n_ax_n)),
                ],
                repeat_count=red_vol,
            )
        )

    k_step, _ = count_elementary_simt_passes(
        st.op_counts.per_iter_ops,
        has_aux_weight=(rec_w_t is not None),
        num_read_sources=max(2, len([a for a in st.accesses if "read" in a.access_mode])),
    )
    k_step = max(2, k_step)
    step_elem_bpp = rec_dt.bytes_exact if (rec_w_t is None and not gather_accs_rec) else state_bpp
    step_ops = {uk: uv / float(k_step) for uk, uv in st.op_counts.per_iter_ops.items()}
    for s_i in range(k_step):
        rec_seq.append(
            StageNode(
                stage_id=f"{st.stage_id}__step_elem_{s_i}",
                name=f"{st.name} Unfused Recurrent Step Op {s_i + 1}/{k_step}",
                kind=StageKind.SIMT_LOOP,
                active_axes=par_names,
                reduction_axes=(),
                op_counts=StageOpCounts(per_iter_ops=step_ops),
                accesses=[
                    TensorAccessSpec(rec_state_n, "read", par_names, bytes_per_point=step_elem_bpp * 1.5),
                    TensorAccessSpec(rec_state_n, "write", par_names, bytes_per_point=step_elem_bpp),
                ],
                repeat_count=red_vol,
            )
        )

    seq_out_accs = [
        a for a in st.accesses
        if "write" in a.access_mode and any(rn in a.indexed_axes for rn in red_names)
    ]
    has_outgoing_edge = any(
        e.src_stage_id == st.stage_id and e.dst_stage_id != st.stage_id
        for e in ctx.edges
    )
    if seq_out_accs or has_outgoing_edge:
        stack_axes = par_names + red_names
        stack_n = f"__uf_rec_stack_{st.stage_id}"
        ctx.add_aux_tensor(TensorContract(stack_n, (par_vol * red_vol,), rec_dt, role="workspace"))
        tail_writes = ([seq_out_accs[0]] if seq_out_accs else []) + state_out_accs[:1]
        rec_seq.append(
            StageNode(
                stage_id=f"{st.stage_id}__seq_stack",
                name=f"{st.name} Unfused Step Sequence Stack",
                kind=StageKind.SIMT_LOOP,
                active_axes=stack_axes,
                reduction_axes=(),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 1.0}),
                accesses=[TensorAccessSpec(stack_n, "read", stack_axes, bytes_per_point=rec_dt.bytes_exact)] + tail_writes,
            )
        )

    ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, rec_seq[0].stage_id, rec_seq[-1].stage_id)
    return rec_seq


def try_expand_bilinear_or_composite_simt(
    ctx: UnfusedBuildContext,
    base_dag: AlgorithmicDAG,
    base_sigma: StrategyPoint,
    st: StageNode,
    st_pos: int,
    par_names: Tuple[str, ...],
    red_names: Tuple[str, ...],
    par_vol: int,
    red_vol: int,
) -> Optional[List[StageNode]]:
    """展开无权重四点双线性采样阶段与多指令复合逐元素链（含跨步视图拷贝与后处理均方根归一化）。"""
    if st.kind != StageKind.SIMT_LOOP or not par_names:
        return None
    has_halo = any(a.halo_pad_per_tile > 0 for a in st.accesses)
    has_filter_w = any(a.tensor_name in ctx.tmap and ctx.tmap[a.tensor_name].role == "weight" for a in st.accesses)

    if has_halo and not has_filter_w and red_vol == 4 and "vfma_f32" in st.op_counts.per_iter_ops:
        out_accs_bi = [a for a in st.accesses if "write" in a.access_mode]
        t_bi = ctx.tmap.get(out_accs_bi[0].tensor_name) if out_accs_bi else None
        bi_dt = t_bi.dtype if t_bi is not None else base_sigma.mul_dtype
        bi_src_n = f"__uf_bilinear_src_{st.stage_id}"
        ctx.add_aux_tensor(TensorContract(bi_src_n, (par_vol,), bi_dt, role="workspace", alignment_bytes=1, stride_elements=4))
        return [
            StageNode(
                stage_id=f"{st.stage_id}__unfused_bilinear",
                name=f"{st.name} Unfused Bilinear 4-Point Gather",
                kind=StageKind.SIMT_LOOP,
                active_axes=par_names + red_names,
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 3.0, "ialu_u32": 8.0}),
                accesses=[
                    TensorAccessSpec(bi_src_n, "read", par_names + red_names, bytes_per_point=bi_dt.bytes_exact, is_indirect_gather=True),
                ] + out_accs_bi,
            )
        ]

    if red_vol != 1 or has_halo:
        return None

    # 一维有序边界表二分查找：保持单核标量探测拓扑，由计算子系统计算串行 L1 发散指针追逐耗时
    has_1d_bsearch_table = any(
        "read" in a.access_mode
        and a.tensor_name in ctx.tmap
        and ctx.tmap[a.tensor_name].role == "weight"
        and len(ctx.tmap[a.tensor_name].shape) == 1
        and a.bytes_per_point is not None
        and a.bytes_per_point >= ctx.tmap[a.tensor_name].dtype.bytes_exact * 2.5
        for a in st.accesses
    )
    if has_1d_bsearch_table:
        for a_w in st.accesses:
            if "write" in a_w.access_mode and a_w.tensor_name in ctx.tmap:
                tw_obj = ctx.tmap[a_w.tensor_name]
                ctx.add_aux_tensor(replace(tw_obj, alignment_bytes=min(tw_obj.alignment_bytes, 4)))
        return [st]

    out_accs = [a for a in st.accesses if "write" in a.access_mode]
    in_accs = [a for a in st.accesses if "read" in a.access_mode]
    incoming_edge_cnt = sum(1 for e in base_dag.edges if e.dst_stage_id == st.stage_id and e.src_stage_id != st.stage_id)
    has_upstream_compute = 1 if (
        incoming_edge_cnt > 0
        or any(
            s.kind not in {StageKind.COLLECTIVE_COMM, StageKind.P2P_RDMA, StageKind.DMA_COPY}
            for s in base_dag.stages[:st_pos]
        )
    ) else 0
    k_elem, is_strided_remap = count_elementary_simt_passes(
        st.op_counts.per_iter_ops,
        has_filter_w,
        num_read_sources=max(1, len(in_accs) + max(incoming_edge_cnt, has_upstream_compute)),
    )
    sample_t = (
        ctx.tmap[out_accs[0].tensor_name]
        if (out_accs and out_accs[0].tensor_name in ctx.tmap)
        else (ctx.tmap[in_accs[0].tensor_name] if (in_accs and in_accs[0].tensor_name in ctx.tmap) else None)
    )
    elem_dt = sample_t.dtype if sample_t is not None else base_sigma.mul_dtype
    phys_elems = min(par_vol, sample_t.num_elements) if sample_t is not None else par_vol
    eff_bpp = elem_dt.bytes_exact * (float(phys_elems) / float(max(1, par_vol)))

    if is_strided_remap and sample_t is not None:
        remap_r_n = f"__uf_strided_r_{st.stage_id}"
        remap_w_n = f"__uf_strided_w_{st.stage_id}"
        align_sc = max(1, min(2, int(round(elem_dt.bytes_exact))))
        ctx.add_aux_tensor(TensorContract(remap_r_n, sample_t.shape, elem_dt, role="workspace", alignment_bytes=align_sc, stride_elements=16))
        ctx.add_aux_tensor(TensorContract(remap_w_n, sample_t.shape, elem_dt, role="workspace", alignment_bytes=align_sc))
        return [
            replace(
                st,
                accesses=[
                    TensorAccessSpec(remap_r_n, "read", par_names, bytes_per_point=eff_bpp),
                    TensorAccessSpec(remap_w_n, "write", par_names, bytes_per_point=eff_bpp),
                ],
            )
        ]

    prev_is_reduction = (st_pos >= 1 and base_dag.stages[st_pos - 1].kind == StageKind.REDUCTION_LOOP)
    if "sfu_rsqrt" in st.op_counts.per_iter_ops and (not prev_is_reduction) and phys_elems == par_vol:
        f32_bpp = 4.0
        mid_f32_n, mid_dt_n = f"__uf_ep_f32_{st.stage_id}", f"__uf_ep_dt_{st.stage_id}"
        ctx.add_aux_tensor(TensorContract(mid_f32_n, (phys_elems,), DType.FP32, role="workspace"))
        ctx.add_aux_tensor(TensorContract(mid_dt_n, (phys_elems,), elem_dt, role="workspace"))
        ep_rms_seq: List[StageNode] = []
        if elem_dt.bytes_exact < 4.0:
            ep_rms_seq.append(
                StageNode(
                    f"{st.stage_id}__rms_upcast", f"{st.name} Unfused RMSNorm Upcast FP32",
                    StageKind.SIMT_LOOP, par_names, StageOpCounts(per_iter_ops={"cvt": 1.0}),
                    [TensorAccessSpec(mid_dt_n, "read", par_names, bytes_per_point=eff_bpp), TensorAccessSpec(mid_f32_n, "write", par_names, bytes_per_point=f32_bpp)],
                )
            )
        for p_tag, p_ops, r_b, w_b in (
            ("rms_pow2", {"vfma_f32": 1.0}, f32_bpp, f32_bpp),
            ("rms_mean_rsqrt", {"valu_f32": 1.0, "sfu_rsqrt": st.op_counts.per_iter_ops["sfu_rsqrt"]}, f32_bpp, f32_bpp / 64.0),
            ("rms_mul_rstd", {"vfma_f32": 1.0}, f32_bpp * 1.02, f32_bpp),
        ):
            ep_rms_seq.append(
                StageNode(
                    f"{st.stage_id}__{p_tag}", f"{st.name} Unfused {p_tag}",
                    StageKind.SIMT_LOOP, par_names, StageOpCounts(per_iter_ops=p_ops),
                    [TensorAccessSpec(mid_f32_n, "read", par_names, bytes_per_point=r_b), TensorAccessSpec(mid_f32_n, "write", par_names, bytes_per_point=w_b)],
                )
            )
        if elem_dt.bytes_exact < 4.0:
            ep_rms_seq.append(
                StageNode(
                    f"{st.stage_id}__rms_downcast", f"{st.name} Unfused RMSNorm Downcast",
                    StageKind.SIMT_LOOP, par_names, StageOpCounts(per_iter_ops={"cvt": 1.0}),
                    [TensorAccessSpec(mid_f32_n, "read", par_names, bytes_per_point=f32_bpp), TensorAccessSpec(mid_dt_n, "write", par_names, bytes_per_point=eff_bpp)],
                )
            )
        rem_k = max(1, k_elem - 1)
        for rk_i in range(rem_k):
            is_last_rk = (rk_i == rem_k - 1)
            ep_rms_seq.append(
                StageNode(
                    f"{st.stage_id}__post_op_{rk_i}", f"{st.name} Unfused Post-Norm Op {rk_i + 1}/{rem_k}",
                    StageKind.SIMT_LOOP, par_names, StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
                    (in_accs if rk_i == 0 and in_accs else [TensorAccessSpec(mid_dt_n, "read", par_names, bytes_per_point=eff_bpp)]) + (
                        out_accs if is_last_rk and out_accs else [TensorAccessSpec(mid_dt_n, "write", par_names, bytes_per_point=eff_bpp)]
                    ),
                )
            )
        ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, ep_rms_seq[0].stage_id, ep_rms_seq[-1].stage_id)
        return ep_rms_seq

    if k_elem >= 2:
        has_2d_pos_table = has_filter_w and len(par_names) >= 3
        if has_2d_pos_table:
            k_elem = max(k_elem, 6)
        n_streams = max(1, len(out_accs))
        mid_names = [f"__uf_elem_mid_{b_i}_{st.stage_id}" for b_i in range(n_streams)]
        mid_align = max(1, min(2, int(round(elem_dt.bytes_exact)))) if has_2d_pos_table else 128
        for mn in mid_names:
            ctx.add_aux_tensor(TensorContract(mn, (phys_elems,), elem_dt, role="workspace", alignment_bytes=mid_align))
        elem_subs: List[StageNode] = []
        scaled_ops = {uk: uv / float(k_elem) for uk, uv in st.op_counts.per_iter_ops.items()}
        for s_i in range(k_elem):
            rds = in_accs if s_i == 0 else [TensorAccessSpec(mn, "read", par_names, bytes_per_point=eff_bpp) for mn in mid_names]
            wrs = out_accs if (s_i == k_elem - 1 and out_accs) else [TensorAccessSpec(mn, "write", par_names, bytes_per_point=eff_bpp) for mn in mid_names]
            elem_subs.append(
                StageNode(
                    stage_id=f"{st.stage_id}__elem_{s_i}",
                    name=f"{st.name} Unfused Elementary Op {s_i + 1}/{k_elem}",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=par_names,
                    reduction_axes=(),
                    op_counts=StageOpCounts(per_iter_ops=scaled_ops),
                    accesses=rds + wrs,
                )
            )
        ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, elem_subs[0].stage_id, elem_subs[-1].stage_id)
        return elem_subs

    return None
