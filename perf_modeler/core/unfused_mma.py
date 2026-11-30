"""未融合参考模型通用矩阵乘与双分支前缀合并矩阵乘展开模块 (Unfused General & Multi-Branch MMA Expansion)。

本模块将一般矩阵乘阶段的低比特分组权重在线反量化、非线性/多源后处理，以及共享系统前缀与请求私有后缀分离的三阶段矩阵乘图
还原为标准算子库未融合内核序列，严格依据张量数值类型、维度比、权重角色与指令配比推导，零特定张量名与零特定坐标轴名字面量。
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
    MemoryLayout,
    StageKind,
)
from .unfused_primitives import UnfusedBuildContext, redirect_stage_edges


def try_expand_split_prefix_suffix_attn_dag(
    ctx: UnfusedBuildContext,
    base_dag: AlgorithmicDAG,
) -> Optional[List[StageNode]]:
    """检测共享系统前缀与请求私有后缀分离的三阶段注意力图，还原为拼接 + GQA 展开 + 全序列 SDPA。"""
    if len(base_dag.stages) != 3:
        return None
    s0, s1, s2 = base_dag.stages
    if s0.kind != StageKind.MMA_LOOP or s1.kind != StageKind.MMA_LOOP or s2.kind != StageKind.SIMT_LOOP:
        return None

    r0 = {a.tensor_name for a in s0.accesses if "read" in a.access_mode and a.tensor_name in ctx.tmap}
    r1 = {a.tensor_name for a in s1.accesses if "read" in a.access_mode and a.tensor_name in ctx.tmap}
    shared_4d = [ctx.tmap[n] for n in sorted(r0 & r1) if len(ctx.tmap[n].shape) == 4]
    if len(shared_4d) != 1:
        return None
    q_t = shared_4d[0]
    b_sz, s_q, h_q, d_h = (int(x) for x in q_t.shape)
    if b_sz < 2:
        return None

    pref_4d = [ctx.tmap[n] for n in sorted(r0 - r1) if len(ctx.tmap[n].shape) == 4 and int(ctx.tmap[n].shape[0]) == 1]
    suff_4d = [ctx.tmap[n] for n in sorted(r1 - r0) if len(ctx.tmap[n].shape) == 4 and int(ctx.tmap[n].shape[0]) == b_sz]
    out_4d = [
        ctx.tmap[a.tensor_name]
        for a in s2.accesses
        if "write" in a.access_mode and a.tensor_name in ctx.tmap and len(ctx.tmap[a.tensor_name].shape) == 4
    ]
    if len(pref_4d) < 2 or len(suff_4d) < 2 or len(out_4d) != 1:
        return None

    kp_t, ks_t = pref_4d[0], suff_4d[0]
    o_t = out_4d[0]
    s_pref, h_kv = int(kp_t.shape[1]), int(kp_t.shape[2])
    s_suff = int(ks_t.shape[1])
    s_kv_tot = s_pref + s_suff
    rep_g = max(1, h_q // max(1, h_kv))
    f_dt = DType.FP32 if q_t.dtype == DType.FP32 else (DType.BF16 if q_t.dtype == DType.BF16 else DType.FP16)
    ctx.mul_dt_override = DType.TF32 if f_dt == DType.FP32 else f_dt
    ctx.pipeline_stages_override = 2

    cat_elems = b_sz * h_kv * s_kv_tot * d_h
    exp_elems = b_sz * h_q * s_kv_tot * d_h
    mq_cap_uf = 32 if (f_dt == DType.FP32 or d_h > 128) else 128
    mq_tile_uf = 1 if s_q <= 1 else max(16, min(mq_cap_uf, s_q))
    skv_tile_uf = 16 if (f_dt == DType.FP32 or d_h > 128) else 32

    ax_cat, ax_bg, ax_mq, ax_d, ax_skv = "__uf_kv_cat", "__uf_bg", "__uf_mq", "__uf_d", "__uf_skv"
    ctx.axes = [
        AxisSpec(ax_cat, cat_elems, AxisRole.PARALLEL, (512,)),
        AxisSpec(ax_bg, b_sz * h_q, AxisRole.BATCH, (1,)),
        AxisSpec(ax_mq, max(1, s_q), AxisRole.PARALLEL, (mq_tile_uf,)),
        AxisSpec(ax_d, d_h, AxisRole.PARALLEL, (d_h,)),
        AxisSpec(ax_skv, s_kv_tot, AxisRole.REDUCTION, (skv_tile_uf,)),
    ]
    ctx.axis_map = {ax.name: ax for ax in ctx.axes}
    ctx.tile_overrides = {ax_cat: 512, ax_bg: 1, ax_mq: mq_tile_uf, ax_d: d_h, ax_skv: skv_tile_uf}
    ctx.edges = []

    align_cat = max(1, min(2, int(round(f_dt.bytes_exact))))
    ctx.add_aux_tensor(TensorContract("__uf_cat_src", (cat_elems,), f_dt, role="workspace", alignment_bytes=align_cat))
    ctx.add_aux_tensor(TensorContract("__uf_cat_dst", (cat_elems,), f_dt, role="workspace", alignment_bytes=align_cat))
    ctx.add_aux_tensor(TensorContract("__uf_k_sdpa", (b_sz * h_q, s_kv_tot, d_h), f_dt, role="workspace"))
    ctx.add_aux_tensor(TensorContract("__uf_v_sdpa", (b_sz * h_q, s_kv_tot, d_h), f_dt, role="workspace"))

    radix_stages: List[StageNode] = []
    read_cat_ratio = (float(kp_t.num_elements + ks_t.num_elements) / float(max(1, cat_elems))) * f_dt.bytes_exact
    for br_idx in range(2):
        radix_stages.append(
            StageNode(
                stage_id=f"unfused_prefix_suffix_cat_{br_idx}",
                name=f"Unfused Shared-Prefix Expand + Cat Branch {br_idx + 1}",
                kind=StageKind.SIMT_LOOP,
                active_axes=(ax_cat,),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 4.0}),
                accesses=[
                    TensorAccessSpec("__uf_cat_src", "read", (ax_cat,), bytes_per_point=read_cat_ratio),
                    TensorAccessSpec("__uf_cat_dst", "write", (ax_cat,), bytes_per_point=f_dt.bytes_exact),
                ],
            )
        )
    if rep_g > 1:
        ax_rep = "__uf_kv_rep"
        rep_spec = AxisSpec(ax_rep, exp_elems, AxisRole.PARALLEL, (512,))
        ctx.axes.insert(1, rep_spec)
        ctx.axis_map[ax_rep] = rep_spec
        ctx.tile_overrides[ax_rep] = 512
        ctx.add_aux_tensor(TensorContract("__uf_rep_dst", (exp_elems,), f_dt, role="workspace", alignment_bytes=align_cat))
        for tag_sfx in ("repeat_K", "repeat_V"):
            radix_stages.append(
                StageNode(
                    stage_id=f"unfused_radix_gqa_{tag_sfx}",
                    name=f"Unfused GQA {tag_sfx}({rep_g})",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=(ax_rep,),
                    op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 4.0}),
                    accesses=[
                        TensorAccessSpec("__uf_cat_dst", "read", (ax_rep,), bytes_per_point=f_dt.bytes_exact / float(rep_g)),
                        TensorAccessSpec("__uf_rep_dst", "write", (ax_rep,), bytes_per_point=f_dt.bytes_exact),
                    ],
                )
            )
    radix_stages.append(
        StageNode(
            stage_id="unfused_concat_sdpa",
            name="Unfused Concatenated Full-Sequence SDPA",
            kind=StageKind.MMA_LOOP,
            active_axes=(ax_bg, ax_mq, ax_d, ax_skv),
            op_counts=StageOpCounts(
                per_iter_ops={
                    "mma_auto": 4.0,
                    "sfu_exp2": 1.0 / max(1, d_h),
                    "valu_f32": 4.0 / max(1, d_h),
                    **({"cvt": 1.0 / max(1, d_h)} if f_dt != DType.FP32 else {}),
                },
                tile_rescaling_unit="vfma_f32",
                tile_rescaling_axis=ax_skv,
                tile_rescaling_ops_per_step=2.0,
            ),
            accesses=[
                TensorAccessSpec(q_t.name, "read", (ax_bg, ax_mq, ax_d), can_stage_in_smem=True),
                TensorAccessSpec("__uf_k_sdpa", "read", (ax_bg, ax_skv, ax_d), can_stage_in_smem=True),
                TensorAccessSpec("__uf_v_sdpa", "read", (ax_bg, ax_skv, ax_d), can_stage_in_smem=True),
                TensorAccessSpec(o_t.name, "write", (ax_bg, ax_mq, ax_d)),
            ],
        )
    )
    return radix_stages


def expand_general_mma_stage(
    ctx: UnfusedBuildContext,
    base_sigma: StrategyPoint,
    st: StageNode,
    par_names: Tuple[str, ...],
    par_vol: int,
    red_names: Tuple[str, ...] = (),
    red_vol: int = 1,
) -> List[StageNode]:
    """将一般矩阵乘阶段的低比特分组权重在线反量化、5D NCDHW 重排与非线性/多源后处理拆分为独立前后置内核。"""
    if base_sigma.mul_dtype == DType.FP32:
        ctx.mul_dt_override = DType.TF32
    pre_mma: List[StageNode] = []
    post_mma: List[StageNode] = []

    # 5D 通道优先 (NCDHW) 三维空间卷积：标准框架算子库需执行 NCDHW <-> NDHWC 跨平面重排/im2vol 打包
    ncdhw_in = [
        ctx.tmap[a.tensor_name]
        for a in st.accesses
        if "read" in a.access_mode
        and a.tensor_name in ctx.tmap
        and ctx.tmap[a.tensor_name].role != "weight"
        and len(ctx.tmap[a.tensor_name].shape) == 5
        and ctx.tmap[a.tensor_name].layout == MemoryLayout.NCHW
    ]
    conv3d_w = [
        ctx.tmap[a.tensor_name]
        for a in st.accesses
        if "read" in a.access_mode
        and a.tensor_name in ctx.tmap
        and ctx.tmap[a.tensor_name].role == "weight"
        and len(ctx.tmap[a.tensor_name].shape) == 5
        and math.prod(int(x) for x in ctx.tmap[a.tensor_name].shape[2:]) >= 9
    ]
    if ncdhw_in and conv3d_w and par_names:
        in3d = ncdhw_in[0]
        dt3d = in3d.dtype
        al3d = max(1, min(4, int(round(dt3d.bytes_exact))))
        in3d_ax = f"__uf_{st.stage_id}_ncdhw_in"
        ctx.add_axis(AxisSpec(in3d_ax, in3d.num_elements, AxisRole.PARALLEL, (512,)), 512)
        src3d_n, dst3d_n = f"__uf_ncdhw_r_{st.stage_id}", f"__uf_ndhwc_w_{st.stage_id}"
        ctx.add_aux_tensor(TensorContract(src3d_n, (in3d.num_elements,), dt3d, role="workspace", alignment_bytes=al3d, stride_elements=16))
        ctx.add_aux_tensor(TensorContract(dst3d_n, (in3d.num_elements,), dt3d, role="workspace", alignment_bytes=al3d))
        pre_mma.append(
            StageNode(
                f"{st.stage_id}__ncdhw_to_ndhwc", f"{st.name} Unfused NCDHW-to-NDHWC Pack",
                StageKind.SIMT_LOOP, (in3d_ax,), StageOpCounts(per_iter_ops={"ialu_u32": 6.0}),
                [TensorAccessSpec(src3d_n, "read", (in3d_ax,), bytes_per_point=dt3d.bytes_exact), TensorAccessSpec(dst3d_n, "write", (in3d_ax,), bytes_per_point=dt3d.bytes_exact)],
            )
        )
        out3d_r, out3d_w = f"__uf_ndhwc_out_r_{st.stage_id}", f"__uf_ncdhw_out_w_{st.stage_id}"
        ctx.add_aux_tensor(TensorContract(out3d_r, (par_vol,), dt3d, role="workspace", alignment_bytes=al3d, stride_elements=16))
        ctx.add_aux_tensor(TensorContract(out3d_w, (par_vol,), dt3d, role="workspace", alignment_bytes=al3d))
        post_mma.append(
            StageNode(
                f"{st.stage_id}__ndhwc_to_ncdhw", f"{st.name} Unfused NDHWC-to-NCDHW Unpack",
                StageKind.SIMT_LOOP, par_names, StageOpCounts(per_iter_ops={"ialu_u32": 6.0}),
                [TensorAccessSpec(out3d_r, "read", par_names, bytes_per_point=dt3d.bytes_exact), TensorAccessSpec(out3d_w, "write", par_names, bytes_per_point=dt3d.bytes_exact)],
            )
        )

    lowbit_w = [
        ctx.tmap[a.tensor_name]
        for a in st.accesses
        if "read" in a.access_mode
        and a.tensor_name in ctx.tmap
        and ctx.tmap[a.tensor_name].dtype in {DType.INT4, DType.INT8, DType.UINT8, DType.FP8_E4M3, DType.FP8_E5M2}
    ]
    scale_w = [
        ctx.tmap[a.tensor_name]
        for a in st.accesses
        if "read" in a.access_mode
        and a.tensor_name in ctx.tmap
        and ctx.tmap[a.tensor_name].role == "weight"
        and ctx.tmap[a.tensor_name].dtype.is_floating
        and any(ctx.tmap[a.tensor_name].num_elements < lw.num_elements for lw in lowbit_w)
    ]
    if lowbit_w and scale_w:
        lw0, sc0 = lowbit_w[0], scale_w[0]
        f_w_dt = base_sigma.mul_dtype if base_sigma.mul_dtype.bytes_exact >= 2.0 else DType.FP16
        ctx.mul_dt_override = f_w_dt
        w_ax_n = f"__uf_{st.stage_id}_w_deq"
        ctx.add_axis(AxisSpec(w_ax_n, lw0.num_elements, AxisRole.PARALLEL, (512,)), 512)
        w_raw1b_n = f"__uf_w_raw1b_{st.stage_id}"
        w_rep2b_n = f"__uf_w_rep2b_{st.stage_id}"
        w_buf_n = f"__uf_w_fp_{st.stage_id}"
        ctx.add_aux_tensor(TensorContract(w_raw1b_n, (lw0.num_elements,), DType.INT8, role="workspace", alignment_bytes=1))
        ctx.add_aux_tensor(TensorContract(w_rep2b_n, (lw0.num_elements,), f_w_dt, role="workspace", alignment_bytes=2))
        ctx.add_aux_tensor(TensorContract(w_buf_n, (lw0.num_elements,), f_w_dt, role="workspace"))
        pre_mma.append(
            StageNode(
                stage_id=f"{st.stage_id}__w_cast",
                name=f"{st.name} Unfused Weight Cast-to-Float",
                kind=StageKind.SIMT_LOOP,
                active_axes=(w_ax_n,),
                op_counts=StageOpCounts(per_iter_ops={"cvt": 1.0, "ialu_u32": 4.0 if lw0.dtype == DType.INT4 else 0.0}),
                accesses=[
                    TensorAccessSpec(w_raw1b_n, "read", (w_ax_n,), bytes_per_point=1.0),
                    TensorAccessSpec(w_buf_n, "write", (w_ax_n,), bytes_per_point=f_w_dt.bytes_exact),
                ],
            )
        )
        rep_k_ratio = max(1.0, lw0.num_elements / float(max(1, sc0.num_elements)))
        if rep_k_ratio > 1.5:
            pre_mma.append(
                StageNode(
                    stage_id=f"{st.stage_id}__w_scale_rep",
                    name=f"{st.name} Unfused Group-Scale repeat_interleave",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=(w_ax_n,),
                    op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 4.0}),
                    accesses=[
                        TensorAccessSpec(w_rep2b_n, "read", (w_ax_n,), bytes_per_point=f_w_dt.bytes_exact / rep_k_ratio),
                        TensorAccessSpec(w_rep2b_n, "write", (w_ax_n,), bytes_per_point=f_w_dt.bytes_exact),
                    ],
                )
            )
        pre_mma.append(
            StageNode(
                stage_id=f"{st.stage_id}__w_scale_mul",
                name=f"{st.name} Unfused Weight Scale Multiply",
                kind=StageKind.SIMT_LOOP,
                active_axes=(w_ax_n,),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
                accesses=[
                    TensorAccessSpec(w_buf_n, "read", (w_ax_n,), bytes_per_point=f_w_dt.bytes_exact * 2.0),
                    TensorAccessSpec(w_buf_n, "write", (w_ax_n,), bytes_per_point=f_w_dt.bytes_exact),
                ],
            )
        )
        ctx.edges = [e for e in ctx.edges if not (e.src_stage_id == st.stage_id and e.dst_stage_id == st.stage_id)]

    raw_epi_ops = {k: v for k, v in st.op_counts.per_iter_ops.items() if not k.startswith("mma") and k != "cvt"}
    out_epi_ops = {k: v * float(max(1, red_vol)) for k, v in raw_epi_ops.items()}
    red_set = set(red_names)
    lowbit_names = {t.name for t in lowbit_w + scale_w}
    epi_ext_reads = [
        a for a in st.accesses
        if "read" in a.access_mode
        and red_set
        and all(rn not in a.indexed_axes for rn in red_set)
        and a.tensor_name not in lowbit_names
    ]
    full_epi_reads = [a for a in epi_ext_reads if len(a.indexed_axes) >= 2]
    has_nonlinear_epi = any(k.startswith("sfu") and v >= 0.5 for k, v in out_epi_ops.items())
    has_multi_epi_inputs = bool(full_epi_reads) or (len(epi_ext_reads) >= 2 and sum(out_epi_ops.values()) >= 1.5)
    if (has_nonlinear_epi or has_multi_epi_inputs) and par_names:
        out_accs = [a for a in st.accesses if "write" in a.access_mode]
        out_dt = ctx.tmap[out_accs[0].tensor_name].dtype if (out_accs and out_accs[0].tensor_name in ctx.tmap) else base_sigma.mul_dtype
        epi_buf_n = f"__uf_mma_out_{st.stage_id}"
        ctx.add_aux_tensor(TensorContract(epi_buf_n, (par_vol,), out_dt, role="workspace"))
        n_epi_kernels = min(
            4,
            max(1, len(full_epi_reads) + (1 if has_nonlinear_epi else 0) + (1 if len(epi_ext_reads) > len(full_epi_reads) and full_epi_reads else 0)),
        )
        epi_chain: List[StageNode] = []
        for ep_i in range(n_epi_kernels):
            ext_r = [epi_ext_reads[ep_i]] if ep_i < len(epi_ext_reads) else []
            ep_writes = out_accs if (ep_i == n_epi_kernels - 1 and out_accs and not post_mma) else [TensorAccessSpec(epi_buf_n, "write", par_names)]
            epi_chain.append(
                StageNode(
                    stage_id=f"{st.stage_id}__epi_{ep_i}",
                    name=f"{st.name} Unfused Epilogue Step {ep_i + 1}",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=par_names,
                    op_counts=StageOpCounts(per_iter_ops={k: v / float(n_epi_kernels) for k, v in out_epi_ops.items()}),
                    accesses=[TensorAccessSpec(epi_buf_n, "read", par_names)] + ext_r + ep_writes,
                )
            )
        post_mma = epi_chain + post_mma
        mma_only_ops = {k: v for k, v in st.op_counts.per_iter_ops.items() if k.startswith("mma") or k == "cvt"}
        epi_ext_set = {id(a) for a in epi_ext_reads}
        mma_accs = [a for a in st.accesses if "write" not in a.access_mode and id(a) not in epi_ext_set] + [
            TensorAccessSpec(epi_buf_n, "write", par_names)
        ]
        st_core = replace(st, op_counts=replace(st.op_counts, per_iter_ops=mma_only_ops), accesses=mma_accs)
    else:
        st_core = st

    seq_mma = pre_mma + [st_core] + post_mma
    if len(seq_mma) > 1:
        ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, seq_mma[0].stage_id, seq_mma[-1].stage_id)
    return seq_mma
