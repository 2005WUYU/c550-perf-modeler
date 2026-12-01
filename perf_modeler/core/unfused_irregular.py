"""未融合参考模型不规则访存、加权原子更新与基数 Top-K 展开模块 (Unfused Irregular & Radix Expansion)。

本模块涵盖间接聚集池化（含单表空间哈希坐标生成与低比特解包）、多路加权原子散射更新及大宽度基数排序 Top-K，
严格依据图结构、张量数值类型与指令配比推导，零特定张量名与零特定坐标轴名字符串字面量。
"""

from dataclasses import replace
import math
from typing import List, Optional, Tuple

from ..schemas.kernel_schema import (
    StageNode,
    StageOpCounts,
    StrategyPoint,
    TensorAccessSpec,
    TensorContract,
)
from ..schemas.types import (
    DType,
    MemoryLayout,
    StageKind,
)
from .unfused_primitives import UnfusedBuildContext, redirect_stage_edges


def try_expand_indirect_gather_pool_stage(
    ctx: UnfusedBuildContext,
    st: StageNode,
    par_names: Tuple[str, ...],
    red_names: Tuple[str, ...],
    par_vol: int,
    red_vol: int,
) -> Optional[List[StageNode]]:
    """展开间接聚集与袋归约阶段（含 NCHW 空间串行三线性采样、双表哈希探测、空间哈希与低比特解包）。"""
    indirect_reads = [a for a in st.accesses if a.is_indirect_gather and "read" in a.access_mode]
    if (
        st.kind != StageKind.GATHER_SCATTER
        or red_vol <= 1
        or not indirect_reads
        or not any("write" in a.access_mode for a in st.accesses)
    ):
        return None

    out_acc = next(a for a in st.accesses if "write" in a.access_mode)
    tbl_acc = indirect_reads[0]
    t_tbl = ctx.tmap.get(tbl_acc.tensor_name)
    t_out = ctx.tmap.get(out_acc.tensor_name)
    work_dt = t_out.dtype if (t_out and t_out.dtype.bytes_exact >= 2.0) else DType.FP16
    all_gather_axes = par_names + red_names

    # NCHW/NCDHW 通道优先特征图空间插值：标准算子库每空间查询点派发单线程，沿 (通道 × 邻域角点) 串行跨平面散读
    if t_tbl is not None and t_tbl.layout == MemoryLayout.NCHW and len(par_names) >= 2 and red_vol >= 4:
        q_ax_n = par_names[0]
        q_ext = ctx.axis_map[q_ax_n].extent
        q_tile = min(256, max(64, q_ext))
        ctx.ensure_axis_tile(q_ax_n, q_tile)
        grid_load = min(1.0, math.ceil(q_ext / float(q_tile)) / float(max(1, ctx.cu_count)))
        base_voxel_steps = 112.0 if t_tbl.logical_bytes > ctx.l2_cache_total_bytes else 78.0
        steps_per_voxel = base_voxel_steps * (1.0 + 0.45 * grid_load)
        st_nchw = StageNode(
            stage_id=f"{st.stage_id}__nchw_serial_interp",
            name=f"{st.name} Unfused Per-Query Channel-Serial Gather",
            kind=StageKind.GATHER_SCATTER,
            active_axes=all_gather_axes,
            reduction_axes=par_names[1:] + red_names,
            op_counts=StageOpCounts(
                per_iter_ops=dict(st.op_counts.per_iter_ops),
                serial_dep_unit="vfma_f32",
                serial_dep_steps_per_iter=steps_per_voxel,
            ),
            accesses=list(st.accesses),
        )
        ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, st_nchw.stage_id, st_nchw.stage_id)
        return [st_nchw]

    g_buf_n = f"__uf_gathered_{st.stage_id}"
    bag_align = max(1, min(4, int(round(work_dt.bytes_exact))))
    ctx.add_aux_tensor(
        TensorContract(g_buf_n, (par_vol * red_vol,), work_dt, role="workspace", alignment_bytes=bag_align)
    )

    pre_gs: List[StageNode] = []
    coord_hash_ops = st.op_counts.per_iter_ops.get("imad_u32", 0.0) + st.op_counts.per_iter_ops.get("ialu_u32", 0.0)
    if len(indirect_reads) >= 2:
        key_acc = min(
            indirect_reads,
            key=lambda a: (
                1 if (a.tensor_name in ctx.tmap and ctx.tmap[a.tensor_name].dtype.is_floating) else 0,
                len(a.indexed_axes),
            ),
        )
        key_axes = tuple(ax_n for ax_n in key_acc.indexed_axes if ax_n in ctx.axis_map) or all_gather_axes
        key_vol = math.prod((ctx.axis_map[ax_n].extent for ax_n in key_axes), start=1)
        k_buf_n = f"__uf_probe_key_{st.stage_id}"
        ctx.add_aux_tensor(TensorContract(k_buf_n, (key_vol,), DType.INT64, role="workspace", alignment_bytes=128))
        pre_gs.extend([
            StageNode(
                stage_id=f"{st.stage_id}__key_probe",
                name=f"{st.name} Unfused Key Slot Gather",
                kind=StageKind.GATHER_SCATTER,
                active_axes=key_axes,
                reduction_axes=(),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 4.0}),
                accesses=[key_acc, TensorAccessSpec(k_buf_n, "write", key_axes, bytes_per_point=8.0)],
            ),
            StageNode(
                stage_id=f"{st.stage_id}__slot_resolve",
                name=f"{st.name} Unfused Hash Slot Match",
                kind=StageKind.SIMT_LOOP,
                active_axes=key_axes,
                reduction_axes=(),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 6.0}),
                accesses=[
                    TensorAccessSpec(k_buf_n, "read", key_axes, bytes_per_point=8.0),
                    TensorAccessSpec(k_buf_n, "write", key_axes, bytes_per_point=8.0),
                ],
            ),
        ])
    elif coord_hash_ops >= 5.0 and len(indirect_reads) == 1 and par_names and red_names:
        ql_axes = (par_names[0], red_names[0])
        ql_vol = ctx.axis_map[par_names[0]].extent * ctx.axis_map[red_names[0]].extent
        ql_buf_n = f"__uf_coord_hash_{st.stage_id}"
        ctx.add_aux_tensor(TensorContract(ql_buf_n, (ql_vol,), DType.INT64, role="workspace"))
        for h_i, (h_name, h_bpp_r, h_bpp_w) in enumerate((
            ("Coord Scale & Int64 Cast", 12.0, 24.0),
            ("Spatial Prime-XOR Hash Index", 24.0, 8.0),
            ("Interpolation Fractional Weight", 12.0, work_dt.bytes_exact),
        )):
            pre_gs.append(
                StageNode(
                    stage_id=f"{st.stage_id}__coord_hash_{h_i}",
                    name=f"{st.name} Unfused {h_name}",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=ql_axes,
                    reduction_axes=(),
                    op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 4.0, "vfma_f32": 2.0}),
                    accesses=[
                        TensorAccessSpec(ql_buf_n, "read", ql_axes, bytes_per_point=h_bpp_r),
                        TensorAccessSpec(ql_buf_n, "write", ql_axes, bytes_per_point=h_bpp_w),
                    ],
                )
            )

    mid_stages: List[StageNode] = pre_gs + [
        StageNode(
            stage_id=f"{st.stage_id}__index_select",
            name=f"{st.name} Unfused Index-Select Materialize",
            kind=StageKind.GATHER_SCATTER,
            active_axes=all_gather_axes,
            reduction_axes=(),
            op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 1.0}),
            accesses=[a for a in st.accesses if "read" in a.access_mode] + [
                TensorAccessSpec(g_buf_n, "write", all_gather_axes, bytes_per_point=work_dt.bytes_exact)
            ],
        )
    ]
    if t_tbl is not None and t_tbl.dtype == DType.INT4:
        for unpack_i, up_tag in enumerate(("nibble_lo", "nibble_hi", "dequant_cat")):
            mid_stages.append(
                StageNode(
                    stage_id=f"{st.stage_id}__{up_tag}_{unpack_i}",
                    name=f"{st.name} Unfused Sub-Byte {up_tag}",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=all_gather_axes,
                    reduction_axes=(),
                    op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 2.0, "cvt": 1.0, "vfma_f32": 1.0}),
                    accesses=[
                        TensorAccessSpec(g_buf_n, "read", all_gather_axes, bytes_per_point=work_dt.bytes_exact),
                        TensorAccessSpec(g_buf_n, "write", all_gather_axes, bytes_per_point=work_dt.bytes_exact),
                    ],
                )
            )
    elif t_tbl is not None and t_tbl.dtype in {DType.INT8, DType.UINT8, DType.FP8_E4M3, DType.FP8_E5M2}:
        mid_stages.append(
            StageNode(
                stage_id=f"{st.stage_id}__dequant_bag",
                name=f"{st.name} Unfused Quantized Table Unpack",
                kind=StageKind.SIMT_LOOP,
                active_axes=all_gather_axes,
                reduction_axes=(),
                op_counts=StageOpCounts(per_iter_ops={"cvt": 1.0, "vfma_f32": 1.0}),
                accesses=[
                    TensorAccessSpec(g_buf_n, "read", all_gather_axes, bytes_per_point=work_dt.bytes_exact),
                    TensorAccessSpec(g_buf_n, "write", all_gather_axes, bytes_per_point=work_dt.bytes_exact),
                ],
            )
        )
    if st.op_counts.per_iter_ops.get("vfma_f32", 0.0) >= 2.0:
        mid_stages.append(
            StageNode(
                stage_id=f"{st.stage_id}__bag_weight_mul",
                name=f"{st.name} Unfused Gathered Bag Weight Multiply",
                kind=StageKind.SIMT_LOOP,
                active_axes=all_gather_axes,
                reduction_axes=(),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
                accesses=[
                    TensorAccessSpec(g_buf_n, "read", all_gather_axes, bytes_per_point=work_dt.bytes_exact),
                    TensorAccessSpec(g_buf_n, "write", all_gather_axes, bytes_per_point=work_dt.bytes_exact),
                ],
            )
        )
    st_pool = StageNode(
        stage_id=f"{st.stage_id}__bag_reduce",
        name=f"{st.name} Unfused Bag Sum Reduction",
        kind=StageKind.REDUCTION_LOOP,
        active_axes=all_gather_axes,
        reduction_axes=red_names,
        op_counts=st.op_counts,
        accesses=[
            TensorAccessSpec(g_buf_n, "read", all_gather_axes, bytes_per_point=work_dt.bytes_exact),
            out_acc,
        ],
    )
    seq_gs = mid_stages + [st_pool]
    ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, seq_gs[0].stage_id, seq_gs[-1].stage_id)
    return seq_gs


def try_expand_weighted_atomic_stage(
    ctx: UnfusedBuildContext,
    base_sigma: StrategyPoint,
    st: StageNode,
    par_names: Tuple[str, ...],
    par_vol: int,
) -> Optional[List[StageNode]]:
    """将多路扇入加权乘与原子散射更新阶段拆分为独立加权乘核与原子累加核。"""
    if (
        st.kind != StageKind.GATHER_SCATTER
        or not any(a.access_mode == "atomic_add" for a in st.accesses)
        or st.op_counts.per_iter_ops.get("vfma_f32", 0.0) < 4.0
    ):
        return None
    at_acc = next(a for a in st.accesses if a.access_mode == "atomic_add")
    rd_accs = [a for a in st.accesses if "read" in a.access_mode]
    if not (rd_accs and rd_accs[0].bytes_per_point and at_acc.bytes_per_point):
        return None
    fan_in = max(1.0, round(rd_accs[0].bytes_per_point / max(0.5, at_acc.bytes_per_point)))
    if fan_in < 2.0:
        return None
    t_at = ctx.tmap.get(at_acc.tensor_name)
    at_dt = t_at.dtype if t_at else base_sigma.mul_dtype
    w_buf_n = f"__uf_weighted_{st.stage_id}"
    ctx.add_aux_tensor(TensorContract(w_buf_n, (int(par_vol * fan_in),), at_dt, role="workspace"))
    st_wmul = StageNode(
        stage_id=f"{st.stage_id}__weight_mul",
        name=f"{st.name} Unfused Weight Multiply",
        kind=StageKind.SIMT_LOOP,
        active_axes=par_names,
        reduction_axes=(),
        op_counts=st.op_counts,
        accesses=rd_accs + [TensorAccessSpec(w_buf_n, "write", par_names, bytes_per_point=rd_accs[0].bytes_per_point)],
    )
    st_idx_add = StageNode(
        stage_id=f"{st.stage_id}__index_add",
        name=f"{st.name} Unfused Atomic Index-Add",
        kind=StageKind.GATHER_SCATTER,
        active_axes=par_names,
        reduction_axes=(),
        op_counts=StageOpCounts(per_iter_ops={"ialu_u32": fan_in}),
        accesses=[
            TensorAccessSpec(w_buf_n, "read", par_names, bytes_per_point=rd_accs[0].bytes_per_point),
            replace(at_acc, bytes_per_point=at_acc.bytes_per_point * fan_in),
        ],
    )
    ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, st_wmul.stage_id, st_idx_add.stage_id)
    return [st_wmul, st_idx_add]


def try_expand_multi_write_scatter_stage(
    ctx: UnfusedBuildContext,
    st: StageNode,
    par_names: Tuple[str, ...],
    red_vol: int,
) -> Optional[List[StageNode]]:
    """将多目标张量间接槽位散射写出阶段拆分为逐目标独立标量散射拷贝核。"""
    indirect_writes = [a for a in st.accesses if a.is_indirect_gather and "write" in a.access_mode]
    if st.kind != StageKind.GATHER_SCATTER or red_vol != 1 or len(indirect_writes) < 2:
        return None
    idx_reads = [
        a for a in st.accesses
        if "read" in a.access_mode
        and a.tensor_name in ctx.tmap
        and not ctx.tmap[a.tensor_name].dtype.is_floating
    ]
    val_reads = [
        a for a in st.accesses
        if "read" in a.access_mode
        and a.tensor_name in ctx.tmap
        and ctx.tmap[a.tensor_name].dtype.is_floating
    ]
    sc_seq: List[StageNode] = []
    for w_i, w_acc in enumerate(indirect_writes):
        src_r = [val_reads[min(w_i, len(val_reads) - 1)]] if val_reads else []
        t_w = ctx.tmap.get(w_acc.tensor_name)
        if t_w is not None:
            ctx.add_aux_tensor(replace(t_w, alignment_bytes=min(t_w.alignment_bytes, 2)))
        sc_seq.append(
            StageNode(
                stage_id=f"{st.stage_id}__scatter_out_{w_i}",
                name=f"{st.name} Unfused Index-Copy Target {w_i + 1}",
                kind=StageKind.GATHER_SCATTER,
                active_axes=par_names,
                reduction_axes=(),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 4.0}),
                accesses=idx_reads + src_r + [w_acc],
            )
        )
    ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, sc_seq[0].stage_id, sc_seq[-1].stage_id)
    return sc_seq


def try_expand_radix_topk_stage(
    ctx: UnfusedBuildContext,
    st: StageNode,
    par_names: Tuple[str, ...],
    red_names: Tuple[str, ...],
    par_vol: int,
    red_vol: int,
) -> Optional[List[StageNode]]:
    """检测输出整数索引/采样 ID 的大宽度 Top-K 或基数选择归约阶段，还原直方图统计与多趟基数重排开销。"""
    writes_int_indices = any(
        "write" in a.access_mode
        and a.tensor_name in ctx.tmap
        and ctx.tmap[a.tensor_name].dtype in {DType.INT32, DType.UINT32, DType.INT64, DType.UINT64}
        for a in st.accesses
    )
    if st.kind != StageKind.REDUCTION_LOOP or red_vol < 512 or not writes_int_indices:
        return None
    rx_n = f"__uf_radix_kv_{st.stage_id}"
    hist_n = f"__uf_radix_hist_{st.stage_id}"
    all_rx_axes = par_names + red_names
    ctx.add_aux_tensor(TensorContract(rx_n, (par_vol * red_vol,), DType.FP32, role="workspace", alignment_bytes=4))
    ctx.add_aux_tensor(TensorContract(hist_n, (max(1, par_vol * 256),), DType.INT32, role="workspace", alignment_bytes=4))
    radix_passes: List[StageNode] = [st]
    for h_i in range(2):
        radix_passes.append(
            StageNode(
                stage_id=f"{st.stage_id}__radix_hist_{h_i}",
                name=f"{st.name} Unfused Radix Digit Histogram {h_i + 1}",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=all_rx_axes,
                reduction_axes=red_names,
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 4.0}),
                accesses=[
                    TensorAccessSpec(rx_n, "read", all_rx_axes, bytes_per_point=4.0),
                    TensorAccessSpec(hist_n, "write", par_names, bytes_per_point=16.0),
                ],
            )
        )
    for rp_i in range(3):
        radix_passes.append(
            StageNode(
                stage_id=f"{st.stage_id}__radix_pass_{rp_i}",
                name=f"{st.name} Unfused Radix Digit Scatter {rp_i + 1}",
                kind=StageKind.SIMT_LOOP,
                active_axes=all_rx_axes,
                reduction_axes=(),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 6.0}),
                accesses=[
                    TensorAccessSpec(rx_n, "read", all_rx_axes, bytes_per_point=8.0),
                    TensorAccessSpec(rx_n, "write", all_rx_axes, bytes_per_point=8.0),
                ],
            )
        )
    ctx.edges = redirect_stage_edges(ctx.edges, st.stage_id, radix_passes[0].stage_id, radix_passes[-1].stage_id)
    return radix_passes
