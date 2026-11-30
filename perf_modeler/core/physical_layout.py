"""多维物理步幅联合遍历兼容性与核内重排判定模块 (Joint Physical Layout & Relayout Analyzer)。

核心物理规律（对应 C550 布局对照微探针实测）：
1. 对无跨元素邻域窗口且无间接聚集的逐元素阶段 (SIMT_LOOP)，是否触发跨步重排由输入与输出的物理连续轴联合决定：
   - 当全部非标量操作数均为物理无间隙稠密存储，且可沿同一物理步幅为 1 的轴同序遍历（输出保留输入的置换物理布局）时，
     内核沿该共享物理连续轴做向量化合并访存，有效读写步幅均为 1；
   - 当输入与输出的物理连续轴顺序冲突（如转置稠密输入强制写出为行连续布局）时，内核被迫退化为标量访存并承受跨步重排开销：
     若相邻物理缓存行元素的重用跨度落入 8 MiB L2 容量内，L2 吸收跨行空间重用而仅暴露 L1/LSU 扇区分裂折损；
     若重用跨度超出 L2 容量或输入本身为非稠密跳步切片，则暴露完整全局显存跨步带宽折损。
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    KernelSpec,
    StageNode,
    TensorAccessSpec,
    TensorContract,
)
from ..schemas.types import StageKind


@dataclass(frozen=True)
class OperandPhysicalView:
    """单个阶段访问操作数在阶段迭代轴上的物理步幅投影视图。"""
    axis_strides: Dict[str, int]
    axis_extents: Dict[str, int]
    physical_order: Tuple[str, ...]
    is_dense: bool
    min_elem_bytes: int
    has_zero_stride_bcast: bool = False
    has_negative_stride: bool = False


@dataclass(frozen=True)
class PhysicalTraversalPlan:
    """逐元素阶段联合输入-输出物理遍历分析结果。"""
    mode: str
    eff_read_stride: int
    eff_write_stride: int
    contig_align_bytes: int
    forced_vec_bytes: Optional[int]
    extra_index_int_ops: float


def panel_read_stride(tensor: TensorContract, access: TensorAccessSpec, tiles: Dict[str, int]) -> int:
    """A staged MMA operand loads along its own physically adjacent panel axis."""
    strides = tensor.physical_strides
    if not access.can_stage_in_smem or access.is_indirect_gather or not strides:
        return tensor.stride_elements
    # Batch axes select the matrix. Only its two panel axes are cooperatively loaded.
    panel_axes = access.indexed_axes[-2:]
    varying = [stride for extent, stride, axis in zip(tensor.shape[-2:], strides[-2:], panel_axes)
               if extent > 1 and tiles.get(axis, 1) > 1 and stride > 0]
    return min(varying, default=tensor.stride_elements)


def _map_access_physical_view(
    tensor: TensorContract,
    acc: TensorAccessSpec,
    axis_extent_map: Dict[str, int],
) -> Optional[OperandPhysicalView]:
    if tensor.physical_strides is None or len(tensor.physical_strides) != len(tensor.shape):
        return None

    has_zero_bcast = any(int(ext) > 1 and int(st) == 0 for ext, st in zip(tensor.shape, tensor.physical_strides))
    has_neg = any(int(ext) > 1 and int(st) < 0 for ext, st in zip(tensor.shape, tensor.physical_strides))
    elem_b = max(1, int(round(tensor.dtype.bytes_exact)))

    # 若访问索引轴与张量维度等长，先按位置一一对齐再剔除广播维度，避免中间零步幅维度引发轴错位
    paired_entries: List[Tuple[int, int, str]] = []
    if len(acc.indexed_axes) == len(tensor.shape):
        for ext, st, ax_name in zip(tensor.shape, tensor.physical_strides, acc.indexed_axes):
            if int(ext) > 1 and ax_name in axis_extent_map and axis_extent_map[ax_name] > 1:
                if int(st) != 0:
                    paired_entries.append((int(ext), int(st), ax_name))
                else:
                    has_zero_bcast = True
    else:
        non_bcast_dims: List[Tuple[int, int]] = [
            (int(ext), int(st))
            for ext, st in zip(tensor.shape, tensor.physical_strides)
            if int(ext) > 1 and int(st) != 0
        ]
        idx_axes = [ax for ax in acc.indexed_axes if ax in axis_extent_map and axis_extent_map[ax] > 1]
        pair_cnt = min(len(non_bcast_dims), len(idx_axes))
        for (ext, st), ax_name in zip(non_bcast_dims[-pair_cnt:], idx_axes[-pair_cnt:]):
            paired_entries.append((ext, st, ax_name))

    if not paired_entries:
        return OperandPhysicalView(
            axis_strides={},
            axis_extents={},
            physical_order=(),
            is_dense=(not has_zero_bcast and not has_neg),
            min_elem_bytes=elem_b,
            has_zero_stride_bcast=has_zero_bcast,
            has_negative_stride=has_neg,
        )

    ax_strides: Dict[str, int] = {}
    ax_extents: Dict[str, int] = {}
    ranked: List[Tuple[int, int, str, int, int]] = []
    for pos, (ext, st, ax_name) in enumerate(paired_entries):
        ax_strides[ax_name] = st
        ax_extents[ax_name] = ext
        ranked.append((abs(st), pos, ax_name, ext, st))

    ranked.sort(key=lambda item: (item[0], item[1]))
    phys_order = tuple(item[2] for item in ranked)

    is_dense = (not has_neg) and (ranked[0][4] == 1)
    if is_dense:
        expected = ranked[0][4] * ranked[0][3]
        for _, _, _, ext, st in ranked[1:]:
            if st != expected:
                is_dense = False
                break
            expected *= ext

    return OperandPhysicalView(
        axis_strides=ax_strides,
        axis_extents=ax_extents,
        physical_order=phys_order,
        is_dense=is_dense,
        min_elem_bytes=elem_b,
        has_zero_stride_bcast=has_zero_bcast,
        has_negative_stride=has_neg,
    )


def resolve_stage_physical_traversal(
    *,
    spec: KernelSpec,
    stage: StageNode,
    par_axes: List[AxisSpec],
    red_axes: List[AxisSpec],
    l2_eff_bytes: float,
) -> Optional[PhysicalTraversalPlan]:
    """对显式携带 physical_strides 的逐元素阶段判定联合连续遍历或核内重排参数。"""
    if stage.kind != StageKind.SIMT_LOOP or red_axes:
        return None
    if any(a.halo_pad_per_tile > 0 or a.is_indirect_gather for a in stage.accesses):
        return None

    tmap = spec.tensor_map()
    if not any(
        a.tensor_name in tmap and tmap[a.tensor_name].physical_strides is not None
        for a in stage.accesses
    ):
        return None

    axis_ext_map = {ax.name: ax.extent for ax in par_axes}
    read_views: List[OperandPhysicalView] = []
    write_views: List[OperandPhysicalView] = []
    stage_bpp = 0.0
    min_non_scalar_elem_b = 16
    dom_elem_b = 1

    for acc in stage.accesses:
        t_obj = tmap.get(acc.tensor_name)
        if t_obj is None:
            continue
        eb = acc.bytes_per_point if acc.bytes_per_point is not None else t_obj.dtype.bytes_exact
        stage_bpp += eb
        elem_i = max(1, int(round(t_obj.dtype.bytes_exact)))
        if "write" in acc.access_mode or t_obj.num_elements > 1:
            min_non_scalar_elem_b = min(min_non_scalar_elem_b, elem_i)
            dom_elem_b = max(dom_elem_b, elem_i)
        vw = _map_access_physical_view(t_obj, acc, axis_ext_map)
        if vw is None:
            continue
        if "write" in acc.access_mode:
            write_views.append(vw)
        if "read" in acc.access_mode:
            read_views.append(vw)

    if not read_views and not write_views:
        return None

    # 解析输出主导遍历轴序；若输出未显式给出物理步幅且输入共享唯一稠密置换，则保留该置换
    non_empty_writes = [w for w in write_views if w.physical_order]
    non_empty_reads = [r for r in read_views if r.physical_order]
    if non_empty_writes:
        ref_out = non_empty_writes[0]
        out_order = ref_out.physical_order
        out_fast = out_order[0]
        eff_write_stride = max(abs(w.axis_strides.get(out_fast, 1)) for w in non_empty_writes)
        all_writes_dense = all(w.is_dense and w.physical_order == out_order for w in non_empty_writes)
    elif non_empty_reads:
        ref_r = non_empty_reads[0]
        out_order = ref_r.physical_order
        out_fast = out_order[0]
        eff_write_stride = 1
        all_writes_dense = ref_r.is_dense
    else:
        has_triv_neg = any(v.has_negative_stride for v in read_views + write_views)
        if has_triv_neg:
            return PhysicalTraversalPlan("negative_stride_scalar", 1, 1, max(1, min(4, dom_elem_b)), min(4, dom_elem_b), 4.0)
        return PhysicalTraversalPlan("scalar_trivial", 1, 1, 128, None, 0.0)

    has_any_neg = any(v.has_negative_stride for v in read_views + write_views)
    has_any_zero_bcast = any(v.has_zero_stride_bcast for v in read_views + write_views)
    min_fast_elem_b = dom_elem_b
    if stage.independent_ptr_codegen:
        fast_elem_widths = [
            v.min_elem_bytes
            for v in (read_views + write_views)
            if out_fast in v.axis_strides and abs(v.axis_strides.get(out_fast, 0)) > 0
        ]
        if fast_elem_widths:
            dom_elem_b = max(fast_elem_widths)
            min_fast_elem_b = min(fast_elem_widths)
        has_mixed_elem_widths = False
    else:
        has_mixed_elem_widths = (min_non_scalar_elem_b < dom_elem_b) and (len(non_empty_reads) >= 2)
        min_fast_elem_b = min_non_scalar_elem_b

    full_rank_len = len(out_order)
    all_reads_compatible_dense = True
    max_read_stride_on_fast = 1
    has_conflicting_dense_transpose = False
    min_reuse_span_b = float("inf")
    has_gapped_or_bcast = (not all_writes_dense) or has_any_zero_bcast or has_any_neg
    has_fast_axis_bcast = False

    for rv in non_empty_reads:
        if not rv.is_dense:
            all_reads_compatible_dense = False
            has_gapped_or_bcast = True
        if out_fast not in rv.axis_strides:
            has_fast_axis_bcast = True
        if len(rv.physical_order) == full_rank_len:
            if rv.physical_order != out_order:
                all_reads_compatible_dense = False
        else:
            has_gapped_or_bcast = True
            # 低维广播读取：若其非广播轴顺序与输出子序列颠倒则无法全量折叠向量化
            out_sub = tuple(ax for ax in out_order if ax in rv.axis_strides)
            if rv.physical_order != out_sub:
                all_reads_compatible_dense = False

        st_on_fast = abs(rv.axis_strides.get(out_fast, 0))
        if st_on_fast > 1:
            max_read_stride_on_fast = max(max_read_stride_on_fast, st_on_fast)
            if rv.physical_order and abs(rv.axis_strides.get(rv.physical_order[0], 0)) == 1:
                has_conflicting_dense_transpose = True
                in_fast = rv.physical_order[0]
                step_elems = 1
                for ax_n in out_order:
                    if ax_n == in_fast:
                        break
                    step_elems *= max(1, axis_ext_map.get(ax_n, 1))
                cl_lines = min(8.0, max(1.0, (128.0 / max(1.0, float(rv.min_elem_bytes))) / 4.0))
                min_reuse_span_b = min(min_reuse_span_b, float(step_elems) * max(4.0, stage_bpp) * cl_lines)

    fast_ext = axis_ext_map.get(out_fast, 1)
    contig_row_b = int(max(1, fast_ext * dom_elem_b))
    eff_fast_row_b = int(max(1, fast_ext * min_fast_elem_b)) if stage.independent_ptr_codegen else contig_row_b
    contig_align = math.gcd(128, eff_fast_row_b) if eff_fast_row_b > 0 else 128

    if has_any_neg and max_read_stride_on_fast <= 1 and eff_write_stride <= 1:
        return PhysicalTraversalPlan(
            mode="negative_stride_scalar",
            eff_read_stride=1,
            eff_write_stride=1,
            contig_align_bytes=max(1, min(4, dom_elem_b)),
            forced_vec_bytes=min(4, dom_elem_b),
            extra_index_int_ops=6.0,
        )

    # 情形 1：输入与输出均可沿同一物理连续轴无冲突遍历
    if (
        not has_any_neg
        and all_writes_dense
        and all_reads_compatible_dense
        and max_read_stride_on_fast <= 1
        and eff_write_stride <= 1
    ):
        has_full_dense_primary = any(
            rv.is_dense and rv.physical_order == out_order for rv in non_empty_reads
        )
        can_vec_row_scalar_bcast = (
            has_fast_axis_bcast
            and has_full_dense_primary
            and (len(non_empty_reads) == 2 or stage.independent_ptr_codegen)
            and not has_mixed_elem_widths
            and not has_any_zero_bcast
            and eff_fast_row_b >= (16 if stage.independent_ptr_codegen else 128)
            and eff_fast_row_b % 16 == 0
        )
        breaks_inner_vec = (
            has_mixed_elem_widths
            or (has_fast_axis_bcast and not can_vec_row_scalar_bcast)
            or has_any_zero_bcast
            or (
                has_gapped_or_bcast
                and (
                    eff_fast_row_b < (16 if stage.independent_ptr_codegen else 64)
                    or eff_fast_row_b % 16 != 0
                )
            )
        )
        align_b = 128 if not has_gapped_or_bcast else max(min_fast_elem_b if stage.independent_ptr_codegen else dom_elem_b, contig_align)
        if breaks_inner_vec:
            forced_vec = min(4, min_fast_elem_b if stage.independent_ptr_codegen else dom_elem_b)
            extra_ops = 6.0
        else:
            forced_vec = 16 if has_gapped_or_bcast else None
            extra_ops = 2.0 if has_gapped_or_bcast else 0.0
        return PhysicalTraversalPlan(
            mode="joint_coalesced",
            eff_read_stride=1,
            eff_write_stride=1,
            contig_align_bytes=align_b,
            forced_vec_bytes=forced_vec,
            extra_index_int_ops=extra_ops,
        )

    # 情形 2：输入与输出物理轴序冲突（核内重排/转置）或最内层遍历轴存在真实跨步
    if max_read_stride_on_fast > 1 or eff_write_stride > 1:
        if has_conflicting_dense_transpose and min_reuse_span_b <= l2_eff_bytes and not has_any_neg:
            # 稠密转置重排且跨行重用跨度落入 8 MiB L2：L2 吸收缓存行空间重用，暴露 L1->L2 跨行请求端口分裂
            eff_r = min(max_read_stride_on_fast, 10)
        else:
            eff_r = max_read_stride_on_fast
        return PhysicalTraversalPlan(
            mode="in_kernel_relayout",
            eff_read_stride=max(1, eff_r),
            eff_write_stride=max(1, eff_write_stride),
            contig_align_bytes=max(1, min(4, dom_elem_b)),
            forced_vec_bytes=min(4, dom_elem_b),
            extra_index_int_ops=8.0,
        )

    # 情形 3：最内层遍历轴全操作数共享步幅 1（如外层维度交换但内层整缓存行连续，或外层带步幅切片间隙）
    if (
        not has_any_neg
        and not has_any_zero_bcast
        and not has_mixed_elem_widths
        and all_writes_dense
        and all(rv.is_dense for rv in non_empty_reads)
        and eff_fast_row_b >= 128
        and eff_fast_row_b % 16 == 0
    ):
        return PhysicalTraversalPlan(
            mode="outer_permuted_inner_vec",
            eff_read_stride=1,
            eff_write_stride=1,
            contig_align_bytes=max(16, contig_align),
            forced_vec_bytes=16,
            extra_index_int_ops=4.0,
        )

    if (
        not has_any_neg
        and not has_any_zero_bcast
        and not has_mixed_elem_widths
        and eff_fast_row_b >= (16 if stage.independent_ptr_codegen else 128)
        and eff_fast_row_b % 16 == 0
    ):
        gapped_vec = 16
    elif (
        stage.independent_ptr_codegen
        and not has_any_neg
        and not has_any_zero_bcast
        and eff_fast_row_b >= 8
        and eff_fast_row_b % 8 == 0
    ):
        gapped_vec = 8
    elif not has_any_zero_bcast and not has_mixed_elem_widths and eff_fast_row_b >= 64 and eff_fast_row_b % 4 == 0:
        gapped_vec = 4
    else:
        gapped_vec = min(4, eff_fast_row_b if stage.independent_ptr_codegen else dom_elem_b)
    return PhysicalTraversalPlan(
        mode="gapped_inner_contiguous",
        eff_read_stride=1,
        eff_write_stride=max(1, eff_write_stride),
        contig_align_bytes=max(gapped_vec, contig_align),
        forced_vec_bytes=gapped_vec,
        extra_index_int_ops=2.0,
    )


def row_vector_element_bytes(spec: KernelSpec, dag: AlgorithmicDAG) -> int:
    """Check that one output row can be traversed directly by every operand."""
    if dag.is_framework_baseline or len(dag.stages) != 1 or dag.edges:
        return 0
    stage = dag.stages[0]
    if stage.kind != StageKind.SIMT_LOOP or stage.reduction_axes != () or not stage.active_axes:
        return 0
    axes = stage.active_axes
    extents = {ax.name: ax.extent for ax in dag.axes}
    tensors = spec.tensor_map()
    widths = set()
    has_output = False
    for access in stage.accesses:
        tensor = tensors.get(access.tensor_name)
        if tensor is None or access.halo_pad_per_tile or access.is_indirect_gather or access.access_mode not in {"read", "write"}:
            return 0
        view = _map_access_physical_view(tensor, access, extents)
        if view is None or view.has_negative_stride:
            return 0
        expected = tuple(ax for ax in reversed(axes) if ax in view.physical_order)
        if view.physical_order != expected or view.axis_strides.get(axes[-1], 0) not in {0, 1}:
            return 0
        if access.access_mode == "write":
            if not view.is_dense or set(view.physical_order) != {ax for ax in axes if extents[ax] > 1}:
                return 0
            has_output = True
        widths.add(tensor.dtype.bytes_exact)
    if not has_output or len(widths) != 1:
        return 0
    return int(widths.pop())
