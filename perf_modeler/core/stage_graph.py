"""多阶段计算图 (P-HTDG) 轴收缩语义解析、独立核边界判定与原子目标几何分析模块。

核心物理机制：
1. 逐阶段张量收缩语义解析：同一个轴在多阶段 DAG 的不同阶段可扮演不同角色（例如 GEMM 中的归约轴 K 在前置正余弦编码、
   分片嵌入查找或后置 MoE Combine 中属于非收缩并行输出轴；显式 Attention 中 S_kv 在 QK 阶段为并行输出轴，在 Softmax 与
   PV 阶段则为收缩归约轴）。本模块根据各阶段自身输出投影与核融合边界精确划分 (par_axes, red_axes)。
2. 独立核启动边界判定：区分块内寄存器/片上内存紧耦合融合阶段（共享宿主核 CTA 网格）与跨全局显存/跨通信独立启动核（拥有自身最优并行网格）。
3. 原子散射连续行宽提取：区分一维标量桶冲突（W_contig=1）与二维连续特征行散射累加（W_contig=D，触发 16B 扇区合并与多 Bank 条带化）。
"""

import math
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    KernelSpec,
    StageNode,
    StrategyPoint,
)
from ..schemas.types import (
    AxisRole,
    DType,
    ReductionPolicy,
    ResidencePolicy,
    StageKind,
)

_COMM_STAGE_KINDS = {
    StageKind.COLLECTIVE_COMM,
    StageKind.P2P_RDMA,
    StageKind.DMA_COPY,
}


def is_stage_standalone_kernel(
    dag: AlgorithmicDAG,
    stage: StageNode,
    strategy: Optional[StrategyPoint] = None,
    force_unfused_stages: bool = False,
) -> bool:
    """判定计算子阶段是否作为独立 GPU 内核启动（而非融合在相邻计算阶段的同一 CTA 内）。"""
    if stage.kind in _COMM_STAGE_KINDS:
        return False

    compute_stages = [s for s in dag.stages if s.kind not in _COMM_STAGE_KINDS]
    if len(compute_stages) <= 1:
        return True

    if force_unfused_stages:
        for e in dag.edges:
            if (
                e.dst_stage_id == stage.stage_id
                and e.src_stage_id != stage.stage_id
                and ResidencePolicy.MATERIALIZE_GLOBAL not in e.allowed_residences
            ):
                return False
        return True

    res_map = strategy.residence_dict() if strategy is not None else {}
    stage_map = {s.stage_id: s for s in dag.stages}
    stage_idx_map = {s.stage_id: i for i, s in enumerate(dag.stages)}
    cur_idx = stage_idx_map.get(stage.stage_id, 0)

    # 检查是否存在非落盘的跨阶段片上融合边连接另一个计算阶段
    has_cross_compute_edge = False
    for e in dag.edges:
        if e.src_stage_id == e.dst_stage_id:
            continue
        if e.src_stage_id == stage.stage_id or e.dst_stage_id == stage.stage_id:
            other_id = e.dst_stage_id if e.src_stage_id == stage.stage_id else e.src_stage_id
            other_st = stage_map.get(other_id)
            if other_st is not None and other_st.kind not in _COMM_STAGE_KINDS:
                has_cross_compute_edge = True
                pol = res_map.get(e.edge_id, e.allowed_residences[0] if e.allowed_residences else ResidencePolicy.MATERIALIZE_GLOBAL)
                if pol != ResidencePolicy.MATERIALIZE_GLOBAL:
                    return False

    if has_cross_compute_edge:
        return True

    # 若无显式 TensorEdge，检查在拓扑序列中是否与相邻计算阶段被通信隔开、被全局原子隔开或迭代轴完全正交不交叠
    my_axes = set(stage.active_axes)
    for delta in (-1, 1):
        nbr_idx = cur_idx + delta
        if 0 <= nbr_idx < len(dag.stages):
            nbr = dag.stages[nbr_idx]
            if nbr.kind in _COMM_STAGE_KINDS:
                continue
            if my_axes and nbr.active_axes and my_axes.isdisjoint(set(nbr.active_axes)):
                continue
            first_st = nbr if delta == -1 else stage
            if any("atomic" in a.access_mode for a in first_st.accesses):
                continue
            return False

    return True


def _collect_stage_output_axes(dag: AlgorithmicDAG, stage: StageNode) -> Set[str]:
    """收集子阶段写出张量与跨阶段输出边所保留的索引轴集合。"""
    out_axes: Set[str] = set()
    for acc in stage.accesses:
        if "write" in acc.access_mode or "atomic" in acc.access_mode:
            out_axes.update(acc.indexed_axes)
    for edge in dag.edges:
        if edge.src_stage_id == stage.stage_id and edge.dst_stage_id != stage.stage_id:
            out_axes.update(edge.indexed_axes)
    return out_axes


def resolve_stage_axes(
    dag: AlgorithmicDAG,
    stage: StageNode,
    strategy: Optional[StrategyPoint] = None,
    force_unfused_stages: bool = False,
) -> Tuple[List[AxisSpec], List[AxisSpec]]:
    """按张量收缩语义与核融合边界解析单个子阶段的 (par_axes, red_axes)。"""
    axis_map = dag.axis_map()
    active = [axis_map[a] for a in stage.active_axes if a in axis_map]
    if not active:
        return [], []

    if stage.reduction_axes is not None:
        red_names = set(stage.reduction_axes)
        par = [ax for ax in active if ax.name not in red_names and ax.grid_parallel]
        red = [ax for ax in active if ax.name in red_names or not ax.grid_parallel]
        return par, red

    out_axes = _collect_stage_output_axes(dag, stage)
    active_names = {ax.name for ax in active}
    out_inter = out_axes.intersection(active_names)

    if stage.kind == StageKind.MMA_LOOP:
        declared_reds = [ax for ax in active if ax.role == AxisRole.REDUCTION]
        if (
            out_inter
            and len(out_inter) < len(active)
            and declared_reds
            and all(ax.name in out_inter for ax in declared_reds)
        ):
            par = [ax for ax in active if ax.name in out_inter and ax.grid_parallel]
            red = [ax for ax in active if ax.name not in out_inter or not ax.grid_parallel]
            if par and red:
                return par, red
        par = [ax for ax in active if ax.role != AxisRole.REDUCTION and ax.grid_parallel]
        red = [ax for ax in active if ax.role == AxisRole.REDUCTION or not ax.grid_parallel]
        return par, red

    if stage.kind == StageKind.REDUCTION_LOOP:
        if out_inter and len(out_inter) < len(active):
            par = [ax for ax in active if ax.name in out_inter and ax.grid_parallel]
            red = [ax for ax in active if ax.name not in out_inter or not ax.grid_parallel]
            if red:
                return par, red
        par = [ax for ax in active if ax.role != AxisRole.REDUCTION and ax.grid_parallel]
        red = [ax for ax in active if ax.role == AxisRole.REDUCTION or not ax.grid_parallel]
        if not red and len(active) >= 2:
            return active[:-1], [active[-1]]
        return par, red

    # StageKind.SIMT_LOOP 或 StageKind.GATHER_SCATTER
    standalone = is_stage_standalone_kernel(dag, stage, strategy, force_unfused_stages)
    if not standalone:
        par = [ax for ax in active if ax.role != AxisRole.REDUCTION and ax.grid_parallel]
        red = [ax for ax in active if ax.role == AxisRole.REDUCTION or not ax.grid_parallel]
        return par, red

    if out_axes:
        par = [
            ax for ax in active
            if ax.grid_parallel and not (ax.role == AxisRole.REDUCTION and ax.name not in out_axes)
        ]
        red = [
            ax for ax in active
            if (not ax.grid_parallel) or (ax.role == AxisRole.REDUCTION and ax.name not in out_axes)
        ]
        return par, red

    max_read_axes: Set[str] = max(
        (set(acc.indexed_axes) for acc in stage.accesses if "read" in acc.access_mode),
        key=len,
        default=set(),
    )
    has_shfl = "shfl" in stage.op_counts.per_iter_ops
    par = [
        ax for ax in active
        if ax.grid_parallel and not (ax.role == AxisRole.REDUCTION and (has_shfl or ax.name not in max_read_axes))
    ]
    red = [
        ax for ax in active
        if (not ax.grid_parallel) or (ax.role == AxisRole.REDUCTION and (has_shfl or ax.name not in max_read_axes))
    ]
    return par, red


@dataclass(frozen=True)
class PointwiseIssue:
    groups: int
    issued_lane_slots: int
    max_working_lanes_per_cta: int


def pointwise_issue(axes: List[AxisSpec], strategy: StrategyPoint, wave_size: int) -> PointwiseIssue:
    """Count physical lanes for one vector-group instruction, including edge CTAs."""
    width = strategy.linear_vector_elements or strategy.row_vector_elements or strategy.axis_vector_elements
    if strategy.linear_vector_elements:
        groups = math.ceil(math.prod(a.extent for a in axes) / width)
        return PointwiseIssue(groups, math.ceil(groups / wave_size) * wave_size,
                              min(groups, strategy.block_threads))
    if strategy.row_vector_elements:
        groups = math.prod(a.extent for a in axes[:-1]) * math.ceil(axes[-1].extent / width)
        return PointwiseIssue(groups, math.ceil(groups / wave_size) * wave_size,
                              min(groups, strategy.block_threads))
    # Count tile sizes and their multiplicities without iterating over the grid.
    sizes = {1: 1}
    tiles = strategy.tile_dict()
    for axis in axes:
        extent = axis.extent
        tile = tiles[axis.name]
        full, tail = divmod(extent, tile)
        next_sizes = Counter()
        is_inner = axis.name == axes[-1].name
        for old_size, multiplicity in sizes.items():
            for length, count in ((tile, full), (tail, int(bool(tail)))):
                if count:
                    groups = math.ceil(length / width) if is_inner else length
                    next_sizes[old_size * groups] += multiplicity * count
        sizes = next_sizes
    groups = sum(size * count for size, count in sizes.items())
    issued = sum(math.ceil(size / wave_size) * wave_size * count for size, count in sizes.items())
    return PointwiseIssue(groups, issued, min(max(sizes), strategy.block_threads))


def fused_row_owner(dag, stage, strategy):
    """Find the reduction CTA that produces or consumes this pointwise stage at identical indices."""
    if stage.kind != StageKind.SIMT_LOOP or stage.reduction_axes or strategy.split_k != 1:
        return None
    local_ids = {s.stage_id for s in dag.stages}
    incident = [e for e in dag.edges if stage.stage_id in (e.src_stage_id, e.dst_stage_id)
                and e.src_stage_id != e.dst_stage_id and e.src_stage_id in local_ids and e.dst_stage_id in local_ids]
    if len(incident) != 1:
        return None
    edge, = incident
    policy = strategy.residence_dict().get(edge.edge_id, edge.allowed_residences[0])
    if (policy not in {ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.SMEM_TILE, ResidencePolicy.REREAD_SOURCE}
            or edge.producer_layout is None or edge.producer_layout != edge.consumer_layout):
        return None
    is_input = edge.src_stage_id == stage.stage_id
    other = edge.dst_stage_id if is_input else edge.src_stage_id
    reducer = next((s for s in dag.stages if s.stage_id == other), None)
    if not reducer or reducer.kind != StageKind.REDUCTION_LOOP or reducer.reduction_axes != reducer.active_axes[-1:]:
        return None
    axes = dag.axis_map()
    shape = tuple(axes[a].extent for a in stage.active_axes)
    if shape != tuple(edge.producer_layout[0]):
        return None
    outer, column = reducer.active_axes[:-1], reducer.active_axes[-1]
    full_row = stage.active_axes[:-1] == outer and shape[-1:] == (axes[column].extent,)
    row_scalar = stage.active_axes == outer
    column_input = (is_input and edge.indexed_axes == (column,) and shape == (axes[column].extent,)
                    and all(a.access_mode == "read" for a in stage.accesses))
    if full_row or row_scalar or column_input:
        return reducer


def column_epilogue_owner(dag, stage, strategy):
    """Project a packed reduction's surviving indices onto its fused output map."""
    if stage.kind != StageKind.SIMT_LOOP or stage.reduction_axes or strategy.split_k != 1:
        return None
    incoming = [edge for edge in dag.edges if edge.dst_stage_id == stage.stage_id]
    if len(incoming) != 1:
        return None
    edge, = incoming
    policy = strategy.residence_dict().get(edge.edge_id)
    if (policy not in (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE, ResidencePolicy.SMEM_TILE)
            or edge.indexed_axes != stage.active_axes or not edge.consumer_layout
            or edge.producer_layout != edge.consumer_layout or edge.consumer_layout[1][-1] != 1):
        return None
    owner = next((s for s in dag.stages if s.stage_id == edge.src_stage_id), None)
    if (owner is None or owner.kind != StageKind.REDUCTION_LOOP or len(owner.reduction_axes or ()) != 1
            or owner.reduction_axes == owner.active_axes[-1:]):
        return None
    axes = dag.axis_map()
    shape = tuple(axes[a].extent for a in owner.active_axes if a not in owner.reduction_axes)
    if shape == tuple(edge.producer_layout[0]) == tuple(axes[a].extent for a in stage.active_axes):
        return owner


def compute_stage_grid_blocks(
    dag: AlgorithmicDAG,
    stage: StageNode,
    strategy: StrategyPoint,
    force_unfused_stages: bool = False,
) -> int:
    """根据子阶段真实并行收缩轴与独立核分块策略计算该阶段启动的 CTA 网格块数。"""
    par_axes, red_axes = resolve_stage_axes(dag, stage, strategy, force_unfused_stages)
    if not force_unfused_stages:
        owner = fused_row_owner(dag, stage, strategy) or column_epilogue_owner(dag, stage, strategy)
        if owner is not None:
            return compute_stage_grid_blocks(dag, owner, strategy)
    stage_specific = any(owner == stage.stage_id for owner, _ in strategy.stage_tile_sizes)
    tiles = strategy.for_stage(stage.stage_id).tile_dict()
    if stage_specific or strategy.gather_rows_per_cta:
        grid = math.prod(math.ceil(axis.extent / tiles[axis.name]) for axis in par_axes)
        return grid * (strategy.split_k if red_axes and strategy.reduction_policy == ReductionPolicy.SPLIT_K_DETERMINISTIC else 1)

    if strategy.reduction_policy == ReductionPolicy.WAVE_PER_ROW:
        rows = math.prod(axis.extent for axis in par_axes)
        rows_per_cta = tiles[par_axes[-1].name] if par_axes else 1
        return math.ceil(rows / rows_per_cta)

    if strategy.linear_vector_elements:
        return math.ceil(math.prod(a.extent for a in par_axes) / (strategy.linear_vector_elements * strategy.block_threads))

    if strategy.row_vector_elements:
        rows = math.prod(axis.extent for axis in par_axes[:-1])
        columns = par_axes[-1].extent
        groups = rows * math.ceil(columns / strategy.row_vector_elements)
        return math.ceil(groups / strategy.block_threads)

    standalone = is_stage_standalone_kernel(dag, stage, strategy, force_unfused_stages)
    promoted_from_reduction = any(ax.role == AxisRole.REDUCTION for ax in par_axes)
    has_mma_stage = any(s.kind == StageKind.MMA_LOOP for s in dag.stages)
    has_multi_compute = sum(1 for s in dag.stages if s.kind not in _COMM_STAGE_KINDS) > 1
    has_untiled_par = any(
        tiles.get(ax.name, ax.extent) >= ax.extent and ax.extent >= 64
        for ax in par_axes
    )

    if (
        standalone
        and not red_axes
        and (promoted_from_reduction or has_mma_stage or (has_multi_compute and has_untiled_par))
        and stage.kind in {StageKind.SIMT_LOOP, StageKind.GATHER_SCATTER}
    ):
        par_vol = math.prod((ax.extent for ax in par_axes), start=1)
        elems_per_thr = max(1, min(4, strategy.vector_width_bytes // max(1, int(round(strategy.mul_dtype.bytes_exact)))))
        elems_per_cta = max(64, strategy.block_threads * elems_per_thr)
        return max(1, math.ceil(par_vol / elems_per_cta))

    if (
        standalone
        and has_mma_stage
        and stage.kind == StageKind.REDUCTION_LOOP
        and red_axes
    ):
        par_vol = math.prod((ax.extent for ax in par_axes), start=1)
        red_vol = math.prod((ax.extent for ax in red_axes), start=1)
        rows_per_cta = 1 if red_vol >= 256 else max(1, strategy.block_threads // max(1, red_vol))
        grid = max(1, math.ceil(par_vol / rows_per_cta))
        if (
            strategy.reduction_policy == ReductionPolicy.SPLIT_K_DETERMINISTIC
            and strategy.split_k > 1
        ):
            grid *= strategy.split_k
        return grid

    grid = 1
    for ax in par_axes:
        t = max(1, tiles.get(ax.name, ax.extent))
        grid *= math.ceil(ax.extent / t)

    if (
        red_axes
        and strategy.reduction_policy == ReductionPolicy.SPLIT_K_DETERMINISTIC
        and strategy.split_k > 1
    ):
        grid *= strategy.split_k
    return max(1, grid)


def resolve_atomic_contiguous_width(
    spec: KernelSpec,
    stage: StageNode,
) -> int:
    """提取原子累加目标张量在最内层连续非碰撞维度上的元素宽度 W_contig。"""
    tmap = spec.tensor_map()
    idx_axes: Set[str] = set()
    for acc in stage.accesses:
        if "read" in acc.access_mode:
            t_in = tmap.get(acc.tensor_name)
            if t_in is not None and t_in.dtype in {DType.INT32, DType.UINT32, DType.INT64, DType.UINT64}:
                idx_axes.update(acc.indexed_axes)

    for acc in stage.accesses:
        if acc.access_mode in {"atomic_add", "atomic_cas"}:
            t_obj = tmap.get(acc.tensor_name)
            if t_obj is None or len(t_obj.shape) <= 1:
                return 1
            if len(acc.indexed_axes) >= 2:
                inner_ax = acc.indexed_axes[-1]
                if not idx_axes or inner_ax not in idx_axes:
                    return max(1, int(t_obj.shape[-1]))
    return 1


def has_row_grid_pipeline(spec, dag):
    matrix_row_pipeline = (sum(s.kind == StageKind.MMA_LOOP for s in dag.stages) > 1
                           and any(s.kind == StageKind.REDUCTION_LOOP for s in dag.stages))
    row = spec.tags.get("row_resident_epilogue")
    # Repeated reductions over the same row keep their panel loops in one CTA.
    return dag.dag_id == "fused_kernel" and ((row and row.get("reduction_passes", 1) == 1) or matrix_row_pipeline)


def materialize_row_grid_changes(dag, strategy):
    """A segmented row program carries values across different CTA grids via device memory."""
    from dataclasses import replace
    previous, launch = None, 0
    groups = {}
    for stage in dag.stages:
        grid = compute_stage_grid_blocks(dag,stage,strategy)
        if previous is not None and grid != previous:
            launch += 1
        previous = grid
        groups[stage.stage_id] = launch
    placements = strategy.residence_dict()
    changed = False
    for edge in dag.edges:
        if (edge.src_stage_id in groups and edge.dst_stage_id in groups
                and groups[edge.src_stage_id] != groups[edge.dst_stage_id]):
            if placements[edge.edge_id] != ResidencePolicy.MATERIALIZE_GLOBAL:
                placements[edge.edge_id] = ResidencePolicy.MATERIALIZE_GLOBAL
                changed = True
    return replace(strategy,edge_residences=tuple(placements.items())) if changed else strategy
