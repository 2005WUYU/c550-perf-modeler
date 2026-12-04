"""多级存储字节流量建模：分块工作集核算、2D L2 瓦片复用、32 位索引拆分与物理对齐统计。"""

from collections import Counter
from dataclasses import dataclass, field, replace
import math
from typing import (
    Dict,
    List,
    NamedTuple,
    Optional,
    Tuple,
)
from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    KernelSpec,
    OccupancyMetrics,
    StageNode,
    StrategyPoint,
    TensorContract,
)
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import (
    AxisRole,
    DType,
    MovementEngine,
    ReductionPolicy,
    ResidencePolicy,
    StageKind,
    StorageSpace,
)
from .matrix_cache_lines import _rectangle, _tiles, _two_dimensional
from .physical_layout import PhysicalTraversalPlan, resolve_stage_physical_traversal
from .split_attention import split_attention_layout
from .attention_work import dense_online_attention_detail
from .tensor_iterator import (
    INT32_MAX_BYTE_OFFSET,
    TensorIteratorOperand,
    can_use_32bit_indexing,
    split_tensor_iterator_32bit,
)


def tensor_row_stride_align_bytes(t_obj: TensorContract, elem_b: float) -> int:
    """计算多维矩阵或行归约张量跨外层行步进时的有效字节对齐模数 gcd(align_base, stride_bytes)。"""
    align = max(1, int(t_obj.alignment_bytes))
    if t_obj.physical_strides is not None and len(t_obj.physical_strides) == len(t_obj.shape):
        for ext, st in zip(t_obj.shape, t_obj.physical_strides):
            if int(ext) > 1 and abs(int(st)) > 1:
                st_b = int(round(abs(int(st)) * elem_b))
                if st_b > 0:
                    align = math.gcd(align, st_b)
    elif (
        len(t_obj.shape) >= 2
        and math.prod((int(d) for d in t_obj.shape[:-1]), start=1) > 1
        and int(t_obj.shape[-1]) > 1
        and t_obj.layout.value == "row_major"
    ):
        row_stride_b = int(round(int(t_obj.shape[-1]) * elem_b))
        if row_stride_b > 0:
            align = math.gcd(align, row_stride_b)
    return max(1, align)


@dataclass
class StageTrafficStats:
    """单个计算子阶段在多级存储层次上的精确字节流量与辅助开销分解。"""
    hbm_read_bytes: float
    hbm_write_bytes: float
    l2_only_bytes: float
    smem_rw_bytes: float
    smem_stage_load_bytes: float
    atomic_updates: float
    atomic_dtype: DType
    atomic_is_cas: bool
    min_align_bytes: int
    split_merge_us: float
    extra_kernel_launches: int = 0
    stage_vec_bytes: Optional[int] = None
    layout_plan: Optional[PhysicalTraversalPlan] = None
    read_min_align_bytes: int = 128
    write_min_align_bytes: int = 128
    out_elem_bytes: int = 4
    materialized_read_stride: int = 1
    materialized_write_stride: int = 1
    split_attention: Optional[dict] = None
    broadcast_reads: Optional[dict] = None
    operand_read_bytes: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    projected_address_ops: float = 0.0
    # (omitted parallel volume, repeated issuing lane slots per projected scalar)
    scalar_read_domains: Tuple[Tuple[int, float], ...] = ()
    scalar_wave_requests: Dict[int, int] = field(default_factory=dict)
    dense_wave_requests: Dict[int, int] = field(default_factory=dict)
    gather_wave_requests: Optional[Dict[int, float]] = None
    gather_sector_factor: float = 1.0
    gather_hbm_read_bytes: float = 0.0
    gather_shuffle_slots: int = 0
    gather_redundant_fold_slots: int = 0
    indirect_row_addresses: int = 0

    @property
    def total_hbm_bytes(self) -> float:
        return self.hbm_read_bytes + self.hbm_write_bytes


def count_swizzled_unique_2d(
    gm_cnt: int,
    gn_cnt: int,
    n_conc: int,
    group_m: int,
) -> Tuple[int, int]:
    """精确统计 GROUP_M 分组发射顺序下前 n_conc 个并发块覆盖的唯一 (m_tile, n_tile) 坐标基数。"""
    n_conc = max(1, min(n_conc, gm_cnt * gn_cnt))
    if group_m <= 1:
        u_m = min(gm_cnt, math.ceil(n_conc / max(1, gn_cnt)))
        u_n = min(gn_cnt, n_conc)
        return u_m, u_n

    m_set = set()
    n_set = set()
    group_blocks = group_m * gn_cnt
    limit = min(n_conc, 2048)
    for bid in range(limit):
        grp_id = bid // group_blocks
        first_m = grp_id * group_m
        cur_gm = min(group_m, max(1, gm_cnt - first_m))
        in_grp = bid % group_blocks
        if in_grp < cur_gm * gn_cnt:
            m_idx = first_m + (in_grp % cur_gm)
            n_idx = in_grp // cur_gm
        else:
            m_idx = min(gm_cnt - 1, bid // gn_cnt)
            n_idx = bid % gn_cnt
        m_set.add(m_idx)
        n_set.add(n_idx)
    return max(1, len(m_set)), max(1, len(n_set))


def _default_contiguous_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shape:
        return ()
    out = [1] * len(shape)
    acc = 1
    for idx in range(len(shape) - 1, -1, -1):
        out[idx] = acc
        acc *= max(1, int(shape[idx]))
    return tuple(out)


def indexed_slice_geometry(tensor: TensorContract, dim: int, line_bytes: int) -> Tuple[int, float]:
    """Contiguous bytes within one indexed slice and average line fill for compact slices."""
    strides = tensor.physical_strides
    if strides is None:
        strides = tuple(s * tensor.stride_elements for s in _default_contiguous_strides(tensor.shape))
    axes = sorted((abs(s), n) for i, (s, n) in enumerate(zip(strides, tensor.shape)) if i != dim and n > 1)
    run_elements = 1
    for stride, extent in axes:
        if stride != run_elements:
            break
        run_elements *= extent
    elem_bytes = tensor.dtype.bytes_exact
    run_bytes = max(1, math.ceil(run_elements * elem_bytes))
    if run_elements != math.prod(extent for _, extent in axes):
        # Separate fragments may share a line. Leave their pricing to the existing stride model.
        return run_bytes, 1.0
    pitch = math.ceil(abs(strides[dim]) * elem_bytes)
    period = line_bytes // math.gcd(pitch, line_bytes)
    rows = max(1, tensor.shape[dim])
    # Only the aligned base is assumed here. Address alignment is priced separately.
    def lines(i):
        return ((i * pitch) % line_bytes + run_bytes + line_bytes - 1) // line_bytes

    periods, tail = divmod(rows, period)
    line_count = periods * sum(lines(i) for i in range(period)) + sum(lines(i) for i in range(tail))
    return run_bytes, rows * run_bytes / (line_count * line_bytes)


def _evaluate_stage_32bit_indexing_splits(
    *,
    spec: KernelSpec,
    stage: StageNode,
    par_axes: List[AxisSpec],
    red_axes: List[AxisSpec],
) -> Tuple[int, Optional[int], bool]:
    """检测未融合逐元素/归约阶段是否触发 ATen TensorIterator 32 位有符号字节偏移溢出递归二分。"""
    if stage.independent_ptr_codegen:
        return 0, None, False
    if stage.kind not in {StageKind.SIMT_LOOP, StageKind.REDUCTION_LOOP}:
        return 0, None, False
    if any(a.is_indirect_gather or a.halo_pad_per_tile > 0 or "atomic" in a.access_mode for a in stage.accesses):
        return 0, None, False
    if stage.kind == StageKind.REDUCTION_LOOP and "sfu_exp2" in stage.op_counts.per_iter_ops:
        return 0, None, False

    iter_axes = par_axes + red_axes
    if not iter_axes:
        return 0, None, False
    iter_shape = tuple(max(1, int(ax.extent)) for ax in iter_axes)
    tmap = spec.tensor_map()

    max_elem_b = max(
        (max(1, int(round(tmap[a.tensor_name].dtype.bytes_exact))) for a in stage.accesses if a.tensor_name in tmap),
        default=4,
    )
    has_explicit_strides = any(
        a.tensor_name in tmap and tmap[a.tensor_name].physical_strides is not None
        for a in stage.accesses
    )
    if (
        not has_explicit_strides
        and math.prod(iter_shape, start=1) * max_elem_b <= INT32_MAX_BYTE_OFFSET
        and all(
            tmap[a.tensor_name].logical_bytes <= INT32_MAX_BYTE_OFFSET
            for a in stage.accesses
            if a.tensor_name in tmap
        )
    ):
        return 0, None, False

    red_set = {ax.name for ax in red_axes}
    ti_operands: List[TensorIteratorOperand] = []
    for acc in stage.accesses:
        t_obj = tmap.get(acc.tensor_name)
        if t_obj is None:
            continue
        eb = max(1, int(round(t_obj.dtype.bytes_exact)))
        if "write" in acc.access_mode and red_set:
            non_red_shape = tuple(ax.extent for ax in par_axes)
            non_red_st = (
                t_obj.physical_strides
                if (t_obj.physical_strides is not None and len(t_obj.physical_strides) == len(non_red_shape))
                else _default_contiguous_strides(non_red_shape)
            )
            par_st_map = {ax.name: st for ax, st in zip(par_axes, non_red_st)}
            full_st = tuple(0 if ax.name in red_set else int(par_st_map.get(ax.name, 0)) for ax in iter_axes)
            ti_operands.append(TensorIteratorOperand(iter_shape, full_st, eb, t_obj.alignment_bytes))
        else:
            op_st = (
                t_obj.physical_strides
                if (t_obj.physical_strides is not None and len(t_obj.physical_strides) == len(t_obj.shape))
                else _default_contiguous_strides(t_obj.shape)
            )
            if len(t_obj.shape) <= len(iter_shape):
                ti_operands.append(TensorIteratorOperand(t_obj.shape, op_st, eb, t_obj.alignment_bytes))

    if not ti_operands or can_use_32bit_indexing(iter_shape, ti_operands):
        return 0, None, False

    slices = split_tensor_iterator_32bit(iter_shape, ti_operands, coalesce=True)
    if len(slices) <= 1:
        return 0, None, False
    min_slice_align = min(min(s.operand_align_bytes) for s in slices)
    broke_contig = any(s.broke_inner_contiguity for s in slices)
    return len(slices) - 1, min_slice_align, broke_contig


def _matrix_panel_hbm_bytes(unique_bytes, requested_bytes, concurrent_readers,
                            sweep_bytes, cache_bytes, reuse_policy):
    """Estimate reuse between independent CTAs traversing the same B panel over K."""
    if reuse_policy == "refetched":
        return requested_bytes
    if reuse_policy == "retained" or unique_bytes <= cache_bytes:
        return unique_bytes
    # If two independent CTAs are at fractions U and V of their K traversal,
    # a panel survives when |U-V| fits the resident fraction f of that sweep.
    # Under independent uniform phase, P(|U-V| <= f) = 1 - (1-f)^2.
    resident_fraction = min(1.0, cache_bytes / max(1.0, sweep_bytes))
    survival = 1.0 - (1.0 - resident_fraction) ** 2
    shared_once = max(unique_bytes, requested_bytes / max(1.0, concurrent_readers))
    return requested_bytes - survival * (requested_bytes - shared_once)


def access_projection(access, axes, parallel_axes, tiles, *, split_axis=None, splits=1, replay_tiles=None):
    """Unique physical elements and requests per unique element across independent CTAs."""
    groups = dict(access.grouped_axes)
    unique = math.prod(math.ceil(axes[n].extent / groups.get(n, 1)) for n in access.indexed_axes if n in axes)
    # KV partitions have disjoint sequence addresses, but each CTA loads its
    # own Q tile (and any mask broadcast across that sequence).
    repeat = splits if (split_axis and split_axis not in access.indexed_axes and "read" in access.access_mode) else 1
    # Each independent stripe reconstructs the full coordinate domain. This
    # replaces the ordinary stripe projection, including for broadcast indices.
    if replay_tiles and "read" in access.access_mode:
        repeat *= math.prod(math.ceil(axes[a].extent / width) for a, width in replay_tiles.items())
    else:
        replay_tiles = ()
    for axis in parallel_axes:
        if axis.name in replay_tiles:
            continue
        tile = max(1, tiles.get(axis.name, axis.extent))
        if axis.name not in access.indexed_axes:
            repeat *= math.ceil(axis.extent / tile)
        elif axis.name in groups:
            group = groups[axis.name]
            count = math.ceil(axis.extent / group)
            # Every CTA boundary inside a physical group requires a separate request for that group.
            cuts = (axis.extent - 1) // tile
            aligned_cuts = (axis.extent - 1) // math.lcm(tile, group)
            repeat *= (count + cuts - aligned_cuts) / count
    return unique, repeat


class _GatherWaveGeometry(NamedTuple):
    requests: Dict[int, float]
    sector_factor: float
    shuffle_slots: int
    redundant_fold_slots: int
    row_addresses: int


def _contiguous_last_dimension(tensor):
    if tensor.physical_strides:
        return tensor.physical_strides[-1] == 1
    return tensor.layout.value == "row_major" and tensor.stride_elements == 1


def _gather_wave_geometry(stage, tensors, par_axes, red_axes, tiles, strategy, quota):
    """A wave owns a contiguous output stripe and folds independent indexed rows with shuffles."""
    if (stage.kind != StageKind.GATHER_SCATTER or stage.primitive_ids or not par_axes or not red_axes
            or strategy.reduction_policy != ReductionPolicy.WAVE_SHUFFLE or strategy.split_k != 1):
        return None
    column = par_axes[-1]
    reads = [a for a in stage.accesses if "read" in a.access_mode]
    tables = [a for a in reads if a.is_indirect_gather]
    if len(tables) != 1:
        return None
    table = tensors.get(tables[0].tensor_name)
    indices = [a for a in reads if a is not tables[0]]
    row_axes = {a.name for a in [*par_axes[:-1], *red_axes]}
    writes_columns = any("write" in a.access_mode and a.indexed_axes[-1:] == (column.name,) for a in stage.accesses)
    if (not table or len(table.shape) < 2 or not indices or tables[0].indexed_axes[-1:] != (column.name,)
            or table.shape[-1] != column.extent or not writes_columns or
            any(set(a.indexed_axes) != row_axes or a.tensor_name not in tensors for a in indices)):
        return None
    elem = table.dtype.bytes_exact
    if not _contiguous_last_dimension(table) or elem != int(elem):
        return None
    elem = int(elem)
    wave, line = quota.wave_size, quota.cache_line_bytes
    vector = max(1, min(strategy.vector_width_bytes, tensor_row_stride_align_bytes(table, elem)) // elem)
    tile = min(column.extent, tiles.get(column.name, column.extent))
    outer_rows = math.prod(a.extent for a in par_axes[:-1])
    rows_per_cta = math.prod(min(a.extent, tiles.get(a.name, a.extent)) for a in par_axes[:-1])
    waves_per_row = max(1, math.ceil(strategy.block_threads / wave) // rows_per_cta)
    depth = math.prod(a.extent for a in red_axes)
    requests = Counter()
    shuffles = redundant_folds = lines = contiguous_lines = 0
    for (span, base), stripes in _tiles(column.extent, tile, elem, line).items():
        packs_per_wave = math.ceil(span / (vector * waves_per_row))
        col_lanes = min(wave, 1 << (packs_per_wave - 1).bit_length())
        groups = min(wave // col_lanes, depth)
        steps = math.ceil(depth / groups)
        for (cols, offset), owners in _tiles(span, col_lanes * vector, elem, line, base).items():
            # Independent row addresses can share a line within one row, but
            # an LSU request must still name each distinct row fragment.
            count = outer_rows * stripes * owners
            row_lines = math.ceil((offset + cols * elem) / line)
            lines += count * depth * row_lines
            full_wave_lines = math.ceil(wave * vector * elem / line)
            contiguous_lines += count * steps * full_wave_lines
            requests[vector * elem] += count * max(steps, depth * row_lines / full_wave_lines)
            for index in indices:
                requests[int(tensors[index.tensor_name].dtype.bytes_exact)] += count * steps
            slots = count * wave * min(vector, cols) * (groups - 1).bit_length()
            shuffles += slots
            # All lanes perform the butterfly; only one lane group publishes.
            redundant_folds += slots - count * cols * (groups - 1)
    shuffles *= math.ceil(strategy.acc_dtype.bits / 32)
    return _GatherWaveGeometry(dict(requests), max(1.0, lines / contiguous_lines), shuffles, redundant_folds,
                               outer_rows * depth * math.ceil(column.extent / tile))


def _column_read_requests(stage, tensors, par_axes, red_axes, strategy, wave):
    """Independent packed column owners read the same scalar inputs and disjoint value packets."""
    scalar, dense = Counter(), Counter()
    domains = set()
    if (stage.kind != StageKind.REDUCTION_LOOP or stage.primitive_ids or not red_axes or not par_axes
            or strategy.movement_engine != MovementEngine.LSU_SCALAR_VEC):
        return domains, scalar, dense
    column = par_axes[-1]
    outer = par_axes[:-1]
    row_domain = {a.name for a in [*outer, *red_axes]}
    reads = [a for a in stage.accesses if "read" in a.access_mode and a.tensor_name in tensors]
    broadcasts = [a for a in reads if set(a.indexed_axes) == row_domain and not a.is_indirect_gather]
    values = [a for a in reads if a.indexed_axes[-1:] == (column.name,) and set(a.indexed_axes[:-1]) == row_domain
              and not a.is_indirect_gather and _contiguous_last_dimension(tensors[a.tensor_name])]
    if not broadcasts or not values:
        return domains, scalar, dense
    tiles = strategy.tile_dict()
    outer_rows = math.prod(a.extent for a in outer)
    # A partial outer tile still launches one CTA. When a wave holds several
    # rows, it issues one scalar load for them together.
    row_tiles = Counter({1: 1})
    for axis in outer:
        sizes = _tiles(axis.extent, tiles.get(axis.name, axis.extent), 1, 1)
        combined = Counter()
        for rows, count in row_tiles.items():
            for (size, _), tiles_of_size in sizes.items():
                combined[rows * size] += count * tiles_of_size
        row_tiles = combined
    threads = strategy.block_threads
    row_batches = Counter()
    for rows, count in row_tiles.items():
        full, tail = divmod(rows, threads)
        if full:
            row_batches[threads] += count * full
        if tail:
            row_batches[tail] += count
    reader_waves = sum(row_batches.values()) * math.ceil(threads / wave)
    tile = min(column.extent, tiles.get(column.name, column.extent))
    copies = math.ceil(column.extent / tile)
    domains.add((column.extent, copies * reader_waves * wave / outer_rows))
    depth = math.prod(a.extent for a in red_axes)
    for acc in broadcasts:
        elem = int(tensors[acc.tensor_name].dtype.bytes_exact)
        scalar[elem] += depth * copies * reader_waves
    for acc in values:
        tensor = tensors[acc.tensor_name]
        elem = tensor.dtype.bytes_exact
        vector = max(1, int(min(strategy.vector_width_bytes, tensor_row_stride_align_bytes(tensor, elem)) / elem))
        # Only live reduction groups issue the final load. Adjacent column
        # packets in each group share a wave instruction.
        short, extra = divmod(depth, strategy.split_k)
        for (span, _), stripes in _tiles(column.extent, tile, 1, 1).items():
            packs = math.ceil(span / vector)
            for rows, batches in row_batches.items():
                workers = max(1, threads // (rows * packs))
                for length, partitions in ((short, strategy.split_k - extra), (short + 1, extra)):
                    steps, tail = divmod(length, workers)
                    wave_loads = steps * math.ceil(rows * workers * packs / wave) + math.ceil(rows * tail * packs / wave)
                    dense[int(vector * elem)] += batches * stripes * partitions * wave_loads
    return domains, scalar, dense


def _broadcast_line_footprint(tensor, access, axes, tiles, copies, line):
    """Physical cache-line addresses for a row or matrix read by independent column CTAs."""
    elem = tensor.dtype.bytes_exact
    strides = tensor.physical_strides
    if strides is None and tensor.layout.value == "row_major":
        strides = tuple(s * tensor.stride_elements for s in _default_contiguous_strides(tensor.shape))
    if strides is None or elem != int(elem):
        return {}
    dims = [(n, s) for n, s in zip(tensor.shape, strides) if n > 1 and s != 0]
    indexed = [name for name in access.indexed_axes if axes[name].extent > 1]
    if [axes[name].extent for name in indexed] != [n for n, _ in dims]:
        return {}
    # A packed prefix is a single dimension whenever its inner dimension is
    # fully inside the CTA, or its tile boundaries align between outer rows.
    projected = []
    for name, (extent, stride) in zip(indexed, dims):
        tile = min(extent, tiles.get(name, extent))
        if projected:
            rows, pitch, row_tile = projected[-1]
            if pitch == extent * stride and (tile == extent or (row_tile == 1 and extent % tile == 0)):
                projected[-1] = (rows * extent, stride, row_tile * tile)
                continue
        projected.append((extent, stride, tile))
    if len(projected) > 2:
        return {}
    row, column = [(1, 1, 1)] * (2 - len(projected)) + projected
    if row[1] == 1 and column[1] != 1:
        row, column = column, row
    rows, row_stride, row_tile = row
    columns, column_stride, column_tile = column
    if column_stride != 1 or (rows > 1 and row_stride < columns):
        return {}
    elem = int(elem)
    pitch = row_stride * elem
    distinct, per_cta = [], []
    for base in range(0, line, math.gcd(tensor.alignment_bytes, line)):
        distinct.append(_rectangle(rows, columns * elem, pitch, base, line))
        _, independent = _two_dimensional(rows, columns, row_tile, column_tile, 1, pitch, elem, elem, line, base)
        per_cta.append(independent * copies)
    repeated = [(touches - unique) * line for touches, unique in zip(per_cta, distinct)]
    return {
        "cache_line_bytes": line,
        "distinct_cache_lines_range": [min(distinct), max(distinct)],
        "sum_cta_distinct_line_touches_range": [min(per_cta), max(per_cta)],
        "full_line_cta_read_bytes_range": [min(per_cta) * line, max(per_cta) * line],
        "repeated_full_line_cta_bytes_range": [min(repeated), max(repeated)],
        "scope": "Distinct lines per CTA and operand, summed across CTAs. Full-line service depends on transfer granularity and L1 reuse.",
    }


def compute_stage_traffic(
    *,
    spec: KernelSpec,
    dag: AlgorithmicDAG,
    stage: StageNode,
    strategy: StrategyPoint,
    occ: OccupancyMetrics,
    profile: HardwareProfile,
    par_axes: List[AxisSpec],
    red_axes: List[AxisSpec],
    par_vol: int,
    red_vol: int,
    token_chunk_mult: int,
    split_merge_already_settled: bool,
    force_unfused_stages: bool = False,
    is_framework_body: bool = False,
    has_prev_compute_stage: bool = False,
    has_next_compute_stage: bool = False,
    packed_contraction: bool = False,
    replay_tiles=None,
    edge_copies=None,
) -> Tuple[StageTrafficStats, bool]:
    """统计单个计算阶段的 HBM 读写、8 MiB L2 命中流量、Shared 读写、原子更新数与 Split-K 合并开销。"""
    q = profile.quota
    mem_p = profile.memory
    comp_p = profile.compute

    tiles = strategy.tile_dict()
    res_map = strategy.residence_dict()
    axis_map = dag.axis_map()
    tmap = spec.tensor_map()

    l2_eff_bytes = q.l2_cache_total_bytes * 0.85
    layout_plan = resolve_stage_physical_traversal(
        spec=spec,
        stage=stage,
        par_axes=par_axes,
        red_axes=red_axes,
        l2_eff_bytes=l2_eff_bytes,
    )

    hbm_read_b = 0.0
    hbm_write_b = 0.0
    l2_only_b = 0.0
    smem_rw_b = 0.0
    smem_stage_load_b = 0.0
    atomic_updates = 0.0
    atomic_dtype = strategy.acc_dtype
    atomic_is_cas = False
    min_align_b = 128
    read_min_align_b = 128
    write_min_align_b = 128
    out_elem_b = max(1, int(round(strategy.acc_dtype.bytes_exact)))
    extra_launches = 0
    split_attention = None
    broadcast_reads = {} if packed_contraction else None
    operand_read_bytes = {}
    projected_address_ops = 0.0
    scalar_read_domains, scalar_wave_requests, dense_wave_requests = _column_read_requests(
        stage, tmap, par_axes, red_axes, strategy, q.wave_size) if not replay_tiles else ((), {}, {})
    gather = _gather_wave_geometry(stage, tmap, par_axes, red_axes, tiles, strategy, q)
    gather_hbm_read_bytes = 0.0
    online = dense_online_attention_detail(spec, stage, axis_map)
    if (online and len(dag.stages) == 1 and strategy.split_k > 1 and not is_framework_body
            and strategy.acc_dtype == DType.FP32 and strategy.reduction_policy == ReductionPolicy.SPLIT_K_DETERMINISTIC):
        split_attention = split_attention_layout(
            online, tiles.get(stage.active_axes[-2], online["value_width"]), strategy.split_k)
        split_attention.update(output_hbm_write_bytes=0.0, output_l2_write_bytes=0.0)

    if force_unfused_stages:
        ti_extra, ti_min_align, ti_broke_contig = _evaluate_stage_32bit_indexing_splits(
            spec=spec,
            stage=stage,
            par_axes=par_axes,
            red_axes=red_axes,
        )
        extra_launches += ti_extra
    else:
        ti_min_align, ti_broke_contig = None, False

    n_conc_blocks = min(occ.grid_blocks, q.cu_count * occ.blocks_per_cu_residency)

    if len(par_axes) >= 2:
        ax_m, ax_n = par_axes[-2], par_axes[-1]
        gm_cnt = math.ceil(ax_m.extent / max(1, tiles.get(ax_m.name, ax_m.extent)))
        gn_cnt = math.ceil(ax_n.extent / max(1, tiles.get(ax_n.name, ax_n.extent)))
        blocks_2d = max(1, gm_cnt * gn_cnt)
        conc_2d = min(blocks_2d, n_conc_blocks)
        u_m, u_n = count_swizzled_unique_2d(gm_cnt, gn_cnt, conc_2d, strategy.group_m)
    else:
        gm_cnt, gn_cnt, blocks_2d, conc_2d, u_m, u_n = 1, 1, 1, 1, 1, 1

    # 检查未融合参考路径下是否存在同阶段低比特压缩权重需先独立反量化落盘至全局显存
    unfused_dequant_scale_map: Dict[str, float] = {}
    if force_unfused_stages:
        for edge in dag.edges:
            if (
                edge.src_stage_id == stage.stage_id
                and edge.dst_stage_id == stage.stage_id
                and edge.compressed_dtype is not None
                and edge.compressed_dtype != edge.elem_dtype
            ):
                comp_elems = edge.elements_per_point * math.prod(
                    (axis_map[a].extent for a in edge.indexed_axes if a in axis_map),
                    start=1,
                )
                comp_raw_b = comp_elems * edge.compressed_dtype.bytes_exact
                dequant_full_b = comp_elems * edge.elem_dtype.bytes_exact
                if dequant_full_b <= l2_eff_bytes:
                    hbm_read_b += comp_raw_b
                    l2_only_b += dequant_full_b
                else:
                    hbm_read_b += comp_raw_b
                    hbm_write_b += dequant_full_b
                extra_launches += 1
                for acc_chk in stage.accesses:
                    t_chk = tmap.get(acc_chk.tensor_name)
                    if t_chk and t_chk.dtype == edge.compressed_dtype and "read" in acc_chk.access_mode:
                        unfused_dequant_scale_map[acc_chk.tensor_name] = edge.elem_dtype.bytes_exact

    # 预先汇总本阶段全部读取张量的联合唯一工作集字节数与跨块复用子集工作集字节数
    stage_unique_read_ws_bytes = 0.0
    reused_unique_read_ws_bytes = 0.0
    split_axis = stage.op_counts.tile_rescaling_axis if online else None
    total_stage_logical_bytes = 0.0
    l2_hot_ws_by_tensor: Dict[str, float] = {}
    for acc_pre in stage.accesses:
        t_pre = tmap.get(acc_pre.tensor_name)
        eb_pre = unfused_dequant_scale_map.get(
            acc_pre.tensor_name,
            acc_pre.bytes_per_point if acc_pre.bytes_per_point is not None else (
                t_pre.dtype.bytes_exact if t_pre else strategy.mul_dtype.bytes_exact
            ),
        )
        ue_pre, rep_pre = access_projection(acc_pre, axis_map, par_axes, tiles,
                                            split_axis=split_axis, splits=strategy.split_k, replay_tiles=replay_tiles)
        raw_ws_b = ue_pre * acc_pre.elements_per_point * eb_pre
        if t_pre is not None and "read" in acc_pre.access_mode and acc_pre.access_mode not in {"atomic_add", "atomic_cas"}:
            phys_cap_pre = t_pre.logical_bytes * (eb_pre / max(t_pre.dtype.bytes_exact, 0.5))
            if raw_ws_b > phys_cap_pre * 1.01 and phys_cap_pre > 0:
                if not acc_pre.is_indirect_gather:
                    rep_pre *= raw_ws_b / phys_cap_pre
                raw_ws_b = phys_cap_pre
        if t_pre is not None and t_pre.storage == StorageSpace.L2_HOT and acc_pre.access_mode not in {"atomic_add", "atomic_cas"}:
            w_mult_pre = token_chunk_mult if t_pre.role == "weight" else 1.0
            l2_hot_ws_by_tensor[t_pre.name] = max(l2_hot_ws_by_tensor.get(t_pre.name, 0.0), raw_ws_b * w_mult_pre)
        total_stage_logical_bytes += raw_ws_b * rep_pre
        if "read" in acc_pre.access_mode and acc_pre.access_mode not in {"atomic_add", "atomic_cas"}:
            stage_unique_read_ws_bytes += raw_ws_b
            if rep_pre > 1.01:
                reused_unique_read_ws_bytes += raw_ws_b
    stage_l2_hot_ws_bytes = sum(l2_hot_ws_by_tensor.values())

    for acc in stage.accesses:
        t_obj = tmap.get(acc.tensor_name)
        elem_b = unfused_dequant_scale_map.get(
            acc.tensor_name,
            acc.bytes_per_point if acc.bytes_per_point is not None else (
                t_obj.dtype.bytes_exact if t_obj else strategy.mul_dtype.bytes_exact
            ),
        )
        uniq_elems, rep_factor = access_projection(acc, axis_map, par_axes, tiles,
                                                   split_axis=split_axis, splits=strategy.split_k, replay_tiles=replay_tiles)
        uniq_bytes = uniq_elems * acc.elements_per_point * elem_b

        if t_obj is not None and "read" in acc.access_mode and acc.access_mode not in {"atomic_add", "atomic_cas"}:
            phys_cap_b = t_obj.logical_bytes * (elem_b / max(t_obj.dtype.bytes_exact, 0.5))
            if uniq_bytes > phys_cap_b * 1.01 and phys_cap_b > 0:
                if not acc.is_indirect_gather:
                    rep_factor *= uniq_bytes / phys_cap_b
                uniq_bytes = phys_cap_b

        if t_obj and "write" in acc.access_mode:
            out_elem_b = max(1, int(round(t_obj.dtype.bytes_exact)))

        if t_obj and (uniq_bytes * rep_factor >= 0.02 * max(1.0, total_stage_logical_bytes)):
            op_align = t_obj.alignment_bytes
            if layout_plan is not None:
                op_align = min(op_align, layout_plan.contig_align_bytes)
            else:
                phys_elem_b = unfused_dequant_scale_map.get(acc.tensor_name, t_obj.dtype.bytes_exact)
                op_align = min(op_align, tensor_row_stride_align_bytes(t_obj, phys_elem_b))
            min_align_b = min(min_align_b, op_align)
            if "read" in acc.access_mode:
                read_min_align_b = min(read_min_align_b, op_align)
            if "write" in acc.access_mode:
                write_min_align_b = min(write_min_align_b, op_align)

        halo_mult = 1.0
        if acc.halo_pad_per_tile > 0:
            for ax_n in acc.indexed_axes:
                if ax_n in axis_map and axis_map[ax_n].role == AxisRole.SPATIAL:
                    t_sp = max(1, tiles.get(ax_n, 16))
                    halo_mult *= (t_sp + 2.0 * acc.halo_pad_per_tile) / t_sp

        reread_mult = 1.0
        if acc.repeatable_on_reread and not force_unfused_stages:
            if any(res_map.get(e.edge_id) == ResidencePolicy.REREAD_SOURCE for e in dag.edges):
                reread_mult = 2.0

        weight_chunk_mult = token_chunk_mult if (t_obj and t_obj.role == "weight") else 1.0
        logical_req_bytes = uniq_bytes * rep_factor * halo_mult * reread_mult * weight_chunk_mult

        if acc.access_mode in {"atomic_add", "atomic_cas"}:
            atomic_updates += logical_req_bytes / max(elem_b, 1.0)
            if t_obj:
                atomic_dtype = t_obj.dtype
            if acc.access_mode == "atomic_cas":
                atomic_is_cas = True
            continue

        if "read" in acc.access_mode:
            initial_hbm_read, initial_l2_read = hbm_read_b, l2_only_b
            # access_projection already charges every CTA's read payload.
            # These are the corresponding address instructions. Dedicated
            # matrix and extracted lane mappings account for their own issue.
            omitted = [a for a in par_axes if a.name not in acc.indexed_axes and a.grid_parallel]
            if (omitted and t_obj and not stage.primitive_ids and not packed_contraction and not replay_tiles
                    and stage.kind in {StageKind.GATHER_SCATTER, StageKind.REDUCTION_LOOP, StageKind.SIMT_LOOP}
                    and not (layout_plan and layout_plan.extra_index_int_ops)):
                copies = math.prod(math.ceil(a.extent / tiles.get(a.name, a.extent)) for a in omitted)
                contiguous_packets = (acc.indexed_axes[-1:] == (par_axes[-1].name,)
                                      and _contiguous_last_dimension(t_obj))
                elements_per_address = max(1, strategy.vector_width_bytes // elem_b) if contiguous_packets else 1
                projected_address_ops += uniq_elems * copies / elements_per_address
            if t_obj is not None and t_obj.storage == StorageSpace.L2_HOT:
                op_hot_ws = uniq_bytes * weight_chunk_mult
                joint_hot_ws = max(op_hot_ws, stage_l2_hot_ws_bytes)
                if joint_hot_ws <= l2_eff_bytes:
                    l2_only_b += logical_req_bytes
                else:
                    l2_keep_frac = min(1.0, l2_eff_bytes / max(1.0, joint_hot_ws))
                    hbm_spill = min(
                        logical_req_bytes,
                        max(op_hot_ws * (1.0 - l2_keep_frac), logical_req_bytes * (1.0 - l2_keep_frac)),
                    )
                    hbm_read_b += hbm_spill
                    l2_only_b += max(0.0, logical_req_bytes - hbm_spill)
            else:
                cold_sector_overfetch = 1.0
                row_b_gather = (
                    (t_obj.shape[-1] * elem_b)
                    if (t_obj is not None and len(t_obj.shape) >= 2)
                    else elem_b
                )
                if acc.is_indirect_gather and t_obj is not None and uniq_bytes > l2_eff_bytes:
                    row_b = (
                        (t_obj.shape[-1] * t_obj.dtype.bytes_exact)
                        if len(t_obj.shape) >= 2
                        else t_obj.dtype.bytes_exact
                    )
                    if row_b < 32.0:
                        cold_sector_overfetch = min(4.0, 32.0 / max(1.0, row_b))

                prior_hbm_reads = hbm_read_b
                c_hot_gather = min(1.0, max(0.0, spec.dynamic_stats.atomic_hot_collision_ratio))
                if acc.is_indirect_gather and c_hot_gather > 0.0:
                    b_hot = max(1, spec.dynamic_stats.atomic_hot_buckets)
                    hot_bucket_b = min(uniq_bytes, float(b_hot) * row_b_gather)
                    hot_req = logical_req_bytes * c_hot_gather
                    cold_req = logical_req_bytes * (1.0 - c_hot_gather)
                    if hot_bucket_b <= l2_eff_bytes:
                        hbm_hot = min(hot_req, hot_bucket_b)
                    else:
                        hbm_hot = hot_req * (1.0 - 0.85 * (l2_eff_bytes / max(hot_bucket_b, 1.0)))
                    if uniq_bytes <= l2_eff_bytes:
                        hbm_cold = min(cold_req, max(0.0, uniq_bytes - hot_bucket_b))
                    else:
                        cold_span = max(1.0, uniq_bytes - hot_bucket_b)
                        uniq_cold_drawn = cold_span * (1.0 - math.exp(-cold_req / cold_span))
                        if cold_span <= l2_eff_bytes:
                            hbm_cold = uniq_cold_drawn
                        else:
                            l2_cold_keep = 0.85 * (l2_eff_bytes / cold_span)
                            hbm_cold = max(uniq_cold_drawn, cold_req * (1.0 - l2_cold_keep)) * cold_sector_overfetch
                    actual_hbm = min(logical_req_bytes * cold_sector_overfetch, hbm_hot + hbm_cold)
                    hbm_read_b += actual_hbm
                    l2_only_b += max(0.0, logical_req_bytes - min(logical_req_bytes, actual_hbm))
                elif acc.is_indirect_gather and spec.dynamic_stats.working_set_hot_bytes is not None:
                    hot_w = min(uniq_bytes, spec.dynamic_stats.working_set_hot_bytes)
                    hot_frac = 0.90
                    hot_req = logical_req_bytes * hot_frac
                    cold_req = logical_req_bytes * (1.0 - hot_frac)
                    if hot_w <= l2_eff_bytes:
                        hbm_hot = min(hot_req, hot_w)
                    else:
                        hbm_hot = hot_req * (1.0 - 0.85 * (l2_eff_bytes / max(hot_w, 1.0)))
                    if uniq_bytes <= l2_eff_bytes:
                        hbm_cold = min(cold_req, max(0.0, uniq_bytes - hot_w))
                    else:
                        hbm_cold = cold_req * cold_sector_overfetch
                    actual_hbm = min(logical_req_bytes * cold_sector_overfetch, hbm_hot + hbm_cold)
                    hbm_read_b += actual_hbm
                    l2_only_b += max(0.0, logical_req_bytes - min(logical_req_bytes, actual_hbm))
                elif rep_factor * reread_mult <= 1.01:
                    hbm_read_b += logical_req_bytes
                elif reread_mult > 1.01 and rep_factor <= 1.01:
                    conc_ws = stage_unique_read_ws_bytes * min(1.0, n_conc_blocks / float(max(1, occ.grid_blocks)))
                    if conc_ws <= l2_eff_bytes:
                        reread_l2_hit = 1.0
                    else:
                        reread_l2_hit = max(0.0, (l2_eff_bytes / conc_ws) ** 4)
                    first_pass_b = uniq_bytes * halo_mult * weight_chunk_mult
                    second_pass_b = max(0.0, logical_req_bytes - first_pass_b)
                    actual_hbm = first_pass_b + second_pass_b * (1.0 - reread_l2_hit)
                    hbm_read_b += actual_hbm
                    l2_only_b += max(0.0, logical_req_bytes - actual_hbm)
                elif stage_unique_read_ws_bytes <= l2_eff_bytes or (
                    rep_factor > 1.01 and reused_unique_read_ws_bytes <= l2_eff_bytes * 0.75
                ):
                    cold_b = min(logical_req_bytes, uniq_bytes * weight_chunk_mult)
                    hbm_read_b += cold_b
                    l2_only_b += max(0.0, logical_req_bytes - cold_b)
                elif len(par_axes) >= 2 and rep_factor > 1.0:
                    ax_m, ax_n = par_axes[-2], par_axes[-1]
                    tm = max(1, tiles.get(ax_m.name, ax_m.extent))
                    tn = max(1, tiles.get(ax_n.name, ax_n.extent))
                    bk_tile = max(1, tiles.get(red_axes[0].name, red_axes[0].extent)) if red_axes else 1
                    gm_eff = max(1, min(strategy.group_m, gm_cnt))
                    k_win = min(red_vol, bk_tile * 4)
                    slice_div = 1
                    for ax_out in par_axes[:-2]:
                        if ax_out.name in acc.indexed_axes:
                            t_out = max(1, tiles.get(ax_out.name, ax_out.extent))
                            slice_div *= math.ceil(ax_out.extent / t_out)
                    uniq_bytes_slice = uniq_bytes / float(max(1, slice_div))
                    strip_a_full = (tm / float(max(1, ax_m.extent))) * uniq_bytes_slice
                    strip_b_full = (tn / float(max(1, ax_n.extent))) * uniq_bytes_slice

                    if ax_m.name in acc.indexed_axes and ax_n.name not in acc.indexed_axes:
                        active_slices_a = max(1.0, n_conc_blocks / float(max(1, blocks_2d)))
                        if gm_eff > 1 or occ.residency_waves_on_busiest_cu <= 1:
                            inst_ws_a = active_slices_a * (u_m * tm + u_n * tn) * k_win * elem_b + (
                                gm_eff - 1
                            ) * strip_a_full * 0.35
                            wave_fit_a = min(1.0, l2_eff_bytes / max(inst_ws_a, 1.0))
                            share_deg = max(1.0, (conc_2d / float(max(1, u_m))) * wave_fit_a)
                        else:
                            k_drift = min(
                                red_vol,
                                max(
                                    k_win,
                                    int(round(0.035 * red_vol * math.sqrt(max(1, occ.residency_waves_on_busiest_cu - 1)))),
                                ),
                            )
                            inst_ws_a = active_slices_a * (u_m * tm + u_n * tn) * k_drift * elem_b
                            wave_fit_a = min(1.0, l2_eff_bytes / max(inst_ws_a, 1.0))
                            share_deg = 1.0 + max(0.0, (float(conc_2d) / float(max(1, u_m))) - 1.0) * (wave_fit_a ** 2)
                    elif ax_n.name in acc.indexed_axes and ax_m.name not in acc.indexed_axes:
                        if gn_cnt == 1:
                            active_slices = max(1, math.ceil(n_conc_blocks / float(max(1, blocks_2d))))
                            inst_ws_b = active_slices * u_n * tn * k_win * elem_b * 2.0
                            wave_fit_b = min(1.0, l2_eff_bytes / max(inst_ws_b, 1.0))
                            share_deg = max(1.0, float(conc_2d) * wave_fit_b)
                        elif gm_eff > 1 or blocks_2d <= n_conc_blocks:
                            inst_ws_b = (u_m * tm + u_n * tn) * k_win * elem_b + (
                                0.0 if blocks_2d <= n_conc_blocks else strip_b_full * 0.35
                            )
                            wave_fit_b = min(1.0, l2_eff_bytes / max(inst_ws_b, 1.0))
                            share_deg = max(1.0, max(float(gm_eff), conc_2d / float(max(1, u_n))) * wave_fit_b)
                        else:
                            row_sweep_ws = gn_cnt * strip_b_full * 0.85
                            if row_sweep_ws <= l2_eff_bytes:
                                share_deg = max(1.0, float(conc_2d) / float(max(1, u_n)))
                            else:
                                l2_survive = (l2_eff_bytes / row_sweep_ws) ** 2
                                share_deg = 1.0 + max(0.0, (float(conc_2d) / float(max(1, u_n)) - 1.0)) * l2_survive
                    else:
                        reused_ws = (
                            reused_unique_read_ws_bytes
                            if reused_unique_read_ws_bytes > 0
                            else stage_unique_read_ws_bytes
                        )
                        first_bcast_pos = next(
                            (
                                idx_p
                                for idx_p, pax in enumerate(par_axes)
                                if pax.extent > 1 and pax.name not in acc.indexed_axes
                            ),
                            len(par_axes),
                        )
                        outer_tiles = math.prod(
                            (
                                math.ceil(pax.extent / max(1, tiles.get(pax.name, pax.extent)))
                                for pax in par_axes[:first_bcast_pos]
                                if pax.name in acc.indexed_axes
                            ),
                            start=1,
                        )
                        if outer_tiles > 1:
                            blks_per_outer = max(1.0, occ.grid_blocks / float(outer_tiles))
                            conc_outer = min(float(outer_tiles), max(1.0, n_conc_blocks / blks_per_outer))
                            reused_ws = reused_ws * (conc_outer / float(outer_tiles))
                        share_deg = max(1.0, rep_factor * min(1.0, l2_eff_bytes / max(reused_ws, 1.0)))

                    actual_hbm = uniq_bytes * max(1.0, rep_factor / share_deg) * halo_mult * weight_chunk_mult
                    actual_hbm = min(logical_req_bytes, actual_hbm)
                    hbm_read_b += actual_hbm
                    l2_only_b += max(0.0, logical_req_bytes - actual_hbm)
                else:
                    reused_ws = (
                        reused_unique_read_ws_bytes
                        if reused_unique_read_ws_bytes > 0
                        else stage_unique_read_ws_bytes
                    )
                    l2_hit = min(0.95, l2_eff_bytes / max(reused_ws, 1.0))
                    actual_hbm = max(uniq_bytes, logical_req_bytes * (1.0 - l2_hit * 0.85))
                    hbm_read_b += actual_hbm
                    l2_only_b += max(0.0, logical_req_bytes - actual_hbm)

                matrix_b_panel = (stage.kind == StageKind.MMA_LOOP and stage.op_counts.tile_rescaling_unit is None
                                  and acc.can_stage_in_smem and len(par_axes) >= 2 and bool(red_axes)
                                  and par_axes[-1].name in acc.indexed_axes and par_axes[-2].name not in acc.indexed_axes
                                  and all(axis.name in acc.indexed_axes for axis in red_axes) and rep_factor > 1)
                if matrix_b_panel:
                    m_axis, n_axis = par_axes[-2:]
                    tm, tn = tiles.get(m_axis.name, m_axis.extent), tiles.get(n_axis.name, n_axis.extent)
                    concurrent_slices = max(1.0, n_conc_blocks / blocks_2d)
                    sweep = concurrent_slices * (min(m_axis.extent, u_m * tm) + min(n_axis.extent, u_n * tn))
                    sweep *= math.ceil(red_vol / max(1, strategy.split_k)) * elem_b
                    mode = spec.tags.get("matrix_panel_reuse", "independent")
                    initial = _matrix_panel_hbm_bytes(
                        min(logical_req_bytes, uniq_bytes * halo_mult * weight_chunk_mult), logical_req_bytes,
                        conc_2d / max(1, u_n), sweep, l2_eff_bytes, mode,
                    )
                    # The first resident cohort enters an empty cache together. Later
                    # CTAs replace retiring blocks in launch order. Their reuse follows
                    # the grouped strip traversal estimated above, with a prefilled L2.
                    first_cohort_share = min(1.0, n_conc_blocks / max(1, occ.grid_blocks))
                    fraction = first_cohort_share if mode == "independent" else 1.0
                    shift = fraction * (initial - (hbm_read_b - prior_hbm_reads))
                    hbm_read_b += shift
                    l2_only_b -= shift

            read_hbm, read_l2 = hbm_read_b - initial_hbm_read, l2_only_b - initial_l2_read
            previous_hbm, previous_l2 = operand_read_bytes.get(acc.tensor_name, (0.0, 0.0))
            operand_read_bytes[acc.tensor_name] = (previous_hbm + read_hbm, previous_l2 + read_l2)
            if gather and acc.is_indirect_gather:
                gather_hbm_read_bytes = read_hbm
            if (packed_contraction and t_obj and par_axes and par_axes[-1].name not in acc.indexed_axes
                    and not acc.grouped_axes and not acc.is_indirect_gather and acc.elements_per_point == 1):
                copies = math.prod(math.ceil(axis.extent / tiles.get(axis.name, axis.extent))
                                   for axis in par_axes if axis.name not in acc.indexed_axes)
                broadcast_reads[acc.tensor_name] = {
                    "cta_copies": copies, "unique_payload_bytes": uniq_bytes,
                    "requested_payload_bytes": logical_req_bytes,
                    "modeled_hbm_read_bytes": read_hbm,
                    "modeled_l2_hit_bytes": read_l2,
                    **_broadcast_line_footprint(t_obj, acc, axis_map, tiles, copies, q.cache_line_bytes),
                }

            # The dense online schedule holds Q in registers and streams only
            # the two KV operands through its cooperative shared panels.
            stream_operand = not online or any(acc is operand for operand in stage.accesses[1:3])
            if stream_operand and acc.can_stage_in_smem and strategy.movement_engine in {
                MovementEngine.LDG_STS,
                MovementEngine.BSM_DIRECT,
                MovementEngine.TMA_BULK,
            }:
                smem_stage_load_b += logical_req_bytes
                if len(par_axes) >= 2:
                    tm_s = max(1, tiles.get(par_axes[-2].name, 16))
                    tn_s = max(1, tiles.get(par_axes[-1].name, 16))
                    w_cnt = max(1, strategy.block_threads // q.wave_size)
                    if stage.kind == StageKind.SIMT_LOOP:
                        thr_side = max(1.0, math.sqrt(float(strategy.block_threads)))
                        sub_m = max(1.0, tm_s / thr_side)
                        sub_n = max(1.0, tn_s / thr_side)
                        if par_axes[-2].name in acc.indexed_axes and par_axes[-1].name not in acc.indexed_axes:
                            read_amp = (w_cnt * q.wave_size * sub_m) / float(tm_s)
                        elif par_axes[-1].name in acc.indexed_axes and par_axes[-2].name not in acc.indexed_axes:
                            read_amp = (w_cnt * q.wave_size * sub_n) / float(tn_s)
                        else:
                            read_amp = 1.0
                    else:
                        sub_area = max(1.0, (tm_s * tn_s) / float(w_cnt))
                        wm_s = max(1.0, min(float(tm_s), math.sqrt(sub_area)))
                        wn_s = max(1.0, sub_area / wm_s)
                        if par_axes[-2].name in acc.indexed_axes and par_axes[-1].name not in acc.indexed_axes:
                            read_amp = (w_cnt * wm_s) / float(tm_s)
                        elif par_axes[-1].name in acc.indexed_axes and par_axes[-2].name not in acc.indexed_axes:
                            read_amp = (w_cnt * wn_s) / float(tn_s)
                        else:
                            read_amp = 1.0
                    smem_fill_mult = 0.0 if strategy.movement_engine == MovementEngine.BSM_DIRECT else 1.0
                    smem_rw_b += logical_req_bytes * (smem_fill_mult + read_amp)
                else:
                    smem_fill_mult = 0.0 if strategy.movement_engine == MovementEngine.BSM_DIRECT else 1.0
                    smem_rw_b += logical_req_bytes * (smem_fill_mult + 1.0)

        if "write" in acc.access_mode:
            previous_hbm_write, previous_l2 = hbm_write_b, l2_only_b
            w_req_b = uniq_bytes * weight_chunk_mult
            if t_obj is not None and t_obj.storage == StorageSpace.L2_HOT:
                joint_hot_ws_w = max(w_req_b, stage_l2_hot_ws_bytes)
                if joint_hot_ws_w <= l2_eff_bytes:
                    l2_only_b += w_req_b
                else:
                    l2_keep_w = min(1.0, l2_eff_bytes / max(1.0, joint_hot_ws_w))
                    l2_w = w_req_b * l2_keep_w
                    l2_only_b += l2_w
                    hbm_write_b += max(0.0, w_req_b - l2_w)
            else:
                hbm_write_b += w_req_b
            if split_attention:
                # The final value belongs to the second launch. Preserve its
                # storage placement and remove that store from the partial CTA.
                split_attention["output_hbm_write_bytes"] += hbm_write_b - previous_hbm_write
                split_attention["output_l2_write_bytes"] += l2_only_b - previous_l2
                hbm_write_b, l2_only_b = previous_hbm_write, previous_l2

    if online:
        # QK producers publish scores to the shared tile for the softmax/PV
        # consumers. Each independent value stripe performs this exchange.
        stripes = math.ceil(online["value_width"] / tiles[stage.active_axes[-2]])
        scores = par_vol * red_vol * stage.op_counts.per_iter_ops["sfu_exp2"]
        smem_rw_b += 2 * scores * stripes * strategy.acc_dtype.bytes_exact

    # 计入与当前阶段相连的中间边 (TensorEdge) 落盘或片上交换流量
    has_explicit_out_edge = False
    has_explicit_in_edge = False
    edge_read_stride = edge_write_stride = 1
    input_accesses = {a.tensor_name for a in stage.accesses if "read" in a.access_mode}
    direct_stores = {a.tensor_name for a in stage.accesses if "write" in a.access_mode}
    returned_stores = spec.tags.get("materialized_edge_stores", {})
    for edge in dag.edges:
        r_pol = res_map.get(edge.edge_id)
        if (
            force_unfused_stages
            and edge.src_stage_id != edge.dst_stage_id
            and ResidencePolicy.MATERIALIZE_GLOBAL in edge.allowed_residences
        ):
            r_pol = ResidencePolicy.MATERIALIZE_GLOBAL
        edge_elems = edge.elements_per_point * math.prod(
            (axis_map[a].extent for a in edge.indexed_axes if a in axis_map),
            start=1,
        )
        edge_bytes = edge_elems * edge.elem_dtype.bytes_exact
        if edge.src_stage_id == stage.stage_id and edge.dst_stage_id != stage.stage_id:
            has_explicit_out_edge = True
        if edge.dst_stage_id == stage.stage_id and edge.src_stage_id != stage.stage_id:
            has_explicit_in_edge = True

        if r_pol == ResidencePolicy.MATERIALIZE_GLOBAL:
            reads = edge.dst_stage_id == stage.stage_id
            writes = edge.src_stage_id == stage.stage_id
            layout = edge.consumer_layout if reads else edge.producer_layout if writes else None
            if layout:
                shape, strides, alignment = layout
                for extent, step in zip(shape, strides):
                    if extent > 1 and abs(step) > 1:
                        alignment = math.gcd(alignment, int(round(abs(step)*edge.elem_dtype.bytes_exact)))
                stride = max(1, abs(strides[-1])) if strides else 1
                if reads and stage.kind == StageKind.MMA_LOOP:
                    # A cooperative panel can load along either physical matrix
                    # dimension. CTA batch axes select matrices and do not set
                    # the per-lane transaction stride.
                    adjacent = [abs(s) for extent, s in zip(shape[-2:], strides[-2:]) if extent > 1 and s]
                    stride = min(adjacent, default=stride)
                min_align_b = min(min_align_b, alignment)
                if reads:
                    read_min_align_b = min(read_min_align_b, alignment)
                    edge_read_stride = max(edge_read_stride, stride)
                if writes:
                    write_min_align_b = min(write_min_align_b, alignment)
                    edge_write_stride = max(edge_write_stride, stride)
                    out_elem_b = max(1, int(round(edge.elem_dtype.bytes_exact)))
            if edge.src_stage_id == stage.stage_id:
                # A returned buffer may also feed a later materialized edge.
                # Its explicit producer store already paid for these bytes.
                if returned_stores.get(edge.edge_id) in direct_stores:
                    continue
                if edge_bytes <= l2_eff_bytes:
                    l2_only_b += edge_bytes
                else:
                    hbm_write_b += edge_bytes
            elif edge.dst_stage_id == stage.stage_id and edge.edge_id not in input_accesses:
                read_bytes = edge_bytes * (edge_copies or {}).get(edge.edge_id, 1)
                if edge_bytes <= l2_eff_bytes:
                    l2_only_b += read_bytes
                else:
                    hbm_read_b += read_bytes
        elif r_pol in {ResidencePolicy.SMEM_TILE, ResidencePolicy.SMEM_COMPRESSED}:
            dt_b = (
                edge.compressed_dtype.bytes_exact
                if (r_pol == ResidencePolicy.SMEM_COMPRESSED and edge.compressed_dtype)
                else edge.elem_dtype.bytes_exact
            )
            if edge.src_stage_id == stage.stage_id or edge.dst_stage_id == stage.stage_id:
                smem_rw_b += edge_elems * dt_b * (edge_copies or {}).get(edge.edge_id, 1)

    # 未融合逐阶段参考路径下，若相邻计算阶段隐式通过寄存器衔接（无显式写全局），需补齐中间张量全局物化读写
    if force_unfused_stages:
        has_direct_write = any("write" in a.access_mode or "atomic" in a.access_mode for a in stage.accesses)
        has_full_direct_read = any(
            "read" in a.access_mode and all(pa.name in a.indexed_axes for pa in par_axes)
            for a in stage.accesses
        )
        implicit_mid_b = par_vol * max(2.0, strategy.mul_dtype.bytes_exact)
        if has_next_compute_stage and not has_explicit_out_edge and not has_direct_write:
            if implicit_mid_b <= l2_eff_bytes:
                l2_only_b += implicit_mid_b
            else:
                hbm_write_b += implicit_mid_b
        if has_prev_compute_stage and not has_explicit_in_edge and not has_full_direct_read:
            if implicit_mid_b <= l2_eff_bytes:
                l2_only_b += implicit_mid_b
            else:
                hbm_read_b += implicit_mid_b

    # 计入 Split-K 二阶段局部状态写出 + 合并核读取流量与额外核启动
    split_merge_us = 0.0
    settled_now = split_merge_already_settled
    if split_attention:
        # Each split publishes one state. Follow the existing materialized-edge
        # cache budget for a consecutive producer/consumer launch pair.
        workspace = split_attention["workspace_bytes"]
        partial_l2 = workspace if workspace <= l2_eff_bytes else 0
        partial_hbm = workspace - partial_l2
        hbm_write_b += partial_hbm
        l2_only_b += partial_l2
        split_attention.update(partial_hbm_bytes=partial_hbm, partial_l2_bytes=partial_l2,
                               output_element_bytes=out_elem_b)
        out_elem_b = int(DType.FP32.bytes_exact)
        settled_now = True
        extra_launches += 1
    elif (
        not split_merge_already_settled
        and not spec.tags.get("separate_split_k_reduction")
        and strategy.reduction_policy == ReductionPolicy.SPLIT_K_DETERMINISTIC
        and strategy.split_k > 1
        and red_vol > 1
        and stage.kind in {StageKind.REDUCTION_LOOP, StageKind.MMA_LOOP, StageKind.GATHER_SCATTER}
    ):
        settled_now = True
        partial_elems = par_vol * strategy.split_k
        is_indexed = any(
            tmap[a.tensor_name].dtype == DType.INT64
            for a in stage.accesses
            if "write" in a.access_mode and a.tensor_name in tmap
        )
        elem_state_bytes = (strategy.acc_dtype.bytes_exact + 8.0) if is_indexed else strategy.acc_dtype.bytes_exact
        stat_extra = 2.0 if "sfu_exp2" in stage.op_counts.per_iter_ops else 0.0
        partial_bytes = (partial_elems * elem_state_bytes) + (
            (par_vol / max(1, par_axes[-1].extent if par_axes else 1)) * strategy.split_k * stat_extra * 4.0
        )
        if partial_bytes <= l2_eff_bytes:
            merge_bw = mem_p.l2_hot_read_bw_gbs * 0.75
            l2_only_b += partial_bytes * 2.0
        else:
            over_ratio = min(1.0, (partial_bytes - l2_eff_bytes) / partial_bytes)
            merge_bw = mem_p.hbm_peak_bw_2r1w_vec4_gbs * 0.72 * (1.0 - 0.35 * over_ratio)
            hbm_write_b += partial_bytes
            hbm_read_b += partial_bytes
        out_elem_bytes = 8.0 if is_indexed else strategy.acc_dtype.bytes_exact
        merge_xfer_us = (partial_bytes * 2.0 + par_vol * out_elem_bytes) / (merge_bw * 1e9) * 1e6
        merge_comp_us = (partial_elems * 4.0) / (comp_p.units["vfma_f32"].peak_rate_tops_burst * 1e12) * 1e6
        if is_framework_body and stage.kind == StageKind.REDUCTION_LOOP:
            # 单核内跨块归约：写入局部结果后执行全局写刷回栅栏、原子信号量计数与末块二次共享内存树形合并
            t_fence_us = profile.atomics.fence_4writes_us_104x64r / 64.0
            sem_ret = max(
                0.1,
                profile.atomics.scope_order_retention_lut.get("gpu__acq_rel", 0.6218)
                * profile.atomics.return_value_retention_ratio,
            )
            sem_rt_us = (mem_p.l2_hit_latency_ns * 1e-3) / sem_ret
            t_sem_sync_us = sem_rt_us * (
                4.0 + 1.5 * math.log2(max(2, strategy.split_k)) + 2.5 * math.log2(max(1, par_vol))
            )
            t_phase2_red_us = (
                18.0 * mem_p.l2_hit_latency_ns * 1e-3
                + 3.0 * mem_p.hbm_zero_load_latency_ns * 1e-3
                + merge_xfer_us
                + merge_comp_us
            )
            split_merge_us = t_fence_us + t_sem_sync_us + t_phase2_red_us
        elif stage.kind == StageKind.REDUCTION_LOOP:
            # 二阶段确定性合并独立内核：第二核设备启动开销由 dispatch 项计入，此处计 Stage-2 核体成本
            extra_launches += 1
            stage2_grid = max(1, par_vol)
            stage2_blk = min(256, max(q.wave_size, 1 << (max(1, strategy.split_k) - 1).bit_length()))
            stage2_env = float(profile.native_activity_envelope(stage2_blk, stage2_grid)["estimate_us"])
            rounds = math.ceil(math.log2(max(2, strategy.split_k)))
            shfl_spec = comp_p.units.get("shfl")
            clk_ghz_burst = q.active_clock_mhz_burst * 1e-3
            shfl_hop_us = (
                (shfl_spec.true_latency_ticks / (clk_ghz_burst * 1e3))
                if (shfl_spec and clk_ghz_burst > 0)
                else 0.015
            )
            tree_passes = 2.0 if is_indexed else 1.0
            inter_wave_us = (2.0 * mem_p.l2_hit_latency_ns * 1e-3) if stage2_blk > q.wave_size else 0.0
            stage2_tree_us = rounds * tree_passes * shfl_hop_us + inter_wave_us
            stage2_cold_us = (3.0 if is_indexed else 2.0) * (mem_p.l2_hit_latency_ns * 1e-3)
            split_merge_us = stage2_env + stage2_tree_us + stage2_cold_us + merge_xfer_us + merge_comp_us
        else:
            split_merge_us = q.launch_overhead_device_us + merge_xfer_us + merge_comp_us

    if ti_min_align is not None:
        min_align_b = min(min_align_b, ti_min_align)
        read_min_align_b = min(read_min_align_b, ti_min_align)
        write_min_align_b = min(write_min_align_b, ti_min_align)

    has_row_stride_unaligned_read = (
        read_min_align_b < strategy.vector_width_bytes
        and any(
            "read" in a.access_mode
            and a.tensor_name in tmap
            and tmap[a.tensor_name].alignment_bytes >= 16
            and len(tmap[a.tensor_name].shape) >= 2
            for a in stage.accesses
        )
    )
    if ti_broke_contig:
        stage_vec_b: Optional[int] = min(4, out_elem_b, min_align_b)
    elif layout_plan is not None and layout_plan.forced_vec_bytes is not None:
        stage_vec_b = layout_plan.forced_vec_bytes
    elif stage.kind in {StageKind.MMA_LOOP, StageKind.REDUCTION_LOOP} and has_row_stride_unaligned_read:
        stage_vec_b = min(strategy.vector_width_bytes, read_min_align_b)
    elif min_align_b in {1, 2} and min_align_b < strategy.vector_width_bytes:
        stage_vec_b = min_align_b
    else:
        stage_vec_b = None
    if strategy.linear_vector_elements:
        # Direct packs step through the allocation, so the original row stride
        # no longer constrains alignment or incurs coordinate reconstruction.
        dense_reads = [tmap[a.tensor_name] for a in stage.accesses if a.access_mode == "read"
                       and tmap[a.tensor_name].num_elements > 1]
        read_min_align_b = min(t.alignment_bytes for t in dense_reads)
        write_min_align_b = min(tmap[a.tensor_name].alignment_bytes for a in stage.accesses if a.access_mode == "write")
        min_align_b = min(read_min_align_b, write_min_align_b)
        stage_vec_b = int(strategy.linear_vector_elements * out_elem_b)
        if layout_plan:
            layout_plan = replace(layout_plan, extra_index_int_ops=0.0)
    stats = StageTrafficStats(
        hbm_read_bytes=hbm_read_b,
        hbm_write_bytes=hbm_write_b,
        l2_only_bytes=l2_only_b,
        smem_rw_bytes=smem_rw_b,
        smem_stage_load_bytes=smem_stage_load_b,
        atomic_updates=atomic_updates,
        atomic_dtype=atomic_dtype,
        atomic_is_cas=atomic_is_cas,
        min_align_bytes=min_align_b,
        split_merge_us=split_merge_us,
        extra_kernel_launches=extra_launches,
        stage_vec_bytes=stage_vec_b,
        layout_plan=layout_plan,
        read_min_align_bytes=read_min_align_b,
        materialized_read_stride=edge_read_stride,
        materialized_write_stride=edge_write_stride,
        write_min_align_bytes=write_min_align_b,
        out_elem_bytes=out_elem_b,
        split_attention=split_attention,
        broadcast_reads=broadcast_reads or None,
        operand_read_bytes=operand_read_bytes,
        projected_address_ops=projected_address_ops,
        scalar_read_domains=tuple(sorted(scalar_read_domains)),
        scalar_wave_requests=scalar_wave_requests,
        dense_wave_requests=dense_wave_requests,
        gather_wave_requests=gather.requests if gather else None,
        gather_sector_factor=gather.sector_factor if gather else 1.0,
        gather_hbm_read_bytes=gather_hbm_read_bytes,
        gather_shuffle_slots=gather.shuffle_slots if gather else 0,
        gather_redundant_fold_slots=gather.redundant_fold_slots if gather else 0,
        indirect_row_addresses=gather.row_addresses if gather else 0,
    )
    return stats, settled_now

