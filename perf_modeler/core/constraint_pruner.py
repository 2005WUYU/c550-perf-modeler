"""条件 1：容量、硬件对齐、底层指令可用性、数值精度与一致性硬淘汰谓词 C_valid(sigma)。

所有被淘汰的非法配置均返回明确的违规代码与硬件机制说明，杜绝松散物理下界误选出无法编译、
触发死锁、破坏精度契约或导致硬件静默算错的配置。
"""

import math
from dataclasses import replace
from typing import Optional, Tuple

from .matrix_inputs import bind_materialized_matrix_inputs
from .attention_work import (
    dense_online_attention_detail, explicit_online_exchange_bytes, online_attention_detail, online_tile_storage,
)
from .split_attention import split_attention_layout
from .column_contraction import column_contractions
from . import tiled_transpose
from . import shared_dot
from .materialized_launches import local_resources, serial_compute_groups
from .pull_pointwise_service import (
    DAG_ID as PULL_DAG_ID,
    pull_pointwise_grid_blocks,
    pull_pointwise_live_registers,
)

from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    KernelSpec,
    OccupancyMetrics,
    StageNode,
    StrategyPoint,
)
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import (
    AxisRole,
    CommOrderPolicy,
    DType,
    MovementEngine,
    ReductionPolicy,
    ResidencePolicy,
    StageKind,
    StorageSpace,
    SwizzleMode,
    ValueDomain,
    WaitPolicy,
    WaveRoleMode,
)
from .row_reduction import row_primitive
from .row_topk_service import row_group_lanes
from .mapped_row_service import register_stream_program, register_stream_values
from .row_gather import streams_gather_into_sum
from .serial_reduction import serial_lane_packet
from .stage_graph import (
    compute_stage_grid_blocks as _compute_stage_grid_blocks_impl,
    is_stage_standalone_kernel,
    resolve_stage_axes,
)


from .memory_traffic import tensor_row_stride_align_bytes


def _align_up(val: int, gran: int) -> int:
    if val <= 0:
        return 0
    return ((val + gran - 1) // gran) * gran


def compute_stage_grid_blocks(
    dag: AlgorithmicDAG,
    stage: StageNode,
    strategy: StrategyPoint,
    force_unfused_stages: bool = False,
) -> int:
    """根据单个计算子阶段的活跃并行轴与分块尺寸计算该阶段的线程块网格规模。"""
    return _compute_stage_grid_blocks_impl(dag, stage, strategy, force_unfused_stages)


def compute_grid_blocks(dag: AlgorithmicDAG, strategy: StrategyPoint) -> int:
    """计算全图主网格线程块数 G(sigma)（对多阶段异构轴图取各计算子阶段网格峰值，消除无关阶段轴误乘）。"""
    comp_stages = [
        st for st in dag.stages
        if st.kind not in {StageKind.COLLECTIVE_COMM, StageKind.P2P_RDMA, StageKind.DMA_COPY}
        and st.active_axes
    ]
    if comp_stages:
        mma_or_red = [
            st for st in comp_stages
            if st.kind in {StageKind.MMA_LOOP, StageKind.REDUCTION_LOOP}
        ]
        target_stages = mma_or_red if mma_or_red else comp_stages
        return max(compute_stage_grid_blocks(dag, st, strategy, False) for st in target_stages)

    tiles = strategy.tile_dict()
    grid = 1
    has_non_red = False
    for ax in dag.axes:
        if ax.role != AxisRole.REDUCTION and ax.grid_parallel:
            has_non_red = True
            t = max(1, tiles.get(ax.name, ax.extent))
            grid *= math.ceil(ax.extent / t)

    if not has_non_red:
        grid = 1

    if strategy.reduction_policy == ReductionPolicy.SPLIT_K_DETERMINISTIC and strategy.split_k > 1:
        grid *= strategy.split_k

    return max(1, grid)


def _residency_limits(strategy, profile, smem_bytes, live_regs):
    """CUs allocate registers by wave and shared storage in aligned CTA segments."""
    q = profile.quota
    waves = math.ceil(strategy.block_threads / q.wave_size)
    granularity = q.register_alloc_granularity
    if strategy.block_threads == 256 and q.register_alloc_granularity_256thr:
        granularity = q.register_alloc_granularity_256thr
    allocated = min(q.max_registers_per_thread, max(4, _align_up(live_regs, granularity)))
    limits = [(q.registers_per_cu // (allocated * waves * q.wave_size), 0, "registers"),
              (q.max_waves_per_cu // waves, 2, "warps_per_cu"),
              (q.max_blocks_per_cu, 3, "blocks_per_cu")]
    if smem_bytes:
        shared_blocks = q.shared_mem_per_cu_bytes // _align_up(smem_bytes, q.shared_alloc_granularity_bytes)
        if q.shared_gt_half_locks_1blk and smem_bytes > q.shared_mem_per_cu_bytes // 2:
            shared_blocks = 1
        limits.append((shared_blocks, 1, "shared_memory"))
    blocks, _, limiting = min(limits)
    return blocks, allocated, limiting


def _independent_stage_resources(spec, dag, stage, strategy, profile, packet=None):
    """A separate kernel sees its own operands, row fragments and CTA-local scratch."""
    local = strategy.for_stage(stage.stage_id)
    axes = set(stage.active_axes)
    self_edges = [e for e in dag.edges if e.src_stage_id == e.dst_stage_id == stage.stage_id]
    local_dag = replace(dag, stages=[stage], axes=[a for a in dag.axes if a.name in axes], edges=self_edges)
    # A materialized producer may feed many consumers. Its intermediate is one
    # buffer in this kernel, even when several graph edges reference it.
    external_inputs = {e.src_stage_id for e in dag.edges if e.dst_stage_id == stage.stage_id
                       and e.src_stage_id != stage.stage_id and e.edge_id not in {a.tensor_name for a in stage.accesses}}
    stores_intermediate = any(e.src_stage_id == stage.stage_id and e.dst_stage_id != stage.stage_id for e in dag.edges)
    operand_count = len({a.tensor_name for a in stage.accesses}) + len(external_inputs)
    if stores_intermediate and not any('write' in a.access_mode for a in stage.accesses):
        operand_count += 1
    smem = estimate_shared_mem_bytes(spec, local_dag, local, profile)
    live = estimate_live_registers_per_thread(spec, local_dag, local, profile, operand_count=operand_count,
                                              stage_packet=packet)
    # A streaming reduction owns a partial accumulator per active lane. Explicit
    # retained fragments are counted separately by the register estimator.
    if stage.kind == StageKind.REDUCTION_LOOP and local.reduction_policy != ReductionPolicy.WAVE_PER_ROW:
        live += math.ceil(local.acc_dtype.bytes_exact / 4)
    return smem, live


def derive_stage_occupancy(
    dag: AlgorithmicDAG,
    stage: StageNode,
    strategy: StrategyPoint,
    base_occ: OccupancyMetrics,
    profile: HardwareProfile,
    force_unfused_stages: bool = False,
    *, spec: KernelSpec, launch_grid_blocks: Optional[int] = None,
) -> OccupancyMetrics:
    """当多阶段算子中某子阶段的并行网格规模或独立核资源需求不同于主阶段时，推导该子阶段真实的活跃核数与驻留波次数。"""
    if launch_grid_blocks is not None:
        st_grid = launch_grid_blocks
    elif dag.dag_id == PULL_DAG_ID:
        st_grid = pull_pointwise_grid_blocks(spec, strategy) or compute_stage_grid_blocks(
            dag, stage, strategy, force_unfused_stages
        )
    else:
        st_grid = compute_stage_grid_blocks(dag, stage, strategy, force_unfused_stages)
    standalone = is_stage_standalone_kernel(dag, stage, strategy, force_unfused_stages)
    uses_smem_tile = (
        any(acc.can_stage_in_smem for acc in stage.accesses)
        or strategy.reduction_policy == ReductionPolicy.SMEM_PRIVATE_ATOMIC
        or stage.kind == StageKind.REDUCTION_LOOP
    )

    q = profile.quota
    waves_per_blk = max(1, math.ceil(strategy.block_threads / q.wave_size))
    b_res = base_occ.blocks_per_cu_residency
    st_smem = base_occ.shared_mem_bytes_per_block
    st_live_regs = base_occ.live_registers_per_thread
    st_alloc_regs = base_occ.allocated_registers_per_thread
    st_spill = base_occ.spill_bytes_per_thread

    limiting = base_occ.limiting_resource

    # 若当前阶段是独立启动的非 MMA 轻量核且不占用主阶段 Shared 分块缓冲，释放因主阶段大 Shared/MMA 寄存器造成的伪驻留锁死
    packet = serial_lane_packet(spec, dag, stage, strategy) if standalone and len(dag.stages) > 1 else None
    if standalone and len(dag.stages) > 1 and (
            stage.kind in {StageKind.REDUCTION_LOOP, StageKind.MMA_LOOP} or packet):
        st_smem, st_live_regs = _independent_stage_resources(spec, dag, stage, strategy, profile, packet)
        b_res, st_alloc_regs, limiting = _residency_limits(strategy, profile, st_smem, st_live_regs)
        st_spill = max(0, st_live_regs - q.max_registers_per_thread) * 4
    elif (
        standalone
        and (launch_grid_blocks is not None or len([s for s in dag.stages if s.kind not in {
            StageKind.COLLECTIVE_COMM, StageKind.P2P_RDMA, StageKind.DMA_COPY}]) > 1)
        and stage.kind in {StageKind.SIMT_LOOP, StageKind.GATHER_SCATTER}
        and not uses_smem_tile
    ):
        st_smem = 0
        st_live_regs = min(base_occ.live_registers_per_thread, 32)
        reg_step = (
            q.register_alloc_granularity_256thr
            if (strategy.block_threads == 256 and q.register_alloc_granularity_256thr)
            else q.register_alloc_granularity
        )
        st_alloc_regs = max(4, _align_up(st_live_regs, reg_step))
        st_spill = 0
        cap_waves = q.max_waves_per_cu // waves_per_blk
        cap_regs = q.registers_per_cu // max(1, st_alloc_regs * waves_per_blk * q.wave_size)
        b_res = max(1, min(q.max_blocks_per_cu, cap_waves, cap_regs))
    elif st_grid == base_occ.grid_blocks:
        return base_occ

    b_max = math.ceil(st_grid / q.cu_count)
    residency_waves = math.ceil(b_max / b_res)
    avg_blks = st_grid / float(q.cu_count)
    cu_imbalance = 1.0 if st_grid <= q.cu_count else (b_max / max(avg_blks, 1e-9))
    active_cu_count = min(st_grid, q.cu_count)
    co_blks = min(b_res, b_max)
    active_waves_cu = co_blks * waves_per_blk
    lim_res = "grid_size" if st_grid < q.cu_count else limiting

    return OccupancyMetrics(
        grid_blocks=st_grid,
        blocks_per_cu_residency=b_res,
        active_waves_per_cu=active_waves_cu,
        residency_waves_on_busiest_cu=residency_waves,
        max_blocks_on_busiest_cu=b_max,
        cu_imbalance_factor=round(cu_imbalance, 4),
        active_cu_count=active_cu_count,
        live_registers_per_thread=st_live_regs,
        allocated_registers_per_thread=st_alloc_regs,
        spill_bytes_per_thread=st_spill,
        shared_mem_bytes_per_block=st_smem,
        limiting_resource=lim_res,
    )


def _staged_operands(st, strategy, tmap, axis_extents, streamed_axes):
    """Yield each staged operand, its bytes per slot and its live slot count."""
    if strategy.movement_engine not in (MovementEngine.LDG_STS, MovementEngine.BSM_DIRECT,
                                        MovementEngine.TMA_BULK):
        return
    stage_tiles = strategy.tile_dict()
    streamed = {a for a in streamed_axes if stage_tiles.get(a, axis_extents[a]) < axis_extents[a]}
    has_streamed_smem = any(acc.can_stage_in_smem and not streamed.isdisjoint(acc.indexed_axes)
                            for acc in st.accesses)
    for acc in st.accesses:
        if not acc.can_stage_in_smem:
            continue
        elems = 1.0
        for ax_name in acc.indexed_axes:
            t_dim = stage_tiles.get(ax_name, axis_extents.get(ax_name, 1))
            elems *= (t_dim + 2 * acc.halo_pad_per_tile)
        t_obj = tmap.get(acc.tensor_name)
        elem_b = acc.bytes_per_point if acc.bytes_per_point is not None else (
            t_obj.dtype.bytes_exact if t_obj else strategy.mul_dtype.bytes_exact
        )
        streams_in_loop = not streamed.isdisjoint(acc.indexed_axes)
        # 单查询解码/窄查询块 (如 s_q=1, M_q<=16, <=4KiB) 在流式 KV 循环外直接常驻 MMA 操作数寄存器，不挤占 32KiB Shared 双缓冲配额
        if (not streams_in_loop) and has_streamed_smem and (elems * elem_b <= 4096.0):
            continue
        pipe_mult = strategy.pipeline_stages if streams_in_loop else 1
        yield acc, elems * elem_b, pipe_mult


def online_score_exchange_bytes(spec, dag, stage, strategy, profile):
    """Score publication through shared memory, including reuse of retired operand slots."""
    if len(dag.stages) == 1 and dense_online_attention_detail(spec, stage, dag.axis_map()):
        tiles = strategy.tile_dict()
        rows = math.prod(tiles[a] for a in stage.active_axes[:-2])
        return rows * tiles[stage.active_axes[-1]] * strategy.acc_dtype.bytes_exact
    axis_extents = {a.name: a.extent for a in dag.axes}
    streamed = {a.name for a in dag.axes if a.role == AxisRole.REDUCTION or not a.grid_parallel}
    operands = list(_staged_operands(stage, strategy, spec.tensor_map(), axis_extents, streamed))
    published, _ = explicit_online_exchange_bytes(dag, stage, strategy, profile, operands)
    return published


def estimate_shared_mem_bytes(
    spec: KernelSpec,
    dag: AlgorithmicDAG,
    strategy: StrategyPoint,
    profile: HardwareProfile,
) -> int:
    """基于片上 SharedStorage 生命周期复用分析，计算单个 Thread Block 的峰值片上 Shared Memory 字节数。"""
    if len(dag.stages) == 1 and dag.stages[0].op_counts.tile_rescaling_axis:
        stage = dag.stages[0]
        online = dense_online_attention_detail(spec, stage, dag.axis_map())
        if online:
            shared, _ = online_tile_storage(online, stage, strategy)
            return shared
    if shared_dot.is_shared_dot(dag):
        (rows,cols,depth), _ = shared_dot.geometry(dag,strategy)
        return 2 * depth * (rows + cols)
    if strategy.matrix_accumulation == "cta_split_k":
        return profile.compute.matrix_load_issue["arithmetic_programs"]["cta_split_k"]["shared_bytes"]
    if dag.dag_id == tiled_transpose.DAG_ID:
        src, _ = tiled_transpose.operand_pair(dag, spec.tensor_map())
        return tiled_transpose.storage_bytes(dag, strategy, int(src.dtype.bytes_exact))
    if dag.dag_id == "packed_paged_online" and (profile.compute.matrix_load_issue or {}).get("mma_shared_operand_issue"):
        # The direct-fragment implementation passes panel scores across waves
        # and retains the output stripe and the online softmax state on chip.
        tiles = strategy.tile_dict()
        columns, seq = dag.stages[0].active_axes[-2:]
        waves = math.ceil(strategy.block_threads / profile.quota.wave_size)
        return 4 * (tiles[seq] + tiles[columns] + waves + 3)
    if register_stream_program(spec, dag, strategy, profile.quota.wave_size):
        return 0  # One wave owns the row and consumes its map in the same lane.
    if dag.dag_id == "row_resident_epilogue":
        columns = spec.tags["row_resident_epilogue"]["columns"]
        row_tile = strategy.tile_dict().get("rows", 1)
        if row_tile > 1:
            return 0
        waves = math.ceil(min(columns, strategy.block_threads) / profile.quota.wave_size)
        return int(waves * strategy.acc_dtype.bytes_exact) if waves > 1 else 0
    if dag.dag_id == "row_resident_topk":
        return 0
    if dag.dag_id == "register_simt_contraction":
        return 0
    tiles = strategy.tile_dict()
    res_map = strategy.residence_dict()
    tmap = spec.tensor_map()
    axis_extents = {ax.name: ax.extent for ax in dag.axes}
    streamed_axes = {
        ax.name for ax in dag.axes if (ax.role == AxisRole.REDUCTION or not ax.grid_parallel)
    }

    pad_factor = (33.0 / 32.0) if strategy.swizzle_mode == SwizzleMode.PADDING else 1.0
    stage_pos = {st.stage_id: idx for idx, st in enumerate(dag.stages)}

    # 1. 各子阶段主循环分块缓存需求 st_smem_list[idx]
    st_smem_list = [0.0 for _ in dag.stages]
    online_stages = []
    for idx, st in enumerate(dag.stages):
        stage_strategy = strategy.for_stage(st.stage_id)
        operands = list(_staged_operands(st, stage_strategy, tmap, axis_extents, streamed_axes))
        st_smem_list[idx] = sum(size * slots for _, size, slots in operands) * pad_factor
        if st.kind == StageKind.MMA_LOOP and st.op_counts.tile_rescaling_axis:
            _, extra = explicit_online_exchange_bytes(dag, st, stage_strategy, profile, operands)
            st_smem_list[idx] += extra
            online_stages.append(st)

    # A column CTA loops over its outer rows. The product tile, epilogue
    # stripe and worker partials are allocated for one row and reused.
    column_edge_elements = {}
    column_reducers = set()
    for column in column_contractions(spec, dag, strategy, profile.quota.wave_size):
        idx = stage_pos[column.reducer_id]
        column_reducers.add(column.reducer_id)
        st_smem_list[idx] += column.shared_scratch_bytes
        if column.staged_products:
            depth_axis, = dag.stages[idx].reduction_axes
            column_edge_elements[column.source_edge] = axis_extents[depth_axis] * column.column_tile
        if column.output_edge:
            column_edge_elements[column.output_edge] = column.column_tile

    # 2. 按阶段活跃区间累加片上张量边 (SMEM_TILE / SMEM_COMPRESSED)：
    #    - 自环流式边 (src == dst)：与宿主阶段主循环同时存活并按 pipeline_stages 多重缓冲；
    #    - 跨阶段传递边 (src != dst)：在源阶段收尾写至目的阶段消费期间存活（源阶段若为寄存器累加 MMA_LOOP，
    #      其 K 循环操作数缓冲可在收尾屏障后与写出边共享 SharedStorage 联合体；目的阶段及跨越的中间阶段则须同时驻留）。
    stage_edge_live = [0.0 for _ in dag.stages]
    orphan_edge_smem = 0.0
    for edge in dag.edges:
        r_pol = res_map.get(edge.edge_id)
        if r_pol not in {ResidencePolicy.SMEM_TILE, ResidencePolicy.SMEM_COMPRESSED}:
            continue
        if edge.edge_id in column_edge_elements:
            elems = edge.elements_per_point * column_edge_elements[edge.edge_id]
        else:
            elems = edge.elements_per_point * math.prod(
                tiles.get(axis, axis_extents.get(axis, 1)) for axis in edge.indexed_axes
            )
        dt = (
            edge.compressed_dtype
            if (r_pol == ResidencePolicy.SMEM_COMPRESSED and edge.compressed_dtype is not None)
            else edge.elem_dtype
        )
        if edge.src_stage_id == edge.dst_stage_id:
            e_bytes = elems * dt.bytes_exact * strategy.pipeline_stages * pad_factor
            s_idx = stage_pos.get(edge.src_stage_id)
            if s_idx is not None:
                stage_edge_live[s_idx] += e_bytes
            else:
                orphan_edge_smem += e_bytes
        else:
            streams_in_loop = any(
                ax_name in streamed_axes
                and tiles.get(ax_name, axis_extents.get(ax_name, 1)) < axis_extents.get(ax_name, 1)
                for ax_name in edge.indexed_axes
            )
            pipe_mult = strategy.pipeline_stages if streams_in_loop and edge.edge_id not in column_edge_elements else 1
            e_bytes = elems * dt.bytes_exact * pipe_mult * pad_factor
            s_idx = stage_pos.get(edge.src_stage_id)
            d_idx = stage_pos.get(edge.dst_stage_id)
            if s_idx is not None and d_idx is not None:
                lo, hi = min(s_idx, d_idx), max(s_idx, d_idx)
                for k_idx in range(lo, hi + 1):
                    if k_idx == s_idx and dag.stages[k_idx].kind == StageKind.MMA_LOOP:
                        # MMA 源阶段在主循环结束后经寄存器累加器落片上缓冲，与主循环分块取联合体上界
                        st_smem_list[k_idx] = max(st_smem_list[k_idx], e_bytes)
                    else:
                        stage_edge_live[k_idx] += e_bytes
            else:
                orphan_edge_smem += e_bytes

    total_tile_smem = (
        max((st_b + ed_b for st_b, ed_b in zip(st_smem_list, stage_edge_live)), default=0.0)
        + orphan_edge_smem
    )

    # 3. 片上私有原子直方表 / 体素表容量 (SMEM_PRIVATE_ATOMIC)
    private_atomic_smem = 0.0
    if strategy.reduction_policy == ReductionPolicy.SMEM_PRIVATE_ATOMIC:
        bins = spec.dynamic_stats.atomic_unique_buckets
        private_atomic_smem = bins * strategy.acc_dtype.bytes_exact

    # 4. 跨 Wave 块内归约临时槽位
    waves_per_blk = max(1, strategy.block_threads // profile.quota.wave_size)
    has_blk_reduce = any(st.kind == StageKind.REDUCTION_LOOP and st.stage_id not in column_reducers
                         for st in dag.stages)
    reduce_scratch = (waves_per_blk * 32.0) if (has_blk_reduce and waves_per_blk > 1) else 0.0
    if (dag.dag_id == "paged_online_simt"
            and spec.tags.get("paged_kv", {}).get("candidate") == "packed_paged_online"
            and waves_per_blk > 1):
        value_axis = dag.stages[0].active_axes[-2]
        stripe = tiles.get(value_axis, axis_extents.get(value_axis, 16))
        reduce_scratch = max(reduce_scratch, waves_per_blk * (stripe + 1) * 4.0)

    if strategy.reduction_policy == ReductionPolicy.WAVE_PER_ROW and not online_stages:
        return 0  # Both the row and its reduction tree stay in one wave.
    raw_bytes = int(math.ceil(max(total_tile_smem, reduce_scratch) + private_atomic_smem))
    return raw_bytes


def _cooperative_online_registers(spec, dag, stage, strategy, profile):
    """Lane-local register words at the high-water mark of a staged QK/softmax/PV loop."""
    from .compute_model import resolve_compute_unit_name

    wave = profile.quota.wave_size
    if (not stage.op_counts.tile_rescaling_axis or strategy.block_threads <= wave
            or strategy.movement_engine not in (MovementEngine.LDG_STS, MovementEngine.BSM_DIRECT, MovementEngine.TMA_BULK)):
        return 0
    axes = dag.axis_map()
    detail = online_attention_detail(spec, stage, axes)
    mma = profile.compute.units.get(resolve_compute_unit_name("mma_auto", strategy))
    if (not detail or "head_group_size" not in detail or not mma or not mma.mma_tile_mnk
            or not online_score_exchange_bytes(spec, dag, stage, strategy, profile)):
        return 0

    tiles = strategy.tile_dict()
    *outer, row, column, seq = stage.active_axes
    folded = math.gcd(tiles.get(outer[-1], 1), detail["head_group_size"]) if outer else 1
    groups = math.prod(tiles.get(a, axes[a].extent) for a in outer) // folded
    rows = folded * tiles.get(row, detail["query_length"])
    panel, stripe = tiles.get(seq, detail["sequence_capacity"]), tiles.get(column, detail["value_width"])
    waves = math.ceil(strategy.block_threads / wave)
    m, n, k = mma.mma_tile_mnk
    row_tiles = math.ceil(rows / m)
    key_tiles, value_tiles = math.ceil(panel / n), math.ceil(stripe / n)
    key_steps, value_steps = math.ceil(detail["key_width"] / k), math.ceil(panel / k)
    operand_bytes, acc_bytes = strategy.mul_dtype.bytes_exact, strategy.acc_dtype.bytes_exact
    a_words = math.ceil(m * k * operand_bytes / (wave * 4))
    b_elements = math.ceil(n * k / wave)
    b_words = math.ceil(b_elements * operand_bytes / 4)
    c_words = math.ceil(m * n * acc_bytes / (wave * 4))

    # Each QK owner retains a complete depth sweep of Q, including native
    # padding. Every PV fragment has a numerator that survives all KV panels.
    query_rows = min(row_tiles, math.ceil(row_tiles * key_tiles / waves))
    pv_fragments = math.ceil(row_tiles * value_tiles / waves)
    persistent = groups * (query_rows * key_steps * a_words + pv_fragments * c_words)
    persistent += 2 * math.ceil(groups * rows * panel / strategy.block_threads) * math.ceil(acc_bytes / 4)

    # Lane-relative shared offsets can be hoisted across panels. Linear layouts
    # fold token/depth increments into immediates; XOR maps give distinct offsets
    # to different token rows. K is vector-read while V is gathered lane-scalar.
    swizzled = strategy.swizzle_mode in (SwizzleMode.GLOBAL_SRC_XOR, SwizzleMode.SMEM_DST_XOR)
    key_vectors = math.ceil(key_steps * b_words * 4 / strategy.vector_width_bytes)
    key_offsets = key_vectors if swizzled else 1
    value_offsets = value_steps * b_elements if swizzled else 1
    value_columns = min(pv_fragments, value_tiles // math.gcd(value_tiles, waves))
    addresses = key_offsets + value_columns * value_offsets
    # One lane address per score/carry row in a native accumulator. K and V
    # producers retain a global source (two words) and a shared destination.
    addresses += 2 * math.ceil(m * n / wave) + 2 * strategy.pipeline_stages
    if strategy.movement_engine != MovementEngine.TMA_BULK:
        addresses += 2 * 2  # K and V per-lane global source pointers.

    components = detail.get("pv_probability_components", 1) if strategy.mul_dtype == DType.BF16 else 1
    qk = c_words + max(b_words, math.ceil(strategy.vector_width_bytes / 4))
    unpacked = b_elements if operand_bytes < 4 else 0
    pv = components * (c_words + a_words) + b_words + unpacked
    # A deferred LDG/STS can keep its next K/V packets live through PV.
    # With immediate publication their register slots can be reused by PV.
    copy = 0
    if strategy.movement_engine == MovementEngine.LDG_STS:
        copy = sum(math.ceil(groups * panel * width * operand_bytes / (4 * strategy.block_threads))
                   for width in (detail["key_width"], stripe))
    temporaries = max(qk, pv, copy)
    if strategy.wait_policy == WaitPolicy.DEFERRED and strategy.pipeline_stages > 1:
        temporaries = max(qk, pv) + (strategy.pipeline_stages - 1) * copy
    return persistent + addresses + temporaries


def estimate_live_registers_per_thread(
    spec: KernelSpec,
    dag: AlgorithmicDAG,
    strategy: StrategyPoint,
    profile: HardwareProfile,
    *, operand_count: Optional[int] = None, stage_packet=None,
) -> int:
    """基于活跃状态与分片结构的白盒线程寄存器估算器 R_live(sigma)。"""
    if dag.dag_id == PULL_DAG_ID:
        pull_regs = pull_pointwise_live_registers(spec, strategy)
        if pull_regs is not None:
            return pull_regs
    if strategy.matrix_accumulation == "cta_split_k":
        program = profile.compute.matrix_load_issue["arithmetic_programs"]["cta_split_k"]
        return program["registers_per_thread"][str(strategy.cta_k_segment_panels)]
    tiles = strategy.tile_dict()
    res_map = strategy.residence_dict()
    axis_map = dag.axis_map()
    wave_size = profile.quota.wave_size
    n_thr = max(1, strategy.block_threads)
    waves_per_blk = max(1, n_thr // wave_size)

    tmap = spec.tensor_map()
    axis_extents = {ax.name: ax.extent for ax in dag.axes}
    streamed_axes = {
        ax.name for ax in dag.axes if (ax.role == AxisRole.REDUCTION or not ax.grid_parallel)
    }

    # 1. 基础循环计数、线程坐标与 64-bit 张量基址指针开销
    active_tensors = len(spec.tensors) if operand_count is None else operand_count
    r_sys = 10 + 2 * min(active_tensors, 8)

    if dag.dag_id == "row_resident_epilogue":
        row = spec.tags["row_resident_epilogue"]
        lane_elements = math.ceil(row["columns"] / n_thr)
        return r_sys + lane_elements * row["vector_live_words"] + row["scalar_live_words"]
    if dag.dag_id == "row_resident_topk":
        topk_meta = spec.tags["row_resident_topk"]
        lanes = row_group_lanes(topk_meta["columns"], wave_size)
        return r_sys + 2 * math.ceil(topk_meta["columns"] / lanes) + 4
    if dag.dag_id == "register_simt_contraction":
        sc_meta = spec.tags["simt_contraction"]
        m_dim = int(sc_meta["m"])
        vec_elems = max(1, 16 // max(1, int(round(float(sc_meta["elem_bytes"])))))
        n_tile = int(tiles.get(sc_meta["n_axis"], 4))
        n_per_sw = max(1, math.ceil(n_tile / max(1, n_thr // max(1, wave_size // 2))))
        return r_sys + max(32, m_dim * n_per_sw + m_dim * vec_elems + 24)

    program = register_stream_program(spec, dag, strategy, wave_size)
    if program:
        return r_sys + register_stream_values(program, max(1, strategy.vector_width_bytes // 4))

    # The producer streams a vector at a time; the same accumulator packet
    # becomes the epilogue input. Neither edge retains a row or a K tile.
    column_edges = set()
    column_register_peak = 0
    for column in column_contractions(spec, dag, strategy, wave_size):
        column_edges.add(column.source_edge)
        column_edges.add(column.output_edge)
        source = next(st for st in dag.stages if st.stage_id == column.source_id)
        elements = min(column.vector_elements, column.column_tile)
        input_words = 0
        for access in source.accesses:
            if access.access_mode == "read" and access.tensor_name in tmap:
                extent = elements if source.active_axes[-1] in access.indexed_axes else 1
                input_words += math.ceil(extent * tmap[access.tensor_name].dtype.bytes_exact / 4)
        acc_bytes = strategy.for_stage(column.reducer_id).acc_dtype.bytes_exact
        acc_words = math.ceil(elements * acc_bytes / 4)
        # Stored products are written individually; the reducer then folds
        # shared scalars into its packet. Register workers fold while loading.
        producer_words = input_words + (math.ceil(acc_bytes / 4) if column.staged_products else acc_words)
        column_register_peak = max(column_register_peak, producer_words, acc_words)

    # 2. MMA 矩阵累加器与操作数分片寄存器
    r_mma_peak = 0
    for st in dag.stages:
        st_par_axes, st_red_axes = resolve_stage_axes(dag, st, strategy, False)
        if st.kind == StageKind.MMA_LOOP:
            online_regs = _cooperative_online_registers(spec, dag, st, strategy.for_stage(st.stage_id), profile)
            if online_regs:
                r_mma_peak = max(r_mma_peak, online_regs)
                continue
            # 提取该 MMA 阶段的非归约输出分块维度 (如 BM, BN)
            par_dims = [tiles.get(ax.name, ax.extent) for ax in st_par_axes]
            if len(par_dims) >= 2:
                bm, bn = par_dims[-2], par_dims[-1]
            elif len(par_dims) == 1:
                bm, bn = par_dims[0], 16
            else:
                bm, bn = 16, 16

            # C550 原生 16x16 MMA 每个输出块含 256 元素，64-Lane 每线程持有 4 个累加器寄存器
            m_tiles = math.ceil(bm / 16.0)
            n_tiles = math.ceil(bn / 16.0)
            mma_waves = max(1, waves_per_blk // 2) if strategy.wave_role_mode == WaveRoleMode.SPLIT_WAVE else waves_per_blk
            c_tiles_per_wave = math.ceil((m_tiles * n_tiles) / mma_waves)
            acc_mult = 2 if strategy.acc_dtype == DType.FP64 else 1
            r_c = 4 * c_tiles_per_wave * acc_mult
            attention = dense_online_attention_detail(spec, st, axis_map) if len(dag.stages) == 1 else None
            if attention:
                _, live_bytes = online_tile_storage(attention, st, strategy)
                r_c = max(r_c, math.ceil(live_bytes / (n_thr * 4)))
            if strategy.matrix_accumulation == "k16_kahan":
                r_c += 4 * c_tiles_per_wave  # An FP32 correction lives alongside each output.
            if strategy.matrix_accumulation in ("k16_fp32_add", "k16_kahan"):
                r_c += 4  # The zero-carry K16 returns a second temporary accumulator.


            wm_tiles = math.ceil(m_tiles / math.sqrt(mma_waves))
            wn_tiles = math.ceil(n_tiles / math.sqrt(mma_waves))
            frag_buf = 2 if strategy.pipeline_stages >= 2 else 1
            r_ab = 3 * (wm_tiles + wn_tiles) * frag_buf
            if (wave_size == 64 and strategy.mul_dtype == DType.BF16
                    and (profile.compute.matrix_load_issue or {}).get("mma_shared_operand_issue")
                    and strategy.movement_engine in {MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS}):
                # K-major MMA reuses one packed A and a cycle of B column
                # fragments per wave. Each BF16x4 fragment occupies two registers.
                column_cycle = n_tiles // math.gcd(n_tiles, mma_waves)
                retained_columns = min(c_tiles_per_wave, column_cycle)
                r_ab = max(r_ab, 2 * (1 + retained_columns))

            # 若循环不变量窄分块 (<=4KiB) 绕过 Shared 常驻 MMA 操作数寄存器，精确计入其每线程 32-bit 寄存器占用
            r_stat = 0
            if strategy.movement_engine in {
                MovementEngine.LDG_STS,
                MovementEngine.BSM_DIRECT,
                MovementEngine.TMA_BULK,
            }:
                has_streamed_smem = any(
                    acc.can_stage_in_smem
                    and any(
                        ax_name in streamed_axes
                        and tiles.get(ax_name, axis_extents.get(ax_name, 1)) < axis_extents.get(ax_name, 1)
                        for ax_name in acc.indexed_axes
                    )
                    for acc in st.accesses
                )
                if has_streamed_smem and not attention:
                    for acc in st.accesses:
                        if not acc.can_stage_in_smem:
                            continue
                        streams_in_loop = any(
                            ax_name in streamed_axes
                            and tiles.get(ax_name, axis_extents.get(ax_name, 1)) < axis_extents.get(ax_name, 1)
                            for ax_name in acc.indexed_axes
                        )
                        if streams_in_loop:
                            continue
                        elems = 1.0
                        for ax_name in acc.indexed_axes:
                            elems *= (tiles.get(ax_name, axis_extents.get(ax_name, 1)) + 2 * acc.halo_pad_per_tile)
                        t_obj = tmap.get(acc.tensor_name)
                        elem_b = acc.bytes_per_point if acc.bytes_per_point is not None else (
                            t_obj.dtype.bytes_exact if t_obj else strategy.mul_dtype.bytes_exact
                        )
                        if elems * elem_b <= 4096.0:
                            r_stat += math.ceil((elems * elem_b) / max(1.0, float(mma_waves * wave_size * 4)))

            # 若采用传统 LDG_STS 经过通用寄存器中转搬运，计入在途暂存寄存器；BSM 直搬则为 0
            r_ldg_sts = 0
            if strategy.movement_engine == MovementEngine.LDG_STS:
                bk = tiles.get(st_red_axes[0].name, st_red_axes[0].extent) if st_red_axes else 16
                stage_bytes = (bm * bk + bn * bk) * strategy.mul_dtype.bytes_exact
                r_ldg_sts = math.ceil(stage_bytes / (n_thr * 4.0)) * strategy.pipeline_stages

            r_mma_peak = max(r_mma_peak, r_c + r_ab + r_stat + r_ldg_sts)
        elif st.kind == StageKind.SIMT_LOOP:
            local = strategy.for_stage(st.stage_id)
            packet = stage_packet or serial_lane_packet(spec, dag, st, local)
            if packet and packet.has_dependent_sfu(st):
                # The output carry survives the fold. At the per-step SFU,
                # each full-domain operand has expanded into arithmetic lanes.
                elements = packet.packet_elements
                carry = math.ceil(elements * local.acc_dtype.bytes_exact / 4)
                inputs = sum(math.ceil(elements * max(local.mul_dtype.bytes_exact, t.dtype.bytes_exact) / 4)
                             for t in packet.full_reads)
                r_mma_peak = max(r_mma_peak, carry + inputs + packet.broadcast_words)
            red_dims = [tiles.get(ax.name, ax.extent) for ax in st_red_axes]
            smem_reads = [
                acc for acc in st.accesses
                if acc.can_stage_in_smem and "read" in acc.access_mode
            ]
            if red_dims and smem_reads:
                par_dims = [tiles.get(ax.name, ax.extent) for ax in st_par_axes]
                bk = max(1, red_dims[0])
                if len(smem_reads) >= 2 and len(par_dims) >= 2:
                    # 双操作数片上分块外积 (如 SIMT Tiled GEMM)：每线程同时持有子块累加器与展开 K 步的片上操作数寄存器
                    bm, bn = par_dims[-2], par_dims[-1]
                    out_elems_thr = min(64.0, max(1.0, (bm * bn) / float(n_thr)))
                    sub_side = math.sqrt(out_elems_thr)
                    stage_words = 0
                    if strategy.movement_engine == MovementEngine.LDG_STS:
                        stage_bytes = (bm * bk + bn * bk) * strategy.mul_dtype.bytes_exact
                        stage_words = math.ceil(stage_bytes / (n_thr * 4.0)) * strategy.pipeline_stages
                    r_simt = int(math.ceil(2.0 * sub_side * min(bk, 18) + out_elems_thr * 5.0 + stage_words))
                    r_mma_peak = max(r_mma_peak, r_simt)
                else:
                    r_mma_peak = max(r_mma_peak, 8 + min(16, bk * 2))

    # 3. 跨遍常驻寄存器的中间张量边 (REGISTER_RETAIN)
    #    纯逐点/查表流图按拓扑活跃区计算 SSA 峰值驻留寄存器，避免链长叠加高估；其余图维持保守活跃乘子。
    pure_lane_local = (
        bool(dag.stages)
        and all(
            st.kind in {StageKind.SIMT_LOOP, StageKind.GATHER_SCATTER} and not st.reduction_axes
            for st in dag.stages
        )
        and not any(
            res_map.get(e.edge_id) in {ResidencePolicy.SMEM_TILE, ResidencePolicy.SMEM_COMPRESSED}
            for e in dag.edges
        )
    )
    if pure_lane_local:
        stage_pos = {st.stage_id: idx for idx, st in enumerate(dag.stages)}
        last_consumer = {}
        for edge in dag.edges:
            if res_map.get(edge.edge_id) == ResidencePolicy.REGISTER_RETAIN and not edge.accumulator_epilogue:
                dst_p = stage_pos.get(edge.dst_stage_id, len(dag.stages) - 1)
                last_consumer[edge.edge_id] = max(last_consumer.get(edge.edge_id, dst_p), dst_p)
        active_edges = {}
        peak_words = 0
        for pos, st in enumerate(dag.stages):
            for edge in dag.edges:
                if (
                    edge.src_stage_id == st.stage_id
                    and res_map.get(edge.edge_id) == ResidencePolicy.REGISTER_RETAIN
                    and not edge.accumulator_epilogue
                ):
                    eb = max(1, int(round(edge.elem_dtype.bytes_exact)))
                    vec_elems = max(
                        1,
                        strategy.linear_vector_elements or (strategy.vector_width_bytes // eb),
                    )
                    words = vec_elems * math.ceil(edge.elem_dtype.bytes_exact / 4.0)
                    active_edges[edge.edge_id] = words
            if active_edges:
                peak_words = max(peak_words, sum(active_edges.values()))
            for eid in [k for k in active_edges if last_consumer.get(k, -1) <= pos]:
                del active_edges[eid]
        r_retain = int(math.ceil(peak_words))
    else:
        r_retain = 0
        for edge in dag.edges:
            if res_map.get(edge.edge_id) == ResidencePolicy.REGISTER_RETAIN and not edge.accumulator_epilogue:
                if edge.edge_id in column_edges:
                    continue
                # An owner-local epilogue consumes the existing accumulator in place.
                # The MMA register model already accounts for that fragment.
                if streams_gather_into_sum(spec, dag, strategy, edge):
                    # The load packet and running accumulator fit the two vector packs
                    # below. No second pass keeps the entire index tile live.
                    continue
                elems = edge.elements_per_point
                for ax_name in edge.indexed_axes:
                    ax_obj = axis_map.get(ax_name)
                    if ax_obj and ax_obj.role == AxisRole.REDUCTION:
                        eff_ext = math.ceil(ax_obj.extent / max(1, strategy.split_k))
                        if spec.tags.get("compiler_pad_pow2_reduction", False):
                            eff_ext = 1 << (eff_ext - 1).bit_length()
                        t_ext = tiles.get(ax_name, eff_ext)
                        elems *= max(t_ext, eff_ext) if len(ax_obj.tile_candidates) <= 1 else min(eff_ext, max(t_ext, eff_ext))
                    else:
                        elems *= tiles.get(ax_name, ax_obj.extent if ax_obj else 1)

                elems_per_thr = math.ceil(elems / n_thr)
                reg_words = math.ceil((elems_per_thr * edge.elem_dtype.bytes_exact) / 4.0)
                liveness_mult = 3.05 if reg_words >= 8 else 1.60
                r_retain += int(math.ceil(reg_words * liveness_mult))

    # 4. 超越函数精确区间归约与向量化访存缓冲开销
    uses_exact_trig = any(
        "sfu_trig" in st.op_counts.per_iter_ops for st in dag.stages
    ) and (not strategy.use_fast_approx_trig)
    r_sfu = 8 if uses_exact_trig else 2
    r_vec = max(2, strategy.vector_width_bytes // 4) * 2

    if strategy.reduction_policy == ReductionPolicy.WAVE_PER_ROW:
        columns = next(a.extent for a in dag.axes if a.role == AxisRole.REDUCTION)
        width = max(1, strategy.vector_width_bytes // 4)
        primitive = row_primitive(spec, dag)
        if primitive == "softmax":
            held = width * math.ceil(columns / (wave_size * width))
        elif primitive == "argmax":
            held = 2 if columns <= 0xffffffff else 3  # monotone FP32 key and the first index
        else:
            held = 1
        operand_packs = len(spec.tags["row_map_reduction"]["inputs"]) if dag.dag_id == "wave_map_reduction" else 1
        return r_sys + held + width * operand_packs + r_sfu
    if (dag.dag_id == "paged_online_simt" and
            spec.tags.get("paged_kv", {}).get("candidate") == "packed_paged_online"):
        detail = spec.tags["paged_kv"]
        depth = detail["key_width"]
        value, seq = dag.stages[0].active_axes[-2:]
        stripe, panel = tiles[value], tiles[seq]
        elem_bytes = max(1, int(round(strategy.mul_dtype.bytes_exact)))
        items_per_lane = min(max(1, strategy.vector_width_bytes // elem_bytes), stripe, depth)
        lanes = min(wave_size, max(1, depth // items_per_lane))
        token_groups = max(1, n_thr // lanes)
        tokens = math.ceil(panel / token_groups)
        k_groups = max(1, math.ceil(depth / (lanes * items_per_lane)))
        components = (
            items_per_lane
            if stripe < lanes * items_per_lane
            else max(1, math.ceil(stripe / lanes))
        )
        q_regs = k_groups * items_per_lane
        out_regs = components * (2 if panel < axis_extents.get(seq, panel) else 1)
        # Across each panel's softmax barrier each thread keeps 32-bit scores[t]
        # plus the 64-bit row pointer (pool + rows[t]) for every owned token.
        panel_state_regs = 3 * tokens
        return int(r_sys + q_regs + out_regs + panel_state_regs + r_vec + r_sfu)
    return int(r_sys + max(r_mma_peak, r_vec, column_register_peak) + r_retain + r_sfu)


def check_constraints_and_occupancy(
    spec: KernelSpec,
    dag: AlgorithmicDAG,
    strategy: StrategyPoint,
    profile: HardwareProfile,
    compiled_resources: Optional[dict] = None,
) -> Tuple[bool, Optional[str], Optional[str], Optional[OccupancyMetrics]]:
    """执行条件 1 硬约束校验；通过时返回精确的单核驻留度与全片波次指标。"""
    groups = serial_compute_groups(dag, strategy)
    if strategy.launch_strategies or len(groups) > 1:
        ok, code, detail, allocations = local_resources(spec, dag, strategy, profile, groups or None)
        if not ok:
            return False,code,detail,None
        # Each physical launch allocates independently. The legacy scalar describes
        # the largest launch; per-launch occupancies are used when pricing the graph.
        largest = max(allocations.values(),key=lambda o:(o.shared_mem_bytes_per_block,o.live_registers_per_thread))
        return True,None,None,largest
    spec, dag = bind_materialized_matrix_inputs(spec, dag, strategy)
    q = profile.quota
    nc = spec.numerical_contract
    res_map = strategy.residence_dict()
    axis_map = dag.axis_map()

    # 1. 线程块规格合法性
    if dag.dag_id == "register_simt_contraction":
        sc_meta = spec.tags["simt_contraction"]
        n_tile = int(strategy.tile_dict()[sc_meta["n_axis"]])
        feasible_sw = any(
            (strategy.block_threads // sw) > 0
            and n_tile >= (strategy.block_threads // sw)
            and n_tile % (strategy.block_threads // sw) == 0
            and (n_tile // (strategy.block_threads // sw)) <= 4
            for sw in (32, 64)
        )
        if not feasible_sw:
            return (
                False,
                "SIMT_CONTRACTION_SUBWAVE_MISMATCH",
                f"block_threads={strategy.block_threads} 与 n_tile={n_tile} 无合法 32/64 通道子波束整除映射",
                None,
            )
    if shared_dot.is_shared_dot(dag):
        (rows,cols,_), _ = shared_dot.geometry(dag,strategy)
        if rows * cols != strategy.block_threads:
            return False, "OUTPUT_LANE_MAPPING", "Each output in the tile needs exactly one thread", None
    if strategy.block_threads > q.max_threads_per_block or strategy.block_threads <= 0:
        return (
            False,
            "BLOCK_THREADS_OUT_OF_RANGE",
            f"block_threads={strategy.block_threads} 超出硬件单块上限 {q.max_threads_per_block}",
            None,
        )
    if strategy.block_threads >= q.wave_size and (strategy.block_threads % q.wave_size != 0):
        return (
            False,
            "NON_WAVE_MULTIPLE_THREADS",
            f"block_threads={strategy.block_threads} 不是硬件 Wave 宽度 {q.wave_size} 的整数倍",
            None,
        )

    # 2. 硬件与工具链不支持特性硬拦截 (S0 + S1)
    has_mma = any(st.kind == StageKind.MMA_LOOP for st in dag.stages)
    if has_mma and strategy.mul_dtype in {DType.FP8_E4M3, DType.FP8_E5M2} and not q.supports_fp8_mma:
        return (
            False,
            "UNSUPPORTED_FP8_MMA",
            f"{q.device_name} ({q.driver_and_toolchain}) 未打通原生 FP8 Matrix Core 指令，须经软件反量化至 BF16/FP16",
            None,
        )
    if has_mma and strategy.mul_dtype in {DType.INT8, DType.UINT8} and not q.supports_int8_mma:
        return (
            False,
            "UNSUPPORTED_INT8_MMA",
            f"{q.device_name} ({q.driver_and_toolchain}) 尚未验证原生 INT8 Matrix Core 内置符号，须待实机补测或改用 FP16/BF16",
            None,
        )
    if strategy.movement_engine == MovementEngine.TMA_BULK and not q.supports_tma:
        return (
            False,
            "UNSUPPORTED_TMA_ENGINE",
            f"{q.device_name} 无独立硬件 TensorMap TMA 搬运单元",
            None,
        )
    if strategy.movement_engine == MovementEngine.BSM_DIRECT:
        if not q.supports_bsm_direct_copy:
            return (
                False,
                "UNSUPPORTED_BSM_DIRECT",
                f"{q.device_name} 不支持绕过通用寄存器直写 Shared 的异步通道",
                None,
            )
        if strategy.vector_width_bytes != 16:
            return (
                False,
                "BSM_REQUIRES_16B_VECTOR",
                f"ldg_b128_bsm 固定为 128-bit (16B) 事务宽度，无法配对 vector_width_bytes={strategy.vector_width_bytes}B",
                None,
            )
        if strategy.swizzle_mode == SwizzleMode.SMEM_DST_XOR and q.bsm_dst_xor_corrupts_data:
            return (
                False,
                "BSM_DST_XOR_DATA_CORRUPTION",
                f"实测 {q.device_name} ldg_b128_bsm 配合目的侧 Shared 按 Lane XOR 会触发大规模静默数据写错，必须改用源侧 Global XOR",
                None,
            )
        if any(
            res_map.get(e.edge_id) == ResidencePolicy.SMEM_TILE
            and e.compressed_dtype is not None
            and e.compressed_dtype != e.elem_dtype
            for e in dag.edges
        ):
            return (
                False,
                "BSM_CANNOT_UNPACK_ON_FLY",
                "ldg_b128_bsm 绕过 ALU 原样拷贝字节，无法在搬运途中将低比特压缩态在线解包为宽类型 SMEM_TILE，须选 SMEM_COMPRESSED 或改走 LDG_STS",
                None,
            )
        tmap_bsm = spec.tensor_map()
        for st_bsm in dag.stages:
            for acc_bsm in st_bsm.accesses:
                if acc_bsm.can_stage_in_smem and "read" in acc_bsm.access_mode and acc_bsm.tensor_name in tmap_bsm:
                    t_bsm = tmap_bsm[acc_bsm.tensor_name]
                    if tensor_row_stride_align_bytes(t_bsm, t_bsm.dtype.bytes_exact) < 16:
                        return (
                            False,
                            "BSM_ROW_STRIDE_MISALIGNED",
                            "ldg_b128_bsm 要求片上直搬源张量跨行物理字节步幅满足 16B 对齐，非对齐行跨度须改走 LDG_STS",
                            None,
                        )

    # 3. 分块流水与跨核边界语义合法性校验
    if (
        strategy.comm_order_policy in {CommOrderPolicy.EXPERT_CHUNK_PIPELINE, CommOrderPolicy.TOKEN_CHUNK_PIPELINE}
        and strategy.comm_pipeline_chunks < 2
    ):
        return (
            False,
            "INVALID_SINGLE_CHUNK_PIPELINE",
            f"{strategy.comm_order_policy.value} 分块重叠流水要求切块数 comm_pipeline_chunks >= 2",
            None,
        )
    if strategy.reduction_policy == ReductionPolicy.SPLIT_K_DETERMINISTIC and strategy.split_k > 1:
        if any(
            st.op_counts.serial_dep_unit is not None and st.op_counts.serial_dep_steps_per_iter > 0
            for st in dag.stages
        ):
            return (
                False,
                "SERIAL_RECURRENCE_SPLIT_K_ILLEGAL",
                "算子存在非结合循环携带状态依赖链 (serial_dep_unit)，无法沿串行步进维执行独立 Split-K 切分归约",
                None,
            )
        if any(
            res_map.get(e.edge_id) == ResidencePolicy.REGISTER_RETAIN and e.src_stage_id != e.dst_stage_id
            for e in dag.edges
        ):
            return (
                False,
                "CROSS_KERNEL_REGISTER_RETAIN_IMPOSSIBLE",
                "Split-K > 1 需经全局归约屏障汇聚跨块统计量，前序阶段通用寄存器无法跨越独立合并核存活至后序阶段",
                None,
            )
        if any(edge.accumulator_epilogue and res_map.get(edge.edge_id) == ResidencePolicy.SMEM_TILE
               for edge in dag.edges):
            return (False, "SPLIT_K_PARTIAL_EPILOGUE",
                    "各 CTA 的共享内存只含部分 K 和，逐点后处理须在跨 CTA 的最终求和之后执行。", None)

    # 4. 首地址字节对齐检查
    min_align = min((t.alignment_bytes for t in spec.tensors), default=128)
    if strategy.vector_width_bytes > min_align and strategy.reduction_policy != ReductionPolicy.WAVE_PER_ROW:
        return (
            False,
            "VECTOR_ALIGNMENT_VIOLATION",
            f"所选向量位宽 {strategy.vector_width_bytes}B 超出输入张量最小首地址对齐保证 {min_align}B",
            None,
        )

    # 5. 数值精度与确定性硬契约校验 (C_num)
    if request := spec.tags.get("dot_roundoff"):
        from .roundoff import admission
        evidence = admission(spec, dag, strategy, profile)
        if evidence["status"] == "counterexample":
            return False, "ROUNDING_COUNTEREXAMPLE", evidence["reason"], None
        if request.get("mode", "guaranteed") == "guaranteed" and evidence["status"] != "certified":
            return False, "ROUNDING_NOT_CERTIFIED", evidence["reason"], None

    if strategy.mul_dtype.precision_rank < nc.min_mul_dtype.precision_rank:
        return (
            False,
            "MUL_PRECISION_CONTRACT_VIOLATION",
            f"乘积类型 {strategy.mul_dtype.value} 低于契约要求的最小精度 {nc.min_mul_dtype.value}",
            None,
        )
    if strategy.acc_dtype.precision_rank < nc.min_acc_dtype.precision_rank:
        return (
            False,
            "ACC_PRECISION_CONTRACT_VIOLATION",
            f"累加器类型 {strategy.acc_dtype.value} 低于契约要求的最小精度 {nc.min_acc_dtype.value}（易引发相消截断超容差）",
            None,
        )
    if strategy.use_fast_approx_trig and (
        nc.require_exact_trig or spec.dynamic_stats.value_domain == ValueDomain.LARGE_ANGLE
    ):
        return (
            False,
            "FAST_TRIG_ACCURACY_VIOLATION",
            f"大角度或高精度契约下禁用快速近似三角函数（实测误差高达 {profile.compute.fast_trig_large_angle_max_err}）",
            None,
        )
    if nc.require_bitwise_determinism and strategy.reduction_policy in {
        ReductionPolicy.GLOBAL_ATOMIC_DIRECT,
        ReductionPolicy.WAVE_LEADER_ATOMIC,
        ReductionPolicy.SMEM_PRIVATE_ATOMIC,
    } and strategy.acc_dtype.is_floating:
        return (
            False,
            "NON_DETERMINISTIC_FP_ATOMIC",
            "契约要求严格逐位确定性，跨块乱序浮点原子累加非法，须采用两阶段 Split-K 或无原子行独占聚集",
            None,
        )

    # 6. 跨机 RDMA GPU 常驻轮询页一致性属性校验
    if nc.requires_rdma_gpu_polling:
        has_finegrained = (strategy.alloc_storage_override == StorageSpace.HBM_FINEGRAINED) or all(
            t.storage == StorageSpace.HBM_FINEGRAINED
            for t in spec.tensors
            if t.role in {"output", "inout", "workspace"}
        )
        if q.rdma_gpu_poll_requires_finegrained and not has_finegrained:
            return (
                False,
                "RDMA_POLL_DEADLOCK_DEFAULT_MALLOC",
                "实测默认 mcMalloc 在跨机 RDMA GPU 常驻轮询下 0/64 轮死锁超时，必须使用 mcDeviceMallocFinegrained",
                None,
            )

    # 7. 全局 HBM 显存容量硬上限校验（计入输入输出张量、物化中间边与 Split-K 局部工作区）
    total_hbm_footprint = sum(t.logical_bytes for t in spec.tensors)
    for edge in dag.edges:
        if res_map.get(edge.edge_id) == ResidencePolicy.MATERIALIZE_GLOBAL:
            edge_elems = edge.elements_per_point * math.prod(
                (axis_map[a].extent for a in edge.indexed_axes if a in axis_map),
                start=1,
            )
            total_hbm_footprint += edge_elems * edge.elem_dtype.bytes_exact
    if strategy.reduction_policy == ReductionPolicy.SPLIT_K_DETERMINISTIC and strategy.split_k > 1:
        red_stage_par_vols = []
        for st_sk in dag.stages:
            if st_sk.kind in {StageKind.REDUCTION_LOOP, StageKind.MMA_LOOP, StageKind.GATHER_SCATTER}:
                sk_par, sk_red = resolve_stage_axes(dag, st_sk, strategy, False)
                if sk_red:
                    red_stage_par_vols.append(math.prod((ax.extent for ax in sk_par), start=1))
        if red_stage_par_vols:
            par_vol = max(red_stage_par_vols)
        else:
            par_vol = math.prod(
                (ax.extent for ax in dag.axes if ax.role != AxisRole.REDUCTION and ax.grid_parallel),
                start=1,
            )
        is_indexed_red = any(t.dtype == DType.INT64 and t.role == "output" for t in spec.tensors)
        elem_state_bytes = (strategy.acc_dtype.bytes_exact + 8.0) if is_indexed_red else strategy.acc_dtype.bytes_exact
        online = dense_online_attention_detail(spec, dag.stages[0], axis_map) if len(dag.stages) == 1 else None
        if online and strategy.acc_dtype == DType.FP32:
            stripe = strategy.tile_dict()[dag.stages[0].active_axes[-2]]
            total_hbm_footprint += split_attention_layout(online, stripe, strategy.split_k)["workspace_bytes"]
        else:
            total_hbm_footprint += par_vol * strategy.split_k * elem_state_bytes
    if total_hbm_footprint > q.hbm_capacity_bytes:
        return (
            False,
            "HBM_CAPACITY_EXCEEDED",
            f"策略峰值显存占用 {total_hbm_footprint / (1024**3):.2f} GiB 超出单卡可分配上限 {q.hbm_capacity_bytes / (1024**3):.2f} GiB",
            None,
        )

    # 8. Shared Memory 容量与寄存器溢出硬上限校验
    smem_bytes = estimate_shared_mem_bytes(spec, dag, strategy, profile)
    if compiled_resources and "shared_memory_bytes" in compiled_resources:
        smem_bytes = compiled_resources["shared_memory_bytes"]
    if smem_bytes > q.max_shared_mem_per_block_bytes:
        return (
            False,
            "SHARED_MEM_EXCEEDED",
            f"单块 Shared 需求 {smem_bytes}B 超出硬件单块上限 {q.max_shared_mem_per_block_bytes}B",
            None,
        )

    live_regs = estimate_live_registers_per_thread(spec, dag, strategy, profile)
    if compiled_resources and "registers_per_thread" in compiled_resources:
        live_regs = compiled_resources["registers_per_thread"]
    spill_regs = max(0, live_regs - q.max_registers_per_thread)
    spill_bytes = spill_regs * 4
    if strategy.reduction_policy == ReductionPolicy.WAVE_PER_ROW and spill_regs:
        return False, "ROW_REGISTER_CAPACITY", "The register-resident wave row exceeds its per-lane allocation", None
    if spill_bytes > q.max_local_spill_bytes_per_thread:
        return (
            False,
            "LOCAL_SPILL_CODE32_CRASH",
            f"单线程局部内存溢出 {spill_bytes}B 超出底层编译器/运行时上限 {q.max_local_spill_bytes_per_thread}B (mcErrorMemoryValueTooLarge)",
            None,
        )

    waves_per_blk = max(1, math.ceil(strategy.block_threads / q.wave_size))
    b_res, alloc_regs, limiting_res = _residency_limits(strategy, profile, smem_bytes, live_regs)
    if b_res < 1:
        return (
            False,
            "ZERO_CU_OCCUPANCY",
            f"资源组合导致单 CU 可驻留块数为 0 (regs={alloc_regs}, thr={strategy.block_threads}, smem={smem_bytes}B)",
            None,
        )

    grid_blocks = (
        pull_pointwise_grid_blocks(spec, strategy) if dag.dag_id == PULL_DAG_ID else None
    ) or compute_grid_blocks(dag, strategy)
    if grid_blocks < q.cu_count:
        limiting_res = "grid_size"

    b_max = math.ceil(grid_blocks / q.cu_count)
    residency_waves = math.ceil(b_max / b_res)
    avg_blks = grid_blocks / float(q.cu_count)
    # 区分 G <= N_CU 时的核心未满载（由 active_cu_count 刻画，活跃 CU 间负载相等为 1 块，无尾波不均）
    # 与 G > N_CU 时的多波次尾块量化不均放大系数
    cu_imbalance = 1.0 if grid_blocks <= q.cu_count else (b_max / max(avg_blks, 1e-9))
    active_cu_count = min(grid_blocks, q.cu_count)
    co_blks = min(b_res, b_max)
    active_waves_cu = co_blks * waves_per_blk

    occ = OccupancyMetrics(
        grid_blocks=grid_blocks,
        blocks_per_cu_residency=b_res,
        active_waves_per_cu=active_waves_cu,
        residency_waves_on_busiest_cu=residency_waves,
        max_blocks_on_busiest_cu=b_max,
        cu_imbalance_factor=round(cu_imbalance, 4),
        active_cu_count=active_cu_count,
        live_registers_per_thread=live_regs,
        allocated_registers_per_thread=alloc_regs,
        spill_bytes_per_thread=spill_bytes,
        shared_mem_bytes_per_block=smem_bytes,
        limiting_resource=limiting_res,
    )
    return True, None, None, occ
