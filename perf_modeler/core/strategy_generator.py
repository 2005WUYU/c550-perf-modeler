"""5 维正交决策空间枚举器 (Orthogonal Strategy Space Generator)。

将待评估 KernelSpec 的每张候选算法计算图 (AlgorithmicDAG) 展开为离散候选策略集 Sigma = T x P x Pi x A x R，
同时剔除语法上明显冗余的无意义正交组合（如无 Shared 访存时枚举多种 Swizzle，或无归约轴时枚举 Split-K > 1），
保证搜索空间紧致、正交且覆盖全部关键极值候选点。
"""

import itertools
import math
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

from ..schemas.kernel_schema import AlgorithmicDAG, KernelSpec, StrategyPoint
from .attention_work import dense_online_attention_detail, online_tile_storage
from .physical_layout import row_vector_element_bytes
from .row_reduction import wave_row_candidates
from .topk_service import selection_tiles
from .row_topk_service import row_group_lanes
from .row_gather import gather_wave_candidates
from .linear_pointwise import linear_operands
from . import pull_pointwise_service
from .stage_graph import has_row_grid_pipeline, is_stage_standalone_kernel, materialize_row_grid_changes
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


def generate_candidate_strategies(
    spec: KernelSpec,
    max_candidates_per_dag: int = 2500,
    wave_size: int = 64,
    available_units=None,
    shared_limit: Optional[int] = None,
    cu_count: int = 104,
    matrix_programs=None,
) -> List[StrategyPoint]:
    """针对 KernelSpec 中的全部候选 DAG 展开 5 维正交策略点。"""
    eff_shared = int(shared_limit) if shared_limit is not None else 65536
    eff_cus = max(1, int(cu_count))
    all_points: List[StrategyPoint] = []
    from . import tiled_transpose
    exchange = next((d for d in spec.candidate_dags if d.dag_id == tiled_transpose.DAG_ID), None)
    shared_tiles = tiled_transpose.strategies(spec, exchange, wave_size, max_candidates_per_dag) if exchange else []
    for dag in spec.candidate_dags:
        if dag is exchange:
            all_points.extend(shared_tiles)
            continue
        if dag.dag_id == pull_pointwise_service.DAG_ID:
            base_points = _generate_for_single_dag(
                spec, dag, max_candidates_per_dag, wave_size, available_units,
                shared_limit=eff_shared, cu_count=eff_cus,
            )
            all_points.extend(pull_pointwise_service.pull_pointwise_candidates(spec, dag, base_points, wave_size))
            continue
        # Preserve the established two-slot search budget; construct deeper panels jointly with
        # their geometry. A manually supplied graph with only deeper schedules keeps its own choices.
        panel_search = (shared_limit is not None and available_units and 2 in dag.pipeline_stages_candidates
                        and sum(st.kind == StageKind.MMA_LOOP for st in dag.stages) == 1)
        base = (replace(dag, pipeline_stages_candidates=tuple(s for s in dag.pipeline_stages_candidates if s <= 2))
                if panel_search else dag)
        dag_points = _generate_for_single_dag(
            spec, base, max_candidates_per_dag, wave_size, available_units,
            shared_limit=eff_shared, cu_count=eff_cus,
        )
        if dag.dag_id == "row_resident_topk":
            rows, columns = dag.axes
            lanes = row_group_lanes(columns.extent, wave_size)
            dag_points = list(dict.fromkeys(replace(point, tile_sizes=(
                (rows.name, min(rows.extent, point.block_threads // lanes)),
                (columns.name, columns.extent),
            )) for point in dag_points))
        if panel_search:
            from .cooperative_panels import cooperative_panel_candidates
            dag_points.extend(cooperative_panel_candidates(dag, dag_points, available_units, shared_limit))
        generated = [*dag_points, *_independent_grid_candidates(dag, dag_points)]
        generated.extend(_complete_row_candidates(dag, dag_points, wave_size))
        if len(dag.stages) == 1 and dense_online_attention_detail(spec, dag.stages[0], dag.axis_map()):
            value = dag.axis_map()[dag.stages[0].active_axes[-2]]
            if value.extent in value.tile_candidates:
                # Compare each sampled ownership with computing QK only once.
                # Keep the same head fold, sequence split and movement policy.
                full_width = [replace(point, tile_sizes=tuple(
                    (axis, value.extent if axis == value.name else size) for axis, size in point.tile_sizes
                )) for point in generated]
                generated = list(dict.fromkeys([*generated, *full_width]))
        if has_row_grid_pipeline(spec, dag):
            generated = list(dict.fromkeys(materialize_row_grid_changes(dag, p) for p in generated))
        if (shared_tiles and MovementEngine.LSU_SCALAR_VEC in dag.movement_candidates
                and tiled_transpose.operand_pair(dag, spec.tensor_map())):
            generated = list(dict.fromkeys([*generated, *tiled_transpose.register_controls(dag, shared_tiles)]))
        if matrix_programs:
            from .matrix_arithmetic import arithmetic_candidates
            generated.extend(arithmetic_candidates(spec, dag, generated, matrix_programs))
        all_points.extend(generated)
    return all_points


def _complete_row_candidates(dag, points, wave):
    """Keep a chain of reductions and its epilogue in the same CTA row domain."""
    reducers = [stage for stage in dag.stages if stage.kind == StageKind.REDUCTION_LOOP]
    if len(reducers) < 2 or any(stage.kind not in (
            StageKind.SIMT_LOOP, StageKind.REDUCTION_LOOP, StageKind.GATHER_SCATTER) for stage in dag.stages):
        return []
    final = reducers[-1]
    outer = final.active_axes[:-1]
    if not outer or final.reduction_axes != final.active_axes[-1:]:
        return []
    if any(stage.active_axes[:len(outer)] != outer or not stage.reduction_axes
           or set(outer).intersection(stage.reduction_axes) for stage in reducers):
        return []

    axes = dag.axis_map()
    columns = axes[final.active_axes[-1]].extent
    row = axes[outer[-1]]
    if not any(a.access_mode == "write" and a.indexed_axes[:-1] == outer
               and axes[a.indexed_axes[-1]].extent == columns for s in dag.stages for a in s.accesses):
        return []
    # An affine vector can share a symbolic axis name with a batch axis if
    # their extents coincide. Its edge into the reducer identifies it as a
    # column operand; that producer still needs the entire vector.
    overrides = []
    for stage in dag.stages:
        if stage.kind != StageKind.SIMT_LOOP or len(stage.active_axes) > len(outer):
            continue
        outgoing = [e for e in dag.edges if e.src_stage_id == stage.stage_id]
        if outgoing:
            aliases = tuple((a, axes[a].extent) for a in stage.active_axes if a in outer
                            and all(a not in e.indexed_axes for e in outgoing))
            if aliases:
                overrides.append((stage.stage_id, aliases))

    templates = dict.fromkeys(replace(p, tile_sizes=()) for p in points
                              if p.split_k == 1 and not p.stage_tile_sizes and
                              all(r != ResidencePolicy.MATERIALIZE_GLOBAL for _, r in p.edge_residences))
    full_tiles = {a.name: (1 if a.name in outer else a.extent) for a in dag.axes}
    schedules = {}
    for point in templates:
        # The row collective assigns one or more complete waves to each row.
        max_rows = min(row.extent, point.block_threads // wave)
        for shift in range(max_rows.bit_length()):
            rows = 1 << shift
            full_tiles[row.name] = rows
            schedules[replace(point, tile_sizes=tuple(full_tiles.items()), stage_tile_sizes=tuple(overrides))] = None
    existing = set(points)
    return [p for p in schedules if p not in existing]


def _independent_grid_candidates(dag, points):
    """Pair each existing tile with one independent-batch/row schedule."""
    axes = dag.axis_map()
    batch = {name for stage in dag.stages if stage.kind == StageKind.MMA_LOOP for name in stage.active_axes
             if axes[name].role == AxisRole.BATCH and axes[name].extent > 1}
    # Only standalone reductions may give a complete row to their own CTA.
    # Projection and pointwise kernels keep their original axis tiles.
    reductions = []
    # A projected reduction also reads a materialized input from its predecessor.
    stage_ids = {s.stage_id for s in dag.stages}
    if len(stage_ids) > 1 or any(e.src_stage_id not in stage_ids for e in dag.edges):
        for st in dag.stages:
            if st.kind != StageKind.REDUCTION_LOOP:
                continue
            active = [axes[name] for name in st.active_axes]
            if active and active[-1].role == AxisRole.REDUCTION and all(
                    a.grid_parallel and a.role != AxisRole.REDUCTION for a in active[:-1]):
                local = tuple((a.name, 1) for a in active[:-1]) + ((active[-1].name, active[-1].extent),)
                reductions.append((st, local))
    if not batch and not reductions:
        return []
    extra = {}
    original = set(points)
    for point in points:
        tiles = tuple((name, 1 if name in batch else extent) for name, extent in point.tile_sizes)
        local = tuple((st.stage_id, schedule) for st, schedule in reductions
                      if is_stage_standalone_kernel(dag, st, point))
        choice = replace(point, tile_sizes=tiles, stage_tile_sizes=local)
        if choice not in original:
            extra[choice] = None
    return list(extra)


def _infer_default_dtypes(spec: KernelSpec, dag: AlgorithmicDAG) -> Tuple[Tuple[DType, ...], Tuple[DType, ...]]:
    # 纯按 DType 数值性质与访问角色提取主计算载荷类型（严格零张量名称匹配）
    active_inputs = [
        t for t in spec.tensors if t.role in {"input", "weight", "inout"}
    ]
    floating_dtypes = [t.dtype for t in active_inputs if t.dtype.is_floating]
    if floating_dtypes:
        payload_dtypes = floating_dtypes
    else:
        non_index_ints = [
            t.dtype
            for t in active_inputs
            if t.dtype not in {DType.INT32, DType.INT64}
        ]
        payload_dtypes = non_index_ints or [t.dtype for t in active_inputs]
    primary_in = payload_dtypes[0] if payload_dtypes else DType.FP16

    if dag.mul_dtype_candidates:
        mul_cands = dag.mul_dtype_candidates
    else:
        if primary_in in {DType.FP8_E4M3, DType.FP8_E5M2}:
            # 同时枚举原生 FP8（供具备 FP8 MMA 的架构通过，C550 由硬约束拦截）与解包至 BF16/FP16
            mul_cands = (primary_in, DType.BF16, DType.FP16)
        elif primary_in == DType.INT4:
            mul_cands = (DType.FP16, DType.BF16, DType.FP32)
        elif primary_in == DType.FP32 and spec.numerical_contract.min_mul_dtype == DType.TF32:
            mul_cands = (DType.TF32, DType.FP32)
        else:
            mul_cands = (max((primary_in, spec.numerical_contract.min_mul_dtype), key=lambda d: d.precision_rank),)

    if dag.acc_dtype_candidates:
        acc_cands = dag.acc_dtype_candidates
    else:
        if primary_in == DType.FP64:
            acc_cands = (DType.FP64,)
        elif primary_in in {DType.INT8, DType.UINT8} and spec.numerical_contract.min_acc_dtype == DType.INT32:
            acc_cands = (DType.INT32, DType.FP32)
        elif primary_in in {DType.INT32, DType.UINT32} and not spec.numerical_contract.min_acc_dtype.is_floating:
            acc_cands = (max((primary_in, spec.numerical_contract.min_acc_dtype), key=lambda d: d.precision_rank),)
        else:
            acc_cands = (spec.numerical_contract.min_acc_dtype,)

    return mul_cands, acc_cands


def _approx_strategy_smem_bytes(spec: KernelSpec, dag: AlgorithmicDAG, strategy: StrategyPoint) -> float:
    """估算候选点片上分块与边生命周期峰值字节数，用于在预算受限时避免超上限分块挤占主干配额。"""
    if len(dag.stages) == 1 and dag.stages[0].op_counts.tile_rescaling_axis:
        stage = dag.stages[0]
        online = dense_online_attention_detail(spec, stage, dag.axis_map())
        if online:
            shared, _ = online_tile_storage(online, stage, strategy)
            return shared
    tiles = strategy.tile_dict()
    res_map = strategy.residence_dict()
    tmap = spec.tensor_map()
    axis_extents = {ax.name: ax.extent for ax in dag.axes}
    streamed_axes = {
        ax.name for ax in dag.axes if (ax.role == AxisRole.REDUCTION or not ax.grid_parallel)
    }
    pad_factor = (33.0 / 32.0) if strategy.swizzle_mode == SwizzleMode.PADDING else 1.0
    stage_pos = {st.stage_id: idx for idx, st in enumerate(dag.stages)}

    st_smem_list = [0.0 for _ in dag.stages]
    if strategy.movement_engine in {
        MovementEngine.LDG_STS,
        MovementEngine.BSM_DIRECT,
        MovementEngine.TMA_BULK,
    }:
        for idx, st in enumerate(dag.stages):
            st_smem = 0.0
            has_streamed_smem = any(
                acc.can_stage_in_smem
                and any(
                    ax_name in streamed_axes
                    and tiles.get(ax_name, axis_extents.get(ax_name, 1)) < axis_extents.get(ax_name, 1)
                    for ax_name in acc.indexed_axes
                )
                for acc in st.accesses
            )
            for acc in st.accesses:
                if not acc.can_stage_in_smem:
                    continue
                elems = 1.0
                for ax_name in acc.indexed_axes:
                    t_dim = tiles.get(ax_name, axis_extents.get(ax_name, 1))
                    elems *= (t_dim + 2 * acc.halo_pad_per_tile)
                t_obj = tmap.get(acc.tensor_name)
                elem_b = acc.bytes_per_point if acc.bytes_per_point is not None else (
                    t_obj.dtype.bytes_exact if t_obj else strategy.mul_dtype.bytes_exact
                )
                streams_in_loop = any(
                    ax_name in streamed_axes
                    and tiles.get(ax_name, axis_extents.get(ax_name, 1)) < axis_extents.get(ax_name, 1)
                    for ax_name in acc.indexed_axes
                )
                if (not streams_in_loop) and has_streamed_smem and (elems * elem_b <= 4096.0):
                    continue
                pipe_mult = strategy.pipeline_stages if streams_in_loop else 1
                st_smem += elems * elem_b * pipe_mult * pad_factor
            st_smem_list[idx] = st_smem

    stage_edge_live = [0.0 for _ in dag.stages]
    orphan_edge_smem = 0.0
    for edge in dag.edges:
        r_pol = res_map.get(edge.edge_id)
        if r_pol not in {ResidencePolicy.SMEM_TILE, ResidencePolicy.SMEM_COMPRESSED}:
            continue
        elems = edge.elements_per_point
        for ax_name in edge.indexed_axes:
            elems *= tiles.get(ax_name, axis_extents.get(ax_name, 1))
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
            pipe_mult = strategy.pipeline_stages if streams_in_loop else 1
            e_bytes = elems * dt.bytes_exact * pipe_mult * pad_factor
            s_idx = stage_pos.get(edge.src_stage_id)
            d_idx = stage_pos.get(edge.dst_stage_id)
            if s_idx is not None and d_idx is not None:
                lo, hi = min(s_idx, d_idx), max(s_idx, d_idx)
                for k_idx in range(lo, hi + 1):
                    if k_idx == s_idx and dag.stages[k_idx].kind == StageKind.MMA_LOOP:
                        st_smem_list[k_idx] = max(st_smem_list[k_idx], e_bytes)
                    else:
                        stage_edge_live[k_idx] += e_bytes
            else:
                orphan_edge_smem += e_bytes

    priv_atomic = (
        spec.dynamic_stats.atomic_unique_buckets * strategy.acc_dtype.bytes_exact
        if strategy.reduction_policy == ReductionPolicy.SMEM_PRIVATE_ATOMIC
        else 0.0
    )
    return max((a + b for a, b in zip(st_smem_list, stage_edge_live)), default=0.0) + orphan_edge_smem + priv_atomic


def _approx_grid_blocks(dag: AlgorithmicDAG, strategy: StrategyPoint) -> int:
    """快速估算候选点在主并行轴上的线程块网格规模，用于小矩阵/窄维场景优先保留铺满全片的瓦片。"""
    tiles = strategy.tile_dict()
    grid = 1
    has_par = False
    for ax in dag.axes:
        if ax.role != AxisRole.REDUCTION and ax.grid_parallel:
            has_par = True
            t = max(1, tiles.get(ax.name, ax.extent))
            grid *= math.ceil(ax.extent / t)
    if not has_par:
        grid = 1
    if strategy.reduction_policy == ReductionPolicy.SPLIT_K_DETERMINISTIC and strategy.split_k > 1:
        grid *= strategy.split_k
    return max(1, grid)


def _approx_par_tile_vol(dag: AlgorithmicDAG, strategy: StrategyPoint) -> int:
    tiles = strategy.tile_dict()
    vol = 1
    for ax in dag.axes:
        if ax.role != AxisRole.REDUCTION and ax.grid_parallel:
            vol *= max(1, tiles.get(ax.name, ax.extent))
    return vol


def _last_par_tile(dag: AlgorithmicDAG, strategy: StrategyPoint) -> int:
    tiles = strategy.tile_dict()
    par_axes = [ax for ax in dag.axes if ax.role != AxisRole.REDUCTION and ax.grid_parallel]
    if not par_axes:
        return 1
    return max(1, tiles.get(par_axes[-1].name, par_axes[-1].extent))


def _bisect_tile_sequence(
    dag: AlgorithmicDAG,
    pts_with_smem: List[Tuple[StrategyPoint, float]],
    shared_limit: int = 65536,
    cu_count: int = 104,
) -> List[StrategyPoint]:
    """在同一线程与分组子流内，按片上容量单调排序后依次锚定多波次满核、双块极值、高算术强度单块极值与高驻留窄瓦片，再二分展开。"""
    n = len(pts_with_smem)
    if n <= 2:
        return [p for p, _ in pts_with_smem]

    eff_cus = max(1, int(cu_count))
    eff_shared = max(1024, int(shared_limit))
    half_smem = float(eff_shared) * 0.5
    third_smem = float(eff_shared) * (21504.0 / 65536.0)
    grid_1w = eff_cus
    grid_2w = eff_cus * 2
    grid_4w = eff_cus * 4
    grid_multi_blk = max(4, min(256, eff_cus * 4))

    annotated = sorted(
        (
            (pt, sm_b, _approx_grid_blocks(dag, pt), _approx_par_tile_vol(dag, pt))
            for pt, sm_b in pts_with_smem
        ),
        key=lambda item: (round(item[1], 1), -item[3], -item[2]),
    )

    seed_indices: List[int] = []
    # Seed 0: 多波次均衡铺满全片 (G >= 4*CU) 且 <= half_smem 双块驻留的最大输出面积瓦片
    sat_le_half = [idx for idx, (_, sm_b, g, _) in enumerate(annotated) if sm_b <= half_smem and g >= grid_4w]
    if sat_le_half:
        seed_indices.append(max(sat_le_half, key=lambda idx: (annotated[idx][3], annotated[idx][1])))
    else:
        sat_1w = [idx for idx, (_, sm_b, g, _) in enumerate(annotated) if sm_b <= half_smem and g >= grid_1w]
        if sat_1w:
            seed_indices.append(max(sat_1w, key=lambda idx: (annotated[idx][3], annotated[idx][1])))

    # Seed 1: (half_smem, shared_limit] 单块区间内满波次 (G >= 2*CU) 免累加器溢出 (<=32K 输出元) 最高面积与宽列复用瓦片
    gt_half_sat = [idx for idx, (_, sm_b, g, _) in enumerate(annotated) if sm_b > half_smem and g >= grid_2w]
    if gt_half_sat:
        seed_indices.append(
            max(
                gt_half_sat,
                key=lambda idx: (
                    1 if annotated[idx][3] <= 32768 else 0,
                    annotated[idx][3],
                    _last_par_tile(dag, annotated[idx][0]),
                    -annotated[idx][1],
                ),
            )
        )
    else:
        gt_half_any = [idx for idx, (_, sm_b, _, _) in enumerate(annotated) if sm_b > half_smem]
        target_pool = gt_half_any if gt_half_any else list(range(n))
        seed_indices.append(
            max(
                target_pool,
                key=lambda idx: (
                    1 if annotated[idx][3] <= 32768 else 0,
                    annotated[idx][3],
                    _last_par_tile(dag, annotated[idx][0]),
                    -annotated[idx][1],
                ),
            )
        )

    # Seed 2: <= third_smem 三至四块高并发驻留瓦片 (优先最大并行输出面积，覆盖多波次甜点)
    sat_multi_blk = [
        idx for idx, (_, sm_b, g, _) in enumerate(annotated)
        if sm_b <= third_smem and g >= grid_multi_blk
    ]
    if sat_multi_blk:
        seed_indices.append(max(sat_multi_blk, key=lambda idx: (annotated[idx][3], annotated[idx][1])))
        # At equal output area, also sample the tile that leaves the most room for resident CTAs.
        seed_indices.append(max(sat_multi_blk, key=lambda idx: (annotated[idx][3], -annotated[idx][1])))

    # Seed 3: 最高网格填充度的瘦矩阵/小批次窄瓦片 (优先取同最大网格下计算密度更高的 K 分块)
    max_g_val = max(item[2] for item in annotated)
    max_g_cands = [idx for idx, item in enumerate(annotated) if item[2] == max_g_val]
    seed_indices.append(max_g_cands[-1])

    # 补充双块驻留上界、单块容量上界、最小瓦片与中位瓦片
    le_half_indices = [idx for idx, (_, sm_b, _, _) in enumerate(annotated) if sm_b <= half_smem]
    if le_half_indices:
        seed_indices.append(le_half_indices[-1])
    seed_indices.extend([max(range(n), key=lambda idx: (annotated[idx][3], -annotated[idx][1])), n - 1, 0, n // 2])

    ordered_pts: List[StrategyPoint] = []
    seen_idx = set()
    for s_i in seed_indices:
        if 0 <= s_i < n and s_i not in seen_idx:
            seen_idx.add(s_i)
            ordered_pts.append(annotated[s_i][0])

    queue = [(0, n - 1)]
    while queue:
        lo, hi = queue.pop(0)
        if hi - lo <= 1:
            continue
        mid = (lo + hi) // 2
        if mid not in seen_idx:
            seen_idx.add(mid)
            ordered_pts.append(annotated[mid][0])
        queue.append((lo, mid))
        queue.append((mid, hi))
    return ordered_pts


def _swizzle_priority(mov: MovementEngine, swz: SwizzleMode) -> int:
    if mov == MovementEngine.LSU_SCALAR_VEC:
        return 0 if swz == SwizzleMode.NONE else 1
    if swz == SwizzleMode.GLOBAL_SRC_XOR:
        return 0
    if swz == SwizzleMode.SMEM_DST_XOR:
        return 1
    if swz == SwizzleMode.NONE:
        return 2
    return 3


def _order_bucket_candidates(
    spec: KernelSpec,
    dag: AlgorithmicDAG,
    items: List[StrategyPoint],
    quota: int,
    shared_limit: int = 65536,
    cu_count: int = 104,
) -> List[StrategyPoint]:
    """分离合法 <= shared_limit 分块与超限/违约诊断分块，优先沿最优无冲突置换子流每轮抽取多档代表瓦片。"""
    eff_shared = max(1024, int(shared_limit))
    eff_cus = max(1, int(cu_count))
    min_align = min((t.alignment_bytes for t in spec.tensors), default=128)
    feasible: Dict[Tuple[int, int, int, int, int, str, int], List[Tuple[StrategyPoint, float]]] = {}
    tail_fallback: List[Tuple[StrategyPoint, float]] = []

    for pt in items:
        sm_b = _approx_strategy_smem_bytes(spec, dag, pt)
        vec_legal = pt.vector_width_bytes <= min_align
        bsm_legal = not (
            pt.movement_engine == MovementEngine.BSM_DIRECT
            and (pt.vector_width_bytes != 16 or pt.swizzle_mode == SwizzleMode.SMEM_DST_XOR)
        )
        if sm_b <= float(eff_shared) and vec_legal and bsm_legal:
            swz_pri = _swizzle_priority(pt.movement_engine, pt.swizzle_mode)
            sub_k = (
                swz_pri,
                pt.vector_width_bytes,
                pt.block_threads,
                pt.group_m,
                pt.split_k,
                pt.swizzle_mode.value,
                pt.comm_pipeline_chunks,
            )
            feasible.setdefault(sub_k, []).append((pt, sm_b))
        else:
            tail_fallback.append((pt, sm_b))

    ordered_sub_keys = sorted(
        feasible.keys(),
        key=lambda k: (
            k[0],
            -k[1],
            0 if k[4] == 1 else 1,
            0 if k[2] in {256, 512} else 1,
            -k[3],
            0 if k[2] == 256 else (1 if k[2] > 256 else 2),
            -k[4],
            -k[6],
            k[5],
        ),
    )
    sub_streams = [
        (_bisect_tile_sequence(dag, feasible[sk], shared_limit=eff_shared, cu_count=eff_cus), 4 if sk[0] == 0 else 1)
        for sk in ordered_sub_keys
    ]
    sub_cursors = [0 for _ in sub_streams]

    result: List[StrategyPoint] = []
    while len(result) < quota and sub_streams:
        progressed = False
        for s_idx, (stream, burst) in enumerate(sub_streams):
            for _ in range(burst):
                c_pos = sub_cursors[s_idx]
                if c_pos < len(stream):
                    result.append(stream[c_pos])
                    sub_cursors[s_idx] = c_pos + 1
                    progressed = True
                    if len(result) >= quota:
                        break
                else:
                    break
            if len(result) >= quota:
                break
        if not progressed:
            break

    if len(result) < quota and tail_fallback:
        for extra_pt in _bisect_tile_sequence(dag, tail_fallback, shared_limit=eff_shared, cu_count=eff_cus):
            result.append(extra_pt)
            if len(result) >= quota:
                break
    return result


def _sample_stratified_candidates(
    spec: KernelSpec,
    dag: AlgorithmicDAG,
    raw_points: List[StrategyPoint],
    max_candidates: int,
    shared_limit: int = 65536,
    cu_count: int = 104,
) -> List[StrategyPoint]:
    """按契约可行性与异步流水层级对机制桶做三档加权抽样，兼顾诊断覆盖率与主干寻优精度。"""
    buckets: Dict[Tuple, List[StrategyPoint]] = {}
    for pt in raw_points:
        b_key = (
            pt.mul_dtype,
            pt.acc_dtype,
            pt.edge_residences,
            pt.pipeline_stages,
            pt.movement_engine,
            pt.wave_role_mode,
            pt.wait_policy,
            pt.reduction_policy,
            pt.comm_order_policy,
            pt.alloc_storage_override,
            pt.use_fast_approx_trig,
        )
        buckets.setdefault(b_key, []).append(pt)

    max_pipe = max((pt.pipeline_stages for pt in raw_points), default=1)
    edge_lookup = {e.edge_id: e for e in dag.edges}
    min_align = min((t.alignment_bytes for t in spec.tensors), default=128)
    nc = spec.numerical_contract
    has_mma = any(st.kind == StageKind.MMA_LOOP for st in dag.stages)
    tensors_already_finegrained = all(
        t.storage == StorageSpace.HBM_FINEGRAINED
        for t in spec.tensors
        if t.role in {"output", "inout", "workspace"}
    )

    legal_mul_set = {
        pt.mul_dtype
        for pt in raw_points
        if pt.mul_dtype.precision_rank >= nc.min_mul_dtype.precision_rank
        and not (has_mma and pt.mul_dtype in {DType.FP8_E4M3, DType.FP8_E5M2})
    }
    fast_mma_muls = {d for d in legal_mul_set if d in {DType.FP16, DType.BF16, DType.INT8, DType.UINT8, DType.TF32}}
    preferred_muls = fast_mma_muls if (has_mma and fast_mma_muls) else (legal_mul_set or {pt.mul_dtype for pt in raw_points})

    def _bucket_tier(b_key: Tuple) -> int:
        mul_dt, acc_dt, e_res_tup, s_pipe, mov, w_role, w_pol, red_pol, _c_ord, st_ov, fast_trig = b_key
        e_res = dict(e_res_tup)
        if mul_dt.precision_rank < nc.min_mul_dtype.precision_rank or acc_dt.precision_rank < nc.min_acc_dtype.precision_rank:
            return 2
        if has_mma and mul_dt in {DType.FP8_E4M3, DType.FP8_E5M2}:
            return 2
        if mov == MovementEngine.TMA_BULK:
            return 2
        if fast_trig and (nc.require_exact_trig or spec.dynamic_stats.value_domain == ValueDomain.LARGE_ANGLE):
            return 2
        if (
            nc.require_bitwise_determinism
            and red_pol in {
                ReductionPolicy.GLOBAL_ATOMIC_DIRECT,
                ReductionPolicy.WAVE_LEADER_ATOMIC,
                ReductionPolicy.SMEM_PRIVATE_ATOMIC,
            }
            and acc_dt.is_floating
        ):
            return 2
        if nc.requires_rdma_gpu_polling and not (st_ov == StorageSpace.HBM_FINEGRAINED or tensors_already_finegrained):
            return 2

        bsm_illegal_unpack = any(
            e_res.get(eid) == ResidencePolicy.SMEM_TILE
            and eid in edge_lookup
            and edge_lookup[eid].compressed_dtype is not None
            and edge_lookup[eid].compressed_dtype != edge_lookup[eid].elem_dtype
            for eid in e_res
        )
        bsm_viable_here = (
            min_align >= 16
            and 16 in dag.vector_width_bytes_candidates
            and not bsm_illegal_unpack
            and MovementEngine.BSM_DIRECT in dag.movement_candidates
        )
        if mov == MovementEngine.BSM_DIRECT and (
            min_align < 16
            or 16 not in dag.vector_width_bytes_candidates
            or bsm_illegal_unpack
        ):
            return 2

        primary_movs = (
            {MovementEngine.BSM_DIRECT, MovementEngine.LSU_SCALAR_VEC}
            if bsm_viable_here
            else {MovementEngine.LDG_STS, MovementEngine.LSU_SCALAR_VEC}
        )
        if (
            mov in primary_movs
            and mul_dt in preferred_muls
            and s_pipe == max_pipe
            and (w_pol == WaitPolicy.DEFERRED or max_pipe == 1)
            and w_role in {WaveRoleMode.SAME_WAVE, WaveRoleMode.PINGPONG_WAVE_GROUP}
        ):
            return 0
        if (
            mov in (primary_movs | {MovementEngine.LDG_STS})
            and w_pol in {WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE if s_pipe == 1 else WaitPolicy.DEFERRED}
            and w_role in {WaveRoleMode.SAME_WAVE, WaveRoleMode.PINGPONG_WAVE_GROUP}
            and (s_pipe == max_pipe or mov in primary_movs)
        ):
            return 1
        return 2

    ordered_items = sorted(buckets.items(), key=lambda kv: _bucket_tier(kv[0]))

    base_quota = max(4, math.ceil(max_candidates / max(1, len(ordered_items))))
    tier0_quota = max(base_quota * 8, 84, max_candidates // 2)
    tier1_quota = max(base_quota * 2, 18)
    bucket_entries: List[Tuple[List[StrategyPoint], int, int]] = []
    for b_key, b_pts in ordered_items:
        tier = _bucket_tier(b_key)
        q_b = tier0_quota if tier == 0 else (tier1_quota if tier == 1 else base_quota)
        step_w = 8 if tier == 0 else (2 if tier == 1 else 1)
        bucket_entries.append(
            (_order_bucket_candidates(spec, dag, b_pts, q_b, shared_limit=shared_limit, cu_count=cu_count), step_w, tier)
        )

    sampled: List[StrategyPoint] = []
    cursors = [0 for _ in bucket_entries]

    # 第 0 轮：为主干/次级可行桶各取 1 个种子，并为诊断桶保留有界代表位（防止极端多桶耗尽全部预算）
    diag_seed_budget = min(24, max(8, max_candidates // 8))
    diag_seeded = 0
    for idx, (bl, _, tier) in enumerate(bucket_entries):
        if cursors[idx] >= len(bl):
            continue
        if tier == 2:
            if diag_seeded >= diag_seed_budget:
                continue
            diag_seeded += 1
        sampled.append(bl[cursors[idx]])
        cursors[idx] += 1
        if len(sampled) >= max_candidates:
            return sampled

    # 第 1 阶段：在契约可行的 Tier-0 (8) 与 Tier-1 (2) 桶间加权轮询抽取主干搜索点
    for allowed_tiers in ({0, 1}, {2}):
        while len(sampled) < max_candidates:
            added_any = False
            for idx, (bl, step_w, tier) in enumerate(bucket_entries):
                if tier not in allowed_tiers:
                    continue
                for _ in range(step_w):
                    if cursors[idx] < len(bl):
                        sampled.append(bl[cursors[idx]])
                        cursors[idx] += 1
                        added_any = True
                        if len(sampled) >= max_candidates:
                            return sampled
                    else:
                        break
            if not added_any:
                break
    return sampled


def _select_edge_combinations(
    dag: AlgorithmicDAG,
    edge_res_lists: List[Tuple[ResidencePolicy, ...]],
    max_combos: int = 32,
) -> List[Tuple[ResidencePolicy, ...]]:
    """Select coherent whole-graph residence profiles plus top-volume edge permutations."""
    if not edge_res_lists:
        return [()]
    total_prod = math.prod(len(r) for r in edge_res_lists)
    if total_prod <= max_combos:
        return list(itertools.product(*edge_res_lists))

    def _pick(choices: Tuple[ResidencePolicy, ...], preference: Tuple[ResidencePolicy, ...]) -> ResidencePolicy:
        for pref in preference:
            if pref in choices:
                return pref
        return choices[0]

    combos_seen: Dict[Tuple[ResidencePolicy, ...], None] = {}
    profiles = (
        (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.SMEM_TILE, ResidencePolicy.REREAD_SOURCE, ResidencePolicy.MATERIALIZE_GLOBAL),
        (ResidencePolicy.SMEM_TILE, ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.MATERIALIZE_GLOBAL),
        (ResidencePolicy.REREAD_SOURCE, ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.MATERIALIZE_GLOBAL),
        (ResidencePolicy.MATERIALIZE_GLOBAL,),
    )
    for pref in profiles:
        combos_seen[tuple(_pick(c, pref) for c in edge_res_lists)] = None

    axis_extents = {a.name: a.extent for a in dag.axes}
    multi_indices = [i for i, choices in enumerate(edge_res_lists) if len(choices) > 1]
    multi_indices.sort(
        key=lambda i: -math.prod((axis_extents.get(an, 1) for an in dag.edges[i].indexed_axes), start=1)
    )
    prefix: List[int] = []
    prod = 1
    budget = max(1, max_combos // 2)
    for idx in multi_indices:
        k = len(edge_res_lists[idx])
        if not prefix or prod * k <= budget:
            prefix.append(idx)
            prod *= k
        else:
            break

    on_chip_bg = [_pick(c, (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.SMEM_TILE)) for c in edge_res_lists]
    global_bg = [_pick(c, (ResidencePolicy.MATERIALIZE_GLOBAL,)) for c in edge_res_lists]
    prefix_lists = [edge_res_lists[i] for i in prefix]
    for bg in (on_chip_bg, global_bg):
        for vals in itertools.product(*prefix_lists):
            cand = list(bg)
            for idx, val in zip(prefix, vals):
                cand[idx] = val
            combos_seen[tuple(cand)] = None
            if len(combos_seen) >= max_combos:
                return list(combos_seen)
    return list(combos_seen)[:max_combos]


def _generate_for_single_dag(
    spec: KernelSpec,
    dag: AlgorithmicDAG,
    max_candidates: int,
    wave_size: int = 64,
    available_units=None,
    shared_limit: int = 65536,
    cu_count: int = 104,
) -> List[StrategyPoint]:
    # 1. 空间切分轴 T: 各问题维的分块候选笛卡尔积
    axis_names = [ax.name for ax in dag.axes]
    axis_tile_lists: List[Sequence[int]] = []
    for ax in dag.axes:
        cands = [t for t in ax.tile_candidates if t > 0]
        if not cands:
            cands = [max(1, min(ax.extent, 64))]
        # 若分块超过维度上限，保留不超过上限的分块（单行/窄维补充精确跨度）及最小对齐上界（如 MMA 16 对齐）
        le_cands = [t for t in cands if t <= ax.extent]
        gt_cands = [t for t in cands if t > ax.extent]
        if not le_cands and ax.extent > 0 and ax.role != AxisRole.REDUCTION:
            le_cands = [ax.extent]
        kept = le_cands + ([min(gt_cands)] if gt_cands else [])
        filtered = sorted(set(kept)) if kept else sorted(set(cands))
        axis_tile_lists.append(filtered)

    tile_combos = list(itertools.product(*axis_tile_lists)) if axis_tile_lists else [()]

    # 2. 中间态驻留轴 P: 每条有向边的允许驻留策略笛卡尔积（高边缘图采用连贯全图与大张量边组合）
    edge_ids = [e.edge_id for e in dag.edges]
    edge_res_lists = [e.allowed_residences for e in dag.edges]
    edge_combos = _select_edge_combinations(dag, edge_res_lists, max_combos=32)

    # 检查算子是否含可进 Shared 的访问、是否含归约维、是否含跨卡通信阶段
    has_smem_stageable = any(
        acc.can_stage_in_smem for st in dag.stages for acc in st.accesses
    ) or any(
        ResidencePolicy.SMEM_TILE in e.allowed_residences
        or ResidencePolicy.SMEM_COMPRESSED in e.allowed_residences
        for e in dag.edges
    )
    has_reduction_axis = any(ax.role == AxisRole.REDUCTION for ax in dag.axes)
    has_comm_stage = any(
        st.kind in {StageKind.COLLECTIVE_COMM, StageKind.P2P_RDMA} for st in dag.stages
    )

    mul_cands, acc_cands = _infer_default_dtypes(spec, dag)
    online = dense_online_attention_detail(spec, dag.stages[0], dag.axis_map()) if len(dag.stages) == 1 else None
    split_counts = tuple(s for s in dag.split_k_candidates if s > 1) or (2,)

    # 若契约涉及跨机 RDMA GPU 常驻轮询，同时枚举默认显存与 Finegrained 显存以验证硬剪枝拦截能力
    if spec.numerical_contract.requires_rdma_gpu_polling:
        storage_overrides: Tuple[Optional[StorageSpace], ...] = (
            None,
            StorageSpace.HBM_FINEGRAINED,
        )
    else:
        storage_overrides = (None,)

    # 对 tile_combos 先锚定首尾与中点再二分排列，确保触及构建上限时仍完整覆盖最小与最大瓦片极值
    if len(tile_combos) > 4:
        tc_n = len(tile_combos)
        tc_order = [0, tc_n - 1, tc_n // 2]
        tc_seen = set(tc_order)
        tc_q = [(0, tc_n - 1)]
        while tc_q:
            lo, hi = tc_q.pop(0)
            if hi - lo <= 1:
                continue
            mid = (lo + hi) // 2
            if mid not in tc_seen:
                tc_seen.add(mid)
                tc_order.append(mid)
            tc_q.append((lo, mid))
            tc_q.append((mid, hi))
        tile_combos = [tile_combos[i] for i in tc_order]

    raw_points: List[StrategyPoint] = []
    seen = set()
    hard_build_cap = max(max_candidates * 12, 30000)
    cap_hit = False

    for t_vals in tile_combos:
        if cap_hit:
            break
        tile_pairs = tuple(zip(axis_names, t_vals))
        tile_splits = split_counts
        if online:
            seq = dag.stages[0].reduction_axes[0]
            length = online["sequence_capacity"]
            if online["causal_upper_left"]:
                length = min(length, online["query_length"])
            # A split owns whole KV panels. Empty partitions add no parallel work.
            panels = math.ceil(length / dict(tile_pairs)[seq])
            tile_splits = tuple(s for s in split_counts if s <= panels)
        for blk_thr in dag.block_threads_candidates:
            if cap_hit:
                break
            for gm in dag.group_m_candidates:
                if cap_hit:
                    break
                for e_vals in edge_combos:
                    edge_pairs = tuple(zip(edge_ids, e_vals))
                    uses_smem_edge = any(
                        r in {ResidencePolicy.SMEM_TILE, ResidencePolicy.SMEM_COMPRESSED}
                        for r in e_vals
                    )
                    for mov in dag.movement_candidates:
                        uses_smem = uses_smem_edge or (
                            has_smem_stageable
                            and mov in {MovementEngine.LDG_STS, MovementEngine.BSM_DIRECT, MovementEngine.TMA_BULK}
                        )
                        pipe_cands = dag.pipeline_stages_candidates if uses_smem else (1,)
                        swz_cands = dag.swizzle_candidates if uses_smem else (SwizzleMode.NONE,)
                        wait_cands = dag.wait_policy_candidates if uses_smem else (WaitPolicy.IMMEDIATE,)

                        for s_pipe in pipe_cands:
                            eff_wait_cands = wait_cands if s_pipe >= 2 or mov == MovementEngine.BSM_DIRECT else (WaitPolicy.IMMEDIATE,)
                            for w_role in dag.wave_role_candidates:
                                for w_pol in eff_wait_cands:
                                    comm_orders = dag.comm_order_candidates if has_comm_stage else (CommOrderPolicy.SERIAL,)
                                    for c_ord in comm_orders:
                                        if c_ord in {
                                            CommOrderPolicy.EXPERT_CHUNK_PIPELINE,
                                            CommOrderPolicy.TOKEN_CHUNK_PIPELINE,
                                        }:
                                            c_chunks_list = tuple(c for c in dag.comm_chunks_candidates if c >= 2) or (2,)
                                        else:
                                            c_chunks_list = (1,)
                                        for c_chk in c_chunks_list:
                                            vec_cands = (
                                                (16,)
                                                if (
                                                    mov == MovementEngine.BSM_DIRECT
                                                    and 16 in dag.vector_width_bytes_candidates
                                                )
                                                else dag.vector_width_bytes_candidates
                                            )
                                            for vec_b in vec_cands:
                                                for swz in swz_cands:
                                                    for red_pol in dag.reduction_candidates:
                                                        if (
                                                            red_pol == ReductionPolicy.SPLIT_K_DETERMINISTIC
                                                            and has_reduction_axis
                                                        ):
                                                            sk_list = tile_splits
                                                        else:
                                                            sk_list = (1,)
                                                        for sk in sk_list:
                                                            for mul_dt in mul_cands:
                                                                for acc_dt in acc_cands:
                                                                    for fast_trig in dag.use_fast_approx_trig_candidates:
                                                                        for st_ov in storage_overrides:
                                                                            pt = StrategyPoint(
                                                                                dag_id=dag.dag_id,
                                                                                tile_sizes=tile_pairs,
                                                                                block_threads=blk_thr,
                                                                                group_m=gm,
                                                                                edge_residences=edge_pairs,
                                                                                pipeline_stages=s_pipe,
                                                                                wave_role_mode=w_role,
                                                                                wait_policy=w_pol,
                                                                                comm_order_policy=c_ord,
                                                                                comm_pipeline_chunks=c_chk,
                                                                                movement_engine=mov,
                                                                                vector_width_bytes=vec_b,
                                                                                swizzle_mode=swz,
                                                                                alloc_storage_override=st_ov,
                                                                                mul_dtype=mul_dt,
                                                                                acc_dtype=acc_dt,
                                                                                use_fast_approx_trig=fast_trig,
                                                                                reduction_policy=red_pol,
                                                                                split_k=sk,
                                                                            )
                                                                            if pt not in seen:
                                                                                seen.add(pt)
                                                                                raw_points.append(pt)
                                                                            if len(raw_points) >= hard_build_cap:
                                                                                cap_hit = True
                                                                                break
                                                                        if cap_hit:
                                                                            break
                                                                    if cap_hit:
                                                                        break
                                                                if cap_hit:
                                                                    break
                                                            if cap_hit:
                                                                break
                                                        if cap_hit:
                                                            break
                                                    if cap_hit:
                                                        break
                                                if cap_hit:
                                                    break
                                            if cap_hit:
                                                break
                                        if cap_hit:
                                            break
                                    if cap_hit:
                                        break
                                if cap_hit:
                                    break
                            if cap_hit:
                                break
                        if cap_hit:
                            break
                    if cap_hit:
                        break
    # A flat launch has one row-vector group per lane. Its one-dimensional
    # grid crosses logical row boundaries, so axis tile combinations cannot
    # express it. Keep the axis tiles as independent candidates.
    element_bytes = row_vector_element_bytes(spec, dag)
    if element_bytes:
        packed = {}
        axes = dag.stages[0].active_axes
        for index, point in enumerate(raw_points):
            if point.movement_engine != MovementEngine.LSU_SCALAR_VEC:
                continue
            width = point.vector_width_bytes // element_bytes
            if not width:
                continue
            raw_points[index] = replace(point, axis_vector_elements=width)
            tile = tuple((axis, point.block_threads * width if axis == axes[-1] else 1)
                         for axis in axes)
            candidate = replace(point, tile_sizes=tile, row_vector_elements=width)
            packed[candidate] = None
        raw_points.extend(packed)
    operands = linear_operands(spec, dag)
    if operands:
        dense, _, output = operands
        eb = int(max(t.dtype.bytes_exact for t in [*dense, output]))
        axes = dag.stages[0].active_axes
        linear = {}
        for point in raw_points:
            if point.movement_engine != MovementEngine.LSU_SCALAR_VEC:
                continue
            width = point.vector_width_bytes // eb
            if not width or any(t.alignment_bytes < width * t.dtype.bytes_exact for t in [*dense, output]):
                continue
            tile = tuple((axis, point.block_threads * width if axis == axes[-1] else 1) for axis in axes)
            linear[replace(point, tile_sizes=tile, linear_vector_elements=width,
                           row_vector_elements=0, axis_vector_elements=0)] = None
        raw_points.extend(linear)
    raw_points.extend(selection_tiles(dag, raw_points, wave_size))
    raw_points.extend(gather_wave_candidates(spec, dag, raw_points, wave_size))
    wave_plans = wave_row_candidates(spec, dag, raw_points, wave_size, available_units)
    if dag.dag_id == "wave_map_reduction":
        return wave_plans
    raw_points.extend(wave_plans)
    if len(raw_points) <= max_candidates:
        return raw_points
    return _sample_stratified_candidates(
        spec, dag, raw_points, max_candidates,
        shared_limit=shared_limit, cu_count=cu_count,
    )
