"""访存子系统白盒物理模型：多级流量分解、8 MiB L2 瓦片复用与 Little's Law 有效带宽计算。

对应校准数据源（严格限定第 0~5 模块）：
- 模块 1.2 / 2.1：大块渐近读写带宽 BW_asym、纯读渐近上限与固定包络；
- 模块 2.2 / 2A：远端空载延迟 Lat_0、半饱和在途字节数 V_{1/2}、单 Wave 基准在途字节与 L2 向量带宽；
- 模块 2B：步长扇区分裂保留率表与访问宽度×首地址对齐保留率表；
- 模块 2.4：片上 Shared Memory 无冲突与 32 路冲突带宽。
"""


from dataclasses import dataclass, field
import math
from typing import Dict, Optional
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
    MovementEngine,
    StageKind,
    SwizzleMode,
    WaitPolicy,
)
from .row_gather import has_retained_memory_window
from .matrix_issue import _load_rate
from .matrix_producer_cadence import residency_cohorts
from .cta_stripes import StripePhase, cta_stripe_phases
from .physical_layout import panel_read_stride
from .serial_reduction import serial_lane_packet
from .stage_graph import is_stage_standalone_kernel, resolve_stage_axes
from .memory_traffic import (
    StageTrafficStats,
    _matrix_panel_hbm_bytes,
    access_projection,
    compute_stage_traffic,
    count_swizzled_unique_2d,
    indexed_slice_geometry,
    tensor_row_stride_align_bytes,
)


@dataclass
class MemoryDurationResult:
    """单个计算子阶段的访存耗时与单核存储端口并发状态输出。"""
    t_hbm_us: float
    t_l2_xbar_us: float
    t_l2_marginal_us: float
    t_mem_net_us: float
    eff_hbm_bw_reported_gbs: float
    ideal_mem_us: float
    active_waves_chip: int
    per_wave_inflight_bytes: float
    per_thr_inflight_bytes: float
    co_resident_blocks: int
    has_smem_conflict_risk: bool
    hw_smem_cu_gbs: float
    v_half_smem_cu_bytes: float
    hbm_read_bw_by_cohort_gbs: Dict[int, float] = field(default_factory=dict)
    stripe_phases: tuple[StripePhase, ...] = ()
    tail_per_wave_inflight_bytes: float = 0.0
    tail_memory_us: float = 0.0


def lookup_stride_retention(
    lut: Dict[str, float],
    sector_factor: float,
    stride_elems: int,
) -> float:
    """根据最内层访问步长或间接寻址扇区分裂因子插值计算带宽保留系数。"""
    eff_stride = max(float(stride_elems), float(sector_factor))
    if eff_stride <= 1.05:
        return 1.0
    if eff_stride >= 64.0:
        r64 = lut.get("64", 0.105)
        rperm = lut.get("permutation", 0.044)
        alpha = min(1.0, (eff_stride - 64.0) / 64.0)
        return r64 * (1.0 - alpha) + rperm * alpha

    keys = sorted((int(k), v) for k, v in lut.items() if k.isdigit())
    for i in range(len(keys) - 1):
        s0, v0 = keys[i]
        s1, v1 = keys[i + 1]
        if s0 <= eff_stride <= s1:
            t = (math.log2(eff_stride) - math.log2(s0)) / max(1e-9, math.log2(s1) - math.log2(s0))
            return v0 * (1.0 - t) + v1 * t
    return keys[-1][1]


def lookup_width_alignment_retention(
    lut: Dict[str, float],
    vec_bytes: int,
    min_align_bytes: int,
) -> float:
    """根据向量事务字节宽度与最小首地址对齐模数查表计算带宽保留系数。"""
    w = min(16, max(1, vec_bytes))
    w_key = str(1 << (w.bit_length() - 1))
    off_mod = 0 if min_align_bytes >= 64 else min_align_bytes
    for cand_off in (0, 4, 16, 32, 64):
        if off_mod == cand_off:
            val = lut.get(f"{w_key}__{cand_off}")
            if val is not None:
                return val
    fallback_off = "0" if min_align_bytes >= 64 else ("4" if w <= 4 else "16")
    return lut.get(f"{w_key}__{fallback_off}", lut.get(f"{w_key}__0", 0.80))


def lookup_hbm_active_wave_bw_gbs(profile: HardwareProfile, active_waves: float) -> Optional[float]:
    """Interpolate measured HBM read bandwidth vs chip-wide active wave count."""
    points = (profile.supplement or {}).get("hbm_active_wave_bw", {}).get("points")
    if not points:
        return None
    w_first, bw_first = float(points[0][0]), float(points[0][1])
    if active_waves <= w_first:
        return bw_first * max(1.0, float(active_waves)) / max(1.0, w_first)
    for p0, p1 in zip(points, points[1:]):
        w0, bw0 = float(p0[0]), float(p0[1])
        w1, bw1 = float(p1[0]), float(p1[1])
        if w0 <= active_waves <= w1:
            t = (float(active_waves) - w0) / max(1.0, w1 - w0)
            return bw0 + t * (bw1 - bw0)
    return None


@dataclass
class _CoalescedStreams:
    window_bytes: float
    working_lanes: int
    hbm_reads: float
    l2_reads: float
    load_requests: float
    rate_curve: dict
    coalesced_stores: bool
    gathered_rows: bool
    independent_subword_outputs: bool


def _coalesced_stream_window(stage, strategy, spec, dag, r_width, w_width, traffic, profile, serial_packet):
    """Full-line row loads, separately from projected indices and parameters."""
    q = profile.quota
    curves = (profile.compute.matrix_load_issue or {}).get("requests_per_us", {}).get("ldg", {})
    # Explicit lane mappings have their own packed/scalar request counts,
    # directional bandwidths and packet tails in pointwise_memory_issue.
    if strategy.linear_vector_elements or strategy.row_vector_elements or strategy.axis_vector_elements:
        return None
    if (stage.kind not in (StageKind.SIMT_LOOP, StageKind.REDUCTION_LOOP, StageKind.GATHER_SCATTER)
            or strategy.movement_engine != MovementEngine.LSU_SCALAR_VEC
            or not traffic.operand_read_bytes or not stage.active_axes or traffic.smem_rw_bytes):
        return None

    axes, tensors = dag.axis_map(), spec.tensor_map()

    writes = [a for a in stage.accesses if "write" in a.access_mode and a.indexed_axes]
    inner = writes[0].indexed_axes[-1] if writes else stage.active_axes[-1]
    # An index shared by every column selects a row. The full-line checks
    # below then apply to the row payload even without a primitive-level plan.
    read_only_gather = (stage.kind == StageKind.GATHER_SCATTER and r_width == 4
                        and traffic.hbm_write_bytes <= 0.02 * traffic.total_hbm_bytes)
    curve = curves.get(str(r_width), {})
    if not curve and not read_only_gather:
        return None
    row_index = read_only_gather and any(
        a.access_mode == "read" and not a.is_indirect_gather and a.indexed_axes and inner not in a.indexed_axes
        and a.tensor_name in tensors and not tensors[a.tensor_name].dtype.is_floating for a in stage.accesses
    )
    tiles = strategy.tile_dict()
    reads = {}
    coalesced_stores = 0
    gathered_rows = False
    working_lanes = 0
    for access in stage.accesses:
        tensor = tensors.get(access.tensor_name)
        if (tensor is None or not tensor.shape or access.indexed_axes[-1:] != (inner,)
                or access.grouped_axes or access.halo_pad_per_tile):
            continue
        stride = tensor.physical_strides[-1] if tensor.physical_strides else tensor.stride_elements
        elem = tensor.dtype.bytes_exact
        if (stride != 1 or (not tensor.physical_strides and tensor.layout.value != "row_major")
                or access.elements_per_point != 1 or access.bytes_per_point not in (None, elem)):
            continue
        width = r_width if access.access_mode == "read" else w_width
        tile = min(tensor.shape[-1], tiles.get(inner, tensor.shape[-1]))
        span = tile * elem
        wave_bytes = q.wave_size * width
        if (not span or span % q.cache_line_bytes or tensor.shape[-1] * elem % q.cache_line_bytes
                or wave_bytes % q.cache_line_bytes or tensor_row_stride_align_bytes(tensor, elem) % q.cache_line_bytes):
            continue
        if access.access_mode == "write" and not access.is_indirect_gather:
            coalesced_stores += 1
        if access.access_mode != "read" or set(access.indexed_axes) != set(stage.active_axes):
            continue
        if access.is_indirect_gather:
            if not traffic.gather_wave_requests:
                outer_index = (row_index if access.slice_dim is None
                               else access.slice_dim % len(tensor.shape) != len(tensor.shape) - 1)
                if not (read_only_gather and outer_index and len(tensor.shape) >= 2
                        and tensor.shape[-1] == axes[inner].extent):
                    continue
            gathered_rows = True

        # An independent wave request can end midway through a row tile.
        # Account for the remaining live lanes in the final stripe.
        periods, tail = divmod(tensor.shape[-1], tile)
        waves = periods * math.ceil(span / wave_bytes) + math.ceil(tail * elem / wave_bytes)
        reads[access.tensor_name] = tensor.shape[-1] * elem / waves
        if serial_packet:
            working_lanes = serial_packet.working_lanes
        else:
            tile_elements = math.prod(min(axes[a].extent, tiles.get(a, axes[a].extent)) for a in access.indexed_axes)
            working_lanes = max(working_lanes, math.ceil(tile_elements * elem / width))

    # Wide independent LDGs have a larger window than the single-stream probe.
    # The ordinary single-input copy keeps its measured 1R1W bandwidth.
    single_copy_stream = (len(traffic.operand_read_bytes) == 1
                          and any(set(a.indexed_axes) == set(stage.active_axes) for a in writes))
    if not reads or not (curve or gathered_rows) or (len(reads) == 1 and (r_width > 4 or single_copy_stream)):
        return None
    hbm = l2 = requests = 0.0
    for name, payload in reads.items():
        operand_hbm, operand_l2 = traffic.operand_read_bytes[name]
        hbm += operand_hbm
        l2 += operand_l2
        requests += (operand_hbm + operand_l2) / payload
    aligned_stores = bool(writes) and coalesced_stores == len(writes) and traffic.materialized_write_stride == 1
    independent_outputs = False
    if (aligned_stores and len(writes) == 1 and r_width == w_width < 4 and len(reads) > 1
            and stage.kind == StageKind.SIMT_LOOP and not stage.op_counts.serial_dep_unit and not gathered_rows
            and not any(stage.stage_id in (edge.src_stage_id, edge.dst_stage_id) for edge in dag.edges)
            and len(reads) + 1 == len(stage.accesses)):
        _, reductions = resolve_stage_axes(dag, stage, strategy)
        output = tensors[writes[0].tensor_name]
        shape = tuple(axes[a].extent for a in stage.active_axes)
        # Every lane needs a second independent output, including the last CTA
        # along each axis. A single read feeding a single store remains a copy.
        tile_shape = (tiles.get(a, n) for a, n in zip(stage.active_axes, shape))
        min_points = math.prod(n % tile or tile for n, tile in zip(shape, tile_shape))
        independent_outputs = (
            not reductions and output.name not in reads
            and min_points * output.dtype.bytes_exact >= 2 * strategy.block_threads * w_width
            and all(a.indexed_axes == stage.active_axes for a in stage.accesses)
            and all(t.shape == shape and t.is_physically_dense() and t.dtype.bytes_exact == output.dtype.bytes_exact
                    for t in (tensors[a.tensor_name] for a in stage.accesses))
        )
    return _CoalescedStreams(sum(reads.values()), min(working_lanes, strategy.block_threads),
                             hbm, l2, requests, curve, aligned_stores, gathered_rows, independent_outputs)


def _buffered_panel_bytes_per_wave(
    *,
    total_staged_bytes: float,
    grid_blocks: int,
    reduction_panels: int,
    split_k: int,
    pipeline_stages: int,
    shared_bytes_per_cta: int,
    waves_per_cta: int,
) -> float:
    """Bound the average request window per wave using work and resident buffer capacity."""
    bytes_per_cta = total_staged_bytes / grid_blocks
    panel_bytes = bytes_per_cta * split_k / reduction_panels
    window_bytes = min(bytes_per_cta, pipeline_stages * panel_bytes, shared_bytes_per_cta)
    return window_bytes / waves_per_cta


def evaluate_memory_subsystem_duration(
    *,
    spec: KernelSpec,
    dag: AlgorithmicDAG,
    stage: StageNode,
    strategy: StrategyPoint,
    occ: OccupancyMetrics,
    profile: HardwareProfile,
    traffic: StageTrafficStats,
    clk_ghz: float,
    packet_issue=None,
    independent_packets=0,
    force_unfused_stages: bool = False,
) -> MemoryDurationResult:
    """代入 Little's Law 全片在途字节与单 CU L2 切片饱和度，计算阶段净访存耗时 T_mem_net。"""
    serial_packet = serial_lane_packet(spec, dag, stage, strategy) if not traffic.smem_rw_bytes else None
    args = dict(spec=spec, dag=dag, stage=stage, strategy=strategy, occ=occ, profile=profile, traffic=traffic,
                clk_ghz=clk_ghz, packet_issue=packet_issue, independent_packets=independent_packets,
                force_unfused_stages=force_unfused_stages, serial_packet=serial_packet)
    phases = ()
    if not (packet_issue or dag.is_framework_baseline or (force_unfused_stages and stage.primitive_ids)):
        phases = cta_stripe_phases(spec, dag, stage, strategy, traffic, profile.quota.wave_size, serial_packet)
    if not phases:
        return _evaluate_memory_phase(**args)

    # Price each phase at its own working-wave count. The traffic ledger and
    # launch geometry describe the entire stage and are shared by both phases.
    results = [_evaluate_memory_phase(**args, phase=p) for p in phases]
    result = results[0]
    result.stripe_phases = phases
    result.tail_memory_us = phases[-1].work_fraction * results[-1].t_mem_net_us
    result.tail_per_wave_inflight_bytes = results[-1].per_wave_inflight_bytes
    for key in ("t_hbm_us", "t_l2_xbar_us", "t_l2_marginal_us", "t_mem_net_us"):
        setattr(result, key, sum(p.work_fraction * getattr(r, key) for p, r in zip(phases, results)))
    if result.t_hbm_us:
        result.eff_hbm_bw_reported_gbs = traffic.total_hbm_bytes / (1000 * result.t_hbm_us)
    return result


def _evaluate_memory_phase(*, spec, dag, stage, strategy, occ, profile, traffic, clk_ghz, packet_issue,
                           independent_packets, force_unfused_stages, serial_packet, phase: Optional[StripePhase] = None):
    q = profile.quota
    mem_p = profile.memory

    hbm_read_b = traffic.hbm_read_bytes
    hbm_write_b = traffic.hbm_write_bytes
    l2_only_b = traffic.l2_only_bytes
    total_hbm_b = traffic.total_hbm_bytes

    write_share = hbm_write_b / max(1.0, total_hbm_b)
    read_share = hbm_read_b / max(1.0, total_hbm_b)
    if read_share <= 0.01:
        asym_bw = mem_p.hbm_peak_bw_write_only_gbs
    elif (
        write_share < 0.05
        and strategy.movement_engine != MovementEngine.LDG_STS
        and not (stage.kind == StageKind.MMA_LOOP and strategy.mul_dtype.bytes_exact > 2.0)
    ):
        # 单向纯读流无 DQ 读写翻转气泡（非寄存器中转搬运路径），连续过渡至两读一写实测带宽
        bw_uni_read = max(mem_p.hbm_peak_bw_read_only_vec4_gbs, mem_p.hbm_peak_bw_1r1w_vec4_gbs * 1.085)
        turn_alpha = write_share / 0.05
        asym_bw = bw_uni_read * (1.0 - turn_alpha) + mem_p.hbm_peak_bw_2r1w_vec4_gbs * turn_alpha
    elif write_share <= 0.01:
        asym_bw = mem_p.hbm_peak_bw_read_only_vec4_gbs
    elif hbm_read_b >= 1.6 * hbm_write_b:
        asym_bw = mem_p.hbm_peak_bw_2r1w_vec4_gbs
    else:
        asym_bw = mem_p.hbm_peak_bw_1r1w_vec4_gbs

    if packet_issue and not hbm_write_b:
        asym_bw = mem_p.hbm_peak_bw_read_only_vec4_gbs
    ideal_mem_us = (total_hbm_b / (max(asym_bw, mem_p.hbm_peak_bw_1r1w_vec4_gbs) * 1e9)) * 1e6

    n_conc_blocks = min(occ.grid_blocks, q.cu_count * occ.blocks_per_cu_residency)
    active_waves_chip = n_conc_blocks * max(1, strategy.block_threads // q.wave_size)
    active_lanes_per_cta = strategy.block_threads
    if strategy.axis_vector_elements:
        tiles = strategy.tile_dict()
        axes = dag.axis_map()
        outer = math.prod(min(tiles[axis], axes[axis].extent) for axis in stage.active_axes[:-1])
        last = stage.active_axes[-1]
        columns = min(tiles[last], axes[last].extent)
        groups = outer * math.ceil(columns / strategy.axis_vector_elements)
        active_lanes_per_cta = min(active_lanes_per_cta, groups)
        active_waves_chip = n_conc_blocks * math.ceil(active_lanes_per_cta / q.wave_size)
    eff_vec_bytes = traffic.stage_vec_bytes if traffic.stage_vec_bytes is not None else strategy.vector_width_bytes
    tmap = spec.tensor_map()
    full_par_reads_eb = [
        max(1, int(round(tmap[a.tensor_name].dtype.bytes_exact)))
        for a in stage.accesses
        if "read" in a.access_mode
        and a.bytes_per_point is None
        and a.tensor_name in tmap
        and len(a.indexed_axes) >= len(stage.active_axes)
    ]
    r_min_elem_b = min(full_par_reads_eb) if full_par_reads_eb else 0
    if r_min_elem_b > max(1, int(traffic.out_elem_bytes)) and traffic.out_elem_bytes > 0:
        vec_el_rw = max(1, int(eff_vec_bytes) // max(1, int(traffic.out_elem_bytes)))
        r_vec_bytes = min(16, max(int(eff_vec_bytes), vec_el_rw * r_min_elem_b))
        w_vec_bytes = int(eff_vec_bytes)
        rw_eff_vec_b = read_share * float(r_vec_bytes) + write_share * float(w_vec_bytes)
    else:
        r_vec_bytes = int(eff_vec_bytes)
        w_vec_bytes = int(eff_vec_bytes)
        rw_eff_vec_b = float(eff_vec_bytes)
    vec_inflight_mult = min(1.0, (max(1.0, rw_eff_vec_b) / 16.0) ** 0.35)
    # A gather packet consumed by its only sum does not create another
    # buffered tile or double the number of memory requests in flight.
    has_reg_retain = has_retained_memory_window(spec, dag, strategy, stage)

    slices = {
        access.tensor_name: indexed_slice_geometry(tmap[access.tensor_name], access.slice_dim, q.cache_line_bytes)
        for access in stage.accesses if access.slice_dim is not None and access.tensor_name in tmap
    }
    max_indirect_span_b = 0.0
    min_indirect_row_b: Optional[float] = None
    has_ind_read_gs = False
    for acc in stage.accesses:
        if acc.is_indirect_gather:
            if "read" in acc.access_mode:
                has_ind_read_gs = True
            t_in = tmap.get(acc.tensor_name)
            if t_in is not None:
                max_indirect_span_b = max(max_indirect_span_b, t_in.logical_bytes)
                if "read" in acc.access_mode or "write" in acc.access_mode:
                    rb_in = (
                        float(t_in.shape[-1]) * t_in.dtype.bytes_exact
                        if len(t_in.shape) >= 2
                        else t_in.dtype.bytes_exact
                    )
                    if acc.tensor_name in slices:
                        rb_in = slices[acc.tensor_name][0]
                    min_indirect_row_b = rb_in if min_indirect_row_b is None else min(min_indirect_row_b, rb_in)

    tiles_d = strategy.tile_dict()
    red_names_set = (
        set(stage.reduction_axes)
        if stage.reduction_axes is not None
        else {ax.name for ax in dag.axes if ax.role == AxisRole.REDUCTION}
    )
    par_tile_elems = math.prod(
        (max(1, tiles_d.get(an, 1)) for an in stage.active_axes if an not in red_names_set),
        start=1,
    )
    if serial_packet:
        active_lanes_per_cta = serial_packet.working_lanes
        active_waves_chip = n_conc_blocks * math.ceil(active_lanes_per_cta / q.wave_size)
    elif (
        stage.kind == StageKind.SIMT_LOOP
        and not strategy.axis_vector_elements
        and not any(an in red_names_set for an in stage.active_axes)
        and par_tile_elems >= 1
    ):
        active_lanes_per_cta = min(active_lanes_per_cta, par_tile_elems)
        active_waves_chip = n_conc_blocks * max(1, math.ceil(active_lanes_per_cta / q.wave_size))

    is_standalone_prim = is_stage_standalone_kernel(dag, stage, strategy, force_unfused_stages)

    load_stages = strategy.pipeline_stages
    if load_stages > 1 and stage.kind == StageKind.REDUCTION_LOOP and not traffic.smem_stage_load_bytes:
        # A reduction that consumes its entire partition in one tile cannot
        # prefetch another input tile. Shared reduction scratch is not a load slot.
        _, reduced = resolve_stage_axes(dag, stage, strategy, force_unfused_stages)
        panels = math.prod(math.ceil(ax.extent / tiles_d.get(ax.name, ax.extent)) for ax in reduced)
        load_stages = min(load_stages, math.ceil(panels / strategy.split_k))
    buffered_matrix_copy = (stage.kind == StageKind.MMA_LOOP and strategy.movement_engine == MovementEngine.BSM_DIRECT
                            and stage.op_counts.tile_rescaling_unit is None and traffic.smem_stage_load_bytes > 0
                            and strategy.pipeline_stages >= 2 and strategy.wait_policy == WaitPolicy.DEFERRED)
    if load_stages >= 2 and strategy.wait_policy == WaitPolicy.DEFERRED:
        pipe_inflight_mult = 3.0 if strategy.movement_engine == MovementEngine.BSM_DIRECT else 2.0
        if buffered_matrix_copy:
            # Deferred BSM loads can issue into successive buffers. A stage with
            # online rescaling has a carried dependency between panel consumers.
            parallel, reduction_axes = resolve_stage_axes(dag, stage, strategy, force_unfused_stages)
            panel_count = math.prod(
                math.ceil(axis.extent / tiles_d.get(axis.name, axis.extent)) for axis in reduction_axes
            )
            loading_waves = math.ceil(strategy.block_threads / q.wave_size)
            if len(parallel) >= 2 and len(reduction_axes) == 1:
                from .matrix_issue import panel_loading_waves
                loading_waves = panel_loading_waves(spec, dag, stage, strategy, parallel, reduction_axes[0],
                                                    q.wave_size, force_unfused_stages) or loading_waves
            active_waves_chip = n_conc_blocks * loading_waves
            wave_window = _buffered_panel_bytes_per_wave(
                total_staged_bytes=traffic.smem_stage_load_bytes,
                grid_blocks=occ.grid_blocks,
                reduction_panels=panel_count,
                split_k=strategy.split_k,
                pipeline_stages=strategy.pipeline_stages,
                shared_bytes_per_cta=occ.shared_mem_bytes_per_block,
                waves_per_cta=loading_waves,
            )
            if has_ind_read_gs:
                # A dependent address load can delay the next panel. Retain the
                # existing indirect-load estimate until its issue depth is known.
                wave_window = min(wave_window, 18.0 * mem_p.inflight_bytes_per_wave_base)
            pipe_inflight_mult = max(pipe_inflight_mult, wave_window / mem_p.inflight_bytes_per_wave_base)
    elif has_reg_retain and occ.spill_bytes_per_thread == 0:
        pipe_inflight_mult = 2.0
    elif (
        stage.kind == StageKind.GATHER_SCATTER
        and traffic.atomic_updates == 0
        and min_indirect_row_b is not None
        and min_indirect_row_b >= 256.0
    ):
        if not has_ind_read_gs:
            grid_sat_gs = min(1.0, occ.grid_blocks / float(max(1, q.cu_count * 8)))
            pipe_inflight_mult = 2.2 + 3.8 * (grid_sat_gs ** 2)
        else:
            pipe_inflight_mult = 2.2
    elif stage.kind == StageKind.SIMT_LOOP:
        if is_standalone_prim and "cvt" in stage.op_counts.per_iter_ops and traffic.smem_rw_bytes == 0:
            grid_sat_cvt = min(1.0, occ.grid_blocks / float(max(1, q.cu_count * 8)))
            pipe_inflight_mult = (0.85 + 2.35 * (grid_sat_cvt ** 1.5)) if eff_vec_bytes >= 8 else 0.85
        elif is_standalone_prim and eff_vec_bytes >= 16 and traffic.smem_rw_bytes == 0:
            cu_fill = occ.active_cu_count / float(max(1, q.cu_count))
            unroll_vecs = min(
                4.0,
                max(
                    1.0,
                    (par_tile_elems * max(1, traffic.out_elem_bytes))
                    / float(max(1, strategy.block_threads * eff_vec_bytes)),
                ),
            )
            pipe_inflight_mult = max(1.25 + 2.75 * (cu_fill ** 2), 1.25 * (unroll_vecs ** 0.62))
        elif is_standalone_prim and eff_vec_bytes == 8 and traffic.smem_rw_bytes == 0:
            cu_fill = occ.active_cu_count / float(max(1, q.cu_count))
            pipe_inflight_mult = 1.25 + 1.35 * (cu_fill ** 2)
        elif (
            is_standalone_prim
            and eff_vec_bytes == 4
            and traffic.smem_rw_bytes == 0
            and strategy.block_threads <= q.wave_size
            and traffic.layout_plan is not None
            and traffic.layout_plan.mode == "joint_coalesced"
        ):
            cu_fill = occ.active_cu_count / float(max(1, q.cu_count))
            pipe_inflight_mult = 1.25 + 1.25 * (cu_fill ** 2)
        else:
            pipe_inflight_mult = 1.25
    elif (
        stage.kind == StageKind.REDUCTION_LOOP
        and par_tile_elems == 1
        and occ.max_blocks_on_busiest_cu == 1
        and not has_reg_retain
        and traffic.smem_rw_bytes == 0
    ):
        pipe_inflight_mult = 0.72
    elif (
        is_standalone_prim
        and stage.kind == StageKind.REDUCTION_LOOP
        and (eff_vec_bytes >= 16 or strategy.vector_width_bytes >= 16)
        and traffic.smem_rw_bytes == 0
    ):
        grid_sat = min(1.0, occ.grid_blocks / float(max(1, q.cu_count * 8)))
        pipe_inflight_mult = 1.0 + 3.0 * (grid_sat ** 2)
        if par_tile_elems > 1 and eff_vec_bytes >= 16 and write_share < 0.10:
            red_tile_elems = math.prod(
                (max(1, tiles_d.get(an, 1)) for an in stage.active_axes if an in red_names_set),
                start=1,
            )
            red_unroll = max(1.0, float(red_tile_elems) / float(max(q.wave_size, strategy.block_threads)))
            full_chip_grid = occ.grid_blocks >= max(1, q.cu_count)
            single_wave_cta = strategy.block_threads <= q.wave_size
            row_prefetch_cap = (24.0 if (red_unroll >= 4.0 and single_wave_cta) else 16.0) if full_chip_grid else 12.0
            row_prefetch_scale = 2.0 if full_chip_grid else 1.5
            pipe_inflight_mult = max(
                pipe_inflight_mult,
                min(row_prefetch_cap, float(par_tile_elems) * red_unroll * row_prefetch_scale),
            )
    else:
        pipe_inflight_mult = 1.0

    tlb_lat_mult = 1.0
    if max_indirect_span_b > 64.0 * 1024.0 * 1024.0:
        span_ratio = max_indirect_span_b / (64.0 * 1024.0 * 1024.0)
        raw_tlb_ns = mem_p.tlb_large_span_extra_ns * min(2.0, 1.0 + 0.35 * math.log2(max(1.0, span_ratio)))
        contig_cachelines = (
            max(1.0, min(32.0, min_indirect_row_b / float(max(1, q.cache_line_bytes))))
            if min_indirect_row_b is not None
            else 1.0
        )
        extra_tlb_ns = raw_tlb_ns / contig_cachelines
        tlb_lat_mult = (mem_p.hbm_zero_load_latency_ns + extra_tlb_ns) / max(1.0, mem_p.hbm_zero_load_latency_ns)

    if stage.kind == StageKind.REDUCTION_LOOP and eff_vec_bytes == 1 and hbm_write_b <= 0.02 * max(1.0, total_hbm_b):
        per_wave_inflight = float(q.wave_size * eff_vec_bytes)
    else:
        per_wave_inflight = mem_p.inflight_bytes_per_wave_base * vec_inflight_mult * pipe_inflight_mult
    multi_row_l2 = min(8.0, float(par_tile_elems)) if stage.kind == StageKind.REDUCTION_LOOP else 1.0
    per_thr_inflight = max(16.0, float(eff_vec_bytes) * (2.0 if load_stages >= 2 else 1.25)) * multi_row_l2
    # A framework launch executes its native primitive's lane schedule.
    stream = None
    if not dag.is_framework_baseline and not (force_unfused_stages and stage.primitive_ids):
        stream = _coalesced_stream_window(stage, strategy, spec, dag, r_vec_bytes, w_vec_bytes,
                                          traffic, profile, serial_packet)
    if stream:
        active_lanes_per_cta = min(active_lanes_per_cta, stream.working_lanes)
        active_waves_chip = n_conc_blocks * math.ceil(active_lanes_per_cta / q.wave_size)
        window = stream.window_bytes
        if serial_packet:
            # Successive column packets reduce into independent accumulators.
            # Limit the possible outstanding LDG destinations to live VGPR storage.
            independent_passes = serial_packet.packets_per_cta / serial_packet.working_lanes
            register_bytes = min(q.wave_size, serial_packet.working_lanes) * occ.live_registers_per_thread * 4
            window = min(window * independent_passes, register_bytes)
        per_wave_inflight = max(per_wave_inflight, window)
        per_thr_inflight = max(per_thr_inflight, window / q.wave_size)
    if packet_issue:
        active_lanes_per_cta = packet_issue.max_working_lanes_per_cta
        loading_waves = math.ceil(active_lanes_per_cta / q.wave_size)
        active_waves_chip = n_conc_blocks * loading_waves
        # Capacity of the independent load/store instructions in one row of
        # the CTA. Multiple K loads can overlap before the partial sum is used.
        window = independent_packets * eff_vec_bytes
        per_thr_inflight = window / active_lanes_per_cta
        per_wave_inflight = window / loading_waves
    if phase:
        active_lanes_per_cta = min(active_lanes_per_cta, phase.lanes)
        active_waves_chip = n_conc_blocks * math.ceil(active_lanes_per_cta / q.wave_size)
        # Scale the calibrated time-averaged window by the live lanes in the
        # issuing waves. A physical packet can exceed that average.
        per_wave_inflight *= active_lanes_per_cta / (math.ceil(active_lanes_per_cta / q.wave_size) * q.wave_size)
    v_inflight = min(max(total_hbm_b, l2_only_b) * 0.75 + 1024.0, active_waves_chip * per_wave_inflight)
    v_half_eff = mem_p.littles_law_half_sat_bytes * tlb_lat_mult
    conc_factor = v_inflight / (v_inflight + v_half_eff)

    r_align_ret = lookup_width_alignment_retention(
        mem_p.width_alignment_retention_lut,
        r_vec_bytes,
        traffic.read_min_align_bytes,
    )
    w_align_ret = lookup_width_alignment_retention(
        mem_p.width_alignment_retention_lut,
        w_vec_bytes,
        traffic.write_min_align_bytes,
    )
    if (
        stage.kind == StageKind.REDUCTION_LOOP
        and traffic.read_min_align_bytes == 4
        and strategy.vector_width_bytes >= 16
        and eff_vec_bytes == 4
    ):
        ret_16_0 = lookup_width_alignment_retention(mem_p.width_alignment_retention_lut, 16, 128)
        ret_16_16 = lookup_width_alignment_retention(mem_p.width_alignment_retention_lut, 16, 16)
        ret_4_0 = lookup_width_alignment_retention(mem_p.width_alignment_retention_lut, 4, 128)
        row_mix_ret = (1.0 / 16.0) * ret_16_0 + (3.0 / 16.0) * ret_16_16 + (12.0 / 16.0) * ret_4_0
        r_align_ret = row_mix_ret
        if traffic.write_min_align_bytes == 4:
            w_align_ret = row_mix_ret
    elif (
        (stage.kind == StageKind.REDUCTION_LOOP or (stream and stream.gathered_rows))
        and eff_vec_bytes == 4
        and strategy.vector_width_bytes == 4
        and traffic.read_min_align_bytes >= q.cache_line_bytes
        and hbm_write_b <= 0.02 * max(1.0, total_hbm_b)
    ):
        r_align_ret = lookup_width_alignment_retention(mem_p.width_alignment_retention_lut, 4, 128)
    elif (
        eff_vec_bytes == 4
        and traffic.smem_rw_bytes == 0
        and (strategy.vector_width_bytes <= 4 or traffic.layout_plan is not None)
    ):
        scalar_cap = mem_p.hbm_peak_bw_1r1w_scalar_gbs / max(1.0, mem_p.hbm_peak_bw_1r1w_vec4_gbs)
        if (
            stage.kind == StageKind.SIMT_LOOP
            and strategy.block_threads <= q.wave_size
            and traffic.layout_plan is not None
            and traffic.layout_plan.mode == "joint_coalesced"
            and traffic.read_min_align_bytes == 4
            and par_tile_elems > strategy.block_threads * 4
        ):
            n_conc_cta = min(occ.grid_blocks, q.cu_count * occ.blocks_per_cu_residency)
            cta_loop_ws = float(n_conc_cta * par_tile_elems * max(1, traffic.out_elem_bytes))
            l2_eff_b = q.l2_cache_total_bytes * 0.85
            l2_sector_absorb = min(1.0, l2_eff_b / max(1.0, cta_loop_ws))
            ret_4_aligned = lookup_width_alignment_retention(mem_p.width_alignment_retention_lut, 4, 128)
            eff_scalar_ret = l2_sector_absorb * ret_4_aligned + (1.0 - l2_sector_absorb) * scalar_cap
            r_align_ret = eff_scalar_ret
            w_align_ret = eff_scalar_ret
        else:
            r_align_ret = min(r_align_ret, scalar_cap)
            w_align_ret = min(w_align_ret, scalar_cap)

    if stage.kind == StageKind.MMA_LOOP:
        mma_full_store_align = min(16, 4 * max(1, traffic.out_elem_bytes))
        if traffic.write_min_align_bytes < mma_full_store_align and hbm_write_b > 0.0:
            w_vec_mma = min(4, max(1, traffic.out_elem_bytes), traffic.write_min_align_bytes)
            w_align_ret = lookup_width_alignment_retention(
                mem_p.width_alignment_retention_lut,
                w_vec_mma,
                traffic.write_min_align_bytes,
            )
            l2_eff_b = q.l2_cache_total_bytes * 0.85
            if hbm_write_b > l2_eff_b:
                rmw_mult = 1.0 + max(0.0, 1.0 - l2_eff_b / hbm_write_b)
                w_align_ret = w_align_ret / rmw_mult

    if traffic.layout_plan is not None:
        max_read_stride = traffic.layout_plan.eff_read_stride
        max_write_stride = traffic.layout_plan.eff_write_stride
    elif stage.kind == StageKind.MMA_LOOP and traffic.smem_stage_load_bytes > 0:
        tiles = strategy.tile_dict()
        max_read_stride = max(
            (panel_read_stride(tmap[a.tensor_name], a, tiles) for a in stage.accesses
             if "read" in a.access_mode and a.tensor_name in tmap), default=1)
        max_write_stride = max(
            (tmap[a.tensor_name].stride_elements for a in stage.accesses
             if "write" in a.access_mode and a.tensor_name in tmap), default=1)
    else:
        stage_read_strides = [
            tmap[a.tensor_name].stride_elements
            for a in stage.accesses
            if "read" in a.access_mode and a.tensor_name in tmap
        ]
        stage_write_strides = [
            tmap[a.tensor_name].stride_elements
            for a in stage.accesses
            if "write" in a.access_mode and a.tensor_name in tmap
        ]
        if len(dag.stages) == 1 and not stage.accesses and not dag.edges:
            # Legacy one-stage specs may encode operands solely on the kernel.
            stage_read_strides = [t.stride_elements for t in spec.tensors if t.role in {"input", "weight", "inout"}]
            stage_write_strides = [t.stride_elements for t in spec.tensors if t.role in {"output", "inout"}]
        max_read_stride = max(stage_read_strides, default=1)
        max_write_stride = max(stage_write_strides, default=1)
    max_read_stride = max(max_read_stride, traffic.materialized_read_stride)
    max_write_stride = max(max_write_stride, traffic.materialized_write_stride)
    has_indirect_read = any(a.is_indirect_gather and "read" in a.access_mode for a in stage.accesses)
    has_indirect_write = any(a.is_indirect_gather and "write" in a.access_mode for a in stage.accesses)
    read_sec_fac = spec.dynamic_stats.coalesced_sector_factor if has_indirect_read else 1.0
    if has_indirect_read:
        for a_r in stage.accesses:
            if a_r.is_indirect_gather and "read" in a_r.access_mode:
                t_r = tmap.get(a_r.tensor_name)
                if t_r is not None and t_r.layout.value == "nchw":
                    # NCHW/NCDHW 通道优先排布下，同一空间坐标的各通道跨整个空间平面跨步，退化为标量扇区散读
                    read_sec_fac = max(read_sec_fac, 16.0 / max(1.0, t_r.dtype.bytes_exact))
    write_sec_fac = 1.0
    if has_indirect_write:
        for a_w in stage.accesses:
            if a_w.is_indirect_gather and "write" in a_w.access_mode:
                t_w = tmap.get(a_w.tensor_name)
                row_w_b = (t_w.shape[-1] * t_w.dtype.bytes_exact) if (t_w and len(t_w.shape) >= 2) else 4.0
                if row_w_b < 16.0:
                    write_sec_fac = max(write_sec_fac, spec.dynamic_stats.coalesced_sector_factor)
    r_ret = lookup_stride_retention(mem_p.read_stride_retention_lut, read_sec_fac, max_read_stride) / (
        tlb_lat_mult if has_indirect_read else 1.0
    )
    w_ret = lookup_stride_retention(mem_p.write_stride_retention_lut, write_sec_fac, max_write_stride) / (
        tlb_lat_mult if has_indirect_write else 1.0
    )

    if has_indirect_read and spec.dynamic_stats.working_set_hot_bytes is not None:
        hot_w = spec.dynamic_stats.working_set_hot_bytes
        if hot_w <= q.l1_cache_per_cu_bytes * 4:
            r_ret = min(1.0, r_ret * 2.2)
        elif hot_w <= q.l2_cache_total_bytes:
            r_ret = min(1.0, r_ret * 1.55)

    # A padded source changes read requests. The destination has its own run length and line phases.
    if slices:
        for a in stage.accesses:
            if a.tensor_name not in slices:
                continue
            fill = slices[a.tensor_name][1]
            if a.access_mode == "read" and not tmap[a.tensor_name].is_physically_dense():
                r_ret *= fill
            elif a.access_mode == "write":
                w_ret *= fill
    elif (
        stage.kind == StageKind.GATHER_SCATTER
        and has_indirect_write
        and not has_indirect_read
        and min_indirect_row_b is not None
        and min_indirect_row_b >= 256.0
        and total_hbm_b > 8.0
    ):
        read_2d_strides_and_rows = [
            (
                float(tmap[a.tensor_name].physical_strides[0]) * tmap[a.tensor_name].dtype.bytes_exact,
                float(tmap[a.tensor_name].shape[-1]) * tmap[a.tensor_name].dtype.bytes_exact,
            )
            for a in stage.accesses
            if "read" in a.access_mode
            and a.tensor_name in tmap
            and len(tmap[a.tensor_name].shape) >= 2
            and tmap[a.tensor_name].physical_strides
        ]
        max_outer_stride_b = max((sr[0] for sr in read_2d_strides_and_rows), default=0.0)
        min_read_row_b = min((sr[1] for sr in read_2d_strides_and_rows), default=min_indirect_row_b)
        if max_outer_stride_b >= max(4096.0, 2.0 * min_read_row_b):
            out_eb = max(1.0, float(traffic.out_elem_bytes))
            row_elems_gs = min_indirect_row_b / out_eb
            bank_fill = min(1.0, max(min_indirect_row_b / 2048.0, row_elems_gs / 1024.0))
            vec_el = max(1.0, float(eff_vec_bytes) / out_eb)
            active_thr = min(float(strategy.block_threads), max(1.0, float(par_tile_elems) / vec_el))
            iters_thr = max(1.0, float(par_tile_elems) / (active_thr * vec_el))
            iter_fill = min(1.0, iters_thr / 2.0) if eff_vec_bytes <= 2 else 1.0
            stride_oct = min(1.5, math.log2(max(1.0, max_outer_stride_b / max(1.0, min_read_row_b))) / 3.0)
            sub_bank_ret = max(
                0.4,
                1.0 - 0.525 * (1.0 - bank_fill) * (1.0 + 0.35 * (1.0 - iter_fill)) * stride_oct,
            )
            # Legacy whole-kernel profiles describe both legs as one aggregate service rate.
            # Directional slice contracts above use separate source and destination requests.
            r_ret *= sub_bank_ret
            w_ret *= sub_bank_ret

    l2_read_align_ret = r_align_ret
    if stream:
        # The copy LUT measures one dependent read/store stream. Only aligned
        # row payloads use the independent-window and wave-issue model.
        def mixed_retention(aligned, total, retention):
            if total <= 0:
                return retention
            fraction = min(1.0, aligned / total)
            return 1.0 / (fraction + (1 - fraction) / retention)

        # A wave of halfword lanes can fill a cache line, but each lane still
        # issues a sub-dword LSU access at its calibrated width retention.
        if r_vec_bytes >= 4:
            l2_read_align_ret = mixed_retention(stream.hbm_reads + stream.l2_reads,
                                                hbm_read_b + l2_only_b, r_align_ret)
            r_align_ret = mixed_retention(stream.hbm_reads, hbm_read_b, r_align_ret)
        if stream.coalesced_stores and w_vec_bytes >= 4:
            w_align_ret = 1.0
    eff_hbm_read_bw = max(1.5, asym_bw * conc_factor * r_align_ret * r_ret)
    eff_hbm_write_bw = max(0.8, asym_bw * conc_factor * w_align_ret * w_ret)

    t_hbm_us = (
        (hbm_read_b / (eff_hbm_read_bw * 1e9)) + (hbm_write_b / (eff_hbm_write_bw * 1e9))
    ) * 1e6
    cu_scale = occ.active_cu_count / float(q.cu_count)
    stream_issue_us = 0.0
    if stream and stream.rate_curve and not (traffic.gather_wave_requests or traffic.scalar_wave_requests):
        rate, _ = _load_rate(stream.rate_curve, active_waves_chip / occ.active_cu_count)
        stream_issue_us = stream.load_requests / (rate * cu_scale)
        if stream.independent_subword_outputs and (phase is None or phase.trips > 1):
            # The width LUT measures a dependent 1R1W pair. Keep that full service
            # for each store and one input, while other packets issue independent
            # reads. All bytes still share the HBM bus and all reads use the LSU.
            paired_read = min(hbm_read_b, hbm_write_b)
            copy_us = (paired_read / eff_hbm_read_bw + hbm_write_b / eff_hbm_write_bw) / 1000
            wire_us = total_hbm_b / (1000 * asym_bw * conc_factor)
            read_us = hbm_read_b / (1000 * mem_p.hbm_peak_bw_read_only_vec4_gbs * conc_factor)
            cold_issue_us = stream.hbm_reads / (rate * cu_scale * q.wave_size * r_vec_bytes)
            t_hbm_us = max(wire_us, read_us, cold_issue_us, copy_us)
    if traffic.gather_sector_factor > read_sec_fac:
        # Only the row payload issues fragmented wave requests. Combine the
        # observed and geometric sector factors before applying the stride LUT.
        base = lookup_stride_retention(mem_p.read_stride_retention_lut, read_sec_fac, max_read_stride)
        fragmented = lookup_stride_retention(mem_p.read_stride_retention_lut, traffic.gather_sector_factor, max_read_stride)
        t_hbm_us += traffic.gather_hbm_read_bytes / (1000 * eff_hbm_read_bw) * (base / fragmented - 1.0)
    eff_hbm_bw_reported = (total_hbm_b / (t_hbm_us * 1e-6) / 1e9) if t_hbm_us > 1e-9 else asym_bw * conc_factor

    eff_loading_waves = active_waves_chip
    if stage.kind == StageKind.MMA_LOOP and traffic.smem_stage_load_bytes > 0 and not buffered_matrix_copy:
        parallel, red_axes = resolve_stage_axes(dag, stage, strategy, force_unfused_stages)
        panel_count = math.prod(math.ceil(ax.extent / tiles_d.get(ax.name, ax.extent)) for ax in red_axes)
        bytes_per_cta = traffic.smem_stage_load_bytes / max(1, occ.grid_blocks)
        panel_bytes = bytes_per_cta * strategy.split_k / max(1, panel_count)
        vec_b = max(4, strategy.vector_width_bytes)
        load_waves_per_cta = max(1, math.ceil((panel_bytes / vec_b) / q.wave_size))
        if (strategy.movement_engine == MovementEngine.BSM_DIRECT and len(parallel) >= 2 and len(red_axes) == 1
                and stage.op_counts.tile_rescaling_unit is None):
            from .matrix_issue import panel_loading_waves
            packed = panel_loading_waves(spec, dag, stage, strategy, parallel, red_axes[0],
                                         q.wave_size, force_unfused_stages)
            if packed:
                load_waves_per_cta = packed
        eff_loading_waves = n_conc_blocks * min(max(1, strategy.block_threads // q.wave_size), load_waves_per_cta)
    # The cold uint4 stream probe does not have the independently outstanding
    # destination slots of a deferred BSM pipeline. Its request window above,
    # the hardware read bandwidth, and producer issue/ready cadence price BSM.
    staged_online = (stage.kind == StageKind.MMA_LOOP and stage.op_counts.tile_rescaling_axis is not None
                     and traffic.smem_stage_load_bytes > 0)
    hbm_read_bw_by_cohort = {}
    cohort_hbm = staged_online or (serial_packet is not None and occ.grid_blocks > n_conc_blocks)
    if cohort_hbm and t_hbm_us > 0:
        # Each cohort issues its own fraction of the grid's traffic. The tail
        # has fewer independent requests in flight and can see a lower chip
        # bandwidth, even though the local CTA still runs a complete panel train.
        full_grid_us = t_hbm_us
        t_hbm_us = 0.0
        def cohort_bandwidth(ctas):
            active_fraction = ctas / n_conc_blocks
            inflight = active_fraction * v_inflight
            rate_ratio = (inflight / (inflight + v_half_eff)) / conc_factor
            grid_fraction = ctas / occ.grid_blocks
            cohort_us = grid_fraction * full_grid_us / rate_ratio
            read_bw = eff_hbm_read_bw * rate_ratio
            cap_bw = lookup_hbm_active_wave_bw_gbs(profile, eff_loading_waves * active_fraction)
            if cap_bw is not None:
                cohort_us = max(cohort_us, grid_fraction * total_hbm_b / (1000 * cap_bw))
                read_bw = min(read_bw, cap_bw)
            return cohort_us, read_bw

        if staged_online and occ.max_blocks_on_busiest_cu > 1 and occ.blocks_per_cu_residency > 1:
            # One runnable CTA provides the unloaded bandwidth bound for a
            # dependent panel. No bytes are charged for this rate lookup.
            _, hbm_read_bw_by_cohort[1] = cohort_bandwidth(1)
        for ctas, repeats in residency_cohorts(occ.grid_blocks, q.cu_count, occ.blocks_per_cu_residency):
            cohort_us, hbm_read_bw_by_cohort[ctas] = cohort_bandwidth(ctas)
            t_hbm_us += repeats * cohort_us
            if strategy.movement_engine == MovementEngine.LDG_STS and load_stages == 1:
                # The local LDG -> STS chain runs on one CU. Keep rates for its
                # critical CTA and for all producers sharing that same CU.
                for local_ctas in (1, math.ceil(ctas / q.cu_count)):
                    if local_ctas not in hbm_read_bw_by_cohort:
                        _, hbm_read_bw_by_cohort[local_ctas] = cohort_bandwidth(local_ctas)
        eff_hbm_bw_reported = total_hbm_b / (1000 * t_hbm_us)
    elif t_hbm_us > 1e-9 and not buffered_matrix_copy:
        cap_bw = lookup_hbm_active_wave_bw_gbs(profile, eff_loading_waves)
        if cap_bw is not None and eff_hbm_bw_reported > cap_bw:
            t_hbm_us *= eff_hbm_bw_reported / max(1.0, cap_bw)
            eff_hbm_bw_reported = cap_bw

    # 单 CU 级 L2 请求/填充端口饱和度与交叉开关耗时下限
    tot_l2_port_b = max(1.0, total_hbm_b + l2_only_b)
    r_port_share = (hbm_read_b + l2_only_b) / tot_l2_port_b
    w_port_share = hbm_write_b / tot_l2_port_b
    l2_align_ret = 1.0 / max(
        0.05,
        (r_port_share / max(0.05, l2_read_align_ret)) + (w_port_share / max(0.05, w_align_ret)),
    )
    co_blks = max(1, min(occ.blocks_per_cu_residency, occ.max_blocks_on_busiest_cu))
    # l2_hot_read_bw_gbs (3476.9 GB/s = 33.43 GB/s/CU) 由 1D 流式 vec4 (16B) 探针拟合，
    # 非矩阵主循环阶段在 vec>=16B 时单 CU L2 端口倍率上限为 1.0 (<16B 窄事务由 l2_align_ret 折减)；
    # 二维矩阵瓦片主循环 (MMA_LOOP) 因整块连续协作装填具备宽端口吞吐增益
    vec_l2_scale = (
        1.0 + 0.845 * min(1.0, max(0.0, (float(eff_vec_bytes) - 4.0) / 12.0))
        if stage.kind == StageKind.MMA_LOOP
        else 1.0
    )
    bw_l2_per_cu = (mem_p.l2_hot_read_bw_gbs * vec_l2_scale) / float(q.cu_count)
    v_half_l2_cu = (mem_p.l2_hot_read_bw_gbs / float(q.cu_count)) * mem_p.l2_hit_latency_ns
    v_in_cu = min(
        (total_hbm_b + l2_only_b) / max(1, occ.active_cu_count) * 0.65 + 512.0,
        co_blks * active_lanes_per_cta * per_thr_inflight,
    )
    l2_conc_cu = v_in_cu / (v_in_cu + v_half_l2_cu)
    bytes_on_busiest_cu = ((total_hbm_b + l2_only_b) / max(1, occ.grid_blocks)) * occ.max_blocks_on_busiest_cu
    t_l2_xbar_us = (bytes_on_busiest_cu / (max(0.5, bw_l2_per_cu * l2_conc_cu * l2_align_ret) * 1e9)) * 1e6
    t_l2_xbar_us = max(t_l2_xbar_us, stream_issue_us)

    has_conflict_risk = (
        stage.kind == StageKind.MMA_LOOP
        and strategy.swizzle_mode == SwizzleMode.NONE
        and traffic.smem_rw_bytes > 0
    )
    hw_smem_cu_gbs = 128.0 * clk_ghz * 0.88
    probe_smem_cu_gbs = mem_p.shared_bank_free_bw_gbs / float(q.cu_count)
    v_half_smem_cu = max(256.0, 1024.0 * (hw_smem_cu_gbs / max(1.0, probe_smem_cu_gbs) - 1.0))

    eff_l2_chip_bw = max(40.0, mem_p.l2_hot_read_bw_gbs * vec_l2_scale * cu_scale * l2_conc_cu * l2_align_ret)
    t_l2_marginal_us = (l2_only_b / (eff_l2_chip_bw * 1e9)) * 1e6 * 0.14
    mem_imbalance_mult = 1.0 if cohort_hbm else 1.0 + 0.30 * (occ.cu_imbalance_factor - 1.0)
    t_mem_net_us = max(t_hbm_us * mem_imbalance_mult + t_l2_marginal_us, t_l2_xbar_us)

    return MemoryDurationResult(
        t_hbm_us=t_hbm_us,
        t_l2_xbar_us=t_l2_xbar_us,
        t_l2_marginal_us=t_l2_marginal_us,
        t_mem_net_us=t_mem_net_us,
        eff_hbm_bw_reported_gbs=eff_hbm_bw_reported,
        ideal_mem_us=ideal_mem_us,
        active_waves_chip=active_waves_chip,
        per_wave_inflight_bytes=per_wave_inflight,
        per_thr_inflight_bytes=per_thr_inflight,
        co_resident_blocks=co_blks,
        has_smem_conflict_risk=has_conflict_risk,
        hw_smem_cu_gbs=hw_smem_cu_gbs,
        v_half_smem_cu_bytes=v_half_smem_cu,
        hbm_read_bw_by_cohort_gbs=hbm_read_bw_by_cohort,
    )


# Preserve backward-compatible module-level exports for existing callers and tests.
__all__ = [
    "StageTrafficStats",
    "_matrix_panel_hbm_bytes",
    "access_projection",
    "compute_stage_traffic",
    "count_swizzled_unique_2d",
    "indexed_slice_geometry",
    "MemoryDurationResult",
    "lookup_stride_retention",
    "lookup_width_alignment_retention",
    "lookup_hbm_active_wave_bw_gbs",
    "_buffered_panel_bytes_per_wave",
    "evaluate_memory_subsystem_duration",
]
_REEXPORTS = (
    StageTrafficStats,
    _matrix_panel_hbm_bytes,
    access_projection,
    compute_stage_traffic,
    count_swizzled_unique_2d,
    indexed_slice_geometry,
)
