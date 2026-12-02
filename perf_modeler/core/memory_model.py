"""访存子系统白盒物理模型：多级流量分解、8 MiB L2 瓦片复用与 Little's Law 有效带宽计算。

对应校准数据源（严格限定第 0~5 模块）：
- 模块 1.2 / 2.1：大块渐近读写带宽 BW_asym、纯读渐近上限与固定包络；
- 模块 2.2 / 2A：远端空载延迟 Lat_0、半饱和在途字节数 V_{1/2}、单 Wave 基准在途字节与 L2 向量带宽；
- 模块 2B：步长扇区分裂保留率表与访问宽度×首地址对齐保留率表；
- 模块 2.4：片上 Shared Memory 无冲突与 32 路冲突带宽。
"""


from dataclasses import dataclass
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
from .physical_layout import panel_read_stride
from .stage_graph import is_stage_standalone_kernel, resolve_stage_axes
from .memory_traffic import (
    StageTrafficStats,
    _matrix_panel_hbm_bytes,
    access_projection,
    compute_stage_traffic,
    count_swizzled_unique_2d,
    indexed_slice_geometry,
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
    force_unfused_stages: bool = False,
) -> MemoryDurationResult:
    """代入 Little's Law 全片在途字节与单 CU L2 切片饱和度，计算阶段净访存耗时 T_mem_net。"""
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
    if (
        stage.kind == StageKind.SIMT_LOOP
        and not strategy.axis_vector_elements
        and not any(an in red_names_set for an in stage.active_axes)
        and par_tile_elems >= 1
    ):
        active_lanes_per_cta = min(active_lanes_per_cta, par_tile_elems)
        active_waves_chip = n_conc_blocks * max(1, math.ceil(active_lanes_per_cta / q.wave_size))

    is_standalone_prim = is_stage_standalone_kernel(dag, stage, strategy, force_unfused_stages)

    if strategy.pipeline_stages >= 2 and strategy.wait_policy == WaitPolicy.DEFERRED:
        pipe_inflight_mult = 3.0 if strategy.movement_engine == MovementEngine.BSM_DIRECT else 2.0
        if (
            stage.kind == StageKind.MMA_LOOP
            and strategy.movement_engine == MovementEngine.BSM_DIRECT
            and stage.op_counts.tile_rescaling_unit is None
            and traffic.smem_stage_load_bytes > 0
        ):
            # Deferred BSM loads can issue into successive buffers. A stage with
            # online rescaling has a carried dependency between panel consumers.
            _, reduction_axes = resolve_stage_axes(dag, stage, strategy, force_unfused_stages)
            panel_count = math.prod(
                math.ceil(axis.extent / tiles_d.get(axis.name, axis.extent)) for axis in reduction_axes
            )
            wave_window = _buffered_panel_bytes_per_wave(
                total_staged_bytes=traffic.smem_stage_load_bytes,
                grid_blocks=occ.grid_blocks,
                reduction_panels=panel_count,
                split_k=strategy.split_k,
                pipeline_stages=strategy.pipeline_stages,
                shared_bytes_per_cta=occ.shared_mem_bytes_per_block,
                waves_per_cta=math.ceil(strategy.block_threads / q.wave_size),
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
    per_thr_inflight = max(16.0, float(eff_vec_bytes) * (2.0 if strategy.pipeline_stages >= 2 else 1.25)) * multi_row_l2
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
        stage.kind == StageKind.REDUCTION_LOOP
        and eff_vec_bytes == 4
        and strategy.vector_width_bytes == 4
        and traffic.read_min_align_bytes >= 4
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

    eff_hbm_read_bw = max(1.5, asym_bw * conc_factor * r_align_ret * r_ret)
    eff_hbm_write_bw = max(0.8, asym_bw * conc_factor * w_align_ret * w_ret)

    t_hbm_us = (
        (hbm_read_b / (eff_hbm_read_bw * 1e9)) + (hbm_write_b / (eff_hbm_write_bw * 1e9))
    ) * 1e6
    eff_hbm_bw_reported = (total_hbm_b / (t_hbm_us * 1e-6) / 1e9) if t_hbm_us > 1e-9 else asym_bw * conc_factor

    eff_loading_waves = active_waves_chip
    if stage.kind == StageKind.MMA_LOOP and traffic.smem_stage_load_bytes > 0:
        _, red_axes = resolve_stage_axes(dag, stage, strategy, force_unfused_stages)
        panel_count = math.prod(math.ceil(ax.extent / tiles_d.get(ax.name, ax.extent)) for ax in red_axes)
        bytes_per_cta = traffic.smem_stage_load_bytes / max(1, occ.grid_blocks)
        panel_bytes = bytes_per_cta * strategy.split_k / max(1, panel_count)
        vec_b = max(4, strategy.vector_width_bytes)
        load_waves_per_cta = max(1, math.ceil((panel_bytes / vec_b) / q.wave_size))
        eff_loading_waves = n_conc_blocks * min(max(1, strategy.block_threads // q.wave_size), load_waves_per_cta)
    saturated_bsm_chip = (
        occ.active_cu_count == q.cu_count
        and eff_loading_waves >= 832
        and strategy.movement_engine == MovementEngine.BSM_DIRECT
        and strategy.pipeline_stages >= 2
    )
    if t_hbm_us > 1e-9 and not saturated_bsm_chip:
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
        (r_port_share / max(0.05, r_align_ret)) + (w_port_share / max(0.05, w_align_ret)),
    )
    cu_scale = occ.active_cu_count / float(q.cu_count)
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
    mem_imbalance_mult = 1.0 + 0.30 * (occ.cu_imbalance_factor - 1.0)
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
