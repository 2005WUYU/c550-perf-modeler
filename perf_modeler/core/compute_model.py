"""计算子系统白盒物理模型：指令计数展开、硬件对齐填充、驻留波次量化与异构共发射重叠计算。

对应校准数据源（严格限定第 0~5 模块）：
- 模块 1.1 / 1C：Matrix Core、Vector FMA/ALU、SFU 超越函数、CVT 的峰值速率与单指令真延迟周期；
- 模块 1B(1)：19 组同 Wave 与跨 Wave 异构执行管线净共发射重叠率 eta_net；
- 模块 2.2(2) / 2.4(2)：单缓冲块级屏障等待下的总线带载延迟爬升与片上 Shared 带宽饱和度。
"""

from dataclasses import dataclass
import math
from itertools import product
from typing import Dict, List, Optional, Tuple

from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    KernelSpec,
    OccupancyMetrics,
    StageNode,
    StrategyPoint,
)
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import DType, ResidencePolicy, StageKind, WaveRoleMode
from .matrix_issue import matrix_issue_ledger
from .attention_work import attention_work, online_attention_detail, online_rescale_elements
from .memory_model import MemoryDurationResult, StageTrafficStats
from .stage_graph import PointwiseIssue, pointwise_issue
from .column_contraction import ColumnContraction
from .serial_reduction import serial_lane_packet


@dataclass
class ComputeDurationResult:
    """单个计算子阶段的驻留波次计算耗时、未掩盖块同步停顿与主导硬件单元输出。"""
    t_comp_net_us: float
    t_unhidden_barrier_us: float
    ideal_comp_us: float
    dominant_unit: str
    total_logical_flops: float
    work_by_unit: Dict[str, float]
    pointwise_issue: Optional[PointwiseIssue]
    matrix_loop: Optional[dict]
    attention_issue: Optional[dict]
    num_k_tiles: int
    is_single_buf_smem_loop: bool
    waves_per_blk: int
    projected_scalar_sfu_us: float = 0.0
    packet_scoreboard_us: float = 0.0
    tail_compute_us: float = 0.0
    tail_drain_us: float = 0.0


def resolve_compute_unit_name(raw_key: str, strategy: StrategyPoint) -> str:
    """将算子图中的抽象指令单元键解析为校准档案中的具体物理执行单元名。"""
    if raw_key == "mma_auto":
        dt = strategy.mul_dtype
        if dt == DType.BF16:
            return "mma_bf16"
        if dt == DType.FP16:
            return "mma_f16"
        if dt in {DType.INT8, DType.UINT8}:
            return "mma_i8"
        if dt == DType.TF32:
            return "mma_tf32"
        if dt == DType.FP64:
            return "mma_f64"
        return "mma_f32"
    if raw_key == "vfma_auto":
        dt = strategy.mul_dtype
        if dt == DType.FP16 and strategy.acc_dtype == DType.FP16:
            return "vfma_f16x2"
        if dt == DType.BF16 and strategy.acc_dtype == DType.BF16:
            return "vfma_bf16x2"
        return "vfma_f32"
    return raw_key


def reports_flops(unit_name: str) -> bool:
    """FP arithmetic is reported in scalar FLOPs. Special functions have their own op rates."""
    return unit_name.startswith(("mma_f", "mma_bf", "mma_tf", "vfma_f", "vfma_bf", "valu_f"))


def lookup_eta_category(unit_name: str) -> str:
    """映射具体计算单元名到模块 1B(1) 异构管线共发射重叠矩阵中的大类键名。"""
    if unit_name.startswith("mma"):
        return "mma"
    if unit_name.startswith("sfu"):
        return "sfu"
    if unit_name in {"vfma_f32", "valu_f32", "vfma_f16x2", "vfma_bf16x2"}:
        return "vfma_f32"
    if unit_name == "imad_u32":
        return "imad_u32"
    if unit_name == "ialu_u32":
        return "ialu_u32"
    if unit_name == "cvt":
        return "cvt"
    return "vfma_f32"


def lookup_co_issue_eta(
    profile: HardwareProfile,
    u_dom: str,
    u_sec: str,
    wave_mode: WaveRoleMode,
) -> float:
    """查询主导执行管线与次级执行管线在给定线程束分工模式下的净共发射重叠率 eta_net。"""
    ca, cb = lookup_eta_category(u_dom), lookup_eta_category(u_sec)
    if ca == cb:
        return 0.0
    key = f"{ca}__{cb}"
    if wave_mode == WaveRoleMode.PINGPONG_WAVE_GROUP:
        if "sfu" in (ca, cb) and "mma" in (ca, cb):
            return profile.compute.co_issue_eta_split_wave.get(key, 0.5)
        return max(
            profile.compute.co_issue_eta_same_wave.get(key, 0.5),
            profile.compute.co_issue_eta_split_wave.get(key, 0.5) * 0.9,
        )
    if wave_mode == WaveRoleMode.SPLIT_WAVE:
        return profile.compute.co_issue_eta_split_wave.get(key, 0.25)
    return profile.compute.co_issue_eta_same_wave.get(key, 0.25)


def lookup_co_issue_eta_with_memory(
    profile: HardwareProfile,
    u_dom: str,
    mem_kind: str,
    wave_mode: WaveRoleMode,
) -> float:
    """查询计算单元与片上/全局访存指令的净共发射重叠率。"""
    ca = lookup_eta_category(u_dom)
    key = f"{ca}__{mem_kind}"
    if wave_mode == WaveRoleMode.SPLIT_WAVE:
        return profile.compute.co_issue_eta_split_wave.get(key, 0.2)
    return profile.compute.co_issue_eta_same_wave.get(key, 0.7)


def _terminal_packet_drain_us(stage, strategy, profile, traffic, mem_res, wave_groups, waves_per_blk,
                              is_sustained, clk_ghz):
    q, comp_p, mem_p = profile.quota, profile.compute, profile.memory
    tail = mem_res.stripe_phases[-1]
    tail_waves = math.ceil(tail.lanes / q.wave_size)
    # The last packet cannot hide its own load and dependent arithmetic
    # behind a subsequent trip. Price the last issuing wave of a cohort,
    # not one latency per waiting wave or per block.
    idle_share = 1.0 - tail_waves / waves_per_blk
    if not idle_share:
        return 0.0
    scalar_ticks = 0.0
    issue_ticks = 0.0
    for unit, count in stage.op_counts.per_iter_ops.items():
        hw = comp_p.units.get(resolve_compute_unit_name(unit, strategy))
        if hw is None or count < 1:
            continue  # The row statistic and its shuffle handoff run after the loop.
        insts = count * q.wave_size / hw.work_per_wave_inst
        scalar_ticks += insts * hw.true_latency_ticks
        peak = hw.peak_rate_tops_sustained if is_sustained else hw.peak_rate_tops_burst
        issue_ticks += count * q.wave_size * q.cu_count * q.subcores_per_cu * clk_ghz / (peak * 1000)
    # With operation counts, approximate the terminal component as an in-order
    # chain. Earlier components issue on the same subcore.
    packet_ticks = (tail.packet_elements - 1) * issue_ticks + scalar_ticks
    hot = sum(l2 for _, l2 in traffic.operand_read_bytes.values())
    cold = sum(hbm for hbm, _ in traffic.operand_read_bytes.values())
    tail_drain_us = 0.0
    for repeats, _, chip_blocks in wave_groups:
        window = chip_blocks * tail_waves * mem_res.tail_per_wave_inflight_bytes
        load = window / (window + mem_p.littles_law_half_sat_bytes)
        hbm_ns = mem_p.hbm_zero_load_latency_ns * (1.0 + load * (mem_p.loaded_latency_max_multiplier - 1.0))
        read_ns = (cold * hbm_ns + hot * mem_p.l2_hit_latency_ns) / (cold + hot) if cold + hot else 0.0
        tail_drain_us += repeats * idle_share * (read_ns / 1000 + packet_ticks / (1000 * clk_ghz))
    return tail_drain_us


def evaluate_compute_waves_duration(
    *,
    dag: AlgorithmicDAG,
    stage: StageNode,
    strategy: StrategyPoint,
    occ: OccupancyMetrics,
    profile: HardwareProfile,
    traffic: StageTrafficStats,
    mem_res: MemoryDurationResult,
    par_axes: List[AxisSpec],
    red_axes: List[AxisSpec],
    par_vol: int,
    red_vol: int,
    token_chunk_mult: int,
    is_sustained: bool,
    clk_ghz: float,
    spec: Optional[KernelSpec] = None,
    contraction: Optional[ColumnContraction] = None,
    full_domain_copies: int = 1,
    force_unfused_stages: bool = False,
) -> ComputeDurationResult:
    """统计阶段逻辑指令与硬件分块填充，按最忙 CU 的驻留波次逐波合成净计算耗时 T_comp_net。"""
    q = profile.quota
    mem_p = profile.memory
    comp_p = profile.compute

    tiles = strategy.tile_dict()
    res_map = strategy.residence_dict()
    axis_map = dag.axis_map()

    total_iter_vol = par_vol * red_vol
    group_width = strategy.linear_vector_elements or strategy.row_vector_elements or strategy.axis_vector_elements
    issue = pointwise_issue(par_axes, strategy, q.wave_size) if group_width else None
    scalar_slots = None
    if contraction:
        if stage.stage_id == contraction.source_id:
            issue, scalar_slots = contraction.source_issue, contraction.source_scalar_slots
        elif stage.stage_id == contraction.output_id:
            issue, scalar_slots = contraction.output_issue, contraction.output_scalar_slots
        else:
            scalar_slots = contraction.reduction_slots
    raw_unit_ops: Dict[str, float] = {}
    for u_key, cnt in stage.op_counts.per_iter_ops.items():
        resolved_u = resolve_compute_unit_name(u_key, strategy)
        raw_unit_ops[resolved_u] = raw_unit_ops.get(resolved_u, 0.0) + cnt * total_iter_vol
    # A matrix product already declares two scalar operations per multiply-add.
    # An integer contraction can also be lowered to a floating-point vector unit.
    if stage.op_counts.logical_flops_per_iter is None:
        total_logical_flops = sum(work for unit, work in raw_unit_ops.items() if reports_flops(unit))
    else:
        total_logical_flops = stage.op_counts.logical_flops_per_iter * total_iter_vol
    if traffic.layout_plan is not None and traffic.layout_plan.extra_index_int_ops > 0.0:
        # The row-vector lowering decodes row/column once for a lane's
        # contiguous group, including one partial group at each row end.
        index_groups = issue.groups if issue else total_iter_vol
        raw_unit_ops["ialu_u32"] = (
            raw_unit_ops.get("ialu_u32", 0.0) + traffic.layout_plan.extra_index_int_ops * index_groups
        )

    # 低比特压缩边在线解包 CVT 指令计数
    for edge in dag.edges:
        if (
            edge.dst_stage_id == stage.stage_id
            and edge.compressed_dtype is not None
            and edge.compressed_dtype != strategy.mul_dtype
        ):
            r_pol_e = res_map.get(edge.edge_id)
            if r_pol_e in {ResidencePolicy.SMEM_COMPRESSED, ResidencePolicy.SMEM_TILE}:
                shared_par_tiles = [
                    max(1, tiles.get(ax.name, ax.extent))
                    for ax in par_axes
                    if ax.name not in edge.indexed_axes
                ]
                outer_share = math.prod(shared_par_tiles, start=1) if shared_par_tiles else (
                    max(1, tiles.get(par_axes[-1].name, 16)) if par_axes else 16
                )
                if r_pol_e == ResidencePolicy.SMEM_TILE:
                    dequant_elems = edge.elements_per_point * (total_iter_vol / float(outer_share))
                else:
                    waves_cnt = max(1, strategy.block_threads // q.wave_size)
                    dequant_elems = edge.elements_per_point * (
                        total_iter_vol / float(max(1, outer_share // min(2, waves_cnt)))
                    )
                if stage.op_counts.per_iter_ops.get("cvt", 0.0) < 0.02:
                    raw_unit_ops["cvt"] = raw_unit_ops.get("cvt", 0.0) + dequant_elems

    attention = online_attention_detail(spec, stage, axis_map)
    dense_attention = attention and "head_group_size" in attention
    if dense_attention:
        value_axis = stage.active_axes[-2]
        stripes = math.ceil(attention["value_width"] / tiles[value_axis])
        # Each output stripe computes its own scores, mask and softmax. The
        # matrix ledger below already counts its independent QK instructions.
        for key, per_point in stage.op_counts.per_iter_ops.items():
            if key != "mma_auto":
                raw_unit_ops[resolve_compute_unit_name(key, strategy)] += (stripes - 1) * per_point * total_iter_vol
    # 在线分块重缩放附加原语计数
    if stage.op_counts.tile_rescaling_unit and stage.op_counts.tile_rescaling_axis:
        r_ax = stage.op_counts.tile_rescaling_axis
        if r_ax in axis_map:
            t_red = max(1, tiles.get(r_ax, axis_map[r_ax].extent))
            if dense_attention:
                rescale_ops = online_rescale_elements(attention, t_red, strategy.split_k)
                # Causal source counts encode the live-score fraction already
                # enumerated by online_rescale_elements. Rectangular panels
                # retain the declared operations per carried output element.
                if not attention["causal_upper_left"]:
                    rescale_ops *= stage.op_counts.tile_rescaling_ops_per_step
            else:
                steps = math.ceil(axis_map[r_ax].extent / (t_red * max(1, strategy.split_k)))
                rescale_ops = par_vol * steps * stage.op_counts.tile_rescaling_ops_per_step
            ru = resolve_compute_unit_name(stage.op_counts.tile_rescaling_unit, strategy)
            raw_unit_ops[ru] = raw_unit_ops.get(ru, 0.0) + rescale_ops
            if reports_flops(ru):
                total_logical_flops += rescale_ops

    matrix_loop = None
    matrix_unit = None
    attention_issue = None
    if attention and "pv_probability_components" in attention and strategy.mul_dtype != DType.BF16:
        attention = dict(attention, pv_probability_components=1)
    if attention and stage.kind == StageKind.MMA_LOOP and attention.get("pv_probability_components", 1) > 1:
        # Each output stripe recomputes its softmax. Round the leading term,
        # then widen, subtract and round each residual before the PV contractions.
        vector_work = attention_work(attention, stage.active_axes, tiles, split_k=strategy.split_k)
        scores = vector_work["qk_issued_flops"] // (2 * attention["key_width"])
        residuals = attention["pv_probability_components"] - 1
        raw_unit_ops["cvt"] = raw_unit_ops.get("cvt", 0) + scores * (1 + 2 * residuals)
        raw_unit_ops["valu_f32"] = raw_unit_ops.get("valu_f32", 0) + scores * residuals
    # Matrix Core 硬件原子尺寸 (16x16xK) 边界向上取整填充开销
    padded_unit_ops: Dict[str, float] = {}
    for u_name, ops_val in raw_unit_ops.items():
        u_spec = comp_p.units.get(u_name)
        # In a matrix stage the vector FMA rescales the carried PV output.
        # Only the contraction unit owns the QK/PV instruction ledger.
        if attention and (u_name.startswith("mma_") or (stage.kind != StageKind.MMA_LOOP and u_name == "vfma_f32")):
            atom = u_spec.mma_tile_mnk if u_spec else None
            attention_issue = attention_work(attention, stage.active_axes, tiles, atom, split_k=strategy.split_k)
            padded_unit_ops[u_name] = attention_issue["qk_issued_flops"] + attention_issue["pv_issued_flops"]
            continue
        if u_spec and u_spec.mma_tile_mnk is not None and len(par_axes) >= 1:
            if (spec is not None and stage.kind == StageKind.MMA_LOOP and len(par_axes) >= 2 and len(red_axes) == 1
                    and token_chunk_mult == 1 and stage.op_counts.tile_rescaling_unit is None):
                k_axis = red_axes[0]
                panels = math.ceil(k_axis.extent / (tiles.get(k_axis.name, k_axis.extent) * strategy.split_k))
                compiled = spec.tags.get("compiled_matrix_loops", {}).get(stage.stage_id) if spec else None
                matrix_unit = u_spec
                matrix_loop = matrix_issue_ledger(u_spec, strategy, occ, profile, par_axes, k_axis, traffic,
                                                  panels, spec=spec, dag=dag, stage=stage, unfused=force_unfused_stages,
                                                  memory_service_us=mem_res.t_mem_net_us, sustained=is_sustained,
                                                  compiled=compiled)
                # Count on the physical fragment grid. Preserve the number of contractions
                # per logical point for stages that contain more than one matrix operation.
                padded_unit_ops[u_name] = (matrix_loop["mma_wave_instructions"] * u_spec.work_per_wave_inst
                                           * ops_val / (2 * total_iter_vol))
                continue
            hm, hn, hk = u_spec.mma_tile_mnk
            eff_m = par_axes[-2].extent if len(par_axes) >= 2 else par_axes[0].extent
            eff_n = par_axes[-1].extent if len(par_axes) >= 2 else hn
            if token_chunk_mult > 1:
                eff_m = max(1, math.ceil(eff_m / token_chunk_mult))
            pad_m = math.ceil(eff_m / hm) * hm
            pad_n = math.ceil(eff_n / hn) * hn
            pad_k = math.ceil((red_vol / max(1, strategy.split_k)) / hk) * hk * max(1, strategy.split_k)
            pad_ratio = (pad_m / max(1, eff_m)) * (pad_n / max(1, eff_n)) * (pad_k / max(1, red_vol))
            padded_unit_ops[u_name] = ops_val * pad_ratio
        elif scalar_slots is not None:
            # Element arithmetic occupies vector scalar slots. Address decoding
            # is issued only once per packet, including the last masked wave.
            counted_indices = 0
            issued_indices = 0
            if issue and u_name == "ialu_u32" and traffic.layout_plan:
                address_ops = traffic.layout_plan.extra_index_int_ops
                counted_indices = address_ops * issue.groups
                issued_indices = address_ops * issue.issued_lane_slots
            padded_unit_ops[u_name] = (ops_val - counted_indices) * scalar_slots / total_iter_vol + issued_indices
        elif issue:
            # Predicated-off lanes still consume the issue slot. The logical
            # operation count exposed in reports is kept independent of this.
            padded_unit_ops[u_name] = ops_val * issue.issued_lane_slots / issue.groups
        else:
            padded_unit_ops[u_name] = ops_val

    if contraction and stage.stage_id == contraction.reducer_id and contraction.ledger["shuffle_lane_slots"]:
        padded_unit_ops["shfl"] = contraction.ledger["shuffle_lane_slots"]

    arithmetic = (matrix_loop or {}).get("arithmetic_schedule")
    if arithmetic:
        extra = arithmetic["extra_fp32_add_or_sub"]
        padded_unit_ops["valu_f32"] = padded_unit_ops.get("valu_f32", 0.) + extra
        raw_unit_ops["valu_f32"] = raw_unit_ops.get("valu_f32", 0.) + extra

    ideal_comp_us = 0.0
    for u_name, ops_val in raw_unit_ops.items():
        u_spec = comp_p.units.get(u_name, comp_p.units["vfma_f32"])
        pk = u_spec.peak_rate_tops_sustained if is_sustained else u_spec.peak_rate_tops_burst
        ideal_comp_us = max(ideal_comp_us, (ops_val / (pk * 1e12)) * 1e6)

    # Physical access and butterfly instructions do not change source FLOPs.
    extra_issue = {}
    projected_sfus = set()
    if traffic.projected_address_ops:
        extra_issue["ialu_u32"] = traffic.projected_address_ops
    if traffic.indirect_row_addresses:
        extra_issue["imad_u32"] = traffic.indirect_row_addresses
    if traffic.gather_shuffle_slots:
        extra_issue["shfl"] = traffic.gather_shuffle_slots
        if strategy.acc_dtype == DType.FP32 and any(u in raw_unit_ops for u in ("vfma_f32", "valu_f32")):
            extra_issue["valu_f32"] = traffic.gather_redundant_fold_slots
    for unit, per_point in stage.op_counts.per_iter_ops.items():
        if not unit.startswith("sfu_") or not 0 < per_point < 1:
            continue
        # Only a whole number of SFU operations per broadcast input point
        # identifies this domain. A per-output scalar tail has a different
        # projection and already belongs to the row reduction.
        per_output = per_point * red_vol
        if round(per_output) and math.isclose(per_output, round(per_output)):
            continue
        multipliers = {slots for omitted, slots in traffic.scalar_read_domains
                       if round(per_point * omitted) and math.isclose(per_point * omitted, round(per_point * omitted))}
        if len(multipliers) == 1:
            extra_issue[unit] = raw_unit_ops[unit] * (multipliers.pop() - 1)
            projected_sfus.add(unit)
    for unit, extra in extra_issue.items():
        padded_unit_ops[unit] = padded_unit_ops.get(unit, 0.0) + extra
        raw_unit_ops[unit] = raw_unit_ops.get(unit, 0.0) + extra

    if full_domain_copies > 1:
        raw_unit_ops = {u: n * full_domain_copies for u, n in raw_unit_ops.items()}
        padded_unit_ops = {u: n * full_domain_copies for u, n in padded_unit_ops.items()}

    num_k_tiles = 1
    if red_axes:
        r0 = red_axes[0]
        num_k_tiles = math.ceil(r0.extent / (max(1, tiles.get(r0.name, r0.extent)) * max(1, strategy.split_k)))

    smem_rw_b = traffic.smem_rw_bytes
    is_single_buf_smem_loop = (smem_rw_b > 0 and strategy.pipeline_stages == 1 and num_k_tiles > 1
                               and not (matrix_loop or {}).get("explicit_single_bank_ready"))
    smem_bytes_per_blk = smem_rw_b / max(1, occ.grid_blocks)
    waves_per_blk = max(1, strategy.block_threads // q.wave_size)
    packet = serial_lane_packet(spec, dag, stage, strategy) if spec and not smem_rw_b else None
    working_waves = math.ceil(packet.working_lanes / q.wave_size) if packet else waves_per_blk
    smem_ilp = 2.0 if stage.kind in {StageKind.SIMT_LOOP, StageKind.MMA_LOOP} else 1.0

    def _eval_smem_cu_bw_gbs(n_waves_cu: int) -> float:
        if mem_res.has_smem_conflict_risk:
            return (mem_p.shared_bank_free_bw_gbs * 0.45 + mem_p.shared_32way_conflict_bw_gbs * 0.55) / float(q.cu_count)
        v_sm = n_waves_cu * q.wave_size * min(16, max(4, strategy.vector_width_bytes)) * smem_ilp
        return max(5.0, mem_res.hw_smem_cu_gbs * (v_sm / (v_sm + mem_res.v_half_smem_cu_bytes)))

    exec_1blk_floor_us = 0.0
    gld_rounds_1blk = 1.0
    waves_per_simd = max(0.25, waves_per_blk / 4.0)
    if is_single_buf_smem_loop:
        smem_1blk_us = (smem_bytes_per_blk / (_eval_smem_cu_bw_gbs(waves_per_blk) * 1e9)) * 1e6
        comp_1blk_us = 0.0
        for u_name, p_ops in padded_unit_ops.items():
            u_spec = comp_p.units.get(u_name, comp_p.units["vfma_f32"])
            pk_chip = u_spec.peak_rate_tops_sustained if is_sustained else u_spec.peak_rate_tops_burst
            pk_cu = (pk_chip * 1e12) / q.cu_count
            lat_sec = u_spec.true_latency_ticks / (clk_ghz * 1e9)
            c_sat = (pk_cu * lat_sec) / max(1.0, u_spec.work_per_wave_inst)
            c_fl_1 = waves_per_blk * 1.5
            sat_1 = c_fl_1 / ((c_fl_1 ** 4 + c_sat ** 4) ** 0.25)
            comp_1blk_us = max(comp_1blk_us, ((p_ops / max(1, occ.grid_blocks)) / max(1e6, pk_cu * sat_1)) * 1e6)
        exec_1blk_floor_us = max(comp_1blk_us, smem_1blk_us)
        smem_write_per_blk_kt = traffic.smem_stage_load_bytes / max(1, occ.grid_blocks * num_k_tiles)
        gld_rounds_1blk = max(1.0, smem_write_per_blk_kt / max(1.0, float(strategy.block_threads * strategy.vector_width_bytes)))

    b_total = occ.max_blocks_on_busiest_cu
    t_comp_waves_us = 0.0
    projected_scalar_sfu_us = 0.0
    t_unhidden_barrier_us = 0.0
    dominant_unit = "none"
    dom_time = -1.0

    tile_out_elems = math.prod(
        (max(1, tiles.get(ax.name, 1)) for ax in par_axes),
        start=1,
    )
    elems_per_thr = tile_out_elems / float(max(1, strategy.block_threads))
    simt_ilp = max(1.0, min(8.0, max(elems_per_thr, strategy.vector_width_bytes / 4.0)))

    wave_groups: List[Tuple[int, int, int]] = []
    if b_total > 0:
        res_blks = max(1, occ.blocks_per_cu_residency)
        full_waves = (b_total - 1) // res_blks
        if full_waves > 0:
            wave_groups.append((full_waves, res_blks, q.cu_count * res_blks))
        tail_bw = b_total - full_waves * res_blks
        tail_active = max(tail_bw, occ.grid_blocks - (full_waves * res_blks) * q.cu_count)
        wave_groups.append((1, tail_bw, tail_active))

    tail_compute_us = 0.0
    phases = mem_res.stripe_phases
    for (repeat_waves, b_w, active_blks_wave), phase in product(wave_groups, phases or (None,)):
        phase_waves = math.ceil(phase.lanes / q.wave_size) if phase else working_waves
        w_active_cu = b_w * phase_waves

        wave_unit_times: List[Tuple[str, float]] = []
        for u_name, p_ops in padded_unit_ops.items():
            u_spec = comp_p.units.get(u_name, comp_p.units["vfma_f32"])
            pk_chip = u_spec.peak_rate_tops_sustained if is_sustained else u_spec.peak_rate_tops_burst
            pk_cu = (pk_chip * 1e12) / q.cu_count

            ops_per_block = p_ops / max(1, occ.grid_blocks)

            lat_sec = u_spec.true_latency_ticks / (clk_ghz * 1e9)
            c_sat = (pk_cu * lat_sec) / max(1.0, u_spec.work_per_wave_inst)

            if u_spec.mma_tile_mnk is not None:
                bm_t = tiles.get(par_axes[-2].name, 16) if len(par_axes) >= 2 else 16
                bn_t = tiles.get(par_axes[-1].name, 16) if len(par_axes) >= 1 else 16
                ilp = max(1.0, (math.ceil(bm_t / 16) * math.ceil(bn_t / 16)) / max(1, waves_per_blk))
            else:
                ilp = simt_ilp

            active_unit_waves = w_active_cu
            if contraction and issue:
                active_unit_waves = b_w * math.ceil(issue.max_working_lanes_per_cta / q.wave_size)
            elif contraction and contraction.staged_products:
                active_unit_waves = b_w * math.ceil(contraction.output_issue.max_working_lanes_per_cta / q.wave_size)
            if matrix_loop and u_spec.mma_tile_mnk:
                active_unit_waves = b_w * matrix_loop["mma_waves_per_cta"]
                if matrix_loop["scope"] == "native_output_fragments":
                    ilp = matrix_loop["independent_accumulator_fragments_per_cta"] / matrix_loop["mma_waves_per_cta"]
            if len(phases) == 2 and phase is phases[-1] and phase_waves < waves_per_blk:
                # The tail has no subsequent independent column packet. The
                # remaining wave can interleave with peers on its subcore, but
                # cannot borrow independent passes from the preceding stripe.
                ilp = min(ilp, packet.reduction_steps if packet else phase.trips)
            c_flight = active_unit_waves * ilp
            sat_eff = c_flight / ((c_flight ** 4 + c_sat ** 4) ** 0.25)
            subcore_cap = min(1.0, active_unit_waves / float(max(1, q.subcores_per_cu)))
            eff_cu_rate = max(1e6, pk_cu * min(subcore_cap, sat_eff))

            u_us = (b_w * ops_per_block / eff_cu_rate) * 1e6
            if phase:
                # A masked wave issues the instruction even if only a few lanes contribute.
                u_us *= phase.work_fraction * phase_waves * q.wave_size / phase.lanes
            if u_name in projected_sfus:
                projected_scalar_sfu_us += repeat_waves * u_us
            wave_unit_times.append((u_name, u_us))

        if wave_unit_times:
            wave_unit_times.sort(key=lambda x: x[1], reverse=True)
            u_dom_name, t_acc = wave_unit_times[0]
            if t_acc > dom_time:
                dom_time = t_acc
                dominant_unit = u_dom_name
            for u_sec_name, t_sec in wave_unit_times[1:]:
                eta = lookup_co_issue_eta(profile, u_dom_name, u_sec_name, strategy.wave_role_mode)
                t_acc += (1.0 - max(-1.0, min(1.0, eta))) * t_sec

            if smem_rw_b > 0:
                smem_wave_us = ((b_w * smem_bytes_per_blk) / (_eval_smem_cu_bw_gbs(w_active_cu) * 1e9)) * 1e6
                if phase:
                    smem_wave_us *= phase.work_fraction
                if (
                    u_dom_name.startswith("mma")
                    and not mem_res.has_smem_conflict_risk
                    and strategy.wave_role_mode != WaveRoleMode.SPLIT_WAVE
                ):
                    t_acc = max(t_acc, smem_wave_us)
                else:
                    eta_smem = lookup_co_issue_eta_with_memory(profile, u_dom_name, "shared_load", strategy.wave_role_mode)
                    t_acc = max(t_acc, smem_wave_us) + (1.0 - max(-1.0, min(1.0, eta_smem))) * min(t_acc, smem_wave_us) * 0.35

            if phase and phase is phases[-1]:
                tail_compute_us += repeat_waves * t_acc
            if is_single_buf_smem_loop:
                v_wave_chip = active_blks_wave * waves_per_blk * mem_res.per_wave_inflight_bytes
                conc_wave = v_wave_chip / (v_wave_chip + mem_p.littles_law_half_sat_bytes)
                loaded_hbm_lat_ns = mem_p.hbm_zero_load_latency_ns * (1.0 + 0.55 * conc_wave)
                per_kt_stall_ns = (
                    loaded_hbm_lat_ns
                    + (gld_rounds_1blk - 1.0) * (loaded_hbm_lat_ns * 0.78) / math.sqrt(waves_per_simd)
                    + 70.0
                )
                t_serial_1blk_us = exec_1blk_floor_us + num_k_tiles * per_kt_stall_ns * 1e-3
                fraction = phase.work_fraction if phase else 1.0
                t_serial_1blk_us *= fraction
                t_tput_wave = t_acc + fraction * b_w * num_k_tiles * 0.055
                t_wave_eff = ((t_serial_1blk_us ** 4) + (t_tput_wave ** 4)) ** 0.25
                t_unhidden_barrier_us += repeat_waves * max(0.0, t_wave_eff - t_acc)
                t_comp_waves_us += repeat_waves * t_acc
            else:
                t_comp_waves_us += repeat_waves * t_acc

    if contraction and stage.stage_id == contraction.reducer_id:
        # Independent columns can hide latency, but a CTA must finish the
        # longest worker carry followed by its owner's serial merge.
        unit_name = resolve_compute_unit_name(next(iter(stage.op_counts.per_iter_ops)), strategy)
        if unit_name in comp_p.units:
            chain_ticks = contraction.ledger["longest_accumulator_chain"] * comp_p.units[unit_name].true_latency_ticks
            serial_rows_us = contraction.rows_per_cta * chain_ticks / (clk_ghz * 1000)
            t_comp_waves_us = max(t_comp_waves_us, serial_rows_us)
    if contraction and smem_rw_b:
        # Both full-product staging and worker exchange use the shared port.
        shared_bw_per_cu = mem_p.shared_bank_free_bw_gbs / q.cu_count
        shared_service = smem_bytes_per_blk * occ.max_blocks_on_busiest_cu / (1000 * shared_bw_per_cu)
        t_comp_waves_us = max(t_comp_waves_us, shared_service)

    if matrix_loop:
        # All CTAs must finish. Mean work per scheduled block can hide a full
        # interior tile amongst short edge tiles. This path spans one CTA once.
        peak = matrix_unit.peak_rate_tops_sustained if is_sustained else matrix_unit.peak_rate_tops_burst
        time_per_instruction = matrix_unit.work_per_wave_inst * q.cu_count / (peak * 1e6)
        busiest_tile_us = matrix_loop["max_mma_wave_instructions_per_cta"] * time_per_instruction
        # The native schedule uses one accumulator per output fragment. A
        # compiled loop count alone does not identify its accumulator dependencies.
        chain = matrix_loop["longest_accumulator_chain"]
        dependency_us = (chain or 0) * matrix_unit.true_latency_ticks / (clk_ghz * 1000)
        matrix_loop["one_cta_mma_floor_us"] = max(busiest_tile_us, dependency_us)
        operand_issue_us = matrix_loop.get("shared_operand_issue", {}).get("service_us", 0.0)
        t_comp_waves_us = max(t_comp_waves_us, matrix_loop["one_cta_mma_floor_us"], operand_issue_us)
        if arithmetic:
            t_comp_waves_us = max(t_comp_waves_us, arithmetic["service_floor_us"])

    # 一维有序边界表数据相关二分查找：单 Wave 内 64 线程随探测步数发散产生的 L1 扇区串行重放耗时下界
    if spec is not None and stage.kind == StageKind.SIMT_LOOP:
        tmap = spec.tensor_map()
        for acc in stage.accesses:
            t_aux = tmap.get(acc.tensor_name)
            if (
                t_aux is not None
                and "read" in acc.access_mode
                and t_aux.role == "weight"
                and len(t_aux.shape) == 1
                and acc.bytes_per_point is not None
                and acc.bytes_per_point >= t_aux.dtype.bytes_exact * 2.5
                and t_aux.logical_bytes <= q.l1_cache_per_cu_bytes
            ):
                probe_steps = max(2, int(round(acc.bytes_per_point / max(1.0, t_aux.dtype.bytes_exact))))
                table_sectors = max(1.0, math.ceil(t_aux.logical_bytes / 16.0))
                wave_sector_replays = sum(
                    min(float(q.wave_size), float(1 << min(s, 10)), table_sectors)
                    for s in range(probe_steps)
                )
                num_waves_total = math.ceil(total_iter_vol / float(max(1, q.wave_size)))
                cu_frac = max(1.0 / float(q.cu_count), occ.active_cu_count / float(q.cu_count))
                l1_sram_bw_gbs = max(50.0, mem_p.shared_bank_free_bw_gbs * cu_frac)
                sector_b = 28.0 if (force_unfused_stages or not acc.can_stage_in_smem) else 10.0
                l1_div_us = (num_waves_total * wave_sector_replays * sector_b / (l1_sram_bw_gbs * 1e9)) * 1e6
                if force_unfused_stages:
                    wave_gens = math.ceil(
                        num_waves_total / max(1.0, float(occ.active_cu_count * 2.0))
                    )
                    serial_l1_us = wave_gens * probe_steps * mem_p.l1_hit_latency_ns * 1e-3 * 4.2
                    l1_div_us = max(l1_div_us, serial_l1_us)
                t_comp_waves_us = max(t_comp_waves_us, l1_div_us)

    # 循环携带真数据依赖链串行下界（如递推门控扫描、前向透射率积分）
    if stage.op_counts.serial_dep_unit and stage.op_counts.serial_dep_steps_per_iter > 0:
        su = comp_p.units.get(stage.op_counts.serial_dep_unit, comp_p.units["vfma_f32"])
        dep_steps = (red_vol / max(1, strategy.split_k)) * stage.op_counts.serial_dep_steps_per_iter
        serial_us = occ.residency_waves_on_busiest_cu * (dep_steps * su.true_latency_ticks / (clk_ghz * 1e3))
        t_comp_waves_us = max(t_comp_waves_us, serial_us)
        if dominant_unit == "none":
            dominant_unit = stage.op_counts.serial_dep_unit

    if attention_issue and attention_issue["mode"] == "mma":
        # Report the issued QK/PV atom slots, including stripe recomputation
        # and inactive lanes. The logical arithmetic and ideal time above
        # still describe the source operation.
        attention_unit = resolve_compute_unit_name("mma_auto", strategy)
        raw_unit_ops[attention_unit] = padded_unit_ops[attention_unit]

    return ComputeDurationResult(
        t_comp_net_us=t_comp_waves_us,
        t_unhidden_barrier_us=t_unhidden_barrier_us,
        ideal_comp_us=ideal_comp_us,
        dominant_unit=dominant_unit,
        total_logical_flops=total_logical_flops,
        work_by_unit=raw_unit_ops,
        pointwise_issue=issue,
        matrix_loop=matrix_loop,
        attention_issue=attention_issue,
        num_k_tiles=num_k_tiles,
        is_single_buf_smem_loop=is_single_buf_smem_loop,
        waves_per_blk=waves_per_blk,
        projected_scalar_sfu_us=projected_scalar_sfu_us,
        tail_compute_us=tail_compute_us,
        tail_drain_us=(_terminal_packet_drain_us(stage, strategy, profile, traffic, mem_res, wave_groups,
                                                 waves_per_blk, is_sustained, clk_ghz) if len(phases) == 2 else 0.0),
        packet_scoreboard_us=(packet.scoreboard_wait_us(stage, traffic, profile, occ, mem_res.per_wave_inflight_bytes)
                              if packet else 0.0),
    )
