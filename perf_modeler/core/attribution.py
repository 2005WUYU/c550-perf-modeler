"""细粒度白盒性能瓶颈归因与开发者施工指引生成器 (Bottleneck Attribution & Developer Advisor)。"""

from typing import Dict, List, Optional

from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    BottleneckAttribution,
    KernelSpec,
    OccupancyMetrics,
    StageBreakdown,
    StrategyPoint,
)
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import BottleneckCategory, PowerStateMode
from .cost_estimator import _resolve_compute_unit_name
from .compute_model import reports_flops


def build_bottleneck_attribution(
    spec: KernelSpec,
    dag: AlgorithmicDAG,
    strategy: StrategyPoint,
    occ: OccupancyMetrics,
    breakdowns: List[StageBreakdown],
    total_us: float,
    profile: HardwareProfile,
) -> BottleneckAttribution:
    """将预测总耗时精确归因至 12 类硬件物理瓶颈，并生成面向底层编码的具体修改指令。"""
    q = profile.quota
    is_sustained = spec.power_mode == PowerStateMode.THERMAL_SUSTAINED

    weights: Dict[BottleneckCategory, float] = {cat: 0.0 for cat in BottleneckCategory}

    total_hbm_b = 0.0
    total_flops = 0.0
    dom_peak_tops = 0.0
    for st_node in dag.stages:
        for u_key in st_node.op_counts.per_iter_ops:
            ru = _resolve_compute_unit_name(u_key, strategy)
            if reports_flops(ru) and ru in profile.compute.units:
                us = profile.compute.units[ru]
                dom_peak_tops = max(
                    dom_peak_tops,
                    us.peak_rate_tops_sustained if is_sustained else us.peak_rate_tops_burst,
                )
    if dom_peak_tops <= 0.0:
        vfma = profile.compute.units["vfma_f32"]
        dom_peak_tops = vfma.peak_rate_tops_sustained if is_sustained else vfma.peak_rate_tops_burst

    for sb in breakdowns:
        total_hbm_b += sb.hbm_bytes
        total_flops += sb.logical_flops if sb.logical_flops > 0 else (sb.hbm_bytes * sb.arithmetic_intensity_flop_per_byte)

        # 1. 启动与同步
        weights[BottleneckCategory.LAUNCH_SYNC_OVERHEAD] += sb.launch_sync_us + sb.pipe_fill_drain_us * 0.5
        # 2. 局部内存溢出
        weights[BottleneckCategory.REGISTER_SPILL] += sb.spill_penalty_us
        # 3. 原子冲突排队
        weights[BottleneckCategory.ATOMIC_CONTENTION] += sb.atomic_net_us
        # 4. 跨卡互联与 RDMA
        if sb.dominant_compute_unit in {"p2p_uni", "p2p_bidir", "allreduce", "allgather", "reducescatter", "alltoall", "roce_write", "roce_read", "h2d", "d2h", "d2d", "d2d_sm"}:
            weights[BottleneckCategory.INTERCONNECT_RDMA] += sb.stage_total_us
            continue

        # 5. 访存分解 (HBM vs L2 vs Shared Conflict)
        if sb.mem_net_us > 0:
            l2_frac = sb.l2_hit_ratio * 0.5
            weights[BottleneckCategory.L2_CACHE_BANDWIDTH] += sb.mem_net_us * l2_frac
            weights[BottleneckCategory.HBM_BANDWIDTH] += sb.mem_net_us * (1.0 - l2_frac)

        if sb.smem_bytes > 0 and strategy.swizzle_mode.value == "none":
            weights[BottleneckCategory.SHARED_MEMORY_CONFLICT] += min(sb.comp_net_us * 0.15, 5.0)

        # 6. 计算分解（按主导计算单元分类）
        u = sb.dominant_compute_unit
        if reports_flops(u) and u in profile.compute.units:
            uspec = profile.compute.units[u]
            dom_peak_tops = max(
                dom_peak_tops,
                uspec.peak_rate_tops_sustained if is_sustained else uspec.peak_rate_tops_burst,
            )
        if u.startswith("mma"):
            weights[BottleneckCategory.MATRIX_CORE] += sb.comp_net_us
        elif u.startswith("sfu"):
            weights[BottleneckCategory.SFU_TRANSCENDENTAL] += sb.comp_net_us
        elif u == "cvt":
            weights[BottleneckCategory.CVT_QUANT_DEQUANT] += sb.comp_net_us
        else:
            weights[BottleneckCategory.VECTOR_ALU] += sb.comp_net_us

        # 7. 波次空转或 CU 数量未喂饱惩罚单独剥离展示
        under_occ_ratio = 0.0
        if occ.active_cu_count < q.cu_count:
            under_occ_ratio = 1.0 - (occ.active_cu_count / float(q.cu_count))
        elif occ.cu_imbalance_factor > 1.15:
            under_occ_ratio = (occ.cu_imbalance_factor - 1.0) / occ.cu_imbalance_factor * 0.5

        if under_occ_ratio > 0.05:
            transfer_w = (sb.mem_net_us + sb.comp_net_us) * under_occ_ratio * 0.6
            weights[BottleneckCategory.WAVE_UNDER_OCCUPANCY] += transfer_w

    sum_w = sum(weights.values())
    if sum_w <= 1e-9:
        weights[BottleneckCategory.LAUNCH_SYNC_OVERHEAD] = 1.0
        sum_w = 1.0

    share_pct = {
        cat.value: round((val / sum_w) * 100.0, 2)
        for cat, val in weights.items()
    }
    sorted_cats = sorted(weights.items(), key=lambda x: x[1], reverse=True)
    primary_cat = sorted_cats[0][0]
    secondary_cat: Optional[BottleneckCategory] = (
        sorted_cats[1][0] if len(sorted_cats) > 1 and (sorted_cats[1][1] / sum_w) >= 0.12 else None
    )

    sec_time = max(total_us * 1e-6, 1e-12)
    achieved_tflops = (total_flops / sec_time) / 1e12
    achieved_bw_gbs = (total_hbm_b / sec_time) / 1e9

    comp_pct = min(100.0, (achieved_tflops / max(dom_peak_tops, 1e-6)) * 100.0)
    mem_pct = min(100.0, (achieved_bw_gbs / max(profile.memory.hbm_peak_bw_1r1w_vec4_gbs, 1e-6)) * 100.0)
    occ_pct = min(100.0, (occ.active_waves_per_cu / float(q.max_waves_per_cu)) * 100.0)

    directives = _generate_directives(strategy, occ, primary_cat, secondary_cat, profile)

    return BottleneckAttribution(
        primary_bottleneck=primary_cat,
        secondary_bottleneck=secondary_cat,
        category_share_pct=share_pct,
        achieved_tflops=round(achieved_tflops, 3),
        achieved_hbm_bw_gbs=round(achieved_bw_gbs, 2),
        compute_roofline_pct=round(comp_pct, 2),
        memory_roofline_pct=round(mem_pct, 2),
        cu_occupancy_pct=round(occ_pct, 2),
        actionable_directives=directives,
    )


def _generate_directives(
    strategy: StrategyPoint,
    occ: OccupancyMetrics,
    primary: BottleneckCategory,
    secondary: Optional[BottleneckCategory],
    profile: HardwareProfile,
) -> List[str]:
    tips: List[str] = []
    q = profile.quota

    half_smem_b = q.shared_mem_per_cu_bytes // 2
    half_smem_kib = half_smem_b // 1024
    l2_mib = q.l2_cache_total_bytes / (1024.0 * 1024.0)
    l2_eff_mib = round(l2_mib * 0.85, 1)
    l2_mib_label = f"{int(l2_mib)}MiB" if abs(l2_mib - round(l2_mib)) < 1e-6 else f"{l2_mib:.1f}MiB"

    if occ.spill_bytes_per_thread > 0:
        tips.append(
            f"当前每线程活跃寄存器达 {occ.live_registers_per_thread}，产生 {occ.spill_bytes_per_thread}B 局部内存溢出；"
            f"应缩小单块输出瓦片、启用 Split-K 或切换为重读/片上压缩驻留将寄存器压回 {q.max_registers_per_thread} 以内。"
        )
    if occ.shared_mem_bytes_per_block > half_smem_b:
        tips.append(
            f"单块 Shared 用量 {occ.shared_mem_bytes_per_block}B 跨过 {half_smem_kib}KiB 驻留台阶，每 CU 锁死 1 Block；"
            f"若处于访存或延迟受限区，建议压缩片上精度（如原样暂存 FP8/INT8）将块容量控制在 <={half_smem_kib}KiB 恢复 >=2 Blocks/CU。"
        )
    if primary == BottleneckCategory.WAVE_UNDER_OCCUPANCY or occ.grid_blocks < q.cu_count:
        tips.append(
            f"总网格块数 G={occ.grid_blocks}（最忙 CU 波次不均放大系数 {occ.cu_imbalance_factor:.2f}x），"
            f"应沿归约维启用适度 Split-K（注意使总块数贴近 {q.cu_count * occ.blocks_per_cu_residency} 整数波次且中间态 <={l2_eff_mib:g}MiB 留存 L2）。"
        )
    if primary == BottleneckCategory.HBM_BANDWIDTH:
        tips.append(
            f"受限于全局 HBM 带宽：确保启用 16B (vector4 / ldg_b128) 对齐访问、对二维矩阵开启 GROUP_M={max(4, strategy.group_m)} 提升 {l2_mib_label} L2 跨块复用。"
        )
    if primary == BottleneckCategory.SFU_TRANSCENDENTAL or secondary == BottleneckCategory.SFU_TRANSCENDENTAL:
        sfu_exp2 = profile.compute.units.get("sfu_exp2")
        sfu_rate = sfu_exp2.peak_rate_tops_burst if sfu_exp2 else 2.23
        eta_same = profile.compute.co_issue_eta_same_wave.get("mma__sfu", 0.239)
        eta_split = profile.compute.co_issue_eta_split_wave.get("mma__sfu", 0.705)
        if eta_split > eta_same + 0.05:
            sfu_advice = f"应采用双 Wave 组乒乓分工使跨 Wave 重叠率升至 {eta_split:.3f}。"
        else:
            sfu_advice = f"当前同 Wave 与跨 Wave 重叠率分别为 {eta_same:.3f} / {eta_split:.3f}，优先维持同 Wave 交织减少同步开销。"
        tips.append(
            f"SFU 超越函数吞吐（exp2f 仅 {sfu_rate:.2f} TOps/s，同 Wave 与 MMA 重叠率 {eta_same:.3f}）构成关键约束；"
            + sfu_advice
        )
    if primary == BottleneckCategory.ATOMIC_CONTENTION:
        tips.append(
            f"全局原子碰撞排队成为主导瓶颈（禁用半精度打包原子 f16x2/bf16x2）；"
            f"若桶数可装入 {half_smem_kib}KiB 优先改用片上 Shared 私有表聚合，高碰撞大规模更新建议切换为先空间分桶再按目标行独占 vFMA 聚集。"
        )
    if primary == BottleneckCategory.INTERCONNECT_RDMA:
        tips.append(
            "跨卡/跨机通信主导耗时：常驻轮询缓冲区须使用 mcDeviceMallocFinegrained，大专家权重重叠应按本地专家组切分流水而非按输入 Token 微批切分。"
        )
    if not tips:
        tips.append(
            f"当前策略已对齐 {q.device_name} 硬件配额与流水发射边界（单 CU 驻留 {occ.blocks_per_cu_residency} Blocks / {occ.active_waves_per_cu} Waves），"
            "可直接按该分块与指令通道配置编写底层内核。"
        )
    return tips
