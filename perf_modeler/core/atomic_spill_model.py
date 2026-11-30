"""原子冲突排队与局部内存栈帧溢出白盒物理模型。

对应校准数据源（严格限定第 0~5 模块与原生硬件微探针）：
- 模块 5.1 / 5.2 及原生 12 档冲突桶微探针：16 独立 L2 原子 Bank 冲突扩展曲线、无冲突类型×空间吞吐矩阵、
  二维连续特征行 16B 扇区合并与多 Bank 条带化、跨 L2 容量边界冷缺失 HBM RMW 带宽下界、Wave 分组预聚合恢复系数与作用域/内存序保留率；
- 模块 2C(2)：局部内存栈溢出惩罚斜率 (81.97 ns/byte) 与 8B 对齐读写带宽下界。
"""

import math
from typing import Dict, Tuple

from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    KernelSpec,
    OccupancyMetrics,
    StrategyPoint,
)
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import DType, ReductionPolicy, ResidencePolicy


def _interp_bucket_curve_gops(lut: Dict[str, float], buckets: float) -> float:
    """在实测 12 档冲突桶净吞吐曲线上按桶数对数插值查询全片 L2 原子吞吐 (GOps/s)。"""
    pts = sorted((float(int(k)), float(v)) for k, v in lut.items())
    if not pts:
        return 17.70
    if buckets <= pts[0][0]:
        return pts[0][1]
    if buckets >= pts[-1][0]:
        return pts[-1][1]
    lb = math.log2(buckets)
    for i in range(len(pts) - 1):
        b0, g0 = pts[i]
        b1, g1 = pts[i + 1]
        if b0 <= buckets <= b1:
            t = (lb - math.log2(b0)) / max(1e-9, math.log2(b1) - math.log2(b0))
            return g0 * (1.0 - t) + g1 * t
    return pts[-1][1]


def evaluate_atomic_duration_us(
    *,
    spec: KernelSpec,
    strategy: StrategyPoint,
    occ: OccupancyMetrics,
    profile: HardwareProfile,
    total_updates: float,
    dtype: DType,
    is_cas: bool,
    contiguous_width: int = 1,
) -> float:
    """基于 16-Bank L2 冲突曲线、16B 扇区合并、作用域内存序与收敛策略计算原子阶段净耗时。"""
    if total_updates <= 0 or strategy.reduction_policy == ReductionPolicy.ROW_EXCLUSIVE_GATHER:
        return 0.0

    ap = profile.atomics
    q = profile.quota
    nc = spec.numerical_contract
    ds = spec.dynamic_stats

    dt_key = "fp32"
    if dtype == DType.FP16:
        dt_key = "fp16"
    elif dtype == DType.BF16:
        dt_key = "bf16"
    elif dtype == DType.FP64:
        dt_key = "fp64"
    elif dtype in {DType.INT64, DType.UINT64}:
        dt_key = "u64"
    elif dtype in {DType.INT32, DType.UINT32}:
        dt_key = "u32"

    op_prefix = "cas" if is_cas else "add"
    so_key = f"{nc.consistency_scope.value}__{nc.memory_order.value}"
    so_ret = ap.scope_order_retention_lut.get(so_key, 0.85)
    cu_scale = max(1.0 / float(q.cu_count), occ.active_cu_count / float(q.cu_count))

    # 策略分支 1：片上 Shared 私有表局部累加 + 块尾批量合并写回全局
    if strategy.reduction_policy == ReductionPolicy.SMEM_PRIVATE_ATOMIC:
        smem_base_gops = ap.uncontended_atomic_gops_lut.get(
            f"{op_prefix}__{dt_key}__shared",
            ap.uncontended_atomic_gops_lut.get("add__u32__shared", 17.70),
        )
        smem_uncontended = smem_base_gops * cu_scale
        smem_hot_rate = max(smem_uncontended * 0.28, ap.single_hotspot_gops * occ.active_cu_count * 0.45)
        c_hot = min(1.0, max(0.0, ds.atomic_hot_collision_ratio))
        t_local_us = (
            (total_updates * (1.0 - c_hot) / (smem_uncontended * 1e9))
            + (total_updates * c_hot / (min(smem_uncontended, smem_hot_rate) * 1e9))
        ) * 1e6

        bins = ds.atomic_unique_buckets
        init_bytes = occ.grid_blocks * bins * strategy.acc_dtype.bytes_exact
        t_init_us = (init_bytes / (profile.memory.shared_bank_free_bw_gbs * cu_scale * 1e9)) * 1e6 + 0.6
        global_merge_ops = occ.grid_blocks * bins
        g_base = ap.uncontended_atomic_gops_lut.get(f"{op_prefix}__{dt_key}__global", 17.70) * so_ret
        t_merge_us = (global_merge_ops / (max(1.5, g_base * 0.65) * 1e9)) * 1e6 + 0.8
        return t_local_us + t_init_us + t_merge_us

    # 策略分支 2 & 3：全局直接原子或 Wave 内手工分组预聚合原子
    tensors_list = getattr(spec, "tensors", []) or []
    if any(t.storage.value == "host_pinned" and t.role in {"output", "inout"} for t in tensors_list):
        return (total_updates / (max(1e-4, ap.host_pinned_atomic_gops) * 1e9)) * 1e6

    peer_ret = (
        ap.peer_atomic_retention_ratio
        if any(t.storage.value == "peer_hbm" and t.role in {"output", "inout"} for t in tensors_list)
        else 1.0
    )

    # 二维连续特征行 (W_contig > 1) 的 16B 扇区合并与多 Bank 地址条带化
    w_contig = max(1, int(contiguous_width))
    if is_cas or w_contig <= 1:
        c_coal = 1.0
    elif dtype in {DType.INT64, DType.UINT64, DType.FP64}:
        c_coal = min(2.0, float(w_contig))
    else:
        c_coal = min(4.0, float(w_contig))

    total_tx = total_updates / c_coal
    sectors_per_row = max(1.0, float(w_contig) / c_coal)
    b_uniq_rows = max(1, ds.atomic_unique_buckets)
    b_hot_rows = max(1, min(b_uniq_rows, ds.atomic_hot_buckets))
    b_hot_sec = float(b_hot_rows) * sectors_per_row
    b_uniq_sec = max(b_hot_sec, float(b_uniq_rows) * sectors_per_row)

    u32_ref = ap.uncontended_atomic_gops_lut.get("add__u32__global", 17.70)
    if is_cas:
        dtype_mult = ap.uncontended_atomic_gops_lut.get(f"cas__{dt_key}__global", 6.93) / u32_ref
    elif dt_key in {"fp16", "bf16"}:
        if w_contig >= 2:
            # 对齐连续行更新走原生打包 f16x2 / bf16x2 硬件向量原子管线（无 CAS 循环）
            dtype_mult = 0.55
        else:
            dtype_mult = ap.uncontended_atomic_gops_lut.get(f"add__{dt_key}__global", 2.0) / u32_ref
    else:
        dtype_mult = ap.uncontended_atomic_gops_lut.get(f"add__{dt_key}__global", u32_ref) / u32_ref

    measured_curve = ap.global_u32_add_bucket_gops_104x256

    def _l2_sector_rate_gops(num_sec_buckets: float) -> float:
        if measured_curve:
            base_gops = _interp_bucket_curve_gops(measured_curve, num_sec_buckets)
        else:
            # 无补测曲线时按 16 独立 L2 原子 Bank 物理线性饱和上界推导
            bank_cap = min(16.0, max(1.0, num_sec_buckets)) * ap.single_hotspot_gops
            uncont_cap = u32_ref * (1.15 if num_sec_buckets >= 16.0 else 1.0)
            base_gops = min(uncont_cap, bank_cap)
        return max(1e-3, base_gops * dtype_mult * so_ret * cu_scale * peer_ret)

    c_hot = min(1.0, max(0.0, ds.atomic_hot_collision_ratio))
    hot_rate = _l2_sector_rate_gops(b_hot_sec)
    cold_rate = _l2_sector_rate_gops(b_uniq_sec)

    eff_tx_hot = total_tx * c_hot
    eff_tx_cold = total_tx * (1.0 - c_hot)

    if strategy.reduction_policy == ReductionPolicy.WAVE_LEADER_ATOMIC and not is_cas:
        expected_wave_coll = max(1.0, min(64.0, 1.0 + 63.0 * (c_hot / max(1.0, b_hot_sec ** 0.5))))
        eff_tx_hot /= expected_wave_coll
        cold_rate *= ap.wave_leader_agg_recovery_ratio

    t_l2_us = (
        (eff_tx_cold / (max(1e-3, cold_rate) * 1e9))
        + (eff_tx_hot / (max(1e-3, hot_rate) * 1e9))
    ) * 1e6

    # 当冷桶目标工作集超出 8 MiB L2 有效驻留容量时，L2 缺失扇区触发 HBM 读-改-写往返流量下界
    l2_eff_bytes = q.l2_cache_total_bytes * 0.85
    cold_ws_bytes = float(b_uniq_rows) * float(w_contig) * dtype.bytes_exact
    t_hbm_rmw_us = 0.0
    if cold_ws_bytes > l2_eff_bytes and eff_tx_cold > 0.0:
        miss_frac = max(0.0, 1.0 - (l2_eff_bytes / cold_ws_bytes))
        rmw_bytes = eff_tx_cold * miss_frac * 64.0
        eff_rmw_bw_gbs = max(10.0, profile.memory.hbm_peak_bw_1r1w_vec4_gbs * cu_scale * peer_ret * 0.75)
        t_hbm_rmw_us = (rmw_bytes / (eff_rmw_bw_gbs * 1e9)) * 1e6

    return max(t_l2_us, t_hbm_rmw_us)


def evaluate_register_spill_duration(
    *,
    dag: AlgorithmicDAG,
    strategy: StrategyPoint,
    occ: OccupancyMetrics,
    profile: HardwareProfile,
    red_vol: int,
    active_waves_chip: int,
    waves_per_blk: int,
    retain_spill_already_settled: bool,
) -> Tuple[float, float, bool]:
    """计算局部内存寄存器溢出流量与附加停顿耗时 (spill_penalty_us, spill_traffic_bytes, settled_flag)。"""
    if occ.spill_bytes_per_thread <= 0:
        return 0.0, 0.0, retain_spill_already_settled

    mem_p = profile.memory
    res_map = strategy.residence_dict()
    is_retain_spill = any(res_map.get(e.edge_id) == ResidencePolicy.REGISTER_RETAIN for e in dag.edges)
    if is_retain_spill and retain_spill_already_settled:
        return 0.0, 0.0, True

    settled_now = retain_spill_already_settled
    if is_retain_spill:
        settled_now = True
        rw_passes = 1.0
    else:
        rw_passes = max(2.0, min(16.0, red_vol / 64.0))

    total_threads = occ.grid_blocks * strategy.block_threads
    spill_traffic_b = total_threads * occ.spill_bytes_per_thread * 2.0 * rw_passes
    stp_ldp_peak_gbs = mem_p.hbm_peak_bw_1r1w_vec4_gbs * mem_p.width_alignment_retention_lut.get("8__0", 0.992)
    stack_v_in = active_waves_chip * mem_p.inflight_bytes_per_wave_base * 1.5
    stack_conc = stack_v_in / (stack_v_in + mem_p.littles_law_half_sat_bytes)
    eff_local_bw = max(15.0, stp_ldp_peak_gbs * stack_conc)

    waves_on_busiest_cu = occ.max_blocks_on_busiest_cu * waves_per_blk
    lsu_stall_us = (
        waves_on_busiest_cu
        * occ.spill_bytes_per_thread
        * (mem_p.local_spill_ns_per_thread_byte_chip / 24.0)
        * 1e-3
        * rw_passes
    )
    t_spill_us = max((spill_traffic_b / (eff_local_bw * 1e9)) * 1e6, lsu_stall_us)
    return t_spill_us, spill_traffic_b, settled_now
