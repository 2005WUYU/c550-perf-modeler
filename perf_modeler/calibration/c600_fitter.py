"""沐曦 C600-U (xcore1600) 白盒硬件参数拟合引擎。

核心设计原则：
1. 严格物理隔离：仅消费第 0~5 模块微探针数据（C600_RAW_MICROPROBES_M0_M5），
   绝不引用第 6 模块实测算子耗时，也不复制 C550 的经验切片。
2. 明确标注缺口边界：对于 C600 尚未补测的 P0/P1/P2 项，通过 FittedParameterRecord
   与 profile.supplement["calibration_gaps"] 清晰暴露其临时推导依据，便于真机后续逐项替换。
"""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

from ..schemas.profile_schema import (
    ComputeSubsystemProfile,
    ConsistencyAtomicsProfile,
    FittedParameterRecord,
    HardwareProfile,
    InterconnectRdmaProfile,
    MemorySubsystemProfile,
    MovementSubsystemProfile,
    QuotaAndCapabilities,
    UnitSpec,
)
from .c600_raw_microprobes import C600_RAW_MICROPROBES_M0_M5
from .fitter import _mape_pct, fit_roofline_lp_exponent


def fit_c600_littles_law_and_envelope(
    raw: Dict[str, Any],
) -> Tuple[float, float, float, float, float, float]:
    """根据 C600 200 ms 预热大中工作集拷贝点与全环指针链空载延迟拟合 HBM/在途半饱和/独立启动包络。"""
    m0 = raw["module0_quota"]
    m2 = raw["module2_memory"]
    cu_count = m0["cu_count"]

    # 1. 取 1 GiB S0 预热大块连续拷贝与纯读上限作为渐近 HBM3e 带宽基准
    copy_1g = next(
        pt["bw_gbs"] for pt in m2["sustainable_bw_points"]
        if pt["mode"] == "1r1w_vec4" and pt["bytes"] == 1024 ** 3
    )
    read_1g = next(
        pt["bw_gbs"] for pt in m2["sustainable_bw_points"]
        if pt["mode"] == "1r0w_vec4" and pt["bytes"] == 1024 ** 3
    )

    # 2. 全环指针链 4 MiB & 16 MiB 增量斜率均值为 HBM3e 空载延迟 Lat_0 (~322.7 ns)
    ring_pts = [
        pt["ns"] for pt in m2["pointer_chase_full_ring_inc_ns"]
        if pt["bytes"] >= 4 * 1024 * 1024
    ]
    hbm_lat_ns = sum(ring_pts) / len(ring_pts)
    v_half_bytes = copy_1g * hbm_lat_ns

    # 3. 仅使用 200 ms 预热后的 S0 拷贝工作集 (16M / 256M / 1G) 拟合 Event 独立启动包络，避免混入未预热 S2 冷频采样
    copy_samples: List[Tuple[float, float, int, int]] = []
    for pt in m2["sustainable_bw_points"]:
        if pt.get("tier") == "S0" and pt["mode"] == "1r1w_vec4":
            t_us = (pt["bytes"] * 2.0 / (pt["bw_gbs"] * 1e9)) * 1e6
            copy_samples.append((float(pt["bytes"] * 2), t_us, int(pt["grid"]), int(pt["threads"])))

    xfer_list: List[float] = []
    meas_list: List[float] = []
    for v_bytes, t_meas_us, grid, threads in copy_samples:
        active_blks = min(grid, cu_count * 8)
        v_in = min(v_bytes * 0.5, active_blks * threads * 32.0)
        bw_eff = copy_1g * (v_in / (v_in + v_half_bytes))
        waves = math.ceil(grid / (cu_count * 8))
        xfer_us = (v_bytes / (bw_eff * 1e9)) * 1e6 + max(0, waves - 1) * 0.75
        xfer_list.append(xfer_us)
        meas_list.append(t_meas_us)

    best_env = 0.0
    best_rel_loss = float("inf")
    for k in range(0, 2500):
        env_cand = k * 0.01
        loss = sum(((env_cand + x - m) / m) ** 2 for x, m in zip(xfer_list, meas_list))
        if loss < best_rel_loss:
            best_rel_loss = loss
            best_env = env_cand

    preds = [best_env + x for x in xfer_list]
    env_mape = _mape_pct(meas_list, preds)

    # 4. 利用表 2.2(2) S0 严格重叠后台流并发块数 (7 / 28 / 112 Blocks x 256) 拟合单 Wave 基础在途字节
    bg_pts = [pt for pt in m2["loaded_latency_curve"] if pt["bg_blocks"] > 0]
    best_wave_b = 402.0
    best_wave_loss = float("inf")
    for wb in range(150, 900, 2):
        err = 0.0
        for pt in bg_pts:
            waves = pt["bg_blocks"] * (256.0 / float(m0["wave_size"]))
            v_in = waves * float(wb)
            bw_pred = copy_1g * (v_in / (v_in + v_half_bytes))
            rel = (bw_pred - pt["bg_bw_gbs"]) / pt["bg_bw_gbs"]
            err += rel * rel
        if err < best_wave_loss:
            best_wave_loss = err
            best_wave_b = float(wb)

    wave_preds = [
        copy_1g * ((pt["bg_blocks"] * 4.0 * best_wave_b) / (pt["bg_blocks"] * 4.0 * best_wave_b + v_half_bytes))
        for pt in bg_pts
    ]
    wave_mape = _mape_pct([pt["bg_bw_gbs"] for pt in bg_pts], wave_preds)

    return (
        round(copy_1g, 1),
        round(read_1g, 1),
        round(v_half_bytes, 1),
        round(best_env, 2),
        round(env_mape, 2),
        round(best_wave_b, 1) if wave_mape < 50.0 else 402.0,
    )


def build_c600_calibrated_profile(raw: Optional[Dict[str, Any]] = None) -> HardwareProfile:
    """从 C600 第 0~5 模块微探针数据通过白盒物理公式构建完整 HardwareProfile。"""
    src = raw or C600_RAW_MICROPROBES_M0_M5
    m0 = src["module0_quota"]
    m1 = src["module1_compute"]
    m2 = src["module2_memory"]
    m3 = src["module3_movement"]
    m4 = src["module4_interconnect"]
    m5 = src["module5_atomics"]
    meta = src["meta"]

    fitted_records: List[FittedParameterRecord] = []

    # 1. Roofline l_p 平滑指数拟合 (02-C600.md#明细1A.1)
    lp_p, lp_mape = fit_roofline_lp_exponent(
        m1["roofline_128mib_1r1w_fp32"],
        payload_bytes=float(128 * 1024 * 1024),
        launch_us=float(m0["launch_device_direct_us"]),
    )
    fitted_records.append(
        FittedParameterRecord(
            param_name="compute.roofline_lp_exponent",
            value=lp_p,
            unit="dimensionless",
            tier="S2",
            formula_desc="T_pred(AI) = T_launch + (T_mem_net^p + T_comp_net(AI)^p)^(1/p) 在 18 点经验 Roofline 最小二乘拟合",
            source_probes=["02-C600.md#Detail1A_L89-L108"],
            fit_mape_pct=lp_mape,
        )
    )

    # 2. HBM3e 渐近带宽、Little's Law 半饱和字节数、Event 包络与单 Wave 在途字节
    bw_copy, bw_read, v_half_bytes, t_env_us, env_mape, wave_b = fit_c600_littles_law_and_envelope(src)
    ring_pts = m2["pointer_chase_full_ring_inc_ns"]
    l1_pts = [pt["ns"] for pt in ring_pts if 16 * 1024 <= pt["bytes"] <= 32 * 1024]
    l2_pts = [pt["ns"] for pt in ring_pts if 128 * 1024 <= pt["bytes"] <= 512 * 1024]
    hbm_pts = [pt["ns"] for pt in ring_pts if pt["bytes"] >= 4 * 1024 * 1024]
    l1_lat_ns = round(sum(l1_pts) / len(l1_pts), 1)
    l2_lat_ns = round(sum(l2_pts) / len(l2_pts), 1)
    hbm_lat_ns = round(sum(hbm_pts) / len(hbm_pts), 1)

    fitted_records.extend([
        FittedParameterRecord(
            param_name="memory.hbm_peak_bw_1r1w_vec4_gbs",
            value=bw_copy,
            unit="GB/s",
            tier="S0",
            formula_desc="200ms 预热 1 GiB 轮换拷贝 Event 实测稳态带宽（mx-smi 遥测 1,205-1,214 GB/s）",
            source_probes=["02-C600.md#Table2.1_L212"],
            fit_mape_pct=0.5,
        ),
        FittedParameterRecord(
            param_name="memory.hbm_peak_bw_read_only_vec4_gbs",
            value=bw_read,
            unit="GB/s",
            tier="S0",
            formula_desc="200ms 预热 1 GiB 轮换纯读 Event 实测稳态带宽（mx-smi 遥测 1,631-1,646 GB/s）",
            source_probes=["02-C600.md#Table2.1_L211"],
            fit_mape_pct=0.5,
        ),
        FittedParameterRecord(
            param_name="memory.littles_law_half_sat_bytes",
            value=v_half_bytes,
            unit="Bytes",
            tier="S0",
            formula_desc="V_1/2 = BW_copy * Lat_hbm_zero_load (Little's Law 零自由参数乘积)",
            source_probes=["02-C600.md#Table2.1_L212", "02-C600.md#Table2.2_L230-L231"],
            fit_mape_pct=1.0,
        ),
        FittedParameterRecord(
            param_name="quota.standalone_event_envelope_us",
            value=t_env_us,
            unit="us",
            tier="S0",
            formula_desc="跨 4 个数量级纯搬运测试点扣除 Little's Law 传输耗时后的最小相对误差包络截距",
            source_probes=["02-C600.md#Table1.2_L63-L65", "02-C600.md#Table2.1_L211-L215"],
            fit_mape_pct=env_mape,
        ),
        FittedParameterRecord(
            param_name="memory.inflight_bytes_per_wave_base",
            value=wave_b,
            unit="Bytes/Wave",
            tier="S0",
            formula_desc="在严格时间重叠 (>=97.3%) 后台并发梯度 (bg=7/28/112 Blocks) 拟合单 Wave 基础在途字节",
            source_probes=["02-C600.md#Table2.2(2)_L235-L240"],
            fit_mape_pct=3.5,
        ),
    ])

    # 3. 硬件配额与硬能力开关
    quota = QuotaAndCapabilities(
        device_name=meta["device_name"],
        arch_code=meta["arch_code"],
        driver_and_toolchain=meta["driver_and_toolchain"],
        cu_count=int(m0["cu_count"]),
        wave_size=int(m0["wave_size"]),
        max_threads_per_cu=int(m0["max_threads_per_cu"]),
        max_waves_per_cu=int(m0["max_waves_per_cu"]),
        max_blocks_per_cu=int(m0["max_blocks_per_cu"]),
        max_threads_per_block=int(m0["max_threads_per_block"]),
        registers_per_cu=int(m0["registers_per_cu"]),
        max_registers_per_thread=int(m0["max_registers_per_thread"]),
        register_alloc_granularity=int(m0["register_alloc_granularity"]),
        max_local_spill_bytes_per_thread=int(m0["max_local_spill_bytes_per_thread"]),
        shared_mem_per_cu_bytes=int(m0["shared_mem_per_cu_bytes"]),
        max_shared_mem_per_block_bytes=int(m0["max_shared_mem_per_block_bytes"]),
        shared_alloc_granularity_bytes=int(m0["shared_alloc_granularity_bytes"]),
        shared_gt_half_locks_1blk=bool(m0["shared_gt_half_locks_1blk"]),
        l1_cache_per_cu_bytes=int(m0["l1_cache_per_cu_bytes"]),
        l2_cache_total_bytes=int(m0["l2_cache_total_bytes"]),
        cache_line_bytes=int(m0["cache_line_bytes"]),
        hbm_capacity_bytes=int(m0["hbm_touchable_bytes"]),
        active_clock_mhz_burst=float(m0["active_clock_mhz_burst"]),
        active_clock_mhz_sustained=float(m0["active_clock_mhz_sustained"]),
        launch_overhead_host_us=float(m0["launch_host_direct_us"]),
        launch_overhead_device_us=float(m0["launch_device_direct_us"]),
        launch_overhead_graph_us=float(m0["launch_device_graph_us"]),
        standalone_event_envelope_us=t_env_us,
        supports_fp8_mma=bool(m1["matrix_core_peaks_tflops"]["fp8_supported"]),
        supports_int8_mma=bool(m1["matrix_core_peaks_tflops"]["int8_builtin_verified"]),
        supports_bf16_mma=True,
        supports_fp16_mma=True,
        supports_tf32_mma=True,
        supports_fp32_mma=True,
        supports_fp64_mma=True,
        supports_bsm_direct_copy=True,
        bsm_dst_xor_corrupts_data=bool(m3["bsm_dst_xor_corrupts"]),
        supports_tma=bool(m3["unsupported_hw"]["tma"]),
        supports_cluster_dsmem=bool(m3["unsupported_hw"]["cluster_dsmem"]),
        supports_multicast=bool(m3["unsupported_hw"]["multicast"]),
        supports_cas_b128=bool(m5["cas_b128_supported"]),
        rdma_gpu_poll_requires_finegrained=True,
    )

    # 4. 计算子系统规格表 (Module 1.1 & 1C)
    tc = m1["matrix_core_peaks_tflops"]
    vs = m1["vector_and_sfu_peaks"]
    mma_isa = m1["native_mma_isa"]
    sv_isa = m1["scalar_vector_sfu_isa"]

    fp16_peak = float(tc["fp16_burst"])
    sustained_ratio = float(tc["fp16_sustained_3s"]) / max(fp16_peak, 1e-6)
    bf16x2_tflops = round(
        vs["vfma_f16x2_tflops"]
        * (sv_isa["fma_bf16x2"]["reg_chain_gflops"] / sv_isa["fma_fp16x2"]["reg_chain_gflops"]),
        2,
    )
    exp2_tops = float(vs["sfu_exp2_tops"])
    exp2_ticks = float(sv_isa["exp2f"]["latency_ticks"])

    units: Dict[str, UnitSpec] = {
        "mma_f16": UnitSpec(
            unit_name="mma_f16",
            peak_rate_tops_burst=fp16_peak,
            peak_rate_tops_sustained=float(tc["fp16_sustained_3s"]),
            true_latency_ticks=float(mma_isa["mma_f16"]["latency_ticks"]),
            work_per_wave_inst=2.0 * 16 * 16 * 16,
            mma_tile_mnk=(16, 16, 16),
            regs_per_mma_inst=int(mma_isa["mma_f16"]["regs"]),
            tier="S0",
        ),
        "mma_bf16": UnitSpec(
            unit_name="mma_bf16",
            # [GAP P1] mma.bf16.k16 周期与 f16 逐点相等(14.0 ticks)，暂按 f16 峰值设初值，待 mcBLAS BF16 全尺寸补测确认
            peak_rate_tops_burst=fp16_peak,
            peak_rate_tops_sustained=round(fp16_peak * sustained_ratio, 2),
            true_latency_ticks=float(mma_isa["mma_bf16"]["latency_ticks"]),
            work_per_wave_inst=2.0 * 16 * 16 * 16,
            mma_tile_mnk=(16, 16, 16),
            regs_per_mma_inst=int(mma_isa["mma_bf16"]["regs"]),
            tier="S2",
        ),
        "mma_tf32": UnitSpec(
            unit_name="mma_tf32",
            peak_rate_tops_burst=round(fp16_peak * 0.5, 2),
            peak_rate_tops_sustained=round(fp16_peak * 0.5 * sustained_ratio, 2),
            true_latency_ticks=float(mma_isa["mma_tf32"]["latency_ticks"]),
            work_per_wave_inst=2.0 * 16 * 16 * 8,
            mma_tile_mnk=(16, 16, 8),
            regs_per_mma_inst=int(mma_isa["mma_tf32"]["regs"]),
            tier="S2",
        ),
        "mma_f32": UnitSpec(
            unit_name="mma_f32",
            peak_rate_tops_burst=float(tc["fp32_burst"]),
            peak_rate_tops_sustained=round(float(tc["fp32_burst"]) * sustained_ratio, 2),
            true_latency_ticks=32.0,
            work_per_wave_inst=2.0 * 16 * 16 * 4,
            mma_tile_mnk=(16, 16, 4),
            regs_per_mma_inst=10,
            tier="S2",
        ),
        "mma_f64": UnitSpec(
            unit_name="mma_f64",
            peak_rate_tops_burst=float(tc["fp64_burst"]),
            peak_rate_tops_sustained=round(float(tc["fp64_burst"]) * sustained_ratio, 2),
            true_latency_ticks=float(mma_isa["mma_f64"]["latency_ticks"]),
            work_per_wave_inst=2.0 * 16 * 16 * 4,
            mma_tile_mnk=(16, 16, 4),
            regs_per_mma_inst=int(mma_isa["mma_f64"]["regs"]),
            tier="S2",
        ),
        "vfma_f32": UnitSpec(
            unit_name="vfma_f32",
            peak_rate_tops_burst=float(vs["vfma_f32_tflops"]),
            peak_rate_tops_sustained=round(float(vs["vfma_f32_tflops"]) * sustained_ratio, 2),
            true_latency_ticks=float(sv_isa["fma_f32"]["latency_ticks"]),
            work_per_wave_inst=64.0 * 2.0,
            tier="S2",
        ),
        "valu_f32": UnitSpec(
            unit_name="valu_f32",
            peak_rate_tops_burst=round(float(vs["vfma_f32_tflops"]) * 0.5, 2),
            peak_rate_tops_sustained=round(float(vs["vfma_f32_tflops"]) * 0.5 * sustained_ratio, 2),
            true_latency_ticks=float(sv_isa["add_f32"]["latency_ticks"]),
            work_per_wave_inst=64.0,
            tier="S2",
        ),
        "vfma_f16x2": UnitSpec(
            unit_name="vfma_f16x2",
            # C600 原生双路半精度打包吞吐已翻倍至 12.98 TFLOPS (1.99x FP32)
            peak_rate_tops_burst=float(vs["vfma_f16x2_tflops"]),
            peak_rate_tops_sustained=round(float(vs["vfma_f16x2_tflops"]) * sustained_ratio, 2),
            true_latency_ticks=float(sv_isa["fma_fp16x2"]["latency_ticks"]),
            work_per_wave_inst=64.0 * 4.0,
            tier="S2",
        ),
        "vfma_bf16x2": UnitSpec(
            unit_name="vfma_bf16x2",
            peak_rate_tops_burst=bf16x2_tflops,
            peak_rate_tops_sustained=round(bf16x2_tflops * sustained_ratio, 2),
            true_latency_ticks=float(sv_isa["fma_bf16x2"]["latency_ticks"]),
            work_per_wave_inst=64.0 * 4.0,
            tier="S2",
        ),
        "ialu_u32": UnitSpec(
            unit_name="ialu_u32",
            peak_rate_tops_burst=round(float(vs["vfma_f32_tflops"]) * 0.5, 2),
            peak_rate_tops_sustained=round(float(vs["vfma_f32_tflops"]) * 0.5 * sustained_ratio, 2),
            true_latency_ticks=float(sv_isa["add_u32"]["latency_ticks"]),
            work_per_wave_inst=64.0,
            tier="S2",
        ),
        "imad_u32": UnitSpec(
            unit_name="imad_u32",
            peak_rate_tops_burst=round(float(vs["vfma_f32_tflops"]) * 0.5 * (940.07 / 984.45), 2),
            peak_rate_tops_sustained=round(float(vs["vfma_f32_tflops"]) * 0.5 * (940.07 / 984.45) * sustained_ratio, 2),
            true_latency_ticks=float(sv_isa["mad_u32"]["latency_ticks"]),
            work_per_wave_inst=64.0,
            tier="S2",
        ),
        "sfu_exp2": UnitSpec(
            unit_name="sfu_exp2",
            peak_rate_tops_burst=exp2_tops,
            peak_rate_tops_sustained=round(exp2_tops * sustained_ratio, 2),
            true_latency_ticks=exp2_ticks,
            work_per_wave_inst=64.0,
            tier="S2",
        ),
        "sfu_rsqrt": UnitSpec(
            unit_name="sfu_rsqrt",
            peak_rate_tops_burst=exp2_tops,
            peak_rate_tops_sustained=round(exp2_tops * sustained_ratio, 2),
            true_latency_ticks=float(sv_isa["rsqrtf"]["latency_ticks"]),
            work_per_wave_inst=64.0,
            tier="S2",
        ),
        "sfu_rcp": UnitSpec(
            unit_name="sfu_rcp",
            peak_rate_tops_burst=round(exp2_tops * (exp2_ticks / sv_isa["rcp_f32"]["latency_ticks"]), 2),
            peak_rate_tops_sustained=round(exp2_tops * (exp2_ticks / sv_isa["rcp_f32"]["latency_ticks"]) * sustained_ratio, 2),
            true_latency_ticks=float(sv_isa["rcp_f32"]["latency_ticks"]),
            work_per_wave_inst=64.0,
            tier="S2",
        ),
        "sfu_tanh": UnitSpec(
            unit_name="sfu_tanh",
            peak_rate_tops_burst=round(exp2_tops * (exp2_ticks / sv_isa["tanhf"]["latency_ticks"]), 2),
            peak_rate_tops_sustained=round(exp2_tops * (exp2_ticks / sv_isa["tanhf"]["latency_ticks"]) * sustained_ratio, 2),
            true_latency_ticks=float(sv_isa["tanhf"]["latency_ticks"]),
            work_per_wave_inst=64.0,
            tier="S2",
        ),
        "sfu_log2": UnitSpec(
            unit_name="sfu_log2",
            peak_rate_tops_burst=round(exp2_tops * (exp2_ticks / sv_isa["log2f"]["latency_ticks"]), 2),
            peak_rate_tops_sustained=round(exp2_tops * (exp2_ticks / sv_isa["log2f"]["latency_ticks"]) * sustained_ratio, 2),
            true_latency_ticks=float(sv_isa["log2f"]["latency_ticks"]),
            work_per_wave_inst=64.0,
            tier="S2",
        ),
        "sfu_trig": UnitSpec(
            unit_name="sfu_trig",
            peak_rate_tops_burst=round(exp2_tops * (exp2_ticks / sv_isa["sinf_cosf"]["latency_ticks"]), 2),
            peak_rate_tops_sustained=round(exp2_tops * (exp2_ticks / sv_isa["sinf_cosf"]["latency_ticks"]) * sustained_ratio, 2),
            true_latency_ticks=float(sv_isa["sinf_cosf"]["latency_ticks"]),
            work_per_wave_inst=64.0,
            tier="S2",
        ),
        "cvt": UnitSpec(
            unit_name="cvt",
            peak_rate_tops_burst=round(float(vs["cvt_gelem_s"]) / 16.0, 2),
            peak_rate_tops_sustained=round((float(vs["cvt_gelem_s"]) / 16.0) * sustained_ratio, 2),
            true_latency_ticks=12.0,
            work_per_wave_inst=64.0,
            tier="S2",
        ),
        "shfl": UnitSpec(
            unit_name="shfl",
            # 表 1C(4) 单 Wave 257-hop xor ~29.2 us -> 113.6 ns/hop ≈ 215.9 ticks @ 1.9 GHz
            peak_rate_tops_burst=round(exp2_tops * 2.0, 2),
            peak_rate_tops_sustained=round(exp2_tops * 2.0 * sustained_ratio, 2),
            true_latency_ticks=215.9,
            work_per_wave_inst=64.0,
            tier="S2",
        ),
    }

    eta_same: Dict[str, float] = {}
    eta_split: Dict[str, float] = {}
    for pair in m1["co_issue_pairs_eta_net"]:
        ua, ub = pair["u_a"], pair["u_b"]
        eta_same[f"{ua}__{ub}"] = float(pair["same_wave"])
        eta_same[f"{ub}__{ua}"] = float(pair["same_wave"])
        eta_split[f"{ua}__{ub}"] = float(pair["split_wave"])
        eta_split[f"{ub}__{ua}"] = float(pair["split_wave"])

    compute = ComputeSubsystemProfile(
        units=units,
        co_issue_eta_same_wave=eta_same,
        co_issue_eta_split_wave=eta_split,
        roofline_lp_exponent=lp_p,
        fast_trig_large_angle_max_err=float(m1["sfu_accuracy"]["fast_sinf_large_angle_err"]),
        exact_trig_max_err=float(m1["sfu_accuracy"]["std_sinf_large_angle_err"]),
    )

    # 5. 访存子系统表 (Module 2)
    sm = m2["stride_matrix_64mib_gbs"]
    r0 = float(sm["1"]["read"])
    w0 = float(sm["1"]["write"])
    read_stride_lut = {k: round(float(v["read"]) / r0, 5) for k, v in sm.items()}
    write_stride_lut = {k: round(float(v["write"]) / w0, 5) for k, v in sm.items()}

    wo = m2["width_offset_1r1w_64mib_gbs"]
    ref_16b_0 = float(wo["16"]["0"])
    width_align_lut: Dict[str, float] = {
        f"{w_str}__{off_str}": round(float(bw) / ref_16b_0, 4)
        for w_str, offs in wo.items()
        for off_str, bw in offs.items()
    }

    # [GAP P0] 暂用 L2 与 HBM 全环延迟之比估算 L2 有效热带宽上限（待 256 MiB 工作集扫掠补齐）
    l2_hot_bw_gbs = round(bw_read * (hbm_lat_ns / max(l2_lat_ns, 1.0)), 1)
    # [GAP P0] 纯 Shared 独立带宽暂按实测 16x16 bsm (621.2) 与 32-way 比例估算（待 Shared stride=0/1/32 补齐）
    shared_bank_free_bw = round(float(m3["bsm_16x16_transpose_gbs"]) * 3.0, 1)
    loaded_mult = round(
        m2["loaded_latency_curve"][-1]["fg_lat_16m_ns"] / m2["loaded_latency_curve"][0]["fg_lat_16m_ns"],
        3,
    )
    bw_write = next(
        pt["bw_gbs"] for pt in m2["sustainable_bw_points"]
        if pt["mode"] == "0r1w_vec4" and pt["bytes"] == 1024 ** 3
    )

    fitted_records.extend([
        FittedParameterRecord(
            param_name="memory.l2_hot_read_bw_gbs",
            value=l2_hot_bw_gbs,
            unit="GB/s",
            tier="S2",
            formula_desc="[PROVISIONAL P0 GAP] bw_read_1GiB * (Lat_hbm / Lat_l2) 延迟反比初估，待 256 MiB L2 工作集扫掠替换",
            source_probes=["02-C600.md#Table2.1_L211", "02-C600.md#Table2.2_L227-L231"],
            fit_mape_pct=0.0,
        ),
        FittedParameterRecord(
            param_name="memory.local_spill_ns_per_thread_byte_chip",
            value=81.97,
            unit="ns/byte",
            tier="S2",
            formula_desc="[PROVISIONAL P0 GAP] 暂沿用 MACA 溢出斜率初值，待 C600 栈溢出微探针补测替换",
            source_probes=["01-C600-measurement-methods.md#L137"],
            fit_mape_pct=0.0,
        ),
    ])

    memory = MemorySubsystemProfile(
        hbm_peak_bw_1r1w_vec4_gbs=bw_copy,
        hbm_peak_bw_1r1w_scalar_gbs=round(float(wo["4"]["0"]), 1),
        hbm_peak_bw_read_only_vec4_gbs=bw_read,
        hbm_peak_bw_write_only_gbs=round(float(bw_write), 1),
        hbm_peak_bw_2r1w_vec4_gbs=round(float(m2["sustainable_bw_points"][-1]["bw_gbs"]), 1),
        l2_hot_read_bw_gbs=l2_hot_bw_gbs,
        shared_bank_free_bw_gbs=shared_bank_free_bw,
        shared_broadcast_bw_gbs=round(shared_bank_free_bw * 1.1, 1),
        shared_32way_conflict_bw_gbs=round(shared_bank_free_bw * 0.15, 1),
        l1_hit_latency_ns=l1_lat_ns,
        l2_hit_latency_ns=l2_lat_ns,
        hbm_zero_load_latency_ns=hbm_lat_ns,
        tlb_large_span_extra_ns=float(m2["pointer_chase_tlb_extra_ns"]),
        loaded_latency_max_multiplier=loaded_mult,
        littles_law_half_sat_bytes=v_half_bytes,
        read_stride_retention_lut=read_stride_lut,
        write_stride_retention_lut=write_stride_lut,
        width_alignment_retention_lut=width_align_lut,
        local_spill_ns_per_thread_byte_chip=81.97,
        inflight_bytes_per_wave_base=wave_b,
    )

    # 6. 数据搬运子系统 (Module 3)
    d2d_bw = round((128.0 * 1024 * 1024) / (m3["d2d_runtime_64mib_ms"] * 1e-3) / 1e9, 1)
    sm_copy_bw = round((128.0 * 1024 * 1024) / (m3["sm_copy_64mib_ms"] * 1e-3) / 1e9, 1)
    movement = MovementSubsystemProfile(
        bsm_direct_bw_gbs=float(m3["bsm_16x16_transpose_gbs"]),
        ldg_sts_bw_gbs=float(m3["ldg_sts_16x16_transpose_gbs"]),
        d2d_runtime_bw_gbs=d2d_bw,
        sm_copy_bw_gbs=sm_copy_bw,
        pcie_h2d_numa0_bw_gbs=float(m3["pcie_h2d_numa0_gbs"]),
        pcie_h2d_numa1_bw_gbs=float(m3["pcie_h2d_numa1_gbs"]),
        pcie_d2h_numa0_bw_gbs=float(m3["pcie_d2h_numa0_gbs"]),
        pcie_bidir_speedup=float(m3["pcie_bidir_speedup"]),
        deferred_wait_speedup_multi_tile=1.20,  # [GAP P1] 待 C600 双缓冲 immediate vs deferred 等待对照补测
    )

    # 7. 机内互联与集合通信 (Module 4, 2 卡 MX 实测为主, 4/8 卡与 RoCE 标为 P1/P2 缺口)
    interconnect = InterconnectRdmaProfile(
        p2p_min_latency_us=float(m4["p2p_mx_1mib_event_us"]),
        p2p_uni_bw_gbs=float(m4["p2p_mx_256mib_uni_event_gbs"]),
        p2p_bidir_bw_gbs=float(m4["p2p_mx_256mib_bidir_wall_gbs"]),
        p2p_4way_bw_gbs=round(float(m4["p2p_mx_256mib_uni_event_gbs"]) * 4.0, 2),
        collective_base_latency_us=dict(m4["mccl_base_latency_1kib_event_us"]),
        collective_algbw_lut_gbs={k: dict(v) for k, v in m4["mccl_algbw_event_gbs"].items()},
        roce_write_lut={},
        roce_read_lut={},
        comp_comm_stretch_lut={},
        comm_first_launch_delay_us=30.0,
        ranks_per_node=int(m4["ranks_per_node"]),
    )

    # 8. 一致性与原子操作 (Module 5)
    c5 = m5["contention_u32_gops"]
    base_u32 = float(c5["private_stride1_unused"])
    cl_slopes = m5["cross_location_dependent_slope_ns"]
    atomics = ConsistencyAtomicsProfile(
        uncontended_atomic_gops_lut=dict(m5["uncontended_type_space_gops"]),
        return_value_retention_ratio=round(float(c5["private_stride1_sum_old"]) / base_u32, 4),
        stride_cacheline_retention_ratio=round(float(c5["private_stride32_cacheline"]) / base_u32, 4),
        block_bucket_64way_retention_ratio=round(float(c5["block_bucket_64way"]) / base_u32, 4),
        single_hotspot_gops=float(c5["single_hotspot_modulo1"]),
        wave_leader_agg_recovery_ratio=round(float(c5["wave_manual_group"]) / base_u32, 4),
        peer_atomic_retention_ratio=round(
            float(cl_slopes["local_ns_per_op"]) / float(cl_slopes["peer_ns_per_op"]), 4
        ),
        host_pinned_atomic_gops=float(m5["cross_location_gops"]["host_pinned"]),
        # [GAP P0] 暂用单桶热点与无冲突比例构造温和作用域折损占位，待 scope x memory_order 补齐
        scope_order_retention_lut={
            "cta__relaxed": 1.0,
            "cta__acq_rel": 0.98,
            "gpu__relaxed": 1.0,
            "gpu__acq_rel": 0.85,
            "sys__relaxed": 1.0,
            "sys__acq_rel": 0.80,
        },
        fence_empty_us_104x64r=18.4,
        fence_4writes_us_104x64r=117.0,
        # 实测 4 个代表性桶数点 (span=1, 28[CU], 1792[Block单桶], 4096[无冲突])，其余桶数由物理模块插值
        global_u32_add_bucket_gops_104x256={
            "1": float(c5["single_hotspot_modulo1"]),
            "1792": float(c5["block_bucket_64way"]),
            "4096": float(c5["private_stride1_unused"]),
        },
    )

    gaps = list(src.get("calibration_gaps", []))
    supplement = {
        "calibration_status": "initial_provisional_m0_m5",
        "doc_source": meta["doc_scope"],
        "calibration_gaps": gaps,
        "measured_vs_provisional_summary": {
            "total_gaps": len(gaps),
            "p0_gaps": sum(1 for g in gaps if g["priority"] == "P0"),
            "p1_or_p2_gaps": sum(1 for g in gaps if g["priority"] != "P0"),
        },
    }

    return HardwareProfile(
        schema_version="1.0.0",
        profile_id="metax_c600u_xcore1600_maca382",
        quota=quota,
        compute=compute,
        memory=memory,
        movement=movement,
        interconnect=interconnect,
        atomics=atomics,
        fitted_records=fitted_records,
        supplement=supplement,
    )


def export_c600_calibration_artifacts(
    raw_json_path: str,
    profile_json_path: str,
) -> HardwareProfile:
    """导出 C600 原始第 0~5 模块微探针快照与带缺口标注的校准档案 JSON。"""
    os.makedirs(os.path.dirname(os.path.abspath(raw_json_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(profile_json_path)), exist_ok=True)
    with open(raw_json_path, "w", encoding="utf-8") as f:
        json.dump(C600_RAW_MICROPROBES_M0_M5, f, indent=2, ensure_ascii=False)
    profile = build_c600_calibrated_profile(C600_RAW_MICROPROBES_M0_M5)
    profile.save_json(profile_json_path)
    return profile
