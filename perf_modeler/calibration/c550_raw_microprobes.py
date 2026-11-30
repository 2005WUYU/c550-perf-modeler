"""沐曦 C550 (xcore1002) 底层微探针原始实测数据库（严格限定第 0~5 模块）。

防泄漏声明：
本文件仅转录 docs/02_沐曦C550硬件实测与逆向数据报告.md 第 0~5 模块（第 1~625 行）的微探针测量值，
第 6 模块（第 629~878 行）的算子实测数据严格隔离在 validation/module6_blind_validator.py 中作为盲测集，
绝不进入任何硬件校准或参数拟合流程。
"""

from typing import Any, Dict


C550_RAW_MICROPROBES_M0_M5: Dict[str, Any] = {
    "meta": {
        "device_name": "MetaX C550",
        "arch_code": "xcore1002",
        "driver_and_toolchain": "Driver 3.8.1 / MACA 3.7.0.38 / mxcc 1.0.0 (d9102a1572)",
        "doc_scope": "02_沐曦C550硬件实测与逆向数据报告.md#L1-L625 (Modules 0..5 ONLY)",
    },
    # ==================== 模块 0: 物理配额与基础时钟/启动开销 (L9-L22) ====================
    "module0_quota": {
        "cu_count": 104,
        "wave_size": 64,
        "max_threads_per_cu": 2048,
        "max_waves_per_cu": 32,
        "max_blocks_per_cu": 16,
        "max_threads_per_block": 1024,
        "registers_per_cu": 131072,
        "max_registers_per_thread": 256,
        "register_alloc_granularity": 4,
        "shared_mem_per_cu_bytes": 65536,
        "max_shared_mem_per_block_bytes": 65536,
        "shared_alloc_granularity_bytes": 512,
        "shared_gt_32k_locks_1blk": True,
        "l1_cache_per_cu_bytes": 32768,
        "l2_cache_total_bytes": 8 * 1024 * 1024,
        "cache_line_bytes": 128,
        "hbm_touchable_bytes": int(62.94 * (1024 ** 3)),
        "active_clock_mhz_burst": 1371.0,
        "active_clock_mhz_sustained_range": [1125.0, 1285.0],
        "launch_host_direct_us": 3.49,
        "launch_device_direct_us": 3.61,
        "launch_device_graph_us": 2.16,
    },
    # ==================== 模块 1: 计算子系统微探针 (L41-L217) ====================
    "module1_compute": {
        "matrix_core_peaks_tflops": {
            "fp16_burst": 274.52,
            "fp16_sustained_60s": 236.84,
            "bf16_burst": 264.73,
            "fp32_burst": 35.58,
            "fp64_burst": 4.75,
            "fp8_supported": False,
        },
        "vector_and_sfu_peaks": {
            "vfma_f32_tflops": 17.96,
            "vfma_f16x2_tflops": 8.90,
            "sfu_exp2_tops": 2.23,
            "cvt_normal_gelem_s": 70.9,
            "cvt_boundary_gelem_s": 50.6,
        },
        "native_mma_isa": {
            # (M, N, K, regs_per_thread, true_latency_ticks) - L169-L174
            "mma_i8":   {"mnk": [16, 16, 16], "regs": 10, "latency_ticks": 14.0},
            "mma_f16":  {"mnk": [16, 16, 16], "regs": 10, "latency_ticks": 20.0},
            "mma_bf16": {"mnk": [16, 16, 16], "regs": 10, "latency_ticks": 20.0},
            "mma_tf32": {"mnk": [16, 16, 8],  "regs": 10, "latency_ticks": 20.0},
            "mma_f32":  {"mnk": [16, 16, 4],  "regs": 10, "latency_ticks": 32.0},
            "mma_f64":  {"mnk": [16, 16, 4],  "regs": 14, "latency_ticks": 281.0},
        },
        "scalar_vector_sfu_isa": {
            # L180-L198: true_latency_ticks (S0) & reg_chain_gops
            "fma_f32":   {"latency_ticks": 7.51,  "reg_chain_gops": 3354.2},
            "mul_f32":   {"latency_ticks": 7.50,  "reg_chain_gops": 710.0},
            "add_f32":   {"latency_ticks": 8.00,  "reg_chain_gops": 682.7},
            "min_f32":   {"latency_ticks": 12.00, "reg_chain_gops": 674.0},
            "add_u32":   {"latency_ticks": 8.00,  "reg_chain_gops": 700.6},
            "mad_u32":   {"latency_ticks": 11.50, "reg_chain_gops": 3064.6},
            "bit_u32":   {"latency_ticks": 7.50,  "reg_chain_gops": 700.6},
            "add_u64":   {"latency_ticks": 11.50, "reg_chain_gops": 633.9},
            "fma_fp16x2": {"latency_ticks": 23.0, "reg_chain_gflops": 2219.0},
            "fma_bf16x2": {"latency_ticks": 49.0, "reg_chain_gflops": 1500.0},
            "fma_f64":   {"latency_ticks": 43.50, "reg_chain_gops": 443.7},
            "exp2f":     {"latency_ticks": 55.00, "reg_chain_gops": 412.8},
            "rsqrtf":    {"latency_ticks": 55.00, "reg_chain_gops": 422.6},
            "rcp_f32":   {"latency_ticks": 63.00, "reg_chain_gops": 355.0},
            "tanhf":     {"latency_ticks": 92.51, "reg_chain_gops": 273.1},
            "log2f":     {"latency_ticks": 109.0, "reg_chain_gops": 243.1},
            "sqrtf":     {"latency_ticks": 120.0, "reg_chain_gops": 281.7},
            "sinf_cosf": {"latency_ticks": 241.6, "reg_chain_gops": 353.8},
        },
        "sfu_accuracy": {
            "fast_sinf_large_angle_err": 0.0746,
            "std_sinf_large_angle_err": 5.96e-8,
        },
        # 明细 1A(1) L89-L108: 128 MiB (64M R + 64M W = 134,217,728 B), Grid 16384x256
        "roofline_128mib_1r1w_fp32": [
            {"rounds": 0,    "ai_flop_per_b": 0.00,   "median_ms": 0.1044},
            {"rounds": 1,    "ai_flop_per_b": 0.25,   "median_ms": 0.1039},
            {"rounds": 4,    "ai_flop_per_b": 1.00,   "median_ms": 0.1039},
            {"rounds": 16,   "ai_flop_per_b": 4.00,   "median_ms": 0.1044},
            {"rounds": 32,   "ai_flop_per_b": 8.00,   "median_ms": 0.1068},
            {"rounds": 36,   "ai_flop_per_b": 9.00,   "median_ms": 0.1065},
            {"rounds": 40,   "ai_flop_per_b": 10.00,  "median_ms": 0.1070},
            {"rounds": 44,   "ai_flop_per_b": 11.00,  "median_ms": 0.1073},
            {"rounds": 48,   "ai_flop_per_b": 12.00,  "median_ms": 0.1126},
            {"rounds": 52,   "ai_flop_per_b": 13.00,  "median_ms": 0.1193},
            {"rounds": 56,   "ai_flop_per_b": 14.00,  "median_ms": 0.1265},
            {"rounds": 60,   "ai_flop_per_b": 15.00,  "median_ms": 0.1339},
            {"rounds": 64,   "ai_flop_per_b": 16.00,  "median_ms": 0.1413},
            {"rounds": 128,  "ai_flop_per_b": 32.00,  "median_ms": 0.2601},
            {"rounds": 256,  "ai_flop_per_b": 64.00,  "median_ms": 0.4984},
            {"rounds": 512,  "ai_flop_per_b": 128.00, "median_ms": 0.9733},
            {"rounds": 1024, "ai_flop_per_b": 256.00, "median_ms": 1.9244},
            {"rounds": 2048, "ai_flop_per_b": 512.00, "median_ms": 3.8257},
        ],
        # 表 1.2 L62-L64 多规模 K=0 纯搬运对照点
        "roofline_multisize_k0": [
            {"bytes": 256 * 1024,        "grid": 32,    "threads": 256, "bw_gbs": 19.7},
            {"bytes": 4 * 1024 * 1024,   "grid": 512,   "threads": 256, "bw_gbs": 234.1},
            {"bytes": 128 * 1024 * 1024, "grid": 16384, "threads": 256, "bw_gbs": 1291.3},
        ],
        # 明细 1B(1) L128-L148: 19 组异构管线净重叠率 eta_net (same_wave, split_wave)
        "co_issue_pairs_eta_net": [
            {"u_a": "mma",  "u_b": "vfma_f32",    "same_wave": 1.000, "split_wave": 0.920},
            {"u_a": "mma",  "u_b": "cvt",         "same_wave": 0.937, "split_wave": 0.550},
            {"u_a": "mma",  "u_b": "sfu",         "same_wave": 0.239, "split_wave": 0.705},
            {"u_a": "mma",  "u_b": "global_load", "same_wave": 0.911, "split_wave": 0.250},
            {"u_a": "mma",  "u_b": "shared_load", "same_wave": 0.776, "split_wave": 0.115},
            {"u_a": "vfma_f32", "u_b": "ialu_u32",    "same_wave": 0.231, "split_wave": 0.348},
            {"u_a": "vfma_f32", "u_b": "imad_u32",    "same_wave": 0.000, "split_wave": 0.083},
            {"u_a": "vfma_f32", "u_b": "sfu",         "same_wave": 0.118, "split_wave": 0.145},
            {"u_a": "vfma_f32", "u_b": "global_load", "same_wave": 0.923, "split_wave": 0.391},
            {"u_a": "vfma_f32", "u_b": "shared_load", "same_wave": 0.143, "split_wave": -1.000},
            {"u_a": "sfu",  "u_b": "global_load", "same_wave": 0.672, "split_wave": 0.762},
            {"u_a": "sfu",  "u_b": "shared_load", "same_wave": -0.083, "split_wave": 0.773},
            {"u_a": "imad_u32", "u_b": "global_load", "same_wave": 0.400, "split_wave": -0.150},
            {"u_a": "imad_u32", "u_b": "shared_load", "same_wave": -0.708, "split_wave": -0.275},
            {"u_a": "cvt",  "u_b": "global_load", "same_wave": 0.333, "split_wave": -0.179},
            {"u_a": "cvt",  "u_b": "shared_load", "same_wave": -0.680, "split_wave": -0.436},
        ],
    },
    # ==================== 模块 2: 访存与多级存储微探针 (L223-L370) ====================
    "module2_memory": {
        "sustainable_bw_points": [
            {"bytes": 2 * (1024 ** 3),   "mode": "1r1w_vec4",   "median_ms": 1.4445, "bw_gbs": 1486.7},
            {"bytes": 2 * (1024 ** 3),   "mode": "1r1w_scalar", "median_ms": 2.6655, "bw_gbs": 805.7},
            {"bytes": 512 * (1024 ** 2), "mode": "1r1w_vec4",   "median_ms": 0.3760, "bw_gbs": 1426.1},
            {"bytes": 64 * (1024 ** 2),  "mode": "1r0w_vec4",   "median_ms": 0.0696, "bw_gbs": 964.7},
            {"bytes": 192 * (1024 ** 2), "mode": "2r1w_vec4",   "median_ms": 0.1549, "bw_gbs": 1299.9},
        ],
        "rw_mix_64mib_scalar_gbs": {
            "read": 550.72,
            "write": 796.79,
            "1r1w": 913.39,
            "2r1w": 1159.93,
            "1r2w": 1197.00,
        },
        # 明细 2A(1) L290-L307: 18 档单线程指针追逐延迟
        "pointer_chase_rolling_ns": [
            {"bytes": 4 * 1024,         "ns": 43.00},
            {"bytes": 8 * 1024,         "ns": 43.97},
            {"bytes": 16 * 1024,        "ns": 45.75},
            {"bytes": 32 * 1024,        "ns": 49.53},
            {"bytes": 64 * 1024,        "ns": 126.63},
            {"bytes": 128 * 1024,       "ns": 135.69},
            {"bytes": 256 * 1024,       "ns": 159.75},
            {"bytes": 512 * 1024,       "ns": 195.38},
            {"bytes": 1024 * 1024,      "ns": 281.41},
            {"bytes": 2 * 1024 * 1024,  "ns": 275.03},
            {"bytes": 4 * 1024 * 1024,  "ns": 278.19},
            {"bytes": 8 * 1024 * 1024,  "ns": 280.22},
            {"bytes": 16 * 1024 * 1024, "ns": 276.81},
            {"bytes": 32 * 1024 * 1024, "ns": 281.34},
            {"bytes": 64 * 1024 * 1024, "ns": 276.53},
            {"bytes": 128 * 1024 * 1024, "ns": 318.41},
            {"bytes": 256 * 1024 * 1024, "ns": 326.84},
            {"bytes": 512 * 1024 * 1024, "ns": 341.53},
        ],
        # L245 补充全卡 416 Blocks 固定读 256 MiB 数据吞吐随活跃窗口变化
        "l2_reuse_256mib_read_sweep": [
            {"working_set_mib": 8.0,   "us": 185.5},
            {"working_set_mib": 16.0,  "us": 320.1},
            {"working_set_mib": 64.0,  "us": 429.0},
        ],
        # 表 2.2(2) L250-L257: 带载排队延迟与并发块数带宽曲线
        "loaded_latency_curve": [
            {"bg_blocks": 0,   "bg_bw_gbs": 0.0,    "fg_lat_ns": 263.81},
            {"bg_blocks": 1,   "bg_bw_gbs": 5.7,    "fg_lat_ns": 277.88},
            {"bg_blocks": 8,   "bg_bw_gbs": 44.8,   "fg_lat_ns": 287.75},
            {"bg_blocks": 26,  "bg_bw_gbs": 135.7,  "fg_lat_ns": 301.06},
            {"bg_blocks": 104, "bg_bw_gbs": 452.2,  "fg_lat_ns": 343.56},
            {"bg_blocks": 208, "bg_bw_gbs": 717.5,  "fg_lat_ns": 366.94},
            {"bg_blocks": 416, "bg_bw_gbs": 1111.8, "fg_lat_ns": 416.63},
        ],
        # 明细 2B(1) L327-L334: 步长与置换退化表 (GB/s)
        "stride_matrix_64mib_gbs": {
            "1":           {"read": 550.72, "write": 796.79, "1r1w": 913.39},
            "4":           {"read": 362.58, "write": 8.03,   "1r1w": 15.21},
            "16":          {"read": 103.94, "write": 2.07,   "1r1w": 3.83},
            "64":          {"read": 57.95,  "write": 2.01,   "1r1w": 3.61},
            "permutation": {"read": 24.03,  "write": 1.89,   "1r1w": 3.47},
        },
        # 明细 2B(2) L342-L346: 宽度 x 地址偏移带宽表 (GB/s)
        "width_offset_1r1w_64mib_gbs": {
            "1":  {"0": 408.3,  "4": 429.4, "16": 425.9,  "32": 429.0,  "64": 429.7},
            "2":  {"0": 701.9,  "4": 662.0, "16": 664.5,  "32": 673.9,  "64": 698.1},
            "4":  {"0": 1057.0, "4": 754.4, "16": 737.4,  "32": 738.4,  "64": 1048.6},
            "8":  {"0": 1260.3, "16": 903.9, "32": 903.9, "64": 1257.3},
            "16": {"0": 1269.5, "16": 1014.1, "32": 1012.2, "64": 1266.2},
        },
        # 明细 2C(2) L366-L368: Shared Bank 冲突与寄存器局部内存溢出
        "shared_bw_gbs": {
            "broadcast_stride0": 4207.2,
            "bank_free_stride1_or_33": 3859.4,
            "conflict_32way_stride32": 553.9,
        },
        "register_spill_probe_8192threads": [
            {"chains": 96,  "regs": 115, "local_bytes": 0,    "us": 39.17,  "status": "ok"},
            {"chains": 128, "regs": 256, "local_bytes": 1740, "us": 193.02, "status": "ok"},
            {"chains": 192, "regs": 256, "local_bytes": 3280, "us": 302.08, "status": "ok"},
            {"chains": 256, "regs": 256, "local_bytes": 4828, "us": None,   "status": "mcErrorMemoryValueTooLarge"},
        ],
    },
    # ==================== 模块 3: 数据搬运与异步流水微探针 (L374-L436) ====================
    "module3_movement": {
        "pcie_h2d_numa0_gbs": 50.67,
        "pcie_h2d_numa1_gbs": 46.61,
        "pcie_d2h_numa0_gbs": 56.68,
        "pcie_bidir_speedup": 1.53,
        "d2d_runtime_64mib_ms": 0.1275,
        "sm_copy_64mib_ms": 0.1044,
        "bsm_src_xor_gbs": 753.3,
        "ldg_sts_gbs": 744.7,
        "bsm_dst_xor_corrupts": True,
        "double_buffer_wait_grid104_32k_us": {"immediate": 52.61, "deferred": 42.46},
        "unsupported_hw": {"multicast": False, "cluster_dsmem": False, "tma": False},
    },
    # ==================== 模块 4: 片间互联与跨机 RDMA 微探针 (L441-L545) ====================
    "module4_interconnect": {
        "p2p_min_uninstrumented_us": 16.85,
        "p2p_64mib_uni_gbs": 53.36,
        "p2p_64mib_bidir_gbs": 104.76,
        "p2p_64mib_4way_gbs": 207.14,
        "mccl_base_latency_1kib_us": {
            "allreduce_2gpu": 20.86,
            "allreduce_4gpu": 36.86,
        },
        "mccl_algbw_gbs": {
            "allreduce_2gpu":     {"262144": 7.85, "4194304": 29.65, "16777216": 42.13, "67108864": 46.12},
            "allreduce_4gpu":     {"262144": 5.45, "4194304": 38.69, "16777216": 63.14, "67108864": 77.33},
            "allgather_2gpu":     {"16777216": 80.51,  "67108864": 90.16},
            "allgather_4gpu":     {"16777216": 142.24, "67108864": 181.84},
            "reducescatter_2gpu": {"16777216": 77.37,  "67108864": 90.98},
            "reducescatter_4gpu": {"16777216": 136.60, "67108864": 178.92},
            "alltoall_2gpu":      {"16777216": 81.16,  "67108864": 88.34},
            "alltoall_4gpu":      {"16777216": 149.54, "67108864": 167.09},
        },
        "gemm_ar_overlap_stretch": {
            "4194304":  {"gamma_comp": 1.056, "gamma_comm": 1.762},
            "67108864": {"gamma_comp": 3.165, "gamma_comm": 1.047},
        },
        "comm_first_gemm_delay_us": 75.0,  # 111.10 - 36.10 us (L510-L513)
        "roce_write": {
            "8":       [11.05, 0.001],
            "64":      [11.02, 0.006],
            "512":     [11.10, 0.046],
            "4096":    [11.25, 0.364],
            "65536":   [13.82, 4.741],
            "1048576": [56.40, 18.592],
            "8388608": [377.43, 22.226],
        },
        "roce_read": {
            "8":       [12.40, 0.001],
            "64":      [12.47, 0.005],
            "512":     [12.59, 0.041],
            "4096":    [12.74, 0.321],
            "65536":   [15.71, 4.171],
            "1048576": [63.77, 16.443],
            "8388608": [409.72, 20.474],
        },
        "rdma_persistent_poll_requires_finegrained": True,
    },
    # ==================== 模块 5: 一致性栅栏与原子操作微探针 (L549-L625) ====================
    "module5_atomics": {
        "contention_u32_gops": {
            "private_stride1_unused": 17.16,
            "private_stride1_sum_old": 11.02,
            "private_stride32_cacheline": 10.95,
            "block_bucket_64way": 8.79,
            "single_hotspot_modulo1": 1.29,
            "wave_manual_group": 15.85,
        },
        "uncontended_type_space_gops": {
            "add__u32__global": 17.70, "add__u32__shared": 17.70,
            "add__i32__global": 18.09, "add__i32__shared": 18.09,
            "add__u64__global": 17.33, "add__u64__shared": 18.09,
            "add__fp32__global": 18.09, "add__fp32__shared": 18.09,
            "add__fp64__global": 17.33, "add__fp64__shared": 17.70,
            "add__fp16__global": 2.36,  "add__fp16__shared": 1.93,
            "add__bf16__global": 1.73,  "add__bf16__shared": 2.04,
            "min__u32__global": 17.70, "min__u32__shared": 17.70,
            "max__u32__global": 18.09, "max__u32__shared": 18.09,
            "cas__u32__global": 6.93,  "cas__u32__shared": 12.06,
            "cas__u64__global": 6.66,  "cas__u64__shared": 11.40,
        },
        "cross_location_gops": {
            "local_private": 8.490,
            "peer_private": 8.078,
            "host_pinned": 0.012,
        },
        "scope_order_gops": {
            "cta__relaxed": 16.64,  "cta__acq_rel": 16.98,  "cta__seq_cst": 16.48,
            "gpu__relaxed": 17.16,  "gpu__acquire": 9.09,   "gpu__release": 11.89,
            "gpu__acq_rel": 10.67,  "gpu__seq_cst": 10.88,
            "sys__relaxed": 17.16,  "sys__acquire": 11.24,  "sys__release": 11.72,
            "sys__acq_rel": 10.67,  "sys__seq_cst": 10.74,
        },
        "fence_104x64r_us": {
            "empty_pipeline": 18.4,
            "after_4_global_writes": 117.0,
        },
        "cas_b128_supported": False,
    },
}
