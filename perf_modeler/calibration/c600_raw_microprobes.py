"""沐曦 C600-U (xcore1600) 底层微探针原始实测数据库与缺口清单（严格限定第 0~5 模块）。

防泄漏声明：
1. 本文件仅转录 docs/02-C600.md 第 0~5 模块（第 1~567 行）的底层硬件微探针测量值，
   第 6 模块（第 570~673 行）的算子实测数据严格隔离在 validation/c600_module6_blind_validator.py 中作为盲测集，
   绝不进入任何硬件校准或参数拟合流程。
2. 对照 docs/01-C600-measurement-methods.md 第 3.2 节列出的 P0/P1/P2 缺口，所有尚未在实机补测的字段均在
   ``calibration_gaps`` 中显式登记，并标注临时推导依据与后续真机补测目标，便于逐项替换收敛。
"""

from typing import Any, Dict


C600_RAW_MICROPROBES_M0_M5: Dict[str, Any] = {
    "meta": {
        "device_name": "MetaX C600-U",
        "arch_code": "xcore1600",
        "driver_and_toolchain": "Driver 3.9.13 / MACA 3.8.2.16 / VBIOS 1.2.0.33 / mxcc (MACA clang 18.0.0)",
        "doc_scope": "02-C600.md#L1-L567 (Modules 0..5 ONLY)",
        "topology_note": "32 逻辑卡节点（4×8 卡组）；单卡主测卡 12 (PCI 0000:74:00.0)，双卡 MX 主测 12<->13",
    },
    # ==================== 模块 0: 物理配额与基础时钟/启动开销 (02-C600.md#L9-L25) ====================
    "module0_quota": {
        "cu_count": 28,
        "wave_size": 64,
        "max_threads_per_cu": 2048,
        "max_waves_per_cu": 32,
        "max_blocks_per_cu": 16,
        "max_threads_per_block": 1024,
        "registers_per_cu": 131072,
        "max_registers_per_thread": 256,
        "register_alloc_granularity": 4,       # [GAP P0] 暂沿用 MACA 4 寄存器步进，待真机步进阶梯确认
        "max_local_spill_bytes_per_thread": 4096,  # [GAP P0] 暂沿用 C550 溢出编译/启动红线，待 C600 溢出探针确认
        "shared_mem_per_cu_bytes": 131072,     # 128 KiB (L19)
        "max_shared_mem_per_block_bytes": 131072,
        "shared_alloc_granularity_bytes": 512, # [GAP P0] 暂沿用 512B 分配粒度，待 128 KiB Shared 驻留断崖探针确认
        "shared_gt_half_locks_1blk": True,     # [GAP P0] >64 KiB 锁死 1 Blk/CU，待 128 KiB 驻留探针确认
        "l1_cache_per_cu_bytes": 32768,        # L226: 32 KiB 命中 50-56 ns, 128 KiB 跃升至 122-124 ns
        "l2_cache_total_bytes": 2 * 1024 * 1024,  # 2 MiB (L20)
        "cache_line_bytes": 128,
        "hbm_capacity_bytes": 77191970816,     # 71.89 GiB totalGlobalMem (L21)
        "hbm_touchable_bytes": 75161927680,    # 70.00 GiB mcMalloc 步进全页实测上限 (L21)
        "active_clock_mhz_burst": 1900.0,      # mx-smi 实测 200 ms 预热稳态 1900 MHz，idle 524 MHz (L23)
        "active_clock_mhz_sustained": 1900.0,  # [GAP P1] 单卡 3s 稳态维持 1900 MHz；双卡同板 520 W 封顶降频曲线待补测
        "board_power_cap_w": 520.0,            # 双逻辑卡共用板级功耗上限 520 W (L17)
        "launch_host_direct_us": 2.45,         # 空核 Host 直接提交中位数 (L24)
        "launch_device_direct_us": 3.96,       # 连续提交设备侧间隔 (L24; 批量均摊 2.80 us)
        "launch_device_graph_us": 0.0076,      # 1000 节点 Graph 重放摊销值 (L24)
    },
    # ==================== 模块 1: 计算子系统微探针 (02-C600.md#L43-L201) ====================
    "module1_compute": {
        "matrix_core_peaks_tflops": {
            "fp16_burst": 199.56,              # mcBLAS 8192^3 200ms 预热 + 3s 稳态 Event (L49)
            "fp16_sustained_3s": 199.56,
            "fp32_burst": 2.51,                # mcBLAS 4096^3 (L52)
            "fp64_burst": 1.80,                # mcBLAS 4096^3 (L52)
            "fp8_supported": False,            # 160+ 组合全部返回不支持 (L54)
            "int8_builtin_verified": False,    # [GAP P1] 旧 __builtin_mxc_mma_16x16x16i8 在 xcore1600 报错不可用
        },
        "vector_and_sfu_peaks": {
            "vfma_f32_tflops": 6.76,           # 128 MiB 1R1W rounds=2048 渐近上限 (L56)
            "vfma_f16x2_tflops": 12.98,        # 2R1W K=256 原生 SIMD2 打包双倍吞吐 (L55)
            "sfu_exp2_tops": 0.84,             # 2R1W K=256 流式实测上限 (L57)
            "cvt_gelem_s": 47.8,               # 4M 元素实测 46.8..48.9 G元素/s (L197)
        },
        "native_mma_isa": {
            # xcore1600 原生 16x16xK 单 Wave 依赖周期 (L155-L160)
            "mma_f16":  {"mnk": [16, 16, 16], "regs": 10, "latency_ticks": 14.0},
            "mma_bf16": {"mnk": [16, 16, 16], "regs": 10, "latency_ticks": 14.0},
            "mma_tf32": {"mnk": [16, 16, 8],  "regs": 10, "latency_ticks": 14.0},
            "mma_f64":  {"mnk": [16, 16, 4],  "regs": 14, "latency_ticks": 281.04},
        },
        "scalar_vector_sfu_isa": {
            # 明细 1C(2) L166-L182
            "fma_f32":    {"latency_ticks": 7.51,   "reg_chain_gops": 984.45},
            "mul_f32":    {"latency_ticks": 7.50,   "reg_chain_gops": 139.18},
            "add_f32":    {"latency_ticks": 8.00,   "reg_chain_gops": 137.85},
            "min_f32":    {"latency_ticks": 12.00,  "reg_chain_gops": 131.52},
            "add_u32":    {"latency_ticks": 8.00,   "reg_chain_gops": 136.53},
            "mad_u32":    {"latency_ticks": 11.50,  "reg_chain_gops": 940.07},
            "bit_u32":    {"latency_ticks": 7.50,   "reg_chain_gops": 139.18},
            "add_u64":    {"latency_ticks": 11.50,  "reg_chain_gops": 130.33},
            "fma_fp16x2": {"latency_ticks": 11.00,  "reg_chain_gflops": 508.9},
            "fma_bf16x2": {"latency_ticks": 49.00,  "reg_chain_gflops": 375.1},
            "fma_f64":    {"latency_ticks": 43.50,  "reg_chain_gops": 105.41},
            "exp2f":      {"latency_ticks": 55.00,  "reg_chain_gops": 100.25},
            "rsqrtf":     {"latency_ticks": 55.00,  "reg_chain_gops": 99.56},
            "rcp_f32":    {"latency_ticks": 63.00,  "reg_chain_gops": 88.49},
            "tanhf":      {"latency_ticks": 92.50,  "reg_chain_gops": 73.52},
            "log2f":      {"latency_ticks": 109.04, "reg_chain_gops": 67.62},
            "sqrtf":      {"latency_ticks": 120.00, "reg_chain_gops": 74.67},
            "sinf_cosf":  {"latency_ticks": 241.81, "reg_chain_gops": 124.80},
        },
        "sfu_accuracy": {
            "fast_sinf_large_angle_err": 0.0746,  # L190: __cosf 0.0746 / __sinf 0.0738
            "std_sinf_large_angle_err": 5.96e-8,  # L189
        },
        # 明细 1A(1) L89-L108: 128 MiB (64M R + 64M W = 134,217,728 B), Grid 16384x256
        "roofline_128mib_1r1w_fp32": [
            {"rounds": 0,    "ai_flop_per_b": 0.00,   "median_ms": 0.1165},
            {"rounds": 1,    "ai_flop_per_b": 0.25,   "median_ms": 0.1167},
            {"rounds": 4,    "ai_flop_per_b": 1.00,   "median_ms": 0.1260},
            {"rounds": 5,    "ai_flop_per_b": 1.25,   "median_ms": 0.1275},
            {"rounds": 7,    "ai_flop_per_b": 1.75,   "median_ms": 0.1311},
            {"rounds": 8,    "ai_flop_per_b": 2.00,   "median_ms": 0.1336},
            {"rounds": 10,   "ai_flop_per_b": 2.50,   "median_ms": 0.1377},
            {"rounds": 11,   "ai_flop_per_b": 2.75,   "median_ms": 0.1403},
            {"rounds": 13,   "ai_flop_per_b": 3.25,   "median_ms": 0.1446},
            {"rounds": 14,   "ai_flop_per_b": 3.50,   "median_ms": 0.1475},
            {"rounds": 16,   "ai_flop_per_b": 4.00,   "median_ms": 0.1500},
            {"rounds": 32,   "ai_flop_per_b": 8.00,   "median_ms": 0.1992},
            {"rounds": 64,   "ai_flop_per_b": 16.00,  "median_ms": 0.3528},
            {"rounds": 128,  "ai_flop_per_b": 32.00,  "median_ms": 0.6684},
            {"rounds": 256,  "ai_flop_per_b": 64.00,  "median_ms": 1.3010},
            {"rounds": 512,  "ai_flop_per_b": 128.00, "median_ms": 2.5661},
            {"rounds": 1024, "ai_flop_per_b": 256.00, "median_ms": 5.1008},
            {"rounds": 2048, "ai_flop_per_b": 512.00, "median_ms": 10.1632},
        ],
        # 表 1.2 多规模 K=0 对照 (S2) 与表 2.1 200ms 预热大中工作集拷贝 (S0)
        "roofline_multisize_k0": [
            {"bytes": 256 * 1024,        "grid": 32,    "threads": 256, "bw_gbs": 8.0,   "tier": "S2"},
            {"bytes": 4 * 1024 * 1024,   "grid": 512,   "threads": 256, "bw_gbs": 148.9, "tier": "S2"},
            {"bytes": 128 * 1024 * 1024, "grid": 16384, "threads": 256, "bw_gbs": 1152.3,"tier": "S2"},
        ],
        # 明细 1B L126-L146: 异构管线净共发射重叠率 eta_net (same_wave, split_wave)
        "co_issue_pairs_eta_net": [
            {"u_a": "mma",      "u_b": "global_load", "same_wave": 1.053,  "split_wave": -0.148},
            {"u_a": "mma",      "u_b": "cvt",         "same_wave": 0.737,  "split_wave": 0.000},
            {"u_a": "mma",      "u_b": "vfma_f32",    "same_wave": 0.714,  "split_wave": 0.000},
            {"u_a": "mma",      "u_b": "shared_load", "same_wave": 0.625,  "split_wave": -0.241},
            {"u_a": "mma",      "u_b": "sfu",         "same_wave": 0.588,  "split_wave": 0.536},
            {"u_a": "vfma_f32", "u_b": "ialu_u32",    "same_wave": 0.094,  "split_wave": 0.444},
            {"u_a": "vfma_f32", "u_b": "imad_u32",    "same_wave": -0.062, "split_wave": 0.143},
            {"u_a": "vfma_f32", "u_b": "sfu",         "same_wave": 0.200,  "split_wave": 0.350},
            {"u_a": "vfma_f32", "u_b": "global_load", "same_wave": 0.500,  "split_wave": 0.444},
            {"u_a": "vfma_f32", "u_b": "shared_load", "same_wave": 0.111,  "split_wave": -0.250},
            {"u_a": "sfu",      "u_b": "global_load", "same_wave": 0.674,  "split_wave": 0.776},
            {"u_a": "sfu",      "u_b": "shared_load", "same_wave": -0.027, "split_wave": 0.770},
            {"u_a": "imad_u32", "u_b": "global_load", "same_wave": 0.471,  "split_wave": -0.276},
            {"u_a": "imad_u32", "u_b": "shared_load", "same_wave": -1.214, "split_wave": -0.167},
            {"u_a": "cvt",      "u_b": "global_load", "same_wave": 0.632,  "split_wave": -0.103},
            {"u_a": "cvt",      "u_b": "shared_load", "same_wave": -0.600, "split_wave": -0.818},
        ],
    },
    # ==================== 模块 2: 访存与多级存储微探针 (02-C600.md#L205-L364) ====================
    "module2_memory": {
        # 表 2.1 (200 ms 预热, S0, Grid 112 x 512) + 表 1A(2) 2R1W
        "sustainable_bw_points": [
            {"bytes": 1024 ** 3,          "mode": "1r0w_vec4",  "bw_gbs": 1668.71, "grid": 112, "threads": 512, "tier": "S0"},
            {"bytes": 1024 ** 3,          "mode": "1r1w_vec4",  "bw_gbs": 1219.01, "grid": 112, "threads": 512, "tier": "S0"},
            {"bytes": 1024 ** 3,          "mode": "0r1w_vec4",  "bw_gbs": 1431.26, "grid": 112, "threads": 512, "tier": "S0"},
            {"bytes": 256 * (1024 ** 2),  "mode": "1r1w_vec4",  "bw_gbs": 1207.8,  "grid": 112, "threads": 512, "tier": "S0"},
            {"bytes": 256 * (1024 ** 2),  "mode": "1r0w_vec4",  "bw_gbs": 1578.6,  "grid": 112, "threads": 512, "tier": "S0"},
            {"bytes": 16 * (1024 ** 2),   "mode": "1r1w_vec4",  "bw_gbs": 943.0,   "grid": 112, "threads": 512, "tier": "S0"},
            {"bytes": 16 * (1024 ** 2),   "mode": "1r0w_vec4",  "bw_gbs": 764.3,   "grid": 112, "threads": 512, "tier": "S0"},
            {"bytes": 192 * (1024 ** 2),  "mode": "2r1w_scalar","bw_gbs": 1254.3,  "grid": 112, "threads": 256, "tier": "S2"},
        ],
        # 表 2.2(1) 全环随机指针链增量斜率 (T_4N - T_N) / 3N (正/逆均值, S0)
        "pointer_chase_full_ring_inc_ns": [
            {"bytes": 4 * 1024,         "ns": 100.00},
            {"bytes": 32 * 1024,        "ns": 53.00},
            {"bytes": 128 * 1024,       "ns": 123.09},
            {"bytes": 512 * 1024,       "ns": 124.17},
            {"bytes": 2 * 1024 * 1024,  "ns": 234.93},
            {"bytes": 4 * 1024 * 1024,  "ns": 325.13},
            {"bytes": 16 * 1024 * 1024, "ns": 320.36},
        ],
        # 明细 2A(2): 页跨度 TLB 附加延迟 (4 MiB-64 MiB ~ 299.69 ns -> 512 MiB 344.53 ns)
        "pointer_chase_tlb_extra_ns": 44.84,
        # 表 2.2(2) 严格时间重叠带载延迟 (S0)
        "loaded_latency_curve": [
            {"bg_blocks": 0,   "bg_bw_gbs": 0.00,   "fg_lat_16m_ns": 324.37, "fg_lat_4m_ns": 324.58},
            {"bg_blocks": 7,   "bg_bw_gbs": 39.30,  "fg_lat_16m_ns": 321.53, "fg_lat_4m_ns": 322.54},
            {"bg_blocks": 28,  "bg_bw_gbs": 153.51, "fg_lat_16m_ns": 334.29, "fg_lat_4m_ns": 336.69},
            {"bg_blocks": 112, "bg_bw_gbs": 502.82, "fg_lat_16m_ns": 364.04, "fg_lat_4m_ns": 365.90},
        ],
        # 明细 2B(1) 64 MiB 空间步长矩阵 (GB/s, S2)
        "stride_matrix_64mib_gbs": {
            "1":           {"read": 202.12, "write": 333.94, "1r1w": 391.84},
            "4":           {"read": 188.05, "write": 5.95,   "1r1w": 11.32},
            "16":          {"read": 92.79,  "write": 1.53,   "1r1w": 2.86},
            "64":          {"read": 54.57,  "write": 6.03,   "1r1w": 10.09},
            "256":         {"read": 64.08,  "write": 5.57,   "1r1w": 9.47},
            "1024":        {"read": 76.01,  "write": 2.69,   "1r1w": 8.42},
            "4096":        {"read": 74.90,  "write": 2.67,   "1r1w": 6.96},
            "permutation": {"read": 37.46,  "write": 5.47,   "1r1w": 9.62},
        },
        # 明细 2B(2) 64 MiB 宽度 x 地址偏移矩阵 (GB/s, S2)
        "width_offset_1r1w_64mib_gbs": {
            "1":  {"0": 71.05,   "4": 146.60, "16": 146.57, "32": 147.74, "64": 148.98},
            "2":  {"0": 274.81,  "4": 270.93, "16": 271.37, "32": 270.66, "64": 278.29},
            "4":  {"0": 485.04,  "4": 441.36, "16": 446.95, "32": 444.28, "64": 490.92},
            "8":  {"0": 770.85,  "16": 699.05, "32": 712.41, "64": 797.96},
            "16": {"0": 1059.33, "16": 958.70, "32": 979.69, "64": 1106.50},
        },
    },
    # ==================== 模块 3: 数据搬运与异步流水微探针 (02-C600.md#L368-L435) ====================
    "module3_movement": {
        "pcie_h2d_numa0_gbs": 28.86,
        "pcie_h2d_numa1_gbs": 28.76,
        "pcie_d2h_numa0_gbs": 28.45,
        "pcie_bidir_speedup": 1.95,
        "d2d_runtime_64mib_ms": 0.1605,
        "sm_copy_64mib_ms": 0.1219,
        "bsm_16x16_transpose_gbs": 621.2,
        "ldg_sts_16x16_transpose_gbs": 598.5,
        "bsm_dst_xor_corrupts": True,
        "unsupported_hw": {"multicast": False, "cluster_dsmem": False, "tma": False},
    },
    # ==================== 模块 4: 片间互联与集合通信微探针 (02-C600.md#L439-L497) ====================
    "module4_interconnect": {
        "p2p_mx_1mib_event_us": 45.3,
        "p2p_mx_256mib_uni_event_gbs": 50.69,
        "p2p_mx_256mib_bidir_wall_gbs": 100.45,
        "p2p_sys_256mib_uni_event_gbs": 28.51,
        "mccl_base_latency_1kib_event_us": {
            "allreduce_2gpu": 30.72,
        },
        # 正/逆序 Event 算法带宽均值 (S0)
        "mccl_algbw_event_gbs": {
            "allreduce_2gpu": {
                "1048576": 16.88,
                "2097152": 22.76,
                "3145728": 28.61,
                "4194304": 31.02,
                "16777216": 54.74,
                "67108864": 64.49,
            },
        },
        "ranks_per_node": 8,
        "rdma_hca_visible": True,
    },
    # ==================== 模块 5: 一致性栅栏与原子操作微探针 (02-C600.md#L502-L566) ====================
    "module5_atomics": {
        "contention_u32_gops": {
            "private_stride1_unused": 17.23,
            "private_stride1_sum_old": 11.64,
            "private_stride32_cacheline": 9.85,
            "block_bucket_64way": 2.95,
            "single_hotspot_modulo1": 1.30,
            "wave_manual_group": 16.29,
        },
        # §5.2 & 明细 5A (Grid 112 x 64 Threads, gl=1)
        "uncontended_type_space_gops": {
            "add__u32__global": 8.96,   "add__u32__shared": 14.69,
            "add__i32__global": 9.14,   "add__i32__shared": 14.22,
            "add__u64__global": 11.20,  "add__u64__shared": 13.78,
            "add__fp32__global": 13.18, "add__fp32__shared": 13.78,
            "add__fp64__global": 13.18, "add__fp64__shared": 12.99,
            "add__fp16__global": 1.03,  "add__fp16__shared": 1.03,
            "add__bf16__global": 1.03,  "add__bf16__shared": 1.03,
            "min__u32__global": 8.96,   "min__u32__shared": 14.60,
            "max__u32__global": 8.96,   "max__u32__shared": 14.60,
            "cas__u32__global": 2.72,   "cas__u32__shared": 11.95,
            "cas__u64__global": 6.64,   "cas__u64__shared": 10.93,
        },
        "cross_location_dependent_slope_ns": {
            "local_ns_per_op": 636.5,
            "peer_ns_per_op": 633.3,
            "host_pinned_ns_per_op": 2341.2,
        },
        "cross_location_gops": {
            "local_private": 2.14,
            "peer_private": 2.17,
            "host_pinned": 0.0056,
        },
        "cas_b128_supported": False,
    },
    # ==================== 待真机补齐的 C600 校准参数缺口清单 (对照 01-C600 §3.2) ====================
    "calibration_gaps": [
        {
            "param_path": "quota.register_alloc_granularity & memory.local_spill_ns_per_thread_byte_chip",
            "priority": "P0",
            "status": "provisional_inherited_from_maca_baseline",
            "provisional_value": {"register_alloc_granularity": 4, "max_local_spill_bytes_per_thread": 4096, "local_spill_ns_per_thread_byte_chip": 81.97},
            "derivation_basis": "硬件寄存器与 HBM 配置尚未在 C600 上运行寄存器分配梯子及栈溢出探针，暂保留 MACA 同构初值",
            "required_probe": "在 C600 运行寄存器粒度梯子 (0..256 Regs/thread) 与 0/1.7K/3.3K/4.8K local spill 斜率微探针",
            "doc_ref": "01-C600-measurement-methods.md#L137",
        },
        {
            "param_path": "quota.shared_alloc_granularity_bytes & quota.shared_gt_half_locks_1blk",
            "priority": "P0",
            "status": "provisional_inherited_from_maca_baseline",
            "provisional_value": {"shared_alloc_granularity_bytes": 512, "shared_gt_half_locks_1blk": True},
            "derivation_basis": "已实测单 CU / 单块 Shared 为 128 KiB，但 >64 KiB 是否锁死 1 Blk/CU 及分配粒距尚无实测断崖曲线",
            "required_probe": "在 C600 扫掠 1 KiB..128 KiB Shared 驻留活跃块数断崖台阶",
            "doc_ref": "01-C600-measurement-methods.md#L137",
        },
        {
            "param_path": "memory.l2_hot_read_bw_gbs & memory.shared_*_bw_gbs",
            "priority": "P0",
            "status": "provisional_derived",
            "provisional_value": {"l2_hot_read_bw_gbs": "latency_ratio_estimate", "shared_bank_free_bw_gbs": "bsm_scaled_estimate"},
            "derivation_basis": "当前缺少 256 MiB 固定读工作集随 L2(2 MiB) 变化曲线与纯 Shared stride=0/1/32 带宽表；暂按全环 L2/HBM 延迟比与片上搬运比例估算",
            "required_probe": "补测 256 MiB 读取工作集 (512 KiB..16 MiB) L2 复用扫描及 Shared stride 0/1/32 独立带宽",
            "doc_ref": "01-C600-measurement-methods.md#L137-L138",
        },
        {
            "param_path": "memory.loaded_latency_max_multiplier & atomics.global_u32_add_bucket_gops",
            "priority": "P0",
            "status": "partial_lower_saturation_observed",
            "provisional_value": {"max_bg_bw_observed_gbs": 502.82, "bucket_points": [1, 28, 1792, 4096]},
            "derivation_basis": "带载延迟最高测至后台 503 GB/s (+13.8%)，尚未测 >1000 GB/s 满饱和拐点；原子桶尚缺 1->4096 完整 12 档对数阶梯",
            "required_probe": "补测高并发背景流 (>1,000 GB/s) 带载延迟高水位点及 L2 原子 12 档桶冲突曲线",
            "doc_ref": "01-C600-measurement-methods.md#L137",
        },
        {
            "param_path": "compute.units.mma_bf16 / mma_i8 / sustained_power_cap",
            "priority": "P1",
            "status": "partial_or_unverified_builtin",
            "provisional_value": {"supports_int8_mma": False, "mma_bf16_tops": 199.56},
            "derivation_basis": "mma.bf16.k16 实测单周期 14.0 ticks 与 f16 完全一致，故 BF16 峰值暂取 199.56 TFLOPS；旧 i8 内置符号在 xcore1600 报错故暂关闭 supports_int8_mma",
            "required_probe": "核对 xcore1600 SDK 头文件确认 INT8 MMA 内置符号、补测 mcBLAS BF16 全尺寸吞吐及同板双卡 520 W 并发降频曲线",
            "doc_ref": "01-C600-measurement-methods.md#L138",
        },
        {
            "param_path": "interconnect.collective_4gpu_8gpu / roce_lut / comp_comm_stretch_lut",
            "priority": "P1/P2",
            "status": "provisional_2gpu_only",
            "provisional_value": {"measured_collective": "allreduce_2gpu_mx", "multi_node_roce": "unmeasured"},
            "derivation_basis": "单机非独占下仅完成 2 卡 MX P2P 与分组提交 2 卡 AllReduce；4/8 卡集合、GEMM+MCCL 重叠拉伸及跨机 RoCE 待补测",
            "required_probe": "在独占窗口补测 4/8 卡集合扩展曲线、双流 GEMM+MCCL 拉伸比及双机 bnxt_re GPUDirect RDMA",
            "doc_ref": "01-C600-measurement-methods.md#L138-L139",
        },
    ],
}
