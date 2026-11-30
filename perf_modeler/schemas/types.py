"""统一类型枚举与基础物理常量辅助函数。"""

from enum import Enum
from typing import Dict


class Domain(str, Enum):
    """三大核心业务领域。"""
    LLM_INFERENCE = "llm_inference"
    SEARCH_REC = "search_rec"
    AIGC = "aigc"


class Difficulty(str, Enum):
    """算子复杂度分级。"""
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"


class SoftwareStackTier(str, Enum):
    """微探针测量值受软件栈影响的四级判定标签。"""
    S0_SILICON = "S0"       # 纯硅片物理不变量（真延迟周期、缓存物理容量、通道冲突倍数）
    S1_TOOLCHAIN = "S1"     # 底层 ISA / 汇编器 / 固件硬边界（手写机器码也无法绕过的真实天花板）
    S2_RUNTIME_LIB = "S2"   # 驱动 Runtime / 厂商闭源算子库启发式耦合指标（仅库调用模式启用）
    S3_FRAMEWORK = "S3"     # 上层框架与高级 DSL 调度损耗（严禁进入硬件校准档案）


class DType(str, Enum):
    """统一数据类型枚举。"""
    INT4 = "int4"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"
    INT8 = "int8"
    BOOL = "bool"
    INT16 = "int16"
    UINT8 = "uint8"
    FP16 = "fp16"
    BF16 = "bf16"
    INT32 = "int32"
    UINT32 = "uint32"
    TF32 = "tf32"
    FP32 = "fp32"
    INT64 = "int64"
    UINT64 = "uint64"
    FP64 = "fp64"

    @property
    def bits(self) -> int:
        return _DTYPE_BITS[self]

    @property
    def bytes_exact(self) -> float:
        return _DTYPE_BITS[self] / 8.0

    @property
    def precision_rank(self) -> int:
        """用于校验最小乘积精度与累加器精度契约的偏序等级。"""
        return _DTYPE_PRECISION_RANK[self]

    @property
    def is_floating(self) -> bool:
        return self in {
            DType.FP8_E4M3,
            DType.FP8_E5M2,
            DType.FP16,
            DType.BF16,
            DType.TF32,
            DType.FP32,
            DType.FP64,
        }


_DTYPE_BITS: Dict[DType, int] = {
    DType.BOOL: 8,
    DType.INT16: 16,
    DType.INT4: 4,
    DType.FP8_E4M3: 8,
    DType.FP8_E5M2: 8,
    DType.INT8: 8,
    DType.UINT8: 8,
    DType.FP16: 16,
    DType.BF16: 16,
    DType.INT32: 32,
    DType.UINT32: 32,
    DType.TF32: 32,
    DType.FP32: 32,
    DType.INT64: 64,
    DType.UINT64: 64,
    DType.FP64: 64,
}

_DTYPE_PRECISION_RANK: Dict[DType, int] = {
    DType.BOOL: 0,
    DType.INT16: 3,
    DType.INT4: 1,
    DType.INT8: 2,
    DType.UINT8: 2,
    DType.FP8_E5M2: 3,
    DType.FP8_E4M3: 3,
    DType.BF16: 4,
    DType.FP16: 4,
    DType.TF32: 5,
    DType.INT32: 6,
    DType.UINT32: 6,
    DType.FP32: 7,
    DType.INT64: 8,
    DType.UINT64: 8,
    DType.FP64: 9,
}


class StorageSpace(str, Enum):
    """张量所处物理存储与页一致性空间。"""
    HBM_DEFAULT = "hbm_default"             # 默认设备显存 (如 mcMalloc)
    HBM_FINEGRAINED = "hbm_finegrained"     # 细粒度一致性显存 (如 mcDeviceMallocFinegrained)
    L2_HOT = "l2_hot"                       # 前序同流紧邻产出并驻留于有效 L2 容量内的热态工作集
    PEER_HBM = "peer_hbm"                   # 机内跨卡 MetaXLink / NVLink 对端显存
    HOST_PAGEABLE = "host_pageable"
    HOST_PINNED = "host_pinned"             # 主机锁页内存


class MemoryLayout(str, Enum):
    """张量内存排布格式。"""
    ROW_MAJOR = "row_major"
    COL_MAJOR = "col_major"
    NHWC = "nhwc"
    NCHW = "nchw"
    NDHWC = "ndhwc"
    PAGED_KV = "paged_kv"
    CSR = "csr"
    JAGGED = "jagged"


class ValueDomain(str, Enum):
    """输入数据值域特征（用于校验超越函数与转换精度边界）。"""
    NORMAL = "normal"
    LARGE_ANGLE = "large_angle"     # 大位置下标（如长序列 RoPE >= 8192，禁用高误差快速近似三角函数）
    SUBNORMAL = "subnormal"


class ConsistencyScope(str, Enum):
    """内存一致性作用域。"""
    CTA = "cta"
    CLUSTER = "cluster"
    GPU = "gpu"
    SYS = "sys"


class MemoryOrder(str, Enum):
    """内存序语义。"""
    RELAXED = "relaxed"
    ACQUIRE = "acquire"
    RELEASE = "release"
    ACQ_REL = "acq_rel"
    SEQ_CST = "seq_cst"


class ExecutionMode(str, Enum):
    """核函数计时与启动口径。"""
    STANDALONE_EVENT = "standalone_event"   # 单算子独立评测口径（含冷流水填充与 Event 排空同步尾开销）
    STANDALONE_GRAPH = "standalone_graph"   # 单算子冷缓存独立 Graph 捕获重放口径（含单次图下发同步包络 + 图内节点最小切换）
    STREAM_AMORTIZED = "stream_amortized"   # 连续流异步下发摊销口径（3.61 us 级硬件队列切换）
    GRAPH_REPLAY = "graph_replay"           # 大图内稳态摊销口径（2.16 us 级设备侧节点间最小切换）


class PowerStateMode(str, Enum):
    """板卡热频工况口径。"""
    SHORT_BURST = "short_burst"             # 短脉冲测量态（1371 MHz / 274.5 TFLOPS FP16）
    THERMAL_SUSTAINED = "thermal_sustained" # 60s 满载功耗墙热稳态（1125-1285 MHz / 236.8 TFLOPS FP16）


class AxisRole(str, Enum):
    """问题迭代维度角色。"""
    BATCH = "batch"
    PARALLEL = "parallel"
    REDUCTION = "reduction"
    SPATIAL = "spatial"
    CHANNEL = "channel"
    EXPERT = "expert"


class StageKind(str, Enum):
    """P-HTDG 子阶段执行类型。"""
    MMA_LOOP = "mma_loop"                   # 矩阵乘加主导循环（Matrix Core 或回退 SIMT）
    SIMT_LOOP = "simt_loop"                 # 逐元素 / 向量 / 激活 / 量化转换循环
    REDUCTION_LOOP = "reduction_loop"       # 行归约 / 归一化 / Softmax 循环
    PREFIX_SCAN = "prefix_scan"             # Inclusive prefixes preserve the scanned axis.
    GATHER_SCATTER = "gather_scatter"       # 间接索引读取 / 稀疏聚集 / 原子散射
    COLLECTIVE_COMM = "collective_comm"     # 机内/跨机集合通信（AllReduce / AllGather / ReduceScatter / AllToAll）
    P2P_RDMA = "p2p_rdma"                   # 单边点对点 P2P 或跨机 GPUDirect RDMA
    DMA_COPY = "dma_copy"                   # 独立 DMA / 设备拷贝


# ==================== 5 维正交决策空间枚举 ====================

class ResidencePolicy(str, Enum):
    """第 2 轴 P：阶段间中间张量驻留与重读/重算策略。"""
    REGISTER_RETAIN = "register_retain"             # 常驻通用寄存器（省重读，增加峰值活跃寄存器压力）
    SMEM_TILE = "smem_tile"                         # 片上 Shared Memory 标准精度分块暂存
    SMEM_COMPRESSED = "smem_compressed"             # 片上 Shared Memory 保持低比特压缩态（如 FP8/INT8 进寄存器后再解包）
    REREAD_SOURCE = "reread_source"                 # 丢弃中间态，下一遍从源缓存/显存重读（省寄存器与 SMEM）
    RECOMPUTE_ONLINE = "recompute_online"           # 在线递推重算/重缩放（如 FlashAttention 在线更新 m, l, O）
    MATERIALIZE_GLOBAL = "materialize_global"       # 落盘全局地址空间（视体积自动命中 8 MiB L2 或穿透 HBM）


class WaveRoleMode(str, Enum):
    """第 3 轴 Pi 子项：异构管线角色分工模式。"""
    SAME_WAVE = "same_wave"                         # 同 Wave 内指令交织发射
    SPLIT_WAVE = "split_wave"                       # 跨 Wave 生产/消费分离
    PINGPONG_WAVE_GROUP = "pingpong_wave_group"     # 双 Wave 组乒乓（各自内聚搬运+MMA，组间错峰交错 SFU 与 MMA）


class WaitPolicy(str, Enum):
    """第 3 轴 Pi 子项：异步搬运记分牌等待时机。"""
    IMMEDIATE = "immediate"                         # 当轮发射当轮等待（gvmcnt/bsmcnt=0）
    DEFERRED = "deferred"                           # 跨轮延后等待（隐藏预取延迟）


class CommOrderPolicy(str, Enum):
    """第 3 轴 Pi 子项：计算与跨卡通信多流提交顺序。"""
    SERIAL = "serial"
    COMPUTE_FIRST = "compute_first"                 # path-major：先排主计算流，再排通信流
    COMM_FIRST = "comm_first"                       # comm-first：先提交大通信流，再重叠短计算流
    EXPERT_CHUNK_PIPELINE = "expert_chunk_pipeline" # 按本地专家组切分流水重叠（避免重复读取全量专家权重）
    TOKEN_CHUNK_PIPELINE = "token_chunk_pipeline"   # 按输入 Token 微批切分流水（对照评估权重重复读取代价）


class MovementEngine(str, Enum):
    """第 4 轴 A 子项：数据搬运与访存通道。"""
    LSU_SCALAR_VEC = "lsu_scalar_vec"               # 常规 LSU 直接加载至寄存器
    LDG_STS = "ldg_sts"                             # Global -> GPR -> Shared 传统两步中转
    BSM_DIRECT = "bsm_direct"                       # 沐曦 ldg_b128_bsm / cp.async 绕过通用寄存器直写 Shared
    TMA_BULK = "tma_bulk"                           # 硬件多维张量引擎（C550 不支持，由硬约束自动剪枝）
    DMA_CE = "dma_ce"                               # 独立 DMA Copy Engine
    SM_COPY = "sm_copy"                             # SM 流式拷贝核


class SwizzleMode(str, Enum):
    """第 4 轴 A 子项：消除片上 Shared Bank 冲突的置换方式。"""
    NONE = "none"
    PADDING = "padding"                             # 行尾填充 1 元素（如 stride 32 -> 33）
    GLOBAL_SRC_XOR = "global_src_xor"               # 源侧全局地址按行/Lane XOR + Shared 线性写入（C550 BSM 安全路径）
    SMEM_DST_XOR = "smem_dst_xor"                   # 目的侧 Shared 按 Lane XOR（C550 BSM 下触发硬件写错，硬剪枝拦截）


class ReductionPolicy(str, Enum):
    """第 5 轴 R：归约与冲突收敛层级策略。"""
    LANE_SERIAL_FMA = "lane_serial_fma"              # One FP32 carry per output lane.
    LANE_PAIRED_FMA = "lane_paired_fma"              # Even and odd K carries, then one RN add.
    WAVE_PER_ROW = "wave_per_row"                      # One independent wave owns a complete row.
    WAVE_SHUFFLE = "wave_shuffle"                   # 纯单遍块内 Wave Shuffle + Shared 归约（Split=1）
    SPLIT_K_DETERMINISTIC = "split_k_deterministic" # 沿归约维拆分为 S 份 + 二阶段确定性合并核
    GLOBAL_ATOMIC_DIRECT = "global_atomic_direct"   # 全局显存直接原子累加（受热点碰撞与非确定性约束）
    WAVE_LEADER_ATOMIC = "wave_leader_atomic"       # Wave 内手工分组预聚合后再发全局原子（manual_group）
    SMEM_PRIVATE_ATOMIC = "smem_private_atomic"     # 片上 Shared 私有表局部聚合 + 块尾批量写回全局
    ROW_EXCLUSIVE_GATHER = "row_exclusive_gather"   # 反转并行轴：输出行/体素瓦片独占读取累加（彻底消除原子操作）


class BottleneckCategory(str, Enum):
    """标准细粒度性能瓶颈归因类别。"""
    HBM_BANDWIDTH = "hbm_bandwidth"
    L2_CACHE_BANDWIDTH = "l2_cache_bandwidth"
    SHARED_MEMORY_CONFLICT = "shared_memory_conflict"
    MATRIX_CORE = "matrix_core"
    VECTOR_ALU = "vector_alu"
    SFU_TRANSCENDENTAL = "sfu_transcendental"
    CVT_QUANT_DEQUANT = "cvt_quant_dequant"
    ATOMIC_CONTENTION = "atomic_contention"
    INTERCONNECT_RDMA = "interconnect_rdma"
    REGISTER_SPILL = "register_spill"
    WAVE_UNDER_OCCUPANCY = "wave_under_occupancy"
    LAUNCH_SYNC_OVERHEAD = "launch_sync_overhead"
