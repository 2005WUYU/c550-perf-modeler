"""统一待评估 Kernel 定义 (KernelSpec) 与建模输出报告 (ModelingReport) Schema。

设计目标：
无论是简单的逐元素激活、中等难度的量化 GEMM / Paged GQA / 变长稀疏池化，还是横跨 7 段逻辑
与双层网络通信的超级融合算子，一律通过统一的 KernelSpec = (X, Y, F_sem/DAGs, C_num, Theta_dyn) 输入，
严禁针对具体算子编写定制分支。
"""

from dataclasses import asdict, dataclass, field, replace
import json
from typing import Any, Dict, List, Optional, Tuple

from .types import (
    AxisRole,
    BottleneckCategory,
    CommOrderPolicy,
    ConsistencyScope,
    Difficulty,
    Domain,
    DType,
    ExecutionMode,
    MemoryLayout,
    MemoryOrder,
    MovementEngine,
    PowerStateMode,
    ReductionPolicy,
    ResidencePolicy,
    StageKind,
    StorageSpace,
    SwizzleMode,
    ValueDomain,
    WaitPolicy,
    WaveRoleMode,
)


@dataclass
class TensorContract:
    """输入/输出张量物理契约 (X, Y)。"""
    name: str
    shape: Tuple[int, ...]
    dtype: DType
    role: str = "input"                 # "input" | "output" | "inout" | "weight" | "workspace"
    storage: StorageSpace = StorageSpace.HBM_DEFAULT
    layout: MemoryLayout = MemoryLayout.ROW_MAJOR
    alignment_bytes: int = 128          # 首地址字节对齐模数（如 128, 64, 16, 4, 2）
    stride_elements: int = 1            # 最内层连续或跨步元素间距（1 代表连续）
    physical_strides: Optional[Tuple[int, ...]] = None  # 多维物理步幅（单位：元素），None 表示按默认布局与 stride_elements 解析

    @property
    def num_elements(self) -> int:
        prod = 1
        for dim in self.shape:
            prod *= max(1, int(dim))
        return prod

    @property
    def logical_bytes(self) -> float:
        return self.num_elements * self.dtype.bytes_exact

    def is_physically_dense(self) -> bool:
        """判断张量在某个物理轴置换下是否为无间隙连续存储（含零步幅广播或负步幅翻转则非稠密）。"""
        if self.physical_strides is None or len(self.physical_strides) != len(self.shape):
            return self.stride_elements == 1
        if any(int(ext) > 1 and int(st) <= 0 for ext, st in zip(self.shape, self.physical_strides)):
            return False
        active = [
            (int(st), idx, int(ext))
            for idx, (ext, st) in enumerate(zip(self.shape, self.physical_strides))
            if int(ext) > 1
        ]
        if not active:
            return True
        active.sort(key=lambda item: (item[0], item[1]))
        if active[0][0] != 1:
            return False
        expected = active[0][0] * active[0][2]
        for st, _, ext in active[1:]:
            if st != expected:
                return False
            expected *= ext
        return True

    def physical_axis_order(self) -> Optional[Tuple[int, ...]]:
        """返回非单元素、非广播维度按物理步幅从快到慢（步幅由小到大）排列的维度下标元组。"""
        if self.physical_strides is None or len(self.physical_strides) != len(self.shape):
            return None
        if any(int(ext) > 1 and int(st) < 0 for ext, st in zip(self.shape, self.physical_strides)):
            return None
        active = [
            (int(st), idx)
            for idx, (ext, st) in enumerate(zip(self.shape, self.physical_strides))
            if int(ext) > 1 and int(st) > 0
        ]
        active.sort(key=lambda item: (item[0], item[1]))
        return tuple(idx for _, idx in active)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype.value,
            "role": self.role,
            "storage": self.storage.value,
            "layout": self.layout.value,
            "alignment_bytes": self.alignment_bytes,
            "stride_elements": self.stride_elements,
            "physical_strides": list(self.physical_strides) if self.physical_strides is not None else None,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TensorContract":
        return cls(
            name=d["name"],
            shape=tuple(int(x) for x in d["shape"]),
            dtype=DType(d["dtype"]),
            role=d.get("role", "input"),
            storage=StorageSpace(d.get("storage", StorageSpace.HBM_DEFAULT.value)),
            layout=MemoryLayout(d.get("layout", MemoryLayout.ROW_MAJOR.value)),
            alignment_bytes=int(d.get("alignment_bytes", 128)),
            stride_elements=int(d.get("stride_elements", 1)),
            physical_strides=(
                tuple(int(x) for x in d["physical_strides"])
                if d.get("physical_strides") is not None
                else None
            ),
        )


@dataclass
class DynamicStats:
    """第 2 层剥离：运行期动态不规则性四维边界统计特征向量 Theta_dyn。"""
    working_set_hot_bytes: Optional[float] = None   # W_eff: 覆盖 90% 访问的热工作集字节数（None 表示等于全张量字节）
    coalesced_sector_factor: float = 1.0            # L_sector >= 1.0: 单 Wave 间接寻址平均扇区分裂放大倍数
    atomic_hot_collision_ratio: float = 0.0         # C_hot in [0, 1]: 落在热点冲突桶上的原子更新比例
    atomic_hot_buckets: int = 1                     # 承载热点冲突的少数热桶数量（默认单最热桶=1）
    atomic_unique_buckets: int = 65536              # 有效独立目标桶总数 B_uniq
    sync_skew_ratio: float = 1.0                    # rho_skew >= 1.0: 同步域内最大负载与均值之比
    value_domain: ValueDomain = ValueDomain.NORMAL  # 输入值域分布


@dataclass
class NumericalContract:
    """数值精度、内存一致性与确定性硬契约 C_num。"""
    min_mul_dtype: DType = DType.FP16
    min_acc_dtype: DType = DType.FP32
    require_exact_trig: bool = False
    require_bitwise_determinism: bool = False
    consistency_scope: ConsistencyScope = ConsistencyScope.GPU
    memory_order: MemoryOrder = MemoryOrder.RELAXED
    requires_rdma_gpu_polling: bool = False


@dataclass
class AxisSpec:
    """P-HTDG 问题迭代轴定义。"""
    name: str                           # 如 "B", "M", "N", "K", "Rows", "Cols", "S_kv", "D"
    extent: int                         # 逻辑尺寸
    role: AxisRole                      # PARALLEL / REDUCTION / BATCH / SPATIAL / CHANNEL / EXPERT
    tile_candidates: Tuple[int, ...] = (1,)  # 允许枚举的 Block 级分块尺寸集合
    grid_parallel: bool = True          # False 表示该轴在单个 CTA 内分块循环迭代，不映射到独立 blockIdx


@dataclass
class TensorAccessSpec:
    """子阶段对张量或中间边的参数化访存投影描述。"""
    tensor_name: str
    access_mode: str                    # "read" | "write" | "read_write" | "atomic_add" | "atomic_cas"
    indexed_axes: Tuple[str, ...]       # 该张量被索引到的问题轴子集（决定分块尺寸与跨块复用倍数！）
    bytes_per_point: Optional[float] = None  # 若显式指定每索引点字节数则覆盖张量默认 dtype 字节
    halo_pad_per_tile: int = 0          # 空间卷积/插值滑窗在每个 Tile 边缘额外多读的 Halo 元素宽度
    is_indirect_gather: bool = False    # 是否受 Theta_dyn 的热工作集与扇区分裂支配
    can_stage_in_smem: bool = False     # 是否允许放入片上 Shared Memory 复用
    repeatable_on_reread: bool = False  # 当 ResidencePolicy=REREAD_SOURCE 时是否触发额外重读一遍
    elements_per_point: float = 1.0      # Projected element count per point, independent of physical element width.
    grouped_axes: Tuple[Tuple[str, int], ...] = ()  # Address component is floor(logical_index / group_size).
    slice_dim: Optional[int] = None      # Dimension selecting a whole logical slice, e.g. src[i] -> dst[idx[i]].


@dataclass
class StageOpCounts:
    """子阶段在每个完整迭代体积点上的五域硬件原语计数描述。

    支持两类计数：
    1. per_iter_ops: 随全部 active_axes 乘积线性扩展的基础原语数（键为 HardwareProfile.compute.units 中的单元名，
       如 "mma_f16", "mma_bf16", "mma_f32", "mma_i8", "vfma_f32", "vfma_f16x2", "vfma_bf16x2",
       "valu_f32", "ialu_u32", "imad_u32", "sfu_exp2", "sfu_rsqrt", "sfu_rcp", "sfu_tanh", "sfu_trig", "cvt", "shfl"）。
    2. tile_rescaling_ops: 随归约分块宽度动态变化的附加原语（典型如 FlashAttention 在线重缩放 O_{j-1} *= alpha_j，
       总执行次数 = outer_volume * (reduction_extent / tile_reduction) * vec_dim）。
    """
    per_iter_ops: Dict[str, float] = field(default_factory=dict)
    tile_rescaling_unit: Optional[str] = None
    tile_rescaling_axis: Optional[str] = None
    tile_rescaling_ops_per_step: float = 0.0    # 每个归约分块步在单个并行点上产生的附加原语数
    serial_dep_unit: Optional[str] = None       # 循环携带串行依赖链对应的指令单元
    serial_dep_steps_per_iter: float = 0.0      # 每个串行步的真依赖深度
    logical_flops_per_iter: Optional[float] = None  # 已知语义 FLOPs；物理单元可执行不同精度的逻辑运算


@dataclass
class StageNode:
    """P-HTDG 中的单个计算/搬运/通信子阶段节点。"""
    stage_id: str
    name: str
    kind: StageKind
    active_axes: Tuple[str, ...]
    op_counts: StageOpCounts = field(default_factory=StageOpCounts)
    accesses: List[TensorAccessSpec] = field(default_factory=list)

    # 若为集合通信或点对点/RDMA/DMA 阶段，记录通信拓扑参数
    comm_primitive: Optional[str] = None        # "p2p_uni" | "p2p_bidir" | "allreduce" | "allgather" | "reducescatter" | "alltoall" | "roce_write" | "roce_read" | "h2d" | "d2h" | "d2d" | "d2d_sm"
    comm_world_size: int = 1
    comm_Payload_bytes: float = 0.0             # 基础单卡通信字节数（若随量化压缩策略变化，由 residence/quant 调整）
    overlapped_with_stage_id: Optional[str] = None  # 允许与哪个主计算阶段做多流并发重叠
    reduction_axes: Optional[Tuple[str, ...]] = None  # 可选显式指定本阶段内部归约收缩轴；为 None 时由阶段语义与输出访问投影自动解析
    repeat_count: int = 1                       # 串行展开时单步内核重复发射次数（默认为 1）
    comm_max_ranks_per_node: Optional[int] = None  # 可选指定多节点通信中最忙单节点并发参与 rank 数（缺省按 min(ranks_per_node, world_size) 推导）
    comm_dtype: Optional[str] = None
    comm_reduction: str = "sum"
    comm_ranks: Tuple[int, ...] = ()
    independent_ptr_codegen: bool = False       # 是否采用逐操作数独立指针向量化与核内 64 位寻址代码生成（区别于锁步 TensorIterator）
    native_pointwise_loop: bool = False         # 已从框架原语提取的逐元素循环；其内部算术指令属于同一迭代体
    primitive_ids: Tuple[int, ...] = ()      # Original traced operations represented by this stage
    prefix_scan: Optional[Dict[str, Any]] = None


@dataclass
class TensorEdge:
    """连接两个 StageNode 的中间张量有向边（决定融合 vs 落盘 vs 重读重算）。"""
    edge_id: str
    src_stage_id: str
    dst_stage_id: str
    indexed_axes: Tuple[str, ...]
    elem_dtype: DType
    compressed_dtype: Optional[DType] = None    # 当选 SMEM_COMPRESSED 或量化传输时的压缩类型（如 FP8_E4M3 / INT8）
    elements_per_point: float = 1.0
    allowed_residences: Tuple[ResidencePolicy, ...] = (ResidencePolicy.REGISTER_RETAIN,)
    accumulator_epilogue: bool = False  # The same MMA accumulator owner consumes this output index.
    # (shape, element strides, byte alignment) at each end of an intermediate view.
    consumer_layout: Optional[Tuple[Tuple[int, ...], Tuple[int, ...], int]] = None
    producer_layout: Optional[Tuple[Tuple[int, ...], Tuple[int, ...], int]] = None


@dataclass
class AlgorithmicDAG:
    """第 1 层剥离产物：单张候选算法计算图 (P-HTDG)。

    同一个 KernelSpec 可包含 1~N 张不等价候选 DAG（例如显式物化 Attention vs 在线 FlashAttention；
    im2col+GEMM vs 直接滑窗卷积；按 Query 原子直写 vs 空间基数分桶按体素无原子聚集），由求解器横向竞标。
    """
    dag_id: str
    name: str
    description: str
    axes: List[AxisSpec]
    stages: List[StageNode]
    edges: List[TensorEdge] = field(default_factory=list)

    # 可选策略候选空间覆盖（未指定时由策略生成器根据算子结构自动推导正交空间）
    block_threads_candidates: Tuple[int, ...] = (128, 256)
    group_m_candidates: Tuple[int, ...] = (1,)
    pipeline_stages_candidates: Tuple[int, ...] = (1,)
    wave_role_candidates: Tuple[WaveRoleMode, ...] = (WaveRoleMode.SAME_WAVE,)
    wait_policy_candidates: Tuple[WaitPolicy, ...] = (WaitPolicy.IMMEDIATE,)
    comm_order_candidates: Tuple[CommOrderPolicy, ...] = (CommOrderPolicy.SERIAL,)
    comm_chunks_candidates: Tuple[int, ...] = (1,)
    movement_candidates: Tuple[MovementEngine, ...] = (MovementEngine.LSU_SCALAR_VEC,)
    vector_width_bytes_candidates: Tuple[int, ...] = (16, 4)
    swizzle_candidates: Tuple[SwizzleMode, ...] = (SwizzleMode.NONE,)
    reduction_candidates: Tuple[ReductionPolicy, ...] = (ReductionPolicy.WAVE_SHUFFLE,)
    split_k_candidates: Tuple[int, ...] = (1,)
    mul_dtype_candidates: Optional[Tuple[DType, ...]] = None
    acc_dtype_candidates: Optional[Tuple[DType, ...]] = None
    use_fast_approx_trig_candidates: Tuple[bool, ...] = (False,)
    is_framework_baseline: bool = False         # 标记该候选图是否对应框架/算子库默认未融合参考路径
    rewrite_note: str = ""                     # 算法替换需与原始 PyTorch 计算图另作数值或覆盖范围核对

    def axis_map(self) -> Dict[str, AxisSpec]:
        return {ax.name: ax for ax in self.axes}


@dataclass
class KernelSpec:
    """待评估 Kernel 的统一完备输入规格。"""
    op_id: str
    name: str
    domain: Domain
    difficulty: Difficulty
    config_id: str                      # 标识该算子下的具体 (dtype, shape, precision) 变体编号
    description: str
    tensors: List[TensorContract]
    candidate_dags: List[AlgorithmicDAG]
    numerical_contract: NumericalContract = field(default_factory=NumericalContract)
    dynamic_stats: DynamicStats = field(default_factory=DynamicStats)
    execution_mode: ExecutionMode = ExecutionMode.STANDALONE_EVENT
    power_mode: PowerStateMode = PowerStateMode.SHORT_BURST
    allow_vendor_lib_Primitives: bool = False   # 默认仅消费 S0+S1 自研内核底座；True 时额外对比 S2 库路径
    tags: Dict[str, Any] = field(default_factory=dict)

    def tensor_map(self) -> Dict[str, TensorContract]:
        return {t.name: t for t in self.tensors}

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json() + "\n")

    @classmethod
    def load_json(cls, path: str) -> "KernelSpec":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KernelSpec":
        tensors = [
            TensorContract(
                name=t["name"],
                shape=tuple(int(x) for x in t["shape"]),
                dtype=DType(t["dtype"]),
                role=t.get("role", "input"),
                storage=StorageSpace(t.get("storage", StorageSpace.HBM_DEFAULT.value)),
                layout=MemoryLayout(t.get("layout", MemoryLayout.ROW_MAJOR.value)),
                alignment_bytes=int(t.get("alignment_bytes", 128)),
                stride_elements=int(t.get("stride_elements", 1)),
                physical_strides=(
                    tuple(int(x) for x in t["physical_strides"])
                    if t.get("physical_strides") is not None
                    else None
                ),
            )
            for t in data["tensors"]
        ]
        dags: List[AlgorithmicDAG] = []
        for d in data["candidate_dags"]:
            axes = [
                AxisSpec(
                    name=ax["name"],
                    extent=int(ax["extent"]),
                    role=AxisRole(ax["role"]),
                    tile_candidates=tuple(int(x) for x in ax.get("tile_candidates", [1])),
                    grid_parallel=bool(ax.get("grid_parallel", True)),
                )
                for ax in d["axes"]
            ]
            stages = [
                StageNode(
                    stage_id=st["stage_id"],
                    name=st["name"],
                    kind=StageKind(st["kind"]),
                    active_axes=tuple(st["active_axes"]),
                    op_counts=StageOpCounts(
                        per_iter_ops={k: float(v) for k, v in st.get("op_counts", {}).get("per_iter_ops", {}).items()},
                        tile_rescaling_unit=st.get("op_counts", {}).get("tile_rescaling_unit"),
                        tile_rescaling_axis=st.get("op_counts", {}).get("tile_rescaling_axis"),
                        tile_rescaling_ops_per_step=float(st.get("op_counts", {}).get("tile_rescaling_ops_per_step", 0.0)),
                        serial_dep_unit=st.get("op_counts", {}).get("serial_dep_unit"),
                        serial_dep_steps_per_iter=float(st.get("op_counts", {}).get("serial_dep_steps_per_iter", 0.0)),
                        logical_flops_per_iter=st.get("op_counts", {}).get("logical_flops_per_iter"),
                    ),
                    accesses=[
                        TensorAccessSpec(
                            tensor_name=ac["tensor_name"],
                            access_mode=ac["access_mode"],
                            indexed_axes=tuple(ac["indexed_axes"]),
                            bytes_per_point=float(ac["bytes_per_point"]) if ac.get("bytes_per_point") is not None else None,
                            halo_pad_per_tile=int(ac.get("halo_pad_per_tile", 0)),
                            is_indirect_gather=bool(ac.get("is_indirect_gather", False)),
                            can_stage_in_smem=bool(ac.get("can_stage_in_smem", False)),
                            repeatable_on_reread=bool(ac.get("repeatable_on_reread", False)),
                            elements_per_point=float(ac.get("elements_per_point", 1.0)),
                            grouped_axes=tuple((name,int(size)) for name,size in ac.get("grouped_axes", ())),
                            slice_dim=ac.get("slice_dim"),
                        )
                        for ac in st.get("accesses", [])
                    ],
                    comm_primitive=st.get("comm_primitive"),
                    comm_world_size=int(st.get("comm_world_size", 1)),
                    comm_dtype=st.get("comm_dtype"),
                    comm_reduction=st.get("comm_reduction", "sum"),
                    comm_ranks=tuple(st.get("comm_ranks", ())),
                    comm_Payload_bytes=float(st.get("comm_Payload_bytes", 0.0)),
                    overlapped_with_stage_id=st.get("overlapped_with_stage_id"),
                    reduction_axes=(
                        tuple(st["reduction_axes"])
                        if st.get("reduction_axes") is not None
                        else None
                    ),
                    repeat_count=int(st.get("repeat_count", 1)),
                    comm_max_ranks_per_node=(
                        int(st["comm_max_ranks_per_node"])
                        if st.get("comm_max_ranks_per_node") is not None
                        else None
                    ),
                    independent_ptr_codegen=bool(st.get("independent_ptr_codegen", False)),
                    native_pointwise_loop=bool(st.get("native_pointwise_loop", False)),
                    primitive_ids=tuple(st.get("primitive_ids", ())),
                )
                for st in d["stages"]
            ]
            edges = [
                TensorEdge(
                    edge_id=ed["edge_id"],
                    src_stage_id=ed["src_stage_id"],
                    dst_stage_id=ed["dst_stage_id"],
                    indexed_axes=tuple(ed["indexed_axes"]),
                    elem_dtype=DType(ed["elem_dtype"]),
                    compressed_dtype=DType(ed["compressed_dtype"]) if ed.get("compressed_dtype") else None,
                    elements_per_point=float(ed.get("elements_per_point", 1.0)),
                    allowed_residences=tuple(ResidencePolicy(r) for r in ed.get("allowed_residences", [ResidencePolicy.REGISTER_RETAIN.value])),
                    consumer_layout=ed.get("consumer_layout"),
                    producer_layout=ed.get("producer_layout"),
                    accumulator_epilogue=bool(ed.get("accumulator_epilogue", False)),
                )
                for ed in d.get("edges", [])
            ]
            mul_cands = d.get("mul_dtype_candidates")
            acc_cands = d.get("acc_dtype_candidates")
            dags.append(
                AlgorithmicDAG(
                    dag_id=d["dag_id"],
                    name=d["name"],
                    description=d.get("description", ""),
                    axes=axes,
                    stages=stages,
                    edges=edges,
                    rewrite_note=d.get("rewrite_note", ""),
                    block_threads_candidates=tuple(int(x) for x in d.get("block_threads_candidates", [128, 256])),
                    group_m_candidates=tuple(int(x) for x in d.get("group_m_candidates", [1])),
                    pipeline_stages_candidates=tuple(int(x) for x in d.get("pipeline_stages_candidates", [1])),
                    wave_role_candidates=tuple(WaveRoleMode(x) for x in d.get("wave_role_candidates", [WaveRoleMode.SAME_WAVE.value])),
                    wait_policy_candidates=tuple(WaitPolicy(x) for x in d.get("wait_policy_candidates", [WaitPolicy.IMMEDIATE.value])),
                    comm_order_candidates=tuple(CommOrderPolicy(x) for x in d.get("comm_order_candidates", [CommOrderPolicy.SERIAL.value])),
                    comm_chunks_candidates=tuple(int(x) for x in d.get("comm_chunks_candidates", [1])),
                    movement_candidates=tuple(MovementEngine(x) for x in d.get("movement_candidates", [MovementEngine.LSU_SCALAR_VEC.value])),
                    vector_width_bytes_candidates=tuple(int(x) for x in d.get("vector_width_bytes_candidates", [16, 4])),
                    swizzle_candidates=tuple(SwizzleMode(x) for x in d.get("swizzle_candidates", [SwizzleMode.NONE.value])),
                    reduction_candidates=tuple(ReductionPolicy(x) for x in d.get("reduction_candidates", [ReductionPolicy.WAVE_SHUFFLE.value])),
                    split_k_candidates=tuple(int(x) for x in d.get("split_k_candidates", [1])),
                    mul_dtype_candidates=tuple(DType(x) for x in mul_cands) if mul_cands is not None else None,
                    acc_dtype_candidates=tuple(DType(x) for x in acc_cands) if acc_cands is not None else None,
                    use_fast_approx_trig_candidates=tuple(bool(x) for x in d.get("use_fast_approx_trig_candidates", [False])),
                    is_framework_baseline=bool(d.get("is_framework_baseline", False)),
                )
            )
        nc_raw = data.get("numerical_contract", {})
        nc = NumericalContract(
            min_mul_dtype=DType(nc_raw.get("min_mul_dtype", DType.FP16.value)),
            min_acc_dtype=DType(nc_raw.get("min_acc_dtype", DType.FP32.value)),
            require_exact_trig=bool(nc_raw.get("require_exact_trig", False)),
            require_bitwise_determinism=bool(nc_raw.get("require_bitwise_determinism", False)),
            consistency_scope=ConsistencyScope(nc_raw.get("consistency_scope", ConsistencyScope.GPU.value)),
            memory_order=MemoryOrder(nc_raw.get("memory_order", MemoryOrder.RELAXED.value)),
            requires_rdma_gpu_polling=bool(nc_raw.get("requires_rdma_gpu_polling", False)),
        )
        ds_raw = data.get("dynamic_stats", {})
        ds = DynamicStats(
            working_set_hot_bytes=float(ds_raw["working_set_hot_bytes"]) if ds_raw.get("working_set_hot_bytes") is not None else None,
            coalesced_sector_factor=float(ds_raw.get("coalesced_sector_factor", 1.0)),
            atomic_hot_collision_ratio=float(ds_raw.get("atomic_hot_collision_ratio", 0.0)),
            atomic_hot_buckets=int(ds_raw.get("atomic_hot_buckets", 1)),
            atomic_unique_buckets=int(ds_raw.get("atomic_unique_buckets", 65536)),
            sync_skew_ratio=float(ds_raw.get("sync_skew_ratio", 1.0)),
            value_domain=ValueDomain(ds_raw.get("value_domain", ValueDomain.NORMAL.value)),
        )
        return cls(
            op_id=data["op_id"],
            name=data["name"],
            domain=Domain(data["domain"]),
            difficulty=Difficulty(data["difficulty"]),
            config_id=data["config_id"],
            description=data.get("description", ""),
            tensors=tensors,
            candidate_dags=dags,
            numerical_contract=nc,
            dynamic_stats=ds,
            execution_mode=ExecutionMode(data.get("execution_mode", ExecutionMode.STANDALONE_EVENT.value)),
            power_mode=PowerStateMode(data.get("power_mode", PowerStateMode.SHORT_BURST.value)),
            allow_vendor_lib_Primitives=bool(data.get("allow_vendor_lib_Primitives", False)),
            tags=dict(data.get("tags", {})),
        )


# ==================== 5 维正交策略点与建模评估输出 ====================

@dataclass(frozen=True)
class StrategyPoint:
    """5 维正交实现策略点 sigma in T x P x Pi x A x R。"""
    dag_id: str
    # 1. 空间切分与块调度轴 T
    tile_sizes: Tuple[Tuple[str, int], ...]     # ((axis_name, tile_size), ...)
    block_threads: int                          # 每 Block 线程数 (64 的整数倍)
    group_m: int = 1                            # L2 分块发射分组宽度

    # 2. 中间态驻留与重算/重读轴 P
    edge_residences: Tuple[Tuple[str, ResidencePolicy], ...] = ()

    # 3. 时间流水与异构角色分工轴 Pi
    pipeline_stages: int = 1                    # 软件流水缓冲级数 S_pipe in {1, 2, 3}
    wave_role_mode: WaveRoleMode = WaveRoleMode.SAME_WAVE
    wait_policy: WaitPolicy = WaitPolicy.IMMEDIATE
    comm_order_policy: CommOrderPolicy = CommOrderPolicy.SERIAL
    comm_pipeline_chunks: int = 1

    # 4. 访存/搬运引擎、位宽与一致性修饰轴 A
    movement_engine: MovementEngine = MovementEngine.LSU_SCALAR_VEC
    vector_width_bytes: int = 16
    swizzle_mode: SwizzleMode = SwizzleMode.NONE
    alloc_storage_override: Optional[StorageSpace] = None
    mul_dtype: DType = DType.FP16
    acc_dtype: DType = DType.FP32
    use_fast_approx_trig: bool = False

    # 5. 归约与冲突收敛层级轴 R
    reduction_policy: ReductionPolicy = ReductionPolicy.WAVE_SHUFFLE
    split_k: int = 1
    # Consecutive K panels issued together between CTA waits when the lowering specifies this.
    # None leaves the existing abstract/compiled producer schedule in charge.
    panel_group_size: Optional[int] = None
    # A nonzero value maps one contiguous group in a logical row to each lane.
    # Consecutive groups pack into a 1-D CTA, including groups from adjacent rows.
    row_vector_elements: int = 0
    # Cartesian codegen maps each vector group in a tile to threadIdx.x.
    axis_vector_elements: int = 0
    # Flat packs may cross logical rows when all dense operands have identical physical order.
    linear_vector_elements: int = 0
    # One wave per output row and column stripe in a row-indexed table.
    gather_rows_per_cta: int = 0
    # Independent kernels in the same source graph need not share an axis tile.
    stage_tile_sizes: Tuple[Tuple[str, Tuple[Tuple[str, int], ...]], ...] = ()
    # One concrete strategy for each independently launched, on-chip-connected group.
    launch_strategies: Tuple[Tuple[Tuple[str, ...], "StrategyPoint"], ...] = ()
    # The accumulator storage type alone does not specify how K contributions are rounded.
    matrix_accumulation: str = "mma_carry"
    cta_k_groups: int = 1
    cta_k_segment_panels: int = 0

    def tile_dict(self) -> Dict[str, int]:
        return dict(self.tile_sizes)

    def for_stage(self, stage_id: str):
        for owners, point in self.launch_strategies:
            if stage_id in owners:
                local = point.for_stage(stage_id)
                return replace(local, dag_id=self.dag_id, edge_residences=self.edge_residences,
                               comm_order_policy=self.comm_order_policy, comm_pipeline_chunks=self.comm_pipeline_chunks)
        for owner, local in self.stage_tile_sizes:
            if owner == stage_id:
                tiles = self.tile_dict()
                tiles.update(local)
                return replace(self, tile_sizes=tuple(tiles.items()))
        return self

    def residence_dict(self) -> Dict[str, ResidencePolicy]:
        return dict(self.edge_residences)

    def short_summary(self) -> str:
        if self.launch_strategies:
            launches = []
            for stages, local in self.launch_strategies:
                tiles = ",".join(f"{name}={size}" for name, size in local.tile_sizes)
                launches.append(f"{'+'.join(stages)}({tiles}, {local.block_threads} threads, "
                                f"{local.movement_engine.value}, pipeline={local.pipeline_stages})")
            return f"[{self.dag_id}] " + " -> ".join(launches)
        tiles_str = ",".join(f"{k}={v}" for k, v in self.tile_sizes)
        res_str = ",".join(f"{k}:{v.value}" for k, v in self.edge_residences) or "no_edge"
        mapping = ""
        if self.linear_vector_elements:
            mapping = f"; linear_vector={self.linear_vector_elements}"
        elif self.row_vector_elements:
            mapping = f"; packed_row_vector={self.row_vector_elements}"
        elif self.axis_vector_elements:
            mapping = f"; tiled_row_vector={self.axis_vector_elements}"
        arithmetic = ""
        if self.matrix_accumulation != "mma_carry":
            arithmetic = f",dot={self.matrix_accumulation}"
            if self.cta_k_groups > 1:
                arithmetic += f",K-waves={self.cta_k_groups},segment={self.cta_k_segment_panels}"
        return (
            f"[{self.dag_id}] T({tiles_str}; thr={self.block_threads}; GM={self.group_m}{mapping}) | "
            f"P({res_str}) | Pi(s={self.pipeline_stages},{self.wave_role_mode.value},{self.wait_policy.value},"
            f"{self.comm_order_policy.value}:c{self.comm_pipeline_chunks}) | "
            f"A({self.movement_engine.value},vec={self.vector_width_bytes}B,swz={self.swizzle_mode.value},"
            f"mul={self.mul_dtype.value},acc={self.acc_dtype.value}) | "
            f"R({self.reduction_policy.value},split={self.split_k}{arithmetic})"
        )


@dataclass
class OccupancyMetrics:
    """硬约束与驻留度计算明细。"""
    grid_blocks: int
    blocks_per_cu_residency: int
    active_waves_per_cu: int
    residency_waves_on_busiest_cu: int
    max_blocks_on_busiest_cu: int
    cu_imbalance_factor: float          # ceil(G / N_CU) / (G / N_CU) >= 1.0
    active_cu_count: int                # min(G, N_CU)
    live_registers_per_thread: int
    allocated_registers_per_thread: int
    spill_bytes_per_thread: int
    shared_mem_bytes_per_block: int
    limiting_resource: str              # "registers" | "shared_memory" | "warps_per_cu" | "blocks_per_cu" | "grid_size"


@dataclass
class StageBreakdown:
    """单个子阶段或融合核组的白盒物理耗时分解。"""
    stage_id: str
    stage_name: str
    hbm_bytes: float
    l2_bytes: float
    smem_bytes: float
    spill_bytes: float
    effective_hbm_bw_gbs: float
    l2_hit_ratio: float
    mem_net_us: float
    comp_net_us: float
    atomic_net_us: float
    comm_net_us: float
    spill_penalty_us: float
    pipe_fill_drain_us: float
    launch_sync_us: float
    stage_total_us: float
    arithmetic_intensity_flop_per_byte: float
    dominant_compute_unit: str
    logical_flops: float = 0.0
    # Unpadded scalar work by unit. Floating MMA/ALU units count FLOPs,
    # other units count their own operations, including address and conversion work.
    work_by_unit: Dict[str, float] = field(default_factory=dict)
    comm_protocol: Optional[str] = None
    pointwise_issue: Optional[Dict[str, int]] = None
    pointwise_memory_issue: Optional[Dict[str, Any]] = None
    framework_dispatch: Optional[Dict[str, Any]] = None
    device_kernel_launches: Optional[int] = None
    matrix_loop: Optional[Dict[str, Any]] = None
    wave_reduction: Optional[Dict[str, Any]] = None
    row_lookup: Optional[Dict[str, Any]] = None
    prefix_scan: Optional[Dict[str, Any]] = None
    grid_blocks: Optional[int] = None
    active_compute_units: Optional[int] = None
    reduction_occupancy: Optional[Dict[str, int]] = None
    implementation_math_service: Optional[Dict[str, Any]] = None
    native_activity_envelope: Optional[Dict[str, Any]] = None


@dataclass
class BottleneckAttribution:
    """全局细粒度瓶颈归因与优化建议输出。"""
    primary_bottleneck: BottleneckCategory
    secondary_bottleneck: Optional[BottleneckCategory]
    category_share_pct: Dict[str, float]        # 各瓶颈类别占总耗时百分比（总和 100%）
    achieved_tflops: float
    achieved_hbm_bw_gbs: float
    compute_roofline_pct: float                 # 相对当前主计算单元峰值达成率 %
    memory_roofline_pct: float                  # 相对 HBM 峰值带宽达成率 %
    cu_occupancy_pct: float                     # 活跃线程束占硬件单 CU 32 Waves 上限比例 %
    actionable_directives: List[str]            # 面向底层内核研发的具体施工建议


@dataclass
class StrategyEvaluation:
    """单个合法候选策略 sigma 的完整评估结果。"""
    strategy: StrategyPoint
    predicted_latency_us: float
    naive_lower_bound_us: float                 # 对照项：未计入驻留断崖/溢出/共发射争用/拐点的松散物理下界
    occupancy: OccupancyMetrics
    stage_breakdowns: List[StageBreakdown]
    attribution: BottleneckAttribution


@dataclass
class PrunedStrategyRecord:
    """被条件 1 硬约束淘汰的非法策略记录。"""
    strategy_summary: str
    violation_code: str
    violation_detail: str


@dataclass
class ModelingReport:
    """平台最终统一输出报告。"""
    op_id: str
    op_name: str
    config_id: str
    domain: str
    difficulty: str
    profile_id: str
    total_candidates_generated: int
    valid_candidates_evaluated: int
    pruned_candidates_count: int

    optimal_latency_us: float
    optimal_strategy: StrategyEvaluation
    top_k_equivalent_cluster: List[StrategyEvaluation]  # 耗时相差 <= 5% 的等价最优策略簇
    best_per_dag_comparison: Dict[str, float]           # 各候选算法 DAG 的各自最优耗时对比 (dag_id -> us)
    naive_lb_selected_eval: Optional[StrategyEvaluation]  # 松散下界误选出的策略在真实方程下的表现（验证防反转）
    pruned_samples: List[PrunedStrategyRecord] = field(default_factory=list)
    unfused_reference_latency_us: Optional[float] = None  # 未融合逐阶段参考路径预测耗时（用于对齐 PyTorch 参考实测并量化融合收益）
    unfused_reference_eval: Optional[StrategyEvaluation] = None
    launch_search_us: Dict[str, float] = field(default_factory=dict)
    best_per_dag_points: Dict[str, StrategyPoint] = field(default_factory=dict)
    numerical_candidates: List[dict] = field(default_factory=list)
    best_matrix_arithmetic: Dict[str, StrategyEvaluation] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
