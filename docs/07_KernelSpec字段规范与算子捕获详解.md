# KernelSpec字段规范与全路径物理算子捕获详解

> 配套投屏展示文档：[08_国产卡离线性能建模与跨卡横评_展示版.md](./08_国产卡离线性能建模与跨卡横评_展示版.md)  
> 配套逐字讲稿文档：[08_国产卡离线性能建模与跨卡横评_逐字讲稿版.md](./08_国产卡离线性能建模与跨卡横评_逐字讲稿版.md)

这篇文档专门拆解性能建模平台的核心输入规格`KernelSpec`：先说明它对应项目里的哪些源码文件，再逐层讲清楚每一个核心字段具体填什么、为什么离线建模少掉任何一个字段都会把策略或耗时算错，最后给出线上框架与推理引擎里六类物理Kernel无遗漏截留还原成`KernelSpec`的实现路径与完整JSON实例。

---

## 一、源码文件映射与整体结构

`KernelSpec`的数据定义、枚举约束与自动捕获逻辑分布在四个模块目录中：

- [perf_modeler/schemas/kernel_schema.py](../perf_modeler/schemas/kernel_schema.py)：定义顶层`KernelSpec`及内部嵌套的`TensorContract`、`AlgorithmicDAG`、`AxisSpec`、`StageNode`、`StageOpCounts`、`TensorAccessSpec`、`TensorEdge`、`NumericalContract`、`DynamicStats`数据结构与JSON序列化接口。
- [perf_modeler/schemas/types.py](../perf_modeler/schemas/types.py)：定义数据类型`DType`、物理存储空间`StorageSpace`、子阶段原语类型`StageKind`、计时口径`ExecutionMode`以及五维正交调度空间的全部枚举值。
- [perf_modeler/extractor/pytorch_extractor.py](../perf_modeler/extractor/pytorch_extractor.py)与同目录下的`symbolic_tensor.py`、`dag_builder.py`、`paged_kv.py`、`routed_experts.py`：面向事前算子开发场景，通过符号追踪或`__torch_function__`拦截，把10到40行PyTorch参考函数与输入规格转成多候选图`KernelSpec`。
- [perf_modeler/validation/vllm_engine_adapter.py](../perf_modeler/validation/vllm_engine_adapter.py)与[qwen_inference_model.py](../perf_modeler/validation/qwen_inference_model.py)：面向整网推理引擎评估场景，在PyTorch算子派发、静态图录图、TorchInductor编译启动以及Paged KV调度器元数据层截获全量物理Kernel并还原为`KernelSpec`。

一个完整的`KernelSpec`由五块核心信息构成：

1. 输入输出张量物理契约`tensors`
2. 候选算法计算图列表`candidate_dags`
3. 数值精度与内存一致性硬契约`numerical_contract`
4. 运行期动态不规则数据分布`dynamic_stats`
5. 硬件执行与计时包络口径`execution_mode`与`power_mode`

---

## 二、逐层字段详解：填什么、为什么一定需要

### 2.1 张量物理契约`TensorContract`

很多粗略的性能估算只记录张量的`shape`和`dtype`，但在真实GPU上，两块`shape`和`dtype`完全一致的张量，仅仅因为是从大矩阵切出来的非连续视图或者首地址偏移了几个字节，实测耗时就能差出几倍，甚至触发硬件地址越界报错。因此每个输入、权重、工作区和输出张量都必须记录以下字段：

| 字段名 | 具体内容与取值示例 | 为什么离线建模一定需要这个字段 |
| :--- | :--- | :--- |
| `name`/`role` | 张量标识与角色，取`input`、`weight`、`output`、`inout`或`workspace` | 区分只读输入、可跨请求复用的静态权重、原地读改写张量以及跨阶段临时缓冲，直接决定HBM读写方向与L2驻留判断 |
| `shape` | 逻辑维度整数数组，如`[416,8192]`或`[2,32,1024,128]` | 决定问题总迭代体积、逻辑字节容量以及二维分块的边界尾块裁剪比例 |
| `dtype` | 精确数据类型，覆盖`int4`、`fp8_e4m3`、`int8`、`fp16`、`bf16`、`tf32`、`fp32`、`int64`、`fp64` | 决定每元素精确字节数如`int4`占0.5字节，同时配合`NumericalContract`校验低比特输入是否必须在片上追加`cvt`反量化指令 |
| `storage` | 物理存储与一致性空间，取`hbm_default`、`hbm_finegrained`、`l2_hot`、`peer_hbm`或`host_pinned` | 在沐曦C550上跨机RDMA设备端常驻轮询若用默认的`hbm_default`即`mcMalloc`会100%死锁，必须显式标记`hbm_finegrained`；同流紧邻小算子产出的中间张量标为`l2_hot`才能算准流内热L2带宽而非冷HBM带宽 |
| `layout` | 内存排布语义，如`row_major`、`col_major`、`nhwc`、`paged_kv`、`csr`、`jagged` | 决定最内层连续轴方向与分页页表或稀疏索引的间接寻址方式 |
| `alignment_bytes` | 张量首地址相对字节边界的对齐模数，如`128`、`32`、`16`、`4`、`2` | 若首地址只按4字节对齐却发16B向量加载，硬件要么报地址未对齐异常如C600小于4B错位直接报错退出，要么每次请求跨128B缓存行分裂成两笔事务，在P800上偏离32B边界带宽直接下跌61% |
| `stride_elements` | 最内层相邻逻辑元素在物理显存里的元素间距，`1`代表连续 | 一旦大于1就代表跨步读写，每次搬回128B缓存行只用上其中一部分有效字节，有效带宽按扇区分裂比折算 |
| `physical_strides` | 完整多维物理步幅数组，如QKV合并输出切片后的`[6144,1]`或零步幅广播`[0,1]` | 框架里大量`slice`、`transpose`、`expand`不拷贝内存只改步幅；不记真实`physical_strides`就会把跨步切片误当成紧凑连续访存，或者把零步幅广播误算成重复读整张大表 |

### 2.2 候选算法计算图`AlgorithmicDAG`

同一个算子往往存在不止一种算法物化路线，比如因果注意力既可以走FlashAttention在线重缩放免物化图，也可以走显式物化分数矩阵图；大词表交叉熵既可以分块在线合并LSE，也可以全量物化Logits。`candidate_dags`允许放进1到多张不等价计算图同台对比，每张图包含四类结构字段：

#### 1. 问题迭代轴`AxisSpec`
- `name`与`extent`：轴名如`M`、`N`、`K`、`Rows`、`Cols`、`S_kv`、`E`及其真实逻辑长度。
- `role`：取`parallel`、`reduction`、`batch`、`spatial`、`channel`或`expert`。并行轴可以直接切给不同线程块独立写回；归约轴一旦跨线程块切分，就必须引入`Split-K`二阶段合并核或者全局原子累加。
- `tile_candidates`与`grid_parallel`：允许枚举的分块大小集合，以及该轴是否映射到`blockIdx`网格并行。

#### 2. 逻辑子阶段节点`StageNode`与原语计数`StageOpCounts`
- `stage_id`、`name`与`kind`：`stage_id`与`name`为反序列化必填的子阶段唯一ID及可读名称；`kind`为子阶段所属的底层执行原语类别，统一收敛为8种标准原语：`mma_loop`、`simt_loop`、`reduction_loop`、`prefix_scan`、`gather_scatter`、`collective_comm`、`p2p_rdma`、`dma_copy`。求解器只认原语类别与读写投影，不看算子名称。
- `active_axes`与`reduction_axes`：当前子阶段遍历哪些轴、归约哪些轴。比如MoE算子里特征维在矩阵乘阶段是归约轴，到了末尾门控合并写回阶段自动反转为并行输出轴。
- `op_counts.per_iter_ops`：每个迭代体积点在各硬件计算单元上触发的基础指令数，键名对齐硬件档案单元名，如`mma_f16`、`mma_bf16`、`vfma_f32`、`vfma_f16x2`、`ialu_u32`、`imad_u32`、`sfu_exp2`、`sfu_rsqrt`、`cvt`、`shfl`。
- `op_counts.tile_rescaling_unit/axis/ops_per_step`：刻画随归约分块大小动态变化的附加指令数。例如FlashAttention每走完一块`BK`键向量就要对累加器做一次在线重缩放乘法，块切得越细重缩放次数越多，单独记录该项才能防止搜索引擎偏向切极小块。
- `comm_primitive/comm_world_size/comm_Payload_bytes/overlapped_with_stage_id`：涉及机内P2P、集合通信或跨机RoCE单边读写时，记录参与卡数、单卡载荷字节数以及允许与哪个计算阶段做双流并发重叠。

#### 3. 参数化张量访存投影`TensorAccessSpec`
- `tensor_name`、`access_mode`与`indexed_axes`：`access_mode`取`read`、`write`、`read_write`、`atomic_add`或`atomic_cas`。
- 求解器直接根据`indexed_axes`推导数据复用倍数：比如矩阵乘里权重`B`只索引`K`与`N`而不含`M`，当线程块分块取`BM=128`时，搬进片上的一块`B`天然被128行共享复用，跨线程块按`GROUP_M=8`二维分组派发时又能据此算出它在L2缓存里的重访距离。
- `halo_pad_per_tile`、`is_indirect_gather`、`can_stage_in_smem`、`repeatable_on_reread`、`grouped_axes`：分别刻画卷积滑窗边缘多读宽度、是否间接随机寻址、能否放进Shared、选`REREAD_SOURCE`时是否重读源张量，以及分组量化缩放因子按`K/128`整除寻址的比例关系。

#### 4. 阶段间中间张量有向边`TensorEdge`
- `src_stage_id`、`dst_stage_id`、`indexed_axes`、`elem_dtype`、`compressed_dtype`与`allowed_residences`。
- 连接上下游子阶段，明确这条中间数据边允许尝试哪些驻留方式：常驻寄存器`register_retain`、片上标准分块`smem_tile`、片上低比特压缩态`smem_compressed`、丢弃重读`reread_source`、在线递推`recompute_online`，或者写回全局显存`materialize_global`。

### 2.3 数值精度与一致性硬契约`NumericalContract`

如果不加正确性硬约束，搜索引擎为了追求低耗时一定会倾向选最低精度、快速近似函数和弱内存序，导致输出失真或运行死锁：

- `min_mul_dtype`与`min_acc_dtype`：允许的最低乘法精度与累加器精度，防止需要FP32累加的大内积被降成半精度截断，或在C550这种无原生FP8矩阵指令的卡上误选非法通路。
- `require_exact_trig`：长上下文RoPE位置编码在大角度输入下若用快速近似`__sinf/__cosf`，C550实测最大绝对误差高达0.0746，开启此项或值域标为`large_angle`时剪枝器自动禁用快速近似开关。
- `require_bitwise_determinism`：训练回放或对齐评测要求逐位确定性时，剪除并发顺序不确定的全局原子累加方案，强制走`split_k_deterministic`或`row_exclusive_gather`。
- `consistency_scope`、`memory_order`与`requires_rdma_gpu_polling`：锁定内存可见性作用域`cta`、`gpu`、`sys`与跨机网卡轮询标记，决定栅栏开销及是否强制校验细粒度一致性显存。

### 2.4 运行期动态不规则分布`DynamicStats`

搜推查表、MoE动态路由、变长Paged Attention的耗时高度依赖输入分布，离线横评通过五个业务分位统计量锁定动态特征：

- `working_set_hot_bytes`：覆盖90%访问的热工作集字节数。搜推Embedding整表虽有几十GB，但90%请求集中在几MB热词上，L2命中率由热工作集决定。
- `coalesced_sector_factor`：单Wave间接寻址平均扇区分裂倍数`L_sector>=1.0`。连续对齐访问为1.0，离散随机Gather每线程抓取不同缓存行时该值升高并折减有效带宽。
- `atomic_hot_collision_ratio`、`atomic_hot_buckets`、`atomic_unique_buckets`：刻画原子写回有多少比例集中在少数热点桶上，结合全片16个独立L2原子Bank查冲突退化曲线。
- `sync_skew_ratio`：同步域内最忙分块与平均负载的比值`rho_skew>=1.0`，刻画MoE不同expert分到token数不均带来的尾块等待。
- `value_domain`：标记常规值域`normal`、大角度`large_angle`或次正规数`subnormal`。

### 2.5 执行与计时包络口径`ExecutionMode`

同一个算子单独用Event包住测量，和放进连续异步流或静态图重放里执行，固定启动开销相差好几倍。`execution_mode`显式区分四档口径：

- `standalone_event`：单算子冷态独立Event评测，在C550上包含`12.58µs`冷流水与同步包络；
- `standalone_graph`：单算子独立图重放口径；
- `stream_amortized`：连续流式异步下发口径，单核硬件队列切换`3.61µs`；
- `graph_replay`：大图内节点稳态重放口径，设备端节点最小切换间隔`2.16µs`。

---

## 三、全路径物理算子捕获：如何把线上跑的每一颗Kernel无遗漏还原成`KernelSpec`

![全路径物理Kernel无遗漏捕获还原为KernelSpec架构图](./figures/talk_fig08_kernelspec_capture_arch.png)

在PyTorch、TorchInductor或vLLM推理引擎里，算子下发路径差异很大。为了做到全网物理Kernel零遗漏还原，我们在CPU往GPU派发任务的不同层级分别设置了截留入口：

1. **常规Eager算子与自定义C++算子走Dispatch层截留**：挂载`TorchDispatchMode`拦截底层算子派发，先过滤掉`view`、`reshape`、`slice`、`transpose`、`permute`、`expand`、`as_strided`这类只改Tensor头部步幅、不触发GPU核执行的视图操作；对其余真正触发设备执行的算子，实时读取每个真实Tensor的`shape`、`dtype`、`data_ptr()%128`首地址对齐字节数以及完整`stride`物理步幅写入`TensorContract`。
2. **开启`CUDAGraph`或`ACLGraph`的静态图节点走录图期截留**：推理进入Decode稳态后通常开启静态图重放，CPU每步只下发一次`mcGraphLaunch`，里面包含几百个物理Kernel。`GraphCaptureShapeRecorder`直接深入引擎预热的录图阶段Graph Capture开启拦截，按Batch分桶逐节点记录整张图里所有算子的真实形状与步幅；面对离线已有Kineto轨迹的场景，还支持用首步非图化主干的36层算子拓扑与图重放Grid尺寸一对一配准还原，自动归并Split-KV和Split-K拆出的父子核。
3. **`torch.compile`与`TorchInductor`生成的融合Triton核走编译启动双钩子**：开启`torch.compile`后，零碎的RMSNorm、残差加、SiLU乘法会被融合成动态生成的`triton_poi_fused_*`逐点核与`triton_red_fused_*`归约核。我们在`triton.runtime.CachingAutotuner.run`与`JITFunction.run`挂钩，捕获传入Triton核的真实张量指针、步幅与启动Grid，同时静态解析生成的Triton源码循环结构，识别它是单遍读写还是双循环重读、是否启用逐操作数独立指针向量化，自动转成带真实访存趟数与原语计数的`StageNode`。
4. **Paged KV缓存与混批动态有效长度走调度器元数据联合还原**：连续批处理与Chunked Prefill混批步中，KV缓存张量外层`shape`永远是预分配的整块物理页池大小，图重放里Query行数也是补齐后的桶尺寸，只看外层形状会把注意力计算量高估十倍以上。捕获器在拦截注意力与写缓存核的同时，联合读取调度器的`q_lens`、`kv_lens`、`block_table`与`slot_mapping`，把混批请求拆成真实的Prefill段与Decode段，还原每条序列实际扫过的有效KV页数、跨步切片步幅以及短上下文下Split-KV空分片的提前退出行为。
5. **FlashAttention、Grouped-GEMM等重型手工算子走白盒模板枚举映射**：引擎里手写的重型定制算子数量很少且结构固定，主要是变长FlashAttention、Decode阶段的Paged Split-KV Attention、MoE路由TopK与Grouped-GEMM。对这几类算子直接预置参数化多阶段DAG模板，拦截到头数、GQA分组比、头维度、块大小与有效序列长后直接填入生成`KernelSpec`。
6. **闭源厂商库算子如`mcBLAS`、`cuBLAS`、`MCCL`走符号逆向与设备ELF反汇编**：第一条路径是拦截CPU端矩阵乘`M,N,K,transA,transB,ldA,ldB,ldC`与通信载荷参数，结合Kineto暴露的核符号串如`mcblas__Mck_hgemm_nn_256x128x64_4m1n4k_256t`和64KiB片上BSM上限，反推出内部实际选用的`BM=256,BN=128,BK=64`、`256`线程与流水配置，通信核则按符号与字节数区分`LL`低延迟协议与`Simple`大块协议；第二条路径针对混淆剥离了符号名的闭源库，直接抽取设备端ELF二进制段做机器码反汇编，比如在沐曦上用`llvm-objdump`或对海光DCU闭源库做ISA反汇编，静态统计循环体内的矩阵乘指令数、向量加载位宽、共享内存分配量与最高寄存器编号，同样能把闭源核还原成白盒物理参数。

依靠这六条路径，平台在沐曦C550上跑vLLM编译态`Qwen3-8B`长上下文共`69,987`次逻辑调用与双卡`TP=2`的`Qwen3-32B`全部`243,862`个物理Kernel时，实现了100%物理Kernel全量还原，漏映射核数量为0。

---

## 四、真实`KernelSpec`完整JSON实例

下面给出`Fused Residual Add + RMSNorm`在`[416,8192]`FP32配置下的真实`KernelSpec`JSON文件，直观对应前面介绍的张量物理契约、双阶段计算图、跨阶段数据边`mid_row`与数值硬契约：

```json
{
  "op_id": "llm_s02_fused_add_rmsnorm",
  "name": "Fused Residual Add + RMSNorm",
  "domain": "llm_inference",
  "difficulty": "simple",
  "config_id": "cfg12_416x8192_fp32",
  "tensors": [
    {
      "name": "X",
      "shape": [416, 8192],
      "dtype": "fp32",
      "role": "input",
      "storage": "hbm_default",
      "layout": "row_major",
      "alignment_bytes": 128,
      "stride_elements": 1,
      "physical_strides": null
    },
    {
      "name": "Residual",
      "shape": [416, 8192],
      "dtype": "fp32",
      "role": "input",
      "storage": "hbm_default",
      "layout": "row_major",
      "alignment_bytes": 128,
      "stride_elements": 1,
      "physical_strides": null
    },
    {
      "name": "ResOut",
      "shape": [416, 8192],
      "dtype": "fp32",
      "role": "output",
      "storage": "hbm_default",
      "layout": "row_major",
      "alignment_bytes": 128,
      "stride_elements": 1,
      "physical_strides": null
    },
    {
      "name": "Gamma",
      "shape": [8192],
      "dtype": "fp32",
      "role": "weight",
      "storage": "hbm_default",
      "layout": "row_major",
      "alignment_bytes": 128,
      "stride_elements": 1,
      "physical_strides": null
    },
    {
      "name": "Out",
      "shape": [416, 8192],
      "dtype": "fp32",
      "role": "output",
      "storage": "hbm_default",
      "layout": "row_major",
      "alignment_bytes": 128,
      "stride_elements": 1,
      "physical_strides": null
    }
  ],
  "candidate_dags": [
    {
      "dag_id": "two_pass_reduce_norm",
      "name": "Fused Residual Add + RMSNorm Reduction Graph",
      "axes": [
        {"name": "Rows", "extent": 416, "role": "parallel", "tile_candidates": [1, 2], "grid_parallel": true},
        {"name": "Cols", "extent": 8192, "role": "reduction", "tile_candidates": [8192], "grid_parallel": true}
      ],
      "stages": [
        {
          "stage_id": "reduce_stats",
          "name": "Reduction Statistics Pass",
          "kind": "reduction_loop",
          "active_axes": ["Rows", "Cols"],
          "op_counts": {"per_iter_ops": {"vfma_f32": 3.0}},
          "accesses": [
            {"tensor_name": "X", "access_mode": "read", "indexed_axes": ["Rows", "Cols"], "repeatable_on_reread": true},
            {"tensor_name": "Residual", "access_mode": "read", "indexed_axes": ["Rows", "Cols"], "repeatable_on_reread": true}
          ]
        },
        {
          "stage_id": "apply_norm",
          "name": "Normalize & Epilogue Write",
          "kind": "simt_loop",
          "active_axes": ["Rows", "Cols"],
          "op_counts": {"per_iter_ops": {"vfma_f32": 2.0, "sfu_rsqrt": 0.0001220703125}},
          "accesses": [
            {"tensor_name": "Out", "access_mode": "write", "indexed_axes": ["Rows", "Cols"]},
            {"tensor_name": "ResOut", "access_mode": "write", "indexed_axes": ["Rows", "Cols"]},
            {"tensor_name": "Gamma", "access_mode": "read", "indexed_axes": ["Cols"]}
          ]
        }
      ],
      "edges": [
        {
          "edge_id": "mid_row",
          "src_stage_id": "reduce_stats",
          "dst_stage_id": "apply_norm",
          "indexed_axes": ["Rows", "Cols"],
          "elem_dtype": "fp32",
          "allowed_residences": ["register_retain", "reread_source", "materialize_global"]
        }
      ],
      "block_threads_candidates": [128, 256, 512],
      "vector_width_bytes_candidates": [16, 8, 4],
      "reduction_candidates": ["wave_shuffle", "split_k_deterministic"],
      "split_k_candidates": [1, 2, 4, 8]
    }
  ],
  "numerical_contract": {
    "min_mul_dtype": "fp32",
    "min_acc_dtype": "fp32",
    "require_exact_trig": false,
    "require_bitwise_determinism": false,
    "consistency_scope": "gpu",
    "memory_order": "relaxed",
    "requires_rdma_gpu_polling": false
  },
  "dynamic_stats": {
    "working_set_hot_bytes": null,
    "coalesced_sector_factor": 1.0,
    "atomic_hot_collision_ratio": 0.0,
    "atomic_hot_buckets": 1,
    "atomic_unique_buckets": 65536,
    "sync_skew_ratio": 1.0,
    "value_domain": "normal"
  },
  "execution_mode": "standalone_event",
  "power_mode": "short_burst"
}
```
