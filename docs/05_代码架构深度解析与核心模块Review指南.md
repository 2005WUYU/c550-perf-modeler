# 05. 代码架构深度解析与核心模块 Review 指南

> 本文档面向对代码库进行深层次 Architecture / Implementation Review 的工程评审者，按代码真实分层与数据流组织，逐层说明模块边界、关键符号、不变量（Invariants）、已知技术债以及工程质量门禁。本文档与 [03_C550性能建模与寻优平台架构与推导规范.md](03_C550性能建模与寻优平台架构与推导规范.md)（物理公式与理论规范）和 [04_算子性能建模与策略寻优讲解主线.md](04_算子性能建模与策略寻优讲解主线.md)（讲解主线）配合阅读。

---

## 1. 仓库全景、工程边界与本次模块化整理总览

### 1.1 仓库顶层结构

本仓库采用零第三方运行时依赖的 Python 3.9+ 核心建模包（`perf_modeler/`），配合 C++17 / CUDA / MACA 底层微基准套件（`include/` + `probes/` + `fitters/` + `c550_supplement_probes/`），以及基于真实 vLLM 算子池与 24 卡实测轮次的验证脚本集（`scripts/`）。工程元数据与忽略规则分别由 [pyproject.toml](../pyproject.toml) 与 [.gitignore](../.gitignore) 管理。

| 目录 / 文件 | 职责定位 | Git 追踪策略 |
| :--- | :--- | :--- |
| [perf_modeler/](../perf_modeler) | 单算子白盒性能建模、策略寻优、提取器、验证适配器与 WebUI 主干包 | 全部追踪 |
| [profiles/](../profiles) | 第 0~5 模块微探针原始数据、`c550_xcore1002_profile.json`、`c550_measured_profile.json`、`c550_operator_profile.json` 及三节点补测记录（已脱敏为 `c550-node-{0,1,2}`） | 全部追踪 |
| [docs/](../docs) | 硬件测量规范（`01`）、实测报告（`02`）、平台理论规范（`03`）、讲解主线（`04`）、代码架构与 Review 指南（`05`）及集群测量记录 | 全部追踪 |
| [scripts/](../scripts) | **84 个**当前活跃或被单测、构建、推理捕获及 vLLM 算子池评测直接依赖的脚本与核源码（索引见 [scripts/README.md](../scripts/README.md)） | 全部追踪 |
| [scripts/archive/](../scripts/archive) | **366 个**历史实验脚本、早期校准与辅助排查代码归档 | 全部追踪（历史溯源） |
| [c550_supplement_probes/](../c550_supplement_probes) | 三节点 24 卡原生补充微探针 `.cu` 源码、`report_supplement.py` 与 ISA 核对规则 | 全部追踪 |
| `include/` / `probes/` / `fitters/` / `runner/` / `modeler/` | 模块化 C++17 GPU 校准器源码（支持 `sm_90a` / `sm_80` / `xcore1002`）、白盒拟合器与 H200 / C550 HAL | 全部追踪 |
| [examples/](../examples) | 面向 `extract-spec` / `evaluate-op` 的标准 PyTorch 参考算子函数示例 | 全部追踪 |
| `build/` / `work/` / `uni3sim/` / `h200_gpu_perf_calibrator.tar.gz` | 本机实测输出、vLLM 捕获包与第三方外部仿真器目录 | `.gitignore` 排除 |

### 1.2 核心热点模块拆分前后对照

针对单算子主干中最臃肿的 4 个热点文件实施职责拆分，在** 8 个代表性回归契约逐位零漂移（`0.000 µs`）**且**全部公开导入路径向后兼容**的前提下完成解耦：

| 原热点模块 | 拆分前规模 | 拆分后结构与职责归属 | 工程收益 |
| :--- | :---: | :--- | :--- |
| [webui.py](../perf_modeler/webui.py) | 2,303 行（混杂内嵌 HTML/CSS/JS） | `webui.py`（706 行，HTTP 路由与 API 分发） + [workbench.html](../perf_modeler/operator_timeline/workbench.html)（1,603 行静态页面） | 前后端彻底分离；静态资源按路径直接加载，HTTP 服务逻辑一目了然 |
| [memory_model.py](../perf_modeler/core/memory_model.py) | 1,541 行（流量统计与带宽延迟耦合） | [memory_traffic.py](../perf_modeler/core/memory_traffic.py)（947 行：`StageTrafficStats`、`compute_stage_traffic`、`tensor_row_stride_align_bytes`） + `memory_model.py`（672 行：`evaluate_memory_subsystem_duration` 与 LUT 查询） | 将 `constraint_pruner.py` 的导入改为指向 `memory_traffic.py`，永久消除 `memory_model <-> constraint_pruner -> tiled_transpose -> prefix_scan -> memory_model` 的潜在循环导入环 |
| [cost_estimator.py](../perf_modeler/core/cost_estimator.py) | 1,214 行（顶层合成与特化单核服务混杂） | `cost_estimator.py`（1,085 行：`evaluate_strategy_cost` 主循环与启动包络） + [specialized_stage_services.py](../perf_modeler/core/specialized_stage_services.py)（285 行：`apply_attention_stage_service` 与 `apply_specialized_dag_service`） | 注意力在线服务与特殊算法图分发独立成单职责模块，避免 `cost_estimator.py` 引入过深嵌套 |
| [pytorch_extractor.py](../perf_modeler/extractor/pytorch_extractor.py) | 3,468 行（张量代数、运行时分发、图综合与入口混写） | 4 个严格无环模块：`symbolic_tensor.py`（928 行） -> `symbolic_runtime.py`（907 行） -> `dag_builder.py`（1,339 行） -> `pytorch_extractor.py`（431 行） | 从单文件巨石变为严格单向拓扑；通过回调注册 hook 切断 `TracerTensor.__torch_function__` 与符号运行时的双向导入 |

---

## 2. 七层模块拓扑与依赖方向约束

通过 AST 静态扫描 `perf_modeler/` 全部 Python 模块，系统内部保持严格的七层单向依赖架构，核心约束是 **底层的契约层（`schemas`）与物理引擎层（`core`）绝不允许反向依赖具体算子目录（`catalog`）或后端验证数据（`validation`）**。

```mermaid
flowchart TD
    Root["_root 入口与展示层\ncli / operator_entry / webui\nvllm_audit_view / vllm_contract_evidence / vllm_pool_view"]
    Ext["extractor/ 前端符号提取层\n4 核心模块 + 11 特化模式识别"]
    Val["validation/ 端到端与盲测验证层\nmodule6 / qwen / vllm_adapter / uni3sim_bridge"]
    Harness["c550_harness/ 真机执行与采集层\ndistributed_runner / maca_capture / pmu / roce"]
    Core["core/ 物理求解与寻优引擎层\n54 个无 op_id 硬编码的纯物理模块"]
    Calib["calibration/ 微探针拟合与校准层\nfitter / supplement / math_library"]
    Cat["catalog/ 90×20 标准测试集目录层\nllm_ops / rec_ops / aigc_ops / templates"]
    Schemas["schemas/ 数据契约与枚举基准层\ntypes / kernel_schema / profile_schema"]

    Root --> Ext
    Root --> Core
    Root --> Cat
    Root --> Calib
    Root --> Val
    Root --> Harness
    Root --> Schemas

    Ext --> Core
    Ext --> Schemas

    Val --> Root
    Val --> Core
    Val --> Schemas

    Harness --> Cat
    Harness --> Core
    Harness --> Val
    Harness --> Schemas

    Core --> Calib
    Core --> Schemas

    Calib --> Harness
    Calib --> Schemas

    Cat --> Schemas
```

> [!IMPORTANT]
> **评审重点：跨层例外与断环机制**
> 1. `core` -> `calibration`：目前仅有 [cost_estimator.py](../perf_modeler/core/cost_estimator.py) 在估算数学函数库（如 `tanh`）实现开销时调用 [math_library.py](../perf_modeler/calibration/math_library.py) 中的 `implementation_math_service`。
> 2. `calibration` -> `c550_harness`：[math_library.py](../perf_modeler/calibration/math_library.py) 在解析算子执行轨迹时延迟导入 `c550_harness.operator_trace`。
> 3. **包内断环设计**：
>    - 在 `extractor/` 中，[symbolic_tensor.py](../perf_modeler/extractor/symbolic_tensor.py) 定义了模块级 `_TORCH_OP_DISPATCHER` 与 `register_torch_op_dispatcher()`，而 [symbolic_runtime.py](../perf_modeler/extractor/symbolic_runtime.py) 在导入时向其注册 `_dispatch_symbolic_torch_op`，确保了 `symbolic_tensor` 不依赖 `symbolic_runtime`。
>    - 在 `core/` 中，将 `tensor_row_stride_align_bytes` 下沉至 [memory_traffic.py](../perf_modeler/core/memory_traffic.py)，[constraint_pruner.py](../perf_modeler/core/constraint_pruner.py) 只依赖 `memory_traffic.py` 而不反向导入 [memory_model.py](../perf_modeler/core/memory_model.py)。

---

## 3. 契约层（`schemas/`）与硬件校准档案（`calibration/` + `profiles/`）

### 3.1 `schemas/` 三层核心数据结构

- **[types.py](../perf_modeler/schemas/types.py)**（273 行）：定义平台全部基础枚举。涵盖领域与难度（`Domain`、`Difficulty`）、数据类型及其精密度序关系（`DType` 含 `precision_rank`、`is_floating`）、存储空间与物理排布（`StorageSpace`、`MemoryLayout`）、轴角色（`AxisRole`）、执行与同步语义（`StageKind`、`ExecutionMode`、`MovementEngine`、`ReductionPolicy`、`ResidencePolicy`、`WaitPolicy`、`CommOrderPolicy`）以及 12 类性能瓶颈分类（`BottleneckCategory`）。
- **[kernel_schema.py](../perf_modeler/schemas/kernel_schema.py)**（713 行）：定义算子与寻优输出的标准 JSON / Dataclass 契约。
  - **计算图与张量**：`TensorContract`（精确记录 `shape`、`physical_strides`、`alignment_bytes`、`storage_space`、`layout`）、`AxisSpec`、`TensorAccessSpec`、`StageOpCounts`、`StageNode`（含依赖的片上/片外 `TensorEdge`）、`AlgorithmicDAG`（支持从计算图中按 stage 重建归约轴与并行轴语义）。
  - **算子总入口与结果**：`KernelSpec`（打包候选 `candidate_dags`、`DynamicStats`、`NumericalContract`、`tags` 扩展语义）与 `ModelingReport`（包含最优策略预测耗时 `optimal_latency_us`、`optimal_strategy`、未融合参考耗时 `unfused_reference_latency_us`、Top-K 等价策略簇 `top_k_equivalent_cluster`、各 DAG 横向竞标表 `best_per_dag_comparison`、被剪枝策略记录 `PrunedStrategyRecord` 与细粒度瓶颈归因 `BottleneckAttribution`）。
- **[profile_schema.py](../perf_modeler/schemas/profile_schema.py)**（340 行）：定义硬件校准档案 `HardwareProfile` 及序列化接口 `HardwareProfile.load_json()` / `save_json()`。
  - 按物理域拆分为 6 个子结构：`QuotaAndCapabilities`（CU 数量、Wave 大小、寄存器总量/块、Shared Memory 上限等）、`ComputeSubsystemProfile`（各类计算单元 `UnitSpec` 含突发峰值 `peak_rate_tops_burst`、持续热稳峰值 `peak_rate_tops_sustained`、共发射系数矩阵及 `matrix_load_issue` 算术程序表）、`MemorySubsystemProfile`（HBM/L2/Shared 带宽阶梯表、对齐保持率及跨步保持率 LUT）、`MovementSubsystemProfile`、`InterconnectRdmaProfile` 与 `ConsistencyAtomicsProfile`。
  - 严格保留可审计溯源字段：`fitted_records`（记录每个硬件参数的最小二乘拟合误差 `fit_mape_pct` 与源探针列表 `source_probes`）及三节点补测快照 `supplement`。

### 3.2 零泄漏硬件参数拟合链路（`calibration/` + `profiles/`）

1. **纯净微探针库**（[c550_raw_microprobes.py](../perf_modeler/calibration/c550_raw_microprobes.py)，324 行）：仅收录硬件基准第 0~5 模块及基础板卡常量，单测强制审计该文件不得包含第 6 模块及任何标准目录算子实测真值。
2. **白盒物理参数拟合**（[fitter.py](../perf_modeler/calibration/fitter.py)，736 行）：通过 `fit_roofline_lp_exponent()`、`fit_littles_law_and_standalone_envelope()` 与 `fit_local_spill_slope()` 对原始微探针执行无偏解析推导，产出 `build_c550_calibrated_profile()` 档案（对应基础档案 [c550_xcore1002_profile.json](../profiles/c550_xcore1002_profile.json)）。
3. **三节点补测与纯显存 RoCE 集成**（[supplement.py](../perf_modeler/calibration/supplement.py)，308 行）：`apply_supplement()` 消费三节点合集 [c550_supplement_probes_3nodes.json](../profiles/c550_supplement_probes_3nodes.json)（来自 [c550-node-0](../profiles/nodes/c550-node-0/c550_supplement_probes.json)、[c550-node-1](../profiles/nodes/c550-node-1/c550_supplement_probes.json)、[c550-node-2](../profiles/nodes/c550-node-2/c550_supplement_probes.json)）以及 [c550_roce_24gpu_microprobe.json](../profiles/c550_roce_24gpu_microprobe.json)，生成平台完整默认档案 [c550_measured_profile.json](../profiles/c550_measured_profile.json)（当前脱敏后固定校验 SHA-256 为 `94d67b3324fbc2ffde0f4e75227f88d376294b42d95bd55b3760c8da3f430dc5`）及算子工作台消费档案 [c550_operator_profile.json](../profiles/c550_operator_profile.json)。
4. **辅助微服务校准**：[active_copy.py](../perf_modeler/calibration/active_copy.py)、[math_library.py](../perf_modeler/calibration/math_library.py) 与 [matrix_load_issue.py](../perf_modeler/calibration/matrix_load_issue.py) 分别校准活跃流连续 D2D 拷贝吞吐、数学库（如 `tanh`）指令级服务与矩阵 BSM 加载发射槽并发度。

---

## 4. 前端符号提取器（`extractor/`）

`extractor/` 负责将 10~40 行标准 PyTorch 参考函数与样例输入张量规格，在**无需安装真实 PyTorch** 的离线环境中直接转化为物理步幅精确、多候选图并存的 `KernelSpec`。

### 4.1 严格无环的四模块主干

1. **[symbolic_tensor.py](../perf_modeler/extractor/symbolic_tensor.py)**（928 行）：
   - 实现 `InputSpec` 与 `TracerTensor`，支持无依赖下的 Shape 推导、多维物理步幅（`physical_strides`）传播与首地址字节对齐模数跟踪。
   - 当运行环境装有真实 PyTorch 时，兼容读取真实 `torch.Tensor` 的 `shape`、`stride()` 与 `data_ptr()` 对齐信息，对整数索引张量自动扫描统计离散特征；通过 `__torch_function__` 拦截张量运算并路由至 `_TORCH_OP_DISPATCHER`。
2. **[symbolic_runtime.py](../perf_modeler/extractor/symbolic_runtime.py)**（907 行）：
   - 构建轻量级符号运行时（`SYMBOLIC_TORCH`、`SYMBOLIC_F`、`SYMBOLIC_NN`、`SYMBOLIC_DIST`），模拟常见的 PyTorch 原语、`torch.nn.functional` 操作以及多卡集合通信语义，并在模块导入阶段调用 `register_torch_op_dispatcher()` 完成闭环挂载。
   - 提供 `load_pytorch_function_from_file()` 与字节码/源码签名解析辅助。
3. **[dag_builder.py](../perf_modeler/extractor/dag_builder.py)**（1,339 行）：
   - 消费符号执行录制的算子 Trace 上下文，执行张量视图（`view`）识别、逐元素计算链合并（`fused_kernel_dag`）、逐算子全局落盘参考图展开（`unfused_eager_dag`）与显式注意力 vs 在线 FlashAttention（`flash_online_attn_dag`）自动识别，并通过 `_build_general_dags()` 与 `_tile_candidates_for_extent()` 导出标准阶段图集合。
4. **[pytorch_extractor.py](../perf_modeler/extractor/pytorch_extractor.py)**（431 行）：
   - 对外暴露核心入口 `extract_kernel_spec()` 与一键预测封装 `predict_pytorch_function()`。
   - 在通用 DAG 构建基础上调度下方 11 个特化模式识别器生成高精度候选分支图，同时通过 `_REEXPORTS` 与 `__all__` 保持老版本调用方直接从 `pytorch_extractor` 导入 `InputSpec` / `TracerTensor` 的兼容性。

### 4.2 特化模式识别与源信息读取模块

| 模块名 | 行数 | 核心职责与导出接口 |
| :--- | :---: | :--- |
| [paged_kv.py](../perf_modeler/extractor/paged_kv.py) | 456 | `indexed_write_dependencies`、`paged_attention_candidate`、`simt_paged_attention`：识别 KV Cache 分页写入与 Paged Attention 图模式 |
| [routed_experts.py](../perf_modeler/extractor/routed_experts.py) | 372 | `align`、`projection`、`build_spec`：提取 MoE 门控路由、token 对齐重排及专家计算契约 |
| [pull_pointwise.py](../perf_modeler/extractor/pull_pointwise.py) | 360 | `pull_pointwise_dag`：识别广播与视图拉取型逐元素融合计算图的并行轴与向量化切片 |
| [source_reader.py](../perf_modeler/extractor/source_reader.py) | 209 | `read_tensor_function`：解析静态 `file.py:fn` 源码并校验输入输出函数签名 |
| [masked_writes.py](../perf_modeler/extractor/masked_writes.py) | 183 | `masked_indexed_writes`：识别带掩码条件的离散索引写回算子图（如局部 scatter） |
| [row_topk.py](../perf_modeler/extractor/row_topk.py) | 145 | `row_topk_candidate`：识别按行规约的 Top-K / Argmax 候选路径 |
| [row_epilogue.py](../perf_modeler/extractor/row_epilogue.py) | 111 | `row_epilogue_candidate`：识别 RMSNorm / Softmax 等行级尾表计算融合成片上行驻留图 |
| [grouped_mm.py](../perf_modeler/extractor/grouped_mm.py) | 106 | `grouped_contract`、`independently_priced_groups`：识别多分组独立矩阵乘及变长契约 |
| [simt_contraction.py](../perf_modeler/extractor/simt_contraction.py) | 103 | `build_simt_contraction_candidate`：为小规模矩阵乘合成不依赖 MMA 的寄存器级 SIMT 缩并候选图 |
| [collective_ops.py](../perf_modeler/extractor/collective_ops.py) | 97 | `ProcessGroup`、`Work`、`install_collectives`：解析 `dist.all_reduce` / `new_group` 的进程组拓扑 |
| [destination_store.py](../perf_modeler/extractor/destination_store.py) | 77 | `final_destination_store`：分析切片写回与目标缓冲区最终存储绑定 |
| [map_reduction.py](../perf_modeler/extractor/map_reduction.py) | 76 | `extract_map_reduction`：提取映射-规约结构图的轴依赖与中间张量尺寸 |
| [topk.py](../perf_modeler/extractor/topk.py) | 73 | `comparison_ops`、`materialized_bitonic`、`shared_bitonic`：估计 Top-K 双调排序候选配置 |
| [returned_storage.py](../perf_modeler/extractor/returned_storage.py) | 54 | `covers_all_storage`、`bind_returned_storage`：校验返回张量视图别名与完整内存覆盖关系 |

---

## 5. 寻优主控引擎（`operator_entry.py` → `core/engine.py` → `strategy_generator.py` → `constraint_pruner.py`）

单算子离线静态预测从 CLI `evaluate-op` / `predict` 或 Python API `evaluate_source()` / `evaluate_function()` 进入，主控流如下图所示：

```mermaid
sequenceDiagram
    autonumber
    participant Caller as 调用方 / operator_entry
    participant Ext as extractor
    participant Engine as PerfModelingPlatform
    participant Gen as strategy_generator
    participant Pruner as constraint_pruner
    participant Cost as cost_estimator
    participant Ref as unfused_reference_model
    participant Attr as attribution

    Caller->>Ext: extract_kernel_spec(fn, inputs)
    Ext-->>Caller: KernelSpec (multi-DAG)
    Caller->>Engine: evaluate_kernel(spec)
    opt precision / dot_roundoff / routed_experts
        Engine->>Engine: roundoff.bind_precision / routed_expert_service
    end
    Engine->>Gen: generate_candidate_strategies + search_materialized_launches
    Gen-->>Engine: 候选 StrategyPoint 列表
    loop 每个候选点 sigma
        Engine->>Pruner: check_constraints_and_occupancy(spec, dag, sigma, profile)
        alt 违反 15+ 项硬件硬约束
            Pruner-->>Engine: PrunedStrategyRecord
        else 合法配置 sigma
            Pruner-->>Engine: OccupancyMetrics
            Engine->>Cost: evaluate_strategy_cost(spec, dag, sigma, occ, profile)
            Cost-->>Engine: StrategyEvaluation (predicted_us, breakdowns)
        end
    end
    Engine->>Ref: select_unfused_reference_dag + evaluate_unfused_reference
    Ref-->>Engine: unfused_reference_eval
    Engine->>Attr: build_bottleneck_attribution
    Attr-->>Engine: BottleneckAttribution (12 类归因)
    Engine-->>Caller: ModelingReport
```

### 5.1 核心调度与硬约束模块解析

1. **[operator_entry.py](../perf_modeler/operator_entry.py)**（416 行）：
   - `evaluate_source()` / `evaluate_function()` 是当前外部静态源码单算子预测的标准化入口。
   - 在进入 `PerfModelingPlatform.evaluate_kernel()` 之前执行输入/输出张量契约一致性校验（`_check_outputs`）、数值精度与容差约束合并（`_apply_precision`）以及理论突发峰值计算下界核算（`_peak_compute_reference`）。
2. **[engine.py](../perf_modeler/core/engine.py)**（248 行）：
   - `PerfModelingPlatform` 控制完整五维策略搜索空间枚举与有界遗憾极值锁定（默认 `max_candidates_per_dag=2500`、`equivalence_band_pct=5.0`、`top_k_limit=3`）。
   - 若规格标记了 `routed_experts` 或 `dot_roundoff`（见 [roundoff.py](../perf_modeler/core/roundoff.py) 与 [routed_fma.py](../perf_modeler/core/routed_fma.py)），则在通用策略搜索之前首先完成条件路由分流与逐元素浮点舍入证明界判定。
3. **[strategy_generator.py](../perf_modeler/core/strategy_generator.py)**（934 行）与 **[materialized_launches.py](../perf_modeler/core/materialized_launches.py)**（234 行）：
   - `generate_candidate_strategies()` 根据每个 `AlgorithmicDAG` 的并行轴、归约轴及 `matrix_load_issue` 算术程序网格自动生成硬件对齐的 `StrategyPoint` 候选集合（覆盖分块大小 `tile_sizes`、线程块线程数、驻留策略 `ResidencePolicy`、归约策略 `ReductionPolicy`、异步发射级数 `pipeline_stages` 等五正交轴）。
   - `search_materialized_launches()` 枚举跨 stage 落盘时的独立发射（Standalone Launch）网格拆分策略，配合 [stage_graph.py](../perf_modeler/core/stage_graph.py)（380 行）中的 `is_stage_standalone_kernel()` 与 `resolve_stage_axes()` 精确区分不同 stage 上的并行/归约轴角色切换。
4. **[constraint_pruner.py](../perf_modeler/core/constraint_pruner.py)**（999 行）：
   - 实现 `C_valid(sigma)` 硬淘汰谓词：计算块内共享内存用量（`estimate_shared_mem_bytes()`）、每线程活跃寄存器数（`estimate_live_registers_per_thread()`）与硬件占据率（`derive_stage_occupancy()`），进而执行 `check_constraints_and_occupancy()` 对超出硬件资源 Quota、破坏指令对齐模数（经 `memory_traffic.tensor_row_stride_align_bytes` 计算）、违反高精度数值契约（如 FP8 仅允许指定精度范围）、触发死锁或超出整数寻址边界的配置给出明确的违规代码剔除。
5. **未融合参考路径展开与 12 类瓶颈归因**：
   - [unfused_reference_model.py](../perf_modeler/core/unfused_reference_model.py)（352 行）配合 6 个严格限制在 `<= 400` 行的展开子模块（[unfused_attention.py](../perf_modeler/core/unfused_attention.py)、[unfused_mma.py](../perf_modeler/core/unfused_mma.py)、[unfused_reductions.py](../perf_modeler/core/unfused_reductions.py)、[unfused_recurrence_simt.py](../perf_modeler/core/unfused_recurrence_simt.py)、[unfused_irregular.py](../perf_modeler/core/unfused_irregular.py)、[unfused_primitives.py](../perf_modeler/core/unfused_primitives.py)），在**同一套物理子系统求解器**上计算默认未融合参考路径耗时 $\hat{T}_{\text{ref}}$。
   - [attribution.py](../perf_modeler/core/attribution.py)（188 行）的 `build_bottleneck_attribution()` 将总耗时切分至 12 类 `BottleneckCategory`，输出可执行的算子改写指导。

---

## 6. 四大物理子系统与特化微核服务层（`core/`）

### 6.1 核心物理子系统模块

1. **多级存储字节流量建模（[memory_traffic.py](../perf_modeler/core/memory_traffic.py)，947 行）**：
   - 与 [physical_layout.py](../perf_modeler/core/physical_layout.py)（418 行）及 [tensor_iterator.py](../perf_modeler/core/tensor_iterator.py)（304 行）协作：基于真实物理步幅解析遍历计划（`resolve_stage_physical_traversal`），判断 32 位 vs 64 位寻址边界并在超过 `INT32_MAX_BYTE_OFFSET` 时切分迭代器（`split_tensor_iterator_32bit`）。
   - `compute_stage_traffic()` 返回 `StageTrafficStats`（含 HBM 读写字节、L2 命中过滤字节、Shared Memory 访问量、Swizzled 2D 唯一瓦片数 `count_swizzled_unique_2d`、未对齐访问比例等）。
2. **访存耗时子系统（[memory_model.py](../perf_modeler/core/memory_model.py)，672 行）**：
   - `evaluate_memory_subsystem_duration()` 依据 `lookup_hbm_active_wave_bw_gbs()`、`lookup_stride_retention()` 与 `lookup_width_alignment_retention()` 从实测档案 LUT 插值实际可持续带宽，结合 `_buffered_panel_bytes_per_wave()` 计算在有限 Shared Memory 下多级双缓冲流水所能覆盖的 HBM 请求窗。
3. **计算子系统（[compute_model.py](../perf_modeler/core/compute_model.py)，489 行）**：
   - `evaluate_compute_waves_duration()` 解析真实底层计算单元（`resolve_compute_unit_name()`），考虑热稳/突发模式降频与活跃 Wave 占据率折减，结合 `lookup_co_issue_eta_with_memory()` 对访存指令与矩阵/向量指令之间的共发射重叠因子建模。
4. **原子冲突、寄存器溢出与跨卡通信子系统**：
   - [atomic_spill_model.py](../perf_modeler/core/atomic_spill_model.py)（225 行）：`evaluate_atomic_duration_us()`（热点冲突排队与一致性域代价）与 `evaluate_register_spill_duration()`（Local Memory Spill 到全局存储的二次流量罚时）。
   - [comm_overlap_model.py](../perf_modeler/core/comm_overlap_model.py)（567 行）：处理单卡同卡拷贝与跨卡集合通信 / RoCE RDMA，区分独立事件包络与设备内纯核（`mccl_protocol_from_symbol`、`calibrated_mccl_protocol` 自动区分 `LL` 内联协议与 `Simple` 协议），并通过 `lookup_comp_comm_stretch()` 与 `synthesize_overlapped_comm()` 计算多流并发核的净重叠拉伸率。
5. **顶层合成与特化分发（[cost_estimator.py](../perf_modeler/core/cost_estimator.py) 1,085 行 + [specialized_stage_services.py](../perf_modeler/core/specialized_stage_services.py) 285 行）**：
   - `evaluate_strategy_cost()` 按 `StageNode` 逐阶段聚合四大物理子系统耗时，调用 `apply_attention_stage_service()` 与 `apply_specialized_dag_service()` 对具备精细微架构行为的算子族施加面板发射下界与指令排空时序，最后经 `apply_native_activity_envelopes()` 与主机侧 Launch/Sync 开销模型输出各阶段明细 `StageBreakdown` 与端到端可对比预测值 `predicted_us` / `device_body_us`。

### 6.2 `core/` 特化微核物理服务模块索引

为保证高度泛化且不向求解器硬编码目录字面量，复杂物理机制统一封装在独立的无状态物理服务模块中：

| 模块 | 行数 | 覆盖的物理机制 |
| :--- | :---: | :--- |
| [matrix_issue.py](../perf_modeler/core/matrix_issue.py) / [matrix_arithmetic.py](../perf_modeler/core/matrix_arithmetic.py) / [matrix_cache_lines.py](../perf_modeler/core/matrix_cache_lines.py) | 588 / 185 / 140 | MMA 片段加载槽、16-Bank BSM 链式串行冲突、64 KiB `BK` 程序匹配与缓存行并发 |
| [matrix_output.py](../perf_modeler/core/matrix_output.py) / [matrix_producer_cadence.py](../perf_modeler/core/matrix_producer_cadence.py) / [matrix_wave_partition.py](../perf_modeler/core/matrix_wave_partition.py) | 117 / 96 / 92 | GEMM 尾表写回、生产者 K 面板节拍对齐、Wave 级网格拆分 |
| [attention_work.py](../perf_modeler/core/attention_work.py) / [shared_dot.py](../perf_modeler/core/shared_dot.py) | 409 / 65 | Decode Paged KV 在线面板串行服务（`serial_paged_panel_service`）、SIMT 解码与 Direct-MMA 发射 |
| [mapped_row_service.py](../perf_modeler/core/mapped_row_service.py) / [row_reduction.py](../perf_modeler/core/row_reduction.py) / [row_gather.py](../perf_modeler/core/row_gather.py) / [row_topk_service.py](../perf_modeler/core/row_topk_service.py) | 217 / 250 / 168 / 73 | RMSNorm/Softmax 行驻留尾表、Wave 级洗牌规约、向量索引聚集读、行内 Top-K 服务 |
| [pull_pointwise_service.py](../perf_modeler/core/pull_pointwise_service.py) / [linear_pointwise.py](../perf_modeler/core/linear_pointwise.py) / [maca_eager_broadcast.py](../perf_modeler/core/maca_eager_broadcast.py) | 217 / 230 / 86 | 拉取式广播逐元素、多指针 128-bit 向量合并与 MACA Eager 广播发射网格规则 |
| [indexed_store_issue.py](../perf_modeler/core/indexed_store_issue.py) / [indirect_copy_service.py](../perf_modeler/core/indirect_copy_service.py) / [tiled_transpose.py](../perf_modeler/core/tiled_transpose.py) | 110 / 24 / 166 | 间接写回（如 KV Cache 散列写）、非连续搬运与共享内存分块转置 |
| [prefix_scan.py](../perf_modeler/core/prefix_scan.py) / [topk_service.py](../perf_modeler/core/topk_service.py) / [cooperative_panels.py](../perf_modeler/core/cooperative_panels.py) | 197 / 114 / 65 | 前缀和栅栏延迟、双调排序选择与多面板协作同步 |
| [routed_expert_service.py](../perf_modeler/core/routed_expert_service.py) / [simt_contraction_service.py](../perf_modeler/core/simt_contraction_service.py) / [grouped_matrix.py](../perf_modeler/core/grouped_matrix.py) | 497 / 145 / 54 | 条件稀疏 MoE 专家路由服务、极小矩阵 SIMT 缩并、独立分组矩阵工作量 |
| [host_dma.py](../perf_modeler/core/host_dma.py) / [host_scalar.py](../perf_modeler/core/host_scalar.py) / [host_device_timeline.py](../perf_modeler/core/host_device_timeline.py) / [operand_chain.py](../perf_modeler/core/operand_chain.py) | 34 / 50 / 344 / 110 | Host-Device DMA、锁页标量回读、多流异步时间线调度与短操作数链 |

---

## 7. vLLM 真实算子池审计、五类核对口径与 WebUI 工作台

针对 vLLM 真实推理场景产出的全量静态算子契约，系统实现了从算子抓包、单卡 A/B 校验证据回填到 WebUI 全量审计的完整闭环。

### 7.1 单算子审计分类口径（[vllm_audit_view.py](../perf_modeler/vllm_audit_view.py) `VllmAuditStore._classify_contract`）

对具备真实 Kineto GPU 活动耗时 $N$、模型事前预测耗时 $P$ 以及按所选策略编译的校验核实测耗时 $C$ 的每个独立契约，`VllmAuditStore._classify_contract` 严格按以下判定优先级归类：

| 类别代码 | 审计类别语义 | 精确代码判定规则 |
| :--- | :--- | :--- |
| `cat0_zero_view` | 纯视图 / 空操作 / 外层转发契约 | 非 GPU 活跃算子且 `p_us == 0.0`、`selected.dag in ("view", "empty_selection")`，或外层辅助契约（GPU 耗时已归属内层子核） |
| `cat3_closed_time_match` | 闭源库无法获取 Profiling 策略，时间误差达标 | 对 `mcBLAS` / `MCCL` 等闭源核（`native_sym` 以 `mcblas` / `mccl` 开头等），当 $\lvert P - N \rvert / N \le 15\%$ 时归入此类 |
| `cat2_faster_verified` | 预测更快，且按策略写出的校验核通过精度检查并快于原生 | 对可检视核：仅当 $P < N$ 且按预测策略编译的校验核通过数值精度检查并满足 $C < N$ 即归入此类（不额外限制 $\lvert P - C \rvert / C \le 15\%$，明细中同时展示 $P - C$ 与 $N / C$ 加速比） |
| `cat4_non_strategy_slower` | 预测更慢或未更快，校验核未超越原生的非策略因素 | $\lvert P - N \rvert / N \le 15\%$ 条件下，若 $P < N$ 且 $C \ge N$ 或受非策略机制限制时细分为此类 |
| `cat1_strategy_match` | 选中策略与原生实测 Profiling 策略一致且时间吻合 | 开放核策略一致且 $\lvert P - N \rvert / N \le 15\%$ |
| `cat5a_wrong_prediction` | 预测错误（超出 $\pm 15\%$ 相对误差阈值） | 闭源核误差超过 $15\%$，或策略与误差均未满足上述正向判据 |
| `cat5b_unmodeled` | 尚未建模 / 缺少运行期契约字段 | `p_us is None`（例如缺动态变长 `seq_lens`） |

### 7.2 证据存储与前后端交互界面

- **[vllm_pool_view.py](../perf_modeler/vllm_pool_view.py)**（39 行）：读取当前激活轮次标识与全池摘要压缩包（如 Round `98990` 对应的 1,055 个去重程序），按 `program_id` 按需解压源码细节。
- **[vllm_contract_evidence.py](../perf_modeler/vllm_contract_evidence.py)**（1,263 行）：管理各验证轮次真机校验核对照结果、精度容差结果、设备日志及与前序轮次的对比表。
- **[webui.py](../perf_modeler/webui.py)**（706 行） + **[workbench.html](../perf_modeler/operator_timeline/workbench.html)**（1,603 行） + **[pool.html](../perf_modeler/operator_timeline/pool.html)**：提供内置零依赖本地工作台（`python3 -m perf_modeler serve --port 8091`），包含 `/evaluate-op` 交互建模、`/vllm-audit?view=relative` 五类逐算子核对明细及 `/operator-timeline?round=eval-98990` 迭代验证时间线。

---

## 8. 工程质量门禁、扩展手册、已知技术债与 25 项分层 Code Review 清单

### 8.1 自动化测试与静态代码质量门禁

[test_generalization_and_mechanisms.py](../perf_modeler/tests/test_generalization_and_mechanisms.py) 中的 AST 与文本扫描断言对整个仓库施加四项强门禁，任何 PR 提交前均可离线全量执行 `python3 -B -m unittest discover -s perf_modeler/tests`（当前共 55 个测试文件，无 GPU 环境会跳过 3 个真机/编译器相关用例）：

1. **核心层零算子/目录硬编码门禁**：`perf_modeler/core/*.py` 中禁止出现任何 `op_id` 字符串字面量（如 `llm_` / `rec_` / `aigc_`）或目录张量名硬编码分支。
2. **全包零未使用顶层导入门禁**：除 `__init__.py` 外，对 `perf_modeler/**/*.py`、`examples/*.py` 与关键重评脚本进行 AST 遍历，一旦存在未在引用上下文加载的 top-level import 即直接失败（模块化重新导出时必须在 `_REEXPORTS = (...)` 中显式绑定符号）。
3. **子模块行数约束**：`perf_modeler/core/unfused_*.py` 每个文件不得超过 400 行，内部展开函数不得超过 250 行。
4. **全仓库零禁用比喻词汇审计**：在所有源码、脚本与核心文档（含本指南）中严禁出现跨领域比喻或口语化禁用词。

### 8.2 增量扩展标准操作路径与跨代际架构泛化（C550 → C600）

- **跨架构泛化原理（参数变，生成规则与物理方程骨架不变）**：
  - 将同一算子求解看作以硬件档案 $H$（`HardwareProfile`）为参数的条件极值问题 $\hat{\sigma}(H) = \arg\min_{\sigma \in \Omega_{\text{valid}}(S, H)} \hat{T}(S, \sigma; H)$。`perf_modeler/core/` 核心求解器按 `profile.quota`、`profile.compute.units`、`profile.memory` 统一驱动，`strategy_generator.py`（按传入 `shared_limit` 与 `cu_count` 动态计算分段锚点与合法池上限）、`unfused_irregular.py`（读取 `cu_count` 与 `l2_cache_total_bytes`）及 `attribution.py`（按目标卡型生成阈值提示）均与具体硬件解耦。
- **C600 (`xcore1600`) 现阶段适配与缺口标注**：
  - 原始数据模块 [c600_raw_microprobes.py](../perf_modeler/calibration/c600_raw_microprobes.py) 与白盒拟合器 [c600_fitter.py](../perf_modeler/calibration/c600_fitter.py) 严格仅消费 `docs/02-C600.md` 第 0~5 模块实测数据，导出档案 [c600_xcore1600_profile.json](../profiles/c600_xcore1600_profile.json)，并通过 `UNSUPPORTED_INT8_MMA`、128 KiB Shared 寻优与 `FP16x2` 原生双倍矢量算力体现硬件代际差异。
  - 所有尚未在实机补齐的 `P0 / P1 / P2` 参数（`register_alloc_granularity`、`local_spill_ns_per_thread_byte_chip`、`shared_gt_half_locks_1blk`、L2 `2 MiB` 复用扫描、满饱和带载延迟、原子 12 档桶阶梯、INT8 MMA 内置符号与 4/8 卡集合通信等）均在 `C600_RAW_MICROPROBES_M0_M5["calibration_gaps"]` 及生成档案的 `supplement["calibration_gaps"]` 中显式登记。后续真机补测到位后，直接更新对应字段并重新执行 `python3 -m perf_modeler calibrate --arch c600` 即可替换收敛。
  - 第 6 模块隔离盲测由 [c600_module6_blind_validator.py](../perf_modeler/validation/c600_module6_blind_validator.py) 承担，可通过 `python3 -m perf_modeler blind-validate --arch c600` 独立校验策略翻转方向与耗时保序。
- **新增算子前端模式提取**：在 `perf_modeler/extractor/` 新增单职责模式识别函数，在 [pytorch_extractor.py](../perf_modeler/extractor/pytorch_extractor.py) 注册生成额外 `AlgorithmicDAG`，并保证该算子不依赖任何硬编码 `op_id` 命名即可被通用物理引擎定价。
- **新增物理机制子模型**：在 `perf_modeler/core/` 下编写纯函数或无状态服务模块，仅读取 [KernelSpec](../perf_modeler/schemas/kernel_schema.py)、[HardwareProfile](../perf_modeler/schemas/profile_schema.py) 与物理张量视图，在 [specialized_stage_services.py](../perf_modeler/core/specialized_stage_services.py) 或 [cost_estimator.py](../perf_modeler/core/cost_estimator.py) 中按计算图数学特征挂接。

### 8.3 已知待治理技术债清单

1. **展示与验证侧大文件尚待二期模块化**：[vllm_audit_view.py](../perf_modeler/vllm_audit_view.py)（1,694 行）、[vllm_contract_evidence.py](../perf_modeler/vllm_contract_evidence.py)（1,263 行）、[distributed_benchmark_runner.py](../perf_modeler/c550_harness/distributed_benchmark_runner.py)（2,020 行）、[vllm_engine_adapter.py](../perf_modeler/validation/vllm_engine_adapter.py)（1,134 行）、[qwen_inference_model.py](../perf_modeler/validation/qwen_inference_model.py)（3,638 行）与 [uni3sim_bridge.py](../perf_modeler/validation/uni3sim_bridge.py)（3,843 行）体量仍较大，可在下一工程迭代中按静态契约映射、活动分组、Kineto 轨迹核对与端到端模拟器桥接继续拆小。
2. **目录生成器模板集中度偏高**：[catalog/templates.py](../perf_modeler/catalog/templates.py) 目前为 3,234 行，可按 LLM / 搜推 / AIGC 三域进一步拆分成领域模板辅助文件。
3. **`core/cost_estimator.py` 与 `core/constraint_pruner.py`**：虽已完成主控与特化服务初拆，但二者仍在 1,000 行量级；后续可继续把 `constraint_pruner.py` 中的寄存器估计与共享内存布局估计拆出独立模块。

### 8.4 分层 Code Review 核查清单（25 项）

- **架构与依赖边界（Checks 1–5）**
  1. 新增或修改的 `perf_modeler/core/` 模块是否完全不导入 `catalog` 或 `validation`？
  2. `core/` 与 `extractor/` 新增导入是否保持拓扑无环，且未引入模块顶层副作用？
  3. 拆出的兼容别名是否在 `_REEXPORTS` 与 `__all__` 中显式声明并通过 AST 未使用导入检查？
  4. 新增算子能力是否真正基于张量布局、轴角色与访问投影推导，而非通过特定模型名称或算子名字匹配实现？
  5. 修改配置文件后是否同步校验受 `EXPECTED_*_PROFILE_SHA256` 保护测试常量的一致性？
- **契约与校准溯源（Checks 6–10）**
  6. 所有新增物理常量是否记录在 `HardwareProfile` 的 `fitted_records` 中，且标注 `source_probes`？
  7. 校准代码（`calibration/`）与档案文件（`profiles/`）是否严格隔离真实模型第 6 模块或业务轨迹耗时？
  8. `TensorContract` 是否正确传递了 `physical_strides`、`alignment_bytes` 与 `storage_space` 而不是退化假设为连续张量？
  9. 多阶段计算图的同一维度是否在 [stage_graph.py](../perf_modeler/core/stage_graph.py) 按 stage 正确区分并行轴与归约轴？
  10. `c550_supplement_probes` 探针修改时是否仍维持缺失设备编译器即硬报错（`#error`）以阻止整数模拟回退？
- **前端提取与策略剪枝（Checks 11–15）**
  11. `symbolic_tensor.py` 与 `symbolic_runtime.py` 是否同步支持无真实 PyTorch 的纯符号离线提取与有 PyTorch 时的真机属性捕获？
  12. `constraint_pruner.py` 对非法对齐、超寄存器/Shared 上限与精度契约违约是否都返回了可解释 `PrunedStrategyRecord`？
  13. 生成矩阵或注意力候选时，是否校验了算术程序与硬件 MMA 指令真实尺寸匹配？
  14. 对大于 $2^{31}-1$ 字节偏移张量，`tensor_iterator.py` 是否触发了 64 位寻址代价或 32 位索引拆分？
  15. 是否同时保留了未融合逐阶段参考路径 `unfused_reference_eval`，并确认单调不穿透 `T_ref >= T_opt`？
- **物理公式与特殊服务（Checks 16–20）**
  16. 访存流量核算（`memory_traffic.py`）对 L2 2D 瓦片复用、写回对齐放大与广播读重用是否避免重复计费？
  17. 计算与访存共发射系数是否在合法区间内且仅通过 `HardwareProfile` 插值表获取？
  18. `specialized_stage_services.py` 中每个特殊分支是否在匹配失败时干净回退至通用求解路径，而不吞掉异常？
  19. 跨卡通信核在 Kineto/端到端口径下的 `device_kernel` 与微探针单调口径 `standalone_event` 是否边界分明？
  20. 未融合参考子模块扩展（`unfused_*.py`）是否控制在 400 行上限以内并复用 `unfused_primitives.py`？
- **验证审计、安全与文档（Checks 21–25）**
  21. `vllm_audit_view.py` 五类判定逻辑中，类别 2 是否严格满足 `P < N`、`C < N` 且数值精度校验通过？
  22. 新增/修改的脚本与核源码是否归类于 `scripts/README.md`，临时实验产物是否放入 `scripts/archive/` 或由 `.gitignore` 覆盖？
  23. 全部追踪文件（`perf_modeler/`、`profiles/`、`docs/`、`scripts/`）是否通过脱敏审计，零内部集群主机名、IP、个人路径或凭证？
  24. 代码注释及中文技术文档是否严格遵守客观直白描述，零禁用比喻词汇（并通过了 `test_workspace_wide_zero_forbidden_similes`）？
  25. 修改物理引擎后，是否验证了核心基准契约 `0.000 µs` 回归对比与 `python3 -B -m unittest discover -s perf_modeler/tests` 全量通过？
