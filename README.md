# GPU 硬件实测校准、算子白盒性能建模与策略寻优平台

## 从 PyTorch 函数预测算子

提供函数和输入张量的 shape、dtype，即可用已有的 C550 校准档案做本机静态预测。可以同时声明预期输出和精度要求。下面一条命令对广播加法和 tanh 的组合比较融合与逐核实现。

```bash
python3 -m perf_modeler evaluate-op - \
  --inputs '{"x":{"shape":[32,768],"dtype":"fp32"},"bias":{"shape":[768],"dtype":"fp32"}}' \
  --outputs '{"shape":[32,768],"dtype":"fp32"}' --precision '{"min_acc_dtype":"fp32","atol":1e-5}' <<'PY'
def bias_tanh(x, bias):
    return (x + bias).tanh()
PY
```

已有文件可把 `-` 换成 `算子文件.py:函数名`。Python 中可直接调用 `perf_modeler.operator_entry.evaluate_function(fn, inputs)`。结果包含模型选择的实现、阶段流量、同流摊销时间 `predicted_us` 和可拆分的核体时长 `device_body_us`。输出 shape 与 dtype 在符号执行时核对，数值容差留给真机验证。本轮工作台运行在 [PyTorch 算子预测](http://127.0.0.1:8091/evaluate-op)。[全部迭代记录](http://127.0.0.1:8091/operator-timeline#journal) 可按轮次查看真机、预测和单个事件的详情。需要重新启动时，在项目根目录运行 `python3 -m perf_modeler serve --port 8091`。

多卡算子的通信量还取决于参与的 rank 数。下面用同一份 PyTorch 源码预测四个 rank 的默认进程组，每个 rank 持有 `[256,128]` 的 BF16 输入。

```bash
python3 -m perf_modeler evaluate-op - --inputs '{"x":{"shape":[256,128],"dtype":"bf16"}}' --deployment '{"world_size":4}' <<'PY'
import torch.distributed as dist
def reduce_across_ranks(x):
    dist.all_reduce(x)
    return x
PY
```

`all_reduce(x)` 的组大小由参与通信的 rank 数决定，与张量形状无关。省略 `--deployment` 时，默认组采用当前设备档案的单机卡数。源码传入 `dist.new_group(ranks=[...])` 创建的子组时，使用该组的成员数。报告列出有效组大小、来源和每个 rank 的字节数。

## 1. 项目定位与核心能力

本项目构建了一套**由底层微探针实测驱动的事前（Ahead-of-Development）GPU 算子性能建模、瓶颈归因与最优实现策略寻优系统**，服务于底层内核辅助开发与多卡集群验证。

系统摒弃“公开纸面峰值乘以经验折扣系数”的粗放估算，也不依赖目标算子已有的执行轨迹（Trace），自底向上由两个紧密衔接的子工程构成：

1. **第一层：GPU 五大硬件子系统底层微基准套件（C++17 / CUDA / MACA）**
   - 直接在目标板卡上运行参数化微探针，实测**计算管线**、**多级存储层次**、**数据搬运与异步流水**、**片间互联与跨机 RDMA**、**内存一致性与原子操作**五大域的真实指令延迟、可持续吞吐、共发射净重叠率、带载排队拐点与底层工具链硬限制。
   - 配套针对沐曦 C550（`xcore1002` / `MACA 3.7+`）的实测报告与 24 卡补充探针套件。
2. **第二层：沐曦 C550 白盒算子性能建模、策略寻优与 24 卡验证平台（Python 零第三方依赖内核）**
   - **统一输入**：待评估算子声明式规格 `KernelSpec`（支持 Python API 与外部 JSON）+ 目标卡型实测校准档案 `HardwareProfile`（严格仅由报告第 0~5 模块微探针数据经白盒公式与最小二乘拟合生成）。
   - **统一输出**：当前工具链下可兑现的**最优融合耗时预测值 $\hat{T}(\hat{\sigma})$**、**未融合逐阶段参考路径预测值 $\hat{T}_{\text{ref}}$**、**12 类硬件单元瓶颈归因与施工指令**、以及锁定极值对应的 **5 维正交实现策略配置 $\hat{\sigma} \in \mathbf{T} \times \mathbf{P} \times \mathbf{\Pi} \times \mathbf{A} \times \mathbf{R}$**（含 Top-3 等价策略簇与多候选算法图横向竞标对比）。
   - **大规模标准测试集、隔离盲测、全量 1,800 例真机核验及 Qwen3-4B / Qwen3-8B 端到端推理验证**：
     - 报告第 6 模块完全物理隔离盲测：**29 / 29（100.00%）策略胜负翻转判别准确**，28 组耗时预测 **MAPE = 7.42%**（MdAPE = 6.05%，Spearman $\rho = 0.9917$）；
     - 内置 **90 个算子（30 大模型推理 + 30 搜索推荐 + 30 AIGC，各含 10 简单 / 10 中等 / 10 复杂）× 20 组形状精度变体 = 1,800 个标准测试用例**；
     - 三机 24 卡 C550 真机 **1,800 / 1,800 全量实测**泛化验证（零算子耗时回流校准、AST 级零 `op_id` 与零目录张量名字面量）：全集 `1,800 / 1,800` 满足单调不穿透 `T_ref >= T_opt >= T_lb`，未融合参考 **MAPE 由前轮 39.49% 降至 31.10%**（MdAPE 由 39.06% 降至 **28.17%**，`±20%` 命中数 **607 / 1,800 例（33.72%）**，Spearman $\rho = 0.9586$）；**45 个诊断算子 MAPE = 29.06%**（MdAPE = 26.71%），**45 个奇数留出算子 MAPE = 33.15%**（MdAPE = 29.73%），**严格零窥探无污染留出集（35 个算子 / 700 例）MAPE = 33.66%**（MdAPE = 31.87%，`±20%` 命中率 **31.43%**，$\rho = 0.9534$）；140 例多卡通信算子 **MAPE = 15.77%**（MdAPE = 13.66%，`±20%` 命中率 64.29%，$\rho = 0.9898$），新增 30 例 24 卡跨机配置 **MAPE 由 40.54% 降至 10.52%**（28 / 30 落入 `±20%`，24 卡 Ring Attention 5 / 5 全部落入 `±20%`，MAPE = 10.46%）；真机实测相对最优融合硬件上限非穿透率 `actual >= 0.95 * T_opt` 达 **99.22%（1,786 / 1,800）**；
     - 单卡 C550 **Qwen3-4B 单算子真机与边界套件（`qwen3-4b-single-ops`）及异常派发自动筛查**：133 项主集 **MAPE 由 37.05% 降至 8.33%**（98 项计算集 **27.76% -> 7.83%**，`±20%` 命中 **121 / 133 = 91.0%**；其中 36 组预填充 GEMM **MAPE = 2.51%**、4 组解码 GEMV **MAPE = 6.93%（4/4 命中 ±20%）**、3 组词表投影 **MAPE = 11.45%**），37 项跨尺寸扩展集 **MAPE 由 189.81% 降至 11.61%**（新形状 33 项 **MAPE = 9.32%**），42 项 `FP32 argmax` 边界集 **MAPE 由 111.39% 降至 8.91%**；
     - 单卡 C550 **Qwen3-4B (BF16) HF 原生短中序列（4 组，`83,612` 次调用）与长上下文（12 组，`250,728` 次调用）端到端推理验证**：短中序列逐调用 **WAPE = 9.34%**（`±20%` 命中率 **61.34%**），端到端 **TTFT MAPE = 6.68%**、**TPOT MAPE = 2.79%**、**8 Token 总耗时 MAPE = 2.73%**；12 组长上下文直接设备调用计价覆盖率 **`100.00%`（`250,728 / 250,728`）**，逐调用 **WAPE = 14.73%**（`±20%` 命中率 **58.26%**），**TTFT MAPE = 6.00%（12/12 落入 `±20%`）**、**TPOT MAPE = 3.86%（12/12）**、**8 Token 总耗时 MAPE = 4.81%（12/12）**；
     - **双侧无盲区前端能力（事前 PyTorch 自动提取器 + 编译态 vLLM Qwen3-4B / Qwen3-8B / Qwen3-32B 长上下文图重放评估）**：事前辅助开发侧（`perf_modeler/extractor/`，`extract-spec`）支持将 20 行级标准 PyTorch 参考函数与样例输入直接转为多候选图 `KernelSpec`；推理引擎评估侧（`perf_modeler/validation/vllm_engine_adapter.py` & `qwen_inference_model.py`）支持 `TorchDispatchMode` 与 Triton `CachingAutotuner.run` / `JITFunction.run` 整图及分段子图捕获钩子、混批步 `q_lens / kv_lens` 精准分流、流内 `L2_HOT` 热驻留、逐操作数独立指针向量化与核内 64 位寻址、双边 D2D SDMA 底噪、无 `_Xstage_` `mcBLAS` 64 KiB BSM `BK` 反推、`gemvt_wave` K 展开预取、`_compute_slot_mapping_kernel` 与 `aten::scatter_.src` 原生建模、跨核网格几何自动推断及多分块预填充异步时间线同步：
       - 在 `qwen3-4b-vllm-long` 12 组默认开启 `CUDAGraph` 长上下文请求上实现 **`100.00%` 覆盖率（漏计 `0`）**，**TTFT MAPE = 1.42%（12/12）**、**ITL MAPE = 3.84%（12/12）**、**8-Token 总耗时 MAPE = 1.00%（12/12）**；
       - 在 `qwen3-8b-vllm-long` 15 组长上下文请求（`Batch 1/2/4`，`3,072 ~ 32,760 tokens`，`69,987` 次逻辑调用 / `74,162` 条设备活动 / 31 个算子）上实现 **`100.00%` 设备覆盖率（未映射 `0`）**，全量逐调用 **WAPE = 4.63%**、**MdAPE = 5.28%**、**MAPE = 7.47%**、`±20%` 命中 **`66,941 / 69,987（95.65%）`**；15 组端到端 **TTFT MAPE = 2.49%（15/15）**、**ITL MAPE = 3.18%（15/15）**、**8-Token E2E MAPE = 1.97%（15/15）**；同时将 `triton_red`、`triton_poi` 与 `M=2,4` Split-K GEMM 的伪次优误报全部清零（`0` 误报），精准筛出 `_compute_slot_mapping_kernel`（`5.02x`）、`reshape_and_cache_flash`（`1.90x`）、`BF16->FP32` 词表转型（`1.78x`）、Decode `combine_kernel` 4-CU 瓶颈（`1.67x`）与 `B>=2 FlashAttn` `BM=64->128`（`1.42x`）五类真实次优实现；
       - 在双卡 2× C550（`TP=2`）`Qwen3-32B`（`qwen3-32b-vllm-tp2`，14 组配置，`Batch=1/2/4`，`Context=128~12,288`，28 份 Kineto 轨迹，共 **`243,862` 个物理内核 = `213,442` 个计算/访存核 + `30,420` 个 MCCL 集合通信核**）上实现 **`100.00%` 物理核覆盖率（未映射 `0`）**：通过分离集合通信独立事件包络口径（`standalone_event`，保持独立微探针 `256 KiB` `1.18%`、`16 MiB` `0.09%` 零漂移）与设备端纯核口径（`device_kernel`，自动区分 `LL` 内联协议与 `Simple` 协议并支持多卡环体积缩放）、补齐 `TP=2` 词表切分融合 `embedding` 1D 网格核及通用权重表迭代域防护、修正 Decode `Split-KV` 空分片早退与单 Wave 页表间接寻址排空、以及物理建模 `h_kv=4` 跨距切片 `reshape_and_cache_flash`（支持混合精度 `BF16->FP8` 缓存写回），全量 `243,862` 核 **WAPE 由 `20.24%` 降至 `4.06%`**（**MdAPE = `4.80%`**，`±20%` 命中率 **`92.45%`**），其中 `213,442` 个计算核 **WAPE 由 `21.93%` 降至 `4.28%`**（`±20%` 命中率 **`97.49%`**）、`15,210` 组跨卡通信对 **WAPE 由 `10.13%` 降至 `3.76%`**（`±20%` 命中率 **`92.26%`**），`B=1` 短长上下文 `Split-KV` `main vs combine` 瓶颈排序命中率达 **`100.00%`（`9,856 / 9,856`）**，14 组端到端请求 **TTFT MAPE = `1.68%`**、**TPOT MAPE = `1.12%`**、**8-Token E2E MAPE = `1.25%`（14/14 全部命中 `±5%`）**；与 `Uni³Sim` 上层调度引擎联合仿真后验对照实卡，重叠用例 **TPOT MAPE 由 `13.52%` 降至 `6.57%`**（显著优于 `Uni³Sim` 频比折算的 `18.44%`），**TTFT MAPE = `3.27%`**、**E2E MAPE = `3.72%`**。

---

## 2. 仓库目录结构

```text
.
├── README.md                                        # 项目总览与快速使用指南
├── pyproject.toml / .gitignore                      # Python 包工程配置与大体积实测产物忽略规则
├── Makefile / CMakeLists.txt                        # 底层 C++/CUDA 微探针编译配置
├── docs/
│   ├── 01_GPU硬件性能校准与Microbench设计规范.md      # 五大硬件域底层微探针实验设计规范
│   ├── 02_沐曦C550硬件实测与逆向数据报告.md           # 沐曦 C550 微探针实测数据 (M0~M5) 与算子盲测真值 (M6)
│   ├── 03_C550性能建模与寻优平台架构与推导规范.md      # 平台理论架构、参数拟合推导、耦合方程与 90 算子完整规范
│   ├── 04_算子性能建模与策略寻优讲解主线.md            # 五层算子抽象、四步推理收敛与唯一极值证明主线
│   ├── 05_代码架构深度解析与核心模块Review指南.md      # 模块化代码分层、核心数据结构、物理引擎拆解与 25 项 Review 清单
│   └── C550部署与测量记录.md                         # 三机 24 卡 C550 节点部署、微探针、单/多卡实测与 MCPTI 记录
├── perf_modeler/                                    # C550 白盒性能建模与策略寻优平台主体 (Python 3.9+)
│   ├── schemas/                                     # KernelSpec(含 physical_strides)、HardwareProfile、4档计时口径与报告契约
│   ├── calibration/                                 # 第 0~5 模块微探针库、白盒拟合器与三节点补测/RoCE 微探针集成器
│   ├── core/                                        # 模块化物理求解器 (memory_traffic/memory_model、cost_estimator/specialized_stage_services 等)
│   ├── catalog/                                     # LLM / 搜推 / AIGC 共 90 算子 × 20 配置 = 1800 用例构造与注册表
│   ├── extractor/                                   # 事前辅助开发 (symbolic_tensor/symbolic_runtime/dag_builder/pytorch_extractor + 11 特化提取)
│   ├── validation/                                  # 第 6 模块严格盲测验证器、Qwen3 派发映射器与 vLLM 图重放引擎适配器
│   ├── c550_harness/                                # 离线预测、24 卡原生流 Graph / MCCL / IBVerbs RoCE 核验与 MCPTI 驱动
│   ├── operator_timeline/                           # WebUI 工作台静态页面 (workbench.html / pool.html / index.html)
│   ├── tests/                                       # 防泄漏审计、单算子边界、PyTorch 自动提取器、vLLM 图重放与 1800 闭包单元测试 (55 个模块)
│   └── cli.py / operator_entry.py / webui.py        # 统一命令行入口、外部源码单算子入口与本地可视化工作台服务
├── examples/                                        # 20 行级标准 PyTorch 参考算子函数示例（RoPE+GQA / RMSNorm+SwiGLU / 稀疏原子散射）
├── c550_supplement_probes/
│   └── c550_gap_probes.cu                           # 面向 24 卡 C550 的 5 组原生补充微探针源码 (真实 mxc_mma 指令核验)
├── profiles/
│   ├── c550_raw_microprobes_m0_m5.json              # 第 0~5 模块微探针原始数据快照
│   ├── c550_supplement_probes_3nodes.json           # 三机 24 卡五组原生微探针 3,780 个原始样本与汇编记录
│   ├── c550_roce_24gpu_microprobe.json              # 三机 24 卡纯 GPU MR IBVerbs RoCE 环写微探针原始数据
│   ├── c550_layout_microprobe.json                  # 单算子独立物理布局与 ATen 主机派发延迟微探针原始数据
│   ├── c550_xcore1002_profile.json                  # 基础微探针校准档案 (含 8 项溯源记录)
│   └── c550_measured_profile.json                   # 集成三节点补测、24 卡 RoCE 与 ATen 派发微探针的完整校准档案 (含 16 项溯源记录)
├── include/
│   ├── core/                                        # 多指标同步中位数统计、每探针瞬时频率/功耗采样、自适应加密扫掠、持续后台压测与 S0/S1/S2 Schema
│   └── hal/                                         # 跨架构硬件指令抽象层 (hal_common.cuh / hal_nvidia_ptx.cuh / hal_metax_maca.cuh)
├── probes/                                          # 五大硬件域参数化探针 (01_compute ~ 05_consistency_atomics，全量基于 HAL 接口)
├── fitters/                                         # 白盒参数拟合层 (C++ profile_fitter.hpp + Python h200_profile_fitter.py)
├── modeler/                                         # 第二阶段统一算子寻优入口 (桥接 perf_modeler 五维策略搜索引擎)
├── runner/                                          # C++ 校准主程序入口
├── scripts/                                         # 84 个活跃评测、重评分、推理捕获与校验核脚本 (见 scripts/README.md)
│   └── archive/                                     # 366 个历史实验与排查脚本归档
└── build/                                           # 编译产物、盲测明细、vLLM 算子池证据与真机重评对比报告 (.gitignore 排除)
```

---

## 3. 本机开发与建模平台快速上手（零第三方依赖）

本机仅需标准 `Python 3.9+` 即可运行完整校准、盲测、单算子/自定义 JSON 建模寻优、1,800 用例离线评估、本地可视化工作台及全套自动化测试：

```bash
# 1. 运行全套单元测试（覆盖防数据泄漏审计、零算子硬编码检查、15 项硬约束、全 1800 例参考闭包形状校验与探针编译校验）
python3 -m unittest discover -s perf_modeler/tests -v

# 2. 从第 0~5 模块微探针及三节点补测/RoCE 微探针拟合生成 C550 / C600 校准档案，并打印参数白盒溯源与缺口审计表
python3 -m perf_modeler calibrate
python3 -m perf_modeler calibrate --supplement profiles/c550_supplement_probes_3nodes.json \
  --profile-out profiles/c550_measured_profile.json
python3 -m perf_modeler calibrate --arch c600

# 3. 在严格物理隔离的第 6 模块真实算子数据上执行盲测核验
python3 -m perf_modeler blind-validate --profile profiles/c550_measured_profile.json
python3 -m perf_modeler blind-validate --arch c600

# 4. 浏览内置 90 个算子清单（可按 --domain {llm_inference,search_rec,aigc} 与 --difficulty {simple,medium,complex} 过滤）
python3 -m perf_modeler list-ops

# 5. 对目录算子或外部自定义业务 KernelSpec JSON 执行寻优预测与瓶颈归因
python3 -m perf_modeler predict --profile profiles/c550_measured_profile.json \
  --op-id llm_c01_spec_tree_paged_fp8_gqa --config-index 10 --dump-spec-json build/sample_spec.json
python3 -m perf_modeler predict --profile profiles/c550_measured_profile.json \
  --spec-json build/sample_spec.json --report-out build/sample_report.json

# 6. 从 20 行标准 PyTorch 参考函数 + 样例输入一键提取 KernelSpec 并执行策略寻优（无需手写 JSON）
python3 -m perf_modeler extract-spec \
  --py-file examples/ref_rope_qknorm_gqa.py \
  --fn fused_rope_qknorm_gqa_ref \
  --inputs '{"q":{"shape":[2,32,1024,128],"dtype":"bf16"},"k":{"shape":[2,8,1024,128],"dtype":"bf16"},"v":{"shape":[2,8,1024,128],"dtype":"bf16"},"q_weight":{"shape":[128],"dtype":"bf16","role":"weight"},"k_weight":{"shape":[128],"dtype":"bf16","role":"weight"},"cos":{"shape":[1,1,1024,128],"dtype":"bf16"},"sin":{"shape":[1,1,1024,128],"dtype":"bf16"}}' \
  --profile profiles/c550_measured_profile.json \
  --spec-out build/extracted_rope_gqa_spec.json --predict

# 7. 本机离线一键跑完 90 算子 × 20 配置 = 1800 全量测试集，并对 1800 实测记录、单算子边界集、HF 与 vLLM 推理轨迹执行重评
python3 -m perf_modeler run-suite --profile profiles/c550_measured_profile.json \
  --mode offline-predict --max-candidates 240 \
  --json-out build/c550_1800_suite_predictions.json \
  --md-out build/c550_1800_suite_summary.md
python3 scripts/rescore_c550_verification.py
python3 scripts/rescore_qwen3_4b_single_ops.py
python3 scripts/rescore_qwen3_4b_replay.py
python3 scripts/rescore_qwen3_4b_vllm.py
python3 scripts/rescore_qwen3_8b_vllm.py
python3 scripts/rescore_qwen3_32b_tp2_vllm.py
PYTHONDONTWRITEBYTECODE=1 uni3sim/.venv/bin/python scripts/run_uni3sim_qwen3_32b_tp2_c550.py

# 7b. 一键运行 C550 7 大高真实度在线推理场景盲测套件（导出冻结工作负载 JSON、四方预测 JSON 与事前预言报告）
PYTHONDONTWRITEBYTECODE=1 uni3sim/.venv/bin/python -B scripts/run_c550_realistic_serving_suite.py

# 7c. 在 .110 C550 真机一键复现冻结工作负载（支持可选 --profile-steps START:END 抓取稳态全 rank Kineto 轨迹）并自动对标误差
# CUDA_VISIBLE_DEVICES=0,1 python3 scripts/c550_real_serving_bench.py \
#   --model /workspace/c550-perf-modeler/models/Qwen3-32B \
#   --workload build/c550_realistic_serving_suite/workloads/S1_qps3p5.json \
#   --out-dir build/real_c550_results
python3 scripts/compare_c550_serving_scenarios.py \
  --sim-json build/c550_realistic_serving_suite/simulation_predictions.json \
  --real-dir build/real_c550_results \
  --out-md build/c550_real_vs_sim_comparison.md \
  --out-json build/c550_real_vs_sim_comparison.json

# 8. 启动零依赖本地浏览器交互工作台（支持在线查看 90 算子、修改自定义 KernelSpec JSON 并实时对比 Top-3 策略）
python3 -m perf_modeler serve --port 8088
```

---

## 4. 三机 24 卡沐曦 C550 集群部署与真机核验指南

三台 C550 节点统一部署于 `/workspace/c550-perf-modeler`。宿主机使用已安装的 `MACA 3.7+`（`mxcc -gcc-version=11 -x maca -std=c++17 -O3 ... -lmcruntime`）编译并运行原生微探针，容器环境提供 `PyTorch / MCCL / IBVerbs`。完整运行命令、实际设备映射、共享负载说明与核验结果详见 [C550部署与测量记录.md](docs/C550部署与测量记录.md)：

```bash
cd /workspace/c550-perf-modeler

# 1. 在每台宿主机编译、反汇编核验并运行五组原生补充微探针（严禁退化为整数循环）
bash c550_supplement_probes/run_supplement.sh

# 2. 单卡算子 24 分片并行核验（NODE_RANK 依次取 0, 1, 2；启用原生 MACA 单流 Graph 捕获重放与冷态 Event 双口径）
docker exec -w /workspace/c550-perf-modeler -e NODE_RANK="$NODE_RANK" \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e C550_PYTHON=/opt/conda/bin/python \
  -e OMP_NUM_THREADS=1 c550-probe bash scripts/run_single_node.sh

# 3. 多卡集合与跨机 RoCE 通信算子核验（单机 2/4/8 卡在节点 0 执行；三机 16 卡或 24 卡纯显存 RoCE 环按节点号 0, 1, 2 启动）
C550_HOST=$(hostname) bash scripts/run_dist_world.sh 8 0
C550_HOST=$(hostname) C550_ROCE_HCA="$HCA" OMP_NUM_THREADS=1 bash scripts/run_dist_heterogeneous16.sh "$NODE_RANK"
bash scripts/run_roce_memory_only.sh "$NODE_RANK"

# 4. 合并全部单卡分片与分布式通信分片 JSON，输出全集 1800 例双口径误差统计与最大偏差 Top-20 闭环诊断表
python3 -m perf_modeler merge-shards \
  --shard-glob "build/shards/c550_shard_*.json" \
  --json-out build/c550_24gpu_merged_verification.json \
  --md-out build/c550_24gpu_merged_summary.md
```

---

## 5. NVIDIA H200 (`sm_90a`) 真机编译、机器码核验与全套校准流程

仓库内置重构后的四层模块化 GPU 硬件校准器（`include/core` + `include/hal` + `probes` + `fitters`），默认针对 **NVIDIA H200 (`sm_90a`)** 编译，同时支持切换 `GPU_ARCH=sm_80` 或通过 `hal_metax_maca.cuh` 对接 `xcore1002`：

```bash
# 1. 编译全部 17 个 CUDA 编译单元（默认 GPU_ARCH=sm_90a，开启 -O3 -std=c++17）
make -j

# 2. 静态核验全部 80 个核函数（默认强制 100% 模板实例 SASS 指令核验 + 未覆盖 probe_* 符号审计）
make verify-isa

# 3. 先跑快速冒烟校准（约 1~3 分钟），确认各子系统探针、TMA 流水、自适应扫掠与每探针频率采样正常
make run-quick

# 4. 执行完整精度校准（建议条件允许时先执行 nvidia-smi -lgc 锁定核心频率），导出 H200 原始校准档案
make run-full
# 输出文件：profiles/h200_sm90a_profile.json（含 S0/S1/S2 分层标签、per_probe_telemetry 与 calibrated_model_summary）

# 5. 按需单独运行指定子域或单探针套件，或传入真实网卡 BAR0 UAR 映射地址测 IBGDA 门铃
./build/gpu_calibrator --suite tma --output profiles/h200_tma_only.json
./build/gpu_calibrator --suite dma_overlap --output profiles/h200_overlap.json
./build/gpu_calibrator --suite ptx_rdma --ibgda-uar-bar-addr 0x7f0000000000 --output profiles/h200_ibgda_hw.json

# 6. 将 H200 实测 JSON 经白盒拟合器转换为第二阶段寻优器 HardwareProfile，并直接驱动算子策略寻优
make fit-h200-profile
python3 -m modeler predict --profile profiles/h200_modeler_profile.json \
  --op-id llm_c01_spec_tree_paged_fp8_gqa --config-index 10
```

---

## 6. 核心设计文档索引

1. [01_GPU硬件性能校准与Microbench设计规范.md](docs/01_GPU硬件性能校准与Microbench设计规范.md)：五大硬件子系统底层微探针实验原理与防编译器优化失真规范。
2. [02_沐曦C550硬件实测与逆向数据报告.md](docs/02_沐曦C550硬件实测与逆向数据报告.md)：沐曦 C550 全套实测数据表（第 0~5 模块微探针与第 6 模块算子实测真值）。
3. [03_C550性能建模与寻优平台架构与推导规范.md](docs/03_C550性能建模与寻优平台架构与推导规范.md)：三层解耦理论、统一 `KernelSpec` 字段规范、16 项硬淘汰谓词、8 项白盒参数拟合推导、五大子系统耦合耗时方程、90 算子完整分类表及基于 `mcprof` 的返工迭代标准流程。
4. [04_算子性能建模与策略寻优讲解主线.md](docs/04_算子性能建模与策略寻优讲解主线.md)：面向架构分享与方法论对齐的五层算子抽象、四步渐进确定法与三点唯一最优性证明。
5. [05_代码架构深度解析与核心模块Review指南.md](docs/05_代码架构深度解析与核心模块Review指南.md)：模块化仓库拓扑、四处核心拆分设计、前端符号提取与物理子系统源码导读、工程质量门禁与 25 项分层 Code Review 清单。
6. [C550部署与测量记录.md](docs/C550部署与测量记录.md)：三机 24 卡 C550 节点部署、微探针补测、单/多卡实测与 MCPTI 记录。
