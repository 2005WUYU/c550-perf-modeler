# NVIDIA B300 (Blackwell Ultra, `sm_103a`) 硬件特性分析与参数采集维度拆解

本文档系统拆解 NVIDIA B300 (Blackwell Ultra / Compute Capability `10.3`) 的硅片微架构变化、ISA 边界及全栈 5 大子系统微基准采集细节，指导 `b300_gpu_perf_calibrator` 的设计与上机实测数据分析。

---

## 一、参数采集的底层意义与核心原则

1. **零外部先验原则**：禁止直接填写规格书峰值，所有延迟、吞吐、保留率与拐点指数均来自硬件实测微探针和最小二乘白盒拟合。
2. **S0 / S1 / S2 软件栈耦合度三级隔离**：
   - `S0`（硅片物理不变量）：L1/L2/TMEM 容量、单指令真实依赖链延迟、HBM 空载延迟、Little's Law $V_{1/2}$。
   - `S1`（裸指令与编译器上限）：`tcgen05.mma`、`ex2.approx.bf16x2`、TMA、Smooth-Roofline $L^p$ 指数。
   - `S2`（驱动与 Copy Engine 特性）：PCIe CE H2D/D2H、CE D2D 与 SM 计算竞争干扰、IBGDA 门铃路径。
3. **跨架构 HAL 统一抽象**：所有内联 PTX（含 `tcgen05`、TMEM、CLC、NVFP4 CVT）集中于 `include/hal/hal_nvidia_ptx.cuh`，探针层（`probes/`）保持零内联汇编与零硬编码 `warp=32` 掩码，并通过 `scripts/verify_isa.py` 对 100% 模板实例执行 SASS 反汇编强校验。

---

## 二、NVIDIA B300 (`sm_103a`) 微架构核心特征与 H200 (`sm_90a`) 关键差异

| 维度 | NVIDIA H200 (`sm_90a`) | NVIDIA B300 (`sm_103a`, Blackwell Ultra) | 采集器适配要点 |
| :--- | :--- | :--- | :--- |
| 封装与芯片拓扑 | 单 Die（132 SM） | 双 Die NV-HBI 10 TB/s 互联暴露为统一 GPU（最高 160 SM / 80 per Die） | 增加多 SM L2 跨 Die 延迟分布探针 `probe_l2_multism_die_asymmetry_kernel` |
| Tensor Core 架构 | 第 4 代 `wgmma.mma_async`（WarpGroup 128 线程协同发起，累加器驻留通用寄存器） | 第 5 代 `tcgen05.mma`（单线程发起，`cta_group::1` 与跨双 SM `cta_group::2`），**移除 `wgmma`** | 严格隔离 `HAL_NV_HAS_SM90_ONLY` 与 `HAL_NV_HAS_SM100_ALL`，新增 1SM/2SM 全精度实测 |
| 片上专用内存 | 每 SM 256 KiB 统一 L1/SMEM | 每 SM 256 KiB 统一 L1/SMEM **+ 256 KiB 独立 Tensor Memory (TMEM: 128×512×32b)** | 新增 `tcgen05.alloc/dealloc/ld/st/cp` 及 TMEM/MMA 重叠度测试 |
| 算力重心与 ISA 细节 | FP8=1,979 TFLOPS, BF16=989 TFLOPS, INT8 wgmma 可用, FP64=67 TFLOPS | 新增硬件块缩放 **NVFP4 (`mxf4nvf4`, E2M1 + UE4M3)** 峰值 13.5–15 PFLOPS；FP8=4,500T；BF16=2,250T；**`sm_103a` 硬件移除 `tcgen05.mma.kind::i8`**；FP64 大幅降配 | `tcgen05.mma.kind::i8` 按 `!HAL_NV_HAS_SM103_ALL` 隔离；保留 `warp mma.sync s8` 与 `f64` 测试 |
| SFU `MUFU.EX2` 单元 | 单倍 `ex2.approx.ftz.f32` | **MUFU `ex2` 吞吐翻倍**以加速 Softmax，支持 `ex2.approx.f16x2` 与 `ex2.approx.ftz.bf16x2` | 在 `sfu_bench.cu` 与 `pipeline_concurrency_bench.cu` 中单独采集 `f16x2` / `bf16x2` |
| L2 Cache 容量与带宽 | 50–60 MiB | 126–144 MiB 统一共享 L2 | 修复旧版 `curr=0` Sattolo 指针追踪缺陷，改用有状态 `d_cursor` 与并行预热，上限扩展至 `max(512 MiB, 4*L2)` |
| 显存与互联 | 141 GB HBM3e (~4.8 TB/s), NVLink 4.0 (900 GB/s) | 288 GB HBM3e (~8.0 TB/s), NVLink 5.0 (1.8 TB/s 双向) + NVLS `multimem` | P2P 缓冲区按 NVLink 5.0 扩大，SM 扩展扫描至 64/128/`sm_count`；Cluster 组播扩展至 16 |
| 新硬件调度与异步传输 | TMA + Cluster DSMEM | 新增 **Cluster Launch Control (`clusterlaunchcontrol.try_cancel`)** 与 `st.async.shared::cluster` | 在 `intra_sm_movement_bench.cu` 中单独定量采集其周期与带宽 |

---

## 三、五大采集域详细拆解与实现清单

### 1. Compute 子系统 (`probes/01_compute/`)
- **单指令延迟与吞吐 (`single_isa_bench.cu`)**：保留全部 19 条基础指令（FP32/FP64/FP16x2/BF16x2/INT32/INT64/LOP3/SHF/CVT），并在 SM100+ 激活 Blackwell 硬件 NVFP4 转换链 `cvt.rn.satfinite.e2m1x2.f32` -> `cvt.rn.f16x2.e2m1x2` (`cvt.rn.e2m1x2.f32`)。
- **SFU 特殊函数 (`sfu_bench.cu`)**：在 `f32` MUFU 与 IEEE 数学库对照基础上，新增 `ex2.approx.f16x2`、`ex2.approx.ftz.bf16x2` 与 `tanh.approx.bf16x2`，验证 B300 双倍 `MUFU.EX2` 硬件翻倍幅度。
- **Tensor Core (`tensor_core_bench.cu`)**：
  - 修复 `probe_warp_mma_kernel` 中 `d0..d3` 多元素累加反 DCE 逻辑，防止 `m16n8k32.e4m3` 被裁剪。
  - 新增 `probe_tcgen05_mma_1sm_kernel`（`cta_group::1`）与 `probe_tcgen05_mma_2sm_kernel`（`cta_group::2`，通过 `cudaLaunchKernelEx` 绑定 `clusterDim={2,1,1}`），覆盖 BF16 (`N=128/256`)、FP16 (`N=128/256`)、TF32、FP8 E4M3 (`F32`/`F16` 累加器)、NVFP4 E2M1（SMEM 缩放因子经 `tcgen05.cp` 传入 TMEM 槽位），并在 `sm_100a` 上测试 `kind::i8`（`sm_103a` 自动跳过）。
- **流水线并发 (`pipeline_concurrency_bench.cu`)**：新增 `probe_tcgen05_tmem_overlap_kernel`，量化 `tcgen05.mma` 与邻近 Warp 并发执行 `{SFU ex2.f32, SFU ex2.bf16x2, FP32 FMA, CVT e2m1x2, TMEM tcgen05.ld}` 时的效率因子 $\eta$。
- **实证 Roofline (`roofline_sweep_bench.cu`)**：新增 `kBlackwellTcgen05Bf16` 与 `kBlackwellTcgen05Fp4` 两套计算流水线，跨越 HBM Cold、L2 Resident 与 Shared Memory 三个内存层自适应精化拐点。

### 2. Memory 子系统 (`probes/02_memory/`)
- **有状态 Sattolo 指针追踪与 L2 穿透修复 (`hierarchy_topology_bench.cu`)**：
  - 修复 H200 遗留缺陷：引入跨 Launch 持久化的单字节/8B 游标 `d_cursor` 并保持 128B 节点步长；当工作集 $\le 2 \times \text{L2}$ 时由 `warmup_pchase_ring_lines_kernel` 并行填满 L2 标签；当工作集 $> 2 \times \text{L2}$ 时先刷新 L2，再沿同一单环连续推进游标，确保大工作集完全打穿 126–144 MiB L2 进入真实 HBM 延迟区间（同时修复 `loaded_latency_vs_bandwidth` 在 `bg_blocks == 0` 时的 L2 污染问题）。
- **双 Die L2 跨 Die 延迟分布**：在全 SM（至多 160 SM）并发采样各 SM 对同一 L2 切片数组的访问延迟分位数（P10 / P50 / P90），提取 NV-HBI 跨 Die 惩罚差值。
- **DSMEM 与访存模式矩阵**：将 `supports_cluster_dsmem()` 开放至 `sm_100a/sm_103a`，并保持 32-way Shared Bank、向量宽度、Stride 与交错 2R1W 全矩阵实测。

### 3. Movement 子系统 (`probes/03_movement/`)
- **TMEM 与新原语 (`intra_sm_movement_bench.cu`)**：开放 `stmatrix` 至 SM90+；新增 `probe_tmem_bw_kernel` 测量 `tcgen05.ld.32x32b.x16`、`tcgen05.st.32x32b.x4`、`tcgen05.cp.32x128b.warpx4` 带宽，新增 `probe_clc_try_cancel_kernel` 与 `probe_st_async_cluster_kernel`。
- **TMA (`tma_bench.cu`)**：开放至 `supports_tma()`（SM90+），并在 Cluster Multicast 组播扫描中增加 `Cluster = 16`（启用 `cudaFuncAttributeNonPortableClusterSizeAllowed`）。
- **DMA 与计算重叠 (`dma_and_overlap_bench.cu`)**：为 `probe_sustained_tc_compute_kernel` 与 `probe_streaming_tc_gemm_kernel` 加入 `tcgen05` 分支，确保在 B300 上测量的是 Copy Engine 与第 5 代 Tensor Core 真实流式 GEMM 的竞争降速。

### 4. Interconnect & Consistency (`probes/04_*` & `probes/05_*`)
- 放开 Cluster DSMEM Ring（含 Cluster=16）、NVLS `multimem`、TMA RDMA 接收一致性、`.cluster` 作用域原子/Fence 与 `bf16x2` 原子至 Blackwell；NVLink 5.0 P2P 缓冲区升至 128–512 MiB 并扩展 SM 并发扫描至 64 / 128 / `sm_count`。

---

## 四、上机运行与验证要求

1. **工具链要求**：B300 (`sm_103a`) 需要 **CUDA Toolkit 12.9+ / 13.0+**（若节点为 CUDA 12.8，`run_b300_calibration.sh` 会自动降级 `GPU_ARCH=sm_100a` 编译运行）。
2. **SASS 静态审计**：编译后立即执行 `python3 scripts/verify_isa.py build/gpu_calibrator --arch sm_103a`，确认 `UTCMMA`/`LDTM`/`STTM`/`UTCCP`/`UCLCCANCEL`/`UTMALDG` 等核心硬件指令 100% 保留，同时 `wgmma` 与 `sm_103a` 排除的 `tcgen05.i8` 按规则安全隔离。
3. **白盒拟合**：通过 `fitters/b300_profile_fitter.py` 自动产出 `HardwareProfile`（含 `mma_nvfp4`、`sfu_exp2_bf16x2`、TMEM 带宽与双 Die L2 扩展元数据），直接接入 `perf_modeler`。
