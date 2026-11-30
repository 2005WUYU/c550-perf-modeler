# NVIDIA H200 (`sm_90a`) 硬件性能校准工具包（独立部署版）

本目录为面向 **NVIDIA H200 (`sm_90a`)** 独立抽取打包的底层硬件性能校准与白盒参数拟合套件，零第三方依赖（仅需 `CUDA 12.3+` 工具链与 `Python 3.8+` 标准库），可直接上传至 H200 服务器解压编译运行。

---

## 1. 目录结构

```text
h200_gpu_perf_calibrator/
├── README.md                                        # H200 真机编译、核验与采集指南
├── Makefile / CMakeLists.txt                        # 构建配置（默认 GPU_ARCH=sm_90a）
├── run_h200_calibration.sh                          # H200 一键环境检查 + 编译 + SASS核验 + 采集脚本
├── docs/
│   └── 01_GPU硬件性能校准与Microbench设计规范.md      # 五大硬件域底层微探针实验设计规范
├── include/
│   ├── core/                                        # 多指标同步中位数、每探针频率/功耗采样、自适应加密扫掠、持续后台压测与 S0/S1/S2 Schema
│   └── hal/                                         # 跨架构硬件指令抽象层 (hal_common.cuh / hal_nvidia_ptx.cuh / hal_metax_maca.cuh)
├── probes/                                          # 五大硬件子系统共 16 个微探针模块（计算 / 存储 / 搬运与TMA / 互联与RDMA / 一致性与原子）
├── fitters/                                         # 白盒参数拟合器（C++ profile_fitter.hpp + Python h200_profile_fitter.py）
├── runner/
│   └── main.cu                                      # 命令行主入口
├── scripts/
│   ├── verify_isa.py                                # 80 核全模板实例静态 SASS 机器码核验器
│   └── verify_sass.py                               # 兼容入口脚本
└── profiles/                                        # 校准 JSON 档案输出目录
```

---

## 2. H200 真机快速运行

### 方式一：一键全流程脚本（推荐）

```bash
tar -xzf h200_gpu_perf_calibrator.tar.gz
cd h200_gpu_perf_calibrator

# 若仅需 1~3 分钟快速冒烟验证：
bash run_h200_calibration.sh --quick-only

# 执行完整编译 + 100% 模板实例 SASS 核验 + 快速冒烟 + 完整校准 + 白盒拟合：
bash run_h200_calibration.sh

# 指定卡号（例如在 8 卡节点上指定第 2 张卡）：
DEVICE_ID=2 bash run_h200_calibration.sh
```

> 若具备宿主机 root 权限，建议在正式完整校准前执行频率锁定，消除长时满载热降频波动：
> ```bash
> sudo nvidia-smi -pm 1
> sudo nvidia-smi -lgc 1830,1830
> ```

### 方式二：分步手动执行

```bash
# 1. 编译全部 17 个 CUDA 编译单元（默认 GPU_ARCH=sm_90a）
make clean && make -j

# 2. 静态核验全部 80 个核函数（强制 100% 模板实例 SASS 指令核验 + 未注册 probe_* 符号拦截）
make verify-isa

# 3. 快速冒烟校准 -> profiles/h200_quick_profile.json
make run-quick

# 4. 完整精度校准 -> profiles/h200_sm90a_profile.json
make run-full

# 5. 拟合导出第二阶段寻优器所需的 HardwareProfile -> profiles/h200_modeler_profile.json
make fit-h200-profile
```

---

## 3. 按子套件抽测与高级命令行参数

`./build/gpu_calibrator` 支持按五大域或单个子模块独立采集：

```bash
# 单独测试 Hopper TMA 引擎（MLP=1/2/3 多级流水、2D Swizzle、4D im2col、Cluster Multicast）
./build/gpu_calibrator --device 0 --suite tma --output profiles/h200_tma.json

# 单独测试流式 Tensor Core GEMM 与 Copy Engine 并发干扰
./build/gpu_calibrator --device 0 --suite dma_overlap --output profiles/h200_overlap.json

# 单独测试 Sattolo 缓存层次、双分区 L2 与带载延迟（Loaded Latency）
./build/gpu_calibrator --device 0 --suite hierarchy --output profiles/h200_hierarchy.json

# 若环境具备真实网卡 PCIe BAR0 UAR 映射地址，可覆写默认主机锁页模拟模式测 IBGDA 门铃：
./build/gpu_calibrator --device 0 --suite ptx_rdma \
  --ibgda-uar-bar-addr 0x7f0000000000 \
  --output profiles/h200_ibgda_hw.json
```

全部支持的 `--suite` 取值：
- **顶层套件**：`all` | `compute` | `memory` | `movement` | `interconnect` | `consistency`
- **单项子套件**：`isa` | `sfu` | `tensor` | `concurrency` | `roofline` | `hierarchy` | `access` | `hazards` | `special` | `intra_move` | `tma` | `dma_overlap` | `nvlink` | `ptx_rdma` | `fences` | `atomics`

---

## 4. 采集完成后需取回的产物文件

在 H200 真机运行完毕后，只需将 `profiles/` 目录下的两个 JSON 文件拷回即可：
1. `profiles/h200_sm90a_profile.json`：五大硬件子系统完整原始实测数据、S0/S1/S2 软件栈分层标签、每探针瞬时频率/温度/功耗轨迹（`per_probe_telemetry`）与 C++ 侧校准摘要（`calibrated_model_summary`）。
2. `profiles/h200_modeler_profile.json`：经白盒公式与最小二乘曲线拟合生成的第二阶段算子寻优器输入档案（含参数溯源记录与拟合残差）。
