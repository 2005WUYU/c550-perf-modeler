# 国产 AI 加速卡（平头哥 PPU-ZW810E / 昆仑芯 P800 / 华为昇腾 910C）硬件逆向与微基准校准套件

本目录包含面向三款国产 AI 加速卡量身定制的 `M0 ~ M6` 全模块微基准校准探针与自动化测试脚本，全部产出数据直接对接主工程 `perf_modeler` 白盒参数拟合器（`perf_modeler/calibration/domestic_fitter.py`）与第 6 模块严格盲测验证器（`perf_modeler/validation/domestic_module6_blind_validator.py`）。

## 1. 目录结构

- `ppu_zw810e/`
  - `ppu_calibrator.cu`：基于原生 HGGC / CUDA C++ 编写的 `M0 ~ M6` 裸硬件微基准（190 个网格点，含 `clock64()` 指令级延迟、`wmma` 16×16×16、`cp.async` vs `LDG+STS`、13 点 256 MiB 经验 Roofline、`4 × 1 GiB` 轮换 HBM 带宽、64 MiB L2 工作集扫描、全局/共享原子阶梯与第 6 模块算子对照）。
  - `ppu_supplement.cu`：补充精度探针（含跨次启动保留游标 `d_idx` 的有状态 Sattolo 全环指针追逐以消除 `64 MiB` L2 前缀驻留效应、运行期不透明整数与标量 FP16 指令延迟、运行期零值 Shared Bank 冲突精确扫描）。
  - `ppu_lib_and_comm_bench.py`：单卡 `acompute` / `cuBLAS` 全精度矩阵算力、6 秒持续满载功耗墙核验、`NV2` 双卡 P2P 单双向带宽及独立子进程 `PCCL` 2 卡 `AllReduce` 与计算通信双流重叠测试。
- `kunlun_p800/`
  - `p800_calibrator.py`：面向昆仑芯 P800 OAM（`KL3 / XPU3`，`12 Clusters × 64 Cores`，`96 MiB L3 Cache`）的完整 `M0 ~ M6` 校准脚本；针对 `torch_plugin` 将 `Event.elapsed_time()` 置零的特性实现流式流水差分计时 `(T(K) - T(1)) / (K - 1)`，针对 64 核锁步自旋锁原子挂起风险设计子进程超时保护，覆盖多级 `XPULink`（同 NUMA `XL`、跨 NUMA `XL`、跨 Socket `SYS`）P2P 与 2/4/8 卡 `BKCL` `AllReduce` 及计算通信并发重叠。
  - `p800_results.json`：`p800-1-120` 真机完整实测原始数据。
- `ascend_910c/`
  - `ascend910c_calibrator.py`：面向华为昇腾 910C（`Ascend910_9382`，单物理卡双 Die，单 Die `24 AIC + 48 AIV`、`192 KiB UB`、`512 KiB L1`、`192 MiB L2 Cache`）的完整 `M0 ~ M6` 校准脚本；包含单 Die 与同卡双 Die（`Chip 0 + Chip 1`）6 秒持续满载功耗墙对比、`AIC + AIV` 异构双流并发重叠、片内 `SIO` vs 跨卡 `HCCS_SW` P2P 及 2/4/8/16 Die `HCCL` `AllReduce`。
  - `ascend910c_results.json` 与 `ascend910c_supplement.json`：`910c-176` 真机完整实测数据与连续块 `MTE2` `192 MiB` L2 扫描、双 Die 满载功耗（`944 W`）及 Triton 硬件 `Gather / Scatter-Add` 补测数据。

## 2. 测量防失真规范（已固化进代码）

1. **网格规模与时间预算前置打印**：每个测试脚本启动时打印 `[PLAN]` 总网格点数与预计耗时，杜绝盲目大网格超时扫掠。
2. **冷启动动态爬频消除**：PPU 空闲降频至 `200 MHz`（满载 `1,700 MHz`），昇腾 910C 空闲降频至 `800 MHz`（满载 `1,800 MHz`）。所有计时点前强制执行 `200 ms` 同配置预热 + `3` 次热身丢弃，并单独采集 `0 ms` 冷态 vs `200 ms` 预热对照数据。
3. **超大末级缓存（64 MiB ~ 192 MiB）穿透保护**：
   - 持续 HBM 带宽统一使用 `4 × 1 GiB = 4 GiB` 轮换缓冲区；
   - 经验 Roofline 采用 `256 MiB ~ 512 MiB` 读写工作集并在每轮计时前冲刷末级缓存；
   - Sattolo 单环指针追逐跨启动传递游标 `cur = d_idx[0]`，消除每次从 `idx = 0` 重跑导致前 `h` 跳节点被 `64~192 MiB` 末级缓存全部命中的假象。
4. **功耗墙与正反序漂移审计**：模块间插入 `1.5 ~ 2.5 s` 冷却间隔，关键带宽与矩阵规模执行正序 + 逆序双向锚点复测，并采集 6 秒持续满载频率/功耗/温度轨迹。
5. **多进程集合通信序列严格对齐**：所有分布式预热循环采用全 rank 确定性固定迭代次数，并在子进程独立初始化通信上下文，避免按本地墙钟循环造成跨 rank 序列号偏差。

## 3. 本地白盒校准与盲测命令

```bash
# 导出 M0~M5 物理隔离微探针快照与 HardwareProfile JSON
python3 -m perf_modeler calibrate --arch ppu
python3 -m perf_modeler calibrate --arch p800
python3 -m perf_modeler calibrate --arch ascend910c

# 在物理隔离的第 6 模块算子真值上执行盲测验证
python3 -m perf_modeler blind-validate --arch ppu
python3 -m perf_modeler blind-validate --arch p800
python3 -m perf_modeler blind-validate --arch ascend910c
```
