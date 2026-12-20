# 用 TileSight 复核周期排程

这里直接运行 [tile-ai/TileSight 的 75428c4](https://github.com/tile-ai/TileSight/tree/75428c41b7a1127497151a3db4316a1223d342cf) 中的独立周期排程器。完整版本为 `75428c41b7a1127497151a3db4316a1223d342cf`。这项对照只用于 CPU 验证，未替换默认求解器，也不需要 GPU 或任何架构参数。

下列三个文件按上游路径原样保留。[SHA256SUMS](SHA256SUMS) 记录它们的 SHA-256。

- [LICENSE](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/LICENSE) 为 MIT 许可证，Copyright (c) 2026 Zhiwen Mo。随代码保留完整版权与许可声明。
- [tilesight/modeling/_pipeline/periodic_schedule.py](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/_pipeline/periodic_schedule.py) 包含依赖约束、缓冲令牌、排他资源预留与可行周期排程。
- [tests/test_periodic_schedule.py](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tests/test_periodic_schedule.py) 是该模块的上游测试。

## 复现

从 `gpu_perf_sim` 目录执行。项目需要 Python 3.10 以上及 NumPy。对照脚本固定使用差分约束求解器。完整上游测试还需 pytest 与 SciPy。请使用没有安装其他同名 TileSight 包的环境。

```bash
(
  cd validation/upstream/tilesight
  sha256sum --check SHA256SUMS
  PYTHONPATH=. python3 -m pytest -o addopts= -q tests/test_periodic_schedule.py
)
PYTHONPATH=src python3 validation/upstream/tilesight/compare.py
```

[conftest.py](conftest.py) 仅在本目录内启动 pytest 时启用上游测试，避免混入项目常规回归。[compare.py](compare.py) 与 conftest.py 是本项目的适配代码。

## 能回答的问题

II 是连续两次迭代启动时间之差。只比较周期稳态，时间单位为 ns。输入是两个小型合成图，未采集设备时延。

| 图 | 本项目依赖 II | TileSight 依赖 II | TileSight 资源下界 | TileSight 最短可行 II |
|---|---:|---:|---:|---:|
| 三个阶段各占两种独占资源 | 0 | 0 | 2 | 3 |
| 跨两次迭代的依赖环 | 6 | 6 | 2 | 6 |

第一行复现[上游测试](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tests/test_periodic_schedule.py#L150-L181)。每种资源都被占用 2 ns，任意两阶段却至少争用一种资源，所以三个各耗时 1 ns 的阶段必须错开。第二行两个阶段的延迟分别是 5 和 3 ns，额外等待分别为 1 和 3 ns。总延迟 12 ns 分布在两次迭代上，6 ns 的依赖下界可以实现。

本项目的 [evaluate_repeated_dag](../../../src/gpu_perf_sim/op_sim/scheduler.py#L421) 在这里仅计算显式依赖。比较时将源节点稳态延迟加上边的额外等待，转成上游所需的起点到起点间隔。资源占用时长由实验另行给定，只交给 TileSight。第一行的 2 与 3 都由上游计算，不能据此断言项目对真实 C550 内核低估了 1 ns。

目前未映射隐含串行流、同步屏障、共享带宽、设备并发量或首尾开销，因而不能从任意 ProgramPlan 直接生成这种独占资源图。脚本要求两组精确搜索均完整并核对返回值，若条件不满足会报错。
