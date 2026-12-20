# GPU 性能模拟器与 C550 验证

**最终目标是跨模型、跨推理框架的端到端性能预测。** 借卡时采集画像和验证执行。还卡后，给定模型、框架配置、目标硬件和请求场景，估计用户可见的时延、吞吐和峰值显存，并解释瓶颈。框架预计执行的方案和允许优化时的可达性能要分别报告。

当前实现处于算子层，可从数学表达式出发在 CPU 上分析受支持的单卡计算、比较执行计划。模型或框架改变时，同一段数学可能重新拆分或融合，所以核心按计算与访存机制建模。通用框架导入、运行时调度与整模前瞻预测尚未打通。

首次接手请先读[当前任务](NEXT_PROMPT.md)，再读[开发交接](HANDOFF.md)，了解产品目标、输入输出、失败记录和复跑步骤。准备引入外部代码时，先查[上游源码核查](validation/upstream/SOURCE_REVIEW.md)与[已接入的实现](validation/upstream/README.md)。

## 先跑一次离线预测

需要 Python 3.10 以上和 NumPy 1.22 以上。下面从仓库根目录开始执行，不需要 GPU 或 MACA。还原脚本先核对 SHA-256，遇到与快照不同的本地文件时会保留原文件并中止。

```bash
cd gpu_perf_sim
python3 profiles/restore.py
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
python3 examples/offline.py
python3 examples/offline.py --rows 997 --width 4093
python3 examples/offline.py --json
```

[示例源码](examples/offline.py) 的 `row_sum` 给出 `Y[i] = sum_j abs(X[i,j])` 的数学定义。可以修改它来试别的表达式。模拟器推导依赖、生成候选、检查合法性并按链式入队时间选方案。使用 `--json` 可以查看搜索覆盖、入选计划、每个阶段的资源占用、L2 状态和峰值临时内存。

使用 C550 v1.3 画像和轮转输入时，两组分别评价了当前搜索空间内的全部 27 项与 45 项。下面是模型预测，单位为微秒。

| 输入形状 | 纯核 | 连续入队均摊 | 图重放 |
|---|---:|---:|---:|
| 1024 × 4096 | 14.027 | 17.227 | 27.643 |
| 997 × 4093 | 17.448 | 20.648 | 31.064 |

三列是不同执行方式下的时间，不能相加。穷举只能找到模型在给定空间内的首选。[第三轮真机复核](validation/plan_check/ROUND3.md)中，这两组首选实测分别比三个实现中最快的慢 51.32% 和 3.99%。另测四个新尺寸，12 个实现数值都通过，但四次首选均落后于对照，损失中位数为 30.35%。当前模型仍不适合独立做最终选型。

## 跨调用串行预测

[串链验证报告](validation/SERIAL.md)给出了两段数学定义如何传递中间张量、计价一次整图重放，以及怎样用 SimPy 模拟主机派发。中间写覆盖由 ISL 验证。本实验按各自的连续入队时间选择计划。要按纯核时间搜索，用 `run = simulate_serial(specs, hw, selection_objective="pure_kernel")`，通过 `run.T_hw_attainable_us` 和 `run.resource_bill()` 读取时间和资源。示例中的主机耗时是假设，仅用于敏感性分析。

从本目录运行以下命令。依赖只写入新建的临时目录。

```bash
deps=$(mktemp -d)
python3 -m pip install --target "$deps" --only-binary=:all: islpy==2026.2.2 simpy==4.1.1
export PYTHONPATH="src:$deps" OPENBLAS_NUM_THREADS=1
python3 profiles/restore.py
python3 -m validation.serial_experiment --stream
```

## 复现和验证

下列命令在本目录执行。测试需要 pytest。第一条命令运行 Git 轻量版 CPU 测试。缺少可选依赖时会跳过相应的串链用例。第二条命令复算六组归约的访存明细。其余命令从数学式生成一份预测记录，内含首选和两项实验对照。

```bash
python3 -m pytest -q $(cat validation/offline_tests.txt)
python3 validation/plan_check/explain_folds.py
out=$(mktemp -d)
python3 -m gpu_perf_sim.validation.plan_check freeze reduce "$out"
ls "$out/reduce.json"
```

- [方法与代码对照](RESEARCH_MAP.md)说明如何把编译器前端、策略搜索、物理建模和验证后端接起来。
- [直接复用的上游代码与复现步骤](validation/upstream/README.md)涵盖 ISL 归约规范化、TileSight 周期排程和 Microsoft BitBLAS 临时内存分配。ISL 需要显式启用，另两项用于独立复核，均不改变默认离线结果。
- [首轮真机记录](validation/plan_check/REPORT.md)和[结果表](validation/plan_check/C550-first-validation.csv)保留数值失败与对照实验。[第二轮结果表](validation/plan_check/C550-round2.csv)区分同调度复算、新搜索与历史计时。[第三轮](validation/plan_check/ROUND3.md)补齐第二轮 18 个核的[真机数值检查与计时记录](validation/plan_check/r3/measurements.csv)，并单列改动后的[归约对照](validation/plan_check/r3/folds/read_paths.csv)。
- 首轮 4096³ 的两个原版 CPU 搜索已经跑完。[B 的下标为 k,n](validation/plan_check/square_nn-original-check.json) 和 [B 的下标为 n,k](validation/plan_check/square_nt-original-check.json) 两组均与各自压缩计算的预测文件逐字节相同。该检查只验证两种计算路径的一致性。
- [验证后端说明](validation/plan_check/README.md)面向持有工具链或完整档案的使用者。它只支持部分表达式与调度。常规离线预测不依赖编译器和真机标签。

Git 中提供源码、测试、压缩的画像与勘误、报告和小型结果表。原始采集档案、二进制、汇编、历史测试夹具和整轮运行目录保留在 Git 之外。历史报告中引用这些文件的重放命令和完整回归需要对应的本地档案。
