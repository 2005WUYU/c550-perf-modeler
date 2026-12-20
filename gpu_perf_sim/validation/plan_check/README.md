# C550 候选计划验证

在项目根目录运行。预测端仍然只接受数学工作负载、硬件画像和执行环境。这个目录与 `src/gpu_perf_sim/validation/plan_check` 限于验证，两种生成器只支持指定的数学式和单核调度子集。不能从任意 ProgramPlan 复原标量表达式。无法按计划生成、编译或校验时，保留原候选和失败原因。

## 还卡后重查

只需本项目的 Python 依赖和原始 v1.3 画像，建议使用本轮 Python 3.10 环境。以下命令校验归档内的 SHA-256 清单，重建 CPU 参考与实测输出，重算轮转输入中位数及请求量核对表，并导出 38 行结果。

```bash
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=2
python3 validation/plan_check/check_round.py > "$(mktemp /tmp/c550-round1.XXXXXXXX.csv)"
python3 -m pytest -o addopts='' -q tests/test_plan_check*.py
```

`round1/forecasts.json` 保存六份预测摘要。每组有候选 0（当时的首选）、1 和 2（预先规定的对照）。矩阵另有库对照。分开保存以下证据。

| 路径 | 内容 |
|---|---|
| `forecasts/*.json` | 数学定义、数值契约、搜索覆盖率、三个计划的完整评价与阶段资源 |
| `live/*/report.json` | 主实验、编译状态、数值检查和有效的计时样本 |
| `live/*/absolute.json` | 矩阵事后取绝对值对照，保留原失败、不替补首选 |
| `live/*/capture.json` | 改为 FP32 写回的独立定位实验，不参与计时 |
| `live/*/outputs/` | 原可执行文件复跑后与预检完全一致的输出。按参考数组保存不同位型的索引和值，包括正负零 |
| `live/*/evidence.json` | 同源重编、重汇编、设备镜像与逐波请求量核算 |
| `triton/*/triton.json` | 两个编译选项的离线产物信息，不含实跑 |
| `reprice/*.json` | 4096³ 两个布局的六个候选，压缩与原求解器的完整评价摘要对照 |
| `pilot/reduce.json` | 发现预热不足的先导运行，未混入正式计时 |

检查脚本会用当前源码重新生成输入和参考。代码、画像或环境发生变化后，摘要不同会显式报错。SHA-256 用于检测内容变化，无法单独证明封存时间。若要重算不同数值容差，可使用 `replay.restore_output(reference, patch_bytes)` 还原原始输出。主结果保留原检查标准。

## 从头做一次

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=2
work=$(mktemp -d /tmp/plan-check.XXXXXXXX)
tool=gpu_perf_sim.validation.plan_check
case=tail_nt
hash=$(python3 -m "$tool" freeze "$case" "$work/forecast" --budget 512)
file="$work/forecast/$case.json"
printf '%s  %s\n' "$hash" "$file"
```

六组名为 `reduce`、`reduce_tail`、`square_nn`、`square_nt`、`tail_nn` 和 `tail_nt`。先把摘要保存在独立位置。对 `square_nn`、`square_nt` 可在 freeze 中显式传 `--compact`。原版 CPU 搜索在该尺寸上可能临时占用数十 GiB。可选实现用独立 Python 进程，仅对可证明扇区重编号保持相交关系的冷读集合压缩区间，未满足条件时回退。首选和两项对照都由原版重新计价并比对完整输出。这个选项依赖内部接口，核心版本变化时应重做差分。

离线编译需要本地 MACA SDK、mxcc 及 Python msgpack。triton 子命令另外需要 mcTriton，仅用于矩阵对照。没有显式设备参数时 audit 不会执行 GPU 代码。

```bash
python3 -m "$tool" audit "$file" "$hash" "$work/offline"
python3 -m "$tool" triton "$file" "$hash" "$work/triton"
```

真机步骤限可信输入及本次生成的程序。运行前确认可用的物理卡与进程可见设备映射。以下为本轮使用的映射，PCI 检查在运行记录返回时进行。每次 audit 使用全新目录。diagnose 只适用于本轮矩阵实验。

```bash
export MACA_VISIBLE_DEVICES=1
pci=0000:34:00.0
python3 -m "$tool" audit "$file" "$hash" "$work/live" --device 0 --pci "$pci"
python3 -m "$tool" diagnose "$file" "$hash" "$work/live" --device 0 --pci "$pci"
python3 -m "$tool" replay "$file" "$hash" "$work/live" --device 0 --pci "$pci"
python3 -m "$tool" evidence "$file" "$hash" "$work/live"
python3 -m "$tool" replay "$file" "$hash" "$work/live"
```

带设备参数的 replay 再跑每个预检，用原输出摘要确认逐位复现，并生成输出差分。不带设备参数时只需 Python 及归档，不会启动程序或编译。evidence 需要原编译目录和 mxcc，核对原生编译产物。归档只保存其核对结果，下载包另附源码、汇编和设备证据。禁止在证据目录上覆盖结果。

## 读数边界

只比较 `T_stream_chained_us` 和同一缓存协议下连续流批量计时。纯核、独立事件和图重放预测仍在预测文件中。不能从本轮均摊计时反推这些值。验证可执行文件的资源、地址或代码一致性，都不足以证明完整调度与模拟计划相同，因此同计划误差字段留空。报告的组内差距只对成功运行的生成实现有效，库对照和事后诊断分开统计。

## 保留输入与重读的独立对照

`retention/forecast.json` 是上卡前封存的三份完整评价。独立重跑的 `retention/recheck.json` 增加了数学定义、计划证书和访问检查。两份文件的三个 evaluated 记录已逐字节对齐。以下两条指令均只用 CPU。第一条重现历史漏检，输出的是当前检查器行为，将来修正后应看到 mutation_accepted 变成 false。第二条重新生成三种指定策略的完整预测，耗时可能超过一分钟。

```bash
python3 validation/plan_check/audit_retention.py
dir=$(mktemp -d /tmp/check-retention.XXXXXXXX)
python3 -m gpu_perf_sim.validation.plan_check.retention_forecast "$dir/pred.json"
```

在指定的可用卡上重测，替换 sha 变量为上一步独立保存的摘要。

```bash
MACA_VISIBLE_DEVICES=1 python3 validation/plan_check/run_retention.py "$dir/pred.json" "$sha" "$dir/results" --device 0 --pci 0000:34:00.0
```

三个原生核都限制为 1024 行、每行 4096 个 FP32 元素、256 线程。两次遍历之间包含归约与同步。通过汇编检查首尾加载数和资源，四轮正反序执行，每轮每种缓存协议计七个批次。这个实验只比较可观测的访存机制，不参加主实验的通过率统计。

## 交付包

`validation/plan_check/REPORT.md` 是本轮结论。下载包保留源码与测试的项目相对路径，以及当前项目之外的 `artifacts/`，里面有编译日志、生成的源文件、汇编、设备映像和编译信息。未打包主机可执行文件或整个模拟器。直接复核封存记录只需已有项目和本目录，重新编译需要本地 SDK。项目目录中的 `retention/forecast.json` 是测量时使用的最初三份评价，`recheck.json` 则是后来独立重算的带完整输入描述的版本。

以下命令可在解压目录中核对包内所有文件。

```bash
sha256sum --check SHA256SUMS
```

`PYTHONPATH=src python3 validation/plan_check/bf16_deltas.py` 可从存档按相邻可表示数距离重新统计矩阵差异。它不改变主实验通过条件。
