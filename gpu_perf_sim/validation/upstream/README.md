# 上游代码实际接入与复核

[开发交接](../../HANDOFF.md)说明产品边界和下一轮建议。[上游源码核查](SOURCE_REVIEW.md)与[版本清单](sources.tsv)还包括只读分析过的项目。下表只列已接入的部分。

同一套 C550 数学输入、执行计划和测量档案可以复用独立实现来校验。这里区分已经参与前端变换的库与仅用于对照的求解器。对照实验不会自动修改性能画像或默认预测。

| 上游 | 实际接入位置 | 复用边界 |
|---|---|---|
| [SimPy 4.1.1](https://pypi.org/project/simpy/4.1.1/) | [单设备事件调度](../../src/gpu_perf_sim/composition/simpy_stream.py) | 复用 Environment、Store 与并发等待。主机、传输和设备按显式场景推进。与父仓库递推的[合成对照](../stream_comparison.json)只用于验证。 |
| [ISL](https://libisl.sourceforge.io/) 及 [islpy](https://documen.tician.de/islpy/) | [可选数学前端](../../src/gpu_perf_sim/analysis/affine_folds.py) | 使用标准 PyPI 的 `islpy==2026.2.2`，直接调用关系反转、复合和相等判断。另在[串链](../SERIAL.md)用像集相等和单射检查中间张量是否完整写入。项目负责把索引表示转为关系，以及不改变求值顺序的局部归约变换。 |
| [TileSight](tilesight/README.md) | [周期排程对照](tilesight/compare.py) | 保留 MIT 原件及上游测试。用两个合成图区分依赖下界、资源下界与存在具体排程的间隔。尚未将完整的实际设备计划映射为排他资源预留。 |
| [Microsoft BitBLAS](bitblas/README.md) | [临时空间对照](bitblas/compare.py) | 保留 MIT 原件。将一个实际下沉计划及三个合成的生命周期序列交给 BestFit，核对具体内存池容量与同时活跃峰值。对齐和分配规则均为实验假设。 |

两份直接引入的源码各自保留上游的版本记录、LICENSE 和 SHA256SUMS。改动放在独立的适配脚本中。下次升级时应重新核对上游文件、许可、测试和结果差异。完整 ROLLER、Welder 编译栈没有引入。现有算子模板、设备表和默认吞吐参数不能用作新卡的测量数据。

## 用同一数学式检验输入形式的影响

设 X 的每行绝对值之和非零，定义 `Y[i,j] = X[i,j] / sum_k abs(X[i,k])`。用户可以内联分母，也可以定义数学中间量 D。三种写法均没有指定执行阶段、分块或保留策略。下表由 [compare_inputs.py](compare_inputs.py) 在 16 × 128 FP32 和 C550 v1.3 下生成，搜索预算 2048，每次均评价了生成的全部合法候选。单位为微秒，按轮转输入的连续入队时间选择。

| 写法 | 默认逻辑 add 计数 | 默认候选数 | 默认预测 | 启用规范化后候选数 | 启用后预测 |
|---|---:|---:|---:|---:|---:|
| 分母内联 | 262144 | 27 | 4.212 | 810 | 3.482 |
| 命名 D，归约轴和输出列使用不同声明 | 2048 | 729 | 6.705 | 810 | 3.482 |
| 命名 D，两个作用域复用轴声明 | 2048 | 810 | 3.482 | 810 | 3.482 |

规范化后三者的逻辑 add 计数均为 2048。候选签名摘要均为 `fb7df76a7ded9afe2b36abd6`，都可选寄存器保留、共享内存保留或重读。脚本核对整个结果摘要，包含选中的核数和候选覆盖率。变换前后均在 16 组小输入上用独立 CPU 解释器与 NumPy 比对。[封存结果](affine_results.json)中的时间均来自模拟器，未在 C550 计时。三者一致也不能证明估时准确。

## 启用与复现

在 `gpu_perf_sim` 目录执行。常规离线预测仍然只需要 NumPy。下列命令把绑定安装到独立临时目录，供本次 Python 进程使用。也可在自己的虚拟环境安装项目的 `affine` 可选依赖。

```bash
python3 profiles/restore.py
deps=$(mktemp -d)
python3 -m pip install --target "$deps" --only-binary=:all: islpy==2026.2.2
export PYTHONPATH="src:$deps" OPENBLAS_NUM_THREADS=1
python3 -m pytest -q validation/upstream/test_affine_folds.py
python3 validation/upstream/compare_inputs.py
python3 validation/upstream/tilesight/compare.py
python3 validation/upstream/bitblas/compare.py
```

现有调用只需在分析前显式启用一次预处理。

```python
from gpu_perf_sim.analysis.affine_folds import normalize_affine_folds
from gpu_perf_sim.search import simulate_workload

prepared = normalize_affine_folds(spec)
result = simulate_workload(prepared, hw, ctx)
```

### 证明范围

1. 对静态矩形域上的纯标量表达式，按归约的自由轴提取不变量。保留输入精度、归约顺序和作用域，跳过惰性分支。新绑定仅描述数学值，物理驻留仍由下沉决定。
2. 只在单个消费者、单个局部归约轴与额外输出轴可逐点对应时，尝试统一局部轴声明。对同一张量的读建立 P、C 两个从遍历点到元素坐标的关系。确认每个访问都在界内，在对齐的外层轴下检查两个域一致，并要求 `P.apply_range(C.reverse())` 精确等于遍历域的恒等关系。反转或广播等导致的错位不能仅凭长度相等通过。
3. 该变换不覆盖分段域、带谓词域、写后读状态、别名视图及间接索引等情形。提取和轴对应是独立步骤，不满足对应条件时仍可能完成安全的提取。指令选择、线程间数据所有权和硬件可行性仍需要后续验证。
