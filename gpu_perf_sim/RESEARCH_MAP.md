# 从数学式到 C550 执行计划，哪些方法接在了一起

对同一个数学式，我们想知道哪些调度符合同一数值契约，哪些在目标硬件上放得下，其中哪种预计最快，以及编译器是否真的按计划执行。**连接这些问题的对象是一个具体的执行计划。** 编译前，模型拿它估算成本。编译后，验证器拿它逐项核对实现。

下文把各项工作当作工程参考，标明本仓库已经接通的部分和仍需验证的部分。方法对照不代表逐行移植了上游代码。SOLAR 一项引用上游项目文档。

## 直接运行的上游实现

| 来源 | 使用方式 | 当前证据 |
|---|---|---|
| [SimPy](https://pypi.org/project/simpy/4.1.1/) | [单流调度](src/gpu_perf_sim/composition/simpy_stream.py)使用离散事件环境、进程和 FIFO 队列，主机和设备并行推进 | [两核串链](validation/SERIAL.md)已检验组合守恒。单流合成案例对照只验证时间线逻辑 |
| [ISL](https://libisl.sourceforge.io/) 与 [islpy](https://documen.tician.de/islpy/) | [可选前端](src/gpu_perf_sim/analysis/affine_folds.py)直接调用整数关系运算，验证两个作用域的索引是否逐点对应 | 同一归一化公式的三种写法在启用后获得相同的候选签名，见[输入对照](validation/upstream/README.md) |
| [TileSight 周期排程器](validation/upstream/tilesight/README.md) | 原样引入独立排程模块和测试，另写适配脚本 | 两个小图验证依赖环与资源冲突。未替换设备性能求解器 |
| [Microsoft BitBLAS BestFit](validation/upstream/bitblas/README.md) | 原样引入分配器，重放临时块生命周期 | 一个实际计划与三个合成序列区分活跃字节峰值和分配池容量。未假定目标设备采用该分配器 |

## 从数学工作负载到候选程序

| 研究工作 | 本项目采用的思路 | 实现范围 |
|---|---|---|
| [Halide](https://people.csail.mit.edu/jrk/halide12/) 与 [TVM](https://www.usenix.org/conference/osdi18/presentation/chen) | 分开描述计算语义和执行调度。输入给出轴、张量、索引、数值约束及数学表达式。系统分析依赖和归约，再考虑融合、分块、并行与存储 | [WorkloadSpec](src/gpu_perf_sim/spec/workload.py) 和 [语义分析](src/gpu_perf_sim/analysis/semantics.py) 接收索引式。用户仍要写清数学定义，含必要的中间绑定。无需填执行阶段、指令数或片上驻留资格 |
| [Ansor](https://www.usenix.org/conference/osdi20/presentation/zheng) | 让系统生成候选，区分结构选择和具体参数。搜索结果同时交代合法集、实际评价数和未覆盖区域 | [搜索器](src/gpu_perf_sim/search/optimizer.py) 对小空间可穷举，大空间用确定性多起点和真实成本求解器。没有复刻 Ansor 的学习成本模型和进化搜索 |
| [ROLLER](https://www.usenix.org/conference/osdi22/presentation/zhu) | 按硬件特征构造分块，以微性能模型离线评价 | [下沉器](src/gpu_perf_sim/strategy/lowering.py) 读取目标硬件的指令形状、波宽、暂存、寄存器和驻留条件，生成 [ProgramPlan](src/gpu_perf_sim/op_sim/plans.py)。这里借鉴硬件约束下的构造思路，未复刻 rTile 递归算法 |
| [Welder](https://www.usenix.org/conference/osdi23/presentation/shi) | 沿生产者与消费者的依赖分析分块后的数据复用，对保留、重算、物化等不同选择核算代价 | [局部重写](src/gpu_perf_sim/strategy/transforms.py) 与下沉器已实现一部分区域融合和消除中间量。尚无完整的跨层 tile-graph 优化器 |
| [Mirage](https://www.usenix.org/conference/osdi25/presentation/wu-mengdi) | 把变换的合法性与性能分开验证，避免省掉工作量的方案靠更快的预测取胜 | [合法性检查](src/gpu_perf_sim/strategy/legality.py) 覆盖局部变换前提、物理读写、归约覆盖、跨阶段活跃值与资源。[CPU 解释器](src/gpu_perf_sim/spec/interpreter.py) 提供小域参考。没有实现 μGraph 超优化器或其概率等价证明 |

## 如何定价和验证

| 研究工作 | 本项目对应机制 | 不能从中推出什么 |
|---|---|---|
| [Roofline](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) 与 [NVIDIA SOLAR](https://github.com/NVlabs/SOLAR/blob/1a1bbecac3683541e1ca5081a825ffed2191ced8/README.md) | 从工作量与机器容量得到资源约束。[bounds.py](src/gpu_perf_sim/op_sim/bounds.py) 将严格下界与实测持续吞吐形成的经验参照分开 | 用经验峰值相除不能自动得到严格数学下界。两种参照也都不能保证存在对应的可执行计划 |
| [Warpspeed 与 pystencils](https://arxiv.org/abs/2204.14242) | 从地址表达式估算多级存储的流量，用于给候选排序。[访存模型](src/gpu_perf_sim/op_sim/memory.py) 将逻辑索引与波、线程块的映射组合，分别计算请求、去重、命中和物理填充 | 逐波扇区并集是请求下限。指令拆分、在途请求合并和 HBM 真实流量仍需证据 |
| [TileSight](https://arxiv.org/abs/2607.22432) | 按分块描述计算与数据搬运，把资源吞吐、依赖和复用放在同一个模型里。[scheduler.py](src/gpu_perf_sim/op_sim/scheduler.py) 结合资源服务间隔、跨迭代依赖与流水首尾开销 | 当前间隔估计不保证一定能构造出无冲突的周期排程。上游的[三阶段资源冲突用例](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tests/test_periodic_schedule.py#L150-L180)说明了这种风险 |
| [Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking](https://arxiv.org/abs/1804.06826) | 在目标卡上用微基准分离机制，用汇编和设备元数据复核编译器的实际行为。见 [C550 探针](src/gpu_perf_sim/hw_probe/probes) 和 [验证工具链](src/gpu_perf_sim/validation/plan_check/backend.py) | 借鉴的是观察方法。Volta 的常数和指令语义不能直接作为沐曦卡的参数 |

## 为什么要同时保留求解器与验证后端

以 `Y[i,j] = X[i,j] / sum_k abs(X[i,k])` 为例。第一次访问为归约服务，第二次使用必须等到行统计量确定。模拟器可以选择保留每线程的值、将整行放入共享内存，或再读一次。三种选择的数学结果相同，物理动作不同。

1. 语义分析要区分“用同一个张量”和“用该张量的同一个元素”。如果第二处改为循环移位，线程本地的值未必可用。没有换元或搬运证据时，应拒绝原融合。
2. 两个数学用点分属不同执行阶段。每轮 256 个线程各读 4 字节时，原模型把这两个用点都附在同一条物理读上，造成首轮 1024 字节被计成 2048 字节。按实际阶段拆开后，重读方案仍有两次独立访问。
3. 固定同一组几何，三种策略的新链式估计为 36.14、36.51、45.78 微秒。历史轮转实测为 30.50、41.34、45.64 微秒。现在顺序一致，但前两名的预测间隔只有 0.37 微秒，实测间隔为 10.83 微秒。[对照原表](validation/plan_check/C550-retention.csv)和[第二轮复算](validation/plan_check/C550-round2.csv)分别记录这两类证据。

只有模型时，较小的逻辑寄存器峰值很容易被当成可实现的物理分配。离线编译把这个假设变成了可检查的问题。在一次固定源码的实验中，按生命周期假设复用同步暂存寄存器，8 个可配对候选的平均绝对误差从 17.50 增至 26.75 个字。该假设已退出默认路径。[实验原始比较](validation/plan_check/register_experiment/comparison.json)保留了其余 4 个当时无法生成的样本。

## 国产卡迁移的实际内容

- **测量机器**。用沐曦 C550 的 MACA 运行时、mxcc 和设备镜像测量或核验 wave64、矩阵指令形状、共享内存、寄存器和驻留关系。硬件画像是测量结果与适用条件的集合。
- **将测量约束用于选方案**。例如某个尾块曾被选中使用原生异步双缓冲，每线程 2 B，行距 2042 B。画像中的异步搬运模式要求 16 B 对齐。现在逐输入检查，保留可经寄存器标量搬运的同步路径。不能只把芯片名和峰值替换掉。
- **区分存储层次和提交开销**。[P33](src/gpu_perf_sim/hw_probe/probes/p33_memory_parallelism.cu) 描述访存并行度与地址分散程度。[P34](src/gpu_perf_sim/hw_probe/probes/p34_l2_reuse_survival.cu) 观察竞争工作集下的 L2 存活与共享数据交付。[P01](src/gpu_perf_sim/hw_probe/probes/p01_graph_replay.cu) 独立测量图重放。纯核、连续入队均摊和图重放的时间口径不能混用。
- **明确可迁移范围**。新卡要重新采集画像，重建后端的矩阵片段、指令和搬运对应关系，再做独立验证。[通信模型](src/gpu_perf_sim/op_sim/fabric.py) 能单独分析部分集合通信，目前多卡集体通信从纯数学入口下沉仍会被拒绝。尚未证明整模、多机 RoCE 或其他国产架构的端到端精度。

算子层要跟踪原首选的可实现率、实现一致时的时延误差，以及实测中选错方案付出的时间代价。三者分别定位生成与验证、物理建模和候选排序的问题。

最终目标是[跨模型和框架的端到端推理预测](HANDOFF.md)。模型决定算什么，框架及配置影响实际怎样组织和派发，请求负载与调度共同决定执行顺序。需要把算子的阶段资源、缓存、临时内存和计时边界放回同一条时间线，验证用户可见时延、吞吐和峰值显存。应分别评价框架实际执行的预测、优化潜力估计与已知执行轨迹的复算。
