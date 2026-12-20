# 推理服务层的复用边界

后续服务层可试验 **BLIS 的批次耗时接口**，保留上游事件队列、引擎调度和 KV 生命周期。用 Vidur 的 Python 阶段队列做独立对照。每次运行只用一个服务时钟，已有单流求解器作为一次批次调用的内部计时器。此次按固定提交抓取两仓共 34 个文件并核对 Git blob，完成静态审查。[Vidur 单阶段队列](vidur/README.md)另做了 9 组 CPU 对照。BLIS 未运行，整模精度未验证。此方向暂缓。

## BLIS · inference-sim/inference-sim

[`96538ac45cbcc5d6a0fa75b93611910fe5c00ec8` · Apache-2.0](https://github.com/inference-sim/inference-sim/blob/96538ac45cbcc5d6a0fa75b93611910fe5c00ec8/LICENSE)。[调度实现](https://github.com/inference-sim/inference-sim/blob/96538ac45cbcc5d6a0fa75b93611910fe5c00ec8/engines/vllm/core/sched/scheduler.go#L1-L6)注明源自 vLLM，保留其来源与版权说明。

- [引擎协议](https://github.com/inference-sim/inference-sim/blob/96538ac45cbcc5d6a0fa75b93611910fe5c00ec8/substrate/contracts/engine/engine.go#L30-L79)已有 `Add → Schedule → StepTime → Complete`，按整数微秒推进。`Complete` 返回首 token、结束与 KV 事件。[批次字段](https://github.com/inference-sim/inference-sim/blob/96538ac45cbcc5d6a0fa75b93611910fe5c00ec8/substrate/contracts/engine/engine.go#L277-L334)逐请求保留 `ID, Tokens, Computed, PromptLen, CachedTokens, Drafts`。用这些值绑定同一模型图的动态形状，不能仅按批次 token 总量复用耗时。
- 第一轮用 Go 包装器嵌入 `engine.Engine` 并覆盖 `StepTime`，单实例、单在途、无流水。非空步的耗时下限为 1 µs，单独报告取整差。[驱动实际调用](https://github.com/inference-sim/inference-sim/blob/96538ac45cbcc5d6a0fa75b93611910fe5c00ec8/sim/engine_driver.go#L874-L900)还可走 `StepTimeClasses` 和 `StageTimes`，启用这些能力前须同源计时。缺少批次预测时终止该次对照，避免把未知值当成 1 µs。
- [仓库分层](https://github.com/inference-sim/inference-sim/blob/96538ac45cbcc5d6a0fa75b93611910fe5c00ec8/README.md#L10-L21)允许离线运行。目录、拟合系数和延时核各自独立，仍需验证指定引擎的配置是否能脱离型号目录构造。vLLM 调度只代表一种策略。[指标](https://github.com/inference-sim/inference-sim/blob/96538ac45cbcc5d6a0fa75b93611910fe5c00ec8/sim/metrics.go#L93-L104)已区分引擎步间隔、客户端逐 token 间隔和流式块间隔，必须分别报表。

## Vidur · microsoft/vidur

[`abae7f63aa857300f5cdc6f5e0d27860cd24721b` · MIT](https://github.com/microsoft/vidur/blob/abae7f63aa857300f5cdc6f5e0d27860cd24721b/LICENSE)。

- [请求到达事件](https://github.com/microsoft/vidur/blob/abae7f63aa857300f5cdc6f5e0d27860cd24721b/vidur/events/request_arrival_event.py#L19-L27)触发全局调度。[ReplicaStageScheduler](https://github.com/microsoft/vidur/blob/abae7f63aa857300f5cdc6f5e0d27860cd24721b/vidur/scheduler/replica_stage_scheduler/replica_stage_schduler.py#L7-L57)接受预测器，直接调用 `get_execution_time(batch, stage_id)`。[阶段完成事件](https://github.com/microsoft/vidur/blob/abae7f63aa857300f5cdc6f5e0d27860cd24721b/vidur/events/replica_stage_schedule_event.py#L31-L53)由当前时间加阶段时长排入队列。
- [时间对象](https://github.com/microsoft/vidur/blob/abae7f63aa857300f5cdc6f5e0d27860cd24721b/vidur/entities/execution_time.py#L181-L199)按重复层计价，`model_time`、`total_time` 均为秒，后者含 CPU 开销。对照时返回自有阶段汇总对象，微秒乘 `1e-6`，每段只计一次。[指标实现](https://github.com/microsoft/vidur/blob/abae7f63aa857300f5cdc6f5e0d27860cd24721b/vidur/metrics/metrics_store.py#L691-L720)读取固定模型分项，先关闭利用率及分项采集，保留请求事件。
- [默认配置](https://github.com/microsoft/vidur/blob/abae7f63aa857300f5cdc6f5e0d27860cd24721b/vidur/config/config.py#L429-L458)按模型名创建配置，[默认预测路径](https://github.com/microsoft/vidur/blob/abae7f63aa857300f5cdc6f5e0d27860cd24721b/vidur/execution_time_predictor/sklearn_execution_time_predictor.py#L138-L150)读取已有 CSV。离线可用的前提是已有对应数据。直接从阶段队列注入预测器可绕开这两项，完整启动链仍需单独适配。

## 最小对照实验（待运行）

1. 各跑一次单请求和双请求。A 在 0 µs 到达，输入 8、输出 3 个 token。B 输入 4、输出 2，分别在 99 和 101 µs 到达。统一 FIFO、批上限 2、每步预算 16、充足 KV，关闭前缀共享、投机与异步。每个非空步固定 100 µs，主机开销设零。检查 B 能否进入第二步、请求顺序、每步 token 数与完成时间。策略差异单列。
2. 冻结每条批次轨迹，在两边回放相同的批次耗时表。核对逐请求首 token、可见输出间隔与完成时间，单列首 token 归属差异。固定耗时只验证事件语义。
3. 换成已有模型图和离线硬件画像产生的批次耗时，重新闭环调度。纯核、链式入队、图重放三档择一，主机开销只补未覆盖项。缺模型图、KV 配置或合法计划时列出缺口。精度评估另用封存的请求实测轨迹，禁止将该轨迹作为预测输入。
