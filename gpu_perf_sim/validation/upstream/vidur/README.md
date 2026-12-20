# 两次前向调用在单阶段队列上的对照

**9 组全部按到达顺序完成。** Vidur 阶段队列与独立的 SimPy Resource 对照，18 次前向的起止时刻最大绝对差为 5.68 × 10⁻¹⁴ µs。两条路径共用封存预测和 SimPy 时钟实现，验证范围仅限阶段排队、忙闲转换与单位换算。没有推理服务实测、动态组批、KV 管理或逐 token 生成。

## 做法

- 从[首轮 CPU 预测](../../framework/forecast.json)取同形状的 A（after）和 B（before），各自三个调用的 `chained_us` 相加。一次前向占据整个阶段，主机开销设零。只读取预测，未读取设备标签。
- 使用 [Microsoft Vidur 固定提交](https://github.com/microsoft/vidur/tree/abae7f63aa857300f5cdc6f5e0d27860cd24721b) 的 [ReplicaStageScheduler](https://github.com/microsoft/vidur/blob/abae7f63aa857300f5cdc6f5e0d27860cd24721b/vidur/scheduler/replica_stage_scheduler/replica_stage_schduler.py) 及 BaseEntity、Request、Batch、BatchStage，遵循 [MIT 许可](https://github.com/microsoft/vidur/blob/abae7f63aa857300f5cdc6f5e0d27860cd24721b/LICENSE)。脚本检查五份源码的 SHA-256，只执行原文件顶层函数与类定义，跳过包导入与全局日志配置，延迟解析类型注解。源码留在外部，未装 Vidur 整包。
- 在独立 SimPy 环境驱动到达和完成事件。Vidur 自行决定出队和忙时拒绝派发，预测器将微秒转为秒。每个 Batch 仅含一个 Request，用 Vidur 的 1 个输入、1 个输出占位使一次前向即可完成，数量不参与定价。对照路径以微秒驱动容量为 1 的 SimPy Resource。
- A 在 0 µs 到达。间隔 0 时先放入 A、B 再派发，专门检验 FIFO。间隔 5 µs 时 B 在 A 忙时到达。间隔 100 µs 时 B 在阶段已空闲后到达。

## 结果

单位为 µs。间隔 0 和 5 时 B 在 A 完成后立即开始，间隔 100 时 B 均在 100 开始。

| 输入形状 | A 完成 | B 完成（间隔 0 或 5） | B 完成（间隔 100） |
|---|---:|---:|---:|
| 257 × 515 | 11.495177 | 23.481651 | 111.986474 |
| 768 × 1536 | 22.795132 | 50.914229 | 128.119097 |
| 1152 × 3072 | 47.643885 | 121.488616 | 173.844730 |

## 复跑

在仓库的 `gpu_perf_sim/` 目录，用含 SimPy 4.1.1 的隔离 Python 运行。参数为上述固定提交源码根目录，保留原始文件换行符。运行时无需网络、硬件或模型权重。

```sh
python3 -B validation/upstream/vidur/compare.py /path/to/vidur-checkout
```
