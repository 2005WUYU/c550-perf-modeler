# 交接给下一位开发者

请接手 `/data/xuzhicheng06/c550-perf-modeler/gpu_perf_sim`，代码基线 `db4578a`。先读上级工作区 `/data/xuzhicheng06/AGENTS.md`、本目录 `HANDOFF.md` 的目标与原则，以及 `validation/plan_check/ROUND3.md` 的失败记录。旧路线与下面冲突时，以这里为准。

**长期目标**是借卡采画像和验证，还卡后离线预测任意模型、不同框架的推理性能。**现阶段只攻第 3、4 层**。上层给一个算子或一串算子的数学定义，下层自动分析语义，按硬件画像生成、检查并搜索合法计划，在无卡 CPU 上稳定输出纯核时间 `T_hw_attainable_us` 和可核查的资源账单。暂缓框架派发拟合、服务调度与整模扩展。

- 单算子用 `simulate_workload` 和 `ExecutionContext(..., timing_mode="pure_kernel")`。串行用 `simulate_serial(specs, hw, selection_objective="pure_kernel")`，读 `run.T_hw_attainable_us` 和 `run.resource_bill()`。默认仍按连续入队选优。当前串行逐调用选优，未做跨调用融合或全链最优证明。
- 保留纯数学输入。禁止手拆阶段、手标融合或手数指令，禁止按算子名、整棵语法树或形状套模板。优先复用成熟开源实现。代码生成仅作独立验证。不要把当前 PyTorch 或闭源库的发射配置当成正确答案。
- **下一步只做一个闭环**。从已有自生成核中选一个首选落败的例子，先核对计划和实际实现的访存、指令与资源，再按相同计时口径验证估时和排序。已有四组新尺寸的首选命中 0/4，选择损失中位数 30.35%。这是连续入队实测，纯核精度尚未证实。用未参与修正的尺寸复验，保留失败和未知项。
- 在本目录运行 `python3 profiles/restore.py`，准备 NumPy、pytest 和 islpy 后执行 `PYTHONPATH=src python3 -m pytest -q tests/test_serial_composition.py tests/test_gate2_purity.py`。本轮这 13 项通过，只验证契约与守恒。

汇报从最终目标讲到当前层、具体验证、失败与下一步。能并行就并行，小文件可同步 GitHub。任何新增方向先说明能解决哪一个底层误差。
