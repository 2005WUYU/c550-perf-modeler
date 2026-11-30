# `scripts/` 目录索引

本目录保留 **84 个当前活跃或被单测、构建、推理捕获与验证主流程直接依赖的脚本与核源码**，历史实验性脚本（共 366 个）已统一归档至 [`archive/`](archive/)。

## 1. vLLM 真实算子池、合约恢复与回放评测

| 脚本 | 职责 |
| :--- | :--- |
| `vllm_call_ledger.py` / `build_vllm_call_ledger.py` | 解析并构建 vLLM 前向推理逐算子调用台账 |
| `vllm_pool_results.py` / `vllm_pool_programs.py` / `vllm_pool_comparison.py` / `vllm_pool_replay_references.py` | 汇总 vLLM 算子池评测轮次、核源码对照、策略/耗时分类统计与 WebUI 展示数据 |
| `vllm_predict_contracts.py` / `vllm_recovered_contracts.py` | 围绕真实静态算子契约执行模型预测与候选策略对齐 |
| `vllm_contract_source.py` / `vllm_fused_contracts.py` / `vllm_kv_contract.py` / `vllm_moe_source.py` / `vllm_gemm_replay.py` | 构造与重演 vLLM 融合残差/归一化、Paged KV Cache、MoE 路由与 GEMM 回放契约 |
| `vllm_graph_mapping.py` / `vllm_host_transfer.py` / `vllm_replay_regions.py` / `vllm_replay_windows.py` / `vllm_compare_services.py` / `vllm_campaign_report.py` | 图区域映射、主机侧传输开销核对、多版本预测差异与战役报告汇总 |
| `vllm_mgsm_client.py` / `vllm_mgsm_scores.py` | vLLM 服务压测客户端与吞吐/精度统计 |
| `vllm_rms_probe.py` / `vllm_fused_rms_probe.py` / `vllm_row_rms.cu` | RMSNorm / Fused RMSNorm 真机对照探针与源码核 |

## 2. 单算子策略寻优与实卡验证轮次（Round 98971–98990）

| 脚本 | 职责 |
| :--- | :--- |
| `plan_98990.py` / `plan_indirect_store_round.py` | 规划并下发代表性单算子形状集合（`eval-98990` / `indirect-store`） |
| `c550_eval_98987.py` / `c550_eval_98989.py` / `c550_eval_98990.py` | 在真实 C550 上执行策略校验核与原生核 A/B 实测对照 |
| `c550_eval_98989.cu` / `c550_eval_98990.cu` / `c550_fused_micro_98987.cu` / `c550_gemm_overlap.cu` / `operator_diverse_tiles.cu` / `operator_native_panel.cu` / `operator_inference_tiles.cu` / `operator_inference_maps.cuh` | 面向不同调度策略、分块形状、数值最大值键映射与向量宽度的 MACA C++ 校验核模板 |
| `publish_98989_round.py` / `publish_98990_round.py` | 归档并发布实测轮次产物，供离线单测与 WebUI 消费 |
| `c550_operator_round.py` / `c550_operator_choices.py` / `c550_source_candidates.py` / `source_operator_round.py` / `c550_inference_capture.py` / `c550_diverse_capture.py` / `c550_native_epilogues.py` | 候选策略筛选、推理捕获绑定、源码模板生成与单轮执行器 |
| `c550_pipeline_98731.py` / `c550_grouped_pipeline_98731.py` / `c550_projection_98621.py` / `c550_native_panel.py` | 流水线重叠、分组调度与矩阵投影控制组脚本 |
| `operator_panel_gemm.py` / `operator_pmu_control.py` / `operator_triton_kernels.py` / `gemm_shared_operand_audit.py` / `forecast_row_tile_control.py` / `packed_extend_reference.py` | 分块 GEMM 控制实验、PMU 计数器校准与参考核实现 |

## 3. 重评分、Serving Suite 与 Uni3Sim 核对

| 脚本 | 职责 |
| :--- | :--- |
| `rescore_c550_verification.py` / `rescore_qwen3_4b_replay.py` / `rescore_qwen3_4b_single_ops.py` / `rescore_qwen3_4b_vllm.py` / `rescore_qwen3_8b_vllm.py` / `rescore_qwen3_32b_tp2_vllm.py` | 对固定硬件校准产物与历史捕获数据重跑模型重评分并校验精度指标 |
| `run_c550_realistic_serving_suite.py` / `compare_c550_serving_scenarios.py` / `c550_real_serving_bench.py` | 真实 Qwen3 Serving Suite 基线运行与场景对比 |
| `run_uni3sim_qwen3_32b_tp2_c550.py` | 离线对照 Uni3Sim C550/C500 模拟结果 |

## 4. 集群部署、硬件探针与汇编校准

| 脚本 | 职责 |
| :--- | :--- |
| `run_single_node.sh` / `run_single_worker.py` / `run_dist_world.sh` / `dist_rank.py` / `run_dist_heterogeneous16.sh` / `run_roce_memory_only.sh` / `dist_roce_memory_only.py` | 单机多卡与跨机 RoCE 分布式验证启动脚本及 Worker 入口 |
| `profile_distributed.py` / `profile_top_cases.py` / `profile_reference.py` / `summarize_top_profiles.py` / `assemble_verification.py` / `merge_dist_worlds.py` | 分布式分片收集、热点 Profiling 汇总与验证结果归并 |
| `verify_isa.py` / `verify_sass.py` / `c550_match_device_asm.py` / `c550_mxcc_37_assembly.json` / `probe_trace_utils.py` | 设备端反汇编、ISA 指令核对、Compiler Trace 解析与补测核验 |

## 5. 历史归档（`scripts/archive/`）

`scripts/archive/` 保存了平台演进过程中积累的 366 个一次性实验脚本、早期校准探测代码、阶段性排查工具与历史评测辅助脚本，仅作溯源留存，主干模块与测试不依赖该目录。
