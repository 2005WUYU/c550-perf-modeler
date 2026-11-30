"""联合多维物理步幅遍历、主机-设备单流排队时间线、24 卡 RoCE 与 Qwen3-4B 路由建模单元测试。"""

import json
import os
import unittest
from dataclasses import replace

from perf_modeler.catalog import generate_operator_configs
from perf_modeler.core.physical_layout import panel_read_stride
from perf_modeler.core import (
    HostDeviceKernelEvent,
    HostDeviceTimelineConfig,
    PerfModelingPlatform,
    TensorIteratorOperand,
    can_use_32bit_indexing,
    check_constraints_and_occupancy,
    estimate_comm_stage_us,
    evaluate_strategy_cost,
    resolve_stage_physical_traversal,
    simulate_grouped_step_timeline,
    simulate_ordered_stream_timeline,
    split_tensor_iterator_32bit,
)
from perf_modeler.schemas import (
    AlgorithmicDAG,
    AxisRole,
    AxisSpec,
    Difficulty,
    Domain,
    DType,
    ExecutionMode,
    KernelSpec,
    MovementEngine,
    NumericalContract,
    StageKind,
    StageNode,
    StageOpCounts,
    StrategyPoint,
    TensorAccessSpec,
    TensorContract,
)
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.validation import QwenInferenceModel

WS_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestPhysicalLayoutTimelineAndQwen(unittest.TestCase):
    """验证物理步幅联合判定、主机-设备排队时间线、跨机 RoCE 与 Qwen3-4B 推理建模及边界行为。"""

    @classmethod
    def setUpClass(cls) -> None:
        prof_path = os.path.join(WS_ROOT, "profiles", "c550_measured_profile.json")
        cls.profile_path = prof_path
        cls.profile = HardwareProfile.load_json(prof_path)
        cls.platform = PerfModelingPlatform(cls.profile, max_candidates_per_dag=240)
        cls.qwen_model = QwenInferenceModel(prof_path)

    def test_staged_matrix_panel_uses_its_physical_load_axis(self):
        weight = TensorContract("weight", (64, 128), DType.BF16, physical_strides=(1, 64),
                                stride_elements=64)
        read = TensorAccessSpec("weight", "read", ("K", "N"), can_stage_in_smem=True)
        self.assertEqual(panel_read_stride(weight, read, {"K": 32, "N": 16}), 1)
        self.assertEqual(panel_read_stride(weight, read, {"K": 1, "N": 16}), 64)
        sliced = replace(weight, physical_strides=(2, 128), stride_elements=128)
        self.assertEqual(panel_read_stride(sliced, read, {"K": 32, "N": 16}), 2)

    def test_tensor_contract_physical_strides_roundtrip_and_density(self) -> None:
        # 1. 向后兼容默认 None
        t_default = TensorContract("X", (4, 128), DType.BF16)
        self.assertIsNone(t_default.physical_strides)
        self.assertTrue(t_default.is_physically_dense())
        t_rt0 = TensorContract.from_dict(json.loads(json.dumps(t_default.to_dict())))
        self.assertIsNone(t_rt0.physical_strides)

        # 2. 转置稠密存储 [4, 32, 128, 2049] strides=(8392704, 262272, 1, 128)
        t_trans = TensorContract(
            "K",
            (4, 32, 128, 2049),
            DType.FP32,
            physical_strides=(8392704, 262272, 1, 128),
        )
        self.assertTrue(t_trans.is_physically_dense())
        self.assertEqual(t_trans.physical_axis_order(), (2, 3, 1, 0))
        t_rt1 = TensorContract.from_dict(json.loads(json.dumps(t_trans.to_dict())))
        self.assertEqual(t_rt1.physical_strides, (8392704, 262272, 1, 128))

        # 3. 含切片间隙的非稠密存储、零步幅广播视图、负步幅翻转视图与零维标量边界
        t_gapped = TensorContract("Slice", (1, 32, 1, 64), DType.BF16, physical_strides=(4096, 128, 128, 1))
        self.assertFalse(t_gapped.is_physically_dense())
        t_zero_bcast = TensorContract("Expanded", (4, 8, 4, 2051, 128), DType.FP32, physical_strides=(2100224, 262528, 0, 128, 1))
        self.assertFalse(t_zero_bcast.is_physically_dense())
        t_all_zero = TensorContract("AllZero", (4, 128), DType.FP32, physical_strides=(0, 0))
        self.assertFalse(t_all_zero.is_physically_dense())
        t_neg_1d = TensorContract("Flip1D", (1024,), DType.FP32, physical_strides=(-1,))
        self.assertFalse(t_neg_1d.is_physically_dense())
        self.assertIsNone(t_neg_1d.physical_axis_order())
        t_scalar = TensorContract("Sc", (), DType.FP32, physical_strides=())
        self.assertTrue(t_scalar.is_physically_dense())
        self.assertEqual(t_scalar.physical_axis_order(), ())

        # 4. QwenInferenceModel 对零步幅广播输入新建输出时必须分配行连续步幅，严禁传播零步幅
        bcast_mul_sig = {
            "op": "aten::mul.Tensor",
            "input_dims": [[4, 8, 4, 16, 128], []],
            "input_types": ["float", "double"],
            "input_strides": [[131072, 16384, 0, 128, 1], []],
            "concrete_inputs": ["", ""],
        }
        bcast_act = [{
            "kind": "kernel",
            "name": "void at::native::elementwise_kernel_3_1<128, 4, float, float>()",
            "grid": [2048, 1, 1],
            "block": [128, 1, 1],
            "bytes": None,
        }]
        pred_bcast = self.qwen_model.predict(bcast_mul_sig, activities=bcast_act)
        self.assertEqual(pred_bcast["status"], "modeled")
        self.assertNotIn(0, pred_bcast["geometry"]["output_strides"])
        self.assertEqual(tuple(pred_bcast["geometry"]["output_strides"]), (65536, 8192, 2048, 128, 1))

    def test_joint_physical_traversal_vs_forced_relayout_matches_c550_probe(self) -> None:
        sig = {
            "op": "aten::mul.Tensor",
            "input_dims": [[4, 32, 128, 2049], []],
            "input_types": ["float", "double"],
            "input_strides": [[8392704, 262272, 1, 128], []],
            "concrete_inputs": ["", ""],
        }
        vec_act = [{
            "kind": "kernel",
            "name": "void at::native::vectorized_elementwise_kernel<4, MulFunctor<float>>()",
            "grid": [16392, 1, 1],
            "block": [256, 1, 1],
            "bytes": None,
        }]
        relayout_act = [{
            "kind": "kernel",
            "name": "void at::native::elementwise_kernel_3_1<128, 2, float, float>()",
            "grid": [131136, 1, 1],
            "block": [128, 1, 1],
            "bytes": None,
        }]

        # 原生连续输入 vs 转置稠密且输出保留布局：均派发向量化合并核，预测耗时相等且落在实测 181us 的 ±10% 内
        sig_contig = dict(sig, input_strides=[[8392704, 262272, 2049, 1], []])
        pred_contig = self.qwen_model.predict(sig_contig, activities=vec_act, output_strides=[8392704, 262272, 2049, 1])
        pred_preserve = self.qwen_model.predict(sig, activities=vec_act)
        pred_relayout = self.qwen_model.predict(sig, activities=relayout_act, output_strides=[8392704, 262272, 2049, 1])

        self.assertAlmostEqual(pred_contig["device_body_us"], pred_preserve["device_body_us"], places=3)
        self.assertLess(abs(pred_preserve["device_body_us"] - 181.47) / 181.47, 0.10)
        self.assertLess(abs(pred_relayout["device_body_us"] - 941.15) / 941.15, 0.10)
        self.assertGreater(pred_relayout["device_body_us"], pred_preserve["device_body_us"] * 4.0)

    def test_physical_layout_broadcast_gapped_and_identifier_renaming_invariance(self) -> None:
        axes = [
            AxisSpec("A0", 4, AxisRole.PARALLEL, (1,)),
            AxisSpec("A1", 32, AxisRole.PARALLEL, (1,)),
            AxisSpec("A2", 2048, AxisRole.PARALLEL, (16,)),
            AxisSpec("A3", 2048, AxisRole.PARALLEL, (2048,)),
        ]
        # 外层轴广播 [2048, 2048] + [4, 32, 2048, 2048]：最内层轴连续对齐，保持 16B 向量化
        st_outer = StageNode(
            "s_bcast",
            "Outer Broadcast Add",
            StageKind.SIMT_LOOP,
            ("A0", "A1", "A2", "A3"),
            StageOpCounts({"valu_f32": 1.0}),
            [
                TensorAccessSpec("X", "read", ("A0", "A1", "A2", "A3")),
                TensorAccessSpec("M", "read", ("A2", "A3")),
                TensorAccessSpec("Y", "write", ("A0", "A1", "A2", "A3")),
            ],
        )
        sp_outer = KernelSpec(
            op_id="custom_outer_bcast",
            name="OuterBcast",
            domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE,
            config_id="c0",
            description="outer broadcast",
            tensors=[
                TensorContract("X", (4, 32, 2048, 2048), DType.FP32, physical_strides=(134217728, 4194304, 2048, 1)),
                TensorContract("M", (2048, 2048), DType.FP32, physical_strides=(2048, 1)),
                TensorContract("Y", (4, 32, 2048, 2048), DType.FP32, role="output", physical_strides=(134217728, 4194304, 2048, 1)),
            ],
            candidate_dags=[AlgorithmicDAG("d0", "d0", "d0", axes, [st_outer], block_threads_candidates=(64,))],
            numerical_contract=NumericalContract(DType.FP32, DType.FP32),
            execution_mode=ExecutionMode.STREAM_AMORTIZED,
        )
        plan_outer = resolve_stage_physical_traversal(
            spec=sp_outer, stage=st_outer, par_axes=axes, red_axes=[], l2_eff_bytes=6.8e6
        )
        self.assertIsNotNone(plan_outer)
        assert plan_outer is not None
        self.assertEqual(plan_outer.mode, "joint_coalesced")
        self.assertEqual(plan_outer.forced_vec_bytes, 16)

        # 最内层轴存在广播 [4, 32, 2048, 1]：破坏内层连续向量化，退化为 4B 标量
        sp_fast_bcast = replace(
            sp_outer,
            tensors=[
                sp_outer.tensors[0],
                TensorContract("M", (4, 32, 2048, 1), DType.UINT8, physical_strides=(65536, 2048, 1, 1)),
                sp_outer.tensors[2],
            ],
            candidate_dags=[
                replace(
                    sp_outer.candidate_dags[0],
                    stages=[
                        replace(
                            st_outer,
                            accesses=[
                                TensorAccessSpec("X", "read", ("A0", "A1", "A2", "A3")),
                                TensorAccessSpec("M", "read", ("A0", "A1", "A2")),
                                TensorAccessSpec("Y", "write", ("A0", "A1", "A2", "A3")),
                            ],
                        )
                    ],
                )
            ],
        )
        plan_fast = resolve_stage_physical_traversal(
            spec=sp_fast_bcast,
            stage=sp_fast_bcast.candidate_dags[0].stages[0],
            par_axes=axes,
            red_axes=[],
            l2_eff_bytes=6.8e6,
        )
        assert plan_fast is not None
        self.assertEqual(plan_fast.forced_vec_bytes, 4)

        # 全标识符重命名不变性（携带 physical_strides）
        rep1 = self.platform.evaluate_kernel(sp_outer)
        raw = json.loads(json.dumps(sp_outer.to_dict()))
        t_ren = {"X": "T_alpha", "M": "T_beta", "Y": "T_gamma"}
        a_ren = {"A0": "Z0", "A1": "Z1", "A2": "Z2", "A3": "Z3"}
        for t in raw["tensors"]:
            t["name"] = t_ren[t["name"]]
        for a in raw["candidate_dags"][0]["axes"]:
            a["name"] = a_ren[a["name"]]
        st_d = raw["candidate_dags"][0]["stages"][0]
        st_d["active_axes"] = [a_ren[x] for x in st_d["active_axes"]]
        for acc in st_d["accesses"]:
            acc["tensor_name"] = t_ren[acc["tensor_name"]]
            acc["indexed_axes"] = [a_ren[x] for x in acc["indexed_axes"]]
        rep2 = self.platform.evaluate_kernel(KernelSpec.from_dict(raw))
        self.assertAlmostEqual(rep1.optimal_latency_us, rep2.optimal_latency_us, places=4)
        self.assertAlmostEqual(rep1.unfused_reference_latency_us, rep2.unfused_reference_latency_us, places=4)

    def test_host_device_timeline_regimes_and_edge_cases(self) -> None:
        cfg = HostDeviceTimelineConfig.from_profile(self.profile)

        # 1. 空事件序列与零/负值鲁棒性
        empty_res = simulate_ordered_stream_timeline((), cfg, trailing_metadata_calls=100, is_prefill_first_step=False)
        self.assertEqual(empty_res.num_launches, 0)
        self.assertEqual(empty_res.gpu_busy_us, 0.0)
        self.assertEqual(empty_res.bottleneck_regime, "host_dispatch_bound")
        self.assertAlmostEqual(empty_res.predicted_wall_us, 100 * cfg.aten_metadata_call_us, places=2)

        zero_ev = simulate_ordered_stream_timeline([HostDeviceKernelEvent(body_us=-5.0, preceding_metadata_calls=-2)], cfg)
        self.assertEqual(zero_ev.gpu_busy_us, 0.0)
        self.assertGreater(zero_ev.predicted_wall_us, 0.0)

        # 2. 短上下文 Decode (2,580 个 6us 小核 + 6,491 个视图调用)：主机派发饥饿主导，总墙钟 ~32ms >> 15.5ms 设备核体总和
        short_decode = simulate_grouped_step_timeline(
            kernel_body_groups=[(2580, 6.0)],
            total_aten_calls=9071,
            config=cfg,
            is_prefill_first_step=False,
        )
        self.assertEqual(short_decode.bottleneck_regime, "host_dispatch_bound")
        self.assertGreater(short_decode.predicted_wall_us, 30000.0)
        self.assertLess(short_decode.predicted_wall_us, 35000.0)
        self.assertGreater(short_decode.exposed_host_starvation_us, 10000.0)

        # 3. 长上下文 Prefill (2,869 个均耗 450us 核函数)：设备流连续满载，主机派发完全掩盖
        long_prefill = simulate_grouped_step_timeline(
            kernel_body_groups=[(2869, 450.0)],
            total_aten_calls=10707,
            config=cfg,
            is_prefill_first_step=True,
        )
        self.assertEqual(long_prefill.bottleneck_regime, "gpu_execution_bound")
        self.assertGreater(long_prefill.gpu_busy_us, 1200000.0)
        self.assertLess(long_prefill.exposed_host_starvation_us, 5000.0)

    def test_roce_sub8mib_lut_active_gpu_context_and_grid_sample(self) -> None:
        st_w24 = StageNode("comm", "Ring RoCE", StageKind.P2P_RDMA, (), comm_primitive="roce_write", comm_world_size=24)

        # 1. 纯通信模式完整保留 <8MiB 微探针实测点 (4KiB=349.33us, 1MiB=1821.90us, 8MiB=3862.97us) 且严格单调
        t_4k = estimate_comm_stage_us(st_w24, 4096.0, self.profile, active_gpu_context=False)
        t_1m = estimate_comm_stage_us(st_w24, 1048576.0, self.profile, active_gpu_context=False)
        t_8m = estimate_comm_stage_us(st_w24, 8388608.0, self.profile, active_gpu_context=False)
        self.assertAlmostEqual(t_4k, 349.33, places=1)
        self.assertAlmostEqual(t_1m, 1821.902, places=1)
        self.assertAlmostEqual(t_8m, 3862.967, places=1)
        self.assertLess(t_4k, t_1m)
        self.assertLess(t_1m, t_8m)

        # 2. 活跃 GPU 计算上下文并发下 24 卡 Ring Attention 落在真机实测 267~270ms 的 ±20% 内
        sp_ring24 = generate_operator_configs("llm_c10_ring_context_parallel_flash_attn")[-1]
        rep_ring24 = self.platform.evaluate_kernel(sp_ring24)
        self.assertLess(abs(rep_ring24.unfused_reference_latency_us - 268500.0) / 268500.0, 0.20)

        # 3. Pageable DMA 弹跳缓冲延迟高于 Pinned DMA
        st_d2h_pin = StageNode("d0", "d2h", StageKind.DMA_COPY, (), comm_primitive="d2h", comm_Payload_bytes=64.0)
        st_d2h_pag = StageNode("d1", "d2h_pag", StageKind.DMA_COPY, (), comm_primitive="d2h_pageable", comm_Payload_bytes=64.0)
        self.assertGreater(
            estimate_comm_stage_us(st_d2h_pag, 64.0, self.profile),
            estimate_comm_stage_us(st_d2h_pin, 64.0, self.profile) * 3.0,
        )

        # 4. 3D NCDHW grid_sample (B1/Pts1024/C256/FP16) 还原逐查询点串行跨平面散读，落在实测 1117.7us 的 ±20% 内
        sp_gs = replace(
            generate_operator_configs("aigc_m08_grid_sample_2d_3d_trilinear")[0],
            execution_mode=ExecutionMode.STANDALONE_GRAPH,
        )
        rep_gs = self.platform.evaluate_kernel(sp_gs)
        self.assertLess(abs(rep_gs.unfused_reference_latency_us - 1117.696) / 1117.696, 0.20)
        self.assertGreater(rep_gs.unfused_reference_latency_us, rep_gs.optimal_latency_us * 10.0)

        # 5. QwenInferenceModel 异常输入优雅返回 unmapped 而不崩溃
        bad = self.qwen_model.predict({"op": "aten::unknown_custom_op", "input_dims": [], "input_types": [], "input_strides": []})
        self.assertEqual(bad["status"], "unmapped")
        self.assertIsNone(bad["device_body_us"])

    def test_middle_axis_zero_stride_alignment_negative_stride_and_unfused_invariants(self) -> None:
        from perf_modeler.core.physical_layout import _map_access_physical_view
        from perf_modeler.core.unfused_reference_model import _build_expanded_unfused_spec

        # 1. 中间轴零步幅广播 (4, 32, 128) strides=(512, 0, 1)：轴投影必须按位置对齐 B->512, D->1，严禁错位至 H
        t_mid = TensorContract("MidBcast", (4, 32, 128), DType.FP32, physical_strides=(512, 0, 1))
        acc_mid = TensorAccessSpec("MidBcast", "read", ("B", "H", "D"))
        vw_mid = _map_access_physical_view(t_mid, acc_mid, {"B": 4, "H": 32, "D": 128})
        self.assertIsNotNone(vw_mid)
        assert vw_mid is not None
        self.assertEqual(vw_mid.axis_strides, {"B": 512, "D": 1})
        self.assertTrue(vw_mid.has_zero_stride_bcast)
        self.assertNotIn("H", vw_mid.axis_strides)

        # 2. 负步幅翻转张量 (4, 32, 128) strides=(4096, 128, -1)：退化为标量负步幅模式而非误判为 16B 向量化
        axes_neg = [
            AxisSpec("B", 4, AxisRole.PARALLEL, (1,)),
            AxisSpec("H", 32, AxisRole.PARALLEL, (1,)),
            AxisSpec("D", 128, AxisRole.PARALLEL, (128,)),
        ]
        st_neg = StageNode(
            "s_neg", "NegStrideCopy", StageKind.SIMT_LOOP, ("B", "H", "D"),
            StageOpCounts({"valu_f32": 1.0}),
            [TensorAccessSpec("X", "read", ("B", "H", "D")), TensorAccessSpec("Y", "write", ("B", "H", "D"))],
        )
        sp_neg = KernelSpec(
            op_id="ut_neg_stride", name="NegStride", domain=Domain.LLM_INFERENCE, difficulty=Difficulty.SIMPLE,
            config_id="c0", description="neg stride",
            tensors=[
                TensorContract("X", (4, 32, 128), DType.FP32, physical_strides=(4096, 128, -1)),
                TensorContract("Y", (4, 32, 128), DType.FP32, role="output", physical_strides=(4096, 128, 1)),
            ],
            candidate_dags=[AlgorithmicDAG("d0", "d0", "d0", axes_neg, [st_neg])],
            numerical_contract=NumericalContract(DType.FP32, DType.FP32),
        )
        plan_neg = resolve_stage_physical_traversal(spec=sp_neg, stage=st_neg, par_axes=axes_neg, red_axes=[], l2_eff_bytes=6.8e6)
        self.assertIsNotNone(plan_neg)
        assert plan_neg is not None
        self.assertEqual(plan_neg.mode, "negative_stride_scalar")
        self.assertEqual(plan_neg.forced_vec_bytes, 4)

        # 3. 硬件档案白盒校准验证：主机派发耗时由独立微探针校准且 first_step_setup_us == 0
        cfg = HostDeviceTimelineConfig.from_profile(self.profile)
        self.assertEqual(cfg.first_step_setup_us, 0.0)
        self.assertIsNotNone(self.profile.quota.python_dispatch_per_launch_us)
        self.assertAlmostEqual(cfg.python_dispatch_per_launch_us, self.profile.quota.python_dispatch_per_launch_us or 0.0, places=4)

        # 4. 双表哈希探测键缓冲按 (Q, L) 键空间分配而非被嵌入维 D 放大，且多输入矩阵后处理正确拆分
        sp_cuckoo = generate_operator_configs("rec_c05_gpu_cuckoo_dynamic_hashtable_lookup")[-1]
        rep_cuckoo = self.platform.evaluate_kernel(sp_cuckoo)
        exp_c_sp, _, _ = _build_expanded_unfused_spec(sp_cuckoo, sp_cuckoo.candidate_dags[0], rep_cuckoo.unfused_reference_eval.strategy)
        key_buf = next(t for t in exp_c_sp.tensors if t.name.startswith("__uf_probe_key_"))
        self.assertEqual(key_buf.num_elements, sp_cuckoo.tensors[0].num_elements)
        self.assertLess(abs(rep_cuckoo.unfused_reference_latency_us - 1961.728) / 1961.728, 0.25)

        sp_dcn = generate_operator_configs("rec_m03_dcnv2_cross_layer_lowrank")[-1]
        rep_dcn = self.platform.evaluate_kernel(sp_dcn)
        self.assertTrue(any("__epi_" in b.stage_id for b in rep_dcn.unfused_reference_eval.stage_breakdowns))

    def test_tensor_iterator_32bit_overflow_and_recursive_bisection(self) -> None:
        # 1. 对齐独立 C++ TensorIterator 探针的 2^31-1 有符号字节偏移阈值与递归二分片数
        expected_fp32_slices = {
            (1, 3072): 1,
            (1, 4096): 1,
            (1, 4097): 2,
            (1, 6144): 4,
            (1, 8191): 4,
            (1, 8192): 4,
            (1, 8193): 8,
            (1, 10240): 8,
            (1, 12288): 16,
            (2, 4096): 2,
            (2, 6144): 8,
            (4, 3072): 4,
            (4, 12288): 64,
        }
        for (b, s), exp_n in expected_fp32_slices.items():
            shape = (b, 32, s, s)
            st_el = (32 * s * s, s * s, s, 1)
            ops = [TensorIteratorOperand(shape, st_el, 4), TensorIteratorOperand(shape, st_el, 4)]
            self.assertEqual(can_use_32bit_indexing(shape, ops), exp_n == 1, f"Failed 32-bit check at {(b, s)}")
            slices = split_tensor_iterator_32bit(shape, ops)
            self.assertEqual(len(slices), exp_n, f"Slice count mismatch at {(b, s)}")
            self.assertEqual(sum(sl.numel for sl in slices), b * 32 * s * s)

        # 2. 1B bool 归约 (all.dim): S=8191 总元素 2,146,959,392 <= INT32_MAX 不分片；S=8192 达 2^31 拆为 2 片；S=12288 拆为 4 片
        for s_bool, exp_bool_n in ((8191, 1), (8192, 2), (12288, 4)):
            shp_b = (1, 32, s_bool, s_bool)
            ops_b = [
                TensorIteratorOperand(shp_b, (0, s_bool * s_bool, s_bool, 1), 1),
                TensorIteratorOperand(shp_b, (0, s_bool, 1, 0), 1),
            ]
            self.assertEqual(len(split_tensor_iterator_32bit(shp_b, ops_b)), exp_bool_n)

        # 3. 质数外维连续折叠 [1, 3, 16384, 16384] FP32 (3 GiB)：先折叠为 1D 再等分为 2 片
        shp_prime = (1, 3, 16384, 16384)
        st_prime = (3 * 16384 * 16384, 16384 * 16384, 16384, 1)
        sl_prime = split_tensor_iterator_32bit(shp_prime, [TensorIteratorOperand(shp_prime, st_prime, 4)])
        self.assertEqual(len(sl_prime), 2)
        self.assertEqual(sl_prime[0].numel, sl_prime[1].numel)
        self.assertFalse(sl_prime[0].broke_inner_contiguity)

        # 4. 外维 > 1 且沿最内层轴二分时标记 broke_inner_contiguity=True，空张量与标量安全返回单分片
        shp_inner_split = (2, 536870913)
        ops_inner_split = [
            TensorIteratorOperand(shp_inner_split, (0, 1), 4),
            TensorIteratorOperand(shp_inner_split, (1, 2), 4),
        ]
        sl_gap = split_tensor_iterator_32bit(shp_inner_split, ops_inner_split)
        self.assertGreater(len(sl_gap), 1)
        self.assertTrue(all(sl.broke_inner_contiguity for sl in sl_gap))

        sl_empty = split_tensor_iterator_32bit((0, 4096), [TensorIteratorOperand((0, 4096), (4096, 1), 4)])
        sl_scalar = split_tensor_iterator_32bit((), [TensorIteratorOperand((), (), 4)])
        self.assertEqual(len(sl_empty), 1)
        self.assertEqual(sl_empty[0].numel, 0)
        self.assertEqual(len(sl_scalar), 1)
        self.assertEqual(sl_scalar[0].numel, 1)
        with self.assertRaises(ValueError):
            split_tensor_iterator_32bit((-1, 4096), [TensorIteratorOperand((-1, 4096), (4096, 1), 4)])

        # 5. 置换稠密张量 (16384, 16384, 3) strides=(49152, 1, 16384)：按步幅升序重排后折叠为 1D 并等分为 2 片
        shp_perm = (16384, 16384, 3)
        st_perm = (49152, 1, 16384)
        sl_perm = split_tensor_iterator_32bit(shp_perm, [TensorIteratorOperand(shp_perm, st_perm, 4)])
        self.assertEqual(len(sl_perm), 2)
        self.assertEqual(sl_perm[0].numel, sl_perm[1].numel)
        self.assertFalse(sl_perm[0].broke_inner_contiguity)

    def test_declarative_32bit_split_and_unaligned_mma_physics(self) -> None:
        # 1. 声明式 SIMT_LOOP 阶段在 S=4097 越过 2 GiB 边界后自动累加额外核启动并降低未对齐带宽
        def _make_bcast_spec(s: int) -> KernelSpec:
            axes = [
                AxisSpec("B", 1, AxisRole.PARALLEL, (1,)),
                AxisSpec("H", 32, AxisRole.PARALLEL, (1,)),
                AxisSpec("Sq", s, AxisRole.PARALLEL, (1,)),
                AxisSpec("Sk", s, AxisRole.PARALLEL, (min(s, 256),)),
            ]
            st = StageNode(
                "add_mask", "AddMask", StageKind.SIMT_LOOP, ("B", "H", "Sq", "Sk"),
                StageOpCounts({"valu_f32": 1.0}),
                [
                    TensorAccessSpec("Scores", "read", ("B", "H", "Sq", "Sk")),
                    TensorAccessSpec("Mask", "read", ("Sq", "Sk")),
                    TensorAccessSpec("Out", "write", ("B", "H", "Sq", "Sk")),
                ],
            )
            return KernelSpec(
                op_id="ut_long_add", name="LongAdd", domain=Domain.LLM_INFERENCE, difficulty=Difficulty.SIMPLE,
                config_id=f"s{s}", description="long add",
                tensors=[
                    TensorContract("Scores", (1, 32, s, s), DType.FP32, physical_strides=(32 * s * s, s * s, s, 1)),
                    TensorContract("Mask", (s, s), DType.FP32, physical_strides=(s, 1)),
                    TensorContract("Out", (1, 32, s, s), DType.FP32, role="output", physical_strides=(32 * s * s, s * s, s, 1)),
                ],
                candidate_dags=[AlgorithmicDAG("d0", "d0", "d0", axes, [st], is_framework_baseline=True, block_threads_candidates=(64,))],
                numerical_contract=NumericalContract(DType.FP32, DType.FP32),
                execution_mode=ExecutionMode.STANDALONE_GRAPH,
            )

        r_4096 = self.platform.evaluate_kernel(_make_bcast_spec(4096))
        r_4097 = self.platform.evaluate_kernel(_make_bcast_spec(4097))
        self.assertGreater(
            r_4097.unfused_reference_eval.stage_breakdowns[0].launch_sync_us,
            r_4096.unfused_reference_eval.stage_breakdowns[0].launch_sync_us,
        )
        self.assertGreater(r_4097.unfused_reference_latency_us, r_4096.unfused_reference_latency_us * 1.3)

        # 2. BSM_DIRECT 行步幅 16B 硬约束 (含 batch=1 的三维/四维张量) 与未对齐 MMA 输出写回 RMW 惩罚
        def _make_bmm_spec(s: int, is_pv: bool) -> KernelSpec:
            axes = [
                AxisSpec("BH", 32, AxisRole.PARALLEL, (1,)),
                AxisSpec("M", s, AxisRole.PARALLEL, (64,)),
                AxisSpec("N", 128 if is_pv else s, AxisRole.PARALLEL, (128 if is_pv else 64,)),
                AxisSpec("K", s if is_pv else 128, AxisRole.REDUCTION, (32,)),
            ]
            st = StageNode(
                "mma", "BMM", StageKind.MMA_LOOP, ("BH", "M", "N", "K"),
                StageOpCounts(per_iter_ops={"mma_auto": 2.0}),
                [
                    TensorAccessSpec("A", "read", ("BH", "M", "K"), can_stage_in_smem=True),
                    TensorAccessSpec("B", "read", ("BH", "K", "N"), can_stage_in_smem=True),
                    TensorAccessSpec("C", "write", ("BH", "M", "N")),
                ],
            )
            k_dim = s if is_pv else 128
            n_dim = 128 if is_pv else s
            return KernelSpec(
                op_id="ut_bmm_align", name="BMM", domain=Domain.LLM_INFERENCE, difficulty=Difficulty.SIMPLE,
                config_id=f"s{s}", description="bmm",
                tensors=[
                    TensorContract("A", (1, 32, s, k_dim), DType.FP32),
                    TensorContract("B", (1, 32, k_dim, n_dim), DType.FP32),
                    TensorContract("C", (1, 32, s, n_dim), DType.FP32, role="output"),
                ],
                candidate_dags=[AlgorithmicDAG("bmm", "bmm", "bmm", axes, [st])],
                numerical_contract=NumericalContract(DType.TF32, DType.FP32),
            )

        pv_4096, pv_4097 = _make_bmm_spec(4096, True), _make_bmm_spec(4097, True)
        sig_bsm = StrategyPoint(
            dag_id="bmm",
            tile_sizes=(("BH", 1), ("M", 64), ("N", 128), ("K", 32)),
            block_threads=256,
            movement_engine=MovementEngine.BSM_DIRECT,
            vector_width_bytes=16,
            mul_dtype=DType.TF32,
            acc_dtype=DType.FP32,
        )
        ok_4096, code_4096, _, _ = check_constraints_and_occupancy(pv_4096, pv_4096.candidate_dags[0], sig_bsm, self.profile)
        ok_4097, code_4097, _, _ = check_constraints_and_occupancy(pv_4097, pv_4097.candidate_dags[0], sig_bsm, self.profile)
        self.assertTrue(ok_4096, f"Expected BSM_DIRECT legal on S=4096, got {code_4096}")
        self.assertFalse(ok_4097)
        self.assertEqual(code_4097, "BSM_ROW_STRIDE_MISALIGNED")

        qk_4096, qk_4097 = _make_bmm_spec(4096, False), _make_bmm_spec(4097, False)
        sig_qk = replace(sig_bsm, tile_sizes=(("BH", 1), ("M", 64), ("N", 64), ("K", 32)), movement_engine=MovementEngine.LDG_STS)
        _, _, _, occ_qk4096 = check_constraints_and_occupancy(qk_4096, qk_4096.candidate_dags[0], sig_qk, self.profile)
        _, _, _, occ_qk4097 = check_constraints_and_occupancy(qk_4097, qk_4097.candidate_dags[0], sig_qk, self.profile)
        assert occ_qk4096 is not None and occ_qk4097 is not None
        dur_qk4096, _, brks_qk4096 = evaluate_strategy_cost(
            qk_4096, qk_4096.candidate_dags[0], sig_qk, occ_qk4096, self.profile, force_unfused_stages=True
        )
        dur_qk4097, _, brks_qk4097 = evaluate_strategy_cost(
            qk_4097, qk_4097.candidate_dags[0], sig_qk, occ_qk4097, self.profile, force_unfused_stages=True
        )
        self.assertGreater(brks_qk4097[0].mem_net_us, brks_qk4096[0].mem_net_us * 2.0)
        self.assertGreater(dur_qk4097, dur_qk4096)

    def test_qwen_long_context_multikernel_and_odd_boundary_v_valley(self) -> None:
        # 1. 多 kernel 逐点算子 (where.self_out) 按 32 位索引精确分片计价，且活动数失配时安全返回 unmapped
        where_sig_4097 = {
            "op": "aten::where.self_out",
            "input_dims": [[1, 32, 4097, 4097], [1, 32, 4097, 4097], [], [1, 32, 4097, 4097]],
            "input_types": ["bool", "float", "double", "float"],
            "input_strides": [
                [537133088, 16785409, 4097, 1],
                [537133088, 16785409, 4097, 1],
                [],
                [537133088, 16785409, 4097, 1],
            ],
            "concrete_inputs": ["", "", "0.0", ""],
        }
        where_act = {
            "kind": "kernel",
            "name": "void at::native::elementwise_kernel_3_1<128, 2, float>()",
            "grid": [1049088, 1, 1],
            "block": [128, 1, 1],
            "bytes": None,
        }
        pred_w2 = self.qwen_model.predict(where_sig_4097, activities=[where_act, where_act])
        self.assertEqual(pred_w2["status"], "modeled")
        self.assertEqual(len(pred_w2["sub_kernel_body_us"]), 2)
        self.assertGreater(pred_w2["device_body_us"], 5000.0)

        pred_w_bad = self.qwen_model.predict(where_sig_4097, activities=[where_act, where_act, where_act])
        self.assertEqual(pred_w_bad["status"], "unmapped")

        # 2. 8191 / 8192 / 8193 V 型谷复现：PV bmm 与 bool all.dim 在 8192 取得显著低点
        def _pv_pred(s: int) -> float:
            sig = {
                "op": "aten::bmm",
                "input_dims": [[32, s, s], [32, s, 128]],
                "input_types": ["float", "float"],
                "input_strides": [[s * s, s, 1], [128, 4096, 1]],
                "concrete_inputs": ["", ""],
            }
            if s % 4 == 0:
                act = [{
                    "kind": "kernel",
                    "name": "mcblas__Mck_tf32gemm_nn_128x64x128_2m1n4k_256t_fp32_fp32_tf32_sb_0_0",
                    "grid": [1, s // 64, 32],
                    "block": [256, 1, 1],
                    "bytes": None,
                }]
            else:
                act = [{
                    "kind": "kernel",
                    "name": "mcblas__Mck_tf32gemm_full_1m1n1k_xt_fp32_fp32_tf32_sb_nn_0_256_64x64_0",
                    "grid": [2, (s + 63) // 64, 32],
                    "block": [256, 1, 1],
                    "bytes": None,
                }]
            res = self.qwen_model.predict(sig, activities=act)
            self.assertEqual(res["status"], "modeled")
            return float(res["device_body_us"])

        pv_8191, pv_8192, pv_8193 = _pv_pred(8191), _pv_pred(8192), _pv_pred(8193)
        self.assertGreater(pv_8191, pv_8192 * 3.5)
        self.assertGreater(pv_8193, pv_8192 * 3.5)

        def _all_dim_pred(s: int) -> float:
            sig = {
                "op": "aten::all.dim",
                "input_dims": [[1, 32, s, s], [], []],
                "input_types": ["bool", "long int", "bool"],
                "input_strides": [[32 * s * s, s * s, s, 1], [], []],
                "concrete_inputs": ["", "-1", "True"],
            }
            vt0 = 8 if s % 8 == 0 else 1
            n_k = 1 if s <= 8191 else 2
            h_slice = 32 // n_k
            act = [{
                "kind": "kernel",
                "name": f"void at::native::InputPerOutputContinuousReduceKernel<bool, bool, bool, {vt0}, true, false>()",
                "grid": [(h_slice * s + 7) // 8, 1, 1],
                "block": [64, 8, 1],
                "bytes": None,
            }] * n_k
            res = self.qwen_model.predict(sig, activities=act)
            self.assertEqual(res["status"], "modeled")
            return float(res["device_body_us"])

        all_8191, all_8192, all_8193 = _all_dim_pred(8191), _all_dim_pred(8192), _all_dim_pred(8193)
        self.assertGreater(all_8191, all_8192 * 3.0)
        self.assertGreater(all_8193, all_8192 * 3.0)

    def test_non_power_of_two_coalesced_multikernel_and_8191_gt_8193(self) -> None:
        # 1. 质数外维 [1, 3, 16384, 16384] 逐点算子：先折叠为 1D 再等分 2 个相等子核（严禁误拆为 1 GiB + 2 GiB）
        sig_prime = {
            "op": "aten::isneginf",
            "input_dims": [[1, 3, 16384, 16384]],
            "input_types": ["float"],
            "input_strides": [[3 * 16384 * 16384, 16384 * 16384, 16384, 1]],
            "concrete_inputs": [""],
        }
        act_prime = {
            "kind": "kernel",
            "name": "void at::native::vectorized_elementwise_kernel<4, isneginf>()",
            "grid": [393216, 1, 1],
            "block": [256, 1, 1],
            "bytes": None,
        }
        res_prime = self.qwen_model.predict(sig_prime, activities=[act_prime, act_prime])
        self.assertEqual(res_prime["status"], "modeled")
        self.assertAlmostEqual(res_prime["sub_kernel_body_us"][0], res_prime["sub_kernel_body_us"][1], places=3)

        # 2. 非 2 幂 Batch=3 归约 (all.dim [3, 32, 6144, 6144])：折叠非归约轴后等分为 2 个相等子核
        s_b3 = 6144
        sig_all_b3 = {
            "op": "aten::all.dim",
            "input_dims": [[3, 32, s_b3, s_b3], [], []],
            "input_types": ["bool", "long int", "bool"],
            "input_strides": [[32 * s_b3 * s_b3, s_b3 * s_b3, s_b3, 1], [], []],
            "concrete_inputs": ["", "-1", "True"],
        }
        act_all_b3 = {
            "kind": "kernel",
            "name": "void at::native::InputPerOutputContinuousReduceKernel<bool, bool, bool, 8, true, false>()",
            "grid": [36864, 1, 1],
            "block": [64, 8, 1],
            "bytes": None,
        }
        res_all_b3 = self.qwen_model.predict(sig_all_b3, activities=[act_all_b3, act_all_b3])
        self.assertEqual(res_all_b3["status"], "modeled")
        self.assertEqual(len(res_all_b3["sub_kernel_body_us"]), 2)
        self.assertAlmostEqual(res_all_b3["sub_kernel_body_us"][0], res_all_b3["sub_kernel_body_us"][1], places=3)

        # 3. PV 64x64 边界核在 S=8193 真实反映 P 矩阵 ~2x HBM 重读 (>16 GB)，且 add_.Tensor 复现 8191 > 8193
        sig_pv_8193 = {
            "op": "aten::bmm",
            "input_dims": [[32, 8193, 8193], [32, 8193, 128]],
            "input_types": ["float", "float"],
            "input_strides": [[8193 * 8193, 8193, 1], [128, 4096, 1]],
            "concrete_inputs": ["", ""],
        }
        act_pv_8193 = [{
            "kind": "kernel",
            "name": "mcblas__Mck_tf32gemm_full_1m1n1k_xt_fp32_fp32_tf32_sb_nn_0_256_64x64_0",
            "grid": [2, 129, 32],
            "block": [256, 1, 1],
            "bytes": None,
        }]
        res_pv_8193 = self.qwen_model.predict(sig_pv_8193, activities=act_pv_8193)
        self.assertGreater(res_pv_8193["stages"][0]["hbm_bytes"], 16.0e9)

        def _add_bcast_pred(s: int, nk: int) -> float:
            sig_a = {
                "op": "aten::add_.Tensor",
                "input_dims": [[1, 32, s, s], [s, s], []],
                "input_types": ["float", "float", "Scalar"],
                "input_strides": [[32 * s * s, s * s, s, 1], [s, 1], []],
                "concrete_inputs": ["", "", "1"],
            }
            act_a = [{
                "kind": "kernel",
                "name": "void at::native::elementwise_kernel_2_2_broadcast<512, 4, float, float, float>()",
                "grid": [(s * s) // 256, 1, 1],
                "block": [64, 1, 1],
                "bytes": None,
            }] * nk
            return float(self.qwen_model.predict(sig_a, activities=act_a)["device_body_us"])

        add_8191 = _add_bcast_pred(8191, 4)
        add_8192 = _add_bcast_pred(8192, 4)
        add_8193 = _add_bcast_pred(8193, 8)
        self.assertGreater(add_8191, add_8193 * 1.10)
        self.assertGreater(add_8193, add_8192 * 1.40)

        # 4. GQA repeat_kv 5D 零步幅广播拷贝 (elementwise_kernel_3_1) 满足单头 L2 驻留 1R+4W 标量带宽 (~292.8us)
        sig_gqa_copy = {
            "op": "aten::copy_",
            "input_dims": [[1, 8, 4, 8192, 128], [1, 8, 4, 8192, 128], []],
            "input_types": ["float", "float", "Scalar"],
            "input_strides": [[33554432, 4194304, 1048576, 128, 1], [8388608, 1048576, 0, 128, 1], []],
            "concrete_inputs": ["", "", "False"],
        }
        act_gqa_copy = [{
            "kind": "kernel",
            "name": "void at::native::elementwise_kernel_3_1<128, 4, float, float>()",
            "grid": [65536, 1, 1],
            "block": [128, 1, 1],
            "bytes": None,
        }]
        res_gqa = self.qwen_model.predict(sig_gqa_copy, activities=act_gqa_copy)
        self.assertLess(abs(res_gqa["device_body_us"] - 292.84) / 292.84, 0.05)


if __name__ == "__main__":
    unittest.main()
