"""单算子五类物理边界修正、异常派发筛查、PyTorch 自动提取器与 vLLM 图重放评估单元测试。"""

import hashlib
import importlib.machinery
import json
import os
import sys
import tempfile
import types
import unittest

from perf_modeler import cli
from perf_modeler.core.host_device_timeline import (
    AsyncSchedulerStepSpec,
    HostDeviceKernelEvent,
    HostDeviceTimelineConfig,
    simulate_async_visible_token_timeline,
)
from perf_modeler.extractor import (
    SYMBOLIC_DIST,
    SYMBOLIC_F,
    SYMBOLIC_TORCH,
    InputSpec,
    extract_kernel_spec,
    load_pytorch_function_from_file,
    predict_pytorch_function,
)
from perf_modeler.schemas import DType, KernelSpec, ModelingReport, ReductionPolicy, StageKind
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.validation import (
    GraphCaptureShapeRecorder,
    QwenInferenceModel,
    correlate_vllm_graph_replay,
)

WS_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPECTED_MEASURED_PROFILE_SHA256 = "94d67b3324fbc2ffde0f4e75227f88d376294b42d95bd55b3760c8da3f430dc5"


class _DuckLiveTensor:
    """无第三方依赖环境下模拟真实设备张量接口（测试提取器无缝互操作与索引分布扫描）。"""

    def __init__(self, shape, dtype_str, strides, data_ptr_val, values=None, offset=0):
        self.shape = shape
        self.dtype = dtype_str
        self._strides = strides
        self._ptr = data_ptr_val
        self._values = values
        self._offset = offset

    def stride(self):
        return self._strides

    def storage_offset(self):
        return self._offset

    def data_ptr(self):
        return self._ptr

    def numel(self):
        prod = 1
        for d in self.shape:
            prod *= d
        return prod

    def detach(self):
        return self

    def cpu(self):
        return self

    def reshape(self, *_args):
        return self

    def tolist(self):
        return list(self._values) if self._values is not None else []


class TestSingleOpsExtractorAndVllm(unittest.TestCase):
    """覆盖单算子五项物理修复、最优策略异常筛查、PyTorch 自动提取器与 vLLM 引擎重放。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.profile_path = os.path.join(WS_ROOT, "profiles", "c550_measured_profile.json")
        cls.profile = HardwareProfile.load_json(cls.profile_path)
        cls.qwen = QwenInferenceModel(cls.profile_path)

    def test_c550_measured_profile_sha256_invariance(self) -> None:
        with open(self.profile_path, "rb") as fp:
            digest = hashlib.sha256(fp.read()).hexdigest()
        self.assertEqual(digest, EXPECTED_MEASURED_PROFILE_SHA256)

    def test_gap1_argmax_row_reduction_splitk_and_vt0_boundaries(self) -> None:
        def _pred_argmax(cols: int, vt0: int, grid_y: int, with_reset: bool) -> dict:
            sig = {
                "op": "aten::argmax.out",
                "input_dims": [[1, cols], [], [], [1]],
                "input_types": ["float", "long int", "bool", "long int"],
                "input_strides": [[cols, 1], [], [], [1]],
                "concrete_inputs": ["", "1", "False", ""],
            }
            acts = []
            if with_reset:
                acts.append({
                    "kind": "kernel",
                    "name": "void at::native::semaphores_reset_kernel(int*)",
                    "grid": [1, 1, 1],
                    "block": [128, 1, 1],
                    "bytes": None,
                })
            acts.append({
                "kind": "kernel",
                "name": (
                    "void at::native::InputPerOutputContinuousReduceKernel<"
                    f"512, 1, thrust::pair<float, long>, float, {vt0}, true, false, int>(at::native::ReduceConfig)"
                ),
                "grid": [1, grid_y, 1],
                "block": [512, 1, 1],
                "bytes": None,
            })
            return self.qwen.predict(sig, activities=acts)

        p_98303 = _pred_argmax(98303, vt0=1, grid_y=1, with_reset=False)
        p_98304 = _pred_argmax(98304, vt0=4, grid_y=1, with_reset=False)
        p_98305 = _pred_argmax(98305, vt0=1, grid_y=1, with_reset=False)
        p_130560 = _pred_argmax(130560, vt0=4, grid_y=1, with_reset=False)
        p_130561 = _pred_argmax(130561, vt0=1, grid_y=17, with_reset=True)
        p_151936 = _pred_argmax(151936, vt0=4, grid_y=19, with_reset=True)
        p_1m = _pred_argmax(1048576, vt0=4, grid_y=128, with_reset=True)

        # 98303 / 98304 / 98305 对齐切换台阶与 130560 -> 130561 跨 CTA 切分陡降
        self.assertLess(abs(p_98303["device_body_us"] - 92.42) / 92.42, 0.12)
        self.assertLess(abs(p_98304["device_body_us"] - 49.41) / 49.41, 0.12)
        self.assertLess(abs(p_98305["device_body_us"] - 92.93) / 92.93, 0.12)
        self.assertGreater(p_98305["device_body_us"], p_98304["device_body_us"] * 1.65)
        self.assertGreater(p_130560["device_body_us"], p_130561["device_body_us"] * 2.5)

        # 1x151936 与 1x1048576 单核内含原子归并，不重复扣除虚构的第二核启动延迟
        expected_two_launch = round(2.0 * self.profile.quota.launch_overhead_device_us, 3)
        self.assertEqual(p_151936["launch_us"], expected_two_launch)
        self.assertLess(abs(p_151936["device_body_us"] - 16.90) / 16.90, 0.20)
        self.assertLess(abs(p_1m["device_body_us"] - 21.25) / 21.25, 0.20)

        # 异常派发筛查：W <= 130560 单块无切分被识别为次优派发 (>= 3.0x)，而 W = 151936 接近硬件极值 (< 1.5x)
        self.assertGreaterEqual(p_98305["dispatch_suboptimality_x"], 3.0)
        self.assertGreaterEqual(p_130560["dispatch_suboptimality_x"], 3.0)
        self.assertLess(p_151936["dispatch_suboptimality_x"], 1.5)

    def test_gap2_mcblas_multistage_bk_and_unidirectional_read_gemv(self) -> None:
        # 1. 4stage 符号总 TK=64 对应单级 BK=16，不得误触发 64KiB 共享内存淘汰
        sig_4st = {
            "op": "aten::mm.out",
            "input_dims": [[3072, 2560], [2560, 6144], [3072, 6144]],
            "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
            "input_strides": [[2560, 1], [1, 2560], [6144, 1]],
            "concrete_inputs": ["", "", ""],
        }
        act_4st = [{
            "kind": "kernel",
            "name": "mctlass_2_13_bf16gemm_tn_128x256x64_4stage_16x16_gsu1_",
            "grid": [576, 1, 1],
            "block": [256, 1, 1],
            "bytes": None,
        }]
        p_4st = self.qwen.predict(sig_4st, activities=act_4st)
        self.assertEqual(p_4st["status"], "modeled")
        self.assertLess(p_4st["dispatch_suboptimality_x"], 1.35)

        # 2. 256x32x128 双缓冲符号单级 BK=64，正常通过共享内存约束并准确命中词表 M=2/4 耗时
        sig_256 = {
            "op": "aten::mm",
            "input_dims": [[2, 2560], [2560, 151936]],
            "input_types": ["c10::BFloat16", "c10::BFloat16"],
            "input_strides": [[2560, 1], [1, 2560]],
            "concrete_inputs": ["", ""],
        }
        act_256 = [{
            "kind": "kernel",
            "name": "mctlass_2_13_bf16gemm_tn_256x32x128_16x16_gsu1_spk1",
            "grid": [594, 1, 1],
            "block": [256, 1, 1],
            "bytes": None,
        }]
        p_256 = self.qwen.predict(sig_256, activities=act_256)
        self.assertEqual(p_256["status"], "modeled")
        self.assertLess(abs(p_256["device_body_us"] - 479.23) / 479.23, 0.20)

        # 3. 778MB 词表投影 M=1 纯流式单向读带宽模型 (实测 473.86us vs 预测 ~489.18us)
        sig_lm = {
            "op": "aten::mm",
            "input_dims": [[1, 2560], [2560, 151936]],
            "input_types": ["c10::BFloat16", "c10::BFloat16"],
            "input_strides": [[2560, 1], [1, 2560]],
            "concrete_inputs": ["", ""],
        }
        act_lm = [{
            "kind": "kernel",
            "name": "gemvt_bf16bf16_bf16_f32_t256_n32_k64_s1_f1",
            "grid": [4748, 1, 1],
            "block": [256, 1, 1],
            "bytes": None,
        }]
        p_lm = self.qwen.predict(sig_lm, activities=act_lm)
        self.assertLess(abs(p_lm["device_body_us"] - 473.86) / 473.86, 0.10)
        self.assertLess(p_lm["dispatch_suboptimality_x"], 1.25)

    def test_gap3_copy_cast_variants_and_homogeneous_copy_invariance(self) -> None:
        # 1. copy_cast_no_align 窄元素逐点加载 (词表 BF16 -> FP32 1x151936 实测 13.82us, 4x151936 实测 14.34us)
        for batch_m, grid_x, meas_us in ((1, 149, 13.824), (4, 594, 14.336)):
            sig_na = {
                "op": "aten::copy_",
                "input_dims": [[batch_m, 151936], [batch_m, 151936], []],
                "input_types": ["float", "c10::BFloat16", "bool"],
                "input_strides": [[151936, 1], [151936, 1], []],
                "concrete_inputs": ["", "", "False"],
            }
            act_na = [{
                "kind": "kernel",
                "name": "void at::native::unrolled_elementwise_kernel_copy_cast_no_align<float, c10::BFloat16>()",
                "grid": [grid_x, 1, 1],
                "block": [256, 1, 1],
                "bytes": None,
            }]
            p_na = self.qwen.predict(sig_na, activities=act_na)
            self.assertLess(abs(p_na["device_body_us"] - meas_us) / meas_us, 0.25)

        # 2. LoadWithCast 零步幅广播转型 (4x8x4x129x128 实测 ~49.9us)
        sig_lwc = {
            "op": "aten::copy_",
            "input_dims": [[4, 8, 4, 129, 128], [4, 8, 4, 129, 128], []],
            "input_types": ["float", "c10::BFloat16", "bool"],
            "input_strides": [[528384, 66048, 16512, 128, 1], [132096, 16512, 0, 128, 1], []],
            "concrete_inputs": ["", "", "False"],
        }
        act_lwc = [{
            "kind": "kernel",
            "name": "void at::native::unrolled_elementwise_kernel_for_copy_LoadWithCast<1, float>()",
            "grid": [4128, 1, 1],
            "block": [128, 1, 1],
            "bytes": None,
        }]
        p_lwc = self.qwen.predict(sig_lwc, activities=act_lwc)
        self.assertEqual(p_lwc["status"], "modeled")
        self.assertGreater(p_lwc["device_body_us"], 10.0)

        # 3. 大工作集对齐 copy_cast (FP32 -> BF16, [1, 32, 3072, 3072] ~1400us) vs 同类型 BF16 -> BF16 copy_
        sig_big_cast = {
            "op": "aten::copy_",
            "input_dims": [[1, 32, 3072, 3072], [1, 32, 3072, 3072], []],
            "input_types": ["c10::BFloat16", "float", "bool"],
            "input_strides": [[301989888, 9437184, 3072, 1], [301989888, 9437184, 3072, 1], []],
            "concrete_inputs": ["", "", "False"],
        }
        act_big_cast = [{
            "kind": "kernel",
            "name": "void at::native::unrolled_elementwise_kernel_copy_cast<c10::BFloat16, float>()",
            "grid": [589824, 1, 1],
            "block": [128, 1, 1],
            "bytes": None,
        }]
        p_big_cast = self.qwen.predict(sig_big_cast, activities=act_big_cast)
        self.assertLess(abs(p_big_cast["device_body_us"] - 1400.0) / 1400.0, 0.15)

        sig_homog = {
            "op": "aten::copy_",
            "input_dims": [[1, 32, 3072, 3072], [1, 32, 3072, 3072], []],
            "input_types": ["c10::BFloat16", "c10::BFloat16", "bool"],
            "input_strides": [[301989888, 9437184, 3072, 1], [301989888, 9437184, 3072, 1], []],
            "concrete_inputs": ["", "", "False"],
        }
        act_homog = [{
            "kind": "kernel",
            "name": "void at::native::vectorized_elementwise_kernel<4, CopyFunctor>()",
            "grid": [294912, 1, 1],
            "block": [256, 1, 1],
            "bytes": None,
        }]
        p_homog = self.qwen.predict(sig_homog, activities=act_homog)
        self.assertLess(p_homog["device_body_us"], p_big_cast["device_body_us"] * 0.70)

    def test_gap4_and_gap5_small_grid_int64_add_and_dma_floor(self) -> None:
        # Gap 4: 小网格多元素展开 INT64 add [1, 3072] 与 [1, 12288]
        for seq_len, grid_x, meas_us in ((3072, 1, 3.84), (12288, 3, 4.16)):
            sig_add = {
                "op": "aten::add.Tensor",
                "input_dims": [[1, seq_len], [1, seq_len], []],
                "input_types": ["long int", "long int", "long int"],
                "input_strides": [[seq_len, 1], [seq_len, 1], []],
                "concrete_inputs": ["", "", "1"],
            }
            act_add = [{
                "kind": "kernel",
                "name": "void at::native::vectorized_elementwise_kernel<4, AddFunctor<long>>()",
                "grid": [grid_x, 1, 1],
                "block": [512, 1, 1],
                "bytes": None,
            }]
            p_add = self.qwen.predict(sig_add, activities=act_add)
            self.assertLess(abs(p_add["device_body_us"] - meas_us) / meas_us, 0.25)

        # Gap 5: 小字节锁页 H2D / D2H 纯设备 DMA 地板等于 launch_overhead_device_us (3.61us)
        for mem_name in ("Memcpy HtoD (Pinned -> Device)", "Memcpy DtoH (Device -> Pinned)"):
            p_dma = self.qwen.predict(
                {"op": mem_name, "input_dims": [], "input_types": [], "input_strides": [], "concrete_inputs": []},
                activities=[{"kind": "gpu_memcpy", "name": mem_name, "grid": None, "block": None, "bytes": 8}],
            )
            self.assertAlmostEqual(
                p_dma["device_body_us"],
                round(self.profile.quota.launch_overhead_device_us, 3),
                places=3,
            )

        # 未映射算子向后兼容返回空诊断字段
        p_unmap = self.qwen.predict({"op": "aten::unknown_custom_op", "input_dims": [], "input_types": [], "input_strides": []})
        self.assertEqual(p_unmap["status"], "unmapped")
        self.assertIsNone(p_unmap["optimal_body_us"])
        self.assertIsNone(p_unmap["optimal_strategy"])
        self.assertIsNone(p_unmap["dispatch_suboptimality_x"])

    def test_part_a_pytorch_extractor_examples_live_interop_and_cli(self) -> None:
        # 1. RoPE + QK-RMSNorm + GQA Attention 参考函数 -> 自动产出 unfused_eager + fused_kernel + flash_online_attn
        rope_py = os.path.join(WS_ROOT, "examples", "ref_rope_qknorm_gqa.py")
        fn_attn = load_pytorch_function_from_file(rope_py, "fused_rope_qknorm_gqa_ref")
        attn_inputs = {
            "q": InputSpec((2, 32, 1024, 128), DType.BF16),
            "k": InputSpec((2, 8, 1024, 128), DType.BF16),
            "v": InputSpec((2, 8, 1024, 128), DType.BF16),
            "q_weight": InputSpec((128,), DType.BF16, role="weight"),
            "k_weight": InputSpec((128,), DType.BF16, role="weight"),
            "cos": InputSpec((1, 1, 1024, 128), DType.BF16),
            "sin": InputSpec((1, 1, 1024, 128), DType.BF16),
        }
        rep_attn_direct = predict_pytorch_function(fn_attn, attn_inputs, profile=self.profile)
        self.assertIsInstance(rep_attn_direct, ModelingReport)
        spec_attn, rep_attn = predict_pytorch_function(fn_attn, attn_inputs, profile=self.profile, return_spec=True)
        dag_ids = [d.dag_id for d in spec_attn.candidate_dags]
        self.assertIn("unfused_eager", dag_ids)
        self.assertIn("fused_kernel", dag_ids)
        self.assertIn("explicit_attn", dag_ids)
        self.assertIn("flash_online_attn", dag_ids)
        fa_dag = next(d for d in spec_attn.candidate_dags if d.dag_id == "flash_online_attn")
        fa_core = next(st for st in fa_dag.stages if st.stage_id == "flash_core")
        fa_read_names = {a.tensor_name for a in fa_core.accesses if a.access_mode == "read"}
        self.assertIn("k", fa_read_names)
        self.assertIn("v", fa_read_names)
        self.assertEqual(rep_attn.optimal_strategy.strategy.dag_id, "flash_online_attn")
        self.assertGreater(rep_attn.unfused_reference_latency_us, rep_attn.optimal_latency_us * 1.5)

        # 2. Residual + RMSNorm + SwiGLU MLP 参考函数 JSON 无损往返
        mlp_py = os.path.join(WS_ROOT, "examples", "ref_residual_rmsnorm_swiglu.py")
        fn_mlp = load_pytorch_function_from_file(mlp_py, "residual_rmsnorm_swiglu_ref")
        mlp_inputs = {
            "x": {"shape": [1024, 2560], "dtype": "bf16"},
            "residual": {"shape": [1024, 2560], "dtype": "bf16"},
            "norm_weight": {"shape": [2560], "dtype": "bf16", "role": "weight"},
            "w_gate": {"shape": [9728, 2560], "dtype": "bf16", "role": "weight"},
            "w_up": {"shape": [9728, 2560], "dtype": "bf16", "role": "weight"},
            "w_down": {"shape": [2560, 9728], "dtype": "bf16", "role": "weight"},
        }
        spec_mlp, rep_mlp = predict_pytorch_function(fn_mlp, mlp_inputs, profile=self.profile, return_spec=True)
        spec_mlp_rt = KernelSpec.from_dict(json.loads(spec_mlp.to_json()))
        self.assertEqual(spec_mlp_rt.op_id, spec_mlp.op_id)
        self.assertGreater(rep_mlp.unfused_reference_latency_us, rep_mlp.optimal_latency_us)

        # 3. 稀疏聚集 + scatter_add_ 索引分布扫描与原子策略生成 + 真实设备张量鸭子类型互操作
        jag_py = os.path.join(WS_ROOT, "examples", "ref_jagged_gather_scatter.py")
        fn_jag = load_pytorch_function_from_file(jag_py, "jagged_gather_hot_scatter_ref")
        spec_jag = extract_kernel_spec(
            fn_jag,
            {
                "embed_table": InputSpec((65536, 128), DType.FP32, role="weight"),
                "gather_ids": InputSpec((4096,), DType.INT64, sample_indices=list(range(4096))),
                "dst_buckets": InputSpec((512, 128), DType.FP32, role="inout"),
                "scatter_ids": InputSpec((4096,), DType.INT64, sample_indices=[3] * 3600 + list(range(496))),
                "scale": InputSpec((4096, 1), DType.FP32),
            },
        )
        self.assertGreater(spec_jag.dynamic_stats.atomic_hot_collision_ratio, 0.5)

        hot_ids = [7] * 360 + list(range(40))
        live_idx = _DuckLiveTensor((400,), "torch.int64", (1,), 0x7F0000000000, values=hot_ids)
        live_tbl = _DuckLiveTensor((2048, 64), "torch.float32", (64, 1), 0x7F0000100004)
        live_out = _DuckLiveTensor((512, 64), "torch.float32", (64, 1), 0x7F0000200000)

        def _scatter_fn(table, idx, out_acc):
            gathered = SYMBOLIC_TORCH.index_select(table, 0, idx)
            scaled = SYMBOLIC_F.silu(gathered)
            res = out_acc.index_add_(0, idx, scaled)
            SYMBOLIC_DIST.all_reduce(res)
            return res

        spec_live = extract_kernel_spec(
            _scatter_fn,
            inputs={
                "table": live_tbl,
                "idx": live_idx,
                "out_acc": live_out,
            },
        )
        t_map = spec_live.tensor_map()
        self.assertEqual(t_map["table"].alignment_bytes, 4)
        self.assertEqual(spec_live.dynamic_stats.atomic_unique_buckets, 40)
        self.assertGreater(spec_live.dynamic_stats.atomic_hot_collision_ratio, 0.5)
        atom_dag = spec_live.candidate_dags[0]
        self.assertIn(ReductionPolicy.SMEM_PRIVATE_ATOMIC, atom_dag.reduction_candidates)
        self.assertTrue(any(st.kind == StageKind.COLLECTIVE_COMM for st in atom_dag.stages))

        # 4. 切片偏移对齐代数与纯视图无计算算子兜底
        def _pure_slice_view(x):
            return x[:, 1:65].transpose(0, 1)

        spec_view = extract_kernel_spec(_pure_slice_view, inputs={"x": InputSpec((32, 128), DType.BF16)})
        self.assertEqual(spec_view.candidate_dags[0].stages[0].kind, StageKind.SIMT_LOOP)
        self.assertTrue(any(t.alignment_bytes == 2 for t in spec_view.tensors))

        # 5. CLI extract-spec 端到端命令调用校验
        with tempfile.TemporaryDirectory() as tmp_dir:
            spec_out = os.path.join(tmp_dir, "extracted_spec.json")
            rep_out = os.path.join(tmp_dir, "extracted_report.json")
            rc = cli.main([
                "extract-spec",
                "--py-file", mlp_py,
                "--fn", "residual_rmsnorm_swiglu_ref",
                "--inputs", json.dumps(mlp_inputs),
                "--profile", self.profile_path,
                "--spec-out", spec_out,
                "--predict",
                "--report-out", rep_out,
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(spec_out))
            self.assertTrue(os.path.exists(rep_out))
            with open(rep_out, "r", encoding="utf-8") as fr:
                rep_json = json.load(fr)
            self.assertIn("optimal_latency_us", rep_json)

    def test_part_b_vllm_graph_correlator_ops_and_async_timeline(self) -> None:
        # 1. GraphCaptureShapeRecorder 捕获期形状钩子记录与 JSON 序列化往返
        rec = GraphCaptureShapeRecorder()
        with rec.capture_context(batch_size=2):
            rec.record_node(
                "aten::mm.out",
                input_dims=[[2, 2560], [2560, 6144], [2, 6144]],
                input_types=["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
                input_strides=[[2560, 1], [1, 2560], [6144, 1]],
            )
            rec.record_node(
                "vllm::unified_attention_with_output",
                input_dims=[[2, 32, 128], [64, 16, 8, 128], [64, 16, 8, 128], [2, 32, 128]],
                input_types=["c10::BFloat16"] * 4,
                input_strides=[[4096, 128, 1], [16384, 1024, 128, 1], [16384, 1024, 128, 1], [4096, 128, 1]],
            )
        rec_rt = GraphCaptureShapeRecorder.from_dict(json.loads(json.dumps(rec.to_dict())))
        self.assertEqual(len(rec_rt.graphs_by_batch[2]), 2)

        # 2. correlate_vllm_graph_replay: 验证 T_prefill=4096 -> T_graph=1 时 [4096, 2560] 权重矩阵不被误缩放，且 B=2 折叠 Split-K 与 Split-KV 对
        prefill_backbone = [
            (
                {
                    "op": "aten::mm.out",
                    "input_dims": [[4096, 4096], [4096, 2560], [4096, 2560]],
                    "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
                    "input_strides": [[4096, 1], [1, 4096], [2560, 1]],
                    "concrete_inputs": ["", "", ""],
                },
                [{"kind": "kernel", "name": "gemm_tn_bf16", "grid": [640, 1, 1], "block": [256, 1, 1], "bytes": None}],
            ),
            (
                {
                    "op": "FlashAttnVarlenFunc",
                    "input_dims": [[4096, 32, 128], [256, 16, 8, 128], [256, 16, 8, 128], [4096, 32, 128]],
                    "input_types": ["c10::BFloat16"] * 4,
                    "input_strides": [[4096, 128, 1], [16384, 1024, 128, 1], [16384, 1024, 128, 1], [4096, 128, 1]],
                    "concrete_inputs": ["", "", "", ""],
                },
                [{"kind": "kernel", "name": "flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4, true, true>>", "grid": [32, 1, 32], "block": [128, 1, 1], "bytes": None}],
            ),
        ]
        graph_nodes_b1 = [
            {"kind": "kernel", "name": "gemvt_bf16bf16_bf16_f32_t256_n32_k64", "grid": [80, 1, 1], "block": [256, 1, 1], "bytes": None},
            {"kind": "kernel", "name": "flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false>>", "grid": [1, 8, 34], "block": [128, 1, 1], "bytes": None},
            {"kind": "kernel", "name": "flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4>, 4>", "grid": [4, 1, 1], "block": [128, 1, 1], "bytes": None},
        ]
        corr_b1 = correlate_vllm_graph_replay(
            backbone_ops=prefill_backbone,
            graph_activities=graph_nodes_b1,
            prefill_tokens=4096,
            scheduled_q_lens=[1],
            scheduled_kv_lens=[4097],
        )
        self.assertEqual(len(corr_b1), 2)
        self.assertEqual(corr_b1[0][0]["input_dims"], [[1, 4096], [4096, 2560], [1, 2560]])
        p_mm_b1 = self.qwen.predict(corr_b1[0][0], activities=corr_b1[0][1])
        p_fa_b1 = self.qwen.predict(corr_b1[1][0], activities=corr_b1[1][1])
        self.assertEqual(p_mm_b1["status"], "modeled")
        self.assertEqual(p_fa_b1["status"], "modeled")
        self.assertEqual(len(p_fa_b1["sub_kernel_body_us"]), 2)

        graph_nodes_b2 = [
            {"kind": "kernel", "name": "gemm_tn_bf16bf16_bf16_f32_16x128x64_spk4", "grid": [20, 1, 4], "block": [128, 1, 1], "bytes": None},
            {"kind": "kernel", "name": "DevDstElementwiseAdd", "grid": [20, 1, 1], "block": [256, 1, 1], "bytes": None},
            {"kind": "kernel", "name": "flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, false, false>>", "grid": [1, 8, 17], "block": [128, 1, 1], "bytes": None},
            {"kind": "kernel", "name": "flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4>, 4>", "grid": [8, 1, 1], "block": [128, 1, 1], "bytes": None},
        ]
        corr_b2 = correlate_vllm_graph_replay(
            backbone_ops=prefill_backbone,
            graph_activities=graph_nodes_b2,
            prefill_tokens=4096,
            scheduled_q_lens=[1, 1],
            scheduled_kv_lens=[4097, 4097],
        )
        self.assertEqual(len(corr_b2), 2)
        self.assertEqual(corr_b2[0][0]["input_dims"][0], [2, 4096])
        self.assertEqual(self.qwen.predict(corr_b2[0][0], activities=corr_b2[0][1])["status"], "modeled")

        # 3. FlashAttention Causal Prefill (S=8192, 36 层总和 ~129.9ms vs 实测 129.39ms), TorchInductor triton_*, reshape_and_cache_flash 与 Memcpy HtoA
        p_fa_8k = self.qwen.predict(
            {
                "op": "FlashAttnVarlenFunc",
                "input_dims": [[8192, 32, 128], [512, 16, 8, 128], [512, 16, 8, 128], [8192, 32, 128]],
                "input_types": ["c10::BFloat16"] * 4,
                "input_strides": [[4096, 128, 1], [16384, 1024, 128, 1], [16384, 1024, 128, 1], [4096, 128, 1]],
                "concrete_inputs": ["", "", "", ""],
                "vllm_q_lens": [8192],
                "vllm_kv_lens": [8192],
            },
            activities=[{
                "kind": "kernel",
                "name": "flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4, true, true>>",
                "grid": [64, 1, 32],
                "block": [128, 1, 1],
                "bytes": None,
            }],
        )
        self.assertLess(abs(36.0 * p_fa_8k["device_body_us"] - 129390.0) / 129390.0, 0.05)

        p_triton_red = self.qwen.predict(
            {
                "op": "triton_red_fused_add_mean_mul_pow_rsqrt_2",
                "input_dims": [[4096, 2560]] * 5,
                "input_types": ["c10::BFloat16"] * 5,
                "input_strides": [[2560, 1]] * 5,
                "concrete_inputs": [""] * 5,
            },
            activities=[{"kind": "kernel", "name": "triton_red_fused_add_mean_mul_pow_rsqrt_2", "grid": [4096, 1, 1], "block": [512, 1, 1], "bytes": None}],
        )
        self.assertEqual(p_triton_red["status"], "modeled")

        p_cache = self.qwen.predict(
            {
                "op": "vllm::reshape_and_cache_flash",
                "input_dims": [[8192, 8, 128], [8192, 8, 128], [512, 16, 8, 128], [512, 16, 8, 128], [8192]],
                "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "long int"],
                "input_strides": [[1024, 128, 1], [1024, 128, 1], [16384, 1024, 128, 1], [16384, 1024, 128, 1], [1]],
                "concrete_inputs": [""] * 5,
            },
            activities=[{"kind": "kernel", "name": "reshape_and_cache_flash_kernel", "grid": [8192, 1, 1], "block": [512, 1, 1], "bytes": None}],
        )
        self.assertLess(abs(p_cache["device_body_us"] - 56.0) / 56.0, 0.25)

        p_htoa = self.qwen.predict(
            {
                "op": "aten::copy_",
                "input_dims": [[8], [8], []],
                "input_types": ["int", "int", "bool"],
                "input_strides": [[1], [1], []],
                "concrete_inputs": ["", "", "True"],
            },
            activities=[{"kind": "gpu_memcpy", "name": "Memcpy HtoA (Pinned -> Array)", "grid": None, "block": None, "bytes": None}],
        )
        self.assertEqual(p_htoa["status"], "modeled")

        # 4. vLLM 异步一步超前双时钟时间线模拟（含空窗口排空最后一步 GPU 队列）
        cfg = HostDeviceTimelineConfig.from_profile(self.profile)
        step_pref = AsyncSchedulerStepSpec(
            events=[HostDeviceKernelEvent(body_us=100000.0, preceding_metadata_calls=20)],
            is_prefill_step=True,
        )
        step_dec = AsyncSchedulerStepSpec(
            events=[HostDeviceKernelEvent(body_us=9000.0, preceding_metadata_calls=5, is_graph_replay=True)],
        )
        step_drain = AsyncSchedulerStepSpec(events=(), trailing_metadata_calls=2)
        vis = simulate_async_visible_token_timeline(
            [step_pref, step_dec, step_dec, step_dec, step_drain],
            [2, 1, 1, 1],
            cfg,
        )
        self.assertEqual(len(vis), 4)
        self.assertGreater(vis[0].predicted_wall_us, 100000.0)
        self.assertGreater(vis[-1].predicted_wall_us, 8000.0)
        self.assertEqual(simulate_async_visible_token_timeline((), (), cfg), [])

    def test_reviewer_edge_cases_amax_einsum_multibranch_attn_dist_and_dispatch_mode(self) -> None:
        # 1. torch.amax 单返回张量语义 vs torch.max namedtuple，安全 Softmax 链不断边
        def _safe_softmax(x):
            m = SYMBOLIC_TORCH.amax(x, dim=-1, keepdim=True)
            e = SYMBOLIC_TORCH.exp(x - m)
            return e / SYMBOLIC_TORCH.sum(e, dim=-1, keepdim=True)

        sp_sm = extract_kernel_spec(_safe_softmax, {"x": InputSpec((4, 1024), DType.FP32)})
        self.assertGreaterEqual(len(sp_sm.candidate_dags[0].edges), 3)

        def _max_values(x):
            return SYMBOLIC_TORCH.max(x, dim=-1, keepdim=True).values

        sp_mv = extract_kernel_spec(_max_values, {"x": InputSpec((4, 1024), DType.FP32)})
        self.assertEqual(len(sp_mv.candidate_dags[0].stages), 2)

        # 2. torch.einsum 跨轴批收缩 (BSHD, S_q != S_kv) 与多分支 ALiBi / 比较掩码 / 5D GQA 注意力自动识别
        def _bshd_einsum_attn(q, k, v):
            scores = SYMBOLIC_TORCH.einsum("bshd,bkhd->bhsk", q, k) * 0.088388
            probs = SYMBOLIC_F.softmax(scores, dim=-1)
            return SYMBOLIC_TORCH.einsum("bhsk,bkhd->bshd", probs, v)

        sp_ein = extract_kernel_spec(
            _bshd_einsum_attn,
            {
                "q": InputSpec((2, 512, 8, 128), DType.BF16),
                "k": InputSpec((2, 1024, 8, 128), DType.BF16),
                "v": InputSpec((2, 1024, 8, 128), DType.BF16),
            },
        )
        self.assertEqual(sp_ein.tensor_map()["out"].shape, (2, 512, 8, 128))
        self.assertIn("flash_online_attn", [d.dag_id for d in sp_ein.candidate_dags])
        self.assertIn("explicit_attn", [d.dag_id for d in sp_ein.candidate_dags])

        def _masked_alibi_5d_gqa(q, k, v, pos_q, pos_k, slopes):
            q5 = q.view(1, 8, 4, 256, 64)
            diff = pos_q - pos_k
            bias = slopes * diff
            valid = pos_q >= pos_k
            raw = bias + (q5 @ k[:, :, None, :, :].transpose(-2, -1)) * 0.125
            scores = SYMBOLIC_TORCH.where(valid, raw, -1e4)
            probs = SYMBOLIC_F.softmax(scores, dim=-1)
            return (probs @ v[:, :, None, :, :]).reshape(1, 32, 256, 64)

        sp_m5 = extract_kernel_spec(
            _masked_alibi_5d_gqa,
            {
                "q": InputSpec((1, 32, 256, 64), DType.BF16),
                "k": InputSpec((1, 8, 256, 64), DType.BF16),
                "v": InputSpec((1, 8, 256, 64), DType.BF16),
                "pos_q": InputSpec((1, 1, 1, 256, 1), DType.BF16),
                "pos_k": InputSpec((1, 1, 1, 1, 256), DType.BF16),
                "slopes": InputSpec((1, 8, 4, 1, 1), DType.BF16),
            },
        )
        self.assertIn("flash_online_attn", [d.dag_id for d in sp_m5.candidate_dags])

        # 3. 标准 PyTorch 双参数集合通信签名 + data_ptr 非零偏移不重复降级对齐 + unique_buckets > 2048 原子剪裁
        def _dist_2arg_fn(x):
            out = SYMBOLIC_TORCH.empty_like(x)
            SYMBOLIC_DIST.all_to_all_single(out, x)
            return out

        sp_d2 = extract_kernel_spec(_dist_2arg_fn, {"x": InputSpec((1024, 256), DType.BF16)})
        self.assertTrue(any(st.kind == StageKind.COLLECTIVE_COMM for st in sp_d2.candidate_dags[0].stages))

        sliced_live = _DuckLiveTensor((16, 64), "torch.bfloat16", (72, 1), 0x7F0000000020, offset=8)
        self.assertEqual(InputSpec.from_any(sliced_live).resolved_alignment_bytes(), 32)

        def _wide_atom(dst, idx, src):
            dst.index_add_(0, idx, src)
            return dst

        sp_wide = extract_kernel_spec(
            _wide_atom,
            {
                "dst": InputSpec((8192, 64), DType.FP32, role="inout"),
                "idx": InputSpec((4096,), DType.INT64, sample_indices=list(range(4096))),
                "src": InputSpec((4096, 64), DType.FP32),
            },
        )
        self.assertNotIn(ReductionPolicy.SMEM_PRIVATE_ATOMIC, sp_wide.candidate_dags[0].reduction_candidates)

        # 4. GraphCaptureShapeRecorder OpOverload "aten.mm.out" 归一化与视图过滤 + sum/amax 次优筛查 + 混批预填充注意力
        rec_op = GraphCaptureShapeRecorder()
        rec_op.begin_capture(1)
        rec_op.record_node("aten.view.default", [[1, 4096]], ["c10::BFloat16"], [[4096, 1]])
        rec_op.record_node(
            "aten.mm.out",
            [[1, 4096], [4096, 2560], [1, 2560]],
            ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
            [[4096, 1], [1, 4096], [2560, 1]],
        )
        rec_op.end_capture()
        self.assertEqual(len(rec_op.graphs_by_batch[1]), 1)
        corr_op = correlate_vllm_graph_replay(
            backbone_ops=[],
            graph_activities=[{"kind": "kernel", "name": "gemvt_bf16bf16_bf16_f32_t256_n32_k64", "grid": [80, 1, 1], "block": [256, 1, 1], "bytes": None}],
            prefill_tokens=4096,
            recorder=rec_op,
        )
        self.assertEqual(self.qwen.predict(corr_op[0][0], activities=corr_op[0][1])["status"], "modeled")

        for red_op in ("aten::sum.dim_IntList", "aten::amax"):
            p_sub_red = self.qwen.predict(
                {
                    "op": red_op,
                    "input_dims": [[1, 98305], [1], [], [1]],
                    "input_types": ["float", "long int", "bool", "float"],
                    "input_strides": [[98305, 1], [1], [], [1]],
                    "concrete_inputs": ["", "[1]", "False", ""],
                },
                activities=[{
                    "kind": "kernel",
                    "name": "void at::native::InputPerOutputContinuousReduceKernel<512, 1, float, float, 1, true, false, int>(at::native::ReduceConfig)",
                    "grid": [1, 1, 1],
                    "block": [512, 1, 1],
                    "bytes": None,
                }],
            )
            self.assertGreaterEqual(p_sub_red["dispatch_suboptimality_x"], 3.0)

        p_4k_only = self.qwen.predict(
            {
                "op": "FlashAttnVarlenFunc",
                "input_dims": [[4096, 32, 128], [512, 16, 8, 128], [512, 16, 8, 128], [2]],
                "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "int"],
                "input_strides": [[4096, 128, 1], [16384, 1024, 128, 1], [16384, 1024, 128, 1], [1]],
                "concrete_inputs": ["", "", "", ""],
                "vllm_q_lens": [4096],
                "vllm_kv_lens": [4096],
            },
            activities=[{"kind": "kernel", "name": "flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4, true, true>>", "grid": [32, 1, 32], "block": [128, 1, 1], "bytes": None}],
        )
        p_mixed = self.qwen.predict(
            {
                "op": "FlashAttnVarlenFunc",
                "input_dims": [[4098, 32, 128], [1500, 16, 8, 128], [1500, 16, 8, 128], [4]],
                "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "int"],
                "input_strides": [[4096, 128, 1], [16384, 1024, 128, 1], [16384, 1024, 128, 1], [1]],
                "concrete_inputs": ["", "", "", ""],
                "vllm_q_lens": [4096, 1, 1],
                "vllm_kv_lens": [4096, 8192, 8192],
            },
            activities=[{"kind": "kernel", "name": "flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4, true, true>>", "grid": [34, 1, 32], "block": [128, 1, 1], "bytes": None}],
        )
        self.assertLess(p_mixed["device_body_us"], p_4k_only["device_body_us"] * 1.65)

        # 5. 模拟真实安装 torch 环境下的 TorchDispatchMode OpOverload/kwargs 捕获与无进程组 dist 兼容
        mock_torch = types.ModuleType("torch")
        mock_torch.__spec__ = importlib.machinery.ModuleSpec("torch", None)
        mock_utils = types.ModuleType("torch.utils")
        mock_pydisp = types.ModuleType("torch.utils._python_dispatch")
        mock_dist = types.ModuleType("torch.distributed")

        def _uninit_pg(*_a, **_kw):
            raise RuntimeError("Default process group has not been initialized")

        mock_dist.all_reduce = _uninit_pg  # type: ignore[attr-defined]
        active_modes = []

        class _MockDispatchMode:
            def __enter__(self):
                active_modes.append(self)
                return self

            def __exit__(self, *_exc):
                active_modes.pop()

        mock_torch.Tensor = _DuckLiveTensor  # type: ignore[attr-defined]
        for dt_attr in ("bfloat16", "float16", "float32", "float64", "int64", "int32", "bool", "uint8"):
            setattr(mock_torch, dt_attr, f"torch.{dt_attr}")
        mock_pydisp.TorchDispatchMode = _MockDispatchMode  # type: ignore[attr-defined]
        mock_utils._python_dispatch = mock_pydisp  # type: ignore[attr-defined]
        mock_torch.utils = mock_utils  # type: ignore[attr-defined]
        mock_torch.distributed = mock_dist  # type: ignore[attr-defined]

        class _ArgSpec:
            def __init__(self, nm):
                self.name = nm

        class _Schema:
            def __init__(self, nm, ov, arg_nms):
                self.name = nm
                self.overload_name = ov
                self.arguments = [_ArgSpec(n) for n in arg_nms]

        class _OpOverload:
            def __init__(self, dot_nm, schema_nm, ov, arg_nms):
                self._dot = dot_nm
                self._schema = _Schema(schema_nm, ov, arg_nms)
                self._overloadname = ov

            def __str__(self):
                return self._dot

            def __call__(self, *args, **kwargs):
                if active_modes:
                    md = active_modes.pop()
                    try:
                        return md.__torch_dispatch__(self, (), args, kwargs)
                    finally:
                        active_modes.append(md)
                return kwargs.get("out", args[0])

        op_view = _OpOverload("aten.view.default", "aten::view", "default", ["self", "size"])
        op_mm_out = _OpOverload("aten.mm.out", "aten::mm", "out", ["self", "mat2", "out"])
        saved_mods = {k: sys.modules.get(k) for k in ("torch", "torch.utils", "torch.utils._python_dispatch", "torch.distributed")}
        sys.modules["torch"] = mock_torch
        sys.modules["torch.utils"] = mock_utils
        sys.modules["torch.utils._python_dispatch"] = mock_pydisp
        sys.modules["torch.distributed"] = mock_dist
        try:
            rec_live = GraphCaptureShapeRecorder()
            ta = _DuckLiveTensor((2, 4096), "torch.bfloat16", (4096, 1), 0x7F0000000000)
            tb = _DuckLiveTensor((4096, 2560), "torch.bfloat16", (1, 4096), 0x7F0000100000)
            tc = _DuckLiveTensor((2, 2560), "torch.bfloat16", (2560, 1), 0x7F0000200000)
            with rec_live.capture_context(batch_size=2):
                op_view(ta, [2, 4096])
                op_mm_out(ta, tb, out=tc)
            self.assertEqual(len(rec_live.graphs_by_batch[2]), 1)
            self.assertEqual(rec_live.graphs_by_batch[2][0].op, "aten::mm.out")
            self.assertEqual(len(rec_live.graphs_by_batch[2][0].input_dims), 3)

            fn_ns = {"dist": mock_dist}
            exec("def _live_dist_fn(x):\n    y = x * 2.0\n    dist.all_reduce(y)\n    return y\n", fn_ns)
            sp_ld = extract_kernel_spec(fn_ns["_live_dist_fn"], {"x": ta})
            self.assertEqual(len(sp_ld.candidate_dags[0].stages), 2)
        finally:
            for m_nm, old_m in saved_mods.items():
                if old_m is None:
                    sys.modules.pop(m_nm, None)
                else:
                    sys.modules[m_nm] = old_m


if __name__ == "__main__":
    unittest.main()
