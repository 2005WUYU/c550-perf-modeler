"""针对 Qwen3-8B vLLM 长上下文物理机制修复、伪次优消除与通用适配器扩展的专项单元测试。"""

import ast
import hashlib
import importlib.machinery
from pathlib import Path
import re
import sys
import types
import unittest

from perf_modeler.core.comm_overlap_model import (
    estimate_comm_ideal_lb_us,
    estimate_comm_stage_us,
)
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.host_device_timeline import (
    AsyncSchedulerStepSpec,
    HostDeviceKernelEvent,
    HostDeviceTimelineConfig,
    simulate_async_visible_token_timeline,
)
from perf_modeler.core.physical_layout import resolve_stage_physical_traversal
from perf_modeler.schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    KernelSpec,
    StageNode,
    StageOpCounts,
    StrategyPoint,
    TensorAccessSpec,
    TensorContract,
)
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import (
    AxisRole,
    Difficulty,
    Domain,
    DType,
    StageKind,
    StorageSpace,
)
from perf_modeler.validation.qwen_inference_model import (
    QwenInferenceModel,
    _parse_mcblas_tiles,
    filter_mixed_attention_q_kv_lens,
)
from perf_modeler.validation.vllm_engine_adapter import (
    GraphCaptureShapeRecorder,
    correlate_vllm_graph_replay,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILE_PATH = REPO_ROOT / "profiles/c550_measured_profile.json"
EXPECTED_PROFILE_SHA256 = "94d67b3324fbc2ffde0f4e75227f88d376294b42d95bd55b3760c8da3f430dc5"


def _strip_docstrings(tree: ast.AST) -> set:
    doc_nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                doc_nodes.add(first.value)
    return doc_nodes


class TestQwen38BFixesAndSuboptimality(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = HardwareProfile.load_json(str(PROFILE_PATH))
        cls.qwen = QwenInferenceModel(str(PROFILE_PATH))

    def test_d2d_bilateral_scaling_sdma_floor_and_boundaries(self) -> None:
        # 1. 64 MiB 双边流量 (2 * payload_bytes) 对齐微探针实测 (SDMA ~127.5 us, SM copy ~108.0 us)
        bytes_64m = float(64 * 1024 * 1024)
        st_sdma = StageNode("c0", "sdma_d2d", StageKind.DMA_COPY, (), comm_primitive="d2d", comm_Payload_bytes=bytes_64m)
        st_sm = StageNode("c1", "sm_d2d", StageKind.DMA_COPY, (), comm_primitive="d2d_sm", comm_Payload_bytes=bytes_64m)
        t_sdma_64m = estimate_comm_stage_us(st_sdma, bytes_64m, self.profile)
        t_sm_64m = estimate_comm_stage_us(st_sm, bytes_64m, self.profile)
        self.assertGreater(t_sdma_64m, 120.0)
        self.assertLess(t_sdma_64m, 142.0)
        self.assertAlmostEqual(
            t_sm_64m,
            self.profile.quota.launch_overhead_device_us + (2.0 * bytes_64m) / (self.profile.movement.sm_copy_bw_gbs * 1000.0),
            places=2,
        )

        # 2. 图内小包 (8 KiB) SDMA 2D 节点固定底噪 (~10.5~11.0 us，绝不低估至 3.6 us)
        st_8k = StageNode("c2", "sdma_8k", StageKind.DMA_COPY, (), comm_primitive="d2d", comm_Payload_bytes=8192.0)
        t_sdma_8k = estimate_comm_stage_us(st_8k, 8192.0, self.profile)
        self.assertGreaterEqual(t_sdma_8k, 10.0)
        self.assertLessEqual(t_sdma_8k, 12.0)

        # 3. 边界输入 (0 B -> 1 GiB) 单调性与物理下界不穿透 (T_lb <= T_stage)
        prev_u = 0.0
        for sz in (0.0, 64.0, 8192.0, 1048576.0, bytes_64m, float(1024**3)):
            for prim in ("d2d", "d2d_sm"):
                st_b = StageNode("cb", prim, StageKind.DMA_COPY, (), comm_primitive=prim, comm_Payload_bytes=sz)
                t_st = estimate_comm_stage_us(st_b, sz, self.profile)
                t_lb = estimate_comm_ideal_lb_us(st_b, sz, self.profile)
                self.assertGreaterEqual(t_st, 0.0)
                self.assertLessEqual(t_lb, t_st + 1e-9)
                if prim == "d2d":
                    self.assertGreaterEqual(t_st + 1e-9, prev_u)
                    prev_u = t_st

    def test_unstaged_mcblas_bk_bsm_derivation_and_gemvt_wave_k_unroll(self) -> None:
        # 1. 无 _Xstage_ 后缀的 64x32x256 符号按 64 KiB BSM 硬上限推导 BK=(128, 256)，不硬截断为 32
        mc, nc, bk_cands, is_gemm_full, stg_cands = _parse_mcblas_tiles(
            "mcblas__Mck_bf16gemm_tn_64x32x256_4m1n4k_256t_bf16_bf16_fp32_sb_0_0",
            [768, 1, 1],
            m=2,
            n=24576,
            k=4096,
            mul=DType.BF16,
        )
        self.assertFalse(is_gemm_full)
        self.assertEqual((mc, nc), ((2,), (32,)))
        self.assertEqual(bk_cands, (128, 256))
        self.assertEqual(stg_cands, (1, 2))

        # 宽瓦片 256x32x128 受 64 KiB BSM 约束自然收敛为 (32, 64)
        _, _, bk_wide, _, _ = _parse_mcblas_tiles(
            "mcblas__Mck_bf16gemm_tn_256x32x128_4m1n4k_256t_bf16_bf16_fp32_sb_0_0",
            [594, 1, 1],
            m=2,
            n=151936,
            k=4096,
            mul=DType.BF16,
        )
        self.assertEqual(bk_wide, (32, 64))

        # Decode M=2 小矩阵乘 [2, 4096] x [4096, 24576] 预测不过度高估且无 Split-K 伪次优
        p_m2 = self.qwen.predict(
            {
                "op": "aten::mm.out",
                "input_dims": [[2, 4096], [4096, 24576], [2, 24576]],
                "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
                "input_strides": [[4096, 1], [1, 4096], [24576, 1]],
            },
            activities=[
                {
                    "kind": "kernel",
                    "name": "mcblas__Mck_bf16gemm_tn_64x32x256_4m1n4k_256t_bf16_bf16_fp32_sb_0_0",
                    "grid": [768, 1, 1],
                    "block": [256, 1, 1],
                }
            ],
        )
        self.assertLess(p_m2["device_body_us"], 155.0)
        self.assertLessEqual(p_m2["dispatch_suboptimality_x"], 1.15)

        # 2. b16gemvt_wave_kernel<64, 2, 8> 解析 8 路 K 展开预取，单向读有效带宽高于 <64, 2, 1>
        sig_gemv = {
            "op": "aten::mm.out",
            "input_dims": [[1, 4096], [4096, 24576], [1, 24576]],
            "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
            "input_strides": [[4096, 1], [1, 4096], [24576, 1]],
        }
        p_u8 = self.qwen.predict(
            sig_gemv,
            activities=[
                {
                    "kind": "kernel",
                    "name": "void b16gemvt_wave_kernel<64, 2, 8, int, float, __maca_bfloat16, __maca_bfloat16>()",
                    "grid": [12288, 1, 1],
                    "block": [64, 1, 1],
                }
            ],
        )
        p_u1 = self.qwen.predict(
            sig_gemv,
            activities=[
                {
                    "kind": "kernel",
                    "name": "void b16gemvt_wave_kernel<64, 2, 1, int, float, __maca_bfloat16, __maca_bfloat16>()",
                    "grid": [12288, 1, 1],
                    "block": [64, 1, 1],
                }
            ],
        )
        self.assertLess(p_u8["device_body_us"], p_u1["device_body_us"])
        self.assertLess(p_u8["device_body_us"], 136.0)
        self.assertLessEqual(p_u8["dispatch_suboptimality_x"], 1.05)

    def test_lsu_l2_scale_decode_splitkv_paged_steps_combine_l2_hot_and_mixed_filter(self) -> None:
        # 1. 非 MMA_LOOP 的 LSU 阶段在 16B 下单 CU L2 端口带宽严格受限于 33.43 GB/s/CU (不重复乘 1.845)
        t_in = TensorContract("x_hot", (4, 90, 4, 128), DType.FP32, storage=StorageSpace.L2_HOT)
        t_out = TensorContract("y_out", (4, 4, 128), DType.BF16, role="output", storage=StorageSpace.L2_HOT)
        axes_l2 = [
            AxisSpec("G", 4, AxisRole.PARALLEL, (1,)),
            AxisSpec("S", 90, AxisRole.REDUCTION, (90,)),
            AxisSpec("D", 512, AxisRole.PARALLEL, (512,)),
        ]
        st = StageNode(
            "comb",
            "l2_hot_combine",
            StageKind.REDUCTION_LOOP,
            ("G", "S", "D"),
            StageOpCounts({"valu_f32": 2.0}),
            [TensorAccessSpec("x_hot", "read", ("G", "S", "D")), TensorAccessSpec("y_out", "write", ("G", "D"))],
            reduction_axes=("S",),
        )
        dag = AlgorithmicDAG("d0", "d0", "d0", axes_l2, [st], [])
        spec = KernelSpec(
            "unit_l2_port_check",
            "unit_l2_port_check",
            Domain.LLM_INFERENCE,
            Difficulty.SIMPLE,
            "cfg0",
            "unit_l2_port_check",
            [t_in, t_out],
            [dag],
        )
        sigma = StrategyPoint("d0", (("G", 1), ("S", 90), ("D", 512)), 128, 1, (), vector_width_bytes=16)
        ok, _, _, occ = check_constraints_and_occupancy(spec, dag, sigma, self.profile)
        self.assertTrue(ok and occ is not None)
        _, _, brks = evaluate_strategy_cost(spec, dag, sigma, occ, self.profile, force_unfused_stages=True)
        per_cu_l2_gbs = self.profile.memory.l2_hot_read_bw_gbs / float(self.profile.quota.cu_count)
        expected_min_xbar_us = (brks[0].l2_bytes / float(occ.active_cu_count)) / (per_cu_l2_gbs * 1000.0)
        self.assertEqual(brks[0].hbm_bytes, 0.0)
        self.assertGreaterEqual(brks[0].mem_net_us, expected_min_xbar_us * 0.99)

        # 2. Decode Split-KV + combine_kernel 页块取整台阶 (S=4103 3 页/split vs S=6151 5 页/split) 与 B=1/2/4 combine 缩放
        def _eval_dec_attn(b_sz: int, kv_len: int, splits: int) -> dict:
            return self.qwen.predict(
                {
                    "op": "vllm::unified_attention_with_output",
                    "input_dims": [[b_sz, 32, 128], [2048, 16, 8, 128], [2048, 16, 8, 128], [b_sz, 32, 128]],
                    "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "c10::BFloat16"],
                    "input_strides": [[4096, 128, 1], [16384, 1024, 128, 1], [16384, 1024, 128, 1], [4096, 128, 1]],
                    "vllm_q_lens": [1] * b_sz,
                    "vllm_kv_lens": [kv_len] * b_sz,
                },
                activities=[
                    {
                        "kind": "kernel",
                        "name": "void flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 16, 16, 1, false, false, __maca_bfloat16>>()",
                        "grid": [1, 8 * b_sz, splits],
                        "block": [64, 1, 1],
                    },
                    {
                        "kind": "kernel",
                        "name": "void flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 16, 16, 1>, 8, 7, true, false>()",
                        "grid": [4 * b_sz, 1, 1],
                        "block": [256, 1, 1],
                    },
                ],
            )

        p_4103 = _eval_dec_attn(1, 4103, 90)
        p_4305 = _eval_dec_attn(1, 4305, 90)
        p_4320 = _eval_dec_attn(1, 4320, 90)
        p_4321 = _eval_dec_attn(1, 4321, 90)
        p_6151 = _eval_dec_attn(1, 6151, 90)
        self.assertEqual(len(p_4320["sub_kernel_body_us"]), 2)
        self.assertAlmostEqual(p_4305["sub_kernel_body_us"][0], p_4320["sub_kernel_body_us"][0], delta=0.05)
        self.assertGreater(p_4321["sub_kernel_body_us"][0] - p_4320["sub_kernel_body_us"][0], 0.5)
        self.assertGreater(p_6151["sub_kernel_body_us"][0] - p_4103["sub_kernel_body_us"][0], 4.0)
        self.assertAlmostEqual(p_4320["sub_kernel_body_us"][1], 16.36, delta=2.0)

        p_b2 = _eval_dec_attn(2, 4103, 45)
        p_b4 = _eval_dec_attn(4, 3079, 22)
        self.assertLess(p_b2["sub_kernel_body_us"][1], p_4320["sub_kernel_body_us"][1])
        self.assertLess(p_b4["sub_kernel_body_us"][1], p_b2["sub_kernel_body_us"][1])
        self.assertGreater(p_4320["dispatch_suboptimality_x"], 1.40)

        # 3. 混批 q_lens / kv_lens 拆分：V1 双算子严格过滤，V0 统一 varlen 保持全量，异常边界稳健退回
        q_mix, kv_mix = [1, 4096], [6145, 6144]
        fq_pref, fkv_pref = filter_mixed_attention_q_kv_lens(
            {"op": "FlashAttnVarlenFunc", "input_dims": [[4096, 32, 128]]},
            [{"name": "flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 64, 4>>"}],
            q_mix,
            kv_mix,
        )
        self.assertEqual((fq_pref, fkv_pref), ([4096], [6144]))

        fq_dec, fkv_dec = filter_mixed_attention_q_kv_lens(
            {"op": "vllm::unified_attention_with_output", "input_dims": [[4097, 32, 128]]},
            [
                {"name": "flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 16, 16, 1>>"},
                {"name": "flash_fwd_splitkv_combine_kernel<...>"},
            ],
            q_mix,
            kv_mix,
        )
        self.assertEqual((fq_dec, fkv_dec), ([1], [6145]))

        fq_v0, fkv_v0 = filter_mixed_attention_q_kv_lens(
            {"op": "FlashAttnVarlenFunc", "input_dims": [[4097, 32, 128]]},
            [{"name": "flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4>>"}],
            q_mix,
            kv_mix,
        )
        self.assertEqual((fq_v0, fkv_v0), ([1, 4096], [6145, 6144]))
        self.assertEqual(filter_mixed_attention_q_kv_lens({"op": "FlashAttnVarlenFunc"}, [], [], []), ([], []))
        self.assertEqual(filter_mixed_attention_q_kv_lens({"op": "FlashAttnVarlenFunc"}, [], [1, 4096], [10]), ([1, 4096], [10]))

    def test_triton_independent_ptr_codegen_rmsnorm_pack_width_and_l2_hot_floors(self) -> None:
        # 1. independent_ptr_codegen=True 时混合精度广播不触发 TensorIterator 4B 强制降级，false 时严格保留
        bf_t = TensorContract("qk", (8192, 32, 128), DType.BF16, physical_strides=(6144, 128, 1))
        fp_t = TensorContract("rstd", (8192, 32), DType.FP32, physical_strides=(32, 1))
        out_t = TensorContract("out", (8192, 32, 128), DType.BF16, role="output", physical_strides=(4096, 128, 1))
        axes = [
            AxisSpec("T", 8192, AxisRole.PARALLEL, (2,)),
            AxisSpec("H", 32, AxisRole.PARALLEL, (32,)),
            AxisSpec("D", 128, AxisRole.PARALLEL, (128,)),
        ]
        accs = [
            TensorAccessSpec("qk", "read", ("T", "H", "D")),
            TensorAccessSpec("rstd", "read", ("T", "H")),
            TensorAccessSpec("out", "write", ("T", "H", "D")),
        ]
        st_aten = StageNode("s0", "aten_ti", StageKind.SIMT_LOOP, ("T", "H", "D"), StageOpCounts(), accs, independent_ptr_codegen=False)
        st_triton = StageNode("s1", "triton_ptr", StageKind.SIMT_LOOP, ("T", "H", "D"), StageOpCounts(), accs, independent_ptr_codegen=True)
        sp_aten = KernelSpec("u0", "u0", Domain.LLM_INFERENCE, Difficulty.SIMPLE, "c0", "u0", [bf_t, fp_t, out_t], [AlgorithmicDAG("d", "d", "d", axes, [st_aten], [])])
        sp_triton = KernelSpec("u1", "u1", Domain.LLM_INFERENCE, Difficulty.SIMPLE, "c0", "u1", [bf_t, fp_t, out_t], [AlgorithmicDAG("d", "d", "d", axes, [st_triton], [])])
        p_aten = resolve_stage_physical_traversal(spec=sp_aten, stage=st_aten, par_axes=axes, red_axes=[], l2_eff_bytes=7e6)
        p_triton = resolve_stage_physical_traversal(spec=sp_triton, stage=st_triton, par_axes=axes, red_axes=[], l2_eff_bytes=7e6)
        self.assertEqual(p_aten.forced_vec_bytes, 4)
        self.assertEqual(p_triton.forced_vec_bytes, 16)

        # 2. rms_norm_4 打包字节约束 (1024/1024 -> 2B) 与 Decode L2_HOT 微核连续底噪 (~2.5 us vs add_mean ~4.8-5.5 us)
        p_rms_pref = self.qwen.predict(
            {
                "op": "triton_red_fused_rms_norm_4",
                "input_dims": [[8192, 6144], [8192, 8, 1], [], []],
                "input_types": ["c10::BFloat16", "float", "Scalar", "Scalar"],
                "input_strides": [[6144, 1], [8, 1, 1], [], []],
            },
            activities=[{"kind": "kernel", "name": "triton_red_fused_rms_norm_4", "grid": [1024, 1, 1], "block": [1024, 1, 1]}],
        )
        self.assertGreater(p_rms_pref["device_body_us"], 12.5)
        self.assertLess(p_rms_pref["device_body_us"], 17.5)

        p_rms_dec = self.qwen.predict(
            {
                "op": "triton_red_fused_rms_norm_4",
                "input_dims": [[1, 6144], [1, 8, 1], [], []],
                "input_types": ["c10::BFloat16", "float", "Scalar", "Scalar"],
                "input_strides": [[6144, 1], [8, 1, 1], [], []],
            },
            activities=[{"kind": "kernel", "name": "triton_red_fused_rms_norm_4", "grid": [1, 1, 1], "block": [1024, 1, 1]}],
        )
        self.assertAlmostEqual(p_rms_dec["device_body_us"], 2.50, delta=0.45)

        p_am2_dec = self.qwen.predict(
            {
                "op": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_2",
                "input_dims": [[1, 4096], [1, 4096], [1, 4096], [4096], [1, 4096], [1, 4096], [], []],
                "input_types": ["c10::BFloat16"] * 6 + ["Scalar", "Scalar"],
                "input_strides": [[4096, 1]] * 3 + [[1]] + [[4096, 1]] * 2 + [[], []],
            },
            activities=[{"kind": "kernel", "name": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_2", "grid": [1, 1, 1], "block": [512, 1, 1]}],
        )
        self.assertAlmostEqual(p_am2_dec["device_body_us"], 5.45, delta=0.60)
        self.assertEqual(p_am2_dec["dispatch_suboptimality_x"], 1.0)

        # 3. 超 2 GiB 偏移下 Triton 64 位核内寻址不触发额外 Host 递归拆核
        p_rms_big = self.qwen.predict(
            {
                "op": "triton_red_fused_rms_norm_1",
                "input_dims": [[32768, 36864], [32768, 32, 1], [], []],
                "input_types": ["c10::BFloat16", "float", "Scalar", "Scalar"],
                "input_strides": [[36864, 1], [32, 1, 1], [], []],
            },
            activities=[{"kind": "kernel", "name": "triton_red_fused_rms_norm_1", "grid": [16384, 1, 1], "block": [1024, 1, 1]}],
        )
        self.assertEqual(p_rms_big["stages"][0]["launch_sync_us"], self.profile.quota.launch_overhead_device_us)

    def test_native_cache_write_slot_mapping_scatter_and_triton_capture_hooks(self) -> None:
        # 1. reshape_and_cache_flash C++ 2B 标量核建模与 16B 向量化最优筛查
        p_kv = self.qwen.predict(
            {
                "op": "_C_cache_ops::reshape_and_cache_flash",
                "input_dims": [[8192, 8, 128], [8192, 8, 128], [2048, 16, 8, 128], [2048, 16, 8, 128], [8192]],
                "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "long int"],
                "input_strides": [[6144, 128, 1], [6144, 128, 1], [16384, 1024, 128, 1], [16384, 1024, 128, 1], [1]],
            },
            activities=[
                {
                    "kind": "kernel",
                    "name": "void vllm::reshape_and_cache_flash_kernel<__maca_bfloat16, __maca_bfloat16, (vllm::Fp8KVCacheDataType)0>()",
                    "grid": [8192, 1, 1],
                    "block": [1024, 1, 1],
                }
            ],
        )
        self.assertAlmostEqual(p_kv["device_body_us"], 81.9, delta=10.0)
        self.assertGreater(p_kv["dispatch_suboptimality_x"], 1.45)

        # 2. _compute_slot_mapping_kernel 显式契约、无契约自动推断与非法契约拦截
        slot_act = [{"kind": "kernel", "name": "_compute_slot_mapping_kernel", "grid": [2, 1, 1], "block": [256, 1, 1]}]
        p_slot_dec = self.qwen.predict(
            {
                "op": "[runtime mcModuleLaunchKernel]",
                "vllm_q_lens": [1],
                "slot_contract": {"num_tokens": 1, "max_num_tokens": 8192, "block_size": 16, "BLOCK_SIZE": 1024, "TOTAL_CP_WORLD_SIZE": 1},
            },
            activities=slot_act,
        )
        self.assertAlmostEqual(p_slot_dec["device_body_us"], 6.95, delta=0.8)
        self.assertGreater(p_slot_dec["dispatch_suboptimality_x"], 2.0)

        p_slot_inferred = self.qwen.predict({"op": "[runtime mcModuleLaunchKernel]", "vllm_q_lens": [3072]}, activities=slot_act)
        self.assertEqual(p_slot_inferred["status"], "modeled")
        self.assertAlmostEqual(p_slot_inferred["device_body_us"], 11.04, delta=2.5)

        p_slot_bad = self.qwen.predict(
            {
                "op": "[runtime mcModuleLaunchKernel]",
                "vllm_q_lens": [1, 1],
                "slot_contract": {"num_tokens": 2, "max_num_tokens": 8192, "block_size": 16, "BLOCK_SIZE": 1024, "TOTAL_CP_WORLD_SIZE": 1},
            },
            activities=slot_act,
        )
        self.assertEqual(p_slot_bad["status"], "unmapped")

        # 3. aten::scatter_.src 一维/二维支持与非法维度拦截
        p_sc1 = self.qwen.predict(
            {
                "op": "aten::scatter_.src",
                "input_dims": [[8192], [], [1], [1]],
                "input_types": ["int", "Scalar", "long int", "int"],
                "input_strides": [[1], [], [1], [1]],
                "concrete_inputs": ["", "0", "", ""],
            },
            activities=[{"kind": "kernel", "name": "_scatter_gather_elementwise_kernel<TensorAssign>", "grid": [1, 1, 1], "block": [256, 1, 1]}],
        )
        self.assertEqual(p_sc1["status"], "modeled")
        self.assertAlmostEqual(p_sc1["device_body_us"], 4.74, delta=0.6)

        p_sc_bad = self.qwen.predict(
            {
                "op": "aten::scatter_.src",
                "input_dims": [[8, 16], [], [8, 4], [8, 4]],
                "input_types": ["int", "Scalar", "long int", "int"],
                "input_strides": [[16, 1], [], [4, 1], [4, 1]],
                "concrete_inputs": ["", "1", "", ""],
            },
            activities=[{"kind": "kernel", "name": "_scatter_gather_elementwise_kernel<TensorAssign>", "grid": [1, 1, 1], "block": [256, 1, 1]}],
        )
        self.assertEqual(p_sc_bad["status"], "unmapped")

        # 4. GraphCaptureShapeRecorder.capture_context 捕获 Triton CachingAutotuner.run / JITFunction.run (含委托防重、warmup 跳过与异常恢复)
        mock_torch = types.ModuleType("torch")
        mock_torch.__spec__ = importlib.machinery.ModuleSpec("torch", None)
        mock_torch.bfloat16 = "torch.bfloat16"  # type: ignore[attr-defined]
        mock_torch.float16 = "torch.float16"  # type: ignore[attr-defined]
        mock_torch.float32 = "torch.float32"  # type: ignore[attr-defined]
        mock_torch.float64 = "torch.float64"  # type: ignore[attr-defined]
        mock_torch.int64 = "torch.int64"  # type: ignore[attr-defined]
        mock_torch.int32 = "torch.int32"  # type: ignore[attr-defined]
        mock_torch.bool = "torch.bool"  # type: ignore[attr-defined]
        mock_torch.uint8 = "torch.uint8"  # type: ignore[attr-defined]

        class _FakeTensor:
            def __init__(self, shape, dtype, strides):
                self.shape = shape
                self.dtype = dtype
                self._strides = strides

            def stride(self):
                return self._strides

        mock_torch.Tensor = _FakeTensor  # type: ignore[attr-defined]
        mock_utils = types.ModuleType("torch.utils")
        mock_pydisp = types.ModuleType("torch.utils._python_dispatch")

        class _MockDispatchMode:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        mock_pydisp.TorchDispatchMode = _MockDispatchMode  # type: ignore[attr-defined]
        mock_triton = types.ModuleType("triton")
        mock_rt = types.ModuleType("triton.runtime")
        mock_jit_mod = types.ModuleType("triton.runtime.jit")
        mock_at_mod = types.ModuleType("triton.runtime.autotuner")

        class JITFunction:
            def __init__(self, name: str):
                self.__name__ = name

            def run(self, *args, **kwargs):
                return ("jit_ok", len(args), bool(kwargs))

        class CachingAutotuner:
            def __init__(self, fn: JITFunction):
                self.fn = fn

            def run(self, *args, **kwargs):
                return self.fn.run(*args, **kwargs)

        mock_jit_mod.JITFunction = JITFunction  # type: ignore[attr-defined]
        mock_at_mod.CachingAutotuner = CachingAutotuner  # type: ignore[attr-defined]
        mod_names = (
            "torch",
            "torch.utils",
            "torch.utils._python_dispatch",
            "triton",
            "triton.runtime",
            "triton.runtime.jit",
            "triton.runtime.autotuner",
        )
        saved_mods = {k: sys.modules.get(k) for k in mod_names}
        sys.modules["torch"] = mock_torch
        sys.modules["torch.utils"] = mock_utils
        sys.modules["torch.utils._python_dispatch"] = mock_pydisp
        sys.modules["triton"] = mock_triton
        sys.modules["triton.runtime"] = mock_rt
        sys.modules["triton.runtime.jit"] = mock_jit_mod
        sys.modules["triton.runtime.autotuner"] = mock_at_mod
        try:
            orig_jit_run = JITFunction.run
            orig_at_run = CachingAutotuner.run
            fn_a = JITFunction("triton_poi_fused_mul_silu_1")
            at_a = CachingAutotuner(fn_a)
            fn_b = JITFunction("triton_red_fused_rms_norm_4")

            rec = GraphCaptureShapeRecorder()
            with rec.capture_context(batch_size=2):
                at_a.run(
                    _FakeTensor((2, 24576), "torch.bfloat16", (24576, 1)),
                    _FakeTensor((2, 12288), "torch.bfloat16", (12288, 1)),
                    24576,
                    grid=(6, 1, 1),
                    warmup=False,
                )
                fn_b.run(
                    _FakeTensor((2, 6144), "torch.bfloat16", (6144, 1)),
                    _FakeTensor((2, 8, 1), "torch.float32", (8, 1, 1)),
                    16,
                    128,
                    grid=(2, 1, 1),
                    warmup=False,
                )
                at_a.run(_FakeTensor((2, 24576), "torch.bfloat16", (24576, 1)), warmup=True)

            self.assertIs(JITFunction.run, orig_jit_run)
            self.assertIs(CachingAutotuner.run, orig_at_run)
            self.assertEqual(len(rec.graphs_by_batch[2]), 2)
            corr = correlate_vllm_graph_replay(
                backbone_ops=[],
                graph_activities=[
                    {"kind": "kernel", "name": "triton_poi_fused_mul_silu_1", "grid": [6, 1, 1], "block": [512, 1, 1]},
                    {"kind": "kernel", "name": "triton_red_fused_rms_norm_4", "grid": [2, 1, 1], "block": [1024, 1, 1]},
                ],
                prefill_tokens=4096,
                recorder=rec,
            )
            self.assertEqual(corr[0][0]["input_dims"][0], [2, 24576])
            self.assertEqual(corr[1][0]["input_dims"][1], [2, 8, 1])
        finally:
            for k, old_m in saved_mods.items():
                if old_m is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old_m

        # 5. 多分块预填充 (spv=[5, 1, 1, 1]) 异步可见 Token 时间线同步点校验
        cfg = HostDeviceTimelineConfig.from_profile(self.profile)
        chunks = [AsyncSchedulerStepSpec(events=(HostDeviceKernelEvent(100000.0),), is_prefill_step=(i == 0)) for i in range(4)]
        decs = [AsyncSchedulerStepSpec(events=(HostDeviceKernelEvent(12000.0),)) for _ in range(3)]
        drain = AsyncSchedulerStepSpec(events=(), trailing_metadata_calls=2)
        vis_multi = simulate_async_visible_token_timeline([*chunks, *decs, drain], [5, 1, 1, 1], cfg)
        self.assertEqual(len(vis_multi), 4)
        self.assertGreater(vis_multi[0].predicted_wall_us, 395000.0)
        self.assertLess(vis_multi[1].predicted_wall_us, 18000.0)

    def test_false_suboptimality_zero_true_suboptimality_detection_and_redlines(self) -> None:
        # 1. CU 未铺满 (B=2,4 <= 104) 时 triton_red 与 triton_poi 绝不产生伪次优
        for b_sz in (2, 4):
            p_red = self.qwen.predict(
                {
                    "op": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0",
                    "input_dims": [[b_sz, 4096], [b_sz, 4096], [4096], [b_sz, 4096], [], []],
                    "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "Scalar", "Scalar"],
                    "input_strides": [[4096, 1], [4096, 1], [1], [4096, 1], [], []],
                },
                activities=[{"kind": "kernel", "name": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0", "grid": [b_sz, 1, 1], "block": [512, 1, 1]}],
            )
            self.assertLessEqual(p_red["dispatch_suboptimality_x"], 1.05)

            p_poi = self.qwen.predict(
                {
                    "op": "triton_poi_fused_add_mul_sub_6",
                    "input_dims": [[b_sz, 6144], [b_sz, 32, 1], [128], [b_sz], [40960, 128], [b_sz, 32, 64], [b_sz, 32, 64], []],
                    "input_types": ["c10::BFloat16", "float", "c10::BFloat16", "long int", "c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "Scalar"],
                    "input_strides": [[6144, 1], [32, 1, 1], [1], [1], [128, 1], [4096, 128, 1], [4096, 128, 2], []],
                },
                activities=[{"kind": "kernel", "name": "triton_poi_fused_add_mul_sub_6", "grid": [b_sz, 1, 1], "block": [512, 1, 1]}],
            )
            self.assertLessEqual(p_poi["dispatch_suboptimality_x"], 1.05)

        # 2. 真次优检出：B=2 Prefill FlashAttnVarlenFunc 派发 BM=64 相比 BM=128 显著次优 (>1.25x)
        p_fa_b2 = self.qwen.predict(
            {
                "op": "FlashAttnVarlenFunc",
                "input_dims": [[8192, 32, 128], [1024, 16, 8, 128], [1024, 16, 8, 128], [3]],
                "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "int"],
                "input_strides": [[4096, 128, 1], [16384, 1024, 128, 1], [16384, 1024, 128, 1], [1]],
                "vllm_q_lens": [4096, 4096],
                "vllm_kv_lens": [4096, 4096],
            },
            activities=[
                {
                    "kind": "kernel",
                    "name": "void flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 64, 4, false, false, __maca_bfloat16>>()",
                    "grid": [64, 2, 8],
                    "block": [256, 1, 1],
                }
            ],
        )
        self.assertGreater(p_fa_b2["dispatch_suboptimality_x"], 1.25)

        # 3. 红线审计：perf_modeler/core/*.py 零模型名硬编码，且 c550_measured_profile.json SHA-256 零改动
        h = hashlib.sha256(PROFILE_PATH.read_bytes()).hexdigest()
        self.assertEqual(h, EXPECTED_PROFILE_SHA256)

        model_pat = re.compile(r"\b(?:qwen|qwen3|4b|8b)\b", re.IGNORECASE)
        for py_path in sorted((REPO_ROOT / "perf_modeler/core").glob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            doc_nodes = _strip_docstrings(tree)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in doc_nodes:
                    self.assertIsNone(
                        model_pat.search(node.value),
                        f"Forbidden model literal {node.value!r} found in {py_path.name}",
                    )

    def test_reviewer_piecewise_graphs_shapeless_graph_l2_hot_and_plan_ranking(self) -> None:
        # 1. from_graph_captures_doc 保护整图不被分段子图覆盖、拼接无整图批次分段链、并兼容图内原生 D2D 拷贝节点
        doc_mixed = {
            "captures": [
                {
                    "id": "cap-full-b1",
                    "batch_tokens": 1,
                    "graph_descriptor": {"num_tokens": 1, "uniform": True},
                    "dispatcher_nodes": [
                        {"op": "aten::mm.out", "input_dims": [[1, 4096], [4096, 6144], [1, 6144]], "input_strides": [[4096, 1], [1, 4096], [6144, 1]], "input_types": ["c10::BFloat16"] * 3, "seq": 1},
                        {"op": "vllm::unified_kv_cache_update", "input_dims": [[1, 8, 128]], "input_strides": [[1024, 128, 1]], "input_types": ["c10::BFloat16"], "seq": 2},
                        {"op": "vllm::unified_attention_with_output", "input_dims": [[1, 32, 128], [256, 16, 8, 128]], "input_strides": [[4096, 128, 1], [16384, 1024, 128, 1]], "input_types": ["c10::BFloat16"] * 2, "seq": 3},
                        {"op": "_C::weak_ref_tensor", "input_dims": [[1, 4096]], "input_strides": [[4096, 1]], "input_types": ["c10::BFloat16"], "seq": 4},
                    ],
                    "triton_launches": [
                        {"op": "triton_red_fused__to_copy_embedding_rms_norm_0", "input_dims": [[1], [151936, 4096], [4096], [1, 4096], [1, 4096]], "input_strides": [[1], [4096, 1], [1], [4096, 1], [4096, 1]], "input_types": ["int", "c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "c10::BFloat16"], "seq": 0},
                    ],
                },
                {
                    "id": "cap-piece-b1-tail",
                    "batch_tokens": 1,
                    "graph_descriptor": {"num_tokens": 1, "uniform": False},
                    "dispatcher_nodes": [
                        {"op": "aten::mm.out", "input_dims": [[1, 12288], [12288, 4096], [1, 4096]], "input_strides": [[12288, 1], [1, 12288], [4096, 1]], "input_types": ["c10::BFloat16"] * 3, "seq": 0},
                    ],
                    "triton_launches": [],
                },
                {
                    "id": "cap-piece-b8-0",
                    "batch_tokens": 8,
                    "graph_descriptor": {"num_tokens": 8, "uniform": False},
                    "dispatcher_nodes": [
                        {"op": "aten::mm.out", "input_dims": [[8, 4096], [4096, 6144], [8, 6144]], "input_strides": [[4096, 1], [1, 4096], [6144, 1]], "input_types": ["c10::BFloat16"] * 3, "seq": 1},
                    ],
                    "triton_launches": [
                        {"op": "triton_red_fused__to_copy_embedding_rms_norm_0", "input_dims": [[8], [151936, 4096]], "input_strides": [[1], [4096, 1]], "input_types": ["int", "c10::BFloat16"], "seq": 0},
                    ],
                },
                {
                    "id": "cap-piece-b8-1",
                    "batch_tokens": 8,
                    "graph_descriptor": {"num_tokens": 8, "uniform": False},
                    "dispatcher_nodes": [
                        {"op": "aten::mm.out", "input_dims": [[8, 4096], [4096, 4096], [8, 4096]], "input_strides": [[4096, 1], [1, 4096], [4096, 1]], "input_types": ["c10::BFloat16"] * 3, "seq": 0},
                        {"op": "aten::mm.out", "input_dims": [[8, 4096], [4096, 24576], [8, 24576]], "input_strides": [[4096, 1], [1, 4096], [24576, 1]], "input_types": ["c10::BFloat16"] * 3, "seq": 2},
                    ],
                    "triton_launches": [
                        {"op": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0", "input_dims": [[8, 4096], [8, 4096], [4096], [8, 4096]], "input_strides": [[4096, 1], [4096, 1], [1], [4096, 1]], "input_types": ["c10::BFloat16"] * 4, "seq": 1},
                    ],
                },
            ]
        }
        rec_m = GraphCaptureShapeRecorder.from_graph_captures_doc(doc_mixed)
        self.assertEqual(len(rec_m.graphs_by_batch[1]), 4)
        self.assertEqual(len(rec_m.graphs_by_batch[8]), 5)
        self.assertEqual(len(rec_m.subgraphs_by_batch[8]), 2)

        corr_full_b1 = correlate_vllm_graph_replay(
            [],
            [
                {"kind": "kernel", "name": "triton_red_fused__to_copy_embedding_rms_norm_0", "grid": [1, 1, 1], "block": [256, 1, 1]},
                {"kind": "kernel", "name": "void b16gemvt_kernel<64, 8, 4, 4>()", "grid": [768, 1, 1], "block": [64, 1, 1]},
                {"kind": "kernel", "name": "void vllm::reshape_and_cache_flash_kernel<>()", "grid": [1, 1, 1], "block": [1024, 1, 1]},
                {"kind": "kernel", "name": "void flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 16, 16, 1>>()", "grid": [1, 8, 45], "block": [64, 1, 1]},
                {"kind": "kernel", "name": "void flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 16, 16, 1>, 8>()", "grid": [4, 1, 1], "block": [256, 1, 1]},
                {"kind": "gpu_memcpy", "name": "Memcpy HtoA (Device -> Device)", "bytes": 8192},
            ],
            prefill_tokens=1,
            scheduled_q_lens=[1, 2048],
            scheduled_kv_lens=[4096, 2048],
            recorder=rec_m,
        )
        self.assertEqual(len(corr_full_b1), 5)
        self.assertEqual(corr_full_b1[2][0]["op"], "vllm::unified_kv_cache_update")
        self.assertEqual(corr_full_b1[3][0]["op"], "vllm::unified_attention_with_output")
        self.assertEqual(corr_full_b1[3][0]["vllm_q_lens"], [1])
        self.assertEqual(corr_full_b1[4][0]["op"], "[device memcpy]")

        corr_sub1_b8 = correlate_vllm_graph_replay(
            [],
            [
                {"kind": "kernel", "name": "mcblas__Mck_bf16gemm_tn_64x32x256_4m1n4k_256t_bf16_bf16_fp32_sb_0_0", "grid": [64, 1, 1], "block": [256, 1, 1]},
                {"kind": "kernel", "name": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0", "grid": [8, 1, 1], "block": [512, 1, 1]},
                {"kind": "kernel", "name": "mcblas__Mck_bf16gemm_tn_64x32x256_4m1n4k_256t_bf16_bf16_fp32_sb_0_0", "grid": [384, 1, 1], "block": [256, 1, 1]},
            ],
            prefill_tokens=1,
            recorder=rec_m,
            subgraph_ordinal=1,
        )
        self.assertEqual(corr_sub1_b8[0][0]["input_dims"], [[8, 4096], [4096, 4096], [8, 4096]])
        self.assertEqual(corr_sub1_b8[2][0]["input_dims"], [[8, 4096], [4096, 24576], [8, 24576]])

        # 2. 无张量契约整图 [runtime mcGraphLaunch] 自动从核网格推断主干维度，保证跨批大小严格单调递增
        def _synth_layer_graph(b_tok: int) -> list:
            if b_tok == 1:
                qkv_r = {"kind": "kernel", "name": "void b16gemvt_kernel<64, 8, 8, 4>()", "grid": [768, 1, 1], "block": [64, 1, 1]}
                o_r = {"kind": "kernel", "name": "void b16gemvt_kernel<64, 8, 4, 4>()", "grid": [512, 1, 1], "block": [64, 1, 1]}
                gu_r = {"kind": "kernel", "name": "void b16gemvt_wave_kernel<64, 2, 8>()", "grid": [12288, 1, 1], "block": [64, 1, 1]}
                dn_r = [{"kind": "kernel", "name": "void b16gemvt_kernel<64, 8, 4, 4>()", "grid": [512, 1, 1], "block": [64, 1, 1]}]
            else:
                qkv_r = {"kind": "kernel", "name": "mcblas__Mck_bf16gemm_tn_64x32x256_4m1n4k_256t_bf16_bf16_fp32_sb_0_0", "grid": [96, 1, 1], "block": [256, 1, 1]}
                o_r = {"kind": "kernel", "name": "mcblas__Mck_bf16gemm_tn_64x32x256_4m1n4k_256t_bf16_bf16_fp32_sb_0_0", "grid": [64, 1, 1], "block": [256, 1, 1]}
                gu_r = {"kind": "kernel", "name": "mcblas__Mck_bf16gemm_tn_64x32x256_4m1n4k_256t_bf16_bf16_fp32_sb_0_0", "grid": [384, 1, 1], "block": [256, 1, 1]}
                dn_r = [
                    {"kind": "kernel", "name": "mcblas__Mck_bf16gemm_tn_64x32x256_4m1n4k_256t_bf16_bf16_fp32_sb_0_0", "grid": [64, 1, 6], "block": [256, 1, 1]},
                    {"kind": "kernel", "name": "void mcblas_devDstElementwiseAdd_kernel()", "grid": [128, 1, 1], "block": [256, 1, 1]},
                ]
            layer = [
                qkv_r,
                {"kind": "kernel", "name": "triton_red_fused_rms_norm_3", "grid": [max(1, b_tok // 2), 1, 1], "block": [1024, 1, 1]},
                {"kind": "kernel", "name": "triton_red_fused_rms_norm_4", "grid": [1, 1, 1], "block": [1024, 1, 1]},
                {"kind": "kernel", "name": "triton_poi_fused_add_mul_sub_5", "grid": [1, 1, 1], "block": [512, 1, 1]},
                {"kind": "kernel", "name": "triton_poi_fused_add_mul_sub_6", "grid": [max(1, b_tok // 2), 1, 1], "block": [512, 1, 1]},
                {"kind": "kernel", "name": "void vllm::reshape_and_cache_flash_kernel<>()", "grid": [b_tok, 1, 1], "block": [1024, 1, 1]},
                {"kind": "kernel", "name": "void flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 16, 16, 1>>()", "grid": [1, 8 * b_tok, 32], "block": [64, 1, 1]},
                {"kind": "kernel", "name": "void flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 16, 16, 1>, 8>()", "grid": [4 * b_tok, 1, 1], "block": [256, 1, 1]},
                {"kind": "gpu_memcpy", "name": "Memcpy HtoA (Device -> Device)", "bytes": 8192 * b_tok},
                o_r,
                {"kind": "kernel", "name": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0", "grid": [b_tok, 1, 1], "block": [512, 1, 1]},
                gu_r,
                {"kind": "kernel", "name": "triton_poi_fused_mul_silu_1", "grid": [3 * b_tok, 1, 1], "block": [512, 1, 1]},
                *dn_r,
                {"kind": "kernel", "name": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_2", "grid": [b_tok, 1, 1], "block": [512, 1, 1]},
            ]
            return [
                {"kind": "kernel", "name": "triton_red_fused__to_copy_embedding_rms_norm_0", "grid": [b_tok, 1, 1], "block": [256, 1, 1]},
                *layer,
                *layer,
            ]

        p_g1 = self.qwen.predict({"op": "[runtime mcGraphLaunch]"}, activities=_synth_layer_graph(1))
        p_g2 = self.qwen.predict({"op": "[runtime mcGraphLaunch]"}, activities=_synth_layer_graph(2))
        p_g4 = self.qwen.predict({"op": "[runtime mcGraphLaunch]"}, activities=_synth_layer_graph(4))
        self.assertEqual(p_g1["status"], "modeled")
        self.assertLess(p_g1["device_body_us"], p_g2["device_body_us"])
        self.assertLess(p_g2["device_body_us"], p_g4["device_body_us"])

        # 3. 原始 Kineto 签名（无 vllm_q_lens）、多核 Split-K 总耗时排序、以及无 vllm_q_lens 的显式 slot_contract
        p_fa_kineto = self.qwen.predict(
            {
                "op": "FlashAttnVarlenFunc",
                "input_dims": [[8192, 32, 128], [1024, 16, 8, 128], [1024, 16, 8, 128], [3]],
                "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "int"],
                "input_strides": [[4096, 128, 1], [16384, 1024, 128, 1], [16384, 1024, 128, 1], [1]],
                "concrete_inputs": ["", "", "", "", "", "4096", "4096"],
            },
            activities=[{"kind": "kernel", "name": "void flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 64, 4>>()", "grid": [64, 2, 8], "block": [256, 1, 1]}],
        )
        self.assertGreater(p_fa_kineto["dispatch_suboptimality_x"], 1.25)

        p_am_32k = self.qwen.predict(
            {"op": "aten::amax", "input_dims": [[1, 32768], [1], []], "input_types": ["c10::BFloat16", "Scalar", "Scalar"], "input_strides": [[32768, 1], [], []], "concrete_inputs": ["", "[1]", "False"]},
            activities=[{"kind": "kernel", "name": "at::native::reduce_kernel<512, 1, ReduceOp>", "grid": [1, 1, 1], "block": [512, 1, 1]}],
        )
        self.assertNotIn("semaphore_reset", p_am_32k["optimal_strategy"])

        p_slot_no_ql = self.qwen.predict(
            {"op": "[runtime mcModuleLaunchKernel]", "slot_contract": {"num_tokens": 3072, "max_num_tokens": 8192, "block_size": 16, "BLOCK_SIZE": 1024, "TOTAL_CP_WORLD_SIZE": 1}},
            activities=[{"kind": "kernel", "name": "_compute_slot_mapping_kernel", "grid": [2, 1, 1], "block": [256, 1, 1]}],
        )
        self.assertEqual(p_slot_no_ql["status"], "modeled")
        self.assertGreater(p_slot_no_ql["dispatch_suboptimality_x"], 2.0)

        # 4. L2_HOT 超 6.8 MiB 联合容量字节守恒与独立指针窄快轴行宽上限
        t_h1 = TensorContract("h1", (1048576,), DType.FP32, storage=StorageSpace.L2_HOT)
        t_h2 = TensorContract("h2", (1048576,), DType.FP32, storage=StorageSpace.L2_HOT)
        t_ho = TensorContract("ho", (2, 1048576), DType.FP32, role="output")
        ax_h = [AxisSpec("R", 2, AxisRole.PARALLEL, (1,)), AxisSpec("C", 1048576, AxisRole.PARALLEL, (256,))]
        st_h = StageNode(
            "sh",
            "sh",
            StageKind.SIMT_LOOP,
            ("R", "C"),
            StageOpCounts({"valu_f32": 1.0}),
            [TensorAccessSpec("h1", "read", ("C",)), TensorAccessSpec("h2", "read", ("C",)), TensorAccessSpec("ho", "write", ("R", "C"))],
        )
        dag_h = AlgorithmicDAG("dh", "dh", "dh", ax_h, [st_h], [])
        sp_h = KernelSpec("u_h", "u_h", Domain.LLM_INFERENCE, Difficulty.SIMPLE, "c0", "c0", [t_h1, t_h2, t_ho], [dag_h])
        sig_h = StrategyPoint("dh", (("R", 1), ("C", 256)), 256)
        ok_h, _, _, occ_h = check_constraints_and_occupancy(sp_h, dag_h, sig_h, self.profile)
        self.assertTrue(ok_h and occ_h is not None)
        _, _, brks_h = evaluate_strategy_cost(sp_h, dag_h, sig_h, occ_h, self.profile, force_unfused_stages=True)
        hbm_r_actual = brks_h[0].hbm_bytes - t_ho.logical_bytes
        self.assertGreater(hbm_r_actual, 1e6)
        self.assertAlmostEqual(hbm_r_actual + brks_h[0].l2_bytes, 4.0 * 4194304.0, delta=10.0)

        t_i8 = TensorContract("x_i8", (100, 4), DType.INT8, physical_strides=(16, 1))
        t_f32 = TensorContract("y_f32", (100, 4), DType.FP32, role="output", physical_strides=(4, 1))
        ax_g = [AxisSpec("R", 100, AxisRole.PARALLEL, (1,)), AxisSpec("C", 4, AxisRole.PARALLEL, (4,))]
        st_g = StageNode(
            "sg",
            "sg",
            StageKind.SIMT_LOOP,
            ("R", "C"),
            StageOpCounts(),
            [TensorAccessSpec("x_i8", "read", ("R", "C")), TensorAccessSpec("y_f32", "write", ("R", "C"))],
            independent_ptr_codegen=True,
        )
        sp_g = KernelSpec("u_g", "u_g", Domain.LLM_INFERENCE, Difficulty.SIMPLE, "c0", "c0", [t_i8, t_f32], [AlgorithmicDAG("d", "d", "d", ax_g, [st_g], [])])
        plan_g = resolve_stage_physical_traversal(spec=sp_g, stage=st_g, par_axes=ax_g, red_axes=[], l2_eff_bytes=7e6)
        self.assertIsNotNone(plan_g)
        self.assertLessEqual(plan_g.forced_vec_bytes, 4)


if __name__ == "__main__":
    unittest.main()
