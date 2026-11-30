"""针对 Qwen3-32B TP=2 沐曦 C550 四项核心物理机制修复、边界条件与红线纪律的专项单元测试。"""

import ast
import hashlib
from pathlib import Path
import re
from types import SimpleNamespace
import unittest

from perf_modeler.core.comm_overlap_model import (
    calibrated_mccl_protocol,
    estimate_comm_device_kernel_us,
    estimate_comm_ideal_lb_us,
    estimate_comm_stage_us,
)
from perf_modeler.schemas.kernel_schema import StageNode
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import StageKind
from perf_modeler.validation.qwen_inference_model import QwenInferenceModel
from perf_modeler.validation.uni3sim_bridge import Uni3SimC550Predictor
from perf_modeler.validation.vllm_engine_adapter import (
    _extract_backbone_from_prefill,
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


class TestQwen332BTP2Fixes(unittest.TestCase):
    def test_mccl_ll_dispatch_uses_the_observed_topology(self) -> None:
        def predict(op, symbol, elements, world=4):
            return self.qwen.predict(
                {"op": op, "world_size": world, "input_dims": [[elements]], "input_types": ["c10::BFloat16"]},
                activities=[{"kind": "kernel", "name": symbol}] if symbol else [],
            )

        fc = "mcclKernel_AllReduce_FC4_LL_Sum_bf16"
        ring = "mcclKernel_AllReduce_Ring_LL_Sum_bf16"
        gather = "mcclkernel_AllGather_FC4_LL_int8_t"
        # Direct exchange moves one complete local input per peer in either API.
        for elements in (37, 4096, 77777):
            ar = predict("vllm::all_reduce", fc, elements)
            ag = predict("vllm::all_gather", gather, elements)
            self.assertEqual(ar["geometry"]["protocol"], "fc_ll")
            self.assertEqual(ag["geometry"]["payload_bytes"], 4 * ar["geometry"]["payload_bytes"])
            self.assertEqual(ar["device_body_us"], ag["device_body_us"])
        ring_prediction = predict("vllm::all_reduce", ring, 37)
        self.assertEqual(ring_prediction["geometry"]["protocol"], "ring_ll")
        self.assertGreater(ring_prediction["device_body_us"], predict("vllm::all_reduce", fc, 37)["device_body_us"])
        self.assertEqual(predict("vllm::all_reduce", "", 37)["geometry"]["protocol"], "auto")

    def test_default_mccl_dispatch_uses_independent_probe_symbols(self) -> None:
        # Unseen lengths between the independent probe points.
        for size in (7168, 28416, 75520):
            self.assertEqual(calibrated_mccl_protocol(self.profile, "all_reduce", 4, size, "bf16"), "fc_ll")
            self.assertEqual(calibrated_mccl_protocol(self.profile, "all_reduce", 4, size + 2, "bf16"), "auto")
            self.assertEqual(calibrated_mccl_protocol(self.profile, "all_gather", 4, size + 16, "bf16"), "fc_ll")
        self.assertEqual(calibrated_mccl_protocol(self.profile, "all_reduce", 4, 114688, "bf16"), "auto")
        self.assertEqual(calibrated_mccl_protocol(self.profile, "all_reduce", 8, 7168, "bf16"), "auto")
        self.assertEqual(calibrated_mccl_protocol(self.profile, "all_reduce", 4, 7168, "bf16", link="roce"), "auto")
        self.assertEqual(calibrated_mccl_protocol(self.profile, "all_reduce", 4, 7168, "bf16", physical_topology="ring"), "auto")
        self.assertEqual(calibrated_mccl_protocol(self.profile, "all_reduce", 4, 7168, "bf16", mccl_package_version="3.8"), "auto")
        self.assertEqual(calibrated_mccl_protocol(self.profile, "all_reduce", 4, 7168, "bf16", reduction="max"), "auto")

    def test_collective_inherits_the_planned_activation_dtype(self) -> None:
        transfer = SimpleNamespace(operation="all_reduce", participants=range(4), bytes=7168,
                                   algorithm="ring", backend="analytical_roofline_v1", link="metaxlink")
        node = SimpleNamespace(transfer=transfer, dtype=None)
        def description(predictor):
            return predictor.score_communication(node, execution_scope="device_kernel")[-1]
        self.assertIn("protocol=auto", description(self.bridge_comp))
        planned = Uni3SimC550Predictor(model_compute_dtype="bf16")
        self.assertIn("protocol=fc_ll", description(planned))
        node.dtype = "fp16"
        self.assertIn("protocol=auto", description(planned))

    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = HardwareProfile.load_json(str(PROFILE_PATH))
        cls.qwen = QwenInferenceModel(str(PROFILE_PATH))
        cls.bridge_comp = Uni3SimC550Predictor(execution_flavor="compiled_cudagraph")

    def test_1_mccl_dual_scope_ll_simple_protocols_and_edge_cases(self) -> None:
        # 1) standalone_event 口径保持 256 KiB (~1.18%) 与 16 MiB (~0.09%) 独立控制组零漂移
        st_ar2 = StageNode("c_ar2", "ar_tp2", StageKind.COLLECTIVE_COMM, (), comm_primitive="allreduce", comm_world_size=2)
        ev_256k = estimate_comm_stage_us(st_ar2, 262144.0, self.profile)
        ev_16m = estimate_comm_stage_us(st_ar2, 16777216.0, self.profile)
        self.assertAlmostEqual(ev_256k, 33.394, delta=0.05)
        self.assertAlmostEqual(ev_16m, 398.225, delta=0.05)

        # 2) device_kernel 口径：LL 内联小包 AllReduce (10/20/40 KiB) 精准吻合 5.70 / 6.01 / 6.79 us
        dev_10k = estimate_comm_device_kernel_us(st_ar2, 10240.0, self.profile)
        dev_20k = estimate_comm_device_kernel_us(st_ar2, 20480.0, self.profile)
        dev_40k = estimate_comm_device_kernel_us(st_ar2, 40960.0, self.profile)
        self.assertAlmostEqual(dev_10k, 5.70, delta=0.25)
        self.assertAlmostEqual(dev_20k, 6.01, delta=0.30)
        self.assertAlmostEqual(dev_40k, 6.79, delta=0.35)
        self.assertLess(dev_10k, dev_20k)
        self.assertLess(dev_20k, dev_40k)

        # 3) 64 KiB ~ 256 KiB 连续单调过渡至 Simple 设备核曲线，且大包 20~80 MiB 吻合实测
        prev_u = 0.0
        for sz in (0.0, 10240.0, 65536.0, 98304.0, 131072.0, 196608.0, 262144.0, 20971520.0, 41943040.0, 83886080.0):
            u_dev = estimate_comm_device_kernel_us(st_ar2, sz, self.profile)
            u_ev = estimate_comm_stage_us(st_ar2, sz, self.profile)
            u_lb = estimate_comm_ideal_lb_us(st_ar2, sz, self.profile)
            self.assertGreaterEqual(u_dev, prev_u - 1e-9)
            self.assertLessEqual(u_lb, u_dev + 1e-9)
            if sz > 0.0:
                self.assertLess(u_dev, u_ev)
            prev_u = u_dev
        self.assertAlmostEqual(estimate_comm_device_kernel_us(st_ar2, 20971520.0, self.profile), 478.85, delta=8.0)
        self.assertAlmostEqual(estimate_comm_device_kernel_us(st_ar2, 83886080.0, self.profile), 1800.0, delta=20.0)

        # 4) Simple 协议 AllGather (152/304/608 KiB 单卡输入 => 304/608/1216 KiB 聚合载荷)
        st_ag2 = StageNode("c_ag2", "ag_tp2", StageKind.COLLECTIVE_COMM, (), comm_primitive="allgather", comm_world_size=2)
        self.assertAlmostEqual(estimate_comm_device_kernel_us(st_ag2, 303872.0, self.profile), 17.66, delta=1.5)
        self.assertAlmostEqual(estimate_comm_device_kernel_us(st_ag2, 607744.0, self.profile), 21.50, delta=2.0)
        self.assertAlmostEqual(estimate_comm_device_kernel_us(st_ag2, 1215488.0, self.profile), 29.82, delta=2.5)

        # 5) w=4 环跳数 (w-1=3) 缩放与非法参数异常拦截
        st_ar4 = StageNode("c_ar4", "ar_tp4", StageKind.COLLECTIVE_COMM, (), comm_primitive="allreduce", comm_world_size=4)
        self.assertGreater(estimate_comm_device_kernel_us(st_ar4, 10240.0, self.profile, protocol="ll"), dev_10k * 2.5)
        with self.assertRaises(ValueError):
            estimate_comm_stage_us(st_ar2, 10240.0, self.profile, execution_scope="invalid_scope")
        with self.assertRaises(ValueError):
            estimate_comm_stage_us(st_ar2, 10240.0, self.profile, protocol="invalid_proto")

        # 6) QwenInferenceModel.predict 双口径映射 (device_body_us vs predicted_us) 与 _LL_ 符号识别
        p_ll = self.qwen.predict(
            {"op": "vllm::all_reduce", "input_dims": [[1, 5120]], "input_types": ["c10::BFloat16"], "input_strides": [[5120, 1]]},
            activities=[{"kind": "kernel", "name": "mcclKernel_AllReduce_FC2_LL_Sum_bf16", "grid": [16, 1, 1], "block": [256, 1, 1]}],
        )
        self.assertEqual(p_ll["status"], "modeled")
        self.assertAlmostEqual(p_ll["device_body_us"], 5.73, delta=0.25)
        self.assertAlmostEqual(p_ll["predicted_us"], 21.37, delta=0.25)

        p_ag = self.qwen.predict(
            {"op": "c10d::allgather_", "device_collective": {"Group size": 2, "In msg nelems": 75968, "Out msg nelems": 151936, "dtype": "bf16"}},
            activities=[{"kind": "kernel", "name": "mcclkernel_AllGather_FC2_int8_t", "grid": [16, 1, 1], "block": [512, 1, 1]}],
        )
        self.assertAlmostEqual(p_ag["device_body_us"], 17.41, delta=1.5)
        self.assertGreater(p_ag["predicted_us"], p_ag["device_body_us"] + 9.5)

        # 7) Uni3SimC550Predictor.predict_plan 对 rank=None 与 rank=0 的 COMMUNICATION 节点均按 device_kernel 计费
        class _Xfer:
            operation = "all_reduce"
            bytes = 10240
            participants = (0, 1)
            bytes_semantics = "per_rank_input"
            algorithm = "fc2"

        class _KS:
            kind = "COMMUNICATION"
            variant = None
            dtype = None
            shape = {}
            launch = None
            transfer = _Xfer()
            attributes = {}

        class _Call:
            def __init__(self, cid, rnk):
                self.call_id = cid
                self.rank = rnk
                self.kernel_spec = _KS()

        class _Plan:
            calls = (_Call("s0:ar_none", None), _Call("s0:rank-0:ar", 0))
            block_repeats = ()

        pred_out = self.bridge_comp.predict_plan(_Plan(), prediction_constructor=lambda s, g, l: (s, g, l))
        self.assertAlmostEqual(pred_out["s0:ar_none"][0] * 1e6, 5.73, delta=0.25)
        self.assertAlmostEqual(pred_out["s0:rank-0:ar"][0] * 1e6, 5.73, delta=0.25)

    def test_2_tp_vocab_sharded_fused_embedding_and_generic_weight_table_guard(self) -> None:
        emb_op = "triton_poi_fused_add_all_reduce_bitwise_and_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_0"
        expected = [(1, 3.30, 0.6), (4, 3.30, 0.6), (128, 4.10, 1.0), (2048, 20.74, 3.0), (4096, 38.27, 4.5), (8192, 73.86, 7.0)]
        for tok, meas, tol in expected:
            blks = max(1, (tok * 5120 + 4095) // 4096)
            res = self.qwen.predict(
                {
                    "op": emb_op,
                    "input_dims": [[tok], [75968, 5120], [tok, 5120], []],
                    "input_types": ["int", "c10::BFloat16", "c10::BFloat16", "Scalar"],
                    "input_strides": [[1], [5120, 1], [5120, 1], []],
                    "concrete_inputs": ["", "", "", str(tok * 5120)],
                },
                activities=[{"kind": "kernel", "name": emb_op, "grid": [blks, 1, 1], "block": [512, 1, 1]}],
            )
            self.assertEqual(res["status"], "modeled")
            self.assertAlmostEqual(res["device_body_us"], meas, delta=tol, msg=f"T={tok}")

        # 缺失张量签名时从 vllm_q_lens + model_hidden_size 稳健推断
        res_fallback = self.qwen.predict(
            {"op": emb_op, "vllm_q_lens": [2], "model_hidden_size": 5120},
            activities=[{"kind": "kernel", "name": emb_op, "grid": [3, 1, 1], "block": [512, 1, 1]}],
        )
        self.assertAlmostEqual(res_fallback["device_body_us"], 3.35, delta=0.7)

        # 通用 triton_poi_generic 权重表防护：未知融合名携带 [75968, 5120] 静态表与 [2, 5120] 激活时绝不误取 3.89 亿点
        unk_op = "triton_poi_fused_custom_lookup_masked_select_99"
        res_guard = self.qwen.predict(
            {
                "op": unk_op,
                "input_dims": [[2], [75968, 5120], [2, 5120]],
                "input_types": ["int", "c10::BFloat16", "c10::BFloat16"],
                "input_strides": [[1], [5120, 1], [5120, 1]],
            },
            activities=[{"kind": "kernel", "name": unk_op, "grid": [3, 1, 1], "block": [512, 1, 1]}],
        )
        self.assertLess(res_guard["device_body_us"], 15.0)

    def test_3_decode_splitkv_empty_split_fix_and_short_long_bottleneck_ordering(self) -> None:
        acts_32b = [
            {
                "kind": "kernel",
                "name": "void flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 16, 16, 1, true, true, mctlass::bfloat16_t>>()",
                "grid": [1, 4, 114],
                "block": [64, 1, 1],
            },
            {
                "kind": "kernel",
                "name": "void flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 16, 16, 1>, 8, 7, true, false>()",
                "grid": [4, 1, 1],
                "block": [256, 1, 1],
            },
        ]

        def _eval_32b(kv_len: int) -> tuple:
            r = self.qwen.predict(
                {
                    "op": "vllm::unified_attention_with_output",
                    "model_hidden_size": 5120,
                    "model_head_dim": 128,
                    "model_num_q_heads": 32,
                    "model_num_kv_heads": 4,
                    "vllm_q_lens": [1],
                    "vllm_kv_lens": [kv_len],
                },
                activities=acts_32b,
            )
            return tuple(r["sub_kernel_body_us"])

        # S=128 短上下文：main (~6.4-7.5 us) 必须显著快于 combine (~18.4-19.5 us)，绝不虚高至 28.57 us
        m_128, c_128 = _eval_32b(132)
        self.assertAlmostEqual(m_128, 7.10, delta=1.5)
        self.assertAlmostEqual(c_128, 18.45, delta=1.5)
        self.assertLess(m_128, c_128 - 8.0)

        # S=6144 中长上下文：main 接近但仍小于 combine
        m_6k, c_6k = _eval_32b(6148)
        self.assertLess(m_6k, c_6k)
        self.assertAlmostEqual(m_6k, 17.54, delta=2.0)

        # S=8192 / 10240 / 12288 长上下文：main 随页数线性增长并严格超过 combine
        m_8k, c_8k = _eval_32b(8196)
        m_10k, _ = _eval_32b(10244)
        m_12k, c_12k = _eval_32b(12292)
        self.assertGreater(m_8k, c_8k)
        self.assertGreater(m_10k, m_8k + 3.0)
        self.assertGreater(m_12k, m_10k + 2.0)
        self.assertAlmostEqual(m_12k, 28.93, delta=2.5)
        self.assertAlmostEqual(c_12k, 18.56, delta=1.5)

    def test_4_reshape_and_cache_flash_hkv4_vs_hkv8_strided_slice_physics(self) -> None:
        def _eval_kv(tok: int, h_kv: int, st0: int) -> float:
            r = self.qwen.predict(
                {
                    "op": "_C_cache_ops::reshape_and_cache_flash",
                    "input_dims": [[tok, h_kv, 128], [tok, h_kv, 128], [10037, 16, h_kv, 128], [10037, 16, h_kv, 128], [tok]],
                    "input_types": ["c10::BFloat16"] * 4 + ["long int"],
                    "input_strides": [[st0, 128, 1], [st0, 128, 1], [16 * h_kv * 128, h_kv * 128, 128, 1], [16 * h_kv * 128, h_kv * 128, 128, 1], [1]],
                },
                activities=[
                    {
                        "kind": "kernel",
                        "name": "void vllm::reshape_and_cache_flash_kernel<__maca_bfloat16, __maca_bfloat16, (vllm::Fp8KVCacheDataType)0>()",
                        "grid": [tok, 1, 1],
                        "block": [512, 1, 1],
                    }
                ],
            )
            return float(r["device_body_us"])

        # 32B TP2 (h_kv=4, stride0=5120, iters_per_thread=1)
        self.assertAlmostEqual(_eval_kv(1, 4, 5120), 3.61, delta=0.5)
        self.assertAlmostEqual(_eval_kv(128, 4, 5120), 8.70, delta=1.5)
        self.assertAlmostEqual(_eval_kv(2048, 4, 5120), 20.74, delta=3.5)
        self.assertAlmostEqual(_eval_kv(4096, 4, 5120), 39.94, delta=5.5)
        self.assertAlmostEqual(_eval_kv(8192, 4, 5120), 67.58, delta=6.0)

        # 8B (h_kv=8, stride0=6144, iters_per_thread=2)
        self.assertAlmostEqual(_eval_kv(1, 8, 6144), 3.75, delta=0.5)
        self.assertAlmostEqual(_eval_kv(4096, 8, 6144), 45.57, delta=5.5)
        self.assertAlmostEqual(_eval_kv(8192, 8, 6144), 83.46, delta=9.5)

    def test_5_tp2_adapter_backbone_and_redlines(self) -> None:
        # 1) vllm_engine_adapter 提取 TP2 词表切分主干并关联图内 MCCL AllReduce
        emb_op = "triton_poi_fused_add_all_reduce_bitwise_and_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_0"
        step0 = [
            (
                {"op": emb_op, "input_dims": [[128], [75968, 5120], [128, 5120]], "input_types": ["int", "c10::BFloat16", "c10::BFloat16"], "input_strides": [[1], [5120, 1], [5120, 1]], "concrete_inputs": ["", "", ""]},
                [{"kind": "kernel", "name": emb_op, "grid": [160, 1, 1], "block": [512, 1, 1]}],
            ),
            (
                {"op": "vllm::all_reduce", "input_dims": [[128, 5120]], "input_types": ["c10::BFloat16"], "input_strides": [[5120, 1]], "concrete_inputs": [""]},
                [{"kind": "kernel", "name": "mcclKernel_AllReduce_FC2_Sum_mccl_bfloat16", "grid": [32, 1, 1], "block": [512, 1, 1]}],
            ),
            (
                {"op": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_2", "input_dims": [[128, 5120], [128, 5120], [5120]], "input_types": ["c10::BFloat16"] * 3, "input_strides": [[5120, 1], [5120, 1], [1]], "concrete_inputs": ["", "", ""]},
                [{"kind": "kernel", "name": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_2", "grid": [128, 1, 1], "block": [512, 1, 1]}],
            ),
        ]
        bb = _extract_backbone_from_prefill(step0)
        self.assertEqual(len(bb), 3)
        graph_acts = [
            {"kind": "kernel", "name": emb_op, "grid": [2, 1, 1], "block": [512, 1, 1]},
            {"kind": "kernel", "name": "mcclKernel_AllReduce_FC2_LL_Sum_bf16", "grid": [16, 1, 1], "block": [256, 1, 1]},
            {"kind": "kernel", "name": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_2", "grid": [1, 1, 1], "block": [512, 1, 1]},
        ]
        corr = correlate_vllm_graph_replay(bb, graph_acts, prefill_tokens=128, scheduled_q_lens=[1], scheduled_kv_lens=[129])
        self.assertEqual(len(corr), 3)
        p_ar_corr = self.qwen.predict(corr[1][0], activities=corr[1][1])
        self.assertAlmostEqual(p_ar_corr["device_body_us"], 5.73, delta=0.25)

        # 2) 红线校验：c550_measured_profile.json SHA-256 不变 + core/*.py 零模型名硬编码 + 新报告零禁用词
        h = hashlib.sha256(PROFILE_PATH.read_bytes()).hexdigest()
        self.assertEqual(h, EXPECTED_PROFILE_SHA256)

        model_pat = re.compile(r"\b(?:qwen|qwen3|4b|8b|32b)\b", re.IGNORECASE)
        for py_path in sorted((REPO_ROOT / "perf_modeler/core").glob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            docs = _strip_docstrings(tree)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in docs:
                    self.assertIsNone(model_pat.search(node.value), f"Model name hardcoded in {py_path}: {node.value!r}")

        forbidden = (
            "\u5c31\u50cf",
            "\u597d\u6bd4",
            "\u72b9\u5982",
            "\u4eff\u4f5b",
            "\u5982\u540c",
            "\u5b9b\u5982",
            "\u5929\u82b1\u677f",
            "\u6728\u6876",
            "\u5c3a\u5b50",
            "\u7167\u5996\u955c",
            "\u4e07\u91d1\u6cb9",
            "\u94f6\u5f39",
            "\u6253\u6bd4\u65b9",
        )
        for check_path in (
            REPO_ROOT / "scripts/rescore_qwen3_32b_tp2_vllm.py",
            REPO_ROOT / "scripts/run_uni3sim_qwen3_32b_tp2_c550.py",
            REPO_ROOT / "README.md",
            REPO_ROOT / "docs/03_C550性能建模与寻优平台架构与推导规范.md",
            REPO_ROOT / "build/qwen3_32b_tp2_vllm_rescored.md",
            REPO_ROOT / "build/uni3sim_qwen3_32b_tp2_c550_comparison.md",
        ):
            if check_path.is_file():
                txt = check_path.read_text(encoding="utf-8")
                for w in forbidden:
                    self.assertNotIn(w, txt, f"Forbidden word {w!r} found in {check_path}")

    def test_6_adversarial_edge_cases_invariance_monotonicity_and_unused_imports(self) -> None:
        import copy
        from math import ceil
        from perf_modeler.core import (
            check_constraints_and_occupancy,
            evaluate_strategy_cost,
            generate_candidate_strategies,
        )
        from perf_modeler.schemas.kernel_schema import TensorContract
        from perf_modeler.validation.qwen_inference_model import _flash_attention, _inductor_triton

        # 1) 多卡 (w=2, 4, 8, 16) 集合通信双口径严格单调且 device_kernel < standalone_event
        sizes = (0, 2, 1024, 10240, 20480, 40960, 65536, 98304, 131072, 163840, 262144, 1048576, 16777216)
        for prim in ("allreduce", "allgather", "reduce_scatter"):
            for w in (2, 4, 8, 16):
                st = StageNode(f"{prim}_{w}", prim, StageKind.COLLECTIVE_COMM, (), comm_primitive=prim, comm_world_size=w)
                prev_ev, prev_dev = -1.0, -1.0
                for b in sizes:
                    ev = estimate_comm_stage_us(st, b, self.profile, execution_scope="standalone_event", protocol="auto")
                    dev = estimate_comm_device_kernel_us(st, b, self.profile, protocol="auto")
                    lb = estimate_comm_ideal_lb_us(st, b, self.profile)
                    self.assertGreaterEqual(ev, prev_ev - 1e-9)
                    self.assertGreaterEqual(dev, prev_dev - 1e-9)
                    if b > 0:
                        self.assertLessEqual(lb, dev + 1e-9)
                        self.assertLess(dev, ev)
                    prev_ev, prev_dev = ev, dev

        # 2) core/cost_estimator 对 4D O_accum 维度置换保持严格预测不变性
        sig_sp = {
            "op": "vllm::unified_attention_with_output",
            "input_dims": [[1, 32, 128], [6610, 16, 4, 128], [6610, 16, 4, 128], [1, 32, 128]],
            "input_types": ["c10::BFloat16"] * 4,
            "vllm_q_lens": [1],
            "vllm_kv_lens": [128],
        }
        act_sp = [
            {"kind": "kernel", "name": "void flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 16, 16, 1, true, true, mctlass::bfloat16_t>>()", "grid": [1, 4, 114], "block": [64, 1, 1]},
            {"kind": "kernel", "name": "void flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 16, 16, 1>, 8, 7, true, false>()", "grid": [4, 1, 1], "block": [256, 1, 1]},
        ]
        sp0, _ = _flash_attention(sig_sp, act_sp)[0]
        dag0 = sp0.candidate_dags[0]
        strat0 = generate_candidate_strategies(spec=sp0, max_candidates_per_dag=8)[0]
        _, _, _, occ0 = check_constraints_and_occupancy(sp0, dag0, strat0, self.profile)
        c_orig, _, _ = evaluate_strategy_cost(sp0, dag0, strat0, occ0, self.profile, force_unfused_stages=True)

        sp_perm = copy.deepcopy(sp0)
        for idx_t, t in enumerate(sp_perm.tensors):
            if t.name == "O_accum":
                s0, s1, s2, s3 = t.shape
                st0, st1, st2, st3 = t.physical_strides
                sp_perm.tensors[idx_t] = TensorContract(
                    name=t.name,
                    shape=(s2, s3, s0, s1),
                    dtype=t.dtype,
                    role=t.role,
                    layout=t.layout,
                    storage=t.storage,
                    physical_strides=(st2, st3, st0, st1),
                    alignment_bytes=t.alignment_bytes,
                )
        dag_perm = sp_perm.candidate_dags[0]
        for st_n in dag_perm.stages:
            for idx_a, acc in enumerate(st_n.accesses):
                if acc.tensor_name == "O_accum":
                    ax0, ax1, ax2, ax3 = acc.indexed_axes
                    st_n.accesses[idx_a].indexed_axes = (ax2, ax3, ax0, ax1)
        strat_p = generate_candidate_strategies(spec=sp_perm, max_candidates_per_dag=8)[0]
        _, _, _, occ_p = check_constraints_and_occupancy(sp_perm, dag_perm, strat_p, self.profile)
        c_perm, _, _ = evaluate_strategy_cost(sp_perm, dag_perm, strat_p, occ_p, self.profile, force_unfused_stages=True)
        self.assertAlmostEqual(c_orig, c_perm, places=9)

        # 3) Split-KV 对 kv=16..16384 (GQA=1..16) 与小块查询 q_len=1..16 严格非递减
        for gqa in (1, 2, 4, 8, 16):
            h_kv = 4
            h_q = h_kv * gqa
            prev_s1 = -1.0
            for kv in (16, 64, 128, 256, 512, 1024, 4096, 8192, 16384):
                r_g = self.qwen.predict(
                    {
                        "op": "vllm::unified_attention_with_output",
                        "input_dims": [[1, h_q, 128], [6610, 16, h_kv, 128], [6610, 16, h_kv, 128], [1, h_q, 128]],
                        "input_types": ["c10::BFloat16"] * 4,
                        "vllm_q_lens": [1],
                        "vllm_kv_lens": [kv],
                    },
                    activities=[
                        {"kind": "kernel", "name": act_sp[0]["name"], "grid": [ceil(gqa / 16), h_kv, 114], "block": [64, 1, 1]},
                        {"kind": "kernel", "name": act_sp[1]["name"], "grid": [max(1, h_q // 8), 1, 1], "block": [256, 1, 1]},
                    ],
                )
                s1_u = r_g["sub_kernel_body_us"][0]
                self.assertGreaterEqual(s1_u, prev_s1 - 1e-9)
                prev_s1 = s1_u

        prev_q1, prev_q2 = -1.0, -1.0
        for ql in (1, 2, 4, 8, 16):
            r_q = self.qwen.predict(
                {
                    "op": "vllm::unified_attention_with_output",
                    "input_dims": [[ql, 32, 128], [6610, 16, 4, 128], [6610, 16, 4, 128], [ql, 32, 128]],
                    "input_types": ["c10::BFloat16"] * 4,
                    "vllm_q_lens": [ql],
                    "vllm_kv_lens": [4096],
                },
                activities=[
                    {"kind": "kernel", "name": act_sp[0]["name"], "grid": [ceil(ql * 8 / 16), 4, 114], "block": [64, 1, 1]},
                    {"kind": "kernel", "name": act_sp[1]["name"], "grid": [ql * 4, 1, 1], "block": [256, 1, 1]},
                ],
            )
            s1_q, s2_q = r_q["sub_kernel_body_us"]
            self.assertGreaterEqual(s1_q, prev_q1 - 1e-9)
            self.assertGreaterEqual(s2_q, prev_q2 - 1e-9)
            prev_q1, prev_q2 = s1_q, s2_q

        # 4) TP 融合 Embedding：1D 网格精确对齐、T >= V 不互换维度且单调递增、rotary_embedding 不误判
        emb_op = "triton_poi_fused_add_all_reduce_bitwise_and_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_0"
        sp_e128, _ = _inductor_triton(
            {"op": emb_op, "input_dims": [[128], [75968, 5120], [128, 5120]], "input_types": ["long int", "c10::BFloat16", "c10::BFloat16"], "input_strides": [[1], [5120, 1], [5120, 1]]},
            {"kind": "kernel", "name": emb_op, "grid": [160, 1, 1], "block": [512, 1, 1]},
        )
        strat_e = generate_candidate_strategies(spec=sp_e128, max_candidates_per_dag=8)[0]
        _, _, _, occ_e = check_constraints_and_occupancy(sp_e128, sp_e128.candidate_dags[0], strat_e, self.profile)
        self.assertEqual(occ_e.grid_blocks, 160)

        prev_emb = -1.0
        for t_big in (32768, 65536, 75968, 81920):
            sig_b = {"op": emb_op, "input_dims": [[t_big], [75968, 5120], [t_big, 5120]], "input_types": ["long int", "c10::BFloat16", "c10::BFloat16"], "input_strides": [[1], [5120, 1], [5120, 1]]}
            act_b = [{"kind": "kernel", "name": emb_op, "grid": [ceil(t_big * 5120 / 4096), 1, 1], "block": [512, 1, 1]}]
            _, meta_b = _inductor_triton(sig_b, act_b[0])
            self.assertEqual(meta_b["tokens"], t_big)
            self.assertEqual(meta_b["vocab_rows"], 75968)
            u_b = self.qwen.predict(sig_b, activities=act_b)["predicted_us"]
            self.assertGreater(u_b, prev_emb)
            prev_emb = u_b

        sp_rot, _ = _inductor_triton(
            {"op": "triton_poi_fused_cos_rotary_embedding_sin_0", "input_dims": [[4096, 32, 128], [40960, 128], [4096, 32, 128]], "input_types": ["c10::BFloat16"] * 3, "input_strides": [[4096, 128, 1], [128, 1], [4096, 128, 1]]},
            {"kind": "kernel", "name": "triton_poi_fused_cos_rotary_embedding_sin_0", "grid": [2048, 1, 1], "block": [256, 1, 1]},
        )
        self.assertNotEqual(sp_rot.candidate_dags[0].stages[0].stage_id, "inductor_embedding")

        # 5) reshape_and_cache_flash 5-张量与 2-张量最小签名严格一致，且 FP8 缓存在大 T 下快于 BF16
        act_kv = [{"kind": "kernel", "name": "void vllm::reshape_and_cache_flash_kernel<__maca_bfloat16>()", "grid": [8192, 1, 1], "block": [512, 1, 1]}]
        u_kv_full = self.qwen.predict(
            {"op": "_C_cache_ops::reshape_and_cache_flash", "input_dims": [[8192, 4, 128], [8192, 4, 128], [6610, 16, 4, 128], [6610, 16, 4, 128], [8192]], "input_types": ["c10::BFloat16"] * 4 + ["long int"], "input_strides": [[5120, 128, 1], [5120, 128, 1], [8192, 512, 128, 1], [8192, 512, 128, 1], [1]]},
            activities=act_kv,
        )["device_body_us"]
        u_kv_min = self.qwen.predict(
            {"op": "_C_cache_ops::reshape_and_cache_flash", "input_dims": [[8192, 4, 128], [8192, 4, 128]], "input_types": ["c10::BFloat16", "c10::BFloat16"], "input_strides": [[5120, 128, 1], [5120, 128, 1]]},
            activities=act_kv,
        )["device_body_us"]
        self.assertAlmostEqual(u_kv_full, u_kv_min, places=9)

        u_kv_fp8 = self.qwen.predict(
            {"op": "_C_cache_ops::reshape_and_cache_flash", "input_dims": [[8192, 4, 128], [8192, 4, 128], [6610, 16, 4, 128], [6610, 16, 4, 128], [8192]], "input_types": ["c10::BFloat16", "c10::BFloat16", "c10::Float8_e4m3fn", "c10::Float8_e4m3fn", "long int"], "input_strides": [[5120, 128, 1], [5120, 128, 1], [8192, 512, 128, 1], [8192, 512, 128, 1], [1]]},
            activities=[{"kind": "kernel", "name": "void vllm::reshape_and_cache_flash_kernel<uint8_t>()", "grid": [8192, 1, 1], "block": [512, 1, 1]}],
        )["device_body_us"]
        self.assertLess(u_kv_fp8, u_kv_full)

        # 6) AllGather 缺失张量签名时即便携带 model_hidden_size=5120 仍正确回退至每卡词表分片宽度
        p_ag_fb = self.qwen.predict(
            {"op": "vllm::all_gather", "model_hidden_size": 5120, "tp_size": 2, "physical_tokens": 1},
            activities=[{"kind": "kernel", "name": "mcclkernel_AllGather_FC2_RING_SIMPLE_Sum_bf16", "grid": [4, 1, 1], "block": [512, 1, 1]}],
        )
        self.assertAlmostEqual(p_ag_fb["device_body_us"], 17.41, delta=0.5)

        # 7) 新增与修改的脚本/模块零冗余未使用顶层导入
        for py_check in (
            REPO_ROOT / "scripts/rescore_qwen3_32b_tp2_vllm.py",
            REPO_ROOT / "scripts/run_uni3sim_qwen3_32b_tp2_c550.py",
            REPO_ROOT / "perf_modeler/core/comm_overlap_model.py",
            REPO_ROOT / "perf_modeler/validation/uni3sim_bridge.py",
        ):
            src_c = py_check.read_text(encoding="utf-8")
            tr_c = ast.parse(src_c, filename=str(py_check))
            used_names = {
                n.id for n in ast.walk(tr_c) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            for stmt in tr_c.body:
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        bound = (alias.asname or alias.name.split(".")[0])
                        self.assertIn(bound, used_names, f"Unused import {bound!r} in {py_check}")
                elif isinstance(stmt, ast.ImportFrom) and stmt.module != "__future__":
                    for alias in stmt.names:
                        if alias.name != "*":
                            bound = alias.asname or alias.name
                            self.assertIn(bound, used_names, f"Unused import {bound!r} in {py_check}")


if __name__ == "__main__":
    unittest.main()
