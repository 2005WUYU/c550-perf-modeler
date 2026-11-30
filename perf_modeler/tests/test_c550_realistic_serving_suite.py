"""面向 C550 多场景高真实度在线推理套件、多模型/多并行度/MoE 桥接器与实卡评测对标工具的专项单元测试。

同时兼容：
1. 系统原生无第三方依赖 `/usr/bin/python3`（验证单卡 TP=1 Embedding+RMSNorm 融合、Llama-3.1 无 QK-Norm RoPE、
   TP=2/TP=4 集合通信与图填充、Qwen3-30B-A3B MoE 稀疏分组矩阵乘白盒单调性、确定性共享前缀 Token ID 块哈希、
   实卡对标汇总器、冻结产物完整性及全局红线审计）；
2. `uni3sim/.venv/bin/python`（额外激活 `DeterministicVLLMV1Backend` Prefix Cache 物理块复用计数与 LRU 淘汰、
   `ClosedLoopClients` 因果推进、`num_kv_blocks=1800` 抢占重算及 5 套模型拓扑端到端联合仿真核验）。
"""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch
from typing import Any, Dict, List, Mapping, Optional, Tuple

from perf_modeler.validation.qwen_inference_model import QwenInferenceModel
from perf_modeler.validation.uni3sim_bridge import (
    DEFAULT_PROFILE_PATH,
    DEFAULT_UNI3SIM_ROOT,
    EXPECTED_C550_PROFILE_SHA256,
    DeterministicVLLMV1Backend,
    Uni3SimC550Predictor,
    build_predictor_for_bundle,
    build_uni3sim_c550_model_bundle,
    classify_uni3sim_call_family,
    compute_file_sha256,
    ensure_uni3sim_importable,
    patch_uni3sim_c550_tp_scope,
    patch_uni3sim_kernel_predictor,
    resolve_c550_kv_capacity,
)
from scripts.c550_real_serving_bench import (
    _engine_key_for_workload,
    build_deterministic_prompt_token_ids,
    build_group_subprocess_cmd,
    execute_workload_on_engine,
    parse_profile_step_window,
    summarize_measured_run,
)
from scripts.compare_c550_serving_scenarios import (
    compare_simulation_vs_real,
    render_comparison_markdown,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
UNI3SIM_AVAILABLE = ensure_uni3sim_importable(DEFAULT_UNI3SIM_ROOT)

# 使用整数码位序列解码禁用词列表，确保测试源码文件自身不包含任何禁用字面量
_FORBIDDEN_CODEPOINTS: Tuple[Tuple[int, ...], ...] = (
    (23601, 20687),
    (22909, 27604),
    (23451, 22914),
    (29369, 22914),
    (26408, 26742),
    (25171, 27604, 26041),
    (25171, 20010, 27604, 26041),
    (22914, 21516),
    (20223, 20315),
    (22909, 20284),
    (22825, 33457, 26495),
    (23610, 23376),
    (29031, 22934, 38236),
    (22823, 33041),
    (25163, 33050),
    (19975, 37329, 27833),
    (38134, 24377),
)


def _decoded_forbidden_words() -> List[str]:
    return ["".join(chr(cp) for cp in seq) for seq in _FORBIDDEN_CODEPOINTS]


@dataclass(frozen=True)
class _MockTiling:
    tile_shape: Dict[str, int] = field(default_factory=dict)
    pipeline_depth: Optional[int] = None
    split_k: Optional[int] = None
    num_kv_splits: Optional[int] = None


@dataclass(frozen=True)
class _MockLaunch:
    algorithm: str = ""
    grid: Optional[Tuple[int, ...]] = None
    block: Optional[Tuple[int, ...]] = None
    tiling: Optional[_MockTiling] = None


@dataclass(frozen=True)
class _MockTransfer:
    algorithm: str = "fc2"
    bytes: int = 10240
    direction: str = "collective"
    link: str = "metaxlink"
    participants: Tuple[int, ...] = (0, 1)
    operation: Optional[str] = "all_reduce"
    bytes_semantics: Optional[str] = "per_rank_input"


@dataclass(frozen=True)
class _MockKernelSpec:
    kind: str
    variant: Optional[str] = None
    dtype: Optional[str] = "bf16"
    shape: Dict[str, int] = field(default_factory=dict)
    launch: Optional[_MockLaunch] = None
    transfer: Optional[_MockTransfer] = None
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _MockKernelCall:
    call_id: str
    rank: Optional[int]
    kernel_spec: _MockKernelSpec


@dataclass(frozen=True)
class _MockPlan:
    calls: Tuple[_MockKernelCall, ...]
    block_repeats: Tuple[Any, ...] = ()

    def topological_order(self) -> Tuple[_MockKernelCall, ...]:
        return self.calls


class TestMultiModelAndMoEBridgeCore(unittest.TestCase):
    """零外部依赖下验证 TP=1 (Qwen3-8B / Llama-3.1-8B)、TP=2/TP=4 (Qwen3-32B) 与 MoE 白盒桥接契约。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.shared_qwen = QwenInferenceModel(str(DEFAULT_PROFILE_PATH))
        cls.pred_qwen8b_tp1 = Uni3SimC550Predictor(
            qwen_model=cls.shared_qwen,
            execution_flavor="compiled_cudagraph",
            model_hidden_size=4096,
            model_intermediate_size=12288,
            model_num_q_heads_per_rank=32,
            model_num_kv_heads_per_rank=8,
            model_head_dim=128,
            model_vocab_size=151936,
            model_vocab_shard_size=151936,
            tp_size=1,
            has_qk_norm=True,
        )
        cls.pred_llama8b_tp1 = Uni3SimC550Predictor(
            qwen_model=cls.shared_qwen,
            execution_flavor="compiled_cudagraph",
            model_hidden_size=4096,
            model_intermediate_size=14336,
            model_num_q_heads_per_rank=32,
            model_num_kv_heads_per_rank=8,
            model_head_dim=128,
            model_vocab_size=128256,
            model_vocab_shard_size=128256,
            tp_size=1,
            has_qk_norm=False,
        )
        cls.pred_32b_tp2 = Uni3SimC550Predictor(
            qwen_model=cls.shared_qwen,
            execution_flavor="compiled_cudagraph",
            model_hidden_size=5120,
            model_intermediate_size=12800,
            model_num_q_heads_per_rank=32,
            model_num_kv_heads_per_rank=4,
            model_head_dim=128,
            model_vocab_size=151936,
            model_vocab_shard_size=75968,
            tp_size=2,
            has_qk_norm=True,
        )
        cls.pred_32b_tp4 = Uni3SimC550Predictor(
            qwen_model=cls.shared_qwen,
            execution_flavor="compiled_cudagraph",
            model_hidden_size=5120,
            model_intermediate_size=6400,
            model_num_q_heads_per_rank=16,
            model_num_kv_heads_per_rank=2,
            model_head_dim=128,
            model_vocab_size=151936,
            model_vocab_shard_size=37984,
            tp_size=4,
            has_qk_norm=True,
            simulate_cudagraph_padding_when_unannotated=True,
        )
        cls.pred_moe_tp2_ep2 = Uni3SimC550Predictor(
            qwen_model=cls.shared_qwen,
            execution_flavor="compiled_cudagraph",
            model_hidden_size=2048,
            model_intermediate_size=768,
            model_num_q_heads_per_rank=16,
            model_num_kv_heads_per_rank=2,
            model_head_dim=128,
            model_vocab_size=151936,
            model_vocab_shard_size=75968,
            tp_size=2,
            ep_size=2,
            has_qk_norm=True,
        )

    def test_tp1_embedding_rmsnorm_fusion_and_qk_norm_order_invariance(self) -> None:
        def _mk_tp1_plan(q_before_k: bool) -> _MockPlan:
            norm_a = ("q-norm", 32) if q_before_k else ("k-norm", 8)
            norm_b = ("k-norm", 8) if q_before_k else ("q-norm", 32)
            calls = (
                _MockKernelCall(
                    "s0:rank-0:embedding:widen",
                    0,
                    _MockKernelSpec("VECTOR", "vllm_embedding_id_widen", "int64", {"elements": 16}),
                ),
                _MockKernelCall(
                    "s0:rank-0:embedding:gather",
                    0,
                    _MockKernelSpec("VECTOR", "gather", "bf16", {"rows": 16, "hidden_size": 4096}),
                ),
                _MockKernelCall(
                    "s0:rank-0:layer-0:input-norm",
                    0,
                    _MockKernelSpec("VECTOR", "rmsnorm", "bf16", {"rows": 16, "hidden_size": 4096}),
                ),
                _MockKernelCall(
                    f"s0:rank-0:layer-0:{norm_a[0]}",
                    0,
                    _MockKernelSpec("VECTOR", "rmsnorm", "bf16", {"rows": 16 * norm_a[1], "hidden_size": 128}),
                ),
                _MockKernelCall(
                    f"s0:rank-0:layer-0:{norm_b[0]}",
                    0,
                    _MockKernelSpec("VECTOR", "rmsnorm", "bf16", {"rows": 16 * norm_b[1], "hidden_size": 128}),
                ),
                _MockKernelCall(
                    "s0:rank-0:layer-0:rotary",
                    0,
                    _MockKernelSpec("VECTOR", "rotary", "bf16", {"seq_len": 16, "head_dim": 128}),
                ),
                _MockKernelCall(
                    "s0:rank-0:layer-0:attention:0",
                    0,
                    _MockKernelSpec(
                        "FLASH_ATTN",
                        "prefill",
                        "bf16",
                        {"batch": 1, "q_len": 16, "kv_len": 16, "head_dim": 128, "num_query_heads": 32, "num_kv_heads": 8},
                        attributes={"q_lens": (16,), "kv_lens": (16,), "causal": True},
                    ),
                ),
            )
            return _MockPlan(calls=calls)

        p_qk = self.pred_qwen8b_tp1.predict_plan(_mk_tp1_plan(True), lambda sec, grp, l_s=0.0: (sec, grp, l_s))
        p_kq = self.pred_qwen8b_tp1.predict_plan(_mk_tp1_plan(False), lambda sec, grp, l_s=0.0: (sec, grp, l_s))

        # Layer 0 input-norm 已吸收进 triton_red_fused_embedding_rms_norm_0，耗时严格为 0
        self.assertEqual(p_qk["s0:rank-0:layer-0:input-norm"][0], 0.0)
        self.assertGreater(p_qk["s0:rank-0:embedding:gather"][0], 0.0)
        self.assertGreater(p_qk["s0:rank-0:embedding:widen"][0], 0.0)
        # Q-Norm 与 K-Norm 无论先后顺序，融合后的 rotary 主节点耗时完全一致
        self.assertAlmostEqual(
            p_qk["s0:rank-0:layer-0:rotary"][0],
            p_kq["s0:rank-0:layer-0:rotary"][0],
            places=9,
        )

    def test_llama31_standalone_and_composite_rope_without_qk_norm(self) -> None:
        # 1) 复合 llama3 rotary 子图 (cos-sin + slice + mul + cat) 在 compiled_cudagraph 下收敛为单次 Triton RoPE
        comp_calls = (
            _MockKernelCall(
                "s0:rank-0:layer-0:rotary:cos-sin",
                0,
                _MockKernelSpec("VECTOR", "gather", "bf16", {"rows": 128, "hidden_size": 128}),
            ),
            _MockKernelCall(
                "s0:rank-0:layer-0:rotary:q-slice",
                0,
                _MockKernelSpec("VECTOR", "slice_copy", "bf16", {"elements": 128 * 4096}),
            ),
            _MockKernelCall(
                "s0:rank-0:layer-0:rotary:mul",
                0,
                _MockKernelSpec("VECTOR", "mul", "bf16", {"elements": 128 * 5120}),
            ),
            _MockKernelCall(
                "s0:rank-0:layer-0:rotary:cat",
                0,
                _MockKernelSpec("VECTOR", "cat", "bf16", {"elements": 128 * 5120}),
            ),
            _MockKernelCall(
                "s0:rank-0:layer-0:attention:kv-update",
                0,
                _MockKernelSpec("KV_CACHE", "paged_kv_cache", "bf16", {"seq_len": 128, "num_kv_heads": 8, "head_dim": 128}),
            ),
        )
        preds = self.pred_llama8b_tp1.predict_plan(_MockPlan(comp_calls), lambda sec, grp, l_s=0.0: sec)
        self.assertEqual(preds["s0:rank-0:layer-0:rotary:cos-sin"], 0.0)
        self.assertEqual(preds["s0:rank-0:layer-0:rotary:q-slice"], 0.0)
        self.assertEqual(preds["s0:rank-0:layer-0:rotary:cat"], 0.0)
        self.assertGreater(preds["s0:rank-0:layer-0:rotary:mul"], 0.0)

        # 2) 单调性：M=2048 独立 RoPE 严格慢于 M=8
        u_small, _, _, path_s, _ = self.pred_llama8b_tp1.score_inductor_standalone_rope(8)
        u_large, _, _, _, _ = self.pred_llama8b_tp1.score_inductor_standalone_rope(2048)
        self.assertIn("no QK-Norm", path_s)
        self.assertGreater(u_large, u_small * 5.0)

    def test_tp2_vs_tp4_scaling_and_synthetic_cudagraph_bucket_padding(self) -> None:
        # 1) M=2048 大矩阵 GateUp GEMM：TP=4 每卡 N=12800 相比 TP=2 每卡 N=25600 显著加速
        ks_gu_tp2 = _MockKernelSpec("GEMM", "gemm", "bf16", {"b": 1, "m": 2048, "n": 25600, "k": 5120})
        ks_gu_tp4 = _MockKernelSpec("GEMM", "gemm", "bf16", {"b": 1, "m": 2048, "n": 12800, "k": 5120})
        (u_gu2, _, _, _, _), _ = self.pred_32b_tp2.score_gemm_or_splitk_pair(ks_gu_tp2)
        (u_gu4, _, _, _, _), _ = self.pred_32b_tp4.score_gemm_or_splitk_pair(ks_gu_tp4)
        self.assertGreater(u_gu2 / u_gu4, 1.65)

        # 2) B=1 小包 AllReduce：TP=4 四卡环延迟高于 TP=2 双卡；AllGather per_rank_input 自动乘 world_size=4
        ks_ar2 = _MockKernelSpec(
            "COMMUNICATION", None, None, transfer=_MockTransfer(operation="all_reduce", bytes=10240, participants=(0, 1))
        )
        ks_ar4 = _MockKernelSpec(
            "COMMUNICATION", None, None, transfer=_MockTransfer(operation="all_reduce", bytes=10240, participants=(0, 1, 2, 3))
        )
        u_ar2, _, _, _, _ = self.pred_32b_tp2.score_communication(ks_ar2, execution_scope="device_kernel")
        u_ar4, _, _, _, _ = self.pred_32b_tp4.score_communication(ks_ar4, execution_scope="device_kernel")
        self.assertGreater(u_ar4, u_ar2)

        ks_ag4 = _MockKernelSpec(
            "COMMUNICATION",
            None,
            None,
            transfer=_MockTransfer(
                operation="all_gather",
                bytes=75968,
                participants=(0, 1, 2, 3),
                bytes_semantics="per_rank_input",
            ),
        )
        _, _, _, _, desc_ag4 = self.pred_32b_tp4.score_communication(ks_ag4, execution_scope="device_kernel")
        self.assertIn(f"eff_B={75968 * 4}", desc_ag4)

        # 3) TP=4 未标注 CUDAGraph 桶时，M=5 与 M=8 Decode 步均自动对齐到 capture_size=8 桶
        def _mk_unannotated_decode(batch_m: int) -> _MockPlan:
            return _MockPlan(
                calls=(
                    _MockKernelCall(
                        "s0:rank-0:layer-0:qkv",
                        0,
                        _MockKernelSpec("GEMM", "gemm", "bf16", {"b": 1, "m": batch_m, "n": 2560, "k": 5120}),
                    ),
                    _MockKernelCall(
                        "s0:rank-0:layer-0:attention:0",
                        0,
                        _MockKernelSpec(
                            "FLASH_ATTN",
                            "decode",
                            "bf16",
                            {"batch": batch_m, "q_len": 1, "kv_len": 2048, "head_dim": 128, "num_query_heads": 16, "num_kv_heads": 2},
                            attributes={"q_lens": (1,) * batch_m, "kv_lens": (2048,) * batch_m, "causal": True},
                        ),
                    ),
                )
            )

        p_m5 = self.pred_32b_tp4.predict_plan(_mk_unannotated_decode(5), lambda s, g, l=0.0: s)
        p_m8 = self.pred_32b_tp4.predict_plan(_mk_unannotated_decode(8), lambda s, g, l=0.0: s)
        self.assertAlmostEqual(p_m5["s0:rank-0:layer-0:qkv"], p_m8["s0:rank-0:layer-0:qkv"], places=9)

    def test_qwen3_30b_a3b_moe_fused_experts_and_aux_vector_physics(self) -> None:
        # 1) 小批 Decode (M=8, topK=8 => M_routed=64)：激活 64 个本卡专家需流式读取 64 份专家权重，严格慢于仅激活 8 个专家
        ks_w1_few = _MockKernelSpec(
            "FUSED_MOE",
            "w1",
            "bf16",
            {"tokens": 8, "hidden_size": 2048, "moe_intermediate_size": 768, "top_k": 8, "num_experts": 64},
            attributes={"local_tokens_per_expert": (8,) * 8 + (0,) * 56},
        )
        ks_w1_many = _MockKernelSpec(
            "FUSED_MOE",
            "w1",
            "bf16",
            {"tokens": 8, "hidden_size": 2048, "moe_intermediate_size": 768, "top_k": 8, "num_experts": 64},
            attributes={"local_tokens_per_expert": (1,) * 64},
        )
        u_few, _, _, _, desc_few = self.pred_moe_tp2_ep2.score_fused_moe(ks_w1_few)
        u_many, _, _, _, desc_many = self.pred_moe_tp2_ep2.score_fused_moe(ks_w1_many)
        self.assertIn("E_act=8/64", desc_few)
        self.assertIn("E_act=64/64", desc_many)
        self.assertGreater(u_many, u_few * 4.0)

        # 2) 大批 Prefill (M=2048) 严格慢于中批 (M=64) 与单 token (M=1)
        ks_m1 = _MockKernelSpec(
            "FUSED_MOE",
            "w2",
            "bf16",
            {"tokens": 1, "hidden_size": 2048, "moe_intermediate_size": 768, "top_k": 8, "num_experts": 64},
            attributes={"local_tokens_per_expert": (1,) * 4 + (0,) * 60},
        )
        ks_m2048 = _MockKernelSpec(
            "FUSED_MOE",
            "w2",
            "bf16",
            {"tokens": 2048, "hidden_size": 2048, "moe_intermediate_size": 768, "top_k": 8, "num_experts": 64},
            attributes={"local_tokens_per_expert": (128,) * 64},
        )
        u_m1, _, _, _, _ = self.pred_moe_tp2_ep2.score_fused_moe(ks_m1)
        u_m2048, _, _, _, _ = self.pred_moe_tp2_ep2.score_fused_moe(ks_m2048)
        self.assertGreater(u_m2048, u_m1 * 3.0)

        # 3) MoE 路由、对齐与归约辅助核分类及耗时合理性（moe_sum 在 M=2048 连续归约 < 200 us）
        fam_w1, _, _ = classify_uni3sim_call_family("s0:rank-0:layer-2:moe:w1", "FUSED_MOE", "w1")
        fam_act, _, _ = classify_uni3sim_call_family("s0:rank-0:layer-2:moe:act", "VECTOR", "moe_act_and_mul")
        fam_w2, _, _ = classify_uni3sim_call_family("s0:rank-0:layer-2:moe:w2", "FUSED_MOE", "w2")
        fam_ar, _, _ = classify_uni3sim_call_family("s0:layer-2:moe:all-reduce", "COMMUNICATION", "")
        self.assertEqual(fam_w1, "08_gate_up_gemm")
        self.assertEqual(fam_act, "09_swiglu")
        self.assertEqual(fam_w2, "10_down_gemm")
        self.assertEqual(fam_ar, "11_tp2_allreduce_mlp")

        ks_sum = _MockKernelSpec(
            "VECTOR",
            "moe_sum",
            "bf16",
            {"tokens": 2048, "top_k": 8, "hidden_size": 2048, "elements": 2048 * 8 * 2048},
        )
        u_sum, _, _, _, _ = self.pred_moe_tp2_ep2.score_vector_unfused(ks_sum, "s0:rank-0:layer-2:moe:sum")
        self.assertGreater(u_sum, 5.0)
        self.assertLess(u_sum, 200.0)

        # 4) EP=2 moe_act_and_mul 严格服从 work_fraction=0.5 路由分摊，不翻倍误计全量专家激活
        ks_act_ep2 = _MockKernelSpec(
            "VECTOR",
            "moe_act_and_mul",
            "bf16",
            {"tokens": 128, "topk": 8, "intermediate": 768},
            attributes={"work_fraction": 0.5},
        )
        ks_act_full = _MockKernelSpec(
            "VECTOR",
            "moe_act_and_mul",
            "bf16",
            {"tokens": 128, "topk": 8, "intermediate": 768},
            attributes={"work_fraction": 1.0},
        )
        u_ep2, _, _, _, desc_ep2 = self.pred_moe_tp2_ep2.score_vector_unfused(ks_act_ep2, "s0:rank-0:layer-2:moe:act")
        u_full, _, _, _, _ = self.pred_moe_tp2_ep2.score_vector_unfused(ks_act_full, "s0:rank-0:layer-2:moe:act")
        self.assertIn("wf=0.5", desc_ep2)
        self.assertLess(u_ep2, u_full)

    def test_heterogeneous_splitkv_subadditivity_monotonicity_and_permutation_invariance(self) -> None:
        def _eval_fa_dec(kvs: Tuple[int, ...], splits: int = 13) -> float:
            b = len(kvs)
            ks_main = _MockKernelSpec(
                "FLASH_ATTN",
                "decode",
                "bf16",
                {"batch": b, "q_len": 1, "kv_len": max(kvs), "head_dim": 128, "num_query_heads": 32, "num_kv_heads": 4},
                launch=_MockLaunch(
                    algorithm="maca_flash_attention",
                    grid=(1, b * 4, splits),
                    block=(64, 1, 1),
                    tiling=_MockTiling(tile_shape={"q": 16, "kv": 16}, num_kv_splits=splits),
                ),
                attributes={"q_lens": (1,) * b, "kv_lens": kvs, "causal": True},
            )
            ks_comb = _MockKernelSpec(
                "VECTOR",
                "flash_attn_splitkv_combine",
                "bf16",
                {"elements": b * 32 * 128},
                launch=_MockLaunch(algorithm="logical_attn_aux:splitkv_combine", grid=(b * 4, 1, 1), block=(256, 1, 1)),
            )
            (s1_u, _, _, _, _), comb_t = self.pred_32b_tp2.score_flash_attn(ks_main, ks_comb)
            return s1_u + (comb_t[0] if comb_t is not None else 0.0)

        u_short = _eval_fa_dec((350,) * 12, 13)
        u_long = _eval_fa_dec((12300,) * 4, 13)
        u_mix_a = _eval_fa_dec((350,) * 12 + (12300,) * 4, 13)
        u_mix_b = _eval_fa_dec((12300,) * 4 + (350,) * 12, 13)

        # 请求槽位重排不变性 + 超集严格单调递增 + 工作守恒次可加性（消除 3x 超可加虚高）
        self.assertAlmostEqual(u_mix_a, u_mix_b, places=6)
        self.assertGreater(u_mix_a, u_long)
        self.assertGreater(u_mix_a, u_short)
        self.assertLessEqual(u_mix_a, u_long + u_short)

    def test_tp4_analytical_gemm_monotonicity_and_splitk_merge_conservation(self) -> None:
        ana_launch = _MockLaunch(
            algorithm="analytical_gemm",
            grid=(1, 40, 1),
            block=(256, 1, 1),
            tiling=_MockTiling(tile_shape={"m": 32, "n": 128, "k": 64}, split_k=1),
        )
        prev_u = 0.0
        for m_val in (1, 2, 8, 16, 64, 256):
            ks_down_tp4 = _MockKernelSpec(
                "GEMM",
                "gemv" if m_val == 1 else "gemm",
                "bf16",
                {"b": 1, "m": m_val, "n": 5120, "k": 6400},
                launch=ana_launch,
            )
            (u_tp4, _, _, path_tp4, _), r_none = self.pred_32b_tp4.score_gemm_or_splitk_pair(ks_down_tp4, None)
            self.assertIsNone(r_none)
            self.assertGreater(u_tp4, prev_u)
            if m_val in (2, 8, 16):
                self.assertIn("Split-K GEMM + merge", path_tp4)
            prev_u = u_tp4

        # M=2 下 TP=4 单卡 Down [2, 6400]x[6400, 5120] 必须严格快于 TP=2 单卡 Down [2, 12800]x[12800, 5120]
        ks_down_m2_tp4 = _MockKernelSpec("GEMM", "gemm", "bf16", {"b": 1, "m": 2, "n": 5120, "k": 6400}, launch=ana_launch)
        ks_down_m2_tp2 = _MockKernelSpec(
            "GEMM",
            "gemm",
            "bf16",
            {"b": 1, "m": 2, "n": 5120, "k": 12800},
            launch=_MockLaunch(
                algorithm="metax_mcblas_gemm",
                grid=(1, 80, 3),
                block=(256, 1, 1),
                tiling=_MockTiling(tile_shape={"m": 16, "n": 64, "k": 128}, split_k=3),
            ),
        )
        ks_red_tp2 = _MockKernelSpec("VECTOR", "gemm_reduce", "bf16", {"elements": 10240}, attributes={"split_k": 3})
        (u_m2_tp4, _, _, _, _), _ = self.pred_32b_tp4.score_gemm_or_splitk_pair(ks_down_m2_tp4, None)
        (g0_tp2, _, _, _, _), r_tp2 = self.pred_32b_tp2.score_gemm_or_splitk_pair(ks_down_m2_tp2, ks_red_tp2)
        tot_m2_tp2 = g0_tp2 + (r_tp2[0] if r_tp2 is not None else 0.0)
        self.assertLess(u_m2_tp4, tot_m2_tp2)


class TestRealBenchAndCompareTooling(unittest.TestCase):
    """验证确定性共享前缀 Token ID 构造器、实卡指标汇总器、自动对标脚本与全仓红线约束。"""

    def test_deterministic_shared_prefix_block_hashes_exact_match_and_zero_collision(self) -> None:
        wdoc = {
            "case_id": "unit_prefix_hash_check",
            "requests": [
                # Group A: 3072 shared prefix (192 blocks of 16 tokens), including exact-length cold leader
                {"request_id": "ga_leader", "input_tokens": 3072, "shared_prefix_group": "grp_a", "shared_prefix_tokens": 3072, "output_tokens": 32},
                {"request_id": "ga_f1", "input_tokens": 3328, "shared_prefix_group": "grp_a", "shared_prefix_tokens": 3072, "output_tokens": 32},
                {"request_id": "ga_f2", "input_tokens": 3584, "shared_prefix_group": "grp_a", "shared_prefix_tokens": 3072, "output_tokens": 32},
                # Group B: 4096 shared prefix (256 blocks of 16 tokens)
                {"request_id": "gb_leader", "input_tokens": 4352, "shared_prefix_group": "grp_b", "shared_prefix_tokens": 4096, "output_tokens": 32},
                {"request_id": "gb_f1", "input_tokens": 4608, "shared_prefix_group": "grp_b", "shared_prefix_tokens": 4096, "output_tokens": 32},
                # Independent request & boundary 1-token request
                {"request_id": "indep_0", "input_tokens": 512, "shared_prefix_group": None, "shared_prefix_tokens": 0, "output_tokens": 16},
                {"request_id": "edge_1tok", "input_tokens": 1, "shared_prefix_group": None, "shared_prefix_tokens": 0, "output_tokens": 4},
            ],
        }
        prompts = build_deterministic_prompt_token_ids(wdoc, vocab_size=128256, block_size=16)
        prompts_repeat = build_deterministic_prompt_token_ids(wdoc, vocab_size=128256, block_size=16)
        self.assertEqual(prompts, prompts_repeat)

        # 所有 Token ID 必须严格处于非特殊安全词表范围 [1024, 100000)
        for rid, ids in prompts.items():
            for tid in ids:
                self.assertGreaterEqual(tid, 1024, f"Token ID < 1024 in {rid}")
                self.assertLess(tid, 100000, f"Token ID >= 100000 in {rid}")

        def _block_hashes(seq: List[int], n_blocks: int, start_blk: int = 0) -> List[str]:
            out = []
            for b in range(start_blk, start_blk + n_blocks):
                blk = seq[b * 16 : (b + 1) * 16]
                out.append(hashlib.sha256(json.dumps(blk).encode("utf-8")).hexdigest())
            return out

        # 同组前 192 / 256 个 16-token 块哈希 100% 相同
        ga_h0 = _block_hashes(prompts["ga_leader"], 192)
        self.assertEqual(ga_h0, _block_hashes(prompts["ga_f1"], 192))
        self.assertEqual(ga_h0, _block_hashes(prompts["ga_f2"], 192))

        gb_h0 = _block_hashes(prompts["gb_leader"], 256)
        self.assertEqual(gb_h0, _block_hashes(prompts["gb_f1"], 256))

        # 异组前缀块、同组私有后缀块与独立请求块之间 100% 互异（零哈希碰撞）
        distinct_blocks = (
            ga_h0
            + gb_h0
            + _block_hashes(prompts["ga_f1"], 16, start_blk=192)
            + _block_hashes(prompts["ga_f2"], 32, start_blk=192)
            + _block_hashes(prompts["gb_leader"], 16, start_blk=256)
            + _block_hashes(prompts["gb_f1"], 32, start_blk=256)
            + _block_hashes(prompts["indep_0"], 32, start_blk=0)
        )
        self.assertEqual(len(distinct_blocks), len(set(distinct_blocks)))

        # 边界异常检查
        with self.assertRaises(ValueError):
            build_deterministic_prompt_token_ids(
                {"case_id": "bad", "requests": [{"request_id": "r0", "input_tokens": 0, "output_tokens": 4}]}
            )
        self.assertIsNone(parse_profile_step_window(None))
        self.assertEqual(parse_profile_step_window("12:28"), (12, 28))
        with self.assertRaises(ValueError):
            parse_profile_step_window("28:12")
        with self.assertRaises(ValueError):
            parse_profile_step_window("invalid")

    def test_summarize_and_compare_cli_end_to_end(self) -> None:
        wdoc = {
            "case_id": "syn_case_01",
            "scenario_id": "S_syn",
            "title": "Synthetic Comparison Verification",
            "requests": [
                {"request_id": "r0", "input_tokens": 1024, "output_tokens": 4, "cohort_tag": "short_chat"},
                {"request_id": "r1", "input_tokens": 4096, "output_tokens": 4, "cohort_tag": "long_doc"},
            ],
        }
        req_records = [
            {"request_id": "r0", "arrival_s": 0.0, "finish_s": 0.25, "token_times_s": [0.10, 0.14, 0.20, 0.25]},
            {"request_id": "r1", "arrival_s": 0.05, "finish_s": 0.55, "token_times_s": [0.40, 0.45, 0.50, 0.55]},
        ]
        sched_decisions = [
            {"step_index": 0, "total_tokens": 1024, "preempted_request_ids": [], "step_phase": "prefill_only", "decode_req_count": 0},
            {"step_index": 1, "total_tokens": 4097, "preempted_request_ids": [], "step_phase": "mixed", "decode_req_count": 1},
            {"step_index": 2, "total_tokens": 2, "preempted_request_ids": ["r1"], "step_phase": "decode_only", "decode_req_count": 2},
        ]
        real_agg = summarize_measured_run(wdoc, req_records, sched_decisions)
        self.assertEqual(real_agg["summary"]["num_steps"], 3)
        self.assertEqual(real_agg["summary"]["mixed_steps"], 1)
        self.assertEqual(real_agg["summary"]["preemption_count"], 1)
        self.assertIn("short_chat_max_itl_ms", real_agg["summary"]["subcohorts"])

        # 构造与实测偏离约 +2% 的仿真结果并验证 API 与 CLI 双通道零报错运行
        ours_sum = {k: (round(v * 1.02, 2) if isinstance(v, float) else v) for k, v in real_agg["summary"].items() if k != "subcohorts"}
        naive_sum = {k: (round(v * 0.85, 2) if isinstance(v, float) else v) for k, v in real_agg["summary"].items() if k != "subcohorts"}
        hw_sum = {k: (round(v * 0.92, 2) if isinstance(v, float) else v) for k, v in real_agg["summary"].items() if k != "subcohorts"}
        sim_doc = {
            "cases_by_id": {
                "syn_case_01": {
                    "case_id": "syn_case_01",
                    "scenario_id": "S_syn",
                    "title": "Synthetic Comparison Verification",
                    "predictions": {
                        "ours_inproc": ours_sum,
                        "ours_server": ours_sum,
                        "uni3sim_c500_naive_scaled_inproc": naive_sum,
                        "uni3sim_hwspec_1371_inproc": hw_sum,
                    },
                    "ours_inproc_requests": real_agg["requests"],
                }
            }
        }
        real_doc = {
            "case_id": "syn_case_01",
            "summary": real_agg["summary"],
            "requests": real_agg["requests"],
        }
        cmp_res = compare_simulation_vs_real(sim_doc, {"syn_case_01": real_doc, "unknown_case": real_doc})
        self.assertEqual(cmp_res["matched_case_count"], 1)
        self.assertEqual(cmp_res["unmatched_real_cases"], ["unknown_case"])
        self.assertLess(
            cmp_res["predictor_mape_leaderboard"]["ours_inproc"]["overall_mape_pct"],
            cmp_res["predictor_mape_leaderboard"]["uni3sim_c500_naive_scaled_inproc"]["overall_mape_pct"],
        )
        md_out = render_comparison_markdown(cmp_res)
        self.assertIn("syn_case_01", md_out)

        with tempfile.TemporaryDirectory() as tmpdir:
            tpath = Path(tmpdir)
            sim_p = tpath / "sim.json"
            real_dir = tpath / "real_dir"
            real_dir.mkdir()
            out_md = tpath / "cmp.md"
            out_js = tpath / "cmp.json"
            sim_p.write_text(json.dumps(sim_doc), encoding="utf-8")
            (real_dir / "syn_case_01.real.json").write_text(json.dumps(real_doc), encoding="utf-8")
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "scripts/compare_c550_serving_scenarios.py"),
                    "--sim-json",
                    str(sim_p),
                    "--real-dir",
                    str(real_dir),
                    "--out-md",
                    str(out_md),
                    "--out-json",
                    str(out_js),
                ],
                check=True,
                env={"PYTHONDONTWRITEBYTECODE": "1"},
            )
            self.assertTrue(out_md.is_file())
            self.assertTrue(out_js.is_file())

    def test_real_bench_open_loop_queueing_wait_preservation_and_group_isolation_cmd(self) -> None:
        # 1) 当同步 engine.step() 在 [0.00s, 0.06s] 阻塞执行期间 r1 于逻辑时刻 0.01s 到达时，
        #    r1 的客户端可见 arrival_s 必须保留 0.01s（排队等待完整计入 TTFT/E2E），而非篡改为 0.06s
        class _DummySamplingParams:
            def __init__(self, **kwargs: Any) -> None:
                self.max_tokens = int(kwargs.get("max_tokens", 1))

        class _DummyCompOut:
            def __init__(self, tids: List[int]) -> None:
                self.token_ids = list(tids)

        class _DummyReqOut:
            def __init__(self, rid: str, tids: List[int], finished: bool) -> None:
                self.request_id = rid
                self.outputs = [_DummyCompOut(tids)]
                self.finished = finished

        class _DummySchedNewReq:
            def __init__(self, req_id: str) -> None:
                self.req_id = req_id
                self.num_computed_tokens = 0

        class _DummySchedOut:
            def __init__(self, tok_map: Dict[str, int], new_ids: List[str]) -> None:
                self.num_scheduled_tokens = tok_map
                self.total_num_scheduled_tokens = sum(tok_map.values())
                self.scheduled_new_reqs = [_DummySchedNewReq(x) for x in new_ids]
                self.scheduled_cached_reqs = None

        class _DummyQueueItem:
            def __init__(self, req_id: str) -> None:
                self.req_id = req_id

        class _DummyScheduler:
            def __init__(self) -> None:
                self.running: List[_DummyQueueItem] = []
                self.waiting: List[_DummyQueueItem] = []

            def schedule(self) -> _DummySchedOut:
                raise AssertionError("patched in step")

        class _DummyEngine:
            def __init__(self) -> None:
                self.scheduler = _DummyScheduler()
                self.engine_core = types.SimpleNamespace(scheduler=self.scheduler, reset_prefix_cache=lambda: True)
                self._queue: List[Tuple[str, int, int]] = []
                self._emitted: Dict[str, int] = {}

            def add_request(self, rid: str, prompt: Mapping[str, Any], sp: _DummySamplingParams) -> None:
                p_len = len(prompt["prompt_token_ids"])
                self._queue.append((rid, p_len, sp.max_tokens))
                self._emitted[rid] = 0
                self.scheduler.waiting.append(_DummyQueueItem(rid))

            def has_unfinished_requests(self) -> bool:
                return bool(self._queue)

            def reset_prefix_cache(self) -> bool:
                return True

            def step(self) -> List[_DummyReqOut]:
                new_ids = [ it.req_id for it in self.scheduler.waiting ]
                self.scheduler.running.extend(self.scheduler.waiting)
                self.scheduler.waiting = []
                tok_map = {}
                for rid, p_len, _mx in self._queue:
                    tok_map[rid] = p_len if self._emitted[rid] == 0 else 1
                self.scheduler.schedule = lambda: _DummySchedOut(tok_map, new_ids)
                self.scheduler.schedule()
                if any(rid == "r0" and self._emitted[rid] == 0 for rid, _, _ in self._queue):
                    time.sleep(0.055)
                else:
                    time.sleep(0.004)
                outs: List[_DummyReqOut] = []
                nxt_q: List[Tuple[str, int, int]] = []
                for rid, p_len, mx in self._queue:
                    self._emitted[rid] += 1
                    done = self._emitted[rid] >= mx
                    outs.append(_DummyReqOut(rid, [100] * self._emitted[rid], done))
                    if not done:
                        nxt_q.append((rid, p_len, mx))
                self._queue = nxt_q
                self.scheduler.running = [_DummyQueueItem(r) for r, _, _ in self._queue]
                return outs

        fake_vllm = types.ModuleType("vllm")
        fake_vllm.SamplingParams = _DummySamplingParams
        wdoc_ol = {
            "case_id": "mock_ol_queue",
            "scenario_id": "S_mock",
            "arrival_mode": "open_loop",
            "engine": {
                "model_id": "qwen3-8b",
                "tp_size": 1,
                "ep_size": 1,
                "max_model_len": 4096,
                "max_num_batched_tokens": 4096,
                "enable_prefix_caching": False,
                "num_gpu_blocks_override": None,
            },
            "requests": [
                {"request_id": "r0", "arrival_mode": "open_loop", "arrival_time_s": 0.0, "input_tokens": 64, "output_tokens": 2},
                {"request_id": "r1", "arrival_mode": "open_loop", "arrival_time_s": 0.010, "input_tokens": 64, "output_tokens": 2},
            ],
        }
        with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, {"vllm": fake_vllm}):
            eng = _DummyEngine()
            res_ol = execute_workload_on_engine(eng, wdoc_ol, vocab_size=151936, out_dir=Path(td))
        r1_out = res_ol["requests"]["r1"]
        self.assertAlmostEqual(r1_out["arrival_s"], 0.010, places=6)
        self.assertGreater(r1_out["engine_injected_s"], 0.050)
        self.assertGreater(r1_out["host_injection_lag_ms"], 35.0)
        self.assertGreater(r1_out["ttft_ms"], 42.0)

        # 2) 不同引擎静态参数自动分入不同组并生成携带 --_single-engine-group 的隔离子进程命令
        wdoc_pc_on = json.loads(json.dumps(wdoc_ol))
        wdoc_pc_on["engine"]["enable_prefix_caching"] = True
        self.assertNotEqual(_engine_key_for_workload(wdoc_ol, False), _engine_key_for_workload(wdoc_pc_on, False))
        cmd = build_group_subprocess_cmd(
            python_exe="/usr/bin/python3",
            script_path=Path("/tmp/c550_real_serving_bench.py"),
            model_dir=Path("/models/Qwen3-32B"),
            out_dir=Path("/tmp/out"),
            gpu_memory_utilization=0.80,
            profile_steps="10:20",
            enforce_eager=True,
            group_workload_paths=[Path("/tmp/w1.json"), Path("/tmp/w2.json")],
        )
        self.assertIn("--_single-engine-group", cmd)
        self.assertIn("--profile-steps", cmd)
        self.assertIn("--enforce-eager", cmd)
        self.assertEqual(cmd[-2:], ["/tmp/w1.json", "/tmp/w2.json"])

    def test_frozen_suite_outputs_and_redline_constraints(self) -> None:
        # 1) C550 profile SHA-256 严格未变
        self.assertEqual(compute_file_sha256(DEFAULT_PROFILE_PATH), EXPECTED_C550_PROFILE_SHA256)

        # 2) uni3sim/ 目录零新增文件、零未跟踪 .pyc 泄漏，且无预存基线外的修改
        if (DEFAULT_UNI3SIM_ROOT / ".git").exists():
            git_out = subprocess.check_output(
                ["git", "-C", str(DEFAULT_UNI3SIM_ROOT), "status", "--porcelain"],
                text=True,
            )
            untracked = [ln for ln in git_out.splitlines() if ln.startswith("??")]
            self.assertEqual(untracked, [], f"Untracked files leaked into uni3sim/: {untracked}")
            allowed_preexisting = {
                "evaluation/serving/experiments/experiment_runner.py",
                "src/serving/simulation.py",
            }
            changed_paths = {ln[3:].strip() for ln in git_out.splitlines() if ln.strip()}
            self.assertTrue(
                changed_paths.issubset(allowed_preexisting),
                f"Unexpected modification in uni3sim/: {changed_paths - allowed_preexisting}",
            )

        # 3) 冻结工作负载 JSON、结构化预测 JSON 与盲测报告完整性校验
        sim_json_path = REPO_ROOT / "build/c550_realistic_serving_suite/simulation_predictions.json"
        workloads_dir = REPO_ROOT / "build/c550_realistic_serving_suite/workloads"
        report_md_path = REPO_ROOT / "build/c550_realistic_serving_scenarios_report.md"
        self.assertTrue(sim_json_path.is_file(), f"Missing {sim_json_path}")
        self.assertTrue(report_md_path.is_file(), f"Missing {report_md_path}")

        sim_payload = json.loads(sim_json_path.read_text(encoding="utf-8"))
        self.assertEqual(len(sim_payload["scenarios"]), 7)
        self.assertEqual(len(sim_payload["cases_by_id"]), 21)

        for cid, cobj in sim_payload["cases_by_id"].items():
            wf = workloads_dir / f"{cid}.json"
            self.assertTrue(wf.is_file(), f"Missing frozen workload {wf}")
            wdoc = json.loads(wf.read_text(encoding="utf-8"))
            for req_key in ("model_hint", "tp_size", "ep_size", "max_model_len", "max_num_batched_tokens", "enable_prefix_caching", "num_gpu_blocks_override"):
                self.assertIn(req_key, wdoc["engine"])
            self.assertGreater(len(wdoc["requests"]), 0)
            r0 = wdoc["requests"][0]
            for r_field in ("request_id", "arrival_mode", "arrival_time_s", "client_id", "input_tokens", "shared_prefix_group", "shared_prefix_tokens", "output_tokens"):
                self.assertIn(r_field, r0)
            for mode_k in ("ours_inproc", "ours_server", "uni3sim_c500_naive_scaled_inproc", "uni3sim_hwspec_1371_inproc"):
                self.assertIn(mode_k, cobj["predictions"])
                self.assertGreater(cobj["predictions"][mode_k]["ttft_p50_ms"], 0.0)
                self.assertGreater(cobj["predictions"][mode_k]["output_tok_per_s"], 0.0)

        # 验证关键物理判据方向性（Prefix Cache 加速、2048 分块降低 Max ITL、1800 块触发抢占）
        cases = sim_payload["cases_by_id"]
        self.assertLess(
            cases["S2_prefix_cache_on"]["predictions"]["ours_inproc"]["ttft_p50_ms"],
            cases["S2_prefix_cache_off"]["predictions"]["ours_inproc"]["ttft_p50_ms"] * 0.45,
        )
        self.assertLess(
            cases["S3_chunk_budget_2048"]["predictions"]["ours_inproc"]["subcohorts"]["short_chat_max_itl_ms"],
            cases["S3_chunk_budget_8192"]["predictions"]["ours_inproc"]["subcohorts"]["short_chat_max_itl_ms"] * 0.55,
        )
        self.assertGreater(cases["S6_kv_blocks_1800_tight"]["predictions"]["ours_inproc"]["preemption_count"], 0)
        self.assertEqual(cases["S6_kv_blocks_4096_ample"]["predictions"]["ours_inproc"]["preemption_count"], 0)

        # 4) 全局禁用比喻/跨领域类比词扫描（覆盖新报告、新脚本、桥接器与 README）
        forbidden = _decoded_forbidden_words()
        targets = [
            report_md_path,
            REPO_ROOT / "README.md",
            REPO_ROOT / "perf_modeler/validation/uni3sim_bridge.py",
            REPO_ROOT / "scripts/run_c550_realistic_serving_suite.py",
            REPO_ROOT / "scripts/c550_real_serving_bench.py",
            REPO_ROOT / "scripts/compare_c550_serving_scenarios.py",
        ]
        for fp in targets:
            txt = fp.read_text(encoding="utf-8")
            for w in forbidden:
                self.assertNotIn(w, txt, f"Forbidden analogy/simile word {w!r} found in {fp}")


@unittest.skipUnless(UNI3SIM_AVAILABLE, "uni3sim runtime dependencies not available in current python")
class TestUni3SimMultiModelAndMechanismsIntegration(unittest.TestCase):
    """在 uni3sim 虚拟环境下验证 Prefix Cache 块复用、闭环客户端、受限块抢占及多模型联合仿真。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.shared_qwen = QwenInferenceModel(str(DEFAULT_PROFILE_PATH))

    def test_prefix_caching_ab_physical_block_reuse_and_lru_eviction(self) -> None:
        from src.serving.request_gen.request_stream import RequestSpec
        from src.serving.schedule.backend_protocol import BackendConfig

        # 4 条共享 3072 前缀 + 256 私有后缀请求：
        # 关闭缓存需 4 * (192 + 16) = 832 块；开启缓存仅需 192 (共享) + 4 * 16 (私有) = 256 块！
        prefix_map = {f"r{i}": ("kb_grp_0", 3072) for i in range(4)}
        b_cfg = BackendConfig(
            pool_name="main",
            role="colocated",
            max_batched_tokens=16384,
            max_requests=64,
            num_kv_blocks=400,
            kv_block_size_tokens=16,
            kv_bytes_per_token=65536,
            scheduler_pipeline_depth=1,
        )

        # A) 开启 Prefix Cache：400 块池内零抢占完成，峰值块数 <= 264，且后续请求全部命中 3072 前缀
        sched_on = DeterministicVLLMV1Backend(
            b_cfg,
            uni3sim_root=DEFAULT_UNI3SIM_ROOT,
            enable_prefix_caching=True,
            shared_prefix_groups=prefix_map,
        )
        sched_on.add_request(RequestSpec(0.0, "r0", 3328, 2, prefix_hit_tokens=0))
        st0 = sched_on.plan_step(0.0)
        self.assertIsNotNone(st0)
        sched_on.complete_step(st0, 0.1)

        for i in range(1, 4):
            sched_on.add_request(RequestSpec(0.1, f"r{i}", 3328, 2, prefix_hit_tokens=3072))
        st1 = sched_on.plan_step(0.1)
        self.assertIsNotNone(st1)
        hit_map = {sr.request_id: sr.scheduler_prefix_hit_tokens for sr in st1.schedule.requests}
        self.assertEqual(hit_map["r1"], 3072)
        self.assertEqual(hit_map["r2"], 3072)
        self.assertEqual(hit_map["r3"], 3072)
        sched_on.complete_step(st1, 0.2)
        while sched_on.has_work():
            s_rem = sched_on.plan_step(0.3)
            sched_on.complete_step(s_rem, 0.4)
        self.assertEqual(sched_on.preemption_count, 0)
        self.assertLessEqual(sched_on.peak_used_kv_blocks, 264)
        self.assertEqual(sched_on.cached_prefix_kv_blocks, 192)
        self.assertEqual(sched_on.unreferenced_cached_prefix_kv_blocks, 192)

        # 验证新独立大请求需要 300 块时，自动通过 LRU 驱逐无引用的 192 个缓存前缀块腾出空间
        sched_on.add_request(RequestSpec(0.5, "indep_big", 4800, 1))
        st_evict = sched_on.plan_step(0.5)
        self.assertIsNotNone(st_evict)
        self.assertEqual(sched_on.cached_prefix_kv_blocks, 0)
        sched_on.complete_step(st_evict, 0.6)
        self.assertEqual(sched_on.free_kv_blocks, 400)

        # B) 关闭 Prefix Cache：即使传入 prefix_hit_tokens=3072 也强制归零重算，每条独立占用 208 块
        b_cfg_ample = BackendConfig(
            pool_name="main",
            role="colocated",
            max_batched_tokens=16384,
            max_requests=64,
            num_kv_blocks=1024,
            kv_block_size_tokens=16,
            kv_bytes_per_token=65536,
            scheduler_pipeline_depth=1,
        )
        sched_off = DeterministicVLLMV1Backend(
            b_cfg_ample,
            uni3sim_root=DEFAULT_UNI3SIM_ROOT,
            enable_prefix_caching=False,
            shared_prefix_groups=prefix_map,
        )
        for i in range(4):
            sched_off.add_request(RequestSpec(0.0, f"r{i}", 3328, 2, prefix_hit_tokens=(3072 if i > 0 else 0)))
        st_off = sched_off.plan_step(0.0)
        for sr in st_off.schedule.requests:
            self.assertEqual(sr.scheduler_prefix_hit_tokens, 0)
            self.assertEqual(sr.input_tokens, 3328)
        self.assertGreaterEqual(sched_off.peak_used_kv_blocks, 832)

        # C) 同一步同时到达的两条冷前缀请求 (r0, r1 @ t=0.0) 严禁在 Step 0 尚未完成前提前命中未算完前缀；
        #    待 Step 0 complete_step 提交后，Step 1 到达的 r2 才合法命中 3072 公共前缀！
        burst_map = {f"b{i}": ("kb_cold_burst", 3072) for i in range(3)}
        sched_burst = DeterministicVLLMV1Backend(
            b_cfg_ample,
            uni3sim_root=DEFAULT_UNI3SIM_ROOT,
            enable_prefix_caching=True,
            shared_prefix_groups=burst_map,
        )
        sched_burst.add_request(RequestSpec(0.0, "b0", 3328, 2, prefix_hit_tokens=0))
        sched_burst.add_request(RequestSpec(0.0, "b1", 3328, 2, prefix_hit_tokens=0))
        st_b0 = sched_burst.plan_step(0.0)
        self.assertIsNotNone(st_b0)
        b_reqs0 = {sr.request_id: sr for sr in st_b0.schedule.requests}
        self.assertEqual(b_reqs0["b0"].scheduler_prefix_hit_tokens, 0)
        self.assertEqual(b_reqs0["b1"].scheduler_prefix_hit_tokens, 0)
        self.assertEqual(b_reqs0["b0"].input_tokens, 3328)
        self.assertEqual(b_reqs0["b1"].input_tokens, 3328)
        self.assertGreaterEqual(sched_burst.peak_used_kv_blocks, 416)
        sched_burst.complete_step(st_b0, 0.1)

        sched_burst.add_request(RequestSpec(0.1, "b2", 3328, 2, prefix_hit_tokens=3072))
        st_b1 = sched_burst.plan_step(0.1)
        b_reqs1 = {sr.request_id: sr for sr in st_b1.schedule.requests}
        self.assertEqual(b_reqs1["b2"].scheduler_prefix_hit_tokens, 3072)
        self.assertEqual(b_reqs1["b2"].input_tokens, 256)

    def test_closed_loop_clients_and_kv_1800_preemption_recompute(self) -> None:
        from src.serving.request_gen.request_stream import RequestSpec, RequestStream
        from src.serving.schedule.backend_protocol import BackendConfig
        from src.serving.schedule.single_pool_engine import run_single_pool_schedule
        from src.serving.simulation import Simulation, SimulationConfig

        # 1) S6 同构 12 条 (3072, 128) 在 num_kv_blocks=1800 (null_block 保留) 下必然发生 LIFO 抢占重算
        reqs_s6 = RequestStream(tuple(RequestSpec(i * 0.002, f"s6-{i}", 3072, 128) for i in range(12)))
        cfg_1800 = BackendConfig(
            pool_name="main",
            role="colocated",
            max_batched_tokens=2048,
            max_requests=256,
            num_kv_blocks=1800,
            kv_block_size_tokens=16,
            kv_bytes_per_token=147456,
            scheduler_pipeline_depth=1,
        )
        be_1800 = DeterministicVLLMV1Backend(cfg_1800, uni3sim_root=DEFAULT_UNI3SIM_ROOT, reserve_vllm_null_block=True)
        tr_1800 = run_single_pool_schedule(be_1800, reqs_s6, lambda _s: 0.015, 1, async_output_release="self")
        recomp_1800 = sum(sr.recomputed_tokens for e in tr_1800.entries for sr in e.backend_step.schedule.requests)
        self.assertGreaterEqual(be_1800.preemption_count, 1)
        self.assertGreater(recomp_1800, 3000)
        self.assertEqual(be_1800.free_kv_blocks, 1799)

        # 2) ClosedLoopClients (C=2, 4 条请求) 在 Qwen3-8B TP=1 上因果推进且第 2 波到达时刻精确等于第 1 波完成时刻
        bundle_8b = build_uni3sim_c550_model_bundle("qwen3-8b", 1, scratch_dir=REPO_ROOT / "build")
        pred_8b = build_predictor_for_bundle(bundle_8b, qwen_model=self.shared_qwen)
        reqs_cl = RequestStream(tuple(RequestSpec(0.0, f"cl-{i}", 512, 4) for i in range(4)))
        cfg_cl = BackendConfig(
            pool_name="main",
            role="colocated",
            max_batched_tokens=8192,
            max_requests=64,
            num_kv_blocks=bundle_8b["kv_capacity"]["c550_os_util080_num_kv_blocks"],
            kv_block_size_tokens=16,
            kv_bytes_per_token=bundle_8b["kv_capacity"]["kv_bytes_per_token_per_rank"],
            scheduler_pipeline_depth=1,
        )
        be_cl = DeterministicVLLMV1Backend(cfg_cl, scheduler_host_profile=bundle_8b["scheduler_host_profile"])
        scfg = SimulationConfig(
            model=bundle_8b["model"],
            deployment=bundle_8b["deployment"],
            requests=reqs_cl,
            launch_policy=bundle_8b["default_launch_policy"],
            prediction_method="midlayer",
            runtime_inputs=bundle_8b["runtime_inputs_graph"],
            timing_mode="device_plus_launch_plus_scheduler",
            host_launch_profiles=bundle_8b["host_launch_profiles"],
            host_runtime_prepare_profiles=bundle_8b["host_runtime_prepare_profiles"],
            runtime_prepare_event_builder=bundle_8b["runtime_prepare_event_builder"],
            closed_loop_client_count=2,
        )
        with patch_uni3sim_c550_tp_scope(DEFAULT_UNI3SIM_ROOT), patch_uni3sim_kernel_predictor(pred_8b, DEFAULT_UNI3SIM_ROOT):
            res_cl = Simulation(scfg, be_cl, {"metax_c500": bundle_8b["hw_c550_clock"]}).run()
        self.assertIsNotNone(res_cl.metrics_requests)
        eff_arr = {r.request_id: r.arrival_time_s for r in res_cl.metrics_requests.requests}
        self.assertEqual(eff_arr["cl-0"], 0.0)
        self.assertEqual(eff_arr["cl-1"], 0.0)
        self.assertAlmostEqual(eff_arr["cl-2"], res_cl.metrics.requests["cl-0"].latency_s, places=9)
        self.assertAlmostEqual(eff_arr["cl-3"], res_cl.metrics.requests["cl-1"].latency_s, places=9)

    def test_kv_capacity_and_end_to_end_smoke_across_llama_tp4_and_moe(self) -> None:
        from src.serving.request_gen.request_stream import RequestSpec, RequestStream
        from src.serving.schedule.backend_protocol import BackendConfig
        from src.serving.simulation import Simulation, SimulationConfig

        kv_tp2 = resolve_c550_kv_capacity("qwen3-32b", 2, 1)
        kv_tp4 = resolve_c550_kv_capacity("qwen3-32b", 4, 1)
        self.assertGreater(kv_tp4["c550_os_util080_num_kv_blocks"], kv_tp2["c550_os_util080_num_kv_blocks"] * 3)

        for mid, tp, ep in (
            ("llama-3.1-8b-instruct", 1, 1),
            ("qwen3-32b", 4, 1),
            ("qwen3-30b-a3b", 2, 2),
        ):
            bundle = build_uni3sim_c550_model_bundle(mid, tp, ep, scratch_dir=REPO_ROOT / "build")
            pred = build_predictor_for_bundle(bundle, qwen_model=self.shared_qwen)
            reqs = RequestStream((RequestSpec(0.0, "smk-0", 512, 3),))
            b_cfg = BackendConfig(
                pool_name="main",
                role="colocated",
                max_batched_tokens=8192,
                max_requests=64,
                num_kv_blocks=bundle["kv_capacity"]["c550_os_util080_num_kv_blocks"],
                kv_block_size_tokens=16,
                kv_bytes_per_token=bundle["kv_capacity"]["kv_bytes_per_token_per_rank"],
                scheduler_pipeline_depth=1,
            )
            be = DeterministicVLLMV1Backend(b_cfg, scheduler_host_profile=bundle["scheduler_host_profile"])
            no_graph = not bundle["supports_native_graph"]
            scfg = SimulationConfig(
                model=bundle["model"],
                deployment=bundle["deployment"],
                requests=reqs,
                launch_policy=bundle["default_launch_policy"],
                prediction_method="midlayer",
                runtime_inputs=bundle["runtime_inputs_graph"],
                step_retention="streaming_aggregate",
                timing_mode="device_plus_launch_plus_scheduler",
                host_launch_profiles=bundle["host_launch_profiles_graph_equiv"] if no_graph else bundle["host_launch_profiles"],
                host_runtime_prepare_profiles=None if no_graph else bundle["host_runtime_prepare_profiles"],
                runtime_prepare_event_builder=None if no_graph else bundle["runtime_prepare_event_builder"],
            )
            with patch_uni3sim_c550_tp_scope(DEFAULT_UNI3SIM_ROOT), patch_uni3sim_kernel_predictor(pred, DEFAULT_UNI3SIM_ROOT):
                res = Simulation(scfg, be, {"metax_c500": bundle["hw_c550_clock"]}, streaming_step_consumer=lambda _s, _e: None).run()
            self.assertEqual(res.num_steps, 3)
            self.assertGreater(res.metrics.requests["smk-0"].ttft_s, 0.0)
            self.assertGreater(res.metrics.requests["smk-0"].tpot_s, 0.0)


if __name__ == "__main__":
    unittest.main()
