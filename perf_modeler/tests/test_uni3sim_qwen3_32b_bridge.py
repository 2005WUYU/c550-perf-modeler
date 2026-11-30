"""针对 Uni3Sim <-> perf_modeler 沐曦 C550 Qwen3-32B TP2 联合仿真桥接器的专项单元测试。

同时兼容：
1. 系统原生无第三方依赖 `python3`（验证延迟导入、算子桥接契约、AllGather 双卡字节语义、Split-K 守恒、
   CUDAGraph 桶填充、Inductor 融合以及红线审计）；
2. `uni3sim/.venv/bin/python`（自动激活完整 `Uni3Sim` 上层调度、KV 容量解析、`HWSpec` 1371MHz 构造与端到端联合仿真测试）。
"""

from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import unittest
from typing import Any, Dict, Optional, Tuple

from perf_modeler.validation.uni3sim_bridge import (
    DEFAULT_PROFILE_PATH,
    DEFAULT_QWEN3_32B_CAPTURE_SIZES,
    DEFAULT_UNI3SIM_ROOT,
    EXPECTED_C550_PROFILE_SHA256,
    NAIVE_CLOCK_SCALE_C500_TO_C550,
    OPERATOR_FAMILY_ORDER,
    DeterministicVLLMV1Backend,
    ReplayScheduleBackend,
    Uni3SimC550Predictor,
    build_uni3sim_qwen3_32b_tp2_bundle,
    classify_uni3sim_call_family,
    compute_file_sha256,
    ensure_uni3sim_importable,
    patch_uni3sim_kernel_predictor,
    resolve_qwen3_32b_tp2_kv_capacity,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
UNI3SIM_AVAILABLE = ensure_uni3sim_importable(DEFAULT_UNI3SIM_ROOT)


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
class _MockRepeat:
    block_id: str
    repeat_count: int
    call_ids: Tuple[str, ...]


@dataclass(frozen=True)
class _MockPlan:
    calls: Tuple[_MockKernelCall, ...]
    block_repeats: Tuple[_MockRepeat, ...] = ()

    def topological_order(self) -> Tuple[_MockKernelCall, ...]:
        return self.calls


class TestUni3SimQwen332BBridgeCore(unittest.TestCase):
    """在无第三方依赖的系统 python3 下必须 100% 运行通过的白盒桥接核心测试。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pred_comp = Uni3SimC550Predictor(execution_flavor="compiled_cudagraph")
        cls.pred_eager = Uni3SimC550Predictor(execution_flavor="eager_unfused")

    def test_profile_sha256_zero_modification(self) -> None:
        self.assertEqual(
            compute_file_sha256(DEFAULT_PROFILE_PATH),
            EXPECTED_C550_PROFILE_SHA256,
        )

    def test_family_classification_covers_all_13_slots(self) -> None:
        samples = [
            ("s0:rank-0:embedding:gather", "VECTOR", "gather", "00_embedding_and_tp2_ar"),
            ("s0:embedding:all-reduce", "COMMUNICATION", "", "00_embedding_and_tp2_ar"),
            ("s0:rank-0:layer-0:input-norm", "VECTOR", "rmsnorm", "01_input_rmsnorm"),
            ("s0:rank-0:layer-3:qkv", "GEMM", "gemm", "02_qkv_gemm"),
            ("s0:rank-0:layer-3:q-norm", "VECTOR", "rmsnorm", "03_qk_rmsnorm_rope_kv_cache"),
            ("s0:rank-0:layer-3:rotary", "VECTOR", "rotary", "03_qk_rmsnorm_rope_kv_cache"),
            ("s0:rank-0:layer-3:attention:kv-update", "KV_CACHE", "paged_kv_cache", "03_qk_rmsnorm_rope_kv_cache"),
            ("s0:rank-0:layer-3:attention:0", "FLASH_ATTN", "decode", "04_flash_attention"),
            ("s0:rank-0:layer-3:o-proj", "GEMM", "gemv", "05_o_proj_gemm"),
            ("s0:layer-3:o-proj:all-reduce", "COMMUNICATION", "", "06_tp2_allreduce_attn"),
            ("s0:rank-0:layer-3:post-attn-norm", "VECTOR", "add_rmsnorm", "07_post_attn_residual_rmsnorm"),
            ("s0:rank-0:layer-3:gate-up", "GEMM", "gemm", "08_gate_up_gemm"),
            ("s0:rank-0:layer-3:silu-mul", "VECTOR", "silu", "09_swiglu"),
            ("s0:rank-0:layer-3:down", "GEMM", "gemm", "10_down_gemm"),
            ("s0:layer-3:down:all-reduce", "COMMUNICATION", "", "11_tp2_allreduce_mlp"),
            ("s0:rank-0:final-norm", "VECTOR", "add_rmsnorm", "12_final_norm_lm_head_allgather_sampler"),
            ("s0:lm-head:all-gather", "COMMUNICATION", "", "12_final_norm_lm_head_allgather_sampler"),
            ("s0:rank-0:target-sampler:1", "VECTOR", "vllm_plain_greedy_sample", "12_final_norm_lm_head_allgather_sampler"),
        ]
        seen = set()
        for cid, k, v, expected_fam in samples:
            fam, _li, _lbl = classify_uni3sim_call_family(cid, k, v)
            self.assertEqual(fam, expected_fam)
            seen.add(fam)
        self.assertEqual(seen, set(OPERATOR_FAMILY_ORDER))

    def test_mccl_allgather_per_rank_input_doubles_payload_and_allreduce_respects_floor(self) -> None:
        # AllGather: per_rank_input=4 MiB, tp=2 => 实际按 8 MiB 总聚合输出查表，严格大于 total_output=4 MiB
        ks_ag_per_rank = _MockKernelSpec(
            kind="COMMUNICATION",
            dtype=None,
            transfer=_MockTransfer(
                operation="all_gather",
                bytes=4 * 1024 * 1024,
                participants=(0, 1),
                bytes_semantics="per_rank_input",
            ),
        )
        ks_ag_total = _MockKernelSpec(
            kind="COMMUNICATION",
            dtype=None,
            transfer=_MockTransfer(
                operation="all_gather",
                bytes=4 * 1024 * 1024,
                participants=(0, 1),
                bytes_semantics="total_output",
            ),
        )
        u_pr, _, _, _, desc_pr = self.pred_comp.score_communication(ks_ag_per_rank)
        u_tot, _, _, _, _ = self.pred_comp.score_communication(ks_ag_total)
        self.assertGreater(u_pr, u_tot + 30.0)
        self.assertIn(f"eff_B={8 * 1024 * 1024}", desc_pr)

        # AllReduce: 10 KiB Decode 小包必须高于实测 20.86 us 启动底噪，且识别单跳 P2P 优化空间
        ks_ar_small = _MockKernelSpec(
            kind="COMMUNICATION",
            dtype=None,
            transfer=_MockTransfer(operation="all_reduce", bytes=10240, participants=(0, 1)),
        )
        ks_ar_large = _MockKernelSpec(
            kind="COMMUNICATION",
            dtype=None,
            transfer=_MockTransfer(operation="all_reduce", bytes=40 * 1024 * 1024, participants=(0, 1)),
        )
        ar_s_curr, ar_s_opt, ar_strat, _, _ = self.pred_comp.score_communication(ks_ar_small)
        ar_l_curr, _, _, _, _ = self.pred_comp.score_communication(ks_ar_large)
        self.assertGreater(ar_s_curr, 20.86)
        self.assertLess(ar_s_opt, ar_s_curr)
        self.assertIn("oneshot", ar_strat)
        self.assertGreater(ar_l_curr, 800.0)

    def test_splitk_gemm_pair_conserves_duration_without_double_counting(self) -> None:
        ks_gemm = _MockKernelSpec(
            kind="GEMM",
            variant="gemm",
            dtype="bf16",
            shape={"b": 1, "m": 4, "n": 5120, "k": 5120},
            launch=_MockLaunch(
                algorithm="metax_mcblas_gemm",
                grid=(1, 80, 5),
                block=(256, 1, 1),
                tiling=_MockTiling(tile_shape={"m": 64, "n": 64, "k": 128}, split_k=5),
            ),
        )
        ks_red = _MockKernelSpec(
            kind="VECTOR",
            variant="gemm_reduce",
            dtype="bf16",
            shape={"elements": 20480},
            launch=_MockLaunch(algorithm="logical_gemm_aux:gemm_reduce", grid=(160, 1, 1), block=(512, 1, 1)),
            attributes={"split_k": 5},
        )
        g_part, r_part = self.pred_comp.score_gemm_or_splitk_pair(ks_gemm, ks_red)
        self.assertIsNotNone(r_part)
        assert r_part is not None
        self.assertGreater(g_part[0], 10.0)
        self.assertGreater(r_part[0], 0.4)

        # 对照底层 QwenInferenceModel 一次性评估 [gemm, DevDstElementwiseAdd] 的总 device_body_us，验证零重复计费
        direct = self.pred_comp.qwen_model.predict(
            {
                "op": "aten::mm",
                "input_dims": [[4, 5120], [5120, 5120]],
                "input_types": ["c10::BFloat16", "c10::BFloat16"],
                "input_strides": [[5120, 1], [1, 5120]],
                "concrete_inputs": ["", ""],
            },
            activities=[
                {"kind": "kernel", "name": "Cijk_Alik_Bljk_BBS_BH_gemm_tn_64x64x128_", "grid": [1, 80, 5], "block": [256, 1, 1]},
                {"kind": "kernel", "name": "DevDstElementwiseAdd", "grid": [160, 1, 1], "block": [512, 1, 1]},
            ],
        )
        self.assertAlmostEqual(g_part[0] + r_part[0], float(direct["device_body_us"]), places=2)

    def test_gate_up_256x256x64_uses_two_stage_pipeline_without_false_suboptimality(self) -> None:
        ks_gu = _MockKernelSpec(
            kind="GEMM",
            variant="gemm",
            dtype="bf16",
            shape={"b": 1, "m": 4096, "n": 25600, "k": 5120},
            launch=_MockLaunch(
                algorithm="metax_mcblas_gemm",
                grid=(16, 100, 1),
                block=(512, 1, 1),
                tiling=_MockTiling(tile_shape={"m": 256, "n": 256, "k": 64}, split_k=1),
            ),
        )
        (curr_u, opt_u, _, _, _), r_none = self.pred_comp.score_gemm_or_splitk_pair(ks_gu, None)
        self.assertIsNone(r_none)
        self.assertLess(curr_u / opt_u, 1.05)
        self.assertBetween(curr_u, 3800.0, 4800.0)

    def assertBetween(self, val: float, lo: float, hi: float) -> None:
        self.assertGreaterEqual(val, lo)
        self.assertLessEqual(val, hi)

    def test_flash_attn_b2_prefill_bm64_and_b1_decode_4cu_combine_suboptimalities(self) -> None:
        # 1) B=2, S=4096 Prefill 派发 BM=64, BN=64 时应识别出相对 BM=128 的次优比 (>1.25x)
        ks_b2_pref = _MockKernelSpec(
            kind="FLASH_ATTN",
            variant="prefill",
            dtype="bf16",
            shape={"batch": 2, "q_len": 4096, "kv_len": 4096, "head_dim": 128, "num_query_heads": 32, "num_kv_heads": 4},
            launch=_MockLaunch(
                algorithm="metax_flash_attention_trait_direct:prefill",
                grid=(32, 64, 2),
                block=(256, 1, 1),
                tiling=_MockTiling(tile_shape={"q": 64, "kv": 64, "head": 128}, num_kv_splits=1),
            ),
            attributes={"q_lens": (4096, 4096), "kv_lens": (4096, 4096), "causal": True},
        )
        (p_curr, p_opt, p_strat, _, _), _ = self.pred_comp.score_flash_attn(ks_b2_pref, None)
        self.assertGreater(p_curr / p_opt, 1.25)
        self.assertIn("Sq=128", p_strat)

        # 2) B=1, KV=4097 Decode Split-KV + Combine (grid=(4,1,1) 4-CU 瓶颈) + CUDAGraph 哑槽对齐测试
        ks_dec = _MockKernelSpec(
            kind="FLASH_ATTN",
            variant="decode",
            dtype="bf16",
            shape={"batch": 4, "q_len": 1, "kv_len": 4097, "head_dim": 128, "num_query_heads": 32, "num_kv_heads": 4},
            launch=_MockLaunch(
                algorithm="metax_flash_attention_trait_direct:decode",
                grid=(1, 16, 52),
                block=(64, 1, 1),
                tiling=_MockTiling(tile_shape={"q": 16, "kv": 16, "head": 128}, num_kv_splits=52),
            ),
            attributes={
                "q_lens": (1, 1, 1),
                "kv_lens": (4097, 4097, 4097),
                "model_input_q_lens": (1, 1, 1, 1),
                "model_input_kv_lens": (4097, 4097, 4097, 1),
            },
        )
        ks_comb = _MockKernelSpec(
            kind="FLASH_ATTN",
            variant="combine",
            dtype="bf16",
            shape={"batch": 4, "q_len": 1, "kv_len": 4097, "head_dim": 128, "num_query_heads": 32, "num_kv_heads": 4},
            launch=_MockLaunch(
                algorithm="metax_flash_attention_generic",
                grid=(16, 1, 1),
                block=(256, 1, 1),
                tiling=_MockTiling(tile_shape={}, num_kv_splits=52),
            ),
            attributes=ks_dec.attributes,
        )
        s1, s2 = self.pred_comp.score_flash_attn(ks_dec, ks_comb)
        self.assertIsNotNone(s2)
        assert s2 is not None
        self.assertGreater(s1[0], 5.0)
        self.assertGreater(s2[0], s2[1])

        # 3) 超 CSV 边界 analytical_launch 缺失 LaunchConfig (launch=None) 时，Compiled 模式自动恢复 Split-KV 而非退化至 splits=1
        ks_dec_ana = _MockKernelSpec(
            kind="FLASH_ATTN",
            variant="decode",
            dtype="bf16",
            shape={"batch": 1, "q_len": 1, "kv_len": 12289, "head_dim": 128, "num_query_heads": 32, "num_kv_heads": 4},
            launch=None,
            attributes={"q_lens": (1,), "kv_lens": (12289,), "causal": True},
        )
        (ana_comp_u, _, _, ana_path, _), _ = self.pred_comp.score_flash_attn(ks_dec_ana, None)
        (ana_eag_u, _, _, _, _), _ = self.pred_eager.score_flash_attn(ks_dec_ana, None)
        self.assertIn("split-KV + combine", ana_path)
        self.assertLess(ana_comp_u, 90.0)
        self.assertGreater(ana_eag_u, ana_comp_u * 4.0)

    def test_full_mock_plan_compiled_vs_eager_and_block_repeats(self) -> None:
        calls = (
            _MockKernelCall(
                "s0:rank-0:embedding:mask-ids",
                0,
                _MockKernelSpec("VECTOR", "vllm_masked_embedding", "int32", {"rows": 2, "hidden": 5120, "elements": 2}, attributes={"stage": "mask_ids"}),
            ),
            _MockKernelCall(
                "s0:rank-0:embedding:gather",
                0,
                _MockKernelSpec("VECTOR", "gather", "bf16", {"rows": 2, "hidden": 5120, "source_rows": 75968}, launch=_MockLaunch(grid=(40, 1, 1), block=(128, 1, 1))),
            ),
            _MockKernelCall(
                "s0:rank-0:embedding:mask-output",
                0,
                _MockKernelSpec("VECTOR", "vllm_masked_embedding", "bf16", {"rows": 2, "hidden": 5120, "elements": 10240}, attributes={"stage": "mask_output"}),
            ),
            _MockKernelCall(
                "s0:embedding:all-reduce",
                None,
                _MockKernelSpec("COMMUNICATION", None, None, transfer=_MockTransfer(operation="all_reduce", bytes=20480)),
            ),
            _MockKernelCall(
                "s0:rank-0:layer-0:k-norm",
                0,
                _MockKernelSpec("VECTOR", "rmsnorm", "bf16", {"rows": 8, "hidden": 128}, launch=_MockLaunch(grid=(8, 1, 1), block=(128, 1, 1))),
            ),
            _MockKernelCall(
                "s0:rank-0:layer-0:q-norm",
                0,
                _MockKernelSpec("VECTOR", "rmsnorm", "bf16", {"rows": 64, "hidden": 128}, launch=_MockLaunch(grid=(64, 1, 1), block=(128, 1, 1))),
            ),
            _MockKernelCall(
                "s0:rank-0:layer-0:rotary",
                0,
                _MockKernelSpec("VECTOR", "rotary", "bf16", {"seq_len": 2, "num_query_heads": 32, "num_kv_heads": 4, "head_dim": 128}, launch=_MockLaunch(grid=(2, 1, 1), block=(512, 1, 1))),
            ),
            _MockKernelCall(
                "s0:rank-0:layer-0:attention:kv-update",
                0,
                _MockKernelSpec("KV_CACHE", "paged_kv_cache", "bf16", {"seq_len": 2, "num_kv_heads": 4, "head_dim": 128}, launch=_MockLaunch(grid=(2, 1, 1), block=(512, 1, 1))),
            ),
            _MockKernelCall(
                "s0:rank-0:layer-0:attention:0",
                0,
                _MockKernelSpec("VECTOR", "elementwise", "int32", {"elements": 3}, launch=_MockLaunch(algorithm="observed_cub_device_scan:scan_init", grid=(1, 1, 1), block=(128, 1, 1))),
            ),
            _MockKernelCall(
                "s0:rank-0:layer-0:attention:1",
                0,
                _MockKernelSpec("MEMCPY", None, None, transfer=_MockTransfer(algorithm="native_d2d_flash_attention_copy", bytes=16384, direction="d2d")),
            ),
            _MockKernelCall(
                "s0:rank-0:lm-head",
                0,
                _MockKernelSpec("VECTOR", "vllm_logits_gather_reorder", "bf16", {"rows": 2, "vocab": 151936, "tensor_parallel_size": 2}),
            ),
            _MockKernelCall(
                "s0:rank-0:target-sampler",
                0,
                _MockKernelSpec("VECTOR", "vllm_logits_fp32_cast", "bf16", {"rows": 2, "vocab": 151936}),
            ),
            _MockKernelCall(
                "s0:rank-0:target-sampler:1",
                0,
                _MockKernelSpec("VECTOR", "vllm_plain_greedy_sample", "fp32", {"rows": 2, "vocab": 151936}, attributes={"stage": "argmax"}),
            ),
            _MockKernelCall(
                "s0:rank-0:target-sampler:2",
                0,
                _MockKernelSpec("VECTOR", "vllm_plain_greedy_sample", "int64", {"rows": 2, "vocab": 151936}, launch=_MockLaunch(grid=(1, 1, 1), block=(256, 1, 1)), attributes={"stage": "output_int32"}),
            ),
        )
        plan = _MockPlan(
            calls=calls,
            block_repeats=(_MockRepeat("layers", 64, ("s0:rank-0:layer-0:k-norm", "s0:rank-0:layer-0:q-norm", "s0:rank-0:layer-0:rotary")),),
        )

        p_comp = Uni3SimC550Predictor(execution_flavor="compiled_cudagraph")
        out_comp = p_comp.predict_plan(plan, prediction_constructor=lambda s, g, l: (s, g, l))
        self.assertEqual(len(out_comp), len(calls))
        # Compiled 模式下 mask-output 被融合清零
        self.assertEqual(out_comp["s0:rank-0:embedding:mask-output"][0], 0.0)
        # block_repeats 将 3 个节点重复 64 次 => 3*64 + (14-3) = 203 条遥测记录
        self.assertEqual(len(p_comp.step_traces[0].rank0_and_comm_records), 3 * 64 + 11)

        p_eag = Uni3SimC550Predictor(execution_flavor="eager_unfused")
        out_eag = p_eag.predict_plan(plan, prediction_constructor=lambda s, g, l: (s, g, l))
        self.assertGreater(out_eag["s0:rank-0:embedding:mask-output"][0], 0.0)
        # Eager 模式下词嵌入 (mask_ids+slot_mapping + 2B gather + mask_output) 与 QK-Norm+RoPE 严格慢于 Compiled 融合态
        emb_comp = (
            out_comp["s0:rank-0:embedding:mask-ids"][0]
            + out_comp["s0:rank-0:embedding:gather"][0]
            + out_comp["s0:rank-0:embedding:mask-output"][0]
        )
        emb_eag = (
            out_eag["s0:rank-0:embedding:mask-ids"][0]
            + out_eag["s0:rank-0:embedding:gather"][0]
            + out_eag["s0:rank-0:embedding:mask-output"][0]
        )
        self.assertGreater(emb_eag, emb_comp)

    def test_eager_unfused_strictly_slower_than_compiled_across_4k_operators(self) -> None:
        ks_add_rms = _MockKernelSpec(
            "VECTOR",
            "add_rmsnorm",
            "bf16",
            {"rows": 4096, "hidden": 5120},
            launch=_MockLaunch(algorithm="vllm_add_rmsnorm", grid=(4096, 1, 1), block=(256, 1, 1)),
        )
        u_comp_ar, _, _, _, _ = self.pred_comp.score_vector_unfused(ks_add_rms, "s0:rank-0:layer-1:input-norm")
        u_eag_ar, _, _, _, _ = self.pred_eager.score_vector_unfused(ks_add_rms, "s0:rank-0:layer-1:input-norm")
        self.assertGreater(u_eag_ar, u_comp_ar)

        ks_kn = _MockKernelSpec(
            "VECTOR", "rmsnorm", "bf16", {"rows": 16384, "hidden": 128},
            launch=_MockLaunch(algorithm="vllm_rmsnorm", grid=(16384, 1, 1), block=(128, 1, 1)),
        )
        ks_qn = _MockKernelSpec(
            "VECTOR", "rmsnorm", "bf16", {"rows": 131072, "hidden": 128},
            launch=_MockLaunch(algorithm="vllm_rmsnorm", grid=(131072, 1, 1), block=(128, 1, 1)),
        )
        ks_rot = _MockKernelSpec(
            "VECTOR", "rotary", "bf16", {"seq_len": 4096, "num_query_heads": 32, "num_kv_heads": 4, "head_dim": 128},
            launch=_MockLaunch(algorithm="vllm_rotary", grid=(4096, 1, 1), block=(512, 1, 1)),
        )
        k_c, q_c, r_c = self.pred_comp.score_inductor_qk_norm_rope_group(4096)
        tot_comp_qkr = k_c[0] + q_c[0] + r_c[0]
        tot_eag_qkr = (
            self.pred_eager.score_vector_unfused(ks_kn, "s0:rank-0:layer-0:k-norm")[0]
            + self.pred_eager.score_vector_unfused(ks_qn, "s0:rank-0:layer-0:q-norm")[0]
            + self.pred_eager.score_vector_unfused(ks_rot, "s0:rank-0:layer-0:rotary")[0]
        )
        self.assertGreater(tot_eag_qkr, tot_comp_qkr * 2.0)

    def test_cudagraph_model_input_shape_and_mixed_step_q_lens(self) -> None:
        # 1) CUDAGraph FULL/PIECEWISE 桶填充形状 (logical m=193 -> model_input_shape m=256) 必须按物理桶计费
        ks_logical = _MockKernelSpec(
            "GEMM", "gemm", "bf16", {"b": 1, "m": 193, "n": 25600, "k": 5120},
            launch=_MockLaunch(algorithm="metax_mcblas_gemm", grid=(2, 200, 1), block=(256, 1, 1), tiling=_MockTiling(tile_shape={"m": 128, "n": 128, "k": 64})),
        )
        ks_padded = _MockKernelSpec(
            "GEMM", "gemm", "bf16", {"b": 1, "m": 193, "n": 25600, "k": 5120},
            launch=_MockLaunch(algorithm="metax_mcblas_gemm", grid=(2, 200, 1), block=(256, 1, 1), tiling=_MockTiling(tile_shape={"m": 128, "n": 128, "k": 64})),
            attributes={
                "graph_runtime_mode": "PIECEWISE",
                "graph_logical_tokens": 193,
                "graph_model_input_tokens": 256,
                "model_input_shape": {"b": 1, "m": 256, "n": 25600, "k": 5120},
            },
        )
        (u_log, _, _, _, _), _ = self.pred_comp.score_gemm_or_splitk_pair(ks_logical, None)
        (u_pad, _, _, _, desc_pad), _ = self.pred_comp.score_gemm_or_splitk_pair(ks_padded, None)
        self.assertGreater(u_pad, u_log)
        self.assertIn("193->pad256", desc_pad)

        # 2) 混批步同时含 FLASH_ATTN/prefill 与 FLASH_ATTN/decode 时，step_q_lens 不得截断 decode 请求
        mixed_calls = (
            _MockKernelCall(
                "m0:rank-0:embedding:mask-ids", 0,
                _MockKernelSpec("VECTOR", "vllm_masked_embedding", "int32", {"rows": 195, "hidden": 5120, "elements": 195}, attributes={"stage": "mask_ids"}),
            ),
            _MockKernelCall(
                "m0:rank-0:layer-0:k-norm", 0,
                _MockKernelSpec("VECTOR", "rmsnorm", "bf16", {"rows": 780, "hidden": 128}, attributes={"graph_runtime_mode": "PIECEWISE", "model_input_shape": {"rows": 800, "hidden": 128}}),
            ),
            _MockKernelCall(
                "m0:rank-0:layer-0:q-norm", 0,
                _MockKernelSpec("VECTOR", "rmsnorm", "bf16", {"rows": 6240, "hidden": 128}, attributes={"graph_runtime_mode": "PIECEWISE", "model_input_shape": {"rows": 6400, "hidden": 128}}),
            ),
            _MockKernelCall(
                "m0:rank-0:layer-0:rotary", 0,
                _MockKernelSpec("VECTOR", "rotary", "bf16", {"seq_len": 195, "num_query_heads": 32, "num_kv_heads": 4, "head_dim": 128}, attributes={"graph_runtime_mode": "PIECEWISE", "model_input_shape": {"seq_len": 200, "num_query_heads": 32, "num_kv_heads": 4, "head_dim": 128}}),
            ),
            _MockKernelCall(
                "m0:rank-0:layer-0:attention:pref", 0,
                _MockKernelSpec("FLASH_ATTN", "prefill", "bf16", {"batch": 1, "q_len": 192, "kv_len": 192, "head_dim": 128, "num_query_heads": 32, "num_kv_heads": 4}, attributes={"q_lens": (192,), "kv_lens": (192,)}),
            ),
            _MockKernelCall(
                "m0:rank-0:layer-0:attention:dec", 0,
                _MockKernelSpec("FLASH_ATTN", "decode", "bf16", {"batch": 3, "q_len": 1, "kv_len": 513, "head_dim": 128, "num_query_heads": 32, "num_kv_heads": 4}, attributes={"q_lens": (1, 1, 1), "kv_lens": (513, 513, 513)}),
            ),
        )
        pm = Uni3SimC550Predictor(execution_flavor="compiled_cudagraph")
        pm.predict_plan(_MockPlan(calls=mixed_calls), prediction_constructor=lambda s, g, l: (s, g, l))
        by_lbl = {r.op_label: r.shape_summary for r in pm.step_traces[0].rank0_and_comm_records}
        self.assertIn("q_lens=[192, 1, 1, 1]", by_lbl["embedding:mask-ids"])
        self.assertIn("M=200", by_lbl["rotary"])

    def test_standalone_splitk_and_analytical_launch_fallbacks(self) -> None:
        # 1) 单独传入 split_k=5 的 GEMM (reduce_ks=None) 不得将 grid.z 归零至 1
        ks_sk_only = _MockKernelSpec(
            "GEMM", "gemm", "bf16", {"b": 1, "m": 4, "n": 5120, "k": 12800},
            launch=_MockLaunch(algorithm="metax_mcblas_gemm", grid=(1, 40, 5), block=(256, 1, 1), tiling=_MockTiling(tile_shape={"m": 64, "n": 128, "k": 64}, split_k=5)),
        )
        ks_red = _MockKernelSpec(
            "VECTOR", "gemm_reduce", "bf16", {"elements": 20480},
            launch=_MockLaunch(algorithm="logical_gemm_aux:gemm_reduce", grid=(40, 1, 1), block=(512, 1, 1)),
            attributes={"split_k": 5},
        )
        (sk_alone_u, _, _, _, _), r_none = self.pred_comp.score_gemm_or_splitk_pair(ks_sk_only, None)
        (sk_paired_u, _, _, _, _), _ = self.pred_comp.score_gemm_or_splitk_pair(ks_sk_only, ks_red)
        self.assertIsNone(r_none)
        self.assertAlmostEqual(sk_alone_u, sk_paired_u, places=2)

        # 2) analytical_launch 显式携带 algorithm="maca_flash_attention_analytical" 时仍正确启用 Split-KV
        ks_fa_ana_obj = _MockKernelSpec(
            "FLASH_ATTN", "decode", "bf16",
            {"batch": 1, "q_len": 1, "kv_len": 8192, "head_dim": 128, "num_query_heads": 32, "num_kv_heads": 4},
            launch=_MockLaunch(algorithm="maca_flash_attention_analytical", grid=(1, 1, 1), block=(128, 1, 1), tiling=_MockTiling(tile_shape={"q": 16, "kv": 16}, num_kv_splits=1)),
            attributes={"q_lens": (1,), "kv_lens": (8192,)},
        )
        (u_fa_ana, _, _, path_fa_ana, _), _ = self.pred_comp.score_flash_attn(ks_fa_ana_obj, None)
        self.assertIn("split-KV + combine", path_fa_ana)
        self.assertLess(u_fa_ana, 75.0)

        # 3) analytical_launch 通用占位网格 (如 silu 614400 CTAs) 自动替换为真实向量化网格
        ks_silu_ana = _MockKernelSpec(
            "VECTOR", "silu", "bf16", {"tok": 12288, "intermediate": 12800},
            launch=_MockLaunch(algorithm="silu", grid=(614400, 1, 1), block=(256, 1, 1)),
        )
        u_silu, opt_silu, _, _, _ = self.pred_comp.score_vector_unfused(ks_silu_ana, "s0:rank-0:layer-0:silu-mul")
        self.assertLess(u_silu / opt_silu, 1.15)

    def test_new_files_zero_forbidden_similes_and_unix_line_endings(self) -> None:
        forbidden = (
            "\u5c31\u50cf",
            "\u597d\u6bd4",
            "\u72b9\u5982",
            "\u4eff\u4f5b",
            "\u5982\u540c",
            "\u5b9b\u5982",
            "\u6728\u6876",
            "\u4e07\u91d1\u6cb9",
            "\u94f6\u5f39",
            "\u6253\u6bd4\u65b9",
            "\u6253\u4e2a\u6bd4\u65b9",
        )
        targets = [
            REPO_ROOT / "perf_modeler/validation/uni3sim_bridge.py",
            REPO_ROOT / "scripts/run_uni3sim_qwen3_32b_tp2_c550.py",
            REPO_ROOT / "perf_modeler/tests/test_uni3sim_qwen3_32b_bridge.py",
        ]
        md_report = REPO_ROOT / "build/uni3sim_qwen3_32b_tp2_c550_comparison.md"
        if md_report.is_file():
            targets.append(md_report)
        for p in targets:
            raw = p.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR found in {p}")
            text = raw.decode("utf-8")
            for word in forbidden:
                self.assertNotIn(word, text, f"Forbidden phrase {word!r} found in {p}")


@unittest.skipUnless(UNI3SIM_AVAILABLE, "uni3sim runtime dependencies not installed in current interpreter")
class TestUni3SimLiveCoSimulation(unittest.TestCase):
    """当在 uni3sim/.venv/bin/python 下运行时，验证完整 Uni3Sim 上下层联合仿真与边界条件。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.kv_info = resolve_qwen3_32b_tp2_kv_capacity(DEFAULT_UNI3SIM_ROOT)
        cls.bundle = build_uni3sim_qwen3_32b_tp2_bundle(DEFAULT_UNI3SIM_ROOT)

    def test_kv_capacity_exact_qwen3_32b_tp2_accounting(self) -> None:
        # 2 (K+V) * 64 layers * 4 kv_heads/rank * 128 head_dim * 2B = 131,072 B/tok/rank
        self.assertEqual(self.kv_info["policy_gpu_memory_utilization"], 0.8)
        self.assertEqual(self.kv_info["kv_bytes_per_token_per_rank"], 131072)
        self.assertEqual(self.kv_info["page_size_bytes_per_rank"], 2097152)
        self.assertEqual(self.kv_info["c550_64gib_num_kv_blocks"], 9952)
        self.assertEqual(self.kv_info["c550_os_util080_num_kv_blocks"], 9518)
        self.assertEqual(self.kv_info["c550_os_util090_num_kv_blocks"], 12741)

        # 验证 HWSpec(sm=1371MHz, dram=1800MHz) 保持 HBM2e 物理缺失额外延迟 (222.22 ns) 不随核心频率错误缩放
        expected_dram_ns = (170.0 / 1.371) + (250.0 / 1.125)
        self.assertAlmostEqual(float(self.bundle["hw_c550_clock"].dram_latency_ns), expected_dram_ns, places=5)

    def test_preemption_after_decode_tokens_and_replay_staggered_arrivals(self) -> None:
        from src.serving.request_gen.request_stream import RequestSpec, RequestStream
        from src.serving.schedule.backend_protocol import BackendConfig
        from src.serving.simulation import Simulation, SimulationConfig
        from src.serving.workload.runtime_inputs import (
            ExpertRoutingInput,
            GraphExecutionConfig,
            RuntimeInputs,
        )
        from src.serving.workload.traced_models import bind_ordinary_forward_source

        # 1) p1 在已生成 2 个 decode token (总序列长 47+2=49) 后被抢占，恢复重算必须完整覆盖 49 token (4 个 KV 块，recomputed=48)
        tight_cfg = BackendConfig(
            pool_name="main",
            role="colocated",
            max_batched_tokens=8192,
            max_requests=8,
            num_kv_blocks=6,
            kv_block_size_tokens=16,
            kv_bytes_per_token=131072,
            scheduler_pipeline_depth=1,
        )
        bk = DeterministicVLLMV1Backend(tight_cfg, uni3sim_root=DEFAULT_UNI3SIM_ROOT)
        bk.add_requests((RequestSpec(0.0, "p0", 47, 4), RequestSpec(0.0, "p1", 47, 4)))
        trace_steps = []
        while bk.has_work():
            stp = bk.plan_step(0.0)
            assert stp is not None
            trace_steps.append(stp)
            bk.complete_step(stp, 0.01)
        self.assertEqual(bk.free_kv_blocks, 6)
        # step-0002 抢占 p1；step-0004 恢复 p1 必须 input=47, output=2, recomputed=48；step-0005 decode computed=49
        self.assertEqual(trace_steps[2].schedule.preempted_request_ids, ("p1",))
        resume_sr = trace_steps[4].schedule.requests[0]
        self.assertEqual(resume_sr.request_id, "p1")
        self.assertEqual((resume_sr.phase, resume_sr.input_tokens, resume_sr.output_tokens, resume_sr.recomputed_tokens), ("prefill", 47, 2, 48))
        self.assertTrue(resume_sr.resumed_from_preemption)
        next_dec_sr = trace_steps[5].schedule.requests[0]
        self.assertEqual((next_dec_sr.phase, next_dec_sr.computed_tokens), ("decode", 49))

        # 2) ReplayScheduleBackend 在非零交错到达时间流 (arrival_time_s > 0) 下必须零异常因果回放并与原轨迹微秒级一致
        reqs = RequestStream((RequestSpec(0.0, "r-0", 128, 3), RequestSpec(0.30, "r-1", 128, 3)))
        b_cfg = BackendConfig(
            pool_name="main",
            role="colocated",
            max_batched_tokens=8192,
            max_requests=32,
            num_kv_blocks=self.kv_info["c550_64gib_num_kv_blocks"],
            kv_block_size_tokens=16,
            kv_bytes_per_token=131072,
            scheduler_pipeline_depth=1,
        )
        ri = bind_ordinary_forward_source(
            self.bundle["model"],
            self.bundle["deployment"],
            RuntimeInputs(
                expert_routing=ExpertRoutingInput.not_applicable(),
                attention_kv_layout="paged_varlen",
                attention_kv_distribution="uniform",
                serving_framework="vllm",
                model_execution_version="vllm_0_24_0",
                target_sampling_source="vllm_0_24_plain_greedy_bf16",
                graph_execution=GraphExecutionConfig(
                    configured_mode="FULL_AND_PIECEWISE",
                    piecewise_eager_workload_kinds=("flash_attn", "kv_update"),
                    uniform_decode_query_len=1,
                    capture_sizes=DEFAULT_QWEN3_32B_CAPTURE_SIZES,
                ),
            ),
        )
        scfg = SimulationConfig(
            model=self.bundle["model"],
            deployment=self.bundle["deployment"],
            requests=reqs,
            launch_policy="injected_launch",
            prediction_method="midlayer",
            runtime_inputs=ri,
            timing_mode="device_plus_launch_plus_scheduler",
            host_launch_profiles=self.bundle["host_launch_profiles"],
            host_runtime_prepare_profiles=self.bundle["host_runtime_prepare_profiles"],
            host_request_path_profiles=self.bundle["host_request_path_profiles"],
            runtime_prepare_event_builder=self.bundle["runtime_prepare_event_builder"],
        )
        live = Simulation(
            scfg,
            DeterministicVLLMV1Backend(b_cfg, scheduler_host_profile=self.bundle["scheduler_host_profile"]),
            {"metax_c500": self.bundle["hw_c500"]},
        ).run()
        locked_steps = tuple(e.backend_step for e in live.schedule_trace.entries)
        replayed = Simulation(
            scfg,
            ReplayScheduleBackend(b_cfg, locked_steps, scheduler_host_profile=self.bundle["scheduler_host_profile"]),
            {"metax_c500": self.bundle["hw_c500"]},
        ).run()
        for rid in ("r-0", "r-1"):
            self.assertAlmostEqual(live.metrics.requests[rid].latency_s, replayed.metrics.requests[rid].latency_s, places=9)

    def test_scheduler_edge_cases_chunked_prefill_and_preemption(self) -> None:
        from src.serving.request_gen.request_stream import RequestSpec
        from src.serving.schedule.backend_protocol import BackendConfig

        # 1) 最小输入 1 token + 精确 8192 边界 + 8193 分块拆分
        cfg = BackendConfig(
            pool_name="main",
            role="colocated",
            max_batched_tokens=8192,
            max_requests=16,
            num_kv_blocks=4096,
            kv_block_size_tokens=16,
            kv_bytes_per_token=131072,
            scheduler_pipeline_depth=1,
        )
        sched = DeterministicVLLMV1Backend(cfg, uni3sim_root=DEFAULT_UNI3SIM_ROOT)
        sched.add_request(RequestSpec(0.0, "min-1", 1, 2))
        s0 = sched.plan_step(0.0)
        assert s0 is not None
        self.assertEqual(s0.schedule.token_count, 1)
        self.assertEqual(s0.generated_tokens["min-1"], 1)
        sched.complete_step(s0, 0.01)
        s1 = sched.plan_step(0.01)
        assert s1 is not None
        self.assertIn("min-1", s1.finished_request_ids)
        sched.complete_step(s1, 0.02)
        self.assertFalse(sched.has_work())
        self.assertEqual(sched.free_kv_blocks, 4096)

        # 8193 prompt -> 必须拆分为 8192 (raw_out=0) + 1 (raw_out=1) 两步 Prefill
        sched.add_request(RequestSpec(0.0, "chunk-8193", 8193, 2))
        c0 = sched.plan_step(0.0)
        assert c0 is not None
        self.assertEqual(c0.schedule.requests[0].input_tokens, 8192)
        self.assertEqual(c0.generated_tokens["chunk-8193"], 0)
        sched.complete_step(c0, 0.5)
        c1 = sched.plan_step(0.5)
        assert c1 is not None
        self.assertEqual(c1.schedule.requests[0].input_tokens, 1)
        self.assertEqual(c1.schedule.requests[0].computed_tokens, 8192)
        self.assertEqual(c1.generated_tokens["chunk-8193"], 1)
        sched.complete_step(c1, 0.6)
        c2 = sched.plan_step(0.6)
        assert c2 is not None
        self.assertIn("chunk-8193", c2.finished_request_ids)
        sched.complete_step(c2, 0.7)
        self.assertEqual(sched.free_kv_blocks, 4096)

        # 2) 紧缩 KV 块容量触发抢占重算且最终零泄漏排空
        tight_cfg = BackendConfig(
            pool_name="main",
            role="colocated",
            max_batched_tokens=8192,
            max_requests=8,
            num_kv_blocks=6,  # 6 blocks = 96 tokens total capacity
            kv_block_size_tokens=16,
            kv_bytes_per_token=131072,
            scheduler_pipeline_depth=1,
        )
        tight_sched = DeterministicVLLMV1Backend(tight_cfg, uni3sim_root=DEFAULT_UNI3SIM_ROOT)
        # 两条 48-token 请求同时准入占满 3+3=6 个块；进入第 1 步 Decode (第 49 token 需第 4 个块) 时必然触发抢占
        tight_sched.add_request(RequestSpec(0.0, "p0", 48, 3))
        tight_sched.add_request(RequestSpec(0.0, "p1", 48, 3))
        guard = 0
        while tight_sched.has_work():
            st = tight_sched.plan_step(0.0)
            self.assertIsNotNone(st)
            tight_sched.complete_step(st, 0.01)
            guard += 1
            self.assertLess(guard, 30)
        self.assertGreaterEqual(tight_sched.preemption_count, 1)
        self.assertEqual(tight_sched.free_kv_blocks, 6)

    def test_monkey_patch_restores_cleanly_and_decode_clock_physics(self) -> None:
        import src.serving.execution as exec_mod
        import src.serving.kernel_lowering.kernel_predict as kp_mod
        from src.serving.request_gen.request_stream import RequestSpec, RequestStream
        from src.serving.schedule.backend_protocol import BackendConfig
        from src.serving.simulation import Simulation, SimulationConfig
        from src.serving.workload.runtime_inputs import (
            ExpertRoutingInput,
            GraphExecutionConfig,
            RuntimeInputs,
        )

        orig_exec = exec_mod.predict_kernel_plan
        orig_kp = kp_mod.predict_kernel_plan
        pred = Uni3SimC550Predictor(execution_flavor="compiled_cudagraph")
        try:
            with patch_uni3sim_kernel_predictor(pred, DEFAULT_UNI3SIM_ROOT):
                self.assertIsNot(exec_mod.predict_kernel_plan, orig_exec)
                raise ValueError("intentional test exception")
        except ValueError:
            pass
        self.assertIs(exec_mod.predict_kernel_plan, orig_exec)
        self.assertIs(kp_mod.predict_kernel_plan, orig_kp)

        # 验证端到端 Simulation 在 B1_S1024 上顺利跑通且 HWSpec(1371) Decode 显著慢于频比直乘
        reqs = RequestStream((RequestSpec(0.0, "t-0", 1024, 4),))
        b_cfg = BackendConfig(
            pool_name="main",
            role="colocated",
            max_batched_tokens=8192,
            max_requests=64,
            num_kv_blocks=self.kv_info["c550_64gib_num_kv_blocks"],
            kv_block_size_tokens=16,
            kv_bytes_per_token=self.kv_info["kv_bytes_per_token_per_rank"],
            scheduler_pipeline_depth=1,
        )
        ri = RuntimeInputs(
            expert_routing=ExpertRoutingInput.not_applicable(),
            attention_kv_layout="paged_varlen",
            attention_kv_distribution="uniform",
            serving_framework="vllm",
            model_execution_version="vllm_0_24_0",
            target_sampling_source="vllm_0_24_plain_greedy_bf16",
            graph_execution=GraphExecutionConfig(
                configured_mode="FULL_AND_PIECEWISE",
                piecewise_eager_workload_kinds=("flash_attn", "kv_update"),
                uniform_decode_query_len=1,
                capture_sizes=DEFAULT_QWEN3_32B_CAPTURE_SIZES,
            ),
        )
        cfg = SimulationConfig(
            model=self.bundle["model"],
            deployment=self.bundle["deployment"],
            requests=reqs,
            launch_policy="injected_launch",
            prediction_method="midlayer",
            runtime_inputs=ri,
            timing_mode="device_only",
        )
        r_c500 = Simulation(cfg, DeterministicVLLMV1Backend(b_cfg), {"metax_c500": self.bundle["hw_c500"]}).run()
        r_1371 = Simulation(cfg, DeterministicVLLMV1Backend(b_cfg), {"metax_c500": self.bundle["hw_c550_clock"]}).run()
        with patch_uni3sim_kernel_predictor(pred, DEFAULT_UNI3SIM_ROOT):
            r_ours = Simulation(cfg, DeterministicVLLMV1Backend(b_cfg), {"metax_c500": self.bundle["hw_c500"]}).run()

        tpot_naive = r_c500.metrics.requests["t-0"].tpot_s * NAIVE_CLOCK_SCALE_C500_TO_C550
        tpot_hw1371 = r_1371.metrics.requests["t-0"].tpot_s
        tpot_ours = r_ours.metrics.requests["t-0"].tpot_s
        self.assertGreater(tpot_hw1371, tpot_naive * 1.15)
        self.assertGreater(tpot_ours, tpot_hw1371)

    def test_uni3sim_git_tree_has_zero_untracked_files(self) -> None:
        out = subprocess.check_output(
            ["git", "-C", str(DEFAULT_UNI3SIM_ROOT), "status", "--porcelain"],
            text=True,
        )
        untracked = [ln for ln in out.splitlines() if ln.startswith("??")]
        self.assertEqual(untracked, [], f"Untracked files leaked into uni3sim/: {untracked}")


if __name__ == "__main__":
    unittest.main()
