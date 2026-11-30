"""领域一：大模型推理 (LLM Inference) 30 算子 × 20 配置 = 600 个标准测试集定义。

严格包含：
- 简单难度 (10 个): llm_s01 ~ llm_s10
- 中等难度 (10 个): llm_m01 ~ llm_m10
- 复杂难度 (10 个): llm_c01 ~ llm_c10
"""

from typing import Callable, List, Tuple

from ..schemas.kernel_schema import KernelSpec
from ..schemas.types import Difficulty, Domain, DType, ValueDomain
from .templates import (
    make_attention_spec,
    make_chunked_vocab_logprob_entropy_spec,
    make_distributed_comm_compute_spec,
    make_elementwise_or_rope_spec,
    make_gather_scatter_or_emb_spec,
    make_gemm_or_quant_gemm_spec,
    make_mamba2_ssd_chunk_scan_spec,
    make_norm_or_softmax_spec,
    make_paged_kv_append_spec,
    make_router_or_sampling_spec,
)

# 20 组跨批次/序列/隐藏维/精度/对齐组合基准网格
_NORM_20: List[Tuple[int, int, DType, int]] = [
    (1, 2048, DType.BF16, 128), (1, 4096, DType.FP16, 128), (4, 4096, DType.BF16, 128),
    (16, 4096, DType.FP16, 128), (32, 1024, DType.FP32, 128), (32, 4096, DType.BF16, 128),
    (32, 8192, DType.FP32, 128), (64, 5120, DType.BF16, 128), (127, 4097, DType.FP16, 16),
    (128, 4096, DType.BF16, 128), (256, 4096, DType.FP16, 128), (416, 1024, DType.FP32, 128),
    (416, 8192, DType.FP32, 128), (512, 5120, DType.BF16, 128), (1024, 4096, DType.FP16, 128),
    (2048, 4096, DType.BF16, 128), (4096, 4096, DType.FP16, 64), (4096, 8192, DType.FP32, 128),
    (8192, 4096, DType.BF16, 128), (32, 32768, DType.FP32, 128),
]

_GEMM_20: List[Tuple[int, int, int, DType, int]] = [
    (1, 4096, 4096, DType.FP16, 128), (1, 6144, 4096, DType.BF16, 128),
    (4, 4096, 4096, DType.FP16, 128), (8, 5120, 5120, DType.BF16, 128),
    (16, 4096, 4096, DType.FP16, 128), (16, 11008, 4096, DType.BF16, 128),
    (32, 4096, 4096, DType.BF16, 128), (64, 4096, 4096, DType.FP16, 128),
    (64, 4096, 4096, DType.FP32, 128), (128, 4096, 4096, DType.BF16, 128),
    (129, 4096, 4096, DType.FP16, 16), (256, 4096, 4096, DType.FP16, 128),
    (256, 14336, 4096, DType.BF16, 128), (512, 4096, 4096, DType.BF16, 128),
    (1024, 4096, 4096, DType.FP16, 128), (1024, 4096, 4096, DType.FP32, 128),
    (2048, 4096, 4096, DType.BF16, 128), (4096, 4096, 4096, DType.FP16, 128),
    (4096, 11008, 4096, DType.BF16, 128), (8192, 4096, 4096, DType.FP16, 128),
]

_ATTN_20: List[Tuple[int, int, int, int, int, DType]] = [
    # (B, H_q, H_kv, S_q, S_kv, dtype)
    (1, 32, 8, 1, 512, DType.FP16), (1, 32, 8, 1, 2048, DType.BF16),
    (1, 32, 8, 1, 8192, DType.BF16), (1, 32, 4, 1, 16384, DType.FP16),
    (4, 32, 8, 1, 2048, DType.BF16), (4, 32, 4, 1, 8192, DType.FP16),
    (8, 32, 8, 1, 4096, DType.BF16), (16, 32, 8, 1, 2048, DType.FP16),
    (32, 32, 8, 1, 1024, DType.BF16), (4, 32, 4, 16, 4096, DType.BF16),
    (4, 32, 4, 16, 16384, DType.BF16), (8, 32, 8, 16, 8192, DType.FP16),
    (1, 32, 8, 128, 128, DType.FP16), (1, 32, 8, 512, 512, DType.BF16),
    (1, 32, 8, 1024, 1024, DType.FP16), (1, 32, 8, 2048, 2048, DType.BF16),
    (2, 32, 8, 2048, 2048, DType.FP16), (1, 32, 8, 4096, 4096, DType.BF16),
    (2, 32, 4, 4096, 4096, DType.BF16), (1, 32, 8, 8192, 8192, DType.FP16),
]


# ==================== 简单难度 10 个 (llm_s01 ~ llm_s10) ====================

def _gen_llm_s01() -> List[KernelSpec]:
    return [
        make_norm_or_softmax_spec(
            op_id="llm_s01_rmsnorm", name="LLM RMSNorm", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_{r}x{c}_{dt.value}",
            description="标准大模型层前归一化 RMSNorm", rows=r, cols=c, dtype=dt, alignment_bytes=al,
        )
        for i, (r, c, dt, al) in enumerate(_NORM_20)
    ]


def _gen_llm_s02() -> List[KernelSpec]:
    return [
        make_norm_or_softmax_spec(
            op_id="llm_s02_fused_add_rmsnorm", name="Fused Residual Add + RMSNorm", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_{r}x{c}_{dt.value}",
            description="残差相加融合 RMSNorm（覆盖 retain/reread/split 策略空间）", rows=r, cols=c, dtype=dt,
            has_residual=True, alignment_bytes=al,
        )
        for i, (r, c, dt, al) in enumerate(_NORM_20)
    ]


def _gen_llm_s03() -> List[KernelSpec]:
    return [
        make_elementwise_or_rope_spec(
            op_id="llm_s03_swiglu", name="SwiGLU Activation", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_{r*c}_{dt.value}",
            description="FFN 门控激活 silu(gate) * up", total_elems=r * c, dtype=dt,
            num_inputs=2, num_outputs=1, op_mix={"sfu_exp2": 1.0, "sfu_rcp": 1.0, "vfma_f32": 2.0}, alignment_bytes=al,
        )
        for i, (r, c, dt, al) in enumerate(_NORM_20)
    ]


def _gen_llm_s04() -> List[KernelSpec]:
    return [
        make_elementwise_or_rope_spec(
            op_id="llm_s04_geglu", name="GeGLU Tanh Activation", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_{r*c}_{dt.value}",
            description="基于 tanh 近似的 GeGLU 门控激活", total_elems=r * c, dtype=dt,
            num_inputs=2, num_outputs=1, op_mix={"sfu_tanh": 1.0, "vfma_f32": 4.0}, alignment_bytes=al,
        )
        for i, (r, c, dt, al) in enumerate(_NORM_20)
    ]


def _gen_llm_s05() -> List[KernelSpec]:
    specs = []
    for i, (r, c, dt, al) in enumerate(_NORM_20):
        long_ctx = (i >= 10)
        specs.append(
            make_elementwise_or_rope_spec(
                op_id="llm_s05_rope_interleaved", name="Rotary Position Embedding (RoPE)", domain=Domain.LLM_INFERENCE,
                difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_{r}x{c}_{dt.value}_{'long' if long_ctx else 'short'}",
                description="Q/K 旋转位置编码（长序列大角度触发高精度三角契约剪枝）", total_elems=r * c, dtype=dt,
                num_inputs=2, num_outputs=2, op_mix={"sfu_trig": 1.0, "vfma_f32": 2.0},
                aux_table_shape=(max(1, r), 128), aux_table_dtype=DType.FP32, aux_table_name="CosSinCache",
                alignment_bytes=al,
                value_domain=ValueDomain.LARGE_ANGLE if long_ctx else ValueDomain.NORMAL,
                require_exact_trig=long_ctx, allow_fast_trig_search=True,
            )
        )
    return specs


def _gen_llm_s06() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="llm_s06_qkv_fused_gemm", name="Fused QKV Projection GEMM", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_{m}x{n}x{k}_{dt.value}",
            description="合并 Q/K/V 线性投影稠密矩阵乘", m=m, n=n, k=k, act_dtype=dt, alignment_bytes=al,
        )
        for i, (m, n, k, dt, al) in enumerate(_GEMM_20)
    ]


def _gen_llm_s07() -> List[KernelSpec]:
    return [
        make_paged_kv_append_spec(
            op_id="llm_s07_kv_cache_append_paged", name="Paged KV Cache Slot Append", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}_Sq{sq}_{dt.value}",
            description="新生成 K/V 向量按页槽映射表散射写入 16-Token 物理分页缓存池",
            num_tokens=b * max(1, sq), h_kv=hkv, head_dim=128,
            num_blocks=max(256, (b * max(256, skv)) // 16), dtype=dt,
        )
        for i, (b, _, hkv, sq, skv, dt) in enumerate(_ATTN_20)
    ]


def _gen_llm_s08() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="llm_s08_token_embedding_gather", name="Vocab Token Embedding Lookup", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_{r}x{c}_{dt.value}",
            description="大词表 (V=151936) 输入词元嵌入向量收集",
            batch_queries=r, bag_len=1, emb_dim=c, num_rows_or_bins=151936, dtype=dt,
            hot_collision_ratio=0.35 if (i % 2 == 0) else 0.0,
        )
        for i, (r, c, dt, _) in enumerate(_NORM_20)
    ]


def _gen_llm_s09() -> List[KernelSpec]:
    return [
        make_norm_or_softmax_spec(
            op_id="llm_s09_alibi_causal_softmax", name="ALiBi Causal Row Softmax", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_{r}x{c}_{dt.value}",
            description="带线性位置偏置与因果掩码的行归约在线 Softmax", rows=r, cols=c, dtype=dt,
            is_softmax=True, has_alibi_causal=True,
        )
        for i, (r, c, dt, _) in enumerate(_NORM_20)
    ]


def _gen_llm_s10() -> List[KernelSpec]:
    return [
        make_norm_or_softmax_spec(
            op_id="llm_s10_per_token_absmax_quant_int8", name="Per-Token Dynamic Absmax INT8 Quant", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_{r}x{c}_{dt.value}",
            description="逐 Token 求绝对值最大归约并在线缩放量化输出 1B INT8 与 FP32 Scale",
            rows=r, cols=c, dtype=dt, is_absmax_quant_int8=True, alignment_bytes=al,
        )
        for i, (r, c, dt, al) in enumerate(_NORM_20)
    ]


# ==================== 中等难度 10 个 (llm_m01 ~ llm_m10) ====================

def _gen_llm_m01() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="llm_m01_w8a16_dequant_gemm", name="W8A16 Weight-Only Online Dequant GEMM", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.MEDIUM, config_id=f"cfg{i:02d}_{m}x{n}x{k}_{dt.value}",
            description="INT8 权重片上加载在线反量化融合半精度 MMA 矩阵乘",
            m=m, n=n, k=k, act_dtype=DType.BF16 if dt == DType.FP32 else dt, weight_dtype=DType.INT8,
        )
        for i, (m, n, k, dt, _) in enumerate(_GEMM_20)
    ]


def _gen_llm_m02() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="llm_m02_w4a16_group_dequant_gemm", name="W4A16 Group-128 Dequant GEMM", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.MEDIUM, config_id=f"cfg{i:02d}_{m}x{n}x{k}_{dt.value}",
            description="AWQ/GPTQ 4-bit 分组解包缩放融合半精度矩阵乘",
            m=m, n=n, k=k, act_dtype=DType.FP16 if dt != DType.BF16 else DType.BF16, weight_dtype=DType.INT4,
        )
        for i, (m, n, k, dt, _) in enumerate(_GEMM_20)
    ]


def _gen_llm_m03() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="llm_m03_fp8_weight_sim_gemm", name="FP8-E4M3 Software-Dequant BF16 GEMM", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.MEDIUM, config_id=f"cfg{i:02d}_{m}x{n}x{k}",
            description="C550 无原生 FP8 MMA 下 E4M3 权重片上压缩驻留 + 寄存器 CVT 转 BF16 矩阵乘",
            m=m, n=n, k=k, act_dtype=DType.BF16, weight_dtype=DType.FP8_E4M3,
        )
        for i, (m, n, k, _, _) in enumerate(_GEMM_20)
    ]


def _gen_llm_m04() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="llm_m04_gqa_paged_decode_attn", name="Paged GQA Single-Step Decode Attention", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.MEDIUM, config_id=f"cfg{i:02d}_B{b}_Skv{skv}_{dt.value}",
            description="分页 KV 池单步解码 GQA 注意力（含 Split-KV 与二阶段 LSE 合并）",
            batch=max(1, b), h_q=hq, h_kv=hkv, s_q=1, s_kv=max(512, skv), head_dim=128, q_dtype=dt, is_paged=True,
        )
        for i, (b, hq, hkv, _, skv, dt) in enumerate(_ATTN_20)
    ]


def _gen_llm_m05() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="llm_m05_flash_attn_prefill_causal", name="Causal FlashAttention-2 Prefill", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.MEDIUM, config_id=f"cfg{i:02d}_B{b}_S{max(128, skv)}_{dt.value}",
            description="Prefill 因果掩码在线重缩放融合注意力（对比显式物化 DAG）",
            batch=max(1, min(b, 4)), h_q=hq, h_kv=hkv, s_q=max(128, min(4096, skv)), s_kv=max(128, min(4096, skv)),
            head_dim=128, q_dtype=dt, is_causal=True, include_explicit_dag=True,
        )
        for i, (b, hq, hkv, _, skv, dt) in enumerate(_ATTN_20)
    ]


def _gen_llm_m06() -> List[KernelSpec]:
    return [
        make_router_or_sampling_spec(
            op_id="llm_m06_moe_topk_softmax_gate", name="MoE Router Softmax + TopK Gate", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.MEDIUM, config_id=f"cfg{i:02d}_T{r}_E{e}_{dt.value}",
            description="MoE 专家路由门控概率 Softmax、Top-K 筛选重归一化与专家槽位原子计数",
            rows=r, vocab_or_experts=e, dtype=dt, is_moe_router=True, topk_val=min(8, max(2, e // 8)),
        )
        for i, ((r, _, dt, _), e) in enumerate(zip(_NORM_20, [8, 16, 32, 64, 128, 256] * 4))
    ]


def _gen_llm_m07() -> List[KernelSpec]:
    return [
        make_router_or_sampling_spec(
            op_id="llm_m07_topk_topp_radix_sampling", name="Logits Top-K / Top-P Nucleus Sampling", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.MEDIUM, config_id=f"cfg{i:02d}_B{max(1, r//16)}_V{v}_{dt.value}",
            description="大词表温度缩放、在线概率统计与基数桶前缀和截断核采样",
            rows=max(1, min(128, r)), vocab_or_experts=v, dtype=dt, is_moe_router=False,
        )
        for i, ((r, _, dt, _), v) in enumerate(zip(_NORM_20, [32000, 64000, 128256, 151936] * 5))
    ]


def _gen_llm_m08() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="llm_m08_mla_latent_up_proj", name="MLA Compressed KV Latent Up-Projection", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.MEDIUM, config_id=f"cfg{i:02d}_M{m}_K512_{dt.value}",
            description="DeepSeek MLA 低秩压缩潜向量 c_KV (512维) 上投影恢复多头 K/V",
            m=m, n=4096, k=512, act_dtype=dt,
        )
        for i, (m, _, _, dt, _) in enumerate(_GEMM_20)
    ]


def _gen_llm_m09() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="llm_m09_linear_bias_gelu_epilogue", name="Fused GEMM + Bias + GELU + Residual", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.MEDIUM, config_id=f"cfg{i:02d}_{m}x{n}x{k}_{dt.value}",
            description="稠密投影融合偏置激活与残差回加（2R1W Epilogue）",
            m=m, n=n, k=k, act_dtype=dt, epilogue_ops={"sfu_tanh": 1.0, "vfma_f32": 4.0},
            has_bias=True, has_residual_epilogue=True,
        )
        for i, (m, n, k, dt, _) in enumerate(_GEMM_20)
    ]


def _gen_llm_m10() -> List[KernelSpec]:
    return [
        make_distributed_comm_compute_spec(
            op_id="llm_m10_tp_allreduce_rmsnorm", name="TP AllReduce + Fused Residual RMSNorm", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.MEDIUM, config_id=f"cfg{i:02d}_TP{w}_M{r}x{c}_{dt.value}",
            description="单机 MetaXLink 张量并行 AllReduce 与层前残差 RMSNorm 衔接及微批流水重叠",
            m=max(16, r), n=c, k=c, dtype=dt, world_size=w, comm_primitive="allreduce",
            comm_bytes=float(max(16, r) * c * dt.bytes_exact),
            compute_flavor="residual_rmsnorm",
        )
        for i, ((r, c, dt, _), w) in enumerate(zip(_NORM_20, [2, 4, 8, 4] * 5))
    ]


# ==================== 复杂难度 10 个 (llm_c01 ~ llm_c10) ====================

def _gen_llm_c01() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="llm_c01_spec_tree_paged_fp8_gqa", name="Speculative Tree RoPE + Paged FP8-KV GQA", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.COMPLEX, config_id=f"cfg{i:02d}_B{max(1,b)}_Tree{max(8, min(32, sq*16))}_Skv{max(2048, skv)}",
            description="树状推测解码定制 7 段融合核：在线精确 RoPE + 二级页表 + E4M3 KV 原样进 32KiB BSM + 树掩码 GQA + Split-KV 合并",
            batch=max(1, min(8, b)), h_q=32, h_kv=4, s_q=16 if i % 2 == 0 else 32, s_kv=max(2048, skv),
            head_dim=128, q_dtype=DType.BF16 if dt != DType.FP16 else DType.FP16, kv_dtype=DType.FP8_E4M3,
            is_paged=True, has_fused_rope=True,
        )
        for i, (b, _, _, sq, skv, dt) in enumerate(_ATTN_20)
    ]


def _gen_llm_c02() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="llm_c02_moe_grouped_gemm_swiglu", name="Skewed MoE Grouped-GEMM + Fused SwiGLU", domain=Domain.LLM_INFERENCE,
            difficulty=Difficulty.COMPLEX, config_id=f"cfg{i:02d}_E8_M{max(32, m)}_{dt.value}",
            description="变长偏斜专家分组矩阵乘 (Gate+Up 双路投影) 融合片上半宽 SwiGLU 门控激活写出",
            m=max(32, min(1024, m)), n=3072, k=4096, act_dtype=dt if dt != DType.FP32 else DType.BF16,
            batch_or_groups=8, is_gated_swiglu_epilogue=True, skew_ratio=1.35 if (i % 2 == 0) else 1.80,
        )
        for i, (m, _, _, dt, _) in enumerate(_GEMM_20)
    ]


def _gen_llm_c03() -> List[KernelSpec]:
    return [
        make_distributed_comm_compute_spec(
            op_id="llm_c03_moe_ep_hybrid_dispatch_combine", name="Multi-Node Hybrid EP Dispatch + GroupedGEMM + Combine",
            domain=Domain.LLM_INFERENCE, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_EP{ep}_T{max(64, m//2)}",
            description="跨节点 (8/16/24卡) MetaXLink + RoCE 单边 Finegrained Dispatch + 按专家组切分流水 GroupedGEMM + 行独占 Combine",
            m=max(64, min(1024, m)), n=3072, k=4096, dtype=DType.BF16 if dt != DType.FP16 else DType.FP16,
            world_size=ep, comm_primitive="roce_write" if ep >= 8 else "alltoall",
            comm_bytes=float(max(64, min(1024, m)) * 4096 * 2.0), has_combine_stage=True,
            requires_rdma_poll=(ep >= 8), local_experts=8, skew_ratio=1.30,
        )
        for i, ((m, _, _, dt, _), ep) in enumerate(zip(_GEMM_20, [4, 8, 16, 24] * 5))
    ]


def _gen_llm_c04() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="llm_c04_chunked_prefill_mixed_paged_attn", name="Mixed Chunked-Prefill & Decode Jagged Paged Attention",
            domain=Domain.LLM_INFERENCE, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{b}_Sq{max(32, sq*32)}_Skv{max(1024, skv)}",
            description="Continuous Batching 混批变长 Chunked Prefill 与 Decode 统一分页注意力（含同步域负载偏斜）",
            batch=max(2, min(16, b)), h_q=hq, h_kv=hkv, s_q=max(32, min(512, sq * 32)), s_kv=max(1024, skv),
            head_dim=128, q_dtype=dt, is_causal=True, is_paged=True, skew_ratio=1.45,
        )
        for i, (b, hq, hkv, sq, skv, dt) in enumerate(_ATTN_20)
    ]


def _gen_llm_c05() -> List[KernelSpec]:
    return [
        make_mamba2_ssd_chunk_scan_spec(
            op_id="llm_c05_mamba2_ssd_chunk_scan", name="Mamba-2 SSD Intra-Chunk MMA + State Decay Scan",
            domain=Domain.LLM_INFERENCE, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_Chunks{max(4, min(64, r))}_{dt.value}",
            description="状态空间对偶 (SSD) 块内对角 MMA + 跨块指数衰减串行状态递推扫描 + 状态至输出投影三阶段核",
            num_chunks=max(4, min(64, r)), chunk_len=256, n_heads=16, head_dim=64, state_dim=128, dtype=dt,
        )
        for i, (r, _, dt, _) in enumerate(_NORM_20)
    ]


def _gen_llm_c06() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="llm_c06_mla_absorbed_paged_decode", name="DeepSeek Absorbed MLA (D=512+64) Paged Decode",
            domain=Domain.LLM_INFERENCE, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{max(1,b)}_Skv{max(1024,skv)}_{dt.value}",
            description="矩阵吸收态 MLA 超宽非对称头维 (512 潜向量 + 64 解耦 RoPE) 共享 c_KV 分页解码",
            batch=max(1, min(32, b)), h_q=64, h_kv=1, s_q=1, s_kv=max(1024, skv),
            head_dim=512, extra_rope_dim=64, q_dtype=dt, is_paged=True, has_fused_rope=True,
        )
        for i, (b, _, _, _, skv, dt) in enumerate(_ATTN_20)
    ]


def _gen_llm_c07() -> List[KernelSpec]:
    return [
        make_chunked_vocab_logprob_entropy_spec(
            op_id="llm_c07_chunked_vocab_logprob_entropy", name="Fused Large-Vocab (152K) Tiled Linear + LogProb & Entropy",
            domain=Domain.LLM_INFERENCE, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_N{max(32, min(4096, m))}_V151936_{dt.value}",
            description="免物化 [N, 151936] 巨型 Logits 显存张量，词表 8 分块投影融合二阶段跨块 LSE 与香农熵合并",
            num_tokens=max(32, min(4096, m)), hidden_dim=2560, vocab_size=151936, num_vocab_chunks=8, dtype=dt,
        )
        for i, (m, _, _, dt, _) in enumerate(_GEMM_20)
    ]


def _gen_llm_c08() -> List[KernelSpec]:
    return [
        make_distributed_comm_compute_spec(
            op_id="llm_c08_tp_gemm_reducescatter_overlap", name="Sequence-Parallel GEMM + MetaXLink ReduceScatter Overlap",
            domain=Domain.LLM_INFERENCE, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_TP{tp}_M{max(256, m)}_{dt.value}",
            description="序列并行输出投影 GEMM 与机内 MetaXLink ReduceScatter 分块流水并发（计入并发拉伸系数）",
            m=max(256, m), n=4096, k=11008 // tp, dtype=DType.BF16 if dt == DType.FP32 else dt,
            world_size=tp, comm_primitive="reducescatter", comm_bytes=float(max(256, m) * 4096 * 2.0),
            comm_after_compute=True,
        )
        for i, ((m, _, _, dt, _), tp) in enumerate(zip(_GEMM_20, [2, 4, 8, 4] * 5))
    ]


def _gen_llm_c09() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="llm_c09_prefix_radix_kv_tree_gather_attn", name="Radix-Tree Shared System-Prompt KV Attention",
            domain=Domain.LLM_INFERENCE, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{max(4,b)}_Skv{max(2048,skv)}_{dt.value}",
            description="SGLang 风格多请求批次折叠共享系统提示词前缀 KV + 请求私有分页后缀 KV + 二阶段精确 LSE 合并",
            batch=max(4, min(32, b * 2)), h_q=hq, h_kv=hkv, s_q=max(1, sq), s_kv=max(2048, skv),
            head_dim=128, q_dtype=dt, is_paged=True, shared_prefix_ratio=0.75,
        )
        for i, (b, hq, hkv, sq, skv, dt) in enumerate(_ATTN_20)
    ]


def _gen_llm_c10() -> List[KernelSpec]:
    return [
        make_distributed_comm_compute_spec(
            op_id="llm_c10_ring_context_parallel_flash_attn", name="Long-Context (32K-128K) Ring P2P Overlapped FlashAttention",
            domain=Domain.LLM_INFERENCE, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_CP{cp}_S{s_tot}_{dt.value}",
            description="超长上下文跨卡/跨机 Ring Attention：双向 P2P/RoCE KV 块传递与本地在线重缩放 FlashAttention 乒乓重叠",
            m=s_tot // cp, n=4096, k=128, dtype=DType.BF16 if dt == DType.FP32 else dt,
            world_size=cp, comm_primitive="p2p_bidir" if cp <= 8 else "roce_write",
            comm_bytes=float((s_tot // cp) * max(1, min(cp, 8) - 1) * 8 * 128 * 2.0 * 2.0),
            compute_flavor="flash_attn",
            requires_rdma_poll=(cp > 8),
        )
        for i, ((_, _, _, _, _, dt), (cp, s_tot)) in enumerate(
            zip(_ATTN_20, [(4, 32768), (8, 65536), (8, 131072), (24, 196608)] * 5)
        )
    ]


LLM_OPERATOR_GENERATORS: List[Tuple[str, str, Difficulty, Callable[[], List[KernelSpec]]]] = [
    ("llm_s01_rmsnorm", "LLM RMSNorm", Difficulty.SIMPLE, _gen_llm_s01),
    ("llm_s02_fused_add_rmsnorm", "Fused Residual Add + RMSNorm", Difficulty.SIMPLE, _gen_llm_s02),
    ("llm_s03_swiglu", "SwiGLU Activation", Difficulty.SIMPLE, _gen_llm_s03),
    ("llm_s04_geglu", "GeGLU Tanh Activation", Difficulty.SIMPLE, _gen_llm_s04),
    ("llm_s05_rope_interleaved", "Rotary Position Embedding (RoPE)", Difficulty.SIMPLE, _gen_llm_s05),
    ("llm_s06_qkv_fused_gemm", "Fused QKV Projection GEMM", Difficulty.SIMPLE, _gen_llm_s06),
    ("llm_s07_kv_cache_append_paged", "Paged KV Cache Slot Append", Difficulty.SIMPLE, _gen_llm_s07),
    ("llm_s08_token_embedding_gather", "Vocab Token Embedding Lookup", Difficulty.SIMPLE, _gen_llm_s08),
    ("llm_s09_alibi_causal_softmax", "ALiBi Causal Row Softmax", Difficulty.SIMPLE, _gen_llm_s09),
    ("llm_s10_per_token_absmax_quant_int8", "Per-Token Dynamic Absmax INT8 Quant", Difficulty.SIMPLE, _gen_llm_s10),
    ("llm_m01_w8a16_dequant_gemm", "W8A16 Weight-Only Online Dequant GEMM", Difficulty.MEDIUM, _gen_llm_m01),
    ("llm_m02_w4a16_group_dequant_gemm", "W4A16 Group-128 Dequant GEMM", Difficulty.MEDIUM, _gen_llm_m02),
    ("llm_m03_fp8_weight_sim_gemm", "FP8-E4M3 Software-Dequant BF16 GEMM", Difficulty.MEDIUM, _gen_llm_m03),
    ("llm_m04_gqa_paged_decode_attn", "Paged GQA Single-Step Decode Attention", Difficulty.MEDIUM, _gen_llm_m04),
    ("llm_m05_flash_attn_prefill_causal", "Causal FlashAttention-2 Prefill", Difficulty.MEDIUM, _gen_llm_m05),
    ("llm_m06_moe_topk_softmax_gate", "MoE Router Softmax + TopK Gate", Difficulty.MEDIUM, _gen_llm_m06),
    ("llm_m07_topk_topp_radix_sampling", "Logits Top-K / Top-P Nucleus Sampling", Difficulty.MEDIUM, _gen_llm_m07),
    ("llm_m08_mla_latent_up_proj", "MLA Compressed KV Latent Up-Projection", Difficulty.MEDIUM, _gen_llm_m08),
    ("llm_m09_linear_bias_gelu_epilogue", "Fused GEMM + Bias + GELU + Residual", Difficulty.MEDIUM, _gen_llm_m09),
    ("llm_m10_tp_allreduce_rmsnorm", "TP AllReduce + Fused Residual RMSNorm", Difficulty.MEDIUM, _gen_llm_m10),
    ("llm_c01_spec_tree_paged_fp8_gqa", "Speculative Tree RoPE + Paged FP8-KV GQA", Difficulty.COMPLEX, _gen_llm_c01),
    ("llm_c02_moe_grouped_gemm_swiglu", "Skewed MoE Grouped-GEMM + Fused SwiGLU", Difficulty.COMPLEX, _gen_llm_c02),
    ("llm_c03_moe_ep_hybrid_dispatch_combine", "Multi-Node Hybrid EP Dispatch + GroupedGEMM + Combine", Difficulty.COMPLEX, _gen_llm_c03),
    ("llm_c04_chunked_prefill_mixed_paged_attn", "Mixed Chunked-Prefill & Decode Jagged Paged Attention", Difficulty.COMPLEX, _gen_llm_c04),
    ("llm_c05_mamba2_ssd_chunk_scan", "Mamba-2 SSD Intra-Chunk MMA + State Decay Scan", Difficulty.COMPLEX, _gen_llm_c05),
    ("llm_c06_mla_absorbed_paged_decode", "DeepSeek Absorbed MLA (D=512+64) Paged Decode", Difficulty.COMPLEX, _gen_llm_c06),
    ("llm_c07_chunked_vocab_logprob_entropy", "Fused Large-Vocab (152K) Tiled Linear + LogProb & Entropy", Difficulty.COMPLEX, _gen_llm_c07),
    ("llm_c08_tp_gemm_reducescatter_overlap", "Sequence-Parallel GEMM + MetaXLink ReduceScatter Overlap", Difficulty.COMPLEX, _gen_llm_c08),
    ("llm_c09_prefix_radix_kv_tree_gather_attn", "Radix-Tree Shared System-Prompt KV Attention", Difficulty.COMPLEX, _gen_llm_c09),
    ("llm_c10_ring_context_parallel_flash_attn", "Long-Context (32K-128K) Ring P2P Overlapped FlashAttention", Difficulty.COMPLEX, _gen_llm_c10),
]
