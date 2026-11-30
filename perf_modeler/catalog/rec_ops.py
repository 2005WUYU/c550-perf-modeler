"""领域二：搜索与推荐 (Search & Recommendation) 30 算子 × 20 配置 = 600 个标准测试集定义。

严格包含：
- 简单难度 (10 个): rec_s01 ~ rec_s10
- 中等难度 (10 个): rec_m01 ~ rec_m10
- 复杂难度 (10 个): rec_c01 ~ rec_c10
"""

from typing import Callable, List, Tuple

from ..schemas.kernel_schema import KernelSpec
from ..schemas.types import Difficulty, Domain, DType
from .templates import (
    make_attention_spec,
    make_distributed_comm_compute_spec,
    make_elementwise_or_rope_spec,
    make_gather_scatter_or_emb_spec,
    make_gemm_or_quant_gemm_spec,
    make_mmoe_or_ple_experts_spec,
    make_norm_or_softmax_spec,
    make_senet_squeeze_excitation_spec,
    make_sequential_scan_or_raster_spec,
    make_two_stage_lowrank_or_lora_spec,
)

# 搜推典型 (batch_size, feature_dim, bag_or_seq_len, dtype, hot_ratio) 20 组网格
_REC_GRID_20: List[Tuple[int, int, int, DType, float]] = [
    (32, 64, 8, DType.FP32, 0.0), (64, 64, 16, DType.FP16, 0.25),
    (128, 128, 16, DType.BF16, 0.0), (256, 64, 32, DType.FP16, 0.35),
    (256, 128, 32, DType.FP32, 0.0), (512, 64, 50, DType.BF16, 0.50),
    (512, 128, 64, DType.FP16, 0.0), (1024, 32, 20, DType.FP16, 0.25),
    (1024, 64, 50, DType.BF16, 0.80), (1024, 128, 100, DType.FP16, 0.35),
    (2048, 64, 32, DType.BF16, 0.0), (2048, 128, 64, DType.FP16, 0.50),
    (2048, 256, 32, DType.FP32, 0.25), (4096, 64, 50, DType.FP16, 0.90),
    (4096, 128, 64, DType.BF16, 0.35), (4096, 256, 16, DType.FP16, 0.0),
    (8192, 64, 32, DType.BF16, 0.50), (8192, 128, 50, DType.FP16, 0.95),
    (16384, 64, 16, DType.FP16, 0.25), (16384, 128, 32, DType.BF16, 0.85),
]


# ==================== 简单难度 10 个 (rec_s01 ~ rec_s10) ====================

def _gen_rec_s01() -> List[KernelSpec]:
    return [
        make_elementwise_or_rope_spec(
            op_id="rec_s01_dense_log1p_clip_norm", name="Dense Feature Log1p + Clip + Z-Norm", domain=Domain.SEARCH_REC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}xD{d*4}_{dt.value}",
            description="连续稠密特征重尾对数压缩 sign(x)*log1p(|x|) 与截断标准化融合",
            total_elems=b * d * 4, dtype=dt, num_inputs=1, num_outputs=1, op_mix={"sfu_log2": 1.0, "vfma_f32": 3.0},
        )
        for i, (b, d, _, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_s02() -> List[KernelSpec]:
    return [
        make_norm_or_softmax_spec(
            op_id="rec_s02_layernorm_affine", name="Feature Tower LayerNorm", domain=Domain.SEARCH_REC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}xD{d*8}_{dt.value}",
            description="均值与方差双统计量仿射变换特征塔 LayerNorm (含 Gamma 与 Beta)",
            rows=b, cols=d * 8, dtype=dt, two_stats=True, has_beta=True,
        )
        for i, (b, d, _, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_s03() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="rec_s03_embedding_bag_sum_fixed", name="Fixed Multi-Hot EmbeddingBag Sum", domain=Domain.SEARCH_REC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}_L{l}_D{d}_hot{int(hot*100)}",
            description="定长 Multi-Hot 稀疏 ID 查表求和池化（覆盖均匀与热词缓存加速场景）",
            batch_queries=b, bag_len=l, emb_dim=d, num_rows_or_bins=1000000, dtype=dt,
            hot_collision_ratio=hot, sector_factor=1.0 if d * dt.bytes_exact >= 128 else 2.0,
        )
        for i, (b, d, l, dt, hot) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_s04() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="rec_s04_mlp_relu_linear", name="Ranking MLP Linear + ReLU", domain=Domain.SEARCH_REC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}_D{d*8}_{dt.value}",
            description="精排底塔/顶塔全连接层融合偏置与 ReLU 激活",
            m=b, n=d * 8, k=d * 8, act_dtype=dt, epilogue_ops={"valu_f32": 2.0}, has_bias=True,
        )
        for i, (b, d, _, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_s05() -> List[KernelSpec]:
    return [
        make_elementwise_or_rope_spec(
            op_id="rec_s05_dice_adaptive_activation", name="DIN Dice Adaptive Activation", domain=Domain.SEARCH_REC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}xD{d*4}_{dt.value}",
            description="DIN 数据自适应 Sigmoid 门控激活函数 Dice",
            total_elems=b * d * 4, dtype=dt, num_inputs=2, num_outputs=1,
            op_mix={"sfu_exp2": 1.0, "sfu_rcp": 1.0, "vfma_f32": 4.0},
        )
        for i, (b, d, _, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_s06() -> List[KernelSpec]:
    return [
        make_norm_or_softmax_spec(
            op_id="rec_s06_cosine_similarity_batch", name="User-Item Batch Cosine Similarity", domain=Domain.SEARCH_REC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}xD{d*2}_{dt.value}",
            description="双塔用户与候选物料向量单遍 L2 模长与点积归约打分输出标量分数 [B]",
            rows=b, cols=d * 2, dtype=dt, is_single_pass_cosine=True,
        )
        for i, (b, d, _, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_s07() -> List[KernelSpec]:
    return [
        make_elementwise_or_rope_spec(
            op_id="rec_s07_feature_bucketize_binning", name="Continuous Feature Binary-Search Bucketize",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.SIMPLE,
            config_id=f"cfg{i:02d}_B{b}xF{l*8}_{dt.value}",
            description="连续统计特征在 128 档常驻分位边界表上的二分查找离散化输出 INT32 分桶号",
            total_elems=b * l * 8, dtype=dt, output_dtype=DType.INT32,
            num_inputs=1, num_outputs=1, op_mix={"ialu_u32": 14.0, "valu_f32": 7.0},
            aux_table_shape=(128,), aux_table_dtype=DType.FP32, aux_table_name="BucketBoundaries",
        )
        for i, (b, _, l, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_s08() -> List[KernelSpec]:
    return [
        make_elementwise_or_rope_spec(
            op_id="rec_s08_pairwise_bpr_bce_loss", name="Multi-Task Sigmoid + BCE/BPR Loss", domain=Domain.SEARCH_REC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}xT8_{dt.value}",
            description="多目标点击/转化/完播率 Sigmoid 概率与二元交叉熵融合计算",
            total_elems=b * 32, dtype=dt, num_inputs=2, num_outputs=1,
            op_mix={"sfu_exp2": 1.0, "sfu_log2": 1.0, "vfma_f32": 4.0},
        )
        for i, (b, _, _, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_s09() -> List[KernelSpec]:
    return [
        make_elementwise_or_rope_spec(
            op_id="rec_s09_hash_trick_modulo_remapping", name="64-bit MurmurHash Feature ID Remapping",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.SIMPLE,
            config_id=f"cfg{i:02d}_N{b*l*4}_int64",
            description="高基数交叉特征 64 位整数位混洗哈希与质数取模槽位重映射",
            total_elems=b * l * 4, dtype=DType.INT64, output_dtype=DType.INT64,
            num_inputs=1, num_outputs=1, op_mix={"imad_u32": 6.0, "ialu_u32": 12.0},
        )
        for i, (b, _, l, _, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_s10() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="rec_s10_weighted_scatter_histogram", name="Weighted Feature Frequency Histogram", domain=Domain.SEARCH_REC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_N{b*l}_bins{bins}_hot{int(hot*100)}",
            description="曝光点击频次加权直方图统计（自动在全局直写与片上 Shared 私有表之间随热点切换）",
            batch_queries=b * l, bag_len=1, emb_dim=1, num_rows_or_bins=bins, dtype=DType.UINT32,
            is_backward_scatter=True, hot_collision_ratio=hot, hot_buckets=1,
        )
        for i, ((b, _, l, _, hot), bins) in enumerate(zip(_REC_GRID_20, [256, 512, 1024, 4096] * 5))
    ]


# ==================== 中等难度 10 个 (rec_m01 ~ rec_m10) ====================

def _gen_rec_m01() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="rec_m01_jagged_csr_embedding_pool_weighted", name="Jagged CSR Variable-Length Weighted Pooling",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_L{l}_D{d}_{dt.value}",
            description="变长用户行为序列 CSR 偏移寻址加权池化（读取 Offsets 与 SampleWeights，计入序列偏斜比）",
            batch_queries=b, bag_len=l, emb_dim=d, num_rows_or_bins=2000000, dtype=dt,
            is_jagged_weighted=True, hot_collision_ratio=hot, skew_ratio=1.85 if (i % 2 == 1) else 1.20,
        )
        for i, (b, d, l, dt, hot) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_m02() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="rec_m02_dlrm_dot_interaction_tril", name="DLRM Pairwise Feature Dot Interaction",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_F{max(16, min(64, l))}_D{d}_{dt.value}",
            description="DLRM 多特征域两两内积交互并融合下三角非冗余交叉向量压缩写出",
            m=max(16, min(64, l)), n=max(16, min(64, l)), k=d, act_dtype=dt, batch_or_groups=b,
            has_tril_pack_epilogue=True,
        )
        for i, (b, d, l, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_m03() -> List[KernelSpec]:
    return [
        make_two_stage_lowrank_or_lora_spec(
            op_id="rec_m03_dcnv2_cross_layer_lowrank", name="DCN-v2 Low-Rank Feature Cross Layer",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_D{d*8}_R{d}_{dt.value}",
            description="两阶段低秩显式高阶交叉层 X_0 * (U(V^T X_l) + b) + X_l 融合核",
            m=b, d_in=d * 8, rank_r=d, d_out=d * 8, dtype=dt, is_dcnv2_cross=True,
        )
        for i, (b, d, _, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_m04() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="rec_m04_din_target_attention", name="DIN Target-Item Behavior Sequence Attention",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_L{max(32, l*2)}_D{d}_{dt.value}",
            description="候选商品对历史行为序列的激活单元目标注意力加权池化",
            batch=b, h_q=4, h_kv=4, s_q=1, s_kv=max(32, l * 2), head_dim=d, q_dtype=dt, skew_ratio=1.35,
        )
        for i, (b, d, l, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_m05() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="rec_m05_int4_quantized_embedding_gather", name="INT4/INT8 Quantized Embedding Dequant Gather",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_L{l}_D{d}_{'int4' if i%2==0 else 'int8'}",
            description="超大稀疏表 4-bit/8-bit 压缩嵌入在线逐行反量化与池化",
            batch_queries=b, bag_len=l, emb_dim=d, num_rows_or_bins=5000000,
            dtype=DType.INT4 if (i % 2 == 0) else DType.INT8, hot_collision_ratio=hot,
        )
        for i, (b, d, l, _, hot) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_m06() -> List[KernelSpec]:
    return [
        make_senet_squeeze_excitation_spec(
            op_id="rec_m06_senet_field_squeeze_excitation", name="FiBiNET SENet Field Squeeze-and-Excitation",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_F64xD{d}_{dt.value}",
            description="特征域均值挤压池化 + 两层瓶颈门控激励 + 特征域动态门控重加权三阶段融合",
            batch=b, num_fields=64, emb_dim=d, dtype=dt,
        )
        for i, (b, d, _, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_m07() -> List[KernelSpec]:
    return [
        make_mmoe_or_ple_experts_spec(
            op_id="rec_m07_mmoe_multi_gate_expert_mix", name="MMoE Multi-Task Batched Expert GEMM + Gate Combine",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_E8_D{d*4}_{dt.value}",
            description="多任务多专家网络批量矩阵乘、多任务门控路由 Softmax 与专家加权组合三阶段核",
            batch=b, d_in=d * 4, d_out=d * 4, num_experts=8, num_tasks=4, dtype=dt, is_ple_cgc=False,
        )
        for i, (b, d, _, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_m08() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="rec_m08_csr_spmm_feature_graph", name="User-Item Bipartite CSR SpMM (FP32 Mul+Acc)",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_Rows{b}_AvgDeg{l}_D{d}_{dt.value}",
            description="稀疏二部图卷积 CSR SpMM（读取边权重并强制乘积与累加双升 FP32 消除热点长行截断误差）",
            batch_queries=b, bag_len=l, emb_dim=d, num_rows_or_bins=max(1024, b * 4), dtype=dt,
            has_edge_weights=True, min_mul_dtype_override=DType.FP32,
            hot_collision_ratio=hot, skew_ratio=2.10 if hot > 0.4 else 1.25,
        )
        for i, (b, d, l, dt, hot) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_m09() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="rec_m09_batch_topk_ann_rerank", name="Two-Tower ANN Dot-Score + Bitonic Top-K",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{max(16, b//8)}_Cand8192_D{d}_{dt.value}",
            description="召回双塔批量内积检索融合块内双调排序 Top-64 截断输出",
            m=max(16, b // 8), n=8192, k=d, act_dtype=dt, epilogue_ops={"valu_f32": 6.0}, topk_epilogue_k=64,
        )
        for i, (b, d, _, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_m10() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="rec_m10_adam_sparse_rowwise_update", name="Online Learning Sparse Embedding Row-Wise Adam",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_L{l}_D{d}_hot{int(hot*100)}",
            description="实时流式训练稀疏嵌入梯度去重聚合与行级一二阶矩 Adam 参数原地更新",
            batch_queries=b, bag_len=l, emb_dim=d, num_rows_or_bins=65536, dtype=dt,
            is_backward_scatter=True, include_bucket_free_atomic_dag=True, is_sparse_adam=True,
            hot_collision_ratio=hot, hot_buckets=8,
        )
        for i, (b, d, l, dt, hot) in enumerate(_REC_GRID_20)
    ]


# ==================== 复杂难度 10 个 (rec_c01 ~ rec_c10) ====================

def _gen_rec_c01() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="rec_c01_tbe_multi_table_jagged_lookup", name="Fused Multi-Table Batched Embedding (TBE) Jagged Lookup",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_T32_B{b}_L{l}_D{d}_{dt.value}",
            description="单核融合 32 张异构特征表的变长 Jagged 查表池化与输出拼接",
            batch_queries=b * 32, bag_len=max(4, l // 2), emb_dim=d, num_rows_or_bins=4000000, dtype=dt,
            is_jagged_weighted=True, hot_collision_ratio=hot, skew_ratio=1.55,
        )
        for i, (b, d, l, dt, hot) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_c02() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="rec_c02_tbe_backward_grad_scatter_dedup", name="Fused TBE Backward Zipf Gradient Dedup & Scatter",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{b}_L{l}_D{d}_hot{int(max(0.35, hot)*100)}",
            description="高偏斜热词稀疏反向传播：横向竞标按查询原子直写 DAG_1 与基数分桶行独占累加 DAG_2",
            batch_queries=b * 8, bag_len=l, emb_dim=d, num_rows_or_bins=32768, dtype=dt,
            is_backward_scatter=True, include_bucket_free_atomic_dag=True,
            hot_collision_ratio=max(0.35, hot), hot_buckets=4, require_determinism=(i % 3 == 0),
        )
        for i, (b, d, l, dt, hot) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_c03() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="rec_c03_hstu_jagged_rab_pointwise_attn", name="Generative Rec HSTU Jagged RAB Pointwise Attention",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{max(4, b//32)}_Seq{max(128, l*16)}_D{d}_{dt.value}",
            description="生成式推荐 HSTU 核心核：变长用户交互序列 + 相对时间位置偏置 RAB + SiLU 逐点激活聚合（免 Softmax 归一化）",
            batch=max(4, b // 32), h_q=8, h_kv=8, s_q=max(128, l * 16), s_kv=max(128, l * 16),
            head_dim=d, q_dtype=dt, is_causal=True, is_pointwise_silu_attn=True, skew_ratio=1.65,
        )
        for i, (b, d, l, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_c04() -> List[KernelSpec]:
    return [
        make_sequential_scan_or_raster_spec(
            op_id="rec_c04_dien_au_gru_sequential_scan", name="DIEN Attention-Updating GRU (AUGRU) Scan",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{b}_Steps{max(32, l*2)}_D{d}_{dt.value}",
            description="兴趣演化序列非结合门控循环步进扫描与注意力门重加权（含串行依赖链，硬拦截非法 Split-K）",
            batch_or_tiles=b, steps=max(32, l * 2), hidden_or_pix=d, dtype=dt,
            is_3dgs_raster=False, skew_ratio=1.25,
        )
        for i, (b, d, l, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_c05() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="rec_c05_gpu_cuckoo_dynamic_hashtable_lookup", name="GPU Dynamic Cuckoo/Linear-Probing HashTable Lookup",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_Q{b*l}_D{d}_{dt.value}",
            description="无静态重映射动态 GPU 哈希嵌入表：INT64 多跳键比对探测链 + 合并特征向量拉取",
            batch_queries=b * l, bag_len=2, emb_dim=d, num_rows_or_bins=2097152, dtype=dt,
            is_cuckoo_hashtable=True, hot_collision_ratio=hot, sector_factor=2.5,
        )
        for i, (b, d, l, dt, hot) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_c06() -> List[KernelSpec]:
    return [
        make_distributed_comm_compute_spec(
            op_id="rec_c06_sharded_emb_alltoall_jagged_permute", name="Multi-GPU Sharded Embedding AllToAllv + Local TBE",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_W{w}_B{b}_D{d}_{dt.value}",
            description="跨 8/24 卡模型并行稀疏嵌入：本地分片 TBE 查表 + MetaXLink/RoCE AllToAll 交换与稠密底塔重叠",
            m=b, n=d * 8, k=d * 4, dtype=dt if dt != DType.FP32 else DType.BF16,
            world_size=w, comm_primitive="alltoall" if w <= 8 else "roce_write",
            comm_bytes=float(b * 32 * d * dt.bytes_exact),
            compute_flavor="emb_mlp", requires_rdma_poll=(w > 8), skew_ratio=1.40,
        )
        for i, ((b, d, _, dt, _), w) in enumerate(zip(_REC_GRID_20, [4, 8, 8, 24] * 5))
    ]


def _gen_rec_c07() -> List[KernelSpec]:
    return [
        make_mmoe_or_ple_experts_spec(
            op_id="rec_c07_ple_cgc_hierarchical_experts", name="PLE Hierarchical Shared & Task-Specific Expert Bank",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{b}_E12_D{d*4}_{dt.value}",
            description="分层渐进萃取网络 (PLE CGC) 任务独占专家簇与共享专家簇联合矩阵乘、路由 Softmax 与任务门控组合三阶段核",
            batch=b, d_in=d * 4, d_out=d * 4, num_experts=12, num_tasks=4, dtype=dt, is_ple_cgc=True,
        )
        for i, (b, d, _, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_c08() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="rec_c08_sim_two_stage_lifelong_search_attn", name="SIM Lifelong History (L=10K) Subsequence Gather + Attention",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{max(8, b//16)}_TopK{max(64, l*4)}_D{d}_{dt.value}",
            description="超长生命周期行为序列 (10000+) Stage-1 GSU 子序列检索聚集融合 Stage-2 ESU 精细目标注意力",
            batch=max(8, b // 16), h_q=4, h_kv=4, s_q=4, s_kv=max(64, l * 4),
            head_dim=d, q_dtype=dt, is_paged=True, has_pre_lifelong_gather=True, skew_ratio=1.50,
        )
        for i, (b, d, l, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_c09() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="rec_c09_fibinet_bilinear_hadamard_cross", name="FiBiNET Field-Pairwise Bilinear + Hadamard Interaction",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{b}_Pairs64_D{d}_{dt.value}",
            description="多特征域双线性映射矩阵乘 v_i^T W_ij v_j 融合对端特征哈达玛乘积特征压缩",
            m=b, n=d, k=d, act_dtype=dt, batch_or_groups=32,
            epilogue_ops={"vfma_f32": 4.0}, has_residual_epilogue=True,
        )
        for i, (b, d, _, dt, _) in enumerate(_REC_GRID_20)
    ]


def _gen_rec_c10() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="rec_c10_hierarchical_beam_sid_decode", name="Generative Rec Semantic-ID Trie-Masked Beam Decode",
            domain=Domain.SEARCH_REC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{max(16, b//8)}_Beam16_Codebook4096_{dt.value}",
            description="RQ-VAE 语义 ID 生成式推荐：前缀树合法商品掩码 + 码本矩阵乘 + 束搜索 Top-16 扩展",
            m=max(16, b // 8) * 16, n=4096, k=d * 8, act_dtype=dt,
            epilogue_ops={"sfu_exp2": 1.0, "sfu_log2": 1.0, "valu_f32": 4.0},
            has_bias=True, has_trie_mask=True, topk_epilogue_k=16,
        )
        for i, (b, d, _, dt, _) in enumerate(_REC_GRID_20)
    ]


REC_OPERATOR_GENERATORS: List[Tuple[str, str, Difficulty, Callable[[], List[KernelSpec]]]] = [
    ("rec_s01_dense_log1p_clip_norm", "Dense Feature Log1p + Clip + Z-Norm", Difficulty.SIMPLE, _gen_rec_s01),
    ("rec_s02_layernorm_affine", "Feature Tower LayerNorm", Difficulty.SIMPLE, _gen_rec_s02),
    ("rec_s03_embedding_bag_sum_fixed", "Fixed Multi-Hot EmbeddingBag Sum", Difficulty.SIMPLE, _gen_rec_s03),
    ("rec_s04_mlp_relu_linear", "Ranking MLP Linear + ReLU", Difficulty.SIMPLE, _gen_rec_s04),
    ("rec_s05_dice_adaptive_activation", "DIN Dice Adaptive Activation", Difficulty.SIMPLE, _gen_rec_s05),
    ("rec_s06_cosine_similarity_batch", "User-Item Batch Cosine Similarity", Difficulty.SIMPLE, _gen_rec_s06),
    ("rec_s07_feature_bucketize_binning", "Continuous Feature Binary-Search Bucketize", Difficulty.SIMPLE, _gen_rec_s07),
    ("rec_s08_pairwise_bpr_bce_loss", "Multi-Task Sigmoid + BCE/BPR Loss", Difficulty.SIMPLE, _gen_rec_s08),
    ("rec_s09_hash_trick_modulo_remapping", "64-bit MurmurHash Feature ID Remapping", Difficulty.SIMPLE, _gen_rec_s09),
    ("rec_s10_weighted_scatter_histogram", "Weighted Feature Frequency Histogram", Difficulty.SIMPLE, _gen_rec_s10),
    ("rec_m01_jagged_csr_embedding_pool_weighted", "Jagged CSR Variable-Length Weighted Pooling", Difficulty.MEDIUM, _gen_rec_m01),
    ("rec_m02_dlrm_dot_interaction_tril", "DLRM Pairwise Feature Dot Interaction", Difficulty.MEDIUM, _gen_rec_m02),
    ("rec_m03_dcnv2_cross_layer_lowrank", "DCN-v2 Low-Rank Feature Cross Layer", Difficulty.MEDIUM, _gen_rec_m03),
    ("rec_m04_din_target_attention", "DIN Target-Item Behavior Sequence Attention", Difficulty.MEDIUM, _gen_rec_m04),
    ("rec_m05_int4_quantized_embedding_gather", "INT4/INT8 Quantized Embedding Dequant Gather", Difficulty.MEDIUM, _gen_rec_m05),
    ("rec_m06_senet_field_squeeze_excitation", "FiBiNET SENet Field Squeeze-and-Excitation", Difficulty.MEDIUM, _gen_rec_m06),
    ("rec_m07_mmoe_multi_gate_expert_mix", "MMoE Multi-Task Batched Expert GEMM + Gate Combine", Difficulty.MEDIUM, _gen_rec_m07),
    ("rec_m08_csr_spmm_feature_graph", "User-Item Bipartite CSR SpMM (FP32 Mul+Acc)", Difficulty.MEDIUM, _gen_rec_m08),
    ("rec_m09_batch_topk_ann_rerank", "Two-Tower ANN Dot-Score + Bitonic Top-K", Difficulty.MEDIUM, _gen_rec_m09),
    ("rec_m10_adam_sparse_rowwise_update", "Online Learning Sparse Embedding Row-Wise Adam", Difficulty.MEDIUM, _gen_rec_m10),
    ("rec_c01_tbe_multi_table_jagged_lookup", "Fused Multi-Table Batched Embedding (TBE) Jagged Lookup", Difficulty.COMPLEX, _gen_rec_c01),
    ("rec_c02_tbe_backward_grad_scatter_dedup", "Fused TBE Backward Zipf Gradient Dedup & Scatter", Difficulty.COMPLEX, _gen_rec_c02),
    ("rec_c03_hstu_jagged_rab_pointwise_attn", "Generative Rec HSTU Jagged RAB Pointwise Attention", Difficulty.COMPLEX, _gen_rec_c03),
    ("rec_c04_dien_au_gru_sequential_scan", "DIEN Attention-Updating GRU (AUGRU) Scan", Difficulty.COMPLEX, _gen_rec_c04),
    ("rec_c05_gpu_cuckoo_dynamic_hashtable_lookup", "GPU Dynamic Cuckoo/Linear-Probing HashTable Lookup", Difficulty.COMPLEX, _gen_rec_c05),
    ("rec_c06_sharded_emb_alltoall_jagged_permute", "Multi-GPU Sharded Embedding AllToAllv + Local TBE", Difficulty.COMPLEX, _gen_rec_c06),
    ("rec_c07_ple_cgc_hierarchical_experts", "PLE Hierarchical Shared & Task-Specific Expert Bank", Difficulty.COMPLEX, _gen_rec_c07),
    ("rec_c08_sim_two_stage_lifelong_search_attn", "SIM Lifelong History (L=10K) Subsequence Gather + Attention", Difficulty.COMPLEX, _gen_rec_c08),
    ("rec_c09_fibinet_bilinear_hadamard_cross", "FiBiNET Field-Pairwise Bilinear + Hadamard Interaction", Difficulty.COMPLEX, _gen_rec_c09),
    ("rec_c10_hierarchical_beam_sid_decode", "Generative Rec Semantic-ID Trie-Masked Beam Decode", Difficulty.COMPLEX, _gen_rec_c10),
]
