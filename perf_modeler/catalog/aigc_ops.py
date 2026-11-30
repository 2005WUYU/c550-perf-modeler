"""领域三：AIGC 图像/视频扩散与三维生成 (Diffusion / Video DiT / 3DGS) 30 算子 × 20 配置 = 600 个测试集定义。

严格包含：
- 简单难度 (10 个): aigc_s01 ~ aigc_s10
- 中等难度 (10 个): aigc_m01 ~ aigc_m10
- 复杂难度 (10 个): aigc_c01 ~ aigc_c10
"""

from typing import Callable, List, Tuple

from ..schemas.kernel_schema import KernelSpec
from ..schemas.types import Difficulty, Domain, DType, MemoryLayout, ValueDomain
from .templates import (
    make_attention_spec,
    make_conv_or_spatial_spec,
    make_distributed_comm_compute_spec,
    make_elementwise_or_rope_spec,
    make_gather_scatter_or_emb_spec,
    make_gemm_or_quant_gemm_spec,
    make_norm_or_softmax_spec,
    make_sequential_scan_or_raster_spec,
    make_sparse_submanifold_conv_spec,
    make_two_stage_lowrank_or_lora_spec,
)

# AIGC 典型 (batch, spatial_tokens_or_hw, channels, dtype, layout) 20 组网格
_AIGC_GRID_20: List[Tuple[int, int, int, DType, MemoryLayout]] = [
    (1, 1024, 320, DType.FP16, MemoryLayout.NHWC),
    (1, 4096, 320, DType.BF16, MemoryLayout.NHWC),
    (2, 4096, 640, DType.FP16, MemoryLayout.NHWC),
    (2, 4096, 640, DType.FP16, MemoryLayout.NCHW),
    (1, 16384, 128, DType.FP32, MemoryLayout.NHWC),
    (1, 16384, 256, DType.BF16, MemoryLayout.NHWC),
    (2, 16384, 512, DType.FP16, MemoryLayout.NHWC),
    (4, 4096, 1152, DType.BF16, MemoryLayout.NHWC),
    (1, 9216, 1536, DType.BF16, MemoryLayout.NHWC),
    (2, 9216, 1536, DType.FP16, MemoryLayout.NHWC),
    (1, 24576, 2048, DType.BF16, MemoryLayout.NHWC),
    (1, 32768, 3072, DType.BF16, MemoryLayout.NHWC),
    (2, 8192, 3072, DType.BF16, MemoryLayout.NHWC),
    (4, 1024, 1280, DType.FP16, MemoryLayout.NHWC),
    (8, 1024, 640, DType.BF16, MemoryLayout.NHWC),
    (1, 65536, 128, DType.FP16, MemoryLayout.NHWC),
    (1, 65536, 128, DType.FP16, MemoryLayout.NCHW),
    (2, 32768, 256, DType.BF16, MemoryLayout.NHWC),
    (4, 16384, 384, DType.FP16, MemoryLayout.NHWC),
    (1, 49152, 1536, DType.BF16, MemoryLayout.NHWC),
]


# ==================== 简单难度 10 个 (aigc_s01 ~ aigc_s10) ====================

def _gen_aigc_s01() -> List[KernelSpec]:
    return [
        make_norm_or_softmax_spec(
            op_id="aigc_s01_groupnorm_silu", name="UNet/VAE GroupNorm (G=32) + SiLU", domain=Domain.AIGC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}_HW{hw}_C{c}_{dt.value}",
            description="空间分组归一化 (32 Groups, 含 Gamma/Beta) 融合 SiLU 超越函数激活",
            rows=b * 32, cols=(hw * max(32, c)) // 32, dtype=dt, two_stats=True, has_beta=True,
            group_norm_channels=max(32, c),
            epilogue_ops={"sfu_exp2": 1.0, "sfu_rcp": 1.0, "vfma_f32": 1.0},
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_s02() -> List[KernelSpec]:
    return [
        make_norm_or_softmax_spec(
            op_id="aigc_s02_adaln_zero_modulation", name="DiT / Flux AdaLN-Zero Modulation", domain=Domain.AIGC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}_S{hw}_C{c}_{dt.value}",
            description="扩散 Transformer 时间步条件自适应调制 norm(x)*(1+scale)+shift",
            rows=b * hw, cols=c, dtype=dt, two_stats=True, has_adaln_mod=True,
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_s03() -> List[KernelSpec]:
    return [
        make_elementwise_or_rope_spec(
            op_id="aigc_s03_rope_3d_spatiotemporal", name="Video DiT 3D Axial (T,H,W) RoPE", domain=Domain.AIGC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}_S{hw}_C{c}_{dt.value}",
            description="视频扩散三轴解耦 (时间帧/高度/宽度) 旋转位置编码（超长视频序列触发高精度三角契约）",
            total_elems=b * hw * c, dtype=dt, num_inputs=2, num_outputs=2, op_mix={"sfu_trig": 1.0, "vfma_f32": 2.0},
            aux_table_shape=(hw, 128), aux_table_dtype=DType.FP32, aux_table_name="AxialCosSin",
            value_domain=ValueDomain.LARGE_ANGLE if hw >= 16384 else ValueDomain.NORMAL,
            require_exact_trig=(hw >= 16384), allow_fast_trig_search=True,
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_s04() -> List[KernelSpec]:
    return [
        make_conv_or_spatial_spec(
            op_id="aigc_s04_conv2d_k1_pointwise", name="Pointwise 1x1 Convolution", domain=Domain.AIGC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}_HW{hw}_C{c}_{dt.value}_{ly.value}",
            description="通道升降维 1x1 卷积投影",
            batch=b, out_spatial=hw, c_in=c, c_out=c, kernel_volume=1, dtype=dt, layout=ly,
        )
        for i, (b, hw, c, dt, ly) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_s05() -> List[KernelSpec]:
    return [
        make_conv_or_spatial_spec(
            op_id="aigc_s05_upsample2d_bilinear_align", name="2D Spatial Bilinear Upsample (2x/4x)", domain=Domain.AIGC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}_OutHW{hw}_C{min(512,c)}_{dt.value}_{ly.value}",
            description="VAE 解码器二维双线性插值 2x 上采样（输入空间尺寸 1/4，2x2 邻域 Halo 分块复用 vs 直接读取）",
            batch=b, out_spatial=hw, c_in=min(512, c), c_out=min(512, c), kernel_volume=4, dtype=dt,
            spatial_mode="upsample_bilinear", layout=ly,
        )
        for i, (b, hw, c, dt, ly) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_s06() -> List[KernelSpec]:
    return [
        make_conv_or_spatial_spec(
            op_id="aigc_s06_downsample2d_avg_max_pool", name="2D Spatial Downsample BoxAvg/Max Pool", domain=Domain.AIGC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}_OutHW{max(256, hw//4)}_C{min(512,c)}_{dt.value}",
            description="编码器二维带步长 2x2 均值/最大值下采样池化（输入空间尺寸 4x）",
            batch=b, out_spatial=max(256, hw // 4), c_in=min(512, c), c_out=min(512, c),
            kernel_volume=4, dtype=dt, stride=2, spatial_mode="downsample_pool", layout=ly,
        )
        for i, (b, hw, c, dt, ly) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_s07() -> List[KernelSpec]:
    return [
        make_elementwise_or_rope_spec(
            op_id="aigc_s07_pixel_shuffle_depth2space", name="VAE PixelShuffle (Depth-to-Space 2x)", domain=Domain.AIGC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_B{b}_HW{hw}_C{min(512,c)}_{dt.value}",
            description="超分与视频 VAE 亚像素重排 (B, C*r^2, H, W) -> (B, C, H*r, W*r)",
            total_elems=b * hw * min(512, c), dtype=dt, num_inputs=1, num_outputs=1, op_mix={"ialu_u32": 4.0},
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_s08() -> List[KernelSpec]:
    return [
        make_norm_or_softmax_spec(
            op_id="aigc_s08_layernorm_qk_per_head", name="DiT / SD3 Per-Head QK-RMSNorm", domain=Domain.AIGC,
            difficulty=Difficulty.SIMPLE, config_id=f"cfg{i:02d}_Heads{b*(c//64)}_S{hw}_{dt.value}",
            description="高分辨率扩散模型稳定训练推理的逐注意力头短宽度 (D=64/128) QK 归一化",
            rows=b * hw * max(1, c // 128), cols=128, dtype=dt,
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_s09() -> List[KernelSpec]:
    return [
        make_elementwise_or_rope_spec(
            op_id="aigc_s09_cfg_dual_guidance_blend", name="Classifier-Free Guidance (CFG) Rescaled Blend",
            domain=Domain.AIGC, difficulty=Difficulty.SIMPLE,
            config_id=f"cfg{i:02d}_N{b*hw*c}_{dt.value}",
            description="条件与无条件噪声预测线性引导融合及动态方差重缩放",
            total_elems=b * hw * c, dtype=dt, num_inputs=2, num_outputs=1, op_mix={"vfma_f32": 3.0},
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_s10() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="aigc_s10_sinusoidal_timestep_mlp", name="Diffusion Timestep Sinusoidal + SiLU MLP",
            domain=Domain.AIGC, difficulty=Difficulty.SIMPLE,
            config_id=f"cfg{i:02d}_B{max(1, b*4)}_C{c}_{dt.value}",
            description="扩散时间步对数频率正余弦嵌入与条件注入 SiLU MLP",
            m=max(4, b * 8), n=c * 4, k=c, act_dtype=dt,
            epilogue_ops={"sfu_exp2": 1.0, "sfu_rcp": 1.0, "vfma_f32": 2.0},
            has_bias=True, has_sinusoidal_pre_stage=True,
        )
        for i, (b, _, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


# ==================== 中等难度 10 个 (aigc_m01 ~ aigc_m10) ====================

def _gen_aigc_m01() -> List[KernelSpec]:
    return [
        make_conv_or_spatial_spec(
            op_id="aigc_m01_conv2d_3x3_im2col_vs_implicit", name="UNet/VAE 3x3 Conv2D (im2col vs Implicit GEMM)",
            domain=Domain.AIGC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_HW{min(16384,hw)}_C{min(512,c)}_s{1 if i%2==0 else 2}_{dt.value}",
            description="二维 3x3 卷积：横向竞标显式 im2col 展开+矩阵乘 DAG 与免物化隐式滑窗 DAG",
            batch=b, out_spatial=min(16384, hw), c_in=min(512, c), c_out=min(512, c), kernel_volume=9,
            dtype=dt, stride=1 if (i % 2 == 0) else 2, include_im2col_dag=True, layout=ly,
        )
        for i, (b, hw, c, dt, ly) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_m02() -> List[KernelSpec]:
    return [
        make_conv_or_spatial_spec(
            op_id="aigc_m02_depthwise_conv2d_k3_k7", name="Depthwise Separable 3x3 / 7x7 Spatial Conv",
            domain=Domain.AIGC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_HW{hw}_C{min(1024,c)}_k{9 if i%2==0 else 49}_{dt.value}",
            description="低算术强度高空间重用逐通道卷积（片上 Halo 瓦片缓存优化）",
            batch=b, out_spatial=hw, c_in=min(1024, c), c_out=min(1024, c),
            kernel_volume=9 if (i % 2 == 0) else 49, dtype=dt, spatial_mode="depthwise_conv", layout=ly,
        )
        for i, (b, hw, c, dt, ly) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_m03() -> List[KernelSpec]:
    return [
        make_conv_or_spatial_spec(
            op_id="aigc_m03_conv3d_k3_causal_video_vae", name="Video VAE Causal 3x3x3 Spatiotemporal Conv3D",
            domain=Domain.AIGC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_THW{min(32768, hw*2)}_C{min(512,c)}_{dt.value}",
            description="3D 视频编解码器时间因果填充 27 邻域立体卷积",
            batch=b, out_spatial=min(32768, hw * 2), c_in=min(512, c), c_out=min(512, c),
            kernel_volume=27, dtype=dt, include_im2col_dag=True,
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_m04() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="aigc_m04_dit_cross_attention_t5", name="Multimodal DiT Image/Video-to-T5 Cross-Attention",
            domain=Domain.AIGC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_Svis{hw}_Stxt{256 if i%2==0 else 512}_{dt.value}",
            description="长视觉潜空间序列对短文本提示词 (T5 256/512 Tokens) 的极度非对称交叉注意力",
            batch=b, h_q=max(8, c // 128), h_kv=max(8, c // 128), s_q=hw, s_kv=256 if (i % 2 == 0) else 512,
            head_dim=128, q_dtype=dt,
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_m05() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="aigc_m05_swin_3d_window_attention", name="3D Shifted-Window Local Attention + RelPosBias",
            domain=Domain.AIGC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_Wins{max(8, (b*hw)//128)}_W128_{dt.value}",
            description="三维滑动局部窗口注意力（含相对位置偏置表 RelPosBias 读取）",
            batch=max(8, (b * hw) // 128), h_q=max(4, c // 128), h_kv=max(4, c // 128),
            s_q=128, s_kv=128, head_dim=64, q_dtype=dt, has_rel_pos_bias=True,
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_m06() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="aigc_m06_flux_mm_double_stream_qkv", name="MM-DiT / Flux Dual-Stream Joint QKV + QK-Norm",
            domain=Domain.AIGC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_S{hw+512}_C{c}_{dt.value}",
            description="多模态双流图像与文本联合权重投影融合逐头 QK-RMSNorm 与偏置",
            m=b * (hw + 512), n=c * 3, k=c, act_dtype=dt,
            epilogue_ops={"sfu_rsqrt": 1.0 / 128.0, "vfma_f32": 3.0}, has_bias=True,
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_m07() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="aigc_m07_vae_midblock_self_attn_gn", name="High-Res VAE Mid-Block Single-Head Spatial Self-Attention",
            domain=Domain.AIGC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_HW{min(16384, hw)}_C512_{dt.value}",
            description="高分辨率 VAE 瓶颈层前置空间 GroupNorm 衔接自注意力两阶段流水",
            batch=b, h_q=4, h_kv=4, s_q=min(16384, hw), s_kv=min(16384, hw),
            head_dim=128, q_dtype=dt, has_pre_groupnorm=True,
        )
        for i, (b, hw, _, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_m08() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="aigc_m08_grid_sample_2d_3d_trilinear", name="3D Feature Volume Trilinear Grid-Sample Forward",
            domain=Domain.AIGC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_B{b}_Pts{hw}_C{min(256,c)}_{dt.value}",
            description="三维体素场连续浮点坐标 8 角点三线性插值采样（含浮点坐标计算与 8 邻域合并读取）",
            batch_queries=b * hw, bag_len=8, emb_dim=min(256, c), num_rows_or_bins=262144, dtype=dt,
            extra_gather_ops={"vfma_f32": 2.0, "ialu_u32": 3.0},
            hot_collision_ratio=0.35, sector_factor=1.25,
            table_layout=MemoryLayout.NCHW,
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_m09() -> List[KernelSpec]:
    return [
        make_two_stage_lowrank_or_lora_spec(
            op_id="aigc_m09_lora_multi_adapter_batched_gemm", name="Multi-Adapter Diffusion Batched LoRA (A/B Rank-64)",
            domain=Domain.AIGC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_Adapters{max(2, b*2)}_S{hw}_C{c}_{dt.value}",
            description="多租户异构风格 LoRA 适配器两阶段低秩收缩 (X @ A) 与扩张 (Z @ B) 融合主干残差",
            m=hw, d_in=c, rank_r=64, d_out=c, dtype=dt, batch_or_groups=max(2, b * 2), is_dcnv2_cross=False,
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_m10() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="aigc_m10_fourier_hashgrid_nerf_encode", name="Instant-NGP 16-Level Spatial HashGrid Encoding",
            domain=Domain.AIGC, difficulty=Difficulty.MEDIUM,
            config_id=f"cfg{i:02d}_Rays{b*hw*4}_L16_F4_{dt.value}",
            description="多分辨率三维空间体素坐标异或哈希计算 + 16 层网格顶点查表与三线性插值",
            batch_queries=b * hw * 4, bag_len=16, emb_dim=32, num_rows_or_bins=524288, dtype=dt,
            extra_gather_ops={"imad_u32": 2.0, "ialu_u32": 4.0, "vfma_f32": 1.0},
            hot_collision_ratio=0.45,
        )
        for i, (b, hw, _, dt, _) in enumerate(_AIGC_GRID_20)
    ]


# ==================== 复杂难度 10 个 (aigc_c01 ~ aigc_c10) ====================

def _gen_aigc_c01() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="aigc_c01_deformable_3d_sampling_bwd", name="3D Multi-Scale Deformable Sampling Backward + Grad-RMSNorm",
            domain=Domain.AIGC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{b}_Mq{min(16384,hw)}_D256_{dt.value}",
            description="四级三维体素金字塔可变形采样反向梯度回传 + 体素梯度 RMSNorm：横向竞标按查询原子散射 DAG_1 与空间瓦片基数分桶独占 vFMA DAG_2",
            batch_queries=b * min(16384, hw), bag_len=32, emb_dim=32, num_rows_or_bins=16384, dtype=dt,
            is_backward_scatter=True, include_bucket_free_atomic_dag=True, has_post_grad_rmsnorm=True,
            hot_collision_ratio=0.65, hot_buckets=16, require_determinism=(i % 2 == 0),
        )
        for i, (b, hw, _, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_c02() -> List[KernelSpec]:
    return [
        make_sequential_scan_or_raster_spec(
            op_id="aigc_c02_3dgs_tile_radix_rasterize_fwd", name="3D Gaussian Splatting (3DGS) Tile Radix Alpha Rasterizer",
            domain=Domain.AIGC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_Tiles{max(256, (b*hw)//16)}_Gauss{hw*8}_{dt.value}",
            description="16x16 屏幕瓦片共享内存协作预取高斯椭球参数并执行前向后串行透射率积分 Alpha 渲染",
            batch_or_tiles=max(256, (b * hw) // 16), steps=64, hidden_or_pix=256,
            dtype=dt, is_3dgs_raster=True, skew_ratio=1.95,
        )
        for i, (b, hw, _, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_c03() -> List[KernelSpec]:
    return [
        make_gather_scatter_or_emb_spec(
            op_id="aigc_c03_3dgs_alpha_blend_bwd", name="3D Gaussian Splatting Reverse-Transmittance Backward",
            domain=Domain.AIGC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_Pix{b*hw*4}_Gauss{hw*4}_{dt.value}",
            description="3DGS 反向传播：逆序透射率重放 + 大面积前景高斯球跨像素梯度热点收敛（Wave 预聚合 vs 分桶独占）",
            batch_queries=b * hw * 2, bag_len=16, emb_dim=16, num_rows_or_bins=max(16384, hw * 2), dtype=dt,
            is_backward_scatter=True, include_bucket_free_atomic_dag=True,
            extra_scatter_ops={"sfu_rcp": 1.0, "vfma_f32": 6.0},
            hot_collision_ratio=0.75, hot_buckets=32,
        )
        for i, (b, hw, _, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_c04() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="aigc_c04_video_sta_3d_sliding_tile_attn", name="Video DiT 3D Sliding-Tile Block-Sparse FlashAttention (STA)",
            domain=Domain.AIGC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{b}_Sfull{max(16384, hw*4)}_Win3072_{dt.value}",
            description="720p/1080p 视频生成硬件瓦片对齐三维局部滑动块稀疏注意力（消除不规则掩码分支空转）",
            batch=b, h_q=24, h_kv=24, s_q=max(4096, hw), s_kv=3072, head_dim=128,
            q_dtype=DType.BF16 if dt == DType.FP32 else dt, has_fused_rope=True,
        )
        for i, (b, hw, _, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_c05() -> List[KernelSpec]:
    return [
        make_attention_spec(
            op_id="aigc_c05_sage_attn_int8_qk_fp16_pv", name="SageAttention Per-Block INT8 QK + FP16 PV Video Attention",
            domain=Domain.AIGC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{b}_S{max(4096, hw)}_H24",
            description="块均值平滑在线 INT8 量化 mma.i8 加速 QK^T 结合 FP16 mma.f16 PV 混合精度视频注意力",
            batch=b, h_q=24, h_kv=24, s_q=max(4096, min(32768, hw * 2)), s_kv=max(4096, min(32768, hw * 2)),
            head_dim=128, q_dtype=DType.INT8, kv_dtype=DType.INT8, is_mixed_int8_qk_fp16_pv=True,
        )
        for i, (b, hw, _, _, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_c06() -> List[KernelSpec]:
    return [
        make_distributed_comm_compute_spec(
            op_id="aigc_c06_ulysses_sp_alltoall_video_attn", name="DeepSpeed-Ulysses AllToAll Video Sequence-Parallel Attention",
            domain=Domain.AIGC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_SP{sp}_S{max(16384, hw*4)}_{dt.value}",
            description="视频大模型序列切分转头切分两次 MetaXLink/RoCE AllToAll 与本地全序列在线 FlashAttention 流水重叠",
            m=max(4096, (hw * 4) // sp), n=max(128, 3072 // sp), k=128, dtype=DType.BF16 if dt == DType.FP32 else dt,
            world_size=sp, comm_primitive="alltoall" if sp <= 8 else "roce_write",
            comm_bytes=float(max(4096, (hw * 4) // sp) * 3072 * 2.0),
            compute_flavor="flash_attn", has_combine_stage=True, requires_rdma_poll=(sp > 8),
        )
        for i, ((_, hw, _, dt, _), sp) in enumerate(zip(_AIGC_GRID_20, [4, 8, 8, 24] * 5))
    ]


def _gen_aigc_c07() -> List[KernelSpec]:
    return [
        make_distributed_comm_compute_spec(
            op_id="aigc_c07_usp_hybrid_ring_ulysses_dit_attn", name="24-GPU 2D Unified Sequence Parallelism (Ulysses x Ring) DiT",
            domain=Domain.AIGC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_W{w}_S{s_vid}_{dt.value}",
            description="三机 24 卡 C550 二维混合序列并行：机内 8 卡 MetaXLink Ulysses + 跨 3 机 RoCE Ring KV 与在线 FlashAttention 重叠",
            m=s_vid // w, n=max(128, 3072 // min(8, w)), k=128, dtype=DType.BF16 if dt == DType.FP32 else dt,
            world_size=w, comm_primitive="roce_write" if w > 8 else "p2p_bidir",
            comm_bytes=float((s_vid // w) * max(128, 3072 // min(8, w)) * max(1, (w // 8) - 1) * 2.0 * 2.0),
            compute_flavor="flash_attn", requires_rdma_poll=(w > 8),
        )
        for i, ((_, _, _, dt, _), (w, s_vid)) in enumerate(
            zip(_AIGC_GRID_20, [(8, 65536), (16, 131072), (24, 196608), (24, 294912)] * 5)
        )
    ]


def _gen_aigc_c08() -> List[KernelSpec]:
    return [
        make_sparse_submanifold_conv_spec(
            op_id="aigc_c08_sparse_3d_submanifold_conv", name="3D Submanifold Sparse Voxel Convolution (Gather-GEMM-Scatter)",
            domain=Domain.AIGC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_Vox{max(4096, hw*2)}_C{min(256,c)}_{dt.value}",
            description="三维稀疏体素网格 27 邻域 Rulebook 聚集 + 变长偏斜矩阵乘 + 离散体素累加写回三阶段核",
            active_voxels=max(4096, hw * 2), channels=min(256, c), kernel_offsets=27, dtype=dt, skew_ratio=2.20,
        )
        for i, (_, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_c09() -> List[KernelSpec]:
    return [
        make_gemm_or_quant_gemm_spec(
            op_id="aigc_c09_dit_fused_adaln_gate_mlp_epilogue", name="DiT Fused AdaLN + FC1 + GELU + Gate-Residual Block",
            domain=Domain.AIGC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_B{b}_S{hw}_C{c}_{dt.value}",
            description="扩散主干 FFN 复合块：输入自适应缩放偏移 + 4C 升维矩阵乘 + GELU + 门控残差融合",
            m=b * hw, n=c * 4, k=c, act_dtype=dt, epilogue_ops={"sfu_tanh": 1.0, "vfma_f32": 4.0},
            has_bias=True, has_residual_epilogue=True, has_pre_adaln_and_gate=True,
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


def _gen_aigc_c10() -> List[KernelSpec]:
    return [
        make_conv_or_spatial_spec(
            op_id="aigc_c10_video_vae_tiled_overlap_decode", name="4K/Video VAE Halo-Overlapped Tiled Conv3D+GN+Upsample",
            domain=Domain.AIGC, difficulty=Difficulty.COMPLEX,
            config_id=f"cfg{i:02d}_Tiles{max(4, b*4)}_THW{max(8192, hw)}_C{min(512,c)}_{dt.value}",
            description="超高清视频 VAE 防 OOM 空间时间重叠分块流式解码（Pre-GN-SiLU + Conv3D + GroupNorm-SiLU + 2x Upsample 驻留 L2）",
            batch=max(4, b * 4), out_spatial=max(8192, hw), c_in=min(512, c), c_out=min(256, c),
            kernel_volume=27, dtype=dt, spatial_mode="tiled_vae_decode",
        )
        for i, (b, hw, c, dt, _) in enumerate(_AIGC_GRID_20)
    ]


AIGC_OPERATOR_GENERATORS: List[Tuple[str, str, Difficulty, Callable[[], List[KernelSpec]]]] = [
    ("aigc_s01_groupnorm_silu", "UNet/VAE GroupNorm (G=32) + SiLU", Difficulty.SIMPLE, _gen_aigc_s01),
    ("aigc_s02_adaln_zero_modulation", "DiT / Flux AdaLN-Zero Modulation", Difficulty.SIMPLE, _gen_aigc_s02),
    ("aigc_s03_rope_3d_spatiotemporal", "Video DiT 3D Axial (T,H,W) RoPE", Difficulty.SIMPLE, _gen_aigc_s03),
    ("aigc_s04_conv2d_k1_pointwise", "Pointwise 1x1 Convolution", Difficulty.SIMPLE, _gen_aigc_s04),
    ("aigc_s05_upsample2d_bilinear_align", "2D Spatial Bilinear Upsample (2x/4x)", Difficulty.SIMPLE, _gen_aigc_s05),
    ("aigc_s06_downsample2d_avg_max_pool", "2D Spatial Downsample BoxAvg/Max Pool", Difficulty.SIMPLE, _gen_aigc_s06),
    ("aigc_s07_pixel_shuffle_depth2space", "VAE PixelShuffle (Depth-to-Space 2x)", Difficulty.SIMPLE, _gen_aigc_s07),
    ("aigc_s08_layernorm_qk_per_head", "DiT / SD3 Per-Head QK-RMSNorm", Difficulty.SIMPLE, _gen_aigc_s08),
    ("aigc_s09_cfg_dual_guidance_blend", "Classifier-Free Guidance (CFG) Rescaled Blend", Difficulty.SIMPLE, _gen_aigc_s09),
    ("aigc_s10_sinusoidal_timestep_mlp", "Diffusion Timestep Sinusoidal + SiLU MLP", Difficulty.SIMPLE, _gen_aigc_s10),
    ("aigc_m01_conv2d_3x3_im2col_vs_implicit", "UNet/VAE 3x3 Conv2D (im2col vs Implicit GEMM)", Difficulty.MEDIUM, _gen_aigc_m01),
    ("aigc_m02_depthwise_conv2d_k3_k7", "Depthwise Separable 3x3 / 7x7 Spatial Conv", Difficulty.MEDIUM, _gen_aigc_m02),
    ("aigc_m03_conv3d_k3_causal_video_vae", "Video VAE Causal 3x3x3 Spatiotemporal Conv3D", Difficulty.MEDIUM, _gen_aigc_m03),
    ("aigc_m04_dit_cross_attention_t5", "Multimodal DiT Image/Video-to-T5 Cross-Attention", Difficulty.MEDIUM, _gen_aigc_m04),
    ("aigc_m05_swin_3d_window_attention", "3D Shifted-Window Local Attention + RelPosBias", Difficulty.MEDIUM, _gen_aigc_m05),
    ("aigc_m06_flux_mm_double_stream_qkv", "MM-DiT / Flux Dual-Stream Joint QKV + QK-Norm", Difficulty.MEDIUM, _gen_aigc_m06),
    ("aigc_m07_vae_midblock_self_attn_gn", "High-Res VAE Mid-Block Single-Head Spatial Self-Attention", Difficulty.MEDIUM, _gen_aigc_m07),
    ("aigc_m08_grid_sample_2d_3d_trilinear", "3D Feature Volume Trilinear Grid-Sample Forward", Difficulty.MEDIUM, _gen_aigc_m08),
    ("aigc_m09_lora_multi_adapter_batched_gemm", "Multi-Adapter Diffusion Batched LoRA (A/B Rank-64)", Difficulty.MEDIUM, _gen_aigc_m09),
    ("aigc_m10_fourier_hashgrid_nerf_encode", "Instant-NGP 16-Level Spatial HashGrid Encoding", Difficulty.MEDIUM, _gen_aigc_m10),
    ("aigc_c01_deformable_3d_sampling_bwd", "3D Multi-Scale Deformable Sampling Backward + Grad-RMSNorm", Difficulty.COMPLEX, _gen_aigc_c01),
    ("aigc_c02_3dgs_tile_radix_rasterize_fwd", "3D Gaussian Splatting (3DGS) Tile Radix Alpha Rasterizer", Difficulty.COMPLEX, _gen_aigc_c02),
    ("aigc_c03_3dgs_alpha_blend_bwd", "3D Gaussian Splatting Reverse-Transmittance Backward", Difficulty.COMPLEX, _gen_aigc_c03),
    ("aigc_c04_video_sta_3d_sliding_tile_attn", "Video DiT 3D Sliding-Tile Block-Sparse FlashAttention (STA)", Difficulty.COMPLEX, _gen_aigc_c04),
    ("aigc_c05_sage_attn_int8_qk_fp16_pv", "SageAttention Per-Block INT8 QK + FP16 PV Video Attention", Difficulty.COMPLEX, _gen_aigc_c05),
    ("aigc_c06_ulysses_sp_alltoall_video_attn", "DeepSpeed-Ulysses AllToAll Video Sequence-Parallel Attention", Difficulty.COMPLEX, _gen_aigc_c06),
    ("aigc_c07_usp_hybrid_ring_ulysses_dit_attn", "24-GPU 2D Unified Sequence Parallelism (Ulysses x Ring) DiT", Difficulty.COMPLEX, _gen_aigc_c07),
    ("aigc_c08_sparse_3d_submanifold_conv", "3D Submanifold Sparse Voxel Convolution (Gather-GEMM-Scatter)", Difficulty.COMPLEX, _gen_aigc_c08),
    ("aigc_c09_dit_fused_adaln_gate_mlp_epilogue", "DiT Fused AdaLN + FC1 + GELU + Gate-Residual Block", Difficulty.COMPLEX, _gen_aigc_c09),
    ("aigc_c10_video_vae_tiled_overlap_decode", "4K/Video VAE Halo-Overlapped Tiled Conv3D+GN+Upsample", Difficulty.COMPLEX, _gen_aigc_c10),
]
