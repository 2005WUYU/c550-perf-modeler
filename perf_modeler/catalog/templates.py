"""90 算子测试集的可组合参数化 P-HTDG 构造器库 (Unified Operator Spec Builders)。

所有构造器输出的均是严格符合 schemas/kernel_schema.py 的标准 KernelSpec 对象，
保证 3 大领域 × 3 档难度 × 10 算子 × 20 配置 = 1800 个测试实例 100% 走同一套输入契约与同一套物理求解器。
"""

import math
from typing import Dict, List, Optional, Tuple

from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    DynamicStats,
    KernelSpec,
    NumericalContract,
    StageNode,
    StageOpCounts,
    TensorAccessSpec,
    TensorContract,
    TensorEdge,
)
from ..schemas.types import (
    AxisRole,
    CommOrderPolicy,
    ConsistencyScope,
    Difficulty,
    Domain,
    DType,
    MemoryLayout,
    MemoryOrder,
    MovementEngine,
    ReductionPolicy,
    ResidencePolicy,
    StageKind,
    SwizzleMode,
    ValueDomain,
    WaitPolicy,
    WaveRoleMode,
)


def prefix_shape(lead: int, tail: Tuple[int, ...]) -> Tuple[int, ...]:
    return ((lead,) + tail) if lead > 1 else tail


def make_elementwise_or_rope_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    total_elems: int,
    dtype: DType,
    output_dtype: Optional[DType] = None,
    num_inputs: int = 2,
    num_outputs: int = 1,
    op_mix: Dict[str, float],
    aux_table_shape: Optional[Tuple[int, ...]] = None,
    aux_table_dtype: Optional[DType] = None,
    aux_table_name: str = "AuxTable",
    alignment_bytes: int = 128,
    value_domain: ValueDomain = ValueDomain.NORMAL,
    require_exact_trig: bool = False,
    allow_fast_trig_search: bool = False,
) -> KernelSpec:
    """构造逐元素算术、门控激活、二分分桶、哈希重映射或旋转位置编码算子规格。"""
    out_dt = output_dtype or dtype
    tensors = [
        TensorContract(f"In{i}", (total_elems,), dtype, role="input", alignment_bytes=alignment_bytes)
        for i in range(num_inputs)
    ]
    accesses = [
        TensorAccessSpec(f"In{i}", "read", ("N",)) for i in range(num_inputs)
    ]
    if aux_table_shape is not None:
        adt = aux_table_dtype or DType.FP32
        tensors.append(TensorContract(aux_table_name, aux_table_shape, adt, role="weight", alignment_bytes=alignment_bytes))
        aux_elems = math.prod(aux_table_shape, start=1)
        if len(aux_table_shape) == 1:
            # 1D 广播分位边界表（如二分分桶）：每元素二分探测 log2(|B|) 次，冷读上限受物理表长自动截断并驻留 L1/L2
            probe_steps = max(1, int(math.ceil(math.log2(max(2, aux_elems)))))
            accesses.append(
                TensorAccessSpec(
                    aux_table_name,
                    "read",
                    ("N",),
                    bytes_per_point=float(probe_steps * adt.bytes_exact),
                )
            )
        else:
            # 2D 位置编码表（如 RoPE CosSinCache [Seq, HeadDim]）：各位置切片随主元素流式推进并跨注意力头复用
            accesses.append(
                TensorAccessSpec(
                    aux_table_name,
                    "read",
                    ("N",),
                    bytes_per_point=float(aux_elems * adt.bytes_exact) / float(max(1, total_elems)),
                )
            )
    for j in range(num_outputs):
        tensors.append(
            TensorContract(f"Out{j}", (total_elems,), out_dt, role="output", alignment_bytes=alignment_bytes)
        )
        accesses.append(TensorAccessSpec(f"Out{j}", "write", ("N",)))

    dag = AlgorithmicDAG(
        dag_id="stream_simt",
        name=f"{name} Streaming SIMT",
        description=description,
        axes=[AxisSpec("N", total_elems, AxisRole.PARALLEL, (256, 512, 1024, 2048))],
        stages=[
            StageNode(
                stage_id="elem_body",
                name="Streaming Elementwise Body",
                kind=StageKind.SIMT_LOOP,
                active_axes=("N",),
                op_counts=StageOpCounts(per_iter_ops=dict(op_mix)),
                accesses=accesses,
            )
        ],
        block_threads_candidates=(128, 256, 512),
        vector_width_bytes_candidates=tuple(w for w in (16, 8, 4, 2) if w <= alignment_bytes) or (2,),
        use_fast_approx_trig_candidates=(False, True) if allow_fast_trig_search else (False,),
    )
    if dtype in {DType.INT64, DType.UINT64}:
        min_mul, min_acc = dtype, dtype
    elif dtype in {DType.INT32, DType.UINT32}:
        min_mul, min_acc = dtype, dtype
    elif dtype == DType.INT8:
        min_mul, min_acc = DType.INT8, DType.INT32
    elif dtype == DType.FP32:
        min_mul, min_acc = DType.FP32, DType.FP32
    else:
        min_mul, min_acc = DType.FP16, DType.FP32

    return KernelSpec(
        op_id=op_id,
        name=name,
        domain=domain,
        difficulty=difficulty,
        config_id=config_id,
        description=description,
        tensors=tensors,
        candidate_dags=[dag],
        numerical_contract=NumericalContract(
            min_mul_dtype=min_mul,
            min_acc_dtype=min_acc,
            require_exact_trig=require_exact_trig,
        ),
        dynamic_stats=DynamicStats(value_domain=value_domain),
    )


def make_paged_kv_append_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    num_tokens: int,
    h_kv: int,
    head_dim: int,
    num_blocks: int,
    dtype: DType,
) -> KernelSpec:
    """构造分页 KV Cache 槽位散射追加写入算子规格 (K_new, V_new, SlotMapping -> K_Cache, V_Cache)。"""
    kv_dim = h_kv * head_dim
    tensors = [
        TensorContract("K_new", (num_tokens, h_kv, head_dim), dtype, role="input"),
        TensorContract("V_new", (num_tokens, h_kv, head_dim), dtype, role="input"),
        TensorContract("SlotMapping", (num_tokens,), DType.INT32, role="input"),
        TensorContract("K_Cache", (num_blocks, 16, h_kv, head_dim), dtype, role="inout", layout=MemoryLayout.PAGED_KV),
        TensorContract("V_Cache", (num_blocks, 16, h_kv, head_dim), dtype, role="inout", layout=MemoryLayout.PAGED_KV),
    ]
    dag = AlgorithmicDAG(
        dag_id="paged_kv_slot_scatter",
        name="Paged KV Cache Slot Scatter-Copy",
        description=description,
        axes=[
            AxisSpec("Tokens", max(1, num_tokens), AxisRole.PARALLEL, (1, 4, 16)),
            AxisSpec("KV_Dim", kv_dim, AxisRole.PARALLEL, (min(kv_dim, 128), min(kv_dim, 256), kv_dim)),
        ],
        stages=[
            StageNode(
                stage_id="kv_slot_write",
                name="Indirect Page-Slot KV Write",
                kind=StageKind.GATHER_SCATTER,
                active_axes=("Tokens", "KV_Dim"),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 1.0}),
                accesses=[
                    TensorAccessSpec("SlotMapping", "read", ("Tokens",), bytes_per_point=4.0),
                    TensorAccessSpec("K_new", "read", ("Tokens", "KV_Dim"), bytes_per_point=dtype.bytes_exact),
                    TensorAccessSpec("V_new", "read", ("Tokens", "KV_Dim"), bytes_per_point=dtype.bytes_exact),
                    TensorAccessSpec("K_Cache", "write", ("Tokens", "KV_Dim"), bytes_per_point=dtype.bytes_exact, is_indirect_gather=True),
                    TensorAccessSpec("V_Cache", "write", ("Tokens", "KV_Dim"), bytes_per_point=dtype.bytes_exact, is_indirect_gather=True),
                ],
            )
        ],
        block_threads_candidates=(128, 256),
        vector_width_bytes_candidates=(16, 8, 4),
    )
    return KernelSpec(
        op_id=op_id,
        name=name,
        domain=domain,
        difficulty=difficulty,
        config_id=config_id,
        description=description,
        tensors=tensors,
        candidate_dags=[dag],
        numerical_contract=NumericalContract(
            min_mul_dtype=DType.FP16 if dtype != DType.FP32 else DType.FP32,
            min_acc_dtype=DType.FP32,
        ),
    )


def make_norm_or_softmax_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    rows: int,
    cols: int,
    dtype: DType,
    has_residual: bool = False,
    is_softmax: bool = False,
    has_alibi_causal: bool = False,
    two_stats: bool = False,
    has_beta: bool = False,
    has_adaln_mod: bool = False,
    group_norm_channels: Optional[int] = None,
    epilogue_ops: Optional[Dict[str, float]] = None,
    is_absmax_quant_int8: bool = False,
    is_single_pass_cosine: bool = False,
    alignment_bytes: int = 128,
) -> KernelSpec:
    """构造行归约归一化、在线/两遍 Softmax、逐行动态 INT8 量化或单遍余弦相似度规格。"""
    vec_cands = tuple(w for w in (16, 8, 4) if w <= alignment_bytes) or (2,)

    if is_single_pass_cosine:
        tensors = [
            TensorContract("UserEmb", (rows, cols), dtype, role="input", alignment_bytes=alignment_bytes),
            TensorContract("ItemEmb", (rows, cols), dtype, role="input", alignment_bytes=alignment_bytes),
            TensorContract("CosSimScore", (rows,), DType.FP32, role="output", alignment_bytes=alignment_bytes),
        ]
        dag = AlgorithmicDAG(
            dag_id="single_pass_cosine_reduce",
            name=f"{name} Single-Pass Reduction",
            description=description,
            axes=[
                AxisSpec("Rows", rows, AxisRole.PARALLEL, (1, 2, 4) if rows >= 64 else (1,)),
                AxisSpec("Cols", cols, AxisRole.REDUCTION, (cols,)),
            ],
            stages=[
                StageNode(
                    stage_id="cosine_dot_norm",
                    name="Dot Product & L2 Norm Reduction",
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=("Rows", "Cols"),
                    op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 3.0, "sfu_rsqrt": 2.0 / max(1, cols)}),
                    accesses=[
                        TensorAccessSpec("UserEmb", "read", ("Rows", "Cols")),
                        TensorAccessSpec("ItemEmb", "read", ("Rows", "Cols")),
                        TensorAccessSpec("CosSimScore", "write", ("Rows",), bytes_per_point=4.0),
                    ],
                )
            ],
            block_threads_candidates=(128, 256),
            vector_width_bytes_candidates=vec_cands,
            reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC) if cols >= 512 else (ReductionPolicy.WAVE_SHUFFLE,),
            split_k_candidates=(1, 2, 4) if cols >= 512 else (1,),
        )
        return KernelSpec(
            op_id=op_id, name=name, domain=domain, difficulty=difficulty,
            config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag],
            numerical_contract=NumericalContract(
                min_mul_dtype=dtype if dtype != DType.INT8 else DType.FP16,
                min_acc_dtype=DType.FP32,
            ),
        )

    if is_absmax_quant_int8:
        tensors = [
            TensorContract("X", (rows, cols), dtype, role="input", alignment_bytes=alignment_bytes),
            TensorContract("OutQuant", (rows, cols), DType.INT8, role="output", alignment_bytes=alignment_bytes),
            TensorContract("OutScale", (rows,), DType.FP32, role="output", alignment_bytes=alignment_bytes),
        ]
        dag = AlgorithmicDAG(
            dag_id="two_pass_absmax_quant",
            name=f"{name} Reduction & INT8 Cast",
            description=description,
            axes=[
                AxisSpec("Rows", rows, AxisRole.PARALLEL, (1, 2) if rows >= 64 else (1,)),
                AxisSpec("Cols", cols, AxisRole.REDUCTION, (cols,)),
            ],
            stages=[
                StageNode(
                    stage_id="absmax_reduce",
                    name="Per-Token Absmax Reduction",
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=("Rows", "Cols"),
                    op_counts=StageOpCounts(per_iter_ops={"valu_f32": 2.0, "sfu_rcp": 1.0 / max(1, cols)}),
                    accesses=[
                        TensorAccessSpec("X", "read", ("Rows", "Cols"), repeatable_on_reread=True),
                        TensorAccessSpec("OutScale", "write", ("Rows",), bytes_per_point=4.0),
                    ],
                ),
                StageNode(
                    stage_id="scale_cast_int8",
                    name="Scale, Round-Clamp & INT8 Write",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=("Rows", "Cols"),
                    op_counts=StageOpCounts(per_iter_ops={"valu_f32": 2.0, "cvt": 1.0}),
                    accesses=[
                        TensorAccessSpec("OutQuant", "write", ("Rows", "Cols"), bytes_per_point=1.0),
                    ],
                ),
            ],
            edges=[
                TensorEdge(
                    edge_id="mid_row",
                    src_stage_id="absmax_reduce",
                    dst_stage_id="scale_cast_int8",
                    indexed_axes=("Rows", "Cols"),
                    elem_dtype=dtype,
                    allowed_residences=(
                        ResidencePolicy.REGISTER_RETAIN,
                        ResidencePolicy.REREAD_SOURCE,
                        ResidencePolicy.MATERIALIZE_GLOBAL,
                    ),
                )
            ],
            block_threads_candidates=(128, 256, 512),
            vector_width_bytes_candidates=vec_cands,
            reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC),
            split_k_candidates=(1, 2, 4, 8),
        )
        return KernelSpec(
            op_id=op_id, name=name, domain=domain, difficulty=difficulty,
            config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag],
            numerical_contract=NumericalContract(
                min_mul_dtype=dtype if dtype != DType.INT8 else DType.FP16,
                min_acc_dtype=DType.FP32,
            ),
        )

    pass1_ops: Dict[str, float] = (
        (
            {"sfu_exp2": 1.0, "valu_f32": 2.0, "vfma_f32": 1.0, "ialu_u32": 2.0}
            if has_alibi_causal
            else {"sfu_exp2": 1.0, "valu_f32": 2.0}
        )
        if is_softmax
        else ({"vfma_f32": 4.0} if two_stats else {"vfma_f32": 2.0 + (1.0 if has_residual else 0.0)})
    )
    pass2_ops: Dict[str, float] = (
        {"valu_f32": 2.0}
        if is_softmax
        else {"vfma_f32": 2.0 + (2.0 if has_adaln_mod else 0.0), "sfu_rsqrt": 1.0 / max(1, cols)}
    )
    if epilogue_ops:
        for uk, uv in epilogue_ops.items():
            pass2_ops[uk] = pass2_ops.get(uk, 0.0) + uv

    tensors = [TensorContract("X", (rows, cols), dtype, role="input", alignment_bytes=alignment_bytes)]
    p1_acc = [TensorAccessSpec("X", "read", ("Rows", "Cols"), repeatable_on_reread=True)]
    p2_acc = [TensorAccessSpec("Out", "write", ("Rows", "Cols"))]

    if has_residual:
        tensors.append(TensorContract("Residual", (rows, cols), dtype, role="input", alignment_bytes=alignment_bytes))
        tensors.append(TensorContract("ResOut", (rows, cols), dtype, role="output", alignment_bytes=alignment_bytes))
        p1_acc.append(TensorAccessSpec("Residual", "read", ("Rows", "Cols"), repeatable_on_reread=True))
        p2_acc.append(TensorAccessSpec("ResOut", "write", ("Rows", "Cols")))

    if is_softmax and has_alibi_causal:
        n_slopes = max(1, min(64, rows))
        tensors.append(TensorContract("AlibiSlopes", (n_slopes,), DType.FP32, role="weight", alignment_bytes=alignment_bytes))
        p1_acc.append(
            TensorAccessSpec(
                "AlibiSlopes",
                "read",
                ("Rows",),
                bytes_per_point=4.0 * n_slopes / float(max(1, rows)),
            )
        )

    if not is_softmax:
        param_dim = group_norm_channels if group_norm_channels is not None else cols
        param_bpp = (
            dtype.bytes_exact * param_dim / float(max(1, cols))
            if group_norm_channels is not None
            else None
        )
        tensors.append(TensorContract("Gamma", (param_dim,), dtype, role="weight", alignment_bytes=alignment_bytes))
        p2_acc.append(TensorAccessSpec("Gamma", "read", ("Cols",), bytes_per_point=param_bpp))
        if has_beta:
            tensors.append(TensorContract("Beta", (param_dim,), dtype, role="weight", alignment_bytes=alignment_bytes))
            p2_acc.append(TensorAccessSpec("Beta", "read", ("Cols",), bytes_per_point=param_bpp))
        if has_adaln_mod:
            tensors.append(TensorContract("ModScale", (param_dim,), dtype, role="input", alignment_bytes=alignment_bytes))
            tensors.append(TensorContract("ModShift", (param_dim,), dtype, role="input", alignment_bytes=alignment_bytes))
            p2_acc.append(TensorAccessSpec("ModScale", "read", ("Cols",), bytes_per_point=param_bpp))
            p2_acc.append(TensorAccessSpec("ModShift", "read", ("Cols",), bytes_per_point=param_bpp))

    tensors.append(TensorContract("Out", (rows, cols), dtype, role="output", alignment_bytes=alignment_bytes))

    has_multi_op_fusion = (
        has_residual or has_alibi_causal or has_adaln_mod or bool(epilogue_ops)
    )
    mid_residences = (
        (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE, ResidencePolicy.MATERIALIZE_GLOBAL)
        if has_multi_op_fusion
        else (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE)
    )
    mid_elem_dt = (
        dtype
        if has_multi_op_fusion
        else (dtype if dtype == DType.FP32 else DType.FP32)
    )

    dag = AlgorithmicDAG(
        dag_id="two_pass_reduce_norm",
        name=f"{name} Reduction Graph",
        description=description,
        axes=[
            AxisSpec("Rows", rows, AxisRole.PARALLEL, (1, 2) if rows >= 64 else (1,)),
            AxisSpec("Cols", cols, AxisRole.REDUCTION, (cols,)),
        ],
        stages=[
            StageNode("reduce_stats", "Reduction Statistics Pass", StageKind.REDUCTION_LOOP, ("Rows", "Cols"), StageOpCounts(per_iter_ops=pass1_ops), p1_acc),
            StageNode("apply_norm", "Normalize & Epilogue Write", StageKind.SIMT_LOOP, ("Rows", "Cols"), StageOpCounts(per_iter_ops=pass2_ops), p2_acc),
        ],
        edges=[
            TensorEdge(
                edge_id="mid_row",
                src_stage_id="reduce_stats",
                dst_stage_id="apply_norm",
                indexed_axes=("Rows", "Cols"),
                elem_dtype=mid_elem_dt,
                allowed_residences=mid_residences,
            )
        ],
        block_threads_candidates=(128, 256, 512),
        vector_width_bytes_candidates=vec_cands,
        reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC),
        split_k_candidates=(1, 2, 4, 8),
    )
    return KernelSpec(
        op_id=op_id,
        name=name,
        domain=domain,
        difficulty=difficulty,
        config_id=config_id,
        description=description,
        tensors=tensors,
        candidate_dags=[dag],
        numerical_contract=NumericalContract(
            min_mul_dtype=dtype if dtype != DType.INT8 else DType.FP16,
            min_acc_dtype=DType.FP32,
        ),
    )


def make_router_or_sampling_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    rows: int,
    vocab_or_experts: int,
    dtype: DType,
    is_moe_router: bool = True,
    topk_val: int = 8,
) -> KernelSpec:
    """构造 MoE 路由门控 (Softmax + TopK + 专家槽位原子计数) 或大词表 Top-K/Top-P 核采样多阶段规格。"""
    if is_moe_router:
        k_eff = max(2, min(topk_val, vocab_or_experts))
        tensors = [
            TensorContract("RouterLogits", (rows, vocab_or_experts), dtype, role="input"),
            TensorContract("TopKWeights", (rows, k_eff), DType.FP32, role="output"),
            TensorContract("TopKIndices", (rows, k_eff), DType.INT32, role="output"),
            TensorContract("ExpertCounts", (vocab_or_experts,), DType.INT32, role="output"),
        ]
        dag = AlgorithmicDAG(
            dag_id="moe_router_topk_hist",
            name="Fused Router Softmax + TopK + Expert Histogram",
            description=description,
            axes=[
                AxisSpec("Tokens", rows, AxisRole.PARALLEL, (1, 4, 16) if rows >= 16 else (1,)),
                AxisSpec("Experts", vocab_or_experts, AxisRole.REDUCTION, (vocab_or_experts,)),
                AxisSpec("TopK", k_eff, AxisRole.PARALLEL, (k_eff,), grid_parallel=False),
            ],
            stages=[
                StageNode(
                    stage_id="router_softmax",
                    name="Pass 1 Router Logits Online Softmax",
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=("Tokens", "Experts"),
                    op_counts=StageOpCounts(per_iter_ops={"sfu_exp2": 1.0, "valu_f32": 2.0}),
                    accesses=[TensorAccessSpec("RouterLogits", "read", ("Tokens", "Experts"))],
                ),
                StageNode(
                    stage_id="topk_select_renorm",
                    name="Pass 2 Warp Top-K Selection & Weight Renorm",
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=("Tokens", "Experts"),
                    op_counts=StageOpCounts(
                        per_iter_ops={
                            "valu_f32": float(min(8, k_eff)),
                            "sfu_rcp": 1.0 / max(1, vocab_or_experts),
                        }
                    ),
                    accesses=[
                        TensorAccessSpec("TopKWeights", "write", ("Tokens", "TopK"), bytes_per_point=4.0),
                        TensorAccessSpec("TopKIndices", "write", ("Tokens", "TopK"), bytes_per_point=4.0),
                    ],
                ),
                StageNode(
                    stage_id="expert_slot_count",
                    name="Pass 3 Expert Token Slot Atomic Count",
                    kind=StageKind.GATHER_SCATTER,
                    active_axes=("Tokens", "TopK"),
                    op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 2.0}),
                    accesses=[
                        TensorAccessSpec("ExpertCounts", "atomic_add", ("Tokens", "TopK"), bytes_per_point=4.0),
                    ],
                ),
            ],
            edges=[
                TensorEdge(
                    edge_id="router_probs",
                    src_stage_id="router_softmax",
                    dst_stage_id="topk_select_renorm",
                    indexed_axes=("Tokens", "Experts"),
                    elem_dtype=DType.FP32,
                    allowed_residences=(
                        ResidencePolicy.REGISTER_RETAIN,
                        ResidencePolicy.SMEM_TILE,
                        ResidencePolicy.MATERIALIZE_GLOBAL,
                    ),
                )
            ],
            block_threads_candidates=(64, 128, 256),
            vector_width_bytes_candidates=(16, 8, 4) if vocab_or_experts * dtype.bytes_exact >= 16 else (4, 2),
            reduction_candidates=(
                ReductionPolicy.SMEM_PRIVATE_ATOMIC,
                ReductionPolicy.GLOBAL_ATOMIC_DIRECT,
                ReductionPolicy.WAVE_LEADER_ATOMIC,
            ),
        )
        return KernelSpec(
            op_id=op_id, name=name, domain=domain, difficulty=difficulty,
            config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag],
            numerical_contract=NumericalContract(min_mul_dtype=dtype, min_acc_dtype=DType.FP32),
            dynamic_stats=DynamicStats(
                atomic_hot_collision_ratio=0.25,
                atomic_hot_buckets=max(1, vocab_or_experts // 8),
                atomic_unique_buckets=vocab_or_experts,
            ),
        )

    # 大词表 Top-K / Top-P Radix Nucleus Sampling
    tensors = [
        TensorContract("Logits", (rows, vocab_or_experts), dtype, role="input"),
        TensorContract("SampledIds", (rows,), DType.INT32, role="output"),
        TensorContract("SampledLogProbs", (rows,), DType.FP32, role="output"),
    ]
    dag = AlgorithmicDAG(
        dag_id="radix_topk_topp_sample",
        name="Two-Stage Online Softmax + Radix Top-K/Top-P Sampling",
        description=description,
        axes=[
            AxisSpec("Rows", rows, AxisRole.PARALLEL, (1, 2) if rows >= 16 else (1,)),
            AxisSpec("Vocab", vocab_or_experts, AxisRole.REDUCTION, (vocab_or_experts,)),
        ],
        stages=[
            StageNode(
                stage_id="temp_softmax_stats",
                name="Pass 1 Temperature Scale & Online Softmax Stats",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("Rows", "Vocab"),
                op_counts=StageOpCounts(per_iter_ops={"sfu_exp2": 1.0, "valu_f32": 3.0}),
                accesses=[TensorAccessSpec("Logits", "read", ("Rows", "Vocab"), repeatable_on_reread=True)],
            ),
            StageNode(
                stage_id="radix_threshold_sample",
                name="Pass 2 Radix Bucket Prefix-Sum & Token Sample",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("Rows", "Vocab"),
                op_counts=StageOpCounts(
                    per_iter_ops={
                        "ialu_u32": 4.0,
                        "valu_f32": 3.0,
                        "sfu_log2": 1.0 / max(1, vocab_or_experts),
                    }
                ),
                accesses=[
                    TensorAccessSpec("SampledIds", "write", ("Rows",), bytes_per_point=4.0),
                    TensorAccessSpec("SampledLogProbs", "write", ("Rows",), bytes_per_point=4.0),
                ],
            ),
        ],
        edges=[
            TensorEdge(
                edge_id="vocab_probs",
                src_stage_id="temp_softmax_stats",
                dst_stage_id="radix_threshold_sample",
                indexed_axes=("Rows", "Vocab"),
                elem_dtype=DType.FP32,
                allowed_residences=(ResidencePolicy.REREAD_SOURCE, ResidencePolicy.MATERIALIZE_GLOBAL),
            )
        ],
        block_threads_candidates=(256, 512),
        vector_width_bytes_candidates=(16, 8, 4),
        reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC),
        split_k_candidates=(1, 2, 4, 8),
    )
    return KernelSpec(
        op_id=op_id, name=name, domain=domain, difficulty=difficulty,
        config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag],
        numerical_contract=NumericalContract(min_mul_dtype=dtype, min_acc_dtype=DType.FP32),
    )


def make_gemm_or_quant_gemm_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    m: int,
    n: int,
    k: int,
    act_dtype: DType,
    weight_dtype: Optional[DType] = None,
    batch_or_groups: int = 1,
    epilogue_ops: Optional[Dict[str, float]] = None,
    has_bias: bool = False,
    has_residual_epilogue: bool = False,
    is_gated_swiglu_epilogue: bool = False,
    has_tril_pack_epilogue: bool = False,
    has_sinusoidal_pre_stage: bool = False,
    has_pre_adaln_and_gate: bool = False,
    has_trie_mask: bool = False,
    topk_epilogue_k: int = 0,
    skew_ratio: float = 1.0,
    alignment_bytes: int = 128,
) -> KernelSpec:
    """构造稠密 GEMM、批量/专家 GEMM、W8A16/W4A16/FP8 在线反量化 GEMM 及多形态前置/后置融合规格。"""
    w_dt = weight_dtype or act_dtype
    is_quant_weight = w_dt in {DType.INT4, DType.INT8, DType.FP8_E4M3, DType.FP8_E5M2} and w_dt != act_dtype

    axes: List[AxisSpec] = []
    prefix: Tuple[str, ...] = ()
    if batch_or_groups > 1:
        axes.append(AxisSpec("G", batch_or_groups, AxisRole.EXPERT, (1,)))
        prefix = ("G",)

    m_tiles = tuple(sorted({t for t in (16, 32, 64, 128, 256) if t <= max(32, m * 2)}))
    n_tiles = (64, 128, 256) if n >= 256 else (32, 64, 128)
    k_tiles = (16, 32, 64) if act_dtype == DType.FP32 else (32, 64)
    axes.extend([
        AxisSpec("M", m, AxisRole.PARALLEL, m_tiles),
        AxisSpec("N", n, AxisRole.PARALLEL, n_tiles),
        AxisSpec("K", k, AxisRole.REDUCTION, k_tiles),
    ])

    has_second_stage = bool(epilogue_ops) or is_gated_swiglu_epilogue or has_tril_pack_epilogue or (topk_epilogue_k > 0)

    out_dt = DType.BF16 if act_dtype in {DType.FP8_E4M3, DType.INT8} and not is_quant_weight else (
        act_dtype if act_dtype in {DType.FP16, DType.BF16, DType.FP32, DType.FP64} else DType.BF16
    )

    stages: List[StageNode] = []
    edges: List[TensorEdge] = []
    tensors: List[TensorContract] = []

    if has_sinusoidal_pre_stage:
        tensors.append(TensorContract("Timesteps", prefix_shape(batch_or_groups, (m,)), DType.FP32, role="input", alignment_bytes=alignment_bytes))
        stages.append(
            StageNode(
                stage_id="sinusoidal_freq_embed",
                name="Stage 0 Sinusoidal Log-Freq Sin/Cos Embedding",
                kind=StageKind.SIMT_LOOP,
                active_axes=prefix + ("M", "K"),
                op_counts=StageOpCounts(per_iter_ops={"sfu_exp2": 0.5, "sfu_trig": 1.0, "vfma_f32": 2.0}),
                accesses=[
                    TensorAccessSpec("Timesteps", "read", prefix + ("M",), bytes_per_point=4.0),
                ],
            )
        )
        edges.append(
            TensorEdge(
                edge_id="sin_emb_act",
                src_stage_id="sinusoidal_freq_embed",
                dst_stage_id="gemm_main",
                indexed_axes=prefix + ("M", "K"),
                elem_dtype=act_dtype,
                allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL),
            )
        )
    elif has_pre_adaln_and_gate:
        tensors.extend([
            TensorContract("A", prefix_shape(batch_or_groups, (m, k)), act_dtype, role="input", alignment_bytes=alignment_bytes),
            TensorContract("AdaGamma", (k,), act_dtype, role="weight", alignment_bytes=alignment_bytes),
            TensorContract("ModScale", (k,), act_dtype, role="input", alignment_bytes=alignment_bytes),
            TensorContract("ModShift", (k,), act_dtype, role="input", alignment_bytes=alignment_bytes),
            TensorContract("GateScale", (n,), out_dt, role="input", alignment_bytes=alignment_bytes),
        ])
        stages.append(
            StageNode(
                stage_id="pre_adaln_mod",
                name="Stage 0 Pre-MLP LayerNorm & AdaLN Scale/Shift Modulation",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=prefix + ("M", "K"),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 6.0, "sfu_rsqrt": 1.0 / max(1, k)}),
                accesses=[
                    TensorAccessSpec("A", "read", prefix + ("M", "K")),
                    TensorAccessSpec("AdaGamma", "read", ("K",)),
                    TensorAccessSpec("ModScale", "read", ("K",)),
                    TensorAccessSpec("ModShift", "read", ("K",)),
                ],
            )
        )
        edges.append(
            TensorEdge(
                edge_id="adaln_act",
                src_stage_id="pre_adaln_mod",
                dst_stage_id="gemm_main",
                indexed_axes=prefix + ("M", "K"),
                elem_dtype=act_dtype,
                allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL),
            )
        )
    else:
        tensors.append(
            TensorContract("A", prefix_shape(batch_or_groups, (m, k)), act_dtype, role="input", alignment_bytes=alignment_bytes)
        )

    per_ops: Dict[str, float] = {"mma_auto": 2.0}
    if is_quant_weight:
        per_ops["cvt"] = 1.0 / max(1, min(m, 32))

    gemm_accesses: List[TensorAccessSpec] = []
    if not has_sinusoidal_pre_stage and not has_pre_adaln_and_gate:
        gemm_accesses.append(TensorAccessSpec("A", "read", prefix + ("M", "K"), can_stage_in_smem=True))
    if not has_tril_pack_epilogue:
        tensors.append(TensorContract("B", prefix_shape(batch_or_groups, (k, n)), w_dt, role="weight", alignment_bytes=alignment_bytes))
        gemm_accesses.append(TensorAccessSpec("B", "read", prefix + ("K", "N"), can_stage_in_smem=(not is_quant_weight)))
    else:
        # 对称自内积 A @ A^T：右操作数同源读取 A 的转置瓦片（共享全局冷读，片上双份缓冲）
        gemm_accesses.append(TensorAccessSpec("A", "read", prefix + ("N", "K"), can_stage_in_smem=True))

    if is_quant_weight:
        tensors.append(TensorContract("Scale", prefix_shape(batch_or_groups, (max(1, k // 128), n)), DType.FP32, role="weight"))
        gemm_accesses.append(TensorAccessSpec("Scale", "read", prefix + ("N",), bytes_per_point=4.0 * max(1, k // 128)))
    if not has_second_stage:
        gemm_accesses.append(TensorAccessSpec("C", "write", prefix + ("M", "N")))

    stages.append(
        StageNode(
            stage_id="gemm_main",
            name="Tiled Matrix Core Mainloop",
            kind=StageKind.MMA_LOOP,
            active_axes=prefix + ("M", "N", "K"),
            op_counts=StageOpCounts(per_iter_ops=per_ops),
            accesses=gemm_accesses,
        )
    )
    if is_quant_weight:
        edges.append(
            TensorEdge(
                edge_id="w_tile",
                src_stage_id="gemm_main",
                dst_stage_id="gemm_main",
                indexed_axes=prefix + ("K", "N"),
                elem_dtype=act_dtype if act_dtype != DType.INT8 else DType.BF16,
                compressed_dtype=w_dt,
                allowed_residences=(ResidencePolicy.SMEM_COMPRESSED, ResidencePolicy.SMEM_TILE),
            )
        )

    c_width = (
        max(1, n // 2)
        if is_gated_swiglu_epilogue
        else (max(1, (n * (n + 1)) // 2) if has_tril_pack_epilogue else (topk_epilogue_k if topk_epilogue_k > 0 else n))
    )
    tensors.append(
        TensorContract(
            "C",
            prefix_shape(batch_or_groups, (c_width,)) if has_tril_pack_epilogue else prefix_shape(batch_or_groups, (m, c_width)),
            out_dt,
            role="output",
            alignment_bytes=alignment_bytes,
        )
    )
    if topk_epilogue_k > 0:
        tensors.append(
            TensorContract("TopKIndices", prefix_shape(batch_or_groups, (m, topk_epilogue_k)), DType.INT32, role="output")
        )

    if has_second_stage:
        ep_ops = dict(epilogue_ops or {})
        if is_gated_swiglu_epilogue:
            ep_ops.setdefault("sfu_exp2", 0.5)
            ep_ops.setdefault("sfu_rcp", 0.5)
            ep_ops["vfma_f32"] = max(ep_ops.get("vfma_f32", 0.0), 1.5)
        if has_tril_pack_epilogue:
            ep_ops["ialu_u32"] = ep_ops.get("ialu_u32", 0.0) + 2.0
        if has_trie_mask:
            ep_ops["ialu_u32"] = ep_ops.get("ialu_u32", 0.0) + 2.0

        out_write_scale = (
            (c_width / float(max(1, m * n)))
            if has_tril_pack_epilogue
            else (c_width / float(max(1, n)))
        )
        ep_acc = [
            TensorAccessSpec(
                "C",
                "write",
                prefix + ("M", "N"),
                bytes_per_point=out_dt.bytes_exact * out_write_scale,
            )
        ]
        if topk_epilogue_k > 0:
            ep_acc.append(
                TensorAccessSpec(
                    "TopKIndices",
                    "write",
                    prefix + ("M", "N"),
                    bytes_per_point=4.0 * out_write_scale,
                )
            )
        if has_trie_mask:
            tensors.append(TensorContract("TrieMask", prefix_shape(batch_or_groups, (m, n)), DType.UINT8, role="input", alignment_bytes=alignment_bytes))
            tensors.append(TensorContract("ParentLogProbs", prefix_shape(batch_or_groups, (m,)), DType.FP32, role="input", alignment_bytes=alignment_bytes))
            ep_acc.append(TensorAccessSpec("TrieMask", "read", prefix + ("M", "N"), bytes_per_point=1.0))
            ep_acc.append(TensorAccessSpec("ParentLogProbs", "read", prefix + ("M",), bytes_per_point=4.0))
        if has_bias:
            tensors.append(TensorContract("Bias", prefix_shape(batch_or_groups, (n,)), out_dt, role="weight", alignment_bytes=alignment_bytes))
            ep_acc.append(TensorAccessSpec("Bias", "read", prefix + ("N",)))
        if has_pre_adaln_and_gate:
            ep_acc.append(TensorAccessSpec("GateScale", "read", ("N",)))
        if has_residual_epilogue:
            tensors.append(TensorContract("Residual", prefix_shape(batch_or_groups, (m, c_width)), out_dt, role="input", alignment_bytes=alignment_bytes))
            ep_acc.append(TensorAccessSpec("Residual", "read", prefix + ("M", "N"), bytes_per_point=out_dt.bytes_exact * out_write_scale))

        stages.append(
            StageNode(
                stage_id="epilogue",
                name="Fused Epilogue Activation / Reduction",
                kind=StageKind.REDUCTION_LOOP if topk_epilogue_k > 0 else StageKind.SIMT_LOOP,
                active_axes=prefix + ("M", "N"),
                op_counts=StageOpCounts(per_iter_ops=ep_ops or {"vfma_f32": 1.0}),
                accesses=ep_acc,
            )
        )

    mul_cands: Optional[Tuple[DType, ...]] = None
    if w_dt in {DType.FP8_E4M3, DType.FP8_E5M2}:
        mul_cands = (w_dt, DType.BF16, DType.FP16)
    elif is_quant_weight:
        mul_cands = (act_dtype if act_dtype in {DType.FP16, DType.BF16} else (DType.TF32 if act_dtype == DType.FP32 else DType.BF16),)

    dag = AlgorithmicDAG(
        dag_id="tiled_mma_gemm",
        name=f"{name} Tiled MMA",
        description=description,
        axes=axes,
        stages=stages,
        edges=edges,
        block_threads_candidates=(128, 256, 512) if (m >= 256 and n >= 256) else (128, 256),
        group_m_candidates=(1, 4, 8) if (m >= 64 and n >= 256) else (1,),
        pipeline_stages_candidates=(1, 2),
        wave_role_candidates=(WaveRoleMode.SAME_WAVE, WaveRoleMode.SPLIT_WAVE),
        wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
        movement_candidates=(MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS),
        vector_width_bytes_candidates=(16, 4) if alignment_bytes < 16 else (16,),
        swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR, SwizzleMode.SMEM_DST_XOR) if difficulty == Difficulty.COMPLEX else (SwizzleMode.GLOBAL_SRC_XOR,),
        reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC) if not (has_sinusoidal_pre_stage or has_pre_adaln_and_gate) else (ReductionPolicy.WAVE_SHUFFLE,),
        split_k_candidates=(1, 2, 4, 8) if (m <= 128 and not (has_sinusoidal_pre_stage or has_pre_adaln_and_gate)) else (1, 2),
        mul_dtype_candidates=mul_cands,
        use_fast_approx_trig_candidates=(False, True) if has_sinusoidal_pre_stage else (False,),
    )
    min_mul = DType.INT8 if (act_dtype == DType.INT8 and w_dt == DType.INT8) else (
        DType.TF32 if act_dtype == DType.FP32 else DType.FP16
    )
    return KernelSpec(
        op_id=op_id,
        name=name,
        domain=domain,
        difficulty=difficulty,
        config_id=config_id,
        description=description,
        tensors=tensors,
        candidate_dags=[dag],
        numerical_contract=NumericalContract(
            min_mul_dtype=min_mul,
            min_acc_dtype=DType.INT32 if min_mul == DType.INT8 else (DType.FP64 if act_dtype == DType.FP64 else DType.FP32),
        ),
        dynamic_stats=DynamicStats(sync_skew_ratio=skew_ratio),
    )


def make_mmoe_or_ple_experts_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    batch: int,
    d_in: int,
    d_out: int,
    num_experts: int,
    num_tasks: int,
    dtype: DType,
    is_ple_cgc: bool = False,
) -> KernelSpec:
    """构造多任务多专家网络 (MMoE / PLE CGC) 三阶段耦合规格：多专家投影 -> 多任务路由 Softmax -> 专家门控融合。"""
    experts_per_task = (
        max(2, (num_experts // 2) + (num_experts // max(2, num_tasks * 2)))
        if is_ple_cgc
        else num_experts
    )
    m_tiles = tuple(sorted({t for t in (16, 32, 64, 128) if t <= max(32, batch * 2)}))
    d_tiles = (64, 128, 256) if d_out >= 256 else (32, 64, 128)

    tensors = [
        TensorContract("SharedAct", (batch, d_in), dtype, role="input"),
        TensorContract("ExpertWeights", (num_experts, d_in, d_out), dtype, role="weight"),
        TensorContract("GateWeights", (num_tasks, d_in, experts_per_task), dtype, role="weight"),
        TensorContract("TaskOutputs", (batch, num_tasks, d_out), dtype, role="output"),
    ]
    exp_acc = [
        TensorAccessSpec("SharedAct", "read", ("M", "D_in"), can_stage_in_smem=True),
        TensorAccessSpec("ExpertWeights", "read", ("E", "D_in", "D_out"), can_stage_in_smem=True),
    ]
    exp_ops: Dict[str, float] = {"mma_auto": 2.0}
    if is_ple_cgc:
        tensors.append(TensorContract("ExpertBias", (num_experts, d_out), dtype, role="weight"))
        exp_acc.append(TensorAccessSpec("ExpertBias", "read", ("E", "D_out")))
        exp_ops["sfu_exp2"] = 1.0 / max(1, d_in)
        exp_ops["vfma_f32"] = 2.0 / max(1, d_in)

    dag = AlgorithmicDAG(
        dag_id="mmoe_ple_gated_experts",
        name=f"{name} Three-Stage Gated Expert Pipeline",
        description=description,
        axes=[
            AxisSpec("E", num_experts, AxisRole.EXPERT, (1,)),
            AxisSpec("M", batch, AxisRole.PARALLEL, m_tiles),
            AxisSpec("D_out", d_out, AxisRole.PARALLEL, d_tiles),
            AxisSpec("D_in", d_in, AxisRole.REDUCTION, (32, 64)),
            AxisSpec("T_task", num_tasks, AxisRole.PARALLEL, (num_tasks,)),
            AxisSpec("E_gate", experts_per_task, AxisRole.REDUCTION, (experts_per_task,), grid_parallel=False),
        ],
        stages=[
            StageNode(
                stage_id="expert_bank_gemm",
                name="Stage 1 Shared & Task-Specific Expert Bank Batched GEMM",
                kind=StageKind.MMA_LOOP,
                active_axes=("E", "M", "D_out", "D_in"),
                op_counts=StageOpCounts(per_iter_ops=exp_ops),
                accesses=exp_acc,
            ),
            StageNode(
                stage_id="multi_task_router_gate",
                name="Stage 2 Multi-Task CGC Gate Linear & Softmax",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("M", "T_task", "E_gate", "D_in"),
                op_counts=StageOpCounts(
                    per_iter_ops={"vfma_f32": 2.0, "sfu_exp2": 1.0 / max(1, d_in)}
                ),
                accesses=[
                    TensorAccessSpec("SharedAct", "read", ("M", "D_in"), can_stage_in_smem=True),
                    TensorAccessSpec("GateWeights", "read", ("T_task", "D_in", "E_gate"), can_stage_in_smem=True),
                ],
            ),
            StageNode(
                stage_id="task_expert_combine",
                name="Stage 3 Task-Specific Gated Expert Weighted Sum",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("M", "T_task", "D_out", "E_gate"),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 2.0}),
                accesses=[
                    TensorAccessSpec("TaskOutputs", "write", ("M", "T_task", "D_out")),
                ],
            ),
        ],
        edges=[
            TensorEdge(
                edge_id="expert_acts",
                src_stage_id="expert_bank_gemm",
                dst_stage_id="task_expert_combine",
                indexed_axes=("E", "M", "D_out"),
                elem_dtype=dtype,
                allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL),
            ),
            TensorEdge(
                edge_id="task_gate_probs",
                src_stage_id="multi_task_router_gate",
                dst_stage_id="task_expert_combine",
                indexed_axes=("M", "T_task", "E_gate"),
                elem_dtype=DType.FP32,
                allowed_residences=(
                    ResidencePolicy.REGISTER_RETAIN,
                    ResidencePolicy.SMEM_TILE,
                    ResidencePolicy.MATERIALIZE_GLOBAL,
                ),
            ),
        ],
        block_threads_candidates=(128, 256),
        group_m_candidates=(1, 4) if batch >= 64 else (1,),
        pipeline_stages_candidates=(1, 2),
        wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
        movement_candidates=(MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS),
        swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
    )
    k_mmoe_tiles = (16, 32, 64) if dtype == DType.FP32 else (32, 64)
    dag_unfolded = AlgorithmicDAG(
        dag_id="unfused_bmm_transpose_mmoe",
        name=f"{name} Unfolded Expand + BMM + Transpose Baseline",
        description="按框架默认逐算子执行输入广播物化、批量专家投影、门控归一化、跨维转置拷贝与加权合并",
        axes=[
            AxisSpec("E", num_experts, AxisRole.EXPERT, (1,)),
            AxisSpec("M", batch, AxisRole.PARALLEL, m_tiles),
            AxisSpec("D_out", d_out, AxisRole.PARALLEL, d_tiles),
            AxisSpec("D_in", d_in, AxisRole.REDUCTION, k_mmoe_tiles),
            AxisSpec("D_in_p", d_in, AxisRole.PARALLEL, (min(d_in, 128),)),
            AxisSpec("T_task", num_tasks, AxisRole.PARALLEL, (num_tasks,)),
            AxisSpec("E_gate", experts_per_task, AxisRole.REDUCTION, (experts_per_task,), grid_parallel=False),
            AxisSpec("E_gate_p", experts_per_task, AxisRole.PARALLEL, (experts_per_task,)),
        ],
        stages=[
            StageNode(
                stage_id="expand_expert_act",
                name="Pass 0 Broadcast & Contiguous Pack SharedAct [E, M, D_in]",
                kind=StageKind.SIMT_LOOP,
                active_axes=("E", "M", "D_in_p"),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 2.0}),
                accesses=[TensorAccessSpec("SharedAct", "read", ("M", "D_in_p"))],
            ),
            StageNode(
                stage_id="expert_bank_gemm",
                name="Pass 1 Expert Bank Batched GEMM",
                kind=StageKind.MMA_LOOP,
                active_axes=("E", "M", "D_out", "D_in"),
                op_counts=StageOpCounts(per_iter_ops=exp_ops),
                accesses=exp_acc,
            ),
            StageNode(
                stage_id="multi_task_router_gate",
                name="Pass 2 Multi-Task Gate Linear & Softmax",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("M", "T_task", "E_gate", "D_in"),
                op_counts=StageOpCounts(
                    per_iter_ops={"vfma_f32": 2.0, "sfu_exp2": 1.0 / max(1, d_in)}
                ),
                accesses=[
                    TensorAccessSpec("SharedAct", "read", ("M", "D_in"), can_stage_in_smem=True),
                    TensorAccessSpec("GateWeights", "read", ("T_task", "D_in", "E_gate"), can_stage_in_smem=True),
                ],
            ),
            StageNode(
                stage_id="transpose_expert_acts",
                name="Pass 3 Non-Contiguous Expert Transpose Pack [M, E_gate, D_out]",
                kind=StageKind.SIMT_LOOP,
                active_axes=("M", "E_gate_p", "D_out"),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 4.0}),
                accesses=[],
            ),
            StageNode(
                stage_id="task_expert_combine",
                name="Pass 4 Task-Specific Gated Expert Combine BMM",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("M", "T_task", "D_out", "E_gate"),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 2.0}),
                accesses=[
                    TensorAccessSpec("TaskOutputs", "write", ("M", "T_task", "D_out")),
                ],
            ),
        ],
        edges=[
            TensorEdge(
                edge_id="exp_in_pack",
                src_stage_id="expand_expert_act",
                dst_stage_id="expert_bank_gemm",
                indexed_axes=("E", "M", "D_in_p"),
                elem_dtype=dtype,
                allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
            ),
            TensorEdge(
                edge_id="expert_acts",
                src_stage_id="expert_bank_gemm",
                dst_stage_id="transpose_expert_acts",
                indexed_axes=("E", "M", "D_out"),
                elem_dtype=dtype,
                allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
            ),
            TensorEdge(
                edge_id="expert_acts_trans",
                src_stage_id="transpose_expert_acts",
                dst_stage_id="task_expert_combine",
                indexed_axes=("M", "E_gate_p", "D_out"),
                elem_dtype=dtype,
                allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
            ),
            TensorEdge(
                edge_id="task_gate_probs",
                src_stage_id="multi_task_router_gate",
                dst_stage_id="task_expert_combine",
                indexed_axes=("M", "T_task", "E_gate"),
                elem_dtype=DType.FP32,
                allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
            ),
        ],
        block_threads_candidates=(128, 256),
        pipeline_stages_candidates=(1, 2),
        wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
        movement_candidates=(MovementEngine.BSM_DIRECT,),
        swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
        is_framework_baseline=True,
    )
    return KernelSpec(
        op_id=op_id,
        name=name,
        domain=domain,
        difficulty=difficulty,
        config_id=config_id,
        description=description,
        tensors=tensors,
        candidate_dags=[dag, dag_unfolded],
        numerical_contract=NumericalContract(
            min_mul_dtype=DType.TF32 if dtype == DType.FP32 else DType.FP16,
            min_acc_dtype=DType.FP32,
        ),
    )


def make_two_stage_lowrank_or_lora_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    m: int,
    d_in: int,
    rank_r: int,
    d_out: int,
    dtype: DType,
    batch_or_groups: int = 1,
    is_dcnv2_cross: bool = False,
) -> KernelSpec:
    """构造两阶段低秩矩阵链算子规格（DCN-v2 低秩特征交叉 X0*(U(V^T X_l)+b)+X_l 或多适配器 Batched LoRA A->B）。"""
    prefix: Tuple[str, ...] = ("G",) if batch_or_groups > 1 else ()
    axes: List[AxisSpec] = []
    if batch_or_groups > 1:
        axes.append(AxisSpec("G", batch_or_groups, AxisRole.EXPERT, (1,)))
    m_tiles = tuple(sorted({t for t in (16, 32, 64, 128) if t <= max(32, m * 2)}))
    din_tiles = (16, 32, 64) if dtype == DType.FP32 else (32, 64)
    r_tiles = tuple(sorted({min(rank_r, t) for t in ((16, 32, 64) if dtype == DType.FP32 else (32, 64))}))
    axes.extend([
        AxisSpec("M", m, AxisRole.PARALLEL, m_tiles),
        AxisSpec("D_out", d_out, AxisRole.PARALLEL, (64, 128, 256) if d_out >= 256 else (32, 64, 128)),
        AxisSpec("D_in", d_in, AxisRole.REDUCTION, din_tiles),
        AxisSpec("R", rank_r, AxisRole.REDUCTION, r_tiles),
    ])

    tensors = [
        TensorContract("X_in", prefix_shape(batch_or_groups, (m, d_in)), dtype, role="input"),
        TensorContract("W_down", prefix_shape(batch_or_groups, (d_in, rank_r)), dtype, role="weight"),
        TensorContract("W_up", prefix_shape(batch_or_groups, (rank_r, d_out)), dtype, role="weight"),
        TensorContract("Residual", prefix_shape(batch_or_groups, (m, d_out)), dtype, role="input"),
        TensorContract("Out", prefix_shape(batch_or_groups, (m, d_out)), dtype, role="output"),
    ]
    stage2_acc = [
        TensorAccessSpec("W_up", "read", prefix + ("R", "D_out"), can_stage_in_smem=True),
        TensorAccessSpec("Residual", "read", prefix + ("M", "D_out")),
        TensorAccessSpec("Out", "write", prefix + ("M", "D_out")),
    ]
    if is_dcnv2_cross:
        tensors.append(TensorContract("X0_base", prefix_shape(batch_or_groups, (m, d_out)), dtype, role="input"))
        tensors.append(TensorContract("Bias", prefix_shape(batch_or_groups, (d_out,)), dtype, role="weight"))
        stage2_acc.append(TensorAccessSpec("X0_base", "read", prefix + ("M", "D_out")))
        stage2_acc.append(TensorAccessSpec("Bias", "read", prefix + ("D_out",)))

    dag = AlgorithmicDAG(
        dag_id="two_stage_lowrank_chain",
        name=f"{name} Two-Stage Chain",
        description=description,
        axes=axes,
        stages=[
            StageNode(
                stage_id="lowrank_down",
                name="Stage 1 Low-Rank Contraction (X @ W_down)",
                kind=StageKind.MMA_LOOP,
                active_axes=prefix + ("M", "R", "D_in"),
                op_counts=StageOpCounts(per_iter_ops={"mma_auto": 2.0}),
                accesses=[
                    TensorAccessSpec("X_in", "read", prefix + ("M", "D_in"), can_stage_in_smem=True),
                    TensorAccessSpec("W_down", "read", prefix + ("D_in", "R"), can_stage_in_smem=True),
                ],
            ),
            StageNode(
                stage_id="lowrank_up_epilogue",
                name="Stage 2 Low-Rank Expansion & Cross/Residual Fusion",
                kind=StageKind.MMA_LOOP,
                active_axes=prefix + ("M", "D_out", "R"),
                op_counts=StageOpCounts(
                    per_iter_ops={
                        "mma_auto": 2.0,
                        "vfma_f32": (3.0 if is_dcnv2_cross else 1.0) / max(1, rank_r),
                    }
                ),
                accesses=stage2_acc,
            ),
        ],
        edges=[
            TensorEdge(
                edge_id="latent_z",
                src_stage_id="lowrank_down",
                dst_stage_id="lowrank_up_epilogue",
                indexed_axes=prefix + ("M", "R"),
                elem_dtype=dtype,
                allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL),
            )
        ],
        block_threads_candidates=(128, 256),
        group_m_candidates=(1, 4) if m >= 64 else (1,),
        pipeline_stages_candidates=(1, 2),
        wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
        movement_candidates=(MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS),
        swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
    )
    return KernelSpec(
        op_id=op_id, name=name, domain=domain, difficulty=difficulty,
        config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag],
        numerical_contract=NumericalContract(
            min_mul_dtype=DType.TF32 if dtype == DType.FP32 else DType.FP16,
            min_acc_dtype=DType.FP32,
        ),
    )


def make_chunked_vocab_logprob_entropy_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    num_tokens: int,
    hidden_dim: int,
    vocab_size: int,
    num_vocab_chunks: int,
    dtype: DType,
) -> KernelSpec:
    """构造大词表分块免物化线性投影 + 在线 LogSumExp & 交叉熵二阶段归约规格（含全量物化对照 DAG）。"""
    v_sub = math.ceil(vocab_size / max(1, num_vocab_chunks))
    act_dt = DType.BF16 if dtype == DType.FP32 else dtype
    m_tiles = tuple(sorted({t for t in (32, 64, 128) if t <= max(32, num_tokens * 2)}))

    tensors = [
        TensorContract("Hidden", (num_tokens, hidden_dim), act_dt, role="input"),
        TensorContract("VocabWeight", (num_vocab_chunks, hidden_dim, v_sub), act_dt, role="weight"),
        TensorContract("TargetIds", (num_tokens,), DType.INT64, role="input"),
        TensorContract("TokenLogProbs", (num_tokens,), DType.FP32, role="output"),
        TensorContract("TokenEntropy", (num_tokens,), DType.FP32, role="output"),
    ]

    dag_chunked = AlgorithmicDAG(
        dag_id="chunked_vocab_online_lse_entropy",
        name="Chunked Vocab Non-Materialized GEMM + 2-Stage LSE/Entropy Merge",
        description="按词表分块片上计算局部 (max, sum_exp, sum_x_exp) -> 二阶段跨分块精确合并 LogProb 与香农熵",
        axes=[
            AxisSpec("V_chunk", num_vocab_chunks, AxisRole.EXPERT, (1,)),
            AxisSpec("M", num_tokens, AxisRole.PARALLEL, m_tiles),
            AxisSpec("V_sub", v_sub, AxisRole.PARALLEL, (128, 256)),
            AxisSpec("K", hidden_dim, AxisRole.REDUCTION, (32, 64)),
        ],
        stages=[
            StageNode(
                stage_id="vocab_chunk_gemm_lse",
                name="Stage 1 Vocab-Tile MMA & Online Partial LSE/Entropy",
                kind=StageKind.MMA_LOOP,
                active_axes=("V_chunk", "M", "V_sub", "K"),
                op_counts=StageOpCounts(
                    per_iter_ops={
                        "mma_auto": 2.0,
                        "sfu_exp2": 1.0 / max(1, hidden_dim),
                        "valu_f32": 3.0 / max(1, hidden_dim),
                    }
                ),
                accesses=[
                    TensorAccessSpec("Hidden", "read", ("M", "K"), can_stage_in_smem=True),
                    TensorAccessSpec("VocabWeight", "read", ("V_chunk", "K", "V_sub"), can_stage_in_smem=True),
                    TensorAccessSpec("TargetIds", "read", ("M",), bytes_per_point=8.0),
                ],
            ),
            StageNode(
                stage_id="cross_chunk_lse_entropy_merge",
                name="Stage 2 Cross-Vocab-Chunk Exact LSE & Entropy Merge",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("M", "V_chunk"),
                op_counts=StageOpCounts(
                    per_iter_ops={"sfu_exp2": 2.0, "sfu_log2": 1.0, "vfma_f32": 5.0}
                ),
                accesses=[
                    TensorAccessSpec("TokenLogProbs", "write", ("M",), bytes_per_point=4.0),
                    TensorAccessSpec("TokenEntropy", "write", ("M",), bytes_per_point=4.0),
                ],
            ),
        ],
        edges=[
            TensorEdge(
                edge_id="partial_lse_stats",
                src_stage_id="vocab_chunk_gemm_lse",
                dst_stage_id="cross_chunk_lse_entropy_merge",
                indexed_axes=("V_chunk", "M"),
                elem_dtype=DType.FP32,
                elements_per_point=4.0,
                allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
            )
        ],
        block_threads_candidates=(128, 256),
        group_m_candidates=(1, 4, 8),
        pipeline_stages_candidates=(2,),
        wave_role_candidates=(WaveRoleMode.SAME_WAVE, WaveRoleMode.PINGPONG_WAVE_GROUP),
        wait_policy_candidates=(WaitPolicy.DEFERRED,),
        movement_candidates=(MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS),
        swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
    )

    dag_materialized = AlgorithmicDAG(
        dag_id="materialized_full_logits_ce",
        name="Materialized Full [M, V] Logits + CrossEntropy",
        description="先物化完整 [M, 151936] Logits 至全局显存，再启动独立词表归约核",
        axes=[
            AxisSpec("V_chunk", num_vocab_chunks, AxisRole.EXPERT, (1,)),
            AxisSpec("M", num_tokens, AxisRole.PARALLEL, m_tiles),
            AxisSpec("V_sub", v_sub, AxisRole.PARALLEL, (128, 256)),
            AxisSpec("K", hidden_dim, AxisRole.REDUCTION, (32, 64)),
        ],
        stages=[
            StageNode(
                stage_id="full_logits_gemm",
                name="Pass 1 Materialize Full Vocab Logits",
                kind=StageKind.MMA_LOOP,
                active_axes=("V_chunk", "M", "V_sub", "K"),
                op_counts=StageOpCounts(per_iter_ops={"mma_auto": 2.0}),
                accesses=[
                    TensorAccessSpec("Hidden", "read", ("M", "K"), can_stage_in_smem=True),
                    TensorAccessSpec("VocabWeight", "read", ("V_chunk", "K", "V_sub"), can_stage_in_smem=True),
                ],
            ),
            StageNode(
                stage_id="full_logits_lse_entropy",
                name="Pass 2 Full-Vocab Softmax & Entropy Reduction",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("M", "V_chunk", "V_sub"),
                reduction_axes=("V_chunk", "V_sub"),
                op_counts=StageOpCounts(per_iter_ops={"sfu_exp2": 1.0, "sfu_log2": 1.0 / max(1, vocab_size), "vfma_f32": 3.0}),
                accesses=[
                    TensorAccessSpec("TargetIds", "read", ("M",), bytes_per_point=8.0),
                    TensorAccessSpec("TokenLogProbs", "write", ("M",), bytes_per_point=4.0),
                    TensorAccessSpec("TokenEntropy", "write", ("M",), bytes_per_point=4.0),
                ],
            ),
        ],
        edges=[
            TensorEdge(
                edge_id="full_logits_buf",
                src_stage_id="full_logits_gemm",
                dst_stage_id="full_logits_lse_entropy",
                indexed_axes=("V_chunk", "M", "V_sub"),
                elem_dtype=act_dt,
                allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
            )
        ],
        group_m_candidates=(1, 8),
        pipeline_stages_candidates=(1, 2),
        wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
        movement_candidates=(MovementEngine.BSM_DIRECT,),
        swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
        is_framework_baseline=True,
    )

    return KernelSpec(
        op_id=op_id,
        name=name,
        domain=domain,
        difficulty=difficulty,
        config_id=config_id,
        description=description,
        tensors=tensors,
        candidate_dags=[dag_chunked, dag_materialized],
        numerical_contract=NumericalContract(min_mul_dtype=DType.FP16, min_acc_dtype=DType.FP32),
    )


def make_mamba2_ssd_chunk_scan_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    num_chunks: int,
    chunk_len: int,
    n_heads: int,
    head_dim: int,
    state_dim: int,
    dtype: DType,
) -> KernelSpec:
    """构造 Mamba-2 SSD 三阶段耦合核规格：块内对角 MMA + 跨块指数衰减状态递推扫描 + 状态至输出投影。"""
    act_dt = DType.BF16 if dtype == DType.FP32 else dtype
    bg = n_heads * num_chunks
    state_total_elems = n_heads * head_dim * state_dim

    tensors = [
        TensorContract("X", (n_heads, num_chunks, chunk_len, head_dim), act_dt, role="input"),
        TensorContract("B_ssm", (n_heads, num_chunks, chunk_len, state_dim), act_dt, role="input"),
        TensorContract("C_ssm", (n_heads, num_chunks, chunk_len, state_dim), act_dt, role="input"),
        TensorContract("DecayCumsumA", (n_heads, num_chunks, chunk_len), DType.FP32, role="input"),
        TensorContract("FinalState", (n_heads, head_dim, state_dim), DType.FP32, role="output"),
        TensorContract("Out", (n_heads, num_chunks, chunk_len, head_dim), act_dt, role="output"),
    ]

    dag = AlgorithmicDAG(
        dag_id="mamba2_ssd_three_stage",
        name="Mamba-2 SSD Intra-Chunk MMA + Inter-Chunk State Scan + Off-Diag Proj",
        description=description,
        axes=[
            AxisSpec("HC", bg, AxisRole.BATCH, (1,)),
            AxisSpec("L_c", chunk_len, AxisRole.PARALLEL, (64, 128)),
            AxisSpec("P", head_dim, AxisRole.PARALLEL, (64, head_dim)),
            AxisSpec("N_s", state_dim, AxisRole.REDUCTION, (32, 64)),
            AxisSpec("HPN", state_total_elems, AxisRole.PARALLEL, (256, 512)),
            AxisSpec("C_seq", num_chunks, AxisRole.REDUCTION, (num_chunks,), grid_parallel=False),
        ],
        stages=[
            StageNode(
                stage_id="ssd_intra_chunk_mma",
                name="Stage 1 Intra-Chunk Diagonal MMA & Local Chunk State",
                kind=StageKind.MMA_LOOP,
                active_axes=("HC", "L_c", "P", "N_s"),
                op_counts=StageOpCounts(
                    per_iter_ops={"mma_auto": 4.0, "sfu_exp2": 1.0 / max(1, state_dim)}
                ),
                accesses=[
                    TensorAccessSpec("X", "read", ("HC", "L_c", "P"), can_stage_in_smem=True),
                    TensorAccessSpec("B_ssm", "read", ("HC", "L_c", "N_s"), can_stage_in_smem=True),
                    TensorAccessSpec("C_ssm", "read", ("HC", "L_c", "N_s"), can_stage_in_smem=True),
                    TensorAccessSpec("DecayCumsumA", "read", ("HC", "L_c"), bytes_per_point=4.0),
                ],
            ),
            StageNode(
                stage_id="ssd_inter_chunk_state_scan",
                name="Stage 2 Inter-Chunk Recurrent State Decay Scan",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("HPN", "C_seq"),
                op_counts=StageOpCounts(
                    per_iter_ops={"sfu_exp2": 1.0, "vfma_f32": 2.0},
                    serial_dep_unit="vfma_f32",
                    serial_dep_steps_per_iter=2.0,
                ),
                accesses=[
                    TensorAccessSpec("FinalState", "write", ("HPN",), bytes_per_point=4.0),
                ],
            ),
            StageNode(
                stage_id="ssd_state_offdiag_proj",
                name="Stage 3 Carried-State Off-Diagonal MMA & Output Accum",
                kind=StageKind.MMA_LOOP,
                active_axes=("HC", "L_c", "P", "N_s"),
                op_counts=StageOpCounts(
                    per_iter_ops={
                        "mma_auto": 2.0,
                        "sfu_exp2": 1.0 / max(1, state_dim),
                        "vfma_f32": 2.0 / max(1, state_dim),
                    }
                ),
                accesses=[
                    TensorAccessSpec("C_ssm", "read", ("HC", "L_c", "N_s"), can_stage_in_smem=True),
                    TensorAccessSpec("Out", "write", ("HC", "L_c", "P")),
                ],
            ),
        ],
        edges=[
            TensorEdge(
                edge_id="chunk_local_states",
                src_stage_id="ssd_intra_chunk_mma",
                dst_stage_id="ssd_inter_chunk_state_scan",
                indexed_axes=("HC", "P"),
                elem_dtype=act_dt,
                elements_per_point=float(state_dim),
                allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL),
            ),
            TensorEdge(
                edge_id="scanned_chunk_states",
                src_stage_id="ssd_inter_chunk_state_scan",
                dst_stage_id="ssd_state_offdiag_proj",
                indexed_axes=("HC", "P"),
                elem_dtype=act_dt,
                elements_per_point=float(state_dim),
                allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL),
            ),
        ],
        block_threads_candidates=(128, 256),
        pipeline_stages_candidates=(1, 2),
        wave_role_candidates=(WaveRoleMode.SAME_WAVE, WaveRoleMode.PINGPONG_WAVE_GROUP),
        wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
        movement_candidates=(MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS),
        swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
        reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC),
        split_k_candidates=(1, 2),
    )
    return KernelSpec(
        op_id=op_id, name=name, domain=domain, difficulty=difficulty,
        config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag],
        numerical_contract=NumericalContract(min_mul_dtype=DType.FP16, min_acc_dtype=DType.FP32),
    )


def make_sequential_scan_or_raster_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    batch_or_tiles: int,
    steps: int,
    hidden_or_pix: int,
    dtype: DType,
    is_3dgs_raster: bool = False,
    skew_ratio: float = 1.0,
) -> KernelSpec:
    """构造含非结合循环携带状态依赖链的串行步进核（DIEN AUGRU 门控递推扫描或 3DGS 前向透射率积分渲染）。"""
    if not is_3dgs_raster:
        tensors = [
            TensorContract("SeqGatesProj", (batch_or_tiles, steps, 3 * hidden_or_pix), dtype, role="input"),
            TensorContract("AttnScores", (batch_or_tiles, steps), dtype, role="input"),
            TensorContract("InitState", (batch_or_tiles, hidden_or_pix), dtype, role="input"),
            TensorContract("WeightHH", (hidden_or_pix, 3 * hidden_or_pix), dtype, role="weight"),
            TensorContract("HiddenSeqOut", (batch_or_tiles, steps, hidden_or_pix), dtype, role="output"),
            TensorContract("FinalState", (batch_or_tiles, hidden_or_pix), dtype, role="output"),
        ]
        dag = AlgorithmicDAG(
            dag_id="augru_sequential_gate_scan",
            name="DIEN AUGRU Sequential Gate-Recurrent Scan",
            description=description,
            axes=[
                AxisSpec("B", batch_or_tiles, AxisRole.BATCH, (1, 2, 4) if batch_or_tiles >= 64 else (1,)),
                AxisSpec("D", hidden_or_pix, AxisRole.PARALLEL, (min(hidden_or_pix, 64), hidden_or_pix)),
                AxisSpec("Steps", steps, AxisRole.REDUCTION, (steps,), grid_parallel=False),
            ],
            stages=[
                StageNode(
                    stage_id="augru_step_loop",
                    name="Sequential Attention-Updating GRU Recurrence",
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=("B", "D", "Steps"),
                    op_counts=StageOpCounts(
                        per_iter_ops={
                            "vfma_f32": 6.0 + 2.0 * min(hidden_or_pix, 64) / 32.0,
                            "sfu_exp2": 2.0,
                            "sfu_tanh": 1.0,
                        },
                        serial_dep_unit="sfu_tanh",
                        serial_dep_steps_per_iter=2.0,
                    ),
                    accesses=[
                        TensorAccessSpec("SeqGatesProj", "read", ("B", "Steps", "D"), bytes_per_point=3.0 * dtype.bytes_exact),
                        TensorAccessSpec("AttnScores", "read", ("B", "Steps"), bytes_per_point=dtype.bytes_exact),
                        TensorAccessSpec("InitState", "read", ("B", "D")),
                        TensorAccessSpec("WeightHH", "read", ("D",), bytes_per_point=3.0 * hidden_or_pix * dtype.bytes_exact, can_stage_in_smem=True),
                        TensorAccessSpec("HiddenSeqOut", "read_write" if False else "write", ("B", "Steps", "D")),
                        TensorAccessSpec("FinalState", "write", ("B", "D")),
                    ],
                )
            ],
            block_threads_candidates=(64, 128, 256),
            movement_candidates=(MovementEngine.LSU_SCALAR_VEC, MovementEngine.LDG_STS),
            vector_width_bytes_candidates=(16, 8, 4),
            swizzle_candidates=(SwizzleMode.PADDING, SwizzleMode.NONE),
            reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC),
            split_k_candidates=(1, 4),
        )
        return KernelSpec(
            op_id=op_id, name=name, domain=domain, difficulty=difficulty,
            config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag],
            numerical_contract=NumericalContract(
                min_mul_dtype=dtype if dtype != DType.INT8 else DType.FP16,
                min_acc_dtype=DType.FP32,
            ),
            dynamic_stats=DynamicStats(sync_skew_ratio=skew_ratio),
        )

    # 3DGS Tile Alpha Blending Forward Rasterizer (16x16 = 256 pixels per screen tile)
    num_gauss = max(65536, batch_or_tiles * 32)
    tensors = [
        TensorContract("TileGaussianIds", (batch_or_tiles, steps), DType.INT32, role="input"),
        TensorContract("GaussianParams", (num_gauss, 16), dtype, role="input"),
        TensorContract("RenderedImage", (batch_or_tiles, hidden_or_pix, 4), dtype, role="output"),
    ]
    dag = AlgorithmicDAG(
        dag_id="tile_smem_alpha_raster",
        name="3DGS Shared-Memory Batch-Prefetch Alpha Rasterizer",
        description=description,
        axes=[
            AxisSpec("Tiles", batch_or_tiles, AxisRole.PARALLEL, (1,)),
            AxisSpec("Pix", hidden_or_pix, AxisRole.PARALLEL, (hidden_or_pix,)),
            AxisSpec("Splats", steps, AxisRole.REDUCTION, (min(steps, 32), steps), grid_parallel=False),
        ],
        stages=[
            StageNode(
                stage_id="alpha_transmittance_loop",
                name="Cooperative Gaussian SMEM Load & Front-to-Back Alpha Blend",
                kind=StageKind.SIMT_LOOP,
                active_axes=("Tiles", "Pix", "Splats"),
                op_counts=StageOpCounts(
                    per_iter_ops={"sfu_exp2": 1.0, "vfma_f32": 6.0},
                    serial_dep_unit="vfma_f32",
                    serial_dep_steps_per_iter=1.0,
                ),
                accesses=[
                    TensorAccessSpec("TileGaussianIds", "read", ("Tiles", "Splats"), bytes_per_point=4.0),
                    TensorAccessSpec("GaussianParams", "read", ("Tiles", "Splats"), bytes_per_point=16.0 * dtype.bytes_exact, can_stage_in_smem=True, is_indirect_gather=True),
                    TensorAccessSpec("RenderedImage", "write", ("Tiles", "Pix"), bytes_per_point=4.0 * dtype.bytes_exact),
                ],
            )
        ],
        block_threads_candidates=(256,),
        pipeline_stages_candidates=(1, 2),
        wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
        movement_candidates=(MovementEngine.LDG_STS, MovementEngine.BSM_DIRECT),
        vector_width_bytes_candidates=(16, 4),
        swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR, SwizzleMode.NONE),
        reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC),
        split_k_candidates=(1, 2),
    )
    return KernelSpec(
        op_id=op_id, name=name, domain=domain, difficulty=difficulty,
        config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag],
        numerical_contract=NumericalContract(
            min_mul_dtype=DType.FP32 if dtype == DType.FP32 else DType.FP16,
            min_acc_dtype=DType.FP32,
        ),
        dynamic_stats=DynamicStats(
            working_set_hot_bytes=num_gauss * 16.0 * dtype.bytes_exact * 0.20,
            sync_skew_ratio=skew_ratio,
        ),
    )


def make_senet_squeeze_excitation_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    batch: int,
    num_fields: int,
    emb_dim: int,
    dtype: DType,
) -> KernelSpec:
    """构造 FiBiNET SENet 三阶段耦合核：特征域均值挤压池化 -> 两层瓶颈门控激励 -> 特征域动态重加权。"""
    r_bot = max(8, num_fields // 4)
    tensors = [
        TensorContract("FieldEmb", (batch, num_fields, emb_dim), dtype, role="input"),
        TensorContract("SE_W1", (num_fields, r_bot), dtype, role="weight"),
        TensorContract("SE_W2", (r_bot, num_fields), dtype, role="weight"),
        TensorContract("OutEmb", (batch, num_fields, emb_dim), dtype, role="output"),
    ]
    dag = AlgorithmicDAG(
        dag_id="senet_three_stage_fused",
        name="Fused Squeeze Pool + Bottleneck Gate + Field Reweight",
        description=description,
        axes=[
            AxisSpec("B", batch, AxisRole.BATCH, (1, 4, 16) if batch >= 64 else (1,)),
            AxisSpec("F", num_fields, AxisRole.PARALLEL, (num_fields,)),
            AxisSpec("D", emb_dim, AxisRole.REDUCTION, (emb_dim,)),
            AxisSpec("R_bot", r_bot, AxisRole.REDUCTION, (r_bot,), grid_parallel=False),
        ],
        stages=[
            StageNode(
                stage_id="field_mean_squeeze",
                name="Stage 1 Per-Field Embedding Mean Pooling",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("B", "F", "D"),
                op_counts=StageOpCounts(per_iter_ops={"valu_f32": 1.0}),
                accesses=[TensorAccessSpec("FieldEmb", "read", ("B", "F", "D"), repeatable_on_reread=True)],
            ),
            StageNode(
                stage_id="se_excitation_mlp",
                name="Stage 2 Two-Layer Bottleneck Excitation + Sigmoid",
                kind=StageKind.SIMT_LOOP,
                active_axes=("B", "F", "R_bot"),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 4.0, "sfu_exp2": 1.0 / max(1, r_bot)}),
                accesses=[
                    TensorAccessSpec("SE_W1", "read", ("F", "R_bot"), can_stage_in_smem=True),
                    TensorAccessSpec("SE_W2", "read", ("R_bot", "F"), can_stage_in_smem=True),
                ],
            ),
            StageNode(
                stage_id="field_reweight",
                name="Stage 3 Field-Wise Dynamic Gate Multiplication",
                kind=StageKind.SIMT_LOOP,
                active_axes=("B", "F", "D"),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
                accesses=[TensorAccessSpec("OutEmb", "write", ("B", "F", "D"))],
            ),
        ],
        edges=[
            TensorEdge(
                edge_id="squeezed_stats",
                src_stage_id="field_mean_squeeze",
                dst_stage_id="se_excitation_mlp",
                indexed_axes=("B", "F"),
                elem_dtype=DType.FP32,
                allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL),
            ),
            TensorEdge(
                edge_id="retained_emb",
                src_stage_id="field_mean_squeeze",
                dst_stage_id="field_reweight",
                indexed_axes=("B", "F", "D"),
                elem_dtype=dtype,
                allowed_residences=(
                    ResidencePolicy.REGISTER_RETAIN,
                    ResidencePolicy.REREAD_SOURCE,
                    ResidencePolicy.MATERIALIZE_GLOBAL,
                ),
            ),
        ],
        block_threads_candidates=(128, 256),
        movement_candidates=(MovementEngine.LSU_SCALAR_VEC, MovementEngine.LDG_STS),
        vector_width_bytes_candidates=(16, 8, 4),
    )
    return KernelSpec(
        op_id=op_id, name=name, domain=domain, difficulty=difficulty,
        config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag],
        numerical_contract=NumericalContract(
            min_mul_dtype=DType.FP32 if dtype == DType.FP32 else DType.FP16,
            min_acc_dtype=DType.FP32,
        ),
    )


def make_attention_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    batch: int,
    h_q: int,
    h_kv: int,
    s_q: int,
    s_kv: int,
    head_dim: int,
    q_dtype: DType,
    kv_dtype: Optional[DType] = None,
    is_causal: bool = False,
    is_paged: bool = False,
    has_fused_rope: bool = False,
    extra_rope_dim: int = 0,
    shared_prefix_ratio: float = 0.0,
    is_pointwise_silu_attn: bool = False,
    has_rel_pos_bias: bool = False,
    has_pre_groupnorm: bool = False,
    has_pre_lifelong_gather: bool = False,
    is_mixed_int8_qk_fp16_pv: bool = False,
    skew_ratio: float = 1.0,
    include_explicit_dag: bool = False,
) -> KernelSpec:
    """构造 Prefill FlashAttention、Paged GQA、树状推测注意力、共享前缀基数树注意力、SageAttention 等规格。"""
    kv_dt = kv_dtype or q_dtype
    gqa_group = max(1, h_q // max(1, h_kv))
    n_groups = batch * h_kv
    m_eff = gqa_group * s_q
    eff_skv = max(16, s_kv // 2) if (is_causal and s_q >= 128 and s_q == s_kv) else s_kv

    # 分支 1：SGLang 风格多请求共享系统前缀 KV + 私有后缀 KV + 二阶段精确 LSE 合并 (llm_c09)
    if shared_prefix_ratio > 0.0 and batch >= 2:
        s_pref = max(64, int(eff_skv * shared_prefix_ratio))
        s_suff = max(64, eff_skv - s_pref)
        out_dt = q_dtype if q_dtype in {DType.FP16, DType.BF16, DType.FP32} else DType.BF16
        b_tile_cands = tuple(sorted({1, min(batch, 4), batch})) if m_eff <= 32 else (1, min(batch, 4))
        mq_cands = tuple(sorted({max(1, min(m_eff, 16))} | {t for t in (16, 32, 64, 128) if t <= max(32, m_eff * 2)}))
        tensors = [
            TensorContract("Q", (batch, s_q, h_q, head_dim), q_dtype, role="input"),
            TensorContract("K_Prefix", (1, s_pref, h_kv, head_dim), kv_dt, role="input", layout=MemoryLayout.PAGED_KV),
            TensorContract("V_Prefix", (1, s_pref, h_kv, head_dim), kv_dt, role="input", layout=MemoryLayout.PAGED_KV),
            TensorContract("K_Suffix", (batch, s_suff, h_kv, head_dim), kv_dt, role="input", layout=MemoryLayout.PAGED_KV),
            TensorContract("V_Suffix", (batch, s_suff, h_kv, head_dim), kv_dt, role="input", layout=MemoryLayout.PAGED_KV),
            TensorContract("PageTable", (batch, max(1, eff_skv // 16)), DType.INT32, role="input"),
            TensorContract("O", (batch, s_q, h_q, head_dim), out_dt, role="output"),
        ]
        dag_radix = AlgorithmicDAG(
            dag_id="radix_prefix_folded_lse_merge",
            name="Batch-Folded Shared Prefix Attention + Private Suffix + LSE Combine",
            description=description,
            axes=[
                AxisSpec("B", batch, AxisRole.BATCH, b_tile_cands),
                AxisSpec("H_kv", h_kv, AxisRole.BATCH, (1,)),
                AxisSpec("M_q", m_eff, AxisRole.PARALLEL, mq_cands),
                AxisSpec("D", head_dim, AxisRole.PARALLEL, (head_dim,)),
                AxisSpec("S_pref", s_pref, AxisRole.REDUCTION, (32, 64)),
                AxisSpec("S_suff", s_suff, AxisRole.REDUCTION, (32, 64)),
            ],
            stages=[
                StageNode(
                    stage_id="shared_prefix_attn",
                    name="Stage 1 Batch-Folded Shared System-Prompt Prefix Attention",
                    kind=StageKind.MMA_LOOP,
                    active_axes=("B", "H_kv", "M_q", "D", "S_pref"),
                    op_counts=StageOpCounts(
                        per_iter_ops={
                            "mma_auto": 4.0,
                            "sfu_exp2": 1.0 / max(1, head_dim),
                            "valu_f32": 4.0 / max(1, head_dim),
                            **({"cvt": 1.0 / max(1, head_dim)} if q_dtype != DType.FP32 else {}),
                        },
                        tile_rescaling_unit="vfma_f32",
                        tile_rescaling_axis="S_pref",
                        tile_rescaling_ops_per_step=2.0,
                    ),
                    accesses=[
                        TensorAccessSpec("Q", "read", ("B", "H_kv", "M_q", "D"), can_stage_in_smem=True),
                        TensorAccessSpec("K_Prefix", "read", ("H_kv", "S_pref", "D"), can_stage_in_smem=True),
                        TensorAccessSpec("V_Prefix", "read", ("H_kv", "S_pref", "D"), can_stage_in_smem=True),
                    ],
                ),
                StageNode(
                    stage_id="private_suffix_attn",
                    name="Stage 2 Per-Request Paged Suffix Attention",
                    kind=StageKind.MMA_LOOP,
                    active_axes=("B", "H_kv", "M_q", "D", "S_suff"),
                    op_counts=StageOpCounts(
                        per_iter_ops={
                            "mma_auto": 4.0,
                            "sfu_exp2": 1.0 / max(1, head_dim),
                            "valu_f32": 4.0 / max(1, head_dim),
                            "ialu_u32": 0.02 / max(1, head_dim),
                            **({"cvt": 1.0 / max(1, head_dim)} if q_dtype != DType.FP32 else {}),
                        },
                        tile_rescaling_unit="vfma_f32",
                        tile_rescaling_axis="S_suff",
                        tile_rescaling_ops_per_step=2.0,
                    ),
                    accesses=[
                        TensorAccessSpec("Q", "read", ("B", "H_kv", "M_q", "D"), can_stage_in_smem=True),
                        TensorAccessSpec("K_Suffix", "read", ("B", "H_kv", "S_suff", "D"), can_stage_in_smem=True, is_indirect_gather=True),
                        TensorAccessSpec("V_Suffix", "read", ("B", "H_kv", "S_suff", "D"), can_stage_in_smem=True, is_indirect_gather=True),
                        TensorAccessSpec("PageTable", "read", ("B", "S_suff"), bytes_per_point=4.0 / 16.0),
                    ],
                ),
                StageNode(
                    stage_id="radix_lse_combine",
                    name="Stage 3 Prefix-Suffix Exact LSE Rescale Combine",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=("B", "H_kv", "M_q", "D"),
                    op_counts=StageOpCounts(per_iter_ops={"sfu_exp2": 2.0 / max(1, head_dim), "vfma_f32": 4.0}),
                    accesses=[TensorAccessSpec("O", "write", ("B", "H_kv", "M_q", "D"))],
                ),
            ],
            edges=[
                TensorEdge("pref_out", "shared_prefix_attn", "radix_lse_combine", ("B", "H_kv", "M_q", "D"), DType.FP32, allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL)),
                TensorEdge("suff_out", "private_suffix_attn", "radix_lse_combine", ("B", "H_kv", "M_q", "D"), DType.FP32, allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL)),
            ],
            block_threads_candidates=(128, 256),
            group_m_candidates=(1, 4),
            pipeline_stages_candidates=(2, 1),
            wave_role_candidates=(WaveRoleMode.SAME_WAVE, WaveRoleMode.PINGPONG_WAVE_GROUP),
            wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
            movement_candidates=(MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS),
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
            mul_dtype_candidates=(DType.TF32, DType.FP32) if q_dtype == DType.FP32 else None,
        )
        dag_unfolded = AlgorithmicDAG(
            dag_id="unfolded_per_request_kv_attn",
            name="Unfolded Per-Request Duplicate Prefix KV Attention",
            description="未启用前缀折叠时按请求逐一重复扫描前缀与后缀 KV 并落盘合并",
            axes=[
                AxisSpec("B", batch, AxisRole.BATCH, (1,)),
                AxisSpec("H_kv", h_kv, AxisRole.BATCH, (1,)),
                AxisSpec("M_q", m_eff, AxisRole.PARALLEL, mq_cands),
                AxisSpec("D", head_dim, AxisRole.PARALLEL, (head_dim,)),
                AxisSpec("S_pref", s_pref, AxisRole.REDUCTION, (32, 64)),
                AxisSpec("S_suff", s_suff, AxisRole.REDUCTION, (32, 64)),
            ],
            stages=dag_radix.stages,
            edges=[
                TensorEdge("pref_out", "shared_prefix_attn", "radix_lse_combine", ("B", "H_kv", "M_q", "D"), DType.FP32, allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,)),
                TensorEdge("suff_out", "private_suffix_attn", "radix_lse_combine", ("B", "H_kv", "M_q", "D"), DType.FP32, allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,)),
            ],
            block_threads_candidates=(128, 256),
            pipeline_stages_candidates=(2, 1),
            wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
            movement_candidates=(MovementEngine.BSM_DIRECT,),
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
            mul_dtype_candidates=(DType.TF32, DType.FP32) if q_dtype == DType.FP32 else None,
            is_framework_baseline=True,
        )
        return KernelSpec(
            op_id=op_id, name=name, domain=domain, difficulty=difficulty,
            config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag_radix, dag_unfolded],
            numerical_contract=NumericalContract(min_mul_dtype=DType.TF32 if q_dtype == DType.FP32 else DType.FP16, min_acc_dtype=DType.FP32),
        )

    br_cands = tuple(sorted({max(1, min(m_eff, 16))} | {t for t in (16, 32, 64, 128) if t <= max(64, m_eff * 2)}))
    bc_cands = (
        (16, 32, 64, 128)
        if (head_dim > 128 or q_dtype == DType.FP32 or m_eff <= 16)
        else ((32, 64, 128) if eff_skv >= 128 else (32, 64))
    )
    d_cands = (head_dim,) if head_dim <= 128 else tuple(sorted({t for t in (128, 256, head_dim) if t <= head_dim}))

    rope_ratio = (head_dim + extra_rope_dim) / float(max(1, head_dim))
    if is_mixed_int8_qk_fp16_pv:
        per_ops: Dict[str, float] = {
            "mma_i8": 2.0,
            "mma_f16": 2.0,
            "sfu_exp2": 1.0 / max(1, head_dim),
            "valu_f32": 4.0 / max(1, head_dim),
            "cvt": 2.0 / max(1, head_dim),
        }
    elif is_pointwise_silu_attn:
        per_ops = {
            "mma_auto": 4.0,
            "sfu_exp2": 1.0 / max(1, head_dim),
            "sfu_rcp": 1.0 / max(1, head_dim),
            "vfma_f32": 2.0 / max(1, head_dim),
        }
    else:
        per_ops = {
            "mma_auto": 2.0 * rope_ratio + 2.0,
            "sfu_exp2": 1.0 / max(1, head_dim),
            "valu_f32": 4.0 / max(1, head_dim),
            **({"cvt": 1.0 / max(1, head_dim)} if q_dtype != DType.FP32 else {}),
        }

    if has_fused_rope:
        per_ops["vfma_f32"] = per_ops.get("vfma_f32", 0.0) + 4.0 / max(1, eff_skv)
    if is_paged:
        per_ops["ialu_u32"] = 0.25 / max(1, head_dim)

    edges: List[TensorEdge] = []
    is_fp8_kv = kv_dt in {DType.FP8_E4M3, DType.FP8_E5M2}
    if is_fp8_kv:
        edges.append(
            TensorEdge(
                edge_id="kv_smem",
                src_stage_id="attn_main",
                dst_stage_id="attn_main",
                indexed_axes=("S_kv", "D"),
                elem_dtype=q_dtype if q_dtype in {DType.BF16, DType.FP16} else DType.BF16,
                compressed_dtype=kv_dt,
                elements_per_point=2.0,
                allowed_residences=(ResidencePolicy.SMEM_COMPRESSED, ResidencePolicy.SMEM_TILE),
            )
        )

    out_dt = DType.FP16 if is_mixed_int8_qk_fp16_pv else (
        q_dtype if q_dtype in {DType.FP16, DType.BF16, DType.FP32} else DType.BF16
    )
    v_tensor_dt = DType.FP16 if is_mixed_int8_qk_fp16_pv else kv_dt
    tensors = [
        TensorContract("Q", (batch, s_q, h_q, head_dim), q_dtype, role="input"),
        TensorContract("K", (batch, s_kv, h_kv, head_dim), kv_dt, role="input", layout=MemoryLayout.PAGED_KV if is_paged else MemoryLayout.ROW_MAJOR),
        TensorContract("V", (batch, s_kv, h_kv, head_dim), v_tensor_dt, role="input", layout=MemoryLayout.PAGED_KV if is_paged else MemoryLayout.ROW_MAJOR),
        TensorContract("O", (batch, s_q, h_q, head_dim), out_dt, role="output"),
    ]

    main_accesses = []
    if not has_pre_groupnorm:
        main_accesses.append(TensorAccessSpec("Q", "read", ("BG", "M_q", "D"), can_stage_in_smem=True))
    if not has_pre_lifelong_gather:
        main_accesses.extend([
            TensorAccessSpec("K", "read", ("BG", "S_kv", "D"), can_stage_in_smem=(not is_fp8_kv), is_indirect_gather=is_paged),
            TensorAccessSpec("V", "read", ("BG", "S_kv", "D"), bytes_per_point=v_tensor_dt.bytes_exact, can_stage_in_smem=(not is_fp8_kv), is_indirect_gather=is_paged),
        ])
    main_accesses.append(TensorAccessSpec("O", "write", ("BG", "M_q", "D")))

    if is_mixed_int8_qk_fp16_pv:
        q_blk = max(1, math.ceil(s_q / 64.0))
        k_blk = max(1, math.ceil(s_kv / 64.0))
        tensors.append(TensorContract("Q_Scale", (batch, h_q, q_blk), DType.FP32, role="input"))
        tensors.append(TensorContract("K_Scale", (batch, h_kv, k_blk), DType.FP32, role="input"))
        main_accesses.append(TensorAccessSpec("Q_Scale", "read", ("BG", "M_q"), bytes_per_point=4.0 / 64.0))
        main_accesses.append(TensorAccessSpec("K_Scale", "read", ("BG", "S_kv"), bytes_per_point=4.0 / 64.0))
    if is_paged:
        tensors.append(TensorContract("PageTable", (batch, max(1, s_kv // 16)), DType.INT32, role="input"))
        main_accesses.append(TensorAccessSpec("PageTable", "read", ("BG", "S_kv"), bytes_per_point=4.0 / 16.0))
    if extra_rope_dim > 0:
        tensors.append(TensorContract("Q_Rope", (batch, s_q, h_q, extra_rope_dim), q_dtype, role="input"))
        tensors.append(TensorContract("K_Rope", (batch, s_kv, h_kv, extra_rope_dim), kv_dt, role="input"))
        main_accesses.append(TensorAccessSpec("Q_Rope", "read", ("BG", "M_q"), bytes_per_point=extra_rope_dim * q_dtype.bytes_exact, can_stage_in_smem=True))
        main_accesses.append(TensorAccessSpec("K_Rope", "read", ("BG", "S_kv"), bytes_per_point=extra_rope_dim * kv_dt.bytes_exact, can_stage_in_smem=True))
    if has_rel_pos_bias or is_pointwise_silu_attn:
        b_name = "RAB_Bias" if is_pointwise_silu_attn else "RelPosBias"
        tensors.append(TensorContract(b_name, (h_q, min(s_q, 256), min(s_kv, 256)), out_dt, role="weight"))
        main_accesses.append(TensorAccessSpec(b_name, "read", ("M_q", "S_kv"), bytes_per_point=out_dt.bytes_exact))

    stages_list: List[StageNode] = []
    extra_axes: List[AxisSpec] = []
    if has_pre_groupnorm:
        gn_groups = batch * 32
        gn_span = max(1, (s_q * h_q * head_dim) // max(1, gn_groups))
        extra_axes.extend([
            AxisSpec("G_gn", gn_groups, AxisRole.PARALLEL, (1, 2)),
            AxisSpec("C_gn", gn_span, AxisRole.REDUCTION, (gn_span,)),
        ])
        tensors.append(TensorContract("NormIn", (batch, s_q, h_q * head_dim), q_dtype, role="input"))
        tensors.append(TensorContract("GN_Gamma", (h_q * head_dim,), q_dtype, role="weight"))
        tensors.append(TensorContract("GN_Beta", (h_q * head_dim,), q_dtype, role="weight"))
        stages_list.append(
            StageNode(
                stage_id="pre_groupnorm",
                name="Stage 0 Pre-Attention Spatial GroupNorm",
                kind=StageKind.REDUCTION_LOOP,
                active_axes=("G_gn", "C_gn"),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 6.0, "sfu_rsqrt": 1.0 / max(1, gn_span)}),
                accesses=[
                    TensorAccessSpec("NormIn", "read", ("G_gn", "C_gn")),
                    TensorAccessSpec("GN_Gamma", "read", ("C_gn",), bytes_per_point=(h_q * head_dim * q_dtype.bytes_exact) / float(max(1, gn_span))),
                    TensorAccessSpec("GN_Beta", "read", ("C_gn",), bytes_per_point=(h_q * head_dim * q_dtype.bytes_exact) / float(max(1, gn_span))),
                ],
            )
        )
        edges.append(
            TensorEdge(
                "gn_qkv",
                "pre_groupnorm",
                "attn_main",
                ("BG", "M_q", "D"),
                q_dtype,
                allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL),
            )
        )
    if has_pre_lifelong_gather:
        lifelong_len = max(4096, s_kv * 16)
        tensors.append(TensorContract("LifelongPool", (lifelong_len, h_kv * head_dim * 2), q_dtype, role="input"))
        tensors.append(TensorContract("TopKSubseqIdx", (batch, s_kv), DType.INT32, role="input"))
        stages_list.append(
            StageNode(
                stage_id="gsu_subseq_gather",
                name="Stage 0 GSU Lifelong Top-K Subsequence Gather",
                kind=StageKind.GATHER_SCATTER,
                active_axes=("BG", "S_kv", "D"),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 2.0}),
                accesses=[
                    TensorAccessSpec("TopKSubseqIdx", "read", ("BG", "S_kv"), bytes_per_point=4.0),
                    TensorAccessSpec("LifelongPool", "read", ("BG", "S_kv", "D"), bytes_per_point=q_dtype.bytes_exact * 2.0, is_indirect_gather=True),
                ],
            )
        )
        edges.append(
            TensorEdge(
                "subseq_kv",
                "gsu_subseq_gather",
                "attn_main",
                ("BG", "S_kv", "D"),
                q_dtype,
                elements_per_point=2.0,
                allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL),
            )
        )

    stages_list.append(
        StageNode(
            stage_id="attn_main",
            name="Pointwise SiLU RAB Attention" if is_pointwise_silu_attn else "Online Rescaling QK+Softmax+PV",
            kind=StageKind.MMA_LOOP,
            active_axes=("BG", "M_q", "D", "S_kv"),
            op_counts=StageOpCounts(
                per_iter_ops=per_ops,
                tile_rescaling_unit=None if is_pointwise_silu_attn else "vfma_f32",
                tile_rescaling_axis=None if is_pointwise_silu_attn else "S_kv",
                tile_rescaling_ops_per_step=0.0 if is_pointwise_silu_attn else 2.0,
            ),
            accesses=main_accesses,
        )
    )

    flash_dag = AlgorithmicDAG(
        dag_id="flash_gqa_folded",
        name="GQA-Folded Online FlashAttention",
        description="折叠同 KV 组查询头 + 在线重缩放融合流图",
        axes=extra_axes + [
            AxisSpec("BG", n_groups, AxisRole.BATCH, (1,)),
            AxisSpec("M_q", m_eff, AxisRole.PARALLEL, br_cands),
            AxisSpec("D", head_dim, AxisRole.PARALLEL, d_cands),
            AxisSpec("S_kv", eff_skv, AxisRole.REDUCTION, bc_cands),
        ],
        stages=stages_list,
        edges=edges,
        block_threads_candidates=(128, 256),
        pipeline_stages_candidates=(1, 2),
        wave_role_candidates=(WaveRoleMode.SAME_WAVE, WaveRoleMode.PINGPONG_WAVE_GROUP, WaveRoleMode.SPLIT_WAVE),
        wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
        movement_candidates=(MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS),
        swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
        reduction_candidates=(
            (ReductionPolicy.WAVE_SHUFFLE,)
            if (has_pre_groupnorm or (has_pre_lifelong_gather and s_q > 16))
            else (ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC)
        ),
        split_k_candidates=(1, 2, 4, 6, 8) if s_q <= 64 else (1, 2),
        mul_dtype_candidates=(kv_dt, q_dtype) if is_fp8_kv else ((DType.INT8,) if is_mixed_int8_qk_fp16_pv else ((DType.TF32, DType.FP32) if q_dtype == DType.FP32 else (q_dtype,))),
        acc_dtype_candidates=(DType.FP32,) if is_mixed_int8_qk_fp16_pv else None,
        is_framework_baseline=True,
    )

    dags = [flash_dag]
    if include_explicit_dag and s_q >= 64 and not is_fp8_kv:
        exp_dag = AlgorithmicDAG(
            dag_id="explicit_materialized_attn",
            name="Explicit SxS Materialized Attention",
            description="物化 S_q x S_kv 中间矩阵对照图",
            axes=[
                AxisSpec("BG", n_groups, AxisRole.BATCH, (1,)),
                AxisSpec("M_q", m_eff, AxisRole.PARALLEL, (64,)),
                AxisSpec("S_kv", eff_skv, AxisRole.PARALLEL, (64,)),
                AxisSpec("D", head_dim, AxisRole.REDUCTION, (head_dim,)),
            ],
            stages=[
                StageNode("qk", "QK Matmul", StageKind.MMA_LOOP, ("BG", "M_q", "S_kv", "D"), StageOpCounts(per_iter_ops={"mma_auto": 2.0}), [
                    TensorAccessSpec("Q", "read", ("BG", "M_q", "D"), can_stage_in_smem=True),
                    TensorAccessSpec("K", "read", ("BG", "S_kv", "D"), can_stage_in_smem=True),
                ]),
                StageNode("sm", "Row Softmax", StageKind.REDUCTION_LOOP, ("BG", "M_q", "S_kv"), StageOpCounts(per_iter_ops={"sfu_exp2": 1.0, "valu_f32": 2.0}), [], reduction_axes=("S_kv",)),
                StageNode("pv", "PV Matmul", StageKind.MMA_LOOP, ("BG", "M_q", "D", "S_kv"), StageOpCounts(per_iter_ops={"mma_auto": 2.0}), [
                    TensorAccessSpec("V", "read", ("BG", "S_kv", "D"), can_stage_in_smem=True),
                    TensorAccessSpec("O", "write", ("BG", "M_q", "D")),
                ]),
            ],
            edges=[
                TensorEdge("s_mat", "qk", "sm", ("BG", "M_q", "S_kv"), DType.FP32, allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,)),
                TensorEdge("p_mat", "sm", "pv", ("BG", "M_q", "S_kv"), q_dtype, allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,)),
            ],
            movement_candidates=(MovementEngine.BSM_DIRECT,),
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
        )
        dags.append(exp_dag)

    return KernelSpec(
        op_id=op_id,
        name=name,
        domain=domain,
        difficulty=difficulty,
        config_id=config_id,
        description=description,
        tensors=tensors,
        candidate_dags=dags,
        numerical_contract=NumericalContract(
            min_mul_dtype=DType.INT8 if (q_dtype == DType.INT8 or is_mixed_int8_qk_fp16_pv) else (DType.TF32 if q_dtype == DType.FP32 else DType.FP16),
            min_acc_dtype=DType.FP32,
            require_exact_trig=(has_fused_rope and s_kv >= 8192),
        ),
        dynamic_stats=DynamicStats(
            coalesced_sector_factor=1.0,
            sync_skew_ratio=skew_ratio,
            value_domain=ValueDomain.LARGE_ANGLE if (has_fused_rope and s_kv >= 8192) else ValueDomain.NORMAL,
        ),
    )


def make_gather_scatter_or_emb_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    batch_queries: int,
    bag_len: int,
    emb_dim: int,
    num_rows_or_bins: int,
    dtype: DType,
    is_backward_scatter: bool = False,
    include_bucket_free_atomic_dag: bool = False,
    is_jagged_weighted: bool = False,
    has_edge_weights: bool = False,
    is_cuckoo_hashtable: bool = False,
    is_sparse_adam: bool = False,
    has_post_grad_rmsnorm: bool = False,
    extra_gather_ops: Optional[Dict[str, float]] = None,
    extra_scatter_ops: Optional[Dict[str, float]] = None,
    min_mul_dtype_override: Optional[DType] = None,
    hot_collision_ratio: float = 0.0,
    hot_buckets: int = 1,
    sector_factor: float = 1.0,
    skew_ratio: float = 1.0,
    require_determinism: bool = False,
    table_layout: MemoryLayout = MemoryLayout.ROW_MAJOR,
) -> KernelSpec:
    """构造 EmbeddingBag / TBE 多表池化、动态哈希表查找、稀疏 SpMM、直方图与稀疏反向梯度聚集规格。"""
    table_bytes = num_rows_or_bins * emb_dim * dtype.bytes_exact
    hot_ws = table_bytes * (0.05 if hot_collision_ratio >= 0.25 else 0.85)

    if not is_backward_scatter:
        gather_ops: Dict[str, float] = {
            "vfma_f32": 2.0 if (is_jagged_weighted or has_edge_weights) else 1.0,
            **({"cvt": 1.0} if dtype in {DType.INT4, DType.INT8, DType.FP8_E4M3} else {}),
        }
        if is_cuckoo_hashtable:
            gather_ops["ialu_u32"] = 10.0
            gather_ops["imad_u32"] = 2.0
        if extra_gather_ops:
            for uk, uv in extra_gather_ops.items():
                gather_ops[uk] = gather_ops.get(uk, 0.0) + uv

        idx_dtype = DType.INT64 if is_cuckoo_hashtable else DType.INT32
        accesses = [
            TensorAccessSpec("Indices", "read", ("Q", "L"), bytes_per_point=idx_dtype.bytes_exact),
            TensorAccessSpec("Table", "read", ("Q", "L", "D"), bytes_per_point=dtype.bytes_exact, is_indirect_gather=True),
            TensorAccessSpec("Out", "write", ("Q", "D"), bytes_per_point=max(2.0, dtype.bytes_exact)),
        ]
        if is_jagged_weighted:
            accesses.append(TensorAccessSpec("Offsets", "read", ("Q",), bytes_per_point=4.0))
            accesses.append(TensorAccessSpec("SampleWeights", "read", ("Q", "L"), bytes_per_point=max(2.0, dtype.bytes_exact)))
        if has_edge_weights:
            accesses.append(TensorAccessSpec("Offsets", "read", ("Q",), bytes_per_point=4.0))
            accesses.append(TensorAccessSpec("EdgeWeights", "read", ("Q", "L"), bytes_per_point=4.0))
        if is_cuckoo_hashtable:
            accesses.append(TensorAccessSpec("KeySlots", "read", ("Q", "L"), bytes_per_point=8.0, is_indirect_gather=True))

        dag = AlgorithmicDAG(
            dag_id="coalesced_gather_pool",
            name=f"{name} Coalesced Gather",
            description=description,
            axes=[
                AxisSpec("Q", batch_queries, AxisRole.PARALLEL, (1, 4, 16)),
                AxisSpec("D", emb_dim, AxisRole.PARALLEL, (min(emb_dim, 64), emb_dim)),
                AxisSpec("L", max(1, bag_len), AxisRole.REDUCTION, (max(1, bag_len),)),
            ],
            stages=[
                StageNode(
                    stage_id="gather_pool",
                    name="Indirect Gather & Bag Reduction",
                    kind=StageKind.GATHER_SCATTER,
                    active_axes=("Q", "D", "L"),
                    op_counts=StageOpCounts(per_iter_ops=gather_ops),
                    accesses=accesses,
                )
            ],
            block_threads_candidates=(128, 256),
            vector_width_bytes_candidates=(16, 8, 4),
            reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC) if bag_len >= 64 else (ReductionPolicy.WAVE_SHUFFLE,),
            split_k_candidates=(1, 4) if bag_len >= 64 else (1,),
        )
        dags = [dag]
        out_shape = (batch_queries, emb_dim)
    else:
        active_uniq_rows = min(num_rows_or_bins, max(128, batch_queries))
        scat_ops: Dict[str, float] = {"vfma_f32": 2.0}
        if extra_scatter_ops:
            for uk, uv in extra_scatter_ops.items():
                scat_ops[uk] = scat_ops.get(uk, 0.0) + uv
        dag1_stages = [
            StageNode(
                stage_id="atomic_scatter",
                name="Scatter Atomic Update",
                kind=StageKind.GATHER_SCATTER,
                active_axes=("Q", "D"),
                op_counts=StageOpCounts(per_iter_ops=scat_ops),
                accesses=[
                    TensorAccessSpec("Indices", "read", ("Q",), bytes_per_point=4.0),
                    TensorAccessSpec("GradOut", "read", ("Q", "D"), bytes_per_point=max(2.0, dtype.bytes_exact)),
                    TensorAccessSpec("GradTable", "atomic_add", ("Q", "D"), bytes_per_point=4.0 if dtype != DType.BF16 else 2.0),
                ],
            )
        ]
        dag1_extra_axes: List[AxisSpec] = []
        if is_sparse_adam:
            dag1_stages.append(
                StageNode(
                    stage_id="adam_moment_step",
                    name="Row-Wise Sparse Adam Moment & Weight Update",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=("Q", "D"),
                    op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 6.0, "sfu_rsqrt": 1.0}),
                    accesses=[
                        TensorAccessSpec("ParamTable", "read", ("Q", "D"), bytes_per_point=4.0 * active_uniq_rows / max(1, batch_queries * max(1, bag_len))),
                        TensorAccessSpec("ExpAvgM", "read", ("Q", "D"), bytes_per_point=4.0 * active_uniq_rows / max(1, batch_queries * max(1, bag_len))),
                        TensorAccessSpec("ExpAvgSqV", "read", ("Q", "D"), bytes_per_point=4.0 * active_uniq_rows / max(1, batch_queries * max(1, bag_len))),
                        TensorAccessSpec("ParamTable", "write", ("Q", "D"), bytes_per_point=4.0 * active_uniq_rows / max(1, batch_queries * max(1, bag_len))),
                    ],
                )
            )
        if has_post_grad_rmsnorm:
            dag1_extra_axes.extend([
                AxisSpec("Rows_g", num_rows_or_bins, AxisRole.PARALLEL, (4, 16)),
                AxisSpec("D_red", emb_dim, AxisRole.REDUCTION, (emb_dim,)),
            ])
            dag1_stages.append(
                StageNode(
                    stage_id="post_grad_rmsnorm",
                    name="Post-Scatter Voxel Gradient RMSNorm",
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=("Rows_g", "D_red"),
                    op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 4.0, "sfu_rsqrt": 1.0 / max(1, emb_dim)}),
                    accesses=[
                        TensorAccessSpec("GradTable", "read", ("Rows_g", "D_red"), bytes_per_point=4.0),
                        TensorAccessSpec("GradGamma", "read", ("D_red",), bytes_per_point=4.0),
                        TensorAccessSpec("GradTable", "write", ("Rows_g", "D_red"), bytes_per_point=4.0),
                    ],
                )
            )
        dag1 = AlgorithmicDAG(
            dag_id="query_parallel_atomic_scatter",
            name="Query-Parallel Atomic Scatter-Add",
            description="按输入样本并行直接向目标表/体素发起原子更新",
            axes=[
                AxisSpec("Q", batch_queries * max(1, bag_len), AxisRole.PARALLEL, (64, 256)),
                AxisSpec("D", emb_dim, AxisRole.PARALLEL, (emb_dim,)),
            ] + dag1_extra_axes,
            stages=dag1_stages,
            block_threads_candidates=(128, 256),
            vector_width_bytes_candidates=(16, 4),
            reduction_candidates=(
                ReductionPolicy.GLOBAL_ATOMIC_DIRECT,
                ReductionPolicy.WAVE_LEADER_ATOMIC,
                ReductionPolicy.SMEM_PRIVATE_ATOMIC,
            ),
            acc_dtype_candidates=(DType.FP32, dtype) if dtype in {DType.FP16, DType.BF16} else (DType.FP32 if dtype.is_floating else DType.UINT32,),
            is_framework_baseline=True,
        )
        dags = [dag1]

        if include_bucket_free_atomic_dag:
            dag2_p2_ops: Dict[str, float] = dict(scat_ops)
            dag2_p2_acc = [
                TensorAccessSpec("GradOut", "read", ("Bins", "Hits", "D"), bytes_per_point=max(2.0, dtype.bytes_exact), is_indirect_gather=False),
                TensorAccessSpec("GradTable", "write", ("Bins", "D"), bytes_per_point=4.0),
            ]
            if is_sparse_adam:
                dag2_p2_ops["vfma_f32"] = 6.0
                dag2_p2_ops["sfu_rsqrt"] = 1.0 / max(1, (batch_queries * max(1, bag_len)) // max(1, active_uniq_rows))
                dag2_p2_acc.extend([
                    TensorAccessSpec("ParamTable", "read", ("Bins", "D"), bytes_per_point=4.0),
                    TensorAccessSpec("ExpAvgM", "read", ("Bins", "D"), bytes_per_point=4.0),
                    TensorAccessSpec("ExpAvgSqV", "read", ("Bins", "D"), bytes_per_point=4.0),
                    TensorAccessSpec("ParamTable", "write", ("Bins", "D"), bytes_per_point=4.0),
                ])
            if has_post_grad_rmsnorm:
                hits_est = max(1, (batch_queries * max(1, bag_len)) // max(1, active_uniq_rows))
                dag2_p2_ops["vfma_f32"] = dag2_p2_ops.get("vfma_f32", 0.0) + 4.0 / hits_est
                dag2_p2_ops["sfu_rsqrt"] = dag2_p2_ops.get("sfu_rsqrt", 0.0) + 1.0 / max(1, emb_dim * hits_est)
                dag2_p2_acc.append(TensorAccessSpec("GradGamma", "read", ("D",), bytes_per_point=4.0))

            dag2 = AlgorithmicDAG(
                dag_id="radix_bucket_row_exclusive_gather",
                name="Two-Pass Radix Bucket + Row-Exclusive vFMA",
                description="Pass 1 轻量键值分桶排序 -> Pass 2 目标行/体素独占无原子累加",
                axes=[
                    AxisSpec("Bins", active_uniq_rows, AxisRole.PARALLEL, (32, 64)),
                    AxisSpec("D", emb_dim, AxisRole.PARALLEL, (emb_dim,)),
                    AxisSpec("Hits", max(1, (batch_queries * max(1, bag_len)) // max(1, active_uniq_rows)), AxisRole.REDUCTION, (32,)),
                ],
                stages=[
                    StageNode(
                        stage_id="radix_binning",
                        name="Pass 1 Key Radix Binning",
                        kind=StageKind.SIMT_LOOP,
                        active_axes=("Bins", "Hits"),
                        op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 6.0}),
                        accesses=[
                            TensorAccessSpec("Indices", "read", ("Bins", "Hits"), bytes_per_point=4.0),
                        ],
                    ),
                    StageNode(
                        stage_id="voxel_exclusive_accum",
                        name="Pass 2 Row/Voxel-Exclusive vFMA Gather",
                        kind=StageKind.REDUCTION_LOOP,
                        active_axes=("Bins", "D", "Hits"),
                        op_counts=StageOpCounts(per_iter_ops=dag2_p2_ops),
                        accesses=dag2_p2_acc,
                    ),
                ],
                edges=[
                    TensorEdge("sorted_queue", "radix_binning", "voxel_exclusive_accum", ("Bins", "Hits"), DType.INT32, elements_per_point=2.0, allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,))
                ],
                block_threads_candidates=(128, 256),
                vector_width_bytes_candidates=(16, 4),
                reduction_candidates=(ReductionPolicy.ROW_EXCLUSIVE_GATHER,),
                acc_dtype_candidates=(DType.FP32,),
            )
            dags.append(dag2)
        out_shape = (num_rows_or_bins, emb_dim)

    out_dt = DType.FP32 if (is_backward_scatter and dtype.is_floating) else (
        dtype if dtype not in {DType.INT4, DType.FP8_E4M3} else DType.FP16
    )
    idx_contract_dt = DType.INT64 if (is_cuckoo_hashtable and not is_backward_scatter) else DType.INT32
    tensors = [
        TensorContract("Indices", (batch_queries, max(1, bag_len)), idx_contract_dt, role="input"),
        TensorContract(
            "Table" if not is_backward_scatter else "GradOut",
            (num_rows_or_bins if not is_backward_scatter else batch_queries * max(1, bag_len), emb_dim),
            dtype,
            role="input",
            layout=table_layout if not is_backward_scatter else MemoryLayout.ROW_MAJOR,
        ),
        TensorContract("Out" if not is_backward_scatter else "GradTable", out_shape, out_dt, role="output"),
    ]
    if is_jagged_weighted and not is_backward_scatter:
        tensors.append(TensorContract("Offsets", (batch_queries + 1,), DType.INT32, role="input"))
        tensors.append(TensorContract("SampleWeights", (batch_queries, max(1, bag_len)), out_dt, role="input"))
    if has_edge_weights and not is_backward_scatter:
        tensors.append(TensorContract("Offsets", (batch_queries + 1,), DType.INT32, role="input"))
        tensors.append(TensorContract("EdgeWeights", (batch_queries, max(1, bag_len)), DType.FP32, role="input"))
    if is_cuckoo_hashtable and not is_backward_scatter:
        tensors.append(TensorContract("KeySlots", (num_rows_or_bins,), DType.INT64, role="input"))
    if is_sparse_adam and is_backward_scatter:
        tensors.extend([
            TensorContract("ParamTable", out_shape, DType.FP32, role="inout"),
            TensorContract("ExpAvgM", out_shape, DType.FP32, role="inout"),
            TensorContract("ExpAvgSqV", out_shape, DType.FP32, role="inout"),
        ])
    if has_post_grad_rmsnorm and is_backward_scatter:
        tensors.append(TensorContract("GradGamma", (emb_dim,), DType.FP32, role="weight"))

    min_mul_dt = min_mul_dtype_override or (
        DType.UINT32 if dtype == DType.UINT32 else (DType.FP32 if dtype == DType.FP32 else DType.FP16)
    )
    return KernelSpec(
        op_id=op_id,
        name=name,
        domain=domain,
        difficulty=difficulty,
        config_id=config_id,
        description=description,
        tensors=tensors,
        candidate_dags=dags,
        numerical_contract=NumericalContract(
            min_mul_dtype=min_mul_dt,
            min_acc_dtype=DType.UINT32 if dtype == DType.UINT32 else DType.FP32,
            require_bitwise_determinism=require_determinism,
        ),
        dynamic_stats=DynamicStats(
            working_set_hot_bytes=hot_ws,
            coalesced_sector_factor=sector_factor,
            atomic_hot_collision_ratio=hot_collision_ratio,
            atomic_hot_buckets=hot_buckets,
            atomic_unique_buckets=num_rows_or_bins,
            sync_skew_ratio=skew_ratio,
        ),
    )


def make_conv_or_spatial_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    batch: int,
    out_spatial: int,
    c_in: int,
    c_out: int,
    kernel_volume: int,
    dtype: DType,
    stride: int = 1,
    spatial_mode: str = "conv",         # "conv" | "depthwise_conv" | "upsample_bilinear" | "downsample_pool" | "tiled_vae_decode"
    is_depthwise_or_pool: bool = False,
    include_im2col_dag: bool = False,
    layout: MemoryLayout = MemoryLayout.NHWC,
) -> KernelSpec:
    """构造 2D/3D 卷积（含 im2col vs 隐式滑窗双 DAG）、逐通道卷积、双线性上采样、下采样池化与分块 VAE 解码规格。"""
    eff_mode = (
        "depthwise_conv"
        if (is_depthwise_or_pool and spatial_mode == "conv")
        else spatial_mode
    )
    m_gemm = batch * out_spatial
    k_gemm = c_in * kernel_volume

    if eff_mode in {"depthwise_conv", "upsample_bilinear", "downsample_pool"}:
        has_filter = (eff_mode == "depthwise_conv")
        in_sp = (
            max(64, out_spatial // 4)
            if eff_mode == "upsample_bilinear"
            else (out_spatial * (stride * stride))
        )
        in_bytes_scale = 0.25 if eff_mode == "upsample_bilinear" else float(stride * stride)
        halo_pad = 0 if eff_mode == "downsample_pool" else max(1, int(math.sqrt(kernel_volume)) // 2)
        acc_list = [
            TensorAccessSpec(
                "In",
                "read",
                ("B", "HW", "C"),
                bytes_per_point=dtype.bytes_exact * in_bytes_scale,
                halo_pad_per_tile=halo_pad,
                can_stage_in_smem=True,
            ),
            TensorAccessSpec("Out", "write", ("B", "HW", "C")),
        ]
        if has_filter:
            acc_list.insert(1, TensorAccessSpec("Filter", "read", ("C", "KW")))

        win_ops = {"valu_f32": 1.0} if eff_mode == "downsample_pool" else {"vfma_f32": 2.0}
        dag_direct = AlgorithmicDAG(
            dag_id="spatial_halo_simt",
            name=f"{name} Spatial Halo Tile",
            description="片上 Halo 分块空间窗口计算",
            axes=[
                AxisSpec("B", batch, AxisRole.BATCH, (1,)),
                AxisSpec("HW", out_spatial, AxisRole.SPATIAL, (64, 128, 256)),
                AxisSpec("C", c_out, AxisRole.CHANNEL, (min(c_out, 32), min(c_out, 64))),
                AxisSpec("KW", kernel_volume, AxisRole.REDUCTION, (kernel_volume,)),
            ],
            stages=[
                StageNode(
                    stage_id="spatial_win",
                    name="Spatial Sliding / Interpolation Window",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=("B", "HW", "C", "KW"),
                    op_counts=StageOpCounts(per_iter_ops=win_ops),
                    accesses=acc_list,
                )
            ],
            block_threads_candidates=(128, 256),
            movement_candidates=(MovementEngine.LSU_SCALAR_VEC, MovementEngine.LDG_STS),
            vector_width_bytes_candidates=(16, 4) if layout == MemoryLayout.NHWC else (4,),
        )
        dags = [dag_direct]
        tensors = [
            TensorContract("In", (batch, in_sp, c_in), dtype, role="input", layout=layout),
        ] + (
            [TensorContract("Filter", (c_out, kernel_volume, 1), dtype, role="weight")] if has_filter else []
        ) + [
            TensorContract("Out", (batch, out_spatial, c_out), dtype, role="output", layout=layout),
        ]
        return KernelSpec(
            op_id=op_id, name=name, domain=domain, difficulty=difficulty,
            config_id=config_id, description=description, tensors=tensors, candidate_dags=dags,
            numerical_contract=NumericalContract(min_mul_dtype=dtype, min_acc_dtype=DType.FP32),
        )

    if eff_mode == "tiled_vae_decode":
        # 4K / 高清视频 VAE 分块 Halo 重叠三阶段流式解码：Pre-GroupNorm+SiLU -> Conv3D -> GroupNorm+SiLU+2x Upsample
        up_sp = out_spatial * 2
        tensors = [
            TensorContract("In", (batch, out_spatial, c_in), dtype, role="input", layout=layout),
            TensorContract("PreGN_Gamma", (c_in,), dtype, role="weight"),
            TensorContract("PreGN_Beta", (c_in,), dtype, role="weight"),
            TensorContract("Filter", (c_out, kernel_volume, c_in), dtype, role="weight"),
            TensorContract("GN_Gamma", (c_out,), dtype, role="weight"),
            TensorContract("GN_Beta", (c_out,), dtype, role="weight"),
            TensorContract("Out", (batch, up_sp, c_out), dtype, role="output", layout=layout),
        ]
        dag_tiled_vae = AlgorithmicDAG(
            dag_id="halo_tiled_vae_pipeline",
            name="Halo-Tiled PreGN-SiLU + Conv3D + GroupNorm-SiLU + 2x Upsample",
            description=description,
            axes=[
                AxisSpec("M_sp", m_gemm, AxisRole.SPATIAL, (64, 128)),
                AxisSpec("C_in_ax", c_in, AxisRole.REDUCTION, (c_in,), grid_parallel=False),
                AxisSpec("C_out", c_out, AxisRole.PARALLEL, (32, 64, min(128, c_out))),
                AxisSpec("CRS", k_gemm, AxisRole.REDUCTION, (32, 64)),
            ],
            stages=[
                StageNode(
                    stage_id="pre_vae_gn_silu",
                    name="Stage 0 Tile Pre-GroupNorm + SiLU",
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=("M_sp", "C_in_ax"),
                    op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 5.0, "sfu_rsqrt": 1.0 / max(1, c_in), "sfu_exp2": 1.0}),
                    accesses=[
                        TensorAccessSpec("In", "read", ("M_sp", "C_in_ax")),
                        TensorAccessSpec("PreGN_Gamma", "read", ("C_in_ax",)),
                        TensorAccessSpec("PreGN_Beta", "read", ("C_in_ax",)),
                    ],
                ),
                StageNode(
                    stage_id="tiled_conv3d",
                    name="Stage 1 Halo-Overlapped Implicit-GEMM Conv3D",
                    kind=StageKind.MMA_LOOP if (c_in >= 16 and c_out >= 16) else StageKind.SIMT_LOOP,
                    active_axes=("M_sp", "C_out", "CRS"),
                    op_counts=StageOpCounts(
                        per_iter_ops={("mma_auto" if (c_in >= 16 and c_out >= 16) else "vfma_f32"): 2.0, "ialu_u32": 0.01}
                    ),
                    accesses=[
                        TensorAccessSpec("Filter", "read", ("CRS", "C_out"), can_stage_in_smem=True),
                    ],
                ),
                StageNode(
                    stage_id="tiled_gn_silu_upsample",
                    name="Stage 2 Tile L2-Resident GroupNorm + SiLU + 2x Upsample",
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=("M_sp", "C_out"),
                    op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 6.0, "sfu_rsqrt": 1.0 / max(1, c_out), "sfu_exp2": 1.0}),
                    accesses=[
                        TensorAccessSpec("GN_Gamma", "read", ("C_out",)),
                        TensorAccessSpec("GN_Beta", "read", ("C_out",)),
                        TensorAccessSpec("Out", "write", ("M_sp", "C_out"), bytes_per_point=dtype.bytes_exact * 2.0),
                    ],
                ),
            ],
            edges=[
                TensorEdge(
                    edge_id="pre_vae_feat",
                    src_stage_id="pre_vae_gn_silu",
                    dst_stage_id="tiled_conv3d",
                    indexed_axes=("M_sp", "C_in_ax"),
                    elem_dtype=dtype,
                    allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL),
                ),
                TensorEdge(
                    edge_id="vae_tile_feat",
                    src_stage_id="tiled_conv3d",
                    dst_stage_id="tiled_gn_silu_upsample",
                    indexed_axes=("M_sp", "C_out"),
                    elem_dtype=dtype,
                    allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL),
                ),
            ],
            block_threads_candidates=(128, 256),
            group_m_candidates=(1, 4),
            pipeline_stages_candidates=(1, 2),
            wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
            movement_candidates=(MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS),
            vector_width_bytes_candidates=(16,),
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
            mul_dtype_candidates=(DType.TF32, DType.FP32) if dtype == DType.FP32 else None,
        )
        return KernelSpec(
            op_id=op_id, name=name, domain=domain, difficulty=difficulty,
            config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag_tiled_vae],
            numerical_contract=NumericalContract(min_mul_dtype=DType.TF32 if dtype == DType.FP32 else dtype, min_acc_dtype=DType.FP32),
        )

    conv_ops_map: Dict[str, float] = {
        ("mma_auto" if (c_in >= 16 and c_out >= 16) else "vfma_f32"): 2.0,
    }
    if kernel_volume > 1:
        conv_ops_map["ialu_u32"] = 0.01

    dag_implicit = AlgorithmicDAG(
        dag_id="implicit_gemm_conv",
        name="Implicit GEMM / Direct Sliding Conv",
        description="免物化在线坐标映射分块卷积",
        axes=[
            AxisSpec("M_sp", m_gemm, AxisRole.SPATIAL, (32, 64, 128)),
            AxisSpec("C_out", c_out, AxisRole.PARALLEL, (32, 64, 128) if c_out >= 32 else (max(8, c_out),)),
            AxisSpec("CRS", k_gemm, AxisRole.REDUCTION, (min(k_gemm, 32), min(k_gemm, 64))),
        ],
        stages=[
            StageNode(
                stage_id="conv_implicit",
                name="Implicit GEMM Mainloop",
                kind=StageKind.MMA_LOOP if (c_in >= 16 and c_out >= 16) else StageKind.SIMT_LOOP,
                active_axes=("M_sp", "C_out", "CRS"),
                op_counts=StageOpCounts(per_iter_ops=conv_ops_map),
                accesses=[
                    TensorAccessSpec("In", "read", ("M_sp", "CRS"), bytes_per_point=dtype.bytes_exact / max(1.0, kernel_volume / (stride * stride)), can_stage_in_smem=True),
                    TensorAccessSpec("Filter", "read", ("CRS", "C_out"), can_stage_in_smem=True),
                    TensorAccessSpec("Out", "write", ("M_sp", "C_out")),
                ],
            )
        ],
        block_threads_candidates=(128, 256),
        group_m_candidates=(1, 4),
        pipeline_stages_candidates=(1, 2),
        wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
        movement_candidates=(MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS),
        vector_width_bytes_candidates=(16, 4) if (layout == MemoryLayout.NHWC and (c_in * dtype.bytes_exact) >= 16) else (4,),
        swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR, SwizzleMode.PADDING),
        mul_dtype_candidates=(DType.TF32, DType.FP32) if (dtype == DType.FP32 and c_in >= 16 and c_out >= 16) else None,
        is_framework_baseline=True,
    )
    dags = [dag_implicit]

    if include_im2col_dag:
        dag_im2col = AlgorithmicDAG(
            dag_id="explicit_im2col_plus_gemm",
            name="Explicit im2col Unfold + GEMM",
            description="Pass 1 显式展开 im2col 矩阵 -> Pass 2 规整矩阵乘",
            axes=[
                AxisSpec("M_sp", m_gemm, AxisRole.PARALLEL, (64, 128)),
                AxisSpec("C_out", c_out, AxisRole.PARALLEL, (max(16, min(c_out, 128)),)),
                AxisSpec("CRS", k_gemm, AxisRole.REDUCTION, (min(k_gemm, 32),)),
            ],
            stages=[
                StageNode(
                    stage_id="im2col_pack",
                    name="Pass 1 im2col Workspace Pack",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=("M_sp", "CRS"),
                    op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 2.0}),
                    accesses=[TensorAccessSpec("In", "read", ("M_sp",), bytes_per_point=c_in * dtype.bytes_exact)],
                ),
                StageNode(
                    stage_id="packed_gemm",
                    name="Pass 2 Packed Matrix Core GEMM",
                    kind=StageKind.MMA_LOOP,
                    active_axes=("M_sp", "C_out", "CRS"),
                    op_counts=StageOpCounts(per_iter_ops={"mma_auto": 2.0}),
                    accesses=[
                        TensorAccessSpec("Filter", "read", ("CRS", "C_out"), can_stage_in_smem=True),
                        TensorAccessSpec("Out", "write", ("M_sp", "C_out")),
                    ],
                ),
            ],
            edges=[
                TensorEdge("col_buf", "im2col_pack", "packed_gemm", ("M_sp", "CRS"), dtype, allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,))
            ],
            movement_candidates=(MovementEngine.BSM_DIRECT,),
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
        )
        dags.append(dag_im2col)

    in_sp = out_spatial * (stride * stride)
    tensors = [
        TensorContract("In", (batch, in_sp, c_in), dtype, role="input", layout=layout),
        TensorContract("Filter", (c_out, kernel_volume, c_in), dtype, role="weight"),
        TensorContract("Out", (batch, out_spatial, c_out), dtype, role="output", layout=layout),
    ]
    return KernelSpec(
        op_id=op_id,
        name=name,
        domain=domain,
        difficulty=difficulty,
        config_id=config_id,
        description=description,
        tensors=tensors,
        candidate_dags=dags,
        numerical_contract=NumericalContract(
            min_mul_dtype=DType.TF32 if (dtype == DType.FP32 and c_in >= 16 and c_out >= 16) else dtype,
            min_acc_dtype=DType.FP32,
        ),
    )


def make_sparse_submanifold_conv_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    active_voxels: int,
    channels: int,
    kernel_offsets: int,
    dtype: DType,
    skew_ratio: float = 2.20,
) -> KernelSpec:
    """构造三维子流形稀疏体素卷积三阶段耦合规格：Rulebook 间接聚集 -> 27 邻域变长矩阵乘 -> 离散体素累加写回。"""
    avg_vox_per_off = max(64, active_voxels // 4)
    act_dt = DType.FP16 if dtype == DType.FP32 else dtype
    tensors = [
        TensorContract("VoxelInFeat", (active_voxels, channels), act_dt, role="input"),
        TensorContract("RulebookInIdx", (kernel_offsets, avg_vox_per_off), DType.INT32, role="input"),
        TensorContract("RulebookOutIdx", (kernel_offsets, avg_vox_per_off), DType.INT32, role="input"),
        TensorContract("KernelWeights", (kernel_offsets, channels, channels), act_dt, role="weight"),
        TensorContract("VoxelOutFeat", (active_voxels, channels), act_dt, role="output"),
    ]
    dag = AlgorithmicDAG(
        dag_id="gather_grouped_gemm_scatter",
        name="Rulebook Gather + Skewed Offset Grouped-GEMM + Scatter Accum",
        description=description,
        axes=[
            AxisSpec("Off", kernel_offsets, AxisRole.EXPERT, (1,)),
            AxisSpec("M_vox", avg_vox_per_off, AxisRole.PARALLEL, (32, 64, 128)),
            AxisSpec("C_out", channels, AxisRole.PARALLEL, (min(channels, 64), min(channels, 128), channels)),
            AxisSpec("C_in", channels, AxisRole.REDUCTION, (32, 64)),
        ],
        stages=[
            StageNode(
                stage_id="rulebook_gather",
                name="Stage 1 Non-Empty Voxel Feature Gather",
                kind=StageKind.GATHER_SCATTER,
                active_axes=("Off", "M_vox", "C_in"),
                op_counts=StageOpCounts(per_iter_ops={"ialu_u32": 1.0}),
                accesses=[
                    TensorAccessSpec("RulebookInIdx", "read", ("Off", "M_vox"), bytes_per_point=4.0),
                    TensorAccessSpec("VoxelInFeat", "read", ("Off", "M_vox", "C_in"), is_indirect_gather=True),
                ],
            ),
            StageNode(
                stage_id="submanifold_gemm",
                name="Stage 2 Skewed 27-Offset Matrix Core GEMM",
                kind=StageKind.MMA_LOOP,
                active_axes=("Off", "M_vox", "C_out", "C_in"),
                op_counts=StageOpCounts(per_iter_ops={"mma_auto": 2.0}),
                accesses=[
                    TensorAccessSpec("KernelWeights", "read", ("Off", "C_in", "C_out"), can_stage_in_smem=True),
                ],
            ),
            StageNode(
                stage_id="rulebook_scatter_accum",
                name="Stage 3 Active Voxel Output Scatter-Add",
                kind=StageKind.GATHER_SCATTER,
                active_axes=("Off", "M_vox", "C_out"),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 1.0}),
                accesses=[
                    TensorAccessSpec("RulebookOutIdx", "read", ("Off", "M_vox"), bytes_per_point=4.0),
                    TensorAccessSpec(
                        "VoxelOutFeat",
                        "write",
                        ("M_vox", "C_out"),
                        bytes_per_point=act_dt.bytes_exact * float(active_voxels) / float(max(1, avg_vox_per_off)),
                    ),
                ],
            ),
        ],
        edges=[
            TensorEdge("gathered_buf", "rulebook_gather", "submanifold_gemm", ("Off", "M_vox", "C_in"), act_dt, allowed_residences=(ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL)),
            TensorEdge("gemm_out_buf", "submanifold_gemm", "rulebook_scatter_accum", ("Off", "M_vox", "C_out"), act_dt, allowed_residences=(ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.MATERIALIZE_GLOBAL)),
        ],
        block_threads_candidates=(128, 256),
        pipeline_stages_candidates=(1, 2),
        wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
        movement_candidates=(MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS),
        swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
    )
    return KernelSpec(
        op_id=op_id, name=name, domain=domain, difficulty=difficulty,
        config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag],
        numerical_contract=NumericalContract(min_mul_dtype=DType.FP16, min_acc_dtype=DType.FP32),
        dynamic_stats=DynamicStats(
            working_set_hot_bytes=active_voxels * channels * act_dt.bytes_exact * 0.65,
            coalesced_sector_factor=1.5,
            sync_skew_ratio=skew_ratio,
        ),
    )


def make_distributed_comm_compute_spec(
    *,
    op_id: str,
    name: str,
    domain: Domain,
    difficulty: Difficulty,
    config_id: str,
    description: str,
    m: int,
    n: int,
    k: int,
    dtype: DType,
    world_size: int,
    comm_primitive: str,
    comm_bytes: float,
    compute_flavor: str = "gemm",       # "gemm" | "residual_rmsnorm" | "flash_attn" | "emb_mlp"
    comm_after_compute: bool = False,
    has_combine_stage: bool = False,
    requires_rdma_poll: bool = False,
    local_experts: int = 1,
    skew_ratio: float = 1.0,
) -> KernelSpec:
    """构造 TP/SP/EP/Ring/Ulysses/USP 计算与单机 MetaXLink / 跨机 RoCE 通信重叠规格。"""
    # 分支 1：TP AllReduce + Fused Residual RMSNorm (llm_m10，无矩阵乘阶段！)
    if compute_flavor == "residual_rmsnorm":
        tensors = [
            TensorContract("PartialHidden", (m, n), dtype, role="inout"),
            TensorContract("Residual", (m, n), dtype, role="input"),
            TensorContract("Gamma", (n,), dtype, role="weight"),
            TensorContract("ResOut", (m, n), dtype, role="output"),
            TensorContract("NormOut", (m, n), dtype, role="output"),
        ]
        dag = AlgorithmicDAG(
            dag_id="tp_allreduce_fused_rmsnorm",
            name=f"{name} Pipeline",
            description=description,
            axes=[
                AxisSpec("Rows", m, AxisRole.PARALLEL, (1, 2, 4) if m >= 64 else (1,)),
                AxisSpec("Cols", n, AxisRole.REDUCTION, (n,)),
            ],
            stages=[
                StageNode(
                    stage_id="comm_allreduce",
                    name=f"TP {comm_primitive.upper()} ({world_size} GPUs)",
                    kind=StageKind.COLLECTIVE_COMM,
                    active_axes=(),
                    comm_primitive=comm_primitive,
                    comm_world_size=world_size,
                    comm_Payload_bytes=comm_bytes,
                    overlapped_with_stage_id="reduce_stats",
                ),
                StageNode(
                    stage_id="reduce_stats",
                    name="Fused Residual Add & Variance Reduction",
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=("Rows", "Cols"),
                    op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 3.0}),
                    accesses=[
                        TensorAccessSpec("PartialHidden", "read", ("Rows", "Cols"), repeatable_on_reread=True),
                        TensorAccessSpec("Residual", "read", ("Rows", "Cols"), repeatable_on_reread=True),
                    ],
                ),
                StageNode(
                    stage_id="apply_norm",
                    name="RMSNorm Scale & Writeback",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=("Rows", "Cols"),
                    op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 2.0, "sfu_rsqrt": 1.0 / max(1, n)}),
                    accesses=[
                        TensorAccessSpec("Gamma", "read", ("Cols",)),
                        TensorAccessSpec("ResOut", "write", ("Rows", "Cols")),
                        TensorAccessSpec("NormOut", "write", ("Rows", "Cols")),
                    ],
                ),
            ],
            edges=[
                TensorEdge(
                    edge_id="mid_row",
                    src_stage_id="reduce_stats",
                    dst_stage_id="apply_norm",
                    indexed_axes=("Rows", "Cols"),
                    elem_dtype=DType.FP32,
                    allowed_residences=(ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE),
                )
            ],
            block_threads_candidates=(128, 256, 512),
            comm_order_candidates=(CommOrderPolicy.SERIAL, CommOrderPolicy.TOKEN_CHUNK_PIPELINE),
            comm_chunks_candidates=(1, 2, 4),
            vector_width_bytes_candidates=(16, 8, 4),
            reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC),
            split_k_candidates=(1, 2, 4),
        )
        return KernelSpec(
            op_id=op_id, name=name, domain=domain, difficulty=difficulty,
            config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag],
            numerical_contract=NumericalContract(
                min_mul_dtype=DType.FP32 if dtype == DType.FP32 else DType.FP16,
                min_acc_dtype=DType.FP32,
                consistency_scope=ConsistencyScope.SYS if world_size > 1 else ConsistencyScope.GPU,
            ),
        )

    # 分支 2：分布式上下文/序列并行 Ring / Ulysses / 2D-USP 重叠注意力 (llm_c10, aigc_c06, aigc_c07)
    if compute_flavor == "flash_attn":
        h_local = max(1, n // max(1, k))
        s_local = m
        s_kv_total = m * max(1, min(world_size, 8))
        act_dt = DType.BF16 if dtype == DType.FP32 else dtype

        stages_att: List[StageNode] = [
            StageNode(
                stage_id="comm_dispatch",
                name=f"Distributed {comm_primitive.upper()} ({world_size} GPUs)",
                kind=StageKind.P2P_RDMA if ("roce" in comm_primitive or "p2p" in comm_primitive) else StageKind.COLLECTIVE_COMM,
                active_axes=(),
                comm_primitive=comm_primitive,
                comm_world_size=world_size,
                comm_Payload_bytes=comm_bytes,
                overlapped_with_stage_id="main_comp",
            ),
            StageNode(
                stage_id="main_comp",
                name="Sequence-Parallel Online FlashAttention",
                kind=StageKind.MMA_LOOP,
                active_axes=("H_loc", "S_q", "D", "S_kv"),
                op_counts=StageOpCounts(
                    per_iter_ops={
                        "mma_auto": 4.0,
                        "sfu_exp2": 1.0 / max(1, k),
                        "valu_f32": 4.0 / max(1, k),
                        "cvt": 1.0 / max(1, k),
                    },
                    tile_rescaling_unit="vfma_f32",
                    tile_rescaling_axis="S_kv",
                    tile_rescaling_ops_per_step=2.0,
                ),
                accesses=[
                    TensorAccessSpec("Q_local", "read", ("H_loc", "S_q", "D"), can_stage_in_smem=True),
                    TensorAccessSpec("K_ring", "read", ("H_loc", "S_kv", "D"), can_stage_in_smem=True),
                    TensorAccessSpec("V_ring", "read", ("H_loc", "S_kv", "D"), can_stage_in_smem=True),
                    TensorAccessSpec("O_local", "write", ("H_loc", "S_q", "D")),
                ],
            ),
        ]
        if has_combine_stage:
            stages_att.append(
                StageNode(
                    stage_id="comm_combine",
                    name=f"Return {comm_primitive.upper()} ({world_size} GPUs)",
                    kind=StageKind.P2P_RDMA if "roce" in comm_primitive else StageKind.COLLECTIVE_COMM,
                    active_axes=(),
                    comm_primitive=comm_primitive,
                    comm_world_size=world_size,
                    comm_Payload_bytes=comm_bytes,
                    overlapped_with_stage_id="main_comp",
                )
            )
        dag_sp_att = AlgorithmicDAG(
            dag_id="dist_overlapped_attn_dag",
            name=f"{name} Overlapped Attention",
            description=description,
            axes=[
                AxisSpec("H_loc", h_local, AxisRole.BATCH, (1,)),
                AxisSpec("S_q", s_local, AxisRole.PARALLEL, (32, 64, 128)),
                AxisSpec("D", k, AxisRole.PARALLEL, (k,)),
                AxisSpec("S_kv", s_kv_total, AxisRole.REDUCTION, (32, 64)),
            ],
            stages=stages_att,
            block_threads_candidates=(128, 256),
            pipeline_stages_candidates=(1, 2),
            wave_role_candidates=(WaveRoleMode.SAME_WAVE, WaveRoleMode.PINGPONG_WAVE_GROUP),
            wait_policy_candidates=(WaitPolicy.DEFERRED, WaitPolicy.IMMEDIATE),
            comm_order_candidates=(
                CommOrderPolicy.SERIAL,
                CommOrderPolicy.COMPUTE_FIRST,
                CommOrderPolicy.COMM_FIRST,
                CommOrderPolicy.EXPERT_CHUNK_PIPELINE,
            ),
            comm_chunks_candidates=(2, 4, 8),
            movement_candidates=(MovementEngine.BSM_DIRECT,),
            swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
        )
        tensors = [
            TensorContract("Q_local", (1, s_local, h_local, k), act_dt, role="input"),
            TensorContract("K_ring", (1, s_kv_total, h_local, k), act_dt, role="input"),
            TensorContract("V_ring", (1, s_kv_total, h_local, k), act_dt, role="input"),
            TensorContract("O_local", (1, s_local, h_local, k), act_dt, role="output"),
        ]
        return KernelSpec(
            op_id=op_id, name=name, domain=domain, difficulty=difficulty,
            config_id=config_id, description=description, tensors=tensors, candidate_dags=[dag_sp_att],
            numerical_contract=NumericalContract(
                min_mul_dtype=DType.FP16,
                min_acc_dtype=DType.FP32,
                consistency_scope=ConsistencyScope.SYS if world_size > 1 else ConsistencyScope.GPU,
                memory_order=MemoryOrder.ACQ_REL if requires_rdma_poll else MemoryOrder.RELAXED,
                requires_rdma_gpu_polling=requires_rdma_poll,
            ),
            dynamic_stats=DynamicStats(sync_skew_ratio=skew_ratio),
        )

    # 分支 3：分布式分片稀疏嵌入 TBE Gather + AllToAllv + 稠密底塔重叠 (rec_c06)
    axes = []
    prefix: Tuple[str, ...] = ()
    if local_experts > 1:
        axes.append(AxisSpec("E", local_experts, AxisRole.EXPERT, (1,)))
        prefix = ("E",)
    axes.extend([
        AxisSpec("M", m, AxisRole.PARALLEL, (64, 128)),
        AxisSpec("N", n, AxisRole.PARALLEL, (64, 128, 256)),
        AxisSpec("K", k, AxisRole.REDUCTION, (32, 64)),
    ])

    stages: List[StageNode] = []
    if compute_flavor == "emb_mlp":
        stages.append(
            StageNode(
                stage_id="local_tbe_lookup",
                name="Local Sharded TBE Jagged Lookup",
                kind=StageKind.GATHER_SCATTER,
                active_axes=("M", "K"),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 2.0}),
                accesses=[
                    TensorAccessSpec("EmbIndices", "read", ("M",), bytes_per_point=32.0 * 4.0),
                    TensorAccessSpec("ShardedTable", "read", ("M", "K"), bytes_per_point=dtype.bytes_exact * 4.0, is_indirect_gather=True),
                ],
            )
        )

    comm_node = StageNode(
        stage_id="comm_dispatch",
        name=f"Distributed {comm_primitive.upper()} ({world_size} GPUs)",
        kind=StageKind.P2P_RDMA if "roce" in comm_primitive or "p2p" in comm_primitive else StageKind.COLLECTIVE_COMM,
        active_axes=(),
        comm_primitive=comm_primitive,
        comm_world_size=world_size,
        comm_Payload_bytes=comm_bytes,
        overlapped_with_stage_id="main_comp",
    )
    comp_node = StageNode(
        stage_id="main_comp",
        name="Main Compute Stage",
        kind=StageKind.MMA_LOOP,
        active_axes=prefix + ("M", "N", "K"),
        op_counts=StageOpCounts(per_iter_ops={"mma_auto": 2.0, "sfu_exp2": 0.5 / max(1, k)}),
        accesses=[
            TensorAccessSpec("Act", "read", prefix + ("M", "K"), can_stage_in_smem=True),
            TensorAccessSpec("Weight", "read", prefix + ("K", "N"), can_stage_in_smem=True),
            TensorAccessSpec("MidOut", "write", prefix + ("M", "N")),
        ],
    )
    if comm_after_compute:
        stages.extend([comp_node, comm_node])
    else:
        stages.extend([comm_node, comp_node])

    edges: List[TensorEdge] = []
    if local_experts > 1 and requires_rdma_poll:
        edges.append(
            TensorEdge(
                edge_id="dispatch_buf",
                src_stage_id="main_comp",
                dst_stage_id="comm_dispatch",
                indexed_axes=("M", "K"),
                elem_dtype=dtype,
                compressed_dtype=DType.INT8,
                allowed_residences=(ResidencePolicy.SMEM_COMPRESSED, ResidencePolicy.SMEM_TILE),
            )
        )

    if has_combine_stage:
        stages.append(
            StageNode(
                stage_id="comm_combine",
                name=f"Return {comm_primitive.upper()} ({world_size} GPUs)",
                kind=StageKind.P2P_RDMA if "roce" in comm_primitive else StageKind.COLLECTIVE_COMM,
                active_axes=(),
                comm_primitive=comm_primitive,
                comm_world_size=world_size,
                comm_Payload_bytes=comm_bytes,
                overlapped_with_stage_id="main_comp",
            )
        )
        stages.append(
            StageNode(
                stage_id="combine_reduce",
                name="Combine Token Weighted Reduction",
                kind=StageKind.GATHER_SCATTER,
                active_axes=("M", "K"),
                op_counts=StageOpCounts(per_iter_ops={"vfma_f32": 8.0}),
                accesses=[
                    TensorAccessSpec("RecvTokens", "read", ("M", "K"), bytes_per_point=dtype.bytes_exact * 8.0),
                    TensorAccessSpec("FinalOut", "atomic_add", ("M", "K"), bytes_per_point=dtype.bytes_exact),
                ],
            )
        )

    comm_orders = (
        (
            CommOrderPolicy.SERIAL,
            CommOrderPolicy.COMPUTE_FIRST,
            CommOrderPolicy.EXPERT_CHUNK_PIPELINE,
            CommOrderPolicy.TOKEN_CHUNK_PIPELINE,
        )
        if local_experts > 1
        else (
            CommOrderPolicy.SERIAL,
            CommOrderPolicy.COMPUTE_FIRST,
            CommOrderPolicy.COMM_FIRST,
        )
    )
    dag = AlgorithmicDAG(
        dag_id="dist_overlapped_dag",
        name=f"{name} Overlapped Pipeline",
        description=description,
        axes=axes,
        stages=stages,
        edges=edges,
        block_threads_candidates=(128, 256, 512) if (m >= 256 and n >= 256) else (128, 256),
        group_m_candidates=(4, 8),
        pipeline_stages_candidates=(2,),
        wait_policy_candidates=(WaitPolicy.DEFERRED,),
        comm_order_candidates=comm_orders,
        comm_chunks_candidates=(2, 4, 8) if local_experts > 1 else (1, 2, 4),
        movement_candidates=(MovementEngine.BSM_DIRECT,),
        swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
        reduction_candidates=(
            (ReductionPolicy.ROW_EXCLUSIVE_GATHER, ReductionPolicy.GLOBAL_ATOMIC_DIRECT)
            if has_combine_stage
            else (ReductionPolicy.WAVE_SHUFFLE,)
        ),
    )

    final_out_shape = (
        (max(1, m // max(1, world_size)), n)
        if comm_primitive == "reducescatter" and not has_combine_stage
        else (m, k if has_combine_stage else n)
    )
    tensors = [
        TensorContract("Act", prefix_shape(local_experts, (m, k)), dtype, role="input"),
        TensorContract("Weight", prefix_shape(local_experts, (k, n)), dtype, role="weight"),
        TensorContract("MidOut", prefix_shape(local_experts, (m, n)), dtype, role="workspace"),
        TensorContract("FinalOut", final_out_shape, dtype, role="output"),
    ]
    if compute_flavor == "emb_mlp":
        tensors.append(TensorContract("EmbIndices", (m, 32), DType.INT32, role="input"))
        tensors.append(TensorContract("ShardedTable", (524288, k // 4), dtype, role="input"))
    if has_combine_stage:
        tensors.append(TensorContract("RecvTokens", (m, 8, k), dtype, role="input"))

    return KernelSpec(
        op_id=op_id,
        name=name,
        domain=domain,
        difficulty=difficulty,
        config_id=config_id,
        description=description,
        tensors=tensors,
        candidate_dags=[dag],
        numerical_contract=NumericalContract(
            min_mul_dtype=DType.INT8 if dtype == DType.INT8 else DType.FP16,
            min_acc_dtype=DType.FP32,
            consistency_scope=ConsistencyScope.SYS if world_size > 1 else ConsistencyScope.GPU,
            memory_order=MemoryOrder.ACQ_REL if requires_rdma_poll else MemoryOrder.RELAXED,
            requires_rdma_gpu_polling=requires_rdma_poll,
        ),
        dynamic_stats=DynamicStats(
            working_set_hot_bytes=(524288 * (k // 4) * dtype.bytes_exact * 0.15) if compute_flavor == "emb_mlp" else None,
            sync_skew_ratio=skew_ratio,
            atomic_hot_collision_ratio=0.05,
            atomic_unique_buckets=m * k,
        ),
    )
