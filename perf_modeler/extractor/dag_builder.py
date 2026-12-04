"""从符号执行轨迹合成多候选 P-HTDG 算法图（unfused_eager / fused_kernel / 特化原语图）。"""

from collections import Counter
from dataclasses import replace
import math
from typing import (
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)
from .returned_storage import covers_all_storage
from ..core.attention_work import sdpa_head_group
from ..core.compute_model import reports_flops
from .destination_store import final_destination_store
from .paged_kv import indexed_write_dependencies
from .topk import (
    comparison_ops,
    materialized_bitonic,
    shared_bitonic,
)
from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    DynamicStats,
    StageNode,
    StageOpCounts,
    TensorAccessSpec,
    TensorContract,
    TensorEdge,
)
from ..schemas.types import (
    AxisRole,
    CommOrderPolicy,
    DType,
    MovementEngine,
    ReductionPolicy,
    ResidencePolicy,
    StageKind,
    SwizzleMode,
    WaitPolicy,
    WaveRoleMode,
)
from .symbolic_runtime import _TraceContext
from .symbolic_tensor import TracerTensor, _TracedOp


def _tile_candidates_for_extent(ext: int, is_mma: bool = False) -> Tuple[int, ...]:
    e = max(1, int(ext))
    if e == 1:
        return (1,)
    pool = (16, 32, 64, 128, 256) if is_mma else (64, 128, 256, 512, 1024)
    cands = sorted({max(1, min(e, t)) for t in pool if t <= max(min(pool), e * 2)})
    return tuple(cands) if cands else (min(e, 64),)


def _detect_attention_subgraph(ops: Sequence[_TracedOp]) -> Optional[Tuple[int, int, int, List[int]]]:
    """检测 matmul(Q, K^T) -> [可选逐元素缩放/偏置/掩码多分支] -> softmax -> matmul(P, V) 注意力子图。"""
    prod_map = {op.outputs[0].name: idx for idx, op in enumerate(ops) if op.outputs}
    for pv_idx, pv_op in enumerate(ops):
        if pv_op.op_type != "matmul":
            continue
        p_t, v_t = pv_op.inputs[0], pv_op.inputs[1]
        sm_idx = prod_map.get(p_t.name)
        if (sm_idx is None or ops[sm_idx].op_type != "softmax"
                or ops[sm_idx].attrs["dim"] != p_t.ndim - 1):
            continue
        sm_in = ops[sm_idx].inputs[0]
        queue: List[Tuple[TracerTensor, List[int]]] = [(sm_in, [])]
        visited_names = set()
        qk_idx: Optional[int] = None
        mid_indices: List[int] = []
        while queue:
            cur_t, path_mids = queue.pop(0)
            if cur_t.name in visited_names or cur_t.name not in prod_map:
                continue
            visited_names.add(cur_t.name)
            cand_idx = prod_map[cur_t.name]
            cand_op = ops[cand_idx]
            if cand_op.op_type == "matmul":
                q_cand, kt_cand = cand_op.inputs[0], cand_op.inputs[1]
                if q_cand.shape[-1] == v_t.shape[-1] and kt_cand.shape[-1] == v_t.shape[-2]:
                    qk_idx = cand_idx
                    mid_indices = path_mids
                    break
            elif cand_op.op_type == "pointwise":
                next_mids = [*path_mids, cand_idx]
                for inp in cand_op.inputs:
                    if inp.name in prod_map:
                        queue.append((inp, next_mids))
        if qk_idx is not None:
            return (qk_idx, sm_idx, pv_idx, sorted(set(mid_indices)))
    return None


def _pointwise_identity_edges(ops):
    """Prove that all reads of a producer by this pointwise op address its own output index."""
    producers = {out.root_name: (op, out) for op in ops for out in op.outputs}
    identities = set()
    for op in ops:
        if op.op_type != "pointwise":
            continue
        for root in {value.root_name for value in op.inputs} & producers.keys():
            producer, original = producers[root]
            reads = [value for value in op.inputs if value.root_name == root]
            same_indices = original.shape == op.outputs[0].shape and all(
                v.shape == original.shape and v.offset_bytes == original.offset_bytes
                and all(n == 1 or a == b for n, a, b in zip(original.shape, original.strides, v.strides))
                for v in reads
            )
            if same_indices:
                identities.add((producer.op_id, op.op_id))
    return identities


def _sdpa_stage(op, axis):
    """Schedule online QK/softmax/PV over real score rows and the KV reduction."""
    q, k, v, *masks = op.inputs
    out = op.outputs[0]
    prefix = out.shape[:-2]
    outer = tuple(axis("AB", i, extent, AxisRole.BATCH) for i, extent in enumerate(prefix))
    q_len, width = q.shape[-2:]
    kv_len, v_width = v.shape[-2:]
    row = axis("AQ", 0, q_len, AxisRole.PARALLEL, is_mma=True)
    col = axis("AV", 1, v_width, AxisRole.PARALLEL, is_mma=True)
    seq = axis("AK", 2, kv_len, AxisRole.REDUCTION, is_mma=True)
    out_axes = (*outer, row, col)
    active = (*out_axes, seq)
    causal = op.attrs["mask_kind"] == "causal_upper_left"
    pairs = op.attrs["valid_score_pairs_per_head"] if causal else q_len * kv_len
    density = pairs / max(1, q_len * kv_len)
    per_score = density / max(1, v_width)
    # Non-square upper-left causality excludes keys after the last query in every row.
    key_fraction = min(q_len, kv_len) / max(1, kv_len) if causal else 1.0

    def prefix_projection(t):
        axes = outer[len(outer) - len(t.shape[:-2]):]
        return tuple(a for a, n in zip(axes, t.shape[:-2]) if n > 1)

    q_width = width / max(1, v_width)
    reads = [(q, (*prefix_projection(q), row, col), q_width)]
    for t, feature_ratio, group in zip((k, v), (q_width, 1.0), op.attrs["kv_head_group_sizes"]):
        # A singleton head is broadcast via its projection; other GQA heads own groups of query heads.
        head_reuse = group if t.ndim > 2 and t.shape[-3] > 1 else 1
        reads.append((t, (*prefix_projection(t), seq, col), feature_ratio * key_fraction / head_reuse))
    for mask in masks:
        score_axes = (*outer, row, seq)
        projection = score_axes[len(score_axes) - mask.ndim:]
        reads.append((mask, tuple(a for a, n in zip(projection, mask.shape) if n > 1), 1.0))
    counts = {"mma_auto": 2 * (width + v_width) * per_score, "sfu_exp2": per_score,
              "valu_f32": (4 + (op.attrs["scale"] != 1) + (op.attrs["mask_kind"] == "additive")) * per_score}
    if causal or op.attrs["mask_kind"] == "bool_true_keeps":
        counts["ialu_u32"] = per_score
    stage = StageNode(f"st_{op.op_id}_sdpa", "SDPA online softmax", StageKind.MMA_LOOP, active,
        StageOpCounts(counts, tile_rescaling_unit="valu_f32", tile_rescaling_axis=seq,
                      tile_rescaling_ops_per_step=density),
        reduction_axes=(seq,))
    return stage, out_axes, reads


def _materialized_sdpa(op, online):
    """The explicit strategy stores FP32 scores and probabilities between separate launches."""
    stage = online.stages[0]
    *batch, row, value_width, seq = stage.active_axes
    qk_width = op.attrs["qk_width"]
    channel = AxisSpec("DQK", qk_width, AxisRole.REDUCTION, _tile_candidates_for_extent(qk_width, is_mma=True))
    score_axes = (*batch, row, seq)
    intermediate = DType(op.attrs["accumulator_dtype"])
    q_read, k_read, v_read, *other = stage.accesses
    mask_reads, output = other[:-1], other[-1]
    def qk_projection(read):
        # The materialized score matrix has its own contraction axis.
        return replace(read, indexed_axes=(*read.indexed_axes, channel.name), elements_per_point=1)
    qk = StageNode("sdpa_qk", "QK to score matrix", StageKind.MMA_LOOP,
                   (*score_axes, channel.name), StageOpCounts({"mma_auto": 2.0}),
                   [qk_projection(q_read), qk_projection(k_read)],
                   reduction_axes=(channel.name,), primitive_ids=(op.op_id,))
    mask = op.attrs["mask_kind"]
    point_ops = {"sfu_exp2": 1.0, "valu_f32": 4.0 + (op.attrs["scale"] != 1) + (mask == "additive")}
    if mask in ("causal_upper_left", "bool_true_keeps"):
        point_ops["ialu_u32"] = 1.0
    sm = StageNode("sdpa_softmax", "Scaled, masked safe softmax", StageKind.REDUCTION_LOOP, score_axes,
                   StageOpCounts(point_ops), mask_reads, reduction_axes=(seq,), primitive_ids=(op.op_id,))
    # Materialized floating probabilities retain accumulator precision during the value contraction.
    pv_unit = "mma_f64" if intermediate == DType.FP64 else "vfma_f32"
    pv = StageNode("sdpa_pv", "Probability times value", StageKind.REDUCTION_LOOP,
                   (*batch, row, value_width, seq), StageOpCounts({pv_unit: 2.0}),
                   [replace(v_read, elements_per_point=1), output],
                   reduction_axes=(seq,), primitive_ids=(op.op_id,))
    edges = [TensorEdge(name, src, dst, score_axes, intermediate,
                        allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,))
             for name, src, dst in (("scores", qk.stage_id, sm.stage_id), ("probabilities", sm.stage_id, pv.stage_id))]
    return replace(online, dag_id="sdpa_materialized", name="SDPA with materialized score and probability matrices",
                   axes=[*online.axes, channel], stages=[qk, sm, pv], edges=edges, is_framework_baseline=False)


def _build_general_dags(
    ctx: _TraceContext,
    final_outputs: Sequence[TracerTensor],
    all_contracts: Dict[str, TensorContract],
    dynamic_stats: DynamicStats,
    returned_topk: Dict[int, List[TracerTensor]],
    output_writes: Dict[int, str],
    materialized_edge_stores: Dict[str, str],
) -> List[AlgorithmicDAG]:
    """由通用追踪算子链生成 unfused_eager_dag 与 fused_kernel_dag（以及可选注意力竞标图）。"""
    # 为所有中间/最终张量建立标准化形状轴池，复用相同尺寸与维位的问题轴以支持跨阶段融合边
    axis_pool: Dict[Tuple[str, int, int], AxisSpec] = {}

    def _get_axis(role_tag: str, pos: int, ext: int, role: AxisRole, is_mma: bool = False) -> str:
        key = (role_tag, pos, int(ext))
        if key not in axis_pool:
            nm = f"{role_tag}{pos}_{ext}" if role_tag != "B" else f"B{pos}_{ext}"
            axis_pool[key] = AxisSpec(
                name=nm,
                extent=max(1, int(ext)),
                role=role,
                tile_candidates=_tile_candidates_for_extent(ext, is_mma=is_mma),
            )
        elif is_mma:
            prev = axis_pool[key]
            merged = tuple(sorted(set(prev.tile_candidates) | set(_tile_candidates_for_extent(ext, is_mma=True))))
            axis_pool[key].tile_candidates = merged
        return axis_pool[key].name

    def _shape_axes(shp: Tuple[int, ...], *, red_dims: Tuple[int, ...] = ()) -> Tuple[str, ...]:
        if not shp:
            return (_get_axis("S", 0, 1, AxisRole.PARALLEL),)
        names: List[str] = []
        for idx, d in enumerate(shp):
            r = AxisRole.REDUCTION if idx in red_dims else AxisRole.PARALLEL
            tag = "R" if idx in red_dims else "P"
            names.append(_get_axis(tag, idx, d, r))
        return tuple(names)

    def _project_input_axes(out_shape: Tuple[int, ...], out_axes: Tuple[str, ...], inp: TracerTensor) -> Tuple[str, ...]:
        if not inp.shape:
            return ()
        pad = len(out_shape) - len(inp.shape)
        res: List[str] = []
        for i, ext in enumerate(inp.shape):
            if ext > 1 and inp.strides[i] != 0 and 0 <= pad + i < len(out_axes):
                res.append(out_axes[pad + i])
        return tuple(res)

    final_names = {t.name for t in final_outputs}
    # A caller can observe a mutated input even if the function returns a later result.
    for op in ctx.ops:
        if op.attrs.get("writes_destination") or op.attrs.get("sub_op") == "copy_":
            final_names.update(out.name for out in op.outputs if out.root_name in ctx.root_tensors)
    has_mma = any(op.op_type in {"matmul", "sdpa"} for op in ctx.ops)
    has_atomic = any(op.op_type == "atomic_scatter" for op in ctx.ops)
    has_comm = any(op.op_type == "collective" for op in ctx.ops)

    # 1. 构建未融合逐阶段参考图 (unfused_eager_dag)
    eager_stages: List[StageNode] = []
    eager_edges: List[TensorEdge] = []
    segment_views = {}
    producer_stage_of: Dict[str, Tuple[str, Tuple[str, ...], DType]] = {}

    def _producer_for(inp: TracerTensor) -> Optional[Tuple[str, Tuple[str, ...], DType]]:
        if inp.name in producer_stage_of:
            return producer_stage_of[inp.name]
        if inp.root_name in producer_stage_of:
            return producer_stage_of[inp.root_name]
        return None

    def _resolve_input_contract_name(inp: TracerTensor) -> Optional[str]:
        if inp.root_name not in all_contracts:
            return None
        root_tc = all_contracts[inp.root_name]
        if (
            inp.shape == root_tc.shape
            and inp.strides == root_tc.physical_strides
            and inp.alignment_bytes == root_tc.alignment_bytes
        ):
            return inp.root_name
        view_nm = inp.name if inp.name not in all_contracts else f"{inp.root_name}_view_{len(all_contracts)}"
        if view_nm not in all_contracts:
            s_elem = (
                1
                if (not inp.strides or inp.strides[-1] in (0, 1))
                else max(1, abs(int(inp.strides[-1])))
            )
            all_contracts[view_nm] = TensorContract(
                name=view_nm,
                shape=inp.shape,
                dtype=inp.dtype,
                role=root_tc.role,
                storage=root_tc.storage,
                alignment_bytes=inp.alignment_bytes,
                stride_elements=s_elem,
                physical_strides=inp.strides,
            )
        return view_nm

    def _read_or_edge(value, axes, stage_id, accesses, *, indirect=False, slice_dim=None):
        producer = _producer_for(value)
        if producer is not None:
            src, _, dtype = producer
            eager_edges.append(TensorEdge(
                f"e_{src}_to_{stage_id}_{value.name}", src, stage_id, axes, dtype,
                allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
            ))
        else:
            name = _resolve_input_contract_name(value)
            if name is not None:
                accesses.append(TensorAccessSpec(name, "read", axes, is_indirect_gather=indirect,
                                                 slice_dim=slice_dim))

    for op in ctx.ops:
        st_id = f"st_{op.op_id}_{op.op_type}"
        out_t = op.outputs[0]

        if op.op_type == "cumsum":
            axes = _shape_axes(out_t.shape)
            accesses = []
            _read_or_edge(op.inputs[0], axes, st_id, accesses)
            if any(t.producer_op_id == op.op_id for t in final_outputs):
                returned = next(t for t in final_outputs if t.producer_op_id == op.op_id)
                accesses.append(TensorAccessSpec(returned.root_name, "write", axes))
            eager_stages.append(StageNode(st_id, "Inclusive prefix sum", StageKind.PREFIX_SCAN, axes,
                                          accesses=accesses, prefix_scan=dict(op.attrs)))
            producer_stage_of[out_t.name] = (st_id, axes, out_t.dtype)

        elif op.op_type == "repeat_interleave":
            source, = op.inputs
            axis, repeats = op.attrs["dim"], op.attrs["repeats"]
            axes = _shape_axes(out_t.shape)
            reads = tuple(a for a, n, stride in zip(axes, source.shape, source.strides) if n > 1 and stride)
            group = ((axes[axis], repeats),) if axes[axis] in reads and repeats > 1 else ()
            accesses = []
            parent = _producer_for(source)
            if parent:
                eager_edges.append(TensorEdge(
                    f"e_{parent[0]}_to_{st_id}_{source.name}", parent[0], st_id, reads, source.dtype,
                    elements_per_point=1 / repeats if group else 1,
                    allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,)))
            else:
                accesses.append(TensorAccessSpec(_resolve_input_contract_name(source), "read", reads, grouped_axes=group))
            if out_t.name in final_names and out_t.root_name in all_contracts:
                accesses.append(TensorAccessSpec(out_t.root_name, "write", axes))
            eager_stages.append(StageNode(st_id, "Materialize repeated elements", StageKind.SIMT_LOOP,
                                          axes, StageOpCounts({}, logical_flops_per_iter=0), accesses))
            producer_stage_of[out_t.name] = (st_id, axes, out_t.dtype)

        elif op.op_type == "cat":
            axis = op.attrs["dim"]
            axes = _shape_axes(out_t.shape)
            accesses = []
            for slot, value in enumerate(op.inputs):
                if not value.numel():
                    continue
                # A segment supplies only its own interval along the concatenation axis.
                span = value.shape[axis] / out_t.shape[axis]
                parent = _producer_for(value)
                if parent:
                    edge_id = f"e_{parent[0]}_to_{st_id}_segment_{slot}"
                    segment_views[edge_id] = value
                    eager_edges.append(TensorEdge(edge_id, parent[0], st_id, axes, value.dtype,
                        elements_per_point=span, allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,)))
                else:
                    accesses.append(TensorAccessSpec(_resolve_input_contract_name(value), "read", axes,
                                                     elements_per_point=span))
            if out_t.name in final_names and out_t.root_name in all_contracts:
                accesses.append(TensorAccessSpec(out_t.root_name, "write", axes))
            counts = {"ialu_u32": 6.0}
            converted = sum(t.numel() for t in op.inputs if t.dtype != out_t.dtype)
            if converted:
                counts["cvt"] = converted / out_t.numel()
            eager_stages.append(StageNode(st_id, "Concatenate tensor segments", StageKind.SIMT_LOOP,
                                          axes, StageOpCounts(counts, logical_flops_per_iter=0), accesses))
            producer_stage_of[out_t.name] = (st_id, axes, out_t.dtype)

        elif op.op_type == "topk":
            if not out_t.numel():
                continue
            inp = op.inputs[0]
            dim = op.attrs["dim"]
            width = inp.shape[dim] if inp.ndim else 1
            k = op.attrs["k"] if inp.ndim else 1
            input_axes = _shape_axes(inp.shape or (1,), red_dims=(dim,))
            red = input_axes[dim]
            output_axes = tuple(a for a in input_axes if a != red)
            accesses = []
            _read_or_edge(inp, input_axes, st_id, accesses)
            counts = comparison_ops(inp.dtype)
            if k > 1:
                # A row element's stable rank is the count of other elements
                # that precede it. Winners write to distinct slots rank < k.
                candidate = _get_axis("Candidate", dim, width, AxisRole.PARALLEL)
                key_axes = list(input_axes)
                key_axes[dim] = candidate
                if _producer_for(inp) is None:
                    _read_or_edge(inp, tuple(key_axes), st_id, accesses)
                else:
                    # The candidate is one more read of the same intermediate.
                    # A second edge would materialize that producer twice.
                    name = inp.root_name
                    if name not in all_contracts:
                        all_contracts[name] = TensorContract(name, inp.shape, inp.dtype, role="workspace",
                                                            physical_strides=inp.strides)
                    accesses.append(TensorAccessSpec(name, "read", tuple(key_axes)))
                output_axes = tuple(key_axes)
                counts["ialu_u32"] += 1
                active = (*input_axes[:dim], candidate, *input_axes[dim:])
            else:
                active = input_axes
            for result in op.outputs:
                for out_view in returned_topk[id(result)]:
                    accesses.append(TensorAccessSpec(out_view.root_name, "write", output_axes,
                        elements_per_point=k/width if k > 1 else 1, is_indirect_gather=k > 1))
                producer_stage_of[result.name] = (st_id, output_axes, result.dtype)
            eager_stages.append(StageNode(st_id, "Rank keys by pairwise comparison" if k > 1 else "Reduce key-index pairs",
                StageKind.REDUCTION_LOOP, active, StageOpCounts(counts), accesses, reduction_axes=(red,)))

        elif op.op_type == "sdpa":
            stage, out_ax, reads = _sdpa_stage(op, _get_axis)
            for slot, (inp, axes, elements) in enumerate(reads):
                parent = _producer_for(inp)
                if parent is not None:
                    eager_edges.append(TensorEdge(
                        f"e_{parent[0]}_to_{st_id}_{inp.name}", parent[0], st_id, axes, inp.dtype,
                        elements_per_point=elements, allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
                    ))
                else:
                    name = _resolve_input_contract_name(inp)
                    groups = ()
                    if slot in (1, 2) and len(stage.active_axes) >= 4:
                        singleton = inp.ndim == 2 or inp.shape[-3] == 1
                        group = out_t.shape[-3] if singleton else op.attrs["kv_head_group_sizes"][slot - 1]
                        if group > 1:
                            head = stage.active_axes[-4]
                            groups = ((head, group),)
                            if singleton:
                                axes = (*axes[:-2], head, *axes[-2:])
                            else:
                                elements *= group
                    if slot in (0, 1):
                        # Every independent V stripe needs all Q/K channels for its scores.
                        axes = axes[:-1]
                        elements *= op.attrs["value_width"]
                    stage.accesses.append(TensorAccessSpec(name, "read", axes,
                        elements_per_point=elements, grouped_axes=groups, can_stage_in_smem=True))
            returned = next((t for t in final_outputs if t.producer_op_id == op.op_id), None)
            if returned is not None:
                stage.accesses.append(TensorAccessSpec(returned.root_name, "write", out_ax))
            eager_stages.append(stage)
            producer_stage_of[out_t.name] = (st_id, out_ax, out_t.dtype)

        elif op.op_type == "matmul":
            a_t, b_t = op.inputs[0], op.inputs[1]
            b_dims = out_t.shape[:-2]
            m_ext, n_ext, k_ext = a_t.shape[-2], b_t.shape[-1], a_t.shape[-1]
            b_ax = tuple(_get_axis("B", i, ext, AxisRole.BATCH) for i, ext in enumerate(b_dims))
            m_ax = _get_axis("M", 0, m_ext, AxisRole.PARALLEL, is_mma=True)
            n_ax = _get_axis("N", 1, n_ext, AxisRole.PARALLEL, is_mma=True)
            k_ax = _get_axis("K", 2, k_ext, AxisRole.REDUCTION, is_mma=True)
            active = (*b_ax, m_ax, n_ax, k_ax)
            out_ax = (*b_ax, m_ax, n_ax)
            accs: List[TensorAccessSpec] = []
            for inp, i_ax in ((a_t, (*b_ax, m_ax, k_ax)), (b_t, (*b_ax, k_ax, n_ax))):
                prod_info = _producer_for(inp)
                if prod_info is not None:
                    src_sid, _, src_dt = prod_info
                    eager_edges.append(
                        TensorEdge(
                            edge_id=f"e_{src_sid}_to_{st_id}_{inp.name}",
                            src_stage_id=src_sid,
                            dst_stage_id=st_id,
                            indexed_axes=i_ax,
                            elem_dtype=src_dt,
                            allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
                        )
                    )
                else:
                    c_nm = _resolve_input_contract_name(inp)
                    if c_nm is not None:
                        accs.append(TensorAccessSpec(c_nm, "read", i_ax, can_stage_in_smem=True))
            if op.attrs.get("has_bias") and len(op.inputs) >= 3:
                bias_t = op.inputs[2]
                bias_axes = _project_input_axes(out_t.shape, out_ax, bias_t)
                producer = _producer_for(bias_t)
                if producer is not None:
                    src_sid, _, src_dtype = producer
                    eager_edges.append(TensorEdge(
                        f"e_{src_sid}_to_{st_id}_{bias_t.name}", src_sid, st_id, bias_axes,
                        src_dtype, allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
                    ))
                else:
                    b_nm = _resolve_input_contract_name(bias_t)
                    if b_nm is not None:
                        accs.append(TensorAccessSpec(b_nm, "read", bias_axes))
            if out_t.name in final_names and out_t.root_name in all_contracts:
                accs.append(TensorAccessSpec(out_t.root_name, "write", out_ax))
            is_gemv = m_ext == 1 and math.prod(b_dims, start=1) == 1 and not out_t.dtype.is_floating
            op_unit = "vfma_f32" if (a_t.dtype == DType.FP32 and m_ext == 1) or is_gemv else "mma_auto"
            st_kind = StageKind.REDUCTION_LOOP if op_unit == "vfma_f32" else StageKind.MMA_LOOP
            contraction_flops = 0.0
            if a_t.dtype.is_floating:
                contraction_flops = 2.0 + (1.0 / k_ext if op.attrs.get("has_bias") and k_ext else 0.0)
            eager_stages.append(
                StageNode(
                    stage_id=st_id,
                    name=f"matmul_{op.op_id}",
                    kind=st_kind,
                    active_axes=active,
                    op_counts=StageOpCounts({op_unit: 2.0}, logical_flops_per_iter=contraction_flops),
                    accesses=accs,
                    reduction_axes=(k_ax,),
                )
            )
            producer_stage_of[out_t.name] = (st_id, out_ax, out_t.dtype)

        elif op.op_type in ("reduction", "softmax", "rms_norm", "layer_norm"):
            x_t = op.inputs[0]
            if op.op_type == "reduction":
                r_dims = tuple(op.attrs["dims"])
                op_c = dict(op.attrs["op_counts"])
            elif op.op_type == "softmax":
                r_dims = (int(op.attrs["dim"]),)
                op_c = {"sfu_exp2": 1.0, "valu_f32": 4.0}
            else:
                r_dims = op.attrs["dims"]
                normalized_elements = math.prod(x_t.shape[i] for i in r_dims)
                centered = int(op.op_type == "layer_norm")
                op_c = {"vfma_f32": 1.0 + centered, "valu_f32": 2.0 + centered,
                        "sfu_rsqrt": 1.0 / max(1, normalized_elements)}
            iteration_shape = x_t.shape
            if (len(ctx.ops) == 1 and len(op.inputs) == 1 and x_t.ndim > 2
                    and r_dims == (x_t.ndim - 1,) and x_t.is_contiguous()):
                # The contiguous prefix enumerates independent rows. Coalesce only
                # the iteration axes; the caller's tensor shape and strides survive.
                iteration_shape = (math.prod(x_t.shape[:-1]), x_t.shape[-1])
                r_dims = (1,)
            active = _shape_axes(iteration_shape, red_dims=r_dims)
            red_ax = tuple(active[i] for i in r_dims if i < len(active))
            par_ax = tuple(ax for i, ax in enumerate(active) if i not in r_dims)
            out_ax = active if op.op_type in ("softmax", "rms_norm", "layer_norm") else par_ax
            accs = []
            seen_src = set()
            for inp in op.inputs:
                p_ax = active if inp.shape == x_t.shape else _project_input_axes(x_t.shape, active, inp)
                prod_info = _producer_for(inp)
                if prod_info is not None:
                    src_sid, _, src_dt = prod_info
                    if src_sid not in seen_src:
                        seen_src.add(src_sid)
                        eager_edges.append(
                            TensorEdge(
                                edge_id=f"e_{src_sid}_to_{st_id}_{inp.name}",
                                src_stage_id=src_sid,
                                dst_stage_id=st_id,
                                indexed_axes=p_ax,
                                elem_dtype=src_dt,
                                allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
                            )
                        )
                else:
                    c_nm = _resolve_input_contract_name(inp)
                    if c_nm is not None:
                        bpp = inp.dtype.bytes_exact * 2.0 if op.op_type in ("rms_norm", "layer_norm") and inp is x_t else None
                        accs.append(TensorAccessSpec(c_nm, "read", p_ax, bytes_per_point=bpp))
            if out_t.name in final_names and out_t.root_name in all_contracts:
                accs.append(TensorAccessSpec(out_t.root_name, "write", out_ax))
            eager_stages.append(
                StageNode(
                    stage_id=st_id,
                    name=f"{op.op_type}_{op.op_id}",
                    kind=StageKind.REDUCTION_LOOP,
                    active_axes=active,
                    op_counts=StageOpCounts(op_c),
                    accesses=accs,
                    reduction_axes=red_ax,
                )
            )
            producer_stage_of[out_t.name] = (st_id, out_ax, out_t.dtype)

        elif op.op_type == "gather":
            table_t, idx_t = op.inputs[0], op.inputs[1]
            out_ax = _shape_axes(out_t.shape)
            idx_ax = out_ax[: idx_t.ndim]
            accs = []
            _read_or_edge(idx_t, idx_ax, st_id, accs)
            _read_or_edge(table_t, out_ax, st_id, accs, indirect=True)
            if out_t.name in final_names and out_t.root_name in all_contracts:
                accs.append(TensorAccessSpec(out_t.root_name, "write", out_ax))
            eager_stages.append(
                StageNode(
                    stage_id=st_id,
                    name=f"gather_{op.op_id}",
                    kind=StageKind.GATHER_SCATTER,
                    active_axes=out_ax,
                    op_counts=StageOpCounts({"ialu_u32": 4.0}),
                    accesses=accs,
                )
            )
            producer_stage_of[out_t.name] = (st_id, out_ax, out_t.dtype)

        elif op.op_type == "index_copy":
            dst, index, source = op.inputs
            axes = _shape_axes(source.shape)
            index_axis = (axes[op.attrs["dim"]],)
            accesses = []
            _read_or_edge(index, index_axis, st_id, accesses)
            _read_or_edge(source, axes, st_id, accesses, slice_dim=op.attrs["dim"])
            dst_name = _resolve_input_contract_name(dst)
            if dst_name is None:
                raise NotImplementedError("index_copy_ needs a destination with a storage contract")
            accesses.append(TensorAccessSpec(dst_name, "write", axes, is_indirect_gather=True,
                                             slice_dim=op.attrs["dim"]))
            eager_stages.append(StageNode(
                st_id, op.attrs["sub_op"], StageKind.GATHER_SCATTER, axes,
                StageOpCounts({"ialu_u32": 1.0}), accesses,
            ))

        elif op.op_type == "atomic_scatter":
            dst_t, idx_t, src_t = op.inputs[0], op.inputs[1], op.inputs[2]
            act_ax = _shape_axes(src_t.shape)
            idx_ax = act_ax[: idx_t.ndim]
            accs = []
            idx_nm = _resolve_input_contract_name(idx_t)
            if idx_nm is not None:
                accs.append(TensorAccessSpec(idx_nm, "read", idx_ax))
            prod_info = _producer_for(src_t)
            if prod_info is not None:
                src_sid, _, src_dt = prod_info
                eager_edges.append(
                    TensorEdge(
                        edge_id=f"e_{src_sid}_to_{st_id}_{src_t.name}",
                        src_stage_id=src_sid,
                        dst_stage_id=st_id,
                        indexed_axes=act_ax,
                        elem_dtype=src_dt,
                        allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
                    )
                )
            else:
                src_nm = _resolve_input_contract_name(src_t)
                if src_nm is not None:
                    accs.append(TensorAccessSpec(src_nm, "read", act_ax))
            target_contract = dst_t.root_name if dst_t.root_name in all_contracts else out_t.root_name
            if target_contract in all_contracts:
                accs.append(TensorAccessSpec(target_contract, "atomic_add", act_ax, is_indirect_gather=True))
            eager_stages.append(
                StageNode(
                    stage_id=st_id,
                    name=f"{op.attrs['scatter_kind']}_{op.op_id}",
                    kind=StageKind.GATHER_SCATTER,
                    active_axes=act_ax,
                    op_counts=StageOpCounts({"valu_f32": 1.0, "ialu_u32": 4.0}),
                    accesses=accs,
                )
            )
            producer_stage_of[out_t.name] = (st_id, act_ax, out_t.dtype)

        elif op.op_type in ("collective", "device_copy"):
            inp_t = op.inputs[0]
            is_copy = op.op_type == "device_copy"
            primitive = op.attrs.get("primitive", "d2d")
            prev_compute = next((s.stage_id for s in reversed(eager_stages)
                                 if s.kind not in (StageKind.DMA_COPY, StageKind.COLLECTIVE_COMM)), None)
            out_ax = _shape_axes(out_t.shape)
            prod_info = _producer_for(inp_t)
            if prod_info is not None:
                src_sid, _, src_dt = prod_info
                eager_edges.append(
                    TensorEdge(
                        edge_id=f"e_{src_sid}_to_{st_id}_{inp_t.name}",
                        src_stage_id=src_sid,
                        dst_stage_id=st_id,
                        indexed_axes=out_ax,
                        elem_dtype=src_dt,
                        allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
                    )
                )
            eager_stages.append(
                StageNode(
                    stage_id=st_id,
                    name=f"{primitive}_{op.op_id}",
                    kind=StageKind.DMA_COPY if is_copy else StageKind.COLLECTIVE_COMM,
                    active_axes=out_ax,
                    comm_primitive=primitive,
                    comm_world_size=int(op.attrs.get("world_size", 1)),
                    comm_Payload_bytes=float(inp_t.numel() * inp_t.dtype.bytes_exact
                                             * (op.attrs["world_size"] if primitive == "allgather" else 1)),
                    comm_dtype=None if is_copy else inp_t.dtype.value,
                    comm_reduction=op.attrs.get("reduction", "sum"),
                    comm_ranks=tuple(op.attrs.get("ranks", ())),
                    overlapped_with_stage_id=None if is_copy else prev_compute,
                )
            )
            producer_stage_of[out_t.name] = (st_id, out_ax, out_t.dtype)

        else:
            # Elementwise iteration over the output domain.
            out_ax = _shape_axes(out_t.shape)
            op_c = dict(op.attrs.get("op_counts", {}))
            per_iter_flops = op.attrs.get("logical_flops_per_iter",
                                          sum(count for unit, count in op_c.items() if reports_flops(unit)))
            accs = []
            seen_contracts = set()
            seen_src = set()
            for inp in op.inputs:
                p_ax = _project_input_axes(out_t.shape, out_ax, inp)
                prod_info = _producer_for(inp)
                if prod_info is not None:
                    src_sid, _, src_dt = prod_info
                    source_value = (src_sid, inp.root_name)
                    if source_value not in seen_src:
                        seen_src.add(source_value)
                        eager_edges.append(
                            TensorEdge(
                                edge_id=f"e_{src_sid}_to_{st_id}_{inp.name}",
                                src_stage_id=src_sid,
                                dst_stage_id=st_id,
                                indexed_axes=p_ax,
                                elem_dtype=src_dt,
                                allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
                            )
                        )
                else:
                    c_nm = _resolve_input_contract_name(inp)
                    if c_nm is not None and c_nm not in seen_contracts:
                        seen_contracts.add(c_nm)
                        accs.append(TensorAccessSpec(c_nm, "read", p_ax))
            if out_t.name in final_names and out_t.root_name in all_contracts:
                accs.append(TensorAccessSpec(out_t.root_name, "write", out_ax))
            eager_stages.append(
                StageNode(
                    stage_id=st_id,
                    name=f"{op.attrs.get('sub_op', op.op_type)}_{op.op_id}",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=out_ax,
                    op_counts=StageOpCounts(op_c, logical_flops_per_iter=per_iter_flops),
                    native_pointwise_loop=op.attrs.get("native_pointwise_loop", False),
                    accesses=accs,
                    reduction_axes=(),
                )
            )
            producer_stage_of[out_t.name] = (st_id, out_ax, out_t.dtype)

        stage = eager_stages[-1]
        stage.primitive_ids = (op.op_id,)
        for produced in op.outputs:
            if produced.name not in producer_stage_of:
                continue
            result = producer_stage_of[produced.name]
            producer_stage_of[produced.storage_origin] = result
            physical = output_writes.get(id(produced))
            if physical is None or any(value is produced for value in final_outputs):
                continue  # Direct results already carry their primitive's native store semantics.
            # Specialized graph builders can already have attached the returned
            # alias. Keep their access multiplicity, but bind the backing buffer.
            views = [t for t in final_outputs if t.storage_origin == produced.storage_origin]
            aliases = {t.root_name for t in views}
            stores = [a for a in stage.accesses if a.access_mode == "write" and a.tensor_name in aliases]
            if len(stores) == len(views) == 1 and covers_all_storage(views[0], produced):
                # This primitive already declares its complete physical store through the public alias.
                output_writes[id(produced)] = stores[0].tensor_name
                continue
            if stores:
                stores[0].tensor_name = physical
                extra_stores = {id(a) for a in stores[1:]}
                stage.accesses = [a for a in stage.accesses if id(a) not in extra_stores]
            elif not any(a.access_mode == "write" and a.tensor_name == physical for a in stage.accesses):
                stage.accesses.append(TensorAccessSpec(physical, "write", result[1]))

    eager_edges.extend(indexed_write_dependencies(ctx.ops))
    # A transpose, slice or expand between the producer and consumer may
    # change both the physical stride and the alignment of the very same edge.
    producer_ops = {f"st_{op.op_id}_{op.op_type}": op for op in ctx.ops}
    outputs_by_stage = {name: op.outputs[0] for name, op in producer_ops.items()}
    remapped_elements = set(segment_views)
    for edge in eager_edges:
        prefix = f"e_{edge.src_stage_id}_to_{edge.dst_stage_id}_"
        value_name = edge.edge_id.removeprefix(prefix)
        view = segment_views.get(edge.edge_id)
        if view is None:
            view = next((t for t in producer_ops[edge.dst_stage_id].inputs if t.name == value_name), None)
        if view is not None:
            edge.consumer_layout = (view.shape, view.strides, view.alignment_bytes)
        producer_op = producer_ops[edge.src_stage_id]
        produced = next((t for t in producer_op.outputs if view is not None and t.storage_origin == view.storage_origin),
                        outputs_by_stage[edge.src_stage_id])
        if view is not None and produced.offset_bytes != view.offset_bytes:
            remapped_elements.add(edge.edge_id)
        physical = output_writes.get(id(produced))
        if physical is not None and (len(producer_op.outputs) == 1 or view is not None):
            materialized_edge_stores[edge.edge_id] = physical
        edge.producer_layout = (produced.shape, produced.strides, produced.alignment_bytes)

    all_axes = list(axis_pool.values())
    mma_axis_names = {
        ax_nm
        for st in eager_stages
        if st.kind == StageKind.MMA_LOOP
        for ax_nm in st.active_axes
    }

    def _bounded_axes(src_axes: Sequence[AxisSpec], max_prod: int) -> List[AxisSpec]:
        orig_cands_map = {ax.name: ax.tile_candidates for ax in src_axes}
        cloned_map = {
            ax.name: AxisSpec(ax.name, ax.extent, ax.role, ax.tile_candidates, ax.grid_parallel)
            for ax in src_axes
        }
        ordered = sorted(
            cloned_map.values(),
            key=lambda a: (0 if a.name in mma_axis_names else 1, -a.extent),
        )
        cur_prod = 1
        for ax in ordered:
            if len(ax.tile_candidates) <= 1:
                continue
            cands = ax.tile_candidates
            if cur_prod * len(cands) <= max_prod:
                cur_prod *= len(cands)
            elif cur_prod * 2 <= max_prod and len(cands) >= 2:
                mid = cands[len(cands) // 2]
                pair = tuple(sorted({cands[0], mid}))
                ax.tile_candidates = pair
                cur_prod *= len(pair)
            else:
                rep_tile = min(ax.extent, 64 if ax.name in mma_axis_names else 256)
                ax.tile_candidates = (max(1, rep_tile),)

        for ax in cloned_map.values():
            if ax.role == AxisRole.REDUCTION and ax.name in mma_axis_names:
                orig = orig_cands_map[ax.name]
                if orig and orig[-1] not in ax.tile_candidates:
                    ax.tile_candidates = tuple(sorted(set(ax.tile_candidates) | {orig[-1]}))

        # In a row-wise SIMT loop a CTA can own one row while its lanes
        # traverse the inner axis. The vector tile minimum applies to the
        # inner work, not to the number of independent rows in that CTA.
        axes = eager_stages[0].active_axes
        shares_rows = not mma_axis_names and len(axes) >= 2 and all(
            stage.kind in {StageKind.REDUCTION_LOOP, StageKind.SIMT_LOOP}
            and stage.active_axes[:-1] == axes[:-1] and stage.active_axes
            and cloned_map[stage.active_axes[-1]].extent == cloned_map[axes[-1]].extent
            for stage in eager_stages
        )
        if shares_rows:
            row = cloned_map[axes[-2]]
            if row.role == AxisRole.PARALLEL and 1 not in row.tile_candidates:
                row.tile_candidates = (1,) + row.tile_candidates
        if (
            axes
            and axes[0] not in mma_axis_names
            and any(stage.kind == StageKind.REDUCTION_LOOP for stage in eager_stages)
            and all(stage.kind in {StageKind.REDUCTION_LOOP, StageKind.SIMT_LOOP, StageKind.DMA_COPY} for stage in eager_stages)
        ):
            outer = cloned_map[axes[0]]
            if outer.role == AxisRole.PARALLEL and outer.extent > 1 and 1 not in outer.tile_candidates:
                outer.tile_candidates = (1,) + outer.tile_candidates
        return [cloned_map[a.name] for a in src_axes]

    ax_extent_map = {ax.name: ax.extent for ax in all_axes}

    def _bounded_edges(src_edges: List[TensorEdge], max_prod: int = 32) -> List[TensorEdge]:
        def _edge_vol(ed: TensorEdge) -> int:
            return math.prod((ax_extent_map.get(an, 1) for an in ed.indexed_axes), start=1)

        ranked = sorted(range(len(src_edges)), key=lambda i: -_edge_vol(src_edges[i]))
        cur_prod = 1
        for idx in ranked:
            ed = src_edges[idx]
            r_cands = ed.allowed_residences
            if len(r_cands) <= 1:
                continue
            if cur_prod * len(r_cands) <= max_prod:
                cur_prod *= len(r_cands)
            elif cur_prod * 2 <= max_prod:
                pair = (r_cands[0], ResidencePolicy.MATERIALIZE_GLOBAL) if r_cands[0] != ResidencePolicy.MATERIALIZE_GLOBAL else (r_cands[0],)
                ed.allowed_residences = pair
                cur_prod *= len(pair)
            else:
                ed.allowed_residences = (ResidencePolicy.MATERIALIZE_GLOBAL,)
        return src_edges

    red_policies: Tuple[ReductionPolicy, ...] = (ReductionPolicy.WAVE_SHUFFLE,)
    split_k_cands: Tuple[int, ...] = (1,)
    if has_atomic:
        if dynamic_stats.atomic_unique_buckets <= 2048:
            red_policies = (
                ReductionPolicy.GLOBAL_ATOMIC_DIRECT,
                ReductionPolicy.WAVE_LEADER_ATOMIC,
                ReductionPolicy.SMEM_PRIVATE_ATOMIC,
            )
        else:
            red_policies = (
                ReductionPolicy.GLOBAL_ATOMIC_DIRECT,
                ReductionPolicy.WAVE_LEADER_ATOMIC,
            )
    elif (
        not has_comm
        and len(ctx.ops) == 1
        and ctx.ops[0].op_type == "reduction"
        and ctx.ops[0].attrs.get("red_kind") in {"sum", "mean", "amax", "amin", "argmax", "argmin"}
    ):
        red_st = eager_stages[0]
        red_vol = math.prod((ax_extent_map.get(an, 1) for an in red_st.reduction_axes), start=1)
        par_vol = math.prod(
            (ax_extent_map.get(an, 1) for an in red_st.active_axes if an not in red_st.reduction_axes),
            start=1,
        )
        if par_vol < 64 and red_vol >= 2048:
            red_policies = (ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC)
            split_k_cands = tuple(
                sorted(
                    {1}
                    | {
                        sk
                        for sk in (4, 8, 16, 32, 64, 128, 256)
                        if par_vol * sk <= 1024 and (red_vol // sk) >= 256
                    }
                )
            )

    eager_dag = AlgorithmicDAG(
        dag_id="unfused_eager",
        name="PyTorch 逐算子全局落盘参考图",
        description="严格保留参考函数中全部中间张量边界的框架未融合基线",
        axes=_bounded_axes(all_axes, max_prod=24),
        stages=eager_stages,
        edges=eager_edges,
        block_threads_candidates=(128, 256, 512),
        movement_candidates=(MovementEngine.LSU_SCALAR_VEC, MovementEngine.LDG_STS, MovementEngine.BSM_DIRECT)
        if has_mma
        else (MovementEngine.LSU_SCALAR_VEC,),
        pipeline_stages_candidates=(1, 2, 4) if has_mma else (1,),
        wait_policy_candidates=(WaitPolicy.IMMEDIATE, WaitPolicy.DEFERRED) if has_mma else (WaitPolicy.IMMEDIATE,),
        swizzle_candidates=(SwizzleMode.NONE, SwizzleMode.GLOBAL_SRC_XOR) if has_mma else (SwizzleMode.NONE,),
        group_m_candidates=(1, 4, 8) if has_mma else (1,),
        comm_order_candidates=(CommOrderPolicy.SERIAL, CommOrderPolicy.COMPUTE_FIRST, CommOrderPolicy.COMM_FIRST)
        if has_comm
        else (CommOrderPolicy.SERIAL,),
        reduction_candidates=red_policies,
        split_k_candidates=split_k_cands,
        is_framework_baseline=True,
    )
    dags: List[AlgorithmicDAG] = [eager_dag]
    if len(ctx.ops) == 1 and ctx.ops[0].op_type == "topk":
        op = ctx.ops[0]
        eager_dag.dag_id = "topk_pairwise_rank" if op.attrs["k"] > 1 else "topk_pair_reduce"
        eager_dag.name = eager_stages[0].name
        bitonic = materialized_bitonic(op, eager_dag, _resolve_input_contract_name(op.inputs[0]),
                                     [v.root_name for t in op.outputs for v in returned_topk[id(t)]])
        if bitonic is not None:
            dags.extend((bitonic, shared_bitonic(bitonic, op.attrs["dim"])))
    if len(ctx.ops) == 1 and ctx.ops[0].op_type == "sdpa":
        args = ctx.ops[0].attrs
        eager_dag.dag_id = "sdpa_online"
        eager_dag.name = "SDPA with tiled online softmax"
        dags.append(_materialized_sdpa(ctx.ops[0], eager_dag))
        if args["accumulator_dtype"] == "fp32":
            outer = eager_stages[0].active_axes[:-3]
            if outer:
                # Adjacent query heads share one K and V operand within each
                # group. Leading batch coordinates own independent CTAs.
                group = sdpa_head_group(eager_stages[0])
                divisors = tuple(t for t in range(1, group + 1) if group % t == 0)
                tiles = {**dict.fromkeys(outer[:-1], (1,)), outer[-1]: divisors}
                eager_dag.axes = [replace(a, tile_candidates=tiles[a.name]) if a.name in tiles else a
                                  for a in eager_dag.axes]
            length = args["kv_length"]
            if args["mask_kind"] == "causal_upper_left":
                length = min(length, args["query_length"])
            if length > 1:
                eager_dag.reduction_candidates = (ReductionPolicy.WAVE_SHUFFLE, ReductionPolicy.SPLIT_K_DETERMINISTIC)
                eager_dag.split_k_candidates = tuple(1 << bit for bit in range(length.bit_length()))

    # 2. 构建融合候选图 (fused_kernel_dag)：合并连续同迭代域 SIMT_LOOP，并开放片上驻留边
    if len(eager_stages) > 1:
        fused_stages: List[StageNode] = []
        stage_remap: Dict[str, str] = {}
        internal_edges_between = {(e.src_stage_id, e.dst_stage_id): e for e in eager_edges}
        src_fanout = Counter(e.src_stage_id for e in eager_edges)
        identity_edges = _pointwise_identity_edges(ctx.ops)

        # Same-index branches can meet in the output lane of a pointwise kernel
        # or in the owning lane of a single accumulator fragment. Identity edges
        # also require that a matrix producer has no intermediate inputs here.
        primitive_for = {s.stage_id: s.primitive_ids[0] for s in eager_stages if len(s.primitive_ids) == 1}
        matrices = [s for s in eager_stages if s.kind == StageKind.MMA_LOOP]
        pointwise = [s for s, op in zip(eager_stages, ctx.ops) if op.op_type == "pointwise"]
        lane_local_expression = (
            len(final_outputs) == 1 and len(matrices) <= 1
            and len(pointwise) + len(matrices) == len(eager_stages)
            and all(s.active_axes == eager_stages[-1].active_axes for s in pointwise)
            and all(s.stage_id in src_fanout for s in eager_stages[:-1])
            and all(a.access_mode == "read" for s in eager_stages[:-1] for a in s.accesses)
            and all((primitive_for.get(e.src_stage_id), primitive_for.get(e.dst_stage_id)) in identity_edges
                    for e in eager_edges)
        )
        # A root-input cast written before the matmul in Python may be evaluated
        # by its accumulator consumer, alongside the other epilogue operations.
        fusion_order = [*matrices, *pointwise] if lane_local_expression else eager_stages
        rounded_producers = set()
        for index, st in enumerate(fusion_order):
            # The consumer edge still names the last original producer even
            # after that producer has been merged into a longer pointwise chain.
            predecessor = fusion_order[index - 1].stage_id if index else None
            if (
                fused_stages
                and st.kind == StageKind.SIMT_LOOP
                and fused_stages[-1].kind == StageKind.SIMT_LOOP
                and st.active_axes == fused_stages[-1].active_axes
                and (lane_local_expression or (
                    (predecessor, st.stage_id) in internal_edges_between
                    and (fusion_order[index - 1].primitive_ids[0], st.primitive_ids[0]) in identity_edges
                    and src_fanout[predecessor] == 1))
                and not any(a.access_mode == "write" for a in fused_stages[-1].accesses)
            ):
                prev = fused_stages[-1]
                merged_ops = dict(prev.op_counts.per_iter_ops)
                # One rounded value can serve several consumers in the same lane.
                narrow = {e.src_stage_id for e in eager_edges if e.dst_stage_id == st.stage_id
                          and stage_remap.get(e.src_stage_id) == prev.stage_id
                          and e.elem_dtype in {DType.FP16, DType.BF16}} - rounded_producers
                if narrow:
                    merged_ops["cvt"] = merged_ops.get("cvt", 0.0) + 2.0 * len(narrow)
                    rounded_producers.update(narrow)
                for u_k, u_v in st.op_counts.per_iter_ops.items():
                    merged_ops[u_k] = merged_ops.get(u_k, 0.0) + u_v
                existing_reads = {(a.tensor_name, a.access_mode) for a in prev.accesses}
                merged_accs = list(prev.accesses)
                for a in st.accesses:
                    if (a.tensor_name, a.access_mode) not in existing_reads or a.access_mode == "write":
                        merged_accs.append(a)
                prev.op_counts = StageOpCounts(
                    merged_ops, logical_flops_per_iter=(prev.op_counts.logical_flops_per_iter
                                                        + st.op_counts.logical_flops_per_iter),
                )
                prev.accesses = merged_accs
                prev.name = f"{prev.name}+{st.name}"
                prev.primitive_ids += st.primitive_ids
                prev.native_pointwise_loop = False
                stage_remap[st.stage_id] = prev.stage_id
            else:
                cloned = replace(
                    st,
                    op_counts=replace(st.op_counts, per_iter_ops=dict(st.op_counts.per_iter_ops)),
                    accesses=list(st.accesses),
                    overlapped_with_stage_id=stage_remap.get(st.overlapped_with_stage_id or "", st.overlapped_with_stage_id),
                )
                fused_stages.append(cloned)
                stage_remap[st.stage_id] = cloned.stage_id

        fused_st_map = {s.stage_id: s for s in fused_stages}
        # An accumulator fragment is distributed across the threads of its MMA CTA.
        # Map the consumer's logical output axes to those owners, including singleton
        # batch dimensions. Side operands keep their normal broadcasting projections.
        owner_axes = {}
        original_ids = {st.stage_id: st.primitive_ids[0] for st in eager_stages}
        for producer, consumer in zip(fused_stages, fused_stages[1:]):
            if producer.kind != StageKind.MMA_LOOP or consumer.kind != StageKind.SIMT_LOOP:
                continue
            incoming = [e for e in eager_edges if stage_remap[e.dst_stage_id] == consumer.stage_id
                        and stage_remap[e.src_stage_id] != consumer.stage_id]
            if not incoming or any(stage_remap[e.src_stage_id] != producer.stage_id for e in incoming):
                continue
            destinations = {stage_remap[e.dst_stage_id] for e in eager_edges if e.src_stage_id == producer.stage_id}
            if destinations != {consumer.stage_id}:
                continue
            if not all((original_ids[e.src_stage_id], original_ids[e.dst_stage_id]) in identity_edges for e in incoming):
                continue
            matrix_axes = tuple(a for a in producer.active_axes if a not in producer.reduction_axes)
            rename = dict(zip(consumer.active_axes, matrix_axes))
            consumer.active_axes = matrix_axes
            consumer.accesses = [replace(a, indexed_axes=tuple(rename[axis] for axis in a.indexed_axes))
                                 for a in consumer.accesses]
            owner_axes[consumer.stage_id] = rename
            for e in incoming:
                e.accumulator_epilogue = True
        fused_edges: List[TensorEdge] = []
        seen_edge_keys = set()
        stage_pair_counts = Counter()
        for e in eager_edges:
            ns = stage_remap[e.src_stage_id]
            nd = stage_remap[e.dst_stage_id]
            if ns == nd:
                continue
            prefix = f"e_{e.src_stage_id}_to_{e.dst_stage_id}_"
            value_name = e.edge_id.removeprefix(prefix)
            multi_output = len(ctx.ops[original_ids[e.src_stage_id]].outputs) > 1
            ek = (ns, nd, e.indexed_axes, value_name if multi_output or e.edge_id in segment_views else None)
            if ek in seen_edge_keys:
                continue
            seen_edge_keys.add(ek)
            edge_name = f"fe_{ns}_to_{nd}"
            if stage_pair_counts[(ns, nd)]:
                edge_name += f"_{stage_pair_counts[(ns, nd)]}"
            stage_pair_counts[(ns, nd)] += 1
            src_st = fused_st_map[ns]
            dst_st = fused_st_map[nd]
            accumulator_epilogue = nd in owner_axes and src_st.kind == StageKind.MMA_LOOP
            if e.elements_per_point == 0 or StageKind.PREFIX_SCAN in (src_st.kind, dst_st.kind):
                allowed = (ResidencePolicy.MATERIALIZE_GLOBAL,)
            elif ctx.ops[original_ids[e.dst_stage_id]].op_type == "topk" and any(
                all_contracts[a.tensor_name].role == "workspace" for a in dst_st.accesses
            ):
                # The extra candidate-key read in this lowering addresses the producer's global buffer.
                allowed = (ResidencePolicy.MATERIALIZE_GLOBAL,)
            elif accumulator_epilogue:
                allowed = (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.SMEM_TILE,
                           ResidencePolicy.MATERIALIZE_GLOBAL)
            elif (src_st.kind == StageKind.SIMT_LOOP and dst_st.kind == StageKind.REDUCTION_LOOP
                  and len(src_st.active_axes) == 1 and e.indexed_axes == dst_st.reduction_axes
                  and e.producer_layout is not None and e.producer_layout == e.consumer_layout
                  and e.producer_layout[1] == (1,) and src_fanout[e.src_stage_id] == 1
                  and all(a.access_mode == "read" for a in src_st.accesses)):
                # Each row CTA can load the column operand and cast it in its consuming lane.
                allowed = (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.SMEM_TILE,
                           ResidencePolicy.MATERIALIZE_GLOBAL)
            elif {src_st.kind, dst_st.kind} & {StageKind.COLLECTIVE_COMM, StageKind.PREFIX_SCAN, StageKind.DMA_COPY, StageKind.P2P_RDMA}:
                allowed = (ResidencePolicy.MATERIALIZE_GLOBAL,)
            elif src_st.kind == StageKind.GATHER_SCATTER and dst_st.op_counts.tile_rescaling_axis is not None:
                allowed = (ResidencePolicy.MATERIALIZE_GLOBAL,)
            elif set(src_st.active_axes) & set(dst_st.active_axes):
                if e.elem_dtype == DType.FP32 and has_mma:
                    allowed = (
                        ResidencePolicy.REGISTER_RETAIN,
                        ResidencePolicy.SMEM_TILE,
                        ResidencePolicy.SMEM_COMPRESSED,
                        ResidencePolicy.REREAD_SOURCE,
                        ResidencePolicy.MATERIALIZE_GLOBAL,
                    )
                else:
                    allowed = (
                        ResidencePolicy.REGISTER_RETAIN,
                        ResidencePolicy.SMEM_TILE,
                        ResidencePolicy.REREAD_SOURCE,
                        ResidencePolicy.MATERIALIZE_GLOBAL,
                    )
            else:
                allowed = (ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL)
            if src_st.kind == StageKind.MMA_LOOP and dst_st.kind == StageKind.SIMT_LOOP and not accumulator_epilogue:
                # Shared storage can exchange values between lanes. A shared batch
                # axis alone does not put a transposed accumulator in the same lane.
                allowed = tuple(policy for policy in allowed if policy != ResidencePolicy.REGISTER_RETAIN)
            if e.edge_id in remapped_elements:
                # The generic lane mapping does not move registers between a
                # shifted source slice and the destination segment in a cat.
                allowed = tuple(policy for policy in allowed if policy != ResidencePolicy.REGISTER_RETAIN
                                and not (policy == ResidencePolicy.REREAD_SOURCE and src_st.reduction_axes))
            if e.edge_id in materialized_edge_stores:
                materialized_edge_stores[edge_name] = materialized_edge_stores[e.edge_id]
            fused_edges.append(
                TensorEdge(
                    edge_id=edge_name,
                    src_stage_id=ns,
                    dst_stage_id=nd,
                    indexed_axes=tuple(owner_axes.get(nd, {}).get(a, a) for a in e.indexed_axes),
                    elem_dtype=e.elem_dtype,
                    elements_per_point=e.elements_per_point,
                    allowed_residences=allowed,
                    accumulator_epilogue=accumulator_epilogue,
                    consumer_layout=e.consumer_layout,
                    producer_layout=e.producer_layout,
                )
            )

        dags.append(
            AlgorithmicDAG(
                dag_id="fused_kernel",
                name="算子融合与片上驻留候选图",
                description="消除逐元素中间张量往返并开放寄存器/片上共享内存驻留策略搜索",
                axes=_bounded_axes([a for a in all_axes if any(a.name in s.active_axes for s in fused_stages)
                                    or any(a.name in e.indexed_axes for e in fused_edges)], max_prod=36),
                stages=fused_stages,
                edges=fused_edges,
                block_threads_candidates=(128, 256, 512),
                movement_candidates=(MovementEngine.LSU_SCALAR_VEC, MovementEngine.LDG_STS, MovementEngine.BSM_DIRECT)
                if has_mma
                else (MovementEngine.LSU_SCALAR_VEC,),
                pipeline_stages_candidates=(1, 2, 4) if has_mma else (1,),
                wave_role_candidates=(WaveRoleMode.SAME_WAVE, WaveRoleMode.PINGPONG_WAVE_GROUP)
                if has_mma
                else (WaveRoleMode.SAME_WAVE,),
                wait_policy_candidates=(WaitPolicy.IMMEDIATE, WaitPolicy.DEFERRED) if has_mma else (WaitPolicy.IMMEDIATE,),
                swizzle_candidates=(SwizzleMode.NONE, SwizzleMode.GLOBAL_SRC_XOR) if has_mma else (SwizzleMode.NONE,),
                group_m_candidates=(1, 4, 8) if has_mma else (1,),
                comm_order_candidates=(CommOrderPolicy.SERIAL, CommOrderPolicy.COMPUTE_FIRST, CommOrderPolicy.COMM_FIRST)
                if has_comm
                else (CommOrderPolicy.SERIAL,),
                reduction_candidates=red_policies,
                is_framework_baseline=False,
            )
        )

    # 3. 若检测到注意力子图 (QK^T -> [Scale/Mask] -> Softmax -> PV)，自动增发 explicit_attn 与 flash_online_attn 双图竞标
    attn_match = _detect_attention_subgraph(ctx.ops)
    if attn_match is not None:
        qk_idx, sm_idx, pv_idx, mid_indices = attn_match
        q_t, kt_t = ctx.ops[qk_idx].inputs[0], ctx.ops[qk_idx].inputs[1]
        v_t = ctx.ops[pv_idx].inputs[1]
        out_attn = ctx.ops[pv_idx].outputs[0]
        b_vol = math.prod(q_t.shape[:-2], start=1)
        sq = max(1, q_t.shape[-2])
        skv = max(1, kt_t.shape[-1])
        d_head = max(1, q_t.shape[-1])

        prod_by_out = {op.outputs[0].name: op for op in ctx.ops if op.outputs}

        def _trace_primary_root_contract(t_cur: TracerTensor) -> Optional[str]:
            if t_cur.root_name in all_contracts:
                return t_cur.root_name
            stack = [t_cur]
            seen_t = set()
            roots_found: List[str] = []
            while stack:
                node_t = stack.pop()
                if node_t.name in seen_t:
                    continue
                seen_t.add(node_t.name)
                if node_t.root_name in all_contracts:
                    roots_found.append(node_t.root_name)
                    continue
                p_op = prod_by_out.get(node_t.name)
                if p_op is not None:
                    for ch_in in p_op.inputs:
                        stack.append(ch_in)
            if not roots_found:
                return None
            return max(roots_found, key=lambda rn: all_contracts[rn].num_elements)

        q_root_nm = _trace_primary_root_contract(q_t)
        k_root_nm = _trace_primary_root_contract(kt_t)
        v_root_nm = _trace_primary_root_contract(v_t)
        out_contract_nm = out_attn.root_name if out_attn.root_name in all_contracts else final_outputs[0].root_name

        fa_axes = [
            AxisSpec("BH", b_vol, AxisRole.BATCH, (1,)),
            AxisSpec("S_q", sq, AxisRole.PARALLEL, _tile_candidates_for_extent(sq, is_mma=True)),
            AxisSpec("D", d_head, AxisRole.PARALLEL, (d_head,)),
            AxisSpec("S_kv", skv, AxisRole.REDUCTION, tuple(sorted({min(skv, t) for t in (16, 32, 64, 128)}))),
        ]
        exp_axes = [
            AxisSpec("BH", b_vol, AxisRole.BATCH, (1,)),
            AxisSpec("S_q", sq, AxisRole.PARALLEL, _tile_candidates_for_extent(sq, is_mma=True)),
            AxisSpec("S_kv", skv, AxisRole.PARALLEL, _tile_candidates_for_extent(skv, is_mma=True)),
            AxisSpec("D", d_head, AxisRole.PARALLEL, (d_head,)),
        ]
        attn_op_set = {qk_idx, sm_idx, pv_idx, *mid_indices}
        # Online attention addresses a repeated head as head // repeats. An
        # explicit repeat feeding only this K or V operand needs no prologue.
        head_expansions = set()
        for tensor, transposed in ((kt_t, True), (v_t, False)):
            if tensor.producer_op_id is None or tensor.ndim < 3:
                continue
            producer = ctx.ops[tensor.producer_op_id]
            if producer.op_type != "repeat_interleave" or producer.attrs["dim"] != tensor.ndim - 3:
                continue
            expanded = producer.outputs[0]
            view = expanded.transpose(-2, -1) if transposed else expanded
            if (tensor.shape, tensor.strides, tensor.offset_bytes) == (view.shape, view.strides, view.offset_bytes):
                head_expansions.add(producer.op_id)
        pre_ops = [
            op
            for idx, op in enumerate(ctx.ops)
            if idx < qk_idx
            and idx not in attn_op_set
            and idx not in head_expansions
            and not (op.attrs.get("sub_op") == "contiguous" and len(op.inputs) == 1 and op.inputs[0].root_name == v_root_nm)
        ]
        post_ops = [op for idx, op in enumerate(ctx.ops) if idx > pv_idx and idx not in attn_op_set]

        # 3A. 显式物化 S_q × S_kv 注意力分数的 explicit_attn 对照图
        qk_exp_accs: List[TensorAccessSpec] = []
        if q_root_nm is not None:
            qk_exp_accs.append(TensorAccessSpec(q_root_nm, "read", ("BH", "S_q", "D"), can_stage_in_smem=True))
        if k_root_nm is not None and k_root_nm != q_root_nm:
            qk_exp_accs.append(TensorAccessSpec(k_root_nm, "read", ("BH", "S_kv", "D"), can_stage_in_smem=True))
        pv_exp_accs: List[TensorAccessSpec] = []
        if v_root_nm is not None:
            pv_exp_accs.append(TensorAccessSpec(v_root_nm, "read", ("BH", "S_kv", "D"), can_stage_in_smem=True))
        pv_exp_accs.append(TensorAccessSpec(out_contract_nm, "write", ("BH", "S_q", "D")))

        dags.append(
            AlgorithmicDAG(
                dag_id="explicit_attn",
                rewrite_note="从图中提取的注意力子图，需核对是否涵盖原函数的全部前后处理",
                name="显式物化注意力矩阵对照图",
                description="将 S_q × S_kv 注意力分数与概率张量显式物化至全局显存后分步执行 Softmax 与 PV 矩阵乘",
                axes=exp_axes,
                stages=[
                    StageNode(
                        stage_id="exp_qk",
                        name="显式 QK^T 矩阵乘",
                        kind=StageKind.MMA_LOOP,
                        active_axes=("BH", "S_q", "S_kv", "D"),
                        op_counts=StageOpCounts({"mma_auto": 2.0}),
                        accesses=qk_exp_accs,
                        reduction_axes=("D",),
                    ),
                    StageNode(
                        stage_id="exp_softmax",
                        name="显式全局 Softmax",
                        kind=StageKind.REDUCTION_LOOP,
                        active_axes=("BH", "S_q", "S_kv"),
                        op_counts=StageOpCounts({"sfu_exp2": 1.0, "valu_f32": 4.0}),
                        accesses=[],
                        reduction_axes=("S_kv",),
                    ),
                    StageNode(
                        stage_id="exp_pv",
                        name="显式 PV 矩阵乘",
                        kind=StageKind.MMA_LOOP,
                        active_axes=("BH", "S_q", "D", "S_kv"),
                        op_counts=StageOpCounts({"mma_auto": 2.0}),
                        accesses=pv_exp_accs,
                        reduction_axes=("S_kv",),
                    ),
                ],
                edges=[
                    TensorEdge(
                        edge_id="e_exp_qk_sm",
                        src_stage_id="exp_qk",
                        dst_stage_id="exp_softmax",
                        indexed_axes=("BH", "S_q", "S_kv"),
                        elem_dtype=q_t.dtype,
                        allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
                    ),
                    TensorEdge(
                        edge_id="e_exp_sm_pv",
                        src_stage_id="exp_softmax",
                        dst_stage_id="exp_pv",
                        indexed_axes=("BH", "S_q", "S_kv"),
                        elem_dtype=out_attn.dtype,
                        allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
                    ),
                ],
                block_threads_candidates=(128, 256),
                movement_candidates=(MovementEngine.LDG_STS, MovementEngine.BSM_DIRECT),
                pipeline_stages_candidates=(1, 2),
                wait_policy_candidates=(WaitPolicy.IMMEDIATE, WaitPolicy.DEFERRED),
                swizzle_candidates=(SwizzleMode.NONE, SwizzleMode.GLOBAL_SRC_XOR),
                is_framework_baseline=False,
            )
        )

        # 3B. 片上在线重缩放 FlashAttention 图 (flash_online_attn)
        fa_stages: List[StageNode] = []
        fa_edges: List[TensorEdge] = []

        if pre_ops:
            pre_counts: Dict[str, float] = {}
            pre_reads: List[TensorAccessSpec] = []
            seen_pre = set()
            for p_op in pre_ops:
                for u_k, u_v in p_op.attrs.get("op_counts", {"valu_f32": 2.0}).items():
                    pre_counts[u_k] = pre_counts.get(u_k, 0.0) + float(u_v)
                for inp in p_op.inputs:
                    if (
                        inp.root_name in all_contracts
                        and inp.root_name not in seen_pre
                        and inp.root_name != v_root_nm
                    ):
                        seen_pre.add(inp.root_name)
                        idx_ax = ("BH", "S_q", "D") if inp.numel() >= sq * d_head else ("D",)
                        pre_reads.append(TensorAccessSpec(inp.root_name, "read", idx_ax))
            fa_stages.append(
                StageNode(
                    stage_id="fa_prologue",
                    name="前置归一化与位置旋转编码",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=("BH", "S_q", "D"),
                    op_counts=StageOpCounts(pre_counts or {"valu_f32": 4.0}),
                    accesses=pre_reads,
                    reduction_axes=(),
                )
            )
            fa_edges.append(
                TensorEdge(
                    edge_id="e_prologue_to_flash",
                    src_stage_id="fa_prologue",
                    dst_stage_id="flash_core",
                    indexed_axes=("BH", "S_q", "D"),
                    elem_dtype=q_t.dtype,
                    allowed_residences=(ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL),
                )
            )

        fa_accs: List[TensorAccessSpec] = []
        if not pre_ops and q_root_nm is not None:
            fa_accs.append(TensorAccessSpec(q_root_nm, "read", ("BH", "S_q", "D"), can_stage_in_smem=True))
        for kv_root in (k_root_nm, v_root_nm):
            if kv_root is not None and all(a.tensor_name != kv_root for a in fa_accs):
                kv_tc = all_contracts[kv_root]
                kv_heads_vol = max(1, kv_tc.num_elements // max(1, skv * d_head))
                gqa_share = min(1.0, kv_heads_vol / float(max(1, b_vol)))
                kv_bpp = (kv_tc.dtype.bytes_exact * gqa_share) if gqa_share < 0.999 else None
                fa_accs.append(
                    TensorAccessSpec(kv_root, "read", ("BH", "S_kv", "D"), bytes_per_point=kv_bpp, can_stage_in_smem=True)
                )
        if not post_ops:
            fa_accs.append(TensorAccessSpec(out_contract_nm, "write", ("BH", "S_q", "D")))

        fa_stages.append(
            StageNode(
                stage_id="flash_core",
                name="在线重缩放 FlashAttention 主循环",
                kind=StageKind.MMA_LOOP,
                active_axes=("BH", "S_q", "D", "S_kv"),
                op_counts=StageOpCounts(
                    per_iter_ops={
                        "mma_auto": 4.0,
                        "sfu_exp2": 1.0 / float(d_head),
                        "valu_f32": 3.0 / float(d_head),
                    },
                    tile_rescaling_unit="valu_f32",
                    tile_rescaling_axis="S_kv",
                    tile_rescaling_ops_per_step=1.0,
                ),
                accesses=fa_accs,
                reduction_axes=("S_kv",),
            )
        )

        if post_ops:
            post_counts: Dict[str, float] = {}
            for p_op in post_ops:
                for u_k, u_v in p_op.attrs.get("op_counts", {"valu_f32": 1.0}).items():
                    post_counts[u_k] = post_counts.get(u_k, 0.0) + float(u_v)
            out_contract_nm = final_outputs[0].root_name
            fa_stages.append(
                StageNode(
                    stage_id="fa_epilogue",
                    name="注意力输出后处理写回",
                    kind=StageKind.SIMT_LOOP,
                    active_axes=("BH", "S_q", "D"),
                    op_counts=StageOpCounts(post_counts or {"valu_f32": 1.0}),
                    accesses=[TensorAccessSpec(out_contract_nm, "write", ("BH", "S_q", "D"))],
                    reduction_axes=(),
                )
            )
            fa_edges.append(
                TensorEdge(
                    edge_id="e_flash_to_epilogue",
                    src_stage_id="flash_core",
                    dst_stage_id="fa_epilogue",
                    indexed_axes=("BH", "S_q", "D"),
                    elem_dtype=out_attn.dtype,
                    allowed_residences=(ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL),
                )
            )

        dags.append(
            AlgorithmicDAG(
                dag_id="flash_online_attn",
                rewrite_note="在线重缩放改变了归约顺序，需核对原语中间舍入及子图外的前后处理",
                name="在线重缩放 FlashAttention 融合图",
                description="省去 S_q × S_kv 注意力矩阵全局落盘，按块流式加载 KV 并在片上执行在线最大值与分母重缩放",
                axes=fa_axes,
                stages=fa_stages,
                edges=fa_edges,
                block_threads_candidates=(128, 256),
                movement_candidates=(MovementEngine.LDG_STS, MovementEngine.BSM_DIRECT),
                pipeline_stages_candidates=(1, 2),
                wave_role_candidates=(WaveRoleMode.SAME_WAVE, WaveRoleMode.PINGPONG_WAVE_GROUP),
                wait_policy_candidates=(WaitPolicy.DEFERRED,),
                swizzle_candidates=(SwizzleMode.GLOBAL_SRC_XOR,),
                is_framework_baseline=False,
            )
        )

    fused = next((candidate for candidate in dags if candidate.dag_id == "fused_kernel"), None)
    if fused is not None:
        store = final_destination_store(fused, ctx.ops, final_outputs, ctx.root_tensors, ctx.input_storage_ids)
        if store is not None:
            dags.append(store)
    return dags
