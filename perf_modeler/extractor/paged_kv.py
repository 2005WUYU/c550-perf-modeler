"""Lower logical page reads and in-place indexed writes using their tensor expressions."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import ceil, prod

from ..schemas.kernel_schema import TensorAccessSpec, TensorEdge
from ..schemas.types import DType, MovementEngine, ResidencePolicy, StageKind, SwizzleMode, WaitPolicy, WaveRoleMode


def indexed_write_dependencies(ops):
    """Order readers and writers of each mutated backing store without charging a copy."""
    roots = {op.inputs[0].root_name for op in ops if op.op_type == "index_copy"}
    last_writer = {}
    readers = defaultdict(set)
    edges = []
    for op in ops:
        sid = f"st_{op.op_id}_{op.op_type}"
        writes = op.inputs[0].root_name if op.op_type == "index_copy" else None
        touched = {v.root_name for v in op.inputs} & roots
        for name in sorted(touched):
            before = set()
            if name in last_writer:
                before.add(last_writer[name])
            if name == writes:
                before.update(readers.pop(name, ()))
                last_writer[name] = sid
            else:
                readers[name].add(sid)
            for predecessor in sorted(before):
                edges.append(
                    TensorEdge(
                        f"order_{predecessor}_to_{sid}_{name}",
                        predecessor,
                        sid,
                        (),
                        DType.INT32,
                        elements_per_point=0,
                        allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
                    )
                )
    return edges


def paged_attention_candidate(ops, outputs, contracts, eager):
    """Recognize page-pool lookup + length mask + SDPA, including each physical view."""
    if len(outputs) != 1 or not ops:
        return None, None
    tail = ops[-1]
    destination = None
    if tail.attrs.get("sub_op") == "copy_":
        written, = tail.outputs
        result = outputs[0]
        if (written.storage_origin != result.storage_origin or written.dtype != result.dtype
                or written.shape != result.shape or written.offset_bytes != result.offset_bytes
                or any(n > 1 and a != b for n, a, b in zip(result.shape, written.strides, result.strides))):
            return None, None
        source = tail.inputs[0]
        if (
            source.producer_op_id is None
            or source.shape != outputs[0].shape
            or source.dtype != outputs[0].dtype
        ):
            return None, None
        sdpa = ops[source.producer_op_id]
        if (
            sdpa.op_type != "sdpa"
            or sdpa.outputs[0].shape != (*source.shape[:-1], 1, source.shape[-1])
            or not source.is_contiguous()
        ):
            return None, None
        destination = outputs[0]
    else:
        sdpa = tail
        if sdpa.op_type != "sdpa" or sdpa.outputs[0] is not outputs[0]:
            return None, None
    if sdpa.attrs["mask_kind"] == "none":
        return _packed_page_sdpa(ops, sdpa, destination, eager)
    return _paged_sdpa(ops, sdpa, destination, contracts, eager)


def _packed_page_sdpa(ops, sdpa, destination, eager):
    """Fold one physical page selection supplying strided K/V views of one packed sequence."""
    if len(sdpa.inputs) != 3 or destination is None:
        return None, None
    q, k, v = sdpa.inputs
    if q.ndim != 4 or q.shape[0] != 1 or q.producer_op_id is not None or k.producer_op_id is None:
        return None, None
    read = ops[k.producer_op_id]
    if (v.producer_op_id != read.op_id or read.op_type != "gather"
            or read.attrs.get("gather_kind") != "index_select" or read.attrs.get("dim") != 0):
        return None, None
    pool, ids = read.inputs
    if pool.ndim != 4 or pool.producer_op_id is not None or ids.ndim != 1 or not pool.is_contiguous():
        return None, None
    _, page, kv_heads, packed_width = pool.shape
    _, heads, rows, key_width = q.shape
    length, value_width = k.shape[-2], v.shape[-1]
    element = q.dtype.bytes_exact
    if (not length or k.shape != (1, kv_heads, length, key_width) or v.shape != (1, kv_heads, length, value_width)
            or packed_width != key_width + value_width or ids.shape[0] * page < length
            or k.offset_bytes != 0 or v.offset_bytes != key_width * element or heads % kv_heads):
        return None, None
    for tensor in (k, v):
        if any(n > 1 and a != b for n, a, b in zip(tensor.shape[1:], tensor.strides[1:],
                                                     (packed_width, kv_heads * packed_width, 1))):
            return None, None
    represented = {read.op_id, sdpa.op_id, ops[-1].op_id}
    if ids.producer_op_id is not None:
        cast = ops[ids.producer_op_id]
        if cast.attrs.get("sub_op") != "cast" or ids.dtype != DType.INT64:
            return None, None
        ids, = cast.inputs
        represented.add(cast.op_id)
    if (ids.producer_op_id is not None or ids.dtype not in (DType.INT32, DType.INT64)
            or represented != {op.op_id for op in ops}
            or destination.storage_origin in (ids.storage_origin, pool.storage_origin, q.storage_origin)):
        return None, None
    stages = {s.primitive_ids[0]: s for s in eager.stages}
    attention = stages[sdpa.op_id]
    batch, head, query, value, seq = attention.active_axes
    pool_name = next(a.tensor_name for a in stages[read.op_id].accesses if a.is_indirect_gather)
    q_read, = attention.accesses
    group = ((head, heads // kv_heads),)
    table_entries = ceil(length / page)
    accesses = [
        replace(q_read, indexed_axes=(batch, head, query), elements_per_point=key_width),
        TensorAccessSpec(pool_name, "read", (head, seq), elements_per_point=key_width,
                         grouped_axes=group, is_indirect_gather=True),
        TensorAccessSpec(pool_name, "read", (head, seq, value), grouped_axes=group, is_indirect_gather=True),
        TensorAccessSpec(ids.root_name, "read", (seq,), elements_per_point=table_entries / length),
        TensorAccessSpec(destination.root_name, "write", (batch, head, query, value)),
    ]
    direct = replace(attention, stage_id="paged_online", name="Packed-pool online attention",
                     accesses=accesses, primitive_ids=tuple(sorted(represented)))
    # This implementation assigns a head and a query to a CTA and reads the
    # page table before its K/V loads. Other source DAGs retain their own mappings.
    axes = [replace(a, tile_candidates=(1,)) if a.name in (head, query) else a
            for a in eager.axes if a.name in direct.active_axes]
    dag = replace(eager, dag_id="packed_paged_online", name="Online attention from a packed K/V page pool",
                  axes=axes, stages=[direct], edges=[], is_framework_baseline=False,
                  pipeline_stages_candidates=(1,), group_m_candidates=(1,), split_k_candidates=(1,),
                  movement_candidates=(MovementEngine.LSU_SCALAR_VEC,), swizzle_candidates=(SwizzleMode.NONE,),
                  wave_role_candidates=(WaveRoleMode.SAME_WAVE,), wait_policy_candidates=(WaitPolicy.IMMEDIATE,))
    detail = dict(candidate=dag.dag_id, query_heads=heads, query_length=rows, key_width=key_width,
                  value_width=value_width, sequence_capacity=length, priced_seq_lens=[length],
                  priced_valid_tokens=length, priced_score_pairs=length * heads * rows,
                  length_source="sliced_tensor_extent", destination_input=destination.root_name,
                  logical_kv_bytes=length * kv_heads * packed_width * pool.dtype.bytes_exact,
                  page_tables={ids.root_name: {"page_tokens": page, "logical_page_entries": table_entries}},
                  score_scale=sdpa.attrs["scale"])
    if q.dtype == DType.BF16:
        # Softmax produces FP32 probabilities. This MMA lowering carries the
        # 24 significand bits as a leading BF16 term and two residual terms.
        detail["pv_probability_components"] = 3
    return detail, dag


def _matches_view(tensor, shape, strides):
    return (
        tensor.shape == shape
        and tensor.offset_bytes == 0
        and all(
            size <= 1 or actual == expected for size, actual, expected in zip(shape, tensor.strides, strides)
        )
    )


@dataclass
class _PageRead:
    lookup: object
    pool: object
    table: str
    page_size: int
    request_rows: object = None
    addressing_ops: tuple = ()


def _paged_operand(value, ops, contracts, batch, capacity, compare):
    if value.producer_op_id is None or value.ndim != 4:
        return None
    lookup = ops[value.producer_op_id]
    if (
        lookup.op_type != "gather"
        or lookup.attrs["gather_kind"] != "index_select"
        or lookup.attrs["dim"] != 0
    ):
        return None
    pool, indices = lookup.inputs
    if pool.producer_op_id is not None or indices.dtype not in {DType.INT32, DType.INT64}:
        return None
    heads, width = pool.shape[-2:]
    if not _matches_view(
        value, (batch, heads, capacity, width), (capacity * heads * width, width, heads * width, 1)
    ):
        return None
    if pool.ndim == 4 and indices.producer_op_id is None:
        page_size = pool.shape[1]
        table = contracts.get(indices.root_name)
        if (
            table is None
            or len(table.shape) != 2
            or table.shape[0] != batch
            or table.shape[1] * page_size != capacity
            or table.physical_strides != (table.shape[1], 1)
            or not _matches_view(indices, (prod(table.shape),), (1,))
        ):
            return None
        return _PageRead(lookup, pool, indices.root_name, page_size)
    if (
        pool.ndim != 3
        or indices.producer_op_id is None
        or not _matches_view(indices, (batch * capacity,), (1,))
    ):
        return None
    guard = ops[indices.producer_op_id]
    if guard.attrs.get("sub_op") != "where" or guard.attrs.get("false_scalar") != 0 or len(guard.inputs) != 2:
        return None
    live, rows = guard.inputs
    if (
        live.producer_op_id != compare.op_id
        or rows.producer_op_id is None
        or not _matches_view(live, (batch, capacity), (capacity, 1))
        or not _matches_view(rows, (batch, capacity), (capacity, 1))
    ):
        return None
    gather = ops[rows.producer_op_id]
    if (
        gather.op_type != "gather"
        or gather.attrs["gather_kind"] != "index_select"
        or gather.attrs["dim"] != 0
    ):
        return None
    table, request_ids = gather.inputs
    if (
        table.producer_op_id is not None
        or table.ndim != 2
        or table.shape[1] != capacity
        or table.dtype not in {DType.INT32, DType.INT64}
        or request_ids.producer_op_id is not None
        or request_ids.dtype not in {DType.INT32, DType.INT64}
        or request_ids.shape != (batch,)
    ):
        return None
    return _PageRead(lookup, pool, table.root_name, 1, request_ids, (gather.op_id, guard.op_id))


def _paged_sdpa(ops, sdpa, destination, contracts, eager):
    output = sdpa.outputs[0]
    if len(sdpa.inputs) != 4 or sdpa.attrs["mask_kind"] != "bool_true_keeps":
        return None, None
    query, key, value, mask = sdpa.inputs
    if (
        output.ndim != 4
        or query.producer_op_id is not None
        or mask.producer_op_id is None
        or mask.shape != (output.shape[0], 1, 1, key.shape[-2])
    ):
        return None, None
    batch, heads, queries, value_width = output.shape
    capacity = key.shape[-2]
    compare = ops[mask.producer_op_id]
    if compare.attrs.get("sub_op") != "lt" or len(compare.inputs) != 2:
        return None, None
    position, lengths = compare.inputs
    if (
        position.producer_op_id is None
        or lengths.producer_op_id is not None
        or lengths.dtype not in {DType.INT32, DType.INT64}
        or lengths.numel() != batch
        or lengths.shape[0] != batch
        or not lengths.is_contiguous()
        or position.numel() != capacity
        or position.shape[-1] != capacity
        or position.strides[-1] != 1
        or position.offset_bytes != 0
    ):
        return None, None
    arange = ops[position.producer_op_id]
    if (
        arange.attrs.get("sub_op") != "arange"
        or arange.attrs["start"] != 0
        or arange.attrs["step"] != 1
        or arange.outputs[0].numel() != capacity
    ):
        return None, None

    operands = [_paged_operand(t, ops, contracts, batch, capacity, compare) for t in (key, value)]
    if any(item is None for item in operands):
        return None, None
    represented = {arange.op_id, compare.op_id, sdpa.op_id}
    if destination is not None:
        represented.add(ops[-1].op_id)
    for item in operands:
        represented.update((item.lookup.op_id, *item.addressing_ops))
    if represented != {op.op_id for op in ops}:
        return None, None

    # Values may be omitted from the four-field contract. Price that case at
    # the declared capacity and retain the entire admissible live-token range.
    samples = lengths.sample_indices
    known = samples is not None and len(samples) == batch
    live = [max(0, min(capacity, n)) for n in samples] if known else [capacity] * batch
    valid_tokens = sum(live)
    density = valid_tokens / (batch * capacity)
    stages = {stage.primitive_ids[0]: stage for stage in eager.stages}
    attention = stages[sdpa.op_id]
    batch_axis, head_axis, _, value_axis, seq_axis = attention.active_axes
    kt_edges = {e.src_stage_id: e for e in eager.edges if e.dst_stage_id == attention.stage_id}
    # Q and K consume the entire contraction width for each independent output stripe.
    # V is the only cache operand sliced by the output column.
    accesses = [
        (
            replace(
                a,
                indexed_axes=tuple(axis for axis in a.indexed_axes if axis != value_axis),
                elements_per_point=a.elements_per_point * value_width,
            )
            if a.access_mode == "read" and value_axis in a.indexed_axes
            else a
        )
        for a in attention.accesses
    ]
    pages = {}
    live_bytes = 0
    request_ids = {}
    if destination is not None:
        accesses.append(TensorAccessSpec(destination.root_name, "write", attention.active_axes[:-1]))
    for i, item in enumerate(operands):
        pool, page_size = item.pool, item.page_size
        gather = stages[item.lookup.op_id]
        source = next(a for a in gather.accesses if a.is_indirect_gather)
        edge = kt_edges[gather.stage_id]
        axes = edge.indexed_axes
        group = heads // pool.shape[-2]
        elements = edge.elements_per_point * density
        grouped = ()
        if group > 1 and head_axis in axes:
            # The dense SDPA projection already divides by head reuse. Here the physical quotient is explicit.
            elements *= group
            grouped = ((head_axis, group),)
        if i == 0:
            axes = tuple(axis for axis in axes if axis != value_axis)
            elements *= value_width
        accesses.append(
            TensorAccessSpec(
                source.tensor_name,
                "read",
                axes,
                elements_per_point=elements,
                grouped_axes=grouped,
                is_indirect_gather=True,
                can_stage_in_smem=True,
            )
        )
        live_bytes += valid_tokens * prod(pool.shape[-2:]) * pool.dtype.bytes_exact
        pages[item.table] = (page_size, sum(ceil(n / page_size) for n in live), contracts[item.table].dtype)
        if item.request_rows is not None:
            request_ids[item.table] = item.request_rows.root_name
    for table_name, (_, lookups, dtype) in pages.items():
        accesses.append(
            TensorAccessSpec(
                table_name,
                "read",
                (batch_axis, seq_axis),
                elements_per_point=lookups / (batch * capacity),
                is_indirect_gather=table_name in request_ids,
            )
        )
    for name in sorted(set(request_ids.values())):
        accesses.append(TensorAccessSpec(name, "read", (batch_axis,)))
    accesses.append(TensorAccessSpec(lengths.root_name, "read", (batch_axis,)))
    work = {unit: density * count for unit, count in attention.op_counts.per_iter_ops.items()}
    # One page index address per page, then a contiguous in-page token offset.
    score_slots = max(1, batch * heads * queries * value_width * capacity)
    work["ialu_u32"] = (
        work.get("ialu_u32", 0.0)
        + (sum(p[1] for p in pages.values()) + batch * len(set(request_ids.values()))) / score_slots
    )
    stage = replace(
        attention,
        stage_id="paged_online",
        name="Paged online GQA",
        accesses=accesses,
        primitive_ids=tuple(sorted(represented)),
        op_counts=replace(
            attention.op_counts,
            per_iter_ops=work,
            tile_rescaling_ops_per_step=density * attention.op_counts.tile_rescaling_ops_per_step,
        ),
    )
    dag = replace(
        eager,
        dag_id="paged_online_attention",
        name="Direct KV page lookup and online attention",
        description="Each token address comes from its physical page and in-page offset. Each request stops at its valid length.",
        stages=[stage],
        edges=[],
        axes=[a for a in eager.axes if a.name in stage.active_axes],
        is_framework_baseline=False,
    )
    detail = {
        "candidate": dag.dag_id,
        "valid_lengths_input": lengths.root_name,
        "request_row_selectors": request_ids,
        "destination_input": destination.root_name if destination is not None else None,
        "score_scale": sdpa.attrs["scale"],
        "query_heads": heads,
        "query_length": queries,
        "key_width": query.shape[-1],
        "value_width": value_width,
        "sequence_capacity": capacity,
        "priced_seq_lens": live,
        "length_source": "input_values" if known else "capacity_scenario",
        "valid_tokens_range": [valid_tokens, valid_tokens] if known else [0, batch * capacity],
        "priced_valid_tokens": valid_tokens,
        "priced_score_pairs": valid_tokens * queries * heads,
        "logical_kv_bytes": int(live_bytes),
        "page_tables": {
            name: {"page_tokens": p[0], "logical_page_entries": p[1]} for name, p in pages.items()
        },
    }
    return detail, dag


def simt_paged_attention(dag, wave_size=None):
    """The same online recurrence can use vector FP32 reductions for both products."""
    (mma,) = dag.stages
    work = dict(mma.op_counts.per_iter_ops)
    work["vfma_f32"] = work.pop("mma_auto")
    simt = replace(
        mma,
        stage_id="paged_online_simt",
        name="Paged online FP32 vector GQA",
        kind=StageKind.SIMT_LOOP,
        op_counts=replace(mma.op_counts, per_iter_ops=work),
    )
    key_axis = simt.op_counts.tile_rescaling_axis
    # A vector row reduction can consume its full logical extent in one panel.
    # Preserve the existing panel choices from the matrix DAG as alternatives.
    axes = [replace(axis, tile_candidates=tuple(sorted({*axis.tile_candidates, axis.extent})))
            if axis.name == key_axis else axis for axis in dag.axes]
    # A vector reduction can complete in a single wave even when the parent
    # matrix algorithm needs a larger CTA. A supplied KernelSpec keeps its
    # own explicit candidate list; only source-generated alternatives expand.
    threads = dag.block_threads_candidates
    if wave_size is not None:
        threads = tuple(sorted({wave_size, *threads}))
    return replace(
        dag,
        dag_id="paged_online_simt",
        block_threads_candidates=threads,
        name="Direct KV page lookup and FP32 vector online attention",
        stages=[simt],
        axes=axes,
    )
