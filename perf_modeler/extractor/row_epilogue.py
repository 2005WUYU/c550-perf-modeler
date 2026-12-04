"""Derive a single row-owned kernel when map, reduction, writes and broadcasts stay in one row."""
from collections import Counter
from dataclasses import replace
from math import ceil, prod

from ..schemas.kernel_schema import AlgorithmicDAG, AxisSpec, StageNode, StageOpCounts, TensorAccessSpec
from ..schemas.types import AxisRole, StageKind


def row_epilogue_candidate(ops, outputs, contracts, eager=None):
    stages = {op.op_id: op for op in ops}
    transport_kinds = {StageKind.COLLECTIVE_COMM, StageKind.P2P_RDMA, StageKind.DMA_COPY}
    prefix = []
    if eager is not None:
        last_reduction = max((op.op_id for op in ops if op.op_type == "reduction"), default=-1)
        producers = {e.src_stage_id for e in eager.edges}
        cut = max((i + 1 for i, node in enumerate(eager.stages)
                   if node.kind in transport_kinds and node.stage_id in producers
                   and max(node.primitive_ids) < last_reduction), default=0)
        prefix = eager.stages[:cut]
    prefix_ids = {node.stage_id for node in prefix}
    prefix_ops = {pid for node in prefix for pid in node.primitive_ids}
    ops = [op for op in ops if op.op_id not in prefix_ops]
    reductions = [op for op in ops if op.op_type == "reduction"]
    if not reductions or not outputs:
        return None, None
    shape = reductions[0].inputs[0].shape
    if (len(shape) < 2 or not all(shape) or any(
            red.inputs[0].shape != shape or red.attrs.get("red_kind") not in ("sum", "mean")
            or red.attrs["dims"] != (len(shape)-1,) or red.outputs[0].shape != (*shape[:-1],1)
            for red in reductions)):
        return None, None
    if not any(op.op_id > reductions[-1].op_id and op.outputs[0].shape == shape for op in ops):
        return None, None
    rows, columns = prod(shape[:-1]), shape[-1]
    row, col = "rows", "columns"
    projections = {():(), (columns,):(col,), (*shape[:-1],1):(row,), shape:(row,col)}
    # An in-place copy can leave the traced destination with its original
    # tensor name. Its SSA edge in the eager DAG still identifies the writer.
    boundary_values = {out.root_name: pid for node in prefix for pid in node.primitive_ids
                       for out in stages[pid].outputs}
    boundary_axes = {}
    reads, writes = {}, {}
    states, ranges = {}, {}
    counts = Counter()
    write_ids = set()
    instructions = []

    def use(key, tensor, position):
        if key not in ranges:
            ranges[key] = [position, position, tensor]
        ranges[key][1] = position

    for op in ops:
        if op.op_type not in ("pointwise","reduction","device_copy") or len(op.outputs) != 1:
            return None, None
        out = op.outputs[0]
        if any(t.shape not in projections or not t.dtype.is_floating for t in (*op.inputs,out)):
            return None, None
        producers = []
        for tensor in op.inputs:
            producer = tensor.producer_op_id
            if producer is None and tensor.root_name not in states:
                producer = boundary_values.get(tensor.root_name)
            if producer is not None:
                values = stages[producer].outputs
                if len(values) != 1:
                    return None, None
                produced, = values
                if (tensor.shape,tensor.strides,tensor.offset_bytes) != (produced.shape,produced.strides,produced.offset_bytes):
                    return None, None
                key = producer
                if producer in prefix_ops:
                    boundary_axes[producer] = projections[tensor.shape]
            else:
                key = states.get(tensor.root_name, tensor.root_name)
                if key == tensor.root_name:
                    root = contracts.get(key)
                    if (root is None or root.shape != tensor.shape or tensor.offset_bytes
                            or root.physical_strides != tensor.strides):
                        return None, None
                    reads[key] = projections[tensor.shape]
            use(key,tensor,op.op_id)
            if isinstance(key, int) and key not in prefix_ops:
                producers.append(key)
        is_write = op.attrs.get("sub_op") == "copy_"
        if is_write:
            if out.root_name not in contracts or out.shape != contracts[out.root_name].shape:
                return None, None
            if not out.is_contiguous():
                return None, None
            if out.shape != shape:
                return None, None  # Independent rows cannot write a shared broadcast destination.
            writes[out.root_name] = projections[out.shape]
            states[out.root_name] = op.op_id
            write_ids.add(op.op_id)
        use(op.op_id,out,op.op_id)
        reduction = op.attrs.get("red_kind") if op.op_type == "reduction" else None
        factor = 1 if col in projections[out.shape] or reduction else 1 / columns
        for unit, n in op.attrs.get("op_counts",{}).items():
            counts[unit] += n * factor
        instructions.append({"id":op.op_id, "predecessors":producers, "ops":op.attrs.get("op_counts",{}),
                             "reduces":bool(reduction), **({"reduction": reduction} if reduction else {})})
    for out in outputs:
        if out.shape not in (shape, (*shape[:-1],1)) or out.root_name not in contracts:
            return None, None
        if out.root_name not in writes:
            if out.producer_op_id is None:
                return None, None
            writes[out.root_name] = projections[out.shape]

    # A full column vector lives across the reduction only when later instructions
    # consume it. Per-row scalars and per-lane values occupy different register sets.
    vector_live, scalar_live = 0, 0
    for op in ops:
        active = [(key,t) for key,(birth,last,t) in ranges.items() if birth <= op.op_id <= last
                  and (key not in write_ids or last > birth)]
        vector_live = max(vector_live, sum(ceil(t.dtype.bytes_exact/4) for _,t in active if col in projections[t.shape]))
        scalar_live = max(scalar_live, sum(ceil(t.dtype.bytes_exact/4) for _,t in active if col not in projections[t.shape]))
    counts["valu_f32"] += sum(red.attrs["red_kind"] == "mean" for red in reductions) / columns
    accesses = [TensorAccessSpec(k,"read",axes) for k,axes in reads.items()]
    accesses.extend(TensorAccessSpec(k,"write",axes) for k,axes in writes.items())
    stage = StageNode("row_program","行内逐元素运算、归约与输出写回",StageKind.REDUCTION_LOOP,(row,col),
                      StageOpCounts(per_iter_ops=dict(counts)),accesses,reduction_axes=(col,),
                      primitive_ids=tuple(op.op_id for op in ops))
    row_tiles = (1,)
    if columns <= 256 and rows > 1:
        sub_lanes = min(64, max(16, 1 << (max(1, ceil(columns / 8)) - 1).bit_length()))
        pack = max(1, 64 // sub_lanes)
        if pack > 1:
            row_tiles = tuple(sorted({1, min(rows, pack)}))
    dag = AlgorithmicDAG("row_resident_epilogue","单 CTA 持有一行数据","行内归约结果广播到原行并直接写出",
                         [AxisSpec(row,rows,AxisRole.PARALLEL,row_tiles),
                          AxisSpec(col,columns,AxisRole.REDUCTION,(columns,),grid_parallel=False)],
                         [stage],block_threads_candidates=(64,128,256,512))
    if prefix:
        if not boundary_axes or any(t.producer_op_id in prefix_ops for t in outputs):
            return None, None
        internal = [e for e in eager.edges if e.dst_stage_id in prefix_ids]
        crossing = {}
        for edge in eager.edges:
            if edge.src_stage_id not in prefix_ids or edge.dst_stage_id in prefix_ids:
                continue
            crossing.setdefault(edge.src_stage_id, edge)
        edges = list(internal)
        for node in prefix:
            edge = crossing.get(node.stage_id)
            if edge is not None:
                pid, = node.primitive_ids
                if pid not in boundary_axes:
                    return None, None
                edges.append(replace(edge, dst_stage_id=stage.stage_id, indexed_axes=boundary_axes[pid]))
        # Keep the original prefix grid and internal buffers. Transport-only
        # axes describe a message shape and do not add CTA tile choices.
        compute_axes = {a for node in prefix if node.kind not in transport_kinds for a in node.active_axes}
        active = {a for node in prefix for a in node.active_axes} | {a for e in internal for a in e.indexed_axes}
        prefix_axes = [a if a.name in compute_axes else replace(a, tile_candidates=(a.extent,))
                       for a in eager.axes if a.name in active]
        dag = replace(dag, dag_id="serial_row_epilogue", stages=[*prefix, stage], edges=edges,
                      axes=[*dag.axes, *prefix_axes])
    return {"rows":rows,"columns":columns,"vector_live_words":vector_live,"scalar_live_words":scalar_live,
            "reduction":reductions[-1].attrs["red_kind"], "reduction_passes":len(reductions),
            "instructions":instructions,"reads":list(reads),"writes":list(writes)}, dag
