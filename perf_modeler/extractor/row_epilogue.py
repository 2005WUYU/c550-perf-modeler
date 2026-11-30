"""Derive a single row-owned kernel when map, reduction, writes and broadcasts stay in one row."""
from collections import Counter
from math import ceil, prod

from ..schemas.kernel_schema import AlgorithmicDAG, AxisSpec, StageNode, StageOpCounts, TensorAccessSpec
from ..schemas.types import AxisRole, StageKind


def row_epilogue_candidate(ops, outputs, contracts):
    reductions = [op for op in ops if op.op_type == "reduction"]
    if len(reductions) != 1 or not outputs:
        return None, None
    red, = reductions
    shape = red.inputs[0].shape
    if (len(shape) < 2 or not all(shape) or red.attrs.get("red_kind") not in ("sum","mean")
            or red.attrs["dims"] != (len(shape)-1,) or red.outputs[0].shape != (*shape[:-1],1)):
        return None, None
    if not any(op.op_id > red.op_id and op.outputs[0].shape == shape for op in ops):
        return None, None
    rows, columns = prod(shape[:-1]), shape[-1]
    row, col = "rows", "columns"
    projections = {():(), (columns,):(col,), (*shape[:-1],1):(row,), shape:(row,col)}
    stages = {op.op_id:op for op in ops}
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
            if tensor.producer_op_id is not None:
                produced = stages[tensor.producer_op_id].outputs[0]
                if (tensor.shape,tensor.strides,tensor.offset_bytes) != (produced.shape,produced.strides,produced.offset_bytes):
                    return None, None
                key = tensor.producer_op_id
            else:
                key = states.get(tensor.root_name, tensor.root_name)
                if key == tensor.root_name:
                    root = contracts.get(key)
                    if (root is None or root.shape != tensor.shape or tensor.offset_bytes
                            or root.physical_strides != tensor.strides):
                        return None, None
                    reads[key] = projections[tensor.shape]
            use(key,tensor,op.op_id)
            if isinstance(key, int):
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
        factor = 1 if col in projections[out.shape] or op is red else 1 / columns
        for unit, n in op.attrs.get("op_counts",{}).items():
            counts[unit] += n * factor
        instructions.append({"id":op.op_id, "predecessors":producers, "ops":op.attrs.get("op_counts",{}),
                             "reduces":op is red})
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
    if red.attrs["red_kind"] == "mean":
        counts["valu_f32"] += 1 / columns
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
    dag = AlgorithmicDAG("row_resident_epilogue","单 CTA 持有一行数据","一次行归约后广播到原行并直接写出结果",
                         [AxisSpec(row,rows,AxisRole.PARALLEL,row_tiles),
                          AxisSpec(col,columns,AxisRole.REDUCTION,(columns,),grid_parallel=False)],
                         [stage],block_threads_candidates=(64,128,256,512))
    return {"rows":rows,"columns":columns,"vector_live_words":vector_live,"scalar_live_words":scalar_live,
            "reduction":red.attrs["red_kind"],
            "instructions":instructions,"reads":list(reads),"writes":list(writes)}, dag
