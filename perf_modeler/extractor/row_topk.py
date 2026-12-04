"""Derive a fused wave/sub-wave row-resident top-k kernel when softmax, selection, and stores stay row-local."""

from math import prod

from ..core.row_topk_service import row_group_lanes
from ..schemas.kernel_schema import AlgorithmicDAG, AxisSpec, StageNode, StageOpCounts, TensorAccessSpec
from ..schemas.types import AxisRole, DType, StageKind


def _ordering_key_bytes(src, ops):
    """A last-axis softmax preserves its logits' order within each row."""
    producers = {op.op_id: op for op in ops}
    producer = producers.get(src.producer_op_id)
    if producer is None or producer.op_type != "softmax":
        return src.dtype.bytes_exact
    logits = producer.inputs[0]
    cast = producers.get(logits.producer_op_id)
    if (cast and cast.attrs.get("sub_op") == "cast" and logits.dtype == DType.FP32
            and cast.inputs[0].dtype.bytes_exact <= 2):
        logits = cast.inputs[0]  # Widening the input preserved every key.
    return min(logits.dtype.bytes_exact, src.dtype.bytes_exact)


def _is_row_compatible_shape(t_shape, full_shape, rows, k_shape):
    if t_shape == full_shape or t_shape == k_shape:
        return True
    if t_shape == (*full_shape[:-1], 1) or t_shape == ():
        return True
    if len(t_shape) == 1 and t_shape[0] in (rows, k_shape[-1], full_shape[-1]):
        return True
    if len(t_shape) == 2 and t_shape[0] in (rows, 1) and t_shape[1] in (1, k_shape[-1]):
        return True
    return False


def row_topk_candidate(ops, outputs, contracts, storage_ids=None, root_contracts=None, wave_size=None):
    """Build a fused single-kernel row top-k DAG when all primitives around one top-k stay row-local."""
    topk_ops = [op for op in ops if op.op_type == "topk"]
    if len(topk_ops) != 1 or not outputs:
        return None, None

    topk_op = topk_ops[0]
    src = topk_op.inputs[0]
    full_shape = tuple(src.shape)
    dim = topk_op.attrs.get("dim")
    k = int(topk_op.attrs.get("k", 0))
    if len(full_shape) < 2 or not all(full_shape) or dim != len(full_shape) - 1:
        return None, None

    rows = prod(full_shape[:-1])
    columns = full_shape[-1]
    if not (1 <= columns <= 1024 and 1 <= k <= min(columns, 64)):
        return None, None

    k_shape = (*full_shape[:-1], k)
    last_dim = len(full_shape) - 1
    copy_writes = []
    dest_names = set()

    for op in ops:
        if op is topk_op:
            continue
        if op.op_type == "softmax":
            s_dim = op.attrs.get("dim", -1)
            if op.inputs[0].shape != full_shape or s_dim not in (-1, last_dim):
                return None, None
        elif op.op_type == "reduction":
            red_dims = tuple(op.attrs.get("dims", ()))
            r_shape = op.inputs[0].shape
            if (
                op.attrs.get("red_kind") not in ("sum", "mean", "amax")
                or r_shape not in (full_shape, k_shape)
                or red_dims not in ((-1,), (len(r_shape) - 1,))
            ):
                return None, None
        elif op.op_type == "pointwise":
            if any(not _is_row_compatible_shape(t.shape, full_shape, rows, k_shape) for t in (*op.inputs, *op.outputs)):
                return None, None
        elif op.op_type == "device_copy" and op.attrs.get("sub_op") == "copy_":
            out = op.outputs[0]
            if out.root_name not in contracts or out.shape != contracts[out.root_name].shape or not out.is_contiguous():
                return None, None
            if not _is_row_compatible_shape(out.shape, full_shape, rows, k_shape):
                return None, None
            copy_writes.append(op)
            dest_names.add(out.root_name)
        else:
            return None, None

    # Disallow aliasing caller destination buffers when overwriting in-place.
    storage_ids = storage_ids or {}
    caller_contracts = list(root_contracts) if root_contracts is not None else [n for n, tc in contracts.items() if tc.role in ("input", "inout")]
    if len(outputs) > 1 and copy_writes:
        if any(storage_ids.get(name) is None for name in caller_contracts):
            return None, None
        for dest in dest_names:
            if any(name != dest and storage_ids.get(name) == storage_ids[dest] for name in caller_contracts):
                return None, None
    for op in ops:
        if op not in copy_writes and any(t.root_name in dest_names for t in op.inputs):
            return None, None

    reads = []
    seen_reads = set()
    for op in ops:
        if op in copy_writes:
            continue
        for t in op.inputs:
            if t.producer_op_id is None and t.root_name in contracts and t.root_name not in dest_names and t.root_name not in seen_reads:
                reads.append(t.root_name)
                seen_reads.add(t.root_name)

    writes = sorted(dest_names | {out.root_name for out in outputs if out.producer_op_id is not None
                                 and out.root_name in contracts})
    if not reads or not writes:
        return None, None

    has_softmax = any(op.op_type == "softmax" for op in ops)
    has_post_renorm = any(op.op_id > topk_op.op_id and op.op_type == "reduction" for op in ops)
    input_bytes_per_row = sum(prod(contracts[n].shape) * contracts[n].dtype.bytes_exact for n in reads) / float(rows)
    output_bytes_per_row = sum(contracts[n].logical_bytes for n in writes) / rows

    def projection(n, mode):
        t = contracts[n]
        if t.shape == full_shape:
            return TensorAccessSpec(n, mode, ("rows", "columns"))
        if t.shape == (columns,):
            return TensorAccessSpec(n, mode, ("columns",))
        return TensorAccessSpec(n, mode, ("rows",), elements_per_point=t.num_elements / rows)

    accesses = [projection(n, "read") for n in reads]
    accesses.extend(projection(n, "write") for n in writes)

    stage = StageNode(
        stage_id="row_topk_program",
        name="单波次/子波束行内 Softmax 与 Top-K 选优",
        kind=StageKind.REDUCTION_LOOP,
        active_axes=("rows", "columns"),
        op_counts=StageOpCounts(per_iter_ops={"valu_f32": 1.0, "ialu_u32": 1.0}),
        accesses=accesses,
        reduction_axes=("columns",),
        primitive_ids=tuple(op.op_id for op in ops),
    )
    blocks = (64, 128, 256)
    waves = (wave_size,) if wave_size else (32, 64)
    row_tiles = tuple(sorted({min(rows, block // row_group_lanes(columns, wave))
                              for wave in waves for block in blocks}))
    dag = AlgorithmicDAG(
        dag_id="row_resident_topk",
        name="单波次/子波束行驻留 Top-K 流水",
        description="行内完成输入读取、Softmax 归约、寄存器 Top-K 选优与写回，免除全局中间落盘",
        axes=[
            AxisSpec("rows", rows, AxisRole.PARALLEL, row_tiles),
            AxisSpec("columns", columns, AxisRole.REDUCTION, (columns,), grid_parallel=False),
        ],
        stages=[stage],
        block_threads_candidates=blocks,
        is_framework_baseline=False,
    )
    meta = {
        "rows": rows,
        "columns": columns,
        "k": k,
        "has_softmax": has_softmax,
        "has_post_renorm": has_post_renorm,
        "input_elem_bytes": float(max(contracts[n].dtype.bytes_exact for n in reads)),
        "selection_elem_bytes": float(src.dtype.bytes_exact),
        "ordering_key_bytes": _ordering_key_bytes(src, ops),
        "pick_store_layouts": [
            {"element_bytes": contracts[n].dtype.bytes_exact,
             "row_stride": contracts[n].physical_strides[-2] if contracts[n].physical_strides else k}
            for n in writes if contracts[n].shape == k_shape
        ],
        "input_bytes_per_row": float(input_bytes_per_row),
        "output_bytes_per_row": float(output_bytes_per_row),
        "reads": reads,
        "writes": writes,
    }
    return meta, dag
