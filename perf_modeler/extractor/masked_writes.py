"""Fuse a shared per-row predicate with disjoint indexed destination writes."""

from itertools import groupby
from math import gcd
import operator
from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    StageNode,
    StageOpCounts,
    TensorAccessSpec,
)
from ..schemas.types import AxisRole, DType, StageKind


def masked_indexed_writes(operations, outputs, tiles, metadata=None):
    """Recognize dst[indices[mask]] = values[mask] without allocating compressed arrays.

    Each active row keeps its own index. Writes into a shared root are fusible when
    their innermost contiguous fields occupy disjoint intervals at every outer stride.
    """
    writers = [op for op in operations if op.op_type == "index_copy"]
    if not writers:
        return None
    sources, destinations = [], []
    used = set()
    predicate = indices = None
    for write in writers:
        dest, addresses, payload = write.inputs
        if write.attrs["dim"] != 0 or any(
            t.producer_op_id is None for t in (addresses, payload)
        ):
            return None
        address_op, payload_op = (
            operations[t.producer_op_id] for t in (addresses, payload)
        )
        if any(
            op.op_type != "gather" or op.attrs.get("gather_kind") != "masked_rows"
            for op in (address_op, payload_op)
        ):
            return None
        current_idx, address_mask = address_op.inputs
        values, value_mask = payload_op.inputs
        if value_mask is not address_mask or (
            predicate is not None and address_mask is not predicate
        ):
            return None
        predicate = address_mask
        if (
            indices is not None and current_idx is not indices
        ) or current_idx.producer_op_id is not None:
            return None
        indices = current_idx
        if (
            values.producer_op_id is not None
            or values.ndim < 2
            or dest.shape[1:] != values.shape[1:]
            or (sources and values.shape != sources[0].shape)
            or values.shape[0] != indices.shape[0]
        ):
            return None
        sources.append(values)
        destinations.append(dest)
        used.update((write.op_id, address_op.op_id, payload_op.op_id))

    compare = (
        operations[predicate.producer_op_id]
        if predicate.producer_op_id is not None
        else None
    )
    if (
        compare is None
        or compare.op_type != "pointwise"
        or len(compare.inputs) != 1
        or compare.inputs[0] is not indices
    ):
        return None
    if compare.attrs.get("scalar_compare") is None:
        return None
    used.add(compare.op_id)
    if used != {op.op_id for op in operations} or predicate.dtype != DType.BOOL:
        return None
    roots = {dest.root_name for dest in destinations}
    if (
        any(t.root_name in roots for t in [indices, *sources])
        or {o.root_name for o in outputs} != roots
    ):
        return None
    for i, a in enumerate(destinations):
        for b in destinations[:i]:
            if a.root_name != b.root_name:
                continue
            if a.shape != b.shape or a.strides != b.strides or a.strides[-1] != 1:
                return None
            period = min(
                (
                    stride
                    for extent, stride in zip(a.shape[:-1], a.strides[:-1])
                    if extent > 1
                ),
                default=a.shape[-1],
            )
            size = round(a.dtype.bytes_exact)
            if period <= 0:
                return None
            first, second = sorted(t.offset_bytes // size % period for t in (a, b))
            if first + a.shape[-1] > second or second + a.shape[-1] > period:
                return None

    shape = sources[0].shape
    middle = (
        ("heads",)
        if len(shape) == 3
        else tuple(f"axis_{i}" for i in range(1, len(shape) - 1))
    )
    axes = ("rows", *middle, "columns")
    # The copy can assign a whole CTA to one indexed row. Intermediate row
    # counts trade parallel producers against repeated predicate loads.
    row_tiles = set(tiles(shape[0]))
    rows = 1
    while rows < max(row_tiles):
        row_tiles.add(rows)
        rows *= 2
    layout = [AxisSpec(axes[0], shape[0], AxisRole.PARALLEL, tuple(sorted(row_tiles)))]
    layout.extend(AxisSpec(name, extent, AxisRole.PARALLEL, tiles(extent))
                  for name, extent in zip(axes[1:], shape[1:]))
    if metadata is not None:
        aligns = []
        for view in [*sources, *destinations]:
            size = int(view.dtype.bytes_exact)
            if not size or view.strides[-1] != 1:
                aligns.append(1)
                continue
            root = view._ctx.root_tensors[view.root_name]
            aligns.append(gcd(root.alignment_bytes, view.offset_bytes, view.shape[-1]*size,
                              *(s*size for n,s in zip(view.shape[:-1],view.strides[:-1]) if n > 1)))
        metadata["full_lane_vector_alignment_bytes"] = min(aligns)
    density = 1.0
    sample = indices.sample_indices
    origin = indices._ctx.root_tensors[indices.root_name]
    if (metadata is not None and sample is not None and len(sample) == shape[0]
            and indices.offset_bytes == 0 and indices.shape == origin.shape
            and indices.strides == origin.physical_strides):
        comparison = compare.attrs["scalar_compare"]
        predicate_fn = getattr(operator, comparison["op"])
        scalar = comparison["scalar"]
        active = (predicate_fn(i, scalar) if comparison["left_tensor"] else predicate_fn(scalar, i)
                  for i in sample)
        runs = []
        start = 0
        for live, items in groupby(active):
            stop = start + sum(1 for _ in items)
            if live:
                runs.append((start, stop))
            start = stop
        density = sum(stop-start for start, stop in runs) / max(1, shape[0])
        metadata["live_row_ranges"] = runs

    access = [TensorAccessSpec(indices.root_name, "read", ("rows",))]
    access.extend(TensorAccessSpec(t.root_name, "read", axes, elements_per_point=density) for t in sources)
    access.extend(
        TensorAccessSpec(
            t.root_name, "write", axes, elements_per_point=density, is_indirect_gather=True, slice_dim=0
        )
        for t in destinations
    )
    stage = StageNode(
        "predicated_store",
        "按行谓词检查索引并写入目的切片",
        StageKind.GATHER_SCATTER,
        axes,
        StageOpCounts({"ialu_u32": 1 / max(1, shape[-1])}),
        access,
        primitive_ids=tuple(sorted(used)),
    )
    return AlgorithmicDAG(
        "masked_indexed_writes",
        "行谓词与索引写回融合",
        "在每行读取谓词及索引时决定是否写入，各目的切片的内存地址互不重合。",
        layout,
        [stage],
        vector_width_bytes_candidates=tuple(w for w in (16,8,4,2,1) if w >= sources[0].dtype.bytes_exact),
    )
