"""Let a producer write an unobserved temporary directly to its final destination."""

from collections import defaultdict
from dataclasses import replace

from ..schemas.kernel_schema import TensorAccessSpec
from ..schemas.types import StageKind


def final_destination_store(dag, operations, returned, input_contracts, storage_ids=None):
    """Forward independent stores while retaining the original materialized DAG."""
    storage_ids = storage_ids or {}
    multiple = len(returned) > 1
    if multiple and any(storage_ids.get(name) is None for name in input_contracts):
        return None

    stores = defaultdict(list)
    consumed = set()
    removed_edges = set()
    for value_returned in returned:
        destination = value_returned.storage_origin
        if destination not in input_contracts or value_returned.name != destination:
            continue
        if storage_ids.get(destination) is not None and any(
            name != destination and storage_ids.get(name) == storage_ids[destination]
            for name in input_contracts
        ):
            continue
        writers = [op for op in operations if any(t.storage_origin == destination for t in op.outputs)]
        if len(writers) != 1:
            continue
        (copy_op,) = writers
        if copy_op.op_type != "device_copy" or copy_op.outputs[0] is not value_returned:
            continue
        (value,) = copy_op.inputs
        if (value.storage_origin in input_contracts or value.producer_op_id is None
                or value.shape != value_returned.shape or value.dtype != value_returned.dtype):
            continue
        # No read may observe the destination's old contents, or observe the
        # temporary (including any of its views) through another consumer/output.
        if any(t.storage_origin == destination for op in operations for t in op.inputs):
            continue
        if any(t.storage_origin == value.storage_origin for t in returned):
            continue
        if any(t.storage_origin == value.storage_origin for op in operations if op is not copy_op for t in op.inputs):
            continue
        producer = operations[value.producer_op_id]
        if not any(t is value for t in producer.outputs):
            continue
        sink = next((s for s in dag.stages if s.primitive_ids == (copy_op.op_id,)), None)
        if sink is None or sink.kind != StageKind.DMA_COPY or sink.stage_id in consumed:
            continue
        incoming = [edge for edge in dag.edges if edge.dst_stage_id == sink.stage_id]
        if len(incoming) != 1:
            continue
        (edge,) = incoming
        source = next(s for s in dag.stages if s.stage_id == edge.src_stage_id)
        if source.kind not in (StageKind.SIMT_LOOP, StageKind.MMA_LOOP, StageKind.REDUCTION_LOOP):
            continue
        stores[source.stage_id].append((TensorAccessSpec(destination, "write", edge.indexed_axes), copy_op.op_id))
        consumed.add(sink.stage_id)
        removed_edges.add(edge.edge_id)

    if not consumed:
        return None
    stages = []
    for stage in dag.stages:
        if stage.stage_id in consumed:
            continue
        if stage.stage_id in stores:
            writes, ids = zip(*stores[stage.stage_id])
            stage = replace(stage, accesses=[*stage.accesses, *writes], primitive_ids=(*stage.primitive_ids, *ids))
        stages.append(stage)
    return replace(dag, dag_id="direct_destination_store",
                   name="Producer stores into the caller's destinations",
                   is_framework_baseline=False, stages=stages,
                   edges=[e for e in dag.edges if e.edge_id not in removed_edges])
