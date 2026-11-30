"""Resolve a materialized producer's consumer view as an actual matrix input buffer."""
from collections import defaultdict
from dataclasses import replace

from ..schemas.kernel_schema import TensorAccessSpec, TensorContract
from ..schemas.types import AxisRole, ResidencePolicy, StageKind


def bind_materialized_matrix_inputs(spec, dag, strategy, *, unfused=False):
    """Give intermediate and external matrix operands the same physical access representation.

    Keep the SSA edge: its producer still writes the buffer, and a register-resident
    edge in a different candidate must remain on chip.
    """
    matrix_stages = {s.stage_id for s in dag.stages if s.kind == StageKind.MMA_LOOP}
    if not matrix_stages or not dag.edges:
        return spec, dag
    policies = strategy.residence_dict()
    reductions = {a.name for a in dag.axes if a.role == AxisRole.REDUCTION}
    tensors = []
    accesses = defaultdict(list)
    for edge in dag.edges:
        if edge.dst_stage_id not in matrix_stages or edge.src_stage_id == edge.dst_stage_id or not edge.consumer_layout:
            continue
        materialized = (policies.get(edge.edge_id) == ResidencePolicy.MATERIALIZE_GLOBAL
                        or (unfused and ResidencePolicy.MATERIALIZE_GLOBAL in edge.allowed_residences))
        if not materialized or not reductions.intersection(edge.indexed_axes):
            continue
        shape, strides, alignment = edge.consumer_layout
        tensors.append(TensorContract(edge.edge_id, shape, edge.elem_dtype, alignment_bytes=alignment,
                                      physical_strides=strides, stride_elements=abs(strides[-1]) or 1))
        axes = edge.indexed_axes[-len(shape):]
        # A stride-zero dimension selects the same physical operand for every batch.
        # Retain unit-size axes so shape/axis alignment remains intact in address calculations.
        accesses[edge.dst_stage_id].append(TensorAccessSpec(edge.edge_id, "read", axes,
            bytes_per_point=edge.elements_per_point * edge.elem_dtype.bytes_exact, can_stage_in_smem=True))
    if not tensors:
        return spec, dag
    stages = [replace(s, accesses=[*s.accesses, *accesses[s.stage_id]]) if s.stage_id in accesses else s
              for s in dag.stages]
    return replace(spec, tensors=[*spec.tensors, *tensors]), replace(dag, stages=stages)
