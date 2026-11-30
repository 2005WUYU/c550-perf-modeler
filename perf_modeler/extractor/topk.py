"""Exact selection strategies for a PyTorch top-k on one logical dimension."""
from dataclasses import replace

from ..schemas.kernel_schema import AxisSpec, StageNode, StageOpCounts, TensorAccessSpec, TensorEdge
from ..schemas.types import AxisRole, DType, ResidencePolicy, StageKind


def comparison_ops(dtype):
    # Compare the original-width keys and, if equal, their original column
    # indices. Floating keys additionally distinguish NaNs from ordered keys.
    words = max(1, dtype.bits // 32)
    ops = {"ialu_u32": float(2 * words + 2)}
    if dtype.is_floating:
        ops["ialu_u32"] += 2 * words
    return ops


def materialized_bitonic(op, direct, input_name, returned):
    """Each pass owns disjoint pairs. A global boundary permits all partner distances."""
    x = op.inputs[0]
    dim = op.attrs["dim"]
    width = x.shape[dim] if x.shape else 1
    if width < 2 or not op.outputs[0].numel():
        return None
    levels = (width - 1).bit_length()
    padded = 1 << levels
    pairs = padded // 2
    axes = []
    active = []
    for i, extent in enumerate(x.shape):
        if i == dim:
            extent = pairs
        name = f"pairs_{i}" if i == dim else f"row_{i}"
        active.append(name)
        axes.append(AxisSpec(name, extent, AxisRole.PARALLEL,
                             tuple(sorted({min(extent, t) for t in (1, 16, 64, 128, 256)}))))
    axes_tuple = tuple(active)
    stages, edges = [], []
    # Rows can exceed a 32-bit address range even when k itself is small.
    index_dtype = DType.INT32 if width <= 2**31 - 1 else DType.INT64
    for level in range(1, levels + 1):
        for shift in range(level - 1, -1, -1):
            stage_id = f"bitonic_{level}_{shift}"
            reads = []
            if not stages:
                reads.append(TensorAccessSpec(input_name, "read", axes_tuple, elements_per_point=width / pairs))
            else:
                for label, dtype in (("keys", x.dtype), ("indices", index_dtype)):
                    edges.append(TensorEdge(f"{stage_id}_{label}", stages[-1].stage_id, stage_id,
                                            axes_tuple, dtype, elements_per_point=2,
                                            allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,)))
            if level == levels and shift == 0:
                reads.extend(TensorAccessSpec(name, "write", axes_tuple, elements_per_point=op.attrs["k"] / pairs)
                             for name in returned)
            counts = comparison_ops(x.dtype)
            # XOR partner and direction, then exchange both keys and both indices.
            counts["ialu_u32"] += 2 + 2 * (max(1, x.dtype.bits // 32) + index_dtype.bits // 32)
            stages.append(StageNode(stage_id, f"Bitonic pair exchange at distance {1 << shift}",
                                    StageKind.SIMT_LOOP, axes_tuple, StageOpCounts(counts), reads,
                                    primitive_ids=(op.op_id,)))
    return replace(direct, dag_id="topk_global_bitonic", name="Materialized bitonic key-index exchanges",
                   axes=axes, stages=stages, edges=edges, is_framework_baseline=False)


def shared_bitonic(global_network, dim):
    # All comparators that can exchange keys must share a CTA. Each block
    # owns a complete padded row and uses the same key and index buffers
    # across phases; ordinary shared-memory liveness enforces its capacity.
    axes = [replace(a, tile_candidates=(a.extent if i == dim else 1,), grid_parallel=i != dim)
            for i, a in enumerate(global_network.axes)]
    edges = [replace(e, allowed_residences=(ResidencePolicy.SMEM_TILE,)) for e in global_network.edges]
    return replace(global_network, dag_id="topk_shared_bitonic", name="CTA-local bitonic key-index exchanges",
                   axes=axes, edges=edges)
