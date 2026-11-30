"""Alternative fused DAG for a declared split-complex product with shared coefficients."""

from ..schemas.kernel_schema import AlgorithmicDAG, AxisSpec, StageNode, StageOpCounts, TensorAccessSpec
from ..schemas.types import AxisRole, DType, StageKind


def split_complex_product(pairs, coefficients):
    """Build a legal single-launch alternative for disjoint component arrays sharing complex gains.

    Each logical position owns two FP32 results (real and imaginary). Arms occupy disjoint
    head intervals; elements_per_point expresses their exact share of total tensor traffic.
    """
    n, half = coefficients[0].shape
    heads = sum(src.shape[1] for src, _ in pairs)
    dims = ("position", "head", "frequency")
    accesses = [TensorAccessSpec(c.name, "read", ("position", "frequency")) for c in coefficients]
    # Arithmetic is FP32. Each group converts its own two components on read and write.
    component_casts = 0
    for src, out in pairs:
        for t, mode in ((src, "read"), (out, "write")):
            if t.dtype != DType.FP32:
                component_casts += 2 * t.shape[1]
            accesses.append(TensorAccessSpec(t.name, mode, dims,
                                             elements_per_point=2 * t.shape[1] / heads))
    casts = component_casts / heads + sum(c.dtype != DType.FP32 for c in coefficients)
    def tiles(extent):
        # Include powers of two and the exact axis extent for a full-row implementation.
        powers = [1 << power for power in range((extent - 1).bit_length())]
        return tuple([*powers, extent])
    axes = [AxisSpec(name, extent, AxisRole.PARALLEL, tiles(extent))
            for name, extent in zip(dims, (n, heads, half))]
    stage = StageNode("complex_product", "两分量复乘", StageKind.SIMT_LOOP, dims,
                      StageOpCounts(per_iter_ops={"valu_f32": 6, "cvt": casts}, logical_flops_per_iter=6),
                      accesses)
    return AlgorithmicDAG("grouped_split_complex", "共享系数的分组复乘",
                          "每个位置的一对实部与虚部共用两个系数。各组输出写回自己的存储。",
                          axes, [stage], [], block_threads_candidates=(64, 128, 256, 512))
