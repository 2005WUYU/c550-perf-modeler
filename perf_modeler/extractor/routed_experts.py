"""Dispatcher semantics for grouping routes and applying an expert to each assigned row."""

from collections import Counter
from math import isqrt, prod
from types import SimpleNamespace

from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    KernelSpec,
    NumericalContract,
    StageNode,
    StageOpCounts,
    TensorAccessSpec,
    TensorEdge,
)
from ..schemas.types import AxisRole, Difficulty, DType, ResidencePolicy, StageKind


def _record(tensors, outputs, metadata):
    ctx = outputs[0]._ctx
    if getattr(ctx, "routed_call", None):
        raise NotImplementedError(
            "Multiple routed dispatcher calls require a routing producer-consumer binding"
        )
    for dest in outputs:
        ctx.root_tensors[dest.root_name].role = "inout"
    ctx.routed_call = (tensors, outputs, metadata)


def align(ids, experts, block, slots, blocks, padded, expert_map=None):
    if expert_map is not None:
        raise NotImplementedError(
            "Expert remapping needs the global-to-local expert map"
        )
    assignments = ids.numel()
    metadata = dict(
        kind="align",
        assignments=assignments,
        experts=experts,
        row_block=block,
        capacity=slots.numel(),
        block_capacity=blocks.numel(),
    )
    if ids.sample_indices is not None and len(ids.sample_indices) == assignments:
        counts = Counter(ids.sample_indices)
        if any(e < 0 or e >= experts for e in counts):
            raise ValueError("Route IDs fall outside the declared expert set")
        metadata["group_lengths"] = [counts[e] for e in range(experts)]
    _record(
        dict(ids=ids, slots=slots, blocks=blocks, padded=padded),
        (slots, blocks, padded),
        metadata,
    )


def _packed_groups(slots, blocks, padded, assignments, experts):
    """Recover a packer's row block only when the populated buffers determine it uniquely."""
    if (
        not padded.sample_indices
        or slots.sample_indices is None
        or blocks.sample_indices is None
    ):
        return {}
    limit = padded.sample_indices[0]
    valid = slots.sample_indices[:limit]
    if (
        limit <= 0
        or len(valid) < limit
        or sorted(i for i in valid if i != assignments) != list(range(assignments))
    ):
        return {}
    matches = []
    # A live block has one expert. Last-block padding of an expert can only follow its last route.
    widths = {
        w for f in range(1, isqrt(limit) + 1) if limit % f == 0 for w in (f, limit // f)
    }
    for width in sorted(widths):
        if limit // width > len(blocks.sample_indices):
            continue
        labels = blocks.sample_indices[: limit // width]
        if any(e < 0 or e >= experts for e in labels) or tuple(sorted(labels)) != tuple(
            labels
        ):
            continue
        counts = [0] * experts
        for start in range(0, limit, width):
            group = labels[start // width]
            tile = valid[start : start + width]
            count = sum(i != assignments for i in tile)
            if (
                not count
                or any(i == assignments for i in tile[:count])
                or (
                    count < width
                    and start + width < limit
                    and labels[start // width + 1] == group
                )
            ):
                break
            counts[group] += count
        else:
            matches.append((width, counts))
    return (
        dict(
            row_block=matches[0][0],
            group_lengths=matches[0][1],
            packing_evidence="Unique block size and expert groups consistent with populated sorted slots, expert blocks and padded extent.",
        )
        if len(matches) == 1
        else {}
    )


def projection(
    m,
    n,
    k,
    experts,
    capacity,
    topk,
    x,
    w,
    out,
    a_scale,
    b_scale,
    bias,
    weights,
    slots,
    blocks,
    padded,
    weighted,
    filter_expert,
):
    if any(t is not None for t in (a_scale, b_scale, bias)) or filter_expert:
        raise NotImplementedError(
            "Quantized or filtered expert routing needs its scale or expert-map semantics"
        )
    if (
        tuple(x.shape) != (m, k)
        or tuple(w.shape) != (experts, n, k)
        or prod(out.shape[:-1]) != m * topk
        or out.shape[-1] != n
        or weights.numel() != m * topk
    ):
        raise ValueError("Expert projection input, output and route counts disagree")
    _record(
        dict(
            x=x,
            w=w,
            out=out,
            weights=weights,
            slots=slots,
            blocks=blocks,
            padded=padded,
        ),
        (out,),
        dict(
            kind="projection",
            m=m,
            n=n,
            k=k,
            experts=experts,
            assignments=m * topk,
            topk=topk,
            capacity=capacity,
            block_capacity=blocks.numel(),
            weighted=weighted,
            **_packed_groups(slots, blocks, padded, m * topk, experts),
        ),
    )
    return out


OPS = SimpleNamespace(
    _moe_C=SimpleNamespace(moe_align_block_size=align),
    vllm=SimpleNamespace(mctlassEx_fused_moe_bf16_gemm=projection),
)


def _dag(tensors, d):
    names = {key: t.root_name for key, t in tensors.items()}

    def stage(name, kind, axes, reads, writes, operations=None):
        accesses = [
            TensorAccessSpec(names[t], mode, tuple(ax), is_indirect_gather=indirect)
            for mode, operands in (("read", reads), ("write", writes))
            for t, ax, indirect in operands
        ]
        return StageNode(
            name, name, kind, tuple(axes), StageOpCounts(operations or {}), accesses
        )

    A, E, N, K = "assignment", "expert", "column", "contract"
    axes = [
        AxisSpec(A, d["assignments"], AxisRole.PARALLEL),
        AxisSpec(E, d["experts"], AxisRole.EXPERT),
    ]
    if d["kind"] == "align":
        stages = [
            stage(
                "count_routes",
                StageKind.REDUCTION_LOOP,
                [A, E],
                [("ids", [A], False)],
                [],
            ),
            stage(
                "prefix_padded_counts",
                StageKind.PREFIX_SCAN,
                [E],
                [],
                [("padded", [], False)],
            ),
            stage(
                "pack_route_indices",
                StageKind.GATHER_SCATTER,
                [A],
                [("ids", [A], False)],
                [("slots", [A], True), ("blocks", [A], True)],
            ),
        ]
        edges = [
            TensorEdge(
                "counts",
                "count_routes",
                "prefix_padded_counts",
                (E,),
                DType.INT32,
                allowed_residences=(ResidencePolicy.MATERIALIZE_GLOBAL,),
            ),
            TensorEdge(
                "starts",
                "prefix_padded_counts",
                "pack_route_indices",
                (E,),
                DType.INT32,
            ),
        ]
    else:
        axes.extend(
            [
                AxisSpec(N, d["n"], AxisRole.PARALLEL),
                AxisSpec(K, d["k"], AxisRole.REDUCTION, grid_parallel=False),
            ]
        )
        stages = [
            stage(
                "decode_packed_rows",
                StageKind.GATHER_SCATTER,
                [A],
                [("slots", [A], False), ("blocks", [A], False), ("padded", [], False)],
                [],
            ),
            stage(
                "gathered_expert_dot",
                StageKind.MMA_LOOP,
                [A, N, K],
                [("x", [A, K], True), ("w", [E, N, K], True)],
                [],
                {"mma_bf16": 2},
            ),
            stage(
                "scatter_result",
                StageKind.GATHER_SCATTER,
                [A, N],
                [("weights", [A], True)] if d["weighted"] else [],
                [("out", [A, N], True)],
                {"valu_f32": 1} if d["weighted"] else {},
            ),
        ]
        edges = [
            TensorEdge(
                "row_expert_address",
                "decode_packed_rows",
                "gathered_expert_dot",
                (A,),
                DType.INT32,
            ),
            TensorEdge(
                "accumulator",
                "gathered_expert_dot",
                "scatter_result",
                (A, N),
                DType.FP32,
            ),
        ]
    return AlgorithmicDAG(
        d["kind"],
        d["kind"],
        "Packed expert assignment and its destination updates",
        axes,
        stages,
        edges,
    )


def build_spec(
    fn,
    ctx,
    result,
    *,
    domain,
    execution_mode,
    numerical_contract=None,
    op_id=None,
    name=None,
):
    tensors, outputs, details = ctx.routed_call
    returned = result if isinstance(result, (list, tuple)) else (result,)
    if (
        ctx.ops
        or len(outputs) != len(returned)
        or any(v is not w for v, w in zip(outputs, returned))
    ):
        raise NotImplementedError(
            "Mixed graphs containing routed dispatcher calls require explicit data dependencies"
        )

    def descriptor(t):
        return {
            "name": t.root_name,
            "shape": list(t.shape),
            "strides": list(t.strides),
            "dtype": t.dtype.value,
        }

    inputs = [descriptor(t) for t in tensors.values()]
    dests = [
        {
            **descriptor(t),
            "name": "out" if len(outputs) == 1 else f"out_{i}",
            "aliases_input": t.root_name,
            "relative_storage_offset_bytes": t.offset_bytes,
            "producer_primitive": 0,
        }
        for i, t in enumerate(outputs)
    ]
    dag = _dag(tensors, details)
    dt = DType.INT32 if details["kind"] == "align" else DType.BF16
    precision = NumericalContract(
        min_mul_dtype=dt, min_acc_dtype=DType.INT32 if dt == DType.INT32 else DType.FP32
    )
    return KernelSpec(
        op_id or fn.__name__,
        name or fn.__name__,
        domain,
        Difficulty.COMPLEX,
        fn.__name__,
        dag.description,
        list(ctx.root_tensors.values()),
        [dag],
        numerical_contract or precision,
        execution_mode=execution_mode,
        tags={
            "routed_experts": details,
            "view_only": False,
            "communication_groups": [],
            "queried_default_group": False,
            "input_contracts": inputs,
            "output_contracts": dests,
            "primitive_contracts": [
                {
                    "id": 0,
                    "op": details["kind"],
                    "input_producers": [None] * len(inputs),
                    "output_dtypes": [t.dtype.value for t in outputs],
                    "mutates": [t.root_name for t in outputs],
                }
            ],
        },
    )
