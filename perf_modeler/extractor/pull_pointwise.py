"""Output-driven pull-mode pointwise and indirect gather fusion DAG extractor."""

import math
from typing import Dict, List, Optional, Tuple

from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    AxisSpec,
    StageNode,
    StageOpCounts,
    TensorAccessSpec,
    TensorContract,
)
from ..schemas.types import AxisRole, MovementEngine, ReductionPolicy, StageKind

DAG_ID = "output_fused_pointwise"


def _root_slice_bytes(t) -> float:
    """Upper-bound unique physical bytes read from a root tensor slice."""
    return float(t.numel() * t.dtype.bytes_exact)


def _has_upstream_gather(tensor, op_by_id) -> bool:
    """Return True if any producer on the backward chain of tensor is an indirect gather."""
    stack = [tensor]
    seen = set()
    while stack:
        cur = stack.pop()
        if cur.name in seen:
            continue
        seen.add(cur.name)
        pid = cur.producer_op_id
        if pid is None or pid not in op_by_id:
            continue
        op = op_by_id[pid]
        if op.op_type == "gather":
            return True
        stack.extend(op.inputs)
    return False


def _trace_output_group(
    ctx,
    outs,
    all_contracts: Dict[str, TensorContract],
) -> dict:
    """Trace backward from one identical-shape output group through pure parallel ops."""
    op_by_id = {op.op_id: op for op in ctx.ops}
    weights: Dict[str, float] = {t.name: 1.0 for t in outs}
    seen_ops: Dict[int, float] = {}
    gather_index_tensors = set()

    queue = list(outs)
    visited_tensors = set()
    while queue:
        cur = queue.pop(0)
        w = weights.get(cur.name, 1.0)
        if (cur.name, round(w, 6)) in visited_tensors:
            continue
        visited_tensors.add((cur.name, round(w, 6)))
        pid = cur.producer_op_id
        if pid is None or pid not in op_by_id:
            continue
        op = op_by_id[pid]
        prev_w = seen_ops.get(pid, 0.0)
        if w > prev_w:
            seen_ops[pid] = w
        out_numel = max(1, op.outputs[0].numel()) if op.outputs else max(1, cur.numel())
        if op.op_type == "cat":
            for inp in op.inputs:
                sub_w = w * (inp.numel() / float(out_numel))
                weights[inp.name] = max(weights.get(inp.name, 0.0), sub_w)
                queue.append(inp)
        elif op.op_type == "gather":
            table_t, idx_t = op.inputs[0], op.inputs[1]
            gather_index_tensors.add(idx_t.name)
            weights[table_t.name] = max(weights.get(table_t.name, 0.0), w)
            weights[idx_t.name] = max(weights.get(idx_t.name, 0.0), w)
            queue.append(table_t)
            queue.append(idx_t)
        else:
            for inp in op.inputs:
                weights[inp.name] = max(weights.get(inp.name, 0.0), w)
                queue.append(inp)

    # Mark all upstream tensors feeding any gather index chain so root loads stay scalar-width
    idx_stack = [t for op in ctx.ops if op.op_type == "gather" for t in op.inputs[1:2]]
    while idx_stack:
        cur = idx_stack.pop()
        gather_index_tensors.add(cur.name)
        pid = cur.producer_op_id
        if pid is not None and pid in op_by_id:
            up_op = op_by_id[pid]
            if up_op.op_type in {"pointwise", "cat"}:
                for inp in up_op.inputs:
                    if inp.name not in gather_index_tensors:
                        idx_stack.append(inp)

    op_counts: Dict[str, float] = {}
    root_loads: Dict[Tuple[str, int, Tuple[int, ...], int], dict] = {}
    gather_hops = 0
    gather_tables: Dict[str, float] = {}
    group_out_elems = sum(o.numel() for o in outs)

    # Track per-element op counts and root loads across reachable ops
    out_shape = tuple(outs[0].shape)
    for pid in sorted(seen_ops):
        op = op_by_id[pid]
        w = seen_ops[pid]
        if op.op_type == "cat":
            op_counts["ialu_u32"] = op_counts.get("ialu_u32", 0.0) + 2.0 * w
        elif op.op_type == "gather":
            gather_hops = max(gather_hops, 1)
            table_t, idx_t = op.inputs[0], op.inputs[1]
            op_counts["ialu_u32"] = op_counts.get("ialu_u32", 0.0) + 4.0 * w
            if _has_upstream_gather(idx_t, op_by_id):
                gather_hops = max(gather_hops, 2)
            # Estimate distinct table bytes touched using index row count, bounded by elements pulled by this group
            row_cols = max(1, table_t.numel() // max(1, table_t.shape[0]))
            idx_rows = idx_t.numel()
            full_table_b = float(table_t.numel() * table_t.dtype.bytes_exact)
            touched_b = min(
                full_table_b,
                float(idx_rows * row_cols * table_t.dtype.bytes_exact),
                float(group_out_elems * table_t.dtype.bytes_exact),
            )
            gather_tables[table_t.root_name] = min(
                full_table_b,
                gather_tables.get(table_t.root_name, 0.0) + touched_b,
            )
        else:
            for u, c in (op.attrs.get("op_counts") or {}).items():
                op_counts[u] = op_counts.get(u, 0.0) + float(c) * w

        for inp_pos, inp in enumerate(op.inputs):
            if inp.producer_op_id is not None:
                continue
            if inp.root_name not in all_contracts:
                continue
            eb = int(max(1, round(inp.dtype.bytes_exact)))
            is_table = op.op_type == "gather" and inp_pos == 0
            # Broadcast / single-element or index inputs loaded uniformly per wave
            is_bcast = (
                inp.numel() == 1
                or (len(inp.strides) == len(out_shape) and any(d > 1 and s == 0 for d, s in zip(inp.shape, inp.strides)))
                or (inp.ndim < len(out_shape))
                or (op.op_type == "gather" and inp_pos == 1)
                or (inp.name in gather_index_tensors)
            )
            contig = bool(inp.strides and inp.strides[-1] == 1) and not is_bcast
            weight = w * inp.numel() / op.outputs[0].numel() if op.op_type == "cat" and op.outputs[0].numel() else w
            key = (inp.root_name, int(inp.offset_bytes), tuple(inp.shape), int(is_table))
            if key not in root_loads:
                # For multi-output identical-shape groups (e.g. cos/sin), one load of table slice serves all
                root_loads[key] = {
                    "root_name": inp.root_name,
                    "elem_bytes": eb,
                    "coalesced": contig,
                    "is_bcast": is_bcast,
                    "is_table": is_table,
                    "unique_bytes": (
                        gather_tables[inp.root_name]
                        if is_table
                        else _root_slice_bytes(inp)
                    ),
                    "weight": weight,
                }
            else:
                root_loads[key]["weight"] = max(root_loads[key]["weight"], weight)

    # Account for implicit widening / narrowing between BF16 inputs and FP32 arithmetic
    has_fp32_compute = any(op_counts.get(u, 0.0) > 0 for u in ("vfma_f32", "valu_f32", "sfu_exp2", "sfu_rcp", "sfu_tanh", "sfu_trig"))
    if has_fp32_compute and not op_counts.get("cvt"):
        n_narrow_in = sum(1 for v in root_loads.values() if v["elem_bytes"] <= 2)
        n_narrow_out = sum(1 for o in outs if o.dtype.bytes_exact <= 2)
        if n_narrow_in or n_narrow_out:
            op_counts["cvt"] = float(n_narrow_in + n_narrow_out)

    # Topological SSA peak live 32-bit words per lane
    reachable = sorted(seen_ops)
    last_use: Dict[str, int] = {}
    for pos, pid in enumerate(reachable):
        op = op_by_id[pid]
        for inp in op.inputs:
            last_use[inp.name] = pos
    for o in outs:
        last_use[o.name] = len(reachable)

    live_tensors: Dict[str, int] = {}
    peak_words = 0
    for r_key, info in root_loads.items():
        if not info["is_bcast"]:
            peak_words = max(peak_words, 2)
    for pos, pid in enumerate(reachable):
        op = op_by_id[pid]
        for inp in op.inputs:
            if inp.name not in live_tensors:
                w_cnt = math.ceil(inp.dtype.bytes_exact / 4.0)
                live_tensors[inp.name] = max(1, w_cnt)
        for out_t in op.outputs:
            w_cnt = math.ceil(out_t.dtype.bytes_exact / 4.0)
            live_tensors[out_t.name] = max(1, w_cnt)
        cur_words = sum(live_tensors.values())
        peak_words = max(peak_words, cur_words)
        for name in list(live_tensors):
            if last_use.get(name, -1) <= pos:
                del live_tensors[name]

    numel = max(1, outs[0].numel())
    out_bytes = sum(int(o.numel() * o.dtype.bytes_exact) for o in outs)
    out_elem_bytes = max((int(o.dtype.bytes_exact) for o in outs), default=2)
    min_elem_bytes = min(
        [int(o.dtype.bytes_exact) for o in outs] + [v["elem_bytes"] for v in root_loads.values()],
        default=out_elem_bytes,
    )
    dedup_total_w = sum(v["weight"] for v in root_loads.values())
    dedup_coal_w = sum(v["weight"] for v in root_loads.values() if v["coalesced"])
    coalesced_frac = (dedup_coal_w / dedup_total_w) if dedup_total_w > 0 else 1.0
    # When multiple indexed slices feed an interleaved last dim (gather + non-trivial cat),
    # adjacent lanes read disjoint rows unless every slice is aligned identically.
    if gather_hops >= 2:
        coalesced_frac = min(coalesced_frac, 0.25)

    return {
        "shape": list(out_shape),
        "numel": numel,
        "output_count": len(outs),
        "output_bytes": out_bytes,
        "out_elem_bytes": out_elem_bytes,
        "min_elem_bytes": min_elem_bytes,
        "op_counts_per_elem": op_counts,
        "root_loads": list(root_loads.values()),
        "gather_hops": gather_hops,
        "coalesced_frac": round(coalesced_frac, 4),
        "ssa_peak_live_words": max(2, min(16, peak_words)),
        "output_names": [o.root_name for o in outs],
    }


def pull_pointwise_dag(
    ctx,
    eager_stages: List[StageNode],
    eager_edges,
    final_outputs,
    all_contracts: Dict[str, TensorContract],
) -> Optional[Tuple[AlgorithmicDAG, dict]]:
    """Build an output-driven 1D/combo pull-mode pointwise+gather DAG if eligible."""
    if not ctx.ops or not eager_stages or not final_outputs:
        return None
    if len(ctx.ops) < 2 and len(final_outputs) < 2:
        return None
    if any(op.op_type not in {"pointwise", "cat", "gather"} for op in ctx.ops):
        return None
    if any(st.kind not in {StageKind.SIMT_LOOP, StageKind.GATHER_SCATTER} or st.reduction_axes for st in eager_stages):
        return None
    if any("atomic" in a.access_mode for st in eager_stages for a in st.accesses):
        return None
    if any(t.root_name not in all_contracts or t.name != t.root_name for t in final_outputs):
        return None

    # Deduplicate exact final outputs while preserving declaration order
    unique_outs = []
    seen_out_names = set()
    for out in final_outputs:
        if out.root_name not in seen_out_names:
            seen_out_names.add(out.root_name)
            unique_outs.append(out)
    # Require multi-output combo fusion, concat indexing, or indirect gather;
    # single-output pure elementwise expressions stay on fused_kernel + linear_pointwise.
    if len(unique_outs) < 2 and not any(op.op_type in {"cat", "gather"} for op in ctx.ops):
        return None

    # Group outputs with identical shape into one 1D grid; distinct shapes become horizontal combo groups
    groups_by_shape: Dict[Tuple[int, ...], list] = {}
    for out in unique_outs:
        groups_by_shape.setdefault(tuple(out.shape), []).append(out)

    groups = [_trace_output_group(ctx, outs, all_contracts) for outs in groups_by_shape.values()]
    total_numel = sum(g["numel"] for g in groups)
    if total_numel <= 0:
        return None

    # Kernel-level unique HBM read bytes deduplicated by root_name
    read_by_root: Dict[str, float] = {}
    for g in groups:
        per_root_in_group: Dict[str, float] = {}
        for ld in g["root_loads"]:
            rn = ld["root_name"]
            per_root_in_group[rn] = per_root_in_group.get(rn, 0.0) + ld["unique_bytes"]
        for rn, ub in per_root_in_group.items():
            cap = float(all_contracts[rn].logical_bytes) if rn in all_contracts else ub
            read_by_root[rn] = max(read_by_root.get(rn, 0.0), min(cap, ub))

    total_hbm_read_bytes = sum(read_by_root.values())
    total_hbm_write_bytes = float(sum(g["output_bytes"] for g in groups))

    # Build a single clean flat SIMT stage carrying combined accesses & aggregate op counts
    agg_ops: Dict[str, float] = {}
    for g in groups:
        frac = g["numel"] / float(total_numel)
        for u, c in g["op_counts_per_elem"].items():
            agg_ops[u] = agg_ops.get(u, 0.0) + c * frac

    points_axis = AxisSpec(
        "Points",
        total_numel,
        AxisRole.PARALLEL,
        tuple(sorted({min(total_numel, t) for t in (64, 128, 256, 512, 1024, 2048)})),
        grid_parallel=True,
    )
    accesses = [TensorAccessSpec(rn, "read", ("Points",)) for rn in read_by_root]
    accesses.extend(TensorAccessSpec(o.root_name, "write", ("Points",)) for o in unique_outs)

    stage = StageNode(
        stage_id="pull_fused_body",
        name="Output-driven fused pointwise/gather pull kernel",
        kind=StageKind.SIMT_LOOP,
        active_axes=("Points",),
        op_counts=StageOpCounts(agg_ops),
        accesses=accesses,
        reduction_axes=(),
        native_pointwise_loop=True,
        primitive_ids=tuple(op.op_id for op in ctx.ops),
    )

    dag = AlgorithmicDAG(
        dag_id=DAG_ID,
        name="输出驱动全融合流式核",
        description="按输出坐标反向拉取融合的全部逐元素与间接查表算子链，消除中间结果落盘与低维网格欠载",
        axes=[points_axis],
        stages=[stage],
        edges=[],
        block_threads_candidates=(128, 256, 512),
        vector_width_bytes_candidates=(4, 8, 16),
        movement_candidates=(MovementEngine.LSU_SCALAR_VEC,),
        pipeline_stages_candidates=(1,),
        wave_role_candidates=(),
        wait_policy_candidates=(),
        swizzle_candidates=(),
        group_m_candidates=(1,),
        reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE,),
        split_k_candidates=(1,),
        is_framework_baseline=False,
    )
    # Fix movement / wave / swizzle defaults cleanly
    from ..schemas.types import SwizzleMode, WaitPolicy, WaveRoleMode
    dag.wave_role_candidates = (WaveRoleMode.SAME_WAVE,)
    dag.wait_policy_candidates = (WaitPolicy.IMMEDIATE,)
    dag.swizzle_candidates = (SwizzleMode.NONE,)

    metadata = {
        "groups": groups,
        "total_numel": total_numel,
        "unique_hbm_read_bytes": total_hbm_read_bytes,
        "unique_hbm_write_bytes": total_hbm_write_bytes,
        "max_gather_hops": max((g["gather_hops"] for g in groups), default=0),
        "is_combo": len(groups) > 1,
    }
    return dag, metadata
