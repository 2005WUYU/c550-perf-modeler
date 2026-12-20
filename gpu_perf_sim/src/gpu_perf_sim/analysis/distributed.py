"""Target-independent ownership mismatch and logical collective communication analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Mapping, Optional, Set, Tuple

from gpu_perf_sim.spec import (
    AxisRef,
    Collective,
    FloorDivIndex,
    Fold,
    IndexExpr,
    LetBinding,
    LinearIndex,
    Load,
    ModIndex,
    Scan,
    StoreOutput,
    TensorView,
    Update,
    WorkloadBinding,
    WorkloadSpec,
    index_referenced_axes,
    walk_ast_scoped,
)

MismatchKind = Literal[
    "partial_reduction_unreduced",
    "sharding_axis_conflict",
    "replicated_target_from_sharded_source",
]


@dataclass(frozen=True)
class OwnershipMismatch:
    """Logical tensor ownership mismatch requiring collective redistribution or reduction."""

    stmt_index: int
    target_name: str
    mesh_axis: str
    mismatch_kind: MismatchKind
    implied_collectives: Tuple[str, ...]
    detail: str


@dataclass(frozen=True)
class CollectiveAnalysis:
    """Target-independent communication geometry and logical volume for a Collective."""

    stmt_index: int
    op: str
    mesh_axis: Optional[str]
    group_size: int
    input_tensor: str
    output_tensor: str
    input_base: str
    output_base: str
    logical_input_bits_per_rank: int
    logical_output_bits_per_rank: int
    payload_bytes_per_rank: float
    algorithmic_volume_factor: float
    algorithmic_wire_bytes_per_rank: float
    remote_peer_fraction: float
    destination_skew_ratio: float
    requires_external_visibility: bool
    finegrained_space_satisfied: bool
    direction: str = ""


def _primary_axis_of_index(idx: IndexExpr) -> Optional[str]:
    if isinstance(idx, AxisRef):
        return idx.name
    if isinstance(idx, LinearIndex):
        nz = [(a, c) for a, c in idx.terms if c != 0]
        if len(nz) == 1:
            return nz[0][0]
        return None
    if isinstance(idx, (FloorDivIndex, ModIndex)):
        axes = index_referenced_axes(idx.expr)
        if len(axes) == 1:
            return next(iter(axes))
    return None


def _tensor_shard_factor(tv: TensorView, spec: WorkloadSpec) -> int:
    if not tv.ownership.sharding:
        return 1
    factor = 1
    for m_ax in tv.ownership.sharding:
        if m_ax is not None:
            factor *= spec.mesh.axis_size(m_ax)
    return factor


def _group_size_for_collective(stmt: Collective, spec: WorkloadSpec) -> int:
    if stmt.op == "host_transfer":
        return 1
    if stmt.mesh_axis is not None:
        return spec.mesh.axis_size(stmt.mesh_axis)
    if stmt.op in ("p2p", "rdma_transfer"):
        return 2
    return 1


def _algorithmic_factor(op: str, group_size: int) -> float:
    if op == "host_transfer":
        return 1.0
    if group_size <= 1:
        return 0.0
    w = float(group_size)
    if op == "allreduce":
        return 2.0 * (w - 1.0) / w
    if op in ("allgather", "reducescatter", "alltoall"):
        return (w - 1.0) / w
    if op in ("broadcast", "p2p", "rdma_transfer"):
        return 1.0
    return 1.0


def _incidence_stats(
    incidence: Mapping[int, Tuple[int, ...]],
    group_size: int,
) -> Tuple[float, float]:
    """Compute (remote_peer_fraction, destination_skew_ratio) from destination incidence."""
    if group_size <= 1 or not incidence:
        return 0.0, 1.0

    dest_counts = [0] * group_size
    total_assignments = 0
    remote_assignments = 0

    sorted_tokens = sorted(incidence.keys())
    n_tokens = len(sorted_tokens)
    tokens_per_rank = max(1, (n_tokens + group_size - 1) // group_size)

    for pos, tok_id in enumerate(sorted_tokens):
        src_rank = min(group_size - 1, pos // tokens_per_rank)
        for dst in incidence[tok_id]:
            dst_rank = dst % group_size
            dest_counts[dst_rank] += 1
            total_assignments += 1
            if dst_rank != src_rank:
                remote_assignments += 1

    if total_assignments == 0:
        return 0.0, 1.0
    remote_frac = float(remote_assignments) / float(total_assignments)
    mean_load = float(total_assignments) / float(group_size)
    max_load = float(max(dest_counts))
    skew = (max_load / mean_load) if mean_load > 0.0 else 1.0
    return remote_frac, skew


def analyze_collective(
    stmt_index: int,
    stmt: Collective,
    spec: WorkloadSpec,
    tensor_map: Mapping[str, TensorView],
    binding: Optional[WorkloadBinding] = None,
) -> CollectiveAnalysis:
    """Analyze logical volume, algorithmic factor, and incidence skew for a Collective."""
    group_size = _group_size_for_collective(stmt, spec)
    in_tv = tensor_map[stmt.input_ref]
    out_tv = tensor_map[stmt.output_ref]

    in_bits_local = in_tv.logical_bits() // _tensor_shard_factor(in_tv, spec)
    out_bits_local = out_tv.logical_bits() // _tensor_shard_factor(out_tv, spec)

    if stmt.payload_bytes is not None:
        payload_bytes = float(stmt.payload_bytes)
    else:
        payload_bytes = float(max(in_bits_local, out_bits_local)) / 8.0

    alg_factor = _algorithmic_factor(stmt.op, group_size)

    if stmt.op == "host_transfer":
        remote_frac = 1.0
        skew_ratio = 1.0
        direction = stmt.direction or "h2d"
    elif group_size <= 1:
        remote_frac = 0.0
        skew_ratio = 1.0
        direction = stmt.direction or ""
    elif (
        stmt.op == "alltoall"
        and binding is not None
        and binding.token_destination_incidence is not None
    ):
        remote_frac, skew_ratio = _incidence_stats(
            binding.token_destination_incidence, group_size
        )
        direction = stmt.direction or ""
    elif stmt.op == "alltoall":
        remote_frac = float(group_size - 1) / float(group_size)
        skew_ratio = 1.0
        direction = stmt.direction or ""
    else:
        remote_frac = 1.0
        skew_ratio = 1.0
        direction = stmt.direction or ""

    wire_bytes = payload_bytes * (remote_frac if stmt.op == "alltoall" else alg_factor)
    ext_vis = bool(spec.numerics.consistency.external_polling_visibility and group_size > 1)
    fg_ok = (
        (
            in_tv.required_space == "device_finegrained"
            or out_tv.required_space == "device_finegrained"
        )
        if ext_vis
        else True
    )

    return CollectiveAnalysis(
        stmt_index=stmt_index,
        op=stmt.op,
        mesh_axis=stmt.mesh_axis,
        group_size=group_size,
        input_tensor=stmt.input_ref,
        output_tensor=stmt.output_ref,
        input_base=in_tv.base or in_tv.name,
        output_base=out_tv.base or out_tv.name,
        logical_input_bits_per_rank=in_bits_local,
        logical_output_bits_per_rank=out_bits_local,
        payload_bytes_per_rank=payload_bytes,
        algorithmic_volume_factor=alg_factor,
        algorithmic_wire_bytes_per_rank=wire_bytes,
        remote_peer_fraction=remote_frac,
        destination_skew_ratio=skew_ratio,
        requires_external_visibility=ext_vis,
        finegrained_space_satisfied=fg_ok,
        direction=direction,
    )


def analyze_ownership_mismatches(spec: WorkloadSpec) -> Tuple[OwnershipMismatch, ...]:
    """Detect logical ownership mismatches between read tensors, reductions, and write targets."""
    if not spec.mesh.axes:
        return ()

    tensor_map: Dict[str, TensorView] = {t.name: t for t in spec.tensors}
    mesh_order = {m_name: pos for pos, (m_name, _) in enumerate(spec.mesh.axes)}
    mismatches: List[OwnershipMismatch] = []

    # Track let-binding sharding state: var_name -> (axis_sharding, unreduced_mesh_axes)
    var_axis_sharding: Dict[str, Dict[str, str]] = {}
    var_partial_mesh_axes: Dict[str, Tuple[str, ...]] = {}

    for stmt_idx, stmt in enumerate(spec.body):
        if isinstance(stmt, Collective):
            continue

        target_name = (
            stmt.name
            if isinstance(stmt, LetBinding)
            else (stmt.tensor if isinstance(stmt, StoreOutput) else stmt.target)
        )

        # Map iteration axis -> ordered list of mesh axes sharding it across read sites
        iter_axis_mesh_axes: Dict[str, List[str]] = {}
        reduced_axes: Set[str] = set()
        inherited_partial: List[str] = []

        for node, _ in walk_ast_scoped(stmt.expr, initial_axes=stmt.domain.axes):
            if isinstance(node, Load):
                tv = tensor_map[node.tensor]
                if not tv.ownership.sharding:
                    continue
                for dim, m_ax in enumerate(tv.ownership.sharding):
                    if m_ax is None:
                        continue
                    it_ax = _primary_axis_of_index(node.indices[dim])
                    if it_ax is not None:
                        cur_list = iter_axis_mesh_axes.setdefault(it_ax, [])
                        if m_ax not in cur_list:
                            cur_list.append(m_ax)
            elif isinstance(node, Fold):
                reduced_axes.update(node.axes)
            elif isinstance(node, Scan):
                reduced_axes.add(node.axis)
            else:
                from gpu_perf_sim.spec import StateAt, Var

                ref_v: Optional[str] = None
                ref_indices: Tuple[IndexExpr, ...] = ()
                if isinstance(node, Var):
                    ref_v = node.name
                    ref_indices = node.indices
                elif isinstance(node, StateAt):
                    ref_v = node.scan_ref
                    ref_indices = node.indices
                if ref_v is not None:
                    for pm in var_partial_mesh_axes.get(ref_v, ()):
                        if pm not in inherited_partial:
                            inherited_partial.append(pm)
                    v_sharding = var_axis_sharding.get(ref_v, {})
                    # Propagate sharding from LetBinding domain axes
                    for idx_pos, idx_e in enumerate(ref_indices):
                        it_ax = _primary_axis_of_index(idx_e)
                        if it_ax is not None and it_ax in v_sharding:
                            m_ax = v_sharding[it_ax]
                            cur_list = iter_axis_mesh_axes.setdefault(it_ax, [])
                            if m_ax not in cur_list:
                                cur_list.append(m_ax)

        # 1. Conflicting sharding on the same iteration axis
        for it_ax, m_list in iter_axis_mesh_axes.items():
            if len(m_list) > 1:
                ordered_m = sorted(m_list, key=lambda m: mesh_order[m])
                mismatches.append(
                    OwnershipMismatch(
                        stmt_index=stmt_idx,
                        target_name=target_name,
                        mesh_axis=ordered_m[0],
                        mismatch_kind="sharding_axis_conflict",
                        implied_collectives=("alltoall", "allgather"),
                        detail=(
                            f"Iteration axis collided across distinct mesh sharding axes "
                            f"{tuple(ordered_m)}"
                        ),
                    )
                )

        # Determine partial (reduced-over-sharded-axis) mesh axes
        partial_mesh: List[str] = list(inherited_partial)
        for r_ax in reduced_axes:
            for m_ax in iter_axis_mesh_axes.get(r_ax, ()):
                if m_ax not in partial_mesh:
                    partial_mesh.append(m_ax)
        partial_mesh.sort(key=lambda m: mesh_order[m])

        if isinstance(stmt, LetBinding):
            dom_sharding: Dict[str, str] = {}
            for d_ax in stmt.domain.axes:
                m_list = iter_axis_mesh_axes.get(d_ax, [])
                if m_list:
                    dom_sharding[d_ax] = m_list[0]
            var_axis_sharding[stmt.name] = dom_sharding
            var_partial_mesh_axes[stmt.name] = tuple(partial_mesh)
            continue

        # StoreOutput or Update: compare against target tensor ownership
        out_tv = tensor_map[stmt.tensor if isinstance(stmt, StoreOutput) else stmt.target]
        out_indices = stmt.indices
        out_dim_mesh: Dict[str, str] = {}
        if out_tv.ownership.sharding:
            for dim, m_ax in enumerate(out_tv.ownership.sharding):
                if m_ax is not None:
                    it_ax = _primary_axis_of_index(out_indices[dim])
                    if it_ax is not None:
                        out_dim_mesh[it_ax] = m_ax

        out_replicated = set(out_tv.ownership.replicated_over)
        out_sharded_meshes = set(m for m in out_tv.ownership.sharding if m is not None)

        # 2. Partial reduction written directly to tensor claiming full replication
        for m_ax in partial_mesh:
            if m_ax in out_replicated:
                mismatches.append(
                    OwnershipMismatch(
                        stmt_index=stmt_idx,
                        target_name=target_name,
                        mesh_axis=m_ax,
                        mismatch_kind="partial_reduction_unreduced",
                        implied_collectives=("allreduce", "reducescatter"),
                        detail=(
                            f"Reduction over axis sharded on mesh axis {m_ax!r} produces partial "
                            f"values, but target tensor is declared replicated over {m_ax!r}"
                        ),
                    )
                )

        # 3. Domain axis sharded on m_ax written to target replicated (or unsharded) on m_ax
        for d_ax in stmt.domain.axes:
            for m_ax in iter_axis_mesh_axes.get(d_ax, ()):
                target_m = out_dim_mesh.get(d_ax)
                if target_m != m_ax and (m_ax in out_replicated or m_ax not in out_sharded_meshes):
                    if out_replicated or out_sharded_meshes:
                        mismatches.append(
                            OwnershipMismatch(
                                stmt_index=stmt_idx,
                                target_name=target_name,
                                mesh_axis=m_ax,
                                mismatch_kind="replicated_target_from_sharded_source",
                                implied_collectives=("allgather", "alltoall"),
                                detail=(
                                    f"Source domain axis sharded on mesh axis {m_ax!r} "
                                    f"does not match target tensor sharding"
                                ),
                            )
                        )

    return tuple(mismatches)


__all__ = [
    "MismatchKind",
    "OwnershipMismatch",
    "CollectiveAnalysis",
    "analyze_collective",
    "analyze_ownership_mismatches",
]
