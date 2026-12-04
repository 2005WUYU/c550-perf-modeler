"""Full-column input work repeated by independent output-stripe CTAs."""
from collections import defaultdict
from math import ceil, prod

from ..schemas.types import ResidencePolicy, StageKind
from .stage_graph import compute_stage_grid_blocks


def _producer_axis(edge, axis, source, axes):
    surviving = [a for a in source.active_axes if a not in (source.reduction_axes or ())]
    if not edge.producer_layout or not edge.consumer_layout:
        return axis if axis in edge.indexed_axes and axis in surviving else None
    # Permutations preserve (extent, stride). Broadcasts have no coordinate,
    # and keepdim can insert a singleton into the surviving reduction axes.
    consumed = list(zip(*edge.consumer_layout[:2]))
    if len(consumed) != len(edge.indexed_axes):
        consumed = [(n, s) for n, s in consumed if n > 1 and s]
    if len(consumed) != len(edge.indexed_axes):
        return None
    key = dict(zip(edge.indexed_axes, consumed)).get(axis)
    produced = [(n, s) for n, s in zip(*edge.producer_layout[:2]) if n > 1]
    if not key or not key[1] or key[0] != axes[axis].extent or produced.count(key) != 1:
        return None
    for domain in (surviving, source.active_axes):
        live = [a for a in domain if axes[a].extent > 1]
        if [axes[a].extent for a in live] == [n for n, _ in produced]:
            return live[produced.index(key)]


def reduction_replay_tiles(spec, dag, strategy):
    """Follow complete row inputs back to the reduction that sets the striped launch grid."""
    reducers = [s for s in dag.stages if s.kind == StageKind.REDUCTION_LOOP and s.reduction_axes]
    if len(reducers) < 2 or strategy.split_k != 1:
        return {}, {}, {}
    axes, placement = dag.axis_map(), strategy.residence_dict()
    grids = {s.stage_id: compute_stage_grid_blocks(dag, s, strategy) for s in dag.stages
             if s.kind in (StageKind.REDUCTION_LOOP, StageKind.MMA_LOOP)}
    grid = max(grids.values())
    owners = {(s.stage_id, a): strategy.for_stage(s.stage_id).tile_dict().get(a, axes[a].extent)
              for s in reducers if grids[s.stage_id] == grid for a in s.active_axes
              if a not in s.reduction_axes and axes[a].grid_parallel}
    stages = {s.stage_id: s for s in dag.stages}
    incoming = defaultdict(list)
    for edge in dag.edges:
        if edge.src_stage_id != edge.dst_stage_id:
            incoming[edge.dst_stage_id].append(edge)
    norms = {p["id"]: p["input_producers"][0] for p in spec.tags.get("primitive_contracts", ())
             if p.get("op") in {"rms_norm", "layer_norm"} and p.get("input_producers")}
    producers, rows, edges = defaultdict(dict), {}, defaultdict(dict)
    for row in reducers:
        if row.reduction_axes != row.active_axes[-1:]:
            continue
        column, = row.reduction_axes
        row_op = row.primitive_ids[0] if len(row.primitive_ids) == 1 else None
        pending, upstream, reads = [(row.stage_id, column)], set(), set()
        tile = axes[column].extent
        while pending:
            dst, axis = pending.pop()
            for edge in incoming[dst]:
                src = stages.get(edge.src_stage_id)
                # Affine operands only participate in the owned output stripe.
                if dst == row.stage_id and row_op in norms and (src is None or norms[row_op] not in src.primitive_ids):
                    continue
                reads.add((edge.edge_id, axis))
                if src is None or placement.get(edge.edge_id, edge.allowed_residences[0]) == ResidencePolicy.MATERIALIZE_GLOBAL:
                    continue
                origin = (src.stage_id, _producer_axis(edge, axis, src, axes))
                if origin[1] is not None and origin not in upstream:
                    upstream.add(origin)
                    pending.append(origin)
                    tile = min(tile, owners.get(origin, tile))
        if tile < axes[column].extent:
            rows[row.stage_id] = tile
            for domains, visits in ((producers, upstream), (edges, reads)):
                for name, axis in visits:
                    domains[name][axis] = min(domains[name].get(axis, tile), tile)
    edge_copies = {eid: prod(ceil(axes[a].extent / w) for a, w in tiles.items()) for eid, tiles in edges.items()}
    return producers, rows, edge_copies
