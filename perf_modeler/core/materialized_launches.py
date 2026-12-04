"""Search one implementation per launch while preserving materialized tensor layouts and on-chip edges."""

from collections import defaultdict
from dataclasses import replace
from math import prod

from ..schemas.types import CommOrderPolicy, ResidencePolicy, StageKind
from .stage_graph import has_row_grid_pipeline, materialize_row_grid_changes, resolve_stage_axes


_TRANSPORT = {StageKind.COLLECTIVE_COMM, StageKind.P2P_RDMA, StageKind.DMA_COPY}


def launch_partition(dag, strategy):
    """Contract on-chip edges and topologically order the resulting launches."""
    ids = [stage.stage_id for stage in dag.stages]
    parent = {name: name for name in ids}
    policies = strategy.residence_dict()

    def root(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    materialized = []
    for edge in dag.edges:
        if (edge.src_stage_id == edge.dst_stage_id or edge.src_stage_id not in parent
                or edge.dst_stage_id not in parent):
            continue
        if policies.get(edge.edge_id, edge.allowed_residences[0]) == ResidencePolicy.MATERIALIZE_GLOBAL:
            materialized.append((edge.src_stage_id, edge.dst_stage_id))
        else:
            parent[root(edge.dst_stage_id)] = root(edge.src_stage_id)
    if not materialized:
        return ()
    groups = defaultdict(list)
    for name in ids:
        groups[root(name)].append(name)
    dependencies = {name: set() for name in groups}
    for src, dst in materialized:
        dependencies[root(dst)].add(root(src))
    ordered = []
    while dependencies:
        ready = [key for key, prior in dependencies.items() if not prior]
        if not ready:
            # A contracted kernel would need an output from a later device launch.
            return ()
        for key in ready:
            ordered.append(tuple(groups[key]))
            del dependencies[key]
        for prior in dependencies.values():
            prior.difference_update(ready)
    return tuple(ordered)


def project_launch(spec, dag, members, policy):
    """Keep actual transition edges as boundary buffers on a local DAG with its own grid."""
    stage_set = set(members)
    stages = [st for st in dag.stages if st.stage_id in stage_set]
    active = {axis for st in stages for axis in st.active_axes}
    names = {a.tensor_name for st in stages for a in st.accesses}
    dims = dag.axis_map()
    stage_by_id = {s.stage_id: s for s in stages}
    edges = []
    for edge in dag.edges:
        src, dst = edge.src_stage_id in stage_set, edge.dst_stage_id in stage_set
        if not (src or dst):
            continue
        residence = policy.get(edge.edge_id, edge.allowed_residences[0])
        local = replace(edge, allowed_residences=(residence,))
        if src and not dst and edge.producer_layout is not None and not set(edge.indexed_axes).issubset(active):
            # A consumer can reshape the materialized output. Its indexing axes may
            # not exist in this producer. Preserve the physical number of bytes written.
            par, _ = resolve_stage_axes(dag, stage_by_id[edge.src_stage_id])
            extent = prod(dims[a].extent for a in edge.indexed_axes)
            local = replace(
                local,
                indexed_axes=tuple(a.name for a in par),
                elements_per_point=edge.elements_per_point * extent / prod(a.extent for a in par),
            )
        active.update(local.indexed_axes)
        edges.append(local)
    local_dag = replace(dag, axes=[a for a in dag.axes if a.name in active], stages=stages, edges=edges)
    if (dag.dag_id == "serial_row_epilogue" and len(stages) == 1
            and stages[0].primitive_ids == tuple(i["id"] for i in spec.tags["row_resident_epilogue"]["instructions"])):
        local_dag = replace(local_dag, dag_id="row_resident_epilogue")
    tags = spec.tags
    if any(s.kind in _TRANSPORT for s in stages) and any(s.kind not in _TRANSPORT for s in dag.stages):
        tags = {**tags, "active_compute_context": True}
    local_spec = replace(
        spec, tensors=[t for t in spec.tensors if t.name in names], candidate_dags=[local_dag], tags=tags,
    )
    return local_spec, local_dag


def project_strategy(point, local_dag):
    """Project an already offered schedule onto a launch, including stage-specific tiles."""
    axes = local_dag.axis_map()
    members = {s.stage_id for s in local_dag.stages}
    if len(members) == 1:
        point = point.for_stage(local_dag.stages[0].stage_id)
    tiles = tuple((a, size) for a, size in point.tile_sizes if a in axes)
    overrides = tuple((owner, binding) for owner, binding in point.stage_tile_sizes if owner in members)
    placements = tuple((e.edge_id, e.allowed_residences[0]) for e in local_dag.edges)
    return replace(point, tile_sizes=tiles, stage_tile_sizes=overrides,
                   edge_residences=placements, launch_strategies=())


def full_row_tiles(dag):
    """Map one reduction CTA to a row, including pointwise uses of its column axis."""
    reducers = [s for s in dag.stages if s.kind == StageKind.REDUCTION_LOOP]
    if len(reducers) != 1 or any(s.kind not in (StageKind.REDUCTION_LOOP, StageKind.SIMT_LOOP) for s in dag.stages):
        return ()
    reducer, = reducers
    if len(reducer.active_axes) < 2 or reducer.reduction_axes != reducer.active_axes[-1:]:
        return ()
    axes = dag.axis_map()
    outer = reducer.active_axes[:-1]
    columns = axes[reducer.active_axes[-1]].extent
    for stage in dag.stages:
        shape = tuple(axes[a].extent for a in stage.active_axes)
        if not (stage.active_axes == outer or
                (stage.active_axes[:-1] == outer and shape[-1] in (1, columns)) or shape == (columns,)):
            return ()
    return tuple((a.name, 1 if a.name in outer else a.extent) for a in dag.axes)


def serial_compute_groups(dag, strategy):
    """Only separately launched compute groups add in dependency order."""
    if len(dag.stages) < 2:
        return ()
    if (any(s.kind in _TRANSPORT for s in dag.stages)
            and (strategy.comm_order_policy != CommOrderPolicy.SERIAL or strategy.comm_pipeline_chunks != 1)):
        return ()
    return launch_partition(dag, strategy)


def bound_launches(spec, dag, strategy, groups):
    choices = dict(strategy.launch_strategies)
    for members in groups:
        local_spec, local_dag = project_launch(spec, dag, members, strategy.residence_dict())
        local = choices.get(members) or project_strategy(strategy, local_dag)
        yield members, local_spec, local_dag, local


def price_serial_launches(spec, dag, strategy, groups, profile, independent):
    """Each group uses the exact constraints and stage body used during its local search."""
    from .constraint_pruner import check_constraints_and_occupancy
    from .cost_estimator import _evaluate_launch_cost

    total = lower = 0.0
    stages = []
    launches = bound_launches(spec, dag, strategy, groups)
    for index, (_, local_spec, local_dag, local) in enumerate(launches):
        _, _, _, occupancy = check_constraints_and_occupancy(local_spec, local_dag, local, profile)
        latency, bound, rows = _evaluate_launch_cost(
            local_spec, local_dag, local, occupancy, profile,
            independent_hardware_launches=independent, serial_launch_index=index,
        )
        total += latency
        lower += bound
        stages.extend(rows)
    return round(total, 3), round(max(profile.quota.launch_overhead_graph_us, lower), 3), stages


def local_resources(spec, dag, strategy, profile, groups=None):
    from .constraint_pruner import check_constraints_and_occupancy

    by_stage = {}
    if groups is None:
        groups = [members for members, _ in strategy.launch_strategies]
    for members, local_spec, local_dag, local in bound_launches(spec, dag, strategy, groups):
        ok, code, why, occ = check_constraints_and_occupancy(local_spec, local_dag, local, profile)
        if not ok:
            return False, code, why, {}
        by_stage.update(dict.fromkeys(members, occ))
    return True, None, None, by_stage


def search_materialized_launches(spec, dag, full_points, profile, max_candidates, *, price_independent_launches=False):
    """Search every distinct feasible placement independently, sharing identical local searches across cuts."""
    from .constraint_pruner import check_constraints_and_occupancy
    from .cost_estimator import evaluate_strategy_cost
    from .stage_graph import is_stage_standalone_kernel
    from .strategy_generator import generate_candidate_strategies

    if not any(
        e.src_stage_id != e.dst_stage_id and ResidencePolicy.MATERIALIZE_GLOBAL in e.allowed_residences
        for e in dag.edges
    ):
        return []
    # A communication or DMA launch may overlap the compute stages on other streams.
    # The global scheduler still prices these complete alternatives and their shared resources.
    # Global communication policies remain fixed within each set of local choices.
    topologies = defaultdict(list)
    for point in full_points:
        key = (
            point.edge_residences,
            point.comm_order_policy,
            point.comm_pipeline_chunks,
            point.alloc_storage_override,
        )
        topologies[key].append(point)
    memo = {}
    combined = []
    row_pipeline = has_row_grid_pipeline(spec, dag)
    for shared_points in topologies.values():
        point = shared_points[0]
        groups = launch_partition(dag, point)
        if len(groups) < 2:
            continue
        policy = point.residence_dict()
        # The same physical launch must have the same device-body convention
        # during local tile search and when the combined strategy is compared.
        independent = price_independent_launches and all(is_stage_standalone_kernel(dag, s, point) for s in dag.stages)
        choices = []
        for members in groups:
            local_spec, local_dag = project_launch(spec, dag, members, policy)
            placements = tuple((e.edge_id, e.allowed_residences[0]) for e in local_dag.edges)
            inherited = tuple(dict.fromkeys(project_strategy(p, local_dag) for p in shared_points))
            cache_key = (
                inherited,
                members,
                placements,
                point.comm_order_policy,
                point.comm_pipeline_chunks,
                point.alloc_storage_override,
                independent,
            )
            if cache_key not in memo:
                local_dag = replace(
                    local_dag,
                    comm_order_candidates=(point.comm_order_policy,),
                    comm_chunks_candidates=(point.comm_pipeline_chunks,),
                )
                local_spec = replace(local_spec, candidate_dags=[local_dag])
                candidates = generate_candidate_strategies(
                    local_spec,
                    max_candidates,
                    wave_size=profile.quota.wave_size,
                    available_units=profile.compute.units,
                    shared_limit=profile.quota.max_shared_mem_per_block_bytes,
                    cu_count=profile.quota.cu_count,
                    matrix_programs=(profile.compute.matrix_load_issue or {}).get("arithmetic_programs"),
                )
                winner = None
                generated = [project_strategy(p, local_dag) for p in candidates]
                if (point.comm_order_policy == CommOrderPolicy.SERIAL and point.comm_pipeline_chunks == 1
                        and any(s.kind in _TRANSPORT for s in dag.stages)):
                    row = full_row_tiles(local_dag)
                    if row:
                        generated.extend(dict.fromkeys(replace(p, tile_sizes=row, stage_tile_sizes=())
                                                       for p in generated if p.split_k == 1))
                for local in dict.fromkeys([*generated, *inherited]):
                    if local.alloc_storage_override != point.alloc_storage_override:
                        continue
                    # Local retiling must still implement the requested one-launch
                    # group. A cross-grid variant belongs to a materialized topology.
                    if row_pipeline and materialize_row_grid_changes(local_dag, local) != local:
                        continue
                    ok, _, _, occ = check_constraints_and_occupancy(local_spec, local_dag, local, profile)
                    if not ok:
                        continue
                    latency, _, stages = evaluate_strategy_cost(local_spec, local_dag, local, occ, profile,
                                                               independent_hardware_launches=independent)
                    # Match the physical-work tie break used by the full graph search.
                    rank = (latency, round(sum(s.mem_net_us + s.comp_net_us for s in stages), 3))
                    if winner is None or rank < winner[0]:
                        winner = (rank, local)
                memo[cache_key] = winner
            winner = memo[cache_key]
            if winner is None:
                break
            choices.append((members, winner[1]))
        if len(choices) == len(groups):
            combined.append(replace(point, stage_tile_sizes=(), launch_strategies=tuple(choices)))
    return combined
