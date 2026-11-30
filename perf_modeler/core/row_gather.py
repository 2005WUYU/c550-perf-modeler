"""Row-addressed loads: index issue, dependent value fetch, and independent row ownership."""
from collections import Counter
from dataclasses import replace
import math

from ..schemas.types import DType, MovementEngine, ReductionPolicy, ResidencePolicy, StageKind, WaveRoleMode
from .matrix_issue import _load_rate
from .row_reduction import packed_reduction_reads


def streams_gather_into_sum(spec, dag, strategy, edge):
    """A lane may add each fetched value immediately when this is its only consumer."""
    if edge.producer_layout is None or edge.producer_layout != edge.consumer_layout:
        return False
    stages = {stage.stage_id: stage for stage in dag.stages}
    gather = stages[edge.src_stage_id]
    reduce = stages[edge.dst_stage_id]
    if (gather.kind != StageKind.GATHER_SCATTER or reduce.kind != StageKind.REDUCTION_LOOP
            or len(gather.primitive_ids) != 1 or len(reduce.primitive_ids) != 1
            or sum(e.src_stage_id == gather.stage_id for e in dag.edges) != 1):
        return False
    primitives = {p["id"]: p for p in spec.tags.get("primitive_contracts", ())}
    producer = gather.primitive_ids[0]
    consumer = primitives.get(reduce.primitive_ids[0], {})
    uses = sum(tuple(p.get("input_producers", ())).count(producer) for p in primitives.values())
    if (primitives.get(producer, {}).get("row_lookup_dim") != 0 or consumer.get("op") != "sum"
            or tuple(consumer.get("input_producers", ())) != (producer,) or uses != 1
            or any(out.get("producer_primitive") == producer for out in spec.tags.get("output_contracts", ()))):
        return False

    load_plan = strategy.for_stage(gather.stage_id)
    sum_plan = strategy.for_stage(reduce.stage_id)
    if (sum_plan.reduction_policy != ReductionPolicy.WAVE_SHUFFLE
            or load_plan.block_threads != sum_plan.block_threads
            or load_plan.vector_width_bytes != sum_plan.vector_width_bytes):
        return False
    for plan in (load_plan, sum_plan):
        if (plan.movement_engine != MovementEngine.LSU_SCALAR_VEC or plan.split_k != 1
                or plan.pipeline_stages != 1 or plan.wave_role_mode != WaveRoleMode.SAME_WAVE):
            return False

    # The reduction can rename its axis from parallel to reduction. Compare the
    # physical tile on each tensor dimension, including local launch overrides.
    axes = dag.axis_map()
    load_tile = load_plan.tile_dict()
    sum_tile = sum_plan.tile_dict()
    return (tuple(load_tile.get(a, axes[a].extent) for a in gather.active_axes)
            == tuple(sum_tile.get(a, axes[a].extent) for a in edge.indexed_axes))


def has_retained_memory_window(spec, dag, strategy, stage):
    """Decide if a held tile can increase this stage's memory work in flight."""
    residences = strategy.residence_dict()
    adjacent = [edge for edge in dag.edges if stage.stage_id in (edge.src_stage_id, edge.dst_stage_id)]
    streamed = {
        edge.edge_id for edge in adjacent
        if residences.get(edge.edge_id) in (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE)
        and streams_gather_into_sum(spec, dag, strategy, edge)
    }
    # Preserve the existing estimator for other kinds of stages. A streamed
    # gather/sum has its own window; only another edge incident on that stage
    # can contribute a genuinely retained tile.
    edges = adjacent if streamed else dag.edges
    return any(residences.get(e.edge_id) == ResidencePolicy.REGISTER_RETAIN and e.edge_id not in streamed
               for e in edges)


def row_operands(spec, stage):
    if stage.kind != StageKind.GATHER_SCATTER or len(stage.active_axes) != 2 or len(stage.primitive_ids) != 1:
        return None
    primitive = next((p for p in spec.tags.get("primitive_contracts", ()) if p["id"] == stage.primitive_ids[0]), {})
    if primitive.get("row_lookup_dim") != 0:
        return None
    tensors = spec.tensor_map()
    table = next((tensors[a.tensor_name] for a in stage.accesses if a.is_indirect_gather), None)
    index = next((tensors[a.tensor_name] for a in stage.accesses if a.access_mode == "read" and not a.is_indirect_gather), None)
    if (index is None or table is None or len(index.shape) != 1 or len(table.shape) != 2
            or index.dtype not in {DType.INT32, DType.INT64} or table.dtype != DType.FP32
            or table.physical_strides[-1] != 1 or index.physical_strides != (1,)):
        return None
    return table, index


def gather_wave_candidates(spec, dag, original, wave):
    lookups = [stage for stage in dag.stages if row_operands(spec, stage)]
    if not lookups:
        return []
    axes = lookups[0].active_axes
    if any(s.active_axes != axes or (s not in lookups and s.kind != StageKind.SIMT_LOOP) for s in dag.stages):
        return []
    columns = dag.axis_map()[axes[1]].extent
    candidates = {}
    for point in original:
        if (point.movement_engine != MovementEngine.LSU_SCALAR_VEC or point.block_threads % wave
                or any(mode != ResidencePolicy.REGISTER_RETAIN for _, mode in point.edge_residences)
                or point.split_k != 1):
            continue
        vector = max(1, point.vector_width_bytes // 4)
        # A single wave can consume an entire row without communicating with other waves.
        # Keep that minimum executable CTA alongside the existing multi-wave block sizes.
        for owners in {1, point.block_threads // wave}:
            for stripe in {columns, min(columns, vector * wave)}:
                tiles = ((axes[0], owners), (axes[1], stripe))
                candidates[replace(point, tile_sizes=tiles, block_threads=owners * wave, gather_rows_per_cta=owners)] = None
    return list(candidates)


def row_lookup_service(profile, strategy, occ, stage, table, index, independent_chain=False):
    rows, columns = index.shape[0], table.shape[-1]
    q, mem = profile.quota, profile.memory
    wave, vector = q.wave_size, max(1, strategy.vector_width_bytes // 4)
    tiles = strategy.tile_dict()
    rows_per_cta, stripe = (tiles.get(a, size) for a, size in zip(stage.active_axes, (rows, columns)))
    stripes = math.ceil(columns / stripe)
    idx_bytes = int(index.dtype.bytes_exact)
    # Different CTA column stripes may re-read the same index. Without input values
    # the number of distinct table rows lies between one and min(rows, table rows).
    min_table, max_table = columns * 4, min(rows, table.shape[0]) * columns * 4
    if strategy.gather_rows_per_cta:
        requests = Counter()
        for length, multiplicity in ((stripe, columns // stripe), (columns % stripe, 1)):
            if length:
                counts = packed_reduction_reads(rows * multiplicity, length, wave, vector)
                requests.update(counts)
        index_loads = rows * stripes
        active_waves = min(rows * stripes, occ.active_cu_count * occ.active_waves_per_cu)
        simultaneous_lanes = min(wave, max(1, stripe // vector))
        reads = dict(requests)
    else:
        # Cartesian lower bound: one uninterrupted group of vector packs per wave.
        # The compiled generic tail/alignment branches can cause extra requests.
        index_loads = 0
        for r, nr in ((rows_per_cta, rows // rows_per_cta), (rows % rows_per_cta, 1)):
            for c, nc in ((stripe, columns // stripe), (columns % stripe, 1)):
                index_loads += nr * nc * math.ceil(r * math.ceil(c / vector) / wave)
        reads = {4 * vector: index_loads}
        active_waves = min(index_loads, occ.grid_blocks * strategy.block_threads // wave,
                           occ.active_cu_count * occ.active_waves_per_cu)
        simultaneous_lanes = min(wave, math.ceil(min(stripe, columns) / vector))
    fraction = occ.active_cu_count / q.cu_count
    tables_per_wave = simultaneous_lanes * vector * 4
    inflight = max(1, active_waves * tables_per_wave)
    peak = mem.hbm_peak_bw_1r1w_vec4_gbs if vector > 1 else mem.hbm_peak_bw_1r1w_scalar_gbs
    bw = peak * min(fraction, inflight / (inflight + mem.littles_law_half_sat_bytes))
    logical_table = rows * columns * 4
    # Hardware service scenarios: all output queries reuse a single table row,
    # or each available row is first-touched. The index sequence is not an input to ranking.
    def service(first_touch):
        return (rows * idx_bytes + first_touch) / (1000 * bw) + (logical_table-first_touch) / (1000 * mem.l2_hot_read_bw_gbs * fraction)
    wave_requests = Counter(reads)
    wave_requests[idx_bytes] += index_loads
    rates = (profile.compute.matrix_load_issue or {}).get("requests_per_us", {}).get("ldg", {})
    issue = 0.0
    for width, n in wave_requests.items():
        if str(width) in rates:
            rate, _ = _load_rate(rates[str(width)], active_waves / occ.active_cu_count)
            issue += n / (rate * fraction)
    chain = (mem.hbm_zero_load_latency_ns + mem.hbm_zero_load_latency_ns) / 1000
    return {"mapping": "wave_per_row_stripe" if strategy.gather_rows_per_cta else "cartesian_vector_lower_bound",
            "rows": rows, "columns": columns, "row_tile": rows_per_cta, "column_tile": stripe,
            "logical_table_bytes": logical_table, "distinct_table_bytes_range": [min_table,max_table],
            "index_bytes": rows * idx_bytes, "index_wave_loads": index_loads, "table_wave_loads_by_lane_bytes": reads,
            "effective_active_waves": active_waves, "index_to_value_cold_chain_us": chain,
            "index_to_value_l2_chain_us": 2 * mem.l2_hit_latency_ns / 1000,
            "wave_load_issue_us": issue, "single_row_reuse_memory_service_us": service(min_table),
            "max_distinct_memory_service_us": service(max_table), "ranked_index_distribution": "unknown; maximum distinct cold rows",
            "shares_independent_index_chain": independent_chain,
            "service_us": max(0.0 if independent_chain else chain, issue, service(max_table))}
