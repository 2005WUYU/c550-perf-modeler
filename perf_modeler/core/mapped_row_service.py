"""CTA-owned map/reduction service for a fused row with one or more cooperating waves."""
from collections import Counter
from dataclasses import replace
from math import ceil, log2, prod

from ..schemas.types import DType, MovementEngine, ResidencePolicy, StageKind
from .matrix_issue import _load_rate
from .row_reduction import shared_handoff_observation


def row_epilogue_service(program, strategy, occupancy, profile, panel=None):
    """Critical path of one CTA that holds a row and broadcasts a reduction result."""
    wave = profile.quota.wave_size
    threads = strategy.block_threads
    row_tile = strategy.tile_dict().get("rows", 1)
    width = program["columns"]
    panel = min(panel or width, width)
    full, tail = divmod(width, panel)
    pieces = [(panel, full)] + ([(tail, 1)] if tail else [])
    units = profile.compute.units
    add_ticks = units["valu_f32"].true_latency_ticks
    shuffle_ticks = units["shfl"].true_latency_ticks
    reduction_ticks = (full + bool(tail) - 1) * add_ticks
    shared_bytes = 0
    shared_panels = 0
    for elements, count in pieces:
        if row_tile > 1:
            coop_lanes = min(wave, max(16, 1 << (max(1, ceil(width / 8)) - 1).bit_length()))
            active_waves = 1
            levels = (min(coop_lanes, elements) - 1).bit_length()
            threads_for_row = coop_lanes
        else:
            coop_lanes = wave
            active_waves = ceil(min(elements, threads) / wave)
            levels = (min(wave, elements) - 1).bit_length() + (active_waves - 1).bit_length()
            threads_for_row = threads
        reduction_ticks += count * ((ceil(elements / threads_for_row) - 1) * add_ticks + levels * (shuffle_ticks + add_ticks))
        if active_waves > 1:
            shared_panels += count
            shared_bytes += count * active_waves * strategy.acc_dtype.bytes_exact
    sync_us = 0.0
    if shared_panels:
        # A leader wave folds the published partials and broadcasts its scalar.
        # The other waves must wait at both shared handoffs before consuming it.
        pair, payload = shared_handoff_observation(profile, threads, occupancy.grid_blocks)
        sync_us = shared_panels * ((pair or 0.0) + 2 * (payload or 0.0))
        reduction_ticks += sync_us * profile.quota.active_clock_mhz_burst
    finish = {}
    tree_ticks = []
    for inst in program["instructions"]:
        start = max((finish[p] for p in inst["predecessors"]), default=0.0)
        if inst["reduces"]:
            work = reduction_ticks + add_ticks * (inst.get("reduction", program["reduction"]) == "mean")
            tree_ticks.append(work)
        else:
            work = sum(units[u].true_latency_ticks * n for u,n in inst["ops"].items() if u in units)
        finish[inst["id"]] = start + work
    shared_bytes *= len(tree_ticks)
    shared_traffic = 2 * shared_bytes * occupancy.grid_blocks
    handoff = shared_traffic / (1000 * profile.memory.shared_bank_free_bw_gbs)
    chain = (profile.memory.hbm_zero_load_latency_ns/1000
             + max(finish.values())/profile.quota.active_clock_mhz_burst) * occupancy.residency_waves_on_busiest_cu
    activity = profile.native_activity_envelope(threads, occupancy.grid_blocks)
    return {"primitive":program["reduction"],"rows":program["rows"],"columns":width,
            "panel_elements":panel,"panels_per_row":full + bool(tail), "reduction_ticks":sum(tree_ticks),
            "reduction_trees":len(tree_ticks),
            "shared_partial_bytes_per_cta_all_panels":shared_bytes,"shared_handoff_service_us":handoff,
            "dependent_path_us":chain,"empty_activity_observation":activity,"empty_kernel_body_us":activity["estimate_us"],
            "cta_barriers_per_row":2 * shared_panels * len(tree_ticks),"rendezvous_us_per_row":sync_us * len(tree_ticks),
            "scope":"One CTA retains each row. A leader wave merges shared partials and broadcasts the scalar."}


def fused_row_program(spec, dag, strategy, unfused):
    if unfused or dag.is_framework_baseline or not dag.edges or strategy.split_k != 1:
        return None
    if strategy.mul_dtype != DType.FP32 or strategy.acc_dtype != DType.FP32 or strategy.movement_engine != MovementEngine.LSU_SCALAR_VEC:
        return None  # This packed instruction/byte ledger describes FP32 load, arithmetic and sum.
    program = spec.tags.get("row_map_reduction")
    if not program or dag.stages[-1].kind != StageKind.REDUCTION_LOOP:
        return None
    ids = {pid for stage in dag.stages for pid in stage.primitive_ids}
    if ids != {node["id"] for node in spec.tags["primitive_contracts"]}:
        return None  # A materialized subgraph accounts only for the primitives it actually launches.
    residences = strategy.residence_dict()
    if any(residences[e.edge_id] == ResidencePolicy.MATERIALIZE_GLOBAL for e in dag.edges):
        return None
    return program


def row_ownership(stage, strategy, wave):
    tiles = strategy.for_stage(stage.stage_id).tile_dict()
    rows = prod(tiles[a] for a in stage.active_axes[:-1])
    waves = strategy.block_threads // wave
    groups = max(g for g in range(1, min(rows, waves) + 1) if waves % g == 0)
    return rows, groups, waves // groups


def register_stream_program(spec, dag, strategy, wave):
    """Identify maps that consume each element in its producing lane before advancing the input."""
    program = fused_row_program(spec, dag, strategy, False)
    if not program or strategy.block_threads < wave or strategy.block_threads % wave:
        return None
    if row_ownership(dag.stages[-1], strategy, wave)[2] != 1:
        return None  # the measured multi-wave merge has shared partials and CTA synchronization
    uses = Counter(arg for ins in program["instructions"] for arg in ins["arguments"])
    uses[program["output"]] += 1
    stages = {stage.stage_id:stage for stage in dag.stages}
    residences = strategy.residence_dict()
    for edge in dag.edges:
        policy = residences[edge.edge_id]
        if policy == ResidencePolicy.REGISTER_RETAIN:
            continue
        # Rematerialization at a single use before the row sum performs exactly
        # the same arithmetic. Multiple uses can execute the producer again.
        producer = stages[edge.src_stage_id]
        if policy != ResidencePolicy.REREAD_SOURCE or uses[f"p{producer.primitive_ids[-1]}"] != 1:
            return None
    return program


def register_stream_values(program, vector):
    """Peak expression temporaries, live operand packs and the partial sum."""
    uses = Counter(arg for ins in program["instructions"] for arg in ins["arguments"])
    uses[program["output"]] += 1
    live = set()
    peak = 0
    for ins in program["instructions"]:
        live.add(ins["result"])
        peak = max(peak, len(live))
        for arg in ins["arguments"]:
            uses[arg] -= 1
            if uses[arg] == 0:
                live.discard(arg)
    return vector * len(program["inputs"]) + peak + 1


def settle_register_stream(stages, physical, dispatch, occ):
    """Assign one fused kernel's services to the row owner, preserving original primitive IDs."""
    physical["scope"] = "Same lane evaluates and consumes the map in FP32, advancing one input pack at a time. No shared handoff."
    physical["joint_register_stream"] = True
    physical["generic_stages_comparison"] = [
        {"stage":s.stage_id, "memory_us":s.mem_net_us, "compute_us":s.comp_net_us,
         "spill_us":s.spill_penalty_us, "old_ledger_us":s.stage_total_us}
        for s in stages]
    body = physical["empty_kernel_body_us"] + physical["in_kernel_service_us"]
    physical["body_us"] = body
    normalized = []
    for index, stage in enumerate(stages):
        owns_row = index == len(stages) - 1
        launch = dispatch if index == 0 else 0.0
        normalized.append(replace(
            stage, hbm_bytes=physical["read_bytes"] + physical["write_bytes"] if owns_row else 0.0,
            smem_bytes=0.0, spill_bytes=0.0, l2_bytes=0.0, l2_hit_ratio=0.0,
            mem_net_us=round(max(physical["memory_service_us"],physical["issue_service_us"]),3) if owns_row else 0.0,
            comp_net_us=round(physical["compute_service_us"],3) if owns_row else 0.0,
            effective_hbm_bw_gbs=physical["effective_bw_gbs"] if owns_row else 0.0,
            arithmetic_intensity_flop_per_byte=(sum(s.logical_flops for s in stages)/
                   (physical["read_bytes"] + physical["write_bytes"]) if owns_row else 0.0),
            spill_penalty_us=0.0, pipe_fill_drain_us=0.0, launch_sync_us=launch,
            stage_total_us=round(launch + (body if owns_row else 0.0),3),
            grid_blocks=physical["grid_blocks"], active_compute_units=occ.active_cu_count,
            wave_reduction=physical if owns_row else None))
    return normalized


def cooperative_row_service(program, stage, strategy, occ, profile):
    wave = profile.quota.wave_size
    threads = strategy.block_threads
    tiles = strategy.for_stage(stage.stage_id).tile_dict()
    row_tile, groups, waves_per_row = row_ownership(stage, strategy, wave)
    rows, cols = program["rows"], program["columns"]
    panel = min(tiles[stage.active_axes[-1]], cols)
    vector = max(1, strategy.vector_width_bytes // 4)
    inputs = len(program["inputs"])
    full, remainder = divmod(cols, panel)
    per_input = Counter()
    map_wave_slots = 0
    lane_depth = 0
    live_values = 0
    # A full lane vector has 4B alignment. Each panel tail uses one scalar
    # wave. Different source operands reuse the same ownership, never a read.
    for width, count in ((panel, full), (remainder, int(remainder > 0))):
        if not count:
            continue
        packs, tail = divmod(width, vector)
        packed_waves = ceil(packs / wave)
        per_input[vector * 4] += count * rows * packed_waves
        per_input[4] += count * rows * bool(tail)
        map_wave_slots += count * rows * (packed_waves * vector + bool(tail))
        lane_depth += count * (ceil(packs / (wave * waves_per_row)) * vector + bool(tail))
        live_values = max(live_values, min(packs, wave * waves_per_row) * vector, tail)
    reads = {w: v * inputs for w,v in per_input.items() if v}
    levels = int(log2(wave))
    trees = rows * waves_per_row
    mean = program["primitive"] == "mean"
    work = {"valu_f32":wave * (map_wave_slots * (len(program["instructions"])+1)
                              + trees * levels + rows * (waves_per_row - 1 + mean)),
            "shfl":wave * trees * levels}
    fraction = occ.active_cu_count / profile.quota.cu_count
    units = profile.compute.units
    compute = max(count/(units[u].peak_rate_tops_burst * fraction * 1e6) for u,count in work.items())
    active_rows = min(rows, occ.active_cu_count * occ.active_waves_per_cu / waves_per_row)
    rates = (profile.compute.matrix_load_issue or {}).get("requests_per_us",{}).get("ldg",{})
    issue = 0.0
    for size,count in reads.items():
        if str(size) in rates:
            rate,_ = _load_rate(rates[str(size)], active_rows * waves_per_row / occ.active_cu_count)
            issue += count / (rate * fraction)
    mem = profile.memory
    inflight = active_rows * live_values * 4 * inputs
    packed_bytes = ((panel//vector*vector)*full + (remainder//vector*vector)) / cols if vector > 1 else 0
    packed_fraction = packed_bytes * min(1,(vector-1)/3)
    peak = 1/(packed_fraction/mem.hbm_peak_bw_1r1w_vec4_gbs + (1-packed_fraction)/mem.hbm_peak_bw_1r1w_scalar_gbs)
    bw = peak * inflight / (inflight + mem.littles_law_half_sat_bytes)
    traffic = rows*cols*inputs*4 + rows*4
    transfer = traffic / (1000*bw)
    ticks = ((program["map_depth"] + lane_depth + levels + waves_per_row - 1 + mean) * units["valu_f32"].true_latency_ticks
             + levels * units["shfl"].true_latency_ticks)
    row_batches = ceil(min(row_tile,rows)/groups)
    chain = (mem.hbm_zero_load_latency_ns/1000 + ticks/profile.quota.active_clock_mhz_burst) * row_batches * occ.residency_waves_on_busiest_cu
    envelope = profile.native_activity_envelope(threads,occ.grid_blocks)
    return {"primitive":program["primitive"],"map_program":program,"rows":rows,"columns":cols,
            "grid_blocks":occ.grid_blocks,"rows_per_cta":row_tile,"row_groups":groups,"waves_per_row":waves_per_row,
            "panel_elements":panel,"vector_elements":vector,"map_dependency_levels":program["map_depth"],
            "source_load_requests_by_lane_bytes":reads,"wave_load_requests":sum(reads.values()),"wave_store_requests":rows,
            "per_operand_wave_reads_by_lane_bytes":{w:n for w,n in per_input.items() if n},
            "shuffle_steps_per_row":levels*waves_per_row,"cta_barriers_per_row_batch":2 if waves_per_row>1 else 0,
            "read_bytes":rows*cols*inputs*4,"write_bytes":rows*4,"issued_lane_slots_by_unit":work,
            "memory_service_us":transfer,"issue_service_us":issue,"compute_service_us":compute,"dependent_path_us":chain,
            "empty_activity_observation":envelope,"empty_kernel_body_us":envelope["estimate_us"],
            "in_kernel_service_us":max(transfer,issue,compute,chain),"effective_bw_gbs":bw,
            "scope":"CTA consumes packed input panels. Shared-edge traffic and intra-CTA synchronization remain in existing fused-stage service."}
