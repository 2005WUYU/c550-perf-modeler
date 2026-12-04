"""Wave- and CTA-owned contiguous row reductions."""
from collections import Counter
from dataclasses import replace
import math

from ..schemas.types import AxisRole, DType, MovementEngine, ReductionPolicy, StageKind
from .matrix_issue import _load_rate


def row_primitive(spec, dag):
    if dag.dag_id == "wave_map_reduction":
        return spec.tags["row_map_reduction"]["primitive"]
    if len(dag.stages) != 1 or dag.edges:
        return None
    stage = dag.stages[0]
    if stage.kind != StageKind.REDUCTION_LOOP or len(stage.primitive_ids) != 1:
        return None
    primitive = next((p["op"] for p in spec.tags.get("primitive_contracts", [])
                      if p["id"] == stage.primitive_ids[0]), None)
    if primitive not in ("softmax", "sum", "mean", "argmax", "amax"):
        return None
    red = [a for a in dag.axes if a.role == AxisRole.REDUCTION]
    if len(red) != 1:
        return None
    inputs = [spec.tensor_map()[a.tensor_name] for a in stage.accesses if a.access_mode == "read"
              and a.indexed_axes and a.indexed_axes[-1] == red[0].name and not a.is_indirect_gather]
    if len(inputs) != 1:
        return None
    tensor = inputs[0]
    if not tensor.physical_strides or tensor.physical_strides[-1] != 1 or tensor.shape[-1] != red[0].extent:
        return None
    # The available native arithmetic and explicit exp/reciprocal lowering are FP32.
    # Other precision contracts continue to use their existing candidate family.
    output = DType.INT64 if primitive == "argmax" else DType.FP32
    if tensor.dtype != DType.FP32 or any(spec.tensor_map()[a.tensor_name].dtype != output for a in stage.accesses
                                         if a.access_mode == "write"):
        return None
    return primitive


def wave_row_candidates(spec, dag, original, wave, available_units=None):
    primitive = row_primitive(spec, dag)
    needed = {"shfl", "ialu_u32" if primitive in ("amax", "argmax") else "valu_f32"}
    if primitive == "softmax":
        needed.update(("sfu_exp2", "sfu_rcp"))
    if primitive is None or (available_units is not None and not needed.issubset(available_units)):
        return []
    red = next(a for a in dag.axes if a.role == AxisRole.REDUCTION)
    parallel = [a.name for a in dag.axes if a.role != AxisRole.REDUCTION]
    candidates = {}
    dtype = DType.INT64 if primitive == "argmax" else DType.FP32
    for point in original:
        if (point.movement_engine != MovementEngine.LSU_SCALAR_VEC or point.split_k != 1
                or point.acc_dtype != dtype or point.mul_dtype != dtype):
            continue
        width = point.vector_width_bytes // 4
        if width < 1:
            continue
        waves = point.block_threads // wave
        if not waves or point.block_threads % wave:
            continue
        tiles = tuple((a.name, red.extent if a == red else waves if parallel and a.name == parallel[-1] else 1) for a in dag.axes)
        candidates[replace(point, reduction_policy=ReductionPolicy.WAVE_PER_ROW, tile_sizes=tiles)] = None
    return list(candidates)


def _aligned_rows(layout, width, base_alignment_bytes):
    """Count row-start residues of an affine layout in O(rank * vector_width²)."""
    residues = Counter({0: 1})
    for extent, stride in layout:
        period = width // math.gcd(width, stride)
        full, tail = divmod(extent, period)
        offsets = {i * stride % width: full + (i < tail) for i in range(period)}
        result = Counter()
        for old, mult in residues.items():
            for offset, count in offsets.items():
                result[(old + offset) % width] += mult * count
        residues = result
    step = math.gcd(width, max(1, base_alignment_bytes // 4))
    counts = [residues[(-base) % width] for base in range(0, width, step)]
    return min(counts), max(counts)


def _requests(rows, aligned, cols, wave, vector):
    """A full aligned pack issues one vector access; partial or misaligned packs use scalar lanes."""
    full, tail = divmod(cols, wave * vector)
    vectors = full + int(tail >= vector)
    scalar_on_aligned = tail % vector
    scalars_on_unaligned = full * vector + min(vector, tail)
    result = Counter({4 * vector: aligned * vectors})
    result[4] += aligned * scalar_on_aligned + (rows - aligned) * scalars_on_unaligned
    return {width: n for width, n in result.items() if n}


def packed_reduction_reads(rows, columns, wave, vector):
    """Each wave reads whole lane vectors, then scalar lanes share one tail load."""
    packs, tail = divmod(columns, vector)
    issue = Counter({4 * vector: rows * math.ceil(packs / wave)})
    if tail:
        issue[4] += rows
    return {width: count for width, count in issue.items() if count}


def shared_handoff_observation(profile, threads, grid):
    """Paired CTA barriers and the incremental shared payload service at that geometry."""
    from .prefix_scan import barrier_pair_us, interpolate_barrier_grid

    samples = profile.transient_observations("cta_barrier_pairs", block_threads=threads)
    payload = {s["conditions"]["grid_ctas"]: [s["activity_median_us"]["shared_handoff_increment"]]
               for s in samples if "shared_handoff_increment" in s["activity_median_us"]}
    return barrier_pair_us(profile, threads, grid), interpolate_barrier_grid(payload, grid, profile.quota.cu_count)


def _stripe_output_slots(columns, tile, vector, wave):
    """Count vector-component wave instructions intersecting each output stripe."""
    slots = 0
    for start in range(0, columns, tile):
        stop = min(start + tile, columns)
        for component in range(vector):
            first_pack = (start - component + vector - 1) // vector
            last_pack = (stop - 1 - component) // vector
            if first_pack <= last_pack:
                slots += last_pack // wave - first_pack // wave + 1
    return slots


def cta_row_reduction_service(profile, strategy, occ, *, primitive, rows, columns, input_element_bytes,
                              rows_per_cta=1, affine_weight=False, affine_bias=False, sustained=False,
                              output_column_tile=None):
    """Price the register arithmetic and shared wave-partial exchange of a packed row.

    Each wave folds its own consecutive lane packs, then performs an XOR tree. For a
    multi-wave row, the consumers merge the published FP32 partials in registers.
    The caller owns source/epilogue stages, global traffic and the launch envelope.
    """
    if not rows or not columns:
        return None  # Empty reductions have no row payload to exchange.
    if primitive not in {"softmax", "layer_norm", "rms_norm", "sum", "mean"} or strategy.acc_dtype != DType.FP32:
        return None
    quota, units = profile.quota, profile.compute.units
    wave = quota.wave_size
    block_waves = math.ceil(strategy.block_threads / wave)
    row_groups = max(g for g in range(1, min(rows_per_cta, block_waves) + 1) if block_waves % g == 0)
    allocated_waves = block_waves // row_groups
    vector = max(1, int(strategy.vector_width_bytes // input_element_bytes))
    threads = min(strategy.block_threads, allocated_waves * wave)
    full, tail = divmod(columns, threads * vector)
    # A masked final vector has only its live elements. Wave zero owns the
    # longest lane carry; all waves' instructions consume chip issue capacity.
    lane_depths, tree_depths = [], []
    for offset in range(0, threads, wave):
        remaining = max(0, tail - offset * vector)
        lane_depth = full * vector + min(vector, remaining)
        if lane_depth:
            live_lanes = min(wave, threads - offset) if full else min(wave, math.ceil(remaining / vector))
            lane_depths.append(lane_depth)
            tree_depths.append((live_lanes - 1).bit_length())
    participating = len(lane_depths)
    softmax = primitive == "softmax"
    norm = primitive in {"rms_norm", "layer_norm"}
    broadcasts = softmax or norm
    trees = 2 if primitive in {"softmax", "layer_norm"} else 1
    consumers = participating if broadcasts else 1
    shared_merge = participating > 1
    # One issue count is one wave instruction, one chain count is one instruction
    # on the longest live lane's dependence path. They use different calibrations.
    issued, chain = Counter(), Counter()
    def count(unit, wave_instructions, dependent_steps):
        issued[unit] += wave_instructions
        chain[unit] += dependent_steps

    local_values, depth = sum(lane_depths), max(lane_depths)
    stripes = math.ceil(columns / output_column_tile) if output_column_tile else 1
    output_slots = (_stripe_output_slots(columns, output_column_tile, vector, wave)
                    if stripes > 1 else local_values)
    shuffle_levels, hops = sum(tree_depths), max(tree_depths)
    count("shfl", trees * shuffle_levels, trees * hops)
    count("valu_f32", trees * (shuffle_levels + consumers * (participating - 1)),
          trees * (hops + (participating - 1).bit_length()))
    # A simple max or sum can start at the first retained value. A sum of
    # squares carries a multiply-add for every value, including the first.
    plain_trees = trees - int(norm)
    count("valu_f32", plain_trees * (local_values - participating), plain_trees * (depth - 1))
    # Each output CTA computes complete statistics. Elementwise output
    # instructions issue only in waves with lanes belonging to that stripe.
    if norm:
        count("vfma_f32", local_values, depth)  # sum of squares
        if primitive == "layer_norm":
            count("valu_f32", participating + local_values, 2)  # mean, then center every value for variance
        count("vfma_f32", participating, 1)  # sumsq times 1/N plus epsilon
        count("sfu_rsqrt", participating, 1)
    elif softmax:
        # exp(x-m) uses (x-m)*log2(e) then exp2. The exponentials on a lane
        # have independent inputs. Only one feeds the head of the sum chain.
        count("valu_f32", 2 * local_values, 2)  # subtract and base conversion before sum(exp)
        count("sfu_exp2", local_values, 1)
        count("sfu_rcp", participating, 1)
    elif primitive == "mean":
        count("valu_f32", 1, 1)  # one output, multiply by the known reciprocal extent

    for unit in issued:
        issued[unit] *= stripes
    if broadcasts:
        count("valu_f32", output_slots, 1)  # normalize the owned output elements
    if norm and (affine_weight or affine_bias):
        count("vfma_f32" if affine_weight and affine_bias else "valu_f32", output_slots, 1)

    issued = {u: n for u, n in issued.items() if n}
    if not issued.keys() <= units.keys():
        return None
    work = {u: rows * n * units[u].work_per_wave_inst for u, n in issued.items()}
    fraction = occ.active_cu_count / quota.cu_count
    rate = {u: units[u].peak_rate_tops_sustained if sustained else units[u].peak_rate_tops_burst for u in work}
    issue_us = {u: n / (rate[u] * fraction * 1e6) for u, n in work.items()}
    ticks = sum(n * units[u].true_latency_ticks for u, n in chain.items() if n)
    clock = quota.active_clock_mhz_sustained if sustained else quota.active_clock_mhz_burst

    # Publish to one shared word per wave. The CTA barrier orders the stores
    # before warp-uniform reads. Each independent tree has its own scratch.
    barriers = trees if shared_merge else 0
    pair_us, payload_us = None, None
    shared_write_bytes = shared_read_bytes = 0
    if shared_merge:
        pair_us, payload_us = shared_handoff_observation(profile, strategy.block_threads, occ.grid_blocks)
        shared_write_bytes = rows * stripes * trees * participating * 4
        # Broadcast bandwidth is calibrated in bytes requested by active lanes.
        read_lanes = sum(min(wave, math.ceil(columns / vector) - i * wave)
                         for i in range(participating)) if broadcasts else 1
        shared_read_bytes = shared_write_bytes * read_lanes
    shared_us = (shared_write_bytes / profile.memory.shared_bank_free_bw_gbs
                 + shared_read_bytes / profile.memory.shared_broadcast_bw_gbs) / (1000 * fraction)
    barrier_us = (pair_us or 0.0) / 2
    sync_per_row = barriers * (barrier_us + (payload_us or 0.0))
    row_batches = math.ceil(min(rows, rows_per_cta) / row_groups)
    reuse_barriers = row_batches - 1 if shared_merge else 0
    cohorts = occ.residency_waves_on_busiest_cu
    dependent_us = ((ticks / clock + sync_per_row) * row_batches + barrier_us * reuse_barriers) * cohorts
    compute_us = max(issue_us.values(), default=0.0)
    return {
        "primitive": primitive, "rows": rows, "columns": columns, "grid_blocks": occ.grid_blocks,
        **({"column_stripes_per_row": stripes, "output_wave_slots_per_row": output_slots} if stripes > 1 else {}),
        "rows_per_cta": rows_per_cta, "row_groups": row_groups, "row_batches_per_cta": row_batches,
        "waves_per_row": participating, "vector_elements": vector, "max_active_values_per_lane": depth,
        "reduction_trees": trees, "shuffle_levels_per_tree": hops, "shuffle_steps_per_row": trees * hops,
        "cta_barriers_per_row": barriers, "shared_partial_bytes_per_cta": barriers * participating * row_groups * 4,
        "reuse_barriers_per_cta": reuse_barriers, "cta_barriers_per_block": row_batches * barriers + reuse_barriers,
        "shared_write_bytes": shared_write_bytes, "shared_lane_read_bytes": shared_read_bytes,
        "barrier_pair_us": pair_us, "shared_handoff_increment_us": payload_us,
        "rendezvous_us_per_row": sync_per_row, "shared_bandwidth_service_us": shared_us,
        "wave_instructions_per_row": issued, "issued_work_by_unit": work, "issue_service_by_unit_us": issue_us,
        "dependent_instructions_per_row": {u: n for u, n in chain.items() if n},
        "dependent_ticks_per_row": ticks, "residency_cohorts": cohorts,
        "compute_service_us": compute_us, "dependent_path_us": dependent_us,
        "service_us": max(compute_us, shared_us, dependent_us),
    }


def wave_row_service(profile, strategy, occ, rows, columns, primitive, layout, base_alignment, map_program=None):
    wave = profile.quota.wave_size
    vector = strategy.vector_width_bytes // 4
    slots = math.ceil(columns / (wave * vector))
    full, tail = divmod(columns, wave * vector)
    lane_values = full * vector + min(tail, vector)
    normalizes = primitive == "softmax"
    indexed = primitive == "argmax"
    ordered_max = primitive == "amax"
    trees = 2 if normalizes or indexed else 1
    levels = int(math.log2(wave))
    input_range = _aligned_rows(layout, vector, base_alignment[0])
    output_range = _aligned_rows([(rows, columns)], vector, base_alignment[1])
    # Without a more specific base-address residue, use the smaller number of aligned rows.
    aligned_inputs, aligned_outputs = input_range[0], output_range[0]
    guarded_reads = _requests(rows, aligned_inputs, columns, wave, vector)
    simple_reduction = primitive in ("sum", "mean", "argmax", "amax")
    reads_by_width = packed_reduction_reads(rows, columns, wave, vector) if simple_reduction else guarded_reads
    operand_count = len(map_program["inputs"]) if map_program else 1
    reads_per_input = reads_by_width
    reads_by_width = {width: n * operand_count for width, n in reads_per_input.items()}
    output_bytes = 8 if indexed else 4
    writes_by_width = _requests(rows, aligned_outputs, columns, wave, vector) if normalizes else {output_bytes: rows}
    reads, writes = sum(reads_by_width.values()), sum(writes_by_width.values())
    fraction = occ.active_cu_count / profile.quota.cu_count
    active_rows = min(rows, occ.active_cu_count * occ.active_waves_per_cu)
    fraction_vector = aligned_inputs / rows if vector > 1 else 0.0
    elements_in_flight = fraction_vector * min(columns, wave * vector) + (1 - fraction_vector) * min(columns, wave)
    if simple_reduction:
        # This schedule spells out full loads with FP32 type alignment. The
        # remainder uses a contiguous set of lanes, one scalar per live lane.
        # MACA 3.7 lowering and PMU were checked independently at multiple
        # row starts, strides, vector widths and tails (row-packing-97214).
        packs, scalar_tail = divmod(columns, vector)
        lane_values = math.ceil(packs / wave) * vector + int(scalar_tail > 0)
        fraction_vector = packs * vector / columns if vector > 1 else 0.0
        elements_in_flight = max(min(wave, packs) * vector, scalar_tail)
    inflight = active_rows * elements_in_flight * 4 * operand_count
    memory = profile.memory
    vector_fraction = fraction_vector * min(1, (vector - 1) / 3)
    peak = 1 / (vector_fraction / memory.hbm_peak_bw_1r1w_vec4_gbs
                + (1 - vector_fraction) / memory.hbm_peak_bw_1r1w_scalar_gbs)
    bw = peak * inflight / (inflight + memory.littles_law_half_sat_bytes)
    read_bytes = rows * columns * 4 * operand_count
    write_bytes = read_bytes if normalizes else rows * output_bytes
    transfer = (read_bytes + write_bytes) / (1000 * bw)
    units = profile.compute.units
    clk = profile.quota.active_clock_mhz_burst
    if indexed:
        # Local unsigned keys canonicalize NaNs and both signed zeros. Reduce the
        # maximum key first, then the earliest matching index. The stored result is int64.
        index_words = 1 if columns <= 0xffffffff else 2
        key_ops = 7  # magnitude, NaN and zero tests, sign mask, XOR and two selects
        update_ops = 3  # compare followed by key and first-index selections
        local = lane_values * (key_ops + update_ops)
        tree = levels * (2 + 2 * index_words) + 2  # max/min compare-selects and final masking
        issued = {"ialu_u32": rows * wave * (local + tree),
                  "shfl": rows * wave * levels * (1 + index_words)}
        # Independent lanes build their keys in parallel. Comparing each new key
        # with the running winner and the two shuffle trees form the serial chain.
        dependent_ticks = ((key_ops + 2 * lane_values + tree) * units["ialu_u32"].true_latency_ticks
                           + 2 * levels * units["shfl"].true_latency_ticks)
    elif ordered_max:
        # Seven source integer operations form the monotone key: sign extraction,
        # negation, OR, XOR, magnitude mask, NaN comparison, and selection.
        # One unsigned maximum updates the accumulator per value and tree level.
        key_ops, update_ops, decode_ops = 7, 1, 4
        local = lane_values * (key_ops + update_ops)
        issued = {"ialu_u32": rows * wave * (local + levels + decode_ops),
                  "shfl": rows * wave * levels}
        dependent_ticks = ((key_ops + lane_values + levels + decode_ops) * units["ialu_u32"].true_latency_ticks
                           + levels * units["shfl"].true_latency_ticks)
    else:
        issued = {"valu_f32": rows * wave * (trees * (lane_values - 1 + levels) + (2 * lane_values if normalizes else 0)),
                  "shfl": rows * trees * levels * wave}
        dependent_ticks = trees * ((lane_values - 1 + levels) * units["valu_f32"].true_latency_ticks
                                   + levels * units["shfl"].true_latency_ticks)
    if normalizes:
        issued["sfu_exp2"] = rows * wave * lane_values
        issued["sfu_rcp"] = rows * wave
        dependent_ticks += (units["sfu_exp2"].true_latency_ticks + units["sfu_rcp"].true_latency_ticks
                            + 2 * units["valu_f32"].true_latency_ticks)
    elif primitive == "mean":
        issued["valu_f32"] += rows * wave
        dependent_ticks += units["valu_f32"].true_latency_ticks
    if map_program:
        map_work = len(map_program["instructions"]) * rows * wave * lane_values
        issued["valu_f32"] += map_work
        # Each element can issue once its independent inputs arrive. Only the
        # longest expression dependency precedes the carried add/shuffle path.
        dependent_ticks += (map_program["map_depth"] + 1) * units["valu_f32"].true_latency_ticks
        issued["valu_f32"] += rows * wave  # addition of the first value to the initial zero
    compute = max(n / (units[u].peak_rate_tops_burst * fraction * 1e6) for u, n in issued.items())
    rates = profile.compute.matrix_load_issue or {}
    load_issue = 0.0
    for width, count in reads_by_width.items():
        rate_points = rates.get("requests_per_us", {}).get("ldg", {}).get(str(width))
        if rate_points:
            rate, _ = _load_rate(rate_points, active_rows / occ.active_cu_count)
            load_issue += count / (rate * fraction)
    # One compulsory operand fetch precedes the shuffle dependency chain; no CTA barrier.
    chain = (memory.hbm_zero_load_latency_ns / 1000 + dependent_ticks / clk) * occ.residency_waves_on_busiest_cu
    service = max(transfer, compute, load_issue, chain)
    # In-kernel resource rates do not include entry/exit at the device activity
    # timestamps. The independent empty kernel measures that interval directly.
    activity_observation = profile.native_activity_envelope(strategy.block_threads, occ.grid_blocks)
    envelope = activity_observation["estimate_us"]
    body = envelope + service
    return {**({"map_program": map_program, "per_operand_wave_reads_by_lane_bytes": reads_per_input,
                "map_dependency_levels":map_program["map_depth"], "non_contracting_fp32":True,
                "traffic_scope":"per-row issued input payload; broadcast rows may reuse cache lines"} if map_program else {}),
            "primitive": primitive, "rows": rows, "columns": columns, "rows_per_cta": strategy.block_threads // wave,
            "grid_blocks": occ.grid_blocks, "vector_elements": vector, "outer_shape_strides": layout,
            "max_active_values_per_lane": lane_values, "retained_elements_per_lane": slots * vector if normalizes else 2 if indexed else 1,
            "issued_lane_slots_by_unit": issued,
            "indexed_reduction": ({"index_bits_in_wave": 32 * index_words, "returned_index_bits": 64,
                                    "local_key_ops_per_value": key_ops, "local_update_ops_per_value": update_ops,
                                    "key_tree_steps": levels, "index_tree_steps": levels,
                                    "order": "NaNs above numeric values; signed zeros equal; first matching index",
                                    "scope": "source-level integer operations; target instruction selection may combine or expand them"}
                                   if indexed else None),
            **({"value_max_reduction": {
                "key_bits": 32, "key_ops_per_value": key_ops, "max_ops_per_value": update_ops,
                "key_tree_steps": levels, "decode_ops_per_output": decode_ops,
                "order": "signed numeric order including -0 < +0; any NaN produces a quiet NaN",
                "scope": "source integer operations and unsigned maxima; compiler instruction selection may differ"
            }} if ordered_max else {}),
            "load_lowering": "fp32_aligned_vector_with_lane_tail" if simple_reduction else "row_aligned_pack_fallback",
            "source_memory_scope": ("FP32-aligned complete lane vectors followed by one predicated scalar tail wave. "
                                    "MACA C550 matched device code and counter evidence: row-packing-97214."
                                    if simple_reduction else
                                    "wave requests from aligned vector packs and scalar fallback; compiler splitting and cache transactions are separate"),
            "ordinary_compiler_comparison": ({
                "source_guarded_reads_by_lane_bytes": guarded_reads,
                "scalar_component_wave_reads": rows * (full * vector + min(vector, tail)),
                "scope": "Ordinary nonvolatile loads can merge or split after target LLVM; these comparison schedules "
                         "are not an exact forecast of a third-party compiled binary. See row-loads-97214."
            } if simple_reduction else None),
            "aligned_input_row_range": input_range, "aligned_output_row_range": output_range if normalizes else None,
            "aligned_input_rows": aligned_inputs, "aligned_output_rows": aligned_outputs if normalizes else None,
            "source_load_requests_by_lane_bytes": reads_by_width, "source_store_requests_by_lane_bytes": writes_by_width,
            "wave_load_requests": reads, "wave_store_requests": writes, "shuffle_steps_per_row": trees * levels,
            "cta_barriers": 0, "read_bytes": read_bytes, "write_bytes": write_bytes,
            "memory_service_us": transfer, "compute_service_us": compute, "issue_service_us": load_issue,
            "dependent_path_us": chain, "in_kernel_service_us": service, "empty_kernel_body_us": envelope,
            "empty_activity_observation": activity_observation,
            "body_us": body, "effective_bw_gbs": bw}
