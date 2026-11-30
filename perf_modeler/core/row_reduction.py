"""Wave-owned contiguous reductions. A lane retains its own elements across row collectives."""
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
