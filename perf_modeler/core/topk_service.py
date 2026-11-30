"""Wave-owned key/index reduction or pairwise rank for an individual top-k stage."""
from math import ceil, prod
from dataclasses import replace

from .matrix_issue import _load_rate


def selection_tiles(dag, original, wave):
    """One wave owns one comparison job. Fill a CTA along each possible output axis."""
    if dag.dag_id not in {"topk_pairwise_rank", "topk_pair_reduce"}:
        return []
    stage, = dag.stages
    reduction, = stage.reduction_axes
    dims = dag.axis_map()
    output_axes = [a for a in stage.active_axes if a != reduction]
    points = {}
    for base in dict.fromkeys(replace(p, tile_sizes=()) for p in original):
        for first in range(max(1, len(output_axes))):
            budget = base.block_threads // wave
            tiles = {reduction: dims[reduction].extent}
            for axis in output_axes[first:] + output_axes[:first]:
                tiles[axis] = min(dims[axis].extent, max(1, budget))
                budget //= tiles[axis]
            tile_sizes = tuple((a.name, tiles[a.name]) for a in dag.axes)
            points[replace(base, tile_sizes=tile_sizes)] = None
    return list(points)


def wave_selection(profile, stage, spec, strategy, occupancy, tensor, tile_extents):
    contract = next((p["topk"] for p in spec.tags.get("primitive_contracts", ())
                     if p["id"] in stage.primitive_ids and "topk" in p), None)
    units = profile.compute.units
    if not contract or not {"shfl", "ialu_u32"} <= units.keys():
        return None
    if strategy.split_k != 1 or not tensor.shape:
        return None
    dim, k = contract["dim"], contract["k"]
    width = tensor.shape[dim]
    rows = prod(tensor.shape[:dim]) * prod(tensor.shape[dim+1:])
    positions = 1 if k == 1 else width
    wave = profile.quota.wave_size
    waves_per_cta = strategy.block_threads // wave
    if not waves_per_cta:
        return None
    scan_axis, = stage.reduction_axes
    scan = tile_extents[scan_axis]
    jobs_per_cta = prod(tile_extents[a] for a in stage.active_axes if a != scan_axis)
    batches = ceil(jobs_per_cta / waves_per_cta)
    index_words = 1 if width <= 2**31 - 1 else 2
    words = max(1, tensor.dtype.bits // 32)
    vector = max(1, int(strategy.vector_width_bytes / tensor.dtype.bytes_exact))
    stride = tensor.physical_strides[dim] if tensor.physical_strides else prod(tensor.shape[dim+1:])
    full, tail = divmod(width, scan)
    segments = [(full, scan), (1, tail)] if tail else [(full, scan)]
    reads_by_width = {}
    lane_values = 0
    for count, size in segments:
        waves, remainder = divmod(size, vector * wave)
        lane_values += count * (waves * vector + min(vector, remainder))
        # Aligned, contiguous complete packs can issue together. A partial
        # wave or a strided selection axis falls back to scalar components.
        physical_stride = tensor.physical_strides or ()
        aligned = (stride == 1 and scan % vector == 0 and
                   all(s % vector == 0 for i, s in enumerate(physical_stride)
                       if i != dim and tensor.shape[i] > 1))
        if aligned:
            packed, scalar = waves + int(remainder >= vector), remainder % vector
        else:
            packed, scalar = 0, waves * vector + min(vector, remainder)
        for elements, number in ((vector, packed), (1, scalar)):
            size_bytes = int(elements * tensor.dtype.bytes_exact)
            reads_by_width[size_bytes] = reads_by_width.get(size_bytes, 0) + count * number
    jobs = rows * positions
    reads = {n: count * jobs for n, count in reads_by_width.items() if count}
    elem_bytes = int(tensor.dtype.bytes_exact)
    if k > 1:
        reads[elem_bytes] = reads.get(elem_bytes, 0) + jobs
    # Magnitude, sign, zero/NaN tests, and monotone map for floating keys.
    key_ops = 7 * words if tensor.dtype.is_floating else words
    steps = wave.bit_length() - 1
    shuffles = steps * (words + index_words if k == 1 else 1)
    tree_alu = steps * (words + 2 * index_words if k == 1 else 1)
    update = words + 2 * index_words + int(k > 1)
    slots = {"ialu_u32": jobs * wave * (lane_values * (key_ops + update) + tree_alu),
             "shfl": jobs * wave * shuffles}
    fraction = occupancy.active_cu_count / profile.quota.cu_count
    compute = max(n / (units[u].peak_rate_tops_burst * fraction * 1e6) for u, n in slots.items())
    issue = 0.0
    rates = (profile.compute.matrix_load_issue or {}).get("requests_per_us", {}).get("ldg", {})
    for n, count in reads.items():
        if str(n) in rates:
            rate, _ = _load_rate(rates[str(n)], occupancy.active_waves_per_cu)
            issue += count / (rate * fraction)
    # A wave must finish its current (row, candidate) including its shuffle
    # tree before reusing its registers for the next one. Warm row data can
    # be served by the closest cache whose capacity holds the working tile.
    mem, quota = profile.memory, profile.quota
    row_keys_bytes = width * elem_bytes
    keys_per_cta = tile_extents[stage.active_axes[dim]] if k > 1 else 1
    local_rows = jobs_per_cta / min(positions, keys_per_cta)
    tile_bytes = row_keys_bytes * local_rows
    warm_ns = (mem.l1_hit_latency_ns if tile_bytes <= quota.l1_cache_per_cu_bytes
               else mem.l2_hit_latency_ns if tile_bytes <= quota.l2_cache_total_bytes else mem.hbm_zero_load_latency_ns)
    dependency = ((key_ops + lane_values * update + tree_alu) * units["ialu_u32"].true_latency_ticks
                  + shuffles * units["shfl"].true_latency_ticks) / quota.active_clock_mhz_burst
    chain = (mem.hbm_zero_load_latency_ns / 1000 + batches * dependency + (batches-1) * warm_ns / 1000)
    chain *= occupancy.residency_waves_on_busiest_cu
    return {"primitive":"topk", "rows":rows, "columns":width, "k":k, "vector_elements":vector,
            "grid_blocks":occupancy.grid_blocks, "wave_jobs":jobs, "jobs_per_full_cta":jobs_per_cta,
            "serial_job_batches_per_full_cta":batches, "wave_size":wave,
            "shuffle_steps_per_job":shuffles, "scan_tile_elements":scan,
            "source_load_requests_by_lane_bytes":reads, "issued_lane_slots_by_unit":slots,
            "compute_service_us":compute, "issue_service_us":issue, "dependent_path_us":chain,
            "warm_row_latency_ns":warm_ns, "scope":"Source wave ownership and shuffle issue; cache hits and compiler combining remain estimates."}
