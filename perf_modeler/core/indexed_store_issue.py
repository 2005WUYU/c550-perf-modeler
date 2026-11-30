"""Issued wave requests for a row-predicated, tiled indexed write."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from math import ceil, prod

from .matrix_issue import _load_rate
from .indirect_copy_service import primitive_activity


@lru_cache(maxsize=4096)
def _active_waves(tile, valid, wave, selected_rows=None):
    """Count wave intervals touched by a rectangular tail in the CTA's lane-vector grid."""
    span = valid[-1]
    outer = len(tile) - 1
    while outer > (1 if selected_rows is not None else 0) and valid[outer] == tile[outer]:
        outer -= 1
        span *= valid[outer]
    strides = [prod(tile[i+1:]) for i in range(outer)]
    last = -1
    count = 0
    coordinates = [range(n) for n in valid[:outer]]
    if selected_rows is not None:
        coordinates[0] = (i for start, stop in selected_rows for i in range(start, stop))
    for point in product(*coordinates):
        start = sum(index * stride for index, stride in zip(point, strides))
        begin, end = start // wave, (start + span - 1) // wave
        count += end - max(begin - 1, last)
        last = end
    return count


@lru_cache(maxsize=4096)
def wave_groups(shape, tile, elements, wave, live_ranges=None):
    """Aggregate identical interior and tail blocks without enumerating the entire grid."""
    groups = []
    for extent, size in zip(shape, tile):
        whole, tail = divmod(extent, size)
        groups.append([(n, count) for n, count in ((size, whole), (tail, int(bool(tail)))) if count])
    packs = (*tile[:-1], ceil(tile[-1] / elements))
    if live_ranges is None or live_ranges == ((0, shape[0]),):
        row_groups = [(rows, count, None) for rows, count in groups[0]]
    else:
        rows_by_block = defaultdict(list)
        for start, stop in live_ranges:
            for block in range(start // tile[0], ceil(stop / tile[0])):
                base = block * tile[0]
                rows_by_block[block].append((max(0, start-base), min(tile[0], stop-base)))
        layouts = Counter((min(tile[0], shape[0] - block*tile[0]), tuple(ranges))
                          for block, ranges in rows_by_block.items())
        row_groups = [(rows, count, ranges) for (rows, ranges), count in layouts.items()]
    count = 0
    for rows, blocks, ranges in row_groups:
        for combination in product(*groups[1:]):
            valid = (rows, *(n for n, _ in combination))
            lanes = (*valid[:-1], ceil(valid[-1] / elements))
            count += blocks * prod(k for _, k in combination) * _active_waves(packs, lanes, wave, ranges)
    return count


def indexed_store_issue(spec, dag, stage, strategy, occ, profile):
    """One slot load per issuing wave; each active payload adds one load and one store."""
    if dag.dag_id != "masked_indexed_writes":
        return None
    index, *data = stage.accesses
    tensor_map = spec.tensor_map()
    payload = [tensor_map[a.tensor_name] for a in data if a.access_mode == "read"]
    sizes = {tensor_map[a.tensor_name].dtype.bytes_exact for a in data}
    if len(sizes) != 1 or not payload:
        return None
    size, = sizes
    if size < 1:
        return None
    dimensions = dag.axis_map()
    axes = stage.active_axes
    shape = tuple(dimensions[a].extent for a in axes)
    tile = tuple(strategy.tile_dict()[a] for a in axes)
    elements = max(1, int(strategy.vector_width_bytes / size))
    groups = wave_groups(shape, tile, elements, profile.quota.wave_size)
    ranges = spec.tags.get("masked_write", {}).get("live_row_ranges")
    live = (groups if ranges is None else
            wave_groups(shape, tile, elements, profile.quota.wave_size, tuple(map(tuple, ranges))))
    index_bytes = int(tensor_map[index.tensor_name].dtype.bytes_exact)
    reads = Counter({index_bytes: groups})
    reads[int(size * elements)] += live * len(payload)
    rates = (profile.compute.matrix_load_issue or {}).get("requests_per_us", {}).get("ldg", {})
    busy = occ.active_cu_count / profile.quota.cu_count
    waves = min(occ.active_waves_per_cu, groups / occ.active_cu_count)
    service = sum(count / (_load_rate(rates[str(width)], waves)[0] * busy)
                  for width, count in reads.items() if str(width) in rates)
    result = {"mapping": "masked_indexed_write", "rows": shape[0], "active_payload_groups": live,
            "predicate_source": "supplied_indices" if ranges is not None else "all_live_capacity_scenario",
            "slot_load_requests": groups, "payload_load_requests": live * len(payload),
            "payload_store_requests": live * (len(data) - len(payload)), "wave_loads_by_lane_bytes": dict(reads),
            "load_issue_service_us": service,
            "scope": "Aligned lane-vector path. Partial or unaligned vectors can issue additional scalar instructions."}
    table = (profile.supplement or {}).get("indirect_copy_activity")
    alignment = spec.tags.get("masked_write", {}).get("full_lane_vector_alignment_bytes", 0)
    if (table and table["wave_size"] == profile.quota.wave_size and index_bytes == 8 and live
            and strategy.vector_width_bytes <= alignment and tile[-1] % elements == 0):
        # Full wave issue is repeated over each CTA. Include the complete primitive
        # once, alongside independent chip request and memory throughput constraints.
        groups_per_cta = max(1., live / occ.grid_blocks)
        activity = primitive_activity(table, strategy.block_threads, int(size*elements), len(payload),
                                      occ.grid_blocks, groups_per_cta)
        if activity is not None:
            result.update(primitive_activity_us=activity, groups_per_cta=groups_per_cta,
                          profile_primitive=table["primitive"], predicate_groups=groups)
    return result
