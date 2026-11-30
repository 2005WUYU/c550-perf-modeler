"""Global write instructions for an MMA accumulator output mapped onto lanes."""
from math import ceil, prod

from ..schemas.types import ResidencePolicy
from .matrix_issue import _load_rate


def tile_store_requests(rows, columns, fragment_rows, fragment_columns, lane_rows, packed_columns):
    """The scalar owner writes lane_rows consecutive rows on separate instructions.

    A butterfly transpose gives one owner adjacent columns in each valid row.
    At a column tail the packed implementation falls back to individual stores.
    """
    scalar_rows = rows // fragment_rows * lane_rows + min(rows % fragment_rows, lane_rows)
    row_fragments = ceil(rows / fragment_rows)
    full, tail = divmod(columns, fragment_columns)
    scalar = scalar_rows * (full + bool(tail))
    packed = row_fragments * (full + int(tail >= packed_columns))
    scalar_tail = row_fragments * (tail % packed_columns)
    return scalar, packed, scalar_tail


def output_store_ledger(spec, dag, stage, strategy, profile, unit, par_axes, occ, *, unfused=False):
    probe = (profile.compute.matrix_load_issue or {}).get("matrix_output_stores")
    if not probe or strategy.split_k != 1:
        return None
    if not (unit.mma_tile_mnk and list(unit.mma_tile_mnk) == probe["mma_tile_mnk"]
            and profile.quota.wave_size == probe["wave_size"]):
        return None
    m, n = par_axes[-2:]
    if not m.extent or not n.extent or not occ.active_cu_count:
        return None
    tensor_map = spec.tensor_map()
    outgoing = {edge.edge_id: edge for edge in dag.edges if edge.src_stage_id == stage.stage_id}
    residences = strategy.residence_dict()
    outputs = []
    bound = set()
    for access in stage.accesses:
        edge = outgoing.get(access.tensor_name)
        if edge and not unfused and residences.get(edge.edge_id) != ResidencePolicy.MATERIALIZE_GLOBAL:
            continue
        tensor = tensor_map.get(access.tensor_name)
        if "write" in access.access_mode and tensor is not None:
            if access.indexed_axes[-2:] == (m.name, n.name) and tensor.shape[-2:] == (m.extent, n.extent):
                outputs.append((tensor.dtype, tensor.physical_strides, tensor.alignment_bytes))
                bound.add(access.tensor_name)
    dimensions = dag.axis_map()
    accumulator_elements = prod(axis.extent for axis in par_axes)
    returned_buffers = spec.tags.get("materialized_edge_stores", {})
    for edge in outgoing.values():
        buffer = returned_buffers.get(edge.edge_id, edge.edge_id)
        residence = residences.get(edge.edge_id, edge.allowed_residences[0])
        if buffer in bound or edge.edge_id in bound or edge.dst_stage_id == stage.stage_id:
            continue
        if not unfused and residence != ResidencePolicy.MATERIALIZE_GLOBAL:
            continue
        if edge.producer_layout is not None:
            shape, strides, alignment = edge.producer_layout
            # A consumer can name or reshape the matrix axes differently. Both its
            # edge volume and the producer's layout must identify the full result.
            edge_elements = edge.elements_per_point * prod(dimensions[a].extent for a in edge.indexed_axes)
            if (tuple(shape[-2:]) != (m.extent, n.extent) or prod(shape) != accumulator_elements
                    or edge_elements != accumulator_elements):
                continue
            outputs.append((edge.elem_dtype, strides, alignment))
        elif edge.indexed_axes[-2:] == (m.name, n.name) and edge.elements_per_point == 1:
            outputs.append((edge.elem_dtype, None, 0))
        else:
            continue
        bound.add(buffer)
    if not outputs:
        return None
    tiles = strategy.tile_dict()
    tm, tn = tiles.get(m.name, m.extent), tiles.get(n.name, n.extent)
    hm, hn, _ = unit.mma_tile_mnk
    pack = probe["packed_columns"]
    counts = [0, 0, 0]
    batch = prod(axis.extent for axis in par_axes[:-2])
    for height, repeat_m in ((tm, m.extent // tm), (m.extent % tm, bool(m.extent % tm))):
        for width, repeat_n in ((tn, n.extent // tn), (n.extent % tn, bool(n.extent % tn))):
            for i, count in enumerate(tile_store_requests(height, width, hm, hn, probe["lane_rows"], pack)):
                counts[i] += count * repeat_m * repeat_n * batch
    scalar, packed, tail = counts
    rates = probe["requests_per_us"]
    waves = min(occ.active_waves_per_cu,
                ceil(strategy.block_threads / profile.quota.wave_size) * occ.grid_blocks / occ.active_cu_count)
    fraction = occ.active_cu_count / profile.quota.cu_count
    floor, selected_service, items = 0.0, 0.0, []
    for dtype, strides, alignment in outputs:
        lane_bytes = int(dtype.bytes_exact)
        if lane_bytes != probe["element_bytes"]:
            return None
        packed_width = lane_bytes * pack
        pack_aligned = (alignment >= packed_width and strides is not None and strides[-1] == 1
                        and all(s % pack == 0 for s in strides[:-1]) and (tn % pack == 0 or tn >= n.extent))
        scalar_counts = {str(lane_bytes): scalar}
        packed_counts = {str(packed_width): packed, str(lane_bytes): tail} if pack_aligned else None
        items.append({"scalar_requests": scalar_counts, "packed_requests": packed_counts,
                      "aligned_vector_rows": pack_aligned})
        widths = (str(lane_bytes), str(packed_width)) if pack_aligned else (str(lane_bytes),)
        if any(not min(map(int, rates[w])) <= waves <= max(map(int, rates[w])) for w in widths):
            continue
        # Issue service alone is an optimistic estimate for the pack. The two
        # register shuffles and their overlap are not included in this floor.
        def service(counts):
            return sum(count / (_load_rate(rates[width], waves)[0] * fraction) for width, count in counts.items())
        items[-1]["scalar_issue_us"] = service(scalar_counts)
        selected_service += items[-1]["scalar_issue_us"]
        if packed_counts is None:
            floor += items[-1]["scalar_issue_us"]
            continue
        items[-1]["packed_issue_us_without_shuffle"] = service(packed_counts)
        floor += min(items[-1]["scalar_issue_us"], items[-1]["packed_issue_us_without_shuffle"])
    return {"outputs": items, "empirical_store_envelope_us": floor,
            "selected_store": "scalar_owner", "selected_store_issue_us": selected_service,
            "source": probe["source"], "resident_waves_per_active_cu": waves,
            "scope": "Wave store issue only. Scalar and aligned pack alternatives; pack excludes shuffle time. Unmeasured alignment or concurrency contributes no extra floor."}
