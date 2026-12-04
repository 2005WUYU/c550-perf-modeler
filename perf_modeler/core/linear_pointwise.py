"""Legality and wave-request counts for physically contiguous pointwise iteration."""
from collections import Counter
from functools import lru_cache
import math

from ..schemas.types import StageKind
from .matrix_issue import _load_rate
from .physical_layout import _map_access_physical_view
from .stage_graph import pointwise_issue


def _row_pitch(view, axes, extents):
    """Physical element increment between logical rows, including intermediate singleton axes."""
    column = axes[-1]
    if extents[column] > 1 and view.axis_strides.get(column) != 1:
        return None
    outer = [axis for axis in axes[:-1] if extents[axis] > 1]
    if not outer:
        return extents[column]
    pitch = view.axis_strides[outer[-1]]
    if pitch < extents[column]:
        return None
    stride = pitch
    for axis in reversed(outer):
        if view.axis_strides[axis] != stride:
            return None
        stride *= extents[axis]
    return pitch


def linear_operands(spec, dag, *, row_pitches=None):
    """With row_pitches, require contiguous columns and collect each operand's row increment."""
    if spec.tags.get("fixed_framework_dispatch") or len(dag.stages) != 1 or dag.edges:
        return None
    stage, = dag.stages
    if stage.kind != StageKind.SIMT_LOOP or stage.reduction_axes or not stage.active_axes:
        return None
    extents = {axis.name: axis.extent for axis in dag.axes if axis.name in stage.active_axes}
    active = {k: v for k, v in extents.items() if v > 1}
    tensors = spec.tensor_map()
    reference = None
    reads, scalars, writes = [], [], []
    for a in stage.accesses:
        t = tensors.get(a.tensor_name)
        if not t or a.access_mode not in {"read", "write"} or a.is_indirect_gather or a.halo_pad_per_tile:
            return None
        if a.access_mode == "read" and t.num_elements == 1:
            scalars.append(t)
            continue
        view = _map_access_physical_view(t, a, extents)
        if (not view or view.has_zero_stride_bcast or view.has_negative_stride
                or view.axis_extents != active or t.num_elements != math.prod(extents.values())):
            return None
        if row_pitches is not None:
            pitch = _row_pitch(view, stage.active_axes, extents)
            if pitch is None or a.elements_per_point != 1:
                return None
            row_pitches[t.name] = pitch
        elif not view.is_dense:
            return None
        elif reference is None:
            reference = view.axis_strides
        elif view.axis_strides != reference:
            return None
        (writes if a.access_mode == "write" else reads).append(t)
    if len(writes) != 1 or not reads:
        return None
    # Lane-vector widths are element counts. A cast may use different byte widths
    # for its input and output, as long as each physical value is byte-addressable.
    if any(t.dtype.bytes_exact < 1 for t in reads + scalars + writes):
        return None
    return reads, scalars, writes[0]


def _repeat_classes(extent, tile, period):
    """Count start residues and live lengths of complete tiles plus the final partial tile."""
    full, tail = divmod(extent, tile)
    cycle = period // math.gcd(period, tile)
    repeat, rest = divmod(full, cycle)
    counts = Counter({(i * tile % period, tile): repeat + int(i < rest)
                      for i in range(min(full, cycle))})
    if tail:
        counts[full * tile % period, tail] += 1
    return counts


@lru_cache(maxsize=4096)
def _row_issues(rows, row_stride, cols, slots, base, v, wave):
    """Union wave-number intervals, separately for a vector instruction and each scalar fallback."""
    row_period = math.lcm(v // math.gcd(row_stride, v), wave // math.gcd(slots, wave))
    cycles, remaining = divmod(rows, row_period)

    def run(n):
        last = [-1] * (v+2)
        hits = [0] * (v+2)
        vector_words = 0
        def add(kind, start, stop):
            if start >= stop:
                return
            lo, hi = start // wave, (stop-1) // wave
            hits[kind] += max(0, hi - max(lo-1, last[kind]))
            last[kind] = max(hi, last[kind])
        packs, tail = divmod(cols, v)
        for r in range(n):
            first = r * slots
            aligned = (base + r*row_stride) % v == 0
            add(-1, first, first + packs + bool(tail))
            if aligned:
                vector_words += packs * v
                add(0, first, first+packs)
            else:
                for j in range(v):
                    add(1+j, first, first+packs)
            for j in range(tail):
                add(1+j, first+packs, first+packs+1)
        return hits[0], sum(hits[1:-1]), hits[-1], vector_words

    core = run(row_period) if cycles else (0,0,0,0)
    end = run(remaining)
    return tuple(a*cycles+b for a,b in zip(core,end))


@lru_cache(maxsize=4096)
def access_instructions(rows, columns, v, wave, mode, tile_rows, tile_cols, row_stride=None):
    """Return vector load waves, scalar load waves, and waves with any live lane, per operand."""
    if mode == "linear":
        full, tail = divmod(rows * columns, v)
        return math.ceil(full / wave), tail, math.ceil((full + bool(tail)) / wave), full * v
    stride = columns if row_stride is None else row_stride
    if mode == "row":
        slots = math.ceil(columns / v)
        return _row_issues(rows, stride, columns, slots, 0, v, wave)
    # CTA clusters restart lane numbering at the start of each tile.
    counts = [0,0,0,0]
    for (r0, live_r), nr in _repeat_classes(rows, tile_rows, v).items():
        for (c0, live_c), nc in _repeat_classes(columns, tile_cols, v).items():
            cur = _row_issues(live_r, stride, live_c, math.ceil(tile_cols / v),
                              (r0*stride+c0) % v, v, wave)
            for i in range(4):
                counts[i] += cur[i]*nr*nc
    return tuple(counts)


def pointwise_memory_issue(spec, dag, strategy, occ, profile, traffic):
    v = strategy.linear_vector_elements or strategy.row_vector_elements or strategy.axis_vector_elements
    if not v:
        return None
    pitches = {}
    operands = linear_operands(spec, dag)
    if not operands and not strategy.linear_vector_elements:
        operands = linear_operands(spec, dag, row_pitches=pitches)
    if not operands:
        return None
    dense, scalars, output = operands
    eb = int(output.dtype.bytes_exact)
    if any(t.alignment_bytes < v * t.dtype.bytes_exact for t in [*dense, output]):
        return None
    stage = dag.stages[0]
    dims = [dag.axis_map()[ax].extent for ax in stage.active_axes]
    mode = "linear" if strategy.linear_vector_elements else "row" if strategy.row_vector_elements else "tile"
    tiles = strategy.tile_dict()
    # Row-restarting and Cartesian kernels walk logical rows in their declared order.
    # In rank >2 the flat/linear mappings are exact, while Cartesian CTA tiling
    # would need the multiplicities for each distinct outer axis.
    if mode == "tile" and len(dims)>2:
        return None
    tile_rows = tiles.get(stage.active_axes[-2],1) if len(dims)>1 else 1
    tile_cols = tiles.get(stage.active_axes[-1],dims[-1])
    counts = {t.name:access_instructions(math.prod(dims[:-1]), dims[-1], v, profile.quota.wave_size,
                                         mode, tile_rows, tile_cols, pitches.get(t.name))
              for t in [*dense,output]}
    loads = Counter()
    for t in dense:
        size = int(t.dtype.bytes_exact)
        per_vec, per_scalar, _, _ = counts[t.name]
        loads[size*v] += per_vec
        loads[size] += per_scalar
    per_vec, per_scalar, live_waves, vector_elems = counts[output.name]
    stores = Counter({eb*v: per_vec})
    stores[eb] += per_scalar
    # A pointer to a true scalar has the same address in every lane. The
    # resident LDG calibration and the vector-LSU PMU event count lane-varying
    # loads. Keep the separately lowerable uniform read in the source ledger.
    uniform = Counter()
    for t in scalars:
        uniform[int(t.dtype.bytes_exact)] += live_waves
    rates = (profile.compute.matrix_load_issue or {}).get("requests_per_us", {}).get("ldg", {})
    fraction = occ.active_cu_count / profile.quota.cu_count
    waves_per_cu = min(occ.active_waves_per_cu, live_waves / occ.active_cu_count)
    issue = 0.0
    for width, count in loads.items():
        if count and str(width) in rates:
            rate, _ = _load_rate(rates[str(width)], waves_per_cu)
            issue += count / (rate * fraction)
    logical = math.prod(dims)
    units = [dag.axis_map()[a] for a in stage.active_axes]
    lane_layout = pointwise_issue(units, strategy, profile.quota.wave_size)
    active_ctas = min(occ.grid_blocks, occ.active_cu_count * occ.blocks_per_cu_residency)
    active_lanes = min(lane_layout.groups, active_ctas * lane_layout.max_working_lanes_per_cta)
    mem = profile.memory
    # A scalar fallback instruction moves one element per lane; a full vector moves V.
    # Evaluate each service with its own in-flight bytes and measured width bandwidth.
    # The steady transfer mixes those costs by the logical bytes issued on each path.
    def bandwidth(lane_bytes, peak):
        inflight = active_lanes * lane_bytes
        return peak * min(fraction, inflight / (inflight + mem.littles_law_half_sat_bytes))
    dense_sizes = [int(t.dtype.bytes_exact) for t in [*dense, output]]
    transfer = 0.0
    for t,size in zip([*dense,output],dense_sizes):
        vec_frac = counts[t.name][3] / logical if v > 1 else 0.0
        buffer_bytes = traffic.total_hbm_bytes * size / sum(dense_sizes)
        scalar_bw = bandwidth(size, mem.hbm_peak_bw_1r1w_scalar_gbs)
        vector_bw = bandwidth(size*v, mem.hbm_peak_bw_1r1w_vec4_gbs)
        transfer += buffer_bytes / 1000 * ((1-vec_frac) / scalar_bw + vec_frac / vector_bw)

    # Independent input buffers share the chip's read bandwidth. A copy
    # benchmark measures total read + write bytes; the profile's directional
    # peak rates describe one direction each. Apply them to 16-byte packets.
    # A true scalar, a partial pack, or a different-width operand contributes
    # no bytes to the calibrated vec4 direction. These services can overlap.
    def vec4_hbm_bytes(operands, direction_bytes):
        logical_bytes = sum(t.logical_bytes for t in operands)
        packed_bytes = sum(counts[t.name][3] * t.dtype.bytes_exact for t in operands
                           if t.name in counts and v * t.dtype.bytes_exact == 16)
        # Only aggregate HBM traffic is known. Cached bytes may all belong to
        # wide packets. Charge only the intersection guaranteed to reach HBM.
        other_bytes = logical_bytes - packed_bytes
        return min(packed_bytes, max(0.0, direction_bytes - other_bytes))

    read16 = vec4_hbm_bytes([*dense, *scalars], traffic.hbm_read_bytes)
    write16 = vec4_hbm_bytes([output], traffic.hbm_write_bytes)
    read_floor = read16 / (1000 * mem.hbm_peak_bw_read_only_vec4_gbs)
    write_floor = write16 / (1000 * mem.hbm_peak_bw_write_only_gbs)
    direction_service = {"read_bytes": read16, "write_bytes": write16,
                         "read_peak_gbs": mem.hbm_peak_bw_read_only_vec4_gbs,
                         "write_peak_gbs": mem.hbm_peak_bw_write_only_gbs,
                         "read_us": read_floor, "write_us": write_floor,
                         "mixed_width_transfer_us": transfer}

    vector_loads = sum(loads.values())
    uniform_loads = sum(uniform.values())
    return {"mapping":mode, "full_pack_lowering": "compile_time_unrolled" if mode == "linear" else None, "vector_elements":v, "dense_input_buffers":len(dense),"scalar_inputs":len(scalars),
            "logical_elements":logical, "elements_on_full_vector_path":vector_elems,
            **({"operand_row_pitches":pitches, "full_vector_elements_by_operand":{k:c[3] for k,c in counts.items()}}
               if pitches else {}),
            "active_lane_groups":active_lanes, "width_weighted_transfer_us":max(transfer, read_floor, write_floor),
            "vec4_directional_service":direction_service, "wave_loads_by_lane_bytes":{k:n for k,n in loads.items() if n},
            "wave_stores_by_lane_bytes":{k:n for k,n in stores.items() if n}, "wave_load_requests":vector_loads,
            "uniform_read_operands":[t.name for t in scalars], "uniform_read_wave_uses":uniform_loads,
            "uniform_read_wave_uses_by_element_bytes":dict(uniform),
            "source_wave_loads_including_uniform_uses":vector_loads + uniform_loads,
            "wave_load_requests_if_uniform_uses_lower_as_vector_loads":vector_loads + uniform_loads,
            "uniform_read_scope":"A wave-invariant address can use scalar-memory instructions. Its uses are separate from the lane-vector issue port; scalar service has no independent rate in this profile.",
            "wave_store_requests":sum(stores.values()), "load_issue_service_us":issue,
            "wave_rate_scope":"Independent resident LDG throughput by access width; concurrent with bandwidth service."}
