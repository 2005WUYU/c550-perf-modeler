"""Wave and sub-wave service for a row-local softmax and top-k selection."""

from collections import Counter
from math import ceil

from .memory_model import lookup_stride_retention


def row_group_lanes(columns, wave):
    """The register schedule maps up to four consecutive keys to each lane."""
    return min(wave, max(16, 1 << (ceil(columns / 4) - 1).bit_length()))


def _pick_store_time(layouts, busy_rows, rows_per_wave, busy_waves, profile):
    """Each winning sub-wave issues a scalar store at its own row address."""
    mem, quota = profile.memory, profile.quota
    transfer_us = 0.0
    for store in layouts:
        size = store["element_bytes"]
        stride_words = store["row_stride"] * size / 4 if rows_per_wave > 1 else 1
        retention = lookup_stride_retention(mem.write_stride_retention_lut, 1, stride_words)
        cu_bw = mem.hbm_peak_bw_write_only_gbs * retention / quota.cu_count
        transfer_us += busy_rows * size / (cu_bw * 1000)
    # The predicated instruction occupies an issue slot even with one live lane.
    inst_us = ceil(busy_waves / quota.subcores_per_cu) * len(layouts) / quota.active_clock_mhz_burst
    return inst_us, transfer_us


def row_topk_service(program, strategy, occupancy, profile):
    """Price dependent selection, wave issue and retirement of the final stores."""
    q, mem, units = profile.quota, profile.memory, profile.compute.units
    rows, columns, k = program["rows"], program["columns"], program["k"]
    wave, clk = q.wave_size, q.active_clock_mhz_burst
    group_lanes = row_group_lanes(columns, wave)
    elems_per_lane = ceil(columns / group_lanes)
    hops = group_lanes.bit_length() - 1
    pre = Counter(cvt=elems_per_lane)
    if program.get("has_softmax"):
        pre.update(shfl=2 * hops, valu_f32=2 * (elems_per_lane - 1 + hops) + 2 * elems_per_lane,
                   sfu_exp2=elems_per_lane, sfu_rcp=1)

    key_bytes = program.get("ordering_key_bytes")
    if key_bytes is None:
        key_bytes = program.get("selection_elem_bytes", program["input_elem_bytes"])
        if program.get("has_softmax"):
            key_bytes = min(key_bytes, program["input_elem_bytes"])
    # A packed word carries both the order-preserving key and its tie-break index.
    shfls_per_hop = ceil((8 * key_bytes + (columns - 1).bit_length()) / 32)
    if shfls_per_hop == 1 and key_bytes < 4:
        # Sign test, select the XOR mask, XOR, position the key, form the
        # reverse column index, and combine the two fields.
        pre["ialu_u32"] += elems_per_lane * 6
    # Registers cannot be indirectly addressed. One comparison selects the
    # slot, one select gathers its probability, and another clears its key.
    compares = elems_per_lane if elems_per_lane > 1 else 0
    selects = 2 * compares
    pick = Counter(ialu_u32=2 * elems_per_lane + compares + selects + 2 + 2 * hops,
                   shfl=hops * shfls_per_hop)
    post = Counter(ialu_u32=2)
    if program.get("has_post_renorm"):
        post.update(sfu_rcp=1, valu_f32=1)

    def phase_us(instructions, busy_waves):
        # A dependency chain bounds one wave. Concurrent waves can hide its
        # latency up to the issue capacity of their occupied subcores.
        latency = 0.0
        issue = 0.0
        cu_fraction = min(busy_waves, q.subcores_per_cu) / (q.cu_count * q.subcores_per_cu)
        for name, count in instructions.items():
            unit = units.get(name, units["valu_f32"])
            latency += count * unit.true_latency_ticks / clk
            wave_work = count * unit.work_per_wave_inst
            issue = max(issue, busy_waves * wave_work / (unit.peak_rate_tops_burst * 1e6 * cu_fraction))
        return max(latency, issue)

    rows_per_wave = wave // group_lanes
    waves_per_cta = ceil(strategy.block_threads / wave)
    effective_grid = ceil(rows / (rows_per_wave * waves_per_cta))
    busy_blocks = ceil(effective_grid / q.cu_count)
    resident = occupancy.blocks_per_cu_residency
    full_cohorts, tail = divmod(busy_blocks, resident)
    cohorts = full_cohorts + int(bool(tail))
    layouts = program.get("pick_store_layouts")
    if layouts is None:
        # Legacy row contracts record a combined result width.
        layouts = [{"element_bytes": program["output_bytes_per_row"] / k, "row_stride": k}]
    live_waves = ceil(rows / rows_per_wave)
    dep_us = 0.0
    store_us = 0.0
    compute_us = 0.0
    completion_us = mem.hbm_zero_load_latency_ns / 1000
    for blocks, count in ((resident, full_cohorts), (tail, int(bool(tail)))):
        if not count:
            continue
        busy_waves = min(live_waves, blocks * waves_per_cta)
        issue_us, write_us = _pick_store_time(
            layouts, min(rows, busy_waves * rows_per_wave), rows_per_wave, busy_waves, profile)
        selection_us = phase_us(pick, busy_waves)
        pick_us = selection_us + issue_us
        # Stores may drain while the next winner is being found. The first
        # pick precedes the first write; the last write must still complete.
        picks_us = pick_us + (k - 1) * max(pick_us, write_us) + write_us
        other_compute = phase_us(pre, busy_waves) + phase_us(post, busy_waves)
        compute_us += count * (other_compute + k * selection_us)
        dep_us += count * (other_compute + picks_us
                           + mem.hbm_zero_load_latency_ns / 1000 + completion_us)
        store_us += count * k * write_us

    mem_bytes = rows * (program["input_bytes_per_row"] + program["output_bytes_per_row"])
    mem_us = max(store_us, mem_bytes / (mem.hbm_peak_bw_1r1w_vec4_gbs * 1000))
    activity = profile.native_activity_envelope(strategy.block_threads, effective_grid)
    service = max(dep_us, mem_us)
    work = pre + post
    work.update({name: count * k for name, count in pick.items()})
    return {
        "primitive": "row_topk", "rows": rows, "columns": columns, "k": k,
        "group_lanes": group_lanes, "elems_per_lane": elems_per_lane,
        "hops": hops, "shfls_per_hop": shfls_per_hop, "ordering_key_bytes": key_bytes,
        "slot_compares_per_pick": compares, "slot_selects_per_pick": selects,
        "issued_work_by_unit": {name: count * live_waves * units.get(name, units["valu_f32"]).work_per_wave_inst
                                for name, count in work.items()},
        "rows_per_wave": rows_per_wave, "effective_grid_blocks": effective_grid,
        "blocks_on_busiest_cu": busy_blocks, "residency_cohorts": cohorts,
        "predicated_wave_store_requests": live_waves * k * len(layouts),
        "scalar_stores": rows * k * len(layouts), "strided_store_service_us": store_us,
        "store_completion_us_per_cohort": completion_us, "dependent_path_us": dep_us,
        "memory_service_us": mem_us, "compute_service_us": compute_us, "empty_activity_observation": activity,
        "empty_kernel_body_us": activity["estimate_us"], "in_kernel_service_us": service,
        "body_us": activity["estimate_us"] + service,
    }
