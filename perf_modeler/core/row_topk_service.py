"""Hardware-calibrated latency service for wave/sub-wave row-resident top-k pipelines."""

from math import ceil


def row_topk_service(program, strategy, occupancy, profile):
    """Estimate critical path and HBM service for a fused single-kernel row top-k pipeline."""
    wave = profile.quota.wave_size
    clk = profile.quota.active_clock_mhz_burst
    units = profile.compute.units
    rows = int(program["rows"])
    columns = int(program["columns"])
    k = int(program["k"])

    # Cooperative sub-wave or full wave holding <= ~4-16 elements per lane.
    group_lanes = min(wave, max(16, 1 << (max(1, ceil(columns / 4)) - 1).bit_length()))
    elems_per_lane = ceil(columns / group_lanes)
    hops = group_lanes.bit_length() - 1

    shfl_t = units["shfl"].true_latency_ticks
    valu_t = units["valu_f32"].true_latency_ticks
    ialu_t = units["ialu_u32"].true_latency_ticks
    cvt_t = units["cvt"].true_latency_ticks if "cvt" in units else valu_t
    exp_t = units["sfu_exp2"].true_latency_ticks if "sfu_exp2" in units else valu_t
    rcp_t = units["sfu_rcp"].true_latency_ticks if "sfu_rcp" in units else valu_t

    pre_ticks = elems_per_lane * cvt_t
    if program.get("has_softmax"):
        red_ticks = (elems_per_lane - 1) * valu_t + hops * (shfl_t + valu_t)
        pre_ticks += 2.0 * red_ticks + elems_per_lane * (exp_t + 2.0 * valu_t) + rcp_t

    # A 16-bit order-preserving key plus 16-bit column index packs into one 32-bit shuffle word; wider inputs need two.
    shfls_per_hop = 1 if (float(program.get("input_elem_bytes", 4.0)) <= 2.0 and columns <= 65536) else 2
    hop_ticks = shfls_per_hop * shfl_t + 2.0 * ialu_t
    pass_ticks = elems_per_lane * (2.0 * ialu_t) + hops * hop_ticks + 2.0 * ialu_t
    topk_ticks = k * pass_ticks

    post_ticks = (rcp_t + valu_t if program.get("has_post_renorm") else 0.0) + 2.0 * ialu_t

    rows_per_wave = max(1, wave // group_lanes)
    waves_per_cta = max(1, strategy.block_threads // wave)
    rows_per_cta = rows_per_wave * waves_per_cta
    effective_grid = ceil(rows / rows_per_cta)
    residency = max(1, ceil(effective_grid / (profile.quota.cu_count * max(1, occupancy.blocks_per_cu_residency))))

    dep_us = (
        profile.memory.hbm_zero_load_latency_ns / 1000.0
        + (pre_ticks + topk_ticks + post_ticks) / clk
    ) * residency

    mem_bytes = rows * (program["input_bytes_per_row"] + program["output_bytes_per_row"])
    mem_us = mem_bytes / (profile.memory.hbm_peak_bw_1r1w_vec4_gbs * 1000.0)

    activity = profile.native_activity_envelope(strategy.block_threads, effective_grid)
    service = max(dep_us, mem_us)
    body_us = activity["estimate_us"] + service
    return {
        "primitive": "row_topk",
        "rows": rows,
        "columns": columns,
        "k": k,
        "group_lanes": group_lanes,
        "elems_per_lane": elems_per_lane,
        "hops": hops,
        "shfls_per_hop": shfls_per_hop,
        "effective_grid_blocks": effective_grid,
        "dependent_path_us": dep_us,
        "memory_service_us": mem_us,
        "empty_activity_observation": activity,
        "empty_kernel_body_us": activity["estimate_us"],
        "in_kernel_service_us": service,
        "body_us": body_us,
    }
