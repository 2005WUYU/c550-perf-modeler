"""FP32 partial states and a wave-owned merge for a sequence-partitioned online reduction."""

from math import ceil

from .matrix_issue import _load_rate


def split_attention_layout(detail, value_tile, split_count):
    """Each independent value stripe publishes its own maximum and denominator."""
    rows = detail["query_heads"] * detail["query_length"] * len(detail["priced_seq_lens"])
    width = detail["value_width"]
    stripes = ceil(width / value_tile)
    numerators = rows * split_count * width * 4
    statistics = rows * stripes * split_count * 2 * 4
    return {
        "rows": rows, "value_width": width, "value_tile": value_tile, "output_stripes": stripes,
        "split_count": split_count, "state_dtype": "fp32", "numerator_bytes": numerators,
        "row_statistic_bytes": statistics, "workspace_bytes": numerators + statistics,
    }


def combine_attention_service(layout, profile, *, sustained):
    """One wave per (row, stripe) merges (maximum, denominator, unnormalized numerator).

    Lanes reduce the split maxima to M=max(m_s). If the split count exceeds one
    wave, a second streaming pass reloads maxima alongside denominators instead
    of retaining every split in registers. A second tree sums exp(m_s-M)*l_s. The wave
    broadcasts each split weight to its channel owners, which accumulate the
    corresponding FP32 vector and normalize once. All-masked rows use a finite
    reference maximum and a unit denominator so their zero numerator stays zero.
    """
    quota, memory, units = profile.quota, profile.memory, profile.compute.units
    wave = quota.wave_size
    rows, width, tile = layout["rows"], layout["value_width"], layout["value_tile"]
    splits = layout["split_count"]
    grid = rows * layout["output_stripes"]
    active_cus = min(grid, quota.cu_count)
    active_waves = min(grid, active_cus * min(quota.max_blocks_per_cu, quota.max_waves_per_cu))
    cu_fraction = active_cus / quota.cu_count
    batches = ceil(splits / wave)
    levels = (min(splits, wave) - 1).bit_length()
    full, tail = divmod(width, tile)
    channel_waves = rows * (full * ceil(tile / wave) + ceil(tail / wave))
    reduced_lanes = 1 << levels
    normalization_broadcasts = rows * (full * (min(tile, wave) > reduced_lanes)
                                        + (min(tail, wave) > reduced_lanes))

    # Each wave processes batches of split statistics, then channel packs.
    # For a masked row, compare the common maximum and select the two neutral values.
    instructions = {
        "shfl": grid * (2 * levels + splits) + normalization_broadcasts,
        "valu_f32": grid * (2 * (batches - 1 + levels) + 3 * batches + 3) + channel_waves,
        "sfu_exp2": grid * batches, "sfu_rcp": grid,
        "vfma_f32": splits * channel_waves,
    }
    if layout["output_element_bytes"] < 4:
        instructions["cvt"] = channel_waves
    work = {unit: count * units[unit].work_per_wave_inst for unit, count in instructions.items()}
    # Keep the unpadded scalar arithmetic separate from the masked wave slots.
    # Every stripe owns one scalar maximum, denominator and reciprocal.
    scalar_work = {
        "valu_f32": grid * (2 * (splits - 1) + 3 * splits + 3) + rows * width,
        "sfu_exp2": grid * splits, "sfu_rcp": grid, "vfma_f32": 2 * splits * rows * width,
    }
    if "cvt" in instructions:
        scalar_work["cvt"] = rows * width
    peak = {unit: (units[unit].peak_rate_tops_sustained if sustained else units[unit].peak_rate_tops_burst)
            for unit in work}
    arithmetic_fraction = min(cu_fraction, active_waves / (quota.cu_count * quota.subcores_per_cu))
    arithmetic = max(n / (peak[unit] * arithmetic_fraction * 1e6) for unit, n in work.items())

    reread_maxima = splits > wave
    extra_maximum_read_bytes = grid * splits * 4 if reread_maxima else 0
    reads = (2 + int(reread_maxima)) * grid * batches + splits * channel_waves
    points = (profile.compute.matrix_load_issue or {}).get("requests_per_us", {}).get("ldg", {}).get("4")
    issue = reads / (_load_rate(points, active_waves / active_cus)[0] * cu_fraction) if points else 0.0
    # Only the shuffle results and arithmetic depend on the first load. The
    # denominator reduction can overlap the chain of weighted numerator FMAs.
    ticks = {unit: units[unit].true_latency_ticks for unit in work}
    tree_ticks = (batches - 1) * ticks["valu_f32"] + levels * (ticks["shfl"] + ticks["valu_f32"])
    weight_ready = tree_ticks + 4 * ticks["valu_f32"] + ticks["sfu_exp2"]
    denominator = tree_ticks + 2 * ticks["valu_f32"] + ticks["sfu_rcp"]
    if normalization_broadcasts:
        denominator += ticks["shfl"]
    numerator = ticks["shfl"] + splits * ticks["vfma_f32"]
    dependent_ticks = weight_ready + max(denominator, numerator) + ticks["valu_f32"] + ticks.get("cvt", 0)
    clock = quota.active_clock_mhz_sustained if sustained else quota.active_clock_mhz_burst
    cold = layout["partial_hbm_bytes"] > 0
    first_load_us = (memory.hbm_zero_load_latency_ns if cold else memory.l2_hit_latency_ns) / 1000
    hbm_read = layout["partial_hbm_bytes"]
    hbm_write = layout["output_hbm_write_bytes"]
    l2 = layout["partial_l2_bytes"] + layout["output_l2_write_bytes"]
    # First-pass maxima of the resident row-stripes form the reuse window.
    # A fitting workspace already supplies both passes from cache.
    maxima_hot = not cold or active_waves * splits * 4 <= quota.l2_cache_total_bytes
    hbm_read += 0 if maxima_hot else extra_maximum_read_bytes
    l2 += extra_maximum_read_bytes if maxima_hot else 0
    # The second pass also fetches the previously unread denominators.
    cohort_count = ceil(grid / active_waves)
    dependent = cohort_count * ((1 + int(reread_maxima)) * first_load_us + dependent_ticks / clock)
    # Distinct hierarchy levels overlap. For a short grid, Little's law uses
    # the measured in-flight byte window per issuing wave.
    inflight_bytes = active_waves * memory.inflight_bytes_per_wave_base
    hbm_bw = memory.hbm_peak_bw_1r1w_scalar_gbs
    transfer = max((hbm_read + hbm_write) / (1000 * hbm_bw),
                   l2 / (1000 * memory.l2_hot_read_bw_gbs),
                   hbm_read * memory.hbm_zero_load_latency_ns / (1000 * inflight_bytes),
                   (l2 - layout["output_l2_write_bytes"]) * memory.l2_hit_latency_ns / (1000 * inflight_bytes))
    service = max(transfer, issue, arithmetic, dependent)
    ideal = max(arithmetic * arithmetic_fraction,
                (hbm_read + hbm_write) / (1000 * memory.hbm_peak_bw_1r1w_vec4_gbs),
                l2 / (1000 * memory.l2_hot_read_bw_gbs))
    activity = profile.native_activity_envelope(wave, grid)
    return {
        "grid_blocks": grid, "block_threads": wave, "active_compute_units": active_cus,
        "workspace_read_bytes": layout["workspace_bytes"] + extra_maximum_read_bytes,
        "extra_maximum_read_bytes": extra_maximum_read_bytes, "output_write_bytes": hbm_write + layout["output_l2_write_bytes"],
        "hbm_read_bytes": hbm_read, "hbm_write_bytes": hbm_write, "l2_bytes": l2,
        "scalar_work_by_unit": scalar_work, "issued_work_by_unit": work,
        "wave_load_requests": reads, "wave_store_requests": channel_waves,
        "memory_service_us": max(transfer, issue), "compute_service_us": arithmetic,
        "dependency_us": dependent, "empty_activity_observation": activity,
        "in_kernel_service_us": service, "ideal_resource_us": ideal, "body_us": service + activity["estimate_us"],
    }
