"""Resource envelopes for grouped matrix products with known per-group row counts."""
from math import ceil


def grouped_matrix_work(rows_by_group, n, k, dtype, profile, *, distinct_input_rows=None,
                        row_tile=None, packed_row_capacity=None, weight_output=False):
    """Count independent expert weights once, and expose the cost of tile tails.

    Inputs and weights are assumed dense. The supply rates are device microprobe
    observations. They do not certify an absolute bound or price scheduling.
    """
    rows = tuple(rows_by_group)
    active = sum(r > 0 for r in rows)
    assignments = sum(rows)
    unique_inputs = assignments if distinct_input_rows is None else distinct_input_rows
    element_bytes = dtype.bytes_exact
    weights = active * n * k * element_bytes
    read_bytes = weights + unique_inputs * k * element_bytes + (assignments * 4 if weight_output else 0)
    write_bytes = assignments * n * element_bytes
    memory = profile.memory
    result = {
        "routing_assignments": assignments, "active_experts": active,
        "cold_weight_bytes": weights, "compulsory_read_bytes": read_bytes, "output_bytes": write_bytes,
        "useful_flops": 2 * assignments * n * k,
        "cold_weight_service_us": weights / memory.hbm_peak_bw_read_only_vec4_gbs / 1e3,
        "rate_scope": "Empirical vector bandwidth and burst MMA from this device profile. Cold weights require no prior cache residency.",
    }
    unit = profile.compute.units.get("mma_" + dtype.value)
    if unit is None or unit.mma_tile_mnk is None:
        return result
    hm, hn, hk = unit.mma_tile_mnk
    result["useful_compute_service_us"] = result["useful_flops"] / unit.peak_rate_tops_burst / 1e6
    options = []
    for bm in (row_tile,) if row_tile else (hm, 2*hm, 4*hm):
        blocks = sum(ceil(r / bm) for r in rows)
        padded_rows = blocks * bm
        launched_rows = ceil(packed_row_capacity / bm) if packed_row_capacity is not None else blocks
        for bn in (2*hn, 4*hn, 8*hn):
            n_blocks = ceil(n / bn)
            grid = blocks * n_blocks
            issued = 2 * padded_rows * n_blocks * bn * ceil(k / hk) * hk
            panel_bytes = (assignments * k * n_blocks + blocks * n * k) * element_bytes
            envelope = max(read_bytes / memory.hbm_peak_bw_read_only_vec4_gbs / 1e3,
                           write_bytes / memory.hbm_peak_bw_write_only_gbs / 1e3,
                           panel_bytes / memory.l2_hot_read_bw_gbs / 1e3,
                           issued / unit.peak_rate_tops_burst / 1e6 * max(1, profile.quota.cu_count / max(grid, 1)))
            options.append({"block_m": bm, "block_n": bn, "block_k": 4*hk,
                            "padded_flops": issued, "cta_panel_read_bytes": panel_bytes,
                            "active_grid_ctas": grid, "launch_grid_ctas": n_blocks * launched_rows,
                            "padded_rows": padded_rows, "padding_rows": padded_rows - assignments,
                            "active_expert_blocks": blocks, "empirical_envelope_us": envelope})
    selected = min(options, key=lambda v: (v["empirical_envelope_us"], v["cta_panel_read_bytes"],
                                           v["padding_rows"], v["block_n"]))
    return {**result, "options": options, "selected": selected}
