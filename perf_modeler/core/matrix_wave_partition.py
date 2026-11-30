"""Wave-level GEMM work when output fragments or K pairs partition a CTA's waves."""
from math import ceil


def _work(m, n, k, tile_m, tile_n, tile_k, row_groups, column_groups, k_groups,
          wave_size, fragment, pair_depth, batch_count):
    row_fragments = ceil(tile_m / fragment)
    column_fragments = ceil(tile_n / fragment)
    k_pairs = tile_k // pair_depth
    mma_per_pair = pair_depth // fragment
    grid = batch_count * ceil(m / tile_m) * ceil(n / tile_n)
    panel_steps = ceil(k / tile_k)
    panel_visits = grid * panel_steps

    # Every wave that owns an output column group needs its own copy of A.
    # B is shared across the rows owned by one wave, with the converse multiplicity.
    a_reads_per_pair = row_fragments * min(column_groups, column_fragments)
    b_reads_per_pair = column_fragments * min(row_groups, row_fragments)
    accumulators = ceil(row_fragments / row_groups) * ceil(column_fragments / column_groups)
    padded_outputs = row_fragments * column_fragments * fragment**2
    scratch_bytes = padded_outputs * k_groups * 4 if k_groups > 1 else 0
    exchange_bytes = grid * scratch_bytes
    bytes_per_wave_load = wave_size * 16
    panel_requests = sum(ceil(size * tile_k * 2 / bytes_per_wave_load) for size in (tile_m, tile_n))

    return {
        "grid_ctas": grid, "batch_count": batch_count, "tile": [tile_m, tile_n, tile_k], "wave_size": wave_size,
        "waves_per_cta": row_groups * column_groups * k_groups, "k_groups": k_groups,
        "output_owner_grid": [row_groups, column_groups], "output_fragments_live_per_wave": accumulators,
        "fp32_accumulator_registers_per_lane": (fragment**2 // wave_size) * accumulators,
        "largest_mma_chain": panel_steps * ceil(k_pairs / k_groups) * mma_per_pair,
        "global_panel_bsm_requests": panel_visits * panel_requests,
        "mma_wave_instructions": panel_visits * row_fragments * column_fragments * k_pairs * mma_per_pair,
        "operand_lds128_wave_instructions": panel_visits * (a_reads_per_pair + b_reads_per_pair) * k_pairs,
        "shared_exchange_bytes_per_cta": scratch_bytes,
        "exchange_write_bytes": exchange_bytes, "exchange_read_bytes": exchange_bytes,
        "exchange_lds128_wave_instructions": exchange_bytes // bytes_per_wave_load,
        "exchange_sts128_wave_instructions": exchange_bytes // bytes_per_wave_load,
        "cross_wave_fp32_adds": grid * padded_outputs * (k_groups - 1),
        "dependent_exchange_phases": (["last_mma", "publish_partial", "cta_visibility",
                                       "load_partial", "sum_partials"] if k_groups > 1 else []),
        "other_output_fragments_per_owner": accumulators - 1,
    }


def wave_partition_work(m, n, k, tile_m, tile_n, tile_k, row_groups, column_groups,
                        partition, *, wave_size=64, fragment=16, pair_depth=32, batch_count=1):
    """Count padded panels. Independent batches replicate CTAs, each with its own scratch."""
    if partition == "output":
        k_groups = 1
    elif partition == "within_cta_k":
        k_groups = row_groups * column_groups
        row_groups = column_groups = 1
    else:
        raise ValueError(f"Unknown MMA ownership {partition}")
    return _work(m, n, k, tile_m, tile_n, tile_k, row_groups, column_groups, k_groups,
                 wave_size, fragment, pair_depth, batch_count)


def feasible_wave_partitions(m, n, k, tile_m, tile_n, tile_k, waves, profile, occupancy, batch_count=1):
    """Describe rectangular ownership alternatives for paired BF16 fragment loads.

    Wave groups consume disjoint K pairs, then exchange FP32 partials using the retired
    panel allocation. Requests count each issued load even when batches share weights.
    """
    quota = profile.quota
    rows, columns = ceil(tile_m / 16), ceil(tile_n / 16)
    options = []
    for k_groups in range(2, min(waves, tile_k // 32) + 1):
        if waves % k_groups:
            continue
        spatial_groups = waves // k_groups
        for row_groups in range(1, min(rows, spatial_groups) + 1):
            column_groups, remainder = divmod(spatial_groups, row_groups)
            if remainder or column_groups > columns:
                continue
            work = _work(m, n, k, tile_m, tile_n, tile_k, row_groups, column_groups, k_groups,
                         quota.wave_size, 16, 32, batch_count)
            shared = max(occupancy.shared_mem_bytes_per_block, work["shared_exchange_bytes_per_cta"])
            if shared > quota.max_shared_mem_per_block_bytes:
                continue
            work["shared_bytes_per_block_with_panel_reuse"] = shared
            # This lowering uses the retired panel slab. Holding operands of a
            # different fragment during exchange needs a separate allocation or
            # a surviving register fragment; neither follows from bank bandwidth.
            work["scratch_lifetime"] = "after_final_panel_retirement"
            # This ideal bandwidth term excludes synchronization and instruction dependencies.
            moved = work["exchange_read_bytes"] + work["exchange_write_bytes"]
            work["exchange_at_bank_free_bandwidth_us"] = moved / (profile.memory.shared_bank_free_bw_gbs * 1000)
            work["timed_service_us"] = None
            options.append(work)
    return options
