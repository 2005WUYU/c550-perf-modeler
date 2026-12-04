"""Service times for cooperative matrix-panel producers."""
from math import ceil, prod
from typing import NamedTuple


class StagedOperand(NamedTuple):
    grid_bytes: int
    min_cta_bytes: int
    max_cta_bytes: int
    min_cta_waits: int
    max_cta_waits: int


def ldg_sts_producer_service(ledger, operands, payload, shared_read_bytes, traffic, profile, occ,
                             panels_per_wait, memory_service_us):
    """Price LDG to VGPR, scoreboard readiness and STS on the consuming CU.

    An immediate copy waits for each vector batch issued by the same wave. A
    prefetch can issue independent operand reads together before publishing the
    panel. Other waves and resident CTAs can wait concurrently. Only the CTA
    dependency chain repeats for successive residency cohorts.
    """
    grid = occ.grid_blocks
    largest = max(payload / grid, sum(op.max_cta_bytes for op in operands))
    smallest = sum(op.min_cta_bytes for op in operands)
    if ledger["uniform_native_tiles"]:
        smallest = largest
    bytes_per_cu = max(payload / occ.active_cu_count, largest, smallest * occ.max_blocks_on_busiest_cu)
    cu_count = profile.quota.cu_count
    shared_bytes_per_us = 1000 * profile.memory.shared_bank_free_bw_gbs / cu_count
    store_us = bytes_per_cu / shared_bytes_per_us
    # Both probes transfer one global read and one global write. The staged
    # copy adds one STS and one LDS for those same bytes. Their time difference
    # per byte estimates the local cost of publishing a byte through VGPRs.
    # The actual matrix load pays its own cache, alignment and concurrency costs.
    local_ns_per_byte = 1 / profile.movement.ldg_sts_bw_gbs - 1 / profile.movement.sm_copy_bw_gbs
    publish_us = max(store_us, bytes_per_cu * cu_count * local_ns_per_byte / 1000)
    movement_us = memory_service_us + publish_us
    read_us = shared_read_bytes / (occ.active_cu_count * shared_bytes_per_us)
    operand_us = ledger.get("shared_operand_issue", {}).get("service_us", 0.0)
    shared_port_us = store_us + max(read_us, operand_us)

    panels = ledger["k_iterations_per_cta"]
    shortest_panels = min(ledger["split_count_by_k_iterations"])
    if panels_per_wait is None and operands:
        waits = max(panels, sum(op.max_cta_waits for op in operands))
        shortest_waits = max(shortest_panels, sum(op.min_cta_waits for op in operands))
    else:
        waits = ceil(panels / (panels_per_wait or 1))
        shortest_waits = ceil(shortest_panels / (panels_per_wait or 1))
    read_bytes = traffic.hbm_read_bytes + traffic.l2_only_bytes
    cold = traffic.hbm_read_bytes / read_bytes if read_bytes else 0.0
    latency_ns = cold * profile.memory.hbm_zero_load_latency_ns + (1 - cold) * profile.memory.l2_hit_latency_ns
    wait_us = waits * latency_ns / 1000
    # A CU may see one longest CTA or multiple cohorts of shorter tiles.
    # Each must complete its load and publish the panel through shared memory.
    longest_us = wait_us + largest / shared_bytes_per_us
    shortest_us = shortest_waits * latency_ns / 1000 + smallest / shared_bytes_per_us
    dependency_us = max(longest_us, ledger["residency_cohorts_on_busiest_cu"] * shortest_us)
    return dict(staged_bytes=payload, staged_bytes_on_busiest_cu=bytes_per_cu,
                movement_bw_gbs=profile.movement.ldg_sts_bw_gbs, movement_us=movement_us,
                memory_service_us=memory_service_us, register_publish_us=publish_us,
                shared_store_us=store_us, shared_port_us=shared_port_us,
                waits_per_critical_cta=waits, mean_load_latency_ns=latency_ns,
                one_cta_wait_us=wait_us, wave_dependency_service_us=dependency_us,
                service_us=max(movement_us, shared_port_us, dependency_us))


def _sample(table, coordinates):
    """Linear interpolation along each axis within the measured hardware grid."""
    if not coordinates:
        return table
    coordinate, *rest = coordinates
    keys = sorted((float(key), key) for key in table)
    if not keys[0][0] <= coordinate <= keys[-1][0]:
        return None
    for position, (right, key) in enumerate(keys):
        if coordinate == right:
            return _sample(table[key], rest)
        if coordinate < right:
            left, previous = keys[position - 1]
            lower = _sample(table[previous], rest)
            upper = _sample(table[key], rest)
            if lower is None or upper is None:
                return None
            return lower + (upper - lower) * (coordinate - left) / (right - left)


def panel_source_fraction(operands, par_axes, red, tiles, splits, by_operand, grid):
    """Fraction of panel sources that differ between CTAs at the same K step.

    A physical zero stride is already excluded from the varying axes. Weight
    the two sources using their issued vector requests. The table models two
    row-major 16-bit operands packed along K, including batched/broadcast data.
    """
    weighted, requests = 0, 0
    # Only the two K-panel streams issue these producer requests. A fused
    # epilogue can read other tensors, such as a bias vector, after the K loop.
    operands = [operand for operand in operands if operand[0] in by_operand]
    if len(operands) != 2:
        return None
    for name, _, varying, contiguous, element_bytes in operands:
        if red.name not in contiguous or element_bytes != 2:
            return None
        groups = splits * prod(ceil(axis.extent / tiles.get(axis.name, axis.extent))
                               for axis in par_axes if axis.name in varying)
        issued = by_operand[name].get(16, 0)
        weighted += groups * issued
        requests += issued
    return weighted / (grid * requests) if requests else None


def _sample_cohort(ag_table, waves, requests, grid_per_cu, source_period, *, density_floor=False):
    """Interpolate the probe; a density floor can price a measured subset of a larger grid."""
    def interp_grid(grid_table):
        keys = sorted((float(key), key) for key in grid_table)
        if grid_per_cu > keys[-1][0] and not density_floor:
            return None
        clamped_g = max(keys[0][0], min(keys[-1][0], grid_per_cu))
        for pos, (right, key) in enumerate(keys):
            if clamped_g == right:
                return _sample(grid_table[key], (source_period,))
            if clamped_g < right:
                left, previous = keys[pos - 1]
                lower = _sample(grid_table[previous], (source_period,))
                upper = _sample(grid_table[key], (source_period,))
                if lower is None or upper is None:
                    return None
                return lower + (upper - lower) * (clamped_g - left) / (right - left)

    def interp_requests(req_table):
        keys = sorted((float(key), key) for key in req_table)
        if requests < keys[0][0]:
            return interp_grid(req_table[keys[0][1]])
        if requests > keys[-1][0]:
            if len(keys) < 2:
                return None
            r0, k0 = keys[-2]
            r1, k1 = keys[-1]
            v0, v1 = interp_grid(req_table[k0]), interp_grid(req_table[k1])
            if v0 is None or v1 is None:
                return None
            slope = max(0.0, (v1 - v0) / (r1 - r0))
            return v1 + slope * (requests - r1)
        for pos, (right, key) in enumerate(keys):
            if requests == right:
                return interp_grid(req_table[key])
            if requests < right:
                left, previous = keys[pos - 1]
                lower, upper = interp_grid(req_table[previous]), interp_grid(req_table[key])
                if lower is None or upper is None:
                    return None
                return lower + (upper - lower) * (requests - left) / (right - left)

    def interp_waves(wave_table):
        keys = sorted((float(key), key) for key in wave_table)
        if not keys[0][0] <= waves <= keys[-1][0]:
            return None
        for pos, (right, key) in enumerate(keys):
            if waves == right:
                return interp_requests(wave_table[key])
            if waves < right:
                left, previous = keys[pos - 1]
                lower, upper = interp_requests(wave_table[previous]), interp_requests(wave_table[key])
                if lower is None or upper is None:
                    return None
                return lower + (upper - lower) * (waves - left) / (right - left)

    return interp_waves(ag_table)


def residency_cohorts(grid_blocks, cu_count, blocks_per_cu):
    """Yield (CTAs in one chip-wide resident wave, repetitions) in execution order."""
    capacity = cu_count * blocks_per_cu
    full, tail = divmod(grid_blocks, capacity)
    if full:
        yield capacity, full
    if tail:
        yield tail, 1


def producer_cohort_service(ledger, profile, full_panels, *, full_issue_waves=None):
    """Accumulate elapsed BSM probe times for sequential resident waves.

    A raw probe ledger without residency metrics describes one resident wave.
    With full_issue_waves, narrow CTAs also carry a same-work reference bound.
    """
    table = (profile.compute.matrix_load_issue or {}).get("bsm_producer_cohorts")
    if not table or full_panels < 2 or ledger["wave_size"] != table["wave_size"]:
        return None
    schedule = ledger["producer_schedule"]
    slots = schedule["shared_slots"]
    group = schedule["panels_per_wait"]
    ring_table = table.get("ring_cadence_ns", {})
    by_ring = ring_table.get(f"{slots}/{group}")
    if not by_ring and slots == 1 and group == 1:
        by_ring = ring_table.get("2/1")
    if not by_ring and slots == group and slots > 2:
        by_ring = ring_table.get("2/2")
    if not by_ring:
        return None
    waves = ledger["waves_per_cta"]
    requests = ledger.get("padded_full_panel_bsm_wave_requests") or ledger["full_panel_bsm_wave_requests"]
    cu_count = profile.quota.cu_count
    period = min(ledger["k_iterations_per_cta"], table["max_source_period"])
    fraction = ledger.get("distinct_panel_source_fraction")
    strides = ledger["cache_line_footprint"]["operands"].values()
    if fraction is None or any(operand["outer_stride_bytes"] % table["bytes_per_lane"] for operand in strides):
        return None

    # The two calibration topologies have eight or one distinct A panels and
    # one B panel for each column group. Count their unique vector addresses
    # at the target grid size, then interpolate the amount of measured sharing.
    grid = ledger["grid_blocks"]
    fractions = [(a + ceil(grid / a)) / (2 * grid) for a in table["a_groups"]]
    spread = fractions[1] - fractions[0]
    mix = max(0.0, min(1.0, (fraction - fractions[0]) / spread)) if spread else 0.0

    # Pack narrow CTAs into a reference CTA with one wave per subcore.
    # Increasing its requests/CTA and reducing CTAs/CU by reciprocal factors
    # preserves both requests per wave and total requests in the resident grid.
    reference_scale = full_issue_waves / waves if full_issue_waves and waves < full_issue_waves else 1.0
    geometries = [(waves, requests, 1.0)]
    if reference_scale > 1:
        geometries.append((full_issue_waves, requests * reference_scale, reference_scale))

    def cadence(g_val, source_period):
        bounds = []
        for probe_waves, probe_requests, scale in geometries:
            samples = [_sample_cohort(by_ring[str(a)], probe_waves, probe_requests, g_val / scale,
                                      source_period, density_floor=scale > 1) for a in table["a_groups"]]
            if all(sample is not None for sample in samples):
                bounds.append(samples[0] + mix * (samples[1] - samples[0]))
        return max(bounds, default=None)

    batches = ((grid, 1),)
    if ledger.get("residency_cohorts_on_busiest_cu", 1) > 1:
        batches = residency_cohorts(grid, cu_count, ledger["resident_blocks_on_busiest_cu"])
    cohorts = []
    grid_ns = hot_grid_ns = 0.0
    hbm_frac = ledger.get("cold_hbm_read_fraction")
    for blocks, repeats in batches:
        # The probe times the whole grid. Its density axis includes the lower
        # chip contention of a partial wave, with the ready wait still in full.
        density = blocks / cu_count
        hot = cadence(density, table["min_source_period"])
        measured = cadence(density, period)
        if measured is None or hot is None:
            return None
        first = steady = measured
        if hbm_frac is not None:
            # A longer address period proxies a cold first pass. Keep the
            # same address sharing and active grid at both cache endpoints.
            streaming = cadence(density, table["max_source_period"])
            if streaming is not None:
                steady = max(measured, hot + hbm_frac * (streaming - hot))
                first = max(steady, streaming) if not cohorts else steady
        elapsed = first + (repeats - 1) * steady
        grid_ns += elapsed
        hot_grid_ns += repeats * hot
        cohorts.append(dict(grid_ctas=blocks, active_cus=min(blocks, cu_count),
                            ctas_per_cu=ceil(blocks / cu_count), probe_grid_per_cu=density, repetitions=repeats,
                            total_service_us=full_panels * elapsed / 1000))
        if reference_scale > 1:
            cohorts[-1]["full_issue_reference"] = dict(
                waves_per_cta=full_issue_waves, wave_requests_per_panel=requests * reference_scale,
                grid_per_cu=density / reference_scale)

    return dict(source=table["source"], producer_group=group, shared_slots=slots, ctas_per_cu=grid / cu_count,
                wave_requests_per_panel=requests, waves_per_cta=waves, full_panels=full_panels,
                source_period=period, source_fraction=fraction, topology_fraction_range=fractions,
                address_sharing_mix=mix, hot_grid_ns_per_panel=hot_grid_ns, grid_ns_per_panel=grid_ns,
                grid_service_us=full_panels * grid_ns / 1000, cohorts=cohorts,
                scope="Sum of resident-wave producer times including ready waits. Source sharing is "
                      "interpolated between the measured two-input topologies.")
