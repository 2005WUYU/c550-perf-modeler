"""Elapsed time of a grid of synchronizing direct-to-shared producers."""
from math import ceil, prod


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


def _sample_cohort(ag_table, waves, requests, grid_per_cu, source_period):
    """Interpolate cohort cadence with lower-endpoint clamping on grid density (grid_per_cu < min_measured), returning None above max_measured, and linear tail on requests > 16."""
    def interp_grid(grid_table):
        keys = sorted((float(key), key) for key in grid_table)
        if grid_per_cu > keys[-1][0]:
            return None
        clamped_g = max(keys[0][0], grid_per_cu)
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


def _probe_working_set_bytes(a_group, g_cu, reqs, period, cu_count, wave_size, bytes_per_lane, probe_trips=80):
    """Estimate distinct global bytes touched by the unflushed 80-trip microprobe."""
    g_blocks = max(1, int(round(g_cu * cu_count)))
    half_panel_bytes = 0.5 * reqs * wave_size * bytes_per_lane
    return min(period, probe_trips) * half_panel_bytes * (a_group + ceil(g_blocks / a_group))


def producer_cohort_service(ledger, profile, full_panels):
    """Use a two-input BSM probe with the same grid, ring and source reuse.

    Interpolation of the elapsed grid includes issue and CTA waits. It competes
    with other service bounds by maximum. A hot ring and a streaming ring are
    kept explicitly to show the effect of inter-CTA address sharing.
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
    grid_per_cu = ledger["grid_blocks"] / cu_count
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

    def cadence(g_val, source_period):
        samples = [_sample_cohort(by_ring[str(a)], waves, requests, g_val, source_period)
                   for a in table["a_groups"]]
        if any(sample is None for sample in samples):
            return None
        return samples[0] + mix * (samples[1] - samples[0])

    hot_ns = cadence(grid_per_cu, table["min_source_period"])
    measured_ns = cadence(grid_per_cu, period)
    if measured_ns is None or hot_ns is None:
        return None

    # First-principles cold-pass adjustment: CTAs in the first concurrent chip wave start with cold L2,
    # and the microprobe itself must exceed 2x L2 capacity across 80 trips to reflect uncached DRAM fetches.
    wave1_frac = ledger.get("first_wave_cta_fraction")
    hbm_frac = ledger.get("cold_hbm_read_fraction")
    effective_ns = measured_ns
    l2_cap = getattr(profile.quota, "l2_cache_total_bytes", 0) or 0
    if wave1_frac is not None and hbm_frac is not None and l2_cap > 0:
        max_p = table["max_source_period"]
        a_sh, a_un = table["a_groups"][0], table["a_groups"][1]
        g_cold = max(0.5, grid_per_cu)
        ws_sh = _probe_working_set_bytes(a_sh, g_cold, requests, max_p, cu_count, table["wave_size"], table["bytes_per_lane"])
        if ws_sh > 2.0 * l2_cap:
            cold_sh = _sample_cohort(by_ring[str(a_sh)], waves, requests, g_cold, max_p)
        else:
            cold_sh = _sample_cohort(by_ring[str(a_un)], waves, requests, 1.0, max_p)
        ws_un = _probe_working_set_bytes(a_un, g_cold, requests, max_p, cu_count, table["wave_size"], table["bytes_per_lane"])
        cold_un = _sample_cohort(
            by_ring[str(a_un)], waves, requests, g_cold if ws_un > 2.0 * l2_cap else max(1.0, g_cold), max_p
        )
        if cold_sh is not None and cold_un is not None:
            cold_pass_ns = cold_sh + mix * (cold_un - cold_sh)
            cold_eff_frac = wave1_frac + (1.0 - wave1_frac) * hbm_frac
            effective_ns = max(measured_ns, (1.0 - cold_eff_frac) * hot_ns + cold_eff_frac * cold_pass_ns)

    return dict(source=table["source"], producer_group=group, shared_slots=slots, ctas_per_cu=grid_per_cu,
                wave_requests_per_panel=requests, waves_per_cta=waves, full_panels=full_panels,
                source_period=period, source_fraction=fraction, topology_fraction_range=fractions,
                address_sharing_mix=mix, hot_grid_ns_per_panel=hot_ns, grid_ns_per_panel=effective_ns,
                grid_service_us=full_panels * effective_ns / 1000,
                scope="Grid-wide producer including ready waits. Source sharing is interpolated between the "
                      "measured two-input topologies; fractional source coverage is clipped at their endpoints.")
