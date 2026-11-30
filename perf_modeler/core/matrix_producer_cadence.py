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
    by_ring = table.get("ring_cadence_ns", {}).get(f"{slots}/{group}")
    if not by_ring:
        return None
    waves = ledger["waves_per_cta"]
    requests = ledger["full_panel_bsm_wave_requests"]
    grid_per_cu = ledger["grid_blocks"] / profile.quota.cu_count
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

    def cadence(source_period):
        samples = [_sample(by_ring[str(a)], (waves, requests, grid_per_cu, source_period))
                   for a in table["a_groups"]]
        if any(sample is None for sample in samples):
            return None
        return samples[0] + mix * (samples[1] - samples[0])

    hot_ns = cadence(table["min_source_period"])
    measured_ns = cadence(period)
    if measured_ns is None or hot_ns is None:
        return None
    return dict(source=table["source"], producer_group=group, shared_slots=slots, ctas_per_cu=grid_per_cu,
                wave_requests_per_panel=requests, waves_per_cta=waves, full_panels=full_panels,
                source_period=period, source_fraction=fraction, topology_fraction_range=fractions,
                address_sharing_mix=mix, hot_grid_ns_per_panel=hot_ns, grid_ns_per_panel=measured_ns,
                grid_service_us=full_panels*measured_ns/1000,
                scope="Grid-wide producer including ready waits. Source sharing is interpolated between the "
                      "measured two-input topologies; fractional source coverage is clipped at their endpoints.")
