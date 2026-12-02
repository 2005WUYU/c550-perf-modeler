"""Wave-level issue and finite buffer occupancy for a tiled matrix contraction."""
import math
from collections import Counter
from dataclasses import replace
from itertools import product
from functools import lru_cache

from .matrix_cache_lines import matrix_cache_lines
from .matrix_producer_cadence import panel_source_fraction, producer_cohort_service
from .matrix_wave_partition import feasible_wave_partitions
from ..schemas.types import MovementEngine, ResidencePolicy, SwizzleMode, WaitPolicy, WaveRoleMode


def _tiled_fragments(extent, tile, atom):
    """Count fragments in independently issued CTAs, including a partial last tile."""
    full, tail = divmod(extent, tile)
    return full * math.ceil(tile / atom) + math.ceil(tail / atom)


def _tile_extents(extent, tile):
    full, tail = divmod(extent, tile)
    return [(tile, full)] + ([(tail, 1)] if tail else [])


def _matrix_operands(spec, dag, stage, strategy, unfused):
    """Keep broadcast dimensions absent from the physical address and fused on-chip edges off the LSU."""
    contracts = spec.tensor_map()
    operands = []
    for access in stage.accesses:
        if "read" not in access.access_mode or access.tensor_name not in contracts:
            continue
        tensor = contracts[access.tensor_name]
        # Broadcast batch dimensions may be present in indexed_axes even when the
        # underlying matrix is rank two. Align shape and strides from the right.
        axes = access.indexed_axes[-len(tensor.shape):]
        strides = tensor.physical_strides
        varying = {axis for i, (axis, size) in enumerate(zip(axes, tensor.shape))
                   if size > 1 and (not strides or strides[i] != 0)}
        contiguous = ([axis for axis, stride in zip(axes, strides) if stride == 1]
                      if strides else list(axes[-1:]))
        operands.append((tensor.name, access.indexed_axes, varying, contiguous,
                         access.bytes_per_point or tensor.dtype.bytes_exact))
    residence = strategy.residence_dict()
    bound_inputs = {entry[0] for entry in operands}
    for edge in dag.edges:
        if (edge.edge_id not in bound_inputs and edge.dst_stage_id == stage.stage_id and edge.src_stage_id != stage.stage_id
                and (unfused or residence.get(edge.edge_id) in (ResidencePolicy.MATERIALIZE_GLOBAL,
                                                                 ResidencePolicy.REREAD_SOURCE))):
            axes = edge.indexed_axes
            operands.append((edge.edge_id, axes, set(axes), list(axes[-1:]),
                             edge.elements_per_point * edge.elem_dtype.bytes_exact))
    return operands


def _packed_projection_loads(par_axes, red, tiles, split, wave_size, lane_width, operands):
    """Count an aligned packed schedule over physical operand rows and separate CTA/panel tails."""
    m, n = par_axes[-2:]
    kbase, extra = divmod(red.extent, split)
    k_tile = tiles.get(red.name, red.extent)
    groups = []
    for axis in par_axes:
        groups.append(_tile_extents(axis.extent, tiles.get(axis.name, axis.extent)))
    totals, by_operand, full, full_bsm = Counter(), {}, 0, 0
    for name, indexed, varying, contiguous, elem_bytes in operands:
        if red.name not in indexed or (m.name in indexed) == (n.name in indexed):
            continue
        # A contiguous interval can be vectorized along the operand's own storage
        # order. If both panel axes are strided each active lane uses one scalar.
        contiguous_axis = next((a for a in contiguous if a in varying and a in (m.name, n.name, red.name)), None)
        counters = Counter()
        full_panel_reads = full_panel_bsm = 0
        for lengths in product(*groups):
            sizes = {a.name: item[0] for a, item in zip(par_axes, lengths)}
            ctas = math.prod(item[1] for item in lengths)
            for span, copies in ((kbase, split - extra), (kbase + 1, extra)):
                for depth, repeats in _tile_extents(span, k_tile):
                    if not (ctas and copies and repeats):
                        continue
                    sizes[red.name] = depth
                    rows = math.prod(size for axis, size in sizes.items() if axis in varying and axis != contiguous_axis)
                    run = sizes.get(contiguous_axis, 1) if contiguous_axis in varying else 1
                    remaining = math.ceil(run * elem_bytes)
                    width = lane_width if contiguous_axis else max(1, math.ceil(elem_bytes))
                    issued = bsm_issued = 0
                    while remaining:
                        vectors, remaining = divmod(remaining, width)
                        requests = math.ceil(rows * vectors / wave_size)
                        if requests:
                            counters[width] += requests * ctas * copies * repeats
                            issued += requests
                            if width == 16:
                                bsm_issued = requests
                        width //= 2
                    full_panel_reads = max(full_panel_reads, issued)
                    if depth == k_tile:
                        full_panel_bsm = max(full_panel_bsm, bsm_issued)
        totals.update(counters)
        by_operand[name] = dict(counters)
        full += full_panel_reads
        full_bsm += full_panel_bsm
    return totals, by_operand, full, full_bsm


def _load_rate(points, active_waves):
    """Interpolate between measured resident-wave counts; outside use an explicitly labelled estimate."""
    ordered = sorted((float(waves), rate) for waves, rate in points.items())
    first_waves, first_rate = ordered[0]
    if active_waves < first_waves:
        return first_rate * active_waves / first_waves, "linear_below_measured_waves"
    previous_waves, previous_rate = ordered[0]
    for waves, rate in ordered:
        if active_waves == waves:
            return rate, "measured_wave_count"
        if active_waves < waves:
            fraction = (active_waves - previous_waves) / (waves - previous_waves)
            return previous_rate + fraction * (rate - previous_rate), "between_measured_waves"
        previous_waves, previous_rate = waves, rate
    return previous_rate, "highest_measured_wave_count"


@lru_cache(maxsize=256)
def _mma_shared_bank_rounds(width, swizzled, banks, word_bytes, phase_lanes):
    """Services for two packed 64-bit operands of one native BF16 MMA wave.

    Count distinct words per bank to allow broadcasts. Logical lane rows repeat
    in each 16-lane quarter; higher lane bits select four consecutive BF16 words.
    """
    vectors = width // 8
    stripe_mask = (vectors & -vectors) - 1
    services = 0
    for first in range(0, 64, phase_lanes):
        words = [set() for _ in range(banks)]
        for lane in range(first, first + phase_lanes):
            row, k = lane % 16, (lane // 16) * 4
            vector = k // 8 ^ (row & stripe_mask if swizzled else 0)
            start = (row * width + 8 * vector + k % 8) * 2 // word_bytes
            for word in range(start, start + 8 // word_bytes):
                words[word % banks].add(word)
        services += max(map(len, words))
    return 2 * services


def mma_fragment_loads(rows, columns, column_pitch, waves):
    """Packed A and B fragments needed by round-robin owners at one K step.

    Consecutive columns use consecutive waves. Advancing a row moves its owner
    by column_pitch modulo waves. Only registers of that same wave are reused.
    """
    a_loads = rows * min(columns, waves)
    row_period = waves // math.gcd(column_pitch, waves)
    b_loads = columns * min(rows, row_period)
    return a_loads, b_loads


def grid_fragment_loads(rows, columns, row_waves, column_waves):
    """Count operand fragments kept by a rectangular group of accumulator owners."""
    return rows * min(columns, column_waves), columns * min(rows, row_waves)


@lru_cache(maxsize=256)
def mma_owner_grid(rows, columns, waves):
    """Choose register reuse at the same maximum number of live accumulators per wave.

    A wave can retain an A fragment across the columns it owns and a B fragment
    across its rows. Compare the existing linear owner map with factorizations
    of the available waves; ties retain the linear map. None denotes that map.
    """
    best = sum(mma_fragment_loads(rows, columns, columns, waves))
    capacity = math.ceil(rows * columns / waves)
    result = None
    for row_waves in range(1, min(rows, waves) + 1):
        if waves % row_waves:
            continue
        column_waves = waves // row_waves
        if column_waves > columns:
            continue
        if math.ceil(rows / row_waves) * math.ceil(columns / column_waves) > capacity:
            continue
        loads = sum(grid_fragment_loads(rows, columns, row_waves, column_waves))
        if loads < best:
            best = loads
            result = (row_waves, column_waves)
    return result


def _compare_packed_feed(ledger, probe, quota, occ, waves, width, swizzled, scalar_steps,
                         pair_steps, critical_scalar_steps, critical_pair_steps, kept_columns):
    """Cost two K16s per LDS128 from a separately measured K32 and register-only recurrence."""
    layout = "xor" if swizzled else "linear"
    points = probe["ns_per_k_pair_by_tile_k"].get(str(width), {}).get(layout)
    if not points or not scalar_steps:
        return
    # This schedule keeps one A and the reusable B fragments for another MMA.
    extra_registers = 2 * (1 + kept_columns)
    granularity = quota.register_alloc_granularity
    if waves * quota.wave_size == 256 and quota.register_alloc_granularity_256thr:
        granularity = quota.register_alloc_granularity_256thr
    packed_regs = math.ceil((occ.live_registers_per_thread + extra_registers) / granularity) * granularity
    packed_residency = min(occ.blocks_per_cu_residency,
                           quota.registers_per_cu // (packed_regs * waves * quota.wave_size))
    scalar_loads = ledger["a_fragment_wave_loads"] + ledger["b_fragment_wave_loads"]
    paired_loads = scalar_loads // scalar_steps * pair_steps
    # Adding a register-limited execution wave affects the whole pipeline; its
    # timing needs the occupancy calculator. Keep the resource demand visible.
    scalar_eta = ledger["service_us"]
    options = {"lds64": dict(wave_reads=scalar_loads, lane_bytes=8, service_us=scalar_eta),
               "lds128": dict(wave_reads=paired_loads, lane_bytes=16,
                              extra_live_registers=extra_registers, blocks_per_cu=packed_residency)}
    ledger.update(selected_feed="lds64", feed_candidates=options, feed_probe=probe["source"])
    packed = options["lds128"]
    if packed_regs > quota.max_registers_per_thread or packed_residency < min(
            occ.blocks_per_cu_residency, occ.max_blocks_on_busiest_cu):
        packed["service_scope"] = "different_residency_or_spill"
        return
    # Equal number of MMA instructions per K32; remove the common register-only
    # recurrence before scaling the old LDS64 service demand per issued read.
    active = min(occ.active_waves_per_cu, waves * occ.grid_blocks / occ.active_cu_count)
    slopes = {name: _load_rate({w: value[name] for w, value in points.items()}, active)[0]
              for name in ("lds64", "lds128", "register")}
    old = slopes["lds64"] - slopes["register"]
    new = slopes["lds128"] - slopes["register"]
    if min(old, new) <= 0:
        packed["service_scope"] = "shared_increment_unresolved"
        return
    # A packed K32 of the probe has 2 shared reads; an unpacked one has 4.
    critical_ratio = max(pair_steps / scalar_steps, critical_pair_steps / critical_scalar_steps)
    cost = scalar_eta * (2 * new / old) * critical_ratio
    packed.update(service_us=cost, service_scope="probe_relative_shared_issue",
                  measured_waves=active, ns_per_k_pair=slopes)
    if cost < scalar_eta:
        ledger.update(selected_feed="lds128", service_us=cost)


def _panel_probe_times(probe, waves, requests):
    points = probe["by_cta_waves"]
    # Outside measured concurrency an untested wave count does not set a
    # time floor. Within it, interpolate between independently measured CTAs.
    counts = sorted(int(k) for k in points)
    if not counts[0] <= waves <= counts[-1]:
        return {}
    times = {}
    for schedule in ("serial", "paired"):
        panel = {w: points[str(w)][schedule]["setup_ns"] +
                 requests * points[str(w)][schedule]["ns_per_wave_request"] for w in counts}
        times[schedule] = _load_rate(panel, waves)[0]
    return times


def single_bank_chain_cost(probe, waves, hot_panels, ns_per_panel, k_fragments, groups,
                           mma_latency_ticks, clock_mhz):
    """One CTA must stop producing while it consumes the current bank.

    For each group, leave its last MMA in flight. All earlier dependent MMA
    issues for the same output have to retire before the last one can issue.
    Remove the entire empty-rendezvous slope from the producer measurement.
    These two intervals are disjoint on this CTA. Other CTAs may make progress.
    """
    waits = {int(w): point["empty_wait_ns_per_panel"] for w, point in probe["by_cta_waves"].items()
             if "empty_wait_ns_per_panel" in point}
    if not waits or not min(waits) <= waves <= max(waits):
        return None
    empty_ns = _load_rate(waits, waves)[0]
    transfer_us = hot_panels * max(0., ns_per_panel - empty_ns) / 1000
    dependent_edges = max(0, k_fragments - groups)
    chain_us = dependent_edges * mma_latency_ticks / clock_mhz
    return dict(hot_transfer_excluding_empty_wait_us=transfer_us, dependent_mma_edges=dependent_edges,
                within_group_accumulator_dependency_us=chain_us, one_cta_us=transfer_us + chain_us,
                empty_wait_ns_per_panel=empty_ns)


def panel_group_service(ledger, profile, waves, full_panels, ns_per_panel, empty_ns, dependency_us):
    """Price the producer and consumer at the implemented BSM ready/wait cadence.

    A cache miss still has to issue its BSM request and fill the shared destination.
    The fastest hot producer probe supplies the baseline service for every full
    panel. The independent row-pitch probe measures the additional L2 lookup
    demand when otherwise identical requests straddle cache lines.
    """
    schedule = ledger["producer_schedule"]
    groups = profile.compute.matrix_load_issue.get("bsm_panel_line_service", {})
    probes = groups.get(str(schedule["panels_per_wait"]))
    if not probes:
        return None
    curve = {int(w): t for w, t in probes["ns_per_extra_line_by_cta_waves"].items()}
    footprint = ledger["cache_line_footprint"]
    if (waves < min(curve) or waves > max(curve) or ledger["wave_size"] != probes["wave_size"]
            or footprint["line_bytes"] != probes["line_bytes"]):
        return None
    extra_lines = sum(op.get("extra_row_phase_lines", [0])[0] for op in footprint["operands"].values())
    # The probe reports elapsed time for a whole active grid. Scale by issued
    # lines, and use one cohort in the CTA dependence bound below.
    grid = ledger["grid_blocks"]
    line_ns = _load_rate(curve, waves)[0]
    extra_us = extra_lines * line_ns / (1000 * max(grid, probes["grid_ctas"]))
    measured_panels = full_panels
    if schedule["schedule"] == "rolling":
        # A deeper rolling ring can prime several slots before the first wait.
        # After that, the emitted wave-wide BSM arrive drains all pending work.
        # Charge the serial probe only for panels with that single-issue cadence.
        measured_panels = max(0, full_panels - max(0, schedule["shared_slots"] - 2))
    transfer_us = measured_panels * max(0.0, ns_per_panel - empty_ns) / 1000
    operand_us = ledger.get("shared_operand_issue", {}).get("one_cta_service_us", 0.0)
    # The isolated producer exposes extra line lookups. In a complete CTA they
    # can overlap address and issue work. Keep the serial limit as a diagnostic.
    cohort = ledger.get("producer_cohort_service")
    producer_us = max(transfer_us, extra_us, cohort["grid_service_us"] if cohort else 0.0)
    if ledger.get("mma_waves_per_cta", 2) == 1 and waves > 1:
        eta_smem = max(
            0.0, min(1.0, profile.compute.co_issue_eta_same_wave.get("mma__shared_load", 0.70))
        )
        consumer_us = max(operand_us, dependency_us) + (1.0 - eta_smem) * min(operand_us, dependency_us)
        elapsed_us = producer_us + consumer_us
    else:
        consumer_us = max(operand_us, dependency_us)
        if schedule["schedule"] == "single_bank_groups" or schedule["shared_slots"] == 1:
            # Reads of this group's shared operands must finish before the only
            # bank can be overwritten. MMA can run while those reads complete.
            elapsed_us = producer_us + consumer_us
        else:
            elapsed_us = max(producer_us, consumer_us)
    return dict(full_panels=full_panels, calibrated_cadence_panels=measured_panels,
                producer_baseline_us=transfer_us, extra_row_phase_lines=extra_lines,
                row_phase_service_us=extra_us, serial_producer_limit_us=transfer_us + extra_us,
                consumer_operand_service_us=operand_us,
                consumer_dependent_mma_us=dependency_us, one_cta_us=elapsed_us, source=probes["source"])


def matrix_issue_ledger(unit, strategy, occ, profile, par_axes, red_axis, traffic,
                        k_panels, *, spec, dag, stage, unfused, sustained=False, compiled=None):
    m, n = par_axes[-2:]
    tiles = strategy.tile_dict()
    tm, tn, tk = (tiles.get(a.name, a.extent) for a in (m, n, red_axis))
    hm, hn, hk = unit.mma_tile_mnk
    waves = math.ceil(strategy.block_threads / profile.quota.wave_size)
    batch = math.prod(a.extent for a in par_axes[:-2])
    batch_tile = math.prod(min(a.extent, tiles.get(a.name, a.extent)) for a in par_axes[:-2])
    output_fragments = batch * _tiled_fragments(m.extent, tm, hm) * _tiled_fragments(n.extent, tn, hn)
    k_per_split, extra = divmod(red_axis.extent, strategy.split_k)
    k_fragments = (strategy.split_k - extra) * _tiled_fragments(k_per_split, tk, hk)
    k_fragments += extra * _tiled_fragments(k_per_split + 1, tk, hk)
    owners = batch_tile * math.ceil(min(m.extent, tm) / hm) * math.ceil(min(n.extent, tn) / hn)
    rate = unit.peak_rate_tops_sustained if sustained else unit.peak_rate_tops_burst
    native_mma = output_fragments * k_fragments
    longest_accumulator = _tiled_fragments(k_per_split + int(extra > 0), tk, hk)
    split_panels = Counter()
    for span, slices in ((k_per_split, strategy.split_k - extra), (k_per_split + 1, extra)):
        if slices:
            split_panels[math.ceil(span / tk)] += slices
    visits = occ.grid_blocks * sum(depth * slices for depth, slices in split_panels.items()) // strategy.split_k

    # Full panels describe the schedule. Tail masks and the compiler may change the
    # count. A request is a wave instruction, independent of cache sector replay.
    lane_width = strategy.vector_width_bytes
    operands = _matrix_operands(spec, dag, stage, strategy, unfused)
    request_counts, per_operand, reads, full_bsm_reads = _packed_projection_loads(
        par_axes, red_axis, tiles, strategy.split_k, profile.quota.wave_size, lane_width, operands)
    staged = traffic.smem_stage_load_bytes > 0
    direct = strategy.movement_engine == MovementEngine.BSM_DIRECT
    ledger = dict(
        grid_blocks=occ.grid_blocks, k_iterations_per_cta=k_panels, total_cta_iterations=visits,
        split_count_by_k_iterations=dict(split_panels),
        scope="native_output_fragments", wave_size=profile.quota.wave_size, waves_per_cta=waves,
        mma_tile_mnk=list(unit.mma_tile_mnk), native_mma_wave_instructions=native_mma,
        mma_wave_instructions=native_mma, mma_waves_per_cta=min(waves, owners),
        independent_accumulator_fragments_per_cta=owners, scalar_ops_per_mma=unit.work_per_wave_inst,
        max_mma_wave_instructions_per_cta=owners * longest_accumulator,
        longest_accumulator_chain=longest_accumulator,
        peak_mma_wave_instructions_per_us=rate * 1e6 / unit.work_per_wave_inst,
        global_lane_bytes_requested=lane_width, full_panel_packed_global_wave_loads=reads,
        full_panel_bsm_wave_requests=full_bsm_reads,
        packed_global_wave_loads_per_operand=per_operand,
        full_panel_packed_shared_wave_stores=reads if staged and not direct else 0,
        packed_global_to_shared_wave_stores=sum(n for width, n in request_counts.items()
                                                if staged and (not direct or width != 16)),
        movement_engine=strategy.movement_engine.value, panel_window_service_us=0.0,
        mma_rate_source=f"compute.units.{unit.unit_name}.peak_rate_tops / work_per_wave_inst",
        vector_alignment_scope="Naturally aligned packed intervals; stride/alignment throughput is estimated separately in the memory model.",
        panel_latency_source="memory.l2_hit_latency_ns, memory.hbm_zero_load_latency_ns",

    )
    if compiled:
        # The caller must supply the compiled loop for this very launch. Its wave
        # duplication is an implementation choice and does not apply to native MMA.
        ledger.update(scope="compiled_loop", compiler=compiled,
                      compiled_loop_shared_write_wave_instructions=(
                          sum(compiled["shared_writes_per_wave_per_panel"].values()) * waves * visits),
                      compiled_loop_shared_read_wave_instructions=(
                          sum(compiled["shared_reads_per_wave_per_panel"].values()) * waves * visits),
                      mma_wave_instructions=compiled["mma_per_wave_per_panel"] * waves * visits,
                      max_mma_wave_instructions_per_cta=compiled["mma_per_wave_per_panel"] * waves * max(split_panels),
                      longest_accumulator_chain=None,
                      mma_waves_per_cta=waves,
                      movement_engine=compiled["movement_engine"])
        request_counts = {
            int(width): waves * occ.grid_blocks * (per_panel * k_panels + compiled["prefetch_ldg_per_wave"].get(width, 0))
            for width, per_panel in compiled["ldg_per_wave_per_panel"].items()
        }
    footprint = matrix_cache_lines(spec, stage, par_axes, red_axis, strategy, profile)
    footprint["unresolved_operands"] = sorted(set(footprint["unresolved_operands"]) |
                                              (per_operand.keys() - footprint["operands"].keys()))
    ledger["cache_line_footprint"] = footprint
    ledger["global_wave_loads_by_lane_bytes"] = dict(request_counts)
    ledger["load_count_scope"] = ("compiled_loop_and_prologue" if compiled else "aligned_operand_spans_with_vector_tails")
    ledger["global_load_issue_service_us"] = 0.0
    issue = profile.compute.matrix_load_issue
    operand_probe = (issue or {}).get("mma_shared_operand_issue")
    if (operand_probe and staged and not compiled and strategy.movement_engine in (MovementEngine.BSM_DIRECT, MovementEngine.LDG_STS)
            and unit.unit_name == "mma_bf16"
            and (hm, hn, hk) == (16, 16, 16) and profile.quota.wave_size == 64
            and tk % 16 == 0 and strategy.swizzle_mode in (SwizzleMode.NONE, SwizzleMode.GLOBAL_SRC_XOR)):
        rounds = _mma_shared_bank_rounds(tk, strategy.swizzle_mode == SwizzleMode.GLOBAL_SRC_XOR,
                                          operand_probe["bank_count"], operand_probe["bank_word_bytes"],
                                          operand_probe["row_phase_lanes"])
        # A K-major lowering keeps A until the next output row and keeps the B
        # column fragments in registers. The calibrated pair consists of two
        # equal 64-bit loads; each distinct operand incurs half its bank work.
        owner_waves = max(1, waves // 2) if strategy.wave_role_mode == WaveRoleMode.SPLIT_WAVE else waves
        pitch = math.ceil(tn / hn)
        owner_grid = (mma_owner_grid(math.ceil(tm / hm), pitch, owner_waves)
                      if strategy.wave_role_mode == WaveRoleMode.SAME_WAVE else None)
        all_a = all_b = max_in_cta = 0
        for m_span, m_tiles in _tile_extents(m.extent, tm):
            for n_span, n_tiles in _tile_extents(n.extent, tn):
                if not m_tiles * n_tiles:
                    continue
                rows, columns = math.ceil(m_span / hm), math.ceil(n_span / hn)
                if owner_grid:
                    a, b = grid_fragment_loads(rows, columns, *owner_grid)
                else:
                    a, b = mma_fragment_loads(rows, columns, pitch, owner_waves)
                count = batch * m_tiles * n_tiles * k_fragments
                all_a += a * count
                all_b += b * count
                max_in_cta = max(max_in_cta, batch_tile * (a + b) * longest_accumulator)
        active_cus = max(1, occ.active_cu_count)
        fragment_per_cu = max(max_in_cta, (all_a + all_b) / active_cus)
        per_cu = max(owners * longest_accumulator, native_mma / max(1, occ.active_cu_count))
        ledger["shared_operand_issue"] = dict(source=operand_probe["source"], bank_rounds_per_mma_wave=rounds,
                                              wave_owner_grid=owner_grid, linear_wave_pitch_fragments=pitch,
                                              scope="wave_register_reuse_within_one_k_fragment",
                                              critical_mma_waves=per_cu, a_fragment_wave_loads=all_a,
                                              b_fragment_wave_loads=all_b, critical_fragment_loads=fragment_per_cu,
                                              unreused_fragment_wave_loads=2*native_mma,
                                              unreused_service_us=rounds * per_cu * operand_probe["ns_per_bank_round"] / 1000,
                                              service_us=0.5 * rounds * fragment_per_cu * operand_probe["ns_per_bank_round"] / 1000)
        pair_probe = issue.get("packed_k_pair")
        if pair_probe and tk % 32 == 0 and strategy.wave_role_mode == WaveRoleMode.SAME_WAVE:
            pair_steps = sum(slices * _tiled_fragments(span, tk, 32) for span, slices in (
                (k_per_split, strategy.split_k - extra), (k_per_split + 1, extra)))
            kept = (math.ceil(pitch / owner_grid[1]) if owner_grid else
                    min(math.ceil(owners / waves), pitch // math.gcd(pitch, waves)))
            _compare_packed_feed(ledger["shared_operand_issue"], pair_probe, profile.quota, occ, waves,
                                 tk, strategy.swizzle_mode == SwizzleMode.GLOBAL_SRC_XOR, k_fragments,
                                 pair_steps, longest_accumulator, _tiled_fragments(k_per_split + int(extra > 0), tk, 32),
                                 kept)
            if direct and batch_tile == 1 and strategy.split_k == 1 and unit.mma_tile_mnk == (16, 16, 16):
                # These are hardware-mapping alternatives, distinct from global split-K.
                # Keep instruction counts in the stage ledger. Their joint MMA/operand
                # schedule is not yet timed by the measured output-owner recurrence.
                options = feasible_wave_partitions(m.extent, n.extent, red_axis.extent, tm, tn, tk,
                                                   waves, profile, occ, batch_count=batch)
                if options:
                    ledger["cta_k_partition"] = dict(
                        selected_mapping="output_owners", timing_status="alternative_schedule_unpriced",
                        selected_cross_wave_exchanges=0,
                        workload_scope="Full padded K32 panels and FP32 shared exchange with no global split-K",
                        alternatives=options)
        operand = ledger["shared_operand_issue"]
        operand["one_cta_service_us"] = operand["service_us"] * max_in_cta / max(1, fragment_per_cu)
    if issue:
        fraction = occ.active_cu_count / profile.quota.cu_count
        active = min(occ.active_waves_per_cu, waves * occ.grid_blocks / occ.active_cu_count)
        direct_path = ledger["movement_engine"] == MovementEngine.BSM_DIRECT.value
        paths, rates, coverage = {}, {}, {}
        for width in request_counts:
            path = "bsm" if direct_path and width == 16 else "ldg"
            points = issue["requests_per_us"].get(path, {}).get(str(width))
            paths[str(width)] = path
            if points:
                rates[str(width)], coverage[str(width)] = _load_rate(points, active)
        ledger["global_load_issue_service_us"] = sum(
            count / (rates[str(width)] * fraction)
            for width, count in request_counts.items() if str(width) in rates)
        ledger["global_load_issue_rate"] = dict(
            source=issue["source"], path_by_lane_bytes=paths, scope="sustainable_hot_load_probe",
            active_cu_fraction=fraction, resident_waves_per_active_cu=active,
            chip_wave_requests_per_us_by_lane_bytes=rates, wave_count_coverage=coverage,
            uncalibrated_lane_bytes=[w for w in paths if w not in rates])
        if direct_path and "bsm_wave_concurrency" in issue:
            ledger["global_load_issue_rate"]["bsm_wave_concurrency_source"] = issue["bsm_wave_concurrency"]["source"]
    # A direct global-to-shared load owns its destination slot until the consumer
    # releases it. Register-prefetched kernels can have another independent window.
    # Limit only a known direct mover or a compiled buffering contract.
    if k_panels > 1 and staged and not compiled and strategy.movement_engine == MovementEngine.LDG_STS:
        if (ledger["mma_waves_per_cta"] < waves
                or strategy.wait_policy == WaitPolicy.IMMEDIATE
                or strategy.pipeline_stages == 1):
            shadow_stages = strategy.pipeline_stages
            shadow_group = (2 if (shadow_stages >= 4 and strategy.wait_policy == WaitPolicy.DEFERRED) else 1)
            shadow = matrix_issue_ledger(
                unit,
                replace(
                    strategy,
                    movement_engine=MovementEngine.BSM_DIRECT,
                    vector_width_bytes=16,
                    pipeline_stages=shadow_stages,
                    panel_group_size=shadow_group,
                ),
                occ, profile, par_axes, red_axis, traffic, k_panels,
                spec=spec, dag=dag, stage=stage, unfused=unfused, sustained=sustained, compiled=compiled,
            )
            ledger["panel_window_service_us"] = max(
                ledger["panel_window_service_us"], shadow["panel_window_service_us"]
            )
    if k_panels > 1 and staged and (direct or compiled):
        slots = (compiled["buffered_panels"] if compiled else
                 strategy.pipeline_stages if strategy.wait_policy == WaitPolicy.DEFERRED else 1)
        group = strategy.panel_group_size if not compiled else None
        if (group is None and direct and not compiled and slots > 1
                and strategy.wait_policy == WaitPolicy.DEFERRED and strategy.wave_role_mode == WaveRoleMode.SAME_WAVE):
            # The candidate next uses this many shared slots as one window in
            # Little's law and in the panel probe. Expose that obligation to
            # codegen. With just one bank, reusing slots also needs a release
            # rendezvous after the previous group has finished reading them.
            group = slots
        if group is not None:
            groups = math.ceil(k_panels / group)
            schedule = "rolling"
            releases = groups if slots == 1 else 0
            if group > 1:
                schedule = "single_bank_groups" if slots == group else "double_buffered_groups"
                releases = groups - 1 if slots == group else 0
            ledger["producer_schedule"] = dict(
                shared_slots=slots, panels_per_wait=group, cta_ready_waits=groups,
                cta_release_barriers=releases, schedule=schedule,
            )
            slots = group
        reads_total = traffic.hbm_read_bytes + traffic.l2_only_bytes
        hbm_fraction = traffic.hbm_read_bytes / reads_total if reads_total else 0.0
        concurrent_ctas = max(1, occ.active_cu_count * occ.blocks_per_cu_residency)
        wave1_fraction = min(1.0, concurrent_ctas / max(1, occ.grid_blocks))
        padded_rows = math.ceil(tm / hm) * hm + math.ceil(tn / hn) * hn
        padded_reqs = (
            math.ceil(padded_rows * (tk // 8) / profile.quota.wave_size)
            if (tk % 8 == 0 and full_bsm_reads > 0)
            else 0
        )
        ledger["cold_hbm_read_fraction"] = hbm_fraction
        ledger["first_wave_cta_fraction"] = wave1_fraction
        ledger["padded_full_panel_bsm_wave_requests"] = padded_reqs
        latency = (hbm_fraction * profile.memory.hbm_zero_load_latency_ns
                   + (1.0 - hbm_fraction) * profile.memory.l2_hit_latency_ns)
        # The cache-hit latency describes a register load. The cooperative BSM
        # schedule consumes the same panel through shared memory, after arrive
        # and (for multiple waves) a CTA rendezvous. The probe measures their
        # combined incremental latency, so no separate barrier charge is added.
        probe = (issue or {}).get("bsm_dependent_handoff")
        handoff_ns = 0.0
        if probe and direct and not compiled and 16 in request_counts:
            handoff = "same_wave_ns" if waves == 1 else "cta_rendezvous_ns"
            measured_ns = probe[handoff].get(str(waves))
            if measured_ns is not None:
                full_panels = (k_per_split + int(extra > 0)) // tk
                hot_full_fraction = (1.0 - hbm_fraction) * full_panels / k_panels
                handoff_ns = measured_ns * hot_full_fraction
                ledger["bsm_dependent_handoff"] = dict(
                    path=handoff, waves_per_cta=waves, measured_ns=measured_ns,
                    hot_full_panel_fraction=hot_full_fraction, applied_mean_ns=handoff_ns,
                    source=probe["source"])
        # Little's law on one CTA's buffer slots, and over all blocks on the
        # busiest CU. Fractional cohorts can progress concurrently.
        windows_per_cta = math.ceil(k_panels / slots) if group is not None else max(1.0, k_panels / slots)
        cta_us = windows_per_cta * (latency + handoff_ns) / 1000
        resident = occ.blocks_per_cu_residency
        ledger.update(buffered_panels=slots, mean_panel_load_latency_ns=latency,
                      panel_window_service_us=cta_us * max(1.0, occ.max_blocks_on_busiest_cu / resident))
        windows = (issue or {}).get("bsm_panel_windows")
        if direct and not compiled and full_bsm_reads and "producer_schedule" in ledger:
            ledger["distinct_panel_source_fraction"] = panel_source_fraction(
                operands, par_axes, red_axis, tiles, strategy.split_k, per_operand, occ.grid_blocks)
            full = (k_per_split + int(extra > 0)) // tk
            cohort = producer_cohort_service(ledger, profile, full)
            if cohort:
                ledger["producer_cohort_service"] = cohort
                ledger["panel_window_service_us"] = max(ledger["panel_window_service_us"], cohort["grid_service_us"])
        if windows and direct and not compiled and full_bsm_reads and slots in (1,2):
            # Unlike the wait latency, producer issue work continues in both
            # schedules. Only use the 16 B, complete hot panels present in the
            # calibration. Tail and DRAM work still use the existing paths.
            times = _panel_probe_times(windows, waves, max(full_bsm_reads, padded_reqs))
            if times:
                full = (k_per_split + int(extra > 0)) // tk
                panels = full * (1.0-hbm_fraction)
                cohorts = max(1.0, occ.max_blocks_on_busiest_cu / resident)
                scenarios = {key: ns * panels * cohorts / 1000 for key, ns in times.items()}
                # A source-only candidate can group two panels before waiting.
                # A native implementation issuing one per wait has the serial case.
                schedule = "paired" if slots == 2 else "serial"
                ledger["hot_producer_windows"] = dict(source=windows["source"], full_panel_wave_requests=full_bsm_reads,
                    estimated_hot_full_panels_per_cta=panels, optimistic_schedule=schedule,
                    exposure_us_by_schedule=scenarios, one_cta_ns_per_full_panel=times)
                ledger["panel_window_service_us"] = max(ledger["panel_window_service_us"], scenarios[schedule])
                if ledger.get("producer_schedule", {}).get("panels_per_wait") in (1,2):
                    clock = (profile.quota.active_clock_mhz_sustained if sustained
                             else profile.quota.active_clock_mhz_burst)
                    exclusive = single_bank_chain_cost(windows, waves, panels, times[schedule],
                                                       longest_accumulator if strategy.matrix_accumulation == "mma_carry" else 1,
                                                       groups, unit.true_latency_ticks, clock)
                    if exclusive:
                        if ledger["producer_schedule"]["schedule"] == "single_bank_groups":
                            ledger["single_bank_dependency"] = exclusive
                            ledger["panel_window_service_us"] = max(ledger["panel_window_service_us"],
                                                                    exclusive["one_cta_us"])
                        combined = panel_group_service(ledger, profile, waves, full, times[schedule],
                                                        exclusive["empty_wait_ns_per_panel"],
                                                        exclusive["within_group_accumulator_dependency_us"])
                        if combined:
                            ledger["panel_group_service"] = combined
                            ledger["panel_window_service_us"] = max(ledger["panel_window_service_us"],
                                                                    combined["one_cta_us"])
        if (direct and not compiled and "producer_schedule" in ledger
                and "producer_cohort_service" in ledger and "panel_group_service" not in ledger):
            prod = ledger["producer_cohort_service"]["grid_service_us"]
            sh_op = ledger.get("shared_operand_issue", {}).get("one_cta_service_us", 0.0)
            clock = (profile.quota.active_clock_mhz_sustained if sustained
                     else profile.quota.active_clock_mhz_burst)
            dep_us = longest_accumulator * unit.true_latency_ticks / clock
            sched = ledger["producer_schedule"]
            if ledger.get("mma_waves_per_cta", 2) == 1 and waves > 1:
                eta_smem = max(
                    0.0, min(1.0, profile.compute.co_issue_eta_same_wave.get("mma__shared_load", 0.70))
                )
                cons = max(sh_op, dep_us) + (1.0 - eta_smem) * min(sh_op, dep_us)
                ledger["panel_window_service_us"] = max(ledger["panel_window_service_us"], prod + cons)
            elif sched["schedule"] == "single_bank_groups" or sched["shared_slots"] == 1:
                ledger["panel_window_service_us"] = max(ledger["panel_window_service_us"], prod + max(sh_op, dep_us))
        if (direct and not compiled
                and (strategy.wait_policy == WaitPolicy.IMMEDIATE or strategy.pipeline_stages == 1)):
            shadow = matrix_issue_ledger(
                unit,
                replace(
                    strategy,
                    vector_width_bytes=16,
                    pipeline_stages=2,
                    panel_group_size=1,
                    wait_policy=WaitPolicy.DEFERRED,
                ),
                occ, profile, par_axes, red_axis, traffic, k_panels,
                spec=spec, dag=dag, stage=stage, unfused=unfused, sustained=sustained, compiled=compiled,
            )
            sh_op = ledger.get("shared_operand_issue", {}).get("one_cta_service_us", 0.0)
            clock = (profile.quota.active_clock_mhz_sustained if sustained
                     else profile.quota.active_clock_mhz_burst)
            dep_us = max(0, longest_accumulator - k_panels) * unit.true_latency_ticks / clock
            cohort_us = (shadow.get("producer_cohort_service") or {}).get("grid_service_us", 0.0)
            ledger["panel_window_service_us"] = max(
                ledger["panel_window_service_us"],
                shadow["panel_window_service_us"],
                cohort_us + max(sh_op, dep_us),
            )
    if not compiled:
        from .matrix_output import output_store_ledger
        stores = output_store_ledger(spec, dag, stage, strategy, profile, unit, par_axes, occ, unfused=unfused)
        if stores:
            ledger["global_output_store_issue"] = stores
    if strategy.matrix_accumulation != "mma_carry":
        from .matrix_arithmetic import arithmetic_ledger
        arithmetic_ledger(ledger, strategy, profile, occ, unit, red_axis.extent, sustained)
    return ledger
