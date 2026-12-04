"""Arithmetic issued by one-pass QK, online softmax and PV with independently owned output tiles."""

from collections import Counter
from functools import lru_cache
from math import ceil, gcd, prod

from ..schemas.types import AxisRole, MovementEngine, StageKind, SwizzleMode, WaitPolicy
from .stage_graph import _collect_stage_output_axes


def online_exchange_bytes(rows, panel, accumulator_bytes):
    """One score panel and two per-row publications (carry scale and denominator).

    The CTA reuses all three buffers after PV consumes the current panel,
    independently of the number of prefetched KV panels.
    """
    return rows * (panel + 2) * accumulator_bytes


def explicit_online_exchange_bytes(dag, stage, strategy, profile, staged_operands):
    """Return published score bytes and their additional shared allocation."""
    from .compute_model import resolve_compute_unit_name

    panel = stage.op_counts.tile_rescaling_axis
    axes = dag.axis_map()
    output = _collect_stage_output_axes(dag, stage) or {
        a for a in stage.active_axes if axes[a].role != AxisRole.REDUCTION}
    output_axes = [a for a in stage.active_axes if a in output and a != panel]
    reads = [a for a in stage.accesses if "read" in a.access_mode and panel in a.indexed_axes]
    # A streaming mask or page table can also index the panel. Prefer the
    # matrix operands marked for staging if their projections are available.
    operand_projections = [a.indexed_axes for a in reads if a.can_stage_in_smem] or [
        a.indexed_axes for a in reads]
    operand_projections.extend(e.indexed_axes for e in dag.edges
                               if e.dst_stage_id == stage.stage_id and panel in e.indexed_axes)
    streamed = set().union(*operand_projections)
    features = [a for a in output_axes if axes[a].role == AxisRole.CHANNEL] or [
        a for a in output_axes if a in streamed and axes[a].role != AxisRole.BATCH]
    # With opaque operands the online stage convention is (..., row, value, panel).
    column = features[0] if len(features) == 1 else next(reversed(output_axes), None)
    tiles = strategy.tile_dict()
    rows = prod(tiles.get(a, axes[a].extent) for a in output_axes if a != column)
    row_axes = {a for a in output_axes if a != column and axes[a].role != AxisRole.BATCH}
    panel_cols = tiles.get(panel, axes[panel].extent)
    exchange = online_exchange_bytes(rows, panel_cols, strategy.acc_dtype.bytes_exact)
    waves = ceil(strategy.block_threads / profile.quota.wave_size)
    if waves == 1:
        return 0, 0
    units = profile.compute.units
    atoms = [unit.mma_tile_mnk for key in stage.op_counts.per_iter_ops
             if (unit := units.get(resolve_compute_unit_name(key, strategy))) and unit.mma_tile_mnk]
    # An explicitly unstaged Q projection is read directly by its owning wave.
    staged_reads = [a.indexed_axes for a, _, _ in staged_operands if "read" in a.access_mode]
    query_sources = staged_reads + [a.indexed_axes for a in stage.accesses
                                    if "read" in a.access_mode and not a.can_stage_in_smem]
    if (atoms and rows >= waves * max(m for m, _, _ in atoms)
            and any(panel not in indexed and row_axes.issubset(indexed) and column in indexed
                    for indexed in query_sources)):
        # Each wave owns a disjoint strip of Q rows through softmax and PV.
        return 0, 0

    if atoms and all(rows <= m and panel_cols <= n for m, n, _ in atoms):
        # A single QK fragment owner completes every K read before publishing
        # the probabilities for the PV waves. Its retired K slot is available
        # until PV finishes this panel. Use the smaller staged matrix operand
        # when the projections do not distinguish K and V.
        panel_slots = [size for a, size, _ in staged_operands
                       if "read" in a.access_mode and panel in a.indexed_axes and column in a.indexed_axes]
        if len(panel_slots) >= 2:
            return exchange, max(0, exchange - min(panel_slots))
    return exchange, exchange


def online_tile_storage(detail, stage, strategy):
    """Live bytes per dense online CTA: resident query, packed scores and staged KV panels."""
    tiles = strategy.tile_dict()
    *outer, row, value, seq = stage.active_axes
    heads = tiles[outer[-1]] if outer else 1
    batch_tiles = prod(tiles[a] for a in outer[:-1])
    rows = batch_tiles * heads * tiles[row]
    panel = tiles[seq]
    stripe = tiles[value]
    elem = strategy.mul_dtype.bytes_exact
    state = strategy.acc_dtype.bytes_exact
    # Q survives all panels. Waves exchange a score tile and retain the
    # running output and both scalar softmax statistics for each packed row.
    query_bytes = rows * detail["key_width"] * elem
    accumulator_bytes = rows * (stripe + 2) * state
    # This lowering publishes the carry scalars in the retired key buffer.
    # Only the score panel has a separate shared allocation.
    shared = rows * panel * state
    if strategy.movement_engine != MovementEngine.LSU_SCALAR_VEC:
        # New folded tiles share one K/V head. A coarser legacy batch tile
        # must stage every physical head its rows address.
        key, value_access = stage.accesses[1:3]
        head_axis = outer[-1] if outer else None
        key_heads = ceil(heads / dict(key.grouped_axes).get(head_axis, 1))
        value_heads = ceil(heads / dict(value_access.grouped_axes).get(head_axis, 1))
        columns = key_heads * detail["key_width"] + value_heads * stripe
        shared += strategy.pipeline_stages * batch_tiles * panel * columns * elem
    return ceil(shared), ceil(query_bytes + accumulator_bytes)


def online_rescale_elements(detail, panel, splits):
    """Count live output elements carried from one KV panel into the next."""
    length = _longest_key_span(detail)
    panels = ceil(length / panel)
    splits = min(panels, splits)
    rows = detail["query_length"]
    carries = rows * (panels - splits)
    if detail["causal_upper_left"] and splits:
        # Panel i starts at key i*panel, so its first i*panel query rows
        # cannot consume it. Exclude the first panel of each partition.
        per_split, extra = divmod(panels, splits)
        starts = (per_split * splits * (splits - 1) + extra * (2 * splits - extra - 1)) // 2
        carries -= panel * (panels * (panels - 1) // 2 - starts)
    return carries * detail["query_heads"] * detail["value_width"]


def pv_wave_requests(lengths, heads, value_width, stripe_width, value_bytes, vector_bytes, wave):
    """Wave requests when each lane owns consecutive V channels of one token.

    P and the physical page index are scalar broadcasts to the lanes processing
    that token. Count a predicated tail wave once. These are issued instructions;
    line coalescing and cache hits determine the resulting memory transactions.
    """
    vector_elements = max(1, int(vector_bytes // value_bytes))
    groups = 0
    element_reads = 0
    single_channel_groups = 0
    for start in range(0, value_width, stripe_width):
        stripe = min(stripe_width, value_width - start)
        elements = gcd(stripe, vector_elements)
        channels_per_group = min(wave, ceil(stripe / elements))
        lanes_per_token = 1 << (channels_per_group - 1).bit_length()
        chunks = ceil(stripe / (wave * elements))
        single_lane_columns = min(wave, 1 << (stripe - 1).bit_length())
        for length in lengths:
            visits = heads * chunks * ceil(length / (wave // lanes_per_token))
            groups += visits
            element_reads += visits * elements
            single_channel_groups += heads * ceil(stripe / wave) * ceil(length / (wave // single_lane_columns))
    # These diagnostic implementations materialize both pointers and probabilities.
    # Online fused attention retains P on chip and may share previously computed addresses.
    return {"value_wave_reads":groups, "probability_wave_reads":groups, "page_table_wave_reads":groups,
            "indexed_vector_reads":3*groups, "linear_vector_reads":2*groups,
            "scalar_issue_same_ownership_reads":2*groups+element_reads,
            "one_channel_per_lane_reads":3*single_channel_groups,
            "source_scope":"Given FP32 P, token-major packed V, mandatory page lookup or identical direct addresses. "
                           "One wave instruction per active token group and loaded operand."}


def simt_decode_service(profile, detail, terms, tiles, stage, strategy, occupancy, tensor_map):
    """Count direct FP32 reductions and wave reads for a one-query, output-stripe-owned CTA."""
    from .matrix_issue import _load_rate

    if terms["mode"] != "simt" or detail["query_length"] != 1:
        return None
    _, v_axis, k_axis = stage.active_axes[-3:]
    # K and V can name the same pool. Only V is projected onto the output stripe.
    roles = {}
    for access in stage.accesses:
        if access.access_mode == "write":
            role = "output"
        elif access.tensor_name in detail["page_tables"]:
            role = "table"
        elif access.is_indirect_gather:
            role = "value" if v_axis in access.indexed_axes else "key"
        else:
            role = "query"
        roles[role] = tensor_map[access.tensor_name]
    query, key, value = roles["query"], roles["key"], roles["value"]
    table, output = roles["table"], roles["output"]
    pages = detail["page_tables"][table.name]
    heads = detail["query_heads"]
    depth, width = detail["key_width"], detail["value_width"]
    panel, stripe = tiles[k_axis], tiles[v_axis]
    wave = profile.quota.wave_size
    q_bytes, k_bytes, v_bytes, index_width, out_bytes = (
        t.dtype.bytes_exact for t in (query, key, value, table, output))
    vector_bytes = strategy.vector_width_bytes
    stripes = terms["output_stripes"]
    # Independent CTAs cannot share their lane registers. A shared cache line
    # can hit repeatedly while still requiring an instruction on each CTA.
    def lane_width(tensor, columns, start=0):
        element = int(tensor.dtype.bytes_exact)
        stride = tensor.physical_strides
        if (stride[-1] if stride else tensor.stride_elements) != 1:
            return element
        alignment = gcd(tensor.alignment_bytes, columns * element, start * element)
        if stride:
            for extent, pitch in zip(tensor.shape[:-1], stride[:-1]):
                if extent > 1:
                    alignment = gcd(alignment, abs(pitch) * element)
        return max(element, gcd(vector_bytes, alignment))
    q_width, k_width = lane_width(query, depth), lane_width(key, depth)
    index_width = int(index_width)
    reads = {"query": 0, "table": 0, "key": 0, "value": 0}
    reads_by_width = {}
    products_by_width = {}
    def add(operand, elements, width_bytes, per_element, copies):
        count = ceil(elements * per_element / (wave * width_bytes)) * copies
        reads[operand] += count
        reads_by_width[width_bytes] = reads_by_width.get(width_bytes, 0) + count
        if operand in ("key","value") and roles[operand].dtype.value == "bf16" and strategy.acc_dtype.value == "fp32":
            products_by_width[width_bytes] = products_by_width.get(width_bytes,0) + count
    tokens = sum(detail["priced_seq_lens"])
    score_input_reads = 0
    output_stores = 0
    copy_reads = 0
    for length in detail["priced_seq_lens"]:
        add("query", depth, q_width, q_bytes, heads * stripes)
        for start in range(0, length, panel):
            live = min(panel, length - start)
            touched_pages = (start % pages["page_tokens"] + live - 1) // pages["page_tokens"] + 1
            add("table", touched_pages, index_width, index_width, heads * stripes)
            add("key", live * depth, k_width, k_bytes, heads * stripes)
            score_input_reads += heads * stripes * ceil(live * 4 / (wave * vector_bytes))
            for left in range(0, width, stripe):
                span = min(stripe, width - left)
                add("value", live * span, lane_width(value, span, depth+left), v_bytes, heads)
        for left in range(0, width, stripe):
            span = min(stripe, width-left)
            output_stores += heads * ceil(span * out_bytes / (wave * lane_width(output, span, left)))
            if depth == width:
                copy_reads += heads * ceil(span * q_bytes / (wave * lane_width(query, span, left)))
    units = profile.compute.units
    fraction = occupancy.active_cu_count / profile.quota.cu_count
    requests = (profile.compute.matrix_load_issue or {}).get("requests_per_us", {}).get("ldg", {})
    rate_us = 0.0
    for b, count in reads_by_width.items():
        if str(b) in requests:
            rate, _ = _load_rate(requests[str(b)], occupancy.active_waves_per_cu)
            rate_us += count / (rate * fraction)
    # QK and PV consume each loaded BF16 with a register-resident multiplicand.
    # Their LDG, widening and FP32 FMA share the issue pipeline. Ordinary read
    # throughput and isolated ALU throughput alone cannot describe this stream.
    mixed_table = (profile.compute.matrix_load_issue or {}).get("streamed_bf16_fma", {})
    mixed_us = 0.0
    mixed_scope = {}
    for lane_bytes, count in products_by_width.items():
        points = mixed_table.get("wave_requests_per_us", {}).get(str(lane_bytes))
        if not points:
            continue
        waves = occupancy.active_waves_per_cu
        highest = max(map(int,points))
        rate, source = _load_rate(points,waves)
        if waves > highest:
            # More issuers than measured: optimistic linear scaling until
            # pure LDG or isolated FMA throughput limits the mixed sequence.
            pure_points = requests.get(str(lane_bytes))
            absolute = units["vfma_f32"].peak_rate_tops_burst*1e6/(wave*lane_bytes)
            if pure_points:
                absolute = min(absolute,_load_rate(pure_points,waves)[0])
            rate = min(rate * waves/highest,absolute)
            source = "extrapolated_to_isolated_limits"
        service = count / (rate * fraction)
        mixed_us += service
        mixed_scope[lane_bytes] = {"wave_requests":count,"waves_per_active_cu":waves,
                              "full_chip_wave_requests_per_us":rate,"source":source,"service_us":service}
    wave_count = ceil(strategy.block_threads / wave)
    longest = max(detail["priced_seq_lens"])
    panel_lengths = [min(panel, longest - start) for start in range(0, longest, panel)]
    grid = len(detail["priced_seq_lens"]) * heads * stripes
    elem_bytes = max(1, int(round(v_bytes)))
    v_lane_bytes = lane_width(value, stripe, depth)
    items_per_lane = min(max(1, v_lane_bytes // elem_bytes), stripe, depth)
    lanes_per_token = min(wave, max(1, depth // items_per_lane))
    token_groups = max(1, strategy.block_threads // lanes_per_token)
    tokens_per_panel = [ceil(live / token_groups) for live in panel_lengths]
    components = (
        items_per_lane
        if stripe < lanes_per_token * items_per_lane
        else max(1, ceil(stripe / lanes_per_token))
    )

    finite = None
    finite_table = (profile.compute.matrix_load_issue or {}).get("short_indexed_operand_chain")
    if finite_table and key.dtype.value=="bf16" and value.dtype.value=="bf16" and strategy.acc_dtype.value=="fp32":
        lane_bytes = finite_table["lane_bytes"]
        if k_width == lane_bytes and v_lane_bytes == lane_bytes:
            from .operand_chain import short_operand_service
            # A CTA owns this row and output stripe through every panel. Count
            # the last, partially live wave of each panel separately. Model
            # the aggregate train once; carry and CTA completion are separate.
            bytes_per_wave = wave * lane_bytes
            first = sum(ceil(live * depth * k_bytes / bytes_per_wave) for live in panel_lengths)
            second = sum(ceil(live * min(stripe, width) * v_bytes / bytes_per_wave)
                         for live in panel_lengths)
            finite = short_operand_service(finite_table, grid, wave_count, first / wave_count, second / wave_count)

    fold = None
    fold_table = (profile.compute.matrix_load_issue or {}).get("orthogonal_fold")
    if fold_table:
        from .operand_chain import orthogonal_fold_service
        fold = orthogonal_fold_service(
            fold_table, grid, lanes_per_token, wave_count, tokens_per_panel, components
        )

    scores = heads * stripes * tokens
    # In this FP32 vector mapping narrow K, Q and V are widened before use.
    # Hardware with native narrow-input FP32 contractions can model that as a distinct route.
    conversions = heads * (stripes * depth * (tokens * (k_bytes < 4) + len(detail["priced_seq_lens"]) * (q_bytes < 4))
                           + width * tokens * (v_bytes < 4))
    pv = pv_wave_requests(detail["priced_seq_lens"], heads, width, stripe, v_bytes,
                          v_lane_bytes, wave)
    compute_us = max(conversions / (units["cvt"].peak_rate_tops_burst * fraction * 1e6),
                     scores / (units["sfu_exp2"].peak_rate_tops_burst * fraction * 1e6))
    return {"issued_wave_reads_by_operand": reads, "minimum_wave_reads": sum(reads.values()),
            "output_wave_stores": output_stores,
            "phase_wave_read_estimates": {"addresses": reads["table"],
                "indexed_qk": reads["query"] + reads["table"] + reads["key"],
                "softmax": score_input_reads, "indexed_pv": pv["indexed_vector_reads"],
                "scores_to_context": score_input_reads + reads["table"] + reads["value"],
                **({"output_copy": copy_reads} if depth == width else {})},
            "wave_reads_by_lane_bytes": reads_by_width, "wave_read_issue_us": rate_us,
            "streamed_bf16_fma_us":mixed_us, "streamed_bf16_fma_by_lane_bytes":mixed_scope,
            "finite_operand_chain":finite,
            "orthogonal_fold":fold,
            "pv_vector_ownership": pv,
            "fp32_widened_inputs": conversions, "score_exponents": scores,
            "conversion_and_exp_service_us": compute_us,
            "scope": "Contiguous aligned vector loads in a register-resident output stripe; page IDs can be broadcast within a CTA. Wave requests exclude cacheline retries and transactions."}


def _longest_key_span(detail):
    length = max(detail["priced_seq_lens"])
    return min(detail["query_length"], length) if detail.get("causal_upper_left") else length


def serial_paged_panel_service(profile, detail, ledger, key_tile, clock_ghz, mma_unit, *, indirect=True):
    """Critical path for a single-buffer CTA that waits before consuming each panel."""
    units = profile.compute.units
    scalar = units["valu_f32"].true_latency_ticks
    exponent = units["sfu_exp2"].true_latency_ticks
    depth = detail["key_width"]
    if ledger["mode"] == "simt":
        dot = units["vfma_f32"].true_latency_ticks
        # Optimistic binary reductions; cross-wave transfers can only add time.
        qk = dot + (depth - 1).bit_length() * scalar
        pv = dot + (key_tile - 1).bit_length() * scalar
    else:
        atom_k = ledger["atom_mnk"][2]
        dot = units[mma_unit].true_latency_ticks
        qk, pv = ceil(depth / atom_k) * dot, ceil(key_tile / atom_k) * dot
        # Each component contracts independently before the FP32 partial sums merge.
        pv += (ledger.get("pv_probability_components", 1) - 1) * scalar
    row_panels = ceil(_longest_key_span(detail) / key_tile)
    panels = ledger.get("panels_on_longest_partition", row_panels)
    # The score maximum precedes subtraction and exp. Output values and the
    # denominator reduce in parallel; one path suffices for this lower bound.
    reduce_max = (key_tile - 1).bit_length() * scalar
    ticks = qk + reduce_max + scalar + exponent + pv
    # Indirect paged lookups require an index load before the indexed K load.
    # Contiguous SDPA still pays one L1 hit per panel fetch.
    page_to_key_us = (2 if indirect else 1) * profile.memory.l1_hit_latency_ns / 1000
    body = panels * (page_to_key_us + ticks / (1000 * clock_ghz))
    final_normalize_ticks = 0.0
    if ledger["mode"] == "simt" and ledger.get("split_count", 1) == 1:
        # P is retained unnormalized. Its denominator reduction and PV can run
        # in parallel. Output scaling can start only when both PV and reciprocal
        # are available, and is needed once after the last panel.
        denominator = (key_tile - 1).bit_length() * scalar
        reciprocal = units.get("sfu_rcp")
        reciprocal_ticks = reciprocal.true_latency_ticks if reciprocal else 0.0
        final_normalize_ticks = max(0, denominator + reciprocal_ticks - pv) + scalar
        body += final_normalize_ticks / (1000 * clock_ghz)
    carry_ticks = 2 * scalar + exponent + units["vfma_f32"].true_latency_ticks
    return {"panels_on_longest_row": row_panels, "panels_on_longest_partition": panels,
            "panel_ticks": ticks, "final_normalize_ticks":final_normalize_ticks,
            "interpanel_carry_us": max(0, panels - 1) * carry_ticks / (1000 * clock_ghz),
            "dependent_page_to_key_us": page_to_key_us, "body_floor_us": body}


@lru_cache(maxsize=1024)
def _mma_coalescer_geometry(wave, rows, per_lane, elem_bytes, line_bytes, reduction_stride,
                            column_stride, columns, waves, depth=None, base_bytes=0, pack=1):
    """Native B fragment. Each lane owns one column and a run of reduction coordinates."""
    from .matrix_cache_lines import _tiles

    atom = wave // rows * per_lane
    depth = atom if depth is None else depth
    atoms = _tiles(depth, atom, reduction_stride * elem_bytes, line_bytes, base_bytes)
    contiguous = ceil(wave * pack * elem_bytes / line_bytes)
    requests = line_requests = equivalent = filled = used = 0
    for (live, base), repeats in atoms.items():
        for j in range(0, min(per_lane, live), pack):
            depths = [d for t in range(j, live, per_lane) for d in range(t, min(t + pack, live))]
            for col in range(0, columns, rows):
                lines = {(base + (c * column_stride + d * reduction_stride) * elem_bytes) // line_bytes
                         for c in range(col, min(col + rows, columns)) for d in depths}
                requests += repeats
                line_requests += repeats * len(lines)
                equivalent += repeats * max(1, len(lines) / contiguous)
    # Neighboring fragment owners can share a line throughout their depth sweep.
    for first in range(0, columns, waves * rows):
        addresses = {base_bytes + (c * column_stride + d * reduction_stride) * elem_bytes
                     for c in range(first, min(first + waves * rows, columns)) for d in range(depth)}
        used += len(addresses) * elem_bytes
        filled += len({addr // line_bytes for addr in addresses}) * line_bytes
    return dict(wave_requests=requests, line_requests=line_requests, lines_per_wave=line_requests / requests,
                contiguous_lines_per_wave=contiguous, service_multiplier=equivalent / requests,
                equivalent_requests=equivalent, used_bytes=used, line_fill_bytes=filled, owner_line_fill=used / filled)


def direct_mma_panel_issue(profile, detail, issuance, tiles, axes, strategy, occupancy, clock_ghz):
    """Single-buffer, direct-to-register QK and PV for a measured native MMA operand layout."""
    from .matrix_issue import _load_rate

    issue = profile.compute.matrix_load_issue or {}
    layout = issue.get("mma_shared_operand_issue")
    unit = profile.compute.units.get("mma_bf16")
    if not (layout and unit and issuance["mode"] == "mma" and strategy.mul_dtype.value == "bf16"):
        return None
    m, n, k = unit.mma_tile_mnk
    wave = profile.quota.wave_size
    rows = layout["row_phase_lanes"]
    if rows != n or wave % rows or k % (wave // rows):
        return None
    _, out, seq = axes[-3:]
    key_tile, value_tile = tiles[seq], tiles[out]
    key_depth = detail["key_width"]
    length = _longest_key_span(detail)
    split_count = issuance.get("split_count", 1)
    panels = ceil(ceil(length / key_tile) / split_count)
    row_fragments = ceil(issuance.get("matrix_rows_per_tile", 1) / m)
    qk_columns = ceil(key_tile / n)
    pv_columns = ceil(value_tile / n)
    qk_k, pv_k = ceil(key_depth / k), ceil(key_tile / k)
    terms = issuance["pv_probability_components"]
    waves = strategy.block_threads // wave
    chip_fraction = occupancy.active_cu_count / profile.quota.cu_count
    compute_unit_peak = unit.peak_rate_tops_burst / profile.quota.cu_count * 1e6
    latency = unit.true_latency_ticks / clock_ghz / 1000

    def contraction_us(columns, depth, components=1):
        # Accumulating K stays with its owner. Different result fragments may
        # occupy different waves; additional CTA waves do not shorten that chain.
        owners = min(waves, columns)
        rate = compute_unit_peak * min(1, owners / profile.quota.subcores_per_cu)
        # Each column owner retains its B fragment while visiting the
        # independent M fragments of the packed query rows.
        operations = row_fragments * columns * components * depth * unit.work_per_wave_inst
        return max(operations / rate, depth * latency)

    qk_us = contraction_us(qk_columns, qk_k)
    pv_us = contraction_us(pv_columns, pv_k, terms)
    # K packs consecutive depth values per lane. V supplies those same
    # register positions with separate scalar loads along the token dimension.
    from .matrix_cache_lines import _tiles

    per_lane = k // (wave // rows)
    elem, line = int(strategy.mul_dtype.bytes_exact), profile.quota.cache_line_bytes
    value_width = detail.get("value_width", value_tile)
    k_base, v_base = detail.get("kv_view_offsets_bytes", (0, 0))
    k_token, k_channel, k_align = detail.get("key_layout", (key_depth, 1, per_lane * elem))
    v_token, v_channel, _ = detail.get("value_layout", (value_width, 1, elem))
    k_pack = gcd(per_lane, k_token, max(1, k_align // elem)) if k_channel == 1 else 1
    grid = occupancy.grid_blocks
    ctas_per_cu = min(grid / occupancy.active_cu_count, occupancy.blocks_per_cu_residency)
    rates = issue["requests_per_us"]["ldg"]
    sparse = issue.get("operand_owner_ldg", {}).get("requests_per_us", {})
    operands = {}
    # Panel/stripe offsets repeat modulo the cache line. K is fetched again
    # by every value stripe; V spans all stripes exactly once.
    for name, pack, cstride, dstride, base, span, ctile, depth, dtile, copies in (
        ("K", k_pack, k_token, k_channel, k_base, length, key_tile, key_depth, key_depth, grid // split_count),
        ("V", 1, v_channel, v_token, v_base, value_width, value_tile, length, key_tile,
         grid // (split_count * ceil(value_width / value_tile))),
    ):
        owners = min(waves, ceil(ctile / n))
        issuers = ctas_per_cu * owners
        col_tiles = _tiles(span, ctile, cstride * elem, line, base)
        depth_tiles = _tiles(depth, dtile, dstride * elem, line)
        samples = [(nc * nd, _mma_coalescer_geometry(wave, rows, per_lane, elem, line, dstride, cstride,
                    cols, waves, live, (cbase + dbase) % line, pack))
                   for (cols, cbase), nc in col_tiles.items() for (live, dbase), nd in depth_tiles.items()]
        def total(field):
            return copies * sum(count * geometry[field] for count, geometry in samples)
        width = str(pack * elem)
        points = {**rates.get(width, {}), **sparse.get(width, {})}
        if not points or not samples:
            continue
        rate, interpolation = _load_rate(points, issuers)
        issue_us = total("equivalent_requests") / (chip_fraction * rate)
        fill = total("line_fill_bytes")
        fill_us = fill / (chip_fraction * profile.memory.l2_hot_read_bw_gbs * 1000)
        operands[name] = dict(owners_per_cta=owners, issuing_waves_per_active_cu=issuers,
            requests_per_us_full_chip=rate, interpolation=interpolation, wave_requests=total("wave_requests"),
            reduction_stride_elements=dstride, column_stride_elements=cstride, view_offset_bytes=base,
            contiguous_lines_per_wave=ceil(wave * pack * elem / line),
            line_requests=total("line_requests"), contiguous_equivalent_wave_requests=total("equivalent_requests"),
            coalescer_issue_us=issue_us, service_us=max(issue_us, fill_us),
            panel_equivalent_requests=max(g["equivalent_requests"] for _, g in samples),
            panel_fill_bytes=max(g["line_fill_bytes"] for _, g in samples),
            owner_line_fill_bytes=fill, owner_line_fill=total("used_bytes") / fill, owner_line_fill_service_us=fill_us)
    tails = [min(key_tile, length - s) for s in range(0, min(length, panels * key_tile), key_tile)]
    qk_loads = sum(ceil(live / n) for live in tails) * sum(ceil((key_depth-j) / k) for j in range(0, min(per_lane, key_depth), k_pack))
    pv_loads = pv_columns * sum(ceil((live-j) / k) for live in tails for j in range(min(live, per_lane)))
    return {"qk_fragment_owners_per_cta": min(waves, qk_columns), "pv_fragment_owners_per_cta": min(waves, pv_columns),
            "qk_K_loads_per_cta": qk_loads, "pv_V_scalar_loads_per_cta": pv_loads,
            "qk_operand_bytes_per_lane": elem * k_pack, "pv_operand_bytes_per_lane": elem,
            "operand_load_service": operands, "direct_operand_issue_us": sum(o["service_us"] for o in operands.values()),
            "one_cta_qk_pv_service_us": panels * (qk_us + pv_us),
            "source": layout["source"], "scope": "Direct register operands. A shared transpose or a register exchange has a different issue schedule."}


def _cooperative_panel_load(tensor, columns, tokens, groups, vector_bytes, wave):
    elem = int(tensor.dtype.bytes_exact)
    strides = tensor.physical_strides or ()
    contiguous = (strides[-1] if strides else tensor.stride_elements) == 1
    lane_bytes = gcd(vector_bytes, tensor.alignment_bytes, columns * elem)
    if not strides and tensor.shape[-2] > 1:
        lane_bytes = gcd(lane_bytes, tensor.shape[-1] * elem)
    for extent, pitch in zip(tensor.shape[:-1], strides[:-1]):
        if extent > 1:
            lane_bytes = gcd(lane_bytes, abs(pitch) * elem)
    lane_bytes = max(elem, lane_bytes) if contiguous else elem
    data = groups * tokens * columns * elem
    return lane_bytes, ceil(data / (wave * lane_bytes)), data


def online_ldg_packet_issue(detail, stage, strategy, tensors, axes, wave):
    """One cooperative LDG can have a contiguous vector outstanding on each participating lane."""
    from .stage_graph import PointwiseIssue

    tiles = strategy.tile_dict()
    *outer, _, value_axis, seq = stage.active_axes
    outer_tiles = [tiles.get(a, axes[a].extent) for a in outer]
    folded = gcd(outer_tiles[-1], detail["head_group_size"]) if outer else 1
    groups = prod(outer_tiles) // folded
    panel = tiles.get(seq, axes[seq].extent)
    stripe = tiles.get(value_axis, detail["value_width"])
    loads = [_cooperative_panel_load(tensors[access.tensor_name], columns, panel, groups,
                                     strategy.vector_width_bytes, wave)
             for access, columns in zip(stage.accesses[1:3], (detail["key_width"], stripe))]
    width = min(lane_bytes for lane_bytes, _, _ in loads)
    lanes = min(strategy.block_threads, max(ceil(data / lane_bytes) for lane_bytes, _, data in loads))
    return PointwiseIssue(lanes, ceil(lanes / wave) * wave, lanes), width


@lru_cache(maxsize=512)
def _panel_visits(query_length, query_tile, lengths, panel, causal):
    """Population of live KV panel sizes across one complete head/stripe."""
    visits = Counter()
    for length in lengths:
        spans = ((length, ceil(query_length / query_tile)),)
        if causal:
            spans = ((min(start + query_tile, query_length, length), 1)
                     for start in range(0, query_length, query_tile))
        for tokens, copies in spans:
            full, tail = divmod(tokens, panel)
            visits[panel] += copies * full
            if tail:
                visits[tail] += copies
    return tuple((size, count) for size, count in visits.items() if count)


def _cooperative_attention_requests(key, value, detail, issuance, tiles, axes, groups, vector_bytes, wave):
    row, channel, seq = axes[-3:]
    panel, stripe = tiles[seq], tiles[channel]
    depth, width = detail["key_width"], detail["value_width"]
    full_loads = (_cooperative_panel_load(key, depth, panel, groups, vector_bytes, wave),
                  _cooperative_panel_load(value, stripe, panel, groups, vector_bytes, wave))
    visits = _panel_visits(detail["query_length"], tiles[row], tuple(detail["priced_seq_lens"]),
                           panel, detail["causal_upper_left"])
    # A sequence split owns whole panels. All splits together visit each
    # live panel once per query tile/stripe. K is reread by each V stripe.
    head_groups = detail["query_heads"] // issuance["query_heads_per_tile"]
    full_heads, tail_heads = divmod(head_groups, groups)
    full_stripes, tail_width = divmod(width, stripe)
    aggregate = {"K": 0, "V": 0}
    for head_tile, head_copies in ((groups, full_heads), (tail_heads, int(bool(tail_heads)))):
        if not head_copies:
            continue
        for tokens, count in visits:
            _, key_requests, _ = _cooperative_panel_load(key, depth, tokens, head_tile, vector_bytes, wave)
            copies = count * head_copies
            aggregate["K"] += copies * issuance["output_stripes"] * key_requests
            for columns, repeats in ((stripe, full_stripes), (tail_width, int(bool(tail_width)))):
                if repeats:
                    _, requests, _ = _cooperative_panel_load(value, columns, tokens, head_tile, vector_bytes, wave)
                    aggregate["V"] += copies * repeats * requests
    return full_loads, aggregate


def _attention_fragment_owners(row_frags, columns, waves, direct):
    """Operand multiplicities count registers reused by the same result owner."""
    from .matrix_issue import mma_fragment_loads

    if direct:
        owners = min(waves, columns)
        return owners, row_frags * owners, columns
    a, b = mma_fragment_loads(row_frags, columns, columns, waves)
    return min(waves, row_frags * columns), a, b


def _kv_producer_us(profile, engine, loads, waves, blocks, shared_cu_bw):
    from .matrix_issue import _load_rate

    requests = (profile.compute.matrix_load_issue or {}).get("requests_per_us", {})
    cus = profile.quota.cu_count
    elapsed = 0.0
    for lane_bytes, count, data in loads:
        path = "bsm" if engine == MovementEngine.BSM_DIRECT and lane_bytes == 16 else "ldg"
        points = requests.get(path, {}).get(str(lane_bytes))
        if points and engine != MovementEngine.TMA_BULK:
            owners = blocks * min(count, waves)
            elapsed += count * blocks * cus / _load_rate(points, owners)[0]
            if path == "ldg":
                elapsed += blocks * data / shared_cu_bw
        else:
            bw = (profile.movement.ldg_sts_bw_gbs if engine == MovementEngine.LDG_STS
                  else profile.movement.bsm_direct_bw_gbs)
            elapsed += blocks * data * cus / (1000 * bw)
    return elapsed


def _register_fragment_feed_us(profile, width, count, owners, blocks):
    """Sparse operand owners issue their own global loads at the register ABI width."""
    from .matrix_issue import _load_rate

    issue = profile.compute.matrix_load_issue
    ordinary = issue["requests_per_us"]["ldg"].get(str(width), {})
    sparse = issue.get("operand_owner_ldg", {}).get("requests_per_us", {}).get(str(width), {})
    points = {**ordinary, **sparse}
    if points:
        return blocks * count * profile.quota.cu_count / _load_rate(points, blocks * owners)[0]
    data = count * width * profile.quota.wave_size
    return blocks * data * profile.quota.cu_count / (profile.memory.l2_hot_read_bw_gbs * 1000)


@lru_cache(maxsize=512)
def _softmax_panel_ownership(rows, tokens, wave, waves):
    """Distribute the flattened score tile. Reduce row segments within waves, then across owners."""
    jobs = ceil(rows * tokens / wave)
    owners = min(waves, jobs)
    local_levels = [0] * jobs
    shared_writes = shared_reads = merge_shuffles = longest_merge = local_carries = 0
    for row in range(rows):
        start, stop = row * tokens, (row + 1) * tokens
        first, last = start // wave, (stop - 1) // wave
        segments = last - first + 1
        row_owners = min(owners, segments)
        for job in range(first, last + 1):
            live = min(stop, (job + 1) * wave) - max(start, job * wave)
            local_levels[job] = max(local_levels[job], (live - 1).bit_length())
        # A wave combines its own segment results across CTA-sized trips.
        local_carries = max(local_carries, ceil(segments / row_owners) - 1)
        if row_owners > 1:
            # Each participating wave publishes one scalar, then redundantly
            # merges that row's wave partials so it can rescale its own scores.
            depth = (row_owners - 1).bit_length()
            shared_writes += row_owners
            shared_reads += row_owners * row_owners
            merge_shuffles += row_owners * depth
            longest_merge = max(longest_merge, depth)
    return dict(owners=owners, jobs=jobs, batches=ceil(jobs / owners), levels=max(local_levels),
                shuffle_steps=sum(local_levels) + merge_shuffles, local_carries=local_carries,
                merge_levels=longest_merge, shared_partials=shared_writes, shared_reads=shared_reads)


def panel_train_us(producer, consumer, panels, deferred, reuse_barrier):
    """Fill the first input, drain the last consumer, and reuse a slot between panels."""
    step = max(producer, consumer) if deferred else producer + consumer
    return producer + consumer + (panels - 1) * (step + reuse_barrier)


def shared_panel_attention_service(profile, detail, issuance, stage, strategy, occupancy, tensors,
                                   mma_unit, clock_ghz, *, sustained, direct_issue=None):
    """QK and PV exchange a shared score tile. KV can be staged or register-fed."""
    from .matrix_producer_cadence import residency_cohorts
    from .row_reduction import shared_handoff_observation

    quota, memory, units = profile.quota, profile.memory, profile.compute.units
    wave, cus = quota.wave_size, quota.cu_count
    waves = ceil(strategy.block_threads / wave)
    tiles = strategy.tile_dict()
    *outer, _, channel, seq = stage.active_axes
    groups = prod(tiles[a] for a in outer) // issuance["query_heads_per_tile"]
    rows = issuance["matrix_rows_per_tile"]
    depth, panel, stripe = detail["key_width"], tiles[seq], tiles[channel]
    panels = issuance["panels_on_longest_partition"]
    m, n, k = issuance["atom_mnk"]
    row_frags = ceil(rows / m)
    qk_cols, pv_cols = ceil(panel / n), ceil(stripe / n)
    qk_depth, pv_depth = ceil(depth / k), ceil(panel / k)
    # The direct-register ABI keeps each column on one owner through the
    # query rows. A cooperative tile can distribute all output fragments.
    qk_owners, _, key_fragments = _attention_fragment_owners(row_frags, qk_cols, waves, direct_issue)
    pv_owners, prob_fragments, value_fragments = _attention_fragment_owners(row_frags, pv_cols, waves, direct_issue)
    key, value = (tensors[a.tensor_name] for a in stage.accesses[1:3])
    operand_bytes = int(strategy.mul_dtype.bytes_exact)
    acc_bytes = int(strategy.acc_dtype.bytes_exact)
    subcores = quota.subcores_per_cu
    clock_mhz = clock_ghz * 1000

    def issue_us(unit_name, work, owners):
        unit = units[unit_name]
        peak = unit.peak_rate_tops_sustained if sustained else unit.peak_rate_tops_burst
        return work * cus / (peak * 1e6 * min(1, owners / subcores))

    if direct_issue:
        kv_loads = ()
        chip_loads = {operand: issue["wave_requests"] for operand, issue in direct_issue["operand_load_service"].items()}
    else:
        kv_loads, chip_loads = _cooperative_attention_requests(
            key, value, detail, issuance, tiles, stage.active_axes, groups, strategy.vector_width_bytes, wave)
    load_issue = profile.compute.matrix_load_issue or {}
    bsm = strategy.movement_engine == MovementEngine.BSM_DIRECT
    shared_cu_bw = memory.shared_bank_free_bw_gbs * 1000 / cus
    mma = units[mma_unit]
    mma_latency = mma.true_latency_ticks / clock_mhz
    components = issuance["pv_probability_components"]
    # The query and output fragments remain resident. Two distinct owner
    # waves cannot share a K or V fragment through their registers.
    key_read_bytes = groups * key_fragments * qk_depth * n * k * operand_bytes
    # V is staged in token-major order. One lane constructs its fragment
    # from different token rows at the same column, then packs narrow values
    # into register words. P components reuse the same V fragment.
    v_elements_per_lane = ceil(n * k / wave)
    value_wave_reads = groups * value_fragments * pv_depth * v_elements_per_lane
    value_read_bytes = value_wave_reads * wave * operand_bytes
    packed_words = ceil(v_elements_per_lane * operand_bytes / 4)
    # Insert each additional subword with one shift and one OR.
    pack_steps = 2 * (v_elements_per_lane - packed_words) if operand_bytes < 4 else 0
    value_pack_insts = groups * value_fragments * pv_depth * pack_steps
    bank_probe = load_issue.get("mma_shared_operand_issue", {})
    subword_gather = direct_issue is None and operand_bytes < bank_probe.get("bank_word_bytes", 4)
    bank_rounds = 0
    address_insts = 0
    if subword_gather:
        if bank_probe:
            bank_rounds = value_wave_reads * ceil(wave / bank_probe["row_phase_lanes"])
        # Row offset, optional XOR of the vector column, and the element address.
        swizzled = strategy.swizzle_mode in (SwizzleMode.GLOBAL_SRC_XOR, SwizzleMode.SMEM_DST_XOR)
        address_insts = value_wave_reads * (2 + int(swizzled))
    score_elements = groups * rows * panel
    soft = _softmax_panel_ownership(groups * rows, panel, wave, waves)
    alu = units["valu_f32"].true_latency_ticks
    integer = units["ialu_u32"].true_latency_ticks
    shuffle = units["shfl"].true_latency_ticks + alu
    tail_lanes = score_elements % wave
    # XOR deltas below a power-of-two segment width stay inside a complete
    # segment. For a partially live wave the source lane is formed, bounded
    # to its segment and selected before the dependent max/add can execute.
    segmented_tail = panel < wave and (tail_lanes != 0 or wave % panel != 0)
    clamp_ticks = soft["levels"] * (2 * integer + alu) if segmented_tail else 0.0
    tree_ticks = ((soft["batches"] * soft["levels"] + soft["merge_levels"]) * shuffle
                  + soft["local_carries"] * alu + clamp_ticks)
    pack_probability = operand_bytes < acc_bytes
    pack_ticks = units["cvt"].true_latency_ticks if pack_probability else 0.0
    # Max, old/new maximum, subtract and exp precede both the sum tree
    # and the probability conversion. The latter two can run in parallel.
    softmax_ticks = (tree_ticks + 3 * alu + units["sfu_exp2"].true_latency_ticks
                     + max(tree_ticks + units["vfma_f32"].true_latency_ticks, pack_ticks))
    # A predicated final score wave guards the logit read and probability
    # publication. MMA owners also guard each live result row on QK store
    # and on the PV accumulator update.
    fragment_lane_outputs = ceil(m * n / wave)
    guard_ticks = (integer + alu) if tail_lanes else 0.0
    softmax_ticks += 2 * guard_ticks
    # One shared store/read pair for logits, another for probabilities.
    # A probability operand is loaded by each wave owning a distinct V tile.
    logit_exchange_bytes = 2 * score_elements * acc_bytes
    probability_write_bytes = score_elements * operand_bytes * components
    probability_read_bytes = groups * prob_fragments * pv_depth * m * k * operand_bytes * components
    pair, handoff = shared_handoff_observation(profile, strategy.block_threads, occupancy.grid_blocks)
    # Without a rendezvous probe the wave issue rounds provide only a floor.
    barrier = pair / 2 if pair is not None else ceil(waves / subcores) / clock_mhz
    # Cooperative K/V readiness, published logits, published probabilities.
    # Register-fed operands need only the latter two. The next panel cannot
    # overwrite probabilities until all its PV consumers have finished.
    shared_handoff_us = barrier + (handoff or 0.0)
    kv_ready = 0.0 if direct_issue else shared_handoff_us
    bsm_handoff = load_issue.get("bsm_dependent_handoff", {})
    if bsm and any(width == 16 for width, _, _ in kv_loads):
        path = "same_wave_ns" if waves == 1 else "cta_rendezvous_ns"
        ready_ns = bsm_handoff.get(path, {}).get(str(waves))
        if ready_ns is not None:
            kv_ready = ready_ns / 1000
    score_barriers = 2 if waves > 1 else 0
    merge_barriers = 2 if soft["shared_partials"] else 0   # publish wave maxima, then sums
    barriers_per_panel = score_barriers + int(not direct_issue and waves > 1) + merge_barriers
    rendezvous = kv_ready + (score_barriers + merge_barriers) * barrier
    reuse_barrier = barrier if waves > 1 and (direct_issue or strategy.pipeline_stages == 1) else 0.0
    def panel_phases(blocks):
        producer = _kv_producer_us(profile, strategy.movement_engine, kv_loads, waves, blocks, shared_cu_bw)

        def mma_phase(cols, steps, owners, terms):
            insts = groups * row_frags * cols * steps * terms
            return max(issue_us(mma_unit, blocks * insts * mma.work_per_wave_inst, blocks * owners),
                       steps * mma_latency)

        qk_feed = blocks * key_read_bytes / shared_cu_bw
        pv_feed = blocks * value_read_bytes / shared_cu_bw
        if direct_issue:
            # The register ABI already identifies independent LDGs, their
            # lane widths and owning waves. Only P is fetched from shared.
            def register_feed(name, width, owners, count):
                data = direct_issue["operand_load_service"].get(name, {})
                ldg = _register_fragment_feed_us(profile, width, groups * data.get("panel_equivalent_requests", count),
                                                owners, blocks)
                fill = groups * blocks * data.get("panel_fill_bytes", 0) * cus / (memory.l2_hot_read_bw_gbs * 1000)
                return max(ldg, fill)
            qk_feed = register_feed("K", direct_issue["qk_operand_bytes_per_lane"], qk_owners, qk_cols * qk_depth)
            pv_feed = register_feed("V", direct_issue["pv_operand_bytes_per_lane"], pv_owners, value_wave_reads / groups)
        qk = max(mma_phase(qk_cols, qk_depth, qk_owners, 1), qk_feed)
        pv = mma_phase(pv_cols, pv_depth, pv_owners, components)
        gather = pv_feed
        packing = issue_us("ialu_u32", blocks * value_pack_insts * wave, blocks * pv_owners)
        addressing = issue_us("ialu_u32", blocks * address_insts * wave, blocks * pv_owners)
        load_use = 0.0
        if subword_gather:
            gather = max(gather, blocks * bank_rounds * bank_probe.get("ns_per_bank_round", 0) / 1000)
            # P and V can issue together, and meet at the same MMA. While
            # waiting for one fragment an owner can issue its other fragments.
            # The carry load feeds a separate, dependent FP32 rescale.
            latency = memory.l1_hit_latency_ns / 1000
            independent = groups * min(value_fragments, prob_fragments) / pv_owners
            covered = (independent - 1) * components * mma_latency
            load_use = pv_depth * max(0.0, latency - covered) + latency
        qk += guard_ticks / clock_mhz * fragment_lane_outputs * ceil(groups * row_frags * qk_cols / qk_owners)
        pv += guard_ticks / clock_mhz * fragment_lane_outputs * ceil(groups * row_frags * pv_cols / pv_owners)
        soft_owners = blocks * soft["owners"]
        softmax = max(softmax_ticks / clock_mhz,
                      issue_us("shfl", blocks * 2 * soft["shuffle_steps"] * wave, soft_owners),
                      issue_us("sfu_exp2", blocks * (score_elements + groups * rows), soft_owners),
                      issue_us("cvt", blocks * probability_write_bytes / operand_bytes, soft_owners)
                      if pack_probability else 0.0)
        # The payload probe and the byte floor price the same transfer.
        # Each of the two publications has a different amount of data.
        handoff_floor = (handoff or 0.0) if score_barriers else 0.0
        exchange = (max(handoff_floor, blocks * logit_exchange_bytes / shared_cu_bw)
                    + max(handoff_floor, blocks * (probability_write_bytes + probability_read_bytes) / shared_cu_bw))
        partial_bytes = (soft["shared_partials"] + soft["shared_reads"]) * acc_bytes
        exchange += merge_barriers * max(handoff_floor, blocks * partial_bytes / shared_cu_bw)
        consumer = qk + exchange + softmax + addressing + gather + load_use + packing + pv + rendezvous
        shared_store = (blocks * sum(data for _, _, data in kv_loads) / shared_cu_bw
                        if strategy.movement_engine == MovementEngine.LDG_STS else 0.0)
        return dict(producer_us=producer, producer_shared_store_us=shared_store,
                    consumer_us=consumer, qk_us=qk, softmax_us=softmax,
                    score_exchange_us=exchange, pv_operand_gather_us=gather, v_address_us=addressing,
                    pv_load_to_use_us=load_use, v_pack_us=packing,
                    pv_us=pv, barriers_us=rendezvous)

    one_cta = panel_phases(1)
    deferred = strategy.pipeline_stages > 1 and strategy.wait_policy == WaitPolicy.DEFERRED
    cohorts = []
    total = 0.0
    for cohort_ctas, repetitions in residency_cohorts(occupancy.grid_blocks, cus, occupancy.blocks_per_cu_residency):
        blocks = ceil(cohort_ctas / cus)
        phases = one_cta if blocks == 1 else panel_phases(blocks)
        train = panel_train_us(phases["producer_us"], phases["consumer_us"], panels, deferred, reuse_barrier)
        total += repetitions * train
        cohorts.append(dict(grid_ctas=cohort_ctas, active_cus=min(cus, cohort_ctas),
                            ctas_per_cu=blocks, repetitions=repetitions, service_us=train, **phases))
    return dict(service_us=total, panels_on_longest_partition=panels, cohorts=cohorts,
                one_cta_producer_us=one_cta["producer_us"], one_cta_consumer_us=one_cta["consumer_us"],
                qk_fragment_owners_per_cta=qk_owners, pv_fragment_owners_per_cta=pv_owners,
                kv_wave_requests_per_panel={role: load[1] for role, load in zip(("K", "V"), kv_loads)},
                chip_kv_wave_requests=chip_loads,
                softmax_owners_per_cta=soft["owners"],
                softmax_wave_jobs_per_panel=soft["jobs"], shuffle_levels_per_tree=soft["levels"],
                softmax_cross_wave_merge_levels=soft["merge_levels"],
                softmax_cross_wave_barriers_per_panel=merge_barriers,
                softmax_wave_partials_per_tree=soft["shared_partials"],
                logit_exchange_bytes_per_panel=logit_exchange_bytes,
                probability_write_bytes_per_panel=probability_write_bytes,
                probability_operand_bytes_per_panel=probability_read_bytes,
                v_scalar_wave_reads_per_panel=value_wave_reads, v_pack_wave_instructions_per_panel=value_pack_insts,
                v_address_wave_instructions_per_panel=address_insts, v_bank_rounds_per_panel=bank_rounds,
                active_lanes_in_score_tail=tail_lanes, shuffle_clamp_ticks_per_tree=clamp_ticks,
                cta_barriers_per_panel=barriers_per_panel, reuse_barrier_between_panels_us=reuse_barrier,
                kv_ready_handoff_us=kv_ready, score_handoffs_per_panel=score_barriers,
                kv_source="register" if direct_issue else "shared",
                barrier_pair_us=pair, shared_handoff_increment_us=handoff,
                scope="Longest packed query tile and KV partition on whole busiest-CU residency cohorts.")


def sdpa_head_group(stage):
    """A tile of adjacent query heads shares both physical KV operands up to their common group."""
    if len(stage.active_axes) < 4:
        return 1
    head = stage.active_axes[-4]
    key, value = stage.accesses[1:3]
    return gcd(dict(key.grouped_axes).get(head, 1), dict(value.grouped_axes).get(head, 1))


def _projected_online_attention(spec, stage, axes):
    """Issue geometry for a full, rectangular QK/PV pair with folded batch/head axes."""
    if stage.kind != StageKind.MMA_LOOP or len(stage.active_axes) < 3 or len(stage.accesses) != 4:
        return None
    *outer, row, channel, panel = stage.active_axes
    query, key, value, output = stage.accesses
    query_axes = (*outer, row, channel)
    kv_axes = (*outer, panel, channel)
    if (panel != stage.op_counts.tile_rescaling_axis or query.indexed_axes != query_axes
            or output.indexed_axes != query_axes or "write" not in output.access_mode
            or any(a.indexed_axes != kv_axes for a in (key, value))
            or any("read" not in a.access_mode or a.is_indirect_gather for a in (query, key, value))):
        return None
    groups, rows, width, tokens = (prod(axes[a].extent for a in outer), axes[row].extent,
                                   axes[channel].extent, axes[panel].extent)
    tensors = spec.tensor_map()
    # These two projections must really describe full, equally wide matrix
    # operands. A quantized, broadcast or sparsely visited panel has different work.
    for access, count in ((query, rows), (output, rows), (key, tokens), (value, tokens)):
        t = tensors.get(access.tensor_name)
        if (t is None or not t.shape or t.shape[-1] != width or t.num_elements != groups * count * width
                or access.bytes_per_point not in (None, t.dtype.bytes_exact)
                or access.grouped_axes or access.elements_per_point != 1):
            return None
    # QK and PV each perform a multiply/add per logical point, and softmax
    # exponentiates once per score, shared across the value channels.
    if (stage.op_counts.per_iter_ops.get("mma_auto") != 4
            or stage.op_counts.per_iter_ops.get("sfu_exp2") != 1 / width):
        return None
    layouts = {}
    for role, a in (("key_layout", key), ("value_layout", value)):
        t = tensors[a.tensor_name]
        # The physical contract can place the sequence before or after a head
        # dimension that the stage folded into its outer group.
        if tuple(axes[axis].extent for axis in a.indexed_axes) == t.shape:
            dim = a.indexed_axes.index(panel)
        else:
            dims = [i for i, size in enumerate(t.shape[:-1]) if size == tokens]
            if len(dims) != 1:
                return None
            dim, = dims
        strides = t.physical_strides
        pitch = strides[dim] if strides else prod(t.shape[dim + 1:]) * t.stride_elements
        layouts[role] = (pitch, strides[-1] if strides else t.stride_elements, t.alignment_bytes)
    return dict(query_heads=groups, query_length=rows, key_width=width, value_width=width,
                sequence_capacity=tokens, priced_seq_lens=(tokens,), causal_upper_left=False,
                head_group_size=1, **layouts)


def online_attention_detail(spec, stage, axis_map):
    """Resolve QK and PV from their source primitive or explicit operand projections."""
    if spec is None or not stage.op_counts.tile_rescaling_axis:
        return None
    source = next((p for p in spec.tags.get("primitive_contracts", ())
                   if "sdpa" in p and p["id"] in stage.primitive_ids), {})
    if stage.stage_id in ("paged_online", "paged_online_simt"):
        detail = spec.tags.get("paged_kv")
        if detail is None:
            return None
        channel = stage.active_axes[-2]
        operands = (("value" if channel in a.indexed_axes else "key", a) for a in stage.accesses
                    if a.is_indirect_gather and a.tensor_name not in detail["page_tables"])
    else:
        detail = dense_online_attention_detail(spec, stage, axis_map, standalone_only=False)
        if detail is None:
            return None if source else _projected_online_attention(spec, stage, axis_map)
        # Materialized input producers arrive over DAG edges; their entries
        # are omitted from stage.accesses. A possible fourth read is the mask.
        roles = (r for r, p in zip(("query", "key", "value"), source.get("input_producers", (None,) * 3)) if p is None)
        operands = ((r, a) for r, a in zip(roles, (a for a in stage.accesses if a.access_mode == "read")) if r != "query")
    layouts = {}
    tensors = spec.tensor_map()
    for role, access in operands:
        operand = tensors[access.tensor_name]
        # Dense views end in [token, channel]; page pools end in [token, head, channel].
        axis = -3 if access.is_indirect_gather else -2
        strides = operand.physical_strides
        pitch = strides[axis] if strides else prod(operand.shape[axis + 1:]) * operand.stride_elements
        layouts[role + "_layout"] = (pitch, strides[-1] if strides else operand.stride_elements, operand.alignment_bytes)
    return dict(detail, **layouts, kv_view_offsets_bytes=source.get("sdpa", {}).get("kv_view_offsets_bytes", (0, 0)))


def dense_online_attention_detail(spec, stage, axis_map, *, standalone_only=True):
    """Resolve a dense online stage through its source operand contract."""
    if spec is None or not stage.op_counts.tile_rescaling_axis:
        return None
    if len(stage.primitive_ids) != 1 or stage.op_counts.tile_rescaling_axis != stage.active_axes[-1]:
        return None
    primitives = spec.tags.get("primitive_contracts", ())
    primitive = next((p for p in primitives
                      if p["id"] == stage.primitive_ids[0] and "sdpa" in p), None)
    if primitive is None:
        return None
    args = primitive["sdpa"]
    # Framework expansion can move softmax into a separate stage while
    # retaining the source primitive ID on its contraction.
    standalone = (len(primitives) == 1 and args.get("accumulator_dtype") == "fp32"
                  and "sfu_exp2" in stage.op_counts.per_iter_ops)
    if standalone_only and not standalone:
        return None
    # Every broadcast batch/head tuple has its own output score rows. There can
    # be zero, one or several leading dimensions in the public PyTorch contract.
    return {
        "query_heads": prod(axis_map[a].extent for a in stage.active_axes[:-3]),
        "query_length": args["query_length"],
        **({"head_group_size": sdpa_head_group(stage)} if standalone else {}),
        "key_width": args["qk_width"],
        "value_width": args["value_width"],
        "sequence_capacity": args["kv_length"],
        "priced_seq_lens": (args["kv_length"],),
        "causal_upper_left": args["mask_kind"] == "causal_upper_left",
    }


def attention_work(detail, axes, tiles, atom=None, *, split_k=1):
    """Each output stripe recomputes QK. QK and PV use different contraction widths."""
    *outer, query, value, seq = axes
    q_len, width, v_width = detail["query_length"], detail["key_width"], detail["value_width"]
    q_tile, v_tile, k_tile = (
        tiles.get(a, extent)
        for a, extent in ((query, q_len), (value, v_width), (seq, detail["sequence_capacity"]))
    )
    row_tiles, stripes = ceil(q_len / q_tile), ceil(v_width / v_tile)
    heads = detail["query_heads"]
    head_tile = gcd(tiles.get(outer[-1], 1), detail.get("head_group_size", 1)) if outer else 1
    packed_rows = head_tile * q_tile
    lens = detail["priced_seq_lens"]
    causal = detail.get("causal_upper_left", False)
    if causal:
        # Row i can read keys 0..i. Key columns beyond the entire query tile
        # can be skipped; columns within its diagonal tile are predicated.
        score_pairs = sum((min(q_len, n) * (min(q_len, n) + 1) // 2
                           + max(q_len - n, 0) * n) for n in lens) * heads
    else:
        score_pairs = sum(lens) * heads * q_len
    score_ops = 2 * score_pairs * width * stripes
    value_ops = 2 * score_pairs * v_width
    ledger = {
        "mode": "simt" if atom is None else "mma",
        "query_head_axis": outer[-1] if outer else None,
        "query_heads_per_tile": head_tile,
        "matrix_rows_per_tile": packed_rows,
        "split_count": split_k,
        "panels_on_longest_partition": ceil(ceil(_longest_key_span(detail) / k_tile) / split_k),
        "output_stripes": stripes,
        "recomputed_qk_per_score": stripes,
        "useful_flops": 2 * score_pairs * (width + v_width),
        "qk_issued_flops": score_ops,
        "pv_issued_flops": value_ops,
    }
    if atom is not None:
        m, n, k = atom
        # Adjacent heads in a tile consume the same K/V operand. Each
        # (query head, query position) owns an independent accumulator row.
        if causal:
            panel_visits = sum(ceil(min(start + q_tile, q_len, length) / k_tile)
                               for start in range(0, q_len, q_tile) for length in lens)
        else:
            panel_visits = row_tiles * sum(ceil(length / k_tile) for length in lens)
        row_fragments = (heads // head_tile) * ceil(packed_rows / m) * stripes * panel_visits
        qk = row_fragments * ceil(k_tile / n) * ceil(width / k)
        pv = row_fragments * ceil(v_tile / n) * ceil(k_tile / k)
        components = detail.get("pv_probability_components", 1)
        pv *= components
        ledger.update(
            atom_mnk=list(atom),
            pv_probability_components=components,
            row_fragments_per_tile=ceil(packed_rows / m),
            qk_fragments=qk,
            pv_fragments=pv,
            qk_issued_flops=qk * 2 * m * n * k,
            pv_issued_flops=pv * 2 * m * n * k,
        )
    return ledger
