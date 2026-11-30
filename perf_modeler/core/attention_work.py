"""Arithmetic issued by one-pass QK, online softmax and PV with independently owned output tiles."""

from math import ceil, gcd, prod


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
    panels = ceil(max(detail["priced_seq_lens"]) / key_tile)
    # The score maximum precedes subtraction and exp. Output values and the
    # denominator reduce in parallel; one path suffices for this lower bound.
    reduce_max = (key_tile - 1).bit_length() * scalar
    ticks = qk + reduce_max + scalar + exponent + pv
    # Indirect paged lookups require an index load before the indexed K load.
    # Contiguous SDPA still pays one L1 hit per panel fetch.
    page_to_key_us = (2 if indirect else 1) * profile.memory.l1_hit_latency_ns / 1000
    body = panels * (page_to_key_us + ticks / (1000 * clock_ghz))
    final_normalize_ticks = 0.0
    if ledger["mode"] == "simt":
        # P is retained unnormalized. Its denominator reduction and PV can run
        # in parallel. Output scaling can start only when both PV and reciprocal
        # are available, and is needed once after the last panel.
        denominator = (key_tile - 1).bit_length() * scalar
        reciprocal = units.get("sfu_rcp")
        reciprocal_ticks = reciprocal.true_latency_ticks if reciprocal else 0.0
        final_normalize_ticks = max(0, denominator + reciprocal_ticks - pv) + scalar
        body += final_normalize_ticks / (1000 * clock_ghz)
    carry_ticks = 2 * scalar + exponent + units["vfma_f32"].true_latency_ticks
    return {"panels_on_longest_row": panels, "panel_ticks": ticks, "final_normalize_ticks":final_normalize_ticks,
            "interpanel_carry_us": (panels - 1) * carry_ticks / (1000 * clock_ghz),
            "dependent_page_to_key_us": page_to_key_us, "body_floor_us": body}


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
    panels = ceil(max(detail["priced_seq_lens"]) / key_tile)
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
        operations = columns * components * depth * unit.work_per_wave_inst
        return max(operations / rate, depth * latency)

    qk_us = contraction_us(qk_columns, qk_k)
    pv_us = contraction_us(pv_columns, pv_k, terms)
    # In the measured register ABI every lane supplies consecutive K values for
    # a given matrix row/column. K[token,depth] already has those contiguous.
    # For PV these values are V[token+i,channel], in distinct token rows. Read
    # them independently in the direct path. The three PV products reuse V.
    per_lane = k // (wave // rows)
    length = max(detail["priced_seq_lens"])
    tails = [min(key_tile, length - s) for s in range(0, length, key_tile)]
    qk_loads = sum(ceil(live / n) * qk_k for live in tails)
    pv_loads = pv_columns * sum(ceil((live-j) / k) for live in tails for j in range(min(live, per_lane)))
    rates = issue["requests_per_us"]["ldg"]
    # Resident waves that own no matrix fragment cannot issue operand loads.
    # A sparse grid can supply fewer CTAs per active CU than register residency permits.
    grid = occupancy.grid_blocks
    ctas_per_active_cu = min(grid / occupancy.active_cu_count, occupancy.blocks_per_cu_residency)
    owner_rates = issue.get("operand_owner_ldg", {}).get("requests_per_us", {})
    operands = {}
    read_us = 0.0
    for name, width, columns, requests in (("K", 2*per_lane, qk_columns, qk_loads),
                                          ("V", 2, pv_columns, pv_loads)):
        owners = min(waves, columns)
        issuing_waves = ctas_per_active_cu * owners
        # The sparse-owner microprobe covers up to eight issuers per CU.
        # Use the ordinary LDG curve for higher densities when available.
        points = {**rates.get(str(width), {}), **owner_rates.get(str(width), {})}
        if not points:
            continue
        rate, interpolation = _load_rate(points, issuing_waves)
        service = grid * requests / (chip_fraction * rate)
        operands[name] = {"owners_per_cta": owners, "issuing_waves_per_active_cu": issuing_waves,
                          "requests_per_us_full_chip": rate, "interpolation": interpolation,
                          "wave_requests": grid * requests, "service_us": service}
        read_us += service
    return {"qk_fragment_owners_per_cta": min(waves, qk_columns),
            "pv_fragment_owners_per_cta": min(waves, pv_columns),
            "qk_K_loads_per_cta": qk_loads, "pv_V_scalar_loads_per_cta": pv_loads,
            "qk_operand_bytes_per_lane": 2 * per_lane, "pv_operand_bytes_per_lane": 2,
            "operand_load_service": operands, "direct_operand_issue_us": read_us, "one_cta_qk_pv_service_us": panels * (qk_us + pv_us),
            "source": layout["source"], "scope": "Direct register operands. A shared transpose or a register exchange has a different issue schedule."}


def online_attention_detail(spec, stage, axis_map):
    """Resolve the two contractions from their source primitive, including a fused SDPA."""
    if spec is None or not stage.op_counts.tile_rescaling_axis:
        return None
    if stage.stage_id in ("paged_online", "paged_online_simt"):
        return spec.tags.get("paged_kv")
    if len(stage.primitive_ids) != 1 or stage.op_counts.tile_rescaling_axis != stage.active_axes[-1]:
        return None
    primitive = next((p for p in spec.tags.get("primitive_contracts", ())
                      if p["id"] == stage.primitive_ids[0] and "sdpa" in p), None)
    if primitive is None:
        return None
    args = primitive["sdpa"]
    # Every broadcast batch/head tuple has its own output score rows. There can
    # be zero, one or several leading dimensions in the public PyTorch contract.
    return {
        "query_heads": prod(axis_map[a].extent for a in stage.active_axes[:-3]),
        "query_length": args["query_length"],
        "key_width": args["qk_width"],
        "value_width": args["value_width"],
        "sequence_capacity": args["kv_length"],
        "priced_seq_lens": (args["kv_length"],),
        "causal_upper_left": args["mask_kind"] == "causal_upper_left",
    }


def attention_work(detail, axes, tiles, atom=None):
    """Each output stripe recomputes QK. QK and PV use different contraction widths."""
    *outer, query, value, seq = axes
    q_len, width, v_width = detail["query_length"], detail["key_width"], detail["value_width"]
    q_tile, v_tile, k_tile = (
        tiles.get(a, extent)
        for a, extent in ((query, q_len), (value, v_width), (seq, detail["sequence_capacity"]))
    )
    row_tiles, stripes = ceil(q_len / q_tile), ceil(v_width / v_tile)
    heads = detail["query_heads"]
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
        "output_stripes": stripes,
        "recomputed_qk_per_score": stripes,
        "useful_flops": 2 * score_pairs * (width + v_width),
        "qk_issued_flops": score_ops,
        "pv_issued_flops": value_ops,
    }
    if atom is not None:
        m, n, k = atom
        # Each CTA owns the same instruction schedule, including the partial final tile.
        # Head and batch are independent; this mapping does not pack separate heads into one matrix row.
        if causal:
            panel_visits = sum(ceil(min(start + q_tile, q_len, length) / k_tile)
                               for start in range(0, q_len, q_tile) for length in lens)
        else:
            panel_visits = row_tiles * sum(ceil(length / k_tile) for length in lens)
        row_fragments = heads * ceil(q_tile / m) * stripes * panel_visits
        qk = row_fragments * ceil(k_tile / n) * ceil(width / k)
        pv = row_fragments * ceil(v_tile / n) * ceil(k_tile / k)
        components = detail.get("pv_probability_components", 1)
        pv *= components
        ledger.update(
            atom_mnk=list(atom),
            pv_probability_components=components,
            qk_fragments=qk,
            pv_fragments=pv,
            qk_issued_flops=qk * 2 * m * n * k,
            pv_issued_flops=pv * 2 * m * n * k,
        )
    return ledger
