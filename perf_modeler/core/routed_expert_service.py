"""Cost individual expert-routing schedules from an assignment contract and hardware microprobes."""

from math import ceil, hypot

from ..schemas.types import DType
from .cost_estimator import _empty_grid_floor
from .grouped_matrix import grouped_matrix_work


def _grid_body(profile, threads, grid, service):
    # Grid service includes device entry/exit. The resource service is the work inside the kernel.
    entry = profile.native_activity_envelope(threads, grid)["estimate_us"]
    grid_floor, _ = _empty_grid_floor(profile, threads, grid)
    return max(grid_floor, entry + service)


def _align_choices(d, profile, padded):
    a, e, b = d["assignments"], d["experts"], d["row_block"]
    q, mem, units = profile.quota, profile.memory, profile.compute.units
    wave = q.wave_size
    tree_step = (
        units["shfl"].true_latency_ticks + units["ialu_u32"].true_latency_ticks
    ) / q.active_clock_mhz_burst
    add = units["ialu_u32"].true_latency_ticks / q.active_clock_mhz_burst
    arrival = mem.hbm_zero_load_latency_ns / 1000
    # One wave scans a segment of V routes. Per-lane items for V>wave are locally folded.
    # The scatter scan keeps the number of prior matches across segments.
    active_lanes = max(1, min(a, wave))
    rows = []
    for width in (wave, 2 * wave, 4 * wave):
        segments = ceil(a / width)
        local = ceil(width / wave)
        reduce_chain = (local - 1) * add + (active_lanes - 1).bit_length() * tree_step
        count_bytes = 4 * e * a
        count_service = max(
            count_bytes / (mem.l2_hot_read_bw_gbs * 1000),
            arrival + segments * (reduce_chain + add),
        )
        prefix_depth = (min(e, wave) - 1).bit_length() * tree_step + (
            ceil(e / wave) - 1
        ) * add
        scatter_chain = (local - 1) * add + (active_lanes - 1).bit_length() * tree_step
        write_bytes = (padded + padded // b + 1) * 4
        scatter_service = max(
            (count_bytes + 4 * e * e) / (mem.l2_hot_read_bw_gbs * 1000),
            write_bytes / (mem.hbm_peak_bw_write_only_gbs * 1000),
            arrival + prefix_depth + segments * (scatter_chain + add),
        )
        count = _grid_body(profile, wave, e, count_service)
        scatter = _grid_body(profile, wave, e, scatter_service)
        rows.append(
            {
                "name": f"scan_v{width}",
                "width": width,
                "warps": 1,
                "stages": 1,
                "padded_rows": padded,
                "assignment_comparisons": 2 * a * e,
                "segments": segments,
                "count_body_us": count,
                "scatter_body_us": scatter,
                "valid_output_bytes": write_bytes,
                "predicted_us": count + scatter,
            }
        )
    return rows


def _projection_choices(d, profile, histogram, block):
    work = grouped_matrix_work(
        histogram,
        d["n"],
        d["k"],
        DType.BF16,
        profile,
        distinct_input_rows=d["m"],
        row_tile=block,
        packed_row_capacity=d["capacity"],
        weight_output=d["weighted"],
    )
    if "options" not in work:
        return [], work
    unit = profile.compute.units["mma_bf16"]
    mem, q = profile.memory, profile.quota
    hbm_r = work["compulsory_read_bytes"]
    hbm_w = work["output_bytes"]
    tot_hbm = hbm_r + hbm_w
    write_share = hbm_w / max(1.0, tot_hbm)
    if write_share < 0.05:
        turn_alpha = write_share / 0.05
        asym_bw = (
            mem.hbm_peak_bw_read_only_vec4_gbs * (1.0 - turn_alpha)
            + mem.hbm_peak_bw_2r1w_vec4_gbs * turn_alpha
        )
    elif hbm_r >= 1.6 * hbm_w:
        asym_bw = mem.hbm_peak_bw_2r1w_vec4_gbs
    else:
        asym_bw = mem.hbm_peak_bw_1r1w_vec4_gbs
    threads = 4 * q.wave_size
    p = profile.compute.roofline_lp_exponent
    chain = mem.hbm_zero_load_latency_ns / 1000.0 + 2.0 * mem.l2_hit_latency_ns / 1000.0
    choices = []
    for opt in work["options"]:
        bm, bn, bk = (opt[key] for key in ("block_m", "block_n", "block_k"))
        grid, live = opt["launch_grid_ctas"], opt["active_grid_ctas"]
        # One padded-count read per launched CTA. Live CTAs additionally read the expert ID and BM route IDs.
        route_bytes = 4 * (grid + (1 + bm) * live)
        smem_cta = int(2 * (bm + bn) * bk * DType.BF16.bytes_exact)
        blks_per_cu = max(
            1,
            min(
                q.max_blocks_per_cu,
                q.shared_mem_per_cu_bytes // max(1, smem_cta),
                q.max_threads_per_cu // threads,
            ),
        )
        conc_ctas = min(live, q.cu_count * blks_per_cu)
        v_chip = min(tot_hbm * 0.75 + 1024.0, float(conc_ctas * smem_cta))
        hbm_conc = v_chip / (v_chip + mem.littles_law_half_sat_bytes)
        hbm_us = tot_hbm / (max(1.0, asym_bw * hbm_conc) * 1000.0)

        cu_frac = min(1.0, max(1, live) / float(q.cu_count))
        l2_bw_eff = max(1.0, mem.l2_hot_read_bw_gbs * cu_frac)
        l2_total_bytes = opt["cta_panel_read_bytes"] + route_bytes
        demand = l2_total_bytes / (1000.0 * l2_bw_eff)
        l2_only_bytes = max(0.0, l2_total_bytes - hbm_r)
        l2_marg_us = l2_only_bytes / (1000.0 * l2_bw_eff)
        mem_us = max(demand, hypot(hbm_us, l2_marg_us))

        padded_k = ceil(d["k"] / bk) * bk
        issued = 2 * opt["padded_rows"] * ceil(d["n"] / bn) * bn * padded_k
        mma = (
            issued
            / (unit.peak_rate_tops_burst * 1e6)
            * max(1, q.cu_count / max(live, 1))
        )
        roof_us = (mem_us**p + mma**p) ** (1.0 / p)
        # The guard, packed index operands, and addressed activation/weight fetch form a serial load chain.
        effective = chain + roof_us
        time = _grid_body(profile, threads, grid, effective)
        choices.append(
            {
                **opt,
                "name": f"dot_n{bn}",
                "predicted_us": time,
                "issued_flops": issued,
                "packed_metadata_bytes": route_bytes,
                "metadata_to_payload_us": chain,
                "hbm_us": hbm_us,
                "l2_marginal_us": l2_marg_us,
                "mem_us": mem_us,
                "roofline_us": roof_us,
                "mma_us": mma,
                "l2_panel_us": demand,
                "warps": 4,
                "stages": 1,
            }
        )
    return choices, work


def routed_report(profile, spec, base=None, *, histogram=None, row_block=None):
    """A histogram is valid only for this invocation. The grouped row block comes from its actual packer."""
    d = spec.tags["routed_experts"]
    hist = d.get("group_lengths") if histogram is None else list(histogram)
    if hist is not None and (
        len(hist) != d["experts"]
        or any(x < 0 for x in hist)
        or sum(hist) != d["assignments"]
    ):
        raise ValueError(
            "Expert population must match all assignment slots and the declared expert set"
        )
    block = d.get("row_block", row_block)
    a, e = d["assignments"], d["experts"]
    active_bounds = [int(a > 0), min(e, a)]
    ledger = dict(
        d, group_lengths=hist, row_block=block, active_expert_bounds=active_bounds
    )
    if block:
        groups = min(e, a)
        low = ceil(a / block) * block
        high = min(
            (groups + (a - groups) // block) * block,
            (d["capacity"] // block) * block,
            d["block_capacity"] * block,
        )
        ledger["valid_padded_rows_range"] = [low, high]
    if d["kind"] == "projection":
        ledger.update(
            useful_flops=2 * a * d["n"] * d["k"],
            output_bytes=2 * a * d["n"],
            cold_weight_bytes_range=[2 * g * d["n"] * d["k"] for g in active_bounds],
        )
    choices = []
    if d["kind"] == "align":
        if hist is None:
            lower = _align_choices(d, profile, low)
            upper = _align_choices(d, profile, high)
            ledger["candidate_time_ranges"] = [
                {
                    "name": l["name"],
                    "predicted_us_range": [l["predicted_us"], h["predicted_us"]],
                }
                for l, h in zip(lower, upper)
            ]
            if all(
                l["predicted_us"] == h["predicted_us"] for l, h in zip(lower, upper)
            ):
                choices = [
                    {**c, "padded_rows": None, "valid_output_bytes": None}
                    for c in lower
                ]
                ledger["time_basis"] = (
                    "The count/scan dependency dominates output stores across every valid padding count."
                )
        else:
            choices = _align_choices(
                d, profile, sum(ceil(c / block) * block for c in hist)
            )
    elif hist is not None and block:
        choices, work = _projection_choices(d, profile, hist, block)
        ledger["resource_ledger"] = {
            k: v for k, v in work.items() if k not in ("options", "selected")
        }
    elif d["kind"] == "projection" and block and a > 0 and e > 0:
        g = min(e, a)
        min_active_hist = [a] + [0] * (e - 1)
        balanced_hist = [a // g + (1 if i < a % g else 0) for i in range(g)] + [0] * (e - g)
        skew_max_hist = [a - (g - 1)] + [1] * (g - 1) + [0] * (e - g)
        bound_times = {}
        for label, bound_hist in (
            ("min_active_us", min_active_hist),
            ("balanced_us", balanced_hist),
            ("max_active_us", skew_max_hist),
        ):
            bound_choices, _ = _projection_choices(d, profile, bound_hist, block)
            if bound_choices:
                bound_times[label] = min(c["predicted_us"] for c in bound_choices)
        if bound_times:
            ledger["predicted_us_bounds"] = {
                **bound_times,
                "range_us": [min(bound_times.values()), max(bound_times.values())],
                "scope": "缺少本次路由直方图时的物理端点预测区间（1 激活专家至最大激活专家），不作为单次精确点预测。",
            }
    request = spec.tags.get("dot_roundoff")
    if (
        d["kind"] == "projection"
        and request
        and request.get("mode", "guaranteed") == "guaranteed"
    ):
        from .routed_fma import exact_lattice, candidates

        proof = exact_lattice(d, request)
        ledger["precision_evidence"] = proof or {
            "status": "unresolved",
            "reason": "Routed operands or scaling lack an exact-subset-sum bound.",
        }
        choices = (
            candidates(d, profile, block, hist, proof, _grid_body)
            if proof and hist is not None and block
            else []
        )
    from ..schemas.types import MemoryLayout

    if any(
        t.layout != MemoryLayout.ROW_MAJOR
        or not t.is_physically_dense()
        or (
            t.physical_strides
            and any(
                t.physical_strides[i] < t.physical_strides[i + 1]
                for i in range(len(t.shape) - 1)
                if t.shape[i] > 1 and t.shape[i + 1] > 1
            )
        )
        for t in spec.tensors
    ):
        choices = []
        ledger["unpriced_layout"] = (
            "Packed contiguous row-major buffers are required by the current candidate loads."
        )
    if d["kind"] == "projection" and (
        spec.numerical_contract.min_mul_dtype != DType.BF16
        or spec.numerical_contract.min_acc_dtype != DType.FP32
    ):
        choices = []
        ledger["unpriced_precision"] = (
            "Current routed MMA lowering uses BF16 products accumulated in FP32."
        )
    selected = (
        min(
            choices,
            key=lambda c: (
                c["predicted_us"],
                c.get("cta_panel_read_bytes", 0),
                c["name"],
            ),
        )
        if choices
        else None
    )
    cost = selected["predicted_us"] if selected else None
    ledger["candidates"] = choices
    ledger["scope"] = (
        "Two one-wave/one-expert kernels, count and stable scatter. The critical path uses lane folds and a shuffle tree; "
        "the measured compiler implementation may issue additional scan operations."
        if d["kind"] == "align"
        else "Indirect activation gather, BF16 expert dot with FP32 accumulation and route scatter. "
        "Cold expert weights, hot metadata; compiled panel instruction order and cache residency are unobserved."
    )
    selected_dag = d["kind"]
    if request and selected and selected.get("arithmetic") == "exact_wave_fma32":
        selected_dag = "routed_fma32_wave_tree"
        ledger["scope"] = (
            "One wave per physical output column, packed-row routing, per-lane FP32 FMA, then shuffle reduction and BF16 rounding. Cold inputs."
        )
    return {
        **(base or {}),
        "routed_experts": ledger,
        "prediction_status": "candidate_estimate"
        if selected
        else "conditional_routing",
        "predicted_us": cost,
        "optimal_us": cost,
        "device_body_us": cost,
        "reference_us": None,
        "body_scope": "所列候选的设备核体预算，与同次设备核体之和比较。",
        "timing_scope": "Kineto 设备核活动之和，单位 µs。",
        "selected": {"dag": selected_dag, "strategy": selected, "stages": []}
        if selected
        else None,
        "candidate_graphs": {},
    }


class ConditionalRoutingRequired(NotImplementedError):
    """Expose shape-only work and ranges to callers that request a scalar ModelingReport."""

    def __init__(self, forecast):
        self.forecast = forecast
        super().__init__(
            "专家投影缺少本次有效路由分组或受支持的数值/布局条件；工作量与候选区间见 forecast.routed_experts。"
        )


def modeling_report(platform, spec):
    """Adapt the same routed schedule costs to the standard KernelSpec solver report."""
    from dataclasses import replace
    from .attribution import build_bottleneck_attribution
    from .constraint_pruner import check_constraints_and_occupancy
    from .cost_estimator import _compute_kernel_launch_overhead_us
    from ..schemas.kernel_schema import (
        ModelingReport,
        StageBreakdown,
        StrategyEvaluation,
        StrategyPoint,
    )

    profile = platform.profile
    forecast = routed_report(profile, spec)
    d = forecast["routed_experts"]
    if not forecast["selected"]:
        raise ConditionalRoutingRequired(forecast)
    from .routed_fma import bind_routed_precision

    if forecast["selected"]["dag"] == "routed_fma32_wave_tree":
        spec = replace(spec, candidate_dags=list(spec.candidate_dags))
        bind_routed_precision(spec)
    dag = next(
        dag for dag in spec.candidate_dags if dag.dag_id == forecast["selected"]["dag"]
    )
    align = d["kind"] == "align"
    physical_axes = [
        replace(
            axis,
            extent=d["capacity"]
            if axis.name == "assignment" and not align
            else axis.extent,
            grid_parallel=axis.name
            in ({"expert"} if align else {"assignment", "column"}),
        )
        for axis in dag.axes
    ]
    physical = replace(dag, axes=physical_axes)
    candidates = []
    for c in d["candidates"]:
        tiles = (
            (("expert", 1), ("assignment", c["width"]))
            if align
            else (
                ("expert", 1),
                (
                    "assignment",
                    1 if c.get("arithmetic") == "exact_wave_fma32" else c["block_m"],
                ),
                ("column", c["block_n"]),
                ("contract", c["block_k"]),
            )
        )
        point = StrategyPoint(
            dag.dag_id,
            tiles,
            c["warps"] * profile.quota.wave_size,
            edge_residences=tuple(
                (edge.edge_id, edge.allowed_residences[0]) for edge in dag.edges
            ),
            mul_dtype=spec.numerical_contract.min_mul_dtype,
            acc_dtype=spec.numerical_contract.min_acc_dtype,
        )
        valid, _, _, occupancy = check_constraints_and_occupancy(
            spec, physical, point, profile
        )
        if not valid:
            continue
        units = (
            [
                ("count_routes", c["count_body_us"]),
                ("pack_route_indices", c["scatter_body_us"]),
            ]
            if align
            else [("gathered_expert_dot", c["predicted_us"])]
        )
        breakdown = []
        for index, (owner, body) in enumerate(units):
            launch = _compute_kernel_launch_overhead_us(
                spec=spec,
                profile=profile,
                occ=occupancy,
                is_new_kernel=True,
                kernel_launches_count=index + 1,
                token_chunk_mult=1,
            )
            details = {
                "routed_device_body_us": body,
                "scope": d["scope"],
                "candidate": c,
                "row_work": d.get("resource_ledger"),
                "stages": (
                    ["prefix_padded_counts", "pack_route_indices"]
                    if owner == "pack_route_indices"
                    else [s.stage_id for s in dag.stages]
                    if not align
                    else [owner]
                ),
            }
            traffic = (
                4 * d["assignments"]
                if align
                else d["resource_ledger"]["compulsory_read_bytes"] + d["output_bytes"]
            )
            l2 = (
                4 * d["assignments"] * d["experts"]
                if align
                else c["cta_panel_read_bytes"] + c["packed_metadata_bytes"]
            )
            if owner == "pack_route_indices" and c["valid_output_bytes"] is not None:
                traffic += c["valid_output_bytes"]
            breakdown.append(
                StageBreakdown(
                    stage_id=owner,
                    stage_name=owner,
                    hbm_bytes=traffic,
                    l2_bytes=l2,
                    smem_bytes=0,
                    spill_bytes=0,
                    effective_hbm_bw_gbs=0,
                    l2_hit_ratio=0,
                    mem_net_us=l2 / (profile.memory.l2_hot_read_bw_gbs * 1000),
                    comp_net_us=(
                        max(
                            0,
                            body
                            - profile.native_activity_envelope(
                                point.block_threads, occupancy.grid_blocks
                            )["estimate_us"],
                        )
                        if align
                        else c["mma_us"]
                    ),
                    atomic_net_us=0,
                    comm_net_us=0,
                    spill_penalty_us=0,
                    pipe_fill_drain_us=0,
                    launch_sync_us=launch,
                    stage_total_us=body + launch,
                    arithmetic_intensity_flop_per_byte=0,
                    dominant_compute_unit="ialu_u32"
                    if align
                    else "vfma_f32"
                    if c.get("arithmetic") == "exact_wave_fma32"
                    else "mma_bf16",
                    logical_flops=0 if align else d["useful_flops"],
                    implementation_math_service=details,
                    device_kernel_launches=1,
                    grid_blocks=occupancy.grid_blocks,
                    active_compute_units=occupancy.active_cu_count,
                )
            )
        total = sum(stage.stage_total_us for stage in breakdown)
        attr = build_bottleneck_attribution(
            spec=spec,
            dag=physical,
            strategy=point,
            occ=occupancy,
            breakdowns=breakdown,
            total_us=total,
            profile=profile,
        )
        # Detailed candidates retain overlapping service demands. No additive domain shares or
        # achieved traffic ratios have been established from this calculation.
        attr.category_share_pct = {}
        attr.actionable_directives = [
            "每个候选的重叠资源预算保存在 implementation_math_service；分域占比未测。"
        ]
        candidates.append(
            (
                c,
                StrategyEvaluation(
                    point, total, c["predicted_us"], occupancy, breakdown, attr
                ),
            )
        )
    if not candidates:
        raise ConditionalRoutingRequired(forecast)
    candidates.sort(
        key=lambda pair: (
            pair[1].predicted_latency_us,
            pair[0].get("cta_panel_read_bytes", 0),
            pair[0]["name"],
        )
    )
    best = candidates[0][1]
    return ModelingReport(
        spec.op_id,
        spec.name,
        spec.config_id,
        spec.domain.value,
        spec.difficulty.value,
        profile.profile_id,
        len(d["candidates"]),
        len(candidates),
        len(d["candidates"]) - len(candidates),
        best.predicted_latency_us,
        best,
        [t for _, t in candidates[: platform.top_k_limit]],
        {dag.dag_id: best.predicted_latency_us},
        None,
        best_per_dag_points={dag.dag_id: best.strategy},
    )
