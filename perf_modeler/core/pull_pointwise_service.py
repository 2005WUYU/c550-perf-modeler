"""Occupancy, candidate generation, and first-principles cost service for pull-mode pointwise/gather kernels."""

from collections import Counter
from dataclasses import replace
import math
from typing import Optional

from ..schemas.types import MovementEngine
from .matrix_issue import _load_rate

DAG_ID = "output_fused_pointwise"


def pull_pointwise_candidates(spec, dag, original, wave_size: int) -> list:
    """Enumerate flat/horizontal-combo (block_threads, linear_vector_elements) candidates."""
    meta = spec.tags.get("pull_pointwise")
    if dag.dag_id != DAG_ID or not meta:
        return []
    groups = meta["groups"]
    max_eb = max((g["out_elem_bytes"] for g in groups), default=2)
    total_numel = max(1, int(meta["total_numel"]))

    # Include standard vector width / thread count combinations without exceeding max alignment.
    seen = {}
    for point in original:
        if point.movement_engine != MovementEngine.LSU_SCALAR_VEC or point.split_k != 1:
            continue
        vec = max(1, min(8, point.vector_width_bytes // max(1, max_eb)))
        tile = (("Points", min(total_numel, point.block_threads * vec)),)
        cand = replace(
            point,
            tile_sizes=tile,
            linear_vector_elements=0,
            row_vector_elements=0,
            axis_vector_elements=0,
        )
        seen[cand] = None
        # For BF16/FP16 also allow 2-element unroll under block=512 (XBLOCK=1024)
        if max_eb <= 2 and vec >= 4:
            vec2 = 2
            cand2 = replace(
                point,
                tile_sizes=(("Points", min(total_numel, point.block_threads * vec2)),),
                vector_width_bytes=max(4, vec2 * max_eb),
                linear_vector_elements=0,
                row_vector_elements=0,
                axis_vector_elements=0,
            )
            seen[cand2] = None
    return list(seen)


def pull_pointwise_grid_blocks(spec, strategy) -> Optional[int]:
    """Compute exact 1D or horizontal-combo CTA count."""
    meta = spec.tags.get("pull_pointwise")
    if not meta:
        return None
    groups = meta["groups"]
    max_eb = max((g["out_elem_bytes"] for g in groups), default=2)
    vec = max(1, min(8, strategy.vector_width_bytes // max(1, max_eb)))
    step = max(1, strategy.block_threads * vec)
    return max(1, sum(math.ceil(g["numel"] / step) for g in groups))


def pull_pointwise_live_registers(spec, strategy) -> Optional[int]:
    """Estimate live 32-bit registers per lane from topological SSA word peak."""
    meta = spec.tags.get("pull_pointwise")
    if not meta:
        return None
    groups = meta["groups"]
    max_eb = max((g["out_elem_bytes"] for g in groups), default=2)
    vec = max(1, min(8, strategy.vector_width_bytes // max(1, max_eb)))
    ssa_words = max((g["ssa_peak_live_words"] for g in groups), default=4)
    combo_regs = 2 if meta.get("is_combo") else 0
    uses_exact_trig = any(
        "sfu_trig" in g["op_counts_per_elem"] for g in groups
    ) and not strategy.use_fast_approx_trig
    r_sfu = 6 if uses_exact_trig else 0
    return int(4 + combo_regs + ssa_words * vec + r_sfu)


def _empty_grid_floor_lookup(profile, block: int, grid: int) -> float:
    from bisect import bisect_left

    table = (profile.supplement or {}).get("empty_grid_service", {})
    points = table.get("by_block_threads", {}).get(str(block), ())
    if not points:
        return 0.0
    i = bisect_left(points, [grid])
    if i < len(points) and points[i][0] == grid:
        return float(points[i][1])
    if i == len(points):
        return float(points[-1][1])
    if i == 0:
        return float(points[0][1])
    (lo, left), (hi, right) = points[i - 1 : i + 1]
    return float(left + (right - left) * (grid - lo) / (hi - lo))


def pull_pointwise_service(spec, dag, strategy, occ, profile) -> Optional[dict]:
    """First-principles performance model for pull-mode pointwise and indirect gather kernels."""
    meta = spec.tags.get("pull_pointwise")
    if dag.dag_id != DAG_ID or not meta:
        return None

    q = profile.quota
    mem = profile.memory
    units = profile.compute.units
    groups = meta["groups"]
    max_eb = max((g["out_elem_bytes"] for g in groups), default=2)
    min_eb = min((g["min_elem_bytes"] for g in groups), default=max_eb)
    vec = max(1, min(8, strategy.vector_width_bytes // max(1, max_eb)))
    step = max(1, strategy.block_threads * vec)
    grid = max(1, sum(math.ceil(g["numel"] / step) for g in groups))
    total_numel = max(1, int(meta["total_numel"]))

    read_b = float(meta["unique_hbm_read_bytes"])
    write_b = float(meta["unique_hbm_write_bytes"])
    total_hbm_b = read_b + write_b

    cu_fraction = occ.active_cu_count / float(max(1, q.cu_count))
    co_blks = min(grid, occ.active_cu_count * occ.blocks_per_cu_residency)
    waves_per_cta = max(1, strategy.block_threads // q.wave_size)
    active_waves_chip = co_blks * waves_per_cta

    coalesced_frac = sum(g["coalesced_frac"] * g["numel"] for g in groups) / float(total_numel)
    eff_vec_b = vec * min_eb
    vec_weight = min(1.0, max(0.0, (float(eff_vec_b) - 4.0) / 12.0)) * coalesced_frac
    # Blend scalar vs vec4 peak bandwidth linearly in inverse bandwidth.
    inv_peak = (
        vec_weight / max(1.0, mem.hbm_peak_bw_1r1w_vec4_gbs)
        + (1.0 - vec_weight) / max(1.0, mem.hbm_peak_bw_1r1w_scalar_gbs)
    )
    peak_bw = 1.0 / max(1e-9, inv_peak)
    vec_inflight_mult = min(1.0, (max(1.0, float(eff_vec_b)) / 16.0) ** 0.35)
    pipe_inflight_mult = max(
        1.25 + 2.75 * (cu_fraction ** 2),
        2.0 if int(meta.get("max_gather_hops", 0)) >= 1 else 1.25,
    )
    per_wave_inflight = mem.inflight_bytes_per_wave_base * vec_inflight_mult * pipe_inflight_mult
    v_inflight = min(total_hbm_b * 0.75 + 1024.0, active_waves_chip * per_wave_inflight)
    conc_factor = v_inflight / (v_inflight + mem.littles_law_half_sat_bytes)
    bw_eff = max(1.0, peak_bw * conc_factor)
    imbalance_mult = 1.0 + 0.25 * (occ.cu_imbalance_factor - 1.0)
    t_mem = (total_hbm_b / (bw_eff * 1e9)) * 1e6 * imbalance_mult

    # Resident LDG wave load issue service across pulled operand slices
    rates = (profile.compute.matrix_load_issue or {}).get("requests_per_us", {}).get("ldg", {})
    loads_by_width = Counter()
    for g in groups:
        g_ctas = math.ceil(g["numel"] / step)
        g_waves = g_ctas * waves_per_cta
        # Outputs sharing a gathered table slice (e.g. split(rows)) issue once per slice
        out_mult = g["output_count"]
        for ld in g["root_loads"]:
            if not ld["coalesced"] or ld["is_bcast"]:
                w_b = ld["elem_bytes"]
            else:
                w_b = min(16, ld["elem_bytes"] * vec)
            # Snap to supported LUT width keys
            for cand_w in (1, 2, 4, 8, 16):
                if w_b <= cand_w and str(cand_w) in rates:
                    w_b = cand_w
                    break
            else:
                w_b = 16
            req_mult = out_mult if ld["is_table"] else 1
            loads_by_width[w_b] += g_waves * req_mult

    waves_per_cu = max(1.0, min(occ.active_waves_per_cu, sum(loads_by_width.values()) / max(1, occ.active_cu_count)))
    t_issue = 0.0
    for w_b, count in loads_by_width.items():
        rate_pts = rates.get(str(w_b))
        if rate_pts and count > 0:
            rate, _ = _load_rate(rate_pts, waves_per_cu)
            t_issue += count / (rate * cu_fraction)

    # Compute throughput service
    t_comp = 0.0
    for g in groups:
        for u_name, ops_per_elem in g["op_counts_per_elem"].items():
            u_spec = units.get(u_name)
            if u_spec and u_spec.peak_rate_tops_burst > 0 and ops_per_elem > 0:
                t_comp += (ops_per_elem * g["numel"]) / (u_spec.peak_rate_tops_burst * cu_fraction * 1e6)

    # Cold dependent-load chain + store commit round-trip (avoid double-counting Little's Law cold latency as t_mem dominates)
    hops = int(meta.get("max_gather_hops", 0))
    max_svc = max(t_mem, t_issue, t_comp)
    if hops >= 1:
        commit_frac = min(1.0, max(0, grid - 1) / 4.0)
        t_dep = ((1 + hops + commit_frac) * mem.hbm_zero_load_latency_ns + mem.l2_hit_latency_ns) * 1e-3
        work_us = max(
            t_mem + t_dep * (t_dep / max(1e-9, t_dep + t_mem)),
            max(t_issue, t_comp) + t_dep,
        )
    else:
        t_dep = (mem.hbm_zero_load_latency_ns + mem.l2_hit_latency_ns) * 1e-3
        work_us = max_svc + t_dep

    env_obs = profile.native_activity_envelope(strategy.block_threads, grid)
    env_us = float(env_obs["estimate_us"])
    floor_us = _empty_grid_floor_lookup(profile, strategy.block_threads, grid)

    body_us = max(floor_us + t_dep if floor_us > 0 else 0.0, env_us + work_us)

    return {
        "mapping": "pull_combo" if meta["is_combo"] else "pull_flat",
        "grid_blocks": grid,
        "block_threads": strategy.block_threads,
        "vector_elements": vec,
        "groups": len(groups),
        "total_numel": total_numel,
        "read_bytes": read_b,
        "write_bytes": write_b,
        "effective_bw_gbs": round(bw_eff, 2),
        "memory_service_us": round(t_mem, 3),
        "load_issue_service_us": round(t_issue, 3),
        "compute_service_us": round(t_comp, 3),
        "dependent_cold_us": round(t_dep, 3),
        "empty_grid_floor_us": round(floor_us, 3),
        "empty_activity_observation": env_obs,
        "wave_load_requests": sum(loads_by_width.values()),
        "wave_loads_by_lane_bytes": dict(loads_by_width),
        "body_us": round(body_us, 3),
    }
