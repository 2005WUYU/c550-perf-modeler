"""Read-only address oracle for the BF16 matrix validation witness.

Inspect the first complete output CTA, iteration zero, and only the two global
input reads. Direct waves load their projected rectangles. Cooperative loads
assign consecutive eight-element packs to consecutive threads as in matrix.py.
Counting each sector once per wave is an optimistic request floor before any
inter-wave merging. Actual instruction splitting, cache hits and HBM fills
cannot be inferred from this comparison.
"""
from __future__ import annotations

from gpu_perf_sim.op_sim.memory import compute_cohort_sector_union
from gpu_perf_sim.op_sim.plans import AccessRelation, MemoryAccess, ProgramPlan
from gpu_perf_sim.strategy.lowering import _factor_wave_grid_2d


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _view(a: MemoryAccess) -> tuple[AccessRelation, tuple[str, ...], tuple[int, ...]]:
    r = a.access_relation
    _require(r is not None and not a.is_indirect and a.issued_byte_scope == "per_cta_per_iteration",
             "requires a per-iteration access relation")
    assert r is not None
    _require(len(r.tensor_shape) == len(r.dim_axis_strides) == len(r.dim_loop_step) == 2
             and r.access_class == "affine" and not any(r.dim_axis_divisors) and not r.segment_lengths
             and r.element_bits == 16 and a.element_bytes == 2
             and r.tensor_strides_bits[1] == 16 and r.tensor_strides_bits[0] >= r.tensor_shape[1] * 16
             and all(len(d) == 1 and d[0][1] == 1 for d in r.dim_axis_strides),
             "requires affine, nonoverlapping row-major 16-bit views")
    offsets = (0, 0)
    if r.index_sites:
        dims = r.index_sites[0].get("dims", ())
        _require(len(r.index_sites) == 1 and len(dims) == 2
                 and all(d["kind"] == "affine" and tuple(map(tuple, d["terms"])) == terms
                         for d, terms in zip(dims, r.dim_axis_strides)), "unsupported index taps")
        offsets = tuple(int(d.get("offset", 0)) for d in dims)
    return r, tuple(d[0][0] for d in r.dim_axis_strides), offsets


def _count(r: AccessRelation, start: tuple[int, ...], shape: tuple[int, ...],
           outer: int, partitions: list[int], staged: bool, sector_bytes: int) -> dict:
    """Enumerate contiguous row ranges in physical bit coordinates, independently of the simulator."""
    _require(all(0 <= x and x + n <= size for x, n, size in zip(start, shape, r.tensor_shape)),
             "requires a complete, in-bounds first iteration")
    base = r.origin_bits + sum(x * s for x, s in zip(start, r.tensor_strides_bits))
    _require(base >= 0, "negative storage address")
    height, width = shape
    waves = len(partitions)
    sectors = [set() for _ in range(waves)]
    issued = [0] * waves
    bits = 8 * sector_bytes

    def read(wave: int, y: int, x: int, n: int) -> None:
        address = base + y * r.tensor_strides_bits[0] + x * 16
        sectors[wave].update(range(address // bits, (address + n * 16 - 1) // bits + 1))
        issued[wave] += n * 2

    window = list(shape)
    if staged:
        for pack in range(height * width // 8):
            y, x = divmod(pack * 8, width)
            read((pack // 64) % waves, y, x, 8)
    else:
        window[outer] //= max(partitions) + 1
        for wave, p in enumerate(partitions):
            y0, x0 = (p * window[0], 0) if outer == 0 else (0, p * window[1])
            for y in range(y0, y0 + window[0]):
                read(wave, y, x0, window[1])
    replication = (r.wave_lane_mapping or {}).get("wave_replication_factor")
    per_wave = [len(ids) * sector_bytes for ids in sectors]
    return {
        "first_bit": base, "wave_window": None if staged else window,
        "relation_window": list(r.dim_window_extents), "relation_replication": replication,
        "geometry_matches": tuple(window) == r.dim_window_extents and replication == (1 if staged else waves),
        "issued_by_wave": issued, "wave_issued_bytes": sum(issued),
        "request_floor_by_wave": per_wave, "wave_request_lower_bound": sum(per_wave),
        "distinct_bytes": len(set().union(*sectors)) * sector_bytes,
    }


def _audit(plan: ProgramPlan, sector_bytes: int) -> dict:
    _require(len(plan.kernels) == 1, "requires a single kernel")
    kernel = plan.kernels[0]
    grid = kernel.grid
    tm = grid.task_mapping
    _require(tm is not None and tm.split_factor == 1 and len(tm.task_axes) == 2
             and not tm.segment_lengths and not tm.segment_binding_ref
             and tm.order in ("lexicographic", "swizzle_group") and grid.active_predicate_fraction == 1
             and len(kernel.loop_phases) == 1, "requires one unsplit dense 2D loop")
    assert tm is not None
    loop = kernel.loop_phases[0]
    _require(loop.iterations > 0 and len(loop.instructions) == 1
             and loop.instructions[0].op_class == "16x16x16_bf16"
             and loop.staging_depth == 1, "requires native BF16 single-stage movement")
    reads = [a for a in loop.memory_accesses if a.direction in ("read", "staged_global_to_shared")]
    staged_count = sum(a.direction == "staged_global_to_shared" for a in reads)
    _require(len(reads) == 2 and reads[0].allocation_id != reads[1].allocation_id
             and loop.staging_mode == (None, "async_global_to_shared", "sync_global_to_shared")[staged_count],
             "requires two distinct operands, direct, one-sided async or two-sided sync")
    views = [(a, *_view(a)) for a in reads]
    _require(views[0][1].storage_base != views[1][1].storage_base, "aliased operand storage")
    ma, na = tm.task_axes
    views.sort(key=lambda v: v[2][0] != ma)
    _, lhs, axes, _ = views[0]
    _, rhs, other, _ = views[1]
    ka = axes[1]
    nt = other == (na, ka)
    bk = lhs.dim_loop_step[1]
    _require(axes[0] == ma and ka not in tm.task_axes and (nt or other == (ka, na))
             and bk > 0 and bk % 16 == 0 and lhs.dim_loop_step == (0, bk)
             and rhs.dim_loop_step == ((0, bk) if nt else (bk, 0)), "unsupported operand axes")
    bm, bn = tm.tile_extents
    waves = grid.threads_per_cta // 64
    _require(0 < waves <= 16 and grid.threads_per_cta == waves * 64, "requires complete 64-lane waves")
    # Use the actual witness's grid choice, never infer wave counts from the
    # possibly inconsistent issued bytes, replication metadata, or sector totals.
    wm, wn = _factor_wave_grid_2d(waves, bm, bn, 16, 16)
    _require(bm % (wm * 16) == bn % (wn * 16) == 0, "requires whole matrix atoms per wave")
    bounds = tm.active_domain_bounds or ((0, lhs.tensor_shape[0]), (0, rhs.tensor_shape[0 if nt else 1]))
    _require(grid.productive_ctas > 0 and all(hi - lo >= size for (lo, hi), size in zip(bounds, tm.tile_extents)),
             "no complete CTA")
    # These two unsplit traversal orders both start at task (0, 0).
    _require(tm.cta_to_task_coords(0) == ((0, 0), 0), "unsupported first CTA")
    origin = {ma: bounds[0][0], na: bounds[1][0], ka: 0}
    extent = {ma: bm, na: bn, ka: bk}
    accesses = {}
    for i, (a, r, axes, offsets) in enumerate(views):
        staged = a.direction == "staged_global_to_shared"
        _require(r.movement_contract == ("staged_shared" if staged else "direct_register"),
                 "inconsistent movement contract")
        parts = [w % wm if i == 0 else w // wm for w in range(waves)]
        start = tuple(origin[axis] + shift for axis, shift in zip(axes, offsets))
        shape = tuple(extent[axis] for axis in axes)
        row = _count(r, start, shape, axes.index(tm.task_axes[i]), parts, staged, sector_bytes)
        model = compute_cohort_sector_union(a, grid, 0, 1, 0, sector_bytes)
        row.update(
            access_id=a.access_id, staged=staged, issued_bytes_per_cta=a.issued_bytes_per_cta,
            issued_matches=a.issued_bytes_per_cta == row["wave_issued_bytes"],
            model_B_request=model.B_request, model_B_distinct=model.B_distinct,
            model_union_proof=model.union_proof,
            request_shortfall_bytes=max(0, row["wave_request_lower_bound"] - model.B_request),
            distinct_delta_bytes=model.B_distinct - row["distinct_bytes"],
        )
        accesses[a.allocation_id] = row
    return {
        "supported": True, "cta": 0, "iteration": 0, "sector_bytes": sector_bytes,
        "wave_grid": [wm, wn], "tile": [bm, bn, bk], "staging_mode": loop.staging_mode, "nt": nt,
        "scope": "Full CTA, global inputs only. Sector-aligned storage bases plus view and index offsets. "
                 "One request per sector per wave is a pre-merge lower bound, not a device measurement.",
        "accesses": accesses,
    }


def audit_requests(plan: ProgramPlan, sector_bytes: int = 128) -> dict:
    """Compare plan issue and model sectors with the witness's wave-level address sets."""
    if type(sector_bytes) is not int or sector_bytes <= 0:
        raise ValueError("sector_bytes must be a positive integer")
    try:
        return _audit(plan, sector_bytes)
    except (ValueError, KeyError, TypeError) as exc:
        return {"supported": False, "reason": str(exc)}
