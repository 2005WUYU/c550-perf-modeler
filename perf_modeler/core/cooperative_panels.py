"""Construct cooperative MMA panel candidates using the actual fragment shape and shared allocation."""
from dataclasses import replace
from math import ceil, isqrt

from ..schemas.types import MovementEngine, StageKind, WaitPolicy, WaveRoleMode
from .compute_model import resolve_compute_unit_name
from .stage_graph import resolve_stage_axes


def cooperative_panel_candidates(dag, points, units, shared_limit):
    """Pair an existing two-slot schedule with deeper rings and balanced output tiles.

    At equal output area, equal row and column widths minimize the number of equally-sized operand
    elements that must be staged. Recalculate the K depth that can fit in each complete ring.
    Existing asymmetric candidates remain available for shapes, strides and work distributions
    that make them preferable. More than one contraction in the same launch needs its own ring layout.
    """
    matrix = [stage for stage in dag.stages if stage.kind == StageKind.MMA_LOOP]
    if len(matrix) != 1:
        return []
    stage, = matrix
    parallel, reductions = resolve_stage_axes(dag, stage)
    if len(parallel) < 2 or len(reductions) != 1:
        return []
    m, n = parallel[-2:]
    k, = reductions
    depths = tuple(s for s in dag.pipeline_stages_candidates if s >= 2)
    extra = {replace(p, panel_group_size=1): None for p in points
             if p.pipeline_stages == 2 and p.movement_engine == MovementEngine.BSM_DIRECT
             and p.wave_role_mode == WaveRoleMode.SAME_WAVE and p.wait_policy == WaitPolicy.DEFERRED
             and p.panel_group_size is None}
    if not any(s > 2 for s in depths):
        return list(extra)
    for point in points:
        if (point.pipeline_stages != 2 or point.wait_policy != WaitPolicy.DEFERRED
                or point.movement_engine == MovementEngine.LSU_SCALAR_VEC):
            continue
        unit = units.get(resolve_compute_unit_name("mma_auto", point))
        if not unit or not unit.mma_tile_mnk:
            continue
        hm, hn, hk = unit.mma_tile_mnk
        tiles = point.tile_dict()
        tm, tn, tk = (tiles[a.name] for a in (m, n, k))
        side = isqrt(tm * tn)
        balanced = (min(m.extent, max(hm, side // hm * hm)), min(n.extent, max(hn, side // hn * hn)))
        for rows, cols in dict.fromkeys(((tm, tn), balanced)):
            padded = ceil(rows/hm)*hm + ceil(cols/hn)*hn
            for slots in depths:
                max_k = int(shared_limit / (slots * padded * point.mul_dtype.bytes_exact))
                k_tile = min(tk, max_k // hk * hk)
                if k_tile < hk:
                    # A complete native fragment must fit in each shared bank.
                    continue
                proposed = {**tiles, m.name:rows, n.name:cols, k.name:k_tile}
                # Two disjoint banks give the consumer its current group while the producer
                # writes the next group. The single-panel rolling ring is also realizable.
                if slots == 2 and (rows, cols, k_tile) == (tm, tn, tk):
                    # The submitted two-slot point and its rolling form already exist.
                    continue
                groups = tuple(dict.fromkeys((1, slots // 2)))
                for group in groups:
                    extra[replace(point, tile_sizes=tuple(proposed.items()), pipeline_stages=slots,
                                  panel_group_size=group)] = None
    known = set(points)
    return [point for point in extra if point not in known]
