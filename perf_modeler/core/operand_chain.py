"""Interpolate measured short indexed operand streams and orthogonal reductions on C550."""
from bisect import bisect_left
from itertools import product


def bracket(points, target):
    index = bisect_left(points, target)
    if index == 0:
        return [(0, 1.0)]
    if index == len(points):
        return [(index - 1, 1.0)]
    if points[index] == target:
        return [(index, 1.0)]
    share = (target - points[index - 1]) / (points[index] - points[index - 1])
    return [(index - 1, 1.0 - share), (index, share)]


def extrapolate_bracket(points, target):
    """Bracket target inside points, or linearly extrapolate beyond the upper endpoint."""
    if target <= points[-1] or len(points) < 2:
        return bracket(points, target)
    share = (target - points[-2]) / (points[-1] - points[-2])
    return [(len(points) - 2, 1.0 - share), (len(points) - 1, share)]


def _interp_nd(table_vals, neighbors):
    """Multilinear interpolation over an N-D nested list given per-axis (index, weight) pairs."""
    total = 0.0
    for coord_weights in product(*neighbors):
        node = table_vals
        weight = 1.0
        for idx, share in coord_weights:
            node = node[idx]
            weight *= share
        total += weight * node
    return max(0.0, total)


def short_operand_service(table, grid, waves, first_reads, second_reads):
    """Price a CTA's finite operand train, including direct page lookup plus V-reuse."""
    axes = (table["grid"], table["waves"], table["first_reads"], table["second_reads"])
    point = (grid, waves, first_reads, second_reads)
    neighbors = [
        bracket(axes[0], grid),
        bracket(axes[1], waves),
        extrapolate_bracket(axes[2], first_reads),
        extrapolate_bracket(axes[3], second_reads),
    ]
    service = _interp_nd(table["incremental_us"], neighbors)
    if "linked_incremental_us" in table:
        first_neighbors = [neighbors[0], neighbors[1], neighbors[2], extrapolate_bracket(axes[3], 0.0)]
        linked_first = _interp_nd(table["linked_incremental_us"], first_neighbors)
        cached_first = _interp_nd(table["incremental_us"], first_neighbors)
        second_delta = max(0.0, service - cached_first)
        paged_train_us = linked_first + second_delta
    else:
        paged_train_us = service
    return {
        "incremental_us": service,
        "paged_train_us": paged_train_us,
        "grid_ctas": grid,
        "waves_per_cta": waves,
        "first_vector_reads_per_wave": first_reads,
        "second_vector_reads_per_wave": second_reads,
        "inside_calibration_box": all(axis[0] <= x <= axis[-1] for axis, x in zip(axes, point)),
        "scope": (
            "One CTA train of dependent BF16 vector streams, 16 bytes/lane, hot resident data. "
            "Timing subtracts the same grid's zero-work wave output. Exterior grid/wave coordinates "
            "use the observed boundary; read axes extrapolate linearly from the upper measured slope."
        ),
    }


def orthogonal_fold_service(table, grid, lanes, waves, items_per_panel, channels):
    """Price per-panel warp/CTA softmax reduction, barriers, and exponentiation."""
    axes = (table["grid"], table["lanes"], table["waves"], table["items"], table["channels"])
    g_nbrs = bracket(axes[0], grid)
    l_nbrs = bracket(axes[1], lanes)
    w_nbrs = bracket(axes[2], waves)
    c_nbrs = extrapolate_bracket(axes[4], channels)
    c1_nbrs = extrapolate_bracket(axes[4], 1)

    panel_exchange_us = 0.0
    panel_exp_us = 0.0
    inside = (
        axes[0][0] <= grid <= axes[0][-1]
        and axes[1][0] <= lanes <= axes[1][-1]
        and axes[2][0] <= waves <= axes[2][-1]
        and axes[4][0] <= channels <= axes[4][-1]
    )
    for items in items_per_panel:
        it_nbrs = extrapolate_bracket(axes[3], items)
        inside = inside and (axes[3][0] <= items <= axes[3][-1])
        ex_c = _interp_nd(table["exchange_us"], [g_nbrs, l_nbrs, w_nbrs, it_nbrs, c_nbrs])
        no_c = _interp_nd(table["local_us"], [g_nbrs, l_nbrs, w_nbrs, it_nbrs, c_nbrs])
        no_1 = _interp_nd(table["local_us"], [g_nbrs, l_nbrs, w_nbrs, it_nbrs, c1_nbrs])
        panel_exchange_us += max(0.0, ex_c - no_c)
        panel_exp_us += max(0.0, no_1)

    return {
        "panel_exchange_us": panel_exchange_us,
        "panel_exp_us": panel_exp_us,
        "panel_exchange_and_exp_us": panel_exchange_us + panel_exp_us,
        "panels": len(items_per_panel),
        "lanes_per_token": lanes,
        "waves_per_cta": waves,
        "channels": channels,
        "items_per_panel": list(items_per_panel),
        "inside_calibration_box": inside,
    }
