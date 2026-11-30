"""Cooperative BF16 panels and sequential FP32 FMA, one output per lane."""

from itertools import product
from math import ceil

from .operand_chain import bracket
from .roundoff import FMA_DAG
from ..schemas.types import ReductionPolicy


def is_shared_dot(dag):
    # The framework reference can reuse a DAG id while expanding the source
    # into a different sequence of independently materialized stages.
    return (dag.dag_id == FMA_DAG and len(dag.stages) == 1
            and len(dag.stages[0].reduction_axes or ()) == 1)


def geometry(dag, point):
    stage = dag.stages[0]
    write = next(access for access in stage.accesses if access.access_mode == "write")
    m, n = write.indexed_axes
    (k,) = stage.reduction_axes
    tiles = point.tile_dict()
    return tuple(tiles[axis] for axis in (m, n, k)), tuple(dag.axis_map()[axis].extent for axis in (m,n,k))


def panel_service(profile, dag, point):
    if not is_shared_dot(dag):
        return None
    table = (profile.supplement or {}).get("shared_dot_panels")
    if not table:
        return None
    (rows, cols, depth), (m, n, k) = geometry(dag, point)
    paired = point.reduction_policy == ReductionPolicy.LANE_PAIRED_FMA
    layouts = table.get("paired_layouts", ()) if paired else table["layouts"]
    layout = next((s for s in layouts if s["tile"] == [rows,cols,depth]), None)
    if layout is None:
        return None
    row_tiles, col_tiles, panels = ceil(m/rows), ceil(n/cols), ceil(k/depth)
    grid = row_tiles * col_tiles
    grids, counts = table["grid_ctas"], table["panel_counts"]
    compact = sum(
        wg * wp * layout["device_us"][gi][pi]
        for (gi,wg), (pi,wp) in product(bracket(grids,grid), bracket(counts,panels))
    )
    # Above the measured box, tile traffic and arithmetic continue to scale with work.
    compact *= max(1.0, grid/grids[-1]) * max(1.0, panels/counts[-1])
    compulsory = 2 * (m*k + n*k)
    panel_load = 2 * k * (m*col_tiles + n*row_tiles)
    mem=profile.memory
    resources = {
        "packed_load_transpose_barriers_and_fma": compact,
        "cold_input_read": compulsory / (1000 * mem.hbm_peak_bw_read_only_vec4_gbs),
        "all_cta_input_read": panel_load / (1000 * mem.l2_hot_read_bw_gbs),
        "final_store": 2*m*n / (1000 * mem.hbm_peak_bw_write_only_gbs),
    }
    return {
        "body_us": max(resources.values()), "resource_us": resources, "grid_ctas": grid,
        "panels_per_cta": panels, "tile": [rows,cols,depth], "fp32_carries_per_lane": 2 if paired else 1,
        "inside_probe_grid": grid <= grids[-1] and panels <= counts[-1],
        "cta_barriers": 2 * grid * panels, "lane_fma_count": rows*cols*depth*grid*panels,
        "matrix_panel_bytes": panel_load, "compulsory_input_bytes": compulsory,
        "scope": "Packed BF16 planes with transposed shared writes, two CTA barriers and FP32 FMA. "
                 "Input pitches and boundary predicates from the matrix layout are left as residual.",
    }
