"""Compare repeated-read interval accounting with small, explicit sector sets."""
from itertools import product

import pytest

from gpu_perf_sim.op_sim.memory import compute_cohort_sector_union
from gpu_perf_sim.op_sim.plans import AccessRelation, GridPlan, MemoryAccess, TaskMapping


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("offsets,axis,stride", [
    ((0, 0), "j", 4),
    ((0, 0, 0), "j", -4),
    ((0, 5, 0), "j", 4),
    ((0, 0), "i", 4),  # diagonal, not a Cartesian product
])
def test_request_multiplicity_and_physical_union(staged, offsets, axis, stride):
    # Both tile axes have tails. The unaligned origin splits some elements
    # between sectors, including on a reversed view.
    origin = 3 + (64 if stride < 0 else 0)
    sites = tuple({"tap_index": k, "dims": (
        {"kind": "affine", "terms": (("i", 1),)},
        {"kind": "affine", "terms": ((axis, 1),), "offset": offset,
         "signed_stride_bits": stride * 8},
    )} for k, offset in enumerate(offsets))
    relation = AccessRelation(
        "x", (5, 17), (76 * 8, 32), 32, origin_bits=origin * 8, index_sites=sites,
        movement_contract="staged_shared" if staged else "direct_register",
        wave_lane_mapping={"wave_replication": 1 if staged else 2},
    )
    access = MemoryAccess("a", "x", "staged_global_to_shared" if staged else "read",
                          4, 4, "contiguous", 32, access_relation=relation)
    tasks = TaskMapping(("i", "j"), (2, 3), (3, 8), active_domain_bounds=((0, 5), (0, 17)))
    grid = GridPlan((6, 1, 1), 64, (2, 3), 6, task_mapping=tasks)
    got = compute_cohort_sector_union(access, grid, 0, 6, 0, 16)

    requested = 0
    distinct = set()
    for row, col in product(range(0, 5, 3), range(0, 17, 8)):
        tile = set()
        for offset in offsets:
            sectors = set()
            for i, j in product(range(row, min(row + 3, 5)), range(col, min(col + 8, 17))):
                index = (i if axis == "i" else j) + offset
                if index < 17:
                    start = origin + i * 76 + index * stride
                    sectors.update(byte // 16 for byte in range(start, start + 4))
            if not staged:
                requested += 2 * len(sectors)
            tile.update(sectors)
        if staged:
            requested += len(tile)
        distinct.update(tile)

    assert got.union_proof == "exact" and got.sector_footprint_exact
    assert got.requested_sectors == requested and got.B_request == 16 * requested
    assert got.distinct_sectors == len(distinct) and got.B_distinct == 16 * len(distinct)
    assert {s for lo, hi in got.sector_intervals for s in range(lo, hi)} == distinct


@pytest.mark.parametrize("size", [131072, 131073])
def test_original_point_budget_includes_every_repeated_site(size):
    # Both sizes fit for one tap. Two taps reach or cross the 262144-point limit.
    site = {"dims": ({"kind": "affine", "terms": (("i", 1),)},)}
    relation = AccessRelation("x", (size,), (32,), 32, index_sites=(site, site))
    access = MemoryAccess("a", "x", "read", 4, 4, "contiguous", 32, access_relation=relation)
    tasks = TaskMapping(("i",), (1,), (size,))
    grid = GridPlan((1, 1, 1), 32, (1,), 1, task_mapping=tasks)
    got = compute_cohort_sector_union(access, grid, 0, 1, 0, 128)
    if size == 131072:
        assert got.union_proof == "exact" and got.sector_footprint_exact
        assert got.B_request == 2 * got.B_distinct == 8 * size
    else:
        assert got.union_proof == "bounded" and not got.sector_footprint_exact
