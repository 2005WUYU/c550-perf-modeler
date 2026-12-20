"""Compare sector requests with an independent, element-wise per-wave address oracle."""
from dataclasses import replace
import itertools
import json
import math
from pathlib import Path

import pytest

from gpu_perf_sim.op_sim import memory
from gpu_perf_sim.op_sim.plans import AccessRelation, GridPlan, LiveValueEstimate, MemoryAccess, TaskMapping
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.op_sim.residency import evaluate_residency
from gpu_perf_sim.op_sim.specs import ExecutionContext
from gpu_perf_sim.validation.plan_check import compact


def _read(axes="xt", *, pitch=64, origin=0, partitions=(2, 3), width=32, offsets=(0,), bits=16):
    domain = {"x": 20, "y": 39, "t": 13}
    windows = {"x": 8 // partitions[0], "y": 12 // partitions[1], "t": 8}
    shape = tuple(domain[a] for a in axes)
    win = tuple(windows[a] for a in axes)
    strides = (bits * pitch, bits)
    terms = tuple(((a, 1),) for a in axes)
    sites = tuple({"dims": tuple({"kind": "affine", "terms": t, "offset": off if i == 1 else 0}
                                 for i, t in enumerate(terms))} for off in offsets)
    meta = {"wave_axis_partitions": partitions, "wave_width": width,
            "wave_replication_factor": math.prod(partitions)}
    ar = AccessRelation("view", shape, strides, bits, origin_bits=origin, storage_base="storage",
                        dim_axis_strides=terms, dim_window_extents=win, wave_lane_mapping=meta,
                        dim_loop_step=tuple(8 if a == "t" else 0 for a in axes), index_sites=sites)
    return MemoryAccess("read_view", "view", "read", 2, 2, "contiguous", width, access_relation=ar,
                        issued_bytes_per_cta=math.prod(win) * 2 * math.prod(partitions),
                        unique_bytes=math.prod(shape) * 2, allocation_ownership="input")


def _grid(group=1, width=32, partitions=(2, 3)):
    mapping = TaskMapping(("x", "y"), (3, 4), (8, 12), active_domain_bounds=((1, 20), (2, 39)),
                          order="swizzle_group" if group > 1 else "lexicographic", swizzle_group_size=group)
    return GridPlan((12, 1, 1), width * math.prod(partitions), (3, 4), 12, task_mapping=mapping)


def _enumerate(axes, group, start, count, step, pitch, origin, offsets, bits, sb):
    # Enumerate traversal, waves, taps and bit addresses without using simulator maps.
    tasks = [(x, y) for first in range(0, 3, group) for y in range(4)
             for x in range(first, min(3, first + group))]
    distinct = set()
    requested = 0
    for tx, ty in tasks[start:start+count]:
        for wx, wy in itertools.product(range(2), range(3)):
            first = {"x": 1 + 8 * tx + 4 * wx, "y": 2 + 12 * ty + 4 * wy, "t": 8 * step}
            lo = [first[a] for a in axes]
            hi = [min({"x": 20, "y": 39, "t": 13}[a], first[a] + (8 if a == "t" else 4))
                  for a in axes]
            for offset in offsets:
                sectors = set()
                for i in range(lo[0], hi[0]):
                    for j in range(lo[1], hi[1]):
                        if j + offset >= {"x": 20, "y": 39, "t": 13}[axes[1]]:
                            continue
                        b = origin + (i * pitch + j + offset) * bits
                        sectors.update(range(b // (sb * 8), (b + bits - 1) // (sb * 8) + 1))
                requested += len(sectors)
                distinct.update(sectors)
    return requested * sb, distinct


@pytest.mark.parametrize("axes", ["xt", "yt", "ty", "xy"])
@pytest.mark.parametrize("group", [1, 2])
def test_address_oracle_covers_tail_offsets_shared_sectors_and_swizzle(axes, group):
    for pitch, origin, bits, sb in [(64, 0, 16, 128), (49, 40, 16, 32), (53, 127, 4, 16)]:
        a = _read(axes, pitch=pitch, origin=origin, bits=bits)
        for start, count, step in itertools.product(range(0, 12, 4), [1, 4], [0, 1]):
            want_req, want_sets = _enumerate(axes, group, start, count, step, pitch, origin, (0,), bits, sb)
            u = memory.compute_cohort_sector_union(a, _grid(group), start, count, step, sb)
            assert u.union_proof == "exact" and u.sector_footprint_exact
            assert u.B_request == want_req and u.B_distinct == len(want_sets) * sb
            assert {s for lo, hi in u.sector_intervals for s in range(lo, hi)} == want_sets
            assert u.physical_key == ("storage", 0, "l2:0")


def test_repeated_taps_remain_separate_while_physical_sectors_merge():
    offsets = (0, 1, 0)
    a = _read("xy", pitch=41, origin=16, offsets=offsets)
    u = memory.compute_cohort_sector_union(a, _grid(2), 1, 11, 0, 32)
    req, sectors = _enumerate("xy", 2, 1, 11, 0, 41, 16, offsets, 16, 32)
    assert u.B_request == req > u.B_distinct == len(sectors) * 32
    assert u.union_proof == "exact"


def test_whole_cta_and_total_wave_count_both_give_wrong_request():
    tm = TaskMapping(("r", "c"), (16, 16), (256, 256), order="swizzle_group", swizzle_group_size=4)
    grid = GridPlan((256, 1, 1), 512, (16, 16), 256, task_mapping=tm)
    ar = AccessRelation("Q", (4096, 4096), (65536, 16), 16,
                        dim_axis_strides=((("r", 1),), (("s", 1),)),
                        dim_loop_step=(0, 64), dim_window_extents=(128, 64),
                        wave_lane_mapping={"wave_axis_partitions": (2, 4),
                                           "wave_replication_factor": 8, "wave_width": 64})
    a = MemoryAccess("sample", "Q", "read", 2, 16, "contiguous", 64, issued_bytes_per_cta=131072,
                     access_relation=ar)
    result = memory.compute_cohort_sector_union(a, grid, 0, 1, 0, 128)
    assert result.B_request == 131072 and result.B_distinct == 32768
    assert result.B_request != 8 * result.B_distinct
    loaded = MemoryAccess.from_dict(json.loads(json.dumps(a.to_dict())))
    assert loaded == a and hash(loaded) == hash(a)
    legacy = replace(a, access_relation=replace(ar, wave_lane_mapping={"wave_replication_factor": 8}))
    old = memory.compute_cohort_sector_union(legacy, grid, 0, 1, 0, 128)
    assert old.B_request == old.B_distinct == result.B_distinct
    assert old.union_proof == "bounded" and old.sector_footprint_exact
    assert len({a, loaded, legacy}) == 2


@pytest.mark.parametrize("change", [
    {"wave_axis_partitions": (6,)}, {"wave_axis_partitions": (3, 2)}, {"wave_axis_partitions": (1, 6)},
    {"wave_axis_partitions": (2, 0)}, {"wave_axis_partitions": (True, 6)},
    {"wave_replication_factor": 5}, {"wave_width": 64}, {"wave_replication": 6},
])
def test_inconsistent_wave_evidence_does_not_claim_exact(change):
    a = _read()
    ar = a.access_relation
    wrong = replace(a, access_relation=replace(ar, wave_lane_mapping={**ar.wave_lane_mapping, **change}))
    assert memory.compute_cohort_sector_union(wrong, _grid(), 0, 1, 0, 128).union_proof == "bounded"


@pytest.fixture(scope="module")
def profile():
    p = Path(__file__).resolve().parents[1] / "profiles/metax/c550_hw_profile_v1_3.json"
    return compile_profile(HardwareProfile.from_json(p.read_text()))


def test_alias_views_keep_two_requests_but_one_physical_footprint(profile):
    grid = _grid(width=64)
    a = _read(width=64)
    b = replace(a, access_id="other", allocation_id="alias",
                access_relation=replace(a.access_relation, allocation_id="alias"))
    ctx = ExecutionContext("test", cache_protocol="rotate_all")
    res = evaluate_residency(grid, LiveValueEstimate(16, 8, 0, 0, 8, 4), profile.hw)
    def phase(reads):
        est, _, _ = memory.prepare_phase_memory_service(reads, grid, res, profile, ctx, iterations=2)
        return est.resource_demands
    one, pair = phase((a,)), phase((a, b))
    assert pair["b_request_bytes"] == 2 * one["b_request_bytes"]
    for name in ("b_distinct_total_bytes", "b_distinct_cohort_bytes"):
        assert pair[name] == one[name] > 0
    assert pair["b_request_bytes"] == pytest.approx(sum(pair[k] for k in (
        "b_hit_bytes", "b_fill_bytes", "b_merged_bytes")))


@pytest.mark.parametrize("axes", ["xt", "ty"])
def test_compact_permutation_preserves_projected_requests(axes):
    grid = _grid(2)
    a = _read(axes, pitch=128)
    # A complete, aligned four-iteration domain, including sub-sector steps.
    ar = a.access_relation
    shape = tuple(32 if axis == "t" else n for axis, n in zip(axes, ar.tensor_shape))
    a = replace(a, access_relation=replace(ar, tensor_shape=shape))
    projection = compact._projection(a, grid, 4, 128)
    first = memory.compute_cohort_sector_union(a, grid, 3, 7, 0, 128)
    shifted = projection.translate(first, 128)
    for i in range(4):
        u = memory.compute_cohort_sector_union(a, grid, 3, 7, i, 128)
        assert (u.B_request, u.B_distinct) == (shifted(i).B_request, shifted(i).B_distinct)
