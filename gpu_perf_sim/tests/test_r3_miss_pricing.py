"""HBM pricing for reads crossing and reusing sector boundaries."""
from pathlib import Path

import pytest

from gpu_perf_sim.op_sim import memory
from gpu_perf_sim.op_sim.plans import AccessRelation, GridPlan, LiveValueEstimate, MemoryAccess, TaskMapping
from gpu_perf_sim.op_sim.profile import compile_profile, load_hardware_profile_json
from gpu_perf_sim.op_sim.residency import evaluate_residency
from gpu_perf_sim.op_sim.specs import ExecutionContext


@pytest.fixture(scope="module")
def profile():
    path = Path(__file__).resolve().parents[1] / "profiles/metax/c550_hw_profile_v1_3.json"
    return compile_profile(load_hardware_profile_json(path.read_text(encoding="utf-8")))


def _read(profile, width, *, rows=997, tile=1, lanes=64, pitch=None, step=None, iterations=64):
    pitch = width if pitch is None else pitch
    step = lanes if step is None else step
    count = (rows + tile - 1) // tile
    mapping = TaskMapping(("i",), (count,), (tile,), active_domain_bounds=((0, rows),))
    grid = GridPlan((count, 1, 1), 64 * tile, (count,), count, task_mapping=mapping)
    relation = AccessRelation(
        "X", (rows, width), (pitch * 32, 32), 32,
        dim_axis_strides=((("i", 1),), (("j", 1),)),
        dim_window_extents=(tile, lanes), dim_loop_step=(0, step),
        movement_contract="direct_register",
    )
    acc = MemoryAccess(
        "read", "X", "read", 4, 4, "contiguous", lanes,
        row_pitch_bytes=pitch * 4, cta_contiguous_span_bytes=lanes * 4,
        wave_stride_bytes=lanes * 4, cta_stride_bytes=tile * lanes * 4,
        unique_bytes=rows * width * 4, allocated_bytes=rows * pitch * 4,
        issued_bytes_per_cta=tile * lanes * 4, issued_byte_scope="per_cta_per_iteration",
        allocation_ownership="input", access_relation=relation,
    )
    residency = evaluate_residency(grid, LiveValueEstimate(1, 1, 0, 0, 4, 2), profile.hw)
    est, _, _ = memory.prepare_phase_memory_service(
        (acc,), grid, residency, profile, ExecutionContext("test", cache_protocol="rotate_all"),
        iterations=iterations, include_residency_alternatives=False,
    )
    return est.resource_demands, est.alternatives[0]


@pytest.mark.parametrize("tile", [1, 4])
def test_unaligned_rows_reuse_boundary_sectors_without_discounting_hbm(profile, monkeypatch, tile):
    def reject_logical_pricing(*args, **kwargs):
        pytest.fail("repeated partial-sector fills have no known logical miss fraction")

    monkeypatch.setattr(memory, "interpolate_p31_efficiency", reject_logical_pricing)
    monkeypatch.setattr(memory, "predict_p33_locality_bandwidth", reject_logical_pricing)
    rd, alt = _read(profile, 4093, tile=tile)
    assert alt["cohort_count"] == 1
    assert alt["access_paths"]["read"] == "path_c_analytical"
    req = rd["b_request_bytes"]
    fill = rd["b_fill_bytes"]
    assert req == pytest.approx(fill + rd["b_hit_bytes"] + rd["b_merged_bytes"])
    assert rd["useful_read_bytes"] < req
    # A complete sweep of contiguous rows must fill every distinct sector.
    distinct = ((997 * 4093 * 4 + 127) // 128) * 128
    assert rd["b_distinct_total_bytes"] == distinct
    assert distinct <= fill < req
    bw, _ = memory.interpolate_stream_and_cache_bandwidth(
        max(distinct, 2 * profile.l2_capacity_bytes), alt["active_ctas_device"], "read", profile,
        byte_basis="aggregate_rw", allow_cache_gain=False,
    )
    assert rd["hbm_service_ns"] == pytest.approx(fill / bw)


def test_one_pass_aligned_rows_remain_eligible_for_p33(profile):
    rd, alt = _read(profile, 4096)
    assert rd["b_fill_bytes"] == rd["b_request_bytes"] == rd["useful_read_bytes"]
    assert alt["access_paths"]["read"] == "path_a_p33"


def test_sector_pricing_requires_both_amplification_and_reuse(profile):
    # Read each half of every sector separately. One cold fill covers both.
    rd, alt = _read(profile, 32, rows=320, lanes=16, iterations=2)
    assert rd["b_fill_bytes"] == rd["b_hit_bytes"] == rd["useful_read_bytes"] == 320 * 128
    assert alt["access_paths"]["read"] == "path_c_analytical"

    # Only read the first half of each sector. No sector occurs twice.
    rd, alt = _read(profile, 16, rows=320, pitch=32, lanes=16, iterations=1)
    assert rd["b_fill_bytes"] == rd["b_request_bytes"] == 2 * rd["useful_read_bytes"]
    assert alt["access_paths"]["read"] == "path_b_p30_p31"

    # Read each whole sector twice. Reuse occurs without amplification.
    rd, alt = _read(profile, 32, rows=320, lanes=32, step=0, iterations=2)
    assert 2 * rd["b_fill_bytes"] == rd["b_request_bytes"] == rd["useful_read_bytes"]
    assert alt["access_paths"]["read"] == "path_b_p30_p31"
