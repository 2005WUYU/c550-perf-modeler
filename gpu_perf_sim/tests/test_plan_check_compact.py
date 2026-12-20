"""CPU differentials for the isolated validation forecast."""
from dataclasses import replace

import pytest

from gpu_perf_sim.op_sim import memory, predict
from gpu_perf_sim.op_sim.plans import AccessRelation, GridPlan, LiveValueEstimate, MemoryAccess, TaskMapping
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.op_sim.residency import evaluate_residency
from gpu_perf_sim.search import optimizer
from gpu_perf_sim.validation.plan_check import compact, freeze


@pytest.fixture(scope="module")
def profile():
    return compile_profile(HardwareProfile.from_json(freeze.PROFILE.read_text()))


def _phase(profile, step, outer, group):
    mapping = TaskMapping(("u", "v"), (4, 3), (32, 64),
                          order="swizzle_group" if group > 1 else "lexicographic",
                          swizzle_group_size=group)
    grid = GridPlan((12, 1, 1), 256, (4, 3), 12, task_mapping=mapping)
    residency = evaluate_residency(grid, LiveValueEstimate(16, 8, 0, 0, 8, 4), profile.hw)

    def read(name, axis, rows, width, transpose):
        shape = (256, rows) if transpose else (rows, 256)
        axes = ("t", axis) if transpose else (axis, "t")
        ar = AccessRelation(
            allocation_id=name, tensor_shape=shape, tensor_strides_bits=(shape[1]*16, 16),
            element_bits=16, dim_axis_strides=tuple(((a, 1),) for a in axes),
            dim_window_extents=(step, width) if transpose else (width, step),
            dim_loop_step=(step, 0) if transpose else (0, step), movement_contract="direct_register",
        )
        return MemoryAccess(
            f"read_{name}", name, "read", 2, 16, "contiguous", 64,
            row_pitch_bytes=shape[1]*2, cta_contiguous_span_bytes=ar.dim_window_extents[1]*2,
            unique_bytes=rows*256*2, allocated_bytes=rows*256*2,
            issued_bytes_per_cta=width*step*2, issued_byte_scope="per_cta_per_iteration",
            allocation_ownership="input", access_relation=ar,
        )

    accesses = (read("left", "u", 128, 32, False), read("right", "v", 192, 64, outer))
    state = memory.build_initial_l2_cache_state(freeze.COLD, profile, accesses=accesses)
    args = (state, accesses, grid, residency, profile, freeze.COLD)
    options = dict(iterations=256//step, recomputation_multiplier=1, cohort_cap=5,
                   alignment_offset_bytes=None, staging_mode=None, staging_depth=1)
    return args, options


def _compare(args, options, *, compact_expected):
    # Observe successful compressed replay only in this private function.
    successful = []

    def instrument(fn, **dependencies):
        bound = compact._bind(fn, **dependencies)

        def record(*args, **kwargs):
            result = bound(*args, **kwargs)
            successful.append(True)
            return result

        return record

    local = compact._bind(compact._compact_ledger, _bind=instrument)
    reference = memory._execute_r3_cohort_spatial_plan(*args, **options)
    assert local(*args, **options) == reference
    assert bool(successful) == compact_expected


@pytest.mark.parametrize("step", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("outer", [False, True])
@pytest.mark.parametrize("group", [1, 3])
def test_relabeling_preserves_all_ledgers_and_state(profile, step, outer, group):
    args, options = _phase(profile, step, outer, group)
    _compare(args, options, compact_expected=True)


def test_ineligible_phase_uses_original(profile):
    args, options = _phase(profile, 32, True, 3)
    state, accesses, grid, residency, hw, ctx = args
    _compare(args, dict(options, iterations=7), compact_expected=False)
    _compare(args, dict(options, recomputation_multiplier=2), compact_expected=False)
    warm = replace(ctx, cache_protocol="stage2_carried", input_l2_warm_bytes={"left": 128})
    warm_state = memory.build_initial_l2_cache_state(warm, hw, accesses=accesses)
    _compare((warm_state, accesses, grid, residency, hw, warm), options, compact_expected=False)
    alias = replace(accesses[0], access_id="second")
    _compare((state, (accesses[0], alias), grid, residency, hw, ctx), options, compact_expected=False)
    shifted = replace(accesses[1], access_relation=replace(accesses[1].access_relation, origin_bits=16))
    _compare((state, (accesses[0], shifted), grid, residency, hw, ctx), options, compact_expected=False)
    split = replace(grid, task_mapping=replace(grid.task_mapping, split_factor=2, split_axis="t"))
    _compare((state, accesses, split, residency, hw, ctx), options, compact_expected=False)


def test_worker_isolation_and_byte_exact_forecast(tmp_path):
    def public_functions():
        return (freeze.save_forecast, freeze.freeze_case, optimizer.simulate_workload,
                optimizer.search_candidates, predict.evaluate_numeric, predict._evaluate_single_kernel_fast,
                memory.prepare_phase_memory_service, memory._execute_r3_cohort_spatial_plan,
                memory.compute_cohort_sector_union)

    original = public_functions()
    assert compact._private_save() is not freeze.save_forecast
    assert public_functions() == original
    digest = compact.save_forecast("reduce", tmp_path / "isolated", budget=1)
    assert digest == freeze.save_forecast("reduce", tmp_path / "original", budget=1)
    assert (tmp_path / "isolated/reduce.json").read_bytes() == (tmp_path / "original/reduce.json").read_bytes()
    assert public_functions() == original
