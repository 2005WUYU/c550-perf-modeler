"""CPU-only checks of the actual MACA matrix witness, independent of measured timings."""
from __future__ import annotations

from dataclasses import replace
import json
import re
import shutil
import subprocess

import pytest

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.spec import DType, NumericalContract
from gpu_perf_sim.strategy import lower_workload_to_plans
from gpu_perf_sim.validation.plan_check.freeze import COLD, PROFILE, matrix_spec
from gpu_perf_sim.validation.plan_check.matrix import emit_matrix


@pytest.fixture(scope="module", params=[(4096, 4096, 4096, True), (1071, 1023, 1021, False)])
def schedules(request):
    args = dict(zip(("m", "n", "k", "nt"), request.param))
    spec = replace(matrix_spec(**args), numerics=NumericalContract.standard(DType.BF16, DType.FP32))
    hw = HardwareProfile.from_json(PROFILE.read_text())
    generated = lower_workload_to_plans(analyze_workload(spec), hw, COLD)
    plans = {}
    for candidate in generated.candidates:
        p = candidate.strategy_params["region_0"]
        if (p["tile_m"], p["tile_n"], p["tile_k"], p["threads"]) != (256, 256, 64, 512):
            continue
        if p["split_k"] != 1 or p["residency_limit"] is not None or p["staging_depth"] != 1:
            continue
        if p["staging_scope"] in ("stage_both", "direct_register"):
            # Exercise the same serialization boundary used by the sealed forecasts.
            key = (p["staging_mode"], p["swizzle_group"])
            plans[key] = ProgramPlan.from_dict(json.loads(json.dumps(candidate.plan.to_dict())))
        elif p["staging_mode"] == "async_global_to_shared":
            key = (p["staging_mode"], p["staging_scope"])
            plans[key] = ProgramPlan.from_dict(json.loads(json.dumps(candidate.plan.to_dict())))
    return args, plans


def test_preserves_geometry_and_movement(schedules):
    args, plans = schedules
    for mode in (None, "sync_global_to_shared"):
        for group in (1, 4):
            plan = plans[mode, group]
            src, facts = emit_matrix(plan, **args)
            assert facts["tile"] == [256, 256, 64]
            assert facts["wave_grid"] == [2, 4]
            assert facts["threads"] == 512
            assert facts["shared_bytes"] == (65536 if mode else 0)
            assert facts["swizzle_group"] == group
            assert facts["staging_mode"] == mode
            assert f"constexpr int NT = {int(args['nt'])};" in src
            assert f"constexpr int STAGED = {int(bool(mode))};" in src
            assert "__builtin_mxc_mma_16x16x16bf16" in src
            assert "extern __shared__" in src
            if args["nt"]:
                assert any("8 B per-lane stores" in d for d in facts["differences"])
            else:
                assert any("scalar fragment gathers" in d for d in facts["differences"])
            # Cosmetic changes cannot select alternate code.
            copy = replace(plan, plan_id="other", operator_id="renamed")
            assert emit_matrix(copy, **args) == (src, facts)


def test_compiled_cta_decode_matches_task_mapping(schedules, tmp_path):
    """Run the emitted mapping arithmetic on the host, including a partial final group."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("host C++ compiler unavailable")
    args, plans = schedules
    program = ["#include <cstdio>", "struct Dim { int x,y,z; };", "int main() {"]
    expected = []
    for group in (1, 4):
        plan = plans[None, group]
        grid = plan.kernels[0].grid
        mapping = grid.task_mapping
        assert mapping is not None
        src, _ = emit_matrix(plan, **args)
        constants = re.findall(r"^constexpr int [A-Z]+ = \d+;$", src, re.M)
        decode = src[src.index("constexpr int Tm ="):src.index("const int wave =")]
        gx, gy, gz = grid.grid_shape
        program.extend([
            "{", *constants, f"Dim gridDim = {{{gx},{gy},{gz}}};",
            "for(int z=0;z<gridDim.z;++z) for(int y=0;y<gridDim.y;++y)"
            " for(int x=0;x<gridDim.x;++x) { Dim blockIdx = {x,y,z};",
            decode, 'printf("%d %d\\n", row, col);', "}}",
        ])
        for i in range(grid.launched_ctas):
            coords, split = mapping.cta_to_task_coords(i)
            assert split == 0
            expected.append(tuple(x * tile for x, tile in zip(coords, mapping.tile_extents)))
    prog = tmp_path / "decode"
    subprocess.run([cxx, "-std=c++17", "-x", "c++", "-", "-o", str(prog)],
                   input="\n".join([*program, "}"]), text=True, check=True)
    got = subprocess.check_output([str(prog)], text=True)
    assert [tuple(map(int, line.split())) for line in got.splitlines()] == expected


def test_unsupported_schedules_are_not_silently_rewritten(schedules):
    args, plans = schedules
    plan = plans["sync_global_to_shared", 4]
    kernel = plan.kernels[0]
    loop = kernel.loop_phases[0]
    with pytest.raises(ValueError, match="layout"):
        emit_matrix(plan, **{**args, "nt": not args["nt"]})
    for changed, message in (
        (replace(kernel, loop_phases=(replace(loop, staging_mode="async_global_to_shared"),)), "sync D1"),
        (replace(kernel, loop_phases=(replace(loop, iterations=loop.iterations + 1),)), "reduction steps"),
        (replace(kernel, live_values=replace(kernel.live_values, shared_dynamic_bytes=32768)), "footprint"),
        (replace(kernel, live_values=replace(kernel.live_values, accumulator_words=64)), "accumulator"),
    ):
        with pytest.raises(ValueError, match=message):
            emit_matrix(replace(plan, kernels=(changed,)), **args)


@pytest.mark.parametrize("left", [False, True])
def test_single_operand_async_requires_full_native_vectors(schedules, left):
    args, plans = schedules
    key = ("async_global_to_shared", "stage_lhs_only" if left else "stage_rhs_only")
    if args["k"] % 64:
        # The verifier must already exclude unaligned native transfers.
        assert key not in plans
        # Keep the independent emitter check, even when lowering no longer
        # offers the invalid schedule. Build it from the two legal witnesses.
        staged = plans["sync_global_to_shared", 4]
        kernel, = staged.kernels
        loop, = kernel.loop_phases
        side = "A" if left else "B"
        direct, = [a for a in plans[None, 4].kernels[0].loop_phases[0].memory_accesses
                   if a.direction == "read" and a.allocation_id != side]
        source, = [a for a in loop.memory_accesses if a.allocation_id == side]
        shared = tuple(a for a in loop.memory_accesses if a.allocation_id == source.buffer_id)
        altered = replace(loop, staging_mode=key[0], memory_accesses=(source, *shared, direct), edges=())
        live = replace(kernel.live_values, shared_dynamic_bytes=source.issued_bytes_per_cta)
        plan = replace(staged, kernels=(replace(kernel, live_values=live, loop_phases=(altered,)),))
        with pytest.raises(ValueError, match="native BSM requires full tiles"):
            emit_matrix(plan, **args)
        return
    plan = plans[key]
    src, facts = emit_matrix(plan, **args)
    assert facts["staging_mode"] == "async_global_to_shared"
    assert facts["staging_depth"] == 1
    assert facts["shared_bytes"] == 256 * 64 * 2
    assert "ldg_b128_bsm_async(" in src
    assert "wait_gvmcnt_and_sync_cta<0>();" in src
    assert "reinterpret_cast<Pack*>(dst)[i] =" not in src
    assert ("stage<M, K, BM, BK>(sa," in src) == left
    assert ("stage<N, K, BN, BK>(sb," in src) == (not left)
    assert f"read_slice<M, K, BK, {str(left).lower()}>" in src
    assert f"read_slice<N, K, BK, {str(not left).lower()}>" in src
    assert ("Bits *sa = nullptr;" in src) == (not left)
    assert ("Bits *sb = nullptr;" in src) == left
