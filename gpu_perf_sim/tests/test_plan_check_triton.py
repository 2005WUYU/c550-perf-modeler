"""CPU-only checks of the same indexing code submitted to the optional JIT."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.strategy import lower_workload_to_plans
from gpu_perf_sim.validation.plan_check import triton_control as control
from gpu_perf_sim.validation.plan_check.freeze import COLD, PROFILE, matrix_spec


@dataclass
class _Pointer:
    data: np.ndarray
    offset: object = 0

    def __add__(self, index):
        return _Pointer(self.data, self.offset + index)


def _load(ptr, mask=None, other=0):
    if mask is None:
        return ptr.data[ptr.offset]
    out = np.full(mask.shape, other, dtype=ptr.data.dtype)
    out[mask] = ptr.data[ptr.offset[mask]]
    return out


@pytest.mark.parametrize("nt", [False, True])
@pytest.mark.parametrize("major,group,m,n,k", [(0, 1, 32, 48, 32), (0, 3, 65, 71, 51), (1, 3, 70, 79, 37)])
def test_kernel_task_mapping_and_masked_tails(monkeypatch, nt, major, group, m, n, k):
    from gpu_perf_sim.op_sim.plans import TaskMapping

    bm, bn, bk = 16, 16, 16
    gm, gn = (m + bm - 1) // bm, (n + bn - 1) // bn
    tm = TaskMapping(("i", "j"), (gm, gn), (bm, bn), order="swizzle_group",
                     swizzle_group_size=group, swizzle_major_axis=major)
    rng = np.random.default_rng(123)
    a = rng.integers(-5, 6, (m, k)).astype(np.float32)
    b = rng.integers(-5, 6, (k, n)).astype(np.float32)
    y = np.full(m * n, np.nan, np.float32)
    seen = []

    def store(ptr, acc, mask=None):
        if mask is None:
            mask = np.ones_like(acc, dtype=bool)
        offsets = ptr.offset[mask]
        assert np.isnan(ptr.data[offsets]).all()
        ptr.data[offsets] = acc[mask]
        seen.append((int(offsets[0] // n // bm), int(offsets[0] % n // bn)))

    lang = SimpleNamespace(
        full=np.full, float32=np.float32, arange=np.arange, minimum=min,
        cdiv=lambda a, b: (a + b - 1) // b, load=_load, store=store,
        dot=lambda lhs, rhs, acc: lhs @ rhs + acc,
    )
    monkeypatch.setattr(control, "tl", lang, raising=False)
    for pid in range(gm * gn):
        lang.program_id = (pid % gm, pid // gm, 0).__getitem__
        control.dot_control(
            _Pointer(a.ravel()), _Pointer((b.T if nt else b).ravel()), _Pointer(y),
            m, n, k, nt, bm, bn, bk, group, major, gm, gn,
            tm.task_grid_shape[major], tm.task_grid_shape[1 - major],
        )
    assert seen == [tm.cta_to_task_coords(pid)[0] for pid in range(gm * gn)]
    np.testing.assert_array_equal(y.reshape(m, n), a @ b)


def test_configuration_from_real_plan_and_isolated_failure(monkeypatch):
    args = dict(m=67, n=73, k=71, nt=True)
    hw = HardwareProfile.from_json(PROFILE.read_text())
    low = lower_workload_to_plans(analyze_workload(matrix_spec(**args)), hw, COLD, max_candidates=48)
    candidate = next(c for c in low.candidates
                     if c.plan.kernels[0].grid.task_mapping.tile_extents == (64, 64)
                     and c.plan.kernels[0].loop_phases[0].instructions[0].unit_kind == "matrix_math_op")
    plan = candidate.plan
    cfg = control._configuration(plan, **args)
    assert cfg["grid"] == list(plan.kernels[0].grid.grid_shape)
    assert cfg["num_warps"] * 64 == plan.kernels[0].grid.threads_per_cta
    assert cfg["constants"]["BK"] == candidate.strategy_params["region_0"]["tile_k"]
    assert cfg == control._configuration(replace(plan, plan_id="opaque", operator_id="opaque"), **args)
    with pytest.raises(ValueError):
        control._configuration(plan, **{**args, "nt": False})

    def offline(config, scenario):
        assert config == cfg
        if not scenario:
            raise RuntimeError("compiler rejected control")
        return {"scenario": scenario}

    monkeypatch.setattr(control, "_isolated_compile", offline)
    results = control.inspect_triton(plan, **args)
    assert results["default"]["error"] == "compiler rejected control"
    assert results["default"]["over_limit"] is None
    assert results["reduceSmemUsage"]["scenario"] == "reduceSmemUsage"


def test_wave_layout_explicit_ambiguity():
    desc = "#mma = #ttg.maca_mma<{versionMajor = 2, warpsPerCTA = [2, 4]}>"
    assert control._wave_layout(desc) == [2, 4]
    assert control._wave_layout(desc + "\n" + desc.replace("[2, 4]", "[1, 8]")) is None
    assert control._wave_layout(desc.replace("maca_mma", "blocked")) is None
