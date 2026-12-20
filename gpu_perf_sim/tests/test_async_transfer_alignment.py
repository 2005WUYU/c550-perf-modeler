"""Per-operand transfer contracts with real and synthetic capability profiles."""
from dataclasses import replace
from pathlib import Path

import pytest

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.plans import AccessRelation, LoopPhase, MemoryAccess
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.strategy import lower_workload_to_plans
from gpu_perf_sim.strategy.legality import _check_phase_staging_supported
from gpu_perf_sim.validation.plan_check.freeze import COLD, matrix_spec


@pytest.fixture(scope="module")
def hw():
    path = Path(__file__).resolve().parents[1] / "profiles/metax/c550_hw_profile_v1_3.json"
    return HardwareProfile.from_json(path.read_text())


def _copy(name):
    relation = AccessRelation(
        name, (64, 1024), (16384, 16), 16,
        dim_window_extents=(64, 64), dim_loop_step=(0, 64), movement_contract="staged_shared",
    )
    return MemoryAccess(
        "read_" + name, name, "staged_global_to_shared", 2, 16, "strided", 64,
        row_pitch_bytes=2048, cta_contiguous_span_bytes=128, issued_bytes_per_cta=8192,
        access_relation=relation,
    )


def _phase(*accesses):
    return LoopPhase("transfer", 16, (), accesses, staging_mode="async_global_to_shared", staging_depth=2)


def test_cached_capability_never_reuses_an_operands_alignment_decision(hw):
    a, b = _copy("a"), _copy("b")
    valid = _phase(a, b)
    assert _check_phase_staging_supported(valid, hw) is None
    for bad in (
        replace(b, row_pitch_bytes=2042, vector_bytes_per_lane=2),
        replace(b, vector_bytes_per_lane=2),
        replace(b, row_pitch_bytes=2042),
        replace(b, cta_contiguous_span_bytes=126),
        replace(b, access_relation=replace(b.access_relation, origin_bits=16)),
        replace(b, access_relation=replace(b.access_relation, tensor_strides_bits=(16336, 16))),
        replace(b, access_relation=replace(b.access_relation, dim_loop_step=(0, 63))),
    ):
        error = _check_phase_staging_supported(_phase(a, bad), hw)
        assert "read_b" in error and "16 B alignment" in error
        assert _check_phase_staging_supported(valid, hw) is None
        # Only operand a uses the asynchronous route in this plan.
        direct = replace(bad, direction="read", access_relation=replace(
            bad.access_relation, movement_contract="direct_register",
        ))
        assert _check_phase_staging_supported(_phase(a, direct), hw) is None
    scalar = replace(a, row_pitch_bytes=2042, vector_bytes_per_lane=2)
    sync = replace(_phase(scalar), staging_mode="sync_global_to_shared", staging_depth=1)
    assert _check_phase_staging_supported(sync, hw) is None


@pytest.mark.parametrize("alignment,accepted", [(8, True), (16, False), (None, True)])
def test_only_an_explicit_requirement_of_the_matched_mode_is_binding(hw, alignment, accepted):
    field = hw.core["staged_transfer_modes"]
    reference = next(mode for mode in field.value["modes"].values() if mode["bypasses_vector_registers"])
    custom = dict(reference, async_capable=True)
    if alignment is None:
        custom.pop("alignment_bytes")
    else:
        custom["alignment_bytes"] = alignment
    modes = {"other": dict(reference, destination="register", alignment_bytes=2), "opaque": custom}
    evidence = replace(field, value={"modes": modes})
    profile = replace(hw, core={**hw.core, "staged_transfer_modes": evidence})
    phase = _phase(replace(_copy("input"), vector_bytes_per_lane=8))
    assert (_check_phase_staging_supported(phase, profile) is None) == accepted


def test_lowering_keeps_aligned_async_and_reports_unaligned_rejections(hw):
    def sample(width):
        workload = analyze_workload(matrix_spec(128, 128, width, nt=True))
        lowered = lower_workload_to_plans(workload, hw, COLD, max_candidates=64)
        modes = {(p.staging_mode, p.staging_depth) for c in lowered.candidates
                 for p in c.plan.kernels[0].loop_phases}
        return modes, lowered.rejected_reasons_sample

    aligned, _ = sample(128)
    assert ("async_global_to_shared", 2) in aligned
    odd, rejected = sample(127)
    assert odd and all(mode != "async_global_to_shared" for mode, _ in odd)
    assert any("16 B alignment" in v and "pitch=254 B" in v for v in rejected)
