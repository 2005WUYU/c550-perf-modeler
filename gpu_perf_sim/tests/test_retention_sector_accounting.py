"""Check the phase accounting of a full aligned row against independent byte arithmetic."""
from dataclasses import replace

from gpu_perf_sim.op_sim.memory import compute_cohort_sector_union
from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.op_sim.residency import estimate_live_register_realization
from gpu_perf_sim.strategy import canonical_plan_signature
from gpu_perf_sim.validation.plan_check.freeze import PROFILE
from gpu_perf_sim.validation.plan_check.retention_forecast import THREADS, WIDTH, forecast


def test_one_request_per_sector_per_traversal_and_one_live_allocation():
    hw = HardwareProfile.from_json(PROFILE.read_text())
    sector = compile_profile(hw).read_sector_bytes
    assert sector == 128
    expected = {"retained_register": 1, "retained_shared": 1, "two_pass_recompute": 2}
    for record in forecast()["records"]:
        plan = ProgramPlan.from_dict(record["evaluated"]["plan"])
        kernel, = plan.kernels
        live = kernel.live_values
        # The cross-phase annotation is a subset of the already priced words.
        without_tag = replace(live, retained_fragment_words=0)
        assert live.total_vector_words == without_tag.total_vector_words
        assert estimate_live_register_realization(live, hw) == estimate_live_register_realization(without_tag, hw)
        if record["mode"] == "retained_register":
            assert live.retained_fragment_words == WIDTH // THREADS
            assert live.fragment_words >= live.retained_fragment_words + 1
            changed = replace(plan, kernels=(replace(kernel, live_values=without_tag),))
            assert canonical_plan_signature(plan) != canonical_plan_signature(changed)
        reads = [(ph, a) for ph in kernel.all_phases for a in ph.memory_accesses if a.direction == "read"]
        assert len(reads) == expected.pop(record["mode"])
        for phase, access in reads:
            assert len(access.access_relation.index_sites) == 1
            for step in (0, phase.iterations - 1):
                u = compute_cohort_sector_union(access, kernel.grid, 0, 1, step, sector)
                assert u.B_request == u.B_distinct == access.issued_bytes_per_cta == THREADS * 4
    assert not expected
