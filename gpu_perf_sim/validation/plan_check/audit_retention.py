"""Reproduce three legal-plan counterexamples and the first-step request-count comparison."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.memory import compute_cohort_sector_union
from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.strategy import verify_plan_legality
from gpu_perf_sim.validation.plan_check.freeze import COLD, PROFILE, digest, encode
from gpu_perf_sim.validation.plan_check.retention_forecast import _accesses, build_spec, forecast


def audit(folder: Path, *, fresh: bool = False) -> dict:
    check = json.loads((folder / "recheck.json").read_bytes())
    original = json.loads((folder / "forecast.json").read_bytes())
    report = json.loads((folder / "report.json").read_bytes())
    if report["forecast_sha256"] != digest(encode(original)):
        raise ValueError("measurement lost link to forecast")
    raw = PROFILE.read_bytes()
    if digest(raw) != check["profile_hash"] or check["math"] != repr(build_spec()):
        raise ValueError("profile or formula changed")
    hw = HardwareProfile.from_json(raw.decode())
    sector = compile_profile(hw).read_sector_bytes
    workload = analyze_workload(build_spec())
    by_hash = {digest(encode(v)) for v in original["records"].values()}
    if len(by_hash) != 3 or by_hash != {digest(encode(row["evaluated"])) for row in check["records"]}:
        raise ValueError("full evaluations changed on independent recheck")
    previous = {row["mode"]: row for row in check["records"]}
    if fresh:
        check = forecast()
        if {row["mode"] for row in check["records"]} != set(previous):
            raise ValueError("missing control")
    findings = {}
    for row in check["records"]:
        mode = row["mode"]
        plan = ProgramPlan.from_dict(row["evaluated"]["plan"])
        if digest(encode(plan.to_dict())) != row["plan_hash"] or _accesses(plan, mode) != row["access"]:
            raise ValueError("plan did not round trip")
        k = plan.kernels[0]
        if mode == "retained_register":
            mutated = replace(k, live_values=replace(k.live_values, fragment_words=2))
            change = f"{k.live_values.fragment_words} to 2 fragment words"
        else:
            sweep, = k.epilogue_phases
            writes = tuple(a for a in sweep.memory_accesses if a.direction == "write")
            mutated = replace(k, epilogue_phases=(replace(sweep, memory_accesses=writes),))
            change = "remove post-reduction read"
        bad = replace(plan, kernels=(mutated,))
        try:
            _accesses(bad, mode)
        except ValueError as exc:
            rejection = str(exc)
        else:
            raise AssertionError("independent fixture checker accepted missing work")
        reads = []
        for ph in k.all_phases:
            for acc in ph.memory_accesses:
                if acc.direction == "read":
                    observed = compute_cohort_sector_union(acc, k.grid, 0, 1, 0, sector)
                    reads.append(dict(phase=ph.phase_id, issued=acc.issued_bytes_per_cta,
                                      request=observed.B_request, distinct=observed.B_distinct,
                                      sites=len(acc.access_relation.index_sites)))
        findings[mode] = dict(change=change, fixture_rejection=rejection,
                              original_accepted=verify_plan_legality(workload, plan, hw, COLD).is_legal,
                              mutation_accepted=verify_plan_legality(workload, bad, hw, COLD).is_legal,
                              first_cta_first_iteration=reads)
        if fresh:
            old = previous[mode]
            if encode(old["strategy"]) != encode(row["strategy"]):
                raise ValueError("unmatched schedule")
            findings[mode].update(
                old_chained_us=old["timing"]["T_stream_chained_us"],
                new_chained_us=row["timing"]["T_stream_chained_us"],
                plan_hash=row["plan_hash"],
                live=k.live_values.to_dict(),
                legal_candidates_returned=check["legal_candidates_returned"],
                stripped_mutation_accepted=verify_plan_legality(
                    workload, replace(bad, realization_obligations=()), hw, COLD
                ).is_legal,
            )
    return findings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="lower the same math again before mutation")
    args = parser.parse_args()
    print(encode(audit(Path(__file__).parent / "retention", fresh=args.fresh)).decode(), end="")
