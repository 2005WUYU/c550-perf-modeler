"""Re-lower the original math and compare the same strategy parameters, without new tuning.

This diagnostic applies the current solver to archived controls. It performs
no ranking, GPU access or calibration, and never replaces a rejected control.
"""
import argparse
import json
from pathlib import Path

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.predict import evaluate_program_plan
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.op_sim.residency import estimate_live_register_realization
from gpu_perf_sim.strategy import lower_workload_to_plans
from gpu_perf_sim.validation.plan_check.experiment import read_forecast, _emit
from gpu_perf_sim.validation.plan_check.freeze import CASES, COLD, PROFILE, digest, encode, workload, write_new
from gpu_perf_sim.validation.plan_check.traffic import audit_requests

ROOT = Path(__file__).parent / "round1"


def reassess(case):
    sha = json.loads((ROOT / "forecasts.json").read_bytes())[case]
    frozen = read_forecast(ROOT / "forecasts" / (case + ".json"), sha)
    profile = compile_profile(HardwareProfile.from_json(PROFILE.read_text()))
    lower = lower_workload_to_plans(analyze_workload(workload(case)), profile.hw, COLD)
    rows = []
    for idx, old in enumerate(frozen["records"]):
        matches = [c for c in lower.candidates if encode(dict(c.strategy_params)) == encode(old["strategy"])]
        row = dict(slot=idx, role=old["role"], previous_hash=old["plan_hash"],
                   strategy=old["strategy"], matches=len(matches),
                   previous_regs=old["estimated_vector_registers"],
                   previous_chained_us=old["evaluated"]["composition"]["timing"]["T_stream_chained_us"])
        rows.append(row)
        if len(matches) != 1 or not matches[0].legality.is_legal:
            row["status"] = "unavailable"
            continue
        candidate = matches[0]
        plan = candidate.plan
        live = plan.kernels[0].live_values
        registers, _, interval = estimate_live_register_realization(live, profile.hw)
        evaluated = evaluate_program_plan(plan, lower.operator_spec, profile, COLD)
        row.update(status="evaluated", plan_hash=digest(encode(plan.to_dict())),
                   certificate=candidate.legality.certificate_digest, regs=registers, reg_range=interval,
                   live_values=live.to_dict(), timing=evaluated.composition.to_dict()["timing"],
                   evaluation_hash=digest(encode(evaluated.to_dict())))
        try:
            source, _ = _emit(plan, frozen["args"])
            row["source_sha256"] = digest(source.encode())
        except ValueError as exc:
            row["unsupported"] = str(exc)
        if "nt" in frozen["args"]:
            row["traffic"] = audit_requests(plan, sector_bytes=profile.read_sector_bytes)
    # Only after pricing every plan, join observations from the measured executables.
    folder = ROOT / "live" / case
    archive = json.loads((folder / "evidence.json").read_bytes())
    raw = (folder / "report.json").read_bytes()
    if archive["forecast_sha256"] != sha or digest(raw) != archive["report_sha256"]:
        raise ValueError("changed primary report")
    for row, measurement in zip(rows, json.loads(raw)["rows"]):
        if row["previous_hash"] != measurement["plan_hash"]:
            raise ValueError("changed control")
        row.update(same_source=row.get("source_sha256") == measurement["binary"]["source_sha256"],
                   measured_regs=measurement["preflight"]["runtime_regs"],
                   previous_status=measurement["status"])
    return dict(case=case, original_forecast_sha256=sha,
                scope="fixed_strategy_diagnostic", candidates_returned=len(lower.candidates), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = reassess(args.case)
    args.directory.mkdir(exist_ok=True, parents=True)
    write_new(args.directory / (args.case + ".json"), encode(result))
    print(args.case, result["candidates_returned"], [
        (r["status"], r["previous_regs"], r.get("regs"), r["measured_regs"], r["same_source"],
         round(r.get("timing", {}).get("T_stream_chained_us", 0), 4)) for r in result["rows"]
    ])
