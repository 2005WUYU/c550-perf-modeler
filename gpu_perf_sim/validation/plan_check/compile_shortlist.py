"""Offline only. Check the searched plan and controls without launching a device executable."""
import argparse
from pathlib import Path

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.strategy import verify_plan_legality
from gpu_perf_sim.validation.plan_check.experiment import _build, read_forecast
from gpu_perf_sim.validation.plan_check.freeze import COLD, PROFILE, encode, workload, write_new


def compile_shortlist(path, sha, output):
    data = read_forecast(path, sha)
    case, dims = data["case"], data["args"]
    hw = HardwareProfile.from_json(PROFILE.read_text())
    analyzed = analyze_workload(workload(case))
    for rec in data["records"]:
        plan = ProgramPlan.from_dict(rec["evaluated"]["plan"])
        cert = verify_plan_legality(analyzed, plan, hw, COLD)
        if not cert.is_legal or cert.certificate_digest != rec["legality_certificate"]:
            raise ValueError((case, rec["role"], cert.violations, "certificate mismatch"))
    size = 4 * dims["rows"] if "rows" in dims else 2 * dims["m"] * dims["n"]
    work = output / case
    work.mkdir(parents=True, exist_ok=False)
    rows = _build(data, work, size)
    write_new(work / "compiled.json", encode(dict(case=case, forecast_sha256=sha, rows=rows)))
    for row in rows:
        print(case, row["slot"], row["status"], row.get("estimated_vector_registers"),
              row.get("binary", {}).get("mt_regs"), row.get("error", ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecast", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    compile_shortlist(args.forecast, args.sha256, args.out)
