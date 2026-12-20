"""Recheck the original twelve schedules after the traffic repair. Offline compilation only."""
from datetime import datetime, timezone
from itertools import groupby
import json
from pathlib import Path
import tempfile

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.residency import estimate_live_register_realization
from gpu_perf_sim.strategy import lower_workload_to_plans
from gpu_perf_sim.validation.plan_check.backend import compile_kernel
from gpu_perf_sim.validation.plan_check.freeze import COLD, PROFILE, digest, encode, matrix_spec, write_new
from gpu_perf_sim.validation.plan_check.matrix import emit_matrix

ARCHIVE = Path(__file__).resolve().parent / "register_experiment"


def forecast(out):
    raw = (ARCHIVE / "design.json").read_bytes()
    design = json.loads(raw)
    profile = PROFILE.read_bytes()
    if digest(profile) != design["profile_sha256"]:
        raise ValueError("profile changed")
    hw = HardwareProfile.from_json(profile.decode())
    rows = []
    for args, group in groupby(design["targets"], key=lambda t: t["args"]):
        lowered = lower_workload_to_plans(analyze_workload(matrix_spec(**args)), hw, COLD)
        for target in group:
            (candidate,) = (c for c in lowered.candidates if c.legality.is_legal and c.plan.num_kernels == 1
                            and all(c.strategy_params["region_0"].get(k) == v for k, v in target["key"].items())
                            and any(g.unit_kind == "matrix_math_op"
                                    for g in c.plan.kernels[0].loop_phases[0].instructions))
            plan = candidate.plan
            kernel = plan.kernels[0]
            mt, st, bounds = estimate_live_register_realization(kernel.live_values, hw)
            source, info = emit_matrix(plan, **args)
            encoded = encode(plan.to_dict())
            write_new(out / (target["id"] + ".json"), encoded)
            write_new(out / (target["id"] + ".cu"), source.encode())
            rows.append(dict(target, mt=mt, st=st, bounds=bounds, emission=info,
                             grid=kernel.grid.grid_shape, plan_sha256=digest(encoded),
                             source_sha256=digest(source.encode()), legality=candidate.legality.certificate_digest))
        print("predicted", args, flush=True)
        del lowered
    if len(rows) != 12:
        raise ValueError("incomplete design")
    payload = encode(dict(design_sha256=digest(raw), profile_sha256=digest(profile), rows=rows,
                          script_sha256=digest(Path(__file__).read_bytes()), utc=datetime.now(timezone.utc).isoformat()))
    write_new(out / "forecast.json", payload)
    write_new(out / "forecast.sha256", (digest(payload) + "\n").encode())
    print("sealed", digest(payload), flush=True)
    return digest(payload)


def recheck(out, seal):
    payload = (out / "forecast.json").read_bytes()
    if digest(payload) != seal:
        raise ValueError("forecast changed")
    prior = {r["id"]: r for r in json.loads((ARCHIVE / "comparison.json").read_bytes())["rows"]
             if r["status"] == "compiled"}
    rows = []
    for r in json.loads(payload)["rows"]:
        name, dims = r["id"], r["args"]
        source = (out / (name + ".cu")).read_bytes()
        if digest(source) != r["source_sha256"] or digest((out / (name + ".json")).read_bytes()) != r["plan_sha256"]:
            raise ValueError("sealed input changed")
        binary = compile_kernel(source.decode(), out / "binary" / name, grid=tuple(r["grid"]),
                                threads=r["key"]["threads"], shared_bytes=r["emission"]["shared_bytes"],
                                output_bytes=2*dims["m"]*dims["n"])
        row = {k: binary[k] for k in ("device_sha256", "mt_regs", "st_regs", "static_shared_bytes",
                                      "dynamic_shared_bytes", "private_bytes", "runnable")}
        row.update(id=name, estimated_mt=r["mt"], inside=r["bounds"][0] <= row["mt_regs"] <= r["bounds"][1],
                   spill_ops=binary["isa"]["instruction_counts"]["spill_ops"])
        if name in prior:
            old = prior[name]
            row.update(same_source=digest(source) == old["source_sha256"], same_mt=row["mt_regs"] == old["compiled_mt"],
                       same_device_image=row["device_sha256"] == old["device_sha256"])
        rows.append(row)
        print(name, r["mt"], row["mt_regs"], row.get("same_source"), row.get("same_mt"), flush=True)
    if digest((out / "forecast.json").read_bytes()) != seal or len(prior) != 8:
        raise ValueError("forecast or pairing changed")
    write_new(out / "resources.json", encode(dict(forecast_sha256=seal, rows=rows,
                                                 utc=datetime.now(timezone.utc).isoformat())))


if __name__ == "__main__":
    directory = Path(tempfile.mkdtemp(prefix="recheck_narrow.", dir="/tmp"))
    print(directory, flush=True)
    recheck(directory, forecast(directory))
