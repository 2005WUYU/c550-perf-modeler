"""Read-only offline verification of this C550 diagnostic round, emitting CSV to stdout."""
import csv
from copy import deepcopy
import json
from pathlib import Path
import sys

from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.validation.plan_check.evidence import check_report
from gpu_perf_sim.validation.plan_check.experiment import read_forecast
from gpu_perf_sim.validation.plan_check.freeze import CASES, digest, encode
from gpu_perf_sim.validation.plan_check.replay import replay
from gpu_perf_sim.validation.plan_check.traffic import audit_requests


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(p):
    return json.loads(p.read_bytes())


def check_legacy_traffic(plan, frozen):
    """Recheck the original counts. Legacy total wave counts cannot prove requests."""
    expected = deepcopy(frozen)
    for access in plan.kernels[0].loop_phases[0].memory_accesses:
        ar = access.access_relation
        if ar is None or access.direction != "read":
            continue
        mapping = ar.wave_lane_mapping or {}
        if mapping.get("wave_replication_factor", 1) > 1 and "wave_axis_partitions" not in mapping:
            previous = expected["accesses"][access.allocation_id]
            require(previous["model_union_proof"] == "exact", "unexpected archive proof")
            previous["model_union_proof"] = "bounded"
    require(encode(audit_requests(plan)) == encode(expected), "traffic changed")


def inspect(directory, case, forecast_sha):
    folder = directory / "live" / case
    path = directory / "forecasts" / (case + ".json")
    pred = read_forecast(path, forecast_sha)
    verified = read(folder / "evidence.json")
    require(verified["forecast_sha256"] == forecast_sha and verified["case"] == case, "evidence mismatch")
    originals = read(folder / "report.json")
    outcomes = replay(path, forecast_sha, folder)
    hashes = {(x["report"], x["slot"]): x for x in outcomes}
    if "nt" in pred["args"]:
        tri = read(directory / "triton" / case / "triton.json")
        require(tri["forecast_sha256"] == forecast_sha and [x["plan_hash"] for x in tri["records"]] ==
                [x["plan_hash"] for x in pred["records"]], "mcTriton plan mismatch")
        cap = read(folder / "capture.json")
        require(digest((folder / "capture.json").read_bytes()) == verified["capture_sha256"]
                and cap["forecast_sha256"] == forecast_sha, "trace mismatch")
        for label, name in (("signed", "report"), ("absolute", "absolute")):
            trace = cap["observed"][label]
            require(trace["output_sha256"] == hashes[name, "0"]["output_sha256"]
                    and trace["bf16_mismatches"] == hashes[name, "0"]["bit_mismatches"],
                    "capture is not paired to the same output")
    for name in ("report", "absolute"):
        file = folder / (name + ".json")
        if name == "absolute" and "nt" not in pred["args"]:
            continue
        report = read(file)
        require(digest(file.read_bytes()) == verified[name + "_sha256"], "report hash mismatch")
        require(check_report(report, pred, forecast_sha, absolute=name == "absolute") ==
                set(verified["devices"]), "device mismatch")
        if name == "absolute":
            require(report["signed_report_sha256"] == verified["report_sha256"], "missing original")
        for i, row in enumerate(report["rows"]):
            pre = row["preflight"]
            binary = row["binary"]
            require(binary == originals["rows"][i]["binary"], "diagnostic changed executable")
            item = verified["rows"][i]
            require(item["slot"] == row["slot"], "evidence slot mismatch")
            rec = pred["records"][i] if row["role"] != "library" else {}
            if rec:
                require(item["plan_hash"] == rec["plan_hash"] and
                        item["isa"]["device_sha256"] == binary["device_sha256"], "identity mismatch")
                if "traffic" in item:
                    plan = ProgramPlan.from_dict(rec["evaluated"]["plan"])
                    check_legacy_traffic(plan, item["traffic"])
            evidence = item.get("traffic", {}).get("accesses", {})
            timing = rec.get("evaluated", {}).get("composition", {}).get("timing", {})
            rt = row.get("rotate_all", {})
            info = row.get("emission", {})
            yield dict(
                case=case, input="primary" if name == "report" else "absolute_post_hoc",
                slot=row["slot"], role=row["role"], id=row.get("plan_id"),
                status=row["status"], elements=pre["numeric"]["elements"],
                mismatches=pre["numeric"]["mismatches"], bit_mismatches=hashes[name, row["slot"]]["bit_mismatches"],
                predicted_pure_us=timing.get("T_kernel_pure_us"), predicted_chained_us=row.get("predicted_us"),
                predicted_graph_us=timing.get("T_graph_replay_us"),
                rotate_all_us=rt.get("median_us"), iqr_us=rt.get("iqr_us"),
                round_spread_pct=rt.get("round_spread_pct"), reuse_us=row.get("reuse", {}).get("median_us"),
                tile=info.get("tile"), threads=binary.get("threads"), staging=info.get("staging_mode"),
                est_regs=rec.get("estimated_vector_registers"), est_range=rec.get("estimated_register_range"),
                actual_regs=pre.get("runtime_regs"), static_shared_bytes=binary.get("static_shared_bytes"),
                dynamic_shared_bytes=binary.get("dynamic_shared_bytes"), private_bytes=binary.get("private_bytes"),
                cta0_model_request=sum(x["model_B_request"] for x in evidence.values()) if evidence else None,
                cta0_wave_floor=sum(x["wave_request_lower_bound"] for x in evidence.values()) if evidence else None,
                same_plan_ape_pct=None, differences=" | ".join(info.get("differences", [])),
                source_verified=item.get("isa", {}).get("source_verified"),
                reassembly=item.get("isa", {}).get("match"),
                plan_sha256=row.get("plan_hash"), device_sha256=binary["device_sha256"],
                output_sha256=pre["output_sha256"],
            )


def main():
    base = Path(__file__).resolve().parent / "round1"
    for line in (base / "manifest.sha256").read_text().splitlines():
        sha, file = line.split("  ", 1)
        require(digest((base / file).read_bytes()) == sha, "digest changed: " + file)
    forecasts = read(base / "forecasts.json")
    require(set(forecasts) == set(CASES), "missing case")
    rows = [r for case, sha in forecasts.items() for r in inspect(base, case, sha)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
