"""Freeze before timing. Compare all three generated implementations per row width.

The two original cases are diagnostics. The other four cases are prospective
shape checks of this one expression, not an operator-generalization benchmark.
"""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean, median

from gpu_perf_sim.validation.plan_check import experiment, freeze
from gpu_perf_sim.validation.plan_check.verify_isa import verify

ADDITIONAL = {
    "rows_a": dict(rows=761, width=3071),
    "rows_b": dict(rows=1289, width=2048),
    "rows_c": dict(rows=1537, width=1533),
    "rows_d": dict(rows=641, width=8192),
}
ALL = ("reduce", "reduce_tail", *ADDITIONAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "audit", "summarize"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--case", choices=ALL)
    parser.add_argument("--sha256")
    parser.add_argument("--device", type=int)
    parser.add_argument("--pci")
    args = parser.parse_args()
    # Local validation fixtures only. Keep the historical CLI corpus unchanged.
    freeze.CASES.update(ADDITIONAL)
    if args.action == "summarize":
        summarize(args.root)
        return
    if not args.case:
        parser.error("--case is required")
    if args.action == "freeze":
        print(freeze.save_forecast(args.case, args.root / "new"))
        return
    if args.device is None or not args.pci or not args.sha256:
        parser.error("audit requires --sha256, --device and --pci")
    record = experiment.run_case(
        args.root / "new" / (args.case + ".json"), args.sha256, args.root / "updated" / args.case,
        args.device, expected_pci=args.pci,
    )
    print(args.case, record["summary"], flush=True)


def summarize(root):
    result = {}
    for name in ALL:
        folder = root / "updated" / name
        report = json.loads((folder / "report.json").read_bytes())
        path = root / "new" / (name + ".json")
        spec = experiment.read_forecast(path, report["forecast_sha256"])
        if report["case"] != name or len(report["rows"]) != 3:
            raise ValueError("unexpected case or candidate count")
        rows = []
        for rec, observed in zip(spec["records"], report["rows"]):
            if (rec["plan_hash"] != observed["plan_hash"] or rec["role"] != observed["role"]
                    or rec["evaluated"]["composition"]["timing"]["T_stream_chained_us"] != observed["predicted_us"]):
                raise ValueError("changed candidate")
            fields = ("slot", "status", "role", "predicted_us", "plan_hash", "strategy", "error")
            item = {k: observed[k] for k in fields if k in observed}
            rows.append(item)
            if observed["status"] != "numeric_pass":
                continue
            slot = folder / observed["slot"]
            runs = [r for r in observed["runs"] if r["cache_protocol"] == "rotate_all"]
            samples = [t for r in runs for t in r["samples_us"]]
            if (len(runs) != report["rounds"] or len(samples) != report["rounds"] * report["repeats"]
                    or not all(r["numeric"]["passed"] and r["output_sha256"] == report["reference_sha256"]
                               and r["device_sha256"] == observed["binary"]["device_sha256"]
                               and r["timing_scope"] == "stream_amortized" for r in runs)):
                raise ValueError("unverified timing samples")
            isa = verify(slot)
            if not isa["source_verified"] or isa["device_sha256"] != runs[0]["device_sha256"]:
                raise ValueError("unexpected binary")
            events = [line.strip() for line in (slot / "device.s").read_text().splitlines()
                      if line.strip().startswith(("ldg_", "arrive gvmcnt("))]
            wait = next(i for i, op in enumerate(events) if op.startswith("arrive"))
            width = observed["emission"].get("load_issue_width")
            item.update(rotate_all_us=median(samples), samples_us=samples,
                        diagnostic_ape_pct=abs(observed["predicted_us"]/median(samples)-1)*100,
                        device_sha256=isa["device_sha256"], assembly_match=isa["match"],
                        first_loads_before_wait=wait, requested_issue_width=width,
                        issue_check=None if width is None else width == wait, scope=observed["scope"],
                        pci=runs[0]["pci_bus_id"], differences=observed["emission"]["differences"])
        valid = [r for r in rows if "rotate_all_us" in r]
        regret = None
        if len(valid) == 3:
            regret = 100*(rows[0]["rotate_all_us"] / min(r["rotate_all_us"] for r in valid)-1)
        result[name] = dict(shape=spec["args"], prospective=name in ADDITIONAL, records=rows,
                            evaluated=spec["coverage"]["evaluated_unique_count"],
                            forecast_sha256=report["forecast_sha256"], selection_loss_pct=regret)
    for new_shapes in (False, True):
        cases = [r for r in result.values() if r["prospective"] == new_shapes]
        errors = [s["diagnostic_ape_pct"] for r in cases for s in r["records"] if "diagnostic_ape_pct" in s]
        loss = [r["selection_loss_pct"] for r in cases if r["selection_loss_pct"] is not None]
        print("prospective", new_shapes, "numeric passes", len(errors), "diagnostic MAPE", mean(errors),
              "loss", loss, "median selection loss", median(loss))
    out = root / "folds"
    out.mkdir()
    freeze.write_new(out / "results.json", freeze.encode(result))
    for name in ALL:
        data = (root / "new" / (name + ".json")).read_bytes()
        freeze.write_new(out / (name + ".json.gz"), gzip.compress(data, mtime=0))


if __name__ == "__main__":
    main()
