"""Rank source-only mixed contracts and retain previous and alternative physical schedules."""
import argparse
from pathlib import Path

from c550_mixed_capture import mixed_binding
from forecast_operator_choices import plan
from source_operator_round import read_json, write_json


def native_signature(contract, implementation):
    if contract["op"] == "scaled_projection":
        from c550_native_panel import instantiation
        s = implementation["strategy"]
        return ("native_panel", instantiation(s), s["edge_residences"], s["wave_role_mode"],
                implementation["stage_ctas"], s["vector_width_bytes"])
    _, cfg = mixed_binding(0, contract, implementation)
    return cfg["kernel"], cfg["specialization"], cfg["grid"], cfg["threads"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "before", "forecast", "pool", "plans"):
        p.add_argument(key, type=Path)
    p.add_argument("--before-plans", type=Path)
    args = p.parse_args()
    choices = plan(args.manifest, args.before, args.forecast, args.pool, diverse=True)
    if args.before_plans:
        contracts = {c["case_id"]: c for c in read_json(args.manifest)["cases"]}
        previous = {c["case_id"]: c["implementations"]["selected"] for c in read_json(args.before_plans)["cases"]}
        for item in choices["cases"]:
            contract = contracts[item["case_id"]]
            # Optional schema fields can change while a native schedule stays identical;
            # the inverse also happens when a stage carries a new load-lowering choice.
            old = previous[item["case_id"]]
            old_signature = native_signature(contract, old)
            variants = item["implementations"]
            previous_name = next((n for n, current in variants.items()
                                  if native_signature(contract, current) == old_signature), None)
            if previous_name is None:
                previous_name = "previous_lowering"
                variants[previous_name] = old
            item["previous_physical_implementation"] = previous_name
    write_json(args.plans, choices)
