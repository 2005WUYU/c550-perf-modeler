"""Prepare paired compiler lowerings without reselecting a signed strategy."""
import argparse
from source_operator_round import fingerprint, read_json, timestamp, write_json
from pathlib import Path


def replay(plans, out):
    report = read_json(plans)
    report.update(created_at=timestamp(), parent_plans_sha256=fingerprint(plans.read_bytes()))
    for case in report["cases"]:
        initial = case["implementations"]
        chosen = initial["selected"]
        case["implementations"] = {
            "selected": {**chosen, "fixed_full_pack": True},
            "runtime_loop": {**chosen, "fixed_full_pack": False},
            "linear_scalar": initial["linear_scalar"],
        }
    write_json(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.plans, args.out)
