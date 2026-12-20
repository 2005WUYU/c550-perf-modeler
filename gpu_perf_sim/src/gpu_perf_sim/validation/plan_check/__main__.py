"""Generate frozen predictions, then audit them in a separate process."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .freeze import CASES, digest, encode, save_forecast, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze", help="CPU only, with no compiler or benchmark information")
    freeze.add_argument("case", choices=CASES)
    freeze.add_argument("directory", type=Path)
    freeze.add_argument("--budget", type=int, default=512)
    freeze.add_argument("--compact", action="store_true",
                        help="isolated experimental dense interval compression during CPU scoring")
    for command, description in (
        ("audit", "compile in a new directory, optionally measure on an explicit GPU"),
        ("triton", "independent offline mcTriton compilation in a new directory"),
        ("diagnose", "additional matrix sign control and FP32 trace in an existing measurement"),
        ("evidence", "check the measured artifacts and traffic offline in an existing audit"),
        ("replay", "reconstruct archived outputs on CPU, or collect them with --device"),
    ):
        p = sub.add_parser(command, help=description)
        p.add_argument("forecast", type=Path)
        p.add_argument("sha256", help="previously recorded forecast digest")
        p.add_argument("directory", type=Path)
        if command in ("audit", "diagnose", "replay"):
            p.add_argument("--device", type=int, required=command == "diagnose",
                           help="opt in to using a visible logical GPU")
            p.add_argument("--pci", help="verify the recorded PCI address")
    args = parser.parse_args()
    if args.command == "freeze":
        writer = save_forecast
        if args.compact:
            from .compact import save_forecast as writer
        print(writer(args.case, args.directory, budget=args.budget))
        return
    if args.command == "diagnose":
        from .diagnose import positive_control, trace_accumulation
        params = args.forecast, args.sha256, args.directory, args.device, args.pci
        print(json.dumps(dict(positive=positive_control(*params), capture=trace_accumulation(*params)), indent=2))
        return
    if args.command == "replay":
        from .replay import replay
        observations = replay(args.forecast, args.sha256, args.directory, device=args.device, pci=args.pci)
        print(json.dumps(observations, indent=2))
        return
    if args.command == "evidence":
        from .evidence import audit_evidence
        data = audit_evidence(args.forecast, args.sha256, args.directory)
        print(digest(encode(data)))
        return
    if args.command == "triton":
        from .experiment import read_forecast
        from .triton_control import inspect_triton
        from gpu_perf_sim.op_sim.plans import ProgramPlan
        d = read_forecast(args.forecast, args.sha256)
        if "nt" not in d["args"]:
            parser.error("the optional mcTriton control covers contraction witnesses only")
        args.directory.mkdir(parents=True, exist_ok=False)
        records = []
        for rec in d["records"]:
            try:
                evidence = inspect_triton(ProgramPlan.from_dict(rec["evaluated"]["plan"]), **d["args"])
            except ValueError as exc:
                evidence = {"unsupported": str(exc)}
            records.append(dict(plan_hash=rec["plan_hash"], **evidence))
        raw = encode(dict(case=d["case"], forecast_sha256=args.sha256, records=records))
        write_new(args.directory / "triton.json", raw)
        print(digest(raw))
        return
    from .experiment import run_case
    result = run_case(args.forecast, args.sha256, args.directory, args.device, expected_pci=args.pci)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
