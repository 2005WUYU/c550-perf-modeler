"""Convert vLLM dispatcher I/O and PyTorch semantics to source-only hardware plans."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import json
from pathlib import Path

from source_operator_round import (
    DEFAULT_PROFILE,
    HardwareProfile,
    evaluate_source,
    fingerprint,
    predictor_fingerprint,
    read_json,
    timestamp,
    write_json,
)
from vllm_fused_contracts import lower_fused


@lru_cache(maxsize=1)
def load_profile(path):
    return HardwareProfile.load_json(str(path))


def predict(request):
    key, contract, path = request
    row = {"contract": contract}
    try:
        if "kernel_spec" in contract:
            from perf_modeler.schemas.kernel_schema import KernelSpec
            from scripts.vllm_host_transfer import forecast_transfer
            report = forecast_transfer(KernelSpec.from_dict(contract["kernel_spec"]),load_profile(path))
        else:
            report = evaluate_source(**contract, profile=load_profile(path), include_kernel_spec=True)
    except (ValueError, TypeError, KeyError, NotImplementedError, SyntaxError, AttributeError) as exc:
        row.update(status="unmodeled", reason=f"{type(exc).__name__}: {exc}")
    else:
        row.update(
            {
                k: report[k]
                for k in (
                    "kernel_spec",
                    "optimal_us",
                    "device_body_us",
                    "body_scope",
                    "search",
                    "selected",
                    "candidate_graphs",
                    "prediction_status",
                    "paged_kv",
                    "grouped_work",
                    "validation_tolerances",
                    "numerical_admission",
                    "roundoff_contract",
                    "matrix_arithmetic_candidates",
                    "precision_evidence",
                    "routed_experts",
                )
                if k in report
            }
        )
        row["status"] = "predicted" if report.get("device_body_us") is not None else "conditional"
    return key, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spans", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--reuse-forecasts", type=Path, nargs="*", default=[],
                        help="Keep already priced contracts in their original dated records")
    parser.add_argument("--operators", nargs="+", help="score only these dispatcher operations")
    parser.add_argument("--phase", choices=("execute_model", "sample_tokens", "capture_model"))
    parser.add_argument(
        "--tp-ranks", type=int, nargs="+", help="members of the observed vLLM tensor-parallel group"
    )
    parser.add_argument(
        "--native-ops-only", action="store_true", help="price supported custom and out variants first"
    )
    args = parser.parse_args()
    entries = {}
    counts = Counter()
    ranks = set()
    for path in args.spans:
        for file in sorted(path.glob("contracts-*.json.gz")) if path.is_dir() else [path]:
            span = read_json(file)
            if args.phase and span["phase"] != args.phase:
                continue
            ranks.add(span["rank"])
            entries.update(
                (key, item)
                for key, item in span["contracts"].items()
                if not args.operators or item["schema"].split("(", 1)[0] in args.operators
            )
            counts.update(call["id"] for call in span["calls"])
    if not entries:
        parser.error("no operator I/O contracts in the supplied capture")
    start = timestamp()
    model_hash = predictor_fingerprint()
    existing = {}
    for path in args.reuse_forecasts:
        for key, item in read_json(path)["forecasts"].items():
            if item.get("device_body_us") is not None:
                existing.setdefault(key, path.name)
    rows, programs, bindings = {}, {}, {}
    for key, entry in entries.items():
        op = entry["schema"].split("(", 1)[0]
        if key in existing:
            rows[key] = {"op": op, "status": "previous_forecast", "source": existing[key]}
            continue
        rows[key] = {"op": op, "status": "awaiting_translation"}
        try:
            contract = lower_fused({**entry, "tp_ranks": args.tp_ranks})
            if contract is None and not args.native_ops_only:
                from vllm_contract_source import lower_contract

                contract = lower_contract(entry)
            if contract is None:
                continue
        except (ValueError, KeyError, TypeError, NotImplementedError) as exc:
            rows[key].update(status="unmodeled", reason=str(exc))
            continue
        program_key = fingerprint(json.dumps(contract, sort_keys=True).encode())
        programs[program_key] = contract
        bindings[key] = program_key
    requests = [(key, contract, args.profile) for key, contract in programs.items()]
    print(len(entries), "contracts,", len(requests), "distinct remaining programs", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        reports = dict(pool.map(predict, requests))
    for key, program_key in bindings.items():
        rows[key].update(reports[program_key])
    for key, row in rows.items():
        row["captured_calls"] = counts[key]
    result = {
        "started": start,
        "completed": timestamp(),
        "profile_sha256": fingerprint(args.profile.read_bytes()),
        "model_sha256": model_hash,
        "ranks": sorted(ranks),
        "objective": "minimum_same_stream_latency",
        "forecasts": rows,
    }
    if args.output.suffix == ".gz":
        with gzip.open(args.output, "wt") as stream:
            json.dump(result, stream, separators=(",", ":"))
    else:
        write_json(args.output, result)


if __name__ == "__main__":
    main()
