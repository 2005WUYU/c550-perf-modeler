"""Price captured cache writes, sharing a search only across identical extracted KernelSpecs."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from source_operator_round import (
    DEFAULT_PROFILE, HardwareProfile, evaluate_source, fingerprint,
    predictor_fingerprint, read_json, timestamp,
)
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.types import ExecutionMode
from vllm_kv_contract import CODE, cache_child_request

OP = "_C_cache_ops::reshape_and_cache_flash"


def generate(closure, directories, profile_path, target):
    original = read_json(closure)["forecasts"]
    requested = {k for k, row in original.items() if row["op"] == OP}
    records = {}
    for directory in directories:
        for path in sorted(directory.glob("contracts-*.json.gz")):
            span = read_json(path)
            for key in requested.intersection(span["contracts"]).difference(records):
                records[key] = (span["rank"], span["phase"], path.as_posix(), span["contracts"][key])
    if missing := requested.difference(records):
        raise ValueError(f"The capture directories omit {len(missing)} requested contracts")

    started = timestamp()
    profile = HardwareProfile.load_json(str(profile_path))
    function = read_tensor_function(CODE)
    plans, forecasts = {}, {}
    for key, (rank, phase, path, entry) in sorted(records.items()):
        row = {
            "op": OP, "rank": rank, "phase": phase, "example_capture": path, "native_contract": entry,
            "captured_calls": original[key]["captured_calls"],
        }
        forecasts[key] = row
        try:
            contract = cache_child_request(entry)
            spec = extract_kernel_spec(
                function, contract["inputs"], declared_outputs=contract["outputs"],
                execution_mode=ExecutionMode.STREAM_AMORTIZED,
                default_world_size=profile.interconnect.ranks_per_node,
            )
            digest = fingerprint(json.dumps(spec.to_dict(), sort_keys=True).encode())
            if digest not in plans:
                result = evaluate_source(**contract, include_kernel_spec=True, profile=profile)
                plans[digest] = {
                    field: result[field] for field in ("kernel_spec", "selected", "candidate_graphs",
                                                      "body_scope", "device_body_us", "optimal_us")
                }
            plan = plans[digest]
        except (ValueError, TypeError, KeyError, NotImplementedError) as error:
            row.update(status="unmodeled", reason=str(error))
            continue
        row.update(
            status="predicted", kernel_spec_id=digest, contract=contract,
            device_body_us=plan["device_body_us"], optimal_us=plan["optimal_us"],
        )
    report = {
        "started": started, "completed": timestamp(),
        "model_sha256": predictor_fingerprint(), "profile_sha256": fingerprint(profile_path.read_bytes()),
        "mode": "minimum_same_stream_latency",
        "scope": "Source-only follow-up on signed dispatcher contracts, after capture. The child and its parent own the same device activity. Each raw entry preserves allocation aliases, extents and full storage offsets. A hardware search is shared only across identical serialized KernelSpecs.",
        "forecasts": forecasts, "plans": plans,
    }
    with gzip.open(target, "wt") as stream:
        json.dump(report, stream, separators=(",", ":"))
    print(len(records), "captured contracts;", len(plans), "physical plans;",
          Counter(r["status"] for r in forecasts.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("closure", type=Path)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.closure, args.directories, args.profile, args.output)
