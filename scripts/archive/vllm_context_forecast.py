"""Forecast observed MoE and paged-attention contracts with actual runtime work."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

from source_operator_round import (
    DEFAULT_PROFILE,
    evaluate_source,
    fingerprint,
    read_json,
    timestamp,
    predictor_fingerprint,
)
from vllm_moe_source import moe_source
from vllm_paged_attention_source import paged_attention_source


def score(task):
    key, contract = task
    try:
        r = evaluate_source(**contract, include_kernel_spec=True)
        report = {
            k: r[k]
            for k in ("kernel_spec", "optimal_us", "device_body_us", "body_scope", "selected", "search")
        }
        return key, {"contract": contract, **report}
    except (ValueError, TypeError, KeyError, NotImplementedError) as exc:
        return key, {"contract": contract, "reason": str(exc)}


def contexts(directory):
    contracts, bindings = {}, []
    for file in sorted(directory.glob("contracts-*.json.gz")):
        s = read_json(file)
        if s["phase"] != "execute_model":
            continue
        lengths = {}
        for item in s.get("attention_lengths", []):
            for marker in item["markers"]:
                lengths.setdefault(marker, {})[item["name"]] = item["values"]
        for call in s["calls"]:
            entry = s["contracts"][call["id"]]
            op = entry["schema"].split("(", 1)[0]
            marker = call["marker"]
            if op == "vllm::moe_forward" and marker in s.get("expert_histograms", {}):
                contract = moe_source(entry)
                counts = s["expert_histograms"][marker]
                work = {
                    "assignments": sum(counts.values()),
                    "active_experts": len(counts),
                    "expert_counts": counts,
                }
            elif op == "vllm::unified_attention_with_output" and marker in lengths:
                work = {k: lengths[marker][k] for k in ("seq_lens", "query_start_loc")}
                contract = paged_attention_source(entry, work["seq_lens"], work["query_start_loc"])
            else:
                continue
            # Duplicated layers and TP ranks share a forecast only for identical
            # public source, input/output layout and arithmetic contract.
            key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
            contracts[key] = contract
            bindings.append(
                {
                    "op": op,
                    "rank": s["rank"],
                    "capture_id": call["id"],
                    "marker": marker,
                    "forecast_id": key,
                    "work": work,
                }
            )
    return contracts, bindings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spans", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    start = timestamp()
    model_hash = predictor_fingerprint()
    contracts, bindings = contexts(args.spans)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        reports = dict(pool.map(score, contracts.items()))
    with gzip.open(args.output, "wt") as f:
        json.dump(
            {
                "started": start,
                "completed": timestamp(),
                "model_sha256": model_hash,
                "profile_sha256": fingerprint(DEFAULT_PROFILE.read_bytes()),
                "scope": "rank-local; MoE uses explicit indexed weight gathers and accounts for each assignment. "
                "Routed expert histograms are recorded separately; this candidate does not batch equal IDs.",
                "forecasts": reports,
                "bindings": bindings,
            },
            f,
            separators=(",", ":"),
        )
    print(len(reports), Counter(b["op"] for b in bindings), flush=True)


if __name__ == "__main__":
    main()
