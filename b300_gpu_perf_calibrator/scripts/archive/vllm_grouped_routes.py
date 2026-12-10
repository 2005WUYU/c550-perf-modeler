"""Account for the two routed expert matrix products from each recorded routing histogram."""
import argparse
from collections import Counter
import gzip
import json
from math import ceil
from pathlib import Path

from source_operator_round import DEFAULT_PROFILE, read_json, timestamp, write_json
from perf_modeler.core.grouped_matrix import grouped_matrix_work
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType


def grouped_work(args, histogram, profile):
    m, n, k, experts, capacity, topk = args[:6]
    a, b, c = args[6:9]
    weights, ids, blocks, length = args[12:16]
    assignments = sum(histogram.values())
    routes = a["shape"][0] * topk
    # The aligned-route buffer reserves at most block_m-1 padding rows per
    # expert. Its final physical block may be partial in the capacity budget.
    block_m = 1 + (capacity - routes) // experts
    if ids["shape"][0] != capacity or ceil(capacity / block_m) != blocks["shape"][0]:
        raise ValueError("Packed route capacity is inconsistent with expert-block metadata")
    if assignments != routes or any(e < 0 or e >= experts for e in histogram):
        raise ValueError("Router counts do not agree with this grouped projection")
    work = grouped_matrix_work(histogram.values(), n, k, DType.BF16, profile, distinct_input_rows=m,
                               row_tile=block_m, packed_row_capacity=capacity, weight_output=args[16])
    selected = work["selected"]
    # The comparison uses the local backend's one-CTA four-wave Triton lowering.
    selected["warps"] = 4
    return {**work, "expert_count": experts, "M_arg": m, "N": n, "K": k, "input_rows_per_token": topk,
            "mul_routed_weight": args[16], "offered_route_capacity": capacity,
            "active_expert_blocks": selected["active_expert_blocks"], "padded_rows": selected["padded_rows"],
            "padding_rows": selected["padding_rows"],
            "contract": {"a": a, "b": b, "c": c, "weights": weights, "route_ids": ids,
                         "expert_blocks": blocks, "padded_count": length, "operator_scalars": args[:6],
                         "filter_expert": args[17]}}


def collect(directory, profile_path):
    profile = HardwareProfile.load_json(str(profile_path))
    records = []
    for path in sorted(directory.glob("contracts-*.json.gz")):
        span = read_json(path)
        for call in span["calls"]:
            entry = span["contracts"][call["id"]]
            histogram = span.get("expert_histograms", {}).get(call.get("parent"))
            if histogram and "mctlassEx_fused_moe_bf16_gemm(" in entry["schema"]:
                histogram = {int(k): v for k, v in histogram.items() if v}
                records.append({"marker": call["marker"], "parent": call["parent"], "id": call["id"],
                                "parent": call["parent"], "rank": span["rank"], "step": span["step"], "phase": span["phase"],
                                "histogram": histogram, **grouped_work(entry["args"], histogram, profile)})
    return records


def representatives(all_rows):
    # Deterministically sample the route-count and padding distribution before timing.
    gates = sorted((r for r in all_rows if not r["mul_routed_weight"]),
                   key=lambda r: (r["routing_assignments"], r["padding_rows"], r["marker"]))
    parents = {gates[round(i * (len(gates)-1)/7)]["parent"] for i in range(8)}
    return [r for r in all_rows if r["parent"] in parents]


def publish(plan, ledger, measurements, device):
    # HBM2e transfers data on both clock edges. The runtime reports peak
    # memory clock in kHz and physical data-bus width in bits.
    bandwidth = device["memory_clock_khz"] * 1000 * 2 * (device["bus_bits"] / 8) / 1e9
    measured = {row["marker"]: row for row in measurements["cases"]}
    cases = []
    for work in plan["cases"]:
        row = measured[work["marker"]]
        cold_us = work["cold_weight_bytes"] / bandwidth / 1e3
        details = {**work, "device": device, "ideal_peak_hbm_gbs": bandwidth,
                   "conditional_cold_weight_lower_us": cold_us, "full_reference": row["checks"],
                   "synthetic_routing_flat": row["synthetic_routing_flat"],
                   "native_device": row["profiles"]["native"], "candidate_device": row["profiles"]["candidate"]}
        native = row["profiles"]["native"]
        candidate = row["profiles"]["candidate"]
        cases.append({"case_id": work["marker"], "op": "weighted grouped GEMM" if work["mul_routed_weight"]
                      else "grouped GEMM", "dtype": "bf16", "shapes": [work["routing_assignments"],work["N"],work["K"]],
                      "prediction": {"predicted_us": work["selected"]["empirical_envelope_us"],
                                     "policy": {"scope": "empirical resource envelope", **work["selected"]},
                                     "events": [{"name": "冷读活跃专家权重的条件物理下界", "start_us": 0,
                                                 "duration_us": cold_us}, {"name":"微探针资源包络", "start_us": 0,
                                                 "duration_us": work["selected"]["empirical_envelope_us"]}]},
                      "actual": {"events": candidate["representative"], "samples_us": candidate["samples_us"],
                                 "details": details}, "native_us":native["p50_us"], "candidate_us":candidate["p50_us"],
                      "analysis": f'活跃专家 {work["active_experts"]}，逻辑路由 {work["routing_assignments"]}，'
                                  f'块尾补 {work["padding_rows"]} 行。原生 {native["p50_us"]:.3f} µs，'
                                  f'Triton {candidate["p50_us"]:.3f} µs。'})
    return {"round_id":"vllm-grouped-98909", "device":device["name"],
            "description":"1152 个实际 TP rank/层路由直方图和 2304 个上下投影子调用。按路由量和块尾分位取八份分布。"
                          "16 次原生和 Triton 对照使用相同构造索引与合成整数输入，均有 7 次交替 Kineto 以及完整 CPU FP64 校验。"
                          "时间线的两段重叠条分别是冷权重物理下界与实测速率资源包络；条件均写在详情中。",
            "resources":{"all_child_invocations":len(ledger["rows"]),"unique_parents":len({r["parent"] for r in ledger["rows"]})},
            "physical_lower_bound_scope":"Dense uncompressed active weights initially absent from caches, at this GPU's reported peak DDR bus rate. Output retained in cache is allowed. The library trace can reuse cached weights.",
            "measured_upper_bound_scope":"A runnable strategy establishes an upper bound only under the required numerical contract. The capture did not specify tolerances; full independent checks are provided.",
            "ledger": "build/operator_evidence/vllm-grouped-98909-work.json.gz", "cases":cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("contracts", type=Path)
    plan.add_argument("ledger", type=Path)
    plan.add_argument("plan", type=Path)
    plan.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    score = sub.add_parser("publish")
    for source in ("plan", "ledger", "raw", "device", "output"):
        score.add_argument(source, type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        rows = collect(args.contracts, args.profile)
        with gzip.open(args.ledger, "wt") as stream:
            json.dump({"source": str(args.contracts), "profile": str(args.profile), "rows": rows},
                      stream, separators=(",", ":"))
        write_json(args.plan, {"created_at": timestamp(), "profile": str(args.profile), "cases": representatives(rows),
                               "scope":"Cold distinct weight demand and empirical resource envelopes. Paired synthetic indices with real expert counts."})
    else:
        write_json(args.output, publish(read_json(args.plan), read_json(args.ledger), read_json(args.raw),
                                        read_json(args.device)))
