"""Rebuild rank-specific GEMM(out=...) programs from the saved hardware-optimal forecasts."""
import argparse
import gzip
import json
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median

from c550_grouped_pipeline_98731 import panel_variant
from c550_projection_98621 import native_config
from source_operator_round import DEFAULT_PROFILE, ROOT, read_json, timestamp, write_json


def producer_group(strategy, matrix_loop=None):
    """Number of consecutive K panels the scored producer can issue before its wait."""
    if matrix_loop:
        if schedule := matrix_loop.get("producer_schedule"):
            return schedule["panels_per_wait"]
        if matrix_loop.get("buffered_panels"):
            return matrix_loop["buffered_panels"]
    if strategy.get("panel_group_size"):
        return strategy["panel_group_size"]
    if (strategy["movement_engine"] == "bsm_direct" and strategy["wait_policy"] == "deferred"
            and strategy["wave_role_mode"] == "same_wave"):
        # Older plans recorded only the shared allocation. matrix_issue used
        # its full slot count as the producer's window for these candidates.
        return strategy["pipeline_stages"]
    return 1


def compare_schedule(case):
    config = case["programs"]["selected"]
    trips = ceil(case["dims"][2] / config[2])
    expected = case.get("forecast_panels_per_wait") or producer_group(case["strategy"])
    emitted = config[20]
    return {"expected_panels_per_wait": expected, "emitted_panels_per_wait": emitted,
            "producer_waits_predicted": ceil(trips / expected), "producer_waits_emitted": ceil(trips / emitted),
            "matches": min(trips, expected) == min(trips, emitted)}


def lower_panels(report, dims):
    strategy = report["selected"]["strategy"]
    lowered_tiles = None
    if kernel := report.get("kernel_spec"):
        dag = next(d for d in kernel["candidate_dags"] if d["dag_id"] == strategy["dag_id"])
        matrix = next((st for st in dag["stages"] if st["kind"] == "mma_loop" and len(st["active_axes"]) == 3),None)
        if matrix:
            axes = {axis["name"]:axis for axis in dag["axes"]}
            parallel = [a for a in matrix["active_axes"] if axes[a]["role"] != "reduction"]
            reduction = [a for a in matrix["active_axes"] if axes[a]["role"] == "reduction"]
            if len(parallel) == 2 and len(reduction) == 1:
                tile = dict(strategy["tile_sizes"])
                lowered_tiles = {f"{prefix}_{extent}":tile[axis] for prefix,extent,axis
                                 in zip(("M0","N1","K2"),dims,parallel+reduction)}
    parts = native_config(strategy, (1, *dims), stage_tiles=lowered_tiles)
    parts[16] = 1
    loop = report["selected"]["stages"][0]["matrix_loop"]
    store = loop.get("global_output_store_issue", {}).get("selected_store")
    if store:
        parts[14] = {"scalar_owner": 0, "shuffle_packed": 3}[store]
    grid = loop.get("shared_operand_issue", {}).get("wave_owner_grid")
    group = producer_group(strategy, loop)
    parts += [1, strategy["pipeline_stages"] - 1, 0, group, grid[0] if grid else 0, 1]
    if loop.get("shared_operand_issue", {}).get("selected_feed") == "lds128":
        parts = panel_variant(parts, packed_k=True)
    mode = strategy.get("matrix_accumulation", "mma_carry")
    if mode in ("k16_fp32_add", "k16_kahan"):
        parts = panel_variant(parts, accumulation=1 if mode == "k16_fp32_add" else 2)
    elif mode == "cta_split_k":
        # Entries 23–29 belong to the ordinary panel template and diagnostics.
        # The explicit split kernel uses a separate wrapper and shared layout.
        parts.extend([0] * (30 - len(parts)))
        parts.append(strategy["cta_k_segment_panels"])
    return parts, grid, group


def forecast_captured_gemms(directory, profile):
    from vllm_fused_contracts import lower_fused
    from vllm_predict_contracts import predict
    from source_operator_round import fingerprint, predictor_fingerprint

    inputs, counts = {}, defaultdict(int)
    for path in sorted(directory.glob("contracts-*.json.gz")):
        span = read_json(path)
        if span["phase"] != "execute_model":
            continue
        for call in span["calls"]:
            key = call["id"]
            entry = span["contracts"][key]
            if entry["schema"].startswith("aten::mm.out("):
                counts[key] += 1
                inputs[key] = lower_fused(entry)
    start = timestamp()
    reports, forecasts = {}, {}
    for key, contract in inputs.items():
        program = fingerprint(json.dumps(contract, sort_keys=True).encode())
        if program not in reports:
            reports[program] = predict((program, contract, profile))[1]
        forecasts[key] = {**reports[program], "op": "aten::mm.out", "captured_calls": counts[key]}
    return {"started": start, "completed": timestamp(), "model_sha256": predictor_fingerprint(),
            "profile_sha256": fingerprint(profile.read_bytes()), "forecasts": forecasts}


def prepare(forecasts, directory):
    source = read_json(forecasts)
    occurrences = defaultdict(list)
    for path in sorted(directory.glob("contracts-*.json.gz")):
        span = read_json(path)
        for key, entry in span["contracts"].items():
            if entry["schema"].startswith("aten::mm.out("):
                occurrences[key].append({"rank": span["rank"], "step": span["step"], "phase": span["phase"]})
    cases = []
    for key, report in source["forecasts"].items():
        if report["op"] != "aten::mm.out":
            continue
        contract = report["contract"]
        x, weight, out = (contract["inputs"][name] for name in ("a", "b", "out"))
        m, k = x["shape"]
        _, n = weight["shape"]
        if any(t["offset_elements"] or t["dtype"] != "bf16" for t in (x, weight, out)) or (
                x["strides"] != [k, 1] or weight["strides"] != [1, k] or out["strides"] != [n, 1]):
            raise ValueError(f"{key}: this panel implementation expects contiguous A, transposed B and row-major output")
        strategy = report["selected"]["strategy"]
        parts, grid, group = lower_panels(report, (m, n, k))
        occurrences_for_id = occurrences[key]
        cases.append({
            "case_id": key, "dims": [m, n, k], "contract": contract, "programs": {"selected": parts},
            "rank": occurrences_for_id[0]["rank"], "occurrences": occurrences_for_id,
            "predicted_us": report["device_body_us"], "strategy": strategy, "fragment_grid": grid,
            "captured_calls": report["captured_calls"], "precision": contract["precision"], "forecast_panels_per_wait": group,
        })
    return {"round_id": "vllm-moe-gemm-98901", "created_at": timestamp(), "forecast_time": source["completed"],
            "model_sha256": source["model_sha256"], "profile_sha256": source["profile_sha256"], "cases": cases}


def diagnostic(plan, schedule):
    """Apply one lowering change to every modeled tile in the supplied run."""
    descriptions = {
        "fragment": "Compute each K16 dot from zero then sum it with a vector FP32 add.",
        "compensated": "Add each independent K16 dot to the running FP32 sum with Kahan compensation.",
        "vector-store": "Transpose four BF16 register outputs with two wave shuffles and store eight bytes per lane.",
    }
    for case in plan["cases"]:
        # native_config's index 14 is the epilogue mapping. The grouped-panel
        # binding appends its accumulation policy after the static-CTA switch.
        if schedule == "vector-store":
            case["programs"]["selected"][14] = 3
        else:
            case["programs"]["selected"] = panel_variant(case["programs"]["selected"],
                                                        accumulation=1 if schedule == "fragment" else 2)
    return {**plan, "round_id": f'{plan["round_id"]}-{schedule}', "implementation_adjustment": descriptions[schedule],
            "matches_original_instruction_schedule": False}


def export(plan, raw, numerical):
    plans = {row["case_id"]: row for row in plan["cases"]}
    checks = {row["id"]: row["torch_defaults"] for row in numerical["cases"]}
    if numerical["compiler"]["binary_sha256"] != raw["compiler"]["binary_sha256"]:
        raise ValueError("Numeric checks and timing came from different binaries")
    rows, timeline = [], []
    for row in raw["cases"]:
        key = row["id"]
        case = plans[key]
        gaussian, integer = row["gaussian"], row["integer"]
        if not gaussian["candidate_vs_fp64"]["all_finite"]:
            correct = False
        elif not gaussian["candidate_vs_native"]["different_elements"] and not integer["selected"]["different_elements"]:
            correct = True
        else:
            correct = None
        brief = {k: row[k] for k in ("id", "rank", "dims", "occurrences", "predicted_us", "candidate_us",
                                     "native_us", "matches_strategy", "integer", "gaussian")}
        schedule = compare_schedule(case)
        rows.append({**brief, "correct": correct, "torch_defaults": checks[key], "producer_schedule": schedule,
                     "matches_strategy": row["matches_strategy"] is not False and schedule["matches"]})
        real = row["profiles"]["selected"]
        calls = real["invocations"]
        samples = [sum(e["duration_us"] for e in c) for c in calls]
        center = min(range(len(samples)), key=lambda i: abs(samples[i] - median(samples)))
        timeline.append({"case_id": key, "op": "aten::mm.out", "dtype": "bf16", "contract": case["contract"],
                         "shapes": row["dims"], "prediction": {"predicted_us": row["predicted_us"],
                         "policy": case["strategy"], "events": [{"name": "BF16 MMA", "start_us": 0,
                                                                "duration_us": row["predicted_us"]}]},
                         "actual": {"events": calls[center], "samples_us": samples,
                                    "details": {**rows[-1], "candidate_pmu": real["pmu"],
                                                "native_pmu": row["profiles"]["native"]["pmu"]}}})
    return rows, timeline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("forecasts", type=Path)
    plan.add_argument("contracts", type=Path)
    plan.add_argument("output", type=Path)
    variant = commands.add_parser("variant")
    variant.add_argument("plan", type=Path)
    variant.add_argument("schedule", choices=("fragment", "compensated", "vector-store"))
    variant.add_argument("output", type=Path)
    marked = commands.add_parser("forecast")
    marked.add_argument("contracts", type=Path)
    marked.add_argument("output", type=Path)
    marked.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    score = commands.add_parser("export")
    score.add_argument("plan", type=Path)
    score.add_argument("raw", type=Path)
    score.add_argument("defaults", type=Path)
    score.add_argument("output", type=Path)
    score.add_argument("--round-id", default="vllm-moe-gemm-98901")
    score.add_argument("--description", default="来自 vLLM 0.29 的两个 TP rank，逐项对比 36 份投影契约的设备时间、计数器与数值误差。")
    args = parser.parse_args()
    if args.action == "variant":
        write_json(args.output, diagnostic(read_json(args.plan), args.schedule))
    elif args.action == "forecast":
        with gzip.open(args.output, "wt") as stream:
            json.dump(forecast_captured_gemms(args.contracts, args.profile), stream, separators=(",", ":"))
    elif args.action == "plan":
        write_json(args.output, prepare(args.forecasts, args.contracts))
    else:
        raw = read_json(args.raw)
        rows, timeline = export(read_json(args.plan), raw, read_json(args.defaults))
        write_json(args.output, {"device_uuid": raw["profiled_on"], "torch": raw["torch"], "raw": str(args.raw),
                                 "precision": "Captured contracts gave no tolerance. torch_defaults is an independent comparison.",
                                 "cases": rows})
        write_json(ROOT / f"build/operator_rounds/{args.round_id}.json", {
            "round_id": args.round_id, "device": raw["device"], "description": args.description, "cases": timeline,
        })
