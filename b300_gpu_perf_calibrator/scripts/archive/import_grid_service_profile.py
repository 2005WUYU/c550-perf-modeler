"""Publish measured empty-grid service floors alongside the existing C550 entry/exit probes."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path


def build_grid_service(raw, raw_path, transient):
    # A faster completed store refutes a larger empty-kernel floor at that geometry.
    # A slower store contributes no extra cost to the model.
    points = defaultdict(lambda: defaultdict(list))
    for row in transient["tables"]["native_activity"]:
        conditions = row["conditions"]
        points[conditions["block_threads"]][conditions["grid_ctas"]].append(
            min(row["activity_distribution_us"][kind]["min"] for kind in ("empty", "store"))
        )
    for row in raw["rows"]:
        fastest = min(min(row["samples_us"][kind]) for kind in ("empty", "store"))
        points[row["block_threads"]][row["grid_ctas"]].append(fastest)

    return {
        "raw": str(raw_path),
        "sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "probe_device_uuid": raw["uuid"],
        "compiler_source_sha256": raw["source_hash"],
        "existing_observations": "supplement.transient_probes.tables.native_activity",
        "scope": "Empirical grid service floor from the fastest native empty activity. An observed faster "
                 "one-store-per-wave activity lowers the floor. Only interpolate inside a measured block size. "
                 "The raw archive contains the paired timing distributions.",
        "columns": ["grid_ctas", "observed_floor_us"],
        "by_block_threads": {
            str(threads): [[grid, min(samples)] for grid, samples in sorted(grids.items())]
            for threads, grids in sorted(points.items())
        },
    }


def write_probe_round(raw, artifact, destination):
    cases = []
    for row in raw["rows"]:
        threads, grid = row["block_threads"], row["grid_ctas"]
        samples = row["samples_us"]
        empty, store = (row["kernels"][key] for key in ("empty", "store"))
        cases.append({"case_id": f"threads_{threads}_grid_{grid}", "op": "空 CTA 与每 wave 单写",
                      "dtype": "fp32", "shapes": {"grid": [grid], "block": [threads]},
                      "prediction": {"predicted_us": None, "policy": {"用途": "独立硬件校准"}, "events": []},
                      "actual": {"events": [dict(empty, lane_name="空核第 1 次")],
                                 "comparison_events": [dict(store, lane_name="单写核第 1 次")],
                                 "samples_us": samples["empty"],
                                 "details": {"17 次空核 (µs)": samples["empty"], "17 次单写 (µs)": samples["store"],
                                             "空核中位 (µs)": row["empty_median_us"], "单写中位 (µs)": row["store_median_us"],
                                             "空核保留原值": row["empty_retained"], "单写结果正确": row["store_checked"]}},
                      "analysis": "模型使用相同线程数的测量支点，下包络只补已计设备预算的不足部分。"})
    record = {"round_id": destination.stem, "device": "MetaX C550", "cases": cases,
              "description": "4 种 block 大小，每种扫 10 档网格，空核和每 wave 单写各 17 次。",
              "operator_evidence": {"原始设备活动与 17 次样本": "build/operator_evidence/" + artifact.name}}
    destination.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--round-output", type=Path)
    parser.add_argument("--additional", type=Path, action="append", default=[],
                        help="Merge additional measured grids into the same block-thread table.")
    args = parser.parse_args()
    with gzip.open(args.raw, "rt") as stream:
        raw = json.load(stream)
    if args.round_output:
        write_probe_round(raw, args.raw, args.round_output)
    profile = json.loads(args.profile.read_text())
    supplement = profile["supplement"]
    table = build_grid_service(raw, args.raw, supplement["transient_probes"])
    sources=[]
    for path in args.additional:
        with gzip.open(path,"rt") as stream:
            extension = json.load(stream)
        sources.append({"raw":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                        "probe_device_uuid":extension["uuid"],"compiler_source_sha256":extension["source_hash"]})
        extra = build_grid_service(extension,path,supplement["transient_probes"])
        for threads, rows in extra["by_block_threads"].items():
            merged=dict(table["by_block_threads"].get(threads,[]))
            for grid, cost in rows:
                merged[grid]=min(merged.get(grid,cost),cost)
            table["by_block_threads"][threads]=sorted(merged.items())
    if sources:
        table["additional_probes"]=sources
        table["outside_measured_grid"]="Above the largest measured CTA grid at the same thread count, retain the last empirical floor only; the incremental service is unresolved."
    supplement["empty_grid_service"] = table
    args.profile.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
