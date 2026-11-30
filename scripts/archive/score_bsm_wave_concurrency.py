"""Compare a single-CTA BSM concurrency sweep with the former single-anchor extrapolation."""
import argparse
from pathlib import Path
from statistics import median

from source_operator_round import ROOT, read_json, write_json

EVIDENCE = ROOT / "build/operator_evidence"
ROUND = "bsm-wave-concurrency-98847"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="*", default=[
        EVIDENCE / f"{ROUND}.json.gz", EVIDENCE / f"{ROUND}-maca38.json.gz",
    ])
    args = parser.parse_args()
    baseline = read_json(EVIDENCE / "load-issue-79143-raw.json.gz")
    original = median(row["requests_per_us"] for row in baseline["cases"] if row["engine"] == "bsm_direct")
    records = []
    for path in args.captures:
        path = Path(path)
        raw = read_json(path)
        for row in sorted(raw["cases"], key=lambda v: v["block"]):
            waves = row["block"] // 64
            short, long = (row["trials"][key] for key in ("16", "112"))
            requests = [x["pmu"]["sdk_counts"]["global_load_requests"] for x in (short, long)]
            old_rate = original * waves / 8
            predicted = (requests[1] - requests[0]) / old_rate
            measured = row["delta_device_us"]
            details = {"wave_requests_per_us": row["requests_per_us"], "previous_extrapolated_rate": old_rate,
                       "input": str(path.relative_to(ROOT)) if path.is_absolute() else str(path),
                       "measured_wave_requests": requests,
                       "expected_wave_requests": [x["expected_wave_loads"] for x in (short, long)],
                       "trial_device_medians_us": [short["median_us"], long["median_us"]]}
            records.append({"case_id": f"{path.stem}-{waves}waves", "op": "ldg_b128_bsm", "dtype": "16B/lane",
                            "shapes": [row["grid"], row["block"]], "prediction": {"predicted_us": predicted,
                            "events": [{"name": "按八个 wave 的速率比例外推", "start_us": 0, "duration_us": predicted}]},
                            "actual": {"events": [{"name": "112 次循环减去 16 次循环的设备核体中位数",
                                                  "start_us": 0, "duration_us": measured, "details": details}],
                                       "details": details}})
    write_json(ROOT / f"build/operator_rounds/{ROUND}.json", {
        "round_id": ROUND, "device": "MetaX C550", "description":
        "同卡两套 MACA 运行时独立检验 1/2/4/8 wave 的 BSM 发射率。每个 CU 一个 CTA，每个 wave 连续 8 次独立 16B/lane 读。",
        "cases": records,
    })


if __name__ == "__main__":
    main()
