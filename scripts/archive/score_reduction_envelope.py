"""Replay independent FP32 row controls against their actual compiled geometry."""
import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean, median

from forecast_operator_choices import (PerfModelingPlatform, HardwareProfile, check_constraints_and_occupancy,
                                      evaluate_strategy_cost, extract_kernel_spec, read_tensor_function)
from perf_modeler.schemas.types import ExecutionMode
from source_operator_round import ROOT, fingerprint, read_json, write_json


def durations(runs):
    return [sum(activity["duration_us"] for activity in run) for run in runs]


def transfer(raw, profile):
    source = read_tensor_function("def f(x):\n    return x.mean(-1)")
    results = []
    for c in raw["cases"]:
        layout = {"shape": [raw["rows"], c["n"]], "dtype": "fp32", "strides": [c["stride"], 1],
                  "storage_offset_bytes": 4 * c["offset"]}
        spec = extract_kernel_spec(source, {"x": layout}, execution_mode=ExecutionMode.STREAM_AMORTIZED)
        result = PerfModelingPlatform(profile, equivalence_band_pct=float("inf"), top_k_limit=2500,
                                      price_independent_launches=True).evaluate_kernel(spec)
        owner = next(candidate for candidate in result.top_k_equivalent_cluster for st in candidate.stage_breakdowns
                     if st.wave_reduction and st.wave_reduction["rows_per_cta"] == raw["waves_per_cta"])
        dag = next(d for d in spec.candidate_dags if d.dag_id == owner.strategy.dag_id)
        for vec in (2, 4):
            cfg = replace(owner.strategy, vector_width_bytes=4*vec)
            feasible, _, reason, occupancy = check_constraints_and_occupancy(spec, dag, cfg, profile)
            if not feasible:
                raise ValueError(reason)
            forecast = evaluate_strategy_cost(spec, dag, cfg, occupancy, profile)[2][0].wave_reduction
            variant = c["variants"][f"unaligned-v{vec}"]
            actual = median(durations(variant["invocations"]))
            results.append({"contract": layout, "lane_vector_elements": vec, "waves_per_cta": raw["waves_per_cta"],
                            "physical_wave_reads": variant["pmu"]["sdk_counts"]["global_load_requests"],
                            "predicted_wave_reads": forecast["wave_load_requests"], "actual_us": actual,
                            "in_kernel_us": forecast["in_kernel_service_us"], "with_envelope_us": forecast["body_us"],
                            "service_only_error_pct": 100*(forecast["in_kernel_service_us"]/actual-1),
                            "with_envelope_error_pct": 100*(forecast["body_us"]/actual-1)})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("envelope", "independent", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    probe, independent = map(read_json, (args.envelope, args.independent))
    profile = HardwareProfile.load_json(str(ROOT / "profiles/c550_operator_profile.json"))
    summaries = []
    empty_samples = []
    for row in probe["cases"]:
        medians = {k: median(durations(runs)) for k, runs in row["invocations"].items()}
        empty_samples.extend(durations(row["invocations"]["empty"]))
        summaries.append({"waves_per_cta":row["waves"], "ctas":row["ctas"], "activity_medians_us":medians})
    empty_medians = [s["activity_medians_us"]["empty"] for s in summaries]
    price = median(empty_medians)
    checks = transfer(independent, profile)
    write_json(args.out, {"calibration": str(args.envelope), "calibration_sha256": fingerprint(args.envelope.read_bytes()),
                "compiler": str(args.envelope.with_name("reduction-envelope-98623-compiler.tgz")),
                "independent_raw": str(args.independent), "independent_sha256": fingerprint(args.independent.read_bytes()),
                "calibrated_empty_us": price, "empty_group_median_range_us": [min(empty_medians), max(empty_medians)],
                "empty_sample_range_us": [min(empty_samples), max(empty_samples)], "empty_sample_count": len(empty_samples),
                "calibration_geometries": summaries, "transfer_cases": checks,
                "matched_reads": sum(r["physical_wave_reads"] == r["predicted_wave_reads"] for r in checks),
                "independent_mape_without_envelope_pct": mean(abs(r["service_only_error_pct"]) for r in checks),
                "independent_mape_with_envelope_pct": mean(abs(r["with_envelope_error_pct"]) for r in checks),
                "scope": "Each of 10 previously captured row layouts has two explicit load widths. Geometry, strides, offset and output arithmetic are held to the capture. Only the empty activity was used to calibrate the native envelope."})


if __name__ == "__main__":
    main()
