"""Compare geometric MMA write predictions with independent C550 store counters."""
import argparse
from pathlib import Path
from statistics import median
from source_operator_round import read_json, write_json
from perf_modeler.core.matrix_output import tile_store_requests


def compare(plan, raw, calibration):
    rows = []
    for case, sample in zip(plan["cases"], raw["cases"], strict=True):
        m, n, _ = case["dims"]
        tm, tn, _ = case["programs"]["scalar"][:3]
        scalar = packed = tail = 0
        for y in range(0, m, tm):
            for x in range(0, n, tn):
                a, b, c = tile_store_requests(min(tm, m-y), min(tn, n-x), 16, 16, 4, 4)
                scalar += a
                packed += b
                tail += c
        counts = {"scalar": scalar, "packed": packed + tail}
        details = {"predicted_wave_stores":counts, "packed_requests_by_lane_bytes":{"8":packed,"2":tail}}
        for name, capture in sample["measurements"].items():
            calls = capture["invocations"]
            times = [sum(e["duration_us"] for e in call) for call in calls]
            p50 = median(times)
            center = min(range(len(times)), key=lambda i: abs(times[i]-p50))
            pmu = capture["hot_pmu"]
            details[name] = {"pmu_counts":pmu["sdk_counts"],"issues":pmu["issues"],"p50_us":p50,
                             "sample_us":times,"trace":calls[center],"checks":capture["checks"]}
        rows.append({"case_id":case["case_id"],"op":"F.linear · scalar / packed store","dtype":"bf16",
                     "shapes":case["dims"],"prediction":{"predicted_us":case["predicted_us"],"policy":case["strategy"],
                                                         "events":[{"name":"原策略设备预测","start_us":0,"duration_us":case["predicted_us"]}]},
                     "actual":{"events":details["scalar"]["trace"],"details":details},
                     "analysis":f'标量写预测 {scalar}，实测 {details["scalar"]["pmu_counts"].get("global_store_requests")}；'
                                f'打包写预测 {packed+tail}，实测 {details["packed"]["pmu_counts"].get("global_store_requests")}。'})
    probe_rows = []
    for case in calibration["cases"]:
        short, long = case["trials"]["16"], case["trials"]["112"]
        delta = long["median_us"] - short["median_us"]
        step = long["expected_requests"] - short["expected_requests"]
        probe_rows.append({"lane_bytes":case["lane_bytes"],"waves":case["resident_waves"],
                           "requests_per_us":step/delta, "delta_kernel_us":delta,
                           "expected_counts":[short["expected_requests"],long["expected_requests"]],
                           "pmu_counts":[short["pmu"]["sdk_counts"]["global_store_requests"],
                                         long["pmu"]["sdk_counts"]["global_store_requests"]]})
    return {"round_id":"gemm-store-issue-98910","device":raw["device"],"description":
            "六个独立形状，保留同一 MMA 内循环。按输出片段的 wave 地址分别推导标量写、两次 shuffle 后的打包写，"
            "对照 MCPTI；另用 2/8 字节、1/2/4/8 wave/CU 独立热写探针计价。",
            "calibration":probe_rows,"cases":rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan","capture","calibration","output"):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    write_json(args.output, compare(read_json(args.plan),read_json(args.capture),read_json(args.calibration)))
