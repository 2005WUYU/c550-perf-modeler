"""Adopt the independent wave-request probe into the operator hardware profile."""
import gzip
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perf_modeler.calibration.matrix_load_issue import matrix_load_issue_profile, resident_waves
from perf_modeler.schemas.profile_schema import HardwareProfile

RAW = ROOT / "build/operator_evidence/load-issue-79143-raw.json.gz"
PROFILE = ROOT / "profiles/c550_operator_profile.json"


def main():
    raw = json.loads(gzip.decompress(RAW.read_bytes()))
    profile = json.loads(PROFILE.read_text())
    q = profile["quota"]
    cases = []
    for row in raw["cases"]:
        short, long = row["trials"]["16"], row["trials"]["112"]
        counts = [t["pmu"]["sdk_counts"]["global_load_requests"] for t in (short, long)]
        path = "bsm" if row["engine"] == "bsm_direct" else "ldg"
        width = row["lane_bytes"]
        waves = resident_waves(row, q["cu_count"], q["wave_size"], q["shared_mem_per_cu_bytes"])
        rate = (counts[1] - counts[0]) / (long["median_us"] - short["median_us"])
        samples = [sum(e["duration_us"] for e in call) for call in long["invocations"]]
        events = long["invocations"][min(range(len(samples)), key=lambda i: abs(samples[i] - median(samples)))]
        details = dict(wave_requests_short_long=counts,
                       expected_wave_requests_short_long=[t["expected_wave_loads"] for t in (short, long)],
                       repeats=[16,112], delta_body_us=row["delta_device_us"], wave_requests_per_us=rate,
                       resident_waves_per_cu=waves, grid=row["grid"], block=row["block"],
                       samples_short_us=[sum(e["duration_us"] for e in call) for call in short["invocations"]],
                       counters=long["pmu"]["sdk_counts"])
        cases.append(dict(case_id=f'{path}-b{width}-grid{row["grid"]}', op="wave load issue / " + path,
                          dtype=f"{width} B/lane", shapes=[[row["grid"], row["block"]]],
                          actual=dict(events=events,samples_us=samples,details=details),
                          prediction=dict(events=[],policy="独立硬件标定，实测差分"),
                          analysis=f'每 wave 每次发一条读，位宽 {width} B/lane，差分速率 {rate:,.1f} requests/µs。'))
    profile["compute"]["matrix_load_issue"] = matrix_load_issue_profile(RAW, HardwareProfile.from_dict(profile).quota)
    profile["compute"]["matrix_load_issue"]["source"] = str(RAW.relative_to(ROOT))
    PROFILE.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n")
    result = dict(round_id="load-issue-79143", description="C550 热地址全局读发射率校准，工作集不超过 1 MiB", device=raw["device"],
                  notes=["每种位宽比较 16 次和 112 次循环。每个 wave 在每次循环发射八条独立读。"
                         "设备核时间取 9 次 Kineto 中位数，PMU 在同一核上独立采样。",
                         "普通 LDG 有 8 和 16 个驻留 wave/CU 两档。BSM 使用每 CTA 32 KiB 共享内存，两档 grid 均为最多 8 个驻留 wave/CU。",
                         "BSM 计时包含共享内存结果的读取。各档给出这项微探针实际持续达到的吞吐。"], cases=cases)
    (ROOT / "build/operator_rounds/load-issue-79143.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
