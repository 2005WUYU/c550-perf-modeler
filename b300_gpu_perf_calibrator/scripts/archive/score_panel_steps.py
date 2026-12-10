"""Predict partial-overlap panel waits from independent endpoint probes, then score holdouts."""
import argparse
from statistics import median
from score_diverse_operator_round import measured
from score_panel_residency import wave_waits
from source_operator_round import ROOT, fingerprint, read_json, timestamp, write_json

ROUND = "panel-step-98735"
EVIDENCE = ROOT / "build/operator_evidence"
PLAN = EVIDENCE / (ROUND + "-forecast.json")
RAW = EVIDENCE / (ROUND + "-raw.json.gz")


def forecast_steps():
    calibration = ROOT / "build/operator_rounds/panel-residency-98630.json"
    predictions = []
    for row in read_json(calibration)["paired_conditions"]:
        hot, cold = (row[m] for m in ("same_panel", "disjoint_panels"))
        for name, fraction in [("same_panel", 0), ("stride_1q", .25), ("stride_2q", .5),
                               ("stride_3q", .75), ("disjoint_panels", 1)]:
            linear = {k: hot[k] + fraction * (cold[k] - hot[k]) for k in ("body_us", "later_wait_cycles")}
            predictions.append({"name": name, "threads": row["threads"], "grid": row["grid"],
                                "novel_address_fraction_per_step": fraction, "proportional": linear,
                                "any_miss_wait_cycles": cold["later_wait_cycles"] if fraction else hot["later_wait_cycles"],
                                "expected_global_load_requests": row["grid"] * (row["threads"] // 64) * 8})
    write_json(PLAN, {"created_at": timestamp(), "archived_endpoint_sha256": fingerprint(calibration.read_bytes()),
                      "calibration": calibration.name, "predictions": predictions})


def score():
    forecast, raw = read_json(PLAN), read_json(RAW)
    observed = {(p["threads"], p["blocks"], name): v for p in raw["cases"] for name, v in p["variants"].items()}
    cases, errors = [], []
    for p in forecast["predictions"]:
        t, grid, name = p["threads"], p["grid"], p["name"]
        v = observed[t, grid, name]
        actual, clocks = measured(v), wave_waits(v["clock_runs"])
        sdk = v["pmu"]["sdk_counts"]
        wait = clocks["later_round_wait_cycles"]["median"]
        body = median(actual["samples_us"])
        pred = p["proportional"]
        message = (f'后七步等待，按新增地址比例预测 {pred["later_wait_cycles"]:g} 周期，'
                   f'按存在新地址即等待整面板预测 {p["any_miss_wait_cycles"]:g} 周期，实测 {wait:g} 周期。'
                   f'全局读请求预计 {p["expected_global_load_requests"]}，实测 {sdk.get("global_load_requests")}。')
        if 0 < p["novel_address_fraction_per_step"] < 1:
            errors.append((abs(pred["later_wait_cycles"] - wait), abs(p["any_miss_wait_cycles"] - wait)))
        actual["details"].update({"counters": sdk, "wave_clocks": clocks, "predictions": p,
                                  "checksum_matches_all_words": v["checksum_matches_all_words"],
                                  "unique_bytes": v["unique_source_bytes"], "median_body_us": body})
        cases.append({"case_id": f"{t}t-{grid}cta-{name}", "op": "跨面板步进", "shapes": [grid,8,t,4],
                      "dtype": "uint32", "actual": actual, "analysis": message,
                      "prediction": {"predicted_us": pred["body_us"], "policy": p,
                                     "events": [{"name": "按新增地址比例估计核体", "start_us": 0,
                                                 "duration_us": pred["body_us"]}]}})
    linear, miss = [sum(e[i] for e in errors)/len(errors) for i in (0,1)]
    note = (f'两组网格各测 25%、50%、75% 三种新地址比例。后七步等待的平均绝对误差，'
            f'按新增地址比例为 {linear:.1f} 周期，按有新地址即等待整面板为 {miss:.1f} 周期。')
    report = {"round_id": ROUND, "device": raw["device"], "description": note, "cases": cases,
              "notes": ["两个假设在本次采集前使用 98630 的两个端点计算。核体来自无时钟插桩的 Kineto；"
                        "等待取各 CTA 首 wave 的设备时钟，含跨 wave 就绪和 CTA 同步。", 
                        "每个条件使用同一编译件、同一首地址，开始前读过四倍 L2 容量的独立缓冲区。"],
              "evidence": {"raw":RAW.name,"raw_sha256":fingerprint(RAW.read_bytes()),"plan":PLAN.name,
                           "plan_sha256":fingerprint(PLAN.read_bytes()),"compiler":raw["compiled_sha256"]}}
    write_json(ROOT / "build/operator_rounds" / (ROUND + ".json"), report)
    journal = EVIDENCE / "iteration-journal.json"
    rows = read_json(journal)
    rows[ROUND] = note
    write_json(journal, rows)
    print(note)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    if parser.parse_args().action == "predict":
        forecast_steps()
    else:
        score()
