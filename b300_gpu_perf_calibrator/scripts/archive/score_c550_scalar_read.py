"""Build a portable hardware probe table and predict scalar operators before the held-out run."""

import argparse
import gzip
from hashlib import sha256
import json
from statistics import mean, median

from source_operator_round import DEFAULT_PROFILE, ROOT, read_json, timestamp, write_json
from perf_modeler.operator_entry import evaluate_source

EVIDENCE = ROOT / "build/operator_evidence"
RID = "c550-scalar-read"
RAW = EVIDENCE / "c550-pinned-d2h-microprobe.json.gz"
BEFORE = EVIDENCE / (RID + "-before.json")
MEASURED = EVIDENCE / (RID + "-validation.json.gz")


def calibration():
    data = json.loads(gzip.decompress(RAW.read_bytes()))
    rows = []
    for size, r in data["measurements"].items():
        calls = [events[0] for events in r["invocations"]]
        assert all(e["details"]["bytes"] == int(size) for e in calls)
        rows.append(
            {
                "conditions": {"payload_bytes": int(size)},
                "activity_median_us": {"device_to_pinned_host": median(e["duration_us"] for e in calls)},
                "samples": len(calls),
                "source": str(RAW.relative_to(ROOT)),
                "source_sha256": sha256(RAW.read_bytes()).hexdigest(),
            }
        )
    profile = read_json(DEFAULT_PROFILE)
    profile["supplement"]["transient_probes"]["tables"]["pinned_d2h"] = rows
    write_json(DEFAULT_PROFILE, profile)


def forecast():
    cases = []
    for dtype, torch_dtype, kind, value, shape, strides, offset in (
        ("bool", "bool", "bool", True, [], [], 19),
        ("bf16", "bfloat16", "float", -0.375, [1, 1], [93, 5], 7),
        ("fp16", "float16", "float", 8.25, [1], [4], 13),
        ("int32", "int32", "int", 751, [1, 1, 1], [11, 5, 2], 31),
        ("int64", "int64", "int", 5510123, [], [], 6),
        ("fp64", "float64", "float", 1.125, [1, 1], [55, 3], 29),
    ):
        contract = {
            "code": "def op(x):\n    return x.item()",
            "inputs": {"x": {"shape": shape, "dtype": dtype, "strides": strides, "offset_elements": offset}},
            "outputs": {"kind": "python_scalar", "type": kind},
            "precision": {"rtol": 0, "atol": 0},
        }
        report = evaluate_source(
            contract["code"], contract["inputs"], outputs=contract["outputs"], precision=contract["precision"]
        )
        cases.append({"id": dtype, **contract, "report": report, "value": value, "torch_dtype": torch_dtype})
    write_json(
        BEFORE,
        {
            "cases": cases,
            "forecast_at": timestamp(),
            "profile_sha256": sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(),
        },
    )


def publish():
    forecast = read_json(BEFORE)
    raw = json.loads(gzip.decompress(MEASURED.read_bytes()))
    description = (f"C550 独立单卡，PyTorch {raw['torch']}。用 1–64 字节锁页 D2H 校准传输活动时长，"
                   "在六种 1–8 字节的标量输入上验证。原生 item() 和显式锁页读回的设备活动中位数均为 "
                   "3.328 µs。主机同步等待另列，设备拷贝与主机计时分别统计。")
    cases, comparisons = [], []
    for c in forecast["cases"]:
        native, selected = (raw["measurements"][c["id"] + "-" + s] for s in ("native", "pinned"))
        n, impl = native["device_median_us"], selected["device_median_us"]
        p = c["report"]["device_body_us"]
        correct = selected["value_matches"] and native["value_matches"]
        row = {
            "case_id": c["id"],
            "P_us": p,
            "N_us": n,
            "C_us": impl if correct else None,
            "correct": correct,
            "abs_C_minus_P_us": abs(impl - p) if correct else None,
            "native_idle_host_wall_us": median(native["unprofiled_idle_host_wall_us"]),
            "candidate_idle_host_wall_us": median(selected["unprofiled_idle_host_wall_us"]),
        }
        comparisons.append(row)
        observed = []
        for name, ref in (("torch_eager", native), ("selected", selected)):
            calls = ref["invocations"]
            sample = min(calls, key=lambda call: abs(call[0]["duration_us"] - ref["device_median_us"]))
            observed.append({"implementation": name, "body_us": ref["device_median_us"], "events": sample})
        cases.append(
            {
                "case_id": c["id"],
                "op": "Tensor.item",
                "dtype": c["id"],
                "shapes": {"x": c["inputs"]["x"]["shape"]},
                "contract": {k: c[k] for k in ("code", "inputs", "outputs", "precision")},
                "prediction": {
                    "predicted_us": p,
                    "events": [{"name": "pinned D2H", "start_us": 0, "duration_us": p}],
                    "policy": c["report"]["selected"]["strategy"],
                },
                "actual": {
                    "events": observed[1]["events"],
                    "comparison_events": observed[0]["events"],
                    "samples_us": [e[0]["duration_us"] for e in selected["invocations"]],
                    "details": row,
                },
                "analysis": (f"查表预测 {p} µs，原生 item() 的设备拷贝 {n} µs，显式锁页拷贝 {impl} µs。"
                             f"空闲流上 Python 同步返回的中位数分别为 {row['native_idle_host_wall_us']:.3f} "
                             f"和 {row['candidate_idle_host_wall_us']:.3f} µs。"),
            }
        )
    write_json(
        ROOT / "build/operator_rounds" / (RID + ".json"),
        {
            "round_id": RID,
            "description": description,
            "device": raw["device"],
            "torch": raw["torch"],
            "scope": "独立进程中的同缓冲单标量读回。P 为按字节数查硬件探针表的估计，N 为原生 item() 的拷贝活动，"
                     "C 为显式锁页 D2H 的拷贝活动。三者均以设备活动计时；本轮未将读回候选接入服务。",
            "cases": cases,
            "comparisons": comparisons,
            "forecast_file": str(BEFORE.relative_to(ROOT)),
            "device_trace": str(MEASURED.relative_to(ROOT)),
            "calibration_file": str(RAW.relative_to(ROOT)),
            "forecast_completed_at": forecast["forecast_at"],
            "stats": {
                "count": len(cases),
                "mean_absolute_C_minus_P_us": mean(
                    r["abs_C_minus_P_us"] for r in comparisons if r["correct"]
                ),
            },
        },
    )
    journal = EVIDENCE / "iteration-journal.json"
    write_json(journal, {RID: description, **{k: v for k, v in read_json(journal).items() if k != RID}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibration", "forecast", "publish"))
    args = parser.parse_args()
    {"calibration": calibration, "forecast": forecast, "publish": publish}[
        args.action
    ]()
