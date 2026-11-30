"""Publish M-RoPE device timelines and the independent empty-activity revision."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from source_operator_round import ROOT, read_json, write_json

EVIDENCE = ROOT / "build/operator_evidence"
ROUNDS = ROOT / "build/operator_rounds"
FIRST = "vllm-mrope-98913"
REVISION = "vllm-activity-98914"


def typical(runs):
    sums = [sum(e["duration_us"] for e in es) for es in runs]
    return runs[min(range(len(runs)), key=lambda j: abs(sums[j] - median(sums)))]


def relative(path):
    return str(path.relative_to(ROOT))


def prediction_events(p):
    launches = p["launches"]
    groups = [r["stages"] for r in launches]
    if not groups:
        groups = [[s["stage_id"] for s in p["stages"]]]
    by_id = {s["stage_id"]: s for s in p["stages"]}
    dispatch = (p["P_stream"] - p["P_us"]) / len(groups)
    start = 0.0
    events = []
    for group in groups:
        stages = [by_id[k] for k in group]
        duration = sum(s["stage_total_us"] for s in stages) - dispatch
        events.append(
            {
                "name": " / ".join(s["stage_name"] for s in stages),
                "start_us": start,
                "duration_us": round(duration, 3),
                "details": {
                    "source_stages": group,
                    "empty_activity": [
                        s["native_activity_envelope"]
                        for s in stages
                        if s.get("native_activity_envelope")
                    ],
                },
            }
        )
        start += duration
    return events


def measured_case(plan, r, base=None):
    family = plan["family"]
    n = plan["tokens"]
    times = r["device_us"]
    primary = "selected" if "selected" in times else "native"
    primary_title = "实现的五次独立发射" if primary == "selected" else "vLLM 编译核"
    lanes = [
        dict(ev, lane_name=label)
        for key, label in (
            ("native", "vLLM 编译核"),
            ("one_pass_control", "单遍机制对照"),
        )
        if key != primary
        for ev in typical(r["traces"][key])
    ]
    policy = plan["strategy"]
    info = {
        "N_us": times["native"],
        "C_us": times.get("selected"),
        "one_pass_control_us": times["one_pass_control"],
        "P_us": plan["P_us"],
        "P_stream_us": plan["P_stream"],
        "materialized_launches": len(plan["launches"]),
        "numeric_ok": all(
            not o["outside_tolerance"]
            for measured in r["accuracy"].values()
            for o in measured
        ),
    }
    if base is not None:
        info["previous_P_us"] = base["P_us"]
    case_id = f"{family}-{n}-{r['positions']}"
    explanation = (
        f"源码预测分为 {len(plan['launches'])} 次发射。所选实现与原生设备轨迹交替采集。"
        if primary == "selected"
        else f"源码预测分为 {len(plan['launches'])} 次发射。原生和另写的单遍实现均执行一个核。"
        "单遍实现只用于检验同一线程复用旋转对输入，原选中策略的实测 C 留空。"
    )
    item = {
        "case_id": case_id,
        "op": family,
        "dtype": "bf16",
        "contract": plan["contract"],
        "shapes": {k: v["shape"] for k, v in plan["contract"]["inputs"].items()},
        "prediction": {
            "predicted_us": plan["P_us"],
            "policy": policy,
            "events": prediction_events(plan),
        },
        "actual": {
            "lane_name": primary_title,
            "events": typical(r["traces"][primary]),
            "comparison_events": lanes,
            "samples_us": r["samples_us"][primary],
            "details": {
                "计时": info,
                "数值": r["accuracy"],
                "PMU": r["counters"],
                "positions": r["positions"],
            },
        },
        "analysis": explanation,
    }
    return item, {
        "case_id": case_id,
        "family": family,
        "tokens": n,
        "positions": r["positions"],
        **info,
    }


def service_observations(path, cases):
    by_family_token = defaultdict(list)
    for w in read_json(path)["windows"]:
        for token, measurements in w["by_token"].items():
            for family, measure in (("select_angles", "angle"), ("rotate_key_query", "rotation")):
                by_family_token[family, int(token)].append({
                    "window": w["trace"].split("/")[0],
                    "rank": w["rank"],
                    "count": measurements["count"],
                    "median_us": measurements[measure + "_p50_us"],
                    "sum_us": measurements[measure + "_sum_us"],
                })
    for case in cases:
        details = case["actual"]["details"]
        if details.get("positions") == "text":
            family, token, _ = case["case_id"].rsplit("-", 2)
            details["原生服务逐卡设备活动"] = by_family_token.get((family, int(token)), [])


def publish(revision, links=None, clean_links=None):
    stem = REVISION if revision else FIRST
    plan_path = EVIDENCE / (
        REVISION + "-mrope-revision.json.gz" if revision else FIRST + "-plans.json.gz"
    )
    raw_path = EVIDENCE / (
        REVISION + "-mrope-raw.json.gz" if revision else FIRST + "-raw.json.gz"
    )
    planned = read_json(plan_path)
    plans = {(r["family"], r["tokens"]): r for r in planned["cases"]}
    before = {
        (r["family"], r["tokens"]): r
        for r in read_json(EVIDENCE / (FIRST + "-plans.json.gz"))["cases"]
    }
    rows = read_json(raw_path)["rows"]
    if revision:
        # Rotation's native and one-pass control are independent of the planner.
        # Keep their measured values in view alongside the revised prediction.
        original_rows = read_json(EVIDENCE / (FIRST + "-raw.json.gz"))["rows"]
        rows += [r for r in original_rows if r["family"] == "rotate_key_query"]
    cases = []
    table = []
    for r in rows:
        key = r["family"], r["tokens"]
        item, comp = measured_case(plans[key], r, before[key] if revision else None)
        cases.append(item)
        table.append(comp)
    original = [r for r in table if r["positions"] == "text"]
    stats = {}
    for family in ("select_angles", "rotate_key_query"):
        observations = [r for r in original if r["family"] == family]
        if observations:
            stats[family] = {
                "contracts": len(observations),
                "mean_abs_P_minus_N_us": mean(
                    abs(r["P_us"] - r["N_us"]) for r in observations
                ),
                "one_pass_faster_than_native": sum(
                    r["one_pass_control_us"] < r["N_us"] for r in observations
                ),
            }
            implemented = [r for r in observations if r["C_us"] is not None]
            if implemented:
                stats[family]["mean_abs_P_minus_C_us"] = mean(
                    abs(r["P_us"] - r["C_us"]) for r in implemented
                )
    note = (
        "C550 独立计算核体计入同硬件空核活动。角度表重新选参和实测；另有首次测量的乘积与差交叉特征。"
        if revision
        else "Qwen3-VL-30B-A3B 多模态 RoPE，恢复编译器的角度表索引以及 Q/K 旋转。计时为11次交替 Kineto 同流设备活动之和的中位数。"
    )
    out = {
        "round_id": stem,
        "description": note,
        "device": ".112 C550 GPU2",
        "forecast_completed_at": planned["completed"],
        "native_source": planned["native_source"],
        "forecast_file": relative(plan_path),
        "raw_file": relative(raw_path),
        "scope": "角度查表主要使用合成的文本同坐标分布，另外检验三个轴独立含负数的位置。编译源码示例的position行步幅2049。旋转数据与原生配对，P为设备活动累计，P_stream含独立发射。",
        "cases": cases,
        "contract_comparison": table,
        "summary": stats,
    }
    if revision:
        out["reused_rotation_observations"] = relative(EVIDENCE / (FIRST + "-raw.json.gz"))
    if links is not None:
        out["service_trace_evidence"] = relative(links)
    if clean_links is not None:
        out["native_service_trace_evidence"] = relative(clean_links)
        service_observations(clean_links, cases)
        out["scope"] += "服务窗给出默认 Worker 实际设备时长，独立对照重放 rank0 的原生编译分块。"
    if revision:
        hp = EVIDENCE / (REVISION + "-holdout-plans.json.gz")
        hr = EVIDENCE / (REVISION + "-holdout-raw.json.gz")
        holdouts = []
        for fore, r in zip(read_json(hp)["cases"], read_json(hr)["rows"], strict=True):
            old = fore["without_accounting"]["device_body_us"]
            sel = fore["with_accounting"]
            new = sel["device_body_us"]
            x = r["device_us"]["selected"]
            shapes = r["shape"]
            cid = "feature-cross-" + "x".join(map(str, shapes))
            holdouts.append(
                {
                    "case_id": cid,
                    "shape": shapes,
                    "previous_P_us": old,
                    "P_us": new,
                    "C_us": x,
                    "torch_eager_us": r["device_us"]["pytorch_eager"],
                    "different": r["different"],
                }
            )
            cases.append(
                {
                    "case_id": cid,
                    "op": "feature_cross",
                    "dtype": "fp32",
                    "contract": fore["contract"],
                    "shapes": {"x": shapes},
                    "prediction": {
                        "predicted_us": new,
                        "policy": sel["strategy"],
                        "events": [
                            {
                                "name": "乘积、差、拼接一次发射",
                                "start_us": 0,
                                "duration_us": new,
                            }
                        ],
                    },
                    "actual": {
                        "events": typical(r["traces"]["selected"]),
                        "comparison_events": [
                            dict(e, lane_name="PyTorch eager")
                            for e in typical(r["traces"]["pytorch_eager"])
                        ],
                        "samples_us": r["samples_us"]["selected"],
                        "details": {
                            "PMU": r["counters"],
                            "旧预测": old,
                            "新预测": new,
                            "不同元素": r["different"],
                        },
                    },
                    "analysis": "同一推荐特征向量切半，逐对计算乘积与差，然后拼接输出。按事前选择的寄存器及 shared 路径实现。",
                }
            )
        out.update(
            holdout=holdouts,
            holdout_forecast_file=relative(hp),
            holdout_raw_file=relative(hr),
        )
        out["summary"]["holdout_mae_before"] = mean(
            abs(x["previous_P_us"] - x["C_us"]) for x in holdouts
        )
        out["summary"]["holdout_mae_after"] = mean(
            abs(x["P_us"] - x["C_us"]) for x in holdouts
        )
    write_json(ROUNDS / (stem + ".json"), out)
    journal = EVIDENCE / "iteration-journal.json"
    write_json(
        journal,
        {stem: note, **{k: v for k, v in read_json(journal).items() if k != stem}},
    )
    print(stem, len(cases), stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", action="store_true")
    parser.add_argument("--trace-links", type=Path)
    parser.add_argument("--clean-trace-links", type=Path)
    args = parser.parse_args()
    publish(
        args.revision,
        args.trace_links.resolve() if args.trace_links else None,
        args.clean_trace_links.resolve() if args.clean_trace_links else None,
    )
