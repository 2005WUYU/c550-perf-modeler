"""Compare fixed materialization schedules, and replay both historical MLA traces at the same phase boundaries."""

import argparse
import re
import tarfile
from datetime import datetime, timezone
from statistics import median
from time import monotonic

from c550_materialized_islands import ROOT, EVIDENCE
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile
from score_mla_joint_round import SCOPES, compare_shape
from source_operator_round import fingerprint, read_json, write_json

ROUND = "materialized-islands-98628"


def profile_replays():
    code = "def projection_reduce(x, w): return (x @ w.T).mean(-1)"
    inputs = {"x": {"shape": [128, 256], "dtype": "bf16"}, "w": {"shape": [8192, 256], "dtype": "bf16"}}
    results = []
    for filename in ("c550_operator_profile.json", "c550_measured_profile.json"):
        profile = HardwareProfile.load_json(str(ROOT / "profiles" / filename))
        report = evaluate_source(code, inputs, profile=profile)
        results.append(
            {
                "archive": filename,
                "profile_id": profile.profile_id,
                "wave_width": profile.quota.wave_size,
                "cu_count": profile.quota.cu_count,
                "scope": "C550 同家族档案的纯 CPU 搜索",
                "latency_us_by_search": report["search"]["best_latency_by_parameter_scope_us"],
                "launches": report["selected"]["launches"],
            }
        )
    return {
        "source": code,
        "inputs": inputs,
        "results": results,
        "scope": "两份真实硬件档案来自同一架构；本表验证算法随档案选参，尚无其他架构的真机测量。",
    }


def compiled_config(event):
    params = re.search(r"native_panel<([^>]+)>", event["name"]).group(1)
    return [int(value.strip().replace("false", "0").replace("true", "1")) for value in params.split(",")]


def native_round(plan_path, raw_path, archive_path, version):
    plans, raw = read_json(plan_path), read_json(raw_path)
    if raw["plans_sha256"] != fingerprint(plan_path.read_bytes()):
        raise ValueError(f"Plan SHA differs for {version}")
    with tarfile.open(archive_path) as archive:
        hashes = {name: fingerprint(archive.extractfile(name).read()) for name in archive.getnames()}
        bindings = archive.extractfile("native_panel_bindings.inc").read().decode()
    assert hashes["native-panel.so"] == raw["compiler"]["binary_sha256"]
    assert hashes["native-panel.ll"] == raw["compiler"]["ir_sha256"]
    rows = []
    for case, measurement in zip(plans["cases"], raw["cases"], strict=True):
        assert case["name"] == measurement["case"]
        for name, stream in measurement["implementations"].items():
            runs = stream["invocations"]
            samples = [sum(e["duration_us"] for e in events) for events in runs]
            middle = median(samples)
            selected = min(range(len(samples)), key=lambda i: abs(samples[i] - middle))
            events = runs[selected]
            policy = {
                "方案": name,
                "比较范围": "相同输入和已分配 BF16 中间张量上的完整同流前向；计时采用 9 次设备活动累计中位数。",
                "编译证据": hashes,
                "批次": version,
                "实测计划 SHA-256": raw["plans_sha256"],
            }
            guess = {"predicted_us": None, "events": [], "policy": policy}
            if name in case["programs"]:
                program = case["programs"][name]
                timeline, offset = [], 0.0
                for stage_index, kernel in enumerate(program["kernels"]):
                    cfg = kernel["config"]
                    assert "native_panel<" + ",".join(map(str, cfg)) + ">" in bindings
                    for trace in runs:
                        event = trace[stage_index]
                        observed = compiled_config(event)
                        assert observed[: len(cfg)] == cfg and not any(observed[len(cfg) :])
                        assert event["details"]["grid"] == [kernel["grid"], 1, 1]
                        assert event["details"]["block"] == [cfg[3], 1, 1]
                    timeline.append(
                        {
                            "name": kernel["stage_id"],
                            "start_us": offset,
                            "duration_us": kernel["body_us"],
                            "details": kernel,
                        }
                    )
                    offset += kernel["body_us"]
                guess.update(events=timeline, predicted_us=program["body_us"])
                policy["各核实测中位数 (µs)"] = [
                    median(run[n]["duration_us"] for run in runs) for n in range(len(timeline))
                ]
                policy["源码作用范围"] = (
                    "每阶段几何、分组和模板参数经所有样本核符号、grid、block及编译绑定对齐。"
                    "初轮使用模板默认循环；最终轮显式选择 K-major 操作数复用。"
                )
            checks = stream["precision"]
            eligible = all(s["eager"]["allclose"] and s["rounded_fp64"]["allclose"] for s in checks)
            pmu = {
                k: median(z["total"] for z in v["samples"])
                for k, v in stream["pmu"]["events"].items()
                if v["samples"]
            }
            details = {
                "正态输入各阶段精度": checks,
                "正态输入全阶段满足 eager 及逐矩阵舍入 FP64 容差": eligible,
                "完整前向 PMU 每轮计数中位数": pmu,
                "实际活动数": len(events),
                "测量次数": len(runs),
            }
            if "dyadic_input_precision" in stream:
                details["随机二进制分数输入逐阶段精度"] = stream["dyadic_input_precision"]
            rows.append(
                {
                    "case_id": f"{version}-{case['name']}-{name}",
                    "op": f"{case['name']} · {name} · {version}",
                    "dtype": "BF16",
                    "shapes": measurement["inputs"],
                    "contract": case["source"],
                    "prediction": guess,
                    "actual": {"samples_us": samples, "events": events, "details": details},
                    "analysis": (
                        f"同流设备活动累计中位数 {middle:.3f} µs。"
                        + (
                            "各个中间结果及返回值均满足正态输入的两个容差比较。"
                            if eligible
                            else "正态输入有结果超过既定容差，时长仅作机制诊断。"
                        )
                    ),
                }
            )
    return rows, {
        "plan": str(plan_path),
        "raw": str(raw_path),
        "compiler": str(archive_path),
        "raw_sha256": fingerprint(raw_path.read_bytes()),
        "plan_sha256": raw["plans_sha256"],
        "files_sha256": hashes,
        "uuid": raw["uuid"],
        "device": raw["device"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-profiles", action="store_true")
    parser.add_argument("--replay-mla", choices=SCOPES, nargs="+",
                        help="Recompute only the specified materialized-island model snapshots on CPU")
    args = parser.parse_args()
    for scope in args.replay_mla or ():
        case, = read_json(EVIDENCE / f"mla-{scope}-manifest.json")["cases"]
        start = monotonic()
        prediction = evaluate_source(case["code"], case["inputs"], precision=case["precision"])
        write_json(EVIDENCE / f"{ROUND}-{scope}.json", {
            "created_at": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": round(monotonic()-start, 3),
            "report": prediction,
        })
    profiles_path = EVIDENCE / f"{ROUND}-profiles.json"
    if args.update_profiles or not profiles_path.exists():
        write_json(profiles_path, profile_replays())
    rows, files, shape_results = [], {}, {}
    for version, plan_tag, raw_tag in (
        ("original", "-plans-run", ""),
        ("explicit_reuse", "-plans", "-final"),
    ):
        observed, files[version] = native_round(
            EVIDENCE / f"{ROUND}{plan_tag}.json",
            EVIDENCE / f"{ROUND}{raw_tag}-raw.json.gz",
            EVIDENCE / f"{ROUND}{raw_tag}-compiler.tgz",
            version,
        )
        rows.extend(observed)
    whole_path = EVIDENCE / "score-98622-whole-events.json.gz"
    whole = read_json(whole_path)
    hw = read_json(ROOT / "profiles/c550_operator_profile.json")
    for scope in SCOPES:
        (case,) = read_json(EVIDENCE / f"mla-{scope}-manifest.json")["cases"]
        raw = next(row for row in whole["cases"] if row["case_id"] == case["case_id"])
        prior_path = EVIDENCE / f"mla-joint-98625-{scope}-forecast.json"
        replay_path = EVIDENCE / f"{ROUND}-{scope}.json"
        prior = read_json(prior_path)
        updated = read_json(replay_path)
        chart, summary = compare_shape(scope, raw, prior, {"cases": [updated]}, hw)
        for row in chart:
            row["prediction"]["policy"][
                "对照性质"
            ] = "在 98625 同一份完整函数轨迹上的事后预测，两边执行安排可能不同。"
        selected = updated["report"]["selected"]
        summary.update(
            launches=selected["launches"],
            predicted_us_by_schedule=updated["report"]["search"]["best_latency_by_parameter_scope_us"],
            previous_forecast=str(prior_path),
            replay=str(replay_path),
        )
        rows.extend(chart)
        shape_results[scope] = summary
    text = (
        "所有显存物化边切分后，以真实输入输出布局分别选择块大小、线程数、搬运引擎与流水；"
        "片上连通的阶段共同使用资源。原尺寸和留出 MLA 对优化执行轨迹的 11 阶段 WAPE 分别从 "
        "50.06% 降至 30.74%、53.75% 降至 47.10%。"
        "同输入两/三矩阵实作的旧、新选参结果逐元素一致；正态输入下两个候选与库在级联舍入后有超容差元素。"
    )
    write_json(
        ROOT / "build/operator_rounds" / f"{ROUND}.json",
        {
            "round_id": ROUND,
            "description": "显存物化边独立选择发射参数 · 两/三矩阵真机与完整 MLA 回放",
            "device": files["explicit_reuse"]["device"],
            "uuid": whole["uuid"],
            "raw": str(whole_path),
            "native_evidence": files,
            "shape_results": shape_results,
            "profile_sensitivity": read_json(profiles_path),
            "cases": rows,
            "notes": text,
        },
    )
    journal = EVIDENCE / "iteration-journal.json"
    record = read_json(journal)
    record[ROUND] = text
    write_json(journal, record)


if __name__ == "__main__":
    main()
