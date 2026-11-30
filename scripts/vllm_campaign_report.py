"""Assemble per-contract comparisons and independent stream replays for the C550 vLLM run."""

from collections import Counter, defaultdict
from datetime import datetime
import re
from statistics import mean, median

from source_operator_round import ROOT, read_json, write_json
from vllm_compare_services import compare, grade, responses
from vllm_replay_regions import mrope_key, attention_key

EVIDENCE = ROOT / "build/operator_evidence"
ROUNDS = ROOT / "build/operator_rounds"
CAMPAIGN = "vllm-moe-98901"
ROUND = "vllm-moe-service-98901"
MICRO = [
    "vllm-rms-capture-98905",
    "vllm-fused-rms-98906",
    "vllm-rms-marked-98910",
    "vllm-fused-rms-marked-98911",
    "vllm-expert-epilogues-98908",
]
GEMMS = ["vllm-moe-gemm-98901", "vllm-moe-marked-gemm-98901"]
KV_PAIR = "vllm-kv-pair-98920"


def relative(p):
    return str(p.relative_to(ROOT))


def predicted_timeline(forecast, body_us, op):
    """Only draw stage times when they sum to the predicted device body."""
    selected = forecast.get("selected") or {}
    stages = selected.get("stages", [])
    if body_us is None:
        return []
    timings = [s["stage_total_us"] - s["launch_sync_us"] for s in stages]
    if stages and all(us >= 0 for us in timings) and abs(sum(timings) - body_us) <= 0.001 * len(stages):
        elapsed, events = 0.0, []
        for s, us in zip(stages, timings):
            details = {
                k: s[k]
                for k in (
                    "hbm_bytes",
                    "l2_bytes",
                    "smem_bytes",
                    "logical_flops",
                    "comm_protocol",
                    "comp_net_us",
                    "mem_net_us",
                    "comm_net_us",
                    "grid_blocks",
                )
                if s.get(k) is not None
            }
            events.append(
                {
                    "name": s["stage_name"],
                    "start_us": round(elapsed, 3),
                    "duration_us": round(us, 3),
                    "details": details,
                }
            )
            elapsed += us
        return events
    return [
        {
            "name": selected.get("dag", op),
            "start_us": 0,
            "duration_us": body_us,
            "details": {"计时范围": forecast.get("body_scope", "所选策略设备核体")},
        }
    ]


def capture_catalog():
    records = {}
    for name in ("marked-kineto", "eager-kineto"):
        for file in (EVIDENCE / f"{CAMPAIGN}-{name}").rglob("contracts-*.json.gz"):
            s = read_json(file)
            records.update((k, (s["rank"], v)) for k, v in s["contracts"].items())
    return records


def measurements():
    rows = {}
    for name in MICRO:
        d = read_json(ROUNDS / (name + ".json"))
        cases = {c["case_id"]: c for c in d["cases"]}
        for r in d["contract_comparison"]:
            k = r["case_id"]
            rows[k] = (r["N_us"], r["C_us"], r["P_us"], r["numeric_ok"], True, None, cases[k], name)
    for name in GEMMS:
        cases = {c["case_id"]: c for c in read_json(ROUNDS / (name + ".json"))["cases"]}
        for r in read_json(EVIDENCE / (name + "-comparison.json"))["cases"]:
            k = r["id"]
            rows[k] = (
                r["native_us"],
                r["candidate_us"],
                r["predicted_us"],
                r["torch_defaults"]["candidate_vs_fp64"]["matches"],
                r["matches_strategy"],
                r["torch_defaults"]["native_vs_fp64"]["matches"],
                cases[k],
                name,
            )
    return rows


def service_pairs():
    comparisons = []
    for left, right in (
        ("baseline", "candidate"),
        ("native-repeat", "combined"),
        ("native-warm", "combined-warm"),
        ("baseline", "native-repeat"),
        ("native-repeat", "native-warm"),
        ("native-warm", "kv"),
    ):
        paths = [EVIDENCE / f"{CAMPAIGN}-{arm}-responses.jsonl.gz" for arm in (left, right)]
        if all(p.is_file() for p in paths):
            result = compare(*(responses(p) for p in paths))
            counts = result["counts"]
            delay = result["identical_text_paired_latency"]
            comparisons.append(
                {
                    "left": left,
                    "right": right,
                    "pairs": counts["complete_pairs"],
                    "identical": counts["identical_text"],
                    **graded_pair_counts(result),
                    "ttft_ms": delay["ttft_ms"]["median_candidate_minus_native_ms"],
                    "tpot_ms": delay["tpot_ms"]["median_candidate_minus_native_ms"],
                }
            )
            reference = "native" if left == "baseline" else left
            write_json(EVIDENCE / f"{CAMPAIGN}-{right}-vs-{reference}.json", result)
    return comparisons


def graded_pair_counts(result):
    numeric, strict = (result["grading"][rule] for rule in ("numeric", "strict"))
    return {
        "answer": numeric["same_answer"],
        "left_wins": len(numeric["correct_native_only"]),
        "right_wins": len(numeric["correct_candidate_only"]),
        "strict_answer": strict["same_answer"],
        "strict_left_wins": len(strict["correct_native_only"]),
        "strict_right_wins": len(strict["correct_candidate_only"]),
    }


def deployed_families(path=None):
    if path is None:
        path = EVIDENCE / f"{CAMPAIGN}-combined-realized.json.gz"
    if not path.is_file():
        return []
    data = read_json(path)
    summary = []
    for window, run in data["windows"].items():
        groups = defaultdict(list)
        for row in run["matched_replacements"]:
            event = dict(zip(data["columns"], row))
            groups[event["role"]].append(event)
        for family, events in sorted(groups.items()):
            native = [s["native_us"] for s in events]
            body = [s["candidate_kernel_us"] for s in events]
            copies = [s["following_d2d_us"] for s in events]
            changed = [x + y for x, y in zip(body, copies)]
            summary.append(
                {
                    "window": window,
                    "family": family,
                    "calls": len(events),
                    "unchanged_geometry": sum(s["unchanged_geometry_identical"] for s in events),
                    "native": median(native),
                    "body": median(body),
                    "copy": median(copies),
                    "realized": median(changed),
                    "faster": sum(c < n for c, n in zip(changed, native)),
                }
            )
    return summary


def kv_window_examples(realized):
    data = read_json(realized)
    cases = []
    for window, observations in data["windows"].items():
        pairs = [dict(zip(data["columns"], row)) for row in observations["matched_replacements"]]
        writes = [p for p in pairs if p["role"] == "selected_kv"]
        if not writes:
            continue
        samples = [p["native_us"] for p in writes]
        typical = median(samples)
        event = min(writes, key=lambda p: abs(p["native_us"] - typical))
        actual = {
            "lane_name": "原生服务", "samples_us": samples,
            "events": [{"name": "分页 KV 写回", "start_us": 0, "duration_us": event["native_us"]}],
            "comparison_events": [{"name": "所选 KV 写回实现", "lane_name": "替换服务",
                                   "start_us": 0, "duration_us": event["candidate_kernel_us"]}],
            "details": {"原生时间戳与替换时间戳、启动位置及同段几何": event, "已配对次数": len(writes)},
        }
        cases.append({"case_id": window.replace("/", "-") + "-kv", "op": "分页 KV 写回 · " + window,
                      "dtype": "bf16", "prediction": {"predicted_us": None, "events": [], "policy": {}},
                      "actual": actual, "analysis": "取最接近该 rank 原生中位数的已配对 KV 写回。两次服务在图段内的同一位置启动。"})
    return cases


def kv_endpoint_pair(folder, suffix, label, sources):
    arms = ("native", "kv")
    labels = {"native": ".110 原生 · " + label, "kv": ".110 仅 KV 写回 · " + label}
    scores = {a: folder / f"{a}{suffix}-responses.jsonl.gz" for a in arms}
    summaries = {a: folder / f"{a}{suffix}.json" for a in arms}
    if not all(path.is_file() for path in (*scores.values(), *summaries.values())):
        return None
    raw = {a: responses(scores[a]) for a in arms}
    runs = []
    for arm in arms:
        summary = read_json(summaries[arm])
        rows = [row for row in raw[arm].values() if "output" in row]
        grades = [grade(row) for row in rows]
        tokens = sum(row["completion_tokens"] for row in rows)
        run = dict(summary, label=labels[arm], correct=sum(r["strict_correct"] for r in grades),
                   formatted_correct=sum(r["numeric_correct"] for r in grades), completed=len(rows),
                   output_tokens=tokens, output_tokens_per_s=tokens / summary["wall_s"],
                   length_stops=sum(row["finish_reason"] == "length" for row in rows))
        for metric in ("ttft_ms", "tpot_ms"):
            values = [r[metric] for r in rows if r[metric] is not None]
            run[metric + "_p50"] = median(values) if values else None
        runs.append(run)
        sources[labels[arm] + " 250 题原始回答"] = relative(scores[arm])
        sources[labels[arm] + " 无 profiler 服务计时"] = relative(summaries[arm])
    result = compare(raw["native"], raw["kv"], include_questions=True)
    counts = result["counts"]
    delay = result["identical_text_paired_latency"]
    comparison = {
        "left": labels["native"], "right": labels["kv"],
        "pairs": counts["complete_pairs"], "identical": counts["identical_text"],
        **graded_pair_counts(result),
        "ttft_ms": delay["ttft_ms"]["median_candidate_minus_native_ms"],
        "tpot_ms": delay["tpot_ms"]["median_candidate_minus_native_ms"],
    }
    for key in ("model", "dataset_sha256", "temperature", "concurrency", "max_tokens", "cache_salt"):
        if runs[0].get(key) != runs[1].get(key):
            sources[f"{label} {key} 两臂设置"] = {r["label"]: r.get(key) for r in runs}
    return runs, comparison, result["questions"]


def publish_kv_pair(attachments):
    """Publish the independent .110 pair, keeping both service clocks local to each run."""
    folder = EVIDENCE / KV_PAIR
    realized = EVIDENCE / f"{KV_PAIR}-realized.json.gz"
    if not realized.is_file():
        return
    sources = {}
    first = kv_endpoint_pair(folder, "", "首遍", sources)
    if first is None:
        return
    runs, comparison, questions = first
    comparisons = [comparison]
    warm = kv_endpoint_pair(folder, "-warm", "同进程热态", sources)
    if warm:
        runs.extend(warm[0])
        comparisons.append(warm[1])
        for path in sorted(folder.glob("*-primer*")):
            if path.name.endswith((".json", ".jsonl.gz")):
                sources[path.name + " 同进程完整预热"] = relative(path)

    traces = {}
    for arm in ("native", "kv"):
        for trace in sorted((folder / "windows" / (arm + "-b4")).glob("*_rank*.pt.trace.json.gz")):
            rank = int(trace.name.split("_rank", 1)[1].split(".", 1)[0])
            traces.setdefault(str(rank), {})[arm] = relative(trace)
            sources[f".110 {arm} B4 rank {rank} 原始 Kineto"] = relative(trace)
    sources["两次采集按图段与核序配对的原始时间戳"] = relative(realized)
    for name, label in ((folder / "device-check.log", "参与测试的设备"),
                        (folder / "manifest.json", "机器、镜像与部署源码校验值"),
                        (folder / "pair-autotune-seed.json", "从原生缓存复用的调优键与内容散列"),
                        (folder / "pair-autotune.json", "编译分块与 autotune 对照"),
                        (EVIDENCE / f"{KV_PAIR}-paired-250.json", "完整题集配对统计"),
                        (EVIDENCE / f"{KV_PAIR}-service.json", "两次服务核符号与实际替换次数"),
                        (EVIDENCE / f"{KV_PAIR}-warm-paired-250.json", "热态正式 250 题配对"),
                        (EVIDENCE / f"{KV_PAIR}-planner-times.json", "各 rank 首次规划 CPU 时间"),
                        (folder / "warm-autotune.json", "热态两次服务的调优配置")):
        if name.is_file():
            sources[label] = relative(name)
    for path in sorted(folder.glob("*-controls.jsonl")):
        sources[path.stem + " 两道预热的服务回答"] = relative(path)
    manifest = folder / "manifest.json"
    if manifest.is_file():
        environment = read_json(manifest)
        sources["C550 物理卡与 PCI"] = list(zip(environment["physical_devices"], environment["pci_addresses"]))
        sources["镜像内容 ID"] = environment["image_id"]
    planner_path = EVIDENCE / f"{KV_PAIR}-planner-times.json"
    planner_phases = []
    if planner_path.is_file():
        planner = read_json(planner_path)
        for phase, title in (
            ("first_kv", "仅 KV · 首遍正式题集"), ("native_primer", "原生 · 全题集预热"),
            ("kv_primer", "仅 KV · 全题集预热"), ("native_warm", "原生 · 热态正式题集"),
            ("kv_warm", "仅 KV · 热态正式题集"),
        ):
            if phase in planner:
                planner_phases.append({"phase": title, "ranks": planner[phase]["ranks"]})
    write_json(ROUNDS / (KV_PAIR + ".json"), {
        "round_id": KV_PAIR, "device": ".110 C550 · GPU 1/2 · TP2",
        "service_host": {"node": ".110", "physical_devices": [1, 2], "pci_devices": ["3a:00.0", "4d:00.0"]},
        "description": "同节点双卡服务对照。250 题测服务表现，固定 B4 窗口逐核比较原生 KV 写回和替换实现。",
        "service_reference": {
            "baseline": "Qwen3-VL-30B-A3B-Instruct，BF16，vLLM-MetaX 0.29.0。两臂使用 .110 同一对 C550、相同预热题和独立编译缓存。",
            "endpoint": (f"MGSM-Rev2 中文题集，并发 {runs[0]['concurrency']}，temperature={runs[0]['temperature']}。"
                         "正式题集关闭 profiler，B4 另行采集。" +
                         ("热态两臂都先在各自同一进程完成 250 题预热，再换独立前缀缓存命名空间计时。"
                          if warm else "")),
        },
        "service_runs": runs, "service_answer_pairs": comparisons,
        "service_question_results": questions, "service_evidence": sources,
        "service_warm_question_results": warm[2] if warm else [],
        "service_planner_phases": planner_phases,
        "service_realized_families": deployed_families(realized),
        "service_raw_traces": {"windows": traces, "realized": relative(realized)},
        "cases": kv_window_examples(realized),
    })
    attachments[".110 双卡原生与仅 KV 写回的 250 题和 B4 逐核对照"] = "?round=" + KV_PAIR


def source_coverage(attachments):
    closure = EVIDENCE / f"{CAMPAIGN}-closure-forecasts.json.gz"
    if not closure.is_file():
        return
    catalog = read_json(closure)["forecasts"]
    for suffix in ("wrapper-forecasts", "cache-child-forecasts"):
        path = EVIDENCE / f"{CAMPAIGN}-{suffix}.json.gz"
        if path.is_file():
            for key, row in read_json(path)["forecasts"].items():
                if key in catalog and catalog[key]["status"] == "unmodeled":
                    if row.get("device_body_us") is not None or row.get("reason"):
                        catalog[key] = row
    outcomes = Counter()
    for item in catalog.values():
        op, status = item["op"], item["status"]
        detail = item.get("reason")
        if status == "unmodeled" and op == "vllm::unified_attention_with_output":
            detail = "完整服务契约需要每次调用的实际序列长度与查询偏移。可重建的单请求见分页轮次。"
        outcomes[op, status, detail or ""] += 1
    path = EVIDENCE / f"{CAMPAIGN}-source-coverage.json"
    write_json(path, {"scope": "捕图、执行与采样诊断的不同 I/O 契约数。纯视图可有零设备时间。"
                               "同一计算在外层和子调用均可出现，原生设备时间分母以独占轨迹归属为准。",
                      "contracts": len(catalog), "by_status": Counter(row["status"] for row in catalog.values()),
                      "operators": [{"op": k[0], "status": k[1], "reason": k[2], "contracts": v}
                                    for k, v in outcomes.most_common()]})
    attachments["全部采集的输入输出契约与源码转换覆盖"] = relative(path)
    attachments["全部契约的原始转换结果"] = relative(closure)


def publish_cache_child(windows, attachments):
    path = EVIDENCE / f"{CAMPAIGN}-cache-child-forecasts.json.gz"
    if not path.is_file():
        return
    data = read_json(path)
    ids = defaultdict(list)
    for key, row in data["forecasts"].items():
        if row.get("kernel_spec_id"):
            ids[row["kernel_spec_id"]].append(key)
    cases = []
    for plan_id, keys in ids.items():
        plan = data["plans"][plan_id]
        entry = data["forecasts"][keys[0]]
        sources = entry["contract"]["inputs"]
        captures = [w["signatures"][k] for w in windows.values() for k in keys if k in w["signatures"]]
        durations = [value for cap in captures for value in cap["native_samples_us"]]
        actual = {"events": captures[0]["first_sample"] if captures else [], "samples_us": durations,
                  "details": {"相同物理计划的签名": len(keys), "干净服务窗口可归属次数": len(durations),
                              "原始 dispatcher 输入输出": entry["native_contract"]}}
        cases.append({"case_id": plan_id, "op": entry["op"], "contract": entry["contract"], "dtype": "bf16",
                      "shapes": {k: v["shape"] for k, v in sources.items()},
                      "prediction": {"predicted_us": plan["device_body_us"], "policy": plan["selected"]["strategy"],
                                     "events": predicted_timeline(plan, plan["device_body_us"], entry["op"])},
                      "actual": actual})
    rid = "vllm-cache-contract-98916"
    write_json(ROUNDS / (rid + ".json"), {"round_id": rid, "device": "MetaX C550", "cases": cases,
               "description": "从真实缓存指针的别名、偏移和步幅恢复原位写入。2,112 个子调用签名共享 22 份物理计划。"
                              "本轮复用已有设备轨迹，父子共享的调用只计一次。",
               "service_evidence": {"原生 ABI、PyTorch 参考与所选 KernelSpec": relative(path)}})
    attachments["独立 KV 子调用与其输入存储布局"] = "?round=" + rid


def main():
    capture = capture_catalog()
    forecasts, first_forecast_at, forecast_file = {}, {}, {}
    for p in sorted(EVIDENCE.glob("vllm*forecasts.json.gz"), key=lambda p: p.stat().st_mtime):
        d = read_json(p)
        for k, r in d.get("forecasts", {}).items():
            if r.get("device_body_us") is not None:
                shared_plan = d.get("plans", {}).get(r.get("kernel_spec_id"), {})
                if shared_plan:
                    r = {**shared_plan, **r}
                completed = datetime.fromisoformat(d["completed"]).timestamp()
                if k not in forecasts or completed < first_forecast_at[k]:
                    forecasts[k], first_forecast_at[k], forecast_file[k] = r, completed, p
    pairs = measurements()
    mrope_path = EVIDENCE / "vllm-mrope-98913-plans.json.gz"
    if mrope_path.is_file():
        for entry in read_json(mrope_path)["cases"]:
            key = mrope_key(entry["family"], entry["tokens"])
            forecasts[key] = {
                "device_body_us": entry["P_us"],
                "contract": entry["contract"],
                "selected": {"dag": entry["dag"], "strategy": entry["strategy"]},
                "body_scope": entry["scope"],
            }
            forecast_file[key] = mrope_path
    paged_path = EVIDENCE / "vllm-decode-paged-98915-plans.json.gz"
    if paged_path.is_file():
        for length, value in read_json(paged_path)["forecasts"].items():
            forecasts[attention_key(length)] = value
            forecast_file[attention_key(length)] = paged_path
    replay_path = EVIDENCE / f"{CAMPAIGN}-replay" / "summary.json.gz"
    windows = read_json(replay_path)["windows"]
    observations = defaultdict(list)
    first = {}
    gaps = []
    coverage, replays, attachments = [], [], {}
    for title, w in windows.items():
        rank = int(re.search(r"_rank(\d+)", title)[1])
        label = title.split("-dp0")[0].replace("contract-", "")
        priced_us = candidate_us = before_native_us = 0
        for key, s in w["signatures"].items():
            observations[key].extend(s["native_samples_us"])
            first.setdefault(key, s)
            cost = sum(s["native_samples_us"])
            priced_us += cost * (s["predicted_us"] is not None)
            candidate_us += cost * (s["measured_candidate_us"] is not None)
            if (
                s["predicted_us"] is not None
                and key in first_forecast_at
                and "native_start_unix_s" in w
                and first_forecast_at[key] < w["native_start_unix_s"]
            ):
                before_native_us += cost
        native = w["native"]
        gaps.extend(
            {
                "window": label,
                "rank": rank,
                "symbol": sym,
                "calls": row["calls"],
                "device_us": row["device_us"],
            }
            for sym, row in w.get("unassigned_symbols", {}).items()
        )
        coverage.append(
            {
                "file": label,
                "rank": rank,
                "assigned_activities": w["tagged_activities"],
                "activities": w["device_activities"],
                "forecasted_contracts": sum(s["predicted_us"] is not None for s in w["signatures"].values()),
                "contracts": len(w["signatures"]),
                "modelable_calls": sum(
                    s["calls"] for s in w["signatures"].values() if s["predicted_us"] is not None
                ),
                "annotated_calls": w["tagged_invocations"],
                "native_sum_us": native["sum_device_time_us"],
                "predicted_device_sum_us": priced_us,
                "priced_before_trace_us": before_native_us if "native_start_unix_s" in w else None,
                "implemented_device_sum_us": candidate_us,
                "native_busy_us": native["device_busy_union_us"],
                "graph_mapping": w["graph_mapping"],
            }
        )
        scenarios = [
            ("native", "native"),
            ("source_prediction", "predicted"),
            ("measured_implementation", "implemented"),
        ]
        scenarios.extend((key, key) for key in ("service_rms", "service_combined", "service_kv")
                         if w.get(key, {}).get("replaced_calls"))
        if "fp32_vector_decode" in w:
            scenarios.append(("fp32_vector_decode", "fp32_vector_decode"))
        for scenario, typ in scenarios:
            v = w[scenario]
            replays.append(
                {
                    "file": label,
                    "rank": rank,
                    "scenario": typ,
                    "substituted_calls": v["replaced_calls"],
                    "native_span_us": native["span_at_fixed_stream_gaps_us"],
                    "replay_span_us": v["span_at_fixed_stream_gaps_us"],
                    "span_difference_us": v["span_at_fixed_stream_gaps_us"]
                    - native["span_at_fixed_stream_gaps_us"],
                    "replay_device_union_us": v["device_busy_union_us"],
                }
            )
        attachments[f"{label} rank {rank} 对照时间线"] = relative(replay_path.parent / (title + ".json.gz"))
    cases, table, errors, details = [], [], defaultdict(list), []
    for key in sorted(observations.keys() | pairs.keys(), key=lambda k: -len(observations[k])):
        samples = observations[key]
        rank, raw = capture.get(key, (None, {}))
        f = forecasts.get(key, {})
        micro = pairs.get(key)
        op = first.get(key, {}).get("op") or f.get("op") or raw.get("schema", "").split("(")[0]
        p = f.get("device_body_us")
        n = median(samples) if samples else None
        c = None
        check = None
        matches = None
        src = f.get("contract")
        st = f.get("selected") or {}
        pred = {"predicted_us": p, "policy": st.get("strategy", {}), "events": []}
        actual = {
            "events": first.get(key, {}).get("first_sample", []),
            "details": {
                "默认服务中已配对的设备调用": len(samples),
                "默认服务中位数 (µs)": n,
                "原生时间线": "该契约首个可归属调用",
            },
        }
        if micro:
            nm, c, pm, check, matches, native_check, case, round_id = micro
            p = pm if p is None else p
            src = src or case.get("contract")
            op = op or case["op"]
            actual["details"].update(
                {"独立原生配对 (µs)": nm, "策略实作 (µs)": c, "实作及 PMU": "?round=" + round_id}
            )
            if native_check is not None:
                actual["details"]["原生满足独立 FP64 参考的 BF16 默认容差"] = native_check
            if not samples:
                actual = {
                    "events": case["actual"].get("events", []),
                    "details": {**actual["details"], "时间线": "独立策略实作"},
                }
                actual["comparison_events"] = case["actual"].get("comparison_events", [])
            else:
                actual["comparison_events"] = [dict(e, lane_name="独立实作 · stream " + str(e.get("stream", 0)))
                                               for e in case["actual"].get("events", [])]
            if not st:
                pred["policy"] = case["prediction"].get("policy", {})
        else:
            nm = None
            if key.startswith("mrope_"):
                c = first[key].get("measured_candidate_us")
                if c is not None:
                    check, matches = True, True
                    actual["details"]["同契约独立所选实作 (µs)"] = c
                actual["details"]["原生角度表或旋转源码与独立 PMU"] = "?round=vllm-mrope-98913"
        if p is not None:
            pred.update(predicted_us=p, events=predicted_timeline(f, p, op))
            if key in forecast_file:
                actual["details"]["完整 KernelSpec、各候选及阶段资源"] = relative(forecast_file[key])
        r = n if n is not None else nm
        status = (
            "已实作" if check is True else "实作有元素超出独立参考容差" if check is False else "无配对实作"
        )
        if matches is False:
            status = "实作的 K 面板等待与预测策略不符"
        if p is None:
            status = "只有原生观测"
        if "all_reduce" in op or "all_gather" in op:
            status = "含对端到达等待，另见双卡通信记录"
        elif nm is not None and p is not None and matches and check:
            if native_check is False:
                status = "原生有元素超出独立参考容差"
            elif p > nm:
                status = "原生快于预测，候选搜索或计价需要修正"
            elif c < nm:
                status = "所选实作快于同契约原生"
            else:
                status = "预测较低，所选实作未快于原生"
        details.append(
            {
                "case_id": key,
                "family": op,
                "rank": rank,
                "count": len(samples),
                "N": nm,
                "ordinary_N_us": n,
                "P": p,
                "C": c if check and matches else None,
                "ordinary_signed_us": p - n if p is not None and n is not None else None,
                "ordinary_abs_us": abs(p - n) if p is not None and n is not None else None,
                "timed_candidate": c,
                "candidate_minus_P": c - p if matches and c is not None and p is not None else None,
                "paired_gain": nm - c if nm is not None and c is not None else None,
                "trial_status": status,
                "reference_scope": "同卡独立实作及默认双卡服务分别计量",
            }
        )
        if (
            p is not None
            and (r is not None or c is not None)
            and not any(name in op for name in ("all_reduce", "all_gather"))
        ):
            errors[op, rank].append((p, nm, n, c if check and matches else None))
        if not (src or samples):
            continue
        fields = (src or {}).get("inputs", {})
        shapes = [v["shape"] for v in fields.values() if isinstance(v, dict) and "shape" in v]
        if not shapes:
            shapes = [v["shape"] for v in raw.get("args", []) if isinstance(v, dict) and "shape" in v]
        details[-1]["shape"] = " × ".join(map(str, shapes[0])) if shapes else ""
        cases.append(
            {
                "case_id": key,
                "op": op,
                "dtype": ", ".join(
                    sorted({t["dtype"] for t in fields.values() if isinstance(t, dict) and "dtype" in t})
                ),
                "shapes": {k: t["shape"] for k, t in fields.items() if isinstance(t, dict) and "shape" in t},
                "contract": src or raw,
                "prediction": pred,
                "actual": actual,
                "analysis": status,
            }
        )
        if micro:
            table.append(
                dict(
                    case_id=key,
                    native_us=nm,
                    predicted_us=p,
                    prototype_us=c,
                    realized_gain_us=nm - c,
                    within_tolerance=check,
                    numeric_details={"精度": check, "兑现所选策略": matches},
                )
            )
    fam = []
    for (op, rank), values in sorted(errors.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        natives = [(p, nm) for p, nm, n, c in values if nm is not None]
        serving = [(p, n) for p, nm, n, c in values if n is not None]
        cs = [abs(p - c) for p, nm, n, c in values if c is not None]
        fam.append(
            {
                "family": op,
                "rank": rank,
                "priced": len(values),
                "higher_than_native": sum(p > n for p, n in serving),
                "ordinary_pairs": len(serving),
                "mean_abs_native_us": mean(abs(p - n) for p, n in natives) if natives else None,
                "mean_abs_ordinary_us": mean(abs(p - n) for p, n in serving) if serving else None,
                "implemented_pairs": len(cs),
                "mean_abs_implementation_us": mean(cs) if cs else None,
            }
        )
    runs = []
    grading_path = EVIDENCE / f"{CAMPAIGN}-mgsm-numeric.json"
    graded = read_json(grading_path)["arms"] if grading_path.exists() else {}
    for mode, label in (
        ("baseline", "原生默认"),
        ("candidate", "归一化替换"),
        ("combined", "多算子替换"),
        ("combined-warm", "多算子替换（同进程复测）"),
        ("native-repeat", "原生复测"),
        ("native-warm", "原生（同进程复测）"),
        ("kv", "仅替换 KV 写回"),
    ):
        path = EVIDENCE / f"{CAMPAIGN}-{mode}.json"
        if path.is_file():
            data = read_json(path)
            if "completed" in data:
                numbers = graded.get(f"{CAMPAIGN}-{mode}-responses.jsonl.gz", {})
                runs.append(dict(data, label=label, formatted_correct=numbers.get("formatted_correct")))
    for name in (
        *MICRO,
        *GEMMS,
        "vllm-kv-write-98907",
        "vllm-moe-marked-gemm-98901-compensated",
        "gemm-mctlass-spatial",
    ):
        attachments["算子实验 " + name] = "?round=" + name
    attachments.update(
        {
            "默认服务原始活动清单": relative(EVIDENCE / f"{CAMPAIGN}-native-inventory.json.gz"),
            "完整回放统计": relative(replay_path),
            "路由与分页整段源程序、预测及输入": relative(EVIDENCE / f"{CAMPAIGN}-context-forecasts.json.gz"),
            "通信到达偏斜": relative(EVIDENCE / f"{CAMPAIGN}-collective-arrival.json"),
            "加标记对照": relative(EVIDENCE / f"{CAMPAIGN}-hook-effect.json"),
            "默认模型实际编译源与散列": relative(EVIDENCE / f"{CAMPAIGN}-native-sources" / "manifest.json"),
        }
    )
    for name in (
        "vllm-grouped-98909",
        "vllm-paged-98912",
        "vllm-destination-98913",
        "gemm-store-issue-98910",
        "gemm-k-panel-98911",
        "bsm-wave-concurrency-98847",
        "vllm-mrope-98913",
        "vllm-activity-98914",
        "vllm-decode-paged-98915",
        "vllm-decode-blind-98921",
    ):
        if (ROUNDS / (name + ".json")).is_file():
            attachments[name] = "?round=" + name
    for suffix, label in (
        ("rms-service.json", "归一化在服务内的完整替换计数"),
        ("expert-capture.tar.gz", "实际路由计数、分页长度与图契约"),
        ("combined-service.json", "多算子在服务内的实际命中与回退"),
        ("deployed-combined.tar.gz", "实际部署的代码与二进制校验值"),
        ("previous-service-cleanup.json", "上轮服务清理记录"),
        ("mrope-replay-prices.json.gz", "M-RoPE 逐事件对照与选中实现"),
        ("mgsm-numeric.json", "按统一末行数值规则复核的逐题记录"),
        ("launch-and-collection.tar.gz", "本轮服务启动与采集脚本"),
    ):
        file = EVIDENCE / f"{CAMPAIGN}-{suffix}"
        if file.is_file():
            attachments[label] = relative(file)
    for label, mode in (
        ("原生", "native"),
        ("标记", "marked"),
        ("归一化替换", "candidate"),
        ("多算子替换", "combined"),
    ):
        for file in sorted((EVIDENCE / f"{CAMPAIGN}-{mode}-kineto").rglob("*_rank*.pt.trace.json.gz")):
            batch = file.parent.name.rsplit("-", 1)[-1]
            rank = file.name.split("_rank", 1)[1].split(".", 1)[0]
            attachments[f"{label} {batch} rank {rank} Kineto"] = relative(file)
    answer_pairs = service_pairs()
    source_coverage(attachments)
    publish_cache_child(windows, attachments)
    publish_kv_pair(attachments)
    gaps_file = EVIDENCE / f"{CAMPAIGN}-unassigned.json.gz"
    if gaps:
        import gzip
        import json

        with gzip.open(gaps_file, "wt") as stream:
            json.dump(gaps, stream, ensure_ascii=False, separators=(",", ":"))
        attachments["六窗口中仍缺完整归属的设备活动，按原生用时排序"] = relative(gaps_file)
    for path in sorted(EVIDENCE.glob(f"{CAMPAIGN}-*-vs-*.json")):
        attachments[path.stem.removeprefix(CAMPAIGN + "-") + " 逐题配对"] = relative(path)
    data = {
        "round_id": ROUND,
        "device": ".112 C550 · GPU 0/1 · BF16 · TP2",
        "service_host": {"node": ".112", "physical_devices": [0, 1], "pci_devices": ["2b:00.0", "3a:00.0"]},
        "description": "vLLM-MetaX 0.29.0，Qwen3-VL-30B-A3B-Instruct 文本推理。逐算子比较源程序预测、原生设备活动和同卡策略实现。",
        "service_reference": {
            "operator": "硬件最优模式搜索候选。原生强于 P 是预测反例；P 小于原生时，以相同精度的策略实作为依据。",
            "endpoint": "回放保留原始流内间隔，跨卡集合通信保留原生用时。服务实跑单列。",
        },
        "service_evidence": attachments,
        "service_runs": runs,
        "service_answer_pairs": answer_pairs,
        "service_realized_families": deployed_families(),
        "service_coverage": coverage,
        "service_replay": replays,
        "时间口径": "P 为四字段硬件搜索的所选设备核体，N 为跟踪到的默认原生核体，C 为同契约策略实作。每个配对保留来源。不同波次收集的事前预测和回溯预测按各轮时间戳查看。",
        "轨迹归因": "六窗、双 rank 各自回放。禁图诊断保留编译，每个已迁移节点均要求完整图的符号顺序与有归属节点的启动几何吻合；多种输入契约仍可能匹配的位置保留未知。",
        "service_family_errors": fam,
        "service_comparisons": details,
        "cases": cases,
        "contract_comparison": table,
    }
    write_json(ROUNDS / (ROUND + ".json"), data)
    print(len(cases), "cases", len(table), "paired signatures", len(windows), "windows", flush=True)


if __name__ == "__main__":
    main()
