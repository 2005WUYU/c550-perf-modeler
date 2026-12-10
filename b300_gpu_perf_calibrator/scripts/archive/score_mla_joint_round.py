"""Compare complete MLA implementations phase by phase, keeping absolute errors and measured scope."""
import argparse
from collections import defaultdict
from copy import deepcopy
from math import prod
from pathlib import Path
from statistics import median

from score_mla_round import EVIDENCE, LABELS, InputSpec, _TraceContext, owners, phase, read_tensor_function, summarize
from source_operator_round import ROOT, fingerprint, forecast, read_json, write_json

ROUND = "mla-joint-98625"
PHASES = [name for name, _, _ in LABELS]
SCORE, PROJECTION = PHASES[8], PHASES[10]
SCOPES = {"user": "mla-user-local-resources.json", "heldout": "mla-heldout-forecast.json"}
MODES = {"eager": "原始 PyTorch", "row": "严格 RMS 与行内 softcap", "optimized": "严格 RMS 与优化的 softcap"}
TARGETS = {SCORE, PROJECTION}


def peak_reference(case, peak):
    """Trace the supplied code. Count scalar FMAs from the actual contraction and returned shape."""
    fn = read_tensor_function(case["code"])
    trace = _TraceContext()
    env = {**fn.symbols, **{n: trace.add_input(n, InputSpec.from_any(v)) for n, v in case["inputs"].items()}}
    entries = []
    for line, stmt in enumerate(fn.node.body):
        start = len(trace.ops)
        fn._statements([stmt], env)
        for op in trace.ops[start:]:
            if op.op_type != "matmul":
                continue
            a, b = op.inputs[:2]
            out = op.outputs[0]
            flops = 2 * prod(out.shape) * a.shape[-1]
            entries.append({"phase": phase(line), "primitive_id": op.op_id, "left": a.shape, "right": b.shape,
                            "output": out.shape, "dtype": a.dtype.value, "logical_flops": flops,
                            "dense_burst_us": flops / (peak * 1e6)})
    return {"bf16_burst_tflops": peak, "matrix_operations": entries,
            "dense_flops": sum(e["logical_flops"] for e in entries),
            "matrix_only_peak_us": sum(e["dense_burst_us"] for e in entries),
            "conditions": "每次标量乘加计两个 FLOP。按源码的稠密 BF16 矩阵乘，在全芯片持续达到给定突发峰值、无启动与数据等待时计时。"
                          "包含因果 mask 上三角对应的稠密 QK/PV 工作；跳过这些乘法的算法需另计。标量变换、归一化、布局与写回另计。"}


def errors(rows, field):
    actual = sum(r["measured_us"] for r in rows)
    signed = [r[field] - r["measured_us"] for r in rows]
    absolute = sum(abs(v) for v in signed)
    return {"measured_us": round(actual, 3), "predicted_us": round(sum(r[field] for r in rows), 3),
            "signed_error_us": round(sum(signed), 3), "absolute_error_sum_us": round(absolute, 3),
            "wape_pct": round(100 * absolute / actual, 3) if actual else None}


def add_metrics(rows):
    for r in rows:
        actual = r["measured_us"]
        r["predicted_minus_measured_us"] = round(r["model_us"] - actual, 3)
        r["historical_minus_measured_us"] = round(r["previous_model_us"] - actual, 3)
    return {label: {version: errors(subset, field) for version, field in
                    (("historical", "previous_model_us"), ("latest", "model_us"))}
            for label, subset in (("all_phases", rows), ("score_and_output_projection", [r for r in rows if r["phase"] in TARGETS]))}


def historical_templates(scope, old, new, q):
    case = read_json(EVIDENCE / f"mla-{scope}-manifest.json")["cases"][0]
    raw = read_json(EVIDENCE / f"mla-{scope}-rms-raw.json.gz")
    rep = read_json(EVIDENCE / f"mla-{scope}-rms-replay.json")["results"]
    rows = summarize(raw, new["cases"][0], old["cases"][0], case, rep,
                     q["launch_overhead_device_us"], q["launch_overhead_graph_us"])
    return case, raw, {r["case_id"].removeprefix("mla-"): r for r in rows}


def expected_sequence(raw, variant):
    labeled = []
    for label, samples in sorted(raw["stages"][variant].items(), key=lambda p: int(p[0].split("/")[1])):
        if not samples[0]:
            continue
        owner = phase(int(label.split("/")[1]))
        labeled.extend((owner, e["name"]) for e in samples[0])
    return labeled


def phase_samples(capture, mode, reference):
    """Match every activity in an invocation; the explicit score events span the only rewritten segment."""
    times = {name: [] for name in PHASES}
    score_parts = defaultdict(list)
    symbols = {}
    before = [x for x in reference if PHASES.index(x[0]) < PHASES.index(SCORE)]
    after = [x for x in reference if PHASES.index(x[0]) > PHASES.index(SCORE)]
    for events, segment in zip(capture["events"][mode], capture["phases"][mode], strict=True):
        groups = [[segment["qk"]], segment["transforms"], [segment["softmax"]]]
        score_events = [e for group in groups for e in group]
        template = before + [(SCORE, e["name"]) for e in score_events] + after
        if [name for _, name in template] != [e["name"] for e in events] or score_events != events[len(before):len(before)+len(score_events)]:
            raise ValueError(f"{capture['case_id']} {mode}: activity sequence differs from source-annotated phases")
        elapsed = defaultdict(float)
        for (label, _), event in zip(template, events):
            elapsed[label] += event["duration_us"]
        for label in PHASES:
            times[label].append(elapsed[label])
        for label, group in zip(("QK", "scale/softcap/mask", "softmax"), groups):
            score_parts[label].append(sum(e["duration_us"] for e in group))
            symbols[label] = [e["name"] for e in group]
    return times, {k: {"median_device_us": median(v), "samples_us": v, "executed_symbols": symbols[k]} for k, v in score_parts.items()}


def report_snapshots(model, labels):
    """Record the public model's actual fusion boundaries for the score stage."""
    stages = model["cases"][0]["report"]["selected"]["stages"]
    grouping = []
    for st in stages:
        touched = {labels[idx] for idx in st["primitive_ids"]}
        if len(touched) != 1:
            raise ValueError(f"Model combines distinct source phases in {st['stage_name']}; aggregate them before comparing errors")
        if SCORE in touched:
            grouping.append({"model_stage": st["stage_name"], "source_primitives": st["primitive_ids"],
                             "stage_body_us": round(st["stage_total_us"] - st["launch_sync_us"], 3)})
    return grouping


def compare_shape(scope, capture, old, new, hw):
    case, annotated, templates = historical_templates(scope, old, new, hw["quota"])
    peak = peak_reference(case, hw["compute"]["units"]["mma_bf16"]["peak_rate_tops_burst"])
    source = owners(case)
    modeled_groups = {k: report_snapshots(v, source) for k, v in (("historical", old), ("latest", new))}
    results, phase_metrics = [], {}
    valid_graphs = {}
    for mode, description in MODES.items():
        checks = {k: v[mode] for k, v in capture["checks"].items()}
        # Admission to the demonstrated time bound requires exact outputs on both captured inputs.
        if all(c["finite"] and c["unequal"] == 0 for c in checks.values()):
            valid_graphs[mode] = median(capture["graphs_us"][mode])
        template_name = "eager" if mode == "eager" else "row_math_logits_rms"
        row = deepcopy(templates[template_name])
        times, measured_groups = phase_samples(capture, mode, expected_sequence(annotated, template_name))
        runs = capture["events"][mode]
        samples = [sum(e["duration_us"] for e in run) for run in runs]
        middle = median(samples)
        chosen = min(range(len(runs)), key=lambda i: abs(samples[i] - middle))
        for r in row["source_phase_comparison"]:
            r["measured_us"] = round(median(times[r["phase"]]), 3)
            ops = [op for op in peak["matrix_operations"] if op["phase"] == r["phase"]]
            r["matrix_flops"] = sum(op["logical_flops"] for op in ops)
            r["matrix_peak_compute_us"] = round(sum(op["dense_burst_us"] for op in ops), 3) if ops else None
        metrics = add_metrics(row["source_phase_comparison"])
        phase_metrics[mode] = metrics
        row.update(case_id=scope + "-" + mode, op=("原始尺寸" if scope == "user" else "留出尺寸") + " · " + description)
        row["prediction"]["peak_compute_reference"] = new["cases"][0]["report"]["search"].get("peak_compute_reference")
        g = capture["graphs_us"][mode]
        row["actual"] = {"events": runs[chosen], "samples_us": samples, "details": {
            "设备活动数": len(runs[chosen]),
            "完整函数首末设备活动跨度中位数 (µs)": median(max(e["start_us"] + e["duration_us"] for e in run) -
                                                           min(e["start_us"] for e in run) for run in runs),
            "完整函数图回放中位数 (µs)": median(g), "图回放窗口 (µs)": g, "图回放计时范围": capture["graph_scope"],
            "源码阶段测量": "五次完整函数 Kineto 调用按原标记核符号序列对齐，窗口中的 QK、变换和 softmax 由本次设备活动确认。",
            "完整输出核验": checks, "打分阶段的实际边界": measured_groups}}
        if mode in valid_graphs:
            row["actual"]["details"]["该路径达到的时间"] = (
                f"{description} 在这组输入上图回放达到 {valid_graphs[mode]:.3f} µs；"
                "因果和稠密偏置输入均已核验。该时间给出同条件下可达最短耗时的实测上界。")
        row["prediction"]["policy"].update({"历史和当前模型的打分阶段": modeled_groups,
            "阶段误差汇总": metrics, "稠密矩阵满峰计算参考": peak,
            "比较口径": "以公用源码入口选中的阶段对照每条实际执行的代码路径。内核符号和融合边界在真机采集中列出。"})
        allerr, tar = metrics["all_phases"], metrics["score_and_output_projection"]
        row["analysis"] = (f"11 个阶段的绝对时差之和从 {allerr['historical']['absolute_error_sum_us']:.3f} 变为 "
                           f"{allerr['latest']['absolute_error_sum_us']:.3f} µs，WAPE 从 {allerr['historical']['wape_pct']:.2f}% 变为 "
                           f"{allerr['latest']['wape_pct']:.2f}%。打分和输出投影两阶段合计 WAPE 为 {tar['latest']['wape_pct']:.2f}%。"
                           "每项偏差按模型减实测计算，阶段汇总使用每阶段绝对值。")
        output = next(r for r in row["source_phase_comparison"] if r["phase"] == PROJECTION)
        row["analysis"] += (f"输出投影的实际库内核为 {output['measured_us']:.3f} µs，公共模型估计 {output['model_us']:.3f} µs，"
                            f"相差 {output['predicted_minus_measured_us']:+.3f} µs。该矩阵含 {output['matrix_flops']:,} FLOP，"
                            f"在 {peak['bf16_burst_tflops']:.2f} TFLOP/s 下，纯乘加满峰参考为 {output['matrix_peak_compute_us']:.3f} µs。")
        row["actual"]["details"]["模型与实测每阶段差额 (µs)"] = [
            {"阶段": r["phase"], "历史模型减实测": r["historical_minus_measured_us"], "当前模型减实测": r["predicted_minus_measured_us"]}
            for r in row["source_phase_comparison"]]
        results.append(row)
    upper = min(valid_graphs.values(), default=None)
    return results, {"case_id": case["case_id"], "graph_replay_us_by_measured_path": valid_graphs,
                     "best_exact_graph_replay_us": upper, "attaining": [k for k, t in valid_graphs.items() if t == upper],
                     "bound_scope": "同卡同输入、因果 mask、已验证稠密与因果输出、暖缓存图回放，各窗口 16 次调用。"
                                    "最快已测路径为该契约在此条件下可达到用时的实测上界。",
                     "peak_reference": peak, "phase_metrics": phase_metrics}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("history", "predict", "score"))
    p.add_argument("--raw", type=Path, default=EVIDENCE / "score-98622-whole-events.json.gz")
    args = p.parse_args()
    hw = read_json(ROOT / "profiles/c550_operator_profile.json")
    if args.action == "history":
        history = {}
        for scope, name in SCOPES.items():
            model = read_json(EVIDENCE / name)
            case, _, templates = historical_templates(scope, model, model, hw["quota"])
            strict = templates["row_math_logits_rms"]
            rows = strict["source_phase_comparison"]
            metrics = add_metrics(rows)
            history[scope] = {"case_id": case["case_id"], "raw": str(EVIDENCE / f"mla-{scope}-rms-raw.json.gz"),
                              "forecast": str(EVIDENCE / name), "source_phase_comparison": rows,
                              "metrics": {k:v["historical"] for k,v in metrics.items()},
                              "matrix_peak": peak_reference(case, hw["compute"]["units"]["mma_bf16"]["peak_rate_tops_burst"])}
        write_json(EVIDENCE / f"{ROUND}-history.json", history)
        return
    if args.action == "predict":
        for scope in SCOPES:
            write_json(EVIDENCE / f"{ROUND}-{scope}-forecast.json", forecast(EVIDENCE / f"mla-{scope}-manifest.json"))
        return
    whole = read_json(args.raw)
    data = {r["case_id"]: r for r in whole["cases"]}
    results, summaries, paths = [], {}, {}
    for scope, prior in SCOPES.items():
        manifest = EVIDENCE / f"mla-{scope}-manifest.json"
        new_path = EVIDENCE / f"{ROUND}-{scope}-forecast.json"
        new = read_json(new_path)
        case, = read_json(manifest)["cases"]
        old = read_json(EVIDENCE / prior)
        if new["manifest_sha256"] != fingerprint(manifest.read_bytes()) or data[case["case_id"]]["inputs"] != case["inputs"]:
            raise ValueError(f"Forecast or capture for {scope} differs from the declared inputs")
        rows, summary = compare_shape(scope, data[case["case_id"]], old, new, hw)
        summary["forecast_sha256"] = fingerprint(new_path.read_bytes())
        summary["model_sha256"] = new["model_sha256"]
        summary["forecast_completed_at"] = new["completed_at"]
        results.extend(rows)
        summaries[scope] = summary
        for suffix, path in (("historical_forecast", EVIDENCE / prior), ("forecast", new_path), ("manifest", manifest),
                             ("origin_trace", EVIDENCE / f"mla-{scope}-rms-raw.json.gz")):
            paths[scope + "_" + suffix] = str(path)
    write_json(ROOT / "build/operator_rounds" / f"{ROUND}.json", {
        "round_id": ROUND, "description":"完整 MLA 的逐阶段绝对误差、稠密矩阵满峰与三条实际执行路径",
        "device":"MetaX C550", "uuid":whole["uuid"], "raw":str(args.raw), "raw_sha256":fingerprint(args.raw.read_bytes()),
        "standalone_score_compiler": str(EVIDENCE / "score-98622-math-compiler.tgz"),
        "standalone_score_disassembly": str(EVIDENCE / "score-98622-all-isa.json.gz"),
        "history":str(EVIDENCE / f"{ROUND}-history.json"), **paths, "shape_results":summaries,
        "notes":"同一已知契约比较两版模型。阶段计时采用单次调用内的设备活动累计，再跨五次取中位数；"
                "各阶段中位数的和可能与整次活动累计中位数不同。完整函数图回放另行采样。",
        "cases":results})


if __name__ == "__main__":
    main()
