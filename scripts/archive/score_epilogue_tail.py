"""Record and compare padded vs active wave-MMA work on the same native panel."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median, quantiles

from score_epilogue_controls import compiled_kernel, configurations, counts, target_ir
from source_operator_round import _reference_timeline


def fragment_account(m, n, k, tm, tn, tk):
    def active_fragments(extent, tile):
        return sum(math.ceil(min(extent-start, tile) / 16) for start in range(0, extent, tile))

    padded_xy = math.ceil(m/tm) * math.ceil(n/tn) * math.ceil(tm/16) * math.ceil(tn/16)
    active_xy = active_fragments(m, tm) * active_fragments(n, tn)
    padded_k = math.ceil(k/tk) * (tk//16)
    active_k = math.ceil(k/16)
    return {
        "padded_output_fragments": padded_xy,
        "active_output_fragments": active_xy,
        "padded_k16_steps": padded_k,
        "active_k16_steps": active_k,
        "original_wave_mma": padded_xy * padded_k,
        "pruned_wave_mma": active_xy * active_k,
        "removed_by_output_predicate": (padded_xy - active_xy) * padded_k,
        "removed_by_k_predicate_after_output_predicate": active_xy * (padded_k - active_k),
    }


def prerecord(manifest, plans, destination):
    original = {case["case_id"]: case["implementations"]["selected"]
                for case in json.loads(plans.read_bytes())["cases"]}
    cases = []
    for case in json.loads(manifest.read_bytes())["cases"]:
        case_id = case["case_id"]
        for name, cfg in configurations(case, original[case_id]):
            if name not in ("register_operator", "shared_linear_operator"):
                continue
            m, n, k = cfg[9:12]
            work = fragment_account(m, n, k, *cfg[:3])
            memory = counts(m, n, k, cfg, name)
            cases.append({
                "case_id": case_id, "layout": name, "base_configuration": cfg,
                "source_mma_work": work, "source_memory_work": memory,
                "original_operator_forecast_us": original[case_id]["device_body_us"],
            })
    record = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "plans_sha256": hashlib.sha256(plans.read_bytes()).hexdigest(),
        "unit": "One wave execution of a 16x16x16 MMA source intrinsic, before compiler optimization. "
                "Input BSM panel loads, rendezvous and output mapping are unchanged.",
        "cases": cases,
    }
    destination.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


def score(raw_path, compiler, before_path, destination, public_forecast=None):
    measured = json.loads(gzip.decompress(raw_path.read_bytes()))
    before = json.loads(before_path.read_bytes())
    ir, llvm_sha, binary_sha = target_ir(compiler)
    if (llvm_sha, binary_sha) != (measured["compiler"]["ir_sha256"], measured["compiler"]["binary_sha256"]):
        raise ValueError("The compiler archive differs from the profiled build")
    if any(before[key] != measured[key] for key in ("manifest_sha256", "plans_sha256")):
        raise ValueError("The count forecast refers to a different manifest or source choice")
    source = {(case["case_id"], case["layout"]): case for case in before["cases"]}
    reports = {}
    if public_forecast:
        forecast = json.loads(public_forecast.read_bytes())
        if forecast["manifest_sha256"] != measured["manifest_sha256"]:
            raise ValueError("The public report refers to a different source manifest")
        reports = {c["case_id"]: c["report"] for c in forecast["cases"]}
    rows, comparisons = [], []
    for case in measured["cases"]:
        contract = case["contract"]
        case_id = case["case_id"]
        eager = case["implementations"].get("eager")
        eager_median = None
        if eager:
            invocations = eager["invocations"]
            eager_times = [sum(e["duration_us"] for e in stream) for stream in invocations]
            eager_median = median(eager_times)
            representative = min(range(len(invocations)), key=lambda i: abs(eager_times[i] - eager_median))
            eager_events = invocations[representative]
            predicted = _reference_timeline(reports[case_id])
            rows.append(dict(case_id=f"{case_id}-eager", op=f"{contract['op']} · PyTorch eager", dtype="bf16",
                             shapes=[s["shape"] for s in contract["inputs"].values()],
                             actual=dict(events=eager_events, samples_us=eager_times, details={
                                 "counters": eager["pmu"]["sdk_counts"], "pmu_events": eager["pmu"]["events"],
                                 "vs_fp64_rounded": eager["vs_fp64_rounded"], "source": contract["code"]}),
                             prediction=predicted,
                             analysis=f"同批执行原始 PyTorch 函数，代表调用有 {len(eager_events)} 个设备活动，"
                                      f"单次活动耗时之和的中位数 {eager_median:.3f} µs，"
                                      f"公共入口 eager 分项预测 {predicted['predicted_us']:.3f} µs。"))
        for layout in ("register_operator", "shared_linear_operator"):
            declared = source[case_id, layout]
            work = declared["source_mma_work"]
            pair = {}
            for flag in (0, 1):
                name = layout + ("_pruned" if flag else "")
                result = case["implementations"][name]
                config = result["configuration"]
                if config != declared["base_configuration"] + [flag]:
                    raise ValueError(f"Unexpected implementation for {name}")
                target = compiled_kernel(ir, config)
                traces = result["invocations"]
                times = [sum(ev["duration_us"] for ev in events) for events in traces]
                middle = median(times)
                events = min(traces, key=lambda trace: abs(sum(ev["duration_us"] for ev in trace) - middle))
                measured_work = result["pmu"]["sdk_counts"]
                wave_mma = work["pruned_wave_mma" if flag else "original_wave_mma"]
                precision = {k: result[k] for k in ("matches_same_gemm_bits", "vs_eager", "vs_fp64_rounded")}
                details = dict(counters=measured_work, precision=precision, target_llvm=target, configuration=config,
                               source_scheduled_wave_mma=wave_mma, source_pruning=work,
                               source_memory=declared["source_memory_work"], pmu_events=result["pmu"]["events"])
                pair[name] = dict(body_us=middle, source_wave_mma=wave_mma,
                                  matches_original_output_bits=precision["matches_same_gemm_bits"], **measured_work)
                prediction = dict(events=[], policy="事前推算了源程序的 MMA 次数。新实现没有独立的核体时间估计。")
                if not flag and layout == "register_operator":
                    original_us = declared["original_operator_forecast_us"]
                    prediction = dict(predicted_us=original_us,
                                      events=[dict(name="公共入口源码预测", start_us=0, duration_us=original_us)],
                                      policy="使用上卡前为此配置保存的寄存器融合核体时间预测")
                rows.append(dict(case_id=f"{case_id}-{name}", op=f"{contract['op']} · {name}",
                                 shapes=[s["shape"] for s in contract["inputs"].values()], dtype="bf16",
                                 actual=dict(events=events, samples_us=times, details=details), prediction=prediction))
            original, pruned = pair[layout], pair[layout + "_pruned"]
            base_us, pruned_us = (r["actual"]["samples_us"] for r in rows[-2:])
            paired = [round(new - old, 3) for old, new in zip(base_us, pruned_us)]
            q1, _, q3 = quantiles(paired, n=4, method="inclusive")
            deltas = dict(median_us=median(paired), interquartile_us=[round(q1, 3), round(q3, 3)],
                          pruned_faster=sum(v < 0 for v in paired), tied=paired.count(0),
                          pruned_slower=sum(v > 0 for v in paired), samples_us=paired)
            comparison = (f"固定 GEMM 和写回布局，剔除整块无效的输出片段和 K 步后，"
                          f"源码 wave MMA 从 {original['source_wave_mma']:,} 降至 {pruned['source_wave_mma']:,}。"
                          f"11 次轮转的核体中位数为 {original['body_us']:.3f} 和 {pruned['body_us']:.3f} µs，"
                          f"PMU 总指令为 {original['inst_executed']:,} 和 {pruned['inst_executed']:,}，"
                          f"全局读为 {original['global_load_requests']:,} 和 {pruned['global_load_requests']:,}，"
                          f"全局写为 {original['global_store_requests']:,} 和 {pruned['global_store_requests']:,}。"
                          f"按同一次轮转配对，剔除版在 {deltas['pruned_faster']}/{len(paired)} 次中更快，"
                          f"差值中位数 {deltas['median_us']:+.3f} µs。")
            for row in rows[-2:]:
                row["analysis"] = comparison
                row["actual"]["details"]["paired_body_difference"] = deltas
                if eager_median is not None:
                    t = median(row["actual"]["samples_us"])
                    row["analysis"] += (f" 同批 eager 核体累计 {eager_median:.3f} µs，"
                                        f"此融合实现 {t:.3f} µs，按核体时间计算加速 {eager_median/t:.2f} 倍。")
            comparisons.append(dict(case_id=case_id, layout=layout, variants=pair,
                                    paired_body_difference=deltas,
                                    pruned_minus_original_us=round(pruned["body_us"] - original["body_us"], 3)))
    report = dict(round_id=destination.stem, device=measured["device"], planned_at=before["created_at"],
                  captured_at=measured["captured_at"], raw=str(raw_path), compiler=str(compiler), counts=str(before_path),
                  description="同一 GEMM 分块下跳过整块无效的 MMA 输出片段及 K 步",
                  notes=["MMA 数由内核分块、边界和波前分工推导。总指令由硬件 PMU 另行重放采集。",
                         "标量乘半与通道加法均先舍入 BF16。寄存器与共享线性写回分别在自己的原版上对照。"],
                  comparisons=comparisons, cases=rows)
    if public_forecast:
        report["public_forecast"] = str(public_forecast)
        report["description"] = "公共源码入口重选分块后的逐通道融合，与同批 PyTorch eager 和填充片段对照"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for cmd, fields in (("counts", ("manifest", "plans", "output")),
                        ("score", ("raw", "compiler", "before", "output"))):
        group = sub.add_parser(cmd)
        for field in fields:
            group.add_argument(field, type=Path)
        if cmd == "score":
            group.add_argument("--public-forecast", type=Path,
                               help="Saved public source forecast for a batch including PyTorch eager")
    args = parser.parse_args()
    if args.action == "counts":
        prerecord(args.manifest, args.plans, args.output)
    else:
        score(args.raw, args.compiler, args.before, args.output, args.public_forecast)
