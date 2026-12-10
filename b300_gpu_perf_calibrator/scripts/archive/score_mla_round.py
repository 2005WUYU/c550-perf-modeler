"""Align complete-function MLA predictions to source statement groups and Kineto activities."""

from collections import defaultdict
from pathlib import Path
from statistics import median

from source_operator_round import fingerprint, read_json, write_json
from perf_modeler.c550_harness.operator_trace import extract_invocations
from perf_modeler.extractor.pytorch_extractor import InputSpec, _TraceContext
from perf_modeler.extractor.source_reader import read_tensor_function


EVIDENCE = Path("build/operator_evidence")
LABELS = [
    ("残差与输入归一化", 3, 4),
    ("Q 压缩投影", 5, 5),
    ("Q 潜在空间归一化", 6, 6),
    ("Q 升维投影", 7, 8),
    ("KV 压缩投影", 9, 10),
    ("KV 潜在空间归一化", 11, 11),
    ("KV 升维投影", 12, 13),
    ("Q/K 旋转与拼接", 14, 20),
    ("QK、softcap、mask 与 softmax", 21, 23),
    ("PV 与输出重排", 24, 24),
    ("输出投影", 25, 25),
]
NAMES = {
    "eager": "原始 PyTorch",
    "fused": "融合 RoPE 和乘加",
    "lookup": "融合 RoPE 与逐元素查表",
    "rope": "融合 RoPE",
    "row_math": "行内 softcap 与 softmax",
    "row_table": "行内查表与 softmax",
    "row_math_logits_rms": "融合三处 RMSNorm、RoPE 和 softcap",
    "row_math_logits": "行内 softcap，保留原 softmax",
    "row_table_logits": "行内查表，保留原 softmax",
}


def phase(i):
    return next(name for name, first, last in LABELS if first <= i <= last)


def owners(case):
    fn = read_tensor_function(case["code"])
    context = _TraceContext()
    env = {
        **fn.symbols,
        **{k: context.add_input(k, InputSpec.from_any(v)) for k, v in case["inputs"].items()},
    }
    result = {}
    for idx, statement in enumerate(fn.node.body):
        start = len(context.ops)
        fn._statements([statement], env)
        for op in context.ops[start:]:
            result[op.op_id] = phase(idx)
    return result


def model_cost(report, primitive_phase, overhead):
    events = []
    phases = defaultdict(float)
    offset = 0.0
    for s in report["selected"]["stages"]:
        touched = {primitive_phase[idx] for idx in s["primitive_ids"]}
        label = " + ".join(sorted(touched))
        launch = s["device_kernel_launches"] * overhead
        body = max(0.0, s["stage_total_us"] - launch)
        offset += launch
        events.append(
            dict(name=s["stage_name"], start_us=round(offset, 3), duration_us=round(body, 3), details=s)
        )
        offset += body
        phases[label] += body
    return (
        dict(
            events=events,
            predicted_us=(
                report["device_body_us"]
                if report["device_body_us"] is not None
                else round(sum(phases.values()), 3)
            ),
            amortized_us=report["predicted_us"],
        ),
        phases,
    )


def summarize(raw, forecast, old, case, replay, overhead, graph_dispatch):
    mapping = owners(case)
    prediction, modeled = model_cost(forecast["report"], mapping, overhead)
    old_modeled = model_cost(old["report"], mapping, overhead)[1] if old else {}
    rows = []
    from ast import literal_eval, unparse, Assign, Tuple

    fn = read_tensor_function(case["code"])
    dims = next(
        literal_eval(s.value)
        for s in fn.node.body
        if isinstance(s, Assign)
        and isinstance(s.targets[0], Tuple)
        and unparse(s.targets[0]) == "(H, d_nope, d_rope, d_v)"
    )
    shapes = {"x": case["inputs"]["x"]["shape"], "QK": [dims[1] + dims[2]], "V": [dims[3]]}
    markers = [m for marks in raw["markers"].values() for m in marks]
    inv = extract_invocations(raw["trace_events"], markers)
    for name, marks in raw["markers"].items():
        samples = [sum(e["duration_us"] for e in inv[m]) for m in marks]
        index = min(range(len(marks)), key=lambda i: abs(samples[i] - median(samples)))
        observed = inv[marks[index]]
        times = defaultdict(lambda: [0.0, 0.0, 0.0])
        for label, runs in raw["stages"][name].items():
            if not any(runs):
                continue
            dest = times[phase(int(label.split("/")[1]))]
            for i, run in enumerate(runs):
                dest[i] += sum(e["duration_us"] for e in run)
        checks = {k: v[name] for k, v in raw["checks"].items()} if name != "eager" else {}
        chart = [
            dict(
                phase=k,
                measured_us=round(median(times[k]), 3),
                previous_model_us=round(old_modeled[k], 3) if old else None,
                model_us=round(modeled[k], 3),
            )
            for k, _, _ in LABELS
        ]
        replay_row = replay.get(name, {})
        span = [max(e["start_us"] + e["duration_us"] for e in inv[m]) for m in marks]
        details = {
            "设备活动数": len(observed),
            "完整函数首末设备活动跨度中位数 (µs)": median(span),
            "同流计算图回放中位数 (µs)": replay_row.get("median_us"),
            "完整输出数值对照": checks or "原始 PyTorch 参考",
        }
        policy = {
            "模型路径": forecast["report"]["selected"]["dag_name"],
            "模型选中策略含派发 (µs)": forecast["report"]["predicted_us"],
            "模型选中策略核体累计 (µs)": prediction["predicted_us"],
            "相同分块换成计算图派发的估算 (µs)": round(
                prediction["predicted_us"]
                + graph_dispatch
                * sum(st["device_kernel_launches"] for st in forecast["report"]["selected"]["stages"]),
                3,
            ),
            "对齐口径": "左右执行相同源码契约。右侧为模型所选分块，各实作的实际分块和融合边界见左侧。",
        }
        analysis = "阶段表的真机列使用带源码标记的三次独立调用。上方时间线取七次未插入阶段标记的完整调用中、设备累计最接近中位数的一次。"
        rows.append(
            dict(
                case_id="mla-" + name,
                op=NAMES[name],
                dtype="BF16",
                shapes=shapes,
                contract=case,
                actual=dict(samples_us=samples, events=observed, details=details),
                prediction={**prediction, "policy": policy},
                source_phase_comparison=chart,
                analysis=analysis,
            )
        )
    return rows


def rms_round(scope, number, quota):
    raw_path = EVIDENCE / f"mla-{scope}-rms-raw.json.gz"
    if not raw_path.exists():
        return None
    base = EVIDENCE / f"mla-{scope}-manifest.json"
    forecast_path = EVIDENCE / ("mla-user-after.json" if scope == "user" else "mla-heldout-forecast.json")
    signed = read_json(forecast_path)
    case = read_json(base)["cases"][0]
    raw = read_json(raw_path)
    replay_path = EVIDENCE / f"mla-{scope}-rms-replay.json"
    replay = read_json(replay_path)["results"] if replay_path.exists() else {}
    public_path = EVIDENCE / f"mla-{scope}-public-replay.json"
    public = read_json(public_path) if public_path.exists() else {}
    report = signed["cases"][0]["report"]
    artifacts = {
        "manifest": str(base),
        "forecast": str(forecast_path),
        "raw": str(raw_path),
        "compiler": str(EVIDENCE / "mla-rms-compiler.tgz"),
    }
    if replay:
        artifacts["replay"] = str(replay_path)
    if public:
        artifacts["public_replay"] = str(public_path)
    old = None
    recalculation = None
    displayed = signed["cases"][0]
    if scope == "user":
        old_path = EVIDENCE / "mla-user-before.json"
        old = read_json(old_path)["cases"][0]
        artifacts["before"] = str(old_path)
        updated_path = EVIDENCE / "mla-user-local-resources.json"
        updated = read_json(updated_path)
        displayed = updated["cases"][0]
        r = displayed["report"]
        artifacts["resource_recalculation"] = str(updated_path)
        recalculation = {
            "重新计算时间": updated["completed_at"],
            "模型指纹": updated["model_sha256"],
            "文件 SHA256": fingerprint(updated_path.read_bytes()),
            "含派发 (µs)": r["predicted_us"],
            "核体累计 (µs)": r["device_body_us"],
        }
    rows = summarize(
        raw,
        displayed,
        old,
        case,
        replay,
        quota["launch_overhead_device_us"],
        quota["launch_overhead_graph_us"],
    )
    by_variant = {row["case_id"].removeprefix("mla-"): row for row in rows}
    baseline, fused = by_variant["row_math_logits"], by_variant["row_math_logits_rms"]
    phase_rows = {r["phase"]: r["measured_us"] for r in baseline["source_phase_comparison"]}
    phase_delta = {
        r["phase"]: {
            "保留原归一化 (µs)": phase_rows[r["phase"]],
            "严格 RMS (µs)": r["measured_us"],
            "严格 RMS 减对照 (µs)": round(r["measured_us"] - phase_rows[r["phase"]], 3),
        }
        for r in fused["source_phase_comparison"]
        if "归一化" in r["phase"]
    }
    for variant, row in by_variant.items():
        policy = row["prediction"]["policy"]
        policy["本轮实作前的源码预测"] = {
            "生成时间": signed["completed_at"],
            "模型指纹": signed["model_sha256"],
            "含派发 (µs)": report["predicted_us"],
            "核体累计 (µs)": report["device_body_us"],
        }
        if recalculation:
            policy["独立归约资源修订的事后重算"] = recalculation
        entry = {"row_math_logits": "public", "row_math_logits_rms": "public_rms"}.get(variant)
        if entry in public.get("results", {}):
            independent = public["results"][entry]
            row["actual"]["details"]["可直接调用的完整函数"] = {
                "入口": entry,
                "图回放中位数 (µs)": independent["median_us"],
                "因果 mask 输出对照": independent["numerics"],
                "稠密偏置输出对照": independent["dense_bias_numerics"],
                "计时范围": public["scope"],
            }
    fused["actual"]["details"]["同轮三处归一化的源码阶段实测"] = phase_delta
    left, right = (median(r["actual"]["samples_us"]) for r in (baseline, fused))
    note = f"保留原 softmax 的对照和融合三处严格 RMS 的完整函数分别为 {left:.3f}、{right:.3f} µs（设备活动累计中位数）。"
    if "row_math_logits_rms" in replay and "row_math_logits" in replay:
        note += (
            f"图回放分别为 {replay['row_math_logits']['median_us']:.3f}、"
            f"{replay['row_math_logits_rms']['median_us']:.3f} µs。"
        )
    for entry, result in public.get("results", {}).items():
        if entry not in ("public", "public_rms"):
            continue
        note += (
            f"可调用入口 {entry} 的图回放为 {result['median_us']:.3f} µs，"
            f"稠密偏置与因果 mask 的输出分别有 {result['dense_bias_numerics']['unequal']:,}、"
            f"{result['numerics']['unequal']:,} 个元素与原始 PyTorch 不同。"
        )
    out_id = f"mla-{scope}-rms-{number}"
    doc = dict(
        round_id=out_id,
        device="MetaX C550",
        uuid=raw["uuid"],
        captured_at=raw["time"],
        planned_at=signed["completed_at"],
        manifest_sha256=signed["manifest_sha256"],
        forecast_sha256=fingerprint(forecast_path.read_bytes()),
        forecast_model_sha256=signed["model_sha256"],
        description="保留原 softmax，比较三处严格 BF16 RMSNorm 融合"
        + ("（新尺寸）" if scope == "heldout" else ""),
        notes="两种路径使用相同输入、RoPE、softcap 和 softmax。公开函数的图回放及稠密与因果输出对照在相应实作的真机采集中单列。",
        **artifacts,
        cases=rows,
    )
    write_json(Path("build/operator_rounds") / (out_id + ".json"), doc)
    return out_id, note


def main():
    manifest = read_json(EVIDENCE / "mla-user-manifest.json")
    case = manifest["cases"][0]
    old = read_json(EVIDENCE / "mla-user-before.json")["cases"][0]
    latest = read_json(EVIDENCE / "mla-user-after.json")["cases"][0]
    rg = read_json(EVIDENCE / "mla-user-replay.json")
    quota = read_json(Path("profiles/c550_operator_profile.json"))["quota"]
    overhead = quota["launch_overhead_device_us"]
    traffic = read_json(EVIDENCE / "mla-score-traffic.json.gz")
    journal = {}
    for suffix, description in [
        ("user", "原始 PyTorch、融合 RoPE 及查表实作"),
        ("rows", "RoPE 单项及行内 softcap 与 softmax"),
        ("logits", "行内 softcap 与原 PyTorch softmax"),
    ]:
        rid = "mla-" + suffix + "-98476"
        rawfile = EVIDENCE / f"mla-{suffix}-raw.json.gz"
        raw = read_json(rawfile)
        rows = summarize(raw, latest, old, case, rg["results"], overhead, quota["launch_overhead_graph_us"])
        for row in rows:
            name = row["case_id"].removeprefix("mla-")
            if name in traffic["counts"]:
                details = row["actual"]["details"]
                details["独立打分链 MCPTI 计数（不含投影）"] = traffic["counts"][name]["sdk_counts"]
                details["打分链输入"] = str(traffic["shape"]) + "，稠密随机偏置，每条实现比较相同输入。"
        terms = [f"{r['op']} {median(r['actual']['samples_us']):.2f} µs" for r in rows]
        doc = dict(
            round_id=rid,
            device="MetaX C550",
            uuid=raw["uuid"],
            captured_at=raw["time"],
            description=description,
            notes="2 批、16 头，QK 宽 192、V 宽 128。真机使用 BF16 因果 mask，另用稠密随机偏置校验完整输出。",
            compiler=str(EVIDENCE / "mla-user-compiler.tgz"),
            replay=str(EVIDENCE / "mla-user-replay.json"),
            score_pmu=str(EVIDENCE / "mla-score-traffic.json.gz"),
            before=str(EVIDENCE / "mla-user-before.json"),
            after=str(EVIDENCE / "mla-user-after.json"),
            raw=str(rawfile),
            cases=rows,
        )
        write_json(Path("build/operator_rounds") / (rid + ".json"), doc)
        journal[rid] = "；".join(terms)
    heldout = EVIDENCE / "mla-heldout-raw.json.gz"
    if heldout.exists():
        contract = read_json(EVIDENCE / "mla-heldout-manifest.json")["cases"][0]
        prospective = read_json(EVIDENCE / "mla-heldout-forecast.json")
        raw = read_json(heldout)
        rows = summarize(
            raw, prospective["cases"][0], None, contract, {}, overhead, quota["launch_overhead_graph_us"]
        )
        rid = "mla-heldout-98477"
        pred = prospective["cases"][0]["report"]["predicted_us"]
        write_json(
            Path("build/operator_rounds") / (rid + ".json"),
            dict(
                round_id=rid,
                device="MetaX C550",
                uuid=raw["uuid"],
                captured_at=raw["time"],
                planned_at=prospective["completed_at"],
                description="新 MLA 尺寸的事前预测与同卡验证",
                forecast=str(EVIDENCE / "mla-heldout-forecast.json"),
                raw=str(heldout),
                notes="单批，8头，序列长度385，QK宽128，V宽80，独立的压缩与输出维度。",
                cases=rows,
            ),
        )
        journal[rid] = f"新尺寸同流预测 {pred:.2f} µs。" + "，".join(
            f"{r['op']}核体累计 {median(r['actual']['samples_us']):.2f} µs" for r in rows
        )
    for scope, number in (("user", 98476), ("heldout", 98477)):
        record = rms_round(scope, number, quota)
        if record:
            rid, note = record
            journal[rid] = note
    path = EVIDENCE / "iteration-journal.json"
    write_json(
        path,
        {**dict(reversed(journal.items())), **{k: v for k, v in read_json(path).items() if k not in journal}},
    )


if __name__ == "__main__":
    main()
