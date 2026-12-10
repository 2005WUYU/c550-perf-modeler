"""Bind single-request decode lengths to the actual attention launches in native vLLM graphs."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import tarfile

from source_operator_round import ROOT, read_json, predictor_fingerprint, timestamp
from vllm_context_forecast import score
from vllm_paged_attention_source import paged_attention_source


def decode_contract(archive, pool_tokens):
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            if not member.name.startswith("final-context/") or not member.name.endswith(".json.gz"):
                continue
            with gzip.open(bundle.extractfile(member), "rt") as stream:
                data = json.load(stream)
            if data["phase"] != "capture_model":
                continue
            for entry in data["contracts"].values():
                if not entry["schema"].startswith("vllm::unified_attention_with_output("):
                    continue
                pool = entry["context_inputs"]["kv_cache"]["shape"]
                if entry["args"][0]["shape"][0] == 1 and pool[0] * pool[2] == pool_tokens:
                    return entry
    raise ValueError("No captured one-query contract with the device's native page pool")


def attention_groups(trace, requests, symbols):
    steps = sorted(
        (e for e in trace if e.get("cat") == "user_annotation" and e["name"].startswith("execute_context_")),
        key=lambda e: e["ts"],
    )
    launches = [
        e
        for e in trace
        if e.get("cat") in ("cuda_runtime", "hip_runtime") and e["name"].lower() == "mcgraphlaunch"
    ]
    device = defaultdict(list)
    for e in trace:
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            device[e["args"]["correlation"]].append(e)
    answers = iter(requests)
    current = None
    groups = []
    for step in steps:
        name = step["name"]
        if name.startswith("execute_context_1("):
            if current is not None and generated != current["completion_tokens"]:
                raise ValueError("request length and replay step count disagree")
            current, generated = next(answers), 1
            length = current["prompt_tokens"]
            continue
        if name != "execute_context_0(0)_generation_1(1)":
            continue
        length += 1
        generated += 1
        step_launches = [
            e
            for e in launches
            if e["tid"] == step["tid"] and step["ts"] <= e["ts"] < step["ts"] + step["dur"]
        ]
        for launch in step_launches:
            body = sorted(device[launch["args"]["correlation"]], key=lambda e: e["ts"])
            for i, event in enumerate(body):
                if event["name"] != symbols[0]:
                    continue
                items = body[i : i + len(symbols)]
                if [e["name"] for e in items] != symbols or len({e["args"]["stream"] for e in items}) != 1:
                    continue
                groups.append(
                    {
                        "length": length,
                        "request": current["id"],
                        "members": [[e["args"]["stream"], e["ts"], e["dur"]] for e in items],
                    }
                )
    if current is None or generated != current["completion_tokens"] or next(answers, None) is not None:
        raise ValueError("final request and replay step count disagree")
    return groups


def reprice(plan_path, output, jobs):
    """Re-evaluate the same source inputs while keeping the original forecast and implementation intact."""
    plans = read_json(plan_path)
    tasks = [(length, item["contract"]) for length, item in plans["forecasts"].items()]
    result = {"started": timestamp(), "predictor_hash": predictor_fingerprint(), "forecasts": {}}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for length, priced in pool.map(score, tasks):
            if "reason" in priced:
                raise ValueError(f"KV length {length}: {priced['reason']}")
            result["forecasts"][length] = {k: priced[k] for k in ("device_body_us", "optimal_us", "selected")}
    result["completed"] = timestamp()
    with gzip.open(output, "wt") as stream:
        json.dump(result, stream, separators=(",", ":"))


LOWERING_NAMES = (
    ("native", "同卡原生"),
    ("mma_tmp_copy", "MMA · 临时结果加写回"),
    ("mma_direct", "MMA · 直接写出"),
    ("vector_tmp_copy", "向量 FP32 · 临时结果加写回"),
    ("vector_direct", "向量 FP32 · 直接写出"),
    ("vector_bf16_prob_direct", "向量 · 概率舍入到 BF16"),
    ("vector_full_value_direct", "向量 FP32 · 整个 V 宽度"),
)


def add_measurements(row, modes, details):
    """Display an actual invocation closest to the device-time median on each independent lane."""
    timeline = []
    for mode, label in modes:
        if mode not in row:
            continue
        result = row[mode]
        details[label] = {key: result[key] for key in
                          ("us", "max_abs", "rms_abs", "bitwise_differences", "outside_bf16_default",
                           "within_default", "error") if key in result}
        if result.get("activities"):
            details[label]["MCPTI 计数"] = result["pmu"]["sdk_counts"]
            invocation = min(result["activities"],
                             key=lambda events: abs(sum(e["duration_us"] for e in events) - result["us"]))
            timeline.extend({**e, "lane_name": label} for e in invocation)
    return timeline


def publish(plan_path, raw_path, repriced_path):
    from statistics import median
    from source_operator_round import write_json
    from vllm_campaign_report import predicted_timeline

    plans = read_json(plan_path)
    probes = {row["tiles"][0][2]: row for row in read_json(raw_path)} if raw_path.is_file() else {}
    repriced = read_json(repriced_path)["forecasts"] if repriced_path.is_file() else {}
    lowering_path = raw_path.with_name("vllm-decode-paged-98915-lowering.json.gz")
    lowerings = {r["tiles"][0][2]: r for r in read_json(lowering_path)} if lowering_path.is_file() else {}
    by_length = defaultdict(list)
    for window, groups in plans["windows"].items():
        for group in groups:
            by_length[group["length"]].append((window, group))
    cases = []
    for length, observations in sorted(by_length.items()):
        forecast = plans["forecasts"][str(length)]
        p = forecast.get("device_body_us")
        durations = [sum(e[2] for e in group["members"]) for _, group in observations]
        middle = median(durations)
        closest = min(range(len(durations)), key=lambda i: abs(durations[i] - middle))
        window, group = observations[closest]
        start = group["members"][0][1]
        sample = [{"name": symbol, "start_us": ts - start, "duration_us": us, "stream": stream}
                  for symbol, (stream, ts, us) in zip(plans["symbols"], group["members"])]
        measurements = probes.get(length, {})
        details = {"运行期实际 KV 长度": length, "rank 窗口": window,
                   "配对设备调用": len(durations), "图内四项设备活动之和中位数 (µs)": middle}
        comparison = add_measurements(measurements,
                                      (("native", "首次独立测量 · 原生"), ("tile_candidate", "原预测分块"),
                                       ("register_atom_control", "单个 MMA 原子对照")), details)
        if length in lowerings:
            controls = lowerings[length]
            comparison = add_measurements(controls, LOWERING_NAMES, details)
            details["对照所用输入的 SHA256"] = controls["input_sha256"]
            details["改变写回或概率精度后不同位模式的输出元素数"] = controls["method_bit_differences_vs_direct"]
        update = repriced.get(str(length))
        if update:
            details["按 QK 与 PV 各自发出的矩阵指令重算（事后）"] = {
                "设备耗时 (µs)": update["device_body_us"],
                "分块": update["selected"]["strategy"]["tile_sizes"],
                "矩阵指令": [s["matrix_loop"]["attention_issue"] for s in update["selected"]["stages"]
                             if (s.get("matrix_loop") or {}).get("attention_issue")],
            }
        contract = forecast["contract"]
        selected = forecast.get("selected") or {}
        cases.append({"case_id": f"decode_paged_kv_{length}", "op": "vllm::unified_attention_with_output",
                      "shapes": {k: v["shape"] for k, v in contract["inputs"].items()},
                      "dtype": "bf16", "contract": contract,
                      "prediction": {"predicted_us": p, "policy": selected.get("strategy", {}),
                                     "events": predicted_timeline(forecast, p, "分页 decode")},
                      "actual": {"events": sample, "samples_us": durations,
                                 "comparison_events": comparison, "details": details},
                      "analysis": "每题首步取实际提示词长度，其后按图回放的单 token 步数递增。"
                                  "本轮预测在服务采集后生成，独立实现测量列于各自长度。"})
    evidence = {"原预测、源码、KernelSpec 与图中的事件位置": str(plan_path.relative_to(ROOT))}
    if probes:
        evidence["独立实测的逐调用 Kineto 和 MCPTI"] = str(raw_path.relative_to(ROOT))
        evidence["计时与精度口径"] = (
            "服务时间线来自 .112 的实际双卡轨迹。独立探针使用 .110 的 C550 卡 3、相同的 KV 长度与物理布局，"
            "页号和 BF16 输入按固定种子生成。每种实现取 7 次调用的设备活动之和的中位数，独立实验各自从零起算。"
            "逐元素参考使用 CPU FP32 注意力再舍入为 BF16，rtol=0.016、atol=1e-5。"
        )
    if repriced:
        evidence["事后重算的分块与指令明细"] = str(repriced_path.relative_to(ROOT))
    if lowerings:
        evidence["同输入分离写回、计算单元、概率精度与 V 分块的实测"] = str(lowering_path.relative_to(ROOT))
        evidence["用于核对降低方式的编译产物"] = str(lowering_path.with_name(
            "vllm-decode-paged-98915-lowering-compiler.json.gz").relative_to(ROOT))
    write_json(ROOT / "build/operator_rounds/vllm-decode-paged-98915.json",
               {"round_id": "vllm-decode-paged-98915", "device": "MetaX C550",
                "description": "单请求逐步还原实际 KV 长度，将同一层的 FA、合并、布局和写回四个原生事件绑定到源码契约。",
                "service_evidence": evidence,
                "cases": cases})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--reprice", action="store_true")
    args = parser.parse_args()
    evidence = ROOT / "build/operator_evidence"
    output = evidence / "vllm-decode-paged-98915-plans.json.gz"
    repriced = evidence / "vllm-decode-paged-98915-mma-work.json.gz"
    if args.reprice:
        reprice(output, repriced, args.jobs)
        return
    if args.publish:
        publish(output, evidence / "vllm-decode-paged-98915-physical.json.gz", repriced)
        return
    prefix = "vllm-moe-98901-"
    native = evidence / (prefix + "native-kineto")
    directory = native / "windows/native-b1"
    requests = [json.loads(line) for line in (directory / "b1.jsonl").read_text().splitlines()]
    pool_line = next(
        line
        for line in (native / "native-profile-service.log").read_text().splitlines()
        if "GPU KV cache size:" in line
    )
    capacity = int(pool_line.split("GPU KV cache size:")[1].split()[0].replace(",", ""))
    entry = decode_contract(evidence / (prefix + "expert-capture.tar.gz"), capacity)
    physical = read_json(evidence / "vllm-paged-98912-physical.json.gz")
    mixed = next(row for row in physical if row["tiles"][0][1] - row["tiles"][0][0] == 1)
    activities = mixed["native"]["activities"][0]
    end = next(i for i, e in enumerate(activities) if "Memcpy" in e["name"])
    symbols = [e["name"] for e in activities[: end + 1]]
    windows = {}
    for path in sorted(directory.glob("*_rank*.pt.trace.json.gz")):
        rank = path.name.split("_rank", 1)[1].split(".", 1)[0]
        windows["b1/rank" + rank] = attention_groups(read_json(path)["traceEvents"], requests, symbols)
    lengths = sorted({r["length"] for rows in windows.values() for r in rows})
    contracts = [(n, paged_attention_source(entry, [n], [0, 1])) for n in lengths]
    start, version = timestamp(), predictor_fingerprint()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        forecasts = dict(pool.map(score, contracts))
    with gzip.open(output, "wt") as stream:
        json.dump(
            {
                "started": start,
                "completed": timestamp(),
                "predictor_hash": version,
                "scope": "B1 runtime lengths from prompt usage and successive decode steps. "
                "All four native symbols verified against independently profiled decode. "
                "Forecasts postdate native graphs and precede the new implementation probes.",
                "symbols": symbols,
                "forecasts": forecasts,
                "windows": windows,
            },
            stream,
            separators=(",", ":"),
        )
    print(len(forecasts), "source contracts", {k: len(v) for k, v in windows.items()}, flush=True)


if __name__ == "__main__":
    main()
