"""Measure the effect of exposing a GEMM's real launch geometry to the C550 compiler."""
import argparse
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import re
from statistics import mean
import tarfile

from probe_trace_utils import timed
from source_operator_round import (
    DEFAULT_PROFILE, ROOT, predictor_fingerprint, read_json, timestamp, write_json,
)

EVIDENCE = ROOT / "build/operator_evidence"
ROUND = "panel-thread-range-98825"
VARIANTS = ("original", "thread_range")
THREAD_BOUND = (
    "    const auto launched_thread = threadIdx.x;\n"
    "    __builtin_assume(launched_thread < Threads);\n"
)


def write_artifact(path, payload):
    """Write a JSON artifact, gzip-compressing paths that end in .gz."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")


def plan_template_config(selected, dims):
    """Panel-template launch config for one projection case: `native_config` for
    the (1, m, n, k) GEMM plus the fixed tail
    [1, pipeline_stages - 1, 0, panel_group_size or 1]."""
    from c550_projection_98621 import native_config

    strategy = selected["strategy"]
    base = native_config(strategy, (1, dims[0], dims[1], dims[2]))
    return list(base) + [1, strategy["pipeline_stages"] - 1, 0,
                         strategy.get("panel_group_size") or 1]


def predicted_events(entry):
    """Per-stage predicted timeline, or a single whole-body event when the stage
    decomposition does not add up to the predicted body time."""
    body = entry.get("body_us")
    if body is None or not body:
        return []
    stages = entry["selected"]["stages"]
    events = []
    cursor = 0.0
    fee = entry.get("streaming_dispatch_us")
    for stage in stages:
        if stage["comm_net_us"]:
            duration = stage["comm_net_us"]
        elif stage["device_kernel_launches"] is not None and fee is not None:
            duration = stage["stage_total_us"] - stage["device_kernel_launches"] * fee
        else:
            break
        if duration < -0.001:
            break
        duration = max(0, duration)
        events.append({"name":stage["stage_name"],"start_us":cursor,"duration_us":duration,"details":stage})
        cursor += duration
    if len(events) == len(stages) and abs(cursor-body) <= 0.001*(len(stages)+1):
        return events
    return [{"name":"所选策略核体","start_us":0,"duration_us":body,
             "details":{"计时口径":entry["body_scope"],"各阶段工作量":stages}}]


def bf16(*shape):
    return {"shape": list(shape), "dtype": "bf16"}


def make_plan():
    from perf_modeler.operator_entry import evaluate_source
    from perf_modeler.schemas.profile_schema import HardwareProfile

    rng = Random(98825)
    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    cases = []
    for m in (3, 13, 37, 91, 173, 233, 259):
        k = rng.choice([1536, 2560, 3328, 4608, 7168])
        n = rng.choice([2560, 4864, 5888, 9216, 10240])
        request = {
            "code": "def project(x, weight):\n    return F.linear(x, weight)",
            "inputs": {"x": bf16(m, k), "weight": bf16(n, k)},
            "outputs": bf16(m, n), "precision": {"min_acc_dtype": "fp32"},
        }
        forecast = evaluate_source(**request, profile=profile)
        cases.append({
            "case_id": f"m{m}_n{n}_k{k}", "dims": [m, n, k], "request": request,
            "body_us": forecast["device_body_us"], "total_us": forecast["optimal_us"],
            "selected": forecast["selected"],
            "config": plan_template_config(forecast["selected"], [m, n, k]),
        })
    return {
        "created_at": timestamp(), "model_sha256": predictor_fingerprint(),
        "profile_sha256": sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(), "seed": 98825, "cases": cases,
    }


@contextmanager
def in_directory(directory):
    previous = Path.cwd()
    directory.mkdir(exist_ok=True)
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(previous)


def compile_variants(configs):
    import c550_native_panel as native
    from c550_grouped_pipeline_98731 import render_grouped

    source_path = native.SOURCE
    current_source = render_grouped(source_path.read_text())
    if THREAD_BOUND not in current_source:
        raise ValueError("The launch-size declaration is absent from the kernel template")
    programs = {"original": current_source.replace(THREAD_BOUND, "", 1), "thread_range": current_source}
    libraries, metadata = {}, {}
    try:
        for name, source in programs.items():
            with in_directory(Path(name)):
                native.SOURCE = Path("panel.cu").resolve()
                native.SOURCE.write_text(source)
                libraries[name], metadata[name] = native.compile_library(configs)
    finally:
        native.SOURCE = source_path
    return libraries, metadata


def capture(plan_path, output):
    import torch
    import c550_native_panel as native
    from c550_source_candidates import trace_pair
    from operator_pmu_control import sample_pmu
    from perf_modeler.c550_harness.operator_trace import extract_invocations

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    plan = read_json(plan_path)
    libraries, metadata = compile_variants([tuple(case["config"]) for case in plan["cases"]])
    generator = torch.Generator().manual_seed(plan["seed"])
    flush = torch.empty(32 * 1024**2, dtype=torch.uint8, device="cuda")

    def cold_cache():
        flush.fill_(1)
        torch.cuda.synchronize()

    def different_bits(a, b):
        return int((a.view(torch.int16) != b.view(torch.int16)).sum())

    result = {
        "started_at": timestamp(), "plan_sha256": sha256(plan_path.read_bytes()).hexdigest(),
        "compiler": metadata, "uuid": str(torch.cuda.get_device_properties(0).uuid), "cases": [],
    }
    stream = torch.cuda.current_stream().cuda_stream
    for index, case in enumerate(plan["cases"]):
        m, n, k = case["dims"]
        x = torch.randn(m, k, generator=generator).bfloat16().cuda()
        w = torch.randn(n, k, generator=generator).bfloat16().cuda()
        buffers = {name: torch.empty((m, n), device="cuda", dtype=x.dtype) for name in VARIANTS}
        ops = {"native": lambda: torch.nn.functional.linear(x, w)}
        ref = ops["native"]()
        for name, lib in libraries.items():
            ops[name] = native.launcher(lib, index, x, w, buffers[name], stream)
            buffers[name].fill_(float("nan"))
            ops[name]()
        checks = {
            "different_bits_between_variants": different_bits(buffers["original"], buffers["thread_range"]),
            "elements": m * n,
            "candidate_differences_from_native": {name: different_bits(value, ref) for name, value in buffers.items()},
        }
        marks, events = trace_pair(ops, 9)
        tags = [tag for group in marks.values() for tag in group]
        calls = extract_invocations(events, tags)
        observations = {
            name: {
                "invocations": [calls[tag] for tag in marks[name]],
                "pmu": sample_pmu(torch, fn, cold_cache, 2, metrics=native.COUNTERS),
            }
            for name, fn in ops.items()
        }
        result["cases"].append({"case_id": case["case_id"], "numeric": checks, "observations": observations})
        write_artifact(output, result)
        print(case["case_id"], checks, flush=True)


def linked_functions(archive):
    functions = {}
    with tarfile.open(archive) as bundle:
        for variant in VARIANTS:
            member = bundle.extractfile(variant + "/linked-isa.json.gz")
            with gzip.GzipFile(fileobj=member) as stream:
                records = json.load(stream)["functions"]
            for symbol, record in records.items():
                if record["matching_bytes"]:
                    config = tuple(map(int, re.findall(r"L[ib]([0-9]+)E", symbol)))
                    instructions = record["mnemonics"]
                    functions[variant, config] = {
                        "linked_bytes": record["symbol_bytes"],
                        "static_instruction_sites": sum(instructions.values()),
                        "static_arrive_sites": instructions.get("arrive", 0),
                        "static_mma_sites": sum(v for k, v in instructions.items() if k.startswith("mma_")),
                        "sha256": record["executable_sha256"],
                    }
    return functions


def publish(plan_path, raw_path, compiler_path):
    plan, raw = read_json(plan_path), read_json(raw_path)
    code = linked_functions(compiler_path) if compiler_path else {}
    cases, rows = [], []
    measurements = {v["case_id"]: v for v in raw["cases"]}
    for spec in plan["cases"]:
        measured = measurements[spec["case_id"]]
        config = tuple(spec["config"])
        asm = {v: code[v, config] for v in VARIANTS if (v, config) in code}
        observations = measured["observations"]
        traces = {name: timed(record) for name, record in observations.items()}
        original_us, native_us, current_us = (traces[name][0] for name in ("original", "native", "thread_range"))
        predicted_us = spec["body_us"]
        comparison_lanes = [
            dict(event, lane_name=lane)
            for name, lane in (("original", "同分块原实现"), ("native", "原生线性层"))
            for event in traces[name][2]
        ]
        entry = {
            "body_us": predicted_us, "selected": spec["selected"], "body_scope": "所选核体",
            "streaming_dispatch_us": spec["total_us"] - predicted_us,
        }
        checks = measured["numeric"]
        cases.append({
            "case_id": spec["case_id"], "op": "linear", "contract": spec["request"],
            "shapes": {key: value["shape"] for key, value in spec["request"]["inputs"].items()},
            "actual": {
                "samples_us": traces["thread_range"][1], "events": traces["thread_range"][2],
                "comparison_events": comparison_lanes,
                "details": {
                    "数值": checks,
                    "各实现每线程寄存器数": {key: t[2][0]["details"].get("registers per thread") for key, t in traces.items()},
                    "已与执行二进制逐字节匹配的静态指令": asm,
                    "同输入计数": {key: observation["pmu"] for key, observation in observations.items()},
                },
            },
            "prediction": {
                "predicted_us": predicted_us, "amortized_us": spec["total_us"],
                "policy": spec["selected"]["strategy"], "events": predicted_events(entry),
            },
            "analysis": f"声明线程范围后，两版核体中位数从 {original_us:.3f} 变为 {current_us:.3f} µs。",
        })
        rows.append({
            "case_id": spec["case_id"], "predicted_us": predicted_us, "prototype_us": current_us,
            "native_us": native_us, "original_us": original_us,
            "numeric_details": {"候选间编码差异": checks["different_bits_between_variants"], "元素数": checks["elements"]},
        })
    note = f"{len(rows)} 个事前预测的 BF16 推理投影。固定分块和流水，只向编译器声明真实线程索引范围。"
    record = {
        "round_id": ROUND, "description": note, "device": "C550 · .111 · 物理 GPU 0", "compiled_on": raw["uuid"],
        "事前预测": str(plan_path.relative_to(ROOT)), "原始轨迹与 PMU": str(raw_path.relative_to(ROOT)),
        "声明线程范围后改善的输入数": sum(row["prototype_us"] < row["original_us"] for row in rows),
        "实现与预测平均绝对差 (µs)": mean(abs(row["prototype_us"] - row["predicted_us"]) for row in rows),
        "cases": cases, "contract_comparison": rows,
    }
    if compiler_path:
        record["两份实现的源码、二进制与已链接 ISA"] = str(compiler_path.relative_to(ROOT))
    cleanup = EVIDENCE / (ROUND + "-cleanup.json")
    if cleanup.exists():
        record["远端目录清理记录"] = str(cleanup.relative_to(ROOT))
    write_json(ROOT / "build/operator_rounds" / (ROUND + ".json"), record)
    journal = EVIDENCE / "iteration-journal.json"
    write_json(journal, {ROUND: note, **{key: text for key, text in read_json(journal).items() if key != ROUND}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plans", "capture", "publish"))
    parser.add_argument("plans", type=Path)
    parser.add_argument("raw", type=Path, nargs="?")
    parser.add_argument("--compiler", type=Path)
    args = parser.parse_args()
    if args.action == "plans":
        write_artifact(args.plans, make_plan())
    elif args.action == "capture":
        capture(args.plans.resolve(), args.raw.resolve())
    else:
        publish(args.plans.resolve(), args.raw.resolve(), args.compiler.resolve() if args.compiler else None)
