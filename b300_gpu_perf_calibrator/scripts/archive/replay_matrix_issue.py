"""Replay the K-panel controls from the archived LLVM target bitcode and Kineto/PMU."""
import gzip
import hashlib
import json
import re
import struct
import subprocess
import sys
import tarfile
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.attribute_c550_projection import (DATA, MODEL, check_constraints_and_occupancy,
                                               evaluate_strategy_cost, generate_candidate_strategies,
                                               resources, source_models)
from perf_modeler.schemas.types import MovementEngine


def llvm_source(bundle):
    marker = b"__CLANG_OFFLOAD_BUNDLE__"
    offset = len(marker) + 8
    for _ in range(struct.unpack_from("<Q", bundle, len(marker))[0]):
        start, length, name_len = struct.unpack_from("<QQQ", bundle, offset)
        offset += 24
        target = bundle[offset:offset + name_len].decode()
        offset += name_len
        if not target.endswith("-bc"):
            continue
        wrapper = bundle[start:start + length]
        inner, size = struct.unpack_from("<II", wrapper, 8)
        bitcode = wrapper[inner:inner + size]
        clang = subprocess.run(["clang", "-Wno-override-module", "-S", "-emit-llvm", "-x", "ir", "-", "-o", "-"],
                               input=bitcode, capture_output=True, check=True)
        return clang.stdout.decode(), target
    raise ValueError("offload bundle has no LLVM bitcode target")


def loads_by_lane_width(block):
    counts = Counter()
    for lanes, bits in re.findall(r'call .*?@llvm\.mxc\.ldg\.predicator\.(?:v(\d+))?i(\d+)\(', block):
        counts[str(int(lanes or 1) * int(bits) // 8)] += 1
    return dict(counts)


def read_lowering(bundle):
    source, target = llvm_source(bundle)
    body = re.search(r'define [^\n]*@panel_gemm\([^\n]+\{(.*?)^\}', source, re.S | re.M)[1]
    segments = re.split(r'^([0-9]+):', body, flags=re.M)
    blocks = dict(zip(segments[1::2], segments[2::2]))
    label, loop = next((label, block) for label, block in blocks.items()
                       if re.search(r'br i1 .*label %' + label + r'\b', block))
    induction = re.search(r'(%\d+) = phi i64 \[ 0, %\d+ \], \[ (%\d+), %' + label + r' \]', loop)
    if not induction:
        raise ValueError("loop induction is not a constant-step K-panel count")
    pattern = re.escape(induction[2]) + r' = add (?:\w+ )*i64 ' + re.escape(induction[1]) + r', (\d+)'
    unroll = int(re.search(pattern, loop)[1])
    mma = re.findall(r'call .*?@llvm\.mxc\.(mma\.[^ (]+)\(', loop)
    ldg = loads_by_lane_width(loop)
    def shared_accesses(op):
        types = re.findall(r'\b' + op + r' (<\d+ x (?:half|i\d+)>|i\d+|half),? [^\n]*?ptr addrspace\(3\)', loop)
        return {name: count / unroll for name, count in Counter(types).items()}
    return dict(target=target, evidence="LLVM target intrinsics from embedded bitcode",
                bundle_sha256=hashlib.sha256(bundle).hexdigest(), loop_unroll=unroll,
                ldg_per_wave_per_panel={w: count / unroll for w, count in ldg.items()},
                prefetch_ldg_per_wave=loads_by_lane_width(segments[0]),
                shared_reads_per_wave_per_panel=shared_accesses("load"),
                shared_writes_per_wave_per_panel=shared_accesses("store"),
                mma_intrinsic=sorted(set(mma)), mma_per_wave_per_panel=len(mma) / unroll,
                barriers_per_wave_per_panel=loop.count("call void @llvm.mxc.barrier.shared()") / unroll,
                movement_engine="ldg_sts")


def artifact_index(path):
    archives = {}
    with tarfile.open(path) as tar:
        for name in tar.getnames():
            if name.endswith("/panel_gemm.ttgir"):
                ir = tar.extractfile(name).read()
                bundle = tar.extractfile(name.replace(".ttgir", ".mcfatbin")).read()
                slots = re.findall(rb'local_alloc.*?!tt.memdesc<(\d+)x\d+x\d+xbf16', ir)
                archives[hashlib.sha256(ir).hexdigest()] = bundle, min(map(int, slots))
    return archives


def compare(c, variant, archived):
    (m, k), (n, _) = c["shapes"]
    plan = c["alternatives"].get(variant, c["model"])
    imp = c["implementations"][variant]
    report, spec = source_models(m, n, k)
    target = plan["strategy"]
    fields = {key: value for key, value in target.items() if key != "tile_sizes"}
    prototype = next(st for st in generate_candidate_strategies(spec) if
                     all(getattr(st, key) == value for key, value in fields.items() if key != "edge_residences")
                     and json.loads(json.dumps(st.edge_residences)) == fields["edge_residences"])
    strategy = replace(prototype, tile_sizes=tuple(map(tuple, target["tile_sizes"])))
    dag = next(d for d in spec.candidate_dags if d.dag_id == strategy.dag_id)
    timings = [sum(e["duration_us"] for e in call) for call in imp["invocations"]]
    measured = median(timings)
    events = imp["invocations"][min(range(len(timings)), key=lambda i: abs(timings[i] - measured))]
    _, _, _, occ = check_constraints_and_occupancy(spec, dag, strategy, MODEL.profile,
                                                   compiled_resources=resources(events[0]))
    def price(s):
        _, _, [stage] = evaluate_strategy_cost(spec, dag, s, occ, MODEL.profile, force_unfused_stages=True)
        return stage, round(stage.stage_total_us - stage.launch_sync_us, 3)
    native_stage, native = price(strategy)
    bundle, slots = archived[imp["compiler"]["ttgir"]["sha256"]]
    observed = read_lowering(bundle)
    observed["buffered_panels"] = slots
    tk = strategy.tile_sizes[-1][1]
    lowered_strategy = replace(strategy, movement_engine=MovementEngine.LDG_STS)
    spec.tags["compiled_matrix_loops"] = {dag.stages[0].stage_id: observed}
    try:
        stage, estimate = price(lowered_strategy)
    finally:
        del spec.tags["compiled_matrix_loops"]
    counters = imp["counters"]["sdk_counts"]
    loads = sum(stage.matrix_loop["global_wave_loads_by_lane_bytes"].values())
    details = dict(previous_forecast_us=plan["predicted_body_us"], hardware_candidate_us=native,
                   current_source_winner={"device_body_us": report["device_body_us"],
                                          "strategy": report["selected"]["strategy"]},
                   hardware_candidate=native_stage.matrix_loop, compiled_stage=asdict(stage),
                   reconstructed_global_load_requests=loads,
                   measured_global_load_requests=counters["global_load_requests"], profiled_inst_executed=counters["inst_executed"])
    return {"case_id": f"m{m}-kpanel{tk}", "op": "bf16 projection / compiled mcTriton",
            "shapes": c["shapes"], "dtype": "bf16",
            "actual": {"events": events, "samples_us": timings, "details": {"counters": counters}},
            "prediction": {"predicted_us": estimate, "policy": "编译后回放，固定实测资源和搬运路径",
                           "events": [{"name": "矩阵乘 · 目标 LLVM 循环", "start_us": 0, "duration_us": estimate, "details": details}]},
            "analysis": f"K 分块 {tk}。按循环和预取重建 {int(loads):,} 条 wave 全局读，硬件计数 {counters['global_load_requests']:,}。"
                        f"此版通用硬件候选 {native:.3f} µs，编译后回放 {estimate:.3f} µs，实测 {measured:.3f} µs。"}


if __name__ == "__main__":
    raw = DATA / "k-panel-control-raw.json.gz"
    with gzip.open(raw, "rt") as f:
        suite = json.load(f)
    index = artifact_index(DATA / "triton-71129-compiler.tar.gz")
    cases = [compare(c, variant, index) for c in suite["cases"] for variant in ("triton_tile", "triton_swap_k")]
    result = dict(round_id="gemm-issue-replay", description="从目标 LLVM 循环与预取重建四组 GEMM 的全局读请求",
                  device=suite["device"], notes=["动态请求计数采用整核口径，计数器与 Kineto 各自独立采集。",
                  "原生 BF16 MMA 的运算量与吞吐来自硬件档案。整核动态指令总数取自 PMU，LLVM 地址计算、掩码和寄存器操作只用于定位。",
                  "硬件候选按输出片段分配矩阵 wave，编译产物可使多个 wave 重复计算同一片段。"], cases=cases)
    (ROOT / "build/operator_rounds/gemm-issue-replay.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for case in cases:
        print(case["analysis"])
