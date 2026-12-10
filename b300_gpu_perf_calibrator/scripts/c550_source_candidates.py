"""Run two saved source-level plans on the selected C550, with a paired eager trace."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import socket
import tempfile

import torch
import triton
import triton.language as tl
from operator_panel_gemm import make_launch


@triton.jit
def gate_tile(x, gate, skip, out, M: tl.constexpr, N: tl.constexpr, TM: tl.constexpr, TN: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(1) * TM + tl.arange(0, BM)
    cols = tl.program_id(0) * TN + tl.arange(0, BN)
    offsets = rows[:, None] * N + cols[None, :]
    valid = (rows[:, None] < M) & (cols[None, :] < N)
    valid = valid & (tl.arange(0, BM)[:, None] < TM) & (tl.arange(0, BN)[None, :] < TN)
    xval = tl.load(x + offsets, valid, 0.0).to(tl.float32)
    gval = tl.load(gate + offsets, valid, 0.0).to(tl.float32)
    bias = tl.load(skip + cols, (cols < N) & (tl.arange(0, BN) < TN), 0.0).to(tl.float32)
    sigmoid = tl.sigmoid(gval).to(tl.bfloat16).to(tl.float32)
    product = (xval * sigmoid).to(tl.bfloat16).to(tl.float32)
    tl.store(out + offsets, product + bias[None, :], valid)


def bind_gate(inputs, out, plan, wave_size):
    x, gate, skip = inputs.values()
    m, n = x.shape
    tm, tn = (size for _, size in plan["tile_sizes"])
    grid = (triton.cdiv(n, tn), triton.cdiv(m, tm))
    def launch():
        return gate_tile[grid](x, gate, skip, out, m, n, tm, tn,
                               triton.next_power_of_2(tm), triton.next_power_of_2(tn),
                               num_warps=plan["block_threads"] // wave_size,
                               num_stages=plan["pipeline_stages"], enable_fp_fusion=False)
    return launch


def compiler_record(compiled):
    result = {}
    for key in ("ttir", "ttgir", "llir", "asm"):
        if key not in compiled.asm:
            continue
        code = str(compiled.asm[key])
        result[key] = {
            "sha256": hashlib.sha256(code.encode()).hexdigest(),
            "markers": [line.strip()[:300] for line in code.splitlines()
                        if any(word in line.lower() for word in ("mma", "bsm", "swizzle", "num-warps", "exp2",
                                                                "truncf", "cvt", "sharedlayout"))][:18],
        }
    return result


def trace_pair(operations, repeats, *, before_each=None):
    for _ in range(5):
        for work in operations.values():
            work()
    torch.cuda.synchronize()
    markers = {name: [] for name in operations}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        for i in range(repeats):
            order = list(operations) if i % 2 == 0 else list(reversed(operations))
            for name in order:
                if before_each:
                    before_each()
                mark = f"{name}/{i}"
                markers[name].append(mark)
                with torch.profiler.record_function(mark):
                    operations[name]()
    torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_bytes())["traceEvents"]
    return markers, [e for e in events if e.get("cat") in {"kernel","gpu_memcpy","gpu_memset","cuda_runtime",
                                                          "cpu_op","user_annotation"}]


def quality(out, reference, precision):
    delta = (out.float() - reference.float()).abs()
    return {"matches_contract": out.shape == reference.shape and out.dtype == reference.dtype,
            "max_abs_error": delta.max().item(), "differing_elements": int((out != reference).sum().item()),
            "allclose": torch.allclose(out, reference, atol=precision["atol"], rtol=precision["rtol"]),
            "atol": precision["atol"], "rtol": precision["rtol"]}


def measure(case, prediction, seed, wave, repeats):
    generator = torch.Generator().manual_seed(seed)
    cpu = {k: torch.randn(sig["shape"], generator=generator).to(torch.bfloat16) for k, sig in case["inputs"].items()}
    inputs = {k: tensor.cuda() for k, tensor in cpu.items()}
    namespace = {"torch": torch}
    exec(compile(case["code"], case["case_id"], "exec"), namespace)
    fn = namespace[case["op"]]
    def eager():
        return fn(**inputs)
    reference = eager()
    out = torch.empty_like(reference)
    plan = prediction["selected"]["strategy"]
    evidence = {}
    if case["op"] == "linear_relu":
        launch = make_launch(inputs["x"], inputs["weight"], out, plan, wave, bias_relu=inputs["bias"])
        x, weight, bias = cpu.values()
        dot = x.double() @ weight.double().T
        joint = (dot + bias.double()).to(torch.bfloat16).relu()
        separate = (dot.to(torch.bfloat16).float() + bias.float()).to(torch.bfloat16).relu()
        observed = reference.cpu()
        evidence = {"fp64_joint_bias_differences_vs_eager": int((joint != observed).sum()),
                    "round_matmul_before_bias_differences_vs_eager": int((separate != observed).sum()),
                    "oracle_disagree_elements": int((joint != separate).sum())}
        binding = {"tile": "GEMM M/N/K tiles, group_m, warps, pipeline stages and split_k from the saved plan",
                   "epilogue": "Per-GEMM-CTA bias and ReLU on the accumulator; no distinct pointwise tile or explicit shared intermediate",
                   "memory_layout": "Triton backend chooses transfer instructions and shared-memory layout"}
    else:
        launch = bind_gate(inputs, out, plan, wave)
        binding = {"tile": "Pointwise row/column tile, warps and pipeline stages from the saved plan",
                   "precision": "Sigmoid and product each rounded to BF16 before the next primitive",
                   "memory_layout": "Triton backend chooses per-lane vectorization"}
    compiled = launch()
    accuracy = quality(out, reference, case["precision"])
    markers, events = trace_pair({"eager": eager, "candidate": launch}, repeats)
    return {"case_id":case["case_id"], "source_plan":plan, "markers":markers, "trace_events":events,
            "accuracy":accuracy, "compiler":compiler_record(compiled), "rounding_evidence":evidence,
            "implementation_scope":binding}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--forecast", type=Path, required=True)
    parser.add_argument("--case-ids", nargs="+", required=True)
    parser.add_argument("--wave-size", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    forecast_bytes = args.forecast.read_bytes()
    forecast = json.loads(forecast_bytes)
    by_id = {item["case_id"]: item["report"] for item in forecast["cases"]}
    torch.set_num_threads(1)
    prop = torch.cuda.get_device_properties(0)
    result = {"host":socket.gethostname(), "device":prop.name, "device_uuid":str(getattr(prop,"uuid","")),
              "torch":torch.__version__, "captured_at":datetime.now(timezone.utc).isoformat(),
              "manifest_sha256":hashlib.sha256(manifest_bytes).hexdigest(),
              "forecast_sha256":hashlib.sha256(forecast_bytes).hexdigest(), "cases":[]}
    if forecast["manifest_sha256"] != result["manifest_sha256"]:
        raise ValueError("forecast does not correspond to the supplied source manifest")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for i,case in enumerate(manifest["cases"]):
            if case["case_id"] not in args.case_ids:
                continue
            print(case["case_id"], flush=True)
            record = measure(case, by_id[case["case_id"]], manifest["seed"] + i, args.wave_size, args.repeats)
            result["cases"].append(record)
            with gzip.open(args.out,"wt") as dest:
                json.dump(result,dest,separators=(",",":"))


if __name__ == "__main__":
    main()
