"""Collect small inference workloads on one selected C550. All outputs are local to --out."""
import argparse
import gzip
import json
import random
import socket
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def cases_for_seed(seed):
    """Shapes describe logical inputs. Linear stores its weight in [N,K] layout."""
    rng = random.Random(seed)
    rows = rng.sample([7, 16, 31, 48, 65, 96, 128], 3)
    widths = rng.sample([769, 1024, 1536, 2048, 3072, 4096, 5120], 3)
    cases = []
    for index, (m, width) in enumerate(zip(rows, widths)):
        op = ("mul", "add", "softmax")[index]
        dense = [m, width]
        inputs = [dense] if op == "softmax" else [dense, [width] if index == 0 else dense]
        cases.append((op, inputs, "bf16"))
        cases.append(("sum", [dense], "fp32"))
    affine = [[rows[-1], widths[-1]], [widths[-1]], [widths[-1]]]
    for op in ("mul_add", "fused_mul_add"):
        cases.append((op, affine, "fp32"))
    for m in (8, 16, 32):
        n, k = rng.choice([(5120, 5120), (5120, 12800), (25600, 5120)])
        cases.append(("linear", [[m, k], [n, k]], "bf16"))
    for size in rng.sample([8192, 16384, 65536, 131072, 262144, 1048576, 4194304], 4):
        cases.append(("d2d", [[size]], "uint8"))
    return cases


def make_work(torch, op, shapes, dtype):
    tensors = [torch.randn(s, device="cuda", dtype=dtype) if dtype.is_floating_point else
               torch.empty(s, device="cuda", dtype=dtype).fill_(23) for s in shapes]
    if op == "linear":
        x, weight = tensors
        def project():
            return torch.mm(x, weight.T)
        rows = sorted({0, x.shape[0] // 2, x.shape[0] - 1})
        cols = sorted({0, weight.shape[0] // 2, weight.shape[0] - 1})
        reference = x[rows].cpu().double() @ weight[cols].cpu().double().T
        observed = project()[rows][:, cols].cpu().double()
        rounded_reference = reference.to(dtype).double()
        torch.testing.assert_close(observed, rounded_reference, atol=0.125, rtol=0.02)
        return project, {"reference": "CPU FP64 accumulation, rounded to output dtype",
                         "sampled_rows": rows, "sampled_cols": cols,
                         "max_abs_error": (observed - rounded_reference).abs().max().item()}
    if op == "d2d":
        dest = torch.empty_like(tensors[0])
        return lambda: dest.copy_(tensors[0]), {"payload_bytes": dest.numel(), "layout": "contiguous"}
    if op in ("mul_add", "fused_mul_add"):
        x, scale, bias = tensors
        def eager():
            return x * scale + bias
        if op == "mul_add":
            return eager, {}
        from operator_triton_kernels import affine
        result = affine(x, scale, bias)
        expected = eager()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        return lambda: affine(x, scale, bias), {"max_abs_error": (expected - result).abs().max().item()}
    functions = {"mul": lambda: torch.mul(*tensors), "add": lambda: torch.add(*tensors),
                 "softmax": lambda: tensors[0].softmax(-1), "sum": lambda: tensors[0].sum(-1)}
    return functions[op], {}


def collect(torch, spec, repeats):
    op, shapes, dtype = spec
    work, details = make_work(torch, op, shapes, {"bf16": torch.bfloat16, "fp32": torch.float32,
                                                "uint8": torch.uint8}[dtype])
    capture = profile_work(torch, work, repeats)
    return {"op": op, "shapes": shapes, "dtype": dtype, "details": details, **capture}


def profile_work(torch, work, repeats):
    """Capture a preallocated callable and keep Kineto's runtime/device correlation keys."""
    for _ in range(5):
        work()
    torch.cuda.synchronize()
    markers = [f"operator_sample/{i}" for i in range(repeats)]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        for mark in markers:
            with torch.profiler.record_function(mark):
                result = work()
    torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(trace))
        trace_events = json.loads(trace.read_bytes())["traceEvents"]
    # Retain enough Kineto metadata to re-correlate the asynchronous launches offline.
    compact = [e for e in trace_events if e.get("cat") in {
        "kernel", "gpu_memcpy", "gpu_memset", "cuda_runtime", "cpu_op", "user_annotation"}]
    return {"trace_events": compact, "markers": markers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases-from", type=Path, help="run the IO contracts saved in a forecast")
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    import torch
    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    props = torch.cuda.get_device_properties(0)
    result = {"seed": args.seed, "host": socket.gethostname(), "device": props.name,
              "device_uuid": str(getattr(props, "uuid", "")), "torch": torch.__version__,
              "captured_at": datetime.now(timezone.utc).isoformat(), "cases": []}
    cases = cases_for_seed(args.seed)
    if args.cases_from:
        contracts = json.loads(args.cases_from.read_text())["cases"]
        cases = [(c["op"], c["shapes"], c["dtype"]) for c in contracts]
    for spec in cases:
        result["cases"].append(collect(torch, spec, args.repeats))
        print(spec, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt") as out:
        json.dump(result, out, separators=(",", ":"))


if __name__ == "__main__":
    main()
