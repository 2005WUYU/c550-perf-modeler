"""Profile paired and scalar shared operands on the same selected GEMM tile and buffers."""
import ctypes
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

import torch

import c550_native_panel as native
from c550_grouped_pipeline_98731 import panel_variant, render_grouped
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile


def check(actual, reference, atol, rtol):
    error = (actual.float() - reference.float()).abs()
    close = error <= atol + rtol * reference.float().abs()
    return dict(outside_tolerance=int((~close).sum()), different=int((actual != reference).sum()),
                finite=bool(actual.isfinite().all()), max_abs=float(error.max()), elements=actual.numel())


def measure(plans, out, accumulation_control=False):
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    manifest = json.load(gzip.open(plans))
    if accumulation_control:
        for case in manifest["cases"]:
            packed = case["programs"]["lds128"]
            case["programs"] = {"lds128": packed, "vector_carry": panel_variant(packed, accumulation=1),
                                "compensated_carry": panel_variant(packed, accumulation=2)}
    configs = list(dict.fromkeys(tuple(cfg) for row in manifest["cases"] for cfg in row["programs"].values()))
    generated = Path("packed-panel.cu").resolve()
    generated.write_text(render_grouped(native.SOURCE.read_text()))
    native.SOURCE = generated
    library, compiler = native.compile_library(configs)
    data = dict(accumulation_control=accumulation_control, device=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid),
                plan_sha256=hashlib.sha256(plans.read_bytes()).hexdigest(), torch=torch.__version__,
                compiler=compiler, generated_sha256=hashlib.sha256(generated.read_bytes()).hexdigest(), cases=[])
    rt = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    for index, case in enumerate(manifest["cases"]):
        m, n, k = case["dims"]
        generator = torch.Generator().manual_seed(98931 + index)
        a = torch.randn(m,k,generator=generator).bfloat16()
        b = torch.randn(n,k,generator=generator).bfloat16()
        x, weight = a.cuda(), b.cuda()
        output = torch.empty((m,n),dtype=torch.bfloat16,device="cuda")
        operations = {"native": lambda: torch.mm(x,weight.T,out=output)}
        for name, cfg in case["programs"].items():
            operations[name] = native.launcher(library, configs.index(tuple(cfg)), x, weight, output,
                                               torch.cuda.current_stream().cuda_stream)
        row = dict(dims=case["dims"], selected=case["selected"], gaussian_fp64={}, integer_fp64={}, profiles={})
        precision = case["contract"]["precision"]
        reference = (a.double() @ b.double().T).bfloat16().cuda()
        for name, fn in operations.items():
            output.fill_(float("nan"))
            fn()
            row["gaussian_fp64"][name] = check(output,reference,precision["atol"],precision["rtol"])
        traces = profile(operations, 21)
        for name, fn in operations.items():
            def execute():
                rt.mcGetLastError()
                fn()
            counters = sample_pmu(torch, execute, torch.cuda.synchronize, 3,
                                  ("shared_load_transactions","global_load_requests","global_store_requests"))
            samples = [sum(e["duration_us"] for e in inv) for inv in traces[name]]
            row["profiles"][name] = dict(us=median(samples), invocations=traces[name], samples_us=samples, pmu=counters)
        a = torch.randint(-1,2,a.shape,generator=generator).bfloat16()
        b = torch.randint(-1,2,b.shape,generator=generator).bfloat16()
        x.copy_(a)
        weight.copy_(b)
        exact = (a.double() @ b.double().T).bfloat16().cuda()
        for name, fn in operations.items():
            rt.mcGetLastError()
            output.fill_(float("nan"))
            fn()
            row["integer_fp64"][name] = check(output,exact,0,0)
        data["cases"].append(row)
        with gzip.open(out, "wt") as f:
            json.dump(data, f, separators=(",", ":"))
        print(case["dims"], {n:p["us"] for n,p in row["profiles"].items()},flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--accumulation-control", action="store_true")
    args = parser.parse_args()
    measure(args.plans, args.output, args.accumulation_control)
