"""Time the selected GEMM and a matched 2x2 factorial of wave ownership and FP32 carry."""
import ctypes
import gzip
import hashlib
import json
from pathlib import Path

import torch
import c550_native_panel as native
from c550_gemm_producer_control import compiled_opcodes
from c550_grouped_pipeline_98731 import render_grouped
from c550_native_feed_replay import check
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative


def main():
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    root = Path.cwd()
    plan_path = root/"plans.json.gz"
    plan = json.load(gzip.open(plan_path))
    configs = [row["selected_config"] for row in plan["cases"]]
    depths = plan.get("panel_depths", [128])
    common = render_grouped(native.SOURCE.read_text())
    if 256 in depths:
        common = "#define C550_COMPARE_PANEL_DEPTH 1\n" + common
    controls = Path(__file__).with_name("c550_wave_partition.cu").read_text()
    generated = root/"experiment.cu"
    generated.write_text(common + "\n" + controls.replace('#include "operator_native_panel.cu"', ""))
    native.SOURCE = generated
    lib, compiler = native.compile_library(configs)
    variants = ("output_matrix", "within_cta_k_matrix", "output_vector", "within_cta_k_vector")
    labels = ([f"k{depth}-{variant}" for depth in depths for variant in variants]
              if len(depths) > 1 else variants)
    for i in range(len(labels)):
        setattr(lib, "launch_wave"+str(i), getattr(lib, "wave_"+str(i)))
    data = dict(plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                device=str(torch.cuda.get_device_properties(0)),device_count=torch.cuda.device_count(),
                torch=torch.__version__, compiler=compiler, cases=[])
    runtime = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    stream = torch.cuda.current_stream().cuda_stream
    for index, case in enumerate(plan["cases"]):
        m,n,k = case["dims"]
        rng = torch.Generator().manual_seed(plan.get("input_seed",98941)+index)
        a, w = (torch.randn(*s,generator=rng).bfloat16() for s in ((m,k),(n,k)))
        x, weight = a.cuda(), w.cuda()
        y = torch.empty((m,n),dtype=torch.bfloat16,device="cuda")
        runners = {"native":lambda:torch.mm(x,weight.T,out=y), "selected":native.launcher(lib,index,x,weight,y,stream)}
        for j,label in enumerate(labels):
            runners[label] = native.launcher(lib,"wave"+str(j),x,weight,y,stream)
        sample = dict(dims=[m,n,k], profiles={}, numeric={})
        def compare(ref, name, atol, rtol):
            for label, run in runners.items():
                runtime.mcGetLastError()
                y.fill_(float("nan"))
                run()
                sample["numeric"].setdefault(label,{})[name] = check(y,ref,atol,rtol)
        ref = (a.double() @ w.double().T).bfloat16().cuda()
        precision = case["contract"]["precision"]
        compare(ref, "gaussian_fp64", precision["atol"], precision["rtol"])
        traces = profile(runners,21)
        for label, run in runners.items():
            def issue():
                runtime.mcGetLastError()
                run()
            counters = sample_pmu(torch, issue, torch.cuda.synchronize, 3,
                                  ("global_load_requests","shared_load_transactions","global_store_requests"))
            center, samples, typical = representative(traces[label])
            sample["profiles"][label] = dict(median_us=center,samples_us=samples,representative=typical,
                                             counters=counters,invocations=traces[label])
        a, w = (torch.randint(-1,2,s,generator=rng).bfloat16() for s in ((m,k),(n,k)))
        x.copy_(a)
        weight.copy_(w)
        compare((a.double()@w.double().T).bfloat16().cuda(), "exact_integer", 0,0)
        data["cases"].append(sample)
        print(case["dims"],{k:v["median_us"] for k,v in sample["profiles"].items()},flush=True)
        with gzip.open("replay.json.gz","wt") as f:
            json.dump(data,f,separators=(",",":"))
    summary = compiled_opcodes(generated,compiler["gcc_major"])
    with gzip.open("isa-summary.json.gz","wt") as f:
        json.dump(summary,f,separators=(",",":"))


if __name__ == "__main__":
    main()
