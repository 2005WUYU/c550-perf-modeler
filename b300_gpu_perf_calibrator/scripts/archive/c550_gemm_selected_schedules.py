"""Apply rolling/grouped loads and scalar/packed stores to the initially selected tile."""
import argparse
import ctypes
import gzip
from hashlib import sha256
import json
from pathlib import Path
import torch
import c550_native_panel as native
from c550_gemm_producer_control import compiled_opcodes
from c550_grouped_pipeline_98731 import render_grouped
from c550_native_feed_replay import check
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile,representative


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--native", action="store_true", help="Include the library projection and exact integer check")
    options = args.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    data=Path(__file__).resolve().parent
    cases=json.load(gzip.open(data/"selected-controls.json.gz"))["cases"]
    configs=list(dict.fromkeys(tuple(cfg) for c in cases for cfg in c["programs"].values()))
    src=Path.cwd()/"selected-source.cu"
    src.write_text(render_grouped(native.SOURCE.read_text()))
    native.SOURCE=src
    lib,meta=native.compile_library(configs)
    rt=ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    stream=torch.cuda.current_stream().cuda_stream
    archive=dict(plan_sha256=sha256((data/"selected-controls.json.gz").read_bytes()).hexdigest(),cases=[])
    for entry in cases:
        m,n,k=entry["dims"]
        rng=torch.Generator().manual_seed(entry["seed"])
        a,b=(torch.randn(*s,generator=rng).bfloat16() for s in ((m,k),(n,k)))
        x,w=a.cuda(),b.cuda()
        y=torch.empty((m,n),dtype=torch.bfloat16,device="cuda")
        ops={name:native.launcher(lib,configs.index(tuple(cfg)),x,w,y,stream)
             for name,cfg in entry["programs"].items()}
        if options.native:
            ops["native"] = lambda: torch.mm(x, w.T, out=y)
        ref=(a.double()@b.double().T).bfloat16().cuda()
        numeric,columns={},{}
        original=None
        for name,f in ops.items():
            rt.mcGetLastError()
            y.fill_(float("nan"))
            f()
            numeric[name]=check(y,ref,1e-5,.016)
            if original is None:
                original=y.clone()
            columns[name]=int((original!=y).sum())
        traces=profile(ops,21)
        results={}
        for name,f in ops.items():
            def run():
                rt.mcGetLastError()
                f()
            counters=sample_pmu(torch,run,torch.cuda.synchronize,2,("global_load_requests","shared_load_transactions","global_store_requests"))
            t,samples,rep=representative(traces[name])
            results[name]=dict(median_us=t,samples_us=samples,representative=rep,counters=counters,invocations=traces[name])
        integer = {}
        if options.native:
            a,b = (torch.randint(-1,2,s,generator=rng).bfloat16() for s in ((m,k),(n,k)))
            x.copy_(a)
            w.copy_(b)
            reference = (a.double() @ b.double().T).bfloat16().cuda()
            for name, calc in ops.items():
                rt.mcGetLastError()
                y.fill_(float("nan"))
                calc()
                integer[name] = check(y, reference, 1e-5, .016)
        archive["cases"].append(dict(dims=[m,n,k],profiles=results,numeric=numeric,
                                     integer=integer,different_vs_selected=columns))
        with gzip.open("secondary.json.gz","wt") as f:
            json.dump(archive,f,separators=(",",":"))
        print(entry["dims"],{n:v["median_us"] for n,v in results.items()},flush=True)
    compiled_opcodes(src,meta["gcc_major"])


if __name__=="__main__":
    main()
