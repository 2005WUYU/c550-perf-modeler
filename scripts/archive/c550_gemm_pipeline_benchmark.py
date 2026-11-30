"""Run pristine, non-instrumented GEMM timing controls on a single assigned C550."""
import ctypes
import gzip
import hashlib
import json
from pathlib import Path
import torch
import c550_native_panel as native
from c550_gemm_pipeline_residual import render
from c550_gemm_producer_control import compiled_opcodes
from c550_native_feed_replay import check
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative

DIAGNOSTIC = {"address_and_wait", "real_copy", "real_shared_feed", "reuse_tile_addresses",
              "reuse_two_panel_addresses"}


def main(renderer=render, diagnostics=DIAGNOSTIC):
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    path = Path("plan.json.gz")
    cases = json.load(gzip.open(path))["cases"]
    programs = list(dict.fromkeys(tuple(p) for case in cases for p in case["programs"].values()))
    src = Path.cwd()/"loops.cu"
    src.write_text(renderer(native.SOURCE.read_text()))
    native.SOURCE=src
    lib, compiler = native.compile_library(programs)
    for field in ("native-panel.ll",):
        Path(field).unlink()
    stream = torch.cuda.current_stream().cuda_stream
    rt = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    archive = dict(plan_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),compiler=compiler,
                   device=str(torch.cuda.get_device_properties(0)),cases=[])
    for c in cases:
        m,n,k=c["dims"]
        rng=torch.Generator().manual_seed(c["seed"])
        a,b=(torch.randn(*s,generator=rng).bfloat16() for s in ((m,k),(n,k)))
        x,w=a.cuda(),b.cuda()
        y=torch.empty((m,n),device="cuda",dtype=torch.bfloat16)
        storage={k:(x,w)}
        pitches={tag:c.get("runtime_pitch",{}).get(tag,cfg[29] if len(cfg)>29 else k)
                 for tag,cfg in c["programs"].items()}
        for pitch in pitches.values():
            if pitch not in storage:
                storage[pitch]=(torch.empty((m,pitch),device="cuda",dtype=torch.bfloat16)[:,:k],
                                torch.empty((n,pitch),device="cuda",dtype=torch.bfloat16)[:,:k])
        ops={}
        for tag,cfg in c["programs"].items():
            pitch=pitches[tag]
            av,bv=storage[pitch]
            index=programs.index(tuple(cfg))
            ops[tag]=native.launcher(lib,index,av,bv,y,stream)
            if tag in c.get("runtime_pitch",{}):
                # This kernel specializes logical K in the template and uses
                # the final scalar argument only for the physical row stride.
                entry=getattr(lib,f"launch_{index}")
                args=(av.data_ptr(),bv.data_ptr(),y.data_ptr(),m,n,pitch,stream)
                def at_pitch(kernel=entry,params=args):
                    if kernel(*params):
                        raise RuntimeError("Dynamic-pitch GEMM launch failed")
                ops[tag]=at_pitch
        ops["native"]=lambda:torch.mm(x,w.T,out=y)
        result = dict(dims=[m,n,k], seed=c["seed"],numeric={},timings={})
        for label in ("gaussian","integer"):
            if label == "integer":
                a,b=(torch.randint(-1,2,s,generator=rng).bfloat16() for s in ((m,k),(n,k)))
                x.copy_(a)
                w.copy_(b)
            for pitch,(av,bv) in storage.items():
                if pitch!=k:
                    av.copy_(a)
                    bv.copy_(b)
            reference=(a.double()@b.double().T).bfloat16().cuda()
            result["numeric"][label]={}
            for tag,run in ops.items():
                if tag in diagnostics:
                    continue
                rt.mcGetLastError()
                y.fill_(float("nan"))
                run()
                result["numeric"][label][tag]=check(y,reference,1e-5,.016)
            if label!="gaussian":
                continue
            traces=profile(ops,21)
            for tag,run in ops.items():
                def launch():
                    rt.mcGetLastError()
                    run()
                ctr=sample_pmu(torch,launch,torch.cuda.synchronize,2,
                    ("global_load_requests","shared_load_transactions","global_store_requests",
                     "l2_read_transactions","dram_read_transactions","inst_executed"))
                us,samples,rep=representative(traces[tag])
                result["timings"][tag]=dict(median_us=us,samples_us=samples,representative=rep,
                                           counters=ctr,invocations=traces[tag])
        archive["cases"].append(result)
        with gzip.open("measure.json.gz","wt") as f:
            json.dump(archive,f,separators=(",",":"))
        print(c["dims"], {t:r["median_us"] for t,r in result["timings"].items()},flush=True)
    compiled_opcodes(src,compiler["gcc_major"])


if __name__=="__main__":
    main()
