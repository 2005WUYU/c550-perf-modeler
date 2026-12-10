"""Capture full candidate/controls with and without phase timestamps on C550."""
import ctypes
import gzip
import hashlib
import json
from math import ceil
from pathlib import Path

import torch
import c550_native_panel as native
from c550_gemm_producer_control import compiled_opcodes
from c550_grouped_pipeline_98731 import render_grouped
from c550_native_feed_replay import check
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative


def controlled(lib,span,order,x,w,y,stream,stamp=None):
    fn=getattr(lib,f"overlap_{span}_{order}")
    fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*3+[ctypes.c_void_p]*2
    args=(x.data_ptr(),w.data_ptr(),y.data_ptr(),x.shape[0],w.shape[0],x.shape[1],stream,
          stamp.data_ptr() if stamp is not None else None)
    def run():
        code=fn(*args)
        if code:
            raise RuntimeError(f"GPU launch returned {code}")
    return run


def phases(times, order):
    # Every difference uses one wave's own clock. No multi-CU clock alignment.
    diffs=dict(first_publish=(0,1),barrier_arrival_window=(1,2),shared_read_issue=(2,3),
               first_fold_with_dependencies=(3,4),second_half_mma=(5,6),
               whole_exchange_and_last_mma=(0,8))
    if order=="serial":
        diffs["first_exchange"]=(0,4)
    result={}
    def moments(x):
        vals=x.flatten()
        return {"p10":float(vals.quantile(.1)), "p50":float(vals.median()),"p90":float(vals.quantile(.9))}
    for name,(begin,end) in diffs.items():
        samples=(times[...,end]-times[...,begin]).double()
        result[name]=moments(samples)
    if order=="serial":
        exchange=(times[...,4]-times[...,0]).double()
        mma=(times[...,6]-times[...,5]).double()
        result["overlap_upper_if_whole_first_exchange_independent"]=moments(torch.minimum(exchange,mma))
        # The actual schedule only moves MMA after publication or after loads;
        # min(stage,mma) bounds removable time for that window on this serial trace.
        for name,interval in (("publication_to_barrier",times[...,2]-times[...,1]),
                              ("shared_read_to_fold",times[...,4]-times[...,3])):
            result["window_overlap_ceiling_"+name]=moments(torch.minimum(mma,interval.double()))
    return result


def main():
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    root=Path.cwd()
    plan=json.load(gzip.open("plans.json.gz"))
    src=root/"experiment.cu"
    src.write_text(render_grouped(native.SOURCE.read_text())+
                   "\n"+Path(__file__).with_name("c550_gemm_overlap.cu").read_text())
    native.SOURCE=src
    lib,compiler=native.compile_library([r["selected_config"] for r in plan["cases"]])
    rt=ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    stream=torch.cuda.current_stream().cuda_stream
    capture=dict(device=str(torch.cuda.get_device_properties(0)),torch=torch.__version__,compiler=compiler,
                 plan_sha256=hashlib.sha256(Path("plans.json.gz").read_bytes()).hexdigest(),cases=[])
    clock_records=[]
    for idx,entry in enumerate(plan["cases"]):
        m,n,k=entry["dims"]
        gen=torch.Generator().manual_seed(entry["seed"])
        a,b=(torch.randn(*s,generator=gen).bfloat16() for s in ((m,k),(n,k)))
        x,w=a.cuda(),b.cuda()
        y=torch.empty((m,n),device="cuda",dtype=torch.bfloat16)
        fns={"native":lambda:torch.mm(x,w.T,out=y), "selected":native.launcher(lib,idx,x,w,y,stream)}
        for span in plan["spans"]:
            for order,name in enumerate(plan["orders"]):
                fns[f"{span}-{name}"]=controlled(lib,span,order,x,w,y,stream)
        record=dict(dims=[m,n,k],numeric={},profiles={},clock={},paired_numerical={},seed=entry["seed"])
        for kind in ("gaussian","integer"):
            if kind=="integer":
                a,b=(torch.randint(-1,2,s,generator=gen).bfloat16() for s in ((m,k),(n,k)))
                x.copy_(a)
                w.copy_(b)
            ref=(a.double()@b.double().T).bfloat16().cuda()
            results={}
            for tag,fn in fns.items():
                rt.mcGetLastError()
                y.fill_(float("nan"))
                fn()
                results[tag]=y.clone()
            tol=entry["contract"]["precision"]
            record["numeric"][kind]={tag:check(out,ref,tol["atol"],tol["rtol"]) for tag,out in results.items()}
            record["paired_numerical"][kind]={f"{span}-{name}":int(torch.count_nonzero(
                results[f"{span}-{name}"]!=results[f"{span}-serial"])) for span in plan["spans"] for name in plan["orders"][1:]}
            del results
            if kind!="gaussian":
                continue
            invocations=profile(fns,21)
            for tag,fn in fns.items():
                def execute():
                    rt.mcGetLastError()
                    fn()
                counters=sample_pmu(torch,execute,torch.cuda.synchronize,2,
                                    ("global_load_requests","shared_load_transactions","global_store_requests"))
                t,samples,rep=representative(invocations[tag])
                record["profiles"][tag]=dict(median_us=t,representative=rep,samples_us=samples,
                                             counters=counters,invocations=invocations[tag])
            for span in plan["spans"]:
                groups=ceil(ceil(k/256)/span)
                for order,name in enumerate(plan["orders"]):
                    ticks=torch.empty((ceil(m/32)*ceil(n/64),groups,4,9),dtype=torch.int64,device="cuda")
                    clocked=controlled(lib,span,order,x,w,y,stream,ticks)
                    for _ in range(3):
                        rt.mcGetLastError()
                        clocked()
                    host=ticks.cpu()
                    record["clock"][f"{span}-{name}"]=phases(host,name)
                    # Raw same-wave relative counters, enough to reconstruct every interval.
                    clock_records.append(dict(dims=[m,n,k],span=span,order=name,
                                              relative_cycles=(host-host[...,:1]).tolist()))
        capture["cases"].append(record)
        with gzip.open("replay.json.gz","wt") as dest:
            json.dump(capture,dest,separators=(",",":"))
        print(entry["dims"],{n:r["median_us"] for n,r in record["profiles"].items()},flush=True)
    with gzip.open("clock.json.gz","wt") as f:
        json.dump(clock_records,f,separators=(",",":"))
    compiled_opcodes(src,compiler["gcc_major"])


if __name__=="__main__":
    main()
