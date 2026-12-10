"""Measure fill/drain and A -> B consumption using independent synthetic BF16 streams."""
import argparse
import ctypes
import gzip
import json
import random
import subprocess
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import torch
from c550_source_candidates import trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparse",action="store_true")
    parser.add_argument("--warm-program",action="store_true")
    parser.add_argument("--static-block",action="store_true")
    parser.add_argument("--long-trains", action="store_true", help="Extend the finite operand-train coordinates")
    args=parser.parse_args()
    sparse=args.sparse
    flags=["mxcc","-gcc-version="+subprocess.check_output(["g++","-dumpversion"],text=True).strip().split(".")[0],
           "-x","maca","-std=c++17","-O3"]
    if sparse: flags.append("-DSPARSE_SINK")
    if args.long_trains: flags.append("-DLONG_OPERAND_TRAIN")
    if args.static_block: flags.append("-DSTATIC_BLOCK")
    cu=str(Path(__file__).with_suffix(".cu"))
    subprocess.run(flags+[cu,"-fPIC","-shared","-lmcruntime","-o","chain.so"],check=True)
    subprocess.run(flags+[cu,"-maca-device-only","-S","-emit-llvm","-o","chain.ll"],check=True)
    lib=ctypes.CDLL(str(Path("chain.so").resolve()))
    lib.run.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*5+[ctypes.c_void_p]
    props=torch.cuda.get_device_properties(0)
    stream=torch.cuda.current_stream().cuda_stream
    pages=torch.arange(128,dtype=torch.int,device="cuda")
    data=torch.ones(2*65536*8,dtype=torch.bfloat16,device="cuda")
    names=("linear","indexed","linked","preloaded","cta_linked","cta_preloaded")
    if sparse: names += ("cached","cached_preloaded")
    rows=[]
    configs=list(product((1,17,73,104),(1,2,4,8)))
    random.Random(989631).shuffle(configs)
    for grid,waves in configs:
        out=torch.empty((grid,waves*64),device="cuda")
        methods={}
        first=(0,2,8,24,48,96,192) if args.long_trains else (0,2,8,24)
        second=(0,2,6,16,32) if args.long_trains else (0,2,6)
        for a,b in product(first,second):
            for m,kind in enumerate(names):
                if args.long_trains and not (kind=="linear" and a==b==0 or kind in ("linked","preloaded","cached","cached_preloaded")):
                    continue
                def launch(m=m,a=a,b=b):
                    status=lib.run(data.data_ptr(),pages.data_ptr(),out.data_ptr(),m,a,b,waves,grid,stream)
                    if status:raise RuntimeError(f"MACA status {status}")
                launch()
                # All operands are one; the lane-dependent multiplier and CTA maximum are exact.
                lanes=torch.arange(waves*64,device="cuda")
                mult=(lanes%8+1).float()/16
                local=a*8*mult
                peak=a*4 if m in (4,5) else 0
                weight=torch.exp2((local-peak)/256) if m>=2 else mult
                expected=local+b*8*weight
                actual=out[0]
                if sparse:
                    expected=expected.view(waves,64).sum(1)
                    actual=actual[:waves]
                assert torch.allclose(actual,expected,atol=1e-3,rtol=1e-5), (a,b,m)
                methods[f"{a},{b},{kind}"]=launch
        if args.warm_program:
            # Give every compiled variant the same residency condition: prime
            # with exactly that path immediately before its measured launch.
            # The nested markers exclude the priming call from the record.
            counters=dict.fromkeys(methods,-5)
            def matched(name, call):
                def run():
                    call()
                    with torch.profiler.record_function(f"primed/{name}/{counters[name]}"):
                        call()
                    counters[name]+=1
                return run
            paired={name:matched(name,call) for name,call in methods.items()}
            _,raw=trace_pair(paired,9)
            tags={name:[f"primed/{name}/{i}" for i in range(9)] for name in methods}
        else:
            tags,raw=trace_pair(methods,9)
        inv=extract_invocations(raw,[k for g in tags.values() for k in g])
        timing={k:[sum(e["duration_us"] for e in inv[m]) for m in marks] for k,marks in tags.items()}
        resources={k:{item:inv[marks[0]][0]["details"].get(item) for item in ("registers per thread","shared memory","grid","block")}
                   for k,marks in tags.items()}
        pmu={}
        if grid==73 and waves==8 and not args.long_trains:
            for k in ("8,2,linear","8,2,indexed","8,2,linked","8,2,preloaded","8,2,cta_linked","8,2,cta_preloaded"):
                call=methods[k]
                pmu[k]=sample_pmu(torch,call,lambda:(call(),torch.cuda.synchronize()),2,
                                  ("global_load_requests","shared_load_transactions"))
        rows.append(dict(grid=grid,waves=waves,device_samples_us=timing,resources=resources,pmu=pmu))
    with gzip.open("long.json.gz" if args.long_trains else "static.json.gz" if args.static_block else "hot.json.gz" if args.warm_program else "sparse.json.gz" if sparse else "chain.json.gz","wt") as f:
        json.dump(dict(device=props.name,uuid=str(props.uuid),finished=datetime.now(timezone.utc).isoformat(),cases=rows),f,separators=(",",":"))


if __name__=="__main__":main()
