"""Paired compiled zero, sparse stores and runtime-zero input train, with PMU reads."""
import ctypes
import gzip
import json
import subprocess
from pathlib import Path
import torch
from c550_source_candidates import trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


def main():
    gcc=subprocess.check_output(["g++","-dumpversion"],text=True).strip().split(".")[0]
    base=["mxcc","-gcc-version="+gcc,"-x","maca","-std=c++17","-O3","-fPIC","-shared"]
    subprocess.run(base+[str(Path(__file__).with_suffix(".cu")),"-lmcruntime","-o","baseline.so"],check=True)
    lib=ctypes.CDLL(str(Path("baseline.so").resolve()))
    lib.baseline.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
    chain=ctypes.CDLL(str(Path("chain.so").resolve()))
    chain.run.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*5+[ctypes.c_void_p]
    stream=torch.cuda.current_stream().cuda_stream
    out=torch.empty(104,1024,device="cuda")
    x=torch.ones(2*65536*8,dtype=torch.bfloat16,device="cuda")
    table=torch.arange(128,dtype=torch.int,device="cuda")
    cases=[]
    for grid in (1,17,73,104):
        for waves in (1,8):
            methods={name:lambda m=m:lib.baseline(out.data_ptr(),m,waves,grid,stream)
                     for m,name in enumerate(("empty","one_store","wave_store","wave_tree","constant_wave_pitch","dynamic_one_pitch","constant_one_pitch"))}
            for k,mode,a,b in (("dynamic_zero",0,0,0),("cached_zero",6,0,0),("cached_8_2",6,8,2)):
                methods[k]=lambda m=mode,first=a,second=b:chain.run(x.data_ptr(),table.data_ptr(),out.data_ptr(),
                                                                   m,first,second,waves,grid,stream)
            tags,raw=trace_pair(methods,13,before_each=methods["wave_tree"])
            inv=extract_invocations(raw,[k for g in tags.values() for k in g])
            calls={k:[inv[x] for x in tags[k]] for k in methods}
            pmu={}
            if grid==73 and waves==8:
                for k,fn in methods.items():
                    pmu[k]=sample_pmu(torch,fn,lambda:(methods["wave_tree"](),torch.cuda.synchronize()),3,
                                      ("global_load_requests","global_store_requests","shared_load_transactions"))
            cases.append(dict(grid=grid,waves=waves,calls=calls,pmu=pmu))
    with gzip.open("geometry.json.gz","wt") as f:json.dump(cases,f,separators=(",",":"))


if __name__=="__main__": main()
