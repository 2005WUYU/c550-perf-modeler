"""Matched total A and B reads, changing only the number of nonlinear on-chip carries."""
import ctypes
import gzip
import json
import subprocess
from itertools import product
from pathlib import Path
import torch
from c550_source_candidates import trace_pair
from perf_modeler.c550_harness.operator_trace import extract_invocations


def main():
    gcc=subprocess.check_output(["g++","-dumpversion"],text=True).strip().split(".")[0]
    subprocess.run(["mxcc","-gcc-version="+gcc,"-x","maca","-std=c++17","-O3","-fPIC","-shared",
                    str(Path(__file__).with_suffix(".cu")),"-lmcruntime","-o","panels.so"],check=True)
    lib=ctypes.CDLL(str(Path("panels.so").resolve()))
    lib.run.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*5+[ctypes.c_void_p]
    stream=torch.cuda.current_stream().cuda_stream
    x=torch.ones(2*65536*8,device="cuda",dtype=torch.bfloat16)
    ids=torch.arange(128,device="cuda",dtype=torch.int)
    output=torch.empty(104,8,device="cuda")
    results=[]
    for grid,waves in product((11,71),(1,8)):
        operations={}
        for a,b,parts in product((4,12,24),(4,8),(1,2,4)):
            def run(a=a,b=b,parts=parts):
                err=lib.run(x.data_ptr(),ids.data_ptr(),output.data_ptr(),waves,parts,a,b,grid,stream)
                if err:raise RuntimeError(f"MACA {err}")
            run()
            factor=(torch.arange(64,device="cuda")%8+1)/16
            local=8*(a//parts)*factor
            gold=(local+8*(b//parts)*torch.exp2(local/256)).sum()*sum(0.5**i for i in range(parts))
            assert torch.isclose(output[0,0],gold,rtol=2e-5,atol=1e-3).item()
            operations[f"{a},{b},{parts}"]=run
        tags,events=trace_pair(operations,11,before_each=operations["12,4,1"])
        grouped=extract_invocations(events,[m for g in tags.values() for m in g])
        results.append(dict(grid=grid,waves=waves,calls={k:[grouped[m] for m in g] for k,g in tags.items()}))
    with gzip.open("train.json.gz","wt") as f:json.dump(results,f,separators=(",",":"))


if __name__=="__main__": main()
