"""Measure dependent max/sum broadcast against the same lane recurrence on C550."""
import ctypes
import gzip
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
import torch
from c550_source_candidates import trace_pair
from perf_modeler.c550_harness.operator_trace import extract_invocations


def main():
    arch_flags = ["mxcc","-gcc-version="+subprocess.check_output(["g++","-dumpversion"],text=True).strip().split(".")[0],
                  "-x","maca","-std=c++17","-O3"]
    subprocess.run(arch_flags+[str(Path(__file__).with_suffix(".cu")),"-fPIC","-shared","-lmcruntime","-o","reduce.so"],check=True)
    lib=ctypes.CDLL(str(Path("reduce.so").resolve()))
    lib.issue.argtypes=[ctypes.c_void_p]*2+[ctypes.c_int]*5+[ctypes.c_void_p]
    device=torch.cuda.get_device_properties(0)
    stream=torch.cuda.current_stream().cuda_stream
    cases=[]
    seed=torch.arange(512,device="cuda",dtype=torch.float32)*0.0001
    for waves in (1,2,4,8):
        for grid in (1,device.multi_processor_count):
            out=torch.empty((grid,waves*64),device="cuda")
            kernels={}
            for operation,mode,maximum in (("local",0,0),("wave_max",1,1),("wave_sum",1,0),
                                           ("block_max",2,1),("block_sum",2,0)):
                for steps in (3,35):
                    def launch(m=mode,op=maximum,reps=steps):
                        status=lib.issue(seed.data_ptr(),out.data_ptr(),waves,m,op,grid,reps,stream)
                        if status: raise RuntimeError(f"MACA returned {status}")
                    launch()
                    assert out.isfinite().all().item()
                    kernels[f"{operation}_{steps}"]=launch
            tags,raw=trace_pair(kernels,9)
            groups=extract_invocations(raw,[m for group in tags.values() for m in group])
            cases.append({"waves":waves,"grid":grid,"calls":{k:[groups[m] for m in v] for k,v in tags.items()}})
    with gzip.open("collective.json.gz","wt") as f:
        json.dump(dict(device=device.name,uuid=str(device.uuid),finished=datetime.now(timezone.utc).isoformat(),cases=cases),f,separators=(",",":"))


if __name__=="__main__": main()
