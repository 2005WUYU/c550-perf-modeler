"""Measure independent mixed LDG, BF16 widening and FP32 FMA service."""
import ctypes
import gzip
import json
import random
import subprocess
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from statistics import median
import torch
from c550_source_candidates import trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


def main():
    flags=["mxcc","-gcc-version="+subprocess.check_output(["g++","-dumpversion"],text=True).strip().split(".")[0],
           "-x","maca","-std=c++17","-O3"]
    cu=str(Path(__file__).with_suffix(".cu"))
    subprocess.run(flags+[cu,"-fPIC","-shared","-lmcruntime","-o","streamed.so"],check=True)
    subprocess.run(flags+[cu,"-maca-device-only","-S","-emit-llvm","-o","streamed.ll"],check=True)
    lib=ctypes.CDLL(str(Path("streamed.so").resolve()))
    lib.issue.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*5+[ctypes.c_void_p]
    props=torch.cuda.get_device_properties(0)
    grid=props.multi_processor_count
    x=torch.ones(128*512*8,device="cuda",dtype=torch.bfloat16)
    weights=torch.ones(512*8,device="cuda",dtype=torch.float32)
    out=torch.empty(grid,512,device="cuda")
    stream=torch.cuda.current_stream().cuda_stream
    cases=[]
    configs=list(product((2,4,8,16),(1,4,8),(1,2,4,8)))
    random.Random(98963).shuffle(configs)
    for width,ilp,waves in configs:
        def run(steps):
            status=lib.issue(x.data_ptr(),weights.data_ptr(),out.data_ptr(),width,ilp,waves,grid,steps,stream)
            if status: raise RuntimeError(f"MACA returned {status}")
        # Hold total number of loads constant across unroll choices.
        calls={}
        for loads in (32,160):
            run(loads//ilp)
            good=bool(torch.all(out[:,:64*waves] == float(loads*width//2)).item())
            assert good, (width,ilp,waves,loads)
            calls[str(loads)]=lambda count=loads:run(count//ilp)
        names,raw=trace_pair(calls,7)
        inv=extract_invocations(raw,[k for group in names.values() for k in group])
        samples={op:[inv[k] for k in group] for op,group in names.items()}
        durations={op:median(sum(e["duration_us"] for e in g) for g in groups) for op,groups in samples.items()}
        pmu={}
        if ilp==8 and waves in (1,8):
            pmu=sample_pmu(torch,calls["160"],lambda:(calls["32"](),torch.cuda.synchronize()),2,
                           ("global_load_requests","inst_fp_32"))
        cases.append(dict(lane_bytes=width,waves=waves,ilp=ilp,grid=grid,loads=(32,160),calls=samples,
                          duration_us=durations,read_requests_per_us=128*waves*grid/(durations["160"]-durations["32"]),
                          expected_long_wave_reads=160*waves*grid,pmu=pmu))
    with gzip.open("streamed.json.gz","wt") as f:
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),device=props.name,uuid=str(props.uuid),cases=cases),f,separators=(",",":"))


if __name__=="__main__": main()
