"""Independent empty-loop, barrier-pair and cross-wave handoff device activities."""
import ctypes
from datetime import datetime,timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from statistics import median

import torch
from probe_trace_utils import profile


def compile_probe():
    src=Path(__file__).with_name("c550_cta_barrier_pair.cu")
    gcc=subprocess.check_output(["g++","-dumpversion"],text=True).strip().split(".")[0]
    base=["mxcc",f"-gcc-version={gcc}","-x","maca","-O3","-std=c++17",str(src)]
    lib=Path("cta-barrier.so").resolve()
    subprocess.run(base+["-fPIC","-shared","-lmcruntime","-o",str(lib)],check=True)
    subprocess.run(base+["-maca-device-only","-S","-emit-llvm","-o","cta-barrier.ll"],check=True)
    fn=ctypes.CDLL(str(lib)).launch_barrier
    fn.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
    fn.restype=ctypes.c_int
    return fn,sha256(src.read_bytes()).hexdigest(),sha256(lib.read_bytes()).hexdigest()


def closure(fn,t,mode,out,b,n,stream):
    args=(t,mode,out.data_ptr(),b,n,stream)
    def run():
        status=fn(*args)
        if status:
            raise RuntimeError(f"Barrier probe launch {status}")
    return run


def main():
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    prop=torch.cuda.get_device_properties(0)
    stream=torch.cuda.current_stream().cuda_stream
    fn,source,binary=compile_probe()
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"device":prop.name,"uuid":str(prop.uuid),
            "torch":torch.__version__,"node":".111","physical_device":1,"source_sha256":source,"binary_sha256":binary,
            "cases":[]}
    for threads in (64,128,256,512,1024):
        for grid in (1,prop.multi_processor_count):
            out=torch.empty((grid,threads),dtype=torch.int32,device="cuda")
            for rounds in (1,4,16,64):
                ops={key:closure(fn,threads,mode,out,grid,rounds,stream)
                     for mode,key in enumerate(("scaffold","barrier","handoff"))}
                traces=profile(ops,13)
                result["cases"].append({"block_threads":threads,"grid_ctas":grid,"rounds":rounds,"kineto":traces})
            print(threads,grid,flush=True)
            with gzip.open("barrier-raw.json.gz","wt") as f:
                json.dump(result,f,separators=(",",":"))


if __name__=="__main__":
    main()
