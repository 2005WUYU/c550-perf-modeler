"""Measure equal-count wait pairs with one versus two independent BSM panels outstanding."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--repeats",type=int,default=9)
    args=p.parse_args()
    src=Path(__file__).with_suffix(".cu")
    cmd=["mxcc","-gcc-version=11","-x","maca","-std=c++17","-O3"]
    subprocess.run(cmd+["-shared","-fPIC",str(src),"-lmcruntime","-o","bsm-windows.so"],check=True)
    subprocess.run(cmd+["-maca-device-only","-emit-llvm","-S",str(src),"-o","bsm-windows.ll"],check=True)
    import torch
    from c550_source_candidates import trace_pair
    from perf_modeler.c550_harness.operator_trace import extract_invocations
    torch.cuda.set_device(0)
    prop=torch.cuda.get_device_properties(0)
    source=torch.ones(48*16*(128//8)*4,device="cuda",dtype=torch.int32)
    out=torch.empty(prop.multi_processor_count,device="cuda",dtype=torch.int32)
    stream=torch.cuda.current_stream().cuda_stream
    lib=ctypes.CDLL(str(Path("bsm-windows.so").resolve()));entry=lib.producer
    entry.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*2+[ctypes.c_int]*2+[ctypes.c_void_p];entry.restype=ctypes.c_int
    groups=[(nt,width,grid) for nt in (64,256,512) for width in (32,64,128) for grid in (1,prop.multi_processor_count)]
    random.Random(98213).shuffle(groups)
    rows=[]
    for nt,width,grid in groups:
        ops={}
        for idx,name in enumerate(("waits_only","serial","paired")):
            for steps in (16,60,104):
                call_args=(nt,width,idx,source.data_ptr(),out.data_ptr(),grid,steps,stream)
                def run(call_args=call_args):
                    if entry(*call_args):raise RuntimeError("BSM windows launch failed")
                out.fill_(-1);run()
                expected=0 if idx==0 else 2
                assert bool((out[:grid]==expected).all())
                ops[f"{name}/{steps}"]=run
        marks,evs=trace_pair(ops,args.repeats)
        spans=extract_invocations(evs,[t for seq in marks.values() for t in seq])
        rows.append(dict(threads=nt,width=width,grid=grid,invocations={name:[spans[t] for t in seq] for name,seq in marks.items()}))
    rec=dict(captured_at=datetime.now(timezone.utc).isoformat(),device=prop.name,uuid=str(prop.uuid),
             physical_rows=[32,16],source_bytes=source.numel()*4,repeats=args.repeats,
             binary_sha=hashlib.sha256(Path("bsm-windows.so").read_bytes()).hexdigest(),cases=rows)
    with gzip.open(args.out,"wt") as f:json.dump(rec,f,separators=(",",":"))


if __name__=="__main__":main()
