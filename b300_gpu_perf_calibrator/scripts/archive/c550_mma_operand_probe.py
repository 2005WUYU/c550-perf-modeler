"""Resolve hot register-MMA and shared-fragment consumer cadence independently of GEMM times."""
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
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--repeats",type=int,default=7)
    args=ap.parse_args()
    src=Path(__file__).with_suffix(".cu")
    opts=["mxcc","-gcc-version=11","-x","maca","-std=c++17","-O3"]
    subprocess.run(opts+["-shared","-fPIC",str(src),"-lmcruntime","-o","mma-probe.so"],check=True)
    subprocess.run(opts+["-maca-device-only","-emit-llvm","-S",str(src),"-o","mma-probe.ll"],check=True)
    import torch
    from c550_source_candidates import trace_pair
    from perf_modeler.c550_harness.operator_trace import extract_invocations
    torch.cuda.set_device(0);prop=torch.cuda.get_device_properties(0)
    stream=torch.cuda.current_stream().cuda_stream
    library=ctypes.CDLL(str(Path("mma-probe.so").resolve()));entry=library.operand_probe
    entry.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]+[ctypes.c_int]*5+[ctypes.c_void_p]
    entry.restype=ctypes.c_int
    out=torch.empty(prop.multi_processor_count*512,device="cuda")
    groups=[(nt,nw,grid,width,xor) for nt,nw in ((64,1),(256,4),(512,4),(512,8))
            for grid in (1,prop.multi_processor_count) for width in (32,64,128) for xor in (False,True)]
    random.Random(98213).shuffle(groups)
    cases=[]
    for nt,nw,grid,width,xor in groups:
        wave=torch.arange(nt,device="cuda")//64
        active=wave%4<2 if (nt,nw)==(512,4) else wave<nw
        ops={}
        for idx,path in enumerate(("reg_mma","lds_mma","lds_only")):
            for steps in (17,61,109):
                params=(width,int(xor),idx,out.data_ptr(),steps,nt,nw,grid,0x3f803f80,stream)
                def run(params=params):
                    if entry(*params):raise RuntimeError("Operand probe launch failed")
                out.fill_(float("nan"));run()
                want=active*float(0 if idx==2 else steps*16)
                torch.testing.assert_close(out[:grid*nt].view(grid,nt),want.expand(grid,nt),atol=0,rtol=0)
                ops[f"{path}/{steps}"]=run
        marks,events=trace_pair(ops,args.repeats)
        spans=extract_invocations(events,[m for seq in marks.values() for m in seq])
        cases.append(dict(threads=nt,owners=nw,grid=grid,width=width,xor=xor,invocations={
            name:[spans[m] for m in seq] for name,seq in marks.items()}))
    report=dict(device=prop.name,uuid=str(prop.uuid),captured_at=datetime.now(timezone.utc).isoformat(),
                binary_sha=hashlib.sha256(Path("mma-probe.so").read_bytes()).hexdigest(),cases=cases)
    with gzip.open(args.output,"wt") as f:json.dump(report,f,separators=(",",":"))


if __name__=="__main__":main()
