"""Read all Gaussian violations with the same binary and inputs as the timed experiment."""
import ctypes
import gzip
import json
from pathlib import Path

import torch
import c550_native_panel as native
from c550_gemm_accumulation_replay import diagnose


def main():
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    stream=torch.cuda.current_stream().cuda_stream
    plan=json.load(gzip.open("plans.json.gz"))
    lib=ctypes.CDLL(str(Path("native-panel.so").resolve()))
    lib.launch_simt, lib.launch_kahan = lib.simt_normal, lib.simt_compensated
    data=[]
    for i,case in enumerate(plan["cases"]):
        m,n,k=case["dims"]
        rng=torch.Generator().manual_seed(case["seed"])
        a,w=(torch.randn(*shape,generator=rng).bfloat16() for shape in ((m,k),(n,k)))
        x,b=a.cuda(),w.cuda()
        y=torch.empty((m,n),device="cuda",dtype=torch.bfloat16)
        ref=(a.double()@w.double().T).bfloat16()
        tol=case["contract"]["precision"]
        tolerance=tol["atol"]+tol["rtol"]*ref.float().abs()
        ops={"native":lambda:torch.mm(x,b.T,out=y),"selected":native.launcher(lib,i,x,b,y,stream),
             "simt_fp32":native.launcher(lib,"simt",x,b,y,stream),
             "simt_compensated_fp32":native.launcher(lib,"kahan",x,b,y,stream)}
        values, failures={},{}
        positions=set()
        for name,fn in ops.items():
            fn()
            actual=y.cpu()
            coords=torch.nonzero((actual.float()-ref.float()).abs() > tolerance).tolist()
            values[name]=actual
            failures[name]=coords
            positions.update(map(tuple,coords))
        trace=diagnose(lib,a,w,values,ref,tol,stream,sorted(positions)) if positions else []
        data.append(dict(dims=[m,n,k],gaussian_violations=failures,trace=trace))
    with gzip.open("violations.json.gz","wt") as dest:
        json.dump(data,dest,separators=(",",":"))


if __name__=="__main__":
    main()
