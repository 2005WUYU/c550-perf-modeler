"""Replay selected and precision alternatives on one seeded tensor and exact sparse sums."""
import ctypes
import gzip
import json
from pathlib import Path
import subprocess
import torch

import c550_native_panel as native
from c550_gemm_overlap_replay import controlled
from c550_gemm_precision_reach import load_library
from c550_native_feed_replay import check
from probe_trace_utils import profile, representative


def singleton_witnesses(a, b, y, operations):
    """The nonzero output is at (0,0); its exact real and BF16 value is one."""
    records = []
    k = a.shape[1]
    layouts = ((0,16,32),(0,16,256),(0,256,512),(0,1,2),(0,4,8))
    for layout in layouts:
        if layout[-1] >= k:
            continue
        for order in ((0,1,2),(0,2,1),(1,0,2)):
            a.zero_()
            b.zero_()
            for index, term in zip(layout,order):
                a[0,index] = (32768.,1.,-32768.)[term]
                b[0,index] = (32768.,1.,32768.)[term]
            observed = {}
            for name, op in operations.items():
                y.fill_(float("nan"))
                op()
                corner = y[0,0].item()
                # Sparse data give an exact full-output oracle, including all zeros.
                y[0,0] = 0
                observed[name] = dict(value=corner, other_nonzero=int(y.count_nonzero()),
                                      correct=corner == 1. and not bool(y.count_nonzero()))
            records.append(dict(positions=layout,term_order=order,expected=1.,methods=observed))
    return records


def main():
    torch.set_num_threads(1)
    gcc = subprocess.check_output(["g++","-dumpversion"],text=True).split(".")[0].strip()
    subprocess.run(["mxcc","-gcc-version="+gcc,"-x","maca","-O3","-std=c++17","-shared","-fPIC",
                    "c550_simt_stable_sum.cu","-o","stable.so","-lmcruntime"],check=True)
    stable = ctypes.CDLL(str(Path("stable.so").resolve()))
    selected = ctypes.CDLL(str(Path("native-panel.so").resolve()))
    simt, _ = load_library("simt.so.gz")
    split, _ = load_library("split.so.gz")
    simt.launch_normal = simt.simt_normal
    simt.launch_kahan = simt.simt_compensated
    stream = torch.cuda.current_stream().cuda_stream
    cases = json.load(gzip.open("plan.json.gz"))["cases"]
    configurations = list(dict.fromkeys(tuple(v) for c in cases for v in c["programs"].values()))
    output = []
    for case in cases:
        m,n,k = case["dims"]
        rng = torch.Generator().manual_seed(case["seed"])
        a,b = (torch.randn(*shape,generator=rng).bfloat16() for shape in ((m,k),(n,k)))
        x,w = a.cuda(), b.cuda()
        y = torch.empty((m,n),dtype=torch.bfloat16,device="cuda")
        ops = {name:native.launcher(selected,configurations.index(tuple(value)),x,w,y,stream)
               for name,value in case["programs"].items() if name in
               ("selected","frag_fp32","frag_kahan","four_product","single_product","old_fast_paired") or name.startswith("wait_")}
        ops["native"] = lambda: torch.mm(x,w.T,out=y)
        ops["split8"] = controlled(split,8,2,x,w,y,stream)
        ops["simt_fp32"] = native.launcher(simt,"normal",x,w,y,stream)
        ops["simt_kahan"] = native.launcher(simt,"kahan",x,w,y,stream)
        ops["simt_neumaier"] = native.launcher(stable,"neumaier",x,w,y,stream)
        ops["simt_fp64"] = native.launcher(stable,"fp64",x,w,y,stream)
        numerical = {}
        for dist in ("gaussian","integer"):
            if dist == "integer":
                a,b = (torch.randint(-1,2,shape,generator=rng).bfloat16() for shape in ((m,k),(n,k)))
                x.copy_(a)
                w.copy_(b)
            ref=(a.double() @ b.double().T).bfloat16().cuda()
            numerical[dist] = {}
            for name,run in ops.items():
                y.fill_(float("nan"))
                run()
                numerical[dist][name] = check(y,ref,1e-5,.016)
            if dist == "gaussian":
                traces = profile(ops,11)
                timings = {}
                for name, samples in traces.items():
                    dur, durations, rep = representative(samples)
                    timings[name]=dict(median_us=dur,samples_us=durations,representative=rep)
        points=singleton_witnesses(x,w,y,ops)
        output.append(dict(dims=case["dims"],seed=case["seed"],numeric=numerical,witnesses=points,timings=timings))
        with gzip.open("witness.json.gz","wt") as f:
            json.dump(dict(cases=output),f,separators=(",",":"))
        print(case["dims"],{key:v["value"] for key,v in points[0]["methods"].items()},flush=True)


if __name__ == "__main__":
    main()
