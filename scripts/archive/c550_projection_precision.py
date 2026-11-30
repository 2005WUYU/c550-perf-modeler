"""Find every source/library disagreement and compute FP64 dots exactly at those output addresses."""
import argparse
import ctypes
import gzip
import json
from pathlib import Path

import torch

from c550_native_panel import launcher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="projection-98621 native-panel.so or projection-reselected-98621 native-panel.so")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    import hashlib
    lib = ctypes.CDLL(str(args.library.resolve()))
    n = 2048
    g = torch.Generator().manual_seed(98621)
    x = torch.randn(2,1024,n,generator=g).bfloat16().view(n,n)
    w = torch.randn(n,n,generator=g).bfloat16()
    gx,gw = x.cuda(),w.cuda()
    library = torch.nn.functional.linear(gx,gw).cpu()
    output = torch.empty_like(gx)
    run = launcher(lib,0,gx,gw,output,torch.cuda.current_stream().cuda_stream)
    run()
    actual = output.cpu()
    rows,cols = torch.where(actual != library)
    # BF16 operands have 8 significant bits; these 2,048-term ordinary random dots fit comfortably in FP64.
    dot = (x[rows].double()*w[cols].double()).sum(-1)
    rounded = dot.bfloat16()
    native = actual[rows,cols]
    blas = library[rows,cols]
    report = {"device":torch.cuda.get_device_properties(0).name,
              "binary_sha256":hashlib.sha256(args.library.read_bytes()).hexdigest(),
              "rows":rows.tolist(),"cols":cols.tolist(),"exact_fp64":dot.tolist(),
              "fp64_rounded":rounded.float().tolist(),"native":native.float().tolist(),"library":blas.float().tolist(),
              "different":rows.numel(),"whole_output_elements":actual.numel(),"rtol":0.016,"atol":1e-5}
    for name,value,reference in (("native_vs_library",native,blas),("native_vs_rounded_fp64",native,rounded),
                                 ("library_vs_rounded_fp64",blas,rounded)):
        unequal = torch.where(~torch.isclose(value,reference,rtol=0.016,atol=1e-5))[0]
        report[name] = {"over_tolerance":unequal.numel(),"subset_indices":unequal.tolist(),
                        "exact":int((value==reference).sum())}
    with gzip.open(args.out,"wt") as f:json.dump(report,f,separators=(",",":"))
    print({k:report[k] for k in ("different","native_vs_library","native_vs_rounded_fp64","library_vs_rounded_fp64")})


if __name__=="__main__":main()
