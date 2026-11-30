"""Measure a predicated indirect store's full-device activity by its physical wave geometry."""
import ctypes
from datetime import datetime, timezone
import gzip
from itertools import product
import json
from pathlib import Path
from statistics import median
import subprocess

import torch
from probe_trace_utils import profile


def main():
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    subprocess.run(["mxcc", "-gcc-version=" + gcc, "-x", "maca", "-O3", "-std=c++17",
                    "c550_predicated_store.cu", "-fPIC", "-shared", "-lmcruntime", "-o", "scatter.so"], check=True)
    fun = ctypes.CDLL(str(Path("scatter.so").resolve())).launch_copy
    fun.argtypes = [ctypes.c_int] * 6 + [ctypes.c_void_p] * 4
    stream = torch.cuda.current_stream().cuda_stream
    prop = torch.cuda.get_device_properties(0)
    cu = prop.multi_processor_count
    grids = (1, 4, 16, 64, cu, 4 * cu)
    groups = (1, 2, 4, 8, 16)
    training = list(product(grids, groups))
    test = [(9, 3), (37, 6), (2*cu, 12)]
    gen = torch.Generator().manual_seed(1973)
    result = {"device": str(prop.uuid), "cu_count": cu, "torch": torch.__version__, "rows": []}
    for threads, bytes_, streams in product((128,256), (2,4,8,16), (1,2)):
        variants = {}
        checks = {}
        # Run each geometry against the footprint it actually touches. Every row
        # maps to a distinct permuted output row in the same-sized destination.
        for grid, waves in training + test:
            tag = f"{grid}_{waves}"
            nrows = grid * waves
            nvec = nrows * 64
            slots = torch.randperm(nrows, generator=gen).cuda()
            src = torch.arange(streams*nvec*bytes_//2, device="cuda", dtype=torch.int32).short()
            dst = torch.zeros_like(src)
            def run(s=slots, x=src, y=dst, blocks=grid, w=waves, plane=nvec):
                code = fun(bytes_, streams, blocks, threads, w, plane, s.data_ptr(), x.data_ptr(), y.data_ptr(), stream)
                if code:
                    raise RuntimeError(code)
            variants[tag] = run
            run()
            expected = src.view(streams, nrows, -1)
            got = dst.view_as(expected).index_select(1, slots)
            checks[tag] = torch.equal(expected, got)
        # Profile one geometry at a time to keep the range hot during its independent repeats.
        for grid, waves in training + test:
            tag = f"{grid}_{waves}"
            traces = profile({"scatter": variants[tag]}, 9)["scatter"]
            samples = [sum(e["duration_us"] for e in evts) for evts in traces]
            result["rows"].append(dict(threads=threads, bytes=bytes_, streams=streams,
                                       blocks=grid, groups_per_cta=waves, calibration=(grid,waves) in training,
                                       correct=checks[tag], samples_us=samples, median_us=median(samples)))
        with gzip.open("primitive.json.gz", "wt") as f:
            result["captured"] = datetime.now(timezone.utc).isoformat()
            json.dump(result, f, separators=(",",":"))
        print("completed",threads,bytes_,streams,flush=True)


if __name__ == "__main__":
    main()
