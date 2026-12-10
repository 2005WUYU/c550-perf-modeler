"""Replay a preselected FMA implementation on bounded BF16 operands, with whole-kernel Kineto timing."""

import ctypes
import gzip
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F


def observe(run):
    for _ in range(5):
        run()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profiler:
        for _ in range(15):
            run()
        torch.cuda.synchronize()
    with TemporaryDirectory(dir=".") as tmp:
        path = Path(tmp) / "trace.json"
        profiler.export_chrome_trace(str(path))
        calls = [e for e in json.loads(path.read_bytes())["traceEvents"] if e.get("cat") == "kernel"]
    if len(calls) != 15:
        raise RuntimeError(f"expected fifteen device kernels, found {len(calls)}")
    return dict(
        median_us=median(x["dur"] for x in calls),
        events=[{k: x[k] for k in ("name", "dur", "ts", "args")} for x in calls],
    )


def main():
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    binary = Path("simt.so")
    binary.write_bytes(gzip.decompress(Path("gemm-accumulation-98947-device.so.gz").read_bytes()))
    launch = ctypes.CDLL(str(binary.resolve())).simt_normal
    launch.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    cases = []
    for i, c in enumerate(json.loads(Path("dot-proof-98966-plans.json").read_bytes())["cases"]):
        m, n, k = c["dims"]
        gen = torch.Generator().manual_seed(98966 + i)
        x, w = [
            (torch.randint(-64, 65, shape, generator=gen).float() / 256).bfloat16()
            for shape in ((m, k), (n, k))
        ]
        reference = (x.double() @ w.double().T).bfloat16()
        x, w = x.cuda(), w.cuda()
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        stream = torch.cuda.current_stream().cuda_stream

        def our():
            rc = launch(x.data_ptr(), w.data_ptr(), out.data_ptr(), m, n, k, stream)
            if rc:
                raise RuntimeError(rc)

        native = observe(lambda: F.linear(x, w))
        native["outside"] = int((F.linear(x, w).cpu() != reference).sum().item())
        ours = observe(our)
        ours["outside"] = int((out.cpu() != reference).sum().item())
        cases.append(dict(dims=[m, n, k], elements=m * n, selected=ours, native=native))
    with gzip.open("dot-actual.json.gz", "wt") as f:
        json.dump(dict(torch=torch.__version__, device=torch.cuda.get_device_name(0), cases=cases), f)


if __name__ == "__main__":
    main()
