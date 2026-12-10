"""Replay archived generic GEMM controls on the exact operands of a held-out contract."""
import ctypes
import gzip
from hashlib import sha256
import json
from pathlib import Path
import torch
import c550_native_panel as native
from c550_gemm_overlap_replay import controlled
from c550_native_feed_replay import check
from probe_trace_utils import profile, representative


def load_library(filename):
    path = Path(filename)
    binary = gzip.decompress(path.read_bytes())
    shared = path.with_suffix("")
    shared.write_bytes(binary)
    return ctypes.CDLL(str(shared.resolve())), sha256(binary).hexdigest()


def main():
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    scalar, simt_sha = load_library("simt.so.gz")
    split, split_sha = load_library("split.so.gz")
    scalar.launch_simt = scalar.simt_normal
    scalar.launch_kahan = scalar.simt_compensated
    stream = torch.cuda.current_stream().cuda_stream
    rt = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    plans = json.load(gzip.open("selected-controls.json.gz"))["cases"]
    rows = []
    for plan in plans:
        m, n, k = plan["dims"]
        rng = torch.Generator().manual_seed(plan["seed"])
        a, b = (torch.randn(*s, generator=rng).bfloat16() for s in ((m, k), (n, k)))
        x, w = a.cuda(), b.cuda()
        y = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        functions = {
            "split8_serial": controlled(split, 8, 0, x, w, y, stream),
            "split8_after_read": controlled(split, 8, 2, x, w, y, stream),
            "simt_fp32": native.launcher(scalar, "simt", x, w, y, stream),
            "simt_compensated": native.launcher(scalar, "kahan", x, w, y, stream),
        }
        numeric = {}
        for kind in ("gaussian", "integer"):
            if kind == "integer":
                a, b = (torch.randint(-1, 2, s, generator=rng).bfloat16() for s in ((m, k), (n, k)))
                x.copy_(a)
                w.copy_(b)
            reference = (a.double() @ b.double().T).bfloat16().cuda()
            numeric[kind] = {}
            for name, calc in functions.items():
                rt.mcGetLastError()
                y.fill_(float("nan"))
                calc()
                numeric[kind][name] = check(y, reference, 1e-5, .016)
            if kind == "gaussian":
                events = profile(functions, 21)
        timings = {}
        for name, samples in events.items():
            median, durations, kernels = representative(samples)
            timings[name] = dict(median_us=median, samples_us=durations, representative=kernels, invocations=samples)
        rows.append(dict(dims=plan["dims"], seed=plan["seed"], numeric=numeric, profiles=timings))
    with gzip.open("reachable.json.gz", "wt") as dest:
        json.dump(dict(simt_sha256=simt_sha, split_sha256=split_sha, cases=rows), dest, separators=(",", ":"))


if __name__ == "__main__":
    main()
