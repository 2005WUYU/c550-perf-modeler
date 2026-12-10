"""Measure FP32 cross-wave partial-sum exchange with matched launch and shared quotas."""
import ctypes
from datetime import datetime, timezone
import functools
import gzip
import hashlib
import json
from pathlib import Path
import socket
import subprocess

import torch
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile


MODES = ("local", "rendezvous", "publish", "reduce")


def compile_probe():
    src = Path(__file__).with_suffix(".cu")
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    flags = ["mxcc", f"-gcc-version={gcc}", "-x", "maca", "-std=c++17", "-O3", str(src)]
    binary = Path("wave-partial.so").resolve()
    subprocess.run(flags + ["-fPIC", "-shared", "-lmcruntime", "-o", str(binary)], check=True)
    fn = ctypes.CDLL(str(binary)).launch
    fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    return fn, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (src, binary)}


def reference(waves, fragments, trips, reduce):
    lanes = torch.arange(64).view(1, 64)
    fragment = torch.arange(fragments).view(fragments, 1)
    owner = trips * (lanes + 1 + 2 * fragment) + trips // 2
    return (waves * owner + trips * waves * (waves - 1) // 2 if reduce else owner).float()


def main():
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    stream = torch.cuda.current_stream().cuda_stream
    launch, hashes = compile_probe()
    rt = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    data = {"captured_utc": datetime.now(timezone.utc).isoformat(), "device": props.name,
            "uuid": str(props.uuid), "node": socket.gethostname(), "units": props.multi_processor_count,
            "compiler": subprocess.check_output(["mxcc", "--version"], text=True), "torch": str(torch.__version__),
            "source_and_library_sha256": hashes, "cases": []}
    path = Path("partial-sums.json.gz")
    for waves in (2, 4, 8):
        for fragments in (1, 4, 16):
            for grid in (1, props.multi_processor_count):
                out = torch.empty((grid, fragments, 64), device="cuda", dtype=torch.float32)
                for trips in (1, 8, 32):
                    def execute(mode):
                        rt.mcGetLastError()  # Clear stale MCPTI replay status before this explicit launch.
                        rc = launch(waves, fragments, mode, out.data_ptr(), grid, trips, stream)
                        if rc:
                            raise RuntimeError(f"partial-sum launch returned {rc}")
                    methods = {name: functools.partial(execute, index) for index, name in enumerate(MODES)}
                    for name, fn in methods.items():
                        out.fill_(-1)
                        fn()
                        torch.testing.assert_close(out.cpu(), reference(waves, fragments, trips, name == "reduce")
                                                   .expand_as(out), atol=0, rtol=0)
                    traces = profile(methods, 13)
                    counters = {}
                    if grid == props.multi_processor_count and trips == 8:
                        for name in ("publish", "reduce"):
                            counters[name] = sample_pmu(torch, methods[name], torch.cuda.synchronize, 3,
                                ("shared_load_transactions", "shared_store_transactions", "inst_fp_32"))
                    data["cases"].append(dict(waves=waves, fragments=fragments, grid=grid, trips=trips,
                                              exact_outputs=list(methods), traces=traces, counters=counters))
        with gzip.open(path, "wt") as f:
            json.dump(data, f, separators=(",", ":"))
        print("completed waves", waves, flush=True)


if __name__ == "__main__":
    main()
