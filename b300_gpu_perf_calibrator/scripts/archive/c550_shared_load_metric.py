"""Calibrate MCPTI's shared load count using wave64 volatile reads of known width."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from operator_pmu_control import sample_pmu
from probe_trace_utils import profile


def measure(output, library):
    import torch

    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    grid = props.multi_processor_count
    lib = ctypes.CDLL(str(library.resolve()))
    launch = lib.run_shared_read
    launch.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_void_p]
    stream = torch.cuda.current_stream().cuda_stream
    runtime = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")

    def make_launch(width, tensor, stride, trips):
        def execute():
            runtime.mcGetLastError()  # MCPTI event queries can leave a stale driver status.
            status = launch(width, tensor.data_ptr(), grid, stride, trips, stream)
            if status:
                raise RuntimeError(f"run_shared_read launch returned {status}")
        return execute

    # Vary only launch size. The SDK exposes a group of hardware instances;
    # retain their signed deltas to locate any difference from grid × trips.
    grid_sweep = []
    for blocks in (1, 4, 13, 31, 65, 96, 103, 104, 105, 180, 208, 312):
        tensor = torch.empty((blocks, 64, 1), dtype=torch.int32, device="cuda")
        grid = blocks
        fn = make_launch(1, tensor, 1, 7)
        fn()
        expected = (torch.arange(64) + 1).int().view(1, 64, 1) * 7
        torch.testing.assert_close(tensor.cpu(), expected.expand(blocks, 64, 1))
        pmu = sample_pmu(torch, fn, torch.cuda.synchronize, 3, ("shared_load_transactions",))
        grid_sweep.append(dict(grid_ctas=blocks, trips=7, pmu=pmu))
    grid = props.multi_processor_count
    rows = []
    for width in (1, 2, 4):
        tensor = torch.empty((grid, 64, width), dtype=torch.int32, device="cuda")
        for stride in (0, 1, 32):
            reads = {}
            cases = {}
            for trips in (0, 7, 31):
                key = f"trips_{trips}"
                execute = make_launch(width, tensor, stride, trips)
                execute()
                base = torch.arange(64).view(64, 1) * stride * width
                expected = (base + torch.arange(width) + 1) * trips
                torch.testing.assert_close(tensor.cpu(), expected.int().expand(grid, 64, width))
                reads[key] = execute
                cases[key] = {"trips": trips, "correct": True}
            traces = profile(reads, 7)
            for key, execute in reads.items():
                pmu = sample_pmu(torch, execute, torch.cuda.synchronize, 3,
                                 ("shared_load_transactions",))
                cases[key].update(pmu=pmu, kineto=traces[key])
            rows.append({"width_bytes": width * 4, "stride_vectors": stride, "points": cases})
    data = dict(captured_utc=datetime.now(timezone.utc).isoformat(), device=props.name,
                uuid=str(props.uuid), torch_version=torch.__version__, grid_ctas=grid,
                threads=64, compiler=subprocess.check_output(["mxcc", "--version"], text=True),
                library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(), grid_sweep=grid_sweep, cases=rows)
    with gzip.open(output, "wt") as f:
        json.dump(data, f, separators=(",", ":"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("library", type=Path)
    args = ap.parse_args()
    measure(args.output, args.library)
