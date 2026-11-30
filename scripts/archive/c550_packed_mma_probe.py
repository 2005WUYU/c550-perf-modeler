"""Measure shared-to-MMA K32 issue cadence at known lane layouts and residency."""
import ctypes
import gzip
import json
from pathlib import Path

import torch
from probe_trace_utils import profile


def run(output):
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    grid = props.multi_processor_count
    tensor = torch.empty((grid, 512), device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    lib = ctypes.CDLL(str(Path("packed-probe.so").resolve()))
    fn = lib.launch
    fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    rows = []
    for width in (32, 64, 128):
        for xor in (0, 1):
            for waves in (1, 4, 8):
                methods = {}
                for mode in (0, 1, 2):
                    for trips in (17, 65, 113):
                        def execute(mode=mode, trips=trips):
                            rc = fn(width, xor, mode, tensor.data_ptr(), grid, waves * 64, trips, stream)
                            if rc:
                                raise RuntimeError(f"packed MMA probe returned {rc}")
                        execute()
                        values = tensor.flatten()[:grid * waves * 64]
                        torch.testing.assert_close(values, torch.full_like(values, 32 * trips), atol=0, rtol=0)
                        methods[f"{mode}/{trips}"] = execute
                traces = profile(methods, 9)
                rows.append(dict(width=width, xor=xor, waves=waves, invocations=traces))
    with gzip.open(output, "wt") as f:
        json.dump(dict(device=props.name, uuid=str(props.uuid), grid=grid, cases=rows), f, separators=(",", ":"))


if __name__ == "__main__":
    import sys
    run(sys.argv[1])
