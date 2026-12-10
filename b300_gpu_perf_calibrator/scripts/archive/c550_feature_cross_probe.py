"""Profile a held-out feature-cross graph whose selected edges use registers and shared memory."""

import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess

from probe_trace_utils import profile
from operator_pmu_control import sample_pmu


def measure(plans_path, output):
    import torch

    data = json.load(gzip.open(plans_path))
    bindings = []
    for i, row in enumerate(data["cases"]):
        pred = row["with_accounting"]
        p = pred["strategy"]
        n, width = row["contract"]["inputs"]["x"]["shape"]
        tile = dict(p["tile_sizes"])
        if p["vector_width_bytes"] != 4 or [r for _, r in p["edge_residences"]] != [
            "register_retain",
            "smem_tile",
        ]:
            raise ValueError(
                "The chosen residence or vector is different from this implementation."
            )
        cfg = tile[f"P0_{n}"], tile[f"P1_{width}"], p["block_threads"]
        bindings.append(
            f"case {i}: return enqueue<{','.join(map(str, cfg))}>(input,output,n,width,stream);"
        )
    Path("feature_bindings.inc").write_text("\n".join(bindings))
    gcc = (
        subprocess.check_output(["g++", "-dumpversion"], text=True)
        .split(".")[0]
        .strip()
    )
    libpath = Path("feature_cross.so").resolve()
    subprocess.run(
        [
            "mxcc",
            f"-gcc-version={gcc}",
            "-x",
            "maca",
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-shared",
            "-I",
            str(Path.cwd()),
            str(Path(__file__).with_name("c550_feature_cross.cu")),
            "-lmcruntime",
            "-o",
            str(libpath),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(libpath))
    f = lib.launch
    f.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    f.restype = ctypes.c_int
    stream = torch.cuda.current_stream().cuda_stream
    results = []
    for i, row in enumerate(data["cases"]):
        n, width = row["contract"]["inputs"]["x"]["shape"]
        x = torch.randn((n, width), device="cuda")
        y = torch.empty_like(x)
        left, right = x.chunk(2, -1)
        reference = torch.cat((left * right, left - right), dim=1)

        def selected():
            status = f(i, x.data_ptr(), y.data_ptr(), n, width, stream)
            if status:
                raise RuntimeError(f"feature_cross returned {status}")

        def eager():
            return torch.cat((left * right, left - right), dim=1)

        selected()
        error = int((y != reference).count_nonzero())
        functions = {"selected": selected, "pytorch_eager": eager}
        traces = profile(functions, 11)
        counters = {
            k: sample_pmu(torch, fn, torch.cuda.synchronize, 2)
            for k, fn in functions.items()
        }
        seconds = {
            k: [sum(e["duration_us"] for e in inv) for inv in runs]
            for k, runs in traces.items()
        }
        results.append(
            {
                "shape": [n, width],
                "different": error,
                "traces": traces,
                "counters": counters,
                "samples_us": seconds,
                "device_us": {k: median(a) for k, a in seconds.items()},
            }
        )
    with gzip.open(output, "wt") as f:
        json.dump(
            {"completed": datetime.now(timezone.utc).isoformat(), "rows": results},
            f,
            separators=(",", ":"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("raw", type=Path)
    a = parser.parse_args()
    measure(a.plans, a.raw)
