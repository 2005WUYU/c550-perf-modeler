"""Read LSU requests from the already profiled native library, without re-timing it."""

import ctypes
import gzip
import json
from pathlib import Path
import sys

import torch
from c550_cross_domain_strategies import digest, generate, operands
from operator_pmu_control import sample_pmu


def main(plan_path, output_path):
    with gzip.open(plan_path, "rt") as stream:
        cases = json.load(stream)["cases"]
    symbols = generate(cases)
    lib = ctypes.CDLL(str(Path("kernels.so").resolve()))
    snapshot = {
        "plans_sha256": digest(plan_path),
        "library_sha256": digest(Path("kernels.so")),
        "cases": {},
    }
    torch.manual_seed(98943)
    for case in cases:
        table, ids, native = operands(case)
        out = torch.empty_like(native())
        key = case["case_id"]
        snapshot["cases"][key] = {}
        for name in case["strategies"]:
            if (key, name) not in symbols:
                continue
            fn = getattr(lib, symbols[key, name])
            fn.argtypes = [ctypes.c_void_p] * 4
            fn.restype = ctypes.c_int
            args = (
                table.data_ptr(),
                ids.data_ptr(),
                out.data_ptr(),
                torch.cuda.current_stream().cuda_stream,
            )

            def run():
                status = fn(*args)
                if status:
                    raise RuntimeError(f"Native launch failed with status {status}")

            run()
            torch.cuda.synchronize()
            counts = sample_pmu(
                torch, run, lambda: None, 3, ("global_load_requests", "global_store_requests")
            )
            snapshot["cases"][key][name] = counts
    with gzip.open(output_path, "wt") as stream:
        json.dump(snapshot, stream, separators=(",", ":"))


if __name__ == "__main__":
    with torch.inference_mode():
        main(Path(sys.argv[1]), Path(sys.argv[2]))
