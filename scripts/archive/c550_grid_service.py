"""Measure whole-grid issue on empty CTAs and CTAs doing one store per wave."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import median

import torch
from c550_reduction_envelope import WAVE_COUNTS, compile_probe
from c550_source_candidates import trace_pair
from perf_modeler.c550_harness.operator_trace import extract_invocations


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-power",type=int,default=0)
    parser.add_argument("--last-power",type=int,default=9)
    args=parser.parse_args()
    torch.set_num_threads(1)
    device = torch.cuda.get_device_properties(0)
    stream = torch.cuda.current_stream().cuda_stream
    lib, hashes = compile_probe()
    rows = []
    # Cover resident and queued CTAs in whole-device waves, independently of any operator geometry.
    grids = [device.multi_processor_count * (2**power) for power in range(args.first_power,args.last_power+1)]
    for waves in WAVE_COUNTS:
        storage = torch.full((max(grids)*waves,), -1., device="cuda")
        for grid in grids:
            operations = {}
            for name in ("empty", "store"):
                entry = getattr(lib, f"run_{name}_{waves}")
                entry.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
                def launch(fn=entry):
                    rc = fn(None,storage.data_ptr(),grid,stream)
                    if rc:
                        raise RuntimeError(f"grid probe launch returned {rc}")
                operations[name] = launch
            storage[:grid*waves].fill_(-1)
            operations["empty"]()
            untouched = bool((storage[:grid*waves] == -1).all().item())
            operations["store"]()
            written = bool((storage[:grid*waves] == 1).all().item())
            markers, events = trace_pair(operations, 17)
            measured = extract_invocations(events, [x for tags in markers.values() for x in tags])
            sample = {name: [measured[m][0]["duration_us"] for m in tags] for name,tags in markers.items()}
            rows.append({"block_threads": waves*64, "grid_ctas": grid,"samples_us": sample,
                         "empty_median_us": median(sample["empty"]), "store_median_us": median(sample["store"]),
                         "empty_retained": untouched, "store_checked": written,
                         "kernels": {name: measured[tags[0]][0] for name,tags in markers.items()}})
    result = {"captured": datetime.now(timezone.utc).isoformat(), "uuid": str(device.uuid),
              "torch": torch.__version__, "source_hash": hashes, "units": device.multi_processor_count, "rows": rows}
    with gzip.open(Path("grid.json.gz"), "wt") as output:
        json.dump(result, output, separators=(",", ":"))


if __name__ == "__main__":
    main()
