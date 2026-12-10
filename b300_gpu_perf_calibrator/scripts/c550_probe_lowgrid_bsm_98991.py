"""Measure synthetic low-grid producer-only BSM cohort cadence on MetaX C550 (GPU 2)."""
import argparse
import ctypes
import gzip
import itertools
import json
from pathlib import Path
import random
import subprocess

import torch
from probe_trace_utils import profile, representative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    torch.set_num_threads(1)

    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).split(".")[0].strip()
    cu_path = Path(__file__).with_name("c550_bsm_cohorts.cu").resolve()
    if not cu_path.is_file():
        cu_path = Path(__file__).resolve().parent / "archive" / "c550_bsm_cohorts.cu"
    so_path = Path("cohorts_lowgrid_98991.so").resolve()
    subprocess.run(
        [
            "mxcc",
            f"-gcc-version={gcc}",
            "-O3",
            "-x",
            "maca",
            "-std=c++17",
            "-fPIC",
            "-shared",
            str(cu_path),
            "-lmcruntime",
            "-o",
            str(so_path),
        ],
        check=True,
    )
    entry = ctypes.CDLL(str(so_path)).run
    entry.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    entry.restype = ctypes.c_int

    units = torch.cuda.get_device_properties(0).multi_processor_count
    stream = torch.cuda.current_stream().cuda_stream

    grids = (4, 8, 16, 26, 52)
    threads_list = (256, 512)
    schedules = ((2, 1), (4, 1), (4, 2))
    rows_list = (16, 32, 64)
    periods = (2, 8, 32)
    a_groups_list = (1, 8)
    trips_list = (8, 32, 80)

    setups = list(itertools.product(threads_list, schedules, rows_list, grids, periods, a_groups_list))
    random.Random(98991).shuffle(setups)

    limit = max(grids[-1], 64)
    # 32-row period chunks, 8 groups of 64 rows max -> allocate safely
    a = torch.ones((64, 64, 128, 8, 4), dtype=torch.int32, device="cuda")
    b = torch.ones((limit, 64, 128, 8, 4), dtype=torch.int32, device="cuda")
    y = torch.empty(limit, dtype=torch.int32, device="cuda")

    records = []
    for idx, (threads, (slots, group), rows, grid, period, a_groups) in enumerate(setups, 1):
        b_groups = (grid + a_groups - 1) // a_groups

        def make_kernel(trips):
            def run():
                status = entry(
                    threads, group, slots,
                    a.data_ptr(), b.data_ptr(), y.data_ptr(),
                    grid, trips, rows, period, a_groups, b_groups, stream,
                )
                if status:
                    raise RuntimeError(f"BSM cohort launch returned {status}")
            return run

        ops = {str(trips): make_kernel(trips) for trips in trips_list}
        traces = profile(ops, 5)
        timings = {}
        for depth, events in traces.items():
            duration, samples, selected = representative(events)
            timings[depth] = {
                "median_us": duration,
                "samples_us": samples,
                "representative": selected,
            }
        records.append({
            "threads": threads,
            "group": group,
            "slots": slots,
            "rows": rows,
            "grid": grid,
            "grid_per_cu": round(grid / float(units), 6),
            "period": period,
            "a_groups": a_groups,
            "b_groups": b_groups,
            "timings": timings,
            "correct": bool((y[:grid] == 2).all().item()),
        })
        if idx % 60 == 0 or idx == len(setups):
            print(f"[lowgrid_bsm] {idx}/{len(setups)} done", flush=True)

    payload = {
        "probe": "c550_lowgrid_bsm_cohorts_98991",
        "device": torch.cuda.get_device_name(0),
        "units": units,
        "torch": torch.__version__,
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"SAVED {args.out} records={len(records)}", flush=True)


if __name__ == "__main__":
    main()
