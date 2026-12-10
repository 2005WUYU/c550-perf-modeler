"""Measure producer-only BSM cadence versus simultaneous CTAs and source reuse."""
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
from operator_pmu_control import sample_pmu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads",type=int,nargs="+",default=(256,512))
    options = parser.parse_args()
    torch.set_num_threads(1)
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).split(".")[0].strip()
    subprocess.run(["mxcc", "-gcc-version="+gcc, "-O3", "-x", "maca", "-std=c++17",
                    "-fPIC", "-shared", "c550_bsm_cohorts.cu", "-o", "cohorts.so",
                    "-lmcruntime"], check=True)
    entry = ctypes.CDLL(str(Path("cohorts.so").resolve())).run
    entry.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*3 + [ctypes.c_int]*6 + [ctypes.c_void_p]
    units = torch.cuda.get_device_properties(0).multi_processor_count
    stream = torch.cuda.current_stream().cuda_stream
    records = []
    schedules = ((2,1),(2,2),(4,1),(4,2),(4,4))
    address_sets = list(itertools.product((2,8,32,128),(1,8)))
    setups = list(itertools.product(options.threads, schedules, (16,32,64), (0.5,1,1.5,2,3), address_sets))
    random.Random(98962).shuffle(setups)
    # Shared A groups versus independently advanced B groups; buffer contents
    # agree across topologies. Source period changes only the coalesced address.
    limit = max(int(3*units), 64)
    a, b = (torch.ones((limit,64,128,8,4), dtype=torch.int32, device="cuda") for _ in range(2))
    y = torch.empty(limit, dtype=torch.int32, device="cuda")
    for threads, (slots,group), rows, load, (period, a_groups) in setups:
        grid = int(units * load)
        b_groups = (grid + a_groups - 1) // a_groups
        def kernel(trips):
            def run():
                status = entry(threads,group,slots,a.data_ptr(),b.data_ptr(),y.data_ptr(),grid,trips,
                               rows,period,a_groups,b_groups,stream)
                if status:
                    raise RuntimeError(f"BSM cohort launch returned {status}")
            return run
        ops = {str(trips):kernel(trips) for trips in (8, 32, 80)}
        traces = profile(ops, 5)
        times = {}
        for depth, events in traces.items():
            duration, samples, selected = representative(events)
            times[depth] = dict(median_us=duration, samples_us=samples, representative=selected)
        counters = {}
        if rows == 32 and threads == 512 and grid == 2*units and period in (2,128):
            counters = sample_pmu(torch,ops["80"],torch.cuda.synchronize,2,
                                  ("global_load_requests","l2_read_transactions"))
        records.append(dict(threads=threads, group=group, slots=slots, rows=rows, period=period, grid=grid,
                            a_groups=a_groups,b_groups=b_groups,timings=times,counters=counters,
                            correct=bool((y[:grid]==2).all())))
        if len(records) % 30 == 0:
            print(len(records),len(setups),flush=True)
    with gzip.open("rings.json.gz","wt") as f:
        json.dump(dict(units=units,records=records),f,separators=(",",":"))


if __name__ == "__main__":
    main()
