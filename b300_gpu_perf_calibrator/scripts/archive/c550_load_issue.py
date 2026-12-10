"""Measure incremental wave load throughput using two loop lengths and the MCPTI request counter."""
import argparse
import ctypes
import gzip
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import torch
from c550_source_candidates import trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bsm-concurrency", action="store_true",
                        help="measure one cooperative CTA per CU at 1, 2, 4 or 8 waves")
    parser.add_argument("--output", type=Path, default=Path("load-issue-raw.json.gz"))
    parser.add_argument("--operand-owners", action="store_true", help="mask input loads to 1, 2, 4 or 8 waves of a 512-thread CTA")
    args = parser.parse_args()
    source_path = Path(__file__).with_suffix(".cu")
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    flags = ["mxcc", f"-gcc-version={gcc}", "-x", "maca", "-std=c++17", "-O3"]
    subprocess.run(flags + ["-shared", "-fPIC", str(source_path), "-lmcruntime", "-o", "issue.so"], check=True)
    subprocess.run(flags + ["-maca-device-only", "-S", "-emit-llvm", str(source_path), "-o", "issue.ll"], check=True)
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    lib = ctypes.CDLL(str(Path("issue.so").resolve()))
    fn = lib.operand_owners if args.operand_owners else lib.bsm_concurrency if args.bsm_concurrency else lib.issue_probe
    fn.argtypes = [ctypes.c_void_p]*2 + [ctypes.c_int]*(3 if args.bsm_concurrency else 4) + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    # At the widest access these 32 stripes occupy 1 MiB, well inside the device L2.
    max_threads = 512 if args.bsm_concurrency or args.operand_owners else 256
    source = torch.randint(0, 256, (32 * max_threads * 8 * 16,), device="cuda", dtype=torch.uint8)
    output = torch.empty(props.multi_processor_count * 4 * 256, device="cuda", dtype=torch.int32)
    stream = torch.cuda.current_stream().cuda_stream
    rows = []
    inputs = [(width, False) for width in (2,4,8,16)] + [(16, True)]
    groups = [(width,direct,grid,256) for width,direct in inputs for grid in (2*props.multi_processor_count, 4*props.multi_processor_count)]
    if args.bsm_concurrency:
        groups = [(16, True, props.multi_processor_count, block) for block in (64, 128, 256, 512)]
    if args.operand_owners:
        groups = [(width, False, props.multi_processor_count, owners * 64)
                  for width in (2, 8) for owners in (1, 2, 4, 8)]
    random.Random(79143).shuffle(groups)
    for width,direct,grid,block in groups:
        def run(loops):
            config = (width,block//64) if args.operand_owners else (block,) if args.bsm_concurrency else (width, direct)
            status = fn(source.data_ptr(), output.data_ptr(), *config, grid, loops, stream)
            if status: raise RuntimeError(f"MACA status {status}")
        operations = {str(loops): (lambda loops=loops: run(loops)) for loops in (16,112)}
        marks, raw = trace_pair(operations, 9)
        events = extract_invocations(raw,[m for group in marks.values() for m in group])
        trials = {}
        for key, op in operations.items():
            def warm():
                run(16)
                torch.cuda.synchronize()
            counter = sample_pmu(torch, op, warm, 3, ("global_load_requests","inst_executed","l2_read_transactions"))
            calls = [events[m] for m in marks[key]]
            trials[key] = {"invocations":calls, "median_us":median(sum(e["duration_us"] for e in call) for call in calls),
                           "pmu":counter,"expected_wave_loads":int(key)*8*grid*(block//64)}
        short,long = trials["16"],trials["112"]
        delta_us = long["median_us"] - short["median_us"]
        counts = [trial["pmu"]["sdk_counts"]["global_load_requests"] for trial in (short,long)]
        rows.append({"lane_bytes":width,"engine":"bsm_direct" if direct else "ldg",
                     "grid":grid,"block":512 if args.operand_owners else block,"issuing_waves_per_cta":block//64,"unroll":8,"delta_device_us":delta_us,
                     "requests_per_us":(counts[1]-counts[0])/delta_us,"trials":trials})
    report = {"device":props.name,"uuid":str(props.uuid),"capture_finished":datetime.now(timezone.utc).isoformat(),"cases":rows}
    with gzip.open(args.output,"wt") as f:
        json.dump(report,f,separators=(",",":"))


if __name__=="__main__":
    main()
