"""Measure independent 2- and 8-byte global store issue from Kineto and MCPTI."""
import ctypes
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import torch

from c550_source_candidates import trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations

def main(out):
    source = Path(__file__).with_suffix(".cu")
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    binary = Path("store-issue.so").resolve()
    subprocess.run(["mxcc", f"-gcc-version={gcc}", "-x", "maca", "-std=c++17", "-O3",
                    "-shared", "-fPIC", str(source), "-lmcruntime", "-o", str(binary)], check=True)
    entry = ctypes.CDLL(str(binary)).store_issue
    entry.argtypes = [ctypes.c_void_p] + [ctypes.c_int]*4 + [ctypes.c_void_p]
    prop = torch.cuda.get_device_properties(0)
    cu, stream = prop.multi_processor_count, torch.cuda.current_stream().cuda_stream
    rows = []
    for block in (64,128,256,512):
        for width in (2,8):
            output = torch.empty(cu * block * 8 * width, device="cuda", dtype=torch.uint8)
            def run(loops):
                rc = entry(output.data_ptr(), width, block, cu, loops, stream)
                if rc: raise RuntimeError(f"MACA global store launch returned {rc}")
            methods = {str(it): lambda it=it: run(it) for it in (16,112)}
            marks, events = trace_pair(methods, 17)
            traces = extract_invocations(events, [m for group in marks.values() for m in group])
            trials = {}
            for it, fn in methods.items():
                calls = [traces[m] for m in marks[it]]
                us = [sum(e["duration_us"] for e in c) for c in calls]
                pmu = sample_pmu(torch, fn, lambda: (fn(),torch.cuda.synchronize()),3,("global_store_requests",))
                expected = int(it) * 8 * cu * (block // 64)
                trials[it] = {"samples_us":us,"median_us":median(us),"pmu":pmu,"expected_requests":expected}
            rows.append({"lane_bytes":width,"resident_waves":block//64,"grid":cu,"block":block,"trials":trials})
    with gzip.open(out, "wt") as f:
        json.dump({"device":prop.name,"uuid":str(prop.uuid),"torch":torch.__version__,"scope":"One CTA per CU, contiguous per-lane stores, eight independent instructions","cases":rows},f,separators=(",", ":"))

if __name__ == "__main__":
    main(Path(sys.argv[1]))
