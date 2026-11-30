"""Measure differential CTA barrier and dependent BSM costs without an operator workload."""
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import random
from statistics import median
import subprocess

import torch
from c550_source_candidates import trace_pair
from perf_modeler.c550_harness.operator_trace import extract_invocations


def trace(operations, repeats):
    marks, raw = trace_pair(operations, repeats)
    events = extract_invocations(raw, [tag for group in marks.values() for tag in group])
    return {name: [events[tag] for tag in group] for name, group in marks.items()}


def main():
    source = Path(__file__).with_suffix(".cu")
    flags = ["mxcc","-gcc-version=11","-x","maca","-std=c++17","-O3"]
    subprocess.run(flags + ["-shared","-fPIC",str(source),"-lmcruntime","-o","primitives.so"],check=True)
    subprocess.run(flags + ["-maca-device-only","-S","-emit-llvm",str(source),"-o","primitives.ll"],check=True)
    lib = ctypes.CDLL(str(Path("primitives.so").resolve()))
    ptr, cint = ctypes.c_void_p, ctypes.c_int
    lib.launch.argtypes = [cint,cint,ptr,ptr,cint,cint,ptr]
    lib.spin.argtypes = [ptr,ctypes.c_uint,ptr]
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    stream = torch.cuda.current_stream().cuda_stream
    src = torch.ones(65536 * 4, device="cuda",dtype=torch.int32)
    out = torch.zeros(props.multi_processor_count * 1024, device="cuda",dtype=torch.int32)
    buf = torch.zeros(1,device="cuda",dtype=torch.int64)
    spin_ticks = (4000, 40000)
    def spin(ticks):
        if lib.spin(buf.data_ptr(),ticks,stream):
            raise RuntimeError("Clock-spin launch failed")
    sp = trace({str(ticks):(lambda ticks=ticks: spin(ticks)) for ticks in spin_ticks}, 13)
    spans = [median(t[0]["duration_us"] for t in sp[str(v)]) for v in spin_ticks]
    clock_ticks_per_us = (spin_ticks[1] - spin_ticks[0]) / (spans[1] - spans[0])

    rows = []
    paths = ("alu","barrier","ldg","bsm","bsm_barrier")
    groups = [(threads,grid) for threads in (64,128,256,512,1024) for grid in (1,props.multi_processor_count)]
    random.Random(93617).shuffle(groups)
    for threads, grid in groups:
        ops, expected_outputs = {}, {}
        for trips in (17,61,109):
            for mode, name in enumerate(paths):
                def run(mode=mode,trips=trips):
                    if lib.launch(threads,mode,src.data_ptr(),out.data_ptr(),grid,trips,stream):
                        raise RuntimeError(f"Primitive launch failed for {threads}, {grid}, {mode}")
                run()
                result = out[:grid*threads].cpu()
                if trips not in expected_outputs:
                    expected_outputs[trips] = result
                if not torch.equal(result,expected_outputs[trips]):
                    raise ValueError("Primitive variants produced different address chains")
                ops[f"{name}/{trips}"] = run
        rows.append({"threads":threads, "grid":grid, "invocations":trace(ops,9)})
    report = {"device":props.name,"uuid":str(props.uuid),"captured_at":datetime.now(timezone.utc).isoformat(),
              "clock_ticks_per_us":clock_ticks_per_us,"spin_invocations":sp,"cases":rows}
    with gzip.open("panel-primitives-raw.json.gz","wt") as file:
        json.dump(report,file,separators=(",",":"))


if __name__=="__main__":
    main()
