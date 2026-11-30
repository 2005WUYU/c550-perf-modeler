"""Materialize the selected channel gate's shared intermediate on C550."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import subprocess

import torch
from c550_source_candidates import quality, trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "plans", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    plans = json.loads(args.plans.read_bytes())
    offset, case = next((i, item) for i, item in enumerate(manifest["cases"]) if item["op"] == "channel_gate")
    plan = next(entry["implementations"]["selected"] for entry in plans["cases"] if entry["case_id"] == case["case_id"])
    strategy = plan["strategy"]
    (_, tm), (_, tn) = strategy["tile_sizes"][-2:]
    source = Path(__file__).with_name("operator_shared_gate.cu")
    flags = ["mxcc", "-gcc-version=11", "-x", "maca", "-std=c++17", "-O3", f"-DTILE_M={tm}", f"-DTILE_N={tn}",
             f"-DTHREADS={strategy['block_threads']}"]
    subprocess.run(flags + ["-shared", "-fPIC", str(source), "-lmcruntime", "-o", "shared-gate.so"], check=True)
    subprocess.run(flags + ["-maca-device-only", "-emit-llvm", "-S", str(source), "-o", "shared-gate.ll"], check=True)
    lib = ctypes.CDLL(str(Path("shared-gate.so").resolve()))
    fn = lib.run_gate
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(manifest["seed"] + offset)
    cpu = {key: torch.randn(spec["shape"], generator=generator) for key, spec in case["inputs"].items()}
    x, gate = cpu["x"].cuda(), cpu["gate"].cuda()
    oracle = cpu["x"] * cpu["gate"].sigmoid()
    eager = lambda: x * gate.sigmoid()
    ref = eager()
    out = torch.full_like(x, float("nan"))
    buffers = (x.data_ptr(), gate.data_ptr(), out.data_ptr(), *x.shape, torch.cuda.current_stream().cuda_stream)

    def native():
        status = fn(*buffers)
        if status:
            raise RuntimeError(f"MACA gate launch returned {status}")

    native()
    accuracy = {"vs_eager": quality(out, ref, case["precision"]), "vs_cpu": quality(out.cpu(), oracle, case["precision"])}
    calls = {"selected_maca": native, "eager": eager}
    marks, events = trace_pair(calls, 11)
    traces = extract_invocations(events, [tag for group in marks.values() for tag in group])
    flush = torch.empty(32 * 1024**2, device="cuda", dtype=torch.uint8)

    def clear_l2():
        flush.fill_(1)
        torch.cuda.synchronize()

    rows = {name: {"invocations": [traces[tag] for tag in marks[name]],
                   "pmu": sample_pmu(torch, run, clear_l2, 3, ("global_load_requests", "l2_read_transactions", "inst_executed"))}
            for name, run in calls.items()}
    rows["selected_maca"]["numerics"] = accuracy
    data = {"device": torch.cuda.get_device_properties(0).name, "captured_at": datetime.now(timezone.utc).isoformat(),
            "plan": plan, "contract": case, "implementations": rows, "planned_at": plans["created_at"]}
    with gzip.open(args.out, "wt") as stream:
        json.dump(data, stream, separators=(",", ":"))


if __name__ == "__main__":
    main()
