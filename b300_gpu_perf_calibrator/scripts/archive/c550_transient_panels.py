"""C550 finite-panel capture: uninstrumented activities, same-wave clocks, separate MCPTI replay."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import tempfile

MODES = ("scaffold","barrier","consumer","producer","combined")
PANELS = (1,2,4,8)


def compile_probe():
    src = Path(__file__).with_suffix(".cu")
    flags = ["mxcc","-gcc-version=11","-O3","-std=c++17","-x","maca"]
    subprocess.run(flags+["-shared","-fPIC",str(src),"-lmcruntime","-o","transient-panels.so"],check=True)
    subprocess.run(flags+["-maca-device-only","-emit-llvm","-S",str(src),"-o","transient-panels.ll"],check=True)
    lib = ctypes.CDLL(str(Path("transient-panels.so").resolve()))
    i,ptr=ctypes.c_int,ctypes.c_void_p
    lib.launch.argtypes=[i,i,i,ptr,ptr,ptr,i,i,ptr]
    lib.prepare_read.argtypes=[ptr,ptr,i,i,ptr]
    lib.spin.argtypes=[ptr,ctypes.c_uint,ptr]
    return lib,{k:sha256(p.read_bytes()).hexdigest() for k,p in
                (("source",src),("dll",Path("transient-panels.so")),("target_ir",Path("transient-panels.ll")))}


def main():
    import torch
    from c550_panel_primitives import trace
    from operator_pmu_control import sample_pmu
    from c550_native_panel import COUNTERS
    from perf_modeler.c550_harness.operator_trace import extract_invocations
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--profile",type=Path,default=Path("profiles/c550_operator_profile.json"))
    args=p.parse_args()
    profile=json.loads(args.profile.read_bytes())
    lib,hashes=compile_probe()
    props=torch.cuda.get_device_properties(0)
    stream=torch.cuda.current_stream().cuda_stream
    cu=props.multi_processor_count
    scratch_bytes=4*profile["quota"]["l2_cache_total_bytes"]
    trash=torch.ones(scratch_bytes//4,dtype=torch.int32,device="cuda")
    sink=torch.empty(cu*256,dtype=torch.int32,device="cuda")
    ticks=torch.zeros(1,dtype=torch.int64,device="cuda")
    def checked(rc):
        if rc:raise RuntimeError(f"MACA returned {rc}")
    spins=trace({str(t):lambda t=t: checked(lib.spin(ticks.data_ptr(),t,stream)) for t in (4000,40000)},11)
    times=[median(ev[0]["duration_us"] for ev in spins[str(t)]) for t in (4000,40000)]
    clock_rate=(40000-4000)/(times[1]-times[0])
    data=dict(device=props.name,uuid=str(props.uuid),profile_id=profile["profile_id"],hardware=profile["quota"]["arch_code"],
              identity=profile["quota"]["driver_and_toolchain"],torch=torch.__version__,actual_compiler=subprocess.check_output(["mxcc","--version"],text=True).strip(),
              started_at=datetime.now(timezone.utc).isoformat(),compiled_sha256=hashes,
              clock_ticks_per_us=clock_rate,spin_invocations=spins,cache_sweep_bytes=scratch_bytes,
              clock_fields=["first_issue","first_ready","first_consume","first_reuse","total"],cases=[])
    for threads in (64,256):
        for grid in (1,cu):
            largest=grid*threads*max(PANELS)
            src=torch.arange(largest*4,dtype=torch.int32,device="cuda")
            out=torch.empty(grid*threads,dtype=torch.int32,device="cuda")
            clocks=torch.empty(grid*threads//64,5,dtype=torch.int64,device="cuda")
            ops,prep,entries={},{},{}
            for panels in PANELS:
                rows=torch.arange(grid*threads,dtype=torch.int64)
                base=(rows//threads)*panels*threads
                peer=(rows%threads + (1 if threads==64 else 64))%threads
                expected=(4*panels*(base+peer)+4*threads*(panels*(panels-1)//2)).int()
                for cache in ("pre_read","evicted"):
                    for mode, name in enumerate(MODES):
                        key=f"{panels}/{cache}/{name}"
                        def prepare(cache=cache,panels=panels):
                            region=src if cache=="pre_read" else trash
                            length=(grid*threads*panels) if cache=="pre_read" else trash.numel()//4
                            checked(lib.prepare_read(region.data_ptr(),sink.data_ptr(),length,cu,stream))
                        def run(stamped=False,mode=mode,panels=panels):
                            checked(lib.launch(threads,mode,int(stamped),src.data_ptr(),out.data_ptr(),
                                               clocks.data_ptr(),grid,panels,stream))
                        prepare();run()
                        target=expected if name=="combined" else (peer+1).mul(panels).int() if name=="consumer" else torch.zeros_like(expected)
                        if not torch.equal(out.cpu(),target): raise RuntimeError(f"Output mismatch for {key}")
                        prep[key],ops[key]=prepare,run
                        entries[key]=dict(panels=panels,cache=cache,mode=name)
            tags={k:[] for k in ops}
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                for rep in range(9):
                    order=list(ops);random.Random(98627+rep).shuffle(order)
                    for key in order:
                        prep[key]()
                        mark=f"{key}/{rep}";tags[key].append(mark)
                        with torch.profiler.record_function(mark): ops[key]()
                torch.cuda.synchronize()
            with tempfile.TemporaryDirectory() as td:
                f=Path(td)/"trace.json";prof.export_chrome_trace(str(f));raw=json.loads(f.read_bytes())["traceEvents"]
            calls=extract_invocations(raw,[tag for group in tags.values() for tag in group])
            for key,run in ops.items():
                e=entries[key];e["invocations"]=[calls[tag] for tag in tags[key]]
                e["device_clocks"]=[]
                for _ in range(5):
                    prep[key]();run(True)
                    e["device_clocks"].append(clocks.cpu().tolist())
                def prepare_counter(key=key):
                    prep[key]();torch.cuda.synchronize()
                e["pmu"]=sample_pmu(torch,run,prepare_counter,3,metrics=COUNTERS)
            data["cases"].append(dict(threads=threads,grid=grid,panel_bytes_per_cta=16*threads,variants=list(entries.values())))
            with gzip.open(args.out,"wt") as f:json.dump(data,f,separators=(",",":"))
            print(threads,grid,flush=True)


if __name__=="__main__":
    main()
