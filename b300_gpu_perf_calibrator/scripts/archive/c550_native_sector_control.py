"""Compare bare per-instance counter windows with and without exactly one native GEMM launch."""
import argparse
import ctypes
import gzip
import hashlib
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

from c550_native_panel import launcher
from c550_broadcast_layers import capture_trace
from perf_modeler.c550_harness.pmu import Events


def load_configs(path):
    blocks = re.findall(r'extern "C" int launch_(\d+)\([^}]+?native_panel<([\d, ]+)>', path.read_text(), re.S)
    result = {}
    for index, config in blocks:
        values = tuple(map(int, config.split(",")))
        tile_m, tile_n, tile_k, threads, stages, group, swizzle, direct, relu = values[:9]
        if (tile_m, tile_n, threads, stages, group, swizzle, direct, relu) != (32,64,512,2,8,1,1,0):
            continue
        shape = values[9:]
        if tile_k in (16,32,64) and shape in ((),(385,384,576)):
            name = ("static" if shape else "dynamic") + f"_k{tile_k}"
            result[name] = int(index)
    if len(result) != 6:
        raise ValueError(f"Expected the six third-projection launches, found {result}")
    return result


def collect(library_path, bindings, output, epochs):
    import torch
    torch.cuda.set_device(0)
    torch.manual_seed(79145)
    stream = torch.cuda.current_stream().cuda_stream
    props = torch.cuda.get_device_properties(0)
    x = torch.randn((385,576),device="cuda",dtype=torch.bfloat16)
    w = torch.randn((384,576),device="cuda",dtype=torch.bfloat16)
    out = torch.empty((385,384),device="cuda",dtype=torch.bfloat16)
    gold = (x.cpu().double() @ w.cpu().double().T).bfloat16()
    flush = torch.empty(32 * 1024**2, dtype=torch.uint8, device="cuda")
    indices = load_configs(bindings)
    lib = ctypes.CDLL(str(library_path.resolve()))
    ops = {k:launcher(lib,index,x,w,out,stream) for k,index in indices.items()}
    for op in ops.values():
        out.fill_(float("nan"))
        op()
        torch.testing.assert_close(out.cpu(),gold,rtol=0.015625,atol=0.25)
    def prepare(cache, name):
        if cache=="hot":
            ops[name]()
        else:
            flush.fill_(1)
        torch.cuda.synchronize()

    # One organization per event. Alternate empty/real within each same-preparation
    # pair, and permute implementation and cache order independently in each epoch.
    schedule = []
    for epoch in range(epochs):
        pairs = [(cache, name) for cache in ("hot","flushed") for name in sorted(ops)]
        random.Random(79145+epoch).shuffle(pairs)
        for i, (cache,name) in enumerate(pairs):
            order = ("empty","real") if (epoch+i)%2==0 else ("real","empty")
            for kind in order:
                schedule.append((epoch, cache, name, kind))
    def no_op():
        pass

    traces = []
    for epoch,cache,name,kind in schedule:
        # Record representative blank and real device windows separately from MCPTI.
        key = f"{epoch}/{cache}/{name}/{kind}"
        traces.append((key,lambda c=cache,n=name:prepare(c,n),ops[name] if kind=="real" else no_op))
    spans = capture_trace(torch,traces)
    for mark, events in spans.items():
        count = int(mark.endswith("/real"))
        if len(events)!=count:
            raise ValueError(f"{mark} contained {len(events)} device activities, expected {count}")

    meter = Events(0,["l2_read_transactions","dram_read_transactions","global_load_requests","inst_executed"])
    counters = {}
    for event_id,label in meter.labels.items():
        sequence = iter(schedule)
        active = None
        def pre():
            nonlocal active
            active = next(sequence)
            _, cache, name, _ = active
            prepare(cache,name)
        def run():
            _, _, name, kind = active
            if kind=="real":
                ops[name]()
        counters[label] = meter.measure(event_id,run,pre,repeats=len(schedule))
    meta = dict(device=props.name,uuid=str(props.uuid),torch=torch.__version__,
                captured_at=datetime.now(timezone.utc).isoformat(),
                library_sha256=hashlib.sha256(library_path.read_bytes()).hexdigest(),
                bindings_sha256=hashlib.sha256(bindings.read_bytes()).hexdigest(),
                seed=79145, shape_mnk=[385,384,576],indices=indices,flush_bytes=flush.numel(),
                addresses=[x.data_ptr(),w.data_ptr(),out.data_ptr()],epochs=epochs,
                schedule=schedule,spans=spans,events=counters,issues=meter.issues)
    with gzip.open(output,"wt") as destination:
        json.dump(meta,destination,separators=(",",":"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library",type=Path,default=Path("native-panel.so"))
    parser.add_argument("--bindings",type=Path,default=Path("native_panel_bindings.inc"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=6)
    args=parser.parse_args()
    collect(args.library,args.bindings,args.out,args.epochs)
