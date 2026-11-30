"""Run the installed ATen dispatch selector in two fresh processes on identical IPC buffers."""
import argparse
import gzip
import json
import os
from pathlib import Path

SWITCH = "PYTORCH_DISABLE_ELEMENTWISE_2_2_BROADCAST"


def collect(experiment, tensors, out, file):
    if experiment == "default":
        os.environ.pop(SWITCH, None)
    else:
        os.environ[SWITCH] = "1"
    import torch
    from c550_broadcast_layers import capture_trace
    from operator_pmu_control import sample_pmu
    from pmu_inventory import inventory
    torch.cuda.set_device(0)
    x, row, activated, channel = tensors
    ops = {"row_add":lambda: torch.add(x, row, out=out),
           "channel_mul":lambda: torch.mul(activated, channel, out=out)}
    refs = {"row_add":x+row,"channel_mul":activated*channel}
    for name, fn in ops.items():
        fn()
        torch.testing.assert_close(out, refs[name], rtol=0, atol=0)
    def warm(fn):
        def prepare():
            fn()
            torch.cuda.synchronize()
        return prepare
    actions = [(f"{name}/{i}", warm(fn), fn) for i in range(12)
               for name,fn in (list(ops.items()) if i % 2 == 0 else reversed(list(ops.items())))]
    spans = capture_trace(torch, actions)
    supported = inventory()
    metrics = [n for n in ("dram_read_bytes", "l2_read_transactions", "inst_executed", "gld_transactions")
               if n in supported]
    counters = {name:sample_pmu(torch,fn,warm(fn),3,metrics) for name,fn in ops.items()}
    with gzip.open(file,"wt") as f:
        json.dump(dict(mode=experiment, torch=torch.__version__, uuid=str(torch.cuda.get_device_properties(0).uuid),
                       pointers=[t.data_ptr() for t in (*tensors,out)], spans=spans, counters=counters),
                  f,separators=(",",":"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import tempfile
    import torch
    import torch.multiprocessing as mp
    torch.cuda.set_device(0)
    torch.manual_seed(71129)
    x = torch.randn((79,1153),device="cuda")
    row = torch.randn((79,1),device="cuda")
    channel = torch.randn((1153,),device="cuda")
    activation = (x+row).relu()
    out = torch.empty_like(x)
    torch.cuda.synchronize()
    runs=[]
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("default", "disabled", "disabled", "default"):
            path = Path(tmp) / f"{mode}.gz"
            worker = mp.get_context("spawn").Process(target=collect,args=(mode,(x,row,activation,channel),out,path))
            worker.start(); worker.join()
            if worker.exitcode:
                raise RuntimeError(f"ATen dispatch worker {mode} exited {worker.exitcode}")
            with gzip.open(path,"rt") as f:
                runs.append(json.load(f))
    with gzip.open(args.out,"wt") as f:
        json.dump({"switch":SWITCH,"storage":"same parent GPU buffers via torch CUDA IPC","runs":runs},f,separators=(",",":"))


if __name__ == "__main__":
    main()
