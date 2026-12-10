"""One checked GPUDirect RDMA Write on a ring passing through all nodes."""
import os
import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from perf_modeler.c550_harness.roce_transfer import RoCE

torch.cuda.set_device(0)
dist.init_process_group("gloo")
ring=RoCE(dist.group.WORLD)
for n in (4096, 1024*1024):
    x=torch.full((n,),ring.rank+1,device="cuda",dtype=torch.uint8)
    y=torch.zeros_like(x)
    send=ring.prepare(x,y,"roce_write")
    send()
    ok=bool((y==ring.prev+1).all().item())
    print("VERIFY",json.dumps({"rank":ring.rank,"bytes":n,"verified":ok,"observed_min":int(y.min().item()),"observed_max":int(y.max().item()),"mismatches":int((y!=ring.prev+1).sum().item()),**ring.transport}),flush=True)
    if not all(ring.gather(ok)):raise RuntimeError("payload mismatch")
    ring.release()
ring.close()
dist.destroy_process_group()
