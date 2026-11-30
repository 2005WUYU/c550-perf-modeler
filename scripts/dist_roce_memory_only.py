"""24 unique GPUs: host→peer GPU setup, timed GPU→GPU Write, GPU→peer host readback."""
import ctypes as C
import json
import os
import statistics
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
local=int(os.environ["LOCAL_RANK"])
os.environ.update(MACA_VISIBLE_DEVICES=str(local),CUDA_VISIBLE_DEVICES=str(local),C550_LOCAL_RANK=str(local))
import numpy as np
import torch.distributed as dist
from perf_modeler.c550_harness.roce_transfer import RoCE

dist.init_process_group("gloo")
ring=RoCE(dist.group.WORLD)
runtime=C.CDLL("/opt/maca/lib/libmcruntime.so")
if runtime.mcSetDevice(0): raise RuntimeError("mcSetDevice")
pci=C.create_string_buffer(64)
if runtime.mcDeviceGetPCIBusId(pci,64,0): raise RuntimeError("PCI device")
routes=ring.gather({"rank":ring.rank,"host":os.environ["C550_HOST"],"pci":pci.value.decode(),**ring.transport})
p1=p2=ring.rank
for _ in range(3): p1=routes[p1]["peer_previous"]
out=[]
for size in (4096,1048576,8388608,67108864):
    src,dst=C.c_void_p(),C.c_void_p()
    for ptr in (src,dst):
        if runtime.mcMalloc(C.byref(ptr),C.c_size_t(size)): raise RuntimeError("GPU MR allocation")
    pattern=np.arange(size,dtype=np.uint8)
    pattern*=np.uint8(13);pattern+=np.uint8(ring.rank+1)
    recovered=np.zeros_like(pattern)
    setup=ring.prepare_raw(pattern.ctypes.data,src.value,size)
    copy=ring.prepare_raw(src.value,dst.value,size)
    readback=ring.prepare_raw(dst.value,recovered.ctypes.data,size)
    setup()
    dist.barrier()
    times=[]
    for i in range(8):
        dist.barrier()
        t=time.perf_counter_ns()
        copy()
        if i>1:times.append((time.perf_counter_ns()-t)/1000)
    readback()
    expected=pattern-np.uint8(ring.rank+1)+np.uint8(p1+1)
    errors=int(np.count_nonzero(recovered!=expected))
    record={"rank":ring.rank,"source_rank_after_three_writes":p1,"mismatches":errors,"samples_us":times}
    group=ring.gather(record)
    if any(x["mismatches"] for x in group): raise RuntimeError(str(group))
    maxima=[max(s) for s in zip(*(x["samples_us"] for x in group))]
    out.append({"bytes_per_rank":size,"world_slowest_rank_samples_us":maxima,
                "median_us":statistics.median(maxima),"ranks":group})
    if ring.rank==0:
        path=Path("build/distributed/24gpu-roce-memory.json")
        path.write_text(json.dumps({"path":"CPU posted IBV_WR_RDMA_WRITE_WITH_IMM; timed GPU MR -> GPU MR; host CQ",
                                    "world":ring.world,"routes":routes,"measurements":out}))
    ring.release()
    for ptr in (src,dst):runtime.mcFree(ptr)
ring.close()
dist.destroy_process_group()
