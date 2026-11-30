"""One 64 KiB rank-coded all-reduce and peer exchange for transport verification."""
import json
import os
import socket
import torch
import torch.distributed as dist

local = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(local)
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
x = torch.full((16384,), float(rank + 1), device=f"cuda:{local}")
dist.all_reduce(x)
v = torch.full_like(x, rank)
y = torch.empty_like(x)
for req in dist.batch_isend_irecv([
    dist.P2POp(dist.isend, v, (rank + 1) % world),
    dist.P2POp(dist.irecv, y, (rank - 1) % world),
]):
    req.wait()
torch.cuda.synchronize()
res = {"host": socket.gethostname(), "rank": rank, "world": world,
       "received_peer": int(y[0]), "all_reduce_sum": float(x[0]),
       "correct": bool(((y == (rank - 1) % world) & (x == world * (world + 1) / 2)).all())}
print("DIST_CHECK", json.dumps(res), flush=True)
if not res["correct"]:
    raise RuntimeError(res)
dist.destroy_process_group()
