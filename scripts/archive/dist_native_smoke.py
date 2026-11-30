"""Exercise real aligned tensor payloads with all four direct MCCL primitives."""
import json
import os
import socket
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from perf_modeler.c550_harness.native_mccl import NativeMCCL
from perf_modeler.c550_harness.maca_capture import capture_single_stream, maca_stream

torch.cuda.set_device(0)
dist.init_process_group("gloo")
rank, world = dist.get_rank(), dist.get_world_size()
x = torch.full((world,1024),float(rank+1),device="cuda")
out = torch.empty_like(x)
rs = torch.empty_like(x[0])
native = NativeMCCL(dist.group.WORLD)
report = {}
def validate():
    for primitive,z in (("allreduce",out),("reducescatter",rs),("alltoall",out),("p2p_bidir",out)):
        native.exchange(x,z,primitive)
        if primitive == "alltoall":
            expected = torch.arange(1,world+1,device="cuda")[:,None]
        else:
            expected = (rank-1)%world+1 if primitive=="p2p_bidir" else world*(world+1)/2
        report[primitive] = bool((z == expected).all().item())
validate()
with maca_stream(torch,0) as s:
    graph = torch.cuda.CUDAGraph()
    with capture_single_stream(torch,s,graph):
        native.exchange(x,out,"allreduce")
    graph.replay()
    report["graph_allreduce"] = bool((out == world*(world+1)/2).all().item())
if world in (2,4,8):
    from perf_modeler.catalog.registry import generate_full_1800_suite
    from perf_modeler.c550_harness.comm_reference import make_reference, stages
    matched = [sp for sp in generate_full_1800_suite() if stages(sp) and stages(sp)[0].comm_world_size==world]
    def factory(key,shape,dtype,device):
        const = {"Act":(rank+1)*0.125,"Weight":0.03125,"PartialHidden":rank+1,"Residual":2,"Gamma":3}
        return torch.full(shape,const[key],dtype=dtype,device=device)
    for prefix in ("llm_m10","llm_c08"):
        spec=next(sp for sp in matched if sp.op_id.startswith(prefix))
        fn,tag,_=make_reference(spec,torch.device("cuda:0"),native,factory)
        result=fn()
        if prefix=="llm_m10":
            h,norm=result
            hval=world*(world+1)/2+2
            details={"residual_errors":int((h!=hval).sum().item()),"norm_max_abs":float((norm.float()-3).abs().max().item())}
            correct=details["residual_errors"]==0 and details["norm_max_abs"]<0.035
            elements=h.numel()+norm.numel()
        else:
            k=spec.tensor_map()["Act"].shape[-1]
            expected = float(torch.tensor(world*(world+1)*k/512,dtype=result.dtype))
            max_error=float((result.float()-expected).abs().max().item())
            details={"expected":expected,"max_abs":max_error}
            correct=max_error<=max(0.01*abs(expected),0.015625)
            elements=result.numel()
        print("OP_CHECK",json.dumps({"op_id":spec.op_id,"config_id":spec.config_id,"rank":rank,"world":world,
                                     "elements":elements,"correct":correct,**details}),flush=True)
        report[tag]=correct
print("DIST_CHECK", json.dumps({"host":os.getenv("C550_HOST",socket.gethostname()),"rank":rank,"world":world,"results":report}),flush=True)
del graph
torch.cuda.synchronize()
native.close()
dist.destroy_process_group()
if not all(report.values()): raise RuntimeError(report)
