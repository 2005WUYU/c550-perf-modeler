"""Exact-world catalog execution with per-repetition slowest-rank event timing."""
from datetime import timedelta
import gc
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import time

import torch
import torch.distributed as dist

from .comm_reference import make_reference, stages
from .single_observations import case_seed, device_identity
from .comm_prediction import prediction


def gather(value, group):
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, value, group=group)
    return result


def measure(fn, device, flush, control, warmup, iters, mode):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    if mode == "graph":
        from .maca_capture import capture_single_stream, maca_stream
        graph = torch.cuda.CUDAGraph()
        with maca_stream(torch, device) as stream:
            with torch.cuda.stream(stream):
                fn()
            stream.synchronize()
            with capture_single_stream(torch, stream, graph):
                captured_output = fn()
            return measure_repeats(graph.replay, device, flush, control, iters)
    return measure_repeats(fn, device, flush, control, iters)


def measure_repeats(replay, device, flush, control, iters):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    local = []
    for _ in range(iters):
        flush.add_(1)
        torch.cuda.synchronize(device)
        dist.barrier(group=control)
        start.record()
        output = replay()
        end.record()
        end.synchronize()
        local.append(round(start.elapsed_time(end)*1000,3))
    return local



def atomic_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def run(specs, platform, profile, output_json, output_md, device, timing, warmup, iters, resume):
    from .distributed_benchmark_runner import _summarize_records_payload, _write_markdown_summary
    rank, world = dist.get_rank(), dist.get_world_size()
    control = dist.new_group(backend="gloo",timeout=timedelta(minutes=15))
    selected = [s for s in specs if stages(s) and all(c.comm_world_size == world for c in stages(s))]
    if not selected:
        raise ValueError(f"No distributed catalog configuration requests world_size={world}")
    targets = ["event","graph"] if timing == "both" else [timing]
    layout = gather({"rank":rank, "local_rank":int(os.environ.get("C550_LOCAL_RANK",os.environ["LOCAL_RANK"])),
                     "hostname":os.environ.get("C550_HOST",socket.gethostname()),
                     "control_backend":dist.get_backend(),"device_backend":"native MCCL", **device_identity(torch,device)},control)
    path = Path(output_json)
    cases = path.parent / (path.stem + ".cases")
    path.parent.mkdir(exist_ok=True,parents=True)
    if rank==0:
        cases.mkdir(exist_ok=True)
    source = hashlib.sha256()
    for name in ("comm_reference.py","comm_campaign.py","native_mccl.py","maca_capture.py","roce_write.cpp","roce_transfer.py"):
        source.update(Path(__file__).with_name(name).read_bytes())
    timing_cfg = {"world_size":world, "rank_layout":layout, "warmup":warmup, "iters":iters,"timing":timing,
                  "source_sha256":source.hexdigest(),"profile_id":profile.profile_id,
                  "profile_sha256":os.environ.get("C550_PROFILE_SHA256"),
                  "transport_log":os.environ.get("C550_TRANSPORT_LOG")}
    if all(st.comm_primitive=="roce_write" for spec in selected for st in stages(spec)) and world>=16:
        from .roce_transfer import RoCE
        native = RoCE(control)
        sig = torch.full((32*1024,),rank+1,device=device,dtype=torch.uint8)
        dest = torch.empty_like(sig)
        post = native.prepare(sig,dest,"roce_write")
        post()
        verified = bool((dest == native.prev+1).all().item())
        routes = gather({**native.transport,"rank":rank,"verified_bytes":sig.numel() if verified else 0},control)
        if any(not p["verified_bytes"] for p in routes):
            raise RuntimeError(f"GPU RDMA payload mismatch: {routes}")
        print("ROCE_ROUTE",json.dumps(routes[rank]),flush=True)
        timing_cfg["transport_by_rank"]=routes
        layout[rank]["device_backend"]="ibverbs"
        timing_cfg["rank_layout"]=gather(layout[rank],control)
        native.release()
    else:
        from .native_mccl import NativeMCCL
        native = NativeMCCL(control)
        zero = torch.zeros(1,device=device)
        native.exchange(zero,zero,"allreduce")
    torch.cuda.synchronize(device)
    flush = torch.zeros((16*1024*1024,),device=device,dtype=torch.int32)
    rows=[]
    started=time.monotonic()
    for i,s in enumerate(selected):
        name=f"{s.op_id}__{s.config_id}.json"
        cp=cases/name
        saved=None
        if rank==0 and resume and cp.exists():
            old=json.loads(cp.read_text())
            same=all(old["measurement"][k]==v for k,v in timing_cfg.items() if k not in ("rank_layout","transport_log"))
            same = same and old["measurement"]["rank_layout"]==layout
            if same and all(old["timing_observations"].get(k,{}).get("status")=="measured" for k in targets):
                saved=old
        flag=[bool(saved)]
        dist.broadcast_object_list(flag,0,group=control)
        if flag[0]:
            if rank==0: rows.append(saved)
            continue
        if rank==0:
            print(f"[dist {world} {i+1}/{len(selected)}] {s.op_id} {s.config_id}",flush=True)
        seed=case_seed(s)
        torch.manual_seed(seed+rank)
        fn,tag,evidence=None,"setup_failed",{}
        problem=None
        try:
            fn,tag,evidence=make_reference(s,device,native)
        except (RuntimeError,ValueError,KeyError,TypeError) as exc:
            problem=f"{type(exc).__name__}: {exc}"
        setup=gather(problem,control)
        observations={}
        med={}
        for mode in targets:
            errors=setup
            all_samples=[]
            if not any(setup):
                try:
                    sample=measure(fn,device,flush,control,warmup,iters,mode)
                    err=None
                except (RuntimeError,ValueError,TypeError) as exc:
                    err=f"{type(exc).__name__}: {exc}"
                    sample=[]
                state=gather((err,sample),control)
                errors=[r[0] for r in state]
                all_samples=[r[1] for r in state]
            if any(errors):
                observations[mode]={"status":"execution_error","errors_by_rank":errors}
                med[mode]=None
            else:
                maxima=[max(x) for x in zip(*all_samples)]
                med[mode]=round(statistics.median(maxima),3)
                observations[mode]={"status":"measured","rank_samples_us":all_samples,
                                    "samples_us":maxima,"median_slowest_rank_us":med[mode]}
        if rank==0:
            primary="event" if med.get("event") is not None else "graph"
            preds={m:prediction(platform,s,m) for m in targets}
            pr=preds.get(primary,preds[targets[0]])
            actual=med.get(primary)
            rate=lambda p: round(abs(p-actual)/actual*100,2) if actual else None
            row={"op_id":s.op_id,"op_name":s.name,"config_id":s.config_id,
                 "domain":s.domain.value,"difficulty":s.difficulty.value,**pr,
                 "actual_c550_us":actual,"actual_c550_event_us":med.get("event"),"actual_c550_graph_us":med.get("graph"),
                 "unfused_ref_ape_pct":rate(pr["predicted_unfused_ref_us"]),"ape_pct":rate(pr["predicted_optimal_us"]),
                 "fusion_headroom_x":round(pr["predicted_unfused_ref_us"]/max(1e-6,pr["predicted_optimal_us"]),2),
                 "non_penetration_ok":(actual+1.5>=pr["naive_lower_bound_us"]) if actual else None,
                 "primary_timing_backend":primary if actual else None,"reference_dispatch_tag":tag,
                 "mode_predictions":preds,"timing_observations":observations,
                 "input_seed_by_rank":[seed+r for r in range(world)],"measurement":timing_cfg,
                 "reference_evidence":evidence,"reference_scope":evidence.get("measurement_scope")}
            atomic_json(cp,row)
            rows.append(row)
        native.release()
        del fn
        gc.collect()
        torch.cuda.empty_cache()
    result={"total_cases_evaluated":len(selected),"elapsed_seconds":round(time.monotonic()-started,2)}
    if rank==0:
        result=_summarize_records_payload(rows,"c550-verify",profile.profile_id,0,1,result["elapsed_seconds"],timing)
        result["distributed"]=timing_cfg
        atomic_json(path,result)
        _write_markdown_summary(result,output_md)
    dist.barrier(group=control)
    native.close()
    return result
