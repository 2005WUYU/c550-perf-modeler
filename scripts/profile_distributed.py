"""Run full-world collectives and PMU-profile rank 0 of each requested reference."""
import argparse
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone, timedelta

local_rank=int(os.environ['LOCAL_RANK'])
physical=(os.getenv('MACA_VISIBLE_DEVICES') or ','.join(map(str,range(8)))).split(',')[local_rank]
os.environ.update(MACA_VISIBLE_DEVICES=physical, CUDA_VISIBLE_DEVICES=physical, C550_LOCAL_RANK=os.getenv("C550_LOCAL_RANK", str(local_rank)), LOCAL_RANK='0')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from profile_reference import collect_profile
from perf_modeler.catalog.registry import generate_operator_configs
from perf_modeler.c550_harness.comm_reference import make_reference
from perf_modeler.c550_harness.native_mccl import NativeMCCL
from perf_modeler.c550_harness.single_observations import case_seed

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    args=p.parse_args()
    torch.cuda.set_device(0)
    dist.init_process_group('gloo',timeout=timedelta(minutes=10))
    rank,world=dist.get_rank(),dist.get_world_size()
    jobs=json.loads(args.manifest.read_text()) if rank == 0 else None
    objs=[jobs]
    dist.broadcast_object_list(objs,src=0)
    jobs=[j for j in objs[0] if j['world']==world]
    if world >=16:
        from perf_modeler.c550_harness.roce_transfer import RoCE
        native=RoCE(dist.group.WORLD)
    else:
        native=NativeMCCL(dist.group.WORLD)
    buf=torch.empty(16*1024**2,device='cuda',dtype=torch.int)
    ctrl=torch.zeros(1,dtype=torch.int32)
    for job in jobs:
        op,cfg=job['op_id'],job['config_id']
        spec=next(s for s in generate_operator_configs(op) if s.config_id==cfg)
        torch.manual_seed(case_seed(spec)+rank)
        fn,tag,evidence=make_reference(spec,torch.device('cuda:0'),native)
        def flush():
            buf.fill_(1)
            torch.cuda.synchronize()
        def once():
            out=fn()
            torch.cuda.synchronize()
            return out
        times=[]
        start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        for i in range(8):
            flush();dist.barrier()
            start.record();out=fn();end.record();end.synchronize()
            if i>=3:times.append(start.elapsed_time(end)*1000)
        if rank==0:
            report=dict(op_id=op,config_id=cfg,timing_backend='event',dispatch=tag,
                        world_size=world,profiled_rank=rank,transport=evidence,
                        torch_version=torch.__version__,device=str(torch.cuda.get_device_properties(0)),
                        physical_device=int(physical),source='MACA libmcpti.so',
                        captured_at=datetime.now(timezone.utc).isoformat(),
                        isolated_samples_us=times,pmu_dispatch='eager reference, all ranks participating',
                        method='Rank 0 PMU with three deltas per raw event; Gloo coordinates repetition outside transport.',
                        metric_errors=[],metrics={},raw_events={},clocks=[])
            def tell(code):
                ctrl.fill_(code)
                dist.broadcast(ctrl,src=0)
            def run():
                tell(1)
                return once()
            def prepare():
                tell(2)
                flush()
            try:
                collect_profile(report,run,run,prepare,times,int(physical))
                dest=Path('build/profiler/cases')/f'{op}__{cfg}.json'
                dest.parent.mkdir(exist_ok=True,parents=True)
                dest.write_text(json.dumps(report,allow_nan=False))
                print(world,op,cfg,len(report['raw_events']),len(report.get('kernels',[])),flush=True)
            finally:
                tell(0)
        else:
            while True:
                dist.broadcast(ctrl,src=0)
                code=ctrl.item()
                if code==0:break
                if code==1:once()
                elif code==2:flush()
        dist.barrier()
        native.release()
        del fn,out
        torch.cuda.empty_cache()
    native.close()
    dist.destroy_process_group()
if __name__=='__main__':main()
