"""Independent BSM panel service by source address reuse, CTA waves and panel width."""
import argparse
import ctypes
import gzip
import json
from pathlib import Path
import random
import subprocess
import torch
from probe_trace_utils import profile, representative
from operator_pmu_control import sample_pmu

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--group',type=int,choices=(1,2),default=2)
    group=parser.parse_args().group
    torch.set_num_threads(1)
    root=Path.cwd()
    compiler=['mxcc','-gcc-version='+subprocess.check_output(['g++','-dumpversion'],text=True).split('.')[0].strip(),
              f'-DGROUP_WIDTH={group}','-x','maca','-O3','-shared','-fPIC','-std=c++17']
    subprocess.run(compiler+['c550_panel_locality.cu','-o','locality.so','-lmcruntime'],check=True)
    lib=ctypes.CDLL(str(root/'locality.so'))
    rt=ctypes.CDLL('/opt/maca/lib/libmcruntime.so')
    fn=lib.measure
    fn.argtypes=[ctypes.c_int]*2 + [ctypes.c_void_p]*3 + [ctypes.c_int]*6 + [ctypes.c_void_p]
    stream=torch.cuda.current_stream().cuda_stream
    grid=torch.cuda.get_device_properties(0).multi_processor_count
    records=[]
    for width in (32,64,128):
        a=torch.ones((grid,32,128*(width//8)+8,4),dtype=torch.int32,device='cuda')
        b=torch.ones((grid,16,128*(width//8)+8,4),dtype=torch.int32,device='cuda')
        y=torch.empty(grid,dtype=torch.int32,device='cuda')
        for nt in (256,512):
            # A grid-wide unique A or B always has grid different operand blocks.
            # (8,13) are independent axes of the packed 104-CTA launch.
            topologies=[(1,1),(1,grid),(grid,1),(8,grid//8)]
            setups=[(topology,period,pad) for topology in topologies for period in (2,16,128)
                    for pad in ((0,1,2,4) if topology in ((1,grid),(8,grid//8)) else (0,))]
            random.Random(nt+width).shuffle(setups)
            for (rg,cg),period,pad in setups:
                ops={}
                for trips in (8,40,96):
                    def run(depth=trips):
                        rt.mcGetLastError()
                        if fn(width,nt,a.data_ptr(),b.data_ptr(),y.data_ptr(),grid,depth,period,rg,cg,pad,stream):
                            raise RuntimeError('panel-locality launch failed')
                    ops[str(trips)]=run
                traces=profile(ops,9)
                seen={}
                for tag,items in traces.items():
                    t,samples,events=representative(items)
                    seen[tag]=dict(median_us=t,samples_us=samples,representative=events)
                ctr=sample_pmu(torch,ops['96'],torch.cuda.synchronize,2,
                    ('global_load_requests','l2_read_transactions','dram_read_transactions'))
                records.append(dict(width=width,threads=nt,grid=grid,groups=[rg,cg],period=period,row_pitch_extra_vectors=pad,
                    checked=bool((y==2).all()),timings=seen,counters=ctr))
            print(width,nt, len(records),flush=True)
    with gzip.open('locality.json.gz','wt') as f:
        json.dump(dict(device=str(torch.cuda.get_device_properties(0)),group_width=group,records=records),f,separators=(',',':'))

if __name__=='__main__':
    main()
