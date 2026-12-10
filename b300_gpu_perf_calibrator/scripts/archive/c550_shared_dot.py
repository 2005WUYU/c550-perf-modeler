"""Measure a cooperative operand-panel primitive, or materialize prepriced dense projections."""
import ctypes
import gzip
import json
import random
import sys
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from statistics import median

import torch
from c550_dot_certificate import observe
from operator_pmu_control import sample_pmu

TILES = tuple(product((8, 16), repeat=2))


def launcher():
    lib = ctypes.CDLL(str(Path("panel.so").resolve()))
    kernel = lib.run_panel
    kernel.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*8 + [ctypes.c_void_p]
    stream = torch.cuda.current_stream().cuda_stream

    def make(x, w, y, dims, tile, panels, grid, mode):
        args = (x.data_ptr(), w.data_ptr(), y.data_ptr(), *dims, *tile, panels, grid, mode, stream)
        def run():
            status = kernel(*args)
            if status:
                raise RuntimeError(status)
        return run
    return make


def calibrate(make, paired=False):
    cu = torch.cuda.get_device_properties(0).multi_processor_count
    grids = sorted({1, cu//8, cu//2, cu, 2*cu, 4*cu})
    x, w = [torch.randn(256*16*32,device="cuda",dtype=torch.bfloat16) for _ in range(2)]
    y = torch.empty(max(grids)*256,device="cuda",dtype=torch.bfloat16)
    records = []
    settings = list(product(TILES, grids, (1, 4, 16, 64, 128)))
    random.Random(98974).shuffle(settings)
    for tile, grid, count in settings:
        run = make(x,w,y,(0,0,0),tile,count,grid,3 if paired else 0)
        t = observe(run)
        records.append(dict(tile=tile,grid=grid,panels=count,**t))
    return records


def validate(make, plans, compare_carries=False):
    observations=[]
    for i, case in enumerate(plans['cases']):
        m,n,k=case['dims']
        g=torch.Generator().manual_seed(98974+i)
        lattice=case['precision']['dot_roundoff'].get('operand_quantum_log2')
        operands=[]
        for shape in ((m,k),(n,k)):
            if lattice:
                value=torch.randint(-64,65,shape,generator=g).float()/256
            else:
                value=(torch.rand(shape,generator=g)-.5)*.5
            operands.append(value.bfloat16())
        x,w=operands
        reference=(x.double() @ w.double().T).bfloat16().float()
        x,w=x.cuda(),w.cuda()
        y=torch.empty((m,n),device="cuda",dtype=torch.bfloat16)
        tol=case['precision']
        def outside(v):
            return int((~torch.isclose(v.cpu().float(),reference,rtol=tol['rtol'],atol=tol['atol'])).sum())
        records=[]
        schedules = product(TILES, (1,2) if compare_carries else (1,))
        for tile,chains in schedules:
            run=make(x,w,y,(m,n,k),tile,0,0,3 if chains==2 else 0)
            full=observe(run)
            item=dict(tile=tile,chains=chains,full=full,outside=outside(y))
            if list(tile)==case['selected_tile']:
                item['pmu']=sample_pmu(torch,run,torch.cuda.synchronize,2,
                    ('global_load_requests','shared_load_transactions','inst_fp_32','dram_read_bytes'))
                for mode,name in ((1,'same_address_supply'),(4 if chains==2 else 2,'register_chain')):
                    item[name]=observe(make(x,w,y,(m,n,k),tile,0,0,mode))
            records.append(item)
        native=observe(lambda:torch.nn.functional.linear(x,w))
        native['outside']=outside(torch.nn.functional.linear(x,w))
        observations.append(dict(dims=[m,n,k],variants=records,native=native))
    return observations


if __name__=='__main__':
    mode=sys.argv[1]
    torch.set_num_threads(1)
    make=launcher()
    if mode in ('primitive','paired_primitive'):
        rows=calibrate(make,paired=mode=='paired_primitive')
    else:
        rows=validate(make,json.loads(Path(sys.argv[2]).read_bytes()),compare_carries=mode=='paired_holdout')
    data=dict(utc=datetime.now(timezone.utc).isoformat(),device=torch.cuda.get_device_name(0),torch=torch.__version__,rows=rows)
    with gzip.open(mode+'.json.gz','wt') as f:
        json.dump(data,f,separators=(',',':'))
