"""Distinguish last-kernel counter reset from accumulation across a graph."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from perf_modeler.c550_harness.pmu import Events

torch.cuda.set_device(0)
src=torch.randn(16*1024**2,device='cuda')
dst=torch.empty_like(src)
flush=torch.empty_like(src)
def prepare():
    flush.fill_(1)
    torch.cuda.synchronize()
rows=[]
for mode in (1,0):
    try:
        pmu=Events(0,['dram_read_bytes','dram_write_bytes','inst_fp_32'],mode=mode)
    except RuntimeError as exc:
        rows.append(dict(mode=mode,error=str(exc)))
        continue
    for order in [(len(src),),(512,),(len(src),len(src)),(len(src),512),(512,len(src))]:
        pairs=[(src[:n],dst[:n]) for n in order]
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for a,b in pairs:torch.add(a,1.,out=b)
        def eager():
            for a,b in pairs:
                torch.add(a,1.,out=b)
        eager()
        torch.cuda.synchronize()
        for dispatch, execute in (("eager",eager),("graph",graph.replay)):
            try:
                raw={e:pmu.measure(e,execute,prepare) for e in pmu.labels}
                vals={e:int(x['median_total']) for e,x in raw.items()}
                rows.append(dict(mode=mode,dispatch=dispatch,sequence_elements=order,metrics={
                name:pmu.evaluate(name,vals,1) for name in pmu.metrics
            },raw={pmu.labels[e]:v for e,v in raw.items()}))
            except RuntimeError as exc:
                rows.append(dict(mode=mode,dispatch=dispatch,sequence_elements=order,error=str(exc)))
Path(sys.argv[1]).write_text(json.dumps(rows))
