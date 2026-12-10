"""Trace every coordinate outside the original BF16 tolerance in either implementation."""
import ctypes
import gzip
import json
from pathlib import Path
import torch
import c550_native_panel as native
from c550_gemm_accumulation_replay import diagnose


def main():
    torch.set_num_threads(1)
    selected = ctypes.CDLL(str(Path('../holdout/native-panel.so').resolve()))
    probe = ctypes.CDLL(str(Path('simt.so').resolve()))
    plans=json.load(gzip.open('selected-controls.json.gz'))['cases']
    kconfigs=list(dict.fromkeys(tuple(v) for c in plans for v in c['programs'].values()))
    stream=torch.cuda.current_stream().cuda_stream
    rows=[]
    for c in plans:
        m,n,k=c['dims']
        rng=torch.Generator().manual_seed(c['seed'])
        a,b=(torch.randn(*s,generator=rng).bfloat16() for s in ((m,k),(n,k)))
        x,w=a.cuda(),b.cuda()
        ref=(a.double() @ b.double().T).bfloat16()
        y=torch.empty((m,n),dtype=torch.bfloat16,device='cuda')
        native.launcher(selected,kconfigs.index(tuple(c['programs']['selected'])),x,w,y,stream)()
        outs={'selected':y.cpu(),'native':torch.mm(x,w.T).cpu()}
        tol=c['contract']['precision']
        threshold=tol['atol']+tol['rtol']*ref.float().abs()
        points={tag:[tuple(p) for p in torch.nonzero((out.float()-ref.float()).abs()>threshold).tolist()]
                for tag,out in outs.items()}
        union=sorted(set(points['selected'])|set(points['native']))
        trace=diagnose(probe,a,b,outs,ref,tol,stream,union) if union else []
        rows.append(dict(dims=c['dims'],seed=c['seed'],coordinates=points,trace=trace))
    with gzip.open('violations.json.gz','wt') as dest:
        json.dump(rows,dest,separators=(',',':'))

if __name__=='__main__':
    main()
