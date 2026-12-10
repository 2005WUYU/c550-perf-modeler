"""Apply the same cache conditioning before each physical-pitch invocation."""
import ctypes
import gzip
from hashlib import sha256
import json
from pathlib import Path
import torch
from probe_trace_utils import profile, representative


def main():
    path=Path('native-panel.so')
    lib=ctypes.CDLL(str(path.resolve()))
    plans=json.load(gzip.open('plan.json.gz'))['cases']
    configs=list(dict.fromkeys(tuple(cfg) for c in plans for cfg in c['programs'].values()))
    wash=torch.ones(64*1024**2//4,dtype=torch.int32,device='cuda')
    stream=torch.cuda.current_stream().cuda_stream
    records=[]
    for c in plans:
        m,n,k=c['dims']
        if k not in (1496,1536,4096):
            continue
        gen=torch.Generator().manual_seed(c['seed'])
        a,w=(torch.randn(*s,generator=gen).bfloat16() for s in ((m,k),(n,k)))
        out=torch.empty((m,n),dtype=torch.bfloat16,device='cuda')
        # All pitch variants use the same two allocation base addresses.
        # Copy inputs only when changing layout, outside the device marker.
        max_pitch=max(c['runtime_pitch'].values())
        ax=torch.empty(m*max_pitch,dtype=torch.bfloat16,device='cuda')
        wx=torch.empty(n*max_pitch,dtype=torch.bfloat16,device='cuda')
        methods={}
        param=next(iter(c['runtime_pitch']))
        func=getattr(lib,'launch_'+str(configs.index(tuple(c['programs'][param]))))
        func.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*3+[ctypes.c_void_p]
        # The timing kernels are data-independent; maintain the exact numerical
        # inputs nonetheless. Persistent contiguous copies feed the layout copy.
        da,dw=a.cuda(),w.cuda()
        funcs,prep={},{}
        for pitch in sorted(set(c['runtime_pitch'].values())):
            name=str(pitch)
            av=torch.as_strided(ax,(m,k),(pitch,1))
            wv=torch.as_strided(wx,(n,k),(pitch,1))
            params=(av.data_ptr(),wv.data_ptr(),out.data_ptr(),m,n,pitch,stream)
            def run(args=params):
                if func(*args): raise RuntimeError('GEMM launch failed')
            funcs[name]=run
            def prepare(x=av,weight=wv):
                x.copy_(da)
                weight.copy_(dw)
                wash.add_(1)
            prep[name]=prepare
        for state in ('washed','pre_read'):
            conditioners={}
            for name,raw in prep.items():
                pitch=int(name)
                av=torch.as_strided(ax,(m,k),(pitch,1))
                wv=torch.as_strided(wx,(n,k),(pitch,1))
                def condition(ready=raw,x=av,weight=wv):
                    ready()
                    if state=='pre_read':
                        torch.sum(x.view(torch.int16),dtype=torch.int32)
                        torch.sum(weight.view(torch.int16),dtype=torch.int32)
                conditioners[name]=condition
            traces=profile(funcs,21,prepare=conditioners)
            result={}
            for name,calls in traces.items():
                median,samples,rep=representative(calls)
                result[name]=dict(median_us=median,samples_us=samples,representative=rep)
            methods[state]=result
        records.append(dict(dims=[m,n,k],timings=methods))
    with gzip.open('pitch-state.json.gz','wt') as dest:
        json.dump(dict(library_sha256=sha256(path.read_bytes()).hexdigest(),cases=records),dest,separators=(',',':'))


if __name__=='__main__':
    main()
