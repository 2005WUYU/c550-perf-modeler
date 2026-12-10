"""Interleave warm whole-graph replays; use separate Kineto captures for phase attribution."""
import argparse
from functools import partial
import gzip
import json
from pathlib import Path
from statistics import median

import torch
from c550_mla_capture import compare, head_dimensions, make_inputs
from c550_source_candidates import trace_pair
from operator_mla_kernels import residual_mla_softcap
from perf_modeler.c550_harness.operator_trace import extract_invocations


def source_phases(events, mode):
    # The two batched GEMMs bracket score normalization: the first contracts QK
    # and the second contracts PV. Validate the boundary against the softmax symbol.
    softmax = next(i for i,e in enumerate(events) if 'softmax_warp_forward' in e['name'])
    qk = next(i for i in range(softmax-1,-1,-1) if 'gemm' in events[i]['name'].lower())
    transforms = events[qk+1:softmax]
    if mode!='eager':
        assert len(transforms)==1
    return {'qk':events[qk], 'transforms':transforms, 'softmax':events[softmax]}


@torch.inference_mode()
def measure(path):
    manifest=json.loads(path.read_text())
    case=manifest['cases'][0]
    namespace={}
    exec(compile(case['code'],'mla-contract','exec'),namespace)
    eager=namespace[case['op']]
    heads,*_=head_dimensions(case['code'])
    options={'eager':eager,
             'row':partial(residual_mla_softcap,heads=heads,optimized_score=False),
             'optimized':partial(residual_mla_softcap,heads=heads,optimized_score=True)}
    validation={}
    for causal in (False,True):
        inputs=make_inputs(case,manifest['seed']+int(causal),causal)
        ref=eager(**inputs)
        validation['causal' if causal else 'dense']={n:compare(fn(**inputs),ref) for n,fn in options.items()}
    work={name:(lambda fn=fn:fn(**inputs)) for name,fn in options.items()}
    marks,trace=trace_pair(work,5)
    all_events=extract_invocations(trace,[m for group in marks.values() for m in group])
    phases={n:[source_phases(all_events[m],n) for m in group] for n,group in marks.items()}

    graphs, outputs={},{}
    stream=torch.cuda.Stream()
    for n,fn in work.items():
        with torch.cuda.stream(stream):
            stream.wait_stream(torch.cuda.default_stream())
            for _ in range(3):
                fn()
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):
            outputs[n]=fn()
        graphs[n]=g
        for _ in range(3):
            g.replay()
    torch.cuda.synchronize()
    samples={n:[] for n in graphs}
    names=list(graphs)
    for i in range(9):
        for n in names[i%3:]+names[:i%3]:
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(16):
                graphs[n].replay()
            end.record()
            end.synchronize()
            samples[n].append(1000*start.elapsed_time(end)/16)
    print(path.name,{n:round(median(seq),3) for n,seq in samples.items()},validation,flush=True)
    return {'case_id':case['case_id'],'inputs':case['inputs'],'checks':validation,
            'graphs_us':samples,'phases':phases,
            'events':{name:[all_events[m] for m in group] for name,group in marks.items()},'graph_scope':'9 rotating windows of 16 PyTorch graph replays; causal mask',
            'phases_scope':'separate 5 alternating Kineto whole calls, individual executed kernels'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('manifests',nargs='+',type=Path)
    a=p.parse_args()
    data={'uuid':str(torch.cuda.get_device_properties(0).uuid),'cases':[measure(path) for path in a.manifests]}
    with gzip.open(a.output,'wt') as f:
        json.dump(data,f,separators=(',',':'))
