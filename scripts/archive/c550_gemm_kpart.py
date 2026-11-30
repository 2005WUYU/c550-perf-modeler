"""Compare how many BF16 products each MMA reduces before FP32 accumulation."""
import ctypes
import gzip
from hashlib import sha256
import json
from pathlib import Path

import torch
import c550_native_panel as native
from c550_grouped_pipeline_98731 import panel_variant, render_grouped
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative

MODES = ('selected', 'fp32_partial_sum', 'compensated_k16', 'compensated_k4', 'compensated_k1')


def compare(actual, target, tolerance):
    delta = (actual.float() - target.float()).abs()
    threshold = tolerance['atol'] + tolerance['rtol'] * target.float().abs()
    locations = (~(delta <= threshold)).nonzero()
    return dict(elements=actual.numel(), outside=len(locations), max_abs=delta.max().item(),
                first_coordinates=locations[:4].tolist(), finite=bool(torch.isfinite(actual).all()))


def measure(case, programs, probe):
    m,n,k = case['dims']
    rng = torch.Generator().manual_seed(case['seed'])
    a,b = (torch.randn(shape, generator=rng).bfloat16() for shape in ((m,k),(n,k)))
    x,w = a.cuda(),b.cuda()
    y = torch.empty((m,n), dtype=torch.bfloat16, device='cuda')
    stream=torch.cuda.current_stream().cuda_stream
    fns = {name:native.launcher(lib,index,x,w,y,stream) for name,(lib,index) in programs.items()}
    fns['native'] = lambda: torch.mm(x, w.T, out=y)
    fns['fp32_fma'] = native.launcher(probe, 'fma', x,w,y,stream)
    fns['fp32_compensated'] = native.launcher(probe, 'compensated', x,w,y,stream)
    checks = {}
    prec = case['contract']['precision']
    for distribution in ('gaussian', 'independent_gaussian', 'paired_cancellation', 'integer'):
        if distribution == 'gaussian':
            left,right = a,b
        elif distribution == 'paired_cancellation':
            middle = k//2
            left = torch.cat((a[:,:middle], a[:,:middle]), dim=1)
            right = torch.cat((b[:,:middle], -b[:,:middle]), dim=1)
        elif distribution == 'integer':
            left,right = (torch.randint(-1,2,s,generator=rng).bfloat16() for s in ((m,k),(n,k)))
        else:
            left,right = (torch.randn(s,generator=rng).bfloat16() for s in ((m,k),(n,k)))
        target = (torch.zeros((m,n),dtype=torch.bfloat16) if distribution == 'paired_cancellation'
                  else (left.double() @ right.double().T).bfloat16())
        x.copy_(left)
        w.copy_(right)
        checks[distribution] = {}
        for name,fn in fns.items():
            y.fill_(float('nan'))
            fn()
            checks[distribution][name] = compare(y.cpu(), target, prec)
        if distribution == 'gaussian':
            captures = profile(fns,13)
            pmu = {}
            for name in MODES:
                pmu[name] = sample_pmu(torch,fns[name],torch.cuda.synchronize,2,
                                       ('global_load_requests','shared_load_transactions','global_store_requests'))
    timers = {}
    for name, events in captures.items():
        med,samples,example = representative(events)
        timers[name] = dict(median_us=med,samples_us=samples,events=example,invocations=events)
    print(case['dims'], {k:{n:c['outside'] for n,c in v.items()} for k,v in checks.items()},flush=True)
    return dict(dims=case['dims'],seed=case['seed'],checks=checks,timings=timers,pmu=pmu)


def main():
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    root=Path.cwd()
    planfile=root/'precision-plans.json.gz'
    with gzip.open(planfile,'rt') as f:
        plan=json.load(f)
    configs_by_case = [[panel_variant(c['config'],accumulation=mode) for mode in range(len(MODES))]
                       for c in plan['cases']]
    configs = list(dict.fromkeys(tuple(cfg) for group in configs_by_case for cfg in group))
    generated=root/'kpart.cu'
    generated.write_text(render_grouped(native.SOURCE.read_text()))
    native.SOURCE=generated
    lib,compiler = native.compile_library(configs)
    probe=ctypes.CDLL(str((root/'accum.so').resolve()))
    probe.launch_fma=probe.simt_normal
    probe.launch_compensated=probe.simt_compensated
    data=dict(plan_sha256=sha256(planfile.read_bytes()).hexdigest(),compiler=compiler,torch=torch.__version__,
              configs=configs, device=str(torch.cuda.get_device_properties(0)),cases=[])
    for c,group in zip(plan['cases'],configs_by_case,strict=True):
        programs={name:(lib,configs.index(tuple(cfg))) for name,cfg in zip(MODES,group,strict=True)}
        data['cases'].append(measure(c,programs,probe))
    with gzip.open('kpart.json.gz','wt') as f:
        json.dump(data,f,separators=(',',':'),allow_nan=False)


if __name__ == '__main__':
    main()
