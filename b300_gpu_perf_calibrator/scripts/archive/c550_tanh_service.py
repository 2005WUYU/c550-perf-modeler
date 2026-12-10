"""Independent hot FP32 libdevice.tanh service probe with an observable matched recurrence."""
import argparse
import gzip
import json
from pathlib import Path
import tarfile

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from c550_source_candidates import trace_pair
from c550_score_stages import archive_compiler
from operator_pmu_control import sample_pmu


@triton.jit
def transcendental_series(x, y, n: tl.constexpr, bias: tl.constexpr, rounds: tl.constexpr,
                          block: tl.constexpr, apply_tanh: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    state = tl.load(x + i, i < n, 0).to(tl.float32)
    for step in range(rounds):
        # Both variants take the identical FP32 address and update path.
        # The alternating affine update avoids an inactive zero-value recurrence.
        state = bias - 0.5 * state
        if apply_tanh:
            state = libdevice.tanh(state)
    tl.store(y + i, state, i < n)


@torch.inference_mode()
def capture(output, compiler):
    n = 104 * 32 * 1024
    torch.manual_seed(598622)
    x = torch.rand(n, dtype=torch.float32, device='cuda')
    y = torch.empty_like(x)
    modes, records, code = {}, {}, {}
    with tarfile.open(compiler,'w:gz') as archive:
        for bias in (0.025, 0.85):
            for block in (256, 1024):
                for length in (4, 16):
                    for tanh in (False, True):
                        values = (bias,block,length,tanh)
                        key = f'b{bias}_tile{block}_n{length}_t{int(tanh)}'
                        def run(values=values):
                            bias, block, length, tanh = values
                            return transcendental_series[(triton.cdiv(n,block),)](x,y,n,bias,length,block,tanh,
                                        num_warps=4, enable_fp_fusion=False)
                        modes[key] = run
                        code[key] = archive_compiler(run(), archive, key)
                        records[key] = {'bias':bias,'block':block,'rounds':length,'tanh':tanh,
                                        'finite_output':bool(y.isfinite().all().item())}
    marks, events = trace_pair(modes, 7)
    # The SDK counts independent wave instructions, not semantic scalar calls.
    metrics = ('inst_executed','global_load_requests','global_store_requests')
    counts = {k: sample_pmu(torch, run, lambda: torch.cuda.synchronize(), 3, metrics)
              for k,run in modes.items()}
    data = {'uuid':str(torch.cuda.get_device_properties(0).uuid), 'n':n,
            'dtype':'fp32', 'cases':records, 'markers':marks,'trace_events':events,
            'compiler':code, 'counts':counts, 'timing_scope':'hot alternating single kernels; depth differences remove fixed IO'}
    with gzip.open(output,'wt') as stream:
        json.dump(data,stream,separators=(',',':'))
    print('completed', len(records), flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('compiler',type=Path)
    args=parser.parse_args()
    capture(args.output,args.compiler)
