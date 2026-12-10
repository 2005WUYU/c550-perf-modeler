"""Check all BF16 encodings and compare alternative lowerings of the strict score expression."""
import argparse
import gzip
import json
from pathlib import Path
import tarfile

import torch
import triton

from c550_score_stages import archive_compiler
from c550_source_candidates import trace_pair
from operator_pmu_control import sample_pmu


from operator_mla_kernels import score_math


def checks(result, expected):
    a,b=result.view(torch.int16),expected.view(torch.int16)
    nan=torch.isnan(result)&torch.isnan(expected)
    return {'different_non_nan_bits':int(((a!=b)&~nan).sum().item()),
            'different_nan_payload_bits':int(((a!=b)&nan).sum().item()),
            'nan_mask_mismatches':int((result.isnan()!=expected.isnan()).sum().item())}


@torch.inference_mode()
def capture(raw,compiler):
    torch.manual_seed(98622)
    wave=1024
    domain=torch.arange(65536,device='cuda',dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    saved=torch.empty_like(domain)
    def launch(x,mask,out,recip,coherent,mode):
        return score_math[(triton.cdiv(x.numel(),wave),)](x,mask,out,x.numel(),mask.numel(),192**-0.5,
                       recip,coherent,mode,wave,num_warps=4,enable_fp_fusion=False)
    exhaustive={}
    for mode,key in ((1,'divide'),(2,'tanh')):
        reference=torch.empty_like(domain)
        launch(domain,domain,reference,False,False,mode)
        launch(domain,domain,saved,True,True,mode)
        exhaustive[key]=checks(saved,reference)
    # Same shape, dtype and value distribution as QK score controls.
    shape=(2,16,1024,1024)
    x=(torch.randn(shape,device='cuda')*192**0.5).bfloat16()
    mask=torch.randn((1,1,*shape[-2:]),device='cuda').bfloat16()
    out=torch.empty_like(x)
    eager=50.0*torch.tanh((x*(192**-0.5))/50.0)+mask
    cases,code,validation={},{},{}
    with tarfile.open(compiler,'w:gz') as tar:
        for recip,polynomial in ((False,False),(True,False),(False,True),(True,True)):
            name=f'recip{int(recip)}_poly{int(polynomial)}'
            def run(recip=recip,polynomial=polynomial):
                return launch(x,mask,out,recip,polynomial,0)
            cases[name]=run
            code[name]=archive_compiler(run(),tar,name)
            validation[name]=checks(out,eager)
    marks,events=trace_pair(cases,7)
    flush=torch.empty(32*1024**2,device='cuda',dtype=torch.uint8)
    def cold():
        flush.fill_(1)
        torch.cuda.synchronize()
    metrics=('global_load_requests','global_store_requests','inst_executed')
    pmu={k:sample_pmu(torch,fn,cold,3,metrics) for k,fn in cases.items()}
    result={'uuid':str(torch.cuda.get_device_properties(0).uuid),'shape':list(shape),'exhaustive':exhaustive,
            'checks':validation,'markers':marks,'trace_events':events,'counts':pmu,'compiler':code}
    with gzip.open(raw,'wt') as dest:
        json.dump(result,dest,separators=(',',':'))
    print(exhaustive,validation,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('compiler',type=Path)
    args=p.parse_args()
    capture(args.output,args.compiler)
