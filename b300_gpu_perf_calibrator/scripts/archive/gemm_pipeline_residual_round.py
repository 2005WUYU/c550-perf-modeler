"""Price fixed K-loop controls, and compare their C550 service to device probes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from c550_grouped_pipeline_98731 import panel_variant
from gemm_overlap_round import fixed_price
from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, timestamp
from vllm_gemm_replay import lower_panels
from vllm_predict_contracts import predict

ROUND = 'gemm-pipeline-residual-98955'
EVIDENCE = ROOT / 'build/operator_evidence'


def file(label):
    return EVIDENCE / f'{ROUND}-{label}.json.gz'


def write(label, data):
    with gzip.open(file(label), 'wt') as output:
        json.dump(data, output, separators=(',', ':'))


def read(label):
    with gzip.open(file(label)) as src:
        return json.load(src)


def forecast(shape):
    m,n,k = shape
    contract = dict(code="def projection(x,weight):\n    return F.linear(x,weight)",
                    inputs=dict(x=dict(shape=[m,k],dtype="bf16"),weight=dict(shape=[n,k],dtype="bf16",role="weight")),
                    outputs=dict(shape=[m,n],dtype="bf16"),precision=dict(min_acc_dtype="fp32",atol=1e-5,rtol=.016))
    return predict(('projection',contract,DEFAULT_PROFILE))[1]


def prepare(holdout=False):
    shapes = [(103,1600,k) for k in (64,256,768,1472,1496,1536,2048,3072,4096)]
    if holdout:
        shapes = [(109,1552,2136),(143,2080,2816)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        reports = list(pool.map(forecast, shapes))
    old = json.load(gzip.open(EVIDENCE/'gemm-overlap-98948-plans.json.gz'))['cases'][0]
    cases=[]
    for i,(shape, report) in enumerate(zip(shapes,reports)):
        m,n,k=shape
        selected,_,_=lower_panels(report,shape)
        if holdout:
            variants = dict(selected=selected)
            fast=selected.copy()
            fast=panel_variant(fast,packed_k=bool(len(fast)>26 and fast[26]))
            fast.append(1)
            variants['fast_interiors']=fast
            for depth in sorted({1, selected[4]//2, selected[4]}):
                if depth:
                    control=selected.copy()
                    control[20]=depth
                    variants[f"wait_group_{depth}"]=control
            packed=selected.copy()
            packed[14]=3
            variants['packed_store']=packed
            strategy = report['selected']['strategy']
        else:
            selected=old['selected_config'].copy()
            selected[9:12]=shape
            strategy=dict(old['report']['selected']['strategy'])
            strategy['tile_sizes']=[[axis,size] for (axis,_),(_,size)
                                    in zip(report['selected']['strategy']['tile_sizes'],strategy['tile_sizes'])]
            variants={'original':selected}
            for label, mode in (('address_and_wait',5),('real_copy',4),('real_shared_feed',3)):
                variants[label]=panel_variant(selected,accumulation=mode)
            if k in (256,1496,1536,4096):
                variants['rolling']=selected.copy()
                variants['rolling'][20]=1
                variants['packed_store']=selected.copy()
                variants['packed_store'][14]=3
                variants['independent_mma']=panel_variant(selected,accumulation=1)
                variants['fast_interiors']=[*selected,1]
                variants['reuse_tile_addresses']=[*selected,0,1]
                variants['reuse_two_panel_addresses']=[*selected,0,2]
        fixed=fixed_price(dict(kernel_spec=report['kernel_spec'],selected=dict(strategy=strategy)))
        cases.append(dict(dims=shape,contract=report['contract'],report=report,programs=variants,fixed=fixed,
                          seed=98947 if k==1496 else 98955+i))
    write('holdout-plans' if holdout else 'scan-plans',
          dict(created=timestamp(),profile_sha256=hashlib.sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(),
               model_sha256=predictor_fingerprint(),cases=cases))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('op',choices=['scan','holdout'])
    options=parser.parse_args()
    prepare(options.op=='holdout')
