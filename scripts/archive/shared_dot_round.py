"""Calibrate cooperative BF16 panels and record saved precision-constrained searches."""
import argparse
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

from perf_modeler.core.roundoff import FMA_DAG
from perf_modeler.core.shared_dot import panel_service
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.kernel_schema import KernelSpec
from perf_modeler.schemas.profile_schema import HardwareProfile

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / 'profiles/c550_operator_profile.json'
EVIDENCE = ROOT / 'build/operator_evidence'
NAME = 'gemm-shared-fma-98974'


def hardware_table():
    raw = json.load(gzip.open(EVIDENCE / (NAME+'-primitive.json.gz')))
    samples = {(tuple(row['tile']),row['grid'],row['panels']):row['median_us'] for row in raw['rows']}
    grids = sorted({grid for _,grid,_ in samples})
    counts = sorted({panels for _,_,panels in samples})
    layouts = []
    for tile in sorted({tile for tile,_,_ in samples}):
        layouts.append(dict(tile=[*tile,32],device_us=[[samples[tile,g,p] for p in counts] for g in grids]))
    return dict(raw=NAME+'-primitive.json.gz', grid_ctas=grids,panel_counts=counts,layouts=layouts,
                description='Two compact BF16 input streams, transposed shared staging, two CTA barriers per panel, serial FP32 FMA and BF16 store.')


def update_hardware():
    src = json.loads(PROFILE.read_text())
    src['supplement']['shared_dot_panels'] = hardware_table()
    PROFILE.write_text(json.dumps(src,ensure_ascii=False,indent=2)+'\n')


def make_plan():
    profile=HardwareProfile.load_json(str(PROFILE))
    cases=[]
    for idx,(m,n,k) in enumerate(((24,768,384),(96,320,640),(37,229,453),(26,631,287))):
        domain={'reference':'fp64_dot_to_bf16','operand_abs_max':[0.25,0.25]}
        tolerance={'atol':0.002,'rtol':0.016}
        if idx%2==0:
            domain['operand_quantum_log2']=[-8,-8]
            tolerance={'atol':0,'rtol':0}
        precision={**tolerance,'dot_roundoff':domain}
        contract=dict(code='def projection(x, w):\n    return F.linear(x, w)',
                inputs={'x':{'shape':[m,k],'dtype':'bf16'},'w':{'shape':[n,k],'dtype':'bf16'}},
                outputs={'shape':[m,n],'dtype':'bf16'},precision=precision)
        report=evaluate_source(**contract,profile=profile,include_kernel_spec=True)
        spec=KernelSpec.from_dict(report['kernel_spec'])
        dag=next(d for d in spec.candidate_dags if d.dag_id==FMA_DAG)
        selected=report['selected']
        panel=selected['stages'][0]['matrix_loop']['shared_fma_panel']
        variants={}
        for strategy in generate_candidate_strategies(spec,wave_size=profile.quota.wave_size):
            if strategy.dag_id!=FMA_DAG:
                continue
            physical=panel_service(profile,dag,strategy)
            rows,cols,_=physical['tile']
            if rows*cols==strategy.block_threads:
                variants[f'{rows}x{cols}']=physical
        cases.append(dict(dims=[m,n,k],precision=precision,selected_tile=panel['tile'][:2],
                          contract=contract,report=report,variants=variants))
    return dict(predicted_at=datetime.now(timezone.utc).isoformat(),cases=cases)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['calibrate','plan'])
    args=parser.parse_args()
    if args.action=='calibrate':
        update_hardware()
    else:
        plan=make_plan()
        (EVIDENCE/(NAME+'-plans.json')).write_text(json.dumps(plan,ensure_ascii=False,separators=(',',':')))
        print([(c['dims'],c['selected_tile'],c['report']['device_body_us']) for c in plan['cases']])
