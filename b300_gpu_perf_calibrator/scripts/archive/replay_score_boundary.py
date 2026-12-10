"""Reprice materialized and register-retained QK outputs with the archived whole-graph strategy."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from source_operator_round import read_json, write_json, ROOT
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import _apply_precision
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ExecutionMode, ResidencePolicy


def compare(manifest, forecast):
    case = read_json(manifest)['cases'][0]
    report = read_json(forecast)['cases'][0]['report']
    profile = HardwareProfile.load_json(str(ROOT/'profiles/c550_operator_profile.json'))
    spec = extract_kernel_spec(read_tensor_function(case['code']), case['inputs'],
                               execution_mode=ExecutionMode.STREAM_AMORTIZED)
    _apply_precision(spec.numerical_contract, case['precision'])
    original = report['selected']['strategy']
    dag = next(d for d in spec.candidate_dags if d.dag_id == original['dag_id'])
    lookup = {json.dumps(asdict(p), sort_keys=True):p for p in
              generate_candidate_strategies(replace(spec,candidate_dags=[dag]),wave_size=profile.quota.wave_size,
                                            available_units=profile.compute.units)}
    chosen = lookup[json.dumps(original, sort_keys=True)]
    primitive = {p['id']:p['op'] for p in spec.tags['primitive_contracts']}
    score = next(s for s in dag.stages if any(primitive[i]=='tanh' for i in s.primitive_ids))
    incoming = next(e for e in dag.edges if e.dst_stage_id==score.stage_id and e.accumulator_epilogue)
    after = next(s for s in dag.stages if any(primitive[i]=='softmax' for i in s.primitive_ids))
    paths = {}
    for policy in (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.MATERIALIZE_GLOBAL):
        edges = tuple((key, policy if key == incoming.edge_id else value) for key,value in chosen.edge_residences)
        point = replace(chosen,edge_residences=edges)
        ok, code, message, occ = check_constraints_and_occupancy(spec,dag,point,profile)
        if not ok:
            raise ValueError((code,message))
        _,_,all_stages = evaluate_strategy_cost(spec,dag,point,occ,profile)
        stages = [asdict(s) for s in all_stages if s.stage_id in (incoming.src_stage_id,score.stage_id,after.stage_id)]
        dispatch = profile.quota.launch_overhead_device_us
        for stage in stages:
            stage['device_body_us'] = round(stage['stage_total_us']-stage['device_kernel_launches']*dispatch,3)
        paths[policy.value] = {'same_stream_us':round(sum(s['stage_total_us'] for s in stages),3),
                              'body_us':round(sum(s['device_body_us'] for s in stages),3), 'stages':stages}
    return {'case_id':case['case_id'], 'strategy_source':str(forecast), 'scope':'fixed whole-graph strategy; only one edge policy varied',
            'edge':incoming.edge_id,'shape':incoming.producer_layout[0], 'dtype':incoming.elem_dtype.value,
            'paths':paths}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','forecast','out'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    write_json(args.out,compare(args.manifest,args.forecast))
