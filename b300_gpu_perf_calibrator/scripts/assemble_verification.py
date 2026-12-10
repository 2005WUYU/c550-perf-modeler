"""Join the intended GPU layout, same-stack recovery run and exact-world communication."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from perf_modeler.c550_harness.coverage import merge_coverage
from perf_modeler.c550_harness.distributed_benchmark_runner import _summarize_records_payload, _write_markdown_summary

def rows_by_key(report):
    return {(r['op_id'],r['config_id']):r for r in report['records']}

def paired(r):
    return all(r.get(k) is not None for k in ('actual_c550_event_us','actual_c550_graph_us'))

def assemble(args):
    rows=[]
    inputs=[]
    assignment=Counter()
    for i in range(24):
        filename=f'c550_shard_{i}.json'
        intended=args.layout/filename
        alt=args.recovery/filename
        primary=rows_by_key(json.loads(intended.read_bytes()))
        alternate=json.loads(alt.read_bytes())
        inputs.extend([intended,alt])
        for key, backup in rows_by_key(alternate).items():
            assigned=primary.get(key,{})
            row=assigned.copy() if paired(assigned) or not paired(backup) else backup.copy()
            source='assigned_device' if paired(assigned) else 'same_stack_recovery_device'
            if not paired(backup) and not paired(assigned):
                source='partial_assigned_device'
            if source=='same_stack_recovery_device':
                row['assigned_attempt']={k:assigned.get(k) for k in (
                    'device','reference_dispatch_tag','actual_c550_event_us','actual_c550_graph_us','timing_observations'
                )}
            assignment[source]+=1
            row['observation_source']=source
            row['assigned_layout']={'node':110+i//8,'gpu':i%8,'shard_id':i}
            rows.append(row)
    d=json.loads(args.distributed.read_bytes())
    inputs.append(args.distributed)
    for r in d['records']:
        r['observation_source']='exact_world_run' if r['actual_c550_event_us'] is not None else 'requested_world_unavailable'
        rows.append(r)
    keys=[(r['op_id'],r['config_id']) for r in rows]
    repeats=[k for k,c in Counter(keys).items() if c>1]
    if repeats:
        raise ValueError(f'Duplicate catalog keys: {repeats}')
    result=_summarize_records_payload(rows,'C550 hardware verification',d['profile_id'],0,25,0,
                                     'single-device Graph / communication Event')
    result['elapsed_seconds']=None
    result['coverage']=merge_coverage(rows,inputs,repeats)
    result['single_device_observation_sources']=dict(assignment)
    result['timing_method']='Per-case median. Single-device Event and Graph are paired on one physical GPU. Communication uses the median of per-repetition maxima across participating ranks.'
    result['source_reports']=[str(p) for p in inputs]
    result['distributed_measurement_counts']=dict(Counter(
        str(r.get('measurement',{}).get('world_size','unavailable')) for r in d['records'] if r['actual_c550_event_us'] is not None))
    args.json_out.write_text(json.dumps(result,indent=2,ensure_ascii=False))
    _write_markdown_summary(result,str(args.md_out))
    print(f"{len(rows)} rows, {result['measured_count']} measured",dict(assignment))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    collected=Path('build/collected24/singles')
    layout=collected if collected.is_dir() else Path('build/layout24/shards')
    recovery_dir=Path('build/recovery110')
    recovery=recovery_dir if recovery_dir.is_dir() else Path('build/shards')
    p.add_argument('--layout',type=Path,default=layout)
    p.add_argument('--recovery',type=Path,default=recovery)
    p.add_argument('--distributed',type=Path,default=Path('build/shards/c550_shard_dist.json'))
    p.add_argument('--json-out',type=Path,default=Path('build/c550_24gpu_merged_verification.json'))
    p.add_argument('--md-out',type=Path,default=Path('build/c550_24gpu_merged_summary.md'))
    assemble(p.parse_args())
