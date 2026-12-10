"""Prepare the numerical controls and a prospective GEMM contract for C550."""
import argparse
import gzip
import json
import struct
from hashlib import sha256
from pathlib import Path

from source_operator_round import ROOT, DEFAULT_PROFILE, timestamp, predictor_fingerprint
from vllm_predict_contracts import predict
from vllm_gemm_replay import lower_panels

ROUND = 'gemm-roundoff-98958'
EVIDENCE = ROOT / 'build/operator_evidence'
ROUNDS = ROOT / 'build/operator_rounds'


def read_gz(path):
    with gzip.open(path, 'rt') as src:
        return json.load(src)


def stage_point_replay(directory):
    """Restore the original measured modules and seeds for the elementwise dot probe."""
    directory.mkdir(parents=True, exist_ok=True)
    probe = EVIDENCE / 'gemm-accumulation-98947-device.so.gz'
    (directory / 'accum.so').write_bytes(gzip.decompress(probe.read_bytes()))
    cases = []
    inputs = [('gemm-overlap-98948', 'primary-elf', 'overlap.so', (1, 2)),
              ('gemm-feed-holdout-98953', 'measured-elf', 'feed.so', (0,))]
    for source, artifact, module, indices in inputs:
        library = EVIDENCE / f'{source}-{artifact}.gz'
        (directory / module).write_bytes(gzip.decompress(library.read_bytes()))
        original = read_gz(EVIDENCE / f'{source}-plans.json.gz')['cases']
        for index in indices:
            plan = original[index]
            dims = plan['dims']
            case_id = 'gemm-' + 'x'.join(map(str, dims))
            cases.append(dict(dims=dims, seed=plan['seed'], precision=plan['contract']['precision'],
                              prior=dict(round=source, case_id=case_id), binary=module, symbol_index=index))
    (directory / 'manifest.json').write_text(json.dumps(dict(probe='accum.so', cases=cases), indent=2))


def prepare():
    controls = []
    for source, indices in [('gemm-overlap-98948', (1, 2)), ('gemm-feed-holdout-98953', (0,))]:
        archive = read_gz(EVIDENCE / f'{source}-plans.json.gz')
        for i in indices:
            c = archive['cases'][i]
            config = c.get('selected_config') or c['programs']['selected']
            controls.append(dict(dims=c['dims'], seed=c['seed'], config=config,
                                 prior=source, report=c['report'], contract=c['contract']))
    m, n, k = 93, 1472, 1696
    contract = dict(code='def projection(x,weight):\n    return F.linear(x,weight)',
                    inputs=dict(x=dict(shape=[m,k],dtype='bf16'),
                                weight=dict(shape=[n,k],dtype='bf16',role='weight')),
                    outputs=dict(shape=[m,n],dtype='bf16'),
                    precision=dict(min_acc_dtype='fp32',atol=1e-5,rtol=.016))
    _, report = predict(('projection', contract, DEFAULT_PROFILE))
    cfg, _, _ = lower_panels(report, (m,n,k))
    controls.append(dict(dims=[m,n,k], seed=98958, config=cfg, prior=None,
                         report=report, contract=contract))
    data=dict(cases=controls, created_utc=timestamp(), model_sha256=predictor_fingerprint(),
              profile_sha256=sha256(DEFAULT_PROFILE.read_bytes()).hexdigest())
    with gzip.open(EVIDENCE / f'{ROUND}-plans.json.gz', 'wt') as out:
        json.dump(data, out, separators=(',', ':'))
    print(controls[-1]['dims'], report['device_body_us'], cfg)


INPUTS = {'gaussian':'原始高斯输入', 'independent_gaussian':'第二份独立高斯输入',
          'paired_cancellation':'成对抵消输入（精确输出为零）', 'integer':'小整数输入'}
IMPL = {'selected':'所选 MMA 累加', 'native':'原生', 'fp32_partial_sum':'K16 → FP32 加法',
        'compensated_k16':'K16 → 补偿累加', 'compensated_k4':'K4 → 补偿累加',
        'compensated_k1':'单乘积 → 补偿累加', 'fp32_fma':'逐项 FP32 FMA', 'fp32_compensated':'逐项 FP32 补偿累加'}


def round_bf16(v):
    bits, = struct.unpack('<I', struct.pack('<f',v))
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack('<f',struct.pack('<I',rounded))[0]


def point_budget(point):
    """Separate the K16 partial, recurrence, output conversion and reference conversion."""
    trace=point['packed']
    exact, target = point['exact_dot'], point['rounded_target']
    carry=trace['final_native_carry']
    result=round_bf16(carry)
    partial=trace['sum_of_standalone_K16_errors']
    return dict(row=point['row'],column=point['column'],condition_number=point['condition_number'],
                exact_dot=exact,reference_bf16=target,tolerance=point['threshold'],
                k16_partial_error=partial,recurrence_error=carry-exact-partial,
                output_rounding=result-carry,reference_rounding_adjustment=exact-target,
                output_minus_reference=result-target, matches_selected=result==point['values']['selected'],
                matches_native=result==point['values']['native'], values=point['values'])


def reprice():
    """Keep the measured schedule fixed while updating only its hardware service estimate."""
    from gemm_overlap_round import fixed_price
    plans = read_gz(EVIDENCE / f'{ROUND}-plans.json.gz')
    records = {}
    for case in plans['cases']:
        dims = 'x'.join(map(str, case['dims']))
        records[dims] = fixed_price(case['report'])
    record = dict(created_utc=timestamp(), model_sha256=predictor_fingerprint(),
                  profile_sha256=sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(), cases=records)
    with gzip.open(EVIDENCE / f'{ROUND}-repricing.json.gz', 'wt') as dest:
        json.dump(record, dest, separators=(',', ':'))


def summarize():
    from gemm_overlap_round import instance, comparison
    plans=read_gz(EVIDENCE / f'{ROUND}-plans.json.gz')
    full=read_gz(EVIDENCE / f'{ROUND}-kpart.json.gz')
    raw=read_gz(EVIDENCE / f'{ROUND}-dots.json.gz')
    dots={tuple(c['dims']):c['conditions'] for c in raw['cases']}
    price_path = EVIDENCE / f'{ROUND}-repricing.json.gz'
    revised = read_gz(price_path)['cases'] if price_path.exists() else {}
    result=[]
    for plan, actual in zip(plans['cases'],full['cases'],strict=True):
        original=actual['checks']['gaussian']
        runs={k:{**timing,'representative':timing['events']} for k,timing in actual['timings'].items()}
        candidates=[dict(name=k,median_us=t['median_us'],correct=original[k]['outside']==0)
                    for k,t in runs.items()]
        condition=dots.get(tuple(plan['dims']))
        diagnostics={}
        stages=[comparison('所选完整核',plan['report']['device_body_us'],runs['selected']['median_us'],'µs',
                           '模型取原契约的所选策略，C550 数值与设备计时取同一份高斯输入。')]
        geometry = 'x'.join(map(str, plan['dims']))
        if geometry in revised:
            stages.append(comparison('保持分块与排程的事后重算', revised[geometry]['body_us'],
                                     runs['selected']['median_us'], 'µs',
                                     '原始所选策略在新版成本模型中重新计价。事前预测和候选排名均保留原始记录。'))
        if condition:
            points=[point_budget(p) for p in condition['original']['dot_probes']]
            diagnostics['原始高斯全部超差坐标的有符号误差分解']=points
            diagnostics['改变 K 顺序和符号后的逐元素结果']={k:v['checks'] for k,v in condition.items()}
            for point in points:
                pos=f"[{point['row']},{point['column']}]"
                stages.append(dict(metric=pos+' · 数值重放',model=round(point['output_minus_reference']*1e6,4),
                    model_label='K16 点探针推导', measured=round((point['values']['selected']-point['reference_bf16'])*1e6,4),
                    measured_label='所选完整核',unit='输出误差 × 10⁶',
                    scope=f"条件数 {point['condition_number']:.0f}。独立 K16 小和误差 {point['k16_partial_error']*1e6:+.3f}，"
                          f"跨 K16 进位 {point['recurrence_error']*1e6:+.3f}，末次写回 {point['output_rounding']*1e6:+.3f}，"
                          f"扣除参考舍入 {point['reference_rounding_adjustment']*1e6:+.3f}。上述四项均放大一百万倍，阈值 {point['tolerance']*1e6:.3f}。"))
        all_inputs=actual['checks']
        precision_rows=[dict(input=INPUTS[label],implementation=IMPL[name],outside=r['outside'],
                             elements=r['elements'],max_abs=r['max_abs'])
                        for label,values in all_inputs.items() for name,r in values.items()]
        by_input={INPUTS[label]:min(((runs[k]['median_us'], IMPL[k]) for k,r in checks.items()
                                      if not r['outside']),default=None) for label,checks in all_inputs.items()}
        notes=f"原始高斯样本所选实现超差 {original['selected']['outside']}/{original['selected']['elements']}。"
        case=instance({**plan,'new_shape':plan['prior'] is None},{'profiles':runs},candidates,notes,
                      {**diagnostics, '全部输入的完整输出校验':all_inputs, '各输入合格实作（耗时均取首份高斯样本）':by_input,
                       '按实现的实测请求':actual['pmu'], '设备版本':full['torch']},stages)
        case['actual']['events']=runs['selected']['events']
        case['actual']['samples_us']=runs['selected']['samples_us']
        case['actual']['lane_name']=IMPL['selected']
        case['actual']['comparison_events']=[{**e,'lane_name':IMPL[k]} for k,r in runs.items()
                                              if k!='selected' for e in r['events']]
        case['precision_evaluation']=precision_rows
        case['strategy_evaluation']['scope']='排名和核体时间取原始高斯输入。其他三份输入逐项列出精度，包含两半乘积逐项抵消的压力用例。K4/K1 为独立的数值机制控制，沿用同一分块、搬运和输出类型。'
        result.append(case)
    stems={'plans.json.gz':'事前契约与策略','dots.json.gz':'逐 K16 点探针、改序对照及真实轨迹',
           'kpart.json.gz':'完整核的多个分布、计时、PMU 和工具链版本',
           'compiled.tgz':'生成源码、设备库与绑定','cleanup.json':'本轮清理记录'}
    if revised:
        stems['repricing.json.gz'] = '同策略事后重算与设备成本明细'
    data=dict(round_id=ROUND,description='GEMM 抵消点的 MMA 舍入、分段累加与新契约',
              device='C550 .112 · GPU 0',cases=result,operator_evidence={
                label:f'build/operator_evidence/{ROUND}-{suffix}' for suffix,label in stems.items()})
    (ROUNDS/f'{ROUND}.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    cmds = parser.add_subparsers(dest='operation', required=True)
    cmds.add_parser('prepare')
    cmds.add_parser('summarize')
    cmds.add_parser('reprice')
    cmds.add_parser('stage-points').add_argument('directory', type=Path)
    args = parser.parse_args()
    if args.operation == 'stage-points':
        stage_point_replay(args.directory)
    else:
        {'prepare': prepare, 'summarize': summarize, 'reprice': reprice}[args.operation]()
