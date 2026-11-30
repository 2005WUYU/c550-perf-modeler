"""Predict the catalog with two profiles, then score the saved predictions against measured intervals."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perf_modeler.catalog.registry import OPERATOR_REGISTRY, generate_operator_configs
from perf_modeler.c550_harness.distributed_benchmark_runner import _spec_has_comm_stage
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ExecutionMode

DEFAULT_OUTPUT = ROOT / 'build/supplement'
BASELINE = ROOT / 'profiles/c550_xcore1002_profile.json'
MEASURED = ROOT / 'profiles/c550_measured_profile.json'
MODELS = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(document, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


def init_models(before, after):
    for label, path in [('before', before), ('after', after)]:
        MODELS[label] = PerfModelingPlatform(HardwareProfile.load_json(path), max_candidates_per_dag=240)


def predict_op(op_id):
    rows = []
    for spec in generate_operator_configs(op_id):
        distributed = _spec_has_comm_stage(spec)
        mode = 'event' if distributed else 'graph'
        execution = ExecutionMode.STANDALONE_EVENT if distributed else ExecutionMode.STANDALONE_GRAPH
        spec = replace(spec, execution_mode=execution)
        row = {'op_id': spec.op_id, 'config_id': spec.config_id, 'domain': spec.domain.value, 'mode': mode}
        for label, model in MODELS.items():
            report = model.evaluate_kernel(spec)
            best = report.optimal_strategy
            row[label] = {
                'optimum_us': report.optimal_latency_us,
                'unfused_reference_us': report.unfused_reference_latency_us,
                'strategy': best.strategy.short_summary(),
                'primary_bottleneck': best.attribution.primary_bottleneck.value,
                'valid_candidates': report.valid_candidates_evaluated,
                'allocated_registers_per_thread': best.occupancy.allocated_registers_per_thread,
                'blocks_per_cu': best.occupancy.blocks_per_cu_residency,
            }
        rows.append(row)
    return rows


TARGETS = ('unfused_reference_us', 'optimum_us')


def drift(rows):
    out = {}
    for target in TARGETS:
        pairs = [(r['before'][target], r['after'][target]) for r in rows
                 if r['before'][target] is not None and r['after'][target] is not None]
        diffs = [new-old for old,new in pairs]
        out[target] = {
            'available_rows':len(pairs), 'changed':sum(d!=0 for d in diffs),
            'predicted_faster':sum(d<0 for d in diffs), 'predicted_slower':sum(d>0 for d in diffs),
            'mean_signed_shift_us':mean(diffs) if diffs else None,
            'largest_absolute_shift_us':max(map(abs,diffs),default=None),
            'median_abs_pct_among_changed':median([100*abs(new-old)/old for old,new in pairs if new!=old])
                if any(diffs) else None,
        }
    out['chosen_strategy_changed'] = sum(r['before']['strategy'] != r['after']['strategy'] for r in rows)
    out['allocated_registers_changed'] = sum(r['before']['allocated_registers_per_thread'] != r['after']['allocated_registers_per_thread'] for r in rows)
    return out


def predictions(before, after, workers):
    with ProcessPoolExecutor(max_workers=workers, initializer=init_models, initargs=(before, after)) as pool:
        rows = [row for op_rows in pool.map(predict_op, OPERATOR_REGISTRY) for row in op_rows]
    return {'candidate_budget_per_dag':240, 'timing':'single-GPU Graph; communication Event',
            'profiles':{target:{'filename':p.name, 'sha256':sha(p)}
                        for target,p in [('before',before),('after',after)]},
            'rows':rows,'drift':drift(rows),'mode_counts':dict(Counter(r['mode'] for r in rows))}


def attribute_changes(preds, base_path, measured_path):
    """Remove one adoption from the measured profile, holding every other input fixed."""
    before = HardwareProfile.load_json(base_path)
    after = HardwareProfile.load_json(measured_path)
    models = {}
    for field in ('register_256', 'int8_burst', 'p2p', 'u32_global_buckets'):
        without = HardwareProfile.from_dict(after.to_dict())
        if field == 'register_256':
            without.quota.register_alloc_granularity_256thr = before.quota.register_alloc_granularity_256thr
        elif field == 'int8_burst':
            without.compute.units['mma_i8'].peak_rate_tops_burst = before.compute.units['mma_i8'].peak_rate_tops_burst
        elif field == 'p2p':
            without.interconnect.p2p_uni_bw_gbs = before.interconnect.p2p_uni_bw_gbs
            without.interconnect.p2p_bidir_bw_gbs = before.interconnect.p2p_bidir_bw_gbs
        else:
            without.atomics.global_u32_add_bucket_gops_104x256 = before.atomics.global_u32_add_bucket_gops_104x256
        models[field] = PerfModelingPlatform(without, max_candidates_per_dag=240)
    affected = [r for r in preds['rows'] if any(r['before'][t] != r['after'][t] for t in TARGETS)
                or r['before']['strategy'] != r['after']['strategy']]
    specs = {(s.op_id,s.config_id):s for op in sorted({r['op_id'] for r in affected}) for s in generate_operator_configs(op)}
    results = []
    coverage = defaultdict(Counter)
    for row in affected:
        mode = ExecutionMode.GRAPH_REPLAY if row['mode']=='graph' else ExecutionMode.STANDALONE_EVENT
        spec = replace(specs[row['op_id'], row['config_id']], execution_mode=mode)
        shifts = {}
        for field, model in models.items():
            report = model.evaluate_kernel(spec)
            without = {'optimum_us':report.optimal_latency_us, 'unfused_reference_us':report.unfused_reference_latency_us}
            out = {t:round(row['after'][t]-without[t],6) for t in TARGETS}
            out['strategy_changed'] = (row['after']['strategy'] != report.optimal_strategy.strategy.short_summary())
            shifts[field] = out
            for t in (*TARGETS,'strategy_changed'):
                if out[t]:
                    coverage[field][t] += 1
        results.append({'op_id':row['op_id'], 'config_id':row['config_id'],'mode':row['mode'],
                        'full_minus_without':shifts})
    return {'method':'Full supplemental profile minus a profile restoring one mechanism to its original setting; differences may interact.',
            'selected_rows':len(results), 'compared_mechanisms':list(models),
            'caused_differences':{k:dict(coverage[k]) for k in models},'rows':results}

def errors(rows):
    output = {}
    for target in TARGETS:
        measured = [r[target] for r in rows if target in r]
        if not measured:
            output[target] = {'n':0}
            continue
        b = [r['before_ape_pct'] for r in measured]
        a = [r['after_ape_pct'] for r in measured]
        output[target] = {
            'n':len(measured), 'improved':sum(y<x for x,y in zip(b,a)),
            'worsened':sum(y>x for x,y in zip(b,a)), 'unchanged':sum(y==x for x,y in zip(b,a)),
            'before_mape_pct':mean(b), 'after_mape_pct':mean(a), 'delta_mape_pp':mean(a)-mean(b),
            'before_mdape_pct':median(b), 'after_mdape_pct':median(a),
            'before_within_20pct':sum(x<=20 for x in b), 'after_within_20pct':sum(x<=20 for x in a),
            'mean_signed_before_pct':mean(r['before_signed_pct'] for r in measured),
            'mean_signed_after_pct':mean(r['after_signed_pct'] for r in measured),
        }
    return output


def score(preds, truth):
    truth_rows = json.loads(truth.read_bytes())['records']
    by_key = {(r['op_id'],r['config_id']):r for r in truth_rows}
    if len(by_key) != len(truth_rows):
        raise ValueError('Duplicate operator and config keys in measured total')
    joined = []
    missing = []
    prediction_lookup = {(r["op_id"],r["config_id"]) for r in preds["rows"]}
    grouped = defaultdict(list)
    differing_stored_baseline = []
    for p in preds['rows']:
        key = (p['op_id'],p['config_id'])
        truth_row = by_key.get(key)
        mode = p['mode']
        actual = truth_row.get(f'actual_c550_{mode}_us') if truth_row else None
        if actual is None or not math.isfinite(actual) or actual<=0:
            missing.append({'op_id':key[0],'config_id':key[1],'required_mode':mode,
                            'reason':'missing_row' if truth_row is None else truth_row.get('status', 'missing_or_invalid_interval'),
                            'failure_stage':truth_row.get('timing_observations', {}).get(mode,{}).get('failure_stage') if truth_row else None})
            continue
        ref = truth_row.get('measurement_target') or truth_row.get('reference_scope') or truth_row.get('reference_dispatch_tag')
        row = {'op_id':key[0], 'config_id':key[1], 'mode':mode, 'actual_us':actual, 'reference_scope':ref,
               'reference_dispatch_tag':truth_row.get('reference_dispatch_tag'),
               'implementation_note':truth_row.get('implementation_note') or truth_row.get('reference_evidence',{}).get('dataflow')}
        for target, archived_key in [('unfused_reference_us','predicted_unfused_ref_us'),
                                     ('optimum_us','predicted_optimal_us')]:
            b = p['before'][target]
            a = p['after'][target]
            if a is None or b is None:
                continue
            b_signed,a_signed=100*(b-actual)/actual,100*(a-actual)/actual
            row[target]=dict(before_us=b,after_us=a, before_signed_pct=b_signed, after_signed_pct=a_signed,
                             before_ape_pct=abs(b_signed), after_ape_pct=abs(a_signed),
                             delta_ape_pp=abs(a_signed)-abs(b_signed))
            archived=truth_row.get(archived_key)
            if truth_row.get('primary_timing_backend')==mode and archived is not None and abs(archived-b)>0.00101:
                differing_stored_baseline.append({'op_id':key[0],'config_id':key[1],'field':archived_key,
                                                 'catalog_reprediction_us':b,'measurement_record_us':archived})
        joined.append(row)
        for group in (f'mode/{mode}',f'op/{key[0]}',f'domain/{p["domain"]}',f'scope/{ref}'):
            grouped[group].append(row)
    by_changed = {t:errors([r for r in joined if t in r and r[t]['before_us']!=r[t]['after_us']])[t]
                  for t in TARGETS}
    return {'truth':{'filename':truth.name,'sha256':sha(truth),'rows':len(truth_rows)},
            'included':len(joined), 'missing':missing,'extra_keys':sorted(set(by_key)-prediction_lookup),
            'comparison':'Use the measured PyTorch/native reference for unfused_reference_us. optimum_us describes the model-selected algorithm and schedule.',
            'all':errors(joined),'only_changed':by_changed,
            'groups':{k:errors(v) for k,v in sorted(grouped.items())},
            'different_baseline_from_measured_row':differing_stored_baseline,'rows':joined}


def write_summary(path, result):
    parts = ['# 两份 C550 硬件校准对同一组实测的预测误差', '',
             f"匹配到 {result['included']} 个可复算的目标区间。单卡采用 Graph 重放，跨卡采用 Event。下表的主比较使用模型给出的未融合参考实现耗时。", '',
             '| 比较对象 | 配置数 | 原 MAPE | 补测后 MAPE | 变化（百分点） | 原 MdAPE | 补测后 MdAPE | 误差减小 / 增大 / 相同 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    def add(label, row):
        if row['n']:
            parts.append(f"| {label} | {row['n']} | {row['before_mape_pct']:.2f}% | {row['after_mape_pct']:.2f}% | "
                         f"{row['delta_mape_pp']:+.3f} | {row['before_mdape_pct']:.2f}% | {row['after_mdape_pct']:.2f}% | "
                         f"{row['improved']} / {row['worsened']} / {row['unchanged']} |")
    add('全部参考实现', result['all']['unfused_reference_us'])
    add('参考预测发生变化的配置', result['only_changed']['unfused_reference_us'])
    for name, group in result['groups'].items():
        if name.startswith(('mode/', 'scope/')):
            add(name.split('/',1)[1], group['unfused_reference_us'])
    add('模型最优候选与实测参考实现', result['all']['optimum_us'])
    parts += ['', 'MAPE 对每条配置的绝对百分比误差取算术平均。最后一行的模型可以选择另一套融合、切块和调度方案，实际执行路径见各行 reference_dispatch_tag。', '',
              '## 补测后绝对百分比误差变化最大的参考配置', '',
              '| 算子 / 配置 | 计时 | 实测 µs | 原预测 µs | 新预测 µs | 绝对误差变化（百分点） |',
              '|---|---|---:|---:|---:|---:|']
    changed = [r for r in result['rows'] if r.get('unfused_reference_us', {}).get('delta_ape_pp', 0)]
    changed.sort(key=lambda r: abs(r['unfused_reference_us']['delta_ape_pp']), reverse=True)
    for row in changed[:12]:
        v=row['unfused_reference_us']
        parts.append(f"| {row['op_id']} / {row['config_id']} | {row['mode']} | {row['actual_us']:.3f} | "
                     f"{v['before_us']:.3f} | {v['after_us']:.3f} | {v['delta_ape_pp']:+.3f} |")
    notes=sorted({(r['op_id'],r['implementation_note']) for r in changed if r.get('implementation_note')})
    if notes:
        parts += ['', '## 发生预测变化的实测路径', '']
        parts += [f'- {op}  {note}' for op,note in notes]
    if result['missing']:
        counts = Counter(r['reason'] for r in result['missing'])
        parts += ['', '缺少对应计时区间的目录行共有 '+str(len(result['missing']))+' 个。'
                  +'，'.join(f"{k} 为 {v} 行" for k,v in sorted(counts.items()))+'。这些行保留预测与运行状态，误差分母采用实际计时行。']
    cases = [r for r in changed if r['op_id']=='aigc_c05_sage_attn_int8_qk_fp16_pv']
    if cases:
        x=errors(cases)['unfused_reference_us']
        parts += ['', f"SageAttention 的 {x['n']} 个配置中，参考预测 MAPE 从 {x['before_mape_pct']:.2f}% 变为 {x['after_mape_pct']:.2f}%。实测代码把整数 Q/K 转成浮点后走 SDPA，模型采用原生 INT8 QK。要评价 INT8 指令校准对端到端 SageAttention 的贡献，还需计时一条实际执行 INT8 QK 的实现。"]
    if not result['different_baseline_from_measured_row']:
        parts += ['', '所有可比行的旧 profile 重算值均与实测表保存的同模式预测一致，时延容差为 0.00101 µs。']
    path.write_text('\n'.join(parts)+'\n')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before',type=Path,default=BASELINE)
    p.add_argument('--after',type=Path,default=MEASURED)
    p.add_argument('--outdir',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--attribute',action='store_true',help='Attribute changed predictions to each independent probe adoption')
    p.add_argument('--truth',type=Path,help='Join the existing saved predictions to the final measurement report')
    args = p.parse_args()
    path = args.outdir/'catalog-predictions-before-after.json'
    if args.attribute:
        result = attribute_changes(json.loads(path.read_bytes()), args.before, args.after)
        save(args.outdir/'catalog-profile-ablation.json',result)
        print(json.dumps(result['caused_differences'],indent=2))
    elif args.truth is None:
        result = predictions(args.before, args.after, args.workers)
        save(path, result)
        print(json.dumps(result['drift'], indent=2))
    else:
        result = score(json.loads(path.read_bytes()), args.truth)
        result['prediction_sha256']=sha(path)
        save(args.outdir/'catalog-measured-before-after.json',result)
        write_summary(args.outdir/'catalog-measured-before-after.md',result)
        print(json.dumps({k:result[k] for k in ('included','all','only_changed')},indent=2))


if __name__ == '__main__':
    main()
