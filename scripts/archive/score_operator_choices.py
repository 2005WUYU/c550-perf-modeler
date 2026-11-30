"""Compare preregistered source plans and C550 implementations on the same inputs."""
import argparse
import base64
from collections import Counter
from pathlib import Path
import re
from statistics import median
import struct
from forecast_operator_choices import geometry
from replay_matrix_issue import llvm_source
from source_operator_round import _aligned_stages, _observed_call, _reference_timeline, fingerprint, read_json, write_json


def timeline(plan):
    body = plan['device_body_us']
    when = 0.0
    events = []
    stages = plan['stages']
    if (body is not None and len(stages) > 1 and stages[0].get('device_kernel_launches') == 1
            and all(stage.get('device_kernel_launches') == 0 for stage in stages[1:])):
        events.append({'name': ' → '.join(stage['stage_name'] for stage in stages), 'start_us': 0.0,
                       'duration_us': body, 'details': {'stages': stages}})
    elif body is not None:
        for stage in stages:
            if events:
                when += stage['launch_sync_us']
            span = round(stage['stage_total_us'] - stage['launch_sync_us'],3)
            events.append({'name':stage['stage_name'],'start_us':round(when,3),'duration_us':span,'details':stage})
            when += span
    return {'events':events, 'predicted_us':body, 'amortized_us':plan['predicted_us'],
            'policy':{'策略':plan['strategy'],'各阶段逻辑 CTA 数':plan['stage_ctas'],
                      '同流摊销预测 (µs)':plan['predicted_us'],'核体计时口径':plan['body_scope']}}


def binary_facts(blobs):
    facts = {}
    for key, data in blobs.items():
        image = base64.b64decode(data)
        targets = {}
        if image.startswith(b'\x7fELF'):
            targets['maca-elf'] = image
        else:
            count, = struct.unpack_from('<Q', image, 24)
            table = 32
            for _ in range(count):
                offset,size,n = struct.unpack_from('<QQQ',image,table)
                name = image[table+24:table+24+n].decode()
                table += 24+n
                targets[name] = image[offset:offset+size]
        text_hashes = []
        for name,obj in targets.items():
            if obj[:4] != b'\x7fELF' or 'maca' not in name:
                continue
            header = struct.unpack_from('<HHIQQQIHHHHHH',obj,16)
            sections = [struct.unpack_from('<IIQQQQIIQQ',obj,header[5]+i*header[10])
                        for i in range(header[11])]
            code = [obj[s[4]:s[4]+s[5]] for s in sections if s[2] & 4]
            text_hashes.extend(fingerprint(s) for s in code)
        facts[key] = {'executable_section_sha256':text_hashes}
        if not any(name.endswith('-bc') for name in targets):
            continue
        source,target = llvm_source(image)
        calls = Counter(re.findall(r'call[^\n]*?@(llvm\.mxc\.[\w.]+)\(',source))
        facts[key].update(llvm_target=target, target_intrinsic_calls={s:n for s,n in calls.items()
                         if any(part in s for part in ('.ldg.','.stg.','.mma.','bsm'))},
                         shared_store_sites=sum('store ' in line and 'addrspace(3)' in line
                                                for line in source.splitlines()))
    return facts


def lowering(stages, artifacts):
    result = []
    for stage in stages:
        symbols = {}
        for binary in stage['binaries'].values():
            for obj in binary.get('code_objects',{}).values():
                for name,ops in obj.get('opcodes_by_symbol',{}).items():
                    symbols[name] = {op:n for op,n in ops.items() if any(term in op for term in ('ldg','lds','mma','mfma','bsm'))}
        result.append({'opcodes_from_disassembly':symbols, 'binary_details':[
                           artifacts[b['sha256']] for b in stage['binaries'].values() if b['sha256'] in artifacts],
                       'backend_evidence':stage if not symbols else stage['text']})
    return result


def compiled_object_keys(compiler, artifacts):
    keys = []
    for stage in compiler:
        objects = sorted({sha for binary in stage['binaries'].values()
                          for sha in artifacts.get(binary['sha256'],{}).get('executable_section_sha256',[])})
        if not objects:
            return None
        keys.append(tuple(objects))
    return tuple(keys)


def score(manifest_file, plans_file, before_file, after_file, raw_file, round_id, lowering_file=None):
    manifest,plans,after,raw = [read_json(p) for p in (manifest_file,plans_file,after_file,raw_file)]
    if (fingerprint(manifest_file.read_bytes()) != raw['manifest_sha256'] or
            fingerprint(plans_file.read_bytes()) != raw['plans_sha256'] or
            fingerprint(after_file.read_bytes()) != plans['after_sha256'] or
            fingerprint(before_file.read_bytes()) != plans['before_sha256']):
        raise ValueError('capture inputs and model plans do not match')
    specs = {c['case_id']:c for c in manifest['cases']}
    tables = {c['case_id']:c for c in plans['cases']}
    reports = {c['case_id']:c['report'] for c in after['cases']}
    old_reports = {c['case_id']:c['report'] for c in read_json(before_file)['cases']}
    artifacts = binary_facts(raw.get('compiler_binaries_base64',{}))
    replay = read_json(lowering_file) if lowering_file else {}
    target_replay = {(case['case_id'],case['implementation']):case for case in replay.get('cases',[])}
    cases = []
    summaries = []
    for case in raw['cases']:
        key = case['case_id']
        contract = specs[key]
        report = reports[key]
        submitted = tables[key]['implementations']
        runs = {}
        for name,marks in case['markers'].items():
            info = case['implementations'][name]
            actual = _observed_call({'case_id':key, 'markers':marks, 'trace_events':case['trace_events'],'details':{}},name)
            details = actual['details']
            details.update({k:v for k,v in info.items() if k not in {'compiler','isolated_counters'}})
            details['counters'] = info['isolated_counters']
            details['counter_scope'] = '独立回放同一闭包，每次采集之前写入临时缓冲并同步；原始值保留 SDK 符号和单位。'
            details['compiler'] = lowering(info.get('compiler',[]),artifacts)
            if (key,name) in target_replay:
                details['target_llvm_pmu_replay'] = target_replay[key,name]
            if name == 'eager':
                prediction = _reference_timeline(report)
                details['eager_stage_alignment'] = _aligned_stages(report,actual)
            else:
                prediction = timeline(submitted[name])
                details['planned_geometry'] = submitted[name]['stage_ctas']
            runs[name] = {'actual':actual,'prediction':prediction}
        medians = {name:median(run['actual']['samples_us']) for name,run in runs.items()}
        ordering = sorted(submitted, key=lambda name:medians[name])
        rows = next(iter(contract['inputs'].values()))['shape'][-2]
        same_code = {}
        mappings = {}
        distinct = []
        for name, plan in submitted.items():
            compiled = compiled_object_keys(case['implementations'][name].get('compiler', []),artifacts)
            mapping = geometry(plan['strategy'], rows)
            details = runs[name]['actual']['details']
            related = mappings.get(mapping)
            if related:
                details['same_effective_cta_mapping_as'] = related
            mappings.setdefault(mapping,name)
            if compiled and compiled in same_code:
                details['same_compiled_code_as'] = same_code[compiled]
                continue
            if compiled:
                same_code[compiled] = name
            distinct.append(name)
        comparable = [n for n in ordering if runs[n]['actual']['details']['vs_eager']['allclose']
                      and runs[n]['actual']['details']['vs_cpu']['allclose'] and n in distinct]
        best = comparable[0] if comparable else None
        summary = {'case_id':key, 'candidate_medians_us':{name:medians[name] for name in ordering},
                   'eager_median_us':medians['eager'],
                   'within_tolerance':comparable,
                   'distinct_compiled_comparisons':distinct,
                   'fastest_observed_candidates':[n for n in comparable if medians[n]==medians[best]],
                   'selected_over_observed_best':medians['selected']/medians[best] if best else None}
        for version, model in [('old',old_reports[key]),('new',report)]:
            represented = next((name for name, plan in submitted.items() if plan['strategy']==model['selected']['strategy']),None)
            if represented is None:
                continue
            measured = medians[represented]
            body = model['device_body_us']
            rank = 1 + sum(medians[n] < measured for n in comparable)
            summary[version+'_selection'] = {'implementation':represented,'predicted_body_us':body,
                    'measured_body_us':measured,'rank':rank, 'compared_candidates':len(comparable),
                    'body_error_pct':None if body is None else round((body/measured-1)*100,3)}
        summaries.append(summary)
        for name,record in runs.items():
            details=record['actual']['details']
            details['ranking']=summary
            body=record['prediction']['predicted_us']
            details['body_error_pct']=None if body is None else round(100*(body/medians[name]-1),3)
            sample_count = len(record['actual']['samples_us'])
            text=f"{sample_count} 次设备活动时长中位数，eager {medians['eager']:.3f} µs，模型所选实现 {medians['selected']:.3f} µs。"
            if len(submitted)>1 and best:
                text += f"实际最短的候选为 {', '.join(summary['fastest_observed_candidates'])}，{medians[best]:.3f} µs。"
                old, new = summary['old_selection'], summary['new_selection']
                text += f"按本轮 Triton 实测，旧版选项排第 {old['rank']}，新版选项排第 {new['rank']}，共 {len(comparable)} 个候选。"
            if name != 'eager':
                quality = details['vs_eager']
                text += (f"与 eager 相比，{quality['differing_elements']} 个输出元素数值不同，"
                         f"最大绝对误差 {quality['max_abs_error']:.6g}。")
                if details.get('same_compiled_code_as'):
                    text += f"目标 ELF 可执行段与 {details['same_compiled_code_as']} 相同，此项记录重复实现的计时波动。"
                elif details.get('same_effective_cta_mapping_as'):
                    text += f"与 {details['same_effective_cta_mapping_as']} 的实际 CTA 遍历顺序相同，目标 ELF 可执行段哈希不同。"
                if contract['op']=='channel_gate':
                    text += "Triton 在同一 CTA 中计算 sigmoid 并广播。中间值的存储位置由编译器分配，模型给出两阶段的同流摊销预测。"
                if (key,name) in target_replay:
                    replay_case = target_replay[key,name]
                    kernel = replay_case['kernels'][0]
                    text += (f"目标 LLVM 给出 {kernel['movement']}；按整次调用回放的 LDG 请求数为 "
                             f"{replay_case['forecast_global_load_requests']}，硬件计数为 {replay_case['measured_global_load_requests']}。")
            cases.append({'case_id':key+'-'+name,'op':contract['op']+' · '+name,'dtype':contract['outputs'][0]['dtype'],
                          'shapes':[sig['shape'] for sig in contract['inputs'].values()],'contract':contract,
                          **record,'analysis':text})
    errors = {}
    for version in ('old','new'):
        selected = [s[version+'_selection'] for s in summaries if s.get(version+'_selection',{}).get('body_error_pct') is not None]
        errors[version] = {'cases':len(selected), 'mape_pct':sum(abs(s['body_error_pct']) for s in selected)/len(selected),
                           'wape_pct':100*sum(abs(s['predicted_body_us']-s['measured_body_us']) for s in selected)
                                      /sum(s['measured_body_us'] for s in selected)} if selected else {'cases':0}
    return {'round_id':round_id,'seed':manifest['seed'],'device':raw['device'],'captured_at':raw['captured_at'],
            'planned_at':plans['created_at'],'description':'推理算子事前排序与 C550 多实现实测',
            'notes':'同一调用中逐个累计设备活动。选择候选与替代分块、eager 在同一组输入上交错测量。',
            'selection_body_errors':errors, 'lowering_evidence':str(lowering_file) if lowering_file else None,
            'rank_results':summaries,'cases':cases}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','plans','before','after','raw','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--round-id',required=True)
    p.add_argument('--lowering',type=Path)
    args=p.parse_args()
    write_json(args.out,score(args.manifest,args.plans,args.before,args.after,args.raw,args.round_id,args.lowering))
