"""Render the matched QK, pointwise score and softmax controls, preserving timing scopes."""
from pathlib import Path
from statistics import median
import math

from source_operator_round import ROOT, read_json, write_json
from perf_modeler.c550_harness.operator_trace import extract_invocations
from perf_modeler.calibration.math_library import tanh_library_profile

E = ROOT / 'build/operator_evidence'
ROUND = 'score-98622'


def captures(data):
    marks = data['markers']
    events = extract_invocations(data['trace_events'], [m for runs in marks.values() for m in runs])
    results = {}
    for name, group in marks.items():
        samples = [round(sum(e['duration_us'] for e in events[m]),3) for m in group]
        representative = min(range(len(group)), key=lambda i: abs(samples[i] - median(samples)))
        counts = data.get('counts', {}).get(name, {})
        results[name] = {'events':events[group[representative]], 'samples_us':samples,
                         'details':{'median_body_us':median(samples),'counters':counts.get('sdk_counts',{}),
                                    'counter_issues':counts.get('issues',[]),'compiler':data.get('compiler',{}).get(name)}}
    return results


def segments(path, groups):
    stages=path['stages']
    offset=0.
    events=[]
    for group in groups:
        subs=[stages[i] for i in group]
        duration=sum(s['device_body_us'] for s in subs)
        events.append({'name':' + '.join(s['stage_name'] for s in subs),'start_us':round(offset,3),
                       'duration_us':round(duration,3),'details':{'source_stages':subs}})
        offset+=duration
    return {'events':events,'predicted_us':round(offset,3),'policy':'固定策略；核体累计，未计两核之间的派发间隔'}


def main():
    base = read_json(E/f'{ROUND}-raw.json.gz')
    fusion = read_json(E/f'{ROUND}-fusion-raw.json.gz')
    math_raw = read_json(E/f'{ROUND}-math-raw.json.gz')
    for tag, raw in [('融合',fusion),('数学',math_raw)]:
        assert base['uuid']==raw['uuid'],tag
    observed, edge, maths = captures(base),captures(fusion),captures(math_raw)
    prior = read_json(E/f'{ROUND}-boundaries.json')['paths']
    public = read_json(E/'mla-user-local-resources.json')['cases'][0]['report']
    calibration = tanh_library_profile(E/f'{ROUND}-tanh-raw.json.gz')
    rates = [p for p in calibration['measurements'] if p['elements_per_cta']==1024]
    math_rate = median(p['marginal_evaluations_per_us'] for p in rates)
    issue_rate = median(p['wave_instructions_per_us'] for p in rates)
    cal_source = f'build/operator_evidence/{ROUND}-tanh-raw.json.gz'
    implementation_us = observed['strict_row']['details']['counters']['inst_executed']/issue_rate
    base_us = observed['without_tanh_1024']['details']['median_body_us']
    n=math.prod(base['shapes']['logits'])
    dot_peak = read_json(ROOT/'profiles/c550_operator_profile.json')
    memory_peak = dot_peak['memory']['hbm_peak_bw_1r1w_vec4_gbs']*1e3
    dot_flops=2*n*base['shapes']['q'][-1]
    empirical={'device_uuid':base['uuid'],'source':cal_source,'row_target_pmu_instructions':
               observed['strict_row']['details']['counters']['inst_executed'],
               'instruction_rate_per_us':issue_rate, 'row_score_replayed_us':round(implementation_us,3),
               'matched_three_stage_pmu_replay_us':round(prior['materialize_global']['stages'][0]['device_body_us']+
                      implementation_us+prior['materialize_global']['stages'][2]['device_body_us'],3),
               'ordinary_flat_control_us':base_us, 'marginal_calls_per_us':math_rate,
               'flat_full_from_no_tanh_plus_calibration_us':round(base_us+n/math_rate,3),
               'scope':'事后实现回算，使用目标核计数或相同几何的无 tanh 控制。独立标定提供服务速率。'}
    floor_mma=dot_flops/(1e6*dot_peak['compute']['units']['mma_bf16']['peak_rate_tops_burst'])
    floor_exp=n/(1e6*dot_peak['compute']['units']['sfu_exp2']['peak_rate_tops_burst'])
    qk_input_bytes=2*(math.prod(base['shapes']['q'])+math.prod(base['shapes']['k_transposed']))
    mask_bytes=2*math.prod(base['shapes']['mask'])
    floors={'mma_work_flops':dot_flops,'qk_mma_resource_us':round(floor_mma,3),
            'softmax_one_exp_per_value_us':round(floor_exp,3),
            'separate_qk_softmax_compute_resource_us':round(floor_mma+floor_exp,3),
            'cold_contiguous_retained_scores_us':round((qk_input_bytes+mask_bytes+6*n)/memory_peak,3),
            'cold_contiguous_materialized_scores_us':round((qk_input_bytes+mask_bytes+10*n)/memory_peak,3),
            'profile_stream_bytes_per_us':memory_peak,
            'scope':'硬件档案资源口径。计算项按独立串行 QK 与 softmax 的峰值。HBM 项假设大张量冷读写、广播 mask 只读一次，输入 Q/K 各取一次。完整融合和缓存热态须另算。'}
    msa=read_json(E/f'{ROUND}-all-isa.json.gz')
    exact=next(row['functions']['mc_math_func_tanhf'] for row in msa.values()
               if 'mc_math_func_tanhf' in row['functions'])
    isa={'function':'mc_math_func_tanhf','matched_bytes':exact['matched_bytes'],'sha256':exact['sha256'],
         'instructions':exact['instructions'],'matched_images':sum('mc_math_func_tanhf' in r['functions'] for r in msa.values()),
         'main_kernel_scope':'主核镜像已保存。主核的重组符号与运行时完整字节不同，指令级陈述仅用于已匹配的库函数。'}
    shapes=list(base['shapes'].values())
    cases=[]
    def append(key,label,actual,prediction,analysis,extra=None):
        cases.append({'case_id':key,'op':label,'shapes':shapes,'dtype':'bf16','actual':actual,
                      'prediction':prediction,'analysis':analysis,**(extra or {})})
    def control():
        return {'events':[],'predicted_us':None,'policy':'该控制保留实测，未对单变量替代源码给出事前绝对耗时'}
    matched=prior['materialize_global']
    append('three-kernels','QK、严格 logits、厂商 softmax',observed['three_kernels'],segments(matched,[[0],[1],[2]]),
           'QK 写出 64 MiB BF16 分数，logits 核完整读回。三核预测 323.135 µs，原整图采样 510.208 µs。'
           '当前独立重放三核中位数 513.024 µs，logits 是主要差额。',{'profile_floor':floors,'strides':base['strides'],
           'condensed_precision':base['checks'],'implementation_replay':empirical})
    proxy = segments(matched,[[0],[1],[2]])
    proxy['events'][1]['duration_us'] = round(implementation_us,3)
    proxy['events'][2]['start_us'] = round(proxy['events'][0]['duration_us']+implementation_us,3)
    proxy['events'][1]['details'] = empirical
    proxy.update(predicted_us=empirical['matched_three_stage_pmu_replay_us'],policy='事后回算：目标 logits 核的独立 PMU 指令数除以微基准发射速率；QK 与 softmax 沿用同边界源码预测')
    append('three-kernels-pmu','旧行 logits 的实现回算',observed['three_kernels'],proxy,
           '48,365,568 条 wave 指令按独立同几何微基准速率回算为 301.844 µs。三核合计 503.198 µs，实测 513.024 µs。纯源码阶段预测另列。')
    append('qk','mcBLAS QK',observed['qk'],segments(matched,[[0]]),
           '实卡使用 256×256×64、512 线程、512 CTA；所选模型使用 64×64×64、128 线程、8192 CTA。纯耗时接近时，指令和请求仍对应不同分块。')
    append('strict-row','原行布局的 BF16 softcap 与 mask',observed['strict_row'],segments(matched,[[1]]),
           '保留每个源码原语的 BF16 舍入。独立核预测 121.781 µs，实测 312.320 µs；单个数学库调用含 24 条匹配的设备指令。',
           {'isa':isa,'implementation_replay':empirical})
    append('softmax','厂商 BF16 softmax',observed['softmax'],segments(matched,[[2]]),
           '厂商每 CTA 128 线程，上下两个 64 线程波各处理一行。单核中位数 104.960 µs。')
    for key in ('strict_256','strict_1024','without_tanh_1024'):
        append(key, key, observed[key],control(),
               '平铺 256 / 1024 元素改变同一 256 线程 CTA 的向量打包。1024 元素块只删除 tanh 时，load/store 请求保持相等。',
               {'check':base['checks'][key]})
    pair={'same_backend_checks':fusion['checks'],'compiler_scope':fusion['config']}
    append('tile-fused','同一 Triton QK 分块：寄存器内计算 logits',edge['fused'],
           segments(prior['register_retain'],[[0,1]]),'同后端切换边界只改变中间存储。融合比拆分慢，同时在相同 QK 结果上 logits 逐位一致。'
           '与 mcBLAS 出现 2833 个不同 QK，最终 logits 有 358 项不同。',pair)
    append('tile-split','同一 Triton QK 分块：单独发射 logits',edge['split'],segments(matched,[[0],[1]]),
           '生产图中的 QK 使用厂商 MMA 调度；此处 Triton 对照使用所选几何，指令路径由编译器生成。',pair)
    for key,title in (('recip0_poly0','常数除和完整 tanh'),
                      ('recip1_poly0','倒数乘和完整 tanh'),('recip0_poly1','常数除和同范围多项式'),
                      ('recip1_poly1','倒数乘和同范围多项式')):
        append(key,title,maths[key],control(),'两项数学替代分别遍历全部 BF16 编码；有限值、零的符号、NaN 位置和载荷均与参考相同。'
               '每块有超出多项式范围的值时，执行完整库函数。',{'exhaustive':math_raw['exhaustive'],'dense_check':math_raw['checks'][key]})
    whole=read_json(E/f'{ROUND}-whole-events.json.gz')
    for c in whole['cases']:
        checks=c['checks']; phase={}
        for mode, runs in c['phases'].items():
            phase[mode] = {key:round(median([sum(s['duration_us'] for s in v[key]) if key=='transforms'
                                           else v[key]['duration_us'] for v in runs]),3)
                           for key in ('qk','transforms','softmax')}
        runs=c['phases']['optimized']
        body=lambda r:r['qk']['duration_us']+sum(s['duration_us'] for s in r['transforms'])+r['softmax']['duration_us']
        vals=[round(body(r),3) for r in runs]
        run=min(runs,key=lambda v:abs(body(v)-median(vals)))
        events=[run['qk'],*run['transforms'],run['softmax']]
        offset=events[0]['start_us']
        act={'events':[{**e,'start_us':e['start_us']-offset} for e in events], 'samples_us':vals,
             'details':{'source_phases_us':phase,'whole_graph_us':{n:round(median(v),3) for n,v in c['graphs_us'].items()},
                        'whole_output_checks':checks}}
        append(c['case_id']+'-optimized','完整函数内的严格打分段',act,control(),
               '时间线显示完整调用中的三个 score 核。详情列出同批 eager、旧版和优化版的整图 graph replay 中位数，'
               '以及稠密与因果 mask 的完整输出检查。',{'shapes':[v['shape'] for v in c['inputs'].values()], 'input_contract':c['inputs']})
    eager=[s for s in public['eager_reference']['stages'] if s['stage_id'] in
           {f'st_{i}_pointwise' for i in range(36,41)}|{'st_35_matmul','st_41_softmax'}]
    overhead=dot_peak['quota']['launch_overhead_device_us']
    for c in whole['cases'][:1]:
        vals=[r['qk']['duration_us']+sum(e['duration_us'] for e in r['transforms'])+
              r['softmax']['duration_us'] for r in c['phases']['eager']]
        pnt=min(range(len(vals)),key=lambda i:abs(vals[i]-median(vals)))
        r=c['phases']['eager'][pnt]
        ev=[r['qk'],*r['transforms'],r['softmax']]
        act={'events':[{**e,'start_us':e['start_us']-ev[0]['start_us']} for e in ev],'samples_us':vals,'details':{}}
        for s in eager: s['device_body_us']=s['stage_total_us']-overhead*s['device_kernel_launches']
        append('eager','PyTorch eager 的全部七个打分核',act,segments({'stages':eager},[[i] for i in range(len(eager))]),
               '沿 PyTorch 原始七核物化边界分别扣除一次设备派发。')
    dest=ROOT / f'build/operator_rounds/{ROUND}.json'
    write_json(dest,{'round_id':ROUND,'seed':98622,'device':'MetaX C550','uuid':base['uuid'],
                'description':'MLA 打分的融合边界、数学库指令和严格等价优化',
                'notes':['309.479 µs 对应压缩成两核的硬件候选；保留同一几何并按生产三核计价得到 323.135 µs。',
                         'QK 和 softmax 的同边界源码预测分别为 102.570 和 98.784 µs，实卡单核为 97.280 和 104.960 µs。',
                         '原核24条 libdevice 指令的完整192字节与执行镜像相同。独立库微基准测得约0.334–0.372万亿次/秒。',
                         '计数器只绑定单核；整图与阶段时间分别来自非插桩图回放和有标注的 Kineto。'],
                'hardware':floors,'implementation_replay':empirical,'isa':isa,'calibration':calibration,
                'artifacts':[p.name for p in sorted(E.glob(ROUND+'-*'))],'cases':cases})
    print(dest,len(cases),'cases')


if __name__=='__main__':
    main()
