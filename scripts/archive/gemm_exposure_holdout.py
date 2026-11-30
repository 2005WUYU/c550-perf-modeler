"""Independent projection after separating line lookup demand from exposed latency."""
import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path
from gemm_pipeline_residual_round import DEFAULT_PROFILE, ROOT, EVIDENCE, forecast
from gemm_overlap_round import comparison, instance, published
from source_operator_round import predictor_fingerprint, timestamp
from vllm_gemm_replay import lower_panels

ROUND="gemm-exposure-holdout-98961"

def path(label):
    return EVIDENCE/f"{ROUND}-{label}.json.gz"

def plan():
    shape=[93,1840,2376]
    report=forecast(shape)
    cfg,_,_=lower_panels(report,shape)
    controls=dict(selected=cfg)
    for group in sorted({1,cfg[4]//2,cfg[4]}):
        if group:
            variant=cfg.copy()
            variant[20]=group
            controls[f"wait_group_{group}"]=variant
    packed=cfg.copy()
    packed[14]=3
    controls['packed_store']=packed
    data=dict(created=timestamp(),profile_sha256=sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(),
              model_sha256=predictor_fingerprint(),cases=[dict(dims=shape,seed=98961,contract=report['contract'],
                        report=report,programs=controls)])
    with gzip.open(path("plans"),"wt") as f: json.dump(data,f,separators=(',',':'))
    print(shape,report["device_body_us"],cfg)

def summarize():
    from publish_gemm_pipeline_residual import candidate, compact
    data=json.load(gzip.open(path("plans"))); p,=data["cases"]
    archive=json.load(gzip.open(path("replay"))); raw,=archive["cases"]
    independent=json.load(gzip.open(path("reachable")))["cases"][0]
    profiles=raw["timings"]; cash={**profiles,**independent["profiles"]}
    candidates=[candidate(k,v,raw['numeric']) for k,v in profiles.items()]
    candidates+= [candidate(k,v,independent['numeric']) for k,v in independent['profiles'].items()]
    pre=p['report']['device_body_us']; time=profiles['selected']['median_us']
    full=p['report']['selected']['stages'][0]['matrix_loop']
    costs=full.get('panel_group_service')
    stages=[comparison('事前完整核与所选代码',pre,time,'µs','只给 PyTorch 契约，经 KernelSpec 得到策略并实现'),
            comparison('成对 shared 取数',full['shared_operand_issue']['feed_candidates'][full['shared_operand_issue']['selected_feed']]['wave_reads'],
                       profiles['selected']['counters']['sdk_counts']['shared_load_transactions'],'wave 指令','实际选中代码，MCPTI 两次中位')]
    best=min((c for c in candidates if c['correct']), key=lambda v:v['median_us'])
    details=dict(candidates={k:compact(v) for k,v in cash.items()},numeric=raw['numeric'],
                 simulation_strategy=p['programs']['selected'],stage_cost=costs,archived_before=data['created'],
                 input_plan_sha256=archive['plan_sha256'],numerical_controls=independent['numeric'],
                 fastest_tested_in_tolerance=best,same_strategy_absolute_error_us=abs(time-pre))
    note=(f"事前 {pre:.3f} µs，原生 {profiles['native']['median_us']:.3f} µs，所选 {time:.3f} µs。"
          f"所选在高斯样本有 {raw['numeric']['gaussian']['selected']['outside_tolerance']} 个元素超差。"
          f"本次达到原容差的最快实测为 {best['name']}，{best['median_us']:.3f} µs。")
    case=instance(p,dict(profiles=cash),candidates,note,details,stages)
    published(ROUND,"GEMM 行查找暴露范围：独立新契约","修订时间合成后选取未测投影；上机前记录源码、输入输出、精度与完整 KernelSpec。",[
        "采用同一预选种子 98961。每个方案以 FP64 点积转 BF16 为参照，并检查小整数输入；Kineto 比较 21 次交错的设备活动。",
        "附加的分 K、显式 FP32 与补偿对照沿用既有二进制。额外行查找和原生产者基线的完全串行值作为上界情景单列。"],[case])

if __name__=='__main__':
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('op',choices=('plan','summarize'))
    action=cmd.parse_args().op
    {'plan':plan,'summarize':summarize}[action]()
