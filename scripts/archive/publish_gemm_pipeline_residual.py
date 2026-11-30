"""Publish complete GEMM scan, independent microprobe validation and blind comparisons."""
import gzip
import json
from statistics import median
from pathlib import Path

from calibrate_gemm_panel_stride import slope
from gemm_accumulation_round import point_summary
from gemm_overlap_round import comparison, fixed_price, instance, measured_pair, published
from gemm_pipeline_residual_round import DEFAULT_PROFILE, EVIDENCE, ROOT, ROUND, read, forecast
from perf_modeler.core.matrix_cache_lines import _rectangle


def compact(row):
    event=row["representative"][0]
    return dict(time_us=row["median_us"],symbol=event["name"],resource=event["details"],
                pmu=row.get("counters",{}).get("sdk_counts"),samples_us=row["samples_us"])


def passed(values):
    return all(x["finite"] and x["outside_tolerance"]==0 for x in values)


def candidate(tag,timing,numeric):
    values=[numeric[data][tag] for data in ("gaussian","integer")]
    return dict(name=tag,median_us=timing["median_us"],correct=passed(values),
                violations=[x["outside_tolerance"] for x in values])


def validate_probes():
    profile=json.loads(DEFAULT_PROFILE.read_bytes())["compute"]["matrix_load_issue"]["bsm_panel_line_service"]
    rows=[]
    for group,label in ((1,"rolling-probe"),(2,"stride-probe")):
        data=read(label)["records"]
        base={(x["threads"],x["width"],tuple(x["groups"]),x["period"]):x for x in data if not x["row_pitch_extra_vectors"]}
        rate=profile[str(group)]["ns_per_extra_line_by_cta_waves"]
        for x in data:
            pad=x["row_pitch_extra_vectors"]
            if not pad:continue
            t,w=x["threads"],x["width"]
            old=base[t,w,tuple(x["groups"]),x["period"]]
            aligned=w*2*x["period"]
            additional=sum(_rectangle(height,w*2,aligned+pad*16,0,128)-
                           _rectangle(height,w*2,aligned,0,128) for height in (32,16))
            inferred=additional*rate[str(t//64)]
            observed=slope(x)-slope(old)
            training=x["width"]==64 and x["groups"]==[8,13] and x["period"]==2 and pad==1
            rows.append(dict(group=group,threads=t,width=w,row_groups=x["groups"],period=x["period"],pad_vectors=pad,
                training=training,calculated_extra_lines=additional,observed_delta_ns=observed,estimated_delta_ns=inferred,
                absolute_error_ns=abs(observed-inferred),middepth_error_us=(
                    x["timings"]["8"]["median_us"]+32*slope(x)/1000-x["timings"]["40"]["median_us"])))
    hold=[r for r in rows if not r["training"]]
    return dict(training=len(rows)-len(hold),holdout_count=len(hold),holdout_median_absolute_delta_error_ns=median(
        r["absolute_error_ns"] for r in hold),holdout_max_absolute_delta_error_ns=max(r["absolute_error_ns"] for r in hold),
                details=rows)


def scan_records():
    saved,measured=read("scan-plans"),read("scan-replay")
    pitch={t["dims"][2]:t for t in read("runtime-pitch-replay")["cases"]}
    state={t["dims"][2]:t for t in read("pitch-state")["cases"]}
    previous=json.load(gzip.open(EVIDENCE/"gemm-overlap-98948-plans.json.gz"))["cases"][0]["report"]["selected"]["strategy"]
    experiment=[]
    for plan,c in zip(saved["cases"],measured["cases"],strict=True):
        report=plan["report"];k=c["dims"][2];timings=c["timings"]
        strategy=dict(previous)
        strategy["tile_sizes"]=[[new,old] for (new,_),(_,old) in zip(report["selected"]["strategy"]["tile_sizes"],previous["tile_sizes"])]
        physical=fixed_price(dict(kernel_spec=report["kernel_spec"], selected=dict(strategy=strategy)))
        loop=physical["matrix_loop"]
        costs=loop.get("panel_group_service",{})
        prior=plan["fixed"]["body_us"]
        stages=[comparison("固定分块完整核：修订前的事前值",prior,timings["original"]["median_us"],"µs","固定 64×32×64、两面板同一 bank，未插桩的独立整核"),
                comparison("固定分块完整核：修订后的复算",physical["body_us"],timings["original"]["median_us"],"µs","同一规格与策略，采集后重新计价"),
                measured_pair("真实全局读至 shared 的增量",timings["address_and_wait"]["median_us"],timings["real_copy"]["median_us"],
                              "µs","每个数都是完整控制核的中位；保留 CTA 等待和写回","地址与等待实测","加入真实BSM实测"),
                measured_pair("真实 shared → 寄存器的增量",timings["real_copy"]["median_us"],timings["real_shared_feed"]["median_us"],
                              "µs","后者保留完整操作数分布与寄存器就绪依赖","仅真实BSM实测","加入真实LDS实测"),
                measured_pair("发出真实 MMA 的整核净变化",timings["real_shared_feed"]["median_us"],timings["original"]["median_us"],
                              "µs","幅度受调度变化和重叠影响","LDS加空消费实测","完整MMA实测")]
        if k in state:
            aligned=((k+63)//64)*64
            for key,title in (("washed","扫过64MiB"),("pre_read","扫过后读取两输入")):
                xs=state[k]["timings"][key]
                stages.append(measured_pair(f"固定地址、同一二进制、{title}：物理行距",xs[str(aligned)]["median_us"],
                    xs[str(aligned+8)]["median_us"],"µs","输入拷贝与缓存准备均在设备核计时之外；K和所有输出契约均相同",
                    f"pitch={aligned} 实测",f"pitch={aligned+8} 实测"))
        if k in pitch:
            aligned=((k+63)//64)*64
            runs=pitch[k]["timings"]
            stages.append(measured_pair("物理行距改变引起的 L2 事务",runs[f"pitch_{aligned}"]["counters"]["sdk_counts"]["l2_read_transactions"],
                    runs[f"pitch_{aligned+8}"]["counters"]["sdk_counts"]["l2_read_transactions"],"SDK 事务",
                    "同一已编译动态行距函数；两次计数中位",f"pitch={aligned} 实测",f"pitch={aligned+8} 实测"))
        details=dict(fixed_strategy=strategy,registered_fixed_body_us=prior,fixed_repriced=physical,
                     measured_fixed_us=timings["original"]["median_us"],unrestricted_optimum_us=report["device_body_us"],
                     timings={name:compact(v) for name,v in timings.items()},numeric=c["numeric"],physical_components=costs,
                     controlled_cache=state.get(k),same_binary_pitch=(
                         {tag:compact(v) for tag,v in pitch[k]["timings"].items()} if k in pitch else None))
        if k==1496:
            details["previous_same_seed"]=dict(P_us=9.991,N_us=14.336,C_us=20.480,archive="gemm-overlap-98948")
        # Scans are conditional on one legacy strategy. Unrestricted solver choices
        # belong in a separate column. The candidate table applies only to blind rows.
        case=dict(case_id=f"fixed-k-{k}",op="固定同一 GEMM 分块的机制扫描",shapes=plan["dims"],dtype="bf16",
                  contract=plan["contract"],kernel_spec=report["kernel_spec"],new_shape=False,
                  search_settings=dict(profile=DEFAULT_PROFILE.name,max_candidates=2500,price_independent_launches=True),
                  prediction=dict(predicted_us=prior,policy=strategy,scope="指定分块的事前计价",
                                  events=[dict(name="事前固定分块",start_us=0,duration_us=prior)]),
                  actual=dict(events=timings["native"]["representative"],
                              comparison_events=[dict(e,lane_name=tag) for tag,r in timings.items() if tag!="native" for e in r["representative"]],
                              samples_us=timings["native"]["samples_us"],details=details),
                  stage_model_comparison=stages,
                  strategy_evaluation=dict(selected="固定分块；未进行选优验证",implemented_as_selected=None,candidates=[],
                                           scope="固定策略的 K 深度扫描，单列条件成本与测量，独立新图在本页最后两项。"),
                  analysis=f"事前固定策略 {prior:.3f} µs，实作 {timings['original']['median_us']:.3f} µs。"
                           f"按同一策略重新计价 {physical['body_us']:.3f} µs。")
        experiment.append(case)
    return experiment


def blind_records():
    saved,real,extra=read("holdout-plans"),read("holdout-replay"),read("holdout-reach")
    spots={tuple(c["dims"]):c for c in read("holdout-violations")}
    cases=[]
    for p,meas,supp in zip(saved["cases"],real["cases"],extra["cases"],strict=True):
        times=meas["timings"]
        runs={**times,**supp["profiles"]}
        candidates=[candidate(name,v,meas["numeric"]) for name,v in times.items()]
        candidates += [candidate(name,v,supp["numeric"]) for name,v in supp["profiles"].items()]
        best=min((v for v in candidates if v["correct"]),key=lambda v:v["median_us"])
        pre=p["report"]["device_body_us"];c=times["selected"]["median_us"]
        final_fixed=fixed_price(p["report"])
        final_search=forecast(p["dims"])
        detail=p["fixed"]["matrix_loop"]
        traces=spots[tuple(p["dims"])]
        observations=[point_summary(x) for x in traces["trace"]]
        stages=[comparison("所选整核耗时",pre,c,"µs","同一事前输出策略和实际选中代码；数值另列"),
                comparison("shared 操作数读",detail["shared_operand_issue"]["feed_candidates"]["lds128"]["wave_reads"],
                           times["selected"]["counters"]["sdk_counts"]["shared_load_transactions"],"wave 指令","真实 MCPTI 两次中位"),
                comparison("全局 BF16 输出写回",detail["global_output_store_issue"]["outputs"][0]["scalar_requests"]["2"],
                           times["selected"]["counters"]["sdk_counts"]["global_store_requests"],"wave 指令","所选 scalar store"),
                measured_pair("同网格面板节拍",times["wait_group_1"]["median_us"],times["wait_group_2"]["median_us"],
                              "µs","相同地址、输出与精度，逐面板或成对等待","每面板实测","每两面板实测")]
        stages.append(comparison("最终模型对同一事前策略的事后计价", final_fixed["body_us"],c,"µs",
                                 "移除额外行查询必然全部暴露的假设；保留原始盲测价"))
        details=dict(final_fixed_strategy_body_us=final_fixed["body_us"],final_search_after_measurement=dict(
                         body_us=final_search["device_body_us"],strategy=final_search["selected"]["strategy"]),
                     plan_sha256=real["plan_sha256"],created=saved["created"],fingerprint=saved["model_sha256"],
                     selected_config=p["programs"]["selected"],numeric=meas["numeric"],supplementary_numeric=supp["numeric"],
                     selected_absolute_error_us=round(abs(c-pre),3),conditional_resource_service=detail["panel_group_service"],
                     timing={name:compact(v) for name,v in runs.items()},best_in_tolerance=best,
                     violation_coordinates=traces["coordinates"],diagnostics=observations,
                     selected_outcomes_reproduced=sum(x["packed_trace_matches_selected_output"] for x in observations),
                     all_violating_points=len(observations))
        notes=(f"按源码和输入输出契约事前选中 {pre:.3f} µs，原生 {times['native']['median_us']:.3f} µs，"
               f"所选 {c:.3f} µs，所选高斯输入有 {meas['numeric']['gaussian']['selected']['outside_tolerance']} 个元素超差。"
               f"本次输入上通过声明容差的最快对照是 {best['name']}，实测 {best['median_us']:.3f} µs。")
        cases.append(instance(p,dict(profiles=runs),candidates,notes,details,stages))
    return cases


def main():
    generalization=validate_probes()
    summary={k:v for k,v in generalization.items() if k!="details"}
    validation_path = EVIDENCE / f"{ROUND}-probe-validation.json.gz"
    with gzip.GzipFile(filename=str(validation_path), mode="wb", mtime=0) as dest:
        dest.write(json.dumps(generalization, separators=(",", ":")).encode("utf-8"))
    cases=scan_records()+blind_records()
    published(ROUND,"GEMM 供数、行距与 K 深度的同分块对照",
              "9 个固定分块诊断与 2 个全新正式 KernelSpec。M103 同一策略从 9.991 µs 重算为 14.954 µs，真机本轮 20.992 µs。"
              "独立核改变全局读、shared 操作数、MMA 和行距；新增时间参数仅来自独立面板微探针。",[
              "K=1496 的历史同策略为 20.480 µs，本轮重复实测为 20.992 µs。去除真实 MMA 后的控制核为 21.504 µs，差值包含编译和流水线重排。SDK 的 L2/DRAM 事务不换算实际 DRAM 字节，inst_executed 读数为零，不作为指令总数。",
              "M103 的同策略复算由 9.991 改为 14.954 µs。真实 BSM 填满共享槽后，下一组装载要等这些槽读完；校准覆盖下的生产者为 8.497 µs，CTA 操作数读取为 4.464 µs。额外 cacheline 的探针需求约 4.076 µs，固定同一二进制和缓存状态后行距仅相差 0.256 µs。它仅作为独立需求，不强加在整核路径上。将其全部串行相加得到的 19.029 µs 已撤回。",
              "进行 K 扫描时，完整核保留 BF16 输出及独立精度核对。移除某级服务或复用全 CTA 地址的核仅用于诊断。",
              f"两种就绪节拍各用 4/8 wave 的独立试验计价。保留 {summary['holdout_count']} 个非标定布局比较额外行距代价，增量斜率绝对误差中位 {summary['holdout_median_absolute_delta_error_ns']:.2f} ns/面板，最大 {summary['holdout_max_absolute_delta_error_ns']:.2f} ns/面板。",
              "行距对照包括编译期行距、同一二进制的运行期行距，以及固定分配地址和受控缓存准备。最后两个案例使用上机前保存的完整求解器输入输出。"],cases)

if __name__=="__main__":
    main()
