"""Predict BF16 contractions and compare dependence-preserving overlap schedules."""
import argparse
import gzip
from hashlib import sha256
import json
from math import ceil
from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, timestamp
from c550_grouped_pipeline_98731 import panel_variant
from vllm_gemm_replay import lower_panels
from vllm_predict_contracts import predict

ROUND="gemm-overlap-98948"
EVIDENCE=ROOT/"build/operator_evidence"
SPANS=(1,2,4,8)
ORDERS=("serial","after_publish","after_read")


def path(kind):
    return EVIDENCE/f"{ROUND}-{kind}.json.gz"


def prepare():
    rows=[]
    for m,n,k,seed in ((103,1600,1496,98947),(157,1792,2432,98948),(87,1408,1184,98949)):
        contract=dict(code="def projection(x,weight):\n    return F.linear(x,weight)",
                      inputs=dict(x=dict(shape=[m,k],dtype="bf16"),weight=dict(shape=[n,k],dtype="bf16",role="weight")),
                      outputs=dict(shape=[m,n],dtype="bf16"),precision=dict(min_acc_dtype="fp32",atol=1e-5,rtol=.016))
        _,report=predict(("GEMM",contract,DEFAULT_PROFILE))
        cfg,_,_=lower_panels(report,(m,n,k))
        stage=report["selected"]["stages"][0]
        packed=stage["matrix_loop"]["shared_operand_issue"].get("selected_feed")=="lds128"
        ctas=ceil(m/32)*ceil(n/64)
        panels=ceil(k/256)
        controls={}
        for span in SPANS:
            segments=ceil(panels/span)
            controls[str(span)]=dict(tile=[32,64,256],waves_per_cta=4,grid=ctas,panels_per_cta=panels,
                 segment_count=segments,output_groups=2,shared_operand_bytes_per_cta=49152,
                 shared_exchange_scratch_bytes_per_cta=16384,
                 padded_depth=panels*256-k, mma_instructions=ctas*panels*128,
                 logical_minimum_operand_lds128=ctas*panels*48,
                 logical_exchange_lds128=ctas*segments*32,logical_exchange_sts128=ctas*segments*32,
                 panel_ready_and_retire_barriers_per_cta=2*panels,
                 exchange_phase_barriers_per_cta=4*segments,
                 independent_second_half_final_panel_mma_per_cta=64*segments)
        rows.append(dict(dims=[m,n,k],seed=seed,new_shape=m!=103,contract=contract,report=report,
                         selected_config=panel_variant(cfg,packed_k=packed),control_work=controls))
    with gzip.open(path("plans"),"wt") as f:
        json.dump(dict(created_utc=timestamp(),profile_sha256=sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(),
                       model_sha256=predictor_fingerprint(),spans=SPANS,orders=ORDERS,cases=rows),f,separators=(",",":"))
    print([(r["dims"],r["report"]["device_body_us"]) for r in rows])


def read(kind):
    with gzip.open(path(kind), "rt") as stream:
        return json.load(stream)


def comparison(metric, model, measured, unit, scope):
    return dict(metric=metric, model=model, measured=measured, unit=unit, scope=scope)


def measured_pair(metric, first, second, unit, scope, first_label, second_label):
    return dict(comparison(metric, first, second, unit, scope),
                model_label=first_label, measured_label=second_label)


def fixed_price(report):
    from forecast_row_tile_control import saved_strategy
    from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
    from perf_modeler.core.cost_estimator import evaluate_strategy_cost
    from perf_modeler.schemas.kernel_schema import KernelSpec
    from vllm_predict_contracts import load_profile

    spec = KernelSpec.from_dict(report["kernel_spec"])
    point = saved_strategy(report["selected"]["strategy"])
    dag = next(d for d in spec.candidate_dags if d.dag_id == point.dag_id)
    profile = load_profile(DEFAULT_PROFILE)
    _, _, _, occ = check_constraints_and_occupancy(spec, dag, point, profile)
    _, _, stages = evaluate_strategy_cost(spec, dag, point, occ, profile, independent_hardware_launches=True)
    stage, = stages
    return dict(body_us=round(stage.stage_total_us - stage.launch_sync_us, 3),
                matrix_loop=stage.matrix_loop, device_entry_exit=stage.implementation_math_service,
                mem_net_us=stage.mem_net_us, comp_net_us=stage.comp_net_us)


def instance(plan, measured, candidates, notes, details, stages):
    report, dims = plan["report"], plan["dims"]
    p = report["device_body_us"]
    runs = measured["profiles"]
    events = []
    for candidate in candidates:
        name = candidate["name"]
        candidate["absolute_model_error_us"] = round(abs(p-candidate["median_us"]),3) if name=="selected" else None
        if name in runs and name != "native":
            events.extend({**e, "lane_name": name} for e in runs[name]["representative"])
    details.update(P_us=p,N_us=runs["native"]["median_us"],C_us=runs["selected"]["median_us"],
                   selected_stage=report["selected"]["stages"][0],seed=plan["seed"])
    return dict(case_id="gemm-"+"x".join(map(str,dims)),op="BF16 线性投影",shapes=dims,dtype="bf16",
                contract=plan["contract"],kernel_spec=report["kernel_spec"],new_shape=plan.get("new_shape", True),
                search_settings=dict(profile=DEFAULT_PROFILE.name,max_candidates=2500,price_independent_launches=True),
                prediction=dict(predicted_us=p,policy=report["selected"]["strategy"],
                                events=[dict(name="事前所选策略",start_us=0,duration_us=p)]),
                actual=dict(events=runs["native"]["representative"], comparison_events=events,
                            samples_us=runs["native"]["samples_us"], details=details),
                stage_model_comparison=stages,
                strategy_evaluation=dict(selected="selected",implemented_as_selected=True,candidates=candidates,
                    scope="同一 BF16 输入输出，FP64 点积转 BF16 后逐元素比较，atol=1e-5、rtol=0.016。每份实现的数值适用范围和计时见明细。"),
                analysis=notes)


def published(round_id, title, summary, notes, cases):
    page=dict(round_id=round_id,device="C550 .110 GPU3",description=title,summary=summary,
              notes=notes,cases=cases,evidence=[str(f.relative_to(ROOT)) for f in sorted(EVIDENCE.glob(round_id+"-*"))])
    (ROOT/"build/operator_rounds"/(round_id+".json")).write_text(json.dumps(page,ensure_ascii=False,indent=2)+"\n")


def summarize():
    plans, capture, appendix = read("plans"), read("replay"), read("selected-replay")
    source=EVIDENCE/"gemm-native-feed-98931-native-isa.json.gz"
    library=json.load(gzip.open(source))
    isa,control_isa=read("isa"),read("selected-isa")
    cases=[]
    for plan,raw,supplement in zip(plans["cases"], capture["cases"],appendix["cases"], strict=True):
        r=plan["report"]
        runs=raw["profiles"]
        name=runs["native"]["representative"][0]["name"]
        symbol=next(k for k in library["bundles"][0]["kernels"] if k["symbol"]==name)
        phases=symbol["phases"]
        native_grid=runs["native"]["representative"][0]["details"]["grid"]
        g=native_grid[0]*native_grid[1]*4
        panel_count=ceil(plan["dims"][2]/256)
        def native_issued(op):
            return g*(phases["entry"]["op_counts"].get(op,0)
                      +(panel_count-1)*phases["loop"]["op_counts"].get(op,0)
                      +phases["drain_and_epilogue"]["op_counts"].get(op,0))
        scores=[]
        for tag,item in runs.items():
            correct=all(raw["numeric"][data][tag]["finite"] and raw["numeric"][data][tag]["outside_tolerance"]==0
                        for data in ("gaussian","integer"))
            scores.append(dict(name=tag,median_us=item["median_us"],correct=correct,
                               numeric_distributions=["gaussian","integer"]))
        extra={}
        for tag,item in supplement["profiles"].items():
            extra[tag]=dict(time_us=item["median_us"],pmu=item["counters"]["sdk_counts"],
                            numeric=supplement["numeric"][tag],changed=supplement["different_vs_selected"][tag])
            scores.append(dict(name="supplement-"+tag,median_us=item["median_us"],
                               correct=supplement["numeric"][tag]["outside_tolerance"]==0,
                               numeric_distributions=["gaussian"]))
        selected=r["selected"]["stages"][0]["matrix_loop"]
        static_feed=selected["shared_operand_issue"]
        feed=static_feed["feed_candidates"][static_feed["selected_feed"]]
        counters={key:runs[key]["counters"]["sdk_counts"] for key in runs}
        stages=[
          comparison("原生：共享操作数请求",native_issued("lds_b128"),counters["native"]["shared_load_transactions"],
                     "wave 指令","按同名库符号的入口、K256循环和尾段推导；MCPTI 两次中位"),
          comparison("原生：全局操作数请求",native_issued("ldg_b128_register"),counters["native"]["global_load_requests"],
                     "wave 指令","跨 K 的 LDG128 经寄存器转 STS128，相同符号及 PC 区间见证据"),
          comparison("所选：shared → MMA",feed["wave_reads"],counters["selected"]["shared_load_transactions"],
                     "wave 指令",static_feed["selected_feed"]),
          comparison("所选：由各 wave 写回 BF16",selected["global_output_store_issue"]["outputs"][0]["scalar_requests"]["2"],
                     counters["selected"]["global_store_requests"],"wave 指令","实际所选程序为 scalar 写回"),
          measured_pair("打包写回",extra["selected_scalar"]["pmu"]["global_store_requests"],
                     extra["selected_packed"]["pmu"]["global_store_requests"],"wave 指令","同分块的 MCPTI 对照，打包路径新增两条 wave shuffle","标量实测","打包实测"),
          measured_pair("所选：组内换成逐次等待",extra["selected_scalar"]["time_us"],extra["wait_between"]["time_us"],
                     "µs","同输入、读地址与共享空间，仅增加 arrive 依赖","组就绪实测","逐面板等待实测"),
          measured_pair("所选：改为滚动预取",extra["selected_scalar"]["time_us"],extra["rolling_scalar"]["time_us"],
                     "µs","同输入、分块、共享空间与 scalar 输出，改变下一面板何时开始装载","分组预取实测","滚动预取实测"),
        ]
        for span in SPANS:
            serial=raw["clock"][f"{span}-serial"]
            interleaved=raw["clock"][f"{span}-after_read"]
            planned=plan["control_work"][str(span)]
            stages.append(comparison(f"每 {span} 面板交换：shared 读",
                planned["logical_minimum_operand_lds128"]+planned["logical_exchange_lds128"],
                counters[f"{span}-serial"]["shared_load_transactions"],"wave 指令","完整控制核中操作数与 FP32 部分和读的总和"))
            stages.append(measured_pair(f"每 {span} 面板交换：A 读回后插入另一列组 MMA",
                serial["whole_exchange_and_last_mma"]["p50"],interleaved["whole_exchange_and_last_mma"]["p50"],
                "同一 wave 时钟周期","同一段代码的插桩时间；未插桩完整核耗时另列","串行实测","交错实测"))
        m,n,k=plan["dims"]
        same=all(not n for values in raw["paired_numerical"].values() for n in values.values())
        details=dict(native_symbol=name,native_symbol_sha256=symbol["sha256"],native_decoded_phases=phases,
                     native_verification=symbol["verified"],native_isa_archive=str(source.relative_to(ROOT)),
                     selected_cross_wave_exchanges=0, numeric=raw["numeric"],same_input_order_bitwise=same,
                     registered_control_work=plan["control_work"],selected_schedule_controls=extra,
                     clock_cycles=raw["clock"],counters=counters,original_strategy_repriced_after_measurement=fixed_price(r),
                     source_isa_matches={key:sum(v["matching_bytes"] for v in obj["functions"].values())
                                         for key,obj in (("primary",isa),("supplement",control_isa))},
                     codegen_note="原所选为输出分 wave。分 K、存 FP32、CTA 屏障为诊断核独有。时钟分布来自插桩版本；Kineto 耗时来自独立未插桩版本。")
        if not plan["new_shape"]:
            details["previous_same_seed"]=dict(P_us=7.549,N_us=13.824,C_us=19.968,source="gemm-accumulation-98947")
        notes=(f"同图事前 {r['device_body_us']:.3f} µs，原生 {runs['native']['median_us']:.3f} µs，"
               f"所选 {runs['selected']['median_us']:.3f} µs。改用滚动预取实测 {extra['rolling_scalar']['time_us']:.3f} µs。"
               f"原生及所选在高斯输入分别有 {raw['numeric']['gaussian']['native']['outside_tolerance']}、"
               f"{raw['numeric']['gaussian']['selected']['outside_tolerance']} 个元素超差。")
        cases.append(instance(plan,raw,scores,notes,details,stages))
    published(ROUND,"GEMM 面板装载、跨 wave 归约与可重叠工作",
              "三个真实投影以相同输入对比原生、所选及十二个部分和控制；另以完全相同的所选分块隔离写回与预取。",[
              "三个原生调用均命中同一 64×32×256、256线程库符号。主试验27份及补充试验15份自写设备符号的整段二进制与反汇编重组一致。",
              "同一部分和经过 MMA、写 shared、CTA 可见性、读回及 FP32 相加。控制核仅将另一半输出列组的 MMA 插入空隙。每 1/2/4/8 个面板交换，三种顺序的输出逐位相同。真实消耗受寄存器分配及指令调度影响。",
              "模型中四类资源已有独立探针，组内成本过去遗漏消费阶段占用相同 bank 的约束。更新保留一组最后一条尚可在途的 MMA，加入组内依赖；滚动预取保留并行窗口。新机制的盲测另见 98953。"],cases)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("prepare","summarize"))
    op=parser.parse_args().operation
    {"prepare":prepare,"summarize":summarize}[op]()
