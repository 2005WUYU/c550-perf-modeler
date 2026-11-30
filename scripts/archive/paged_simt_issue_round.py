"""Test source contracts against flat and hierarchical FP32 softmax on one C550."""
from paged_pv_layout_round import predict
from paged_residency_round import EVIDENCE, ROOT, read_json, write_json
import argparse

ROUND = "paged-simt-issue-98963"
FRESH = ((173, 4, 1, 32, 16), (431, 18, 3, 128, 32), (719, 12, 6, 64, 64))


MODES = (("native","原生路径"),("chosen","所选完整核"),("flat","相同平铺实作"),
         ("flat_static","平铺静态完整核"),("two_groups","2 组局部 softmax 合并"),
         ("four_groups","4 组局部 softmax 合并"),("eight_groups","8 组局部 softmax 合并"),
         *((f"flat_w{i}",f"平铺 · {i} wave/CTA") for i in (1,2,4,8)),
         ("full_value","整条 V"),("two_panels","两个 K 面板"),("mma","三分量 MMA"),
         ("given_max","外给行最大"),("given_max_den","外给行最大与分母"))


def build_case(row, before, report, anchors, phase, fresh, layout=None, wide=None, wave_prices=None):
    from vllm_decode_attention import add_measurements
    from vllm_campaign_report import predicted_timeline
    length = row["tiles"][0][2]
    details = {"输入 SHA256":row["input_sha256"],"设备 UUID":row["uuid"],"torch":row["torch_version"],
               "精度":"独立 CPU FP32 参考舍入 BF16 后逐元素比较，rtol=0.016、atol=1e-5。",
               "单层阶段控制":"外给行最大、分母的版本从独立 CPU FP32 参考准备常量，同时保留随机页、QK 和 PV；控制需要额外输入。"}
    events = add_measurements(row, MODES, details)
    candidates = []
    seen = set()
    is_simt = report["selected"]["dag"]=="paged_online_simt"
    for name,label in MODES:
        result = row[name]
        if "error" in result:
            continue
        compile = result.get("compiled",{})
        details[label]["编译资源"] = compile
        details[label]["设备样本 µs"] = [round(sum(e["duration_us"] for e in g),3) for g in result["activities"]]
        digest = compile.get("llir_sha256",name)
        if name.startswith("given_") or digest in seen or (name=="flat" and is_simt):
            continue
        seen.add(digest)
        candidate = {"name":name,"median_us":result["us"],"correct":result["within_default"]}
        if name!="native":
            candidate["family"] = "MMA" if name=="mma" or (name=="chosen" and not is_simt) else "SIMT"
        candidates.append(candidate)
    best = min((c for c in candidates if c["correct"]),key=lambda c:c["median_us"])
    pred = report["device_body_us"]
    ledger = report["paged_kv"]["routes"]["paged_online_simt"]["issued"]["direct_simt_service"]
    details["资源定价"] = {"普通全局读服务 µs":ledger["wave_read_issue_us"],
                        "BF16 读、扩展与 FP32 FMA 联合服务 µs":ledger["streamed_bf16_fma_us"],
                        "各读宽账本":ledger["streamed_bf16_fma_by_lane_bytes"],
                        "全内存服务 µs":report["selected"]["stages"][0]["mem_net_us"]}
    details["8 wave 独立集体归约微探针"] = anchors
    details["事前模型阶段"] = phase
    details["实测设备"] = (".110 C550 物理 GPU1 / 0000:3a:00.0" if phase=="wave"
                        else ".110 C550 物理 GPU2 / 0000:4d:00.0")
    details["镜像"] = "e3eb1ca401c6"
    if not fresh:
        details["复访范围"] = "复用原算子契约。各批的随机输入或页表可能变化，数据相等以 SHA256 为准；完整策略排名仅比较同批同输入。"

    details["有限读链"] = ledger.get("finite_operand_chain")
    details["可选路线及其计价"] = report["paged_kv"]["routes"]
    details["定价解释"] = ("联合管线增量基于同卡独立微探针的最佳可实现吞吐；已经由分级内存服务覆盖的部分只计一次。"
                       "全块归约微探针采用共享缓冲区；波内与跨波结果可重叠，未把独立归约时间累加成完整算子的额外底噪。")
    comparisons = [
        {"metric":"事前选择的完整核","model":pred,"measured":row["chosen"]["us"],"unit":"µs",
         "scope":"11 组交错计时，每种方法前运行相同完整核。"},
        {"metric":"全局读指令","model":ledger["minimum_wave_reads"],
         "measured":row["chosen"]["pmu"]["sdk_counts"]["global_load_requests"],"unit":"wave 请求",
         "scope":"理想连续向量所有权估计；实测为完整选中实现。"}]
    for a,b,title in (("flat_static","given_max","外部提供逐行最大"),
                      ("given_max","given_max_den","继续提供归一化分母"),
                      ("flat_static","four_groups","全局归约与分组后归并")):
        if "error" in row[a] or "error" in row[b]: continue
        comparisons.append({"metric":title,"model":row[a]["us"],"measured":row[b]["us"],"unit":"µs",
             "model_label":dict(MODES)[a],"measured_label":dict(MODES)[b],
             "scope":"同一输入、页表和输出几何。独立编译可能改变布局、发射顺序与寄存器配置，时间差是整核干预结果。"})
    if layout:
        assert row["input_sha256"] == layout["input_sha256"]
        for mode in ("separate", "head_major", "head_major_direct"):
            result = layout[mode]
            comparisons.append({"metric":"物理布局 · "+mode, "model":layout["original"]["us"],
                  "measured":result["us"], "unit":"µs", "model_label":"随机页池参考实测",
                  "measured_label":"改布局实测", "scope":"等逻辑输入、同 FP32 参考；事先准备另一物理缓冲，准备成本未计。"})
        details["布局干预"] = {m:{"内核 µs":layout[m]["us"],"通过精度":layout[m]["within_default"]}
                                for m in ("original","separate","head_major","head_major_direct")}
    if wide:
        assert row["input_sha256"] == wide["input_sha256"]
        for name, result in wide.items():
            if name == "wide_cta" and result.get("us") is not None:
                comparisons.append({"metric":"相同程序改变 CTA 线程数", "model":wide["chosen"]["us"],
                       "measured":result["us"], "unit":"µs", "model_label":"所选实测",
                       "measured_label":"16 wave/CTA 实测", "scope":"单独交错复测，同批内比较。"})
    wave_rows = {}
    for waves in (1, 2, 4, 8):
        result = row[f"flat_w{waves}"]
        if "us" in result:
            compiled = result["compiled"]
            counters = result["pmu"]["sdk_counts"]
            wave_rows[waves] = {"核 µs":result["us"],"全局读请求":counters["global_load_requests"],
                                "共享读事务":counters["shared_load_transactions"],
                                "DRAM 读事务":counters["dram_read_transactions"],
                                "每线程寄存器":compiled["n_regs"],"溢出量（编译器）":compiled["n_spills"],
                                "精度逐元素通过":result["within_default"]}
    details["仅改 wave 数时的完整实作"] = wave_rows
    if wave_prices:
        details["同分块不同线程的事前核体价格"] = wave_prices
        for count, predicted in wave_prices.items():
            method = row[f"flat_w{predicted['waves_per_cta']}"]
            if "device_body_us" in predicted and "us" in method:
                comparisons.append({"metric":f"{count} 线程/CTA、所选 K/V 分块", "model":predicted["device_body_us"],
                                    "measured":method["us"], "unit":"µs", "scope":"逐项比较同一分块。完整搜索还允许各线程数自己选择分块。"})

    details["绝对差的参照"] = "P 与所选完整实作 C 的差衡量该策略的耗时复现；同精度最快实作给出已实现时间。全局硬件最优时间尚无独立实测值。"
    details["可实现性边界"] = ("编译器给这份实作分配的寄存器和整核请求，能说明软件降低的代价；"
                           "要约束硬件最优耗时，还需证明其他合法线程映射也必须发出这些请求。")
    native = row["native"]
    details["原生调用范围"] = ("flash_attn_with_kvcache 返回临时输出，随后复制到所给输出。"
                             "N 汇总该调用全部设备活动，各核和复制可在轨迹上单独查看。")
    details["原生分项（首个实测样本）"] = [{"设备事件":e["name"], "µs":e["duration_us"]}
                                      for e in native["activities"][0]]
    details["逐算子误差"] = {"事前 P µs":pred,"所选实作 C µs":row["chosen"]["us"],
        "原生 N µs":native.get("us"),"C - P µs":round(row["chosen"]["us"]-pred,3),
        "N - P µs":round(native["us"]-pred,3) if "us" in native else None,
        "N 越界元素":native.get("outside_bf16_default"),"元素总数":row["output_elements"],
        "同精度最快及实测":[best["name"],best["median_us"]]}
    contract=report["contract"]
    case_id = f"kv_{length}" if phase == "initial" else f"{phase}_kv_{length}"
    return {"case_id":case_id,"op":"paged_gqa_decode","dtype":"bf16","new_shape":fresh,
            "contract":contract,"kernel_spec":report["kernel_spec"],
            "shapes":{name:v["shape"] for name,v in contract["inputs"].items()},
            "search_settings":{"profile":"c550_operator_profile.json","max_candidates":2500,"price_independent_launches":True},
            "prediction":{"predicted_us":pred,"policy":report["selected"]["strategy"],"events":predicted_timeline(report,pred,"分页注意力")},
            "actual":{"events":[e for e in events if e["lane_name"]=="原生路径"],
                      "comparison_events":[e for e in events if e["lane_name"]!="原生路径"],"details":details},
            "stage_model_comparison":comparisons,
            "strategy_evaluation":{"selected":"chosen","implemented_as_selected":True,"candidates":candidates,
               "scope":"使用真实 Q、页池、页表的完整算子，同一前序预热；外给中间量两项仅作因果对照。按 LLVM 摘要去除相同编译产物。"},
            "analysis":f"原预测 {before['device_body_us']:.3f}，新预测 {pred:.3f}，所选实作 {row['chosen']['us']:.3f} µs。"
                       f"绝对差 {abs(pred-row['chosen']['us']):.3f} µs，同精度最佳 {best['name']} {best['median_us']:.3f} µs。"}


def publish():
    from statistics import median
    layout_by_length = {r["tiles"][0][2]:r for r in read_json(EVIDENCE/f"{ROUND}-layout.json.gz")}
    wide_by_length = {r["tiles"][0][2]:r for r in read_json(EVIDENCE/f"{ROUND}-wide.json.gz")}
    primitives=read_json(EVIDENCE/f"{ROUND}-collective.json.gz")["cases"]
    anchor = next(r for r in primitives if r["waves"]==8 and r["grid"]==104)
    times={key:median(sum(e["duration_us"] for e in call) for call in groups) for key,groups in anchor["calls"].items()}
    recurrence=times["local_35"]-times["local_3"]
    anchors={key:round((times[key+"_35"]-times[key+"_3"]-recurrence)/32,3) for key in ("wave_max","wave_sum","block_max","block_sum")}
    cases, batches = [], []
    prices_path = EVIDENCE/f"{ROUND}-wave-prices.json"
    prices = read_json(prices_path)["by_threads"] if prices_path.is_file() else {}
    phases = ["initial", "extension", "final"]
    if (EVIDENCE/f"{ROUND}-wave-physical.json.gz").is_file():
        phases.append("wave")
    for phase in phases:
        prefix = "" if phase == "initial" else phase + "-"
        current, observed = (read_json(EVIDENCE/f"{ROUND}-{prefix}{part}.json.gz")
                             for part in ("after","physical"))
        prior = current if phase=="wave" else read_json(EVIDENCE/f"{ROUND}-{prefix}before.json.gz")
        group = []
        for row in observed:
            n = row["tiles"][0][2]
            group.append(build_case(row, prior["forecasts"][str(n)], current["forecasts"][str(n)],
                                    anchors, phase, n in current["unseen_lengths"],
                                    layout_by_length.get(n) if phase == "initial" else None,
                                    wide_by_length.get(n) if phase == "initial" else None,
                                    prices.get(str(n)) if phase=="wave" else None))
            if phase=="wave":
                facts = group[-1]["actual"]["details"]["逐算子误差"]
                best_name,best_us = facts["同精度最快及实测"]
                group[-1]["analysis"] = (f"单 wave 已参加源契约全空间搜索。事前 {facts['事前 P µs']:.3f} µs，"
                                        f"所选完整实作 {facts['所选实作 C µs']:.3f} µs。"
                                        f"同精度最快 {best_name} {best_us:.3f} µs。")
        batches.append({"phase":phase, "prediction_completed_at":current["completed"],
                        "source_model_sha256":current["model_sha256"],
                        "unseen_lengths":current["unseen_lengths"], "cases":[c["case_id"] for c in group]})
        cases.extend(group)
    sources = {title:str((EVIDENCE/f"{ROUND}-{file}").relative_to(ROOT)) for title,file in (
        ("修正前事前预测","before.json.gz"),("修正后事前预测","after.json.gz"),("原 503 独立复测","revisit.json.gz"),
        ("跨 wave 归约原始设备活动","collective.json.gz"),("同 wave 混合发射微探针","streamed.json.gz"),
        ("微探针设备 LLVM","streamed.ll.gz"),("Kineto 和 MCPTI","physical.json.gz"),("远端清理","cleanup.json"))}
    sources.update({"混合发射代码":"scripts/c550_streamed_fma.cu","独立归约代码":"scripts/c550_cta_collective.cu",
                    "同精度分组与归约控制":"scripts/c550_paged_collective.py","复算和归档":"scripts/paged_simt_issue_round.py"})
    artifacts = ("chain", "sparse", "hot", "entry", "geometry", "static", "train", "layout", "wide",
                 "extension-before", "extension-after", "extension-physical",
                 "final-before", "final-after", "final-physical")
    sources.update({name:str((EVIDENCE/f"{ROUND}-{name}.json.gz").relative_to(ROOT)) for name in artifacts})
    sources.update({"两组有限读链微探针":"scripts/c550_short_operand_chain.cu",
                    "仅变更几何取值的微探针":"scripts/c550_short_chain_entry.cu",
                    "序列分段与状态衔接微探针":"scripts/c550_short_panel_train.cu",
                    "短操作数查表与插值":"perf_modeler/core/operand_chain.py"})
    if "wave" in phases:
        for name in ("wave-after.json.gz","wave-physical.json.gz","wave-prices.json"):
            sources[name]=str((EVIDENCE/f"{ROUND}-{name}").relative_to(ROOT))
    findings = summarize_controls()
    for batch in batches:
        fresh=[c for c in cases if c["case_id"] in batch["cases"] and c["new_shape"]]
        batch["fresh_selected_correct"]=sum(c["actual"]["details"]["所选完整核"]["within_default"] for c in fresh)
        batch["fresh_top1"]=sum(c["actual"]["details"]["逐算子误差"]["同精度最快及实测"][0]=="chosen" for c in fresh)
        batch["fresh_absolute_gaps_us"]=[abs(c["actual"]["details"]["逐算子误差"]["C - P µs"]) for c in fresh]
    write_json(ROOT/"build/operator_rounds"/f"{ROUND}.json",{
        "round_id":ROUND,"device":"MetaX C550 · .110 GPU2，单 wave 开放后的最后一批在 GPU1",
        "description":"各批逐项保留了事前预测。由 BF16 读计算联合发射进入短操作数序列服务，再修正分页切分丢失后续工作及动态块几何的额外读取。",
        "service_evidence":sources, "cohorts":batches, "mechanism_controls":findings,"cases":cases})


def summarize_controls():
    """Retain paired raw-program timings; each independent timing includes its own launch."""
    from statistics import median
    def mid(calls):
        return round(median(sum(e["duration_us"] for e in events) for events in calls),3)
    geometry = read_json(EVIDENCE/f"{ROUND}-geometry.json.gz")
    fixed = read_json(EVIDENCE/f"{ROUND}-static.json.gz")
    train = read_json(EVIDENCE/f"{ROUND}-train.json.gz")
    return {
        "写相同地址的几何计算": [{"grid":r["grid"], "waves":r["waves"],
            **{k:mid(r["calls"][k]) for k in ("empty","wave_store","constant_wave_pitch")}}
            for r in geometry],
        "固定几何独立 A→B 单核 µs": [{"grid":r["grid"], "waves":r["waves"],
            **{k:median(r["device_samples_us"][k]) for k in
               ("0,0,linear","8,2,linear","8,2,indexed","8,2,linked","8,2,cached","8,2,cached_preloaded")}}
            for r in fixed["cases"]],
        "固定总读量改变串行段数": [{"grid":r["grid"], "waves":r["waves"],
            "A,B,段数对应的整核 µs":{k:mid(v) for k,v in r["calls"].items()}} for r in train],
        "适用范围": "微探针使用热向量、页索引、FP32 累加，逐段先取 A，再以其值计算权重并消费 B。"
                    "几何寄存器获取、改变数据布局、外给 softmax 最大与和的影响均有独立对照。"
                    "等总工作从 1 段改为 4 段的 24 种条件，整核增加 0.768–1.536 µs。分段也改变循环与局部状态，"
                    "无法把差值直接移作通用每面板常数。实际 QK/PV lane 所有权、跨 wave 归约与寄存器排程尚未完全由这些物理量解释。"
                    "以同一输入、同一精度、同批计时的完整实作单独判断和原始时间的绝对差。"
    }



def install_short_probe(source):
    """Add the fastest measured legal indexed schedule at each probe coordinate."""
    import hashlib
    import json
    from statistics import median
    from source_operator_round import DEFAULT_PROFILE
    path=EVIDENCE/f"{ROUND}-{source}.json.gz"
    data=read_json(path)
    grids=sorted({row["grid"] for row in data["cases"]})
    waves=sorted({row["waves"] for row in data["cases"]})
    a_axis=[0,2,8,24]
    b_axis=[0,2,6]
    samples={(row["grid"],row["waves"]):row["device_samples_us"] for row in data["cases"]}
    modes=("linked","preloaded","cached","cached_preloaded")
    def measured(grid,wave,a,b):
        values=samples[grid,wave]
        base=median(values["0,0,linear"])
        fastest=min(median(values[f"{a},{b},{mode}"]) for mode in modes)
        # Zero work is exactly the baseline by definition. Negative timing
        # deltas at short extents are measurement resolution.
        return 0 if a==b==0 else round(max(0,fastest-base),6)
    table={"source":str(path.relative_to(ROOT)),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
           "lane_bytes":16,"grid":grids,"waves":waves,"first_reads":a_axis,"second_reads":b_axis,
           "compile_time_block_geometry":source=="static",
           "scope":"One sparse wave output. Hot 16B BF16 LDG -> FP32 contraction -> nonlinear register weight "
                   "-> second FP32 contraction. Fastest of normal or prefetched B, with repeated global "
                   "or CTA-cached dynamic page IDs; same-grid zero-work wave sink subtracted; same program primed before every measured launch.",
           "incremental_us":[[[[measured(g,w,a,b) for b in b_axis] for a in a_axis] for w in waves] for g in grids]}
    profile=DEFAULT_PROFILE.read_text()
    record=json.dumps(table,indent=2).replace("\n","\n      ")
    marker='      "streamed_bf16_fma": {'
    if '"short_indexed_operand_chain":' in profile:
        current=json.loads(profile)["compute"]["matrix_load_issue"]["short_indexed_operand_chain"]
        old=json.dumps(current,indent=2).replace("\n","\n      ")
        DEFAULT_PROFILE.write_text(profile.replace('      "short_indexed_operand_chain": '+old,
                                                   '      "short_indexed_operand_chain": '+record,1))
    else:
        DEFAULT_PROFILE.write_text(profile.replace(marker,'      "short_indexed_operand_chain": '+record+',\n'+marker,1))


EXTENSION = ((241,6,2,32,32),(547,24,4,128,16),(827,8,2,64,32))
FINAL = ((263,10,2,32,32),(659,14,2,128,16))
WAVE = ((191,8,2,32,32),(877,12,2,128,64))


def predict_wave_controls():
    predict("after",ROUND+"-wave",WAVE,ROUND+"-final-after",263)
    record_wave_prices()


def record_wave_prices():
    from dataclasses import replace
    from forecast_row_tile_control import saved_strategy
    from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
    from perf_modeler.core.cost_estimator import evaluate_strategy_cost
    from perf_modeler.schemas.kernel_schema import KernelSpec
    from source_operator_round import DEFAULT_PROFILE, HardwareProfile, timestamp
    report=read_json(EVIDENCE/f"{ROUND}-wave-after.json.gz")
    profile=HardwareProfile.load_json(str(DEFAULT_PROFILE))
    results={}
    for n,record in report["forecasts"].items():
        spec=KernelSpec.from_dict(record["kernel_spec"])
        dag=next(d for d in spec.candidate_dags if d.dag_id=="paged_online_simt")
        selected=saved_strategy(record["paged_kv"]["routes"][dag.dag_id]["strategy"])
        results[n]={}
        for threads in dag.block_threads_candidates:
            point=replace(selected, block_threads=threads)
            ok,_,reason,occ=check_constraints_and_occupancy(spec,dag,point,profile)
            if not ok:
                results[n][threads]={"constraint":reason,"waves_per_cta":threads//profile.quota.wave_size}
                continue
            _,_,stages=evaluate_strategy_cost(spec,dag,point,occ,profile,independent_hardware_launches=True)
            stage,=stages
            results[n][threads]={"device_body_us":round(stage.stage_total_us-stage.launch_sync_us,3),
                                 "waves_per_cta":threads//profile.quota.wave_size,
                                 "tile_sizes":point.tile_sizes}
    write_json(EVIDENCE/f"{ROUND}-wave-prices.json",{"completed":timestamp(),"by_threads":results})



if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("before","after","install-short-probe","install-static-probe","extension-before","extension-after","final-before","final-after","wave-after","publish"))
    phase=parser.parse_args().phase
    if phase=="publish":
        publish()
    elif phase in ("install-short-probe", "install-static-probe"):
        install_short_probe("static" if phase=="install-static-probe" else "hot")
    elif phase=="wave-after":
        predict_wave_controls()
    elif phase.startswith("final-"):
        predict(phase.split("-")[-1],ROUND+"-final",FINAL,ROUND+"-extension-after",241)
    elif phase.startswith("extension-"):
        predict(phase.split("-")[-1],ROUND+"-extension",EXTENSION,ROUND+"-after",173)
    else:
        predict(phase,ROUND,FRESH,"paged-operand-owners-98960-after",503)
