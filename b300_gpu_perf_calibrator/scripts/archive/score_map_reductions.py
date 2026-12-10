"""Score prospectively chosen row ownership against its compiled kernel and hardware counters."""
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import json
import re
from statistics import mean, median
import tarfile

from c550_map_reduce_capture import binding, row_program
from score_diverse_operator_round import error_pct, score
from source_operator_round import fingerprint, read_json, write_json

ROUND = "map-reduce-98732"


def lowered_functions(archive):
    with tarfile.open(archive) as tf:
        ir = tf.extractfile("diverse-tiles.ll").read().decode()
    found = {}
    for name, body in re.findall(r"(?ms)^define [^\n]*?@([^ (]+)\([^\n]*?\) [^\n]*?\{\n(.*?)\n\}",ir):
        entry = re.search(r"mapped_row_reduceI\d+Program(\d+)L",name)
        if not entry:
            continue
        loads=Counter(re.findall(r"\bload volatile (<\d+ x float>|float|i\d+|<\d+ x i\d+>),",body))
        found[int(entry[1])] = {
            "symbol":name,"volatile_load_sites_by_llvm_type":dict(loads),
            "llvm_alloca_sites":len(re.findall(r"= alloca ",body)),
            "shuffle_sites":len(re.findall(r"call[^\n]*?@llvm\.mxc\.bsm\.bpermute",body)),
            "cta_barrier_sites":len(re.findall(r"call[^\n]*?@llvm\.mxc\.barrier",body)),
            "fp32_add_sites":len(re.findall(r"= fadd ",body)),"fp32_mul_sites":len(re.findall(r"= fmul ",body)),
            "contracted_fma_sites":len(re.findall(r"call[^\n]*?@llvm\.(?:fmuladd|fma)\.",body)),
            "scope":"目标 LLVM 中的静态位置。执行次数由循环和掩码决定，同一闭包另采硬件事件。"}
    return found


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",type=Path,default=Path("build/operator_evidence"))
    parser.add_argument("--round-id",default=ROUND)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    evidence=args.evidence
    def artifact(suffix):return evidence/(args.round_id+"-"+suffix)
    output=args.out or Path("build/operator_rounds")/(args.round_id+".json")
    archive=artifact("compiler.tgz")
    paths=[artifact(x+".json") for x in ("manifest","plans","before","after")]
    raw=artifact("raw.json.gz")
    pool=artifact("pool.json.gz")
    old_pool_path=artifact("before-pool.json.gz")
    old_pool={c["case_id"]:{json.dumps(p["strategy"],sort_keys=True):p["device_body_us"] for p in c["ranked"]}
              for c in read_json(old_pool_path)} if old_pool_path.is_file() else {}
    report=score(*paths,raw,args.round_id,pool=pool,compiler_archive=archive)
    plans,before=map(read_json,paths[1:3])
    contracts=read_json(paths[0])["cases"]
    definitions=[]
    for contract,item in zip(contracts,plans["cases"],strict=True):
        for plan in item["implementations"].values():
            definition,_=binding(len(definitions),contract,plan)
            definitions.append(definition)
    with tarfile.open(archive) as tf:
        source=tf.extractfile(next(m for m in tf if Path(m.name).name=="operator_map_reduce.cu")).read()
        bindings=tf.extractfile("map_reduce_bindings.inc").read()
    if bindings!="".join(definitions).encode() or fingerprint(source)!=read_json(raw)["compiler"]["other_tiles"]["source_sha256"]:
        raise ValueError("Archived compilation source or bindings differ from the timed kernels")
    report["compiled_source_provenance"].update(signed_native_bindings=len(definitions),bindings_sha256=fingerprint(bindings))
    compiled=lowered_functions(archive)
    observed={c["case_id"]:c for c in report["cases"]}
    native_index=0
    pairs=[]
    for item,old,rank in zip(plans["cases"],before["cases"],report["rank_results"],strict=True):
        case_id=item["case_id"]
        previous=item["previous_physical_implementation"]
        per_variant={}
        for name,plan in item["implementations"].items():
            case=observed[case_id+"-"+name]
            physical=row_program(plan)
            actual=case["actual"]
            counts=actual["details"]["counters"]
            width=physical["vector_elements"]
            waves_per_row=physical.get("waves_per_row",1)
            details={"waves_per_row":waves_per_row,"rows_per_cta":physical["rows_per_cta"],"grid":physical["grid_blocks"],
                     "vector_elements":width,"map_depth":physical["map_dependency_levels"],
                     "estimated_reads":physical["wave_load_requests"],"measured_reads":counts.get("global_load_requests"),
                     "estimated_shuffle_steps_per_row":physical["shuffle_steps_per_row"],
                     "measured_inst_executed":counts.get("inst_executed"),"median_us":median(actual["samples_us"]),
                     "predicted_us":plan["device_body_us"],"target_llvm":compiled.get(native_index),
                     "precision":{k:v for k,v in actual["details"].items() if k.startswith("vs_")},
                     "same_input_pairs":len(actual["samples_us"])}
            if "previous_stage_service_us" in physical:
                generic=physical["previous_stage_service_us"]
                native=physical["in_kernel_service_us"]
                envelope=physical["empty_kernel_body_us"]
                details["inclusive_resource_account"]={
                    "generic_stage_estimate_us":generic,"mapped_row_service_us":native,
                    "single_envelope_us":envelope,"resource_max_plus_envelope_us":max(generic,native)+envelope,
                    "mapped_service_plus_envelope_us":native+envelope,
                    "mapped_components_us":{k:physical[k] for k in (
                        "issue_service_us","compute_service_us","memory_service_us","dependent_path_us")}}
                if physical.get("joint_register_stream"):
                    details["inclusive_resource_account"]["applied"]="mapped_service_plus_envelope_us"
                elif physical["grid_blocks"]==1 and generic>native:
                    case["analysis"]+=(f" 单 CTA 的原阶段资源估计 {generic:.3f} µs，"
                                       f"同行映射计算的服务 {native:.3f} µs，空核 {envelope:.3f} µs。"
                                       "公开排序取两套重叠资源估计的较大值，保留了较慢的分阶段估计。")
            if case_id in old_pool:
                earlier=old_pool[case_id].get(json.dumps(plan["strategy"],sort_keys=True))
                event=actual["events"][0]["details"]
                details["same_schedule_before_after"]={
                    "original_body_us":earlier,"revised_body_us":plan["device_body_us"],
                    "observed_body_us":details["median_us"],"estimated_live_registers":plan["occupancy"]["live_registers_per_thread"],
                    "estimated_spill_bytes_per_thread":plan["occupancy"]["spill_bytes_per_thread"],
                    "measured_registers_per_thread":event.get("registers per thread"),
                    "measured_shared_bytes_per_block":event.get("shared memory")}
                if physical.get("joint_register_stream") and earlier is not None:
                    case["analysis"]+=(f" 同一分块旧预测 {earlier:.3f} µs，新预测 {plan['device_body_us']:.3f} µs。"
                                       f"每 lane 只保留当前输入包、中间标量和累加器；"
                                       f"活动记录每线程 {event.get('registers per thread')} 个寄存器，每 CTA {event.get('shared memory')} B 共享内存。")
            native_index+=1
            actual["details"]["mapped_row_validation"]=details
            case["analysis"]+=f" 每行 {waves_per_row} 个 wave，{physical['map_dependency_levels']} 层逐元素算术。"
            per_variant[name]=details
            pairs.append((details["estimated_reads"],details["measured_reads"]))
        old_body=old["report"]["device_body_us"]
        original=per_variant[previous]["median_us"]
        rank["old_selection"]={"implementation":previous,"predicted_body_us":old_body,"measured_body_us":original,
                               "body_error_pct":error_pct(old_body,original),
                               "rank":1+sum(per_variant[n]["median_us"]<original for n in rank["within_tolerance"]),
                               "compared_candidates":len(rank["within_tolerance"])}
        rank["matched_implementations"]=per_variant
        fixed=per_variant[previous]
        rank["old_schedule_repriced"]={
            "previous_body_us":old_body,"current_body_us":fixed["predicted_us"],"same_measured_body_us":original,
            "current_body_error_pct":error_pct(fixed["predicted_us"],original)}
        if "selected" not in rank["fastest_observed_candidates"]:
            faster=rank["fastest_observed_candidates"][0]
            a,b=per_variant["selected"],per_variant[faster]
            observed[case_id+"-selected"]["analysis"]+=(
                f" 同场 {faster} 以 {b['waves_per_row']} wave/行实测 {b['median_us']:.3f} µs，"
                f"两核分别发出 {a['measured_reads']}/{b['measured_reads']} 次全局读取；"
                f"实际网格为 {a['grid']}/{b['grid']} CTA，执行指令 {a['measured_inst_executed']}/{b['measured_inst_executed']}。"
                "这些同时变化的数据允许定位行分配差异，单靠读请求总数不能解释排序。")
    counts={"total":len(pairs),"exact":sum(a==b for a,b in pairs)}
    for name in ("old_selection","new_selection"):
        errors=[r[name]["body_error_pct"] for r in report["rank_results"]]
        report["selection_body_errors"][name]={"cases":len(errors),"mape_pct":mean(map(abs,errors))}
    report["selection_body_errors"]["old_schedule_current_pricing"]={
        "cases":len(plans["cases"]),"mape_pct":mean(abs(r["old_schedule_repriced"]["current_body_error_pct"])
                                                  for r in report["rank_results"])}
    elapsed=(datetime.fromisoformat(report["captured_at"])-datetime.fromisoformat(plans["controls_saved_at"])).total_seconds()
    report.update(description="四个新 FP32 多输入行归约：单 wave 与 CTA 内多 wave 合作",
                  notes="四个 FP32 计算链只以源码、输入、输出和精度作事前求解。每次设备核体取与 eager 交错的 11 次采样中位数，同一闭包独立采集硬件读请求。",
                  pool=str(pool), controls_saved_at=plans["controls_saved_at"],seconds_controls_to_capture=elapsed,
                  read_request_validation=counts)
    if old_pool:
        report.update(description="单 CTA 寄存器流式行归约：两组新源码的同分块定价与真机对照",
                      notes="两组新 FP32 核在相同分块和同一原生实现上比较新旧事前预测与 C550 实测。单 wave 独占一行时按当前向量包的寄存器生命期定价。多个 wave 合作、共享交接及重复执行部分保留独立服务。每个实现与 eager 交错采样11次，PMU同闭包独立重放。",
                      before_pool=str(old_pool_path),before_plans=str(artifact("before-plans.json")),
                      original_pool_forecast=str(artifact("initial.json")))
        prior_round=Path("build/operator_rounds/map-reduce-98732.json")
        if prior_round.is_file():
            prior=read_json(prior_round)
            evidence_rows=[]
            for c in prior["cases"]:
                if c["op"].endswith("alternate_grid") and c["actual"]["events"][0]["details"]["grid"]==[1,1,1]:
                    phase=c["actual"]["events"][0]["details"]
                    proposal=next(a["implementations"]["alternate_grid"] for a in read_json(Path(prior["plans"]))["cases"]
                                  if c["case_id"]==a["case_id"]+"-alternate_grid")
                    evidence_rows.append({"case":c["case_id"],"old_live_registers_per_thread":proposal["occupancy"]["live_registers_per_thread"],
                        "old_spill_bytes":sum(stage["spill_bytes"] for stage in proposal["stages"]),
                        "measured_registers_per_thread":phase.get("registers per thread"),
                        "measured_shared_bytes_per_block":phase.get("shared memory")})
            report["historical_lifetime_evidence"]={"round":prior["round_id"],"rows":evidence_rows,
                "scope":"历史编译实作在一个输入包内完成表达式，与分阶段整块保留的估计不同。Kineto报告寄存器与共享内存；本轮无独立私有溢出字节计数。"}
        controls=[]
        for item,rank in zip(plans["cases"],report["rank_results"],strict=True):
            label=item["single_cta_implementation"]
            pair=rank["matched_implementations"][label]["same_schedule_before_after"]
            controls.append({"case_id":rank["case_id"],"implementation":label,**pair})
        report["single_cta_same_implementation"]=controls
        for version in ("original","revised"):
            report["selection_body_errors"]["single_cta_"+version]={
                "cases":len(controls),"mape_pct":mean(abs(error_pct(c[version+"_body_us"],c["observed_body_us"])) for c in controls)}
    write_json(output,report)
    print(report["selection_body_errors"],counts,"seconds",elapsed)
    for r in report["rank_results"]:
        print(r["case_id"],r["new_selection"],r["candidate_medians_us"],"eager",r["eager_median_us"])


if __name__=="__main__":
    main()
