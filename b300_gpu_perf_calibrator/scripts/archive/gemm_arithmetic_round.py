"""Reprice executable MMA accumulation schedules against the saved 98962 traces."""
from dataclasses import asdict, replace
import gzip
import json

from gemm_issue_cadence_round import EVIDENCE, archive
from gemm_overlap_round import comparison, fixed_price, published
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.core.matrix_arithmetic import arithmetic_candidates, programs_for
from perf_modeler.core.roundoff import bind_precision, NoCertifiedStrategy
from perf_modeler.operator_entry import _kernel_body
from perf_modeler.schemas.kernel_schema import KernelSpec
from publish_gemm_pipeline_residual import candidate
from forecast_row_tile_control import saved_strategy
from source_operator_round import DEFAULT_PROFILE, HardwareProfile, predictor_fingerprint, timestamp

ROUND = "gemm-arithmetic-98970"
MODE_TO_BINARY = {"mma_carry":"selected","k16_fp32_add":"frag_fp32","k16_kahan":"frag_kahan","cta_split_k":"split8"}


def read(label):
    return json.load(gzip.open(archive(label)))


def price_case(base, capture, validation, profile, archived_selections):
    archived_spec = KernelSpec.from_dict(base["report"]["kernel_spec"])
    platform = PerfModelingPlatform(profile, price_independent_launches=True)
    precision = base["contract"]["precision"]
    checked_spec = replace(archived_spec, tags=archived_spec.tags.copy(),
                           candidate_dags=archived_spec.candidate_dags.copy())
    bind_precision(checked_spec, precision, {k: precision[k] for k in ("atol", "rtol") if k in precision})
    try:
        certified = platform.evaluate_kernel(checked_spec)
    except NoCertifiedStrategy as exc:
        precision_result = dict(status="no_certified_strategy", reasons=exc.reasons,
                                candidates=exc.candidates, device_body_us=None)
    else:
        chosen = certified.optimal_strategy
        chosen_dag = next(d for d in checked_spec.candidate_dags if d.dag_id == chosen.strategy.dag_id)
        precision_result = dict(status="certified", device_body_us=_kernel_body(chosen_dag, chosen, profile)[0],
                                strategy=asdict(chosen.strategy))
    # Price each observed implementation even if an exact-input counterexample
    # disqualifies it under the original tolerance. Both solver inputs are saved.
    spec = replace(archived_spec, tags={k:v for k,v in archived_spec.tags.items()
                                       if k not in ("validation_tolerances", "dot_roundoff")})
    result = platform.evaluate_kernel(spec)
    dag = next(d for d in spec.candidate_dags if d.dag_id==result.optimal_strategy.strategy.dag_id)
    best = result.optimal_strategy
    body,scope = _kernel_body(dag,best,profile)
    mode_bests = {mode:dict(body_us=_kernel_body(dag,entry,profile)[0], strategy=asdict(entry.strategy))
                  for mode,entry in result.best_matrix_arithmetic.items()}

    actual = saved_strategy(base["report"]["selected"]["strategy"])
    options = arithmetic_candidates(spec,dag,[actual],programs_for(profile))
    old_strategies = {"mma_carry":actual}
    for point in options:
        if point.matrix_accumulation != "cta_split_k" or point.cta_k_segment_panels == 8:
            old_strategies[point.matrix_accumulation] = point
    rows, stages = [], []
    samples = validation["timings"]
    for mode,point in old_strategies.items():
        tag = MODE_TO_BINARY[mode]
        measurement = capture["timings"].get(tag,samples[tag])
        p = fixed_price(dict(kernel_spec=spec.to_dict(),selected=dict(strategy=asdict(point))))
        numeric = candidate(tag,measurement,validation["numeric"])
        sparse = [entry["methods"][tag]["correct"] for entry in validation["witnesses"]]
        rows.append(dict(mode=mode,predicted_us=p["body_us"],actual_us=measurement["median_us"],
                         absolute_delta_us=round(abs(p["body_us"]-measurement["median_us"]),3),
                         strategy=asdict(point),arithmetic_ledger=p["matrix_loop"].get("arithmetic_schedule"),
                         gaussian_integer_violations=numeric["violations"],sparse_correct=sum(sparse),
                         sparse_cases=len(sparse),measurement=measurement["representative"][0]))
        stages.append(comparison(mode,p["body_us"],measurement["median_us"],"µs",
                                 "同一分块、算术、输入和输出的事后重新计价。"))
    matching = next((row for row in rows if row["strategy"]==asdict(best.strategy)),None)
    selected_name = best.strategy.matrix_accumulation
    anchor = capture["timings"]["native"]
    # The later cadence controls also measured the new winning tile on the
    # original buffers. Match graph, seed and complete implementation strategy.
    if matching is None:
        for plan, replay, checked in archived_selections:
            if ("selected" not in plan["programs"] or plan["seed"] != base["seed"]
                    or plan["contract"] != base["contract"]
                    or saved_strategy(plan["report"]["selected"]["strategy"]) != best.strategy):
                continue
            timing = replay["timings"]["selected"]
            numeric = candidate("selected", timing, checked["numeric"])
            sparse = [point["methods"]["selected"]["correct"] for point in checked["witnesses"]]
            selected_name = f"{best.strategy.matrix_accumulation} (搜索所选分块)"
            matching = dict(mode=selected_name, predicted_us=body, actual_us=timing["median_us"],
                            absolute_delta_us=round(abs(body-timing["median_us"]),3),
                            strategy=asdict(best.strategy), arithmetic_ledger=None,
                            gaussian_integer_violations=numeric["violations"], sparse_correct=sum(sparse),
                            sparse_cases=len(sparse), measurement=timing["representative"][0])
            rows.append(matching)
            stages.append(comparison(selected_name, body, timing["median_us"], "µs",
                                     "自由搜索所选分块与追加实测的完整策略相同，使用该次实测的原生对照。"))
            anchor = replay["timings"]["native"]
            break
    details=dict(P_us=body,N_us=anchor["median_us"],
                 C_us=matching["actual_us"] if matching else None,mode_winners=mode_bests,
                 materialized_comparisons=rows,source_round="gemm-issue-cadence-98962",
                 pricing_scope="dtype_only_hardware_cost_diagnostic",
                 archived_prior_us=base["report"]["device_body_us"],
                 original_validation_precision=base["contract"]["precision"],
                 numerical_top1_among_these_modes=None,
                 solver_with_original_precision=precision_result,
                 cost_scope=scope, numerical_evidence="原高斯/整数以及所有稀疏抵消输入使用同一库与同一随机种子。",
                 physical_elapsed_us_includes_entry=True)
    note = (f"按 BF16 输入输出与 FP32 累加计价，最低物理成本为 {body:.3f} µs，"
            f"采用 {best.strategy.matrix_accumulation}。四种累加都遇到超差输入，"
            "原始容差下没有通过全部检查的策略。")
    cfg = dict(case_id="reprice-gemm-"+"x".join(map(str,base["dims"])), op="BF16 线性投影",shapes=base["dims"],
               dtype="bf16",new_shape=False,contract=base["contract"],kernel_spec=spec.to_dict(),
               kernel_spec_with_original_precision=checked_spec.to_dict(),
               search_settings=dict(profile=DEFAULT_PROFILE.name,max_candidates=2500,price_independent_launches=True),
               prediction=dict(predicted_us=body,policy=asdict(best.strategy),
                               scope="dtype_only_hardware_cost_diagnostic",events=[
                   dict(name="仅按 dtype 搜索的最低物理成本",start_us=0,duration_us=body)]),
               actual=dict(events=anchor["representative"],comparison_events=[
                   {**row["measurement"],"lane_name":row["mode"]} for row in rows],details=details),
               stage_model_comparison=stages,analysis=note,
               strategy_evaluation=dict(selected=selected_name,
                   implemented_as_selected=True if matching else None,candidates=[
                       dict(name=row["mode"],median_us=row["actual_us"],
                            correct=not any(row["gaussian_integer_violations"]) and row["sparse_correct"]==row["sparse_cases"])
                       for row in rows],scope="四条历史物化按 dtype 单独计价。数值检查使用原输入和原容差，"
                                              "这四种算术的全输入精度最优项为空。"))
    return cfg


def main():
    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    cases = []
    archived_selections = list(zip(*(read("cadence-"+part)["cases"] for part in
                                      ("plans", "replay", "witness")), strict=True))
    for capture in ("old","fresh"):
        plans = read(capture+"-plans")["cases"]
        raw = read(capture+"-replay")["cases"]
        checks = read(capture+"-witness")["cases"]
        for p,r,c in zip(plans,raw,checks,strict=True):
            case=price_case(p,r,c,profile,archived_selections)
            print(case["shapes"],[(x["mode"],x["predicted_us"],x["actual_us"])
                                   for x in case["actual"]["details"]["materialized_comparisons"]],flush=True)
            cases.append(case)
    with gzip.open(EVIDENCE/f"{ROUND}-comparisons.json.gz","wt") as output:
        json.dump(dict(created=timestamp(),model_sha256=predictor_fingerprint(),cases=cases),output,
                  separators=(",",":"),ensure_ascii=False)
    published(ROUND,"GEMM 可执行累加策略的搜索和计价",
              "普通 MMA、独立 K16 点积后相加、K16 Kahan、四 wave 分 K 都进入同一 KernelSpec 的正式搜索。",[
                  "对三份已测 KernelSpec 复算，用相同输入配对各分块与累加算法的预测、C550 核实测和数值检查。"
                  "自由搜索所选分块另列对应的物化成绩。",
                  "本轮优化目标仅为 BF16 输入输出、FP32 累加的物理成本。高斯、整数与稀疏抵消输入使用原始"
                  " atol=1e−5、rtol=0.016 校验。三份契约的四种程序都至少出现一次超差，没有符合完整精度要求的 Top-1。",
                  "CTA 内分 K 使用真实的 32×64×256 微核，其输入形状可变，由四个 wave 按 K32 分工。"
                  "每 1、2、4、8 个面板分两次归约输出。每个 CTA 分配 64 KiB；所需寄存器来自对应设备二进制。",
                  "VALU、shared 读写和等待的成本来自对应硬件资源。CTA 收尾重叠和精确流水未完全校准，"
                  "分项明确标出资源下限。"],cases)


if __name__ == "__main__":
    main()
