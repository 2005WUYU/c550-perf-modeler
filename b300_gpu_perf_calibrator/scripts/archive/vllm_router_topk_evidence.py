"""Reprice archived router KernelSpecs and reconcile their output writes with native launches."""
from dataclasses import asdict
import gzip
import hashlib
import json
from statistics import median

from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, read_json, timestamp
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from vllm_fused_contracts import router_contract
from perf_modeler.operator_entry import _kernel_body
from perf_modeler.schemas.kernel_schema import KernelSpec
from perf_modeler.schemas.profile_schema import HardwareProfile

ROUND = "vllm-router-topk-98936"
EVIDENCE = ROOT / "build/operator_evidence"
SERVICE = ROOT / "build/operator_rounds/vllm-moe-service-98901.json"
SEARCH = {"profile": "c550_operator_profile.json", "max_candidates": 2500, "price_independent_launches": True}


def spec_hash(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def price(raw, profile):
    spec = KernelSpec.from_dict(raw)
    platform = PerfModelingPlatform(profile, max_candidates_per_dag=SEARCH["max_candidates"],
                                   price_independent_launches=SEARCH["price_independent_launches"])
    report = platform.evaluate_kernel(spec)
    best = report.optimal_strategy
    dag = next(g for g in spec.candidate_dags if g.dag_id == best.strategy.dag_id)
    body, scope = _kernel_body(dag, best, profile)
    nodes = {n.stage_id:n for n in dag.stages}
    stages = []
    for stage in best.stage_breakdowns:
        node = nodes[stage.stage_id]
        # Match the serial body scope defined by _kernel_body.
        if node.comm_primitive:
            dispatch = stage.launch_sync_us
        else:
            dispatch = stage.device_kernel_launches * round(profile.quota.launch_overhead_device_us,3)
        stages.append(dict(id=stage.stage_id, name=stage.stage_name, primitive=node.comm_primitive,
                           cost_us=stage.stage_total_us, external_dispatch_us=dispatch,
                           device_contribution_us=round(stage.stage_total_us-dispatch,3),
                           resource_components=asdict(stage)))
    return dict(kernel_spec_id=spec.op_id, body_us=body, body_scope=scope, selected_dag=dag.dag_id,
                candidates=[d.dag_id for d in spec.candidate_dags], strategy=asdict(best.strategy),
                stages=stages, cost_with_dispatch_us=best.predicted_latency_us,
                stage_reconciliation_residual_us=round(body-sum(v["device_contribution_us"] for v in stages),3))


def captured_contracts(keys):
    result = {}
    for path in sorted(EVIDENCE.glob("vllm-moe-98901-*kineto/**/contracts/contracts-*.json.gz")):
        entries = read_json(path)["contracts"]
        for key in keys & entries.keys():
            result.setdefault(key, (entries[key], str(path.relative_to(ROOT))))
    return result


def augmented_spec(raw, capture):
    contract = router_contract(capture)
    regenerated = extract_kernel_spec(read_tensor_function(contract["code"]), contract["inputs"],
                                      declared_outputs=contract["outputs"]).to_dict()
    old_fused = next(d for d in raw["candidate_dags"] if d["dag_id"] == "fused_kernel")
    fused = next(d for d in regenerated["candidate_dags"] if d["dag_id"] == "fused_kernel")
    if json.dumps(fused, sort_keys=True) != json.dumps(old_fused, sort_keys=True):
        raise ValueError("The original and regenerated producer DAGs differ")
    new_candidates = [d for d in regenerated["candidate_dags"] if d["dag_id"] == "direct_destination_store"]
    return {**raw, "candidate_dags": [*raw["candidate_dags"], *new_candidates]}


def timeline(stages):
    events, start = [], 0.0
    for stage in stages:
        duration = stage["device_contribution_us"]
        events.append(dict(name=stage["name"], start_us=round(start, 3), duration_us=duration,
                           lane_name="预测设备阶段", source="model"))
        start += duration
    return events


def main():
    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    source = read_json(SERVICE)
    selected = [row for row in source["cases"] if row["op"] == "_moe_C::topk_softmax"]
    files = {r["actual"]["details"]["完整 KernelSpec、各候选及阶段资源"] for r in selected}
    forecasts = {path: read_json(ROOT/path)["forecasts"] for path in files}
    semantics = read_json(EVIDENCE / "vllm-moe-98901-router-semantics.json.gz")
    captures = captured_contracts({row["case_id"] for row in selected})
    prices, total = {}, 0
    records = []
    for row in selected:
        actual = row["actual"]
        basis = actual["details"]
        artifact = basis["完整 KernelSpec、各候选及阶段资源"]
        key = row["case_id"]
        archive = forecasts[artifact][key]
        raw = archive["kernel_spec"]
        digest = spec_hash(raw)
        capture, capture_file = captures[key]
        solver_spec = augmented_spec(raw, capture)
        solver_digest = spec_hash(solver_spec)
        for identity, candidate in ((digest, raw), (solver_digest, solver_spec)):
            if identity not in prices:
                prices[identity] = price(candidate, profile)
        old, now = prices[digest], prices[solver_digest]
        before_copy = sum(stage["device_contribution_us"] for stage in old["stages"] if stage["primitive"]=="d2d")
        p = now["body_us"]
        n = basis["默认服务中位数 (µs)"]
        count = basis["默认服务中已配对的设备调用"]
        total += count
        copies = [x for x in now["stages"] if x["primitive"]=="d2d"]
        copy_us = round(sum(x["device_contribution_us"] for x in copies),3)
        native = actual["events"]
        info = dict(archive=artifact, contract_hash=key, historical_kernel_spec_sha256=digest,
                    formal_kernel_spec_sha256=solver_digest,
                    native_service_count=count, native_service_median_us=n,
                    native_representative_activities=len(native), historical_P_us=row["prediction"]["predicted_us"],
                    current_without_forwarding_us=old["body_us"], before_forwarding_stages=old["stages"],
                    before_forwarding_d2d_us=round(before_copy,3), original_disjoint_destinations_evidence=capture_file,
                    original_tensor_aliases=[arg["alias"] for arg in capture["args"] if isinstance(arg, dict)],
                    current_P_us=p, P_minus_N_us=round(p-n,3), selected_dag=now["selected_dag"],
                    selected_strategy=now["strategy"], current_kernel_body_scope=now["body_scope"],
                    stage_costs=now["stages"], reconciliation_roundoff_us=now["stage_reconciliation_residual_us"],
                    modeled_d2d_writes=len(copies), modeled_d2d_us=copy_us, selected_implementation_us=None,
                    numerical_replay_on_original_inputs=None, independent_semantics="vllm-moe-98901-router-semantics.json.gz",
                    expected_observable_writes=["topk_weights","topk_indices","token_expert_indices"])
        nodes = [s["name"] for s in now["stages"] if "topk" in s["id"]]
        records.append(dict(case_id=key,archive_contract_id=key,op=row["op"],shapes=row["shapes"],dtype="bf16",
                            kernel_spec=solver_spec,search_settings=SEARCH,contract=row["contract"],actual=dict(events=native,details=info,samples_us=[]),
                            prediction=dict(predicted_us=p,events=timeline(now["stages"]),policy=dict(candidate=now["selected_dag"],
                                            topk=nodes, body_scope=now["body_scope"])),
                            analysis=(f"这份契约对应 {count} 次服务内调用，中位数 {n:.3f} µs。"
                                      f"原候选图用当前模型计价为 {old['body_us']:.3f} µs，生产者直接写回后为 {p:.3f} µs，其中 {len(copies)} 个独立 D2D 写回共计 "
                                      f"{copy_us:.3f} µs。原生代表轨迹含 {len(native)} 个设备活动。")))
    historical_ps=[r["actual"]["details"]["historical_P_us"] for r in records]
    ns=[r["actual"]["details"]["native_service_median_us"] for r in records]
    summary=dict(contracts=len(records), calls=total, aggregation="20 个契约分别计算服务调用中位数，再对契约取中位",
                 median_before_forwarding_us=median(r["actual"]["details"]["current_without_forwarding_us"] for r in records),
                 median_historical_P_us=median(historical_ps), median_current_P_us=median(r["prediction"]["predicted_us"] for r in records),
                 median_N_us=median(ns), min_signed_error_us=min(r["actual"]["details"]["P_minus_N_us"] for r in records),
                 max_signed_error_us=max(r["actual"]["details"]["P_minus_N_us"] for r in records),
                 posthoc_direct_store_winners=sum(r["actual"]["details"]["selected_dag"]=="direct_destination_store" for r in records),
                 independent_native_semantics=semantics["observations"])
    comparisons = [dict(case_id=r["case_id"], P_us=r["prediction"]["predicted_us"],
                        N_us=r["actual"]["details"]["native_service_median_us"], C_us=None,
                        scope="同一历史服务契约的重新计价") for r in records]
    evidence=dict(round_id=ROUND, finished_utc=timestamp(), contract_comparison=comparisons,
                  model_sha256=predictor_fingerprint(),profile_sha256=hashlib.sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(),
                  records=records,summary=summary)
    with gzip.open(EVIDENCE/f"{ROUND}-stages.json.gz","wt") as f:
        json.dump(evidence,f,ensure_ascii=False,separators=(",",":"))
    page=dict(round_id=ROUND,device="C550",description="MoE TopK 路由的三次输出写回与原生单核",summary=summary,cases=records,contract_comparison=comparisons,
              notes=["原生代表轨迹中的符号与计算策略以实际证据分列。原生内部使用何种比较、归约顺序仍未知。",
                     "独立数值检查包含 3 行和 17 行、带与不带 padding 的四种输入。"
                     "非 padding 的权重误差最大 2.98e-8，选中专家分数及 slot-major 索引均经检查。"
                     "采样服务契约未留存逐次输出，精确的并列专家顺序与新实现耗时未验证。",
                     "写入三个已分配的目的缓冲区属于原生语义。独立 D2D 代价只适用于已物化的中间值，"
                     "本轮用原始契约中五个不同的存储标识核对写回条件，额外 DAG 把真实 store 放回生产者，保留原有落盘候选。新增策略设备耗时尚未实测。"])
    (ROOT/"build/operator_rounds"/(ROUND+".json")).write_text(json.dumps(page,ensure_ascii=False,separators=(",",":"))+"\n")
    print(total,len(records),len(prices),summary["median_historical_P_us"],summary["median_current_P_us"],summary["median_N_us"])


if __name__ == "__main__":
    main()
