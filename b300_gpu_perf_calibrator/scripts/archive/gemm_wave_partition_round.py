"""Capture formal KernelSpec predictions and compare wave partitioning on C550."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, timestamp
from c550_grouped_pipeline_98731 import panel_variant
from vllm_gemm_replay import lower_panels
from vllm_predict_contracts import predict
from perf_modeler.core.matrix_wave_partition import wave_partition_work

ROUND = "gemm-wave-partition-98941"
EVIDENCE = ROOT / "build/operator_evidence"


def save(name, data):
    with gzip.open(EVIDENCE/f"{ROUND}-{name}.json.gz", "wt") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",",":"))


def prepare():
    cases = []
    for m,n,k in ((166,2048,2048), (139,1920,1728), (213,1792,2240)):
        io = dict(code="def projection(x,weight):\n    return F.linear(x,weight)",
                  inputs=dict(x=dict(shape=[m,k], dtype="bf16"), weight=dict(shape=[n,k], dtype="bf16",role="weight")),
                  outputs=dict(shape=[m,n],dtype="bf16"), precision=dict(min_acc_dtype="fp32",atol=1e-5,rtol=0.016))
        _, report = predict(("projection",io,DEFAULT_PROFILE))
        cfg, _, _ = lower_panels(report,(m,n,k))
        selected_feed = report["selected"]["stages"][0]["matrix_loop"]["shared_operand_issue"].get("selected_feed","lds64")
        cfg = panel_variant(cfg, packed_k=selected_feed=="lds128")
        controls = {mode: wave_partition_work(m,n,k,64,64,128,2,2,mode) for mode in ("output","within_cta_k")}
        cases.append(dict(dims=[m,n,k], new_shape=m!=166,contract=io,report=report,selected_config=cfg,
                          selected_feed=selected_feed,mechanism_controls=controls))
    save("plans",dict(created_utc=timestamp(),model_sha256=predictor_fingerprint(),
                      profile_sha256=hashlib.sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(),cases=cases))
    print([(p["dims"],p["report"]["device_body_us"],p["selected_config"][:5]) for p in cases])



def load(name):
    with gzip.open(EVIDENCE/f"{ROUND}-{name}.json.gz","rt") as f:
        return json.load(f)


def summarize():
    plan, raw, isa = (load(name) for name in ("plans","replay","isa"))
    rows = []
    numeric_records = []
    for saved, captured in zip(plan["cases"],raw["cases"]):
        m,n,k = saved["dims"]
        report = saved["report"]
        p = report["device_body_us"]
        profiles = captured["profiles"]
        n_us, c_us = (profiles[name]["median_us"] for name in ("native","selected"))
        actual, comparison, candidates = profiles["native"]["representative"],[],[]
        ranking = {}
        for label, timing in profiles.items():
            nums = captured["numeric"][label]
            # Integer bitwise equality is an additional diagnostic. The configured
            # absolute tolerance also applies to residuals on this integer input.
            integer_ok = nums["exact_integer"]["max_abs"] <= saved["contract"]["precision"]["atol"]
            eligible = nums["gaussian_fp64"]["outside_tolerance"] == 0 and integer_ok
            candidate = dict(name=label, median_us=timing["median_us"],correct=eligible,
                             gaussian_outside=nums["gaussian_fp64"]["outside_tolerance"],
                             integer_bitwise_different=nums["exact_integer"]["different"])
            candidates.append(candidate)
            ranking[label] = candidate
            if label != "native":
                comparison.extend({**event,"lane_name":label} for event in timing["representative"])
        _, current = predict(("projection",saved["contract"],DEFAULT_PROFILE))
        stage = current["selected"]["stages"][0]
        resource_options = stage["matrix_loop"].get("cta_k_partition", {})
        numeric_records.append(dict(dims=[m,n,k],before_p=p,repriced_p=current["device_body_us"],
                                    selected_stage=stage,mechanism_ledger=resource_options))
        controls = {}
        for label in ("output_matrix","within_cta_k_matrix","output_vector","within_cta_k_vector"):
            timing = profiles[label]
            partition = "within_cta_k" if label.startswith("within") else "output"
            modeled = saved["mechanism_controls"][partition]
            counts = timing["counters"]["sdk_counts"]
            total_reads = modeled["operand_lds128_wave_instructions"] + modeled["exchange_lds128_wave_instructions"]
            symbol = next(key for key in isa["functions"] if
                          f"wave_partition_gemmILb{int(partition=='within_cta_k')}ELi{int(label.endswith('vector'))}E" in key)
            binary = isa["functions"][symbol]
            controls[label] = dict(median_us=timing["median_us"],numeric=captured["numeric"][label],
                                   resource_counts_before_profiling=modeled, shared_reads_expected=total_reads,
                                   measured_shared_reads=counts["shared_load_transactions"],measured_counts=counts,
                                   geometry=timing["representative"][0]["details"],symbol=symbol,
                                   matching_machine_bytes=binary["matching_bytes"],static_sites=binary["mnemonics"],
                                   executable_text_sha256=binary["executable_sha256"])
        correct = [x for x in candidates if x["correct"]]
        best = min(correct,key=lambda x:x["median_us"]) if correct else None
        comparison_scope = ("同一组 BF16 输入与 FP64 一次舍入参照，rtol 0.016、atol 1e-5。"
                            "原生和所选实现同流运行。四个额外控制统一 64×64×128、256 线程和 64 KiB shared；"
                            "只改 wave 的输出/K 分工和 FP32 累加。事前求解器未给这四项排耗时。")
        selected_cfg = saved["selected_config"]
        old_issue = report["selected"]["stages"][0]["matrix_loop"]["shared_operand_issue"]
        selected_reads = old_issue["feed_candidates"][saved["selected_feed"]]["wave_reads"]
        pmu_reads = profiles["selected"]["counters"]["sdk_counts"]["shared_load_transactions"]
        shared_read_reconciliation = dict(forecast_wave_reads=selected_reads, measured_reads=pmu_reads,
                                          pct_difference=round(100*(pmu_reads/selected_reads-1),3),
                                          source="事前所选候选工作量与同输入/同实现 MCPTI")
        details = dict(native_us=n_us,candidate_us=c_us, P_minus_N_us=round(p-n_us,3),P_minus_C_us=round(p-c_us,3),
                       P_absolute_difference_vs_C_us=round(abs(p-c_us),3),
                       fastest_within_tolerance=best,selected_config=selected_cfg,
                       selected_shared_read_reconciliation=shared_read_reconciliation,
                       source_candidates_before_profiling=report["search"],selected_stage=report["selected"]["stages"][0],
                       native_and_selected_numeric=captured["numeric"],controls=controls,
                       counted_partitions_on_selected_tile=resource_options,
                       current_formal_reprice_us=current["device_body_us"],
                       selection_scope="原求解器评估了输出所有权；跨 wave 的 CTA 内 K 切分原先未参加时间寻优。",
                       timing_error_scope="实际所选实现的设备时间超过其事前预测。数值未过容差，另列可达的合规实现。",
                       compiler_isa=isa["cpu"],compiler_observed_device=raw["device"],
                       whole_function_identical={name:r["matching_bytes"] for name,r in isa["functions"].items()})
        case_id=f"gemm-{m}x{n}x{k}"
        rows.append(dict(case_id=case_id,op="BF16 线性投影",shapes=[m,n,k],dtype="bf16",contract=saved["contract"],
                         kernel_spec=report["kernel_spec"],search_settings={"profile":DEFAULT_PROFILE.name,
                           "max_candidates":2500,"price_independent_launches":True}, new_shape=saved["new_shape"],
                         prediction=dict(predicted_us=p,events=[dict(name="所选 MMA 投影",start_us=0,duration_us=p)],
                                         policy=report["selected"]["strategy"]),
                         actual=dict(events=actual,comparison_events=comparison,samples_us=profiles["native"]["samples_us"],
                                     details=details),
                         strategy_evaluation=dict(selected="selected",implemented_as_selected=True,candidates=candidates,
                                                  scope=comparison_scope),
                         analysis=f"事前 P {p:.3f} µs，原生 {n_us:.3f} µs，所选实现 {c_us:.3f} µs。"
                                  f"此组所选实现有 {ranking['selected']['gaussian_outside']} 个高斯输出超差。"
                                  f"通过声明容差的最快已测方案为 {best['name']}，耗时 {best['median_us']:.3f} µs。"))
    save("posthoc-ledger",dict(model_sha256=predictor_fingerprint(), cases=numeric_records))
    result=dict(round_id=ROUND,device="C550 .110 · GPU 3 · 0000:5c:00.0",description="GEMM 的 CTA 内 K 切分、shared 交换与 FP32 累加",
                summary="同网格、同面板、同 shared 配额的三组对照中，CTA 内分 K 缩短同一累加方式下的设备时间。"
                        "原生、事前选中策略以及这四项机制对照分别计时、核数值。新加入的物理清单给出每种 wave 分工的寄存器需求和交换工作量。",
                notes=["N 与 C 均为 21 次轮转 Kineto 单核的中位数，FP64 在 CPU 用原 BF16 输入计算并一次舍入。",
                       "跨 wave 控制保持每波每热循环 32 条 MMA。输出分工的热循环是 16 条 LDS128；"
                       "沿 K 分工为 8 条，末尾每波另有 16 条 STS128 和 16 条 LDS128，四个对照均与实际函数机器码逐字节一致。",
                       "所选第三个形状的函数反汇编重组字节未全等；该函数保留原二进制与哈希，静态计数不用于归因。",
                       "新增候选物理清单单列 FP32 累加寄存器、shared 中转、K 依赖长度与带宽参考。各方案尚缺联合指令发射时间，未参加耗时排名。",
                       "原生内部策略证据参见 gemm-native-feed-98931。新控制保留自己的生产者、存储映射和同步，不能等同于原生内核。"],
                plan_sha256=raw["plan_sha256"],evidence=[str(path.relative_to(ROOT)) for path in sorted(EVIDENCE.glob(ROUND+"-*"))],
                cases=rows)
    (ROOT/"build/operator_rounds"/f"{ROUND}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("prepare","summarize"))
    cmd = parser.parse_args()
    {"prepare":prepare, "summarize":summarize}[cmd.operation]()
