"""Compare K128 versus K256 with identical CTA geometry and an aliased 64-KiB shared slab."""
import argparse
import gzip
import hashlib
import json
from math import ceil
from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, timestamp
from vllm_predict_contracts import predict
from vllm_gemm_replay import lower_panels
from c550_grouped_pipeline_98731 import panel_variant
from perf_modeler.core.matrix_wave_partition import wave_partition_work

ROUND = "gemm-panel-depth-98944"
EVIDENCE = ROOT / "build/operator_evidence"


def archive(suffix):
    return EVIDENCE/f"{ROUND}-{suffix}.json.gz"


def prepare():
    cases = []
    for m,n,k in ((166,2048,2048),(192,1984,1792),(181,2112,1864)):
        contract = dict(code="def projection(x,weight):\n    return F.linear(x,weight)",
                        inputs=dict(x=dict(shape=[m,k],dtype="bf16"),
                                    weight=dict(shape=[n,k],dtype="bf16",role="weight")),
                        outputs=dict(shape=[m,n],dtype="bf16"),precision=dict(min_acc_dtype="fp32",atol=1e-5,rtol=.016))
        _, report = predict(("projection",contract,DEFAULT_PROFILE))
        cfg, _, _ = lower_panels(report,(m,n,k))
        shared = report["selected"]["stages"][0]["matrix_loop"]["shared_operand_issue"]
        feed = shared.get("selected_feed","lds64")
        cfg = panel_variant(cfg,packed_k=feed=="lds128")
        controls = {}
        for depth in (128,256):
            for owner in ("output","within_cta_k"):
                shape = wave_partition_work(m,n,k,64,64,depth,2,2,owner)
                visits = ceil(k/depth)
                shape.update(panels=visits,padded_k=visits*depth-k,
                             total_shared_bytes_reserved=65536, live_panel_bytes=(64+64)*depth*2,
                             operand_panel_barriers_per_cta=2*visits,
                             exchange_barriers_per_cta=int(owner=="within_cta_k"))
                controls[f"k{depth}-{owner}"] = shape
        cases.append(dict(dims=[m,n,k],new_shape=m!=166,contract=contract,report=report,
                          selected_config=cfg,selected_feed=feed,mechanism_controls=controls))
    obj=dict(created_utc=timestamp(),profile_sha256=hashlib.sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(),
             model_sha256=predictor_fingerprint(), input_seed=98944,panel_depths=[128,256],cases=cases)
    with gzip.open(archive("plans"),"wt") as f:
        json.dump(obj,f,ensure_ascii=False,separators=(",",":"))
    print([(c["dims"],c["report"]["device_body_us"]) for c in cases])


def read(suffix):
    with gzip.open(archive(suffix),"rt") as f:
        return json.load(f)


def checked_control(label, case, capture, functions):
    depth_name, variant = label.split("-")
    depth = int(depth_name[1:])
    split = variant.startswith("within_cta_k")
    carry = int(variant.endswith("vector"))
    owner = "within_cta_k" if split else "output"
    schedule = case["mechanism_controls"][f"{depth_name}-{owner}"]
    m,n,k = case["dims"]
    stage = capture["profiles"][label]
    prefix = f"wave_partition_gemmILb{int(split)}ELi{carry}ELi{depth}EE"
    native_name = next(k for k in functions if prefix in k)
    assembled = functions[native_name]
    theory_reads = schedule["operand_lds128_wave_instructions"] + schedule["exchange_lds128_wave_instructions"]
    event = stage["representative"][0]
    counts = stage["counters"]["sdk_counts"]
    live_last = k - (schedule["panels"]-1)*depth
    return dict(median_us=stage["median_us"], actual_geometry=event["details"],source_schedule=schedule,
                counters=counts,kineto_samples_us=stage["samples_us"],
                modeled_shared_read_wave_instructions=theory_reads,
                shared_reads_minus_expected=counts["shared_load_transactions"]-theory_reads,
                native_symbol=event["name"],device_text_sha256=assembled["executable_sha256"],
                function_matches_reassembly=assembled["matching_bytes"],
                static_opcodes=assembled["mnemonics"] if assembled["matching_bytes"] else None,
                final_panel_live_k=live_last,final_panel_real_vectors_per_live_row=live_last//8,
                final_panel_zero_vectors_per_live_row=(depth-live_last)//8,
                numerical_result=capture["numeric"][label])


def summarize():
    plan, replay, machine = read("plans"), read("replay"), read("isa")
    if hashlib.sha256(archive("plans").read_bytes()).hexdigest() != replay["plan_sha256"]:
        raise ValueError("GPU results were produced with another plan")
    records = []
    paired_results = []
    for case, cap in zip(plan["cases"],replay["cases"]):
        report = case["report"]
        shape = case["dims"]
        candidates, other_lanes, controls = [], [], {}
        timings = cap["profiles"]
        for label, run in timings.items():
            nums = cap["numeric"][label]
            correct = (nums["gaussian_fp64"]["outside_tolerance"] == 0 and
                       nums["exact_integer"]["max_abs"] <= case["contract"]["precision"]["atol"])
            candidates.append(dict(name=label,median_us=run["median_us"],correct=correct))
            if label != "native":
                other_lanes.extend({**e,"lane_name":label} for e in run["representative"])
            if label.startswith("k"):
                controls[label] = checked_control(label,case,cap,machine["functions"])
        pairs = []
        for variant in ("output_matrix","within_cta_k_matrix","output_vector","within_cta_k_vector"):
            a,b = (controls[f"k{depth}-{variant}"] for depth in (128,256))
            pairs.append(dict(variant=variant,k128_us=a["median_us"],k256_us=b["median_us"],
                              k256_minus_k128_us=round(b["median_us"]-a["median_us"],3),
                              k128_registers=a["actual_geometry"]["registers per thread"],
                              k256_registers=b["actual_geometry"]["registers per thread"],
                              k128_mcpti_shared_reads=a["counters"]["shared_load_transactions"],
                              k256_mcpti_shared_reads=b["counters"]["shared_load_transactions"],
                              k128_padding=a["source_schedule"]["padded_k"],k256_padding=b["source_schedule"]["padded_k"]))
        paired_results.append(dict(dims=shape, depth_controls=pairs))
        best = min((r for r in candidates if r["correct"]),key=lambda r:r["median_us"],default=None)
        p = report["device_body_us"]
        n,c = timings["native"]["median_us"],timings["selected"]["median_us"]
        info = dict(N_us=n,C_us=c,P_minus_N_us=round(p-n,3),P_minus_C_us=round(p-c,3),
                    native_numeric_in_contract=next(v["correct"] for v in candidates if v["name"]=="native"),
                    correct_implementations=sum(e["correct"] for e in candidates),fastest_correct=best,
                    solver_selected_program=report["selected"],controls=controls,paired_depth_comparison=pairs,
                    original_numeric=cap["numeric"],input_seed=plan["input_seed"]+len(records),
                    final_panel_address_rule="两输入沿 K 连续，每向量 8 个 BF16。已测 K 均能被 8 整除：每行检查 col+7<K 并检查行界；其余 BSM 源指向已分配的16B全零向量。"
                    "收尾覆盖 panel 前，每个 CTA 执行最后一次面板读后屏障。")
        records.append(dict(case_id="gemm-"+"x".join(map(str,shape)),op="BF16 线性投影",dtype="bf16",shapes=shape,
                            new_shape=case["new_shape"],contract=case["contract"],kernel_spec=report["kernel_spec"],
                            search_settings=dict(profile=DEFAULT_PROFILE.name,max_candidates=2500,price_independent_launches=True),
                            prediction=dict(predicted_us=p,events=[dict(name="事前所选投影",start_us=0,duration_us=p)],
                                            policy=report["selected"]["strategy"]),
                            actual=dict(events=timings["native"]["representative"],comparison_events=other_lanes,
                                        samples_us=timings["native"]["samples_us"],details=info),
                            strategy_evaluation=dict(selected="selected",implemented_as_selected=True,candidates=candidates,
                              scope="同一输入、同一精度逐元素比较。两深度的四组配对控制均使用同网格、256线程、64KiB shared和同一回写。"
                                    "P 来自事前正式 KernelSpec，四组控制未被赋予虚构时间排名。"),
                            analysis=(f"事前 P {p:.3f} µs，原生 N {n:.3f} µs，所选实现 C {c:.3f} µs。"
                                      f"四个同策略对照的 K256−K128 依次为 {[p['k256_minus_k128_us'] for p in pairs]} µs。")))
    journal=dict(round_id=ROUND,device="C550 GPU 3 · 0000:5c:00.0",description="同一 CTA 的 K128 与 K256 面板深度",
                 summary="面板深度在输出、CTA 内分 K、矩阵累加和向量累加四组匹配实现中独立对照。"
                         "64 KiB 的 shared 配额和最终写回相同，每个实现保留动态 PMU、所执行函数及逐元素数值校验。",
                 notes=["两路输入各 64 行，K256 同时使用 64 KiB，收尾四组 64×64 FP32 部分和也占 64 KiB，在不同生命周期中复用。",
                        "K128、K256 每个 K32 对的 MMA/寄存器复用不变。面板深度会同时改变 CTA 屏障次数、面板寻址和 XOR 置换；有 K 尾时还可能增加被零填充的 MMA。",
                        "每个时间为 21 轮滚动顺序下的 Kineto 单核 P50。原生及输出的精度独立逐元素检查，同一形状的不同轮次使用各自公布的随机种子。"],
                 verification=dict(functions=len(machine["functions"]),
                                   byte_identical=sum(fn["matching_bytes"] for fn in machine["functions"].values()),
                                   device=replay["device"], profiled_binary_sha256=machine["library_sha256"]),
                 paired_results=paired_results,cases=records,
                 evidence=[str(p.relative_to(ROOT)) for p in sorted(EVIDENCE.glob(ROUND+"-*"))])
    (ROOT/"build/operator_rounds"/(ROUND+".json")).write_text(json.dumps(journal,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare","summarize"))
    args = parser.parse_args()
    {"prepare":prepare,"summarize":summarize}[args.operation]()
