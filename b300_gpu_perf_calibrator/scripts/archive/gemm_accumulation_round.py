"""Record source-only GEMM predictions and diagnostic numerical evidence on C550."""
import argparse
from hashlib import sha256
import gzip
import json
import struct
from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, timestamp
from vllm_predict_contracts import predict
from vllm_gemm_replay import lower_panels
from c550_grouped_pipeline_98731 import panel_variant

ROUND = "gemm-accumulation-98947"
EVIDENCE = ROOT/"build/operator_evidence"


def path(label):
    return EVIDENCE/f"{ROUND}-{label}.json.gz"


def prepare():
    cases = []
    for m,n,k,seed in ((192,1984,1792,98945),(103,1600,1496,98947)):
        contract = dict(code="def projection(x,weight):\n    return F.linear(x,weight)",
                        inputs=dict(x=dict(shape=[m,k],dtype="bf16"),
                                    weight=dict(shape=[n,k],dtype="bf16",role="weight")),
                        outputs=dict(shape=[m,n],dtype="bf16"),precision=dict(min_acc_dtype="fp32",atol=1e-5,rtol=.016))
        _, report = predict(("projection",contract,DEFAULT_PROFILE))
        cfg, _, _ = lower_panels(report,(m,n,k))
        ledger = report["selected"]["stages"][0]["matrix_loop"]["shared_operand_issue"]
        feed = ledger.get("selected_feed","lds64")
        cases.append(dict(dims=[m,n,k],new_shape=m!=192,seed=seed,contract=contract,report=report,
                          selected_config=panel_variant(cfg,packed_k=feed=="lds128"),
                          selected_feed=feed))
    with gzip.open(path("plans"),"wt") as out:
        json.dump(dict(created_utc=timestamp(),model_sha256=predictor_fingerprint(),
                       profile_sha256=sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(),cases=cases),out,
                  ensure_ascii=False,separators=(",",":"))
    print([(c["dims"],c["report"]["device_body_us"],c["selected_feed"]) for c in cases])


def read(label):
    with gzip.open(path(label),"rt") as stream:
        return json.load(stream)


def point_summary(point):
    result = {key:value for key,value in point.items() if key not in ("contiguous","packed")}
    for layout in ("contiguous","packed"):
        profile = point[layout]
        result[layout] = {key:value for key,value in profile.items() if key!="steps"}
    value = result["packed"]["final_native_carry"]
    bits, = struct.unpack("<I",struct.pack("<f",value))
    rounded_bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    rounded, = struct.unpack("<f",struct.pack("<I",rounded_bits))
    result["packed_trace_rounded_to_bf16"] = rounded
    result["packed_trace_matches_selected_output"] = rounded == result["values"]["selected"]
    return result


def summarize():
    plan, replay, machine = read("plans"),read("replay"),read("isa")
    old = json.load(gzip.open(EVIDENCE/"gemm-panel-depth-98944-replay.json.gz"))
    old_numeric = next(x["numeric"] for x in old["cases"] if x["dims"]==[192,1984,1792])
    recorded_positions = {tuple(v["dims"]):v for v in read("violations")}
    probe_machine = json.loads((EVIDENCE/f"{ROUND}-probe-isa.json").read_text())
    records = []
    for saved,measured in zip(plan["cases"],replay["cases"]):
        contract, report = saved["contract"],saved["report"]
        dims, numeric, timings = saved["dims"],measured["numeric"],measured["timings"]
        rows, other = [],[]
        for name, timing in timings.items():
            passed = all(numeric[k][name]["outside_tolerance"]==0 and numeric[k][name]["finite"]
                         for k in ("gaussian","integer"))
            rows.append(dict(name=name, median_us=timing["median_us"],correct=passed))
            if name!="native":
                other.extend({**e,"lane_name":name} for e in timing["representative"])
        best = min((r for r in rows if r["correct"]),key=lambda r:r["median_us"],default=None)
        details=dict(P_us=report["device_body_us"],N_us=timings["native"]["median_us"],C_us=timings["selected"]["median_us"],
                     fastest_measured_in_tolerance=best,numeric=numeric,seed=saved["seed"],
                     pointwise_evidence=str(path("replay").relative_to(ROOT)),
                     selected_dag=report["selected"],operator_timings=timings,points={},
                     binary_proof={name:v["matching_bytes"] for name,v in machine["functions"].items()})
        cohort = recorded_positions[tuple(dims)]
        details["all_gaussian_violations_coordinates"] = cohort["gaussian_violations"]
        details["all_gaussian_violations_dots"] = [point_summary(v) for v in cohort["trace"]]
        details["probe_machine_code"] = probe_machine
        for kind, points in measured["probe"].items():
            summaries = [point_summary(point) for point in points]
            worst = max(summaries,key=lambda p:abs(p["errors"]["selected"])/p["threshold"])
            details["points"][kind]=dict(spots=len(summaries),examples=summaries,
                trace_reproduces_selected_bf16=sum(v["packed_trace_matches_selected_output"] for v in summaries),
                largest_selected_error_relative_to_tolerance=worst, layouts={})
            for layout in ("contiguous","packed"):
                by_step = [step for point in points for step in point[layout]["steps"]]
                details["points"][kind]["layouts"][layout] = dict(K16_visits=len(by_step),
                    inexact_standalone_steps=sum(s["K16_error"]!=0 for s in by_step),
                    max_abs_standalone_error=max(abs(s["K16_error"]) for s in by_step),
                    carry_differs_from_rounded_previous_plus_measured_K16=sum(
                        s["new_carry_minus_rounded_previous_plus_measured_K16"]!=0 for s in by_step),
                    vector_recurrence_differences=sum(s["vector_carry_minus_rounded_previous_plus_measured_K16"]!=0
                                                      for s in by_step))
        if not saved["new_shape"]:
            details["same_seed_reproduced_gaussian_violations"] = {
                name:[old_numeric[name]["gaussian_fp64"]["outside_tolerance"],numeric["gaussian"][name]["outside_tolerance"]]
                for name in ("native","selected")}
        p=report["device_body_us"]
        description=(f"在本轮两个输入集通过声明容差的最快实测为 {best['name']}，{best['median_us']:.3f} µs。"
                     if best else "本轮没有实现在两份输入上同时通过声明容差。")
        records.append(dict(case_id="gemm-"+"x".join(map(str,dims)),op="BF16 线性投影与 K16 归因",dtype="bf16",
                            shapes=dims,contract=contract,new_shape=saved["new_shape"],kernel_spec=report["kernel_spec"],
                            search_settings=dict(profile=DEFAULT_PROFILE.name,max_candidates=2500,price_independent_launches=True),
                            prediction=dict(predicted_us=p,events=[dict(name="事前所选投影",start_us=0,duration_us=p)],
                                            policy=report["selected"]["strategy"]),
                            actual=dict(events=timings["native"]["representative"],comparison_events=other,
                                        samples_us=timings["native"]["samples_us"],details=details),
                            strategy_evaluation=dict(selected="selected",implemented_as_selected=True,candidates=rows,
                              scope="在相同 BF16 输入、BF16 输出、FP64 一次舍入参照、atol=1e-5 与 rtol=0.016 下逐元素核对。SIMT 对照不属于原先选择。"),
                            analysis=f"事前 P {p:.3f}，同一输入的原生 N {details['N_us']:.3f}，所选实现 C {details['C_us']:.3f} µs。"+description))
    page=dict(round_id=ROUND,device="C550 .110 GPU3",description="单个 K16 与跨 K 累加的逐点数值归因",
              summary="相同种子复现完整矩阵，对误差最大的部分输出单独追踪实际 MMA 与 FP32 累加。"
                      "原生、事前选中和显式逐项 FP32 对照均独立保留精度与设备时间。",
              notes=["报告的条件数为 Σ|aᵢbᵢ| / |Σaᵢbᵢ|，分母为零时单列 exact_zero。绝对阈值按 BF16 参考值计算。",
                     "零累加 MMA 的误差与跨步 MMA 累加的舍入差分别记录。主探针取每种实现误差/阈值最大的三个位置去重，另一次同二进制复测补全所有高斯超差坐标。",
                     "两份所选 GEMM 和两个 SIMT 函数的完整设备符号重组一致。独立 K16 探针从入口到 endk 的 1784 字节与二进制完全一致，符号尾部有额外的 264 字节对齐。",
                     "每次点诊断覆盖连续 K16 和与 LDS128 一致的交错分组，采用独立波，不推断闭源内核内部排序。"
                     "可达上界仅覆盖本轮实际数值输入和设备计时。"],cases=records,
              evidence=[str(f.relative_to(ROOT)) for f in sorted(EVIDENCE.glob(ROUND+"-*"))])
    (ROOT/"build/operator_rounds"/(ROUND+".json")).write_text(json.dumps(page,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("prepare","summarize"))
    cmd=parser.parse_args()
    {"prepare":prepare,"summarize":summarize}[cmd.operation]()
