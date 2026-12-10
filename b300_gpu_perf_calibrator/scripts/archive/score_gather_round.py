"""Compare source-only predicted row lookup with paired distributions and address controls."""
import argparse
from collections import Counter
from statistics import mean, median
import re
import tarfile

from score_diverse_operator_round import measured
from source_operator_round import ROOT, _reference_timeline, fingerprint, read_json, write_json

ROUND = "gather-98733"
EVIDENCE = ROOT / "build/operator_evidence"
MODES = {"previous": "原公共分块", "selected": "新公共分块", "one_wave_cta": "相同向量、每 CTA 一行",
         "affine_ids_control": "连续 ID 直接计算地址", "eager": "PyTorch eager"}
DISTRIBUTIONS = {"permuted": "全表乱序不重复", "hot8": "八个热点行", "run": "连续行"}


def native_prediction(report):
    body = report["device_body_us"]
    stages = report["selected"]["stages"]
    return {"events": [{"name": " → ".join(s["stage_name"] for s in stages), "start_us": 0,
                        "duration_us": body, "details": {"stages": stages}}], "predicted_us": body,
            "amortized_us": report["predicted_us"], "policy": report["selected"]["strategy"]}


def executable_evidence(path, raw):
    symbols = {}
    with tarfile.open(path) as tar:
        for member in tar.getmembers():
            name = member.name.removeprefix("./")
            data = tar.extractfile(member).read()
            if fingerprint(data) != raw["compiler"][name]:
                raise ValueError(f"{name} differs from capture")
            if name.endswith(".ll"):
                for symbol, body in re.findall(r"(?ms)^define protected metaxgpu_kernel void @([^ (]+)(\(.*?^})", data.decode()):
                    loads = re.findall(r"\bload (?:volatile )?(<[^>]+>|i\d+|float), ptr addrspace\(1\).*?align (\d+)",body)
                    symbols[symbol] = {"target_llvm_global_load_sites": dict(Counter(f"{typ} align {a}" for typ,a in loads))}
    return symbols


def compare(manifest, previous, current, raw, capacity=False):
    old = {c["case_id"]: c["report"] for c in previous["cases"]}
    new = {c["case_id"]: c["report"] for c in current["cases"]}
    contracts = {c["case_id"]:c for c in manifest["cases"]}
    rows, summaries = [], []
    for case in raw["cases"]:
        key, dist = case["case_id"], case["distribution"]
        contract, reports = contracts[key], {"previous":old[key],"selected":new[key]}
        all_impls = case["implementations"]
        measurements = {name:measured(impl) for name,impl in all_impls.items()}
        times = {name:median(a["samples_us"]) for name,a in measurements.items()}
        summary = {"contract":key, "index_distribution":dist, "observed_ids_after_forecast":case["observed_ids"],
                   "body_us":times, "eager_over_selected":times["eager"]/times["selected"],
                   "selected_signed_error_pct":100*(new[key]["device_body_us"]/times["selected"]-1)}
        if "previous" in times:
            summary["previous_over_selected"]=times["previous"]/times["selected"]
            summary["previous_signed_error_pct"]=100*(old[key]["device_body_us"]/times["previous"]-1)
        summary["selected_mcpti"] = all_impls["selected"]["pmu"]["sdk_counts"]
        if "affine_ids_control" in times:
            direct = all_impls["affine_ids_control"]["pmu"]["sdk_counts"]
            measured_loads = summary["selected_mcpti"]["global_load_requests"]
            summary["remove_index_control"] = {"global_load_requests_removed":measured_loads-direct["global_load_requests"],
                                              "body_us_saved":times["selected"]-times["affine_ids_control"]}
        if "previous" in times:
            summary["old_to_new_schedule"] = {
                name: {"grid_ctas":all_impls[name]["config"]["grid"], "threads":all_impls[name]["config"]["threads"],
                       "global_load_requests":all_impls[name]["pmu"]["sdk_counts"].get("global_load_requests"),
                       "inst_executed":all_impls[name]["pmu"]["sdk_counts"].get("inst_executed")} for name in ("previous", "selected")}
        summaries.append(summary)
        lookup = [stage["row_lookup"] for stage in new[key]["selected"]["stages"] if stage.get("row_lookup")]
        table_issues = sum(sum(s["table_wave_loads_by_lane_bytes"].values()) for s in lookup)
        # Each operand has the output width. For one table the second operand is the dense/broadcast FP32 addend.
        packed = table_issues if len(lookup)==2 else 2*table_issues
        indices = sum(s["index_wave_loads"] for s in lookup)
        stores = sum(lookup[0]["table_wave_loads_by_lane_bytes"].values())
        for name, impl in all_impls.items():
            actual = measurements[name]
            if name=="eager":
                pred=_reference_timeline(new[key])
            elif name in reports:
                pred=native_prediction(reports[name])
            else:
                pred={"events":[],"predicted_us":None,"policy":MODES[name]}
            pairs = []
            if name=="selected":
                pairs = [other for other in ("previous","eager") if other in measurements]
            elif name in ("affine_ids_control","one_wave_cta"):
                pairs = ["selected"]
            actual["events"]=[{**ev,"lane_name":MODES[name]} for ev in actual["events"]]
            actual["comparison_events"]=[{**ev,"lane_name":MODES[other]} for other in pairs
                                         for ev in measurements[other]["events"]]
            sdk=impl["pmu"]["sdk_counts"]
            actual["details"].update(counters=sdk, pmu_issues=impl["pmu"]["issues"],observed_ids=case["observed_ids"],
                                     schedule=impl.get("config"),cpu_exact=impl["cpu_exact"],comparison=summary,
                                     integer_event_medians={k:v["median_total"] for k,v in impl["pmu"]["events"].items()})
            analysis=f"{DISTRIBUTIONS[dist]}，{MODES[name]} 的设备核体中位数为 {times[name]:.3f} µs。"
            if name in ("selected","one_wave_cta","affine_ids_control"):
                expected = (indices if name!="affine_ids_control" else 0)+packed
                actual["details"]["source_wave_ledger"]={"index":indices if name!="affine_ids_control" else 0,
                                                           "two_fp32_inputs":packed,"load_total":expected,"stores":stores}
                analysis+=(f" 源码预计 {expected} 条全局读请求、{stores} 条全局写请求，"
                           f"MCPTI 记录 {sdk.get('global_load_requests')} 条读、{sdk.get('global_store_requests')} 条写。")
            if name=="affine_ids_control":
                analysis+=(" 此控制用运行时起始 ID 和输出行号恢复同一连续地址，移除索引读，同时引入取模算术。"
                           "配对耗时包含两项变化。")
            if name=="selected":
                analysis+=f" 事前预报 {pred['predicted_us']:.3f} µs。相同契约的三个分布共用这份预报。"
            rows.append({"case_id":f"{key}-{dist}-{name}","op":f"{contract['op']} · {MODES[name]}",
                         "contract":contract, "shapes":{k:v["shape"] for k,v in contract["inputs"].items()},
                         "dtype":"FP32 / int64 IDs","actual":actual,"prediction":pred,"analysis":analysis})
    n=len(summaries)
    fields=("selected",) if capacity else ("selected","previous")
    mape={k:mean(abs(s[k+"_signed_error_pct"]) for s in summaries) for k in fields}
    eager_wins=sum(s["body_us"]["selected"]<s["body_us"]["eager"] for s in summaries)
    if capacity:
        timings = " / ".join(f"{v['body_us']['selected']:.3f}" for v in summaries)
        unique = " / ".join(str(v["observed_ids_after_forecast"]["ids"]["distinct"]) for v in summaries)
        estimate = current["cases"][0]["report"]["device_body_us"]
        text = (f"单独留出的 11521×257 FP32 查表。全表乱序、八行热点和顺序的不同 ID 数为 {unique}，"
                f"原生核体中位数为 {timings} µs，源码事前估计均为 {estimate:.3f} µs。")
    else:
        wins=sum(s["body_us"]["selected"]<s["body_us"]["previous"] for s in summaries)
        text=(f"三种推理查表在三种 ID 分布上配对。每 wave 管一行或行内分片的新策略在 {wins}/{n} 组快于原策略，"
              f"{eager_wins}/{n} 组快于 eager。按算子和分布等权，原策略对自身实现的核体 MAPE 为 "
              f"{mape['previous']:.2f}%，新策略为 {mape['selected']:.2f}%。")
    notes = []
    if capacity:
        affine = next(s for s in summaries if s["index_distribution"]=="run")
        gain = affine["remove_index_control"]
        notes.append(f"连续访问控制取消了 {gain['global_load_requests_removed']} 条索引读请求，"
                     f"但核体比保留索引的实现长 {-gain['body_us_saved']:.3f} µs。"
                     "去除索引读同时引入地址计算。这组三分布的数据不支持按每条 ID 请求收取恒定耗时，也不足以把热点换算成固定折扣。")
    else:
        notes.append("单表均小于 8 MiB L2。同一套策略在乱序、八热点和顺序访问间的核体中位数最多相差 0.256 µs。"
                     "连续地址对照准确减少 173 / 257 / 226 条索引读请求，三组均快一个计时刻度。")
        notes.append("三个乱序用例中，新实现发出了更多全局读请求，但 6 / 10 / 6 个 CTA 增至 22 / 33 / 57 个，"
                     "执行指令从 31918 / 18310 / 18099 降至 9888 / 11628 / 6110。每 wave 读一行和向量尾部处理同时发生变化。")
    notes.extend([
        "每个契约的三种 ID 共享相同表值和事前预测。输入签名能限定最多首次触碰多少不同行，真实 ID 的频率只在采集后记录。",
        "Kineto 使用交替提交的 9 次调用，核体取每次关联设备活动之和的中位数。MCPTI 为另外清缓存重放的整条实现。"
        "连续地址控制按行计算同一 ID。每 CTA 单 wave 控制保留线程到数据的映射，单独改变 CTA 内拥有行数与并行网格。"])
    return {"round_id":ROUND,"device":raw["device"],"description":text,"notes":notes,
        "seed": manifest["seed"], "forecast_completed_at":[previous["completed_at"],current["completed_at"]],
        "compile_and_runtime":{k:v for k,v in raw.items() if k!="cases"},
        "paired_results":summaries,"selected_implementation_mape_pct":mape,"cases":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal",action="store_true")
    parser.add_argument("--capacity",action="store_true")
    args=parser.parse_args()
    if args.capacity:
        ROUND="gather-capacity-98733"
    paths=[EVIDENCE/(ROUND+s) for s in ("-manifest.json","-before.json","-after.json","-raw.json.gz")]
    if args.capacity:
        paths[2]=paths[1]
    manifest,previous,current,raw=map(read_json,paths)
    if any(raw["signed"][p.name]!=fingerprint(p.read_bytes()) for p in paths[:3]):
        raise ValueError("Signed input or forecast differs from device capture")
    data=compare(manifest,previous,current,raw,args.capacity)
    search_replay = EVIDENCE/"gather-98733-single-wave-search-replay.json"
    if search_replay.exists():
        replay = read_json(search_replay)
        data["post_capture_candidate_expansion"] = {"computed_at":replay["computed_at"],
                                                     "model_sha256":replay["model_sha256"],
                                                     "estimates":replay["cases"][ROUND],
                                                     "scope":"补入最小合法的单 wave CTA 后单独回放。初次事前成绩和执行方案保留。"}
    data["raw_file"]=paths[3].name
    data["raw_sha256"]=fingerprint(paths[3].read_bytes())
    archive=EVIDENCE/(ROUND+"-compiler.tgz")
    if archive.exists():
        data["target_llvm"]=executable_evidence(archive,raw)
        data["compiler_archive_sha256"]=fingerprint(archive.read_bytes())
    write_json(ROOT/"build/operator_rounds"/(ROUND+".json"),data)
    if args.journal:
        journal=EVIDENCE/"iteration-journal.json"
        entries=read_json(journal)
        entries.pop(ROUND,None)
        write_json(journal,{ROUND:data["description"],**entries})
    print(data["description"])
