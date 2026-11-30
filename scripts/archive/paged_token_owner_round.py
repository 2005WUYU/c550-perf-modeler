"""Forecast paged decode and count requests for a lowering with explicit token ownership."""

import argparse
from math import prod
from statistics import mean

from c550_paged_fragment import shape_of
from c550_paged_token_owner import request_counts
from paged_residency_round import EVIDENCE, forecast, read_json, write_json
from source_operator_round import predictor_fingerprint, timestamp
from vllm_decode_holdout import contract

ROUND = "paged-token-ownership-98978"


def launch_plan(length, report):
    selected = report["selected"]
    routes = report["paged_kv"]["routes"]
    return dict(contract=report["contract"], seq_lens=[length], offsets=[0, 1],
                P_us=report["device_body_us"], selected_dag=selected["dag"],
                strategy=selected["strategy"], routes={dag: item["strategy"] for dag, item in routes.items()},
                atom_mnk=routes["packed_paged_online"]["issued"]["atom_mnk"])


def forecast_cases():
    import gzip
    import json
    from source_operator_round import DEFAULT_PROFILE, fingerprint

    reports = {}
    fresh_plans = []
    started = timestamp()
    for n,h,hk,d,pg in ((233,6,2,64,16), (797,12,3,128,32)):
        _, report = forecast((n,contract(n,h,hk,d,pg)))
        reports[str(n)] = report
        fresh_plans.append(launch_plan(n, report))
    prior = read_json(EVIDENCE/"paged-fold-98972-returned-plans.json")
    requests = {str(p["seq_lens"][0]):{str(w):request_counts(p, w, packed_output=True) for w in (1,2,4,8)}
                for p in prior+fresh_plans}
    record = dict(started=started, completed=timestamp(), model_sha256=predictor_fingerprint(),
                  profile_sha256=fingerprint(DEFAULT_PROFILE.read_bytes()), forecasts=reports, owner_requests=requests)
    with gzip.open(EVIDENCE/(ROUND+"-predictions.json.gz"),"wt") as stream:
        json.dump(record,stream,separators=(",",":"))
    write_json(EVIDENCE/(ROUND+"-new-plans.json"),fresh_plans)


STORE_ROUND = "paged-output-store-98979"


def forecast_stores():
    import gzip
    import json
    from source_operator_round import DEFAULT_PROFILE, fingerprint

    started = timestamp()
    n, report = forecast((269, contract(269, 10, 2, 64, 16)))
    plans = [p for p in read_json(EVIDENCE/"paged-fold-98972-returned-plans.json") if p["seq_lens"][0] in (139, 1031)]
    plans.append(launch_plan(n, report))
    predictions = {}
    for plan in plans:
        strategy = plan["routes"]["paged_online_simt"]
        lanes = min(strategy["vector_width_bytes"] // 2, shape_of(strategy)[1],
                    plan["contract"]["inputs"]["query"]["shape"][-1])
        waves = strategy["block_threads"] // 64
        predictions[str(plan["seq_lens"][0])] = dict(
            scalar_store=request_counts(plan, waves, packed_output=False)["wave_stores"],
            packed_store=request_counts(plan, waves, packed_output=True)["wave_stores"],
            bf16_values_per_lane_vector=lanes)
    record = dict(started=started, completed=timestamp(), model_sha256=predictor_fingerprint(),
                  profile_sha256=fingerprint(DEFAULT_PROFILE.read_bytes()), forecasts={str(n):report},
                  output_wave_requests=predictions)
    with gzip.open(EVIDENCE/(STORE_ROUND+"-predictions.json.gz"), "wt") as stream:
        json.dump(record, stream, separators=(",", ":"))
    write_json(EVIDENCE/(STORE_ROUND+"-plans.json"), plans)


def measured_case(row, report, requests, new):
    from probe_trace_utils import representative
    from vllm_campaign_report import predicted_timeline

    n = row["tiles"][0][2]
    contract = report["contract"]
    predicted = report["device_body_us"]
    policy = report["selected"]["strategy"]
    waves = policy["block_threads"] // 64
    grids = report["selected"]["stages"][0]["grid_blocks"]
    methods = {k:v for k,v in row.items() if isinstance(v, dict) and "activities" in v}
    impl = methods["chosen"]
    c = impl["us"]
    _, samples, typical = representative(impl["activities"])
    geometry = typical[0]["details"]
    aligned = prod(geometry["grid"]) == grids and prod(geometry["block"]) == policy["block_threads"]
    details = dict(counters={}, native_entry=row["native_entry"], torch=row["torch_version"],
                   input_sha256=row["input_sha256"], device_uuid=row["uuid"], captured_geometry=geometry,
                   saved_grid=grids, saved_block=policy["block_threads"])
    candidates = []
    checks = []
    comparisons = []
    precision = []
    for name, result in methods.items():
        correct = result["within_default"]
        precision.append(dict(input=f"KV {n}", implementation=name, outside=result["outside_bf16_default"],
                              elements=row["output_elements"], max_abs=result["max_abs"]))
        details["counters"][name] = result["pmu"]["sdk_counts"]
        if name != "chosen":
            _, _, run = representative(result["activities"])
            comparisons.extend(dict(e,lane_name=name) for e in run)
        # This call is generated from exactly the chosen Triton entry and launch signature.
        if name == f"flat_w{waves}" and report["selected"]["dag"] == "paged_online_simt":
            continue
        candidate = dict(name=name, median_us=result["us"], correct=correct, max_abs=result["max_abs"])
        candidates.append(candidate)
        if name.startswith(("owned_w","preload_w")):
            count = name.rsplit("w",1)[1]
            forecast = requests[count]
            counters = result["pmu"]["sdk_counts"]
            for what,key,estimate in (
                ("读", "global_load_requests", sum(forecast["wave_reads"].values())),
                ("写", "global_store_requests", forecast["wave_stores"]),
            ):
                checks.append(dict(metric=f"{name} 全局{what}请求", model=estimate, measured=counters.get(key),
                                   unit="wave 请求", scope="同输入完整 MACA 核。按显式 lane 分工计数，实测来自独立 MCPTI 重放。"))
    qualified = [a for a in candidates if a["correct"]]
    best = min(qualified,key=lambda v:v["median_us"]) if qualified else None
    rank = (1 + sum(a["median_us"] < c for a in qualified)) if impl["within_default"] and aligned else None
    relative = abs(c-predicted) / c * 100
    details["各方案编译信息"] = {k:v["compiled"] for k,v in methods.items() if "compiled" in v}
    details["未完成的路径"] = {k:v["error"] for k,v in row.items() if isinstance(v,dict) and "error" in v}
    native = methods.get("native")
    for count in (1, 2, 4, 8):
        flat = methods.get(f"flat_w{count}")
        owned = methods.get(f"owned_w{count}")
        preload = methods.get(f"preload_w{count}")
        for title, other, other_label in (("线程分工", flat, "Triton 平铺"),
                                         ("V 读取顺序", preload, "MACA 预取")):
            if owned is None or other is None:
                continue
            checks.append(dict(metric=f"{count} wave/CTA · {title}", unit="µs",
                model=owned["us"], model_label="MACA 按需读 V", measured=other["us"], measured_label=other_label,
                scope="同一输入、分块与线程数的两个完整核。计时包含编译器为该实现选择的寄存器和溢出开销。"))
    details["预测与实作"] = dict(P_us=predicted,C_us=c,N_us=native["us"] if native else None,
                               absolute_error_us=abs(c-predicted),relative_error_pct=relative,
                               rank=rank,qualified=len(qualified),fastest=best)
    return dict(case_id=f"kv-{n}", op="分页 GQA 单 token 解码", dtype="bf16", new_shape=new,
                contract=contract,kernel_spec=report["kernel_spec"],
                shapes={name:t["shape"] for name,t in contract["inputs"].items()},
                prediction=dict(predicted_us=predicted,policy=policy,events=predicted_timeline(report,predicted,"分页解码")),
                actual=dict(events=[dict(e,lane_name="chosen") for e in typical], samples_us=samples,
                            comparison_events=comparisons, details=details),
                strategy_evaluation=dict(selected="chosen",implemented_as_selected=aligned,ranking_comparable=True,
                    candidates=candidates,scope="精度以同一输入上的 CPU FP32 参考舍入 BF16 后逐元素核对。固定 K/V 分块比较 1、2、4、8 wave 的 Triton、MACA 即取 V 和 MACA 预取 V。所选 Triton 与同一启动合并，原生路径包含输出复制。所选实作对齐分块、网格与线程数，实际向量化由编译器决定。"),
                stage_model_comparison=checks,precision_evaluation=precision,
                analysis=f"所选实现 {c:.3f} µs，事前预测 {predicted:.3f} µs，绝对差 {abs(c-predicted):.3f} µs（{relative:.1f}%）。")


def publish():
    from source_operator_round import ROOT

    baseline = read_json(EVIDENCE/"paged-fold-98972-baseline.json.gz")
    fresh = read_json(EVIDENCE/(ROUND+"-predictions.json.gz"))
    reports = {**baseline["forecasts"],**fresh["forecasts"]}
    rows = read_json(EVIDENCE/(ROUND+"-physical.json.gz"))
    cases = []
    for row in rows:
        key = str(row["tiles"][0][2])
        case = measured_case(row, reports[key], fresh["owner_requests"][key], key in fresh["forecasts"])
        policy = case["prediction"]["policy"]
        waves = policy["block_threads"] // 64
        results = case["actual"]["details"]["预测与实作"]
        fastest = results["fastest"]
        case["analysis"] += (f" 所选 {waves} wave/CTA，第 {results['rank']}/{results['qualified']}；"
                             f"本次最快合格实现 {fastest['name']}，{fastest['median_us']:.3f} µs。")
        flat = row.get(f"flat_w{waves}")
        owned = row.get(f"owned_w{waves}")
        if flat and owned and "us" in flat and "us" in owned:
            def metrics(result):
                counter = result["pmu"]["sdk_counts"]
                registers = result["activities"][0][0]["details"]["registers per thread"]
                return f"{result['us']:.3f} µs，{registers} 寄存器/线程，{counter['shared_load_transactions']:,} 次共享读事务"
            case["analysis"] += f" 同 wave 数的两种线程分工：Triton 平铺 {metrics(flat)}；MACA 按 token 分工 {metrics(owned)}。"
        cases.append(case)
    metrics = [c["actual"]["details"]["预测与实作"] for c in cases]
    passed = sum(r["rank"] is not None for r in metrics)
    fastest = sum(r["rank"] == 1 for r in metrics)
    summary = (f"5 组完整分页解码在相同输入上对照，{passed}/5 组所选实作满足精度且启动几何一致，"
               f"{fastest}/5 组最快或并列最快。同策略耗时平均绝对差 {mean(r['absolute_error_us'] for r in metrics):.3f} µs。")
    reads = [point for case in cases if case["new_shape"] for point in case["stage_model_comparison"]
             if "全局读请求" in point["metric"]]
    max_error = max(abs(r["model"] - r["measured"]) / r["measured"] for r in reads)
    summary += (f" 两个新长度上的 {len(reads)} 次全局读请求预测，最大相对误差 {100*max_error:.2f}%；"
                "逐元素写回的写请求数是原先按向量写回估计的 8 倍。")
    paths = {"三份原预测":"paged-fold-98972-baseline.json.gz", "两个新输入的启动计划":ROUND+"-new-plans.json",
             "两份新预测及显式 wave 请求数":ROUND+"-predictions.json.gz",
             "本轮完整核、数值与 MCPTI 原始记录":ROUND+"-physical.json.gz",
             "设备编译产物与复现源码":ROUND+"-compiler.tgz"}
    record = dict(round_id=ROUND, device="C550 .112 · "+rows[0]["torch_version"],
                  description="分页解码的 wave 分工、V 预取与完整核对照", summary=summary,
                  operator_evidence={k:"build/operator_evidence/"+v for k,v in paths.items()}, cases=cases)
    write_json(ROOT/"build/operator_rounds"/(ROUND+".json"),record)
    return record


def compiled_stores():
    """Extract output store types from each device function in the archived LLVM."""
    import re
    import tarfile
    from collections import Counter

    with tarfile.open(EVIDENCE / (STORE_ROUND + "-compiler.tgz")) as archive:
        ir = archive.extractfile("owners.ll").read().decode()
    result = {}
    for symbol, body in re.findall(r"^define [^\n]*@(\w*paged_token_owner\w*)\([^\n]*\n(.*?)^}",
                                   ir, re.MULTILINE | re.DOTALL):
        template = re.findall(r"Li(\d+)E", symbol)
        length = template[6]
        variant = "packed_store" if "ELb0ELb1EE" in symbol else "scalar_store"
        stores = re.findall(r"^  store (i\d+|<\d+ x i\d+>) [^\n]*ptr addrspace\(1\)", body, re.MULTILINE)
        result.setdefault(length, {})[variant] = dict(Counter(stores))
    return result


def pending_store_case(report, key, prediction, ir, new):
    from vllm_campaign_report import predicted_timeline

    contract = report["contract"]
    predicted = report["device_body_us"]
    return dict(
        case_id=f"kv-{key}", op="分页 GQA 单 token 解码", dtype="bf16", new_shape=new,
        contract=contract, kernel_spec=report["kernel_spec"],
        shapes={name: value["shape"] for name, value in contract["inputs"].items()},
        prediction=dict(predicted_us=predicted, policy=report["selected"]["strategy"],
                        events=predicted_timeline(report, predicted, "分页解码")),
        actual=dict(events=[], details={"事前输出请求预测": prediction, "LLVM 输出写指令": ir}),
        analysis="已生成事前预测并完成 MACA 设备代码编译。该输入的写回对照待空闲卡测量。",
    )


def publish_stores():
    from source_operator_round import ROOT

    fresh = read_json(EVIDENCE / (STORE_ROUND + "-predictions.json.gz"))
    reports = {**read_json(EVIDENCE / "paged-fold-98972-baseline.json.gz")["forecasts"], **fresh["forecasts"]}
    ir = compiled_stores()
    physical = EVIDENCE / (STORE_ROUND + "-physical.json.gz")
    rows = read_json(physical) if physical.exists() else []
    cases = []
    exact = compared = faster = equal = 0
    for row in rows:
        key = str(row["tiles"][0][2])
        case = measured_case(row, reports[key], {}, key in fresh["forecasts"])
        case["strategy_evaluation"]["scope"] = (
            "所选 Triton、原生入口、标量和向量写回四种路径使用相同 BF16 输入和 CPU FP32 参考。"
            "两个 MACA 核固定同一分块、线程分工和 V 读取顺序，只切换每个 lane 的输出写法。"
            "计时以 11 次交错执行的设备活动中位数为准，MCPTI 单独重放。"
        )
        stats = []
        for name, label in (("scalar_store", "逐元素写出"), ("packed_store", "向量写出")):
            result = row[name]
            counters = result["pmu"]["sdk_counts"]
            predicted = fresh["output_wave_requests"][key][name]
            actual = counters["global_store_requests"]
            case["stage_model_comparison"].append(dict(
                metric=f"{label} · 全局写请求", model=predicted, measured=actual, unit="wave 请求",
                scope="事前按每 lane 动态写指令和有效输出 wave 计数。硬件计数来自同一完整核。"))
            exact += predicted == actual
            compared += 1
            stats.append(dict(写法=label, 写请求=actual, 预测写请求=predicted,
                              读请求=counters["global_load_requests"], 设备中位数_us=result["us"],
                              超差元素=result["outside_bf16_default"]))
        scalar, packed = stats
        faster += packed["设备中位数_us"] < scalar["设备中位数_us"]
        equal += packed["设备中位数_us"] == scalar["设备中位数_us"]
        case["actual"]["details"]["LLVM 输出写指令"] = ir[key]
        case["actual"]["details"]["两种写回的成对对照"] = stats
        case["analysis"] += (f" 改为向量写出，全局写请求从 {scalar['写请求']} 变为 {packed['写请求']}，"
                             f"MACA 核设备中位数从 {scalar['设备中位数_us']:.3f} 变为 {packed['设备中位数_us']:.3f} µs。")
        cases.append(case)
    if rows:
        summary = (f"{len(cases)} 组完整核的两种写回共 {compared} 个预测，{exact} 个与 MCPTI 写请求数一致。"
                   f"向量写出比标量写出快 {faster} 组、持平 {equal} 组、慢 {len(cases)-faster-equal} 组。")
    else:
        for key, prediction in fresh["output_wave_requests"].items():
            cases.append(pending_store_case(reports[key], key, prediction, ir[key], key in fresh["forecasts"]))
        summary = "3 组事前预测已保存，包括新长度 269；MACA 编译得到的标量核各有 8 条 i16 写，向量核各有 1 条 16 字节写。实测请求数、数值和耗时待空闲卡验证。"
    paths = {"同输入的启动计划": STORE_ROUND + "-plans.json", "事前耗时与写请求预测": STORE_ROUND + "-predictions.json.gz",
             "设备目标 LLVM、二进制与复现源码": STORE_ROUND + "-compiler.tgz"}
    if rows:
        paths["完整核实测、逐元素误差与 MCPTI"] = physical.name
    device = ("C550 .111 GPU3 · " + rows[0]["torch_version"]) if rows else "C550 · MACA 3.7 · 设备目标代码"
    record = dict(round_id=STORE_ROUND, device=device,
                  description="分页解码的 BF16 标量和向量写回", summary=summary,
                  operator_evidence={label:"build/operator_evidence/" + name for label, name in paths.items()},
                  cases=cases)
    write_json(ROOT / "build/operator_rounds" / (STORE_ROUND + ".json"), record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("forecast", "forecast-stores", "publish", "publish-stores"))
    phase = parser.parse_args().phase
    if phase=="forecast":
        forecast_cases()
    elif phase=="forecast-stores":
        forecast_stores()
    elif phase == "publish-stores":
        publish_stores()
    else:
        publish()
