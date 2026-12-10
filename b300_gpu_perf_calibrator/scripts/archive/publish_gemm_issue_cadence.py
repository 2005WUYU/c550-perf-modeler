"""Publish the old residual, two prospective GEMMs, and the revised old-shape search."""
import gzip
from hashlib import sha256
import json
import re

from gemm_issue_cadence_round import EVIDENCE, ROUND, archive
from gemm_overlap_round import comparison, fixed_price, instance, measured_pair, published
from publish_gemm_pipeline_residual import candidate, compact


def read(label):
    with gzip.open(archive(label)) as file:
        return json.load(file)


def raw_case(cases, dims):
    return next(row for row in cases if row["dims"] == dims)


def measurements(plan, primary, stable, additional=None):
    """Keep the primary timing whenever the same method has a separate witness run."""
    runs = {**stable["timings"], **primary["timings"]}
    checked = {name:(candidate(name,row,stable["numeric"]), stable["witnesses"])
               for name,row in stable["timings"].items()}
    for name in primary["numeric"]["gaussian"]:
        tests = stable["witnesses"] if name in stable["timings"] else []
        checked[name] = (candidate(name,runs[name],primary["numeric"]),tests)

    if additional:
        extra, witness = additional
        for name, row in extra["timings"].items():
            if name in runs:
                continue
            runs[name] = row
            checked[name] = (candidate(name,row,extra["numeric"]),witness["witnesses"])

    configs = plan["programs"]
    scores = []
    for name,(item,points) in checked.items():
        item["seeded_distributions_correct"] = item["correct"]
        witness_name = name
        # Some wait controls are exact aliases of the same compiled function
        # captured with the same seed and ABI.
        if not points and configs.get(name) == configs.get("selected"):
            points,witness_name = stable["witnesses"],"selected"
        tested = [point["methods"][witness_name] for point in points if witness_name in point["methods"]]
        item["cancellation_witnesses"] = len(tested)
        item["cancellation_correct"] = sum(result["correct"] for result in tested)
        if item["correct"]:
            item["correct"] = all(result["correct"] for result in tested) if tested else None
        scores.append(item)
    return runs,scores


def selected_isa_evidence(mode, measured):
    """Join the actual Kineto function's full template tuple to its device symbol."""
    capture = "cadence" if mode == "reselected" else mode
    raw = read(capture+"-isa")["functions"]
    signature = measured["representative"][0]["name"].split("<",1)[1].split(">",1)[0]
    expected = [int(term.strip()) for term in signature.replace("true","1").replace("false","0").split(",")]
    for symbol, item in raw.items():
        params = [int(value.replace("n","-")) for value in re.findall(r"L[bi](n?[0-9]+)E",symbol)]
        if params == expected:
            return dict(symbol=symbol, symbol_bytes=item["symbol_bytes"], device_code_sha256=item["executable_sha256"],
                        reassembled_bytes_match=item["matching_bytes"], assembly_mnemonics=(
                            item["mnemonics"] if item["matching_bytes"] else None))


def assemble(plan, primary, stable, manifest, mode, *, additional=None):
    runs,scores = measurements(plan,primary,stable,additional)
    report = plan["report"]
    p = report["device_body_us"]
    measured = runs["selected"]["median_us"]
    native = runs["native"]["median_us"]
    loop = report["selected"]["stages"][0]["matrix_loop"]
    gpu = runs["selected"]["counters"]["sdk_counts"]
    feed = loop["shared_operand_issue"]
    ready = loop["producer_schedule"]
    stages = [
        comparison("同一所选核的事前预测与设备活动",p,measured,"µs",
                   "输入均为连续 BF16，权重形状 [N,K]，权重矩阵在点积中转置。"),
        comparison("global load 请求",sum(loop["global_wave_loads_by_lane_bytes"].values()),
                   gpu["global_load_requests"],"wave 请求","模型的指令请求与 MCPTI 的 SDK 计数。"),
        comparison("shared 操作数读取",feed["feed_candidates"][feed["selected_feed"]]["wave_reads"],
                   gpu["shared_load_transactions"],"wave 请求","所选 packed 或标量供数实现。"),
    ]
    if mode == "old":
        stages[0]["scope"] = "引用 98961 的事前时间；本轮使用原种子与原实现复测。"
        for name, label in (("address_and_wait","空地址循环与等待"),("real_copy","仅真实 BSM 装载与等待"),
                            ("real_shared_feed","加上真实 shared 操作数读取"),("selected","完整核")):
            paired = "wait_2" if name=="selected" else name+"_paired"
            stages.append(measured_pair(label,runs[name]["median_us"],runs[paired]["median_us"],"µs",
                                        "同一网格，保持地址、同步策略以外的控制项；诊断核单独编译。",
                                        "逐面板等待实测","成对等待实测"))
        stages.append(measured_pair("完整 K 面板边界判断提取",measured,runs["fast_interiors"]["median_us"],
                                    "µs","同一策略，同一 K 尾处理。仅完整面板把向量分支提出循环。",
                                    "原实现实测","优化实现实测"))
        revised = fixed_price(report)
        stages.append(comparison("新物理档案对原分块的事后重算",revised["body_us"],measured,
                                 "µs","对原 selected 计价；未把重新搜索结果算在此项。"))
        model = revised["matrix_loop"]["producer_cohort_service"]
        stages.append(comparison("生产者网格服务",model["grid_service_us"],runs["real_copy"]["median_us"],
                                 "µs","模型只计完整面板服务，实测包括入口、K 尾、地址和输出。"))
    else:
        model = loop.get("producer_cohort_service")

    best = min((item for item in scores if item["correct"] is True), key=lambda item:item["median_us"])
    selected_score = next(item for item in scores if item["name"] == "selected")
    native_score = next(item for item in scores if item["name"] == "native")
    ordered = {k:v["median_us"] for k,v in runs.items() if k == "selected" or k.startswith("wait_")}
    nums = {k:{"correct":v["correct"],"value":v["value"],"other_nonzero":v["other_nonzero"]}
            for k,v in stable["witnesses"][0]["methods"].items()}
    note = (f"模型 {p:.3f} µs，原生 {native:.3f} µs，所选 {measured:.3f} µs，"
            f"所选绝对误差 {abs(measured-p):.3f} µs。高斯输入上所选 {selected_score['violations'][0]} 个元素超过容差，"
            f"原生 {native_score['violations'][0]} 个。原生与所选在 k=0/16/32 的三个贡献下均输出 "
            f"{nums['selected']['value']:g}，参考为 1。")
    details = dict(comparison_scope=mode,solver_plan_sha256=sha256(archive(manifest).read_bytes()).hexdigest(),
                   prediction_created=read(manifest)["created"],selected_lowering=plan["programs"]["selected"],
                   producer_schedule=ready, grid_cadence=model, numerical_oracle="CPU FP64 pointwise dot rounded to BF16",
                   passed_all_distributions_and_witnesses=best, numeric=primary["numeric"],
                   first_sparse_witness=nums, witnesses=stable["witnesses"], alternative_numeric=stable["numeric"],
                   waiting_policy_timings_us=ordered, timings={k:compact(v) for k,v in runs.items()},
                   selected_device_symbol=selected_isa_evidence(mode,runs["selected"]),
                   signed_vs_selected_us=round(p-measured,3),
                   global_request_counter_scope="SDK global, shared and L2 transaction counts; no DRAM-byte conversion.")
    if additional:
        control_run = additional[0]
        details["separate_wait_control_native_anchor_us"] = control_run["timings"]["native"]["median_us"]
        details["wait_control_sampling"] = "Wait controls added in a separate rotated trace on the same device and seed."
    if mode == "reselected":
        stages.append(measured_pair("旧分块的完整面板优化与最终所选",runs["old_fast_paired"]["median_us"],
                                    measured,"µs","本次同时采集、相同快路径，旧参考为成对等待。",
                                    "原 K64 实测","重选 K128 实测"))
    data = instance(plan,dict(profiles=runs),scores,note,details,stages)
    data["case_id"] += "-" + mode
    data["new_shape"] = mode == "fresh"
    data["strategy_evaluation"]["scope"] = (
        "独立比较时间、等待节拍和数值。正确性覆盖固定种子的高斯、小整数、15种稀疏抵消；"
        "没有稀疏测试的通过项标为数值未完整核验，有限样本不构成对任意 BF16 输入的证明。")
    return data


def main():
    cases = []
    secondary = read("cadence-replay")["cases"]
    secondary_wit = read("cadence-witness")["cases"]
    for mode in ("old","fresh"):
        plans = read(mode+"-plans")["cases"]
        captured = read(mode+"-replay")["cases"]
        witness = read(mode+"-witness")["cases"]
        for plan,raw,wit in zip(plans,captured,witness,strict=True):
            additional = None
            if mode == "fresh" and plan["dims"] in [row["dims"] for row in secondary]:
                additional = raw_case(secondary,plan["dims"]),raw_case(secondary_wit,plan["dims"])
            cases.append(assemble(plan,raw,wit,mode+"-plans",mode,additional=additional))
    revised = raw_case(read("cadence-plans")["cases"],[93,1840,2376])
    cases.append(assemble(revised,raw_case(secondary,revised["dims"]),
                          raw_case(secondary_wit,revised["dims"]),"cadence-plans","reselected"))
    published(ROUND,"GEMM 全网格面板供数与累加精度",
              "M93 完整核 36.352 µs，仅真实装载与等待即 35.840 µs。两个新契约事前预测均低于所选实现。",[
              "负责取数的波、同一地址在 CTA 之间的复用、K 地址推进和同步节拍一同决定生产者耗时。"
              "3000 组独立微探针含 600 个盲测网格点，另用一份单独编译的 120 组数据验证。耗时按整个网格实测形成表，"
              "与其它资源需求按最大值合成，未用 GEMM 的整核耗时标定。",
              "M93 有 174 个 CTA，每 CTA 八个 wave。完整内部块仅四个 wave 各执一个 16×16 输出片，"
              "八个 wave 均经历 38 次就绪同步。原生为 87 CTA、256 线程、32 KiB shared、165 寄存器/线程。"
              "原生与所选的 global 请求分别为 41280 和 52212。",
              "原 M93 逐面板策略重算为 22.774 µs；最终搜索改选 K128，预测 18.379 µs，实作 24.064 µs，原生 20.480 µs。三者的精度结果分别核对。",
              "M93 原实现和 M89 所选的设备码可逐字节对应重汇编。M187 所选和 M93 重选的重汇编未逐字节复现，明细只引用其执行符号、资源与 MCPTI 计数。",
              "三个 BF16 精确乘积 +2³⁰、+1、−2³⁰ 的参考结果为 1。不同间隔与次序共 15 项，"
              "同时检查了整个输出。标量 FP32 Neumaier 与 FP64 是本轮达到全部检查的实现。"
              "典型样本数值、算术反例、运行时间和等待节拍的比较单独保留。",
              "第一项沿用历史预测；第二、三项为事前求解的未测形状；最后一项在同一 M93 输入上重新搜索、落地和计时。"
              ],cases)


if __name__ == "__main__":
    main()
