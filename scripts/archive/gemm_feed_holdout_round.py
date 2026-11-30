"""Prepare and publish independent projections for the C550 GEMM feed model."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from c550_grouped_pipeline_98731 import panel_variant
from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, timestamp
from vllm_gemm_replay import lower_panels
from vllm_predict_contracts import predict

ROUND = "gemm-feed-holdout-98953"
EVIDENCE = ROOT / "build/operator_evidence"


def evidence(kind):
    return EVIDENCE / f"{ROUND}-{kind}.json.gz"


def prepare():
    cases = []
    for m, n, k, seed in ((121, 1728, 1856, 98953), (73, 1936, 1216, 98954)):
        contract = dict(code="def projection(x,weight):\n    return F.linear(x,weight)",
                        inputs=dict(x=dict(shape=[m, k], dtype="bf16"),
                                    weight=dict(shape=[n, k], dtype="bf16", role="weight")),
                        outputs=dict(shape=[m, n], dtype="bf16"),
                        precision=dict(min_acc_dtype="fp32", atol=1e-5, rtol=.016))
        _, report = predict(("GEMM", contract, DEFAULT_PROFILE))
        cfg, _, _ = lower_panels(report, (m, n, k))
        alternatives = {"selected": cfg}
        for group in sorted({1, cfg[20], cfg[4]}):
            for output_store, layout in (("scalar", 0), ("packed", 3)):
                variant = list(cfg)
                variant[20], variant[14] = group, layout
                tag = ("rolling" if group == 1 else f"grouped{group}") + "_" + output_store
                alternatives[tag] = variant
                if group > 1 and group == cfg[4] and layout == 0:
                    alternatives["grouped_wait_between"] = panel_variant(variant, wait_between=True)
        cases.append(dict(dims=[m,n,k], seed=seed, contract=contract, report=report, programs=alternatives))
    document = dict(created_utc=timestamp(), model_sha256=predictor_fingerprint(),
                    profile_sha256=sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(), cases=cases)
    with gzip.open(evidence("plans"), "wt") as dest:
        json.dump(document, dest, separators=(",", ":"))
    for c in cases:
        print(c["dims"], c["report"]["device_body_us"], c["programs"]["selected"])


def read(kind):
    with gzip.open(evidence(kind), "rt") as src:
        return json.load(src)


def summarize():
    from gemm_overlap_round import comparison, instance, measured_pair, published

    plan, replay, numeric, isa = (read(key) for key in ("plans", "replay", "reachable", "isa"))
    body = json.loads((EVIDENCE / f"{ROUND}-body.json").read_bytes())
    cases = []
    for source, raw, reference in zip(plan["cases"], replay["cases"], numeric["cases"], strict=True):
        m, n, k = source["dims"]
        stage = source["report"]["selected"]["stages"][0]
        loop = stage["matrix_loop"]
        cfg = source["programs"]["selected"]
        runs = dict(raw["profiles"], **reference["profiles"])
        candidates = []
        for name, timing in runs.items():
            if name in raw["profiles"]:
                values = [raw["numeric"][name], raw["integer"][name]]
            else:
                values = [reference["numeric"][kind][name] for kind in ("gaussian", "integer")]
            candidates.append(dict(name=name, median_us=timing["median_us"],
                                   correct=all(v["finite"] and not v["outside_tolerance"] for v in values),
                                   numeric_distributions=["gaussian", "integer"],
                                   violations=[v["outside_tolerance"] for v in values]))
        counts = {tag: row["counters"]["sdk_counts"] for tag, row in raw["profiles"].items()}
        stores = loop["global_output_store_issue"]
        operand = loop["shared_operand_issue"]
        feed = operand["feed_candidates"][operand["selected_feed"]]
        stages = [
            comparison("选定 shared 操作数读取", feed["wave_reads"], counts["selected"]["shared_load_transactions"],
                       "wave 指令", f"{operand['selected_feed']}，MCPTI两次中位"),
            comparison("选定全局输出写回", stores["outputs"][0]["scalar_requests"]["2"],
                       counts["selected"]["global_store_requests"], "wave 指令", "scalar BF16，MCPTI两次中位"),
            comparison("选定全局输入请求", sum(loop["global_wave_loads_by_lane_bytes"].values()),
                       counts["selected"]["global_load_requests"], "wave 指令", "从输入的物理步长、地址对齐推导"),
            comparison("整核", source["report"]["device_body_us"], runs["selected"]["median_us"], "µs",
                       "事前 KernelSpec 与同一所选代码的未插桩设备耗时"),
            measured_pair("同面板分组：输出写回事务", counts["grouped2_scalar"]["global_store_requests"],
                          counts["grouped2_packed"]["global_store_requests"], "wave 指令",
                          "packed 增加两次寄存器跨 lane shuffle", "scalar实测", "packed实测"),
            measured_pair("同四槽：每组面板数", runs["rolling_scalar"]["median_us"], runs["grouped2_scalar"]["median_us"],
                          "µs", "单面板滚动及双面板双 bank 交替", "每面板等待实测", "每两面板等待实测"),
            measured_pair("同四槽、四面板组：等待位置", runs["grouped4_scalar"]["median_us"], runs["grouped_wait_between"]["median_us"],
                          "µs", "两者使用同一单 bank 四面板，第二项逐面板额外 drain", "组就绪实测", "逐面板等待实测"),
        ]
        correct = [v for v in candidates if v["correct"]]
        best = min(correct, key=lambda row: row["median_us"])
        selected_time = runs["selected"]["median_us"]
        selected_ok = not raw["numeric"]["selected"]["outside_tolerance"]
        p = source["report"]["device_body_us"]
        notes = (f"事前选定 {cfg[4]} 槽、每组 {cfg[20]} 个面板、scalar 输出，P {p:.3f} µs；"
                 f"原生 {runs['native']['median_us']:.3f}，所选 {selected_time:.3f} µs，"
                 f"同策略绝对差 {abs(selected_time-p):.3f} µs。"
                 f"本轮满足原精度契约的最低实测为 {best['name']}，{best['median_us']:.3f} µs。")
        details = dict(model_fingerprint=plan["model_sha256"], preregistered=plan["created_utc"],
                       plan_sha256=replay["plan_sha256"], register_and_grid={
                           tag: row["representative"][0]["details"] for tag, row in runs.items()},
                       exact_candidate_configs=source["programs"], gaussian=raw["numeric"], integer=raw["integer"],
                       additional_numeric=reference["numeric"], counters=counts, same_tile_timing_order=sorted(
                           (name for name in raw["profiles"] if name not in ("native", "selected")),
                           key=lambda key:runs[key]["median_us"]),
                       selected_timing_numeric_scope="both samples in tolerance" if selected_ok else "Gaussian exceeds contract",
                       fastest_in_tolerance=best, source_isa=dict(full=sum(v["matching_bytes"] for v in isa["functions"].values()),
                       total=len(isa["functions"]), differing=body["functions"]),
                       supplementary_implementations=dict(stage="追加数值对照，独立于事前策略",
                           simt_elf_sha256=numeric["simt_sha256"], split_elf_sha256=numeric["split_sha256"]))
        cases.append(instance(source, dict(profiles=runs), candidates, notes, details, stages))
    published(ROUND, "新投影盲测：面板进位、写回与精度", "新形状在上机前经通用 KernelSpec 搜索；"
              "每个分块以同样输入、精度、占用上限测成对的等待和写回方式。", [
              "事前图、价格与展开配置保存于 plans，replay 记录该归档的 SHA256。主测试各方案以交错次序采集 21 次设备活动，再分别取两次 MCPTI 请求中位数。",
              "四槽按两面板分组时，下一组写入独立 bank；四面板同组会等待读者全部退休才能复用。packed BF16 写回另有两条 shuffle；其独立的 store issue 下限保留在账本。",
              "主实验的 14 个编译符号有 13 个与反汇编重组逐字一致。M73 所选符号复编至 endk 时仍有 801 处指令位置不同，此项依真实模块哈希、Kineto 与 MCPTI 给出测量。",
              "追加的显式逐项 FP32、补偿累加及 CTA 内分 K 对照复用 98947 / 98948 已取证的通用二进制，同输入做全输出精度核对。其耗时单独记录。"], cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "summarize"))
    command = parser.parse_args().operation
    {"prepare": prepare, "summarize": summarize}[command]()
