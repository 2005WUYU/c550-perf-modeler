"""Compare public projection candidates and recorded dispatch on equal device-body scope."""
import gzip
import json
import sys
from dataclasses import asdict
from functools import lru_cache
from math import ceil, prod
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perf_modeler.c550_harness.operator_trace import extract_invocations
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.types import ExecutionMode, StorageSpace
from perf_modeler.validation.qwen_inference_model import QwenInferenceModel, _gemm_launches
from scripts.c550_projection_forecast import SOURCE

DATA = ROOT / "build/operator_evidence"
MODEL = QwenInferenceModel(str(ROOT / "profiles/c550_operator_profile.json"))


def resources(event):
    args = event["details"]
    return {"registers_per_thread": args["registers per thread"], "shared_memory_bytes": args["shared memory"]}


@lru_cache(maxsize=None)
def source_models(m, n, k):
    inputs = {"x": {"shape": [m, k], "dtype": "bf16"}, "weight": {"shape": [n, k], "dtype": "bf16"}}
    report = evaluate_source(SOURCE, inputs, precision={"min_acc_dtype": "fp32"})
    spec = extract_kernel_spec(read_tensor_function(SOURCE), inputs, execution_mode=ExecutionMode.STREAM_AMORTIZED)
    return report, spec


def bound_services(spec, strategy, occupancy):
    dag = next(d for d in spec.candidate_dags if d.dag_id == strategy.dag_id)
    detail = {}
    for mode in ("retained", "independent", "refetched"):
        spec.tags["matrix_panel_reuse"] = mode
        _, _, stages = evaluate_strategy_cost(spec, dag, strategy, occupancy, MODEL.profile, force_unfused_stages=True)
        stage = stages[0]
        detail[mode] = {"device_us": round(stage.stage_total_us - stage.launch_sync_us, 3),
                        "hbm_bytes": stage.hbm_bytes, "l2_only_bytes": stage.l2_bytes,
                        "memory_us": stage.mem_net_us, "compute_us": stage.comp_net_us}
    spec.tags.pop("matrix_panel_reuse")
    return detail


def library_stages(m, n, k, events):
    routes = [{"name": e["name"], "kind": "kernel", "grid": e["details"]["grid"],
               "block": e["details"]["block"], **resources(e)} for e in events]
    signature = {"op": "aten::mm", "input_dims": [[m, k], [k, n]], "input_strides": [[k, 1], [1, k]],
                 "input_types": ["c10::BFloat16"] * 2}
    result = MODEL.predict(signature, activities=routes)
    launches = []
    for i, ((spec, geometry), dispatch) in enumerate(zip(_gemm_launches(signature, routes, "mm"), routes)):
        dag = spec.candidate_dags[0]
        strategy = next(st for st in generate_candidate_strategies(spec, 240)
                        if st.short_summary() == result["strategies"][i])
        _, _, _, occupancy = check_constraints_and_occupancy(spec, dag, strategy, MODEL.profile,
                                                             compiled_resources=resources(events[i]))
        item = {"geometry": geometry, "occupancy": asdict(occupancy), "strategy": asdict(strategy),
                "stage": result["stages"][i], "symbol": dispatch["name"],
                "body_us": result["sub_kernel_body_us"][i]}
        if spec.tags.get("split_k_workspace_reader"):
            for tensor in spec.tensors:
                if tensor.role == "input":
                    tensor.storage = StorageSpace.L2_HOT
            duration, _, launch, _ = MODEL._eval_observed_single_spec(spec)
            item["workspace_cache_scenario"] = {"default": "HBM reads", "all_partials_hot_body_us": round(duration - launch, 3)}
        else:
            item["weight_panel_reuse_scenarios"] = bound_services(spec, strategy, occupancy)
        launches.append(item)
    return launches


def reconstructed_tile(spec, description, event):
    target = description["strategy"]
    def matches(st):
        fields = json.loads(json.dumps(asdict(st)))
        return all(fields[key] == value for key, value in target.items())
    strategy = next(st for st in generate_candidate_strategies(spec) if matches(st))
    dag = next(d for d in spec.candidate_dags if d.dag_id == strategy.dag_id)
    _, _, _, occupancy = check_constraints_and_occupancy(spec, dag, strategy, MODEL.profile,
                                                         compiled_resources=resources(event))
    scenarios = bound_services(spec, strategy, occupancy)
    return [{"body_us": scenarios["independent"]["device_us"], "symbol": event["name"],
             "strategy": target, "occupancy": asdict(occupancy), "weight_panel_reuse_scenarios": scenarios}]


def make_case(shapes, calls, original, implementation, series, pmu=None, numerics=None):
    (m, k), (n, _) = shapes
    public, spec = source_models(m, n, k)
    totals = [sum(e["duration_us"] for e in call) for call in calls]
    selected = min(range(len(totals)), key=lambda i: abs(totals[i] - median(totals)))
    events = calls[selected]
    schedules = {tuple((e["name"], tuple(e["details"]["grid"]), tuple(e["details"]["block"])) for e in c)
                 for c in calls}
    if len(schedules) != 1:
        raise ValueError("Mixed kernel launch schedules in one measurement")
    modeled = (library_stages(m, n, k, events) if implementation == "mcblas"
               else reconstructed_tile(spec, original, events[0]))
    timeline, cursor = [], 0.0
    for i, (actual, stage) in enumerate(zip(events, modeled, strict=True)):
        if i:
            cursor += MODEL.profile.quota.launch_overhead_device_us
        duration = stage["body_us"]
        timeline.append({"name": actual["name"], "start_us": round(cursor, 3), "duration_us": duration, "details": stage})
        cursor += duration
    details = {"implementation": implementation, "representative_sample": selected,
               "all_calls": calls, "median_kernel_us": [median(c[i]["duration_us"] for c in calls) for i in range(len(events))],
               "median_inter_kernel_gap_us": [round(median(c[i]["start_us"] - c[i-1]["start_us"] - c[i-1]["duration_us"]
                                                           for c in calls), 3) for i in range(1, len(events))]}
    if pmu:
        details["counters"] = pmu["sdk_counts"]
        details["counter_scope"] = "单独采集整次实现，计数器读数的中位数。未按 kernel 拆分。"
    if numerics:
        details["numerics"] = numerics
    body = round(sum(s["body_us"] for s in modeled), 3)
    return {"case_id": f"{series}-{implementation}-m{m}-n{n}-k{k}", "op": "x @ weight.T", "dtype": "bf16", "shapes": shapes,
            "actual": {"events": events, "samples_us": totals, "details": details},
            "prediction": {"events": timeline, "predicted_us": body, "timeline_span_us": round(cursor, 3),
                           "policy": {"mode": "同实现复算", "source_candidate_before_us": original["predicted_body_us"],
                                      "reselected_source_candidate_us": public["device_body_us"],
                                      "candidate_tile": public["selected"]["strategy"]["tile_sizes"],
                                      "candidate_cache_scenarios": public["matrix_candidate"]}},
            "analysis": (f"原源码候选 {original['predicted_body_us']:.3f} µs。当前源码候选 {public['device_body_us']:.3f} µs。"
                         f"固定采集实现和网格的复算为 {body:.3f} µs，实测核体和中位数 {median(totals):.3f} µs。")}


def write_lowering_report():
    cases, comparisons, sources = [], [], []
    for experiment, variant in (("reselected-panel", "triton_reselected"), ("k-panel-control", "triton_swap_k")):
        raw = DATA / (experiment + "-raw.json.gz")
        sources.extend([str(raw), str(DATA / (experiment + "-before.json"))])
        with gzip.open(raw, "rt") as handle:
            suite = json.load(handle)
        for c in suite["cases"]:
            (m, k), (n, _) = c["shapes"]
            pair = []
            for implementation in ("triton_tile", variant):
                v = c["implementations"][implementation]
                plan = c["model"] if implementation == "triton_tile" else c["alternatives"][implementation]
                calls = v["invocations"]
                durations = [sum(event["duration_us"] for event in call) for call in calls]
                typical = median(durations)
                sample = min(range(len(calls)), key=lambda i: abs(durations[i] - typical))
                events = calls[sample]
                launch = events[0]["details"]
                tm, tn, tk = (size for _, size in plan["strategy"]["tile_sizes"])
                ctas = prod(launch["grid"])
                iterations = ceil(k / tk)
                issued_panels = ctas * iterations
                counters = v["counters"]["sdk_counts"]
                normalized = {name: round(counters[name] / issued_panels, 3) for name in
                              ("inst_executed", "global_load_requests", "dram_read_transactions")}
                facts = {"mnk": [m, n, k], "tile_mnk": [tm, tn, tk], "grid": launch["grid"], "block": launch["block"],
                         "source_flops": 2 * m * n * k, "ctas": ctas, "k_iterations_per_cta": iterations,
                         "cta_times_k_iterations": issued_panels, "per_cta_k_iteration": normalized,
                         "registers_per_thread": launch["registers per thread"], "smem_bytes_per_cta": launch["shared memory"],
                         "compiler": v["compiler"], "counters": counters, "numerics": v["numerics"]}
                case_id = f"{experiment}-m{m}-{implementation}"
                pred = plan["predicted_body_us"]
                cases.append({"case_id": case_id, "op": "Triton x @ weight.T", "shapes": c["shapes"], "dtype": "bf16",
                              "actual": {"events": events, "samples_us": durations, "details": facts},
                              "prediction": {"predicted_us": pred, "events": [{"name": "Triton 事前 tile 预测",
                                             "start_us": 0, "duration_us": pred, "details": plan["resources"]}],
                                             "policy": plan["strategy"]},
                              "analysis": f"事前设备核估计 {pred:.3f} µs，实测中位数 {typical:.3f} µs。"
                                          f"{ctas} 个 CTA 各遍历 {iterations} 个 K 面板，全核动态指令 {counters['inst_executed']:,}。"})
                pair.append((case_id, pred, typical, facts))
            initial, changed = pair
            ratios = {metric: round(changed[3]["counters"][metric] / initial[3]["counters"][metric], 4)
                      for metric in ("inst_executed", "global_load_requests", "dram_read_transactions")}
            comparisons.append({"baseline": initial[0], "variant": changed[0], "same_grid": initial[3]["grid"] == changed[3]["grid"],
                                "same_block": initial[3]["block"] == changed[3]["block"],
                                "forecast_delta_us": round(changed[1] - initial[1], 3),
                                "measured_delta_us": round(changed[2] - initial[2], 3), "pmu_total_ratios": ratios})
    report = {"round_id": "projection-lowering", "device": suite["device"], "sources": sources,
              "description": "重选 Triton 投影与固定输出 tile、网格、线程的 K 分块对照。时间线使用各轮事前估计。",
              "comparisons": comparisons, "notes": [
                  "每 CTA×K 迭代的计数由整核的实测计数除以 CTA 数和每 CTA 的 K 循环次数，含循环外开销。",
                  "固定 grid 的 M19，K128→16：事前估计增加 2.623 µs，实测增加 120.576 µs。M41，K16→128：事前增加 0.650 µs，实测减少 124.672 µs。",
                  "M41 重选改变了输出 tile、K tile 和编译模块的 use.opt.maca.mma 标记；固定 grid 的 K 对照保留相同标记。寄存器与 shared 分配随编译改变。",
                  "源码及 tile 给出 2MNK 算术 FLOP 和 CTA×K 迭代数。要从这些量得到可比的发射指令下界，还需已选指令宽度、wave 映射、循环展开和向量访存信息；现有 TTGIR 模块标记不能提供完整的 ISA 指令构成。",
                  "PMU 为单独采集的整核计数；图中的时间来自 Kineto。仅抽查的 FP64 参考点均与输出一致，不同实现的全矩阵输出有 BF16 舍入差异。"], "cases": cases}
    path = ROOT / "build/operator_rounds/projection-lowering.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def main():
    raw_file = DATA / "projection-raw.json.gz"
    panel_file = DATA / "panel-71129-raw.json.gz"
    with gzip.open(raw_file, "rt") as f:
        archival = json.load(f)
    with gzip.open(panel_file, "rt") as f:
        panel = json.load(f)
    original = {tuple(map(tuple, c["shapes"])): c["model"] for c in panel["cases"]}
    cases = []
    for c in archival["cases"]:
        calls = list(extract_invocations(c["trace_events"], c["markers"]).values())
        cases.append(make_case(c["shapes"], calls, original[tuple(map(tuple, c["shapes"]))], "mcblas", "archive",
                               numerics=c["details"]))
    for c in panel["cases"]:
        for name, impl in c["implementations"].items():
            cases.append(make_case(c["shapes"], impl["invocations"], c["model"], name, "panel",
                                   impl["counters"], impl["numerics"]))
    by_id = {c["case_id"]: c for c in cases}
    boundary = []
    for m in (32, 33):
        c = by_id[f"panel-mcblas-m{m}-n6144-k3072"]
        actual, pred = c["actual"], c["prediction"]
        counts = actual["details"]["counters"]
        boundary.append({"m": m, "symbol": actual["events"][0]["name"], "grid": actual["events"][0]["details"]["grid"],
                         "kernel_median_us": median(actual["samples_us"]), "fixed_dispatch_body_us": pred["predicted_us"],
                         "global_load_requests": counts["global_load_requests"], "inst_executed": counts["inst_executed"],
                         "dram_read_transactions": counts["dram_read_transactions"]})
    report = {"round_id": "projection-attribution", "device": panel["device"],
              "sources": [str(raw_file), str(panel_file)], "description": "投影分核复算与 L2 权重面板复用对照。",
              "row_tile_boundary": boundary,
              "notes": ["按每次调用汇总设备核时，跨核间隔单列。时间线的预测间隔取设备档案中的同流设备派发开销。",
                        "新源码候选、原计划 Triton 的实际实现、mcBLAS 派发分列。缓存复用场景对单一 tile 改变 B 面板跨 CTA 的存留。",
                        "M32→M33 保持完整 mcBLAS 符号与 block，M 向增加一个 CTA tile。全局读请求和指令数翻倍，DRAM 读事务增加约 67%。整次调用的汇总计数无法给出单个 B 面板的命中率。",
                        "PMU 来自独立的冷缓存采集。计数包含整次实现，无法直接归属于某一张量。"], "cases": cases}
    path = ROOT / "build/operator_rounds/projection-attribution.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(cases)} cases, {sum(len(c['actual']['samples_us']) for c in cases)} calls")
    write_lowering_report()


if __name__ == "__main__":
    main()
