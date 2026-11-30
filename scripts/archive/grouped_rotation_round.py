"""Evaluate an explicit split-complex multiplication DAG alongside its decomposed schedules."""
import argparse
from dataclasses import asdict
import gzip
import json
from statistics import median

from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, read_json, timestamp, write_json
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.operator_entry import _kernel_body
from perf_modeler.catalog.grouped_complex import split_complex_product
from perf_modeler.schemas.kernel_schema import KernelSpec
from perf_modeler.schemas.profile_schema import HardwareProfile
from vllm_call_ledger import source_kernel_spec
from vllm_mrope_source import ROTATE, tensor

ROUND = "grouped-complex-product-98932"
EVIDENCE = ROOT / "build/operator_evidence"
GEOMETRIES = ((282, 2, 16, 64), (37, 3, 9, 48), (211, 4, 10, 40))
TRANSFER = ((282, 2, 16, 64), (59, 5, 7, 36), (179, 3, 12, 56))
GRID_ROUND = "grouped-complex-grid-98936"
SEARCH_BUDGET = 2500


def predict(round_id, geometries):
    started = timestamp()
    hw = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    rows = []
    for n, hk, hq, half in geometries:
        k, q, coeff = tensor((n, hk, 2 * half)), tensor((n, hq, 2 * half)), tensor((n, half))
        contract = {"code": ROTATE, "inputs": {"k": k, "q": q, "cosine": coeff, "sine": coeff},
                    "outputs": [k, q], "precision": {"atol": 0.001, "rtol": 0.016}}
        spec = KernelSpec.from_dict(source_kernel_spec(json.dumps(contract)))
        tensors = spec.tensor_map()
        dag = split_complex_product([(tensors["k"], tensors["out_0"]), (tensors["q"], tensors["out_1"])],
                                    [tensors["cosine"], tensors["sine"]])
        spec.candidate_dags.append(dag)
        platform = PerfModelingPlatform(profile=hw, max_candidates_per_dag=SEARCH_BUDGET)
        report = platform.evaluate_kernel(spec)
        best = report.optimal_strategy
        selected = next(d for d in spec.candidate_dags if d.dag_id == best.strategy.dag_id)
        body, scope = _kernel_body(selected, best, hw)
        rows.append({"case_id": f"pair_{n}_{hk}_{hq}_{half}", "shape": [n,hk,hq,half],
                     "input_mode": "KernelSpec", "contract": contract, "kernel_spec": spec.to_dict(),
                     "P_us": body, "P_stream": report.optimal_latency_us,
                     "scope": scope, "other_dags_stream_us": report.best_per_dag_comparison,
                     "strategy": asdict(best.strategy), "stages": [asdict(s) for s in best.stage_breakdowns]})
    with gzip.open(EVIDENCE / (round_id + "-plans.json.gz"),"wt") as out:
        json.dump({"started": started, "completed": timestamp(), "model_hash": predictor_fingerprint(),
                   "cases": rows}, out, separators=(",", ":"))



def publish(round_id):
    plans_path = EVIDENCE / (round_id + "-plans.json.gz")
    raw_path = EVIDENCE / (round_id + "-physical.json.gz")
    plans, raw = read_json(plans_path), read_json(raw_path)
    archive = read_json(EVIDENCE / "vllm-mrope-98913-plans.json.gz")
    prior = {json.dumps(row["contract"], sort_keys=True): f"mrope_{row['family']}_{row['tokens']}"
             for row in archive["cases"]}
    cases, comparisons = [], []
    for plan in plans["cases"]:
        key, contract = plan["case_id"], plan["contract"]
        physical = raw["cases"][key]
        baseline = "archived_native" if "archived_native" in physical else "eager"
        medians, events, measurements = {}, {}, {}
        labels = {"archived_native": "vLLM 原始编译源码", "selected": "所选分块", "frequency_rows": "整行频率对照",
                  "eager": "PyTorch eager"}
        for name, item in physical.items():
            calls = item["invocations"]
            values = [sum(e["duration_us"] for e in call) for call in calls]
            medians[name] = median(values)
            typical = min(range(len(calls)), key=lambda i: abs(values[i] - medians[name]))
            events[name] = [dict(e, lane_name=labels[name]) for e in calls[typical]]
            measurements[labels[name]] = {"核体中位 (µs)": medians[name], "11 次核体合计 (µs)": values,
                                         "资源": item.get("resources"), "MCPTI 请求与事务": item["pmu"]["sdk_counts"],
                                         "与 PyTorch 一致": [q["allclose"] for q in item["vs_eager"]],
                                         "与 FP64 参考一致": [q["allclose"] for q in item["vs_fp64"]]}
        p, n, c = plan["P_us"], medians[baseline], medians["selected"]
        correct = all(q["allclose"] for q in physical["selected"]["vs_fp64"] + physical["selected"]["vs_eager"])
        review = {"正式输入": "KernelSpec", "原始数学定义": contract["code"], "输入": contract["inputs"],
                  "输出": contract["outputs"], "精度": contract["precision"],
                  "候选图与含派发耗时 (µs)": plan["other_dags_stream_us"], "所选策略": plan["strategy"],
                  "各阶段定价": plan["stages"], "设备耗时口径": plan["scope"],
                  "原生来源": labels[baseline], "所选实作减预测 (µs)": round(c-p, 3),
                  "精度对照": correct, "分块对照实作 (µs)": medians["frequency_rows"],
                  "说明": "两分量复乘来自明确给定的数学契约。完整 KernelSpec、候选图、硬件分量和档案散列在本轮证据中。"}
        comparisons.append({"case_id":key, "P_us":p, "N_us":n, "C_us":c, "within_tolerance":correct})
        cases.append({"case_id":key, "kernel_spec": plan["kernel_spec"],
                      "search_settings":{"profile": DEFAULT_PROFILE.name, "max_candidates": SEARCH_BUDGET},
                      "archive_contract_id": prior.get(json.dumps(contract, sort_keys=True)),
                      "op":"共享系数的分组复乘", "dtype":"bf16", "source_review":review,
                      "shapes":{k:v["shape"] for k,v in contract["inputs"].items()},
                      "prediction":{"predicted_us":p, "policy":plan["strategy"],
                                    "events":[{"name":plan["strategy"]["dag_id"],"start_us":0,"duration_us":p}]},
                      "actual":{"events":events[baseline], "comparison_events":events["selected"]+events["frequency_rows"],
                                "samples_us":measurements[labels[baseline]]["11 次核体合计 (µs)"],"details":measurements},
                      "analysis":f"模型选中的分块实测 {c:.3f} µs；整行频率对照 {medians['frequency_rows']:.3f} µs。"})
    write_json(ROOT / "build/operator_rounds" / (round_id + ".json"), {
        "round_id":round_id, "device":"MetaX C550", "cases":cases, "contract_comparison":comparisons,
        "description":"显式单遍复乘与逐原语分解共同寻优，逐项对照按分块实作及整行对照。",
        "operator_evidence":{"完整 KernelSpec 与事前预测":str(plans_path.relative_to(ROOT)),
                             "逐次 Kineto、PMU 与双输出校验":str(raw_path.relative_to(ROOT))}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--grid-study", action="store_true")
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    round_id, dimensions = (GRID_ROUND, TRANSFER) if args.grid_study else (ROUND, GEOMETRIES)
    if args.publish:
        publish(round_id)
    else:
        predict(round_id, dimensions)
