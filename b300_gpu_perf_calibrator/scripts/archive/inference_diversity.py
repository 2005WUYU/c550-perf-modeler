"""Predict and publish held-out token lookup, activation, layout and logits operators."""

import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
from math import ceil, prod
from statistics import median

from inference_portfolio import (
    EVIDENCE,
    ROOT,
    ExecutionMode,
    HardwareProfile,
    PerfModelingPlatform,
    _apply_precision,
    _check_outputs,
    _kernel_body,
    extract_kernel_spec,
    geometry,
    model_comparison,
    predicted_events,
    read_tensor_function,
    stamp,
    tensor,
)


ROUND = "inference-diversity-98957"
PLANS = EVIDENCE / f"{ROUND}-plans.json.gz"
PHYSICAL = EVIDENCE / f"{ROUND}-physical.json.gz"
# All shapes are expressed in logical output order. Embedding adds table size.
EXAMPLES = {
    "silu": ("SiLU 门激活", "def act(x): return F.silu(x)", [(149, 337), (263, 768)]),
    "transpose": (
        "序列特征轴转置并连续化",
        "def reorder(x): return x.transpose(0,1).contiguous()",
        [(97, 213), (257, 480)],
    ),
    "embedding": (
        "按 token ID 读取嵌入表",
        "def token_embedding(ids, table): return F.embedding(ids, table)",
        [(287, 88, 10133), (139, 348, 9173)],
    ),
    "clamp": (
        "截断输出 logits",
        "def clip_logits(x): return torch.clamp(x,-4.25,5.5)",
        [(71, 521), (193, 1024)],
    ),
}
SCOPE = {
    "silu": "FP32 x/(1+exp(-x))。输入输出使用同一逻辑顺序，逐元素比较 PyTorch SiLU。",
    "transpose": "结果是独立连续张量。读取转置源的实际 stride，按输出布局聚合写入，步长不同的输入逐元素加载。",
    "embedding": "一维 INT64 token ID 索引 FP32 表。每个 wave 负责一行的一段列，先取得 ID 再加载值。计时复用相同随机 ID，预测看不到其内容或缓存命中率。",
    "clamp": "FP32 元素与上下界逐项比较，包含超出两侧边界的数据。输出和输入具有相同形状与精度。",
}


def contract(kind, shape):
    rows, cols = shape[:2]
    if kind == "embedding":
        inputs = {"ids": tensor([rows], "int64"), "table": tensor([shape[2], cols], "fp32")}
    else:
        inputs = {"x": tensor([cols, rows] if kind == "transpose" else [rows, cols], "fp32")}
    tol = 1e-6 if kind == "silu" else 0.0
    return dict(
        code=EXAMPLES[kind][1],
        inputs=inputs,
        outputs=tensor([rows, cols], "fp32"),
        precision={"atol": tol, "rtol": tol},
    )


def plan(kind, shape, spec, evaluation, hw):
    point = evaluation.strategy
    dag = next(dag for dag in spec.candidate_dags if dag.dag_id == point.dag_id)
    body, scope = _kernel_body(dag, evaluation, hw)
    mapping = geometry(kind, shape[:2], spec, evaluation)
    if mapping and point.gather_rows_per_cta:
        wave = hw.quota.wave_size
        if (
            mapping["tile"][0] == point.gather_rows_per_cta
            and point.block_threads == wave * point.gather_rows_per_cta
        ):
            mapping.update(mapping="wave", wave_size=wave)
        else:
            mapping = None
    if mapping and mapping["mapping"] == "linear" and kind not in ("silu", "clamp"):
        mapping = None
    return {
        "P_us": body,
        "timing_scope": scope,
        "policy": asdict(point),
        "lowering": mapping,
        "stages": [asdict(stage) for stage in evaluation.stage_breakdowns],
    }


def predict():
    profile = ROOT / "profiles/c550_operator_profile.json"
    hw = HardwareProfile.load_json(str(profile))
    output = {
        "round_id": ROUND,
        "started": stamp(),
        "profile_sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
        "cases": [],
    }
    for kind, (_, _, shapes) in EXAMPLES.items():
        for shape in shapes:
            c = contract(kind, shape)
            spec = extract_kernel_spec(
                read_tensor_function(c["code"]),
                c["inputs"],
                declared_outputs=c["outputs"],
                execution_mode=ExecutionMode.STREAM_AMORTIZED,
            )
            _check_outputs(c["outputs"], spec.tags["output_contracts"])
            _apply_precision(spec.numerical_contract, c["precision"])
            report = PerfModelingPlatform(
                hw, top_k_limit=128, price_independent_launches=True
            ).evaluate_kernel(spec)
            chosen = plan(kind, shape, spec, report.optimal_strategy, hw)
            eligible = []
            distinct = [chosen["lowering"]]
            for ev in report.top_k_equivalent_cluster:
                option = plan(kind, shape, spec, ev, hw)
                if option["lowering"] and option["lowering"] not in distinct:
                    distinct.append(option["lowering"])
                    eligible.append(option)
            named = {"selected": chosen}
            for index, option in enumerate(eligible[:2], 1):
                named[f"alternative_{index}"] = option
            cid = kind + "_" + "_".join(map(str, shape))
            output["cases"].append(
                dict(
                    case_id=cid,
                    kind=kind,
                    shape=shape,
                    contract=c,
                    kernel_spec=spec.to_dict(),
                    plans=named,
                    search_settings={
                        "profile": profile.name,
                        "max_candidates": 2500,
                        "price_independent_launches": True,
                        "equivalence_band_pct": 5.0,
                        "top_k_limit": 128,
                    },
                )
            )
            print(cid, [(k, p["P_us"], p["lowering"]) for k, p in named.items()])
    output["completed"] = stamp()
    with gzip.open(PLANS, "wt") as stream:
        json.dump(output, stream, separators=(",", ":"))


def publish():
    plans = json.load(gzip.open(PLANS, "rt"))
    raw = json.load(gzip.open(PHYSICAL, "rt"))
    if raw["plans_sha256"] != hashlib.sha256(PLANS.read_bytes()).hexdigest():
        raise ValueError("Measurements refer to a different forecast")
    cases = []
    for case in plans["cases"]:
        cid, kind = case["case_id"], case["kind"]
        records = raw["cases"][cid]
        baseline = records["native"]
        candidates = []
        for name, option in case["plans"].items():
            obs = records[name]
            g = option["lowering"]
            events = obs["events"]
            matches = (
                len(events) == 1
                and prod(events[0]["details"]["grid"]) == g["grid"]
                and prod(events[0]["details"]["block"]) == g["threads"]
            )
            comparisons = model_comparison(option, obs, case["kernel_spec"])
            lookup = option["stages"][0].get("row_lookup")
            if lookup:
                read_count = lookup["index_wave_loads"] + sum(
                    lookup["table_wave_loads_by_lane_bytes"].values()
                )
                comparisons.append(
                    dict(
                        metric="索引和嵌入表全局读请求",
                        model=read_count,
                        measured=obs["pmu"]["sdk_counts"].get("global_load_requests"),
                        unit="wave 请求",
                        scope="索引与表值两个加载指令阶段的合计。计数器覆盖整个同一实现。",
                    )
                )
            candidates.append(
                dict(
                    name=name,
                    median_us=obs["median_us"],
                    predicted_us=option["P_us"],
                    correct=obs["correct"],
                    geometry_matches=matches,
                    lowering=g,
                    max_abs=obs["max_abs"],
                    stage_model_comparison=comparisons,
                )
            )
        chosen = candidates[0]
        allowed = [p for p in candidates if p["correct"] and p["geometry_matches"]]
        ranked = chosen in allowed and len(allowed) > 1
        best = min((p["median_us"] for p in allowed), default=None)
        predicted = case["plans"]["selected"]
        measured = records["selected"]
        error = round(predicted["P_us"] - measured["median_us"], 3)
        analysis = dict(
            selected="selected",
            implemented_as_selected=chosen["geometry_matches"],
            candidates=candidates,
            native_reference=dict(
                name="PyTorch eager", correct=baseline["correct"], median_us=baseline["median_us"]
            ),
            ranking_comparable=ranked,
            selected_minus_best_us=round(measured["median_us"] - best, 3) if ranked else None,
            tied_best=[p["name"] for p in allowed if p["median_us"] == best],
            prediction_ties=[p["name"] for p in candidates if p["predicted_us"] == predicted["P_us"]],
            scope=SCOPE[kind]
            + " 同合同的三个实作轮换 15 次，各自取设备活动和的中位数。并列按实际记录精度统计。",
        )
        stats = measured["pmu"]["sdk_counts"]
        native_stats = baseline["pmu"]["sdk_counts"]
        if kind == "embedding":
            explanation = (
                f"同一输入含 {measured['input_stats']['distinct_ids']} 个不同 token。"
                f"所选与另两种行分块的全局读请求均为 {stats['global_load_requests']}，"
                f"三者的耗时仍有差异。原生轨迹为 {baseline['events'][0]['name'].split('(')[0]}，"
                f"其中位数为 {baseline['median_us']:.3f} µs。"
            )
        elif kind == "transpose":
            explanation = (
                f"所选按连续输出分组读跨步源，MCPTI 计到 {stats['l2_read_transactions']} 次 L2 读事务。"
                f"同一输入的原生转置核计到 {native_stats['l2_read_transactions']} 次。"
                "该差值支持进一步检查跨步读取与两维分块；它单独不能确定延迟因果。"
            )
        else:
            explanation = (
                f"所选核的全局读/写请求分别为 {stats['global_load_requests']}/"
                f"{stats['global_store_requests']} 次，原生为 {native_stats['global_load_requests']}/"
                f"{native_stats['global_store_requests']} 次。"
            )
        actual = dict(
            lane_name="所选实现",
            events=measured["events"],
            samples_us=measured["samples_us"],
            comparison_events=baseline["events"],
            details={
                "P_minus_C_us": error,
                "absolute_P_minus_C_us": abs(error),
                "P_minus_N_us": round(predicted["P_us"] - baseline["median_us"], 3),
                "C_minus_N_us": round(measured["median_us"] - baseline["median_us"], 3),
                "原生及各候选逐次计时、精度、PMU": {
                    n: {k: v for k, v in o.items() if k not in ("events", "pmu")}
                    | {"sdk_counts": o["pmu"]["sdk_counts"], "sdk_issues": o["pmu"]["issues"]}
                    for n, o in records.items()
                },
            },
        )
        cases.append(
            dict(
                case_id=cid,
                op=EXAMPLES[kind][0],
                contract=case["contract"],
                kernel_spec=case["kernel_spec"],
                search_settings=case["search_settings"],
                shapes={k: s["shape"] for k, s in case["contract"]["inputs"].items()},
                dtype=", ".join(s["dtype"] for s in case["contract"]["inputs"].values()) + " → fp32",
                strategy_evaluation=analysis,
                prediction=dict(
                    predicted_us=predicted["P_us"],
                    policy=predicted["policy"],
                    events=predicted_events(predicted),
                ),
                stage_model_comparison=chosen["stage_model_comparison"],
                analysis=analysis["scope"] + " " + explanation,
                actual=actual,
            )
        )
    ranked = [r for r in cases if r["strategy_evaluation"]["ranking_comparable"]]
    errors = [r["actual"]["details"]["absolute_P_minus_C_us"] for r in ranked]
    stats = {
        "correct_selected": sum(r["strategy_evaluation"]["candidates"][0]["correct"] for r in cases),
        "ranked": len(ranked),
        "selected_joint_or_sole_fastest": sum(
            r["strategy_evaluation"]["selected_minus_best_us"] == 0 for r in ranked
        ),
        "strict_first": sum(r["strategy_evaluation"]["tied_best"] == ["selected"] for r in ranked),
        "abs_error_median_us": median(errors),
        "abs_error_max_us": max(errors),
    }
    round_doc = dict(
        round_id=ROUND,
        description="SiLU、token 嵌入、显式转置物化和 logits 截断，各两份新契约；逐候选记录精度与 PMU。",
        device=raw["device"],
        cases=cases,
        summary=stats,
        operator_evidence={
            key: str(path.relative_to(ROOT))
            for key, path in {
                "事前 KernelSpec 与候选": PLANS,
                "逐样本与 MCPTI": PHYSICAL,
                "编译源码、绑定、IR 与二进制": EVIDENCE / f"{ROUND}-compiler.tgz",
                "清理回执": EVIDENCE / f"{ROUND}-cleanup.json",
            }.items()
        },
    )
    (ROOT / "build/operator_rounds" / f"{ROUND}.json").write_text(
        json.dumps(round_doc, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["predict", "publish"])
    (predict if parser.parse_args().action == "predict" else publish)()
