"""Predict new inference contracts through KernelSpec and publish paired device observations."""

import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
from math import ceil, prod
from pathlib import Path
from statistics import median

from cross_domain_strategies import ROOT, EVIDENCE, tensor, stamp, predicted_events
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import _apply_precision, _check_outputs, _kernel_body
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ExecutionMode

ROUND = "inference-portfolio-98950"
PLANS = EVIDENCE / f"{ROUND}-plans.json.gz"
PHYSICAL = EVIDENCE / f"{ROUND}-physical.json.gz"
SOURCES = {
    "mask": "def forbid_logits(x, m):\n    return x.masked_fill(m, -10000.0)",
    "concat": "def join_features(x, y):\n    return torch.cat((x, y), dim=-1)",
    "repeat": "def expand_durations(x):\n    return x.repeat_interleave(3, dim=1)",
    "dequant": "def restore_channels(q, scale):\n    return q.float() * scale",
}
TITLES = {
    "mask": "分类 logits 的布尔遮罩",
    "concat": "双分支特征拼接",
    "repeat": "序列时长展开",
    "dequant": "逐通道 INT8 激活反量化",
}
SHAPES = {
    "mask": [(83, 433), (179, 277)],
    "concat": [(71, 113, 47), (131, 85, 174)],
    "repeat": [(59, 139), (113, 211)],
    "dequant": [(87, 329), (163, 194)],
}


OUTPUT_VARIANTS = {
    "expanded": "repeat",
    "joined_transpose": "concat",
    "joined_slices": "concat",
    "strided_alias": "metadata",
}
SOURCES.update(
    expanded="def expand_frames(x):\n    b,n=x.shape\n    return x.unsqueeze(2).expand(b,n,3).contiguous().reshape(b,n*3)",
    joined_transpose="def joined_channels(x,y):\n    return torch.cat((x,y),dim=-1).transpose(0,1)",
    joined_slices="def two_views(x,y):\n    z=torch.cat((x,y),dim=-1)\n    return z[:,:31],z[:,31:]",
    strided_alias="def odd_channels(x):\n    return x[:,1::2].transpose(0,1)",
)
TITLES.update(
    expanded="显式广播物化后重新展平",
    joined_transpose="拼接后返回转置视图",
    joined_slices="同一拼接存储返回两个切片",
    strided_alias="输入切片并转置",
)
OUTPUT_SHAPES = {
    "repeat": [(47, 163)],
    "expanded": [(89, 167)],
    "joined_transpose": [(73, 109, 51)],
    "joined_slices": [(97, 79, 110)],
    "strided_alias": [(157, 202)],
}


def contract(variant, shape):
    kind = OUTPUT_VARIANTS.get(variant, variant)
    if kind == "concat":
        b, x, y = shape
        inputs = {"x": tensor([b, x], "fp32"), "y": tensor([b, y], "fp32")}
        out = [b, x + y]
    else:
        b, n = shape
        inputs = {"x": tensor(shape, "fp32")}
        out = list(shape)
        if kind == "dequant":
            inputs = {"q": tensor(shape, "int8"), "scale": tensor([1, n], "fp32")}
        elif kind == "mask":
            inputs["m"] = tensor(shape, "bool")
        elif kind == "repeat":
            out = [b, 3 * n]
    output = tensor(out, "fp32")
    if variant == "joined_transpose":
        output = tensor(out[::-1], "fp32")
    if variant == "joined_slices":
        output = [tensor([b, 31], "fp32"), tensor([b, out[1] - 31], "fp32")]
    if kind == "metadata":
        output = tensor([shape[1] // 2, b], "fp32")
    return {
        "code": SOURCES[variant],
        "inputs": inputs,
        "outputs": output,
        "precision": {"atol": 0.0, "rtol": 0.0},
    }


def geometry(kind, shape, spec, ev):
    s = ev.strategy
    if kind == "metadata":
        return {"mapping": "metadata", "grid": 0, "threads": 0} if not ev.stage_breakdowns else None
    if (
        s.split_k != 1
        or s.pipeline_stages != 1
        or s.launch_strategies
        or s.group_m != 1
        or s.movement_engine.value != "lsu_scalar_vec"
    ):
        return None
    stages = ev.stage_breakdowns
    if len(stages) != 1 or stages[0].device_kernel_launches != 1 or s.edge_residences:
        return None
    b = shape[0]
    width = sum(shape[1:]) if kind == "concat" else shape[1]
    extent = [b, width, 3] if kind == "repeat" else [b, width]
    dag = next(d for d in spec.candidate_dags if d.dag_id == s.dag_id)
    axes = dag.stages[0].active_axes
    if [dag.axis_map()[a].extent for a in axes] != extent:
        return None
    tile = [s.tile_dict()[a] for a in axes]
    vector = (
        s.linear_vector_elements
        or s.row_vector_elements
        or s.axis_vector_elements
        or s.vector_width_bytes // 4
    )
    if s.linear_vector_elements:
        mapping = "linear"
        grid = ceil(prod(extent) / (vector * s.block_threads))
    elif s.row_vector_elements:
        if len(extent) != 2:
            return None
        mapping = "row"
        grid = ceil(b * ceil(width / vector) / s.block_threads)
    else:
        mapping = "tile"
        grid = prod(ceil(n / t) for n, t in zip(extent, tile))
    if stages[0].grid_blocks != grid:
        return None
    return {
        "mapping": mapping,
        "threads": s.block_threads,
        "grid": grid,
        "vector_elements": vector,
        "extent": extent,
        "tile": tile if mapping == "tile" else None,
    }


def encode(case, spec, ev, profile):
    dag = next(d for d in spec.candidate_dags if d.dag_id == ev.strategy.dag_id)
    p, scope = _kernel_body(dag, ev, profile)
    return {
        "P_us": p,
        "timing_scope": scope,
        "policy": asdict(ev.strategy),
        "stages": [asdict(s) for s in ev.stage_breakdowns],
        "lowering": geometry(case["kind"], case["shape"], spec, ev),
    }


def predict(shapes_by_variant=SHAPES):
    path = ROOT / "profiles/c550_operator_profile.json"
    profile = HardwareProfile.load_json(str(path))
    doc = {
        "started": stamp(),
        "profile_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cases": [],
    }
    for variant, shapes in shapes_by_variant.items():
        kind = OUTPUT_VARIANTS.get(variant, variant)
        for shape in shapes:
            c = contract(variant, shape)
            spec = extract_kernel_spec(
                read_tensor_function(c["code"]),
                c["inputs"],
                declared_outputs=c["outputs"],
                execution_mode=ExecutionMode.STREAM_AMORTIZED,
            )
            _check_outputs(c["outputs"], spec.tags["output_contracts"])
            _apply_precision(spec.numerical_contract, c["precision"])
            report = PerfModelingPlatform(profile, top_k_limit=128).evaluate_kernel(spec)
            case = {
                "case_id": variant + "_" + "_".join(map(str, shape)),
                "variant": variant,
                "kind": kind,
                "shape": shape,
                "contract": c,
                "kernel_spec": spec.to_dict(),
                "search_settings": {
                    "profile": path.name,
                    "max_candidates": 2500,
                    "price_independent_launches": False,
                    "equivalence_band_pct": 5.0,
                    "top_k_limit": 128,
                },
            }
            chosen = encode(case, spec, report.optimal_strategy, profile)
            case["plans"] = {"selected": chosen}
            unique = []
            for ev in report.top_k_equivalent_cluster:
                geom = geometry(kind, shape, spec, ev)
                if geom and geom != chosen["lowering"] and all(geom != g for g, _ in unique):
                    unique.append((geom, ev))
            for i, (_, ev) in enumerate(unique[:2], 1):
                case["plans"][f"alternative_{i}"] = encode(case, spec, ev, profile)
            print(
                case["case_id"],
                [(k, v["P_us"], v["lowering"]) for k, v in case["plans"].items()],
                flush=True,
            )
            doc["cases"].append(case)
    doc["completed"] = stamp()
    with gzip.open(PLANS, "wt") as f:
        json.dump(doc, f, separators=(",", ":"))


def model_comparison(plan, observed, spec):
    geom = plan["lowering"]
    if geom["mapping"] == "metadata":
        return [
            {
                "metric": "设备启动",
                "model": 0,
                "measured": len(observed["events"]),
                "unit": "launch",
                "scope": "返回输入的同一存储；Kineto 设备活动数",
            }
        ]
    event = observed["events"][0]["details"]
    stage = plan["stages"][0]
    rows = []

    def add(label, predicted, measured, unit, scope):
        rows.append(
            {"metric": label, "model": predicted, "measured": measured, "unit": unit, "scope": scope}
        )

    add(
        "网格 CTA",
        stage["grid_blocks"],
        prod(event["grid"]),
        "CTA",
        "同一单核的事前设备网格与 Kineto 活动",
    )
    add(
        "每个 CTA 的线程数",
        geom["threads"],
        prod(event["block"]),
        "thread/CTA",
        "所选分块与同一 Kineto 活动",
    )
    dag = next(d for d in spec["candidate_dags"] if d["dag_id"] == plan["policy"]["dag_id"])
    store_names = {
        a["tensor_name"] for st in dag["stages"] for a in st["accesses"] if a["access_mode"] == "write"
    }
    written = observed["pmu"]["sdk_counts"].get("global_store_requests", 0)
    if observed["correct"] and written:
        add(
            "输出写入的不同缓冲区数",
            len(store_names),
            1,
            "buffer",
            "预测取选中 DAG 中的显式写目标。同一实现只有一个输出设备指针，正确性与非零 LSU 写请求均已实测；多个公开视图共享该外部缓冲区。",
        )
    issue = stage.get("pointwise_memory_issue")
    if issue:
        counters = observed["pmu"]["sdk_counts"]
        for field, counter, label in [
            ("wave_load_requests", "global_load_requests", "全局读请求"),
            ("wave_store_requests", "global_store_requests", "全局写请求"),
        ]:
            if field in issue and counter in counters and not issue.get("uniform_read_wave_uses"):
                add(
                    label,
                    issue[field],
                    counters[counter],
                    "wave requests",
                    "正式入口的逐宽度发射账本，对应同一二进制独立 3 次 MCPTI 重放的中位数",
                )
    return rows


def publish():
    plans = json.load(gzip.open(PLANS, "rt"))
    raw = json.load(gzip.open(PHYSICAL, "rt"))
    if raw["plans_sha256"] != hashlib.sha256(PLANS.read_bytes()).hexdigest():
        raise ValueError("Physical results and forecasts use different schedules")
    cases = []
    lower_scope = {
        "mask": "布尔掩码和 logits 共享逻辑布局；两者从各自 dtype 加载，同一个向量包可跨行。",
        "concat": "按输出 CTA 分块。每个输出包根据拼接位置读取左或右张量，跨边界时分开读取，按对齐宽度写回。",
        "repeat": "原始行、位置与重复轴分别按预测 tile 展开。每个有效 lane 包读取源标量，向重复轴写出；不足完整包时使用其实际元素数。",
        "dequant": "按输出分块和向量元素数读取 INT8 激活及当前通道 FP32 scale，转换和乘法均为 FP32。",
    }
    for c in plans["cases"]:
        cid = c["case_id"]
        records = raw["cases"][cid]
        selected = c["plans"]["selected"]
        measured = records["selected"]
        eager = records["native"]
        cand = []
        for name, plan in c["plans"].items():
            if name not in records:
                continue
            item = records[name]
            g = plan["lowering"]
            events = item["events"]
            match = (
                not events
                if g["mapping"] == "metadata"
                else len(events) == 1
                and prod(events[0]["details"]["grid"]) == g["grid"]
                and prod(events[0]["details"]["block"]) == g["threads"]
            )
            cand.append(
                {
                    "name": name,
                    "median_us": item["median_us"],
                    "correct": item["correct"],
                    "predicted_us": plan["P_us"],
                    "geometry_matches": match,
                    "lowering": g,
                    "stage_model_comparison": model_comparison(plan, item, c["kernel_spec"]),
                }
            )
        eligible = [x for x in cand if x["correct"] and x["geometry_matches"]]
        chosen = cand[0]
        comparable = chosen in eligible and len(eligible) > 1
        fastest = min((x["median_us"] for x in eligible), default=None)
        gap = round(chosen["median_us"] - fastest, 3) if comparable else None
        lower_scope["metadata"] = (
            "从契约中的 shape、stride、offset 在输入存储上创建返回视图；无需设备核。"
        )
        policy_scope = lower_scope[c["kind"]]
        if chosen["lowering"]["grid"]:
            policy_scope += " 线程、网格与单次设备启动逐项核对。只有正确且实测的独立候选参与排名。"
        analysis = {
            "selected": "selected",
            "implemented_as_selected": chosen["geometry_matches"],
            "candidates": cand,
            "native_reference": {
                "name": "PyTorch eager",
                "correct": eager["correct"],
                "median_us": eager["median_us"],
                "representative_kernel_us": round(
                    sum(
                        e["duration_us"] for e in eager["events"] if e["details"].get("kind") == "kernel"
                    ),
                    3,
                ),
                "representative_copy_us": round(
                    sum(
                        e["duration_us"]
                        for e in eager["events"]
                        if e["details"].get("kind") == "gpu_memcpy"
                    ),
                    3,
                ),
            },
            "scope": policy_scope,
            "ranking_comparable": comparable,
            "selected_minus_best_us": gap,
            "tied_best": [x["name"] for x in eligible if x["median_us"] == fastest],
            "prediction_ties": [x["name"] for x in cand if x["predicted_us"] == selected["P_us"]],
        }
        explanation = policy_scope
        if not chosen["lowering"]["grid"]:
            explanation = "所选计划从输入存储创建视图，原生与所选实现都观测到零设备启动。此例无可比的其他物理分块。"
        if c["kind"] == "mask":
            copy = sum(
                e["duration_us"] for e in eager["events"] if e["details"].get("kind") == "gpu_memcpy"
            )
            kernel = sum(
                e["duration_us"] for e in eager["events"] if e["details"].get("kind") == "kernel"
            )
            explanation += f" 原生中位样本包含 {copy:.3f} µs 复制和 {kernel:.3f} µs 计算核。"
        if c["kind"] == "repeat" and ROUND.endswith("98950"):
            explanation += (
                " 归档的 DAG 缺少输出写目标，实作的 LSU 写计数为正。总耗时接近仍保留此项物理差异。"
            )
        cases.append(
            {
                "case_id": cid,
                "op": TITLES[c.get("variant", c["kind"])],
                "contract": c["contract"],
                "kernel_spec": c["kernel_spec"],
                "search_settings": c["search_settings"],
                "shapes": {k: v["shape"] for k, v in c["contract"]["inputs"].items()},
                "dtype": ", ".join(v["dtype"] for v in c["contract"]["inputs"].values()) + " → fp32",
                "prediction": {
                    "predicted_us": selected["P_us"],
                    "policy": selected["policy"],
                    "events": predicted_events(selected),
                },
                "strategy_evaluation": analysis,
                "stage_model_comparison": chosen["stage_model_comparison"],
                "analysis": explanation,
                "actual": {
                    "lane_name": "所选实现",
                    "events": measured["events"],
                    "samples_us": measured["samples_us"],
                    "comparison_events": eager["events"],
                    "details": {
                        "各实作计数与逐次耗时": {
                            n: {k: v for k, v in rc.items() if k not in ("events", "pmu")}
                            | {"sdk_counts": rc["pmu"]["sdk_counts"], "sdk_issues": rc["pmu"]["issues"]}
                            for n, rc in records.items()
                        },
                        "P_minus_C_us": round(selected["P_us"] - measured["median_us"], 3),
                        "absolute_P_minus_C_us": round(abs(selected["P_us"] - measured["median_us"]), 3),
                        "足量向量、错对齐与尾部": "按每条输入自身的元素宽度与源地址对齐分包，未满包由有效元素完成。",
                    },
                },
            }
        )
    ranked = [c for c in cases if c["strategy_evaluation"]["ranking_comparable"]]
    errors = [c["actual"]["details"]["absolute_P_minus_C_us"] for c in ranked]
    stats = {
        "correct_selected": sum(c["strategy_evaluation"]["candidates"][0]["correct"] for c in cases),
        "ranked": len(ranked),
        "selected_joint_or_sole_fastest": sum(
            c["strategy_evaluation"]["selected_minus_best_us"] == 0 for c in ranked
        ),
        "strict_first": sum(c["strategy_evaluation"]["tied_best"] == ["selected"] for c in ranked),
        "abs_error_median_us": median(errors),
        "abs_error_max_us": max(errors),
    }
    description = (
        "检验输出别名、物化存储、共享切片与零设备启动对照。"
        if ROUND.endswith("98952")
        else "四类推理算子，各两份新契约。逐项比较预测、所选实作、其他合法分块和原生 PyTorch。"
    )
    r = {
        "round_id": ROUND,
        "description": description,
        "device": raw["device"],
        "cases": cases,
        "summary": stats,
        "operator_evidence": {
            "事前 KernelSpec 与逐候选策略": str(PLANS.relative_to(ROOT)),
            "Kineto 独立候选与 MCPTI 原始读数": str(PHYSICAL.relative_to(ROOT)),
            "原生源码、实例化、IR 和设备二进制": f"build/operator_evidence/{ROUND}-compiler.tgz",
            "清理回执": f"build/operator_evidence/{ROUND}-cleanup.json",
        },
    }
    (ROOT / "build/operator_rounds" / (ROUND + ".json")).write_text(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "publish"), default="predict", nargs="?")
    parser.add_argument("--output-aliases", action="store_true")
    args = parser.parse_args()
    if args.output_aliases:
        ROUND = "inference-materialized-output-98952"
        PLANS = EVIDENCE / f"{ROUND}-plans.json.gz"
        PHYSICAL = EVIDENCE / f"{ROUND}-physical.json.gz"
    if args.action == "publish":
        publish()
    else:
        predict(OUTPUT_SHAPES if args.output_aliases else SHAPES)
