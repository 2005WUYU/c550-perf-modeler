"""Build independent KernelSpec forecasts and report same-contract implementations on C550."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from math import ceil, prod
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import _apply_precision, _check_outputs, _kernel_body
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ExecutionMode


ROUND = "cross-domain-strategies-98943"
EVIDENCE = ROOT / "build/operator_evidence"
PLANS = EVIDENCE / f"{ROUND}-plans.json.gz"
RAW = EVIDENCE / f"{ROUND}-physical.json.gz"
SOURCES = {
    "bag": "def pooled_items(table, ids):\n    return F.embedding(ids, table).sum(dim=1)",
    "space": """def space_to_depth(x):
    n,c,h,w=x.shape
    tiles=x.view(n,c,h//2,2,w//2,2)
    return tiles.permute(0,1,3,5,2,4).contiguous().view(n,c*4,h//2,w//2)""",
    "audio": "def preemphasis(x):\n    return x[:,1:] - 0.9375*x[:,:-1]",
}
NAMES = {
    "bag": "推荐候选序列的 embedding bag 求和",
    "space": "图像空间到通道重排",
    "audio": "语音帧预加重",
}
GEOMETRIES = {
    "bag": [(29, 7, 48, 1009), (73, 11, 64, 1531)],
    "space": [(1, 7, 26, 42), (2, 5, 34, 58)],
    "audio": [(19, 1401), (37, 997)],
}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def tensor(shape, dtype):
    return {"shape": list(shape), "dtype": dtype}


def contract_for(family, shape):
    if family == "bag":
        b, k, d, vocab = shape
        inputs = {"table": tensor([vocab, d], "fp32"), "ids": tensor([b, k], "int64")}
        output = tensor([b, d], "fp32")
    elif family == "space":
        b, c, h, w = shape
        inputs = {"x": tensor(shape, "fp16")}
        output = tensor([b, 4 * c, h // 2, w // 2], "fp16")
    else:
        b, n = shape
        inputs = {"x": tensor(shape, "fp32")}
        output = tensor([b, n - 1], "fp32")
    precision = {"atol": 0.00001, "rtol": 0.00001} if family == "bag" else {"atol": 0, "rtol": 0}
    return {"code": SOURCES[family], "inputs": inputs, "outputs": output, "precision": precision}


def lower_geometry(family, shape, ev):
    """Translate the supported whole-CTA schedules, leaving other DAGs in the search result."""
    st = ev.strategy
    if st.split_k != 1 or st.pipeline_stages != 1 or st.launch_strategies or st.group_m != 1:
        return None
    if st.movement_engine.value != "lsu_scalar_vec":
        return None
    tiles = dict(st.tile_sizes)
    blocks = [s for s in ev.stage_breakdowns if s.device_kernel_launches]
    if len(blocks) != 1 or blocks[0].device_kernel_launches != 1:
        return None
    if family == "bag":
        b, k, d, _ = shape
        if (
            st.dag_id != "fused_kernel"
            or st.reduction_policy.value != "wave_shuffle"
            or any(str(getattr(r, "value", r)) != "register_retain" for _, r in st.edge_residences)
        ):
            return None
        extent = [b, k, d]
        if tiles.get(f"P1_{k}") != k or tiles.get(f"R1_{k}") != k:
            return None
    elif family == "space":
        b, c, h, w = shape
        extent = [b, c, 2, 2, h // 2, w // 2]
    else:
        b, n = shape
        extent = [b, n - 1]
        if st.dag_id != "fused_kernel":
            return None
    sizes = [tiles[f"P{i}_{n}"] for i, n in enumerate(extent)]
    grid = prod(ceil(n / t) for n, t in zip(extent, sizes))
    if grid != blocks[0].grid_blocks:
        return None
    return {
        "extent": extent,
        "tile": sizes,
        "threads": st.block_threads,
        "vector_bytes": st.vector_width_bytes,
        "grid": grid,
        "reduction": st.reduction_policy.value,
        "movement": st.movement_engine.value,
    }


def candidate(family, shape, spec, ev, profile):
    dag = next(d for d in spec.candidate_dags if d.dag_id == ev.strategy.dag_id)
    p, scope = _kernel_body(dag, ev, profile)
    return {
        "P_us": p,
        "timing_scope": scope,
        "stream_us": ev.predicted_latency_us,
        "strategy": asdict(ev.strategy),
        "stages": [asdict(x) for x in ev.stage_breakdowns],
        "lowering": lower_geometry(family, shape, ev),
    }


def predict(geometries=GEOMETRIES, description=None):
    profile_path = ROOT / "profiles/c550_operator_profile.json"
    profile = HardwareProfile.load_json(str(profile_path))
    doc = {
        "round_id": ROUND,
        "started": stamp(),
        "profile_sha256": hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        "model_inputs": "归档完整的 KernelSpec 与 C550 硬件档案。",
        "cases": [],
    }
    if description:
        doc["description"] = description
    for family, shapes in geometries.items():
        for shape in shapes:
            contract = contract_for(family, shape)
            spec = extract_kernel_spec(
                read_tensor_function(contract["code"]),
                contract["inputs"],
                declared_outputs=contract["outputs"],
                execution_mode=ExecutionMode.STREAM_AMORTIZED,
            )
            _check_outputs(contract["outputs"], spec.tags["output_contracts"])
            _apply_precision(spec.numerical_contract, contract["precision"])
            report = PerfModelingPlatform(profile, top_k_limit=128).evaluate_kernel(spec)
            chosen = candidate(family, shape, spec, report.optimal_strategy, profile)
            plans = {"selected": chosen}
            unique = {}
            for ev in report.top_k_equivalent_cluster:
                geom = lower_geometry(family, shape, ev)
                if geom and geom != chosen["lowering"]:
                    unique.setdefault(json.dumps(geom, sort_keys=True), ev)
            # Distinct CTA tile first, then the nearest remaining distinct realizable geometry.
            first = next(
                (
                    ev
                    for ev in unique.values()
                    if not chosen["lowering"]
                    or lower_geometry(family, shape, ev)["tile"] != chosen["lowering"]["tile"]
                ),
                None,
            )
            ordered = ([first] if first else []) + [v for v in unique.values() if v is not first]
            for i, ev in enumerate(ordered[:2], 1):
                plans[f"alternative_{i}"] = candidate(family, shape, spec, ev, profile)
            case_id = family + "_" + "_".join(map(str, shape))
            doc["cases"].append(
                dict(
                    case_id=case_id,
                    family=family,
                    shape=shape,
                    contract=contract,
                    kernel_spec=spec.to_dict(),
                    search_count=report.valid_candidates_evaluated,
                    strategies=plans,
                )
            )
            print(case_id, [(k, v["P_us"], v["lowering"]) for k, v in plans.items()], flush=True)
    doc["completed"] = stamp()
    with gzip.open(PLANS, "wt") as stream:
        json.dump(doc, stream, separators=(",", ":"), ensure_ascii=False)


def bind_single_use(plans):
    """Identify identical native realizations using the actual SSA uses and expected work."""
    aliases = {}
    for case in plans["cases"]:
        winner = case["strategies"]["selected"]
        if case["family"] != "bag" or winner["lowering"] is not None:
            continue
        dag = next(
            d
            for d in case["kernel_spec"]["candidate_dags"]
            if d["dag_id"] == winner["strategy"]["dag_id"]
        )
        if len(dag["edges"]) != 1:
            continue
        edge = dag["edges"][0]
        if edge["producer_layout"] != edge["consumer_layout"] or edge["consumer_layout"] is None:
            continue
        if winner["strategy"]["edge_residences"] != [[edge["edge_id"], "reread_source"]]:
            continue
        other_fields = {k: v for k, v in winner["strategy"].items() if k != "edge_residences"}
        for name, alternative in case["strategies"].items():
            geometry = alternative["lowering"]
            if not geometry or alternative["strategy"]["edge_residences"] != [
                [edge["edge_id"], "register_retain"]
            ]:
                continue
            if other_fields != {
                k: v for k, v in alternative["strategy"].items() if k != "edge_residences"
            }:
                continue
            b, k, d, _ = case["shape"]
            rw = [stage["hbm_bytes"] for stage in winner["stages"]]
            if rw != [b * k * d * 4 + b * k * 8, b * d * 4] or rw != [
                s["hbm_bytes"] for s in alternative["stages"]
            ]:
                continue
            aliases[case["case_id"]] = {
                "selected": name,
                "edge": edge["edge_id"],
                "indexed_axes": edge["indexed_axes"],
                "geometry": geometry,
                "logical_table_elements": b * k * d,
                "logical_index_elements": b * k,
                "accounted_stage_bytes": rw,
                "basis": "A single gather output feeds only the bag sum, with identical "
                "producer/consumer layouts. Fetch the indexed vector at its only use; each table element is "
                "consumed in the producing lane. Both abstract policies generate the same compiled kernel.",
            }
    return aliases


def archive_bindings():
    with gzip.open(PLANS, "rt") as f:
        doc = json.load(f)
    path = EVIDENCE / f"{ROUND}-bindings.json"
    path.write_text(
        json.dumps(
            {
                "prepared": stamp(),
                "forecast_sha256": hashlib.sha256(PLANS.read_bytes()).hexdigest(),
                "aliases": bind_single_use(doc),
            },
            indent=2,
        )
        + "\n"
    )


def predicted_events(plan):
    events = []
    cursor = 0.0
    for stage in plan["stages"]:
        duration = stage["stage_total_us"] - (
            stage["launch_sync_us"] if stage["device_kernel_launches"] else 0
        )
        events.append(
            dict(
                name=stage["stage_id"],
                start_us=round(cursor, 3),
                duration_us=round(duration, 3),
                stream=0,
                details=stage,
            )
        )
        cursor += duration
    return events


def publish(round_id, plans_path, raw_path):
    with gzip.open(plans_path, "rt") as f:
        forecast = json.load(f)
    with gzip.open(raw_path, "rt") as f:
        physical = json.load(f)
    audio_path = EVIDENCE / f"{round_id}-audio-physical.json.gz"
    rounded_audio = {"cases": {}, "plans_sha256": physical["plans_sha256"]}
    if audio_path.exists():
        with gzip.open(audio_path, "rt") as stream:
            rounded_audio = json.load(stream)
    if (
        physical["plans_sha256"] != rounded_audio["plans_sha256"]
        or physical["plans_sha256"] != hashlib.sha256(plans_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Measurements belong to a different forecast")
    records = []
    for case in forecast["cases"]:
        cid = case["case_id"]
        first = physical["cases"][cid]
        raw = rounded_audio["cases"].get(cid, first)
        plans = case["strategies"]
        winner = plans["selected"]
        alias = physical["lowering_aliases"].get(cid)
        native = raw["native"]
        candidates = []
        for name, measured in raw.items():
            if name == "native":
                continue
            plan = plans[name]
            geom = measured["geometry"]
            dev = measured["events"]
            matched = (
                len(dev) == 1
                and prod(dev[0]["details"]["grid"]) == geom["grid"]
                and prod(dev[0]["details"]["block"]) == geom["threads"]
            )
            candidates.append(
                dict(
                    name=name,
                    median_us=measured["median_us"],
                    correct=measured["correct"],
                    predicted_us=plan["P_us"],
                    geometry_matches=matched,
                    shared_with=[alias["selected"]] if alias and name == "selected" else [],
                )
            )
        selected = next((x for x in candidates if x["name"] == "selected"), None)
        correct = [x for x in candidates if x["correct"] and x["geometry_matches"]]
        fastest = min((x["median_us"] for x in correct), default=None)
        pairwise = {}
        if selected and selected in correct:
            for alternative in correct:
                name = alternative["name"]
                if name == "selected":
                    continue
                diffs = [
                    round(a - b, 6)
                    for a, b in zip(raw["selected"]["samples_us"], raw[name]["samples_us"], strict=True)
                ]
                pairwise[name] = {
                    "selected_faster": sum(x < 0 for x in diffs),
                    "same_timestamp_duration": diffs.count(0),
                    "selected_slower": sum(x > 0 for x in diffs),
                    "median_C_selected_minus_C_other_us": median(diffs),
                }
        ranked = selected is not None and selected in correct and len(correct) > 1
        gap = round(selected["median_us"] - fastest, 3) if ranked else None
        strategy_eval = {
            "native_reference": {
                "name": "PyTorch eager",
                "median_us": native["median_us"],
                "correct": native["correct"],
            },
            "selected": "selected",
            "implemented_as_selected": selected["geometry_matches"] if selected else None,
            "candidates": candidates,
            "ranking_comparable": ranked,
            "selected_minus_best_us": gap,
            "tied_best": [x["name"] for x in correct if x["median_us"] == fastest],
            "prediction_ties": [x["name"] for x in candidates if x["predicted_us"] == winner["P_us"]],
            "scope": "同一输入、dtype 与容差，逐项对照合法候选的独立二进制。原生为 PyTorch eager。"
            "CTA 分块、线程、向量字节由事前计划生成；两端排列不连续或尾部不足时按元素收尾。"
            "排名仅覆盖已实现且实测通过的候选。",
            "lowering_alias": alias,
            "paired_repeats": pairwise,
        }
        abs_c = abs(winner["P_us"] - selected["median_us"]) if selected and selected in correct else None
        sample = raw["selected"] if selected else native
        records.append(
            {
                "case_id": cid,
                "op": NAMES[case["family"]],
                "dtype": case["contract"]["outputs"]["dtype"],
                "contract": case["contract"],
                "kernel_spec": case["kernel_spec"],
                "search_settings": {
                    "profile": "c550_operator_profile.json",
                    "max_candidates": 2500,
                    "max_candidates_per_dag": 2500,
                    "price_independent_launches": False,
                    "top_k_limit": 128,
                    "equivalence_band_pct": 5.0,
                },
                "shapes": {k: v["shape"] for k, v in case["contract"]["inputs"].items()},
                "prediction": {
                    "predicted_us": winner["P_us"],
                    "policy": winner["strategy"],
                    "events": predicted_events(winner),
                },
                "actual": {
                    "lane_name": "所选实现" if selected else "原生",
                    "events": sample["events"],
                    "comparison_events": native["events"],
                    "samples_us": sample["samples_us"],
                    "details": {
                        "配对实现": {
                            n: {k: v for k, v in x.items() if k != "events"} for n, x in raw.items()
                        },
                        "原生内核事件": native["events"],
                        "已验证搜索点": case["search_count"],
                        "首次精度对照": (
                            {
                                n: {"correct": x["correct"], "max_abs": x["max_abs"]}
                                for n, x in first.items()
                            }
                            if cid in rounded_audio["cases"]
                            else None
                        ),
                        "计数口径": "同一输入缓存预热，MCPTI 独立重放。DRAM SDK 的数值与逻辑张量字节口径不同。保留各指标的原始读数和 SDK 错误。",
                        "P_minus_C_us": (
                            round(winner["P_us"] - selected["median_us"], 3)
                            if abs_c is not None
                            else None
                        ),
                        "absolute_P_minus_C_us": round(abs_c, 3) if abs_c is not None else None,
                    },
                },
                "strategy_evaluation": strategy_eval,
                "analysis": (
                    "同一单用 gather→sum 边按需读取可与立即寄存器传递合并为同一个核，两个抽象策略共享一次实测。"
                    if alias
                    else strategy_eval["scope"]
                ),
            }
        )
    summary = {
        "ranked": sum(r["strategy_evaluation"]["ranking_comparable"] for r in records),
        "selected_joint_or_sole_fastest": sum(
            r["strategy_evaluation"]["selected_minus_best_us"] == 0 for r in records
        ),
        "correct_selected": sum(
            any(x["name"] == "selected" and x["correct"] for x in r["strategy_evaluation"]["candidates"])
            for r in records
        ),
    }
    errors = [
        r["actual"]["details"]["absolute_P_minus_C_us"]
        for r in records
        if r["actual"]["details"]["absolute_P_minus_C_us"] is not None
    ]
    summary.update(
        abs_error_median_us=median(errors) if errors else None,
        abs_error_max_us=max(errors, default=None),
        strict_first=sum(
            r["strategy_evaluation"]["selected_minus_best_us"] == 0
            and len(r["strategy_evaluation"]["tied_best"]) == 1
            for r in records
        ),
    )
    return {
        "round_id": round_id,
        "description": forecast.get(
            "description",
            "推荐 embedding bag 求和、视觉空间到通道重排和语音预加重。每类两个新几何，分开记录选优与耗时。",
        ),
        "device": physical["device"],
        "summary": summary,
        "cases": records,
        "operator_evidence": {
            "事前 KernelSpec 与候选": str(plans_path.relative_to(ROOT)),
            "逐次设备观测与 MCPTI": str(raw_path.relative_to(ROOT)),
            **(
                {"逐条舍入修正后的语音实测": str(audio_path.relative_to(ROOT))}
                if audio_path.exists()
                else {}
            ),
            "编译器产物": f"build/operator_evidence/{round_id}-compiler.tgz",
            "单用边与实现的对应关系": f"build/operator_evidence/{round_id}-bindings.json",
        },
    }


def write_round(round_id, plans_path, raw_path):
    report = publish(round_id, plans_path, raw_path)
    if round_id == "cross-domain-issue-98946":
        second_id = round_id + "-final"
        second = publish(
            second_id,
            EVIDENCE / f"{second_id}-plans.json.gz",
            EVIDENCE / f"{second_id}-physical.json.gz",
        )
        diagnostic_path = EVIDENCE / f"{round_id}-diagnosis.json"
        diagnostic = json.loads(diagnostic_path.read_text())
        report["operator_evidence"]["上轮误差与本轮逐策略对账"] = str(diagnostic_path.relative_to(ROOT))
        for key, path in second["operator_evidence"].items():
            report["operator_evidence"]["最终版本 · " + key] = path
        for batch, title, rows in [
            (round_id, "寄存器生命周期", report["cases"]),
            (second_id, "修正生命周期与在途窗口", second["cases"]),
        ]:
            report["operator_evidence"][
                title + " · 独立 LSU 复测"
            ] = f"build/operator_evidence/{batch}-requests.json.gz"
            for row in rows:
                row["prediction"]["model_revision"] = title
                comparison = diagnostic["new_contracts"][row["case_id"]]
                row["actual"]["details"]["逐分块请求账本"] = comparison
                row["analysis"] += (
                    " 该输入的事前模型版本为 "
                    + title
                    + "。 逐分块记录列出源级波请求与单独重放的 LSU 计数。"
                )
        report["cases"].extend(second["cases"])
        for key in ("ranked", "selected_joint_or_sole_fastest", "correct_selected", "strict_first"):
            report["summary"][key] += second["summary"][key]
        errors = [r["actual"]["details"]["absolute_P_minus_C_us"] for r in report["cases"]]
        report["summary"].update(abs_error_median_us=median(errors), abs_error_max_us=max(errors))
        report["description"] = (
            "索引读取→求和。生命周期修正后两例，补全在途窗口后另两例。逐分块对照 LSU 读写请求与 15 次设备耗时。"
        )
    report["operator_evidence"]["远程清理回执"] = f"build/operator_evidence/{round_id}-cleanup.json"
    path = ROOT / "build/operator_rounds" / (round_id + ".json")
    path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(report["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("predict", "bindings", "publish"), default="predict", nargs="?"
    )
    parser.add_argument(
        "--gather-holdout", action="store_true", help="Use the two new single-use gather contracts."
    )
    parser.add_argument(
        "--gather-final",
        action="store_true",
        help="Use unseen shapes after removing the artificial extra in-flight window.",
    )
    args = parser.parse_args()
    if args.gather_holdout or args.gather_final:
        ROUND = "cross-domain-issue-98946-final" if args.gather_final else "cross-domain-issue-98946"
        PLANS = EVIDENCE / f"{ROUND}-plans.json.gz"
        RAW = EVIDENCE / f"{ROUND}-physical.json.gz"
    action = args.action
    if action == "bindings":
        archive_bindings()
    elif action == "publish":
        if args.gather_final:
            raise SystemExit("Both batches are published together with --gather-holdout")
        write_round(ROUND, PLANS, RAW)
    elif args.gather_final:
        predict(
            {"bag": [(79, 7, 112, 1867), (101, 17, 80, 2399)]},
            "单用取值逐包归约，修正寄存器生命周期与在途窗口后的两个新输入。",
        )
    elif args.gather_holdout:
        predict(
            {"bag": [(67, 9, 80, 1217), (91, 13, 96, 2053)]},
            "单用索引读取到归约的寄存器生命周期。两个新形状对照原生和多个分块。",
        )
    else:
        predict()
