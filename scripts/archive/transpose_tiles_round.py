"""Predict output-owned and shared CTA materializations and publish C550 comparisons."""

import argparse
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from math import ceil, prod
from statistics import median

from inference_diversity import (
    ROOT,
    EVIDENCE,
    extract_kernel_spec,
    read_tensor_function,
    ExecutionMode,
    HardwareProfile,
    PerfModelingPlatform,
    _kernel_body,
    _apply_precision,
    _check_outputs,
    stamp,
    predicted_events,
)
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.tiled_transpose import DAG_ID
from perf_modeler.schemas.types import MovementEngine, SwizzleMode


ROUND = "materialized-transpose-98959"
PLANS = EVIDENCE / f"{ROUND}-plans.json.gz"
RAW = EVIDENCE / f"{ROUND}-physical.json.gz"
SHAPES = [(173, 431, 173), (289, 407, 336)]
ACCESS_SCOPE = (
    "每个活跃 lane 原样搬运一个 32 位存储字，shared memory 每行填充 4 字节。"
    "两份 C550 实测使用 FP32。其他 32 位类型可沿用这一路径的访存模型，本轮缺少它们的真机验证。"
    "1、2、8 字节元素的转置还需分别建模读写指令、打包方式和 shared bank 访问。"
)


def input_lines(geometry, shape, width, wave):
    """Count distinct aligned input cache lines touched per wave load instruction, before cache hits."""
    rows, cols, pitch = shape
    tr, tc = geometry["tile"]
    vector = geometry["vector_elements"]
    shared = geometry["mapping"] == "shared"
    requests = touches = 0
    for r0 in range(0, rows, tr):
        for c0 in range(0, cols, tc):
            packs = ceil(tc / vector)
            elements = tr * tc if shared else tr * packs
            for base in range(0, elements, wave):
                for v in range(vector):
                    lines = set()
                    for idx in range(base, min(base + wave, elements)):
                        if shared:
                            r, c = r0 + idx % tr, c0 + idx // tr
                        else:
                            r, c = r0 + idx // packs, c0 + (idx % packs) * vector + v
                        if r < rows and c < min(cols, c0 + tc):
                            lines.add(((c * pitch + r) * 4) // width)
                    requests += bool(lines)
                    touches += len(lines)
    return {
        "wave_load_instructions": requests,
        "precache_line_touches": touches,
        "useful_bytes": rows * cols * 4,
        "cache_line_bytes": width,
        "useful_bytes_per_touched_line": rows * cols * 4 / touches,
    }


def predict():
    profile_path = ROOT / "profiles/c550_operator_profile.json"
    hw = HardwareProfile.load_json(str(profile_path))
    saved = dict(
        round_id=ROUND,
        started=stamp(),
        profile_sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        cases=[],
    )
    for rows, cols, pitch in SHAPES:
        c = {
            "code": "def channels_first(x): return x.transpose(0,1).contiguous()",
            "inputs": {"x": {"shape": [cols, rows], "dtype": "fp32", "strides": [pitch, 1]}},
            "outputs": {"shape": [rows, cols], "dtype": "fp32"},
            "precision": {"atol": 0, "rtol": 0},
        }
        spec = extract_kernel_spec(
            read_tensor_function(c["code"]),
            c["inputs"],
            declared_outputs=c["outputs"],
            execution_mode=ExecutionMode.STREAM_AMORTIZED,
        )
        _check_outputs(c["outputs"], spec.tags["output_contracts"])
        _apply_precision(spec.numerical_contract, c["precision"])
        report = PerfModelingPlatform(
            hw, price_independent_launches=True, top_k_limit=128
        ).evaluate_kernel(spec)
        dags = {d.dag_id: d for d in spec.candidate_dags}

        def price(point):
            dag = dags[point.dag_id]
            ok, _, reason, occ = check_constraints_and_occupancy(spec, dag, point, hw)
            if not ok:
                raise ValueError(reason)
            _, _, stages = evaluate_strategy_cost(
                spec, dag, point, occ, hw, independent_hardware_launches=True
            )
            (st,) = stages
            active = dag.stages[0].active_axes
            tile = [point.tile_dict()[a] for a in active]
            if (
                point.row_vector_elements
                or point.linear_vector_elements
                or st.grid_blocks != ceil(rows / tile[0]) * ceil(cols / tile[1])
            ):
                raise ValueError("Lowering requires a two-dimensional Cartesian tile")
            geo = {
                "mapping": "shared" if dag.dag_id == DAG_ID else "direct",
                "tile": tile,
                "threads": point.block_threads,
                "grid": st.grid_blocks,
                "vector_elements": point.vector_width_bytes // 4,
                "shared_bytes": occ.shared_mem_bytes_per_block,
            }
            return dict(
                P_us=round(st.stage_total_us - st.launch_sync_us, 3),
                policy=asdict(point),
                stages=[asdict(st)],
                lowering=geo,
                lines=input_lines(
                    geo, (rows, cols, pitch), hw.quota.cache_line_bytes, hw.quota.wave_size
                ),
            )

        direct = report.best_per_dag_points["unfused_eager"]
        shared = report.best_per_dag_points[DAG_ID]
        selected = report.optimal_strategy.strategy
        candidates = {
            "selected": selected,
            "best_direct" if selected.dag_id == DAG_ID else "best_shared": (
                direct if selected.dag_id == DAG_ID else shared
            ),
        }
        candidates["direct_same_tile"] = replace(
            shared,
            dag_id=direct.dag_id,
            movement_engine=MovementEngine.LSU_SCALAR_VEC,
            swizzle_mode=SwizzleMode.NONE,
        )
        plans = {name: price(point) for name, point in candidates.items()}
        cid = f"transpose_{rows}_{cols}_pitch_{pitch}"
        saved["cases"].append(
            dict(
                case_id=cid,
                shape=[rows, cols, pitch],
                contract=c,
                kernel_spec=spec.to_dict(),
                search_settings={
                    "profile": profile_path.name,
                    "max_candidates": 2500,
                    "price_independent_launches": True,
                    "equivalence_band_pct": 5.0,
                    "top_k_limit": 128,
                },
                plans=plans,
            )
        )
        print(cid, [(n, v["P_us"], v["lowering"]) for n, v in plans.items()])
    saved["completed"] = stamp()
    with gzip.open(PLANS, "wt") as f:
        json.dump(saved, f, separators=(",", ":"))


def publish():
    plans = json.load(gzip.open(PLANS, "rt"))
    raw = json.load(gzip.open(RAW, "rt"))
    if raw["plans_sha256"] != hashlib.sha256(PLANS.read_bytes()).hexdigest():
        raise ValueError("The device run used different input schedules.")
    cases = []
    for c in plans["cases"]:
        data = raw["cases"][c["case_id"]]
        scored = []
        for name, p in c["plans"].items():
            observed = data[name]
            g = p["lowering"]
            (event,) = observed["events"]
            resources = event["details"]
            aligned = prod(resources["grid"]) == g["grid"] and prod(resources["block"]) == g["threads"]
            counters = observed["pmu"]["sdk_counts"]
            metrics = [
                dict(
                    metric="启动 CTA",
                    model=g["grid"],
                    measured=prod(resources["grid"]),
                    unit="CTA",
                    scope="同一核的 Kineto grid",
                ),
                dict(
                    metric="每 CTA 线程",
                    model=g["threads"],
                    measured=prod(resources["block"]),
                    unit="thread",
                    scope="同一核的 Kineto block",
                ),
                dict(
                    metric="全局 wave 读请求",
                    model=p["lines"]["wave_load_instructions"],
                    measured=counters.get("global_load_requests"),
                    unit="wave 请求",
                    scope="同一二进制；按发射访问和边界谓词计算，MCPTI 三次采集。",
                ),
            ]
            scored.append(
                dict(
                    name=name,
                    median_us=observed["median_us"],
                    predicted_us=p["P_us"],
                    correct=observed["correct"],
                    geometry_matches=aligned,
                    lowering=g,
                    stage_model_comparison=metrics,
                    model_precache_line_touches=p["lines"]["precache_line_touches"],
                    measured_l2_transactions=counters.get("l2_read_transactions"),
                )
            )
        fast = min(s["median_us"] for s in scored if s["correct"] and s["geometry_matches"])
        chosen = scored[0]
        sel = c["plans"]["selected"]
        measured = data["selected"]
        native = data["native"]
        err = round(sel["P_us"] - measured["median_us"], 3)
        matches = (
            chosen["geometry_matches"]
            and measured["correct"]
            and measured["input_strides"] == c["contract"]["inputs"]["x"]["strides"]
        )
        ranking = dict(
            selected="selected",
            implemented_as_selected=matches,
            candidates=scored,
            native_reference=dict(
                name="PyTorch eager", correct=native["correct"], median_us=native["median_us"]
            ),
            ranking_comparable=matches and len(scored) > 1,
            selected_minus_best_us=round(chosen["median_us"] - fast, 3),
            tied_best=[s["name"] for s in scored if s["correct"] and s["median_us"] == fast],
            prediction_ties=[s["name"] for s in scored if s["predicted_us"] == sel["P_us"]],
            scope=ACCESS_SCOPE + " 各候选使用同一输入，轮换计时 21 次，每个 MCPTI 事件重放 3 次。",
        )
        reg = scored[-1]
        description = (
            f"同 {chosen['lowering']['tile']} 分块和线程数下，shared 与直接读触及的逻辑缓存行分别为 "
            f"{chosen['model_precache_line_touches']} 和 {reg['model_precache_line_touches']}；MCPTI L2 读事务分别为 "
            f"{chosen['measured_l2_transactions']} 和 {reg['measured_l2_transactions']}。两者设备时间分别为 "
            f"{chosen['median_us']:.3f} 和 {reg['median_us']:.3f} µs。单个 wave 同条读指令中相同的缓存行只计一次；"
            "不同指令对同一行的访问重复计入，实际 L2 事务单独展示。"
        )
        cases.append(
            dict(
                case_id=c["case_id"],
                op="二维稠密转置物化",
                dtype="fp32 → fp32",
                contract=c["contract"],
                shapes={"x": c["contract"]["inputs"]["x"]["shape"]},
                kernel_spec=c["kernel_spec"],
                search_settings=c["search_settings"],
                prediction=dict(
                    predicted_us=sel["P_us"], policy=sel["policy"], events=predicted_events(sel)
                ),
                strategy_evaluation=ranking,
                stage_model_comparison=chosen["stage_model_comparison"],
                analysis=description,
                actual=dict(
                    lane_name="所选 shared 实现",
                    events=measured["events"],
                    samples_us=measured["samples_us"],
                    comparison_events=native["events"],
                    details=dict(
                        P_minus_C_us=err,
                        absolute_P_minus_C_us=abs(err),
                        P_minus_N_us=round(sel["P_us"] - native["median_us"], 3),
                        implementations={
                            n: {
                                "samples_us": v["samples_us"],
                                "sdk_counts": v["pmu"]["sdk_counts"],
                                "issues": v["pmu"]["issues"],
                                "max_abs": v["max_abs"],
                                "observed_shape_strides": [v["input_strides"], v["output_strides"]],
                            }
                            for n, v in data.items()
                        },
                    ),
                ),
            )
        )
    comparable = [c for c in cases if c["strategy_evaluation"]["ranking_comparable"]]
    errors = [c["actual"]["details"]["absolute_P_minus_C_us"] for c in comparable]
    report = dict(
        round_id=ROUND,
        description=ACCESS_SCOPE + " 两组非方形矩阵分别使用紧密行距和带填充的行距，均比较了同分块的直接读取。",
        device=raw["device"],
        summary=dict(
            correct_selected=sum(c["strategy_evaluation"]["candidates"][0]["correct"] for c in cases),
            ranked=len(comparable),
            selected_joint_or_sole_fastest=sum(
                c["strategy_evaluation"]["selected_minus_best_us"] == 0 for c in comparable
            ),
            strict_first=sum(c["strategy_evaluation"]["tied_best"] == ["selected"] for c in comparable),
            abs_error_median_us=median(errors),
            abs_error_max_us=max(errors),
        ),
        cases=cases,
        operator_evidence={
            "事前预测与逐 wave 地址": str(PLANS.relative_to(ROOT)),
            "Kineto 与 MCPTI": str(RAW.relative_to(ROOT)),
            "源码、IR 与二进制": f"build/operator_evidence/{ROUND}-compiler.tgz",
            "远端清理": f"build/operator_evidence/{ROUND}-cleanup.json",
        },
    )
    (ROOT / "build/operator_rounds" / f"{ROUND}.json").write_text(
        json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    print(report["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["predict", "publish"])
    (predict if parser.parse_args().action == "predict" else publish)()
