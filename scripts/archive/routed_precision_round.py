"""Conditional FP32 per-wave projection and same-schedule retrospective checks for archived routed calls."""

import argparse
from collections import Counter
import gzip
import json
from statistics import median

from routed_expert_round import EVIDENCE, ROOT, PLAN, ROUND as PREVIOUS
from source_operator_round import DEFAULT_PROFILE, read_json, timestamp
from vllm_fused_contracts import lower_fused
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.core.routed_expert_service import routed_report
from perf_modeler.schemas.kernel_schema import KernelSpec
from perf_modeler.schemas.profile_schema import HardwareProfile

ROUND = "routed-precision-98967"
PRIOR = EVIDENCE / f"{ROUND}-plan.json.gz"
MEASURED = EVIDENCE / f"{ROUND}-raw.json.gz"
BINDINGS = EVIDENCE / f"{ROUND}-98909-replays.json"


def prepare():
    # Same actual inputs and output precision. The new proof consumes domain information that the earlier request lacked.
    chosen = [
        read_json(PLAN)["cases"][1],
        read_json(EVIDENCE / f"{PREVIOUS}-repack-plan.json.gz")["cases"][-1],
    ]
    for c in chosen:
        c["case_id"] += "-declared-lattice"
        r = c["contract"]
        cert = dict(
            reference="fp64_dot_to_bf16",
            operand_abs_max=[3, 3],
            operand_quantum_log2=[0, 0],
            mode="guaranteed",
        )
        if c["weighted"]:
            cert.update(route_weight_abs_max=0.5, route_weight_quantum_log2=-4)
        r["precision"]["dot_roundoff"] = cert
        pred = evaluate_source(**r, include_kernel_spec=True)
        c.update(
            kernel_spec=pred.pop("kernel_spec"), prediction=pred, exact_lattice=True
        )
    with gzip.open(PRIOR, "wt") as f:
        json.dump(
            dict(round_id=ROUND, created_at=timestamp(), cases=chosen),
            f,
            separators=(",", ":"),
        )
    for c in chosen:
        print(
            c["case_id"],
            [
                (p["name"], p["predicted_us"])
                for p in c["prediction"]["routed_experts"]["candidates"]
            ],
        )


def historical():
    hw = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    captures = read_json(EVIDENCE / "vllm-expert-routing-98935-calls.json.gz")
    plan = read_json(EVIDENCE / "vllm-grouped-98909-plan.json")
    archive = read_json(EVIDENCE / "vllm-grouped-98909-raw.json.gz")
    physical = {(c["id"], c["marker"]): c for c in archive["cases"]}
    rows = []
    for p in plan["cases"]:
        cid, marker = p["id"], p["marker"]
        measured = physical[cid, marker]
        request = lower_fused(captures["contracts"][cid])
        shape = evaluate_source(**request, profile=hw, include_kernel_spec=True)
        meta = shape["routed_experts"]
        counts = Counter(measured["synthetic_routing_flat"])
        assert {int(k): v for k, v in p["histogram"].items()} == counts
        histogram = [counts[x] for x in range(p["expert_count"])]
        report = routed_report(
            hw,
            KernelSpec.from_dict(shape["kernel_spec"]),
            histogram=histogram,
            row_block=p["selected"]["block_m"],
        )
        keys = ["block_m", "block_n", "block_k", "warps"]
        (same,) = [
            c
            for c in report["routed_experts"]["candidates"]
            if all(c[k] == p["selected"][k] for k in keys)
        ]
        pt = same["predicted_us"]
        replay = measured["profiles"]["candidate"]
        native = measured["profiles"]["native"]
        ct = replay["p50_us"]
        nt = native["p50_us"]
        rows.append(
            dict(
                marker=marker,
                cid=cid,
                parent=p["parent"],
                rank=p["rank"],
                step=p["step"],
                phase=p["phase"],
                T=p["M_arg"],
                N=p["N"],
                K=p["K"],
                experts=p["expert_count"],
                topk=p["input_rows_per_token"],
                schedule={k: same[k] for k in keys},
                selected_now=report["selected"]["strategy"]["name"],
                rerun_same_schedule=same["name"],
                exact_group_lengths=histogram,
                useful_flops=meta["useful_flops"],
                shape_only_cold_weight_bytes=meta["cold_weight_bytes_range"],
                conditional_cold_weight_bytes=report["routed_experts"][
                    "resource_ledger"
                ]["cold_weight_bytes"],
                padded_rows=same["padded_rows"],
                P_us=pt,
                C_us=ct,
                N_us=nt,
                P_minus_C_us=pt - ct,
                abs_P_minus_C_us=abs(pt - ct),
                signed_relative_to_C_pct=100 * (pt - ct) / ct,
                abs_relative_to_C_pct=100 * abs(pt - ct) / ct,
                abs_P_minus_N_us=abs(pt - nt),
                signed_relative_to_N_pct=100 * (pt - nt) / nt,
                abs_relative_to_N_pct=100 * abs(pt - nt) / nt,
                checks=measured["checks"],
                candidate_events=replay["representative"],
                candidate_samples_us=replay["samples_us"],
                native_events=native["representative"],
            )
        )
    assert len(rows) == len(physical) == 16
    out = dict(
        rows=rows,
        scope="同 marker、同直方图、同索引重放、同行列/K分块和wave数。C/N 为 98909 独立重放；P 为当前事后对同一实作预算。服务采集时间另算。",
        conditioning="重放的 Kineto 各轮复用相同输入。预算按冷权重，98909 的 MCPTI 为冷态，Kineto 未强制清空缓存。",
        median_abs_pc_us=median(r["abs_P_minus_C_us"] for r in rows),
        median_abs_pc_pct=median(r["abs_relative_to_C_pct"] for r in rows),
        mean_abs_pc_pct=sum(r["abs_relative_to_C_pct"] for r in rows) / len(rows),
    )
    BINDINGS.write_text(
        json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    for r in rows:
        print(
            r["marker"],
            f"{r['P_us']:.2f}",
            f"{r['C_us']:.2f}",
            f"{r['N_us']:.2f}",
            f"{r['abs_relative_to_C_pct']:.1f}%",
        )
    print(out["median_abs_pc_us"], out["median_abs_pc_pct"], out["mean_abs_pc_pct"])


def publish():
    from math import ceil, prod
    from collections import defaultdict

    raw = read_json(MEASURED)
    original = read_json(PRIOR)
    physical = {row["case_id"]: row["paths"] for row in raw["cases"]}
    cases = []
    for c in original["cases"]:
        pred = c["prediction"]
        path = physical[c["case_id"]]
        selected = pred["selected"]["strategy"]["name"]
        chosen = path[selected]
        native = path["native"]
        candidates = []
        for q in pred["routed_experts"]["candidates"]:
            measured = path[q["name"]]
            (event,) = measured["events"]
            matches = (
                prod(event["details"]["grid"]) == q["launch_grid_ctas"]
                and prod(event["details"]["block"]) == q["block_threads"]
            )
            candidates.append(
                dict(
                    name=q["name"],
                    predicted_us=q["predicted_us"],
                    median_us=measured["median_us"],
                    geometry_matches=matches,
                    correct=measured["correct"],
                    max_abs=measured["max_abs"],
                    differing=measured["differing"],
                    samples_us=measured["samples_us"],
                )
            )
        # A later serialization change names the FMA DAG explicitly. These prior costs are immutable.
        from perf_modeler.core.routed_fma import bind_routed_precision

        archived_spec = KernelSpec.from_dict(c["kernel_spec"])
        bind_routed_precision(archived_spec)
        p = pred["selected"]["strategy"]
        cases.append(
            dict(
                case_id=c["case_id"],
                shapes=c["shapes"],
                op="有界格点的路由分组 FP32 FMA",
                dtype="bf16",
                contract=c["contract"],
                kernel_spec=archived_spec.to_dict(),
                search_settings=dict(
                    profile="c550_operator_profile.json", solver="routed_report"
                ),
                prediction=dict(predicted_us=pred["predicted_us"], policy=p, events=[]),
                actual=dict(
                    events=chosen["events"],
                    samples_us=chosen["samples_us"],
                    details=dict(
                        condition="相同输入、FP64 参考和零容差；此次额外向模型声明输入格点，每次 Kineto/MCPTI 调用前写 64 MiB 缓冲。",
                        certification=p["proof"],
                        resource_budgets_us=p["budget_us"],
                        paths=path,
                    ),
                ),
                strategy_evaluation=dict(
                    selected=selected,
                    implemented_as_selected=next(
                        r["geometry_matches"]
                        for r in candidates
                        if r["name"] == selected
                    ),
                    candidates=candidates,
                    ranking_comparable=all(
                        r["correct"] and r["geometry_matches"] for r in candidates
                    ),
                    native_reference=dict(
                        name="vLLM 原生服务库",
                        median_us=native["median_us"],
                        correct=native["correct"],
                    ),
                    scope="逐位数值零容差的域内新契约；FP32 部分积和 SIMD 树中的每个部分和均有界。",
                ),
                stage_model_comparison=[
                    dict(
                        metric="wave 全局读指令",
                        model=p["wave_load_requests"],
                        measured=chosen["pmu"]["sdk_counts"].get(
                            "global_load_requests"
                        ),
                        unit="wave 请求",
                        scope="包括读取边界、路由、专家号、矩阵权重与激活。编译器可能合并标量加载。",
                    )
                ],
            )
        )
    calls = read_json(BINDINGS)["rows"]
    archive = read_json(EVIDENCE / "vllm-expert-routing-98935-calls.json.gz")
    independent = read_json(EVIDENCE / "vllm-grouped-98909-raw.json.gz")
    synthetic = {
        (c["id"], c["marker"]): c["synthetic_routing_flat"]
        for c in independent["cases"]
    }
    for r in calls:
        req = lower_fused(archive["contracts"][r["cid"]])
        # The permutation was saved in the independent replay. Its packer visits ascending experts
        # and writes ascending assignment ordinals within each expert.
        members = defaultdict(list)
        flat = synthetic[r["cid"], r["marker"]]
        for i, e in enumerate(flat):
            members[e].append(i)
        width = r["schedule"]["block_m"]
        slots, blocks = [], []
        for e, rows in sorted(members.items()):
            slots.extend(rows + [len(flat)] * (-len(rows) % width))
            blocks.extend([e] * ceil(len(rows) / width))
        padded = len(slots)
        cap = req["inputs"]["slots"]["shape"][0]
        slots.extend([len(flat)] * (cap - padded))
        blocks.extend([-1] * (req["inputs"]["blocks"]["shape"][0] - len(blocks)))
        for key, v in (("slots", slots), ("blocks", blocks), ("padded", [padded])):
            req["inputs"][key]["sample_indices"] = v
        prediction = dict(
            predicted_us=r["P_us"],
            policy=r["schedule"],
            events=[],
            scope="对 98909 已实作分块的当前回算",
        )
        trial = "98909_candidate_" + r["rerun_same_schedule"]
        summary = dict(
            r,
            **{
                "说明": "固定旧实作的事后回算，与新契约独立计数。MMA 未获零容差证明；单候选无法排策略。"
            },
        )
        cases.append(
            dict(
                case_id=r["marker"].replace("/", "-"),
                shapes=[r["T"], r["N"], r["K"]],
                dtype="bf16",
                op="98909 同分块、同路由的历史重放",
                contract=req,
                kernel_spec=evaluate_source(**req, include_kernel_spec=True)[
                    "kernel_spec"
                ],
                prediction=prediction,
                actual=dict(
                    events=r["candidate_events"],
                    samples_us=r["candidate_samples_us"],
                    details=summary,
                ),
                strategy_evaluation=dict(
                    selected=trial,
                    implemented_as_selected=True,
                    candidates=[
                        dict(
                            name=trial,
                            median_us=r["C_us"],
                            correct=r["checks"]["candidate"]["differing"] == 0,
                        )
                    ],
                    native_reference=dict(
                        name="98909 同输入 vLLM 注册算子",
                        median_us=r["N_us"],
                        correct=r["checks"]["native"]["differing"] == 0,
                    ),
                    ranking_comparable=False,
                    scope="单一实作的事后回算，无候选排序证据。FP64 转 BF16 逐值核对。",
                ),
            )
        )
    info = read_json(BINDINGS)
    doc = dict(
        round_id=ROUND,
        device="C550",
        created_at=original["created_at"],
        description="可证明输入域上的分组投影，附同路由的16条历史中心值核对",
        notes=[
            "前两例来自 98964 原始与重排行，其格点在本轮显式给出。其余16条各自对齐旧实作的输入分布、分块与独立实测。",
            info["conditioning"],
            "历史重放 P−C 的绝对值中位数 %.3f µs，对应绝对相对误差中位数 %.2f%%。"
            % (info["median_abs_pc_us"], info["median_abs_pc_pct"]),
        ],
        cases=cases,
        artifacts={
            "设备前预测": str(PRIOR.relative_to(ROOT)),
            "原始轨迹与 MCPTI": str(MEASURED.relative_to(ROOT)),
            "16 条逐项绝对与相对偏差": str(BINDINGS.relative_to(ROOT)),
            "编译 IR 与含设备机器码的可执行库": str(
                (EVIDENCE / f"{ROUND}-compiler.tgz").relative_to(ROOT)
            ),
        },
    )
    (ROOT / "build/operator_rounds" / f"{ROUND}.json").write_text(
        json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "historical", "publish"])
    {"prepare": prepare, "historical": historical, "publish": globals().get("publish")}[
        p.parse_args().action
    ]()
