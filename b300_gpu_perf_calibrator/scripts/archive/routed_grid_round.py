"""Price fresh exact-lattice routed projections before and after independent empty-grid microprobes."""

import argparse
import gzip
import json
from math import ceil, prod
from random import Random

from source_operator_round import ROOT, DEFAULT_PROFILE, read_json, timestamp
from routed_expert_round import descriptor
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile
from vllm_fused_contracts import routed_request

ROUND = "routed-grid-98969"
EV = ROOT / "build/operator_evidence"


def plan(name):
    hw = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    cases = []
    for t, e, r, k, n, b, weighted in [
        (49, 16, 2, 192, 384, 16, False),
        (93, 20, 4, 256, 512, 32, True),
    ]:
        gen = Random(98969 + t)
        owners = [v for i in range(t) for v in gen.sample(range(e), r)]
        a = t * r
        m, topk = (a, 1) if weighted else (t, r)
        cap = a + e * (b - 1)
        slots, blocks = [], []
        for expert in range(e):
            members = [i for i, v in enumerate(owners) if v == expert]
            slots.extend(members + [a] * (-len(members) % b))
            blocks.extend([expert] * ceil(len(members) / b))
        padded = len(slots)
        slots.extend([a] * (cap - padded))
        blocks.extend([-1] * (ceil(cap / b) - len(blocks)))
        meta = dict(
            schema="vllm::mctlassEx_fused_moe_bf16_gemm(",
            args=[
                m,
                n,
                k,
                e,
                cap,
                topk,
                descriptor([m, k], "bf16", 0),
                descriptor([e, n, k], "bf16", 1),
                descriptor([t, r, n], "bf16", 2),
                None,
                None,
                None,
                descriptor([t, r], "fp32", 3),
                descriptor([cap], "int32", 4),
                descriptor([ceil(cap / b)], "int32", 5),
                descriptor([1], "int32", 6),
                weighted,
                False,
            ],
        )
        req = routed_request(meta)
        for key, v in (("slots", slots), ("blocks", blocks), ("padded", [padded])):
            req["inputs"][key]["sample_indices"] = v
        cert = dict(
            reference="fp64_dot_to_bf16",
            operand_abs_max=[3, 3],
            operand_quantum_log2=[0, 0],
            mode="guaranteed",
        )
        if weighted:
            cert.update(route_weight_abs_max=0.5, route_weight_quantum_log2=-4)
        req["precision"] = dict(atol=0, rtol=0, dot_roundoff=cert)
        result = evaluate_source(**req, profile=hw, include_kernel_spec=True)
        cases.append(
            dict(
                case_id=f"exact-{t}-{e}-{r}-{n}-{k}",
                op="projection",
                owners=owners,
                row_block=b,
                shapes=[t, e, r, k, n],
                weighted=weighted,
                seed=98969 + t,
                exact_lattice=True,
                contract=req,
                kernel_spec=result.pop("kernel_spec"),
                prediction=result,
            )
        )
    path = EV / f"{ROUND}-{name}.json.gz"
    table = hw.supplement["empty_grid_service"]["by_block_threads"]
    with gzip.open(path, "wt") as out:
        json.dump(
            dict(created_at=timestamp(), cases=cases, calibration=table),
            out,
            separators=(",", ":"),
        )
    for c in cases:
        p = c["prediction"]
        print(
            c["case_id"],
            p["selected"]["strategy"]["name"],
            [round(v["predicted_us"], 2) for v in p["routed_experts"]["candidates"]],
        )


def publish():
    before = read_json(EV / f"{ROUND}-before.json.gz")
    after = read_json(EV / f"{ROUND}-plan.json.gz")
    profiles = read_json(EV / f"{ROUND}-raw.json.gz")
    physical = {r["case_id"]: r["paths"] for r in profiles["cases"]}
    previous = {r["case_id"]: r["prediction"] for r in before["cases"]}
    cases = []
    for c in after["cases"]:
        pred = c["prediction"]
        prior = previous[c["case_id"]]
        p = pred["selected"]["strategy"]
        name = p["name"]
        path = physical[c["case_id"]]
        actual = path[name]
        native = path["native"]
        options = []
        for q in pred["routed_experts"]["candidates"]:
            obs = path[q["name"]]
            (event,) = obs["events"]
            options.append(
                dict(
                    name=q["name"],
                    correct=obs["correct"],
                    median_us=obs["median_us"],
                    predicted_us=q["predicted_us"],
                    ctas=q["launch_grid_ctas"],
                    block_threads=q["block_threads"],
                    max_abs=obs["max_abs"],
                    grid_matches=prod(event["details"]["grid"]) == q["launch_grid_ctas"]
                    and prod(event["details"]["block"]) == q["block_threads"],
                )
            )
        a, n, k = (
            pred["routed_experts"]["assignments"],
            pred["routed_experts"]["n"],
            pred["routed_experts"]["k"],
        )
        vector_loads = 2 * ceil(k / p["block_k"]) * a * n
        measured = actual["pmu"]["sdk_counts"].get("global_load_requests")
        cases.append(
            dict(
                case_id=c["case_id"],
                op="严格精度分组投影",
                dtype="bf16",
                shapes=c["shapes"],
                contract=c["contract"],
                kernel_spec=c["kernel_spec"],
                prediction=dict(predicted_us=p["predicted_us"], policy=p, events=[]),
                actual=dict(
                    events=actual["events"],
                    samples_us=actual["samples_us"],
                    details=dict(
                        old_model_selected=prior["selected"]["strategy"]["name"],
                        old_model_P=prior["predicted_us"],
                        old_model_candidate_medians={
                            row["name"]: row["predicted_us"]
                            for row in prior["routed_experts"]["candidates"]
                        },
                        candidates=options,
                        paths=path,
                        cache_state="64 MiB 独立缓冲写入、同步后开始每次测量",
                        cold_weight_bytes=pred["routed_experts"]["resource_ledger"][
                            "cold_weight_bytes"
                        ],
                        input_domain=p["proof"],
                        vector_A_W_requests=vector_loads,
                        source_all_loads=p["wave_load_requests"],
                    ),
                ),
                strategy_evaluation=dict(
                    selected=name,
                    implemented_as_selected=next(
                        q["grid_matches"] for q in options if q["name"] == name
                    ),
                    candidates=options,
                    ranking_comparable=all(
                        q["correct"] and q["grid_matches"] for q in options
                    ),
                    native_reference=dict(
                        name="vLLM 0.29 注册分组投影",
                        median_us=native["median_us"],
                        correct=native["correct"],
                    ),
                    scope="每次先写 64MiB 缓冲。三种 CTA wave 数，同路由、同样本、FP64 转 BF16 零容差验证。",
                ),
                stage_model_comparison=[
                    dict(
                        metric="A/W 连续向量读",
                        model=vector_loads,
                        measured=measured,
                        unit="wave 请求",
                        scope="每个输出为 A 与 W 各读 ceil(K/64) 次；另有 uniform 元数据读取。",
                    ),
                    dict(
                        metric="模型中计入的全部加载",
                        model=p["wave_load_requests"],
                        measured=measured,
                        unit="wave 请求",
                        scope="模型另计元数据和路由权重；该 MCPTI 指标对向量加载计数。",
                    ),
                ],
            )
        )
    probe = read_json(EV / f"{ROUND}-empty.json.gz")
    probe_rows = []
    for r in probe["rows"]:
        probe_rows.append(
            dict(
                threads=r["block_threads"],
                ctas=r["grid_ctas"],
                empty_min=min(r["samples_us"]["empty"]),
                store_min=min(r["samples_us"]["store"]),
                empty_median=r["empty_median_us"],
                store_median=r["store_median_us"],
            )
        )
    report = dict(
        round_id=ROUND,
        device="C550",
        description="扩大原生空网格微探针覆盖后，两组新分组投影盲验",
        created_at=after["created_at"],
        cases=cases,
        notes=[
            "采样点用 104 个 CU 的二次幂倍数生成。每个 block 大小下使用空核和单写核的最快观测；保留原档案已有支点。探针范围外，只沿用实测端点的下包络。",
            "98967 排序失败及历史预测保留。此次更改只使用独立网格探针，没有按两组分组投影耗时调参。",
        ],
        empty_grid_calibration=probe_rows,
        artifacts={
            label: str((EV / f"{ROUND}-{file}").relative_to(ROOT))
            for label, file in [
                ("原 20 组物理探针", "empty.json.gz"),
                ("旧模型事前预测", "before.json.gz"),
                ("补采后事前预测", "plan.json.gz"),
                ("MCPTI 与逐次 Kineto", "raw.json.gz"),
                ("可复现源码、设备机器码与 LLVM IR", "compiler.tgz"),
            ]
        },
    )
    (ROOT / "build/operator_rounds" / f"{ROUND}.json").write_text(
        json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("before", "plan", "publish"))
    args = parser.parse_args()
    if args.action == "publish":
        publish()
    else:
        plan(args.action)
