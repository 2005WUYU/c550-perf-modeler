"""Predict routed expert packing and projection on unseen assignments before running either kernel."""

import argparse
import gzip
import json
from math import ceil, prod
from random import Random

from source_operator_round import DEFAULT_PROFILE, ROOT, timestamp
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile
from vllm_fused_contracts import routed_request

ROUND = "routed-experts-98964"
EVIDENCE = ROOT / "build/operator_evidence"
PLAN = EVIDENCE / f"{ROUND}-plan.json.gz"
RAW = EVIDENCE / f"{ROUND}-raw.json.gz"


def descriptor(shape, dtype, alias):
    strides = [prod(shape[i + 1 :]) for i in range(len(shape))]
    return dict(shape=shape, stride=strides, dtype=dtype, offset=0, alias=alias)


def prepare(repack=False):
    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    cases = []
    for t, e, r, k, n, weighted in [
        (37, 12, 2, 256, 384, False),
        (83, 16, 4, 384, 256, True),
    ]:
        random = Random(98964 + t)
        owners = [expert for _ in range(t) for expert in random.sample(range(e), r)]
        a = t * r
        if repack and not weighted:
            continue
        # The second artifact repairs the explicit input buffer layout after the original
        # native trace identified its 32-row ABI. It is a controlled repair, not a holdout.
        b = 32 if repack else 16
        cap = a + e * (b - 1)
        slots, blocks = [], []
        for expert in range(e):
            rows = [idx for idx, v in enumerate(owners) if v == expert]
            slots.extend(rows + [a] * (-len(rows) % b))
            blocks.extend([expert] * ceil(len(rows) / b))
        padded = len(slots)
        slots.extend([a] * (cap - padded))
        blocks.extend([-1] * (ceil(cap / b) - len(blocks)))
        dests = [
            descriptor([cap], "int32", 1),
            descriptor([ceil(cap / b)], "int32", 2),
            descriptor([1], "int32", 3),
        ]
        align = dict(
            schema="_moe_C::moe_align_block_size(",
            args=[descriptor([t, r], "int32", 0), e, b, *dests, None],
        )
        m = a if weighted else t
        topk = 1 if weighted else r
        grouped = dict(
            schema="vllm::mctlassEx_fused_moe_bf16_gemm(",
            args=[
                m,
                n,
                k,
                e,
                cap,
                topk,
                descriptor([m, k], "bf16", 4),
                descriptor([e, n, k], "bf16", 5),
                descriptor([t, r, n], "bf16", 6),
                None,
                None,
                None,
                descriptor([t, r], "fp32", 7),
                *dests,
                weighted,
                False,
            ],
        )
        for kind, raw, samples in (
            ("align", align, {"ids": owners}),
            (
                "projection",
                grouped,
                {"slots": slots, "blocks": blocks, "padded": [padded]},
            ),
        ):
            request = routed_request(raw)
            for key, values in samples.items():
                request["inputs"][key]["sample_indices"] = values
            request["precision"] = {"atol": 0.0, "rtol": 0.0}
            result = evaluate_source(
                **request, profile=profile, include_kernel_spec=True
            )
            if not result["selected"]:
                raise ValueError(
                    "New evidence needs uniquely decoded packed tensors and a supported row-block candidate"
                )
            case_id = f"{kind}-t{t}-e{e}-r{r}" + (f"-repack{b}" if repack else "")
            cases.append(
                dict(
                    case_id=case_id,
                    op=kind,
                    contract=request,
                    kernel_spec=result.pop("kernel_spec"),
                    prediction=result,
                    owners=owners,
                    row_block=b,
                    shapes=[t, e, r, k, n],
                    seed=98964 + t,
                    weighted=weighted,
                )
            )
    target = EVIDENCE / f"{ROUND}-repack-plan.json.gz" if repack else PLAN
    with gzip.open(target, "wt") as f:
        json.dump(
            dict(round_id=ROUND, created_at=timestamp(), cases=cases),
            f,
            separators=(",", ":"),
        )
    for c in cases:
        print(
            c["case_id"],
            c["prediction"]["selected"]["strategy"]["name"],
            c["prediction"]["predicted_us"],
        )


def publish():
    plan = json.load(gzip.open(PLAN))
    raw = json.load(gzip.open(RAW))
    correction_plan = EVIDENCE / f"{ROUND}-repack-plan.json.gz"
    correction_raw = EVIDENCE / f"{ROUND}-repack.json.gz"
    plan["cases"].extend(json.load(gzip.open(correction_plan))["cases"])
    raw["cases"].extend(json.load(gzip.open(correction_raw))["cases"])
    physical = {row["case_id"]: row["paths"] for row in raw["cases"]}

    def geometry(events):
        return [
            (prod(e["details"]["grid"]), prod(e["details"]["block"])) for e in events
        ]

    cases = []
    for case in plan["cases"]:
        paths = physical[case["case_id"]]
        pred = case["prediction"]
        selected = pred["selected"]["strategy"]
        chosen = paths[selected["name"]]
        config = pred["routed_experts"]
        alignment = case["op"] == "align"
        candidates = []
        model_stages = []
        for candidate in config["candidates"]:
            name = candidate["name"]
            actual = paths[name]
            expected = (
                [(config["experts"], 64)] * 2
                if alignment
                else [(candidate["launch_grid_ctas"], 256)]
            )
            matches = geometry(actual["events"]) == expected
            candidates.append(
                dict(
                    name=name,
                    median_us=actual["median_us"],
                    predicted_us=candidate["predicted_us"],
                    correct=actual["correct"],
                    geometry_matches=matches,
                    expected_geometry=expected,
                    observed_geometry=geometry(actual["events"]),
                    correctness={
                        k: v
                        for k, v in actual.items()
                        if k not in {"median_us", "events", "samples_us", "pmu"}
                    },
                )
            )
        if alignment and len(chosen["events"]) == 2:
            model_stages = [
                dict(
                    metric=stage,
                    model=selected[key],
                    measured=event["duration_us"],
                    unit="µs",
                    scope="同一中位数代表调用的单核；两个核合计才是所选策略的耗时。",
                )
                for stage, key, event in zip(
                    ("每专家计数", "读填充前缀并放置路由"),
                    ("count_body_us", "scatter_body_us"),
                    chosen["events"],
                )
            ]
        native = paths["native"]
        import re

        tile = re.search(r"GemmShape<(\d+), (\d+), (\d+)>", native["events"][0]["name"])
        native_tile = [int(v) for v in tile.groups()] if tile else None
        pack_matches = native_tile[0] == case["row_block"] if native_tile else None
        se = dict(
            selected=selected["name"],
            implemented_as_selected=next(
                r["geometry_matches"]
                for r in candidates
                if r["name"] == selected["name"]
            ),
            candidates=candidates,
            ranking_comparable=all(
                r["correct"] and r["geometry_matches"] for r in candidates
            ),
            native_reference=dict(
                name="vLLM MetaX 0.29 注册算子",
                median_us=native["median_us"],
                correct=native["correct"],
                native_tile_mnk=native_tile,
                packed_input_matches_tile=pack_matches,
            ),
            scope="固定输入、输出缓冲、路由、数值精度。相同算法的三个分块同场轮换；原生为外部基线。",
        )
        cases.append(
            dict(
                case_id=case["case_id"],
                op=case["op"],
                shapes=case["shapes"],
                dtype="int32" if alignment else "bf16",
                contract=case["contract"],
                kernel_spec=case["kernel_spec"],
                search_settings=dict(
                    profile="c550_operator_profile.json",
                    solver="routed_report",
                    candidates=[c["name"] for c in candidates],
                ),
                prediction=dict(
                    predicted_us=pred["predicted_us"],
                    policy=selected,
                    routed_experts=config,
                    events=[],
                ),
                actual=dict(
                    events=chosen["events"],
                    samples_us=chosen["samples_us"],
                    details=dict(
                        selected_median_us=chosen["median_us"],
                        native_median_us=native["median_us"],
                        selected_correct=chosen["correct"],
                        native_correct=native["correct"],
                        native_tile_mnk=native_tile,
                        packed_row_block=case["row_block"],
                        native_packing_matches=pack_matches,
                        sampling="同一输入的布局受控复测"
                        if "-repack" in case["case_id"]
                        else "新输入事前预测",
                        paths=paths,
                    ),
                ),
                strategy_evaluation=se,
                stage_model_comparison=model_stages,
            )
        )
    doc = dict(
        round_id=ROUND,
        device="C550",
        description="按专家整理路由和 BF16 分组投影的事前分块预测与真机验证",
        created_at=plan["created_at"],
        notes=[
            "四个事前留出，另两例在同一输入上修正 pack 布局。原生第二个 GEMM 使用 M32，初次给它的 M16 packed indices 不满足该实现。",
            "BF16 投影设定 atol=rtol=0，对比 CPU FP64 点积、按契约乘路由权重再转 BF16；不符合此契约的路径不计策略命中。",
        ],
        cases=cases,
        artifacts={
            "事前预测": str(PLAN.relative_to(ROOT)),
            "重排布局的事前预测": str(correction_plan.relative_to(ROOT)),
            "重排布局实测": str(correction_raw.relative_to(ROOT)),
            "编译和启动档案": str(
                (EVIDENCE / f"{ROUND}-compiler.tgz").relative_to(ROOT)
            ),
            "60 个历史 ABI 与同次路由工作量": str(
                (EVIDENCE / f"{ROUND}-service.json.gz").relative_to(ROOT)
            ),
            "C550 真机逐次 Kineto 与 MCPTI": str(RAW.relative_to(ROOT)),
        },
    )
    (ROOT / "build/operator_rounds" / f"{ROUND}.json").write_text(
        json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "repack", "publish"))
    args = parser.parse_args()
    if args.action in ("predict", "repack"):
        prepare(repack=args.action == "repack")
    else:
        publish()
