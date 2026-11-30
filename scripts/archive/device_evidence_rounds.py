"""Publish the 98965 DMA and 98966 dot holdouts from their pre-device plans and device traces."""

import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "build/operator_evidence"
ROUNDS = ROOT / "build/operator_rounds"


def data(name):
    path = EVIDENCE / name
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def device_event(measured):
    rep = min(measured["events"], key=lambda e: abs(e["dur"] - measured["median_us"]))
    return dict(
        name=rep["name"],
        start_us=0,
        duration_us=rep["dur"],
        stream=rep["args"].get("stream"),
        details=rep["args"],
    )


def publish(name, description, cases, notes=()):
    record = dict(
        round_id=name,
        device="C550 .112 GPU4",
        description=description,
        notes=list(notes),
        cases=cases,
        evidence=[str(p.relative_to(ROOT)) for p in sorted(EVIDENCE.glob(name + "-*"))],
    )
    (ROUNDS / (name + ".json")).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


def dma():
    name = "host-dma-98965"
    p = data(name + "-predictions.json")
    raw = data(name + "-holdout.json.gz")
    index = {(r["direction"], r["route"], r["payload_bytes"]): r for r in raw["cases"]}
    cases = []
    for f in p["cases"]:
        d, route, size = [f[x] for x in ("direction", "route", "payload_bytes")]
        observed = index[(d, route, size)]
        predicted = f["predicted_us"]
        candidate = dict(name=route, median_us=observed["median_us"], correct=observed["bitwise_equal"])
        cases.append(
            dict(
                case_id=f"{d}-{route}-{size}",
                op=f"{d.upper()} · {route}",
                shapes=[size],
                dtype="uint8",
                kernel_spec=f["kernel_spec"],
                prediction=dict(
                    predicted_us=predicted,
                    policy=f["submission"],
                    events=[dict(name=f["submission"], start_us=0, duration_us=predicted)],
                ),
                actual=dict(
                    events=[device_event(observed)],
                    samples_us=[e["dur"] for e in observed["events"]],
                    details=dict(
                        predicted_at=p["predicted_at"],
                        absolute_error_us=abs(predicted - observed["median_us"]),
                        bytewise_equal=candidate["correct"],
                        route=route,
                    ),
                ),
                strategy_evaluation=dict(
                    selected=route,
                    implemented_as_selected=True,
                    candidates=[candidate],
                    ranking_comparable=False,
                ),
                analysis="每行固定内存域和提交方式，逐字节校验。此处仅测这条路径，策略排名无独立对手。",
            )
        )
    within = sum(
        abs(f["predicted_us"] / index[(f["direction"], f["route"], f["payload_bytes"])]["median_us"] - 1)
        <= 0.15
        for f in p["cases"]
    )
    publish(
        name,
        "同流 H2D/D2H。7 个校准载荷来自独立微探针，4 个新载荷按路径在上卡前预测。",
        cases,
        [f"设备活动预测有 {within}/{len(cases)} 个在 ±15% 内。每种通路仅有一项实作，不统计选优命中。"],
    )


def dot():
    name = "dot-proof-98966"
    p = data(name + "-plans.json")
    raw = data(name + "-physical.json.gz")
    cases = []
    for f, r in zip(p["cases"], raw["cases"], strict=True):
        rep = f["report"]
        predicted = rep["device_body_us"]
        candidates = [
            dict(
                name=k,
                median_us=r[k]["median_us"],
                correct=r[k]["outside"] == 0,
                violations=[r[k]["outside"]],
            )
            for k in ("selected", "native")
        ]
        measured = r["selected"]["median_us"]
        cases.append(
            dict(
                case_id="x".join(map(str, f["dims"])),
                op="有界 BF16 线性投影",
                shapes=f["dims"],
                dtype="bf16",
                kernel_spec=rep["kernel_spec"],
                contract=f["contract"],
                new_shape=True,
                prediction=dict(
                    predicted_us=predicted,
                    policy=rep["selected"]["strategy"],
                    events=[dict(name="逐项 FP32 FMA", start_us=0, duration_us=predicted)],
                ),
                actual=dict(
                    events=[device_event(r["native"])],
                    comparison_events=[dict(device_event(r["selected"]), lane_name="selected")],
                    details=dict(
                        numerical_admission=rep["numerical_admission"],
                        P_us=predicted,
                        C_us=measured,
                        N_us=r["native"]["median_us"],
                        predicted_at=p["predicted_at"],
                        elements=r["elements"],
                        absolute_error_us=abs(predicted - measured),
                    ),
                ),
                strategy_evaluation=dict(
                    selected="selected",
                    implemented_as_selected=True,
                    candidates=candidates,
                    ranking_comparable=False,
                ),
                analysis="本轮参考为 FP64 点积转 BF16，容差为零。逐项 FMA 在声明格点域内可证明精确。原生实作存在超差元素，仅一个已测候选满足契约。",
            )
        )
    publish(
        name,
        "两个新 BF16 投影，先按输入格点证明逐项 FP32 FMA 的舍入误差，再用原生与自写核逐元素核验。",
        cases,
        [
            "两份新投影只有逐项 FMA 达到零容差。原生分别有 26、20 个元素超差。",
            "旧 M93 投影保留原来的 atol=1e-5 和 rtol=0.016。普通入口在未声明输入值域时返回 no_certified_strategy。各候选的反例和未证原因见 unrestricted 归档。",
        ],
    )


if __name__ == "__main__":
    dma()
    dot()
