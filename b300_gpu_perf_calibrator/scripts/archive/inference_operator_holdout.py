"""Price and profile held-out PyTorch contracts for retrieval, audio and gated feature mixing."""
import argparse
import gzip
import json
from statistics import median

from source_operator_round import ROOT, evaluate_source, predictor_fingerprint, read_json, timestamp, write_json

ROUND = "inference-contracts-98925"
EVIDENCE = ROOT / "build/operator_evidence"
PROGRAMS = {
    "squared_distance": (
        "def squared_distance(a, b):\n    d = a - b\n    return (d * d).sum(dim=-1)",
        ("a", "b"), ((53, 312), (7, 1537))),
    "frame_peak": (
        "def frame_peak(x):\n    return torch.amax(torch.abs(x), dim=-1)",
        ("x",), ((91, 384), (11, 73))),
    "gated_mix": (
        "def gated_mix(a, b, g):\n    return b + torch.sigmoid(g) * (a - b)",
        ("a", "b", "g"), ((37, 280), (5, 1544))),
}


def predict():
    forecasts = {}
    started = timestamp()
    fingerprint = predictor_fingerprint()
    for name, (code, arguments, shapes) in PROGRAMS.items():
        for rows, width in shapes:
            tensor = {"shape": [rows, width], "dtype": "fp32"}
            output = tensor if name == "gated_mix" else {"shape": [rows], "dtype": "fp32"}
            contract = {"code": code, "inputs": {a: tensor for a in arguments}, "outputs": output,
                        "precision": {"rtol": 1e-5, "atol": 1e-6}}
            report = evaluate_source(**contract, include_kernel_spec=True)
            forecasts[f"{name}_{rows}_{width}"] = {"contract": contract, "name": name, "report": report}
    with gzip.open(EVIDENCE / (ROUND + "-plans.json.gz"), "wt") as out:
        json.dump({"started": started, "completed": timestamp(), "predictor_hash": fingerprint,
                   "forecasts": forecasts}, out, separators=(",", ":"))


def publish():
    from vllm_campaign_report import predicted_timeline

    plans = EVIDENCE / (ROUND + "-plans.json.gz")
    raw = EVIDENCE / (ROUND + "-physical.json.gz")
    counters_path = EVIDENCE / (ROUND + "-pmu.json.gz")
    observed = read_json(raw)
    counters = read_json(counters_path)
    cases, comparisons = [], []
    for key, item in read_json(plans)["forecasts"].items():
        report, contract = item["report"], item["contract"]
        trial = observed["cases"][key]
        details, lanes = {}, {}
        for method in ("eager", "candidate"):
            m = trial[method]
            details[method] = {k: v for k, v in m.items() if k not in ("invocations", "plan", "pmu")}
            pmu = counters["cases"][key][method]["pmu"]
            counts = pmu["sdk_counts"]
            details[method]["MCPTI 请求与事务"] = {name: value for name, value in counts.items()
                                                 if name != "inst_executed"}
            details[method]["MCPTI 缺项"] = pmu["issues"]

            times = [sum(e["duration_us"] for e in call) for call in m["invocations"]]
            duration = median(times)
            nearest = min(range(len(times)), key=lambda i: abs(times[i] - duration))
            label = "PyTorch 原生设备活动" if method == "eager" else "所选分块的实作"
            lanes[method] = [{**e, "lane_name": label} for e in m["invocations"][nearest]]
            details[method]["device_median_us"] = duration
        p = report["device_body_us"]
        details["实作范围"] = trial["lowering"]
        details["实作减预测 (µs)"] = details["candidate"]["device_median_us"] - p
        details["预测减原生 (µs)"] = p - details["eager"]["device_median_us"]
        native = details["eager"]["device_median_us"]
        candidate = details["candidate"]["device_median_us"]
        numerics = trial["candidate"]
        correct = all(numerics[comparison]["allclose"] and numerics[comparison]["matches_contract"]
                      for comparison in ("vs_eager", "vs_cpu", "vs_fp64"))
        comparisons.append({"case_id": key, "P_us": p, "N_us": native, "C_us": candidate,
                            "within_tolerance": correct})
        selected = report["selected"]
        review = {"PyTorch 源码": contract["code"], "输入": contract["inputs"], "输出": contract["outputs"],
                  "精度要求": contract["precision"], "计算图": report["primitive_contracts"],
                  "依赖": selected["input_dependencies"], "执行策略": selected["strategy"],
                  "逐阶段定价": selected["stages"], "搜索": report["search"], "核体口径": report["body_scope"],
                  "预测核体 (µs)": p, "实作核体中位 (µs)": candidate, "原生设备活动中位 (µs)": native,
                  "实作减预测 (µs)": candidate - p, "原生减实作 (µs)": native - candidate,
                  "精度": "与设备 eager、CPU 和 FP64 参考在声明容差内一致" if correct else "有参考对照超差",
                  "实作范围": trial["lowering"]["scope"],
                  "判定": "本次实作在数值容差内且快于所给 eager 基线" if correct and candidate < native
                         else "本次实作未证实可更快",
                  "绝对耗时": f"按所选分块实作与预测相差 {abs(candidate-p):.3f} µs",
                  "计数器口径": "MCPTI 单独清 L2 重放。inst_executed 全零，无法作为动态指令数。"}
        cases.append({"case_id": key, "source_review": review, "op": item["name"], "dtype": "fp32", "contract": contract,
                      "shapes": {a: v["shape"] for a, v in contract["inputs"].items()},
                      "prediction": {"predicted_us": p, "policy": report["selected"]["strategy"],
                                     "events": predicted_timeline(report, p, item["name"])},
                      "actual": {"events": lanes["eager"], "comparison_events": lanes["candidate"],
                                 "samples_us": [sum(e["duration_us"] for e in c) for c in trial["eager"]["invocations"]],
                                 "details": details},
                      "analysis": trial["lowering"]["scope"]})
    write_json(ROOT / "build/operator_rounds" / (ROUND + ".json"),
               {"round_id": ROUND, "device": "MetaX C550", "cases": cases,
                "contract_comparison": comparisons,
                "description": "检索平方距离、语音帧幅度峰和门控特征混合。先独立定价，再测同输入的原生路径和所选分块实作。",
                "operator_evidence": {"源码、输入输出、精度、完整计算图与定价": str(plans.relative_to(ROOT)),
                                     "首轮逐次设备事件与精度": str(raw.relative_to(ROOT)),
                                     "同契约 MCPTI 独立重放": str(counters_path.relative_to(ROOT))}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    if parser.parse_args().publish:
        publish()
    else:
        predict()
