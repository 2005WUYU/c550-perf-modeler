"""Score the stored Kineto events of a seeded round with the current operator models."""
import argparse
import gzip
import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perf_modeler.c550_harness.operator_trace import extract_invocations
from perf_modeler.core.comm_overlap_model import estimate_comm_device_kernel_us
from perf_modeler.schemas.kernel_schema import StageNode
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import StageKind
from perf_modeler.validation.operator_prediction import predict_operator
from perf_modeler.validation.qwen_inference_model import QwenInferenceModel


def score_capture(raw, profile_path):
    profile = HardwareProfile.load_json(str(profile_path))
    model = QwenInferenceModel(str(profile_path))
    cases = []
    for i, case in enumerate(raw["cases"]):
        op, shapes = case["op"], case["shapes"]
        if op == "linear":
            continue  # Vendor GEMM geometry is rescored by rescore_c550_gemm_round.py.
        calls = extract_invocations(case["trace_events"], case["markers"])
        # Device service time excludes host/queue gaps between the kernels.
        sums = [sum(e["duration_us"] for e in calls[m]) for m in case["markers"]]
        middle = median(sums)
        idx = min(range(len(sums)), key=lambda j: abs(sums[j] - middle))
        actual_events = calls[case["markers"][idx]]
        details = dict(case["details"], representative=case["markers"][idx],
                       metric="device kernel/copy time sum; kernel intervals retain queue gaps",
                       source=str(raw["host"]), device_uuid=raw["device_uuid"], torch=raw["torch"])
        if op == "d2d":
            n = shapes[0][0]
            stage = StageNode("copy", "copy", StageKind.DMA_COPY, (), comm_primitive="d2d")
            estimate = estimate_comm_device_kernel_us(stage, n, profile)
            before = model.predict({"op": "[device memcpy]"},
                                   activities=[{"kind": "gpu_memcpy", "name": "Memcpy DtoD", "bytes": n}])
            pred = {"predicted_us": round(estimate, 3), "previous_event_us": before["predicted_us"],
                    "policy": "active-stream contiguous D2D; independent startup and bilateral transfer cost",
                    "events": [{"name": "SDMA", "duration_us": round(estimate, 3), "start_us": 0,
                                "details": {"payload_bytes": n, "HBM_read_plus_write_bytes": 2*n}}]}
        else:
            pred = predict_operator(op, shapes, case["dtype"], profile)
        actual = {"samples_us": sums, "events": actual_events, "details": details}
        cases.append({"case_id": f"{i+1:02d}-{op}", "op": op, "shapes": shapes,
                      "dtype": case["dtype"], "prediction": pred, "actual": actual})
    return {"round_id": f"random-{raw['seed']}", "seed": raw["seed"], "device": raw["device"],
            "description": "随机推理算子与融合实现。GEMM 派发对照见同种子的 gemm 轮次。",
            "raw_capture": raw["captured_at"], "profile": str(profile_path), "cases": cases}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--profile", type=Path, default=Path("profiles/c550_measured_profile.json"))
    p.add_argument("--out-dir", type=Path, default=Path("build/operator_rounds"))
    args = p.parse_args()
    with gzip.open(args.capture, "rt") as f:
        report = score_capture(json.load(f), args.profile)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / (report["round_id"] + ".json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for c in report["cases"]:
        p50 = median(c["actual"]["samples_us"])
        print(c["op"], c["shapes"][0], f'{p50:.3f}', c["prediction"]["predicted_us"])


if __name__ == "__main__":
    main()
