"""Compare captured device-copy service by rank without attributing graph gaps to SDMA."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perf_modeler.core.comm_overlap_model import estimate_comm_device_kernel_us, estimate_comm_stage_us
from perf_modeler.schemas.kernel_schema import StageNode
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import StageKind

DEFAULT_ARCHIVE = (Path.home() / "Documents/资料分类/01_工作与技术/沐曦C550测评/C550_probe/realistic_suite/kineto")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    p.add_argument("--step", type=int, default=25)
    p.add_argument("--profile", type=Path, default=Path("build/operator_evidence/c550-active-copy-profile.json"))
    p.add_argument("--output", type=Path, default=Path("build/operator_rounds/sdma-s1.json"))
    args = p.parse_args()
    model = HardwareProfile.load_json(str(args.profile))
    index = json.loads((args.archive / "index.json").read_text())
    first = next(row["start_step"] for row in index["cases"] if row["case_id"] == "S1_qps3p5")
    # The capture resets its worker call counter to zero at profile_start.
    marker = f"c550_worker_step/{args.step-first}/execute_model"
    result = {"round_id": "sdma-s1", "device": "MetaX C550",
              "description": f"S1 第 {args.step} 步的设备间拷贝。每组展示一条代表活动，总量在实测详情。", "cases": []}
    for path in sorted((args.archive / "results/traces/S1_qps3p5").glob("rank*.trace.json.gz")):
        events = json.load(gzip.open(path))["traceEvents"]
        step = next(e for e in events if e.get("cat") == "gpu_user_annotation" and e["name"] == marker)
        runtime = {e["args"]["correlation"]: e["name"] for e in events if e.get("cat") == "cuda_runtime"
                   and "correlation" in e["args"]}
        groups = defaultdict(list)
        for e in events:
            if (e.get("cat") == "gpu_memcpy" and "Device -> Device" in e["name"]
                    and step["ts"] <= e["ts"] and e["ts"] + e["dur"] <= step["ts"] + step["dur"]):
                groups[(e["args"]["bytes"], runtime.get(e["args"].get("correlation")))].append(e)
        for (size, api), group in sorted(groups.items()):
            times = [e["dur"] for e in group]
            mid = median(times)
            rep = min(group, key=lambda e: abs(e["dur"] - mid))
            stage = StageNode("copy", "d2d", StageKind.DMA_COPY, (), comm_primitive="d2d")
            old = estimate_comm_stage_us(stage, size, model, execution_scope="standalone_event")
            new = estimate_comm_device_kernel_us(stage, size, model)
            result["cases"].append({
                "case_id": f"{path.name.split('.')[0]}-{size}-{api}", "op": "D2D", "dtype": "bytes",
                "shapes": [size], "actual": {"samples_us": times, "details": {
                    "capture": str(path), "runtime": api, "count": len(times), "sum_copy_us": sum(times),
                    "step_annotation": marker, "step_origin_ts_us": step["ts"]},
                    "events": [{"name": rep["name"], "start_us": 0, "duration_us": rep["dur"],
                                "stream": rep["args"]["stream"], "details": dict(rep["args"], ts_us=rep["ts"])}]},
                "prediction": {"predicted_us": round(new, 3), "events": [
                    {"name": "SDMA", "start_us": 0, "duration_us": round(new, 3),
                     "details": {"bilateral_bytes": 2 * size}}],
                     "policy": "同一源、目标缓冲区间的连续直接拷贝假设。归档没有记录行跨度。",
                     "previous_prediction_us": round(old, 3)}})
    if not result["cases"]:
        raise ValueError(f"Missing device activity for {marker}")
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
