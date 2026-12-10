"""Compare a contiguous-copy prediction across independent direct and single-node graph replays."""
import argparse
import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perf_modeler.core.comm_overlap_model import estimate_comm_device_kernel_us
from perf_modeler.schemas.kernel_schema import StageNode
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import StageKind


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe", type=Path)
    p.add_argument("--profile", type=Path, default=Path("build/operator_evidence/c550-active-copy-profile.json"))
    p.add_argument("--output", type=Path, default=Path("build/operator_rounds/sdma-control.json"))
    args = p.parse_args()
    doc = json.loads(args.probe.read_text())
    profile = HardwareProfile.load_json(str(args.profile))
    stage = StageNode("copy", "D2D", StageKind.DMA_COPY, (), comm_primitive="d2d")
    out = {"round_id": args.output.stem, "device": "MetaX C550",
           "description": "相同连续缓冲区的一次 D2D。比较直接提交与单拷贝 Graph 重放。", "cases": []}
    for row in doc["samples"]:
        size = row["bytes"]
        predicted = round(estimate_comm_device_kernel_us(stage, size, profile), 3)
        for key, mode, api in [("activities", "direct", "mcMemcpyAsync"),
                               ("graph_activities", "graph", "mcGraphLaunch")]:
            events = row[key]
            times = [e["dur"] for e in events]
            rep = min(events, key=lambda e: abs(e["dur"] - median(times)))
            out["cases"].append({"case_id": f"{size}-{mode}", "op": "D2D", "shapes": [size],
                "dtype": "uint8", "actual": {"samples_us": times, "details": {
                    "source": str(args.probe), "payload_bytes": size, "submission": api,
                    "calibration": "原始 sdma.json 的 64 B 直接提交样本标定启动项，本文件来自单独重跑。"},
                    "events": [{"name": rep["name"], "start_us": 0, "duration_us": rep["dur"],
                                "stream": rep["args"]["stream"], "details": dict(rep["args"], ts_us=rep["ts"])}]},
                "prediction": {"predicted_us": predicted, "events": [
                    {"name": "contiguous SDMA", "start_us": 0, "duration_us": predicted}],
                     "policy": "只估计连续设备拷贝的执行时间。"}})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
