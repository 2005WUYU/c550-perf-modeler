"""Compare two source-planned broadcast grids at contiguous and eager output strides."""
import argparse
from pathlib import Path
from statistics import median
import tarfile

from score_diverse_operator_round import measured
from score_operator_choices import timeline
from source_operator_round import fingerprint, read_json, write_json


def score(directory, round_id):
    prefix = directory / round_id
    raw_path = prefix.with_name(round_id + "-raw.json.gz")
    plans_path = prefix.with_name(round_id + "-plans.json")
    compiler = prefix.with_name(round_id + "-compiler.tgz")
    raw = read_json(raw_path)
    if raw["plans_sha256"] != fingerprint(plans_path.read_bytes()):
        raise ValueError("Profile and plan differ")
    with tarfile.open(compiler) as archive:
        if fingerprint(archive.extractfile("diverse-tiles.so").read()) != raw["compiler"]["other_tiles"]["binary_sha256"]:
            raise ValueError("Profile and native library differ")
    case, = raw["cases"]
    contract = case["contract"]
    cases, medians = [], {}
    for name, impl in case["implementations"].items():
        actual = measured(impl)
        counters = impl["pmu"]["sdk_counts"]
        actual["details"].update(output_stride=impl["output_stride"], counters=counters,
                                 vs_cpu=impl["vs_cpu"], vs_eager=impl.get("vs_eager"), vs_fp64=impl.get("vs_fp64"))
        if name.endswith("_contiguous"):
            prediction = timeline(impl["plan"])
        else:
            prediction = {"events": [], "policy": "此对照沿用同一输入与线程映射，原模型未对指定输出步幅单独报价。"}
        medians[name] = median(actual["samples_us"])
        cases.append({"case_id": name, "op": contract["op"] + " · " + name,
                      "dtype": contract["outputs"][0]["dtype"], "shapes": [s["shape"] for s in contract["inputs"].values()],
                      "contract": contract, "actual": actual, "prediction": prediction,
                      "analysis": f"返回步幅 {impl['output_stride']}，{len(actual['samples_us'])} 次设备活动累计时长中位数 "
                                  f"{medians[name]:.3f} µs，全局写请求 {counters['global_store_requests']} 次。"})
    note = (f"转置双广播，保持 eager 返回步幅。所选网格 {medians['selected_eager_stride']:.3f} µs，"
            f"备选网格 {medians['alternate_grid_eager_stride']:.3f} µs，同批 eager {medians['eager']:.3f} µs。")
    report = {"round_id": round_id, "description": note, "device": raw["device"], "uuid": raw["uuid"],
              "captured_at": raw["captured_at"], "planned_at": read_json(plans_path)["created_at"],
              "raw": str(raw_path), "compiler": str(compiler), "plans": str(plans_path),
              "timing": "复用同一输出存储，只改变地址步幅。全部实现使用同一批输入。", "cases": cases}
    write_json(directory.parent / "operator_rounds" / (round_id + ".json"), report)
    journal = directory / "iteration-journal.json"
    write_json(journal, {round_id: note, **{k: v for k, v in read_json(journal).items() if k != round_id}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round_id")
    parser.add_argument("--evidence", type=Path, default=Path("build/operator_evidence"))
    args = parser.parse_args()
    score(args.evidence, args.round_id)
