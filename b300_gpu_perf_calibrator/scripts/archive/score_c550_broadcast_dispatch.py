"""Score dispatch switching on shared storage and source-level vendor kernel ablations."""
import argparse
import gzip
import json
from pathlib import Path
import re
import sys
from statistics import median
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perf_modeler.operator_entry import evaluate_source


def representative(events, group, label, op, shape, counters, metadata, before=None, revised=None):
    durations = [e["duration_us"] for e in events]
    body = median(durations)
    closest = min(events, key=lambda e: abs(e["duration_us"] - body))
    details = {"median_us":body, "sdk_counts":counters.get("sdk_counts",{}), **metadata}
    return {"case_id":f"{group}-{op}-{label}", "op":f"{op} / {label}", "shapes":[shape], "dtype":"fp32",
            "actual":{"events":[closest],"samples_us":durations,"details":details},
            "prediction":{"predicted_us":before,"events":[{"name":op,"start_us":0,"duration_us":before}]
                          if before is not None else [], "policy":revised}}


def updated_reference(op, shape):
    rows, cols = shape
    symbol, rhs = ("+", [rows,1]) if op=="row_add" else ("*", [cols])
    types = {"x":{"shape":shape,"dtype":"fp32"}, "r":{"shape":rhs,"dtype":"fp32"}}
    return evaluate_source(f"def op(x,r): return x {symbol} r", types)["eager_reference"]


def summarize(raw_file, before_file, compiler):
    with gzip.open(raw_file,"rt") as f:
        raw=json.load(f)
    before=json.loads(before_file.read_text())["cases"]
    rows=[]
    if "runs" in raw:
        for i,run in enumerate(raw["runs"]):
            for op in ("row_add","channel_mul"):
                events=[es[0] for marker,es in run["spans"].items() if marker.split("/")[0]==op]
                details={"order":i+1,"mode":run["mode"],"storage":raw["storage"]}
                predicted=None
                revision=None
                if run["mode"] == "default":
                    predicted=before[f"{op}/aten_bcast"]["eager_reference"]["device_body_us"]
                    revision=updated_reference(op,[79,1153])
                    details["事后按供应商派发源码重算 (µs)"]=revision["device_body_us"]
                rows.append(representative(events,str(i+1),run["mode"],op,[79,1153],run["counters"][op],
                                           details,predicted,revision))
        return {"round_id":"broadcast-dispatch-switch","device":raw["runs"][0]["uuid"],"source":str(raw_file),
                "description":"相同物理输入与输出，四个新进程按开启、关闭、关闭、开启的顺序运行供应商二维广播分支。各实现每个进程测 12 次。",
                "notes":["驻留 GPU 输入和输出通过 CUDA IPC 传给四个进程，关闭开关只在对应子进程生效。",
                         "时间栏引用最初的 eager 预测。事后重算另随每行记录，保留了更新前的偏差。"],
                "cases":rows}
    with tarfile.open(compiler) as archive:
        ir=archive.extractfile("broadcast_vendor.ll").read().decode()
    instructions={}
    for symbol, body in re.findall(r"^define [^\n]*metaxgpu_kernel void @([^ (]+)[^\n]*\{\n(.*?)^\}",
                                   ir,re.MULTILINE|re.DOTALL):
        instructions[symbol]={"variable_remainders":len(re.findall(r"\b[su]rem i\d+ [^,\n]+, %",body)),
                              "loop_metadata_backedges":body.count("!llvm.loop "),
                              "dispatch_descriptor":"@llvm.mxc.dispatch.ptr(" in body}
    for g in raw["cases"]:
        for key in ("eager", *raw.get("variants", ("original","constant_mod","single_row","both"))):
            matches=[es[0] for n,es in g["invocations"].items() if n.split("/")[0]==key]
            revision=updated_reference(g["op"],g["shape"]) if key=="eager" else None
            expected=before[f"{g['op']}/aten_bcast"]["eager_reference"]["device_body_us"] if (
                key=="eager" and g["shape"]==[79,1153]) else None
            rows.append(representative(matches,"x".join(map(str,g["shape"])),key,g["op"],g["shape"],
                                       g["counters"].get(key,{}),{"vector_elements":g["width"],
                                       "max_abs_error":g["max_abs_error"]},expected,revision))
    explicit = "explicit_dimensions" in raw.get("variants", [])
    if explicit:
        for row in rows:
            prefix = row["case_id"].rsplit("-", 1)[0]
            group = [r for r in rows if r["case_id"].rsplit("-", 1)[0] == prefix]
            times = {r["op"].split(" / ")[-1]: r["actual"]["details"]["median_us"] for r in group}
            row["analysis"] = (f"使用相同供应商设备函数和发射几何，原函数体 {times['original']:.3f} µs，"
                               f"通过普通参数传入发射维度后 {times['explicit_dimensions']:.3f} µs。"
                               f"仅绑定余数的除数与行循环次数后 {times['both']:.3f} µs。"
                               f"换维度来源并同时绑定两处后 {times['explicit_dimensions_both']:.3f} µs。")
    return {"round_id":"broadcast-descriptor" if explicit else "broadcast-vendor-kernel","device":raw["device"],"uuid":raw["uuid"],"source":str(raw_file),
            "description":"从已安装的 ATen 设备函数中独立特化余数的除数、单 CTA 行循环次数，同时保留原函数体对照和真实 ATen 实现。",
            "notes":["各实现交错两次轮换所有起始位置。original 使用供应商原始函数体与本地 mxcc 重编，eager 使用随 torch 安装的二进制。",
                     "constant_mod 仅将 size0 % (blockDim.x * v_x) 的 blockDim.x 替换为已保证的 64。",
                     "single_row 仅将本轮所有 CTA 均实际等于 1 的 y_loop 绑定为常量。both 同时应用两处变化。"]
                     + (["explicit_dimensions 仅改变三个发射维度的来源，将设备内建变量替换成相同数值的普通核参数，保留运行时取模与行循环。",
                         "explicit_dimensions_both 同样替换发射维度，并应用 constant_mod 和 single_row。"] if explicit else []),
            "compiler":{"path":str(compiler),"device_llvm":instructions},"cases":rows}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--before",type=Path,required=True)
    parser.add_argument("--compiler",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.raw,args.before,args.compiler),ensure_ascii=False,indent=2)+"\n")
