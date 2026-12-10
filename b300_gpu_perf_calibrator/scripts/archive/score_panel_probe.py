"""Compare source-only forecasts with the selected Triton tile and the library dispatch."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median


def totals(invocations):
    return [sum(event["duration_us"] for event in events) for events in invocations]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with gzip.open(args.raw, "rt") as f:
        data = json.load(f)
    cases = []
    for row in data["cases"]:
        (m,k),(n,_) = row["shapes"]
        native_us = median(totals(row["implementations"]["mcblas"]["invocations"]))
        for name, impl in row["implementations"].items():
            estimates = row.get("alternatives", {}).get(name, row["model"])
            times = totals(impl["invocations"])
            actual = median(times)
            idx = min(range(len(times)), key=lambda i: abs(times[i]-actual))
            events = impl["invocations"][idx]
            body = estimates["predicted_body_us"]
            resource = estimates["resources"]
            details = {"implementation":name,"counters":impl["counters"]["sdk_counts"],
                       "counter_issues":impl["counters"]["issues"],"raw":str(args.raw),
                       "precision":impl["numerics"],"counter_scope":"同一闭包先以 32 MiB 填充清缓存，每个原始事件独立重放三次。"}
            if name != "mcblas":
                details["compiler"] = impl["compiler"]
            comparison = ("源码选出的 Triton 候选与 PyTorch 所派发的 mcBLAS 分别展示"
                          if name == "mcblas" else "按源码候选的 CTA 分块、线程数和流水级数编译的 Triton 核")
            estimate = {"predicted_us":body, "policy":{"对照口径":comparison, **estimates["strategy"]},
                        "events":[{"name":resource["stage_name"],"start_us":0,
                                   "duration_us":body,"details":resource}]}
            text = (f"源码候选的单核预测 {body:.3f} µs。当前实现的各核累计中位数 {actual:.3f} µs。")
            if name == "triton_tile":
                text += (f"同输入同一输出缓冲区的 mcBLAS 为 {native_us:.3f} µs。"
                         "Triton 按预测的 CTA 分块、分组顺序、线程数、流水级数和累加精度生成。"
                         "具体机器指令、寄存器分配和共享内存布局由编译器决定。")
            cases.append({"case_id":f"m{m}-n{n}-k{k}-{name}","op":"x @ weight.T · "+name,
                          "shapes":row["shapes"],"dtype":"bf16","actual":{"samples_us":times,"events":events,
                          "details":details},"prediction":estimate,"analysis":text})
    alternatives = {name for row in data["cases"] for name in row.get("alternatives", {})}
    description = "单卡投影与五个新增 M 的对照。事前保存源码预测，随后采集 mcBLAS 和原分块的 Triton 实现。"
    if "triton_cover_rows" in alternatives:
        description = "同一 Triton 实现只改行分块。覆盖全部输出行的预测已在该对照实测前保存。"
    elif "triton_reselected" in alternatives:
        description = "同场采集 mcBLAS、原 Triton 分块和模型重新搜索得到的 Triton 分块。两份源码预测都保留在记录中。"
    elif "triton_swap_k" in alternatives:
        description = "保持 M、N 分块、CTA 网格和线程数相同，分别对照 K 循环分块为 16 或 128 的两份编译产物。"
    out = {"round_id":args.output.stem,"device":data["device"],
           "captured_utc":data["captured_utc"],"uuid":data["uuid"],"forecasts":data["source_plans"],
           "description":description,
           "timing":"每种实现 11 次测量，交替使用正序和逆序发射，设备核累计不计核间空隙。计数器在相同操作上另行采集。",
           "cases":cases}
    args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    main()
