"""Compare measured wave loads with source policies and byte-matched C550 assembly."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import tarfile

from perf_modeler.core.row_reduction import _requests


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def readcounts(rows, n, stride, base, v, form):
    aligned = sum((base // 4 + r*stride) % v == 0 for r in range(rows))
    guarded = _requests(rows, aligned, n, 64, v)
    scalar = _requests(rows, 0, n, 64, v) if v > 1 else {4: rows*math.ceil(n/64)}
    if form == "ordinary":
        return None, dict(guarded=guarded, separate=scalar,
                          minimum_packet_issues=rows*math.ceil(n/(64*v)))
    if form in ("guarded", "scalar"):
        return (guarded if form == "guarded" else scalar), None
    result = Counter()
    for row in range(rows):
        address = base//4 + row*stride
        prefix = min(n, (-address) % v) if form == "peel" else 0
        packs, tail = divmod(n-prefix, v)
        result[4*v] += math.ceil(packs/64)
        result[4] += int(prefix > 0) + int(tail > 0)
    return {w:c for w,c in result.items() if c}, None


def footprint(rows, columns, pitch, base, line):
    sectors = set()
    for r in range(rows):
        start = base + 4*r*pitch
        sectors.update(range(start//line, (start+4*columns-1)//line+1))
    return len(sectors)


def historical(forecast_path, raw_path, isa_path):
    measurements = read(raw_path)
    assembly = read(isa_path)
    public = {r["case_id"]:r["report"] for r in json.loads(forecast_path.read_bytes())["cases"]}
    if assembly["library_sha256"] != measurements["compiler"]["other_tiles"]["binary_sha256"]:
        raise ValueError("The historical assembly refers to a different binary")
    rows = []
    for case in measurements["cases"]:
        contract = case["contract"]
        rows_n, cols = contract["inputs"]["x"]["shape"]
        impl = case["implementations"]["selected"]
        report = public[case["case_id"]]
        stage = report["selected"]["stages"][0]["wave_reduction"]
        v, waves = stage["vector_elements"], stage["rows_per_cta"]
        mean = int(contract["op"] == "row_mean")
        symbol = f"_Z8wave_sumILi{rows_n}ELi{cols}ELi{waves}ELi{v}ELb{mean}EJEEvPKfPf"
        code = assembly["functions"][symbol]
        times = [sum(e["duration_us"] for e in tr) for tr in impl["invocations"]]
        t = median(times)
        i = min(range(len(times)),key=lambda i:abs(times[i]-t))
        counter = impl["pmu"]["sdk_counts"]
        loads = {op:total for op,total in code["mnemonics"].items() if op.startswith("ldg_")}
        text = (f"旧公共模型按源码对齐回退计 {stage['wave_load_requests']} 次，PMU 实测 "
                f"{counter['global_load_requests']} 次。")
        if "ldg_b96" in loads:
            text += (" 第一段使用整波 B128。最后一段由活跃线程和地址谓词选择 B96 或若干标量读，"
                     "有些标量提到了分支外。实际平均每行 4 次读。")
        else:
            text += (f" 设备函数内有 {loads.get('ldg_b128',0)} 条 B128、{loads.get('ldg_b32',0)} 条 B32 读，"
                     f"每个活跃行波执行 6 次。{rows_n} 个行波共 {rows_n*6} 次，与 PMU 一致。")
        rows.append(dict(case_id=case["case_id"]+"-original-isa",op=contract["op"]+" · 历史源码与机器码",dtype="fp32",
                         shapes=[[rows_n,cols]],actual=dict(events=impl["invocations"][i],samples_us=times,details={
                             "counters":counter,"historical_source_model":stage,"matched_machine_load_sites":loads,
                             "matched_assembly_bytes":code["matching_bytes"],"executable_sha256":code["executable_sha256"],
                             "symbol":symbol,"symbol_bytes":code["symbol_bytes"],"machine_assembly":code["assembly"],
                             "isa_archive":str(isa_path),"raw":str(raw_path)}),
                         prediction=dict(predicted_us=report["device_body_us"],
                                         events=[dict(name="旧版事前预测",start_us=0,duration_us=report["device_body_us"])]),
                         analysis=text))
    return rows


def score(raw_path, compiler_path, isa_path, destination, history=None):
    capture = read(raw_path)
    isa = read(isa_path)
    with tarfile.open(compiler_path) as archive:
        artifacts = {}
        for name in archive.getnames():
            ext = Path(name).suffix[1:]
            if name.startswith(("row-loads.", "row-packing.")) and ext in ("ll","so","cu"):
                artifacts[ext] = hashlib.sha256(archive.extractfile(name).read()).hexdigest()
    if artifacts != capture["sha256"] or isa["library_sha256"] != artifacts["so"]:
        raise ValueError("The compiler records refer to different binaries")
    cases, counts = [], Counter()
    for group in capture["cases"]:
        n, stride, offset = (group[k] for k in ("n","stride","offset"))
        rows = capture["rows"]
        for name, v in group["variants"].items():
            field = v["pmu"]["sdk_counts"]
            samples = [sum(e["duration_us"] for e in trace) for trace in v["invocations"]]
            center = median(samples)
            rep = min(range(len(samples)), key=lambda i: abs(samples[i]-center))
            events = v["invocations"][rep]
            native = events[0]["name"]
            width, form = v["width"], v["form"]
            if form == "ordinary":
                layout = "" if stride == n else f"Li{rows}ELi{stride}E"
                symbol = f"_Z8wave_sumILi{rows}ELi{n}ELi{capture['waves_per_cta']}ELi{width}ELb1EJ{layout}EEvPKfPf"
            else:
                kernel = "controlled_row_read" if form in ("guarded","scalar") else "packed_row_read"
                opt = int(form in ("guarded","peel"))
                symbol = (f"_Z{len(kernel)}{kernel}ILi{rows}ELi{n}ELi{stride}ELi{capture['waves_per_cta']}ELi{width}E"
                          f"Lb{opt}EEvPKfPf")
            fact = isa["functions"][symbol]
            verified = fact["matching_bytes"]
            loads = {op:total for op,total in fact["mnemonics"].items() if op.startswith("ldg_")} if verified else {}
            expected, alternatives = readcounts(rows,n,stride,group["base_byte_mod128"],width,form)
            physical = footprint(rows,n,stride,group["base_byte_mod128"],32)
            details = dict(counters=field, pmu_event_samples=v["pmu"]["events"], matched_machine_load_sites=loads,
                           symbol=symbol, demangled=native, binary_function_sha256=fact["executable_sha256"],
                           matched_assembly_bytes=verified, native_function_bytes=fact["symbol_bytes"],
                           source_loads_by_lane_bytes=expected, ordinary_reference_scenarios=alternatives,
                           logical_input_unique_32b_blocks=physical,
                           logical_input_unique_128b_lines=footprint(rows,n,stride,group["base_byte_mod128"],128),
                           base_address_mod128=group["base_byte_mod128"],row_stride_elements=stride,
                           numeric={"fp64":v["vs_fp64"],"eager":v["vs_eager"]})
            counts[form] += 1
            if expected is not None:
                counts[form+"_match"] += (sum(expected.values()) == field["global_load_requests"])
            analysis = (f"同一行均值，首址模 128 为 {group['base_byte_mod128']} 字节，行步幅 {stride} 个 FP32。"
                        f"实测全局读 {field['global_load_requests']}，整个网格写 {field['global_store_requests']}，"
                        f"执行指令 {field['inst_executed']}，核体中位数 {center:.3f} µs。")
            if expected is not None:
                analysis += f" 按该实现的数据分配，预计 {sum(expected.values())} 次波前读取。"
            if loads:
                sites = "、".join(f"{op} × {total}" for op,total in loads.items())
                analysis += f" 与实际设备 ELF 逐字节相同的汇编有 {sites} 个静态读站点。"
            cases.append(dict(case_id=f"n{n}-s{stride}-o{offset}-{name}",op="row_mean · "+name,dtype="fp32",
                              shapes=[[rows,n]],actual=dict(samples_us=samples,events=events,details=details),
                              prediction=dict(events=[],policy="比较搬运策略的发射数与硬件 PMU。此微探针没有独立时间预报。"),
                              analysis=analysis))
    if history:
        cases = historical(*history) + cases
    report = dict(round_id=destination.stem,device=capture["device"],captured_at=capture["captured_at"],
                  description="固定行均值语义和每行一波的分工，改变地址、向量宽度、尾部和加载形式",
                  raw=str(raw_path),compiler=str(compiler_path),assembly=str(isa_path),
                  compiler_version=capture["compiler_version"],count_checks=dict(counts),cases=cases,
                  notes=["设备链接 ELF 中每个核的 .text 与 mxcc 导出后重汇编的代码逐字节比较。静态站点数没有展开循环、谓词或活跃波数。",
                         "32 字节块和 128 字节行统计逻辑输入唯一足迹。L2 和 DRAM 事务由三个独立冷准备的 PMU 重放实测。",
                         "同一逻辑列数在不同首址与行步幅下使用相同输入数值。所有实现使用相同 128 线程 CTA，每个波负责一行。"])
    destination.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","compiler","isa","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--history", type=Path, nargs=3, metavar=("FORECAST","RAW","MATCHED_ISA"))
    a=p.parse_args()
    score(a.raw,a.compiler,a.isa,a.output,a.history)
