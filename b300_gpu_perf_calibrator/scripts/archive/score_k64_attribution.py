"""Correlate matched K64 native programs with local clock, LLVM and PMU measurements."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import tarfile

from c550_k64_attribution import MODES
from score_panel_clocks import kernel_events, nearest_event, wave_role


def target_functions(path, member, binary, expected):
    with tarfile.open(path) as archive:
        sha = hashlib.sha256(archive.extractfile(binary).read()).hexdigest()
        ir = archive.extractfile(member).read().decode()
    if sha != expected:
        raise ValueError("The archived binary and the profiled binary differ")
    kernels = re.findall(r"^define [^\n]*metaxgpu_kernel void @([^ (]+)[^\n]*\{\n(.*?)^\}",
                         ir, re.MULTILINE | re.DOTALL)
    data = {}
    for symbol, body in kernels:
        if "native_panel" not in symbol:
            continue
        cfg = tuple(map(int, re.findall(r"L[ib](\d+)E", symbol)))
        sites = {}
        for key, pattern in (("mma", r"call[^\n]*@llvm.mxc.mma"), ("bsm", r"call[^\n]*@llvm.mxc.ldg[^ (]*bsm"),
                             ("barrier", r"call[^\n]*@llvm.mxc.barrier"), ("arrive", r"call[^\n]*@llvm.mxc.arrive"),
                             ("shared_fragment_load", r"\bload (?:<4 x half>|volatile <2 x i32>), ptr"),
                             ("readclock", r"call[^\n]*@llvm.readcyclecounter")):
            sites[key] = len(re.findall(pattern, body))
        data[cfg] = {"symbol": symbol, "llvm_sites": sites}
    return data


def summarize_clocks(samples, cfg, rate):
    groups = defaultdict(list)
    for repeat in samples:
        for cta, waves in enumerate(repeat):
            for wave, intervals in enumerate(waves):
                role, info = wave_role(cfg, cta, wave)
                groups[(role, info["prefetch_group"])].append(intervals)
    return {f"{role}/{loader}": {
        "wave_launch_samples":len(values),
        "initial_prefetch_and_k_loop_us":median(v[0] for v in values)/rate,
        "epilogue_until_store_issue_us":median(v[1] for v in values)/rate}
        for (role, loader),values in groups.items()}


def score(data, evidence):
    paths = {name: evidence / path for name, path in (
        ("raw","k64-attribution-98213-raw.json.gz"), ("compiler","k64-attribution-98213-compiler.tgz"),
        ("original","epilogue-lsu-81947-compiler.tgz"), ("spin","panel-primitives-93617-raw.json.gz"),
        ("forecast","bsm-handoff-replay-81947-forecast.json"))}
    timing = json.load(gzip.open(paths["spin"]))
    rate = timing["clock_ticks_per_us"]
    if timing["uuid"] != data["uuid"]:
        raise ValueError("This local-clock conversion was measured on another GPU")
    cfg = tuple(data["configuration"])
    ctrl = target_functions(paths["compiler"],"k64-control.ll","k64-control.so", data["control_binary_sha256"])
    isa_file = evidence / "k64-attribution-98213-isa.json.gz"
    isa = json.load(gzip.open(isa_file))
    assert isa["library_sha256"] == data["control_binary_sha256"]
    archived = target_functions(paths["original"],"native-panel.ll","native-panel.so", data["source_binary_sha256"])
    report = json.loads(paths["forecast"].read_bytes())["cases"][1]["report"]
    rows, comparisons = [], {}
    for name in ("original", *MODES):
        path = name if name == "original" else name + "/plain"
        physical = kernel_events(data["invocations"][path])
        times = [e["duration_us"] for e in physical]
        for e in physical:
            assert e["details"]["block"] == [cfg[3],1,1] and e["details"]["grid"] == [80,1,1]
        record = nearest_event(physical)
        pmu = data["pmu"][path]["sdk_counts"]
        detail = {"counters": pmu, "precision": data["checks"][path], "configuration": cfg}
        actual = {"events": [record], "samples_us": times, "details": detail}
        summary = {"kineto_median_us": median(times), "regs": record["details"]["registers per thread"],
                   "shared_B": record["details"]["shared memory"], "pmu": pmu}
        if name == "original":
            target = next(value for key,value in archived.items() if key[:len(cfg)] == cfg and not any(key[len(cfg):]))
        else:
            idx = MODES.index(name)
            target = ctrl[(*cfg,0,0,idx,0)]
            machine = isa["functions"][target["symbol"]]
            if not machine["matching_bytes"]:
                raise ValueError("Reassembled function disagrees with the measured binary")
            target["matching_isa_sites"] = machine["mnemonics"]
            target["machine_code_bytes"] = machine["symbol_bytes"]
            summary["clock_kineto_median_us"] = median(e["duration_us"] for e in kernel_events(data["invocations"][name+"/clock"]))
            summary["clock_local_us"] = summarize_clocks(data["clock_samples"][name+"/clock"],cfg,rate)
            detail["clocked_llvm"] = ctrl[(*cfg,0,0,idx,1)]
            # Retain one full-output MMA owner on the late producer half, same CTA/wave in every mode.
            cta, wave = 0, 4
            series = [sample[cta][wave] for sample in data["clock_samples"][name+"/clock"]]
            middle = median(sum(v) for v in series)
            rep = min(range(len(series)), key=lambda i: abs(sum(series[i])-middle))
            ticks, post = series[rep]
            desc = {"sample":rep,"CTA":cta,"wave":wave,"clock_ticks_per_us":rate,
                    "origin":"此插桩发射与 Kineto 独立取零"}
            actual["wave_phases"] = [
                {"name":"首面板发起至 K 循环退出","start_us":0,"duration_us":ticks/rate,"lane_name":"CTA 0 · wave 4 局部时钟","details":desc},
                {"name":"后处理至写回发起","start_us":ticks/rate,"duration_us":post/rate,"lane_name":"CTA 0 · wave 4 局部时钟","details":desc}]
        summary["target"] = target
        detail["measurement"] = summary
        comparisons[name] = summary
        estimated = report["device_body_us"] if name in ("original", "archived_order") else None
        pred_events = [{"name":"原公共模型预测整核","start_us":0,"duration_us":estimated}] if estimated else []
        full = data["checks"][path]["scope"] == "full_gemm"
        rows.append({"case_id":name,"op":"BF16 GEMM + 通道加法 / "+name, "dtype":"bf16",
                     "shapes":[[cfg[9],cfg[11]],[cfg[10],cfg[11]],[cfg[10]]],"actual":actual,
                     "analysis": f"{'完整算子' if full else '删减依赖的诊断路径'}，整核 {median(times):.3f} µs。"
                                 f"目标 LLVM 有 {target['llvm_sites']['mma']} 个 MMA、{target['llvm_sites']['bsm']} 个 BSM 载入、"
                                 f"{target['llvm_sites']['barrier']} 个 CTA 屏障调用点。",
                     "prediction":{"predicted_us":estimated,"events":pred_events,"policy":{"范围":"原事前未插桩相同实现" if estimated else "本轮因果对照"}}})
    return {"round_id":"k64-attribution-98213", "device":data["device"], "uuid":data["uuid"], "captured_at":data["captured_at"],
            "source":str(paths["raw"]),"compiler":str(paths["compiler"]),"old_binary_source":str(paths["original"]), "exact_isa":str(isa_file),
            "calibration":str(paths["spin"]),"forecast":str(paths["forecast"]),
            "description":"逐通道 K64 实测原核 9.728 µs，原顺序等值重编 9.984 µs。保留面板发起、屏障和输出，删去所有 MMA 与共享操作数读后仍需 8.448 µs。该诊断核保持 6,700 次全局读与 1,100 次写，执行 342,720 条指令。",
            "notes":["12 个诊断及插桩函数的机器码逐字节重汇编匹配。删除计算的无消费者版本仍有 184 个 sts_b16、110 个 bra_xmskz、325 个 snop、44 个 arrive 和 8 个 barrier 静态站点。ISA 的自动记分牌等待也使用 arrive，不能按 LLVM 的 8 次 explicit arrive 直接推算动态等待次数。",
                     "原二进制和三种完整程序在同一批随机输入上通过舍入 FP64 容差，而且输出逐位相同。删除运算或绕过共享操作数的三个程序有各自的诊断参考值。",
                     "每个普通程序和插桩程序分别有 13 个整核样本。插桩另外记录七次同 CTA、同 wave 的局部时钟差。所有硬件计数每种事件单独重放三次。",
                     "volatile 共享读、寄存器喂数及删除累加会改变编译器可消除的地址、结果舍入和寄存器分配。分支差量是整个程序的改变；核内 K 时钟与完整计算路径分别保留。"],
            "comparisons":comparisons,"cases":rows}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",type=Path,default=Path("build/operator_evidence"))
    parser.add_argument("--out",type=Path,default=Path("build/operator_rounds/k64-attribution-98213.json"))
    args=parser.parse_args()
    with gzip.open(args.evidence/"k64-attribution-98213-raw.json.gz") as f:
        report=score(json.load(f),args.evidence)
    args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
