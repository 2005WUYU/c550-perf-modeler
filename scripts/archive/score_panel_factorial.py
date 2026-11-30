"""Compare two K-storage layouts and three wait placements in one unchanged TK64 compute schedule."""
import argparse
from collections import Counter
import gzip
import json
import math
from itertools import groupby
from pathlib import Path
import re
from statistics import median
import tarfile

from c550_panel_factorial import K, LAYOUTS, M, MODES, N, PITCH, TK, TM, TN, physical_vector

SECTOR_EVENTS = {
    "l2": ("l2_subp0_total_read_sector_queries", "l2_subp1_total_read_sector_queries"),
    "fb": ("fb_subp0_read_sectors", "fb_subp1_read_sectors"),
}


def memory_requests(permutation, addresses=(0,0)):
    """Count vector-issue waves and distinct addressed cache lines within each such instruction."""
    counts = Counter()
    vectors = TK // 8
    for m0 in range(0, M, TM):
        for n0 in range(0, N, TN):
            for k0 in range(0, K, TK):
                for start, limit, height, base in ((m0,M,TM,addresses[0]),(n0,N,TN,addresses[1])):
                    for wave_start in range(0,height*vectors,64):
                        sectors = {size:set() for size in (32,64,128)}
                        for i in range(wave_start,min(wave_start+64,height*vectors)):
                            row, slot = divmod(i,vectors)
                            if row+start >= limit:
                                continue
                            logical_vector = k0//8 + (slot ^ (row & (vectors-1)))
                            physical = physical_vector(logical_vector,permutation)
                            addr = base + (start+row)*PITCH*2 + physical*16
                            for size, group in sectors.items():
                                group.add(addr//size)
                        if sectors[128]:
                            counts["active_wave_load_instructions"] += 1
                            for size, group in sectors.items():
                                counts[f"addresses_{size}B_per_wave_summed"] += len(group)
    return dict(counts)


def forecast():
    blocks = math.ceil(M / TM) * math.ceil(N / TN)
    steps = math.ceil(K / TK)
    return {"logical_mnk":[M,N,K], "physical_k_pitch":PITCH, "cta_tile":[TM,TN,TK],
            "physical_grid":[blocks,1,1],"physical_block":[512,1,1], "k_steps":steps,
            "layouts":{layout:memory_requests(i) for i,layout in enumerate(LAYOUTS)},
            "arrive_barrier_pairs_per_cta":{MODES[0]:steps,MODES[1]:2*steps-1,MODES[2]:2*steps-1},
            "source_mma_fragments_per_wave":K//16,
            "formula":"Count distinct aligned addresses in each issued wave instruction, including mask effects. "
                      "Repeated visits across instructions and CTAs are counted; hardware cache hits are not inferred."}


def compile_counts(archive):
    with tarfile.open(archive) as src:
        ir = src.extractfile("panel_factorial.ll").read().decode()
        asm = src.extractfile("panel_factorial.s").read().decode() if "panel_factorial.s" in src.getnames() else ""
        isa_status = int(src.extractfile("panel_factorial_isa.status").read())
    data = {}
    for symbol, body in re.findall(r"^define [^\n]*metaxgpu_kernel void @([^ (]+)[^\n]*\{\n(.*?)^\}",
                                   ir, re.MULTILINE|re.DOTALL):
        wait = re.search(r"Li576ELi([012])EE",symbol)
        if not wait:
            continue
        instructions = re.findall(r"call[^\n]*?@(llvm\.mxc\.(?:arrive|barrier|ldg[^ (]*bsm[^ (]*|mma[^ (]*))\(",body)
        calls = Counter(instructions)
        # The unrolled IR exposes whether a wait occurs before or after the next panel load.
        call_order = [[name, len(list(entries))] for name, entries in
                      groupby(op.split(".")[2] for op in instructions)]
        isa = re.search(r"^"+re.escape(symbol)+r":[^\n]*\n(.*?)^\.Lfunc_end",asm,re.MULTILINE|re.DOTALL)
        isa_calls = Counter()
        if isa:
            for line in isa.group(1).splitlines():
                op = re.match(r"^\s+([A-Za-z][\w.]+)(?:\s|$)",line)
                if op and any(word in op.group(1).lower() for word in ("mma","arriv","bar","ldg","wait")):
                    isa_calls[op.group(1)] += 1
        data[MODES[int(wait[1])]] = {"symbol":symbol,"llvm_intrinsic_sites":dict(calls),
                                     "llvm_intrinsic_order":call_order,
                                     "assembly_export_status":isa_status,"assembly_instruction_sites":dict(isa_calls)}
    return data


def score(raw_file, archive, plan_file):
    with gzip.open(raw_file,"rt") as src:
        raw=json.load(src)
    plan=json.loads(plan_file.read_text())
    compiled=compile_counts(archive)
    records=[]
    samples={}
    observed_kernels = {}
    verified_windows = 0
    for cache in ("hot","flushed"):
        for mode in MODES:
            for layout in LAYOUTS:
                path=f"{cache}/{mode}/{layout}"
                traces = []
                for epoch in range(12):
                    event, = raw["spans"][f"{epoch}/{path}"]
                    launch = event["details"]
                    if (launch["kind"] != "kernel" or launch["grid"] != plan["physical_grid"]
                            or launch["block"] != plan["physical_block"]):
                        raise ValueError(f"{path} has unexpected launch {launch}")
                    signature = (event["name"], launch["registers per thread"], launch["shared memory"])
                    if signature != observed_kernels.setdefault(mode, signature):
                        raise ValueError(f"Launch or resource mismatch between paired layouts in {mode}")
                    if "native_panel" not in event["name"]:
                        raise ValueError(f"Unexpected event {event['name']}")
                    traces.append(event)
                    verified_windows += 1
                times=[e["duration_us"] for e in traces]
                samples[(cache,mode,layout)] = times
                middle=median(times)
                representative=min(traces,key=lambda e:abs(e["duration_us"]-middle))
                ids=[i for i,row in enumerate(raw["metric_schedule"]) if row[1:]==[cache,mode,layout]]
                counts={key:[data["samples"][i]["total"] for i in ids] for key,data in raw["events"].items()}
                for name,parts in SECTOR_EVENTS.items():
                    counts[name+"_subpartition_sum"] = [sum(v) for v in zip(*(counts[p] for p in parts))]
                metrics={k:median(v) for k,v in counts.items()}
                pred=plan["layouts"][layout]
                if any(n!=pred["active_wave_load_instructions"] for n in counts["global_load"]):
                    load_status="observed differs from active-wave address count"
                else:
                    load_status="all samples match active-wave address count"
                detail={"median_us":middle,"metric_medians":metrics,"metric_samples":counts,
                        "accuracy":raw["accuracy"][f"{mode}/{layout}"],"physical_addresses":raw["operands"],
                        "load_status":load_status,"static_compiler":compiled[mode]}
                analysis = (f"主核中位数 {middle:.3f} µs。每个活跃 wave 的加载指令合计 "
                            f"{metrics['global_load']:,g} 次，源码按有效 lane 预计 "
                            f"{pred['active_wave_load_instructions']:,} 次。"
                            f"L2 两分区读计数合计 {metrics['l2_subpartition_sum']:,g}，"
                            f"FB 读计数合计 {metrics['fb_subpartition_sum']:,g}。")
                records.append({"case_id":path.replace("/","-"),"analysis":analysis,"op":f"{mode} / {layout} / {cache}",
                                "shapes":[[M,K],[N,K]],"dtype":"bf16",
                                "actual":{"events":[representative],"samples_us":times,"details":detail},
                                "prediction":{"predicted_us":None,"events":[],"policy":{**pred,
                                    "arrive_barrier_pairs_per_cta":plan["arrive_barrier_pairs_per_cta"][mode]}}})
    effects={}
    for cache in ("hot","flushed"):
        pairs = {}
        for mode in MODES:
            pairs[f"{mode}: split_lines minus adjacent"]=(samples[cache,mode,"split_lines"],samples[cache,mode,"adjacent"])
        for layout in LAYOUTS:
            pairs[f"{layout}: redundant minus normal"]=(samples[cache,"redundant",layout],samples[cache,"normal",layout])
            pairs[f"{layout}: prefetch_wait minus redundant"]=(samples[cache,"prefetch_wait",layout],samples[cache,"redundant",layout])
        effects[cache] = {}
        for name,(left,right) in pairs.items():
            diffs=[round(a-b,3) for a,b in zip(left,right)]
            effects[cache][name]={"paired_median_us":round(median(diffs),3),"paired_deltas_us":diffs,
                                 "slower_tied_faster":[sum(d>0 for d in diffs),diffs.count(0),sum(d<0 for d in diffs)],
                                 "delta_of_medians_us":round(median(left)-median(right),3)}
    baseline = records[0]["actual"]["details"]["metric_medians"]
    split = records[1]["actual"]["details"]["metric_medians"]
    placement = [effects[cache][f"{layout}: prefetch_wait minus redundant"]["paired_median_us"]
                 for cache in ("hot", "flushed") for layout in LAYOUTS]
    extra = [effects[cache][f"{layout}: redundant minus normal"]["paired_median_us"]
             for cache in ("hot", "flushed") for layout in LAYOUTS]
    hot_layout = effects["hot"]["normal: split_lines minus adjacent"]["paired_median_us"]
    l2_increase = (split["l2_subpartition_sum"] / baseline["l2_subpartition_sum"] - 1) * 100
    summary = (f"固定 TK64、512 线程和 36 次 MMA。仅改变 K 面板的物理排布，"
               f"普通热态下 L2 两分区读计数增加 {l2_increase:.1f}%，主核配对中位差 {hot_layout:+.3f} µs。"
               f"两种布局分别在热态与刷缓存后对照，预取前多执行 8 次同步，配对中位差 "
               f"{min(extra):+.3f} 至 {max(extra):+.3f} µs。保留这 8 次同步并移到下一次预取之后，"
               f"主核增加 {min(placement):.3f} 至 {max(placement):.3f} µs。")
    return {"round_id":"k-panel-layout-wait","device":raw["device"],"uuid":raw["uuid"],
            "captured_at":raw["captured_at"],"raw":str(raw_file),"compiler":str(archive),"source_plan":str(plan_file),"source":"C550 原生 MACA GEMM / Kineto / MCPTI",
            "description":summary,
            "notes":["实物控制来自 79143 的第三组 BF16 GEMM。旧静态 K32→K64 主核差 4.480 µs（热态）及 4.608 µs（冲刷后）。原来的两个主核同时改变分块、K 循环和资源占用。此轮保持 TK64，读计数和额外同步的代价可以独立检验。旧核两种 K 宽度的实际等待周期仍未观测。",
                     "目标 LLVM 三个核均保留 18 个 BSM 全局到共享载入、36 个 MMA 调用点。三种等待位置的 arrive/barrier 对数依次为 9、17、17。逐核调用顺序、物理网格、寄存器、共享内存均在详情中。",
                     "同一物理布局下，两种 17 次同步的路径也执行相同的全局读、写和总指令数。额外等待相对于预取和当前 MMA 的顺序会改变重叠机会。已有两种 K 宽度的差值不能按比例分配给这些因素。",
                     "两种物理布局共用一个设备函数。传入 0 或 1，选择是否交换 16 B 向量号的两个位。两种布局使用相同设备物理地址、640 元素行距。原 TK32/TK64 的行距为 576。",
                     "normal 每个 K 步在读取当前共享面板前等待。redundant 在先前等待后、新预取前多同步 8 次。prefetch_wait 同样多同步 8 次，移到发起下一面板预取后、当前面板 MMA 前。",
                     "比较 redundant 与 normal 衡量额外执行同步的效果，比较 prefetch_wait 与 redundant 衡量等待位置的效果。实际等待周期未直接观测。",
                     "每次 Kineto 窗口只有一个主核。12 个耗时样本和每种事件的 6 个硬件重放独立采集。逻辑线触及和原始 PMU 读数各保留原单位。"],
            "verified_single_kernel_windows":verified_windows, "binary_sha256":raw["binary_sha256"],
            "case_handles":{k:{"symbol":v[0],"regs":v[1],"shared_bytes":v[2]}
                            for k,v in observed_kernels.items()},
            "effects":effects,"cases":records}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="command",required=True)
    f=cmd.add_parser("plan");f.add_argument("out",type=Path)
    a=cmd.add_parser("score")
    for key in ("raw","compiler","plan","out"):
        a.add_argument("--"+key,required=True,type=Path)
    args=parser.parse_args()
    result=forecast() if args.command=="plan" else score(args.raw,args.compiler,args.plan)
    args.out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
