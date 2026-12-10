"""Summarize zero-launch windows, pure native GEMM windows and source-derived line visits."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import median

L2 = ("l2_subp0_total_read_sector_queries", "l2_subp1_total_read_sector_queries")
FB = ("fb_subp0_read_sectors", "fb_subp1_read_sectors")


def panel_line_visits(rows, k, tile_k, repeat, base, line):
    # Each valid matrix row contributes one contiguous interval per panel.
    return repeat * sum((base+2*(r*k+min(k,t+tile_k))-1)//line - (base+2*(r*k+t))//line + 1
                        for r in range(rows) for t in range(0,k,tile_k))


def score(raw_path, plan_path, profile_path):
    with gzip.open(raw_path, "rt") as stream:
        raw = json.load(stream)
    plan = json.loads(plan_path.read_text())
    if raw["library_sha256"] != plan["binary_sha256"]:
        raise ValueError("The sampled binary differs from the saved native-panel plan")
    configs = {("static" if len(c)>9 else "dynamic")+f"_k{c[2]}":c for c in plan["configurations"].values()}
    m,n,k = raw["shape_mnk"]
    line = json.loads(profile_path.read_text())["quota"]["cache_line_bytes"]
    batches = defaultdict(dict)
    for i, (epoch, cache, name, window) in enumerate(raw["schedule"]):
        batches[(cache,name,window)][epoch] = i
    blanks = [idx for (cache,name,window), values in batches.items() if window=="empty" for idx in values.values()]
    blank_stats = {metric: [min(e["samples"][i]["total"] for i in blanks),
                            max(e["samples"][i]["total"] for i in blanks)] for metric,e in raw["events"].items()}
    rows=[]
    ranges={"l2":[], "fb":[]}
    for name, config in sorted(configs.items(), key=lambda entry:(len(entry[1]),entry[1][2])):
        tm,tn,tk = config[:3]
        visits = panel_line_visits(m,k,tk,math.ceil(n/tn),raw["addresses"][0],line)
        visits += panel_line_visits(n,k,tk,math.ceil(m/tm),raw["addresses"][1],line)
        for cache in ("hot","flushed"):
            stats={}
            for window in ("empty","real"):
                ids = [batches[(cache,name,window)][epoch] for epoch in range(raw["epochs"])]
                per_raw = {metric:[e["samples"][i]["total"] for i in ids] for metric,e in raw["events"].items()}
                for prefix,keys in (("l2",L2),("fb",FB)):
                    combined = [sum(values) for values in zip(*(per_raw[key] for key in keys))]
                    per_raw[prefix+"_subpartition_sum"] = combined
                    if window=="real":
                        ranges[prefix].append((max(combined)-min(combined))/median(combined))
                stats[window] = per_raw
            events = [raw["spans"][f"{i}/{cache}/{name}/real"][0] for i in range(raw["epochs"])]
            durations = [e["duration_us"] for e in events]
            closest = min(events,key=lambda e:abs(e["duration_us"]-median(durations)))
            details = {"原始各轮读数":stats,"每次的窗口顺序见原始记录":str(raw_path),
                       "纯核时间中位数 µs":median(durations), "每个 CTA 的 K 迭代数":math.ceil(k/tk),
                       "面板行片段字节":2*tk, "逻辑行片段触及缓存线次数":visits,
                       "缓存线字节":line, "tile_mnk":config[:3],"库函数入口":raw["indices"][name]}
            text = (f"相同准备下，六次真实发射的 L2 分区计数和中位数 {median(stats['real']['l2_subpartition_sum']):,.1f}，"
                    f"FB 分区计数和 {median(stats['real']['fb_subpartition_sum']):,.1f}，"
                    f"全局读请求 {median(stats['real']['global_load']):,.0f}。")
            rows.append({"case_id":f"{name}-{cache}","op":f"BF16 GEMM / {name} / {cache}","dtype":"bf16",
                         "shapes":[[m,k],[n,k]],"actual":{"events":[closest],"samples_us":durations,"details":details},
                         "prediction":{"predicted_us":None,"events":[],"policy":{"cache_line_visits":visits}},
                         "analysis":text})
    return {"round_id":"native-sector-control-79143","device":raw["device"],"uuid":raw["uuid"],
            "captured_at":raw["captured_at"],"source":str(raw_path),"binary_sha256":raw["library_sha256"],
            "description":"385×384×576 BF16 纯 GEMM。三个 K 分块分别使用运行时和编译期形状。交错重放空闭包与单核，每种状态各六次。",
            "notes":["hot 先执行同一主核并同步，flushed 先写入独立 32 MiB 缓冲区并同步。所有路径使用同一组输入、权重和输出。",
                     "每个硬件事件独立重放，L2 和 FB 分区数按对应轮次相加。保留全部有符号计数；设备活动时长来自独立 Kineto 采集。",
                     "逻辑行片段触线数根据有效 CTA 面板行和缓存线地址计算，包含不同 CTA 的重复访问。实际缓存命中和传输字节仍需单独测量。",
                     "TK32 到 TK64 同时改变线触及、寄存器/共享内存、K 循环及块同步次数。此轮量化关联，单项耗时贡献尚未拆分。"],
            "empty_windows":len(blanks),"empty_ranges":blank_stats,"max_range_over_median_pct":
                {key:100*max(values) for key,values in ranges.items()},"cases":rows}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("raw","plan","profile","out"):
        parser.add_argument("--"+arg,required=True,type=Path)
    args=parser.parse_args()
    result=score(args.raw,args.plan,args.profile)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
