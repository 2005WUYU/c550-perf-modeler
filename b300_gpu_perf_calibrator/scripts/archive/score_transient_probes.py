"""Package observed activity windows and finite panel handoffs. All times are device-local."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, quantiles
import tarfile

EVIDENCE = Path("build/operator_evidence")
CAL = "transient-98627"
PAIRS = (("barrier","scaffold"), ("consumer","barrier"), ("producer","barrier"),
         ("combined","producer"), ("combined","consumer"), ("combined","scaffold"))


def fingerprint(data):
    return sha256(data).hexdigest()


def read_json(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def dist(values):
    q = quantiles(values, n=4, method="inclusive")
    return {"n":len(values), "min":round(min(values),6), "q1":round(q[0],6), "median":round(median(values),6),
            "q3":round(q[2],6), "max":round(max(values),6)}


def samples(runs):
    return [sum(e["duration_us"] for e in run) for run in runs]


def paired(data, pairs):
    return {f"{a} - {b}":dist([u-v for u,v in zip(data[a],data[b],strict=True)]) for a,b in pairs}


def score_activity(raw):
    rows, public = [], []
    for r in raw["cases"]:
        conditions={"block_threads":r["invocations"]["empty"][0][0]["details"]["block"][0], "grid_ctas":r["ctas"]}
        times={k:samples(v) for k,v in r["invocations"].items()}
        medians={k:median(v) for k,v in times.items()}
        comparisons=paired(times,(("store","empty"),("copy","store"),("tree","copy")))
        public.append({"conditions":conditions, "activity_median_us":medians,
                       "activity_distribution_us":{k:dist(v) for k,v in times.items()},
                       "paired_delta_us":{k:v["median"] for k,v in comparisons.items()}})
        actual={"samples_us":times["empty"],"events":representative(r["invocations"]["empty"]),
                "details":{"空载与每 wave 单写等对照 (µs)":{k:dist(v) for k,v in times.items()},
                           "单写路径的逻辑输出数量":r["waves"]*r["ctas"],
                           "同轮配对差 (µs)":comparisons,"条件":conditions}}
        rows.append({"case_id":f"activity-{conditions['block_threads']}t-{r['ctas']}cta", "op":"空核与每 wave 单写",
                     "shapes":[],"dtype":"fp32","actual":actual,"prediction":{"events":[],"predicted_us":None},
                     "analysis":"同一网格、相同参数类型。empty 为原生立即返回，每 wave 单写的 store 由 lane 0 写出一个 FP32。"
                                "Kineto 核体时长不含 CPU API 调用或上一内核与当前内核的间隙。"})
    return rows,public


def representative(invocations):
    times=samples(invocations)
    i=min(range(len(times)),key=lambda j:abs(times[j]-median(times)))
    return invocations[i]


def clock_summaries(variant,names):
    """Aggregate locally subtracted stamps, reporting the across-wave tail and per-launch medians separately."""
    stamps=variant["device_clocks"]
    result={}
    for i,field in enumerate(names):
        runs=[[wave[i] for wave in run] for run in stamps]
        result[field]={"per_launch_wave_median":[median(run) for run in runs],
                       "all_waves":dist([value for run in runs for value in run])}
    return result


def archive_hashes(path):
    with tarfile.open(path) as tf:
        return {m.name:fingerprint(tf.extractfile(m).read()) for m in tf if m.isfile()}


def verify_activity_archive(capture, archive):
    hashes = archive_hashes(archive)
    for extension, captured in capture["compiled_sha256"].items():
        if hashes.get(f"reduction-envelope{extension}") != captured:
            raise ValueError(f"{archive.name} differs from captured activity {extension}")


def score_panels(raw, wave_size):
    rows,public=[],[]
    for grid in raw["cases"]:
        grouped=defaultdict(dict)
        for v in grid["variants"]: grouped[(v["panels"],v["cache"])][v["mode"]]=v
        for (n,cache),modes in grouped.items():
            conditions={"block_threads":grid["threads"], "grid_ctas":grid["grid"], "panels":n,
                        "panel_bytes_per_cta":grid["panel_bytes_per_cta"], "cache_preparation":cache,
                        "mover":"global_to_shared_async_16B_per_lane", "outstanding_panels":1,
                        "synchronization":"wave_copy_wait+cta_ready_barrier+cta_reuse_barrier",
                        "consumer":"one_shared_u32_from_peer_per_lane"}
            times={k:samples(v["invocations"]) for k,v in modes.items()}
            activity={k:dist(v) for k,v in times.items()}
            delta=paired(times,PAIRS)
            issue={k:clock_summaries(v,raw["clock_fields"]) for k,v in modes.items()}
            counters={k:v["pmu"]["sdk_counts"] for k,v in modes.items()}
            errors={k:v["pmu"]["issues"] for k,v in modes.items() if v["pmu"]["issues"]}
            expected=grid["grid"]*grid["threads"]//wave_size*n
            row={"conditions":conditions,"activity_median_us":{k:v["median"] for k,v in activity.items()},
                 "activity_distribution_us":activity,
                 "paired_delta_us":{k:v["median"] for k,v in delta.items()}}
            hot=grouped[(n,"pre_read")];cold=grouped[(n,"evicted")]
            def dram_by_mode(pair):
                return {m:pair[m]["pmu"]["sdk_counts"].get("dram_read_transactions") for m in ("producer","barrier","combined","consumer")}
            hot_dram,cold_dram=dram_by_mode(hot),dram_by_mode(cold)
            # Read pressure is measured on two producer paths, each compared with its no-copy control.
            def extra(counts, path, baseline):
                return counts[path]-counts[baseline] if counts[path] is not None and counts[baseline] is not None else None
            traffic={f"{p} - {b}":{c:extra(counts,p,b) for c,counts in (("pre_read",hot_dram),("evicted",cold_dram))}
                     for p,b in (("producer","barrier"),("combined","consumer"))}
            more_dram=all(x["evicted"] is not None and x["pre_read"] is not None and x["evicted"]>x["pre_read"] for x in traffic.values())
            # A device-clock stamp of one wave is differenced only against a stamp from that same wave.
            # Across launches all modes then use per-launch median-wave intervals in the same repetition.
            def first_ready(pair,mode):
                return [median(w[1] for w in run) for run in pair[mode]["device_clocks"]]
            cold_inc=[(a-b)-(c-d) for a,b,c,d in zip(first_ready(cold,"producer"),first_ready(cold,"barrier"),
                                                      first_ready(hot,"producer"),first_ready(hot,"barrier"),strict=True)]
            corroborated=more_dram and min(cold_inc)>0
            cold_diag={"paired_first_ready_extra_ticks":dist(cold_inc),"net_dram_read_transactions":traffic,
                       "independent_clock_ticks_per_us":raw["clock_ticks_per_us"],
                       "positive_on_all_paired_clock_replays_with_more_dram_reads":corroborated,
                       "conditional_extra_us":median(cold_inc)/raw["clock_ticks_per_us"] if corroborated else None,
                       "scope":"Evicted minus pre-read, each producer first ready minus matched wait/barrier-only first ready. Includes the movement queue and CTA synchronization; not a bare HBM byte arrival."}
            row["first_ready_ticks"]={k:median(val["first_ready"]["per_launch_wave_median"]) for k,val in issue.items()}
            row["evicted_minus_pre_read_first_ready_us"]=median(cold_inc)/raw["clock_ticks_per_us"] if cache=="evicted" else None
            row["cold_first_ready_increment_us"]=cold_diag["conditional_extra_us"] if cache=="evicted" else None
            public.append(row)
            details={"条件":conditions,"未加时钟的设备核体分布 (µs)":activity,"配对核体差 (µs)":delta,
                     "同一 wave 的首面板与完整循环时钟（tick）":issue,"冷首面板对照":cold_diag,"实测硬件计数":counters,
                     "计数器问题":errors,"预期搬运请求次数":expected,
                     "实际搬运请求次数":counters["combined"].get("global_load_requests")}
            analysis=(f"{n} 个顺序面板，每 CTA 每面板 {grid['panel_bytes_per_cta']:,} B。完整路径中位数 "
                      f"{activity['combined']['median']:.3f} µs，其中经验配对差 combined − scaffold 为 "
                      f"{delta['combined - scaffold']['median']:.3f} µs。")
            if cache=="evicted":
                if corroborated:
                    analysis+=f"冷预处理增加 DRAM 读事务，5 次配对时钟的首 ready 增量均为正，中位数折合 {cold_diag['conditional_extra_us']:.3f} µs。"
                else:
                    analysis+="两种缓存预处理的时钟或 DRAM 计数未能独立辨识冷首到达增量，保留有符号测量。"
            rows.append({"case_id":f"panel-{grid['threads']}t-{grid['grid']}cta-{n}-{cache}","op":f"{n} 个面板 · "+("预读工作集" if cache=="pre_read" else "冲刷缓存"),
                         "dtype":"uint32","shapes":[],"analysis":analysis,
                         "actual":{"events":representative(modes["combined"]["invocations"]),"samples_us":times["combined"],"details":details},
                         "prediction":{"events":[],"predicted_us":None}})
    return rows, public


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",type=Path,default=Path("profiles/c550_operator_profile.json"))
    p.add_argument("--record-in-profile",action="store_true",help="store the two compact tables in the measured device profile")
    p.add_argument("--replica-prefix",help="prefix used for the second device, e.g. transient-98627-card3")
    p.add_argument("--replica-activity",type=Path,help="same second device's envelope capture")
    args=p.parse_args()
    raw_path=EVIDENCE/f"{CAL}-raw.json.gz"
    archive=EVIDENCE/f"{CAL}-compiler.tgz"
    activity_path=EVIDENCE/"reduction-envelope-98623-raw.json.gz"
    activity_compiler=EVIDENCE/"reduction-envelope-98623-compiler.tgz"
    older_path=EVIDENCE/"panel-primitives-93617-raw.json.gz"
    activity,raw,older=map(read_json,(activity_path,raw_path,older_path))
    hw=read_json(args.profile)
    if raw["uuid"]!=activity["uuid"] or raw["hardware"]!=hw["quota"]["arch_code"] or raw["profile_id"]!=hw["profile_id"]:
        raise ValueError("The two captures and target profile must identify the same hardware")
    verify_activity_archive(activity, activity_compiler)
    binaries=archive_hashes(archive)
    for kind,suffix in (("source","c550_transient_panels.cu"),("dll","transient-panels.so"),("target_ir","transient-panels.ll")):
        if not any(path.endswith(suffix) and digest==raw["compiled_sha256"][kind] for path,digest in binaries.items()):
            raise ValueError(f"Captured and archived {kind} differ")
    envelope_rows,envelope=score_activity(activity)
    panel_rows,panels=score_panels(raw,hw["quota"]["wave_size"])
    peer_files={}
    transfer={}
    if args.replica_prefix:
        replica=EVIDENCE/f"{args.replica_prefix}-raw.json.gz"
        replica_compiler=EVIDENCE/f"{args.replica_prefix}-compiler.tgz"
        other=read_json(replica)
        envelope_other=read_json(args.replica_activity)
        if other["uuid"]==raw["uuid"] or other["uuid"]!=envelope_other["uuid"] or other["hardware"]!=raw["hardware"]:
            raise ValueError("Cross-device comparison requires another device of the same architecture")
        target=archive_hashes(replica_compiler)
        if any(h not in target.values() for h in other["compiled_sha256"].values()):
            raise ValueError("Second device library, IR or source differs from its archive")
        peer_activity_compiler = args.replica_activity.with_name(
            args.replica_activity.name.removesuffix("-raw.json.gz") + "-compiler.tgz")
        verify_activity_archive(envelope_other, peer_activity_compiler)
        peer_files={"replica_raw":str(replica), "replica_compiler":str(replica_compiler),
                    "replica_activity":str(args.replica_activity),"replica_activity_compiler":str(peer_activity_compiler)}
        peer_a,pa=score_activity(envelope_other)
        peer_p,pp=score_panels(other,hw["quota"]["wave_size"])
        transfer["device_uuid"]=other["uuid"]
        transfer["same_source_sha256"]=other["compiled_sha256"]["source"]==raw["compiled_sha256"]["source"]
        transfer["clock_ticks_per_us"]=other["clock_ticks_per_us"]
        for kind,display,table,other_display,other_table,mode in (
                ("native_activity",envelope_rows,envelope,peer_a,pa,"empty"),
                ("panel_handoff",panel_rows,panels,peer_p,pp,"combined")):
            changes=[]
            for a,b,view,peer_view in zip(table,other_table,display,other_display,strict=True):
                if a["conditions"]!=b["conditions"]:
                    raise ValueError("Cross-device captures have different physical conditions")
                x,y=(p["activity_median_us"][mode] for p in (a,b))
                changes.append(abs(x-y))
                ref={"校准卡 (µs)":x,"复验卡 (µs)":y,"复验卡所有模式 (µs)":b["activity_median_us"]}
                if kind=="panel_handoff":
                    cd=peer_view["actual"]["details"]["冷首面板对照"]
                    ref["同一控制的冷减热净事务变化"]=cd["net_dram_read_transactions"]
                    ref["复验卡冲刷减预读的首次ready增量 (µs)"]=b["evicted_minus_pre_read_first_ready_us"]
                    ref["完整路径预期与实测读取"]=[peer_view["actual"]["details"][s] for s in ("预期搬运请求次数","实际搬运请求次数")]
                view["actual"]["details"]["另一张 C550 同协议复验"]=ref
            transfer[kind]={"cases":len(changes),"same_median":sum(d==0 for d in changes),
                            "absolute_median_differences_us":dist(changes),
                            "mean_absolute_difference_us":sum(changes)/len(changes)}
    common={"schema_version":1,"tier":"S1","device":raw["device"],"uuid":raw["uuid"],"arch":raw["hardware"],
            "profile_software_stack":raw["identity"],"observed_compiler":raw["actual_compiler"],
            "units":{"activity_median_us":"device activity microseconds","paired_delta_us":"paired device activity microseconds",
                     "first_ready_ticks":"same-wave hardware clock ticks"},"clock_ticks_per_us":raw["clock_ticks_per_us"],
            "raw_sources":[{"path":str(path),"sha256":fingerprint(path.read_bytes())} for path in (activity_path,raw_path)],
            "pricing":"One measured total OR its measured increment relative to an already priced matched control. Never sum a total with its enclosed children. Unmeasured conditions are left as such."}
    tables={**common, "tables":{"native_activity":envelope,"panel_handoff":panels}, "replica_validation":transfer}
    path=EVIDENCE/f"{CAL}-tables.json"
    write_json(path,tables)
    if args.record_in_profile:
        hw.setdefault("supplement",{})["transient_probes"]=tables
        write_json(args.profile,hw)
    write_json(Path("build/operator_rounds")/f"{CAL}.json",{
        "round_id":CAL,"device":raw["device"],"uuid":raw["uuid"],"captured_at":raw["started_at"],
        "description":"短循环硬件微探针：空核、单写和有限面板的搬运、同步与消费",
        "notes":"两个表均为独立硬件观测。1/2/4/8 只改变顺序面板数，单面板每 lane 搬运16 B，消费一项跨 wave 的共享 u32（单 wave 时取相邻 lane）。"
                "每组普通内核交错测9次，打点核另跑5次，PMU 分事件另跑3次。历史空核表每组17次；原长循环探针的斜率单列。",
        "raw":str(raw_path),"compiler":str(archive),"activity_raw":str(activity_path),"activity_compiler":str(activity_compiler),
        "table_contract":str(path),"previous_long_loop_raw":str(older_path), "previous_long_loop_clock_ticks_per_us":older["clock_ticks_per_us"],
        **peer_files, "cross_device_validation":transfer, "cases":envelope_rows+panel_rows})


if __name__=="__main__":
    main()
