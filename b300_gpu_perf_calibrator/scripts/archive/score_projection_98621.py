"""Compare whole-graph and isolated projection strategies with library, native and compiler evidence."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
from math import ceil
from pathlib import Path
import re
from statistics import median

from score_k64_attribution import target_functions

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "build/operator_evidence"


def read(path):
    with gzip.open(path) if path.suffix == ".gz" else path.open() as f:
        return json.load(f)


def resource_floor(b,m,n,k,event,profile):
    symbol = re.search(r"gemm_[nt]+_(\d+)x(\d+)x(\d+)_",event["name"])
    if not symbol:
        return {}
    first,second,depth=map(int,symbol.groups())
    grid=event["details"]["grid"]
    # The final projection flattens its leading dimensions. On different sizes
    # mcBLAS may map its M/N coordinates in the opposite order, or in two views.
    cand=[]
    for tm,tn in ((first,second),(second,first)):
        if ceil(b*m/tm)*ceil(n/tn)==grid[0]*grid[1]*grid[2]:
            cand.append((tm,tn))
    peak=profile["compute"]["units"]["mma_bf16"]["peak_rate_tops_burst"]
    cu=profile["quota"]["cu_count"]
    work=2*b*m*n*k
    chip=work / (peak*1e6)
    return {"logical_flops":work,"peak_tflop_s":peak,"chip_compute_floor_us":chip,
            "tile_from_symbol":[first,second,depth],"grid":grid,
            "matching_output_tile_mn":cand,
            "one_full_tile_compute_floor_us":min((2*min(tm,b*m)*min(tn,n)*k*cu/(peak*1e6) for tm,tn in cand),default=None),
            "scope":"Geometry-conditional occupancy and compute bounds only. No inferred vendor LDS schedule or software pipeline time."}


def duration(stage):
    return round(stage["stage_total_us"]-stage["launch_sync_us"],3) if stage and "stage_total_us" in stage else None


def score():
    final=read(EVIDENCE/"projection-98621-matrix-input-replay.json")["results"]
    first=read(EVIDENCE/"projection-98621-fragment-only.json")["results"]
    control=read(EVIDENCE/"projection-98621-graphed-and-isolated.json")
    profile=read(ROOT/"profiles/c550_operator_profile.json")
    precision_file=EVIDENCE/"projection-98621-precision.json.gz"
    precision=read(precision_file)
    rows=[]; groups={}; archives={}
    for prefix in ("projection-98621","projection-reselected-98621","projection-final-98621"):
        raw=EVIDENCE/(prefix+"-raw.json.gz")
        if not raw.exists():continue
        compiler=EVIDENCE/(prefix+"-compiler.tgz")
        isa_path=EVIDENCE/(prefix+"-isa.json.gz"); fixup_path=EVIDENCE/(prefix+"-relocations.json")
        data=read(raw);sha=data["compiler"]["binary_sha256"]
        targets=target_functions(compiler,"native-panel.ll","native-panel.so",sha)
        isa=read(isa_path)["functions"] if isa_path.exists() else {}
        verified=read(fixup_path)["functions"] if fixup_path.exists() else {}
        archives[prefix]={"raw":str(raw.relative_to(ROOT)),"compiler":str(compiler.relative_to(ROOT)),
                          "isa":str(isa_path.relative_to(ROOT)) if isa else None,
                          "linked_verification":str(fixup_path.relative_to(ROOT)) if verified else None,
                          "captured_at":data["captured_at"],"binary_sha256":sha}
        for case in data["cases"]:
            tag=case["tag"];b,m,n,k=case["shape"];results={}
            phase=prefix.replace("-98621","")
            for name,impl in case["implementations"].items():
                inv=impl["invocations"]
                sums=[round(sum(e["duration_us"] for e in l),3) for l in inv]
                center=median(sums)
                events=min(inv,key=lambda l:abs(sum(e["duration_us"] for e in l)-center))
                ctr=impl["pmu"]["sdk_counts"]
                checks=impl["precision"]
                ok=all(p["allclose"] and p["matches_contract"] for p in checks.values())
                details={"precision":checks,"counters":ctr,"input_strides":case["strides"]}
                cfg=impl["configuration"]
                record={"median_us":center,"source_precision":ok,"global_reads":ctr["global_load_requests"],
                        "instructions":ctr["inst_executed"],"grid":events[0]["details"]["grid"],
                        "registers":events[0]["details"]["registers per thread"],"shared":events[0]["details"]["shared memory"]}
                if cfg:
                    target=targets[tuple(cfg)]
                    symbol=target["symbol"];machine=isa.get(symbol)
                    if machine:
                        complete=machine["matching_bytes"] or verified.get(symbol,{}).get("matches_after_linking",False)
                        target["machine_bytes_match"]=complete
                        if complete:
                            target["machine_instruction_sites"]={op:v for op,v in machine["mnemonics"].items()
                                                               if op.startswith(("mma","lds","ldg","barrier","arrive","snop","bra","stl","ldl"))}
                    details.update(compiler=target,native_configuration=cfg)
                    record["llvm_sites"]=target["llvm_sites"]
                    record["machine_bytes_match"]=target.get("machine_bytes_match")
                    record["machine_lds_sites"]=sum(v for op,v in target.get("machine_instruction_sites",{}).items()
                                                     if op.startswith("lds_"))
                    mode=name.rsplit("_",1)[0]
                    layout={"full":"full","single":"rank3","flat":"rank2","rank3":"rank3","rank2":"rank2","final_full":"full"}[mode]
                    report=final[tag+"_"+layout]
                    if phase=="projection" and name.endswith("_reuse"):
                        stage=first[tag+"_"+layout]["fixed"]
                        scope="仅改变寄存器操作数复用的历史中间版本；该几何的共享面板修订另列"
                    elif phase=="projection":
                        stage=report["old"]
                        scope="原始事前模型对应原始候选"
                    elif phase=="projection-reselected":
                        stage=first[tag+"_"+layout]["new"]
                        scope="仅片段复用修订后的重选几何，已在采集前保存"
                    else:
                        stage=report["new"];scope="补全落盘矩阵面板之后的公开候选"
                    body=duration(stage)
                    pred={"predicted_us":body,"events":[{"name":"候选整核","start_us":0,"duration_us":body,
                                                         "details":{"matrix_loop":stage["matrix_loop"]}}] if body else [],
                          "policy":{"范围":scope,"分块":cfg[:3],"线程":cfg[3]}}
                    record["predicted_us"]=body
                    analysis=f"原生 {cfg[0]}×{cfg[1]}×{cfg[2]}，{cfg[3]} 线程，测得 {center:.3f} µs。"
                else:
                    floor=resource_floor(b,m,n,k,events[0],profile)
                    details["conditional_resource_bounds"]=floor;record["resource_bounds"]=floor
                    pred={"predicted_us":None,"events":[],"policy":{"范围":"物理库实现，仅已知几何有条件资源下界"}}
                    analysis=f"实测库调用设备核体 {center:.3f} µs。"
                text = ("满足默认 BF16 容差。" if ok else
                        "完整输出相对原始 F.linear 超过默认 BF16 容差，单列诊断时间。")
                rows.append({"case_id":phase+"-"+tag+"-"+name,"op":tag+" / "+name,"dtype":"bf16",
                             "shapes":[[b,m,k],[n,k]],"prediction":pred,
                             "actual":{"events":events,"samples_us":sums,"details":details},
                             "analysis":analysis+text+f"全局读 {ctr['global_load_requests']:,} 次，执行指令 {ctr['inst_executed']:,} 条。"})
                results[name]=record
            groups[tag+"_"+phase]=results
    summary={k:{"original_us":duration(v["old"]),"fragment_reuse_only_us":duration(first[k]["fixed"]),
                "physical_inputs_same_strategy_us":duration(v["fixed"]),
                "feasible_fixed":v["fixed"].get("feasible",True),"fixed_rejection":v["fixed"].get("detail"),
                "reselected_us":duration(v["new"]),"reselected_grid":v["new"]["grid_blocks"],
                "new_matrix_loop":v["new"]["matrix_loop"]} for k,v in final.items()}
    prior=groups["user_projection"];larger=groups.get("user_projection-final",{}).get("final_full_reuse")
    final_measure=f"；最终重选实作 {larger['median_us']:.3f} µs" if larger else ""
    return {"round_id":"projection-98621","captured_at":datetime.now(timezone.utc).isoformat(),
            "device":data["device"],"uuid":data["uuid"],"source":archives["projection-98621"]["raw"],
            "description":f"MLA 输出投影库核 {prior['torch_linear']['median_us']:.3f} µs。原公开估计 238.213 µs，"
                          f"修正同 wave 的操作数复用及上一阶段输出的面板资源后，整图重新选择 {summary['user_full']['reselected_us']:.3f} µs。"
                          f"原始手写核与重排 K 循环的核分别为 {prior['full_original']['median_us']:.3f}/{prior['full_reuse']['median_us']:.3f} µs{final_measure}。",
            "notes":["用户形状、此前独立的小形状均来自历史场景。模型参数来自独立面板、MMA 与波前负载微基准。"
                     "首批、仅片段复用重选和最终完整图重选分别保存，模型值按对应修订和几何记录。",
                     "全输出逐项对 PyTorch，同批对37×73个位置用 FP64复核。大形状所有实现有871个元素与库逐位不同。"
                     "独立复查归档给出了其中每个点的CPU FP64；双方对正确舍入参考各有39个位置超默认容差。",
                     "机器指令只在全函数字节相同（含已验证重定位）时归入实际镜像。目标 LLVM 说明编译结构；静态站点与动态波前发射次数分别记录。",
                     "库的输出块、线程、网格和资源来自该次真实符号和 profiler。单 CTA 与全卡 BF16 算力下界不包含流水、访存、调度等待。"],
            "archives":archives,"strict_precision":{key:precision[key] for key in
                ("different","whole_output_elements","atol","rtol","native_vs_library","native_vs_rounded_fp64","library_vs_rounded_fp64")},
            "precision_source":str(precision_file.relative_to(ROOT)),
            "same_geometry_control":str((EVIDENCE/"projection-98621-graphed-and-isolated.json").relative_to(ROOT)),
            "geometry_control_data":{tag:{n:{"body_us":duration(d["stage"]),"weight_storage_elements":d["weight_storage_elements"],
                                              "weight_batch_stride":d["batch_stride_weight_elements"]} for n,d in v.items()}
                                     for tag,v in control.items()},
            "replay":summary,"results":groups,"cases":rows}


if __name__=="__main__":
    r=score();path=ROOT/"build/operator_rounds/projection-98621.json"
    path.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
    journal=EVIDENCE/"iteration-journal.json";prev=read(journal)
    journal.write_text(json.dumps({r["round_id"]:r["description"],**{k:v for k,v in prev.items() if k!=r["round_id"]}},
                                  ensure_ascii=False,indent=2)+"\n")
