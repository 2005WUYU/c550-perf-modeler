"""Compare saved K64/K128 choices and their optional packed tails on the same inputs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from score_k64_attribution import target_functions
from score_operator_choices import timeline


def score(evidence):
    rawfile=evidence/"k128-replay-98213-raw.json.gz"
    archive=evidence/"k128-replay-98213-compiler.tgz"
    plans_file=evidence/"k128-replay-98213-plans.json"
    with gzip.open(rawfile) as f:raw=json.load(f)
    plans=json.loads(plans_file.read_bytes())
    assert hashlib.sha256(plans_file.read_bytes()).hexdigest()==raw["plans_sha256"]
    ir=target_functions(archive,"native-panel.ll","native-panel.so",raw["compiler"]["binary_sha256"])
    plan_map={c["case_id"]:c["implementations"] for c in plans["cases"]}
    rows=[];summaries=[]
    for case in raw["cases"]:
        cid=case["case_id"];group={};contract=case["contract"]
        for name,impl in case["implementations"].items():
            inv=impl["invocations"];times=[sum(e["duration_us"] for e in launch) for launch in inv]
            center=median(times); idx=min(range(len(times)),key=lambda i:abs(times[i]-center))
            actual={"events":inv[idx],"samples_us":times,"details":{"counters":impl["pmu"]["sdk_counts"],"vs_cpu":impl["vs_cpu"]}}
            if name=="eager":
                prediction={"predicted_us":None,"events":[],"policy":{"scope":"同场 PyTorch eager"}}
                analysis=f"同场 eager 各核用时之和中位数 {center:.3f} µs。"
                group[name]={"measured_us":center,"samples":times}
            else:
                cfg=tuple(impl["configuration"]);plan=plan_map[cid][name]
                assert plan["configuration"]==list(cfg)
                assert [e["details"]["grid"][0] for e in inv[idx]]==[plan["stage_ctas"][0]]
                target=ir[cfg]
                precision={k:impl[k] for k in ("vs_eager","vs_cpu","vs_fp64_with_intermediate_rounding")}
                viable=all(v["allclose"] and v["matches_contract"] for v in precision.values())
                predicted=plan["device_body_us"];padded=bool(cfg[-1])
                prediction=timeline(plan)
                if padded:prediction["policy"]["代码生成"]="以同 tile 的理论核体为参照。整向量清零没有独立的时间参数。"
                actual["details"].update(configuration=cfg,compiler=target,precision=precision)
                group[name]={"tile":cfg[:3],"measured_us":center,"predicted_us":predicted,
                             "precision":viable,"samples":times,"registers":inv[idx][0]["details"]["registers per thread"],
                             "rounded_fp64":precision["vs_fp64_with_intermediate_rounding"],
                             "shared_bytes":inv[idx][0]["details"]["shared memory"],
                             "instructions":impl["pmu"]["sdk_counts"]["inst_executed"],
                             "global_load":impl["pmu"]["sdk_counts"]["global_load_requests"]}
                analysis=(f"同场 {cfg[0]}×{cfg[1]}×{cfg[2]}，{'整向量清零' if padded else '原有尾处理'}，"
                          f"理论候选核体 {predicted:.3f} µs，实测 {center:.3f} µs。"
                          f"与分步舍入的 FP64 参考相比，最大绝对误差 {group[name]['rounded_fp64']['max_abs_error']:.5g}，"
                          f"逐位不同 {group[name]['rounded_fp64']['differing_elements']} 个元素，"
                          f"{'满足声明精度' if viable else '超出容差，该成绩仅用于错误诊断'}。")
            rows.append({"case_id":cid+"-"+name,"op":contract["op"]+" / "+name,"contract":contract,
                "dtype":"bf16","shapes":[v["shape"] for v in contract["inputs"].values()],
                "actual":actual,"prediction":prediction,"analysis":analysis})
        pairs={}
        for lhs,rhs in (("selected","previous"),("selected_packed_zero","previous_packed_zero"),
                        ("previous_packed_zero","previous"),("selected_packed_zero","selected")):
            diff=[round(a-b,3) for a,b in zip(group[lhs]["samples"],group[rhs]["samples"])]
            pairs[lhs+" minus "+rhs]=dict(median=median(diff),samples=diff,slower_tied_faster=[sum(v>0 for v in diff),diff.count(0),sum(v<0 for v in diff)])
        best=min((n for n in group if n!="eager" and group[n]["precision"]),key=lambda n:group[n]["measured_us"])
        summaries.append(dict(case_id=cid,implementations=group,paired_deltas_us=pairs,fastest_valid_native=best))
    caption="；".join(f"{s['case_id'][3:]} 最快正确 K64 为 {s['implementations'][s['fastest_valid_native']]['measured_us']:.3f} µs，"
                      f"同批 eager 为 {s['implementations']['eager']['measured_us']:.3f} µs" for s in summaries)
    return {"round_id":"k128-replay-98213","captured_at":raw["captured_at"],"device":raw["device"],"uuid":raw["uuid"],
        "planned_at":plans["created_at"],"source":str(rawfile),"compiler":str(archive),"plans":str(plans_file),
        "description":f"两组历史投影的初版 K128 均超出精度容差，两种清零写法均复现错误。{caption}。",
        "notes":["每种源码同场轮换 15 次，所有原生候选使用相同输入和预分配输出，独立三次 PMU 重放。按源码 BF16 舍入和容差检查。",
                 "模型预测均来自测量前保存的具体实现计划。逻辑资源预测与可选 packed_zero 的实际编译均列示，单项清零的代价未被拟合成时间参数。"],
        "comparisons":summaries,"cases":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,default=Path("build/operator_evidence"))
    p.add_argument("--out",type=Path,default=Path("build/operator_rounds/k128-replay-98213.json"))
    a=p.parse_args();r=score(a.evidence);a.out.write_text(json.dumps(r,indent=2,ensure_ascii=False)+"\n")
