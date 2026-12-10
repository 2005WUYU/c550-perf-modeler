"""Score two independent, numerically legal K64 lowering changes in a matched factorial."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from c550_k64_lowering import NAMES
from score_k64_attribution import target_functions
from score_panel_clocks import kernel_events, nearest_event


def score(evidence):
    rawfile=evidence/'k64-lowering-98213-raw.json.gz'; comp=evidence/'k64-lowering-98213-compiler.tgz'
    raw=json.load(gzip.open(rawfile))
    targets=target_functions(comp,"k64-lowering.ll","k64-lowering.so",raw["control_binary"])
    orig=target_functions(evidence/'epilogue-lsu-81947-compiler.tgz',"native-panel.ll","native-panel.so",raw["original_binary"])
    isa_path=next(iter(sorted(evidence.glob('k64-lowering-98213*isa.json.gz'))),None)
    isa=json.load(gzip.open(isa_path)) if isa_path else None
    cfg=tuple(raw["configuration"]);table={};cases=[]
    new_names={"original":"原归档二进制","archived_order":"原源码重编","fixed_group":"仅简化单组 CTA 编号",
               "packed_zero":"仅将无效对齐向量整块清零","both":"同时简化编号、整向量清零"}
    for name in ("original",*NAMES):
        if name=="original":
            target=next(v for k,v in orig.items() if k[:len(cfg)]==cfg and not any(k[len(cfg):]))
        else:
            i=NAMES.index(name); target=targets[(*cfg,0,0,int(i in (1,3)),int(i in (2,3)))]
            if isa:
                inf=isa["functions"][target["symbol"]]
                assert isa["library_sha256"]==raw["control_binary"] and inf["matching_bytes"]
                target.update(mnemonics=inf["mnemonics"],machine_bytes=inf["symbol_bytes"])
        ev=kernel_events(raw["invocations"][name]);rep=nearest_event(ev);times=[e["duration_us"] for e in ev]
        pmu=raw["pmu"][name]["sdk_counts"]
        table[name]={"median_us":median(times),"samples":times,"registers":rep["details"]["registers per thread"],
                     "instructions":pmu["inst_executed"],"global_load":pmu["global_load_requests"],
                     "global_store":pmu["global_store_requests"],"target":target}
        cases.append({"case_id":name,"op":new_names[name],"dtype":"bf16","shapes":[[cfg[9],cfg[11]],[cfg[10],cfg[11]],[cfg[10]]],
                      "actual":{"events":[rep],"samples_us":times,"details":{"counters":pmu,"precision":raw["checks"][name],
                      "source":target,"configuration":cfg,"device_addresses":raw["operand_pointers"]}},
                      "analysis":f"{new_names[name]}。15 次中位 {median(times):.3f} µs，实测 {pmu['inst_executed']:,} 条指令。"
                                 f"和归档核逐元素一致，FP64 舍入参考最大绝对差为 {raw['checks'][name]['max_abs_to_gold']}。",
                      "prediction":{"predicted_us":None,"events":[],"policy":{"scope":"相同分块、数值相同的降级对照"}}})
    effects={}
    for a,b in (("archived_order","fixed_group"),("archived_order","packed_zero"),("fixed_group","both"),("packed_zero","both"),
                ("archived_order","both"),("original","both")):
        d=[round(x-y,3) for x,y in zip(table[b]["samples"],table[a]["samples"])]
        effects[b+" minus "+a]={"paired_median_us":round(median(d),3),"paired_deltas_us":d}
    return {"round_id":"k64-lowering-98213","captured_at":raw["captured_at"],"device":raw["device"],"uuid":raw["uuid"],
        "source":str(rawfile),"compiler":str(comp),"exact_isa":str(isa_path) if isa else None,
        "description":f"同一逐通道 BF16 K64 主核，数值和发射网格固定。原二进制 {table['original']['median_us']:.3f} µs，"
                      f"仅简化 CTA 编号 {table['fixed_group']['median_us']:.3f}、仅向量清零 {table['packed_zero']['median_us']:.3f}，"
                      f"两者合并 {table['both']['median_us']:.3f} µs。",
        "notes":["当全部 M 块落在同一个行组时，可由块编号直接取余和除常数得到二维块坐标。",
                 "当 K 是 8 个 BF16 的倍数时，每个 16 B 输入向量要么全部合法、要么全部越界。无效输入通过一次 16 B 共享写清零，非对齐 K 仍走原逐元素逻辑。",
                 "所有实现使用同一输入、输出和完整数学运算。实际时长来自 15 次交错 Kineto，计数器来自三次独立硬件重放；数值同时与旧二进制及舍入 FP64 对照。"],
        "implementations":table, "paired_effects":effects, "cases":cases}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,default=Path('build/operator_evidence'))
    p.add_argument("--out",type=Path,default=Path('build/operator_rounds/k64-lowering-98213.json'))
    args=p.parse_args();args.out.write_text(json.dumps(score(args.evidence),indent=2,ensure_ascii=False)+"\n")
