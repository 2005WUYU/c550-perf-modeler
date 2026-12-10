"""Endpoint/held-out scoring for producer windows and register/shared MMA operand service."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import tarfile

from score_panel_clocks import kernel_events, nearest_event


def compiled(archive, library, llvm_name, expected):
    with tarfile.open(archive) as src:
        if hashlib.sha256(src.extractfile(library).read()).hexdigest()!=expected:
            raise ValueError("Profiled and compiled binaries differ")
        ir=src.extractfile(llvm_name).read().decode()
    kernels={}
    for sym,body in re.findall(r"^define [^\n]*metaxgpu_kernel void @([^ (]+)[^\n]*\{\n(.*?)^\}",ir,re.M|re.S):
        args=tuple(map(int,re.findall(r"L[ib](\d+)E",sym)))
        calls=Counter(re.findall(r"call[^\n]*?@(llvm\.mxc\.(?:ldg[^ (]*|barrier|arrive|mma[^ (]*))\(",body))
        for memop in ("load volatile","store volatile"):
            calls[memop]=len(re.findall(r"\b"+memop,body))
        kernels[args]={"symbol":sym,"sites":dict(calls)}
    return kernels


def fit(values, low, check, high):
    step=(values[high]-values[low])/(high-low)
    held=values[low]+(check-low)*step
    return {"endpoint_us":[values[low],values[high]], "slope_ns":1000*step,"heldout_observed_us":values[check],
            "heldout_predicted_us":held,"heldout_pred_minus_actual_us":held-values[check]}


def score(evidence, typ):
    bsm=typ=="bsm-windows"
    key=typ+"-98213"
    raw_path=evidence/(key+"-raw.json.gz")
    compiler=evidence/(key+"-compiler.tgz")
    raw=json.load(gzip.open(raw_path))
    basename="bsm-windows" if bsm else "mma-probe"
    kernels=compiled(compiler,basename+".so",basename+".ll",raw["binary_sha"])
    paths=("waits_only","serial","paired") if bsm else ("reg_mma","lds_mma","lds_only")
    contrasts=(("serial","waits_only"),("paired","waits_only"),("serial","paired")) if bsm else (("lds_mma","reg_mma"),)
    lo,hold,hi=(16,60,104) if bsm else (17,61,109)
    rows=[];table=[]
    for case in sorted(raw["cases"],key=lambda g:(g["grid"],g["threads"],g.get("owners",0),g["width"],g.get("xor",False))):
        fields={k:v for k,v in case.items() if k!="invocations"}
        cls=f"{case['grid']}cta-{case['threads']//64}waves-k{case['width']}"
        if not bsm:cls+=f"-{case['owners']}owners-xor{int(case['xor'])}"
        values={}; traces={}
        for path in paths:
            traces[path]={t:kernel_events(case["invocations"][f"{path}/{t}"]) for t in (lo,hold,hi)}
            values[path]={t:median(e["duration_us"] for e in events) for t,events in traces[path].items()}
        deltas={f"{lhs}-{rhs}":fit({t:values[lhs][t]-values[rhs][t] for t in (lo,hold,hi)},lo,hold,hi)
                for lhs,rhs in contrasts}
        models={p:fit(values[p],lo,hold,hi) for p in paths}
        table.append({"configuration":fields,"paths":models,"contrasts":deltas})
        for idx,path in enumerate(paths):
            m=models[path]; seen=traces[path][hold]; act=nearest_event(seen)
            args=(case["threads"],case["width"],idx) if bsm else ((idx,case["width"],int(case["xor"])) if idx else (0,32,0))
            details={"设备配置":fields, "目标 LLVM":kernels[args], "各步数原始整核时长 µs":{
                t:[e["duration_us"] for e in events] for t,events in traces[path].items()},
                     "按同配置配对端点的差分":deltas}
            rows.append({"case_id":f"{cls}-{path}","op":f"{path} / {cls} / 留出 {hold} 步","dtype":"bf16","shapes":[],
                         "actual":{"events":[act],"samples_us":[e["duration_us"] for e in seen],"details":details},
                         "prediction":{"predicted_us":m["heldout_predicted_us"],"events":[{"name":f"端点插值 {hold} 步",
                                       "start_us":0,"duration_us":m["heldout_predicted_us"]}],"policy":m},
                         "analysis":f"每步端点斜率 {m['slope_ns']:.2f} ns。独立 {hold} 步的主核预测 {m['heldout_predicted_us']:.3f} µs，测得 {m['heldout_observed_us']:.3f} µs。"})
    notes=(["resident 源矩阵 32 和 16 行，两块连续 K 面板读相同全局地址，写相同共享槽。两块都发起后等待与逐块等待的屏障总数相同。1 CTA 最多 8 波，104 CTA 使用全芯片。存储 16 个 K 面板的地址循环复用。",
            "waits_only 仅保留同步路径和最终输出，serial 每个面板用一次全波 arrive 与 CTA 屏障；paired 先发两块，再保留两次 arrive 与 CTA 屏障。最终校验两个共享槽。"] if bsm else
           ["同一运行时 BF16 常数填充寄存器与共享内存，MMA 一步将 16 加到每个活跃 lane 的累加值，程序逐 lane 校验全部输出。各路径共享一次初始化后开始主循环。",
            "lds_mma 每次读两份 64 位共享操作数再做一条 FP32 累加 MMA；reg_mma 使用寄存器，lds_only 保留两条 volatile 共享读。静态路径按 native operand 的 16×16 分片 lane 映射指定。"])
    return {"round_id":key,"device":raw["device"],"uuid":raw["uuid"],"captured_at":raw["captured_at"],"source":str(raw_path),
            "compiler":str(compiler),"endpoints":[lo,hi],"holdout":hold,
            "description":("独立 BSM 面板。在同样两次等待和地址下改变在途面板数，测试三种行跨度及 CTA 波数。" if bsm else
                           "独立 BF16 MMA 依赖链与共享片段读取。对比相同 lane 映射上的寄存器 MMA、共享 MMA 与纯共享读。"),
            "notes":notes,"rates":table,"cases":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial",choices=("bsm-windows","mma-operand"))
    p.add_argument("--evidence",type=Path,default=Path("build/operator_evidence"))
    p.add_argument("--rounds",type=Path,default=Path("build/operator_rounds"))
    args=p.parse_args()
    result=score(args.evidence,args.trial)
    (args.rounds/(result["round_id"]+".json")).write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
