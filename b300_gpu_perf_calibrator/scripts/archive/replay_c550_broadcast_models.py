"""Score the old and revised eager model on physical broadcast kernels excluded from calibration."""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perf_modeler.c550_harness.operator_trace import extract_invocations
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile


def get_cases(directory, campaign):
    if campaign.startswith("random-"):
        seed=campaign.split("-")[1]
        raw=json.load(gzip.open(directory/f"raw{seed}.json.gz","rt"))
        for i,c in enumerate(raw["cases"]):
            if c.get("op") not in ("mul","mul_add"): continue
            op=c["op"]
            code="def f(a,b): return a*b" if op=="mul" else "def f(a,b,c): return a*b+c"
            inputs={k:{"shape":s,"dtype":c["dtype"]} for k,s in zip("abc",c["shapes"])}
            yield raw["device_uuid"],f"{i+1:02d}-{op}",code,inputs,c
    else:
        raw=json.load(gzip.open(directory/f"{campaign}-raw.json.gz","rt"))
        manifest=json.loads((directory/f"{campaign}-manifest.json").read_text())
        contracts={c["case_id"]: c for c in manifest["cases"]}
        for c in raw["cases"]:
            contract=contracts[c["case_id"]]
            yield raw.get("device_uuid",raw.get("uuid")), c["case_id"], contract["code"],contract["inputs"],c


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    profile=HardwareProfile.load_json(str(ROOT/"profiles/c550_operator_profile.json"))
    old=replace(profile,supplement={k:v for k,v in profile.supplement.items() if k!="framework_torch_build"})
    rows=[]
    groups={}
    for campaign in ["random-2411","random-6187","random-99517","source-71129","source-79143"]:
        groups[campaign]=[]
        for uuid,name,code,inputs,c in get_cases(ROOT/"build/operator_evidence",campaign):
            marks=c["markers"]["eager"] if isinstance(c["markers"],dict) else c["markers"]
            spans=list(extract_invocations(c["trace_events"],marks).values())
            observed=[[e for e in es if "elementwise_kernel_2_2_broadcast" in e["name"]] for es in spans]
            if not observed[0]: continue
            pre=evaluate_source(code,inputs,profile=old)["eager_reference"]["stages"]
            revised=evaluate_source(code,inputs,profile=profile)["eager_reference"]["stages"]
            prior={s["stage_id"]:s for s in pre}
            broadcasts=[s for s in revised if s["framework_dispatch"]]
            if len(observed[0])!=len(broadcasts):
                raise ValueError(f"Stage count mismatch in {campaign}/{name}")
            for i,stage in enumerate(broadcasts):
                e=observed[0][i]
                ds=stage["framework_dispatch"]
                signature=f"{ds['kernel']}<512, {ds['vector_elements']},"
                for es in observed:
                    p=es[i]
                    assert ds["grid"]==p["details"]["grid"] and ds["block"]==p["details"]["block"] and signature in p["name"]
                samples=[es[i]["duration_us"] for es in observed]
                actual=median(samples)
                prev=prior[stage["stage_id"]]
                a=round(prev["stage_total_us"]-prev["launch_sync_us"],3)
                b=round(stage["stage_total_us"]-stage["launch_sync_us"],3)
                data={"旧模型核体 µs":a,"修订模型核体 µs":b,"实测核体中位数 µs":actual,"校准卡与留出卡取自各自原始记录":uuid}
                groups[campaign].append((actual,a,b))
                ev=min((es[i] for es in observed),key=lambda v:abs(v["duration_us"]-actual))
                physical={**ev,"start_us":0.0}
                rows.append(dict(case_id=f"{campaign}-{name}-{stage['stage_id']}",op=f"{campaign} / {stage['stage_name']}",
                                 shapes=[v["shape"] for v in inputs.values()],dtype=next(iter(inputs.values()))["dtype"],
                                 actual=dict(events=[physical],samples_us=samples,details=data),
                                 prediction=dict(predicted_us=b,events=[{"name":ds["kernel"],"start_us":0,"duration_us":b}],policy=ds)))
    summary={g:{"count":len(v),"before_mape_pct":round(100*sum(abs(a/x-1) for x,a,b in v)/len(v),2),
                "after_mape_pct":round(100*sum(abs(b/x-1) for x,a,b in v)/len(v),2)}
             for g,v in groups.items() if v}
    result={"round_id":"broadcast-eager-replay","device":"C550","description":"同一套代码仅切换 eager 派发与独立微探针校准，对历史与新采集逐核回放。每组按原 trace 内核中位数算绝对百分比误差。",
            "notes":["旧模型与修订模型共用相同硬件与其他算法项。各轮均为事后重算，按原始轮次单独汇总。"],
            "campaigns":summary,"cases":rows}
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    main()
