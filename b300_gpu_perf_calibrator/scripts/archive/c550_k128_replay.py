"""Realize the K64 and independently reselected K128 projections together with optional packed tails."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

from c550_k64_lowering import lower_source


def make_plan(evidence):
    from replay_bsm_handoff import native_signature, price
    from source_operator_round import ROOT, read_json
    from perf_modeler.schemas.profile_schema import HardwareProfile
    from perf_modeler.schemas.types import ExecutionMode
    from perf_modeler.extractor import extract_kernel_spec
    from perf_modeler.extractor.source_reader import read_tensor_function
    from perf_modeler.operator_entry import _apply_precision
    old=read_json(evidence/'bsm-handoff-replay-81947-forecast.json')
    new=read_json(evidence/'k64-independent-98213-replay.json')
    manifest=read_json(evidence/'epilogue-81947-manifest.json')
    profile=HardwareProfile.load_json(str(ROOT/'profiles/c550_operator_profile.json'))
    cases=[]
    for contract, before, after in zip(manifest["cases"],old["cases"],new["cases"]):
        spec=extract_kernel_spec(read_tensor_function(contract["code"]),contract["inputs"],execution_mode=ExecutionMode.STREAM_AMORTIZED)
        _apply_precision(spec.numerical_contract,contract["precision"])
        impls={}
        for version,entry in (("previous",before),("selected",after)):
            strategy=entry["report"]["selected"]["strategy"]
            current=price(spec,profile,strategy)
            config=native_signature(contract,strategy)
            for packed in (False,True):
                name=version+("_packed_zero" if packed else "")
                impls[name]={"strategy":strategy,"configuration":[*config,0,0,0,int(packed)],
                             "device_body_us":current["device_body_us"],"predicted_us":current["predicted_us"],
                             "body_scope":current["body_scope"],"stage_ctas":current["stage_ctas"],"stages":current["stages"],
                             "historical_body_us":entry["report"]["device_body_us"],"packed_zero":packed}
        cases.append({"case_id":contract["case_id"],"implementations":impls})
    return {"created_at":datetime.now(timezone.utc).isoformat(),"cases":cases,
            "prediction_scope":"Projected analytical candidate; packed zero is a separate legal lowering control."}


def capture(args):
    import torch
    import c550_native_panel as native
    from c550_native_epilogues import run_case
    plans=json.loads(args.plans.read_bytes());manifest=json.loads(args.manifest.read_bytes())
    with tarfile.open(args.archive) as lib:
        src=lib.extractfile("scripts/operator_native_panel.cu").read().decode()
    native.SOURCE=Path("k128-panel.cu").resolve()
    native.SOURCE.write_text(lower_source(src)+'\n#include "native_panel_bindings.inc"\n')
    configurations=[]; groups=[]
    for case in plans["cases"]:
        variants={}
        for name,plan in case["implementations"].items():
            cfg=tuple(plan["configuration"])
            variants[name]=(len(configurations),None,cfg,plan)
            configurations.append(cfg)
        groups.append(variants)
    library,compiler=native.compile_library(configurations)
    torch.cuda.set_device(0);torch.set_num_threads(1)
    prop=torch.cuda.get_device_properties(0)
    flush=torch.empty(32*1024**2,dtype=torch.uint8,device="cuda")
    # Same old run_case entry: prepared tensors, preallocated native output, source precision, FP64 oracle and counters.
    results=[run_case(library,case,variants,manifest["seed"]+i,flush,15)
             for i,(case,variants) in enumerate(zip(manifest["cases"],groups))]
    data=dict(device=prop.name,uuid=str(prop.uuid),captured_at=datetime.now(timezone.utc).isoformat(),compiler=compiler,
              plans_sha256=hashlib.sha256(args.plans.read_bytes()).hexdigest(),cases=results)
    with gzip.open(args.output,"wt") as f:json.dump(data,f,separators=(",",":"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);cmd=p.add_subparsers(dest="command",required=True)
    make=cmd.add_parser("plan");make.add_argument("--evidence",type=Path,default=Path("build/operator_evidence"))
    run=cmd.add_parser("capture")
    for key in ("archive","manifest","plans","output"):run.add_argument("--"+key,type=Path,required=True)
    opts=p.parse_args()
    if opts.command=="plan":
        (opts.evidence/"k128-replay-98213-plans.json").write_text(json.dumps(make_plan(opts.evidence),indent=2,ensure_ascii=False)+"\n")
    else:capture(opts)
