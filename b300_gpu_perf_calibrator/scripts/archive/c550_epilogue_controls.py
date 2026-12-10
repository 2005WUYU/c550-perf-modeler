"""Compare epilogue placement, writer layout and channel access on one fixed GEMM."""
import argparse
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from c550_native_epilogues import OPERATIONS
from c550_native_panel import COUNTERS, compile_library, instantiation, launcher
from c550_source_candidates import quality, trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


# Both mapped shared handoffs emit volatile LDS operations and exactly two CTA
# barriers. Cooperative channel loads use another disjoint slice of the same buffer.
LAYOUTS = {"register": (0,0), "shared_owner": (1,1), "shared_linear": (1,2)}


def variants(case, plan):
    m,k = case["inputs"]["x"]["shape"]
    n = case["inputs"]["weight"]["shape"][0]
    strategy = plan["strategy"]
    tile = instantiation(strategy)[:8]
    pingpong = int(strategy["wave_role_mode"] == "pingpong_wave_group")
    operation = OPERATIONS[case["op"]]
    for layout, (handoff, mapping) in LAYOUTS.items():
        for form, op in (("identity", 0), ("operator", operation)):
            yield f"{layout}_{form}", tile + (op,m,n,k,handoff,pingpong,mapping,0)
        if operation == OPERATIONS["channel_projection"] and handoff:
            yield f"{layout}_channel_cooperative", tile + (operation,m,n,k,handoff,pingpong,mapping,1)


def tail_variants(case, plan):
    for name, cfg in variants(case, plan):
        if name in ("register_operator", "shared_linear_operator"):
            yield name, cfg + (0,)
            yield name + "_pruned", cfg + (1,)


def measure(case, configurations, lib, seed, flush, repeats, frozen, include_eager=False):
    g = torch.Generator().manual_seed(seed)
    cpu = {name: torch.randn(spec["shape"], generator=g).bfloat16() for name,spec in case["inputs"].items()}
    gpu = {name:tensor.cuda() for name,tensor in cpu.items()}
    x, w = gpu["x"], gpu["weight"]
    outputs = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
    base = (cpu["x"].double() @ cpu["weight"].double().T).bfloat16()
    if case["op"] == "scaled_projection":
        operated = (base.double() * .5).bfloat16()
    else:
        operated = (base.double() + cpu["channel"].double()).bfloat16()
    eager_base = x @ w.T
    eager_op = eager_base * .5 if case["op"] == "scaled_projection" else eager_base + gpu["channel"]
    rows, operations, equality = {}, {}, {}
    if include_eager:
        scope = {"torch": torch}
        exec(compile(case["code"], case["op"], "exec"), scope)
        source = scope[case["op"]]
        operations["eager"] = lambda: source(**gpu)
        rows["eager"] = {"vs_fp64_rounded": quality(operations["eager"]().cpu(), operated, case["precision"])}
    stream = torch.cuda.current_stream().cuda_stream
    for name, (index,cfg) in configurations.items():
        run = launcher(lib,index,x,w,outputs,stream,channel=gpu.get("channel") if cfg[8]==3 else None)
        outputs.fill_(float("nan"))
        run()
        observed = outputs.cpu()
        key = "operator" if cfg[8] else "identity"
        if key not in equality:
            equality[key] = observed.clone()
        rows[name] = {"configuration":cfg, "matches_same_gemm_bits":torch.equal(observed,equality[key]),
                      "vs_eager":quality(outputs, eager_op if cfg[8] else eager_base, case["precision"]),
                      "vs_fp64_rounded":quality(observed, operated if cfg[8] else base, case["precision"])}
        operations[name] = run
    markers, raw = trace_pair(operations,repeats)
    calls = extract_invocations(raw, [mark for marks in markers.values() for mark in marks])
    def cooldown():
        flush.fill_(1)
        torch.cuda.synchronize()
    for name, run in operations.items():
        rows[name]["invocations"] = [calls[mark] for mark in markers[name]]
        rows[name]["pmu"] = sample_pmu(torch, run, cooldown, 3, metrics=COUNTERS)
    return {"case_id":case["case_id"], "contract":case, "source_forecast":frozen, "implementations":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","plans","out"): p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--repeats", type=int, default=11)
    p.add_argument("--prune-empty-fragments", action="store_true",
                   help="Pair unchanged epilogues with and without skipping empty MMA fragments")
    p.add_argument("--include-eager", action="store_true",
                   help="Interleave the original PyTorch function in the same timing and PMU batch")
    args=p.parse_args()
    manifest=json.loads(args.manifest.read_bytes())
    plans=json.loads(args.plans.read_bytes())
    by_id={case["case_id"]:case["implementations"]["selected"] for case in plans["cases"]}
    all_config, per_case=[], {}
    generate = tail_variants if args.prune_empty_fragments else variants
    for case in manifest["cases"]:
        indexed={}
        for name,cfg in generate(case,by_id[case["case_id"]]):
            indexed[name]=len(all_config),cfg
            all_config.append(cfg)
        per_case[case["case_id"]]=indexed
    lib, compiler=compile_library(all_config)
    props=torch.cuda.get_device_properties(0)
    record={"device":props.name,"uuid":str(props.uuid),"torch":torch.__version__,"compiler":compiler,
            "captured_at":datetime.now(timezone.utc).isoformat(),"manifest_sha256":hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "plans_sha256":hashlib.sha256(args.plans.read_bytes()).hexdigest(),"cases":[]}
    flush=torch.empty(32 * 1024**2,dtype=torch.uint8,device="cuda")
    for i,case in enumerate(manifest["cases"]):
        record["cases"].append(measure(case, per_case[case["case_id"]], lib, manifest["seed"]+i,
                                       flush, args.repeats, by_id[case["case_id"]], args.include_eager))
        print(case["case_id"],flush=True)
    with gzip.open(args.out,"wt") as f: json.dump(record,f,separators=(",",":"))


if __name__=="__main__": main()
