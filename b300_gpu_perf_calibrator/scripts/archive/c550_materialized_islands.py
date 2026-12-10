"""Materialize two or three GEMMs on the same stream and realize each saved launch strategy."""
import argparse
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/"build/operator_evidence"
DIMS={"double_projection":[96,2048,128,1536],"triple_projection":[67,896,320,704,112]}


def source(dims):
    weights = [f"w{i}" for i in range(len(dims)-2)]
    return "def projection(x,"+",".join(weights)+"):\n"+"".join(f"    x=x@{w}.T\n" for w in weights)+"    return x\n"


def contract(dims):
    return {"x":{"shape":dims[:2],"dtype":"bf16"},**{f"w{i}":{"shape":[n,k],"dtype":"bf16","role":"weight"}
            for i,(k,n) in enumerate(zip(dims[1:],dims[2:]))}}


def generate():
    from unittest.mock import patch
    from perf_modeler.extractor.source_reader import read_tensor_function
    from perf_modeler.extractor import extract_kernel_spec
    from perf_modeler.core.engine import PerfModelingPlatform
    from perf_modeler.schemas.profile_schema import HardwareProfile
    from perf_modeler.schemas.types import ExecutionMode
    from dataclasses import asdict,replace
    profile=HardwareProfile.load_json(str(ROOT/"profiles/c550_operator_profile.json"))
    platform=PerfModelingPlatform(profile,price_independent_launches=True)
    cases=[]
    for title,dims in DIMS.items():
        fn=read_tensor_function(source(dims))
        spec=extract_kernel_spec(fn,contract(dims),execution_mode=ExecutionMode.STREAM_AMORTIZED)
        # Hold the actual buffer contract fixed for both arms: the driver writes every result.
        dag=next(d for d in spec.candidate_dags if d.is_framework_baseline)
        spec=replace(spec,candidate_dags=[dag])
        with patch("perf_modeler.core.engine.search_materialized_launches",return_value=[]):
            old=platform.evaluate_kernel(spec).optimal_strategy
        new=platform.evaluate_kernel(spec).optimal_strategy
        programs={}
        for label,report in (("shared",old),("independent",new)):
            plan=report.strategy
            kernels=[]
            for stage,k,n in zip(report.stage_breakdowns,dims[1:],dims[2:]):
                settings=plan.for_stage(stage.stage_id)
                tile=settings.tile_dict()
                m=dims[0]
                engine={"ldg_sts":0,"bsm_direct":1,"lsu_scalar_vec":2}[settings.movement_engine.value]
                cfg=[tile[f"M0_{m}"],tile[f"N1_{n}"],tile[f"K2_{k}"],settings.block_threads,
                     settings.pipeline_stages,settings.group_m,int(settings.swizzle_mode.value=="global_src_xor"),
                     engine,0,m,n,k,0,int(settings.wave_role_mode.value=="pingpong_wave_group"),0,0,0,1]
                if settings.split_k != 1:
                    raise ValueError("Saved plan requires a split reduction kernel")
                assert stage.device_kernel_launches==1
                kernels.append({"stage_id":stage.stage_id,"config":cfg,
                                "body_us":stage.stage_total_us-stage.launch_sync_us,"grid":stage.grid_blocks})
            programs[label]={"predicted_us":report.predicted_latency_us,"body_us":sum(o["body_us"] for o in kernels),
                             "kernels":kernels,"strategy":asdict(plan)}
        cases.append({"name":title,"dimensions":dims,"source":source(dims),"programs":programs})
    return {"created_at":datetime.now(timezone.utc).isoformat(),"cases":cases}


def capture(plans_path,out_path):
    import torch
    import c550_native_panel as native
    from c550_projection_98621 import specialize
    from c550_source_candidates import quality,trace_pair
    from operator_pmu_control import sample_pmu
    from perf_modeler.c550_harness.operator_trace import extract_invocations
    torch.cuda.set_device(0);torch.set_num_threads(1)
    plan=json.loads(plans_path.read_bytes())
    configs=[]
    for case in plan["cases"]:
        for program in case["programs"].values():
            for kernel in program["kernels"]:
                if kernel["config"] not in configs:configs.append(kernel["config"])
    source_path=Path("island-panel.cu")
    source_path.write_text(specialize(native.SOURCE.read_text()))
    native.SOURCE=source_path.resolve()
    lib,compiler=native.compile_library(configs)
    prop=torch.cuda.get_device_properties(0)
    raw={"captured_at":datetime.now(timezone.utc).isoformat(),"device":prop.name,"uuid":str(prop.uuid),
         "compiler":compiler,"plans_sha256":sha256(plans_path.read_bytes()).hexdigest(),"cases":[]}
    flush=torch.empty(32*1024**2,device="cuda",dtype=torch.uint8)
    def cold():
        flush.fill_(1)
        torch.cuda.synchronize()
    for index,c in enumerate(plan["cases"]):
        dims=c["dimensions"];g=torch.Generator().manual_seed(98628+index)
        host=[torch.randn(spec["shape"],generator=g).bfloat16() for spec in contract(dims).values()]
        x,*weights=[h.cuda() for h in host]
        out=[torch.empty((dims[0],n),dtype=torch.bfloat16,device="cuda") for n in dims[2:]]
        buffers=[x,*out]
        def eager():
            for a,w,d in zip(buffers,weights,out):torch.mm(a,w.T,out=d)
        ops={"eager":eager}
        for name,prog in c["programs"].items():
            calls=[native.launcher(lib,configs.index(kernel["config"]),a,w,d,torch.cuda.current_stream().cuda_stream)
                   for kernel,a,w,d in zip(prog["kernels"],buffers,weights,out)]
            def run(calls=calls):
                for fn in calls:fn()
            ops[name]=run
        precision = {"atol": 1e-5, "rtol": 0.016}
        def compare(z, ref):
            result = quality(z, ref, precision)
            delta = (z.double() - ref.double()).abs()
            outside = ~(delta <= precision["atol"] + precision["rtol"] * ref.double().abs())
            result.update(elements=z.numel(), outside_tolerance=int(outside.sum()), finite=bool(z.isfinite().all()))
            return result

        def validate(inputs):
            # Keep all device addresses and the two programs unchanged for both distributions.
            for device, values in zip([x, *weights], inputs):
                device.copy_(values)
            eager()
            expected = [y.cpu() for y in out]
            golden = [inputs[0]]
            for w in inputs[1:]:
                golden.append((golden[-1].double() @ w.double().T).bfloat16())
            observed = {}
            for name, run in ops.items():
                for y in out:
                    y.fill_(float("nan"))
                run()
                observed[name] = [y.cpu() for y in out]

            diagnostics = {}
            for name, measured in observed.items():
                stages = []
                for inp, y, w, ref, exact, shared in zip(
                    [inputs[0], *measured], measured, inputs[1:], expected, golden[1:], observed["shared"]
                ):
                    # Condition on the actual BF16 producer output, so propagated error does not enter this test.
                    local = (inp.double() @ w.double().T).bfloat16()
                    library = torch.mm(inp.cuda(), w.cuda().T).cpu()
                    stages.append({
                        "eager": compare(y, ref), "rounded_fp64": compare(y, exact),
                        "same_stage_input_eager": compare(y, library),
                        "same_stage_input_rounded_fp64": compare(y, local),
                        "same_stage_input_eager_vs_rounded_fp64": compare(library, local),
                        "versus_shared": compare(y, shared),
                    })
                diagnostics[name] = stages
            return diagnostics

        # Each product is a binary fraction; the bounded integer inputs also exercise exact sums.
        dyadic = [torch.randint(-1, 2, h.shape, generator=g).bfloat16() / 16 for h in host]
        exact_input_checks = validate(dyadic)
        checks = validate(host)
        marks,events=trace_pair(ops,9)
        spans=extract_invocations(events,[t for seq in marks.values() for t in seq],include_cpu_stack=True)
        results={name:{"precision":checks[name],"dyadic_input_precision":exact_input_checks[name],"invocations":[spans[t] for t in marks[name]],
                       "pmu":sample_pmu(torch,fn,cold,3,native.COUNTERS)} for name,fn in ops.items()}
        raw["cases"].append({"case":c["name"],"inputs":contract(dims),"implementations":results})
        with gzip.open(out_path,"wt") as f:json.dump(raw,f,separators=(",",":"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("plan","capture"))
    p.add_argument("--plans",type=Path,default=EVIDENCE/"materialized-islands-98628-plans.json")
    p.add_argument("--out",type=Path,default=Path("materialized-islands-98628-raw.json.gz"))
    args=p.parse_args()
    if args.command=="plan":args.plans.write_text(json.dumps(generate(),indent=2)+"\n")
    else:capture(args.plans,args.out)
