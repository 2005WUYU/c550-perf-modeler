"""Materialize each geometry from the pre-device contract, then collect Kineto and MCPTI separately."""
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import subprocess

from vllm_kv_probe import allocate, Layout, load_launch


def layout_constants(case):
    x=case["contract"]["inputs"]
    n,h,w=x["key"]["shape"]
    return (len(case["slots"]),h,w,x["cache"]["shape"][2],*x["key"]["strides"],
            *x["value"]["strides"],*x["cache"]["strides"])


def compile_cases(cases):
    bindings=[]
    layouts=[]
    position={}
    for case in cases:
        numbers=layout_constants(case)
        for name, config in case["configs"].items():
            rows,heads,cols,threads,vbytes=config["geometry"]
            vec=vbytes//2
            for static in ([True,False] if name=="chosen" else [True]):
                ordinal=len(bindings)
                args=[str(i) for i in (rows,heads,cols,threads,vec)]
                if static:
                    fields=",".join(map(str,numbers))
                    alignment=case["model"]["kernel_spec"]["tags"]["masked_write"]["full_lane_vector_alignment_bytes"]
                    aligned=alignment >= vbytes and cols%vec == 0
                    flat=numbers[10] == numbers[3]*numbers[12]
                    layouts.append(f"struct Layout{ordinal} {{ "
                        f"static constexpr bool flat_slots={str(flat).lower()}, full_vectors={str(aligned).lower()};"
                        f"__device__ static Layout resolve(Layout) {{return Layout{{{fields}}};}} }};\n")
                    args.append(f"Layout{ordinal}")
                name_in_run=name if static else "runtime_geometry"
                position[case["case_id"],name_in_run]=ordinal
                bindings.append(f"case {ordinal}: return enqueue<{','.join(args)}>(key,value,cache,slots,layout,stream);\n")
    Path("kv_layouts.inc").write_text("".join(layouts))
    Path("kv_bindings.inc").write_text("".join(bindings))
    gcc=subprocess.check_output(["g++","-dumpversion"],text=True).strip().split(".")[0]
    subprocess.run(["mxcc","-gcc-version="+gcc,"-x","maca","-O3","-std=c++17","-DSTATIC_SLOT_LAYOUTS",
                    "-fPIC","-shared","vllm_slot_write.cu","-lmcruntime","-o","kv_cases.so"],check=True)
    return load_launch(Path("kv_cases.so").resolve()),position


def measure(case, launch, position, native_op=None):
    import torch
    from probe_trace_utils import profile,representative
    from operator_pmu_control import sample_pmu
    x=case["contract"]["inputs"]
    _,key=allocate(x["key"],torch)
    _,value=allocate(x["value"],torch)
    rng=torch.Generator(device="cuda").manual_seed(89973)
    for data in (key,value):
        data.copy_(torch.rand(data.shape,device="cuda",dtype=data.dtype,generator=rng))
    storage,cache=allocate(x["cache"],torch)
    slots=torch.tensor(case["slots"],dtype=torch.int64,device="cuda")
    live=slots>=0
    loc=slots[live]
    width=key.shape[-1]
    k,v=cache.transpose(1,2).split(width,dim=-1)
    idx=(loc//cache.shape[2], loc%cache.shape[2])
    scale=torch.ones(1,device="cuda",dtype=torch.float32)
    stream=torch.cuda.current_stream().cuda_stream
    shape=Layout(*layout_constants(case))
    def invoke(ordinal):
        rc=launch(ordinal,key.data_ptr(),value.data_ptr(),cache.data_ptr(),slots.data_ptr(),shape,stream)
        if rc:
            raise RuntimeError(rc)
    fns={}
    if native_op is not None:
        fns["native"]=lambda: native_op(key,value,k,v,slots,"auto",scale,scale)
    for name in [*case["configs"],"runtime_geometry"]:
        index=position[case["case_id"],name]
        fns[name]=lambda i=index: invoke(i)
    expected=loc.numel()*key.shape[1]*width*2
    accuracy={}
    for name,fun in fns.items():
        storage.fill_(99)
        fun()
        changed=sum(int(torch.count_nonzero(chunk!=99)) for chunk in storage.split(4194304))
        bad_k=int(torch.count_nonzero(k[idx]!=key[live]))
        bad_v=int(torch.count_nonzero(v[idx]!=value[live]))
        accuracy[name]=dict(wrong_key=bad_k,wrong_value=bad_v,changed=changed,expected_changed=expected,
                            correct=(not bad_k and not bad_v and changed==expected))
    traces=profile(fns,17)
    timing={}
    for name,trials in traces.items():
        center,samples,typical=representative(trials)
        timing[name]=dict(median_us=center,samples_us=samples,typical=typical)
    counters={}
    if case["new_shape"] or len(slots)==112:
        for name in fns.keys() & {"native","chosen","runtime_geometry"}:
            counters[name]=sample_pmu(torch,fns[name],torch.cuda.synchronize,2,metrics=(
                "global_load_requests","global_store_requests","l2_read_transactions",
                "dram_read_bytes","dram_write_bytes"))
    return dict(case_id=case["case_id"],accuracy=accuracy,timing=timing,traces=traces,counters=counters)


if __name__=="__main__":
    import torch
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-library", type=Path)
    options = parser.parse_args()
    native_op = None
    if options.native_library:
        torch.ops.load_library(str(options.native_library))
        native_op = torch.ops._C_cache_ops.reshape_and_cache_flash.default
    plans=json.load(gzip.open("plans.json.gz"))
    torch.set_num_threads(1)
    launch,position=compile_cases(plans["cases"])
    raw=dict(device=str(torch.cuda.get_device_properties(0).uuid),torch=torch.__version__,
             native_library=str(options.native_library) if options.native_library else None,cases=[])
    for case in plans["cases"]:
        obs=measure(case,launch,position,native_op)
        raw["cases"].append(obs)
        raw["captured"]=datetime.now(timezone.utc).isoformat()
        with gzip.open("cases.json.gz","wt") as f:
            json.dump(raw,f,separators=(",",":"))
        print(case["case_id"],[(n,r["median_us"]) for n,r in obs["timing"].items()],flush=True)
