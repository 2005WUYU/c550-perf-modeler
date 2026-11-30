"""Execute archived row-gather schedules across three index distributions on one device."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def schedules(manifest, before, after):
    table = {}
    for case, old, new in zip(manifest["cases"], before["cases"], after["cases"], strict=True):
        key = case["case_id"]
        modes = {}
        for name, signed in (("previous",old), ("selected",new)):
            assert signed["case_id"] == key
            report = signed["report"]
            point = report["selected"]["strategy"]
            tiles = [v for _,v in point["tile_sizes"]]
            wave = bool(point.get("gather_rows_per_cta"))
            cols = case["outputs"][0]["shape"][1]
            rows = case["outputs"][0]["shape"][0]
            grid = ((rows+tiles[0]-1)//tiles[0])*((cols+tiles[1]-1)//tiles[1])
            assert grid == report["selected"]["stages"][0]["grid_blocks"]
            modes[name] = {"rows":tiles[0], "cols":tiles[1], "threads":point["block_threads"], "wave":wave,
                           "vector":point["vector_width_bytes"]//4, "grid":grid, "predicted_body_us":report["device_body_us"]}
            modes[name]["epilogue"] = report["primitive_contracts"][-1]["op"]
        # Grouping control: same lane-to-row mapping and width, one wave per CTA.
        selected = modes["selected"]
        if modes["previous"] == selected:
            del modes["previous"]
        if selected["wave"] and selected["threads"]>64:
            modes["one_wave_cta"] = {**selected, "rows":1, "threads":64,
                                     "grid":rows*((cols+selected["cols"]-1)//selected["cols"]), "predicted_body_us":None}
        if selected["wave"]:
            modes["affine_ids_control"] = {**selected, "indices_from_affine_sequence": True, "predicted_body_us": None}
        table[key] = modes
    return table


def compile_lookup(manifest, plans):
    src = Path(__file__).with_name("c550_gather_tiles.cu")
    definitions = []
    for case in manifest["cases"]:
        m,n = case["outputs"][0]["shape"]
        side = case["inputs"]
        mode = "SecondTable" if "position_ids" in side else "DenseRows" if "position" in side else "Channel"
        for p in plans[case["case_id"]].values():
            epilogue = {"add": "Add", "mul": "Multiply"}[p["epilogue"]]
            args = (mode,m,n,p["rows"],p["cols"],p["threads"],p["vector"],int(p["wave"]),int(p.get("indices_from_affine_sequence",False)),
                    side["table"]["shape"][0], side.get("position_table",{"shape":[1]})["shape"][0], epilogue)
            p["entry"] = "lookup_" + str(len(definitions))
            definitions.append('extern "C" int '+p["entry"]+
                               '(const float* t,const int64_t* i,const float* b,const int64_t* j,float* o,int off,int soff,mcStream_t s){\n'
                               +'    lookup<'+','.join(map(str,args))+f'><<<{p["grid"]},{p["threads"]},0,s>>>(t,i,b,j,o,off,soff);\n'
                               +'    return mcGetLastError();\n}')
    include, library, ir = Path("gather_bindings.inc"), Path("gather.so"), Path("gather.ll")
    include.write_text("\n".join(definitions))
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    flags = ["mxcc", f"-gcc-version={gcc_major}", "-O3", "-std=c++17", "-x", "maca", "-I", str(Path.cwd())]
    subprocess.run(flags+["-shared","-fPIC",str(src),"-lmcruntime","-o",str(library)],check=True)
    subprocess.run(flags+["-maca-device-only","-emit-llvm","-S",str(src),"-o",str(ir)],check=True)
    return ctypes.CDLL(str(library.resolve())), {p.name:digest(p) for p in (src,include,library,ir)}


def main():
    import torch
    from c550_gather_inputs import inputs, observed_ids
    from c550_native_panel import COUNTERS
    from c550_source_candidates import trace_pair
    from operator_pmu_control import sample_pmu
    from perf_modeler.c550_harness.operator_trace import extract_invocations
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","before","after","out"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    manifest,before,after = (json.loads(p.read_bytes()) for p in (args.manifest,args.before,args.after))
    plans = schedules(manifest,before,after)
    lib, compiler = compile_lookup(manifest,plans)
    torch.set_num_threads(1)
    prop=torch.cuda.get_device_properties(0)
    data = {"device":prop.name,"uuid":str(prop.uuid),"torch":torch.__version__,
            "captured_at":datetime.now(timezone.utc).isoformat(),"compiler":compiler,
            "signed":{p.name:digest(p) for p in (args.manifest,args.before,args.after)}, "cases":[]}
    flush=torch.empty(32*1024**2,dtype=torch.uint8,device="cuda")
    def prepare():
        flush.fill_(1)
        torch.cuda.synchronize()
    with torch.inference_mode():
        for i,case in enumerate(manifest["cases"]):
            scope={"torch":torch}
            exec(compile(case["code"],case["op"],"exec"),scope)
            apply=scope[case["op"]]
            for dist in ("permuted","hot8","run"):
                cpu=inputs(torch,case,manifest["seed"]+i,dist)
                gpu={k:v.cuda() for k,v in cpu.items()}
                expected=apply(**cpu)
                eager=lambda:apply(**gpu)
                truth=eager()
                if not torch.equal(truth.cpu(),expected): raise ValueError("CPU and GPU eager differ")
                out=torch.empty_like(truth)
                ptrs=[v.data_ptr() for v in gpu.values()]+[None]*(4-len(gpu))
                base1 = int(cpu["ids"][0])
                base2 = int(cpu["position_ids"][0]) if "position_ids" in cpu else 0
                ptrs.extend((out.data_ptr(),base1,base2,torch.cuda.current_stream().cuda_stream))
                runs={"eager":eager}
                records={"eager":{"cpu_exact":True}}
                for name,plan in plans[case["case_id"]].items():
                    if plan.get("indices_from_affine_sequence"):
                        if dist != "run":
                            continue
                        for ids, table in (("ids","table"),("position_ids","position_table")):
                            if ids in cpu:
                                expected_ids=(torch.arange(len(cpu[ids]))+int(cpu[ids][0]))%cpu[table].shape[0]
                                if not torch.equal(cpu[ids],expected_ids):
                                    raise ValueError("Affine diagnostic requires actual consecutive IDs")
                    fn=getattr(lib,plan["entry"])
                    fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*2+[ctypes.c_void_p]
                    def op(fn=fn):
                        ret=fn(*ptrs)
                        if ret:raise RuntimeError(f"MACA returned {ret}")
                    out.fill_(float("nan"))
                    op()
                    if not torch.equal(out.cpu(),expected): raise ValueError(f"{case['case_id']}/{dist}/{name} differs")
                    runs[name]=op
                    records[name]={"cpu_exact":True,"eager_exact":True,"config":plan}
                marks,trace=trace_pair(runs,9)
                events=extract_invocations(trace,[m for v in marks.values() for m in v],include_cpu_stack=True)
                for name,op in runs.items():
                    records[name]["invocations"]=[events[m] for m in marks[name]]
                    records[name]["pmu"]=sample_pmu(torch,op,prepare,3,metrics=COUNTERS)
                data["cases"].append({"case_id":case["case_id"],"distribution":dist,"observed_ids":observed_ids(cpu),
                                      "implementations":records})
                with gzip.open(args.out,"wt") as out_file:json.dump(data,out_file,separators=(",",":"))
                print(case["case_id"], dist, flush=True)


if __name__=="__main__":
    main()
