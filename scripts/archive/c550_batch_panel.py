"""Compile source-selected batched MMA and compare shared-CTA and wave-private operands."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import subprocess


def dimensions(case, strategy):
    inputs = list(case["inputs"].values())
    q, keys = inputs[0]["shape"], inputs[1]["shape"]
    b = q[0] if len(q) == 3 else 1
    m, k = q[-2:]
    n = keys[-2]
    tiles = {axis[0]: size for axis, size in strategy["tile_sizes"]}
    return b, m, n, k, tiles.get("B", 1), tiles["M"], tiles["N"], tiles["K"]


def configuration(case, strategy, private):
    b, m, n, k, tb, tm, tn, tk = dimensions(case, strategy)
    threads = strategy["block_threads"]
    stages = strategy["pipeline_stages"] if strategy["wait_policy"] == "deferred" else 1
    group = strategy["group_m"]
    xor = int(strategy["swizzle_mode"] == "global_src_xor")
    pingpong = int(strategy["wave_role_mode"] == "pingpong_wave_group")
    mover = {"ldg_sts": 0, "bsm_direct": 1, "lsu_scalar_vec": 2}[strategy["movement_engine"]]
    if strategy["split_k"] != 1 or tk % 16 or strategy["vector_width_bytes"] != 16:
        raise ValueError(f"Implement the selected matrix load and split strategy: {strategy}")
    rm, cn = ceil(tm / 16), ceil(tn / 16)
    if private:
        mover = 1
        owners = min(threads // 64, tb * rm * cn)
        stage_bytes = owners * 32 * tk * 2
        stages = min(stages, 65536 // stage_bytes)
    else:
        stage_bytes = 0 if mover == 2 else tb * (rm + cn) * 16 * tk * 2
    if not stages or stages * stage_bytes > 65536:
        raise ValueError("The padded on-chip panels exceed C550 shared memory capacity")
    grid = ceil(b/tb)*ceil(m/tm)*ceil(n/tn)
    config = [b,m,n,k,tb,tm,tn,tk,threads,stages,group,xor,pingpong,mover,int(private),int("channel" in case["inputs"])]
    return {"config":config, "grid":grid, "shared_bytes":stages*stage_bytes}


def compile_kernels(configs):
    bindings = []
    for index, item in enumerate(configs):
        args = ",".join(str(v) for v in item["config"])
        grid, threads, shared = item["grid"], item["config"][8], item["shared_bytes"]
        bindings.append(f"""
extern "C" int run_{index}(const Word* q,const Word* k,const Word* bias,Word* out,mcStream_t stream) {{
    batch_panel<{args}><<<{grid},{threads},{shared},stream>>>(q,k,bias,out);
    return mcGetLastError();
}}
""")
    Path("batch-panel-bindings.inc").write_text("".join(bindings))
    source = Path(__file__).with_name("operator_batch_panel.cu").resolve()
    flags = ["mxcc","-gcc-version=11","-std=c++17","-x","maca","-I",str(Path.cwd()),"-O3"]
    subprocess.run(flags + ["-shared","-fPIC",str(source),"-lmcruntime","-o","batch-panel.so"],check=True)
    subprocess.run(flags + ["-maca-device-only","-S","-emit-llvm",str(source),"-o","batch-panel.ll"],check=True)
    return ctypes.CDLL(str(Path("batch-panel.so").resolve()))


def measure(case, forecast, named, lib, seed, flush):
    import torch
    from c550_source_candidates import quality, trace_pair
    from c550_native_panel import COUNTERS
    from operator_pmu_control import sample_pmu
    from perf_modeler.c550_harness.operator_trace import extract_invocations
    generator = torch.Generator().manual_seed(seed)
    cpu = {name:torch.randn(sig["shape"],generator=generator).bfloat16() for name,sig in case["inputs"].items()}
    device = {name:t.cuda() for name,t in cpu.items()}
    ns = {"torch":torch}
    exec(case["code"],ns)
    eager = lambda: ns[case["op"]](**device)
    q,key,*bias = list(cpu.values())
    oracle = (q.double() @ key.double().transpose(-2,-1)).bfloat16()
    if bias:
        oracle = (oracle.float() + bias[0].float()).bfloat16()
    ref = eager()
    out = torch.empty_like(ref)
    native_args = [list(device.values())[i].data_ptr() for i in (0,1)]
    native_args.extend([device["channel"].data_ptr() if bias else None,out.data_ptr(),torch.cuda.current_stream().cuda_stream])
    funcs, records = {"eager":eager}, {"eager":{"vs_fp64":quality(ref.cpu(),oracle,case["precision"])}}
    for name, (idx, cfg) in named.items():
        fn = getattr(lib,f"run_{idx}")
        fn.argtypes,fn.restype = [ctypes.c_void_p]*5,ctypes.c_int
        def call(fn=fn):
            if fn(*native_args): raise RuntimeError("MACA batch GEMM launch failed")
        funcs[name] = call
        out.fill_(float("nan"))
        call()
        records[name] = dict(cfg,vs_eager=quality(out,ref,case["precision"]),vs_fp64=quality(out.cpu(),oracle,case["precision"]))
    marks, events = trace_pair(funcs,11)
    calls = extract_invocations(events,[tag for group in marks.values() for tag in group],include_cpu_stack=True)
    def flush_l2():
        flush.fill_(1)
        torch.cuda.synchronize()
    for name, call in funcs.items():
        records[name]["invocations"] = [calls[tag] for tag in marks[name]]
        records[name]["pmu"] = sample_pmu(torch,call,flush_l2,3,metrics=COUNTERS)
    return dict(case_id=case["case_id"],implementations=records)


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","forecast","output"):
        ap.add_argument(name,type=Path)
    ap.add_argument("--before", type=Path, help="also realize an earlier public winner if its native configuration differs")
    args = ap.parse_args()
    prior = ({c["case_id"]: c["report"] for c in json.loads(args.before.read_bytes())["cases"]} if args.before else {})
    manifest, forecast = (json.loads(p.read_bytes()) for p in (args.manifest,args.forecast))
    configs, per_case = [], []
    for case, planned in zip(manifest["cases"],forecast["cases"]):
        named = {}
        strategy = planned["report"]["selected"]["strategy"]
        for name, private in (("selected",False),("wave_private",True)):
            cfg = configuration(case,strategy,private)
            named[name] = (len(configs),cfg)
            configs.append(cfg)
        if case["case_id"] in prior:
            old = configuration(case, prior[case["case_id"]]["selected"]["strategy"], False)
            if not any(old == cfg for _, cfg in named.values()):
                named["previous"] = (len(configs), old)
                configs.append(old)
        per_case.append(named)
    lib = compile_kernels(configs)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    raw = {"device":props.name,"uuid":str(props.uuid),"captured_at":datetime.now(timezone.utc).isoformat(),
           "manifest_sha256":sha256(args.manifest.read_bytes()).hexdigest(),
           "forecast_sha256":sha256(args.forecast.read_bytes()).hexdigest(),
           "binary_sha256":sha256(Path("batch-panel.so").read_bytes()).hexdigest(),"cases":[]}
    if args.before:
        raw["before_sha256"] = sha256(args.before.read_bytes()).hexdigest()
    flush = torch.empty(32*1024**2,dtype=torch.uint8,device="cuda")
    for i,(case,plan,cfg) in enumerate(zip(manifest["cases"],forecast["cases"],per_case)):
        raw["cases"].append(measure(case,plan,cfg,lib,manifest["seed"]+i,flush))
    with gzip.open(args.output,"wt") as f:json.dump(raw,f,separators=(",",":"))


if __name__=="__main__":
    main()
