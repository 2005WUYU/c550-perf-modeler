"""Time phases of an archived native panel with wave-local device clocks."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import tarfile

from c550_native_panel import instantiation
from c550_source_candidates import trace_pair
from perf_modeler.c550_harness.operator_trace import extract_invocations


def compile_probe(archive, configs):
    with tarfile.open(archive) as packed:
        source = packed.extractfile("scripts/operator_native_panel.cu").read().decode()
    # Compile the same schedule in three forms. Only the detailed form reads
    # the clock inside the K loop. Subtract timestamps from the same wave.
    source = source.replace("bool PingPong = false>", "bool PingPong = false, int Probe = 0>")
    source = source.replace("const Word* channel = nullptr) {", """const Word* channel, unsigned long long* stamps) {
    unsigned long long begin = 0, ready = 0, post = 0, finish = 0;
    unsigned long long wait_ticks = 0, barrier_ticks = 0, compute_ticks = 0;
    if constexpr (Probe) begin = read_stamp();""")
    source = source.replace("    for (int trip = 0;", "    if constexpr (Probe) ready = read_stamp();\n    for (int trip = 0;")
    source = source.replace("        __builtin_mxc_arrive(64);\n        __syncthreads();", """        unsigned long long w0, w1, w2, w3;
        if constexpr (Probe == 2) w0 = read_stamp();
        __builtin_mxc_arrive(64);
        if constexpr (Probe == 2) w1 = read_stamp();
        __syncthreads();
        if constexpr (Probe == 2) w2 = read_stamp();""")
    source = source.replace("        if constexpr (PingPong && Stages > 1) {", """        if constexpr (Probe == 2) {
            w3 = read_stamp();
            wait_ticks += w1 - w0;
            barrier_ticks += w2 - w1;
            compute_ticks += w3 - w2;
        }
        if constexpr (PingPong && Stages > 1) {""")
    source = source.replace("    if constexpr (SharedPost) __syncthreads();", """    if constexpr (Probe) post = read_stamp();
    if constexpr (SharedPost) __syncthreads();""")
    marker = "\n}\n\n// Each lane processes"
    pos = source.index(marker)
    source = source[:pos] + """
    if constexpr (Probe) {
        finish = read_stamp();
        if (lane == 0) {
            auto row = stamps + (blockIdx.x * waves + warp) * 7;
            row[0]=begin; row[1]=ready; row[2]=post; row[3]=finish;
            row[4]=wait_ticks; row[5]=barrier_ticks; row[6]=compute_ticks;
        }
    }""" + source[pos:]
    source = source.replace("using Word =", """__device__ __forceinline__ unsigned long long read_stamp() {
    asm volatile("" ::: "memory");
    auto t = clock64();
    asm volatile("" ::: "memory");
    return t;
}

using Word =""")
    source = source[:source.index('#include "native_panel_bindings.inc"')]
    wrappers = []
    for index, cfg in enumerate(configs):
        tm, tn, tk, threads, stages = cfg[:5]
        m, n = cfg[9:11]
        grid = ((m + tm - 1) // tm) * ((n + tn - 1) // tn)
        smem = ((tm + 15)//16 + (tn + 15)//16) * 16 * tk * 2 * stages
        if cfg[12]:
            smem = max(smem, tm * tn * 2)
        args = ",".join(map(str,cfg))
        wrappers.append(f"""
extern "C" int phase_{index}(const Word* x, const Word* weight, Word* out, const Word* channel,
                             unsigned long long* stamps, mcStream_t stream) {{
    native_panel<{args}><<<{grid},{threads},{smem},stream>>>(x,weight,out,{m},{n},{cfg[11]},channel,stamps);
    return mcGetLastError();
}}
""")
    src = Path("panel-clock.cu")
    src.write_text(source + "\n".join(wrappers))
    flags = ["mxcc", "-gcc-version=11", "-x", "maca", "-std=c++17", "-O3"]
    subprocess.run(flags + ["-shared","-fPIC",str(src),"-lmcruntime","-o","panel-clock.so"], check=True)
    subprocess.run(flags + ["-maca-device-only","-S","-emit-llvm",str(src),"-o","panel-clock.ll"], check=True)
    return ctypes.CDLL(str(Path("panel-clock.so").resolve()))


def collect(case, indexed, lib, seed):
    import torch
    generator = torch.Generator().manual_seed(seed)
    tensors = {key: torch.randn(sig["shape"], generator=generator).bfloat16().cuda()
               for key, sig in case["inputs"].items()}
    x, w = tensors["x"], tensors["weight"]
    out = torch.empty((x.shape[0], w.shape[0]), device="cuda",dtype=torch.bfloat16)
    oracle = torch.nn.functional.linear(x, w)
    oracle = oracle * .5 if case["op"] == "scaled_projection" else oracle + tensors["channel"]
    rows, ops, buffers = {}, {}, {}
    for name, (idx,cfg) in indexed.items():
        tm, tn, _, threads = cfg[:4]
        ctas = ((out.shape[0]+tm-1)//tm) * ((out.shape[1]+tn-1)//tn)
        stamp = torch.zeros((ctas,threads//64,7), device="cuda",dtype=torch.int64)
        buffers[name] = stamp
        fn = getattr(lib, f"phase_{idx}")
        fn.argtypes = [ctypes.c_void_p]*6
        fn.restype = ctypes.c_int
        params = (x.data_ptr(), w.data_ptr(), out.data_ptr(),
                  tensors["channel"].data_ptr() if "channel" in tensors else None, stamp.data_ptr(),
                  torch.cuda.current_stream().cuda_stream)
        def run(fn=fn, params=params):
            if fn(*params):
                raise RuntimeError("MACA phase kernel launch failed")
        ops[name] = run
        run()
        tol = {k:case["precision"][k] for k in ("atol","rtol")}
        rows[name] = {"config":cfg, "matches_eager":torch.allclose(out,oracle,**tol), "clock_samples":[]}
    marks, events = trace_pair(ops, 13)
    invocations = extract_invocations(events,[tag for group in marks.values() for tag in group])
    for name in ops:
        rows[name]["invocations"] = [invocations[t] for t in marks[name]]
    # Exclude sampling copies from the device timeline. Keep raw per-wave deltas
    # from multiple launches so hot and tail CTAs are not conflated.
    for rep in range(7):
        for name in (list(ops) if rep%2==0 else reversed(ops)):
            if name.endswith("_plain"):
                continue
            ops[name]()
            stamps = buffers[name].cpu()
            first = stamps[:,:,0].unsqueeze(-1)
            relative = torch.cat((stamps[:,:,:4]-first, stamps[:,:,4:]),dim=-1)
            rows[name]["clock_samples"].append(relative.tolist())
    return {"case_id":case["case_id"],"contract":case,"implementations":rows}


def main():
    import torch
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","manifest","plans","output"):
        ap.add_argument(key,type=Path)
    args=ap.parse_args()
    manifest=json.loads(args.manifest.read_bytes())
    plans=json.loads(args.plans.read_bytes())
    configs, per_case = [], []
    for case, p in zip(manifest["cases"],plans["cases"]):
        m,k=case["inputs"]["x"]["shape"]
        n=case["inputs"]["weight"]["shape"][0]
        op=2 if case["op"]=="scaled_projection" else 3
        st=p["implementations"]["selected"]["strategy"]
        base=instantiation(st)[:8]
        choices={}
        for shared in (False,True):
            for mode,label in enumerate(("plain","outer","inner")):
                cfg=base+(op,m,n,k,int(shared),int(st["wave_role_mode"]=="pingpong_wave_group"),mode)
                choices[("shared_" if shared else "register_")+label]=(len(configs),cfg)
                configs.append(cfg)
        per_case.append(choices)
    lib=compile_probe(args.archive,configs)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    props=torch.cuda.get_device_properties(0)
    data={"device":props.name, "uuid":str(props.uuid), "captured_at":datetime.now(timezone.utc).isoformat(),
          "input_archive_sha256":hashlib.sha256(args.archive.read_bytes()).hexdigest(),
          "clock_fields":["begin","after_prefetch_issue","after_k_loop","after_output_issue",
                          "sum_arrive","sum_cta_barrier","sum_early_prefetch_lds_mma"],
          "cases":[collect(c,v,lib,manifest["seed"]+i) for i,(c,v) in enumerate(zip(manifest["cases"],per_case))]}
    with gzip.open(args.output,"wt") as file:
        json.dump(data,file,separators=(",",":"))


if __name__=="__main__":
    main()
