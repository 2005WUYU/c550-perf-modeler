"""Recompile the measured K64 implementation with controlled producer timing and operand consumers."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

MODES = ("archived_order", "all_early", "consume_time", "lds_no_mma", "register_mma", "no_consumer")


def emit(archive, plans, destination):
    """Retain the archive's implementation, including its owner mapping, output rounding and stores."""
    with tarfile.open(archive) as packed:
        source = packed.extractfile("scripts/operator_native_panel.cu").read().decode()
        library = packed.extractfile("native-panel.so").read()
        bindings = packed.extractfile("native_panel_bindings.inc").read().decode()
    Path("k64-original.so").write_bytes(library)
    source = source[:source.index('#include "native_panel_bindings.inc"')]
    path = next(c for c in plans["cases"] if c["case_id"] == "02-channel_projection")["implementations"]["same_tile_bsm"]
    strategy = path["strategy"]
    tm, tn, tk = (size for _, size in strategy["tile_sizes"])
    threads, stages, group = (strategy[k] for k in ("block_threads", "pipeline_stages", "group_m"))
    import re
    indices = re.findall(r'extern "C" int launch_(\d+).*?native_panel<([^>]+)>', bindings, re.S)
    index, config = next((idx, tuple(map(int, cfg.split(",")))) for idx, cfg in indices
                         if cfg.startswith(f"{tm},{tn},{tk},{threads},{stages},{group},") and ",1,1,3," in cfg)
    _, _, _, _, _, _, _, _, _, m, n, k, _, _ = config
    changes = [
        ("int PostMapping = 0, bool StageChannel = false>",
         "int PostMapping = 0, bool StageChannel = false, int Mode = 0, bool Clock = false>"),
        ("const Word* channel = nullptr) {", "const Word* channel, unsigned bits, unsigned long long* clock_out) {"),
        ("    if constexpr (Move == DirectToRegisters)", "    unsigned long long t0 = 0, t1 = 0, t2 = 0;\n"
         "    if constexpr (Clock) t0 = read_stamp();\n    if constexpr (Move == DirectToRegisters)"),
        ("        for (int preload = 0;", "        if constexpr (Mode != 2) for (int preload = 0;"),
        ("            if constexpr (Stages == 1) load(trip);",
         "            if constexpr (Stages == 1 || Mode == 2) load(trip);"),
        ("if ((!PingPong || early_loader) && trip + Stages - 1 < trips)", 
         "if (Mode != 2 && (Mode == 1 || !PingPong || early_loader) && trip + Stages - 1 < trips)"),
        ("if constexpr (PingPong && Stages > 1)", "if constexpr (PingPong && Stages > 1 && Mode != 1 && Mode != 2)"),
        ("    if constexpr (SharedPost && Move != DirectToRegisters) __syncthreads();",
         "    if constexpr (Clock) t1 = read_stamp();\n    if constexpr (SharedPost && Move != DirectToRegisters) __syncthreads();"),
        ("\n}\n\n// Each lane processes", """
    if constexpr (Clock) {
        t2 = read_stamp();
        if (lane == 0) {
            auto slot = clock_out + (blockIdx.x * waves + warp) * 2;
            slot[0] = t1 - t0;
            slot[1] = t2 - t1;
        }
    }
}

// Each lane processes"""),
        ("using Word = ", """__device__ __forceinline__ unsigned long long read_stamp() {
    asm volatile("" ::: "memory");
    auto t = clock64();
    asm volatile("" ::: "memory");
    return t;
}

using Word = """),
        ("template<int Width, bool Xor>\n__device__ Pair operand", "template<int Width, bool Xor, bool Volatile = false>\n__device__ Pair operand"),
        ("    return *reinterpret_cast<const Pair*>(base + row * Width + physical);",
         "    if constexpr (Volatile) return *reinterpret_cast<const volatile Pair*>(base + row * Width + physical);\n"
         "    return *reinterpret_cast<const Pair*>(base + row * Width + physical);"),
        ("""                        Pair av = operand<TK, Xor>(a, (tile / cn) * 16 + lane % 16, subk);
                        Pair bv = operand<TK, Xor>(b, (tile % cn) * 16 + lane % 16, subk);
                        accum[f] = __builtin_mxc_mma_16x16x16bf16(av, bv, accum[f]);""", """
                        if constexpr (Mode == 3) {
                            operand<TK, Xor, true>(a, (tile / cn) * 16 + lane % 16, subk);
                            operand<TK, Xor, true>(b, (tile % cn) * 16 + lane % 16, subk);
                        } else if constexpr (Mode == 4) {
                            Pair ones = {static_cast<int>(bits), static_cast<int>(bits)};
                            accum[f] = __builtin_mxc_mma_16x16x16bf16(ones, ones, accum[f]);
                        } else if constexpr (Mode != 5) {
                            Pair av = operand<TK, Xor>(a, (tile / cn) * 16 + lane % 16, subk);
                            Pair bv = operand<TK, Xor>(b, (tile % cn) * 16 + lane % 16, subk);
                            accum[f] = __builtin_mxc_mma_16x16x16bf16(av, bv, accum[f]);
                        }""")]
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"Expected one source location for {old[:75]}")
        source = source.replace(old, new)
    grid = ((m+tm-1)//tm) * ((n+tn-1)//tn)
    smem = (tm+tn)*tk*2*stages
    for mode in range(len(MODES)):
        for detail in (0,1):
            args = ",".join(map(str, (*config,0,0,mode,detail)))
            source += f"""
extern "C" int test_{mode}_{detail}(const Word* x, const Word* w, Word* out, const Word* channel,
                                  unsigned bits, unsigned long long* times, mcStream_t stream) {{
    native_panel<{args}><<<{grid},{threads},{smem},stream>>>(x,w,out,{m},{n},{k},channel,bits,times);
    return mcGetLastError();
}}
"""
    destination.write_text(source)
    return int(index), config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--plans", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cfg_file = json.loads(args.plans.read_bytes())
    index, cfg = emit(args.archive, cfg_file, Path("k64-control.cu"))
    opts = ["mxcc","-gcc-version=11","-x","maca","-std=c++17","-O3"]
    subprocess.run(opts+["-shared","-fPIC","k64-control.cu","-lmcruntime","-o","k64-control.so"],check=True)
    subprocess.run(opts+["-maca-device-only","-emit-llvm","-S","k64-control.cu","-o","k64-control.ll"],check=True)
    import torch
    from c550_source_candidates import trace_pair
    from c550_native_panel import launcher
    from operator_pmu_control import sample_pmu
    from perf_modeler.c550_harness.operator_trace import extract_invocations
    from statistics import median
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    tm,tn,tk,threads=cfg[:4]
    m,n,k=cfg[9:12]
    grid=((m+tm-1)//tm)*((n+tn-1)//tn)
    rng=torch.Generator().manual_seed(98213)
    def bf(*shape):
        return torch.randn(shape,generator=rng).bfloat16().cuda()
    x,w,b,out=bf(m,k),bf(n,k),bf(n),torch.empty((m,n),dtype=torch.bfloat16,device="cuda")
    gold=((x.cpu().double() @ w.cpu().double().T).bfloat16()+b.cpu()).bfloat16()
    flush=torch.empty(32*1024**2,dtype=torch.uint8,device="cuda")
    stamps=torch.empty((grid,threads//64,2),dtype=torch.int64,device="cuda")
    stream=torch.cuda.current_stream().cuda_stream
    original=ctypes.CDLL(str(Path("k64-original.so").resolve()))
    library=ctypes.CDLL(str(Path("k64-control.so").resolve()))
    calls={"original":launcher(original,index,x,w,out,stream,b)}
    for mode, name in enumerate(MODES):
        for detail, suffix in enumerate(("plain","clock")):
            fn=getattr(library,f"test_{mode}_{detail}")
            fn.argtypes=[ctypes.c_void_p]*4+[ctypes.c_uint]+[ctypes.c_void_p]*2
            fn.restype=ctypes.c_int
            def run(fn=fn):
                if fn(x.data_ptr(),w.data_ptr(),out.data_ptr(),b.data_ptr(),0x3f803f80,stamps.data_ptr(),stream):
                    raise RuntimeError("diagnostic launch failed")
            calls[f"{name}/{suffix}"]=run
    calls["original"]()
    expected=out.cpu()
    checks={}
    times={}
    for name,op in calls.items():
        out.fill_(float("nan"))
        op()
        obs=out.cpu()
        group=name.split("/")[0]
        if group in ("lds_no_mma","no_consumer"):
            reference=b.cpu().expand(m,n)
        elif group=="register_mma":
            reference=(torch.full((m,n),math_ceil_to_tile(k,tk),dtype=torch.bfloat16)+b.cpu()).bfloat16()
        else:
            reference=expected
            torch.testing.assert_close(obs,gold,atol=.25,rtol=.015625)
        torch.testing.assert_close(obs,reference,atol=0,rtol=0)
        checks[name]={"scope":"full_gemm" if group in ("original",*MODES[:3]) else "diagnostic_reference",
                      "max_abs":float((obs.float()-reference.float()).abs().max())}
        if name.endswith("/clock"):
            times[name]=[]
    tags,events=trace_pair(calls,13)
    inv=extract_invocations(events,[tag for group in tags.values() for tag in group])
    named={name:[inv[t] for t in seq] for name,seq in tags.items()}
    for epoch in range(7):
        for name in (list(times) if epoch%2==0 else reversed(times)):
            calls[name]()
            times[name].append(stamps.cpu().tolist())
    counters={}
    def clear():
        flush.fill_(1)
        torch.cuda.synchronize()
    for name, op in calls.items():
        if not name.endswith("/clock"):
            counters[name]=sample_pmu(torch,op,clear,3,metrics=("global_load_requests","global_store_requests","inst_executed","l2_read_transactions"))
    prop=torch.cuda.get_device_properties(0)
    raw={"device":prop.name,"uuid":str(prop.uuid),"torch":torch.__version__,"captured_at":datetime.now(timezone.utc).isoformat(),
         "configuration":cfg,"source_binary_sha256":hashlib.sha256(Path("k64-original.so").read_bytes()).hexdigest(),
         "control_binary_sha256":hashlib.sha256(Path("k64-control.so").read_bytes()).hexdigest(),"checks":checks,
         "invocations":named,"clock_samples":times,"clock_fields":["initial_prefetch_and_k_loop","epilogue_to_output_issue"],
         "pmu":counters,"operand_ptrs":[z.data_ptr() for z in (x,w,b,out)]}
    with gzip.open(args.out,"wt") as f: json.dump(raw,f,separators=(",",":"))


def math_ceil_to_tile(k,tile):
    return ((k+tile-1)//tile)*tile


if __name__=="__main__":
    main()
