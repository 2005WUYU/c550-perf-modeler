"""Cross two semantics-preserving lowerings on the archived K64 implementation."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

NAMES = ("archived_order", "fixed_group", "packed_zero", "both")


def lower_source(src):
    """Add optional static group simplification and aligned whole-vector zero fill."""
    src = src[:src.index('#include "native_panel_bindings.inc"')]
    src = src.replace("bool Xor, bool Direct>\n__device__ void fill_panel", "bool Xor, bool Direct, bool PackedZero>\n__device__ void fill_panel")
    marker = """        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j)"""
    src = src.replace(marker, """        } else if (PackedZero && total_k % 8 == 0) {
            // col is an integral multiple of 8. A failed full-vector predicate
            // therefore denotes an entire invalid vector for an aligned K extent.
            *reinterpret_cast<Vector16*>(dest) = Vector16{};
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j)""")
    src = src.replace("bool StageChannel = false>", "bool StageChannel = false, bool FixedGroup = false, bool PackedZero = false>")
    src = src.replace("Xor, Move == DirectToShared>(", "Xor, Move == DirectToShared, PackedZero>(")
    original = """    const int origin_m = (first_m + in_group % group_rows) * TM, origin_n = (in_group / group_rows) * TN;"""
    replacement = """    int origin_m, origin_n;
    if constexpr (FixedGroup && StaticM > 0 && (StaticM + TM - 1) / TM <= Group) {
        // With one row group, grid linearization is precisely column-major.
        constexpr int m_blocks = (StaticM + TM - 1) / TM;
        origin_m = (blockIdx.x % m_blocks) * TM;
        origin_n = (blockIdx.x / m_blocks) * TN;
    } else {
        origin_m = (first_m + in_group % group_rows) * TM;
        origin_n = (in_group / group_rows) * TN;
    }"""
    if original not in src or src.count("PackedZero>(") != 2:
        raise ValueError("Unexpected original K64 template")
    src = src.replace(original, replacement)
    return src


def emit(archive, path):
    with tarfile.open(archive) as t:
        src = t.extractfile("scripts/operator_native_panel.cu").read().decode()
        inc = t.extractfile("native_panel_bindings.inc").read().decode()
        Path("lowering-original.so").write_bytes(t.extractfile("native-panel.so").read())
    src = lower_source(src)
    import re
    matches = re.findall(r'extern "C" int launch_(\d+).*?native_panel<([^>]+)>',inc,re.S)
    idx, signature = next((idx, s) for idx,s in matches if ",1,1,3,211,320,480" in s and s.startswith("64,16,64,512,2,8,"))
    cfg = tuple(map(int, signature.split(",")))
    tm,tn,tk,threads,stages=cfg[:5]
    m,n,k=cfg[9:12]
    grid=((m+tm-1)//tm)*((n+tn-1)//tn)
    for i,name in enumerate(NAMES):
        template=signature + f",0,0,{int(i in (1,3))},{int(i in (2,3))}"
        src += f"""
extern "C" int {name}(const Word* x,const Word* w,Word* out,const Word* channel,mcStream_t stream){{
    native_panel<{template}><<<{grid},{threads},{(tm+tn)*tk*stages*2},stream>>>(x,w,out,{m},{n},{k},channel);
    return mcGetLastError();
}}
"""
    path.write_text(src)
    return int(idx), cfg


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    idx,cfg=emit(args.archive,Path("k64-lowering.cu"))
    cmd=["mxcc","-gcc-version=11","-x","maca","-std=c++17","-O3"]
    subprocess.run(cmd+["-shared","-fPIC","k64-lowering.cu","-lmcruntime","-o","k64-lowering.so"],check=True)
    subprocess.run(cmd+["-maca-device-only","-emit-llvm","-S","k64-lowering.cu","-o","k64-lowering.ll"],check=True)
    import torch
    from c550_native_panel import launcher
    from c550_source_candidates import trace_pair
    from operator_pmu_control import sample_pmu
    from perf_modeler.c550_harness.operator_trace import extract_invocations
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    rng=torch.Generator().manual_seed(98213)
    m,n,k=cfg[9:12]
    def bf(*size):
        return torch.randn(size,generator=rng).bfloat16().cuda()
    x,w,b=bf(m,k),bf(n,k),bf(n)
    out=torch.empty((m,n),dtype=x.dtype,device="cuda")
    stream=torch.cuda.current_stream().cuda_stream
    reference=((x.cpu().double() @ w.cpu().double().T).bfloat16()+b.cpu()).bfloat16()
    old=ctypes.CDLL(str(Path("lowering-original.so").resolve()))
    new=ctypes.CDLL(str(Path("k64-lowering.so").resolve()))
    ops={"original":launcher(old,idx,x,w,out,stream,b)}
    for name in NAMES:
        func=getattr(new,name);func.restype=ctypes.c_int;func.argtypes=[ctypes.c_void_p]*5
        def run(fn=func):
            if fn(x.data_ptr(),w.data_ptr(),out.data_ptr(),b.data_ptr(),stream):
                raise RuntimeError("Lowered K64 launch failed")
        ops[name]=run
    ops["original"]();baseline=out.cpu()
    checks={}
    for name,op in ops.items():
        out.fill_(float("nan"));op()
        obs=out.cpu()
        torch.testing.assert_close(obs,baseline,atol=0,rtol=0)
        torch.testing.assert_close(obs,reference,atol=.25,rtol=.015625)
        checks[name]=dict(different_elements=int((obs!=baseline).sum()),max_abs_to_gold=float((obs.float()-reference.float()).abs().max()))
    marks, raw=trace_pair(ops,15)
    spans=extract_invocations(raw,[t for seq in marks.values() for t in seq])
    inv={name:[spans[t] for t in seq] for name,seq in marks.items()}
    meter=torch.empty(32*1024**2,dtype=torch.uint8,device="cuda")
    def clear():
        meter.fill_(1);torch.cuda.synchronize()
    pmu={name:sample_pmu(torch,op,clear,3,metrics=("global_load_requests","global_store_requests","inst_executed","l2_read_transactions"))
         for name,op in ops.items()}
    prop=torch.cuda.get_device_properties(0)
    result=dict(device=prop.name,uuid=str(prop.uuid),captured_at=datetime.now(timezone.utc).isoformat(),configuration=cfg,
                original_binary=hashlib.sha256(Path("lowering-original.so").read_bytes()).hexdigest(),
                control_binary=hashlib.sha256(Path("k64-lowering.so").read_bytes()).hexdigest(),
                checks=checks,invocations=inv,pmu=pmu,operand_pointers=[t.data_ptr() for t in (x,w,b,out)])
    with gzip.open(args.out,"wt") as f:json.dump(result,f,separators=(",",":"))


if __name__=="__main__":
    main()
