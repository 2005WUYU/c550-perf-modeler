"""Localize K128 panel corruption with same-address staging and a full shared-memory pattern check."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

from c550_k64_lowering import lower_source

# Every arm allocates room for two full panels so residency is matched.
# name, move, slots, shared offset in panels, force-all-early, input XOR
PATHS = (("bsm_two",1,2,0,0,1),("reg_two",0,2,0,0,1),
         ("bsm_low",1,1,0,0,1),("bsm_high",1,1,1,0,1),
         ("reg_low",0,1,0,0,1),("reg_high",0,1,1,0,1),
         ("bsm_all_early",1,2,0,1,1),("bsm_no_xor",1,2,0,0,0))

PATTERN = """
template<bool Bsm>
__global__ void copy_pattern(const Vector16* source, Vector16* out, int count) {
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto data = reinterpret_cast<Vector16*>(shared_bytes);
    for (unsigned i=threadIdx.x;i<count;i+=blockDim.x) data[i]=Vector16{};
    __syncthreads();
    for (unsigned i=threadIdx.x;i<count;i+=blockDim.x) {
        if constexpr (Bsm)
            __builtin_mxc_ldg_b128_bsm(data+i,const_cast<Vector16*>(source+i),0,-1,true,true,false,true);
        else {
            Vector16 value=*reinterpret_cast<const volatile Vector16*>(source+i);
            *reinterpret_cast<volatile Vector16*>(data+i)=value;
        }
    }
    __builtin_mxc_arrive(64);
    __syncthreads();
    for (unsigned i=threadIdx.x;i<count;i+=blockDim.x)
        out[i]=*reinterpret_cast<volatile Vector16*>(data+i);
}
extern "C" int pattern(int mode,const Vector16* src,Vector16* dst,int count,mcStream_t stream){
    if(mode) copy_pattern<true><<<1,512,16*count,stream>>>(src,dst,count);
    else copy_pattern<false><<<1,512,16*count,stream>>>(src,dst,count);
    return mcGetLastError();
}
"""


def build(archive, manifest, plans):
    with tarfile.open(archive) as t:src=lower_source(t.extractfile("scripts/operator_native_panel.cu").read().decode())
    substitutions = (
        ("bool PackedZero = false>","bool PackedZero = false, int SlotOffset = 0, bool ForceAllEarly = false>"),
        ("Word* panels = reinterpret_cast<Word*>(shared_bytes);","Word* panels = reinterpret_cast<Word*>(shared_bytes) + SlotOffset * stride;"),
        ("if ((!PingPong || early_loader)","if ((ForceAllEarly || !PingPong || early_loader)"),
        ("if constexpr (PingPong && Stages > 1)","if constexpr (PingPong && Stages > 1 && !ForceAllEarly)"),
        ("                *reinterpret_cast<Vector16*>(dest) = *global;", """                {
                    const Vector16 reg = *reinterpret_cast<const volatile Vector16*>(global);
                    *reinterpret_cast<volatile Vector16*>(dest) = reg;
                }"""))
    for old,new in substitutions:
        if src.count(old)!=1:raise ValueError("Expected single source location "+old)
        src=src.replace(old,new)
    groups=[];index=0
    for case,group in zip(manifest["cases"],plans["cases"]):
        variants={}
        plan=group["implementations"]["selected"]
        for name,move,stages,offset,early,xor in PATHS:
            cfg=plan["configuration"][:]
            cfg[4]=stages;cfg[6]=xor;cfg[7]=move
            cfg.extend((offset,early))
            tm,tn,tk,threads=cfg[:4]
            m,n,k=cfg[9:12]
            blocks=((m+tm-1)//tm)*((n+tn-1)//tn)
            channel_arg=",const Word* channel" if cfg[8]==3 else ""
            channel_val=",channel" if cfg[8]==3 else ""
            template=",".join(map(str,cfg))
            capacity=(tm+tn)*tk*2*2
            src+=f"""
extern "C" int launch_{index}(const Word* x,const Word* w, Word* out,
                             int m,int n,int k,mcStream_t stream{channel_arg}) {{
    native_panel<{template}><<<{blocks},{threads},{capacity},stream>>>(x,w,out,m,n,k{channel_val});
    return mcGetLastError();
}}
"""
            variants[name]=(index,None,cfg,plan)
            index+=1
        groups.append(variants)
    source=Path("k128-correct.cu");source.write_text(src+PATTERN)
    opts=["mxcc","-gcc-version=11","-x","maca","-std=c++17","-O3"]
    subprocess.run(opts+["-shared","-fPIC",str(source),"-lmcruntime","-o","k128-correct.so"],check=True)
    subprocess.run(opts+["-maca-device-only","-emit-llvm","-S",str(source),"-o","k128-correct.ll"],check=True)
    return ctypes.CDLL(str(Path("k128-correct.so").resolve())),groups


def check_addresses(torch,lib,capacity):
    count=capacity//16
    x=torch.arange(1,count*4+1,device="cuda",dtype=torch.int32)
    out=torch.empty_like(x)
    f=lib.pattern;f.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
    f.restype=ctypes.c_int
    received={}
    for mode in (0,1):
        out.zero_()
        if f(mode,x.data_ptr(),out.data_ptr(),count,torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("Shared address check launch failed")
        received["bsm" if mode else "reg"]=out.cpu().tolist()
    return {"nbytes":capacity,"expected":"uint32 ramp, logical word i stores i+1","actual":received}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","manifest","plans","out"):p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    import torch
    from c550_native_epilogues import run_case
    torch.cuda.set_device(0);torch.set_num_threads(1)
    manifest=json.loads(args.manifest.read_bytes());plans=json.loads(args.plans.read_bytes())
    lib,groups=build(args.archive,manifest,plans)
    flush=torch.empty(32*1024**2,dtype=torch.uint8,device="cuda")
    prop=torch.cuda.get_device_properties(0)
    data=dict(captured_at=datetime.now(timezone.utc).isoformat(),uuid=str(prop.uuid),device=prop.name,
              binary_sha=hashlib.sha256(Path("k128-correct.so").read_bytes()).hexdigest(),
              address_checks=[check_addresses(torch,lib,x) for x in (32768,40960,49152)],
              cases=[run_case(lib,case,group,manifest["seed"]+i,flush,11)
                     for i,(case,group) in enumerate(zip(manifest["cases"],groups))])
    with gzip.open(args.out,"wt") as f:json.dump(data,f,separators=(",",":"))


if __name__=="__main__":main()
