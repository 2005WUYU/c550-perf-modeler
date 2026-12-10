"""Same-CTA clock observations of a single-row FP32 SIMT panel."""
from pathlib import Path
import re
import subprocess
import torch
import triton
import triton.language as tl
from triton.language import core


def build_clock_bitcode():
    """Export the clock helper from MACA device IR so the Triton external call can link it."""
    llvm = Path("/opt/maca/mxgpu_llvm/bin")
    gcc = subprocess.check_output(["g++","-dumpversion"],text=True).split(".")[0].strip()
    subprocess.run(["mxcc",f"-gcc-version={gcc}","-x","maca","-O3","-maca-device-only","-emit-llvm","-c",
                    str(Path(__file__).with_name("c550_paged_stamp.cu")),"-o","clock.bc"],check=True)
    subprocess.run([llvm/"llvm-dis","clock.bc","-o","clock-runtime.ll"],check=True)
    source = Path("clock-runtime.ll").read_text()
    source = re.sub(r"^define internal (?=[^\n]*@c550_checked_stamp\()", "define ",source,flags=re.MULTILINE)
    Path("stamp-public.ll").write_text(source)
    subprocess.run([llvm/"llvm-as","stamp-public.ll","-o","stamp-public.bc"],check=True)


@core.extern
def checked_stamp(value, _semantic=None):
    return core.extern_elementwise("c550_stamp", str(Path("stamp-public.bc").resolve()), [value],
        {(tl.uint32,): ("c550_checked_stamp",tl.uint64)}, is_pure=False, _semantic=_semantic)


@triton.jit
def stamp_echo(x, previous, mask):
    bits = x.to(tl.uint32, bitcast=True)
    tick = checked_stamp(bits ^ (previous.to(tl.uint32) & mask))
    echoed = (bits ^ (tick.to(tl.uint32) & mask)).to(tl.float32, bitcast=True)
    return tick, echoed


@triton.jit
def clocked_attention(q, pool, pages, out, marks, controls, LK: tl.constexpr, H: tl.constexpr, HK: tl.constexpr,
                      D: tl.constexpr, PG: tl.constexpr, TV: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
                      STAMP:tl.constexpr):
    h, stripe = tl.program_id(2),tl.program_id(1)
    n, depth = tl.arange(0,BK), tl.arange(0,D)
    cols = stripe*TV + tl.arange(0,BV)
    if STAMP:
        # Runtime mask zero is supplied by the caller. The compiler must preserve
        # the result dependency even when the value bits happen to be unchanged.
        mask = tl.load(controls)
        link = tl.load(controls+1)
        capture = tl.load(controls+2)
        t0 = checked_stamp(h.to(tl.uint32))
        head = h ^ ((t0.to(tl.int32) & mask.to(tl.int32)))
    else:
        head = h
    query = tl.load(q + head*D + depth).to(tl.float32)
    page = tl.load(pages+n//PG,n<LK,0)
    physical = page*PG + n%PG
    off = (physical*HK + head//(H//HK))*2*D
    keys = tl.load(pool+off[:,None]+depth[None,:],n[:,None]<LK,0).to(tl.float32)
    score = tl.where(n<LK,tl.sum(keys*query[None,:],1)*(D**-0.5),-float('inf'))
    max_score = tl.max(score,0)
    if STAMP:
        # link=0 samples constant operands; link=1 samples computed values.
        # Both cases execute the same binary and write the same number of timestamps.
        t1, echo = stamp_echo(tl.where(link==1,max_score,0.),t0,mask)
        max_score = tl.where(link==1,echo,max_score)
    p = tl.exp(score-max_score)
    denominator = tl.sum(p,0)
    if STAMP:
        t2, echo = stamp_echo(tl.where(link==1,denominator,0.),t1,mask)
        denominator = tl.where(link==1,echo,denominator)
        p = (p.to(tl.uint32,bitcast=True) ^ (t2.to(tl.uint32)&mask)).to(tl.float32,bitcast=True)
    values = tl.load(pool+off[:,None]+D+cols[None,:],(n[:,None]<LK)&(cols[None,:]<D),0).to(tl.float32)
    ctx = tl.sum(p[:,None]*values,0)/denominator
    if STAMP:
        first = tl.sum(tl.where(tl.arange(0,BV)==0,ctx,0.),0)
        t3, observable = stamp_echo(tl.where(link==1,first,0.),t2,mask)
        ctx = (ctx.to(tl.uint32,bitcast=True) ^ (observable.to(tl.uint32,bitcast=True)&mask)).to(tl.float32,bitcast=True)
        cta = h*tl.num_programs(1)+stripe
        target = marks+cta*4
        keep = (capture == 0) | ((capture == 1) & (cta == 0))
        tl.store(target,t0,keep)
        tl.store(target+1,t1,keep)
        tl.store(target+2,t2,keep)
        tl.store(target+3,t3,keep)
    tl.store(out+h*D+cols,ctx,cols<D)


def bound_clocks(q,pool,pages,out,n,h,hk,d,pg,tv,policy):
    grid = (1,triton.cdiv(d,tv),h)
    stamps = torch.empty((h,grid[1],4),dtype=torch.int64,device=q.device)
    controls = [torch.tensor([0,link,capture],dtype=torch.uint32,device=q.device)
                for link,capture in ((0,0),(1,0),(1,1),(1,2))]
    def run(stamp, mode):
        return clocked_attention[grid](q,pool,pages,out,stamps,controls[mode],n,h,hk,d,pg,tv,
            triton.next_power_of_2(n),triton.next_power_of_2(tv),stamp,
            num_warps=policy["block_threads"]//torch.cuda.get_device_properties(0).warp_size,
            num_stages=policy["pipeline_stages"],extern_libs={"c550_stamp":str(Path("stamp-public.bc").resolve())})
    return stamps, {"clone":lambda:run(False,0),"clock_neutral":lambda:run(True,0),"clock_linked":lambda:run(True,1),
                    "clock_one_cta":lambda:run(True,2),"clock_no_stores":lambda:run(True,3)}
