"""Paired C550 experiment for global K-vector layout and placement of waits in a two-stage GEMM."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
import tarfile

MODES = ("normal", "redundant", "prefetch_wait")
LAYOUTS = ("adjacent", "split_lines")
M, N, K = 385, 384, 576
TM, TN, TK = 32, 64, 64
PITCH = (K + 127) // 128 * 128


def physical_vector(v, permutation):
    # Each vector occupies 16 B. Exchange the half-line and adjacent-line bits.
    different = ((v >> 2) ^ (v >> 3)) & permutation
    return v ^ (12 * different)


def emit(archive, path):
    with tarfile.open(archive) as src:
        text = src.extractfile("scripts/operator_native_panel.cu").read().decode()
    text = text[:text.index('#include "native_panel_bindings.inc"')]
    substitutions = (
        ("int first_k, int logical_rows, int total_k) {", "int first_k, int logical_rows, int total_k, int pitch, unsigned perm) {"),
        ("        Word* dest = shared + 8 * i;",
         "        const unsigned vector = static_cast<unsigned>(col) / 8;\n"
         "        const unsigned different = ((vector >> 2) ^ (vector >> 3)) & perm;\n"
         "        const unsigned physical_col = 8 * (vector ^ (12 * different));\n"
         "        Word* dest = shared + 8 * i;"),
        ("* total_k + col;", "* pitch + physical_col;"),
        ("* total_k + col + j]", "* pitch + physical_col + j]"),
        ("int StaticM = 0, int StaticN = 0, int StaticK = 0>",
         "int StaticM = 0, int StaticN = 0, int StaticK = 0, int Wait = 0>"),
        ("int dynamic_n, int dynamic_k) {", "int dynamic_n, int dynamic_k, int pitch, unsigned perm) {"),
        ("min(m, origin_m + TM), k);", "min(m, origin_m + TM), k, pitch, perm);"),
        ("min(n, origin_n + TN), k);", "min(n, origin_n + TN), k, pitch, perm);"),
        ("        if constexpr (Stages > 1) {",
         "        if constexpr (Wait == 1) {\n"
         "            if (trip > 0) { __builtin_mxc_arrive(64); __syncthreads(); }\n"
         "        }\n        if constexpr (Stages > 1) {"),
        ("        const Word* a = panels + (trip % Stages) * stride;",
         "        if constexpr (Wait == 2) {\n"
         "            if (trip + 1 < trips) { __builtin_mxc_arrive(64); __syncthreads(); }\n"
         "        }\n        const Word* a = panels + (trip % Stages) * stride;"),
    )
    for old,new in substitutions:
        if text.count(old) != 1:
            raise ValueError(f"Archived source does not contain exactly one {old!r}")
        text = text.replace(old,new)
    for wait,name in enumerate(MODES):
        text += f"""
extern "C" int run_{name}(const Word* x,const Word* w,Word* out,int pitch,unsigned perm,mcStream_t stream) {{
    const int blocks = (({M}+{TM}-1)/{TM}) * (({N}+{TN}-1)/{TN});
    native_panel<{TM},{TN},{TK},512,2,8,true,true,false,{M},{N},{K},{wait}>
        <<<blocks,512,2*2*({TM}+{TN})*{TK},stream>>>(x,w,out,{M},{N},{K},pitch,perm);
    return mcGetLastError();
}}
"""
    path.write_text(text)


def capture(library_path, destination):
    import torch
    from c550_broadcast_layers import capture_trace
    from perf_modeler.c550_harness.pmu import Events
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(93619)
    x = torch.randn((M,K),dtype=torch.bfloat16)
    w = torch.randn((N,K),dtype=torch.bfloat16)
    oracle = (x.double() @ w.double().T).bfloat16()
    def pack(tensor, perm):
        chunks = tensor.view(tensor.shape[0], K//8, 8)
        slots = physical_vector(torch.arange(K//8), perm)
        packed = torch.zeros((tensor.shape[0],PITCH//8,8),dtype=tensor.dtype)
        packed[:,slots] = chunks
        return packed.view(tensor.shape[0], PITCH).cuda()
    images = {layout:(pack(x,i),pack(w,i)) for i,layout in enumerate(LAYOUTS)}
    in_x = torch.empty((M,PITCH),dtype=x.dtype,device="cuda")
    in_w = torch.empty((N,PITCH),dtype=w.dtype,device="cuda")
    out = torch.empty((M,N),dtype=x.dtype,device="cuda")
    flush = torch.empty(32*1024**2,dtype=torch.uint8,device="cuda")
    library = ctypes.CDLL(str(library_path.resolve()))
    stream = torch.cuda.current_stream().cuda_stream
    ops={}
    for mode in MODES:
        func = getattr(library,"run_"+mode)
        func.restype = ctypes.c_int
        func.argtypes = [ctypes.c_void_p]*3+[ctypes.c_int,ctypes.c_uint,ctypes.c_void_p]
        for i,layout in enumerate(LAYOUTS):
            args = (in_x.data_ptr(),in_w.data_ptr(),out.data_ptr(),PITCH,i,stream)
            def execute(entry=func,arguments=args):
                if entry(*arguments):
                    raise RuntimeError("GEMM launch failed")
            ops[(mode,layout)] = execute

    def activate(layout):
        xp,wp = images[layout]
        in_x.copy_(xp)
        in_w.copy_(wp)

    accuracy={}
    baseline = None
    for (mode,layout),op in ops.items():
        activate(layout)
        out.fill_(float("nan"))
        op()
        observed = out.cpu()
        torch.testing.assert_close(observed,oracle,rtol=0.015625,atol=0.25)
        if baseline is None:
            baseline = observed
        torch.testing.assert_close(observed,baseline,rtol=0,atol=0)
        accuracy[f"{mode}/{layout}"] = dict(max_abs_vs_fp64=float((observed.float()-oracle.float()).abs().max()),
                                            different_from_first=int((observed!=baseline).sum()))
    def prepare(cache,mode,layout):
        activate(layout)
        if cache == "hot":
            ops[(mode,layout)]()
        else:
            flush.fill_(1)
        torch.cuda.synchronize()
    def schedule(repeats):
        items=[]
        for epoch in range(repeats):
            batch=[(epoch,cache,mode,layout) for cache in ("hot","flushed") for mode,layout in ops]
            random.Random(93619+epoch).shuffle(batch)
            items.extend(batch)
        return items
    actions=[]
    for epoch,cache,mode,layout in schedule(12):
        tag=f"{epoch}/{cache}/{mode}/{layout}"
        actions.append((tag,lambda c=cache,m=mode,l=layout:prepare(c,m,l),ops[(mode,layout)]))
    spans=capture_trace(torch,actions)
    pmu_schedule=schedule(6)
    pmu=Events(0,["global_load_requests","global_store_requests","l2_read_transactions",
                  "dram_read_transactions","inst_executed"])
    counters={}
    for eid,label in pmu.labels.items():
        seq=iter(pmu_schedule)
        active=None
        def start():
            nonlocal active
            _,cache,mode,layout=next(seq)
            active=(mode,layout)
            prepare(cache,mode,layout)
        def measured():
            ops[active]()
        counters[label]=pmu.measure(eid,measured,start,repeats=len(pmu_schedule))
    props=torch.cuda.get_device_properties(0)
    raw=dict(device=props.name,uuid=str(props.uuid),torch=torch.__version__,captured_at=datetime.now(timezone.utc).isoformat(),
             mnk=[M,N,K],tile=[TM,TN,TK],physical_pitch=PITCH,threads=512,seed=93619,cache_flush_bytes=flush.numel(),
             operands=[in_x.data_ptr(),in_w.data_ptr(),out.data_ptr()],accuracy=accuracy,spans=spans,
             metric_schedule=pmu_schedule,events=counters,issues=pmu.issues,
             binary_sha256=hashlib.sha256(library_path.read_bytes()).hexdigest())
    with gzip.open(destination,"wt") as f:
        json.dump(raw,f,separators=(",",":"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="cmd",required=True)
    build=cmd.add_parser("emit");build.add_argument("archive",type=Path);build.add_argument("src",type=Path)
    run=cmd.add_parser("capture");run.add_argument("library",type=Path);run.add_argument("out",type=Path)
    args=parser.parse_args()
    if args.cmd=="emit":
        emit(args.archive,args.src)
    else:
        capture(args.library,args.out)
