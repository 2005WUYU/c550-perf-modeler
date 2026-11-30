"""Lower the selected position/head/frequency tile and compare its two outputs on C550."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from c550_source_candidates import compiler_record, quality, trace_pair
from native_kernels import triton_poi_fused_1
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


@triton.jit
def pair_tile(k, q, c, s, out_k, out_q,
              N: tl.constexpr, HK: tl.constexpr, HQ: tl.constexpr, F: tl.constexpr,
              T: tl.constexpr, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    t = tl.program_id(2) * T + lane // (H * W)
    h = tl.program_id(1) * H + (lane // W) % H
    f = tl.program_id(0) * W + lane % W
    live = (lane < T * H * W) & (t < N) & (h < HK + HQ) & (f < F)
    angle = t * F + f
    a = tl.load(c + angle, live, other=0.).to(tl.float32)
    b = tl.load(s + angle, live, other=0.).to(tl.float32)
    offset_k = (t * HK + h) * (2 * F) + f
    offset_q = (t * HQ + h - HK) * (2 * F) + f
    use_k = h < HK
    lower = tl.where(use_k, tl.load(k + offset_k, live & use_k, 0.),
                     tl.load(q + offset_q, live & ~use_k, 0.)).to(tl.float32)
    upper = tl.where(use_k, tl.load(k + offset_k + F, live & use_k, 0.),
                     tl.load(q + offset_q + F, live & ~use_k, 0.)).to(tl.float32)
    real = lower * a - upper * b
    imag = upper * a + lower * b
    tl.store(out_k + offset_k, real, live & use_k)
    tl.store(out_k + offset_k + F, imag, live & use_k)
    tl.store(out_q + offset_q, real, live & ~use_k)
    tl.store(out_q + offset_q + F, imag, live & ~use_k)


def measure(case, seed):
    n, hk, hq, f = case["shape"]
    contract = case["contract"]
    ns = {"torch": torch}
    exec(contract["code"], ns)
    reference = ns["rotate_key_query"]
    generator = torch.Generator().manual_seed(seed)
    inputs = [torch.randn(v["shape"], generator=generator).bfloat16().cuda() for v in contract["inputs"].values()]
    k, q, c, s = inputs
    out = (torch.empty_like(k), torch.empty_like(q))
    expected = reference(*inputs)
    oracle = []
    for x in inputs[:2]:
        lo, hi = x.cpu().double().chunk(2, dim=-1)
        a, b = (v.cpu().double().unsqueeze(1) for v in (c,s))
        oracle.append(torch.cat((lo*a-hi*b, hi*a+lo*b), dim=-1).bfloat16())
    strategy = case["strategy"]
    def bind(tile, warps):
        t,h,w = tile
        grid = (triton.cdiv(f,w),triton.cdiv(hk+hq,h),triton.cdiv(n,t))
        def run():
            return pair_tile[grid](*inputs,*out,n,hk,hq,f,t,h,w,triton.next_power_of_2(t*h*w),
                                   num_warps=warps,num_stages=1,enable_fp_fusion=False)
        return run
    selected = bind([size for _,size in strategy["tile_sizes"]], strategy["block_threads"] // 64)
    # Mechanism control with a whole frequency row in a CTA and four heads per block.
    control = bind((1,4,f),4)
    operations = {"eager":lambda: reference(*inputs), "selected":selected, "frequency_rows":control}
    if (hk,hq,f) == (2,16,64):
        # This is the ABI of the archived vLLM function. Its offsets encode these head layouts.
        grid = (triton.cdiv(k.numel(),1024) + triton.cdiv(q.numel(),1024),)
        operations["archived_native"] = lambda: triton_poi_fused_1[grid](
            k,c,s,q,*out,k.numel(),q.numel(),XBLOCK=1024,num_warps=8,num_stages=1)
    info = {}
    for name, run in operations.items():
        if name != "eager":
            for result in out: result.fill_(float("nan"))
        value = run()
        results = value if name == "eager" else out
        info[name] = {"vs_eager":[quality(x,y,contract["precision"]) for x,y in zip(results,expected)],
                      "vs_fp64":[quality(x.cpu(),y,contract["precision"]) for x,y in zip(results,oracle)]}
        if name != "eager":
            info[name]["compiler"] = compiler_record(value)
            info[name]["resources"] = {key: getattr(value,key,None) for key in ("n_regs","n_spills")}
    markers, events = trace_pair(operations,11)
    per_call = extract_invocations(events,[m for group in markers.values() for m in group])
    for name, run in operations.items():
        info[name]["invocations"] = [per_call[m] for m in markers[name]]
        info[name]["pmu"] = sample_pmu(torch, run, torch.cuda.synchronize,3,
                                       ("global_load_requests","global_store_requests","l2_read_transactions"))
    return info


def main():
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plans", nargs="?", type=Path, default=Path("plans.json.gz"))
    cli.add_argument("output", nargs="?", type=Path, default=Path("physical.json.gz"))
    args = cli.parse_args()
    path = args.plans
    records = json.load(gzip.open(path,"rt"))["cases"]
    report = {"started": datetime.now(timezone.utc).isoformat(), "plans_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "gpu": str(torch.cuda.get_device_properties(0).uuid), "torch": torch.__version__, "cases": {}}
    with torch.inference_mode():
        for i, case in enumerate(records):
            report["cases"][case["case_id"]] = measure(case, 46932+i)
            with gzip.open(args.output,"wt") as dest:
                json.dump(report,dest,separators=(",",":"))
            print(case["case_id"],flush=True)


if __name__ == "__main__":
    main()
