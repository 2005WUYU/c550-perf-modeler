"""Compare BF16 MMA and explicit FP32 accumulation on identical C550 tensors."""
import ctypes
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct

import torch


def fp32(x):
    return struct.unpack("f",struct.pack("f",x))[0]


def selected_positions(outputs, ref, precision):
    points = set()
    for y in outputs.values():
        delta = (y.float()-ref.float()).abs()
        tol = precision["atol"]+precision["rtol"]*ref.float().abs()
        ratio = delta/tol
        for idx in ratio.flatten().topk(min(3,y.numel())).indices.tolist():
            points.add(divmod(idx,y.shape[1]))
    return sorted(points)


def fragments(a, b, observed, layout):
    data = []
    exact_prefix, carry_prefix, vector_prefix = 0.,0.,0.
    for step, (zero_mma,carry,vector,compensated) in enumerate(observed):
        if layout == 0:
            offsets = range(step*16,step*16+16)
        else:
            base = (step//2)*32+(step%2)*4
            offsets = [base+quarter*8+j for quarter in range(4) for j in range(4)]
        exact = math.fsum(a[i]*b[i] for i in offsets if i<len(a))
        exact_prefix += exact
        predicted_vector = fp32(vector_prefix+zero_mma)
        data.append(dict(exact_K16=exact,zero_acc_MMA=zero_mma,MMA_carry=carry,
                         FP32_carry=vector,compensated_FP32_carry=compensated,
                         K16_error=zero_mma-exact, new_carry_minus_rounded_previous_plus_exact_K16=carry-fp32(carry_prefix+exact),
                         new_carry_minus_rounded_previous_plus_measured_K16=carry-fp32(carry_prefix+zero_mma),
                         vector_carry_minus_rounded_previous_plus_measured_K16=vector-predicted_vector,
                         exact_prefix=exact_prefix))
        carry_prefix, vector_prefix = carry,vector
    return dict(steps=data,
                inexact_K16_count=sum(v["K16_error"]!=0 for v in data),
                largest_abs_K16_error=max(abs(v["K16_error"]) for v in data),
                carry_differs_from_rounded_previous_plus_exact_K16=sum(v["new_carry_minus_rounded_previous_plus_exact_K16"]!=0 for v in data),
                carry_differs_from_rounded_previous_plus_measured_K16=sum(v["new_carry_minus_rounded_previous_plus_measured_K16"]!=0 for v in data),
                vector_recurrence_differences=sum(v["vector_carry_minus_rounded_previous_plus_measured_K16"]!=0 for v in data),
                sum_of_standalone_K16_errors=math.fsum(v["K16_error"] for v in data),
                final_native_carry=data[-1]["MMA_carry"],final_vector_carry=data[-1]["FP32_carry"],
                final_compensated_carry=data[-1]["compensated_FP32_carry"])


def diagnose(lib, x, w, outputs, ref, precision, stream, points=None):
    if points is None:
        points = selected_positions(outputs,ref,precision)
    a = torch.stack([x[i] for i,j in points]).contiguous()
    b = torch.stack([w[j] for i,j in points]).contiguous()
    k = x.shape[1]
    aa,bb = a.cuda(), b.cuda()
    monitor = torch.empty((len(points),2,2*((k+31)//32),4),dtype=torch.float32,device="cuda")
    entry = lib.trace_dots
    entry.argtypes = [ctypes.c_void_p]*3+[ctypes.c_int]*2+[ctypes.c_void_p]
    status = entry(aa.data_ptr(),bb.data_ptr(),monitor.data_ptr(),len(points),k,stream)
    if status:
        raise RuntimeError(f"Numerical trace returned {status}")
    captured = monitor.cpu().tolist()
    result = []
    for pos,(i,j) in enumerate(points):
        av, bv = a[pos].double().tolist(),b[pos].double().tolist()
        products = [v*z for v,z in zip(av,bv)]
        exact = math.fsum(products)
        absolute = math.fsum(map(abs,products))
        target = float(ref[i,j])
        tol = precision["atol"] + precision["rtol"]*abs(target)
        values = {name:float(v[i,j]) for name,v in outputs.items()}
        result.append(dict(row=i,column=j,exact_dot=exact,rounded_target=target,absolute_product_sum=absolute,
                           condition_number=(absolute/abs(exact) if exact else None),exact_zero=exact==0,
                           threshold=tol,values=values,errors={name:v-target for name,v in values.items()},
                           contiguous=fragments(av,bv,captured[pos][0],0),
                           packed=fragments(av,bv,captured[pos][1],1)))
    return result


def main():
    import c550_native_panel as native
    from c550_gemm_producer_control import compiled_opcodes
    from c550_grouped_pipeline_98731 import render_grouped
    from c550_native_feed_replay import check
    from operator_pmu_control import sample_pmu
    from probe_trace_utils import profile, representative

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    root=Path.cwd()
    plan=json.load(gzip.open("plans.json.gz"))
    generated=root/"experiment.cu"
    generated.write_text(render_grouped(native.SOURCE.read_text())+
                         "\n"+Path(__file__).with_name("c550_gemm_accumulation.cu").read_text())
    native.SOURCE=generated
    lib, cfg = native.compile_library([v["selected_config"] for v in plan["cases"]])
    lib.launch_simt = lib.simt_normal
    lib.launch_kahan = lib.simt_compensated
    stream=torch.cuda.current_stream().cuda_stream
    runtime=ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    data=dict(plan_sha256=hashlib.sha256(Path("plans.json.gz").read_bytes()).hexdigest(),device=str(torch.cuda.get_device_properties(0)),
              torch=torch.__version__,compiler=cfg, cases=[])
    for index, case in enumerate(plan["cases"]):
        m,n,k = case["dims"]
        generator=torch.Generator().manual_seed(case["seed"])
        a,w=(torch.randn(*s,generator=generator).bfloat16() for s in ((m,k),(n,k)))
        x,weight=a.cuda(),w.cuda()
        out=torch.empty((m,n),dtype=torch.bfloat16,device="cuda")
        ops={"native":lambda:torch.mm(x,weight.T,out=out),
             "selected":native.launcher(lib,index,x,weight,out,stream),
             "simt_fp32":native.launcher(lib,"simt",x,weight,out,stream),
             "simt_compensated_fp32":native.launcher(lib,"kahan",x,weight,out,stream)}
        row=dict(dims=[m,n,k],numeric={},probe={},timings={})
        for kind in ("gaussian","integer"):
            if kind=="integer":
                a,w=(torch.randint(-1,2,s,generator=generator).bfloat16() for s in ((m,k),(n,k)))
                x.copy_(a)
                weight.copy_(w)
            ref=(a.double()@w.double().T).bfloat16()
            outputs={}
            for name,fn in ops.items():
                runtime.mcGetLastError()
                out.fill_(float("nan"))
                fn()
                outputs[name]=out.cpu()
            precision=case["contract"]["precision"]
            row["numeric"][kind]={name:check(y,ref,precision["atol"],precision["rtol"]) for name,y in outputs.items()}
            row["probe"][kind]=diagnose(lib,a,w,outputs,ref,precision,stream)
            if kind=="gaussian":
                traces=profile(ops,9)
                for name,fn in ops.items():
                    def execute():
                        runtime.mcGetLastError()
                        fn()
                    counters=sample_pmu(torch,execute,torch.cuda.synchronize,2,
                                        ("global_load_requests","shared_load_transactions","global_store_requests"))
                    med,times,rep=representative(traces[name])
                    row["timings"][name]=dict(median_us=med,samples_us=times,representative=rep,
                                              invocations=traces[name],counters=counters)
        data["cases"].append(row)
        print(case["dims"],[(name,v["outside_tolerance"]) for name,v in row["numeric"]["gaussian"].items()],
              {name:t["median_us"] for name,t in row["timings"].items()},flush=True)
        with gzip.open("replay.json.gz","wt") as dest:
            json.dump(data,dest,separators=(",",":"))
    compiled_opcodes(generated,cfg["gcc_major"])


if __name__=="__main__":
    main()
