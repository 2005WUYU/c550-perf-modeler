"""Check the mantissa and exponent behavior of FP32 batched matrix-vector products."""
import json
import torch


def nearest10(x):
    raw=x.contiguous().view(torch.int32)
    rounded=((raw + 4095 + ((raw >> 13) & 1)) & -8192).view(torch.float32)
    return torch.where(torch.isfinite(x),rounded,x).double()


def main():
    gen=torch.Generator().manual_seed(98755)
    records=[]
    for power in (0,-26,26):
        q=torch.randn(16,1,128,generator=gen) * (2.0**power)
        k=torch.randn(16,57,128,generator=gen) * (2.0**-power)
        actual=(q.cuda() @ k.cuda().transpose(1,2)).cpu().double()
        controls={}
        for label,convert in (("fp32",lambda x:x.double()),("rne10_full_exponent",nearest10),
                              ("fp16_exponent",lambda x:x.half().double())):
            proposed=convert(q) @ convert(k.transpose(1,2))
            error=(actual-proposed).abs()
            controls[label]={"nonfinite":int((~torch.isfinite(proposed)).sum()),
                             "max_abs":float(error[torch.isfinite(error)].max()) if torch.isfinite(error).any() else None}
        records.append({"balanced_exponent_shift":power,"controls":controls})
    print(json.dumps({"torch":torch.__version__,"device":torch.cuda.get_device_name(),"records":records}))


if __name__=="__main__":
    main()
