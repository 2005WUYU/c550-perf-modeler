"""Generate matched changes to the installed vendor device function and profile each binary."""
import argparse
import ctypes
import gzip
import json
from pathlib import Path

VARIANTS = ("original", "constant_mod", "single_row", "both", "explicit_dimensions", "explicit_dimensions_both")
PREFIX = """
#include <mc_runtime.h>
#include <cstdint>
#define C10_LAUNCH_BOUNDS_2(nt, blocks) __launch_bounds__(nt, blocks)
namespace at::native::memory {
template<typename T, int N> struct alignas(sizeof(T)*N) aligned_vector { T val[N]; };
}
struct Mul { __device__ float operator()(float x, float y) const { return x*y; } };
struct Add { float alpha; __device__ float operator()(float x, float y) const { return x+alpha*y; } };
"""
Y_LOOP = """  size_t y_loop = y_t;
  if (y_remain != 0 && blockIdx.y == (gridDim.y - 1)) {
    y_loop = y_remain;
  }"""


def emit(header, path):
    source = header.read_text()
    parts = [PREFIX]
    for variant in VARIANTS:
        parts.append(f"namespace {variant} {{")
        for name in ("elementwise_kernel_2_2_broadcast", "elementwise_kernel_2_2_broadcast_uncontiguous"):
            pos = source.index("__global__ void " + name + "(")
            start = source.rindex("template<", 0, pos)
            end = source.index("\n}", pos) + 2
            kernel = source[start:end]
            if variant in ("constant_mod", "both", "explicit_dimensions_both"):
                expression = "size0 % (blockDim.x * v_x)"
                assert kernel.count(expression) == 1
                kernel = kernel.replace(expression, "size0 % (64u * v_x)")
            if variant in ("single_row", "both", "explicit_dimensions_both"):
                assert kernel.count(Y_LOOP) == 1
                kernel = kernel.replace(Y_LOOP, "  constexpr size_t y_loop = 1;")
            # Keep the same binary signature in all controlled variants. Only the
            # source of three uniform dimensions changes, from launch descriptor
            # builtins to ordinary kernel parameters with exactly those values.
            signature = "func_t f, int y_t, int y_remain) {"
            kernel = kernel.replace(signature, "func_t f, int y_t, int y_remain, "
                                    "unsigned bx, unsigned gx, unsigned gy) {")
            if variant.startswith("explicit_dimensions"):
                kernel = kernel.replace("blockDim.x", "bx").replace("gridDim.x", "gx").replace("gridDim.y", "gy")
            parts.append(kernel)
        parts.append("}")
    # Match both operands' real strides and ATen's host-side assignment. Compile
    # width as a template parameter; individually bound shapes stay runtime data.
    lines = ['extern "C" int launch(char* out, char* x, char* rhs, int rows, int cols, int width, '
             'int mode, int mul, float alpha, mcStream_t stream) {',
             '  dim3 grid(cols / (64 * width), rows, 1); dim3 threads(64);']
    for mode, variant in enumerate(VARIANTS):
        for width in (1, 2, 4):
            for mul, func, name, inner, outer in (
                (1, "Mul{}", "elementwise_kernel_2_2_broadcast", 4, 0),
                (0, "Add{alpha}", "elementwise_kernel_2_2_broadcast_uncontiguous", 0, 4)):
                lines += [f'  if (mode == {mode} && width == {width} && mul == {mul}) {{',
                          f'    {variant}::{name}<512, {width},float,float,float,decltype({func}),unsigned,unsigned>'
                          f'<<<grid,threads,0,stream>>>(int64_t(rows)*cols,out,x,rhs,cols,rows,4,4,{inner},'
                          f'cols*4,cols*4,{outer},{func},1,1,threads.x,grid.x,grid.y);',
                          '    return mcGetLastError();', '  }']
    path.write_text("\n".join(parts + lines + ["  return -1;", "}"])+"\n")


def capture(library, out):
    import torch
    from c550_broadcast_layers import capture_trace
    from operator_pmu_control import sample_pmu
    from pmu_inventory import inventory
    torch.cuda.set_device(0)
    torch.manual_seed(71129)
    lib = ctypes.CDLL(str(library.resolve()))
    entry = lib.launch
    entry.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 5 + [ctypes.c_float,ctypes.c_void_p]
    props = torch.cuda.get_device_properties(0)
    rows_out=[]
    stream = torch.cuda.current_stream().cuda_stream
    metric_names = inventory()
    metrics=[m for m in ("inst_executed","gld_transactions","l2_read_transactions") if m in metric_names]
    for rows, cols in ((79,1153),(47,769),(79,1152)):
        x=torch.randn((rows,cols),device="cuda")
        row=torch.randn((rows,1),device="cuda")
        channel=torch.randn((cols,),device="cuda")
        activation=(x+row).relu()
        output=torch.empty_like(x)
        chunks=cols//64
        width=next(v for v in (4,2,1) if chunks%v==0)
        for name,src,v,fn in (("row_add",x,row,torch.add),("channel_mul",activation,channel,torch.mul)):
            eager=lambda:fn(src,v,out=output)
            ops={"eager":eager}
            pre=capture_trace(torch,[("dispatch",None,eager)])["dispatch"][0]
            assert pre["details"]["grid"]==[cols//(64*width),rows,1] and pre["details"]["block"]==[64,1,1]
            for idx,variant in enumerate(VARIANTS):
                args=(output.data_ptr(),src.data_ptr(),v.data_ptr(),rows,cols,width,idx,int(fn is torch.mul),1.,stream)
                def run(arguments=args):
                    if entry(*arguments):
                        raise RuntimeError("vendor device kernel launch failed")
                ops[variant]=run
            expected=fn(src,v)
            for fn_run in ops.values():
                output.fill_(float("nan"))
                fn_run()
                torch.testing.assert_close(output,expected,rtol=0,atol=0)
            def warm(fn_run):
                def prepare():
                    fn_run(); torch.cuda.synchronize()
                return prepare
            items=list(ops.items())
            actions=[]
            for i in range(2*len(items)):
                j=i%len(items)
                for key,fn_run in items[j:]+items[:j]:
                    actions.append((f"{key}/{i}",warm(fn_run),fn_run))
            spans=capture_trace(torch,actions)
            pmu={k:sample_pmu(torch,f,warm(f),3,metrics) for k,f in items} if (rows,cols)==(79,1153) else {}
            rows_out.append(dict(op=name,shape=[rows,cols],width=width,max_abs_error=0,invocations=spans,counters=pmu))
    with gzip.open(out,"wt") as f:
        json.dump(dict(torch=torch.__version__,device=props.name,uuid=str(props.uuid),
                       cases=rows_out,variants=VARIANTS),f,separators=(",",":"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    gen=commands.add_parser("emit"); gen.add_argument("header",type=Path); gen.add_argument("out",type=Path)
    run=commands.add_parser("capture"); run.add_argument("library",type=Path); run.add_argument("out",type=Path)
    args=parser.parse_args()
    if args.command=="emit": emit(args.header,args.out)
    else: capture(args.library,args.out)
