"""Build the two-phase transpose and same-grid control from pre-measurement plans."""

import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
from probe_trace_utils import profile, representative
from operator_pmu_control import sample_pmu


def compile_kernels(cases):
    bindings, symbols = [], {}
    for c in cases:
        for name, p in c["plans"].items():
            g = p["lowering"]
            symbol = f"launch_{len(bindings)}"
            args = [
                "true" if g["mapping"] == "shared" else "false",
                *c["shape"],
                *g["tile"],
                g["threads"],
                g["vector_elements"],
            ]
            bindings.append(
                f'extern "C" int {symbol}(const float* in,float* out,mcStream_t stream) {{\n'
                f'    transpose_tile<{",".join(map(str,args))}><<<{g["grid"]},{g["threads"]},0,stream>>>(in,out);\n'
                "    return mcGetLastError();\n}"
            )
            symbols[c["case_id"], name] = symbol
    Path("transpose_bindings.inc").write_text("\n".join(bindings))
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    flags = ["mxcc", f"-gcc-version={gcc}", "-std=c++17", "-O3", "-x", "maca"]
    subprocess.run(
        [*flags, "-shared", "-fPIC", "transpose_tiles.cu", "-lmcruntime", "-o", "kernels.so"],
        check=True,
    )
    subprocess.run(
        [*flags, "-maca-device-only", "-S", "-emit-llvm", "transpose_tiles.cu", "-o", "kernels.ll"],
        check=True,
    )
    return ctypes.CDLL(str(Path("kernels.so").resolve())), symbols


def run(c, library, symbols):
    rows, cols, pitch = c["shape"]
    host = torch.randn((cols, pitch))
    expect = host[:, :rows].t().contiguous()
    storage = host.cuda()
    src = storage[:, :rows]
    functions = {"native": lambda: src.t().contiguous()}
    for name in c["plans"]:
        target = torch.full((rows, cols), float("nan"), device="cuda")
        call = getattr(library, symbols[c["case_id"], name])
        call.restype = ctypes.c_int
        call.argtypes = [ctypes.c_void_p] * 3
        args = (src.data_ptr(), target.data_ptr(), torch.cuda.current_stream().cuda_stream)

        def invoke(call=call, args=args, target=target):
            code = call(*args)
            if code:
                raise RuntimeError(f"Launch returned {code}")
            return target

        functions[name] = invoke
    data = {}
    for n, fn in functions.items():
        actual = fn().cpu()
        data[n] = dict(
            correct=torch.equal(actual, expect) and actual.stride() == expect.stride(),
            max_abs=float((actual - expect).abs().max()),
            input_strides=list(src.stride()),
            output_strides=list(actual.stride()),
        )
    for n, events in profile(functions, 21).items():
        med, samples, represent = representative(events)
        data[n].update(median_us=med, samples_us=samples, events=represent)
        data[n]["pmu"] = sample_pmu(
            torch,
            functions[n],
            lambda: None,
            3,
            (
                "global_load_requests",
                "global_store_requests",
                "l2_read_transactions",
                "dram_read_bytes",
            ),
        )
    return data


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(plans, out):
    torch.set_num_threads(1)
    torch.manual_seed(98959)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected the assigned device")
    cases = json.load(gzip.open(plans, "rt"))["cases"]
    lib, symbols = compile_kernels(cases)
    dev = torch.cuda.get_device_properties(0)
    doc = dict(
        started=datetime.now(timezone.utc).isoformat(),
        device=dev.name,
        uuid=str(dev.uuid),
        pytorch=torch.__version__,
        plans_sha256=sha(plans),
        compiler_sha256={
            p: sha(p)
            for p in ("transpose_tiles.cu", "transpose_bindings.inc", "kernels.so", "kernels.ll")
        },
        cases={},
    )
    for c in cases:
        data = run(c, lib, symbols)
        doc["cases"][c["case_id"]] = data
        print(
            c["case_id"],
            [
                (n, r["correct"], r["median_us"], r["pmu"]["sdk_counts"].get("l2_read_transactions"))
                for n, r in data.items()
            ],
            flush=True,
        )
    doc["completed"] = datetime.now(timezone.utc).isoformat()
    with gzip.open(out, "wt") as f:
        json.dump(doc, f, separators=(",", ":"))


if __name__ == "__main__":
    with torch.inference_mode():
        main(sys.argv[1], sys.argv[2])
