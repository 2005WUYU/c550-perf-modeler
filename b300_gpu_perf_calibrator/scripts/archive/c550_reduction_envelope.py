"""Measure native kernel entry/exit and first wave load/store at independent CTA geometries."""
import argparse
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
import gzip
import json
from pathlib import Path
import subprocess

MODES = ("empty", "store", "copy", "tree")
WAVE_COUNTS = (1, 2, 4, 8)
CTA_COUNTS = (1, 13, 47, 149)


def compile_probe():
    stem = Path("reduction-envelope")
    source = Path(__file__).with_suffix(".cu").read_text()
    for waves in WAVE_COUNTS:
        for k, mode in enumerate(MODES):
            source += f'''
extern "C" int run_{mode}_{waves}(const float* x, float* y, int ctas, mcStream_t stream) {{
    envelope<{k},{waves}><<<ctas,{waves*64},0,stream>>>(x,y);
    return mcGetLastError();
}}
'''
    stem.with_suffix(".cu").write_text(source)
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    flags = ["mxcc", f"-gcc-version={gcc_major}", "-O3", "-x", "maca", "-std=c++17"]
    subprocess.run(flags + ["-shared", "-fPIC", "reduction-envelope.cu", "-lmcruntime", "-o", "reduction-envelope.so"], check=True)
    subprocess.run(flags + ["-maca-device-only", "-S", "-emit-llvm", "reduction-envelope.cu", "-o", "reduction-envelope.ll"], check=True)
    return ctypes.CDLL(str(stem.with_suffix(".so").resolve())), {
        ext: sha256(stem.with_suffix(ext).read_bytes()).hexdigest() for ext in (".so", ".ll", ".cu")
    }


def main():
    import torch
    from c550_source_candidates import trace_pair
    from perf_modeler.c550_harness.operator_trace import extract_invocations
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    lib, hashes = compile_probe()
    props = torch.cuda.get_device_properties(0)
    out = dict(device=props.name, uuid=str(props.uuid), compiled_sha256=hashes,
               captured_at=datetime.now(timezone.utc).isoformat(), cases=[])
    stream = torch.cuda.current_stream().cuda_stream
    for waves in WAVE_COUNTS:
        for ctas in CTA_COUNTS:
            rows = waves * ctas
            x = torch.ones(rows, 64, dtype=torch.float32, device="cuda")
            y = torch.empty(rows, dtype=torch.float32, device="cuda")
            ops = {}
            for mode in MODES:
                fn = getattr(lib, f"run_{mode}_{waves}")
                fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
                fn.restype = ctypes.c_int
                def run(fn=fn):
                    status = fn(x.data_ptr(), y.data_ptr(), ctas, stream)
                    if status:
                        raise RuntimeError(f"Native launch returned {status}")
                y.fill_(-7)
                run()
                check = {"empty": -7, "store": 1, "copy": 1, "tree": 64}[mode]
                if not torch.all(y == check).item():
                    raise RuntimeError(f"Unexpected result in {mode}")
                ops[mode] = run
            markers, trace = trace_pair(ops, 17)
            inv = extract_invocations(trace, [m for group in markers.values() for m in group])
            out["cases"].append(dict(waves=waves, ctas=ctas, invocations={
                mode: [inv[m] for m in group] for mode, group in markers.items()}))
    with gzip.open(args.out, "wt") as f:
        json.dump(out, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
