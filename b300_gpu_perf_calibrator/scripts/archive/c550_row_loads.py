"""Separate lane-load lowering, wave requests and actual memory-system transactions."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess


# All variants run one wave per logical row with two waves per CTA.
ROWS, WAVES = 41, 2
LAYOUTS = [(1281, 1281, 0), (1281, 1284, 0), (1281, 1284, 1),
           (448, 448, 0), (448, 448, 1), (509, 512, 0), (509, 512, 1),
           (512, 512, 0), (513, 516, 1)]


def variants(packing=False):
    if packing:
        return [(v, kind) for v in (2, 4) for kind in ("ordinary", "unaligned", "peel")]
    return [(v, kind) for v in (1, 2, 4) for kind in ("ordinary", "scalar", "guarded")
            if v != 1 or kind != "guarded"]


def compile_rows(layouts, packing, stem):
    configs = list(dict.fromkeys((n, stride, v, kind) for n, stride, _ in layouts for v, kind in variants(packing)))
    bindings = []
    for index, (n, stride, v, kind) in enumerate(configs):
        if kind == "ordinary":
            layout = "" if stride == n else f",{ROWS},{stride}"
            kernel = f"wave_sum<{ROWS},{n},{WAVES},{v},true{layout}>"
        elif kind in ("unaligned", "peel"):
            kernel = f"packed_row_read<{ROWS},{n},{stride},{WAVES},{v},{int(kind == 'peel')}>"
        else:
            kernel = f"controlled_row_read<{ROWS},{n},{stride},{WAVES},{v},{int(kind == 'guarded')}>"
        bindings.append(f'''
extern "C" int launch_{index}(const float* x, float* y, mcStream_t stream) {{
    {kernel}<<<{(ROWS+WAVES-1)//WAVES},{64*WAVES},0,stream>>>(x,y);
    return mcGetLastError();
}}''')
    original = Path(__file__).with_name("operator_diverse_tiles.cu").read_text()
    common = original[:original.index('#include "diverse_bindings.inc"')]
    source = Path(stem+".cu")
    source.write_text(common + Path(__file__).with_suffix(".cu").read_text() + "\n".join(bindings))
    flags = ["mxcc", "-gcc-version=11", "-O3", "-x", "maca", "-std=c++17"]
    subprocess.run(flags + ["-shared", "-fPIC", str(source), "-o", stem+".so", "-lmcruntime"], check=True)
    subprocess.run(flags + ["-maca-device-only", "-S", "-emit-llvm", str(source), "-o", stem+".ll"], check=True)
    return {config: i for i, config in enumerate(configs)}


def main():
    import torch
    from c550_native_panel import COUNTERS
    from c550_source_candidates import quality, trace_pair
    from operator_pmu_control import sample_pmu
    from perf_modeler.c550_harness.operator_trace import extract_invocations

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-packing", action="store_true")
    packing = parser.parse_args().compare_packing
    layouts = LAYOUTS + ([(777,779,2)] if packing else [])
    stem = "row-packing" if packing else "row-loads"
    indices = compile_rows(layouts, packing, stem)
    lib = ctypes.CDLL(str(Path(stem+".so").resolve()))
    version = subprocess.run(["mxcc", "--version"], check=True, capture_output=True, text=True).stdout.strip()
    compiler = {ext: hashlib.sha256(Path(stem+"."+ext).read_bytes()).hexdigest() for ext in ("so","ll","cu")}
    props = torch.cuda.get_device_properties(0)
    result = dict(device=props.name, uuid=str(props.uuid), compiler_version=version, sha256=compiler,
                  captured_at=datetime.now(timezone.utc).isoformat(), rows=ROWS, wave_size=64, waves_per_cta=WAVES,
                  cases=[])
    stream = torch.cuda.current_stream().cuda_stream
    flush = torch.empty(32 * 1024**2, dtype=torch.uint8, device="cuda")
    def cold():
        flush.fill_(1)
        torch.cuda.synchronize()
    for n, stride, offset in layouts:
        values = torch.randn(ROWS,n,generator=torch.Generator().manual_seed(97214+n))
        space = torch.empty(ROWS*stride+offset, device="cuda")
        logical = torch.as_strided(space, (ROWS,n), (stride,1), offset)
        logical.copy_(values)
        oracle = values.double().mean(-1).float()
        eager = logical.mean(-1)
        output = torch.empty(ROWS, dtype=torch.float32, device="cuda")
        ops, records = {}, {}
        for v, kind in variants(packing):
            name = f"{kind}-v{v}"
            fn = getattr(lib, "launch_" + str(indices[(n,stride,v,kind)]))
            fn.argtypes = [ctypes.c_void_p]*3
            fn.restype = ctypes.c_int
            def run(fn=fn):
                rc = fn(logical.data_ptr(), output.data_ptr(), stream)
                if rc:
                    raise RuntimeError(f"MACA launch error {rc}")
            output.fill_(float("nan"))
            run()
            measured = output.cpu()
            precision = dict(atol=2e-5, rtol=1e-5)
            records[name] = dict(width=v, form=kind, vs_fp64=quality(measured,oracle,precision),
                                 vs_eager=quality(output,eager,precision))
            ops[name] = run
        markers, trace = trace_pair(ops, 7)
        activities = extract_invocations(trace, [m for names in markers.values() for m in names])
        for name, run in ops.items():
            records[name]["invocations"] = [activities[tag] for tag in markers[name]]
            records[name]["pmu"] = sample_pmu(torch, run, cold, 3, metrics=COUNTERS)
        result["cases"].append(dict(n=n,stride=stride,offset=offset,base_byte_mod128=logical.data_ptr()%128,
                                    variants=records))
        print(n,stride,offset,flush=True)
        with gzip.open(stem+"-97214-raw.json.gz","wt") as f:
            json.dump(result,f,separators=(",",":"))


if __name__ == "__main__":
    main()
