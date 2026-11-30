"""Locate incorrect aligned BF16 copies in the shared panel and realize matched safe BSM lowerings."""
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

# Modes are part of the compiler record. The original flag and pointer algebra stay intact in mode zero.
MODES = {"original": 0, "partial_via_register": 1, "always_issue": 2, "reverse_permutation": 3}

LOAD = """
        const int physical_vector = i % vectors;
        const int permuted_vector = source_vector<vectors, Xor>(row, physical_vector);
        const int source_index = Layout == 3 ? physical_vector : permuted_vector;
        const int destination_index = Layout == 3 ? permuted_vector : physical_vector;
        int col = first_k + 8 * source_index;
        Word* dest = shared + 8 * (row * vectors + destination_index);
        if constexpr (Layout == 2 && Direct) {
            if (total_k % 8 == 0) {
                const bool valid = first_row + row < logical_rows && col + 7 < total_k;
                const Word* ptr = valid ? src + static_cast<long long>(first_row + row) * total_k + col
                                        : reinterpret_cast<const Word*>(bsm_zero_vector);
                __builtin_mxc_ldg_b128_bsm(dest, const_cast<Word*>(ptr), 0, -1, true, true, false, true);
                continue;
            }
        }
"""
DIRECT = """
            if constexpr (Direct) {
                if (Layout != 1 || (first_k + Width <= total_k && first_row + Rows <= logical_rows))
                    __builtin_mxc_ldg_b128_bsm(dest, global, 0, -1, true, true, false, true);
                else {
                    Vector16 value = *reinterpret_cast<const volatile Vector16*>(global);
                    *reinterpret_cast<volatile Vector16*>(dest) = value;
                }
            }
"""
SNAPSHOT = """
template<int Width, bool Xor, int Layout>
__global__ void snapshot_panel(const Word* src, Word* out, int logical_rows, int k, int first_k) {
    extern __shared__ __align__(16) unsigned char bytes[];
    Word* values = reinterpret_cast<Word*>(bytes);
    for (int i=threadIdx.x; i<64*Width; i+=blockDim.x) values[i]=0xffff;
    __syncthreads();
    fill_panel<64, Width, 512, Xor, true, false, Layout>(src, values, 0, first_k, logical_rows, k);
    __builtin_mxc_arrive(64);
    __syncthreads();
    for (int i=threadIdx.x; i<64*Width; i+=blockDim.x) out[i]=values[i];
}
"""


def render(archive, plans):
    with tarfile.open(archive) as tar:
        source = lower_source(tar.extractfile("scripts/operator_native_panel.cu").read().decode())
    old_load = """        int col = first_k + 8 * source_vector<vectors, Xor>(row, i % vectors);
        Word* dest = shared + 8 * i;"""
    old_direct = """            if constexpr (Direct)
                __builtin_mxc_ldg_b128_bsm(dest, global, 0, -1, true, true, false, true);"""
    edits = (("using Acc =", "__device__ __align__(16) unsigned int bsm_zero_vector[4] = {};\nusing Acc ="),
             ("bool Direct, bool PackedZero>", "bool Direct, bool PackedZero, int Layout>"),
             ("bool PackedZero = false>", "bool PackedZero = false, int Layout = 0>"),
             (old_load, LOAD), (old_direct, DIRECT))
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError("Original panel did not match " + old)
        source = source.replace(old, new)
    source = source.replace("Move == DirectToShared, PackedZero>", "Move == DirectToShared, PackedZero, Layout>")
    source += SNAPSHOT
    selectors = []
    for width in (64, 128):
        for xor in (False, True):
            for name, layout in MODES.items():
                index = len(selectors)
                selectors.append((width, xor, name))
                source += f"""
extern "C" int snapshot_{index}(const Word* x, Word* out, int rows, int k, int first_k, mcStream_t s) {{
    snapshot_panel<{width},{int(xor)},{layout}><<<1,512,{64*width*2},s>>>(x,out,rows,k,first_k);
    return mcGetLastError();
}}
"""
    index = 0
    groups = []
    for case in plans["cases"]:
        group = {}
        plan = case["implementations"]["selected"]
        for name, layout in MODES.items():
            cfg = [*plan["configuration"], layout]
            tm, tn, tk, threads, stages = cfg[:5]
            m, n, k = cfg[9:12]
            grid = ((m + tm - 1) // tm) * ((n + tn - 1) // tn)
            channel_arg = ",const Word* channel" if cfg[8] == 3 else ""
            channel_val = ",channel" if cfg[8] == 3 else ""
            template = ",".join(map(str, cfg))
            source += f"""
extern "C" int launch_{index}(const Word* x,const Word* w, Word* out,
                             int m,int n,int k,mcStream_t stream{channel_arg}) {{
    native_panel<{template}><<<{grid},{threads},{(tm+tn)*tk*2*stages},stream>>>(x,w,out,m,n,k{channel_val});
    return mcGetLastError();
}}
"""
            group[name] = (index, None, cfg, plan)
            index += 1
        groups.append(group)
    return source, selectors, groups


def inspect_snapshots(torch, lib, selectors):
    # A unique 16-bit value for every element within the input. The tail has 96 of 128 elements.
    k = 352
    inputs = torch.arange(1, 64*k+1, dtype=torch.int32).to(torch.int16).cuda()
    output = torch.empty(64*128, dtype=torch.int16, device="cuda")
    results = []
    for idx, (width, xor, name) in enumerate(selectors):
        f = getattr(lib, "snapshot_" + str(idx))
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        f.restype = ctypes.c_int
        for rows in (3, 64):
            for first in (0, (k // width)*width):
                status = f(inputs.data_ptr(), output.data_ptr(), rows, k, first, torch.cuda.current_stream().cuda_stream)
                if status:
                    raise RuntimeError(f"Panel snapshot launch returned {status}")
                results.append({"width": width, "xor": xor, "mode": name, "valid_rows": rows,
                                "k": k, "first_k": first, "image": output[:64*width].cpu().tolist()})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "manifest", "plans", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    import torch
    from c550_native_epilogues import run_case
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    manifest = json.loads(args.manifest.read_bytes())
    source, selectors, groups = render(args.archive, json.loads(args.plans.read_bytes()))
    stem = "bsm-layout"
    Path(stem + ".cu").write_text(source)
    options = ["mxcc", "-gcc-version=11", "-x", "maca", "-std=c++17", "-O3"]
    subprocess.run(options + ["-shared", "-fPIC", stem + ".cu", "-lmcruntime", "-o", stem + ".so"], check=True)
    subprocess.run(options + ["-maca-device-only", "-emit-llvm", "-S", stem + ".cu", "-o", stem + ".ll"], check=True)
    lib = ctypes.CDLL(str(Path(stem + ".so").resolve()))
    flush = torch.empty(32*1024**2, dtype=torch.uint8, device="cuda")
    prop = torch.cuda.get_device_properties(0)
    results = {"captured_at": datetime.now(timezone.utc).isoformat(), "uuid": str(prop.uuid), "device": prop.name,
               "binary_sha": hashlib.sha256(Path(stem + ".so").read_bytes()).hexdigest(),
               "snapshots": inspect_snapshots(torch, lib, selectors),
               "cases": [run_case(lib, case, group, manifest["seed"] + i, flush, 11)
                         for i, (case, group) in enumerate(zip(manifest["cases"], groups))]}
    with gzip.open(args.out, "wt") as f:
        json.dump(results, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
