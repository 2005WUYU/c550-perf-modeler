"""Profile the SDK's one-member TN-group specialization and the selected MACA panel."""
import argparse
import ctypes
import gzip
from hashlib import sha256
import gzip
import json
from pathlib import Path
import subprocess

from c550_grouped_pipeline_98731 import render_grouped
from c550_pipeline_98731 import capture


def compile_sdk(source):
    sdk = Path("/opt/maca/include/mctlass")
    header = next(sdk.rglob("maca_group_mma_multistage_bf16_and_fp16_tn_128x128x128.h"))
    so = Path("mctlass-tn-panel.so").resolve()
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    command = ["mxcc", f"-gcc-version={gcc}", "-x", "maca", "-std=c++17", "-O3", "-shared", "-fPIC",
               str(source), "-lmcruntime", "-o", str(so)]
    subprocess.run(command, check=True)
    metadata = {"command": command, "binary_sha256": sha256(so.read_bytes()).hexdigest(),
                "specialized_header": str(header), "header_sha256": sha256(header.read_bytes()).hexdigest(),
                "cta": [128, 128, 128], "wave": [64, 64, 128], "api_stages": 2, "spatial_slices": 4}
    return ctypes.CDLL(str(so)).launch_tn_panel, metadata


def bind_group(entry, x, weight, out):
    import torch
    m, k = x.shape
    n = weight.shape[0]
    dims = torch.tensor([m, n, k], device=x.device, dtype=torch.int32)
    ptrs = torch.tensor([x.data_ptr(), weight.data_ptr(), out.data_ptr()], device=x.device, dtype=torch.int64)
    strides = torch.tensor([k, k, n], device=x.device, dtype=torch.int64)
    stream = torch.cuda.current_stream().cuda_stream

    def invoke():
        # Keep all three descriptors alive across launches on their owning stream.
        status = entry(dims.data_ptr(), ptrs.data_ptr(), strides.data_ptr(), m, n, k, stream)
        if status:
            raise RuntimeError(f"mcTlass grouped GEMM returned {status}")
    return {"mctlass_tn": invoke}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    entry, metadata = compile_sdk(Path(__file__).with_name("operator_mctlass_gemm.cu").resolve())
    entry.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    entry.restype = ctypes.c_int
    # Some SDK event channels leave mcErrorNotPermitted in the runtime's
    # thread-local last-error slot after a counter read. Preserve that result
    # with the counter sample so it cannot be attributed to the next kernel.
    runtime = ctypes.CDLL("libmcruntime.so")

    def counter_status():
        previous = runtime.mcGetLastError()
        if previous not in (0, 800):
            raise RuntimeError(f"MCPTI replay left runtime error {previous}")
        return previous

    capture(args.plan, args.output, emit_source=render_grouped, tag="mctlass-tn", after_pmu=counter_status,
            extra_programs=lambda x, w, out: bind_group(entry, x, w, out))
    with gzip.open(args.output, "rt") as stream:
        raw = json.load(stream)
    with gzip.open(args.output, "wt") as stream:
        json.dump({**raw, "sdk": metadata}, stream, separators=(",", ":"))
