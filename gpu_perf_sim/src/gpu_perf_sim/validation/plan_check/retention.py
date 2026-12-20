"""Paired mechanism experiment only. No prediction, search, or same-plan score.

One block computes Y[i,j] = X[i,j] / sum_k abs(X[i,k]). Both versions read
through a volatile pointer to enforce scalar loads. The extra reads can affect
ordering, compiler scheduling and caching. They are not evidence of HBM misses.
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from . import backend, verify_isa


def _shape(rows: int, width: int) -> None:
    if (type(rows) is not int or type(width) is not int or rows < 1 or width < 2
            or width & (width - 1) or width > 4096 or rows * width * 8 + 4 > 512 * 1024**2):
        raise ValueError("expected positive rows, a power-of-two width up to 4096 and buffers <=512 MiB")


def inputs(rows: int = 1024, width: int = 4096, seed: int = 1729) -> tuple[bytes, bytes, np.ndarray]:
    """Create nonzero signed FP32 pairs with row-dependent power-of-two L1 norms."""
    _shape(rows, width)
    rng = np.random.default_rng(seed)
    x = np.empty((rows, width), dtype=np.float32)
    x[:, ::2] = rng.integers(1, 64, size=(rows, width // 2), dtype=np.int16)
    x[:, 1::2] = 64 - x[:, ::2]
    x *= 2 * rng.integers(0, 2, size=x.shape, dtype=np.int8) - 1
    x *= np.exp2(rng.integers(-7, -2, (rows, 1))).astype(np.float32)
    # Integer partial sums are bounded by 32*width. The FP64 oracle does
    # not rely on the kernel's tree or on a particular order of FP32 additions.
    norm = np.abs(x).sum(axis=1, dtype=np.float64, keepdims=True)
    return x.tobytes(), bytes(4), (x / norm).astype(np.float32)


_SOURCE = r"""
#include <mc_runtime.h>
#include <math.h>
extern "C" __global__ __launch_bounds__(THREADS)
void plan_kernel(const void* A, const void* B, void* Out) {
    (void)B;
    constexpr int Count = WIDTH / THREADS;
    const int t = threadIdx.x;
    const int base = blockIdx.x * WIDTH + t;
    const volatile float* x = static_cast<const volatile float*>(A);
    float saved[Count];
    float total = 0;
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
        const float v = x[base + i * THREADS];
        if constexpr (RETAIN) saved[i] = v;
        total += fabsf(v);
    }
    #pragma unroll
    for (int d = 32; d; d >>= 1)
        total += __shfl_xor_sync(0xffffffffffffffffULL, total, d, 64);
    if constexpr (THREADS > 64) {
        __shared__ float partial[THREADS / 64];
        if ((t & 63) == 0) partial[t / 64] = total;
        __syncthreads();
        total = 0;
        #pragma unroll
        for (int w = 0; w < THREADS / 64; ++w) total += partial[w];
    }
    __syncthreads();
    const float inv = 1.0f / total;
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
        const int at = base + i * THREADS;
        const float v = RETAIN ? saved[i] : x[at];
        static_cast<float*>(Out)[at] = v * inv;
    }
}
"""


def _inspect(directory: Path, meta: dict, width: int, threads: int, retain: bool) -> dict:
    check = verify_isa.verify(directory)
    lines = (directory / "device.s").read_text().splitlines()
    def positions(mnemonic: str) -> list[int]:
        return [i for i, line in enumerate(lines, 1) if re.match(r"^\s*" + mnemonic + r"\b", line)]

    barriers = positions("barrier")
    shuffles = positions("sm_bperm_b32")
    shared_reads, shared_writes = positions(r"lds_\w+"), positions(r"sts_\w+")
    split = barriers[-1] if barriers else 0
    loads, stores = positions("ldg_b32"), positions("stg_b32")
    before, after = [n for n in loads if n < split], [n for n in loads if n > split]
    count = width // threads
    isa = meta["isa"]["instruction_counts"]
    checks = {
        "linked_image": check["source_verified"] or check["verified"],
        "resources": meta["runnable"] and not meta["private_bytes"] and not isa["spill_ops"]
                     and meta["static_shared_bytes"] == (16 if threads == 256 else 0),
        "row_reduction": len(barriers) == (2 if threads == 256 else 1)
                         and len(shuffles) == isa["bperm"] == 6 and shuffles[-1] < barriers[0],
        "shared_merge": (len(barriers) == 2 and bool(shared_reads) and bool(shared_writes)
                         and shared_writes[-1] < barriers[0] < shared_reads[0] <= shared_reads[-1] < split)
                        if threads == 256 else not (shared_reads or shared_writes),
        "first_pass": len(before) == count and bool(shuffles) and before[-1] < shuffles[0],
        "second_pass": len(after) == (0 if retain else count),
        "global_ops": isa["ldg"] == len(loads) and isa["stg"] == len(stores) == count
                      and all(n > split for n in stores),
    }
    return {"verified": all(checks.values()), "checks": checks, "image": check,
            "barrier_lines": barriers, "shuffle_lines": shuffles,
            "shared_load_lines": shared_reads, "shared_store_lines": shared_writes,
            "loads_with_sysc_devc": sum("sysc devc" in lines[i - 1] for i in loads),
            "first_load_lines": before, "second_load_lines": after,
            "store_lines": stores, "binary": meta}


def compile_pair(directory: Path, *, rows: int = 1024, width: int = 4096, threads: int = 256) -> dict:
    """Compile offline and check both variants. Only time a verified pair."""
    _shape(rows, width)
    if type(threads) is not int or threads not in (64, 256) or not 2 <= width // threads <= 64:
        raise ValueError("expected 64 or 256 threads with 2 to 64 scalars per thread")
    pair = {}
    for variant in ("retain", "reload"):
        retain = variant == "retain"
        root = Path(directory) / variant
        source = (_SOURCE.replace("WIDTH", str(width)).replace("THREADS", str(threads))
                  .replace("RETAIN", "true" if retain else "false"))
        meta = backend.compile_kernel(source, root, grid=(rows, 1, 1), threads=threads,
                                      shared_bytes=0, output_bytes=4 * rows * width)
        pair[variant] = _inspect(root, meta, width, threads, retain)
    return {"scope": "paired_mechanism_only", "rows": rows, "width": width, "threads": threads,
            "elements_per_thread": width // threads, "verified": all(r["verified"] for r in pair.values()),
            "limitations": "Volatile scalar loads on both paths constrain scheduling. Global loads may hit cache.",
            **pair}


def compile_shared(directory: Path) -> dict:
    """Additional fixed-geometry control with observable, scalar shared traffic."""
    rows, width, threads = 1024, 4096, 256
    root = Path(directory) / "shared"
    src = (_SOURCE.replace("WIDTH", str(width)).replace("THREADS", str(threads))
           .replace("RETAIN", "true")
           .replace("float saved[Count];", "extern __shared__ volatile float saved[];")
           .replace("saved[i]", "saved[t + i * 256]"))
    meta = backend.compile_kernel(src, root, grid=(rows, 1, 1), threads=threads,
                                  shared_bytes=width * 4, output_bytes=4 * rows * width)
    info = _inspect(root, meta, width, threads, True)
    # In addition to the shared tree, the two sweeps write and read 16 words per lane.
    barriers = info["barrier_lines"]
    loads = info["shared_load_lines"]
    stores = info["shared_store_lines"]
    info["checks"]["shared_merge"] = (
        len(barriers) == 2 and len(stores) == 17 and stores[-1] < barriers[0]
        and any(barriers[0] < p < barriers[1] for p in loads)
        and sum(p > barriers[1] for p in loads) == 16 and meta["dynamic_shared_bytes"] == width * 4
    )
    info["verified"] = all(info["checks"].values())
    info["limitation"] = "Scalar volatile shared transfers. The planned shared vector width is 16 bytes."
    return info
