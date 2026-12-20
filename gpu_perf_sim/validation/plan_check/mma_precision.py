"""Numerical diagnostics only. No timings, plan substitution, or model feedback.

The single-wave reference does not import the production matrix emitter. Its
two inputs are packed independently on the host as rows of 16 BF16 elements.
Compare exact dyadic arithmetic, the native operation and four nonnegative
products on the same original signed inputs. The last is a different program.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gpu_perf_sim.validation.plan_check.backend import compile_kernel, run_kernel
from gpu_perf_sim.validation.plan_check.diagnose import unpack
from gpu_perf_sim.validation.plan_check.experiment import bf16_bits, check_output, inputs
from gpu_perf_sim.validation.plan_check.freeze import CASES, digest, encode, write_new
from gpu_perf_sim.validation.plan_check.verify_isa import verify

_TYPES = """
#include <mc_runtime.h>
#include <stdint.h>
using F = uint32_t __attribute__((ext_vector_type(2)));
using C = float __attribute__((ext_vector_type(4)));
extern "C" __global__ __launch_bounds__(64)
void plan_kernel(const void* A, const void* B, void* Out) {
    const int t = threadIdx.x;
    const int packet = (t % 16) * 4 + t / 16;
"""
_ATOM = _TYPES + """
    const int i = blockIdx.x * 64 + packet;
    F a = static_cast<const F*>(A)[i];
    F b = static_cast<const F*>(B)[i];
    C c = static_cast<const C*>(B)[gridDim.x * 32 + i];
    static_cast<C*>(Out)[i] = __builtin_mxc_mma_16x16x16bf16(b, a, c);
}
"""
_REPLAY = _TYPES + """
    const int row = blockIdx.y * 16 + t % 16;
    const int col = blockIdx.x * 16 + t % 16;
    C c = {};
    #pragma unroll 1
    for (int s = 0; s < Steps; ++s) {
        F a = static_cast<const F*>(A)[(row * Steps + s) * 4 + t / 16];
        F b = static_cast<const F*>(B)[(col * Steps + s) * 4 + t / 16];
        c = __builtin_mxc_mma_16x16x16bf16(b, a, c);
    }
    static_cast<C*>(Out)[row * (gridDim.x * 4) + blockIdx.x * 4 + t / 16] = c;
}
"""


def atom_inputs():
    # (kind, +term index, -term index, exponent). Test every ordered pair.
    samples = [("pair", i, j, 0) for i in range(16) for j in range(16) if i != j]
    for exponent in range(-4, 5):
        for kind in ("one", "same", "pair", "pos_acc", "neg_acc"):
            samples.append((kind, 0, 1, exponent))
    a = np.zeros((len(samples), 16, 16), dtype=np.float32)
    b = np.zeros_like(a)
    c = np.zeros_like(a)
    for index, (kind, i, j, exponent) in enumerate(samples):
        v = 2.0 ** exponent
        a[index, :, i] = 1
        b[index, :, i] = -v if kind == "pos_acc" else v
        if kind in ("pair", "same"):
            a[index, :, j] = 1
            b[index, :, j] = -v if kind == "pair" else v
        if kind in ("pos_acc", "neg_acc"):
            c[index] = -b[index, 0, i]
    return samples, a, b, c


def pack(x, *, interleave=True):
    """Pad on CPU. Two instructions consume alternating 4-element groups of each 32."""
    rows, k = x.shape
    y = np.pad(x, ((0, -rows % 16), (0, -k % 32)))
    if interleave:
        y = y.reshape(len(y), -1, 4, 2, 4).swapaxes(2, 3)
    return bf16_bits(y).tobytes()


def _run(folder, args, a, b):
    data, row = run_kernel(folder, a, b, device=args.device, rings=1, repeats=1)
    if row["pci_bus_id"].lower() != args.pci.lower():
        raise ValueError("unexpected PCI bus")
    return np.frombuffer(data, dtype=np.float32), {
        k: row[k] for k in ("pci_bus_id", "device_sha256", "a_sha256", "b_sha256", "output_sha256")
    }


def single(folder, args):
    samples, a, b, c = atom_inputs()
    meta = compile_kernel(_ATOM, folder, grid=(len(samples), 1, 1), threads=64,
                          shared_bytes=0, output_bytes=c.nbytes)
    isa = verify(folder)
    counts = meta["isa"]["instruction_counts"]
    if counts["mma"] != 1 or counts["spill_ops"] or not isa["source_verified"]:
        raise ValueError("expected one native matrix instruction without spills")
    payload = bf16_bits(a).tobytes(), bf16_bits(b).tobytes() + c.tobytes()
    raw, run = _run(folder, args, *payload)
    repeated, again = _run(folder, args, *payload)
    if run != again or not np.array_equal(raw.view("u4"), repeated.view("u4")):
        raise ValueError("unstable single instruction replay")
    exact = a.astype("d") @ b.astype("d").swapaxes(1, 2) + c
    y = raw.reshape(exact.shape)
    rows = []
    for s, ref, out in zip(samples, exact, y):
        if not (np.isfinite(out).all() and (out == out[0, 0]).all() and (ref == ref[0, 0]).all()):
            raise ValueError("lane disagreement in replicated data")
        rows.append([*s, float(ref[0, 0]), float(out[0, 0])])
    return dict(run=run, repeat_identical=True, isa=isa, counts=counts,
                columns=["kind", "first_index", "second_index", "exponent", "exact", "actual"], rows=rows)


def replay(folder, args, case):
    dims = CASES[case]
    m, n, k = (dims[key] for key in ("m", "n", "k"))
    if not dims["nt"] or k * 31**2 >= 2**24:
        raise ValueError("requires row-major operands with exact dyadic accumulation")
    a, b, rounded = inputs(case)
    x, w = unpack(a).reshape(m, k), unpack(b).reshape(n, k)
    exact = x @ w.T
    if not np.array_equal(bf16_bits(exact), rounded):
        raise ValueError("CPU references disagree")
    pad_m, pad_n = m + (-m % 16), n + (-n % 16)
    src = f"constexpr int Steps = {((k + 31) // 32) * 2};\n" + _REPLAY
    meta = compile_kernel(src, folder, grid=(pad_n // 16, pad_m // 16, 1),
                          threads=64, shared_bytes=0, output_bytes=pad_m * pad_n * 4)
    if meta["isa"]["instruction_counts"]["mma"] != 1:
        raise ValueError("expected one MMA site")
    runs = {}

    def product(key, left, right, interleave=True):
        raw, runs[key] = _run(folder, args, pack(left, interleave=interleave), pack(right, interleave=interleave))
        return raw.reshape(pad_m, pad_n)[:m, :n]

    def compare(y):
        bits = bf16_bits(y)
        return dict(fp32_mismatches=int(np.count_nonzero(y != exact)), fp32_sha256=digest(y.tobytes()),
                    bf16_sha256=digest(bits.tobytes()), bf16=check_output(bits.tobytes(), rounded))

    direct = compare(product("signed", x, w))
    reordered = compare(product("consecutive", x, w, False))
    # On these inputs every partial sum is an integer multiple of 1/256.
    # Absolute sums are bounded by k * 31**2 / 256, including this recombination.
    combined = np.zeros_like(exact)
    for sx, sw in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
        key = f"parts_{sx}_{sw}"
        piece = product(key, np.maximum(sx * x, 0), np.maximum(sw * w, 0))
        combined += (sx * sw) * piece
    return dict(case=case, runs=runs, isa=verify(folder), direct=direct, consecutive=reordered,
                separate_signs=compare(combined), reference_sha256=digest(rounded.tobytes()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--pci", required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    result = single(args.output / "atom", args)
    write_new(args.output / "atom.json", encode(result))
    for case in ("tail_nt", "square_nt"):
        record = replay(args.output / case, args, case)
        write_new(args.output / (case + ".json"), encode(record))
        print(case, record["direct"], record["separate_signs"], flush=True)


if __name__ == "__main__":
    main()
