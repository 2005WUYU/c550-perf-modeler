"""BF16 mcBLAS comparison under the validation harness's timing protocol.

The library controls its own launch geometry. This is an external implementation
of the same math, never evidence of the selected plan's execution time.
"""
from __future__ import annotations

import json
from pathlib import Path

from .backend import _build_executable, _check, _HARNESS, _MAX_BYTES, _run


def compile_library(directory: Path, *, m: int, n: int, k: int, nt: bool) -> dict:
    """Build a row-major C[m,n] = A[m,k] @ B[k,n] or A @ B[n,k].T reference."""
    for key, size in (("m", m), ("n", n), ("k", k)):
        _check(size, 1, 2**31 - 1, key)
    if type(nt) is not bool:
        raise ValueError("nt must be bool")
    if 2 * (m * k + k * n + m * n) > _MAX_BYTES:
        raise ValueError("matrix buffers exceed 512 MiB")
    directory = Path(directory).resolve()
    directory.mkdir(exist_ok=True, parents=True)
    if any(directory.iterdir()):
        raise ValueError("compile directory must be empty")
    source = (
        f"constexpr int M={m}, N={n}, K={k};\n"
        f"constexpr bool NT={'true' if nt else 'false'};\n"
        + _BLAS
    )
    wrapper = (
        '#include "gpu_perf_sim/hw_probe/adapters/maca.hpp"\n'
        '#include "kernel.cuh"\n'
        f"constexpr size_t output_bytes={2*m*n}, cap={_MAX_BYTES};\n"
        + _HARNESS.substitute(_LIBRARY_HOOKS)
    )
    meta = {
        **_build_executable(directory, source, wrapper, link_flags=("-lmcblas",)),
        "entry": "mcblasGemmEx", "role": "external_reference",
        "m": m, "n": n, "k": k, "nt": nt,
        "a_bytes": 2*m*k, "b_bytes": 2*n*k, "output_bytes": 2*m*n,
        "dtype": "bf16", "accumulation_dtype": "fp32", "algorithm": "MCBLAS_GEMM_DEFAULT",
        "device_sha256": None, "runnable": True, "reasons": [],
    }
    (directory / "compile.json").write_text(json.dumps(meta, indent=2))
    return meta


def run_library(directory: Path, a: bytes, b: bytes, *, device: int,
                rings: int, repeats: int = 9) -> tuple[bytes, dict]:
    """Execute the external implementation with the exact same ring/stream batching."""
    output, report = _run(directory, a, b, device=device, rings=rings, repeats=repeats, entry="mcblasGemmEx")
    report["role"] = "external_reference"
    return output, report


_BLAS = r"""
#include <mcblas/mcblas.h>
#include <stdexcept>

namespace {
void check_blas(mcblasStatus_t status) {
    if (status != MCBLAS_STATUS_SUCCESS)
        throw std::runtime_error("mcBLAS error " + std::to_string(int(status)));
}

struct Reference {
    mcblasHandle_t handle{};
    int version = 0;
    explicit Reference(mcStream_t stream) {
        check_blas(mcblasCreate(&handle));
        check_blas(mcblasSetStream(handle, stream));
        check_blas(mcblasGetVersion(handle, &version));
    }
    ~Reference() { (void)mcblasDestroy(handle); }

    void execute(const void* a, const void* b, void* out) const {
        // Column-major call computes C^T. Physical B[n,k] becomes a k-by-n
        // column-major matrix and needs OP_T with leading dimension k.
        const float alpha = 1.0f, beta = 0.0f;
        check_blas(mcblasGemmEx(handle, NT ? MCBLAS_OP_T : MCBLAS_OP_N,
            MCBLAS_OP_N, N, M, K, &alpha,
            b, MACA_R_16BF, NT ? K : N, a, MACA_R_16BF, K, &beta,
            out, MACA_R_16BF, N, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT));
    }
};
}
"""

_LIBRARY_HOOKS = {
    "setup": r"""    if (a.size() != 2ULL*M*K || b.size() != 2ULL*N*K)
        throw std::runtime_error("invalid BF16 input size");
    Reference reference(stream.raw());""",
    "dispatch": "        reference.execute(s.a, s.b, s.out);",
    "evidence": r"""        << ",\"mcblas_version\":" << reference.version
        << ",\"m\":" << M << ",\"n\":" << N << ",\"k\":" << K
        << ",\"nt\":" << (NT ? "true" : "false")""",
}
