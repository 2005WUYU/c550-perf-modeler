"""CPU tests for the external BF16 comparison. No MACA runtime is invoked."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from gpu_perf_sim.validation.plan_check import backend, library


def test_reject_invalid_reference_geometry_before_compiling(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "_build_executable", lambda *a, **k: pytest.fail("unexpected compilation"))
    for shape in [(2, 0, 3, False), (1, 2, 3, 1), (65536, 65536, 2, True)]:
        with pytest.raises(ValueError):
            library.compile_library(tmp_path, m=shape[0], n=shape[1], k=shape[2], nt=shape[3])


@pytest.mark.parametrize("nt", [False, True])
def test_reference_operand_order_and_strides_on_cpu(tmp_path, nt, monkeypatch):
    """Exercise the emitted wrapper against a tiny, independent column-major mock."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")

    def capture(directory, source, wrapper, *, link_flags):
        (directory / "kernel.cuh").write_text(source)
        return {}

    monkeypatch.setattr(library, "_build_executable", capture)
    library.compile_library(tmp_path, m=2, n=3, k=5, nt=nt)
    (tmp_path / "mcblas").mkdir()
    (tmp_path / "mcblas/mcblas.h").write_text(r"""
#include <cassert>
using mcStream_t = int;
using mcblasHandle_t = int;
using mcblasStatus_t = int;
enum { MCBLAS_STATUS_SUCCESS, MCBLAS_OP_N, MCBLAS_OP_T, MACA_R_16BF, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT };
int mcblasCreate(int*) { return 0; }
int mcblasSetStream(int, int) { return 0; }
int mcblasGetVersion(int, int*) { return 0; }
int mcblasDestroy(int) { return 0; }
int mcblasGemmEx(int, int ta, int tb, int m, int n, int k, const float* alpha,
                 const void* av, int at, int lda, const void* bv, int bt, int ldb,
                 const float* beta, void* cv, int ct, int ldc, int acc, int algo) {
    assert(m==3 && n==2 && k==5 && *alpha==1 && *beta==0 && tb==MCBLAS_OP_N);
    assert(lda==(ta==MCBLAS_OP_T ? k : m) && ldb==k && ldc==m);
    assert(at==MACA_R_16BF && bt==at && ct==at && acc==MCBLAS_COMPUTE_32F && algo==MCBLAS_GEMM_DEFAULT);
    auto a = static_cast<const int*>(av), b = static_cast<const int*>(bv);
    auto c = static_cast<int*>(cv);
    for (int j=0;j<n;++j)
        for (int i=0;i<m;++i)
            for (int t=0;t<k;++t)
                c[i+j*ldc] += a[ta==MCBLAS_OP_T ? t+i*lda : i+t*lda] * b[t+j*ldb];
    return 0;
}
""")
    (tmp_path / "main.cpp").write_text(r"""
#include "kernel.cuh"
int main() {
    int a[M*K], b[N*K], c[M*N]={};
    for(int i=0;i<M*K;++i) a[i]=i+1;
    for(int t=0;t<K;++t)
        for(int j=0;j<N;++j) b[NT?j*K+t:t*N+j]=1+3*t+j;
    Reference(0).execute(a,b,c);
    for(int i=0;i<M;++i) for(int j=0;j<N;++j) {
        int expected=0;
        for(int t=0;t<K;++t) expected+=a[i*K+t]*(1+3*t+j);
        assert(c[i*N+j]==expected);
    }
}
""")
    subprocess.run([compiler, "-I.", "main.cpp", "-o", "cpu_test"], cwd=tmp_path, check=True)
    subprocess.run([str(tmp_path / "cpu_test")], cwd=tmp_path, check=True)


def test_reference_offline_build_and_measurement_entry_guard(tmp_path, monkeypatch):
    if not backend.DEFAULT_MXCC_PATH.exists() or not Path("/opt/maca/lib/libmcblas.so").is_file():
        pytest.skip("offline integration requires MACA and mcBLAS")
    meta = library.compile_library(tmp_path, m=2, n=3, k=5, nt=True)
    assert meta == json.loads((tmp_path / "compile.json").read_text())
    assert meta["role"] == "external_reference" and meta["device_sha256"] is None
    assert meta["output_bytes"] == 12
    monkeypatch.setattr(backend.subprocess, "run", lambda *a, **k: pytest.fail("unexpected device invocation"))
    with pytest.raises(ValueError, match="input length"):
        library.run_library(tmp_path, b"a"*19, b"b"*30, device=0, rings=1)
    with pytest.raises(ValueError, match="wrong measurement entry"):
        backend.run_kernel(tmp_path, b"a"*20, b"b"*30, device=0, rings=1)
