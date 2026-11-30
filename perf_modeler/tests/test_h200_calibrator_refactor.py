"""
End-to-End Compilation, Static Audit, Defect-Fix Regression & Stage-2 Modeler
Integration Tests for the Refactored H200 (`sm_90a`) GPU Perf Calibrator.

Covers:
  1. Static HAL & PTX hygiene audit (0 inline PTX leaks, 0 hardcoded warp=32 masks
     in `probes/` & `runner/`, 100% operand alignment across all PTX blocks).
  2. Full C++17 host-stub compilation + linking of ALL 17 `.cu` translation units
     via `clang++ -std=c++17 -Wall -Wextra -Werror` under BOTH:
       - NVIDIA Hopper (`sm_90a`, `hal::kWaveSize == 32`)
       - MetaX MACA (`xcore1002`, `-DCALIB_FORCE_METAX_MACA=1`, `hal::kWaveSize == 64`)
  3. Direct C++ execution tests verifying:
       - Defect 5: Sattolo single-cycle random permutation (Hamiltonian cycle of length N)
       - Defect 8: `AdaptiveSweeper` second-order slope knee detection & local refinement
       - Defect 4C & 6: `run_calibrated_multi_metric<K>` median immunity to last-round outliers
       - Full `--suite all --quick` execution producing Spec 7.2 JSON, per-probe telemetry,
         IBGDA simulated BAR labeling, and `calibrated_model_summary`.
  4. Static ISA/SASS verifier (`scripts/verify_isa.py` & `scripts/verify_sass.py`):
     100% template-instance enforcement across all 80 `__global__` kernels.
  5. `fitters.h200_profile_fitter` -> `modeler` (`PerfModelingPlatform`) end-to-end
     5D strategy optimization on H200 calibrated `HardwareProfile`.
"""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts import verify_isa, verify_sass  # noqa: E402
from fitters.h200_profile_fitter import build_hardware_profile_from_calibrator_json  # noqa: E402
import modeler  # noqa: E402
from perf_modeler.catalog import generate_operator_configs  # noqa: E402


CU_SOURCES = [
    "runner/main.cu",
    "probes/01_compute/single_isa_bench.cu",
    "probes/01_compute/sfu_bench.cu",
    "probes/01_compute/tensor_core_bench.cu",
    "probes/01_compute/pipeline_concurrency_bench.cu",
    "probes/01_compute/roofline_sweep_bench.cu",
    "probes/02_memory/hierarchy_topology_bench.cu",
    "probes/02_memory/access_matrix_bench.cu",
    "probes/02_memory/data_hazards_bench.cu",
    "probes/02_memory/special_patterns_bench.cu",
    "probes/03_movement/intra_sm_movement_bench.cu",
    "probes/03_movement/tma_bench.cu",
    "probes/03_movement/dma_and_overlap_bench.cu",
    "probes/04_interconnect_rdma/intra_and_nvlink_bench.cu",
    "probes/04_interconnect_rdma/ptx_rdma_and_consistency_bench.cu",
    "probes/05_consistency_atomics/fences_and_orderings_bench.cu",
    "probes/05_consistency_atomics/atomics_full_suite_bench.cu",
]


MOCK_CUDA_RUNTIME_H = r"""#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

#define CUDART_VERSION 12040
#define CUDA_VERSION   12040

#define __global__
#define __device__
#define __host__
#define __constant__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __grid_constant__
#define __align__(n) alignas(n)

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
};

struct alignas(16) uint4 { unsigned int x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };

inline constexpr uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) {
    return uint4{x, y, z, w};
}
inline constexpr float4 make_float4(float x, float y, float z, float w) {
    return float4{x, y, z, w};
}

inline thread_local dim3 threadIdx{0, 0, 0};
inline thread_local dim3 blockIdx{0, 0, 0};
inline thread_local dim3 blockDim{1, 1, 1};
inline thread_local dim3 gridDim{1, 1, 1};

inline void __syncthreads() {}
inline void __threadfence() {}
inline void __threadfence_block() {}
inline void __threadfence_system() {}
inline float __sinf(float x) { return std::sin(x); }
inline float __cosf(float x) { return std::cos(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline long long clock64() {
    static thread_local long long c = 10000;
    c += 2048;
    return c;
}
template <typename T> inline T __ldg(const T* p) { return *p; }
inline int __shfl_xor(int v, int, int = 32) { return v; }
inline int __shfl(int v, int, int = 32) { return v; }
inline int __shfl_up(int v, unsigned int, int = 32) { return v; }

template <typename T>
inline T atomicAdd(T* addr, T val) { T old = *addr; *addr += val; return old; }
template <typename T>
inline T atomicCAS(T* addr, T cmp, T val) { T old = *addr; if (old == cmp) *addr = val; return old; }

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorPeerAccessAlreadyEnabled = 704
};

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3
};

struct cudaDeviceProp {
    char name[256];
    int major;
    int minor;
    int multiProcessorCount;
    int warpSize;
    int maxThreadsPerMultiProcessor;
    int maxThreadsPerBlock;
    int regsPerMultiprocessor;
    size_t sharedMemPerMultiprocessor;
    size_t sharedMemPerBlock;
    size_t sharedMemPerBlockOptin;
    int l2CacheSize;
    size_t totalGlobalMem;
    int memoryBusWidth;
    int clockRate;
};

using cudaStream_t = void*;
using cudaEvent_t = int*;
using cudaArray_t = void*;
using cudaTextureObject_t = unsigned long long;

enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8
};

#define cudaStreamNonBlocking 0x01
#define cudaHostAllocMapped   0x02
#define cudaHostRegisterPortable 0x01

struct cudaChannelFormatDesc { int x, y, z, w, f; };
template <typename T>
inline cudaChannelFormatDesc cudaCreateChannelDesc() { return {32, 32, 32, 32, 0}; }

enum cudaResourceType { cudaResourceTypeArray = 0 };
struct cudaResourceDesc {
    cudaResourceType resType;
    struct { struct { cudaArray_t array; } array; } res;
};
enum cudaTextureAddressMode { cudaAddressModeClamp = 1 };
enum cudaTextureFilterMode { cudaFilterModeLinear = 1 };
enum cudaTextureReadMode { cudaReadModeElementType = 0 };
struct cudaTextureDesc {
    cudaTextureAddressMode addressMode[3];
    cudaTextureFilterMode filterMode;
    cudaTextureReadMode readMode;
    int normalizedCoords;
};

template <typename T>
inline T tex2D(cudaTextureObject_t, float, float) { return T{}; }

inline const char* cudaGetErrorString(cudaError_t) { return "cudaSuccess"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* count) { *count = 1; return cudaSuccess; }
inline cudaError_t cudaDriverGetVersion(int* v) { *v = 12040; return cudaSuccess; }
inline cudaError_t cudaRuntimeGetVersion(int* v) { *v = 12040; return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }

inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int) {
    std::memset(prop, 0, sizeof(*prop));
#if defined(CALIB_FORCE_METAX_MACA) && CALIB_FORCE_METAX_MACA
    std::snprintf(prop->name, sizeof(prop->name), "MetaX C550 Host-Stub");
    prop->major = 10; prop->minor = 2;
    prop->multiProcessorCount = 104;
    prop->warpSize = 64;
    prop->maxThreadsPerMultiProcessor = 2048;
    prop->maxThreadsPerBlock = 1024;
    prop->regsPerMultiprocessor = 65536;
    prop->sharedMemPerMultiprocessor = 65536;
    prop->sharedMemPerBlock = 65536;
    prop->sharedMemPerBlockOptin = 65536;
    prop->l2CacheSize = 8 * 1024 * 1024;
    prop->totalGlobalMem = 64ULL * 1024ULL * 1024ULL * 1024ULL;
    prop->memoryBusWidth = 4096;
    prop->clockRate = 1371000;
#else
    std::snprintf(prop->name, sizeof(prop->name), "NVIDIA H200 SXM Host-Stub");
    prop->major = 9; prop->minor = 0;
    prop->multiProcessorCount = 132;
    prop->warpSize = 32;
    prop->maxThreadsPerMultiProcessor = 2048;
    prop->maxThreadsPerBlock = 1024;
    prop->regsPerMultiprocessor = 65536;
    prop->sharedMemPerMultiprocessor = 233472;
    prop->sharedMemPerBlock = 49152;
    prop->sharedMemPerBlockOptin = 232448;
    prop->l2CacheSize = 50 * 1024 * 1024;
    prop->totalGlobalMem = 141ULL * 1024ULL * 1024ULL * 1024ULL;
    prop->memoryBusWidth = 6144;
    prop->clockRate = 1980000;
#endif
    return cudaSuccess;
}

inline size_t safe_host_alloc_bytes(size_t sz) {
    return (sz == 0) ? 16 : sz;
}

inline cudaError_t cudaMalloc(void** p, size_t sz) {
    *p = std::calloc(1, safe_host_alloc_bytes(sz));
    return *p ? cudaSuccess : static_cast<cudaError_t>(2);
}
template <typename T>
inline cudaError_t cudaMalloc(T** p, size_t sz) {
    return cudaMalloc(reinterpret_cast<void**>(p), sz);
}
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMallocHost(void** p, size_t sz) { return cudaMalloc(p, sz); }
template <typename T>
inline cudaError_t cudaMallocHost(T** p, size_t sz) {
    return cudaMalloc(reinterpret_cast<void**>(p), sz);
}
inline cudaError_t cudaHostAlloc(void** p, size_t sz, unsigned int) { return cudaMalloc(p, sz); }
template <typename T>
inline cudaError_t cudaHostAlloc(T** p, size_t sz, unsigned int flags) {
    return cudaHostAlloc(reinterpret_cast<void**>(p), sz, flags);
}
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaHostGetDevicePointer(void** pd, void* ph, unsigned int) { *pd = ph; return cudaSuccess; }
template <typename T>
inline cudaError_t cudaHostGetDevicePointer(T** pd, void* ph, unsigned int) {
    *pd = reinterpret_cast<T*>(ph);
    return cudaSuccess;
}
inline cudaError_t cudaHostRegister(void*, size_t, unsigned int) { return cudaSuccess; }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }

inline cudaError_t cudaMemset(void* p, int v, size_t sz) {
    if (p && sz > 0) {
        // Touch at most first 64 KB in host-stub mode when zeroing/filling huge virtual buffers
        const size_t n = sz > 65536 ? 65536 : sz;
        std::memset(p, v, n);
    }
    return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t sz, cudaStream_t = nullptr) {
    return cudaMemset(p, v, sz);
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t sz, cudaMemcpyKind k) {
    if (dst && src && dst != src && sz > 0) {
        const size_t n = (k == cudaMemcpyDeviceToDevice && sz > (1ULL << 20)) ? (1ULL << 20) : sz;
        std::memcpy(dst, src, n);
    }
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t sz, cudaMemcpyKind k, cudaStream_t = nullptr) {
    return cudaMemcpy(dst, src, sz, k);
}
inline cudaError_t cudaMemcpyPeerAsync(void* dst, int, const void* src, int, size_t sz, cudaStream_t = nullptr) {
    return cudaMemcpy(dst, src, sz, cudaMemcpyDeviceToDevice);
}
template <typename SymbolT>
inline cudaError_t cudaMemcpyToSymbol(SymbolT& sym, const void* src, size_t sz, size_t off = 0,
                                      cudaMemcpyKind = cudaMemcpyHostToDevice) {
    std::memcpy(reinterpret_cast<uint8_t*>(&sym) + off, src, sz);
    return cudaSuccess;
}

inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new int(1); return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.25f; return cudaSuccess; }

inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned int, int) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* lo, int* hi) { *lo = 0; *hi = -1; return cudaSuccess; }
inline cudaError_t cudaDeviceCanAccessPeer(int* can, int, int) { *can = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceEnablePeerAccess(int, unsigned int) { return cudaSuccess; }

template <typename Fn>
inline cudaError_t cudaFuncSetAttribute(Fn, cudaFuncAttribute, int) { return cudaSuccess; }

inline cudaError_t cudaMallocArray(cudaArray_t* a, const cudaChannelFormatDesc*, size_t, size_t, unsigned int = 0) {
    *a = std::calloc(1, 4096);
    return cudaSuccess;
}
inline cudaError_t cudaFreeArray(cudaArray_t a) { std::free(a); return cudaSuccess; }
inline cudaError_t cudaMemcpy2DToArray(cudaArray_t, size_t, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind) {
    return cudaSuccess;
}
inline cudaError_t cudaCreateTextureObject(
    cudaTextureObject_t* out, const cudaResourceDesc*, const cudaTextureDesc*, const void*) {
    *out = 1ULL;
    return cudaSuccess;
}
inline cudaError_t cudaDestroyTextureObject(cudaTextureObject_t) { return cudaSuccess; }

enum cudaLaunchAttributeID {
    cudaLaunchAttributeClusterDimension = 4
};
struct cudaLaunchAttributeValue {
    struct { unsigned int x, y, z; } clusterDim;
};
struct cudaLaunchAttribute {
    cudaLaunchAttributeID id;
    cudaLaunchAttributeValue val;
};
struct cudaLaunchConfig_t {
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    cudaLaunchAttribute* attrs;
    unsigned int numAttrs;
};

namespace gpucalib_host_stub {
template <typename Fn>
inline void launch_kernel(
    const char* kname, Fn&& fn,
    dim3 grid, dim3 block, size_t smem = 0, cudaStream_t stream = nullptr) {
    (void)smem; (void)stream;
    if (std::strstr(kname, "persistent_")) {
        return;
    }
    ::gridDim = grid;
    ::blockDim = block;
    if (std::strstr(kname, "scatter_sattolo_ring_kernel")) {
        const unsigned int gx = grid.x > 16 ? 16 : (grid.x == 0 ? 1 : grid.x);
        ::gridDim = dim3{gx, 1, 1};
        ::blockDim = block;
        for (unsigned int bx = 0; bx < gx; ++bx) {
            ::blockIdx = dim3{bx, 0, 0};
            for (unsigned int tx = 0; tx < block.x; ++tx) {
                ::threadIdx = dim3{tx, 0, 0};
                fn();
            }
        }
    } else if (std::strstr(kname, "l2_flush_stream_kernel")) {
        return;
    } else {
        // Execute thread (0,0,0) in block (0,0,0) with inflated gridDim to cap stride loops
        ::gridDim = dim3{grid.x < 4096 ? 4096 : grid.x, grid.y, grid.z};
        ::blockDim = block;
        ::blockIdx = dim3{0, 0, 0};
        ::threadIdx = dim3{0, 0, 0};
        fn();
    }
}
}  // namespace gpucalib_host_stub

template <typename... ExpTypes, typename... ActTypes>
inline cudaError_t cudaLaunchKernelEx(
    const cudaLaunchConfig_t* cfg, void (*kernel)(ExpTypes...), ActTypes&&... args) {
    ::gpucalib_host_stub::launch_kernel(
        "cluster_kernel",
        [&]() { kernel(static_cast<ExpTypes>(std::forward<ActTypes>(args))...); },
        cfg->gridDim, cfg->blockDim, cfg->dynamicSmemBytes, cfg->stream);
    return cudaSuccess;
}
"""

MOCK_CUDA_H = r"""#pragma once
#include <cstddef>
#include <cstdint>

enum CUresult { CUDA_SUCCESS = 0 };
using CUdeviceptr = unsigned long long;
using CUmemGenericAllocationHandle = unsigned long long;
using cuuint32_t = uint32_t;
using cuuint64_t = uint64_t;

struct alignas(64) CUtensorMap { uint64_t opaque[16]; };

enum CUtensorMapDataType {
    CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT16 = 6
};
enum CUtensorMapInterleave { CU_TENSOR_MAP_INTERLEAVE_NONE = 0 };
enum CUtensorMapSwizzle {
    CU_TENSOR_MAP_SWIZZLE_NONE = 0,
    CU_TENSOR_MAP_SWIZZLE_32B = 1,
    CU_TENSOR_MAP_SWIZZLE_64B = 2,
    CU_TENSOR_MAP_SWIZZLE_128B = 3
};
enum CUtensorMapL2promotion { CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2 };
enum CUtensorMapFloatOOBfill { CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0 };

inline CUresult cuTensorMapEncodeTiled(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
    const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
    CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill) {
    return CUDA_SUCCESS;
}

inline CUresult cuTensorMapEncodeIm2col(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
    const cuuint64_t*, const int*, const int*, cuuint32_t, cuuint32_t, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill) {
    return CUDA_SUCCESS;
}

#define CU_MEM_ALLOCATION_TYPE_PINNED 1
#define CU_MEM_LOCATION_TYPE_DEVICE 1
#define CU_MEM_HANDLE_TYPE_NONE 0
#define CU_MEM_ACCESS_FLAGS_PROT_READWRITE 3

struct CUmemLocation { int type; int id; };
struct CUmemAllocationProp {
    int type;
    int requestedHandleTypes;
    CUmemLocation location;
};
struct CUmemAccessDesc {
    CUmemLocation location;
    int flags;
};
struct CUmulticastObjectProp {
    unsigned int numDevices;
    size_t size;
    unsigned long long handleTypes;
    unsigned long long flags;
};

inline CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t, const CUmemAllocationProp*, unsigned long long) {
    *h = 1; return CUDA_SUCCESS;
}
inline CUresult cuMemRelease(CUmemGenericAllocationHandle) { return CUDA_SUCCESS; }
inline CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t sz, size_t, CUdeviceptr, unsigned long long) {
    *ptr = reinterpret_cast<CUdeviceptr>(std::calloc(1, sz == 0 ? 4096 : sz));
    return CUDA_SUCCESS;
}
inline CUresult cuMemAddressFree(CUdeviceptr ptr, size_t) {
    std::free(reinterpret_cast<void*>(ptr));
    return CUDA_SUCCESS;
}
inline CUresult cuMemMap(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) {
    return CUDA_SUCCESS;
}
inline CUresult cuMemUnmap(CUdeviceptr, size_t) { return CUDA_SUCCESS; }
inline CUresult cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) { return CUDA_SUCCESS; }
inline CUresult cuMulticastCreate(CUmemGenericAllocationHandle* h, const CUmulticastObjectProp*) {
    *h = 2; return CUDA_SUCCESS;
}
inline CUresult cuMulticastAddDevice(CUmemGenericAllocationHandle, int) { return CUDA_SUCCESS; }
inline CUresult cuMulticastBindMem(CUmemGenericAllocationHandle, size_t, CUmemGenericAllocationHandle, size_t, size_t, unsigned long long) {
    return CUDA_SUCCESS;
}
"""


def _find_matching_paren(src: str, open_idx: int) -> int:
    depth = 1
    i = open_idx + 1
    in_str = False
    esc = False
    while i < len(src) and depth > 0:
        ch = src[i]
        if esc:
            esc = False
        elif ch == "\\":
            esc = True
        elif ch == '"':
            in_str = not in_str
        elif not in_str:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
        i += 1
    return i - 1


def _extract_callee_before_launch(src: str, launch_idx: int) -> int:
    """Walk backwards from `<<<` across whitespace, balanced `<...>` templates, and `a::b` identifiers."""
    i = launch_idx - 1
    while i >= 0 and src[i].isspace():
        i -= 1
    if i >= 0 and src[i] == ">":
        angle_depth = 1
        i -= 1
        while i >= 0 and angle_depth > 0:
            if src[i] == ">":
                angle_depth += 1
            elif src[i] == "<":
                angle_depth -= 1
            i -= 1
    while i >= 0 and (src[i].isalnum() or src[i] in "_:"):
        i -= 1
    return i + 1


def transform_cuda_source_for_host_cpp(src: str) -> str:
    # 1. Replace dynamic shared memory `extern __shared__ __align__(128) uint8_t dyn_smem[];`
    src = re.sub(
        r"extern\s+__shared__\s+(?:__align__\(\d+\)\s+)?uint8_t\s+([A-Za-z0-9_]+)\s*\[\s*\]\s*;",
        r"alignas(128) static thread_local uint8_t \1[262144];",
        src,
    )
    # 2. Replace local `__shared__` declarations with `static thread_local`
    src = re.sub(r"\b__shared__\b", "static thread_local", src)

    # 3. Transform `callee<<<cfg>>>(args)` -> `(::gpucalib_host_stub::launch_kernel("callee", [&](){ callee(args); }, cfg))`
    out = []
    cursor = 0
    while True:
        idx = src.find("<<<", cursor)
        if idx == -1:
            out.append(src[cursor:])
            break
        callee_start = _extract_callee_before_launch(src, idx)
        end_triple = src.find(">>>", idx + 3)
        if end_triple == -1:
            raise ValueError(f"Unclosed <<< at offset {idx}")
        open_paren = end_triple + 3
        while open_paren < len(src) and src[open_paren].isspace():
            open_paren += 1
        if open_paren >= len(src) or src[open_paren] != "(":
            raise ValueError(f"Expected '(' after >>> at offset {end_triple}")
        close_paren = _find_matching_paren(src, open_paren)

        callee = src[callee_start:idx].strip()
        launch_cfg = src[idx + 3:end_triple].strip()
        call_args = src[open_paren + 1:close_paren].strip()
        safe_name = callee.replace('"', "").replace("\n", " ")

        out.append(src[cursor:callee_start])
        out.append(
            f'(::gpucalib_host_stub::launch_kernel("{safe_name}", '
            f"[&]() {{ {callee}({call_args}); }}, {launch_cfg}))"
        )
        cursor = close_paren + 1

    return "".join(out)


CPP_DEFECT_UNIT_TESTS = r"""
#include <cassert>
#include <cmath>
#include <cstdio>
#include <set>
#include <vector>

#include "core/adaptive_sweeper.hpp"
#include "core/benchmark_runner.hpp"
#include "hal/hal_common.cuh"

int main() {
    using namespace gpucalib;

    // 1. Defect 5 Test: Sattolo single-cycle Hamiltonian permutation (zero short sub-cycles)
    for (size_t n : {size_t(1), size_t(2), size_t(31), size_t(32), size_t(128), size_t(512), size_t(1024)}) {
        auto ring = generate_sattolo_single_cycle(n, 0x123456789abcdef0ULL);
        assert(ring.size() == n);
        std::vector<uint8_t> visited(n, 0);
        uint32_t curr = 0;
        for (size_t step = 0; step < n; ++step) {
            assert(!visited[curr]);
            visited[curr] = 1;
            curr = ring[curr];
        }
        assert(curr == 0);  // Returns to start ONLY after visiting all N nodes
    }

    // Also test device-side Sattolo ring builder with byte stride = 64B (8 u64s per node)
    {
        DeviceBuffer<uint64_t> d_ring(128 * 8);
        build_sattolo_u64_ring_on_device(d_ring.data(), 128, 8);
        uint32_t node = 0;
        std::set<uint32_t> seen;
        for (size_t step = 0; step < 128; ++step) {
            seen.insert(node);
            uint64_t next_u64_idx = d_ring.data()[static_cast<size_t>(node) * 8ull];
            assert(next_u64_idx % 8ull == 0ull);
            node = static_cast<uint32_t>(next_u64_idx / 8ull);
        }
        assert(seen.size() == 128 && node == 0);
    }

    // 2. Defect 8 Test: AdaptiveSweeper second-order knee detection & automatic local refinement
    {
        auto cands = build_aligned_geometric_grid(8192, 1048576, /*steps_per_octave=*/8, /*align_quantum=*/512);
        AdaptiveSweepOptions opts;
        opts.enabled = true;
        opts.coarse_stride = 4;
        opts.max_refinement_depth = 3;
        struct SamplePt { size_t bytes; double lat_cyc; };
        auto swp = run_adaptive_table_sweep(
            cands,
            opts,
            [](size_t bytes) -> SamplePt {
                return SamplePt{bytes, (bytes <= 32768) ? 30.0 : 210.0};
            },
            [](const SamplePt& p) { return static_cast<double>(p.bytes); },
            [](const SamplePt& p) { return p.lat_cyc; });
        assert(swp.refined_added > 0);
        assert(swp.points.size() == swp.coarse_evaluated + swp.refined_added);
        bool found_refined_mid = false;
        for (const auto& p : swp.points) {
            if (p.bytes > 24000 && p.bytes < 48000) {
                found_refined_mid = true;
            }
        }
        assert(found_refined_mid);
    }

    // 3. Defect 4C & 6 Test: run_calibrated_multi_metric<3> synchronous median vs last-round spike
    {
        BenchmarkConfig cfg;
        cfg.quick_mode = false;
        cfg.warmup_rounds = 1;
        cfg.timed_rounds = 5;
        int call_idx = 0;
        auto stats = run_calibrated_multi_metric<3>(cfg, [&]() -> std::array<double, 3> {
            ++call_idx;
            // Inject massive outlier on the final timed round (call_idx == 6)
            if (call_idx == 6) {
                return {9999.0, 8888.0, 7777.0};
            }
            return {100.0 + call_idx * 0.1, 250.0 + call_idx * 0.2, 42.0};
        });
        assert(stats.median(0) < 105.0);
        assert(stats.median(1) < 255.0);
        assert(std::abs(stats.median(2) - 42.0) < 1e-9);
    }

    std::printf("[CPP_UNIT_PASS] Sattolo, AdaptiveSweeper & MultiMetricStats verified.\n");
    return 0;
}
"""


class TestH200CalibratorRefactor(unittest.TestCase):
    def test_zero_inline_ptx_zero_warp32_and_ptx_operand_integrity(self) -> None:
        # 1. Verify probes/ and runner/ have 0 inline PTX and 0 hardcoded warp=32 masks
        target_files = sorted(
            glob.glob(os.path.join(REPO_ROOT, "probes", "**", "*.*"), recursive=True)
            + glob.glob(os.path.join(REPO_ROOT, "runner", "**", "*.*"), recursive=True)
        )
        self.assertGreaterEqual(len(target_files), 22)
        for path in target_files:
            with open(path, "r", encoding="utf-8") as f:
                for lineno, line in enumerate(f, 1):
                    code = line.split("//")[0]
                    self.assertNotIn("asm volatile", code, f"Inline PTX leaked in {path}:{lineno}")
                    self.assertNotIn("__asm__", code, f"Inline asm leaked in {path}:{lineno}")
                    self.assertIsNone(
                        re.search(r"&\s*31u?\b", code),
                        f"Hardcoded `& 31` mask in {path}:{lineno}: {line.strip()}",
                    )
                    self.assertIsNone(
                        re.search(r">>\s*5u?\b", code),
                        f"Hardcoded `>> 5` shift in {path}:{lineno}: {line.strip()}",
                    )
                    self.assertNotIn(
                        "0xffffffff", code.lower(),
                        f"Hardcoded 32-bit ballot mask in {path}:{lineno}",
                    )

        # 2. Verify all asm volatile blocks in hal_nvidia_ptx.cuh have exact %0..%N operand alignment
        ptx_path = os.path.join(REPO_ROOT, "include", "hal", "hal_nvidia_ptx.cuh")
        with open(ptx_path, "r", encoding="utf-8") as f:
            txt = f.read()

        macro_counts = {
            "HAL_WGMMA_4_F32": 4, "HAL_WGMMA_8_F32": 8, "HAL_WGMMA_16_F32": 16,
            "HAL_WGMMA_32_F32": 32, "HAL_WGMMA_32_U32": 32,
            "HAL_WGMMA_64_F32": 64, "HAL_WGMMA_64_S32": 64, "HAL_WGMMA_128_F32": 128,
        }
        macro_regs = {
            "HAL_WGMMA_4_REGS": list(range(4)), "HAL_WGMMA_8_REGS": list(range(8)),
            "HAL_WGMMA_16_REGS": list(range(16)), "HAL_WGMMA_32_REGS": list(range(32)),
            "HAL_WGMMA_64_REGS": list(range(64)), "HAL_WGMMA_128_REGS": list(range(128)),
        }
        asm_blocks = list(re.finditer(r"asm\s+volatile\s*\((.*?)\);", txt, re.S))
        self.assertGreaterEqual(len(asm_blocks), 100)

        for m in asm_blocks:
            stmt = m.group(1)
            lineno = txt[:m.start()].count("\n") + 1
            in_str = False
            esc = False
            colons = []
            for idx, ch in enumerate(stmt):
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = not in_str
                elif ch == ":" and not in_str:
                    colons.append(idx)
            ptx_part = stmt[:colons[0]] if colons else stmt
            ptx_clean = ptx_part.replace("%%", "").replace("%=", "0")
            used = set(int(x) for x in re.findall(r"%(\d+)", ptx_clean))
            for mr, idxs in macro_regs.items():
                if mr in ptx_part:
                    used.update(idxs)

            clauses = []
            for ci, pos in enumerate(colons):
                end = colons[ci + 1] if ci + 1 < len(colons) else len(stmt)
                clauses.append(stmt[pos + 1:end])
            out_in = " , ".join(clauses[:2])
            total_ops = len(re.findall(r'"[=+a-zA-Z]+"\s*\(', out_in))
            for mc, cnt in macro_counts.items():
                if mc in out_in:
                    total_ops += cnt
            self.assertEqual(
                used, set(range(total_ops)),
                f"PTX operand mismatch at hal_nvidia_ptx.cuh:{lineno}",
            )

    def test_verify_isa_and_verify_sass_strict_100pct_coverage(self) -> None:
        self.assertEqual(verify_isa.run_self_test(), 0)
        self.assertEqual(verify_sass.run_self_test(), 0)

        # Ensure every `__global__` kernel across include/, probes/, and runner/ is covered by a rule
        all_source_files = sorted(
            glob.glob(os.path.join(REPO_ROOT, "include", "**", "*.*"), recursive=True)
            + glob.glob(os.path.join(REPO_ROOT, "probes", "**", "*.*"), recursive=True)
            + glob.glob(os.path.join(REPO_ROOT, "runner", "**", "*.*"), recursive=True)
        )
        discovered_kernels = set()
        kernel_re = re.compile(r"__global__[^{;]*?\bvoid\s+([A-Za-z0-9_]+)\s*\(", re.S)
        for path in all_source_files:
            if path.endswith(".py"):
                continue
            with open(path, "r", encoding="utf-8") as f:
                for m in kernel_re.finditer(f.read()):
                    discovered_kernels.add(m.group(1))

        self.assertGreaterEqual(len(discovered_kernels), 75)
        rule_substrings = [r.kernel_substring for r in verify_isa.ALL_KERNEL_ISA_RULES]
        for kname in sorted(discovered_kernels):
            self.assertTrue(
                any(sub in kname for sub in rule_substrings),
                f"Kernel '{kname}' has no verification rule in scripts/verify_isa.py!",
            )

    @unittest.skipUnless(shutil.which("clang++"), "clang++ required for host-stub C++17 build test")
    def test_all_17_cu_compile_link_and_run_nvidia_and_metax_hal(self) -> None:
        clangxx = shutil.which("clang++")
        assert clangxx is not None

        with tempfile.TemporaryDirectory() as tmp:
            mock_inc = os.path.join(tmp, "mock_cuda_inc")
            staged_src = os.path.join(tmp, "staged_src")
            os.makedirs(mock_inc, exist_ok=True)
            os.makedirs(staged_src, exist_ok=True)

            with open(os.path.join(mock_inc, "cuda_runtime.h"), "w", encoding="utf-8") as f:
                f.write(MOCK_CUDA_RUNTIME_H)
            with open(os.path.join(mock_inc, "cuda.h"), "w", encoding="utf-8") as f:
                f.write(MOCK_CUDA_H)
            with open(os.path.join(mock_inc, "mc_runtime.h"), "w", encoding="utf-8") as f:
                f.write("#pragma once\n#include <cuda_runtime.h>\n")

            # Copy & transform headers that contain `__global__` or `<<<` (`include/` and `probes/`)
            for sub in ("include", "probes", "fitters", "runner"):
                src_dir = os.path.join(REPO_ROOT, sub)
                dst_dir = os.path.join(staged_src, sub)
                for root, _, files in os.walk(src_dir):
                    rel_root = os.path.relpath(root, src_dir)
                    out_root = os.path.join(dst_dir, rel_root) if rel_root != "." else dst_dir
                    os.makedirs(out_root, exist_ok=True)
                    for fname in files:
                        if not fname.endswith((".cu", ".cuh", ".hpp", ".h")):
                            continue
                        in_p = os.path.join(root, fname)
                        with open(in_p, "r", encoding="utf-8") as rf:
                            transformed = transform_cuda_source_for_host_cpp(rf.read())
                        out_name = fname[:-3] + ".cpp" if fname.endswith(".cu") else fname
                        with open(os.path.join(out_root, out_name), "w", encoding="utf-8") as wf:
                            wf.write("#include <cuda_runtime.h>\n" + transformed)

            common_flags = [
                clangxx, "-std=c++17", "-O1",
                "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
                f"-I{mock_inc}",
                f"-I{os.path.join(staged_src, 'include')}",
                f"-I{os.path.join(staged_src, 'probes')}",
                f"-I{os.path.join(staged_src, 'fitters')}",
            ]

            cpp_sources = [
                os.path.join(staged_src, p[:-3] + ".cpp") for p in CU_SOURCES
            ]

            def compile_one(args_tuple):
                src_file, obj_file, extra_defs = args_tuple
                cmd = common_flags + extra_defs + ["-c", src_file, "-o", obj_file]
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if proc.returncode != 0:
                    raise AssertionError(
                        f"Compilation failed for {src_file} ({extra_defs}):\n{proc.stderr}"
                    )
                return obj_file

            # Pass A: Compile & Link all 17 TUs under NVIDIA Hopper (`kWaveSize == 32`)
            nv_objs = [os.path.join(tmp, f"nv_{i}.o") for i in range(len(cpp_sources))]
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(compile_one, [(s, o, []) for s, o in zip(cpp_sources, nv_objs)]))
            nv_bin = os.path.join(tmp, "gpu_calibrator_nv")
            subprocess.run([clangxx, "-O1"] + nv_objs + ["-ldl", "-o", nv_bin], check=True)

            # Pass B: Compile & Link all 17 TUs under MetaX MACA (`kWaveSize == 64`)
            mx_objs = [os.path.join(tmp, f"mx_{i}.o") for i in range(len(cpp_sources))]
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(
                    compile_one,
                    [(s, o, ["-DCALIB_FORCE_METAX_MACA=1"]) for s, o in zip(cpp_sources, mx_objs)],
                ))
            mx_bin = os.path.join(tmp, "gpu_calibrator_mx")
            subprocess.run([clangxx, "-O1"] + mx_objs + ["-ldl", "-o", mx_bin], check=True)

            # Pass C: Compile & Run C++ unit tests for Sattolo, AdaptiveSweeper & MultiMetricStats
            unit_cpp = os.path.join(tmp, "defect_unit.cpp")
            with open(unit_cpp, "w", encoding="utf-8") as f:
                f.write("#include <cuda_runtime.h>\n" + transform_cuda_source_for_host_cpp(CPP_DEFECT_UNIT_TESTS))
            unit_bin = os.path.join(tmp, "defect_unit")
            subprocess.run(common_flags + [unit_cpp, "-ldl", "-o", unit_bin], check=True)
            subprocess.run([unit_bin], check=True)

            # Pass D: Execute compiled NVIDIA H200 calibrator binary end-to-end (`--suite all --quick`)
            out_json = os.path.join(tmp, "h200_full_quick.json")
            subprocess.run(
                [nv_bin, "--suite", "all", "--quick", "--quiet", "--output", out_json],
                check=True,
            )
            with open(out_json, "r", encoding="utf-8") as f:
                raw_prof = json.load(f)

            self.assertEqual(raw_prof["schema_version"], "2.0.0-modular-hal")
            self.assertEqual(raw_prof["device_meta"]["compute_capability"], "9.0a")
            self.assertEqual(raw_prof["device_meta"]["warp_size"], 32)
            self.assertEqual(len(raw_prof["per_probe_telemetry"]), 16)
            self.assertIn("calibrated_model_summary", raw_prof)

            # Verify Defect 2: all 5 previously-missing single-ISA ops have throughput populated
            # AND cvt.rn.e4m3x2.f32 uses exact 384-op divisor (not 256)
            isa = raw_prof["compute_subsystem"]["single_instruction_isa"]
            for req_key in ("add.rn.f16x2", "add.rn.bf16x2", "add.s64", "shf.l.wrap.b32", "cvt.rn.e4m3x2.f32"):
                self.assertIn(req_key, isa)
                self.assertIn("peak_ops_per_cycle_per_sm", isa[req_key])
                self.assertGreater(isa[req_key]["peak_ops_per_cycle_per_sm"], 0.0)
            self.assertEqual(isa["cvt.rn.e4m3x2.f32"]["latency_chain_insts_per_iter"], 384)
            s1_units = raw_prof["calibrated_model_summary"]["s1_bare_isa_ceilings"]["compute_units"]
            self.assertIn("fp32_fma", s1_units)
            self.assertIn("cvt_fp8", s1_units)
            self.assertTrue(
                raw_prof["calibrated_model_summary"]["s2_runtime_and_driver_characteristics"]
                ["ibgda_doorbell_is_host_simulated"]
            )

            # Verify live C++ JSON feeds cleanly into Python h200_profile_fitter
            fitted_live = build_hardware_profile_from_calibrator_json(raw_prof)
            self.assertEqual(fitted_live.quota.cu_count, 132)
            self.assertTrue(fitted_live.quota.supports_tma)

            # Verify Defect 6: IBGDA simulation explicit labeling
            ibgda = (
                raw_prof["interconnect_and_rdma"]
                ["ptx_rdma_and_consistency_boundaries"]
                ["ibgda_kernel_initiated_rdma_primitives"]
            )
            self.assertTrue(ibgda["simulated_via_host_mapped_memory"])
            self.assertEqual(ibgda["software_stack_tier"], "S2")

            # Verify MetaX 64-lane binary also executes cleanly
            mx_json = os.path.join(tmp, "c550_isa_quick.json")
            subprocess.run(
                [mx_bin, "--suite", "isa", "--quick", "--quiet", "--output", mx_json],
                check=True,
            )
            with open(mx_json, "r", encoding="utf-8") as f:
                mx_prof = json.load(f)
            self.assertEqual(mx_prof["device_meta"]["warp_size"], 64)
            self.assertEqual(mx_prof["device_meta"]["hal_compile_time_wave_size"], 64)

    def test_h200_fitter_and_stage2_modeler_end_to_end(self) -> None:
        # Synthesize realistic H200 sm_90a calibrator JSON output and drive Stage-2 Modeler
        h200_calibrator_json = {
            "schema_version": "2.0.0-modular-hal",
            "device_meta": {
                "name": "NVIDIA H200",
                "compute_capability": "9.0a",
                "sm_count": 132,
                "warp_size": 32,
                "calibrated_sm_clock_mhz": 1830.0,
                "driver_reported_l2_bytes": 52428800,
                "shared_mem_per_sm_bytes": 233472,
                "shared_mem_per_block_optin_bytes": 232448,
                "regs_per_sm": 65536,
                "max_threads_per_sm": 2048,
                "max_warps_per_sm": 64,
                "cuda_driver_version": 12060,
                "cuda_runtime_version": 12060,
            },
            "calibration_environment": {
                "max_observed_silicon_sm_clock_mhz": 1980.0,
                "median_sustained_silicon_sm_clock_mhz": 1830.0,
            },
            "compute_subsystem": {
                "single_instruction_isa": {
                    "fp32_fma": {"true_latency_cycles": 4.0, "peak_ops_per_cycle_per_sm": 256.0, "full_chip_sustained_tflops_or_tops": 61.8},
                    "fp16x2_fma": {"true_latency_cycles": 4.0, "peak_ops_per_cycle_per_sm": 512.0, "full_chip_sustained_tflops_or_tops": 123.6},
                    "bf16x2_fma": {"true_latency_cycles": 4.0, "peak_ops_per_cycle_per_sm": 512.0, "full_chip_sustained_tflops_or_tops": 123.6},
                    "int32_add": {"true_latency_cycles": 4.0, "peak_ops_per_cycle_per_sm": 128.0, "full_chip_sustained_tflops_or_tops": 30.9},
                    "cvt_e4m3x2_f32": {"true_latency_cycles": 4.5, "peak_ops_per_cycle_per_sm": 64.0, "full_chip_sustained_tflops_or_tops": 15.4},
                },
                "sfu_special_functions": {
                    "hardware_approx_mufu": {
                        "ex2.approx.ftz.f32": {"true_latency_cycles": 8.2, "peak_ops_per_cycle_per_sm": 32.0, "full_chip_sustained_tflops_or_tops": 7.7},
                    }
                },
                "tensor_core": {
                    "hopper_wgmma_async": {
                        "m64n256k16.f32.bf16.bf16": {"single_group_drain_cycles": 128.0, "pipelined_ops_per_cycle_per_sm": 4096.0, "full_chip_sustained_tflops_or_tops": 910.0},
                        "m64n128k16.f32.f16.f16": {"single_group_drain_cycles": 64.0, "pipelined_ops_per_cycle_per_sm": 4096.0, "full_chip_sustained_tflops_or_tops": 905.0},
                        "m64n256k32.f32.e4m3.e4m3": {"single_group_drain_cycles": 128.0, "pipelined_ops_per_cycle_per_sm": 8192.0, "full_chip_sustained_tflops_or_tops": 1780.0},
                        "m64n128k32.s32.s8.s8": {"single_group_drain_cycles": 64.0, "pipelined_ops_per_cycle_per_sm": 8192.0, "full_chip_sustained_tflops_or_tops": 1760.0},
                    }
                },
                "empirical_roofline": {
                    "hbm_cold_tier": {
                        "hopper_wgmma_bf16": {
                            "zero_compute_peak_bw_gbps": 4420.0,
                            "asymptotic_peak_tflops_or_tops": 910.0,
                            "sweep_points": [
                                {"arithmetic_intensity_ops_per_byte": 16.0, "achieved_compute_tflops_or_tops": 70.5},
                                {"arithmetic_intensity_ops_per_byte": 64.0, "achieved_compute_tflops_or_tops": 280.0},
                                {"arithmetic_intensity_ops_per_byte": 160.0, "achieved_compute_tflops_or_tops": 665.0},
                                {"arithmetic_intensity_ops_per_byte": 256.0, "achieved_compute_tflops_or_tops": 845.0},
                                {"arithmetic_intensity_ops_per_byte": 512.0, "achieved_compute_tflops_or_tops": 902.0},
                            ],
                        }
                    }
                },
            },
            "memory_subsystem": {
                "hierarchy_and_topology": {
                    "detected_hierarchy": {
                        "l1_data_cache": {"capacity_per_sm_bytes": 262144, "hit_latency_cycles": 32.0},
                        "l2_cache": {"total_capacity_bytes": 52428800, "partition_count": 2, "near_partition_hit_cycles": 215.0, "far_partition_hit_cycles": 285.0},
                    },
                    "loaded_latency_vs_bandwidth": {
                        "unloaded_hbm_latency_cycles": 540.0,
                        "unloaded_hbm_latency_ns": 295.0,
                        "max_loaded_latency_multiplier": 2.4,
                    },
                    "hbm_littles_law_saturation": {
                        "peak_hbm_read_bw_gbps": 4450.0,
                        "concurrency_curve": [
                            {"active_warps_chipwide": 528, "achieved_hbm_bw_gbps": 1480.0},
                            {"active_warps_chipwide": 1056, "achieved_hbm_bw_gbps": 2450.0},
                            {"active_warps_chipwide": 2112, "achieved_hbm_bw_gbps": 3420.0},
                            {"active_warps_chipwide": 4224, "achieved_hbm_bw_gbps": 4120.0},
                            {"active_warps_chipwide": 8448, "achieved_hbm_bw_gbps": 4450.0},
                        ],
                    },
                },
                "access_pattern_matrix": {
                    "contiguous_read_v4_gbps": 4450.0,
                    "contiguous_write_cs_v4_gbps": 4180.0,
                    "contiguous_rw_2to1_gbps": 4310.0,
                },
            },
            "movement_subsystem": {
                "hopper_tma_engine": {
                    "tma_1d_tile_size_sweep": [
                        {"tile_bytes": 16384, "full_chip_hbm_g2s_gbps": 4380.0},
                        {"tile_bytes": 32768, "full_chip_hbm_g2s_gbps": 4460.0},
                    ]
                }
            },
        }

        h200_profile = build_hardware_profile_from_calibrator_json(h200_calibrator_json)
        self.assertEqual(h200_profile.quota.cu_count, 132)
        self.assertEqual(h200_profile.quota.wave_size, 32)
        self.assertTrue(h200_profile.quota.supports_tma)
        self.assertTrue(h200_profile.quota.supports_fp8_mma)
        self.assertGreater(h200_profile.memory.hbm_peak_bw_read_only_vec4_gbs, 4000.0)

        platform = modeler.PerfModelingPlatform(h200_profile, max_candidates_per_dag=120)
        spec = generate_operator_configs("llm_c01_spec_tree_paged_fp8_gqa")[4]
        report = platform.evaluate_kernel(spec)
        self.assertGreater(report.optimal_latency_us, 0.0)
        self.assertLess(report.optimal_latency_us, report.unfused_reference_latency_us)
        self.assertTrue(len(report.top_k_equivalent_cluster) >= 1)


if __name__ == "__main__":
    unittest.main()
