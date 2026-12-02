// Alibaba T-Head PPU-ZW810E Deep Alignment Supplement (C550 / C600 Full Sub-Table Parity)
// Compile: /usr/local/PPU_SDK/CUDA_SDK/bin/nvcc -O3 -std=c++17 -arch=sm_80 ppu_deep_align.cu -o ppu_deep_align
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace nvcuda;

#define CUDA_OK(expr)                                                                    \
    do {                                                                                 \
        cudaError_t err__ = (expr);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(err__));                                     \
            std::exit(2);                                                                \
        }                                                                                \
    } while (0)

struct Stat2 {
    double med_us = 0.0;
    double p95_us = 0.0;
    double wall_us = 0.0;
};

static double vmed(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double vp95(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)std::max(0, (int)std::ceil(0.95 * v.size()) - 1))];
}

static Stat2 run_bench(const std::function<void()>& fn, double prewarm_ms = 200.0, int rounds = 9) {
    fn();
    CUDA_OK(cudaDeviceSynchronize());
    if (prewarm_ms > 0.0) {
        auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < prewarm_ms) {
            fn();
            CUDA_OK(cudaDeviceSynchronize());
        }
    }
    for (int i = 0; i < 3; ++i) fn();
    CUDA_OK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CUDA_OK(cudaEventCreate(&e0));
    CUDA_OK(cudaEventCreate(&e1));
    std::vector<double> evs, walls;
    for (int r = 0; r < rounds; ++r) {
        CUDA_OK(cudaDeviceSynchronize());
        auto w0 = std::chrono::steady_clock::now();
        CUDA_OK(cudaEventRecord(e0));
        fn();
        CUDA_OK(cudaEventRecord(e1));
        CUDA_OK(cudaEventSynchronize(e1));
        auto w1 = std::chrono::steady_clock::now();
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, e0, e1));
        evs.push_back((double)ms * 1000.0);
        walls.push_back(std::chrono::duration<double, std::micro>(w1 - w0).count());
    }
    CUDA_OK(cudaEventDestroy(e0));
    CUDA_OK(cudaEventDestroy(e1));
    return {vmed(evs), vp95(evs), vmed(walls)};
}

// ---------------- 0A: Register Ladder & Local Spill ----------------
template <int CHAINS>
__global__ void reg_ladder_k(const float* __restrict__ in, float* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float r[CHAINS];
    #pragma unroll
    for (int c = 0; c < CHAINS; ++c) r[c] = in[(tid + c * 33) & 4095] + (float)c * 1e-4f;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int c = 0; c < CHAINS; ++c) r[c] = fmaf(r[c], 1.00001f, 0.00001f);
    }
    float s = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHAINS; ++c) s += r[c];
    if (s == -999999.0f) out[tid & 255] = s;
}

template <int SPILL_FLOATS>
__global__ void local_spill_k(const float* __restrict__ in, float* __restrict__ out, int iters, int mask) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float arr[SPILL_FLOATS];
    for (int i = 0; i < SPILL_FLOATS; ++i) arr[i] = in[(tid + i) & 4095];
    int idx = tid & (SPILL_FLOATS - 1);
    for (int k = 0; k < iters; ++k) {
        idx = (idx * 5 + 1 + (mask & k)) & (SPILL_FLOATS - 1);
        arr[idx] = fmaf(arr[idx], 1.0001f, 0.0001f);
    }
    if (arr[idx] == -999999.0f) out[tid & 255] = arr[idx];
}

// ---------------- 1A / 1B / 1C: Roofline, 3-Unit Streaming, Co-Issue, SFU, Hazards, Shuffle ----------------
__global__ void empty_k(int* p) { if (blockIdx.x == 99999999) p[0] = 1; }

template <int MODE, int SHAPE> // MODE: 0=FP32_FMA, 1=FP16x2_FMA, 2=FP32_EX2; SHAPE: 0=1R_sum, 1=2R1W
__global__ void unit_stream_k(const float4* __restrict__ a, const float4* __restrict__ b, float4* __restrict__ c, float* __restrict__ sink, int n4, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    float4 va = a[idx];
    float4 vb = (SHAPE == 1) ? b[idx] : make_float4(1.0001f, 1.0001f, 1.0001f, 1.0001f);
    if constexpr (MODE == 0) {
        for (int k = 0; k < K; ++k) {
            #pragma unroll 4
            for (int u = 0; u < 4; ++u) {
                va.x = fmaf(va.x, 1.00001f, vb.x * 1e-4f);
                va.y = fmaf(va.y, 1.00001f, vb.y * 1e-4f);
                va.z = fmaf(va.z, 1.00001f, vb.z * 1e-4f);
                va.w = fmaf(va.w, 1.00001f, vb.w * 1e-4f);
            }
        }
    } else if constexpr (MODE == 1) {
        half2 h0 = __floats2half2_rn(va.x, va.y);
        half2 h1 = __floats2half2_rn(va.z, va.w);
        half2 c0 = __float2half2_rn(1.0002f), c1 = __float2half2_rn(0.0001f);
        for (int k = 0; k < K; ++k) {
            #pragma unroll 4
            for (int u = 0; u < 4; ++u) {
                h0 = __hfma2(h0, c0, c1);
                h1 = __hfma2(h1, c0, c1);
            }
        }
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        va = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        for (int k = 0; k < K; ++k) {
            va.x = exp2f(-fabsf(va.x) * 0.01f);
            va.y = exp2f(-fabsf(va.y) * 0.01f);
            va.z = exp2f(-fabsf(va.z) * 0.01f);
            va.w = exp2f(-fabsf(va.w) * 0.01f);
        }
    }
    if constexpr (SHAPE == 1) {
        c[idx] = va;
    } else {
        float s = va.x + va.y + va.z + va.w;
        if (s == -999999.0f) sink[threadIdx.x] = s;
    }
}

__global__ void roofline_1r1w_k(const float4* __restrict__ src, float4* __restrict__ dst, int n4, int rounds) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    float4 v = src[idx];
    for (int r = 0; r < rounds; ++r) {
        v.x = fmaf(v.x, 1.00001f, 0.0001f);
        v.y = fmaf(v.y, 1.00001f, 0.0001f);
        v.z = fmaf(v.z, 1.00001f, 0.0001f);
        v.w = fmaf(v.w, 1.00001f, 0.0001f);
    }
    dst[idx] = v;
}

// Co-issue generic kernel: 0=none, 1=wmma, 2=vfma, 3=iadd, 4=imad, 5=exp2, 6=cvt, 7=gload, 8=sload
template <int OP_A, int OP_B, bool SPLIT_WARP>
__global__ void co_issue_ext_k(const half* __restrict__ g_h, const float* __restrict__ g_f, float* __restrict__ out, int loops) {
    __shared__ half smem_h[512];
    __shared__ float smem_f[512];
    if (threadIdx.x < 256) {
        smem_h[threadIdx.x] = __float2half(1.0f + threadIdx.x * 0.001f);
        smem_h[threadIdx.x + 256] = __float2half(1.0f);
        smem_f[threadIdx.x] = 1.0f + threadIdx.x * 0.001f;
    }
    __syncthreads();
    int wid = threadIdx.x >> 5;
    bool do_a = SPLIT_WARP ? ((wid & 1) == 0) : (OP_A != 0);
    bool do_b = SPLIT_WARP ? ((wid & 1) == 1) : (OP_B != 0);
    if (OP_A == 0) do_a = false;
    if (OP_B == 0) do_b = false;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    if constexpr (OP_A == 1 || OP_B == 1) {
        wmma::load_matrix_sync(fa, smem_h, 16);
        wmma::load_matrix_sync(fb, smem_h + 256, 16);
        wmma::fill_fragment(fc, 0.0f);
    }
    float vf = 1.001f + threadIdx.x * 1e-5f;
    uint32_t vi = threadIdx.x + 3u;
    int gbase = (blockIdx.x * 256 + threadIdx.x) * 16;

    for (int i = 0; i < loops; ++i) {
        if (do_a) {
            if constexpr (OP_A == 1) wmma::mma_sync(fc, fa, fb, fc);
            if constexpr (OP_A == 2) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) vf = fmaf(vf, 1.0001f, 0.0001f);
            }
            if constexpr (OP_A == 5) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) vf = exp2f(-fabsf(vf) * 0.01f);
            }
        }
        if (do_b) {
            if constexpr (OP_B == 2) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) vf = fmaf(vf, 1.0002f, 0.0001f);
            }
            if constexpr (OP_B == 3) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) vi = vi + 7u + (uint32_t)k;
            }
            if constexpr (OP_B == 4) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) vi = vi * 3u + 5u;
            }
            if constexpr (OP_B == 5) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) vf = exp2f(-fabsf(vf) * 0.01f);
            }
            if constexpr (OP_B == 6) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) vf = __half2float(__float2half(vf + 0.0001f));
            }
            if constexpr (OP_B == 7) {
                vf += g_f[(gbase + (i & 63) * 256) & 1048575];
            }
            if constexpr (OP_B == 8) {
                vf += smem_f[(threadIdx.x + i) & 255];
            }
        }
    }
    if (vf + (float)vi == -999999.0f) out[threadIdx.x] = vf;
    if constexpr (OP_A == 1 || OP_B == 1) {
        if (fc.x[0] == -999999.0f) out[0] = fc.x[0];
    }
}

__global__ void reg_hazard_ticks_k(uint64_t* out, int iters, int mode) {
    float a = 1.001f, b = 1.002f, c = 1.003f;
    uint64_t t0 = clock64();
    if (mode == 0) { // RAW
        for (int i = 0; i < iters; ++i) {
            a = fmaf(a, 1.0001f, 0.0001f);
            b = fmaf(a, 1.0001f, 0.0002f);
            a = b;
        }
    } else if (mode == 1) { // WAR
        for (int i = 0; i < iters; ++i) {
            b = fmaf(a, 1.0001f, 0.0001f);
            a = fmaf(c, 1.0001f, 0.0002f);
            c = b;
        }
    } else { // WAW
        for (int i = 0; i < iters; ++i) {
            a = fmaf(b, 1.0001f, 0.0001f);
            a = fmaf(c, 1.0002f, 0.0002f);
            b = a;
        }
    }
    uint64_t t1 = clock64();
    if (threadIdx.x == 0) {
        out[0] = t1 - t0;
        if (a + b + c == -999999.0f) out[1] = 1;
    }
}

__global__ void warp_shfl_k(float* out, int iters, int mode, int width) {
    float v = 1.0f + threadIdx.x * 0.01f;
    int lane = threadIdx.x & 31;
    for (int i = 0; i < iters; ++i) {
        if (mode == 0) v = __shfl_sync(0xffffffffu, v, (lane + 1) & (width - 1), width) + 1e-5f;
        else if (mode == 1) v = __shfl_xor_sync(0xffffffffu, v, 1, width) + 1e-5f;
        else if (mode == 2) v = __shfl_up_sync(0xffffffffu, v, 1, width) + 1e-5f;
        else v = __shfl_down_sync(0xffffffffu, v, 1, width) + 1e-5f;
    }
    if (v == -999999.0f) out[threadIdx.x] = v;
}

__global__ void sfu_eval_k(const float* __restrict__ in, float* __restrict__ out, int n, int fn_id) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = in[idx], y = 0.0f;
    if (fn_id == 0) y = exp2f(x);
    else if (fn_id == 1) y = expf(x);
    else if (fn_id == 2) y = __expf(x);
    else if (fn_id == 3) y = sinf(x);
    else if (fn_id == 4) y = cosf(x);
    else if (fn_id == 5) y = __sinf(x);
    else if (fn_id == 6) y = __cosf(x);
    else if (fn_id == 7) y = rsqrtf(fabsf(x) + 1e-30f);
    else if (fn_id == 8) y = sqrtf(fabsf(x));
    else if (fn_id == 9) y = 1.0f / (fabsf(x) + 1e-6f);
    else if (fn_id == 10) y = log2f(fabsf(x) + 1e-30f);
    else y = tanhf(x);
    out[idx] = y;
}

// ---------------- 2A / 2B / 2C: Full-Ring 1L vs 4L, TLB Matrix, 5-Mode Stride, Global Hazards, Broadcast ----------------
__global__ void pchase_ring_k(const uint64_t* __restrict__ ring, uint64_t* __restrict__ cur_io, int steps) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint64_t cur = cur_io[0];
        for (int i = 0; i < steps; ++i) cur = ring[cur];
        cur_io[0] = cur;
    }
}

__global__ void stride_5mode_k(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, float* __restrict__ d, const int* __restrict__ perm, float* __restrict__ sink, size_t mask, int stride, int mode, int n_ops) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_ops) return;
    size_t pos = (stride == 0) ? (size_t)perm[tid] : (((size_t)tid * (size_t)stride) & mask);
    if (mode == 0) { // Read
        float v = a[pos];
        if (v == -999999.0f) sink[tid & 255] = v;
    } else if (mode == 1) { // Write
        c[pos] = (float)tid * 1e-5f;
    } else if (mode == 2) { // 1R1W
        c[pos] = a[pos] + 1.0f;
    } else if (mode == 3) { // 2R1W
        c[pos] = a[pos] + b[pos];
    } else { // 1R2W
        float v = a[pos];
        c[pos] = v + 1.0f;
        d[pos] = v * 2.0f;
    }
}

__constant__ float c_const_buf[1024];

__global__ void global_mem_hazard_k(float* buf, int rounds, int mode, int gap_floats) {
    if (blockIdx.x == 0 && threadIdx.x < 32) {
        int a0 = threadIdx.x;
        int a1 = threadIdx.x + gap_floats;
        float v = 1.0f;
        for (int r = 0; r < rounds; ++r) {
            if (mode == 0) { // RAW
                buf[a0] = v + (float)r * 1e-4f;
                __threadfence_block();
                v = *(volatile float*)(&buf[gap_floats == 0 ? a0 : a1]);
            } else if (mode == 1) { // WAR
                v += *(volatile float*)(&buf[a0]);
                buf[gap_floats == 0 ? a0 : a1] = v;
            } else { // WAW
                buf[a0] = v;
                buf[gap_floats == 0 ? a0 : a1] = v + 1.0f;
                v += 1e-4f;
            }
        }
        if (v == -999999.0f) buf[4096] = v;
    }
}

__global__ void broadcast_k(const float* __restrict__ gbuf, float* __restrict__ out, int n_threads, int distinct_in_warp, bool use_const) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    int lane = threadIdx.x & 31;
    int k = lane & (distinct_in_warp - 1);
    float acc = 0.0f;
    for (int r = 0; r < 256; ++r) {
        int idx = ((r * 32) + k) & 1023;
        acc += use_const ? c_const_buf[idx] : gbuf[idx];
    }
    if (acc == -999999.0f) out[tid & 255] = acc;
}

// ---------------- 3B: cp.async vs LDG+STS across 8x8 / 16x16 / 32x32 vec4 + Dest XOR Verification ----------------
template <int TILE, bool USE_CP_ASYNC, bool DEST_XOR>
__global__ void async_tile_tp_k(const float4* __restrict__ src, float4* __restrict__ dst, int tiles_x, int width_v4) {
    __shared__ alignas(16) float4 smem[TILE][TILE + (DEST_XOR ? 0 : 1)];
    int tx = threadIdx.x % TILE;
    int ty = threadIdx.x / TILE;
    int bx = blockIdx.x % tiles_x;
    int by = blockIdx.x / tiles_x;
    for (int r = ty; r < TILE; r += (256 / TILE)) {
        int gx = bx * TILE + tx;
        int gy = by * TILE + r;
        int sx = DEST_XOR ? (tx ^ r) : tx;
        if constexpr (USE_CP_ASYNC) {
            uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[r][sx]));
            const float4* gptr = &src[gy * width_v4 + gx];
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gptr));
        } else {
            smem[r][sx] = src[gy * width_v4 + gx];
        }
    }
    if constexpr (USE_CP_ASYNC) {
        asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n");
    }
    __syncthreads();
    for (int r = ty; r < TILE; r += (256 / TILE)) {
        int orig_r = tx;
        int orig_c = r;
        int sx = DEST_XOR ? (orig_c ^ orig_r) : orig_c;
        int ox = by * TILE + tx;
        int oy = bx * TILE + r;
        dst[oy * width_v4 + ox] = smem[orig_r][sx];
    }
}

// ---------------- 5: 13-Bucket Atomics, Scope x Order, Fence, Typed Global/Shared gl=1/8/32, Peer RTT ----------------
__global__ void atomic_13bucket_k(uint32_t* bins, uint32_t mask, int rounds) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int r = 0; r < rounds; ++r) {
        uint32_t b = ((tid * 1664525u + (uint32_t)r * 1013904223u)) & mask;
        atomicAdd(&bins[b], 1u);
    }
}

__global__ void atomic_scope_order_k(uint32_t* bins, int mode, int rounds) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int r = 0; r < rounds; ++r) {
        uint32_t* ptr = &bins[(tid * 33u + r) & 65535u];
        uint32_t oldv = 0;
        if (mode == 0) { // relaxed
            oldv = atomicAdd(ptr, 1u);
        } else if (mode == 1) { // cta acq_rel
            __threadfence_block();
            oldv = atomicAdd(ptr, 1u);
            __threadfence_block();
        } else if (mode == 2) { // gpu acq_rel
            __threadfence();
            oldv = atomicAdd(ptr, 1u);
            __threadfence();
        } else { // sys acq_rel
            __threadfence_system();
            oldv = atomicAdd(ptr, 1u);
            __threadfence_system();
        }
        if (oldv == 0xffffffffu) bins[0] = oldv;
    }
}

__global__ void fence_cost_k(uint32_t* buf, int rounds, bool with_writes) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int r = 0; r < rounds; ++r) {
        if (with_writes) {
            uint32_t base = (tid * 4u) & 65535u;
            buf[base] = r;
            buf[base + 1] = r + 1;
            buf[base + 2] = r + 2;
            buf[base + 3] = r + 3;
        }
        __threadfence();
    }
}

__global__ void typed_gl_atomic_k(uint32_t* gu32, unsigned long long* gu64, float* gf32, double* gf64, int op_id, int gl, bool is_shared, int rounds) {
    __shared__ uint32_t su32[256];
    __shared__ unsigned long long su64[256];
    __shared__ float sf32[256];
    if (threadIdx.x < 256) { su32[threadIdx.x] = 1u; su64[threadIdx.x] = 1ull; sf32[threadIdx.x] = 1.0f; }
    __syncthreads();
    int lane_slot = (threadIdx.x / gl) * gl;
    int g_slot = ((blockIdx.x * 256 + lane_slot) * 33) & 65535;
    for (int r = 0; r < rounds; ++r) {
        if (is_shared) {
            int s_slot = (lane_slot + r) & 255;
            if (op_id == 0) atomicAdd(&su32[s_slot], 1u);
            else if (op_id == 1) atomicAdd(&su64[s_slot], 1ull);
            else if (op_id == 2) atomicAdd(&sf32[s_slot], 1.0f);
            else if (op_id == 3) atomicMin(&su32[s_slot], 999999u);
            else if (op_id == 4) atomicXor(&su32[s_slot], 1u);
            else if (op_id == 5) atomicExch(&su32[s_slot], (uint32_t)r);
            else {
                uint32_t old = su32[s_slot], assumed;
                do { assumed = old; old = atomicCAS(&su32[s_slot], assumed, assumed + 1u); } while (assumed != old);
            }
        } else {
            int idx = (g_slot + r * 32) & 65535;
            if (op_id == 0) atomicAdd(&gu32[idx], 1u);
            else if (op_id == 1) atomicAdd(&gu64[idx], 1ull);
            else if (op_id == 2) atomicAdd(&gf32[idx], 1.0f);
            else if (op_id == 3) atomicMin(&gu32[idx], 999999u);
            else if (op_id == 4) atomicXor(&gu32[idx], 1u);
            else if (op_id == 5) atomicExch(&gu32[idx], (uint32_t)r);
            else if (op_id == 6) atomicAdd(&gf64[idx], 1.0);
            else {
                uint32_t old = gu32[idx], assumed;
                do { assumed = old; old = atomicCAS(&gu32[idx], assumed, assumed + 1u); } while (assumed != old);
            }
        }
    }
    __syncthreads();
    if (is_shared && su32[0] == 0xffffffffu) gu32[0] = su32[0];
}

__global__ void dep_atomic_steps_k(uint32_t* slot, int steps) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t v = 1u;
        for (int i = 0; i < steps; ++i) v = atomicAdd(slot, (v & 1u) + 1u);
        if (v == 0xffffffffu) slot[1] = v;
    }
}

// ---------------- 6.2A / 6.3: Pairwise Operators & Row Sum Width Scan ----------------
__global__ void op_mul_plain_k(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = a[i] * b[i];
}
__global__ void op_mul_vec4_k(const float4* __restrict__ a, const float4* __restrict__ b, float4* __restrict__ o, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 va = a[i], vb = b[i];
        o[i] = make_float4(va.x * vb.x, va.y * vb.y, va.z * vb.z, va.w * vb.w);
    }
}
__global__ void row_reduce_k(const float* __restrict__ x, float* __restrict__ y, int cols, bool is_max) {
    __shared__ float s[32];
    int row = blockIdx.x;
    float v = is_max ? -1e30f : 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float xc = x[row * cols + c];
        v = is_max ? fmaxf(v, xc) : (v + xc);
    }
    for (int m = 16; m > 0; m >>= 1) {
        float o = __shfl_xor_sync(0xffffffffu, v, m);
        v = is_max ? fmaxf(v, o) : (v + o);
    }
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float w = (threadIdx.x < (blockDim.x >> 5)) ? s[threadIdx.x] : (is_max ? -1e30f : 0.0f);
        for (int m = 16; m > 0; m >>= 1) {
            float o = __shfl_xor_sync(0xffffffffu, w, m);
            w = is_max ? fmaxf(w, o) : (w + o);
        }
        if (threadIdx.x == 0) y[row] = w;
    }
}

int main() {
    CUDA_OK(cudaSetDevice(0));
    std::fprintf(stderr, "[PLAN] PPU Deep C550/C600 Alignment Native Suite: ~165 grid pts, est ~45s\n");

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_OK(cudaMalloc(&d_in, 4096 * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out, 4096 * sizeof(float)));

    std::printf("{\n");

    // 0A: Register Ladder & Spill
    std::printf("  \"register_ladder\": [\n");
    auto run_rl = [&](auto tag, int chains, bool last) {
        constexpr int C = decltype(tag)::value;
        cudaFuncAttributes attr{};
        CUDA_OK(cudaFuncGetAttributes(&attr, reg_ladder_k<C>));
        int occ_blks = 0;
        CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_blks, reg_ladder_k<C>, 256, 0));
        auto s_fwd = run_bench([&]() { reg_ladder_k<C><<<256, 256>>>(d_in, d_out, 256); }, 60.0, 7);
        std::printf("    {\"chains\": %d, \"num_regs\": %d, \"local_bytes\": %zu, \"occ_blks_per_sm\": %d, \"event_us\": %.2f}%s\n",
                    chains, attr.numRegs, attr.localSizeBytes, occ_blks, s_fwd.med_us, last ? "" : ",");
    };
    run_rl(std::integral_constant<int, 8>{}, 8, false);
    run_rl(std::integral_constant<int, 16>{}, 16, false);
    run_rl(std::integral_constant<int, 32>{}, 32, false);
    run_rl(std::integral_constant<int, 48>{}, 48, false);
    run_rl(std::integral_constant<int, 64>{}, 64, false);
    run_rl(std::integral_constant<int, 80>{}, 80, false);
    run_rl(std::integral_constant<int, 96>{}, 96, false);
    run_rl(std::integral_constant<int, 128>{}, 128, false);
    run_rl(std::integral_constant<int, 160>{}, 160, false);
    run_rl(std::integral_constant<int, 192>{}, 192, false);
    run_rl(std::integral_constant<int, 224>{}, 224, false);
    run_rl(std::integral_constant<int, 248>{}, 248, true);
    std::printf("  ],\n");

    std::printf("  \"local_spill_ladder\": [\n");
    auto run_sp = [&](auto tag, bool last) {
        constexpr int NF = decltype(tag)::value;
        cudaFuncAttributes attr{};
        CUDA_OK(cudaFuncGetAttributes(&attr, local_spill_k<NF>));
        cudaError_t lerr = cudaSuccess;
        local_spill_k<NF><<<32, 256>>>(d_in, d_out, 64, 1);
        lerr = cudaDeviceSynchronize();
        double us = -1.0;
        if (lerr == cudaSuccess) {
            us = run_bench([&]() { local_spill_k<NF><<<32, 256>>>(d_in, d_out, 64, 1); }, 40.0, 7).med_us;
        } else {
            cudaGetLastError();
        }
        std::printf("    {\"array_bytes\": %d, \"num_regs\": %d, \"local_bytes\": %zu, \"launch_ok\": %s, \"event_us\": %.2f}%s\n",
                    NF * 4, attr.numRegs, attr.localSizeBytes, (lerr == cudaSuccess ? "true" : "false"), us, last ? "" : ",");
    };
    run_sp(std::integral_constant<int, 16>{}, false);
    run_sp(std::integral_constant<int, 64>{}, false);
    run_sp(std::integral_constant<int, 128>{}, false);
    run_sp(std::integral_constant<int, 256>{}, false);
    run_sp(std::integral_constant<int, 512>{}, false);
    run_sp(std::integral_constant<int, 1024>{}, false);
    run_sp(std::integral_constant<int, 2048>{}, false);
    run_sp(std::integral_constant<int, 4096>{}, true);
    std::printf("  ],\n");

    // 1A: Small/Medium Working-Set Roofline (4 MiB & 256 KiB) + 3-Unit Streaming
    size_t n64m_f4 = (64ull * 1024 * 1024) / sizeof(float4);
    float4 *da4 = nullptr, *db4 = nullptr, *dc4 = nullptr;
    CUDA_OK(cudaMalloc(&da4, n64m_f4 * sizeof(float4)));
    CUDA_OK(cudaMalloc(&db4, n64m_f4 * sizeof(float4)));
    CUDA_OK(cudaMalloc(&dc4, n64m_f4 * sizeof(float4)));
    CUDA_OK(cudaMemset(da4, 0x3c, n64m_f4 * sizeof(float4)));
    CUDA_OK(cudaMemset(db4, 0x3c, n64m_f4 * sizeof(float4)));

    std::printf("  \"roofline_small_ws\": {\n");
    for (int wi = 0; wi < 2; ++wi) {
        size_t total_rw = (wi == 0) ? (4ull * 1024 * 1024) : (256ull * 1024);
        int n4 = (int)((total_rw / 2) / sizeof(float4));
        int grd = std::max(1, (n4 + 255) / 256);
        std::printf("    \"%s\": [", wi == 0 ? "4MiB" : "256KiB");
        int rlist[6] = {0, 4, 16, 32, 128, 512};
        for (int ri = 0; ri < 6; ++ri) {
            int r = rlist[ri];
            auto st = run_bench([&]() { roofline_1r1w_k<<<grd, 256>>>(da4, dc4, n4, r); }, 60.0, 9);
            double bw = (double)total_rw / (st.med_us * 1e3);
            double tf = ((double)n4 * 4.0 * 2.0 * r) / (st.med_us * 1e6);
            std::printf("{\"rounds\": %d, \"ai\": %.2f, \"us\": %.2f, \"bw_gbs\": %.2f, \"tflops\": %.2f}%s",
                        r, 0.25 * r, st.med_us, bw, tf, ri == 5 ? "" : ", ");
        }
        std::printf("]%s\n", wi == 0 ? "," : "");
    }
    std::printf("  },\n");

    std::printf("  \"three_unit_streaming\": [\n");
    auto run_u3 = [&](auto m_tag, auto s_tag, const char* u_name, const char* s_name, bool last) {
        constexpr int M = decltype(m_tag)::value;
        constexpr int S = decltype(s_tag)::value;
        int n4 = (int)n64m_f4;
        int grd = (n4 + 255) / 256;
        int ks[6] = {0, 1, 4, 16, 64, 256};
        std::printf("    {\"unit\": \"%s\", \"shape\": \"%s\", \"pts\": [", u_name, s_name);
        for (int ki = 0; ki < 6; ++ki) {
            int K = ks[ki];
            auto st = run_bench([&]() { unit_stream_k<M, S><<<grd, 256>>>(da4, db4, dc4, d_out, n4, K); }, 50.0, 7);
            double bytes = (S == 1 ? 3.0 : 1.0) * 64.0 * 1024.0 * 1024.0;
            double ops = (M == 2) ? ((double)n4 * 4.0 * K) : ((double)n4 * 4.0 * 8.0 * K);
            std::printf("{\"K\": %d, \"ms\": %.4f, \"bw_gbs\": %.1f, \"tops\": %.2f}%s",
                        K, st.med_us / 1000.0, bytes / (st.med_us * 1e3), ops / (st.med_us * 1e6), ki == 5 ? "" : ", ");
        }
        std::printf("]}%s\n", last ? "" : ",");
    };
    run_u3(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, "FP32_FMA", "1R_block_sum", false);
    run_u3(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, "FP32_FMA", "2R1W", false);
    run_u3(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, "FP16x2_FMA", "1R_block_sum", false);
    run_u3(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, "FP16x2_FMA", "2R1W", false);
    run_u3(std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{}, "FP32_EX2", "1R_block_sum", false);
    run_u3(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, "FP32_EX2", "2R1W", true);
    std::printf("  ],\n");

    // 1B: Extended Co-Issue Matrix (with empty kernel T0 baseline!)
    int* d_dummy = nullptr;
    CUDA_OK(cudaMalloc(&d_dummy, 16));
    double t0_us = run_bench([&]() { empty_k<<<256, 256>>>(d_dummy); }, 100.0, 15).med_us;
    half* d_ch = nullptr;
    float* d_cf = nullptr;
    CUDA_OK(cudaMalloc(&d_ch, 1048576 * sizeof(half)));
    CUDA_OK(cudaMalloc(&d_cf, 1048576 * sizeof(float)));
    CUDA_OK(cudaMemset(d_cf, 0x3c, 1048576 * sizeof(float)));

    std::printf("  \"co_issue_extended\": {\n    \"empty_t0_us\": %.3f,\n    \"pairs\": [\n", t0_us);
    auto run_ci = [&](auto a_tag, auto b_tag, const char* name, bool last) {
        constexpr int A = decltype(a_tag)::value;
        constexpr int B = decltype(b_tag)::value;
        int lp = 256;
        double ta_s = run_bench([&]() { co_issue_ext_k<A, 0, false><<<256, 256>>>(d_ch, d_cf, d_out, lp); }, 40.0, 7).med_us;
        double tb_s = run_bench([&]() { co_issue_ext_k<0, B, false><<<256, 256>>>(d_ch, d_cf, d_out, lp); }, 40.0, 7).med_us;
        double tm_s = run_bench([&]() { co_issue_ext_k<A, B, false><<<256, 256>>>(d_ch, d_cf, d_out, lp); }, 40.0, 7).med_us;
        double ta_p = run_bench([&]() { co_issue_ext_k<A, 0, true><<<256, 256>>>(d_ch, d_cf, d_out, lp); }, 40.0, 7).med_us;
        double tb_p = run_bench([&]() { co_issue_ext_k<0, B, true><<<256, 256>>>(d_ch, d_cf, d_out, lp); }, 40.0, 7).med_us;
        double tm_p = run_bench([&]() { co_issue_ext_k<A, B, true><<<256, 256>>>(d_ch, d_cf, d_out, lp); }, 40.0, 7).med_us;
        auto eta_calc = [&](double ta, double tb, double tm, double base) {
            double na = std::max(0.2, ta - base), nb = std::max(0.2, tb - base), nm = std::max(0.2, tm - base);
            return (na + nb - nm) / std::min(na, nb);
        };
        std::printf("      {\"pair\": \"%s\", \"same_us\": [%.2f, %.2f, %.2f], \"eta_same_net\": %.3f, \"eta_same_raw\": %.3f, \"split_us\": [%.2f, %.2f, %.2f], \"eta_split_net\": %.3f, \"eta_split_raw\": %.3f}%s\n",
                    name, ta_s, tb_s, tm_s, eta_calc(ta_s, tb_s, tm_s, t0_us), eta_calc(ta_s, tb_s, tm_s, 0.0),
                    ta_p, tb_p, tm_p, eta_calc(ta_p, tb_p, tm_p, t0_us), eta_calc(ta_p, tb_p, tm_p, 0.0), last ? "" : ",");
    };
    run_ci(std::integral_constant<int, 1>{}, std::integral_constant<int, 7>{}, "wmma__global_load", false);
    run_ci(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{}, "wmma__shared_load", false);
    run_ci(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}, "wmma__vfma", false);
    run_ci(std::integral_constant<int, 1>{}, std::integral_constant<int, 6>{}, "wmma__fp16_cvt", false);
    run_ci(std::integral_constant<int, 1>{}, std::integral_constant<int, 5>{}, "wmma__sfu_exp2", false);
    run_ci(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, "vfma__iadd", false);
    run_ci(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, "vfma__imad", false);
    run_ci(std::integral_constant<int, 2>{}, std::integral_constant<int, 5>{}, "vfma__sfu_exp2", false);
    run_ci(std::integral_constant<int, 2>{}, std::integral_constant<int, 7>{}, "vfma__global_load", false);
    run_ci(std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, "vfma__shared_load", false);
    run_ci(std::integral_constant<int, 5>{}, std::integral_constant<int, 7>{}, "sfu_exp2__global_load", false);
    run_ci(std::integral_constant<int, 5>{}, std::integral_constant<int, 8>{}, "sfu_exp2__shared_load", true);
    std::printf("    ]\n  },\n");

    // 1C: SFU 4-domain accuracy, Reg Hazards, Warp Shuffle
    uint64_t* d_u64 = nullptr;
    CUDA_OK(cudaMalloc(&d_u64, 64));
    std::printf("  \"reg_hazards_ticks\": {");
    const char* hnames[3] = {"RAW", "WAR", "WAW"};
    for (int m = 0; m < 3; ++m) {
        uint64_t h1 = 0, h2 = 0;
        reg_hazard_ticks_k<<<1, 32>>>(d_u64, 256, m); CUDA_OK(cudaDeviceSynchronize());
        reg_hazard_ticks_k<<<1, 32>>>(d_u64, 256, m); CUDA_OK(cudaMemcpy(&h1, d_u64, 8, cudaMemcpyDeviceToHost));
        reg_hazard_ticks_k<<<1, 32>>>(d_u64, 4096, m); CUDA_OK(cudaMemcpy(&h2, d_u64, 8, cudaMemcpyDeviceToHost));
        std::printf("\"%s\": %.2f%s", hnames[m], (double)(h2 - h1) / (4096.0 - 256.0), m == 2 ? "" : ", ");
    }
    std::printf("},\n");

    std::printf("  \"warp_shuffle_us\": [\n");
    const char* snames[4] = {"idx", "xor", "up", "down"};
    int widths[3] = {8, 16, 32};
    for (int m = 0; m < 4; ++m) {
        std::printf("    {\"mode\": \"%s\", \"w8_us\": %.2f, \"w16_us\": %.2f, \"w32_us\": %.2f}%s\n",
                    snames[m],
                    run_bench([&]() { warp_shfl_k<<<256, 256>>>(d_out, 512, m, widths[0]); }, 30.0, 7).med_us,
                    run_bench([&]() { warp_shfl_k<<<256, 256>>>(d_out, 512, m, widths[1]); }, 30.0, 7).med_us,
                    run_bench([&]() { warp_shfl_k<<<256, 256>>>(d_out, 512, m, widths[2]); }, 30.0, 7).med_us,
                    m == 3 ? "" : ",");
    }
    std::printf("  ],\n");

    // SFU 4-domain check (1M elements)
    int n_sfu = 1048576;
    std::vector<float> h_sfu_in(n_sfu), h_sfu_out(n_sfu);
    float *d_sin_buf = nullptr, *d_sout_buf = nullptr;
    CUDA_OK(cudaMalloc(&d_sin_buf, n_sfu * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_sout_buf, n_sfu * sizeof(float)));
    const char* fnames[7] = {"exp2f", "expf", "__expf", "sinf", "__sinf", "rsqrtf", "tanhf"};
    int fids[7] = {0, 1, 2, 3, 5, 7, 11};
    std::printf("  \"sfu_4domains\": [\n");
    for (int fi = 0; fi < 7; ++fi) {
        int fid = fids[fi];
        double gops_d[4] = {0}, max_err_d[2] = {0};
        for (int dom = 0; dom < 4; ++dom) {
            for (int i = 0; i < n_sfu; ++i) {
                if (dom == 0) h_sfu_in[i] = -3.0f + 6.0f * (float)i / (float)n_sfu;
                else if (dom == 1) h_sfu_in[i] = 100.0f + 99900.0f * (float)i / (float)n_sfu;
                else if (dom == 2) h_sfu_in[i] = 1e-40f * (float)((i & 1023) + 1);
                else h_sfu_in[i] = (i & 3) == 0 ? NAN : ((i & 3) == 1 ? INFINITY : 1.5f);
            }
            CUDA_OK(cudaMemcpy(d_sin_buf, h_sfu_in.data(), n_sfu * sizeof(float), cudaMemcpyHostToDevice));
            auto st = run_bench([&]() { sfu_eval_k<<<n_sfu / 256, 256>>>(d_sin_buf, d_sout_buf, n_sfu, fid); }, 30.0, 7);
            gops_d[dom] = (double)n_sfu / (st.med_us * 1e3);
            if (dom < 2) {
                CUDA_OK(cudaMemcpy(h_sfu_out.data(), d_sout_buf, n_sfu * sizeof(float), cudaMemcpyDeviceToHost));
                double merr = 0.0;
                for (int i = 0; i < n_sfu; i += 64) {
                    double x = (double)h_sfu_in[i], ref = 0.0;
                    if (fid == 0) ref = std::exp2(x);
                    else if (fid == 1 || fid == 2) ref = std::exp(x);
                    else if (fid == 3 || fid == 5) ref = std::sin(x);
                    else if (fid == 7) ref = 1.0 / std::sqrt(std::abs(x) + 1e-30);
                    else ref = std::tanh(x);
                    if (std::isfinite(ref) && std::isfinite(h_sfu_out[i])) {
                        merr = std::max(merr, std::abs((double)h_sfu_out[i] - ref));
                    }
                }
                max_err_d[dom] = merr;
            }
        }
        std::printf("    {\"fn\": \"%s\", \"norm_gs\": %.2f, \"norm_err\": %.3e, \"large_gs\": %.2f, \"large_err\": %.3e, \"sub_gs\": %.2f, \"nan_gs\": %.2f}%s\n",
                    fnames[fi], gops_d[0], max_err_d[0], gops_d[1], max_err_d[1], gops_d[2], gops_d[3], fi == 6 ? "" : ",");
    }
    std::printf("  ],\n");

    // 2.1: Prewarm Sensitivity (0ms vs 200ms on 16MiB, 256MiB, 1GiB)
    size_t n1g_f4 = (1024ull * 1024 * 1024) / sizeof(float4);
    float4 *s0_1g = nullptr, *s1_1g = nullptr;
    CUDA_OK(cudaMalloc(&s0_1g, n1g_f4 * sizeof(float4)));
    CUDA_OK(cudaMalloc(&s1_1g, n1g_f4 * sizeof(float4)));
    CUDA_OK(cudaMemset(s0_1g, 0x3c, n1g_f4 * sizeof(float4)));
    std::printf("  \"prewarm_sensitivity\": [\n");
    size_t p_sizes[3] = {16ull * 1024 * 1024, 256ull * 1024 * 1024, 1024ull * 1024 * 1024};
    const char* p_lbls[3] = {"16MiB", "256MiB", "1GiB"};
    for (int pi = 0; pi < 3; ++pi) {
        int n4 = (int)(p_sizes[pi] / sizeof(float4));
        int grd = (n4 + 255) / 256;
        // Compile first on tiny slice, then sleep 1.5s so GPU drops to 200 MHz idle!
        roofline_1r1w_k<<<1, 256>>>(s0_1g, s1_1g, 256, 0);
        CUDA_OK(cudaDeviceSynchronize());
        usleep(1500000);
        cudaEvent_t c0, c1; CUDA_OK(cudaEventCreate(&c0)); CUDA_OK(cudaEventCreate(&c1));
        CUDA_OK(cudaEventRecord(c0));
        roofline_1r1w_k<<<grd, 256>>>(s0_1g, s1_1g, n4, 0);
        CUDA_OK(cudaEventRecord(c1));
        CUDA_OK(cudaEventSynchronize(c1));
        float cold_ms = 0.0f; CUDA_OK(cudaEventElapsedTime(&cold_ms, c0, c1));
        CUDA_OK(cudaEventDestroy(c0)); CUDA_OK(cudaEventDestroy(c1));
        auto warm = run_bench([&]() { roofline_1r1w_k<<<grd, 256>>>(s0_1g, s1_1g, n4, 0); }, 200.0, 9);
        double b_tot = 2.0 * (double)p_sizes[pi];
        std::printf("    {\"size\": \"%s\", \"cold_0ms_copy_gbs\": %.2f, \"warm_200ms_copy_gbs\": %.2f}%s\n",
                    p_lbls[pi], b_tot / ((double)cold_ms * 1e6), b_tot / (warm.med_us * 1e3), pi == 2 ? "" : ",");
    }
    std::printf("  ],\n");

    // 2.2: Sattolo 1-Lap vs 4-Lap & TLB Page-Span Matrix
    uint64_t* d_cur = nullptr;
    CUDA_OK(cudaMalloc(&d_cur, 16));
    std::printf("  \"pchase_1lap_vs_4lap\": [\n");
    size_t ring_kbs[8] = {4, 32, 256, 1024, 16384, 65536, 98304, 262144};
    for (int ri = 0; ri < 8; ++ri) {
        size_t bytes = ring_kbs[ri] * 1024ull;
        size_t nodes = bytes / 128ull;
        std::vector<size_t> perm(nodes);
        std::iota(perm.begin(), perm.end(), 0);
        std::mt19937 rng(20261202 + ri);
        for (size_t i = nodes - 1; i > 0; --i) {
            std::uniform_int_distribution<size_t> dist(0, i - 1);
            std::swap(perm[i], perm[dist(rng)]);
        }
        std::vector<uint64_t> h_ring(nodes * 16, 0);
        for (size_t i = 0; i < nodes; ++i) h_ring[i * 16] = perm[i] * 16ull;
        uint64_t* d_ring = nullptr;
        CUDA_OK(cudaMalloc(&d_ring, h_ring.size() * sizeof(uint64_t)));
        CUDA_OK(cudaMemcpy(d_ring, h_ring.data(), h_ring.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(d_cur, 0, 8));
        int l1 = (int)std::min<size_t>(nodes, 65536);
        int l4 = l1 * 4;
        pchase_ring_k<<<1, 32>>>(d_ring, d_cur, (int)std::min<size_t>(nodes, 32768));
        CUDA_OK(cudaDeviceSynchronize());
        auto s1 = run_bench([&]() { pchase_ring_k<<<1, 32>>>(d_ring, d_cur, l1); }, 30.0, 7);
        auto s4 = run_bench([&]() { pchase_ring_k<<<1, 32>>>(d_ring, d_cur, l4); }, 30.0, 7);
        double ns1 = (s1.med_us * 1000.0) / l1;
        double ns4 = (s4.med_us * 1000.0) / l4;
        double inc = ((s4.med_us - s1.med_us) * 1000.0) / (3.0 * l1);
        std::printf("    {\"kib\": %zu, \"nodes\": %zu, \"lap1_ns\": %.2f, \"lap4_ns\": %.2f, \"inc_ns\": %.2f}%s\n",
                    ring_kbs[ri], nodes, ns1, ns4, inc, ri == 7 ? "" : ",");
        CUDA_OK(cudaFree(d_ring));
    }
    std::printf("  ],\n");

    // TLB Page-Span Matrix (64, 256, 1024, 4096 nodes x spacing 128B, 4KiB, 64KiB)
    std::printf("  \"tlb_page_span_ns\": [\n");
    int tlb_nodes[4] = {64, 256, 1024, 4096};
    size_t spacings[3] = {128, 4096, 65536};
    for (int ni = 0; ni < 4; ++ni) {
        int nd = tlb_nodes[ni];
        double res_ns[3] = {0};
        for (int si = 0; si < 3; ++si) {
            size_t sp_u64 = spacings[si] / 8;
            std::vector<int> p(nd);
            std::iota(p.begin(), p.end(), 0);
            std::mt19937 rng(999 + ni * 10 + si);
            for (int i = nd - 1; i > 0; --i) std::swap(p[i], p[rng() % i]);
            std::vector<uint64_t> hr((size_t)nd * sp_u64, 0);
            for (int i = 0; i < nd; ++i) hr[(size_t)i * sp_u64] = (uint64_t)p[i] * sp_u64;
            uint64_t* dr = nullptr;
            CUDA_OK(cudaMalloc(&dr, hr.size() * 8));
            CUDA_OK(cudaMemcpy(dr, hr.data(), hr.size() * 8, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemset(d_cur, 0, 8));
            auto a = run_bench([&]() { pchase_ring_k<<<1, 32>>>(dr, d_cur, 2048); }, 20.0, 5);
            auto b = run_bench([&]() { pchase_ring_k<<<1, 32>>>(dr, d_cur, 8192); }, 20.0, 5);
            res_ns[si] = ((b.med_us - a.med_us) * 1000.0) / (8192.0 - 2048.0);
            CUDA_OK(cudaFree(dr));
        }
        std::printf("    {\"nodes\": %d, \"sp128b_ns\": %.2f, \"sp4k_ns\": %.2f, \"sp64k_ns\": %.2f}%s\n",
                    nd, res_ns[0], res_ns[1], res_ns[2], ni == 3 ? "" : ",");
    }
    std::printf("  ],\n");

    // 2B & 2C: 5-Mode Stride Matrix (across 512 MiB > 64 MiB L2!), Global Hazards & Broadcast
    size_t n128m_f = 128ull * 1024 * 1024; // 512 MiB float
    float *sa = (float*)s0_1g, *sb = (float*)s1_1g, *sc = (float*)da4, *sd = (float*)db4;
    int n_sops = 4 * 1048576;
    std::vector<int> h_perm(n_sops);
    std::mt19937 prng(42);
    for (int i = 0; i < n_sops; ++i) h_perm[i] = prng() & (n128m_f - 1);
    int* d_perm = nullptr;
    CUDA_OK(cudaMalloc(&d_perm, n_sops * sizeof(int)));
    CUDA_OK(cudaMemcpy(d_perm, h_perm.data(), n_sops * sizeof(int), cudaMemcpyHostToDevice));

    std::printf("  \"stride_5mode_gbs\": [\n");
    int st_vals[7] = {1, 4, 16, 64, 256, 1024, 0}; // 0 = permutation
    for (int si = 0; si < 7; ++si) {
        int st = st_vals[si];
        int eff_st = (st >= 64) ? (st + 1) : st;
        double bw_m[5] = {0};
        double mult[5] = {1.0, 1.0, 2.0, 3.0, 3.0};
        for (int m = 0; m < 5; ++m) {
            auto r = run_bench([&]() { stride_5mode_k<<<n_sops / 256, 256>>>(sa, sb, sc, sd, d_perm, d_out, n128m_f - 1, eff_st, m, n_sops); }, 25.0, 5);
            bw_m[m] = (mult[m] * (double)n_sops * 4.0) / (r.med_us * 1e3);
        }
        std::printf("    {\"stride\": \"%s\", \"read\": %.2f, \"write\": %.2f, \"1r1w\": %.2f, \"2r1w\": %.2f, \"1r2w\": %.2f}%s\n",
                    st == 0 ? "permutation" : std::to_string(st).c_str(),
                    bw_m[0], bw_m[1], bw_m[2], bw_m[3], bw_m[4], si == 6 ? "" : ",");
    }
    std::printf("  ],\n");

    std::printf("  \"global_mem_hazards_us\": {\n");
    std::printf("    \"RAW_same\": %.2f, \"RAW_diff\": %.2f, \"WAR_same\": %.2f, \"WAR_diff\": %.2f, \"WAW_same\": %.2f, \"WAW_diff\": %.2f\n  },\n",
                run_bench([&]() { global_mem_hazard_k<<<1, 32>>>(d_out, 1024, 0, 0); }, 20.0, 7).med_us,
                run_bench([&]() { global_mem_hazard_k<<<1, 32>>>(d_out, 1024, 0, 64); }, 20.0, 7).med_us,
                run_bench([&]() { global_mem_hazard_k<<<1, 32>>>(d_out, 1024, 1, 0); }, 20.0, 7).med_us,
                run_bench([&]() { global_mem_hazard_k<<<1, 32>>>(d_out, 1024, 1, 64); }, 20.0, 7).med_us,
                run_bench([&]() { global_mem_hazard_k<<<1, 32>>>(d_out, 1024, 2, 0); }, 20.0, 7).med_us,
                run_bench([&]() { global_mem_hazard_k<<<1, 32>>>(d_out, 1024, 2, 64); }, 20.0, 7).med_us);

    std::printf("  \"const_vs_global_broadcast_us\": {\n");
    std::printf("    \"const_1\": %.2f, \"global_1\": %.2f, \"const_8\": %.2f, \"global_8\": %.2f, \"const_32\": %.2f, \"global_32\": %.2f\n  },\n",
                run_bench([&]() { broadcast_k<<<256, 256>>>(d_in, d_out, 65536, 1, true); }, 20.0, 7).med_us,
                run_bench([&]() { broadcast_k<<<256, 256>>>(d_in, d_out, 65536, 1, false); }, 20.0, 7).med_us,
                run_bench([&]() { broadcast_k<<<256, 256>>>(d_in, d_out, 65536, 8, true); }, 20.0, 7).med_us,
                run_bench([&]() { broadcast_k<<<256, 256>>>(d_in, d_out, 65536, 8, false); }, 20.0, 7).med_us,
                run_bench([&]() { broadcast_k<<<256, 256>>>(d_in, d_out, 65536, 32, true); }, 20.0, 7).med_us,
                run_bench([&]() { broadcast_k<<<256, 256>>>(d_in, d_out, 65536, 32, false); }, 20.0, 7).med_us);

    // 3B: cp.async vs LDG+STS across 8x8, 16x16, 32x32 vec4 + Dest XOR Verification
    int w_v4 = 2048; // 2048 * 2048 float4 = 64 MiB in + 64 MiB out
    std::vector<float> h_tp_in(2048 * 2048 * 4);
    for (size_t i = 0; i < h_tp_in.size(); ++i) h_tp_in[i] = (float)(i & 1023) * 0.25f;
    CUDA_OK(cudaMemcpy(da4, h_tp_in.data(), h_tp_in.size() * 4, cudaMemcpyHostToDevice));
    auto check_tp = [&](int tile, bool cp_a, bool dxor) -> std::pair<double, size_t> {
        CUDA_OK(cudaMemset(dc4, 0, h_tp_in.size() * 4));
        int tx = w_v4 / tile;
        int grd = tx * tx;
        Stat2 st;
        if (tile == 8) {
            if (cp_a && dxor) st = run_bench([&]() { async_tile_tp_k<8, true, true><<<grd, 256>>>(da4, dc4, tx, w_v4); }, 30.0, 7);
            else if (cp_a) st = run_bench([&]() { async_tile_tp_k<8, true, false><<<grd, 256>>>(da4, dc4, tx, w_v4); }, 30.0, 7);
            else st = run_bench([&]() { async_tile_tp_k<8, false, false><<<grd, 256>>>(da4, dc4, tx, w_v4); }, 30.0, 7);
        } else if (tile == 16) {
            if (cp_a) st = run_bench([&]() { async_tile_tp_k<16, true, false><<<grd, 256>>>(da4, dc4, tx, w_v4); }, 30.0, 7);
            else st = run_bench([&]() { async_tile_tp_k<16, false, false><<<grd, 256>>>(da4, dc4, tx, w_v4); }, 30.0, 7);
        } else {
            if (cp_a) st = run_bench([&]() { async_tile_tp_k<32, true, false><<<grd, 256>>>(da4, dc4, tx, w_v4); }, 30.0, 7);
            else st = run_bench([&]() { async_tile_tp_k<32, false, false><<<grd, 256>>>(da4, dc4, tx, w_v4); }, 30.0, 7);
        }
        std::vector<float> h_tp_out(h_tp_in.size());
        CUDA_OK(cudaMemcpy(h_tp_out.data(), dc4, h_tp_out.size() * 4, cudaMemcpyDeviceToHost));
        size_t errs = 0;
        for (int r = 0; r < 64; ++r) {
            for (int c = 0; c < 64; ++c) {
                for (int k = 0; k < 4; ++k) {
                    if (h_tp_out[(c * w_v4 + r) * 4 + k] != h_tp_in[(r * w_v4 + c) * 4 + k]) ++errs;
                }
            }
        }
        return {st.med_us, errs};
    };
    auto r8_dx = check_tp(8, true, true);
    auto r8_cp = check_tp(8, true, false);
    auto r8_ls = check_tp(8, false, false);
    auto r16_cp = check_tp(16, true, false);
    auto r16_ls = check_tp(16, false, false);
    auto r32_cp = check_tp(32, true, false);
    auto r32_ls = check_tp(32, false, false);
    std::printf("  \"cp_async_tiles\": {\n");
    std::printf("    \"8x8_dest_xor_cp_us\": %.2f, \"8x8_dest_xor_errs\": %zu,\n", r8_dx.first, r8_dx.second);
    std::printf("    \"8x8_cp_us\": %.2f, \"8x8_ldg_sts_us\": %.2f,\n", r8_cp.first, r8_ls.first);
    std::printf("    \"16x16_cp_us\": %.2f, \"16x16_ldg_sts_us\": %.2f,\n", r16_cp.first, r16_ls.first);
    std::printf("    \"32x32_cp_us\": %.2f, \"32x32_ldg_sts_us\": %.2f\n  },\n", r32_cp.first, r32_ls.first);

    // 5: 13-Bucket Atomics, Scope x Order, Fence, Typed gl=1/8/32, Local/Peer/Host RTT
    uint32_t* d_bins = nullptr;
    CUDA_OK(cudaMalloc(&d_bins, 65536 * sizeof(uint32_t)));
    CUDA_OK(cudaMemset(d_bins, 0, 65536 * sizeof(uint32_t)));
    std::printf("  \"atomic_13bucket_gops\": {");
    double tot_aops = 256.0 * 256.0 * 64.0;
    for (int p = 0; p <= 12; ++p) {
        int B = 1 << p;
        auto st = run_bench([&]() { atomic_13bucket_k<<<256, 256>>>(d_bins, (uint32_t)(B - 1), 64); }, p == 0 ? 50.0 : 20.0, 7);
        std::printf("\"%d\": %.3f%s", B, tot_aops / (st.med_us * 1e3), p == 12 ? "" : ", ");
    }
    std::printf("},\n");

    std::printf("  \"atomic_scope_order_gops\": {");
    const char* sc_names[4] = {"relaxed", "cta_acq_rel", "gpu_acq_rel", "sys_acq_rel"};
    for (int m = 0; m < 4; ++m) {
        auto st = run_bench([&]() { atomic_scope_order_k<<<256, 256>>>(d_bins, m, 64); }, 25.0, 7);
        std::printf("\"%s\": %.2f%s", sc_names[m], tot_aops / (st.med_us * 1e3), m == 3 ? "" : ", ");
    }
    std::printf("},\n");

    std::printf("  \"fence_cost_us\": {\"empty_128x64_us\": %.2f, \"4writes_128x64_us\": %.2f},\n",
                run_bench([&]() { fence_cost_k<<<128, 64>>>(d_bins, 64, false); }, 20.0, 7).med_us,
                run_bench([&]() { fence_cost_k<<<128, 64>>>(d_bins, 64, true); }, 20.0, 7).med_us);

    unsigned long long* d_au64 = nullptr;
    double* d_af64 = nullptr;
    CUDA_OK(cudaMalloc(&d_au64, 65536 * 8));
    CUDA_OK(cudaMalloc(&d_af64, 65536 * 8));
    std::printf("  \"typed_gl_atomics_gops\": [\n");
    const char* t_names[7] = {"ADD_u32", "ADD_u64", "ADD_f32", "MIN_u32", "XOR_u32", "EXCH_u32", "CAS_INC_u32"};
    int t_ids[7] = {0, 1, 2, 3, 4, 5, 7};
    int gls[3] = {1, 8, 32};
    double t_tot = 128.0 * 256.0 * 32.0;
    for (int ti = 0; ti < 7; ++ti) {
        double g_v[3], s_v[3];
        for (int gi = 0; gi < 3; ++gi) {
            g_v[gi] = t_tot / (run_bench([&]() { typed_gl_atomic_k<<<128, 256>>>(d_bins, d_au64, d_cf, d_af64, t_ids[ti], gls[gi], false, 32); }, 15.0, 5).med_us * 1e3);
            s_v[gi] = t_tot / (run_bench([&]() { typed_gl_atomic_k<<<128, 256>>>(d_bins, d_au64, d_cf, d_af64, t_ids[ti], gls[gi], true, 32); }, 15.0, 5).med_us * 1e3);
        }
        std::printf("    {\"op\": \"%s\", \"global_gl1_8_32\": [%.2f, %.2f, %.2f], \"shared_gl1_8_32\": [%.2f, %.2f, %.2f]}%s\n",
                    t_names[ti], g_v[0], g_v[1], g_v[2], s_v[0], s_v[1], s_v[2], ti == 6 ? "" : ",");
    }
    std::printf("  ],\n");

    // Local vs Peer (PPU 0 -> PPU 1 ICN2) vs Host-Pinned Atomic RTT
    uint32_t* h_pin_slot = nullptr;
    CUDA_OK(cudaHostAlloc(&h_pin_slot, 64, cudaHostAllocMapped));
    uint32_t* d_host_slot = nullptr;
    CUDA_OK(cudaHostGetDevicePointer(&d_host_slot, h_pin_slot, 0));
    double peer_slope_ns = -1.0;
    int ndev = 0;
    CUDA_OK(cudaGetDeviceCount(&ndev));
    if (ndev >= 2) {
        int can_p = 0;
        CUDA_OK(cudaDeviceCanAccessPeer(&can_p, 0, 1));
        if (can_p) {
            cudaDeviceEnablePeerAccess(1, 0);
            cudaGetLastError();
            CUDA_OK(cudaSetDevice(1));
            uint32_t* d_peer_slot = nullptr;
            CUDA_OK(cudaMalloc(&d_peer_slot, 64));
            CUDA_OK(cudaSetDevice(0));
            double p128 = run_bench([&]() { dep_atomic_steps_k<<<1, 32>>>(d_peer_slot, 128); }, 20.0, 7).med_us;
            double p2048 = run_bench([&]() { dep_atomic_steps_k<<<1, 32>>>(d_peer_slot, 2048); }, 20.0, 7).med_us;
            peer_slope_ns = ((p2048 - p128) * 1000.0) / (2048.0 - 128.0);
            CUDA_OK(cudaSetDevice(1));
            CUDA_OK(cudaFree(d_peer_slot));
            CUDA_OK(cudaSetDevice(0));
        }
    }
    double l128 = run_bench([&]() { dep_atomic_steps_k<<<1, 32>>>(d_bins, 128); }, 20.0, 7).med_us;
    double l2048 = run_bench([&]() { dep_atomic_steps_k<<<1, 32>>>(d_bins, 2048); }, 20.0, 7).med_us;
    double h128 = run_bench([&]() { dep_atomic_steps_k<<<1, 32>>>(d_host_slot, 128); }, 20.0, 7).med_us;
    double h2048 = run_bench([&]() { dep_atomic_steps_k<<<1, 32>>>(d_host_slot, 2048); }, 20.0, 7).med_us;
    std::printf("  \"atomic_placement_rtt_ns\": {\"local_slope_ns\": %.2f, \"icn2_peer_slope_ns\": %.2f, \"host_pinned_slope_ns\": %.2f},\n",
                ((l2048 - l128) * 1000.0) / 1920.0, peer_slope_ns, ((h2048 - h128) * 1000.0) / 1920.0);

    // 6.2 & 6.3: Mul plain vs vec4 & Row Sum Neighbor Width Scan
    int n4m = 4 * 1048576;
    auto mul_p = run_bench([&]() { op_mul_plain_k<<<n4m / 256, 256>>>(sa, sb, sc, n4m); }, 100.0, 9);
    auto mul_v = run_bench([&]() { op_mul_vec4_k<<<(n4m / 4) / 256, 256>>>((float4*)sa, (float4*)sb, (float4*)sc, n4m / 4); }, 100.0, 9);
    auto rsum_8k = run_bench([&]() { row_reduce_k<<<128, 256>>>(sa, sc, 8192, false); }, 100.0, 9);
    auto rmax_8k = run_bench([&]() { row_reduce_k<<<128, 256>>>(sa, sc, 8192, true); }, 100.0, 9);
    std::printf("  \"m6_extra_ops\": {\n");
    std::printf("    \"mul_4x1m_plain_us\": %.2f, \"mul_4x1m_vec4_us\": %.2f,\n", mul_p.med_us, mul_v.med_us);
    std::printf("    \"row_sum_128x8192_us\": %.2f, \"row_max_128x8192_us\": %.2f,\n", rsum_8k.med_us, rmax_8k.med_us);
    std::printf("    \"row_sum_width_scan_us\": {");
    int w_scan[8] = {1023, 1024, 1025, 4095, 4096, 4097, 16384, 65536};
    for (int wi = 0; wi < 8; ++wi) {
        auto sw = run_bench([&]() { row_reduce_k<<<128, 256>>>(sa, sc, w_scan[wi], false); }, 30.0, 7);
        std::printf("\"%d\": %.2f%s", w_scan[wi], sw.med_us, wi == 7 ? "" : ", ");
    }
    std::printf("}\n  }\n}\n");

    return 0;
}
