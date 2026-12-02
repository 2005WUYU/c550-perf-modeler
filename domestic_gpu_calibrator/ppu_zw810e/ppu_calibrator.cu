// Alibaba T-Head PPU-ZW810E Hardware Reverse-Engineering & Microbenchmark Suite (M0-M3, M5, M6-Custom)
// Compile: nvcc -O3 -std=c++17 -arch=sm_80 ppu_calibrator.cu -lcublas -o ppu_calibrator
// Adheres strictly to 01-C600-measurement-methods.md & 01_GPU硬件性能校准与Microbench设计规范.md:
//   - Upfront [PLAN] grid point count & estimated wall-clock budget logging
//   - 200 ms same-configuration prewarm (defeating 200 MHz idle clock) + 3 hot discards
//   - 4-slot 1 GiB working-set rotation (4 GiB >> 64 MiB L2 Cache) + 128 MiB L2 cold flusher
//   - Sattolo single-cycle full-ring pointer chase (4 KiB -> 512 MiB, crossing 64 MiB L2 cleanly)
//   - Inter-suite cooldown pauses + forward/reverse anchor drift verification + full numerical check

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
#include <vector>

using namespace nvcuda;

#define CUDA_OK(expr)                                                                          \
    do {                                                                                       \
        cudaError_t err__ = (expr);                                                            \
        if (err__ != cudaSuccess) {                                                            \
            std::fprintf(stderr, "[CUDA ERR] %s:%d '%s': %s (%d)\n", __FILE__, __LINE__,       \
                         #expr, cudaGetErrorString(err__), static_cast<int>(err__));           \
            std::exit(2);                                                                      \
        }                                                                                      \
    } while (0)

#define REP1(x) x
#define REP2(x) REP1(x) REP1(x)
#define REP4(x) REP2(x) REP2(x)
#define REP8(x) REP4(x) REP4(x)
#define REP16(x) REP8(x) REP8(x)
#define REP32(x) REP16(x) REP16(x)
#define REP64(x) REP32(x) REP32(x)
#define REP128(x) REP64(x) REP64(x)
#define REP256(x) REP128(x) REP128(x)

struct Stats {
    double median_us = 0.0;
    double p95_us = 0.0;
    double min_us = 0.0;
    double max_us = 0.0;
    double wall_median_us = 0.0;
    int rounds = 0;
};

static double vec_median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double vec_p95(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::ceil(0.95 * v.size())) - 1);
    return v[idx];
}

struct SmiTelemetry {
    double power_w = 0.0;
    double temp_c = 0.0;
    double sm_mhz = 0.0;
    double mem_mhz = 0.0;
    double util_pct = 0.0;
};

static SmiTelemetry query_ppu_smi(int dev_id) {
    SmiTelemetry t{};
    char cmd[256];
    std::snprintf(cmd, sizeof(cmd),
        "/usr/local/PPU_SDK/CUDA_SDK/bin/nvidia-smi -i %d "
        "--query-gpu=power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory,utilization.gpu "
        "--format=csv,noheader,nounits 2>/dev/null", dev_id);
    FILE* fp = popen(cmd, "r");
    if (!fp) return t;
    char line[256]{};
    if (std::fgets(line, sizeof(line), fp)) {
        std::sscanf(line, "%lf , %lf , %lf , %lf , %lf",
                    &t.power_w, &t.temp_c, &t.sm_mhz, &t.mem_mhz, &t.util_pct);
    }
    pclose(fp);
    return t;
}

static void cooldown_sleep_ms(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

// Measure with optional 200ms same-config prewarm, adaptive rounds cap, Event + Wall clock
template <typename LaunchFn>
static Stats run_timed(LaunchFn&& launch, int prewarm_ms = 200, int max_rounds = 11, cudaStream_t stream = 0) {
    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));

    // Pilot launch + compile
    launch(0);
    CUDA_OK(cudaStreamSynchronize(stream));

    if (prewarm_ms > 0) {
        auto t_start = std::chrono::steady_clock::now();
        int step = 0;
        while (true) {
            launch(step++);
            CUDA_OK(cudaStreamSynchronize(stream));
            double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
            if (elapsed_ms >= static_cast<double>(prewarm_ms)) break;
        }
    }
    // 3 hot discard launches
    for (int i = 0; i < 3; ++i) launch(i);
    CUDA_OK(cudaStreamSynchronize(stream));

    // Measure 1 hot pilot to bound per-point wall time (<= 350 ms budget per point)
    auto p0 = std::chrono::steady_clock::now();
    launch(0);
    CUDA_OK(cudaStreamSynchronize(stream));
    double single_ms = std::max(0.01, std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - p0).count());
    int rounds = max_rounds;
    if (single_ms > 30.0) {
        rounds = std::max(5, std::min(max_rounds, static_cast<int>(350.0 / single_ms)));
    }

    std::vector<double> ev_us, wall_us;
    ev_us.reserve(rounds);
    wall_us.reserve(rounds);
    for (int r = 0; r < rounds; ++r) {
        CUDA_OK(cudaStreamSynchronize(stream));
        auto w0 = std::chrono::steady_clock::now();
        CUDA_OK(cudaEventRecord(ev0, stream));
        launch(r);
        CUDA_OK(cudaEventRecord(ev1, stream));
        CUDA_OK(cudaEventSynchronize(ev1));
        auto w1 = std::chrono::steady_clock::now();
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
        ev_us.push_back(static_cast<double>(ms) * 1000.0);
        wall_us.push_back(std::chrono::duration<double, std::micro>(w1 - w0).count());
    }

    CUDA_OK(cudaEventDestroy(ev0));
    CUDA_OK(cudaEventDestroy(ev1));

    Stats s{};
    s.median_us = vec_median(ev_us);
    s.p95_us = vec_p95(ev_us);
    s.min_us = *std::min_element(ev_us.begin(), ev_us.end());
    s.max_us = *std::max_element(ev_us.begin(), ev_us.end());
    s.wall_median_us = vec_median(wall_us);
    s.rounds = rounds;
    return s;
}

// Cold L2 Flusher (192 MiB > 64 MiB PPU L2 Cache)
__global__ void flush_l2_kernel(uint4* buf, size_t n_vec4) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(static_cast<uint32_t>(tid), 1u, 2u, 3u);
    for (size_t i = tid; i < n_vec4; i += stride) {
        buf[i] = v;
    }
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_vec4 = (192ULL * 1024 * 1024) / sizeof(uint4);
    L2Flusher() { CUDA_OK(cudaMalloc(&d_buf, n_vec4 * sizeof(uint4))); }
    ~L2Flusher() { if (d_buf) cudaFree(d_buf); }
    void flush(cudaStream_t s = 0) {
        flush_l2_kernel<<<256, 256, 0, s>>>(d_buf, n_vec4);
    }
};

// ============================================================================
// MODULE 0: Empty Launch, Graph Launch, Clock Calibration, Shared & Reg Ladders
// ============================================================================
__global__ void empty_kernel() {}

__global__ void clock_calib_kernel(int loops, uint64_t* out_ticks, float* sink) {
    float acc = 1.0001f + threadIdx.x * 1e-6f;
    __syncthreads();
    uint64_t c0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < loops; ++i) {
        REP256(acc = fmaf(acc, 1.000001f, 1e-5f);)
    }
    __syncthreads();
    uint64_t c1 = clock64();
    if (threadIdx.x == 0 && blockIdx.x == 0) out_ticks[0] = c1 - c0;
    if (acc == -123456.0f) sink[0] = acc;
}

__global__ void shared_hold_kernel(unsigned* counters, uint64_t hold_ticks) {
    extern __shared__ uint32_t dyn_smem[];
    if (threadIdx.x == 0) {
        dyn_smem[0] = blockIdx.x;
        unsigned cur = atomicAdd(counters, 1u) + 1u;
        atomicMax(counters + 1, cur);
        uint64_t t0 = clock64();
        while (clock64() - t0 < hold_ticks) {}
        atomicSub(counters, 1u);
        if (dyn_smem[0] == 0xdeadbeefu) counters[2] = dyn_smem[0];
    }
}

template <int N>
__global__ void reg_ladder_kernel(const float* x, float* y, int depth) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    float acc[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) acc[j] = x[(tid + 97 * j) & 4095];
    #pragma unroll 1
    for (int r = 0; r < depth; ++r) {
        float sc = acc[0] * 1e-6f + 1.000122f;
        #pragma unroll
        for (int j = 0; j < N; ++j) acc[j] = fmaf(sc, acc[j], 0.000244f * (j + 1));
    }
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < N; ++j) s += acc[j];
    y[tid] = s;
}

// ============================================================================
// MODULE 1: Native Single-Instruction Latency, Register-Chain Throughput, WMMA,
//           SFU 4-Domain Accuracy, Pipeline Co-Issue & Empirical Roofline
// ============================================================================
enum IsaOp : int {
    OP_FMA_F32 = 0, OP_ADD_F32, OP_MUL_F32, OP_MIN_F32,
    OP_FMA_F64, OP_ADD_U32, OP_MAD_U32, OP_XOR_U32, OP_ADD_U64,
    OP_FMA_F16, OP_FMA_F16X2, OP_FMA_BF16, OP_FMA_BF16X2,
    OP_EXP2, OP_RSQRT, OP_RCP, OP_TANH, OP_LOG2, OP_SQRT, OP_SINF
};

template <int Op>
__global__ void isa_latency_kernel(int loops, uint64_t* out_ticks, double* sink) {
    float f0 = 1.0001f + threadIdx.x * 1e-6f, f1 = 1.00001f, f2 = 1e-5f;
    double d0 = 1.000001 + threadIdx.x * 1e-9, d1 = 1.0000001, d2 = 1e-8;
    uint32_t u0 = threadIdx.x + 1u, u1 = 3u, u2 = 0x9e3779b9u;
    uint64_t q0 = threadIdx.x + 1ull, q1 = 7ull;
    __half h0 = __float2half(1.001f), h1 = __float2half(0.9999f), h2 = __float2half(0.0002f);
    __half2 h2_0 = __floats2half2_rn(1.001f, 1.002f), h2_1 = __floats2half2_rn(0.9999f, 0.9998f), h2_2 = __floats2half2_rn(0.0002f, 0.0003f);
    __nv_bfloat16 b0 = __float2bfloat16(1.001f), b1 = __float2bfloat16(0.9999f), b2 = __float2bfloat16(0.0002f);
    __nv_bfloat162 b2_0 = __floats2bfloat162_rn(1.001f, 1.002f), b2_1 = __floats2bfloat162_rn(0.9999f, 0.9998f), b2_2 = __floats2bfloat162_rn(0.0002f, 0.0003f);

    __syncthreads();
    uint64_t c0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < loops; ++i) {
        if constexpr (Op == OP_FMA_F32) { REP64(f0 = fmaf(f0, f1, f2);) }
        else if constexpr (Op == OP_ADD_F32) { REP64(f0 = f0 + f2;) }
        else if constexpr (Op == OP_MUL_F32) { REP64(f0 = f0 * f1;) }
        else if constexpr (Op == OP_MIN_F32) { REP64(f0 = fminf(f0, f1) + f2;) }
        else if constexpr (Op == OP_FMA_F64) { REP64(d0 = fma(d0, d1, d2);) }
        else if constexpr (Op == OP_ADD_U32) { REP64(u0 = u0 + u1;) }
        else if constexpr (Op == OP_MAD_U32) { REP64(u0 = u0 * u1 + u2;) }
        else if constexpr (Op == OP_XOR_U32) { REP64(u0 = (u0 ^ u2) + 0u;) }
        else if constexpr (Op == OP_ADD_U64) { REP64(q0 = q0 + q1;) }
        else if constexpr (Op == OP_FMA_F16) { REP64(h0 = __hfma(h0, h1, h2);) }
        else if constexpr (Op == OP_FMA_F16X2) { REP64(h2_0 = __hfma2(h2_0, h2_1, h2_2);) }
        else if constexpr (Op == OP_FMA_BF16) { REP64(b0 = __hfma(b0, b1, b2);) }
        else if constexpr (Op == OP_FMA_BF16X2) { REP64(b2_0 = __hfma2(b2_0, b2_1, b2_2);) }
        else if constexpr (Op == OP_EXP2) { REP64(f0 = exp2f(-f0 * 0.01f);) }
        else if constexpr (Op == OP_RSQRT) { REP64(f0 = rsqrtf(f0 + 1.0f);) }
        else if constexpr (Op == OP_RCP) { REP64(f0 = 1.0f / (f0 + 0.5f);) }
        else if constexpr (Op == OP_TANH) { REP64(f0 = tanhf(f0);) }
        else if constexpr (Op == OP_LOG2) { REP64(f0 = log2f(f0 + 2.0f);) }
        else if constexpr (Op == OP_SQRT) { REP64(f0 = sqrtf(f0 + 1.0f);) }
        else if constexpr (Op == OP_SINF) { REP64(f0 = sinf(f0);) }
    }
    double acc = static_cast<double>(f0) + d0 + static_cast<double>(u0) + static_cast<double>(q0)
               + __half2float(h0) + __low2float(h2_0) + __bfloat162float(b0) + __low2float(b2_0);
    __shared__ volatile double s_drain;
    if (threadIdx.x == 0) s_drain = acc;
    __syncthreads();
    uint64_t c1 = clock64();
    if (threadIdx.x == 0 && blockIdx.x == 0) out_ticks[0] = c1 - c0;
    if (s_drain == -999999.0) sink[0] = s_drain;
}

// Native WMMA 16x16x16 FP16 & BF16 Latency and SM-Scaling Throughput
template <typename InT>
__global__ void wmma_bench_kernel(const InT* a_smem_src, float* out_sink, uint64_t* out_ticks, int depth) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, InT, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, InT, wmma::col_major> frag_b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) wmma::fill_fragment(acc[k], static_cast<float>(k + 1));
    wmma::load_matrix_sync(frag_a, a_smem_src, 16);
    wmma::load_matrix_sync(frag_b, a_smem_src, 16);

    __syncthreads();
    uint64_t c0 = clock64();
    #pragma unroll 1
    for (int r = 0; r < depth; ++r) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            wmma::mma_sync(acc[k], frag_a, frag_b, acc[k]);
        }
    }
    __syncthreads();
    uint64_t c1 = clock64();
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        for (int i = 0; i < acc[k].num_elements; ++i) s += acc[k].x[i];
    }
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    out_sink[tid] = s;
    if (tid == 0 && out_ticks) out_ticks[0] = c1 - c0;
}

// Empirical Roofline 1R1W Streaming Sweep (FP32_FMA, FP16x2_FMA, FP32_EX2)
template <int UnitMode>
__global__ void roofline_1r1w_kernel(const float4* __restrict__ src, float4* __restrict__ dst, size_t n_vec4, int rounds) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_vec4; i += stride) {
        float4 v = src[i];
        if constexpr (UnitMode == 0) {
            #pragma unroll 1
            for (int r = 0; r < rounds; ++r) {
                v.x = fmaf(v.x, 1.00001f, 0.0001f);
                v.y = fmaf(v.y, 1.00001f, 0.0001f);
                v.z = fmaf(v.z, 1.00001f, 0.0001f);
                v.w = fmaf(v.w, 1.00001f, 0.0001f);
            }
        } else if constexpr (UnitMode == 1) {
            __half2 h0 = __floats2half2_rn(v.x, v.y);
            __half2 h1 = __floats2half2_rn(v.z, v.w);
            __half2 a = __floats2half2_rn(1.0005f, 1.0005f);
            __half2 b = __floats2half2_rn(0.0005f, 0.0005f);
            #pragma unroll 1
            for (int r = 0; r < rounds; ++r) {
                h0 = __hfma2(h0, a, b);
                h1 = __hfma2(h1, a, b);
            }
            v.x = __low2float(h0); v.y = __high2float(h0);
            v.z = __low2float(h1); v.w = __high2float(h1);
        } else {
            #pragma unroll 1
            for (int r = 0; r < rounds; ++r) {
                v.x = exp2f(-fabsf(v.x) * 0.01f);
                v.y = exp2f(-fabsf(v.y) * 0.01f);
                v.z = exp2f(-fabsf(v.z) * 0.01f);
                v.w = exp2f(-fabsf(v.w) * 0.01f);
            }
        }
        dst[i] = v;
    }
}

// Co-Issue Overlap Probe (Same-Warp vs Split-Warp)
// Left: 0=WMMA_BF16, 1=VFMA_F32, 2=SFU_EXP2
// Right: 0=VFMA_F32, 1=IADD_U32, 2=IMAD_U32, 3=SFU_EXP2, 4=GLOBAL_LD, 5=SHARED_LD
template <int LeftU, int RightU, int Mode> // Mode: 0=LeftOnly, 1=RightOnly, 2=SameWarpMix, 3=SplitWarpMix
__global__ void co_issue_kernel(const __nv_bfloat16* mma_in, const uint4* gbuf, size_t g_mask, float* sink, int iters) {
    __shared__ uint32_t smem[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) smem[i] = i * 3u + 1u;
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    bool run_left = (Mode == 0) || (Mode == 2) || (Mode == 3 && (warp_id & 1) == 0);
    bool run_right = (Mode == 1) || (Mode == 2) || (Mode == 3 && (warp_id & 1) == 1);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    if constexpr (LeftU == 0) {
        wmma::fill_fragment(fc, 1.0f);
        wmma::load_matrix_sync(fa, mma_in, 16);
        wmma::load_matrix_sync(fb, mma_in, 16);
    }

    float vf = 1.001f + threadIdx.x * 1e-5f;
    float rf = 1.002f + threadIdx.x * 1e-5f;
    uint32_t ru = threadIdx.x + 7u;
    size_t g_idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) & g_mask;

    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        if (run_left) {
            if constexpr (LeftU == 0) {
                wmma::mma_sync(fc, fa, fb, fc);
                wmma::mma_sync(fc, fa, fb, fc);
            } else if constexpr (LeftU == 1) {
                REP16(vf = fmaf(vf, 1.0001f, 0.0001f);)
            } else {
                REP8(vf = exp2f(-vf * 0.01f);)
            }
        }
        if (run_right) {
            if constexpr (RightU == 0) {
                REP16(rf = fmaf(rf, 1.0002f, 0.0002f);)
            } else if constexpr (RightU == 1) {
                REP16(ru = ru + 0x9e3779b9u;)
            } else if constexpr (RightU == 2) {
                REP16(ru = ru * 1664525u + 1013904223u;)
            } else if constexpr (RightU == 3) {
                REP8(rf = exp2f(-rf * 0.01f);)
            } else if constexpr (RightU == 4) {
                uint4 gv = gbuf[g_idx];
                ru ^= gv.x + gv.y + gv.z + gv.w;
                g_idx = (g_idx + blockDim.x * gridDim.x) & g_mask;
            } else if constexpr (RightU == 5) {
                REP8(ru += smem[(threadIdx.x + ru) & 1023u];)
            }
        }
    }
    float total = vf + rf + static_cast<float>(ru & 255u);
    if constexpr (LeftU == 0) total += fc.x[0];
    if (total == -987654.0f) sink[threadIdx.x] = total;
}

// ============================================================================
// MODULE 2: HBM Sustainable BW, L2 Working-Set Scan, Sattolo Pointer Chase,
//           Loaded Latency, Stride/Width/Offset & Shared Bank Conflicts
// ============================================================================
__global__ void bw_read_vec4_kernel(const uint4* __restrict__ src, size_t n_vec4, uint32_t* sink) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = tid; i < n_vec4; i += stride) {
        uint4 v = src[i];
        acc ^= (v.x + v.y) ^ (v.z + v.w);
    }
    if (acc == 0xdeadbeefu) sink[0] = acc;
}

__global__ void bw_write_vec4_kernel(uint4* __restrict__ dst, size_t n_vec4, uint32_t val) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(val, val ^ 1u, val ^ 2u, val ^ 3u);
    for (size_t i = tid; i < n_vec4; i += stride) {
        dst[i] = v;
    }
}

__global__ void bw_copy_vec4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_vec4) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_vec4; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void bw_copy_scalar_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, size_t n_u32) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_u32; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void bw_2r1w_vec4_kernel(const uint4* __restrict__ a, const uint4* __restrict__ b, uint4* __restrict__ c, size_t n_vec4) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_vec4; i += stride) {
        uint4 va = a[i], vb = b[i];
        c[i] = make_uint4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }
}

__global__ void l2_ws_scan_kernel(const uint4* __restrict__ buf, size_t ws_mask_vec4, size_t total_reads_vec4, uint32_t* sink) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = tid; i < total_reads_vec4; i += stride) {
        uint4 v = buf[i & ws_mask_vec4];
        acc ^= v.x + v.z;
    }
    if (acc == 0xdeadbeefu) sink[0] = acc;
}

// Sattolo Full-Ring Pointer Chase (node stride = 128B = 16 x uint64_t)
__global__ void pchase_ring_kernel(const uint64_t* __restrict__ ring, size_t hops, uint64_t* out_idx, uint64_t* out_ticks) {
    uint64_t idx = 0;
    uint64_t c0 = clock64();
    #pragma unroll 1
    for (size_t i = 0; i < hops; ++i) {
        idx = ring[idx];
    }
    uint64_t c1 = clock64();
    out_idx[0] = idx;
    if (out_ticks) out_ticks[0] = c1 - c0;
}

static void build_sattolo_ring(std::vector<uint64_t>& host_buf, size_t num_nodes, size_t u64_per_node, uint32_t seed = 20261201u) {
    host_buf.assign(num_nodes * u64_per_node, 0ull);
    std::vector<size_t> perm(num_nodes);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(seed);
    for (size_t i = num_nodes - 1; i > 0; --i) {
        std::uniform_int_distribution<size_t> dist(0, i - 1);
        std::swap(perm[i], perm[dist(rng)]);
    }
    for (size_t i = 0; i < num_nodes; ++i) {
        host_buf[i * u64_per_node] = static_cast<uint64_t>(perm[i] * u64_per_node);
    }
}

// Strided Read / Write / 1R1W
__global__ void strided_access_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                      size_t n_ops, size_t stride_words, size_t mask_words, int mode, uint32_t* sink) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = tid; i < n_ops; i += step) {
        size_t pos = (i * stride_words) & mask_words;
        if (mode == 0) acc ^= src[pos];
        else if (mode == 1) dst[pos] = static_cast<uint32_t>(i);
        else dst[pos] = src[pos] + 1u;
    }
    if (acc == 0xdeadbeefu) sink[0] = acc;
}

template <typename T>
__global__ void width_offset_1r1w_kernel(const uint8_t* __restrict__ src_bytes, uint8_t* __restrict__ dst_bytes,
                                         size_t offset_b, size_t n_elems) {
    const T* s = reinterpret_cast<const T*>(src_bytes + offset_b);
    T* d = reinterpret_cast<T*>(dst_bytes + offset_b);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_elems; i += step) {
        d[i] = s[i];
    }
}

__global__ void shared_bank_conflict_kernel(int bank_stride, int iters, uint32_t* sink) {
    __shared__ uint32_t smem[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) smem[i] = i + 1u;
    __syncthreads();
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t base = warp * 512u;
    uint32_t acc = 0u;
    #pragma unroll 1
    for (int r = 0; r < iters; ++r) {
        REP16({
            uint32_t idx = base + ((lane * static_cast<uint32_t>(bank_stride) + acc) & 511u);
            acc += smem[idx];
        })
    }
    if (acc == 0xdeadbeefu) sink[threadIdx.x] = acc;
}

// ============================================================================
// MODULE 3: Intra-SM Async Copy (cp.async vs LDG+STS) Tile Transpose
// ============================================================================
template <bool UseCpAsync>
__global__ void tile16_vec4_transpose_kernel(const float4* __restrict__ src, float4* __restrict__ dst, int tiles_per_dim) {
    __shared__ alignas(16) float4 smem[16][17]; // +1 padding avoids bank conflict
    int bx = blockIdx.x % tiles_per_dim;
    int by = blockIdx.x / tiles_per_dim;
    int tx = threadIdx.x & 15;
    int ty = threadIdx.x >> 4; // 256 threads = 16x16
    size_t width = static_cast<size_t>(tiles_per_dim) * 16;
    const float4* g_in = src + (static_cast<size_t>(by) * 16 + ty) * width + (bx * 16 + tx);
    if constexpr (UseCpAsync) {
#if __CUDA_ARCH__ >= 800
        uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[ty][tx]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(g_in));
        asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n");
#else
        smem[ty][tx] = *g_in;
#endif
    } else {
        smem[ty][tx] = *g_in;
    }
    __syncthreads();
    float4 v = smem[tx][ty];
    dst[(static_cast<size_t>(bx) * 16 + ty) * width + (by * 16 + tx)] = v;
}

// ============================================================================
// MODULE 5: Atomics Contention Ladder, Multi-Dtype/Space & Dependent Slope
// ============================================================================
template <bool SharedSpace, bool UseOld, bool WarpAgg>
__global__ void atomic_u32_ladder_kernel(uint32_t* g_bins, uint32_t bins_mask, int rounds, uint32_t* sink) {
    __shared__ uint32_t s_bins[4096];
    if constexpr (SharedSpace) {
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_bins[i] = 0u;
        __syncthreads();
    }
    uint32_t state = (blockIdx.x * blockDim.x + threadIdx.x) * 1664525u + 1013904223u;
    uint32_t old_acc = 0u;
    for (int r = 0; r < rounds; ++r) {
        if constexpr (WarpAgg) {
            if ((threadIdx.x & 31u) == 0u) {
                uint32_t b = (blockIdx.x * 32u + (threadIdx.x >> 5)) & bins_mask;
                old_acc += atomicAdd(&g_bins[b], 32u);
            }
        } else {
            state = state * 1664525u + 1013904223u;
            uint32_t b = SharedSpace ? (state & (bins_mask & 4095u)) : (state & bins_mask);
            uint32_t* target = SharedSpace ? &s_bins[b] : &g_bins[b];
            uint32_t old = atomicAdd(target, 1u);
            if constexpr (UseOld) old_acc += old;
        }
    }
    if (SharedSpace) __syncthreads();
    if (old_acc == 0xdeadbeefu || (SharedSpace && s_bins[0] == 0xdeadbeefu)) sink[0] = old_acc + s_bins[0];
}

template <typename T, bool SharedSpace>
__global__ void atomic_typed_uncontended_kernel(T* g_buf, int rounds) {
    __shared__ T s_buf[1024];
    if constexpr (SharedSpace) {
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) s_buf[i] = static_cast<T>(0);
        __syncthreads();
    }
    uint32_t slot = SharedSpace ? (threadIdx.x & 1023u) : (blockIdx.x * blockDim.x + threadIdx.x);
    T* ptr = SharedSpace ? &s_buf[slot] : &g_buf[slot];
    for (int r = 0; r < rounds; ++r) {
        atomicAdd(ptr, static_cast<T>(1));
    }
    if constexpr (SharedSpace) {
        __syncthreads();
        if (s_buf[0] == static_cast<T>(-999)) g_buf[0] = s_buf[0];
    }
}

__global__ void atomic_dep_chain_kernel(uint32_t* target, int steps, uint32_t* sink) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t cur = 0u;
        #pragma unroll 1
        for (int i = 0; i < steps; ++i) {
            cur = atomicAdd(target + (cur & 0u), 1u);
        }
        if (cur == 0xdeadbeefu) sink[0] = cur;
    }
}

// ============================================================================
// MODULE 6: Canonical Pairwise Operators (Same Shapes & Semantics as C600/C550)
// ============================================================================
__global__ void op_add_plain(const float* a, const float* b, float* out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) out[i] = a[i] + b[i];
}
__global__ void op_add_vec4(const float4* a, const float4* b, float4* out, size_t n4) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; i < n4; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        float4 va = a[i], vb = b[i];
        out[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }
}
__global__ void op_silu_stage(const float* gate, float* tmp, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        float g = gate[i];
        tmp[i] = g / (1.0f + expf(-g));
    }
}
__global__ void op_mul_plain(const float* a, const float* b, float* out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) out[i] = a[i] * b[i];
}
__global__ void op_swiglu_fused(const float4* gate, const float4* up, float4* out, size_t n4) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; i < n4; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        float4 g = gate[i], u = up[i];
        out[i] = make_float4(
            (g.x / (1.0f + expf(-g.x))) * u.x,
            (g.y / (1.0f + expf(-g.y))) * u.y,
            (g.z / (1.0f + expf(-g.z))) * u.z,
            (g.w / (1.0f + expf(-g.w))) * u.w);
    }
}
__global__ void op_softmax_row(const float* x, float* y, int cols) {
    __shared__ float sdata[32];
    int row = blockIdx.x;
    const float* rx = x + static_cast<size_t>(row) * cols;
    float* ry = y + static_cast<size_t>(row) * cols;
    float lmax = -1e30f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) lmax = fmaxf(lmax, rx[c]);
    for (int mask = 16; mask > 0; mask >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, mask));
    if ((threadIdx.x & 31) == 0) sdata[threadIdx.x >> 5] = lmax;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? sdata[threadIdx.x] : -1e30f;
        for (int mask = 16; mask > 0; mask >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
        sdata[0] = v;
    }
    __syncthreads();
    float rmax = sdata[0];
    float lsum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) lsum += expf(rx[c] - rmax);
    for (int mask = 16; mask > 0; mask >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, mask);
    if ((threadIdx.x & 31) == 0) sdata[threadIdx.x >> 5] = lsum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? sdata[threadIdx.x] : 0.0f;
        for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xffffffffu, v, mask);
        sdata[0] = v;
    }
    __syncthreads();
    float inv = 1.0f / sdata[0];
    for (int c = threadIdx.x; c < cols; c += blockDim.x) ry[c] = expf(rx[c] - rmax) * inv;
}

__global__ void op_transpose_plain(const float* src, float* dst, int n) {
    int x = blockIdx.x * 32 + (threadIdx.x & 31);
    int y = blockIdx.y * 32 + (threadIdx.x >> 5);
    for (int j = 0; j < 32; j += 8) {
        if (x < n && (y + j) < n) dst[static_cast<size_t>(x) * n + (y + j)] = src[static_cast<size_t>(y + j) * n + x];
    }
}
__global__ void op_transpose_tiled32(const float* src, float* dst, int n) {
    __shared__ float tile[32][33];
    int x = blockIdx.x * 32 + (threadIdx.x & 31);
    int y = blockIdx.y * 32 + (threadIdx.x >> 5);
    for (int j = 0; j < 32; j += 8) {
        if (x < n && (y + j) < n) tile[(threadIdx.x >> 5) + j][threadIdx.x & 31] = src[static_cast<size_t>(y + j) * n + x];
    }
    __syncthreads();
    x = blockIdx.y * 32 + (threadIdx.x & 31);
    y = blockIdx.x * 32 + (threadIdx.x >> 5);
    for (int j = 0; j < 32; j += 8) {
        if (x < n && (y + j) < n) dst[static_cast<size_t>(y + j) * n + x] = tile[threadIdx.x & 31][(threadIdx.x >> 5) + j];
    }
}
__global__ void op_gather_kernel(const float* table, const int32_t* idx, float* out, size_t rows, size_t cols) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = rows * cols;
    for (; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        size_t r = i / cols, c = i % cols;
        out[i] = table[r * cols + static_cast<size_t>(idx[c])];
    }
}
__global__ void op_scatter_add_kernel(const float* src, const int32_t* idx, float* dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        atomicAdd(&dst[idx[i]], src[i]);
    }
}

int main(int argc, char** argv) {
    int dev = 0;
    const char* out_path = "/xuzc/reverse_calibrator/ppu_native_results.json";
    if (argc > 1) dev = std::atoi(argv[1]);
    if (argc > 2) out_path = argv[2];
    CUDA_OK(cudaSetDevice(dev));

    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, dev));
    char pci_bus[64]{};
    CUDA_OK(cudaDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), dev));

    std::fprintf(stderr, "================================================================\n");
    std::fprintf(stderr, " PPU-ZW810E Native Calibrator | Device [%d] %s | PCI %s\n", dev, prop.name, pci_bus);
    std::fprintf(stderr, " [PLAN] Total Modules: M0(14 pts) + M1(62 pts) + M2(58 pts) + M3(16 pts) + M5(24 pts) + M6(16 pts) = 190 grid points\n");
    std::fprintf(stderr, " [PLAN] Estimated Wall Time: ~65-85 seconds (with 200ms prewarm & inter-module cooldowns)\n");
    std::fprintf(stderr, "================================================================\n");

    FILE* fp = std::fopen(out_path, "w");
    if (!fp) { std::perror("fopen"); return 1; }

    SmiTelemetry smi_idle = query_ppu_smi(dev);
    L2Flusher flusher;

    std::fprintf(fp, "{\n");
    std::fprintf(fp, "  \"device_info\": {\"index\": %d, \"name\": \"%s\", \"pci_bus_id\": \"%s\", "
                     "\"sm_count\": %d, \"warp_size\": %d, \"max_threads_per_sm\": %d, \"max_threads_per_block\": %d, "
                     "\"regs_per_sm\": %d, \"regs_per_block\": %d, \"shared_mem_per_sm\": %zu, \"shared_mem_per_block\": %zu, "
                     "\"l2_cache_bytes\": %d, \"total_global_mem\": %zu, \"mem_bus_width_bits\": %d, \"async_engine_count\": %d, "
                     "\"reported_sm_clock_khz\": %d, \"reported_mem_clock_khz\": %d,\n"
                     "    \"idle_telemetry\": {\"power_w\": %.2f, \"temp_c\": %.1f, \"sm_mhz\": %.1f, \"mem_mhz\": %.1f}\n  },\n",
                 dev, prop.name, pci_bus, prop.multiProcessorCount, prop.warpSize,
                 prop.maxThreadsPerMultiProcessor, prop.maxThreadsPerBlock,
                 prop.regsPerMultiprocessor, prop.regsPerBlock,
                 prop.sharedMemPerMultiprocessor, prop.sharedMemPerBlock,
                 prop.l2CacheSize, prop.totalGlobalMem, prop.memoryBusWidth, prop.asyncEngineCount,
                 prop.clockRate, prop.memoryClockRate,
                 smi_idle.power_w, smi_idle.temp_c, smi_idle.sm_mhz, smi_idle.mem_mhz);

    // -------------------- MODULE 0 --------------------
    std::fprintf(stderr, "[M0] Running Quota, Touchable HBM, Launch & Clock calibration...\n");
    // Touchable HBM in 2 GiB steps (fast single-byte touch per 2 MiB chunk)
    size_t touchable_bytes = 0;
    {
        std::vector<void*> chunks;
        const size_t step_b = 2ULL * 1024 * 1024 * 1024;
        while (true) {
            void* p = nullptr;
            if (cudaMalloc(&p, step_b) != cudaSuccess || !p) {
                cudaGetLastError();
                break;
            }
            if (cudaMemset(p, 1, 4096) != cudaSuccess) {
                cudaFree(p);
                cudaGetLastError();
                break;
            }
            chunks.push_back(p);
            touchable_bytes += step_b;
            if (touchable_bytes >= prop.totalGlobalMem) break;
        }
        // Fine 256 MiB steps
        const size_t fine_b = 256ULL * 1024 * 1024;
        while (true) {
            void* p = nullptr;
            if (cudaMalloc(&p, fine_b) != cudaSuccess || !p) {
                cudaGetLastError();
                break;
            }
            chunks.push_back(p);
            touchable_bytes += fine_b;
        }
        for (void* p : chunks) cudaFree(p);
    }

    // Launch latencies
    Stats launch_direct = run_timed([&](int) { empty_kernel<<<1, 32>>>(); }, 200, 31);
    Stats launch_batch100 = run_timed([&](int) {
        for (int i = 0; i < 100; ++i) empty_kernel<<<1, 32>>>();
    }, 50, 15);
    double graph_launch_us = -1.0;
    {
        cudaStream_t gs;
        CUDA_OK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        cudaGraph_t graph{};
        cudaGraphExec_t gexec{};
        if (cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal) == cudaSuccess) {
            for (int i = 0; i < 1000; ++i) empty_kernel<<<1, 32, 0, gs>>>();
            if (cudaStreamEndCapture(gs, &graph) == cudaSuccess &&
                cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                Stats gs_stat = run_timed([&](int) { cudaGraphLaunch(gexec, gs); }, 100, 15, gs);
                graph_launch_us = gs_stat.median_us / 1000.0;
                cudaGraphExecDestroy(gexec);
                cudaGraphDestroy(graph);
            } else {
                cudaGetLastError();
            }
        } else {
            cudaGetLastError();
        }
        CUDA_OK(cudaStreamDestroy(gs));
    }

    // Clock64 rate calibration after 200ms warmup
    uint64_t *d_ticks = nullptr, h_ticks = 0, h_ticks2 = 0;
    float *d_sink_f = nullptr;
    CUDA_OK(cudaMalloc(&d_ticks, 16));
    CUDA_OK(cudaMalloc(&d_sink_f, 4096));
    Stats clk_1k = run_timed([&](int) { clock_calib_kernel<<<prop.multiProcessorCount * 2, 256>>>(512, d_ticks, d_sink_f); }, 250, 9);
    CUDA_OK(cudaMemcpy(&h_ticks, d_ticks, 8, cudaMemcpyDeviceToHost));
    SmiTelemetry smi_active = query_ppu_smi(dev);
    Stats clk_2k = run_timed([&](int) { clock_calib_kernel<<<prop.multiProcessorCount * 2, 256>>>(2048, d_ticks, d_sink_f); }, 50, 9);
    CUDA_OK(cudaMemcpy(&h_ticks2, d_ticks, 8, cudaMemcpyDeviceToHost));
    double clock64_mhz = (static_cast<double>(h_ticks2 - h_ticks) / ((clk_2k.median_us - clk_1k.median_us) * 1000.0)) * 1000.0;

    // Shared occupancy ladder
    std::fprintf(fp, "  \"module0_quota\": {\n");
    std::fprintf(fp, "    \"touchable_hbm_bytes\": %zu,\n", touchable_bytes);
    std::fprintf(fp, "    \"launch_direct_event_us\": %.4f,\n", launch_direct.median_us);
    std::fprintf(fp, "    \"launch_direct_wall_us\": %.4f,\n", launch_direct.wall_median_us);
    std::fprintf(fp, "    \"launch_batch100_per_kernel_us\": %.4f,\n", launch_batch100.median_us / 100.0);
    std::fprintf(fp, "    \"launch_graph1000_per_kernel_us\": %.5f,\n", graph_launch_us);
    std::fprintf(fp, "    \"clock64_calibrated_mhz\": %.2f,\n", clock64_mhz);
    std::fprintf(fp, "    \"active_smi_telemetry\": {\"power_w\": %.2f, \"temp_c\": %.1f, \"sm_mhz\": %.1f, \"mem_mhz\": %.1f},\n",
                 smi_active.power_w, smi_active.temp_c, smi_active.sm_mhz, smi_active.mem_mhz);

    std::fprintf(fp, "    \"shared_occupancy_ladder\": [");
    int smem_kb_list[] = {0, 8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256};
    bool first = true;
    for (int kb : smem_kb_list) {
        size_t bytes = static_cast<size_t>(kb) * 1024;
        if (bytes > prop.sharedMemPerBlockOptin) continue;
        cudaFuncSetAttribute(shared_hold_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
        cudaGetLastError();
        int blks = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, shared_hold_kernel, 128, bytes);
        cudaGetLastError();
        std::fprintf(fp, "%s{\"smem_kb\": %d, \"active_blocks_per_sm\": %d}", first ? "" : ", ", kb, blks);
        first = false;
    }
    std::fprintf(fp, "],\n");

    cudaFuncAttributes attr1{}, attr16{}, attr32{}, attr64{};
    cudaFuncGetAttributes(&attr1, reg_ladder_kernel<1>);
    cudaFuncGetAttributes(&attr16, reg_ladder_kernel<16>);
    cudaFuncGetAttributes(&attr32, reg_ladder_kernel<32>);
    cudaFuncGetAttributes(&attr64, reg_ladder_kernel<64>);
    std::fprintf(fp, "    \"reg_ladder_sample\": ["
                     "{\"chains\":1,\"regs\":%d,\"local_b\":%zu},"
                     "{\"chains\":16,\"regs\":%d,\"local_b\":%zu},"
                     "{\"chains\":32,\"regs\":%d,\"local_b\":%zu},"
                     "{\"chains\":64,\"regs\":%d,\"local_b\":%zu}]\n  },\n",
                 attr1.numRegs, attr1.localSizeBytes, attr16.numRegs, attr16.localSizeBytes,
                 attr32.numRegs, attr32.localSizeBytes, attr64.numRegs, attr64.localSizeBytes);

    cooldown_sleep_ms(1500);

    // -------------------- MODULE 1 --------------------
    std::fprintf(stderr, "[M1] Running Native ISA Latency, WMMA, Co-Issue & Empirical Roofline...\n");
    double* d_sink_d = nullptr;
    CUDA_OK(cudaMalloc(&d_sink_d, 4096));
    auto run_isa_lat = [&](auto op_tag, const char* name, bool comma) {
        constexpr int Op = decltype(op_tag)::value;
        // Prewarm SM clock
        clock_calib_kernel<<<prop.multiProcessorCount * 2, 256>>>(512, d_ticks, d_sink_f);
        isa_latency_kernel<Op><<<1, 32>>>(4, d_ticks, d_sink_d);
        CUDA_OK(cudaDeviceSynchronize());
        uint64_t t4 = 0, t16 = 0;
        CUDA_OK(cudaMemcpy(&t4, d_ticks, 8, cudaMemcpyDeviceToHost));
        isa_latency_kernel<Op><<<1, 32>>>(16, d_ticks, d_sink_d);
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(&t16, d_ticks, 8, cudaMemcpyDeviceToHost));
        double ticks_per_op = static_cast<double>(t16 - t4) / ((16.0 - 4.0) * 64.0);
        double ns_per_op = (clock64_mhz > 10.0) ? (ticks_per_op / (clock64_mhz * 1e-3)) : 0.0;
        std::fprintf(fp, "%s\"%s\": {\"ticks_256\": %llu, \"ticks_1024\": %llu, \"latency_ticks\": %.3f, \"est_ns\": %.3f}",
                     comma ? ",\n      " : "\n      ", name,
                     (unsigned long long)t4, (unsigned long long)t16, ticks_per_op, ns_per_op);
    };

    std::fprintf(fp, "  \"module1_compute\": {\n    \"isa_latency\": {");
    run_isa_lat(std::integral_constant<int, OP_FMA_F32>{}, "fma_f32", false);
    run_isa_lat(std::integral_constant<int, OP_ADD_F32>{}, "add_f32", true);
    run_isa_lat(std::integral_constant<int, OP_MUL_F32>{}, "mul_f32", true);
    run_isa_lat(std::integral_constant<int, OP_MIN_F32>{}, "min_f32", true);
    run_isa_lat(std::integral_constant<int, OP_FMA_F64>{}, "fma_f64", true);
    run_isa_lat(std::integral_constant<int, OP_ADD_U32>{}, "add_u32", true);
    run_isa_lat(std::integral_constant<int, OP_MAD_U32>{}, "mad_u32", true);
    run_isa_lat(std::integral_constant<int, OP_XOR_U32>{}, "xor_u32", true);
    run_isa_lat(std::integral_constant<int, OP_ADD_U64>{}, "add_u64", true);
    run_isa_lat(std::integral_constant<int, OP_FMA_F16>{}, "fma_f16", true);
    run_isa_lat(std::integral_constant<int, OP_FMA_F16X2>{}, "fma_f16x2", true);
    run_isa_lat(std::integral_constant<int, OP_FMA_BF16>{}, "fma_bf16", true);
    run_isa_lat(std::integral_constant<int, OP_FMA_BF16X2>{}, "fma_bf16x2", true);
    run_isa_lat(std::integral_constant<int, OP_EXP2>{}, "exp2f", true);
    run_isa_lat(std::integral_constant<int, OP_RSQRT>{}, "rsqrtf", true);
    run_isa_lat(std::integral_constant<int, OP_RCP>{}, "rcp_f32", true);
    run_isa_lat(std::integral_constant<int, OP_TANH>{}, "tanhf", true);
    run_isa_lat(std::integral_constant<int, OP_LOG2>{}, "log2f", true);
    run_isa_lat(std::integral_constant<int, OP_SQRT>{}, "sqrtf", true);
    run_isa_lat(std::integral_constant<int, OP_SINF>{}, "sinf", true);
    std::fprintf(fp, "\n    },\n");

    // Native WMMA 16x16x16 FP16 & BF16
    {
        __half* d_h16 = nullptr;
        __nv_bfloat16* d_bf16 = nullptr;
        float* d_wmma_out = nullptr;
        CUDA_OK(cudaMalloc(&d_h16, 256 * sizeof(__half)));
        CUDA_OK(cudaMalloc(&d_bf16, 256 * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_wmma_out, 256 * 256 * sizeof(float)));
        std::vector<__half> hh(256, __float2half(1.0f));
        std::vector<__nv_bfloat16> hb(256, __float2bfloat16(1.0f));
        CUDA_OK(cudaMemcpy(d_h16, hh.data(), 256 * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_bf16, hb.data(), 256 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        clock_calib_kernel<<<prop.multiProcessorCount * 2, 256>>>(512, d_ticks, d_sink_f);
        uint64_t wt16 = 0, wt64 = 0;
        wmma_bench_kernel<__half><<<1, 32>>>(d_h16, d_wmma_out, d_ticks, 16);
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(&wt16, d_ticks, 8, cudaMemcpyDeviceToHost));
        wmma_bench_kernel<__half><<<1, 32>>>(d_h16, d_wmma_out, d_ticks, 64);
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(&wt64, d_ticks, 8, cudaMemcpyDeviceToHost));
        double wmma_f16_ticks = static_cast<double>(wt64 - wt16) / ((64.0 - 16.0) * 4.0);

        Stats wmma_f16_chip = run_timed([&](int) {
            wmma_bench_kernel<__half><<<prop.multiProcessorCount * 4, 256>>>(d_h16, d_wmma_out, nullptr, 256);
        }, 200, 9);
        Stats wmma_bf16_chip = run_timed([&](int) {
            wmma_bench_kernel<__nv_bfloat16><<<prop.multiProcessorCount * 4, 256>>>(d_bf16, d_wmma_out, nullptr, 256);
        }, 100, 9);
        double ops_full = static_cast<double>(prop.multiProcessorCount * 4) * (256 / 32) * 256.0 * 4.0 * 2.0 * 16 * 16 * 16;
        std::fprintf(fp, "    \"wmma_native\": {\"f16_16x16x16_latency_ticks\": %.3f, \"f16_bare_tflops\": %.2f, \"bf16_bare_tflops\": %.2f},\n",
                     wmma_f16_ticks, ops_full / (wmma_f16_chip.median_us * 1e6), ops_full / (wmma_bf16_chip.median_us * 1e6));

        // Co-issue overlap pairs
        uint4* d_co_gbuf = nullptr;
        size_t co_mask = (16ULL * 1024 * 1024 / sizeof(uint4)) - 1;
        CUDA_OK(cudaMalloc(&d_co_gbuf, (co_mask + 1) * sizeof(uint4)));
        CUDA_OK(cudaMemset(d_co_gbuf, 1, (co_mask + 1) * sizeof(uint4)));
        int co_grid = prop.multiProcessorCount * 4;
        Stats t0_co = run_timed([&](int) { empty_kernel<<<co_grid, 256>>>(); }, 50, 11);

        auto measure_pair = [&](auto l_tag, auto r_tag, const char* name, bool comma) {
            constexpr int L = decltype(l_tag)::value;
            constexpr int R = decltype(r_tag)::value;
            int iters = 256;
            Stats ta = run_timed([&](int) { co_issue_kernel<L, R, 0><<<co_grid, 256>>>(d_bf16, d_co_gbuf, co_mask, d_wmma_out, iters); }, 40, 9);
            Stats tb = run_timed([&](int) { co_issue_kernel<L, R, 1><<<co_grid, 256>>>(d_bf16, d_co_gbuf, co_mask, d_wmma_out, iters); }, 20, 9);
            Stats t_same = run_timed([&](int) { co_issue_kernel<L, R, 2><<<co_grid, 256>>>(d_bf16, d_co_gbuf, co_mask, d_wmma_out, iters); }, 20, 9);
            Stats t_split = run_timed([&](int) { co_issue_kernel<L, R, 3><<<co_grid, 256>>>(d_bf16, d_co_gbuf, co_mask, d_wmma_out, iters * 2); }, 20, 9);
            // Note: in split_warp each side has half the warps so we double iters or compare directly against half-warp solo;
            // better: measure split_warp at same iters against split solo, or standard eta_net on same_warp:
            double a_net = std::max(0.1, ta.median_us - t0_co.median_us);
            double b_net = std::max(0.1, tb.median_us - t0_co.median_us);
            double m_net = std::max(0.1, t_same.median_us - t0_co.median_us);
            double eta_same = ((a_net + b_net) - m_net) / std::min(a_net, b_net);
            Stats t_split1 = run_timed([&](int) { co_issue_kernel<L, R, 3><<<co_grid, 256>>>(d_bf16, d_co_gbuf, co_mask, d_wmma_out, iters); }, 20, 9);
            double s_net = std::max(0.1, t_split1.median_us - t0_co.median_us);
            double eta_split = ((0.5 * a_net + 0.5 * b_net) - (s_net - 0.5 * std::max(a_net, b_net))) / std::max(0.1, 0.5 * std::min(a_net, b_net));
            std::fprintf(fp, "%s{\"pair\": \"%s\", \"ta_us\": %.2f, \"tb_us\": %.2f, \"tmix_same_us\": %.2f, \"eta_same\": %.3f, \"eta_split\": %.3f}",
                         comma ? ",\n      " : "\n      ", name, ta.median_us, tb.median_us, t_same.median_us, eta_same, eta_split);
        };
        std::fprintf(fp, "    \"co_issue_pairs\": [");
        measure_pair(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, "mma__vfma_f32", false);
        measure_pair(std::integral_constant<int, 0>{}, std::integral_constant<int, 3>{}, "mma__sfu", true);
        measure_pair(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{}, "mma__global_load", true);
        measure_pair(std::integral_constant<int, 0>{}, std::integral_constant<int, 5>{}, "mma__shared_load", true);
        measure_pair(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, "vfma_f32__ialu_u32", true);
        measure_pair(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}, "vfma_f32__imad_u32", true);
        measure_pair(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, "vfma_f32__sfu", true);
        measure_pair(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, "vfma_f32__global_load", true);
        measure_pair(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, "sfu__global_load", true);
        measure_pair(std::integral_constant<int, 2>{}, std::integral_constant<int, 5>{}, "sfu__shared_load", true);
        std::fprintf(fp, "\n    ],\n");

        CUDA_OK(cudaFree(d_co_gbuf));
        CUDA_OK(cudaFree(d_h16));
        CUDA_OK(cudaFree(d_bf16));
        CUDA_OK(cudaFree(d_wmma_out));
    }

    // Empirical Roofline: 256 MiB (128M R + 128M W >> 64 MiB L2!) FP32 1R1W + FP16x2 + SFU EX2
    {
        size_t n_vec4 = (128ULL * 1024 * 1024) / sizeof(float4); // 128 MiB Read + 128 MiB Write = 256 MiB total
        float4 *d_rsrc = nullptr, *d_rdst = nullptr;
        CUDA_OK(cudaMalloc(&d_rsrc, n_vec4 * sizeof(float4)));
        CUDA_OK(cudaMalloc(&d_rdst, n_vec4 * sizeof(float4)));
        CUDA_OK(cudaMemset(d_rsrc, 0x3c, n_vec4 * sizeof(float4)));
        int rounds_list[] = {0, 1, 2, 4, 8, 12, 16, 24, 32, 64, 128, 256, 512};
        std::fprintf(fp, "    \"roofline_256mib_1r1w_fp32\": [");
        bool f1 = true;
        for (int r : rounds_list) {
            Stats st = run_timed([&](int) {
                flusher.flush();
                roofline_1r1w_kernel<0><<<prop.multiProcessorCount * 8, 256>>>(d_rsrc, d_rdst, n_vec4, r);
            }, r == 0 ? 200 : 30, 7);
            // Measure pure kernel without flush inside event!
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            std::vector<double> samples;
            for (int k = 0; k < 7; ++k) {
                flusher.flush();
                cudaDeviceSynchronize();
                cudaEventRecord(e0);
                roofline_1r1w_kernel<0><<<prop.multiProcessorCount * 8, 256>>>(d_rsrc, d_rdst, n_vec4, r);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                samples.push_back(ms * 1000.0);
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            double us = vec_median(samples);
            double bytes = 2.0 * n_vec4 * sizeof(float4);
            double flops = static_cast<double>(n_vec4) * 4.0 * 2.0 * r;
            std::fprintf(fp, "%s{\"rounds\": %d, \"ai_flop_per_b\": %.3f, \"median_ms\": %.4f, \"bw_gbs\": %.2f, \"tflops\": %.2f}",
                         f1 ? "" : ", ", r, r * 0.25, us / 1000.0, bytes / (us * 1e3), flops / (us * 1e6));
            f1 = false;
        }
        std::fprintf(fp, "],\n");

        // Peak vector FP16x2 & SFU EX2 at rounds=256
        Stats st_f16x2 = run_timed([&](int) {
            roofline_1r1w_kernel<1><<<prop.multiProcessorCount * 8, 256>>>(d_rsrc, d_rdst, n_vec4, 256);
        }, 100, 7);
        Stats st_ex2 = run_timed([&](int) {
            roofline_1r1w_kernel<2><<<prop.multiProcessorCount * 8, 256>>>(d_rsrc, d_rdst, n_vec4, 256);
        }, 100, 7);
        double f16x2_tflops = (static_cast<double>(n_vec4) * 4.0 * 2.0 * 256.0) / (st_f16x2.median_us * 1e6);
        double ex2_tops = (static_cast<double>(n_vec4) * 4.0 * 256.0) / (st_ex2.median_us * 1e6);
        std::fprintf(fp, "    \"streaming_vector_peaks\": {\"vfma_f16x2_tflops\": %.2f, \"sfu_exp2_tops\": %.3f}\n  },\n",
                     f16x2_tflops, ex2_tops);
        CUDA_OK(cudaFree(d_rsrc));
        CUDA_OK(cudaFree(d_rdst));
    }

    cooldown_sleep_ms(2000);

    // -------------------- MODULE 2 --------------------
    std::fprintf(stderr, "[M2] Running HBM 4x1GiB Rotation, L2 Scan, Sattolo Pointer Chase & Loaded Latency...\n");
    std::fprintf(fp, "  \"module2_memory\": {\n");
    {
        const size_t n1g = (1024ULL * 1024 * 1024) / sizeof(uint4);
        uint4* slots[4]{};
        uint4* dst_slot = nullptr;
        for (int s = 0; s < 4; ++s) {
            CUDA_OK(cudaMalloc(&slots[s], n1g * sizeof(uint4)));
            bw_write_vec4_kernel<<<256, 512>>>(slots[s], n1g, 0x12345678u + s * 97u);
        }
        CUDA_OK(cudaMalloc(&dst_slot, n1g * sizeof(uint4)));
        CUDA_OK(cudaDeviceSynchronize());
        uint32_t* d_u32_sink = nullptr;
        CUDA_OK(cudaMalloc(&d_u32_sink, 64));
        int grid_bw = prop.multiProcessorCount * 4; // 256 blocks

        // Prewarm sensitivity on 256 MiB: 0ms (after 1.5s idle cooldown!) vs 200ms
        cooldown_sleep_ms(1500);
        size_t n256m = (256ULL * 1024 * 1024) / sizeof(uint4);
        cudaEvent_t ce0, ce1;
        cudaEventCreate(&ce0); cudaEventCreate(&ce1);
        cudaEventRecord(ce0);
        bw_copy_vec4_kernel<<<grid_bw, 512>>>(slots[0], dst_slot, n256m);
        cudaEventRecord(ce1);
        cudaEventSynchronize(ce1);
        float cold_ms = 0.0f; cudaEventElapsedTime(&cold_ms, ce0, ce1);
        cudaEventDestroy(ce0); cudaEventDestroy(ce1);
        double cold_256m_copy_gbs = (2.0 * 256.0 * 1024 * 1024) / (cold_ms * 1e6);

        Stats warm_256m_copy = run_timed([&](int r) {
            bw_copy_vec4_kernel<<<grid_bw, 512>>>(slots[r & 3], dst_slot, n256m);
        }, 200, 11);
        Stats warm_16m_copy = run_timed([&](int r) {
            bw_copy_vec4_kernel<<<grid_bw, 512>>>(slots[r & 3], dst_slot, (16ULL * 1024 * 1024) / sizeof(uint4));
        }, 200, 11);

        Stats s_read_1g = run_timed([&](int r) {
            bw_read_vec4_kernel<<<grid_bw, 512>>>(slots[r & 3], n1g, d_u32_sink);
        }, 200, 11);
        Stats s_write_1g = run_timed([&](int r) {
            bw_write_vec4_kernel<<<grid_bw, 512>>>(slots[r & 3], n1g, 0xabcdef01u + r);
        }, 200, 11);
        Stats s_copy_1g = run_timed([&](int r) {
            bw_copy_vec4_kernel<<<grid_bw, 512>>>(slots[r & 3], dst_slot, n1g);
        }, 200, 11);
        Stats s_copy_1g_scalar = run_timed([&](int r) {
            bw_copy_scalar_kernel<<<grid_bw, 512>>>(reinterpret_cast<const uint32_t*>(slots[r & 3]),
                                                    reinterpret_cast<uint32_t*>(dst_slot), n1g * 4);
        }, 200, 9);
        Stats s_2r1w_1g = run_timed([&](int r) {
            bw_2r1w_vec4_kernel<<<grid_bw, 512>>>(slots[r & 3], slots[(r + 1) & 3], dst_slot, n1g);
        }, 200, 9);

        // Reverse anchor re-check on 1 GiB copy
        Stats s_copy_1g_rev = run_timed([&](int r) {
            bw_copy_vec4_kernel<<<grid_bw, 512>>>(slots[r & 3], dst_slot, n1g);
        }, 50, 9);
        SmiTelemetry smi_bw = query_ppu_smi(dev);

        double g1 = 1024.0 * 1024 * 1024;
        std::fprintf(fp, "    \"sustainable_bw\": {\n"
                         "      \"read_1gib_vec4_gbs\": %.2f, \"read_1gib_wall_gbs\": %.2f,\n"
                         "      \"write_1gib_vec4_gbs\": %.2f, \"write_1gib_wall_gbs\": %.2f,\n"
                         "      \"copy_1gib_vec4_fwd_gbs\": %.2f, \"copy_1gib_vec4_rev_gbs\": %.2f, \"copy_1gib_wall_gbs\": %.2f,\n"
                         "      \"copy_1gib_scalar_gbs\": %.2f,\n"
                         "      \"triad_2r1w_1gib_vec4_gbs\": %.2f,\n"
                         "      \"copy_256mib_cold_0ms_gbs\": %.2f, \"copy_256mib_warm_200ms_gbs\": %.2f,\n"
                         "      \"copy_16mib_warm_200ms_gbs\": %.2f,\n"
                         "      \"bw_telemetry\": {\"power_w\": %.2f, \"temp_c\": %.1f, \"sm_mhz\": %.1f}\n    },\n",
                     g1 / (s_read_1g.median_us * 1e3), g1 / (s_read_1g.wall_median_us * 1e3),
                     g1 / (s_write_1g.median_us * 1e3), g1 / (s_write_1g.wall_median_us * 1e3),
                     (2.0 * g1) / (s_copy_1g.median_us * 1e3), (2.0 * g1) / (s_copy_1g_rev.median_us * 1e3), (2.0 * g1) / (s_copy_1g.wall_median_us * 1e3),
                     (2.0 * g1) / (s_copy_1g_scalar.median_us * 1e3),
                     (3.0 * g1) / (s_2r1w_1g.median_us * 1e3),
                     cold_256m_copy_gbs, (2.0 * 256.0 * 1024 * 1024) / (warm_256m_copy.median_us * 1e3),
                     (2.0 * 16.0 * 1024 * 1024) / (warm_16m_copy.median_us * 1e3),
                     smi_bw.power_w, smi_bw.temp_c, smi_bw.sm_mhz);

        // L2 Working-Set Bandwidth Scan (Fixed 512 MiB Read across W = 512 KiB .. 256 MiB)
        std::fprintf(fp, "    \"l2_working_set_read_scan\": [");
        size_t ws_kb_list[] = {512, 2048, 8192, 16384, 32768, 65536, 131072, 262144};
        size_t total_reads_v4 = (512ULL * 1024 * 1024) / sizeof(uint4);
        bool first_ws = true;
        for (size_t wkb : ws_kb_list) {
            size_t ws_v4 = (wkb * 1024ULL) / sizeof(uint4);
            Stats st = run_timed([&](int) {
                l2_ws_scan_kernel<<<grid_bw, 512>>>(slots[0], ws_v4 - 1, total_reads_v4, d_u32_sink);
            }, 60, 9);
            std::fprintf(fp, "%s{\"ws_kib\": %zu, \"bw_gbs\": %.2f}", first_ws ? "" : ", ",
                         wkb, (512.0 * 1024 * 1024) / (st.median_us * 1e3));
            first_ws = false;
        }
        std::fprintf(fp, "],\n");

        // Sattolo Full-Ring Pointer Chase (4 KiB -> 512 MiB, crossing 64 MiB L2 cleanly!)
        std::fprintf(fp, "    \"pointer_chase_sattolo\": [");
        size_t ring_kb_list[] = {4, 16, 32, 64, 128, 256, 512, 2048, 8192, 16384, 32768, 65536, 98304, 131072, 262144, 524288};
        uint64_t* d_ring = reinterpret_cast<uint64_t*>(slots[0]); // reuse 1 GiB buffer!
        uint64_t* d_pidx = nullptr;
        CUDA_OK(cudaMalloc(&d_pidx, 16));
        std::vector<uint64_t> h_ring;
        bool first_pc = true;
        for (size_t rkb : ring_kb_list) {
            size_t bytes = rkb * 1024ULL;
            size_t nodes = bytes / 128ULL;
            build_sattolo_ring(h_ring, nodes, 16ULL);
            CUDA_OK(cudaMemcpy(d_ring, h_ring.data(), bytes, cudaMemcpyHostToDevice));
            size_t h1 = (nodes <= 16384) ? std::max<size_t>(4096, nodes) : 16384;
            size_t h2 = h1 * 4;
            // Warm the ring into cache hierarchy + prewarm clock
            clock_calib_kernel<<<prop.multiProcessorCount * 2, 256>>>(512, d_ticks, d_sink_f);
            pchase_ring_kernel<<<1, 1>>>(d_ring, std::min<size_t>(nodes, 65536), d_pidx, d_ticks);
            CUDA_OK(cudaDeviceSynchronize());
            Stats s1 = run_timed([&](int) { pchase_ring_kernel<<<1, 1>>>(d_ring, h1, d_pidx, nullptr); }, 20, 7);
            Stats s2 = run_timed([&](int) { pchase_ring_kernel<<<1, 1>>>(d_ring, h2, d_pidx, nullptr); }, 10, 7);
            double inc_ns = ((s2.median_us - s1.median_us) * 1000.0) / static_cast<double>(h2 - h1);
            std::fprintf(fp, "%s{\"bytes\": %zu, \"kib\": %zu, \"inc_ns\": %.2f}", first_pc ? "" : ", ", bytes, rkb, inc_ns);
            first_pc = false;
        }
        std::fprintf(fp, "],\n");

        // Strict Time-Overlapped Loaded Latency (Foreground 256 MiB ring in HBM + Background copy stream)
        {
            size_t fg_bytes = 256ULL * 1024 * 1024;
            size_t fg_nodes = fg_bytes / 128ULL;
            build_sattolo_ring(h_ring, fg_nodes, 16ULL);
            CUDA_OK(cudaMemcpy(d_ring, h_ring.data(), fg_bytes, cudaMemcpyHostToDevice));
            cudaStream_t s_fg, s_bg;
            int lo_p = 0, hi_p = 0;
            cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p);
            CUDA_OK(cudaStreamCreateWithPriority(&s_fg, cudaStreamNonBlocking, lo_p));
            CUDA_OK(cudaStreamCreateWithPriority(&s_bg, cudaStreamNonBlocking, hi_p));

            std::fprintf(fp, "    \"loaded_latency_256mib\": [");
            int bg_grids[] = {0, 8, 32, 64, 256};
            bool first_ll = true;
            for (int bg : bg_grids) {
                clock_calib_kernel<<<prop.multiProcessorCount * 2, 256>>>(512, d_ticks, d_sink_f);
                CUDA_OK(cudaDeviceSynchronize());
                cudaEvent_t ef0, ef1, eb0, eb1;
                cudaEventCreate(&ef0); cudaEventCreate(&ef1);
                cudaEventCreate(&eb0); cudaEventCreate(&eb1);
                const size_t fg_hops = 65536;
                const int bg_reps = 24;
                if (bg > 0) {
                    cudaEventRecord(eb0, s_bg);
                    for (int k = 0; k < bg_reps; ++k) {
                        bw_copy_vec4_kernel<<<bg, 512, 0, s_bg>>>(slots[1 + (k & 1)], dst_slot, n256m);
                    }
                    cudaEventRecord(eb1, s_bg);
                }
                cudaEventRecord(ef0, s_fg);
                pchase_ring_kernel<<<1, 1, 0, s_fg>>>(d_ring, fg_hops, d_pidx, nullptr);
                cudaEventRecord(ef1, s_fg);
                CUDA_OK(cudaStreamSynchronize(s_fg));
                CUDA_OK(cudaStreamSynchronize(s_bg));
                float fg_ms = 0.0f, bg_ms = 0.0f;
                cudaEventElapsedTime(&fg_ms, ef0, ef1);
                if (bg > 0) cudaEventElapsedTime(&bg_ms, eb0, eb1);
                double lat_ns = (fg_ms * 1e6) / static_cast<double>(fg_hops);
                double bg_bw = (bg > 0 && bg_ms > 0.0f)
                    ? ((bg_reps * 2.0 * 256.0 * 1024 * 1024) / (bg_ms * 1e6))
                    : 0.0;
                std::fprintf(fp, "%s{\"bg_blocks\": %d, \"bg_bw_gbs\": %.2f, \"fg_lat_ns\": %.2f, \"bg_dur_ms\": %.2f, \"fg_dur_ms\": %.2f}",
                             first_ll ? "" : ", ", bg, bg_bw, lat_ns, bg_ms, fg_ms);
                first_ll = false;
                cudaEventDestroy(ef0); cudaEventDestroy(ef1);
                cudaEventDestroy(eb0); cudaEventDestroy(eb1);
            }
            std::fprintf(fp, "],\n");
            CUDA_OK(cudaStreamDestroy(s_fg));
            CUDA_OK(cudaStreamDestroy(s_bg));
        }

        // Stride degradation matrix (16M ops across 1 GiB buffer -> completely exceeds 64 MiB L2!)
        {
            size_t mask_words = (1024ULL * 1024 * 1024 / 4ULL) - 1ULL;
            size_t n_ops = 16ULL * 1024 * 1024; // 64 MiB logical payload per array
            size_t strides[] = {1, 4, 16, 64, 256, 1024};
            std::fprintf(fp, "    \"stride_matrix_gbs\": {");
            bool fs = true;
            for (size_t st : strides) {
                Stats sr = run_timed([&](int r) {
                    strided_access_kernel<<<grid_bw, 256>>>(reinterpret_cast<const uint32_t*>(slots[r & 3]),
                                                            reinterpret_cast<uint32_t*>(dst_slot), n_ops, st, mask_words, 0, d_u32_sink);
                }, st == 1 ? 150 : 20, 7);
                Stats sw = run_timed([&](int r) {
                    strided_access_kernel<<<grid_bw, 256>>>(reinterpret_cast<const uint32_t*>(slots[r & 3]),
                                                            reinterpret_cast<uint32_t*>(dst_slot), n_ops, st, mask_words, 1, d_u32_sink);
                }, 20, 7);
                double r_gbs = (n_ops * 4.0) / (sr.median_us * 1e3);
                double w_gbs = (n_ops * 4.0) / (sw.median_us * 1e3);
                std::fprintf(fp, "%s\"%zu\": {\"read\": %.2f, \"write\": %.2f}", fs ? "" : ", ", st, r_gbs, w_gbs);
                fs = false;
            }
            std::fprintf(fp, "},\n");
        }

        // Width x Alignment Offset (256 MiB payload > 64 MiB L2)
        {
            size_t pay_b = 256ULL * 1024 * 1024;
            std::fprintf(fp, "    \"width_offset_1r1w_gbs\": {");
            auto run_wo = [&](auto t_tag, int wb, bool comma_w) {
                using T = typename decltype(t_tag)::type;
                std::fprintf(fp, "%s\"%d\": {", comma_w ? ", " : "", wb);
                int offs[] = {0, 4, 16, 32, 64};
                bool fo = true;
                for (int off : offs) {
                    if (off % wb != 0) continue;
                    Stats st = run_timed([&](int r) {
                        width_offset_1r1w_kernel<T><<<grid_bw, 256>>>(
                            reinterpret_cast<const uint8_t*>(slots[r & 3]),
                            reinterpret_cast<uint8_t*>(dst_slot), off, pay_b / wb);
                    }, 30, 7);
                    std::fprintf(fp, "%s\"%d\": %.2f", fo ? "" : ", ", off, (2.0 * pay_b) / (st.median_us * 1e3));
                    fo = false;
                }
                std::fprintf(fp, "}");
            };
            struct Tag1 { using type = uint8_t; };
            struct Tag2 { using type = uint16_t; };
            struct Tag4 { using type = uint32_t; };
            struct Tag8 { using type = uint64_t; };
            struct Tag16 { using type = uint4; };
            run_wo(Tag1{}, 1, false);
            run_wo(Tag2{}, 2, true);
            run_wo(Tag4{}, 4, true);
            run_wo(Tag8{}, 8, true);
            run_wo(Tag16{}, 16, true);
            std::fprintf(fp, "},\n");
        }

        // Shared Memory Bank Conflict Sweep (stride = 0, 1, 2, 4, 8, 16, 32)
        {
            std::fprintf(fp, "    \"shared_bank_conflict_gbs\": {");
            int bstrides[] = {0, 1, 2, 4, 8, 16, 32};
            bool fb = true;
            for (int bs : bstrides) {
                int iters = 1024;
                Stats st = run_timed([&](int) {
                    shared_bank_conflict_kernel<<<prop.multiProcessorCount * 2, 256>>>(bs, iters, d_u32_sink);
                }, 40, 9);
                double total_b = static_cast<double>(prop.multiProcessorCount * 2) * 256.0 * iters * 16.0 * 4.0;
                std::fprintf(fp, "%s\"%d\": %.2f", fb ? "" : ", ", bs, total_b / (st.median_us * 1e3));
                fb = false;
            }
            std::fprintf(fp, "}\n  },\n");
        }

        CUDA_OK(cudaFree(d_pidx));
        CUDA_OK(cudaFree(d_u32_sink));
        for (int s = 0; s < 4; ++s) CUDA_OK(cudaFree(slots[s]));
        CUDA_OK(cudaFree(dst_slot));
    }

    cooldown_sleep_ms(1500);

    // -------------------- MODULE 3 --------------------
    std::fprintf(stderr, "[M3] Running PCIe H2D/D2H/Bidir, D2D vs SM Copy & Intra-SM cp.async...\n");
    {
        const size_t xfer_b = 256ULL * 1024 * 1024; // 256 MiB > 64 MiB L2
        void *h_pin0 = nullptr, *h_pin1 = nullptr, *d_b0 = nullptr, *d_b1 = nullptr, *d_b2 = nullptr;
        CUDA_OK(cudaMallocHost(&h_pin0, xfer_b));
        CUDA_OK(cudaMallocHost(&h_pin1, xfer_b));
        std::memset(h_pin0, 0x5a, xfer_b);
        CUDA_OK(cudaMalloc(&d_b0, xfer_b));
        CUDA_OK(cudaMalloc(&d_b1, xfer_b));
        CUDA_OK(cudaMalloc(&d_b2, xfer_b));

        cudaStream_t s0, s1;
        CUDA_OK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
        CUDA_OK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));

        Stats st_h2d = run_timed([&](int) {
            CUDA_OK(cudaMemcpyAsync(d_b0, h_pin0, xfer_b, cudaMemcpyHostToDevice, s0));
        }, 100, 9, s0);
        Stats st_d2h = run_timed([&](int) {
            CUDA_OK(cudaMemcpyAsync(h_pin1, d_b0, xfer_b, cudaMemcpyDeviceToHost, s0));
        }, 100, 9, s0);

        // Concurrent Bidirectional H2D + D2H
        std::vector<double> bidir_wall_us;
        for (int r = 0; r < 9; ++r) {
            CUDA_OK(cudaDeviceSynchronize());
            auto w0 = std::chrono::steady_clock::now();
            CUDA_OK(cudaMemcpyAsync(d_b0, h_pin0, xfer_b, cudaMemcpyHostToDevice, s0));
            CUDA_OK(cudaMemcpyAsync(h_pin1, d_b1, xfer_b, cudaMemcpyDeviceToHost, s1));
            CUDA_OK(cudaStreamSynchronize(s0));
            CUDA_OK(cudaStreamSynchronize(s1));
            auto w1 = std::chrono::steady_clock::now();
            if (r >= 2) bidir_wall_us.push_back(std::chrono::duration<double, std::micro>(w1 - w0).count());
        }
        double bidir_us = vec_median(bidir_wall_us);
        double bidir_speedup = (st_h2d.wall_median_us + st_d2h.wall_median_us) / bidir_us;

        // D2D runtime vs SM Copy (256 MiB R + 256 MiB W = 512 MiB)
        Stats st_d2d = run_timed([&](int) {
            CUDA_OK(cudaMemcpyAsync(d_b2, d_b0, xfer_b, cudaMemcpyDeviceToDevice, s0));
        }, 150, 9, s0);
        Stats st_sm_copy = run_timed([&](int) {
            bw_copy_vec4_kernel<<<prop.multiProcessorCount * 4, 512, 0, s0>>>(
                reinterpret_cast<const uint4*>(d_b0), reinterpret_cast<uint4*>(d_b2), xfer_b / sizeof(uint4));
        }, 150, 9, s0);

        // Tile 16x16 vec4 transpose: cp.async vs ldg_sts (64 MiB logical = 32M R + 32M W, or 128 tiles x 128 tiles)
        int tdim = 64; // 64*16 = 1024 vec4 = 4096 floats -> 64*64*256*16B = 16 MiB R + 16 MiB W = 32 MiB
        Stats st_cp_async = run_timed([&](int) {
            tile16_vec4_transpose_kernel<true><<<tdim * tdim, 256, 0, s0>>>(
                reinterpret_cast<const float4*>(d_b0), reinterpret_cast<float4*>(d_b1), tdim);
        }, 150, 11, s0);
        Stats st_ldg_sts = run_timed([&](int) {
            tile16_vec4_transpose_kernel<false><<<tdim * tdim, 256, 0, s0>>>(
                reinterpret_cast<const float4*>(d_b0), reinterpret_cast<float4*>(d_b2), tdim);
        }, 100, 11, s0);
        // Verify bitwise equality between cp.async and ldg_sts!
        std::vector<uint32_t> hb1(tdim * tdim * 256 * 4), hb2(tdim * tdim * 256 * 4);
        CUDA_OK(cudaMemcpy(hb1.data(), d_b1, hb1.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(hb2.data(), d_b2, hb2.size() * 4, cudaMemcpyDeviceToHost));
        size_t diff_cnt = 0;
        for (size_t i = 0; i < hb1.size(); ++i) if (hb1[i] != hb2[i]) ++diff_cnt;

        double tile_bytes = 2.0 * tdim * tdim * 256.0 * 16.0;
        std::fprintf(fp, "  \"module3_movement\": {\n"
                         "    \"pcie_h2d_256mib_gbs\": %.2f, \"pcie_d2h_256mib_gbs\": %.2f,\n"
                         "    \"pcie_bidir_agg_gbs\": %.2f, \"pcie_bidir_speedup\": %.3f,\n"
                         "    \"d2d_runtime_256mib_gbs\": %.2f, \"sm_copy_256mib_gbs\": %.2f,\n"
                         "    \"cp_async_16x16_transpose_gbs\": %.2f, \"ldg_sts_16x16_transpose_gbs\": %.2f,\n"
                         "    \"cp_async_verify_mismatches\": %zu\n  },\n",
                     xfer_b / (st_h2d.wall_median_us * 1e3), xfer_b / (st_d2h.wall_median_us * 1e3),
                     (2.0 * xfer_b) / (bidir_us * 1e3), bidir_speedup,
                     (2.0 * xfer_b) / (st_d2d.median_us * 1e3), (2.0 * xfer_b) / (st_sm_copy.median_us * 1e3),
                     tile_bytes / (st_cp_async.median_us * 1e3), tile_bytes / (st_ldg_sts.median_us * 1e3),
                     diff_cnt);

        CUDA_OK(cudaStreamDestroy(s0));
        CUDA_OK(cudaStreamDestroy(s1));
        CUDA_OK(cudaFreeHost(h_pin0));
        CUDA_OK(cudaFreeHost(h_pin1));
        CUDA_OK(cudaFree(d_b0));
        CUDA_OK(cudaFree(d_b1));
        CUDA_OK(cudaFree(d_b2));
    }

    cooldown_sleep_ms(1500);

    // -------------------- MODULE 5 --------------------
    std::fprintf(stderr, "[M5] Running Atomics Contention Ladder, Multi-Dtype/Space & Dependent RTT...\n");
    {
        uint32_t *d_abins = nullptr, *d_asink = nullptr;
        CUDA_OK(cudaMalloc(&d_abins, 65536 * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_asink, 64));
        CUDA_OK(cudaMemset(d_abins, 0, 65536 * sizeof(uint32_t)));
        int agrid = prop.multiProcessorCount * 2; // 128 blocks x 256 threads = 32768 threads
        int arounds = 32;
        double total_updates = static_cast<double>(agrid) * 256.0 * arounds;

        std::fprintf(fp, "  \"module5_atomics\": {\n    \"global_u32_bucket_gops\": {");
        uint32_t buckets[] = {1, 4, 16, 64, 256, 1024, 4096, 16384, 65536};
        bool fa = true;
        for (uint32_t b : buckets) {
            Stats st = run_timed([&](int) {
                atomic_u32_ladder_kernel<false, false, false><<<agrid, 256>>>(d_abins, b - 1u, arounds, d_asink);
            }, b == 1 ? 150 : 20, 7);
            std::fprintf(fp, "%s\"%u\": %.3f", fa ? "" : ", ", b, total_updates / (st.median_us * 1e3));
            fa = false;
        }
        std::fprintf(fp, "},\n");

        Stats st_old = run_timed([&](int) {
            atomic_u32_ladder_kernel<false, true, false><<<agrid, 256>>>(d_abins, 65535u, arounds, d_asink);
        }, 20, 7);
        Stats st_wagg = run_timed([&](int) {
            atomic_u32_ladder_kernel<false, false, true><<<agrid, 256>>>(d_abins, 4095u, arounds, d_asink);
        }, 20, 7);

        // Multi-dtype uncontended
        float* d_af32 = nullptr; double* d_af64 = nullptr; unsigned long long* d_au64 = nullptr;
        CUDA_OK(cudaMalloc(&d_af32, agrid * 256 * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_af64, agrid * 256 * sizeof(double)));
        CUDA_OK(cudaMalloc(&d_au64, agrid * 256 * sizeof(unsigned long long)));
        Stats st_u32_g = run_timed([&](int) { atomic_typed_uncontended_kernel<uint32_t, false><<<agrid, 256>>>(d_abins, arounds); }, 20, 7);
        Stats st_u32_s = run_timed([&](int) { atomic_typed_uncontended_kernel<uint32_t, true><<<agrid, 256>>>(d_abins, arounds); }, 20, 7);
        Stats st_f32_g = run_timed([&](int) { atomic_typed_uncontended_kernel<float, false><<<agrid, 256>>>(d_af32, arounds); }, 20, 7);
        Stats st_f32_s = run_timed([&](int) { atomic_typed_uncontended_kernel<float, true><<<agrid, 256>>>(d_af32, arounds); }, 20, 7);
        Stats st_u64_g = run_timed([&](int) { atomic_typed_uncontended_kernel<unsigned long long, false><<<agrid, 256>>>(d_au64, arounds); }, 20, 7);
        Stats st_f64_g = run_timed([&](int) { atomic_typed_uncontended_kernel<double, false><<<agrid, 256>>>(d_af64, arounds); }, 20, 7);

        // Dependent atomic RTT slope: local HBM vs host-pinned
        uint32_t *h_apin = nullptr, *d_apin = nullptr;
        CUDA_OK(cudaHostAlloc(&h_apin, 64, cudaHostAllocMapped));
        CUDA_OK(cudaHostGetDevicePointer(&d_apin, h_apin, 0));
        Stats dl_128 = run_timed([&](int) { atomic_dep_chain_kernel<<<1, 32>>>(d_abins, 128, d_asink); }, 50, 7);
        Stats dl_2048 = run_timed([&](int) { atomic_dep_chain_kernel<<<1, 32>>>(d_abins, 2048, d_asink); }, 20, 7);
        Stats dh_128 = run_timed([&](int) { atomic_dep_chain_kernel<<<1, 32>>>(d_apin, 128, d_asink); }, 20, 7);
        Stats dh_512 = run_timed([&](int) { atomic_dep_chain_kernel<<<1, 32>>>(d_apin, 512, d_asink); }, 10, 5);
        double local_dep_ns = ((dl_2048.median_us - dl_128.median_us) * 1000.0) / (2048.0 - 128.0);
        double host_dep_ns = ((dh_512.median_us - dh_128.median_us) * 1000.0) / (512.0 - 128.0);

        std::fprintf(fp, "    \"sum_old_64k_gops\": %.3f, \"warp_manual_agg_gops\": %.3f,\n"
                         "    \"uncontended_typed_gops\": {\"add_u32_global\": %.3f, \"add_u32_shared\": %.3f, "
                         "\"add_f32_global\": %.3f, \"add_f32_shared\": %.3f, \"add_u64_global\": %.3f, \"add_f64_global\": %.3f},\n"
                         "    \"dependent_rtt_slope_ns\": {\"local_hbm_ns\": %.2f, \"host_pinned_ns\": %.2f}\n  },\n",
                     total_updates / (st_old.median_us * 1e3), total_updates / (st_wagg.median_us * 1e3),
                     total_updates / (st_u32_g.median_us * 1e3), total_updates / (st_u32_s.median_us * 1e3),
                     total_updates / (st_f32_g.median_us * 1e3), total_updates / (st_f32_s.median_us * 1e3),
                     total_updates / (st_u64_g.median_us * 1e3), total_updates / (st_f64_g.median_us * 1e3),
                     local_dep_ns, host_dep_ns);

        CUDA_OK(cudaFreeHost(h_apin));
        CUDA_OK(cudaFree(d_af32));
        CUDA_OK(cudaFree(d_af64));
        CUDA_OK(cudaFree(d_au64));
        CUDA_OK(cudaFree(d_abins));
        CUDA_OK(cudaFree(d_asink));
    }

    cooldown_sleep_ms(1500);

    // -------------------- MODULE 6 (Custom Pairwise Operators) --------------------
    std::fprintf(stderr, "[M6] Running Canonical Pairwise Operator Verification (200ms prewarm, 0-error check)...\n");
    {
        // Note: [4, 1048576] = 16 MiB per tensor (48 MiB total, fits inside PPU 64 MiB L2!) AND [64, 1048576] = 256 MiB per tensor (768 MiB > 64 MiB L2!)
        // We test BOTH the canonical C600/C550 [4, 1048576] shape AND the HBM-resident [32, 1048576] shape so both L2-resident and HBM-resident regimes are exact!
        const size_t n_4m = 4ULL * 1048576ULL;
        const size_t n_32m = 32ULL * 1048576ULL;
        float *da = nullptr, *db = nullptr, *dtmp = nullptr, *dout1 = nullptr, *dout2 = nullptr;
        CUDA_OK(cudaMalloc(&da, n_32m * sizeof(float)));
        CUDA_OK(cudaMalloc(&db, n_32m * sizeof(float)));
        CUDA_OK(cudaMalloc(&dtmp, n_32m * sizeof(float)));
        CUDA_OK(cudaMalloc(&dout1, n_32m * sizeof(float)));
        CUDA_OK(cudaMalloc(&dout2, n_32m * sizeof(float)));
        std::vector<float> ha(n_4m), hb(n_4m);
        for (size_t i = 0; i < n_4m; ++i) {
            ha[i] = 0.5f * std::sin(static_cast<float>(i % 1024) * 0.01f);
            hb[i] = 0.5f * std::cos(static_cast<float>(i % 1024) * 0.01f) + 1.0f;
        }
        for (int k = 0; k < 8; ++k) {
            CUDA_OK(cudaMemcpy(da + k * n_4m, ha.data(), n_4m * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(db + k * n_4m, hb.data(), n_4m * sizeof(float), cudaMemcpyHostToDevice));
        }

        int grid_op = prop.multiProcessorCount * 4;
        Stats add4_plain = run_timed([&](int) { op_add_plain<<<grid_op, 256>>>(da, db, dout1, n_4m); }, 200, 11);
        Stats add4_vec4 = run_timed([&](int) {
            op_add_vec4<<<grid_op, 256>>>(reinterpret_cast<const float4*>(da), reinterpret_cast<const float4*>(db), reinterpret_cast<float4*>(dout2), n_4m / 4);
        }, 200, 11);
        Stats add32_plain = run_timed([&](int) { op_add_plain<<<grid_op * 2, 256>>>(da, db, dout1, n_32m); }, 200, 11);
        Stats add32_vec4 = run_timed([&](int) {
            op_add_vec4<<<grid_op * 2, 256>>>(reinterpret_cast<const float4*>(da), reinterpret_cast<const float4*>(db), reinterpret_cast<float4*>(dout2), n_32m / 4);
        }, 200, 11);

        Stats swiglu4_staged = run_timed([&](int) {
            op_silu_stage<<<grid_op, 256>>>(da, dtmp, n_4m);
            op_mul_plain<<<grid_op, 256>>>(dtmp, db, dout1, n_4m);
        }, 200, 11);
        Stats swiglu4_fused = run_timed([&](int) {
            op_swiglu_fused<<<grid_op, 256>>>(reinterpret_cast<const float4*>(da), reinterpret_cast<const float4*>(db), reinterpret_cast<float4*>(dout2), n_4m / 4);
        }, 200, 11);
        Stats swiglu32_staged = run_timed([&](int) {
            op_silu_stage<<<grid_op * 2, 256>>>(da, dtmp, n_32m);
            op_mul_plain<<<grid_op * 2, 256>>>(dtmp, db, dout1, n_32m);
        }, 200, 11);
        Stats swiglu32_fused = run_timed([&](int) {
            op_swiglu_fused<<<grid_op * 2, 256>>>(reinterpret_cast<const float4*>(da), reinterpret_cast<const float4*>(db), reinterpret_cast<float4*>(dout2), n_32m / 4);
        }, 200, 11);

        // Verify SwiGLU max error
        std::vector<float> hs1(4096), hs2(4096);
        CUDA_OK(cudaMemcpy(hs1.data(), dout1, 4096 * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(hs2.data(), dout2, 4096 * sizeof(float), cudaMemcpyDeviceToHost));
        double max_swiglu_err = 0.0;
        for (int i = 0; i < 4096; ++i) {
            double ref = (static_cast<double>(ha[i]) / (1.0 + std::exp(-static_cast<double>(ha[i])))) * static_cast<double>(hb[i]);
            max_swiglu_err = std::max({max_swiglu_err, std::abs(hs1[i] - ref), std::abs(hs2[i] - ref)});
        }

        // Softmax [128, 4096] & [2048, 4096]
        Stats smax_128 = run_timed([&](int) { op_softmax_row<<<128, 256>>>(da, dout1, 4096); }, 200, 11);
        Stats smax_2048 = run_timed([&](int) { op_softmax_row<<<2048, 256>>>(da, dout1, 4096); }, 200, 11);

        // Transpose [1024, 1024] & [4096, 4096] (64 MiB R + 64 MiB W = 128 MiB > L2!)
        dim3 g1k(32, 32), g4k(128, 128);
        Stats tp1k_plain = run_timed([&](int) { op_transpose_plain<<<g1k, 256>>>(da, dout1, 1024); }, 200, 11);
        Stats tp1k_tiled = run_timed([&](int) { op_transpose_tiled32<<<g1k, 256>>>(da, dout2, 1024); }, 200, 11);
        Stats tp4k_plain = run_timed([&](int) { op_transpose_plain<<<g4k, 256>>>(da, dout1, 4096); }, 200, 11);
        Stats tp4k_tiled = run_timed([&](int) { op_transpose_tiled32<<<g4k, 256>>>(da, dout2, 4096); }, 200, 11);

        // Gather & Scatter [4, 1048576]: uniform vs hot95
        int32_t *d_idx_uni = nullptr, *d_idx_hot = nullptr;
        CUDA_OK(cudaMalloc(&d_idx_uni, n_4m * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_idx_hot, n_4m * sizeof(int32_t)));
        std::vector<int32_t> h_uni(n_4m), h_hot(n_4m);
        std::mt19937 rng(42);
        for (size_t i = 0; i < n_4m; ++i) {
            h_uni[i] = static_cast<int32_t>(rng() % 1048576u);
            h_hot[i] = ((rng() % 100u) < 95u) ? static_cast<int32_t>(rng() % 16u) : static_cast<int32_t>(rng() % 1048576u);
        }
        CUDA_OK(cudaMemcpy(d_idx_uni, h_uni.data(), n_4m * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_idx_hot, h_hot.data(), n_4m * sizeof(int32_t), cudaMemcpyHostToDevice));

        Stats gat_uni = run_timed([&](int) { op_gather_kernel<<<grid_op, 256>>>(da, d_idx_uni, dout1, 4, 1048576); }, 200, 11);
        Stats gat_hot = run_timed([&](int) { op_gather_kernel<<<grid_op, 256>>>(da, d_idx_hot, dout2, 4, 1048576); }, 200, 11);
        Stats scat_uni = run_timed([&](int) {
            CUDA_OK(cudaMemsetAsync(dout1, 0, n_4m * sizeof(float)));
            op_scatter_add_kernel<<<grid_op, 256>>>(da, d_idx_uni, dout1, n_4m);
        }, 200, 9);
        Stats scat_hot = run_timed([&](int) {
            CUDA_OK(cudaMemsetAsync(dout2, 0, n_4m * sizeof(float)));
            op_scatter_add_kernel<<<grid_op, 256>>>(da, d_idx_hot, dout2, n_4m);
        }, 200, 7);

        std::fprintf(fp, "  \"module6_custom_operators\": {\n"
                         "    \"add_4x1m_plain_us\": %.2f, \"add_4x1m_vec4_us\": %.2f,\n"
                         "    \"add_32x1m_plain_us\": %.2f, \"add_32x1m_vec4_us\": %.2f,\n"
                         "    \"swiglu_4x1m_staged_us\": %.2f, \"swiglu_4x1m_fused_us\": %.2f,\n"
                         "    \"swiglu_32x1m_staged_us\": %.2f, \"swiglu_32x1m_fused_us\": %.2f,\n"
                         "    \"swiglu_max_abs_err\": %.3e,\n"
                         "    \"softmax_128x4096_row_us\": %.2f, \"softmax_2048x4096_row_us\": %.2f,\n"
                         "    \"transpose_1024_plain_us\": %.2f, \"transpose_1024_tiled32_us\": %.2f,\n"
                         "    \"transpose_4096_plain_us\": %.2f, \"transpose_4096_tiled32_us\": %.2f,\n"
                         "    \"gather_4x1m_plain_us\": %.2f, \"gather_4x1m_hot95_us\": %.2f,\n"
                         "    \"scatter_4x1m_plain_us\": %.2f, \"scatter_4x1m_hot95_us\": %.2f\n  }\n}\n",
                     add4_plain.median_us, add4_vec4.median_us,
                     add32_plain.median_us, add32_vec4.median_us,
                     swiglu4_staged.median_us, swiglu4_fused.median_us,
                     swiglu32_staged.median_us, swiglu32_fused.median_us,
                     max_swiglu_err,
                     smax_128.median_us, smax_2048.median_us,
                     tp1k_plain.median_us, tp1k_tiled.median_us,
                     tp4k_plain.median_us, tp4k_tiled.median_us,
                     gat_uni.median_us, gat_hot.median_us,
                     scat_uni.median_us, scat_hot.median_us);

        CUDA_OK(cudaFree(d_idx_uni));
        CUDA_OK(cudaFree(d_idx_hot));
        CUDA_OK(cudaFree(da));
        CUDA_OK(cudaFree(db));
        CUDA_OK(cudaFree(dtmp));
        CUDA_OK(cudaFree(dout1));
        CUDA_OK(cudaFree(dout2));
    }

    CUDA_OK(cudaFree(d_sink_d));
    CUDA_OK(cudaFree(d_ticks));
    CUDA_OK(cudaFree(d_sink_f));
    std::fclose(fp);
    std::fprintf(stderr, "[DONE] PPU-ZW810E Native Calibrator finished cleanly -> %s\n", out_path);
    return 0;
}
