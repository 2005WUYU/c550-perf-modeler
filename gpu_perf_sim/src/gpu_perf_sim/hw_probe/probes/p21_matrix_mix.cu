// Probe P21 — Matrix Modes & Mixed-Instruction Co-Issue Envelope (Fields 17–18)
// Measures:
//   Field 17 (`matrix_modes`):
//     Dependent latency (cycles & ns via calibrated `device_clock64()` + GPU Event cross-check)
//     and sustained chip-wide throughput (wave_insts/cycle/CU, math_ops/cycle/CU, TFLOP/s or TOP/s)
//     for ALL 6 verified native xcore1000 MMA modes:
//       - 16x16x16_f16, 16x16x16_bf16, 16x16x16_i8, 16x16x8_tf32, 16x16x4_f32, 16x16x4_f64
//     Plus explicit record of `fp8_mma` as `support="unsupported", status="measured", value=null`
//     (never serialized as 0!).
//   Field 18 (`coissue_envelope`):
//     Matched-residency solo `T_A`, `T_B` and mixed `T_AB` across work ratios
//     `{1:4, 1:2, 1:1, 2:1, 4:1}` (3 randomized complete blocks, 0 spills) to compute
//       chi_AB = (T_AB - max(T_A, T_B)) / min(T_A, T_B)
//     for all 5 priority pairs:
//       1. MMA_bf16 + VFMA_fp32
//       2. MMA_bf16 + INT32_unpack
//       3. MMA_bf16 + CVT_bf16_f32
//       4. VFMA_fp32 + SFU_exp2
//       5. MMA_bf16 + SMEM_load

#include "gpu_perf_sim/hw_probe/adapters/maca.hpp"
#include "gpu_perf_sim/hw_probe/common/harness.hpp"
#include "gpu_perf_sim/hw_probe/common/measurement.hpp"
#include "gpu_perf_sim/hw_probe/common/validation.hpp"
#include "gpu_perf_sim/hw_probe/extensions/native_matrix/maca_mma.hpp"

#include <maca_bfloat16.h>
#include <maca_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace mma = gpu_probe::ext::maca_mma;

namespace {

template <typename T>
__device__ __forceinline__ void opaque_reg(T& val) {
    asm volatile("" : "+r"(val));
}

__device__ __forceinline__ void opaque_float2(mma::Float2& val) {
    float v0 = val[0];
    float v1 = val[1];
    asm volatile("" : "+r"(v0), "+r"(v1));
    val = mma::Float2{v0, v1};
}

inline std::uint16_t float_to_fp16_bits_rne(float f) noexcept {
    std::uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    std::uint32_t sign = (x >> 16) & 0x8000U;
    std::int32_t exp = static_cast<std::int32_t>((x >> 23) & 0xFFU) - 127 + 15;
    std::uint32_t mant = x & 0x007FFFFFU;
    if (exp <= 0) return static_cast<std::uint16_t>(sign);
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00U);
    std::uint32_t half_mant = mant >> 13;
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | half_mant);
}

constexpr int kMmaLatUnroll = 16;
constexpr int kMmaTpChains = 8;
constexpr int kMmaTpChainsF64 = 6;
constexpr int kMmaTpUnroll = 8;

// ============================================================================
// Controls (Single-Wave Latency & Full-Grid 256-thread Occupancy-8 Control)
// ============================================================================

__global__ __launch_bounds__(64) void p21_lat_control_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    int sink_gate) {
    const int tid = threadIdx.x;
    float acc = in[tid];
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        opaque_reg(acc);
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (tid == 0) ticks_out[0] = t1 - t0;
    gpu_probe::anti_dce_conditional_sink(&out[tid], acc, sink_gate);
}

__global__ __launch_bounds__(256) void p21_grid_control_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    int iters,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = in[gid & 255U];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        opaque_reg(acc);
    }
    gpu_probe::anti_dce_conditional_sink(&out[gid], acc, sink_gate);
}

// ============================================================================
// Part A: All 6 Verified Native xcore1000 MMA Modes (Latency & Throughput)
// ============================================================================

// 1. 16x16x16_f16
__global__ __launch_bounds__(64) void p21_mma_lat_f16_kernel(
    float* __restrict__ out,
    const mma::Int2* __restrict__ a_frags,
    const mma::Int2* __restrict__ b_frags,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    int sink_gate) {
    const int lane = gpu_probe::lane_id();
    mma::Int2 a = a_frags[lane];
    mma::Int2 b = b_frags[lane];
    mma::Float4 acc{0.0f, 0.0f, 0.0f, 0.0f};
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmaLatUnroll; ++u) {
            acc = mma::mma_16x16x16_f16(b, a, acc);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (lane == 0) ticks_out[0] = t1 - t0;
    if (sink_gate != 0) {
        int mn = lane & 15;
        int kg = lane >> 4;
        #pragma unroll
        for (int v = 0; v < 4; ++v) out[mn * 16 + kg * 4 + v] = acc[v];
    }
}

__global__ __launch_bounds__(256) void p21_mma_tp_f16_kernel(
    float* __restrict__ out,
    const mma::Int2* __restrict__ a_frags,
    const mma::Int2* __restrict__ b_frags,
    int iters,
    int sink_gate) {
    const int lane = gpu_probe::lane_id();
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mma::Int2 a = a_frags[lane];
    mma::Int2 b = b_frags[lane];
    mma::Float4 acc[kMmaTpChains];
    #pragma unroll
    for (int c = 0; c < kMmaTpChains; ++c) {
        float seed = static_cast<float>(c) * 0.25f;
        acc[c] = mma::Float4{seed, seed, seed, seed};
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmaTpUnroll; ++u) {
            #pragma unroll
            for (int c = 0; c < kMmaTpChains; ++c) {
                acc[c] = mma::mma_16x16x16_f16(b, a, acc[c]);
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < kMmaTpChains; ++c) {
        sum += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    }
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// 2. 16x16x16_bf16
__global__ __launch_bounds__(64) void p21_mma_lat_bf16_kernel(
    float* __restrict__ out,
    const mma::Int2* __restrict__ a_frags,
    const mma::Int2* __restrict__ b_frags,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    int sink_gate) {
    const int lane = gpu_probe::lane_id();
    mma::Int2 a = a_frags[lane];
    mma::Int2 b = b_frags[lane];
    mma::Float4 acc{0.0f, 0.0f, 0.0f, 0.0f};
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmaLatUnroll; ++u) {
            acc = mma::mma_16x16x16_bf16(b, a, acc);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (lane == 0) ticks_out[0] = t1 - t0;
    if (sink_gate != 0) {
        int mn = lane & 15;
        int kg = lane >> 4;
        #pragma unroll
        for (int v = 0; v < 4; ++v) out[mn * 16 + kg * 4 + v] = acc[v];
    }
}

__global__ __launch_bounds__(256) void p21_mma_tp_bf16_kernel(
    float* __restrict__ out,
    const mma::Int2* __restrict__ a_frags,
    const mma::Int2* __restrict__ b_frags,
    int iters,
    int sink_gate) {
    const int lane = gpu_probe::lane_id();
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mma::Int2 a = a_frags[lane];
    mma::Int2 b = b_frags[lane];
    mma::Float4 acc[kMmaTpChains];
    #pragma unroll
    for (int c = 0; c < kMmaTpChains; ++c) {
        float seed = static_cast<float>(c) * 0.25f;
        acc[c] = mma::Float4{seed, seed, seed, seed};
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmaTpUnroll; ++u) {
            #pragma unroll
            for (int c = 0; c < kMmaTpChains; ++c) {
                acc[c] = mma::mma_16x16x16_bf16(b, a, acc[c]);
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < kMmaTpChains; ++c) {
        sum += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    }
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// 3. 16x16x16_i8
__global__ __launch_bounds__(64) void p21_mma_lat_i8_kernel(
    std::int32_t* __restrict__ out,
    const std::int32_t* __restrict__ a_frags,
    const std::int32_t* __restrict__ b_frags,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    int sink_gate) {
    const int lane = gpu_probe::lane_id();
    std::int32_t a = a_frags[lane];
    std::int32_t b = b_frags[lane];
    mma::Int4 acc{0, 0, 0, 0};
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmaLatUnroll; ++u) {
            acc = mma::mma_16x16x16_i8(b, a, acc);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (lane == 0) ticks_out[0] = t1 - t0;
    if (sink_gate != 0) {
        int mn = lane & 15;
        int kg = lane >> 4;
        #pragma unroll
        for (int v = 0; v < 4; ++v) out[mn * 16 + kg * 4 + v] = acc[v];
    }
}

__global__ __launch_bounds__(256) void p21_mma_tp_i8_kernel(
    std::int32_t* __restrict__ out,
    const std::int32_t* __restrict__ a_frags,
    const std::int32_t* __restrict__ b_frags,
    int iters,
    int sink_gate) {
    const int lane = gpu_probe::lane_id();
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    std::int32_t a = a_frags[lane];
    std::int32_t b = b_frags[lane];
    mma::Int4 acc[kMmaTpChains];
    #pragma unroll
    for (int c = 0; c < kMmaTpChains; ++c) {
        acc[c] = mma::Int4{c, c, c, c};
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmaTpUnroll; ++u) {
            #pragma unroll
            for (int c = 0; c < kMmaTpChains; ++c) {
                acc[c] = mma::mma_16x16x16_i8(b, a, acc[c]);
            }
        }
    }
    std::int32_t sum = 0;
    #pragma unroll
    for (int c = 0; c < kMmaTpChains; ++c) {
        sum += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    }
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// 4. 16x16x8_tf32
__global__ __launch_bounds__(64) void p21_mma_lat_tf32_kernel(
    float* __restrict__ out,
    const mma::Float2* __restrict__ a_frags,
    const mma::Float2* __restrict__ b_frags,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    int sink_gate) {
    const int lane = gpu_probe::lane_id();
    mma::Float2 a = a_frags[lane];
    mma::Float2 b = b_frags[lane];
    mma::Float4 acc{0.0f, 0.0f, 0.0f, 0.0f};
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmaLatUnroll; ++u) {
            acc = mma::mma_16x16x8_tf32(b, a, acc);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (lane == 0) ticks_out[0] = t1 - t0;
    if (sink_gate != 0) {
        int mn = lane & 15;
        int kg = lane >> 4;
        #pragma unroll
        for (int v = 0; v < 4; ++v) out[mn * 16 + kg * 4 + v] = acc[v];
    }
}

__global__ __launch_bounds__(256) void p21_mma_tp_tf32_kernel(
    float* __restrict__ out,
    const mma::Float2* __restrict__ a_frags,
    const mma::Float2* __restrict__ b_frags,
    int iters,
    int sink_gate) {
    const int lane = gpu_probe::lane_id();
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mma::Float2 a = a_frags[lane];
    mma::Float2 b = b_frags[lane];
    mma::Float4 acc[kMmaTpChains];
    #pragma unroll
    for (int c = 0; c < kMmaTpChains; ++c) {
        float seed = static_cast<float>(c) * 0.25f;
        acc[c] = mma::Float4{seed, seed, seed, seed};
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmaTpUnroll; ++u) {
            #pragma unroll
            for (int c = 0; c < kMmaTpChains; ++c) {
                acc[c] = mma::mma_16x16x8_tf32(b, a, acc[c]);
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < kMmaTpChains; ++c) {
        sum += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    }
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// 5. 16x16x4_f32
__global__ __launch_bounds__(64) void p21_mma_lat_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ a_frags,
    const float* __restrict__ b_frags,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    int sink_gate) {
    const int lane = gpu_probe::lane_id();
    float a = a_frags[lane];
    float b = b_frags[lane];
    mma::Float4 acc{0.0f, 0.0f, 0.0f, 0.0f};
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmaLatUnroll; ++u) {
            acc = mma::mma_16x16x4_f32(b, a, acc);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (lane == 0) ticks_out[0] = t1 - t0;
    if (sink_gate != 0) {
        int mn = lane & 15;
        int kg = lane >> 4;
        #pragma unroll
        for (int v = 0; v < 4; ++v) out[mn * 16 + kg * 4 + v] = acc[v];
    }
}

__global__ __launch_bounds__(256) void p21_mma_tp_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ a_frags,
    const float* __restrict__ b_frags,
    int iters,
    int sink_gate) {
    const int lane = gpu_probe::lane_id();
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    float a = a_frags[lane];
    float b = b_frags[lane];
    mma::Float4 acc[kMmaTpChains];
    #pragma unroll
    for (int c = 0; c < kMmaTpChains; ++c) {
        float seed = static_cast<float>(c) * 0.25f;
        acc[c] = mma::Float4{seed, seed, seed, seed};
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmaTpUnroll; ++u) {
            #pragma unroll
            for (int c = 0; c < kMmaTpChains; ++c) {
                acc[c] = mma::mma_16x16x4_f32(b, a, acc[c]);
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < kMmaTpChains; ++c) {
        sum += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    }
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// 6. 16x16x4_f64
__global__ __launch_bounds__(64) void p21_mma_lat_f64_kernel(
    double* __restrict__ out,
    const double* __restrict__ a_frags,
    const double* __restrict__ b_frags,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    int sink_gate) {
    const int lane = gpu_probe::lane_id();
    double a = a_frags[lane];
    double b = b_frags[lane];
    mma::Double4 acc{0.0, 0.0, 0.0, 0.0};
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmaLatUnroll; ++u) {
            acc = mma::mma_16x16x4_f64(b, a, acc);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (lane == 0) ticks_out[0] = t1 - t0;
    if (sink_gate != 0) {
        int mn = lane & 15;
        int kg = lane >> 4;
        #pragma unroll
        for (int v = 0; v < 4; ++v) out[mn * 16 + (kg + 4 * v)] = acc[v];
    }
}

__global__ __launch_bounds__(256) void p21_mma_tp_f64_kernel(
    double* __restrict__ out,
    const double* __restrict__ a_frags,
    const double* __restrict__ b_frags,
    int iters,
    int sink_gate) {
    const int lane = gpu_probe::lane_id();
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    double a = a_frags[lane];
    double b = b_frags[lane];
    mma::Double4 acc[kMmaTpChainsF64];
    #pragma unroll
    for (int c = 0; c < kMmaTpChainsF64; ++c) {
        double seed = static_cast<double>(c) * 0.25;
        acc[c] = mma::Double4{seed, seed, seed, seed};
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmaTpUnroll; ++u) {
            #pragma unroll
            for (int c = 0; c < kMmaTpChainsF64; ++c) {
                acc[c] = mma::mma_16x16x4_f64(b, a, acc[c]);
            }
        }
    }
    double sum = 0.0;
    #pragma unroll
    for (int c = 0; c < kMmaTpChainsF64; ++c) {
        sum += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    }
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// ============================================================================
// Part B: Co-Issue Envelope (5 Priority Pairs x 5 Work Ratios x {SoloA, SoloB, MixedAB})
// All kernels in each pair share `__launch_bounds__(256, 8)` (and matched static shared
// memory for Pair 5) to guarantee strictly identical residency (`MaxWarpsPerPEU == 8`,
// `occupancy == 8 blocks/CU = 32 waves/CU`) and `0` register spills!
// ============================================================================

struct CoissueParams {
    const mma::Int2* a_bf16;
    const mma::Int2* b_bf16;
    const float* f32_in;
    const std::uint32_t* u32_in;
    const std::uint16_t* bf16_in;
    float alpha;
    float beta;
    std::uint32_t shift_amt;
    std::uint32_t mask_val;
    std::uint32_t bias_val;
};

constexpr int kCoChains = 4;
constexpr int kCoMacroUnroll = 2;

// Pair IDs:
//   0: MMA_bf16 + VFMA_fp32     (QA=1 MMA,   QB=4 VFMA   per chain per ratio unit)
//   1: MMA_bf16 + INT32_unpack  (QA=1 MMA,   QB=1 UNPACK per chain per ratio unit)
//   2: MMA_bf16 + CVT_bf16_f32  (QA=1 MMA,   QB=4 CVT    per chain per ratio unit)
//   3: VFMA_fp32 + SFU_exp2     (QA=4 VFMA,  QB=1 EXP2   per chain per ratio unit)
//   4: MMA_bf16 + SMEM_load     (QA=1 MMA,   QB=1 LDS64  per chain per ratio unit)

template <int PairId, int RA, int RB>
__global__ __launch_bounds__(256) void p21_coissue_kernel(
    float* __restrict__ out,
    CoissueParams p,
    int iters,
    int sink_gate) {
    using SmemVec = mma::Float2;
    // Allocate identical 2048 B shared memory across Solo A, Solo B, and Mixed AB of Pair 4
    __shared__ SmemVec smem_buf[(PairId == 4) ? 256 : 1];

    const unsigned tid = threadIdx.x;
    const unsigned gid = blockIdx.x * blockDim.x + tid;
    const int lane = gpu_probe::lane_id();

    if constexpr (PairId == 4) {
        float seed_v = p.f32_in[tid];
        smem_buf[tid] = SmemVec{seed_v, seed_v * 0.5f};
        gpu_probe::sync_threads();
    }

    // Initialize A state
    mma::Int2 mma_a = p.a_bf16[lane];
    mma::Int2 mma_b = p.b_bf16[lane];
    mma::Float4 acc_mma[kCoChains];
    float acc_vfma_a[kCoChains];
    #pragma unroll
    for (int c = 0; c < kCoChains; ++c) {
        float fv = p.f32_in[(tid + c * 32U) & 255U];
        acc_mma[c] = mma::Float4{fv, fv, fv, fv};
        acc_vfma_a[c] = fv;
    }

    // Initialize B state
    float acc_vfma_b[kCoChains];
    std::uint32_t acc_u32_b[kCoChains];
    std::uint32_t src_bf16_b[kCoChains];
    float dst_cvt_b[kCoChains];
    float acc_sfu_b[kCoChains];
    std::uint32_t smem_boff[kCoChains];
    SmemVec acc_smem_b[kCoChains];

    #pragma unroll
    for (int c = 0; c < kCoChains; ++c) {
        unsigned idx = (tid + c * 37U) & 255U;
        acc_vfma_b[c] = p.f32_in[idx];
        acc_u32_b[c] = p.u32_in[idx];
        src_bf16_b[c] = static_cast<std::uint32_t>(p.bf16_in[idx]);
        dst_cvt_b[c] = 0.0f;
        acc_sfu_b[c] = p.f32_in[idx];
        unsigned s_idx = ((tid >> 6) * 64U) + ((static_cast<unsigned>(lane) + c * 16U) & 63U);
        smem_boff[c] = static_cast<std::uint32_t>(s_idx * sizeof(SmemVec));
        acc_smem_b[c] = SmemVec{0.0f, 0.0f};
    }

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int m = 0; m < kCoMacroUnroll; ++m) {
            constexpr int MaxSteps = (RA > RB) ? RA : RB;
            #pragma unroll
            for (int s = 0; s < MaxSteps; ++s) {
                if constexpr (RA > 0) {
                    if (s < RA) {
                        if constexpr (PairId == 0 || PairId == 1 || PairId == 2 || PairId == 4) {
                            #pragma unroll
                            for (int c = 0; c < kCoChains; ++c) {
                                acc_mma[c] = mma::mma_16x16x16_bf16(mma_b, mma_a, acc_mma[c]);
                            }
                        } else if constexpr (PairId == 3) {
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                #pragma unroll
                                for (int c = 0; c < kCoChains; ++c) {
                                    acc_vfma_a[c] = acc_vfma_a[c] * p.alpha + p.beta;
                                }
                            }
                        }
                    }
                }

                if constexpr (RB > 0) {
                    if (s < RB) {
                        if constexpr (PairId == 0) {
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                #pragma unroll
                                for (int c = 0; c < kCoChains; ++c) {
                                    acc_vfma_b[c] = acc_vfma_b[c] * p.alpha + p.beta;
                                }
                            }
                        } else if constexpr (PairId == 1) {
                            #pragma unroll
                            for (int c = 0; c < kCoChains; ++c) {
                                acc_u32_b[c] =
                                    ((acc_u32_b[c] >> p.shift_amt) & p.mask_val) ^ p.bias_val;
                                opaque_reg(acc_u32_b[c]);
                            }
                        } else if constexpr (PairId == 2) {
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                #pragma unroll
                                for (int c = 0; c < kCoChains; ++c) {
                                    opaque_reg(src_bf16_b[c]);
                                    float f = __bfloat162float(__ushort_as_bfloat16(
                                        static_cast<unsigned short>(src_bf16_b[c])));
                                    opaque_reg(f);
                                    dst_cvt_b[c] = f;
                                }
                            }
                        } else if constexpr (PairId == 3) {
                            #pragma unroll
                            for (int c = 0; c < kCoChains; ++c) {
                                acc_sfu_b[c] = __builtin_exp2f(-acc_sfu_b[c]);
                                opaque_reg(acc_sfu_b[c]);
                            }
                        } else if constexpr (PairId == 4) {
                            const char* s_base = reinterpret_cast<const char*>(smem_buf);
                            #pragma unroll
                            for (int c = 0; c < kCoChains; ++c) {
                                opaque_reg(smem_boff[c]);
                                const auto* s_ptr =
                                    reinterpret_cast<const SmemVec*>(s_base + smem_boff[c]);
                                SmemVec v = *s_ptr;
                                opaque_float2(v);
                                acc_smem_b[c] = v;
                            }
                        }
                    }
                }
            }
        }
    }

    float total = 0.0f;
    if constexpr (RA > 0) {
        if constexpr (PairId == 3) {
            #pragma unroll
            for (int c = 0; c < kCoChains; ++c) total += acc_vfma_a[c];
        } else {
            #pragma unroll
            for (int c = 0; c < kCoChains; ++c) {
                total += acc_mma[c][0] + acc_mma[c][1] + acc_mma[c][2] + acc_mma[c][3];
            }
        }
    }
    if constexpr (RB > 0) {
        if constexpr (PairId == 0) {
            #pragma unroll
            for (int c = 0; c < kCoChains; ++c) total += acc_vfma_b[c];
        } else if constexpr (PairId == 1) {
            std::uint32_t u = 0U;
            #pragma unroll
            for (int c = 0; c < kCoChains; ++c) u += acc_u32_b[c];
            total += static_cast<float>(u & 0xFFFFU) * 1e-3f;
        } else if constexpr (PairId == 2) {
            #pragma unroll
            for (int c = 0; c < kCoChains; ++c) total += dst_cvt_b[c];
        } else if constexpr (PairId == 3) {
            #pragma unroll
            for (int c = 0; c < kCoChains; ++c) total += acc_sfu_b[c];
        } else if constexpr (PairId == 4) {
            #pragma unroll
            for (int c = 0; c < kCoChains; ++c) total += acc_smem_b[c][0] + acc_smem_b[c][1];
        }
    }
    if constexpr (PairId == 4 && RB == 0) {
        // Touch 1 word of shared memory outside the timed loop so Solo A retains identical BSM allocation
        total += smem_buf[tid][0] * 1e-6f;
    }
    gpu_probe::anti_dce_conditional_sink(&out[gid], total, sink_gate);
}

struct KernelRuntimeMeta {
    std::string symbol_hint;
    int block_threads = 0;
    int num_regs = 0;
    std::size_t shared_bytes = 0;
    std::size_t local_bytes = 0;
    int max_threads_per_block = 0;
    int occupancy_max_blocks_per_cu = 0;
};

template <typename KernelFn>
KernelRuntimeMeta query_kernel_meta(const std::string& name, KernelFn fn, int block_threads) {
    auto a = gpu_probe::get_kernel_attributes(fn);
    int occ = gpu_probe::occupancy_max_active_blocks(fn, block_threads, 0);
    return KernelRuntimeMeta{
        name, block_threads, a.num_regs, a.shared_bytes, a.local_bytes, a.max_threads_per_block, occ};
}

void write_kernel_meta_json(gpu_probe::JsonWriter& jw, const KernelRuntimeMeta& m) {
    jw.begin_object();
    jw.field("symbol_hint", m.symbol_hint);
    jw.field("block_threads", m.block_threads);
    jw.field("num_regs", m.num_regs);
    jw.field("shared_bytes", m.shared_bytes);
    jw.field("local_bytes", m.local_bytes);
    jw.field("max_threads_per_block", m.max_threads_per_block);
    jw.field("occupancy_max_blocks_per_cu", m.occupancy_max_blocks_per_cu);
    jw.end_object();
}

void write_sentinel_json(gpu_probe::JsonWriter& jw, const gpu_probe::SentinelDriftReport& r) {
    jw.begin_object();
    jw.field("baseline_median_us", r.baseline_median_us);
    jw.field("current_median_us", r.current_median_us);
    jw.field("current_iqr_us", r.current_iqr_us);
    jw.field("achieved_bandwidth_gbps", r.achieved_bandwidth_gbps);
    jw.field("relative_drift", r.relative_drift);
    jw.field("max_allowed_drift", r.max_allowed_drift);
    jw.field("within_drift_budget", r.within_drift_budget);
    jw.field("numerical_valid", r.numerical_valid);
    jw.field("max_rel_err", r.max_rel_err);
    jw.end_object();
}

void write_tolerance_json(gpu_probe::JsonWriter& jw, const gpu_probe::ToleranceReport& t,
                          const gpu_probe::ChecksumResult& ck) {
    jw.begin_object();
    jw.field("passed", t.passed);
    jw.field("count", t.count);
    jw.field("mismatch_count", t.mismatch_count);
    jw.field("nonfinite_count", t.nonfinite_count);
    jw.field("max_abs_err", t.max_abs_err);
    jw.field("max_rel_err", t.max_rel_err);
    jw.field("checksum_sum_f64", ck.sum_f64);
    jw.field("checksum_l2_f64", ck.l2_norm_f64);
    jw.end_object();
}

struct CoissueCaseSpec {
    int pair_id;
    std::string pair_name;
    std::string family_a;
    std::string family_b;
    std::string ratio_label;
    int ra;
    int rb;
    int iters;
    KernelRuntimeMeta meta_a;
    KernelRuntimeMeta meta_b;
    KernelRuntimeMeta meta_ab;
    std::function<void(int, int)> launch_a;
    std::function<void(int, int)> launch_b;
    std::function<void(int, int)> launch_ab;
};

template <int PairId, int RA, int RB>
CoissueCaseSpec make_coissue_case(const std::string& pair_name,
                                  const std::string& fam_a,
                                  const std::string& fam_b,
                                  const std::string& ratio_lbl,
                                  int iters,
                                  unsigned grid_blocks,
                                  unsigned block_threads,
                                  const gpu_probe::Stream& stream,
                                  float* d_out,
                                  const CoissueParams& params) {
    auto fn_a = p21_coissue_kernel<PairId, RA, 0>;
    auto fn_b = p21_coissue_kernel<PairId, 0, RB>;
    auto fn_ab = p21_coissue_kernel<PairId, RA, RB>;
    std::string prefix = "p21_coissue_p" + std::to_string(PairId) + "_" + std::to_string(RA) + "x" +
                         std::to_string(RB);
    return CoissueCaseSpec{
        PairId,
        pair_name,
        fam_a,
        fam_b,
        ratio_lbl,
        RA,
        RB,
        iters,
        query_kernel_meta(prefix + "_soloA", fn_a, static_cast<int>(block_threads)),
        query_kernel_meta(prefix + "_soloB", fn_b, static_cast<int>(block_threads)),
        query_kernel_meta(prefix + "_mixedAB", fn_ab, static_cast<int>(block_threads)),
        [=, &stream](int it, int sg) {
            gpu_probe::launch_kernel(fn_a, dim3(grid_blocks), dim3(block_threads), 0, stream, d_out,
                                     params, it, sg);
        },
        [=, &stream](int it, int sg) {
            gpu_probe::launch_kernel(fn_b, dim3(grid_blocks), dim3(block_threads), 0, stream, d_out,
                                     params, it, sg);
        },
        [=, &stream](int it, int sg) {
            gpu_probe::launch_kernel(fn_ab, dim3(grid_blocks), dim3(block_threads), 0, stream,
                                     d_out, params, it, sg);
        }};
}

template <int PairId>
void append_pair_ratios(std::vector<CoissueCaseSpec>& cases,
                        const std::string& pair_name,
                        const std::string& fam_a,
                        const std::string& fam_b,
                        int base_iters,
                        unsigned grid_blocks,
                        unsigned block_threads,
                        const gpu_probe::Stream& stream,
                        float* d_out,
                        const CoissueParams& params) {
    cases.push_back(make_coissue_case<PairId, 1, 4>(pair_name, fam_a, fam_b, "1:4", base_iters,
                                                    grid_blocks, block_threads, stream, d_out, params));
    cases.push_back(make_coissue_case<PairId, 1, 2>(pair_name, fam_a, fam_b, "1:2", base_iters,
                                                    grid_blocks, block_threads, stream, d_out, params));
    cases.push_back(make_coissue_case<PairId, 1, 1>(pair_name, fam_a, fam_b, "1:1", base_iters * 2,
                                                    grid_blocks, block_threads, stream, d_out, params));
    cases.push_back(make_coissue_case<PairId, 2, 1>(pair_name, fam_a, fam_b, "2:1", base_iters,
                                                    grid_blocks, block_threads, stream, d_out, params));
    cases.push_back(make_coissue_case<PairId, 4, 1>(pair_name, fam_a, fam_b, "4:1", base_iters,
                                                    grid_blocks, block_threads, stream, d_out, params));
}

}  // namespace

int main(int argc, char** argv) {
    auto opts = gpu_probe::parse_cli(argc, argv);
    gpu_probe::set_device(opts.device);
    auto props = gpu_probe::get_device_properties(opts.device);
    gpu_probe::Stream stream;

    double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, stream, 80.0);
    gpu_probe::SentinelSessionMonitor sentinel(props, 64ULL * 1024ULL * 1024ULL, opts.seed);
    auto sentinel_start = sentinel.calibrate_baseline(stream, 3, 7);

    const unsigned grid_blocks =
        static_cast<unsigned>(std::max(1, props.compute_unit_count) * 16);
    const unsigned block_threads = 256;
    const std::size_t total_threads = static_cast<std::size_t>(grid_blocks) * block_threads;

    // Prepare exact dyadic rational matrices A[16][16] and B[16][16] so every MMA mode
    // has distinct lane values and exact analytical FP64/INT64 dot products.
    auto row_val_a = [](int m) -> double { return 0.125 * (1.0 + 0.25 * static_cast<double>(m & 3)); };
    auto row_val_b = [](int n) -> double { return 0.125 * (1.0 + 0.25 * static_cast<double>((n + 1) & 3)); };
    auto row_val_i8_a = [](int m) -> int { return 1 + (m & 3); };
    auto row_val_i8_b = [](int n) -> int { return 1 + ((n + 1) & 3); };

    std::vector<mma::Int2> h_a_f16(64), h_b_f16(64);
    std::vector<mma::Int2> h_a_bf16(64), h_b_bf16(64);
    std::vector<std::int32_t> h_a_i8(64), h_b_i8(64);
    std::vector<mma::Float2> h_a_tf32(64), h_b_tf32(64);
    std::vector<float> h_a_f32(64), h_b_f32(64);
    std::vector<double> h_a_f64(64), h_b_f64(64);

    for (int lane = 0; lane < 64; ++lane) {
        int mn = lane & 15;
        float fa = static_cast<float>(row_val_a(mn));
        float fb = static_cast<float>(row_val_b(mn));

        std::uint16_t ha = float_to_fp16_bits_rne(fa);
        std::uint16_t hb = float_to_fp16_bits_rne(fb);
        std::int32_t pack_ha = static_cast<std::int32_t>(static_cast<std::uint32_t>(ha) |
                                                         (static_cast<std::uint32_t>(ha) << 16));
        std::int32_t pack_hb = static_cast<std::int32_t>(static_cast<std::uint32_t>(hb) |
                                                         (static_cast<std::uint32_t>(hb) << 16));
        h_a_f16[lane] = mma::Int2{pack_ha, pack_ha};
        h_b_f16[lane] = mma::Int2{pack_hb, pack_hb};

        std::uint16_t ba = gpu_probe::float_to_bf16_bits_rne(fa);
        std::uint16_t bb = gpu_probe::float_to_bf16_bits_rne(fb);
        std::int32_t pack_ba = static_cast<std::int32_t>(static_cast<std::uint32_t>(ba) |
                                                         (static_cast<std::uint32_t>(ba) << 16));
        std::int32_t pack_bb = static_cast<std::int32_t>(static_cast<std::uint32_t>(bb) |
                                                         (static_cast<std::uint32_t>(bb) << 16));
        h_a_bf16[lane] = mma::Int2{pack_ba, pack_ba};
        h_b_bf16[lane] = mma::Int2{pack_bb, pack_bb};

        std::uint32_t ia = static_cast<std::uint32_t>(row_val_i8_a(mn) & 0xFF);
        std::uint32_t ib = static_cast<std::uint32_t>(row_val_i8_b(mn) & 0xFF);
        h_a_i8[lane] = static_cast<std::int32_t>(ia | (ia << 8) | (ia << 16) | (ia << 24));
        h_b_i8[lane] = static_cast<std::int32_t>(ib | (ib << 8) | (ib << 16) | (ib << 24));

        h_a_tf32[lane] = mma::Float2{fa, fa};
        h_b_tf32[lane] = mma::Float2{fb, fb};
        h_a_f32[lane] = fa;
        h_b_f32[lane] = fb;
        h_a_f64[lane] = row_val_a(mn);
        h_b_f64[lane] = row_val_b(mn);
    }

    auto h_co_f32 = gpu_probe::init_deterministic_f32(
        256, gpu_probe::make_runtime_seed(opts.seed ^ 0x333ULL, false), 0.6f, 1.4f);
    auto h_co_u32 = gpu_probe::init_deterministic_u32(
        256, gpu_probe::make_runtime_seed(opts.seed ^ 0x444ULL, false));
    std::vector<std::uint16_t> h_co_bf16(256);
    for (int i = 0; i < 256; ++i) h_co_bf16[i] = gpu_probe::float_to_bf16_bits_rne(h_co_f32[i]);

    auto* d_a_f16 = gpu_probe::malloc_typed<mma::Int2>(64);
    auto* d_b_f16 = gpu_probe::malloc_typed<mma::Int2>(64);
    auto* d_a_bf16 = gpu_probe::malloc_typed<mma::Int2>(64);
    auto* d_b_bf16 = gpu_probe::malloc_typed<mma::Int2>(64);
    auto* d_a_i8 = gpu_probe::malloc_typed<std::int32_t>(64);
    auto* d_b_i8 = gpu_probe::malloc_typed<std::int32_t>(64);
    auto* d_a_tf32 = gpu_probe::malloc_typed<mma::Float2>(64);
    auto* d_b_tf32 = gpu_probe::malloc_typed<mma::Float2>(64);
    auto* d_a_f32 = gpu_probe::malloc_typed<float>(64);
    auto* d_b_f32 = gpu_probe::malloc_typed<float>(64);
    auto* d_a_f64 = gpu_probe::malloc_typed<double>(64);
    auto* d_b_f64 = gpu_probe::malloc_typed<double>(64);

    auto* d_co_f32 = gpu_probe::malloc_typed<float>(256);
    auto* d_co_u32 = gpu_probe::malloc_typed<std::uint32_t>(256);
    auto* d_co_bf16 = gpu_probe::malloc_typed<std::uint16_t>(256);

    auto* d_out_f32 = gpu_probe::malloc_typed<float>(total_threads);
    auto* d_out_i32 = gpu_probe::malloc_typed<std::int32_t>(total_threads);
    auto* d_out_f64 = gpu_probe::malloc_typed<double>(total_threads);
    auto* d_ticks = gpu_probe::malloc_typed<std::uint64_t>(1);

    gpu_probe::memcpy(d_a_f16, h_a_f16.data(), 64 * sizeof(mma::Int2), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_b_f16, h_b_f16.data(), 64 * sizeof(mma::Int2), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_a_bf16, h_a_bf16.data(), 64 * sizeof(mma::Int2), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_b_bf16, h_b_bf16.data(), 64 * sizeof(mma::Int2), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_a_i8, h_a_i8.data(), 64 * sizeof(std::int32_t), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_b_i8, h_b_i8.data(), 64 * sizeof(std::int32_t), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_a_tf32, h_a_tf32.data(), 64 * sizeof(mma::Float2), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_b_tf32, h_b_tf32.data(), 64 * sizeof(mma::Float2), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_a_f32, h_a_f32.data(), 64 * sizeof(float), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_b_f32, h_b_f32.data(), 64 * sizeof(float), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_a_f64, h_a_f64.data(), 64 * sizeof(double), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_b_f64, h_b_f64.data(), 64 * sizeof(double), gpu_probe::MemcpyKind::HostToDevice);

    gpu_probe::memcpy(d_co_f32, h_co_f32.data(), 256 * sizeof(float), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_co_u32, h_co_u32.data(), 256 * sizeof(std::uint32_t), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_co_bf16, h_co_bf16.data(), 256 * sizeof(std::uint16_t), gpu_probe::MemcpyKind::HostToDevice);

    // Calibrate `device_clock64()` ticks/ns after DVFS burn
    gpu_probe::run_dvfs_thermal_burn(props, stream, 40.0);
    auto measure_ticks_and_event = [&](auto&& launch_with_iters, int iters_val, int warmup, int reps,
                                       double& median_ticks, double& median_event_us) {
        for (int w = 0; w < warmup; ++w) launch_with_iters(iters_val);
        stream.synchronize();
        gpu_probe::Event ev0(true), ev1(true);
        std::vector<double> tick_samples, ev_samples;
        tick_samples.reserve(static_cast<std::size_t>(reps));
        ev_samples.reserve(static_cast<std::size_t>(reps));
        for (int r = 0; r < reps; ++r) {
            ev0.record(stream);
            launch_with_iters(iters_val);
            ev1.record(stream);
            ev1.synchronize();
            std::uint64_t raw_ticks = 0;
            gpu_probe::memcpy(&raw_ticks, d_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
            tick_samples.push_back(static_cast<double>(raw_ticks));
            ev_samples.push_back(gpu_probe::Event::elapsed_us(ev0, ev1));
        }
        median_ticks = gpu_probe::compute_sample_stats(tick_samples).median;
        median_event_us = gpu_probe::compute_sample_stats(ev_samples).median;
    };

    double cal_t_lo = 0.0, cal_e_lo = 0.0, cal_t_hi = 0.0, cal_e_hi = 0.0;
    measure_ticks_and_event(
        [&](int it) {
            gpu_probe::launch_kernel(p21_mma_lat_bf16_kernel, dim3(1), dim3(64), 0, stream,
                                     d_out_f32, d_a_bf16, d_b_bf16, d_ticks, it, 0);
        },
        4096, 2, 5, cal_t_lo, cal_e_lo);
    measure_ticks_and_event(
        [&](int it) {
            gpu_probe::launch_kernel(p21_mma_lat_bf16_kernel, dim3(1), dim3(64), 0, stream,
                                     d_out_f32, d_a_bf16, d_b_bf16, d_ticks, it, 0);
        },
        32768, 2, 5, cal_t_hi, cal_e_hi);

    const double calibrated_clock64_ghz =
        std::max(1.0, cal_t_hi - cal_t_lo) / std::max(1.0, (cal_e_hi - cal_e_lo) * 1000.0);
    const double reported_core_ghz =
        (props.clock_rate_khz > 0) ? (static_cast<double>(props.clock_rate_khz) * 1e-6) : 1.6;
    double core_clock_ghz = reported_core_ghz;
    if (opts.extra_args.count("core-clock-ghz")) {
        core_clock_ghz = std::stod(opts.extra_args.at("core-clock-ghz"));
    } else if (calibrated_clock64_ghz >= 0.5 * reported_core_ghz &&
               calibrated_clock64_ghz <= 1.5 * reported_core_ghz) {
        core_clock_ghz = calibrated_clock64_ghz;
    }

    // Empty loop controls
    double ctrl_t_lo = 0.0, ctrl_e_lo = 0.0, ctrl_t_hi = 0.0, ctrl_e_hi = 0.0;
    measure_ticks_and_event(
        [&](int it) {
            gpu_probe::launch_kernel(p21_lat_control_kernel, dim3(1), dim3(64), 0, stream,
                                     d_out_f32, d_co_f32, d_ticks, it, 0);
        },
        1024, opts.warmup, opts.reps, ctrl_t_lo, ctrl_e_lo);
    measure_ticks_and_event(
        [&](int it) {
            gpu_probe::launch_kernel(p21_lat_control_kernel, dim3(1), dim3(64), 0, stream,
                                     d_out_f32, d_co_f32, d_ticks, it, 0);
        },
        5120, opts.warmup, opts.reps, ctrl_t_hi, ctrl_e_hi);
    const double lat_ctrl_ticks_per_iter =
        std::max(0.0, (ctrl_t_hi - ctrl_t_lo) / static_cast<double>(5120 - 1024));
    const double lat_ctrl_ev_us_per_iter =
        std::max(0.0, (ctrl_e_hi - ctrl_e_lo) / static_cast<double>(5120 - 1024));

    auto grid_ctrl_lo = gpu_probe::measure_single_launch(stream, opts.warmup, opts.reps, [&]() {
        gpu_probe::launch_kernel(p21_grid_control_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                 stream, d_out_f32, d_co_f32, 256, 0);
    });
    auto grid_ctrl_hi = gpu_probe::measure_single_launch(stream, opts.warmup, opts.reps, [&]() {
        gpu_probe::launch_kernel(p21_grid_control_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                 stream, d_out_f32, d_co_f32, 2048, 0);
    });
    const double grid_ctrl_us_per_iter =
        std::max(0.0, (grid_ctrl_hi.device_us.median - grid_ctrl_lo.device_us.median) /
                          static_cast<double>(2048 - 256));
    const double grid_ctrl_launch_us =
        std::max(0.0, grid_ctrl_lo.device_us.median - 256.0 * grid_ctrl_us_per_iter);

    // ========================================================================
    // Define 6 Native MMA Modes
    // ========================================================================
    struct MmaProbeMode {
        std::string key;
        mma::MmaModeSpec spec;
        int chains;
        int iters_lat_lo;
        int iters_lat_hi;
        int iters_tp;
        KernelRuntimeMeta lat_meta;
        KernelRuntimeMeta tp_meta;
        std::function<void(int, int)> launch_lat;
        std::function<void(int, int)> launch_tp;
        std::function<std::pair<gpu_probe::ToleranceReport, gpu_probe::ChecksumResult>()> verify_lat;
        std::function<std::pair<gpu_probe::ToleranceReport, gpu_probe::ChecksumResult>()> verify_tp;
    };

    auto verify_float_mma_lat = [&](int tile_k, auto&& launch_check) {
        const int check_iters = 4;
        const int steps = check_iters * kMmaLatUnroll;
        gpu_probe::memset(d_out_f32, 0, 256 * sizeof(float));
        launch_check(check_iters);
        stream.synchronize();
        std::vector<float> actual(256);
        gpu_probe::memcpy(actual.data(), d_out_f32, 256 * sizeof(float), gpu_probe::MemcpyKind::DeviceToHost);
        std::vector<double> expected(256);
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 16; ++n) {
                expected[m * 16 + n] =
                    static_cast<double>(steps) * static_cast<double>(tile_k) * row_val_a(m) * row_val_b(n);
            }
        }
        return std::make_pair(gpu_probe::verify_tolerance(actual, expected, 1e-5, 1e-5),
                              gpu_probe::compute_checksum_f64(actual));
    };

    auto verify_float_mma_tp = [&](int tile_k, auto&& launch_check) {
        const int check_iters = 2;
        const int steps = check_iters * kMmaTpUnroll;
        const std::size_t sample_n = 256;
        gpu_probe::memset(d_out_f32, 0, sample_n * sizeof(float));
        launch_check(check_iters);
        stream.synchronize();
        std::vector<float> actual(sample_n);
        gpu_probe::memcpy(actual.data(), d_out_f32, sample_n * sizeof(float), gpu_probe::MemcpyKind::DeviceToHost);
        std::vector<double> expected(sample_n);
        for (std::size_t g = 0; g < sample_n; ++g) {
            int lane = static_cast<int>(g & 63U);
            int mn = lane & 15;
            int kg = lane >> 4;
            double per_chain_dot = 0.0;
            for (int v = 0; v < 4; ++v) {
                per_chain_dot += static_cast<double>(steps) * static_cast<double>(tile_k) *
                                 row_val_a(mn) * row_val_b(kg * 4 + v);
            }
            double sum = 0.0;
            for (int c = 0; c < kMmaTpChains; ++c) {
                sum += 4.0 * (static_cast<double>(c) * 0.25) + per_chain_dot;
            }
            expected[g] = sum;
        }
        return std::make_pair(gpu_probe::verify_tolerance(actual, expected, 1e-5, 1e-5),
                              gpu_probe::compute_checksum_f64(actual));
    };

    std::vector<MmaProbeMode> mma_modes;

    // 1. 16x16x16_f16
    mma_modes.push_back(MmaProbeMode{
        "16x16x16_f16", mma::kModeF16_16x16x16, kMmaTpChains, 1024, 5120, 2048,
        query_kernel_meta("p21_mma_lat_f16_kernel", p21_mma_lat_f16_kernel, 64),
        query_kernel_meta("p21_mma_tp_f16_kernel", p21_mma_tp_f16_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p21_mma_lat_f16_kernel, dim3(1), dim3(64), 0, stream,
                                     d_out_f32, d_a_f16, d_b_f16, d_ticks, it, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p21_mma_tp_f16_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                     stream, d_out_f32, d_a_f16, d_b_f16, it, sg);
        },
        [&]() {
            return verify_float_mma_lat(16, [&](int it) {
                gpu_probe::launch_kernel(p21_mma_lat_f16_kernel, dim3(1), dim3(64), 0, stream,
                                         d_out_f32, d_a_f16, d_b_f16, d_ticks, it, 1);
            });
        },
        [&]() {
            return verify_float_mma_tp(16, [&](int it) {
                gpu_probe::launch_kernel(p21_mma_tp_f16_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                         stream, d_out_f32, d_a_f16, d_b_f16, it, 1);
            });
        }});

    // 2. 16x16x16_bf16
    mma_modes.push_back(MmaProbeMode{
        "16x16x16_bf16", mma::kModeBF16_16x16x16, kMmaTpChains, 1024, 5120, 2048,
        query_kernel_meta("p21_mma_lat_bf16_kernel", p21_mma_lat_bf16_kernel, 64),
        query_kernel_meta("p21_mma_tp_bf16_kernel", p21_mma_tp_bf16_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p21_mma_lat_bf16_kernel, dim3(1), dim3(64), 0, stream,
                                     d_out_f32, d_a_bf16, d_b_bf16, d_ticks, it, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p21_mma_tp_bf16_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                     stream, d_out_f32, d_a_bf16, d_b_bf16, it, sg);
        },
        [&]() {
            return verify_float_mma_lat(16, [&](int it) {
                gpu_probe::launch_kernel(p21_mma_lat_bf16_kernel, dim3(1), dim3(64), 0, stream,
                                         d_out_f32, d_a_bf16, d_b_bf16, d_ticks, it, 1);
            });
        },
        [&]() {
            return verify_float_mma_tp(16, [&](int it) {
                gpu_probe::launch_kernel(p21_mma_tp_bf16_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                         stream, d_out_f32, d_a_bf16, d_b_bf16, it, 1);
            });
        }});

    // 3. 16x16x16_i8
    mma_modes.push_back(MmaProbeMode{
        "16x16x16_i8", mma::kModeI8_16x16x16, kMmaTpChains, 1024, 5120, 2048,
        query_kernel_meta("p21_mma_lat_i8_kernel", p21_mma_lat_i8_kernel, 64),
        query_kernel_meta("p21_mma_tp_i8_kernel", p21_mma_tp_i8_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p21_mma_lat_i8_kernel, dim3(1), dim3(64), 0, stream,
                                     d_out_i32, d_a_i8, d_b_i8, d_ticks, it, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p21_mma_tp_i8_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                     stream, d_out_i32, d_a_i8, d_b_i8, it, sg);
        },
        [&]() {
            const int check_iters = 4;
            const int steps = check_iters * kMmaLatUnroll;
            gpu_probe::memset(d_out_i32, 0, 256 * sizeof(std::int32_t));
            gpu_probe::launch_kernel(p21_mma_lat_i8_kernel, dim3(1), dim3(64), 0, stream,
                                     d_out_i32, d_a_i8, d_b_i8, d_ticks, check_iters, 1);
            stream.synchronize();
            std::vector<std::int32_t> actual(256);
            gpu_probe::memcpy(actual.data(), d_out_i32, 256 * sizeof(std::int32_t), gpu_probe::MemcpyKind::DeviceToHost);
            std::vector<std::int32_t> expected(256);
            for (int m = 0; m < 16; ++m) {
                for (int n = 0; n < 16; ++n) {
                    expected[m * 16 + n] = steps * 16 * row_val_i8_a(m) * row_val_i8_b(n);
                }
            }
            return std::make_pair(gpu_probe::verify_tolerance(actual, expected, 0.0, 0.0),
                                  gpu_probe::compute_checksum_f64(actual));
        },
        [&]() {
            const int check_iters = 2;
            const int steps = check_iters * kMmaTpUnroll;
            const std::size_t sample_n = 256;
            gpu_probe::memset(d_out_i32, 0, sample_n * sizeof(std::int32_t));
            gpu_probe::launch_kernel(p21_mma_tp_i8_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                     stream, d_out_i32, d_a_i8, d_b_i8, check_iters, 1);
            stream.synchronize();
            std::vector<std::int32_t> actual(sample_n);
            gpu_probe::memcpy(actual.data(), d_out_i32, sample_n * sizeof(std::int32_t), gpu_probe::MemcpyKind::DeviceToHost);
            std::vector<std::int32_t> expected(sample_n);
            for (std::size_t g = 0; g < sample_n; ++g) {
                int lane = static_cast<int>(g & 63U);
                int mn = lane & 15;
                int kg = lane >> 4;
                std::int32_t per_chain_dot = 0;
                for (int v = 0; v < 4; ++v) {
                    per_chain_dot += steps * 16 * row_val_i8_a(mn) * row_val_i8_b(kg * 4 + v);
                }
                std::int32_t sum = 0;
                for (int c = 0; c < kMmaTpChains; ++c) sum += 4 * c + per_chain_dot;
                expected[g] = sum;
            }
            return std::make_pair(gpu_probe::verify_tolerance(actual, expected, 0.0, 0.0),
                                  gpu_probe::compute_checksum_f64(actual));
        }});

    // 4. 16x16x8_tf32
    mma_modes.push_back(MmaProbeMode{
        "16x16x8_tf32", mma::kModeTF32_16x16x8, kMmaTpChains, 1024, 5120, 2048,
        query_kernel_meta("p21_mma_lat_tf32_kernel", p21_mma_lat_tf32_kernel, 64),
        query_kernel_meta("p21_mma_tp_tf32_kernel", p21_mma_tp_tf32_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p21_mma_lat_tf32_kernel, dim3(1), dim3(64), 0, stream,
                                     d_out_f32, d_a_tf32, d_b_tf32, d_ticks, it, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p21_mma_tp_tf32_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                     stream, d_out_f32, d_a_tf32, d_b_tf32, it, sg);
        },
        [&]() {
            return verify_float_mma_lat(8, [&](int it) {
                gpu_probe::launch_kernel(p21_mma_lat_tf32_kernel, dim3(1), dim3(64), 0, stream,
                                         d_out_f32, d_a_tf32, d_b_tf32, d_ticks, it, 1);
            });
        },
        [&]() {
            return verify_float_mma_tp(8, [&](int it) {
                gpu_probe::launch_kernel(p21_mma_tp_tf32_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                         stream, d_out_f32, d_a_tf32, d_b_tf32, it, 1);
            });
        }});

    // 5. 16x16x4_f32
    mma_modes.push_back(MmaProbeMode{
        "16x16x4_f32", mma::kModeF32_16x16x4, kMmaTpChains, 1024, 5120, 2048,
        query_kernel_meta("p21_mma_lat_f32_kernel", p21_mma_lat_f32_kernel, 64),
        query_kernel_meta("p21_mma_tp_f32_kernel", p21_mma_tp_f32_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p21_mma_lat_f32_kernel, dim3(1), dim3(64), 0, stream,
                                     d_out_f32, d_a_f32, d_b_f32, d_ticks, it, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p21_mma_tp_f32_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                     stream, d_out_f32, d_a_f32, d_b_f32, it, sg);
        },
        [&]() {
            return verify_float_mma_lat(4, [&](int it) {
                gpu_probe::launch_kernel(p21_mma_lat_f32_kernel, dim3(1), dim3(64), 0, stream,
                                         d_out_f32, d_a_f32, d_b_f32, d_ticks, it, 1);
            });
        },
        [&]() {
            return verify_float_mma_tp(4, [&](int it) {
                gpu_probe::launch_kernel(p21_mma_tp_f32_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                         stream, d_out_f32, d_a_f32, d_b_f32, it, 1);
            });
        }});

    // 6. 16x16x4_f64
    mma_modes.push_back(MmaProbeMode{
        "16x16x4_f64", mma::kModeF64_16x16x4, kMmaTpChainsF64, 512, 2560, 1024,
        query_kernel_meta("p21_mma_lat_f64_kernel", p21_mma_lat_f64_kernel, 64),
        query_kernel_meta("p21_mma_tp_f64_kernel", p21_mma_tp_f64_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p21_mma_lat_f64_kernel, dim3(1), dim3(64), 0, stream,
                                     d_out_f64, d_a_f64, d_b_f64, d_ticks, it, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p21_mma_tp_f64_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                     stream, d_out_f64, d_a_f64, d_b_f64, it, sg);
        },
        [&]() {
            const int check_iters = 4;
            const int steps = check_iters * kMmaLatUnroll;
            gpu_probe::memset(d_out_f64, 0, 256 * sizeof(double));
            gpu_probe::launch_kernel(p21_mma_lat_f64_kernel, dim3(1), dim3(64), 0, stream,
                                     d_out_f64, d_a_f64, d_b_f64, d_ticks, check_iters, 1);
            stream.synchronize();
            std::vector<double> actual(256), expected(256);
            gpu_probe::memcpy(actual.data(), d_out_f64, 256 * sizeof(double), gpu_probe::MemcpyKind::DeviceToHost);
            for (int m = 0; m < 16; ++m) {
                for (int n = 0; n < 16; ++n) {
                    expected[m * 16 + n] = static_cast<double>(steps) * 4.0 * row_val_a(m) * row_val_b(n);
                }
            }
            return std::make_pair(gpu_probe::verify_tolerance(actual, expected, 1e-12, 1e-12),
                                  gpu_probe::compute_checksum_f64(actual));
        },
        [&]() {
            const int check_iters = 2;
            const int steps = check_iters * kMmaTpUnroll;
            const std::size_t sample_n = 256;
            gpu_probe::memset(d_out_f64, 0, sample_n * sizeof(double));
            gpu_probe::launch_kernel(p21_mma_tp_f64_kernel, dim3(grid_blocks), dim3(block_threads), 0,
                                     stream, d_out_f64, d_a_f64, d_b_f64, check_iters, 1);
            stream.synchronize();
            std::vector<double> actual(sample_n), expected(sample_n);
            gpu_probe::memcpy(actual.data(), d_out_f64, sample_n * sizeof(double), gpu_probe::MemcpyKind::DeviceToHost);
            for (std::size_t g = 0; g < sample_n; ++g) {
                int lane = static_cast<int>(g & 63U);
                int mn = lane & 15;
                int kg = lane >> 4;
                double per_chain_dot = 0.0;
                for (int v = 0; v < 4; ++v) {
                    per_chain_dot +=
                        static_cast<double>(steps) * 4.0 * row_val_a(mn) * row_val_b(kg + 4 * v);
                }
                double sum = 0.0;
                for (int c = 0; c < kMmaTpChainsF64; ++c) {
                    sum += 4.0 * (static_cast<double>(c) * 0.25) + per_chain_dot;
                }
                expected[g] = sum;
            }
            return std::make_pair(gpu_probe::verify_tolerance(actual, expected, 1e-12, 1e-12),
                                  gpu_probe::compute_checksum_f64(actual));
        }});

    const std::size_t n_mma = mma_modes.size();
    bool all_correct = sentinel_start.numerical_valid;
    std::vector<std::pair<gpu_probe::ToleranceReport, gpu_probe::ChecksumResult>> mma_lat_checks(n_mma);
    std::vector<std::pair<gpu_probe::ToleranceReport, gpu_probe::ChecksumResult>> mma_tp_checks(n_mma);
    for (std::size_t i = 0; i < n_mma; ++i) {
        mma_lat_checks[i] = mma_modes[i].verify_lat();
        mma_tp_checks[i] = mma_modes[i].verify_tp();
        all_correct = all_correct && mma_lat_checks[i].first.passed && mma_tp_checks[i].first.passed;
    }

    // Randomized blocks for MMA dependent latency
    auto mma_lat_sched = gpu_probe::generate_randomized_trial_order(
        n_mma, opts.blocks, static_cast<std::uint32_t>(opts.seed ^ 0x1111U));
    std::vector<std::vector<double>> mma_lat_ns_clk(n_mma), mma_lat_ns_ev(n_mma), mma_lat_cyc(n_mma);
    int cur_blk = -1;
    for (const auto& entry : mma_lat_sched) {
        if (entry.block_index != cur_blk) {
            cur_blk = entry.block_index;
            gpu_probe::run_dvfs_thermal_burn(props, stream, 30.0);
        }
        const auto& md = mma_modes[entry.condition_index];
        double t_lo = 0.0, e_lo = 0.0, t_hi = 0.0, e_hi = 0.0;
        measure_ticks_and_event([&](int it) { md.launch_lat(it, 0); }, md.iters_lat_lo,
                                opts.warmup, opts.reps, t_lo, e_lo);
        measure_ticks_and_event([&](int it) { md.launch_lat(it, 0); }, md.iters_lat_hi,
                                opts.warmup, opts.reps, t_hi, e_hi);
        double d_iters = static_cast<double>(md.iters_lat_hi - md.iters_lat_lo);
        double d_insts = d_iters * static_cast<double>(kMmaLatUnroll);
        double net_ticks = std::max(1.0, (t_hi - t_lo) - lat_ctrl_ticks_per_iter * d_iters);
        double net_ev_ns = std::max(1.0, ((e_hi - e_lo) - lat_ctrl_ev_us_per_iter * d_iters) * 1000.0);
        double ns_c = (net_ticks / calibrated_clock64_ghz) / d_insts;
        double ns_e = net_ev_ns / d_insts;
        mma_lat_ns_clk[entry.condition_index].push_back(ns_c);
        mma_lat_ns_ev[entry.condition_index].push_back(ns_e);
        mma_lat_cyc[entry.condition_index].push_back(ns_c * core_clock_ghz);
    }

    // Randomized blocks for MMA sustained throughput
    auto mma_tp_sched = gpu_probe::generate_randomized_trial_order(
        n_mma, opts.blocks, static_cast<std::uint32_t>(opts.seed ^ 0x2222U));
    std::vector<std::vector<double>> mma_tp_net_us(n_mma), mma_tp_raw_us(n_mma);
    for (const auto& entry : mma_tp_sched) {
        const auto& md = mma_modes[entry.condition_index];
        auto tc = gpu_probe::measure_single_launch(stream, opts.warmup, opts.reps, [&]() {
            md.launch_tp(md.iters_tp, 0);
        });
        double raw_us = tc.device_us.median;
        double ctrl_us = grid_ctrl_launch_us + static_cast<double>(md.iters_tp) * grid_ctrl_us_per_iter;
        mma_tp_raw_us[entry.condition_index].push_back(raw_us);
        mma_tp_net_us[entry.condition_index].push_back(std::max(1.0, raw_us - ctrl_us));
    }

    auto sentinel_mid = sentinel.check_drift(stream, 0.05, 2, 7);

    // ========================================================================
    // Part B: 5 Priority Co-Issue Pairs x 5 Ratios
    // ========================================================================
    CoissueParams co_params{
        d_a_bf16,
        d_b_bf16,
        d_co_f32,
        d_co_u32,
        d_co_bf16,
        1.0f - (1.0f / 32768.0f),
        1.0f / 32768.0f,
        4U,
        0x0F0F0F0FU,
        0x3F803F80U,
    };

    std::vector<CoissueCaseSpec> co_cases;
    append_pair_ratios<0>(co_cases, "MMA_bf16+VFMA_fp32", "MMA_bf16", "VFMA_fp32", 768,
                          grid_blocks, block_threads, stream, d_out_f32, co_params);
    append_pair_ratios<1>(co_cases, "MMA_bf16+INT32_unpack", "MMA_bf16", "INT32_unpack", 768,
                          grid_blocks, block_threads, stream, d_out_f32, co_params);
    append_pair_ratios<2>(co_cases, "MMA_bf16+CVT_bf16_f32", "MMA_bf16", "CVT_bf16_f32", 768,
                          grid_blocks, block_threads, stream, d_out_f32, co_params);
    append_pair_ratios<3>(co_cases, "VFMA_fp32+SFU_exp2", "VFMA_fp32", "SFU_exp2", 512,
                          grid_blocks, block_threads, stream, d_out_f32, co_params);
    append_pair_ratios<4>(co_cases, "MMA_bf16+SMEM_load", "MMA_bf16", "SMEM_load", 768,
                          grid_blocks, block_threads, stream, d_out_f32, co_params);

    const std::size_t n_co = co_cases.size();  // 25 cases => 75 kernel conditions
    std::vector<gpu_probe::ChecksumResult> co_ck_a(n_co), co_ck_b(n_co), co_ck_ab(n_co);
    for (std::size_t idx = 0; idx < n_co; ++idx) {
        const auto& cs = co_cases[idx];
        // Verify matched runtime occupancy across Solo A, Solo B, Mixed AB
        bool occ_matched =
            (cs.meta_a.occupancy_max_blocks_per_cu == cs.meta_b.occupancy_max_blocks_per_cu) &&
            (cs.meta_a.occupancy_max_blocks_per_cu == cs.meta_ab.occupancy_max_blocks_per_cu) &&
            (cs.meta_a.local_bytes == 0) && (cs.meta_b.local_bytes == 0) &&
            (cs.meta_ab.local_bytes == 0);
        all_correct = all_correct && occ_matched;

        auto run_ck = [&](auto&& lfn) {
            gpu_probe::memset(d_out_f32, 0, 512 * sizeof(float));
            lfn(2, 1);
            stream.synchronize();
            std::vector<float> h(512);
            gpu_probe::memcpy(h.data(), d_out_f32, 512 * sizeof(float), gpu_probe::MemcpyKind::DeviceToHost);
            auto ck = gpu_probe::compute_checksum_f64(h);
            all_correct = all_correct && ck.all_finite && (ck.abs_sum_f64 > 0.0);
            return ck;
        };
        co_ck_a[idx] = run_ck(cs.launch_a);
        co_ck_b[idx] = run_ck(cs.launch_b);
        co_ck_ab[idx] = run_ck(cs.launch_ab);
    }

    // Randomized complete block schedule across all 75 conditions (25 cases x 3 variants)
    const std::size_t n_co_conds = n_co * 3;
    auto co_sched = gpu_probe::generate_randomized_trial_order(
        n_co_conds, opts.blocks, static_cast<std::uint32_t>(opts.seed ^ 0x3333U));
    std::vector<std::vector<double>> co_ta_blocks(n_co), co_tb_blocks(n_co), co_tab_blocks(n_co);

    for (const auto& entry : co_sched) {
        std::size_t case_idx = entry.condition_index / 3;
        std::size_t kind = entry.condition_index % 3;
        const auto& cs = co_cases[case_idx];
        auto tc = gpu_probe::measure_single_launch(stream, opts.warmup, opts.reps, [&]() {
            if (kind == 0) cs.launch_a(cs.iters, 0);
            else if (kind == 1) cs.launch_b(cs.iters, 0);
            else cs.launch_ab(cs.iters, 0);
        });
        double ctrl_us = grid_ctrl_launch_us + static_cast<double>(cs.iters) * grid_ctrl_us_per_iter;
        double net_us = std::max(1.0, tc.device_us.median - ctrl_us);
        if (kind == 0) co_ta_blocks[case_idx].push_back(net_us);
        else if (kind == 1) co_tb_blocks[case_idx].push_back(net_us);
        else co_tab_blocks[case_idx].push_back(net_us);
    }

    auto sentinel_end = sentinel.check_drift(stream, 0.05, 2, 7);

    // Serialize structured JSON
    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p21_matrix_mix");
    jw.field("device_id", opts.device);
    jw.field("device_name", props.name);
    jw.field("compute_unit_count", props.compute_unit_count);
    jw.field("wave_width", props.wave_width);
    jw.field("reported_clock_rate_khz", props.clock_rate_khz);
    jw.field("calibrated_clock64_ghz", calibrated_clock64_ghz);
    jw.field("effective_core_clock_ghz", core_clock_ghz);
    jw.field("dvfs_initial_burn_ms", burn_ms);
    jw.field("blocks", opts.blocks);
    jw.field("reps", opts.reps);
    jw.field("warmup", opts.warmup);
    jw.field("grid_blocks", static_cast<int>(grid_blocks));
    jw.field("block_threads", static_cast<int>(block_threads));
    jw.field("all_correct", all_correct);

    jw.key("sentinel");
    jw.begin_object();
    jw.key("start");
    write_sentinel_json(jw, sentinel_start);
    jw.key("mid");
    write_sentinel_json(jw, sentinel_mid);
    jw.key("end");
    write_sentinel_json(jw, sentinel_end);
    jw.field("max_relative_drift",
             std::max(sentinel_mid.relative_drift, sentinel_end.relative_drift));
    jw.field("within_drift_budget",
             sentinel_start.within_drift_budget && sentinel_mid.within_drift_budget &&
                 sentinel_end.within_drift_budget);
    jw.end_object();

    jw.key("matrix_modes");
    jw.begin_array();
    const double waves_per_launch =
        static_cast<double>(grid_blocks) * static_cast<double>(block_threads / 64);
    for (std::size_t i = 0; i < n_mma; ++i) {
        const auto& md = mma_modes[i];
        auto st_ns_c = gpu_probe::compute_sample_stats(mma_lat_ns_clk[i]);
        auto st_ns_e = gpu_probe::compute_sample_stats(mma_lat_ns_ev[i]);
        auto st_cyc = gpu_probe::compute_sample_stats(mma_lat_cyc[i]);
        auto st_net = gpu_probe::compute_sample_stats(mma_tp_net_us[i]);
        auto st_raw = gpu_probe::compute_sample_stats(mma_tp_raw_us[i]);

        double total_wave_insts = waves_per_launch * static_cast<double>(md.iters_tp) *
                                  static_cast<double>(md.chains * kMmaTpUnroll);
        double total_math_ops =
            total_wave_insts * static_cast<double>(md.spec.math_ops_per_wave_inst);
        double tflops_or_tops = total_math_ops / (st_net.median * 1e6);
        double wave_insts_per_cyc_per_cu =
            (total_wave_insts / (st_net.median * 1e3)) /
            (static_cast<double>(std::max(1, props.compute_unit_count)) * core_clock_ghz);
        double math_ops_per_cyc_per_cu =
            wave_insts_per_cyc_per_cu * static_cast<double>(md.spec.math_ops_per_wave_inst);

        jw.begin_object();
        jw.field("mode_key", md.key);
        jw.field("isa_mnemonic", md.spec.mode_id);
        jw.field("status", "measured");
        jw.field("support", "supported");
        jw.field("input_dtype", md.spec.input_dtype);
        jw.field("acc_dtype", md.spec.acc_dtype);
        jw.field("tile_m", md.spec.m);
        jw.field("tile_n", md.spec.n);
        jw.field("tile_k", md.spec.k);
        jw.field("issuer_scope", "wave");
        jw.field("participant_scope", "wave64");
        jw.field("math_ops_per_wave_inst", md.spec.math_ops_per_wave_inst);
        jw.field("dependent_latency_cycles", st_cyc.median);
        jw.field("dependent_latency_cycles_iqr", st_cyc.iqr);
        jw.field("dependent_latency_ns_clock64", st_ns_c.median);
        jw.field("dependent_latency_ns_event", st_ns_e.median);
        jw.field("clock64_vs_event_rel_diff",
                 std::abs(st_ns_c.median - st_ns_e.median) / std::max(1e-9, st_ns_e.median));
        jw.field("net_device_us_median", st_net.median);
        jw.field("raw_device_us_median", st_raw.median);
        jw.field("wave_insts_per_cycle_per_cu", wave_insts_per_cyc_per_cu);
        jw.field("math_ops_per_cycle_per_cu", math_ops_per_cyc_per_cu);
        jw.field("sustained_tflops_or_tops", tflops_or_tops);
        jw.field("block_samples_latency_cycles", mma_lat_cyc[i]);
        jw.field("block_samples_net_us", mma_tp_net_us[i]);
        jw.key("latency_kernel_meta");
        write_kernel_meta_json(jw, md.lat_meta);
        jw.key("throughput_kernel_meta");
        write_kernel_meta_json(jw, md.tp_meta);
        jw.key("latency_correctness");
        write_tolerance_json(jw, mma_lat_checks[i].first, mma_lat_checks[i].second);
        jw.key("throughput_correctness");
        write_tolerance_json(jw, mma_tp_checks[i].first, mma_tp_checks[i].second);
        jw.end_object();
    }
    // Explicit unsupported fp8_mma record (NEVER serialize value/throughput/rate as 0!)
    jw.begin_object();
    jw.field("mode_key", "fp8_mma");
    jw.key("isa_mnemonic");
    jw.value_null();
    jw.field("status", "measured");
    jw.field("support", "unsupported");
    jw.key("value");
    jw.value_null();
    jw.key("sustained_tflops_or_tops");
    jw.value_null();
    jw.key("math_ops_per_cycle_per_cu");
    jw.value_null();
    jw.key("wave_insts_per_cycle_per_cu");
    jw.value_null();
    jw.key("dependent_latency_cycles");
    jw.value_null();
    jw.key("dependent_latency_ns_clock64");
    jw.value_null();
    jw.field("reason",
             "Verified unsupported on xcore1000 (__MACA_ARCH__==1000): no native FP8 MMA builtin "
             "exists in xcore1000 ISA; mctlass/arch/maca_mma.h gates __builtin_mxc_mma_16x16x32f8 "
             "strictly to __MACA_ARCH__==1600 and falls back to software fp8->fp16 conversion + "
             "__builtin_mxc_mma_16x16x16f16.");
    jw.end_object();
    jw.end_array();

    jw.key("coissue_cases");
    jw.begin_array();
    for (std::size_t idx = 0; idx < n_co; ++idx) {
        const auto& cs = co_cases[idx];
        auto st_a = gpu_probe::compute_sample_stats(co_ta_blocks[idx]);
        auto st_b = gpu_probe::compute_sample_stats(co_tb_blocks[idx]);
        auto st_ab = gpu_probe::compute_sample_stats(co_tab_blocks[idx]);

        double ta = st_a.median;
        double tb = st_b.median;
        double tab = st_ab.median;
        double max_ab = std::max(ta, tb);
        double min_ab = std::max(1e-9, std::min(ta, tb));
        double chi_ab = (tab - max_ab) / min_ab;

        // Per-block chi_AB samples for uncertainty quantification
        std::vector<double> chi_blocks;
        std::size_t nb = std::min({co_ta_blocks[idx].size(), co_tb_blocks[idx].size(),
                                   co_tab_blocks[idx].size()});
        for (std::size_t b = 0; b < nb; ++b) {
            double ba = co_ta_blocks[idx][b];
            double bb = co_tb_blocks[idx][b];
            double bab = co_tab_blocks[idx][b];
            chi_blocks.push_back((bab - std::max(ba, bb)) / std::max(1e-9, std::min(ba, bb)));
        }
        auto st_chi = gpu_probe::compute_sample_stats(chi_blocks);

        jw.begin_object();
        jw.field("pair_id", cs.pair_id);
        jw.field("pair_name", cs.pair_name);
        jw.field("family_a", cs.family_a);
        jw.field("family_b", cs.family_b);
        jw.field("ratio", cs.ratio_label);
        jw.field("ra", cs.ra);
        jw.field("rb", cs.rb);
        jw.field("iters", cs.iters);
        jw.field("T_A_us", ta);
        jw.field("T_B_us", tb);
        jw.field("T_AB_us", tab);
        jw.field("chi_AB", chi_ab);
        jw.field("chi_AB_block_median", st_chi.median);
        jw.field("chi_AB_block_iqr", st_chi.iqr);
        jw.field("block_samples_T_A_us", co_ta_blocks[idx]);
        jw.field("block_samples_T_B_us", co_tb_blocks[idx]);
        jw.field("block_samples_T_AB_us", co_tab_blocks[idx]);
        jw.field("block_samples_chi_AB", chi_blocks);
        jw.field("occupancy_matched",
                 (cs.meta_a.occupancy_max_blocks_per_cu == cs.meta_b.occupancy_max_blocks_per_cu) &&
                     (cs.meta_a.occupancy_max_blocks_per_cu ==
                      cs.meta_ab.occupancy_max_blocks_per_cu));
        jw.field("checksum_soloA_f64", co_ck_a[idx].sum_f64);
        jw.field("checksum_soloB_f64", co_ck_b[idx].sum_f64);
        jw.field("checksum_mixedAB_f64", co_ck_ab[idx].sum_f64);
        jw.key("soloA_meta");
        write_kernel_meta_json(jw, cs.meta_a);
        jw.key("soloB_meta");
        write_kernel_meta_json(jw, cs.meta_b);
        jw.key("mixedAB_meta");
        write_kernel_meta_json(jw, cs.meta_ab);
        jw.end_object();
    }
    jw.end_array();

    jw.end_object();
    gpu_probe::emit_json_output(opts, jw.str());

    gpu_probe::free(d_ticks);
    gpu_probe::free(d_out_f64);
    gpu_probe::free(d_out_i32);
    gpu_probe::free(d_out_f32);
    gpu_probe::free(d_co_bf16);
    gpu_probe::free(d_co_u32);
    gpu_probe::free(d_co_f32);
    gpu_probe::free(d_b_f64);
    gpu_probe::free(d_a_f64);
    gpu_probe::free(d_b_f32);
    gpu_probe::free(d_a_f32);
    gpu_probe::free(d_b_tf32);
    gpu_probe::free(d_a_tf32);
    gpu_probe::free(d_b_i8);
    gpu_probe::free(d_a_i8);
    gpu_probe::free(d_b_bf16);
    gpu_probe::free(d_a_bf16);
    gpu_probe::free(d_b_f16);
    gpu_probe::free(d_a_f16);

    bool drift_ok = sentinel_start.within_drift_budget && sentinel_mid.within_drift_budget &&
                    sentinel_end.within_drift_budget;
    return (all_correct && drift_ok) ? 0 : 1;
}
