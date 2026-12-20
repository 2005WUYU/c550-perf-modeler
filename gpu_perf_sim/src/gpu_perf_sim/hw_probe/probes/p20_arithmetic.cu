// Probe P20 — Arithmetic Instruction Latency & Sustained Throughput (Fields 15–16)
// Measures:
//   Field 15 (`instruction_latency`): Single-wave 1-chain dependent latency (cycles & ns)
//     via loop-difference (I_hi - I_lo) minus matched empty loop control, using calibrated
//     `device_clock64()` cross-checked against GPU hardware events across 3 randomized blocks.
//   Field 16 (`instruction_rate`): Full-grid chip-wide sustained throughput (ops/cycle/CU &
//     TFLOP/s or TOP/s) with 8 independent chains per lane across 3 randomized blocks.
// Families:
//   fp32_fma, fp16x2_fma, bf16_fma, bf16_cvt_fp32, int32_add, int32_mul,
//   int32_bit_unpack, cvt_f16_to_f32, cvt_bf16_to_f32, sfu_exp2, sfu_rsqrt, sfu_tanh.

#include "gpu_perf_sim/hw_probe/adapters/maca.hpp"
#include "gpu_perf_sim/hw_probe/common/harness.hpp"
#include "gpu_perf_sim/hw_probe/common/measurement.hpp"
#include "gpu_perf_sim/hw_probe/common/validation.hpp"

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

namespace {

// Zero-instruction register optimization barrier preventing LLVM InstCombine / CSE / LICM
// from folding integer chains or idempotent type conversions under -O3.
template <typename T>
__device__ __forceinline__ void opaque_reg(T& val) {
    asm volatile("" : "+r"(val));
}

constexpr int kLatUnroll = 32;
constexpr int kTpChains = 8;
constexpr int kTpUnroll = 16;  // kTpChains * kTpUnroll = 128 ops/lane/iter

// Host helper: exact FP16 <-> FP32 bit conversions (IEEE-754 binary16 RNE)
inline std::uint16_t float_to_fp16_bits_rne(float f) noexcept {
    std::uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    std::uint32_t sign = (x >> 16) & 0x8000U;
    std::int32_t exp = static_cast<std::int32_t>((x >> 23) & 0xFFU) - 127 + 15;
    std::uint32_t mant = x & 0x007FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x00800000U;
        int shift = 14 - exp;
        std::uint32_t half_mant = mant >> shift;
        std::uint32_t rem = mant & ((1U << shift) - 1U);
        std::uint32_t halfway = 1U << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_mant & 1U))) half_mant++;
        return static_cast<std::uint16_t>(sign | half_mant);
    } else if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    std::uint32_t half_mant = mant >> 13;
    std::uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (half_mant & 1U))) {
        half_mant++;
        if (half_mant == 0x0400U) {
            half_mant = 0;
            exp++;
            if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00U);
        }
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | half_mant);
}

inline float fp16_bits_to_float(std::uint16_t h) noexcept {
    std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
    std::uint32_t exp = (h >> 10) & 0x1FU;
    std::uint32_t mant = h & 0x03FFU;
    std::uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFU;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

// ============================================================================
// 0. Empty Loop Controls (Single-Wave Latency & Full-Grid Throughput)
// ============================================================================

__global__ __launch_bounds__(64) void p20_lat_control_kernel(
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
    if (tid == 0) {
        ticks_out[0] = t1 - t0;
    }
    gpu_probe::anti_dce_conditional_sink(&out[tid], acc, sink_gate);
}

__global__ __launch_bounds__(256) void p20_tp_control_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    int iters,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = in[gid & 4095U];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        opaque_reg(acc);
    }
    gpu_probe::anti_dce_conditional_sink(&out[gid], acc, sink_gate);
}

// ============================================================================
// 1. fp32_fma
// ============================================================================

__global__ __launch_bounds__(64) void p20_lat_fp32_fma_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    float alpha,
    float beta,
    int sink_gate) {
    const int tid = threadIdx.x;
    float x = in[tid];
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kLatUnroll; ++u) {
            x = x * alpha + beta;
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (tid == 0) ticks_out[0] = t1 - t0;
    gpu_probe::anti_dce_conditional_sink(&out[tid], x, sink_gate);
}

__global__ __launch_bounds__(256) void p20_tp_fp32_fma_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    int iters,
    float alpha,
    float beta,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    float x[kTpChains];
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) {
        x[c] = in[(gid + c * 64U) & 4095U];
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kTpUnroll; ++u) {
            #pragma unroll
            for (int c = 0; c < kTpChains; ++c) {
                x[c] = x[c] * alpha + beta;
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) sum += x[c];
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// ============================================================================
// 2. fp16x2_fma (packed half2)
// ============================================================================

__global__ __launch_bounds__(64) void p20_lat_fp16x2_fma_kernel(
    float* __restrict__ out,
    const std::uint32_t* __restrict__ in_h2,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    std::uint32_t alpha_h2_bits,
    std::uint32_t beta_h2_bits,
    int sink_gate) {
    const int tid = threadIdx.x;
    std::uint32_t raw = in_h2[tid];
    __half2 x = *reinterpret_cast<const __half2*>(&raw);
    __half2 a = *reinterpret_cast<const __half2*>(&alpha_h2_bits);
    __half2 b = *reinterpret_cast<const __half2*>(&beta_h2_bits);
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kLatUnroll; ++u) {
            x = __hfma2(x, a, b);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (tid == 0) ticks_out[0] = t1 - t0;
    float res = __half2float(x.x) + __half2float(x.y);
    gpu_probe::anti_dce_conditional_sink(&out[tid], res, sink_gate);
}

__global__ __launch_bounds__(256) void p20_tp_fp16x2_fma_kernel(
    float* __restrict__ out,
    const std::uint32_t* __restrict__ in_h2,
    int iters,
    std::uint32_t alpha_h2_bits,
    std::uint32_t beta_h2_bits,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    __half2 a = *reinterpret_cast<const __half2*>(&alpha_h2_bits);
    __half2 b = *reinterpret_cast<const __half2*>(&beta_h2_bits);
    __half2 x[kTpChains];
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) {
        std::uint32_t raw = in_h2[(gid + c * 64U) & 4095U];
        x[c] = *reinterpret_cast<const __half2*>(&raw);
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kTpUnroll; ++u) {
            #pragma unroll
            for (int c = 0; c < kTpChains; ++c) {
                x[c] = __hfma2(x[c], a, b);
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) {
        sum += __half2float(x[c].x) + __half2float(x[c].y);
    }
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// ============================================================================
// 3. bf16_fma
// ============================================================================

__global__ __launch_bounds__(64) void p20_lat_bf16_fma_kernel(
    float* __restrict__ out,
    const std::uint16_t* __restrict__ in_bf16,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    std::uint16_t alpha_bf_bits,
    std::uint16_t beta_bf_bits,
    int sink_gate) {
    const int tid = threadIdx.x;
    __maca_bfloat16 x = __ushort_as_bfloat16(in_bf16[tid]);
    __maca_bfloat16 a = __ushort_as_bfloat16(alpha_bf_bits);
    __maca_bfloat16 b = __ushort_as_bfloat16(beta_bf_bits);
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kLatUnroll; ++u) {
            x = __hfma(x, a, b);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (tid == 0) ticks_out[0] = t1 - t0;
    gpu_probe::anti_dce_conditional_sink(&out[tid], __bfloat162float(x), sink_gate);
}

__global__ __launch_bounds__(256) void p20_tp_bf16_fma_kernel(
    float* __restrict__ out,
    const std::uint16_t* __restrict__ in_bf16,
    int iters,
    std::uint16_t alpha_bf_bits,
    std::uint16_t beta_bf_bits,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    __maca_bfloat16 a = __ushort_as_bfloat16(alpha_bf_bits);
    __maca_bfloat16 b = __ushort_as_bfloat16(beta_bf_bits);
    __maca_bfloat16 x[kTpChains];
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) {
        x[c] = __ushort_as_bfloat16(in_bf16[(gid + c * 64U) & 4095U]);
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kTpUnroll; ++u) {
            #pragma unroll
            for (int c = 0; c < kTpChains; ++c) {
                x[c] = __hfma(x[c], a, b);
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) sum += __bfloat162float(x[c]);
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// ============================================================================
// 4. bf16_cvt_fp32 (FP32 -> BF16 RNE -> FP32 round-trip conversion)
// ============================================================================

__global__ __launch_bounds__(64) void p20_lat_bf16_cvt_fp32_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    int sink_gate) {
    const int tid = threadIdx.x;
    float x = in[tid];
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kLatUnroll; ++u) {
            unsigned short bf = __builtin_mxc_cvt_f32tobf16(x);
            opaque_reg(bf);
            x = __builtin_mxc_bf16_to_f32(bf);
            opaque_reg(x);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (tid == 0) ticks_out[0] = t1 - t0;
    gpu_probe::anti_dce_conditional_sink(&out[tid], x, sink_gate);
}

__global__ __launch_bounds__(256) void p20_tp_bf16_cvt_fp32_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    int iters,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    float src[kTpChains];
    float dst[kTpChains];
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) {
        src[c] = in[(gid + c * 64U) & 4095U];
        dst[c] = 0.0f;
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kTpUnroll; ++u) {
            #pragma unroll
            for (int c = 0; c < kTpChains; ++c) {
                opaque_reg(src[c]);
                unsigned short bf = __builtin_mxc_cvt_f32tobf16(src[c]);
                opaque_reg(bf);
                dst[c] = __builtin_mxc_bf16_to_f32(bf);
                opaque_reg(dst[c]);
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) sum += dst[c];
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// ============================================================================
// 5. int32_add
// ============================================================================

__global__ __launch_bounds__(64) void p20_lat_int32_add_kernel(
    std::uint32_t* __restrict__ out,
    const std::uint32_t* __restrict__ in,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    std::uint32_t inc,
    int sink_gate) {
    const int tid = threadIdx.x;
    std::uint32_t u = in[tid];
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kLatUnroll; ++k) {
            u = u + inc;
            opaque_reg(u);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (tid == 0) ticks_out[0] = t1 - t0;
    gpu_probe::anti_dce_conditional_sink(&out[tid], u, sink_gate);
}

__global__ __launch_bounds__(256) void p20_tp_int32_add_kernel(
    std::uint32_t* __restrict__ out,
    const std::uint32_t* __restrict__ in,
    int iters,
    std::uint32_t inc,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t u[kTpChains];
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) {
        u[c] = in[(gid + c * 64U) & 4095U];
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kTpUnroll; ++k) {
            #pragma unroll
            for (int c = 0; c < kTpChains; ++c) {
                u[c] = u[c] + inc;
                opaque_reg(u[c]);
            }
        }
    }
    std::uint32_t acc = 0U;
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) acc ^= u[c];
    gpu_probe::anti_dce_conditional_sink(&out[gid], acc, sink_gate);
}

// ============================================================================
// 6. int32_mul
// ============================================================================

__global__ __launch_bounds__(64) void p20_lat_int32_mul_kernel(
    std::uint32_t* __restrict__ out,
    const std::uint32_t* __restrict__ in,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    std::uint32_t mult,
    int sink_gate) {
    const int tid = threadIdx.x;
    std::uint32_t u = in[tid] | 1U;
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kLatUnroll; ++k) {
            u = u * mult;
            opaque_reg(u);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (tid == 0) ticks_out[0] = t1 - t0;
    gpu_probe::anti_dce_conditional_sink(&out[tid], u, sink_gate);
}

__global__ __launch_bounds__(256) void p20_tp_int32_mul_kernel(
    std::uint32_t* __restrict__ out,
    const std::uint32_t* __restrict__ in,
    int iters,
    std::uint32_t mult,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t u[kTpChains];
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) {
        u[c] = in[(gid + c * 64U) & 4095U] | 1U;
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kTpUnroll; ++k) {
            #pragma unroll
            for (int c = 0; c < kTpChains; ++c) {
                u[c] = u[c] * mult;
                opaque_reg(u[c]);
            }
        }
    }
    std::uint32_t acc = 0U;
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) acc ^= u[c];
    gpu_probe::anti_dce_conditional_sink(&out[gid], acc, sink_gate);
}

// ============================================================================
// 7. int32_bit_unpack (W4A16 shift + mask + extract/bias: shr_b32 + and_b32 + xor_b32)
// ============================================================================

__global__ __launch_bounds__(64) void p20_lat_int32_bit_unpack_kernel(
    std::uint32_t* __restrict__ out,
    const std::uint32_t* __restrict__ in,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    std::uint32_t shift_amt,
    std::uint32_t mask_val,
    std::uint32_t bias_val,
    int sink_gate) {
    const int tid = threadIdx.x;
    std::uint32_t u = in[tid];
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kLatUnroll; ++k) {
            u = ((u >> shift_amt) & mask_val) ^ bias_val;
            opaque_reg(u);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (tid == 0) ticks_out[0] = t1 - t0;
    gpu_probe::anti_dce_conditional_sink(&out[tid], u, sink_gate);
}

__global__ __launch_bounds__(256) void p20_tp_int32_bit_unpack_kernel(
    std::uint32_t* __restrict__ out,
    const std::uint32_t* __restrict__ in,
    int iters,
    std::uint32_t shift_amt,
    std::uint32_t mask_val,
    std::uint32_t bias_val,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t u[kTpChains];
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) {
        u[c] = in[(gid + c * 64U) & 4095U];
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kTpUnroll; ++k) {
            #pragma unroll
            for (int c = 0; c < kTpChains; ++c) {
                u[c] = ((u[c] >> shift_amt) & mask_val) ^ bias_val;
                opaque_reg(u[c]);
            }
        }
    }
    std::uint32_t acc = 0U;
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) acc ^= u[c];
    gpu_probe::anti_dce_conditional_sink(&out[gid], acc, sink_gate);
}

// ============================================================================
// 8. cvt_f16_to_f32 (pure `cvt_f16tof32`)
// ============================================================================

__global__ __launch_bounds__(64) void p20_lat_cvt_f16_to_f32_kernel(
    float* __restrict__ out,
    const std::uint16_t* __restrict__ in_f16,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    int sink_gate) {
    const int tid = threadIdx.x;
    std::uint32_t raw0 = static_cast<std::uint32_t>(in_f16[tid]);
    std::uint32_t bits = raw0;
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kLatUnroll; ++k) {
            float f = __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
            bits = __float_as_uint(f);
            opaque_reg(bits);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (tid == 0) ticks_out[0] = t1 - t0;
    if (sink_gate != 0) {
        float first_val = __half2float(__ushort_as_half(static_cast<unsigned short>(raw0)));
        out[tid] = first_val + __uint_as_float(bits);
    }
}

__global__ __launch_bounds__(256) void p20_tp_cvt_f16_to_f32_kernel(
    float* __restrict__ out,
    const std::uint16_t* __restrict__ in_f16,
    int iters,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t src[kTpChains];
    float dst[kTpChains];
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) {
        src[c] = static_cast<std::uint32_t>(in_f16[(gid + c * 64U) & 4095U]);
        dst[c] = 0.0f;
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kTpUnroll; ++k) {
            #pragma unroll
            for (int c = 0; c < kTpChains; ++c) {
                opaque_reg(src[c]);
                float f = __half2float(__ushort_as_half(static_cast<unsigned short>(src[c])));
                opaque_reg(f);
                dst[c] = f;
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) sum += dst[c];
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// ============================================================================
// 9. cvt_bf16_to_f32 (pure BF16 -> FP32 up-conversion)
// ============================================================================

__global__ __launch_bounds__(64) void p20_lat_cvt_bf16_to_f32_kernel(
    float* __restrict__ out,
    const std::uint16_t* __restrict__ in_bf16,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    int sink_gate) {
    const int tid = threadIdx.x;
    std::uint32_t raw0 = static_cast<std::uint32_t>(in_bf16[tid]);
    std::uint32_t bits = raw0;
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kLatUnroll; ++k) {
            float f = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(bits)));
            bits = __float_as_uint(f);
            opaque_reg(bits);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (tid == 0) ticks_out[0] = t1 - t0;
    if (sink_gate != 0) {
        float first_val = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(raw0)));
        out[tid] = first_val + __uint_as_float(bits);
    }
}

__global__ __launch_bounds__(256) void p20_tp_cvt_bf16_to_f32_kernel(
    float* __restrict__ out,
    const std::uint16_t* __restrict__ in_bf16,
    int iters,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t src[kTpChains];
    float dst[kTpChains];
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) {
        src[c] = static_cast<std::uint32_t>(in_bf16[(gid + c * 64U) & 4095U]);
        dst[c] = 0.0f;
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kTpUnroll; ++k) {
            #pragma unroll
            for (int c = 0; c < kTpChains; ++c) {
                opaque_reg(src[c]);
                float f = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(src[c])));
                opaque_reg(f);
                dst[c] = f;
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) sum += dst[c];
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// ============================================================================
// 10. sfu_exp2 (native `exp_f32 rX, neg(rX)` stable contraction to ~0.64118574)
// ============================================================================

__global__ __launch_bounds__(64) void p20_lat_sfu_exp2_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    int sink_gate) {
    const int tid = threadIdx.x;
    float x = in[tid];
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kLatUnroll; ++k) {
            x = __builtin_exp2f(-x);
            opaque_reg(x);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (tid == 0) ticks_out[0] = t1 - t0;
    gpu_probe::anti_dce_conditional_sink(&out[tid], x, sink_gate);
}

__global__ __launch_bounds__(256) void p20_tp_sfu_exp2_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    int iters,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    float x[kTpChains];
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) {
        x[c] = in[(gid + c * 64U) & 4095U];
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kTpUnroll; ++k) {
            #pragma unroll
            for (int c = 0; c < kTpChains; ++c) {
                x[c] = __builtin_exp2f(-x[c]);
                opaque_reg(x[c]);
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) sum += x[c];
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// ============================================================================
// 11. sfu_rsqrt (native `rsq_f32` stable contraction to 1.0)
// ============================================================================

__global__ __launch_bounds__(64) void p20_lat_sfu_rsqrt_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    int sink_gate) {
    const int tid = threadIdx.x;
    float x = in[tid];
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kLatUnroll; ++k) {
            x = __builtin_mxc_rsqf(x);
            opaque_reg(x);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (tid == 0) ticks_out[0] = t1 - t0;
    gpu_probe::anti_dce_conditional_sink(&out[tid], x, sink_gate);
}

__global__ __launch_bounds__(256) void p20_tp_sfu_rsqrt_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    int iters,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    float x[kTpChains];
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) {
        x[c] = in[(gid + c * 64U) & 4095U];
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kTpUnroll; ++k) {
            #pragma unroll
            for (int c = 0; c < kTpChains; ++c) {
                x[c] = __builtin_mxc_rsqf(x[c]);
                opaque_reg(x[c]);
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) sum += x[c];
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
}

// ============================================================================
// 12. sfu_tanh (inline fast `tanhf` transcendental)
// ============================================================================

__global__ __launch_bounds__(64) void p20_lat_sfu_tanh_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    std::uint64_t* __restrict__ ticks_out,
    int iters,
    int sink_gate) {
    const int tid = threadIdx.x;
    float x = in[tid];
    gpu_probe::sync_threads();
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kLatUnroll; ++k) {
            x = tanhf(x);
            opaque_reg(x);
        }
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    if (tid == 0) ticks_out[0] = t1 - t0;
    gpu_probe::anti_dce_conditional_sink(&out[tid], x, sink_gate);
}

__global__ __launch_bounds__(256) void p20_tp_sfu_tanh_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    int iters,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    float x[kTpChains];
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) {
        x[c] = in[(gid + c * 64U) & 4095U];
    }
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < kTpUnroll; ++k) {
            #pragma unroll
            for (int c = 0; c < kTpChains; ++c) {
                x[c] = tanhf(x[c]);
                opaque_reg(x[c]);
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < kTpChains; ++c) sum += x[c];
    gpu_probe::anti_dce_conditional_sink(&out[gid], sum, sink_gate);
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
KernelRuntimeMeta query_kernel_meta(const char* name, KernelFn fn, int block_threads) {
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

}  // namespace

int main(int argc, char** argv) {
    auto opts = gpu_probe::parse_cli(argc, argv);
    gpu_probe::set_device(opts.device);
    auto props = gpu_probe::get_device_properties(opts.device);
    gpu_probe::Stream stream;

    // 1. DVFS thermal stabilization + session sentinel baseline
    double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, stream, 80.0);
    gpu_probe::SentinelSessionMonitor sentinel(props, 64ULL * 1024ULL * 1024ULL, opts.seed);
    auto sentinel_start = sentinel.calibrate_baseline(stream, 3, 7);

    // Prepare deterministic runtime inputs
    const std::size_t kInCount = 4096;
    const unsigned tp_block_threads = 256;
    const unsigned tp_grid_blocks =
        static_cast<unsigned>(std::max(1, props.compute_unit_count) * 16);
    const std::size_t tp_total_threads =
        static_cast<std::size_t>(tp_grid_blocks) * tp_block_threads;

    auto h_f32_in = gpu_probe::init_deterministic_f32(
        kInCount, gpu_probe::make_runtime_seed(opts.seed ^ 0x101ULL, false), 0.55f, 1.45f);
    auto h_u32_in = gpu_probe::init_deterministic_u32(
        kInCount, gpu_probe::make_runtime_seed(opts.seed ^ 0x202ULL, false));

    std::vector<std::uint16_t> h_f16_in(kInCount);
    std::vector<std::uint16_t> h_bf16_in(kInCount);
    std::vector<std::uint32_t> h_h2_in(kInCount);
    for (std::size_t i = 0; i < kInCount; ++i) {
        h_f16_in[i] = float_to_fp16_bits_rne(h_f32_in[i]);
        h_bf16_in[i] = gpu_probe::float_to_bf16_bits_rne(h_f32_in[i]);
        std::uint16_t lo = float_to_fp16_bits_rne(h_f32_in[i]);
        std::uint16_t hi = float_to_fp16_bits_rne(h_f32_in[(i + 17) & (kInCount - 1)]);
        h_h2_in[i] = static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
    }

    auto* d_f32_in = gpu_probe::malloc_typed<float>(kInCount);
    auto* d_u32_in = gpu_probe::malloc_typed<std::uint32_t>(kInCount);
    auto* d_f16_in = gpu_probe::malloc_typed<std::uint16_t>(kInCount);
    auto* d_bf16_in = gpu_probe::malloc_typed<std::uint16_t>(kInCount);
    auto* d_h2_in = gpu_probe::malloc_typed<std::uint32_t>(kInCount);
    auto* d_f32_out = gpu_probe::malloc_typed<float>(tp_total_threads);
    auto* d_u32_out = gpu_probe::malloc_typed<std::uint32_t>(tp_total_threads);
    auto* d_ticks = gpu_probe::malloc_typed<std::uint64_t>(1);

    gpu_probe::memcpy(d_f32_in, h_f32_in.data(), kInCount * sizeof(float), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_u32_in, h_u32_in.data(), kInCount * sizeof(std::uint32_t), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_f16_in, h_f16_in.data(), kInCount * sizeof(std::uint16_t), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_bf16_in, h_bf16_in.data(), kInCount * sizeof(std::uint16_t), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_h2_in, h_h2_in.data(), kInCount * sizeof(std::uint32_t), gpu_probe::MemcpyKind::HostToDevice);

    const float alpha_f32 = 1.0f - (1.0f / 32768.0f);
    const float beta_f32 = 1.0f / 32768.0f;
    const std::uint16_t a_h16 = float_to_fp16_bits_rne(1.0f - (1.0f / 1024.0f));
    const std::uint16_t b_h16 = float_to_fp16_bits_rne(1.0f / 1024.0f);
    const std::uint32_t alpha_h2 = static_cast<std::uint32_t>(a_h16) | (static_cast<std::uint32_t>(a_h16) << 16);
    const std::uint32_t beta_h2 = static_cast<std::uint32_t>(b_h16) | (static_cast<std::uint32_t>(b_h16) << 16);
    const std::uint16_t alpha_bf = gpu_probe::float_to_bf16_bits_rne(1.0f - (1.0f / 64.0f));
    const std::uint16_t beta_bf = gpu_probe::float_to_bf16_bits_rne(1.0f / 64.0f);
    const std::uint32_t inc_u32 = 0x9E3779B9U;
    const std::uint32_t mult_u32 = 0x01000193U;
    const std::uint32_t unpack_shift = 4U;
    const std::uint32_t unpack_mask = 0x0F0F0F0FU;
    const std::uint32_t unpack_bias = 0x3F803F80U;

    // 2. Calibrate `device_clock64()` ticks/ns against GPU hardware events after DVFS warmup
    gpu_probe::run_dvfs_thermal_burn(props, stream, 40.0);
    const int cal_lo = 16384;
    const int cal_hi = 131072;
    auto measure_ticks_and_event = [&](auto&& launch_with_iters, int iters_val, int warmup, int reps,
                                       double& median_ticks, double& median_event_us) {
        for (int w = 0; w < warmup; ++w) {
            launch_with_iters(iters_val);
        }
        stream.synchronize();
        gpu_probe::Event ev0(true), ev1(true);
        std::vector<double> tick_samples;
        std::vector<double> ev_samples;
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

    double cal_ticks_lo = 0.0, cal_ev_lo = 0.0;
    double cal_ticks_hi = 0.0, cal_ev_hi = 0.0;
    measure_ticks_and_event(
        [&](int it) {
            gpu_probe::launch_kernel(p20_lat_fp32_fma_kernel, dim3(1), dim3(64), 0, stream,
                                     d_f32_out, d_f32_in, d_ticks, it, alpha_f32, beta_f32, 0);
        },
        cal_lo, 2, 5, cal_ticks_lo, cal_ev_lo);
    measure_ticks_and_event(
        [&](int it) {
            gpu_probe::launch_kernel(p20_lat_fp32_fma_kernel, dim3(1), dim3(64), 0, stream,
                                     d_f32_out, d_f32_in, d_ticks, it, alpha_f32, beta_f32, 0);
        },
        cal_hi, 2, 5, cal_ticks_hi, cal_ev_hi);

    const double delta_cal_ticks = std::max(1.0, cal_ticks_hi - cal_ticks_lo);
    const double delta_cal_ns = std::max(1.0, (cal_ev_hi - cal_ev_lo) * 1000.0);
    const double calibrated_clock64_ghz = delta_cal_ticks / delta_cal_ns;
    const double reported_core_ghz =
        (props.clock_rate_khz > 0) ? (static_cast<double>(props.clock_rate_khz) * 1e-6) : 1.6;
    double core_clock_ghz = reported_core_ghz;
    if (opts.extra_args.count("core-clock-ghz")) {
        core_clock_ghz = std::stod(opts.extra_args.at("core-clock-ghz"));
    } else if (calibrated_clock64_ghz >= 0.5 * reported_core_ghz &&
               calibrated_clock64_ghz <= 1.5 * reported_core_ghz) {
        core_clock_ghz = calibrated_clock64_ghz;
    }

    // 3. Family definitions
    struct FamilySpec {
        std::string id;
        std::string dtype;
        std::string category;
        double math_ops_per_step;  // FLOPs or elementary ops per step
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

    auto verify_f32_lat_helper = [&](int check_iters, auto&& step_fn, double rtol, double atol,
                                     auto&& launch_check) {
        gpu_probe::memset(d_f32_out, 0, 64 * sizeof(float));
        launch_check(check_iters);
        stream.synchronize();
        std::vector<float> actual(64);
        gpu_probe::memcpy(actual.data(), d_f32_out, 64 * sizeof(float), gpu_probe::MemcpyKind::DeviceToHost);
        std::vector<double> expected(64);
        for (int t = 0; t < 64; ++t) {
            expected[t] = step_fn(t, check_iters * kLatUnroll);
        }
        return std::make_pair(gpu_probe::verify_tolerance(actual, expected, rtol, atol),
                              gpu_probe::compute_checksum_f64(actual));
    };

    auto verify_f32_tp_helper = [&](int check_iters, auto&& lane_fn, double rtol, double atol,
                                    auto&& launch_check) {
        const std::size_t sample_n = 1024;
        gpu_probe::memset(d_f32_out, 0, sample_n * sizeof(float));
        launch_check(check_iters);
        stream.synchronize();
        std::vector<float> actual(sample_n);
        gpu_probe::memcpy(actual.data(), d_f32_out, sample_n * sizeof(float), gpu_probe::MemcpyKind::DeviceToHost);
        std::vector<double> expected(sample_n);
        for (std::size_t g = 0; g < sample_n; ++g) {
            expected[g] = lane_fn(g, check_iters * kTpUnroll);
        }
        return std::make_pair(gpu_probe::verify_tolerance(actual, expected, rtol, atol),
                              gpu_probe::compute_checksum_f64(actual));
    };

    auto verify_u32_lat_helper = [&](int check_iters, auto&& step_fn, auto&& launch_check) {
        gpu_probe::memset(d_u32_out, 0, 64 * sizeof(std::uint32_t));
        launch_check(check_iters);
        stream.synchronize();
        std::vector<std::uint32_t> actual(64);
        gpu_probe::memcpy(actual.data(), d_u32_out, 64 * sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);
        std::vector<std::uint32_t> expected(64);
        for (int t = 0; t < 64; ++t) {
            expected[t] = step_fn(t, check_iters * kLatUnroll);
        }
        return std::make_pair(gpu_probe::verify_tolerance(actual, expected, 0.0, 0.0),
                              gpu_probe::compute_checksum_f64(actual));
    };

    auto verify_u32_tp_helper = [&](int check_iters, auto&& lane_fn, auto&& launch_check) {
        const std::size_t sample_n = 1024;
        gpu_probe::memset(d_u32_out, 0, sample_n * sizeof(std::uint32_t));
        launch_check(check_iters);
        stream.synchronize();
        std::vector<std::uint32_t> actual(sample_n);
        gpu_probe::memcpy(actual.data(), d_u32_out, sample_n * sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);
        std::vector<std::uint32_t> expected(sample_n);
        for (std::size_t g = 0; g < sample_n; ++g) {
            expected[g] = lane_fn(g, check_iters * kTpUnroll);
        }
        return std::make_pair(gpu_probe::verify_tolerance(actual, expected, 0.0, 0.0),
                              gpu_probe::compute_checksum_f64(actual));
    };

    std::vector<FamilySpec> families;

    // 1. fp32_fma
    families.push_back(FamilySpec{
        "fp32_fma", "fp32", "vector_fp", 2.0, 2048, 10240, 2048,
        query_kernel_meta("p20_lat_fp32_fma_kernel", p20_lat_fp32_fma_kernel, 64),
        query_kernel_meta("p20_tp_fp32_fma_kernel", p20_tp_fp32_fma_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_lat_fp32_fma_kernel, dim3(1), dim3(64), 0, stream,
                                     d_f32_out, d_f32_in, d_ticks, it, alpha_f32, beta_f32, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_tp_fp32_fma_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                     d_f32_out, d_f32_in, it, alpha_f32, beta_f32, sg);
        },
        [&]() {
            return verify_f32_lat_helper(
                4,
                [&](int t, int steps) {
                    double v = h_f32_in[t];
                    for (int s = 0; s < steps; ++s) v = v * double(alpha_f32) + double(beta_f32);
                    return v;
                },
                1e-4, 1e-4,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_lat_fp32_fma_kernel, dim3(1), dim3(64), 0, stream,
                                             d_f32_out, d_f32_in, d_ticks, it, alpha_f32, beta_f32, 1);
                });
        },
        [&]() {
            return verify_f32_tp_helper(
                3,
                [&](std::size_t g, int steps) {
                    double sum = 0.0;
                    for (int c = 0; c < kTpChains; ++c) {
                        double v = h_f32_in[(g + c * 64U) & 4095U];
                        for (int s = 0; s < steps; ++s) v = v * double(alpha_f32) + double(beta_f32);
                        sum += v;
                    }
                    return sum;
                },
                1e-4, 1e-4,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_tp_fp32_fma_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                             d_f32_out, d_f32_in, it, alpha_f32, beta_f32, 1);
                });
        }});

    // 2. fp16x2_fma
    families.push_back(FamilySpec{
        "fp16x2_fma", "fp16x2", "vector_fp", 4.0, 2048, 10240, 2048,
        query_kernel_meta("p20_lat_fp16x2_fma_kernel", p20_lat_fp16x2_fma_kernel, 64),
        query_kernel_meta("p20_tp_fp16x2_fma_kernel", p20_tp_fp16x2_fma_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_lat_fp16x2_fma_kernel, dim3(1), dim3(64), 0, stream,
                                     d_f32_out, d_h2_in, d_ticks, it, alpha_h2, beta_h2, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_tp_fp16x2_fma_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                     d_f32_out, d_h2_in, it, alpha_h2, beta_h2, sg);
        },
        [&]() {
            const double af = fp16_bits_to_float(a_h16);
            const double bf = fp16_bits_to_float(b_h16);
            return verify_f32_lat_helper(
                2,
                [&](int t, int steps) {
                    std::uint32_t raw = h_h2_in[t];
                    std::uint16_t lo = static_cast<std::uint16_t>(raw & 0xFFFFU);
                    std::uint16_t hi = static_cast<std::uint16_t>(raw >> 16);
                    for (int s = 0; s < steps; ++s) {
                        lo = float_to_fp16_bits_rne(float(double(fp16_bits_to_float(lo)) * af + bf));
                        hi = float_to_fp16_bits_rne(float(double(fp16_bits_to_float(hi)) * af + bf));
                    }
                    return double(fp16_bits_to_float(lo)) + double(fp16_bits_to_float(hi));
                },
                2e-2, 2e-2,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_lat_fp16x2_fma_kernel, dim3(1), dim3(64), 0, stream,
                                             d_f32_out, d_h2_in, d_ticks, it, alpha_h2, beta_h2, 1);
                });
        },
        [&]() {
            const double af = fp16_bits_to_float(a_h16);
            const double bf = fp16_bits_to_float(b_h16);
            return verify_f32_tp_helper(
                2,
                [&](std::size_t g, int steps) {
                    double sum = 0.0;
                    for (int c = 0; c < kTpChains; ++c) {
                        std::uint32_t raw = h_h2_in[(g + c * 64U) & 4095U];
                        std::uint16_t lo = static_cast<std::uint16_t>(raw & 0xFFFFU);
                        std::uint16_t hi = static_cast<std::uint16_t>(raw >> 16);
                        for (int s = 0; s < steps; ++s) {
                            lo = float_to_fp16_bits_rne(float(double(fp16_bits_to_float(lo)) * af + bf));
                            hi = float_to_fp16_bits_rne(float(double(fp16_bits_to_float(hi)) * af + bf));
                        }
                        sum += double(fp16_bits_to_float(lo)) + double(fp16_bits_to_float(hi));
                    }
                    return sum;
                },
                2e-2, 2e-2,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_tp_fp16x2_fma_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                             d_f32_out, d_h2_in, it, alpha_h2, beta_h2, 1);
                });
        }});

    // 3. bf16_fma
    families.push_back(FamilySpec{
        "bf16_fma", "bf16", "vector_fp", 2.0, 1024, 5120, 512,
        query_kernel_meta("p20_lat_bf16_fma_kernel", p20_lat_bf16_fma_kernel, 64),
        query_kernel_meta("p20_tp_bf16_fma_kernel", p20_tp_bf16_fma_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_lat_bf16_fma_kernel, dim3(1), dim3(64), 0, stream,
                                     d_f32_out, d_bf16_in, d_ticks, it, alpha_bf, beta_bf, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_tp_bf16_fma_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                     d_f32_out, d_bf16_in, it, alpha_bf, beta_bf, sg);
        },
        [&]() {
            const float af = gpu_probe::bf16_bits_to_float(alpha_bf);
            const float bf = gpu_probe::bf16_bits_to_float(beta_bf);
            return verify_f32_lat_helper(
                2,
                [&](int t, int steps) {
                    std::uint16_t cur = h_bf16_in[t];
                    for (int s = 0; s < steps; ++s) {
                        float f = gpu_probe::bf16_bits_to_float(cur) * af + bf;
                        cur = gpu_probe::float_to_bf16_bits_rne(f);
                    }
                    return double(gpu_probe::bf16_bits_to_float(cur));
                },
                2e-2, 2e-2,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_lat_bf16_fma_kernel, dim3(1), dim3(64), 0, stream,
                                             d_f32_out, d_bf16_in, d_ticks, it, alpha_bf, beta_bf, 1);
                });
        },
        [&]() {
            const float af = gpu_probe::bf16_bits_to_float(alpha_bf);
            const float bf = gpu_probe::bf16_bits_to_float(beta_bf);
            return verify_f32_tp_helper(
                2,
                [&](std::size_t g, int steps) {
                    double sum = 0.0;
                    for (int c = 0; c < kTpChains; ++c) {
                        std::uint16_t cur = h_bf16_in[(g + c * 64U) & 4095U];
                        for (int s = 0; s < steps; ++s) {
                            float f = gpu_probe::bf16_bits_to_float(cur) * af + bf;
                            cur = gpu_probe::float_to_bf16_bits_rne(f);
                        }
                        sum += double(gpu_probe::bf16_bits_to_float(cur));
                    }
                    return sum;
                },
                2e-2, 2e-2,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_tp_bf16_fma_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                             d_f32_out, d_bf16_in, it, alpha_bf, beta_bf, 1);
                });
        }});

    // 4. bf16_cvt_fp32
    families.push_back(FamilySpec{
        "bf16_cvt_fp32", "bf16_fp32", "conversion", 1.0, 1024, 5120, 512,
        query_kernel_meta("p20_lat_bf16_cvt_fp32_kernel", p20_lat_bf16_cvt_fp32_kernel, 64),
        query_kernel_meta("p20_tp_bf16_cvt_fp32_kernel", p20_tp_bf16_cvt_fp32_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_lat_bf16_cvt_fp32_kernel, dim3(1), dim3(64), 0, stream,
                                     d_f32_out, d_f32_in, d_ticks, it, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_tp_bf16_cvt_fp32_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                     d_f32_out, d_f32_in, it, sg);
        },
        [&]() {
            return verify_f32_lat_helper(
                2,
                [&](int t, int /*steps*/) {
                    return double(gpu_probe::bf16_bits_to_float(
                        gpu_probe::float_to_bf16_bits_rne(h_f32_in[t])));
                },
                1e-5, 1e-5,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_lat_bf16_cvt_fp32_kernel, dim3(1), dim3(64), 0, stream,
                                             d_f32_out, d_f32_in, d_ticks, it, 1);
                });
        },
        [&]() {
            return verify_f32_tp_helper(
                2,
                [&](std::size_t g, int /*steps*/) {
                    double sum = 0.0;
                    for (int c = 0; c < kTpChains; ++c) {
                        sum += double(gpu_probe::bf16_bits_to_float(
                            gpu_probe::float_to_bf16_bits_rne(h_f32_in[(g + c * 64U) & 4095U])));
                    }
                    return sum;
                },
                1e-5, 1e-5,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_tp_bf16_cvt_fp32_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                             d_f32_out, d_f32_in, it, 1);
                });
        }});

    // 5. int32_add
    families.push_back(FamilySpec{
        "int32_add", "int32", "integer", 1.0, 2048, 10240, 2048,
        query_kernel_meta("p20_lat_int32_add_kernel", p20_lat_int32_add_kernel, 64),
        query_kernel_meta("p20_tp_int32_add_kernel", p20_tp_int32_add_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_lat_int32_add_kernel, dim3(1), dim3(64), 0, stream,
                                     d_u32_out, d_u32_in, d_ticks, it, inc_u32, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_tp_int32_add_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                     d_u32_out, d_u32_in, it, inc_u32, sg);
        },
        [&]() {
            return verify_u32_lat_helper(
                4,
                [&](int t, int steps) {
                    return h_u32_in[t] + static_cast<std::uint32_t>(steps) * inc_u32;
                },
                [&](int it) {
                    gpu_probe::launch_kernel(p20_lat_int32_add_kernel, dim3(1), dim3(64), 0, stream,
                                             d_u32_out, d_u32_in, d_ticks, it, inc_u32, 1);
                });
        },
        [&]() {
            return verify_u32_tp_helper(
                3,
                [&](std::size_t g, int steps) {
                    std::uint32_t acc = 0U;
                    for (int c = 0; c < kTpChains; ++c) {
                        acc ^= (h_u32_in[(g + c * 64U) & 4095U] +
                                static_cast<std::uint32_t>(steps) * inc_u32);
                    }
                    return acc;
                },
                [&](int it) {
                    gpu_probe::launch_kernel(p20_tp_int32_add_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                             d_u32_out, d_u32_in, it, inc_u32, 1);
                });
        }});

    // 6. int32_mul
    families.push_back(FamilySpec{
        "int32_mul", "int32", "integer", 1.0, 2048, 10240, 2048,
        query_kernel_meta("p20_lat_int32_mul_kernel", p20_lat_int32_mul_kernel, 64),
        query_kernel_meta("p20_tp_int32_mul_kernel", p20_tp_int32_mul_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_lat_int32_mul_kernel, dim3(1), dim3(64), 0, stream,
                                     d_u32_out, d_u32_in, d_ticks, it, mult_u32, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_tp_int32_mul_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                     d_u32_out, d_u32_in, it, mult_u32, sg);
        },
        [&]() {
            return verify_u32_lat_helper(
                4,
                [&](int t, int steps) {
                    std::uint32_t u = h_u32_in[t] | 1U;
                    for (int s = 0; s < steps; ++s) u *= mult_u32;
                    return u;
                },
                [&](int it) {
                    gpu_probe::launch_kernel(p20_lat_int32_mul_kernel, dim3(1), dim3(64), 0, stream,
                                             d_u32_out, d_u32_in, d_ticks, it, mult_u32, 1);
                });
        },
        [&]() {
            return verify_u32_tp_helper(
                3,
                [&](std::size_t g, int steps) {
                    std::uint32_t acc = 0U;
                    for (int c = 0; c < kTpChains; ++c) {
                        std::uint32_t u = h_u32_in[(g + c * 64U) & 4095U] | 1U;
                        for (int s = 0; s < steps; ++s) u *= mult_u32;
                        acc ^= u;
                    }
                    return acc;
                },
                [&](int it) {
                    gpu_probe::launch_kernel(p20_tp_int32_mul_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                             d_u32_out, d_u32_in, it, mult_u32, 1);
                });
        }});

    // 7. int32_bit_unpack
    families.push_back(FamilySpec{
        "int32_bit_unpack", "int32", "integer_unpack", 1.0, 2048, 10240, 1024,
        query_kernel_meta("p20_lat_int32_bit_unpack_kernel", p20_lat_int32_bit_unpack_kernel, 64),
        query_kernel_meta("p20_tp_int32_bit_unpack_kernel", p20_tp_int32_bit_unpack_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_lat_int32_bit_unpack_kernel, dim3(1), dim3(64), 0, stream,
                                     d_u32_out, d_u32_in, d_ticks, it, unpack_shift, unpack_mask, unpack_bias, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_tp_int32_bit_unpack_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                     d_u32_out, d_u32_in, it, unpack_shift, unpack_mask, unpack_bias, sg);
        },
        [&]() {
            return verify_u32_lat_helper(
                4,
                [&](int t, int steps) {
                    std::uint32_t u = h_u32_in[t];
                    for (int s = 0; s < steps; ++s) u = ((u >> unpack_shift) & unpack_mask) ^ unpack_bias;
                    return u;
                },
                [&](int it) {
                    gpu_probe::launch_kernel(p20_lat_int32_bit_unpack_kernel, dim3(1), dim3(64), 0, stream,
                                             d_u32_out, d_u32_in, d_ticks, it, unpack_shift, unpack_mask, unpack_bias, 1);
                });
        },
        [&]() {
            return verify_u32_tp_helper(
                3,
                [&](std::size_t g, int steps) {
                    std::uint32_t acc = 0U;
                    for (int c = 0; c < kTpChains; ++c) {
                        std::uint32_t u = h_u32_in[(g + c * 64U) & 4095U];
                        for (int s = 0; s < steps; ++s) u = ((u >> unpack_shift) & unpack_mask) ^ unpack_bias;
                        acc ^= u;
                    }
                    return acc;
                },
                [&](int it) {
                    gpu_probe::launch_kernel(p20_tp_int32_bit_unpack_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                             d_u32_out, d_u32_in, it, unpack_shift, unpack_mask, unpack_bias, 1);
                });
        }});

    // 8. cvt_f16_to_f32
    families.push_back(FamilySpec{
        "cvt_f16_to_f32", "fp16_to_fp32", "conversion", 1.0, 2048, 10240, 2048,
        query_kernel_meta("p20_lat_cvt_f16_to_f32_kernel", p20_lat_cvt_f16_to_f32_kernel, 64),
        query_kernel_meta("p20_tp_cvt_f16_to_f32_kernel", p20_tp_cvt_f16_to_f32_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_lat_cvt_f16_to_f32_kernel, dim3(1), dim3(64), 0, stream,
                                     d_f32_out, d_f16_in, d_ticks, it, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_tp_cvt_f16_to_f32_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                     d_f32_out, d_f16_in, it, sg);
        },
        [&]() {
            return verify_f32_lat_helper(
                2,
                [&](int t, int steps) {
                    std::uint32_t bits = h_f16_in[t];
                    double first_val = double(fp16_bits_to_float(static_cast<std::uint16_t>(bits)));
                    for (int s = 0; s < steps; ++s) {
                        float f = fp16_bits_to_float(static_cast<std::uint16_t>(bits & 0xFFFFU));
                        std::memcpy(&bits, &f, sizeof(bits));
                    }
                    float last_f = 0.0f;
                    std::memcpy(&last_f, &bits, sizeof(last_f));
                    return first_val + double(last_f);
                },
                1e-6, 1e-6,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_lat_cvt_f16_to_f32_kernel, dim3(1), dim3(64), 0, stream,
                                             d_f32_out, d_f16_in, d_ticks, it, 1);
                });
        },
        [&]() {
            return verify_f32_tp_helper(
                2,
                [&](std::size_t g, int /*steps*/) {
                    double sum = 0.0;
                    for (int c = 0; c < kTpChains; ++c) {
                        sum += double(fp16_bits_to_float(h_f16_in[(g + c * 64U) & 4095U]));
                    }
                    return sum;
                },
                1e-6, 1e-6,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_tp_cvt_f16_to_f32_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                             d_f32_out, d_f16_in, it, 1);
                });
        }});

    // 9. cvt_bf16_to_f32
    families.push_back(FamilySpec{
        "cvt_bf16_to_f32", "bf16_to_fp32", "conversion", 1.0, 2048, 10240, 2048,
        query_kernel_meta("p20_lat_cvt_bf16_to_f32_kernel", p20_lat_cvt_bf16_to_f32_kernel, 64),
        query_kernel_meta("p20_tp_cvt_bf16_to_f32_kernel", p20_tp_cvt_bf16_to_f32_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_lat_cvt_bf16_to_f32_kernel, dim3(1), dim3(64), 0, stream,
                                     d_f32_out, d_bf16_in, d_ticks, it, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_tp_cvt_bf16_to_f32_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                     d_f32_out, d_bf16_in, it, sg);
        },
        [&]() {
            return verify_f32_lat_helper(
                2,
                [&](int t, int /*steps*/) {
                    // After >= 2 shifts by 16 bits, `bits` == 0.0f, so output is first_val + 0.0f
                    return double(gpu_probe::bf16_bits_to_float(h_bf16_in[t]));
                },
                1e-6, 1e-6,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_lat_cvt_bf16_to_f32_kernel, dim3(1), dim3(64), 0, stream,
                                             d_f32_out, d_bf16_in, d_ticks, it, 1);
                });
        },
        [&]() {
            return verify_f32_tp_helper(
                2,
                [&](std::size_t g, int /*steps*/) {
                    double sum = 0.0;
                    for (int c = 0; c < kTpChains; ++c) {
                        sum += double(gpu_probe::bf16_bits_to_float(h_bf16_in[(g + c * 64U) & 4095U]));
                    }
                    return sum;
                },
                1e-6, 1e-6,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_tp_cvt_bf16_to_f32_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                             d_f32_out, d_bf16_in, it, 1);
                });
        }});

    // 10. sfu_exp2
    families.push_back(FamilySpec{
        "sfu_exp2", "fp32", "sfu", 1.0, 2048, 10240, 1024,
        query_kernel_meta("p20_lat_sfu_exp2_kernel", p20_lat_sfu_exp2_kernel, 64),
        query_kernel_meta("p20_tp_sfu_exp2_kernel", p20_tp_sfu_exp2_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_lat_sfu_exp2_kernel, dim3(1), dim3(64), 0, stream,
                                     d_f32_out, d_f32_in, d_ticks, it, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_tp_sfu_exp2_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                     d_f32_out, d_f32_in, it, sg);
        },
        [&]() {
            return verify_f32_lat_helper(
                2,
                [&](int t, int steps) {
                    double v = h_f32_in[t];
                    for (int s = 0; s < steps; ++s) v = std::exp2(-v);
                    return v;
                },
                1e-3, 1e-3,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_lat_sfu_exp2_kernel, dim3(1), dim3(64), 0, stream,
                                             d_f32_out, d_f32_in, d_ticks, it, 1);
                });
        },
        [&]() {
            return verify_f32_tp_helper(
                2,
                [&](std::size_t g, int steps) {
                    double sum = 0.0;
                    for (int c = 0; c < kTpChains; ++c) {
                        double v = h_f32_in[(g + c * 64U) & 4095U];
                        for (int s = 0; s < steps; ++s) v = std::exp2(-v);
                        sum += v;
                    }
                    return sum;
                },
                1e-3, 1e-3,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_tp_sfu_exp2_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                             d_f32_out, d_f32_in, it, 1);
                });
        }});

    // 11. sfu_rsqrt
    families.push_back(FamilySpec{
        "sfu_rsqrt", "fp32", "sfu", 1.0, 2048, 10240, 1024,
        query_kernel_meta("p20_lat_sfu_rsqrt_kernel", p20_lat_sfu_rsqrt_kernel, 64),
        query_kernel_meta("p20_tp_sfu_rsqrt_kernel", p20_tp_sfu_rsqrt_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_lat_sfu_rsqrt_kernel, dim3(1), dim3(64), 0, stream,
                                     d_f32_out, d_f32_in, d_ticks, it, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_tp_sfu_rsqrt_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                     d_f32_out, d_f32_in, it, sg);
        },
        [&]() {
            return verify_f32_lat_helper(
                2,
                [&](int t, int steps) {
                    double v = h_f32_in[t];
                    for (int s = 0; s < steps; ++s) v = 1.0 / std::sqrt(v);
                    return v;
                },
                1e-3, 1e-3,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_lat_sfu_rsqrt_kernel, dim3(1), dim3(64), 0, stream,
                                             d_f32_out, d_f32_in, d_ticks, it, 1);
                });
        },
        [&]() {
            return verify_f32_tp_helper(
                2,
                [&](std::size_t g, int steps) {
                    double sum = 0.0;
                    for (int c = 0; c < kTpChains; ++c) {
                        double v = h_f32_in[(g + c * 64U) & 4095U];
                        for (int s = 0; s < steps; ++s) v = 1.0 / std::sqrt(v);
                        sum += v;
                    }
                    return sum;
                },
                1e-3, 1e-3,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_tp_sfu_rsqrt_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                             d_f32_out, d_f32_in, it, 1);
                });
        }});

    // 12. sfu_tanh
    families.push_back(FamilySpec{
        "sfu_tanh", "fp32", "sfu", 1.0, 512, 2560, 256,
        query_kernel_meta("p20_lat_sfu_tanh_kernel", p20_lat_sfu_tanh_kernel, 64),
        query_kernel_meta("p20_tp_sfu_tanh_kernel", p20_tp_sfu_tanh_kernel, 256),
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_lat_sfu_tanh_kernel, dim3(1), dim3(64), 0, stream,
                                     d_f32_out, d_f32_in, d_ticks, it, sg);
        },
        [&](int it, int sg) {
            gpu_probe::launch_kernel(p20_tp_sfu_tanh_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                     d_f32_out, d_f32_in, it, sg);
        },
        [&]() {
            return verify_f32_lat_helper(
                1,
                [&](int t, int steps) {
                    double v = h_f32_in[t];
                    for (int s = 0; s < steps; ++s) v = std::tanh(v);
                    return v;
                },
                2e-3, 1e-3,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_lat_sfu_tanh_kernel, dim3(1), dim3(64), 0, stream,
                                             d_f32_out, d_f32_in, d_ticks, it, 1);
                });
        },
        [&]() {
            return verify_f32_tp_helper(
                1,
                [&](std::size_t g, int steps) {
                    double sum = 0.0;
                    for (int c = 0; c < kTpChains; ++c) {
                        double v = h_f32_in[(g + c * 64U) & 4095U];
                        for (int s = 0; s < steps; ++s) v = std::tanh(v);
                        sum += v;
                    }
                    return sum;
                },
                2e-3, 1e-3,
                [&](int it) {
                    gpu_probe::launch_kernel(p20_tp_sfu_tanh_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                             d_f32_out, d_f32_in, it, 1);
                });
        }});

    const std::size_t n_fam = families.size();

    // 4. Verify numerical correctness of all 12 latency + 12 throughput kernels first
    bool all_correct = sentinel_start.numerical_valid;
    std::vector<std::pair<gpu_probe::ToleranceReport, gpu_probe::ChecksumResult>> lat_checks(n_fam);
    std::vector<std::pair<gpu_probe::ToleranceReport, gpu_probe::ChecksumResult>> tp_checks(n_fam);
    for (std::size_t i = 0; i < n_fam; ++i) {
        lat_checks[i] = families[i].verify_lat();
        tp_checks[i] = families[i].verify_tp();
        all_correct = all_correct && lat_checks[i].first.passed && tp_checks[i].first.passed;
    }

    // 5. Measure empty loop controls for latency (per iteration slope) and throughput (per iteration slope)
    KernelRuntimeMeta lat_ctrl_meta =
        query_kernel_meta("p20_lat_control_kernel", p20_lat_control_kernel, 64);
    KernelRuntimeMeta tp_ctrl_meta =
        query_kernel_meta("p20_tp_control_kernel", p20_tp_control_kernel, 256);

    double ctrl_ticks_lo = 0.0, ctrl_ev_lo = 0.0;
    double ctrl_ticks_hi = 0.0, ctrl_ev_hi = 0.0;
    gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
    measure_ticks_and_event(
        [&](int it) {
            gpu_probe::launch_kernel(p20_lat_control_kernel, dim3(1), dim3(64), 0, stream,
                                     d_f32_out, d_f32_in, d_ticks, it, 0);
        },
        2048, opts.warmup, opts.reps, ctrl_ticks_lo, ctrl_ev_lo);
    measure_ticks_and_event(
        [&](int it) {
            gpu_probe::launch_kernel(p20_lat_control_kernel, dim3(1), dim3(64), 0, stream,
                                     d_f32_out, d_f32_in, d_ticks, it, 0);
        },
        10240, opts.warmup, opts.reps, ctrl_ticks_hi, ctrl_ev_hi);

    const double ctrl_ticks_per_iter =
        std::max(0.0, (ctrl_ticks_hi - ctrl_ticks_lo) / static_cast<double>(10240 - 2048));
    const double ctrl_ev_us_per_iter =
        std::max(0.0, (ctrl_ev_hi - ctrl_ev_lo) / static_cast<double>(10240 - 2048));

    auto tp_ctrl_lo = gpu_probe::measure_single_launch(stream, opts.warmup, opts.reps, [&]() {
        gpu_probe::launch_kernel(p20_tp_control_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                 d_f32_out, d_f32_in, 256, 0);
    });
    auto tp_ctrl_hi = gpu_probe::measure_single_launch(stream, opts.warmup, opts.reps, [&]() {
        gpu_probe::launch_kernel(p20_tp_control_kernel, dim3(tp_grid_blocks), dim3(tp_block_threads), 0, stream,
                                 d_f32_out, d_f32_in, 2048, 0);
    });
    const double tp_ctrl_us_per_iter =
        std::max(0.0, (tp_ctrl_hi.device_us.median - tp_ctrl_lo.device_us.median) /
                          static_cast<double>(2048 - 256));
    const double tp_ctrl_launch_us =
        std::max(0.0, tp_ctrl_lo.device_us.median - 256.0 * tp_ctrl_us_per_iter);

    // 6. Randomized complete block schedule for Dependent Latency (3 blocks x 12 families)
    auto lat_sched = gpu_probe::generate_randomized_trial_order(
        n_fam, opts.blocks, static_cast<std::uint32_t>(opts.seed ^ 0xA11CEU));
    std::vector<std::vector<double>> lat_ns_clock64_blocks(n_fam);
    std::vector<std::vector<double>> lat_ns_event_blocks(n_fam);
    std::vector<std::vector<double>> lat_cycles_blocks(n_fam);

    int cur_lat_block = -1;
    for (const auto& entry : lat_sched) {
        if (entry.block_index != cur_lat_block) {
            cur_lat_block = entry.block_index;
            // Keep GPU in active boosted P0 state before single-wave measurements
            gpu_probe::run_dvfs_thermal_burn(props, stream, 30.0);
        }
        const auto& fam = families[entry.condition_index];
        double t_lo = 0.0, e_lo = 0.0;
        double t_hi = 0.0, e_hi = 0.0;
        measure_ticks_and_event([&](int it) { fam.launch_lat(it, 0); }, fam.iters_lat_lo,
                                opts.warmup, opts.reps, t_lo, e_lo);
        measure_ticks_and_event([&](int it) { fam.launch_lat(it, 0); }, fam.iters_lat_hi,
                                opts.warmup, opts.reps, t_hi, e_hi);

        const double d_iters = static_cast<double>(fam.iters_lat_hi - fam.iters_lat_lo);
        const double d_ops = d_iters * static_cast<double>(kLatUnroll);
        const double net_ticks = std::max(1.0, (t_hi - t_lo) - ctrl_ticks_per_iter * d_iters);
        const double net_ev_ns =
            std::max(1.0, ((e_hi - e_lo) - ctrl_ev_us_per_iter * d_iters) * 1000.0);

        const double ns_clk64 = (net_ticks / calibrated_clock64_ghz) / d_ops;
        const double ns_ev = net_ev_ns / d_ops;
        const double cyc = ns_clk64 * core_clock_ghz;

        lat_ns_clock64_blocks[entry.condition_index].push_back(ns_clk64);
        lat_ns_event_blocks[entry.condition_index].push_back(ns_ev);
        lat_cycles_blocks[entry.condition_index].push_back(cyc);
    }

    auto sentinel_mid = sentinel.check_drift(stream, 0.05, 2, 7);

    // 7. Randomized complete block schedule for Sustained Throughput (3 blocks x 12 families)
    auto tp_sched = gpu_probe::generate_randomized_trial_order(
        n_fam, opts.blocks, static_cast<std::uint32_t>(opts.seed ^ 0xB0B55U));
    std::vector<std::vector<double>> tp_net_us_blocks(n_fam);
    std::vector<std::vector<double>> tp_raw_us_blocks(n_fam);
    std::vector<gpu_probe::ThreeClockSummary> tp_last_tc(n_fam);

    for (const auto& entry : tp_sched) {
        const auto& fam = families[entry.condition_index];
        auto tc = gpu_probe::measure_single_launch(stream, opts.warmup, opts.reps, [&]() {
            fam.launch_tp(fam.iters_tp, 0);
        });
        double raw_us = tc.device_us.median;
        double ctrl_us = tp_ctrl_launch_us + static_cast<double>(fam.iters_tp) * tp_ctrl_us_per_iter;
        double net_us = std::max(1.0, raw_us - ctrl_us);
        tp_raw_us_blocks[entry.condition_index].push_back(raw_us);
        tp_net_us_blocks[entry.condition_index].push_back(net_us);
        tp_last_tc[entry.condition_index] = tc;
    }

    auto sentinel_end = sentinel.check_drift(stream, 0.05, 2, 7);

    // 8. Serialize structured JSON report
    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p20_arithmetic");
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
    jw.field("tp_grid_blocks", static_cast<int>(tp_grid_blocks));
    jw.field("tp_block_threads", static_cast<int>(tp_block_threads));
    jw.field("all_correct", all_correct);

    jw.key("controls");
    jw.begin_object();
    jw.field("lat_ctrl_ticks_per_iter", ctrl_ticks_per_iter);
    jw.field("lat_ctrl_event_us_per_iter", ctrl_ev_us_per_iter);
    jw.field("tp_ctrl_launch_us", tp_ctrl_launch_us);
    jw.field("tp_ctrl_us_per_iter", tp_ctrl_us_per_iter);
    jw.key("lat_control_kernel_meta");
    write_kernel_meta_json(jw, lat_ctrl_meta);
    jw.key("tp_control_kernel_meta");
    write_kernel_meta_json(jw, tp_ctrl_meta);
    jw.end_object();

    jw.key("sentinel");
    jw.begin_object();
    jw.key("start");
    write_sentinel_json(jw, sentinel_start);
    jw.key("mid");
    write_sentinel_json(jw, sentinel_mid);
    jw.key("end");
    write_sentinel_json(jw, sentinel_end);
    double max_drift = std::max(sentinel_mid.relative_drift, sentinel_end.relative_drift);
    jw.field("max_relative_drift", max_drift);
    jw.field("within_drift_budget",
             sentinel_start.within_drift_budget && sentinel_mid.within_drift_budget &&
                 sentinel_end.within_drift_budget);
    jw.end_object();

    jw.key("families");
    jw.begin_array();
    for (std::size_t i = 0; i < n_fam; ++i) {
        const auto& fam = families[i];
        auto st_ns_clk = gpu_probe::compute_sample_stats(lat_ns_clock64_blocks[i]);
        auto st_ns_ev = gpu_probe::compute_sample_stats(lat_ns_event_blocks[i]);
        auto st_cyc = gpu_probe::compute_sample_stats(lat_cycles_blocks[i]);
        auto st_tp_net = gpu_probe::compute_sample_stats(tp_net_us_blocks[i]);
        auto st_tp_raw = gpu_probe::compute_sample_stats(tp_raw_us_blocks[i]);

        const double rel_diff =
            std::abs(st_ns_clk.median - st_ns_ev.median) / std::max(1e-9, st_ns_ev.median);

        const double total_step_ops = static_cast<double>(tp_total_threads) *
                                      static_cast<double>(fam.iters_tp) *
                                      static_cast<double>(kTpChains * kTpUnroll);
        const double total_math_ops = total_step_ops * fam.math_ops_per_step;

        const double sustained_gstep_ops_per_s = total_step_ops / (st_tp_net.median * 1e3);
        const double sustained_tops_or_tflops = total_math_ops / (st_tp_net.median * 1e6);
        const double step_ops_per_cycle_per_cu =
            sustained_gstep_ops_per_s /
            (static_cast<double>(std::max(1, props.compute_unit_count)) * core_clock_ghz);
        const double math_ops_per_cycle_per_cu = step_ops_per_cycle_per_cu * fam.math_ops_per_step;

        jw.begin_object();
        jw.field("family_id", fam.id);
        jw.field("dtype", fam.dtype);
        jw.field("category", fam.category);
        jw.field("math_ops_per_step", fam.math_ops_per_step);

        jw.key("latency");
        jw.begin_object();
        jw.field("iters_lo", fam.iters_lat_lo);
        jw.field("iters_hi", fam.iters_lat_hi);
        jw.field("unroll", kLatUnroll);
        jw.field("latency_cycles_median", st_cyc.median);
        jw.field("latency_cycles_iqr", st_cyc.iqr);
        jw.field("latency_ns_clock64_median", st_ns_clk.median);
        jw.field("latency_ns_clock64_iqr", st_ns_clk.iqr);
        jw.field("latency_ns_event_median", st_ns_ev.median);
        jw.field("clock64_vs_event_rel_diff", rel_diff);
        jw.field("block_samples_cycles", lat_cycles_blocks[i]);
        jw.field("block_samples_ns_clock64", lat_ns_clock64_blocks[i]);
        jw.field("block_samples_ns_event", lat_ns_event_blocks[i]);
        jw.key("kernel_meta");
        write_kernel_meta_json(jw, fam.lat_meta);
        jw.key("correctness");
        write_tolerance_json(jw, lat_checks[i].first, lat_checks[i].second);
        jw.end_object();

        jw.key("throughput");
        jw.begin_object();
        jw.field("iters", fam.iters_tp);
        jw.field("chains_per_lane", kTpChains);
        jw.field("unroll", kTpUnroll);
        jw.field("total_step_ops", total_step_ops);
        jw.field("total_math_ops", total_math_ops);
        jw.field("net_device_us_median", st_tp_net.median);
        jw.field("net_device_us_iqr", st_tp_net.iqr);
        jw.field("raw_device_us_median", st_tp_raw.median);
        jw.field("step_ops_per_cycle_per_cu", step_ops_per_cycle_per_cu);
        jw.field("math_ops_per_cycle_per_cu", math_ops_per_cycle_per_cu);
        jw.field("sustained_gstep_ops_per_s", sustained_gstep_ops_per_s);
        jw.field("sustained_tflops_or_tops", sustained_tops_or_tflops);
        jw.field("block_samples_net_us", tp_net_us_blocks[i]);
        jw.key("last_block_three_clock");
        gpu_probe::write_three_clock_json(jw, tp_last_tc[i]);
        jw.key("kernel_meta");
        write_kernel_meta_json(jw, fam.tp_meta);
        jw.key("correctness");
        write_tolerance_json(jw, tp_checks[i].first, tp_checks[i].second);
        jw.end_object();

        jw.end_object();
    }
    jw.end_array();
    jw.end_object();

    gpu_probe::emit_json_output(opts, jw.str());

    gpu_probe::free(d_ticks);
    gpu_probe::free(d_u32_out);
    gpu_probe::free(d_f32_out);
    gpu_probe::free(d_h2_in);
    gpu_probe::free(d_bf16_in);
    gpu_probe::free(d_f16_in);
    gpu_probe::free(d_u32_in);
    gpu_probe::free(d_f32_in);

    bool drift_ok = sentinel_start.within_drift_budget && sentinel_mid.within_drift_budget &&
                    sentinel_end.within_drift_budget;
    return (all_correct && drift_ok) ? 0 : 1;
}
