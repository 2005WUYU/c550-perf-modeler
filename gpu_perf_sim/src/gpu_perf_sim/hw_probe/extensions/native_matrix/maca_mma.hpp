#pragma once
// Isolated MetaX MACA (xcore1000) native matrix-multiply-accumulate (MMA) extension wrappers.
// Kept strictly outside op_sim/ and outside the thin runtime adapter (maca.hpp).

#include <mc_runtime.h>
#include <cstdint>

namespace gpu_probe::ext::maca_mma {

using Int2 = int __attribute__((ext_vector_type(2)));
using Int4 = int __attribute__((ext_vector_type(4)));
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Double4 = double __attribute__((ext_vector_type(4)));

struct MmaModeSpec {
    const char* mode_id;
    const char* input_dtype;
    const char* acc_dtype;
    int m;
    int n;
    int k;
    long long math_ops_per_wave_inst;
};

inline constexpr MmaModeSpec kModeF16_16x16x16{"mma_16x16x16_f16", "fp16", "fp32", 16, 16, 16, 8192LL};
inline constexpr MmaModeSpec kModeBF16_16x16x16{"mma_16x16x16_bf16", "bf16", "fp32", 16, 16, 16, 8192LL};
inline constexpr MmaModeSpec kModeI8_16x16x16{"mma_16x16x16_i8", "int8", "int32", 16, 16, 16, 8192LL};
inline constexpr MmaModeSpec kModeTF32_16x16x8{"mma_16x16x8_tf32", "tf32", "fp32", 16, 16, 8, 4096LL};
inline constexpr MmaModeSpec kModeF32_16x16x4{"mma_16x16x4_f32", "fp32", "fp32", 16, 16, 4, 2048LL};
inline constexpr MmaModeSpec kModeF64_16x16x4{"mma_16x16x4_f64", "fp64", "fp64", 16, 16, 4, 2048LL};

// 16x16x16 FP16 -> FP32 wave64 matrix instruction (2*16*16*16 = 8192 FLOPs/wave-inst)
__device__ __forceinline__ Float4 mma_16x16x16_f16(Int2 a, Int2 b, Float4 c) {
    return __builtin_mxc_mma_16x16x16f16(a, b, c);
}

// 16x16x16 BF16 -> FP32 wave64 matrix instruction (2*16*16*16 = 8192 FLOPs/wave-inst)
__device__ __forceinline__ Float4 mma_16x16x16_bf16(Int2 a, Int2 b, Float4 c) {
    return __builtin_mxc_mma_16x16x16bf16(a, b, c);
}

// 16x16x16 INT8 -> INT32 wave64 matrix instruction (2*16*16*16 = 8192 OPs/wave-inst)
__device__ __forceinline__ Int4 mma_16x16x16_i8(std::int32_t a, std::int32_t b, Int4 c) {
    return __builtin_mxc_mma_16x16x16i8(a, b, c);
}

// 16x16x8 TF32 -> FP32 wave64 matrix instruction (2*16*16*8 = 4096 FLOPs/wave-inst)
__device__ __forceinline__ Float4 mma_16x16x8_tf32(Float2 a, Float2 b, Float4 c) {
    return __builtin_mxc_mma_16x16x8tf32(a, b, c);
}

// 16x16x4 FP32 -> FP32 wave64 matrix instruction (2*16*16*4 = 2048 FLOPs/wave-inst)
__device__ __forceinline__ Float4 mma_16x16x4_f32(float a, float b, Float4 c) {
    return __builtin_mxc_mma_16x16x4f32(a, b, c);
}

// 16x16x4 FP64 -> FP64 wave64 matrix instruction (2*16*16*4 = 2048 FLOPs/wave-inst)
__device__ __forceinline__ Double4 mma_16x16x4_f64(double a, double b, Double4 c) {
    return __builtin_mxc_mma_16x16x4f64(a, b, c);
}

}  // namespace gpu_probe::ext::maca_mma
