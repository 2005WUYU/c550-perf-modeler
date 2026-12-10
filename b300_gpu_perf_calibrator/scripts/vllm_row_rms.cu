// One CTA retains one BF16 row. Each wave contributes one FP32 partial sum.
#include <mc_runtime.h>
#include <cstdint>

constexpr int wave_size = 64;
constexpr unsigned long long full_wave = ~0ULL;

__device__ inline float unpack(uint16_t x) {
    return __uint_as_float(static_cast<unsigned>(x) << 16);
}

__device__ inline uint16_t round_bf16(float x) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return (bits >> 16) | 0x40U;
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}

__device__ inline float wave_total(float x) {
    #pragma unroll
    for (int delta = wave_size / 2; delta > 0; delta /= 2)
        x += __shfl_xor_sync(full_wave, x, delta, wave_size);
    return x;
}

template<int Elements>
struct alignas(2 * Elements) Pack { uint16_t data[Elements]; };

// Using a vector load/store explicitly preserves the selected transaction width.
// A plain C array in a struct can be scalarized after the normalization arithmetic.
template<int Elements>
__device__ inline Pack<Elements> read_pack(const uint16_t *pointer) {
    using Vector = uint16_t __attribute__((ext_vector_type(Elements)));
    return __builtin_bit_cast(Pack<Elements>, *reinterpret_cast<const Vector *>(pointer));
}

template<int Elements>
__device__ inline void write_pack(uint16_t *pointer, Pack<Elements> value) {
    using Vector = uint16_t __attribute__((ext_vector_type(Elements)));
    *reinterpret_cast<Vector *>(pointer) = __builtin_bit_cast(Vector, value);
}

template<int Width, int Threads, int Elements, bool RoundNormalized, bool AddResidual = false>
__global__ void row_rms(const uint16_t *input, const uint16_t *weight, uint16_t *output,
                        int rows_per_group, int input_stride, int output_stride,
                        int input_group_stride, int output_group_stride, float epsilon,
                        uint16_t *residual = nullptr, int residual_stride = 0) {
    constexpr int peers = Threads / wave_size;
    constexpr int span = Threads * Elements;
    constexpr int iterations = (Width + span - 1) / span;
    const int thread = threadIdx.x;
    const int row = blockIdx.x;
    const size_t group = row / rows_per_group;
    const size_t inner_row = row % rows_per_group;
    const uint16_t *x = input + group * input_group_stride + inner_row * input_stride;
    uint16_t *y = output + group * output_group_stride + inner_row * output_stride;
    Pack<Elements> values[iterations];
    float combined[iterations][Elements];
    uint16_t *r = nullptr;
    if constexpr (AddResidual) r = residual + static_cast<size_t>(row) * residual_stride;
    float sum = 0.0f;

    #pragma unroll
    for (int i = 0; i < iterations; ++i) {
        int col = thread * Elements + i * span;
        if (col < Width) {
            if (col + Elements <= Width && (reinterpret_cast<uintptr_t>(x + col) % alignof(Pack<Elements>) == 0))
                values[i] = read_pack<Elements>(x + col);
            else {
                #pragma unroll
                for (int j = 0; j < Elements; ++j)
                    values[i].data[j] = col + j < Width ? x[col + j] : 0;
            }
            #pragma unroll
            for (int j = 0; j < Elements; ++j) {
                float v = unpack(values[i].data[j]);
                if constexpr (AddResidual) {
                    if (col + j < Width) {
                        v += unpack(r[col + j]);
                        r[col + j] = round_bf16(v);
                    }
                    combined[i][j] = v;
                }
                sum += v * v;
            }
        }
    }
    sum = wave_total(sum);
    if constexpr (peers > 1) {
        __shared__ float wave_sums[peers];
        if (thread % wave_size == 0) wave_sums[thread / wave_size] = sum;
        __syncthreads();
        // All waves read the same partials and compute the same final sum.
        sum = wave_total(thread % wave_size < peers ? wave_sums[thread % wave_size] : 0.0f);
    }
    float inv = rsqrtf(sum / Width + epsilon);
    #pragma unroll
    for (int i = 0; i < iterations; ++i) {
        int col = thread * Elements + i * span;
        if (col >= Width) continue;
        Pack<Elements> weights;
        if (col + Elements <= Width && reinterpret_cast<uintptr_t>(weight + col) % alignof(Pack<Elements>) == 0)
            weights = read_pack<Elements>(weight + col);
        else {
            #pragma unroll
            for (int j = 0; j < Elements; ++j)
                weights.data[j] = col + j < Width ? weight[col + j] : 0;
        }
        Pack<Elements> result;
        #pragma unroll
        for (int j = 0; j < Elements; ++j) {
            float value;
            if constexpr (AddResidual) value = combined[i][j];
            else value = unpack(values[i].data[j]);
            float normalized = value * inv;
            if constexpr (RoundNormalized) normalized = unpack(round_bf16(normalized));
            result.data[j] = round_bf16(normalized * unpack(weights.data[j]));
        }
        if (col + Elements <= Width && reinterpret_cast<uintptr_t>(y + col) % alignof(Pack<Elements>) == 0)
            write_pack<Elements>(y + col, result);
        else {
            #pragma unroll
            for (int j = 0; j < Elements; ++j) if (col + j < Width) y[col + j] = result.data[j];
        }
    }
}

// A direct launch returns the status of this enqueue. A host thread's last-error
// slot may still describe an earlier runtime call made during graph capture.
template<int Width, int Threads, int Elements, bool RoundNormalized, bool AddResidual = false>
mcError_t enqueue_rows(int rows, mcStream_t stream, const uint16_t *input,
                       const uint16_t *weight, uint16_t *output, int rows_per_group,
                       int input_stride, int output_stride, int input_group_stride,
                       int output_group_stride, float epsilon, uint16_t *residual = nullptr,
                       int residual_stride = 0) {
    void *arguments[] = {&input, &weight, &output, &rows_per_group, &input_stride,
                         &output_stride, &input_group_stride, &output_group_stride,
                         &epsilon, &residual, &residual_stride};
    const void *function = reinterpret_cast<const void *>(
        row_rms<Width, Threads, Elements, RoundNormalized, AddResidual>);
    return mcLaunchKernel(function, dim3(rows), dim3(Threads), arguments, 0, stream);
}

#ifndef BUILD_FUSED_ADD
extern "C" int launch_rms(const uint16_t *x, const uint16_t *w, uint16_t *out,
                          int rows, int signature, int rows_per_group, int input_stride, int output_stride,
                          int input_group_stride, int output_group_stride,
                          float epsilon, mcStream_t stream) {
    switch (signature) {
#include "rms_bindings.inc"
        default: return mcErrorInvalidValue;
    }
    return mcGetLastError();
}

#else
extern "C" int launch_fused_rms(uint16_t *x, uint16_t *residual, const uint16_t *weight,
                                int rows, int signature, int x_stride, int residual_stride,
                                float epsilon, mcStream_t stream) {
    switch (signature) {
#include "fused_rms_bindings.inc"
        default: return mcErrorInvalidValue;
    }
    return mcGetLastError();
}
#endif
