// Reduce contiguous FP32 frames. Each CTA owns Rows rows and traverses Panels in order.
#include <mc_runtime.h>
#include <cmath>

__device__ float peak_max(float a, float b) {
    return isnan(a) || isnan(b) ? NAN : fmaxf(a, b);
}

__device__ float wave_max(float value) {
    for (int stride = 32; stride > 0; stride /= 2) {
        union { float f; int i; } peer{value};
        peer.i = __shfl_xor(peer.i, stride, 64);
        value = peak_max(value, peer.f);
    }
    return value;
}

template<int M, int N, int Rows, int Panel, int Threads>
__global__ void frame_peak(const float* x, float* out) {
    constexpr int waves = Threads / 64;
    constexpr int groups = Rows < waves ? Rows : waves;
    constexpr int waves_per_row = waves / groups;
    __shared__ float partial[waves];
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int group = wave / waves_per_row;
    const int subwave = wave % waves_per_row;
    for (int first = 0; first < Rows; first += groups) {
        const int row = blockIdx.x * Rows + first + group;
        const bool active = group < groups && first + group < Rows && row < M;
        float value = 0.f;
        if (active) {
            for (int panel = 0; panel < N; panel += Panel) {
                for (int i = subwave * 64 + lane; i < Panel && panel + i < N; i += 64 * waves_per_row) {
                    value = peak_max(value, fabsf(x[row * N + panel + i]));
                }
            }
        }
        value = wave_max(value);
        if constexpr (waves_per_row == 1) {
            if (active && lane == 0) out[row] = value;
        } else {
            if (lane == 0) partial[wave] = value;
            __syncthreads();
            if (active && subwave == 0 && lane == 0) {
                for (int i = 1; i < waves_per_row; ++i) value = peak_max(value, partial[wave + i]);
                out[row] = value;
            }
            __syncthreads();
        }
    }
}
#include "peak_bindings.inc"
