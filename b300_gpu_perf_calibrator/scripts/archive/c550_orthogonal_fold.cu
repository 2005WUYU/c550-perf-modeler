// An independent two-axis FP32 reduction. The first axis partitions a wave into
// contiguous groups. The second axis combines these groups and all CTA waves across
// one or more output channels per lane.
#include <mc_runtime.h>
#include <cmath>

template<int Lanes, int Waves, int Items, bool Exchange, int Channels = 1>
__global__ void orthogonal_fold(const float *seed, float *out, int rounds) {
    __shared__ float partial[Waves][Lanes * Channels + 1];
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
    const int channel = lane % Lanes;
    float data[Items];
    const float x = seed[tid];
    #pragma unroll
    for (int i = 0; i < Items; ++i) data[i] = fmaf(x, float(i + 1) / (Items + 1), 0.25f);
    for (int r = 0; r < rounds; ++r) {
        float rows[Items];
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            float v = data[i];
            #pragma unroll
            for (int step = Lanes / 2; step; step /= 2) {
                if constexpr (Exchange) v += __shfl_xor(v, step, 64);
            }
            rows[i] = v / Lanes;
        }
        float peak = rows[0];
        #pragma unroll
        for (int i = 1; i < Items; ++i) peak = fmaxf(peak, rows[i]);
        #pragma unroll
        for (int step = 32; step >= Lanes; step /= 2) {
            if constexpr (Exchange) peak = fmaxf(peak, __shfl_xor(peak, step, 64));
        }
        if constexpr (Exchange && Waves > 1) {
            if (lane == 0) partial[wave][0] = peak;
            __syncthreads();
            peak = lane < Waves ? partial[lane][0] : -INFINITY;
            #pragma unroll
            for (int step = Waves / 2; step; step /= 2) peak = fmaxf(peak, __shfl_xor(peak, step, 64));
            peak = __shfl(peak, 0, 64);
            __syncthreads();
        }
        float accum[Channels] = {};
        float mass = 0.0f;
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const float w = exp2f(rows[i] - peak);
            if constexpr (Channels > 1) mass += w;
            #pragma unroll
            for (int c = 0; c < Channels; ++c) {
                const float val = (Channels == 1) ? data[i] : (data[i] + float(c) * 0.03125f);
                accum[c] = fmaf(w, val, accum[c]);
            }
        }
        #pragma unroll
        for (int step = 32; step >= Lanes; step /= 2) {
            if constexpr (Exchange) {
                if constexpr (Channels > 1) mass += __shfl_xor(mass, step, 64);
                #pragma unroll
                for (int c = 0; c < Channels; ++c) accum[c] += __shfl_xor(accum[c], step, 64);
            }
        }
        if constexpr (Exchange && Waves > 1) {
            if constexpr (Channels > 1) {
                if (lane == 0) partial[wave][Lanes * Channels] = mass;
            }
            if (lane < Lanes) {
                #pragma unroll
                for (int c = 0; c < Channels; ++c) partial[wave][lane * Channels + c] = accum[c];
            }
            __syncthreads();
            {
                float sum_mass = 0.0f;
                float sum[Channels] = {};
                #pragma unroll
                for (int w = 0; w < Waves; ++w) {
                    if constexpr (Channels > 1) sum_mass += partial[w][Lanes * Channels];
                    #pragma unroll
                    for (int c = 0; c < Channels; ++c) sum[c] += partial[w][channel * Channels + c];
                }
                if constexpr (Channels > 1) mass = sum_mass;
                #pragma unroll
                for (int c = 0; c < Channels; ++c) accum[c] = sum[c];
            }
            __syncthreads();
        }
        float mix = 0.0f;
        #pragma unroll
        for (int c = 0; c < Channels; ++c) mix += accum[c];
        const float denom = (Channels == 1) ? float(Items * Waves * (64 / Lanes))
                                            : (float(Channels) * (mass > 0.0f ? mass : 1.0f));
        const float next = mix / denom;
        #pragma unroll
        for (int i = 0; i < Items; ++i) data[i] = fmaf(data[i], 0.25f, next * 0.25f + x * 0.25f);
    }
    if (lane < Lanes) out[blockIdx.x * (64 * Waves) + tid] = data[0];
}

extern "C" int run_fold(int config, const float *seed, float *out, int grid,
                        int rounds, mcStream_t stream) {
    switch (config) {
#include "fold_launches.inc"
    default: return -1;
    }
    return int(mcGetLastError());
}
