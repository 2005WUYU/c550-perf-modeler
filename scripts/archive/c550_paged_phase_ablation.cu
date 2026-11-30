// Causal phase ablation for single-query token-owned paged GQA on C550.
// Isolates: S0 empty, S1a linear QK, S1b paged QK, S2 QK+CTA max, S3 +exp+PV, S4 full packed.
#include <mc_runtime.h>
#include <cmath>
#include <cstdint>

using Bf16 = uint16_t;
template<int E> struct alignas(2 * E) Vector { Bf16 x[E]; };
__device__ inline float widen(Bf16 x) { return __uint_as_float(unsigned(x) << 16); }
__device__ inline Bf16 narrow(float x) {
    const unsigned v = __float_as_uint(x);
    return Bf16((v + 0x7fffu + ((v >> 16) & 1u)) >> 16);
}

template<int Depth, int Stripe, int ItemsPerLane, int Threads, int Panel, int Page, int Ell, int Heads, int KvHeads, int Stage>
__global__ void paged_phase_ablation(const Bf16* query, const Bf16* pool, const int* table, Bf16* out) {
    if constexpr (Stage == 0) {
        return;
    }
    constexpr int Wave = 64, Waves = Threads / Wave;
    constexpr int Lanes = Depth / ItemsPerLane < Wave ? Depth / ItemsPerLane : Wave;
    constexpr int TokenGroups = Threads / Lanes;
    constexpr int Tokens = (Panel + TokenGroups - 1) / TokenGroups;
    constexpr int KGroups = Depth / (Lanes * ItemsPerLane);
    constexpr int Components = Stripe < Lanes * ItemsPerLane ? ItemsPerLane : Stripe / Lanes;
    static_assert(Depth % ItemsPerLane == 0 && Stripe % ItemsPerLane == 0 && Stripe <= Depth);
    const int tid = threadIdx.x, lane = tid % Wave, wave = tid / Wave;
    const int sub = lane % Lanes, token_group = tid / Lanes;
    const int head = blockIdx.y, kv_head = head / (Heads / KvHeads), stripe = blockIdx.x * Stripe;
    const bool emits = sub * ItemsPerLane < Stripe;
    __shared__ float partial[Waves][Stripe + 1];
    float q[KGroups][ItemsPerLane];
    #pragma unroll
    for (int i = 0; i < KGroups; ++i) {
        const auto v = *reinterpret_cast<const Vector<ItemsPerLane>*>(query + head * Depth + (sub + i * Lanes) * ItemsPerLane);
        #pragma unroll
        for (int j = 0; j < ItemsPerLane; ++j) q[i][j] = widen(v.x[j]);
    }
    float running_max = -INFINITY, denominator = 0, results[Components] = {};
    float sink = 0.0f;
    for (int start = 0; start < Ell; start += Panel) {
        int rows[Tokens];
        float scores[Tokens];
        float maximum = -INFINITY;
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int offset = token_group + t * TokenGroups;
            const int token = start + offset;
            rows[t] = -1;
            float score = -INFINITY;
            if (offset < Panel && token < Ell) {
                const int slot = (Stage == 1) ? token : (table[token / Page] * Page + token % Page);
                rows[t] = (slot * KvHeads + kv_head) * (2 * Depth);
                float value = 0;
                #pragma unroll
                for (int i = 0; i < KGroups; ++i) {
                    const auto k = *reinterpret_cast<const Vector<ItemsPerLane>*>(pool + rows[t] + (sub + i * Lanes) * ItemsPerLane);
                    #pragma unroll
                    for (int j = 0; j < ItemsPerLane; ++j) value = fmaf(q[i][j], widen(k.x[j]), value);
                }
                score = value;
                sink += value;
            }
            if constexpr (Stage >= 3) {
                #pragma unroll
                for (int step = Lanes / 2; step; step /= 2) score += __shfl_xor(score, step, Wave);
                score *= rsqrtf(float(Depth));
                scores[t] = score;
                maximum = fmaxf(maximum, score);
            }
        }
        if constexpr (Stage <= 2) {
            continue;
        }
        #pragma unroll
        for (int step = Wave / 2; step >= Lanes; step /= 2) maximum = fmaxf(maximum, __shfl_xor(maximum, step, Wave));
        if constexpr (Waves > 1) {
            if (lane == 0) partial[wave][0] = maximum;
            __syncthreads();
            maximum = lane < Waves ? partial[lane][0] : -INFINITY;
            #pragma unroll
            for (int step = Waves / 2; step; step /= 2) maximum = fmaxf(maximum, __shfl_xor(maximum, step, Wave));
            maximum = __shfl(maximum, 0, Wave);
            __syncthreads();
        }
        const float next = fmaxf(running_max, maximum);
        sink += next;
        if constexpr (Stage == 3) {
            for (int t = 0; t < Tokens; ++t) sink += scores[t];
            running_max = next;
            continue;
        }
        float accum[Components] = {};
        float mass = 0;
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float p = expf(scores[t] - next);
            mass += p;
            if (emits && rows[t] >= 0) {
                #pragma unroll
                for (int j = 0; j < Components / ItemsPerLane; ++j) {
                    const auto value = *reinterpret_cast<const Vector<ItemsPerLane>*>(
                        pool + rows[t] + Depth + stripe + (sub + j * Lanes) * ItemsPerLane);
                    #pragma unroll
                    for (int e = 0; e < ItemsPerLane; ++e) accum[j * ItemsPerLane + e] = fmaf(p, widen(value.x[e]), accum[j * ItemsPerLane + e]);
                }
            }
        }
        if constexpr (Stage == 4) {
            sink += mass;
            #pragma unroll
            for (int j = 0; j < Components; ++j) sink += accum[j];
            running_max = next;
            continue;
        }
        #pragma unroll
        for (int step = Wave / 2; step >= Lanes; step /= 2) {
            mass += __shfl_xor(mass, step, Wave);
            #pragma unroll
            for (int j = 0; j < Components; ++j) accum[j] += __shfl_xor(accum[j], step, Wave);
        }
        if constexpr (Waves > 1) {
            if (lane == 0) partial[wave][Stripe] = mass;
            if (lane < Lanes && emits) {
                #pragma unroll
                for (int j = 0; j < Components; ++j) partial[wave][(sub + j / ItemsPerLane * Lanes) * ItemsPerLane + j % ItemsPerLane] = accum[j];
            }
            __syncthreads();
            if (wave == 0 && lane < Lanes && emits) {
                mass = 0;
                #pragma unroll
                for (int j = 0; j < Components; ++j) accum[j] = 0;
                #pragma unroll
                for (int w = 0; w < Waves; ++w) {
                    mass += partial[w][Stripe];
                    #pragma unroll
                    for (int j = 0; j < Components; ++j) accum[j] += partial[w][(sub + j / ItemsPerLane * Lanes) * ItemsPerLane + j % ItemsPerLane];
                }
            }
            if constexpr (Panel < Ell) __syncthreads();
        }
        const float carry = expf(running_max - next);
        denominator = fmaf(denominator, carry, mass);
        #pragma unroll
        for (int j = 0; j < Components; ++j) results[j] = fmaf(results[j], carry, accum[j]);
        running_max = next;
    }
    if constexpr (Stage <= 4) {
        if (sink == 1.234567e30f) out[tid % Depth] = narrow(sink);
        return;
    }
    if (wave == 0 && lane < Lanes && emits) {
        #pragma unroll
        for (int group = 0; group < Components / ItemsPerLane; ++group) {
            Bf16* destination = out + head * Depth + stripe + (sub + group * Lanes) * ItemsPerLane;
            using OutputVector = Bf16 __attribute__((ext_vector_type(ItemsPerLane)));
            OutputVector value;
            #pragma unroll
            for (int i = 0; i < ItemsPerLane; ++i) value[i] = narrow(results[group * ItemsPerLane + i] / denominator);
            *reinterpret_cast<OutputVector*>(destination) = value;
        }
    }
}

extern "C" int run_ablation(int config, const Bf16* q, const Bf16* pool, const int* table, Bf16* out, mcStream_t stream) {
    switch (config) {
#include "ablation_launches.inc"
    default: return -1;
    }
    return int(mcGetLastError());
}
