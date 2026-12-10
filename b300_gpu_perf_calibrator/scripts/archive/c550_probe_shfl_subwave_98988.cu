// Synthetic shuffle latency microprobe & sub-wave fused topk_softmax for C550 (Round 98988).
#include <mc_runtime.h>
#include <cstdint>
#include <math.h>

constexpr int WAVE_SIZE = 64;
constexpr unsigned long long FULL_WAVE = ~0ULL;

__device__ inline float unpack_bf16(uint16_t x) {
    return __uint_as_float(static_cast<unsigned>(x) << 16);
}

// =========================================================================
// Section A: Synthetic Shuffle Latency Microprobe (256 dependent hops)
// =========================================================================
template<int Delta, bool UseSync, int Iters>
__global__ void shfl_chain_kernel(float init_scale, float *__restrict__ out) {
    const int tid = threadIdx.x;
    float v = static_cast<float>(tid + 1) * init_scale;
    #pragma unroll 1
    for (int i = 0; i < Iters; ++i) {
        if constexpr (UseSync) {
            v = __shfl_xor_sync(FULL_WAVE, v, Delta, WAVE_SIZE);
        } else {
            v = __shfl_xor(v, Delta, WAVE_SIZE);
        }
        v = v + 1e-6f;
    }
    out[tid] = v;
}

template<int SubGroup, bool UseSync, int Iters>
__global__ void butterfly_pair_argmax_probe(float init_scale, float *__restrict__ out) {
    const int tid = threadIdx.x;
    float cur_v = static_cast<float>(tid + 1) * init_scale;
    int cur_e = tid;
    #pragma unroll 1
    for (int i = 0; i < Iters; ++i) {
        #pragma unroll
        for (int delta = SubGroup / 2; delta > 0; delta /= 2) {
            float ov;
            int oe;
            if constexpr (UseSync) {
                ov = __shfl_xor_sync(FULL_WAVE, cur_v, delta, WAVE_SIZE);
                oe = __shfl_xor_sync(FULL_WAVE, cur_e, delta, WAVE_SIZE);
            } else {
                ov = __shfl_xor(cur_v, delta, WAVE_SIZE);
                oe = __shfl_xor(cur_e, delta, WAVE_SIZE);
            }
            if (ov > cur_v || (ov == cur_v && oe < cur_e)) {
                cur_v = ov;
                cur_e = oe;
            }
        }
        cur_v = cur_v * 0.9999f + static_cast<float>(tid) * 1e-5f;
        cur_e = tid ^ (i & 7);
    }
    out[tid] = cur_v + static_cast<float>(cur_e);
}

// =========================================================================
// Section B: Sub-Wave Packed Fused TopK Softmax (G=16, 32, 64; plain __shfl_xor)
// =========================================================================
template<int PerLane, int SubGroup, int WavesPerCTA>
__global__ void subwave_topk_softmax_kernel(
    const uint16_t *__restrict__ logits,
    const uint8_t *__restrict__ padding,
    float *__restrict__ weights,
    int32_t *__restrict__ ids,
    int32_t *__restrict__ indices,
    int rows,
    int k
) {
    constexpr int rows_per_wave = WAVE_SIZE / SubGroup;
    constexpr int experts = SubGroup * PerLane;

    const int tid = threadIdx.x;
    const int wave_id = tid / WAVE_SIZE;
    const int lane = tid % WAVE_SIZE;
    const int sub_row = lane / SubGroup;
    const int sub_lane = lane % SubGroup;
    const int row = (blockIdx.x * WavesPerCTA + wave_id) * rows_per_wave + sub_row;
    const bool active = row < rows;

    const bool is_padded = active && (padding != nullptr && padding[row] != 0);
    if (is_padded) {
        if (sub_lane < k) {
            weights[static_cast<size_t>(row) * k + sub_lane] = 0.0f;
            ids[static_cast<size_t>(row) * k + sub_lane] = -1;
            indices[static_cast<size_t>(row) * k + sub_lane] = row + sub_lane * rows;
        }
        return;
    }

    float vals[PerLane];
    float lmax = -INFINITY;
    if (active) {
        const uint16_t *row_logits = logits + static_cast<size_t>(row) * experts;
        #pragma unroll
        for (int u = 0; u < PerLane; ++u) {
            float v = unpack_bf16(row_logits[sub_lane * PerLane + u]);
            vals[u] = v;
            lmax = fmaxf(lmax, v);
        }
    } else {
        #pragma unroll
        for (int u = 0; u < PerLane; ++u) {
            vals[u] = -INFINITY;
        }
    }
    #pragma unroll
    for (int delta = SubGroup / 2; delta > 0; delta /= 2) {
        lmax = fmaxf(lmax, __shfl_xor(lmax, delta, WAVE_SIZE));
    }

    float lsum = 0.0f;
    #pragma unroll
    for (int u = 0; u < PerLane; ++u) {
        float ev = active ? expf(vals[u] - lmax) : 0.0f;
        vals[u] = ev;
        lsum += ev;
    }
    #pragma unroll
    for (int delta = SubGroup / 2; delta > 0; delta /= 2) {
        lsum += __shfl_xor(lsum, delta, WAVE_SIZE);
    }
    const float inv_sum = active ? (1.0f / lsum) : 0.0f;
    #pragma unroll
    for (int u = 0; u < PerLane; ++u) {
        vals[u] *= inv_sum;
    }

    float w_sum = 0.0f;
    float my_w = 0.0f;
    int32_t my_id = 0;
    for (int t = 0; t < k; ++t) {
        float cur_v = -INFINITY;
        int cur_e = experts;
        #pragma unroll
        for (int u = 0; u < PerLane; ++u) {
            if (vals[u] > cur_v) {
                cur_v = vals[u];
                cur_e = sub_lane * PerLane + u;
            }
        }
        #pragma unroll
        for (int delta = SubGroup / 2; delta > 0; delta /= 2) {
            float ov = __shfl_xor(cur_v, delta, WAVE_SIZE);
            int oe = __shfl_xor(cur_e, delta, WAVE_SIZE);
            if (ov > cur_v || (ov == cur_v && oe < cur_e)) {
                cur_v = ov;
                cur_e = oe;
            }
        }
        w_sum += cur_v;
        if (sub_lane == t) {
            my_w = cur_v;
            my_id = cur_e;
        }
        if (cur_e / PerLane == sub_lane) {
            vals[cur_e % PerLane] = -INFINITY;
        }
    }

    if (active && sub_lane < k) {
        weights[static_cast<size_t>(row) * k + sub_lane] = my_w / w_sum;
        ids[static_cast<size_t>(row) * k + sub_lane] = my_id;
        indices[static_cast<size_t>(row) * k + sub_lane] = row + sub_lane * rows;
    }
}

extern "C" int launch_shfl_probe(int mode, float init_scale, float *out, mcStream_t stream) {
    switch (mode) {
        case 0: shfl_chain_kernel<1, false, 256><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 1: shfl_chain_kernel<2, false, 256><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 2: shfl_chain_kernel<4, false, 256><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 3: shfl_chain_kernel<8, false, 256><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 4: shfl_chain_kernel<16, false, 256><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 5: shfl_chain_kernel<32, false, 256><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 6: shfl_chain_kernel<1, true, 256><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 7: shfl_chain_kernel<2, true, 256><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 8: shfl_chain_kernel<4, true, 256><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 9: shfl_chain_kernel<8, true, 256><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 10: shfl_chain_kernel<16, true, 256><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 11: shfl_chain_kernel<32, true, 256><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 12: butterfly_pair_argmax_probe<64, false, 64><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 13: butterfly_pair_argmax_probe<32, false, 64><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 14: butterfly_pair_argmax_probe<16, false, 64><<<1, 64, 0, stream>>>(init_scale, out); break;
        case 15: shfl_chain_kernel<1, false, 0><<<1, 64, 0, stream>>>(init_scale, out); break;
        default: return mcErrorInvalidValue;
    }
    return static_cast<int>(mcGetLastError());
}

extern "C" int launch_subwave_topk_softmax(
    int subgroup, int waves_per_cta, int rows, int experts, int k,
    const uint16_t *logits, const uint8_t *padding,
    float *weights, int32_t *ids, int32_t *indices, mcStream_t stream
) {
    if (k <= 0 || k > subgroup || (experts % subgroup) != 0) {
        return mcErrorInvalidValue;
    }
    const int rows_per_wave = WAVE_SIZE / subgroup;
    const int rows_per_cta = rows_per_wave * waves_per_cta;
    const int grid = (rows + rows_per_cta - 1) / rows_per_cta;
    const int threads = WAVE_SIZE * waves_per_cta;
    const int per_lane = experts / subgroup;

    if (subgroup == 16 && waves_per_cta == 1) {
        if (per_lane == 4) {
            subwave_topk_softmax_kernel<4, 16, 1><<<grid, threads, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
        if (per_lane == 8) {
            subwave_topk_softmax_kernel<8, 16, 1><<<grid, threads, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
    } else if (subgroup == 32 && waves_per_cta == 1) {
        if (per_lane == 2) {
            subwave_topk_softmax_kernel<2, 32, 1><<<grid, threads, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
        if (per_lane == 4) {
            subwave_topk_softmax_kernel<4, 32, 1><<<grid, threads, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
        if (per_lane == 8) {
            subwave_topk_softmax_kernel<8, 32, 1><<<grid, threads, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
    } else if (subgroup == 32 && waves_per_cta == 4) {
        if (per_lane == 2) {
            subwave_topk_softmax_kernel<2, 32, 4><<<grid, threads, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
        if (per_lane == 4) {
            subwave_topk_softmax_kernel<4, 32, 4><<<grid, threads, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
        if (per_lane == 8) {
            subwave_topk_softmax_kernel<8, 32, 4><<<grid, threads, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
    } else if (subgroup == 64 && waves_per_cta == 1) {
        if (per_lane == 1) {
            subwave_topk_softmax_kernel<1, 64, 1><<<grid, threads, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
        if (per_lane == 2) {
            subwave_topk_softmax_kernel<2, 64, 1><<<grid, threads, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
        if (per_lane == 4) {
            subwave_topk_softmax_kernel<4, 64, 1><<<grid, threads, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
    }
    return mcErrorInvalidValue;
}
