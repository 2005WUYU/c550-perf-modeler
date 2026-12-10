// Fused wave/register micro-kernels for Iteration Round 98987 on MetaX C550.
#include <mc_runtime.h>
#include <cstdint>
#include <math.h>

constexpr int WAVE_SIZE = 64;
constexpr unsigned long long FULL_WAVE = ~0ULL;

__device__ inline float unpack_bf16(uint16_t x) {
    return __uint_as_float(static_cast<unsigned>(x) << 16);
}

__device__ inline uint16_t round_bf16(float x) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((bits >> 16) | 0x40U);
    }
    return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

template<int Elements>
struct alignas(2 * Elements) Pack {
    uint16_t data[Elements];
};

template<int Elements>
__device__ inline Pack<Elements> read_pack(const uint16_t *ptr) {
    using Vector = uint16_t __attribute__((ext_vector_type(Elements)));
    return __builtin_bit_cast(Pack<Elements>, *reinterpret_cast<const Vector *>(ptr));
}

template<int Elements>
__device__ inline void write_pack(uint16_t *ptr, Pack<Elements> val) {
    using Vector = uint16_t __attribute__((ext_vector_type(Elements)));
    *reinterpret_cast<Vector *>(ptr) = __builtin_bit_cast(Vector, val);
}

// =========================================================================
// 1. RMSNorm (supports 3D strided [T, H, D] and 2D contiguous [M, D])
// =========================================================================
template<int Dim, int Elements, int RowsPerWave>
__global__ void rms_norm_subwave_kernel(
    const uint16_t *__restrict__ x,
    const uint16_t *__restrict__ weight,
    uint16_t *__restrict__ out,
    int total_rows,
    int heads,
    int x_s0,
    int x_s1,
    int out_s0,
    int out_s1,
    float eps
) {
    constexpr int lanes_per_row = Dim / Elements;  // 16 for (128,8), 32 for (256,8), 64 for (128,2)
    const int tid = threadIdx.x;
    const int wave_row = tid / lanes_per_row;
    const int lane_in_row = tid % lanes_per_row;
    const int row = blockIdx.x * RowsPerWave + wave_row;
    if (wave_row >= RowsPerWave || row >= total_rows) {
        return;
    }

    const int batch = row / heads;
    const int head = row % heads;
    const uint16_t *x_ptr = x + static_cast<size_t>(batch) * x_s0 + static_cast<size_t>(head) * x_s1;
    uint16_t *out_ptr = out + static_cast<size_t>(batch) * out_s0 + static_cast<size_t>(head) * out_s1;

    const int col = lane_in_row * Elements;
    Pack<Elements> xv = read_pack<Elements>(x_ptr + col);
    Pack<Elements> wv = read_pack<Elements>(weight + col);

    float xf[Elements];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < Elements; ++i) {
        float v = unpack_bf16(xv.data[i]);
        xf[i] = v;
        sq += v * v;
    }
    #pragma unroll
    for (int delta = lanes_per_row / 2; delta > 0; delta /= 2) {
        sq += __shfl_xor_sync(FULL_WAVE, sq, delta, WAVE_SIZE);
    }

    const float inv = rsqrtf(sq / static_cast<float>(Dim) + eps);
    Pack<Elements> yv;
    #pragma unroll
    for (int i = 0; i < Elements; ++i) {
        float nrm = unpack_bf16(round_bf16(xf[i] * inv));
        yv.data[i] = round_bf16(nrm * unpack_bf16(wv.data[i]));
    }
    write_pack<Elements>(out_ptr + col, yv);
}

template<int Dim, int Elements>
__global__ void rms_norm_multiwave_kernel(
    const uint16_t *__restrict__ x,
    const uint16_t *__restrict__ weight,
    uint16_t *__restrict__ out,
    int total_rows,
    int heads,
    int x_s0,
    int x_s1,
    int out_s0,
    int out_s1,
    float eps
) {
    // 2 waves (128 threads), Elements=2 -> Dim=256
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    if (row >= total_rows) {
        return;
    }
    const int batch = row / heads;
    const int head = row % heads;
    const uint16_t *x_ptr = x + static_cast<size_t>(batch) * x_s0 + static_cast<size_t>(head) * x_s1;
    uint16_t *out_ptr = out + static_cast<size_t>(batch) * out_s0 + static_cast<size_t>(head) * out_s1;
    const int col = tid * Elements;
    Pack<Elements> xv = read_pack<Elements>(x_ptr + col);
    Pack<Elements> wv = read_pack<Elements>(weight + col);

    float xf[Elements];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < Elements; ++i) {
        float v = unpack_bf16(xv.data[i]);
        xf[i] = v;
        sq += v * v;
    }
    #pragma unroll
    for (int delta = WAVE_SIZE / 2; delta > 0; delta /= 2) {
        sq += __shfl_xor_sync(FULL_WAVE, sq, delta, WAVE_SIZE);
    }
    __shared__ float wave_sums[2];
    if (tid % WAVE_SIZE == 0) {
        wave_sums[tid / WAVE_SIZE] = sq;
    }
    __syncthreads();
    sq = wave_sums[0] + wave_sums[1];
    const float inv = rsqrtf(sq / static_cast<float>(Dim) + eps);
    Pack<Elements> yv;
    #pragma unroll
    for (int i = 0; i < Elements; ++i) {
        float nrm = unpack_bf16(round_bf16(xf[i] * inv));
        yv.data[i] = round_bf16(nrm * unpack_bf16(wv.data[i]));
    }
    write_pack<Elements>(out_ptr + col, yv);
}

// =========================================================================
// 2. SiLU and Mul
// =========================================================================
template<int Threads, int Elements>
__global__ void silu_and_mul_kernel(
    const uint16_t *__restrict__ x,
    uint16_t *__restrict__ out,
    int rows,
    int half_d
) {
    const int vecs_per_row = half_d / Elements;
    const int total_vecs = rows * vecs_per_row;
    const int idx = blockIdx.x * Threads + threadIdx.x;
    if (idx >= total_vecs) {
        return;
    }
    const int row = idx / vecs_per_row;
    const int col = (idx % vecs_per_row) * Elements;
    const uint16_t *row_x = x + static_cast<size_t>(row) * (2 * half_d);
    Pack<Elements> g = read_pack<Elements>(row_x + col);
    Pack<Elements> u = read_pack<Elements>(row_x + half_d + col);
    Pack<Elements> y;
    #pragma unroll
    for (int i = 0; i < Elements; ++i) {
        float gf = unpack_bf16(g.data[i]);
        float uf = unpack_bf16(u.data[i]);
        float sig = 1.0f / (1.0f + expf(-gf));
        y.data[i] = round_bf16((gf * sig) * uf);
    }
    write_pack<Elements>(out + static_cast<size_t>(row) * half_d + col, y);
}

// =========================================================================
// 3. MoE Sum (reduce k=8 experts in FP32 registers)
// =========================================================================
template<int Threads, int Elements, int Experts>
__global__ void moe_sum_kernel(
    const uint16_t *__restrict__ x,
    uint16_t *__restrict__ out,
    int tokens,
    int hidden
) {
    const int vecs_per_tok = hidden / Elements;
    const int total_vecs = tokens * vecs_per_tok;
    const int idx = blockIdx.x * Threads + threadIdx.x;
    if (idx >= total_vecs) {
        return;
    }
    const int tok = idx / vecs_per_tok;
    const int col = (idx % vecs_per_tok) * Elements;
    const uint16_t *base = x + static_cast<size_t>(tok) * Experts * hidden + col;
    float acc[Elements];
    #pragma unroll
    for (int i = 0; i < Elements; ++i) {
        acc[i] = 0.0f;
    }
    #pragma unroll
    for (int e = 0; e < Experts; ++e) {
        Pack<Elements> p = read_pack<Elements>(base + static_cast<size_t>(e) * hidden);
        #pragma unroll
        for (int i = 0; i < Elements; ++i) {
            acc[i] += unpack_bf16(p.data[i]);
        }
    }
    Pack<Elements> y;
    #pragma unroll
    for (int i = 0; i < Elements; ++i) {
        y.data[i] = round_bf16(acc[i]);
    }
    write_pack<Elements>(out + static_cast<size_t>(tok) * hidden + col, y);
}

// =========================================================================
// 4. Fused Single-Wave TopK Softmax + Renorm + Indices Store
// =========================================================================
template<int PerLane, int WavesPerCTA>
__global__ void wave_topk_softmax_kernel(
    const uint16_t *__restrict__ logits,
    const uint8_t *__restrict__ padding,
    float *__restrict__ weights,
    int32_t *__restrict__ ids,
    int32_t *__restrict__ indices,
    int rows,
    int k
) {
    const int tid = threadIdx.x;
    const int wave_id = tid / WAVE_SIZE;
    const int lane = tid % WAVE_SIZE;
    const int row = blockIdx.x * WavesPerCTA + wave_id;
    if (row >= rows) {
        return;
    }
    if (padding != nullptr && padding[row] != 0) {
        if (lane < k) {
            weights[static_cast<size_t>(row) * k + lane] = 0.0f;
            ids[static_cast<size_t>(row) * k + lane] = -1;
            indices[static_cast<size_t>(row) * k + lane] = row + lane * rows;
        }
        return;
    }

    constexpr int experts = WAVE_SIZE * PerLane;
    const uint16_t *row_logits = logits + static_cast<size_t>(row) * experts;
    float vals[PerLane];
    float lmax = -INFINITY;
    #pragma unroll
    for (int u = 0; u < PerLane; ++u) {
        float v = unpack_bf16(row_logits[lane * PerLane + u]);
        vals[u] = v;
        lmax = fmaxf(lmax, v);
    }
    #pragma unroll
    for (int delta = WAVE_SIZE / 2; delta > 0; delta /= 2) {
        lmax = fmaxf(lmax, __shfl_xor_sync(FULL_WAVE, lmax, delta, WAVE_SIZE));
    }

    float lsum = 0.0f;
    #pragma unroll
    for (int u = 0; u < PerLane; ++u) {
        float ev = expf(vals[u] - lmax);
        vals[u] = ev;
        lsum += ev;
    }
    #pragma unroll
    for (int delta = WAVE_SIZE / 2; delta > 0; delta /= 2) {
        lsum += __shfl_xor_sync(FULL_WAVE, lsum, delta, WAVE_SIZE);
    }
    const float inv_sum = 1.0f / lsum;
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
                cur_e = lane * PerLane + u;
            }
        }
        #pragma unroll
        for (int delta = WAVE_SIZE / 2; delta > 0; delta /= 2) {
            float ov = __shfl_xor_sync(FULL_WAVE, cur_v, delta, WAVE_SIZE);
            int oe = __shfl_xor_sync(FULL_WAVE, cur_e, delta, WAVE_SIZE);
            if (ov > cur_v || (ov == cur_v && oe < cur_e)) {
                cur_v = ov;
                cur_e = oe;
            }
        }
        w_sum += cur_v;
        if (lane == t) {
            my_w = cur_v;
            my_id = cur_e;
        }
        if (cur_e / PerLane == lane) {
            vals[cur_e % PerLane] = -INFINITY;
        }
    }

    if (lane < k) {
        weights[static_cast<size_t>(row) * k + lane] = my_w / w_sum;
        ids[static_cast<size_t>(row) * k + lane] = my_id;
        indices[static_cast<size_t>(row) * k + lane] = row + lane * rows;
    }
}

// =========================================================================
// C ABI Launchers
// =========================================================================
extern "C" int launch_rms_norm(
    int mode, int batch, int heads, int dim,
    int x_s0, int x_s1, int out_s0, int out_s1, float eps,
    const uint16_t *x, const uint16_t *w, uint16_t *out, mcStream_t stream
) {
    const int total_rows = batch * heads;
    if (dim == 128) {
        if (mode == 0) {
            rms_norm_subwave_kernel<128, 8, 1><<<total_rows, 64, 0, stream>>>(
                x, w, out, total_rows, heads, x_s0, x_s1, out_s0, out_s1, eps);
            return static_cast<int>(mcGetLastError());
        }
        if (mode == 1) {
            int grid = (total_rows + 3) / 4;
            rms_norm_subwave_kernel<128, 8, 4><<<grid, 64, 0, stream>>>(
                x, w, out, total_rows, heads, x_s0, x_s1, out_s0, out_s1, eps);
            return static_cast<int>(mcGetLastError());
        }
        if (mode == 2) {
            rms_norm_subwave_kernel<128, 2, 1><<<total_rows, 64, 0, stream>>>(
                x, w, out, total_rows, heads, x_s0, x_s1, out_s0, out_s1, eps);
            return static_cast<int>(mcGetLastError());
        }
    } else if (dim == 256) {
        if (mode == 0) {
            rms_norm_subwave_kernel<256, 8, 1><<<total_rows, 64, 0, stream>>>(
                x, w, out, total_rows, heads, x_s0, x_s1, out_s0, out_s1, eps);
            return static_cast<int>(mcGetLastError());
        }
        if (mode == 1) {
            int grid = (total_rows + 1) / 2;
            rms_norm_subwave_kernel<256, 8, 2><<<grid, 64, 0, stream>>>(
                x, w, out, total_rows, heads, x_s0, x_s1, out_s0, out_s1, eps);
            return static_cast<int>(mcGetLastError());
        }
        if (mode == 2) {
            rms_norm_multiwave_kernel<256, 2><<<total_rows, 128, 0, stream>>>(
                x, w, out, total_rows, heads, x_s0, x_s1, out_s0, out_s1, eps);
            return static_cast<int>(mcGetLastError());
        }
    }
    return mcErrorInvalidValue;
}

extern "C" int launch_silu_and_mul(
    int mode, int rows, int half_d,
    const uint16_t *x, uint16_t *out, mcStream_t stream
) {
    const int total = rows * half_d;
    if (mode == 0) {
        int grid = (total / 8 + 127) / 128;
        silu_and_mul_kernel<128, 8><<<grid, 128, 0, stream>>>(x, out, rows, half_d);
        return static_cast<int>(mcGetLastError());
    }
    if (mode == 1) {
        int grid = (total / 8 + 255) / 256;
        silu_and_mul_kernel<256, 8><<<grid, 256, 0, stream>>>(x, out, rows, half_d);
        return static_cast<int>(mcGetLastError());
    }
    if (mode == 2) {
        int grid = (total / 8 + 511) / 512;
        silu_and_mul_kernel<512, 8><<<grid, 512, 0, stream>>>(x, out, rows, half_d);
        return static_cast<int>(mcGetLastError());
    }
    if (mode == 3) {
        int grid = (total / 2 + 127) / 128;
        silu_and_mul_kernel<128, 2><<<grid, 128, 0, stream>>>(x, out, rows, half_d);
        return static_cast<int>(mcGetLastError());
    }
    if (mode == 4) {
        int grid = (total / 2 + 511) / 512;
        silu_and_mul_kernel<512, 2><<<grid, 512, 0, stream>>>(x, out, rows, half_d);
        return static_cast<int>(mcGetLastError());
    }
    if (mode == 5) {
        int grid = (total / 2 + 255) / 256;
        silu_and_mul_kernel<256, 2><<<grid, 256, 0, stream>>>(x, out, rows, half_d);
        return static_cast<int>(mcGetLastError());
    }
    return mcErrorInvalidValue;
}

extern "C" int launch_moe_sum(
    int mode, int tokens, int experts, int hidden,
    const uint16_t *x, uint16_t *out, mcStream_t stream
) {
    if (experts != 8) {
        return mcErrorInvalidValue;
    }
    const int total = tokens * hidden;
    if (mode == 0) {
        int grid = (total / 8 + 511) / 512;
        moe_sum_kernel<512, 8, 8><<<grid, 512, 0, stream>>>(x, out, tokens, hidden);
        return static_cast<int>(mcGetLastError());
    }
    if (mode == 1) {
        int grid = (total / 8 + 255) / 256;
        moe_sum_kernel<256, 8, 8><<<grid, 256, 0, stream>>>(x, out, tokens, hidden);
        return static_cast<int>(mcGetLastError());
    }
    if (mode == 2) {
        int grid = (total / 2 + 511) / 512;
        moe_sum_kernel<512, 2, 8><<<grid, 512, 0, stream>>>(x, out, tokens, hidden);
        return static_cast<int>(mcGetLastError());
    }
    return mcErrorInvalidValue;
}

extern "C" int launch_wave_topk_softmax(
    int mode, int rows, int experts, int k,
    const uint16_t *logits, const uint8_t *padding,
    float *weights, int32_t *ids, int32_t *indices, mcStream_t stream
) {
    if (k <= 0 || k > WAVE_SIZE) {
        return mcErrorInvalidValue;
    }
    if (experts == 64) {
        if (mode == 0) {
            wave_topk_softmax_kernel<1, 1><<<rows, 64, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
        if (mode == 1) {
            int grid = (rows + 3) / 4;
            wave_topk_softmax_kernel<1, 4><<<grid, 256, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
    } else if (experts == 128) {
        if (mode == 0) {
            wave_topk_softmax_kernel<2, 1><<<rows, 64, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
        if (mode == 1) {
            int grid = (rows + 3) / 4;
            wave_topk_softmax_kernel<2, 4><<<grid, 256, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
    } else if (experts == 256) {
        if (mode == 0) {
            wave_topk_softmax_kernel<4, 1><<<rows, 64, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
        if (mode == 1) {
            int grid = (rows + 3) / 4;
            wave_topk_softmax_kernel<4, 4><<<grid, 256, 0, stream>>>(
                logits, padding, weights, ids, indices, rows, k);
            return static_cast<int>(mcGetLastError());
        }
    }
    return mcErrorInvalidValue;
}
