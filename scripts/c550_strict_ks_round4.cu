#include <mc_runtime.h>
#include <common/maca_bfloat16.h>
#include <cmath>
#include <cstdint>

namespace ks4_attn {

using Word = uint16_t;
using Pair = int __attribute__((ext_vector_type(2)));
using Fragment = float __attribute__((ext_vector_type(4)));
using Pack = unsigned __attribute__((ext_vector_type(4)));
constexpr int Width = 128;
constexpr int Wave = 64;
constexpr unsigned long long Mask = 0xffffffffffffffffULL;

__device__ inline Word round_bf(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ inline Pair pack_four(Word a, Word b, Word c, Word d) {
    return Pair{int(unsigned(a) | (unsigned(b) << 16)),
                int(unsigned(c) | (unsigned(d) << 16))};
}

// Each vector has one issuing lane and a consecutive destination. The transpose
// needed for PV is applied on reads of the shared V tile.
template<int Cols, int Panel, int Threads>
__device__ inline void stage(const Word *src, Word *dst) {
    constexpr int Vecs = Cols / 8;
    for (int i = threadIdx.x; i < Panel * Vecs; i += Threads) {
        const int t = i / Vecs, vec = (i % Vecs) ^ (t % Vecs);
        auto *from = const_cast<Word *>(src + t * Width + vec * 8);
        __builtin_mxc_ldg_b128_bsm(dst + i * 8, from, 0, -1, true, true, false, true);
    }
}

template<int Stripe>
__device__ inline Word read_value(const Word *v, int token, int channel) {
    const int vec = (channel / 8) ^ (token % (Stripe / 8));
    return v[token * Stripe + vec * 8 + channel % 8];
}

// One CTA owns the eight query heads sharing a KV head and three consecutive
// 32-token panels. The first two waves compute QK, and all eight compute PV.
template<int Stripe, int Panel, int Threads, int Splits>
__global__ void splitkv_main(const Word *q, const Word *k, const Word *v, float *workspace) {
    constexpr int Heads = 8, Rows = 256, Tokens = 1536;
    constexpr int Panels = Tokens / (Panel * Splits);
    constexpr int States = Rows * Splits;
    const int tid = threadIdx.x, wave = tid / Wave, lane = tid % Wave;
    const int atom = lane % 16, quarter = lane / 16;
    const int group = blockIdx.x / Splits, split = blockIdx.x % Splits;
    const int first_row = group * Heads;
    const int first_token = split * Panels * Panel;
    k += (group * Tokens + first_token) * Width;
    v += (group * Tokens + first_token) * Width;
    union alignas(16) KeyTile {
        Word key[Panel * Width];
        struct {
            Word prob[Heads][Panel];
            float rescale[Heads];
        } pv;
    };
    __shared__ KeyTile scratch;
    __shared__ __align__(16) Word value[Panel * Stripe];
    __shared__ float scores[Heads][Panel];

    Pack query[Width / 32] = {};
    if (wave < Panel / 16 && atom < Heads) {
        const Word *row = q + (first_row + atom) * Width;
#pragma unroll
        for (int s = 0; s < Width / 32; ++s) {
            query[s] = *reinterpret_cast<const Pack *>(row + s * 32 + quarter * 8);
        }
    }
    Fragment numerator = {};
    float running_max = -INFINITY, denominator = 0.0f;
    for (int p = 0; p < Panels; ++p) {
        // This single-stage buffer can be overwritten after every PV owner
        // has consumed the previous probabilities, rescale factor and V.
        if (p > 0) __syncthreads();
        stage<Width, Panel, Threads>(k + p * Panel * Width, scratch.key);
        stage<Stripe, Panel, Threads>(v + p * Panel * Width, value);
        __builtin_mxc_arrive(64);
        __syncthreads();

        if (wave < Panel / 16) {
            const int token = wave * 16 + atom;
            Fragment dot = {};
#pragma unroll
            for (int s = 0; s < Width / 32; ++s) {
                const int vec = (s * 4 + quarter) ^ (token % (Width / 8));
                const Pack b = *reinterpret_cast<const Pack *>(scratch.key + token * Width + vec * 8);
                const Pack a = query[s];
                dot = __builtin_mxc_mma_16x16x16bf16(Pair{int(a[0]), int(a[1])},
                                                     Pair{int(b[0]), int(b[1])}, dot);
                dot = __builtin_mxc_mma_16x16x16bf16(Pair{int(a[2]), int(a[3])},
                                                     Pair{int(b[2]), int(b[3])}, dot);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int head = quarter * 4 + i;
                if (head < Heads) scores[head][token] = dot[i] * 0.08838834764831844f;
            }
        }
        __syncthreads();

        // Each 32-lane subgroup owns one query head. Publish BF16 probabilities
        // in the retired K buffer and retain FP32 (maximum, sum) for each split.
        if (tid < Heads * Panel) {
            const int head = tid / Panel, token = tid % Panel;
            const float score = scores[head][token];
            float maximum = score;
#pragma unroll
            for (int d = Panel / 2; d; d /= 2)
                maximum = fmaxf(maximum, __shfl_xor_sync(Mask, maximum, d, Panel));
            maximum = fmaxf(running_max, maximum);
            const float scale = __expf(running_max - maximum);
            const float prob = __expf(score - maximum);
            float sum = prob;
#pragma unroll
            for (int d = Panel / 2; d; d /= 2)
                sum += __shfl_xor_sync(Mask, sum, d, Panel);
            running_max = maximum;
            denominator = fmaf(denominator, scale, sum);
            scratch.pv.prob[head][token] = round_bf(prob);
            if (token == 0) {
                scratch.pv.rescale[head] = scale;
                if (p + 1 == Panels) {
                    const int state = (first_row + head) * Splits + split;
                    float *maxima = workspace + States * Stripe;
                    maxima[state] = maximum;
                    maxima[States + state] = denominator;
                }
            }
        }
        __syncthreads();

        const int col = wave * 16 + atom;
        Fragment tile = {};
#pragma unroll
        for (int s = 0; s < Panel / 16; ++s) {
            const int first = s * 16 + quarter * 4;
            Pair probability = {};
            if (atom < Heads)
                probability = *reinterpret_cast<const Pair *>(scratch.pv.prob[atom] + first);
            const Pair values = pack_four(read_value<Stripe>(value, first, col),
                                          read_value<Stripe>(value, first + 1, col),
                                          read_value<Stripe>(value, first + 2, col),
                                          read_value<Stripe>(value, first + 3, col));
            tile = __builtin_mxc_mma_16x16x16bf16(probability, values, tile);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int head = quarter * 4 + i;
            if (head < Heads)
                numerator[i] = fmaf(numerator[i], scratch.pv.rescale[head], tile[i]);
        }
    }

    const int col = wave * 16 + atom;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int head = quarter * 4 + i;
        if (head < Heads) {
            const int state = (first_row + head) * Splits + split;
            workspace[state * Stripe + col] = numerator[i];
        }
    }
}

template<int Stripe, int Splits>
__global__ void splitkv_combine(const float *workspace, Word *out, int rows) {
    const int lane = threadIdx.x, row_stripe = blockIdx.x, base = row_stripe * Splits;
    const int states = rows * (Width / Stripe) * Splits;
    const float *maxima = workspace + states * Stripe;
    const float local_max = lane < Splits ? maxima[base + lane] : -INFINITY;
    float maximum = local_max;
#pragma unroll
    for (int d = 16; d; d >>= 1)
        if (Splits > d) maximum = fmaxf(maximum, __shfl_xor_sync(Mask, maximum, d, Wave));
    maximum = __shfl_sync(Mask, maximum, 0, Wave);
    const float weight = __expf(local_max - maximum);
    float denominator = lane < Splits ? weight * maxima[states + base + lane] : 0.0f;
#pragma unroll
    for (int d = 16; d; d >>= 1)
        if (Splits > d) denominator += __shfl_xor_sync(Mask, denominator, d, Wave);
    const float reciprocal = __shfl_sync(Mask, 1.0f / denominator, 0, Wave);
    constexpr int Channels = (Stripe + Wave - 1) / Wave;
    float accum[Channels] = {};
#pragma unroll
    for (int split = 0; split < Splits; ++split) {
        const float scale = __shfl_sync(Mask, weight, split, Wave);
#pragma unroll
        for (int c = 0; c < Channels; ++c) {
            const int col = lane + c * Wave;
            if (col < Stripe) accum[c] = fmaf(scale, workspace[(base + split) * Stripe + col], accum[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < Channels; ++c) {
        const int col = lane + c * Wave;
        if (col < Stripe) out[row_stripe * Stripe + col] = round_bf(accum[c] * reciprocal);
    }
}

} // namespace ks4_attn

namespace ks4_row {

using Word = uint16_t;
constexpr int Pack = 8, Wave = 64;
constexpr unsigned long long Mask = 0xffffffffffffffffULL;

union BfPack {
    uint4 bits;
    Word x[Pack];
};

__device__ inline BfPack load_bf(const Word *p) {
    BfPack value;
    value.bits = *reinterpret_cast<const uint4 *>(p);
    return value;
}

__device__ inline void store_bf(Word *p, BfPack value) {
    *reinterpret_cast<uint4 *>(p) = value.bits;
}

__device__ inline float fp(Word x) {
    return __uint_as_float(unsigned(x) << 16);
}

__device__ inline Word bf(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

struct alignas(16) FpPack {
    float x[Pack];
};

template<int Width>
__device__ inline float lane_sum(float value, unsigned long long mask = Mask) {
#pragma unroll
    for (int d = Width / 2; d; d /= 2)
        value += __shfl_xor_sync(mask, value, d, Width);
    return value;
}

template<int Threads>
__device__ inline float row_sum(float value, float *wave_sums) {
    value = lane_sum<Wave>(value);
    if constexpr (Threads > Wave) {
        constexpr int Waves = Threads / Wave;
        const int lane = threadIdx.x % Wave;
        if (lane == 0) wave_sums[threadIdx.x / Wave] = value;
        __syncthreads();
        value = lane < Waves ? wave_sums[lane] : 0.0f;
        value = lane_sum<Waves>(value);
        value = __shfl_sync(Mask, value, 0, Wave);
    }
    return value;
}


template<int Threads>
__global__ void dit_adaln(const Word *x, const Word *scale, const Word *shift,
                          const Word *gate, const Word *res, Word *out) {
    constexpr int Width = 1536, Packs = Width / Pack;
    const int tid = threadIdx.x, offset = blockIdx.x * Width + tid * Pack;
    __shared__ float means[Threads / Wave], variances[Threads / Wave];
    FpPack values;
    float sum = 0.0f;
    if (tid < Packs) {
        const BfPack raw = load_bf(x + offset);
#pragma unroll
        for (int i = 0; i < Pack; ++i) {
            values.x[i] = fp(raw.x[i]);
            sum += values.x[i];
        }
    }
    const float mean = row_sum<Threads>(sum, means) / Width;
    float square_sum = 0.0f;
    if (tid < Packs) {
#pragma unroll
        for (int i = 0; i < Pack; ++i) {
            values.x[i] -= mean;
            square_sum += values.x[i] * values.x[i];
        }
    }
    const float var = row_sum<Threads>(square_sum, variances) / Width;
    if (tid < Packs) {
        const float inv = rsqrtf(var + 1e-6f);
        const BfPack sc = load_bf(scale + offset), sh = load_bf(shift + offset);
        const BfPack g = load_bf(gate + offset), residual = load_bf(res + offset);
        BfPack result;
#pragma unroll
        for (int i = 0; i < Pack; ++i) {
            const float mod = values.x[i] * inv * (1.0f + fp(sc.x[i])) + fp(sh.x[i]);
            const float silu = mod / (1.0f + __expf(-mod));
            result.x[i] = bf(fp(residual.x[i]) + fp(g.x[i]) * silu);
        }
        store_bf(out + offset, result);
    }
}

template<int Threads>
__global__ void gather_pool_norm(const Word *table, const int64_t *indices,
                                 const Word *weight, const Word *bias, Word *out) {
    constexpr int Width = 256, Bag = 16, Lanes = Width / Pack, Waves = Threads / Wave;
    const int tid = threadIdx.x, row = blockIdx.x;
    const int worker = tid / Lanes, lane = tid % Lanes, col = lane * Pack, wave = tid / Wave;
    const int64_t *pair = indices + row * Bag + worker * 2;
    const BfPack a = load_bf(table + int(pair[0]) * Width + col);
    const BfPack b = load_bf(table + int(pair[1]) * Width + col);

    __shared__ float partial[Waves - 1][Pack][Lanes];
    FpPack sum;
#pragma unroll
    for (int i = 0; i < Pack; ++i) {
        float x = fp(a.x[i]) + fp(b.x[i]);
        sum.x[i] = x + __shfl_xor_sync(Mask, x, Lanes, Wave);
    }
    if (wave && tid % Wave < Lanes) {
#pragma unroll
        for (int i = 0; i < Pack; ++i) partial[wave - 1][i][lane] = sum.x[i];
    }
    __syncthreads();
    if (tid < Lanes) {
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < Pack; ++i) {
            sum.x[i] += partial[0][i][lane] + (partial[1][i][lane] + partial[2][i][lane]);
            total += sum.x[i];
        }
        const float mean = lane_sum<Lanes>(total, 0xffffffffULL) / Width;
        float squares = 0.0f;
#pragma unroll
        for (int i = 0; i < Pack; ++i) {
            sum.x[i] -= mean;
            squares += sum.x[i] * sum.x[i];
        }
        const float inv = rsqrtf(lane_sum<Lanes>(squares, 0xffffffffULL) / Width + 1e-5f);
        const BfPack w = load_bf(weight + col), bias_pack = load_bf(bias + col);
        BfPack result;
#pragma unroll
        for (int i = 0; i < Pack; ++i)
            result.x[i] = bf(fmaf(sum.x[i] * inv, fp(w.x[i]), fp(bias_pack.x[i])));
        store_bf(out + row * Width + col, result);
    }
}

} // namespace ks4_row

namespace ks4_tp {
using namespace ks4_row;
constexpr int Width = 3584;

// One CTA owns a row. Keep its residual sum in registers through the RMS reduction.
template<int Threads>
__global__ void row_norm_resident(const Word *x, const Word *res, const Word *weight, Word *out) {
    constexpr int Packs = Width / Pack, Trips = (Packs + Threads - 1) / Threads;
    __shared__ float partial[Threads / Wave];
    const int row = blockIdx.x;
    float h[Trips][Pack], square_sum = 0;
#pragma unroll
    for (int t = 0; t < Trips; ++t) {
        const int packet = t * Threads + threadIdx.x;
        if (packet < Packs) {
            BfPack a = load_bf(x + row * Width + packet * Pack);
            BfPack b = load_bf(res + row * Width + packet * Pack);
#pragma unroll
            for (int j = 0; j < Pack; ++j) {
                h[t][j] = fp(a.x[j]) + fp(b.x[j]);
                square_sum = fmaf(h[t][j], h[t][j], square_sum);
            }
        }
    }
    const float inv = rsqrtf(row_sum<Threads>(square_sum, partial) / Width + 1e-6f);
#pragma unroll
    for (int t = 0; t < Trips; ++t) {
        const int packet = t * Threads + threadIdx.x;
        if (packet < Packs) {
            BfPack w = load_bf(weight + packet * Pack), result;
#pragma unroll
            for (int j = 0; j < Pack; ++j) result.x[j] = bf(h[t][j] * inv * fp(w.x[j]));
            store_bf(out + row * Width + packet * Pack, result);
        }
    }
}

} // namespace ks4_tp

struct Round4Launch {
    int op, stage, gx, gy, threads, tile, depth, stages, splits, heads, row_tile, use_bsm;
};

extern "C" int ks_launch(const Round4Launch *params, const void *a, const void *b, const void *c,
                         const void *d, const void *e, void *output, float *workspace, void *stream_ptr) {
    const Round4Launch &p = *params;
    const dim3 grid(p.gx, p.gy);
    const auto stream = reinterpret_cast<mcStream_t>(stream_ptr);
    const auto *x = static_cast<const uint16_t *>(a);
    const auto *z = static_cast<const uint16_t *>(c);
    auto *out = static_cast<uint16_t *>(output);
    switch (p.op) {
    case 1:
        if (p.stage == 0)
            ks4_attn::splitkv_main<128, 32, 512, 16><<<grid, p.threads, 0, stream>>>(
                x, static_cast<const uint16_t *>(b), z, workspace);
        else
            ks4_attn::splitkv_combine<128, 16><<<grid, p.threads, 0, stream>>>(workspace, out, 256);
        break;
    case 2:
        ks4_row::dit_adaln<512><<<grid, p.threads, 0, stream>>>(x, static_cast<const uint16_t *>(b), z,
            static_cast<const uint16_t *>(d), static_cast<const uint16_t *>(e), out);
        break;
    case 3:
        ks4_row::gather_pool_norm<256><<<grid, p.threads, 0, stream>>>(x, static_cast<const int64_t *>(b), z,
            static_cast<const uint16_t *>(d), out);
        break;
    case 4:
        ks4_tp::row_norm_resident<512><<<grid, p.threads, 0, stream>>>(x, static_cast<const uint16_t *>(b), z, out);
        break;
    default:
        return static_cast<int>(mcErrorInvalidValue);
    }
    return static_cast<int>(mcGetLastError());
}
