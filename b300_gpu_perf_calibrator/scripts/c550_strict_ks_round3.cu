#include <mc_runtime.h>
#include <common/maca_bfloat16.h>
#include <cmath>
#include <cstdint>

namespace ks_round3_attn {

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

template<int Stripe, int Splits>
__device__ inline void empty_partition(float *workspace, int states, int first_state, int head_tile) {
    for (int i = threadIdx.x; i < head_tile * Stripe; i += blockDim.x) {
        const int state = first_state + (i / Stripe) * (Width / Stripe) * Splits;
        workspace[state * Stripe + i % Stripe] = 0.0f;
        if (i % Stripe == 0) {
            float *maxima = workspace + states * Stripe;
            maxima[state] = -INFINITY;
            maxima[states + state] = 0.0f;
        }
    }
}

template<int Stripe, int Panel, int Threads, int Splits>
__global__ void splitkv_main(const Word *q, const Word *k, const Word *v, Word *out,
                             float *workspace, int group_size, int head_tile, int stages, int logical_panel) {
    constexpr int Waves = Threads / Wave;
    constexpr int Stripes = Width / Stripe;
    constexpr int StageWords = Panel * (Width + Stripe);
    constexpr int QkFragments = (Panel / 16 + Waves - 1) / Waves;
    constexpr int PvFragments = (Stripe / 16 + Waves - 1) / Waves;
    constexpr int HeadRounds = (8 * Panel + Threads - 1) / Threads;
    const int tid = threadIdx.x, wave = tid / Wave, lane = tid % Wave;
    const int atom = lane % 16, quarter = lane / 16;
    const int stripe = blockIdx.x % Stripes, split = (blockIdx.x / Stripes) % Splits;
    const int first_row = (blockIdx.x / (Stripes * Splits)) * head_tile;
    const int length = group_size == 8 ? 1536 : 4096;
    const int rows = group_size == 8 ? 256 : 112;
    const int logical_panels = (length + logical_panel - 1) / logical_panel;
    const int first_panel = split * (logical_panels / Splits)
                          + (split < logical_panels % Splits ? split : logical_panels % Splits);
    const int last_panel = first_panel + logical_panels / Splits + int(split < logical_panels % Splits);
    const int start = first_panel * logical_panel;
    const int stop = last_panel * logical_panel < length ? last_panel * logical_panel : length;
    const int count = stop > start ? (stop - start) / Panel : 0;
    const int base = ((first_row / group_size) * length + start) * Width;
    k += base;
    v += base + stripe * Stripe;
    const int states = rows * Stripes * Splits;
    const int first_state = (first_row * Stripes + stripe) * Splits + split;

    if (count == 0) {
        empty_partition<Stripe, Splits>(workspace, states, first_state, head_tile);
        return;
    }

    extern __shared__ __align__(16) unsigned char gqa_storage[];
    auto *ring = reinterpret_cast<Word *>(gqa_storage);
    const int ring_words = stages * StageWords;
    const bool reuse_key = ring_words * int(sizeof(Word)) + head_tile * Panel * int(sizeof(float)) > 65536;
    auto issue = [&](int panel) {
        Word *slot = ring + (panel % stages) * StageWords;
        stage<Width, Panel, Threads>(k + panel * Panel * Width, slot);
        stage<Stripe, Panel, Threads>(v + panel * Panel * Width, slot + Panel * Width);
    };
    for (int p = 0; p < count && p < stages - 1; ++p) issue(p);

    // The MMA reads sixteen input rows. Only real query rows load Q. Output
    // ownership below also predicates individual rows of the four-float result.
    Pack query[Width / 32] = {};
    if (wave < Panel / 16 && atom < head_tile) {
        const Word *src = q + (first_row + atom) * Width;
#pragma unroll
        for (int s = 0; s < Width / 32; ++s)
            query[s] = *reinterpret_cast<const Pack *>(src + s * 32 + quarter * 8);
    }

    Fragment numerator[PvFragments] = {};
    float running_max[HeadRounds];
    float denominator[HeadRounds] = {};
#pragma unroll
    for (int i = 0; i < HeadRounds; ++i) running_max[i] = -INFINITY;
    for (int p = 0; p < count; ++p) {
        if (stages == 1) {
            if (p > 0) __syncthreads();
            issue(p);
        }
        __builtin_mxc_arrive(64);
        __syncthreads();
        if (stages > 1 && p + stages - 1 < count) issue(p + stages - 1);
        Word *shared_k = ring + (p % stages) * StageWords;
        const Word *shared_v = shared_k + Panel * Width;
        auto *scores = reinterpret_cast<unsigned *>(reuse_key ? shared_k : ring + ring_words);
        auto *carry = reinterpret_cast<float *>(shared_k) + (reuse_key ? head_tile * Panel : 0);
        Fragment dots[QkFragments] = {};
#pragma unroll
        for (int frag = 0; frag < QkFragments; ++frag) {
            const int token = (wave + frag * Waves) * 16 + atom;
            if (token >= Panel) continue;
#pragma unroll
            for (int s = 0; s < Width / 32; ++s) {
                const int vec = (s * 4 + quarter) ^ (token % (Width / 8));
                const Pack b = *reinterpret_cast<const Pack *>(shared_k + token * Width + vec * 8);
                const Pack a = query[s];
                dots[frag] = __builtin_mxc_mma_16x16x16bf16(Pair{int(a[0]), int(a[1])},
                                                           Pair{int(b[0]), int(b[1])}, dots[frag]);
                dots[frag] = __builtin_mxc_mma_16x16x16bf16(Pair{int(a[2]), int(a[3])},
                                                           Pair{int(b[2]), int(b[3])}, dots[frag]);
            }
        }
        // Two complete 64 x (128 + 128) BF16 panels fill the C550's 64 KiB.
        // For that geometry, retire all QK reads before reusing K for scores.
        if (reuse_key) __syncthreads();
#pragma unroll
        for (int frag = 0; frag < QkFragments; ++frag) {
            const int token = (wave + frag * Waves) * 16 + atom;
            if (token >= Panel) continue;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int head = quarter * 4 + i;
                if (head < head_tile)
                    scores[head * Panel + token] = __float_as_uint(dots[frag][i] * 0.08838834764831844f);
            }
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < HeadRounds; ++r) {
            const int head = (tid + r * Threads) / Panel, token = tid % Panel;
            const float score = head < head_tile ? __uint_as_float(scores[head * Panel + token]) : 0.0f;
            float maximum = score;
#pragma unroll
            for (int d = Panel / 2; d; d >>= 1)
                maximum = fmaxf(maximum, __shfl_xor_sync(Mask, maximum, d, Panel));
            maximum = fmaxf(running_max[r], maximum);
            const float old_scale = __expf(running_max[r] - maximum);
            const float probability = __expf(score - maximum);
            float sum = probability;
#pragma unroll
            for (int d = Panel / 2; d; d >>= 1)
                sum += __shfl_xor_sync(Mask, sum, d, Panel);
            denominator[r] = fmaf(denominator[r], old_scale, sum);
            running_max[r] = maximum;
            if (head < head_tile) {
                scores[head * Panel + token] = round_bf(probability);
                if (token == 0) {
                    carry[head] = old_scale;
                    if (p + 1 == count) {
                        if constexpr (Splits == 1) carry[head_tile + head] = 1.0f / denominator[r];
                        else {
                            const int state = first_state + head * Stripes * Splits;
                            float *maxima = workspace + states * Stripe;
                            maxima[state] = maximum;
                            maxima[states + state] = denominator[r];
                        }
                    }
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int frag = 0; frag < PvFragments; ++frag) {
            const int col = (wave + frag * Waves) * 16 + atom;
            if (col >= Stripe) continue;
            Fragment tile = {};
#pragma unroll
            for (int s = 0; s < Panel / 16; ++s) {
                const int first = s * 16 + quarter * 4;
                Pair prob = {};
                if (atom < head_tile) {
                    const Pack words = *reinterpret_cast<const Pack *>(scores + atom * Panel + first);
                    prob = pack_four(words[0], words[1], words[2], words[3]);
                }
                const Pair values = pack_four(read_value<Stripe>(shared_v, first, col),
                                              read_value<Stripe>(shared_v, first + 1, col),
                                              read_value<Stripe>(shared_v, first + 2, col),
                                              read_value<Stripe>(shared_v, first + 3, col));
                tile = __builtin_mxc_mma_16x16x16bf16(prob, values, tile);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int head = quarter * 4 + i;
                if (head < head_tile) {
                    numerator[frag][i] = fmaf(numerator[frag][i], carry[head], tile[i]);
                    if (p + 1 == count) {
                        if constexpr (Splits == 1) {
                            const int dst = (first_row + head) * Width + stripe * Stripe + col;
                            out[dst] = round_bf(numerator[frag][i] * carry[head_tile + head]);
                        } else {
                            const int state = first_state + head * Stripes * Splits;
                            workspace[state * Stripe + col] = numerator[frag][i];
                        }
                    }
                }
            }
        }
    }
}

// The staged version retires K after QK. Direct register operands need only
// the score tile. Each FP32 score becomes one BF16 probability after softmax.
// Use the free high halfwords of tokens 0/1 and 2/3 to share the FP32 carry
// and final reciprocal while retaining the exact modeled shared allocation.
__device__ inline float read_stat(const unsigned *row) {
    const auto words = *reinterpret_cast<const uint2 *>(row);
    return __uint_as_float((words.x >> 16) | (words.y & 0xffff0000U));
}

template<int Stripe, int Panel, int Threads, int Splits>
__global__ void splitkv_main_direct(const Word *q, const Word *k, const Word *v, Word *out,
                                    float *workspace, int group_size, int head_tile, int logical_panel) {
    constexpr int HeadLanes = Panel > 0 && Panel < Wave ? Panel : Wave;
    constexpr int MaxHeadRounds = (8 * HeadLanes + Threads - 1) / Threads;
    constexpr int Waves = Threads / Wave;
    constexpr int MaxPvFragments = (Stripe / 16 + Waves - 1) / Waves;
    constexpr int Stripes = Width / Stripe;
    const int panel = Panel ? Panel : logical_panel;
    const int tid = threadIdx.x, wave = tid / Wave;
    const int lane = tid % Wave, atom = lane % 16, quarter = lane / 16;
    const int stripe = blockIdx.x % Stripes, split = (blockIdx.x / Stripes) % Splits;
    const int first_row = (blockIdx.x / (Stripes * Splits)) * head_tile;
    const int length = group_size == 8 ? 1536 : 4096, rows = group_size == 8 ? 256 : 112;
    const int panels = (length + panel - 1) / panel;
    const int first = split * (panels / Splits) + (split < panels % Splits ? split : panels % Splits);
    const int end = first + panels / Splits + int(split < panels % Splits);
    const int states = rows * Stripes * Splits;
    const int first_state = (first_row * Stripes + stripe) * Splits + split;
    if (first == end) {
        empty_partition<Stripe, Splits>(workspace, states, first_state, head_tile);
        return;
    }
    k += (first_row / group_size) * length * Width;
    v += (first_row / group_size) * length * Width + stripe * Stripe;
    extern __shared__ __align__(16) unsigned gqa_direct_scores[];
    unsigned *scores = gqa_direct_scores;
    Pair query[Width / 16] = {};
    if (wave < panel / 16 && atom < head_tile) {
        const Word *row = q + (first_row + atom) * Width;
#pragma unroll
        for (int s = 0; s < Width / 16; ++s)
            query[s] = *reinterpret_cast<const Pair *>(row + s * 16 + quarter * 4);
    }
    Fragment numerator[MaxPvFragments] = {};
    float prior_max[MaxHeadRounds], denominator[MaxHeadRounds] = {};
#pragma unroll
    for (int r = 0; r < MaxHeadRounds; ++r) prior_max[r] = -INFINITY;
    for (int p = first; p < end; ++p) {
        if (p != first) __syncthreads();  // previous PV has consumed all scores
        const int token_base = p * panel;
        const int valid = length - token_base < panel ? length - token_base : panel;
        for (int token = wave * 16 + atom; token < valid; token += Waves * 16) {
            const Word *key = k + (token_base + token) * Width;
            Fragment dot = {};
#pragma unroll
            for (int s = 0; s < Width / 16; ++s) {
                const Pair fragment = *reinterpret_cast<const volatile Pair *>(key + s * 16 + quarter * 4);
                dot = __builtin_mxc_mma_16x16x16bf16(query[s], fragment, dot);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int head = quarter * 4 + i;
                if (head < head_tile) scores[head * panel + token] = __float_as_uint(dot[i] * 0.08838834764831844f);
            }
        }
        __syncthreads();

        // A whole wave owns one row of a 128/256-token panel. Every lane
        // first reduces its tokens locally, then joins the wave max and sum.
        const int rounds = (head_tile * HeadLanes + Threads - 1) / Threads;
        for (int r = 0; r < rounds; ++r) {
            const int head = (tid + r * Threads) / HeadLanes, offset = tid % HeadLanes;
            unsigned *row = scores + head * panel;
            float maximum = prior_max[r];
            if (head < head_tile) {
                for (int t = offset; t < valid; t += HeadLanes)
                    maximum = fmaxf(maximum, __uint_as_float(row[t]));
            }
#pragma unroll
            for (int d = HeadLanes / 2; d; d >>= 1)
                maximum = fmaxf(maximum, __shfl_xor_sync(Mask, maximum, d, HeadLanes));
            const float carry = head < head_tile ? __expf(prior_max[r] - maximum) : 0.0f;
            float local_sum = 0.0f;
            if (head < head_tile) {
                for (int t = offset; t < valid; t += HeadLanes) {
                    const float w = __expf(__uint_as_float(row[t]) - maximum);
                    local_sum += w;
                    unsigned packed = round_bf(w);
                    if (t < 2) packed |= (__float_as_uint(carry) >> (16 * t)) << 16;
                    row[t] = packed;
                }
            }
#pragma unroll
            for (int d = HeadLanes / 2; d; d >>= 1)
                local_sum += __shfl_xor_sync(Mask, local_sum, d, HeadLanes);
            denominator[r] = fmaf(denominator[r], carry, local_sum);
            prior_max[r] = maximum;
            if (head < head_tile && p + 1 == end) {
                if constexpr (Splits == 1) {
                    if (offset == 2 || offset == 3) {
                        const unsigned inv = __float_as_uint(1.0f / denominator[r]);
                        row[offset] |= (inv >> (16 * (offset - 2))) << 16;
                    }
                } else if (offset == 0) {
                    const int state = first_state + head * Stripes * Splits;
                    float *maxima = workspace + states * Stripe;
                    maxima[state] = maximum;
                    maxima[states + state] = denominator[r];
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int f = 0; f < MaxPvFragments; ++f) {
            const int col = (wave + f * Waves) * 16 + atom;
            if (col >= Stripe) continue;
            Fragment tile = {};
            for (int s = 0; s < valid / 16; ++s) {
                const int t = s * 16 + quarter * 4;
                Pair prob = {};
                if (atom < head_tile) {
                    const Pack a = *reinterpret_cast<const Pack *>(scores + atom * panel + t);
                    prob = pack_four(a[0], a[1], a[2], a[3]);
                }
                const volatile Word *values = v + (token_base + t) * Width + col;
                const Pair b = pack_four(values[0], values[Width], values[2 * Width], values[3 * Width]);
                tile = __builtin_mxc_mma_16x16x16bf16(prob, b, tile);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int head = quarter * 4 + i;
                if (head >= head_tile) continue;
                const unsigned *row = scores + head * panel;
                numerator[f][i] = fmaf(numerator[f][i], read_stat(row), tile[i]);
                if (p + 1 == end) {
                    if constexpr (Splits == 1) {
                        out[(first_row + head) * Width + stripe * Stripe + col] =
                            round_bf(numerator[f][i] * read_stat(row + 2));
                    } else {
                        const int state = first_state + head * Stripes * Splits;
                        workspace[state * Stripe + col] = numerator[f][i];
                    }
                }
            }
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

struct Launch {
    int group, heads, stage, gx, threads, panel, stages;
    bool use_bsm;
    const Word *q, *k, *v;
    Word *out;
    float *workspace;
    mcStream_t stream;
};

template<int Stripe, int Panel, int Threads, int Splits>
inline void run_main(const Launch &a) {
    const int ring_bytes = a.stages * Panel * (Width + Stripe) * sizeof(Word);
    const int bytes = ring_bytes + a.heads * Panel * sizeof(float);
    splitkv_main<Stripe, Panel, Threads, Splits><<<a.gx, Threads, bytes <= 65536 ? bytes : ring_bytes, a.stream>>>(
        a.q, a.k, a.v, a.out, a.workspace, a.group, a.heads, a.stages, a.panel);
}

template<int Stripe, int Panel, int Splits>
inline int run_block(const Launch &a) {
    if (a.stages < 1 || a.stages * Panel * (Width + Stripe) * int(sizeof(Word)) > 65536) return -1;
    switch (a.threads) {
    case 128: run_main<Stripe, Panel, 128, Splits>(a); break;
    case 256: run_main<Stripe, Panel, 256, Splits>(a); break;
    case 512: run_main<Stripe, Panel, 512, Splits>(a); break;
    default: return -1;
    }
    return static_cast<int>(mcGetLastError());
}

template<int Stripe, int Panel, int Threads, int Splits>
inline void launch_direct(const Launch &a) {
    const int score_bytes = a.heads * a.panel * sizeof(float);
    splitkv_main_direct<Stripe, Panel, Threads, Splits><<<a.gx, Threads, score_bytes, a.stream>>>(
        a.q, a.k, a.v, a.out, a.workspace, a.group, a.heads, a.panel);
}

template<int Stripe, int Panel, int Splits>
inline int run_direct(const Launch &a) {
    switch (a.threads) {
    case 128: launch_direct<Stripe, Panel, 128, Splits>(a); break;
    case 256: launch_direct<Stripe, Panel, 256, Splits>(a); break;
    case 512: launch_direct<Stripe, Panel, 512, Splits>(a); break;
    default: return static_cast<int>(mcErrorInvalidValue);
    }
    return static_cast<int>(mcGetLastError());
}

template<int Stripe, int Splits>
inline int run(const Launch &a) {
    if (a.stage == 1) {
        splitkv_combine<Stripe, Splits><<<a.gx, a.threads, 0, a.stream>>>(a.workspace, a.out, a.group == 8 ? 256 : 112);
        return static_cast<int>(mcGetLastError());
    }
    if (!a.use_bsm) {
        switch (a.panel) {
        case 16: return run_direct<Stripe, 16, Splits>(a);
        case 32: return run_direct<Stripe, 32, Splits>(a);
        case 64: return run_direct<Stripe, 64, Splits>(a);
        case 128: return run_direct<Stripe, 128, Splits>(a);
        case 256: return run_direct<Stripe, 256, Splits>(a);
        default: return run_direct<Stripe, 0, Splits>(a);
        }
    }
    // Logical AK2 determines split bounds. The staged kernel can stream a
    // larger logical panel through several disjoint 16/32/64-token slots.
    int physical = 64;
    while (physical > 16 && (a.panel % physical != 0 ||
           a.stages * physical * (Width + Stripe) * int(sizeof(Word)) > 65536)) physical /= 2;
    switch (physical) {
    case 16: return run_block<Stripe, 16, Splits>(a);
    case 32: return run_block<Stripe, 32, Splits>(a);
    case 64: return run_block<Stripe, 64, Splits>(a);
    default: return -1;
    }
}

template<int Splits>
inline int run_split(const Launch &a, int value_tile) {
    switch (value_tile) {
    case 32: return run<32, Splits>(a);
    case 64: return run<64, Splits>(a);
    case 128: return run<128, Splits>(a);
    default: return -1;
    }
}

inline int launch(int heads_per_kv, int query_heads_per_tile, int stage, int gx, int threads,
                  int value_tile, int key_tile, int splits, int pipeline_stages, bool use_bsm,
                  const void *q, const void *k, const void *v, void *out, float *workspace, mcStream_t stream) {
    const Launch a{heads_per_kv, query_heads_per_tile, stage, gx, threads, key_tile, pipeline_stages, use_bsm,
                   static_cast<const Word *>(q), static_cast<const Word *>(k), static_cast<const Word *>(v),
                   static_cast<Word *>(out), workspace, stream};
    switch (splits) {
    case 1: return run_split<1>(a, value_tile);
    case 2: return run_split<2>(a, value_tile);
    case 4: return run_split<4>(a, value_tile);
    case 8: return run_split<8>(a, value_tile);
    case 16: return run_split<16>(a, value_tile);
    case 24: return run_split<24>(a, value_tile);
    default: return -1;
    }
}

} // namespace ks_round3_attn

namespace ks_round3_gemm {

using Word = uint16_t;
using Pair = int __attribute__((ext_vector_type(2)));
using Acc = float __attribute__((ext_vector_type(4)));
constexpr int M = 5, N = 3584, K = 3584;
constexpr int Wave = 64, Vec = 8;
constexpr int LdsBytes = 65536;

__device__ inline float expand(Word x) {
    return __uint_as_float(unsigned(x) << 16);
}

__device__ inline Word round_bf16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ inline void finish(float dot, int row, int col, const Word *bias,
                              const Word *res, Word *out) {
    const Word linear = round_bf16(dot + expand(bias[col]));
    const int index = row * N + col;
    out[index] = round_bf16(expand(linear) + expand(res[index]));
}

template<int Rows, int Depth, int Threads>
__device__ inline void issue_bsm(const Word *src, Word *dst, int k0) {
    constexpr int vectors = Depth / Vec;
    for (int i = threadIdx.x; i < Rows * vectors; i += Threads) {
        const int row = i / vectors;
        const int source_vector = (i % vectors) ^ (row % vectors);
        Word *from = const_cast<Word *>(src + row * K + k0 + source_vector * Vec);
        if constexpr (Rows * vectors % Wave != 0) {
            // The fifth activation row occupies only 16 lanes in its last wave.
            // Issue that 16 B copy through the LSU with explicit destination
            // addresses, so it cannot overlap the adjacent asynchronous BSM tile.
            if (i >= (Rows * vectors / Wave) * Wave) {
                using Copy = unsigned __attribute__((ext_vector_type(4)));
                *reinterpret_cast<Copy *>(dst + i * Vec) = *reinterpret_cast<const Copy *>(from);
                continue;
            }
        }
        __builtin_mxc_ldg_b128_bsm(dst + i * Vec, from, 0, -1, true, true, false, true);
    }
}

template<int Depth>
__device__ inline Pair operand(const Word *panel, int row, int k) {
    constexpr int vectors = Depth / Vec;
    const int vector = (k / Vec) ^ (row % vectors);
    return *reinterpret_cast<const Pair *>(panel + row * Depth + vector * Vec + k % Vec);
}

template<int TileN, int Depth, int Stages, int Threads>
__global__ void skinny_gemm_bsm_mma(const Word *__restrict__ x, const Word *__restrict__ w,
                                    const Word *__restrict__ bias, const Word *__restrict__ res,
                                    Word *__restrict__ out) {
    // One owner wave carries each output fragment across the whole K dimension.
    // The other waves participate in BSM issue and the CTA rendezvous.
    constexpr int PanelWords = (M + TileN) * Depth, Trips = K / Depth;
    constexpr int Group = Stages / 2;
    static_assert(Trips % Group == 0 && N % TileN == 0 && K % Depth == 0);
    static_assert(Stages * PanelWords * sizeof(Word) <= LdsBytes);
    static_assert(TileN / 16 <= Threads / Wave);
    __shared__ __align__(16) Word ring[Stages * PanelWords];
    const int wave = threadIdx.x / Wave, lane = threadIdx.x % Wave;
    const int atom = lane % 16, quarter = lane / 16;
    const int col0 = blockIdx.x * TileN;
    const Word *weights = w + col0 * K;
    auto issue_group = [&](int first) {
#pragma unroll
        for (int p = 0; p < Group; ++p) {
            const int trip = first + p;
            Word *slot = ring + (trip % Stages) * PanelWords;
            issue_bsm<M, Depth, Threads>(x, slot, trip * Depth);
            issue_bsm<TileN, Depth, Threads>(weights, slot + M * Depth, trip * Depth);
        }
    };

    Acc sum = {};
    issue_group(0);
#pragma unroll 1
    for (int first = 0; first < Trips; first += Group) {
        __builtin_mxc_arrive(64);
        __syncthreads();
        if (first + Group < Trips) issue_group(first + Group);
        if (wave < TileN / 16) {
#pragma unroll
            for (int p = 0; p < Group; ++p) {
                const Word *a = ring + ((first + p) % Stages) * PanelWords;
                const Word *b = a + M * Depth;
#pragma unroll
                for (int k = 0; k < Depth; k += 16) {
                    const int subk = k + quarter * 4;
                    const Pair av = operand<Depth>(a, atom < M ? atom : 0, subk);
                    const Pair bv = operand<Depth>(b, wave * 16 + atom, subk);
                    sum = __builtin_mxc_mma_16x16x16bf16(av, bv, sum);
                }
            }
        }
    }

    if (wave < TileN / 16) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int row = quarter * 4 + h;
            if (row < M) finish(sum[h], row, col0 + wave * 16 + atom, bias, res, out);
        }
    }
}

}  // namespace ks_round3_gemm

inline int launch_r3_skinny_gemm(dim3 grid, int threads, int tile_n, int tile_k, int stages,
                                 const void *x, const void *w, const void *bias, const void *res,
                                 void *out, mcStream_t stream) {
    using namespace ks_round3_gemm;
    const auto *activation = static_cast<const Word *>(x);
    const auto *weight = static_cast<const Word *>(w);
    const auto *channel = static_cast<const Word *>(bias);
    const auto *residual = static_cast<const Word *>(res);
    auto *result = static_cast<Word *>(out);
    if (tile_n == 16 && tile_k == 128 && stages == 4 && threads == 512) {
        skinny_gemm_bsm_mma<16, 128, 4, 512><<<grid, threads, 0, stream>>>(
            activation, weight, channel, residual, result);
    } else if (tile_n == 64 && tile_k == 128 && stages == 2 && threads == 256) {
        skinny_gemm_bsm_mma<64, 128, 2, 256><<<grid, threads, 0, stream>>>(
            activation, weight, channel, residual, result);
    } else {
        return static_cast<int>(mcErrorInvalidValue);
    }
    return static_cast<int>(mcGetLastError());
}

namespace ks3_row {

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

// Each worker owns the same consecutive columns at a different K. Only
// the non-owner workers publish their partial sums across hardware waves.
template<int Tile, int Threads>
__global__ void middle_reduce(const Word *x, const Word *w, Word *out) {
    constexpr int Depth = 12, Width = 1024, Packs = Tile / Pack;
    constexpr int Fit = Threads < Packs ? 1 : Threads / Packs;
    constexpr int Workers = Fit < Depth ? Fit : Depth;
    constexpr bool CrossWave = Workers > 1 && Workers * Packs > Wave;
    __shared__ FpPack partial[CrossWave ? (Workers - 1) * Packs : 1];
    const int tid = threadIdx.x, worker = tid / Packs, lane_pack = tid % Packs;
    const int rows_per_cta = 256 / gridDim.x;
    const int col_start = blockIdx.y * Tile;
    for (int row_i = 0; row_i < rows_per_cta; ++row_i) {
        const int row = blockIdx.x * rows_per_cta + row_i;
#pragma unroll
        for (int part = 0; part < (Packs + Threads - 1) / Threads; ++part) {
            const int pack_id = part * Threads + lane_pack;
            const int col = col_start + pack_id * Pack;
            FpPack sum = {};
            if (worker < Workers) {
#pragma unroll
                for (int step = 0; step < (Depth + Workers - 1) / Workers; ++step) {
                    const int k = step * Workers + worker;
                    if (k < Depth) {
                        BfPack src = load_bf(x + (row * Depth + k) * Width + col);
                        const float weight = fp(w[k]);
#pragma unroll
                        for (int j = 0; j < Pack; ++j)
                            sum.x[j] = fmaf(fp(src.x[j]), weight, sum.x[j]);
                    }
                }
            }
            if constexpr (CrossWave) {
                if (worker > 0 && worker < Workers)
                    partial[(worker - 1) * Packs + pack_id] = sum;
                __syncthreads();
                if (worker == 0) {
#pragma unroll
                    for (int k = 1; k < Workers; ++k) {
                        const FpPack other = partial[(k - 1) * Packs + pack_id];
#pragma unroll
                        for (int j = 0; j < Pack; ++j) sum.x[j] += other.x[j];
                    }
                }
            } else if constexpr (Workers > 1) {
#pragma unroll
                for (int k = 1; k < Workers; ++k) {
#pragma unroll
                    for (int j = 0; j < Pack; ++j) {
                        const float other = __shfl_sync(Mask, sum.x[j], k * Packs + lane_pack, Wave);
                        if (worker == 0) sum.x[j] += other;
                    }
                }
            }
            if (worker == 0) {
                BfPack result;
#pragma unroll
                for (int j = 0; j < Pack; ++j) result.x[j] = bf(sum.x[j]);
                store_bf(out + row * Width + col, result);
            }
            if constexpr (CrossWave) {
                if (row_i + 1 < rows_per_cta) __syncthreads();
            }
        }
    }
}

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

template<int Threads, int RedTile, bool Variance>
__device__ inline float dit_moment(const Word *x, float mean, float *wave_sums) {
    constexpr int Width = 1536, Values = 4, PanelLanes = RedTile / Values;
    constexpr int Groups = Threads / PanelLanes, Panels = Width / RedTile;
    const int tid = threadIdx.x;
    float total = 0.0f;
    // One 16-lane group owns each 64-column panel. The 128-thread CTA
    // visits eight panels per iteration and combines both waves once.
    for (int panel = tid / PanelLanes; panel < Panels; panel += Groups) {
        const int offset = panel * RedTile + (tid % PanelLanes) * Values;
        const uint64_t word = *reinterpret_cast<const volatile uint64_t *>(x + offset);
#pragma unroll
        for (int j = 0; j < Values; ++j) {
            const float v = fp(Word(word >> (16 * j)));
            if constexpr (Variance) {
                const float delta = v - mean;
                total += __fmul_rn(delta, delta);
            } else {
                total += v;
            }
        }
    }
    return row_sum<Threads>(total, wave_sums) / Width;
}

template<int Threads, int PointTile, int RedTile>
__global__ void dit_adaln(const Word *x, const Word *scale, const Word *shift,
                          const Word *gate, const Word *res, Word *out) {
    constexpr int Width = 1536, TileLanes = PointTile / Pack, Tiles = Width / PointTile;
    constexpr int Groups = Threads / TileLanes;
    __shared__ float mean_sums[Threads / Wave], var_sums[Threads / Wave];
    const int tid = threadIdx.x, row0 = blockIdx.x * Width;
    const float mean = dit_moment<Threads, RedTile, false>(x + row0, 0.0f, mean_sums);
    const float var = dit_moment<Threads, RedTile, true>(x + row0, mean, var_sums);
    const float inv = rsqrtf(var + 1e-6f);
    for (int tile = tid / TileLanes; tile < Tiles; tile += Groups) {
        const int offset = row0 + tile * PointTile + (tid % TileLanes) * Pack;
        const BfPack a = load_bf(x + offset), sc = load_bf(scale + offset);
        const BfPack sh = load_bf(shift + offset), g = load_bf(gate + offset);
        const BfPack residual = load_bf(res + offset);
        BfPack result;
#pragma unroll
        for (int j = 0; j < Pack; ++j) {
            const float norm = __fmul_rn(fp(a.x[j]) - mean, inv);
            const float mod = __fmul_rn(norm, 1.0f + fp(sc.x[j])) + fp(sh.x[j]);
            const float silu = mod / (1.0f + expf(-mod));
            result.x[j] = bf(fp(residual.x[j]) + __fmul_rn(fp(g.x[j]), silu));
        }
        store_bf(out + offset, result);
    }
}

// One 32-lane group gathers a full bag for its LayerNorm statistics. The
// column stripe owns only its output channels, so independent CTAs compute
// the moments again for the same bag when the launch splits columns.
template<int Threads>
__global__ void gather_pool_norm(const Word *table, const int64_t *indices,
                                 const Word *weight, const Word *bias, Word *out, int col_tile) {
    constexpr int Width = 256, Bag = 16, Lanes = Width / Pack;
    const int tid = threadIdx.x, group = tid / Lanes, lane = tid % Lanes;
    const unsigned long long mask = 0xffffffffULL << ((group % 2) * Lanes);
    const int rows_per_cta = (512 + gridDim.x - 1) / gridDim.x;
    const int first = blockIdx.x * rows_per_cta;
    const int col = lane * Pack, first_col = blockIdx.y * col_tile;
    for (int r = group; r < rows_per_cta && first + r < 512; r += Threads / Lanes) {
        const int row = first + r;
        int source = 0;
        if (lane < Bag) {
            source = static_cast<int>(indices[row * Bag + lane]);
        }
        FpPack sum = {};
#pragma unroll
        for (int i = 0; i < Bag; ++i) {
            const int id = __shfl_sync(mask, source, i, Lanes);
            const BfPack v = load_bf(table + id * Width + lane * Pack);
#pragma unroll
            for (int j = 0; j < Pack; ++j) sum.x[j] += fp(v.x[j]);
        }
        float total = 0.0f;
#pragma unroll
        for (int j = 0; j < Pack; ++j) total += sum.x[j];
        const float mean = lane_sum<Lanes>(total, mask) / Width;
        float var = 0.0f;
#pragma unroll
        for (int j = 0; j < Pack; ++j) {
            sum.x[j] -= mean;
            var += __fmul_rn(sum.x[j], sum.x[j]);
        }
        const float inv = rsqrtf(lane_sum<Lanes>(var, mask) / Width + 1e-5f);
        if (col >= first_col && col < first_col + col_tile) {
            BfPack w = load_bf(weight + col), b = load_bf(bias + col), result;
#pragma unroll
            for (int j = 0; j < Pack; ++j)
                result.x[j] = bf(fmaf(sum.x[j] * inv, fp(w.x[j]), fp(b.x[j])));
            store_bf(out + row * Width + col, result);
        }
    }
}

template<int Threads>
inline int launch_threads(int op, dim3 grid, int tile, const Word *a, const void *b,
                          const Word *c, const Word *d, const Word *e, Word *out, mcStream_t stream) {
    const Word *bf_b = static_cast<const Word *>(b);
    switch (op) {
        case 4:
            switch (tile) {
                case 64: middle_reduce<64, Threads><<<grid, Threads, 0, stream>>>(a, bf_b, out); break;
                case 128: middle_reduce<128, Threads><<<grid, Threads, 0, stream>>>(a, bf_b, out); break;
                case 256: middle_reduce<256, Threads><<<grid, Threads, 0, stream>>>(a, bf_b, out); break;
                case 512: middle_reduce<512, Threads><<<grid, Threads, 0, stream>>>(a, bf_b, out); break;
                case 1024: middle_reduce<1024, Threads><<<grid, Threads, 0, stream>>>(a, bf_b, out); break;
                default: return -1;
            }
            break;
        case 5:
            dit_adaln<Threads, 256, 64><<<grid, Threads, 0, stream>>>(a, bf_b, c, d, e, out);
            break;
        case 6: gather_pool_norm<Threads><<<grid, Threads, 0, stream>>>(
                    a, static_cast<const int64_t *>(b), c, d, out, tile);
                break;
        default: return -1;
    }
    return static_cast<int>(mcGetLastError());
}

inline int launch_row(int op, dim3 grid, int threads, int col_tile, int red_tile, const void *a, const void *b,
                      const void *c, const void *d, const void *e, void *output, mcStream_t stream) {
    if (op == 5 && (col_tile != 256 || red_tile != 64)) return static_cast<int>(mcErrorInvalidValue);
    const auto *x = static_cast<const Word *>(a), *z = static_cast<const Word *>(c);
    const auto *w = static_cast<const Word *>(d), *v = static_cast<const Word *>(e);
    auto *out = static_cast<Word *>(output);
    switch (threads) {
        case 64: return launch_threads<64>(op, grid, col_tile, x, b, z, w, v, out, stream);
        case 128: return launch_threads<128>(op, grid, col_tile, x, b, z, w, v, out, stream);
        case 256: return launch_threads<256>(op, grid, col_tile, x, b, z, w, v, out, stream);
        case 512: return launch_threads<512>(op, grid, col_tile, x, b, z, w, v, out, stream);
        case 1024: return launch_threads<1024>(op, grid, col_tile, x, b, z, w, v, out, stream);
        default: return -1;
    }
}

} // namespace ks3_row

namespace ks3_tp {
using namespace ks3_row;
constexpr int Rows = 512, Width = 3584;

__global__ void cast_weights(const Word *weight, float *converted, int tile) {
    const int begin = blockIdx.x * tile;
    for (int c = threadIdx.x; c < tile && begin + c < Width; c += blockDim.x)
        converted[begin + c] = fp(weight[begin + c]);
}

template<bool Converted>
__device__ inline float get_weight(const Word *weight, const float *workspace, int col) {
    if constexpr (Converted) return workspace[col];
    return fp(weight[col]);
}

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

// A CTA may own several rows or one output stripe. Each wave reduces the full
// row in the selected column panels, then writes its CTA's share of the output.
template<bool Converted>
__global__ void row_norm_tiled(const Word *x, const Word *res, const Word *weight,
                               const float *workspace, Word *out, int row_tile, int panel) {
    const int lane = threadIdx.x % Wave;
    const int first_row = blockIdx.x * row_tile;
    const int first_col = Width * blockIdx.y / gridDim.y;
    const int end_col = Width * (blockIdx.y + 1) / gridDim.y;
    for (int r = threadIdx.x / Wave; r < row_tile && first_row + r < Rows; r += blockDim.x / Wave) {
        const int base = (first_row + r) * Width;
        float square_sum = 0.0f;
        for (int p = 0; p < Width; p += panel)
            for (int c = p + lane; c < Width && c < p + panel; c += Wave) {
                const float h = fp(x[base + c]) + fp(res[base + c]);
                square_sum = fmaf(h, h, square_sum);
            }
        const float inv = rsqrtf(lane_sum<Wave>(square_sum) / Width + 1e-6f);
        for (int c = first_col + lane; c < end_col; c += Wave) {
            const float h = fp(x[base + c]) + fp(res[base + c]);
            out[base + c] = bf(h * inv * get_weight<Converted>(weight, workspace, c));
        }
    }
}

inline int launch(int stage, dim3 grid, int threads, int tile, int row_tile, int panel,
                  const Word *x, const Word *res, const Word *weight, Word *out,
                  float *workspace, mcStream_t stream) {
    if (stage == 0) {
        cast_weights<<<grid, threads, 0, stream>>>(weight, workspace, tile);
    } else if (stage == 2) {
        row_norm_tiled<true><<<grid, threads, 0, stream>>>(x, res, weight, workspace, out, row_tile, panel);
    } else if (row_tile != 1 || grid.y != 1 || grid.x != Rows) {
        row_norm_tiled<false><<<grid, threads, 0, stream>>>(x, res, weight, workspace, out, row_tile, panel);
    } else {
        switch (threads) {
        case 64: row_norm_resident<64><<<grid, 64, 0, stream>>>(x, res, weight, out); break;
        case 128: row_norm_resident<128><<<grid, 128, 0, stream>>>(x, res, weight, out); break;
        case 256: row_norm_resident<256><<<grid, 256, 0, stream>>>(x, res, weight, out); break;
        case 512: row_norm_resident<512><<<grid, 512, 0, stream>>>(x, res, weight, out); break;
        case 1024: row_norm_resident<1024><<<grid, 1024, 0, stream>>>(x, res, weight, out); break;
        default: return static_cast<int>(mcErrorInvalidValue);
        }
    }
    return static_cast<int>(mcGetLastError());
}
} // namespace ks3_tp

// Layout shared with Launch in the Python driver.
struct Round3Launch {
    int op, stage, gx, gy, threads, tile, depth, stages, splits, heads, row_tile, use_bsm;
};

extern "C" int ks_launch(const Round3Launch *params, const void *a, const void *b, const void *c,
                         const void *d, const void *e, void *output, float *workspace, void *stream_ptr) {
    const Round3Launch &p = *params;
    const dim3 grid(p.gx, p.gy);
    const auto stream = reinterpret_cast<mcStream_t>(stream_ptr);
    switch (p.op) {
    case 1:
    case 2:
        return ks_round3_attn::launch(p.op == 1 ? 8 : 7, p.heads, p.stage, p.gx, p.threads,
                                      p.tile, p.depth, p.splits, p.stages, p.use_bsm != 0, a, b, c, output, workspace, stream);
    case 3:
        return launch_r3_skinny_gemm(grid, p.threads, p.tile, p.depth, p.stages, a, b, c, d, output, stream);
    case 4:
    case 5:
    case 6:
        return ks3_row::launch_row(p.op, grid, p.threads, p.tile, p.depth, a, b, c, d, e, output, stream);
    case 7:
        return ks3_tp::launch(p.stage, grid, p.threads, p.tile, p.row_tile, p.depth,
                              static_cast<const uint16_t *>(a), static_cast<const uint16_t *>(b),
                              static_cast<const uint16_t *>(c), static_cast<uint16_t *>(output), workspace, stream);
    default:
        return static_cast<int>(mcErrorInvalidValue);
    }
}
