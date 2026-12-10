#include <mc_runtime.h>
#include <common/maca_bfloat16.h>
#include <cmath>
#include <cstdint>

// BF16 vectors use one aligned 128-bit transaction for eight consecutive elements.
// Tensor data pointers refer to the first logical element of each real view.
namespace ks_round2 {

using Word = uint16_t;
constexpr int V = 8;       // bfloat16 elements per uint4
constexpr int WAVE = 64;
constexpr unsigned long long MASK = 0xffffffffffffffffULL;

union Packet {
    uint4 raw;
    Word elem[V];
};

__device__ inline Packet load(const Word *src) {
    Packet p;
    p.raw = *reinterpret_cast<const uint4 *>(src);
    return p;
}

__device__ inline void store(Word *dst, Packet p) {
    *reinterpret_cast<uint4 *>(dst) = p.raw;
}

__device__ inline float fp(Word bits) {
    return __uint_as_float(static_cast<unsigned>(bits) << 16);
}

__device__ inline Word bf(float x) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return static_cast<Word>((bits >> 16) | 0x40U);
    return static_cast<Word>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

template<bool Fast>
__global__ void gated_gelu(const Word *x, const Word *gate, const Word *res, Word *out) {
    int col = (blockIdx.x * 128 + threadIdx.x) * V;
    Packet a = load(x + col), g = load(gate + col), r = load(res + col), result;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        float y = fp(g.elem[i]);
        float z = 0.7978845608028654f * (y + 0.044715f * y * y * y);
        float th;
        if constexpr (Fast) {
            float e = __expf(-2.0f * fabsf(z));
            th = copysignf((1.0f - e) / (1.0f + e), z);
        } else {
            th = tanhf(z);
        }
        float v = (0.5f * y * (1.0f + th)) * fp(a.elem[i]) + fp(r.elem[i]);
        result.elem[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
    }
    store(out + col, result);
}

__global__ void qknorm_rope(const Word *q, const Word *cos, const Word *sin, const Word *weight, Word *out) {
    int token = blockIdx.x, head = threadIdx.x / 16, lane = threadIdx.x % 16, col = lane * V;
    Packet a = load(q + token * 6144 + head * 128 + col), w = load(weight + col);
    Packet c = load(cos + token * 128 + col), s = load(sin + token * 128 + col), result;
    float sum = 0, h[V];
#pragma unroll
    for (int i = 0; i < V; ++i) sum += fp(a.elem[i]) * fp(a.elem[i]);
#pragma unroll
    for (int d = 8; d; d >>= 1) sum += __shfl_xor_sync(MASK, sum, d, 16);
    float inv = rsqrtf(sum / 128.0f + 1e-6f);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        h[i] = fp(a.elem[i]) * inv * fp(w.elem[i]);
        float other = __shfl_xor_sync(MASK, h[i], 8, 16);
        result.elem[i] = bf(h[i] * fp(c.elem[i]) + (lane < 8 ? -other : other) * fp(s.elem[i]));
    }
    store(out + (token * 32 + head) * 128 + col, result);
}

template<int Tile>
__global__ void moe_combine(const Word *x, const Word *logits, Word *out) {
    __shared__ float other[Tile];
    int row = blockIdx.x, worker = threadIdx.x / WAVE, off = (threadIdx.x % WAVE) * V;
    const int start = blockIdx.y * Tile + off;
    float prob[6], highest = -INFINITY, total = 0, acc[Tile / 512][V] = {};
#pragma unroll
    for (int k = 0; k < 6; ++k) { prob[k] = fp(logits[row * 6 + k]); highest = fmaxf(highest, prob[k]); }
#pragma unroll
    for (int k = 0; k < 6; ++k) { prob[k] = __expf(prob[k] - highest); total += prob[k]; }
    float inv = 1.0f / total;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int k = worker * 3 + j;
#pragma unroll
        for (int pack = 0; pack < Tile / 512; ++pack) {
            Packet v = load(x + (row * 6 + k) * 2048 + start + pack * 512);
#pragma unroll
            for (int i = 0; i < V; ++i) acc[pack][i] += fp(v.elem[i]) * (prob[k] * inv);
        }
    }
    if (worker == 1) {
#pragma unroll
        for (int pack = 0; pack < Tile / 512; ++pack)
#pragma unroll
            for (int i = 0; i < V; ++i) other[off + pack * 512 + i] = acc[pack][i];
    }
    __syncthreads();
    if (worker == 0) {
#pragma unroll
        for (int pack = 0; pack < Tile / 512; ++pack) {
            Packet result;
#pragma unroll
            for (int i = 0; i < V; ++i) result.elem[i] = bf(acc[pack][i] + other[off + pack * 512 + i]);
            store(out + row * 2048 + start + pack * 512, result);
        }
    }
}

// Four independent 16-lane reductions run in each hardware wave. Each sub-wave
// reads two uint4 packs per lane per K=256 panel for a single output channel.
__global__ void decode_gemv(const Word *x, const Word *w, Word *out) {
    const int row = blockIdx.x * 32 + threadIdx.x / 16;
    const int lane = threadIdx.x % 16;
    float sum = 0.0f;
#pragma unroll 1
    for (int k = 0; k < 3584; k += 256) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int col = k + half * 128 + lane * V;
            Packet act = load(x + col);
            Packet weight = load(w + row * 3584 + col);
#pragma unroll
            for (int i = 0; i < V; ++i)
                sum = fmaf(fp(act.elem[i]), fp(weight.elem[i]), sum);
        }
    }
#pragma unroll
    for (int delta = 8; delta; delta /= 2)
        sum += __shfl_xor_sync(MASK, sum, delta, 16);
    if (lane == 0) out[row] = bf(sum);
}

// Four 16-lane groups per wave, four logits per lane. BF16 logits and a
// column tie-break fit in a single integer. Softmax preserves their order.
__global__ void router_topk(const Word *logits, float *out) {
    int row = blockIdx.x * (blockDim.x / 16) + threadIdx.x / 16;
    int lane = threadIdx.x % 16, col = lane * 4;
    union { uint2 raw; Word elem[4]; } item;
    item.raw = *reinterpret_cast<const uint2 *>(logits + row * 64 + col);
    unsigned keys[4];
    float probs[4], maximum = -INFINITY, total = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned bits = item.elem[i];
        unsigned order = bits & 0x8000 ? 0xffffU ^ bits : bits ^ 0x8000U;
        keys[i] = (order << 8) | (64 - col - i);
        probs[i] = fp(bits);
        maximum = fmaxf(maximum, probs[i]);
    }
#pragma unroll
    for (int d = 8; d; d /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(MASK, maximum, d, 16));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        probs[i] = __expf(probs[i] - maximum);
        total += probs[i];
    }
#pragma unroll
    for (int d = 8; d; d /= 2) total += __shfl_xor_sync(MASK, total, d, 16);
    float inv = 1.0f / total;
#pragma unroll
    for (int pick = 0; pick < 6; ++pick) {
        unsigned best = max(max(keys[0], keys[1]), max(keys[2], keys[3]));
#pragma unroll
        for (int d = 8; d; d /= 2) best = max(best, __shfl_xor_sync(MASK, best, d, 16));
        int winning_col = 64 - (best & 255U);
        if (winning_col / 4 == lane) {
            out[row * 6 + pick] = probs[winning_col % 4] * inv;
            keys[winning_col % 4] = 0;
        }
    }
}

__global__ void cast_weights(const Word *w, float *weights) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    weights[col] = fp(w[col]);
}

// The full TP2 source chooses a 256-row tile with 64-column reduction
// panels. Each wave owns a row and processes eight adjacent panels together.
__global__ void tiled_row_norm(const Word *x, const Word *res, const float *weight, Word *out) {
    constexpr int Width = 3584, Sweeps = Width / (WAVE * V);
    const int lane = threadIdx.x % WAVE;
    for (int offset = threadIdx.x / WAVE; offset < 256; offset += 8) {
        const int row_base = (blockIdx.x * 256 + offset) * Width;
        float sum = 0;
#pragma unroll
        for (int i = 0; i < Sweeps; ++i) {
            const int col = (i * WAVE + lane) * V;
            Packet a = load(x + row_base + col), b = load(res + row_base + col);
#pragma unroll
            for (int j = 0; j < V; ++j) {
                float h = fp(a.elem[j]) + fp(b.elem[j]);
                sum += h * h;
            }
        }
#pragma unroll
        for (int d = WAVE / 2; d; d /= 2) sum += __shfl_xor_sync(MASK, sum, d, WAVE);
        float inv = rsqrtf(sum / Width + 1e-6f);
#pragma unroll
        for (int i = 0; i < Sweeps; ++i) {
            const int col = (i * WAVE + lane) * V;
            Packet a = load(x + row_base + col), b = load(res + row_base + col), result;
#pragma unroll
            for (int j = 0; j < V; ++j)
                result.elem[j] = bf((fp(a.elem[j]) + fp(b.elem[j])) * inv * weight[col + j]);
            store(out + row_base + col, result);
        }
    }
}

// The separate row-resident plan assigns one CTA per row and retains h across
// its wave reduction. Seven waves load data and the eighth contributes zero.
__global__ void row_norm(const Word *x, const Word *res, const Word *weight, Word *out) {
    constexpr int Width = 3584;
    __shared__ float wave_sums[8];
    const int col = threadIdx.x * V, base = blockIdx.x * Width;
    float h[V], sum = 0.0f;
    if (col < Width) {
        Packet a = load(x + base + col), b = load(res + base + col);
#pragma unroll
        for (int i = 0; i < V; ++i) {
            h[i] = fp(a.elem[i]) + fp(b.elem[i]);
            sum += h[i] * h[i];
        }
    }
#pragma unroll
    for (int d = WAVE / 2; d; d /= 2) sum += __shfl_xor_sync(MASK, sum, d, WAVE);
    if (threadIdx.x % WAVE == 0) wave_sums[threadIdx.x / WAVE] = sum;
    __syncthreads();
    if (col < Width) {
        sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += wave_sums[w];
        float inv = rsqrtf(sum / Width + 1e-6f);
        Packet w = load(weight + col), result;
#pragma unroll
        for (int i = 0; i < V; ++i) result.elem[i] = bf(h[i] * inv * fp(w.elem[i]));
        store(out + base + col, result);
    }
}

// The numerator is contiguous in output channels. Each statistic is contiguous
// in splits so four neighboring lanes can load all scalar states of one stripe.
constexpr int GqaWidth = 128;
constexpr int GqaStripe = 32;
constexpr int GqaHeads = 8;
constexpr int GqaRows = 8 * 32;
constexpr int GqaStripes = GqaWidth / GqaStripe;
constexpr int GqaSplits = 4;
constexpr int GqaLength = 1536;
constexpr int GqaPanel = 32;
constexpr int GqaStates = GqaRows * GqaStripes * GqaSplits;

using GqaPair = int __attribute__((ext_vector_type(2)));
using GqaAcc = float __attribute__((ext_vector_type(4)));
using GqaVector = unsigned __attribute__((ext_vector_type(4)));

__device__ inline GqaPair gqa_pack(Word a, Word b, Word c, Word d) {
    return GqaPair{int(unsigned(a) | (unsigned(b) << 16)),
                   int(unsigned(c) | (unsigned(d) << 16))};
}

// BSM writes one 16-byte vector per lane at consecutive shared addresses.
// Permute only each row's global source vectors, then undo it on shared reads.
template<int Cols>
__device__ inline void gqa_stage(const Word *src, Word *dst, int tid) {
    constexpr int Vecs = Cols / V;
    const int token = tid / Vecs;
    const int vec = (tid % Vecs) ^ (token % Vecs);
    auto from = const_cast<Word *>(src + token * GqaWidth + vec * V);
    __builtin_mxc_ldg_b128_bsm(dst + tid * V, from, 0, -1, true, true, false, true);
}

__device__ inline void gqa_stage_kv(const Word *k, const Word *v, Word *dst) {
    const int tid = threadIdx.x;
    gqa_stage<GqaWidth>(k, dst, tid);
    if (tid < GqaPanel * GqaStripe / V)
        gqa_stage<GqaStripe>(v, dst + GqaPanel * GqaWidth, tid);
}

__device__ inline Word gqa_read_value(const Word *shared, int token, int channel) {
    const int vector = (channel / V) ^ (token % (GqaStripe / V));
    return shared[token * GqaStripe + vector * V + channel % V];
}

union GqaScoreTile {
    float logits[GqaHeads][GqaPanel];
    unsigned prob[GqaHeads][GqaPanel];
};

__global__ void splitkv_main(const Word *q, const Word *k, const Word *v, float *workspace) {
    constexpr int StageWords = GqaPanel * (GqaWidth + GqaStripe);
    constexpr int PanelWords = GqaPanel * GqaWidth;
    constexpr int PanelsPerSplit = GqaLength / (GqaSplits * GqaPanel);
    const int tid = threadIdx.x;
    const int wave = tid / WAVE, lane = tid % WAVE;
    const int group = blockIdx.x / (GqaStripes * GqaSplits);
    const int split = (blockIdx.x / GqaStripes) % GqaSplits;
    const int stripe = blockIdx.x % GqaStripes;
    const int kv_base = (group * GqaLength + split * PanelsPerSplit * GqaPanel) * GqaWidth;
    k += kv_base;
    v += kv_base + stripe * GqaStripe;

    __shared__ __align__(16) Word panels[2][StageWords];
    __shared__ __align__(16) GqaScoreTile scores;
    gqa_stage_kv(k, v, panels[0]);

    // The first two waves each own a 16-column fragment. Duplicate the eight
    // valid rows in the upper half of the MMA's 16-row input fragment.
    const int atom_col = lane % 16, quarter = lane / 16;
    const int input_head = atom_col % GqaHeads;
    GqaVector query[GqaWidth / 32];
    if (wave < 2) {
        const Word *query_row = q + (group * GqaHeads + input_head) * GqaWidth;
#pragma unroll
        for (int step = 0; step < GqaWidth / 32; ++step)
            query[step] = *reinterpret_cast<const GqaVector *>(query_row + step * 32 + quarter * V);
    }
    GqaAcc numerator = {};
    float running_max = -INFINITY;
    float denominator = 0.0f;
#pragma unroll 1
    for (int panel = 0; panel < PanelsPerSplit; ++panel) {
        Word *shared_k = panels[panel % 2];
        const Word *shared_v = shared_k + PanelWords;
        // After QK completes the first eight floats of this retired key panel
        // carry the rescaling factors from the softmax waves to the PV waves.
        float *carry = reinterpret_cast<float *>(shared_k);
        __builtin_mxc_arrive(64);
        __syncthreads();
        if (panel + 1 < PanelsPerSplit) {
            const int offset = (panel + 1) * PanelWords;
            gqa_stage_kv(k + offset, v + offset, panels[(panel + 1) % 2]);
        }
        if (wave < 2) {
            const int token = wave * 16 + atom_col;
            GqaAcc dot = {};
#pragma unroll
            for (int step = 0; step < GqaWidth / 32; ++step) {
                const int vec = (step * 4 + quarter) ^ (token % (GqaWidth / V));
                const auto key = *reinterpret_cast<const GqaVector *>(shared_k + token * GqaWidth + vec * V);
                const GqaVector a = query[step];
                dot = __builtin_mxc_mma_16x16x16bf16(GqaPair{int(a[0]), int(a[1])},
                                                      GqaPair{int(key[0]), int(key[1])}, dot);
                dot = __builtin_mxc_mma_16x16x16bf16(GqaPair{int(a[2]), int(a[3])},
                                                      GqaPair{int(key[2]), int(key[3])}, dot);
            }
            if (quarter < GqaHeads / 4) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    scores.logits[quarter * 4 + i][token] = dot[i] * 0.08838834764831844f;
            }
        }
        __syncthreads();
        if (tid < GqaHeads * GqaPanel) {
            const int head = tid / GqaPanel, token = tid % GqaPanel;
            const float score = scores.logits[head][token];
            float maximum = score;
#pragma unroll
            for (int d = GqaPanel / 2; d > 0; d /= 2)
                maximum = fmaxf(maximum, __shfl_xor_sync(MASK, maximum, d, WAVE));
            maximum = fmaxf(maximum, running_max);
            const float old_scale = __expf(running_max - maximum);
            const float probability = __expf(score - maximum);
            const Word high = bf(probability);
            const Word low = bf(probability - fp(high));
            scores.prob[head][token] = unsigned(high) | (unsigned(low) << 16);
            float sum = probability;
#pragma unroll
            for (int d = GqaPanel / 2; d > 0; d /= 2)
                sum += __shfl_xor_sync(MASK, sum, d, WAVE);
            if (token == 0) carry[head] = old_scale;
            denominator = fmaf(denominator, old_scale, sum);
            running_max = maximum;
        }
        __syncthreads();
        if (wave < 2) {
            const int col = wave * 16 + atom_col;
            GqaAcc high = {}, low = {};
#pragma unroll
            for (int step = 0; step < GqaPanel / 16; ++step) {
                const int first = step * 16 + quarter * 4;
                const auto parts = *reinterpret_cast<const GqaVector *>(&scores.prob[input_head][first]);
                const GqaPair p_hi = gqa_pack(Word(parts[0]), Word(parts[1]), Word(parts[2]), Word(parts[3]));
                const GqaPair p_lo = gqa_pack(Word(parts[0] >> 16), Word(parts[1] >> 16),
                                              Word(parts[2] >> 16), Word(parts[3] >> 16));
                const GqaPair values = gqa_pack(gqa_read_value(shared_v, first, col),
                                                gqa_read_value(shared_v, first+1, col),
                                                gqa_read_value(shared_v, first+2, col),
                                                gqa_read_value(shared_v, first+3, col));
                high = __builtin_mxc_mma_16x16x16bf16(p_hi, values, high);
                low = __builtin_mxc_mma_16x16x16bf16(p_lo, values, low);
            }
            if (quarter < GqaHeads / 4) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    numerator[i] = fmaf(numerator[i], carry[quarter * 4 + i], high[i] + low[i]);
            }
        }
    }

    const int first_state = (group * GqaHeads * GqaStripes + stripe) * GqaSplits + split;
    if (wave < 2 && quarter < GqaHeads / 4) {
        const int col = wave * 16 + atom_col;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int state = first_state + (quarter * 4 + i) * GqaStripes * GqaSplits;
            workspace[state * GqaStripe + col] = numerator[i];
        }
    }
    if (tid < GqaHeads * GqaPanel && tid % GqaPanel == 0) {
        const int state = first_state + (tid / GqaPanel) * GqaStripes * GqaSplits;
        float *maxima = workspace + GqaStates * GqaStripe;
        maxima[state] = running_max;
        maxima[GqaStates + state] = denominator;
    }
}

__global__ void splitkv_combine(const float *workspace, Word *out) {
    const int lane = threadIdx.x;
    const int stripe_row = blockIdx.x;
    const float *maxima = workspace + GqaStates * GqaStripe;
    const float *denominators = maxima + GqaStates;
    const int state = stripe_row * GqaSplits + lane;
    const float maximum = lane < GqaSplits ? maxima[state] : -INFINITY;
    const float denominator = lane < GqaSplits ? denominators[state] : 0.0f;
    float global_max = maximum;
#pragma unroll
    for (int d = GqaSplits / 2; d > 0; d /= 2)
        global_max = fmaxf(global_max, __shfl_xor_sync(MASK, global_max, d, WAVE));
    global_max = __shfl_sync(MASK, global_max, 0, WAVE);
    const float weight = __expf(maximum - global_max);
    float weight_sum = weight * denominator;
#pragma unroll
    for (int d = GqaSplits / 2; d > 0; d /= 2)
        weight_sum += __shfl_xor_sync(MASK, weight_sum, d, WAVE);
    const float reciprocal = __shfl_sync(MASK, 1.0f / weight_sum, 0, WAVE);
    float numerator = 0.0f;
#pragma unroll
    for (int split = 0; split < GqaSplits; ++split) {
        const float scale = __shfl_sync(MASK, weight, split, WAVE);
        if (lane < GqaStripe) {
            const int offset = (stripe_row * GqaSplits + split) * GqaStripe + lane;
            numerator = fmaf(scale, workspace[offset], numerator);
        }
    }
    if (lane < GqaStripe)
        out[stripe_row * GqaStripe + lane] = bf(numerator * reciprocal);
}

// Error-free transformation of one FP32 addition, followed by an FP32 sum of the residuals.
// BF16 products with ordinary finite, non-underflowing FP32 magnitudes are exact in FP32.
struct SkinnyCompensatedSum {
    float hi = 0.0f;
    float lo = 0.0f;

    __device__ static float two_sum(float a, float b, float &error) {
        const float s = a + b;
        const float z = s - a;
        error = (a - (s - z)) + (b - z);
        return s;
    }

    __device__ void add(float term) {
        float error;
        hi = two_sum(hi, term, error);
        lo += error;
    }

    template<int Lanes>
    __device__ void reduce() {
#pragma unroll
        for (int d = Lanes / 2; d; d /= 2) {
            const float peer_hi = __shfl_xor_sync(MASK, hi, d, Lanes);
            const float peer_lo = __shfl_xor_sync(MASK, lo, d, Lanes);
            add(peer_hi);
            add(peer_lo);
        }
    }

    __device__ Word round_linear(float bias) {
        add(bias);
        float residual;
        const float rounded = two_sum(hi, lo, residual);
        const unsigned bits = __float_as_uint(rounded);
        // When the rounded FP32 estimate hits a BF16 midpoint, the low part
        // distinguishes its two sides. A true tie keeps bf()'s ties-to-even rule.
        if ((bits & 0xffffU) == 0x8000U && residual != 0.0f) {
            const unsigned toward_zero = bits >> 16;
            const bool away_from_zero = (bits >> 31) == (__float_as_uint(residual) >> 31);
            return static_cast<Word>(toward_zero + away_from_zero);
        }
        return bf(rounded);
    }
};

template<int Lanes>
__global__ void skinny_gemm_compensated(const Word *x, const Word *w, const Word *bias,
                                        const Word *res, Word *out) {
    constexpr int K = 3584, N = 3584, M = 5;
    __shared__ uint4 acts[M * K / V];
    for (int i = threadIdx.x; i < M * K / V; i += blockDim.x)
        acts[i] = reinterpret_cast<const uint4 *>(x)[i];
    __syncthreads();
    const int lane = threadIdx.x % Lanes, n = blockIdx.x * 16 + threadIdx.x / Lanes;
    SkinnyCompensatedSum sums[M];
    for (int col = lane * V; col < K; col += Lanes * V) {
        Packet weight = load(w + n * K + col);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            Packet act;
            act.raw = acts[(m * K + col) / V];
#pragma unroll
            for (int i = 0; i < V; ++i)
                sums[m].add(fp(weight.elem[i]) * fp(act.elem[i]));
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        sums[m].template reduce<Lanes>();
        if (lane == 0) {
            Word linear = sums[m].round_linear(fp(bias[n]));
            out[m * N + n] = bf(fp(linear) + fp(res[m * N + n]));
        }
    }
}

using LinearPair = int __attribute__((ext_vector_type(2)));
using LinearAcc = float __attribute__((ext_vector_type(4)));
using LinearPack = unsigned __attribute__((ext_vector_type(4)));

template<int Rows, int Depth, int Threads>
__device__ inline void linear_bsm(const Word *src, Word *dst, int k) {
    constexpr int Vecs = Depth / V;
    for (int i = threadIdx.x; i < Rows * Vecs; i += Threads) {
        const int row = i / Vecs;
        const int source_vec = (i % Vecs) ^ (row % Vecs);
        Word *from = const_cast<Word *>(src + row * 3584 + k + source_vec * V);
        if constexpr (Rows == 5) {
            // Row 4 occupies just sixteen lanes next to the first weight row.
            // Give that tail explicit shared-store addresses, disjoint from the
            // other waves' asynchronous weight copies.
            if (row == 4) store(dst + i * V, load(from));
            else __builtin_mxc_ldg_b128_bsm(dst + i * V, from, 0, -1, true, true, false, true);
        } else {
            __builtin_mxc_ldg_b128_bsm(dst + i * V, from, 0, -1, true, true, false, true);
        }
    }
}

template<int Depth>
__device__ inline const Word *linear_fragment(const Word *panel, int row, int k) {
    constexpr int Vecs = Depth / V;
    const int physical = (k / V) ^ (row % Vecs);
    return panel + row * Depth + physical * V + k % V;
}

// Four product groups per MMA fragment keep the longer carry in FP32 vector
// registers. A long uncorrected MMA carry crosses BF16 rounding boundaries
// for this linear+bias output. Each activation/weight panel is still fetched once.
__device__ inline void add_linear_fragment(LinearPair x, LinearPair w,
                                           LinearAcc &sum, LinearAcc &error) {
#pragma unroll
    for (int word = 0; word < 4; ++word) {
        LinearPair group = {};
        group[word / 2] = unsigned(x[word / 2]) & (0xffffu << (16 * (word % 2)));
        LinearAcc zero = {};
        LinearAcc term = __builtin_mxc_mma_16x16x16bf16(group, w, zero);
        LinearAcc adjusted = term - error;
        LinearAcc next = sum + adjusted;
        error = (next - sum) - adjusted;
        sum = next;
    }
}

__global__ void skinny_mma(const Word *x, const Word *w, const Word *bias, const Word *res, Word *out) {
    constexpr int M = 5, Tile = 16, Depth = 128, Stages = 4, Width = 3584;
    constexpr int StageWords = (M + Tile) * Depth, Trips = Width / Depth;
    __shared__ __align__(16) Word panels[Stages * StageWords];
    const int lane = threadIdx.x % WAVE, arow = lane % 16 < M ? lane % 16 : 0;
    const Word *weights = w + blockIdx.x * Tile * Width;
    auto issue = [&](int trip) {
        Word *slot = panels + (trip % Stages) * StageWords;
        linear_bsm<M, Depth, 256>(x, slot, trip * Depth);
        linear_bsm<Tile, Depth, 256>(weights, slot + M * Depth, trip * Depth);
    };
#pragma unroll
    for (int i = 0; i < Stages - 1; ++i) issue(i);
    LinearAcc sum = {}, error = {};
#pragma unroll 1
    for (int trip = 0; trip < Trips; ++trip) {
        __builtin_mxc_arrive(64);
        __syncthreads();
        if (trip + Stages - 1 < Trips) issue(trip + Stages - 1);
        if (threadIdx.x >= WAVE) continue;
        const Word *a = panels + (trip % Stages) * StageWords;
        const Word *b = a + M * Depth;
#pragma unroll
        for (int k = 0; k < Depth; k += 32) {
            int subk = k + (lane / 16) * V;
            auto av = *reinterpret_cast<const LinearPack *>(linear_fragment<Depth>(a, arow, subk));
            auto bv = *reinterpret_cast<const LinearPack *>(linear_fragment<Depth>(b, lane % Tile, subk));
#pragma unroll
            for (int half = 0; half < 2; ++half)
                add_linear_fragment(LinearPair{int(av[2 * half]), int(av[2 * half + 1])},
                                    LinearPair{int(bv[2 * half]), int(bv[2 * half + 1])}, sum, error);
        }
    }
    if (threadIdx.x < WAVE) {
        int n = blockIdx.x * Tile + lane % Tile;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int m = (lane / 16) * 4 + i;
            if (m < M) {
                SkinnyCompensatedSum result{sum[i], -error[i]};
                Word linear = result.round_linear(fp(bias[n]));
                out[m * Width + n] = bf(fp(linear) + fp(res[m * Width + n]));
            }
        }
    }
}

} // namespace ks_round2

// Python supplies one entry for each predictor-selected launch. The collective
// itself runs on the PyTorch process group's stream outside this entry point.
extern "C" int ks_launch(int op, int stage, int gx, int gy, int threads,
                         const void *a, const void *b, const void *c, const void *d,
                         void *output, float *workspace, void *stream_ptr) {
    using namespace ks_round2;
    const auto *x = static_cast<const Word *>(a), *y = static_cast<const Word *>(b);
    const auto *z = static_cast<const Word *>(c), *w = static_cast<const Word *>(d);
    auto *out = static_cast<Word *>(output);
    mcStream_t s = reinterpret_cast<mcStream_t>(stream_ptr);
    dim3 grid(gx, gy);
    switch (op) {
        case 11: gated_gelu<false><<<grid, threads, 0, s>>>(x, y, z, out); break;
        case 1: gated_gelu<true><<<grid, threads, 0, s>>>(x, y, z, out); break;
        case 2: qknorm_rope<<<grid, threads, 0, s>>>(x, y, z, w, out); break;
        case 3: case 13:
            if (gy == 4) moe_combine<512><<<grid, threads, 0, s>>>(x, y, out);
            else moe_combine<1024><<<grid, threads, 0, s>>>(x, y, out);
            break;
        case 4: decode_gemv<<<grid, threads, 0, s>>>(x, y, out); break;
        case 5:
            if (threads == 256) skinny_mma<<<grid, threads, 0, s>>>(x, y, z, w, out);
            else skinny_gemm_compensated<32><<<grid, threads, 0, s>>>(x, y, z, w, out);
            break;
        case 15: skinny_gemm_compensated<32><<<grid, threads, 0, s>>>(x, y, z, w, out); break;
        case 6:
            if (stage == 0) splitkv_main<<<grid, threads, 0, s>>>(x, y, z, workspace);
            else splitkv_combine<<<grid, threads, 0, s>>>(workspace, out);
            break;
        case 7: router_topk<<<grid, threads, 0, s>>>(x, static_cast<float *>(output)); break;
        case 8:
            if (stage == 0) cast_weights<<<grid, threads, 0, s>>>(z, workspace);
            else tiled_row_norm<<<grid, threads, 0, s>>>(x, y, workspace, out);
            break;
        case 18: row_norm<<<grid, threads, 0, s>>>(x, y, z, out); break;
        default: return -1;
    }
    return static_cast<int>(mcGetLastError());
}
