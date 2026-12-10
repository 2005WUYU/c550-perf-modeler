#include <mc_runtime.h>
#include <common/maca_bfloat16.h>
#include <cmath>
#include <cstdint>

namespace ex_dag_r5 {

using Word = uint16_t;
using Pair = int __attribute__((ext_vector_type(2)));
using Acc = float __attribute__((ext_vector_type(4)));
using U4 = unsigned __attribute__((ext_vector_type(4)));
constexpr int WAVE = 64;
constexpr unsigned long long FULL_MASK = 0xffffffffffffffffULL;

struct LaunchPlan {
    int grid, threads, tile_m, tile_n, tile_k, stages, split_k, vec_bytes;
    int use_bsm, residence, group_m, deferred, second_grid, second_threads;
    int panels_per_wait, accumulation, segment_panels, operand_bytes, second_vec_bytes;
};

__device__ inline float bf_to_fp(Word x) {
    return __uint_as_float(static_cast<unsigned>(x) << 16);
}

__device__ inline Word fp_to_bf(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

// Pack global memory operations at the plan's byte width, including forced rereads.
template<int Bytes> struct RawWord;
template<> struct RawWord<2> { using Type = uint16_t; };
template<> struct RawWord<4> { using Type = uint32_t; };
template<> struct RawWord<8> { using Type = unsigned __attribute__((ext_vector_type(2))); };
template<> struct RawWord<16> { using Type = U4; };

template<typename T, int Bytes>
union Packet {
    using Raw = typename RawWord<Bytes>::Type;
    static constexpr int Count = Bytes / sizeof(T);
    Raw bits;
    T elem[Count];
};

template<typename T, int Bytes, bool Reread = false>
__device__ inline Packet<T, Bytes> read_packet(const T *ptr) {
    using Raw = typename Packet<T, Bytes>::Raw;
    Packet<T, Bytes> packet;
    if constexpr (Reread) {
        packet.bits = *reinterpret_cast<const volatile Raw *>(ptr);
    } else {
        packet.bits = *reinterpret_cast<const Raw *>(ptr);
    }
    return packet;
}

template<typename T, int Bytes>
__device__ inline void write_packet(T *ptr, Packet<T, Bytes> packet) {
    using Raw = typename Packet<T, Bytes>::Raw;
    *reinterpret_cast<Raw *>(ptr) = packet.bits;
}

int launch_attention(const LaunchPlan &p, const Word *q, const Word *k, const Word *v,
                     float *workspace, Word *out, mcStream_t stream);

enum Residence { Retain = 1, Reread = 2, Materialize = 3 };
using Half = _Float16;

__device__ inline float silu(float x) {
    return x * __builtin_mxc_rcpf(1.0f + __expf(-x));
}

template<int Width>
__device__ inline float segment_sum(float value) {
#pragma unroll
    for (int d = Width / 2; d; d >>= 1)
        value += __shfl_xor_sync(FULL_MASK, value, d, WAVE);
    return value;
}

template<int Threads>
__device__ inline float block_sum(float sum, float *partial) {
    sum = segment_sum<WAVE>(sum);
    if (threadIdx.x % WAVE == 0) partial[threadIdx.x / WAVE] = sum;
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (int w = 0; w < Threads / WAVE; ++w) sum += partial[w];
    return sum;
}

template<int Count> struct FloatValues { float elem[Count]; };

template<int Bytes, bool Reload = false>
__device__ inline FloatValues<Packet<Word, Bytes>::Count> gated_packet(const Word *x, const Word *gate) {
    const auto xv = read_packet<Word, Bytes, Reload>(x);
    const auto gv = read_packet<Word, Bytes, Reload>(gate);
    FloatValues<Packet<Word, Bytes>::Count> h;
#pragma unroll
    for (int i = 0; i < xv.Count; ++i)
        h.elem[i] = bf_to_fp(xv.elem[i]) * silu(bf_to_fp(gv.elem[i]));
    return h;
}

template<int Bytes, bool Reload>
__global__ void op1_gated_rmsnorm(const Word *__restrict__ x, const Word *__restrict__ gate,
                                  const Word *__restrict__ gamma, Word *__restrict__ out) {
    constexpr int Cols = 2560, Threads = 256;
    using Vec = Packet<Word, Bytes>;
    constexpr int Stride = Threads * Vec::Count, Trips = (Cols + Stride - 1) / Stride;
    const int base = blockIdx.x * Cols;
    FloatValues<Vec::Count> saved[Reload ? 1 : Trips];
    float sq = 0.0f;
#pragma unroll
    for (int p = 0; p < Trips; ++p) {
        const int col = p * Stride + threadIdx.x * Vec::Count;
        if (col < Cols) {
            const auto h = gated_packet<Bytes>(x + base + col, gate + base + col);
            if constexpr (!Reload) saved[p] = h;
#pragma unroll
            for (int i = 0; i < Vec::Count; ++i) sq = fmaf(h.elem[i], h.elem[i], sq);
        }
    }
    __shared__ float partial[Threads / WAVE];
    const float inv = rsqrtf(block_sum<Threads>(sq, partial) / Cols + 1.0e-6f);
#pragma unroll
    for (int p = 0; p < Trips; ++p) {
        const int col = p * Stride + threadIdx.x * Vec::Count;
        if (col < Cols) {
            FloatValues<Vec::Count> h;
            if constexpr (Reload) h = gated_packet<Bytes, true>(x + base + col, gate + base + col);
            else h = saved[p];
            const auto g = read_packet<Word, Bytes>(gamma + col);
            Vec result;
#pragma unroll
            for (int i = 0; i < Vec::Count; ++i)
                result.elem[i] = fp_to_bf((h.elem[i] * inv) * bf_to_fp(g.elem[i]));
            write_packet(out + base + col, result);
        }
    }
}

__device__ inline float softcap(Word x) {
    const float z = bf_to_fp(x) * (-2.0f / 30.0f);
    const float sigmoid = __builtin_mxc_rcpf(1.0f + __expf(z));
    return 30.0f * fmaf(2.0f, sigmoid, -1.0f);
}

// Each mass is in units of exp(its own maximum). Rescale only the smaller one.
__device__ inline float2 merge_mass(float2 a, float2 b) {
    const float scale = __expf(-fabsf(a.x - b.x));
    const bool raise = a.x < b.x;
    return float2{fmaxf(a.x, b.x), fmaf(raise ? a.y : b.y, scale, raise ? b.y : a.y)};
}

template<int Bytes, bool Reload>
__global__ void op2_softcap_online_softmax(const Word *__restrict__ logits, Word *__restrict__ out) {
    constexpr int Cols = 4096, Threads = 256;
    using Vec = Packet<Word, Bytes>;
    constexpr int Trips = Cols / (Threads * Vec::Count);
    const int base = blockIdx.x * Cols, lane = threadIdx.x % WAVE, wave = threadIdx.x / WAVE;
    FloatValues<Vec::Count> saved[Reload ? 1 : Trips];
    float2 stats{-INFINITY, 0.0f};
#pragma unroll
    for (int p = 0; p < Trips; ++p) {
        const int col = (p * Threads + threadIdx.x) * Vec::Count;
        const auto packet = read_packet<Word, Bytes>(logits + base + col);
#pragma unroll
        for (int i = 0; i < Vec::Count; ++i) {
            const float z = softcap(packet.elem[i]);
            if constexpr (!Reload) saved[p].elem[i] = z;
            stats = merge_mass(stats, float2{z, 1.0f});
        }
    }
#pragma unroll
    for (int d = WAVE / 2; d; d >>= 1) {
        const float2 other{__shfl_xor_sync(FULL_MASK, stats.x, d, WAVE),
                           __shfl_xor_sync(FULL_MASK, stats.y, d, WAVE)};
        stats = merge_mass(stats, other);
    }
    __shared__ float2 partial[Threads / WAVE];
    if (lane == 0) partial[wave] = stats;
    __syncthreads();
    stats = merge_mass(merge_mass(partial[0], partial[1]), merge_mass(partial[2], partial[3]));
    const float inv = __builtin_mxc_rcpf(stats.y);
#pragma unroll
    for (int p = 0; p < Trips; ++p) {
        const int col = (p * Threads + threadIdx.x) * Vec::Count;
        Vec reread, result;
        if constexpr (Reload) reread = read_packet<Word, Bytes, true>(logits + base + col);
#pragma unroll
        for (int i = 0; i < Vec::Count; ++i) {
            float z;
            if constexpr (Reload) z = softcap(reread.elem[i]);
            else z = saved[p].elem[i];
            result.elem[i] = fp_to_bf(__expf(z - stats.x) * inv);
        }
        write_packet(out + base + col, result);
    }
}

template<int Bytes, int Threads, int TokensPerCta, int ColsPerCta>
__global__ void op3_dit_broadcast_mod(const Half *__restrict__ x, const Half *__restrict__ residual,
                                      const Half *__restrict__ mod, Half *__restrict__ out) {
    constexpr int Tokens = 16, Cols = 3072, ColTiles = Cols / ColsPerCta;
    constexpr int TilesPerBatch = (Tokens / TokensPerCta) * ColTiles;
    const int batch = blockIdx.x / TilesPerBatch;
    const int first_row = (blockIdx.x % TilesPerBatch) / ColTiles * TokensPerCta;
    const int first_col = (blockIdx.x % ColTiles) * ColsPerCta;
    using Vec = Packet<Half, Bytes>;
    for (int off = threadIdx.x * Vec::Count; off < ColsPerCta; off += Threads * Vec::Count) {
        const int col = first_col + off;
        const Half *mod_col = mod + batch * 3 * Cols + col;
        const auto sc = read_packet<Half, Bytes>(mod_col);
        const auto sh = read_packet<Half, Bytes>(mod_col + Cols);
        const auto ga = read_packet<Half, Bytes>(mod_col + 2 * Cols);
        FloatValues<Vec::Count> scale, shift, gate;
#pragma unroll
        for (int i = 0; i < Vec::Count; ++i) {
            scale.elem[i] = 1.0f + float(sc.elem[i]);
            shift.elem[i] = float(sh.elem[i]);
            gate.elem[i] = float(ga.elem[i]);
        }
#pragma unroll 1
        for (int s = 0; s < TokensPerCta; ++s) {
            const int offset = ((batch * Tokens + first_row + s) * Cols) + col;
            const auto input = read_packet<Half, Bytes>(x + offset);
            const auto res = read_packet<Half, Bytes>(residual + offset);
            Vec result;
#pragma unroll
            for (int i = 0; i < Vec::Count; ++i) {
                const float v = fmaf(float(input.elem[i]), scale.elem[i], shift.elem[i]);
                result.elem[i] = Half(fmaf(gate.elem[i], silu(v), float(res.elem[i])));
            }
            write_packet(out + offset, result);
        }
    }
}

enum BagPass { GatherAndNormalize, GatherOnly, NormalizeOnly };

template<int Bytes, BagPass Pass>
__global__ void op4_weighted_bag_layernorm(const Half *__restrict__ table, const int *__restrict__ indices,
                                          const float *__restrict__ weights, const Half *__restrict__ gamma,
                                          const Half *__restrict__ beta, float *__restrict__ workspace,
                                          Half *__restrict__ out) {
    constexpr int Dim = 256, Bag = 20, Threads = 64;
    using Vec = Packet<Half, Bytes>;
    using FVec = Packet<float, Bytes>;
    constexpr int Stride = Threads * Vec::Count, Trips = (Dim + Stride - 1) / Stride;
    const int base = blockIdx.x * Dim;
    FloatValues<Vec::Count> pooled[Trips];
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < Trips; ++p) {
        const int col = p * Stride + threadIdx.x * Vec::Count;
        if (col < Dim) {
            FloatValues<Vec::Count> y{};
            if constexpr (Pass == NormalizeOnly) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const auto packet = read_packet<float, Bytes>(workspace + base + col + h * FVec::Count);
#pragma unroll
                    for (int i = 0; i < FVec::Count; ++i) y.elem[h * FVec::Count + i] = packet.elem[i];
                }
            } else {
#pragma unroll 2
                for (int l = 0; l < Bag; ++l) {
                    const int j = blockIdx.x * Bag + l;
                    const auto row = read_packet<Half, Bytes>(table + indices[j] * Dim + col);
                    const float w = weights[j];
#pragma unroll
                    for (int i = 0; i < Vec::Count; ++i) y.elem[i] = fmaf(w, float(row.elem[i]), y.elem[i]);
                }
            }
            if constexpr (Pass == GatherOnly) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    FVec packet;
#pragma unroll
                    for (int i = 0; i < FVec::Count; ++i) packet.elem[i] = y.elem[h * FVec::Count + i];
                    write_packet(workspace + base + col + h * FVec::Count, packet);
                }
            } else {
                pooled[p] = y;
#pragma unroll
                for (int i = 0; i < Vec::Count; ++i) sum += y.elem[i];
            }
        }
    }
    if constexpr (Pass != GatherOnly) {
        // Every lane enters both shuffles, including the inactive upper half at 16B.
        const float mean = segment_sum<WAVE>(sum) / Dim;
        float sq = 0.0f;
#pragma unroll
        for (int p = 0; p < Trips; ++p) {
            if (p * Stride + threadIdx.x * Vec::Count < Dim) {
#pragma unroll
                for (int i = 0; i < Vec::Count; ++i) {
                    const float centered = pooled[p].elem[i] - mean;
                    pooled[p].elem[i] = centered;
                    sq = fmaf(centered, centered, sq);
                }
            }
        }
        const float inv = rsqrtf(segment_sum<WAVE>(sq) / Dim + 1.0e-5f);
#pragma unroll
        for (int p = 0; p < Trips; ++p) {
            const int col = p * Stride + threadIdx.x * Vec::Count;
            if (col < Dim) {
                const auto g = read_packet<Half, Bytes>(gamma + col);
                const auto b = read_packet<Half, Bytes>(beta + col);
                Vec result;
#pragma unroll
                for (int i = 0; i < Vec::Count; ++i) {
                    const float norm = pooled[p].elem[i] * inv;
                    result.elem[i] = Half(fmaf(norm, float(g.elem[i]), float(b.elem[i])));
                }
                write_packet(out + base + col, result);
            }
        }
    }
}

__device__ inline float gelu_tanh(float x) {
    const float arg = 0.7978845608f * fmaf(0.044715f * x, x * x, x);
    const float t = fmaf(-2.0f, __builtin_mxc_rcpf(1.0f + __expf(2.0f * arg)), 1.0f);
    return (0.5f * x) * (1.0f + t);
}

template<int Bytes, int Threads, int ColsPerCta>
__global__ void op5_moe_geglu_combine(const Word *__restrict__ gate, const Word *__restrict__ up,
                                      const float *__restrict__ weights, Word *__restrict__ out) {
    constexpr int Cols = 2048, Experts = 4, ColTiles = Cols / ColsPerCta;
    using Vec = Packet<Word, Bytes>;
    const int token = blockIdx.x / ColTiles, start = (blockIdx.x % ColTiles) * ColsPerCta;
    const auto w = read_packet<float, 16>(weights + token * Experts);
    for (int off = threadIdx.x * Vec::Count; off < ColsPerCta; off += Threads * Vec::Count) {
        const int col = start + off;
        FloatValues<Vec::Count> acc{};
#pragma unroll 2
        for (int e = 0; e < Experts; ++e) {
            const int pos = (token * Experts + e) * Cols + col;
            const auto g = read_packet<Word, Bytes>(gate + pos);
            const auto u = read_packet<Word, Bytes>(up + pos);
#pragma unroll
            for (int i = 0; i < Vec::Count; ++i)
                acc.elem[i] = fmaf(gelu_tanh(bf_to_fp(g.elem[i])) * bf_to_fp(u.elem[i]), w.elem[e], acc.elem[i]);
        }
        Vec result;
#pragma unroll
        for (int i = 0; i < Vec::Count; ++i) result.elem[i] = fp_to_bf(acc.elem[i]);
        write_packet(out + token * Cols + col, result);
    }
}

template<int Bytes, int Threads, int STile>
int launch_dit_cols(const LaunchPlan &p, const Half *x, const Half *res, const Half *mod,
                    Half *out, mcStream_t stream) {
    switch (p.tile_k) {
    case 256:  op3_dit_broadcast_mod<Bytes, Threads, STile,  256><<<p.grid, Threads, 0, stream>>>(x, res, mod, out); break;
    case 768:  op3_dit_broadcast_mod<Bytes, Threads, STile,  768><<<p.grid, Threads, 0, stream>>>(x, res, mod, out); break;
    case 3072: op3_dit_broadcast_mod<Bytes, Threads, STile, 3072><<<p.grid, Threads, 0, stream>>>(x, res, mod, out); break;
    default: return -30;
    }
    return int(mcGetLastError());
}

template<int Bytes, int Threads>
int launch_dit(const LaunchPlan &p, const Half *x, const Half *res, const Half *mod,
               Half *out, mcStream_t stream) {
    switch (p.tile_n) {
    case 1:  return launch_dit_cols<Bytes, Threads,  1>(p, x, res, mod, out, stream);
    case 4:  return launch_dit_cols<Bytes, Threads,  4>(p, x, res, mod, out, stream);
    case 16: return launch_dit_cols<Bytes, Threads, 16>(p, x, res, mod, out, stream);
    default: return -30;
    }
}

template<int Bytes, int Threads>
int launch_moe(const LaunchPlan &p, const Word *gate, const Word *up, const float *weights,
               Word *out, mcStream_t stream) {
    switch (p.tile_n) {
    case 256:  op5_moe_geglu_combine<Bytes, Threads,  256><<<p.grid, Threads, 0, stream>>>(gate, up, weights, out); break;
    case 512:  op5_moe_geglu_combine<Bytes, Threads,  512><<<p.grid, Threads, 0, stream>>>(gate, up, weights, out); break;
    case 2048: op5_moe_geglu_combine<Bytes, Threads, 2048><<<p.grid, Threads, 0, stream>>>(gate, up, weights, out); break;
    default: return -50;
    }
    return int(mcGetLastError());
}

template<int Bytes>
int launch_simt(int op, const LaunchPlan &p, const void *a, const void *b, const void *c,
                const void *d, const void *e, float *workspace, void *out, mcStream_t stream) {
    const auto *wa = static_cast<const Word *>(a), *wb = static_cast<const Word *>(b);
    const auto *wc = static_cast<const Word *>(c);
    const auto *ha = static_cast<const Half *>(a), *hb = static_cast<const Half *>(b);
    const auto *hc = static_cast<const Half *>(c);
    auto *wo = static_cast<Word *>(out);
    auto *ho = static_cast<Half *>(out);
    if (op == 1 && Bytes != 2 && p.threads == 256) {
        if (p.residence == Retain)
            op1_gated_rmsnorm<Bytes, false><<<p.grid, 256, 0, stream>>>(wa, wb, wc, wo);
        else if (p.residence == Reread)
            op1_gated_rmsnorm<Bytes, true><<<p.grid, 256, 0, stream>>>(wa, wb, wc, wo);
        else return -10;
    } else if (op == 2 && Bytes != 2 && p.threads == 256) {
        if (p.residence == Retain)
            op2_softcap_online_softmax<Bytes, false><<<p.grid, 256, 0, stream>>>(wa, wo);
        else if (p.residence == Reread)
            op2_softcap_online_softmax<Bytes, true><<<p.grid, 256, 0, stream>>>(wa, wo);
        else return -20;
    } else if (op == 3) {
        if (p.threads == 128) return launch_dit<Bytes, 128>(p, ha, hb, hc, ho, stream);
        if (p.threads == 256) return launch_dit<Bytes, 256>(p, ha, hb, hc, ho, stream);
        return -30;
    } else if (op == 4 && p.threads == 64) {
        if constexpr (Bytes >= sizeof(float)) {
            const auto *ids = static_cast<const int *>(b);
            const auto *weights = static_cast<const float *>(c);
            const auto *gamma = static_cast<const Half *>(d), *beta = static_cast<const Half *>(e);
            if (p.residence == Retain)
                op4_weighted_bag_layernorm<Bytes, GatherAndNormalize><<<p.grid, 64, 0, stream>>>(
                    ha, ids, weights, gamma, beta, workspace, ho);
            else if (p.residence == Materialize && p.second_threads == 64 && p.second_vec_bytes == Bytes) {
                op4_weighted_bag_layernorm<Bytes, GatherOnly><<<p.grid, 64, 0, stream>>>(
                    ha, ids, weights, gamma, beta, workspace, ho);
                const int rc = int(mcGetLastError());
                if (rc) return rc;
                op4_weighted_bag_layernorm<Bytes, NormalizeOnly><<<p.second_grid, 64, 0, stream>>>(
                    ha, ids, weights, gamma, beta, workspace, ho);
            } else return -40;
        } else return -40;
    } else if (op == 5) {
        const auto *weights = static_cast<const float *>(c);
        if (p.threads == 64)  return launch_moe<Bytes,  64>(p, wa, wb, weights, wo, stream);
        if (p.threads == 128) return launch_moe<Bytes, 128>(p, wa, wb, weights, wo, stream);
        if (p.threads == 256) return launch_moe<Bytes, 256>(p, wa, wb, weights, wo, stream);
        return -50;
    } else return -1;
    return int(mcGetLastError());
}

} // namespace ex_dag_r5

extern "C" int ex_r5_launch(int op, const ex_dag_r5::LaunchPlan *plan, const void *a, const void *b,
                            const void *c, const void *d, const void *e, void *workspace, void *out,
                            void *stream_raw) {
    using namespace ex_dag_r5;
    auto stream = static_cast<mcStream_t>(stream_raw);
    auto *ws = static_cast<float *>(workspace);
    if (op == 6)
        return launch_attention(*plan, static_cast<const Word *>(a), static_cast<const Word *>(b),
                                static_cast<const Word *>(c), ws, static_cast<Word *>(out), stream);
    switch (plan->vec_bytes) {
    case 2:  return launch_simt< 2>(op, *plan, a, b, c, d, e, ws, out, stream);
    case 4:  return launch_simt< 4>(op, *plan, a, b, c, d, e, ws, out, stream);
    case 16: return launch_simt<16>(op, *plan, a, b, c, d, e, ws, out, stream);
    default: return -1;
    }
}

namespace ex_dag_r5 {

// One CTA handles all six query heads sharing a KV group and a contiguous
// range of 32-token panels. The 16x16x16 MMA pads the query dimension in registers.
constexpr int GqaGroups = 16, GqaHeads = 6, GqaLength = 4096, GqaWidth = 128;
constexpr int GqaPanel = 32, GqaThreads = 256, GqaPanelWords = GqaPanel * GqaWidth;
constexpr int GqaRows = GqaGroups * GqaHeads;

__device__ inline int gqa_shared_offset(int token, int col) {
    return token * GqaWidth + ((col / 8) ^ (token % (GqaWidth / 8))) * 8 + col % 8;
}

template<bool UseBsm>
__device__ inline void load_gqa_panel(const Word *src, Word *slot) {
    constexpr int RowVectors = GqaWidth / 8;
#pragma unroll
    for (int pass = 0; pass < GqaPanelWords / (8 * GqaThreads); ++pass) {
        const int vector = threadIdx.x + pass * GqaThreads;
        const int token = vector / RowVectors;
        const int source_vector = (vector % RowVectors) ^ (token % RowVectors);
        const Word *from = src + token * GqaWidth + source_vector * 8;
        if constexpr (UseBsm) {
            __builtin_mxc_ldg_b128_bsm(slot + vector * 8, const_cast<Word *>(from),
                                       0, -1, true, true, false, true);
        } else {
            const U4 payload = *reinterpret_cast<const U4 *>(from);
            *reinterpret_cast<U4 *>(slot + vector * 8) = payload;
        }
    }
}

__device__ inline Pair gqa_value_fragment(const Word *values, int token, int col) {
    const unsigned v0 = values[gqa_shared_offset(token, col)];
    const unsigned v1 = values[gqa_shared_offset(token + 1, col)];
    const unsigned v2 = values[gqa_shared_offset(token + 2, col)];
    const unsigned v3 = values[gqa_shared_offset(token + 3, col)];
    return Pair{int(v0 | (v1 << 16)), int(v2 | (v3 << 16))};
}

template<int Splits, int Stages, bool UseBsm>
__global__ void op6_gqa_decode_main(const Word *__restrict__ q, const Word *__restrict__ k,
                                    const Word *__restrict__ v, float *__restrict__ workspace,
                                    Word *__restrict__ out) {
    constexpr int Panels = GqaLength / (Splits * GqaPanel);
    constexpr int Fragments = GqaWidth / (16 * (GqaThreads / WAVE));
    const int tid = threadIdx.x, wave = tid / WAVE, lane = tid % WAVE;
    const int atom = lane % 16, quarter = lane / 16;
    const int group = blockIdx.x / Splits, split = blockIdx.x % Splits;
    const int kv_base = (group * GqaLength + split * Panels * GqaPanel) * GqaWidth;
    k += kv_base;
    v += kv_base;
    extern __shared__ __align__(16) unsigned char gqa_storage[];
    auto *ring = reinterpret_cast<Word *>(gqa_storage);
    auto *scores = reinterpret_cast<float *>(ring + Stages * 2 * GqaPanelWords);
    float *carry = scores + GqaHeads * GqaPanel;
    auto load = [&](int panel, Word *slot) {
        load_gqa_panel<UseBsm>(k + panel * GqaPanelWords, slot);
        load_gqa_panel<UseBsm>(v + panel * GqaPanelWords, slot + GqaPanelWords);
    };
    if constexpr (Stages == 2) load(0, ring);
    U4 query[GqaWidth / 32] = {};
    if (wave < GqaPanel / 16 && atom < GqaHeads) {
        const Word *query_row = q + (group * GqaHeads + atom) * GqaWidth;
#pragma unroll
        for (int s = 0; s < GqaWidth / 32; ++s)
            query[s] = *reinterpret_cast<const U4 *>(query_row + s * 32 + quarter * 8);
    }
    Acc numerator[Fragments] = {};
    float running_max = -INFINITY, denominator = 0.0f;
#pragma unroll 1
    for (int p = 0; p < Panels; ++p) {
        Word *slot = ring + (p % Stages) * 2 * GqaPanelWords;
        if constexpr (Stages == 1) load(p, slot);
        if constexpr (UseBsm) __builtin_mxc_arrive(64);
        __syncthreads();
        if constexpr (Stages == 2) {
            if (p + 1 < Panels) load(p + 1, ring + ((p + 1) % Stages) * 2 * GqaPanelWords);
        }
        if (wave < GqaPanel / 16) {
            const int token = wave * 16 + atom;
            Acc dot = {};
#pragma unroll
            for (int s = 0; s < GqaWidth / 32; ++s) {
                const U4 key = *reinterpret_cast<const U4 *>(slot + gqa_shared_offset(token, s * 32 + quarter * 8));
                const U4 a = query[s];
                dot = __builtin_mxc_mma_16x16x16bf16(Pair{int(a[0]), int(a[1])}, Pair{int(key[0]), int(key[1])}, dot);
                dot = __builtin_mxc_mma_16x16x16bf16(Pair{int(a[2]), int(a[3])}, Pair{int(key[2]), int(key[3])}, dot);
            }
            // MMA returns four rows per quarter; the second quarter owns heads 4 and 5.
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int head = quarter * 4 + i;
                if (head < GqaHeads) scores[head * GqaPanel + token] = dot[i] * 0.08838834764831844f;
            }
        }
        __syncthreads();
        if (tid < GqaHeads * GqaPanel) {
            const int head = tid / GqaPanel, token = tid % GqaPanel;
            const float score = scores[head * GqaPanel + token];
            float maximum = score;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1)
                maximum = fmaxf(maximum, __shfl_xor_sync(FULL_MASK, maximum, d, WAVE));
            maximum = fmaxf(maximum, running_max);
            const float probability = __expf(score - maximum);
            float sum = probability;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1)
                sum += __shfl_xor_sync(FULL_MASK, sum, d, WAVE);
            // QK has finished with this K slot. The next panel loads into its own slot.
            slot[head * GqaPanel + token] = fp_to_bf(probability);
            if (token == 0) {
                const float old_scale = __expf(running_max - maximum);
                carry[head] = old_scale;
                denominator = fmaf(denominator, old_scale, sum);
                if (p + 1 == Panels) {
                    if constexpr (Splits == 1) {
                        carry[GqaHeads + head] = 1.0f / denominator;
                    } else {
                        const int state = (group * GqaHeads + head) * Splits + split;
                        float *maxima = workspace + GqaRows * Splits * GqaWidth;
                        maxima[state] = maximum;
                        maxima[GqaRows * Splits + state] = denominator;
                    }
                }
            }
            running_max = maximum;
        }
        __syncthreads();
        const Word *values = slot + GqaPanelWords;
#pragma unroll
        for (int f = 0; f < Fragments; ++f) {
            const int col = (wave * Fragments + f) * 16 + atom;
            Acc pv = {};
#pragma unroll
            for (int s = 0; s < GqaPanel / 16; ++s) {
                const int first = s * 16 + quarter * 4;
                Pair probabilities = {};
                if (atom < GqaHeads) {
                    const Word *row = slot + atom * GqaPanel;
                    probabilities = *reinterpret_cast<const Pair *>(row + first);
                }
                pv = __builtin_mxc_mma_16x16x16bf16(probabilities, gqa_value_fragment(values, first, col), pv);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int head = quarter * 4 + i;
                if (head < GqaHeads) {
                    numerator[f][i] = fmaf(numerator[f][i], carry[head], pv[i]);
                    if (p + 1 == Panels) {
                        const int row = group * GqaHeads + head;
                        if constexpr (Splits == 1)
                            out[row * GqaWidth + col] = fp_to_bf(numerator[f][i] * carry[GqaHeads + head]);
                        else
                            workspace[(row * Splits + split) * GqaWidth + col] = numerator[f][i];
                    }
                }
            }
        }
        if constexpr (Stages == 1) __syncthreads();
    }
}

template<int Splits>
__global__ void op6_gqa_decode_combine(const float *__restrict__ workspace, Word *__restrict__ out) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const int state = row * Splits + lane;
    const float *maxima = workspace + GqaRows * Splits * GqaWidth;
    const float *denominators = maxima + GqaRows * Splits;
    const float local_max = lane < Splits ? maxima[state] : -INFINITY;
    float m = local_max;
#pragma unroll
    for (int d = Splits / 2; d; d >>= 1)
        m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, d, WAVE));
    m = __shfl_sync(FULL_MASK, m, 0, WAVE);
    const float scale = __expf(local_max - m);
    float mass = lane < Splits ? scale * denominators[state] : 0.0f;
#pragma unroll
    for (int d = Splits / 2; d; d >>= 1)
        mass += __shfl_xor_sync(FULL_MASK, mass, d, WAVE);
    const float inv = 1.0f / __shfl_sync(FULL_MASK, mass, 0, WAVE);
    float low = 0.0f, high = 0.0f;
#pragma unroll
    for (int s = 0; s < Splits; ++s) {
        const float weight = __shfl_sync(FULL_MASK, scale, s, WAVE);
        const float *src = workspace + (row * Splits + s) * GqaWidth + lane;
        low = fmaf(weight, src[0], low);
        high = fmaf(weight, src[WAVE], high);
    }
    out[row * GqaWidth + lane] = fp_to_bf(low * inv);
    out[row * GqaWidth + WAVE + lane] = fp_to_bf(high * inv);
}

template<int Splits, int Stages, bool UseBsm>
int launch_gqa(const Word *q, const Word *k, const Word *v, float *workspace, Word *out, mcStream_t stream) {
    constexpr int Shared = Stages * 2 * GqaPanelWords * sizeof(Word) + GqaHeads * (GqaPanel + 2) * sizeof(float);
    op6_gqa_decode_main<Splits, Stages, UseBsm><<<GqaGroups * Splits, GqaThreads, Shared, stream>>>(
        q, k, v, workspace, out);
    if constexpr (Splits > 1) {
        const int rc = int(mcGetLastError());
        if (rc) return rc;
        op6_gqa_decode_combine<Splits><<<GqaRows, WAVE, 0, stream>>>(workspace, out);
    }
    return int(mcGetLastError());
}

int launch_attention(const LaunchPlan &p, const Word *q, const Word *k, const Word *v,
                     float *workspace, Word *out, mcStream_t stream) {
    if (p.split_k == 4 && p.stages == 1 && !p.use_bsm)
        return launch_gqa<4, 1, false>(q, k, v, workspace, out, stream);
    if (p.split_k == 4 && p.stages == 2 && p.use_bsm)
        return launch_gqa<4, 2, true>(q, k, v, workspace, out, stream);
    if (p.split_k == 8 && p.stages == 2 && p.use_bsm)
        return launch_gqa<8, 2, true>(q, k, v, workspace, out, stream);
    if (p.split_k == 1 && p.stages == 2 && p.use_bsm)
        return launch_gqa<1, 2, true>(q, k, v, workspace, out, stream);
    return -60;
}

} // namespace ex_dag_r5
