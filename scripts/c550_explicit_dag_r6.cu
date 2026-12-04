#include <mc_runtime.h>
#include <common/maca_bfloat16.h>
#include <cmath>
#include <cstdint>

namespace ex_dag_r6 {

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
__device__ inline FloatValues<Packet<Word, Bytes>::Count>
scaled_residual(const Word *x, const Word *res, const Word *scale) {
    const auto input = read_packet<Word, Bytes, Reload>(x);
    const auto residual = read_packet<Word, Bytes, Reload>(res);
    const auto post = read_packet<Word, Bytes, Reload>(scale);
    FloatValues<Packet<Word, Bytes>::Count> h;
#pragma unroll
    for (int i = 0; i < input.Count; ++i)
        h.elem[i] = fmaf(bf_to_fp(post.elem[i]), bf_to_fp(input.elem[i]), bf_to_fp(residual.elem[i]));
    return h;
}

template<int Bytes, int Cols, int Threads, bool Reload>
__global__ void op1_scaled_res_rmsnorm(const Word *__restrict__ x, const Word *__restrict__ residual,
                                       const Word *__restrict__ scale, const Word *__restrict__ gamma,
                                       Word *__restrict__ out) {
    using Vec = Packet<Word, Bytes>;
    constexpr int Stride = Threads * Vec::Count, Trips = (Cols + Stride - 1) / Stride;
    const int base = blockIdx.x * Cols;
    FloatValues<Vec::Count> saved[Reload ? 1 : Trips];
    float sq = 0.0f;
#pragma unroll
    for (int p = 0; p < Trips; ++p) {
        const int col = p * Stride + threadIdx.x * Vec::Count;
        if (col < Cols) {
            const auto h = scaled_residual<Bytes>(x + base + col, residual + base + col, scale + col);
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
            if constexpr (Reload)
                h = scaled_residual<Bytes, true>(x + base + col, residual + base + col, scale + col);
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

// Merge two sums of exponentials, each expressed relative to its own maximum.
__device__ inline float2 merge_mass(float2 a, float2 b) {
    const float scale = __expf(-fabsf(a.x - b.x));
    const bool raise = a.x < b.x;
    return float2{fmaxf(a.x, b.x), fmaf(raise ? a.y : b.y, scale, raise ? b.y : a.y)};
}

template<int Bytes, int Cols, int Threads, bool Reload>
__global__ void op2_temp_online_logsoftmax(const Word *__restrict__ logits, Word *__restrict__ out) {
    constexpr float InvTemp = 1.42857143f;
    using Vec = Packet<Word, Bytes>;
    constexpr int Stride = Threads * Vec::Count, Trips = (Cols + Stride - 1) / Stride;
    const int base = blockIdx.x * Cols, lane = threadIdx.x % WAVE, wave = threadIdx.x / WAVE;
    FloatValues<Vec::Count> saved[Reload ? 1 : Trips];
    float2 stats{-INFINITY, 0.0f};
#pragma unroll
    for (int p = 0; p < Trips; ++p) {
        const int col = p * Stride + threadIdx.x * Vec::Count;
        if (col < Cols) {
            const auto packet = read_packet<Word, Bytes>(logits + base + col);
#pragma unroll
            for (int i = 0; i < Vec::Count; ++i) {
                const float z = bf_to_fp(packet.elem[i]) * InvTemp;
                if constexpr (!Reload) saved[p].elem[i] = z;
                stats = merge_mass(stats, float2{z, 1.0f});
            }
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
    stats = merge_mass(partial[0], partial[1]);
    if constexpr (Threads == 4 * WAVE)
        stats = merge_mass(stats, merge_mass(partial[2], partial[3]));
    const float lse = stats.x + logf(stats.y);
#pragma unroll
    for (int p = 0; p < Trips; ++p) {
        const int col = p * Stride + threadIdx.x * Vec::Count;
        if (col < Cols) {
            Vec reread, result;
            if constexpr (Reload) reread = read_packet<Word, Bytes, true>(logits + base + col);
#pragma unroll
            for (int i = 0; i < Vec::Count; ++i) {
                float z;
                if constexpr (Reload) z = bf_to_fp(reread.elem[i]) * InvTemp;
                else z = saved[p].elem[i];
                result.elem[i] = fp_to_bf(z - lse);
            }
            write_packet(out + base + col, result);
        }
    }
}

__device__ inline float gelu_tanh(float x) {
    const float arg = 0.7978845608f * fmaf(0.044715f * x, x * x, x);
    const float t = fmaf(-2.0f, __builtin_mxc_rcpf(1.0f + __expf(2.0f * arg)), 1.0f);
    return (0.5f * x) * (1.0f + t);
}

template<int Bytes, int Threads, int Frames, int Cols, int FramesPerCta, int ColsPerCta>
__global__ void op3_video_dit_gate_gelu_res(const Half *__restrict__ x, const Half *__restrict__ residual,
                                            const Half *__restrict__ bias_gate, Half *__restrict__ out) {
    constexpr int ColTiles = Cols / ColsPerCta, TilesPerBatch = (Frames / FramesPerCta) * ColTiles;
    const int batch = blockIdx.x / TilesPerBatch;
    const int first_frame = (blockIdx.x % TilesPerBatch) / ColTiles * FramesPerCta;
    const int first_col = (blockIdx.x % ColTiles) * ColsPerCta;
    using Vec = Packet<Half, Bytes>;
    for (int off = threadIdx.x * Vec::Count; off < ColsPerCta; off += Threads * Vec::Count) {
        const int col = first_col + off;
        const Half *bias_col = bias_gate + batch * 2 * Cols + col;
        const auto b = read_packet<Half, Bytes>(bias_col);
        const auto g = read_packet<Half, Bytes>(bias_col + Cols);
        FloatValues<Vec::Count> bias, gate;
#pragma unroll
        for (int i = 0; i < Vec::Count; ++i) {
            bias.elem[i] = float(b.elem[i]);
            gate.elem[i] = float(g.elem[i]);
        }
#pragma unroll 1
        for (int t = 0; t < FramesPerCta; ++t) {
            const int pos = (batch * Frames + first_frame + t) * Cols + col;
            const auto input = read_packet<Half, Bytes>(x + pos);
            const auto res = read_packet<Half, Bytes>(residual + pos);
            Vec result;
#pragma unroll
            for (int i = 0; i < Vec::Count; ++i) {
                const float h = gelu_tanh(float(input.elem[i]) + bias.elem[i]);
                result.elem[i] = Half(fmaf(gate.elem[i], h, float(res.elem[i])));
            }
            write_packet(out + pos, result);
        }
    }
}

enum BagPass { GatherAndNormalize, GatherOnly, NormalizeOnly };

template<int Bytes, int Dim, int Bag, int Threads, BagPass Pass>
__global__ void op4_bag_silu_rmsnorm(const Word *__restrict__ table, const int *__restrict__ indices,
                                     const Word *__restrict__ gamma, float *__restrict__ workspace,
                                     Word *__restrict__ out) {
    using Vec = Packet<Word, Bytes>;
    using FVec = Packet<float, Bytes>;
    constexpr int Stride = Threads * Vec::Count, Trips = (Dim + Stride - 1) / Stride;
    const int base = blockIdx.x * Dim;
    FloatValues<Vec::Count> saved[Trips];
    float sq = 0.0f;
#pragma unroll
    for (int p = 0; p < Trips; ++p) {
        const int col = p * Stride + threadIdx.x * Vec::Count;
        if (col < Dim) {
            FloatValues<Vec::Count> h{};
            if constexpr (Pass == NormalizeOnly) {
#pragma unroll
                for (int off = 0; off < Vec::Count; off += FVec::Count) {
                    const auto packet = read_packet<float, Bytes>(workspace + base + col + off);
#pragma unroll
                    for (int i = 0; i < FVec::Count; ++i) h.elem[off + i] = packet.elem[i];
                }
            } else {
#pragma unroll 2
                for (int l = 0; l < Bag; ++l) {
                    const int index = indices[blockIdx.x * Bag + l];
                    const auto row = read_packet<Word, Bytes>(table + index * Dim + col);
#pragma unroll
                    for (int i = 0; i < Vec::Count; ++i) h.elem[i] += bf_to_fp(row.elem[i]);
                }
#pragma unroll
                for (int i = 0; i < Vec::Count; ++i) h.elem[i] = silu(h.elem[i]);
            }
            if constexpr (Pass == GatherOnly) {
#pragma unroll
                for (int off = 0; off < Vec::Count; off += FVec::Count) {
                    FVec packet;
#pragma unroll
                    for (int i = 0; i < FVec::Count; ++i) packet.elem[i] = h.elem[off + i];
                    write_packet(workspace + base + col + off, packet);
                }
            } else {
                saved[p] = h;
#pragma unroll
                for (int i = 0; i < Vec::Count; ++i) sq = fmaf(h.elem[i], h.elem[i], sq);
            }
        }
    }
    if constexpr (Pass != GatherOnly) {
        // All 64 lanes reduce, including lanes without a packet in the last trip.
        const float inv = rsqrtf(segment_sum<WAVE>(sq) / Dim + 1.0e-6f);
#pragma unroll
        for (int p = 0; p < Trips; ++p) {
            const int col = p * Stride + threadIdx.x * Vec::Count;
            if (col < Dim) {
                const auto g = read_packet<Word, Bytes>(gamma + col);
                Vec result;
#pragma unroll
                for (int i = 0; i < Vec::Count; ++i)
                    result.elem[i] = fp_to_bf((saved[p].elem[i] * inv) * bf_to_fp(g.elem[i]));
                write_packet(out + base + col, result);
            }
        }
    }
}

template<int Bytes, int Threads, int Experts, int Cols, int ColsPerCta>
__global__ void op5_moe_swiglu_combine(const Word *__restrict__ gate, const Word *__restrict__ up,
                                       const float *__restrict__ weights, Word *__restrict__ out) {
    using Vec = Packet<Word, Bytes>;
    constexpr int ColTiles = Cols / ColsPerCta;
    const int token = blockIdx.x / ColTiles, start = (blockIdx.x % ColTiles) * ColsPerCta;
    using WeightVec = Packet<float, 16>;
    WeightVec router[Experts / WeightVec::Count];
#pragma unroll
    for (int w = 0; w < Experts / WeightVec::Count; ++w)
        router[w] = read_packet<float, 16>(weights + token * Experts + w * WeightVec::Count);
    for (int off = threadIdx.x * Vec::Count; off < ColsPerCta; off += Threads * Vec::Count) {
        const int col = start + off;
        FloatValues<Vec::Count> acc{};
#pragma unroll 2
        for (int e = 0; e < Experts; ++e) {
            const int pos = (token * Experts + e) * Cols + col;
            const auto g = read_packet<Word, Bytes>(gate + pos);
            const auto u = read_packet<Word, Bytes>(up + pos);
            const float weight = router[e / WeightVec::Count].elem[e % WeightVec::Count];
#pragma unroll
            for (int i = 0; i < Vec::Count; ++i)
                acc.elem[i] = fmaf(silu(bf_to_fp(g.elem[i])) * bf_to_fp(u.elem[i]), weight, acc.elem[i]);
        }
        Vec result;
#pragma unroll
        for (int i = 0; i < Vec::Count; ++i) result.elem[i] = fp_to_bf(acc.elem[i]);
        write_packet(out + token * Cols + col, result);
    }
}

template<int Bytes, int Threads, int FramesPerCta, int ColsPerCta>
int launch_dit_tile(const Half *x, const Half *res, const Half *bias_gate, Half *out, mcStream_t stream) {
    constexpr int Batch = 16, Frames = 24, Cols = 2048;
    constexpr int Grid = Batch * (Frames / FramesPerCta) * (Cols / ColsPerCta);
    op3_video_dit_gate_gelu_res<Bytes, Threads, Frames, Cols, FramesPerCta, ColsPerCta>
        <<<Grid, Threads, 0, stream>>>(x, res, bias_gate, out);
    return int(mcGetLastError());
}

template<int Bytes, int Threads, int FramesPerCta>
int launch_dit_cols(const LaunchPlan &p, const Half *x, const Half *res, const Half *bias_gate,
                    Half *out, mcStream_t stream) {
    switch (p.tile_k) {
    case 256:  return launch_dit_tile<Bytes, Threads, FramesPerCta,  256>(x, res, bias_gate, out, stream);
    case 512:  return launch_dit_tile<Bytes, Threads, FramesPerCta,  512>(x, res, bias_gate, out, stream);
    case 2048: return launch_dit_tile<Bytes, Threads, FramesPerCta, 2048>(x, res, bias_gate, out, stream);
    default: return -30;
    }
}

template<int Bytes, int Threads>
int launch_dit(const LaunchPlan &p, const Half *x, const Half *res, const Half *bias_gate,
               Half *out, mcStream_t stream) {
    switch (p.tile_n) {
    case 1:  return launch_dit_cols<Bytes, Threads,  1>(p, x, res, bias_gate, out, stream);
    case 4:  return launch_dit_cols<Bytes, Threads,  4>(p, x, res, bias_gate, out, stream);
    case 24: return launch_dit_cols<Bytes, Threads, 24>(p, x, res, bias_gate, out, stream);
    default: return -30;
    }
}

template<int Bytes, int Threads, int ColsPerCta>
int launch_moe_tile(const Word *gate, const Word *up, const float *weights, Word *out, mcStream_t stream) {
    constexpr int Tokens = 512, Experts = 8, Cols = 1024, Grid = Tokens * (Cols / ColsPerCta);
    op5_moe_swiglu_combine<Bytes, Threads, Experts, Cols, ColsPerCta>
        <<<Grid, Threads, 0, stream>>>(gate, up, weights, out);
    return int(mcGetLastError());
}

template<int Bytes, int Threads>
int launch_moe(const LaunchPlan &p, const Word *gate, const Word *up, const float *weights,
               Word *out, mcStream_t stream) {
    switch (p.tile_n) {
    case 256:  return launch_moe_tile<Bytes, Threads,  256>(gate, up, weights, out, stream);
    case 512:  return launch_moe_tile<Bytes, Threads,  512>(gate, up, weights, out, stream);
    case 1024: return launch_moe_tile<Bytes, Threads, 1024>(gate, up, weights, out, stream);
    default: return -50;
    }
}

template<int Bytes, int Threads, bool Reload>
int launch_row(int op, const Word *x, const Word *res, const Word *scale,
               const Word *gamma, Word *out, mcStream_t stream) {
    if (op == 1)
        op1_scaled_res_rmsnorm<Bytes, 3072, Threads, Reload><<<640, Threads, 0, stream>>>(x, res, scale, gamma, out);
    else
        op2_temp_online_logsoftmax<Bytes, 3584, Threads, Reload><<<512, Threads, 0, stream>>>(x, out);
    return int(mcGetLastError());
}

template<int Bytes, int Threads>
int launch_row(int op, int residence, const Word *x, const Word *res, const Word *scale,
               const Word *gamma, Word *out, mcStream_t stream) {
    if (residence == Retain) return launch_row<Bytes, Threads, false>(op, x, res, scale, gamma, out, stream);
    if (residence == Reread) return launch_row<Bytes, Threads, true>(op, x, res, scale, gamma, out, stream);
    return -10;
}

template<int Bytes>
int launch_bag(const LaunchPlan &p, const Word *table, const int *ids, const Word *gamma,
               float *workspace, Word *out, mcStream_t stream) {
    constexpr int Queries = 896, Dim = 192, Bag = 16, Threads = 64;
    if (p.residence == Retain) {
        op4_bag_silu_rmsnorm<Bytes, Dim, Bag, Threads, GatherAndNormalize><<<Queries, Threads, 0, stream>>>(
            table, ids, gamma, workspace, out);
    } else if (p.residence == Materialize) {
        op4_bag_silu_rmsnorm<Bytes, Dim, Bag, Threads, GatherOnly><<<Queries, Threads, 0, stream>>>(
            table, ids, gamma, workspace, out);
        const int rc = int(mcGetLastError());
        if (rc) return rc;
        op4_bag_silu_rmsnorm<Bytes, Dim, Bag, Threads, NormalizeOnly><<<Queries, Threads, 0, stream>>>(
            table, ids, gamma, workspace, out);
    } else return -40;
    return int(mcGetLastError());
}

template<int Bytes>
int launch_simt(int op, const LaunchPlan &p, const void *a, const void *b, const void *c,
                const void *d, float *workspace, void *out, mcStream_t stream) {
    const auto *wa = static_cast<const Word *>(a), *wb = static_cast<const Word *>(b);
    const auto *wc = static_cast<const Word *>(c), *wd = static_cast<const Word *>(d);
    auto *wo = static_cast<Word *>(out);
    if constexpr (Bytes >= 4) {
        if (op == 1 || op == 2) {
            if (p.threads == 128) return launch_row<Bytes, 128>(op, p.residence, wa, wb, wc, wd, wo, stream);
            if (p.threads == 256) return launch_row<Bytes, 256>(op, p.residence, wa, wb, wc, wd, wo, stream);
            return -10;
        }
        if (op == 4 && p.threads == 64)
            return launch_bag<Bytes>(p, wa, static_cast<const int *>(b), wc, workspace, wo, stream);
    }
    if (op == 3) {
        const auto *x = static_cast<const Half *>(a), *res = static_cast<const Half *>(b);
        const auto *bias_gate = static_cast<const Half *>(c);
        auto *y = static_cast<Half *>(out);
        if (p.threads == 128) return launch_dit<Bytes, 128>(p, x, res, bias_gate, y, stream);
        if (p.threads == 256) return launch_dit<Bytes, 256>(p, x, res, bias_gate, y, stream);
        return -30;
    }
    if (op == 5) {
        const auto *weights = static_cast<const float *>(c);
        if (p.threads == 64)  return launch_moe<Bytes,  64>(p, wa, wb, weights, wo, stream);
        if (p.threads == 128) return launch_moe<Bytes, 128>(p, wa, wb, weights, wo, stream);
        if (p.threads == 256) return launch_moe<Bytes, 256>(p, wa, wb, weights, wo, stream);
        return -50;
    }
    return -1;
}

} // namespace ex_dag_r6

extern "C" int ex_r6_launch(int op, const ex_dag_r6::LaunchPlan *plan, const void *a, const void *b,
                            const void *c, const void *d, const void *, void *workspace, void *out,
                            void *stream_raw) {
    using namespace ex_dag_r6;
    auto stream = static_cast<mcStream_t>(stream_raw);
    auto *ws = static_cast<float *>(workspace);
    if (op == 6)
        return launch_attention(*plan, static_cast<const Word *>(a), static_cast<const Word *>(b),
                                static_cast<const Word *>(c), ws, static_cast<Word *>(out), stream);
    switch (plan->vec_bytes) {
    case 2:  return launch_simt< 2>(op, *plan, a, b, c, d, ws, out, stream);
    case 4:  return launch_simt< 4>(op, *plan, a, b, c, d, ws, out, stream);
    case 16: return launch_simt<16>(op, *plan, a, b, c, d, ws, out, stream);
    default: return -1;
    }
}

namespace ex_dag_r6 {

template<int Groups_, int Heads_, int Length_, int Width_, int Panel_, int Threads_>
struct GqaShape {
    static constexpr int Groups = Groups_, Heads = Heads_, Length = Length_;
    static constexpr int Width = Width_, Panel = Panel_, Threads = Threads_;
    static constexpr int PanelWords = Panel * Width, Rows = Groups * Heads;
};

// A CTA owns the five consecutive query heads sharing one KV group.
using Gqa = GqaShape<20, 5, 3584, 128, 32, 256>;

template<typename G>
__device__ inline int gqa_shared_offset(int token, int col) {
    return token * G::Width + ((col / 8) ^ (token % (G::Width / 8))) * 8 + col % 8;
}

template<typename G, bool UseBsm>
__device__ inline void load_gqa_panel(const Word *src, Word *slot) {
    constexpr int RowVectors = G::Width / 8;
#pragma unroll
    for (int pass = 0; pass < G::PanelWords / (8 * G::Threads); ++pass) {
        const int vector = threadIdx.x + pass * G::Threads;
        const int token = vector / RowVectors;
        const int source_vector = (vector % RowVectors) ^ (token % RowVectors);
        const Word *from = src + token * G::Width + source_vector * 8;
        if constexpr (UseBsm) {
            __builtin_mxc_ldg_b128_bsm(slot + vector * 8, const_cast<Word *>(from),
                                       0, -1, true, true, false, true);
        } else {
            const U4 payload = *reinterpret_cast<const U4 *>(from);
            *reinterpret_cast<U4 *>(slot + vector * 8) = payload;
        }
    }
}

template<typename G>
__device__ inline Pair gqa_value_fragment(const Word *values, int token, int col) {
    const unsigned v0 = values[gqa_shared_offset<G>(token, col)];
    const unsigned v1 = values[gqa_shared_offset<G>(token + 1, col)];
    const unsigned v2 = values[gqa_shared_offset<G>(token + 2, col)];
    const unsigned v3 = values[gqa_shared_offset<G>(token + 3, col)];
    return Pair{int(v0 | (v1 << 16)), int(v2 | (v3 << 16))};
}

template<typename G, int Splits, int Stages, bool UseBsm>
__global__ void op6_gqa_decode_main(const Word *__restrict__ q, const Word *__restrict__ k,
                                    const Word *__restrict__ v, float *__restrict__ workspace,
                                    Word *__restrict__ out) {
    constexpr int Panels = G::Length / (Splits * G::Panel);
    constexpr int Fragments = G::Width / (16 * (G::Threads / WAVE));
    const int tid = threadIdx.x, wave = tid / WAVE, lane = tid % WAVE;
    const int atom = lane % 16, quarter = lane / 16;
    const int group = blockIdx.x / Splits, split = blockIdx.x % Splits;
    const int kv_base = (group * G::Length + split * Panels * G::Panel) * G::Width;
    k += kv_base;
    v += kv_base;
    extern __shared__ __align__(16) unsigned char gqa_storage[];
    auto *ring = reinterpret_cast<Word *>(gqa_storage);
    auto *scores = reinterpret_cast<float *>(ring + Stages * 2 * G::PanelWords);
    float *carry = scores + G::Heads * G::Panel;
    auto load = [&](int panel, Word *slot) {
        load_gqa_panel<G, UseBsm>(k + panel * G::PanelWords, slot);
        load_gqa_panel<G, UseBsm>(v + panel * G::PanelWords, slot + G::PanelWords);
    };
    if constexpr (Stages == 2) load(0, ring);
    U4 query[G::Width / 32] = {};
    if (wave < G::Panel / 16 && atom < G::Heads) {
        const Word *query_row = q + (group * G::Heads + atom) * G::Width;
#pragma unroll
        for (int s = 0; s < G::Width / 32; ++s)
            query[s] = *reinterpret_cast<const U4 *>(query_row + s * 32 + quarter * 8);
    }
    Acc numerator[Fragments] = {};
    float running_max = -INFINITY, denominator = 0.0f;
#pragma unroll 1
    for (int p = 0; p < Panels; ++p) {
        Word *slot = ring + (p % Stages) * 2 * G::PanelWords;
        if constexpr (Stages == 1) load(p, slot);
        if constexpr (UseBsm) __builtin_mxc_arrive(64);
        __syncthreads();
        if constexpr (Stages == 2) {
            if (p + 1 < Panels) load(p + 1, ring + ((p + 1) % Stages) * 2 * G::PanelWords);
        }
        if (wave < G::Panel / 16) {
            const int token = wave * 16 + atom;
            Acc dot = {};
#pragma unroll
            for (int s = 0; s < G::Width / 32; ++s) {
                const U4 key = *reinterpret_cast<const U4 *>(slot + gqa_shared_offset<G>(token, s * 32 + quarter * 8));
                const U4 a = query[s];
                dot = __builtin_mxc_mma_16x16x16bf16(Pair{int(a[0]), int(a[1])}, Pair{int(key[0]), int(key[1])}, dot);
                dot = __builtin_mxc_mma_16x16x16bf16(Pair{int(a[2]), int(a[3])}, Pair{int(key[2]), int(key[3])}, dot);
            }
            // MMA returns four rows per quarter; the second quarter owns head 4.
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int head = quarter * 4 + i;
                if (head < G::Heads) scores[head * G::Panel + token] = dot[i] * rsqrtf(float(G::Width));
            }
        }
        __syncthreads();
        // Two 32-token heads share each wave. The last wave pads its second head
        // so the full-mask shuffles execute in all 64 lanes.
        if (wave < (G::Heads * G::Panel + WAVE - 1) / WAVE) {
            const int head = tid / G::Panel, token = tid % G::Panel;
            const float score = head < G::Heads ? scores[head * G::Panel + token] : 0.0f;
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
            if (head < G::Heads) slot[head * G::Panel + token] = fp_to_bf(probability);
            if (token == 0 && head < G::Heads) {
                const float old_scale = __expf(running_max - maximum);
                carry[head] = old_scale;
                denominator = fmaf(denominator, old_scale, sum);
                if (p + 1 == Panels) {
                    if constexpr (Splits == 1) {
                        carry[G::Heads + head] = 1.0f / denominator;
                    } else {
                        const int state = (group * G::Heads + head) * Splits + split;
                        float *maxima = workspace + G::Rows * Splits * G::Width;
                        maxima[state] = maximum;
                        maxima[G::Rows * Splits + state] = denominator;
                    }
                }
            }
            running_max = maximum;
        }
        __syncthreads();
        const Word *values = slot + G::PanelWords;
#pragma unroll
        for (int f = 0; f < Fragments; ++f) {
            const int col = (wave * Fragments + f) * 16 + atom;
            Acc pv = {};
#pragma unroll
            for (int s = 0; s < G::Panel / 16; ++s) {
                const int first = s * 16 + quarter * 4;
                Pair probabilities = {};
                if (atom < G::Heads) {
                    const Word *row = slot + atom * G::Panel;
                    probabilities = *reinterpret_cast<const Pair *>(row + first);
                }
                pv = __builtin_mxc_mma_16x16x16bf16(probabilities, gqa_value_fragment<G>(values, first, col), pv);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int head = quarter * 4 + i;
                if (head < G::Heads) {
                    numerator[f][i] = fmaf(numerator[f][i], carry[head], pv[i]);
                    if (p + 1 == Panels) {
                        const int row = group * G::Heads + head;
                        if constexpr (Splits == 1)
                            out[row * G::Width + col] = fp_to_bf(numerator[f][i] * carry[G::Heads + head]);
                        else
                            workspace[(row * Splits + split) * G::Width + col] = numerator[f][i];
                    }
                }
            }
        }
        if constexpr (Stages == 1) __syncthreads();
    }
}

template<typename G, int Splits>
__global__ void op6_gqa_decode_combine(const float *__restrict__ workspace, Word *__restrict__ out) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const int state = row * Splits + lane;
    const float *maxima = workspace + G::Rows * Splits * G::Width;
    const float *denominators = maxima + G::Rows * Splits;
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
        const float *src = workspace + (row * Splits + s) * G::Width + lane;
        low = fmaf(weight, src[0], low);
        high = fmaf(weight, src[WAVE], high);
    }
    out[row * G::Width + lane] = fp_to_bf(low * inv);
    out[row * G::Width + WAVE + lane] = fp_to_bf(high * inv);
}

template<typename G, int Splits, int Stages, bool UseBsm>
int launch_gqa(const Word *q, const Word *k, const Word *v, float *workspace, Word *out, mcStream_t stream) {
    constexpr int Shared = Stages * 2 * G::PanelWords * sizeof(Word) + G::Heads * (G::Panel + 2) * sizeof(float);
    op6_gqa_decode_main<G, Splits, Stages, UseBsm><<<G::Groups * Splits, G::Threads, Shared, stream>>>(
        q, k, v, workspace, out);
    if constexpr (Splits > 1) {
        const int rc = int(mcGetLastError());
        if (rc) return rc;
        op6_gqa_decode_combine<G, Splits><<<G::Rows, WAVE, 0, stream>>>(workspace, out);
    }
    return int(mcGetLastError());
}

int launch_attention(const LaunchPlan &p, const Word *q, const Word *k, const Word *v,
                     float *workspace, Word *out, mcStream_t stream) {
    if (p.split_k == 4 && p.stages == 1 && !p.use_bsm)
        return launch_gqa<Gqa, 4, 1, false>(q, k, v, workspace, out, stream);
    if (p.split_k == 4 && p.stages == 2 && p.use_bsm)
        return launch_gqa<Gqa, 4, 2, true>(q, k, v, workspace, out, stream);
    if (p.split_k == 8 && p.stages == 2 && p.use_bsm)
        return launch_gqa<Gqa, 8, 2, true>(q, k, v, workspace, out, stream);
    if (p.split_k == 1 && p.stages == 2 && p.use_bsm)
        return launch_gqa<Gqa, 1, 2, true>(q, k, v, workspace, out, stream);
    return -60;
}

} // namespace ex_dag_r6
