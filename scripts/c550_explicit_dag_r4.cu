#include <mc_runtime.h>
#include <common/maca_bfloat16.h>
#include <cmath>
#include <cstdint>

namespace ex_dag_r4 {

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

template<int Threads, bool WithMean>
__device__ inline float2 block_moments(float sum, float sq, float2 *partial) {
    if constexpr (WithMean) sum = segment_sum<WAVE>(sum);
    sq = segment_sum<WAVE>(sq);
    if constexpr (Threads > WAVE) {
        if (threadIdx.x % WAVE == 0) partial[threadIdx.x / WAVE] = float2{sum, sq};
        __syncthreads();
        sum = sq = 0.0f;
#pragma unroll
        for (int w = 0; w < Threads / WAVE; ++w) {
            if constexpr (WithMean) sum += partial[w].x;
            sq += partial[w].y;
        }
    }
    return float2{sum, sq};
}

// Compile-time HeadsPerCta eliminates software integer division; wave shuffle
// swaps [0..63] and [64..127] in registers for 16B/4B packets without double loads.
template<int Bytes, int Threads, int HeadsPerCta>
__global__ void strided_rope_kv_write(const Word *__restrict__ k, const Word *__restrict__ cosine,
                                     const Word *__restrict__ sine, Word *__restrict__ out) {
    using Vec = Packet<Word, Bytes>;
    constexpr int GroupsPerToken = 8 / HeadsPerCta;
    const int token = blockIdx.x / GroupsPerToken;
    const int first_head = (blockIdx.x % GroupsPerToken) * HeadsPerCta;

    if constexpr (Bytes == 16 || Bytes == 4) {
        constexpr int PacketsPerHead = 128 / Vec::Count; // 16 for 16B, 64 for 4B
        constexpr int ShflMask = PacketsPerHead / 2;     // 8 for 16B, 32 for 4B
        constexpr int TotalPackets = HeadsPerCta * PacketsPerHead;
#pragma unroll
        for (int idx = threadIdx.x; idx < TotalPackets; idx += Threads) {
            const int head = first_head + idx / PacketsPerHead;
            const int pkt = idx % PacketsPerHead;
            const int col = pkt * Vec::Count;
            const int off_in = token * 4608 + head * 128 + col;
            const int off_out = (token * 8 + head) * 128 + col;
            const int trig = token * 128 + col;
            const Vec kv = read_packet<Word, Bytes>(k + off_in);
            const Vec cv = read_packet<Word, Bytes>(cosine + trig);
            const Vec sv = read_packet<Word, Bytes>(sine + trig);
            const float sign = (pkt < ShflMask) ? -1.0f : 1.0f;
            Vec res;
#pragma unroll
            for (int i = 0; i < Vec::Count; ++i) {
                const float self_v = bf_to_fp(kv.elem[i]);
                const float mate_v = __shfl_xor_sync(FULL_MASK, self_v, ShflMask, WAVE);
                res.elem[i] = fp_to_bf(fmaf(sign * mate_v, bf_to_fp(sv.elem[i]), self_v * bf_to_fp(cv.elem[i])));
            }
            write_packet(out + off_out, res);
        }
    } else {
        constexpr int HalfPerHead = 64;
        constexpr int TotalPairs = HeadsPerCta * HalfPerHead;
#pragma unroll
        for (int idx = threadIdx.x; idx < TotalPairs; idx += Threads) {
            const int head = first_head + idx / HalfPerHead;
            const int col = idx % HalfPerHead;
            const int base_in = token * 4608 + head * 128 + col;
            const int base_out = (token * 8 + head) * 128 + col;
            const int trig = token * 128 + col;
            const float k0 = bf_to_fp(k[base_in]);
            const float k1 = bf_to_fp(k[base_in + 64]);
            out[base_out] = fp_to_bf(fmaf(-k1, bf_to_fp(sine[trig]), k0 * bf_to_fp(cosine[trig])));
            out[base_out + 64] = fp_to_bf(fmaf(k0, bf_to_fp(sine[trig + 64]), k1 * bf_to_fp(cosine[trig + 64])));
        }
    }
}

template<int Count> struct FloatValues { float elem[Count]; };

template<int Bytes>
__device__ inline FloatValues<Packet<Half, Bytes>::Count> unpack_floats(Packet<Half, Bytes> packet) {
    FloatValues<Packet<Half, Bytes>::Count> values;
#pragma unroll
    for (int i = 0; i < packet.Count; ++i) values.elem[i] = float(packet.elem[i]);
    return values;
}

template<int Bytes>
__device__ inline void groupnorm_apply(FloatValues<Packet<Half, Bytes>::Count> x, float mean, float inv,
                                      const Half *gamma, const Half *beta, Half *out) {
    const auto g = read_packet<Half, Bytes>(gamma);
    const auto b = read_packet<Half, Bytes>(beta);
    Packet<Half, Bytes> result;
#pragma unroll
    for (int i = 0; i < result.Count; ++i) {
        const float norm = (x.elem[i] - mean) * inv;
        result.elem[i] = Half(silu(fmaf(norm, float(g.elem[i]), float(b.elem[i]))));
    }
    write_packet(out, result);
}

template<int Bytes, int Threads, Residence Policy>
__global__ void groupnorm_silu(const Half *__restrict__ x, const Half *__restrict__ gamma,
                              const Half *__restrict__ beta, float2 *__restrict__ stats,
                              Half *__restrict__ out) {
    constexpr int Cols = 2048;
    using Vec = Packet<Half, Bytes>;
    constexpr int Trips = Cols / (Threads * Vec::Count);
    static_assert(Trips * Threads * Vec::Count == Cols, "whole vectors per group");
    const int base = blockIdx.x * Cols;
    __shared__ float2 partial[Threads / WAVE];
    FloatValues<Vec::Count> saved[Policy == Retain ? Trips : 1];
    float sum = 0.0f, sq = 0.0f;
#pragma unroll
    for (int pass = 0; pass < Trips; ++pass) {
        const int col = (threadIdx.x + pass * Threads) * Vec::Count;
        const auto vals = unpack_floats(read_packet<Half, Bytes>(x + base + col));
        if constexpr (Policy == Retain) saved[pass] = vals;
#pragma unroll
        for (int i = 0; i < Vec::Count; ++i) {
            const float v = vals.elem[i];
            sum += v;
            sq = fmaf(v, v, sq);
        }
    }
    const float2 totals = block_moments<Threads, true>(sum, sq, partial);
    const float mean = totals.x / Cols;
    const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, totals.y / Cols), 0.0f) + 1.0e-5f);
    if constexpr (Policy == Materialize) {
        if (threadIdx.x == 0) stats[blockIdx.x] = float2{mean, inv};
    } else {
#pragma unroll
        for (int pass = 0; pass < Trips; ++pass) {
            const int col = (threadIdx.x + pass * Threads) * Vec::Count;
            FloatValues<Vec::Count> vals;
            if constexpr (Policy == Retain) vals = saved[pass];
            else vals = unpack_floats(read_packet<Half, Bytes, true>(x + base + col));
            groupnorm_apply<Bytes>(vals, mean, inv, gamma + col, beta + col, out + base + col);
        }
    }
}

template<int Bytes>
__global__ void groupnorm_from_stats(const Half *__restrict__ x, const Half *__restrict__ gamma,
                                    const Half *__restrict__ beta, const float2 *__restrict__ stats,
                                    Half *__restrict__ out) {
    using Vec = Packet<Half, Bytes>;
    constexpr int Cols = 2048, Packets = 1024 * Cols / Vec::Count;
    const int packets_per_cta = (Packets + gridDim.x - 1) / gridDim.x;
    const int first = blockIdx.x * packets_per_cta;
    for (int v = threadIdx.x; v < packets_per_cta && first + v < Packets; v += blockDim.x) {
        const int offset = (first + v) * Vec::Count;
        const int col = offset % Cols;
        const float2 row = stats[offset / Cols];
        const auto vals = unpack_floats(read_packet<Half, Bytes>(x + offset));
        groupnorm_apply<Bytes>(vals, row.x, row.y, gamma + col, beta + col, out + offset);
    }
}

template<int Rows, int Threads, int Bytes, bool Reload>
__global__ void multihead_qk_rmsnorm(const Word *__restrict__ x, const Word *__restrict__ gamma,
                                    Word *__restrict__ out) {
    using Vec = Packet<Word, Bytes>;
    constexpr int Packets = 128 / Vec::Count, Team = Threads / Rows;
    constexpr int Lanes = Team < Packets ? Team : Packets;
    constexpr int Trips = Packets / Lanes;
    const int head = threadIdx.x / Team;
    const int lane = threadIdx.x % Team;
    const int base = (blockIdx.x * Rows + head) * 128;
    Vec saved[Reload ? 1 : Trips];
    float sq = 0.0f;
    if (lane < Lanes) {
#pragma unroll
        for (int pass = 0; pass < Trips; ++pass) {
            const int col = (lane + pass * Lanes) * Vec::Count;
            const Vec vals = read_packet<Word, Bytes>(x + base + col);
            if constexpr (!Reload) saved[pass] = vals;
#pragma unroll
            for (int i = 0; i < Vec::Count; ++i) {
                const float v = bf_to_fp(vals.elem[i]);
                sq = fmaf(v, v, sq);
            }
        }
    }
    // At Rows=4, Threads=64, Bytes=16 each contiguous 16-lane segment owns
    // one complete head. The width-64 XOR shuffle uses masks 8,4,2,1.
    sq = segment_sum<(Lanes < WAVE ? Lanes : WAVE)>(sq);
    if constexpr (Lanes > WAVE) {
        __shared__ float partial[Rows][Lanes / WAVE];
        if (lane < Lanes && lane % WAVE == 0) partial[head][lane / WAVE] = sq;
        __syncthreads();
        sq = 0.0f;
#pragma unroll
        for (int w = 0; w < Lanes / WAVE; ++w) sq += partial[head][w];
    }
    if (lane < Lanes) {
        const float inv = rsqrtf(sq / 128.0f + 1.0e-6f);
#pragma unroll
        for (int pass = 0; pass < Trips; ++pass) {
            const int col = (lane + pass * Lanes) * Vec::Count;
            Vec vals, result;
            if constexpr (Reload) vals = read_packet<Word, Bytes, true>(x + base + col);
            else vals = saved[pass];
            const Vec g = read_packet<Word, Bytes>(gamma + col);
#pragma unroll
            for (int i = 0; i < Vec::Count; ++i)
                result.elem[i] = fp_to_bf((bf_to_fp(vals.elem[i]) * inv) * bf_to_fp(g.elem[i]));
            write_packet(out + base + col, result);
        }
    }
}

enum BagPass { GatherAndNormalize, GatherOnly, NormalizeOnly };

template<int Bytes, int Threads, BagPass Pass>
__global__ void bag_mean_rmsnorm(const Word *__restrict__ table, const int *__restrict__ indices,
                                const Word *__restrict__ gamma, float *__restrict__ workspace,
                                Word *__restrict__ out) {
    constexpr int Dim = 256, Bag = 16;
    using Vec = Packet<Word, Bytes>;
    using FVec = Packet<float, Bytes>;
    constexpr int Vectors = Dim / Vec::Count, Trips = (Vectors + Threads - 1) / Threads;
    const int base = blockIdx.x * Dim;
    float sq = 0.0f;
    FloatValues<Vec::Count> pooled[Trips];
#pragma unroll
    for (int pass = 0; pass < Trips; ++pass) {
        const int col = (threadIdx.x + pass * Threads) * Vec::Count;
        if (col < Dim) {
            FloatValues<Vec::Count> mean{};
            if constexpr (Pass == NormalizeOnly) {
                // A BF16 input packet occupies two same-width FP32 packets.
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const FVec part = read_packet<float, Bytes>(workspace + base + col + half * FVec::Count);
#pragma unroll
                    for (int i = 0; i < FVec::Count; ++i) mean.elem[half * FVec::Count + i] = part.elem[i];
                }
            } else {
#pragma unroll 4
                for (int l = 0; l < Bag; ++l) {
                    const int index = indices[blockIdx.x * Bag + l];
                    const Vec row = read_packet<Word, Bytes>(table + index * Dim + col);
#pragma unroll
                    for (int i = 0; i < Vec::Count; ++i) mean.elem[i] += bf_to_fp(row.elem[i]);
                }
#pragma unroll
                for (int i = 0; i < Vec::Count; ++i) mean.elem[i] *= 1.0f / Bag;
            }
            if constexpr (Pass == GatherOnly) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    FVec part;
#pragma unroll
                    for (int i = 0; i < FVec::Count; ++i) part.elem[i] = mean.elem[half * FVec::Count + i];
                    write_packet(workspace + base + col + half * FVec::Count, part);
                }
            } else {
                pooled[pass] = mean;
#pragma unroll
                for (int i = 0; i < Vec::Count; ++i) sq = fmaf(mean.elem[i], mean.elem[i], sq);
            }
        }
    }
    if constexpr (Pass != GatherOnly) {
        __shared__ float2 partial[Threads / WAVE];
        const float inv = rsqrtf(block_moments<Threads, false>(0.0f, sq, partial).y / Dim + 1.0e-6f);
#pragma unroll
        for (int pass = 0; pass < Trips; ++pass) {
            const int col = (threadIdx.x + pass * Threads) * Vec::Count;
            if (col < Dim) {
                const Vec g = read_packet<Word, Bytes>(gamma + col);
                Vec result;
#pragma unroll
                for (int i = 0; i < Vec::Count; ++i)
                    result.elem[i] = fp_to_bf((pooled[pass].elem[i] * inv) * bf_to_fp(g.elem[i]));
                write_packet(out + base + col, result);
            }
        }
    }
}

template<int Bytes, int Threads, int ColumnsPerCta>
__global__ void moe_swiglu_combine(const Word *__restrict__ gate, const Word *__restrict__ up,
                                  const float *__restrict__ weights, Word *__restrict__ out) {
    constexpr int Cols = 1536, Experts = 6;
    using Vec = Packet<Word, Bytes>;
    constexpr int Tiles = Cols / ColumnsPerCta;
    constexpr int Stride = Threads * Vec::Count;
    const int token = blockIdx.x / Tiles, start = (blockIdx.x % Tiles) * ColumnsPerCta;
    float w_reg[Experts];
#pragma unroll
    for (int e = 0; e < Experts; ++e) w_reg[e] = weights[token * Experts + e];

#pragma unroll
    for (int pass = 0; pass < (ColumnsPerCta + Stride - 1) / Stride; ++pass) {
        const int off = pass * Stride + threadIdx.x * Vec::Count;
        if constexpr (ColumnsPerCta % Stride != 0) {
            if (off >= ColumnsPerCta) return;
        }
        const int col = start + off;
        FloatValues<Vec::Count> acc{};
#pragma unroll 2
        for (int expert = 0; expert < Experts; ++expert) {
            const int row = token * Experts + expert;
            const Vec g = read_packet<Word, Bytes>(gate + row * Cols + col);
            const Vec u = read_packet<Word, Bytes>(up + row * Cols + col);
            const float weight = w_reg[expert];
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

template<int Rows, int Bytes, int Threads>
int launch_heads(const LaunchPlan &p, const Word *x, const Word *gamma, Word *out, mcStream_t stream) {
    if (p.residence == Retain)
        multihead_qk_rmsnorm<Rows, Threads, Bytes, false><<<p.grid, Threads, 0, stream>>>(x, gamma, out);
    else if (p.residence == Reread)
        multihead_qk_rmsnorm<Rows, Threads, Bytes, true><<<p.grid, Threads, 0, stream>>>(x, gamma, out);
    else return -30;
    return int(mcGetLastError());
}

template<int Bytes, int Threads>
int launch_variant(int op, const LaunchPlan &p, const void *a, const void *b, const void *c,
                   float *workspace, Word *out, mcStream_t stream) {
    const auto *wa = static_cast<const Word *>(a), *wb = static_cast<const Word *>(b);
    const auto *wc = static_cast<const Word *>(c);
    switch (op) {
    case 1:
        if (p.tile_n == 1) strided_rope_kv_write<Bytes, Threads, 1><<<p.grid, Threads, 0, stream>>>(wa, wb, wc, out);
        else if (p.tile_n == 4) strided_rope_kv_write<Bytes, Threads, 4><<<p.grid, Threads, 0, stream>>>(wa, wb, wc, out);
        else if (p.tile_n == 8) strided_rope_kv_write<Bytes, Threads, 8><<<p.grid, Threads, 0, stream>>>(wa, wb, wc, out);
        else return -10;
        break;
    case 2: {
        const auto *x = static_cast<const Half *>(a), *g = static_cast<const Half *>(b);
        const auto *beta = static_cast<const Half *>(c);
        auto *y = reinterpret_cast<Half *>(out);
        auto *stats = reinterpret_cast<float2 *>(workspace);
        if (p.residence == Retain)
            groupnorm_silu<Bytes, Threads, Retain><<<p.grid, Threads, 0, stream>>>(x, g, beta, stats, y);
        else if (p.residence == Reread)
            groupnorm_silu<Bytes, Threads, Reread><<<p.grid, Threads, 0, stream>>>(x, g, beta, stats, y);
        else if (p.residence == Materialize) {
            groupnorm_silu<Bytes, Threads, Materialize><<<p.grid, Threads, 0, stream>>>(x, g, beta, stats, y);
            if (int rc = int(mcGetLastError())) return rc;
            groupnorm_from_stats<Bytes><<<p.second_grid, p.second_threads, 0, stream>>>(x, g, beta, stats, y);
        } else return -20;
        break;
    }
    case 3:
        if (p.tile_m == 1) return launch_heads<1, Bytes, Threads>(p, wa, wb, out, stream);
        if (p.tile_m == 4) return launch_heads<4, Bytes, Threads>(p, wa, wb, out, stream);
        if (p.tile_m == 8) return launch_heads<8, Bytes, Threads>(p, wa, wb, out, stream);
        return -30;
    case 4: {
        if constexpr (Bytes < sizeof(float)) {
            return -40;
        } else {
            const auto *indices = static_cast<const int *>(b);
            if (p.residence == Retain)
                bag_mean_rmsnorm<Bytes, Threads, GatherAndNormalize><<<p.grid, Threads, 0, stream>>>(
                    wa, indices, wc, workspace, out);
            else if (p.residence == Materialize) {
                bag_mean_rmsnorm<Bytes, Threads, GatherOnly><<<p.grid, Threads, 0, stream>>>(
                    wa, indices, wc, workspace, out);
                if (int rc = int(mcGetLastError())) return rc;
                bag_mean_rmsnorm<Bytes, Threads, NormalizeOnly><<<p.second_grid, Threads, 0, stream>>>(
                    wa, indices, wc, workspace, out);
            } else return -40;
        }
        break;
    }
    case 5:
        if (p.tile_n == 256)
            moe_swiglu_combine<Bytes, Threads, 256><<<p.grid, Threads, 0, stream>>>(wa, wb, static_cast<const float *>(c), out);
        else if (p.tile_n == 512)
            moe_swiglu_combine<Bytes, Threads, 512><<<p.grid, Threads, 0, stream>>>(wa, wb, static_cast<const float *>(c), out);
        else if (p.tile_n == 1536)
            moe_swiglu_combine<Bytes, Threads, 1536><<<p.grid, Threads, 0, stream>>>(wa, wb, static_cast<const float *>(c), out);
        else return -50;
        break;
    default:
        return -1;
    }
    return int(mcGetLastError());
}

template<int Bytes>
int launch_threads(int op, const LaunchPlan &p, const void *a, const void *b, const void *c,
                   float *workspace, Word *out, mcStream_t stream) {
    switch (p.threads) {
    case 64:  return launch_variant<Bytes,  64>(op, p, a, b, c, workspace, out, stream);
    case 128: return launch_variant<Bytes, 128>(op, p, a, b, c, workspace, out, stream);
    case 256: return launch_variant<Bytes, 256>(op, p, a, b, c, workspace, out, stream);
    default:  return -10 * op;
    }
}

int launch_simt(int op, const LaunchPlan &p, const void *a, const void *b, const void *c,
                float *workspace, Word *out, mcStream_t stream) {
    switch (p.vec_bytes) {
    case 2:  return launch_threads< 2>(op, p, a, b, c, workspace, out, stream);
    case 4:  return launch_threads< 4>(op, p, a, b, c, workspace, out, stream);
    case 16: return launch_threads<16>(op, p, a, b, c, workspace, out, stream);
    default: return -10 * op;
    }
}

} // namespace ex_dag_r4

extern "C" int ex_r4_launch(int op, const ex_dag_r4::LaunchPlan *plan,
                            const void *a, const void *b, const void *c, void *aux,
                            void *workspace, void *out, void *stream_raw) {
    using namespace ex_dag_r4;
    const auto stream = static_cast<mcStream_t>(stream_raw);
    if (op == 6)
        return launch_attention(*plan, static_cast<const Word *>(a), static_cast<const Word *>(b),
                                static_cast<const Word *>(c), static_cast<float *>(workspace),
                                static_cast<Word *>(out), stream);
    return launch_simt(op, *plan, a, b, c, static_cast<float *>(workspace),
                       static_cast<Word *>(out), stream);
}

namespace ex_dag_r4 {

// One CTA handles all four query heads sharing a KV group and a contiguous
// range of 32-token panels. The 16x16x16 MMA pads the query dimension in registers.
constexpr int GqaGroups = 24, GqaHeads = 4, GqaLength = 3072, GqaWidth = 128;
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
            if (quarter == 0) {
#pragma unroll
                for (int head = 0; head < GqaHeads; ++head)
                    scores[head * GqaPanel + token] = dot[head] * 0.08838834764831844f;
            }
        }
        __syncthreads();
        if (tid < GqaHeads * GqaPanel) {
            const int head = tid / GqaPanel, token = tid % GqaPanel;
            float *row = scores + head * GqaPanel;
            const float score = row[token];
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
            // All lanes in this 32-token segment have consumed their FP32 logits.
            reinterpret_cast<Word *>(row)[token] = fp_to_bf(probability);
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
                    const Word *row = reinterpret_cast<const Word *>(scores + atom * GqaPanel);
                    probabilities = *reinterpret_cast<const Pair *>(row + first);
                }
                pv = __builtin_mxc_mma_16x16x16bf16(probabilities, gqa_value_fragment(values, first, col), pv);
            }
            if (quarter == 0) {
#pragma unroll
                for (int head = 0; head < GqaHeads; ++head) {
                    numerator[f][head] = fmaf(numerator[f][head], carry[head], pv[head]);
                    if (p + 1 == Panels) {
                        const int row = group * GqaHeads + head;
                        if constexpr (Splits == 1)
                            out[row * GqaWidth + col] = fp_to_bf(numerator[f][head] * carry[GqaHeads + head]);
                        else
                            workspace[(row * Splits + split) * GqaWidth + col] = numerator[f][head];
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
    if (p.split_k == 1 && p.stages == 2 && p.use_bsm)
        return launch_gqa<1, 2, true>(q, k, v, workspace, out, stream);
    return -60;
}

} // namespace ex_dag_r4
