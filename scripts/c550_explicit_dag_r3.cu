#include <mc_runtime.h>
#include <common/maca_bfloat16.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace ex_dag_r3 {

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

__device__ inline float silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ inline float silu_rcp(float x) {
    const float denom = 1.0f + __expf(-x);
#if defined(__MACACC__)
    const float inv = __builtin_mxc_rcpf(denom);
#else
    const float inv = 1.0f / denom;
#endif
    return x * inv;
}

// Op 1. Each CTA owns one N tile of the flattened [320, 4096] input.
template<int Bytes, int Threads, int Tile>
__global__ void swiglu_res(const Word *__restrict__ up, const Word *__restrict__ gate,
                           const Word *__restrict__ res, Word *__restrict__ out) {
    using Vec = Packet<Word, Bytes>;
    constexpr int Stride = Threads * Vec::Count;
#pragma unroll
    for (int pass = 0; pass < (Tile + Stride - 1) / Stride; ++pass) {
        const int offset = pass * Stride + threadIdx.x * Vec::Count;
        if constexpr (Tile % Stride != 0) {
            if (offset >= Tile) return;
        }
        const int col = blockIdx.x * Tile + offset;
        const Vec u = read_packet<Word, Bytes>(up + col);
        const Vec g = read_packet<Word, Bytes>(gate + col);
        const Vec r = read_packet<Word, Bytes>(res + col);
        Vec y;
#pragma unroll
        for (int i = 0; i < Vec::Count; ++i) {
            y.elem[i] = fp_to_bf(fmaf(silu_rcp(bf_to_fp(g.elem[i])), bf_to_fp(u.elem[i]), bf_to_fp(r.elem[i])));
        }
        write_packet(out + col, y);
    }
}

template<int Threads, bool ComputeMean>
__device__ inline float2 row_moments(float sum, float squares, float2 *wave_totals) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int delta = WAVE / 2; delta > 0; delta >>= 1) {
        if constexpr (ComputeMean) sum += __shfl_xor_sync(FULL_MASK, sum, delta, WAVE);
        squares += __shfl_xor_sync(FULL_MASK, squares, delta, WAVE);
    }
    if (tid % WAVE == 0) {
        wave_totals[tid / WAVE] = float2{sum, squares};
    }
    __syncthreads();
    float2 result{0.0f, 0.0f};
#pragma unroll
    for (int wave = 0; wave < Threads / WAVE; ++wave) {
        if constexpr (ComputeMean) result.x += wave_totals[wave].x;
        result.y += wave_totals[wave].y;
    }
    return result;
}

enum Residence { Retain = 1, Reread = 2, Materialize = 3 };

template<int Bytes, bool ForceRead = false>
__device__ inline Packet<Word, Bytes> residual_sum(const Word *x, const Word *res) {
    const auto a = read_packet<Word, Bytes, ForceRead>(x);
    const auto b = read_packet<Word, Bytes, ForceRead>(res);
    Packet<Word, Bytes> merged;
#pragma unroll
    for (int i = 0; i < merged.Count; ++i) {
        merged.elem[i] = fp_to_bf(bf_to_fp(a.elem[i]) + bf_to_fp(b.elem[i]));
    }
    return merged;
}

template<int Bytes>
__device__ inline void apply_rms(Packet<Word, Bytes> vals, float inv, const Word *gamma, Word *out) {
    const auto g = read_packet<Word, Bytes>(gamma);
    Packet<Word, Bytes> y;
#pragma unroll
    for (int i = 0; i < y.Count; ++i) {
        y.elem[i] = fp_to_bf((bf_to_fp(vals.elem[i]) * inv) * bf_to_fp(g.elem[i]));
    }
    write_packet(out, y);
}

// Op 2. All paths reduce the rounded BF16 value also returned in ResOut.
template<int Bytes, int Threads, Residence Policy>
__global__ void residual_rmsnorm(const Word *__restrict__ x, const Word *__restrict__ res,
                                 const Word *__restrict__ gamma, Word *__restrict__ res_out,
                                 float *__restrict__ inv_out, Word *__restrict__ out) {
    constexpr int Cols = 3584;
    using Vec = Packet<Word, Bytes>;
    constexpr int Trips = (Cols / Vec::Count + Threads - 1) / Threads;
    const int row = blockIdx.x;
    const int base = row * Cols;
    __shared__ float2 wave_totals[Threads / WAVE];
    Vec saved[Policy == Retain ? Trips : 1];
    float squares = 0.0f;
#pragma unroll
    for (int pass = 0; pass < Trips; ++pass) {
        const int col = (threadIdx.x + pass * Threads) * Vec::Count;
        if (col < Cols) {
            const Vec vals = residual_sum<Bytes>(x + base + col, res + base + col);
            write_packet(res_out + base + col, vals);
            if constexpr (Policy == Retain) saved[pass] = vals;
#pragma unroll
            for (int i = 0; i < Vec::Count; ++i) {
                const float value = bf_to_fp(vals.elem[i]);
                squares = fmaf(value, value, squares);
            }
        }
    }
    const float2 total = row_moments<Threads, false>(0.0f, squares, wave_totals);
    const float inv = rsqrtf(total.y / Cols + 1.e-6f);
    if constexpr (Policy == Materialize) {
        if (threadIdx.x == 0) inv_out[row] = inv;
    } else {
#pragma unroll
        for (int pass = 0; pass < Trips; ++pass) {
            const int col = (threadIdx.x + pass * Threads) * Vec::Count;
            if (col < Cols) {
                Vec vals;
                if constexpr (Policy == Retain) {
                    vals = saved[pass];
                } else {
                    vals = residual_sum<Bytes, true>(x + base + col, res + base + col);
                }
                apply_rms(vals, inv, gamma + col, out + base + col);
            }
        }
    }
}

template<int Bytes>
__global__ void materialized_rms_apply(const Word *__restrict__ res_out, const Word *__restrict__ gamma,
                                       const float *__restrict__ inv, Word *__restrict__ out) {
    constexpr int Cols = 3584;
    constexpr int Count = Packet<Word, Bytes>::Count;
    // One CTA tile per row when grid == 512, also supports a differently tiled epilogue.
    const int vectors = 512 * Cols / Count;
    const int tile = (vectors + gridDim.x - 1) / gridDim.x;
    const int first = blockIdx.x * tile;
    for (int j = threadIdx.x; j < tile && first + j < vectors; j += blockDim.x) {
        const int offset = (first + j) * Count;
        const auto vals = read_packet<Word, Bytes>(res_out + offset);
        apply_rms(vals, inv[offset / Cols], gamma + offset % Cols, out + offset);
    }
}

// Op 3. Mean and second moment share one reduction before the affine and SiLU epilogue.
template<int Bytes, int Threads, bool Keep>
__global__ void layernorm_silu(const float *__restrict__ x, const float *__restrict__ gamma,
                               const float *__restrict__ beta, float *__restrict__ out) {
    constexpr int Cols = 6144;
    using Vec = Packet<float, Bytes>;
    constexpr int Trips = Cols / (Threads * Vec::Count);
    static_assert(Cols % (Threads * Vec::Count) == 0, "complete FP32 vectors per CTA");
    const int base = blockIdx.x * Cols;
    __shared__ float2 wave_totals[Threads / WAVE];
    Vec saved[Keep ? Trips : 1];
    float sum = 0.0f, squares = 0.0f;
#pragma unroll
    for (int pass = 0; pass < Trips; ++pass) {
        const int col = (threadIdx.x + pass * Threads) * Vec::Count;
        const Vec vals = read_packet<float, Bytes>(x + base + col);
        if constexpr (Keep) saved[pass] = vals;
#pragma unroll
        for (int i = 0; i < Vec::Count; ++i) {
            sum += vals.elem[i];
            squares = fmaf(vals.elem[i], vals.elem[i], squares);
        }
    }
    const float2 total = row_moments<Threads, true>(sum, squares, wave_totals);
    const float mean = total.x / Cols;
    const float inv = rsqrtf(fmaxf(total.y / Cols - mean * mean, 0.0f) + 1.e-5f);
#pragma unroll
    for (int pass = 0; pass < Trips; ++pass) {
        const int col = (threadIdx.x + pass * Threads) * Vec::Count;
        Vec vals;
        if constexpr (Keep) vals = saved[pass];
        else vals = read_packet<float, Bytes, true>(x + base + col);
        const Vec g = read_packet<float, Bytes>(gamma + col);
        const Vec b = read_packet<float, Bytes>(beta + col);
        Vec y;
#pragma unroll
        for (int i = 0; i < Vec::Count; ++i) {
            const float normalized = (vals.elem[i] - mean) * inv;
            y.elem[i] = silu(fmaf(normalized, g.elem[i], b.elem[i]));
        }
        write_packet(out + base + col, y);
    }
}

// Op 4. A wave partitions its 64 lanes between consecutive D vectors and bag entries.
constexpr int ceil_power_of_two(int n) {
    int p = 1;
    while (p < n) p *= 2;
    return p;
}

template<int DTile, int Bytes, int Threads>
__global__ void weighted_emb_bag(const Word *__restrict__ table, const int32_t *__restrict__ indices,
                                 const float *__restrict__ weights, Word *__restrict__ out) {
    constexpr int Dim = 192, Bag = 24;
    using Vec = Packet<Word, Bytes>;
    constexpr int Vectors = DTile / Vec::Count;
    constexpr int Waves = Threads / WAVE;
    constexpr int WaveCols = ceil_power_of_two((Vectors + Waves - 1) / Waves);
    static_assert(WaveCols <= WAVE, "one dimension vector per lane");
    const int q = blockIdx.x / (Dim / DTile);
    const int tile_col = (blockIdx.x % (Dim / DTile)) * DTile;
    const int lane = threadIdx.x % WAVE;
    const int v = (threadIdx.x / WAVE) * WaveCols + lane % WaveCols;
    const int col = tile_col + v * Vec::Count;
    float acc[Vec::Count] = {};
    if (v < Vectors) {
#pragma unroll
        for (int l = lane / WaveCols; l < Bag; l += WAVE / WaveCols) {
            const int index = indices[q * Bag + l];
            const float weight = weights[q * Bag + l];
            const Vec values = read_packet<Word, Bytes>(table + index * Dim + col);
#pragma unroll
            for (int i = 0; i < Vec::Count; ++i) acc[i] = fmaf(bf_to_fp(values.elem[i]), weight, acc[i]);
        }
    }
#pragma unroll
    for (int delta = WAVE / 2; delta >= WaveCols; delta >>= 1) {
#pragma unroll
        for (int i = 0; i < Vec::Count; ++i) acc[i] += __shfl_xor_sync(FULL_MASK, acc[i], delta, WAVE);
    }
    if (lane < WaveCols && v < Vectors) {
        Vec y;
#pragma unroll
        for (int i = 0; i < Vec::Count; ++i) y.elem[i] = fp_to_bf(acc[i]);
        write_packet(out + q * Dim + col, y);
    }
}

int launch_simt(int op, const LaunchPlan &p, const void *a, const void *b, const void *c,
                void *aux_out, void *workspace, void *out, mcStream_t stream) {
    const auto *wa = static_cast<const Word *>(a);
    const auto *wb = static_cast<const Word *>(b);
    const auto *wc = static_cast<const Word *>(c);
    auto *wy = static_cast<Word *>(out);
    auto launch_layout = [&](auto width, auto count) -> int {
        constexpr int Bytes = decltype(width)::value;
        constexpr int Threads = decltype(count)::value;
        if (op == 1) {
            if (p.grid * p.tile_m != 320 * 4096) return -10;
            switch (p.tile_m) {
                case 1024: swiglu_res<Bytes, Threads, 1024><<<p.grid, Threads, 0, stream>>>(wa, wb, wc, wy); break;
                case 2048: swiglu_res<Bytes, Threads, 2048><<<p.grid, Threads, 0, stream>>>(wa, wb, wc, wy); break;
                case 4096: swiglu_res<Bytes, Threads, 4096><<<p.grid, Threads, 0, stream>>>(wa, wb, wc, wy); break;
                default: return -10;
            }
        } else if (op == 2) {
            if (p.tile_m != 1 || p.tile_n != 3584 || p.grid != 512 || p.split_k != 1) return -20;
            auto *merged = static_cast<Word *>(aux_out);
            auto *inv = static_cast<float *>(workspace);
            switch (p.residence) {
                case Retain:
                    residual_rmsnorm<Bytes, Threads, Retain><<<p.grid, Threads, 0, stream>>>(
                        wa, wb, wc, merged, inv, wy);
                    break;
                case Reread:
                    residual_rmsnorm<Bytes, Threads, Reread><<<p.grid, Threads, 0, stream>>>(
                        wa, wb, wc, merged, inv, wy);
                    break;
                case Materialize: {
                    residual_rmsnorm<Bytes, Threads, Materialize><<<p.grid, Threads, 0, stream>>>(
                        wa, wb, wc, merged, inv, wy);
                    const int status = static_cast<int>(mcGetLastError());
                    if (status) return status;
                    auto apply = [&](auto width) {
                        materialized_rms_apply<decltype(width)::value><<<p.second_grid, p.second_threads, 0, stream>>>(
                            merged, wc, inv, wy);
                    };
                    switch (p.second_vec_bytes) {
                        case 4: apply(std::integral_constant<int, 4>{}); break;
                        case 8: apply(std::integral_constant<int, 8>{}); break;
                        case 16: apply(std::integral_constant<int, 16>{}); break;
                        default: return -22;
                    }
                    break;
                }
                default: return -21;
            }
        } else if (op == 3) {
            if constexpr (Bytes >= sizeof(float)) {
                if (p.tile_m != 1 || p.tile_n != 6144 || p.grid != 160 || p.split_k != 1) return -30;
                const auto *x = static_cast<const float *>(a);
                const auto *gamma = static_cast<const float *>(b);
                const auto *beta = static_cast<const float *>(c);
                auto *y = static_cast<float *>(out);
                if (p.residence == Retain) {
                    layernorm_silu<Bytes, Threads, true><<<p.grid, Threads, 0, stream>>>(x, gamma, beta, y);
                } else if (p.residence == Reread) {
                    layernorm_silu<Bytes, Threads, false><<<p.grid, Threads, 0, stream>>>(x, gamma, beta, y);
                } else return -31;
            } else return -32;
        } else if (op == 4) {
            const auto *indices = static_cast<const int32_t *>(b);
            const auto *weights = static_cast<const float *>(c);
            if constexpr (Bytes == 16) {
                if (p.tile_m == 64 && p.grid == 1536) {
                    weighted_emb_bag<64, Bytes, Threads><<<p.grid, Threads, 0, stream>>>(wa, indices, weights, wy);
                } else if (p.tile_m == 192 && p.grid == 512) {
                    weighted_emb_bag<192, Bytes, Threads><<<p.grid, Threads, 0, stream>>>(wa, indices, weights, wy);
                } else return -40;
            } else if constexpr (Bytes == 4) {
                if (p.tile_m != 192 || p.grid != 512) return -40;
                weighted_emb_bag<192, Bytes, Threads><<<p.grid, Threads, 0, stream>>>(wa, indices, weights, wy);
            } else return -41;
        } else return -99;
        return static_cast<int>(mcGetLastError());
    };
    auto launch_width = [&](auto bytes) {
        switch (p.threads) {
            case 128: return launch_layout(bytes, std::integral_constant<int, 128>{});
            case 256: return launch_layout(bytes, std::integral_constant<int, 256>{});
            case 512: return launch_layout(bytes, std::integral_constant<int, 512>{});
            default: return -2;
        }
    };
    switch (p.vec_bytes) {
        case 2: return launch_width(std::integral_constant<int, 2>{});
        case 4: return launch_width(std::integral_constant<int, 4>{});
        case 8: return launch_width(std::integral_constant<int, 8>{});
        case 16: return launch_width(std::integral_constant<int, 16>{});
        default: return -1;
    }
}

} // namespace ex_dag_r3 (SIMT)

namespace ex_dag_r3 {

// Each lane transfers contiguous 16-byte vectors to an XOR-swizzled row.
// BSM issues the copy directly. LDG/STS holds it in registers until publish().
template<int Rows, int Depth, int Threads, bool UseBsm>
struct MmaPanelTransfer {
    static constexpr int Vectors = Rows * Depth / 8;
    static constexpr int Trips = (Vectors + Threads - 1) / Threads;
    uint4 pending[UseBsm ? 1 : Trips];

    __device__ inline void issue(const Word *src, int stride, Word *dst) {
        constexpr int RowVecs = Depth / 8;
#pragma unroll
        for (int t = 0; t < Trips; ++t) {
            const int i = threadIdx.x + t * Threads;
            if (i < Vectors) {
                const int row = i / RowVecs;
                const int vec = (i % RowVecs) ^ (row % RowVecs);
                const Word *from = src + row * stride + vec * 8;
                if constexpr (UseBsm)
                    __builtin_mxc_ldg_b128_bsm(dst + i * 8, const_cast<Word *>(from),
                                               0, -1, true, true, false, true);
                else
                    pending[t] = *reinterpret_cast<const uint4 *>(from);
            }
        }
    }

    __device__ inline void publish(Word *dst) {
        if constexpr (!UseBsm) {
#pragma unroll
            for (int t = 0; t < Trips; ++t) {
                const int i = threadIdx.x + t * Threads;
                if (i < Vectors) *reinterpret_cast<uint4 *>(dst + i * 8) = pending[t];
            }
        }
    }
};

template<int Depth>
__device__ inline int shared_column(int row, int col) {
    return ((col / 8) ^ (row % (Depth / 8))) * 8 + col % 8;
}

template<int Depth, typename Fragment>
__device__ inline Fragment gemm_operand(const Word *panel, int row, int k) {
    return *reinterpret_cast<const Fragment *>(panel + row * Depth + shared_column<Depth>(row, k));
}

// With these power-of-two tiles, linear ownership is the rectangular grid
// that distributes columns across consecutive waves first. A different
// factorization only wins if it reduces total distinct A and B fragment loads.
constexpr int wave_rows(int rows, int cols, int waves) {
    int best_rows = waves > cols ? waves / cols : 1;
    int best_loads = rows * (waves / best_rows) + cols * best_rows;
    for (int r = 1; r <= rows && r <= waves; r *= 2) {
        const int c = waves / r;
        const int loads = rows * c + cols * r;
        if (c <= cols && loads < best_loads) {
            best_loads = loads;
            best_rows = r;
        }
    }
    return best_rows;
}

template<int Mode>
__device__ inline Acc accumulate_fragment(Pair a, Pair b, Acc sum, Acc &error) {
    if constexpr (Mode == 0) return __builtin_mxc_mma_16x16x16bf16(a, b, sum);
    Acc zero = {};
    const Acc partial = __builtin_mxc_mma_16x16x16bf16(a, b, zero);
    if constexpr (Mode == 2) {
        const Acc corrected = partial - error;
        const Acc next = sum + corrected;
        error = (next - sum) - corrected;
        return next;
    }
    return sum + partial;
}

// Op 5. A[512,1536] @ B[3072,1536]^T, accumulated by 16x16x16 BF16 MMA.
template<int TM, int TN, int TK, int Threads, bool UseBsm, int Accumulation>
__global__ void op5_asym_gemm(const Word *__restrict__ a, const Word *__restrict__ b,
                              Word *__restrict__ c, int stages, int group_m, bool deferred,
                              int panels_per_wait, int operand_bytes) {
    constexpr int M = 512, N = 3072, K = 1536;
    constexpr int Waves = Threads / WAVE;
    constexpr int WaveRows = wave_rows(TM / 16, TN / 16, Waves), WaveCols = Waves / WaveRows;
    constexpr int FragM = TM / (16 * WaveRows), FragN = TN / (16 * WaveCols);
    constexpr int StageWords = (TM + TN) * TK;
    constexpr int Trips = K / TK;
    const int group_size = group_m * (N / TN);
    const int first_m = (blockIdx.x / group_size) * group_m;
    const int remaining_rows = M / TM - first_m;
    const int group_rows = group_m < remaining_rows ? group_m : remaining_rows;
    const int pos = blockIdx.x % group_size;
    const int m0 = (first_m + pos % group_rows) * TM;
    const int n0 = (pos / group_rows) * TN;
    const int lane = threadIdx.x % WAVE, wave = threadIdx.x / WAVE;
    const int atom = lane % 16, quarter = lane / 16;
    const int wm = wave / WaveCols, wn = wave % WaveCols;
    a += m0 * K;
    b += n0 * K;
    extern __shared__ __align__(16) unsigned char gemm_storage[];
    auto *ring = reinterpret_cast<Word *>(gemm_storage);
    MmaPanelTransfer<TM, TK, Threads, UseBsm> copy_a;
    MmaPanelTransfer<TN, TK, Threads, UseBsm> copy_b;
    auto issue = [&](int trip, Word *slot) {
        copy_a.issue(a + trip * TK, K, slot);
        copy_b.issue(b + trip * TK, K, slot + TM * TK);
    };
    auto publish = [&](Word *slot) {
        copy_a.publish(slot);
        copy_b.publish(slot + TM * TK);
    };
    Acc acc[FragM][FragN] = {};
    Acc errors[Accumulation == 2 ? FragM : 1][Accumulation == 2 ? FragN : 1] = {};
    auto consume = [&](const Word *slot, auto example) {
        using Fragment = decltype(example);
        constexpr int Halves = sizeof(Fragment) / sizeof(Pair);
#pragma unroll
        for (int kk = 0; kk < TK; kk += 16 * Halves) {
            const int subk = kk + quarter * 4 * Halves;
            Fragment af[FragM], bf[FragN];
#pragma unroll
            for (int fm = 0; fm < FragM; ++fm)
                af[fm] = gemm_operand<TK, Fragment>(slot, (wm + fm * WaveRows) * 16 + atom, subk);
#pragma unroll
            for (int fn = 0; fn < FragN; ++fn)
                bf[fn] = gemm_operand<TK, Fragment>(slot + TM * TK, (wn + fn * WaveCols) * 16 + atom, subk);
#pragma unroll
            for (int fm = 0; fm < FragM; ++fm) {
#pragma unroll
                for (int fn = 0; fn < FragN; ++fn) {
#pragma unroll
                    for (int h = 0; h < Halves; ++h) {
                        Pair left{int(af[fm][2*h]), int(af[fm][2*h+1])};
                        Pair right{int(bf[fn][2*h]), int(bf[fn][2*h+1])};
                        acc[fm][fn] = accumulate_fragment<Accumulation>(
                            left, right, acc[fm][fn], errors[Accumulation == 2 ? fm : 0][Accumulation == 2 ? fn : 0]);
                    }
                }
            }
        }
    };
    auto compute = [&](const Word *slot) {
        if (operand_bytes == 16) consume(slot, U4{});
        else consume(slot, Pair{});
    };
    if (UseBsm && panels_per_wait == 2) {
        for (int t = 0; t < Trips; t += 2) {
            issue(t, ring);
            issue(t + 1, ring + StageWords);
            __builtin_mxc_arrive(64);
            __syncthreads();
            compute(ring);
            compute(ring + StageWords);
            if (t + 2 < Trips) __syncthreads();
        }
    } else {
        const bool overlap = stages == 2 && deferred;
        if (overlap) {
            issue(0, ring);
            publish(ring);
        }
#pragma unroll 1
        for (int t = 0; t < Trips; ++t) {
            Word *slot = ring + (stages == 1 ? 0 : t % 2) * StageWords;
            Word *next = ring + ((t + 1) % 2) * (stages - 1) * StageWords;
            if (!overlap) {
                issue(t, slot);
                publish(slot);
            }
            if constexpr (UseBsm) __builtin_mxc_arrive(64);
            __syncthreads();
            if (overlap && t + 1 < Trips) issue(t + 1, next);
            compute(slot);
            if (overlap && t + 1 < Trips) publish(next);
            if (stages == 1) __syncthreads();
        }
    }
#pragma unroll
    for (int fm = 0; fm < FragM; ++fm) {
        const int row = m0 + (wm + fm * WaveRows) * 16 + quarter * 4;
#pragma unroll
        for (int fn = 0; fn < FragN; ++fn) {
            const int col = n0 + (wn + fn * WaveCols) * 16 + atom;
#pragma unroll
            for (int i = 0; i < 4; ++i) c[(row + i) * N + col] = fp_to_bf(acc[fm][fn][i]);
        }
    }
}

// Four waves split K32 pairs within one CTA. As in the profiled
// c550_gemm_overlap.cu program, each half of the 32x64 output reuses the
// same 16 KiB exchange buffer after accumulating a segment of K256 panels.
__global__ void op5_gemm_cta_split(const Word *a, const Word *b, Word *out, int span) {
    constexpr int TM = 32, TN = 64, TK = 256, K = 1536, N = 3072, Threads = 256;
    const int wave = threadIdx.x / WAVE, lane = threadIdx.x % WAVE, atom = lane % 16;
    const int m0 = blockIdx.x / (N / TN) * TM, n0 = blockIdx.x % (N / TN) * TN;
    extern __shared__ __align__(16) unsigned char split_storage[];
    auto *sa = reinterpret_cast<Word *>(split_storage);
    auto *sb = sa + TM * TK;
    auto *exchange = reinterpret_cast<volatile Acc *>(sb + TN * TK);
    MmaPanelTransfer<TM, TK, Threads, true> copy_a;
    MmaPanelTransfer<TN, TK, Threads, true> copy_b;
    Acc output[2] = {};
    for (int segment = 0; segment < K / TK; segment += span) {
        Acc local[2][4] = {};
        const int end = segment + span < K / TK ? segment + span : K / TK;
        for (int trip = segment; trip < end; ++trip) {
            copy_a.issue(a + m0 * K + trip * TK, K, sa);
            copy_b.issue(b + n0 * K + trip * TK, K, sb);
            __builtin_mxc_arrive(64);
            __syncthreads();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int subk = (p * 4 + wave) * 32 + (lane / 16) * 8;
                U4 af[2], bf[4];
#pragma unroll
                for (int i = 0; i < 2; ++i) af[i] = gemm_operand<TK, U4>(sa, i * 16 + atom, subk);
#pragma unroll
                for (int j = 0; j < 4; ++j) bf[j] = gemm_operand<TK, U4>(sb, j * 16 + atom, subk);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        Acc &sum = local[j / 2][i * 2 + j % 2];
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const Pair left{int(af[i][2*h]), int(af[i][2*h+1])};
                            const Pair right{int(bf[j][2*h]), int(bf[j][2*h+1])};
                            sum = __builtin_mxc_mma_16x16x16bf16(left, right, sum);
                        }
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int f = 0; f < 4; ++f) exchange[(wave * 4 + f) * WAVE + lane] = local[half][f];
            __syncthreads();
            Acc merged = exchange[wave * WAVE + lane];
#pragma unroll
            for (int w = 1; w < 4; ++w) merged += exchange[(w * 4 + wave) * WAVE + lane];
            output[half] += merged;
            __syncthreads();
        }
    }
    const int row = m0 + wave / 2 * 16 + lane / 16 * 4;
    const int col = n0 + wave % 2 * 16 + atom;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[(row + i) * N + col] = fp_to_bf(output[0][i]);
        out[(row + i) * N + col + 32] = fp_to_bf(output[1][i]);
    }
}

// Op 6. Each CTA owns seven query rows in one KV group and a partition
// of the group's 2,048 keys. MMA padding exists only inside registers.
constexpr int GqaHeads = 7, GqaGroups = 16, GqaWidth = 128, GqaLength = 2048, GqaPanel = 32;
constexpr int GqaRows = GqaGroups * GqaHeads;

__device__ inline Pair pack_bf4(Word a, Word b, Word c, Word d) {
    return Pair{int(unsigned(a) | (unsigned(b) << 16)), int(unsigned(c) | (unsigned(d) << 16))};
}

template<int Threads, int Splits, bool UseBsm>
__global__ void op6_gqa_decode_main(const Word *__restrict__ q, const Word *__restrict__ k,
                                    const Word *__restrict__ v, float *__restrict__ workspace,
                                    Word *__restrict__ out, int stages, bool deferred) {
    constexpr int PanelWords = GqaPanel * GqaWidth;
    constexpr int Panels = GqaLength / (Splits * GqaPanel);
    constexpr int Waves = Threads / WAVE, PvFragments = GqaWidth / (Waves * 16);
    constexpr int HeadRounds = (GqaHeads * GqaPanel + Threads - 1) / Threads;
    const int tid = threadIdx.x, wave = tid / WAVE, lane = tid % WAVE;
    const int atom_col = lane % 16, quarter = lane / 16;
    const int input_head = atom_col % 8;
    const int group = blockIdx.x / Splits, split = blockIdx.x % Splits;
    const int kv_base = (group * GqaLength + split * Panels * GqaPanel) * GqaWidth;
    k += kv_base;
    v += kv_base;
    extern __shared__ __align__(16) unsigned char gqa_storage[];
    auto *ring = reinterpret_cast<Word *>(gqa_storage);
    // The score tile stores FP32 logits and is reused for BF16 probabilities.
    auto *scores = reinterpret_cast<float *>(ring + stages * 2 * PanelWords);
    MmaPanelTransfer<GqaPanel, GqaWidth, Threads, UseBsm> copy_k, copy_v;
    auto issue = [&](int p, Word *slot) {
        copy_k.issue(k + p * PanelWords, GqaWidth, slot);
        copy_v.issue(v + p * PanelWords, GqaWidth, slot + PanelWords);
    };
    auto publish = [&](Word *slot) {
        copy_k.publish(slot);
        copy_v.publish(slot + PanelWords);
    };
    const bool overlap = stages == 2 && deferred;
    if (overlap) {
        issue(0, ring);
        publish(ring);
    }
    U4 query[GqaWidth / 32] = {};
    if (wave < GqaPanel / 16 && input_head < GqaHeads) {
        const Word *src = q + (group * GqaHeads + input_head) * GqaWidth;
#pragma unroll
        for (int s = 0; s < GqaWidth / 32; ++s)
            query[s] = *reinterpret_cast<const U4 *>(src + s * 32 + quarter * 8);
    }
    Acc numerator[PvFragments] = {};
    float running_max[HeadRounds], denominator[HeadRounds] = {};
#pragma unroll
    for (int r = 0; r < HeadRounds; ++r) running_max[r] = -INFINITY;

#pragma unroll 1
    for (int p = 0; p < Panels; ++p) {
        Word *slot = ring + (stages == 1 ? 0 : p % 2) * (2 * PanelWords);
        Word *next = ring + ((p + 1) % 2) * (stages - 1) * (2 * PanelWords);
        const Word *values = slot + PanelWords;
        if (!overlap) {
            issue(p, slot);
            publish(slot);
        }
        if constexpr (UseBsm) __builtin_mxc_arrive(64);
        __syncthreads();
        if (overlap && p + 1 < Panels) issue(p + 1, next);
        if (wave < GqaPanel / 16) {
            const int token = wave * 16 + atom_col;
            Acc dot = {};
#pragma unroll
            for (int s = 0; s < GqaWidth / 32; ++s) {
                const int subk = s * 32 + quarter * 8;
                const U4 key = *reinterpret_cast<const U4 *>(
                    slot + token * GqaWidth + shared_column<GqaWidth>(token, subk));
                const U4 a = query[s];
                dot = __builtin_mxc_mma_16x16x16bf16(Pair{int(a[0]), int(a[1])}, Pair{int(key[0]), int(key[1])}, dot);
                dot = __builtin_mxc_mma_16x16x16bf16(Pair{int(a[2]), int(a[3])}, Pair{int(key[2]), int(key[3])}, dot);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int head = quarter * 4 + i;
                if (head < GqaHeads)
                    scores[head * GqaPanel + token] = dot[i] * 0.08838834764831844f;
            }
        }
        __syncthreads();
        // QK has retired the key panel. Share rescaling factors in its first words.
        auto *carry = reinterpret_cast<float *>(slot);
#pragma unroll
        for (int r = 0; r < HeadRounds; ++r) {
            const int head = (tid + r * Threads) / GqaPanel, token = tid % GqaPanel;
            const float score = head < GqaHeads ? scores[head * GqaPanel + token] : 0.0f;
            float maximum = score;
#pragma unroll
            for (int d = GqaPanel / 2; d > 0; d >>= 1)
                maximum = fmaxf(maximum, __shfl_xor_sync(FULL_MASK, maximum, d, GqaPanel));
            maximum = fmaxf(maximum, running_max[r]);
            const float old_scale = __expf(running_max[r] - maximum);
            const float probability = __expf(score - maximum);
            float sum = probability;
#pragma unroll
            for (int d = GqaPanel / 2; d > 0; d >>= 1)
                sum += __shfl_xor_sync(FULL_MASK, sum, d, GqaPanel);
            denominator[r] = fmaf(denominator[r], old_scale, sum);
            running_max[r] = maximum;
            if (head < GqaHeads) {
                // The whole 32-lane row consumed its logits before the shuffle reduction.
                reinterpret_cast<Word *>(scores + head * GqaPanel)[token] = fp_to_bf(probability);
                if (token == 0) {
                    carry[head] = old_scale;
                    if (p + 1 == Panels) {
                        if constexpr (Splits == 1) {
                            carry[GqaHeads + head] = 1.0f / denominator[r];
                        } else {
                            const int state = (group * GqaHeads + head) * Splits + split;
                            float *maxima = workspace + GqaRows * Splits * GqaWidth;
                            maxima[state] = maximum;
                            maxima[GqaRows * Splits + state] = denominator[r];
                        }
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int f = 0; f < PvFragments; ++f) {
            const int col = (wave * PvFragments + f) * 16 + atom_col;
            Acc pv = {};
#pragma unroll
            for (int s = 0; s < GqaPanel / 16; ++s) {
                const int first = s * 16 + quarter * 4;
                Pair probabilities = {};
                if (input_head < GqaHeads) {
                    const Word *row = reinterpret_cast<const Word *>(scores + input_head * GqaPanel);
                    probabilities = *reinterpret_cast<const Pair *>(row + first);
                }
                Word vword[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    vword[i] = values[(first + i) * GqaWidth + shared_column<GqaWidth>(first + i, col)];
                pv = __builtin_mxc_mma_16x16x16bf16(probabilities, pack_bf4(vword[0], vword[1], vword[2], vword[3]), pv);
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
        if (overlap && p + 1 < Panels) publish(next);
        if (stages == 1) __syncthreads();
    }
}

template<int Splits>
__global__ void op6_gqa_decode_combine(const float *__restrict__ workspace, Word *__restrict__ out) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const int state = row * Splits + lane;
    const float *maxima = workspace + GqaRows * Splits * GqaWidth;
    const float *denominators = maxima + GqaRows * Splits;
    const float maximum = lane < Splits ? maxima[state] : -INFINITY;
    const float denominator = lane < Splits ? denominators[state] : 0.0f;
    float m = maximum;
#pragma unroll
    for (int d = Splits / 2; d; d /= 2)
        m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, d, WAVE));
    m = __shfl_sync(FULL_MASK, m, 0, WAVE);
    const float weight = __expf(maximum - m);
    float dsum = weight * denominator;
#pragma unroll
    for (int d = Splits / 2; d; d /= 2)
        dsum += __shfl_xor_sync(FULL_MASK, dsum, d, WAVE);
    const float inv_d = 1.0f / __shfl_sync(FULL_MASK, dsum, 0, WAVE);
    float num0 = 0.0f, num1 = 0.0f;
#pragma unroll
    for (int s = 0; s < Splits; ++s) {
        const float scale = __shfl_sync(FULL_MASK, weight, s, WAVE);
        const float *src = workspace + (row * Splits + s) * GqaWidth + lane;
        num0 = fmaf(scale, src[0], num0);
        num1 = fmaf(scale, src[WAVE], num1);
    }
    out[row * GqaWidth + lane] = fp_to_bf(num0 * inv_d);
    out[row * GqaWidth + lane + WAVE] = fp_to_bf(num1 * inv_d);
}

template<int TM, int TN, int Threads, int TK, int Mode>
void launch_gemm_program(const LaunchPlan &p, const Word *a, const Word *b, Word *out, mcStream_t stream) {
    const unsigned shared_bytes = p.stages * (TM + TN) * TK * sizeof(Word);
    if (p.use_bsm)
        op5_asym_gemm<TM, TN, TK, Threads, true, Mode><<<p.grid, Threads, shared_bytes, stream>>>(
            a, b, out, p.stages, p.group_m, p.deferred, p.panels_per_wait, p.operand_bytes);
    else
        op5_asym_gemm<TM, TN, TK, Threads, false, Mode><<<p.grid, Threads, shared_bytes, stream>>>(
            a, b, out, p.stages, p.group_m, p.deferred, p.panels_per_wait, p.operand_bytes);
}

template<int TM, int TN, int Threads, int TK>
void launch_gemm_tile(const LaunchPlan &p, const Word *a, const Word *b, Word *out, mcStream_t stream) {
    if (p.accumulation == 0) launch_gemm_program<TM, TN, Threads, TK, 0>(p, a, b, out, stream);
    else if (p.accumulation == 1) launch_gemm_program<TM, TN, Threads, TK, 1>(p, a, b, out, stream);
    else launch_gemm_program<TM, TN, Threads, TK, 2>(p, a, b, out, stream);
}

template<int TM, int TN, int Threads>
void launch_gemm_depth(const LaunchPlan &p, const Word *a, const Word *b, Word *out, mcStream_t stream) {
    if (p.tile_k == 32) launch_gemm_tile<TM, TN, Threads, 32>(p, a, b, out, stream);
    else launch_gemm_tile<TM, TN, Threads, 64>(p, a, b, out, stream);
}

template<int TM, int TN>
int launch_gemm_threads(const LaunchPlan &p, const Word *a, const Word *b, Word *out, mcStream_t stream) {
    if (p.threads == 128) launch_gemm_depth<TM, TN, 128>(p, a, b, out, stream);
    else if (p.threads == 256) launch_gemm_depth<TM, TN, 256>(p, a, b, out, stream);
    else if (p.threads == 512) launch_gemm_depth<TM, TN, 512>(p, a, b, out, stream);
    else return -50;
    return int(mcGetLastError());
}

template<int TM>
int launch_gemm_width(const LaunchPlan &p, const Word *a, const Word *b, Word *out, mcStream_t stream) {
    if (p.tile_n == 64) return launch_gemm_threads<TM, 64>(p, a, b, out, stream);
    if (p.tile_n == 128) return launch_gemm_threads<TM, 128>(p, a, b, out, stream);
    if (p.tile_n == 256) return launch_gemm_threads<TM, 256>(p, a, b, out, stream);
    return -50;
}

template<int Threads, int Splits>
int launch_gqa(const LaunchPlan &p, const Word *q, const Word *k, const Word *v,
               float *workspace, Word *out, mcStream_t stream) {
    const unsigned shared_bytes = p.stages * 2 * GqaPanel * GqaWidth * sizeof(Word)
                                + p.tile_m * GqaPanel * sizeof(float);
    if (p.use_bsm)
        op6_gqa_decode_main<Threads, Splits, true><<<p.grid, Threads, shared_bytes, stream>>>(
            q, k, v, workspace, out, p.stages, p.deferred);
    else
        op6_gqa_decode_main<Threads, Splits, false><<<p.grid, Threads, shared_bytes, stream>>>(
            q, k, v, workspace, out, p.stages, p.deferred);
    if constexpr (Splits > 1) {
        const int rc = int(mcGetLastError());
        if (rc) return rc;
        op6_gqa_decode_combine<Splits><<<p.second_grid, p.second_threads, 0, stream>>>(workspace, out);
    }
    return int(mcGetLastError());
}

template<int Threads>
int launch_gqa_splits(const LaunchPlan &p, const Word *q, const Word *k, const Word *v,
                      float *workspace, Word *out, mcStream_t stream) {
    if (p.split_k == 1) return launch_gqa<Threads, 1>(p, q, k, v, workspace, out, stream);
    if (p.split_k == 4) return launch_gqa<Threads, 4>(p, q, k, v, workspace, out, stream);
    if (p.split_k == 8) return launch_gqa<Threads, 8>(p, q, k, v, workspace, out, stream);
    return -60;
}

int launch_mma(int op, const LaunchPlan &p, const void *a, const void *b, const void *c,
               void *workspace, void *out, mcStream_t stream) {
    const auto *input = static_cast<const Word *>(a);
    const auto *weight = static_cast<const Word *>(b);
    auto *result = static_cast<Word *>(out);
    if (p.vec_bytes != 16 || (p.stages != 1 && p.stages != 2)) return -10 * op;
    if (op == 5 && p.accumulation == 3 && p.tile_m == 32 && p.tile_n == 64 && p.tile_k == 256 &&
        p.threads == 256 && p.stages == 1 && p.use_bsm && p.segment_panels > 0) {
        op5_gemm_cta_split<<<p.grid, p.threads, 65536, stream>>>(input, weight, result, p.segment_panels);
        return int(mcGetLastError());
    }
    if (op == 5 && p.split_k == 1 && p.accumulation >= 0 && p.accumulation <= 2 &&
        (p.tile_k == 32 || p.tile_k == 64)) {
        if (p.tile_m == 64) return launch_gemm_width<64>(p, input, weight, result, stream);
        if (p.tile_m == 128) return launch_gemm_width<128>(p, input, weight, result, stream);
    }
    if (op == 6 && (p.tile_m == 7 || p.tile_m == 8) && p.tile_n == GqaPanel && p.tile_k == GqaWidth) {
        const auto *v = static_cast<const Word *>(c);
        auto *ws = static_cast<float *>(workspace);
        if (p.threads == 128) return launch_gqa_splits<128>(p, input, weight, v, ws, result, stream);
        if (p.threads == 256) return launch_gqa_splits<256>(p, input, weight, v, ws, result, stream);
    }
    return -10 * op;
}

} // namespace ex_dag_r3

extern "C" int ex_r3_launch(int op, const ex_dag_r3::LaunchPlan *plan,
                            const void *a, const void *b, const void *c, void *aux_out,
                            void *workspace, void *out, void *stream_raw) {
    mcStream_t stream = static_cast<mcStream_t>(stream_raw);
    if (op <= 4)
        return ex_dag_r3::launch_simt(op, *plan, a, b, c, aux_out, workspace, out, stream);
    return ex_dag_r3::launch_mma(op, *plan, a, b, c, workspace, out, stream);
}
