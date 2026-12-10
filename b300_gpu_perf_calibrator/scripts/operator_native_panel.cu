// C550 wave64 BF16 GEMM. The generated bindings instantiate saved strategy parameters.
#include <mc_runtime.h>
#include <cstdint>
#include <type_traits>

using Word = uint16_t;
using Vector16 = unsigned int __attribute__((ext_vector_type(4)));
using Pair = int __attribute__((ext_vector_type(2)));
using Acc = float __attribute__((ext_vector_type(4)));

enum DotAccumulation {
    MatrixCarry, VectorCarry, CompensatedVectorCarry, FourProductMma, SingleProductMma
};

__device__ Acc add_compensated(Acc sum, Acc term, Acc& correction) {
    Acc corrected = term - correction;
    Acc next = sum + corrected;
    correction = (next - sum) - corrected;
    return next;
}

// A lane supplies four K words. The four 16-lane groups supply the other K positions.
// Partitioning just the left operand preserves each product once across the MMA calls.
template<int LaneGroups>
__device__ Acc accumulate_masked_k(Pair a, Pair b, Acc sum, Acc& correction) {
    const int k_group = (threadIdx.x % 64) / 16;
    #pragma unroll
    for (int group = 0; group < LaneGroups; ++group) {
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            Pair masked = {};
            if (LaneGroups == 1 || group == k_group) {
                const unsigned keep = 0xffffu << (16 * (word % 2));
                masked[word / 2] = unsigned(a[word / 2]) & keep;
            }
            Acc zero = {};
            Acc partial = __builtin_mxc_mma_16x16x16bf16(masked, b, zero);
            sum = add_compensated(sum, partial, correction);
        }
    }
    return sum;
}

template<int Mode>
__device__ Acc accumulate_bf16(Pair a, Pair b, Acc sum, Acc& rounding_error) {
    if constexpr (Mode == MatrixCarry) {
        return __builtin_mxc_mma_16x16x16bf16(a, b, sum);
    } else if constexpr (Mode == FourProductMma || Mode == SingleProductMma) {
        return accumulate_masked_k<Mode == FourProductMma ? 1 : 4>(a, b, sum, rounding_error);
    } else {
        // The matrix unit only reduces one K fragment. Carry the longer sum in
        // vector FP32 and optionally restore the bits lost by the preceding add.
        Acc zero = {};
        Acc partial = __builtin_mxc_mma_16x16x16bf16(a, b, zero);
        if constexpr (Mode == CompensatedVectorCarry) {
            return add_compensated(sum, partial, rounding_error);
        }
        return sum + partial;
    }
}

// A BSM instruction may take its global address separately in every lane.
__device__ __align__(16) Word bsm_zero_vector[8] = {};

template<int Vectors, bool Xor>
__device__ int source_vector(int row, int physical_vector) {
    // Permute source vectors within each row. The shared destination stays linear.
    constexpr int stripe_mask = (Vectors & -Vectors) - 1;
    return physical_vector ^ (Xor ? (row & stripe_mask) : 0);
}

template<int Rows, int Width, int Threads, bool Xor, bool Direct, bool SkipEmptyFragments = false,
         int LiveRows = -1, int StaticK = 0>
__device__ void fill_panel(const Word* src, Word* shared, int first_row,
                           int first_k, int logical_rows, int total_k,
                           int first_vector = threadIdx.x) {
    constexpr int vectors = Width / 8;
    for (int i = first_vector; i < Rows * vectors; i += Threads) {
        if constexpr (Direct && LiveRows >= 0 && StaticK > 0 && StaticK % 8 == 0) {
            // A row-aligned full panel has the same fast path even when the
            // last K panel is partial. Its fallback below checks each tail vector.
            if (StaticK % Width == 0 || first_k + Width <= StaticK) {
                constexpr int padded_live_rows = (LiveRows + 15) / 16 * 16;
                if constexpr (padded_live_rows < Rows) {
                    if ((i / 64) * 64 / vectors >= padded_live_rows) continue;
                }
                const int row = i / vectors;
                const int col = first_k + 8 * source_vector<vectors, Xor>(row, i % vectors);
                const long long address = static_cast<long long>(first_row + row) * StaticK + col;
                const Word* from;
                if constexpr (LiveRows < Rows) {
                    from = row < LiveRows ? src + address : bsm_zero_vector;
                } else from = src + address;
                __builtin_mxc_ldg_b128_bsm(shared + 8 * i, const_cast<Word*>(from), 0, -1, true, true, false, true);
                continue;
            }
        }
        if constexpr (SkipEmptyFragments) {
            // Only whole waves may skip a BSM. Keep every lane participating
            // in the last live 16-row fragment, including its zero-filled lanes.
            const int first_wave_row = (i / 64) * 64 / vectors;
            const int live_rows = ((logical_rows - first_row + 15) / 16) * 16;
            if (first_wave_row >= live_rows) continue;
        }
        int row = i / vectors;
        int col = first_k + 8 * source_vector<vectors, Xor>(row, i % vectors);
        Word* dest = shared + 8 * i;
        if constexpr (Direct) {
            const bool boundary = first_row + Rows > logical_rows || first_k + Width > total_k;
            if (boundary && total_k % 8 == 0) {
                // BSM reads the shared base from the first active lane. If lane 0 is
                // masked, every subsequent store can move by that lane's byte offset.
                // Issue the complete wave and supply zeros for whole vectors outside the matrix.
                const bool valid = first_row + row < logical_rows && col + 7 < total_k;
                const Word* from = valid ? src + static_cast<long long>(first_row + row) * total_k + col
                                         : bsm_zero_vector;
                __builtin_mxc_ldg_b128_bsm(dest, const_cast<Word*>(from), 0, -1, true, true, false, true);
                continue;
            }
        }
        if (first_row + row < logical_rows && col + 7 < total_k && total_k % 8 == 0) {
            const Word* source = src + static_cast<long long>(first_row + row) * total_k + col;
            auto global = reinterpret_cast<Vector16*>(const_cast<Word*>(source));
            if constexpr (Direct)
                __builtin_mxc_ldg_b128_bsm(dest, global, 0, -1, true, true, false, true);
            else
                *reinterpret_cast<Vector16*>(dest) = *global;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                dest[j] = first_row + row < logical_rows && col + j < total_k
                        ? src[static_cast<long long>(first_row + row) * total_k + col + j] : 0;
        }
    }
}

template<int Width, bool Xor>
__device__ Pair operand(const Word* base, int row, int k) {
    const int physical = 8 * source_vector<Width / 8, Xor>(row, k / 8) + k % 8;
    return *reinterpret_cast<const Pair*>(base + row * Width + physical);
}

template<int TileK, int StaticK, bool MaskEmpty>
__host__ __device__ constexpr int live_panel_depth(int panel, int k) {
    if constexpr (!MaskEmpty || (StaticK > 0 && StaticK % TileK == 0)) return TileK;
    const int remaining = (StaticK > 0 ? StaticK : k) - panel * TileK;
    return remaining < TileK ? remaining : TileK;
}

// Each wave owns a Cartesian subset of a CTA's output fragments. For a single
// K step it can reuse one packed A across all its columns and B across its rows.
template<int TK, bool Xor, int RowGroups, int ColGroups, int RowFragments, int ColFragments,
         int LiveM, int LiveN, int AccumulationMode, int Count>
__device__ void consume_fragment_grid(const Word* a, const Word* b, int owner, int lane,
                                      int origin_m, int origin_n, int m, int n, int panel_depth, Acc (&acc)[Count],
                                      Acc (&errors)[Count]) {
    constexpr int local_rows = (RowFragments + RowGroups - 1) / RowGroups;
    constexpr int local_cols = (ColFragments + ColGroups - 1) / ColGroups;
    static_assert(local_rows * local_cols <= Count);
    const int first_row = owner / ColGroups;
    const int first_col = owner % ColGroups;
    auto active_row = [&](int row) {
        if constexpr (LiveM >= 0) return row * 16 < LiveM;
        return origin_m + row * 16 < m;
    };
    auto active_col = [&](int col) {
        if constexpr (LiveN >= 0) return col * 16 < LiveN;
        return origin_n + col * 16 < n;
    };
    if (!active_row(first_row) || !active_col(first_col)) return;

    #pragma unroll
    for (int kk = 0; kk < TK; kk += 16) {
        if (kk >= panel_depth) break;
        const int subk = kk + (lane / 16) * 4;
        Pair b_register[local_cols];
        #pragma unroll
        for (int j = 0; j < local_cols; ++j) {
            const int col = first_col + j * ColGroups;
            if (col < ColFragments && active_col(col))
                b_register[j] = operand<TK, Xor>(b, col * 16 + lane % 16, subk);
        }
        #pragma unroll
        for (int i = 0; i < local_rows; ++i) {
            const int row = first_row + i * RowGroups;
            if (row >= RowFragments || !active_row(row)) continue;
            Pair a_register = operand<TK, Xor>(a, row * 16 + lane % 16, subk);
            #pragma unroll
            for (int j = 0; j < local_cols; ++j) {
                const int col = first_col + j * ColGroups;
                if (col < ColFragments && active_col(col)) {
                    const int index = i * local_cols + j;
                    acc[index] = accumulate_bf16<AccumulationMode>(
                        a_register, b_register[j], acc[index], errors[index]);
                }
            }
        }
    }
}

// Each wave MMA fragment consumes four consecutive BF16 elements per lane.
// Two neighboring lane groups read the same aligned 16 B vector and select
// opposite halves. This path never stages its inputs in shared memory.
__device__ Pair global_fragment(const Word* matrix, long long row, bool row_valid,
                                int k0, int total_k) {
    Pair fragment = {};
    if (!row_valid || k0 >= total_k) return fragment;
    const int vector_start = k0 & ~7;
    const long long first = row * total_k + vector_start;
    if ((first & 7) == 0 && vector_start + 8 <= total_k) {
        const auto* ptr = reinterpret_cast<const volatile Vector16*>(matrix + first);
        Vector16 v = *ptr;
        const int half = (k0 & 4) / 2;
        fragment[0] = v[half];
        fragment[1] = v[half + 1];
    } else {
        // An incomplete or unaligned row uses only its legal BF16 elements.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (k0 + i < total_k) {
                const unsigned x = matrix[row * total_k + k0 + i];
                fragment[i / 2] = static_cast<unsigned>(fragment[i / 2]) | (x << (16 * (i % 2)));
            }
        }
    }
    return fragment;
}

enum PanelMove { RegisterToShared, DirectToShared, DirectToRegisters };

__device__ Word round_bf16(float a) {
    union {float f; unsigned u;} bits = {a};
    if ((bits.u & 0x7fffffffU) > 0x7f800000U) return (bits.u >> 16) | 0x40U;
    return (bits.u + 0x7fffU + ((bits.u >> 16) & 1U)) >> 16;
}

__device__ float expand_bf16(Word value) {
    union { unsigned bits; float number; } word = {static_cast<unsigned>(value) << 16};
    return word.number;
}

// Transpose each four-lane group of four BF16 outputs from MMA ownership to
// store ownership. Two butterfly exchanges turn four strided scalar stores
// per lane into one aligned 64-bit global store across four adjacent columns.
using FourWords = Word __attribute__((ext_vector_type(4)));

__device__ unsigned pack_bf16(Word low, Word high) {
    return unsigned(low) | (unsigned(high) << 16);
}

__device__ FourWords transpose_store_fragment(Acc values, int lane) {
    unsigned even = pack_bf16(round_bf16(values[0]), round_bf16(values[2]));
    unsigned odd = pack_bf16(round_bf16(values[1]), round_bf16(values[3]));
    bool right = lane & 1;
    unsigned peer = __shfl_xor(right ? even : odd, 1, 64);
    unsigned lower = right ? pack_bf16(peer, odd) : pack_bf16(even, peer);
    unsigned upper = right ? pack_bf16(peer >> 16, odd >> 16) : pack_bf16(even >> 16, peer >> 16);
    bool bottom = lane & 2;
    peer = __shfl_xor(bottom ? lower : upper, 2, 64);
    unsigned left_pair = bottom ? peer : lower;
    unsigned right_pair = bottom ? upper : peer;
    return FourWords{Word(left_pair), Word(left_pair >> 16), Word(right_pair), Word(right_pair >> 16)};
}

enum PanelEpilogue { Identity, Rectify, ScaleHalf, AddChannel, SubtractRowRelu };

template<int Operation>
__device__ Word pointwise(Word rounded, const Word* channel, int col, int row = 0) {
    if constexpr (Operation == ScaleHalf)
        return round_bf16(expand_bf16(rounded) * 0.5f);
    if constexpr (Operation == AddChannel)
        return round_bf16(expand_bf16(rounded) + expand_bf16(channel[col]));
    if constexpr (Operation == SubtractRowRelu) {
        const Word difference = round_bf16(expand_bf16(rounded) - expand_bf16(channel[row]));
        return expand_bf16(difference) < 0.f ? 0 : difference;
    }
    if constexpr (Operation == Rectify)
        return expand_bf16(rounded) < 0.f ? 0 : rounded;
    return rounded;
}

// One aligned 16 B shared read supplies two MMA operands. Both matrices use
// the same K permutation: quarters read k=0..7,8..15,16..23,24..31, then
// select the low or high four BF16 values for each MMA. No lane shuffle.
template<int Width, bool Xor>
__device__ Vector16 packed_k_pair(const Word* matrix, int row, int k) {
    const int vector = source_vector<Width / 8, Xor>(row, k / 8);
    return *reinterpret_cast<const Vector16*>(matrix + row * Width + vector * 8);
}

template<int TK, bool Xor, int ColumnFragments, int BPeriod, int AccumulationMode,
         int Count, typename TileIndex, typename Active>
__device__ void consume_packed_fragments(const Word* a, const Word* b, int lane,
                                         int panel_depth, TileIndex tile_index, Active active,
                                         Acc (&sums)[Count], Acc (&errors)[Count]) {
    static_assert(TK % 32 == 0);
    constexpr int kept = BPeriod < Count ? BPeriod : Count;
    #pragma unroll
    for (int kk = 0; kk < TK; kk += 32) {
        if (kk >= panel_depth) break;
        const int subk = kk + (lane / 16) * 8;
        Vector16 av = {};
        Vector16 bv[kept];
        int previous_row = -1;
        #pragma unroll
        for (int f = 0; f < Count; ++f) {
            const int tile = tile_index(f);
            if (!active(tile)) continue;
            const int row = tile / ColumnFragments;
            if (row != previous_row) {
                av = packed_k_pair<TK, Xor>(a, row * 16 + lane % 16, subk);
                previous_row = row;
            }
            if (f < kept)
                bv[f] = packed_k_pair<TK, Xor>(b, (tile % ColumnFragments) * 16 + lane % 16, subk);
            const Vector16 bb = bv[f % kept];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const Pair x = {int(av[2*h]), int(av[2*h+1])};
                const Pair w = {int(bb[2*h]), int(bb[2*h+1])};
                sums[f] = accumulate_bf16<AccumulationMode>(x, w, sums[f], errors[f]);
            }
        }
    }
}

template<int TM, int TN, int TK, int Threads, int Stages, int Group, bool Xor, int Move, int Epilogue,
         int StaticM = 0, int StaticN = 0, int StaticK = 0, bool SharedPost = false, bool PingPong = false,
         int PostMapping = 0, bool StageChannel = false, bool MaskEmptyFragments = false>
__global__ void native_panel(const Word* x, const Word* w, Word* out, int dynamic_m, int dynamic_n, int dynamic_k, const Word* channel = nullptr) {
    // Every binding launches this specialization with Threads threads per block.
    const auto launched_thread = threadIdx.x;
    __builtin_assume(launched_thread < Threads);
    const int m = StaticM ? StaticM : dynamic_m;
    const int n = StaticN ? StaticN : dynamic_n;
    const int k = StaticK ? StaticK : dynamic_k;
    constexpr int wave_size = 64, waves = Threads / wave_size;
    constexpr int rm = (TM + 15) / 16, cn = (TN + 15) / 16;
    constexpr int rows = rm * 16, cols = cn * 16;
    static_assert(TK % 16 == 0 && Stages >= 1);
    constexpr int stride = (rows + cols) * TK;
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    Word* panels = reinterpret_cast<Word*>(shared_bytes);

    const int blocks_m = (m + TM - 1) / TM, blocks_n = (n + TN - 1) / TN;
    const int first_m = (blockIdx.x / (Group * blocks_n)) * Group;
    const int group_rows = min(Group, blocks_m - first_m);
    const int in_group = blockIdx.x % (Group * blocks_n);
    const int origin_m = (first_m + in_group % group_rows) * TM, origin_n = (in_group / group_rows) * TN;
    const int warp = threadIdx.x / wave_size, lane = threadIdx.x % wave_size;
    // Both groups own complete accumulator fragments. In a ping-pong
    // schedule the lower group issues its half of the next panel before MMA
    // while the upper group computes first and issues its half afterwards.
    constexpr int half_waves = (waves + 1) / 2;
    const bool early_loader = warp < half_waves;
    const int owner = PingPong && waves % 2 == 0
                    ? (warp % half_waves) * 2 + warp / half_waves : warp;
    constexpr int fragments = (rm * cn + waves - 1) / waves;
    constexpr int owner_rows = 0;  // The grouped-panel binding can supply a rectangular owner grid.
    constexpr int row_groups = owner_rows ? owner_rows : 1;
    constexpr int col_groups = waves / row_groups;
    constexpr int local_columns = (cn + col_groups - 1) / col_groups;
    auto fragment_index = [&](int f) {
        if constexpr (owner_rows > 0) {
            const int r = owner / col_groups + (f / local_columns) * row_groups;
            const int c = owner % col_groups + (f % local_columns) * col_groups;
            return r < rm && c < cn ? r * cn + c : rm * cn;
        }
        return owner + f * waves;
    };
    Acc accum[fragments] = {};
    Acc rounding_errors[fragments] = {};
    const int trips = (k + TK - 1) / TK;
    constexpr bool specialize_edge = false;
    constexpr int accumulation_mode = MatrixCarry;
    auto reduce = [&](auto height, auto width) {
    constexpr int live_m = decltype(height)::value, live_n = decltype(width)::value;
    auto needs_mma = [&](int tile) {
        if constexpr (live_m >= 0 && live_n >= 0)
            return tile < rm * cn && (tile / cn) * 16 < live_m && (tile % cn) * 16 < live_n;
        if constexpr (MaskEmptyFragments) {
            const int first_row = origin_m + (tile / cn) * 16;
            const int first_col = origin_n + (tile % cn) * 16;
            return tile < rm * cn && first_row < m && first_col < n;
        }
        return tile < rm * cn;
    };
    auto load = [&](int trip) {
        Word* slot = panels + (trip % Stages) * stride;
        fill_panel<rows, TK, Threads, Xor, Move == DirectToShared, MaskEmptyFragments, live_m, StaticK>(
            x, slot, origin_m, trip * TK, min(m, origin_m + TM), k);
        fill_panel<cols, TK, Threads, Xor, Move == DirectToShared, MaskEmptyFragments, live_n, StaticK>(
            w, slot + rows * TK, origin_n, trip * TK, min(n, origin_n + TN), k);
    };
    if constexpr (Move == DirectToRegisters) {
        for (int trip = 0; trip < trips; ++trip) {
            #pragma unroll
            for (int f = 0; f < fragments; ++f) {
                const int tile = fragment_index(f);
                if (needs_mma(tile)) {
                    const int ar = (tile / cn) * 16 + lane % 16;
                    const int br = (tile % cn) * 16 + lane % 16;
                    const int arow = origin_m + ar, brow = origin_n + br;
                    #pragma unroll
                    for (int kk = 0; kk < TK; kk += 16) {
                        if constexpr (MaskEmptyFragments) {
                            if (trip * TK + kk >= k) continue;
                        }
                        const int subk = trip * TK + kk + (lane / 16) * 4;
                        Pair av = global_fragment(x, arow, ar < TM && arow < m, subk, k);
                        Pair bv = global_fragment(w, brow, br < TN && brow < n, subk, k);
                        accum[f] = accumulate_bf16<accumulation_mode>(av, bv, accum[f], rounding_errors[f]);
                    }
                }
            }
        }
    } else {
        for (int preload = 0; preload < min(trips, Stages - 1); ++preload) load(preload);
        for (int trip = 0; trip < trips; ++trip) {
            if constexpr (Stages == 1) load(trip);
            __builtin_mxc_arrive(64);
            __syncthreads();
            if constexpr (Stages > 1) {
                if ((!PingPong || early_loader) && trip + Stages - 1 < trips) load(trip + Stages - 1);
            }
            const Word* a = panels + (trip % Stages) * stride;
            const Word* b = a + rows * TK;
            #pragma unroll
            for (int f = 0; f < fragments; ++f) {
                const int tile = fragment_index(f);
                if (needs_mma(tile)) {
                    #pragma unroll
                    for (int kk = 0; kk < TK; kk += 16) {
                        if constexpr (MaskEmptyFragments) {
                            if (trip * TK + kk >= k) continue;
                        }
                        const int subk = kk + (lane / 16) * 4;
                        Pair av = operand<TK, Xor>(a, (tile / cn) * 16 + lane % 16, subk);
                        Pair bv = operand<TK, Xor>(b, (tile % cn) * 16 + lane % 16, subk);
                        accum[f] = accumulate_bf16<accumulation_mode>(av, bv, accum[f], rounding_errors[f]);
                    }
                }
            }
            if constexpr (PingPong && Stages > 1) {
                if (!early_loader && trip + Stages - 1 < trips) load(trip + Stages - 1);
            }
            if constexpr (Stages == 1) __syncthreads();
        }
    }
    // End of the K reduction; the accumulator tile is owned by this CTA.
    };
    if constexpr (specialize_edge && StaticM > 0 && StaticN > 0) {
        auto select_width = [&](auto height) {
            if constexpr (StaticN % TN) {
                if (origin_n + TN > n) {
                    reduce(height, std::integral_constant<int, StaticN % TN>{});
                    return;
                }
            }
            reduce(height, std::integral_constant<int, TN>{});
        };
        if constexpr (StaticM % TM) {
            if (origin_m + TM > m) select_width(std::integral_constant<int, StaticM % TM>{});
            else select_width(std::integral_constant<int, TM>{});
        } else {
            select_width(std::integral_constant<int, TM>{});
        }
    } else {
        reduce(std::integral_constant<int, -1>{}, std::integral_constant<int, -1>{});
    }
    if constexpr (SharedPost && Move != DirectToRegisters) __syncthreads();  // All MMA operand reads must finish before reusing shared memory.
    // Mapping 1 reads back on the original MMA owner; mapping 2 remaps to consecutive
    // thread IDs. Both controls force identical physical shared stores and reads.
    volatile Word* handoff = panels;
    Word* staged_channel = panels + TM * TN;
    if constexpr (StageChannel) {
        static_assert(SharedPost && Epilogue == AddChannel);
        for (int j = threadIdx.x; j < TN; j += Threads)
            if (origin_n + j < n) staged_channel[j] = channel[origin_n + j];
    }
    #pragma unroll
    for (int f = 0; f < fragments; ++f) {
        const int tile = fragment_index(f);
        if constexpr (PostMapping == 3 && !SharedPost && Epilogue == Identity) {
            FourWords values = transpose_store_fragment(accum[f], lane);
            const int i = (tile / cn) * 16 + (lane / 16) * 4 + (lane % 4);
            const int j = (tile % cn) * 16 + ((lane % 16) & ~3);
            const int row = origin_m + i, col = origin_n + j;
            if (tile < rm * cn && i < TM && row < m && j < TN && col < n) {
                Word* dst = out + static_cast<long long>(row) * n + col;
                if (j + 4 <= TN && col + 4 <= n && reinterpret_cast<uintptr_t>(dst) % sizeof(FourWords) == 0) {
                    *reinterpret_cast<FourWords*>(dst) = values;
                } else {
                    #pragma unroll
                    for (int u = 0; u < 4; ++u)
                        if (j + u < TN && col + u < n) dst[u] = values[u];
                }
            }
            continue;
        }
        const int j = (tile % cn) * 16 + lane % 16;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int i = (tile / cn) * 16 + (lane / 16) * 4 + h;
            if (tile < rm * cn && i < TM && j < TN && origin_m + i < m && origin_n + j < n) {
                float value = accum[f][h];
                const Word rounded = round_bf16(value);
                if constexpr (SharedPost && PostMapping != 0)
                    handoff[i * TN + j] = rounded;
                else if constexpr (SharedPost)
                    panels[i * TN + j] = rounded;
                else
                    out[static_cast<long long>(origin_m + i) * n + origin_n + j] =
                        pointwise<Epilogue>(rounded, channel, origin_n + j, origin_m + i);
            }
        }
    }
    if constexpr (SharedPost) {
        __syncthreads();
        auto finish = [&](int i, int j) {
            const int row = origin_m + i, col = origin_n + j;
            if (i < TM && j < TN && row < m && col < n) {
                Word value;
                if constexpr (PostMapping != 0) value = handoff[i * TN + j];
                else value = panels[i * TN + j];
                if constexpr (StageChannel)
                    out[static_cast<long long>(row) * n + col] = pointwise<Epilogue>(value, staged_channel, j);
                else
                    out[static_cast<long long>(row) * n + col] = pointwise<Epilogue>(value, channel, col, row);
            }
        };
        if constexpr (PostMapping == 1) {
            #pragma unroll
            for (int f = 0; f < fragments; ++f) {
                const int tile = fragment_index(f);
                if (tile < rm * cn) {
                    const int j = (tile % cn) * 16 + lane % 16;
                    #pragma unroll
                    for (int h = 0; h < 4; ++h)
                        finish((tile / cn) * 16 + (lane / 16) * 4 + h, j);
                }
            }
        } else {
            for (int index = threadIdx.x; index < TM * TN; index += Threads)
                finish(index / TN, index % TN);
        }
    }
}

// Each lane processes a small contiguous vector. The host passes the length and
// stride of the launched grid as arguments, just as it passes the panel dimensions.
template<int Operation, int Threads, int Elements>
__global__ void separate_epilogue(const Word* in, const Word* channel, Word* out,
                                  int n, int size, int grid_stride) {
    for (int base = (blockIdx.x * Threads + threadIdx.x) * Elements;
         base < size; base += grid_stride) {
        #pragma unroll
        for (int i = 0; i < Elements; ++i) {
            if (base + i < size)
                out[base + i] = pointwise<Operation>(in[base + i], channel, (base + i) % n, (base + i) / n);
        }
    }
}

#ifndef C550_PANEL_DEVICE_ONLY
#include "native_panel_bindings.inc"
#endif
