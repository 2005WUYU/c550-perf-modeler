// Reuse the measured C550 wave reductions and aligned-pack fallback.
#include "operator_diverse_tiles.cu"
#include <type_traits>

template<int M, int N, int Rows, int Cols, int Threads, int V, bool Flat, bool Gated>
__global__ void mixed_activation(const float* x, const float* up, float* out) {
    constexpr int groups_per_row = (N + V - 1) / V;
    constexpr int groups_per_tile_row = (Cols + V - 1) / V;
    constexpr int tiles_n = (N + Cols - 1) / Cols;
    const int tile_row = blockIdx.x / tiles_n * Rows;
    const int tile_col = blockIdx.x % tiles_n * Cols;
    const int groups = Flat ? Threads : Rows * groups_per_tile_row;
    for (int group = threadIdx.x; group < groups; group += Threads) {
        const int linear = blockIdx.x * Threads + group;
        const int row = Flat ? linear / groups_per_row : tile_row + group / groups_per_tile_row;
        const int col = Flat ? linear % groups_per_row * V : tile_col + group % groups_per_tile_row * V;
        const int count = min(V, Flat ? N - col : min(N - col, tile_col + Cols - col));
        if (row >= M || count <= 0) continue;
        auto values = read_pack<V>(x + row * N + col, count);
        Pack<V> factors{};
        if constexpr (Gated) factors = read_pack<V>(up + row * N + col, count);
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            if (v >= count) continue;
            const float value = values.value[v];
            if constexpr (Gated) {
                const float silu = value / (1.f + expf(-value));
                values.value[v] = silu * factors.value[v];
            } else {
                const float positive = value < 0.f ? 0.f : value;
                values.value[v] = positive * positive;
            }
        }
        float* dst = out + row * N + col;
        if (count == V && reinterpret_cast<uintptr_t>(dst) % alignof(Pack<V>) == 0)
            *reinterpret_cast<Pack<V>*>(dst) = values;
        else
            for (int v = 0; v < count; ++v) dst[v] = values.value[v];
    }
}

struct IndexedValue {
    float value;
    int64_t index;
};

__device__ IndexedValue first_max(IndexedValue a, IndexedValue b) {
    const bool nan_a = __builtin_isnan(a.value), nan_b = __builtin_isnan(b.value);
    if (nan_a != nan_b) return nan_b ? b : a;
    if ((nan_a && nan_b) || a.value == b.value) return b.index < a.index ? b : a;
    return b.value > a.value ? b : a;
}

template<int M, int N, int Rows, int Chunk, int Threads, int V>
__global__ void indexed_row_max(const float* x, int64_t* out) {
    constexpr int waves = Threads / 64, groups = row_groups_per_cta(Rows, waves);
    constexpr int per_row = waves / groups;
    __shared__ IndexedValue partial[waves];
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int owner = (wave % per_row) * 64 + lane;
    for (int base = 0; base < Rows; base += groups) {
        const int tile_row = base + wave / per_row;
        const int row = blockIdx.x * Rows + tile_row;
        const bool valid = tile_row < Rows && row < M;
        IndexedValue best{-INFINITY, INT64_MAX};
        if (valid) {
            for (int start = 0; start < N; start += Chunk) {
                for (int col = owner * V; col < Chunk && start + col < N; col += per_row * 64 * V) {
                    const int count = min(V, min(Chunk - col, N - start - col));
                    auto values = read_pack<V>(x + row * N + start + col, count);
                    #pragma unroll
                    for (int v = 0; v < V; ++v)
                        if (v < count) best = first_max(best, {values.value[v], start + col + v});
                }
            }
        }
        for (int mask = 32; mask; mask >>= 1) {
            union {float value; int bits;} other{best.value};
            other.bits = __shfl_xor(other.bits, mask, 64);
            union { int64_t value; int words[2]; } index{best.index};
            index.words[0] = __shfl_xor(index.words[0], mask, 64);
            index.words[1] = __shfl_xor(index.words[1], mask, 64);
            best = first_max(best, {other.value, index.value});
        }
        if constexpr (per_row > 1) {
            if (lane == 0) partial[wave] = best;
            __syncthreads();
            if (wave % per_row == 0 && lane == 0 && valid) {
                for (int w = 1; w < per_row; ++w) best = first_max(best, partial[wave + w]);
                out[row] = best.index;
            }
            __syncthreads();
        } else if (lane == 0 && valid) {
            out[row] = best.index;
        }
    }
}
// An unsigned key orders all FP32 values and places every NaN above +inf.
// Both zero encodings share a key, so a tie always keeps the earliest index.
__device__ unsigned argmax_key(float x) {
    union { float value; unsigned bits; } word{x};
    const unsigned mag = word.bits & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0xffffffffu;
    if (mag == 0) return 0x80000000u;
    return word.bits ^ ((word.bits >> 31) ? 0xffffffffu : 0x80000000u);
}

template<class Index>
__device__ void update_max(unsigned& best, Index& index, float value, Index col) {
    const unsigned key = argmax_key(value);
    // A lane visits columns in increasing order.
    if (key > best) { best = key; index = col; }
}

template<long long M, long long N, int Waves, int V, long long... Layout>
__global__ void wave_indexed_max(const float* x, int64_t* out) {
    using Index = typename std::conditional<(N <= 0xffffffffLL), unsigned, unsigned long long>::type;
    constexpr Index none = ~Index(0);
    const long long row = static_cast<long long>(blockIdx.x) * Waves + threadIdx.x / 64;
    if (row >= M) return;
    long long offset = row * N;
    if constexpr (sizeof...(Layout)) {
        constexpr long long axes[] = {Layout...};
        offset = 0;
        long long coord = row;
        #pragma unroll
        for (int i = int(sizeof...(Layout)) - 2; i >= 0; i -= 2) {
            offset += (coord % axes[i]) * axes[i + 1];
            coord /= axes[i];
        }
    }
    const float* source = x + offset;
    const unsigned lane = threadIdx.x % 64;
    unsigned best = 0;
    Index index = none;
    constexpr Index packs = N / V;
    using PackIndex = typename std::conditional<(N / V < 0xffffffc0LL), unsigned, unsigned long long>::type;
    for (PackIndex pack = lane; pack < packs; pack += 64) {
        const auto values = *reinterpret_cast<const volatile FP32AlignedRowVector<V>*>(source + pack * V);
        #pragma unroll
        for (unsigned j = 0; j < V; ++j) update_max(best, index, values[j], Index(pack * V + j));
    }
    if (lane < N % V) {
        const Index col = packs * V + lane;
        update_max(best, index, reinterpret_cast<const volatile float*>(source)[col], col);
    }
    unsigned row_key = best;
    #pragma unroll
    for (int delta = 32; delta; delta /= 2) {
        unsigned peer = __shfl_xor(row_key, delta, 64);
        row_key = peer > row_key ? peer : row_key;
    }
    index = best == row_key ? index : none;
    #pragma unroll
    for (int delta = 32; delta; delta /= 2) {
        const auto low = static_cast<unsigned>(__shfl_xor(static_cast<unsigned>(index), delta, 64));
        Index peer = low;
        if constexpr (sizeof(Index) == 8) {
            const unsigned high = __shfl_xor(static_cast<unsigned>(index >> 32), delta, 64);
            peer |= static_cast<Index>(high) << 32;
        }
        index = peer < index ? peer : index;
    }
    if (lane == 0) out[row] = index;
}
#include "mixed_bindings.inc"
