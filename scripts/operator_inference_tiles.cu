// Row reductions with an optional register-resident multiply before the sum.
#include "operator_diverse_tiles.cu"
#include "operator_inference_maps.cuh"

template<bool Dot>
__device__ float combine_values(float left, float right) {
    if constexpr (Dot) return left + right;
    return isnan(left) ? left : (isnan(right) ? right : fmaxf(left, right));
}

template<int M, int N, int Rows, int Chunk, int Threads, int V, bool Dot>
__global__ void inference_reduce(const void* a, const void* b, const void*, float* output) {
    constexpr int waves = Threads / 64;
    constexpr int groups = row_groups_per_cta(Rows, waves);
    constexpr int per_row = waves / groups;
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int group = wave / per_row;
    const int start = (64 * (wave % per_row) + lane) * V;
    const float* left = static_cast<const float*>(a);
    const float* right = static_cast<const float*>(b);
    __shared__ float partial[waves];
    for (int batch = 0; batch < Rows; batch += groups) {
        const int row = blockIdx.x * Rows + batch + group;
        bool live = row < M && batch + group < Rows;
        float value = Dot ? 0.0f : -INFINITY;
        if (live) {
            for (int panel = 0; panel < N; panel += Chunk) {
                for (int i = start; i < Chunk && panel+i < N; i += 64*per_row*V) {
                    int count = min(V, min(N-panel-i, Chunk-i));
                    int at = row*N + panel+i;
                    auto x = read_pack<V>(left+at, count);
                    Pack<V> y{};
                    if constexpr (Dot) y = read_pack<V>(right+at, count);
                    for (int j = 0; j < count; ++j) {
                        float item = Dot ? x.value[j]*y.value[j] : x.value[j];
                        value = combine_values<Dot>(value, item);
                    }
                }
            }
        }
        for (int offset = 32; offset; offset /= 2) {
            union { float f; int i; } other{value};
            other.i = __shfl_xor(other.i, offset, 64);
            value = combine_values<Dot>(value, other.f);
        }
        if constexpr (per_row > 1) {
            if (lane == 0) partial[wave] = value;
            __syncthreads();
            if (wave % per_row == 0 && lane == 0)
                for (int w = 1; w < per_row; ++w)
                    value = combine_values<Dot>(value, partial[wave+w]);
            __syncthreads();
        }
        if (live && lane == 0 && wave % per_row == 0) output[row] = value;
    }
}
// Numeric encodings map monotonically onto unsigned keys. A single canonical
// NaN above +infinity propagates through the same max tree as finite values.
__device__ unsigned value_max_key(float value) {
    union { float f; unsigned u; } bits{value};
    const unsigned sign_mask = (0u - (bits.u >> 31)) | 0x80000000u;
    const unsigned ordered = bits.u ^ sign_mask;
    return (bits.u & 0x7fffffffu) > 0x7f800000u ? 0xffffffffu : ordered;
}

__device__ float value_from_max_key(unsigned key) {
    const unsigned sign_mask = ((key >> 31) - 1u) | 0x80000000u;
    union { unsigned u; float f; } bits{key ^ sign_mask};
    return bits.f;
}

template<int Rows, int Cols, int Waves, int V, int... Layout>
__global__ void wave_value_max(const void* input, const void*, const void*, float* output) {
    const int row = blockIdx.x * Waves + threadIdx.x / 64;
    if (row >= Rows) return;
    const int lane = threadIdx.x % 64;
    const float* src = static_cast<const float*>(input) + row_address<Cols, Layout...>(row);
    constexpr int packs = Cols / V;
    unsigned best = 0x007fffffu;  // ordered -infinity
    #pragma unroll
    for (int pack = lane; pack < packs; pack += 64) {
        const auto values = *reinterpret_cast<const volatile FP32AlignedRowVector<V>*>(src + pack * V);
        #pragma unroll
        for (int j = 0; j < V; ++j) best = max(best, value_max_key(values[j]));
    }
    if (lane < Cols % V) {
        const float tail = reinterpret_cast<const volatile float*>(src)[packs * V + lane];
        best = max(best, value_max_key(tail));
    }
    #pragma unroll
    for (int step = 32; step; step >>= 1) {
        const unsigned neighbor = __shfl_xor(best, step, 64);
        best = max(best, neighbor);
    }
    if (lane == 0) output[row] = value_from_max_key(best);
}

#include "inference_bindings.inc"
