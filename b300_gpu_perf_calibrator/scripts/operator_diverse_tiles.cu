// Native FP32 schedules for normalization, reduction, broadcast and gather.
#include <mc_runtime.h>
#include <cmath>
#include <cstdint>

template<int Width>
struct alignas(Width * sizeof(float)) Pack {
    float value[Width];
};

template<int Width>
__device__ Pack<Width> read_pack(const float* ptr, int count) {
    if (count >= Width && reinterpret_cast<uintptr_t>(ptr) % alignof(Pack<Width>) == 0)
        return *reinterpret_cast<const Pack<Width>*>(ptr);
    Pack<Width> result{};
    #pragma unroll
    for (int i = 0; i < Width; ++i)
        if (i < count) result.value[i] = ptr[i];
    return result;
}

template<bool Maximum>
__device__ float wave_reduce(float value, int lane_stride = 1) {
    for (int delta = 32; delta >= lane_stride; delta /= 2) {
        union { float f; int i; } other{value};
        other.i = __shfl_xor(other.i, delta, 64);
        value = Maximum ? fmaxf(value, other.f) : value + other.f;
    }
    return value;
}

template<bool Maximum, int WavesPerRow>
__device__ float row_reduce(float value, int wave, int lane, float* partials) {
    value = wave_reduce<Maximum>(value);
    if constexpr (WavesPerRow > 1) {
        if (lane == 0) partials[wave] = value;
        __syncthreads();
        float total = Maximum ? -INFINITY : 0.f;
        const int first = (wave / WavesPerRow) * WavesPerRow;
        #pragma unroll
        for (int w = 0; w < WavesPerRow; ++w)
            total = Maximum ? fmaxf(total, partials[first + w]) : total + partials[first + w];
        __syncthreads();
        return total;
    }
    return value;
}

__device__ constexpr int row_groups_per_cta(int rows, int waves) {
    // Each active row must receive an equal whole number of waves.
    for (int groups = rows < waves ? rows : waves; groups > 1; --groups)
        if (waves % groups == 0) return groups;
    return 1;
}

template<int M, int N, int Rows, int Chunk, int Threads, int V>
__global__ void row_softmax_tile(const float* x, float* out) {
    constexpr int waves = Threads / 64;
    // A wave group owns one row at a time. Excess rows are processed by the same CTA.
    constexpr int groups = row_groups_per_cta(Rows, waves);
    constexpr int per_row = waves / groups;
    constexpr int step = per_row * 64 * V;
    constexpr int slots_per_chunk = (Chunk + step - 1) / step;
    __shared__ float partials[waves];
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int first_col = ((wave % per_row) * 64 + lane) * V;

    for (int base = 0; base < Rows; base += groups) {
        const int tile_row = base + wave / per_row;
        const int row = blockIdx.x * Rows + tile_row;
        const bool valid = row < M && tile_row < Rows;
        Pack<V> cached[((N + Chunk - 1) / Chunk) * slots_per_chunk];
        float maximum = -INFINITY;
        if (valid) {
            for (int start = 0; start < N; start += Chunk) {
                for (int j = first_col; j < Chunk && start + j < N; j += step) {
                    const int count = min(V, min(Chunk - j, N - start - j));
                    auto& slot = cached[(start / Chunk) * slots_per_chunk + j / step];
                    slot = read_pack<V>(x + row * N + start + j, count);
                    for (int v = 0; v < count; ++v) maximum = fmaxf(maximum, slot.value[v]);
                }
            }
        }
        maximum = row_reduce<true, per_row>(maximum, wave, lane, partials);
        float sum = 0.f;
        if (valid) {
            for (int start = 0; start < N; start += Chunk) {
                for (int j = first_col; j < Chunk && start + j < N; j += step) {
                    const int count = min(V, min(Chunk - j, N - start - j));
                    auto& slot = cached[(start / Chunk) * slots_per_chunk + j / step];
                    for (int v = 0; v < count; ++v) {
                        slot.value[v] = expf(slot.value[v] - maximum);
                        sum += slot.value[v];
                    }
                }
            }
        }
        sum = row_reduce<false, per_row>(sum, wave, lane, partials);
        if (valid) {
            for (int start = 0; start < N; start += Chunk) {
                for (int j = first_col; j < Chunk && start + j < N; j += step) {
                    const int count = min(V, min(Chunk - j, N - start - j));
                    const auto& slot = cached[(start / Chunk) * slots_per_chunk + j / step];
                    for (int v = 0; v < count; ++v) out[row * N + start + j + v] = slot.value[v] / sum;
                }
            }
        }
    }
}

// Layout contains outer (extent, physical stride) pairs when rows are not dense.
template<int N, int... Layout>
__device__ long long row_address(int row) {
    if constexpr (sizeof...(Layout) == 0) return static_cast<long long>(row) * N;
    else {
        constexpr int dimensions[] = {Layout...};
        long long offset = 0;
        #pragma unroll
        for (int i = sizeof...(Layout) - 2; i >= 0; i -= 2) {
            offset += static_cast<long long>(row % dimensions[i]) * dimensions[i + 1];
            row /= dimensions[i];
        }
        return offset;
    }
}

// Each independent wave keeps an entire row in registers through max, exp and sum.
template<int M, int N, int Waves, int V, int... Layout>
__global__ void wave_softmax(const float* x, float* out) {
    const int row = blockIdx.x * Waves + threadIdx.x / 64;
    if (row >= M) return;
    const int lane = threadIdx.x % 64;
    constexpr int slots = (N + 64 * V - 1) / (64 * V);
    Pack<V> values[slots];
    float maximum = -INFINITY;
    #pragma unroll
    for (int part = 0; part < slots; ++part) {
        const int col = (part * 64 + lane) * V;
        if (col >= N) continue;
        const int count = min(V, N - col);
        values[part] = read_pack<V>(x + row_address<N, Layout...>(row) + col, count);
        #pragma unroll
        for (int v = 0; v < V; ++v)
            if (v < count) maximum = fmaxf(maximum, values[part].value[v]);
    }
    maximum = wave_reduce<true>(maximum);
    float sum = 0.f;
    #pragma unroll
    for (int part = 0; part < slots; ++part) {
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            if ((part * 64 + lane) * V + v < N) {
                float& value = values[part].value[v];
                value = expf(value - maximum);
                sum += value;
            }
        }
    }
    const float reciprocal = 1.f / wave_reduce<false>(sum);
    #pragma unroll
    for (int part = 0; part < slots; ++part) {
        const int col = (part * 64 + lane) * V;
        if (col >= N) continue;
        Pack<V> normalized;
        #pragma unroll
        for (int v = 0; v < V; ++v)
            if (col + v < N) normalized.value[v] = values[part].value[v] * reciprocal;
        float* dst = out + row * N + col;
        if (col + V <= N && reinterpret_cast<uintptr_t>(dst) % alignof(Pack<V>) == 0)
            *reinterpret_cast<Pack<V>*>(dst) = normalized;
        else
            for (int v = 0; v < V && col + v < N; ++v) dst[v] = normalized.value[v];
    }
}

// A plain sum/mean needs one running sum, one shuffle tree and one writer.
template<int M, int N, int Waves, int V, bool Mean, int... Layout>
__global__ void wave_sum(const float* x, float* out) {
    const int row = blockIdx.x * Waves + threadIdx.x / 64;
    if (row >= M) return;
    const int lane = threadIdx.x % 64;
    const float* source = x + row_address<N, Layout...>(row);
    float sum = 0.f;
    #pragma unroll
    for (int col = lane * V; col < N; col += 64 * V) {
        const int count = min(V, N - col);
        const auto values = read_pack<V>(source + col, count);
        #pragma unroll
        for (int v = 0; v < V; ++v) if (v < count) sum += values.value[v];
    }
    sum = wave_reduce<false>(sum);
    if (lane == 0) out[row] = Mean ? sum / N : sum;
}

// The natural alignment of a PyTorch FP32 view is sufficient for this type.
// Explicit wide loads keep complete packs intact, including on an offset row.
template<int V>
using FP32AlignedRowVector = float __attribute__((ext_vector_type(V), aligned(4)));

template<int M, int N, int Waves, int V, bool Mean, int... Layout>
__global__ void wave_packed_sum(const float* x, float* out) {
    const int row = blockIdx.x * Waves + threadIdx.x / 64;
    if (row >= M) return;
    const int lane = threadIdx.x % 64;
    const float* src = x + row_address<N, Layout...>(row);
    constexpr int packs = N / V;
    float sum = 0;
    #pragma unroll
    for (int pack = lane; pack < packs; pack += 64) {
        const auto values = *reinterpret_cast<const volatile FP32AlignedRowVector<V>*>(src + pack * V);
        #pragma unroll
        for (int i = 0; i < V; ++i) sum += values[i];
    }
    if (lane < N % V) sum += reinterpret_cast<const volatile float*>(src)[packs * V + lane];
    sum = wave_reduce<false>(sum);
    if (lane == 0) out[row] = Mean ? sum / N : sum;
}

template<int M, int N, int Chunk, int Columns, int Threads, int V>
__global__ void column_sum_tile(const float* x, float* out) {
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    // Eight lane groups traverse the reduction. Adjacent lanes own adjacent column packs.
    for (int start = 0; start < Columns; start += (Threads / 64) * 8 * V) {
        const int tile_col = start + (wave * 8 + lane % 8) * V;
        const int col = blockIdx.x * Columns + tile_col;
        const int count = min(V, min(N - col, Columns - tile_col));
        Pack<V> sum{};
        if (count > 0) {
            for (int base = 0; base < M; base += Chunk) {
                for (int r = lane / 8; r < Chunk && base + r < M; r += 8) {
                    auto value = read_pack<V>(x + (base + r) * N + col, count);
                    for (int v = 0; v < V; ++v) sum.value[v] += value.value[v];
                }
            }
        }
        for (int v = 0; v < V; ++v) {
            const float reduced = wave_reduce<false>(sum.value[v], 8);
            if (lane < 8 && v < count) out[col + v] = reduced;
        }
    }
}

template<bool Gather, int M, int N, int Rows, int Cols, int Threads, int V, bool Flat,
         bool TransposedOutput = false>
__global__ void indexed_tile(const float* x, const void* side, const float* channel, float* out) {
    constexpr int row_groups = (N + V - 1) / V;
    constexpr int tile_groups = (Cols + V - 1) / V;
    constexpr int tiles_n = (N + Cols - 1) / Cols;
    const int tile_row = (blockIdx.x / tiles_n) * Rows, tile_col = (blockIdx.x % tiles_n) * Cols;
    const int groups = Flat ? Threads : Rows * tile_groups;
    for (int g = threadIdx.x; g < groups; g += Threads) {
        const int flat = blockIdx.x * Threads + g;
        const int row = Flat ? flat / row_groups : tile_row + g / tile_groups;
        const int col = Flat ? (flat % row_groups) * V : tile_col + (g % tile_groups) * V;
        const int count = min(V, Flat ? N - col : min(N - col, tile_col + Cols - col));
        if (row >= M || count <= 0) continue;
        if constexpr (Gather) {
            const int64_t source_row = static_cast<const int64_t*>(side)[row];
            auto values = read_pack<V>(x + source_row * N + col, count);
            for (int v = 0; v < count; ++v) out[row * N + col + v] = values.value[v];
        } else {
            const float bias = static_cast<const float*>(side)[row];
            auto scale = read_pack<V>(channel + col, count);
            for (int v = 0; v < count; ++v) {
                const float product = (x[(col + v) * M + row] + bias) * scale.value[v];
                const int offset = TransposedOutput ? (col + v) * M + row : row * N + col + v;
                out[offset] = product < 0.f ? 0.f : product;
            }
        }
    }
}
#include "diverse_bindings.inc"
