// Inserted after the original wave_sum and wave_reduce definitions by the probe.
// The ordinary variant calls wave_sum directly. Both controls keep its lane
// mapping, sequential addition order, reduction tree and final FP32 division.
template<int V>
using RowVector = float __attribute__((ext_vector_type(V)));

template<int M, int N, int Stride, int Waves, int V, bool Guarded>
__global__ void controlled_row_read(const float* x, float* out) {
    const int row = blockIdx.x * Waves + threadIdx.x / 64;
    if (row >= M) return;
    const int lane = threadIdx.x % 64;
    const float* src = x + static_cast<long long>(row) * Stride;
    float sum = 0;
    #pragma unroll
    for (int col = lane * V; col < N; col += 64 * V) {
        const int count = min(V, N - col);
        const float* ptr = src + col;
        if constexpr (Guarded) {
            if (count == V && reinterpret_cast<uintptr_t>(ptr) % (V * sizeof(float)) == 0) {
                const auto pack = *reinterpret_cast<const volatile RowVector<V>*>(ptr);
                #pragma unroll
                for (int i = 0; i < V; ++i) sum += pack[i];
                continue;
            }
        }
        #pragma unroll
        for (int i = 0; i < V; ++i)
            if (i < count) sum += reinterpret_cast<const volatile float*>(ptr)[i];
    }
    sum = wave_reduce<false>(sum);
    if (lane == 0) out[row] = sum / N;
}

// The first form permits an unaligned machine-vector load, so the compiler may
// split it. The second form peels a scalar prefix to align every packed address.
template<int V>
using FloatAlignedVector = float __attribute__((ext_vector_type(V), aligned(4)));

template<int M, int N, int Stride, int Waves, int V, bool Peel>
__global__ void packed_row_read(const float* x, float* out) {
    const int row = blockIdx.x * Waves + threadIdx.x / 64;
    if (row >= M) return;
    const int lane = threadIdx.x % 64;
    const float* src = x + static_cast<long long>(row) * Stride;
    int prefix = 0;
    if constexpr (Peel) prefix = min(N, int((-reinterpret_cast<uintptr_t>(src) / sizeof(float)) & (V-1)));
    float sum = 0;
    if (lane < prefix) sum = reinterpret_cast<const volatile float*>(src)[lane];
    const int packs = (N-prefix)/V;
    #pragma unroll
    for (int pack = lane; pack < packs; pack += 64) {
        const float* address = src + prefix + pack*V;
        RowVector<V> loaded;
        if constexpr (Peel) loaded = *reinterpret_cast<const volatile RowVector<V>*>(address);
        else loaded = *reinterpret_cast<const volatile FloatAlignedVector<V>*>(address);
        #pragma unroll
        for (int i = 0; i < V; ++i) sum += loaded[i];
    }
    const int end = prefix+packs*V;
    if (lane < N-end) sum += reinterpret_cast<const volatile float*>(src)[end+lane];
    sum = wave_reduce<false>(sum);
    if (lane == 0) out[row] = sum / N;
}
