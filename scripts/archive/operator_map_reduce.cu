// FP32 map and sum with contiguous reduction lanes and a compile-time pointwise program.
#include <mc_runtime.h>

template<int V>
using AlignedFloatVector = float __attribute__((ext_vector_type(V), aligned(4)));

template<int V, class P>
__device__ float map_pack(const float* a, const float* b, const float* c, float sum) {
    const auto x = *reinterpret_cast<const volatile AlignedFloatVector<V>*>(a);
    if constexpr (P::inputs == 1) {
        #pragma unroll
        for (int i=0; i<V; ++i) sum += P::apply(x[i], 0.f, 0.f);
    } else {
        const auto y = *reinterpret_cast<const volatile AlignedFloatVector<V>*>(b);
        if constexpr (P::inputs == 2) {
            #pragma unroll
            for (int i=0; i<V; ++i) sum += P::apply(x[i], y[i], 0.f);
        } else {
            const auto z = *reinterpret_cast<const volatile AlignedFloatVector<V>*>(c);
            #pragma unroll
            for (int i=0; i<V; ++i) sum += P::apply(x[i], y[i], z[i]);
        }
    }
    return sum;
}

template<class P, int M, int N, int Rows, int Panel, int Threads, int Groups, int V, bool Mean>
__global__ void mapped_row_reduce(const float* a, const float* b, const float* c, float* out) {
    constexpr int waves_per_row = Threads / (64 * Groups);
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int group = wave / waves_per_row, member = wave % waves_per_row;
    const int index = member * 64 + lane;
    __shared__ float partial[Threads/64];

    for (int base=0; base<Rows; base+=Groups) {
        const int row = blockIdx.x*Rows + base+group;
        const bool live = row < M && base+group < Rows;
        float sum = 0.f;
        if (live) {
            const float* x = a + P::offset(0, row);
            const float* y = P::inputs > 1 ? b + P::offset(1, row) : x;
            const float* z = P::inputs > 2 ? c + P::offset(2, row) : x;
            for (int start=0; start<N; start+=Panel) {
                const int length = min(Panel, N-start);
                for (int pack=index; pack<length/V; pack+=64*waves_per_row) {
                    const int i = start+pack*V;
                    sum = map_pack<V,P>(x+i, y+i, z+i, sum);
                }
                if (index<length%V) {
                    const int i = start+(length/V)*V+index;
                    sum = map_pack<1,P>(x+i, y+i, z+i, sum);
                }
            }
        }
        #pragma unroll
        for (int step=32; step; step>>=1) {
            union {float f; int i;} other{sum};
            other.i = __shfl_xor(other.i,step,64);
            sum += other.f;
        }
        if constexpr (waves_per_row > 1) {
            if (lane == 0) partial[wave] = sum;
            __syncthreads();
            if (member == 0 && lane == 0) {
                #pragma unroll
                for (int i=1; i<waves_per_row; ++i) sum += partial[wave+i];
            }
            __syncthreads();
        }
        if (live && member == 0 && lane == 0) out[row] = Mean ? sum/N : sum;
    }
}

#include "map_reduce_bindings.inc"
