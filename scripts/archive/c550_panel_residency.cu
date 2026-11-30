// Reuse distance is a runtime kernel argument. Both address sequences execute the same binary.
#include <mc_runtime.h>
using Vec = unsigned __attribute__((ext_vector_type(4)));

__device__ unsigned long long sample_clock() {
    asm volatile("" ::: "memory");
    auto t = clock64();
    asm volatile("" ::: "memory");
    return t;
}

template<int Threads, bool Timed>
__global__ void residency(const Vec* __restrict__ src, unsigned* __restrict__ out,
                          unsigned* __restrict__ stamps, int panel_stride) {
    __shared__ __align__(16) Vec tile[Threads];
    const int lane = threadIdx.x;
    const int peer = (lane + 64) % Threads;
    // The first panel occupies identical addresses in both variants. Each CTA owns eight panel slots.
    const Vec* panel = src + blockIdx.x * 8 * Threads + lane;
    // The vendor intrinsic writes through a generic pointer. Establish a shared object
    // with observable lifetime before the async copy, including all four consumed words.
    volatile unsigned* init = reinterpret_cast<volatile unsigned*>(tile) + 4 * lane;
    for (int word = 0; word < 4; ++word) init[word] = 0x5a5a0000u + word;
    __syncthreads();
    unsigned sum = 0;
    unsigned offset[8], issued[8], ready[8];
    unsigned long long origin = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned long long begin = 0;
        if constexpr (Timed) {
            begin = sample_clock();
            if (i == 0) origin = begin;
            offset[i] = begin - origin;
        }
        __builtin_mxc_ldg_b128_bsm(tile + lane, const_cast<Vec*>(panel), 0,-1,true,true,false,true);
        if constexpr (Timed) issued[i] = sample_clock() - begin;
        __builtin_mxc_arrive(64);
        __syncthreads();
        if constexpr (Timed) ready[i] = sample_clock() - begin;
        // Another wave owns the producer lane. All four words contribute to the checked output.
        const volatile unsigned* value = reinterpret_cast<volatile unsigned*>(tile) + peer * 4;
        sum += value[0] + value[1] + value[2] + value[3];
        __syncthreads();
        panel += panel_stride;
    }
    out[blockIdx.x * Threads + lane] = sum;
    if constexpr (Timed) {
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned* dest = stamps + (blockIdx.x * 8 + i) * 3;
                dest[0] = offset[i]; dest[1] = issued[i]; dest[2] = ready[i];
            }
        }
    }
}

extern "C" int run_residency(const Vec* src, unsigned* out, unsigned* ticks,
                             int threads, int blocks, int timed, int stride, mcStream_t stream) {
    #define RUN(T, C) residency<T,C><<<blocks,T,0,stream>>>(src,out,ticks,stride)
    if (threads == 128) { if (timed) RUN(128,true); else RUN(128,false); }
    else if (threads == 256) { if (timed) RUN(256,true); else RUN(256,false); }
    else return -1;
    #undef RUN
    return mcGetLastError();
}

__global__ void sweep_other_data(const Vec* data, unsigned* sink, int vectors) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned sum = 0;
    for (int j = tid; j < vectors; j += blockDim.x * gridDim.x) {
        const auto v = reinterpret_cast<const volatile Vec*>(data)[j];
        sum += v[0] + v[1] + v[2] + v[3];
    }
    sink[tid] = sum;
}

extern "C" int sweep(const Vec* data, unsigned* sink, int vectors, int blocks, mcStream_t stream) {
    sweep_other_data<<<blocks,256,0,stream>>>(data,sink,vectors);
    return mcGetLastError();
}
