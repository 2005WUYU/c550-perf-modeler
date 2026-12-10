// Dependent reads into the same wave's registers or shared memory.
// All paths visit the same resident data and execute the same loop recurrence.
#include <mc_runtime.h>
#include <cstdint>

using V4 = unsigned int __attribute__((ext_vector_type(4)));
enum Path { Alu, Barrier, RegisterRead, SharedDirect, SharedDirectBarrier };

template<int Threads, Path P>
__global__ void dependent(const V4* src, unsigned* out, int trips) {
    const int lane = threadIdx.x;
    __shared__ __align__(16) V4 scratch[Threads];
    unsigned state = blockIdx.x + 1;
    #pragma unroll 1
    for (int trip = 0; trip < trips; ++trip) {
        unsigned word = 1;
        const int pos = (state & 63u) * 1024 + lane;
        if constexpr (P == RegisterRead) {
            word = reinterpret_cast<const volatile V4*>(src)[pos][0];
        } else if constexpr (P == SharedDirect || P == SharedDirectBarrier) {
            __builtin_mxc_ldg_b128_bsm(scratch + lane, const_cast<V4*>(src + pos), 0, -1, true, true, false, true);
            __builtin_mxc_arrive(64);
            if constexpr (P == SharedDirectBarrier) __syncthreads();
            word = reinterpret_cast<volatile unsigned*>(scratch)[4 * lane];
        } else if constexpr (P == Barrier) {
            __syncthreads();
        }
        state = (state ^ (state >> 7)) * 1664525u + word;
    }
    out[blockIdx.x * Threads + lane] = state;
}

template<int Threads>
int run(int path, const V4* in, unsigned* out, int grid, int trips, mcStream_t stream) {
    #define EXEC(P) dependent<Threads,P><<<grid,Threads,0,stream>>>(in,out,trips)
    switch (path) {
        case Alu: EXEC(Alu); break;
        case Barrier: EXEC(Barrier); break;
        case RegisterRead: EXEC(RegisterRead); break;
        case SharedDirect: EXEC(SharedDirect); break;
        case SharedDirectBarrier: EXEC(SharedDirectBarrier); break;
        default: return -1;
    }
    #undef EXEC
    return mcGetLastError();
}

extern "C" int launch(int threads, int path, const V4* in, unsigned* out, int grid, int trips, mcStream_t stream) {
    switch (threads) {
        case 64: return run<64>(path,in,out,grid,trips,stream);
        case 128: return run<128>(path,in,out,grid,trips,stream);
        case 256: return run<256>(path,in,out,grid,trips,stream);
        case 512: return run<512>(path,in,out,grid,trips,stream);
        case 1024: return run<1024>(path,in,out,grid,trips,stream);
        default: return -1;
    }
}

__global__ void clock_interval(unsigned long long* out, unsigned ticks) {
    const auto begin = clock64();
    unsigned long long end;
    do { end = clock64(); } while (end - begin < ticks);
    if (!threadIdx.x) out[0] = end - begin;
}

extern "C" int spin(unsigned long long* out, unsigned ticks, mcStream_t stream) {
    clock_interval<<<1,64,0,stream>>>(out,ticks);
    return mcGetLastError();
}
