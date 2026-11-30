// Two CTA rendezvous match a publish/consume/reuse pair. The shared-transfer
// path gives a cross-wave payload; the barrier-only path transfers no data.
#include <mc_runtime.h>
#include <cstdint>

template<int Threads, int Mode>
__global__ void barrier_pair(unsigned *out, int rounds) {
    constexpr int groups = Threads/64;
    __shared__ volatile unsigned totals[groups];
    const unsigned lane = threadIdx.x%64;
    const unsigned group = threadIdx.x/64;
    unsigned value = static_cast<unsigned>(threadIdx.x + blockIdx.x*Threads);
    #pragma unroll 1
    for (int i=0; i<rounds; ++i) {
        // Keep the same loop and live result in the synchronization-only control.
        asm volatile("" : "+r"(value) :: "memory");
        if constexpr (Mode==2) {
            if (lane==0) totals[group]=value;
        }
        if constexpr (Mode!=0) __syncthreads();
        if constexpr (Mode==2) value ^= totals[(group+1)%groups];
        if constexpr (Mode!=0) __syncthreads();
        asm volatile("" : "+r"(value) :: "memory");
    }
    out[static_cast<long long>(blockIdx.x)*Threads+threadIdx.x]=value;
}

template<int Threads>
int run(int mode,unsigned *out,int blocks,int rounds,mcStream_t stream) {
    switch(mode) {
        case 0: barrier_pair<Threads,0><<<blocks,Threads,0,stream>>>(out,rounds); break;
        case 1: barrier_pair<Threads,1><<<blocks,Threads,0,stream>>>(out,rounds); break;
        case 2: barrier_pair<Threads,2><<<blocks,Threads,0,stream>>>(out,rounds); break;
        default:return -1;
    }
    return mcGetLastError();
}

extern "C" int launch_barrier(int threads,int mode,unsigned *out,int blocks,int rounds,mcStream_t stream) {
    switch(threads) {
        case 64: return run<64>(mode,out,blocks,rounds,stream);
        case 128: return run<128>(mode,out,blocks,rounds,stream);
        case 256: return run<256>(mode,out,blocks,rounds,stream);
        case 512: return run<512>(mode,out,blocks,rounds,stream);
        case 1024: return run<1024>(mode,out,blocks,rounds,stream);
        default: return -2;
    }
}
