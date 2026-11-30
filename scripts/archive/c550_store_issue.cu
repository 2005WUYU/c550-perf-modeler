// Independent hot global stores, with one CTA per CU and eight stores per wave per loop.
#include <mc_runtime.h>
#include <cstdint>

template<class V, int Threads>
__global__ void issue_stores(volatile V* destination, V value, int loops) {
    for (int i = 0; i < loops; ++i) {
        int base = blockIdx.x * 8 * Threads + threadIdx.x;
        #pragma unroll
        for (int s = 0; s < 8; ++s) destination[base + s * Threads] = value;
    }
}

extern "C" int store_issue(void* output, int lane_bytes, int threads, int grid,
                           int loops, mcStream_t stream) {
    // One CTA per CU. All CTAs own disjoint addresses. The longest run fits in L2.
    #define LAUNCH(T, B) issue_stores<T, B><<<grid, B, 0, stream>>>((T*)output, (T)loops, loops)
    #define WIDTH(B) if (lane_bytes == 2) { LAUNCH(uint16_t, B); } else { LAUNCH(uint64_t, B); }
    switch (threads) {
        case 64: WIDTH(64); break;
        case 128: WIDTH(128); break;
        case 256: WIDTH(256); break;
        case 512: WIDTH(512); break;
        default: return -1;
    }
    #undef WIDTH
    #undef LAUNCH
    return mcGetLastError();
}
