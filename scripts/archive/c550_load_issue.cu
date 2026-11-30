// Each wave issues eight independent global loads per loop over the same resident source.
#include <mc_runtime.h>
#include <cstdint>
using U2 = uint32_t __attribute__((ext_vector_type(2)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));

template<class V> __device__ uint32_t first(V x) { return x[0]; }
template<> __device__ uint32_t first(uint16_t x) { return x; }
template<> __device__ uint32_t first(uint32_t x) { return x; }

template<class V, bool Direct, int threads = 256, bool Partial = false>
__global__ void wave_load_issue(const V* source, uint32_t* sink, int loops, int owners) {
    constexpr int unroll = 8;
    extern __shared__ __align__(16) unsigned char ring[];
    const int id = threadIdx.x;
    if constexpr (Partial) if (id / 64 >= owners) return;
    uint32_t checksum = 0;
    for (int i = 0; i < loops; ++i) {
        const V* base = source + ((blockIdx.x + i) & 31) * threads * unroll;
        if constexpr (Direct) {
            #pragma unroll
            for (int s = 0; s < unroll; ++s) {
                const int slot = s * threads + id;
                __builtin_mxc_ldg_b128_bsm(ring + slot * sizeof(U4),
                    (U4*)(base + slot), 0, -1, true, true, false, true);
            }
            __builtin_mxc_arrive(64);
            // Observe each destination before it can be reused by the next batch.
            #pragma unroll
            for (int s = 0; s < unroll; ++s)
                checksum ^= reinterpret_cast<volatile uint32_t*>(ring)[4 * (s * threads + id)];
        } else {
            V values[unroll];
            #pragma unroll
            for (int s = 0; s < unroll; ++s)
                values[s] = *reinterpret_cast<const volatile V*>(base + s * threads + id);
            #pragma unroll
            for (int s = 0; s < unroll; ++s) checksum ^= first(values[s]);
        }
    }
    sink[blockIdx.x * threads + id] = checksum;
}

extern "C" int bsm_concurrency(const void* src, uint32_t* dst, int block, int grid,
                                int loops, mcStream_t stream) {
    const int ring_bytes = block * 8 * sizeof(U4);
    #define ISSUE(B) wave_load_issue<U4, true, B><<<grid, B, ring_bytes, stream>>>((const U4*)src, dst, loops, 0)
    switch (block) {
        case 64: ISSUE(64); break;
        case 128: ISSUE(128); break;
        case 256: ISSUE(256); break;
        case 512: ISSUE(512); break;
        default: return -1;
    }
    #undef ISSUE
    return mcGetLastError();
}

extern "C" int issue_probe(const void* src, uint32_t* dst, int width, int bsm,
                           int grid, int loops, mcStream_t stream) {
    if (bsm)
        wave_load_issue<U4,true><<<grid,256,32768,stream>>>((const U4*)src,dst,loops,0);
    else {
        #define RUN(V) wave_load_issue<V,false><<<grid,256,0,stream>>>((const V*)src,dst,loops,0)
        switch (width) {
            case 2: RUN(uint16_t); break;
            case 4: RUN(uint32_t); break;
            case 8: RUN(U2); break;
            case 16: RUN(U4); break;
            default: return -1;
        }
        #undef RUN
    }
    return mcGetLastError();
}

extern "C" int operand_owners(const void* src, uint32_t* dst, int bytes, int owners,
                              int grid, int loops, mcStream_t stream) {
    #define ACTIVE(V) wave_load_issue<V,false,512,true><<<grid,512,0,stream>>>((const V*)src,dst,loops,owners)
    if (bytes == 2) ACTIVE(uint16_t);
    else if (bytes == 8) ACTIVE(U2);
    else return -1;
    #undef ACTIVE
    return mcGetLastError();
}
