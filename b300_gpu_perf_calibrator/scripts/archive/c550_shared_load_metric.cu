// One wave per CTA. Every loop iteration requests one volatile vector per lane.
#include <mc_runtime.h>
#include <cstdint>

using U2 = uint32_t __attribute__((ext_vector_type(2)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));

template<typename Vector>
__global__ void shared_read_stride(Vector* output, int stride, int trips) {
    __shared__ __align__(16) uint32_t words[8192];
    for (int i = threadIdx.x; i < 8192; i += blockDim.x)
        words[i] = i + 1;
    __syncthreads();
    const volatile Vector* source = reinterpret_cast<const volatile Vector*>(words);
    Vector sum = {};
    #pragma unroll 1
    for (int i = 0; i < trips; ++i)
        sum += source[threadIdx.x * stride];
    output[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

extern "C" int run_shared_read(int width, uint32_t* output, int blocks,
                               int stride, int trips, mcStream_t stream) {
    switch (width) {
        case 1: shared_read_stride<uint32_t><<<blocks,64,0,stream>>>(output, stride, trips); break;
        case 2: shared_read_stride<U2><<<blocks,64,0,stream>>>(reinterpret_cast<U2*>(output), stride, trips); break;
        case 4: shared_read_stride<U4><<<blocks,64,0,stream>>>(reinterpret_cast<U4*>(output), stride, trips); break;
        default: return -1;
    }
    return mcGetLastError();
}
