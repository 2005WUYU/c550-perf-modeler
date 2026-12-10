// Scatter one or two independent vector streams through a signed 64-bit row table.
// A physical wave consumes one index and a contiguous row of lane vectors.
#include <mc_runtime.h>
#include <cstdint>

template <int Bytes, int Streams>
__global__ void indirect_copy(const int64_t *slots, const uint16_t *source, uint16_t *dest,
                              int groups, int plane) {
    using V = uint16_t __attribute__((ext_vector_type(Bytes / 2)));
    const auto *input = reinterpret_cast<const V *>(source);
    auto *output = reinterpret_cast<V *>(dest);
    for (int lane = threadIdx.x; lane < groups * 64; lane += blockDim.x) {
        int i = blockIdx.x * groups * 64 + lane;
        int64_t row = slots[i / 64];
        if (row < 0) continue;
        int64_t j = row * 64 + i % 64;
        #pragma unroll
        for (int field = 0; field < Streams; ++field)
            output[field * plane + j] = input[field * plane + i];
    }
}

template <int Bytes, int Streams>
int start(int blocks, int threads, int groups, int plane, int64_t *slots, uint16_t *source,
          uint16_t *dest, mcStream_t stream) {
    const void *fn = reinterpret_cast<const void *>(indirect_copy<Bytes, Streams>);
    void *args[] = {&slots, &source, &dest, &groups, &plane};
    return mcLaunchKernel(fn, dim3(blocks), dim3(threads), args, 0, stream);
}

extern "C" int launch_copy(int bytes, int streams, int blocks, int threads, int groups, int plane,
                            int64_t *slots, uint16_t *source, uint16_t *dest, mcStream_t stream) {
#define RUN(B) if (bytes == B) return streams == 1 ? start<B,1>(blocks,threads,groups,plane,slots,source,dest,stream) \
                                                  : start<B,2>(blocks,threads,groups,plane,slots,source,dest,stream);
    RUN(2) RUN(4) RUN(8) RUN(16)
    return mcErrorInvalidValue;
}
