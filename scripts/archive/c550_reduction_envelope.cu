// Same native dispatch and row-owner geometry, with progressively more device work.
#include <mc_runtime.h>

template<int Kind, int Waves>
__global__ void envelope(const float* x, float* out) {
    if constexpr (Kind != 0) {
        const int row = blockIdx.x * Waves + threadIdx.x / 64;
        const int lane = threadIdx.x % 64;
        float value = 1.0f;
        if constexpr (Kind == 2) {
            if (lane == 0) value = x[row * 64];
        }
        if constexpr (Kind == 3) {
            value = x[row * 64 + lane];
            #pragma unroll
            for (int step = 32; step; step >>= 1) {
                union {float f; int i;} peer{value};
                peer.i = __shfl_xor(peer.i, step, 64);
                value += peer.f;
            }
        }
        if (lane == 0) out[row] = value;
    }
}
