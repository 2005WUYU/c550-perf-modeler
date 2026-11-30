// Each thread stores one integer. Change only the source of the three uniform launch dimensions.
#include <mc_runtime.h>

template<bool UseBuiltins>
__global__ void write_dimensions(unsigned* out, unsigned bx, unsigned gx, unsigned gy) {
    if constexpr (UseBuiltins) {
        bx = blockDim.x;
        gx = gridDim.x;
        gy = gridDim.y;
    }
    const unsigned lane = threadIdx.x;
    const unsigned block = blockIdx.y * gx + blockIdx.x;
    out[block * bx + lane] = bx + 3u * gx + 5u * gy + lane;
}

extern "C" int run_probe(unsigned* out, int use_builtins, unsigned bx, unsigned gx, unsigned gy,
                         mcStream_t stream) {
    dim3 grid(gx, gy, 1);
    if (use_builtins) write_dimensions<true><<<grid, bx, 0, stream>>>(out, bx, gx, gy);
    else write_dimensions<false><<<grid, bx, 0, stream>>>(out, bx, gx, gy);
    return mcGetLastError();
}
