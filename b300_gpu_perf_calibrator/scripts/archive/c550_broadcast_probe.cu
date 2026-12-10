// Scalar binary arithmetic with independent controls for addresses and launch geometry.
#include <mc_runtime.h>

enum class Index { RuntimeStrides, PerRow, PerColumn };

template<bool Multiply, Index Mode>
__global__ void binary_rows(const float* x, const float* rhs, float* output,
                            int cols, int pitch, int rhs_outer, int rhs_inner) {
    int row = blockIdx.y;
    int start = blockIdx.x * blockDim.x + threadIdx.x;
    int step = gridDim.x * blockDim.x;
    for (int col = start; col < cols; col += step) {
        int offset;
        if constexpr (Mode == Index::PerRow) offset = row;
        else if constexpr (Mode == Index::PerColumn) offset = col;
        else offset = row * rhs_outer + col * rhs_inner;
        int index = row * pitch + col;
        float left = x[index], right = rhs[offset];
        output[index] = Multiply ? left * right : left + right;
    }
}

template<bool Multiply>
void launch(int mode, dim3 grid, int threads, const float* x, const float* rhs,
            float* output, int cols, int pitch, int s0, int s1, mcStream_t stream) {
    #define RUN(M) binary_rows<Multiply, Index::M><<<grid, threads, 0, stream>>>(x, rhs, output, cols, pitch, s0, s1)
    switch (mode) {
        case 0: RUN(RuntimeStrides); break;
        case 1: RUN(PerRow); break;
        case 2: RUN(PerColumn); break;
    }
    #undef RUN
}

extern "C" int binary_out(const float* x, const float* rhs, float* output,
                          int multiply, int mode, int rows, int cols, int pitch,
                          int s0, int s1, int gx, int threads, mcStream_t stream) {
    dim3 grid(gx, rows, 1);
    if (multiply)
        launch<true>(mode, grid, threads, x, rhs, output, cols, pitch, s0, s1, stream);
    else
        launch<false>(mode, grid, threads, x, rhs, output, cols, pitch, s0, s1, stream);
    return mcGetLastError();
}
