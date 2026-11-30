// Reify the prediction's row/column tile and vector width for FP32 affine.
#include <mc_runtime.h>
#include <cstdint>

template<int Width>
using Pack = float __attribute__((ext_vector_type(Width)));

template<int Width>
__device__ Pack<Width> load_columns(const float* ptr, int remaining) {
    if (remaining >= Width && reinterpret_cast<uintptr_t>(ptr) % alignof(Pack<Width>) == 0)
        return *reinterpret_cast<const volatile Pack<Width>*>(ptr);
    Pack<Width> result{};
    #pragma unroll
    for (int i = 0; i < Width; ++i)
        if (i < remaining) result[i] = ptr[i];
    return result;
}

template<int Width>
__device__ void store_columns(float* dst, Pack<Width> values, int available) {
    if (available >= Width && reinterpret_cast<uintptr_t>(dst) % alignof(Pack<Width>) == 0) {
        *reinterpret_cast<volatile Pack<Width>*>(dst) = values;
    } else {
        #pragma unroll
        for (int i = 0; i < Width; ++i)
            if (i < available) dst[i] = values[i];
    }
}

enum class Expression { Affine, RowBiasReluScale };

template<int Width, Expression Op>
__device__ void affine_columns(const float* x, const float* scale, const float* bias,
                               float* out, size_t index, size_t row, int col, int available) {
    auto result = load_columns<Width>(x + index, available);
    if constexpr (Op == Expression::RowBiasReluScale) {
        const float row_bias = scale[row];
        const auto channel = load_columns<Width>(bias + col, available);
        #pragma unroll
        for (int i = 0; i < Width; ++i) {
            const float value = result[i] + row_bias;
            result[i] = (value < 0.0f ? 0.0f : value) * channel[i];
        }
    } else {
        const auto gain = load_columns<Width>(scale + col, available);
        const auto shift = load_columns<Width>(bias + col, available);
        #pragma unroll
        for (int i = 0; i < Width; ++i) result[i] = result[i] * gain[i] + shift[i];
    }
    store_columns<Width>(out + index, result, available);
}

template<int Width, Expression Op, int TileRows = 0, int TileCols = 0, int Threads = 0>
__global__ void planned_affine_kernel(const float* x, const float* scale, const float* bias,
                                     float* out, int rows, int cols, int dynamic_rows, int dynamic_cols) {
    const int tile_rows = TileRows ? TileRows : dynamic_rows;
    const int tile_cols = TileCols ? TileCols : dynamic_cols;
    const int threads = Threads ? Threads : blockDim.x;
    const int vectors_per_row = (tile_cols + Width - 1) / Width;
    const int tile_start = blockIdx.x * tile_cols;
    for (int group = threadIdx.x; group < tile_rows * vectors_per_row; group += threads) {
        const int row = blockIdx.y * tile_rows + group / vectors_per_row;
        const int tile_col = (group % vectors_per_row) * Width;
        const int col = tile_start + tile_col;
        if (row >= rows || col >= cols) continue;
        affine_columns<Width, Op>(x, scale, bias, out, static_cast<size_t>(row) * cols + col,
                                  row, col, min(cols - col, tile_cols - tile_col));
    }
}

// Pack consecutive row-vector groups into a CTA. groups_per_block selects the
// number of lanes allowed to carry useful work in the same compiled kernel.
template<int Width, Expression Op, int StaticGroups = 0>
__global__ void flat_affine_kernel(const float* x, const float* scale, const float* bias,
                                  float* out, int rows, int cols, int dynamic_groups) {
    const int groups_per_block = StaticGroups ? StaticGroups : dynamic_groups;
    if (threadIdx.x >= groups_per_block) return;
    const size_t group = static_cast<size_t>(blockIdx.x) * groups_per_block + threadIdx.x;
    const int vectors_per_row = (cols + Width - 1) / Width;
    const size_t row = group / vectors_per_row;
    if (row >= rows) return;
    const int col = (group % vectors_per_row) * Width;
    affine_columns<Width, Op>(x, scale, bias, out, row * cols + col, row, col, cols - col);
}

template<Expression Op>
int launch_flat(const float* x, const float* scale, const float* bias,
                                 float* out, int rows, int cols, int groups_per_block,
                                 int threads, int vector_bytes, mcStream_t stream) {
    const int width = vector_bytes / sizeof(float);
    const size_t groups = static_cast<size_t>(rows) * ((cols + width - 1) / width);
    const dim3 grid((groups + groups_per_block - 1) / groups_per_block);
    #define FLAT(W) flat_affine_kernel<W, Op><<<grid, threads, 0, stream>>>(x, scale, bias, out, rows, cols, groups_per_block)
    switch (vector_bytes) {
        case 16: FLAT(4); break;
        case 8: FLAT(2); break;
        case 4: FLAT(1); break;
        default: return -1;
    }
    #undef FLAT
    return mcGetLastError();
}

template<Expression Op>
int launch_tiled(const float* x, const float* scale, const float* bias,
                                     float* out, int rows, int cols, int tile_rows, int tile_cols,
                                     int threads, int vector_bytes, mcStream_t stream) {
    dim3 grid((cols + tile_cols - 1) / tile_cols, (rows + tile_rows - 1) / tile_rows);
    #define LAUNCH(W) planned_affine_kernel<W, Op><<<grid, threads, 0, stream>>>(x, scale, bias, out, rows, cols, tile_rows, tile_cols)
    switch (vector_bytes) {
        case 16: LAUNCH(4); break;
        case 8: LAUNCH(2); break;
        case 4: LAUNCH(1); break;
        default: return -1;
    }
    #undef LAUNCH
    return mcGetLastError();
}

extern "C" int launch_flat_affine(const float* x, const float* scale, const float* bias,
                                 float* out, int rows, int cols, int groups_per_block,
                                 int threads, int vector_bytes, mcStream_t stream) {
    return launch_flat<Expression::Affine>(x, scale, bias, out, rows, cols, groups_per_block,
                                          threads, vector_bytes, stream);
}

extern "C" int launch_planned_affine(const float* x, const float* scale, const float* bias,
                                    float* out, int rows, int cols, int tile_rows, int tile_cols,
                                    int threads, int vector_bytes, mcStream_t stream) {
    return launch_tiled<Expression::Affine>(x, scale, bias, out, rows, cols, tile_rows, tile_cols,
                                           threads, vector_bytes, stream);
}

// Materialize the selected relu -> mul edge in CTA shared memory. Producer and
// consumer use the same row tile, including on incomplete boundary CTAs.
template<int Width, int TileRows = 0, int TileCols = 0, int Threads = 0>
__global__ void row_relu_shared(const float* x, const float* row_bias, const float* channel,
                                float* out, int rows, int cols, int dynamic_rows, int dynamic_cols) {
    const int tile_rows = TileRows ? TileRows : dynamic_rows;
    const int tile_cols = TileCols ? TileCols : dynamic_cols;
    const int threads = Threads ? Threads : blockDim.x;
    extern __shared__ float intermediate[];
    const int vectors = (tile_cols + Width - 1) / Width;
    const int groups = vectors * tile_rows;
    for (int phase = 0; phase < 2; ++phase) {
        for (int group = threadIdx.x; group < groups; group += threads) {
            const int local_row = group / vectors;
            const int local_col = (group % vectors) * Width;
            const int row = blockIdx.y * tile_rows + local_row;
            const int col = blockIdx.x * tile_cols + local_col;
            if (row >= rows || col >= cols) continue;
            const int available = min(tile_cols - local_col, cols - col);
            const size_t offset = static_cast<size_t>(row) * cols + col;
            volatile float* shared = intermediate + local_row * tile_cols + local_col;
            if (phase == 0) {
                auto value = load_columns<Width>(x + offset, available);
                for (int i = 0; i < Width && i < available; ++i) {
                    const float sum = value[i] + row_bias[row];
                    shared[i] = sum < 0.0f ? 0.0f : sum;
                }
            } else {
                auto value = load_columns<Width>(channel + col, available);
                for (int i = 0; i < Width && i < available; ++i) value[i] *= shared[i];
                store_columns<Width>(out + offset, value, available);
            }
        }
        if (phase == 0) __syncthreads();
    }
}

extern "C" int launch_row_bias_relu_scale(const float* x, const float* row, const float* channel,
                                         float* out, int rows, int cols, int mapping, int tile_rows,
                                         int tile_cols, int threads, int vector_bytes, mcStream_t stream) {
    if (mapping == 2) {
        const dim3 grid((cols + tile_cols - 1) / tile_cols, (rows + tile_rows - 1) / tile_rows);
        const size_t smem = static_cast<size_t>(tile_rows) * tile_cols * sizeof(float);
        #define SHARED(W) row_relu_shared<W><<<grid, threads, smem, stream>>>(x, row, channel, out, rows, cols, tile_rows, tile_cols)
        switch (vector_bytes) {
            case 16: SHARED(4); break;
            case 8: SHARED(2); break;
            case 4: SHARED(1); break;
            default: return -1;
        }
        #undef SHARED
        return mcGetLastError();
    }
    if (mapping == 1)
        return launch_flat<Expression::RowBiasReluScale>(x, row, channel, out, rows, cols, threads,
                                                        threads, vector_bytes, stream);
    return launch_tiled<Expression::RowBiasReluScale>(x, row, channel, out, rows, cols, tile_rows,
                                                     tile_cols, threads, vector_bytes, stream);
}

#ifdef POINTWISE_STATIC_LAYOUTS
// Only launch constants come from the candidate. Tensor shapes and data
// pointers remain runtime arguments, shared with the dynamic implementation.
template<Expression Op, int Width, int TileRows, int TileCols, int Threads, int Mapping>
int launch_static(const float* x, const float* a, const float* b, float* out,
                  int rows, int cols, mcStream_t stream) {
    if constexpr (Mapping == 1) {
        const size_t groups = static_cast<size_t>(rows) * ((cols + Width - 1) / Width);
        dim3 grid((groups + Threads - 1) / Threads);
        flat_affine_kernel<Width, Op, Threads><<<grid, Threads, 0, stream>>>(
            x, a, b, out, rows, cols, Threads);
    } else {
        dim3 grid((cols + TileCols - 1) / TileCols, (rows + TileRows - 1) / TileRows);
        if constexpr (Mapping == 2) {
            row_relu_shared<Width, TileRows, TileCols, Threads><<<
                grid, Threads, TileRows * TileCols * sizeof(float), stream>>>(
                    x, a, b, out, rows, cols, TileRows, TileCols);
        } else {
            planned_affine_kernel<Width, Op, TileRows, TileCols, Threads><<<grid, Threads, 0, stream>>>(
                x, a, b, out, rows, cols, TileRows, TileCols);
        }
    }
    return mcGetLastError();
}
#include "pointwise_static_layouts.inc"
#endif
