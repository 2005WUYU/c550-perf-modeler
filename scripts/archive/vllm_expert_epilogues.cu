// MACA implementations of a gated activation and a reduction over routed experts.
#include <mc_runtime.h>
#include <cstdint>
#include <cmath>

using BF = uint16_t;
__device__ float to_float(BF v) { return __uint_as_float(unsigned(v) << 16); }
__device__ BF to_bf16(float v) {
    unsigned bits = __float_as_uint(v);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return (bits >> 16) | 0x40U;
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}

template<int Width> using Pack = BF __attribute__((ext_vector_type(Width)));

template<int Width>
__device__ void gated(const BF* gate, const BF* value, BF* y, int remaining) {
    if (remaining >= Width && (reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(value)
        | reinterpret_cast<uintptr_t>(y)) % alignof(Pack<Width>) == 0) {
        auto g = *reinterpret_cast<const Pack<Width>*>(gate);
        auto u = *reinterpret_cast<const Pack<Width>*>(value);
        Pack<Width> result;
        #pragma unroll
        for (int i = 0; i < Width; ++i) {
            float x = to_float(g[i]);
            result[i] = to_bf16(to_float(to_bf16(x / (1.0f + expf(-x)))) * to_float(u[i]));
        }
        *reinterpret_cast<Pack<Width>*>(y) = result;
    } else {
        for (int i = 0; i < min(remaining, Width); ++i) {
            float x = to_float(gate[i]);
            y[i] = to_bf16(to_float(to_bf16(x / (1.0f + expf(-x)))) * to_float(value[i]));
        }
    }
}

template<int Width>
__global__ void silu_gate(const BF* x, BF* y, int rows, int cols, int tile_rows, int tile_cols) {
    int groups = (tile_cols + Width - 1) / Width;
    for (int work = threadIdx.x; work < tile_rows * groups; work += blockDim.x) {
        int row = blockIdx.y * tile_rows + work / groups;
        int local = (work % groups) * Width;
        int col = blockIdx.x * tile_cols + local;
        if (row < rows && col < cols)
            gated<Width>(x + row * (2*cols) + col, x + row * (2*cols) + cols + col,
                         y + row * cols + col, min(cols - col, tile_cols - local));
    }
}

template<int Width>
__global__ void sum_routes(const BF* x, BF* y, int rows, int routes, int cols,
                           int tile_rows, int tile_cols, int subgroup) {
    int lane = threadIdx.x % subgroup;
    int workers = blockDim.x / subgroup;
    int groups = (tile_cols + Width - 1) / Width;
    for (int work = threadIdx.x / subgroup; work < tile_rows * groups; work += workers) {
        int row = blockIdx.y * tile_rows + work / groups;
        int local = work % groups * Width;
        int col = blockIdx.x * tile_cols + local;
        int live = row < rows ? min(Width, min(tile_cols-local, cols-col)) : 0;
        float value[Width] = {};
        for (int r = lane; r < routes && live > 0; r += subgroup) {
            const BF* p = x + (row*routes+r)*cols+col;
            if (live == Width && reinterpret_cast<uintptr_t>(p) % alignof(Pack<Width>) == 0) {
                auto items = *reinterpret_cast<const Pack<Width>*>(p);
                #pragma unroll
                for (int j=0; j<Width; ++j) value[j] += to_float(items[j]);
            } else {
                for (int j=0; j<live; ++j) value[j] += to_float(p[j]);
            }
        }
        Pack<Width> result;
        #pragma unroll
        for (int j=0; j<Width; ++j) {
            for (int distance = subgroup/2; distance; distance >>= 1)
                value[j] += __shfl_xor_sync(~0ULL,value[j],distance,subgroup);
            result[j] = to_bf16(value[j]);
        }
        if (lane == 0 && live > 0) {
            BF* p = y + row*cols+col;
            if (live == Width && reinterpret_cast<uintptr_t>(p) % alignof(Pack<Width>) == 0)
                *reinterpret_cast<Pack<Width>*>(p) = result;
            else
                for (int j=0; j<live; ++j) p[j] = result[j];
        }
    }
}

extern "C" int launch(int sum, const BF* x, BF* y, int rows, int cols, int routes,
                      int tile_rows, int tile_cols, int threads, int vec_bytes, mcStream_t stream) {
    dim3 grid((cols + tile_cols - 1) / tile_cols, (rows + tile_rows - 1) / tile_rows);
    if (sum) {
        int subgroup = 1;
        while (subgroup < routes && subgroup < 64) subgroup *= 2;
        void* params[] = {&x, &y, &rows, &routes, &cols, &tile_rows, &tile_cols, &subgroup};
        const void* kernel;
        switch (vec_bytes) {
        case 2: kernel = reinterpret_cast<const void*>(sum_routes<1>); break;
        case 4: kernel = reinterpret_cast<const void*>(sum_routes<2>); break;
        case 8: kernel = reinterpret_cast<const void*>(sum_routes<4>); break;
        case 16: kernel = reinterpret_cast<const void*>(sum_routes<8>); break;
        default: return mcErrorInvalidValue;
        }
        return mcLaunchKernel(kernel, grid, dim3(threads), params, 0, stream);
    }
    void* params[] = {&x, &y, &rows, &cols, &tile_rows, &tile_cols};
    const void* kernel;
    switch (vec_bytes) {
    case 2: kernel = reinterpret_cast<const void*>(silu_gate<1>); break;
    case 4: kernel = reinterpret_cast<const void*>(silu_gate<2>); break;
    case 8: kernel = reinterpret_cast<const void*>(silu_gate<4>); break;
    case 16: kernel = reinterpret_cast<const void*>(silu_gate<8>); break;
    default: return mcErrorInvalidValue;
    }
    return mcLaunchKernel(kernel, grid, dim3(threads), params, 0, stream);
}
