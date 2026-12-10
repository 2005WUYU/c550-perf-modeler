// Round 98993 C550 whitebox kernels: index gather (1D/2D), RMSNorm pack-4 multi-wave,
// fused_add_rms_norm, and single-CTA elementwise/prefix-scan kernels.
#include <mc_runtime.h>
#include <cstdint>
#include <math.h>

namespace eval98993 {

constexpr int WAVE_SIZE = 64;

__device__ inline float unpack_bf16(uint16_t x) {
    return __uint_as_float(static_cast<unsigned>(x) << 16);
}

__device__ inline uint16_t round_bf16(float x) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((bits >> 16) | 0x40U);
    }
    return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

template<int Elements>
struct alignas(2 * Elements) Pack {
    uint16_t data[Elements];
};

template<int Elements>
__device__ inline Pack<Elements> read_pack(const uint16_t *ptr) {
    using Vector = uint16_t __attribute__((ext_vector_type(Elements)));
    return __builtin_bit_cast(Pack<Elements>, *reinterpret_cast<const Vector *>(ptr));
}

template<int Elements>
__device__ inline void write_pack(uint16_t *ptr, Pack<Elements> val) {
    using Vector = uint16_t __attribute__((ext_vector_type(Elements)));
    *reinterpret_cast<Vector *>(ptr) = __builtin_bit_cast(Vector, val);
}

// =========================================================================
// Suite 2A: 2D Vectorized Row Gather (aten::index.Tensor on BF16 [R, D])
// =========================================================================
template<int Threads, int Elements>
__global__ void index_2d_bf16_kernel(
    int rows_src,
    int rows_out,
    int cols,
    const uint16_t *__restrict__ src,
    const int64_t *__restrict__ indices,
    uint16_t *__restrict__ out
) {
    const int vecs_per_row = cols / Elements;
    const int row = blockIdx.y;
    if (row >= rows_out) {
        return;
    }
    int64_t raw_idx = indices[row];
    if (raw_idx < 0) {
        raw_idx += rows_src;
    }
    const uint16_t *src_row = src + static_cast<size_t>(raw_idx) * cols;
    uint16_t *dst_row = out + static_cast<size_t>(row) * cols;
    for (int v = static_cast<int>(blockIdx.x) * Threads + threadIdx.x; v < vecs_per_row; v += static_cast<int>(gridDim.x) * Threads) {
        const int col = v * Elements;
        write_pack<Elements>(dst_row + col, read_pack<Elements>(src_row + col));
    }
}

// =========================================================================
// Suite 2B: 1D Indirect Gather (aten::index.Tensor on int32 / int64)
// =========================================================================
template<typename T, int Threads>
__global__ void index_1d_kernel(
    int len_src,
    int len_out,
    const T *__restrict__ src,
    const int64_t *__restrict__ indices,
    T *__restrict__ out
) {
    const int idx = static_cast<int>(blockIdx.x) * Threads + threadIdx.x;
    if (idx >= len_out) {
        return;
    }
    int64_t pos = indices[idx];
    if (pos < 0) {
        pos += len_src;
    }
    out[idx] = src[pos];
}

// =========================================================================
// Suite 3A: Packed 4-rows-per-wave RMSNorm for D=128 across 1/2/4/8 waves/CTA
// =========================================================================
template<int Threads>
__global__ void rms_norm_pack4_128_kernel(
    const uint16_t *__restrict__ x,
    const uint16_t *__restrict__ weight,
    uint16_t *__restrict__ out,
    int total_rows,
    int heads,
    int x_s0,
    int x_s1,
    int out_s0,
    int out_s1,
    float eps
) {
    constexpr int DIM = 128;
    constexpr int ELEMENTS = 8;
    constexpr int LANES_PER_ROW = DIM / ELEMENTS;  // 16
    constexpr int ROWS_PER_CTA = Threads / LANES_PER_ROW;

    const int tid = threadIdx.x;
    const int row_in_cta = tid / LANES_PER_ROW;
    const int lane_in_row = tid % LANES_PER_ROW;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + row_in_cta;
    if (row >= total_rows) {
        return;
    }

    const int batch = row / heads;
    const int head = row % heads;
    const uint16_t *x_ptr = x + static_cast<size_t>(batch) * x_s0 + static_cast<size_t>(head) * x_s1;
    uint16_t *out_ptr = out + static_cast<size_t>(batch) * out_s0 + static_cast<size_t>(head) * out_s1;

    const int col = lane_in_row * ELEMENTS;
    Pack<ELEMENTS> xv = read_pack<ELEMENTS>(x_ptr + col);
    Pack<ELEMENTS> wv = read_pack<ELEMENTS>(weight + col);

    float xf[ELEMENTS];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < ELEMENTS; ++i) {
        float v = unpack_bf16(xv.data[i]);
        xf[i] = v;
        sq += v * v;
    }
    #pragma unroll
    for (int delta = LANES_PER_ROW / 2; delta > 0; delta /= 2) {
        sq += __shfl_xor(sq, delta, WAVE_SIZE);
    }

    const float inv = rsqrtf(sq / static_cast<float>(DIM) + eps);
    Pack<ELEMENTS> yv;
    #pragma unroll
    for (int i = 0; i < ELEMENTS; ++i) {
        float nrm = unpack_bf16(round_bf16(xf[i] * inv));
        yv.data[i] = round_bf16(nrm * unpack_bf16(wv.data[i]));
    }
    write_pack<ELEMENTS>(out_ptr + col, yv);
}

// =========================================================================
// Suite 3B: Fused Add + RMSNorm for D=2048 BF16 (one CTA per row, vec=16B)
// =========================================================================
template<int Threads>
__global__ void fused_add_rms_norm_2048_kernel(
    uint16_t *__restrict__ x,
    uint16_t *__restrict__ residual,
    const uint16_t *__restrict__ weight,
    float eps
) {
    constexpr int DIM = 2048;
    constexpr int ELEMENTS = 8;
    constexpr int VECS = DIM / ELEMENTS;  // 256
    constexpr int WAVES = Threads / WAVE_SIZE;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int lane = tid % WAVE_SIZE;
    const int wave_id = tid / WAVE_SIZE;
    constexpr int ITERS = (VECS + Threads - 1) / Threads;

    uint16_t *x_row = x + static_cast<size_t>(row) * DIM;
    uint16_t *r_row = residual + static_cast<size_t>(row) * DIM;

    float local_vals[ITERS][ELEMENTS];
    float sq = 0.0f;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int v_idx = tid + it * Threads;
        if (v_idx < VECS) {
            const int col = v_idx * ELEMENTS;
            Pack<ELEMENTS> xv = read_pack<ELEMENTS>(x_row + col);
            Pack<ELEMENTS> rv = read_pack<ELEMENTS>(r_row + col);
            Pack<ELEMENTS> saved;
            #pragma unroll
            for (int i = 0; i < ELEMENTS; ++i) {
                float sum_v = unpack_bf16(xv.data[i]) + unpack_bf16(rv.data[i]);
                uint16_t bf_sum = round_bf16(sum_v);
                saved.data[i] = bf_sum;
                float qv = unpack_bf16(bf_sum);
                local_vals[it][i] = qv;
                sq += qv * qv;
            }
            write_pack<ELEMENTS>(r_row + col, saved);
        }
    }

    #pragma unroll
    for (int delta = WAVE_SIZE / 2; delta > 0; delta /= 2) {
        sq += __shfl_xor(sq, delta, WAVE_SIZE);
    }
    __shared__ float smem[WAVES];
    if (lane == 0) {
        smem[wave_id] = sq;
    }
    __syncthreads();

    float total_sq = 0.0f;
    if (wave_id == 0) {
        float ws = (lane < WAVES) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int delta = WAVES / 2; delta > 0; delta /= 2) {
            ws += __shfl_xor(ws, delta, WAVE_SIZE);
        }
        if (lane == 0) {
            smem[0] = rsqrtf(ws / static_cast<float>(DIM) + eps);
        }
    }
    __syncthreads();
    const float inv = smem[0];

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int v_idx = tid + it * Threads;
        if (v_idx < VECS) {
            const int col = v_idx * ELEMENTS;
            Pack<ELEMENTS> wv = read_pack<ELEMENTS>(weight + col);
            Pack<ELEMENTS> yv;
            #pragma unroll
            for (int i = 0; i < ELEMENTS; ++i) {
                float nrm = unpack_bf16(round_bf16(local_vals[it][i] * inv));
                yv.data[i] = round_bf16(nrm * unpack_bf16(wv.data[i]));
            }
            write_pack<ELEMENTS>(x_row + col, yv);
        }
    }
}

// =========================================================================
// Suite 4: Single-CTA Bool Fill, Int32 Fill, and Int32 Wave Cumsum
// =========================================================================
template<int Threads>
__global__ void fill_bool_kernel(uint8_t *__restrict__ out, int n, uint8_t val) {
    const int idx = static_cast<int>(blockIdx.x) * Threads + threadIdx.x;
    if (idx < n) {
        out[idx] = val;
    }
}

template<int Threads>
__global__ void fill_bool_vec4_kernel(uint8_t *__restrict__ out, int n, uint8_t val) {
    const int tid = static_cast<int>(blockIdx.x) * Threads + threadIdx.x;
    const int base = tid * 4;
    if (base + 4 <= n && (reinterpret_cast<uintptr_t>(out + base) & 3ULL) == 0ULL) {
        uint32_t packed = static_cast<uint32_t>(val) * 0x01010101U;
        *reinterpret_cast<uint32_t *>(out + base) = packed;
    } else {
        for (int i = 0; i < 4 && (base + i) < n; ++i) {
            out[base + i] = val;
        }
    }
}

template<int Threads>
__global__ void fill_i32_kernel(int32_t *__restrict__ out, int n, int32_t val) {
    const int idx = static_cast<int>(blockIdx.x) * Threads + threadIdx.x;
    if (idx < n) {
        out[idx] = val;
    }
}

template<int Threads>
__global__ void cumsum_i32_wave_kernel(const int32_t *__restrict__ x, int32_t *__restrict__ out, int n) {
    const int tid = threadIdx.x;
    int32_t val = (tid < n) ? x[tid] : 0;
    if (tid < WAVE_SIZE) {
        #pragma unroll
        for (int delta = 1; delta < WAVE_SIZE; delta *= 2) {
            int32_t up = __shfl_up(val, delta, WAVE_SIZE);
            if (tid >= delta) {
                val += up;
            }
        }
        if (tid < n) {
            out[tid] = val;
        }
    }
}

}  // namespace eval98993

// =========================================================================
// C ABI Launchers
// =========================================================================
extern "C" int launch_index_2d_bf16(
    int block_threads, int vec_bytes,
    int rows_src, int rows_out, int cols,
    const void *src, const void *indices, void *out, mcStream_t stream
) {
    const uint16_t *sp = reinterpret_cast<const uint16_t *>(src);
    const int64_t *ip = reinterpret_cast<const int64_t *>(indices);
    uint16_t *op = reinterpret_cast<uint16_t *>(out);
    if (vec_bytes == 16) {
        const int vecs = cols / 8;
        const int grid_x = (vecs + block_threads - 1) / block_threads;
        dim3 grid(grid_x, rows_out, 1);
        if (block_threads == 512) {
            eval98993::index_2d_bf16_kernel<512, 8><<<grid, 512, 0, stream>>>(rows_src, rows_out, cols, sp, ip, op);
            return static_cast<int>(mcGetLastError());
        }
        if (block_threads == 256) {
            eval98993::index_2d_bf16_kernel<256, 8><<<grid, 256, 0, stream>>>(rows_src, rows_out, cols, sp, ip, op);
            return static_cast<int>(mcGetLastError());
        }
        if (block_threads == 128) {
            eval98993::index_2d_bf16_kernel<128, 8><<<grid, 128, 0, stream>>>(rows_src, rows_out, cols, sp, ip, op);
            return static_cast<int>(mcGetLastError());
        }
    } else if (vec_bytes == 4 && block_threads == 512) {
        const int vecs = cols / 2;
        const int grid_x = (vecs + 511) / 512;
        dim3 grid(grid_x, rows_out, 1);
        eval98993::index_2d_bf16_kernel<512, 2><<<grid, 512, 0, stream>>>(rows_src, rows_out, cols, sp, ip, op);
        return static_cast<int>(mcGetLastError());
    }
    return mcErrorInvalidValue;
}

extern "C" int launch_index_1d(
    int elem_bytes, int block_threads,
    int len_src, int len_out,
    const void *src, const void *indices, void *out, mcStream_t stream
) {
    const int64_t *ip = reinterpret_cast<const int64_t *>(indices);
    const int grid = (len_out + block_threads - 1) / block_threads;
    if (elem_bytes == 4) {
        const int32_t *sp = reinterpret_cast<const int32_t *>(src);
        int32_t *op = reinterpret_cast<int32_t *>(out);
        if (block_threads == 512) { eval98993::index_1d_kernel<int32_t, 512><<<grid, 512, 0, stream>>>(len_src, len_out, sp, ip, op); return static_cast<int>(mcGetLastError()); }
        if (block_threads == 256) { eval98993::index_1d_kernel<int32_t, 256><<<grid, 256, 0, stream>>>(len_src, len_out, sp, ip, op); return static_cast<int>(mcGetLastError()); }
        if (block_threads == 128) { eval98993::index_1d_kernel<int32_t, 128><<<grid, 128, 0, stream>>>(len_src, len_out, sp, ip, op); return static_cast<int>(mcGetLastError()); }
        if (block_threads == 64) { eval98993::index_1d_kernel<int32_t, 64><<<grid, 64, 0, stream>>>(len_src, len_out, sp, ip, op); return static_cast<int>(mcGetLastError()); }
    } else if (elem_bytes == 8) {
        const int64_t *sp = reinterpret_cast<const int64_t *>(src);
        int64_t *op = reinterpret_cast<int64_t *>(out);
        if (block_threads == 512) { eval98993::index_1d_kernel<int64_t, 512><<<grid, 512, 0, stream>>>(len_src, len_out, sp, ip, op); return static_cast<int>(mcGetLastError()); }
        if (block_threads == 256) { eval98993::index_1d_kernel<int64_t, 256><<<grid, 256, 0, stream>>>(len_src, len_out, sp, ip, op); return static_cast<int>(mcGetLastError()); }
        if (block_threads == 128) { eval98993::index_1d_kernel<int64_t, 128><<<grid, 128, 0, stream>>>(len_src, len_out, sp, ip, op); return static_cast<int>(mcGetLastError()); }
        if (block_threads == 64) { eval98993::index_1d_kernel<int64_t, 64><<<grid, 64, 0, stream>>>(len_src, len_out, sp, ip, op); return static_cast<int>(mcGetLastError()); }
    }
    return mcErrorInvalidValue;
}

extern "C" int launch_rms_norm_pack4_multi(
    int block_threads, int batch, int heads, int dim,
    int x_s0, int x_s1, int out_s0, int out_s1, float eps,
    const void *x, const void *w, void *out, mcStream_t stream
) {
    if (dim != 128) {
        return mcErrorInvalidValue;
    }
    const uint16_t *xp = reinterpret_cast<const uint16_t *>(x);
    const uint16_t *wp = reinterpret_cast<const uint16_t *>(w);
    uint16_t *op = reinterpret_cast<uint16_t *>(out);
    const int total_rows = batch * heads;
    const int rows_per_cta = block_threads / 16;
    const int grid = (total_rows + rows_per_cta - 1) / rows_per_cta;
    if (block_threads == 64) { eval98993::rms_norm_pack4_128_kernel<64><<<grid, 64, 0, stream>>>(xp, wp, op, total_rows, heads, x_s0, x_s1, out_s0, out_s1, eps); return static_cast<int>(mcGetLastError()); }
    if (block_threads == 128) { eval98993::rms_norm_pack4_128_kernel<128><<<grid, 128, 0, stream>>>(xp, wp, op, total_rows, heads, x_s0, x_s1, out_s0, out_s1, eps); return static_cast<int>(mcGetLastError()); }
    if (block_threads == 256) { eval98993::rms_norm_pack4_128_kernel<256><<<grid, 256, 0, stream>>>(xp, wp, op, total_rows, heads, x_s0, x_s1, out_s0, out_s1, eps); return static_cast<int>(mcGetLastError()); }
    if (block_threads == 512) { eval98993::rms_norm_pack4_128_kernel<512><<<grid, 512, 0, stream>>>(xp, wp, op, total_rows, heads, x_s0, x_s1, out_s0, out_s1, eps); return static_cast<int>(mcGetLastError()); }
    return mcErrorInvalidValue;
}

extern "C" int launch_fused_add_rms_norm_2048(
    int block_threads, int rows, float eps,
    void *x, void *residual, const void *w, mcStream_t stream
) {
    uint16_t *xp = reinterpret_cast<uint16_t *>(x);
    uint16_t *rp = reinterpret_cast<uint16_t *>(residual);
    const uint16_t *wp = reinterpret_cast<const uint16_t *>(w);
    if (block_threads == 128) { eval98993::fused_add_rms_norm_2048_kernel<128><<<rows, 128, 0, stream>>>(xp, rp, wp, eps); return static_cast<int>(mcGetLastError()); }
    if (block_threads == 256) { eval98993::fused_add_rms_norm_2048_kernel<256><<<rows, 256, 0, stream>>>(xp, rp, wp, eps); return static_cast<int>(mcGetLastError()); }
    if (block_threads == 512) { eval98993::fused_add_rms_norm_2048_kernel<512><<<rows, 512, 0, stream>>>(xp, rp, wp, eps); return static_cast<int>(mcGetLastError()); }
    return mcErrorInvalidValue;
}

extern "C" int launch_fill_bool(
    int block_threads, int vec_bytes, int n, uint8_t val, void *out, mcStream_t stream
) {
    uint8_t *op = reinterpret_cast<uint8_t *>(out);
    if (vec_bytes == 4 && block_threads == 256) {
        const int grid = (n + 1023) / 1024;
        eval98993::fill_bool_vec4_kernel<256><<<grid, 256, 0, stream>>>(op, n, val);
        return static_cast<int>(mcGetLastError());
    }
    const int grid = (n + block_threads - 1) / block_threads;
    if (block_threads == 128) { eval98993::fill_bool_kernel<128><<<grid, 128, 0, stream>>>(op, n, val); return static_cast<int>(mcGetLastError()); }
    if (block_threads == 256) { eval98993::fill_bool_kernel<256><<<grid, 256, 0, stream>>>(op, n, val); return static_cast<int>(mcGetLastError()); }
    return mcErrorInvalidValue;
}

extern "C" int launch_fill_i32(
    int block_threads, int n, int32_t val, void *out, mcStream_t stream
) {
    int32_t *op = reinterpret_cast<int32_t *>(out);
    const int grid = (n + block_threads - 1) / block_threads;
    if (block_threads == 64) { eval98993::fill_i32_kernel<64><<<grid, 64, 0, stream>>>(op, n, val); return static_cast<int>(mcGetLastError()); }
    if (block_threads == 128) { eval98993::fill_i32_kernel<128><<<grid, 128, 0, stream>>>(op, n, val); return static_cast<int>(mcGetLastError()); }
    if (block_threads == 256) { eval98993::fill_i32_kernel<256><<<grid, 256, 0, stream>>>(op, n, val); return static_cast<int>(mcGetLastError()); }
    return mcErrorInvalidValue;
}

extern "C" int launch_cumsum_i32(
    int block_threads, int n, const void *x, void *out, mcStream_t stream
) {
    if (n > 64) {
        return mcErrorInvalidValue;
    }
    const int32_t *xp = reinterpret_cast<const int32_t *>(x);
    int32_t *op = reinterpret_cast<int32_t *>(out);
    if (block_threads == 64) { eval98993::cumsum_i32_wave_kernel<64><<<1, 64, 0, stream>>>(xp, op, n); return static_cast<int>(mcGetLastError()); }
    if (block_threads == 128) { eval98993::cumsum_i32_wave_kernel<128><<<1, 128, 0, stream>>>(xp, op, n); return static_cast<int>(mcGetLastError()); }
    if (block_threads == 256) { eval98993::cumsum_i32_wave_kernel<256><<<1, 256, 0, stream>>>(xp, op, n); return static_cast<int>(mcGetLastError()); }
    return mcErrorInvalidValue;
}
