// Round 98990 C550 kernels: packed paged online GQA attention, SM byte copy, hoisted-A SIMT GEMM.
#include <mc_runtime.h>
#include <cstdint>
#include <math.h>

namespace eval98990 {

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
// Suite 1: Packed-pool online GQA decode attention (packed_paged_online)
// pool layout: [num_blocks, H_kv, page, 2*D] with strides [H_kv*page*2*D, 2*D, H_kv*2*D, 1]
// =========================================================================
template<int D, int VTile, int BlockThreads>
__global__ void packed_paged_online_gqa_kernel(
    int Hq,
    int Hkv,
    int page_size,
    int seqlen,
    int bt_stride,
    float scale,
    const uint16_t *__restrict__ query,
    const uint16_t *__restrict__ pool,
    const int32_t *__restrict__ block_table,
    uint16_t *__restrict__ out
) {
    constexpr int VEC = 8;  // 16B per lane
    constexpr int LANES_PER_TOKEN = D / VEC;  // 16 for D=128, 8 for D=64
    constexpr int TOKEN_GROUPS = BlockThreads / LANES_PER_TOKEN;
    constexpr int V_LANES = VTile / VEC;      // 8 for VTile=64, 16 for VTile=128
    constexpr int V_WORKERS = BlockThreads / V_LANES;
    constexpr int MAX_PAGES = 64;
    constexpr int MAX_SEQ = 1024;

    const int v_chunks = D / VTile;
    const int hq = blockIdx.x / v_chunks;
    const int v_base = (blockIdx.x % v_chunks) * VTile;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int hkv = hq / (Hq / Hkv);

    __shared__ float q_smem[D];
    __shared__ int32_t page_smem[MAX_PAGES];
    __shared__ float scores_smem[MAX_SEQ];
    __shared__ float row_max_s;
    __shared__ float row_inv_sum_s;
    __shared__ float v_reduce_smem[V_WORKERS][VTile + 4];

    if (tid < D / VEC) {
        Pack<VEC> qp = read_pack<VEC>(query + (static_cast<size_t>(b) * Hq + hq) * D + tid * VEC);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            q_smem[tid * VEC + i] = unpack_bf16(qp.data[i]);
        }
    }
    const int npages = (seqlen + page_size - 1) / page_size;
    for (int p = tid; p < npages; p += BlockThreads) {
        page_smem[p] = block_table[static_cast<size_t>(b) * bt_stride + p];
    }
    __syncthreads();

    const size_t page_tok_stride = static_cast<size_t>(Hkv) * (2 * D);
    const size_t block_elem_stride = static_cast<size_t>(page_size) * page_tok_stride;
    const size_t head_offset = static_cast<size_t>(hkv) * (2 * D);

    // Phase 1: Q·K scores using in-wave lane groups
    const int tg = tid / LANES_PER_TOKEN;
    const int k_lane = tid % LANES_PER_TOKEN;
    const int k_off = k_lane * VEC;
    for (int t = tg; t < seqlen; t += TOKEN_GROUPS) {
        const int blk_id = page_smem[t / page_size];
        const int tok_in_page = t % page_size;
        const uint16_t *k_ptr = pool + static_cast<size_t>(blk_id) * block_elem_stride
                                     + static_cast<size_t>(tok_in_page) * page_tok_stride
                                     + head_offset + k_off;
        Pack<VEC> kp = read_pack<VEC>(k_ptr);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            dot = fmaf(q_smem[k_off + i], unpack_bf16(kp.data[i]), dot);
        }
        #pragma unroll
        for (int delta = LANES_PER_TOKEN / 2; delta > 0; delta /= 2) {
            dot += __shfl_xor(dot, delta, WAVE_SIZE);
        }
        if (k_lane == 0) {
            scores_smem[t] = dot * scale;
        }
    }
    __syncthreads();

    // Phase 2: FP32 softmax across wave 0
    if (tid < WAVE_SIZE) {
        float lmax = -1.0e30f;
        for (int t = tid; t < seqlen; t += WAVE_SIZE) {
            lmax = fmaxf(lmax, scores_smem[t]);
        }
        #pragma unroll
        for (int delta = WAVE_SIZE / 2; delta > 0; delta /= 2) {
            lmax = fmaxf(lmax, __shfl_xor(lmax, delta, WAVE_SIZE));
        }
        if (tid == 0) {
            row_max_s = lmax;
        }
    }
    __syncthreads();

    if (tid < WAVE_SIZE) {
        const float rmax = row_max_s;
        float lsum = 0.0f;
        for (int t = tid; t < seqlen; t += WAVE_SIZE) {
            float ev = expf(scores_smem[t] - rmax);
            scores_smem[t] = ev;
            lsum += ev;
        }
        #pragma unroll
        for (int delta = WAVE_SIZE / 2; delta > 0; delta /= 2) {
            lsum += __shfl_xor(lsum, delta, WAVE_SIZE);
        }
        if (tid == 0) {
            row_inv_sum_s = 1.0f / lsum;
        }
    }
    __syncthreads();

    // Phase 3: Weighted V accumulation across V_WORKERS
    const int vw = tid / V_LANES;
    const int vl = tid % V_LANES;
    const int v_col = v_base + vl * VEC;
    float v_acc[VEC];
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
        v_acc[i] = 0.0f;
    }
    for (int t = vw; t < seqlen; t += V_WORKERS) {
        const float prob = scores_smem[t];
        const int blk_id = page_smem[t / page_size];
        const int tok_in_page = t % page_size;
        const uint16_t *v_ptr = pool + static_cast<size_t>(blk_id) * block_elem_stride
                                     + static_cast<size_t>(tok_in_page) * page_tok_stride
                                     + head_offset + D + v_col;
        Pack<VEC> vp = read_pack<VEC>(v_ptr);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            v_acc[i] = fmaf(prob, unpack_bf16(vp.data[i]), v_acc[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
        v_reduce_smem[vw][vl * VEC + i] = v_acc[i];
    }
    __syncthreads();

    if (tid < VTile) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < V_WORKERS; ++w) {
            sum += v_reduce_smem[w][tid];
        }
        out[(static_cast<size_t>(b) * Hq + hq) * D + v_base + tid] = round_bf16(sum * row_inv_sum_s);
    }
}

// =========================================================================
// Suite 2: SM Vectorized Device-to-Device Copy
// =========================================================================
__global__ void sm_copy_u32_kernel(
    size_t n_u32,
    const uint32_t *__restrict__ src,
    uint32_t *__restrict__ dst
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_u32; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void sm_copy_u128_kernel(
    size_t n_u128,
    const uint4 *__restrict__ src,
    uint4 *__restrict__ dst
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_u128; i += stride) {
        dst[i] = src[i];
    }
}

// =========================================================================
// Suite 3: Hoisted-A Register-SIMT BF16 GEMM (register_simt_contraction)
// A is loaded via 16B Pack<8> and unpacked to FP32 ONCE per K-step outside the NPerSubwave loop.
// =========================================================================
template<int RowsM, int Threads, int SubwaveLanes, int NPerSubwave>
__global__ void hoisted_simt_gemm_bf16_kernel(
    int N,
    int K,
    const uint16_t *__restrict__ A,
    const uint16_t *__restrict__ B,
    uint16_t *__restrict__ C
) {
    constexpr int VEC = 8;
    constexpr int SUBWAVES = Threads / SubwaveLanes;
    constexpr int N_TILE = SUBWAVES * NPerSubwave;

    const int tid = threadIdx.x;
    const int sw_id = tid / SubwaveLanes;
    const int sw_lane = tid % SubwaveLanes;
    const int n_base = blockIdx.x * N_TILE + sw_id * NPerSubwave;
    if (n_base >= N) {
        return;
    }

    float acc[RowsM][NPerSubwave];
    #pragma unroll
    for (int m = 0; m < RowsM; ++m) {
        #pragma unroll
        for (int np = 0; np < NPerSubwave; ++np) {
            acc[m][np] = 0.0f;
        }
    }

    const int k_step = SubwaveLanes * VEC;
    for (int k = sw_lane * VEC; k < K; k += k_step) {
        float a_f[RowsM][VEC];
        #pragma unroll
        for (int m = 0; m < RowsM; ++m) {
            Pack<VEC> ap = read_pack<VEC>(A + static_cast<size_t>(m) * K + k);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                a_f[m][i] = unpack_bf16(ap.data[i]);
            }
        }
        #pragma unroll
        for (int np = 0; np < NPerSubwave; ++np) {
            const int n_idx = n_base + np;
            if (n_idx < N) {
                Pack<VEC> bp = read_pack<VEC>(B + static_cast<size_t>(n_idx) * K + k);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    const float bv = unpack_bf16(bp.data[i]);
                    #pragma unroll
                    for (int m = 0; m < RowsM; ++m) {
                        acc[m][np] = fmaf(a_f[m][i], bv, acc[m][np]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < RowsM; ++m) {
        #pragma unroll
        for (int np = 0; np < NPerSubwave; ++np) {
            float v = acc[m][np];
            #pragma unroll
            for (int delta = SubwaveLanes / 2; delta > 0; delta /= 2) {
                v += __shfl_xor(v, delta, WAVE_SIZE);
            }
            if (sw_lane == 0 && (n_base + np) < N) {
                C[static_cast<size_t>(m) * N + (n_base + np)] = round_bf16(v);
            }
        }
    }
}

}  // namespace eval98990

// =========================================================================
// C ABI Launchers
// =========================================================================
extern "C" int launch_packed_paged_online(
    int v_tile, int block_threads,
    int b, int hq, int hkv, int d, int page_size, int seqlen, int bt_stride,
    float scale,
    const void *query, const void *pool, const void *block_table, void *out,
    mcStream_t stream
) {
    const uint16_t *qp = reinterpret_cast<const uint16_t *>(query);
    const uint16_t *pp = reinterpret_cast<const uint16_t *>(pool);
    const int32_t *bt = reinterpret_cast<const int32_t *>(block_table);
    uint16_t *op = reinterpret_cast<uint16_t *>(out);
    dim3 grid(hq * (d / v_tile), b);

    if (d == 128 && v_tile == 64 && block_threads == 512) {
        eval98990::packed_paged_online_gqa_kernel<128, 64, 512><<<grid, 512, 0, stream>>>(
            hq, hkv, page_size, seqlen, bt_stride, scale, qp, pp, bt, op);
        return static_cast<int>(mcGetLastError());
    }
    if (d == 128 && v_tile == 64 && block_threads == 256) {
        eval98990::packed_paged_online_gqa_kernel<128, 64, 256><<<grid, 256, 0, stream>>>(
            hq, hkv, page_size, seqlen, bt_stride, scale, qp, pp, bt, op);
        return static_cast<int>(mcGetLastError());
    }
    if (d == 128 && v_tile == 128 && block_threads == 512) {
        eval98990::packed_paged_online_gqa_kernel<128, 128, 512><<<grid, 512, 0, stream>>>(
            hq, hkv, page_size, seqlen, bt_stride, scale, qp, pp, bt, op);
        return static_cast<int>(mcGetLastError());
    }
    if (d == 64 && v_tile == 64 && block_threads == 512) {
        eval98990::packed_paged_online_gqa_kernel<64, 64, 512><<<grid, 512, 0, stream>>>(
            hq, hkv, page_size, seqlen, bt_stride, scale, qp, pp, bt, op);
        return static_cast<int>(mcGetLastError());
    }
    if (d == 64 && v_tile == 32 && block_threads == 512) {
        eval98990::packed_paged_online_gqa_kernel<64, 32, 512><<<grid, 512, 0, stream>>>(
            hq, hkv, page_size, seqlen, bt_stride, scale, qp, pp, bt, op);
        return static_cast<int>(mcGetLastError());
    }
    if (d == 64 && v_tile == 64 && block_threads == 256) {
        eval98990::packed_paged_online_gqa_kernel<64, 64, 256><<<grid, 256, 0, stream>>>(
            hq, hkv, page_size, seqlen, bt_stride, scale, qp, pp, bt, op);
        return static_cast<int>(mcGetLastError());
    }
    return mcErrorInvalidValue;
}

extern "C" int launch_sm_copy_vec(
    int vec_bytes, int block_threads, int64_t total_bytes,
    const void *src, void *dst, mcStream_t stream
) {
    if (vec_bytes == 4) {
        size_t n_u32 = static_cast<size_t>(total_bytes) / 4;
        size_t grid = (n_u32 + static_cast<size_t>(block_threads) - 1) / static_cast<size_t>(block_threads);
        if (grid < 1) grid = 1;
        if (grid > 65535) grid = 65535;
        eval98990::sm_copy_u32_kernel<<<static_cast<unsigned>(grid), block_threads, 0, stream>>>(
            n_u32, reinterpret_cast<const uint32_t *>(src), reinterpret_cast<uint32_t *>(dst));
        return static_cast<int>(mcGetLastError());
    }
    if (vec_bytes == 16) {
        size_t n_u128 = static_cast<size_t>(total_bytes) / 16;
        size_t grid = (n_u128 + static_cast<size_t>(block_threads) - 1) / static_cast<size_t>(block_threads);
        if (grid < 1) grid = 1;
        if (grid > 65535) grid = 65535;
        eval98990::sm_copy_u128_kernel<<<static_cast<unsigned>(grid), block_threads, 0, stream>>>(
            n_u128, reinterpret_cast<const uint4 *>(src), reinterpret_cast<uint4 *>(dst));
        return static_cast<int>(mcGetLastError());
    }
    return mcErrorInvalidValue;
}

template<int RowsM>
static int dispatch_hoisted_simt_gemm(
    int n_tile, int blk, int sw, int np,
    int N, int K,
    const uint16_t *A, const uint16_t *B, uint16_t *C,
    mcStream_t stream
) {
    const int grid = (N + n_tile - 1) / n_tile;
    if (n_tile == 4 && blk == 128 && sw == 64 && np == 2) {
        eval98990::hoisted_simt_gemm_bf16_kernel<RowsM, 128, 64, 2><<<grid, 128, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (n_tile == 4 && blk == 256 && sw == 64 && np == 1) {
        eval98990::hoisted_simt_gemm_bf16_kernel<RowsM, 256, 64, 1><<<grid, 256, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (n_tile == 8 && blk == 256 && sw == 64 && np == 2) {
        eval98990::hoisted_simt_gemm_bf16_kernel<RowsM, 256, 64, 2><<<grid, 256, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (n_tile == 8 && blk == 512 && sw == 64 && np == 1) {
        eval98990::hoisted_simt_gemm_bf16_kernel<RowsM, 512, 64, 1><<<grid, 512, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (n_tile == 16 && blk == 256 && sw == 64 && np == 4) {
        eval98990::hoisted_simt_gemm_bf16_kernel<RowsM, 256, 64, 4><<<grid, 256, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (n_tile == 16 && blk == 512 && sw == 64 && np == 2) {
        eval98990::hoisted_simt_gemm_bf16_kernel<RowsM, 512, 64, 2><<<grid, 512, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (n_tile == 16 && blk == 128 && sw == 32 && np == 4) {
        eval98990::hoisted_simt_gemm_bf16_kernel<RowsM, 128, 32, 4><<<grid, 128, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    return mcErrorInvalidValue;
}

extern "C" int launch_hoisted_simt_gemm_bf16(
    int M, int n_tile, int blk, int sw, int np,
    int N, int K,
    const void *A, const void *B, void *C, mcStream_t stream
) {
    const uint16_t *ap = reinterpret_cast<const uint16_t *>(A);
    const uint16_t *bp = reinterpret_cast<const uint16_t *>(B);
    uint16_t *cp = reinterpret_cast<uint16_t *>(C);
    if (M == 1) return dispatch_hoisted_simt_gemm<1>(n_tile, blk, sw, np, N, K, ap, bp, cp, stream);
    if (M == 2) return dispatch_hoisted_simt_gemm<2>(n_tile, blk, sw, np, N, K, ap, bp, cp, stream);
    if (M == 4) return dispatch_hoisted_simt_gemm<4>(n_tile, blk, sw, np, N, K, ap, bp, cp, stream);
    if (M == 8) return dispatch_hoisted_simt_gemm<8>(n_tile, blk, sw, np, N, K, ap, bp, cp, stream);
    return mcErrorInvalidValue;
}
