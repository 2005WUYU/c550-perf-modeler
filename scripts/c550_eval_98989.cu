// Round 98989 C550 kernels: HBM active-CU scaling probe, slim BF16 GEMM, RoPE, ArgMax, RMSNorm ext, and 32-bit packed TopK-Softmax.
#include <mc_runtime.h>
#include <cstdint>
#include <math.h>

namespace eval98989 {

constexpr int WAVE_SIZE = 64;
constexpr unsigned long long FULL_WAVE = ~0ULL;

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
// Suite 1: Empty Grid Launch & HBM Active-CU Scaling Probe
// =========================================================================
__global__ void empty_grid_kernel() {
}

__global__ void hbm_cu_stream_probe_kernel(
    size_t n_vec4,
    const uint4 *__restrict__ src,
    float *__restrict__ out
) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    for (size_t idx = gid; idx < n_vec4; idx += stride) {
        uint4 v = src[idx];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    #pragma unroll
    for (int delta = WAVE_SIZE / 2; delta > 0; delta /= 2) {
        acc ^= __shfl_xor(acc, delta, WAVE_SIZE);
    }
    if ((threadIdx.x & (WAVE_SIZE - 1)) == 0) {
        out[static_cast<size_t>(blockIdx.x) * (blockDim.x / WAVE_SIZE) + (threadIdx.x / WAVE_SIZE)] = static_cast<float>(acc & 0xFFFFU);
    }
}

// =========================================================================
// Suite 2: White-box TN BF16 Slim GEMM (M in {2, 4, 8})
// C[M, N] = A[M, K] @ B[N, K]^T (B stored row-major [N, K])
// =========================================================================
template<int RowsM, int Threads, int SubwaveLanes, int NPerSubwave>
__global__ void slim_gemm_bf16_kernel(
    int N,
    int K,
    const uint16_t *__restrict__ A,
    const uint16_t *__restrict__ B,
    uint16_t *__restrict__ C
) {
    constexpr int VEC = 8;  // 16B load per lane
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
        Pack<VEC> a_pack[RowsM];
        #pragma unroll
        for (int m = 0; m < RowsM; ++m) {
            a_pack[m] = read_pack<VEC>(A + static_cast<size_t>(m) * K + k);
        }
        #pragma unroll
        for (int np = 0; np < NPerSubwave; ++np) {
            const int n_idx = n_base + np;
            if (n_idx < N) {
                Pack<VEC> b_pack = read_pack<VEC>(B + static_cast<size_t>(n_idx) * K + k);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float bv = unpack_bf16(b_pack.data[i]);
                    #pragma unroll
                    for (int m = 0; m < RowsM; ++m) {
                        acc[m][np] = fmaf(unpack_bf16(a_pack[m].data[i]), bv, acc[m][np]);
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

template<int RowsM, int Threads, int SubwaveLanes, int NPerSubwave, int SplitK>
__global__ void slim_gemm_bf16_splitk_stage1(
    int N,
    int K,
    const uint16_t *__restrict__ A,
    const uint16_t *__restrict__ B,
    float *__restrict__ workspace
) {
    constexpr int VEC = 8;
    constexpr int SUBWAVES = Threads / SubwaveLanes;
    constexpr int N_TILE = SUBWAVES * NPerSubwave;

    const int tid = threadIdx.x;
    const int sw_id = tid / SubwaveLanes;
    const int sw_lane = tid % SubwaveLanes;
    const int n_base = blockIdx.x * N_TILE + sw_id * NPerSubwave;
    const int sk = blockIdx.y;
    if (n_base >= N) {
        return;
    }

    const int k_per_split = K / SplitK;
    const int k_begin = sk * k_per_split;
    const int k_end = (sk + 1 == SplitK) ? K : (k_begin + k_per_split);

    float acc[RowsM][NPerSubwave];
    #pragma unroll
    for (int m = 0; m < RowsM; ++m) {
        #pragma unroll
        for (int np = 0; np < NPerSubwave; ++np) {
            acc[m][np] = 0.0f;
        }
    }

    const int k_step = SubwaveLanes * VEC;
    for (int k = k_begin + sw_lane * VEC; k < k_end; k += k_step) {
        Pack<VEC> a_pack[RowsM];
        #pragma unroll
        for (int m = 0; m < RowsM; ++m) {
            a_pack[m] = read_pack<VEC>(A + static_cast<size_t>(m) * K + k);
        }
        #pragma unroll
        for (int np = 0; np < NPerSubwave; ++np) {
            const int n_idx = n_base + np;
            if (n_idx < N) {
                Pack<VEC> b_pack = read_pack<VEC>(B + static_cast<size_t>(n_idx) * K + k);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float bv = unpack_bf16(b_pack.data[i]);
                    #pragma unroll
                    for (int m = 0; m < RowsM; ++m) {
                        acc[m][np] = fmaf(unpack_bf16(a_pack[m].data[i]), bv, acc[m][np]);
                    }
                }
            }
        }
    }

    const size_t slice_stride = static_cast<size_t>(RowsM) * N;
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
                workspace[static_cast<size_t>(sk) * slice_stride + static_cast<size_t>(m) * N + (n_base + np)] = v;
            }
        }
    }
}

template<int SplitK>
__global__ void slim_gemm_bf16_splitk_stage2(
    int total_mn,
    const float *__restrict__ workspace,
    uint16_t *__restrict__ C
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_mn) {
        return;
    }
    float sum = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < SplitK; ++sk) {
        sum += workspace[static_cast<size_t>(sk) * total_mn + idx];
    }
    C[idx] = round_bf16(sum);
}

// =========================================================================
// Suite 3A: Fused BF16->FP32->BF16 RoPE for K and Q
// =========================================================================
template<int Elements>
__global__ void rope_kq_bf16_kernel(
    int B,
    int Hk,
    int Hq,
    int D,
    const uint16_t *__restrict__ k_in,
    const uint16_t *__restrict__ q_in,
    const uint16_t *__restrict__ cosine,
    const uint16_t *__restrict__ sine,
    uint16_t *__restrict__ k_out,
    uint16_t *__restrict__ q_out
) {
    const int half_d = D / 2;
    const int vecs_per_head = half_d / Elements;
    const int total_heads = Hk + Hq;
    const int total_vecs = B * total_heads * vecs_per_head;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_vecs) {
        return;
    }
    const int vec_id = tid % vecs_per_head;
    const int head_combo = tid / vecs_per_head;
    const int head_idx = head_combo % total_heads;
    const int batch = head_combo / total_heads;
    const int col = vec_id * Elements;

    Pack<Elements> c_pack = read_pack<Elements>(cosine + static_cast<size_t>(batch) * half_d + col);
    Pack<Elements> s_pack = read_pack<Elements>(sine + static_cast<size_t>(batch) * half_d + col);

    const bool is_k = (head_idx < Hk);
    const int local_h = is_k ? head_idx : (head_idx - Hk);
    const int num_h = is_k ? Hk : Hq;
    const size_t base = (static_cast<size_t>(batch) * num_h + local_h) * D + col;
    const uint16_t *src = (is_k ? k_in : q_in) + base;
    uint16_t *dst = (is_k ? k_out : q_out) + base;

    Pack<Elements> l_pack = read_pack<Elements>(src);
    Pack<Elements> r_pack = read_pack<Elements>(src + half_d);
    Pack<Elements> out_l, out_r;
    #pragma unroll
    for (int i = 0; i < Elements; ++i) {
        float lv = unpack_bf16(l_pack.data[i]);
        float rv = unpack_bf16(r_pack.data[i]);
        float cv = unpack_bf16(c_pack.data[i]);
        float sv = unpack_bf16(s_pack.data[i]);
        out_l.data[i] = round_bf16(lv * cv - rv * sv);
        out_r.data[i] = round_bf16(rv * cv + lv * sv);
    }
    write_pack<Elements>(dst, out_l);
    write_pack<Elements>(dst + half_d, out_r);
}

// =========================================================================
// Suite 3B: Two-Stage Vectorized BF16 ArgMax
// =========================================================================
template<int Threads>
__global__ void argmax_bf16_stage1(
    int rows,
    int cols,
    const uint16_t *__restrict__ x,
    float *__restrict__ ws_val,
    int32_t *__restrict__ ws_idx
) {
    constexpr int VEC = 8;
    const int slice = blockIdx.x;
    const int slices = gridDim.x;
    const int row = blockIdx.y;
    if (row >= rows) {
        return;
    }

    const int cols_vecs = cols / VEC;
    const uint16_t *row_ptr = x + static_cast<size_t>(row) * cols;

    float best_v = -INFINITY;
    int32_t best_i = cols;
    const int stride = slices * Threads;
    for (int vid = slice * Threads + threadIdx.x; vid < cols_vecs; vid += stride) {
        const int col = vid * VEC;
        Pack<VEC> p = read_pack<VEC>(row_ptr + col);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            float v = unpack_bf16(p.data[i]);
            int32_t idx = col + i;
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }

    #pragma unroll
    for (int delta = WAVE_SIZE / 2; delta > 0; delta /= 2) {
        float ov = __shfl_xor(best_v, delta, WAVE_SIZE);
        int32_t oi = __shfl_xor(best_i, delta, WAVE_SIZE);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    constexpr int WAVES = Threads / WAVE_SIZE;
    __shared__ float s_val[WAVES];
    __shared__ int32_t s_idx[WAVES];
    const int wid = threadIdx.x / WAVE_SIZE;
    const int lane = threadIdx.x % WAVE_SIZE;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float fv = (lane < WAVES) ? s_val[lane] : -INFINITY;
        int32_t fi = (lane < WAVES) ? s_idx[lane] : cols;
        #pragma unroll
        for (int delta = WAVE_SIZE / 2; delta > 0; delta /= 2) {
            float ov = __shfl_xor(fv, delta, WAVE_SIZE);
            int32_t oi = __shfl_xor(fi, delta, WAVE_SIZE);
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        if (lane == 0) {
            ws_val[static_cast<size_t>(row) * slices + slice] = fv;
            ws_idx[static_cast<size_t>(row) * slices + slice] = fi;
        }
    }
}

__global__ void argmax_bf16_stage2(
    int slices,
    const float *__restrict__ ws_val,
    const int32_t *__restrict__ ws_idx,
    int64_t *__restrict__ out_idx
) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const float *rv = ws_val + static_cast<size_t>(row) * slices;
    const int32_t *ri = ws_idx + static_cast<size_t>(row) * slices;

    float best_v = -INFINITY;
    int32_t best_i = 0x7FFFFFFF;
    for (int s = lane; s < slices; s += WAVE_SIZE) {
        float v = rv[s];
        int32_t idx = ri[s];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    #pragma unroll
    for (int delta = WAVE_SIZE / 2; delta > 0; delta /= 2) {
        float ov = __shfl_xor(best_v, delta, WAVE_SIZE);
        int32_t oi = __shfl_xor(best_i, delta, WAVE_SIZE);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        out_idx[row] = static_cast<int64_t>(best_i);
    }
}

// =========================================================================
// Suite 3C: RMSNorm Extensions (512-thread tiny 1x2x128 & 512-thread block D=2048)
// =========================================================================
__global__ void rms_norm_blk512_tiny_kernel(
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
    constexpr int VEC = 8;
    constexpr int LANES = DIM / VEC;  // 16
    const int tid = threadIdx.x;
    const int row = tid / LANES;
    const int lane = tid % LANES;
    if (row >= total_rows) {
        return;
    }
    const int batch = row / heads;
    const int head = row % heads;
    const uint16_t *xp = x + static_cast<size_t>(batch) * x_s0 + static_cast<size_t>(head) * x_s1;
    uint16_t *op = out + static_cast<size_t>(batch) * out_s0 + static_cast<size_t>(head) * out_s1;
    const int col = lane * VEC;
    Pack<VEC> xv = read_pack<VEC>(xp + col);
    Pack<VEC> wv = read_pack<VEC>(weight + col);
    float xf[VEC];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
        float v = unpack_bf16(xv.data[i]);
        xf[i] = v;
        sq += v * v;
    }
    #pragma unroll
    for (int delta = LANES / 2; delta > 0; delta /= 2) {
        sq += __shfl_xor(sq, delta, WAVE_SIZE);
    }
    const float inv = rsqrtf(sq / static_cast<float>(DIM) + eps);
    Pack<VEC> yv;
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
        float nrm = unpack_bf16(round_bf16(xf[i] * inv));
        yv.data[i] = round_bf16(nrm * unpack_bf16(wv.data[i]));
    }
    write_pack<VEC>(op + col, yv);
}

template<int Dim, int Threads, int Elements>
__global__ void rms_norm_block_kernel(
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
    const int row = blockIdx.x;
    if (row >= total_rows) {
        return;
    }
    const int tid = threadIdx.x;
    const int batch = row / heads;
    const int head = row % heads;
    const uint16_t *xp = x + static_cast<size_t>(batch) * x_s0 + static_cast<size_t>(head) * x_s1;
    uint16_t *op = out + static_cast<size_t>(batch) * out_s0 + static_cast<size_t>(head) * out_s1;

    const int col = tid * Elements;
    Pack<Elements> xv = read_pack<Elements>(xp + col);
    Pack<Elements> wv = read_pack<Elements>(weight + col);
    float xf[Elements];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < Elements; ++i) {
        float v = unpack_bf16(xv.data[i]);
        xf[i] = v;
        sq += v * v;
    }
    #pragma unroll
    for (int delta = WAVE_SIZE / 2; delta > 0; delta /= 2) {
        sq += __shfl_xor(sq, delta, WAVE_SIZE);
    }
    constexpr int WAVES = Threads / WAVE_SIZE;
    __shared__ float s_sum[WAVES];
    if ((tid % WAVE_SIZE) == 0) {
        s_sum[tid / WAVE_SIZE] = sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WAVES; ++w) {
            tot += s_sum[w];
        }
        s_sum[0] = rsqrtf(tot / static_cast<float>(Dim) + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    Pack<Elements> yv;
    #pragma unroll
    for (int i = 0; i < Elements; ++i) {
        float nrm = unpack_bf16(round_bf16(xf[i] * inv));
        yv.data[i] = round_bf16(nrm * unpack_bf16(wv.data[i]));
    }
    write_pack<Elements>(op + col, yv);
}

// =========================================================================
// Suite 4: Packed-32b Key-Index Sub-Wave Fused TopK Softmax (1 shfl/hop)
// =========================================================================
__device__ inline uint16_t encode_ordered_bf16(uint16_t raw) {
    uint16_t bits = (raw == 0x8000U) ? 0x0000U : raw;
    return (bits & 0x8000U) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000U);
}

__device__ inline float decode_ordered_bf16(uint16_t key) {
    uint16_t raw = (key & 0x8000U) ? static_cast<uint16_t>(key & 0x7FFFU) : static_cast<uint16_t>(~key);
    return unpack_bf16(raw);
}

template<int PerLane, int SubGroup, int WavesPerCTA, int MaxK>
__global__ void packed32_topk_softmax_kernel(
    const uint16_t *__restrict__ logits,
    const uint8_t *__restrict__ padding,
    float *__restrict__ weights,
    int32_t *__restrict__ ids,
    int32_t *__restrict__ indices,
    int rows,
    int k
) {
    constexpr int ROWS_PER_WAVE = WAVE_SIZE / SubGroup;
    constexpr int EXPERTS = SubGroup * PerLane;

    const int tid = threadIdx.x;
    const int wave_id = tid / WAVE_SIZE;
    const int lane = tid % WAVE_SIZE;
    const int sub_row = lane / SubGroup;
    const int sub_lane = lane % SubGroup;
    const int row = (blockIdx.x * WavesPerCTA + wave_id) * ROWS_PER_WAVE + sub_row;
    if (row >= rows) {
        return;
    }

    if (padding != nullptr && padding[row] != 0) {
        if (sub_lane < k) {
            weights[static_cast<size_t>(row) * k + sub_lane] = 0.0f;
            ids[static_cast<size_t>(row) * k + sub_lane] = -1;
            indices[static_cast<size_t>(row) * k + sub_lane] = row + sub_lane * rows;
        }
        return;
    }

    const uint16_t *row_logits = logits + static_cast<size_t>(row) * EXPERTS;
    uint32_t pkts[PerLane];
    uint32_t alive = (1U << PerLane) - 1U;
    #pragma unroll
    for (int u = 0; u < PerLane; ++u) {
        int col = sub_lane * PerLane + u;
        uint16_t key = encode_ordered_bf16(row_logits[col]);
        pkts[u] = (static_cast<uint32_t>(key) << 16) | static_cast<uint32_t>(0xFFFFU - col);
    }

    float max_x = 0.0f;
    float exp_sum = 0.0f;
    float top_exp[MaxK];
    int32_t top_col[MaxK];

    for (int t = 0; t < k; ++t) {
        uint32_t best = 0U;
        #pragma unroll
        for (int u = 0; u < PerLane; ++u) {
            if ((alive & (1U << u)) && pkts[u] >= best) {
                best = pkts[u];
            }
        }
        #pragma unroll
        for (int delta = SubGroup / 2; delta > 0; delta /= 2) {
            uint32_t other = __shfl_xor(best, delta, WAVE_SIZE);
            if (other > best) {
                best = other;
            }
        }
        int32_t win_col = 0xFFFF - static_cast<int32_t>(best & 0xFFFFU);
        float win_val = decode_ordered_bf16(static_cast<uint16_t>(best >> 16));
        if (t == 0) {
            max_x = win_val;
        }
        float ev = expf(win_val - max_x);
        exp_sum += ev;
        top_exp[t] = ev;
        top_col[t] = win_col;
        if ((win_col / PerLane) == sub_lane) {
            alive &= ~(1U << (win_col % PerLane));
        }
    }

    const float inv_sum = 1.0f / exp_sum;
    if (sub_lane < k) {
        weights[static_cast<size_t>(row) * k + sub_lane] = top_exp[sub_lane] * inv_sum;
        ids[static_cast<size_t>(row) * k + sub_lane] = top_col[sub_lane];
        indices[static_cast<size_t>(row) * k + sub_lane] = row + sub_lane * rows;
    }
}

}  // namespace eval98989

// =========================================================================
// C ABI Launchers
// =========================================================================
extern "C" int launch_empty_grid_probe(int grid_blocks, int block_threads, mcStream_t stream) {
    eval98989::empty_grid_kernel<<<grid_blocks, block_threads, 0, stream>>>();
    return static_cast<int>(mcGetLastError());
}

extern "C" int launch_hbm_cu_probe(
    int grid_blocks,
    int block_threads,
    int64_t n_vec4,
    const void *src,
    float *out,
    mcStream_t stream
) {
    eval98989::hbm_cu_stream_probe_kernel<<<grid_blocks, block_threads, 0, stream>>>(
        static_cast<size_t>(n_vec4),
        reinterpret_cast<const uint4 *>(src),
        out
    );
    return static_cast<int>(mcGetLastError());
}

template<int RowsM>
static int dispatch_slim_gemm(
    int variant, int N, int K,
    const uint16_t *A, const uint16_t *B, uint16_t *C,
    float *workspace, mcStream_t stream
) {
    if (variant == 0) {
        int grid = (N + 15) / 16;
        eval98989::slim_gemm_bf16_kernel<RowsM, 128, 16, 2><<<grid, 128, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (variant == 1) {
        int grid = (N + 15) / 16;
        eval98989::slim_gemm_bf16_kernel<RowsM, 256, 16, 1><<<grid, 256, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (variant == 2) {
        int grid = (N + 15) / 16;
        eval98989::slim_gemm_bf16_kernel<RowsM, 512, 32, 1><<<grid, 512, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (variant == 3) {
        int grid = (N + 7) / 8;
        eval98989::slim_gemm_bf16_kernel<RowsM, 256, 32, 1><<<grid, 256, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (variant == 4) {
        int grid = (N + 3) / 4;
        eval98989::slim_gemm_bf16_kernel<RowsM, 256, 64, 1><<<grid, 256, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (variant == 5) {
        constexpr int SK = 8;
        dim3 grid((N + 15) / 16, SK);
        eval98989::slim_gemm_bf16_splitk_stage1<RowsM, 512, 32, 1, SK><<<grid, 512, 0, stream>>>(
            N, K, A, B, workspace
        );
        int rc = static_cast<int>(mcGetLastError());
        if (rc) return rc;
        int total_mn = RowsM * N;
        int red_grid = (total_mn + 255) / 256;
        eval98989::slim_gemm_bf16_splitk_stage2<SK><<<red_grid, 256, 0, stream>>>(
            total_mn, workspace, C
        );
        return static_cast<int>(mcGetLastError());
    }
    return mcErrorInvalidValue;
}

extern "C" int launch_slim_gemm_bf16(
    int variant, int M, int N, int K,
    const uint16_t *A, const uint16_t *B, uint16_t *C,
    float *workspace, mcStream_t stream
) {
    if (M == 2) return dispatch_slim_gemm<2>(variant, N, K, A, B, C, workspace, stream);
    if (M == 4) return dispatch_slim_gemm<4>(variant, N, K, A, B, C, workspace, stream);
    if (M == 8) return dispatch_slim_gemm<8>(variant, N, K, A, B, C, workspace, stream);
    return mcErrorInvalidValue;
}

extern "C" int launch_rope_kq_bf16(
    int block_threads, int vec_elems,
    int B, int Hk, int Hq, int D,
    const uint16_t *k_in, const uint16_t *q_in,
    const uint16_t *cosine, const uint16_t *sine,
    uint16_t *k_out, uint16_t *q_out, mcStream_t stream
) {
    const int total_vecs = B * (Hk + Hq) * ((D / 2) / vec_elems);
    const int grid = (total_vecs + block_threads - 1) / block_threads;
    if (vec_elems == 4) {
        eval98989::rope_kq_bf16_kernel<4><<<grid, block_threads, 0, stream>>>(
            B, Hk, Hq, D, k_in, q_in, cosine, sine, k_out, q_out
        );
        return static_cast<int>(mcGetLastError());
    }
    if (vec_elems == 8) {
        eval98989::rope_kq_bf16_kernel<8><<<grid, block_threads, 0, stream>>>(
            B, Hk, Hq, D, k_in, q_in, cosine, sine, k_out, q_out
        );
        return static_cast<int>(mcGetLastError());
    }
    return mcErrorInvalidValue;
}

extern "C" int launch_argmax_bf16(
    int block_threads, int slices_per_row,
    int rows, int cols,
    const uint16_t *x, int64_t *out_idx,
    float *ws_val, int32_t *ws_idx, mcStream_t stream
) {
    dim3 grid(slices_per_row, rows);
    if (block_threads == 512) {
        eval98989::argmax_bf16_stage1<512><<<grid, 512, 0, stream>>>(rows, cols, x, ws_val, ws_idx);
    } else if (block_threads == 256) {
        eval98989::argmax_bf16_stage1<256><<<grid, 256, 0, stream>>>(rows, cols, x, ws_val, ws_idx);
    } else {
        return mcErrorInvalidValue;
    }
    int rc = static_cast<int>(mcGetLastError());
    if (rc) return rc;
    eval98989::argmax_bf16_stage2<<<rows, 64, 0, stream>>>(slices_per_row, ws_val, ws_idx, out_idx);
    return static_cast<int>(mcGetLastError());
}

extern "C" int launch_rms_norm_ext(
    int mode, int batch, int heads, int dim,
    int x_s0, int x_s1, int out_s0, int out_s1, float eps,
    const uint16_t *x, const uint16_t *w, uint16_t *out, mcStream_t stream
) {
    const int total_rows = batch * heads;
    if (mode == 0 && dim == 128 && total_rows <= 32) {
        eval98989::rms_norm_blk512_tiny_kernel<<<1, 512, 0, stream>>>(
            x, w, out, total_rows, heads, x_s0, x_s1, out_s0, out_s1, eps
        );
        return static_cast<int>(mcGetLastError());
    }
    if (mode == 1 && dim == 2048) {
        eval98989::rms_norm_block_kernel<2048, 512, 4><<<total_rows, 512, 0, stream>>>(
            x, w, out, total_rows, heads, x_s0, x_s1, out_s0, out_s1, eps
        );
        return static_cast<int>(mcGetLastError());
    }
    return mcErrorInvalidValue;
}

extern "C" int launch_packed32_topk_softmax(
    int group_lanes, int waves_per_cta,
    int rows, int experts, int k,
    const uint16_t *logits, const uint8_t *padding,
    float *weights, int32_t *ids, int32_t *indices, mcStream_t stream
) {
    if (experts == 64 && group_lanes == 16 && waves_per_cta == 1 && k <= 8) {
        int grid = (rows + 3) / 4;
        eval98989::packed32_topk_softmax_kernel<4, 16, 1, 8><<<grid, 64, 0, stream>>>(
            logits, padding, weights, ids, indices, rows, k
        );
        return static_cast<int>(mcGetLastError());
    }
    if (experts == 64 && group_lanes == 32 && waves_per_cta == 1 && k <= 8) {
        int grid = (rows + 1) / 2;
        eval98989::packed32_topk_softmax_kernel<2, 32, 1, 8><<<grid, 64, 0, stream>>>(
            logits, padding, weights, ids, indices, rows, k
        );
        return static_cast<int>(mcGetLastError());
    }
    if (experts == 128 && group_lanes == 32 && waves_per_cta == 1 && k <= 8) {
        int grid = (rows + 1) / 2;
        eval98989::packed32_topk_softmax_kernel<4, 32, 1, 8><<<grid, 64, 0, stream>>>(
            logits, padding, weights, ids, indices, rows, k
        );
        return static_cast<int>(mcGetLastError());
    }
    if (experts == 128 && group_lanes == 32 && waves_per_cta == 4 && k <= 8) {
        int grid = (rows + 7) / 8;
        eval98989::packed32_topk_softmax_kernel<4, 32, 4, 8><<<grid, 256, 0, stream>>>(
            logits, padding, weights, ids, indices, rows, k
        );
        return static_cast<int>(mcGetLastError());
    }
    if (experts == 128 && group_lanes == 16 && waves_per_cta == 1 && k <= 8) {
        int grid = (rows + 3) / 4;
        eval98989::packed32_topk_softmax_kernel<8, 16, 1, 8><<<grid, 64, 0, stream>>>(
            logits, padding, weights, ids, indices, rows, k
        );
        return static_cast<int>(mcGetLastError());
    }
    if (experts == 128 && group_lanes == 32 && waves_per_cta == 1 && k <= 16) {
        int grid = (rows + 1) / 2;
        eval98989::packed32_topk_softmax_kernel<4, 32, 1, 16><<<grid, 64, 0, stream>>>(
            logits, padding, weights, ids, indices, rows, k
        );
        return static_cast<int>(mcGetLastError());
    }
    if (experts == 128 && group_lanes == 16 && waves_per_cta == 1 && k <= 16) {
        int grid = (rows + 3) / 4;
        eval98989::packed32_topk_softmax_kernel<8, 16, 1, 16><<<grid, 64, 0, stream>>>(
            logits, padding, weights, ids, indices, rows, k
        );
        return static_cast<int>(mcGetLastError());
    }
    if (experts == 256 && group_lanes == 32 && waves_per_cta == 4 && k <= 8) {
        int grid = (rows + 7) / 8;
        eval98989::packed32_topk_softmax_kernel<8, 32, 4, 8><<<grid, 256, 0, stream>>>(
            logits, padding, weights, ids, indices, rows, k
        );
        return static_cast<int>(mcGetLastError());
    }
    if (experts == 256 && group_lanes == 64 && waves_per_cta == 4 && k <= 8) {
        int grid = (rows + 3) / 4;
        eval98989::packed32_topk_softmax_kernel<4, 64, 4, 8><<<grid, 256, 0, stream>>>(
            logits, padding, weights, ids, indices, rows, k
        );
        return static_cast<int>(mcGetLastError());
    }
    return mcErrorInvalidValue;
}
