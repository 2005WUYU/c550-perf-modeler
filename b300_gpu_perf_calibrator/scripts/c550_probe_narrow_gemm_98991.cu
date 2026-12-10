// Narrow-N & small-M BF16 GEMM launchers for Round 98991 (BSM native_panel + Split-K MMA + Hoisted SIMT).
#define C550_PANEL_DEVICE_ONLY
#include "operator_native_panel.cu"

namespace probe98991 {

template<int Elements>
struct alignas(2 * Elements) Pack16 {
    uint16_t data[Elements];
};

template<int Elements>
__device__ inline Pack16<Elements> read_p16(const uint16_t* ptr) {
    using V = uint16_t __attribute__((ext_vector_type(Elements)));
    return __builtin_bit_cast(Pack16<Elements>, *reinterpret_cast<const V*>(ptr));
}

// Hoisted-A Register-SIMT BF16 contraction (supports M in {1, 2, 3, 4}).
template<int RowsM, int Threads, int SubwaveLanes, int NPerSubwave>
__global__ void hoisted_simt_gemm_bf16(
    int N, int K,
    const Word* __restrict__ A,
    const Word* __restrict__ B,
    Word* __restrict__ C
) {
    constexpr int VEC = 8;
    constexpr int SUBWAVES = Threads / SubwaveLanes;
    constexpr int N_TILE = SUBWAVES * NPerSubwave;

    const int tid = threadIdx.x;
    const int sw_id = tid / SubwaveLanes;
    const int sw_lane = tid % SubwaveLanes;
    const int n_base = blockIdx.x * N_TILE + sw_id * NPerSubwave;
    if (n_base >= N) return;

    float acc[RowsM][NPerSubwave];
    #pragma unroll
    for (int m = 0; m < RowsM; ++m)
        #pragma unroll
        for (int np = 0; np < NPerSubwave; ++np)
            acc[m][np] = 0.0f;

    const int k_step = SubwaveLanes * VEC;
    for (int k = sw_lane * VEC; k < K; k += k_step) {
        float a_f[RowsM][VEC];
        #pragma unroll
        for (int m = 0; m < RowsM; ++m) {
            Pack16<VEC> ap = read_p16<VEC>(A + static_cast<size_t>(m) * K + k);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) a_f[m][i] = expand_bf16(ap.data[i]);
        }
        #pragma unroll
        for (int np = 0; np < NPerSubwave; ++np) {
            const int n_idx = n_base + np;
            if (n_idx < N) {
                Pack16<VEC> bp = read_p16<VEC>(B + static_cast<size_t>(n_idx) * K + k);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    const float bv = expand_bf16(bp.data[i]);
                    #pragma unroll
                    for (int m = 0; m < RowsM; ++m) acc[m][np] = fmaf(a_f[m][i], bv, acc[m][np]);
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
                v += __shfl_xor(v, delta, 64);
            }
            if (sw_lane == 0 && (n_base + np) < N) {
                C[static_cast<size_t>(m) * N + (n_base + np)] = round_bf16(v);
            }
        }
    }
}

// Split-K BSM+MMA Stage 1: accumulates a K slice into FP32 partial [SK, M, N].
template<int TM, int TN, int TK, int Threads, int Stages>
__global__ void splitk_bsm_mma_stage1(
    const Word* x, const Word* w, float* partial,
    int m, int n, int k, int split_k
) {
    constexpr int wave_size = 64, waves = Threads / wave_size;
    constexpr int rm = (TM + 15) / 16, cn = (TN + 15) / 16;
    constexpr int rows = rm * 16, cols = cn * 16;
    constexpr int stride = (rows + cols) * TK;
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    Word* panels = reinterpret_cast<Word*>(shared_bytes);

    const int blocks_n = (n + TN - 1) / TN;
    const int bn = blockIdx.x % blocks_n;
    const int rem = blockIdx.x / blocks_n;
    const int bm = rem / split_k;
    const int sk = rem % split_k;
    const int origin_m = bm * TM, origin_n = bn * TN;
    const int warp = threadIdx.x / wave_size, lane = threadIdx.x % wave_size;

    const int total_panels = (k + TK - 1) / TK;
    const int panels_per_split = (total_panels + split_k - 1) / split_k;
    const int start_p = sk * panels_per_split;
    const int end_p = min(total_panels, start_p + panels_per_split);
    const int my_trips = max(0, end_p - start_p);
    if (my_trips == 0) return;

    constexpr int fragments = (rm * cn + waves - 1) / waves;
    Acc accum[fragments] = {};
    Acc zero_err = {};

    auto load_slice = [&](int t_idx) {
        const int kp = (start_p + t_idx) * TK;
        Word* slot = panels + (t_idx % Stages) * stride;
        fill_panel<rows, TK, Threads, true, true, false, -1, 0>(
            x, slot, origin_m, kp, min(m, origin_m + TM), k);
        fill_panel<cols, TK, Threads, true, true, false, -1, 0>(
            w, slot + rows * TK, origin_n, kp, min(n, origin_n + TN), k);
    };

    for (int p = 0; p < min(my_trips, Stages - 1); ++p) load_slice(p);
    for (int t_idx = 0; t_idx < my_trips; ++t_idx) {
        if constexpr (Stages == 1) load_slice(t_idx);
        __builtin_mxc_arrive(64);
        __syncthreads();
        if constexpr (Stages > 1) {
            if (t_idx + Stages - 1 < my_trips) load_slice(t_idx + Stages - 1);
        }
        const Word* a = panels + (t_idx % Stages) * stride;
        const Word* b = a + rows * TK;
        #pragma unroll
        for (int f = 0; f < fragments; ++f) {
            const int tile = warp + f * waves;
            if (tile < rm * cn) {
                #pragma unroll
                for (int kk = 0; kk < TK; kk += 16) {
                    const int subk = kk + (lane / 16) * 4;
                    Pair av = operand<TK, true>(a, (tile / cn) * 16 + lane % 16, subk);
                    Pair bv = operand<TK, true>(b, (tile % cn) * 16 + lane % 16, subk);
                    accum[f] = accumulate_bf16<MatrixCarry>(av, bv, accum[f], zero_err);
                }
            }
        }
        if constexpr (Stages == 1) __syncthreads();
    }

    float* dst_base = partial + static_cast<size_t>(sk) * m * n;
    #pragma unroll
    for (int f = 0; f < fragments; ++f) {
        const int tile = warp + f * waves;
        if (tile >= rm * cn) continue;
        const int j = (tile % cn) * 16 + lane % 16;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int i = (tile / cn) * 16 + (lane / 16) * 4 + h;
            if (i < TM && j < TN && origin_m + i < m && origin_n + j < n) {
                dst_base[static_cast<size_t>(origin_m + i) * n + origin_n + j] = accum[f][h];
            }
        }
    }
}

__global__ void splitk_reduce_f32_to_bf16(const float* partial, Word* out, int mn, int split_k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= mn) return;
    float s = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        s += partial[static_cast<size_t>(sk) * mn + idx];
    }
    out[idx] = round_bf16(s);
}

}  // namespace probe98991

extern "C" int launch_bsm_panel_98991(
    int tm, int tn, int tk, int threads, int stages,
    const void* x, const void* w, void* out,
    int m, int n, int k, mcStream_t stream
) {
    const Word* xp = reinterpret_cast<const Word*>(x);
    const Word* wp = reinterpret_cast<const Word*>(w);
    Word* op = reinterpret_cast<Word*>(out);
    const int grid = ((m + tm - 1) / tm) * ((n + tn - 1) / tn);
    const int smem = ((((tm + 15) / 16) + ((tn + 15) / 16)) * 16) * tk * 2 * stages;

    #define CASE_NP(TM_, TN_, TK_, THR_, ST_) \
        if (tm == TM_ && tn == TN_ && tk == TK_ && threads == THR_ && stages == ST_) { \
            native_panel<TM_, TN_, TK_, THR_, ST_, 1, true, DirectToShared, Identity> \
                <<<grid, THR_, smem, stream>>>(xp, wp, op, m, n, k); \
            return static_cast<int>(mcGetLastError()); \
        }
    CASE_NP(16, 16, 256, 256, 2)
    CASE_NP(16, 16, 256, 256, 4)
    CASE_NP(16, 16, 256, 512, 2)
    CASE_NP(16, 16, 256, 512, 4)
    CASE_NP(16, 16, 64, 128, 4)
    CASE_NP(16, 16, 64, 256, 4)
    CASE_NP(32, 32, 64, 256, 4)
    CASE_NP(32, 32, 64, 512, 2)
    CASE_NP(16, 32, 128, 256, 2)
    #undef CASE_NP
    return mcErrorInvalidValue;
}

extern "C" int launch_splitk_bsm_mma_98991(
    int tm, int tn, int tk, int threads, int stages, int split_k,
    const void* x, const void* w, void* workspace, void* out,
    int m, int n, int k, mcStream_t stream
) {
    const Word* xp = reinterpret_cast<const Word*>(x);
    const Word* wp = reinterpret_cast<const Word*>(w);
    float* ws = reinterpret_cast<float*>(workspace);
    Word* op = reinterpret_cast<Word*>(out);
    const int blocks_m = (m + tm - 1) / tm;
    const int blocks_n = (n + tn - 1) / tn;
    const int grid1 = blocks_m * blocks_n * split_k;
    const int smem = ((((tm + 15) / 16) + ((tn + 15) / 16)) * 16) * tk * 2 * stages;

    if (tm == 16 && tn == 16 && tk == 256 && threads == 256 && stages == 4) {
        probe98991::splitk_bsm_mma_stage1<16, 16, 256, 256, 4><<<grid1, 256, smem, stream>>>(xp, wp, ws, m, n, k, split_k);
    } else if (tm == 16 && tn == 16 && tk == 64 && threads == 256 && stages == 4) {
        probe98991::splitk_bsm_mma_stage1<16, 16, 64, 256, 4><<<grid1, 256, smem, stream>>>(xp, wp, ws, m, n, k, split_k);
    } else if (tm == 16 && tn == 16 && tk == 128 && threads == 256 && stages == 2) {
        probe98991::splitk_bsm_mma_stage1<16, 16, 128, 256, 2><<<grid1, 256, smem, stream>>>(xp, wp, ws, m, n, k, split_k);
    } else {
        return mcErrorInvalidValue;
    }
    mcError_t err = mcGetLastError();
    if (err != mcSuccess) return static_cast<int>(err);
    const int mn = m * n;
    const int grid2 = (mn + 255) / 256;
    probe98991::splitk_reduce_f32_to_bf16<<<grid2, 256, 0, stream>>>(ws, op, mn, split_k);
    return static_cast<int>(mcGetLastError());
}

template<int RowsM>
static int dispatch_simt(int n_tile, int blk, int sw, int np, int N, int K,
                         const Word* A, const Word* B, Word* C, mcStream_t stream) {
    const int grid = (N + n_tile - 1) / n_tile;
    if (n_tile == 4 && blk == 256 && sw == 64 && np == 1) {
        probe98991::hoisted_simt_gemm_bf16<RowsM, 256, 64, 1><<<grid, 256, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (n_tile == 8 && blk == 256 && sw == 64 && np == 2) {
        probe98991::hoisted_simt_gemm_bf16<RowsM, 256, 64, 2><<<grid, 256, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (n_tile == 16 && blk == 256 && sw == 64 && np == 4) {
        probe98991::hoisted_simt_gemm_bf16<RowsM, 256, 64, 4><<<grid, 256, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (n_tile == 16 && blk == 512 && sw == 64 && np == 2) {
        probe98991::hoisted_simt_gemm_bf16<RowsM, 512, 64, 2><<<grid, 512, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    if (n_tile == 16 && blk == 128 && sw == 32 && np == 4) {
        probe98991::hoisted_simt_gemm_bf16<RowsM, 128, 32, 4><<<grid, 128, 0, stream>>>(N, K, A, B, C);
        return static_cast<int>(mcGetLastError());
    }
    return mcErrorInvalidValue;
}

extern "C" int launch_hoisted_simt_98991(
    int M, int n_tile, int blk, int sw, int np, int N, int K,
    const void* A, const void* B, void* C, mcStream_t stream
) {
    const Word* ap = reinterpret_cast<const Word*>(A);
    const Word* bp = reinterpret_cast<const Word*>(B);
    Word* cp = reinterpret_cast<Word*>(C);
    if (M == 1) return dispatch_simt<1>(n_tile, blk, sw, np, N, K, ap, bp, cp, stream);
    if (M == 2) return dispatch_simt<2>(n_tile, blk, sw, np, N, K, ap, bp, cp, stream);
    if (M == 3) return dispatch_simt<3>(n_tile, blk, sw, np, N, K, ap, bp, cp, stream);
    if (M == 4) return dispatch_simt<4>(n_tile, blk, sw, np, N, K, ap, bp, cp, stream);
    return mcErrorInvalidValue;
}
