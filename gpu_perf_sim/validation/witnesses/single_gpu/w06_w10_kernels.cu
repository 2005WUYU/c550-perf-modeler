// Phase 3 Wave 3C-2 — Compact Native MACA C++ Witness Kernels for W07, W09, W10
// Strictly portable parameterized kernels with zero chip-name hacks and zero spills.

#include <mc_runtime.h>
#include <maca_fp16.h>
#include <maca_bfloat16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

using Int2 = int __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));

__host__ __device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

__host__ __device__ __forceinline__ uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return 0x7FC0U;
    }
    uint32_t rounding_bias = 0x00007FFFU + ((u >> 16) & 1U);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
    __half hv;
    std::memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
}

__device__ __forceinline__ uint16_t f32_to_fp16_bits(float f) {
    __half hv = __float2half_rn(f);
    uint16_t h;
    std::memcpy(&h, &hv, sizeof(h));
    return h;
}

template <bool IS_BF16>
__device__ __forceinline__ float act16_to_f32(uint16_t bits) {
    if constexpr (IS_BF16) {
        return bf16_bits_to_f32(bits);
    } else {
        return fp16_bits_to_f32(bits);
    }
}

template <bool IS_BF16>
__device__ __forceinline__ uint16_t f32_to_act16(float val) {
    if constexpr (IS_BF16) {
        return f32_to_bf16_bits(val);
    } else {
        return f32_to_fp16_bits(val);
    }
}

__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t u8) {
    uint32_t u = static_cast<uint32_t>(u8);
    uint32_t sign = (u & 0x80U) << 24;
    uint32_t exp4 = (u >> 3) & 0x0FU;
    uint32_t mant3 = u & 0x07U;
    if (exp4 == 0U) {
        float mag = static_cast<float>(mant3) * (1.0f / 512.0f);
        return (u & 0x80U) ? -mag : mag;
    }
    uint32_t bits = sign | ((exp4 + 120U) << 23) | (mant3 << 20);
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

__device__ __forceinline__ float fp8_e5m2_to_f32(uint8_t u8) {
    uint16_t hbits = static_cast<uint16_t>(u8) << 8;
    return fp16_bits_to_f32(hbits);
}

template <bool IS_E5M2>
__device__ __forceinline__ float fp8_to_f32(uint8_t u8) {
    if constexpr (IS_E5M2) {
        return fp8_e5m2_to_f32(u8);
    } else {
        return fp8_e4m3fn_to_f32(u8);
    }
}

// ============================================================================
// Common Split-K Merge Kernel: [SPLIT_K, M * N] fp32 -> [M * N] fp16/bf16
// ============================================================================
template <bool IS_BF16, int SPLIT_K>
__global__ __launch_bounds__(256) void split_k_merge_kernel(
    const float* __restrict__ partials,
    uint16_t* __restrict__ out,
    int total_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < total_elems; i += stride) {
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
            sum += partials[static_cast<size_t>(s) * total_elems + i];
        }
        out[i] = f32_to_act16<IS_BF16>(sum);
    }
}

template <typename StateT>
__device__ __forceinline__ float load_state_elem(const StateT* ptr, size_t idx);

template <>
__device__ __forceinline__ float load_state_elem<float>(const float* ptr, size_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_state_elem<uint16_t>(const uint16_t* ptr, size_t idx) {
    return bf16_bits_to_f32(ptr[idx]);
}

template <typename StateT>
__device__ __forceinline__ void store_state_elem(StateT* ptr, size_t idx, float val);

template <>
__device__ __forceinline__ void store_state_elem<float>(float* ptr, size_t idx, float val) {
    ptr[idx] = val;
}

template <>
__device__ __forceinline__ void store_state_elem<uint16_t>(uint16_t* ptr, size_t idx, float val) {
    ptr[idx] = f32_to_bf16_bits(val);
}

// ============================================================================
// W06: GDN Chunkwise WY Prefill (CHUNK_C in {16, 32, 64, 128}, DK=128, DV=128)
// Native 16x16x16 BF16 MMA + 0-spill on-chip register state vs HBM state
// ============================================================================
template <int CHUNK_C>
__global__ __launch_bounds__(256) void w06_gdn_wy_chunk_kernel(
    const uint16_t* __restrict__ qkv,     // [B*H, S, 384] bf16 (Q:0..128, K:128..256, V:256..384)
    const float* __restrict__ gb,         // [B*H, S, 2] fp32
    uint16_t* __restrict__ wy_w,          // [B*H * num_chunks, C, 128] bf16
    uint16_t* __restrict__ wy_u,          // [B*H * num_chunks, C, 128] bf16
    float* __restrict__ gamma_out,        // [B*H * num_chunks, C] fp32
    int S,
    int num_chunks) {
    constexpr int DK = 128;
    constexpr int WC = (CHUNK_C >= 32) ? (CHUNK_C / 2) : 16;
    constexpr int M_SUB = WC / 16;

    const int pid = blockIdx.x;
    const int bh = pid / num_chunks;
    const int chunk_id = pid % num_chunks;
    const int seq_base = chunk_id * CHUNK_C;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int mn = lane & 15;
    const int kg = lane >> 4;

    __shared__ uint16_t smem_a[CHUNK_C][CHUNK_C + 2];
    __shared__ uint16_t smem_t[CHUNK_C][68];  // Holds T slice [CHUNK_C, <=64] AND stages K/V tiles
    __shared__ float smem_gamma[CHUNK_C];
    __shared__ float smem_beta[CHUNK_C];

    if (tid == 0) {
        float g_acc = 0.0f;
        for (int i = 0; i < CHUNK_C; ++i) {
            int s_idx = seq_base + i;
            float g_val = (s_idx < S) ? gb[(static_cast<size_t>(bh) * S + s_idx) * 2 + 0] : 0.0f;
            float b_val = (s_idx < S) ? gb[(static_cast<size_t>(bh) * S + s_idx) * 2 + 1] : 0.0f;
            g_acc += g_val;
            smem_gamma[i] = g_acc;
            smem_beta[i] = b_val;
            gamma_out[static_cast<size_t>(pid) * CHUNK_C + i] = g_acc;
        }
    }

    // 1. Compute Gram matrix K_c @ K_c^T [CHUNK_C, CHUNK_C] using 16x16x16 BF16 MMA
    const int wave_r = (CHUNK_C >= 32) ? ((wave_id >> 1) * WC) : 0;
    const int wave_c = (CHUNK_C >= 32) ? ((wave_id & 1) * WC) : 0;
    Float4 kk_acc[M_SUB][M_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < M_SUB; ++ni) {
            kk_acc[mi][ni] = Float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    for (int k0 = 0; k0 < DK; k0 += 32) {
        constexpr int VEC4_CNT = (CHUNK_C * 32) / 4;
        for (int u = tid; u < VEC4_CNT; u += 256) {
            int r = u >> 3;
            int c4 = (u & 7) << 2;
            int s_idx = seq_base + r;
            uint64_t val = (s_idx < S)
                ? *reinterpret_cast<const uint64_t*>(&qkv[(static_cast<size_t>(bh) * S + s_idx) * 384 + 128 + k0 + c4])
                : 0ULL;
            *reinterpret_cast<uint64_t*>(&smem_t[r][c4]) = val;
        }
        __syncthreads();

        if (CHUNK_C >= 32 || wave_id == 0) {
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                Int2 r_frags[M_SUB];
                Int2 c_frags[M_SUB];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    std::memcpy(&r_frags[mi], &smem_t[wave_r + mi * 16 + mn][ks + kg * 4], 8);
                    std::memcpy(&c_frags[mi], &smem_t[wave_c + mi * 16 + mn][ks + kg * 4], 8);
                }
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < M_SUB; ++ni) {
                        kk_acc[mi][ni] = __builtin_mxc_mma_16x16x16bf16(c_frags[ni], r_frags[mi], kk_acc[mi][ni]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (CHUNK_C >= 32 || wave_id == 0) {
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            int row_i = wave_r + mi * 16 + mn;
            float beta_i = smem_beta[row_i];
            float gam_i = smem_gamma[row_i];
            #pragma unroll
            for (int ni = 0; ni < M_SUB; ++ni) {
                int col_j0 = wave_c + ni * 16 + kg * 4;
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    int col_j = col_j0 + v;
                    float a_val = (row_i > col_j) ? (beta_i * __expf(gam_i - smem_gamma[col_j]) * kk_acc[mi][ni][v]) : 0.0f;
                    smem_a[row_i][col_j] = f32_to_bf16_bits(a_val);
                }
            }
        }
    }
    __syncthreads();

    // 2. Unit lower-triangular inverse T = (I + A)^{-1} (1 thread per independent column -> 0 inner barriers!)
    //    followed by native 16x16x16 BF16 MMA projection [W | U] = T @ [beta*exp(gamma)*K | beta*V]!
    //    Across 4 waves: each wave computes 64 columns of [W (0..127) | U (128..255)] (wave_id * 64 .. +63)!
    constexpr int T_BLK = (CHUNK_C <= 64) ? CHUNK_C : 64;
    constexpr int ROW_TILES = CHUNK_C / 16;   // 1, 2, 4, or 8
    const int wu_col_base = wave_id * 64;     // waves 0,1 -> W[0..63, 64..127]; waves 2,3 -> U[0..63, 64..127]
    const bool wave_is_u = (wave_id >= 2);
    const int d_col_base = (wave_id & 1) * 64;

    Float4 wu_acc[ROW_TILES][4];
    #pragma unroll
    for (int ri = 0; ri < ROW_TILES; ++ri) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            wu_acc[ri][ni] = Float4{0.f, 0.f, 0.f, 0.f};
        }
    }

    __shared__ uint16_t smem_kv_blk[16][68];  // Stages 16 rows x 64 cols of scaled K or V per wave step

    for (int col_b = 0; col_b < CHUNK_C; col_b += T_BLK) {
        if (tid < T_BLK) {
            int k_col = col_b + tid;
            for (int i = 0; i < CHUNK_C; ++i) {
                float val = 0.0f;
                if (i == k_col) {
                    val = 1.0f;
                } else if (i > k_col) {
                    float sum = 0.0f;
                    for (int j = k_col; j < i; ++j) {
                        sum += bf16_bits_to_f32(smem_a[i][j]) * bf16_bits_to_f32(smem_t[j][tid]);
                    }
                    val = -sum;
                }
                smem_t[i][tid] = f32_to_bf16_bits(val);
            }
        }
        __syncthreads();

        // Accumulate T[:, col_b : col_b + T_BLK] @ KV_scaled[col_b : col_b + T_BLK, :] via 16x16x16 BF16 MMA
        for (int ks = 0; ks < T_BLK; ks += 16) {
            Int2 t_frags[ROW_TILES];
            #pragma unroll
            for (int ri = 0; ri < ROW_TILES; ++ri) {
                std::memcpy(&t_frags[ri], &smem_t[ri * 16 + mn][ks + kg * 4], 8);
            }

            // Load this wave's [16, 64] scaled K or V block directly from global memory into b_frags[4]
            Int2 kv_frags[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int col_d = d_col_base + ni * 16 + mn;
                uint16_t kv_t4[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int row_k = col_b + ks + kg * 4 + r;
                    int s_idx = seq_base + row_k;
                    float sc = wave_is_u ? smem_beta[row_k] : (smem_beta[row_k] * __expf(smem_gamma[row_k]));
                    float raw = (s_idx < S)
                        ? bf16_bits_to_f32(qkv[(static_cast<size_t>(bh) * S + s_idx) * 384 + (wave_is_u ? 256 : 128) + col_d])
                        : 0.0f;
                    kv_t4[r] = f32_to_bf16_bits(raw * sc);
                }
                std::memcpy(&kv_frags[ni], kv_t4, 8);
            }

            #pragma unroll
            for (int ri = 0; ri < ROW_TILES; ++ri) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    wu_acc[ri][ni] = __builtin_mxc_mma_16x16x16bf16(kv_frags[ni], t_frags[ri], wu_acc[ri][ni]);
                }
            }
        }
        __syncthreads();
    }
    (void)wu_col_base;
    (void)smem_kv_blk;

    uint16_t* dst_wu = wave_is_u ? wy_u : wy_w;
    #pragma unroll
    for (int ri = 0; ri < ROW_TILES; ++ri) {
        int r = ri * 16 + mn;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col0 = d_col_base + ni * 16 + kg * 4;
            uint16_t out4[4] = {
                f32_to_bf16_bits(wu_acc[ri][ni][0]),
                f32_to_bf16_bits(wu_acc[ri][ni][1]),
                f32_to_bf16_bits(wu_acc[ri][ni][2]),
                f32_to_bf16_bits(wu_acc[ri][ni][3]),
            };
            *reinterpret_cast<uint64_t*>(&dst_wu[(static_cast<size_t>(pid) * CHUNK_C + r) * 128 + col0]) =
                *reinterpret_cast<const uint64_t*>(out4);
        }
    }
}

// W06 Inter-Chunk Recurrence Kernel (TILE_DV = 32 -> 4 CTAs per (b, h), 256 threads = 4 waves):
//   HBM_MATERIALIZE = false -> keeps S [128, 32] in 16 on-chip FP32 MMA registers across all chunks and computes O directly!
//   HBM_MATERIALIZE = true  -> materializes pre-chunk S_c and V_new_c to HBM workspace at every chunk!
template <typename StateT, int CHUNK_C, bool HBM_MATERIALIZE>
__global__ __launch_bounds__(256) void w06_gdn_recurrence_kernel(
    const uint16_t* __restrict__ qkv,         // [B*H, S, 384] bf16
    const uint16_t* __restrict__ wy_w,        // [B*H * num_chunks, C, 128] bf16
    const uint16_t* __restrict__ wy_u,        // [B*H * num_chunks, C, 128] bf16
    const float* __restrict__ gamma_buf,      // [B*H * num_chunks, C] fp32
    StateT* __restrict__ s_state,             // [B*H, 128, 128] fp32 or bf16
    uint16_t* __restrict__ s_hist,            // [B*H * num_chunks, 128, 128] bf16 (if HBM_MATERIALIZE)
    uint16_t* __restrict__ vnew_hist,         // [B*H * num_chunks, C, 128] bf16 (if HBM_MATERIALIZE)
    uint16_t* __restrict__ out_o,             // [B*H, S, 128] bf16 (if !HBM_MATERIALIZE)
    int S,
    int num_chunks) {
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int TILE_DV = 32;
    constexpr int C_PER_WAVE = (CHUNK_C >= 64) ? (CHUNK_C / 4) : 16;
    constexpr int C_SUB = C_PER_WAVE / 16;    // 1 or 2

    const int dv_tile = blockIdx.x & 3;
    const int bh = blockIdx.x >> 2;
    const int dv_base = dv_tile * TILE_DV;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;             // 0..3
    const int lane = tid & 63;
    const int mn = lane & 15;
    const int kg = lane >> 4;                 // 0..3

    // Persistent state S [128, 32]: each wave owns 32 rows of DK x 32 cols of TILE_DV (2x2 16x16 tiles = 16 regs/thread!)
    const int wave_k_base = wave_id * 32;
    Float4 s_acc[2][2];
    const size_t s_bh_base = static_cast<size_t>(bh) * (DK * DV);
    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        int gk = wave_k_base + ki * 16 + mn;
        #pragma unroll
        for (int vi = 0; vi < 2; ++vi) {
            int gv = dv_base + vi * 16 + kg * 4;
            s_acc[ki][vi][0] = load_state_elem<StateT>(s_state, s_bh_base + gk * DV + gv + 0);
            s_acc[ki][vi][1] = load_state_elem<StateT>(s_state, s_bh_base + gk * DV + gv + 1);
            s_acc[ki][vi][2] = load_state_elem<StateT>(s_state, s_bh_base + gk * DV + gv + 2);
            s_acc[ki][vi][3] = load_state_elem<StateT>(s_state, s_bh_base + gk * DV + gv + 3);
        }
    }

    __shared__ uint16_t smem_s[DK][36];
    __shared__ uint16_t smem_vnew[CHUNK_C][36];
    __shared__ uint16_t smem_mat[CHUNK_C][132];
    __shared__ float smem_gamma[CHUNK_C];

    const int active_waves_c = (CHUNK_C >= 64) ? 4 : (CHUNK_C / 16);
    const int wave_c_base = wave_id * C_PER_WAVE;

    for (int c = 0; c < num_chunks; ++c) {
        const int chunk_pid = bh * num_chunks + c;
        const int seq_base = c * CHUNK_C;

        if (tid < CHUNK_C) {
            smem_gamma[tid] = gamma_buf[static_cast<size_t>(chunk_pid) * CHUNK_C + tid];
        }

        // Write current S [128, 32] to on-chip smem_s (and HBM s_hist if HBM_MATERIALIZE)
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            int lk = wave_k_base + ki * 16 + mn;
            #pragma unroll
            for (int vi = 0; vi < 2; ++vi) {
                int lv = vi * 16 + kg * 4;
                uint16_t bf4[4] = {
                    f32_to_bf16_bits(s_acc[ki][vi][0]),
                    f32_to_bf16_bits(s_acc[ki][vi][1]),
                    f32_to_bf16_bits(s_acc[ki][vi][2]),
                    f32_to_bf16_bits(s_acc[ki][vi][3]),
                };
                *reinterpret_cast<uint64_t*>(&smem_s[lk][lv]) = *reinterpret_cast<const uint64_t*>(bf4);
                if constexpr (HBM_MATERIALIZE) {
                    size_t h_off = (static_cast<size_t>(chunk_pid) * DK + lk) * DV + dv_base + lv;
                    *reinterpret_cast<uint64_t*>(&s_hist[h_off]) = *reinterpret_cast<const uint64_t*>(bf4);
                }
            }
        }

        // Stage W_c [CHUNK_C, 128] into smem_mat
        constexpr int W_VEC4 = (CHUNK_C * 128) / 4;
        for (int u = tid; u < W_VEC4; u += 256) {
            int r = u >> 5;
            int c4 = (u & 31) << 2;
            *reinterpret_cast<uint64_t*>(&smem_mat[r][c4]) =
                *reinterpret_cast<const uint64_t*>(&wy_w[(static_cast<size_t>(chunk_pid) * CHUNK_C + r) * 128 + c4]);
        }
        __syncthreads();

        // Compute V_new = U_c - W_c @ S: [CHUNK_C, 128] x [128, 32] -> [CHUNK_C, 32]
        // Note: smem_s is [128, 32]; transpose 16x16 tiles on-the-fly by loading column-major into b_frag!
        Float4 ws_acc[C_SUB][2];
        #pragma unroll
        for (int ci = 0; ci < C_SUB; ++ci) {
            ws_acc[ci][0] = Float4{0.f, 0.f, 0.f, 0.f};
            ws_acc[ci][1] = Float4{0.f, 0.f, 0.f, 0.f};
        }
        if (wave_id < active_waves_c) {
            #pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                Int2 b_frags[2];
                #pragma unroll
                for (int vi = 0; vi < 2; ++vi) {
                    int col_v = vi * 16 + mn;
                    uint16_t s_col4[4] = {
                        smem_s[ks + kg * 4 + 0][col_v],
                        smem_s[ks + kg * 4 + 1][col_v],
                        smem_s[ks + kg * 4 + 2][col_v],
                        smem_s[ks + kg * 4 + 3][col_v],
                    };
                    std::memcpy(&b_frags[vi], s_col4, 8);
                }
                #pragma unroll
                for (int ci = 0; ci < C_SUB; ++ci) {
                    Int2 w_frag;
                    std::memcpy(&w_frag, &smem_mat[wave_c_base + ci * 16 + mn][ks + kg * 4], 8);
                    ws_acc[ci][0] = __builtin_mxc_mma_16x16x16bf16(b_frags[0], w_frag, ws_acc[ci][0]);
                    ws_acc[ci][1] = __builtin_mxc_mma_16x16x16bf16(b_frags[1], w_frag, ws_acc[ci][1]);
                }
            }

            #pragma unroll
            for (int ci = 0; ci < C_SUB; ++ci) {
                int r = wave_c_base + ci * 16 + mn;
                #pragma unroll
                for (int vi = 0; vi < 2; ++vi) {
                    int lv = vi * 16 + kg * 4;
                    size_t u_off = (static_cast<size_t>(chunk_pid) * CHUNK_C + r) * 128 + dv_base + lv;
                    uint16_t u4[4];
                    *reinterpret_cast<uint64_t*>(u4) = *reinterpret_cast<const uint64_t*>(&wy_u[u_off]);
                    uint16_t vn4[4];
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        vn4[v] = f32_to_bf16_bits(bf16_bits_to_f32(u4[v]) - ws_acc[ci][vi][v]);
                    }
                    *reinterpret_cast<uint64_t*>(&smem_vnew[r][lv]) = *reinterpret_cast<const uint64_t*>(vn4);
                    if constexpr (HBM_MATERIALIZE) {
                        *reinterpret_cast<uint64_t*>(&vnew_hist[u_off]) = *reinterpret_cast<const uint64_t*>(vn4);
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (!HBM_MATERIALIZE) {
            // Fused on-chip chunk output O_c = (exp(gamma)*Q_c) @ S + M_c @ V_new
            for (int u = tid; u < W_VEC4; u += 256) {
                int r = u >> 5;
                int c4 = (u & 31) << 2;
                int s_idx = seq_base + r;
                uint64_t val = (s_idx < S)
                    ? *reinterpret_cast<const uint64_t*>(&qkv[(static_cast<size_t>(bh) * S + s_idx) * 384 + c4])
                    : 0ULL;
                *reinterpret_cast<uint64_t*>(&smem_mat[r][c4]) = val;
            }
            __syncthreads();

            Float4 o_acc[C_SUB][2];
            #pragma unroll
            for (int ci = 0; ci < C_SUB; ++ci) {
                o_acc[ci][0] = Float4{0.f, 0.f, 0.f, 0.f};
                o_acc[ci][1] = Float4{0.f, 0.f, 0.f, 0.f};
            }
            if (wave_id < active_waves_c) {
                #pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    Int2 b_frags[2];
                    #pragma unroll
                    for (int vi = 0; vi < 2; ++vi) {
                        int col_v = vi * 16 + mn;
                        uint16_t s_col4[4] = {
                            smem_s[ks + kg * 4 + 0][col_v],
                            smem_s[ks + kg * 4 + 1][col_v],
                            smem_s[ks + kg * 4 + 2][col_v],
                            smem_s[ks + kg * 4 + 3][col_v],
                        };
                        std::memcpy(&b_frags[vi], s_col4, 8);
                    }
                    #pragma unroll
                    for (int ci = 0; ci < C_SUB; ++ci) {
                        int r = wave_c_base + ci * 16 + mn;
                        float eg = __expf(smem_gamma[r]);
                        uint16_t q4[4];
                        *reinterpret_cast<uint64_t*>(q4) = *reinterpret_cast<const uint64_t*>(&smem_mat[r][ks + kg * 4]);
                        #pragma unroll
                        for (int v = 0; v < 4; ++v) q4[v] = f32_to_bf16_bits(bf16_bits_to_f32(q4[v]) * eg);
                        Int2 q_frag;
                        std::memcpy(&q_frag, q4, 8);
                        o_acc[ci][0] = __builtin_mxc_mma_16x16x16bf16(b_frags[0], q_frag, o_acc[ci][0]);
                        o_acc[ci][1] = __builtin_mxc_mma_16x16x16bf16(b_frags[1], q_frag, o_acc[ci][1]);
                    }
                }
            }
            __syncthreads();

            // Compute Q_c @ K_c^T -> M_c [CHUNK_C, CHUNK_C] in tiles of K_c
            // smem_mat currently holds Q_c [CHUNK_C, 128]; load K_c into smem_s (reusing smem_s [128][36] as 32-col K tile!)
            constexpr int WC = (CHUNK_C >= 32) ? (CHUNK_C / 2) : 16;
            constexpr int MSUB_M = WC / 16;
            const int wr_m = (CHUNK_C >= 32) ? ((wave_id >> 1) * WC) : 0;
            const int wc_m = (CHUNK_C >= 32) ? ((wave_id & 1) * WC) : 0;
            Float4 qk_acc[MSUB_M][MSUB_M];
            #pragma unroll
            for (int mi = 0; mi < MSUB_M; ++mi)
                #pragma unroll
                for (int ni = 0; ni < MSUB_M; ++ni)
                    qk_acc[mi][ni] = Float4{0.f, 0.f, 0.f, 0.f};

            for (int k0 = 0; k0 < 128; k0 += 32) {
                constexpr int KV4 = (CHUNK_C * 32) / 4;
                for (int u = tid; u < KV4; u += 256) {
                    int r = u >> 3;
                    int c4 = (u & 7) << 2;
                    int s_idx = seq_base + r;
                    uint64_t val = (s_idx < S)
                        ? *reinterpret_cast<const uint64_t*>(&qkv[(static_cast<size_t>(bh) * S + s_idx) * 384 + 128 + k0 + c4])
                        : 0ULL;
                    *reinterpret_cast<uint64_t*>(&smem_s[r][c4]) = val;
                }
                __syncthreads();
                if (CHUNK_C >= 32 || wave_id == 0) {
                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 16) {
                        Int2 qf[MSUB_M], kf[MSUB_M];
                        #pragma unroll
                        for (int mi = 0; mi < MSUB_M; ++mi) {
                            std::memcpy(&qf[mi], &smem_mat[wr_m + mi * 16 + mn][k0 + ks + kg * 4], 8);
                            std::memcpy(&kf[mi], &smem_s[wc_m + mi * 16 + mn][ks + kg * 4], 8);
                        }
                        #pragma unroll
                        for (int mi = 0; mi < MSUB_M; ++mi)
                            #pragma unroll
                            for (int ni = 0; ni < MSUB_M; ++ni)
                                qk_acc[mi][ni] = __builtin_mxc_mma_16x16x16bf16(kf[ni], qf[mi], qk_acc[mi][ni]);
                    }
                }
                __syncthreads();
            }

            if (CHUNK_C >= 32 || wave_id == 0) {
                #pragma unroll
                for (int mi = 0; mi < MSUB_M; ++mi) {
                    int ri = wr_m + mi * 16 + mn;
                    float gi = smem_gamma[ri];
                    #pragma unroll
                    for (int ni = 0; ni < MSUB_M; ++ni) {
                        int cj0 = wc_m + ni * 16 + kg * 4;
                        #pragma unroll
                        for (int v = 0; v < 4; ++v) {
                            int cj = cj0 + v;
                            float mv = (ri >= cj) ? (__expf(gi - smem_gamma[cj]) * qk_acc[mi][ni][v]) : 0.0f;
                            smem_mat[ri][cj] = f32_to_bf16_bits(mv);
                        }
                    }
                }
            }
            __syncthreads();

            if (wave_id < active_waves_c) {
                #pragma unroll
                for (int ks = 0; ks < CHUNK_C; ks += 16) {
                    Int2 vn_frags[2];
                    #pragma unroll
                    for (int vi = 0; vi < 2; ++vi) {
                        int col_v = vi * 16 + mn;
                        uint16_t v4[4] = {
                            smem_vnew[ks + kg * 4 + 0][col_v],
                            smem_vnew[ks + kg * 4 + 1][col_v],
                            smem_vnew[ks + kg * 4 + 2][col_v],
                            smem_vnew[ks + kg * 4 + 3][col_v],
                        };
                        std::memcpy(&vn_frags[vi], v4, 8);
                    }
                    #pragma unroll
                    for (int ci = 0; ci < C_SUB; ++ci) {
                        Int2 m_frag;
                        std::memcpy(&m_frag, &smem_mat[wave_c_base + ci * 16 + mn][ks + kg * 4], 8);
                        o_acc[ci][0] = __builtin_mxc_mma_16x16x16bf16(vn_frags[0], m_frag, o_acc[ci][0]);
                        o_acc[ci][1] = __builtin_mxc_mma_16x16x16bf16(vn_frags[1], m_frag, o_acc[ci][1]);
                    }
                }
                #pragma unroll
                for (int ci = 0; ci < C_SUB; ++ci) {
                    int r = wave_c_base + ci * 16 + mn;
                    int s_idx = seq_base + r;
                    if (s_idx < S) {
                        #pragma unroll
                        for (int vi = 0; vi < 2; ++vi) {
                            int lv = vi * 16 + kg * 4;
                            uint16_t out4[4] = {
                                f32_to_bf16_bits(o_acc[ci][vi][0]),
                                f32_to_bf16_bits(o_acc[ci][vi][1]),
                                f32_to_bf16_bits(o_acc[ci][vi][2]),
                                f32_to_bf16_bits(o_acc[ci][vi][3]),
                            };
                            *reinterpret_cast<uint64_t*>(&out_o[(static_cast<size_t>(bh) * S + s_idx) * 128 + dv_base + lv]) =
                                *reinterpret_cast<const uint64_t*>(out4);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // State update: S <- exp(gamma_{C-1}) * S + K_tilde^T @ V_new
        for (int u = tid; u < W_VEC4; u += 256) {
            int r = u >> 5;
            int c4 = (u & 31) << 2;
            int s_idx = seq_base + r;
            uint64_t val = (s_idx < S)
                ? *reinterpret_cast<const uint64_t*>(&qkv[(static_cast<size_t>(bh) * S + s_idx) * 384 + 128 + c4])
                : 0ULL;
            *reinterpret_cast<uint64_t*>(&smem_mat[r][c4]) = val;
        }
        __syncthreads();

        float gamma_end = smem_gamma[CHUNK_C - 1];
        float chunk_decay = __expf(gamma_end);
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            #pragma unroll
            for (int vi = 0; vi < 2; ++vi) {
                s_acc[ki][vi][0] *= chunk_decay;
                s_acc[ki][vi][1] *= chunk_decay;
                s_acc[ki][vi][2] *= chunk_decay;
                s_acc[ki][vi][3] *= chunk_decay;
            }
        }

        #pragma unroll
        for (int cs = 0; cs < CHUNK_C; cs += 16) {
            float dec4[4] = {
                __expf(gamma_end - smem_gamma[cs + kg * 4 + 0]),
                __expf(gamma_end - smem_gamma[cs + kg * 4 + 1]),
                __expf(gamma_end - smem_gamma[cs + kg * 4 + 2]),
                __expf(gamma_end - smem_gamma[cs + kg * 4 + 3]),
            };
            Int2 kt_frags[2];
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                int gk = wave_k_base + ki * 16 + mn;
                uint16_t k4[4] = {
                    f32_to_bf16_bits(bf16_bits_to_f32(smem_mat[cs + kg * 4 + 0][gk]) * dec4[0]),
                    f32_to_bf16_bits(bf16_bits_to_f32(smem_mat[cs + kg * 4 + 1][gk]) * dec4[1]),
                    f32_to_bf16_bits(bf16_bits_to_f32(smem_mat[cs + kg * 4 + 2][gk]) * dec4[2]),
                    f32_to_bf16_bits(bf16_bits_to_f32(smem_mat[cs + kg * 4 + 3][gk]) * dec4[3]),
                };
                std::memcpy(&kt_frags[ki], k4, 8);
            }
            Int2 vn_frags[2];
            #pragma unroll
            for (int vi = 0; vi < 2; ++vi) {
                int col_v = vi * 16 + mn;
                uint16_t v4[4] = {
                    smem_vnew[cs + kg * 4 + 0][col_v],
                    smem_vnew[cs + kg * 4 + 1][col_v],
                    smem_vnew[cs + kg * 4 + 2][col_v],
                    smem_vnew[cs + kg * 4 + 3][col_v],
                };
                std::memcpy(&vn_frags[vi], v4, 8);
            }
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                #pragma unroll
                for (int vi = 0; vi < 2; ++vi) {
                    s_acc[ki][vi] = __builtin_mxc_mma_16x16x16bf16(vn_frags[vi], kt_frags[ki], s_acc[ki][vi]);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: store final recurrent state S_T
    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        int gk = wave_k_base + ki * 16 + mn;
        #pragma unroll
        for (int vi = 0; vi < 2; ++vi) {
            int gv = dv_base + vi * 16 + kg * 4;
            store_state_elem<StateT>(s_state, s_bh_base + gk * DV + gv + 0, s_acc[ki][vi][0]);
            store_state_elem<StateT>(s_state, s_bh_base + gk * DV + gv + 1, s_acc[ki][vi][1]);
            store_state_elem<StateT>(s_state, s_bh_base + gk * DV + gv + 2, s_acc[ki][vi][2]);
            store_state_elem<StateT>(s_state, s_bh_base + gk * DV + gv + 3, s_acc[ki][vi][3]);
        }
    }
}

// W06 Parallel Chunk Output Kernel 2 (for HBM_MATERIALIZE=true: grid = B*H*num_chunks * 4)
template <int CHUNK_C>
__global__ __launch_bounds__(256) void w06_gdn_parallel_out_kernel(
    const uint16_t* __restrict__ qkv,         // [B*H, S, 384] bf16
    const float* __restrict__ gamma_buf,      // [B*H * num_chunks, C] fp32
    const uint16_t* __restrict__ s_hist,      // [B*H * num_chunks, 128, 128] bf16
    const uint16_t* __restrict__ vnew_hist,   // [B*H * num_chunks, C, 128] bf16
    uint16_t* __restrict__ out_o,             // [B*H, S, 128] bf16
    int S,
    int num_chunks) {
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int TILE_DV = 32;
    constexpr int C_PER_WAVE = (CHUNK_C >= 64) ? (CHUNK_C / 4) : 16;
    constexpr int C_SUB = C_PER_WAVE / 16;

    const int dv_tile = blockIdx.x & 3;
    const int chunk_pid = blockIdx.x >> 2;
    const int bh = chunk_pid / num_chunks;
    const int c = chunk_pid % num_chunks;
    const int seq_base = c * CHUNK_C;
    const int dv_base = dv_tile * TILE_DV;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int mn = lane & 15;
    const int kg = lane >> 4;

    __shared__ uint16_t smem_s[DK][36];
    __shared__ uint16_t smem_vnew[CHUNK_C][36];
    __shared__ uint16_t smem_mat[CHUNK_C][132];
    __shared__ float smem_gamma[CHUNK_C];

    if (tid < CHUNK_C) {
        smem_gamma[tid] = gamma_buf[static_cast<size_t>(chunk_pid) * CHUNK_C + tid];
    }
    for (int u = tid; u < (DK * TILE_DV) / 4; u += 256) {
        int r = u >> 3;
        int c4 = (u & 7) << 2;
        *reinterpret_cast<uint64_t*>(&smem_s[r][c4]) =
            *reinterpret_cast<const uint64_t*>(&s_hist[(static_cast<size_t>(chunk_pid) * DK + r) * DV + dv_base + c4]);
    }
    for (int u = tid; u < (CHUNK_C * TILE_DV) / 4; u += 256) {
        int r = u >> 3;
        int c4 = (u & 7) << 2;
        *reinterpret_cast<uint64_t*>(&smem_vnew[r][c4]) =
            *reinterpret_cast<const uint64_t*>(&vnew_hist[(static_cast<size_t>(chunk_pid) * CHUNK_C + r) * DV + dv_base + c4]);
    }
    constexpr int W_VEC4 = (CHUNK_C * 128) / 4;
    for (int u = tid; u < W_VEC4; u += 256) {
        int r = u >> 5;
        int c4 = (u & 31) << 2;
        int s_idx = seq_base + r;
        uint64_t val = (s_idx < S)
            ? *reinterpret_cast<const uint64_t*>(&qkv[(static_cast<size_t>(bh) * S + s_idx) * 384 + c4])
            : 0ULL;
        *reinterpret_cast<uint64_t*>(&smem_mat[r][c4]) = val;
    }
    __syncthreads();

    const int active_waves_c = (CHUNK_C >= 64) ? 4 : (CHUNK_C / 16);
    const int wave_c_base = wave_id * C_PER_WAVE;

    Float4 o_acc[C_SUB][2];
    #pragma unroll
    for (int ci = 0; ci < C_SUB; ++ci) {
        o_acc[ci][0] = Float4{0.f, 0.f, 0.f, 0.f};
        o_acc[ci][1] = Float4{0.f, 0.f, 0.f, 0.f};
    }

    if (wave_id < active_waves_c) {
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            Int2 b_frags[2];
            #pragma unroll
            for (int vi = 0; vi < 2; ++vi) {
                int col_v = vi * 16 + mn;
                uint16_t s_col4[4] = {
                    smem_s[ks + kg * 4 + 0][col_v],
                    smem_s[ks + kg * 4 + 1][col_v],
                    smem_s[ks + kg * 4 + 2][col_v],
                    smem_s[ks + kg * 4 + 3][col_v],
                };
                std::memcpy(&b_frags[vi], s_col4, 8);
            }
            #pragma unroll
            for (int ci = 0; ci < C_SUB; ++ci) {
                int r = wave_c_base + ci * 16 + mn;
                float eg = __expf(smem_gamma[r]);
                uint16_t q4[4];
                *reinterpret_cast<uint64_t*>(q4) = *reinterpret_cast<const uint64_t*>(&smem_mat[r][ks + kg * 4]);
                #pragma unroll
                for (int v = 0; v < 4; ++v) q4[v] = f32_to_bf16_bits(bf16_bits_to_f32(q4[v]) * eg);
                Int2 q_frag;
                std::memcpy(&q_frag, q4, 8);
                o_acc[ci][0] = __builtin_mxc_mma_16x16x16bf16(b_frags[0], q_frag, o_acc[ci][0]);
                o_acc[ci][1] = __builtin_mxc_mma_16x16x16bf16(b_frags[1], q_frag, o_acc[ci][1]);
            }
        }
    }
    __syncthreads();

    constexpr int WC = (CHUNK_C >= 32) ? (CHUNK_C / 2) : 16;
    constexpr int MSUB_M = WC / 16;
    const int wr_m = (CHUNK_C >= 32) ? ((wave_id >> 1) * WC) : 0;
    const int wc_m = (CHUNK_C >= 32) ? ((wave_id & 1) * WC) : 0;
    Float4 qk_acc[MSUB_M][MSUB_M];
    #pragma unroll
    for (int mi = 0; mi < MSUB_M; ++mi)
        #pragma unroll
        for (int ni = 0; ni < MSUB_M; ++ni)
            qk_acc[mi][ni] = Float4{0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < 128; k0 += 32) {
        constexpr int KV4 = (CHUNK_C * 32) / 4;
        for (int u = tid; u < KV4; u += 256) {
            int r = u >> 3;
            int c4 = (u & 7) << 2;
            int s_idx = seq_base + r;
            uint64_t val = (s_idx < S)
                ? *reinterpret_cast<const uint64_t*>(&qkv[(static_cast<size_t>(bh) * S + s_idx) * 384 + 128 + k0 + c4])
                : 0ULL;
            *reinterpret_cast<uint64_t*>(&smem_s[r][c4]) = val;
        }
        __syncthreads();
        if (CHUNK_C >= 32 || wave_id == 0) {
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                Int2 qf[MSUB_M], kf[MSUB_M];
                #pragma unroll
                for (int mi = 0; mi < MSUB_M; ++mi) {
                    std::memcpy(&qf[mi], &smem_mat[wr_m + mi * 16 + mn][k0 + ks + kg * 4], 8);
                    std::memcpy(&kf[mi], &smem_s[wc_m + mi * 16 + mn][ks + kg * 4], 8);
                }
                #pragma unroll
                for (int mi = 0; mi < MSUB_M; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < MSUB_M; ++ni)
                        qk_acc[mi][ni] = __builtin_mxc_mma_16x16x16bf16(kf[ni], qf[mi], qk_acc[mi][ni]);
            }
        }
        __syncthreads();
    }

    if (CHUNK_C >= 32 || wave_id == 0) {
        #pragma unroll
        for (int mi = 0; mi < MSUB_M; ++mi) {
            int ri = wr_m + mi * 16 + mn;
            float gi = smem_gamma[ri];
            #pragma unroll
            for (int ni = 0; ni < MSUB_M; ++ni) {
                int cj0 = wc_m + ni * 16 + kg * 4;
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    int cj = cj0 + v;
                    float mv = (ri >= cj) ? (__expf(gi - smem_gamma[cj]) * qk_acc[mi][ni][v]) : 0.0f;
                    smem_mat[ri][cj] = f32_to_bf16_bits(mv);
                }
            }
        }
    }
    __syncthreads();

    if (wave_id < active_waves_c) {
        #pragma unroll
        for (int ks = 0; ks < CHUNK_C; ks += 16) {
            Int2 vn_frags[2];
            #pragma unroll
            for (int vi = 0; vi < 2; ++vi) {
                int col_v = vi * 16 + mn;
                uint16_t v4[4] = {
                    smem_vnew[ks + kg * 4 + 0][col_v],
                    smem_vnew[ks + kg * 4 + 1][col_v],
                    smem_vnew[ks + kg * 4 + 2][col_v],
                    smem_vnew[ks + kg * 4 + 3][col_v],
                };
                std::memcpy(&vn_frags[vi], v4, 8);
            }
            #pragma unroll
            for (int ci = 0; ci < C_SUB; ++ci) {
                Int2 m_frag;
                std::memcpy(&m_frag, &smem_mat[wave_c_base + ci * 16 + mn][ks + kg * 4], 8);
                o_acc[ci][0] = __builtin_mxc_mma_16x16x16bf16(vn_frags[0], m_frag, o_acc[ci][0]);
                o_acc[ci][1] = __builtin_mxc_mma_16x16x16bf16(vn_frags[1], m_frag, o_acc[ci][1]);
            }
        }
        #pragma unroll
        for (int ci = 0; ci < C_SUB; ++ci) {
            int r = wave_c_base + ci * 16 + mn;
            int s_idx = seq_base + r;
            if (s_idx < S) {
                #pragma unroll
                for (int vi = 0; vi < 2; ++vi) {
                    int lv = vi * 16 + kg * 4;
                    uint16_t out4[4] = {
                        f32_to_bf16_bits(o_acc[ci][vi][0]),
                        f32_to_bf16_bits(o_acc[ci][vi][1]),
                        f32_to_bf16_bits(o_acc[ci][vi][2]),
                        f32_to_bf16_bits(o_acc[ci][vi][3]),
                    };
                    *reinterpret_cast<uint64_t*>(&out_o[(static_cast<size_t>(bh) * S + s_idx) * 128 + dv_base + lv]) =
                        *reinterpret_cast<const uint64_t*>(out4);
                }
            }
        }
    }
}

// ============================================================================
// W07: GDN Recurrent Decode (q=1: fused & split) + Speculative MTP (q=2,5,8)
// Constants for W07 shapes: d_k = 128, d_v = 128, conv_k = 4
// ============================================================================
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// W07 Split Kernel 0: 1-token Conv1d + SiLU + ConvState update
__global__ __launch_bounds__(128) void w07_conv1d_q1_kernel(
    const uint16_t* __restrict__ qkv_in,     // [B, d_conv]
    uint16_t* __restrict__ conv_state,       // [B, d_conv, 3]
    const uint16_t* __restrict__ conv_w,     // [d_conv, 4]
    uint16_t* __restrict__ qkv_conv_out,     // [B, d_conv]
    int B,
    int d_conv) {
    int total = B * d_conv;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < total; i += stride) {
        int c = i % d_conv;
        size_t cs_base = static_cast<size_t>(i) * 3;
        float h0 = bf16_bits_to_f32(conv_state[cs_base + 0]);
        float h1 = bf16_bits_to_f32(conv_state[cs_base + 1]);
        float h2 = bf16_bits_to_f32(conv_state[cs_base + 2]);
        uint16_t x_bits = qkv_in[i];
        float x0 = bf16_bits_to_f32(x_bits);

        size_t w_base = static_cast<size_t>(c) * 4;
        float acc = h0 * bf16_bits_to_f32(conv_w[w_base + 0])
                  + h1 * bf16_bits_to_f32(conv_w[w_base + 1])
                  + h2 * bf16_bits_to_f32(conv_w[w_base + 2])
                  + x0 * bf16_bits_to_f32(conv_w[w_base + 3]);
        qkv_conv_out[i] = f32_to_bf16_bits(silu_f32(acc));

        conv_state[cs_base + 0] = f32_to_bf16_bits(h1);
        conv_state[cs_base + 1] = f32_to_bf16_bits(h2);
        conv_state[cs_base + 2] = x_bits;
    }
}

// W07 Decode Recurrent Kernel (FUSED=true runs conv1d in prologue; FUSED=false reads qkv_conv_out)
// 128 threads (2 waves of 64), d_k = 128, d_v = 128, TILE_DV in {16, 32, 64}.
template <typename StateT, int TILE_DV, bool FUSED>
__global__ __launch_bounds__(128) void w07_decode_step_kernel(
    const uint16_t* __restrict__ qkv_in,       // [B, d_conv] (or qkv_conv_out when !FUSED)
    uint16_t* __restrict__ conv_state,         // [B, d_conv, 3]
    const uint16_t* __restrict__ conv_w,       // [d_conv, 4]
    const float* __restrict__ gate_beta,       // [B, H, 2]
    StateT* __restrict__ s_state,              // [B, H, 128, 128]
    uint16_t* __restrict__ out_o,              // [B, H, 128]
    int H) {
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int BT = 128;
    constexpr int DK_GROUPS = BT / TILE_DV;       // 8, 4, or 2
    constexpr int ROWS_PER_THREAD = DK / DK_GROUPS; // 16, 32, or 64

    const int dv_tiles = DV / TILE_DV;
    const int cta_id = blockIdx.x;
    const int dv_tile = cta_id % dv_tiles;
    const int bh = cta_id / dv_tiles;
    const int b = bh / H;
    const int h = bh % H;
    const int d_conv = H * (2 * DK + DV);
    const int tid = threadIdx.x;

    __shared__ float smem_q[DK];
    __shared__ float smem_k[DK];
    __shared__ float smem_v[TILE_DV];
    __shared__ float smem_red[DK_GROUPS][TILE_DV];

    const int head_c_base = h * (2 * DK + DV);
    const size_t b_c_offset = static_cast<size_t>(b) * d_conv + head_c_base;

    if constexpr (FUSED) {
        // Compute conv1d + SiLU on Q (128), K (128), and this tile's V (TILE_DV).
        // Update ConvState strictly without cross-CTA write overlap:
        //   - dv_tile == 0 updates Q (0..127) and K (128..255),
        //   - every dv_tile updates its own V slice (256 + dv_tile*TILE_DV .. +TILE_DV-1).
        const int total_ch = 2 * DK + TILE_DV;
        for (int idx = tid; idx < total_ch; idx += BT) {
            int local_c = (idx < 2 * DK) ? idx : (2 * DK + dv_tile * TILE_DV + (idx - 2 * DK));
            int c = head_c_base + local_c;
            size_t flat_i = static_cast<size_t>(b) * d_conv + c;
            size_t cs_base = flat_i * 3;
            float h0 = bf16_bits_to_f32(conv_state[cs_base + 0]);
            float h1 = bf16_bits_to_f32(conv_state[cs_base + 1]);
            float h2 = bf16_bits_to_f32(conv_state[cs_base + 2]);
            uint16_t x_bits = qkv_in[flat_i];
            float x0 = bf16_bits_to_f32(x_bits);
            size_t w_base = static_cast<size_t>(c) * 4;
            float acc = h0 * bf16_bits_to_f32(conv_w[w_base + 0])
                      + h1 * bf16_bits_to_f32(conv_w[w_base + 1])
                      + h2 * bf16_bits_to_f32(conv_w[w_base + 2])
                      + x0 * bf16_bits_to_f32(conv_w[w_base + 3]);
            float val = silu_f32(acc);
            if (idx < DK) {
                smem_q[idx] = val;
            } else if (idx < 2 * DK) {
                smem_k[idx - DK] = val;
            } else {
                smem_v[idx - 2 * DK] = val;
            }
            if (idx >= 2 * DK || dv_tile == 0) {
                conv_state[cs_base + 0] = f32_to_bf16_bits(h1);
                conv_state[cs_base + 1] = f32_to_bf16_bits(h2);
                conv_state[cs_base + 2] = x_bits;
            }
        }
    } else {
        for (int idx = tid; idx < 2 * DK + TILE_DV; idx += BT) {
            if (idx < DK) {
                smem_q[idx] = bf16_bits_to_f32(qkv_in[b_c_offset + idx]);
            } else if (idx < 2 * DK) {
                smem_k[idx - DK] = bf16_bits_to_f32(qkv_in[b_c_offset + idx]);
            } else {
                smem_v[idx - 2 * DK] = bf16_bits_to_f32(qkv_in[b_c_offset + 2 * DK + dv_tile * TILE_DV + (idx - 2 * DK)]);
            }
        }
    }
    __syncthreads();

    const int dv_lane = tid % TILE_DV;
    const int dk_grp = tid / TILE_DV;
    const int dv_col = dv_tile * TILE_DV + dv_lane;
    const size_t s_bh_base = static_cast<size_t>(bh) * (DK * DV);

    float g = gate_beta[bh * 2 + 0];
    float beta = gate_beta[bh * 2 + 1];
    float alpha = __expf(g);

    float s_reg[ROWS_PER_THREAD];
    float ks_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r) {
        int k_idx = dk_grp * ROWS_PER_THREAD + r;
        float s_val = load_state_elem<StateT>(s_state, s_bh_base + k_idx * DV + dv_col) * alpha;
        s_reg[r] = s_val;
        ks_part += smem_k[k_idx] * s_val;
    }
    smem_red[dk_grp][dv_lane] = ks_part;
    __syncthreads();

    float ks_sum = 0.0f;
    #pragma unroll
    for (int g_idx = 0; g_idx < DK_GROUPS; ++g_idx) {
        ks_sum += smem_red[g_idx][dv_lane];
    }
    float v_new = beta * (smem_v[dv_lane] - ks_sum);

    float o_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r) {
        int k_idx = dk_grp * ROWS_PER_THREAD + r;
        float s_upd = s_reg[r] + smem_k[k_idx] * v_new;
        store_state_elem<StateT>(s_state, s_bh_base + k_idx * DV + dv_col, s_upd);
        o_part += smem_q[k_idx] * s_upd;
    }
    smem_red[dk_grp][dv_lane] = o_part;
    __syncthreads();

    if (dk_grp == 0) {
        float o_sum = 0.0f;
        #pragma unroll
        for (int g_idx = 0; g_idx < DK_GROUPS; ++g_idx) {
            o_sum += smem_red[g_idx][dv_lane];
        }
        out_o[static_cast<size_t>(bh) * DV + dv_col] = f32_to_bf16_bits(o_sum);
    }
}

// W07 Speculative MTP Kernel 0: Sequential q-step verification (WRITE_SNAPSHOTS=true or false)
// 256 threads (4 waves of 64), TILE_DV in {16, 32}, MAX_Q = 8.
template <typename StateT, int TILE_DV, bool WRITE_SNAPSHOTS>
__global__ __launch_bounds__(256) void w07_mtp_verify_kernel(
    const uint16_t* __restrict__ qkv_tokens,   // [B, q, d_conv]
    const uint16_t* __restrict__ conv_state,   // [B, d_conv, 3]
    const uint16_t* __restrict__ conv_w,       // [d_conv, 4]
    const float* __restrict__ gate_beta,       // [B, q, H, 2]
    const StateT* __restrict__ s0_state,       // [B, H, 128, 128]
    StateT* __restrict__ snap_scratch,         // [q, B, H, 128, 128] (unused if !WRITE_SNAPSHOTS)
    uint16_t* __restrict__ out_o,              // [B, q, H, 128]
    int H,
    int q_tokens) {
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int BT = 256;
    constexpr int MAX_Q = 8;
    constexpr int DK_GROUPS = BT / TILE_DV;         // 16 or 8
    constexpr int ROWS_PER_THREAD = DK / DK_GROUPS; // 8 or 16

    const int dv_tiles = DV / TILE_DV;
    const int cta_id = blockIdx.x;
    const int dv_tile = cta_id % dv_tiles;
    const int bh = cta_id / dv_tiles;
    const int b = bh / H;
    const int h = bh % H;
    const int d_conv = H * (2 * DK + DV);
    const int tid = threadIdx.x;

    __shared__ float smem_q[MAX_Q][DK];
    __shared__ float smem_k[MAX_Q][DK];
    __shared__ float smem_v[MAX_Q][TILE_DV];
    __shared__ float smem_red[DK_GROUPS][TILE_DV];

    const int head_c_base = h * (2 * DK + DV);
    const int total_ch = 2 * DK + TILE_DV;

    // Prologue: compute q-token short causal conv1d + SiLU into shared memory
    for (int idx = tid; idx < total_ch; idx += BT) {
        int local_c = (idx < 2 * DK) ? idx : (2 * DK + dv_tile * TILE_DV + (idx - 2 * DK));
        int c = head_c_base + local_c;
        size_t cs_base = (static_cast<size_t>(b) * d_conv + c) * 3;
        float hist[3 + MAX_Q];
        hist[0] = bf16_bits_to_f32(conv_state[cs_base + 0]);
        hist[1] = bf16_bits_to_f32(conv_state[cs_base + 1]);
        hist[2] = bf16_bits_to_f32(conv_state[cs_base + 2]);
        for (int t = 0; t < q_tokens; ++t) {
            size_t qkv_idx = (static_cast<size_t>(b) * q_tokens + t) * d_conv + c;
            hist[3 + t] = bf16_bits_to_f32(qkv_tokens[qkv_idx]);
        }
        size_t w_base = static_cast<size_t>(c) * 4;
        float w0 = bf16_bits_to_f32(conv_w[w_base + 0]);
        float w1 = bf16_bits_to_f32(conv_w[w_base + 1]);
        float w2 = bf16_bits_to_f32(conv_w[w_base + 2]);
        float w3 = bf16_bits_to_f32(conv_w[w_base + 3]);

        for (int t = 0; t < q_tokens; ++t) {
            float acc = hist[t] * w0 + hist[t + 1] * w1 + hist[t + 2] * w2 + hist[t + 3] * w3;
            float val = silu_f32(acc);
            if (idx < DK) {
                smem_q[t][idx] = val;
            } else if (idx < 2 * DK) {
                smem_k[t][idx - DK] = val;
            } else {
                smem_v[t][idx - 2 * DK] = val;
            }
        }
    }

    const int dv_lane = tid % TILE_DV;
    const int dk_grp = tid / TILE_DV;
    const int dv_col = dv_tile * TILE_DV + dv_lane;
    const size_t state_stride_bh = DK * DV;
    const size_t s_bh_base = static_cast<size_t>(bh) * state_stride_bh;
    const size_t total_bh_elems = static_cast<size_t>(gridDim.x / dv_tiles) * state_stride_bh;

    float s_reg[ROWS_PER_THREAD];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r) {
        int k_idx = dk_grp * ROWS_PER_THREAD + r;
        s_reg[r] = load_state_elem<StateT>(s0_state, s_bh_base + k_idx * DV + dv_col);
    }
    __syncthreads();

    // Sequential q-token verification loop (iter_distance = 1 loop-carried state dependency)
    for (int t = 0; t < q_tokens; ++t) {
        size_t gb_idx = ((static_cast<size_t>(b) * q_tokens + t) * H + h) * 2;
        float alpha = __expf(gate_beta[gb_idx + 0]);
        float beta = gate_beta[gb_idx + 1];

        float ks_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_THREAD; ++r) {
            int k_idx = dk_grp * ROWS_PER_THREAD + r;
            float s_dec = s_reg[r] * alpha;
            s_reg[r] = s_dec;
            ks_part += smem_k[t][k_idx] * s_dec;
        }
        smem_red[dk_grp][dv_lane] = ks_part;
        __syncthreads();

        float ks_sum = 0.0f;
        #pragma unroll
        for (int g_idx = 0; g_idx < DK_GROUPS; ++g_idx) {
            ks_sum += smem_red[g_idx][dv_lane];
        }
        float v_new = beta * (smem_v[t][dv_lane] - ks_sum);

        float o_part = 0.0f;
        size_t snap_t_base = static_cast<size_t>(t) * total_bh_elems + s_bh_base;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_THREAD; ++r) {
            int k_idx = dk_grp * ROWS_PER_THREAD + r;
            float s_upd = s_reg[r] + smem_k[t][k_idx] * v_new;
            s_reg[r] = s_upd;
            if constexpr (WRITE_SNAPSHOTS) {
                store_state_elem<StateT>(snap_scratch, snap_t_base + k_idx * DV + dv_col, s_upd);
            }
            o_part += smem_q[t][k_idx] * s_upd;
        }
        smem_red[dk_grp][dv_lane] = o_part;
        __syncthreads();

        if (dk_grp == 0) {
            float o_sum = 0.0f;
            #pragma unroll
            for (int g_idx = 0; g_idx < DK_GROUPS; ++g_idx) {
                o_sum += smem_red[g_idx][dv_lane];
            }
            size_t o_idx = ((static_cast<size_t>(b) * q_tokens + t) * H + h) * DV + dv_col;
            out_o[o_idx] = f32_to_bf16_bits(o_sum);
        }
        __syncthreads();
    }
}

// W07 Snapshot Commit Kernel 1: Copy accepted snapshot (replay_steps - 1) -> S_state & commit ConvState
template <typename StateT, int TILE_DV>
__global__ __launch_bounds__(256) void w07_mtp_snapshot_commit_kernel(
    const uint16_t* __restrict__ qkv_tokens,   // [B, q, d_conv]
    uint16_t* __restrict__ conv_state,         // [B, d_conv, 3]
    const StateT* __restrict__ snap_scratch,   // [q, B, H, 128, 128]
    StateT* __restrict__ s_state,              // [B, H, 128, 128]
    int H,
    int q_tokens,
    int replay_steps) {
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int BT = 256;
    constexpr int DK_GROUPS = BT / TILE_DV;
    constexpr int ROWS_PER_THREAD = DK / DK_GROUPS;

    const int dv_tiles = DV / TILE_DV;
    const int cta_id = blockIdx.x;
    const int dv_tile = cta_id % dv_tiles;
    const int bh = cta_id / dv_tiles;
    const int b = bh / H;
    const int h = bh % H;
    const int d_conv = H * (2 * DK + DV);
    const int tid = threadIdx.x;

    const int dv_lane = tid % TILE_DV;
    const int dk_grp = tid / TILE_DV;
    const int dv_col = dv_tile * TILE_DV + dv_lane;
    const size_t state_stride_bh = DK * DV;
    const size_t s_bh_base = static_cast<size_t>(bh) * state_stride_bh;
    const size_t total_bh_elems = static_cast<size_t>(gridDim.x / dv_tiles) * state_stride_bh;
    const size_t snap_acc_base = static_cast<size_t>(replay_steps - 1) * total_bh_elems + s_bh_base;

    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r) {
        int k_idx = dk_grp * ROWS_PER_THREAD + r;
        StateT v = snap_scratch[snap_acc_base + k_idx * DV + dv_col];
        s_state[s_bh_base + k_idx * DV + dv_col] = v;
    }

    // Commit ConvState once per head (on dv_tile == 0)
    if (dv_tile == 0) {
        const int head_c_base = h * (2 * DK + DV);
        for (int local_c = tid; local_c < 2 * DK + DV; local_c += BT) {
            int c = head_c_base + local_c;
            size_t cs_base = (static_cast<size_t>(b) * d_conv + c) * 3;
            uint16_t seq[11];
            seq[0] = conv_state[cs_base + 0];
            seq[1] = conv_state[cs_base + 1];
            seq[2] = conv_state[cs_base + 2];
            for (int t = 0; t < replay_steps; ++t) {
                seq[3 + t] = qkv_tokens[(static_cast<size_t>(b) * q_tokens + t) * d_conv + c];
            }
            conv_state[cs_base + 0] = seq[replay_steps + 0];
            conv_state[cs_base + 1] = seq[replay_steps + 1];
            conv_state[cs_base + 2] = seq[replay_steps + 2];
        }
    }
}

// W07 Recompute Commit Kernel 1: Re-read S_0 and replay `replay_steps` sequential updates -> commit S_state & ConvState
template <typename StateT, int TILE_DV>
__global__ __launch_bounds__(256) void w07_mtp_recompute_commit_kernel(
    const uint16_t* __restrict__ qkv_tokens,   // [B, q, d_conv]
    uint16_t* __restrict__ conv_state,         // [B, d_conv, 3]
    const uint16_t* __restrict__ conv_w,       // [d_conv, 4]
    const float* __restrict__ gate_beta,       // [B, q, H, 2]
    StateT* __restrict__ s_state,              // [B, H, 128, 128]
    int H,
    int q_tokens,
    int replay_steps) {
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int BT = 256;
    constexpr int MAX_Q = 8;
    constexpr int DK_GROUPS = BT / TILE_DV;
    constexpr int ROWS_PER_THREAD = DK / DK_GROUPS;

    const int dv_tiles = DV / TILE_DV;
    const int cta_id = blockIdx.x;
    const int dv_tile = cta_id % dv_tiles;
    const int bh = cta_id / dv_tiles;
    const int b = bh / H;
    const int h = bh % H;
    const int d_conv = H * (2 * DK + DV);
    const int tid = threadIdx.x;

    __shared__ float smem_k[MAX_Q][DK];
    __shared__ float smem_v[MAX_Q][TILE_DV];
    __shared__ float smem_red[DK_GROUPS][TILE_DV];

    const int head_c_base = h * (2 * DK + DV);
    // Only need K (128..255) and this tile's V (256..) for state replay; dv_tile == 0 also commits ConvState across 0..383!
    const int ch_count = (dv_tile == 0) ? (2 * DK + DV) : (DK + TILE_DV);
    for (int idx = tid; idx < ch_count; idx += BT) {
        int local_c;
        if (dv_tile == 0) {
            local_c = idx;
        } else {
            local_c = (idx < DK) ? (DK + idx) : (2 * DK + dv_tile * TILE_DV + (idx - DK));
        }
        int c = head_c_base + local_c;
        size_t cs_base = (static_cast<size_t>(b) * d_conv + c) * 3;
        uint16_t raw_seq[3 + MAX_Q];
        raw_seq[0] = conv_state[cs_base + 0];
        raw_seq[1] = conv_state[cs_base + 1];
        raw_seq[2] = conv_state[cs_base + 2];
        for (int t = 0; t < replay_steps; ++t) {
            raw_seq[3 + t] = qkv_tokens[(static_cast<size_t>(b) * q_tokens + t) * d_conv + c];
        }

        bool need_k = (local_c >= DK && local_c < 2 * DK);
        bool need_v = (local_c >= 2 * DK + dv_tile * TILE_DV && local_c < 2 * DK + (dv_tile + 1) * TILE_DV);
        if (need_k || need_v) {
            size_t w_base = static_cast<size_t>(c) * 4;
            float w0 = bf16_bits_to_f32(conv_w[w_base + 0]);
            float w1 = bf16_bits_to_f32(conv_w[w_base + 1]);
            float w2 = bf16_bits_to_f32(conv_w[w_base + 2]);
            float w3 = bf16_bits_to_f32(conv_w[w_base + 3]);
            for (int t = 0; t < replay_steps; ++t) {
                float acc = bf16_bits_to_f32(raw_seq[t]) * w0
                          + bf16_bits_to_f32(raw_seq[t + 1]) * w1
                          + bf16_bits_to_f32(raw_seq[t + 2]) * w2
                          + bf16_bits_to_f32(raw_seq[t + 3]) * w3;
                float val = silu_f32(acc);
                if (need_k) {
                    smem_k[t][local_c - DK] = val;
                } else {
                    smem_v[t][local_c - (2 * DK + dv_tile * TILE_DV)] = val;
                }
            }
        }
        if (dv_tile == 0) {
            conv_state[cs_base + 0] = raw_seq[replay_steps + 0];
            conv_state[cs_base + 1] = raw_seq[replay_steps + 1];
            conv_state[cs_base + 2] = raw_seq[replay_steps + 2];
        }
    }

    const int dv_lane = tid % TILE_DV;
    const int dk_grp = tid / TILE_DV;
    const int dv_col = dv_tile * TILE_DV + dv_lane;
    const size_t s_bh_base = static_cast<size_t>(bh) * (DK * DV);

    float s_reg[ROWS_PER_THREAD];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r) {
        int k_idx = dk_grp * ROWS_PER_THREAD + r;
        s_reg[r] = load_state_elem<StateT>(s_state, s_bh_base + k_idx * DV + dv_col);
    }
    __syncthreads();

    for (int t = 0; t < replay_steps; ++t) {
        size_t gb_idx = ((static_cast<size_t>(b) * q_tokens + t) * H + h) * 2;
        float alpha = __expf(gate_beta[gb_idx + 0]);
        float beta = gate_beta[gb_idx + 1];

        float ks_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_THREAD; ++r) {
            int k_idx = dk_grp * ROWS_PER_THREAD + r;
            float s_dec = s_reg[r] * alpha;
            s_reg[r] = s_dec;
            ks_part += smem_k[t][k_idx] * s_dec;
        }
        smem_red[dk_grp][dv_lane] = ks_part;
        __syncthreads();

        float ks_sum = 0.0f;
        #pragma unroll
        for (int g_idx = 0; g_idx < DK_GROUPS; ++g_idx) {
            ks_sum += smem_red[g_idx][dv_lane];
        }
        float v_new = beta * (smem_v[t][dv_lane] - ks_sum);

        #pragma unroll
        for (int r = 0; r < ROWS_PER_THREAD; ++r) {
            int k_idx = dk_grp * ROWS_PER_THREAD + r;
            s_reg[r] += smem_k[t][k_idx] * v_new;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r) {
        int k_idx = dk_grp * ROWS_PER_THREAD + r;
        store_state_elem<StateT>(s_state, s_bh_base + k_idx * DV + dv_col, s_reg[r]);
    }
}

// ============================================================================
// W09: FP8 Fused Register-Dequant + Native 16x16x16 BF16 MMA & Workspace Dequant
// ============================================================================
// GRAN: 0 = per_tensor, 1 = per_channel, 2 = block_128x128
template <bool IS_E5M2, int GRAN, int TILE_M, int TILE_N, int SPLIT_K>
__global__ __launch_bounds__(256) void w09_fp8_fused_mma_kernel(
    const uint8_t* __restrict__ A,        // [M, K]
    const uint8_t* __restrict__ B,        // [N, K]
    const float* __restrict__ scale_a,    // [1] or [M] or [M, K/128]
    const float* __restrict__ scale_b,    // [1] or [N] or [N/128, K/128]
    void* __restrict__ C_or_part,         // uint16_t [M, N] if SPLIT_K==1 else float [SPLIT_K, M, N]
    int M,
    int N,
    int K) {
    constexpr int STEP_K = 32;
    constexpr int WM = TILE_M / 2;        // 2x2 wave arrangement (each wave: WM x WN)
    constexpr int WN = TILE_N / 2;
    constexpr int M_SUB = WM / 16;        // 1 or 2
    constexpr int N_SUB = WN / 16;        // 2 or 4

    const int pid = blockIdx.x;
    int sk_id = 0;
    int tile_id = pid;
    if constexpr (SPLIT_K > 1) {
        sk_id = pid % SPLIT_K;
        tile_id = pid / SPLIT_K;
    }
    const int n_tiles = (N + TILE_N - 1) / TILE_N;
    const int pid_m = tile_id / n_tiles;
    const int pid_n = tile_id % n_tiles;
    const int m_base = pid_m * TILE_M;
    const int n_base = pid_n * TILE_N;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;         // 0..3
    const int lane = tid & 63;
    const int mn = lane & 15;
    const int kg = lane >> 4;             // 0..3
    const int wave_m = (wave_id >> 1) * WM;
    const int wave_n = (wave_id & 1) * WN;

    __shared__ uint8_t smem_a[TILE_M][STEP_K + 4];
    __shared__ uint8_t smem_b[TILE_N][STEP_K + 4];

    Float4 acc[M_SUB][N_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni) {
            acc[mi][ni] = Float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const int k_per_split = K / SPLIT_K;
    const int k_start = sk_id * k_per_split;
    const int k_end = k_start + k_per_split;
    const int k_blks = K >> 7;

    float sa_fixed[M_SUB];
    float sb_fixed[N_SUB];
    if constexpr (GRAN == 0) {
        float sa0 = scale_a[0];
        float sb0 = scale_b[0];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) sa_fixed[mi] = sa0;
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni) sb_fixed[ni] = sb0;
    } else if constexpr (GRAN == 1) {
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            int gm = m_base + wave_m + mi * 16 + mn;
            sa_fixed[mi] = (gm < M) ? scale_a[gm] : 0.0f;
        }
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni) {
            int gn = n_base + wave_n + ni * 16 + mn;
            sb_fixed[ni] = (gn < N) ? scale_b[gn] : 0.0f;
        }
    }

    for (int k0 = k_start; k0 < k_end; k0 += STEP_K) {
        // Cooperative 4-byte vectorized global -> SMEM staging
        constexpr int A_WORDS = (TILE_M * STEP_K) / 4;
        for (int w = tid; w < A_WORDS; w += 256) {
            int r = w >> 3;               // 8 uint32 words = 32 bytes per row
            int c4 = (w & 7) << 2;
            int gm = m_base + r;
            uint32_t packed = (gm < M) ? *reinterpret_cast<const uint32_t*>(&A[static_cast<size_t>(gm) * K + k0 + c4]) : 0U;
            *reinterpret_cast<uint32_t*>(&smem_a[r][c4]) = packed;
        }
        constexpr int B_WORDS = (TILE_N * STEP_K) / 4;
        for (int w = tid; w < B_WORDS; w += 256) {
            int r = w >> 3;
            int c4 = (w & 7) << 2;
            int gn = n_base + r;
            uint32_t packed = (gn < N) ? *reinterpret_cast<const uint32_t*>(&B[static_cast<size_t>(gn) * K + k0 + c4]) : 0U;
            *reinterpret_cast<uint32_t*>(&smem_b[r][c4]) = packed;
        }
        __syncthreads();

        float sa_cur[M_SUB];
        float sb_cur[N_SUB];
        if constexpr (GRAN == 2) {
            int kb = k0 >> 7;
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                int gm = m_base + wave_m + mi * 16 + mn;
                sa_cur[mi] = (gm < M) ? scale_a[gm * k_blks + kb] : 0.0f;
            }
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                int gn = n_base + wave_n + ni * 16 + mn;
                sb_cur[ni] = (gn < N) ? scale_b[(gn >> 7) * k_blks + kb] : 0.0f;
            }
        } else {
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) sa_cur[mi] = sa_fixed[mi];
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) sb_cur[ni] = sb_fixed[ni];
        }

        #pragma unroll
        for (int ks = 0; ks < STEP_K; ks += 16) {
            Int2 a_frags[M_SUB];
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                uint32_t raw4 = *reinterpret_cast<const uint32_t*>(&smem_a[wave_m + mi * 16 + mn][ks + kg * 4]);
                uint16_t bf[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint8_t byte_v = static_cast<uint8_t>((raw4 >> (r * 8)) & 0xFFU);
                    bf[r] = f32_to_bf16_bits(fp8_to_f32<IS_E5M2>(byte_v) * sa_cur[mi]);
                }
                std::memcpy(&a_frags[mi], bf, 8);
            }

            Int2 b_frags[N_SUB];
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                uint32_t raw4 = *reinterpret_cast<const uint32_t*>(&smem_b[wave_n + ni * 16 + mn][ks + kg * 4]);
                uint16_t bf[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint8_t byte_v = static_cast<uint8_t>((raw4 >> (r * 8)) & 0xFFU);
                    bf[r] = f32_to_bf16_bits(fp8_to_f32<IS_E5M2>(byte_v) * sb_cur[ni]);
                }
                std::memcpy(&b_frags[ni], bf, 8);
            }

            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    acc[mi][ni] = __builtin_mxc_mma_16x16x16bf16(b_frags[ni], a_frags[mi], acc[mi][ni]);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue store: acc[mi][ni][v] corresponds to C[m = mn, n = kg * 4 + v]
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        int gm = m_base + wave_m + mi * 16 + mn;
        if (gm < M) {
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                int gn = n_base + wave_n + ni * 16 + kg * 4;
                if (gn + 3 < N) {
                    if constexpr (SPLIT_K > 1) {
                        float* c_part = static_cast<float*>(C_or_part);
                        size_t base_idx = (static_cast<size_t>(sk_id) * M + gm) * N + gn;
                        c_part[base_idx + 0] = acc[mi][ni][0];
                        c_part[base_idx + 1] = acc[mi][ni][1];
                        c_part[base_idx + 2] = acc[mi][ni][2];
                        c_part[base_idx + 3] = acc[mi][ni][3];
                    } else {
                        uint16_t* c_out = static_cast<uint16_t*>(C_or_part);
                        uint16_t out4[4] = {
                            f32_to_bf16_bits(acc[mi][ni][0]),
                            f32_to_bf16_bits(acc[mi][ni][1]),
                            f32_to_bf16_bits(acc[mi][ni][2]),
                            f32_to_bf16_bits(acc[mi][ni][3]),
                        };
                        *reinterpret_cast<uint64_t*>(&c_out[static_cast<size_t>(gm) * N + gn]) =
                            *reinterpret_cast<const uint64_t*>(out4);
                    }
                }
            }
        }
    }
}

// W09 Materialized Workspace Dequant Kernel (uint4 = 16 FP8 bytes per thread -> 16 BF16 elements)
// SCALE_MODE: 0 = scalar, 1 = per_row [ROWS], 2 = row_grp128 [ROWS, K/128], 3 = blk128x128 [ROWS/128, K/128]
template <bool IS_E5M2, int SCALE_MODE>
__global__ __launch_bounds__(256) void w09_fp8_dequant_ws_kernel(
    const uint8_t* __restrict__ in_fp8,
    const float* __restrict__ scales,
    uint16_t* __restrict__ out_bf16,
    int rows,
    int K) {
    int total_vec16 = (rows * K) >> 4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int k_vec16 = K >> 4;
    int k_blks = K >> 7;

    for (int v = idx; v < total_vec16; v += stride) {
        int r = v / k_vec16;
        int k0 = (v % k_vec16) << 4;
        float sc;
        if constexpr (SCALE_MODE == 0) {
            sc = scales[0];
        } else if constexpr (SCALE_MODE == 1) {
            sc = scales[r];
        } else if constexpr (SCALE_MODE == 2) {
            sc = scales[r * k_blks + (k0 >> 7)];
        } else {
            sc = scales[(r >> 7) * k_blks + (k0 >> 7)];
        }

        uint4 raw = *reinterpret_cast<const uint4*>(&in_fp8[static_cast<size_t>(v) << 4]);
        uint8_t bytes[16];
        std::memcpy(bytes, &raw, 16);
        uint16_t dst[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dst[i] = f32_to_bf16_bits(fp8_to_f32<IS_E5M2>(bytes[i]) * sc);
        }
        uint4 out_lo, out_hi;
        std::memcpy(&out_lo, &dst[0], 16);
        std::memcpy(&out_hi, &dst[8], 16);
        uint4* out_vec = reinterpret_cast<uint4*>(out_bf16);
        out_vec[v * 2 + 0] = out_lo;
        out_vec[v * 2 + 1] = out_hi;
    }
}

// ============================================================================
// W10: Dense FP16 Skinny GEMV + W4A16 Skinny SIMT VFMA + W4A16 Staged MMA
// ============================================================================
// Dense FP16 Skinny GEMV (M in {1, 2}): 128 threads (2 waves), k_lanes = 8, 16 cols/CTA
template <int M_FIXED, int SPLIT_K>
__global__ __launch_bounds__(128) void w10_dense_fp16_skinny_kernel(
    const uint16_t* __restrict__ A,       // [M, K]
    const uint16_t* __restrict__ B,       // [N, K]
    void* __restrict__ C_or_part,
    int N,
    int K) {
    constexpr int K_LANES = 8;
    constexpr int COLS_CTA = 16;          // 128 threads / 8 k_lanes = 16 cols per CTA
    const int pid = blockIdx.x;
    int sk_id = 0;
    int tile_n = pid;
    if constexpr (SPLIT_K > 1) {
        sk_id = pid % SPLIT_K;
        tile_n = pid / SPLIT_K;
    }
    const int tid = threadIdx.x;
    const int k_lane = tid & 7;
    const int col_local = tid >> 3;       // 0..15
    const int gn = tile_n * COLS_CTA + col_local;

    const int k_per_split = K / SPLIT_K;
    const int k_start = sk_id * k_per_split;
    const int k_end = k_start + k_per_split;

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    if (gn < N) {
        const uint16_t* b_row = B + static_cast<size_t>(gn) * K;
        // Each k_lane loads uint4 = 8 fp16 (16B); 8 k_lanes cover 64 fp16 (128B cache line) per step!
        for (int k0 = k_start + k_lane * 8; k0 < k_end; k0 += K_LANES * 8) {
            uint4 bv = *reinterpret_cast<const uint4*>(&b_row[k0]);
            uint16_t bh[8];
            std::memcpy(bh, &bv, 16);
            float bf[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) bf[i] = fp16_bits_to_f32(bh[i]);

            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                uint4 av = *reinterpret_cast<const uint4*>(&A[static_cast<size_t>(m) * K + k0]);
                uint16_t ah[8];
                std::memcpy(ah, &av, 16);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[m] += fp16_bits_to_f32(ah[i]) * bf[i];
                }
            }
        }
    }

    // Intra-wave width-8 butterfly reduction across k_lanes (0..7)
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        acc[m] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[m], 4, 8);
        acc[m] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[m], 2, 8);
        acc[m] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[m], 1, 8);
    }

    if (k_lane == 0 && gn < N) {
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if constexpr (SPLIT_K > 1) {
                float* c_part = static_cast<float*>(C_or_part);
                c_part[(static_cast<size_t>(sk_id) * M_FIXED + m) * N + gn] = acc[m];
            } else {
                uint16_t* c_out = static_cast<uint16_t*>(C_or_part);
                c_out[static_cast<size_t>(m) * N + gn] = f32_to_fp16_bits(acc[m]);
            }
        }
    }
}

// W10 Skinny W4A16 SIMT VFMA Kernel (M in {1, 2, 16}, GROUP_SIZE in {16, 32, 128}, HAS_ZP in {false, true})
// 128 threads (2 waves), k_lanes = 8, 16 cols/CTA (COLS_PER_LANE = 2 -> 32 cols/CTA!).
// Each k_lane loads uint4 = 4 x uint32 = 32 packed 4-bit weights (16B); 8 k_lanes = 128B coalesced cache line (256 weights/step)!
template <bool IS_BF16, int M_MAX, int GROUP_SIZE, bool HAS_ZP, int SPLIT_K>
__global__ __launch_bounds__(128) void w10_w4a16_simt_kernel(
    const uint16_t* __restrict__ A,           // [M, K]
    const uint32_t* __restrict__ W_packed,    // [N, K / 8]
    const uint16_t* __restrict__ Scales,      // [N, K / GROUP_SIZE]
    const uint32_t* __restrict__ Zeros_pack,  // [N, (K / GROUP_SIZE) / 8] (nullptr if !HAS_ZP)
    void* __restrict__ C_or_part,
    int M,
    int N,
    int K) {
    constexpr int K_LANES = 8;
    constexpr int COLS_LANE = 2;
    constexpr int TILE_N = 16 * COLS_LANE;    // 32 output columns per CTA

    const int pid = blockIdx.x;
    int sk_id = 0;
    int tile_n = pid;
    if constexpr (SPLIT_K > 1) {
        sk_id = pid % SPLIT_K;
        tile_n = pid / SPLIT_K;
    }

    const int tid = threadIdx.x;
    const int k_lane = tid & 7;
    const int col_grp = tid >> 3;             // 0..15
    const int k_words = K >> 3;               // K / 8 uint32s per row
    const int num_groups = K / GROUP_SIZE;
    const int zp_words = num_groups >> 3;

    const int k_per_split = K / SPLIT_K;
    const int k_start = sk_id * k_per_split;
    const int k_end = k_start + k_per_split;

    float acc[COLS_LANE][M_MAX];
    #pragma unroll
    for (int c = 0; c < COLS_LANE; ++c) {
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            acc[c][m] = 0.0f;
        }
    }

    // Step along K by 256 weights (8 k_lanes x 32 weights per uint4 load)
    for (int k0 = k_start + k_lane * 32; k0 < k_end; k0 += K_LANES * 32) {
        float a_vals[M_MAX][32];
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                const uint4* a_vec_ptr = reinterpret_cast<const uint4*>(&A[static_cast<size_t>(m) * K + k0]);
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    uint4 av = a_vec_ptr[v];
                    uint16_t ah[8];
                    std::memcpy(ah, &av, 16);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        a_vals[m][v * 8 + i] = act16_to_f32<IS_BF16>(ah[i]);
                    }
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < COLS_LANE; ++c) {
            int gn = tile_n * TILE_N + c * 16 + col_grp;
            if (gn < N) {
                uint4 wv = *reinterpret_cast<const uint4*>(&W_packed[static_cast<size_t>(gn) * k_words + (k0 >> 3)]);
                uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};

                if constexpr (GROUP_SIZE >= 32) {
                    int g_idx = k0 / GROUP_SIZE;
                    float sc = act16_to_f32<IS_BF16>(Scales[static_cast<size_t>(gn) * num_groups + g_idx]);
                    float zp = 8.0f;
                    if constexpr (HAS_ZP) {
                        uint32_t zw = Zeros_pack[static_cast<size_t>(gn) * zp_words + (g_idx >> 3)];
                        zp = static_cast<float>((zw >> ((g_idx & 7) * 4)) & 0xFU);
                    }
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        uint32_t pw = words[w];
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            float w_deq = (static_cast<float>((pw >> (r * 4)) & 0xFU) - zp) * sc;
                            int idx32 = w * 8 + r;
                            #pragma unroll
                            for (int m = 0; m < M_MAX; ++m) {
                                acc[c][m] += a_vals[m][idx32] * w_deq;
                            }
                        }
                    }
                } else {
                    // GROUP_SIZE == 16: two 16-weight groups inside each 32-weight uint4 load!
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        int g_idx = (k0 + sub * 16) / 16;
                        float sc = act16_to_f32<IS_BF16>(Scales[static_cast<size_t>(gn) * num_groups + g_idx]);
                        float zp = 8.0f;
                        if constexpr (HAS_ZP) {
                            uint32_t zw = Zeros_pack[static_cast<size_t>(gn) * zp_words + (g_idx >> 3)];
                            zp = static_cast<float>((zw >> ((g_idx & 7) * 4)) & 0xFU);
                        }
                        #pragma unroll
                        for (int w = sub * 2; w < sub * 2 + 2; ++w) {
                            uint32_t pw = words[w];
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                float w_deq = (static_cast<float>((pw >> (r * 4)) & 0xFU) - zp) * sc;
                                int idx32 = w * 8 + r;
                                #pragma unroll
                                for (int m = 0; m < M_MAX; ++m) {
                                    acc[c][m] += a_vals[m][idx32] * w_deq;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Intra-wave width-8 butterfly reduction across k_lanes
    #pragma unroll
    for (int c = 0; c < COLS_LANE; ++c) {
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            acc[c][m] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[c][m], 4, 8);
            acc[c][m] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[c][m], 2, 8);
            acc[c][m] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[c][m], 1, 8);
        }
        int gn = tile_n * TILE_N + c * 16 + col_grp;
        if (k_lane == 0 && gn < N) {
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < M) {
                    if constexpr (SPLIT_K > 1) {
                        float* c_part = static_cast<float*>(C_or_part);
                        c_part[(static_cast<size_t>(sk_id) * M + m) * N + gn] = acc[c][m];
                    } else {
                        uint16_t* c_out = static_cast<uint16_t*>(C_or_part);
                        c_out[static_cast<size_t>(m) * N + gn] = f32_to_act16<IS_BF16>(acc[c][m]);
                    }
                }
            }
        }
    }
}

// W10 Staged MMA W4A16 Kernel (TILE_M in {32, 64}, TILE_N in {64, 128}, STEP_K = 32, 256 threads = 4 waves)
template <bool IS_BF16, int GROUP_SIZE, bool HAS_ZP, int TILE_M, int TILE_N, int SPLIT_K>
__global__ __launch_bounds__(256) void w10_w4a16_staged_mma_kernel(
    const uint16_t* __restrict__ A,           // [M, K]
    const uint32_t* __restrict__ W_packed,    // [N, K / 8]
    const uint16_t* __restrict__ Scales,      // [N, K / GROUP_SIZE]
    const uint32_t* __restrict__ Zeros_pack,  // [N, (K / GROUP_SIZE) / 8]
    void* __restrict__ C_or_part,
    int M,
    int N,
    int K) {
    constexpr int STEP_K = 32;
    constexpr int WM = TILE_M / 2;            // 16 or 32
    constexpr int WN = TILE_N / 2;            // 32 or 64
    constexpr int M_SUB = WM / 16;            // 1 or 2
    constexpr int N_SUB = WN / 16;            // 2 or 4

    const int pid = blockIdx.x;
    int sk_id = 0;
    int tile_id = pid;
    if constexpr (SPLIT_K > 1) {
        sk_id = pid % SPLIT_K;
        tile_id = pid / SPLIT_K;
    }
    const int n_tiles = (N + TILE_N - 1) / TILE_N;
    const int pid_m = tile_id / n_tiles;
    const int pid_n = tile_id % n_tiles;
    const int m_base = pid_m * TILE_M;
    const int n_base = pid_n * TILE_N;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int mn = lane & 15;
    const int kg = lane >> 4;                 // 0..3
    const int wave_m = (wave_id >> 1) * WM;
    const int wave_n = (wave_id & 1) * WN;

    __shared__ uint16_t smem_a[TILE_M][STEP_K + 4];
    __shared__ uint32_t smem_w[TILE_N][5];    // 4 uint32s = 32 nibbles per row (+1 bank pad)

    Float4 acc[M_SUB][N_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni) {
            acc[mi][ni] = Float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const int k_words = K >> 3;
    const int num_groups = K / GROUP_SIZE;
    const int zp_words = num_groups >> 3;
    const int k_per_split = K / SPLIT_K;
    const int k_start = sk_id * k_per_split;
    const int k_end = k_start + k_per_split;

    for (int k0 = k_start; k0 < k_end; k0 += STEP_K) {
        // Stage A [TILE_M, 32] via 8-byte (4 x uint16) loads
        constexpr int A_VEC4 = (TILE_M * STEP_K) / 4;
        for (int u = tid; u < A_VEC4; u += 256) {
            int r = u >> 3;
            int c4 = (u & 7) << 2;
            int gm = m_base + r;
            uint64_t val = (gm < M)
                ? *reinterpret_cast<const uint64_t*>(&A[static_cast<size_t>(gm) * K + k0 + c4])
                : 0ULL;
            *reinterpret_cast<uint64_t*>(&smem_a[r][c4]) = val;
        }
        // Stage W_packed [TILE_N, 4 uint32s] via 16-byte (uint4) loads
        for (int r = tid; r < TILE_N; r += 256) {
            int gn = n_base + r;
            uint4 wv = (gn < N)
                ? *reinterpret_cast<const uint4*>(&W_packed[static_cast<size_t>(gn) * k_words + (k0 >> 3)])
                : uint4{0U, 0U, 0U, 0U};
            smem_w[r][0] = wv.x;
            smem_w[r][1] = wv.y;
            smem_w[r][2] = wv.z;
            smem_w[r][3] = wv.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < STEP_K; ks += 16) {
            int g_idx = (k0 + ks) / GROUP_SIZE;

            Int2 a_frags[M_SUB];
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                std::memcpy(&a_frags[mi], &smem_a[wave_m + mi * 16 + mn][ks + kg * 4], 8);
            }

            Int2 b_frags[N_SUB];
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                int local_n = wave_n + ni * 16 + mn;
                int gn = n_base + local_n;
                float sc = (gn < N) ? act16_to_f32<IS_BF16>(Scales[static_cast<size_t>(gn) * num_groups + g_idx]) : 0.0f;
                float zp = 8.0f;
                if constexpr (HAS_ZP) {
                    if (gn < N) {
                        uint32_t zw = Zeros_pack[static_cast<size_t>(gn) * zp_words + (g_idx >> 3)];
                        zp = static_cast<float>((zw >> ((g_idx & 7) * 4)) & 0xFU);
                    }
                }
                // ks is 0 or 16; kg is 0..3 -> word_idx = (ks >> 3) + (kg >> 1) in 0..3; half_shift = (kg & 1) * 16
                int word_idx = (ks >> 3) + (kg >> 1);
                int bit_base = (kg & 1) * 16;
                uint32_t pw = smem_w[local_n][word_idx] >> bit_base;
                uint16_t deq4[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float w_val = (static_cast<float>((pw >> (r * 4)) & 0xFU) - zp) * sc;
                    deq4[r] = f32_to_act16<IS_BF16>(w_val);
                }
                std::memcpy(&b_frags[ni], deq4, 8);
            }

            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    if constexpr (IS_BF16) {
                        acc[mi][ni] = __builtin_mxc_mma_16x16x16bf16(b_frags[ni], a_frags[mi], acc[mi][ni]);
                    } else {
                        acc[mi][ni] = __builtin_mxc_mma_16x16x16f16(b_frags[ni], a_frags[mi], acc[mi][ni]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        int gm = m_base + wave_m + mi * 16 + mn;
        if (gm < M) {
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                int gn = n_base + wave_n + ni * 16 + kg * 4;
                if (gn + 3 < N) {
                    if constexpr (SPLIT_K > 1) {
                        float* c_part = static_cast<float*>(C_or_part);
                        size_t base_idx = (static_cast<size_t>(sk_id) * M + gm) * N + gn;
                        c_part[base_idx + 0] = acc[mi][ni][0];
                        c_part[base_idx + 1] = acc[mi][ni][1];
                        c_part[base_idx + 2] = acc[mi][ni][2];
                        c_part[base_idx + 3] = acc[mi][ni][3];
                    } else {
                        uint16_t* c_out = static_cast<uint16_t*>(C_or_part);
                        uint16_t out4[4] = {
                            f32_to_act16<IS_BF16>(acc[mi][ni][0]),
                            f32_to_act16<IS_BF16>(acc[mi][ni][1]),
                            f32_to_act16<IS_BF16>(acc[mi][ni][2]),
                            f32_to_act16<IS_BF16>(acc[mi][ni][3]),
                        };
                        *reinterpret_cast<uint64_t*>(&c_out[static_cast<size_t>(gm) * N + gn]) =
                            *reinterpret_cast<const uint64_t*>(out4);
                    }
                }
            }
        }
    }
}

// ============================================================================
// W08: Multi-Head Latent Attention (MLA) Absorbed-Latent vs Materialized-KV
// Shapes: H_q = 32, d_c = 512, d_r = 64, d_nope = 128, d_v = 128
// ============================================================================
template <int D, int SPLIT_KV>
__global__ __launch_bounds__(128) void w08_split_kv_combine_kernel(
    const float* __restrict__ part_o,   // [SPLIT_KV, total_rows, D]
    const float* __restrict__ lse,      // [SPLIT_KV, total_rows]
    uint16_t* __restrict__ out_o,       // [total_rows, D]
    int total_rows) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= total_rows) return;

    float m_max = -1e38f;
    #pragma unroll
    for (int s = 0; s < SPLIT_KV; ++s) {
        float v = lse[static_cast<size_t>(s) * total_rows + row];
        if (v > m_max) m_max = v;
    }
    float weights[SPLIT_KV];
    float denom = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLIT_KV; ++s) {
        float v = lse[static_cast<size_t>(s) * total_rows + row];
        float w = (m_max > -1e30f && v > -1e30f) ? __expf(v - m_max) : 0.0f;
        weights[s] = w;
        denom += w;
    }
    float inv_denom = 1.0f / fmaxf(denom, 1e-20f);

    for (int d = tid; d < D; d += 128) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < SPLIT_KV; ++s) {
            acc += weights[s] * part_o[(static_cast<size_t>(s) * total_rows + row) * D + d];
        }
        out_o[static_cast<size_t>(row) * D + d] = f32_to_bf16_bits(acc * inv_denom);
    }
}

// W08 Absorbed-Latent Attention Kernel (256 threads = 4 waves):
//   Grid: (B * Sq) * SPLIT_KV. Packs all 32 query heads of 1 (b, q_pos) token into one CTA
//   so compressed C_KV (512) + K_pe (64) are staged ONCE across all 32 query heads!
//   2x2 wave decomposition: wave (w>>1) in {0,1} = heads {0..15, 16..31}; (w&1) in {0,1} = d_c {0..255, 256..511}.
template <bool IS_CAUSAL, int SPLIT_KV>
__global__ __launch_bounds__(256) void w08_mla_absorbed_attn_kernel(
    const uint16_t* __restrict__ q_abs,     // [B*Sq, 32, 512] bf16
    const uint16_t* __restrict__ q_full,    // [B*Sq, 32, 192] bf16 (Q_pe at 128..192)
    const uint16_t* __restrict__ ckv,       // [B, Skv, 512] bf16
    const uint16_t* __restrict__ kpe,       // [B, Skv, 64] bf16
    void* __restrict__ out_or_part,         // uint16_t [B*Sq*32, 512] if SPLIT_KV==1 else float [SPLIT_KV, B*Sq*32, 512]
    float* __restrict__ lse_out,            // [SPLIT_KV, B*Sq*32]
    int B,
    int Sq,
    int Skv,
    float sm_scale) {
    const int pid = blockIdx.x;
    int sk_id = 0;
    int bq = pid;
    if constexpr (SPLIT_KV > 1) {
        sk_id = pid % SPLIT_KV;
        bq = pid / SPLIT_KV;
    }
    const int b = bq / Sq;
    const int q_pos = bq % Sq;
    const int total_rows = B * Sq * 32;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;           // 0..3
    const int lane = tid & 63;
    const int mn = lane & 15;               // head offset 0..15
    const int kg = lane >> 4;               // 0..3

    const int h_grp = wave_id >> 1;         // 0 (heads 0..15) or 1 (heads 16..31)
    const int d_half = wave_id & 1;         // 0 (cols 0..255) or 1 (cols 256..511)
    const int h_idx = h_grp * 16 + mn;
    const int d_base = d_half * 256;

    // Load Q_abs [16 heads, 256 cols] (16 Int2 frags) + Q_pe [16 heads, 64 cols] (4 Int2 frags on d_half==0)
    Int2 q_frags[16];
    const size_t q_abs_row_off = (static_cast<size_t>(bq) * 32 + h_idx) * 512 + d_base;
    #pragma unroll
    for (int di = 0; di < 16; ++di) {
        std::memcpy(&q_frags[di], &q_abs[q_abs_row_off + di * 16 + kg * 4], 8);
    }
    Int2 qpe_frags[4];
    if (d_half == 0) {
        const size_t qpe_off = (static_cast<size_t>(bq) * 32 + h_idx) * 192 + 128;
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            std::memcpy(&qpe_frags[ri], &q_full[qpe_off + ri * 16 + kg * 4], 8);
        }
    }

    __shared__ uint16_t smem_ckv[16][516];
    __shared__ uint16_t smem_kpe[16][68];
    __shared__ float smem_qk_half[2][16][20];

    const int kv_per_split = (Skv + SPLIT_KV - 1) / SPLIT_KV;
    const int k_start = sk_id * kv_per_split;
    int k_end = k_start + kv_per_split;
    if (k_end > Skv) k_end = Skv;
    if constexpr (IS_CAUSAL) {
        int max_kv = (Skv - Sq) + q_pos + 1;
        if (max_kv < k_end) k_end = max_kv;
    }

    float m_i = -1e38f;
    float l_i = 0.0f;
    Float4 acc[16];
    #pragma unroll
    for (int di = 0; di < 16; ++di) {
        acc[di] = Float4{0.f, 0.f, 0.f, 0.f};
    }

    for (int k0 = k_start; k0 < k_end; k0 += 16) {
        // Stage 16 KV tokens of C_KV [16, 512] (2048 x uint64_t = 8 loads/thread) and K_pe [16, 64]
        for (int u = tid; u < (16 * 512) / 4; u += 256) {
            int r = u >> 7;
            int c4 = (u & 127) << 2;
            int gk = k0 + r;
            uint64_t val = (gk < k_end)
                ? *reinterpret_cast<const uint64_t*>(&ckv[(static_cast<size_t>(b) * Skv + gk) * 512 + c4])
                : 0ULL;
            *reinterpret_cast<uint64_t*>(&smem_ckv[r][c4]) = val;
        }
        for (int u = tid; u < (16 * 64) / 4; u += 256) {
            int r = u >> 4;
            int c4 = (u & 15) << 2;
            int gk = k0 + r;
            uint64_t val = (gk < k_end)
                ? *reinterpret_cast<const uint64_t*>(&kpe[(static_cast<size_t>(b) * Skv + gk) * 64 + c4])
                : 0ULL;
            *reinterpret_cast<uint64_t*>(&smem_kpe[r][c4]) = val;
        }
        __syncthreads();

        Float4 qk_part{0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            Int2 c_frag;
            std::memcpy(&c_frag, &smem_ckv[mn][d_base + di * 16 + kg * 4], 8);
            qk_part = __builtin_mxc_mma_16x16x16bf16(c_frag, q_frags[di], qk_part);
        }
        if (d_half == 0) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                Int2 kp_frag;
                std::memcpy(&kp_frag, &smem_kpe[mn][ri * 16 + kg * 4], 8);
                qk_part = __builtin_mxc_mma_16x16x16bf16(kp_frag, qpe_frags[ri], qk_part);
            }
        } else {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                smem_qk_half[h_grp][mn][kg * 4 + v] = qk_part[v];
            }
        }
        __syncthreads();

        if (d_half == 0) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                float tot = (qk_part[v] + smem_qk_half[h_grp][mn][kg * 4 + v]) * sm_scale;
                int gk = k0 + kg * 4 + v;
                smem_qk_half[h_grp][mn][kg * 4 + v] = (gk < k_end) ? tot : -1e38f;
            }
        }
        __syncthreads();

        Float4 scores;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            scores[v] = smem_qk_half[h_grp][mn][kg * 4 + v];
        }

        // Intra-wave row-max across the 4 lanes sharing head `mn` (lane ^ 16, lane ^ 32)
        float local_max = fmaxf(fmaxf(scores[0], scores[1]), fmaxf(scores[2], scores[3]));
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, local_max, 16, 64));
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, local_max, 32, 64));

        float m_new = fmaxf(m_i, local_max);
        float alpha = (m_i > -1e30f) ? __expf(m_i - m_new) : 0.0f;

        float p_f[4];
        uint16_t p_bf[4];
        float local_sum = 0.0f;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            float pv = (scores[v] > -1e30f && m_new > -1e30f) ? __expf(scores[v] - m_new) : 0.0f;
            p_f[v] = pv;
            p_bf[v] = f32_to_bf16_bits(pv);
            local_sum += pv;
        }
        local_sum += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, local_sum, 16, 64);
        local_sum += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, local_sum, 32, 64);
        l_i = l_i * alpha + local_sum;
        m_i = m_new;

        Int2 p_frag;
        std::memcpy(&p_frag, p_bf, 8);

        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            acc[di][0] *= alpha;
            acc[di][1] *= alpha;
            acc[di][2] *= alpha;
            acc[di][3] *= alpha;
            int col_d = d_base + di * 16 + mn;
            uint16_t c_t4[4] = {
                smem_ckv[kg * 4 + 0][col_d],
                smem_ckv[kg * 4 + 1][col_d],
                smem_ckv[kg * 4 + 2][col_d],
                smem_ckv[kg * 4 + 3][col_d],
            };
            Int2 ct_frag;
            std::memcpy(&ct_frag, c_t4, 8);
            acc[di] = __builtin_mxc_mma_16x16x16bf16(ct_frag, p_frag, acc[di]);
        }
        __syncthreads();
    }

    float inv_l = 1.0f / fmaxf(l_i, 1e-20f);
    const size_t row_id = static_cast<size_t>(bq) * 32 + h_idx;

    if constexpr (SPLIT_KV == 1) {
        uint16_t* out_ptr = static_cast<uint16_t*>(out_or_part);
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            uint16_t bf4[4] = {
                f32_to_bf16_bits(acc[di][0] * inv_l),
                f32_to_bf16_bits(acc[di][1] * inv_l),
                f32_to_bf16_bits(acc[di][2] * inv_l),
                f32_to_bf16_bits(acc[di][3] * inv_l),
            };
            *reinterpret_cast<uint64_t*>(&out_ptr[row_id * 512 + d_base + di * 16 + kg * 4]) =
                *reinterpret_cast<const uint64_t*>(bf4);
        }
    } else {
        if (d_half == 0 && kg == 0) {
            float lse_v = (l_i > 0.0f) ? (m_i + logf(fmaxf(l_i, 1e-20f))) : -1e38f;
            lse_out[static_cast<size_t>(sk_id) * total_rows + row_id] = lse_v;
        }
        float* part_ptr = static_cast<float*>(out_or_part);
        size_t p_base = (static_cast<size_t>(sk_id) * total_rows + row_id) * 512 + d_base;
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            int col0 = di * 16 + kg * 4;
            part_ptr[p_base + col0 + 0] = acc[di][0] * inv_l;
            part_ptr[p_base + col0 + 1] = acc[di][1] * inv_l;
            part_ptr[p_base + col0 + 2] = acc[di][2] * inv_l;
            part_ptr[p_base + col0 + 3] = acc[di][3] * inv_l;
        }
    }
}

// W08 Materialized-KV FlashAttention Kernel (256 threads = 4 waves, TILE_M = 64 query rows per (b, h) CTA):
//   Works across ALL Sq in {1, 4, 16, 64, 256, 512, 1024} and SPLIT_KV in {1, 4} using 16x16x16 BF16 MMA!
template <bool IS_CAUSAL, int SPLIT_KV>
__global__ __launch_bounds__(256) void w08_mla_materialized_flash_kernel(
    const uint16_t* __restrict__ q_full,    // [B, Sq, 32, 192] bf16
    const uint16_t* __restrict__ kv_mat,    // [B, Skv, 32, 256] bf16 (K_nope: 0..128, V: 128..256)
    const uint16_t* __restrict__ kpe,       // [B, Skv, 64] bf16
    void* __restrict__ out_or_part,         // uint16_t [B*Sq*32, 128] if SPLIT_KV==1 else float [SPLIT_KV, B*Sq*32, 128]
    float* __restrict__ lse_out,            // [SPLIT_KV, B*Sq*32]
    int B,
    int Sq,
    int Skv,
    float sm_scale) {
    constexpr int TILE_M = 64;
    const int q_tiles = (Sq + TILE_M - 1) / TILE_M;
    const int pid = blockIdx.x;
    int sk_id = 0;
    int task_id = pid;
    if constexpr (SPLIT_KV > 1) {
        sk_id = pid % SPLIT_KV;
        task_id = pid / SPLIT_KV;
    }
    const int pid_m = task_id % q_tiles;
    const int bh = task_id / q_tiles;
    const int b = bh / 32;
    const int h = bh % 32;
    const int total_rows = B * Sq * 32;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;           // 0..3 -> each wave owns 16 query positions!
    const int lane = tid & 63;
    const int mn = lane & 15;
    const int kg = lane >> 4;
    const int q_idx = pid_m * TILE_M + wave_id * 16 + mn;

    // Load Q [16, 192] = 12 x 16x16 fragments per wave
    Int2 q_frags[12];
    if (q_idx < Sq) {
        size_t q_off = ((static_cast<size_t>(b) * Sq + q_idx) * 32 + h) * 192;
        #pragma unroll
        for (int ki = 0; ki < 12; ++ki) {
            std::memcpy(&q_frags[ki], &q_full[q_off + ki * 16 + kg * 4], 8);
        }
    } else {
        #pragma unroll
        for (int ki = 0; ki < 12; ++ki) q_frags[ki] = Int2{0, 0};
    }

    __shared__ uint16_t smem_k[16][196];
    __shared__ uint16_t smem_v[16][132];

    const int kv_per_split = (Skv + SPLIT_KV - 1) / SPLIT_KV;
    const int k_start = sk_id * kv_per_split;
    int k_end = k_start + kv_per_split;
    if (k_end > Skv) k_end = Skv;
    if constexpr (IS_CAUSAL) {
        int max_q_cta = pid_m * TILE_M + TILE_M - 1;
        if (max_q_cta >= Sq) max_q_cta = Sq - 1;
        int max_kv = (Skv - Sq) + max_q_cta + 1;
        if (max_kv < k_end) k_end = max_kv;
    }

    float m_i = -1e38f;
    float l_i = 0.0f;
    Float4 acc[8];
    #pragma unroll
    for (int vi = 0; vi < 8; ++vi) {
        acc[vi] = Float4{0.f, 0.f, 0.f, 0.f};
    }

    for (int k0 = k_start; k0 < k_end; k0 += 16) {
        // Stage 16 KV tokens of K_nope (128) + V (128) from kv_mat, and K_pe (64) from kpe
        for (int u = tid; u < (16 * 128) / 4; u += 256) {
            int r = u >> 5;
            int c4 = (u & 31) << 2;
            int gk = k0 + r;
            uint64_t kn_val = 0ULL;
            uint64_t v_val = 0ULL;
            if (gk < k_end) {
                size_t kv_off = ((static_cast<size_t>(b) * Skv + gk) * 32 + h) * 256;
                kn_val = *reinterpret_cast<const uint64_t*>(&kv_mat[kv_off + c4]);
                v_val = *reinterpret_cast<const uint64_t*>(&kv_mat[kv_off + 128 + c4]);
            }
            *reinterpret_cast<uint64_t*>(&smem_k[r][c4]) = kn_val;
            *reinterpret_cast<uint64_t*>(&smem_v[r][c4]) = v_val;
        }
        for (int u = tid; u < (16 * 64) / 4; u += 256) {
            int r = u >> 4;
            int c4 = (u & 15) << 2;
            int gk = k0 + r;
            uint64_t kp_val = (gk < k_end)
                ? *reinterpret_cast<const uint64_t*>(&kpe[(static_cast<size_t>(b) * Skv + gk) * 64 + c4])
                : 0ULL;
            *reinterpret_cast<uint64_t*>(&smem_k[r][128 + c4]) = kp_val;
        }
        __syncthreads();

        Float4 qk{0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ki = 0; ki < 12; ++ki) {
            Int2 k_frag;
            std::memcpy(&k_frag, &smem_k[mn][ki * 16 + kg * 4], 8);
            qk = __builtin_mxc_mma_16x16x16bf16(k_frag, q_frags[ki], qk);
        }

        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int gk = k0 + kg * 4 + v;
            bool valid = (gk < k_end);
            if constexpr (IS_CAUSAL) {
                valid = valid && (((Skv - Sq) + q_idx) >= gk);
            }
            qk[v] = valid ? (qk[v] * sm_scale) : -1e38f;
        }

        float local_max = fmaxf(fmaxf(qk[0], qk[1]), fmaxf(qk[2], qk[3]));
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, local_max, 16, 64));
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, local_max, 32, 64));

        float m_new = fmaxf(m_i, local_max);
        float alpha = (m_i > -1e30f) ? __expf(m_i - m_new) : 0.0f;

        uint16_t p_bf[4];
        float local_sum = 0.0f;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            float pv = (qk[v] > -1e30f && m_new > -1e30f) ? __expf(qk[v] - m_new) : 0.0f;
            p_bf[v] = f32_to_bf16_bits(pv);
            local_sum += pv;
        }
        local_sum += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, local_sum, 16, 64);
        local_sum += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, local_sum, 32, 64);
        l_i = l_i * alpha + local_sum;
        m_i = m_new;

        Int2 p_frag;
        std::memcpy(&p_frag, p_bf, 8);

        #pragma unroll
        for (int vi = 0; vi < 8; ++vi) {
            acc[vi][0] *= alpha;
            acc[vi][1] *= alpha;
            acc[vi][2] *= alpha;
            acc[vi][3] *= alpha;
            int col_v = vi * 16 + mn;
            uint16_t vt4[4] = {
                smem_v[kg * 4 + 0][col_v],
                smem_v[kg * 4 + 1][col_v],
                smem_v[kg * 4 + 2][col_v],
                smem_v[kg * 4 + 3][col_v],
            };
            Int2 vt_frag;
            std::memcpy(&vt_frag, vt4, 8);
            acc[vi] = __builtin_mxc_mma_16x16x16bf16(vt_frag, p_frag, acc[vi]);
        }
        __syncthreads();
    }

    if (q_idx < Sq) {
        float inv_l = 1.0f / fmaxf(l_i, 1e-20f);
        size_t row_id = (static_cast<size_t>(b) * Sq + q_idx) * 32 + h;
        if constexpr (SPLIT_KV == 1) {
            uint16_t* out_ptr = static_cast<uint16_t*>(out_or_part);
            #pragma unroll
            for (int vi = 0; vi < 8; ++vi) {
                uint16_t bf4[4] = {
                    f32_to_bf16_bits(acc[vi][0] * inv_l),
                    f32_to_bf16_bits(acc[vi][1] * inv_l),
                    f32_to_bf16_bits(acc[vi][2] * inv_l),
                    f32_to_bf16_bits(acc[vi][3] * inv_l),
                };
                *reinterpret_cast<uint64_t*>(&out_ptr[row_id * 128 + vi * 16 + kg * 4]) =
                    *reinterpret_cast<const uint64_t*>(bf4);
            }
        } else {
            if (kg == 0) {
                float lse_v = (l_i > 0.0f) ? (m_i + logf(fmaxf(l_i, 1e-20f))) : -1e38f;
                lse_out[static_cast<size_t>(sk_id) * total_rows + row_id] = lse_v;
            }
            float* part_ptr = static_cast<float*>(out_or_part);
            size_t p_base = (static_cast<size_t>(sk_id) * total_rows + row_id) * 128;
            #pragma unroll
            for (int vi = 0; vi < 8; ++vi) {
                int col0 = vi * 16 + kg * 4;
                part_ptr[p_base + col0 + 0] = acc[vi][0] * inv_l;
                part_ptr[p_base + col0 + 1] = acc[vi][1] * inv_l;
                part_ptr[p_base + col0 + 2] = acc[vi][2] * inv_l;
                part_ptr[p_base + col0 + 3] = acc[vi][3] * inv_l;
            }
        }
    }
}

template <typename KernelFn>
void fill_occ_info(KernelFn fn, int threads, int* out_info) {
    mcFuncAttributes attr{};
    (void)mcFuncGetAttributes(&attr, reinterpret_cast<const void*>(fn));
    int max_blocks = 0;
    (void)mcOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, fn, threads, 0);
    out_info[0] = attr.numRegs;
    out_info[1] = static_cast<int>(attr.sharedSizeBytes);
    out_info[2] = static_cast<int>(attr.localSizeBytes);
    out_info[3] = max_blocks;
}

}  // namespace

// ============================================================================
// Extern "C" Host Dispatch & Occupancy Introspection Interface for Python ctypes
// ============================================================================
extern "C" {

// W07 Decode (q=1): mode 0 = fused, mode 1 = split
int launch_w07_decode(
    int mode, int is_bf16_state, int tile_dv,
    const void* qkv, void* conv_state, const void* conv_w, const void* gate_beta,
    void* s_state, void* conv_scratch, void* out_o,
    int B, int H, uintptr_t stream_raw) {
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_raw);
    const int d_conv = H * 384;
    const int dv_tiles = 128 / tile_dv;
    const int grid_rec = B * H * dv_tiles;

    if (mode == 0) {
        if (!is_bf16_state) {
            if (tile_dv == 16)
                w07_decode_step_kernel<float, 16, true><<<grid_rec, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<uint16_t*>(conv_state),
                    static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                    static_cast<float*>(s_state), static_cast<uint16_t*>(out_o), H);
            else if (tile_dv == 32)
                w07_decode_step_kernel<float, 32, true><<<grid_rec, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<uint16_t*>(conv_state),
                    static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                    static_cast<float*>(s_state), static_cast<uint16_t*>(out_o), H);
            else
                w07_decode_step_kernel<float, 64, true><<<grid_rec, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<uint16_t*>(conv_state),
                    static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                    static_cast<float*>(s_state), static_cast<uint16_t*>(out_o), H);
        } else {
            w07_decode_step_kernel<uint16_t, 32, true><<<grid_rec, 128, 0, stream>>>(
                static_cast<const uint16_t*>(qkv), static_cast<uint16_t*>(conv_state),
                static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                static_cast<uint16_t*>(s_state), static_cast<uint16_t*>(out_o), H);
        }
    } else {
        int conv_ctas = (B * d_conv + 127) / 128;
        if (conv_ctas > 416) conv_ctas = 416;
        w07_conv1d_q1_kernel<<<conv_ctas, 128, 0, stream>>>(
            static_cast<const uint16_t*>(qkv), static_cast<uint16_t*>(conv_state),
            static_cast<const uint16_t*>(conv_w), static_cast<uint16_t*>(conv_scratch), B, d_conv);
        if (tile_dv == 16)
            w07_decode_step_kernel<float, 16, false><<<grid_rec, 128, 0, stream>>>(
                static_cast<const uint16_t*>(conv_scratch), static_cast<uint16_t*>(conv_state),
                static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                static_cast<float*>(s_state), static_cast<uint16_t*>(out_o), H);
        else
            w07_decode_step_kernel<float, 32, false><<<grid_rec, 128, 0, stream>>>(
                static_cast<const uint16_t*>(conv_scratch), static_cast<uint16_t*>(conv_state),
                static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                static_cast<float*>(s_state), static_cast<uint16_t*>(out_o), H);
    }
    return 0;
}

// W07 Speculative MTP (q in {2, 5, 8}): mode 0 = snapshot_commit, mode 1 = recompute_commit
int launch_w07_mtp(
    int mode, int is_bf16_state, int tile_dv,
    const void* qkv, void* conv_state, const void* conv_w, const void* gate_beta,
    void* s_state, void* snap_scratch, void* out_o,
    int B, int H, int q_tokens, int replay_steps, uintptr_t stream_raw) {
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_raw);
    const int dv_tiles = 128 / tile_dv;
    const int grid = B * H * dv_tiles;

    if (mode == 0) {
        if (!is_bf16_state) {
            if (tile_dv == 16) {
                w07_mtp_verify_kernel<float, 16, true><<<grid, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<const uint16_t*>(conv_state),
                    static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                    static_cast<const float*>(s_state), static_cast<float*>(snap_scratch),
                    static_cast<uint16_t*>(out_o), H, q_tokens);
                w07_mtp_snapshot_commit_kernel<float, 16><<<grid, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<uint16_t*>(conv_state),
                    static_cast<const float*>(snap_scratch), static_cast<float*>(s_state),
                    H, q_tokens, replay_steps);
            } else {
                w07_mtp_verify_kernel<float, 32, true><<<grid, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<const uint16_t*>(conv_state),
                    static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                    static_cast<const float*>(s_state), static_cast<float*>(snap_scratch),
                    static_cast<uint16_t*>(out_o), H, q_tokens);
                w07_mtp_snapshot_commit_kernel<float, 32><<<grid, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<uint16_t*>(conv_state),
                    static_cast<const float*>(snap_scratch), static_cast<float*>(s_state),
                    H, q_tokens, replay_steps);
            }
        } else {
            if (tile_dv == 16) {
                w07_mtp_verify_kernel<uint16_t, 16, true><<<grid, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<const uint16_t*>(conv_state),
                    static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                    static_cast<const uint16_t*>(s_state), static_cast<uint16_t*>(snap_scratch),
                    static_cast<uint16_t*>(out_o), H, q_tokens);
                w07_mtp_snapshot_commit_kernel<uint16_t, 16><<<grid, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<uint16_t*>(conv_state),
                    static_cast<const uint16_t*>(snap_scratch), static_cast<uint16_t*>(s_state),
                    H, q_tokens, replay_steps);
            } else {
                w07_mtp_verify_kernel<uint16_t, 32, true><<<grid, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<const uint16_t*>(conv_state),
                    static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                    static_cast<const uint16_t*>(s_state), static_cast<uint16_t*>(snap_scratch),
                    static_cast<uint16_t*>(out_o), H, q_tokens);
                w07_mtp_snapshot_commit_kernel<uint16_t, 32><<<grid, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<uint16_t*>(conv_state),
                    static_cast<const uint16_t*>(snap_scratch), static_cast<uint16_t*>(s_state),
                    H, q_tokens, replay_steps);
            }
        }
    } else {
        if (!is_bf16_state) {
            if (tile_dv == 16) {
                w07_mtp_verify_kernel<float, 16, false><<<grid, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<const uint16_t*>(conv_state),
                    static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                    static_cast<const float*>(s_state), nullptr,
                    static_cast<uint16_t*>(out_o), H, q_tokens);
                w07_mtp_recompute_commit_kernel<float, 16><<<grid, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<uint16_t*>(conv_state),
                    static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                    static_cast<float*>(s_state), H, q_tokens, replay_steps);
            } else {
                w07_mtp_verify_kernel<float, 32, false><<<grid, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<const uint16_t*>(conv_state),
                    static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                    static_cast<const float*>(s_state), nullptr,
                    static_cast<uint16_t*>(out_o), H, q_tokens);
                w07_mtp_recompute_commit_kernel<float, 32><<<grid, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(qkv), static_cast<uint16_t*>(conv_state),
                    static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                    static_cast<float*>(s_state), H, q_tokens, replay_steps);
            }
        } else {
            w07_mtp_verify_kernel<uint16_t, 32, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(qkv), static_cast<const uint16_t*>(conv_state),
                static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                static_cast<const uint16_t*>(s_state), nullptr,
                static_cast<uint16_t*>(out_o), H, q_tokens);
            w07_mtp_recompute_commit_kernel<uint16_t, 32><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(qkv), static_cast<uint16_t*>(conv_state),
                static_cast<const uint16_t*>(conv_w), static_cast<const float*>(gate_beta),
                static_cast<uint16_t*>(s_state), H, q_tokens, replay_steps);
        }
    }
    return 0;
}

// W09 Fused Register-Dequant + BF16 MMA
int launch_w09_fp8_fused(
    int is_e5m2, int gran, int tile_n, int split_k,
    const void* A, const void* B, const void* sa, const void* sb,
    void* partial_scratch, void* C,
    int M, int N, int K, uintptr_t stream_raw) {
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_raw);
    const int tile_m = (M <= 32) ? 32 : 64;
    const int m_tiles = (M + tile_m - 1) / tile_m;
    const int n_tiles = (N + tile_n - 1) / tile_n;
    const int grid0 = m_tiles * n_tiles * split_k;
    void* target0 = (split_k > 1) ? partial_scratch : C;

    #define DISPATCH_W09_FUSED(E5, GR, TM, TN, SK) \
        w09_fp8_fused_mma_kernel<E5, GR, TM, TN, SK><<<grid0, 256, 0, stream>>>( \
            static_cast<const uint8_t*>(A), static_cast<const uint8_t*>(B), \
            static_cast<const float*>(sa), static_cast<const float*>(sb), target0, M, N, K)

    if (!is_e5m2) {
        if (gran == 2) {
            if (tile_m == 32 && tile_n == 64 && split_k == 4) DISPATCH_W09_FUSED(false, 2, 32, 64, 4);
            else if (tile_m == 32 && tile_n == 64 && split_k == 1) DISPATCH_W09_FUSED(false, 2, 32, 64, 1);
            else if (tile_n == 64 && split_k == 1) DISPATCH_W09_FUSED(false, 2, 64, 64, 1);
            else if (tile_n == 64 && split_k == 4) DISPATCH_W09_FUSED(false, 2, 64, 64, 4);
            else if (tile_n == 128 && split_k == 1) DISPATCH_W09_FUSED(false, 2, 64, 128, 1);
            else DISPATCH_W09_FUSED(false, 2, 64, 128, 4);
        } else if (gran == 0) {
            if (tile_n == 128 && split_k == 4) DISPATCH_W09_FUSED(false, 0, 64, 128, 4);
            else if (tile_n == 64 && split_k == 1) DISPATCH_W09_FUSED(false, 0, 64, 64, 1);
            else DISPATCH_W09_FUSED(false, 0, 64, 128, 1);
        } else {
            DISPATCH_W09_FUSED(false, 1, 64, 128, 1);
        }
    } else {
        if (tile_n == 64) DISPATCH_W09_FUSED(true, 1, 64, 64, 1);
        else DISPATCH_W09_FUSED(true, 1, 64, 128, 1);
    }
    #undef DISPATCH_W09_FUSED

    if (split_k == 4) {
        int tot = M * N;
        int merge_ctas = (tot + 255) / 256;
        if (merge_ctas > 832) merge_ctas = 832;
        split_k_merge_kernel<true, 4><<<merge_ctas, 256, 0, stream>>>(
            static_cast<const float*>(partial_scratch), static_cast<uint16_t*>(C), tot);
    }
    return 0;
}

// W09 Materialized FP8 -> BF16 Workspace Dequant (launches 1 dequant kernel per tensor or both)
int launch_w09_fp8_dequant_ws(
    int is_e5m2, int gran,
    const void* A, const void* B, const void* sa, const void* sb,
    void* A_ws, void* B_ws,
    int M, int N, int K, uintptr_t stream_raw) {
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_raw);
    int ctas_a = ((M * K) / 16 + 255) / 256;
    if (ctas_a > 832) ctas_a = 832;
    if (ctas_a < 1) ctas_a = 1;
    int ctas_b = ((N * K) / 16 + 255) / 256;
    if (ctas_b > 832) ctas_b = 832;

    if (!is_e5m2) {
        if (gran == 2) {
            w09_fp8_dequant_ws_kernel<false, 2><<<ctas_a, 256, 0, stream>>>(
                static_cast<const uint8_t*>(A), static_cast<const float*>(sa), static_cast<uint16_t*>(A_ws), M, K);
            w09_fp8_dequant_ws_kernel<false, 3><<<ctas_b, 256, 0, stream>>>(
                static_cast<const uint8_t*>(B), static_cast<const float*>(sb), static_cast<uint16_t*>(B_ws), N, K);
        } else if (gran == 0) {
            w09_fp8_dequant_ws_kernel<false, 0><<<ctas_a, 256, 0, stream>>>(
                static_cast<const uint8_t*>(A), static_cast<const float*>(sa), static_cast<uint16_t*>(A_ws), M, K);
            w09_fp8_dequant_ws_kernel<false, 0><<<ctas_b, 256, 0, stream>>>(
                static_cast<const uint8_t*>(B), static_cast<const float*>(sb), static_cast<uint16_t*>(B_ws), N, K);
        } else {
            w09_fp8_dequant_ws_kernel<false, 1><<<ctas_a, 256, 0, stream>>>(
                static_cast<const uint8_t*>(A), static_cast<const float*>(sa), static_cast<uint16_t*>(A_ws), M, K);
            w09_fp8_dequant_ws_kernel<false, 1><<<ctas_b, 256, 0, stream>>>(
                static_cast<const uint8_t*>(B), static_cast<const float*>(sb), static_cast<uint16_t*>(B_ws), N, K);
        }
    } else {
        w09_fp8_dequant_ws_kernel<true, 1><<<ctas_a, 256, 0, stream>>>(
            static_cast<const uint8_t*>(A), static_cast<const float*>(sa), static_cast<uint16_t*>(A_ws), M, K);
        w09_fp8_dequant_ws_kernel<true, 1><<<ctas_b, 256, 0, stream>>>(
            static_cast<const uint8_t*>(B), static_cast<const float*>(sb), static_cast<uint16_t*>(B_ws), N, K);
    }
    return 0;
}

// W10 Dense FP16 Skinny GEMV (M in {1, 2})
int launch_w10_dense_skinny(
    int split_k, const void* A, const void* B, void* partial_scratch, void* C,
    int M, int N, int K, uintptr_t stream_raw) {
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_raw);
    int n_tiles = (N + 15) / 16;
    int grid0 = n_tiles * split_k;
    void* target0 = (split_k > 1) ? partial_scratch : C;
    if (M == 1) {
        if (split_k == 1)
            w10_dense_fp16_skinny_kernel<1, 1><<<grid0, 128, 0, stream>>>(
                static_cast<const uint16_t*>(A), static_cast<const uint16_t*>(B), target0, N, K);
        else
            w10_dense_fp16_skinny_kernel<1, 4><<<grid0, 128, 0, stream>>>(
                static_cast<const uint16_t*>(A), static_cast<const uint16_t*>(B), target0, N, K);
    } else {
        if (split_k == 1)
            w10_dense_fp16_skinny_kernel<2, 1><<<grid0, 128, 0, stream>>>(
                static_cast<const uint16_t*>(A), static_cast<const uint16_t*>(B), target0, N, K);
        else
            w10_dense_fp16_skinny_kernel<2, 4><<<grid0, 128, 0, stream>>>(
                static_cast<const uint16_t*>(A), static_cast<const uint16_t*>(B), target0, N, K);
    }
    if (split_k == 4) {
        int tot = M * N;
        int merge_ctas = (tot + 255) / 256;
        split_k_merge_kernel<false, 4><<<merge_ctas, 256, 0, stream>>>(
            static_cast<const float*>(partial_scratch), static_cast<uint16_t*>(C), tot);
    }
    return 0;
}

// W10 W4A16 Skinny SIMT VFMA
int launch_w10_w4a16_simt(
    int is_bf16, int group_size, int has_zp, int split_k,
    const void* A, const void* W_packed, const void* Scales, const void* Zeros_pack,
    void* partial_scratch, void* C,
    int M, int N, int K, uintptr_t stream_raw) {
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_raw);
    int n_tiles = (N + 31) / 32;
    int grid0 = n_tiles * split_k;
    void* target0 = (split_k > 1) ? partial_scratch : C;

    #define CALL_SIMT(BF, MM, GS, ZP, SK) \
        w10_w4a16_simt_kernel<BF, MM, GS, ZP, SK><<<grid0, 128, 0, stream>>>( \
            static_cast<const uint16_t*>(A), static_cast<const uint32_t*>(W_packed), \
            static_cast<const uint16_t*>(Scales), static_cast<const uint32_t*>(Zeros_pack), \
            target0, M, N, K)

    if (!is_bf16) {
        if (M == 1) {
            if (!has_zp) {
                if (group_size == 128) {
                    if (split_k == 4) CALL_SIMT(false, 1, 128, false, 4);
                    else CALL_SIMT(false, 1, 128, false, 1);
                } else if (group_size == 32) {
                    if (split_k == 4) CALL_SIMT(false, 1, 32, false, 4);
                    else CALL_SIMT(false, 1, 32, false, 1);
                } else {
                    if (split_k == 4) CALL_SIMT(false, 1, 16, false, 4);
                    else CALL_SIMT(false, 1, 16, false, 1);
                }
            } else {
                if (split_k == 4) CALL_SIMT(false, 1, 32, true, 4);
                else CALL_SIMT(false, 1, 32, true, 1);
            }
        } else {
            if (split_k == 1) CALL_SIMT(false, 2, 128, false, 1);
            else CALL_SIMT(false, 2, 128, false, 4);
        }
    } else {
        if (split_k == 4) CALL_SIMT(true, 16, 128, false, 4);
        else CALL_SIMT(true, 16, 128, false, 1);
    }
    #undef CALL_SIMT

    if (split_k == 4) {
        int tot = M * N;
        int merge_ctas = (tot + 255) / 256;
        if (merge_ctas > 832) merge_ctas = 832;
        if (is_bf16)
            split_k_merge_kernel<true, 4><<<merge_ctas, 256, 0, stream>>>(
                static_cast<const float*>(partial_scratch), static_cast<uint16_t*>(C), tot);
        else
            split_k_merge_kernel<false, 4><<<merge_ctas, 256, 0, stream>>>(
                static_cast<const float*>(partial_scratch), static_cast<uint16_t*>(C), tot);
    }
    return 0;
}

// W10 W4A16 Staged MMA (TILE_M in {32, 64}, TILE_N in {64, 128}, SPLIT_K in {1, 4})
int launch_w10_w4a16_mma(
    int is_bf16, int group_size, int has_zp, int is_wide, int split_k,
    const void* A, const void* W_packed, const void* Scales, const void* Zeros_pack,
    void* partial_scratch, void* C,
    int M, int N, int K, uintptr_t stream_raw) {
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_raw);
    const int tile_m = (is_wide && M >= 64) ? 64 : 32;
    const int tile_n = is_wide ? 128 : 64;
    const int m_tiles = (M + tile_m - 1) / tile_m;
    const int n_tiles = (N + tile_n - 1) / tile_n;
    const int grid0 = m_tiles * n_tiles * split_k;
    void* target0 = (split_k > 1) ? partial_scratch : C;

    #define CALL_W4_MMA(BF, GS, ZP, TM, TN, SK) \
        w10_w4a16_staged_mma_kernel<BF, GS, ZP, TM, TN, SK><<<grid0, 256, 0, stream>>>( \
            static_cast<const uint16_t*>(A), static_cast<const uint32_t*>(W_packed), \
            static_cast<const uint16_t*>(Scales), static_cast<const uint32_t*>(Zeros_pack), \
            target0, M, N, K)

    if (is_bf16) {
        if (tile_n == 128 && split_k == 4) CALL_W4_MMA(true, 128, false, 32, 128, 4);
        else if (tile_n == 128 && split_k == 1) CALL_W4_MMA(true, 128, false, 32, 128, 1);
        else if (tile_n == 64 && split_k == 1) CALL_W4_MMA(true, 128, false, 32, 64, 1);
        else CALL_W4_MMA(true, 128, false, 32, 64, 4);
    } else {
        if (tile_m == 64 && tile_n == 128 && split_k == 1) CALL_W4_MMA(false, 128, false, 64, 128, 1);
        else if (tile_m == 64 && tile_n == 128 && split_k == 4) CALL_W4_MMA(false, 128, false, 64, 128, 4);
        else if (tile_m == 32 && tile_n == 64 && split_k == 1) CALL_W4_MMA(false, 128, false, 32, 64, 1);
        else CALL_W4_MMA(false, 128, false, 32, 128, 1);
    }
    #undef CALL_W4_MMA

    if (split_k == 4) {
        int tot = M * N;
        int merge_ctas = (tot + 255) / 256;
        if (merge_ctas > 832) merge_ctas = 832;
        if (is_bf16)
            split_k_merge_kernel<true, 4><<<merge_ctas, 256, 0, stream>>>(
                static_cast<const float*>(partial_scratch), static_cast<uint16_t*>(C), tot);
        else
            split_k_merge_kernel<false, 4><<<merge_ctas, 256, 0, stream>>>(
                static_cast<const float*>(partial_scratch), static_cast<uint16_t*>(C), tot);
    }
    return 0;
}

// W06 GDN Chunkwise WY Prefill: hbm_state=0 (2-kernel on-chip state) vs hbm_state=1 (3-kernel HBM state materialized)
int launch_w06_prefill(
    int chunk_c, int hbm_state, int is_bf16_state,
    const void* qkv, const void* gb, void* s_state,
    void* wy_w, void* wy_u, void* gamma_buf, void* s_hist, void* vnew_hist, void* out_o,
    int B, int H, int S, uintptr_t stream_raw) {
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_raw);
    const int bh = B * H;
    const int num_chunks = S / chunk_c;
    const int grid_wy = bh * num_chunks;
    const int grid_rec = bh * 4;
    const int grid_out = bh * num_chunks * 4;

    #define RUN_W06_C(CC) \
        do { \
            w06_gdn_wy_chunk_kernel<CC><<<grid_wy, 256, 0, stream>>>( \
                static_cast<const uint16_t*>(qkv), static_cast<const float*>(gb), \
                static_cast<uint16_t*>(wy_w), static_cast<uint16_t*>(wy_u), \
                static_cast<float*>(gamma_buf), S, num_chunks); \
            if (!hbm_state) { \
                if (!is_bf16_state) \
                    w06_gdn_recurrence_kernel<float, CC, false><<<grid_rec, 256, 0, stream>>>( \
                        static_cast<const uint16_t*>(qkv), static_cast<const uint16_t*>(wy_w), \
                        static_cast<const uint16_t*>(wy_u), static_cast<const float*>(gamma_buf), \
                        static_cast<float*>(s_state), nullptr, nullptr, \
                        static_cast<uint16_t*>(out_o), S, num_chunks); \
                else \
                    w06_gdn_recurrence_kernel<uint16_t, CC, false><<<grid_rec, 256, 0, stream>>>( \
                        static_cast<const uint16_t*>(qkv), static_cast<const uint16_t*>(wy_w), \
                        static_cast<const uint16_t*>(wy_u), static_cast<const float*>(gamma_buf), \
                        static_cast<uint16_t*>(s_state), nullptr, nullptr, \
                        static_cast<uint16_t*>(out_o), S, num_chunks); \
            } else { \
                if (!is_bf16_state) \
                    w06_gdn_recurrence_kernel<float, CC, true><<<grid_rec, 256, 0, stream>>>( \
                        static_cast<const uint16_t*>(qkv), static_cast<const uint16_t*>(wy_w), \
                        static_cast<const uint16_t*>(wy_u), static_cast<const float*>(gamma_buf), \
                        static_cast<float*>(s_state), static_cast<uint16_t*>(s_hist), \
                        static_cast<uint16_t*>(vnew_hist), nullptr, S, num_chunks); \
                else \
                    w06_gdn_recurrence_kernel<uint16_t, CC, true><<<grid_rec, 256, 0, stream>>>( \
                        static_cast<const uint16_t*>(qkv), static_cast<const uint16_t*>(wy_w), \
                        static_cast<const uint16_t*>(wy_u), static_cast<const float*>(gamma_buf), \
                        static_cast<uint16_t*>(s_state), static_cast<uint16_t*>(s_hist), \
                        static_cast<uint16_t*>(vnew_hist), nullptr, S, num_chunks); \
                w06_gdn_parallel_out_kernel<CC><<<grid_out, 256, 0, stream>>>( \
                    static_cast<const uint16_t*>(qkv), static_cast<const float*>(gamma_buf), \
                    static_cast<const uint16_t*>(s_hist), static_cast<const uint16_t*>(vnew_hist), \
                    static_cast<uint16_t*>(out_o), S, num_chunks); \
            } \
        } while (0)

    if (chunk_c == 16) RUN_W06_C(16);
    else if (chunk_c == 32) RUN_W06_C(32);
    else if (chunk_c == 64) RUN_W06_C(64);
    else RUN_W06_C(128);
    #undef RUN_W06_C
    return 0;
}

// W08 Absorbed-Latent Attention + Optional Split-KV Combine
int launch_w08_absorbed_attn(
    int is_causal, int split_kv,
    const void* q_abs, const void* q_full, const void* ckv, const void* kpe,
    void* part_lat, void* lse_lat, void* o_lat,
    int B, int Sq, int Skv, uintptr_t stream_raw) {
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_raw);
    const float sm_scale = 1.0f / std::sqrt(192.0f);
    const int grid = (B * Sq) * split_kv;
    const int total_rows = B * Sq * 32;
    void* target = (split_kv > 1) ? part_lat : o_lat;

    if (is_causal) {
        if (split_kv == 1)
            w08_mla_absorbed_attn_kernel<true, 1><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(q_abs), static_cast<const uint16_t*>(q_full),
                static_cast<const uint16_t*>(ckv), static_cast<const uint16_t*>(kpe),
                target, static_cast<float*>(lse_lat), B, Sq, Skv, sm_scale);
        else if (split_kv == 4)
            w08_mla_absorbed_attn_kernel<true, 4><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(q_abs), static_cast<const uint16_t*>(q_full),
                static_cast<const uint16_t*>(ckv), static_cast<const uint16_t*>(kpe),
                target, static_cast<float*>(lse_lat), B, Sq, Skv, sm_scale);
        else
            w08_mla_absorbed_attn_kernel<true, 8><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(q_abs), static_cast<const uint16_t*>(q_full),
                static_cast<const uint16_t*>(ckv), static_cast<const uint16_t*>(kpe),
                target, static_cast<float*>(lse_lat), B, Sq, Skv, sm_scale);
    } else {
        if (split_kv == 1)
            w08_mla_absorbed_attn_kernel<false, 1><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(q_abs), static_cast<const uint16_t*>(q_full),
                static_cast<const uint16_t*>(ckv), static_cast<const uint16_t*>(kpe),
                target, static_cast<float*>(lse_lat), B, Sq, Skv, sm_scale);
        else if (split_kv == 4)
            w08_mla_absorbed_attn_kernel<false, 4><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(q_abs), static_cast<const uint16_t*>(q_full),
                static_cast<const uint16_t*>(ckv), static_cast<const uint16_t*>(kpe),
                target, static_cast<float*>(lse_lat), B, Sq, Skv, sm_scale);
        else
            w08_mla_absorbed_attn_kernel<false, 8><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(q_abs), static_cast<const uint16_t*>(q_full),
                static_cast<const uint16_t*>(ckv), static_cast<const uint16_t*>(kpe),
                target, static_cast<float*>(lse_lat), B, Sq, Skv, sm_scale);
    }

    if (split_kv == 4) {
        w08_split_kv_combine_kernel<512, 4><<<total_rows, 128, 0, stream>>>(
            static_cast<const float*>(part_lat), static_cast<const float*>(lse_lat),
            static_cast<uint16_t*>(o_lat), total_rows);
    } else if (split_kv == 8) {
        w08_split_kv_combine_kernel<512, 8><<<total_rows, 128, 0, stream>>>(
            static_cast<const float*>(part_lat), static_cast<const float*>(lse_lat),
            static_cast<uint16_t*>(o_lat), total_rows);
    }
    return 0;
}

// W08 Materialized-KV FlashAttention + Optional Split-KV Combine
int launch_w08_materialized_flash(
    int is_causal, int split_kv,
    const void* q_full, const void* kv_mat, const void* kpe,
    void* part_mat, void* lse_mat, void* out_o,
    int B, int Sq, int Skv, uintptr_t stream_raw) {
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_raw);
    const float sm_scale = 1.0f / std::sqrt(192.0f);
    const int q_tiles = (Sq + 63) / 64;
    const int grid = (B * 32 * q_tiles) * split_kv;
    const int total_rows = B * Sq * 32;
    void* target = (split_kv > 1) ? part_mat : out_o;

    if (is_causal) {
        if (split_kv == 1)
            w08_mla_materialized_flash_kernel<true, 1><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(q_full), static_cast<const uint16_t*>(kv_mat),
                static_cast<const uint16_t*>(kpe), target, static_cast<float*>(lse_mat),
                B, Sq, Skv, sm_scale);
        else
            w08_mla_materialized_flash_kernel<true, 4><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(q_full), static_cast<const uint16_t*>(kv_mat),
                static_cast<const uint16_t*>(kpe), target, static_cast<float*>(lse_mat),
                B, Sq, Skv, sm_scale);
    } else {
        if (split_kv == 1)
            w08_mla_materialized_flash_kernel<false, 1><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(q_full), static_cast<const uint16_t*>(kv_mat),
                static_cast<const uint16_t*>(kpe), target, static_cast<float*>(lse_mat),
                B, Sq, Skv, sm_scale);
        else
            w08_mla_materialized_flash_kernel<false, 4><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(q_full), static_cast<const uint16_t*>(kv_mat),
                static_cast<const uint16_t*>(kpe), target, static_cast<float*>(lse_mat),
                B, Sq, Skv, sm_scale);
    }

    if (split_kv == 4) {
        w08_split_kv_combine_kernel<128, 4><<<total_rows, 128, 0, stream>>>(
            static_cast<const float*>(part_mat), static_cast<const float*>(lse_mat),
            static_cast<uint16_t*>(out_o), total_rows);
    }
    return 0;
}

// Query runtime occupancy API attributes for representative compiled kernels
// Writes 16 x 4 ints: [numRegs, sharedBytes, localBytes, maxActiveBlocksPerCU]
int query_w06_w10_occupancy_api(int* out_table) {
    fill_occ_info(w06_gdn_wy_chunk_kernel<64>, 256, &out_table[0 * 4]);
    fill_occ_info(w06_gdn_recurrence_kernel<float, 64, false>, 256, &out_table[1 * 4]);
    fill_occ_info(w06_gdn_recurrence_kernel<float, 64, true>, 256, &out_table[2 * 4]);
    fill_occ_info(w06_gdn_parallel_out_kernel<64>, 256, &out_table[3 * 4]);
    fill_occ_info(w07_decode_step_kernel<float, 32, true>, 128, &out_table[4 * 4]);
    fill_occ_info(w07_decode_step_kernel<float, 64, true>, 128, &out_table[5 * 4]);
    fill_occ_info(w07_mtp_verify_kernel<float, 32, true>, 256, &out_table[6 * 4]);
    fill_occ_info(w07_mtp_snapshot_commit_kernel<float, 32>, 256, &out_table[7 * 4]);
    fill_occ_info(w07_mtp_recompute_commit_kernel<float, 32>, 256, &out_table[8 * 4]);
    fill_occ_info(w08_mla_absorbed_attn_kernel<false, 8>, 256, &out_table[9 * 4]);
    fill_occ_info(w08_mla_materialized_flash_kernel<false, 1>, 256, &out_table[10 * 4]);
    fill_occ_info(w09_fp8_fused_mma_kernel<false, 2, 64, 64, 1>, 256, &out_table[11 * 4]);
    fill_occ_info(w09_fp8_fused_mma_kernel<false, 2, 64, 128, 1>, 256, &out_table[12 * 4]);
    fill_occ_info(w09_fp8_dequant_ws_kernel<false, 2>, 256, &out_table[13 * 4]);
    fill_occ_info(w10_w4a16_simt_kernel<false, 1, 128, false, 4>, 128, &out_table[14 * 4]);
    fill_occ_info(w10_w4a16_staged_mma_kernel<false, 128, false, 64, 128, 1>, 256, &out_table[15 * 4]);
    return 16;
}

}  // extern "C"
