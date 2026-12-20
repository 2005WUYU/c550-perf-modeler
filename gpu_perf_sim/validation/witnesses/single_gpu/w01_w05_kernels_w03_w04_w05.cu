// Phase 3 Wave 3C-1 — Live Single-GPU Prospective Witnesses W03, W04, W05 (MACA C++17 / xcore1000)
// Implements:
//   - W03: Paged GQA Decode (static split_kv in {1, 2, 4, 8} & dynamic page-chunk work-stealing
//          chunk in {4, 8}, page_size in {16, 32}) + LSE Combine + Standard GQA FlashAttention-2
//          (tq=64, tkv=64, split_kv in {1, 4}, packed query heads, causal & non-causal).
//   - W04: Matched-byte Fixed-Schedule Independent Gather (Q=4) vs Serial Sattolo Pointer Chase
//          (Q=1) across 32 KiB L1, 2 MiB L2, and 64 MiB HBM + Fused Weighted Gather-LayerNorm
//          + Fused RMSNorm with 16 KiB Gamma L2 broadcast reuse.
//   - W05: Active-only Grouped MoE Tiled 2-stage Async-BSM MMA GEMM & Skinny SIMT GEMV
//          (0 CTAs launched for empty experts!) + Fused MoE Top-K SwiGLU Combine (serial & 2D shuffle).

#include <mc_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define W35_CHECK(expr)                                                                         \
    do {                                                                                        \
        mcError_t rc__ = (expr);                                                                \
        if (rc__ != mcSuccess) {                                                                \
            std::fprintf(stderr, "MACA error at %s:%d (%s): %s (%d)\n", __FILE__, __LINE__,     \
                         #expr, mcGetErrorString(rc__), static_cast<int>(rc__));                \
            return -1;                                                                          \
        }                                                                                       \
    } while (0)

namespace w35 {

using Int2 = int __attribute__((ext_vector_type(2)));
using Vec128 = int __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));

// Force 64-bit integer pointer arithmetic to prevent mxcc 32-bit `mad_i32` GEP truncation.
template <typename T>
__device__ __forceinline__ const T* gptr(const T* base, std::size_t elem_idx) {
    return base + elem_idx;
}

template <typename T>
__device__ __forceinline__ T* gptr_mut(T* base, std::size_t elem_idx) {
    return base + elem_idx;
}

__device__ __forceinline__ int lane_id() {
    return static_cast<int>(__builtin_mxc_mbcnt_hi(-1, __builtin_mxc_mbcnt_lo(-1, 0)));
}

__device__ __forceinline__ float bf16_to_f32(std::uint16_t bits) {
    return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_rne(float f) {
    std::uint32_t x = __float_as_uint(f);
    if ((x & 0x7FFFFFFFU) > 0x7F800000U) {
        return 0x7FC0U;
    }
    std::uint32_t lsb = (x >> 16) & 1U;
    x += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(x >> 16);
}

__device__ __forceinline__ Int2 pack4_bf16_rne(float f0, float f1, float f2, float f3) {
    std::uint32_t lo = static_cast<std::uint32_t>(f32_to_bf16_rne(f0)) |
                       (static_cast<std::uint32_t>(f32_to_bf16_rne(f1)) << 16);
    std::uint32_t hi = static_cast<std::uint32_t>(f32_to_bf16_rne(f2)) |
                       (static_cast<std::uint32_t>(f32_to_bf16_rne(f3)) << 16);
    return Int2{static_cast<int>(lo), static_cast<int>(hi)};
}

template <typename DstT, typename SrcT>
__device__ __forceinline__ void ldg_b128_bsm_pred_async(DstT* smem_dst, const SrcT* gmem_src, bool pred) {
    __builtin_mxc_ldg_b128_bsm_predicator(
        reinterpret_cast<Vec128*>(smem_dst),
        reinterpret_cast<Vec128*>(const_cast<SrcT*>(gmem_src)),
        0, true, true, false, true, pred, 1, MACA_ICMP_EQ);
}

template <int MaxInFlight = 0>
__device__ __forceinline__ void wait_gvmcnt() {
    __builtin_mxc_arrive(64 + MaxInFlight);
}

template <int MaxInFlight = 0>
__device__ __forceinline__ void wait_bsmcnt() {
    __builtin_mxc_arrive_bsmcnt(MaxInFlight);
}

struct KernelDiag {
    int block_threads;
    int grid_ctas;
    int num_regs;
    std::size_t static_shared_bytes;
    std::size_t dynamic_shared_bytes;
    std::size_t local_bytes;
    int occupancy_blocks_per_cu;
    int kernel_launches;
};

template <typename KernelFn>
inline int resolve_diag_and_smem(KernelFn fn, int block_threads, int grid_ctas,
                                 int residency_lim, int kernel_launches,
                                 KernelDiag& out_diag) {
    mcFuncAttributes attr{};
    W35_CHECK(mcFuncGetAttributes(&attr, reinterpret_cast<const void*>(fn)));
    int max_occ = 0;
    W35_CHECK(mcOccupancyMaxActiveBlocksPerMultiprocessor(&max_occ, fn, block_threads, 0));

    std::size_t dyn_smem = 0;
    int final_occ = max_occ;
    if (residency_lim > 0 && residency_lim < max_occ) {
        mcDeviceProp_t prop{};
        W35_CHECK(mcGetDeviceProperties(&prop, 0));
        const std::size_t cu_smem = (prop.sharedMemPerMultiprocessor > 0) ? prop.sharedMemPerMultiprocessor : 65536ULL;
        const std::size_t blk_max = (prop.sharedMemPerBlock > 0) ? prop.sharedMemPerBlock : 65536ULL;

        bool matched = false;
        for (std::size_t sm = 512ULL; sm <= blk_max; sm += 512ULL) {
            int api_occ = 0;
            W35_CHECK(mcOccupancyMaxActiveBlocksPerMultiprocessor(&api_occ, fn, block_threads, sm));
            std::size_t tot = ((attr.sharedSizeBytes + sm + 511ULL) / 512ULL) * 512ULL;
            int phys_occ = (tot > 0) ? std::min(max_occ, static_cast<int>(cu_smem / tot)) : max_occ;
            if (api_occ == residency_lim && phys_occ == residency_lim) {
                dyn_smem = sm;
                final_occ = api_occ;
                matched = true;
                break;
            }
        }
        if (!matched) {
            for (std::size_t sm = 512ULL; sm <= blk_max; sm += 512ULL) {
                int api_occ = 0;
                W35_CHECK(mcOccupancyMaxActiveBlocksPerMultiprocessor(&api_occ, fn, block_threads, sm));
                if (api_occ <= residency_lim && api_occ > 0) {
                    dyn_smem = sm;
                    final_occ = api_occ;
                    break;
                }
            }
        }
    }

    out_diag.block_threads = block_threads;
    out_diag.grid_ctas = grid_ctas;
    out_diag.num_regs = attr.numRegs;
    out_diag.static_shared_bytes = attr.sharedSizeBytes;
    out_diag.dynamic_shared_bytes = dyn_smem;
    out_diag.local_bytes = attr.localSizeBytes;
    out_diag.occupancy_blocks_per_cu = final_occ;
    out_diag.kernel_launches = kernel_launches;
    return 0;
}

// ============================================================================
// W03: Split-KV LSE Combine Kernel (shared by Paged GQA & Standard GQA Flash)
//   scratch_ml: float2[total_rows, max_splits] storing (m_s, l_s)
//   scratch_o : float [total_rows, max_splits, 128] storing normalized partial O_s
//   For paged attention, `seq_lens_kv` (non-null) computes exact active splits per request;
//   for standard GQA (`seq_lens_kv == nullptr`), uses uniform `fixed_splits`.
// ============================================================================

__global__ __launch_bounds__(128) void w03_split_kv_combine_kernel(
    const float2* __restrict__ scratch_ml,
    const float* __restrict__ scratch_o,
    const int* __restrict__ seq_lens_kv,
    std::uint16_t* __restrict__ O,
    int total_rows,
    int num_q_heads,
    int page_size,
    int split_mode,   // 0 = static_skv, 1 = dynamic_chunk
    int split_param,  // S or pages_per_chunk
    int max_splits) {
    // 128 threads = 2 waves; each wave combines 1 row (128 dims = 32 lanes * 4 floats)
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 6;
    const int lane = lane_id();
    const int row = static_cast<int>(blockIdx.x) * 2 + wave_id;
    if (row >= total_rows || lane >= 32) return;

    int active_splits = split_param;
    if (seq_lens_kv != nullptr) {
        const int req = row / num_q_heads;
        const int seq_len = seq_lens_kv[req];
        const int pages = (seq_len + page_size - 1) / page_size;
        const int eff_pages = (pages > 0) ? pages : 1;
        if (split_mode == 0) {
            active_splits = (split_param < eff_pages) ? split_param : eff_pages;
        } else {
            active_splits = (eff_pages + split_param - 1) / split_param;
        }
    }

    const float2* row_ml = scratch_ml + static_cast<std::size_t>(row) * max_splits;
    float m_max = -1e30f;
    for (int s = 0; s < active_splits; ++s) {
        float2 ml = row_ml[s];
        if (ml.y > 0.0f) {
            m_max = fmaxf(m_max, ml.x);
        }
    }

    float l_sum = 0.0f;
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int d_col = lane * 4;
    for (int s = 0; s < active_splits; ++s) {
        float2 ml = row_ml[s];
        if (ml.y > 0.0f) {
            float w = ml.y * expf(ml.x - m_max);
            l_sum += w;
            float4 po = *reinterpret_cast<const float4*>(
                gptr(scratch_o, (static_cast<std::size_t>(row) * static_cast<std::size_t>(max_splits) + static_cast<std::size_t>(s)) * 128ULL + static_cast<std::size_t>(d_col)));
            o_acc.x += w * po.x;
            o_acc.y += w * po.y;
            o_acc.z += w * po.z;
            o_acc.w += w * po.w;
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    Int2 packed = pack4_bf16_rne(o_acc.x * inv_l, o_acc.y * inv_l,
                                 o_acc.z * inv_l, o_acc.w * inv_l);
    *reinterpret_cast<Int2*>(gptr_mut(O, static_cast<std::size_t>(row) * 128ULL + static_cast<std::size_t>(d_col))) = packed;
}

// ============================================================================
// W03 Part A: Paged GQA Decode Kernel (B=8, Hq=32, Hkv=4, D=128, group_ratio=8)
//   PAGE_SIZE in {16, 32}
//   split_mode == 0: static per-request split_kv = split_param
//   split_mode == 1: dynamic page-chunk work-stealing (pages_per_chunk = split_param)
// ============================================================================

template <int PAGE_SIZE>
__global__ __launch_bounds__(256) void w03_paged_gqa_decode_kernel(
    const std::uint16_t* __restrict__ Q,          // [B, Hq, 1, 128]
    const std::uint16_t* __restrict__ K_pool,     // [num_phys, PAGE_SIZE, Hkv, 128]
    const std::uint16_t* __restrict__ V_pool,     // [num_phys, PAGE_SIZE, Hkv, 128]
    const int* __restrict__ BlockTable,           // [B, max_blk]
    const int* __restrict__ seq_lens_kv,          // [B]
    std::uint16_t* __restrict__ O,                // [B, Hq, 1, 128]
    float2* __restrict__ scratch_ml,              // [B*Hq, max_splits]
    float* __restrict__ scratch_o,                // [B*Hq, max_splits, 128]
    int B,
    int Hq,
    int Hkv,
    int max_blk,
    int split_mode,
    int split_param,
    int max_splits,
    int use_combine_scratch) {
    constexpr int NT = PAGE_SIZE / 16;   // 1 for p=16, 2 for p=32
    constexpr int VT_STRIDE = 36;        // multiple of 4 uint16_t (8B) + 4 padding for 0 bank conflicts

    __shared__ __align__(16) std::uint16_t s_Q[16][136];
    __shared__ __align__(16) std::uint16_t s_K[PAGE_SIZE][136];
    __shared__ __align__(16) std::uint16_t s_VT[128][VT_STRIDE];
    __shared__ float s_qk_part[4][16][32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 6;
    const int lane = lane_id();
    const int mn = lane & 15;
    const int kg = lane >> 4;  // 0..3
    const int group_ratio = Hq / Hkv;  // 8

    // Dynamically decode blockIdx.x -> (req, kv_h, split_slot, page_start, page_end) from seq_lens_kv
    const int task = static_cast<int>(blockIdx.x);
    const int kv_h = task % Hkv;
    int rem_chunk = task / Hkv;

    int req = -1;
    int split_slot = 0;
    int page_start = 0;
    int page_end = 0;
    int req_seq_len = 0;

    for (int r = 0; r < B; ++r) {
        const int sl = seq_lens_kv[r];
        const int pages = (sl + PAGE_SIZE - 1) / PAGE_SIZE;
        const int eff_p = (pages > 0) ? pages : 1;
        int r_splits = 1;
        if (split_mode == 0) {
            r_splits = (split_param < eff_p) ? split_param : eff_p;
        } else {
            r_splits = (eff_p + split_param - 1) / split_param;
        }
        if (rem_chunk < r_splits) {
            req = r;
            split_slot = rem_chunk;
            req_seq_len = sl;
            if (split_mode == 0) {
                int p_per_s = (pages + r_splits - 1) / r_splits;
                page_start = split_slot * p_per_s;
                page_end = page_start + p_per_s;
                if (page_end > pages) page_end = pages;
            } else {
                page_start = split_slot * split_param;
                page_end = page_start + split_param;
                if (page_end > pages) page_end = pages;
            }
            break;
        }
        rem_chunk -= r_splits;
    }
    if (req < 0) return;

    // Load Q[req, kv_h * 8 + 0..7, 0, 0..127] into s_Q[0..7][0..127] (rows 8..15 zeroed)
    for (int idx = tid; idx < 16 * 16; idx += 256) {
        const int qr = idx >> 4;
        const int cv = idx & 15;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (qr < group_ratio) {
            const int q_head = kv_h * group_ratio + qr;
            qv = *reinterpret_cast<const uint4*>(
                gptr(Q, (static_cast<std::size_t>(req) * static_cast<std::size_t>(Hq) + static_cast<std::size_t>(q_head)) * 128ULL + static_cast<std::size_t>(cv * 8)));
        }
        *reinterpret_cast<uint4*>(&s_Q[qr][cv * 8]) = qv;
    }
    __syncthreads();

    // Preload each wave's Q slice: warp_id covers K_dim [warp_id*32 .. warp_id*32 + 31] (2 tiles of 16)
    Int2 q_frag[2];
    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        q_frag[ki] = *reinterpret_cast<const Int2*>(&s_Q[mn][warp_id * 32 + ki * 16 + kg * 4]);
    }

    const float sm_scale = 0.08838834764831845f;  // 1 / sqrt(128)
    float m_prev = -1e30f;
    float l_prev = 0.0f;
    Float4 acc_o[2];
    acc_o[0] = Float4{0.0f, 0.0f, 0.0f, 0.0f};
    acc_o[1] = Float4{0.0f, 0.0f, 0.0f, 0.0f};

    const int t_po_base = tid >> 4;  // 0..15
    const int t_cv = tid & 15;       // 0..15 -> c = t_cv * 8 .. t_cv * 8 + 7

    #pragma unroll 1
    for (int lp = page_start; lp < page_end; ++lp) {
        const int phys_blk = BlockTable[req * max_blk + lp];

        // Coalesced 16B load of K_page and V_page (with V transposed into s_VT[128][VT_STRIDE])
        #pragma unroll
        for (int pass = 0; pass < NT; ++pass) {
            const int po = pass * 16 + t_po_base;
            const std::size_t kv_off =
                ((static_cast<std::size_t>(phys_blk) * PAGE_SIZE + static_cast<std::size_t>(po)) * static_cast<std::size_t>(Hkv) + static_cast<std::size_t>(kv_h)) * 128ULL + static_cast<std::size_t>(t_cv * 8);
            uint4 kv = *reinterpret_cast<const uint4*>(gptr(K_pool, kv_off));
            uint4 vv = *reinterpret_cast<const uint4*>(gptr(V_pool, kv_off));
            *reinterpret_cast<uint4*>(&s_K[po][t_cv * 8]) = kv;
            const std::uint16_t* vp = reinterpret_cast<const std::uint16_t*>(&vv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_VT[t_cv * 8 + j][po] = vp[j];
            }
        }
        __syncthreads();

        // 1. QK^T across all 4 waves (each wave computes 32 dims of D=128)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            Float4 qk_acc{0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                Int2 k_frag = *reinterpret_cast<const Int2*>(
                    &s_K[nt * 16 + mn][warp_id * 32 + ki * 16 + kg * 4]);
                qk_acc = __builtin_mxc_mma_16x16x16bf16(k_frag, q_frag[ki], qk_acc);
            }
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                s_qk_part[warp_id][mn][nt * 16 + kg * 4 + v] = qk_acc[v];
            }
        }
        __syncthreads();

        // 2. Online Softmax replicated across the 4 waves (2 shuffles, 0 extra barriers!)
        float scores[NT][4];
        float m_page = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int col = nt * 16 + kg * 4 + v;
                const int tok_pos = lp * PAGE_SIZE + col;
                float s = (s_qk_part[0][mn][col] + s_qk_part[1][mn][col] +
                           s_qk_part[2][mn][col] + s_qk_part[3][mn][col]) * sm_scale;
                if (tok_pos >= req_seq_len || mn >= group_ratio) {
                    s = -1e30f;
                }
                scores[nt][v] = s;
                m_page = fmaxf(m_page, s);
            }
        }
        m_page = fmaxf(m_page, __shfl_xor_sync(static_cast<std::uint64_t>(-1), m_page, 16, 64));
        m_page = fmaxf(m_page, __shfl_xor_sync(static_cast<std::uint64_t>(-1), m_page, 32, 64));

        const float m_new = fmaxf(m_prev, m_page);
        const float alpha = (m_prev > -1e29f) ? expf(m_prev - m_new) : 0.0f;

        float p_vals[NT][4];
        float l_page = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int col = nt * 16 + kg * 4 + v;
                const int tok_pos = lp * PAGE_SIZE + col;
                float p = (tok_pos < req_seq_len && mn < group_ratio) ? expf(scores[nt][v] - m_new) : 0.0f;
                p_vals[nt][v] = p;
                l_page += p;
            }
        }
        l_page += __shfl_xor_sync(static_cast<std::uint64_t>(-1), l_page, 16, 64);
        l_page += __shfl_xor_sync(static_cast<std::uint64_t>(-1), l_page, 32, 64);

        l_prev = l_prev * alpha + l_page;
        m_prev = m_new;

        #pragma unroll
        for (int di = 0; di < 2; ++di) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                acc_o[di][v] *= alpha;
            }
        }

        // 3. P * V via mma_16x16x16_bf16 (each wave owns 32 output dims: warp_id*32 .. +31)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            Int2 p_frag = pack4_bf16_rne(p_vals[nt][0], p_vals[nt][1], p_vals[nt][2], p_vals[nt][3]);
            #pragma unroll
            for (int di = 0; di < 2; ++di) {
                const int d_row = warp_id * 32 + di * 16 + mn;
                Int2 v_frag = *reinterpret_cast<const Int2*>(&s_VT[d_row][nt * 16 + kg * 4]);
                acc_o[di] = __builtin_mxc_mma_16x16x16bf16(v_frag, p_frag, acc_o[di]);
            }
        }
        __syncthreads();
    }

    // Store output or split-KV partial + (m, l) metadata
    if (mn < group_ratio) {
        const int q_head = kv_h * group_ratio + mn;
        const int global_row = req * Hq + q_head;
        const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;

        if (use_combine_scratch != 0) {
            if (warp_id == 0 && kg == 0) {
                *gptr_mut(scratch_ml, static_cast<std::size_t>(global_row) * static_cast<std::size_t>(max_splits) + static_cast<std::size_t>(split_slot)) =
                    make_float2(m_prev, l_prev);
            }
            #pragma unroll
            for (int di = 0; di < 2; ++di) {
                const int d_col = warp_id * 32 + di * 16 + kg * 4;
                float4 po = make_float4(acc_o[di][0] * inv_l, acc_o[di][1] * inv_l,
                                        acc_o[di][2] * inv_l, acc_o[di][3] * inv_l);
                *reinterpret_cast<float4*>(
                    gptr_mut(scratch_o, (static_cast<std::size_t>(global_row) * static_cast<std::size_t>(max_splits) + static_cast<std::size_t>(split_slot)) * 128ULL + static_cast<std::size_t>(d_col))) = po;
            }
        } else {
            #pragma unroll
            for (int di = 0; di < 2; ++di) {
                const int d_col = warp_id * 32 + di * 16 + kg * 4;
                Int2 packed = pack4_bf16_rne(acc_o[di][0] * inv_l, acc_o[di][1] * inv_l,
                                             acc_o[di][2] * inv_l, acc_o[di][3] * inv_l);
                *reinterpret_cast<Int2*>(gptr_mut(O, static_cast<std::size_t>(global_row) * 128ULL + static_cast<std::size_t>(d_col))) = packed;
            }
        }
    }
}

// ============================================================================
// W03 Part B: Standard GQA FlashAttention-2 Kernel (tq=64, tkv=64, D=128, BF16)
//   - Packs `heads_per_cta = min(group_ratio, max(1, 64 / min(64, Sq)))` query heads
//     sharing the same KV head into the 64-row Q tile when Sq < 64 (e.g. Sq=16 -> 4 heads x 16 tokens).
//   - Supports split_kv in {1, 2, 4, 8} + bottom-right causal mask (k <= (Skv - Sq) + q).
// ============================================================================

__global__ __launch_bounds__(256) void w03_gqa_flash_kernel(
    const std::uint16_t* __restrict__ Q,   // [B, Hq, Sq, 128]
    const std::uint16_t* __restrict__ K,   // [B, Hkv, Skv, 128]
    const std::uint16_t* __restrict__ V,   // [B, Hkv, Skv, 128]
    std::uint16_t* __restrict__ O,         // [B, Hq, Sq, 128]
    float2* __restrict__ scratch_ml,       // [B*Hq*Sq, split_kv]
    float* __restrict__ scratch_o,         // [B*Hq*Sq, split_kv, 128]
    int B,
    int Hq,
    int Hkv,
    int Sq,
    int Skv,
    int split_kv,
    int is_causal) {
    constexpr int TQ = 64;
    constexpr int TKV = 64;
    constexpr int VT_STRIDE = 68;  // 64 + 4 uint16_t padding (multiple of 4 uint16_t = 8B!)

    __shared__ __align__(16) std::uint16_t s_K[TKV][136];
    __shared__ __align__(16) std::uint16_t s_VT[128][VT_STRIDE];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 6;  // 0..3 -> each wave owns 16 rows of TQ=64
    const int lane = lane_id();
    const int mn = lane & 15;
    const int kg = lane >> 4;      // 0..3

    const int group_ratio = Hq / Hkv;
    const int clamp_sq = (Sq < TQ) ? Sq : TQ;
    int heads_per_cta = TQ / clamp_sq;
    if (heads_per_cta > group_ratio) heads_per_cta = group_ratio;
    if (heads_per_cta < 1) heads_per_cta = 1;
    const int rows_per_head_tile = TQ / heads_per_cta;
    const int q_seq_tiles = (Sq + rows_per_head_tile - 1) / rows_per_head_tile;
    const int head_groups = Hq / heads_per_cta;
    const int base_q_tasks = B * head_groups * q_seq_tiles;

    // split_fastest when split_kv > 1
    const int cta = static_cast<int>(blockIdx.x);
    const int split_idx = (split_kv > 1) ? (cta % split_kv) : 0;
    const int q_task = (split_kv > 1) ? (cta / split_kv) : cta;
    if (q_task >= base_q_tasks) return;

    const int q_seq_tile = q_task % q_seq_tiles;
    const int bhg = q_task / q_seq_tiles;
    const int hg = bhg % head_groups;
    const int b_idx = bhg / head_groups;

    const int q_head_base = hg * heads_per_cta;
    const int kv_head = q_head_base / group_ratio;
    const int q_seq_base = q_seq_tile * rows_per_head_tile;

    // Map this wave's row `r_in_tile` (0..63) -> (q_head, q_pos)
    const int r_in_tile = warp_id * 16 + mn;
    const int h_sub = r_in_tile / rows_per_head_tile;
    const int q_sub = r_in_tile % rows_per_head_tile;
    const int my_q_head = q_head_base + h_sub;
    const int my_q_pos = q_seq_base + q_sub;
    const bool valid_q = (h_sub < heads_per_cta) && (my_q_pos < Sq);

    // Load Q_wave[16, 128] directly into 8 Int2 registers per lane!
    Int2 q_frag[8];
    #pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
        if (valid_q) {
            const std::size_t q_off =
                ((static_cast<std::size_t>(b_idx) * static_cast<std::size_t>(Hq) + static_cast<std::size_t>(my_q_head)) * static_cast<std::size_t>(Sq) + static_cast<std::size_t>(my_q_pos)) * 128ULL +
                static_cast<std::size_t>(ki * 16 + kg * 4);
            q_frag[ki] = *reinterpret_cast<const Int2*>(gptr(Q, q_off));
        } else {
            q_frag[ki] = Int2{0, 0};
        }
    }

    const int kv_per_split = (Skv + split_kv - 1) / split_kv;
    const int kv_split_start = split_idx * kv_per_split;
    int kv_split_end = kv_split_start + kv_per_split;
    if (kv_split_end > Skv) kv_split_end = Skv;

    if (is_causal != 0) {
        const int max_q_in_cta = std::min(Sq - 1, q_seq_base + rows_per_head_tile - 1);
        const int causal_limit = (Skv - Sq) + max_q_in_cta + 1;
        if (kv_split_end > causal_limit) kv_split_end = causal_limit;
    }

    const float sm_scale = 0.08838834764831845f;
    float m_prev = -1e30f;
    float l_prev = 0.0f;
    Float4 acc_o[8];
    #pragma unroll
    for (int di = 0; di < 8; ++di) {
        acc_o[di] = Float4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const std::size_t kv_head_base =
        (static_cast<std::size_t>(b_idx) * Hkv + kv_head) * Skv * 128;
    const int t_row_base = tid >> 4;  // 0..15
    const int t_cv = tid & 15;        // 0..15 -> c = t_cv * 8

    #pragma unroll 1
    for (int kv_t0 = kv_split_start; kv_t0 < kv_split_end; kv_t0 += TKV) {
        // Cooperatively load K_tile[64, 128] and V_tile[64, 128] (transposed into s_VT[128][68])
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int kr = pass * 16 + t_row_base;
            const int gk = kv_t0 + kr;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (gk < kv_split_end) {
                const std::size_t off = kv_head_base + static_cast<std::size_t>(gk) * 128ULL + static_cast<std::size_t>(t_cv * 8);
                kv = *reinterpret_cast<const uint4*>(gptr(K, off));
                vv = *reinterpret_cast<const uint4*>(gptr(V, off));
            }
            *reinterpret_cast<uint4*>(&s_K[kr][t_cv * 8]) = kv;
            const std::uint16_t* vp = reinterpret_cast<const std::uint16_t*>(&vv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_VT[t_cv * 8 + j][kr] = vp[j];
            }
        }
        __syncthreads();

        // 1. S_wave[16, 64] = Q_wave[16, 128] * K_tile[64, 128]^T (4 x 8 = 32 MMAs per wave)
        Float4 s_acc[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt] = Float4{0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                Int2 k_frag = *reinterpret_cast<const Int2*>(&s_K[nt * 16 + mn][ki * 16 + kg * 4]);
                s_acc[nt] = __builtin_mxc_mma_16x16x16bf16(k_frag, q_frag[ki], s_acc[nt]);
            }
        }

        // 2. Online Softmax across the 64 KV columns in wave registers (2 shuffles, 0 SMEM!)
        const int causal_max_k = (is_causal != 0) ? ((Skv - Sq) + my_q_pos) : (Skv - 1);
        float m_tile = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int gk = kv_t0 + nt * 16 + kg * 4 + v;
                float s = s_acc[nt][v] * sm_scale;
                if (!valid_q || gk >= kv_split_end || gk > causal_max_k) {
                    s = -1e30f;
                }
                s_acc[nt][v] = s;
                m_tile = fmaxf(m_tile, s);
            }
        }
        m_tile = fmaxf(m_tile, __shfl_xor_sync(static_cast<std::uint64_t>(-1), m_tile, 16, 64));
        m_tile = fmaxf(m_tile, __shfl_xor_sync(static_cast<std::uint64_t>(-1), m_tile, 32, 64));

        const float m_new = fmaxf(m_prev, m_tile);
        const float alpha = (m_prev > -1e29f) ? expf(m_prev - m_new) : 0.0f;

        float l_tile = 0.0f;
        Int2 p_frag[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float pv[4];
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int gk = kv_t0 + nt * 16 + kg * 4 + v;
                float p = (valid_q && gk < kv_split_end && gk <= causal_max_k && m_new > -1e29f)
                              ? expf(s_acc[nt][v] - m_new)
                              : 0.0f;
                pv[v] = p;
                l_tile += p;
            }
            p_frag[nt] = pack4_bf16_rne(pv[0], pv[1], pv[2], pv[3]);
        }
        l_tile += __shfl_xor_sync(static_cast<std::uint64_t>(-1), l_tile, 16, 64);
        l_tile += __shfl_xor_sync(static_cast<std::uint64_t>(-1), l_tile, 32, 64);

        l_prev = l_prev * alpha + l_tile;
        m_prev = m_new;

        #pragma unroll
        for (int di = 0; di < 8; ++di) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                acc_o[di][v] *= alpha;
            }
        }

        // 3. O_wave[16, 128] += P_wave[16, 64] * V_tile[64, 128] (8 x 4 = 32 MMAs per wave)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                Int2 v_frag = *reinterpret_cast<const Int2*>(&s_VT[di * 16 + mn][nt * 16 + kg * 4]);
                acc_o[di] = __builtin_mxc_mma_16x16x16bf16(v_frag, p_frag[nt], acc_o[di]);
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const std::size_t global_row =
            (static_cast<std::size_t>(b_idx) * Hq + my_q_head) * Sq + my_q_pos;
        const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;

        if (split_kv > 1) {
            if (kg == 0) {
                *gptr_mut(scratch_ml, global_row * static_cast<std::size_t>(split_kv) + static_cast<std::size_t>(split_idx)) = make_float2(m_prev, l_prev);
            }
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                const int d_col = di * 16 + kg * 4;
                float4 po = make_float4(acc_o[di][0] * inv_l, acc_o[di][1] * inv_l,
                                        acc_o[di][2] * inv_l, acc_o[di][3] * inv_l);
                *reinterpret_cast<float4*>(
                    gptr_mut(scratch_o, (global_row * static_cast<std::size_t>(split_kv) + static_cast<std::size_t>(split_idx)) * 128ULL + static_cast<std::size_t>(d_col))) = po;
            }
        } else {
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                const int d_col = di * 16 + kg * 4;
                Int2 packed = pack4_bf16_rne(acc_o[di][0] * inv_l, acc_o[di][1] * inv_l,
                                             acc_o[di][2] * inv_l, acc_o[di][3] * inv_l);
                *reinterpret_cast<Int2*>(gptr_mut(O, global_row * 128ULL + static_cast<std::size_t>(d_col))) = packed;
            }
        }
    }
}

// ============================================================================
// W04 Part A: Fixed-Schedule Matched-Byte Independent Gather (Q=4) vs
//             Serial Sattolo Pointer Chase (Q=1) (64 threads = 1 wave, cols=64)
//   In pointer-chase mode (`IS_CHASE == true`), next row index (up to 2^21 rows)
//   is embedded in the 7-bit BF16 mantissas of lanes 0, 1, 2 of `Table[cur_row, 0..2]`
//   (values in [1.0, 2.0)), creating a true loop-carried dependent load chain
//   `cur_row = decode(Table[cur_row])` with IDENTICAL 128B row payload and
//   IDENTICAL numerical RMSNorm output to independent gather!
// ============================================================================

template <bool IS_CHASE>
__global__ __launch_bounds__(64) void w04_fixed_gather_or_chase_kernel(
    const std::uint16_t* __restrict__ Table,  // [vocab_rows, 64] bf16
    const int* __restrict__ Idx,              // [ctas, hops] int32
    const float* __restrict__ Gamma,          // [64] fp32
    std::uint16_t* __restrict__ Out,          // [ctas, 64] bf16
    int hops,
    int vocab_rows,
    int sink_impossible_flag) {
    extern __shared__ std::uint32_t dyn_smem_w04[];

    const int cta = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x);  // 0..63
    float acc = 0.0f;

    if constexpr (IS_CHASE) {
        std::uint32_t cur_row = static_cast<std::uint32_t>(*gptr(Idx, static_cast<std::size_t>(cta) * static_cast<std::size_t>(hops)));
        #pragma unroll 1
        for (int h = 0; h < hops; ++h) {
            std::uint16_t raw = *gptr(Table, static_cast<std::size_t>(cur_row) * 64ULL + static_cast<std::size_t>(col));
            acc += bf16_to_f32(raw);

            std::uint32_t m7 = static_cast<std::uint32_t>(raw) & 0x7FU;
            std::uint32_t b0 = __shfl_sync(static_cast<std::uint64_t>(-1), m7, 0, 64);
            std::uint32_t b1 = __shfl_sync(static_cast<std::uint64_t>(-1), m7, 1, 64);
            std::uint32_t b2 = __shfl_sync(static_cast<std::uint64_t>(-1), m7, 2, 64);
            cur_row = b0 | (b1 << 7) | (b2 << 14);
            if (cur_row >= static_cast<std::uint32_t>(vocab_rows)) cur_row = 0U;
        }
    } else {
        const std::size_t row_base = static_cast<std::size_t>(cta) * static_cast<std::size_t>(hops);
        #pragma unroll 1
        for (int h = 0; h < hops; h += 4) {
            int i0 = *gptr(Idx, row_base + static_cast<std::size_t>(h + 0));
            int i1 = *gptr(Idx, row_base + static_cast<std::size_t>(h + 1));
            int i2 = *gptr(Idx, row_base + static_cast<std::size_t>(h + 2));
            int i3 = *gptr(Idx, row_base + static_cast<std::size_t>(h + 3));

            std::uint16_t r0 = *gptr(Table, static_cast<std::size_t>(i0) * 64ULL + static_cast<std::size_t>(col));
            std::uint16_t r1 = *gptr(Table, static_cast<std::size_t>(i1) * 64ULL + static_cast<std::size_t>(col));
            std::uint16_t r2 = *gptr(Table, static_cast<std::size_t>(i2) * 64ULL + static_cast<std::size_t>(col));
            std::uint16_t r3 = *gptr(Table, static_cast<std::size_t>(i3) * 64ULL + static_cast<std::size_t>(col));

            acc += (bf16_to_f32(r0) + bf16_to_f32(r1)) + (bf16_to_f32(r2) + bf16_to_f32(r3));
        }
    }

    if (sink_impossible_flag == -999999 && col == 0) {
        dyn_smem_w04[0] = static_cast<std::uint32_t>(vocab_rows);
        acc += static_cast<float>(dyn_smem_w04[0]);
    }

    // Epilogue RMSNorm across 64 lanes + broadcast Gamma[col]
    float sq = acc * acc;
    #pragma unroll
    for (int mask = 32; mask >= 1; mask >>= 1) {
        sq += __shfl_xor_sync(static_cast<std::uint64_t>(-1), sq, mask, 64);
    }
    float inv_rms = rsqrtf(sq * (1.0f / 64.0f) + 1e-6f);
    float normed = acc * inv_rms * (*gptr(Gamma, static_cast<std::size_t>(col)));
    *gptr_mut(Out, static_cast<std::size_t>(cta) * 64ULL + static_cast<std::size_t>(col)) = f32_to_bf16_rne(normed);
}

// ============================================================================
// W04 Part B: Fused Weighted Gather-LayerNorm Kernel
//   Table[vocab_rows, cols] bf16, Idx[rows, bag] int32, Wgt[rows, bag] fp32,
//   Gamma[cols] fp32 -> Out[rows, cols] bf16
//   Supports cols=256 (4 rows/CTA at bt=256 or 2 rows/CTA at bt=128, 1 wave per row!)
//   and cols=2048 (1 row/CTA across bt=128 or 256, register-retained 16B vector loads!).
// ============================================================================

template <int BLOCK_THREADS, int COLS>
__global__ __launch_bounds__(BLOCK_THREADS) void w04_gather_layernorm_kernel(
    const std::uint16_t* __restrict__ Table,
    const int* __restrict__ Idx,
    const float* __restrict__ Wgt,
    const float* __restrict__ Gamma,
    std::uint16_t* __restrict__ Out,
    int rows,
    int bag_len) {
    constexpr int VEC = 8;  // uint4 = 8 bf16 = 16 bytes
    constexpr int VECS_PER_ROW = COLS / VEC;  // 32 for cols=256, 256 for cols=2048
    constexpr int THR_PER_ROW = (VECS_PER_ROW < 64) ? 64 : BLOCK_THREADS;
    constexpr int ROWS_PER_CTA = BLOCK_THREADS / THR_PER_ROW;
    constexpr int TRIPS = (VECS_PER_ROW + THR_PER_ROW - 1) / THR_PER_ROW;
    constexpr int WAVES_PER_ROW = (THR_PER_ROW + 63) / 64;

    __shared__ float s_red[2][8];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = lane_id();
    const int row_in_cta = tid / THR_PER_ROW;
    const int col_tid = tid % THR_PER_ROW;
    const int wave_in_row = col_tid >> 6;

    const int total_row_groups = (rows + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    for (int rg = static_cast<int>(blockIdx.x); rg < total_row_groups; rg += static_cast<int>(gridDim.x)) {
        const int r = rg * ROWS_PER_CTA + row_in_cta;
        float vals[TRIPS][VEC];
        #pragma unroll
        for (int tr = 0; tr < TRIPS; ++tr) {
            #pragma unroll
            for (int j = 0; j < VEC; ++j) vals[tr][j] = 0.0f;
        }

        if (r < rows) {
            for (int b = 0; b < bag_len; ++b) {
                const std::size_t meta_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(bag_len) + static_cast<std::size_t>(b);
                const int tbl_row = *gptr(Idx, meta_off);
                const float w = *gptr(Wgt, meta_off);
                #pragma unroll
                for (int tr = 0; tr < TRIPS; ++tr) {
                    const int v_col = (tr * THR_PER_ROW + col_tid) * VEC;
                    if (v_col < COLS) {
                        uint4 tv = *reinterpret_cast<const uint4*>(
                            gptr(Table, static_cast<std::size_t>(tbl_row) * COLS + static_cast<std::size_t>(v_col)));
                        const std::uint16_t* tp = reinterpret_cast<const std::uint16_t*>(&tv);
                        #pragma unroll
                        for (int j = 0; j < VEC; ++j) {
                            vals[tr][j] += w * bf16_to_f32(tp[j]);
                        }
                    }
                }
            }
        }

        float sum1 = 0.0f;
        float sum2 = 0.0f;
        #pragma unroll
        for (int tr = 0; tr < TRIPS; ++tr) {
            const int v_col = (tr * THR_PER_ROW + col_tid) * VEC;
            if (v_col < COLS) {
                #pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    float x = vals[tr][j];
                    sum1 += x;
                    sum2 += x * x;
                }
            }
        }

        #pragma unroll
        for (int mask = 32; mask >= 1; mask >>= 1) {
            sum1 += __shfl_xor_sync(static_cast<std::uint64_t>(-1), sum1, mask, 64);
            sum2 += __shfl_xor_sync(static_cast<std::uint64_t>(-1), sum2, mask, 64);
        }

        if constexpr (WAVES_PER_ROW > 1) {
            if (lane == 0) {
                s_red[0][wave_in_row] = sum1;
                s_red[1][wave_in_row] = sum2;
            }
            __syncthreads();
            sum1 = 0.0f;
            sum2 = 0.0f;
            #pragma unroll
            for (int w = 0; w < WAVES_PER_ROW; ++w) {
                sum1 += s_red[0][w];
                sum2 += s_red[1][w];
            }
            __syncthreads();
        }

        const float inv_n = 1.0f / static_cast<float>(COLS);
        const float mean = sum1 * inv_n;
        const float var = fmaxf(0.0f, sum2 * inv_n - mean * mean);
        const float inv_std = rsqrtf(var + 1e-5f);

        if (r < rows) {
            #pragma unroll
            for (int tr = 0; tr < TRIPS; ++tr) {
                const int v_col = (tr * THR_PER_ROW + col_tid) * VEC;
                if (v_col < COLS) {
                    float4 g0 = *reinterpret_cast<const float4*>(gptr(Gamma, static_cast<std::size_t>(v_col)));
                    float4 g1 = *reinterpret_cast<const float4*>(gptr(Gamma, static_cast<std::size_t>(v_col + 4)));
                    const float gf[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
                    std::uint16_t ob[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        ob[j] = f32_to_bf16_rne((vals[tr][j] - mean) * inv_std * gf[j]);
                    }
                    *reinterpret_cast<uint4*>(
                        gptr_mut(Out, static_cast<std::size_t>(r) * COLS + static_cast<std::size_t>(v_col))) =
                        *reinterpret_cast<const uint4*>(ob);
                }
            }
        }
    }
}

// ============================================================================
// W04 Part C: Fused RMSNorm with 16 KiB Broadcast Gamma Reuse (cols = 8192, BF16)
// ============================================================================

template <int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS) void w04_rmsnorm_bcast_8192_kernel(
    const std::uint16_t* __restrict__ X,      // [rows, 8192] bf16
    const std::uint16_t* __restrict__ Gamma,  // [8192] bf16
    std::uint16_t* __restrict__ Y,            // [rows, 8192] bf16
    int rows,
    float eps,
    int sink_impossible_flag) {
    extern __shared__ std::uint32_t dyn_smem_rms[];
    constexpr int COLS = 8192;
    constexpr int VEC = 8;
    constexpr int TRIPS = (COLS / VEC) / BLOCK_THREADS;  // 8 trips for bt=128, 4 trips for bt=256
    constexpr int WAVES = BLOCK_THREADS / 64;

    __shared__ float s_sq[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 6;
    const int lane = lane_id();

    for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
        uint4 x_regs[TRIPS];
        float sq_sum = 0.0f;

        #pragma unroll
        for (int tr = 0; tr < TRIPS; ++tr) {
            const int c = (tr * BLOCK_THREADS + tid) * VEC;
            uint4 xv = *reinterpret_cast<const uint4*>(
                gptr(X, static_cast<std::size_t>(r) * COLS + static_cast<std::size_t>(c)));
            x_regs[tr] = xv;
            const std::uint16_t* xp = reinterpret_cast<const std::uint16_t*>(&xv);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                float v = bf16_to_f32(xp[j]);
                sq_sum += v * v;
            }
        }

        #pragma unroll
        for (int mask = 32; mask >= 1; mask >>= 1) {
            sq_sum += __shfl_xor_sync(static_cast<std::uint64_t>(-1), sq_sum, mask, 64);
        }
        if (lane == 0) s_sq[wave_id] = sq_sum;
        __syncthreads();

        float tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < WAVES; ++w) tot_sq += s_sq[w];
        __syncthreads();

        if (sink_impossible_flag == -999999 && tid == 0) {
            dyn_smem_rms[0] = 1U;
            tot_sq += static_cast<float>(dyn_smem_rms[0]);
        }

        const float inv_rms = rsqrtf(tot_sq * (1.0f / static_cast<float>(COLS)) + eps);

        #pragma unroll
        for (int tr = 0; tr < TRIPS; ++tr) {
            const int c = (tr * BLOCK_THREADS + tid) * VEC;
            uint4 gv = *reinterpret_cast<const uint4*>(gptr(Gamma, static_cast<std::size_t>(c)));
            const std::uint16_t* xp = reinterpret_cast<const std::uint16_t*>(&x_regs[tr]);
            const std::uint16_t* gp = reinterpret_cast<const std::uint16_t*>(&gv);
            std::uint16_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                out_b[j] = f32_to_bf16_rne(bf16_to_f32(xp[j]) * inv_rms * bf16_to_f32(gp[j]));
            }
            *reinterpret_cast<uint4*>(
                gptr_mut(Y, static_cast<std::size_t>(r) * COLS + static_cast<std::size_t>(c))) =
                *reinterpret_cast<const uint4*>(out_b);
        }
    }
}

// ============================================================================
// W05 Part A1: Active-Only Grouped MoE 2-Stage Async-BSM Tiled MMA GEMM (BF16)
//   - Decodes active `(expert_e, local_m_tile, n_tile)` on GPU directly from
//     `Offsets[0 .. num_experts]`, launching 0 CTAs and reading 0 weight bytes
//     for empty experts (`Offsets[e+1] == Offsets[e]`)!
// ============================================================================

template <int TILE_M, int TILE_N, int WARP_ROWS, int WARP_COLS>
__global__ __launch_bounds__(256) void w05_grouped_mma_kernel(
    const std::uint16_t* __restrict__ Tokens,         // [total_tokens, K] bf16
    const std::uint16_t* __restrict__ ExpertWeights,  // [num_experts, N, K] bf16
    const int* __restrict__ Offsets,                  // [num_experts + 1] int32
    std::uint16_t* __restrict__ Out,                  // [total_tokens, N] bf16
    int num_experts,
    int N,
    int K) {
    static_assert(WARP_ROWS * WARP_COLS == 4, "256 threads = 4 waves");
    constexpr int STEP_K = 32;  // 64B = 4 Vec128 per row
    constexpr int WM = TILE_M / WARP_ROWS;
    constexpr int WN = TILE_N / WARP_COLS;
    constexpr int MI_CNT = WM / 16;
    constexpr int NI_CNT = WN / 16;
    constexpr int A_VECS = TILE_M * 4;
    constexpr int B_VECS = TILE_N * 4;

    __shared__ __align__(16) Vec128 s_A[2][A_VECS];
    __shared__ __align__(16) Vec128 s_B[2][B_VECS];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 6;
    const int lane = lane_id();
    const int mn = lane & 15;
    const int kg = lane >> 4;

    const int n_tiles = (N + TILE_N - 1) / TILE_N;
    // tile_fastest: n_tile = cta % n_tiles, global_m_tile = cta / n_tiles (or m_tile fastest per expert)
    // Putting n_tile fastest within each active M-tile maximizes token L2 reuse across N tiles!
    const int cta = static_cast<int>(blockIdx.x);
    const int n_tile = cta % n_tiles;
    int rem_m_tile = cta / n_tiles;

    int exp_id = -1;
    int tok_start = 0;
    int tok_end = 0;
    int local_m_tile = 0;

    for (int e = 0; e < num_experts; ++e) {
        const int s0 = Offsets[e];
        const int s1 = Offsets[e + 1];
        const int m_e = s1 - s0;
        if (m_e <= 0) continue;  // 0 tiles for empty experts!
        const int mt_e = (m_e + TILE_M - 1) / TILE_M;
        if (rem_m_tile < mt_e) {
            exp_id = e;
            tok_start = s0;
            tok_end = s1;
            local_m_tile = rem_m_tile;
            break;
        }
        rem_m_tile -= mt_e;
    }
    if (exp_id < 0) return;

    const int cta_m0 = tok_start + local_m_tile * TILE_M;
    const int cta_n0 = n_tile * TILE_N;
    const std::uint16_t* W_exp =
        ExpertWeights + static_cast<std::size_t>(exp_id) * N * K;

    const int warp_r = warp_id / WARP_COLS;
    const int warp_c = warp_id % WARP_COLS;
    const int warp_m_off = warp_r * WM;
    const int warp_n_off = warp_c * WN;
    const int num_k_iters = K / STEP_K;

    Float4 acc[MI_CNT][NI_CNT];
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < NI_CNT; ++ni) {
            acc[mi][ni] = Float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    auto stage_to_smem = [&](int stage, int kt) {
        const int k_base = kt * STEP_K;
        #pragma unroll
        for (int idx = tid; idx < A_VECS; idx += 256) {
            const int r = idx >> 2;
            const int cv = idx & 3;
            const int sw_cv = cv ^ (r & 3);
            const int gm = cta_m0 + r;
            Vec128 v{0, 0, 0, 0};
            if (gm < tok_end) {
                v = *reinterpret_cast<const Vec128*>(
                    gptr(Tokens, static_cast<std::size_t>(gm) * static_cast<std::size_t>(K) + static_cast<std::size_t>(k_base + cv * 8)));
            }
            s_A[stage][r * 4 + sw_cv] = v;
        }
        #pragma unroll
        for (int idx = tid; idx < B_VECS; idx += 256) {
            const int r = idx >> 2;
            const int cv = idx & 3;
            const int sw_cv = cv ^ (r & 3);
            const int gn = cta_n0 + r;
            Vec128 v{0, 0, 0, 0};
            if (gn < N) {
                v = *reinterpret_cast<const Vec128*>(
                    gptr(W_exp, static_cast<std::size_t>(gn) * static_cast<std::size_t>(K) + static_cast<std::size_t>(k_base + cv * 8)));
            }
            s_B[stage][r * 4 + sw_cv] = v;
        }
    };

    auto compute_stage = [&](int stage) {
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int cv = (ks << 1) + (kg >> 1);
            const int half_sel = kg & 1;
            Int2 a_frag[MI_CNT];
            Int2 b_frag[NI_CNT];

            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r = warp_m_off + mi * 16 + mn;
                a_frag[mi] = reinterpret_cast<const Int2*>(&s_A[stage][r * 4 + (cv ^ (r & 3))])[half_sel];
            }
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                const int r = warp_n_off + ni * 16 + mn;
                b_frag[ni] = reinterpret_cast<const Int2*>(&s_B[stage][r * 4 + (cv ^ (r & 3))])[half_sel];
            }
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < NI_CNT; ++ni) {
                    acc[mi][ni] = __builtin_mxc_mma_16x16x16bf16(b_frag[ni], a_frag[mi], acc[mi][ni]);
                }
            }
        }
    };

    if (num_k_iters > 0) {
        stage_to_smem(0, 0);
        __syncthreads();
    }

    #pragma unroll 1
    for (int kt = 0; kt < num_k_iters; ++kt) {
        const int cur_s = kt & 1;
        const int nxt_s = cur_s ^ 1;
        if (kt + 1 < num_k_iters) {
            stage_to_smem(nxt_s, kt + 1);
        }
        compute_stage(cur_s);
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int gm = cta_m0 + warp_m_off + mi * 16 + mn;
        if (gm < tok_end) {
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                const int gn = cta_n0 + warp_n_off + ni * 16 + kg * 4;
                if (gn + 3 < N) {
                    Int2 packed = pack4_bf16_rne(acc[mi][ni][0], acc[mi][ni][1],
                                                 acc[mi][ni][2], acc[mi][ni][3]);
                    *reinterpret_cast<Int2*>(gptr_mut(Out, static_cast<std::size_t>(gm) * static_cast<std::size_t>(N) + static_cast<std::size_t>(gn))) = packed;
                }
            }
        }
    }
}

// ============================================================================
// W05 Part A2: Active-Only Grouped MoE Skinny SIMT VFMA Kernel (for small-token decode!)
//   - Launches CTAs ONLY for active experts (`m_e > 0`, 0 CTAs for empty experts!).
//   - Each 128-thread CTA covers `TILE_N = 64` rows of `ExpertWeights[e]` and up to
//     `MAX_M_TILE = 8` tokens of expert `e` in a single pass over `K`!
// ============================================================================

template <int MAX_M_TILE>
__global__ __launch_bounds__(128) void w05_grouped_simt_kernel(
    const std::uint16_t* __restrict__ Tokens,
    const std::uint16_t* __restrict__ ExpertWeights,
    const int* __restrict__ Offsets,
    std::uint16_t* __restrict__ Out,
    int num_experts,
    int N,
    int K) {
    constexpr int TILE_N = 64;
    constexpr int N_SUB = 4;  // 4 * 16 = 64 rows of ExpertWeights[e]

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 6;
    const int lane = lane_id();
    const int k_lane = lane & 7;
    const int row_in_wave = lane >> 3;
    const int base_local_n = wave_id * 8 + row_in_wave;  // 0..15

    const int n_tiles = (N + TILE_N - 1) / TILE_N;
    const int cta = static_cast<int>(blockIdx.x);
    const int n_tile = cta % n_tiles;
    int rem_m_tile = cta / n_tiles;

    int exp_id = -1;
    int tok_start = 0;
    int tok_count = 0;

    for (int e = 0; e < num_experts; ++e) {
        const int s0 = Offsets[e];
        const int s1 = Offsets[e + 1];
        const int m_e = s1 - s0;
        if (m_e <= 0) continue;
        const int mt_e = (m_e + MAX_M_TILE - 1) / MAX_M_TILE;
        if (rem_m_tile < mt_e) {
            exp_id = e;
            tok_start = s0 + rem_m_tile * MAX_M_TILE;
            tok_count = std::min(MAX_M_TILE, s1 - tok_start);
            break;
        }
        rem_m_tile -= mt_e;
    }
    if (exp_id < 0) return;

    const int tile_n_start = n_tile * TILE_N;
    const std::uint16_t* W_exp = ExpertWeights + static_cast<std::size_t>(exp_id) * N * K;

    float acc[MAX_M_TILE][N_SUB];
    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) {
        #pragma unroll
        for (int ns = 0; ns < N_SUB; ++ns) acc[m][ns] = 0.0f;
    }

    const int k_steps = K / 64;
    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
        const int k_col = ks * 64 + k_lane * 8;
        uint4 w_vecs[N_SUB];
        #pragma unroll
        for (int ns = 0; ns < N_SUB; ++ns) {
            const int gn = tile_n_start + ns * 16 + base_local_n;
            if (gn < N) {
                w_vecs[ns] = *reinterpret_cast<const uint4*>(
                    gptr(W_exp, static_cast<std::size_t>(gn) * static_cast<std::size_t>(K) + static_cast<std::size_t>(k_col)));
            } else {
                w_vecs[ns] = make_uint4(0, 0, 0, 0);
            }
        }

        float a_reg[MAX_M_TILE][8];
        #pragma unroll
        for (int m = 0; m < MAX_M_TILE; ++m) {
            if (m < tok_count) {
                uint4 av = *reinterpret_cast<const uint4*>(
                    gptr(Tokens, static_cast<std::size_t>(tok_start + m) * static_cast<std::size_t>(K) + static_cast<std::size_t>(k_col)));
                const std::uint16_t* ap = reinterpret_cast<const std::uint16_t*>(&av);
                #pragma unroll
                for (int j = 0; j < 8; ++j) a_reg[m][j] = bf16_to_f32(ap[j]);
            }
        }

        #pragma unroll
        for (int ns = 0; ns < N_SUB; ++ns) {
            const std::uint16_t* wp = reinterpret_cast<const std::uint16_t*>(&w_vecs[ns]);
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = bf16_to_f32(wp[j]);

            #pragma unroll
            for (int m = 0; m < MAX_M_TILE; ++m) {
                if (m < tok_count) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[m][ns] += a_reg[m][j] * wf[j];
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) {
        if (m < tok_count) {
            #pragma unroll
            for (int ns = 0; ns < N_SUB; ++ns) {
                float v = acc[m][ns];
                v += __shfl_xor_sync(static_cast<std::uint64_t>(-1), v, 4, 64);
                v += __shfl_xor_sync(static_cast<std::uint64_t>(-1), v, 2, 64);
                v += __shfl_xor_sync(static_cast<std::uint64_t>(-1), v, 1, 64);
                if (k_lane == 0) {
                    const int gn = tile_n_start + ns * 16 + base_local_n;
                    if (gn < N) {
                        *gptr_mut(Out, static_cast<std::size_t>(tok_start + m) * static_cast<std::size_t>(N) + static_cast<std::size_t>(gn)) = f32_to_bf16_rne(v);
                    }
                }
            }
        }
    }
}

// ============================================================================
// W05 Part B: Fused MoE Top-K SwiGLU Combine Kernel
//   - Strategy 0 (`moe_combine_serial_w4`): 256 threads, each thread combines
//     an 8-BF16 (16B) column vector serially across `k = 0..top_k-1` (0 shuffles).
//   - Strategy 1 (`moe_combine_2d_shfl`): 256 threads, `TOP_K` lanes cooperate
//     across `top_k` ways in parallel and reduce via subgroup `__shfl_xor_sync`.
// ============================================================================

__global__ __launch_bounds__(256) void w05_moe_combine_serial_kernel(
    const std::uint16_t* __restrict__ ExpertU,  // [tokens * top_k, cols] bf16
    const std::uint16_t* __restrict__ ExpertV,  // [tokens * top_k, cols] bf16
    const int* __restrict__ RouteIdx,           // [tokens, top_k] int32
    const float* __restrict__ RouteWgt,         // [tokens, top_k] fp32
    std::uint16_t* __restrict__ Y,              // [tokens, cols] bf16
    int tokens,
    int top_k,
    int cols) {
    constexpr int VEC = 8;
    const int col_vecs = cols / VEC;  // 256 for cols=2048
    const int total_vec_tasks = tokens * col_vecs;

    for (int task = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
         task < total_vec_tasks;
         task += static_cast<int>(gridDim.x) * 256) {
        const int tok = task / col_vecs;
        const int c = (task % col_vecs) * VEC;

        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < top_k; ++k) {
            const int slot = *gptr(RouteIdx, static_cast<std::size_t>(tok * top_k + k));
            const float w = *gptr(RouteWgt, static_cast<std::size_t>(tok * top_k + k));
            const std::size_t off = static_cast<std::size_t>(slot) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c);
            uint4 uv = *reinterpret_cast<const uint4*>(gptr(ExpertU, off));
            uint4 vv = *reinterpret_cast<const uint4*>(gptr(ExpertV, off));
            const std::uint16_t* up = reinterpret_cast<const std::uint16_t*>(&uv);
            const std::uint16_t* vp = reinterpret_cast<const std::uint16_t*>(&vv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float u = bf16_to_f32(up[j]);
                float v = bf16_to_f32(vp[j]);
                float silu_u = u / (1.0f + expf(-u));
                acc[j] += w * (silu_u * v);
            }
        }
        std::uint16_t out_b[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) out_b[j] = f32_to_bf16_rne(acc[j]);
        *reinterpret_cast<uint4*>(gptr_mut(Y, static_cast<std::size_t>(tok) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c))) =
            *reinterpret_cast<const uint4*>(out_b);
    }
}

template <int E_LANES>
__global__ __launch_bounds__(256) void w05_moe_combine_2d_shfl_kernel(
    const std::uint16_t* __restrict__ ExpertU,
    const std::uint16_t* __restrict__ ExpertV,
    const int* __restrict__ RouteIdx,
    const float* __restrict__ RouteWgt,
    std::uint16_t* __restrict__ Y,
    int tokens,
    int top_k,
    int cols) {
    constexpr int VEC = 8;
    constexpr int C_LANES_CTA = 256 / E_LANES;
    const int tid = static_cast<int>(threadIdx.x);
    const int e_lane = tid & (E_LANES - 1);
    const int c_lane = tid / E_LANES;
    const int col_vecs = cols / VEC;
    const int col_tiles = (col_vecs + C_LANES_CTA - 1) / C_LANES_CTA;
    const int total_tiles = tokens * col_tiles;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int tok = tile / col_tiles;
        const int ct = tile % col_tiles;
        const int c = (ct * C_LANES_CTA + c_lane) * VEC;

        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (c < cols) {
            for (int k = e_lane; k < top_k; k += E_LANES) {
                const int slot = *gptr(RouteIdx, static_cast<std::size_t>(tok * top_k + k));
                const float w = *gptr(RouteWgt, static_cast<std::size_t>(tok * top_k + k));
                const std::size_t off = static_cast<std::size_t>(slot) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c);
                uint4 uv = *reinterpret_cast<const uint4*>(gptr(ExpertU, off));
                uint4 vv = *reinterpret_cast<const uint4*>(gptr(ExpertV, off));
                const std::uint16_t* up = reinterpret_cast<const std::uint16_t*>(&uv);
                const std::uint16_t* vp = reinterpret_cast<const std::uint16_t*>(&vv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float u = bf16_to_f32(up[j]);
                    float v = bf16_to_f32(vp[j]);
                    acc[j] += w * ((u / (1.0f + expf(-u))) * v);
                }
            }
        }

        #pragma unroll
        for (int mask = E_LANES >> 1; mask >= 1; mask >>= 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] += __shfl_xor_sync(static_cast<std::uint64_t>(-1), acc[j], mask, 64);
            }
        }

        if (e_lane == 0 && c < cols) {
            std::uint16_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) out_b[j] = f32_to_bf16_rne(acc[j]);
            *reinterpret_cast<uint4*>(gptr_mut(Y, static_cast<std::size_t>(tok) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c))) =
                *reinterpret_cast<const uint4*>(out_b);
        }
    }
}

// ============================================================================
// Unified Host Dispatch & Timing Entrypoints for W03, W04, W05 (extern "C")
// ============================================================================

struct GenericSlotPtrs {
    const void* p0;   // Q / Table / X / Tokens / ExpertU
    const void* p1;   // K_pool / K / Idx / Gamma / ExpertWeights / ExpertV
    const void* p2;   // V_pool / V / Wgt / Offsets / RouteIdx
    const void* p3;   // BlockTable / Gamma / RouteWgt
    const void* p4;   // seq_lens_kv (device int*)
    void* out;        // O / Out / Y
    void* scratch0;   // scratch_ml (float2*)
    void* scratch1;   // scratch_o  (float*)
};

struct GenericOpConfig {
    int op_kind;       // 30=paged_attn, 31=gqa_flash, 40=w04_fixed_gather_chase,
                       // 41=w04_gather_ln, 42=w04_rmsnorm, 50=w05_grouped_mma,
                       // 51=w05_grouped_simt, 52=w05_moe_combine
    int p_a;           // B / ctas / rows / num_experts / tokens
    int p_b;           // Hq / hops / cols / N / top_k
    int p_c;           // Hkv / vocab_rows / bag_len / K / cols
    int p_d;           // page_size or Sq / is_chase / block_threads / tile_m / strategy
    int p_e;           // max_blk or Skv / residency_lim / tile_n
    int p_f;           // split_mode or split_kv / active_m_tiles
    int p_g;           // split_param or is_causal
    int p_h;           // max_splits or total_chunks
    float f_param;     // eps (e.g. 1e-6f)
};

inline int dispatch_w35(const GenericOpConfig& cfg, const GenericSlotPtrs* slot,
                        bool launch, mcStream_t stream, KernelDiag& diag) {
    if (cfg.op_kind == 30) {
        // W03 Paged GQA Decode: p_a=B, p_b=Hq, p_c=Hkv, p_d=page_size, p_e=max_blk,
        // p_f=split_mode (0=static, 1=dyn), p_g=split_param, p_h=total_req_splits (sum_r splits_r)
        const int total_req_splits = cfg.p_h;
        const int max_splits = (cfg.p_f == 0) ? cfg.p_g : 64;
        const int need_comb = (cfg.p_f == 1 || cfg.p_g > 1) ? 1 : 0;
        const int grid0 = total_req_splits * cfg.p_c;
        const int k_launches = need_comb ? 2 : 1;

        auto run_pg = [&](auto fn) -> int {
            if (resolve_diag_and_smem(fn, 256, grid0, 0, k_launches, diag) != 0) return -1;
            if (launch) {
                fn<<<dim3(grid0), dim3(256), 0, stream>>>(
                    static_cast<const std::uint16_t*>(slot->p0),
                    static_cast<const std::uint16_t*>(slot->p1),
                    static_cast<const std::uint16_t*>(slot->p2),
                    static_cast<const int*>(slot->p3),
                    static_cast<const int*>(slot->p4),
                    static_cast<std::uint16_t*>(slot->out),
                    static_cast<float2*>(slot->scratch0),
                    static_cast<float*>(slot->scratch1),
                    cfg.p_a, cfg.p_b, cfg.p_c, cfg.p_e, cfg.p_f, cfg.p_g, max_splits, need_comb);
                if (need_comb) {
                    const int total_rows = cfg.p_a * cfg.p_b;
                    const int grid1 = (total_rows + 1) / 2;
                    w03_split_kv_combine_kernel<<<dim3(grid1), dim3(128), 0, stream>>>(
                        static_cast<const float2*>(slot->scratch0),
                        static_cast<const float*>(slot->scratch1),
                        static_cast<const int*>(slot->p4),
                        static_cast<std::uint16_t*>(slot->out),
                        total_rows, cfg.p_b, cfg.p_d, cfg.p_f, cfg.p_g, max_splits);
                }
            }
            return 0;
        };
        if (cfg.p_d == 32) return run_pg(w03_paged_gqa_decode_kernel<32>);
        return run_pg(w03_paged_gqa_decode_kernel<16>);
    }

    if (cfg.op_kind == 31) {
        // W03 Standard GQA Flash: p_a=B, p_b=Hq, p_c=Hkv, p_d=Sq, p_e=Skv, p_f=split_kv, p_g=is_causal
        const int group_ratio = cfg.p_b / cfg.p_c;
        const int clamp_sq = (cfg.p_d < 64) ? cfg.p_d : 64;
        int heads_per_cta = 64 / clamp_sq;
        if (heads_per_cta > group_ratio) heads_per_cta = group_ratio;
        if (heads_per_cta < 1) heads_per_cta = 1;
        const int rows_per_ht = 64 / heads_per_cta;
        const int q_seq_tiles = (cfg.p_d + rows_per_ht - 1) / rows_per_ht;
        const int head_groups = cfg.p_b / heads_per_cta;
        const int grid0 = cfg.p_a * head_groups * q_seq_tiles * cfg.p_f;
        const int k_launches = (cfg.p_f > 1) ? 2 : 1;

        if (resolve_diag_and_smem(w03_gqa_flash_kernel, 256, grid0, 0, k_launches, diag) != 0) return -1;
        if (launch) {
            w03_gqa_flash_kernel<<<dim3(grid0), dim3(256), 0, stream>>>(
                static_cast<const std::uint16_t*>(slot->p0),
                static_cast<const std::uint16_t*>(slot->p1),
                static_cast<const std::uint16_t*>(slot->p2),
                static_cast<std::uint16_t*>(slot->out),
                static_cast<float2*>(slot->scratch0),
                static_cast<float*>(slot->scratch1),
                cfg.p_a, cfg.p_b, cfg.p_c, cfg.p_d, cfg.p_e, cfg.p_f, cfg.p_g);
            if (cfg.p_f > 1) {
                const int total_rows = cfg.p_a * cfg.p_b * cfg.p_d;
                const int grid1 = (total_rows + 1) / 2;
                w03_split_kv_combine_kernel<<<dim3(grid1), dim3(128), 0, stream>>>(
                    static_cast<const float2*>(slot->scratch0),
                    static_cast<const float*>(slot->scratch1),
                    nullptr,
                    static_cast<std::uint16_t*>(slot->out),
                    total_rows, cfg.p_b, 16, 0, cfg.p_f, cfg.p_f);
            }
        }
        return 0;
    }

    if (cfg.op_kind == 40) {
        // W04 Fixed Gather / Pointer Chase: p_a=ctas, p_b=hops, p_c=vocab_rows, p_d=is_chase, p_e=residency_lim (1)
        auto run_gc = [&](auto fn) -> int {
            if (resolve_diag_and_smem(fn, 64, cfg.p_a, cfg.p_e, 1, diag) != 0) return -1;
            if (launch) {
                fn<<<dim3(cfg.p_a), dim3(64), diag.dynamic_shared_bytes, stream>>>(
                    static_cast<const std::uint16_t*>(slot->p0),
                    static_cast<const int*>(slot->p1),
                    static_cast<const float*>(slot->p3),
                    static_cast<std::uint16_t*>(slot->out),
                    cfg.p_b, cfg.p_c, 0);
            }
            return 0;
        };
        if (cfg.p_d != 0) return run_gc(w04_fixed_gather_or_chase_kernel<true>);
        return run_gc(w04_fixed_gather_or_chase_kernel<false>);
    }

    if (cfg.op_kind == 41) {
        // W04 Gather-LayerNorm: p_a=rows, p_b=cols (256 or 2048), p_c=bag_len, p_d=block_threads (128 or 256)
        auto run_gln = [&](auto fn, int bt, int rows_per_cta) -> int {
            const int rgs = (cfg.p_a + rows_per_cta - 1) / rows_per_cta;
            const int grid0 = std::min(rgs, 104 * 8);
            if (resolve_diag_and_smem(fn, bt, grid0, 0, 1, diag) != 0) return -1;
            if (launch) {
                fn<<<dim3(grid0), dim3(bt), 0, stream>>>(
                    static_cast<const std::uint16_t*>(slot->p0),
                    static_cast<const int*>(slot->p1),
                    static_cast<const float*>(slot->p2),
                    static_cast<const float*>(slot->p3),
                    static_cast<std::uint16_t*>(slot->out),
                    cfg.p_a, cfg.p_c);
            }
            return 0;
        };
        if (cfg.p_b == 256) {
            if (cfg.p_d == 128) return run_gln(w04_gather_layernorm_kernel<128, 256>, 128, 2);
            return run_gln(w04_gather_layernorm_kernel<256, 256>, 256, 4);
        }
        if (cfg.p_b == 2048) {
            if (cfg.p_d == 256) return run_gln(w04_gather_layernorm_kernel<256, 2048>, 256, 1);
            return run_gln(w04_gather_layernorm_kernel<128, 2048>, 128, 1);
        }
        return -2;
    }

    if (cfg.op_kind == 42) {
        // W04 RMSNorm Broadcast: p_a=rows, p_b=cols (8192), p_d=block_threads (128 or 256), p_e=residency_lim, f_param=eps
        const int grid0 = std::min(cfg.p_a, 104 * 8);
        auto run_rms = [&](auto fn, int bt) -> int {
            if (resolve_diag_and_smem(fn, bt, grid0, cfg.p_e, 1, diag) != 0) return -1;
            if (launch) {
                fn<<<dim3(grid0), dim3(bt), diag.dynamic_shared_bytes, stream>>>(
                    static_cast<const std::uint16_t*>(slot->p0),
                    static_cast<const std::uint16_t*>(slot->p1),
                    static_cast<std::uint16_t*>(slot->out),
                    cfg.p_a, cfg.f_param, 0);
            }
            return 0;
        };
        if (cfg.p_d == 256) return run_rms(w04_rmsnorm_bcast_8192_kernel<256>, 256);
        return run_rms(w04_rmsnorm_bcast_8192_kernel<128>, 128);
    }

    if (cfg.op_kind == 50) {
        // W05 Active-Only Grouped MoE MMA: p_a=num_experts, p_b=N, p_c=K, p_d=tile_m, p_e=tile_n, p_f=active_m_tiles
        const int n_tiles = (cfg.p_b + cfg.p_e - 1) / cfg.p_e;
        const int grid0 = cfg.p_f * n_tiles;
        auto run_gmma = [&](auto fn) -> int {
            if (resolve_diag_and_smem(fn, 256, grid0, 0, 1, diag) != 0) return -1;
            if (launch) {
                fn<<<dim3(grid0), dim3(256), 0, stream>>>(
                    static_cast<const std::uint16_t*>(slot->p0),
                    static_cast<const std::uint16_t*>(slot->p1),
                    static_cast<const int*>(slot->p2),
                    static_cast<std::uint16_t*>(slot->out),
                    cfg.p_a, cfg.p_b, cfg.p_c);
            }
            return 0;
        };
        if (cfg.p_d <= 32 && cfg.p_e <= 64) return run_gmma(w05_grouped_mma_kernel<32, 64, 1, 4>);
        if (cfg.p_d <= 64 && cfg.p_e <= 64) return run_gmma(w05_grouped_mma_kernel<64, 64, 2, 2>);
        if (cfg.p_d <= 64) return run_gmma(w05_grouped_mma_kernel<64, 128, 2, 2>);
        return run_gmma(w05_grouped_mma_kernel<128, 128, 2, 2>);
    }

    if (cfg.op_kind == 51) {
        // W05 Active-Only Grouped MoE SIMT VFMA: p_a=num_experts, p_b=N, p_c=K, p_d=max_m_tile (2 or 8), p_f=active_m_tiles
        const int n_tiles = (cfg.p_b + 63) / 64;
        const int grid0 = cfg.p_f * n_tiles;
        auto run_gsimt = [&](auto fn) -> int {
            if (resolve_diag_and_smem(fn, 128, grid0, 0, 1, diag) != 0) return -1;
            if (launch) {
                fn<<<dim3(grid0), dim3(128), 0, stream>>>(
                    static_cast<const std::uint16_t*>(slot->p0),
                    static_cast<const std::uint16_t*>(slot->p1),
                    static_cast<const int*>(slot->p2),
                    static_cast<std::uint16_t*>(slot->out),
                    cfg.p_a, cfg.p_b, cfg.p_c);
            }
            return 0;
        };
        if (cfg.p_d <= 2) return run_gsimt(w05_grouped_simt_kernel<2>);
        return run_gsimt(w05_grouped_simt_kernel<8>);
    }

    if (cfg.op_kind == 52) {
        // W05 MoE Top-K SwiGLU Combine: p_a=tokens, p_b=top_k, p_c=cols, p_d=strategy (0=serial_w4, 1=2d_shfl)
        if (cfg.p_d == 0) {
            const int total_vec_tasks = cfg.p_a * (cfg.p_c / 8);
            const int cta_tasks = (total_vec_tasks + 255) / 256;
            const int grid0 = std::min(cta_tasks, 104 * 8);
            if (resolve_diag_and_smem(w05_moe_combine_serial_kernel, 256, grid0, 0, 1, diag) != 0) return -1;
            if (launch) {
                w05_moe_combine_serial_kernel<<<dim3(grid0), dim3(256), 0, stream>>>(
                    static_cast<const std::uint16_t*>(slot->p0),
                    static_cast<const std::uint16_t*>(slot->p1),
                    static_cast<const int*>(slot->p2),
                    static_cast<const float*>(slot->p3),
                    static_cast<std::uint16_t*>(slot->out),
                    cfg.p_a, cfg.p_b, cfg.p_c);
            }
            return 0;
        } else {
            auto run_2d = [&](auto fn, int e_lanes) -> int {
                const int c_lanes_cta = 256 / e_lanes;
                const int col_tiles = ((cfg.p_c / 8) + c_lanes_cta - 1) / c_lanes_cta;
                const int grid0 = std::min(cfg.p_a * col_tiles, 104 * 8);
                if (resolve_diag_and_smem(fn, 256, grid0, 0, 1, diag) != 0) return -1;
                if (launch) {
                    fn<<<dim3(grid0), dim3(256), 0, stream>>>(
                        static_cast<const std::uint16_t*>(slot->p0),
                        static_cast<const std::uint16_t*>(slot->p1),
                        static_cast<const int*>(slot->p2),
                        static_cast<const float*>(slot->p3),
                        static_cast<std::uint16_t*>(slot->out),
                        cfg.p_a, cfg.p_b, cfg.p_c);
                }
                return 0;
            };
            if (cfg.p_b <= 2) return run_2d(w05_moe_combine_2d_shfl_kernel<2>, 2);
            return run_2d(w05_moe_combine_2d_shfl_kernel<8>, 8);
        }
    }

    return -2;
}

}  // namespace w35

extern "C" {

int w35_query_diag(const w35::GenericOpConfig* cfg, w35::KernelDiag* out_diag) {
    return w35::dispatch_w35(*cfg, nullptr, false, nullptr, *out_diag);
}

int w35_launch_once(const w35::GenericOpConfig* cfg, const w35::GenericSlotPtrs* slot) {
    w35::KernelDiag diag{};
    int rc = w35::dispatch_w35(*cfg, slot, true, nullptr, diag);
    if (rc != 0) return rc;
    W35_CHECK(mcGetLastError());
    W35_CHECK(mcDeviceSynchronize());
    return 0;
}

int w35_measure_block(const w35::GenericOpConfig* cfg,
                      const w35::GenericSlotPtrs* ring_slots,
                      int ring_size,
                      int* cursor_io,
                      int warmup_reps,
                      int timed_reps,
                      int batch_b,
                      double* out_body_us,
                      double* out_full_us) {
    if (ring_size < 1 || timed_reps < 1 || batch_b < 1) return -3;

    mcStream_t stream = nullptr;
    W35_CHECK(mcStreamCreate(&stream));
    mcEvent_t ev_start = nullptr, ev_stop = nullptr;
    W35_CHECK(mcEventCreate(&ev_start));
    W35_CHECK(mcEventCreate(&ev_stop));

    w35::KernelDiag diag{};
    int cur = *cursor_io;

    for (int w = 0; w < warmup_reps; ++w) {
        int rc = w35::dispatch_w35(*cfg, &ring_slots[cur % ring_size], true, stream, diag);
        if (rc != 0) return rc;
        ++cur;
    }
    W35_CHECK(mcGetLastError());
    W35_CHECK(mcStreamSynchronize(stream));

    // Stream-amortized batched timing (`T_body_us`): zero intra-batch events!
    for (int r = 0; r < timed_reps; ++r) {
        W35_CHECK(mcStreamSynchronize(stream));
        W35_CHECK(mcEventRecord(ev_start, stream));
        for (int b = 0; b < batch_b; ++b) {
            w35::dispatch_w35(*cfg, &ring_slots[cur % ring_size], true, stream, diag);
            ++cur;
        }
        W35_CHECK(mcEventRecord(ev_stop, stream));
        W35_CHECK(mcEventSynchronize(ev_stop));
        float ms = 0.0f;
        W35_CHECK(mcEventElapsedTime(&ms, ev_start, ev_stop));
        out_body_us[r] = (static_cast<double>(ms) * 1000.0) / static_cast<double>(batch_b);
    }

    // Isolated single-launch timing (`T_full_us`) across rotating cold slots
    for (int r = 0; r < timed_reps; ++r) {
        W35_CHECK(mcStreamSynchronize(stream));
        W35_CHECK(mcEventRecord(ev_start, stream));
        w35::dispatch_w35(*cfg, &ring_slots[cur % ring_size], true, stream, diag);
        ++cur;
        W35_CHECK(mcEventRecord(ev_stop, stream));
        W35_CHECK(mcEventSynchronize(ev_stop));
        float ms = 0.0f;
        W35_CHECK(mcEventElapsedTime(&ms, ev_start, ev_stop));
        out_full_us[r] = static_cast<double>(ms) * 1000.0;
    }

    *cursor_io = cur;
    W35_CHECK(mcEventDestroy(ev_start));
    W35_CHECK(mcEventDestroy(ev_stop));
    W35_CHECK(mcStreamDestroy(stream));
    return 0;
}

}  // extern "C"
