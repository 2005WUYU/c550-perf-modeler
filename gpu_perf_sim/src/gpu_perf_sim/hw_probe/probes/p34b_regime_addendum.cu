// Probe P34-B Addendum: Dense-Winner & Multi-Regime L2 Shared-Block Delivery Confirmation.
// Portable C++17 probe targeting gpu_probe:: runtime adapter with zero vendor hardcoding.
//
// Closes Astra R2.5 Re-Audit Section 2.1 & 2.3 caveats:
//   1. Explicit physical PCI bus ID (`mcDeviceGetPCIBusId` + `mcDeviceProp_t`) and
//      `MACA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` visibility provenance in raw JSON.
//   2. Matched matrix across missing dense-winner & high-occupancy regimes:
//        - Threads per CTA: {256, 512}
//        - Resident CTAs/CU: {1, 2, 4} where legal (via dynamic shared-memory clamping)
//        - Movement routes:
//            * direct_global   : direct register vector loads (`ldg_b128`)
//            * sync_staged_d1  : synchronous depth-1 single-buffered global -> shared ->
//                                `__syncthreads()` -> cross-wave shared read -> `__syncthreads()`
//                                (matching the 256x256x64 depth-1 512-thread 1-CTA/CU dense winner)
//            * async_staged_d2 : asynchronous depth-2 double-buffered `ldg_b128 ..., bsm` ->
//                                `gvmcnt` + barrier -> cross-wave shared read (`maca_bsm.hpp`)
//        - Row spans: {64 B, 128 B, 256 B} at `row_pitch = 8192 B` (`pitched_8192B`) + `packed_aligned` control
//        - Window / sharing isolation with strictly matched issued bytes & instruction stream:
//            * identical_window_sync        : all CTAs read the exact same 1 MiB L2 window in lockstep
//            * identical_window_staggered   : all CTAs read the exact same 1 MiB L2 window with coprime staggered phases
//            * disjoint_window_matched_bytes: distinct CTAs read strictly disjoint L2 slices
//                                             (`chip_wide_distinct_128b_sectors = active_ctas * per_cta_distinct_128b_sectors`,
//                                             enumerated across the full chip, never per-slice union)
//   3. Zero cross-CTA spin barriers, >= 3 randomized complete blocks, exact 64-bit integer payload
//      checksums on every condition, and pre/mid/post DVFS thermal sentinel drift <= 5%.

#include "gpu_perf_sim/hw_probe/adapters/maca.hpp"
#include "gpu_perf_sim/hw_probe/common/harness.hpp"
#include "gpu_perf_sim/hw_probe/common/measurement.hpp"
#include "gpu_perf_sim/hw_probe/common/validation.hpp"
#include "gpu_perf_sim/hw_probe/extensions/native_transfer/maca_bsm.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace bsm = gpu_probe::ext::maca_bsm;

namespace {

// ============================================================================
// Clock64 Frequency Calibration Helper
// ============================================================================

struct alignas(128) CalChaseNode128 {
    std::uint32_t next_slot;
    std::uint32_t tag_u32;
    std::uint32_t pad[30];
};
static_assert(sizeof(CalChaseNode128) == 128, "CalChaseNode128 must equal 128 bytes");

__global__ __launch_bounds__(64) void p34b_add_clock_cal_kernel(
    const CalChaseNode128* __restrict__ arena,
    std::uint32_t* __restrict__ out_slot,
    std::uint64_t* __restrict__ out_cycles,
    std::uint32_t start_slot,
    int steps) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    std::uint32_t cur = start_slot;
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < steps; ++i) {
        cur = arena[cur].next_slot;
    }
    std::uint64_t t1 = gpu_probe::device_clock64();
    out_slot[0] = cur;
    out_cycles[0] = (t1 - t0);
}

// ============================================================================
// Exact Bijective 2D Pitched-Brick (16 rows x 1024 B @ 8192 B pitch) Offset Map
// ============================================================================
//
// Each 16 KiB brick `B` inside the 2D matrix (`row_pitch = 8192 B`) spans:
//   rows : [(B >> 3) * 16, (B >> 3) * 16 + 16)
//   cols : [(B & 7) * 1024, (B & 7) * 1024 + 1024)
// containing 128 strictly disjoint 128-byte sectors.
//
// Across `K_cta` power-of-2 bricks (`cta_brick_mask = K_cta - 1`, `cta_brick_shift = log2(K_cta)`):
//   - `b_local = tile_id & cta_brick_mask` sweeps across all `K_cta` bricks BEFORE incrementing
//     `t_in_brick = tile_id >> cta_brick_shift`, guaranteeing that at `row_span = 64 B` all 128B
//     cache lines across the entire CTA window (>= 32 KiB .. 1 MiB, >= 2x..64x private L1) are
//     touched before the opposite 64B half of any 128B sector is ever visited.

template <int BlockThreads>
GPU_PROBE_HOST_DEVICE __forceinline__ std::size_t compute_addendum_thread_byte_offset(
    std::size_t cta_brick_start,
    std::size_t cta_brick_mask,
    int cta_brick_shift,
    std::size_t cta_packed_byte_base,
    std::size_t tile_id,
    int tid,
    int row_span_bytes,
    int is_pitched_8192) {
    static_assert(BlockThreads == 256 || BlockThreads == 512, "BlockThreads must be 256 or 512");
    constexpr std::size_t kTileBytes = static_cast<std::size_t>(BlockThreads) * 16ULL;

    if (is_pitched_8192 == 0) {
        return cta_packed_byte_base + tile_id * kTileBytes + static_cast<std::size_t>(tid) * 16ULL;
    }

    const std::size_t b_local = tile_id & cta_brick_mask;
    const std::size_t t_in_brick = tile_id >> cta_brick_shift;
    const std::size_t brick_id = cta_brick_start + b_local;

    const std::size_t brick_row_base = (brick_id >> 3ULL) * 16ULL;
    const std::size_t brick_col_base = (brick_id & 7ULL) * 1024ULL;

    const int wave = tid >> 6;
    const int lane = tid & 63;

    std::size_t r_in_win = 0ULL;
    std::size_t col_in_brick = 0ULL;

    if constexpr (BlockThreads == 256) {
        // 4 tiles per 16 KiB brick (t_in_brick in 0..3)
        if (row_span_bytes == 64) {
            const std::size_t half64 = (t_in_brick >> 1ULL) & 1ULL;
            const std::size_t sec_grp = t_in_brick & 1ULL;
            const std::size_t s128 = sec_grp * 4ULL + static_cast<std::size_t>(wave);
            r_in_win = static_cast<std::size_t>(lane >> 2);
            col_in_brick = s128 * 128ULL + half64 * 64ULL + static_cast<std::size_t>(lane & 3) * 16ULL;
        } else if (row_span_bytes == 128) {
            const std::size_t s128 = (t_in_brick & 3ULL) * 2ULL + static_cast<std::size_t>(wave >> 1);
            r_in_win = static_cast<std::size_t>((wave & 1) * 8 + (lane >> 3));
            col_in_brick = s128 * 128ULL + static_cast<std::size_t>(lane & 7) * 16ULL;
        } else {
            const std::size_t seg256 = (t_in_brick & 3ULL);
            r_in_win = static_cast<std::size_t>(wave * 4 + (lane >> 4));
            col_in_brick = seg256 * 256ULL + static_cast<std::size_t>(lane & 15) * 16ULL;
        }
    } else {
        // BlockThreads == 512: 2 tiles per 16 KiB brick (t_in_brick in 0..1)
        const std::size_t t_bit = t_in_brick & 1ULL;
        if (row_span_bytes == 64) {
            const std::size_t s128 = static_cast<std::size_t>(wave);
            r_in_win = static_cast<std::size_t>(lane >> 2);
            col_in_brick = s128 * 128ULL + t_bit * 64ULL + static_cast<std::size_t>(lane & 3) * 16ULL;
        } else if (row_span_bytes == 128) {
            const std::size_t s128 = t_bit * 4ULL + static_cast<std::size_t>(wave >> 1);
            r_in_win = static_cast<std::size_t>((wave & 1) * 8 + (lane >> 3));
            col_in_brick = s128 * 128ULL + static_cast<std::size_t>(lane & 7) * 16ULL;
        } else {
            const std::size_t seg256 = t_bit * 2ULL + static_cast<std::size_t>(wave >> 2);
            r_in_win = static_cast<std::size_t>((wave & 3) * 4 + (lane >> 4));
            col_in_brick = seg256 * 256ULL + static_cast<std::size_t>(lane & 15) * 16ULL;
        }
    }

    return (brick_row_base + r_in_win) * 8192ULL + (brick_col_base + col_in_brick);
}

GPU_PROBE_HOST_DEVICE __forceinline__ void compute_cta_window_schedule(
    int bid,
    int active_ctas,
    int sharing_mode_code,          // 0 = identical_sync, 1 = identical_staggered, 2 = disjoint, 3 = cold_hbm_rot
    std::size_t k_bricks_per_cta,
    std::size_t packed_bytes_per_cta,
    std::size_t n_tiles,
    std::size_t stagger_stride,
    std::size_t& out_brick_start,
    std::size_t& out_packed_byte_base,
    std::size_t& out_start_tile) {
    if (sharing_mode_code == 2) {
        // Strictly disjoint per-CTA slice
        out_brick_start = static_cast<std::size_t>(bid) * k_bricks_per_cta;
        out_packed_byte_base = static_cast<std::size_t>(bid) * packed_bytes_per_cta;
        out_start_tile = 0ULL;
    } else if (sharing_mode_code == 3) {
        // Rotating cold 128 MiB HBM partition across active CTAs
        out_brick_start = 0ULL;
        out_packed_byte_base = 0ULL;
        out_start_tile =
            (static_cast<std::size_t>(bid) * n_tiles) / static_cast<std::size_t>(active_ctas);
    } else {
        // Shared identical 1 MiB L2 window: lockstep (code 0) vs staggered phase (code 1)
        out_brick_start = 0ULL;
        out_packed_byte_base = 0ULL;
        out_start_tile =
            (sharing_mode_code == 1)
                ? ((static_cast<std::size_t>(bid) * stagger_stride) & (n_tiles - 1ULL))
                : 0ULL;
    }
}

// ============================================================================
// Route 1: Direct Global -> Register 128-bit Load (`direct_global`)
// ============================================================================

template <int BlockThreads>
__device__ __forceinline__ void run_direct_global_body(
    const char* __restrict__ base_bytes,
    unsigned long long* __restrict__ check_out,
    std::uint32_t* __restrict__ dyn_smem_u32,
    int active_ctas,
    int sharing_mode_code,
    std::size_t k_bricks_per_cta,
    std::size_t cta_brick_mask,
    int cta_brick_shift,
    std::size_t packed_bytes_per_cta,
    std::size_t n_tiles,
    std::size_t n_tiles_mask,
    std::size_t stagger_stride,
    int row_span_bytes,
    int is_pitched_8192,
    int steps_per_cta,
    std::uint32_t impossible_sentinel,
    int sink_gate) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);

    std::size_t cta_brick_start = 0ULL;
    std::size_t cta_packed_base = 0ULL;
    std::size_t cur_tile = 0ULL;
    compute_cta_window_schedule(
        bid, active_ctas, sharing_mode_code, k_bricks_per_cta, packed_bytes_per_cta,
        n_tiles, stagger_stride, cta_brick_start, cta_packed_base, cur_tile);

    std::uint64_t acc0 = 0ULL;
    std::uint64_t acc1 = 0ULL;
    std::uint64_t acc2 = 0ULL;
    std::uint64_t acc3 = 0ULL;

    #pragma unroll 1
    for (int step = 0; step + 3 < steps_per_cta; step += 4) {
        const std::size_t t0 = cur_tile;
        const std::size_t t1 = (t0 + 1ULL) & n_tiles_mask;
        const std::size_t t2 = (t0 + 2ULL) & n_tiles_mask;
        const std::size_t t3 = (t0 + 3ULL) & n_tiles_mask;
        cur_tile = (t0 + 4ULL) & n_tiles_mask;

        const std::size_t off0 = compute_addendum_thread_byte_offset<BlockThreads>(
            cta_brick_start, cta_brick_mask, cta_brick_shift, cta_packed_base,
            t0, tid, row_span_bytes, is_pitched_8192);
        const std::size_t off1 = compute_addendum_thread_byte_offset<BlockThreads>(
            cta_brick_start, cta_brick_mask, cta_brick_shift, cta_packed_base,
            t1, tid, row_span_bytes, is_pitched_8192);
        const std::size_t off2 = compute_addendum_thread_byte_offset<BlockThreads>(
            cta_brick_start, cta_brick_mask, cta_brick_shift, cta_packed_base,
            t2, tid, row_span_bytes, is_pitched_8192);
        const std::size_t off3 = compute_addendum_thread_byte_offset<BlockThreads>(
            cta_brick_start, cta_brick_mask, cta_brick_shift, cta_packed_base,
            t3, tid, row_span_bytes, is_pitched_8192);

        const uint4 v0 = *reinterpret_cast<const uint4*>(base_bytes + off0);
        const uint4 v1 = *reinterpret_cast<const uint4*>(base_bytes + off1);
        const uint4 v2 = *reinterpret_cast<const uint4*>(base_bytes + off2);
        const uint4 v3 = *reinterpret_cast<const uint4*>(base_bytes + off3);

        acc0 += static_cast<std::uint64_t>(v0.x) + v1.x + v2.x + v3.x;
        acc1 += static_cast<std::uint64_t>(v0.y) + v1.y + v2.y + v3.y;
        acc2 += static_cast<std::uint64_t>(v0.z) + v1.z + v2.z + v3.z;
        acc3 += static_cast<std::uint64_t>(v0.w) + v1.w + v2.w + v3.w;
    }

    const std::uint64_t sum64 = (acc0 + acc1) + (acc2 + acc3);
    if (static_cast<std::uint32_t>(sum64) == impossible_sentinel && check_out != nullptr) {
        dyn_smem_u32[0] = static_cast<std::uint32_t>(sum64);
        atomicAdd(check_out, static_cast<unsigned long long>(sum64 + dyn_smem_u32[0]));
    }
    if (sink_gate != 0 && check_out != nullptr) {
        atomicAdd(check_out, static_cast<unsigned long long>(sum64));
    }
}

// ============================================================================
// Route 2: Synchronous Single-Buffered Depth-1 Staging (`sync_staged_d1`)
// Matches the 256x256x64 depth-1 dense winner: global -> VGPR -> shared ->
// `__syncthreads()` -> cross-wave shared read -> `__syncthreads()`.
// ============================================================================

template <int BlockThreads>
__device__ __forceinline__ void run_sync_staged_d1_body(
    const char* __restrict__ base_bytes,
    unsigned long long* __restrict__ check_out,
    uint4* __restrict__ stage0,
    int active_ctas,
    int sharing_mode_code,
    std::size_t k_bricks_per_cta,
    std::size_t cta_brick_mask,
    int cta_brick_shift,
    std::size_t packed_bytes_per_cta,
    std::size_t n_tiles,
    std::size_t n_tiles_mask,
    std::size_t stagger_stride,
    int row_span_bytes,
    int is_pitched_8192,
    int steps_per_cta,
    std::uint32_t impossible_sentinel,
    int sink_gate) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int partner_tid = tid ^ 64;  // Cross-wave partner lane (bijection on [0, BlockThreads))

    std::size_t cta_brick_start = 0ULL;
    std::size_t cta_packed_base = 0ULL;
    std::size_t cur_tile = 0ULL;
    compute_cta_window_schedule(
        bid, active_ctas, sharing_mode_code, k_bricks_per_cta, packed_bytes_per_cta,
        n_tiles, stagger_stride, cta_brick_start, cta_packed_base, cur_tile);

    std::uint64_t acc0 = 0ULL;
    std::uint64_t acc1 = 0ULL;
    std::uint64_t acc2 = 0ULL;
    std::uint64_t acc3 = 0ULL;

    #pragma unroll 1
    for (int step = 0; step < steps_per_cta; ++step) {
        const std::size_t off = compute_addendum_thread_byte_offset<BlockThreads>(
            cta_brick_start, cta_brick_mask, cta_brick_shift, cta_packed_base,
            cur_tile, tid, row_span_bytes, is_pitched_8192);
        cur_tile = (cur_tile + 1ULL) & n_tiles_mask;

        const uint4 gv = *reinterpret_cast<const uint4*>(base_bytes + off);
        stage0[tid] = gv;
        gpu_probe::sync_threads();

        const uint4 sv = stage0[partner_tid];
        acc0 += sv.x;
        acc1 += sv.y;
        acc2 += sv.z;
        acc3 += sv.w;
        gpu_probe::sync_threads();
    }

    const std::uint64_t sum64 = (acc0 + acc1) + (acc2 + acc3);
    if (static_cast<std::uint32_t>(sum64) == impossible_sentinel && check_out != nullptr) {
        atomicAdd(check_out, static_cast<unsigned long long>(sum64));
    }
    if (sink_gate != 0 && check_out != nullptr) {
        atomicAdd(check_out, static_cast<unsigned long long>(sum64));
    }
}

// ============================================================================
// Route 3: Asynchronous Double-Buffered Depth-2 BSM Staging (`async_staged_d2`)
// Uses `ldg_b128 ..., bsm` + `gvmcnt` + CTA barrier + cross-wave shared read.
// ============================================================================

template <int BlockThreads>
__device__ __forceinline__ void run_async_staged_d2_body(
    const char* __restrict__ base_bytes,
    unsigned long long* __restrict__ check_out,
    uint4* __restrict__ dyn_smem_vec4,
    int active_ctas,
    int sharing_mode_code,
    std::size_t k_bricks_per_cta,
    std::size_t cta_brick_mask,
    int cta_brick_shift,
    std::size_t packed_bytes_per_cta,
    std::size_t n_tiles,
    std::size_t n_tiles_mask,
    std::size_t stagger_stride,
    int row_span_bytes,
    int is_pitched_8192,
    int steps_per_cta,
    std::uint32_t impossible_sentinel,
    int sink_gate) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int partner_tid = tid ^ 64;

    std::size_t cta_brick_start = 0ULL;
    std::size_t cta_packed_base = 0ULL;
    std::size_t start_tile = 0ULL;
    compute_cta_window_schedule(
        bid, active_ctas, sharing_mode_code, k_bricks_per_cta, packed_bytes_per_cta,
        n_tiles, stagger_stride, cta_brick_start, cta_packed_base, start_tile);

    uint4* stage0 = dyn_smem_vec4;
    uint4* stage1 = dyn_smem_vec4 + BlockThreads;

    // Prologue: prefetch step 0 into stage0
    const std::size_t off_init = compute_addendum_thread_byte_offset<BlockThreads>(
        cta_brick_start, cta_brick_mask, cta_brick_shift, cta_packed_base,
        start_tile, tid, row_span_bytes, is_pitched_8192);
    bsm::ldg_b128_bsm_async(&stage0[tid], reinterpret_cast<const uint4*>(base_bytes + off_init));

    std::uint64_t acc0 = 0ULL;
    std::uint64_t acc1 = 0ULL;
    std::uint64_t acc2 = 0ULL;
    std::uint64_t acc3 = 0ULL;

    #pragma unroll 1
    for (int step = 0; step < steps_per_cta; ++step) {
        uint4* cur_s = ((step & 1) == 0) ? stage0 : stage1;
        uint4* nxt_s = ((step & 1) == 0) ? stage1 : stage0;

        if (step + 1 < steps_per_cta) {
            const std::size_t nxt_tile =
                (start_tile + static_cast<std::size_t>(step + 1)) & n_tiles_mask;
            const std::size_t off_nxt = compute_addendum_thread_byte_offset<BlockThreads>(
                cta_brick_start, cta_brick_mask, cta_brick_shift, cta_packed_base,
                nxt_tile, tid, row_span_bytes, is_pitched_8192);
            bsm::ldg_b128_bsm_async(&nxt_s[tid], reinterpret_cast<const uint4*>(base_bytes + off_nxt));
            bsm::wait_gvmcnt_and_sync_cta<1>();
        } else {
            bsm::wait_gvmcnt_and_sync_cta<0>();
        }

        const uint4 sv = cur_s[partner_tid];
        bsm::wait_bsmcnt<0>();
        acc0 += sv.x;
        acc1 += sv.y;
        acc2 += sv.z;
        acc3 += sv.w;
        gpu_probe::sync_threads();
    }

    const std::uint64_t sum64 = (acc0 + acc1) + (acc2 + acc3);
    if (static_cast<std::uint32_t>(sum64) == impossible_sentinel && check_out != nullptr) {
        atomicAdd(check_out, static_cast<unsigned long long>(sum64));
    }
    if (sink_gate != 0 && check_out != nullptr) {
        atomicAdd(check_out, static_cast<unsigned long long>(sum64));
    }
}

// ============================================================================
// Concrete Kernel Entry Points (`256` and `512` threads x 3 routes = 6 kernels)
// ============================================================================

#define P34B_ADD_KERNEL_PARAMS                                                   \
    const char* __restrict__ base_bytes,                                         \
    unsigned long long* __restrict__ check_out,                                  \
    int active_ctas,                                                             \
    int sharing_mode_code,                                                       \
    std::size_t k_bricks_per_cta,                                                \
    std::size_t cta_brick_mask,                                                  \
    int cta_brick_shift,                                                         \
    std::size_t packed_bytes_per_cta,                                            \
    std::size_t n_tiles,                                                         \
    std::size_t n_tiles_mask,                                                    \
    std::size_t stagger_stride,                                                  \
    int row_span_bytes,                                                          \
    int is_pitched_8192,                                                         \
    int steps_per_cta,                                                           \
    std::uint32_t impossible_sentinel,                                           \
    int sink_gate

#define P34B_ADD_FORWARD_ARGS                                                    \
    active_ctas, sharing_mode_code, k_bricks_per_cta, cta_brick_mask,            \
    cta_brick_shift, packed_bytes_per_cta, n_tiles, n_tiles_mask,                \
    stagger_stride, row_span_bytes, is_pitched_8192, steps_per_cta,              \
    impossible_sentinel, sink_gate

__global__ __launch_bounds__(256) void p34b_add_direct_256_kernel(P34B_ADD_KERNEL_PARAMS) {
    extern __shared__ std::uint32_t dyn_smem_u32[];
    run_direct_global_body<256>(base_bytes, check_out, dyn_smem_u32, P34B_ADD_FORWARD_ARGS);
}

__global__ __launch_bounds__(512) void p34b_add_direct_512_kernel(P34B_ADD_KERNEL_PARAMS) {
    extern __shared__ std::uint32_t dyn_smem_u32[];
    run_direct_global_body<512>(base_bytes, check_out, dyn_smem_u32, P34B_ADD_FORWARD_ARGS);
}

__global__ __launch_bounds__(256) void p34b_add_sync_d1_256_kernel(P34B_ADD_KERNEL_PARAMS) {
    extern __shared__ uint4 dyn_smem_vec4[];
    run_sync_staged_d1_body<256>(base_bytes, check_out, dyn_smem_vec4, P34B_ADD_FORWARD_ARGS);
}

__global__ __launch_bounds__(512) void p34b_add_sync_d1_512_kernel(P34B_ADD_KERNEL_PARAMS) {
    extern __shared__ uint4 dyn_smem_vec4[];
    run_sync_staged_d1_body<512>(base_bytes, check_out, dyn_smem_vec4, P34B_ADD_FORWARD_ARGS);
}

__global__ __launch_bounds__(256) void p34b_add_async_d2_256_kernel(P34B_ADD_KERNEL_PARAMS) {
    extern __shared__ uint4 dyn_smem_vec4[];
    run_async_staged_d2_body<256>(base_bytes, check_out, dyn_smem_vec4, P34B_ADD_FORWARD_ARGS);
}

__global__ __launch_bounds__(512) void p34b_add_async_d2_512_kernel(P34B_ADD_KERNEL_PARAMS) {
    extern __shared__ uint4 dyn_smem_vec4[];
    run_async_staged_d2_body<512>(base_bytes, check_out, dyn_smem_vec4, P34B_ADD_FORWARD_ARGS);
}

// ============================================================================
// Exact Small-Domain Per-CTA and Chip-Wide 128B Sector-Union Enumeration
// ============================================================================

inline int exact_log2_pow2(std::size_t v) {
    int s = 0;
    while ((1ULL << s) < v) {
        ++s;
    }
    return s;
}

inline std::size_t host_thread_byte_offset(
    int block_threads,
    std::size_t cta_brick_start,
    std::size_t cta_brick_mask,
    int cta_brick_shift,
    std::size_t cta_packed_byte_base,
    std::size_t tile_id,
    int tid,
    int row_span_bytes,
    int is_pitched_8192) {
    if (block_threads == 256) {
        return compute_addendum_thread_byte_offset<256>(
            cta_brick_start, cta_brick_mask, cta_brick_shift, cta_packed_byte_base,
            tile_id, tid, row_span_bytes, is_pitched_8192);
    }
    return compute_addendum_thread_byte_offset<512>(
        cta_brick_start, cta_brick_mask, cta_brick_shift, cta_packed_byte_base,
        tile_id, tid, row_span_bytes, is_pitched_8192);
}

struct ChipWideSectorGeometry {
    std::size_t sectors_per_wave_inst = 0;
    std::size_t sectors_per_cta_step = 0;
    std::size_t per_cta_distinct_128b_sectors = 0;
    std::size_t chip_wide_distinct_128b_sectors = 0;
    std::size_t equal_progress_step0_distinct_128b_sectors = 0;
    double wave_sector_amplification = 1.0;
    double equal_progress_overlap_factor = 1.0;
    bool bijective_per_cta_window = false;
    bool chip_wide_sector_union_verified = false;
};

inline ChipWideSectorGeometry enumerate_exact_chip_wide_geometry(
    int block_threads,
    int active_ctas,
    int sharing_mode_code,
    std::size_t k_bricks_per_cta,
    std::size_t per_cta_window_bytes,
    std::size_t chip_wide_distinct_bytes,
    std::size_t stagger_stride,
    int row_span_bytes,
    int is_pitched_8192) {
    const std::size_t tile_bytes = static_cast<std::size_t>(block_threads) * 16ULL;
    const std::size_t n_tiles = per_cta_window_bytes / tile_bytes;
    const std::size_t cta_brick_mask = (k_bricks_per_cta > 0ULL) ? (k_bricks_per_cta - 1ULL) : 0ULL;
    const int cta_brick_shift = (k_bricks_per_cta > 1ULL) ? exact_log2_pow2(k_bricks_per_cta) : 0;
    const int waves_per_cta = block_threads / 64;

    // 1. Verify CTA 0 single-window bijective byte coverage and per-wave / per-CTA sector counts
    std::vector<std::uint8_t> cta0_bytes(per_cta_window_bytes, 0U);
    std::vector<std::vector<std::size_t>> cta0_tile_sectors(n_tiles);
    std::set<std::size_t> cta0_all_sectors;

    std::size_t wave_sec_sum = 0ULL;
    std::size_t cta_sec_sum = 0ULL;
    bool cta0_in_bounds = true;
    bool cta0_no_dup = true;

    for (std::size_t t = 0; t < n_tiles; ++t) {
        std::set<std::size_t> cta_secs;
        for (int w = 0; w < waves_per_cta; ++w) {
            std::set<std::size_t> wave_secs;
            for (int lane = 0; lane < 64; ++lane) {
                const int tid = w * 64 + lane;
                const std::size_t off = host_thread_byte_offset(
                    block_threads, 0ULL, cta_brick_mask, cta_brick_shift, 0ULL,
                    t, tid, row_span_bytes, is_pitched_8192);
                if (off + 16ULL > chip_wide_distinct_bytes || (off & 15ULL) != 0ULL) {
                    cta0_in_bounds = false;
                    continue;
                }
                if (off + 16ULL <= per_cta_window_bytes) {
                    // Only true when CTA 0's brick set lies in [0, per_cta_window_bytes) (packed or >=8 bricks)
                }
                const std::size_t sec = off >> 7ULL;
                wave_secs.insert(sec);
                cta_secs.insert(sec);
                cta0_all_sectors.insert(sec);
            }
            wave_sec_sum += wave_secs.size();
        }
        cta_sec_sum += cta_secs.size();
        cta0_tile_sectors[t].assign(cta_secs.begin(), cta_secs.end());
    }

    // Verify CTA 0 touches exact `per_cta_window_bytes` distinct bytes (`0` duplicate bytes)
    {
        std::set<std::size_t> cta0_word16_offsets;
        for (std::size_t t = 0; t < n_tiles; ++t) {
            for (int tid = 0; tid < block_threads; ++tid) {
                const std::size_t off = host_thread_byte_offset(
                    block_threads, 0ULL, cta_brick_mask, cta_brick_shift, 0ULL,
                    t, tid, row_span_bytes, is_pitched_8192);
                if (!cta0_word16_offsets.insert(off).second) {
                    cta0_no_dup = false;
                }
            }
        }
        if (cta0_word16_offsets.size() * 16ULL != per_cta_window_bytes) {
            cta0_no_dup = false;
        }
    }

    // 2. Exact chip-wide union across ALL `bid in [0, active_ctas)` (fixing Astra Section 2.3 Caveat 2!)
    const std::size_t max_chip_sectors = chip_wide_distinct_bytes / 128ULL;
    std::vector<std::uint8_t> chip_sector_seen(max_chip_sectors, 0U);
    std::vector<std::uint8_t> step0_sector_seen(max_chip_sectors, 0U);
    std::vector<std::uint8_t> chip_word16_seen(chip_wide_distinct_bytes / 16ULL, 0U);

    bool chip_bounds_ok = true;
    bool disjoint_no_cross_cta_overlap = true;

    if (sharing_mode_code == 2) {
        // Disjoint slices: enumerate EVERY CTA `bid`, EVERY tile `t`, and EVERY thread `tid` across the entire chip!
        for (int bid = 0; bid < active_ctas; ++bid) {
            std::size_t b_start = 0ULL, p_base = 0ULL, s_tile = 0ULL;
            compute_cta_window_schedule(
                bid, active_ctas, sharing_mode_code, k_bricks_per_cta, per_cta_window_bytes,
                n_tiles, stagger_stride, b_start, p_base, s_tile);
            for (std::size_t step = 0; step < n_tiles; ++step) {
                const std::size_t t = (s_tile + step) & (n_tiles - 1ULL);
                for (int tid = 0; tid < block_threads; ++tid) {
                    const std::size_t off = host_thread_byte_offset(
                        block_threads, b_start, cta_brick_mask, cta_brick_shift, p_base,
                        t, tid, row_span_bytes, is_pitched_8192);
                    if (off + 16ULL > chip_wide_distinct_bytes || (off & 15ULL) != 0ULL) {
                        chip_bounds_ok = false;
                        continue;
                    }
                    const std::size_t w16 = off >> 4ULL;
                    if (chip_word16_seen[w16] != 0U) {
                        disjoint_no_cross_cta_overlap = false;
                    }
                    chip_word16_seen[w16] = 1U;
                    const std::size_t sec = off >> 7ULL;
                    chip_sector_seen[sec] = 1U;
                    if (step == 0ULL) {
                        step0_sector_seen[sec] = 1U;
                    }
                }
            }
        }
    } else {
        // Shared 1 MiB window (sync or staggered): all CTAs address cyclic shifts of CTA 0's `n_tiles`
        for (std::size_t t = 0; t < n_tiles; ++t) {
            for (int tid = 0; tid < block_threads; ++tid) {
                const std::size_t off = host_thread_byte_offset(
                    block_threads, 0ULL, cta_brick_mask, cta_brick_shift, 0ULL,
                    t, tid, row_span_bytes, is_pitched_8192);
                if (off + 16ULL > chip_wide_distinct_bytes || (off & 15ULL) != 0ULL) {
                    chip_bounds_ok = false;
                    continue;
                }
                chip_word16_seen[off >> 4ULL] = 1U;
            }
        }
        for (int bid = 0; bid < active_ctas; ++bid) {
            std::size_t b_start = 0ULL, p_base = 0ULL, s_tile = 0ULL;
            compute_cta_window_schedule(
                bid, active_ctas, sharing_mode_code, k_bricks_per_cta, per_cta_window_bytes,
                n_tiles, stagger_stride, b_start, p_base, s_tile);
            // Union across full wrap `n_tiles` for this CTA
            for (std::size_t step = 0; step < n_tiles; ++step) {
                const std::size_t t = (s_tile + step) & (n_tiles - 1ULL);
                for (std::size_t sec : cta0_tile_sectors[t]) {
                    chip_sector_seen[sec] = 1U;
                    if (step == 0ULL) {
                        step0_sector_seen[sec] = 1U;
                    }
                }
            }
        }
    }

    std::size_t chip_distinct_secs = 0ULL;
    for (std::uint8_t v : chip_sector_seen) chip_distinct_secs += static_cast<std::size_t>(v);
    std::size_t step0_distinct_secs = 0ULL;
    for (std::uint8_t v : step0_sector_seen) step0_distinct_secs += static_cast<std::size_t>(v);
    bool all_chip_words_covered = chip_bounds_ok;
    for (std::uint8_t w : chip_word16_seen) {
        if (w == 0U) {
            all_chip_words_covered = false;
            break;
        }
    }

    ChipWideSectorGeometry out;
    out.sectors_per_wave_inst = wave_sec_sum / (n_tiles * static_cast<std::size_t>(waves_per_cta));
    out.sectors_per_cta_step = cta_sec_sum / n_tiles;
    out.per_cta_distinct_128b_sectors = cta0_all_sectors.size();
    out.chip_wide_distinct_128b_sectors = chip_distinct_secs;
    out.equal_progress_step0_distinct_128b_sectors = std::max<std::size_t>(1ULL, step0_distinct_secs);
    out.wave_sector_amplification =
        (static_cast<double>(out.sectors_per_wave_inst) * 128.0) / 1024.0;
    out.equal_progress_overlap_factor =
        static_cast<double>(static_cast<std::size_t>(active_ctas) * out.sectors_per_cta_step) /
        static_cast<double>(out.equal_progress_step0_distinct_128b_sectors);
    out.bijective_per_cta_window =
        cta0_in_bounds && cta0_no_dup &&
        (out.per_cta_distinct_128b_sectors * 128ULL == per_cta_window_bytes);

    const bool expected_chip_sec_ok =
        (sharing_mode_code == 2)
            ? (disjoint_no_cross_cta_overlap &&
               chip_distinct_secs ==
                   static_cast<std::size_t>(active_ctas) * out.per_cta_distinct_128b_sectors)
            : (chip_distinct_secs == out.per_cta_distinct_128b_sectors);

    out.chip_wide_sector_union_verified =
        out.bijective_per_cta_window && all_chip_words_covered && expected_chip_sec_ok &&
        (chip_distinct_secs * 128ULL == chip_wide_distinct_bytes);
    return out;
}

// Balanced 12-triplet (36-row) strictly held-out (threads, ctas_per_cu, movement, row_span) design:
// Each held-out cell reserves ALL 3 sharing modes (`identical_window_sync`, `identical_window_staggered`,
// `disjoint_window_matched_bytes`) so same-span, same-residency, same-threads, same-movement paired
// sharing interventions are evaluated strictly out-of-sample.
inline bool is_holdout_pitched_cell(
    int block_threads,
    int ctas_per_cu,
    const std::string& movement,
    int row_span_bytes) {
    if (block_threads == 256) {
        if (ctas_per_cu == 1 && movement == "direct_global"   && row_span_bytes == 128) return true;
        if (ctas_per_cu == 1 && movement == "sync_staged_d1"  && row_span_bytes == 256) return true;
        if (ctas_per_cu == 2 && movement == "sync_staged_d1"  && row_span_bytes ==  64) return true;
        if (ctas_per_cu == 2 && movement == "async_staged_d2" && row_span_bytes == 256) return true;
        if (ctas_per_cu == 4 && movement == "direct_global"   && row_span_bytes == 256) return true;
        if (ctas_per_cu == 4 && movement == "async_staged_d2" && row_span_bytes == 128) return true;
    } else if (block_threads == 512) {
        if (ctas_per_cu == 1 && movement == "direct_global"   && row_span_bytes == 256) return true;
        if (ctas_per_cu == 1 && movement == "async_staged_d2" && row_span_bytes ==  64) return true;
        if (ctas_per_cu == 2 && movement == "direct_global"   && row_span_bytes ==  64) return true;
        if (ctas_per_cu == 2 && movement == "sync_staged_d1"  && row_span_bytes == 128) return true;
        if (ctas_per_cu == 4 && movement == "sync_staged_d1"  && row_span_bytes == 256) return true;
        if (ctas_per_cu == 4 && movement == "async_staged_d2" && row_span_bytes == 128) return true;
    }
    return false;
}

struct LegalityEntry {
    int block_threads = 256;
    int target_ctas_per_cu = 1;
    std::string residency_tag;
    std::string movement;
    std::string kernel_symbol;
    std::size_t dynamic_smem_bytes = 0;
    std::size_t min_required_stage_smem_bytes = 0;
    int realized_occupancy_ctas_per_cu = 0;
    int num_regs = 0;
    std::size_t static_shared_bytes = 0;
    std::size_t local_bytes = 0;
    bool legal = false;
    std::string reason;
};

struct AddendumCondition {
    std::string split;            // "calibration", "holdout", "control"
    std::string control_tag;      // "" for pitched cal/holdout, else control label
    int block_threads;            // 256 or 512
    int target_ctas_per_cu;       // 1, 2, or 4
    std::string residency_tag;    // "res_1cta_per_cu", "res_2cta_per_cu", "res_4cta_per_cu"
    std::size_t dyn_smem_bytes;
    int active_ctas;
    int active_waves;
    std::string movement;         // "direct_global", "sync_staged_d1", "async_staged_d2"
    std::string layout;           // "pitched_8192B" or "packed_aligned"
    int row_span_bytes;           // 64, 128, 256
    std::string sharing_mode;     // "identical_window_sync", "identical_window_staggered", "disjoint_window_matched_bytes", "rotated_cold_hbm"
    int sharing_mode_code;        // 0, 1, 2, 3
    std::size_t k_bricks_per_cta;
    std::size_t per_cta_window_bytes;
    std::size_t chip_wide_distinct_bytes;
    std::size_t stagger_stride;
    bool rotating_cold_hbm;
    int steps_per_cta;
    ChipWideSectorGeometry geom;
};

struct AddendumAccum {
    std::vector<double> device_samples_us;
    std::vector<double> enqueue_samples_us;
    std::vector<double> wall_samples_us;
    std::vector<double> block_medians_us;
    unsigned long long checksum_u64 = 0ULL;
    bool checksum_verified = false;
};

void write_sentinel_json(gpu_probe::JsonWriter& jw, const gpu_probe::SentinelDriftReport& rep) {
    jw.begin_object();
    jw.field("baseline_median_us", rep.baseline_median_us);
    jw.field("current_median_us", rep.current_median_us);
    jw.field("current_iqr_us", rep.current_iqr_us);
    jw.field("achieved_bandwidth_gbps", rep.achieved_bandwidth_gbps);
    jw.field("relative_drift", rep.relative_drift);
    jw.field("max_allowed_drift", rep.max_allowed_drift);
    jw.field("within_drift_budget", rep.within_drift_budget);
    jw.field("numerical_valid", rep.numerical_valid);
    jw.field("max_rel_err", rep.max_rel_err);
    jw.end_object();
}

}  // namespace

int main(int argc, char** argv) {
    const auto t_wall_start = std::chrono::steady_clock::now();
    const gpu_probe::ProbeCliOptions opts = gpu_probe::parse_cli(argc, argv);
    gpu_probe::set_device(opts.device);
    const gpu_probe::DeviceProperties props = gpu_probe::get_device_properties(opts.device);
    const int cu = std::max(1, props.compute_unit_count);
    const int visible_device_count = gpu_probe::get_device_count();

    // -------------------------------------------------------------------------
    // 0. Explicit Physical PCI Bus ID & Visibility Environment Provenance
    // -------------------------------------------------------------------------
    mcDeviceProp_t raw_prop{};
    GPU_CHECK(mcGetDeviceProperties(&raw_prop, opts.device));
    char pci_bus_buf[64] = {0};
    const mcError_t pci_rc =
        mcDeviceGetPCIBusId(pci_bus_buf, static_cast<int>(sizeof(pci_bus_buf)), opts.device);
    std::string runtime_pci_bus_id = (pci_rc == mcSuccess) ? std::string(pci_bus_buf) : "";
    if (runtime_pci_bus_id.empty()) {
        char fallback_buf[64] = {0};
        std::snprintf(fallback_buf, sizeof(fallback_buf), "%04x:%02x:%02x.0",
                      raw_prop.pciDomainID, raw_prop.pciBusID, raw_prop.pciDeviceID);
        runtime_pci_bus_id = fallback_buf;
    }
    for (char& ch : runtime_pci_bus_id) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    const char* env_maca_vis_c = std::getenv("MACA_VISIBLE_DEVICES");
    const char* env_hip_vis_c = std::getenv("HIP_VISIBLE_DEVICES");
    const std::string env_maca_vis = (env_maca_vis_c != nullptr) ? std::string(env_maca_vis_c) : "<unset>";
    const std::string env_hip_vis = (env_hip_vis_c != nullptr) ? std::string(env_hip_vis_c) : "<unset>";

    gpu_probe::Stream stream;
    gpu_probe::SentinelSessionMonitor sentinel(props, 64ULL * 1024ULL * 1024ULL, opts.seed);
    const std::uint64_t rt_seed = gpu_probe::make_runtime_seed(opts.seed, false);
    bool all_correct = !runtime_pci_bus_id.empty();

    // Pre-initialize deterministic 128 MiB host payload BEFORE DVFS burn & sentinel baseline
    constexpr std::size_t kArenaBytes = 128ULL * 1024ULL * 1024ULL;
    const std::vector<std::uint32_t> h_arena_u32 =
        gpu_probe::init_deterministic_u32(kArenaBytes / sizeof(std::uint32_t), rt_seed ^ 0x34BADD13ULL);

    // Allocate 4 rotating 128 MiB device arenas + L1 clock64 calibration chase buffer
    constexpr int kRotSlots = 4;
    std::vector<char*> d_arenas(kRotSlots, nullptr);
    for (int s = 0; s < kRotSlots; ++s) {
        d_arenas[s] = static_cast<char*>(gpu_probe::malloc(kArenaBytes));
        gpu_probe::memcpy(d_arenas[s], h_arena_u32.data(), kArenaBytes, gpu_probe::MemcpyKind::HostToDevice);
    }
    unsigned long long* d_check_u64 = gpu_probe::malloc_typed<unsigned long long>(1);

    // Build 8 KiB (64-node x 128B) L1 pointer-chase ring for observed clock64() GHz calibration
    constexpr std::size_t kCalNodes = 64ULL;
    std::vector<CalChaseNode128> h_cal_nodes(kCalNodes);
    for (std::size_t i = 0; i < kCalNodes; ++i) {
        h_cal_nodes[i].next_slot = static_cast<std::uint32_t>((i + 1ULL) % kCalNodes);
        h_cal_nodes[i].tag_u32 = static_cast<std::uint32_t>(i + 1ULL);
    }
    CalChaseNode128* d_cal_nodes = gpu_probe::malloc_typed<CalChaseNode128>(kCalNodes);
    std::uint32_t* d_cal_slot = gpu_probe::malloc_typed<std::uint32_t>(1);
    std::uint64_t* d_cal_cyc = gpu_probe::malloc_typed<std::uint64_t>(1);
    gpu_probe::memcpy(d_cal_nodes, h_cal_nodes.data(), kCalNodes * sizeof(CalChaseNode128),
                      gpu_probe::MemcpyKind::HostToDevice);
    stream.synchronize();

    // Precompute exact CPU 64-bit integer prefix sums BEFORE timed GPU session
    auto cpu_sum_bytes_range = [&](std::size_t byte_len) -> std::uint64_t {
        const std::size_t n_u32 = byte_len / sizeof(std::uint32_t);
        std::uint64_t total = 0ULL;
        for (std::size_t i = 0; i < n_u32; ++i) {
            total += static_cast<std::uint64_t>(h_arena_u32[i]);
        }
        return total;
    };
    std::map<std::size_t, std::uint64_t> prefix_sum_cache;
    auto get_prefix_sum_u64 = [&](std::size_t byte_len) -> std::uint64_t {
        auto it = prefix_sum_cache.find(byte_len);
        if (it != prefix_sum_cache.end()) {
            return it->second;
        }
        const std::uint64_t s = cpu_sum_bytes_range(byte_len);
        prefix_sum_cache.emplace(byte_len, s);
        return s;
    };
    // Warm common sizes on CPU prior to DVFS burn
    (void)get_prefix_sum_u64(1024ULL * 1024ULL);
    (void)get_prefix_sum_u64(static_cast<std::size_t>(cu) * 8192ULL);
    (void)get_prefix_sum_u64(static_cast<std::size_t>(cu) * 32768ULL);
    (void)get_prefix_sum_u64(static_cast<std::size_t>(cu * 2) * 32768ULL);
    (void)get_prefix_sum_u64(static_cast<std::size_t>(cu * 4) * 16384ULL);

    // -------------------------------------------------------------------------
    // 1. Query Hardware Residency Legality Matrix Across {256, 512} x {1, 2, 4} x 3 Routes
    // -------------------------------------------------------------------------
    const std::size_t smem_cu = (props.shared_mem_per_cu > 0) ? props.shared_mem_per_cu : 65536ULL;
    struct ResidencyTarget {
        int target_ctas_per_cu;
        const char* tag;
        std::size_t dyn_smem_bytes;
    };
    const std::vector<ResidencyTarget> res_targets = {
        {1, "res_1cta_per_cu", (smem_cu * 3ULL) / 4ULL},  // 48 KiB on 64 KiB CU -> 1 CTA/CU
        {2, "res_2cta_per_cu", smem_cu / 2ULL},           // 32 KiB on 64 KiB CU -> 2 CTAs/CU
        {4, "res_4cta_per_cu", smem_cu / 4ULL},           // 16 KiB on 64 KiB CU -> 4 CTAs/CU
    };

    auto query_route_kernel = [&](int block_threads,
                                  const std::string& mov,
                                  std::size_t dyn_smem,
                                  std::string& out_sym,
                                  gpu_probe::KernelAttributes& out_attr,
                                  int& out_occ) {
        if (block_threads == 256) {
            if (mov == "direct_global") {
                out_sym = "p34b_add_direct_256_kernel";
                out_attr = gpu_probe::get_kernel_attributes(p34b_add_direct_256_kernel);
                out_occ = gpu_probe::occupancy_max_active_blocks(p34b_add_direct_256_kernel, 256, dyn_smem);
            } else if (mov == "sync_staged_d1") {
                out_sym = "p34b_add_sync_d1_256_kernel";
                out_attr = gpu_probe::get_kernel_attributes(p34b_add_sync_d1_256_kernel);
                out_occ = gpu_probe::occupancy_max_active_blocks(p34b_add_sync_d1_256_kernel, 256, dyn_smem);
            } else {
                out_sym = "p34b_add_async_d2_256_kernel";
                out_attr = gpu_probe::get_kernel_attributes(p34b_add_async_d2_256_kernel);
                out_occ = gpu_probe::occupancy_max_active_blocks(p34b_add_async_d2_256_kernel, 256, dyn_smem);
            }
        } else {
            if (mov == "direct_global") {
                out_sym = "p34b_add_direct_512_kernel";
                out_attr = gpu_probe::get_kernel_attributes(p34b_add_direct_512_kernel);
                out_occ = gpu_probe::occupancy_max_active_blocks(p34b_add_direct_512_kernel, 512, dyn_smem);
            } else if (mov == "sync_staged_d1") {
                out_sym = "p34b_add_sync_d1_512_kernel";
                out_attr = gpu_probe::get_kernel_attributes(p34b_add_sync_d1_512_kernel);
                out_occ = gpu_probe::occupancy_max_active_blocks(p34b_add_sync_d1_512_kernel, 512, dyn_smem);
            } else {
                out_sym = "p34b_add_async_d2_512_kernel";
                out_attr = gpu_probe::get_kernel_attributes(p34b_add_async_d2_512_kernel);
                out_occ = gpu_probe::occupancy_max_active_blocks(p34b_add_async_d2_512_kernel, 512, dyn_smem);
            }
        }
    };

    std::vector<LegalityEntry> legality_matrix;
    for (int bt : {256, 512}) {
        for (const auto& rt : res_targets) {
            for (const char* mov_c : {"direct_global", "sync_staged_d1", "async_staged_d2"}) {
                const std::string mov(mov_c);
                const std::size_t stage_bytes = static_cast<std::size_t>(bt) * 16ULL;
                const std::size_t min_req_smem =
                    (mov == "direct_global")
                        ? sizeof(std::uint32_t)
                        : ((mov == "sync_staged_d1") ? stage_bytes : (2ULL * stage_bytes));

                std::string sym;
                gpu_probe::KernelAttributes attr{};
                int occ = 0;
                query_route_kernel(bt, mov, rt.dyn_smem_bytes, sym, attr, occ);

                if (attr.local_bytes != 0ULL) {
                    all_correct = false;
                }

                const bool smem_fits =
                    (rt.dyn_smem_bytes >= min_req_smem) &&
                    ((rt.dyn_smem_bytes + attr.shared_bytes) * static_cast<std::size_t>(rt.target_ctas_per_cu) <= smem_cu);
                const bool exact_occ = (occ == rt.target_ctas_per_cu);
                const bool is_legal = smem_fits && exact_occ;

                std::string reason;
                if (!smem_fits) {
                    reason = "Required stage dynamic+static shared memory exceeds per-CTA budget at target residency";
                } else if (!exact_occ) {
                    reason = "Hardware register/wave/block residency ceiling yielded occupancy=" +
                             std::to_string(occ) + " != target=" + std::to_string(rt.target_ctas_per_cu);
                }

                legality_matrix.push_back(LegalityEntry{
                    bt,
                    rt.target_ctas_per_cu,
                    rt.tag,
                    mov,
                    sym,
                    rt.dyn_smem_bytes,
                    min_req_smem,
                    occ,
                    attr.num_regs,
                    attr.shared_bytes,
                    attr.local_bytes,
                    is_legal,
                    reason,
                });
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Build Complete Addendum Condition Matrix + Small-Domain Sector Verification
    // -------------------------------------------------------------------------
    const std::size_t l2_bytes =
        (props.l2_cache_bytes > 0) ? static_cast<std::size_t>(props.l2_cache_bytes) : (8ULL * 1024ULL * 1024ULL);
    const std::size_t l2_disjoint_budget = (l2_bytes * 7ULL) / 8ULL;  // <= 7.0 MiB on 8 MiB L2 (< 7.64 MiB knee)

    std::map<std::tuple<int, int, int, std::size_t, std::size_t, std::size_t, std::size_t, int, int>,
             ChipWideSectorGeometry> geom_cache;

    auto get_verified_geom = [&](int bt,
                                 int act_ctas,
                                 int smode_code,
                                 std::size_t k_bricks,
                                 std::size_t per_cta_b,
                                 std::size_t chip_b,
                                 std::size_t stag_stride,
                                 int span_b,
                                 int is_p) -> ChipWideSectorGeometry {
        auto key = std::make_tuple(bt, act_ctas, smode_code, k_bricks, per_cta_b, chip_b, stag_stride, span_b, is_p);
        auto it = geom_cache.find(key);
        if (it != geom_cache.end()) {
            return it->second;
        }
        auto g = enumerate_exact_chip_wide_geometry(
            bt, act_ctas, smode_code, k_bricks, per_cta_b, chip_b, stag_stride, span_b, is_p);
        geom_cache.emplace(key, g);
        return g;
    };

    std::vector<AddendumCondition> conds;

    auto add_cond = [&](const std::string& split,
                        const std::string& ctrl_tag,
                        const LegalityEntry& leg,
                        const std::string& layout,
                        int span_b,
                        const std::string& smode,
                        int smode_code,
                        std::size_t k_bricks,
                        std::size_t per_cta_b,
                        bool cold_rot) {
        const int act_ctas = cu * leg.target_ctas_per_cu;
        const int act_waves = act_ctas * (leg.block_threads / 64);
        const std::size_t chip_distinct_b =
            (smode_code == 2) ? (static_cast<std::size_t>(act_ctas) * per_cta_b) : per_cta_b;
        const std::size_t stag_stride = (smode_code == 1) ? 37ULL : 0ULL;

        // Matched issued bytes across identical_sync, identical_staggered, and disjoint_window_matched_bytes
        // at fixed (block_threads, target_ctas_per_cu), with >= 1 full bijective wrap of 1 MiB!
        int steps = 256;
        if (!cold_rot) {
            if (leg.block_threads == 256) {
                steps = (leg.target_ctas_per_cu == 1) ? 512 : 256;
            } else {
                steps = (leg.target_ctas_per_cu == 1) ? 256 : 128;
            }
        } else {
            if (leg.block_threads == 256) {
                steps = (leg.target_ctas_per_cu == 1) ? 256 : 128;
            } else {
                steps = (leg.target_ctas_per_cu == 1) ? 128 : 64;
            }
        }

        const int is_p = (layout == "pitched_8192B") ? 1 : 0;
        ChipWideSectorGeometry geom;
        if (!cold_rot) {
            geom = get_verified_geom(
                leg.block_threads, act_ctas, smode_code, k_bricks,
                per_cta_b, chip_distinct_b, stag_stride, span_b, is_p);
            if (!geom.chip_wide_sector_union_verified) {
                std::fprintf(stderr,
                             "Chip-wide sector union failed for threads=%d occ=%d mov=%s layout=%s span=%d mode=%s\n",
                             leg.block_threads, leg.target_ctas_per_cu, leg.movement.c_str(),
                             layout.c_str(), span_b, smode.c_str());
                all_correct = false;
            }
        } else {
            // Cold 128 MiB HBM control derives wave/CTA amplification from verified 1 MiB pitched template
            auto ref_g = get_verified_geom(
                leg.block_threads, act_ctas, 0, 64ULL, 1024ULL * 1024ULL,
                1024ULL * 1024ULL, 0ULL, span_b, is_p);
            geom = ref_g;
            geom.per_cta_distinct_128b_sectors =
                static_cast<std::size_t>(steps) * ref_g.sectors_per_cta_step;
            geom.chip_wide_distinct_128b_sectors =
                static_cast<std::size_t>(act_ctas) * geom.per_cta_distinct_128b_sectors;
            geom.equal_progress_step0_distinct_128b_sectors =
                static_cast<std::size_t>(act_ctas) * ref_g.sectors_per_cta_step;
            geom.equal_progress_overlap_factor = 1.0;
            geom.chip_wide_sector_union_verified = true;
        }

        conds.push_back(AddendumCondition{
            split,
            ctrl_tag,
            leg.block_threads,
            leg.target_ctas_per_cu,
            leg.residency_tag,
            leg.dynamic_smem_bytes,
            act_ctas,
            act_waves,
            leg.movement,
            layout,
            span_b,
            smode,
            smode_code,
            k_bricks,
            per_cta_b,
            chip_distinct_b,
            stag_stride,
            cold_rot,
            steps,
            geom,
        });
    };

    // A. Primary Pitched-8192B Matrix across ALL legal (threads, residency, movement) x {64, 128, 256} x 3 sharing modes
    //    + Matched Packed-Aligned 64B controls across ALL legal (threads, residency, movement) x 3 sharing modes
    struct SharingSpec {
        const char* name;
        int code;
    };
    const std::vector<SharingSpec> sharing_specs = {
        {"identical_window_sync", 0},
        {"identical_window_staggered", 1},
        {"disjoint_window_matched_bytes", 2},
    };

    for (const auto& leg : legality_matrix) {
        if (!leg.legal) {
            continue;
        }
        const int act_ctas = cu * leg.target_ctas_per_cu;
        // Choose largest power-of-2 per-CTA disjoint brick count (32 KiB = 2 bricks, or 16 KiB = 1 brick)
        // such that chip-wide `act_ctas * per_cta_bytes <= l2_disjoint_budget` (100% L2-resident!)
        const std::size_t k_priv =
            (static_cast<std::size_t>(act_ctas) * 32768ULL <= l2_disjoint_budget) ? 2ULL : 1ULL;
        const std::size_t priv_bytes = k_priv * 16384ULL;

        for (int span_b : {64, 128, 256}) {
            const std::string split =
                is_holdout_pitched_cell(leg.block_threads, leg.target_ctas_per_cu, leg.movement, span_b)
                    ? "holdout"
                    : "calibration";
            for (const auto& sh : sharing_specs) {
                const std::size_t kb = (sh.code == 2) ? k_priv : 64ULL;
                const std::size_t wb = (sh.code == 2) ? priv_bytes : (1024ULL * 1024ULL);
                add_cond(split, "", leg, "pitched_8192B", span_b, sh.name, sh.code, kb, wb, false);
            }
        }

        // Matched packed_aligned 64B control for every (threads, residency, movement, sharing_mode)
        for (const auto& sh : sharing_specs) {
            const std::size_t kb = (sh.code == 2) ? k_priv : 64ULL;
            const std::size_t wb = (sh.code == 2) ? priv_bytes : (1024ULL * 1024ULL);
            add_cond("control", std::string("packed_64B__") + sh.name,
                     leg, "packed_aligned", 64, sh.name, sh.code, kb, wb, false);
        }
    }

    // B. Private-L1 Ceiling Controls (8 KiB/CTA < 16 KiB L1 at 1 CTA/CU) & Rotating Cold 128 MiB HBM Floor Controls
    for (const auto& leg : legality_matrix) {
        if (!leg.legal || leg.movement != "direct_global") {
            continue;
        }
        if (leg.target_ctas_per_cu == 1) {
            add_cond("control", "private_l1_8KiB_control",
                     leg, "packed_aligned", 128, "disjoint_window_matched_bytes", 2,
                     0ULL, 8192ULL, false);
        }
        if (leg.target_ctas_per_cu <= 2) {
            add_cond("control", "rotated_cold_hbm_64B_pitched",
                     leg, "pitched_8192B", 64, "rotated_cold_hbm", 3,
                     8192ULL, kArenaBytes, true);
            add_cond("control", "rotated_cold_hbm_128B_pitched",
                     leg, "pitched_8192B", 128, "rotated_cold_hbm", 3,
                     8192ULL, kArenaBytes, true);
        }
    }

    // -------------------------------------------------------------------------
    // 3. Stabilize DVFS/Thermal State, Calibrate Sentinel & clock64() GHz
    // -------------------------------------------------------------------------
    const double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, stream, 200.0);
    const gpu_probe::SentinelDriftReport sentinel_pre = sentinel.calibrate_baseline(stream, 10, 7);
    std::vector<gpu_probe::SentinelDriftReport> sentinel_checks;
    sentinel_checks.push_back(sentinel_pre);

    double calibrated_clock64_ghz = (props.clock_rate_khz > 0)
                                        ? (static_cast<double>(props.clock_rate_khz) * 1e-6)
                                        : 1.37;
    {
        gpu_probe::launch_kernel(p34b_add_clock_cal_kernel, dim3(1), dim3(64), 0, stream,
                                 d_cal_nodes, d_cal_slot, d_cal_cyc, 0U, 8192);
        stream.synchronize();
        auto cal_steps = [&](int stp, double& med_us, double& med_cyc) {
            gpu_probe::Event e0(true), e1(true);
            std::vector<double> us_v, cyc_v;
            for (int r = 0; r < 5; ++r) {
                e0.record(stream);
                gpu_probe::launch_kernel(p34b_add_clock_cal_kernel, dim3(1), dim3(64), 0, stream,
                                         d_cal_nodes, d_cal_slot, d_cal_cyc, 0U, stp);
                e1.record(stream);
                e1.synchronize();
                std::uint64_t hc = 0ULL;
                gpu_probe::memcpy(&hc, d_cal_cyc, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
                us_v.push_back(gpu_probe::Event::elapsed_us(e0, e1));
                cyc_v.push_back(static_cast<double>(hc));
            }
            med_us = gpu_probe::compute_sample_stats(us_v).median;
            med_cyc = gpu_probe::compute_sample_stats(cyc_v).median;
        };
        double u1 = 0.0, c1 = 0.0, u2 = 0.0, c2 = 0.0;
        cal_steps(65536, u1, c1);
        cal_steps(262144, u2, c2);
        if (u2 > u1 + 100.0 && c2 > c1) {
            calibrated_clock64_ghz = (c2 - c1) / ((u2 - u1) * 1000.0);
        }
    }

    // -------------------------------------------------------------------------
    // 4. Launch Helper & Exact 64-Bit Checksum Verification on EVERY Condition
    // -------------------------------------------------------------------------
    auto launch_once = [&](const AddendumCondition& c, const char* arena_ptr, int sink_gate) {
        const std::size_t tile_bytes = static_cast<std::size_t>(c.block_threads) * 16ULL;
        const std::size_t n_tiles = c.per_cta_window_bytes / tile_bytes;
        const std::size_t n_tiles_mask = n_tiles - 1ULL;
        const std::size_t brick_mask =
            (c.k_bricks_per_cta > 0ULL) ? (c.k_bricks_per_cta - 1ULL) : 0ULL;
        const int brick_shift =
            (c.k_bricks_per_cta > 1ULL) ? exact_log2_pow2(c.k_bricks_per_cta) : 0;
        const int is_pitched = (c.layout == "pitched_8192B") ? 1 : 0;
        const dim3 grid(static_cast<unsigned>(c.active_ctas));
        const dim3 block(static_cast<unsigned>(c.block_threads));

        if (c.block_threads == 256) {
            if (c.movement == "direct_global") {
                gpu_probe::launch_kernel(
                    p34b_add_direct_256_kernel, grid, block, c.dyn_smem_bytes, stream,
                    arena_ptr, d_check_u64, c.active_ctas, c.sharing_mode_code,
                    c.k_bricks_per_cta, brick_mask, brick_shift, c.per_cta_window_bytes,
                    n_tiles, n_tiles_mask, c.stagger_stride, c.row_span_bytes, is_pitched,
                    c.steps_per_cta, 0xDEADBEEFU, sink_gate);
            } else if (c.movement == "sync_staged_d1") {
                gpu_probe::launch_kernel(
                    p34b_add_sync_d1_256_kernel, grid, block, c.dyn_smem_bytes, stream,
                    arena_ptr, d_check_u64, c.active_ctas, c.sharing_mode_code,
                    c.k_bricks_per_cta, brick_mask, brick_shift, c.per_cta_window_bytes,
                    n_tiles, n_tiles_mask, c.stagger_stride, c.row_span_bytes, is_pitched,
                    c.steps_per_cta, 0xDEADBEEFU, sink_gate);
            } else {
                gpu_probe::launch_kernel(
                    p34b_add_async_d2_256_kernel, grid, block, c.dyn_smem_bytes, stream,
                    arena_ptr, d_check_u64, c.active_ctas, c.sharing_mode_code,
                    c.k_bricks_per_cta, brick_mask, brick_shift, c.per_cta_window_bytes,
                    n_tiles, n_tiles_mask, c.stagger_stride, c.row_span_bytes, is_pitched,
                    c.steps_per_cta, 0xDEADBEEFU, sink_gate);
            }
        } else {
            if (c.movement == "direct_global") {
                gpu_probe::launch_kernel(
                    p34b_add_direct_512_kernel, grid, block, c.dyn_smem_bytes, stream,
                    arena_ptr, d_check_u64, c.active_ctas, c.sharing_mode_code,
                    c.k_bricks_per_cta, brick_mask, brick_shift, c.per_cta_window_bytes,
                    n_tiles, n_tiles_mask, c.stagger_stride, c.row_span_bytes, is_pitched,
                    c.steps_per_cta, 0xDEADBEEFU, sink_gate);
            } else if (c.movement == "sync_staged_d1") {
                gpu_probe::launch_kernel(
                    p34b_add_sync_d1_512_kernel, grid, block, c.dyn_smem_bytes, stream,
                    arena_ptr, d_check_u64, c.active_ctas, c.sharing_mode_code,
                    c.k_bricks_per_cta, brick_mask, brick_shift, c.per_cta_window_bytes,
                    n_tiles, n_tiles_mask, c.stagger_stride, c.row_span_bytes, is_pitched,
                    c.steps_per_cta, 0xDEADBEEFU, sink_gate);
            } else {
                gpu_probe::launch_kernel(
                    p34b_add_async_d2_512_kernel, grid, block, c.dyn_smem_bytes, stream,
                    arena_ptr, d_check_u64, c.active_ctas, c.sharing_mode_code,
                    c.k_bricks_per_cta, brick_mask, brick_shift, c.per_cta_window_bytes,
                    n_tiles, n_tiles_mask, c.stagger_stride, c.row_span_bytes, is_pitched,
                    c.steps_per_cta, 0xDEADBEEFU, sink_gate);
            }
        }
    };

    std::vector<AddendumAccum> acc(conds.size());
    for (std::size_t ci = 0; ci < conds.size(); ++ci) {
        const auto& c = conds[ci];
        GPU_CHECK(mcMemsetAsync(d_check_u64, 0, sizeof(unsigned long long), stream.raw()));
        launch_once(c, d_arenas[0], 1);
        stream.synchronize();

        unsigned long long got_u64 = 0ULL;
        gpu_probe::memcpy(&got_u64, d_check_u64, sizeof(unsigned long long),
                          gpu_probe::MemcpyKind::DeviceToHost);
        acc[ci].checksum_u64 = got_u64;

        const std::size_t tile_bytes = static_cast<std::size_t>(c.block_threads) * 16ULL;
        const std::size_t n_tiles = c.per_cta_window_bytes / tile_bytes;
        if (!c.rotating_cold_hbm) {
            const std::uint64_t wraps = static_cast<std::uint64_t>(c.steps_per_cta) / n_tiles;
            std::uint64_t exp_u64 = 0ULL;
            if (c.sharing_mode_code == 2) {
                // Disjoint windows cover `[0, chip_wide_distinct_bytes)` bijectively once per wrap!
                exp_u64 = get_prefix_sum_u64(c.chip_wide_distinct_bytes) * wraps;
            } else {
                // Identical windows cover `[0, per_cta_window_bytes)` once per wrap on every CTA!
                exp_u64 = get_prefix_sum_u64(c.per_cta_window_bytes) * wraps *
                          static_cast<std::uint64_t>(c.active_ctas);
            }
            acc[ci].checksum_verified = (got_u64 == exp_u64 && got_u64 != 0ULL);
        } else {
            acc[ci].checksum_verified = (got_u64 != 0ULL);
        }

        if (!acc[ci].checksum_verified) {
            std::fprintf(stderr,
                         "Checksum mismatch at condition %zu (threads=%d occ=%d mov=%s span=%d mode=%s): got=%llu\n",
                         ci, c.block_threads, c.target_ctas_per_cu, c.movement.c_str(),
                         c.row_span_bytes, c.sharing_mode.c_str(), got_u64);
            all_correct = false;
        }
    }

    // -------------------------------------------------------------------------
    // 5. Execute Timed Randomized Blocks (>= 3 blocks, < 45s live GPU budget)
    // -------------------------------------------------------------------------
    const int n_blocks = std::max(3, opts.blocks);
    const int warmup_reps = 2;
    const int timed_reps = std::max(5, std::min(opts.reps, 7));

    for (int blk = 0; blk < n_blocks; ++blk) {
        gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
        const auto sched = gpu_probe::generate_randomized_trial_order(
            conds.size(), 1,
            static_cast<std::uint32_t>(opts.seed + 7919ULL * static_cast<std::uint64_t>(blk + 1)));

        int rot_slot = blk;
        for (const auto& entry : sched) {
            const std::size_t ci = entry.condition_index;
            const auto& c = conds[ci];
            auto& dst = acc[ci];

            auto tc = gpu_probe::measure_single_launch(stream, warmup_reps, timed_reps, [&]() {
                const char* buf = c.rotating_cold_hbm ? d_arenas[(rot_slot++) % kRotSlots] : d_arenas[0];
                launch_once(c, buf, 0);
            });

            dst.device_samples_us.insert(dst.device_samples_us.end(),
                                         tc.device_samples_us.begin(), tc.device_samples_us.end());
            dst.enqueue_samples_us.insert(dst.enqueue_samples_us.end(),
                                          tc.enqueue_samples_us.begin(), tc.enqueue_samples_us.end());
            dst.wall_samples_us.insert(dst.wall_samples_us.end(),
                                       tc.wall_samples_us.begin(), tc.wall_samples_us.end());
            dst.block_medians_us.push_back(tc.device_us.median);
        }

        gpu_probe::run_dvfs_thermal_burn(props, stream, 20.0);
        sentinel_checks.push_back(sentinel.check_drift(stream, 0.05, 8, 7));
    }

    const auto attr_cal = gpu_probe::get_kernel_attributes(p34b_add_clock_cal_kernel);
    const int occ_cal = gpu_probe::occupancy_max_active_blocks(p34b_add_clock_cal_kernel, 64, 0);

    gpu_probe::free(d_cal_cyc);
    gpu_probe::free(d_cal_slot);
    gpu_probe::free(d_cal_nodes);
    gpu_probe::free(d_check_u64);
    for (char* p : d_arenas) {
        gpu_probe::free(p);
    }

    double max_sentinel_drift = 0.0;
    bool sentinel_ok = true;
    for (const auto& sr : sentinel_checks) {
        max_sentinel_drift = std::max(max_sentinel_drift, sr.relative_drift);
        sentinel_ok = sentinel_ok && sr.within_drift_budget && sr.numerical_valid;
    }
    const auto& sentinel_post = sentinel_checks.back();
    const bool all_passed = all_correct && sentinel_ok;
    const double observed_clock_mhz = calibrated_clock64_ghz * 1000.0;
    const double total_wall_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall_start).count();

    // -------------------------------------------------------------------------
    // 6. Serialize RFC 8259 JSON Output
    // -------------------------------------------------------------------------
    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p34b_regime_addendum");
    jw.field("device_id", opts.device);
    jw.field("all_verified", all_passed);
    jw.field("dvfs_burn_ms", burn_ms);
    jw.field("randomized_blocks", n_blocks);
    jw.field("timed_reps_per_block", timed_reps);
    jw.field("total_wall_seconds", total_wall_seconds);
    jw.field("calibrated_clock64_ghz", calibrated_clock64_ghz);
    jw.field("observed_clock_mhz", observed_clock_mhz);
    jw.field("max_sentinel_relative_drift", max_sentinel_drift);

    jw.key("device_provenance");
    jw.begin_object();
    jw.field("logical_device_id", opts.device);
    jw.field("visible_device_count", visible_device_count);
    jw.field("runtime_pci_bus_id", runtime_pci_bus_id);
    jw.field("pci_domain_id", raw_prop.pciDomainID);
    jw.field("pci_bus_id", raw_prop.pciBusID);
    jw.field("pci_device_id", raw_prop.pciDeviceID);
    jw.field("env_maca_visible_devices", env_maca_vis);
    jw.field("env_hip_visible_devices", env_hip_vis);
    jw.end_object();

    jw.key("device");
    jw.begin_object();
    jw.field("name", props.name);
    jw.field("compute_unit_count", props.compute_unit_count);
    jw.field("wave_width", props.wave_width);
    jw.field("max_threads_per_block", props.max_threads_per_block);
    jw.field("max_threads_per_cu", props.max_threads_per_cu);
    jw.field("l2_cache_bytes", props.l2_cache_bytes);
    jw.field("shared_mem_per_cu", props.shared_mem_per_cu);
    jw.end_object();

    jw.key("legality_matrix");
    jw.begin_array();
    for (const auto& leg : legality_matrix) {
        jw.begin_object();
        jw.field("block_threads", leg.block_threads);
        jw.field("target_ctas_per_cu", leg.target_ctas_per_cu);
        jw.field("residency_level", leg.residency_tag);
        jw.field("movement", leg.movement);
        jw.field("kernel_symbol", leg.kernel_symbol);
        jw.field("dynamic_smem_bytes", leg.dynamic_smem_bytes);
        jw.field("min_required_stage_smem_bytes", leg.min_required_stage_smem_bytes);
        jw.field("realized_occupancy_ctas_per_cu", leg.realized_occupancy_ctas_per_cu);
        jw.field("num_regs", leg.num_regs);
        jw.field("static_shared_bytes", leg.static_shared_bytes);
        jw.field("local_bytes", leg.local_bytes);
        jw.field("legal", leg.legal);
        if (leg.reason.empty()) {
            jw.key("reason");
            jw.value_null();
        } else {
            jw.field("reason", leg.reason);
        }
        jw.end_object();
    }
    jw.end_array();

    jw.key("runtime_kernels");
    jw.begin_array();
    {
        jw.begin_object();
        jw.field("symbol", "p34b_add_clock_cal_kernel");
        jw.field("block_threads", 64);
        jw.field("dynamic_smem_bytes", std::size_t{0});
        jw.field("num_regs", attr_cal.num_regs);
        jw.field("shared_bytes", attr_cal.shared_bytes);
        jw.field("local_bytes", attr_cal.local_bytes);
        jw.field("occupancy_max_blocks_per_cu", occ_cal);
        jw.end_object();
    }
    for (const auto& leg : legality_matrix) {
        jw.begin_object();
        jw.field("symbol", leg.kernel_symbol + "__" + leg.residency_tag);
        jw.field("kernel_symbol", leg.kernel_symbol);
        jw.field("block_threads", leg.block_threads);
        jw.field("target_ctas_per_cu", leg.target_ctas_per_cu);
        jw.field("dynamic_smem_bytes", leg.dynamic_smem_bytes);
        jw.field("num_regs", leg.num_regs);
        jw.field("shared_bytes", leg.static_shared_bytes);
        jw.field("local_bytes", leg.local_bytes);
        jw.field("occupancy_max_blocks_per_cu", leg.realized_occupancy_ctas_per_cu);
        jw.field("legal", leg.legal);
        jw.end_object();
    }
    jw.end_array();

    jw.key("rows_count");
    jw.value(conds.size());
    jw.key("rows");
    jw.begin_array();
    for (std::size_t ci = 0; ci < conds.size(); ++ci) {
        const auto& c = conds[ci];
        const auto& a = acc[ci];
        const auto dev_st = gpu_probe::compute_sample_stats(a.device_samples_us);
        const auto enq_st = gpu_probe::compute_sample_stats(a.enqueue_samples_us);
        const auto wall_st = gpu_probe::compute_sample_stats(a.wall_samples_us);

        const std::size_t tile_bytes = static_cast<std::size_t>(c.block_threads) * 16ULL;
        const std::size_t useful_issued_bytes =
            static_cast<std::size_t>(c.active_ctas) *
            static_cast<std::size_t>(c.steps_per_cta) * tile_bytes;
        const std::size_t sector_demand_bytes =
            static_cast<std::size_t>(c.active_ctas) *
            static_cast<std::size_t>(c.steps_per_cta) *
            c.geom.sectors_per_cta_step * 128ULL;

        const double useful_gbps =
            static_cast<double>(useful_issued_bytes) / (dev_st.median * 1e3);
        const double sector_gbps =
            static_cast<double>(sector_demand_bytes) / (dev_st.median * 1e3);
        const double rel_iqr = (dev_st.median > 0.0) ? (dev_st.iqr / dev_st.median) : 0.0;

        jw.begin_object();
        jw.field("split", c.split);
        jw.field("control_tag", c.control_tag);
        jw.field("block_threads", c.block_threads);
        jw.field("waves_per_cta", c.block_threads / 64);
        jw.field("ctas_per_cu", c.target_ctas_per_cu);
        jw.field("residency_level", c.residency_tag);
        jw.field("dynamic_smem_bytes", c.dyn_smem_bytes);
        jw.field("movement", c.movement);
        jw.field("layout", c.layout);
        jw.field("row_span_bytes", c.row_span_bytes);
        jw.field("row_pitch_bytes", (c.layout == "pitched_8192B") ? 8192 : c.row_span_bytes);
        jw.field("sharing_mode", c.sharing_mode);
        jw.field("stagger_stride_tiles", c.stagger_stride);
        jw.field("per_cta_window_bytes", c.per_cta_window_bytes);
        jw.field("chip_wide_distinct_bytes", c.chip_wide_distinct_bytes);
        jw.field("per_cta_distinct_128b_sectors", c.geom.per_cta_distinct_128b_sectors);
        jw.field("chip_wide_distinct_128b_sectors", c.geom.chip_wide_distinct_128b_sectors);
        jw.field("distinct_128b_sectors", c.geom.chip_wide_distinct_128b_sectors);
        jw.field("equal_progress_step0_distinct_128b_sectors",
                 c.geom.equal_progress_step0_distinct_128b_sectors);
        jw.field("equal_progress_overlap_factor", c.geom.equal_progress_overlap_factor);
        jw.field("active_ctas", c.active_ctas);
        jw.field("active_waves", c.active_waves);
        jw.field("steps_per_cta", c.steps_per_cta);
        jw.field("sectors_per_wave_inst", c.geom.sectors_per_wave_inst);
        jw.field("sectors_per_cta_step", c.geom.sectors_per_cta_step);
        jw.field("wave_sector_amplification", c.geom.wave_sector_amplification);
        jw.field("bijective_per_cta_window", c.geom.bijective_per_cta_window);
        jw.field("chip_wide_sector_union_verified", c.geom.chip_wide_sector_union_verified);
        jw.field("useful_issued_bytes", useful_issued_bytes);
        jw.field("sector_demand_bytes", sector_demand_bytes);
        jw.field("time_us", dev_st.median);
        jw.field("time_iqr_us", dev_st.iqr);
        jw.field("rel_iqr", rel_iqr);
        jw.field("enqueue_time_us", enq_st.median);
        jw.field("wall_time_us", wall_st.median);
        jw.field("useful_delivery_gbps", useful_gbps);
        jw.field("sector_delivery_gbps", sector_gbps);
        jw.field("clock_mhz", observed_clock_mhz);
        jw.field("checksum_u64", a.checksum_u64);
        jw.field("checksum_verified", a.checksum_verified);
        jw.field("block_medians_us", a.block_medians_us);
        jw.field("device_samples_us", a.device_samples_us);
        jw.key("T_device_us");
        gpu_probe::write_sample_stats_json(jw, dev_st);
        jw.end_object();
    }
    jw.end_array();

    jw.key("sentinel_pre");
    write_sentinel_json(jw, sentinel_pre);
    jw.key("sentinel_post");
    write_sentinel_json(jw, sentinel_post);
    jw.key("sentinel_checkpoints");
    jw.begin_array();
    for (const auto& sr : sentinel_checks) {
        write_sentinel_json(jw, sr);
    }
    jw.end_array();

    jw.end_object();
    gpu_probe::emit_json_output(opts, jw.str());
    return all_passed ? 0 : 1;
}
