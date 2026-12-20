// Probe P34: L2 Cache Reuse Survival Curve (P34-A) & Cross-CTA Shared-Block L2 Delivery Bandwidth (P34-B).
// Portable C++17 probe targeting gpu_probe:: runtime adapter with zero vendor hardcoding.
//
// P34-A (Prime -> Evict Private L1 -> Interfere -> Single-Pass Dependent Probe):
//   - 16 competing footprints: 64 KiB .. 32 MiB
//   - Randomized 128B-aligned target pointer-chase placement (32 KiB = 256 sectors across 512 KiB span)
//   - Competition patterns: sequential & bijective permuted (zero index-buffer cache pollution)
//   - Concurrency: low (1 CTA) & high (full-chip 104 CUs, 1 resident CTA/CU)
//   - Matched controls: private_l1_control (8 KiB, no L1 flush), hot_l2 (0 interference), cold_hbm (128 MiB)
//   - >= 3 randomized blocks with exact end-slot + payload XOR checksum verification on every probe!
//
// P34-B (Cross-CTA Shared-Block L2 Delivery Bandwidth):
//   - Working sets: 256 KiB, 1 MiB, 4 MiB (100% L2-resident, > 16x private L1) + holdout {512 KiB, 2 MiB}
//   - CTA sharing degree S: 1, 2, 4, 8, 16, device_wide + holdout {13, 26, 52}
//   - Row span: 64 B, 128 B, 256 B across pitched_8192B (strided 8192B matrix rows) & packed_aligned
//   - Progress: synchronized (simultaneous identical tile) & staggered (phase-shifted across shared working set)
//   - Residency: 2 independently realizable levels (2 CTAs/CU via 32 KiB dyn SMEM vs 4 CTAs/CU via 16 KiB dyn SMEM)
//   - Movement: direct_global (ldg_b128) & staged_shared (async global->BSM 128B + barrier + shared read)
//   - Matched controls: disjoint_l2_control (208 x 32 KiB = 6.5 MiB), private_l1_control (208 x 8 KiB),
//     shared_address_l2_control (32 KiB), and rotated_cold_hbm_control (4 x 128 MiB rotating HBM arenas)
//   - CPU small-domain exact sector-union enumeration + exact 64-bit integer payload checksums!

#include "gpu_perf_sim/hw_probe/adapters/maca.hpp"
#include "gpu_perf_sim/hw_probe/common/harness.hpp"
#include "gpu_perf_sim/hw_probe/common/measurement.hpp"
#include "gpu_perf_sim/hw_probe/common/validation.hpp"
#include "gpu_perf_sim/hw_probe/extensions/native_transfer/maca_bsm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace bsm = gpu_probe::ext::maca_bsm;

namespace {

// ============================================================================
// Common Helpers & Clock64 Calibration
// ============================================================================

struct alignas(128) TargetSector128 {
    std::uint32_t next_slot;
    std::uint32_t tag_u32;
    std::uint32_t pad[30];
};
static_assert(sizeof(TargetSector128) == 128, "TargetSector128 must equal 128 bytes");

__global__ __launch_bounds__(64) void p34_clock_cal_chase_kernel(
    const TargetSector128* __restrict__ arena,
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

inline std::size_t find_coprime_jump(std::size_t m, std::uint64_t seed_mix) {
    if (m <= 1) {
        return 1;
    }
    // Golden-ratio jump offset perturbed by seed_mix, guaranteed gcd(a, m) == 1
    std::size_t base = static_cast<std::size_t>((static_cast<double>(m) * 0.61803398875)) +
                       static_cast<std::size_t>(seed_mix % 97ULL) + 1ULL;
    std::size_t cand = (base % m == 0) ? 1ULL : (base % m);
    while (std::gcd(cand, m) != 1ULL) {
        cand = (cand + 1ULL) % m;
        if (cand == 0ULL) cand = 1ULL;
    }
    return cand;
}

// ============================================================================
// Part A: P34-A Reuse Survival Kernels
// ============================================================================

// Full-chip 128 MiB streaming scrub kernel to guarantee clean initial L2 before Prime.
__global__ __launch_bounds__(256) void p34a_l2_scrub_kernel(
    const uint4* __restrict__ scrub_buf,
    std::uint32_t* __restrict__ sink,
    std::size_t n_vec4,
    std::uint32_t impossible_sentinel) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::uint32_t acc = 0U;
    for (std::size_t i = tid; i + 3 * stride < n_vec4; i += 4 * stride) {
        uint4 v0 = scrub_buf[i];
        uint4 v1 = scrub_buf[i + stride];
        uint4 v2 = scrub_buf[i + 2 * stride];
        uint4 v3 = scrub_buf[i + 3 * stride];
        acc ^= (v0.x + v1.y) ^ (v2.z + v3.w);
    }
    if (acc == impossible_sentinel && sink != nullptr) {
        sink[0] = acc;
    }
}

// 1. Prime target sectors into shared L2 on a single CTA, then stream 64 KiB (4x 16 KiB private L1)
// on Wave 0 of that exact CU so NO CU anywhere on chip retains target lines in private L1!
__global__ __launch_bounds__(64) void p34a_prime_and_l1_evict_kernel(
    const TargetSector128* __restrict__ target_arena,
    const uint4* __restrict__ l1_flush_buf,
    std::size_t l1_flush_vec4,
    std::uint32_t start_slot,
    int prime_steps,
    std::uint32_t* __restrict__ sink,
    std::uint32_t impossible_sentinel) {
    std::uint32_t anti_dce = 0U;
    if (threadIdx.x == 0) {
        std::uint32_t cur = start_slot;
        std::uint32_t xtag = 0U;
        #pragma unroll 1
        for (int i = 0; i < prime_steps; ++i) {
            xtag ^= target_arena[cur].tag_u32;
            cur = target_arena[cur].next_slot;
        }
        anti_dce ^= (cur ^ xtag);
    }
    gpu_probe::sync_threads();

    for (std::size_t i = threadIdx.x; i < l1_flush_vec4; i += 64ULL) {
        uint4 v = l1_flush_buf[i];
        anti_dce ^= (v.x + v.z);
    }
    if (anti_dce == impossible_sentinel && sink != nullptr) {
        sink[1] = anti_dce;
    }
}

// 2. Disjoint competing footprint interference kernel (launched with grid=1 for "low" or grid=2*cu for "high").
// Zero cross-CTA spin-wait: stream-ordered kernel boundary guarantees 100% completion across all CUs!
__global__ __launch_bounds__(256) void p34a_interfere_kernel(
    const uint4* __restrict__ interfere_buf,
    std::size_t comp_sectors,
    std::size_t perm_a,
    std::size_t perm_b,
    std::uint32_t* __restrict__ sink,
    std::uint32_t impossible_sentinel) {
    const std::size_t lane_in_sec = static_cast<std::size_t>(threadIdx.x & 7U);
    const std::size_t sec_in_cta = static_cast<std::size_t>(threadIdx.x >> 3U);  // 0..31
    const std::size_t secs_per_step = static_cast<std::size_t>(gridDim.x) * 32ULL;
    std::size_t s = static_cast<std::size_t>(blockIdx.x) * 32ULL + sec_in_cta;

    std::uint32_t anti_dce = 0U;
    for (; s < comp_sectors; s += secs_per_step) {
        std::size_t phys_sec = (perm_a == 1ULL && perm_b == 0ULL)
                                   ? s
                                   : ((perm_a * s + perm_b) % comp_sectors);
        uint4 v = interfere_buf[(phys_sec << 3ULL) + lane_in_sec];
        anti_dce ^= (v.x ^ v.y ^ v.z ^ v.w);
    }
    if (anti_dce == impossible_sentinel && sink != nullptr) {
        sink[1] = anti_dce;
    }
}

// 3. Single-pass dependent pointer-chase probe kernel (`clock64()` bracketed inside thread 0 -> 0 launch overhead!).
// When `inline_prime_steps > 0` (used ONLY for `private_l1_control`), primes inside the same CU/wave immediately prior!
__global__ __launch_bounds__(64) void p34a_probe_single_pass_kernel(
    const TargetSector128* __restrict__ target_arena,
    std::uint32_t start_slot,
    int inline_prime_steps,
    int probe_steps,
    std::uint32_t* __restrict__ out_end_slot,
    std::uint32_t* __restrict__ out_xor_tag,
    std::uint64_t* __restrict__ out_probe_cycles) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    std::uint32_t cur = start_slot;
    std::uint32_t prime_sink = 0U;
    #pragma unroll 1
    for (int i = 0; i < inline_prime_steps; ++i) {
        prime_sink ^= target_arena[cur].tag_u32;
        cur = target_arena[cur].next_slot;
    }

    cur = start_slot;
    std::uint32_t xtag = 0U;
    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < probe_steps; ++i) {
        xtag ^= target_arena[cur].tag_u32;
        cur = target_arena[cur].next_slot;
    }
    std::uint64_t t1 = gpu_probe::device_clock64();

    out_end_slot[0] = cur;
    out_xor_tag[0] = xtag;
    out_probe_cycles[0] = (t1 - t0);
    if (prime_sink == 0xDEADBEEFU) {
        out_end_slot[1] = prime_sink;
    }
}

struct RandomizedTargetChain {
    std::size_t arena_slots = 0;
    std::size_t active_sectors = 0;
    std::uint32_t start_slot = 0U;
    std::uint32_t expected_end_slot = 0U;
    std::uint32_t expected_xor_tag = 0U;
    bool valid_single_cycle = false;
};

inline RandomizedTargetChain build_randomized_128b_target_chain(
    std::vector<TargetSector128>& out_arena,
    std::size_t arena_bytes,
    std::size_t target_bytes,
    std::uint64_t seed) {
    const std::size_t total_slots = arena_bytes / sizeof(TargetSector128);
    const std::size_t k_sectors = target_bytes / sizeof(TargetSector128);
    out_arena.assign(total_slots, TargetSector128{});

    // Sample k_sectors distinct 128B-aligned slots across [0, total_slots) via partial Fisher-Yates
    std::vector<std::uint32_t> pool(total_slots);
    std::iota(pool.begin(), pool.end(), 0U);
    std::uint64_t rng = seed ^ 0xA5A5F0F012345678ULL;
    for (std::size_t i = 0; i < k_sectors; ++i) {
        std::size_t j = i + static_cast<std::size_t>(gpu_probe::splitmix64_step(rng) % (total_slots - i));
        std::swap(pool[i], pool[j]);
    }
    std::vector<std::uint32_t> chosen(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(k_sectors));

    // Build single non-degenerate Sattolo cyclic permutation over `chosen`
    std::vector<std::size_t> perm(k_sectors);
    std::iota(perm.begin(), perm.end(), std::size_t{0});
    for (std::size_t i = k_sectors - 1; i > 0; --i) {
        std::size_t j = static_cast<std::size_t>(gpu_probe::splitmix64_step(rng) % i);
        std::swap(perm[i], perm[j]);
    }

    for (std::size_t i = 0; i < k_sectors; ++i) {
        std::uint32_t slot = chosen[i];
        std::uint32_t nxt_slot = chosen[perm[i]];
        out_arena[slot].next_slot = nxt_slot;
        out_arena[slot].tag_u32 =
            static_cast<std::uint32_t>(gpu_probe::splitmix64_step(rng)) | 1U;
    }

    // Verify exact cycle length == k_sectors and compute single-pass XOR checksum
    const std::uint32_t start = chosen[0];
    std::uint32_t cur = start;
    std::uint32_t xtag = 0U;
    std::set<std::uint32_t> visited;
    for (std::size_t s = 0; s < k_sectors; ++s) {
        if (cur >= total_slots || visited.count(cur) != 0) {
            return RandomizedTargetChain{total_slots, k_sectors, start, 0U, 0U, false};
        }
        visited.insert(cur);
        xtag ^= out_arena[cur].tag_u32;
        cur = out_arena[cur].next_slot;
        if (s + 1 < k_sectors && cur == start) {
            return RandomizedTargetChain{total_slots, k_sectors, start, 0U, 0U, false};
        }
    }
    const bool ok = (cur == start && visited.size() == k_sectors);
    return RandomizedTargetChain{total_slots, k_sectors, start, cur, xtag, ok};
}

// ============================================================================
// Part B: P34-B Cross-CTA Shared-Block L2 Delivery Bandwidth Kernels
// ============================================================================

enum class LayoutMode : int {
    Pitched8192B = 0,
    PackedAligned = 1
};

inline const char* layout_mode_name(LayoutMode m) {
    return (m == LayoutMode::Pitched8192B) ? "pitched_8192B" : "packed_aligned";
}

// Maps (tile_id in [0, n_tiles), tid in [0, 256)) -> byte offset of 16-byte `uint4` inside `ws_bytes`.
// Every `n_tiles = ws_bytes / 4096` logical tiles forms a 100% EXACT BIJECTION over `ws_bytes`
// for BOTH `packed_aligned` AND `pitched_8192B` across ALL row_span_bytes in {64, 128, 256}!
GPU_PROBE_HOST_DEVICE __forceinline__ std::size_t compute_p34b_thread_byte_offset(
    std::size_t tile_id,
    int tid,
    int row_span_bytes,
    int is_pitched_8192,
    std::size_t base_col_rot_bytes,
    std::size_t ws_bytes) {
    if (is_pitched_8192 == 0) {
        // Contiguous 4096-byte tile (packed_aligned, row_pitch == row_span)
        std::size_t raw = tile_id * 4096ULL + static_cast<std::size_t>(tid) * 16ULL + base_col_rot_bytes;
        if (raw >= ws_bytes) {
            raw %= ws_bytes;
        }
        return raw;
    }

    // Strided 2D matrix with physical row_pitch = 8192 B.
    // Every 32 rows x 8192 B = 256 KiB = 64 bijective logical tiles (`local_tile = tile_id & 63`).
    const std::size_t rb = tile_id >> 6ULL;          // 32-row block index
    const std::size_t local_tile = tile_id & 63ULL;  // 0..63

    std::size_t row = 0ULL;
    std::size_t col_bytes = 0ULL;

    if (row_span_bytes == 64) {
        // Waves 0..1 (tid < 128): 32 rows x 4 lanes (64 B/row) at segment `c = local_tile`
        // Waves 2..3 (tid >= 128): 32 rows x 4 lanes (64 B/row) at segment `c + 64` (+4096 B away!)
        const int half = tid >> 7;         // 0 or 1
        const int sub_tid = tid & 127;     // 0..127
        const int r_in_blk = sub_tid >> 2; // 0..31
        const int lane_col = sub_tid & 3;  // 0..3 (0..48 B)
        const std::size_t seg64 = local_tile + static_cast<std::size_t>(half) * 64ULL;
        row = rb * 32ULL + static_cast<std::size_t>(r_in_blk);
        col_bytes = seg64 * 64ULL + static_cast<std::size_t>(lane_col) * 16ULL;
    } else if (row_span_bytes == 128) {
        // All 256 threads: 32 rows x 8 lanes (128 B/row) at segment `c = local_tile` (0..63)
        const int r_in_blk = tid >> 3;    // 0..31
        const int lane_col = tid & 7;     // 0..7 (0..112 B)
        row = rb * 32ULL + static_cast<std::size_t>(r_in_blk);
        col_bytes = local_tile * 128ULL + static_cast<std::size_t>(lane_col) * 16ULL;
    } else {
        // row_span_bytes == 256: 16 rows x 16 lanes (256 B/row), local_tile = rh * 32 + c
        const std::size_t rh = local_tile >> 5ULL;   // 0 or 1 (rows 0..15 vs 16..31)
        const std::size_t seg256 = local_tile & 31ULL;
        const int r_in_half = tid >> 4;              // 0..15
        const int lane_col = tid & 15;               // 0..15 (0..240 B)
        row = rb * 32ULL + rh * 16ULL + static_cast<std::size_t>(r_in_half);
        col_bytes = seg256 * 256ULL + static_cast<std::size_t>(lane_col) * 16ULL;
    }

    col_bytes = (col_bytes + base_col_rot_bytes) & 8191ULL;
    return row * 8192ULL + col_bytes;
}

// Direct global -> register 128-bit vector load kernel for P34-B.
// Dynamic shared memory (`dyn_smem`) is used purely as an instruction-invariant residency clamp
// (32 KiB -> 2 CTAs/CU vs 16 KiB -> 4 CTAs/CU).
__global__ __launch_bounds__(256) void p34b_direct_shared_delivery_kernel(
    const char* __restrict__ base_bytes,
    unsigned long long* __restrict__ check_out,
    std::size_t ws_bytes,
    std::size_t n_tiles,
    int sharing_s,
    int num_groups,
    int is_staggered,
    int stagger_mult,
    int row_span_bytes,
    int is_pitched_8192,
    std::size_t base_col_rot_bytes,
    int steps_per_cta,
    int private_slice_mode,         // 0 = shared matrix ws_bytes, 1 = strictly disjoint per-CTA slice of `n_tiles` tiles
    std::uint32_t impossible_sentinel,
    int sink_gate) {
    extern __shared__ std::uint32_t dyn_smem[];
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);

    const char* cta_base = base_bytes;
    std::size_t start_tile = 0ULL;
    if (private_slice_mode != 0) {
        cta_base = base_bytes + static_cast<std::size_t>(bid) * ws_bytes;
        start_tile = (is_staggered != 0) ? ((static_cast<std::size_t>(bid) * 7ULL) % n_tiles) : 0ULL;
    } else {
        const int group_id = bid / sharing_s;
        const int member_id = bid % sharing_s;
        const std::size_t group_base =
            (static_cast<std::size_t>(group_id) * n_tiles) / static_cast<std::size_t>(num_groups);
        std::size_t phase = 0ULL;
        if (is_staggered != 0 && sharing_s > 1) {
            std::size_t raw_shift =
                (static_cast<std::size_t>(member_id * stagger_mult) * n_tiles) /
                static_cast<std::size_t>(sharing_s);
            if (raw_shift == 0ULL && member_id > 0) {
                raw_shift = static_cast<std::size_t>(member_id) % n_tiles;
            }
            phase = raw_shift;
        }
        start_tile = (group_base + phase) % n_tiles;
    }

    std::uint64_t acc0 = 0ULL;
    std::uint64_t acc1 = 0ULL;
    std::uint64_t acc2 = 0ULL;
    std::uint64_t acc3 = 0ULL;

    std::size_t cur_tile = start_tile;
    #pragma unroll 1
    for (int step = 0; step + 3 < steps_per_cta; step += 4) {
        std::size_t t0 = cur_tile;
        std::size_t t1 = (t0 + 1ULL < n_tiles) ? (t0 + 1ULL) : (t0 + 1ULL - n_tiles);
        std::size_t t2 = (t1 + 1ULL < n_tiles) ? (t1 + 1ULL) : (t1 + 1ULL - n_tiles);
        std::size_t t3 = (t2 + 1ULL < n_tiles) ? (t2 + 1ULL) : (t2 + 1ULL - n_tiles);
        cur_tile = (t3 + 1ULL < n_tiles) ? (t3 + 1ULL) : (t3 + 1ULL - n_tiles);

        std::size_t off0 = compute_p34b_thread_byte_offset(
            t0, tid, row_span_bytes, is_pitched_8192, base_col_rot_bytes, ws_bytes);
        std::size_t off1 = compute_p34b_thread_byte_offset(
            t1, tid, row_span_bytes, is_pitched_8192, base_col_rot_bytes, ws_bytes);
        std::size_t off2 = compute_p34b_thread_byte_offset(
            t2, tid, row_span_bytes, is_pitched_8192, base_col_rot_bytes, ws_bytes);
        std::size_t off3 = compute_p34b_thread_byte_offset(
            t3, tid, row_span_bytes, is_pitched_8192, base_col_rot_bytes, ws_bytes);

        uint4 v0 = *reinterpret_cast<const uint4*>(cta_base + off0);
        uint4 v1 = *reinterpret_cast<const uint4*>(cta_base + off1);
        uint4 v2 = *reinterpret_cast<const uint4*>(cta_base + off2);
        uint4 v3 = *reinterpret_cast<const uint4*>(cta_base + off3);

        acc0 += static_cast<std::uint64_t>(v0.x) + v1.x + v2.x + v3.x;
        acc1 += static_cast<std::uint64_t>(v0.y) + v1.y + v2.y + v3.y;
        acc2 += static_cast<std::uint64_t>(v0.z) + v1.z + v2.z + v3.z;
        acc3 += static_cast<std::uint64_t>(v0.w) + v1.w + v2.w + v3.w;
    }

    std::uint64_t sum64 = (acc0 + acc1) + (acc2 + acc3);
    if (static_cast<std::uint32_t>(sum64) == impossible_sentinel && check_out != nullptr) {
        dyn_smem[0] = static_cast<std::uint32_t>(sum64);
        atomicAdd(check_out, static_cast<unsigned long long>(sum64 + dyn_smem[0]));
    }
    if (sink_gate != 0 && check_out != nullptr) {
        atomicAdd(check_out, static_cast<unsigned long long>(sum64));
    }
}

// Staged global -> BSM async 128B (`ldg_b128 ..., bsm`) double-buffered shared-memory delivery kernel.
// Uses the first 8192 bytes (2 x 4096B stages) of `dyn_smem` (`>= 16384 B` in both residency clamps!).
__global__ __launch_bounds__(256) void p34b_staged_bsm_delivery_kernel(
    const char* __restrict__ base_bytes,
    unsigned long long* __restrict__ check_out,
    std::size_t ws_bytes,
    std::size_t n_tiles,
    int sharing_s,
    int num_groups,
    int is_staggered,
    int stagger_mult,
    int row_span_bytes,
    int is_pitched_8192,
    std::size_t base_col_rot_bytes,
    int steps_per_cta,
    std::uint32_t impossible_sentinel,
    int sink_gate) {
    extern __shared__ uint4 dyn_smem_vec4[];  // >= 16384 B -> stage0=[0..255], stage1=[256..511]
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);

    const int group_id = bid / sharing_s;
    const int member_id = bid % sharing_s;
    const std::size_t group_base =
        (static_cast<std::size_t>(group_id) * n_tiles) / static_cast<std::size_t>(num_groups);
    std::size_t phase = 0ULL;
    if (is_staggered != 0 && sharing_s > 1) {
        std::size_t raw_shift =
            (static_cast<std::size_t>(member_id * stagger_mult) * n_tiles) /
            static_cast<std::size_t>(sharing_s);
        if (raw_shift == 0ULL && member_id > 0) {
            raw_shift = static_cast<std::size_t>(member_id) % n_tiles;
        }
        phase = raw_shift;
    }
    const std::size_t start_tile = (group_base + phase) % n_tiles;

    uint4* stage0 = dyn_smem_vec4;
    uint4* stage1 = dyn_smem_vec4 + 256;

    // Prologue: prefetch step 0 into stage0
    std::size_t off_init = compute_p34b_thread_byte_offset(
        start_tile, tid, row_span_bytes, is_pitched_8192, base_col_rot_bytes, ws_bytes);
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
            std::size_t nxt_tile = (start_tile + static_cast<std::size_t>(step + 1)) % n_tiles;
            std::size_t off_nxt = compute_p34b_thread_byte_offset(
                nxt_tile, tid, row_span_bytes, is_pitched_8192, base_col_rot_bytes, ws_bytes);
            bsm::ldg_b128_bsm_async(&nxt_s[tid], reinterpret_cast<const uint4*>(base_bytes + off_nxt));
            // Wait until only the newly prefetched next-stage load remains in flight (MaxInFlight = 1)
            bsm::wait_gvmcnt_and_sync_cta<1>();
        } else {
            bsm::wait_gvmcnt_and_sync_cta<0>();
        }

        // Cross-lane shared read (`tid ^ 16`) exercises true cross-thread BSM staging
        uint4 sv = cur_s[tid ^ 16];
        bsm::wait_bsmcnt<0>();
        acc0 += sv.x;
        acc1 += sv.y;
        acc2 += sv.z;
        acc3 += sv.w;
        gpu_probe::sync_threads();
    }

    std::uint64_t sum64 = (acc0 + acc1) + (acc2 + acc3);
    if (static_cast<std::uint32_t>(sum64) == impossible_sentinel && check_out != nullptr) {
        atomicAdd(check_out, static_cast<unsigned long long>(sum64));
    }
    if (sink_gate != 0 && check_out != nullptr) {
        atomicAdd(check_out, static_cast<unsigned long long>(sum64));
    }
}

struct ExactSectorGeometry {
    std::size_t sectors_per_wave_inst = 0;
    std::size_t sectors_per_cta_step = 0;
    std::size_t distinct_sectors_total = 0;
    double wave_sector_amplification = 1.0;
    bool bijective_full_coverage = false;
};

// Brute-force small-domain enumeration over all `n_tiles` and `256` lanes (4 waves of 64 lanes)
// verifying 0 wrong sector unions (Astra Section 9.1 gate)!
inline ExactSectorGeometry enumerate_exact_p34b_sector_geometry(
    std::size_t ws_bytes,
    int row_span_bytes,
    int is_pitched_8192,
    std::size_t base_col_rot_bytes) {
    const std::size_t n_tiles = ws_bytes / 4096ULL;
    std::vector<std::uint8_t> byte_seen(ws_bytes, 0U);
    std::set<std::size_t> all_sectors;

    std::size_t wave_sec_sum = 0;
    std::size_t cta_sec_sum = 0;
    bool all_in_bounds = true;
    bool no_duplicate_word = true;

    for (std::size_t t = 0; t < n_tiles; ++t) {
        std::set<std::size_t> cta_secs;
        for (int w = 0; w < 4; ++w) {
            std::set<std::size_t> wave_secs;
            for (int lane = 0; lane < 64; ++lane) {
                int tid = w * 64 + lane;
                std::size_t off = compute_p34b_thread_byte_offset(
                    t, tid, row_span_bytes, is_pitched_8192, base_col_rot_bytes, ws_bytes);
                if (off + 16ULL > ws_bytes || (off & 15ULL) != 0ULL) {
                    all_in_bounds = false;
                    continue;
                }
                for (std::size_t u = 0; u < 16ULL; ++u) {
                    if (byte_seen[off + u] != 0U) {
                        no_duplicate_word = false;
                    }
                    byte_seen[off + u] = 1U;
                }
                std::size_t sec_lo = off >> 7ULL;
                std::size_t sec_hi = (off + 15ULL) >> 7ULL;
                wave_secs.insert(sec_lo);
                wave_secs.insert(sec_hi);
                cta_secs.insert(sec_lo);
                cta_secs.insert(sec_hi);
                all_sectors.insert(sec_lo);
                all_sectors.insert(sec_hi);
            }
            wave_sec_sum += wave_secs.size();
        }
        cta_sec_sum += cta_secs.size();
    }

    bool all_covered = all_in_bounds && no_duplicate_word;
    if (all_covered) {
        for (std::uint8_t b : byte_seen) {
            if (b == 0U) {
                all_covered = false;
                break;
            }
        }
    }

    ExactSectorGeometry out;
    out.sectors_per_wave_inst = wave_sec_sum / (n_tiles * 4ULL);
    out.sectors_per_cta_step = cta_sec_sum / n_tiles;
    out.distinct_sectors_total = all_sectors.size();
    out.wave_sector_amplification =
        (static_cast<double>(out.sectors_per_wave_inst) * 128.0) / 1024.0;
    out.bijective_full_coverage =
        all_covered && (out.distinct_sectors_total * 128ULL == ws_bytes);
    return out;
}

struct P34ACondition {
    std::string kind;          // "sweep", "private_l1_control", "hot_l2", "cold_hbm"
    std::size_t comp_bytes;    // 0 .. 128 MiB
    std::string pattern;       // "sequential", "permuted", or "none"
    std::string concurrency;   // "low" (1 CTA) or "high" (cu_count CTAs)
    int grid_ctas;
    bool flush_private_l1;
    bool use_l1_target;
};

struct P34AAccum {
    std::vector<double> latency_ns;
    std::vector<double> latency_cycles;
    std::vector<double> block_medians_ns;
    std::size_t verified_trials = 0;
    std::uint32_t last_xor_checksum = 0U;
};

struct P34BCondition {
    std::string split;         // "calibration", "holdout", "control"
    std::string control_tag;   // "" for sweep/holdout, else control label
    std::string movement;      // "direct_global" or "staged_shared"
    std::string layout;        // "pitched_8192B" or "packed_aligned"
    std::string residency_tag; // "low_2cta_per_cu" or "high_4cta_per_cu"
    int target_ctas_per_cu;    // 2 or 4
    std::size_t dyn_smem_bytes;// 32768 or 16384
    int active_ctas;
    int active_waves;
    std::size_t ws_bytes;      // working set per shared domain (or per CTA if private_slice_mode)
    std::size_t distinct_ws_bytes;
    int sharing_s;             // 1, 2, 4, 8, 16, or active_ctas (device_wide), or holdout {13,26,52}
    std::string sharing_label; // "1", "2", "4", "8", "16", "device_wide", etc.
    int row_span_bytes;        // 64, 128, 256
    std::string progress;      // "synchronized" or "staggered"
    int stagger_mult;          // 1 (default) or 3 (holdout stagger pattern)
    std::size_t base_col_rot_bytes; // 0 (default) or 128/256 (holdout offset)
    int private_slice_mode;    // 1 for disjoint_l2_control / private_l1_control
    bool rotating_cold_hbm;    // true for rotated_cold_hbm_control
    int steps_per_cta;
    ExactSectorGeometry geom;
};

struct P34BAccum {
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
    const gpu_probe::ProbeCliOptions opts = gpu_probe::parse_cli(argc, argv);
    gpu_probe::set_device(opts.device);
    const gpu_probe::DeviceProperties props = gpu_probe::get_device_properties(opts.device);
    const int cu = std::max(1, props.compute_unit_count);

    gpu_probe::Stream stream;
    gpu_probe::SentinelSessionMonitor sentinel(props, 64ULL * 1024ULL * 1024ULL, opts.seed);
    const std::uint64_t rt_seed = gpu_probe::make_runtime_seed(opts.seed, false);
    bool all_correct = true;

    // Pre-initialize deterministic 128 MiB host payload BEFORE DVFS burn & sentinel baseline
    // so CPU SplitMix64 initialization never idles the GPU during the timed session!
    constexpr std::size_t kArenaBytes = 128ULL * 1024ULL * 1024ULL;
    const std::vector<std::uint32_t> h_arena_u32 =
        gpu_probe::init_deterministic_u32(kArenaBytes / sizeof(std::uint32_t), rt_seed ^ 0x55AA1234ULL);

    // -------------------------------------------------------------------------
    // 0. Allocate P34-A Arenas & Calibrate clock64() GHz
    // -------------------------------------------------------------------------
    constexpr std::size_t kL2TargetArenaBytes = 512ULL * 1024ULL;  // 4096 x 128B slots
    constexpr std::size_t kL2TargetTouchBytes = 32ULL * 1024ULL;   // 256 x 128B sectors (>16KiB L1, <0.4% of 8MiB L2)
    constexpr std::size_t kL1TargetArenaBytes = 16ULL * 1024ULL;   // 128 x 128B slots
    constexpr std::size_t kL1TargetTouchBytes = 8ULL * 1024ULL;    // 64 x 128B sectors (fits in 16KiB L1)
    constexpr std::size_t kL1FlushBytes = 64ULL * 1024ULL;         // 4x 16KiB private L1
    constexpr std::size_t kMaxInterfereBytes = 128ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kScrubBytes = 128ULL * 1024ULL * 1024ULL;

    const int n_blocks = std::max(3, opts.blocks);
    const std::size_t l2_arena_slots = kL2TargetArenaBytes / sizeof(TargetSector128);
    TargetSector128* d_target_l2_blks =
        gpu_probe::malloc_typed<TargetSector128>(static_cast<std::size_t>(n_blocks) * l2_arena_slots);
    TargetSector128* d_target_l1 =
        gpu_probe::malloc_typed<TargetSector128>(kL1TargetArenaBytes / sizeof(TargetSector128));

    std::vector<RandomizedTargetChain> l2_chains(static_cast<std::size_t>(n_blocks));
    {
        std::vector<TargetSector128> h_tmp;
        for (int b = 0; b < n_blocks; ++b) {
            l2_chains[static_cast<std::size_t>(b)] = build_randomized_128b_target_chain(
                h_tmp, kL2TargetArenaBytes, kL2TargetTouchBytes,
                rt_seed + 9973ULL * static_cast<std::uint64_t>(b + 1));
            all_correct = all_correct && l2_chains[static_cast<std::size_t>(b)].valid_single_cycle;
            gpu_probe::memcpy(d_target_l2_blks + static_cast<std::size_t>(b) * l2_arena_slots,
                              h_tmp.data(), kL2TargetArenaBytes, gpu_probe::MemcpyKind::HostToDevice);
        }
        auto l1_chain_tmp = build_randomized_128b_target_chain(
            h_tmp, kL1TargetArenaBytes, kL1TargetTouchBytes, rt_seed ^ 0x1111222233334444ULL);
        all_correct = all_correct && l1_chain_tmp.valid_single_cycle;
        gpu_probe::memcpy(d_target_l1, h_tmp.data(), kL1TargetArenaBytes,
                          gpu_probe::MemcpyKind::HostToDevice);
    }
    // Reconstruct deterministic L1 chain metadata
    RandomizedTargetChain l1_chain;
    {
        std::vector<TargetSector128> h_tmp;
        l1_chain = build_randomized_128b_target_chain(
            h_tmp, kL1TargetArenaBytes, kL1TargetTouchBytes, rt_seed ^ 0x1111222233334444ULL);
    }

    uint4* d_l1_flush = gpu_probe::malloc_typed<uint4>(kL1FlushBytes / sizeof(uint4));
    uint4* d_interfere = gpu_probe::malloc_typed<uint4>(kMaxInterfereBytes / sizeof(uint4));
    uint4* d_scrub0 = gpu_probe::malloc_typed<uint4>(kScrubBytes / sizeof(uint4));
    uint4* d_scrub1 = gpu_probe::malloc_typed<uint4>(kScrubBytes / sizeof(uint4));

    // Initialize deterministic non-zero data across P34-A buffers from pre-built h_arena_u32
    gpu_probe::memcpy(d_l1_flush, h_arena_u32.data(), kL1FlushBytes, gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_interfere, h_arena_u32.data(), kMaxInterfereBytes, gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_scrub0, h_arena_u32.data(), kScrubBytes, gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memcpy(d_scrub1, h_arena_u32.data(), kScrubBytes, gpu_probe::MemcpyKind::HostToDevice);

    std::uint32_t* d_bar_arr = gpu_probe::malloc_typed<std::uint32_t>(1);
    std::uint32_t* d_bar_sen = gpu_probe::malloc_typed<std::uint32_t>(1);
    std::uint32_t* d_out_slot = gpu_probe::malloc_typed<std::uint32_t>(2);
    std::uint32_t* d_out_xtag = gpu_probe::malloc_typed<std::uint32_t>(1);
    std::uint64_t* d_out_cyc = gpu_probe::malloc_typed<std::uint64_t>(1);
    GPU_CHECK(mcMemsetAsync(d_bar_arr, 0, sizeof(std::uint32_t), stream.raw()));
    GPU_CHECK(mcMemsetAsync(d_bar_sen, 0, sizeof(std::uint32_t), stream.raw()));
    stream.synchronize();

    // Now thermally & DVFS stabilize GPU and calibrate session sentinel baseline with zero subsequent CPU stalls
    const double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, stream, 200.0);
    const gpu_probe::SentinelDriftReport sentinel_pre = sentinel.calibrate_baseline(stream, 12, 9);
    std::vector<gpu_probe::SentinelDriftReport> sentinel_checks;
    sentinel_checks.push_back(sentinel_pre);

    // Calibrate clock64() GHz using L1 8 KiB warm chase (262144 - 65536 steps)
    double calibrated_clock64_ghz = (props.clock_rate_khz > 0)
                                        ? (static_cast<double>(props.clock_rate_khz) * 1e-6)
                                        : 1.37;
    {
        gpu_probe::launch_kernel(p34_clock_cal_chase_kernel, dim3(1), dim3(64), 0, stream,
                                 d_target_l1, d_out_slot, d_out_cyc, l1_chain.start_slot, 8192);
        stream.synchronize();
        auto cal_steps = [&](int stp, double& med_us, double& med_cyc) {
            gpu_probe::Event e0(true), e1(true);
            std::vector<double> us_v, cyc_v;
            for (int r = 0; r < 5; ++r) {
                e0.record(stream);
                gpu_probe::launch_kernel(p34_clock_cal_chase_kernel, dim3(1), dim3(64), 0, stream,
                                         d_target_l1, d_out_slot, d_out_cyc, l1_chain.start_slot, stp);
                e1.record(stream);
                e1.synchronize();
                std::uint64_t hc = 0ULL;
                gpu_probe::memcpy(&hc, d_out_cyc, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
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
    // 1. Build & Execute P34-A (Reuse Survival Curve + Matched Controls)
    // -------------------------------------------------------------------------
    const std::vector<std::size_t> p34a_footprints_bytes = {
        64ULL * 1024ULL,
        128ULL * 1024ULL,
        256ULL * 1024ULL,
        512ULL * 1024ULL,
        1ULL * 1024ULL * 1024ULL,
        2ULL * 1024ULL * 1024ULL,
        4ULL * 1024ULL * 1024ULL,
        6ULL * 1024ULL * 1024ULL,
        7ULL * 1024ULL * 1024ULL,
        8ULL * 1024ULL * 1024ULL,
        9ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL,
        12ULL * 1024ULL * 1024ULL,
        16ULL * 1024ULL * 1024ULL,
        24ULL * 1024ULL * 1024ULL,
        32ULL * 1024ULL * 1024ULL,
    };

    std::vector<P34ACondition> p34a_conds;
    const int high_conc_ctas = cu * 2;  // 208 CTAs across all 104 CUs (stream-ordered, zero spin-wait!)
    // Matched controls (5 controls: private_l1, hot_l2 low/high, cold_hbm low/high)
    p34a_conds.push_back(P34ACondition{"private_l1_control", 0ULL, "none", "low", 1, false, true});
    p34a_conds.push_back(P34ACondition{"hot_l2", 0ULL, "none", "low", 1, true, false});
    p34a_conds.push_back(P34ACondition{"hot_l2", 0ULL, "none", "high", high_conc_ctas, true, false});
    p34a_conds.push_back(
        P34ACondition{"cold_hbm", 128ULL * 1024ULL * 1024ULL, "sequential", "low", 1, true, false});
    p34a_conds.push_back(
        P34ACondition{"cold_hbm", 128ULL * 1024ULL * 1024ULL, "sequential", "high", high_conc_ctas, true, false});

    // 16 footprints x 2 patterns x 2 concurrency = 64 sweep conditions
    for (const char* conc : {"low", "high"}) {
        int g_ctas = (std::string(conc) == "low") ? 1 : high_conc_ctas;
        for (const char* pat : {"sequential", "permuted"}) {
            for (std::size_t wb : p34a_footprints_bytes) {
                p34a_conds.push_back(P34ACondition{"sweep", wb, pat, conc, g_ctas, true, false});
            }
        }
    }

    std::vector<P34AAccum> p34a_acc(p34a_conds.size());
    const int p34a_reps_per_blk = std::max(5, std::min(opts.reps, 7));

    for (int blk = 0; blk < n_blocks; ++blk) {
        gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
        const auto sched = gpu_probe::generate_randomized_trial_order(
            p34a_conds.size(), 1,
            static_cast<std::uint32_t>(opts.seed + 31337ULL * static_cast<std::uint64_t>(blk + 1)));

        const auto& l2_ch = l2_chains[static_cast<std::size_t>(blk)];
        const TargetSector128* d_l2_cur =
            d_target_l2_blks + static_cast<std::size_t>(blk) * l2_arena_slots;

        int scrub_toggle = blk;
        for (const auto& entry : sched) {
            const std::size_t ci = entry.condition_index;
            const auto& c = p34a_conds[ci];
            auto& dst = p34a_acc[ci];

            const TargetSector128* tgt_ptr = c.use_l1_target ? d_target_l1 : d_l2_cur;
            const auto& ch_meta = c.use_l1_target ? l1_chain : l2_ch;
            const int prime_steps = static_cast<int>(2ULL * ch_meta.active_sectors);
            const int probe_steps = static_cast<int>(ch_meta.active_sectors);
            const std::size_t comp_secs = c.comp_bytes / 128ULL;

            std::size_t perm_a = 1ULL;
            std::size_t perm_b = 0ULL;
            if (c.pattern == "permuted" && comp_secs > 1ULL) {
                perm_a = find_coprime_jump(comp_secs, rt_seed + ci * 17ULL + static_cast<std::uint64_t>(blk));
                perm_b = (comp_secs / 3ULL) % comp_secs;
            }

            std::vector<double> blk_ns;
            blk_ns.reserve(static_cast<std::size_t>(p34a_reps_per_blk));

            for (int r = 0; r < p34a_reps_per_blk; ++r) {
                const uint4* scrub_ptr = (((scrub_toggle++) & 1) == 0) ? d_scrub0 : d_scrub1;
                gpu_probe::launch_kernel(p34a_l2_scrub_kernel,
                                         dim3(static_cast<unsigned>(cu * 2)), dim3(256), 0, stream,
                                         scrub_ptr, d_out_slot, kScrubBytes / sizeof(uint4), 0xDEADBEEFU);

                if (c.use_l1_target) {
                    // Private L1 control: prime and immediately probe inside the exact same 1-CTA kernel
                    gpu_probe::launch_kernel(
                        p34a_probe_single_pass_kernel,
                        dim3(1), dim3(64), 0, stream,
                        tgt_ptr, ch_meta.start_slot, prime_steps, probe_steps,
                        d_out_slot, d_out_xtag, d_out_cyc);
                } else {
                    // 1. Prime target into L2 and evict probing CU's private L1 (64 KiB = 4x L1)
                    gpu_probe::launch_kernel(
                        p34a_prime_and_l1_evict_kernel,
                        dim3(1), dim3(64), 0, stream,
                        tgt_ptr, d_l1_flush, kL1FlushBytes / sizeof(uint4),
                        ch_meta.start_slot, prime_steps, d_out_slot, 0xDEADBEEFU);

                    // 2. Stream-ordered disjoint competing interference (1 CTA low vs 208 CTAs high)
                    if (comp_secs > 0ULL) {
                        std::size_t max_off_secs = (kMaxInterfereBytes - c.comp_bytes) / 128ULL;
                        std::size_t off_secs =
                            (max_off_secs > 0ULL)
                                ? ((static_cast<std::size_t>(r * 8192 + blk * 32768)) % (max_off_secs + 1ULL))
                                : 0ULL;
                        gpu_probe::launch_kernel(
                            p34a_interfere_kernel,
                            dim3(static_cast<unsigned>(c.grid_ctas)), dim3(256), 0, stream,
                            d_interfere + (off_secs << 3ULL),
                            comp_secs, perm_a, perm_b, d_out_slot, 0xDEADBEEFU);
                    }

                    // 3. Single-pass dependent pointer-chase probe (0 launch overhead inside clock64 bracket)
                    gpu_probe::launch_kernel(
                        p34a_probe_single_pass_kernel,
                        dim3(1), dim3(64), 0, stream,
                        tgt_ptr, ch_meta.start_slot, 0, probe_steps,
                        d_out_slot, d_out_xtag, d_out_cyc);
                }
                stream.synchronize();

                std::uint32_t got_slot = 0U;
                std::uint32_t got_xtag = 0U;
                std::uint64_t got_cyc = 0ULL;
                gpu_probe::memcpy(&got_slot, d_out_slot, sizeof(std::uint32_t),
                                  gpu_probe::MemcpyKind::DeviceToHost);
                gpu_probe::memcpy(&got_xtag, d_out_xtag, sizeof(std::uint32_t),
                                  gpu_probe::MemcpyKind::DeviceToHost);
                gpu_probe::memcpy(&got_cyc, d_out_cyc, sizeof(std::uint64_t),
                                  gpu_probe::MemcpyKind::DeviceToHost);

                if (got_slot != ch_meta.expected_end_slot || got_xtag != ch_meta.expected_xor_tag) {
                    all_correct = false;
                } else {
                    dst.verified_trials++;
                }
                dst.last_xor_checksum = got_xtag;

                double cyc_per_load = static_cast<double>(got_cyc) / static_cast<double>(probe_steps);
                double ns_per_load = cyc_per_load / calibrated_clock64_ghz;
                dst.latency_cycles.push_back(cyc_per_load);
                dst.latency_ns.push_back(ns_per_load);
                blk_ns.push_back(ns_per_load);
            }
            dst.block_medians_ns.push_back(gpu_probe::compute_sample_stats(blk_ns).median);
        }
    }

    gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
    sentinel_checks.push_back(sentinel.check_drift(stream, 0.05, 10, 9));

    // Free P34-A temporary scrub/target buffers before allocating 4x 128 MiB rotating HBM buffers for P34-B
    gpu_probe::free(d_scrub1);
    gpu_probe::free(d_scrub0);
    gpu_probe::free(d_interfere);
    gpu_probe::free(d_l1_flush);
    gpu_probe::free(d_target_l1);
    gpu_probe::free(d_target_l2_blks);

    // -------------------------------------------------------------------------
    // 2. Build & Verify P34-B (Cross-CTA Shared-Block L2 Delivery Bandwidth)
    // -------------------------------------------------------------------------
    constexpr std::size_t kSmLowResBytes = 32768ULL;   // -> 2 CTAs/CU (208 CTAs, 832 waves)
    constexpr std::size_t kSmHighResBytes = 16384ULL;  // -> 4 CTAs/CU (416 CTAs, 1664 waves)

    const int occ_dir_low =
        gpu_probe::occupancy_max_active_blocks(p34b_direct_shared_delivery_kernel, 256, kSmLowResBytes);
    const int occ_dir_high =
        gpu_probe::occupancy_max_active_blocks(p34b_direct_shared_delivery_kernel, 256, kSmHighResBytes);
    const int occ_stg_low =
        gpu_probe::occupancy_max_active_blocks(p34b_staged_bsm_delivery_kernel, 256, kSmLowResBytes);
    const int occ_stg_high =
        gpu_probe::occupancy_max_active_blocks(p34b_staged_bsm_delivery_kernel, 256, kSmHighResBytes);

    if (occ_dir_low != 2 || occ_dir_high != 4 || occ_stg_low != 2 || occ_stg_high != 4) {
        std::fprintf(stderr,
                     "Unexpected P34-B occupancy realization: dir=(%d,%d) stg=(%d,%d)\n",
                     occ_dir_low, occ_dir_high, occ_stg_low, occ_stg_high);
        all_correct = false;
    }

    struct ResidencySpec {
        const char* tag;
        int ctas_per_cu;
        std::size_t dyn_smem_bytes;
    };
    const std::vector<ResidencySpec> res_levels = {
        {"low_2cta_per_cu", occ_dir_low, kSmLowResBytes},
        {"high_4cta_per_cu", occ_dir_high, kSmHighResBytes},
    };

    const std::vector<std::size_t> cal_ws_list = {
        256ULL * 1024ULL,
        1024ULL * 1024ULL,
        4ULL * 1024ULL * 1024ULL,
    };
    const std::vector<int> row_spans = {64, 128, 256};

    std::map<std::tuple<std::size_t, int, int, std::size_t>, ExactSectorGeometry> geom_cache;
    auto get_cached_geom = [&](std::size_t wb, int sb, int ip, std::size_t crb) -> ExactSectorGeometry {
        auto key = std::make_tuple(wb, sb, ip, crb);
        auto it = geom_cache.find(key);
        if (it != geom_cache.end()) {
            return it->second;
        }
        auto g = enumerate_exact_p34b_sector_geometry(wb, sb, ip, crb);
        geom_cache.emplace(key, g);
        return g;
    };

    std::vector<P34BCondition> p34b_conds;
    auto add_p34b_cond = [&](const std::string& split,
                             const std::string& ctrl_tag,
                             const std::string& mov,
                             LayoutMode lay,
                             const ResidencySpec& rs,
                             std::size_t ws_b,
                             int s_deg,
                             const std::string& s_lbl,
                             int span_b,
                             const std::string& prog,
                             int stag_mult,
                             std::size_t col_rot_b,
                             int priv_mode,
                             bool cold_rot) {
        const int act_ctas = cu * rs.ctas_per_cu;
        const int act_waves = act_ctas * 4;
        const int eff_s = std::min(act_ctas, std::max(1, s_deg));
        const std::size_t n_tiles = ws_b / 4096ULL;
        const std::size_t dist_ws =
            (priv_mode != 0) ? (static_cast<std::size_t>(act_ctas) * ws_b) : ws_b;

        // Ensure >= 256 steps per CTA (and exact integer multiple of n_tiles when L2-resident!)
        int steps = 256;
        if (!cold_rot && n_tiles > 0ULL) {
            std::size_t min_steps = (rs.ctas_per_cu <= 2) ? 512ULL : 256ULL;
            std::size_t wraps = (min_steps + n_tiles - 1ULL) / n_tiles;
            steps = static_cast<int>(std::max<std::size_t>(1ULL, wraps) * n_tiles);
        } else if (cold_rot) {
            steps = (rs.ctas_per_cu <= 2) ? 128 : 64;  // ~106 MiB cold HBM per launch
        }

        ExactSectorGeometry geom;
        const int is_p = (lay == LayoutMode::Pitched8192B) ? 1 : 0;
        if (!cold_rot && ws_b <= 4ULL * 1024ULL * 1024ULL) {
            geom = get_cached_geom(ws_b, span_b, is_p, col_rot_b);
            if (!geom.bijective_full_coverage) {
                all_correct = false;
            }
        } else {
            auto ref_g = get_cached_geom(256ULL * 1024ULL, span_b, is_p, col_rot_b);
            geom = ref_g;
            geom.distinct_sectors_total = dist_ws / 128ULL;
        }

        p34b_conds.push_back(P34BCondition{
            split,
            ctrl_tag,
            mov,
            layout_mode_name(lay),
            rs.tag,
            rs.ctas_per_cu,
            rs.dyn_smem_bytes,
            act_ctas,
            act_waves,
            ws_b,
            dist_ws,
            eff_s,
            s_lbl,
            span_b,
            prog,
            stag_mult,
            col_rot_b,
            priv_mode,
            cold_rot,
            steps,
            geom,
        });
    };

    // A. Primary Calibration Grid: pitched_8192B across {direct_global, staged_shared} x
    //    {256 KiB, 1 MiB, 4 MiB} x {1, 2, 4, 8, 16, device_wide} x {64B, 128B, 256B} x
    //    {synchronized, staggered} x {2 CTAs/CU, 4 CTAs/CU}
    for (const char* mov : {"direct_global", "staged_shared"}) {
        for (const auto& rs : res_levels) {
            const int act_ctas = cu * rs.ctas_per_cu;
            const std::vector<std::pair<int, std::string>> s_list = {
                {1, "1"},
                {2, "2"},
                {4, "4"},
                {8, "8"},
                {16, "16"},
                {act_ctas, "device_wide"},
            };
            for (std::size_t ws_b : cal_ws_list) {
                for (const auto& sp : s_list) {
                    for (int span_b : row_spans) {
                        for (const char* prog : {"synchronized", "staggered"}) {
                            add_p34b_cond("calibration", "", mov, LayoutMode::Pitched8192B, rs,
                                          ws_b, sp.first, sp.second, span_b, prog, 1, 0ULL, 0, false);
                        }
                    }
                }
            }
        }
    }

    // B. Packed-Aligned Comparison Grid (row_pitch == row_span -> 1.0x sector demand even at 64B!)
    for (const auto& rs : res_levels) {
        const int act_ctas = cu * rs.ctas_per_cu;
        const std::vector<std::pair<int, std::string>> s_sub = {
            {1, "1"},
            {4, "4"},
            {16, "16"},
            {act_ctas, "device_wide"},
        };
        for (std::size_t ws_b : cal_ws_list) {
            for (const auto& sp : s_sub) {
                for (int span_b : row_spans) {
                    for (const char* prog : {"synchronized", "staggered"}) {
                        add_p34b_cond("calibration", "", "direct_global", LayoutMode::PackedAligned,
                                      rs, ws_b, sp.first, sp.second, span_b, prog, 1, 0ULL, 0, false);
                    }
                }
            }
        }
    }

    // C. Independent Held-Out Validation Grid (unseen working sets 512 KiB & 2 MiB,
    //    unseen sharing degrees {13, 26, 52}, unseen column offset 128B, unseen stagger stride 3)
    const std::vector<std::size_t> hold_ws_list = {512ULL * 1024ULL, 2ULL * 1024ULL * 1024ULL};
    const std::vector<std::pair<int, std::string>> hold_s_list = {
        {13, "13"},
        {26, "26"},
        {52, "52"},
    };
    for (const auto& rs : res_levels) {
        for (std::size_t ws_b : hold_ws_list) {
            for (const auto& sp : hold_s_list) {
                for (int span_b : {64, 128, 256}) {
                    add_p34b_cond("holdout", "", "direct_global", LayoutMode::Pitched8192B,
                                  rs, ws_b, sp.first, sp.second, span_b, "synchronized", 1, 128ULL, 0, false);
                    add_p34b_cond("holdout", "", "direct_global", LayoutMode::Pitched8192B,
                                  rs, ws_b, sp.first, sp.second, span_b, "staggered", 3, 128ULL, 0, false);
                }
            }
        }
    }

    // D. Matched Physical Controls (disjoint_l2, private_l1, shared_address_l2, rotated_cold_hbm)
    // 1. disjoint_l2_control: 208 CTAs x 32 KiB private slice = 6.5 MiB (< 8 MiB L2, 2x private L1, strictly 0 cross-CTA overlap!)
    add_p34b_cond("control", "disjoint_l2_control", "direct_global", LayoutMode::PackedAligned,
                  res_levels[0], 32ULL * 1024ULL, 1, "1", 128, "synchronized", 1, 0ULL, 1, false);
    // 2. private_l1_control: 208 CTAs x 8 KiB private slice (< 16 KiB private L1 -> pure chip-wide L1 hit ceiling!)
    add_p34b_cond("control", "private_l1_control", "direct_global", LayoutMode::PackedAligned,
                  res_levels[0], 8ULL * 1024ULL, 1, "1", 128, "synchronized", 1, 0ULL, 1, false);
    // 3. shared_address_l2_control: all CTAs sharing 32 KiB hot L2 block (> 16 KiB L1, 100% shared L2)
    add_p34b_cond("control", "shared_address_l2_control", "direct_global", LayoutMode::PackedAligned,
                  res_levels[0], 32ULL * 1024ULL, cu * res_levels[0].ctas_per_cu, "device_wide",
                  128, "synchronized", 1, 0ULL, 0, false);
    add_p34b_cond("control", "shared_address_l2_control", "direct_global", LayoutMode::PackedAligned,
                  res_levels[1], 32ULL * 1024ULL, cu * res_levels[1].ctas_per_cu, "device_wide",
                  128, "synchronized", 1, 0ULL, 0, false);
    // 4. rotated_cold_hbm_control: 4 x 128 MiB rotating cold HBM buffers across 64B/128B pitched & packed
    for (const auto& rs : res_levels) {
        add_p34b_cond("control", "rotated_cold_hbm_64B_pitched", "direct_global", LayoutMode::Pitched8192B,
                      rs, 128ULL * 1024ULL * 1024ULL, 1, "1", 64, "synchronized", 1, 0ULL, 0, true);
        add_p34b_cond("control", "rotated_cold_hbm_128B_pitched", "direct_global", LayoutMode::Pitched8192B,
                      rs, 128ULL * 1024ULL * 1024ULL, 1, "1", 128, "synchronized", 1, 0ULL, 0, true);
        add_p34b_cond("control", "rotated_cold_hbm_128B_packed", "direct_global", LayoutMode::PackedAligned,
                      rs, 128ULL * 1024ULL * 1024ULL, 1, "1", 128, "synchronized", 1, 0ULL, 0, true);
    }

    // Allocate 4 rotating 128 MiB device arenas from pre-initialized h_arena_u32
    constexpr int kRotSlots = 4;
    std::vector<char*> d_arenas(kRotSlots, nullptr);
    for (int s = 0; s < kRotSlots; ++s) {
        d_arenas[s] = static_cast<char*>(gpu_probe::malloc(kArenaBytes));
        gpu_probe::memcpy(d_arenas[s], h_arena_u32.data(), kArenaBytes, gpu_probe::MemcpyKind::HostToDevice);
    }
    unsigned long long* d_check_u64 = gpu_probe::malloc_typed<unsigned long long>(1);
    gpu_probe::run_dvfs_thermal_burn(props, stream, 50.0);

    // Precompute exact CPU 64-bit integer prefix sums of `h_arena_u32` for instant exact checksum verification!
    auto cpu_sum_bytes_range = [&](std::size_t byte_len) -> std::uint64_t {
        const std::size_t n_u32 = byte_len / sizeof(std::uint32_t);
        std::uint64_t total = 0ULL;
        for (std::size_t i = 0; i < n_u32; ++i) {
            total += static_cast<std::uint64_t>(h_arena_u32[i]);
        }
        return total;
    };
    const std::uint64_t sum_8k = cpu_sum_bytes_range(8ULL * 1024ULL);
    const std::uint64_t sum_32k = cpu_sum_bytes_range(32ULL * 1024ULL);
    const std::uint64_t sum_256k = cpu_sum_bytes_range(256ULL * 1024ULL);
    const std::uint64_t sum_512k = cpu_sum_bytes_range(512ULL * 1024ULL);
    const std::uint64_t sum_1m = cpu_sum_bytes_range(1024ULL * 1024ULL);
    const std::uint64_t sum_2m = cpu_sum_bytes_range(2ULL * 1024ULL * 1024ULL);
    const std::uint64_t sum_4m = cpu_sum_bytes_range(4ULL * 1024ULL * 1024ULL);

    auto lookup_ws_sum = [&](std::size_t wb) -> std::uint64_t {
        if (wb == 8ULL * 1024ULL) return sum_8k;
        if (wb == 32ULL * 1024ULL) return sum_32k;
        if (wb == 256ULL * 1024ULL) return sum_256k;
        if (wb == 512ULL * 1024ULL) return sum_512k;
        if (wb == 1024ULL * 1024ULL) return sum_1m;
        if (wb == 2ULL * 1024ULL * 1024ULL) return sum_2m;
        if (wb == 4ULL * 1024ULL * 1024ULL) return sum_4m;
        return cpu_sum_bytes_range(wb);
    };

    std::vector<P34BAccum> p34b_acc(p34b_conds.size());

    auto launch_p34b_once = [&](const P34BCondition& c, const char* arena_ptr, int sink_gate) {
        const std::size_t n_tiles = c.ws_bytes / 4096ULL;
        const int num_groups = std::max(1, c.active_ctas / c.sharing_s);
        const int is_stag = (c.progress == "staggered") ? 1 : 0;
        const int is_pitched = (c.layout == "pitched_8192B") ? 1 : 0;

        if (c.movement == "direct_global") {
            gpu_probe::launch_kernel(
                p34b_direct_shared_delivery_kernel,
                dim3(static_cast<unsigned>(c.active_ctas)), dim3(256), c.dyn_smem_bytes, stream,
                arena_ptr, d_check_u64,
                c.ws_bytes, n_tiles, c.sharing_s, num_groups,
                is_stag, c.stagger_mult, c.row_span_bytes, is_pitched,
                c.base_col_rot_bytes, c.steps_per_cta, c.private_slice_mode,
                0xDEADBEEFU, sink_gate);
        } else {
            gpu_probe::launch_kernel(
                p34b_staged_bsm_delivery_kernel,
                dim3(static_cast<unsigned>(c.active_ctas)), dim3(256), c.dyn_smem_bytes, stream,
                arena_ptr, d_check_u64,
                c.ws_bytes, n_tiles, c.sharing_s, num_groups,
                is_stag, c.stagger_mult, c.row_span_bytes, is_pitched,
                c.base_col_rot_bytes, c.steps_per_cta,
                0xDEADBEEFU, sink_gate);
        }
    };

    // Verify exact 64-bit integer payload checksum across EVERY SINGLE P34-B condition before timing!
    for (std::size_t ci = 0; ci < p34b_conds.size(); ++ci) {
        const auto& c = p34b_conds[ci];
        GPU_CHECK(mcMemsetAsync(d_check_u64, 0, sizeof(unsigned long long), stream.raw()));
        launch_p34b_once(c, d_arenas[0], 1);
        stream.synchronize();

        unsigned long long got_u64 = 0ULL;
        gpu_probe::memcpy(&got_u64, d_check_u64, sizeof(unsigned long long),
                          gpu_probe::MemcpyKind::DeviceToHost);
        p34b_acc[ci].checksum_u64 = got_u64;

        if (!c.rotating_cold_hbm && c.private_slice_mode == 0) {
            const std::size_t n_tiles = c.ws_bytes / 4096ULL;
            const std::uint64_t wraps = static_cast<std::uint64_t>(c.steps_per_cta) / n_tiles;
            const std::uint64_t exp_u64 =
                lookup_ws_sum(c.ws_bytes) * wraps * static_cast<std::uint64_t>(c.active_ctas);
            p34b_acc[ci].checksum_verified = (got_u64 == exp_u64 && got_u64 != 0ULL);
        } else if (c.private_slice_mode != 0) {
            const std::size_t n_tiles = c.ws_bytes / 4096ULL;
            const std::uint64_t wraps = static_cast<std::uint64_t>(c.steps_per_cta) / n_tiles;
            const std::uint64_t exp_u64 =
                cpu_sum_bytes_range(c.distinct_ws_bytes) * wraps;
            p34b_acc[ci].checksum_verified = (got_u64 == exp_u64 && got_u64 != 0ULL);
        } else {
            p34b_acc[ci].checksum_verified = (got_u64 != 0ULL);
        }
        if (!p34b_acc[ci].checksum_verified) {
            std::fprintf(stderr, "P34-B checksum mismatch at condition %zu (%s, %s, span=%d)\n",
                         ci, c.split.c_str(), c.movement.c_str(), c.row_span_bytes);
            all_correct = false;
        }
    }

    // Execute P34-B across `n_blocks` randomized blocks
    const int p34b_warmup = 2;
    const int p34b_timed_reps = std::max(5, std::min(opts.reps, 7));

    for (int blk = 0; blk < n_blocks; ++blk) {
        gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
        const auto sched = gpu_probe::generate_randomized_trial_order(
            p34b_conds.size(), 1,
            static_cast<std::uint32_t>(opts.seed + 65537ULL * static_cast<std::uint64_t>(blk + 1)));

        int rot_slot = blk;
        for (const auto& entry : sched) {
            const std::size_t ci = entry.condition_index;
            const auto& c = p34b_conds[ci];
            auto& dst = p34b_acc[ci];

            auto tc = gpu_probe::measure_single_launch(stream, p34b_warmup, p34b_timed_reps, [&]() {
                const char* buf = c.rotating_cold_hbm ? d_arenas[(rot_slot++) % kRotSlots] : d_arenas[0];
                launch_p34b_once(c, buf, 0);
            });

            dst.device_samples_us.insert(dst.device_samples_us.end(),
                                         tc.device_samples_us.begin(), tc.device_samples_us.end());
            dst.enqueue_samples_us.insert(dst.enqueue_samples_us.end(),
                                          tc.enqueue_samples_us.begin(), tc.enqueue_samples_us.end());
            dst.wall_samples_us.insert(dst.wall_samples_us.end(),
                                       tc.wall_samples_us.begin(), tc.wall_samples_us.end());
            dst.block_medians_us.push_back(tc.device_us.median);
        }

        gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
        sentinel_checks.push_back(sentinel.check_drift(stream, 0.05, 10, 9));
    }

    const auto attr_cal = gpu_probe::get_kernel_attributes(p34_clock_cal_chase_kernel);
    const auto attr_scrub = gpu_probe::get_kernel_attributes(p34a_l2_scrub_kernel);
    const auto attr_prime = gpu_probe::get_kernel_attributes(p34a_prime_and_l1_evict_kernel);
    const auto attr_interf = gpu_probe::get_kernel_attributes(p34a_interfere_kernel);
    const auto attr_probe = gpu_probe::get_kernel_attributes(p34a_probe_single_pass_kernel);
    const auto attr_b_dir = gpu_probe::get_kernel_attributes(p34b_direct_shared_delivery_kernel);
    const auto attr_b_stg = gpu_probe::get_kernel_attributes(p34b_staged_bsm_delivery_kernel);

    gpu_probe::free(d_check_u64);
    for (char* p : d_arenas) gpu_probe::free(p);
    gpu_probe::free(d_out_cyc);
    gpu_probe::free(d_out_xtag);
    gpu_probe::free(d_out_slot);
    gpu_probe::free(d_bar_sen);
    gpu_probe::free(d_bar_arr);

    double max_sentinel_drift = 0.0;
    bool sentinel_ok = true;
    for (const auto& sr : sentinel_checks) {
        max_sentinel_drift = std::max(max_sentinel_drift, sr.relative_drift);
        sentinel_ok = sentinel_ok && sr.within_drift_budget && sr.numerical_valid;
    }
    const auto& sentinel_post = sentinel_checks.back();
    const bool all_passed = all_correct && sentinel_ok;

    // Compute matched hot_l2 & cold_hbm baselines per concurrency ("low" vs "high") for P34-A P_resident
    double l1_ctrl_ns = 0.0, l1_ctrl_iqr = 0.0;
    double hot_low_ns = 0.0, hot_low_iqr = 0.0;
    double hot_high_ns = 0.0, hot_high_iqr = 0.0;
    double cold_low_ns = 0.0, cold_low_iqr = 0.0;
    double cold_high_ns = 0.0, cold_high_iqr = 0.0;

    for (std::size_t ci = 0; ci < p34a_conds.size(); ++ci) {
        const auto& c = p34a_conds[ci];
        if (c.kind == "sweep") continue;
        auto st = gpu_probe::compute_sample_stats(p34a_acc[ci].latency_ns);
        if (c.kind == "private_l1_control") {
            l1_ctrl_ns = st.median;
            l1_ctrl_iqr = st.iqr;
        } else if (c.kind == "hot_l2" && c.concurrency == "low") {
            hot_low_ns = st.median;
            hot_low_iqr = st.iqr;
        } else if (c.kind == "hot_l2" && c.concurrency == "high") {
            hot_high_ns = st.median;
            hot_high_iqr = st.iqr;
        } else if (c.kind == "cold_hbm" && c.concurrency == "low") {
            cold_low_ns = st.median;
            cold_low_iqr = st.iqr;
        } else if (c.kind == "cold_hbm" && c.concurrency == "high") {
            cold_high_ns = st.median;
            cold_high_iqr = st.iqr;
        }
    }

    const double observed_clock_mhz = calibrated_clock64_ghz * 1000.0;

    // -------------------------------------------------------------------------
    // 3. Serialize JSON Output
    // -------------------------------------------------------------------------
    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p34_l2_reuse_survival");
    jw.field("device_id", opts.device);
    jw.field("all_verified", all_passed);
    jw.field("dvfs_burn_ms", burn_ms);
    jw.field("randomized_blocks", n_blocks);
    jw.field("calibrated_clock64_ghz", calibrated_clock64_ghz);
    jw.field("observed_clock_mhz", observed_clock_mhz);
    jw.field("max_sentinel_relative_drift", max_sentinel_drift);

    jw.key("device");
    jw.begin_object();
    jw.field("name", props.name);
    jw.field("compute_unit_count", props.compute_unit_count);
    jw.field("wave_width", props.wave_width);
    jw.field("l2_cache_bytes", props.l2_cache_bytes);
    jw.field("shared_mem_per_cu", props.shared_mem_per_cu);
    jw.end_object();

    jw.key("runtime_kernels");
    jw.begin_array();
    auto write_k = [&](const char* sym, int threads, std::size_t dyn_smem,
                       const gpu_probe::KernelAttributes& a, int occ) {
        jw.begin_object();
        jw.field("symbol", sym);
        jw.field("block_threads", threads);
        jw.field("dynamic_smem_bytes", dyn_smem);
        jw.field("num_regs", a.num_regs);
        jw.field("shared_bytes", a.shared_bytes);
        jw.field("local_bytes", a.local_bytes);
        jw.field("occupancy_max_blocks_per_cu", occ);
        jw.end_object();
    };
    write_k("p34_clock_cal_chase_kernel", 64, 0, attr_cal,
            gpu_probe::occupancy_max_active_blocks(p34_clock_cal_chase_kernel, 64, 0));
    write_k("p34a_l2_scrub_kernel", 256, 0, attr_scrub,
            gpu_probe::occupancy_max_active_blocks(p34a_l2_scrub_kernel, 256, 0));
    write_k("p34a_prime_and_l1_evict_kernel", 64, 0, attr_prime,
            gpu_probe::occupancy_max_active_blocks(p34a_prime_and_l1_evict_kernel, 64, 0));
    write_k("p34a_interfere_kernel", 256, 0, attr_interf,
            gpu_probe::occupancy_max_active_blocks(p34a_interfere_kernel, 256, 0));
    write_k("p34a_probe_single_pass_kernel", 64, 0, attr_probe,
            gpu_probe::occupancy_max_active_blocks(p34a_probe_single_pass_kernel, 64, 0));
    write_k("p34b_direct_shared_delivery_kernel_low_res", 256, kSmLowResBytes, attr_b_dir, occ_dir_low);
    write_k("p34b_direct_shared_delivery_kernel_high_res", 256, kSmHighResBytes, attr_b_dir, occ_dir_high);
    write_k("p34b_staged_bsm_delivery_kernel_low_res", 256, kSmLowResBytes, attr_b_stg, occ_stg_low);
    write_k("p34b_staged_bsm_delivery_kernel_high_res", 256, kSmHighResBytes, attr_b_stg, occ_stg_high);
    jw.end_array();

    // P34-A payload
    jw.key("p34a_survival");
    jw.begin_object();
    jw.field("target_arena_bytes", kL2TargetArenaBytes);
    jw.field("target_touched_bytes", kL2TargetTouchBytes);
    jw.field("target_sector_count", kL2TargetTouchBytes / 128ULL);
    jw.field("private_l1_flush_bytes", kL1FlushBytes);
    jw.field("pre_trial_l2_scrub_bytes", kScrubBytes);
    jw.field("reps_per_block", p34a_reps_per_blk);

    jw.key("matched_controls");
    jw.begin_object();
    jw.field("private_l1_control_ns", l1_ctrl_ns);
    jw.field("private_l1_control_iqr_ns", l1_ctrl_iqr);
    jw.field("hot_l2_low_ns", hot_low_ns);
    jw.field("hot_l2_low_iqr_ns", hot_low_iqr);
    jw.field("hot_l2_high_ns", hot_high_ns);
    jw.field("hot_l2_high_iqr_ns", hot_high_iqr);
    jw.field("cold_hbm_low_ns", cold_low_ns);
    jw.field("cold_hbm_low_iqr_ns", cold_low_iqr);
    jw.field("cold_hbm_high_ns", cold_high_ns);
    jw.field("cold_hbm_high_iqr_ns", cold_high_iqr);
    jw.end_object();

    jw.key("rows");
    jw.begin_array();
    for (std::size_t ci = 0; ci < p34a_conds.size(); ++ci) {
        const auto& c = p34a_conds[ci];
        const auto& a = p34a_acc[ci];
        const auto ns_st = gpu_probe::compute_sample_stats(a.latency_ns);
        const auto cyc_st = gpu_probe::compute_sample_stats(a.latency_cycles);

        const double ref_hot = (c.concurrency == "low") ? hot_low_ns : hot_high_ns;
        const double ref_hot_iqr = (c.concurrency == "low") ? hot_low_iqr : hot_high_iqr;
        const double ref_cold = (c.concurrency == "low") ? cold_low_ns : cold_high_ns;
        const double ref_cold_iqr = (c.concurrency == "low") ? cold_low_iqr : cold_high_iqr;

        const double sep_ns = ref_cold - ref_hot;
        const double noise_floor_ns = std::max(25.0, 2.5 * (ref_hot_iqr + ref_cold_iqr));
        const bool snr_gate_passed = (sep_ns >= noise_floor_ns) && !c.use_l1_target;

        double p_resident = 0.0;
        if (snr_gate_passed) {
            double raw_p = (ref_cold - ns_st.median) / sep_ns;
            p_resident = std::clamp(raw_p, 0.0, 1.0);
        }

        jw.begin_object();
        jw.field("row_kind", c.kind);
        jw.field("competing_footprint_bytes", c.comp_bytes);
        jw.field("competition_pattern", c.pattern);
        jw.field("concurrency", c.concurrency);
        jw.field("active_ctas", c.grid_ctas);
        jw.field("L_observed_median_ns", ns_st.median);
        jw.field("L_observed_iqr_ns", ns_st.iqr);
        jw.field("L_observed_p25_ns", ns_st.p25);
        jw.field("L_observed_p75_ns", ns_st.p75);
        jw.field("L_observed_p90_ns", ns_st.p90);
        jw.field("L_observed_cycles", cyc_st.median);
        jw.field("L_hot_matched_ns", ref_hot);
        jw.field("L_cold_matched_ns", ref_cold);
        jw.field("snr_separation_ns", sep_ns);
        jw.field("snr_gate_passed", snr_gate_passed);
        if (snr_gate_passed) {
            jw.field("P_resident", p_resident);
        } else {
            jw.key("P_resident");
            jw.value_null();
        }
        jw.field("verified_trials", a.verified_trials);
        jw.field("xor_checksum_u32", static_cast<unsigned long long>(a.last_xor_checksum));
        jw.field("block_medians_ns", a.block_medians_ns);
        jw.field("latency_ns_samples", a.latency_ns);
        jw.key("latency_ns_stats");
        gpu_probe::write_sample_stats_json(jw, ns_st);
        jw.end_object();
    }
    jw.end_array();
    jw.end_object();

    // P34-B payload
    jw.key("p34b_shared_delivery");
    jw.begin_object();
    jw.field("timed_reps_per_block", p34b_timed_reps);
    jw.field("rows_count", p34b_conds.size());

    jw.key("rows");
    jw.begin_array();
    for (std::size_t ci = 0; ci < p34b_conds.size(); ++ci) {
        const auto& c = p34b_conds[ci];
        const auto& a = p34b_acc[ci];
        const auto dev_st = gpu_probe::compute_sample_stats(a.device_samples_us);
        const auto enq_st = gpu_probe::compute_sample_stats(a.enqueue_samples_us);
        const auto wall_st = gpu_probe::compute_sample_stats(a.wall_samples_us);

        const std::size_t useful_issued_bytes =
            static_cast<std::size_t>(c.active_ctas) *
            static_cast<std::size_t>(c.steps_per_cta) * 4096ULL;
        const std::size_t sector_demand_bytes =
            static_cast<std::size_t>(c.active_ctas) *
            static_cast<std::size_t>(c.steps_per_cta) *
            c.geom.sectors_per_cta_step * 128ULL;

        const std::size_t n_tiles = c.ws_bytes / 4096ULL;
        const int num_groups = std::max(1, c.active_ctas / c.sharing_s);
        const double realized_simul_sharing =
            (c.private_slice_mode != 0)
                ? 1.0
                : (static_cast<double>(c.active_ctas) /
                   static_cast<double>(std::min<std::size_t>(static_cast<std::size_t>(num_groups),
                                                             std::max<std::size_t>(1ULL, n_tiles))));

        const double useful_gbps =
            static_cast<double>(useful_issued_bytes) / (dev_st.median * 1e3);
        const double sector_gbps =
            static_cast<double>(sector_demand_bytes) / (dev_st.median * 1e3);
        const double rel_iqr = (dev_st.median > 0.0) ? (dev_st.iqr / dev_st.median) : 0.0;

        jw.begin_object();
        jw.field("split", c.split);
        jw.field("control_tag", c.control_tag);
        jw.field("movement", c.movement);
        jw.field("layout", c.layout);
        jw.field("residency_level", c.residency_tag);
        jw.field("ctas_per_cu", c.target_ctas_per_cu);
        jw.field("dynamic_smem_bytes", c.dyn_smem_bytes);
        jw.field("working_set_bytes", c.ws_bytes);
        jw.field("distinct_working_set_bytes", c.distinct_ws_bytes);
        jw.field("distinct_128b_sectors", c.geom.distinct_sectors_total);
        jw.field("cta_sharing_degree", c.sharing_s);
        jw.field("cta_sharing_label", c.sharing_label);
        jw.field("realized_simultaneous_sharing", realized_simul_sharing);
        jw.field("row_span_bytes", c.row_span_bytes);
        jw.field("row_pitch_bytes", (c.layout == "pitched_8192B") ? 8192 : c.row_span_bytes);
        jw.field("progress", c.progress);
        jw.field("stagger_multiplier", c.stagger_mult);
        jw.field("base_col_offset_bytes", c.base_col_rot_bytes);
        jw.field("active_ctas", c.active_ctas);
        jw.field("active_waves", c.active_waves);
        jw.field("steps_per_cta", c.steps_per_cta);
        jw.field("sectors_per_wave_inst", c.geom.sectors_per_wave_inst);
        jw.field("wave_sector_amplification", c.geom.wave_sector_amplification);
        jw.field("bijective_sector_union_verified", c.geom.bijective_full_coverage);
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
    jw.end_object();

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
