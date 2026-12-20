// Probe P31: Memory transaction & coalescing response surface (Field 21: access_response)
// and candidate sector-size transition data for Tier-2 transaction_model (status="inferred").
// Sweeps lane address pattern a_l = a_0 + delta + l * s across:
//   - Element widths {1, 2, 4, 8, 16} bytes
//   - Base alignment offsets delta in {0, 4, 16, 32, 64, 128} bytes
//   - Active lane masks {64, 32, 16, 8, 1}
//   - Strides {0 (broadcast), 1, 2, 4, 8, 16, 32, 64} elements + controlled unique-line indirect gather/scatter
//   - Read vs non-overlapping write, warm (L2-resident) vs rotating (cold HBM) working sets.

#include "gpu_perf_sim/hw_probe/adapters/maca.hpp"
#include "gpu_perf_sim/hw_probe/common/harness.hpp"
#include "gpu_perf_sim/hw_probe/common/measurement.hpp"
#include "gpu_perf_sim/hw_probe/common/validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

namespace {

struct __attribute__((packed, aligned(4))) Packed8B {
    std::uint32_t w0;
    std::uint32_t w1;
};

struct __attribute__((packed, aligned(4))) Packed16B {
    std::uint32_t w0;
    std::uint32_t w1;
    std::uint32_t w2;
    std::uint32_t w3;
};

template <typename ElemT>
__device__ __forceinline__ std::uint64_t elem_to_u64(const ElemT& v);

template <>
__device__ __forceinline__ std::uint64_t elem_to_u64<std::uint8_t>(const std::uint8_t& v) {
    return static_cast<std::uint64_t>(v);
}

template <>
__device__ __forceinline__ std::uint64_t elem_to_u64<std::uint16_t>(const std::uint16_t& v) {
    return static_cast<std::uint64_t>(v);
}

template <>
__device__ __forceinline__ std::uint64_t elem_to_u64<std::uint32_t>(const std::uint32_t& v) {
    return static_cast<std::uint64_t>(v);
}

template <>
__device__ __forceinline__ std::uint64_t elem_to_u64<std::uint64_t>(const std::uint64_t& v) {
    return (v & 0xFFFFFFFFULL) + (v >> 32);
}

template <>
__device__ __forceinline__ std::uint64_t elem_to_u64<uint4>(const uint4& v) {
    return static_cast<std::uint64_t>(v.x) + static_cast<std::uint64_t>(v.y) +
           static_cast<std::uint64_t>(v.z) + static_cast<std::uint64_t>(v.w);
}

template <>
__device__ __forceinline__ std::uint64_t elem_to_u64<Packed8B>(const Packed8B& v) {
    return static_cast<std::uint64_t>(v.w0) + static_cast<std::uint64_t>(v.w1);
}

template <>
__device__ __forceinline__ std::uint64_t elem_to_u64<Packed16B>(const Packed16B& v) {
    return static_cast<std::uint64_t>(v.w0) + static_cast<std::uint64_t>(v.w1) +
           static_cast<std::uint64_t>(v.w2) + static_cast<std::uint64_t>(v.w3);
}

template <typename ElemT>
__device__ __forceinline__ ElemT make_write_elem(std::uint32_t tag);

template <>
__device__ __forceinline__ std::uint8_t make_write_elem<std::uint8_t>(std::uint32_t tag) {
    return static_cast<std::uint8_t>((tag & 0x7FU) + 1U);
}

template <>
__device__ __forceinline__ std::uint16_t make_write_elem<std::uint16_t>(std::uint32_t tag) {
    return static_cast<std::uint16_t>((tag & 0x3FFFU) + 3U);
}

template <>
__device__ __forceinline__ std::uint32_t make_write_elem<std::uint32_t>(std::uint32_t tag) {
    return (tag ^ 0x5A5AA5A5U) | 1U;
}

template <>
__device__ __forceinline__ std::uint64_t make_write_elem<std::uint64_t>(std::uint32_t tag) {
    return (static_cast<std::uint64_t>(tag ^ 0x13579BDFU) << 32) | static_cast<std::uint64_t>(tag | 1U);
}

template <>
__device__ __forceinline__ uint4 make_write_elem<uint4>(std::uint32_t tag) {
    return uint4{tag + 1U, tag + 2U, tag + 3U, tag + 4U};
}

template <>
__device__ __forceinline__ Packed8B make_write_elem<Packed8B>(std::uint32_t tag) {
    return Packed8B{tag | 1U, tag ^ 0x13579BDFU};
}

template <>
__device__ __forceinline__ Packed16B make_write_elem<Packed16B>(std::uint32_t tag) {
    return Packed16B{tag + 1U, tag + 2U, tag + 3U, tag + 4U};
}

// Generic affine lane-pattern read kernel:
//   a_l(m) = base_ptr + delta_bytes + (m % ring_waves) * wave_pitch_bytes + l * stride_elems * sizeof(ElemT)
template <typename ElemT>
__global__ __launch_bounds__(256) void p31_affine_read_kernel(
    const std::uint8_t* __restrict__ base_ptr,
    unsigned long long* __restrict__ check_sum,
    std::size_t delta_bytes,
    std::size_t wave_pitch_bytes,
    std::size_t ring_waves,
    std::size_t total_wave_ops,
    int active_lanes,
    int stride_elems,
    std::uint64_t impossible_sentinel,
    int sink_gate) {
    constexpr int kWave = gpu_probe::warp_width();
    const int lane = static_cast<int>(threadIdx.x) & (kWave - 1);
    const int wave_in_cta = static_cast<int>(threadIdx.x) / kWave;
    const std::size_t waves_per_cta = static_cast<std::size_t>(blockDim.x) / kWave;
    const std::size_t global_wave =
        static_cast<std::size_t>(blockIdx.x) * waves_per_cta + static_cast<std::size_t>(wave_in_cta);
    const std::size_t total_waves = static_cast<std::size_t>(gridDim.x) * waves_per_cta;

    std::uint64_t acc = 0ULL;
    if (lane < active_lanes) {
        const std::size_t lane_byte_off =
            delta_bytes + static_cast<std::size_t>(lane) * static_cast<std::size_t>(stride_elems) * sizeof(ElemT);
        for (std::size_t m = global_wave; m < total_wave_ops; m += total_waves) {
            const std::size_t slot = (m < ring_waves) ? m : (m % ring_waves);
            const ElemT* ptr =
                reinterpret_cast<const ElemT*>(base_ptr + slot * wave_pitch_bytes + lane_byte_off);
            acc += elem_to_u64<ElemT>(*ptr);
        }
    }

    if (acc == impossible_sentinel && check_sum != nullptr) {
        atomicAdd(check_sum, static_cast<unsigned long long>(acc));
    }
    if (sink_gate != 0 && lane < active_lanes && check_sum != nullptr) {
        atomicAdd(check_sum, static_cast<unsigned long long>(acc));
    }
}

GPU_PROBE_HOST_DEVICE __forceinline__ std::uint32_t make_wave_iter_slot_tag(
    std::size_t global_wave,
    std::size_t iter_t,
    std::size_t slot,
    std::size_t lane) {
    std::uint64_t x = (global_wave + 1ULL) * 0x9E3779B97F4A7C15ULL;
    x ^= (iter_t + 1ULL) * 0xBF58476D1CE4E5B9ULL;
    x ^= (slot + 1ULL) * 0x94D049BB133111EBULL;
    x ^= (lane + 1ULL) * 0xD6E8FEB86659FD93ULL;
    x ^= (x >> 29);
    return static_cast<std::uint32_t>(x & 0xFFFFFFFFULL);
}

// Generic affine lane-pattern non-overlapping write kernel.
// When `private_ring_depth > 0` (warm L2 ring), each wave `w` writes EXCLUSIVELY to its private
// ring slots `slot(w, t) = w * R_w + (t % R_w)` (`total_waves * R_w <= ring_waves`), eliminating
// all cross-wave write aliasing!
template <typename ElemT>
__global__ __launch_bounds__(256) void p31_affine_write_kernel(
    std::uint8_t* __restrict__ base_ptr,
    std::size_t delta_bytes,
    std::size_t wave_pitch_bytes,
    std::size_t ring_waves,
    std::size_t private_ring_depth,
    std::size_t total_wave_ops,
    int active_lanes,
    int stride_elems) {
    constexpr int kWave = gpu_probe::warp_width();
    const int lane = static_cast<int>(threadIdx.x) & (kWave - 1);
    const int wave_in_cta = static_cast<int>(threadIdx.x) / kWave;
    const std::size_t waves_per_cta = static_cast<std::size_t>(blockDim.x) / kWave;
    const std::size_t global_wave =
        static_cast<std::size_t>(blockIdx.x) * waves_per_cta + static_cast<std::size_t>(wave_in_cta);
    const std::size_t total_waves = static_cast<std::size_t>(gridDim.x) * waves_per_cta;

    const int eff_active = (stride_elems == 0) ? 1 : active_lanes;
    if (lane < eff_active) {
        const std::size_t lane_byte_off =
            delta_bytes + static_cast<std::size_t>(lane) * static_cast<std::size_t>(stride_elems) * sizeof(ElemT);
        std::size_t t = 0ULL;
        for (std::size_t m = global_wave; m < total_wave_ops; m += total_waves, ++t) {
            const std::size_t slot = (private_ring_depth > 0ULL)
                                         ? (global_wave * private_ring_depth + (t % private_ring_depth))
                                         : ((m < ring_waves) ? m : (m % ring_waves));
            ElemT* ptr = reinterpret_cast<ElemT*>(base_ptr + slot * wave_pitch_bytes + lane_byte_off);
            const std::uint32_t tag =
                make_wave_iter_slot_tag(global_wave, t, slot, static_cast<std::size_t>(lane));
            *ptr = make_write_elem<ElemT>(tag);
        }
    }
}

// Controlled unique-line random indirect gather (read) and non-overlapping scatter (write).
// Each wave uses a precomputed 64-entry byte-offset table `d_lane_offsets` within a 4096B wave region,
// guaranteed to touch exactly `U` distinct 64B cache sectors per wave!
template <typename ElemT>
__global__ __launch_bounds__(256) void p31_indirect_gather_kernel(
    const std::uint8_t* __restrict__ base_ptr,
    const std::uint32_t* __restrict__ lane_byte_offsets,
    unsigned long long* __restrict__ check_sum,
    std::size_t wave_pitch_bytes,
    std::size_t ring_waves,
    std::size_t total_wave_ops,
    int active_lanes,
    std::uint64_t impossible_sentinel,
    int sink_gate) {
    constexpr int kWave = gpu_probe::warp_width();
    const int lane = static_cast<int>(threadIdx.x) & (kWave - 1);
    const int wave_in_cta = static_cast<int>(threadIdx.x) / kWave;
    const std::size_t waves_per_cta = static_cast<std::size_t>(blockDim.x) / kWave;
    const std::size_t global_wave =
        static_cast<std::size_t>(blockIdx.x) * waves_per_cta + static_cast<std::size_t>(wave_in_cta);
    const std::size_t total_waves = static_cast<std::size_t>(gridDim.x) * waves_per_cta;

    std::uint64_t acc = 0ULL;
    if (lane < active_lanes) {
        for (std::size_t m = global_wave; m < total_wave_ops; m += total_waves) {
            const std::size_t slot = (m < ring_waves) ? m : (m % ring_waves);
            // Mix per-slot table row (16 precomputed random permutations) to prevent constant-offset hoisting
            const std::size_t table_row = (slot & 15ULL) * 64ULL;
            const std::size_t off_b = static_cast<std::size_t>(lane_byte_offsets[table_row + static_cast<std::size_t>(lane)]);
            const ElemT* ptr = reinterpret_cast<const ElemT*>(base_ptr + slot * wave_pitch_bytes + off_b);
            acc += elem_to_u64<ElemT>(*ptr);
        }
    }

    if (acc == impossible_sentinel && check_sum != nullptr) {
        atomicAdd(check_sum, static_cast<unsigned long long>(acc));
    }
    if (sink_gate != 0 && lane < active_lanes && check_sum != nullptr) {
        atomicAdd(check_sum, static_cast<unsigned long long>(acc));
    }
}

template <typename ElemT>
__global__ __launch_bounds__(256) void p31_indirect_scatter_kernel(
    std::uint8_t* __restrict__ base_ptr,
    const std::uint32_t* __restrict__ lane_byte_offsets,
    std::size_t wave_pitch_bytes,
    std::size_t ring_waves,
    std::size_t private_ring_depth,
    std::size_t total_wave_ops,
    int active_lanes) {
    constexpr int kWave = gpu_probe::warp_width();
    const int lane = static_cast<int>(threadIdx.x) & (kWave - 1);
    const int wave_in_cta = static_cast<int>(threadIdx.x) / kWave;
    const std::size_t waves_per_cta = static_cast<std::size_t>(blockDim.x) / kWave;
    const std::size_t global_wave =
        static_cast<std::size_t>(blockIdx.x) * waves_per_cta + static_cast<std::size_t>(wave_in_cta);
    const std::size_t total_waves = static_cast<std::size_t>(gridDim.x) * waves_per_cta;

    if (lane < active_lanes) {
        std::size_t t = 0ULL;
        for (std::size_t m = global_wave; m < total_wave_ops; m += total_waves, ++t) {
            const std::size_t slot = (private_ring_depth > 0ULL)
                                         ? (global_wave * private_ring_depth + (t % private_ring_depth))
                                         : ((m < ring_waves) ? m : (m % ring_waves));
            const std::size_t table_row = (slot & 15ULL) * 64ULL;
            const std::size_t off_b = static_cast<std::size_t>(lane_byte_offsets[table_row + static_cast<std::size_t>(lane)]);
            ElemT* ptr = reinterpret_cast<ElemT*>(base_ptr + slot * wave_pitch_bytes + off_b);
            const std::uint32_t tag =
                make_wave_iter_slot_tag(global_wave, t, slot, static_cast<std::size_t>(lane));
            *ptr = make_write_elem<ElemT>(tag);
        }
    }
}

struct TxCondition {
    std::string family;     // "stride_sweep", "alignment_sweep", "mask_sweep", "indirect_spread"
    std::string pattern;    // "affine" or "indirect"
    std::string op;         // "read" or "write"
    std::string ws_mode;    // "rotating" or "warm"
    int elem_bytes = 4;
    int delta_bytes = 0;
    int active_lanes = 64;
    int stride_elems = 1;
    int unique_64b_lines = 0;  // >0 for indirect
    int indirect_table_idx = -1;
};

struct TxAccum {
    std::vector<double> device_samples_us;
    std::vector<double> enqueue_samples_us;
    std::vector<double> wall_samples_us;
    std::vector<double> block_medians_us;
    std::size_t useful_bytes_per_launch = 0;
    std::size_t total_wave_ops = 0;
    std::size_t wave_pitch_bytes = 0;
    std::size_t ring_waves = 0;
    std::size_t private_ring_depth = 0;
    int launched_grid_ctas = 0;
    std::size_t active_waves = 0;
};

// Build 16 rows x 64 lanes of byte offsets inside a 4096-byte (64 x 64B lines) window
// touching exactly `unique_lines` distinct 64B lines per 64-lane wave.
// When `non_overlapping == true`, all 64 lane offsets in every row are strictly distinct!
inline std::vector<std::uint32_t> build_indirect_offset_table(
    int elem_bytes,
    int unique_lines,
    bool non_overlapping,
    std::uint64_t seed) {
    constexpr int kRows = 16;
    constexpr int kLanes = 64;
    constexpr int kMaxLines = 64;  // 64 * 64B = 4096B
    const int slots_per_line = 64 / elem_bytes;

    std::vector<std::uint32_t> table(kRows * kLanes, 0U);
    std::uint64_t rng = seed ^ (static_cast<std::uint64_t>(unique_lines) * 0xBF58476D1CE4E5B9ULL);

    for (int r = 0; r < kRows; ++r) {
        std::vector<int> line_pool(kMaxLines);
        std::iota(line_pool.begin(), line_pool.end(), 0);
        for (int i = kMaxLines - 1; i > 0; --i) {
            int j = static_cast<int>(gpu_probe::splitmix64_step(rng) % static_cast<std::uint64_t>(i + 1));
            std::swap(line_pool[i], line_pool[j]);
        }
        line_pool.resize(unique_lines);

        if (non_overlapping) {
            // Enumerate all distinct element slots inside the selected `unique_lines` 64B lines
            std::vector<std::uint32_t> candidate_offsets;
            candidate_offsets.reserve(static_cast<std::size_t>(unique_lines * slots_per_line));
            // First ensure at least 1 slot from each of the `unique_lines` lines is included!
            std::vector<std::uint32_t> chosen;
            chosen.reserve(kLanes);
            std::vector<std::uint32_t> extras;
            for (int li = 0; li < unique_lines; ++li) {
                int line_id = line_pool[li];
                for (int s = 0; s < slots_per_line; ++s) {
                    std::uint32_t off = static_cast<std::uint32_t>(line_id * 64 + s * elem_bytes);
                    if (s == 0) {
                        chosen.push_back(off);
                    } else {
                        extras.push_back(off);
                    }
                }
            }
            for (int i = static_cast<int>(extras.size()) - 1; i > 0; --i) {
                int j = static_cast<int>(gpu_probe::splitmix64_step(rng) % static_cast<std::uint64_t>(i + 1));
                std::swap(extras[i], extras[j]);
            }
            std::size_t ext_idx = 0;
            while (chosen.size() < static_cast<std::size_t>(kLanes) && ext_idx < extras.size()) {
                chosen.push_back(extras[ext_idx++]);
            }
            // Shuffle assignment across lanes 0..63
            for (int i = kLanes - 1; i > 0; --i) {
                int j = static_cast<int>(gpu_probe::splitmix64_step(rng) % static_cast<std::uint64_t>(i + 1));
                std::swap(chosen[i], chosen[j]);
            }
            for (int l = 0; l < kLanes; ++l) {
                table[r * kLanes + l] = chosen[l];
            }
        } else {
            // Gather: guarantee every one of `unique_lines` is hit at least once, distribute remaining lanes randomly
            std::vector<std::uint32_t> chosen(kLanes, 0U);
            for (int l = 0; l < kLanes; ++l) {
                int line_id = (l < unique_lines)
                                  ? line_pool[l]
                                  : line_pool[gpu_probe::splitmix64_step(rng) % static_cast<std::uint64_t>(unique_lines)];
                int slot_in_line =
                    static_cast<int>(gpu_probe::splitmix64_step(rng) % static_cast<std::uint64_t>(slots_per_line));
                chosen[l] = static_cast<std::uint32_t>(line_id * 64 + slot_in_line * elem_bytes);
            }
            for (int i = kLanes - 1; i > 0; --i) {
                int j = static_cast<int>(gpu_probe::splitmix64_step(rng) % static_cast<std::uint64_t>(i + 1));
                std::swap(chosen[i], chosen[j]);
            }
            for (int l = 0; l < kLanes; ++l) {
                table[r * kLanes + l] = chosen[l];
            }
        }
    }
    return table;
}

inline int count_sectors_per_wave_affine(int elem_bytes, int delta_bytes, int active_lanes,
                                         int stride_elems, int sector_bytes) {
    int prev_sec = -1;
    int count = 0;
    // Count distinct sectors covered across active lanes (sorted or set)
    std::vector<int> secs;
    secs.reserve(static_cast<std::size_t>(active_lanes * 2));
    for (int l = 0; l < active_lanes; ++l) {
        int start_b = delta_bytes + l * stride_elems * elem_bytes;
        int end_b = start_b + elem_bytes - 1;
        for (int s = start_b / sector_bytes; s <= end_b / sector_bytes; ++s) {
            secs.push_back(s);
        }
    }
    std::sort(secs.begin(), secs.end());
    for (int s : secs) {
        if (s != prev_sec) {
            ++count;
            prev_sec = s;
        }
    }
    return count;
}

}  // namespace

int main(int argc, char** argv) {
    auto opts = gpu_probe::parse_cli(argc, argv);
    gpu_probe::set_device(opts.device);
    auto props = gpu_probe::get_device_properties(opts.device);
    gpu_probe::Stream stream;

    constexpr unsigned kBlockThreads = 256;
    const int cu = std::max(1, props.compute_unit_count);
    const int grid_ctas = cu * 2;  // 208 CTAs = 832 active waves across device

    gpu_probe::SentinelSessionMonitor sentinel(props, 64ULL * 1024ULL * 1024ULL, opts.seed);
    double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, stream, 150.0);
    auto sentinel_base = sentinel.calibrate_baseline(stream, 12, 9);
    std::vector<gpu_probe::SentinelDriftReport> sentinel_checks;
    sentinel_checks.push_back(sentinel_base);

    // Allocate 2.0 GiB + 128 KiB raw arena, align base pointer to 65536 bytes!
    // Split into 4 rotating 512 MiB quadrants so consecutive rotating launches hit strictly cold HBM.
    constexpr std::size_t kQuadrantBytes = 512ULL * 1024ULL * 1024ULL;
    constexpr int kRotateSlots = 4;
    constexpr std::size_t kTotalArenaBytes = kQuadrantBytes * kRotateSlots;
    std::uint8_t* d_raw = gpu_probe::malloc_typed<std::uint8_t>(kTotalArenaBytes + 131072ULL);
    std::uintptr_t raw_addr = reinterpret_cast<std::uintptr_t>(d_raw);
    std::uintptr_t aligned_addr = (raw_addr + 65535ULL) & ~std::uintptr_t(65535ULL);
    std::uint8_t* d_arena = reinterpret_cast<std::uint8_t*>(aligned_addr);

    // Initialize a 64 MiB deterministic pattern on host and tile across the 2 GiB arena
    const std::uint64_t rt_seed = gpu_probe::make_runtime_seed(opts.seed, false);
    constexpr std::size_t kSeedChunkBytes = 64ULL * 1024ULL * 1024ULL;
    std::vector<std::uint32_t> h_seed_u32 =
        gpu_probe::init_deterministic_u32(kSeedChunkBytes / sizeof(std::uint32_t), rt_seed);
    for (std::size_t off = 0; off < kTotalArenaBytes; off += kSeedChunkBytes) {
        gpu_probe::memcpy(d_arena + off, h_seed_u32.data(), kSeedChunkBytes, gpu_probe::MemcpyKind::HostToDevice);
    }

    // Separate 512 MiB write scratch arena (64 KiB aligned) so writes never corrupt read reference data!
    std::uint8_t* d_w_raw = gpu_probe::malloc_typed<std::uint8_t>(kTotalArenaBytes + 131072ULL);
    std::uintptr_t w_aligned = (reinterpret_cast<std::uintptr_t>(d_w_raw) + 65535ULL) & ~std::uintptr_t(65535ULL);
    std::uint8_t* d_write_arena = reinterpret_cast<std::uint8_t*>(w_aligned);
    gpu_probe::memset(d_write_arena, 0, 64ULL * 1024ULL * 1024ULL);

    unsigned long long* d_check_sum = gpu_probe::malloc_typed<unsigned long long>(1);

    // Precompute indirect offset tables on device
    struct IndirectSpec {
        int elem_bytes;
        int unique_lines;
        bool non_overlapping;
        std::uint32_t* d_table;
        std::vector<std::uint32_t> h_table;
    };
    std::vector<IndirectSpec> indirect_tables;
    auto add_indirect_table = [&](int eb, int ul, bool non_ov) -> int {
        for (std::size_t i = 0; i < indirect_tables.size(); ++i) {
            if (indirect_tables[i].elem_bytes == eb && indirect_tables[i].unique_lines == ul &&
                indirect_tables[i].non_overlapping == non_ov) {
                return static_cast<int>(i);
            }
        }
        auto h_tab = build_indirect_offset_table(eb, ul, non_ov, rt_seed + indirect_tables.size() * 97ULL);
        std::uint32_t* d_tab = gpu_probe::malloc_typed<std::uint32_t>(h_tab.size());
        gpu_probe::memcpy(d_tab, h_tab.data(), h_tab.size() * sizeof(std::uint32_t), gpu_probe::MemcpyKind::HostToDevice);
        indirect_tables.push_back(IndirectSpec{eb, ul, non_ov, d_tab, std::move(h_tab)});
        return static_cast<int>(indirect_tables.size() - 1);
    };

    // Assemble balanced, comprehensive condition matrix covering all required axes
    std::vector<TxCondition> conds;
    const std::vector<int> elem_widths = {1, 2, 4, 8, 16};
    const std::vector<int> strides = {0, 1, 2, 4, 8, 16, 32, 64};
    const std::vector<int> deltas = {0, 4, 16, 32, 64, 128};
    const std::vector<int> masks = {64, 32, 16, 8, 1};

    // 1. Core Stride x Element Width x R/W x Warm/Rotating (delta=0, active_lanes=64)
    for (const std::string& ws_mode : {"rotating", "warm"}) {
        for (const std::string& op : {"read", "write"}) {
            for (int eb : elem_widths) {
                for (int s : strides) {
                    int lanes = (op == "write" && s == 0) ? 1 : 64;
                    conds.push_back(TxCondition{"stride_sweep", "affine", op, ws_mode, eb, 0, lanes, s, 0, -1});
                }
            }
        }
    }

    // 2. Base Alignment Offset delta in {0, 4, 16, 32, 64, 128} x Element Width x R/W x Warm/Rotating (stride=1, lanes=64)
    for (const std::string& ws_mode : {"rotating", "warm"}) {
        for (const std::string& op : {"read", "write"}) {
            for (int eb : elem_widths) {
                for (int d : deltas) {
                    if (d == 0) continue;  // delta=0 already in stride_sweep (stride=1, lanes=64)
                    conds.push_back(TxCondition{"alignment_sweep", "affine", op, ws_mode, eb, d, 64, 1, 0, -1});
                }
            }
        }
    }

    // 3. Active Lane Mask {32, 16, 8, 1} (64 already covered!) x Element Width x Stride {1, 8} x R/W x Rotating (+ Warm on 4B/16B)
    for (const std::string& ws_mode : {"rotating", "warm"}) {
        for (const std::string& op : {"read", "write"}) {
            for (int eb : elem_widths) {
                if (ws_mode == "warm" && eb != 4 && eb != 16) continue;
                for (int s : {1, 8}) {
                    for (int m : masks) {
                        if (m == 64) continue;
                        conds.push_back(TxCondition{"mask_sweep", "affine", op, ws_mode, eb, 0, m, s, 0, -1});
                    }
                }
            }
        }
    }

    // 4. Random Indirect Gather / Non-overlapping Scatter with controlled unique 64B-line spread
    for (const std::string& ws_mode : {"rotating", "warm"}) {
        for (int eb : {4, 16}) {
            for (int ul : {1, 2, 4, 8, 16, 32, 64}) {
                int tidx_r = add_indirect_table(eb, ul, false);
                conds.push_back(TxCondition{"indirect_spread", "indirect", "read", ws_mode, eb, 0, 64, -1, ul, tidx_r});

                // Non-overlapping scatter requires unique_lines * (64 / eb) >= 64 -> unique_lines >= eb
                if (ul >= eb) {
                    int tidx_w = add_indirect_table(eb, ul, true);
                    conds.push_back(TxCondition{"indirect_spread", "indirect", "write", ws_mode, eb, 0, 64, -1, ul, tidx_w});
                }
            }
        }
    }

    // Precalculate wave geometry for each condition so rotating conditions never wrap inside a quadrant
    // and warm-write conditions assign disjoint private ring slots `slot(w, t) = w * R_w + (t % R_w)`
    // across active waves (`active_waves * R_w == ring_waves` within the 1.5 MiB L2-resident budget)!
    constexpr std::size_t kWavesPerCta = kBlockThreads / static_cast<unsigned>(gpu_probe::warp_width());
    constexpr std::size_t kWarmBudgetBytes = 1536ULL * 1024ULL;
    std::vector<TxAccum> accs(conds.size());
    for (std::size_t i = 0; i < conds.size(); ++i) {
        const auto& c = conds[i];
        std::size_t wave_span = 0;
        if (c.pattern == "indirect") {
            wave_span = 4096ULL;
        } else if (c.stride_elems == 0) {
            wave_span = static_cast<std::size_t>(c.delta_bytes + c.elem_bytes);
        } else {
            wave_span = static_cast<std::size_t>(c.delta_bytes) +
                        static_cast<std::size_t>(63 * c.stride_elems + 1) * static_cast<std::size_t>(c.elem_bytes);
        }
        std::size_t pitch = ((std::max<std::size_t>(256ULL, wave_span + 128ULL) + 255ULL) & ~std::size_t(255ULL));

        std::size_t max_waves_in_quad = (kQuadrantBytes - 65536ULL) / pitch;
        std::size_t total_ops = 0;
        std::size_t ring_waves = 0;
        std::size_t priv_depth = 0;
        int eff_grid_ctas = grid_ctas;
        std::size_t eff_waves = static_cast<std::size_t>(grid_ctas) * kWavesPerCta;

        if (c.ws_mode == "rotating") {
            // Aim for ~131,072 wave ops when pitch is small (e.g. 256B -> 32 MiB..64 MiB), bounded by max_waves_in_quad
            std::size_t target_ops = std::min<std::size_t>(max_waves_in_quad,
                                                           std::max<std::size_t>(8192ULL, (64ULL * 1024ULL * 1024ULL) /
                                                                                              std::max<std::size_t>(256ULL, pitch / 4ULL)));
            target_ops = std::min<std::size_t>(target_ops, 262144ULL);
            total_ops = target_ops;
            ring_waves = max_waves_in_quad;  // m < ring_waves -> zero reuse & zero aliasing within launch!
        } else if (c.op == "read") {
            // Warm L2-resident read: ring fits inside 1.5 MiB
            ring_waves = std::max<std::size_t>(32ULL, kWarmBudgetBytes / pitch);
            total_ops = std::max<std::size_t>(65536ULL, ring_waves * 16ULL);
            total_ops = std::min<std::size_t>(total_ops, 262144ULL);
        } else {
            // Warm L2-resident write: partition 1.5 MiB ring into disjoint per-wave private rings `R_w >= 1`
            // (reducing grid CTAs when `pitch` is large so `active_waves * R_w * pitch <= 1.5 MiB`!).
            std::size_t max_slots = std::max<std::size_t>(kWavesPerCta, kWarmBudgetBytes / pitch);
            eff_grid_ctas = std::min<int>(
                grid_ctas,
                std::max<int>(1, static_cast<int>(max_slots / kWavesPerCta)));
            eff_waves = static_cast<std::size_t>(eff_grid_ctas) * kWavesPerCta;
            priv_depth = std::max<std::size_t>(1ULL, max_slots / eff_waves);
            ring_waves = eff_waves * priv_depth;

            std::size_t target_raw = std::min<std::size_t>(
                262144ULL,
                std::max<std::size_t>(65536ULL, ring_waves * 16ULL));
            std::size_t iters_pw = std::max<std::size_t>(
                priv_depth,
                (target_raw + eff_waves - 1ULL) / eff_waves);
            total_ops = eff_waves * iters_pw;
        }

        const int eff_lanes = (c.op == "write" && c.pattern == "affine" && c.stride_elems == 0) ? 1 : c.active_lanes;
        accs[i].wave_pitch_bytes = pitch;
        accs[i].ring_waves = ring_waves;
        accs[i].private_ring_depth = priv_depth;
        accs[i].launched_grid_ctas = eff_grid_ctas;
        accs[i].active_waves = eff_waves;
        accs[i].total_wave_ops = total_ops;
        accs[i].useful_bytes_per_launch =
            total_ops * static_cast<std::size_t>(eff_lanes) * static_cast<std::size_t>(c.elem_bytes);
    }

    auto dispatch_condition = [&](std::size_t ci, int slot, int sink_gate) {
        const auto& c = conds[ci];
        const auto& a = accs[ci];
        const dim3 launch_grid(static_cast<unsigned>(a.launched_grid_ctas));
        const std::size_t slot_off = (c.ws_mode == "rotating")
                                         ? (static_cast<std::size_t>(slot % kRotateSlots) * kQuadrantBytes)
                                         : 0ULL;
        const std::uint8_t* r_ptr = d_arena + slot_off;
        std::uint8_t* w_ptr = d_write_arena + slot_off;
        const bool unaligned_4b = (c.delta_bytes % c.elem_bytes) != 0;

        if (c.pattern == "indirect") {
            const std::uint32_t* d_tab = indirect_tables[c.indirect_table_idx].d_table;
            if (c.op == "read") {
                if (c.elem_bytes == 4) {
                    gpu_probe::launch_kernel(p31_indirect_gather_kernel<std::uint32_t>, launch_grid,
                                             dim3(kBlockThreads), 0, stream, r_ptr, d_tab, d_check_sum,
                                             a.wave_pitch_bytes, a.ring_waves, a.total_wave_ops, c.active_lanes,
                                             0xFFFFFFFFFFFFFFFFULL, sink_gate);
                } else {
                    gpu_probe::launch_kernel(p31_indirect_gather_kernel<uint4>, launch_grid,
                                             dim3(kBlockThreads), 0, stream, r_ptr, d_tab, d_check_sum,
                                             a.wave_pitch_bytes, a.ring_waves, a.total_wave_ops, c.active_lanes,
                                             0xFFFFFFFFFFFFFFFFULL, sink_gate);
                }
            } else {
                if (c.elem_bytes == 4) {
                    gpu_probe::launch_kernel(p31_indirect_scatter_kernel<std::uint32_t>, launch_grid,
                                             dim3(kBlockThreads), 0, stream, w_ptr, d_tab, a.wave_pitch_bytes,
                                             a.ring_waves, a.private_ring_depth, a.total_wave_ops, c.active_lanes);
                } else {
                    gpu_probe::launch_kernel(p31_indirect_scatter_kernel<uint4>, launch_grid,
                                             dim3(kBlockThreads), 0, stream, w_ptr, d_tab, a.wave_pitch_bytes,
                                             a.ring_waves, a.private_ring_depth, a.total_wave_ops, c.active_lanes);
                }
            }
            return;
        }

        if (c.op == "read") {
            if (c.elem_bytes == 1) {
                gpu_probe::launch_kernel(p31_affine_read_kernel<std::uint8_t>, launch_grid, dim3(kBlockThreads),
                                         0, stream, r_ptr, d_check_sum, c.delta_bytes, a.wave_pitch_bytes,
                                         a.ring_waves, a.total_wave_ops, c.active_lanes, c.stride_elems,
                                         0xFFFFFFFFFFFFFFFFULL, sink_gate);
            } else if (c.elem_bytes == 2) {
                gpu_probe::launch_kernel(p31_affine_read_kernel<std::uint16_t>, launch_grid, dim3(kBlockThreads),
                                         0, stream, r_ptr, d_check_sum, c.delta_bytes, a.wave_pitch_bytes,
                                         a.ring_waves, a.total_wave_ops, c.active_lanes, c.stride_elems,
                                         0xFFFFFFFFFFFFFFFFULL, sink_gate);
            } else if (c.elem_bytes == 4) {
                gpu_probe::launch_kernel(p31_affine_read_kernel<std::uint32_t>, launch_grid, dim3(kBlockThreads),
                                         0, stream, r_ptr, d_check_sum, c.delta_bytes, a.wave_pitch_bytes,
                                         a.ring_waves, a.total_wave_ops, c.active_lanes, c.stride_elems,
                                         0xFFFFFFFFFFFFFFFFULL, sink_gate);
            } else if (c.elem_bytes == 8) {
                if (unaligned_4b) {
                    gpu_probe::launch_kernel(p31_affine_read_kernel<Packed8B>, launch_grid, dim3(kBlockThreads),
                                             0, stream, r_ptr, d_check_sum, c.delta_bytes, a.wave_pitch_bytes,
                                             a.ring_waves, a.total_wave_ops, c.active_lanes, c.stride_elems,
                                             0xFFFFFFFFFFFFFFFFULL, sink_gate);
                } else {
                    gpu_probe::launch_kernel(p31_affine_read_kernel<std::uint64_t>, launch_grid, dim3(kBlockThreads),
                                             0, stream, r_ptr, d_check_sum, c.delta_bytes, a.wave_pitch_bytes,
                                             a.ring_waves, a.total_wave_ops, c.active_lanes, c.stride_elems,
                                             0xFFFFFFFFFFFFFFFFULL, sink_gate);
                }
            } else {
                if (unaligned_4b) {
                    gpu_probe::launch_kernel(p31_affine_read_kernel<Packed16B>, launch_grid, dim3(kBlockThreads),
                                             0, stream, r_ptr, d_check_sum, c.delta_bytes, a.wave_pitch_bytes,
                                             a.ring_waves, a.total_wave_ops, c.active_lanes, c.stride_elems,
                                             0xFFFFFFFFFFFFFFFFULL, sink_gate);
                } else {
                    gpu_probe::launch_kernel(p31_affine_read_kernel<uint4>, launch_grid, dim3(kBlockThreads),
                                             0, stream, r_ptr, d_check_sum, c.delta_bytes, a.wave_pitch_bytes,
                                             a.ring_waves, a.total_wave_ops, c.active_lanes, c.stride_elems,
                                             0xFFFFFFFFFFFFFFFFULL, sink_gate);
                }
            }
        } else {
            if (c.elem_bytes == 1) {
                gpu_probe::launch_kernel(p31_affine_write_kernel<std::uint8_t>, launch_grid, dim3(kBlockThreads),
                                         0, stream, w_ptr, c.delta_bytes, a.wave_pitch_bytes, a.ring_waves,
                                         a.private_ring_depth, a.total_wave_ops, c.active_lanes, c.stride_elems);
            } else if (c.elem_bytes == 2) {
                gpu_probe::launch_kernel(p31_affine_write_kernel<std::uint16_t>, launch_grid, dim3(kBlockThreads),
                                         0, stream, w_ptr, c.delta_bytes, a.wave_pitch_bytes, a.ring_waves,
                                         a.private_ring_depth, a.total_wave_ops, c.active_lanes, c.stride_elems);
            } else if (c.elem_bytes == 4) {
                gpu_probe::launch_kernel(p31_affine_write_kernel<std::uint32_t>, launch_grid, dim3(kBlockThreads),
                                         0, stream, w_ptr, c.delta_bytes, a.wave_pitch_bytes, a.ring_waves,
                                         a.private_ring_depth, a.total_wave_ops, c.active_lanes, c.stride_elems);
            } else if (c.elem_bytes == 8) {
                if (unaligned_4b) {
                    gpu_probe::launch_kernel(p31_affine_write_kernel<Packed8B>, launch_grid, dim3(kBlockThreads),
                                             0, stream, w_ptr, c.delta_bytes, a.wave_pitch_bytes, a.ring_waves,
                                             a.private_ring_depth, a.total_wave_ops, c.active_lanes, c.stride_elems);
                } else {
                    gpu_probe::launch_kernel(p31_affine_write_kernel<std::uint64_t>, launch_grid, dim3(kBlockThreads),
                                             0, stream, w_ptr, c.delta_bytes, a.wave_pitch_bytes, a.ring_waves,
                                             a.private_ring_depth, a.total_wave_ops, c.active_lanes, c.stride_elems);
                }
            } else {
                if (unaligned_4b) {
                    gpu_probe::launch_kernel(p31_affine_write_kernel<Packed16B>, launch_grid, dim3(kBlockThreads),
                                             0, stream, w_ptr, c.delta_bytes, a.wave_pitch_bytes, a.ring_waves,
                                             a.private_ring_depth, a.total_wave_ops, c.active_lanes, c.stride_elems);
                } else {
                    gpu_probe::launch_kernel(p31_affine_write_kernel<uint4>, launch_grid, dim3(kBlockThreads),
                                             0, stream, w_ptr, c.delta_bytes, a.wave_pitch_bytes, a.ring_waves,
                                             a.private_ring_depth, a.total_wave_ops, c.active_lanes, c.stride_elems);
                }
            }
        }
    };

    // Numerical verification across read instantiations + ALL 100% (89/89) warm-write configurations
    // + rotating-write spot checks!
    bool all_correct = true;
    int verified_kernels = 0;
    int warm_write_total_count = 0;
    int warm_write_verified_count = 0;
    int warm_write_aliasing_conflicts = 0;
    int rotating_write_verified_count = 0;
    const std::uint8_t* h_seed_bytes = reinterpret_cast<const std::uint8_t*>(h_seed_u32.data());
    auto host_elem_sum = [&](std::size_t byte_off, int eb) -> std::uint64_t {
        std::size_t mod_off = byte_off % kSeedChunkBytes;
        if (eb == 1) {
            return static_cast<std::uint64_t>(h_seed_bytes[mod_off]);
        } else if (eb == 2) {
            std::uint16_t v = 0;
            std::memcpy(&v, h_seed_bytes + mod_off, 2);
            return static_cast<std::uint64_t>(v);
        } else if (eb == 4) {
            std::uint32_t v = 0;
            std::memcpy(&v, h_seed_bytes + mod_off, 4);
            return static_cast<std::uint64_t>(v);
        } else if (eb == 8) {
            std::uint32_t w0 = 0, w1 = 0;
            std::memcpy(&w0, h_seed_bytes + mod_off, 4);
            std::memcpy(&w1, h_seed_bytes + mod_off + 4, 4);
            return static_cast<std::uint64_t>(w0) + static_cast<std::uint64_t>(w1);
        } else {
            std::uint32_t w[4] = {0, 0, 0, 0};
            std::memcpy(w, h_seed_bytes + mod_off, 16);
            return static_cast<std::uint64_t>(w[0]) + static_cast<std::uint64_t>(w[1]) +
                   static_cast<std::uint64_t>(w[2]) + static_cast<std::uint64_t>(w[3]);
        }
    };

    auto verify_written_element = [&](const std::uint8_t* buf, std::size_t off, int eb, std::uint32_t tag) -> bool {
        if (eb == 1) {
            std::uint8_t exp = static_cast<std::uint8_t>((tag & 0x7FU) + 1U);
            return buf[off] == exp;
        } else if (eb == 2) {
            std::uint16_t got = 0, exp = static_cast<std::uint16_t>((tag & 0x3FFFU) + 3U);
            std::memcpy(&got, buf + off, 2);
            return got == exp;
        } else if (eb == 4) {
            std::uint32_t got = 0, exp = (tag ^ 0x5A5AA5A5U) | 1U;
            std::memcpy(&got, buf + off, 4);
            return got == exp;
        } else if (eb == 8) {
            std::uint32_t g0 = 0, g1 = 0;
            std::memcpy(&g0, buf + off, 4);
            std::memcpy(&g1, buf + off + 4, 4);
            return (g0 == (tag | 1U)) && (g1 == (tag ^ 0x13579BDFU));
        } else {
            std::uint32_t g[4] = {0, 0, 0, 0};
            std::memcpy(g, buf + off, 16);
            return (g[0] == tag + 1U) && (g[1] == tag + 2U) && (g[2] == tag + 3U) && (g[3] == tag + 4U);
        }
    };

    std::vector<std::uint8_t> h_back;
    for (std::size_t ci = 0; ci < conds.size(); ++ci) {
        const auto& c = conds[ci];
        const auto& a = accs[ci];

        // 1. Read checksum verification across warm read conditions + delta=4 packed read + indirect read
        bool should_check_read = (c.op == "read") &&
                                 ((c.ws_mode == "warm" && (c.stride_elems == 1 || c.stride_elems == 0 || c.stride_elems == 16)) ||
                                  (c.delta_bytes == 4 && c.ws_mode == "warm") ||
                                  (c.pattern == "indirect" && c.ws_mode == "warm" && (c.unique_64b_lines == 1 || c.unique_64b_lines == 64)));
        if (should_check_read) {
            gpu_probe::memset(d_check_sum, 0, sizeof(unsigned long long));
            dispatch_condition(ci, 0, 1);
            stream.synchronize();
            unsigned long long gpu_sum = 0ULL;
            gpu_probe::memcpy(&gpu_sum, d_check_sum, sizeof(unsigned long long), gpu_probe::MemcpyKind::DeviceToHost);

            std::uint64_t cpu_sum = 0ULL;
            std::size_t full_rings = a.total_wave_ops / a.ring_waves;
            std::size_t rem_waves = a.total_wave_ops % a.ring_waves;

            auto wave_sum_at = [&](std::size_t slot) -> std::uint64_t {
                std::uint64_t ws = 0ULL;
                if (c.pattern == "indirect") {
                    const auto& h_tab = indirect_tables[c.indirect_table_idx].h_table;
                    std::size_t row = (slot & 15ULL) * 64ULL;
                    for (int l = 0; l < c.active_lanes; ++l) {
                        ws += host_elem_sum(slot * a.wave_pitch_bytes + h_tab[row + l], c.elem_bytes);
                    }
                } else {
                    for (int l = 0; l < c.active_lanes; ++l) {
                        std::size_t off = slot * a.wave_pitch_bytes + static_cast<std::size_t>(c.delta_bytes) +
                                          static_cast<std::size_t>(l * c.stride_elems * c.elem_bytes);
                        ws += host_elem_sum(off, c.elem_bytes);
                    }
                }
                return ws;
            };

            std::uint64_t ring_sum = 0ULL;
            std::uint64_t rem_sum = 0ULL;
            for (std::size_t sl = 0; sl < a.ring_waves; ++sl) {
                std::uint64_t s_val = wave_sum_at(sl);
                ring_sum += s_val;
                if (sl < rem_waves) rem_sum += s_val;
            }
            cpu_sum = full_rings * ring_sum + rem_sum;
            if (static_cast<std::uint64_t>(gpu_sum) != cpu_sum) {
                std::fprintf(stderr, "P31 read checksum FAILED at cond %zu\n", ci);
                all_correct = false;
            }
            ++verified_kernels;
        }

        // 2. Exhaustive verification of EVERY warm-write configuration (all 89/89!)
        if (c.op == "write" && c.ws_mode == "warm") {
            ++warm_write_total_count;
            const int eff_lanes = (c.pattern == "affine" && c.stride_elems == 0) ? 1 : c.active_lanes;
            const std::size_t ring_bytes = a.ring_waves * a.wave_pitch_bytes;
            const std::size_t rw = a.private_ring_depth;
            const std::size_t iters_pw = a.total_wave_ops / a.active_waves;

            if (rw == 0ULL || a.active_waves * rw != a.ring_waves || (a.total_wave_ops % a.active_waves) != 0ULL) {
                ++warm_write_aliasing_conflicts;
                all_correct = false;
            }

            // Byte-level ownership audit across the entire warm ring: verify ZERO cross-wave or intra-wave byte overlap!
            std::vector<int> byte_owner(ring_bytes, -1);
            bool cond_alias = false;
            for (std::size_t w = 0; w < a.active_waves; ++w) {
                for (std::size_t r = 0; r < rw; ++r) {
                    const std::size_t slot = w * rw + r;
                    for (int l = 0; l < eff_lanes; ++l) {
                        std::size_t lane_off = 0ULL;
                        if (c.pattern == "indirect") {
                            const auto& h_tab = indirect_tables[c.indirect_table_idx].h_table;
                            lane_off = h_tab[(slot & 15ULL) * 64ULL + static_cast<std::size_t>(l)];
                        } else {
                            lane_off = static_cast<std::size_t>(c.delta_bytes) +
                                       static_cast<std::size_t>(l) * static_cast<std::size_t>(c.stride_elems) *
                                           static_cast<std::size_t>(c.elem_bytes);
                        }
                        const std::size_t base_b = slot * a.wave_pitch_bytes + lane_off;
                        for (int b = 0; b < c.elem_bytes; ++b) {
                            if (base_b + static_cast<std::size_t>(b) >= ring_bytes ||
                                byte_owner[base_b + static_cast<std::size_t>(b)] != -1) {
                                cond_alias = true;
                            } else {
                                byte_owner[base_b + static_cast<std::size_t>(b)] = static_cast<int>(w);
                            }
                        }
                    }
                }
            }
            if (cond_alias) {
                ++warm_write_aliasing_conflicts;
                all_correct = false;
            }

            // Full-ring live GPU write execution & D2H verification across all active waves, private slots, and active lanes!
            gpu_probe::memset(d_write_arena, 0, ring_bytes);
            dispatch_condition(ci, 0, 0);
            stream.synchronize();
            h_back.assign(ring_bytes, 0U);
            gpu_probe::memcpy(h_back.data(), d_write_arena, ring_bytes, gpu_probe::MemcpyKind::DeviceToHost);

            bool cond_ok = !cond_alias;
            for (std::size_t w = 0; w < a.active_waves && cond_ok; ++w) {
                for (std::size_t r = 0; r < rw && cond_ok; ++r) {
                    const std::size_t slot = w * rw + r;
                    const std::size_t q_full = (iters_pw - 1ULL - r) / rw;
                    const std::size_t t_last = q_full * rw + r;
                    for (int l = 0; l < eff_lanes; ++l) {
                        std::size_t lane_off = 0ULL;
                        if (c.pattern == "indirect") {
                            const auto& h_tab = indirect_tables[c.indirect_table_idx].h_table;
                            lane_off = h_tab[(slot & 15ULL) * 64ULL + static_cast<std::size_t>(l)];
                        } else {
                            lane_off = static_cast<std::size_t>(c.delta_bytes) +
                                       static_cast<std::size_t>(l) * static_cast<std::size_t>(c.stride_elems) *
                                           static_cast<std::size_t>(c.elem_bytes);
                        }
                        const std::size_t off = slot * a.wave_pitch_bytes + lane_off;
                        const std::uint32_t tag = make_wave_iter_slot_tag(w, t_last, slot, static_cast<std::size_t>(l));
                        if (!verify_written_element(h_back.data(), off, c.elem_bytes, tag)) {
                            std::fprintf(stderr,
                                         "P31 warm-write mismatch at cond %zu (eb=%d s=%d d=%d w=%zu slot=%zu lane=%d)\n",
                                         ci, c.elem_bytes, c.stride_elems, c.delta_bytes, w, slot, l);
                            cond_ok = false;
                            all_correct = false;
                            break;
                        }
                    }
                }
            }
            if (cond_ok) {
                ++warm_write_verified_count;
            }
            ++verified_kernels;
        }

        // 3. Rotating-write spot checks across representative element widths, alignment delta=4, and indirect scatter
        bool should_check_rot_write = (c.op == "write" && c.ws_mode == "rotating") &&
                                      ((c.pattern == "affine" && c.stride_elems == 1 && (c.delta_bytes == 0 || c.delta_bytes == 4)) ||
                                       (c.pattern == "indirect" && c.unique_64b_lines == 16));
        if (should_check_rot_write) {
            const int eff_lanes = (c.pattern == "affine" && c.stride_elems == 0) ? 1 : c.active_lanes;
            const std::size_t check_slots = std::min<std::size_t>(16ULL, a.total_wave_ops);
            const std::size_t check_bytes = check_slots * a.wave_pitch_bytes;
            gpu_probe::memset(d_write_arena, 0, check_bytes);
            dispatch_condition(ci, 0, 0);
            stream.synchronize();
            h_back.assign(check_bytes, 0U);
            gpu_probe::memcpy(h_back.data(), d_write_arena, check_bytes, gpu_probe::MemcpyKind::DeviceToHost);

            bool rot_ok = true;
            for (std::size_t sl = 0; sl < check_slots && rot_ok; ++sl) {
                const std::size_t w = sl % a.active_waves;
                const std::size_t t_iter = sl / a.active_waves;
                for (int l = 0; l < eff_lanes; ++l) {
                    std::size_t lane_off = 0ULL;
                    if (c.pattern == "indirect") {
                        const auto& h_tab = indirect_tables[c.indirect_table_idx].h_table;
                        lane_off = h_tab[(sl & 15ULL) * 64ULL + static_cast<std::size_t>(l)];
                    } else {
                        lane_off = static_cast<std::size_t>(c.delta_bytes) +
                                   static_cast<std::size_t>(l) * static_cast<std::size_t>(c.stride_elems) *
                                       static_cast<std::size_t>(c.elem_bytes);
                    }
                    const std::size_t off = sl * a.wave_pitch_bytes + lane_off;
                    const std::uint32_t tag = make_wave_iter_slot_tag(w, t_iter, sl, static_cast<std::size_t>(l));
                    if (!verify_written_element(h_back.data(), off, c.elem_bytes, tag)) {
                        std::fprintf(stderr, "P31 rotating-write mismatch at cond %zu slot %zu\n", ci, sl);
                        rot_ok = false;
                        all_correct = false;
                        break;
                    }
                }
            }
            if (rot_ok) {
                ++rotating_write_verified_count;
            }
            ++verified_kernels;
        }
    }

    // Randomized Complete Block Execution across `opts.blocks` blocks
    const int timed_reps = std::max(3, std::min(opts.reps, 5));
    const int warmup_reps = std::max(2, opts.warmup);

    for (int blk = 0; blk < opts.blocks; ++blk) {
        gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
        auto sched = gpu_probe::generate_randomized_trial_order(
            conds.size(), 1, static_cast<std::uint32_t>(opts.seed + 104729ULL * static_cast<std::uint64_t>(blk + 1)));

        int rot_cursor = blk;
        for (const auto& entry : sched) {
            const std::size_t ci = entry.condition_index;
            auto tc = gpu_probe::measure_single_launch(stream, warmup_reps, timed_reps, [&]() {
                dispatch_condition(ci, rot_cursor++, 0);
            });
            auto& dst = accs[ci];
            dst.device_samples_us.insert(dst.device_samples_us.end(),
                                         tc.device_samples_us.begin(), tc.device_samples_us.end());
            dst.enqueue_samples_us.insert(dst.enqueue_samples_us.end(),
                                          tc.enqueue_samples_us.begin(), tc.enqueue_samples_us.end());
            dst.wall_samples_us.insert(dst.wall_samples_us.end(),
                                       tc.wall_samples_us.begin(), tc.wall_samples_us.end());
            dst.block_medians_us.push_back(tc.device_us.median);
        }

        gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
        sentinel_checks.push_back(sentinel.check_drift(stream, 0.05, 12, 9));
    }

    double max_sentinel_drift = 0.0;
    bool sentinel_ok = true;
    for (const auto& sr : sentinel_checks) {
        max_sentinel_drift = std::max(max_sentinel_drift, sr.relative_drift);
        sentinel_ok = sentinel_ok && sr.within_drift_budget && sr.numerical_valid;
    }

    // Runtime attributes on primary kernel instantiations
    auto attr_r4 = gpu_probe::get_kernel_attributes(p31_affine_read_kernel<std::uint32_t>);
    auto attr_r16 = gpu_probe::get_kernel_attributes(p31_affine_read_kernel<uint4>);
    auto attr_w4 = gpu_probe::get_kernel_attributes(p31_affine_write_kernel<std::uint32_t>);
    auto attr_w16 = gpu_probe::get_kernel_attributes(p31_affine_write_kernel<uint4>);
    auto attr_ig4 = gpu_probe::get_kernel_attributes(p31_indirect_gather_kernel<std::uint32_t>);
    auto attr_is4 = gpu_probe::get_kernel_attributes(p31_indirect_scatter_kernel<std::uint32_t>);

    int occ_r4 = gpu_probe::occupancy_max_active_blocks(p31_affine_read_kernel<std::uint32_t>, kBlockThreads, 0);
    int occ_r16 = gpu_probe::occupancy_max_active_blocks(p31_affine_read_kernel<uint4>, kBlockThreads, 0);
    int occ_w4 = gpu_probe::occupancy_max_active_blocks(p31_affine_write_kernel<std::uint32_t>, kBlockThreads, 0);
    int occ_w16 = gpu_probe::occupancy_max_active_blocks(p31_affine_write_kernel<uint4>, kBlockThreads, 0);
    int occ_ig4 = gpu_probe::occupancy_max_active_blocks(p31_indirect_gather_kernel<std::uint32_t>, kBlockThreads, 0);
    int occ_is4 = gpu_probe::occupancy_max_active_blocks(p31_indirect_scatter_kernel<std::uint32_t>, kBlockThreads, 0);

    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p31_transactions");
    jw.key("device");
    jw.begin_object();
    jw.field("device_id", props.device_id);
    jw.field("name", props.name);
    jw.field("compute_unit_count", props.compute_unit_count);
    jw.field("wave_width", props.wave_width);
    jw.field("l2_cache_bytes", props.l2_cache_bytes);
    jw.end_object();

    jw.key("config");
    jw.begin_object();
    jw.field("blocks", opts.blocks);
    jw.field("reps_per_block", timed_reps);
    jw.field("warmup", warmup_reps);
    jw.field("grid_ctas", grid_ctas);
    jw.field("block_threads", static_cast<int>(kBlockThreads));
    jw.field("dvfs_initial_burn_ms", burn_ms);
    jw.field("arena_base_mod_65536", static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(d_arena) % 65536ULL));
    jw.end_object();

    jw.key("correctness");
    jw.begin_object();
    jw.field("passed", all_correct && (warm_write_verified_count == warm_write_total_count) && (warm_write_aliasing_conflicts == 0));
    jw.field("verified_condition_count", verified_kernels);
    jw.field("warm_write_total_conditions", warm_write_total_count);
    jw.field("warm_write_verified_conditions", warm_write_verified_count);
    jw.field("warm_write_aliasing_conflicts", warm_write_aliasing_conflicts);
    jw.field("all_warm_writes_verified", (warm_write_total_count > 0) && (warm_write_verified_count == warm_write_total_count) && (warm_write_aliasing_conflicts == 0));
    jw.field("rotating_write_verified_conditions", rotating_write_verified_count);
    jw.end_object();

    jw.key("sentinel");
    jw.begin_object();
    jw.field("within_drift_budget", sentinel_ok);
    jw.field("max_relative_drift", max_sentinel_drift);
    jw.field("baseline_median_us", sentinel_base.baseline_median_us);
    jw.field("baseline_bandwidth_gbps", sentinel_base.achieved_bandwidth_gbps);
    jw.key("checkpoints");
    jw.begin_array();
    for (const auto& sr : sentinel_checks) {
        jw.begin_object();
        jw.field("current_median_us", sr.current_median_us);
        jw.field("relative_drift", sr.relative_drift);
        jw.field("achieved_bandwidth_gbps", sr.achieved_bandwidth_gbps);
        jw.field("within_drift_budget", sr.within_drift_budget);
        jw.field("numerical_valid", sr.numerical_valid);
        jw.end_object();
    }
    jw.end_array();
    jw.end_object();

    auto write_kattr = [&](const char* sym, const gpu_probe::KernelAttributes& a, int occ) {
        jw.begin_object();
        jw.field("symbol", sym);
        jw.field("block_threads", static_cast<int>(kBlockThreads));
        jw.field("num_regs", a.num_regs);
        jw.field("shared_bytes", a.shared_bytes);
        jw.field("local_bytes", a.local_bytes);
        jw.field("occupancy_max_blocks_per_cu", occ);
        jw.end_object();
    };
    jw.key("runtime_kernels");
    jw.begin_array();
    write_kattr("p31_affine_read_u32", attr_r4, occ_r4);
    write_kattr("p31_affine_read_u128", attr_r16, occ_r16);
    write_kattr("p31_affine_write_u32", attr_w4, occ_w4);
    write_kattr("p31_affine_write_u128", attr_w16, occ_w16);
    write_kattr("p31_indirect_gather_u32", attr_ig4, occ_ig4);
    write_kattr("p31_indirect_scatter_u32", attr_is4, occ_is4);
    jw.end_array();

    jw.key("access_response_rows");
    jw.begin_array();
    for (std::size_t ci = 0; ci < conds.size(); ++ci) {
        const auto& c = conds[ci];
        const auto& a = accs[ci];
        auto dev_st = gpu_probe::compute_sample_stats(a.device_samples_us);
        const double med_us = dev_st.median;
        const double useful_bw_gbps = static_cast<double>(a.useful_bytes_per_launch) / (med_us * 1e3);
        const double rel_iqr = (med_us > 0.0) ? (dev_st.iqr / med_us) : 0.0;

        int eff_lanes = (c.op == "write" && c.pattern == "affine" && c.stride_elems == 0) ? 1 : c.active_lanes;
        int sec32 = (c.pattern == "affine")
                        ? count_sectors_per_wave_affine(c.elem_bytes, c.delta_bytes, eff_lanes, c.stride_elems, 32)
                        : (c.unique_64b_lines * 2);
        int sec64 = (c.pattern == "affine")
                        ? count_sectors_per_wave_affine(c.elem_bytes, c.delta_bytes, eff_lanes, c.stride_elems, 64)
                        : c.unique_64b_lines;
        int sec128 = (c.pattern == "affine")
                         ? count_sectors_per_wave_affine(c.elem_bytes, c.delta_bytes, eff_lanes, c.stride_elems, 128)
                         : std::max(1, (c.unique_64b_lines + 1) / 2);

        jw.begin_object();
        jw.field("family", c.family);
        jw.field("pattern", c.pattern);
        jw.field("op", c.op);
        jw.field("working_set_mode", c.ws_mode);
        jw.field("element_bytes", c.elem_bytes);
        jw.field("delta_bytes", c.delta_bytes);
        jw.field("naturally_aligned", (c.delta_bytes % c.elem_bytes) == 0);
        jw.field("active_lanes", eff_lanes);
        jw.field("stride_elements", c.stride_elems);
        jw.field("unique_64b_lines_per_wave", c.unique_64b_lines);
        jw.field("sectors_touched_32b", sec32);
        jw.field("sectors_touched_64b", sec64);
        jw.field("sectors_touched_128b", sec128);
        jw.field("useful_bytes_per_launch", a.useful_bytes_per_launch);
        jw.field("total_wave_ops", a.total_wave_ops);
        jw.field("wave_pitch_bytes", a.wave_pitch_bytes);
        jw.field("launched_grid_ctas", a.launched_grid_ctas);
        jw.field("active_waves", a.active_waves);
        jw.field("ring_waves", a.ring_waves);
        jw.field("private_ring_depth", a.private_ring_depth);
        jw.field("exclusive_wave_slot_ownership", (c.op == "write") ? ((c.ws_mode == "warm") ? (a.private_ring_depth > 0ULL && a.active_waves * a.private_ring_depth == a.ring_waves) : (a.total_wave_ops <= a.ring_waves)) : false);
        jw.field("useful_bandwidth_gbps", useful_bw_gbps);
        jw.field("median_us", med_us);
        jw.field("iqr_us", dev_st.iqr);
        jw.field("rel_iqr", rel_iqr);
        jw.field("unstable_cell", rel_iqr > 0.10);
        jw.field("block_medians_us", a.block_medians_us);
        jw.field("T_device_samples_us", a.device_samples_us);
        jw.end_object();
    }
    jw.end_array();

    jw.end_object();
    gpu_probe::emit_json_output(opts, jw.str());

    for (auto& it : indirect_tables) {
        gpu_probe::free(it.d_table);
    }
    gpu_probe::free(d_check_sum);
    gpu_probe::free(d_w_raw);
    gpu_probe::free(d_raw);
    return (all_correct && sentinel_ok) ? 0 : 1;
}
