// Probe P33: Concurrent memory parallelism & multiscale address-locality response surface
// (Field 23: memory_concurrency_curve + Gates G7 & G8 empirical acquisition).
// Implements Gate 0 Section 3.3 generic strided-stream generator with:
//   - SAME-BINARY runtime-selectable task permutation (within_row_fastest, row_fastest,
//     interleaved, permuted, plus held-out diagonal_skew)
//   - SAME-BINARY dynamic-SMEM occupancy clamping
//   - Compile-time unpredicated independent load depth Q in {1, 2, 4, 8} (verified in .s)
//   - Exact 64-bit integer checksum holding useful bytes strictly constant across schedules
//   - Independent blocked synthetic holdout (strictly excluding GEMV endpoint timings)
//   - Exact Gate-0 multiscale address dispersion descriptors D_b (128B, 2KiB, 8KiB, 64KiB).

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
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {

enum PermMode : int {
    PermWithinRowFastest = 0,
    PermRowFastest = 1,
    PermInterleaved = 2,
    PermPermuted = 3,
    PermDiagonalSkew = 4
};

inline const char* perm_mode_name(int mode, int interleave_g) {
    switch (mode) {
        case PermWithinRowFastest: return "within_row_fastest";
        case PermRowFastest: return "row_fastest";
        case PermInterleaved: return (interleave_g == 2) ? "interleaved_g2" : "interleaved";
        case PermPermuted: return "permuted";
        case PermDiagonalSkew: return "diagonal_skew";
        default: return "unknown";
    }
}

GPU_PROBE_HOST_DEVICE __forceinline__ void decode_task_mapping(
    int task,
    int total_tasks,
    int num_row_tiles,
    int num_col_splits,
    int perm_mode,
    int perm_a,
    int perm_b,
    int interleave_g,
    int& row_tile,
    int& col_split) {
    if (perm_mode == PermWithinRowFastest) {
        row_tile = task / num_col_splits;
        col_split = task % num_col_splits;
    } else if (perm_mode == PermRowFastest) {
        row_tile = task % num_row_tiles;
        col_split = task / num_row_tiles;
    } else if (perm_mode == PermInterleaved) {
        int g = (interleave_g > 0) ? interleave_g : 4;
        if (g > num_col_splits) g = num_col_splits;
        int c_full = (num_col_splits / g) * g;
        int full_tasks = num_row_tiles * c_full;
        if (task < full_tasks) {
            int strip_span = num_row_tiles * g;
            int strip = task / strip_span;
            int rem = task % strip_span;
            row_tile = rem / g;
            col_split = strip * g + (rem % g);
        } else {
            int rem = task - full_tasks;
            int tail_w = num_col_splits - c_full;
            row_tile = rem / tail_w;
            col_split = c_full + (rem % tail_w);
        }
    } else if (perm_mode == PermPermuted) {
        long long pi = (static_cast<long long>(perm_a) * static_cast<long long>(task) +
                        static_cast<long long>(perm_b)) %
                       static_cast<long long>(total_tasks);
        int idx = static_cast<int>(pi);
        row_tile = idx / num_col_splits;
        col_split = idx % num_col_splits;
    } else {
        // PermDiagonalSkew (unseen synthetic holdout permutation)
        row_tile = task % num_row_tiles;
        col_split = (task / num_row_tiles + row_tile) % num_col_splits;
    }
}

// Generic strided-stream kernel parameterized ONLY by independent load group depth Q in {1, 2, 4, 8}.
// All task permutations and all dynamic-SMEM occupancy clamps share the EXACT same compiled binary!
template <int Q>
__global__ __launch_bounds__(256) void p33_stream_kernel(
    const uint4* __restrict__ src,
    unsigned long long* __restrict__ check_out,
    int total_tasks,
    int num_row_tiles,
    int num_col_splits,
    int perm_mode,
    int perm_a,
    int perm_b,
    int interleave_g,
    int r_tile,
    int c_split_bytes,
    int b_span_bytes,
    int r_sub,
    int k_lanes,
    int sub_col_mask,
    int sub_col_shift,
    std::size_t s_row_bytes,
    std::uint32_t impossible_sentinel,
    int sink_gate) {
    extern __shared__ std::uint32_t dyn_smem[];
    const int tid = static_cast<int>(threadIdx.x);
    const int active_threads = r_sub * k_lanes;
    if (tid >= active_threads) {
        return;
    }

    const int col_t = tid % k_lanes;
    const int row_t = tid / k_lanes;
    const char* __restrict__ base_bytes = reinterpret_cast<const char*>(src);

    std::uint32_t acc0 = 0U;
    std::uint32_t acc1 = 0U;
    std::uint32_t acc2 = 0U;
    std::uint32_t acc3 = 0U;

    for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
        int row_tile = 0;
        int col_split = 0;
        decode_task_mapping(task, total_tasks, num_row_tiles, num_col_splits,
                            perm_mode, perm_a, perm_b, interleave_g, row_tile, col_split);

        const std::size_t tile_row_base =
            static_cast<std::size_t>(row_tile) * static_cast<std::size_t>(r_tile);
        const std::size_t tile_col_bytes =
            static_cast<std::size_t>(col_split) * static_cast<std::size_t>(c_split_bytes) +
            static_cast<std::size_t>(col_t) * sizeof(uint4);

        // Each CTA task covers exactly 8 load groups (8 / Q outer steps of Q independent loads each).
        #pragma unroll 1
        for (int base_s = 0; base_s < 8; base_s += Q) {
            uint4 vals[Q];
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                const int s = base_s + q;
                const int c_sub = s & sub_col_mask;
                const int r_sub_idx = s >> sub_col_shift;
                const std::size_t row =
                    tile_row_base + static_cast<std::size_t>(r_sub_idx * r_sub + row_t);
                const std::size_t col_b =
                    tile_col_bytes + static_cast<std::size_t>(c_sub * b_span_bytes);
                const uint4* ptr =
                    reinterpret_cast<const uint4*>(base_bytes + row * s_row_bytes + col_b);
                vals[q] = *ptr;
            }
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                acc0 += vals[q].x;
                acc1 += vals[q].y;
                acc2 += vals[q].z;
                acc3 += vals[q].w;
            }
        }
    }

    std::uint64_t thread_sum = static_cast<std::uint64_t>(acc0) +
                               static_cast<std::uint64_t>(acc1) +
                               static_cast<std::uint64_t>(acc2) +
                               static_cast<std::uint64_t>(acc3);
    if (acc0 == impossible_sentinel && check_out != nullptr) {
        dyn_smem[0] = acc0;
        atomicAdd(check_out, static_cast<unsigned long long>(thread_sum + dyn_smem[0]));
    }
    if (sink_gate != 0 && check_out != nullptr) {
        atomicAdd(check_out, static_cast<unsigned long long>(thread_sum));
    }
}

struct P33Condition {
    std::string split;        // "train" or "holdout_synthetic"
    std::string group_tag;    // diagnostic sub-design tag
    std::string ws_mode;      // "rotating" (HBM) or "warm" (L2 transition)
    std::size_t useful_bytes; // 48 MiB, 12 MiB, 8 MiB, or 96 MiB
    int block_threads;        // 256 (or 192 for unseen interior B_span holdout!)
    int target_blocks_per_cu; // occupancy clamp
    int max_blocks_per_cu;
    std::size_t dyn_smem_bytes;
    int q_groups;             // 1, 2, 4, 8
    int b_span_bytes;         // 128, 256, 512, 1024 (or 192, 384, 768 in holdout)
    std::size_t c_used_bytes; // logical active row width
    std::size_t s_row_bytes;  // physical row stride (>= c_used_bytes)
    int perm_mode;
    int interleave_g;
    int grid_ctas;            // default == total_tasks, or 1x/2x resident population control
    std::size_t base_offset_bytes; // 0 (or 4096 offset variant control)

    // Derived task tile geometry
    int total_tasks = 0;
    int num_row_tiles = 0;
    int num_col_splits = 0;
    int perm_a = 1;
    int perm_b = 0;
    int r_tile = 32;
    int c_split_bytes = 1024;
    int r_sub = 16;
    int k_lanes = 16;
    int sub_col_mask = 0;
    int sub_col_shift = 0;
};

struct LocalityDescriptors {
    int active_ctas_device = 0;
    int active_waves_per_cu = 0;
    int active_waves_device = 0;
    double resident_fraction = 0.0;
    double d_128b = 1.0;
    double d_2kib = 1.0;
    double d_8kib = 1.0;
    double d_64kib = 1.0;
    double delta_cta_median_bytes = 0.0;
    double delta_cta_mean_bytes = 0.0;
};

inline int find_coprime_stride(int n) {
    if (n <= 1) return 1;
    int cand = std::max(3, (n * 3) / 7 + 1);
    while (std::gcd(cand, n) != 1) {
        ++cand;
    }
    return cand;
}

inline bool finalize_p33_geometry(P33Condition& c) {
    if (c.b_span_bytes <= 0 || (c.b_span_bytes % 16) != 0) return false;
    c.k_lanes = c.b_span_bytes / 16;
    if (c.k_lanes <= 0 || (c.block_threads % c.k_lanes) != 0) return false;
    c.r_sub = c.block_threads / c.k_lanes;

    // 8 load steps per CTA task: tile_bytes = 8 * block_threads * 16
    if (c.block_threads == 256) {
        // tile_bytes = 32768 B = 32 rows x 1024 B (works for B_span in {128, 256, 512, 1024})
        c.r_tile = 32;
        c.c_split_bytes = 1024;
    } else if (c.block_threads == 192) {
        // tile_bytes = 24576 B = 16 rows x 1536 B (works for B_span in {192, 384, 768})
        c.r_tile = 16;
        c.c_split_bytes = 1536;
    } else if (c.block_threads == 128) {
        // tile_bytes = 16384 B = 32 rows x 512 B (works for B_span in {128, 256, 512})
        c.r_tile = 32;
        c.c_split_bytes = 512;
    } else {
        return false;
    }

    const std::size_t tile_bytes =
        static_cast<std::size_t>(c.r_tile) * static_cast<std::size_t>(c.c_split_bytes);
    if ((c.useful_bytes % tile_bytes) != 0) return false;
    if ((c.c_used_bytes % static_cast<std::size_t>(c.c_split_bytes)) != 0) return false;
    if (c.s_row_bytes < c.c_used_bytes || (c.s_row_bytes % 16ULL) != 0) return false;

    int sub_cols = c.c_split_bytes / c.b_span_bytes;
    if (sub_cols <= 0 || (sub_cols & (sub_cols - 1)) != 0) return false;
    int r_groups = 8 / sub_cols;
    if (r_groups * c.r_sub != c.r_tile) return false;

    c.sub_col_mask = sub_cols - 1;
    c.sub_col_shift = 0;
    while ((1 << c.sub_col_shift) < sub_cols) {
        ++c.sub_col_shift;
    }

    c.total_tasks = static_cast<int>(c.useful_bytes / tile_bytes);
    c.num_col_splits = static_cast<int>(c.c_used_bytes / static_cast<std::size_t>(c.c_split_bytes));
    if (c.num_col_splits <= 0 || (c.total_tasks % c.num_col_splits) != 0) return false;
    c.num_row_tiles = c.total_tasks / c.num_col_splits;

    c.perm_a = find_coprime_stride(c.total_tasks);
    c.perm_b = std::min(17, c.total_tasks - 1);
    if (c.grid_ctas <= 0) {
        c.grid_ctas = c.total_tasks;
    }
    return true;
}

// Compute exact Gate-0 Section 3.2 multiscale address dispersion D_b = 1 / sum_j p_j(b)^2
// at b in {128B, 2KiB, 8KiB, 64KiB} and neighboring CTA base-address jump Delta_CTA.
inline LocalityDescriptors compute_locality_descriptors(const P33Condition& c, int cu_count,
                                                        int wave_width) {
    LocalityDescriptors out;
    const int waves_per_cta = c.block_threads / wave_width;
    const int max_waves_per_cu = c.max_blocks_per_cu * waves_per_cta;
    out.active_waves_per_cu = c.target_blocks_per_cu * waves_per_cta;
    out.resident_fraction = (max_waves_per_cu > 0)
                                ? (static_cast<double>(out.active_waves_per_cu) /
                                   static_cast<double>(max_waves_per_cu))
                                : 0.0;

    const int max_resident_ctas = cu_count * c.target_blocks_per_cu;
    out.active_ctas_device = std::min({c.grid_ctas, c.total_tasks, max_resident_ctas});
    out.active_waves_device = out.active_ctas_device * waves_per_cta;

    const int win_len = std::max(1, out.active_ctas_device);
    // Evaluate over 3 representative windows across the task schedule (start, middle, end)
    std::vector<int> win_starts = {0};
    if (c.total_tasks >= 2 * win_len) {
        win_starts.push_back((c.total_tasks - win_len) / 2);
        win_starts.push_back(c.total_tasks - win_len);
    }

    auto dispersion_from_sorted_bins = [](std::vector<std::pair<std::uint64_t, std::uint64_t>>& entries,
                                          double total_bytes) -> double {
        if (entries.empty() || total_bytes <= 0.0) return 1.0;
        std::sort(entries.begin(), entries.end());
        double sum_p2 = 0.0;
        std::uint64_t cur_bin = entries[0].first;
        std::uint64_t cur_bytes = 0ULL;
        for (const auto& kv : entries) {
            if (kv.first != cur_bin) {
                double p = static_cast<double>(cur_bytes) / total_bytes;
                sum_p2 += p * p;
                cur_bin = kv.first;
                cur_bytes = kv.second;
            } else {
                cur_bytes += kv.second;
            }
        }
        double p = static_cast<double>(cur_bytes) / total_bytes;
        sum_p2 += p * p;
        return (sum_p2 > 0.0) ? (1.0 / sum_p2) : 1.0;
    };

    double sum_d128 = 0.0, sum_d2k = 0.0, sum_d8k = 0.0, sum_d64k = 0.0;
    std::vector<double> all_cta_deltas;

    std::vector<std::pair<std::uint64_t, std::uint64_t>> b128, b2k, b8k, b64k;
    for (int ws0 : win_starts) {
        b128.clear();
        b2k.clear();
        b8k.clear();
        b64k.clear();

        double win_bytes = 0.0;
        std::uint64_t prev_base = 0ULL;
        bool has_prev = false;

        for (int ti = 0; ti < win_len; ++ti) {
            int task = ws0 + ti;
            int rt = 0, cs = 0;
            decode_task_mapping(task, c.total_tasks, c.num_row_tiles, c.num_col_splits,
                                c.perm_mode, c.perm_a, c.perm_b, c.interleave_g, rt, cs);

            const std::uint64_t tile_row_base =
                static_cast<std::uint64_t>(rt) * static_cast<std::uint64_t>(c.r_tile);
            const std::uint64_t tile_col_base =
                static_cast<std::uint64_t>(cs) * static_cast<std::uint64_t>(c.c_split_bytes);
            const std::uint64_t cta_base =
                c.base_offset_bytes + tile_row_base * c.s_row_bytes + tile_col_base;

            if (has_prev) {
                std::uint64_t diff = (cta_base > prev_base) ? (cta_base - prev_base) : (prev_base - cta_base);
                all_cta_deltas.push_back(static_cast<double>(diff));
            }
            prev_base = cta_base;
            has_prev = true;

            // Active concurrent load window: first Q independent load groups of each active CTA
            for (int q = 0; q < c.q_groups; ++q) {
                const int c_sub = q & c.sub_col_mask;
                const int r_sub_idx = q >> c.sub_col_shift;
                const std::uint64_t col_start =
                    tile_col_base + static_cast<std::uint64_t>(c_sub * c.b_span_bytes);

                for (int r_loc = 0; r_loc < c.r_sub; ++r_loc) {
                    const std::uint64_t row =
                        tile_row_base + static_cast<std::uint64_t>(r_sub_idx * c.r_sub + r_loc);
                    const std::uint64_t seg_start =
                        c.base_offset_bytes + row * c.s_row_bytes + col_start;
                    const std::uint64_t seg_end = seg_start + static_cast<std::uint64_t>(c.b_span_bytes);
                    win_bytes += static_cast<double>(c.b_span_bytes);

                    auto accum_scale = [](std::uint64_t a0, std::uint64_t a1, std::uint64_t scale,
                                          std::vector<std::pair<std::uint64_t, std::uint64_t>>& vec) {
                        std::uint64_t first_bin = a0 / scale;
                        std::uint64_t last_bin = (a1 - 1ULL) / scale;
                        for (std::uint64_t b = first_bin; b <= last_bin; ++b) {
                            std::uint64_t lo = std::max<std::uint64_t>(a0, b * scale);
                            std::uint64_t hi = std::min<std::uint64_t>(a1, (b + 1ULL) * scale);
                            vec.emplace_back(b, hi - lo);
                        }
                    };
                    accum_scale(seg_start, seg_end, 128ULL, b128);
                    accum_scale(seg_start, seg_end, 2048ULL, b2k);
                    accum_scale(seg_start, seg_end, 8192ULL, b8k);
                    accum_scale(seg_start, seg_end, 65536ULL, b64k);
                }
            }
        }

        sum_d128 += dispersion_from_sorted_bins(b128, win_bytes);
        sum_d2k += dispersion_from_sorted_bins(b2k, win_bytes);
        sum_d8k += dispersion_from_sorted_bins(b8k, win_bytes);
        sum_d64k += dispersion_from_sorted_bins(b64k, win_bytes);
    }

    const double inv_w = 1.0 / static_cast<double>(win_starts.size());
    out.d_128b = sum_d128 * inv_w;
    out.d_2kib = sum_d2k * inv_w;
    out.d_8kib = sum_d8k * inv_w;
    out.d_64kib = sum_d64k * inv_w;

    if (!all_cta_deltas.empty()) {
        auto st = gpu_probe::compute_sample_stats(all_cta_deltas);
        out.delta_cta_median_bytes = st.median;
        out.delta_cta_mean_bytes = st.mean;
    }
    return out;
}

struct P33Accum {
    std::vector<double> device_samples_us;
    std::vector<double> enqueue_samples_us;
    std::vector<double> wall_samples_us;
    std::vector<double> block_medians_us;
};

}  // namespace

int main(int argc, char** argv) {
    auto opts = gpu_probe::parse_cli(argc, argv);
    gpu_probe::set_device(opts.device);
    auto props = gpu_probe::get_device_properties(opts.device);
    gpu_probe::Stream stream;

    const int cu = std::max(1, props.compute_unit_count);
    const int wave_w = (props.wave_width > 0) ? props.wave_width : 64;

    gpu_probe::SentinelSessionMonitor sentinel(props, 64ULL * 1024ULL * 1024ULL, opts.seed);
    double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, stream, 150.0);
    auto sentinel_base = sentinel.calibrate_baseline(stream, 12, 9);
    std::vector<gpu_probe::SentinelDriftReport> sentinel_checks;
    sentinel_checks.push_back(sentinel_base);

    // Query runtime kernel attributes & dynamic-SMEM occupancy clamps for Q in {1, 2, 4, 8}
    auto get_q_fn = [](int q) -> const void* {
        if (q == 1) return reinterpret_cast<const void*>(p33_stream_kernel<1>);
        if (q == 2) return reinterpret_cast<const void*>(p33_stream_kernel<2>);
        if (q == 4) return reinterpret_cast<const void*>(p33_stream_kernel<4>);
        return reinterpret_cast<const void*>(p33_stream_kernel<8>);
    };
    auto occ_for_q = [&](int q, int block_threads, std::size_t dyn_smem) -> int {
        if (q == 1) return gpu_probe::occupancy_max_active_blocks(p33_stream_kernel<1>, block_threads, dyn_smem);
        if (q == 2) return gpu_probe::occupancy_max_active_blocks(p33_stream_kernel<2>, block_threads, dyn_smem);
        if (q == 4) return gpu_probe::occupancy_max_active_blocks(p33_stream_kernel<4>, block_threads, dyn_smem);
        return gpu_probe::occupancy_max_active_blocks(p33_stream_kernel<8>, block_threads, dyn_smem);
    };
    auto attr_for_q = [&](int q) -> gpu_probe::KernelAttributes {
        if (q == 1) return gpu_probe::get_kernel_attributes(p33_stream_kernel<1>);
        if (q == 2) return gpu_probe::get_kernel_attributes(p33_stream_kernel<2>);
        if (q == 4) return gpu_probe::get_kernel_attributes(p33_stream_kernel<4>);
        return gpu_probe::get_kernel_attributes(p33_stream_kernel<8>);
    };
    (void)get_q_fn;

    // Resolve dynamic SMEM bytes achieving exact target_blocks_per_cu on BOTH runtime occupancy API
    // and physical CU shared-memory capacity (props.shared_mem_per_cu).
    auto resolve_dyn_smem = [&](int q, int block_threads, int target_blocks, int& out_max_blocks) -> std::size_t {
        out_max_blocks = occ_for_q(q, block_threads, 0);
        if (target_blocks >= out_max_blocks) {
            return 0ULL;
        }
        const std::size_t cu_smem =
            (props.shared_mem_per_cu > 0) ? props.shared_mem_per_cu : 65536ULL;
        const std::size_t max_blk_smem =
            (props.shared_mem_per_block > 0) ? props.shared_mem_per_block : cu_smem;
        const std::size_t static_smem = attr_for_q(q).shared_bytes;

        std::size_t best_smem = 0ULL;
        bool found = false;
        for (std::size_t smem = 0ULL; smem <= max_blk_smem; smem += 512ULL) {
            int api_occ = occ_for_q(q, block_threads, smem);
            std::size_t total_per_blk = ((static_smem + smem + 511ULL) / 512ULL) * 512ULL;
            int phys_occ = (total_per_blk > 0)
                               ? static_cast<int>(cu_smem / total_per_blk)
                               : out_max_blocks;
            phys_occ = std::min(phys_occ, out_max_blocks);
            if (api_occ == target_blocks && phys_occ == target_blocks) {
                best_smem = smem;
                found = true;
            }
        }
        if (!found) {
            // Fallback to API match
            for (std::size_t smem = 0ULL; smem <= max_blk_smem; smem += 512ULL) {
                if (occ_for_q(q, block_threads, smem) == target_blocks) {
                    return smem;
                }
            }
        }
        return best_smem;
    };

    // Allocate 4 cold rotating 256 MiB arenas (64 KiB aligned)
    // Max padded physical footprint: e.g. 48 MiB useful with C_used=4 KiB, S_row=8320 B -> ~98 MiB,
    // or 96 MiB useful -> ~100 MiB, all comfortably inside 256 MiB!
    constexpr int kColdSlots = 4;
    constexpr std::size_t kSlotBytes = 256ULL * 1024ULL * 1024ULL;
    std::vector<std::uint8_t*> d_raw_slots(kColdSlots, nullptr);
    std::vector<std::uint8_t*> d_slots(kColdSlots, nullptr);

    const std::uint64_t rt_seed = gpu_probe::make_runtime_seed(opts.seed, false);
    // Keep periodic 16 MiB host tile so exact CPU uint64 matrix checksum is super fast to compute!
    constexpr std::size_t kTileInitBytes = 16ULL * 1024ULL * 1024ULL;
    std::vector<std::uint32_t> h_tile_u32 =
        gpu_probe::init_deterministic_u32(kTileInitBytes / sizeof(std::uint32_t), rt_seed);
    // Mask values to 18 bits so 32-bit per-lane accumulators never overflow across up to 4096 tasks
    for (auto& v : h_tile_u32) v &= 0x0003FFFFU;

    for (int r = 0; r < kColdSlots; ++r) {
        d_raw_slots[r] = gpu_probe::malloc_typed<std::uint8_t>(kSlotBytes + 131072ULL);
        std::uintptr_t a = (reinterpret_cast<std::uintptr_t>(d_raw_slots[r]) + 65535ULL) & ~std::uintptr_t(65535ULL);
        d_slots[r] = reinterpret_cast<std::uint8_t*>(a);
        for (std::size_t off = 0; off < kSlotBytes; off += kTileInitBytes) {
            gpu_probe::memcpy(d_slots[r] + off, h_tile_u32.data(), kTileInitBytes, gpu_probe::MemcpyKind::HostToDevice);
        }
    }
    unsigned long long* d_check_out = gpu_probe::malloc_typed<unsigned long long>(1);

    // Helper to register deduplicated valid conditions
    std::vector<P33Condition> conds;
    std::set<std::string> seen_keys;
    auto add_cond = [&](const std::string& split, const std::string& tag, const std::string& ws_mode,
                        std::size_t useful_b, int threads, int target_blks, int q, int b_span,
                        std::size_t c_used, std::size_t s_row, int perm, int interleave_g = 4,
                        int grid_override = 0, std::size_t base_off = 0ULL) {
        P33Condition c;
        c.split = split;
        c.group_tag = tag;
        c.ws_mode = ws_mode;
        c.useful_bytes = useful_b;
        c.block_threads = threads;
        c.target_blocks_per_cu = target_blks;
        c.q_groups = q;
        c.b_span_bytes = b_span;
        c.c_used_bytes = c_used;
        c.s_row_bytes = s_row;
        c.perm_mode = perm;
        c.interleave_g = interleave_g;
        c.grid_ctas = grid_override;
        c.base_offset_bytes = base_off;

        if (!finalize_p33_geometry(c)) return;
        c.dyn_smem_bytes = resolve_dyn_smem(q, threads, target_blks, c.max_blocks_per_cu);
        if (occ_for_q(q, threads, c.dyn_smem_bytes) != target_blks) return;

        // Ensure physical footprint fits in kSlotBytes
        std::size_t total_rows = static_cast<std::size_t>(c.num_row_tiles) * static_cast<std::size_t>(c.r_tile);
        if (c.base_offset_bytes + total_rows * c.s_row_bytes > kSlotBytes) return;

        char key_buf[256];
        std::snprintf(key_buf, sizeof(key_buf), "%s|%s|%zu|%d|%d|%d|%d|%zu|%zu|%d|%d|%d|%zu",
                      split.c_str(), ws_mode.c_str(), useful_b, threads, target_blks, q, b_span,
                      c_used, s_row, perm, interleave_g, c.grid_ctas, base_off);
        std::string key(key_buf);
        if (seen_keys.count(key)) return;
        seen_keys.insert(key);
        conds.push_back(c);
    };

    const int max_b256 = occ_for_q(2, 256, 0);  // 8 CTAs/CU (= 32 waves/CU)
    const std::vector<int> train_blks_256 = {
        std::max(1, max_b256 / 4),        // 25% (2 CTAs/CU = 8 waves/CU)
        std::max(1, max_b256 / 2),        // 50% (4 CTAs/CU = 16 waves/CU)
        std::max(1, (max_b256 * 3) / 4),  // 75% (6 CTAs/CU = 24 waves/CU)
        max_b256,                         // 100% (8 CTAs/CU = 32 waves/CU)
    };
    auto train_blks_for_q = [&](int q) -> std::vector<int> {
        int mq = occ_for_q(q, 256, 0);
        if (mq == max_b256) return train_blks_256;
        // Keep strictly even block counts in training so odd block counts {3, 5, 7} remain 100% unseen holdouts!
        std::set<int> s;
        for (double f : {0.25, 0.50, 0.75, 1.00}) {
            int b = std::max(2, static_cast<int>(std::round(f * mq)));
            if ((b % 2) != 0 && b > 2) --b;
            b = std::min(b, mq);
            s.insert(b);
        }
        return std::vector<int>(s.begin(), s.end());
    };
    constexpr std::size_t kWs48M = 48ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kWs96M = 96ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kWs12M = 12ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kWs6M = 6ULL * 1024ULL * 1024ULL;

    // =========================================================================
    // 1. TRAINING BLOCK ("train") — Balanced Fractional Design
    // =========================================================================

    // T1: Core Locality x Occupancy x Pitch x Span x Permutation surface (48 MiB rotating HBM)
    const std::vector<std::size_t> train_pitches = {2048ULL, 4096ULL, 8192ULL, 16384ULL, 32768ULL};
    const std::vector<int> train_spans = {128, 256, 512, 1024};
    for (std::size_t sr : train_pitches) {
        for (int b_span : train_spans) {
            for (int ob : train_blks_256) {
                // Balanced fractional slice: all (within_row_fastest, row_fastest) at Q=2 on {4K,8K,16K,32K}x{128,256,512,1024}
                // plus interleaved & permuted on alternating (pitch, span) cells!
                if (sr != 2048ULL || b_span == 128 || b_span == 512) {
                    add_cond("train", "T1_core_locality", "rotating", kWs48M, 256, ob, 2, b_span, sr, sr, PermWithinRowFastest, 4);
                    add_cond("train", "T1_core_locality", "rotating", kWs48M, 256, ob, 2, b_span, sr, sr, PermRowFastest, 4);
                }
                if (((sr / 2048ULL + b_span / 128) % 2) == 0) {
                    add_cond("train", "T1_core_locality", "rotating", kWs48M, 256, ob, 2, b_span, sr, sr, PermInterleaved, 4);
                    add_cond("train", "T1_core_locality", "rotating", kWs48M, 256, ob, 2, b_span, sr, sr, PermPermuted, 4);
                }
            }
        }
    }

    // T2: Independent load depth Q in {1, 2, 4, 8} x Occupancy {25%, 50%, 75%, 100%} x Span x Permutation
    for (int q : {1, 2, 4, 8}) {
        for (int ob : train_blks_for_q(q)) {
            for (int b_span : {128, 256, 512, 1024}) {
                std::size_t sr = (b_span <= 256) ? 8192ULL : 16384ULL;
                add_cond("train", "T2_q_depth_concurrency", "rotating", kWs48M, 256, ob, q, b_span, sr, sr, PermWithinRowFastest, 4);
                add_cond("train", "T2_q_depth_concurrency", "rotating", kWs48M, 256, ob, q, b_span, sr, sr, PermRowFastest, 4);
                if (q == 1 || q == 4 || q == 8) {
                    add_cond("train", "T2_q_depth_concurrency", "rotating", kWs48M, 256, ob, q, b_span, 4096ULL, 4096ULL, PermPermuted, 4);
                    add_cond("train", "T2_q_depth_concurrency", "rotating", kWs48M, 256, ob, q, b_span, 32768ULL, 32768ULL, PermInterleaved, 4);
                }
            }
        }
    }

    // T3: Padded row pitches (±128 B around 8 KiB, 16 KiB, 32 KiB holding C_used & useful_bytes=48 MiB strictly constant!)
    for (int ob : {train_blks_256[0], train_blks_256[1], train_blks_256[3]}) {
        for (int perm : {PermWithinRowFastest, PermRowFastest}) {
            for (int b_span : {128, 256}) {
                // Around 8 KiB with C_used = 4 KiB
                add_cond("train", "T3_padded_pitch", "rotating", kWs48M, 256, ob, 2, b_span, 4096ULL, 8192ULL - 128ULL, perm, 4);
                add_cond("train", "T3_padded_pitch", "rotating", kWs48M, 256, ob, 2, b_span, 4096ULL, 8192ULL, perm, 4);
                add_cond("train", "T3_padded_pitch", "rotating", kWs48M, 256, ob, 2, b_span, 4096ULL, 8192ULL + 128ULL, perm, 4);
                // Around 16 KiB with C_used = 8 KiB
                add_cond("train", "T3_padded_pitch", "rotating", kWs48M, 256, ob, 2, b_span, 8192ULL, 16384ULL - 128ULL, perm, 4);
                add_cond("train", "T3_padded_pitch", "rotating", kWs48M, 256, ob, 2, b_span, 8192ULL, 16384ULL, perm, 4);
                add_cond("train", "T3_padded_pitch", "rotating", kWs48M, 256, ob, 2, b_span, 8192ULL, 16384ULL + 128ULL, perm, 4);
                // 32 KiB + 128 B
                add_cond("train", "T3_padded_pitch", "rotating", kWs48M, 256, ob, 2, b_span, 32768ULL, 32768ULL + 128ULL, perm, 4);
            }
        }
    }

    // T4: Working-set transitions (6 MiB & 12 MiB L2-transition warm, 96 MiB deep HBM, +4096B base offset & grid-depth controls)
    for (int ob : {train_blks_256[0], train_blks_256[1], train_blks_256[2], train_blks_256[3]}) {
        for (int perm : {PermWithinRowFastest, PermRowFastest, PermPermuted}) {
            for (int b_span : {128, 512}) {
                add_cond("train", "T4_l2_transition", "warm", kWs6M, 256, ob, 2, b_span, 8192ULL, 8192ULL, perm, 4);
                add_cond("train", "T4_l2_transition", "warm", kWs12M, 256, ob, 2, b_span, 8192ULL, 8192ULL, perm, 4);
                add_cond("train", "T4_l2_transition", "warm", kWs12M, 256, ob, 4, b_span, 16384ULL, 16384ULL, perm, 4);
            }
        }
    }
    for (int ob : {train_blks_256[1], train_blks_256[3]}) {
        for (int perm : {PermWithinRowFastest, PermRowFastest}) {
            add_cond("train", "T4_deep_hbm_96m", "rotating", kWs96M, 256, ob, 2, 256, 8192ULL, 8192ULL, perm, 4);
            add_cond("train", "T4_offset_4096b_ctrl", "rotating", kWs48M, 256, ob, 2, 256, 8192ULL, 8192ULL, perm, 4, 0, 4096ULL);
            add_cond("train", "T4_grid_depth_1x", "rotating", kWs48M, 256, ob, 2, 256, 8192ULL, 8192ULL, perm, 4, cu * ob);
            add_cond("train", "T4_grid_depth_2x", "rotating", kWs48M, 256, ob, 2, 256, 8192ULL, 8192ULL, perm, 4, cu * ob * 2);
        }
    }

    // =========================================================================
    // 2. INDEPENDENT BLOCKED SYNTHETIC HOLDOUT ("holdout_synthetic")
    //    Strictly unseen pitches, spans, permutations, and occupancies!
    //    Zero GEMV endpoint timings!
    // =========================================================================

    // H1: Completely unseen 4D interior coordinates using 192 threads/CTA (3 waves/CTA):
    //     Unseen active_waves/CU in {9, 15, 21, 27} ({3, 5, 7, 9} CTAs/CU)
    //     Unseen B_span in {192, 384, 768} B
    //     Unseen S_row in {3, 6, 12, 24} KiB
    //     Unseen permutations {interleaved_g2, diagonal_skew} + matched {within_row_fastest, row_fastest}
    const int max_b192 = occ_for_q(8, 192, 0);
    std::vector<int> hold_blks_192;
    for (int cand : {3, 5, 7, 9}) {
        if (cand <= max_b192) hold_blks_192.push_back(cand);
    }
    const std::vector<std::size_t> hold_pitches = {3072ULL, 6144ULL, 12288ULL, 24576ULL};
    const std::vector<int> hold_spans_192 = {192, 384, 768};

    for (std::size_t pi = 0; pi < hold_pitches.size(); ++pi) {
        std::size_t sr = hold_pitches[pi];
        for (int b_span : hold_spans_192) {
            int ob_lo = hold_blks_192.front();
            int ob_hi = hold_blks_192.back();
            int q = ((pi + b_span / 192) % 2 == 0) ? 2 : 4;
            // Unseen permutations at unseen (waves, span, pitch)
            add_cond("holdout_synthetic", "H1_unseen_4d_interior", "rotating", kWs48M, 192, ob_hi, q, b_span, sr, sr, PermDiagonalSkew, 2);
            add_cond("holdout_synthetic", "H1_unseen_4d_interior", "rotating", kWs48M, 192, ob_lo, q, b_span, sr, sr, PermInterleaved, 2);
            // Matched permutation & occupancy interventions on unseen (waves, span, pitch)
            add_cond("holdout_synthetic", "H1_matched_intervention", "rotating", kWs48M, 192, ob_hi, q, b_span, sr, sr, PermWithinRowFastest, 2);
            add_cond("holdout_synthetic", "H1_matched_intervention", "rotating", kWs48M, 192, ob_hi, q, b_span, sr, sr, PermRowFastest, 2);
            add_cond("holdout_synthetic", "H1_matched_intervention", "rotating", kWs48M, 192, ob_lo, q, b_span, sr, sr, PermWithinRowFastest, 2);
        }
    }

    // H2: Unseen occupancies {3, 5, 7} CTAs/CU at 256 threads ({12, 20, 28} active waves/CU = {0.375, 0.625, 0.875})
    //     on unseen pitches {6 KiB, 12 KiB, 24 KiB} + unseen padded pitches {12 KiB + 256 B, 24 KiB - 256 B}
    //     across Q in {1, 2, 4, 8} and WS in {12 MiB warm, 48 MiB rotating}
    std::set<int> train_seen_256(train_blks_256.begin(), train_blks_256.end());
    for (int q : {1, 2, 4, 8}) {
        for (int b : train_blks_for_q(q)) train_seen_256.insert(b);
    }
    std::vector<int> hold_blks_256;
    for (int cand : {3, 5, 7}) {
        if (cand < max_b256 && !train_seen_256.count(cand)) {
            hold_blks_256.push_back(cand);
        }
    }
    for (int ob : hold_blks_256) {
        for (std::size_t sr : {6144ULL, 12288ULL, 24576ULL}) {
            add_cond("holdout_synthetic", "H2_unseen_occ_pitch", "rotating", kWs48M, 256, ob, 2, 128, sr, sr, PermWithinRowFastest, 2);
            add_cond("holdout_synthetic", "H2_unseen_occ_pitch", "rotating", kWs48M, 256, ob, 2, 128, sr, sr, PermRowFastest, 2);
            add_cond("holdout_synthetic", "H2_unseen_occ_pitch", "rotating", kWs48M, 256, ob, 4, 256, sr, sr, PermDiagonalSkew, 2);
            add_cond("holdout_synthetic", "H2_unseen_occ_pitch", "rotating", kWs48M, 256, ob, 1, 512, sr, sr, PermInterleaved, 2);
        }
        // Unseen ±256B padded pitches around 12 KiB / 16 KiB
        add_cond("holdout_synthetic", "H2_unseen_pad256", "rotating", kWs48M, 256, ob, 2, 128, 12288ULL, 12288ULL + 256ULL, PermWithinRowFastest, 2);
        add_cond("holdout_synthetic", "H2_unseen_pad256", "rotating", kWs48M, 256, ob, 2, 128, 12288ULL, 16384ULL - 256ULL, PermRowFastest, 2);
        // Unseen occupancy & pitch in L2 transition regime (12 MiB warm)
        add_cond("holdout_synthetic", "H2_unseen_l2_warm", "warm", kWs12M, 256, ob, 2, 256, 12288ULL, 12288ULL, PermDiagonalSkew, 2);
        add_cond("holdout_synthetic", "H2_unseen_l2_warm", "warm", kWs12M, 256, ob, 8, 512, 6144ULL, 6144ULL, PermInterleaved, 2);
    }

    // =========================================================================
    // 3. SEALED SYNTHETIC NARROW-SPAN TRANSFER BLOCK ("holdout_narrow_transfer")
    //    Gate 1 Finding C2: strictly held out from training, ZERO GEMV timings!
    //    Covers threads in {128, 256}, Q in {1, 2}, CTA span in {128, 256, 512} B,
    //    row pitch in {8064, 8192, 8320} B, task_mapping in {within_row_fastest,
    //    row_fastest, interleaved}, residency in {low, intermediate, maximum},
    //    with matched occupancy and permutation interventions on an identical
    //    8192 x 6144 B (48 MiB) logical tensor across T128 and T256!
    // =========================================================================
    const int max_b128 = occ_for_q(2, 128, 0);  // 16 CTAs/CU (= 32 waves/CU)
    const std::vector<int> narrow_res_128 = {
        std::max(2, (max_b128 * 5) / 16),   // low: 5 CTAs/CU = 10 waves/CU (31.25%)
        std::max(4, (max_b128 * 10) / 16),  // intermediate: 10 CTAs/CU = 20 waves/CU (62.5%)
        max_b128,                           // maximum: 16 CTAs/CU = 32 waves/CU (100%)
    };
    const std::vector<int> narrow_res_256 = {
        std::max(2, (max_b256 * 3) / 8),    // low: 3 CTAs/CU = 12 waves/CU (37.5%)
        std::max(3, (max_b256 * 5) / 8),    // intermediate: 5 CTAs/CU = 20 waves/CU (62.5%)
        max_b256,                           // maximum: 8 CTAs/CU = 32 waves/CU (100%)
    };
    const std::vector<int> narrow_threads = {128, 256};
    const std::vector<int> narrow_qs = {1, 2};
    const std::vector<int> narrow_spans = {128, 256, 512};
    const std::vector<std::size_t> narrow_pitches = {8064ULL, 8192ULL, 8320ULL};
    const std::vector<int> narrow_perms = {PermWithinRowFastest, PermRowFastest, PermInterleaved};
    constexpr std::size_t kNarrowUsedBytes = 6144ULL;

    // H3a: Balanced Latin fractional block across all 3 pitches {8064, 8192, 8320} with
    //      ALL THREE task mappings {within_row_fastest, row_fastest, interleaved} matched at every point!
    for (std::size_t ti = 0; ti < narrow_threads.size(); ++ti) {
        const int th = narrow_threads[ti];
        const auto& res_vec = (th == 128) ? narrow_res_128 : narrow_res_256;
        for (std::size_t qi = 0; qi < narrow_qs.size(); ++qi) {
            const int q = narrow_qs[qi];
            for (std::size_t si = 0; si < narrow_spans.size(); ++si) {
                const int b_span = narrow_spans[si];
                for (std::size_t ri = 0; ri < res_vec.size(); ++ri) {
                    const int ob = res_vec[ri];
                    const std::size_t sr = narrow_pitches[(ti + qi + si + ri) % narrow_pitches.size()];
                    for (int pm : narrow_perms) {
                        add_cond("holdout_narrow_transfer", "H3_narrow_transfer_balanced",
                                 "rotating", kWs48M, th, ob, q, b_span,
                                 kNarrowUsedBytes, sr, pm, 4);
                    }
                }
            }
        }
    }

    // H3b: Complete matched-pitch occupancy-intervention ladder {low, intermediate, maximum}
    //      across threads in {128, 256}, Q in {1, 2}, span in {128, 256, 512}, and all 3 mappings on 8192 B!
    for (int th : narrow_threads) {
        const auto& res_vec = (th == 128) ? narrow_res_128 : narrow_res_256;
        for (int q : narrow_qs) {
            for (int b_span : narrow_spans) {
                for (int pm : narrow_perms) {
                    for (int ob : res_vec) {
                        add_cond("holdout_narrow_transfer", "H3_narrow_transfer_occ_curve",
                                 "rotating", kWs48M, th, ob, q, b_span,
                                 kNarrowUsedBytes, 8192ULL, pm, 4);
                    }
                }
            }
        }
    }

    // Dispatch helper
    auto launch_p33 = [&](const P33Condition& c, int slot, int sink_gate) {
        const int eff_slot = (c.ws_mode == "rotating") ? (slot % kColdSlots) : 0;
        const uint4* src_ptr = reinterpret_cast<const uint4*>(d_slots[eff_slot] + c.base_offset_bytes);
        if (c.q_groups == 1) {
            gpu_probe::launch_kernel(p33_stream_kernel<1>, dim3(c.grid_ctas), dim3(c.block_threads),
                                     c.dyn_smem_bytes, stream, src_ptr, d_check_out,
                                     c.total_tasks, c.num_row_tiles, c.num_col_splits,
                                     c.perm_mode, c.perm_a, c.perm_b, c.interleave_g,
                                     c.r_tile, c.c_split_bytes, c.b_span_bytes,
                                     c.r_sub, c.k_lanes, c.sub_col_mask, c.sub_col_shift,
                                     c.s_row_bytes, 0xDEADBEEFU, sink_gate);
        } else if (c.q_groups == 2) {
            gpu_probe::launch_kernel(p33_stream_kernel<2>, dim3(c.grid_ctas), dim3(c.block_threads),
                                     c.dyn_smem_bytes, stream, src_ptr, d_check_out,
                                     c.total_tasks, c.num_row_tiles, c.num_col_splits,
                                     c.perm_mode, c.perm_a, c.perm_b, c.interleave_g,
                                     c.r_tile, c.c_split_bytes, c.b_span_bytes,
                                     c.r_sub, c.k_lanes, c.sub_col_mask, c.sub_col_shift,
                                     c.s_row_bytes, 0xDEADBEEFU, sink_gate);
        } else if (c.q_groups == 4) {
            gpu_probe::launch_kernel(p33_stream_kernel<4>, dim3(c.grid_ctas), dim3(c.block_threads),
                                     c.dyn_smem_bytes, stream, src_ptr, d_check_out,
                                     c.total_tasks, c.num_row_tiles, c.num_col_splits,
                                     c.perm_mode, c.perm_a, c.perm_b, c.interleave_g,
                                     c.r_tile, c.c_split_bytes, c.b_span_bytes,
                                     c.r_sub, c.k_lanes, c.sub_col_mask, c.sub_col_shift,
                                     c.s_row_bytes, 0xDEADBEEFU, sink_gate);
        } else {
            gpu_probe::launch_kernel(p33_stream_kernel<8>, dim3(c.grid_ctas), dim3(c.block_threads),
                                     c.dyn_smem_bytes, stream, src_ptr, d_check_out,
                                     c.total_tasks, c.num_row_tiles, c.num_col_splits,
                                     c.perm_mode, c.perm_a, c.perm_b, c.interleave_g,
                                     c.r_tile, c.c_split_bytes, c.b_span_bytes,
                                     c.r_sub, c.k_lanes, c.sub_col_mask, c.sub_col_shift,
                                     c.s_row_bytes, 0xDEADBEEFU, sink_gate);
        }
    };

    // Exact 64-bit integer checksum verification across ALL Q={1,2,4,8}, ALL 5 permutations,
    // both 256 & 192 thread geometries, padded pitches, base offsets, and grid-depth controls!
    bool all_correct = true;
    int verified_count = 0;
    {
        auto cpu_exact_matrix_sum = [&](const P33Condition& c) -> std::uint64_t {
            const std::size_t total_rows =
                static_cast<std::size_t>(c.num_row_tiles) * static_cast<std::size_t>(c.r_tile);
            const std::size_t words_per_row = c.c_used_bytes / sizeof(std::uint32_t);
            const std::size_t tile_words = kTileInitBytes / sizeof(std::uint32_t);
            std::uint64_t sum = 0ULL;
            for (std::size_t r = 0; r < total_rows; ++r) {
                std::size_t row_word_start = ((c.base_offset_bytes + r * c.s_row_bytes) / sizeof(std::uint32_t)) % tile_words;
                for (std::size_t w = 0; w < words_per_row; ++w) {
                    sum += static_cast<std::uint64_t>(h_tile_u32[(row_word_start + w) % tile_words]);
                }
            }
            return sum;
        };

        // Cache CPU reference sum by (num_row_tiles * r_tile, c_used_bytes, s_row_bytes, base_offset_bytes)
        std::map<std::tuple<std::size_t, std::size_t, std::size_t, std::size_t>, std::uint64_t> ref_cache;
        for (std::size_t ci = 0; ci < conds.size(); ++ci) {
            const auto& c = conds[ci];
            // Verify at least every distinct permutation, Q, thread count (128/192/256), padded pitch, and holdout tag
            bool check_this = (ci < 16) || (c.split == "holdout_synthetic" && (ci % 3 == 0)) ||
                              (c.split == "holdout_narrow_transfer" && (ci % 4 == 0)) ||
                              (c.group_tag.find("T3_") == 0 && (ci % 4 == 0)) ||
                              (c.group_tag.find("T4_") == 0 && (ci % 3 == 0)) ||
                              (c.q_groups == 8 && (ci % 4 == 0));
            if (!check_this) continue;

            std::size_t total_rows =
                static_cast<std::size_t>(c.num_row_tiles) * static_cast<std::size_t>(c.r_tile);
            auto rkey = std::make_tuple(total_rows, c.c_used_bytes, c.s_row_bytes, c.base_offset_bytes);
            auto it = ref_cache.find(rkey);
            std::uint64_t expected = (it != ref_cache.end()) ? it->second : (ref_cache[rkey] = cpu_exact_matrix_sum(c));

            gpu_probe::memset(d_check_out, 0, sizeof(unsigned long long));
            launch_p33(c, 0, 1);
            stream.synchronize();
            unsigned long long got = 0ULL;
            gpu_probe::memcpy(&got, d_check_out, sizeof(unsigned long long), gpu_probe::MemcpyKind::DeviceToHost);
            if (static_cast<std::uint64_t>(got) != expected) {
                std::fprintf(stderr,
                             "P33 exact u64 checksum FAILED at cond %zu (%s/%s perm=%d Q=%d span=%d s_row=%zu): got=%llu exp=%llu\n",
                             ci, c.split.c_str(), c.group_tag.c_str(), c.perm_mode, c.q_groups,
                             c.b_span_bytes, c.s_row_bytes, got, static_cast<unsigned long long>(expected));
                all_correct = false;
            }
            ++verified_count;
        }
    }

    // Precompute exact Gate-0 multiscale locality descriptors for every condition
    std::vector<LocalityDescriptors> descs(conds.size());
    for (std::size_t ci = 0; ci < conds.size(); ++ci) {
        descs[ci] = compute_locality_descriptors(conds[ci], cu, wave_w);
    }

    // Randomized Complete Block Execution across `opts.blocks` blocks (interleaving train + holdout_synthetic
    // + holdout_narrow_transfer uniformly within each randomized block so all splits experience identical thermal/clock state!)
    const int timed_reps = std::max(3, std::min(opts.reps, 15));
    const int warmup_reps = std::max(2, opts.warmup);
    std::vector<P33Accum> accs(conds.size());

    for (int blk = 0; blk < opts.blocks; ++blk) {
        gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
        auto sched = gpu_probe::generate_randomized_trial_order(
            conds.size(), 1, static_cast<std::uint32_t>(opts.seed + 131071ULL * static_cast<std::uint64_t>(blk + 1)));

        int slot_cursor = blk;
        for (const auto& entry : sched) {
            const std::size_t ci = entry.condition_index;
            const auto& c = conds[ci];
            const int batch_n = (c.useful_bytes <= 12ULL * 1024ULL * 1024ULL) ? 4 : 2;

            auto tc = gpu_probe::measure_batched_stream(stream, warmup_reps, timed_reps, batch_n,
                                                        [&](int b) {
                                                            launch_p33(c, slot_cursor + b, 0);
                                                        });
            slot_cursor += batch_n * (warmup_reps + timed_reps);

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

    // Targeted stability refinement pass (Gate 1 Finding C1):
    // Re-measure any cell with initial rel_iqr > 0.08 PLUS the headline low-MLP narrow-span
    // calibration family (threads=256, Q=1, span=128, pitch=8192 — former cells 248, 296, 297)
    // across 4 additional randomized blocks to establish tight block-median stability!
    std::vector<std::size_t> refine_indices;
    for (std::size_t ci = 0; ci < conds.size(); ++ci) {
        const auto& c = conds[ci];
        auto st = gpu_probe::compute_sample_stats(accs[ci].device_samples_us);
        double rel_iqr = (st.median > 0.0) ? (st.iqr / st.median) : 0.0;
        bool is_headline_family = (c.split == "train" && c.ws_mode == "rotating" &&
                                   c.block_threads == 256 && c.q_groups == 1 &&
                                   c.b_span_bytes == 128 && c.s_row_bytes == 8192ULL &&
                                   c.c_used_bytes == 8192ULL);
        if (rel_iqr > 0.08 || is_headline_family) {
            refine_indices.push_back(ci);
        }
    }
    if (!refine_indices.empty()) {
        constexpr int kExtraRefineBlocks = 4;
        for (int rblk = 0; rblk < kExtraRefineBlocks; ++rblk) {
            gpu_probe::run_dvfs_thermal_burn(props, stream, 20.0);
            auto rsched = gpu_probe::generate_randomized_trial_order(
                refine_indices.size(), 1,
                static_cast<std::uint32_t>(opts.seed + 999983ULL * static_cast<std::uint64_t>(rblk + 1)));
            int slot_cursor = opts.blocks + rblk;
            for (const auto& entry : rsched) {
                const std::size_t ci = refine_indices[entry.condition_index];
                const auto& c = conds[ci];
                const int batch_n = (c.useful_bytes <= 12ULL * 1024ULL * 1024ULL) ? 4 : 2;
                auto tc = gpu_probe::measure_batched_stream(stream, warmup_reps + 1, timed_reps, batch_n,
                                                            [&](int b) {
                                                                launch_p33(c, slot_cursor + b, 0);
                                                            });
                slot_cursor += batch_n * (warmup_reps + 1 + timed_reps);
                auto& dst = accs[ci];
                dst.device_samples_us.insert(dst.device_samples_us.end(),
                                             tc.device_samples_us.begin(), tc.device_samples_us.end());
                dst.enqueue_samples_us.insert(dst.enqueue_samples_us.end(),
                                              tc.enqueue_samples_us.begin(), tc.enqueue_samples_us.end());
                dst.wall_samples_us.insert(dst.wall_samples_us.end(),
                                           tc.wall_samples_us.begin(), tc.wall_samples_us.end());
                dst.block_medians_us.push_back(tc.device_us.median);
            }
        }
        sentinel_checks.push_back(sentinel.check_drift(stream, 0.05, 12, 9));
    }

    double max_sentinel_drift = 0.0;
    bool sentinel_ok = true;
    for (const auto& sr : sentinel_checks) {
        max_sentinel_drift = std::max(max_sentinel_drift, sr.relative_drift);
        sentinel_ok = sentinel_ok && sr.within_drift_budget && sr.numerical_valid;
    }

    int n_train = 0, n_holdout = 0, n_narrow_transfer = 0;
    for (const auto& c : conds) {
        if (c.split == "train") ++n_train;
        else if (c.split == "holdout_synthetic") ++n_holdout;
        else if (c.split == "holdout_narrow_transfer") ++n_narrow_transfer;
    }

    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p33_memory_parallelism");
    jw.key("device");
    jw.begin_object();
    jw.field("device_id", props.device_id);
    jw.field("name", props.name);
    jw.field("compute_unit_count", props.compute_unit_count);
    jw.field("wave_width", props.wave_width);
    jw.field("l2_cache_bytes", props.l2_cache_bytes);
    jw.field("shared_mem_per_cu", props.shared_mem_per_cu);
    jw.end_object();

    jw.key("config");
    jw.begin_object();
    jw.field("blocks", opts.blocks);
    jw.field("reps_per_block", timed_reps);
    jw.field("warmup", warmup_reps);
    jw.field("stability_refined_condition_count", static_cast<int>(refine_indices.size()));
    jw.field("cold_ring_slots", kColdSlots);
    jw.field("dvfs_initial_burn_ms", burn_ms);
    jw.field("train_condition_count", n_train);
    jw.field("holdout_synthetic_condition_count", n_holdout);
    jw.field("holdout_narrow_transfer_condition_count", n_narrow_transfer);
    jw.field("gemv_endpoint_timings_included", false);
    jw.end_object();

    jw.key("correctness");
    jw.begin_object();
    jw.field("passed", all_correct);
    jw.field("exact_u64_verified_conditions", verified_count);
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

    jw.key("runtime_kernels");
    jw.begin_array();
    for (int q : {1, 2, 4, 8}) {
        auto a = attr_for_q(q);
        jw.begin_object();
        jw.field("symbol", std::string("p33_stream_kernel_q") + std::to_string(q));
        jw.field("q_groups", q);
        jw.field("num_regs", a.num_regs);
        jw.field("shared_bytes", a.shared_bytes);
        jw.field("local_bytes", a.local_bytes);
        jw.field("occupancy_max_blocks_per_cu_256", occ_for_q(q, 256, 0));
        jw.field("occupancy_max_blocks_per_cu_192", occ_for_q(q, 192, 0));
        jw.field("occupancy_max_blocks_per_cu_128", occ_for_q(q, 128, 0));
        jw.end_object();
    }
    jw.end_array();

    jw.key("memory_parallelism_rows");
    jw.begin_array();
    for (std::size_t ci = 0; ci < conds.size(); ++ci) {
        const auto& c = conds[ci];
        const auto& d = descs[ci];
        const auto& a = accs[ci];
        auto dev_st = gpu_probe::compute_sample_stats(a.device_samples_us);

        const double med_us = dev_st.median;
        const double useful_bw_gbps = static_cast<double>(c.useful_bytes) / (med_us * 1e3);
        const double rel_iqr = (med_us > 0.0) ? (dev_st.iqr / med_us) : 0.0;

        jw.begin_object();
        jw.field("condition_id", static_cast<int>(ci));
        jw.field("split", c.split);
        jw.field("group_tag", c.group_tag);
        jw.field("working_set_mode", c.ws_mode);
        jw.field("useful_bytes", c.useful_bytes);
        jw.field("block_threads", c.block_threads);
        jw.field("target_blocks_per_cu", c.target_blocks_per_cu);
        jw.field("max_blocks_per_cu", c.max_blocks_per_cu);
        jw.field("dynamic_smem_bytes", c.dyn_smem_bytes);
        jw.field("resident_fraction", d.resident_fraction);
        jw.field("active_waves_per_cu", d.active_waves_per_cu);
        jw.field("active_waves_device", d.active_waves_device);
        jw.field("active_ctas_device", d.active_ctas_device);
        jw.field("load_groups_q", c.q_groups);
        jw.field("cta_span_bytes", c.b_span_bytes);
        jw.field("logical_row_used_bytes", c.c_used_bytes);
        jw.field("row_pitch_bytes", c.s_row_bytes);
        jw.field("pitch_pad_bytes", static_cast<long long>(c.s_row_bytes) - static_cast<long long>(c.c_used_bytes));
        jw.field("task_permutation", perm_mode_name(c.perm_mode, c.interleave_g));
        jw.field("interleave_group", c.interleave_g);
        jw.field("grid_ctas", c.grid_ctas);
        jw.field("total_tasks", c.total_tasks);
        jw.field("base_offset_bytes", c.base_offset_bytes);
        jw.field("D_128B", d.d_128b);
        jw.field("D_2KiB", d.d_2kib);
        jw.field("D_8KiB", d.d_8kib);
        jw.field("D_64KiB", d.d_64kib);
        jw.field("delta_cta_median_bytes", d.delta_cta_median_bytes);
        jw.field("delta_cta_mean_bytes", d.delta_cta_mean_bytes);
        auto blk_st = gpu_probe::compute_sample_stats(a.block_medians_us);
        const double blk_rel_iqr = (blk_st.median > 0.0) ? (blk_st.iqr / blk_st.median) : 0.0;
        jw.field("useful_bandwidth_gbps", useful_bw_gbps);
        jw.field("median_us", med_us);
        jw.field("iqr_us", dev_st.iqr);
        jw.field("rel_iqr", rel_iqr);
        jw.field("measured_blocks", static_cast<int>(a.block_medians_us.size()));
        jw.field("block_median_rel_iqr", blk_rel_iqr);
        jw.field("unstable_cell", rel_iqr > 0.10);
        jw.field("block_medians_us", a.block_medians_us);
        jw.field("T_device_samples_us", a.device_samples_us);
        jw.end_object();
    }
    jw.end_array();

    jw.end_object();
    gpu_probe::emit_json_output(opts, jw.str());

    gpu_probe::free(d_check_out);
    for (int r = 0; r < kColdSlots; ++r) {
        gpu_probe::free(d_raw_slots[r]);
    }

    return (all_correct && sentinel_ok) ? 0 : 1;
}
