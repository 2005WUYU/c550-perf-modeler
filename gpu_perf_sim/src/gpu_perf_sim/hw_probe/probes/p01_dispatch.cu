// Phase 1 Probe P01: Kernel Launch Floor and Grid Dispatch Scaling Curve
// Covers HardwareProfile v1.0 Core Fields 07-08:
//   07 launch_floor
//   08 grid_dispatch_curve

#include "../adapters/maca.hpp"
#include "../common/harness.hpp"
#include "../common/measurement.hpp"
#include "../common/validation.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace {

__global__ void empty_dispatch_kernel() {}

__global__ void minimal_gated_dispatch_kernel(std::uint32_t* __restrict__ sink,
                                              std::size_t cap,
                                              std::uint32_t seed_u32,
                                              int sink_gate) {
    if (sink_gate != 0) {
        const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid < cap) {
            sink[tid] = static_cast<std::uint32_t>(tid ^ seed_u32) * 0x9E3779B9U + 0x13579BDFU;
        }
    }
}

gpu_probe::ThreeClockSummary merge_three_clock_blocks(
    const std::vector<gpu_probe::ThreeClockSummary>& blocks,
    int batch_size) {
    gpu_probe::ThreeClockSummary merged;
    merged.batch_size = batch_size;
    for (const auto& b : blocks) {
        merged.enqueue_samples_us.insert(merged.enqueue_samples_us.end(),
                                         b.enqueue_samples_us.begin(),
                                         b.enqueue_samples_us.end());
        merged.device_samples_us.insert(merged.device_samples_us.end(),
                                        b.device_samples_us.begin(),
                                        b.device_samples_us.end());
        merged.wall_samples_us.insert(merged.wall_samples_us.end(),
                                      b.wall_samples_us.begin(),
                                      b.wall_samples_us.end());
    }
    merged.enqueue_us = gpu_probe::compute_sample_stats(merged.enqueue_samples_us);
    merged.device_us = gpu_probe::compute_sample_stats(merged.device_samples_us);
    merged.wall_us = gpu_probe::compute_sample_stats(merged.wall_samples_us);
    return merged;
}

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

    gpu_probe::Stream stream;
    const double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, stream, 60.0);

    gpu_probe::SentinelSessionMonitor sentinel(props);
    const gpu_probe::SentinelDriftReport sentinel_pre = sentinel.calibrate_baseline(stream);

    const std::vector<unsigned> grid_sizes = {1U, 16U, 104U, 208U, 512U, 1024U, 4096U, 16384U};
    const std::vector<unsigned> block_sizes = {64U, 128U, 256U, 512U};

    const std::size_t max_threads =
        static_cast<std::size_t>(grid_sizes.back()) * static_cast<std::size_t>(block_sizes.back());
    std::uint32_t* d_sink = gpu_probe::malloc_typed<std::uint32_t>(max_threads);
    gpu_probe::memset(d_sink, 0, max_threads * sizeof(std::uint32_t));

    // -------------------------------------------------------------------------
    // 1. Numerical verification across every (grid, block) configuration
    // -------------------------------------------------------------------------
    struct DispatchConfig {
        unsigned grid_ctas = 1;
        unsigned block_threads = 64;
        bool verified = false;
        std::size_t mismatches = 0;
    };

    std::vector<DispatchConfig> configs;
    configs.reserve(grid_sizes.size() * block_sizes.size());
    for (unsigned g : grid_sizes) {
        for (unsigned b : block_sizes) {
            configs.push_back(DispatchConfig{g, b, false, 0});
        }
    }

    std::size_t total_mismatches = 0;
    for (std::size_t ci = 0; ci < configs.size(); ++ci) {
        auto& cfg = configs[ci];
        const std::size_t total_elems =
            static_cast<std::size_t>(cfg.grid_ctas) * static_cast<std::size_t>(cfg.block_threads);
        const std::uint32_t seed_u32 = 0x51A70000U + static_cast<std::uint32_t>(ci * 97U + 3U);

        gpu_probe::launch_kernel(minimal_gated_dispatch_kernel,
                                 dim3(cfg.grid_ctas), dim3(cfg.block_threads), 0, stream,
                                 d_sink, total_elems, seed_u32, 1);
        stream.synchronize();

        // Check first block, middle block, last block (up to 3 full blocks)
        const std::vector<unsigned> check_bids = {
            0U,
            cfg.grid_ctas / 2U,
            cfg.grid_ctas - 1U,
        };
        std::vector<std::uint32_t> h_block(cfg.block_threads);
        std::size_t cfg_mismatches = 0;
        for (unsigned bid : check_bids) {
            const std::size_t base_tid = static_cast<std::size_t>(bid) * cfg.block_threads;
            gpu_probe::memcpy(h_block.data(), d_sink + base_tid,
                              cfg.block_threads * sizeof(std::uint32_t),
                              gpu_probe::MemcpyKind::DeviceToHost);
            for (unsigned tx = 0; tx < cfg.block_threads; ++tx) {
                const std::size_t tid = base_tid + tx;
                const std::uint32_t exp =
                    static_cast<std::uint32_t>(tid ^ seed_u32) * 0x9E3779B9U + 0x13579BDFU;
                if (h_block[tx] != exp) {
                    cfg_mismatches++;
                }
            }
        }
        cfg.mismatches = cfg_mismatches;
        cfg.verified = (cfg_mismatches == 0);
        total_mismatches += cfg_mismatches;
    }

    // Also run empty_dispatch_kernel once to validate error-free execution
    gpu_probe::launch_kernel(empty_dispatch_kernel, dim3(1), dim3(64), 0, stream);
    stream.synchronize();

    const auto attr_empty = gpu_probe::get_kernel_attributes(empty_dispatch_kernel);
    const auto attr_minimal = gpu_probe::get_kernel_attributes(minimal_gated_dispatch_kernel);

    // -------------------------------------------------------------------------
    // 2. Launch floor (Field 07): 4 conditions x 3 randomized blocks
    //    0: empty isolated (batch=1)
    //    1: empty batched-64 (batch=64)
    //    2: minimal_gated isolated (batch=1)
    //    3: minimal_gated batched-64 (batch=64)
    // -------------------------------------------------------------------------
    constexpr int kBatchN = 64;
    std::vector<std::vector<gpu_probe::ThreeClockSummary>> floor_blocks(4);
    for (auto& vec : floor_blocks) {
        vec.resize(static_cast<std::size_t>(opts.blocks));
    }

    const auto floor_sched = gpu_probe::generate_randomized_trial_order(
        4, opts.blocks, static_cast<std::uint32_t>(opts.seed & 0xFFFFFFFFULL));

    for (const auto& entry : floor_sched) {
        const std::size_t cond = entry.condition_index;
        const int blk = entry.block_index;
        if (cond == 0) {
            floor_blocks[0][static_cast<std::size_t>(blk)] =
                gpu_probe::measure_single_launch(stream, opts.warmup, opts.reps, [&]() {
                    gpu_probe::launch_kernel(empty_dispatch_kernel, dim3(1), dim3(64), 0, stream);
                });
        } else if (cond == 1) {
            floor_blocks[1][static_cast<std::size_t>(blk)] =
                gpu_probe::measure_batched_stream(stream, 2, opts.reps, kBatchN, [&](int) {
                    gpu_probe::launch_kernel(empty_dispatch_kernel, dim3(1), dim3(64), 0, stream);
                });
        } else if (cond == 2) {
            floor_blocks[2][static_cast<std::size_t>(blk)] =
                gpu_probe::measure_single_launch(stream, opts.warmup, opts.reps, [&]() {
                    gpu_probe::launch_kernel(minimal_gated_dispatch_kernel, dim3(1), dim3(64), 0, stream,
                                             d_sink, std::size_t{64}, 0x12345678U, 0);
                });
        } else {
            floor_blocks[3][static_cast<std::size_t>(blk)] =
                gpu_probe::measure_batched_stream(stream, 2, opts.reps, kBatchN, [&](int b_idx) {
                    gpu_probe::launch_kernel(minimal_gated_dispatch_kernel, dim3(1), dim3(64), 0, stream,
                                             d_sink, std::size_t{64},
                                             0x12345678U + static_cast<std::uint32_t>(b_idx), 0);
                });
        }
    }

    const gpu_probe::ThreeClockSummary empty_isolated = merge_three_clock_blocks(floor_blocks[0], 1);
    const gpu_probe::ThreeClockSummary empty_batched64 = merge_three_clock_blocks(floor_blocks[1], kBatchN);
    const gpu_probe::ThreeClockSummary min_isolated = merge_three_clock_blocks(floor_blocks[2], 1);
    const gpu_probe::ThreeClockSummary min_batched64 = merge_three_clock_blocks(floor_blocks[3], kBatchN);

    // -------------------------------------------------------------------------
    // 3. Grid dispatch curve (Field 08): 32 (grid, block) cells x 3 randomized blocks
    // -------------------------------------------------------------------------
    const int curve_batched_reps = std::max(3, (opts.reps + 1) / 2);
    std::vector<std::vector<gpu_probe::ThreeClockSummary>> curve_iso_blocks(configs.size());
    std::vector<std::vector<gpu_probe::ThreeClockSummary>> curve_bat_blocks(configs.size());
    for (std::size_t ci = 0; ci < configs.size(); ++ci) {
        curve_iso_blocks[ci].resize(static_cast<std::size_t>(opts.blocks));
        curve_bat_blocks[ci].resize(static_cast<std::size_t>(opts.blocks));
    }

    const auto curve_sched = gpu_probe::generate_randomized_trial_order(
        configs.size(), opts.blocks, static_cast<std::uint32_t>((opts.seed >> 16) ^ 0xA55A1234ULL));

    for (const auto& entry : curve_sched) {
        const std::size_t ci = entry.condition_index;
        const int blk = entry.block_index;
        const auto& cfg = configs[ci];
        const std::size_t cap =
            static_cast<std::size_t>(cfg.grid_ctas) * static_cast<std::size_t>(cfg.block_threads);

        curve_iso_blocks[ci][static_cast<std::size_t>(blk)] =
            gpu_probe::measure_single_launch(stream, 2, opts.reps, [&]() {
                gpu_probe::launch_kernel(minimal_gated_dispatch_kernel,
                                         dim3(cfg.grid_ctas), dim3(cfg.block_threads), 0, stream,
                                         d_sink, cap, 0xCAFE0000U, 0);
            });

        curve_bat_blocks[ci][static_cast<std::size_t>(blk)] =
            gpu_probe::measure_batched_stream(stream, 1, curve_batched_reps, kBatchN, [&](int b_idx) {
                gpu_probe::launch_kernel(minimal_gated_dispatch_kernel,
                                         dim3(cfg.grid_ctas), dim3(cfg.block_threads), 0, stream,
                                         d_sink, cap, 0xCAFE0000U + static_cast<std::uint32_t>(b_idx), 0);
            });
    }

    gpu_probe::free(d_sink);

    const gpu_probe::SentinelDriftReport sentinel_post = sentinel.check_drift(stream, 0.05);
    const bool all_passed = (total_mismatches == 0) &&
                            sentinel_pre.within_drift_budget &&
                            sentinel_post.within_drift_budget;

    // -------------------------------------------------------------------------
    // 4. Emit JSON output
    // -------------------------------------------------------------------------
    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p01_dispatch");
    jw.field("device_id", opts.device);
    jw.field("all_verified", all_passed);
    jw.field("total_numerical_mismatches", total_mismatches);
    jw.field("dvfs_burn_ms", burn_ms);
    jw.field("randomized_blocks", opts.blocks);
    jw.field("reps_per_block", opts.reps);
    jw.field("batch_size", kBatchN);

    jw.key("kernel_attributes");
    jw.begin_object();
    jw.key("empty_dispatch_kernel");
    jw.begin_object();
    jw.field("num_regs", attr_empty.num_regs);
    jw.field("shared_bytes", attr_empty.shared_bytes);
    jw.field("local_bytes", attr_empty.local_bytes);
    jw.field("max_threads_per_block", attr_empty.max_threads_per_block);
    jw.end_object();
    jw.key("minimal_gated_dispatch_kernel");
    jw.begin_object();
    jw.field("num_regs", attr_minimal.num_regs);
    jw.field("shared_bytes", attr_minimal.shared_bytes);
    jw.field("local_bytes", attr_minimal.local_bytes);
    jw.field("max_threads_per_block", attr_minimal.max_threads_per_block);
    jw.end_object();
    jw.end_object();

    auto write_floor_entry = [&](std::string_view name,
                                 const gpu_probe::ThreeClockSummary& pooled,
                                 const std::vector<gpu_probe::ThreeClockSummary>& per_blk) {
        jw.key(name);
        jw.begin_object();
        jw.key("pooled");
        gpu_probe::write_three_clock_json(jw, pooled);
        jw.key("per_block");
        jw.begin_array();
        for (std::size_t bi = 0; bi < per_blk.size(); ++bi) {
            jw.begin_object();
            jw.field("block_index", bi);
            jw.field("enqueue_median_us", per_blk[bi].enqueue_us.median);
            jw.field("device_median_us", per_blk[bi].device_us.median);
            jw.field("wall_median_us", per_blk[bi].wall_us.median);
            jw.end_object();
        }
        jw.end_array();
        jw.end_object();
    };

    jw.key("launch_floor");
    jw.begin_object();
    write_floor_entry("empty_isolated", empty_isolated, floor_blocks[0]);
    write_floor_entry("empty_batched64", empty_batched64, floor_blocks[1]);
    write_floor_entry("minimal_isolated", min_isolated, floor_blocks[2]);
    write_floor_entry("minimal_batched64", min_batched64, floor_blocks[3]);
    jw.end_object();

    jw.key("grid_dispatch_curve");
    jw.begin_array();
    for (std::size_t ci = 0; ci < configs.size(); ++ci) {
        const auto& cfg = configs[ci];
        const auto iso_pooled = merge_three_clock_blocks(curve_iso_blocks[ci], 1);
        const auto bat_pooled = merge_three_clock_blocks(curve_bat_blocks[ci], kBatchN);

        jw.begin_object();
        jw.field("grid_ctas", static_cast<std::size_t>(cfg.grid_ctas));
        jw.field("block_threads", static_cast<std::size_t>(cfg.block_threads));
        jw.field("total_threads", static_cast<std::size_t>(cfg.grid_ctas) * cfg.block_threads);
        jw.field("verified", cfg.verified);
        jw.field("mismatches", cfg.mismatches);
        jw.key("isolated");
        gpu_probe::write_three_clock_json(jw, iso_pooled);
        jw.key("batched64");
        gpu_probe::write_three_clock_json(jw, bat_pooled);
        jw.key("per_block_medians");
        jw.begin_array();
        for (int bi = 0; bi < opts.blocks; ++bi) {
            const auto& ib = curve_iso_blocks[ci][static_cast<std::size_t>(bi)];
            const auto& bb = curve_bat_blocks[ci][static_cast<std::size_t>(bi)];
            jw.begin_object();
            jw.field("block_index", bi);
            jw.field("isolated_enqueue_us", ib.enqueue_us.median);
            jw.field("isolated_device_us", ib.device_us.median);
            jw.field("isolated_wall_us", ib.wall_us.median);
            jw.field("batched64_enqueue_us", bb.enqueue_us.median);
            jw.field("batched64_device_us", bb.device_us.median);
            jw.field("batched64_wall_us", bb.wall_us.median);
            jw.end_object();
        }
        jw.end_array();
        jw.end_object();
    }
    jw.end_array();

    jw.key("sentinel_pre");
    write_sentinel_json(jw, sentinel_pre);
    jw.key("sentinel_post");
    write_sentinel_json(jw, sentinel_post);

    jw.end_object();

    gpu_probe::emit_json_output(opts, jw.str());
    return all_passed ? 0 : 1;
}
