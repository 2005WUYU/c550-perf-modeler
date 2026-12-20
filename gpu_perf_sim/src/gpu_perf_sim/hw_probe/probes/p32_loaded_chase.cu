// Probe P32: Loaded dependent pointer-chase latency curve L(BW) (Field 22: dependent_load_latency).
// Measures true non-degenerate Sattolo cyclic pointer-chase latency x = A[x] across working sets
// (8 KiB L1, 512 KiB L2-local, 2 MiB L2-shared, 64 MiB HBM) under calibrated concurrent background
// HBM streaming loads at {0%, 25%, 50%, 75%, 95%} of peak sustained HBM bandwidth.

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

struct alignas(32) ChaseNode32 {
    std::uint32_t next;
    std::uint32_t pad[7];
};

// Standalone peak HBM streaming read kernel used to determine 100% reference HBM bandwidth
// and calibrate (n_bg_ctas, delay_fma_iters) throttle points.
__global__ __launch_bounds__(256) void p32_stream_calibrate_kernel(
    const uint4* __restrict__ bg_buf,
    std::uint32_t* __restrict__ sink,
    std::size_t n_vec4,
    int delay_iters,
    std::uint32_t impossible_sentinel) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    std::uint32_t acc = 0U;
    float d0 = 1.0001f + static_cast<float>(threadIdx.x) * 1e-5f;
    float d1 = 0.9999f + static_cast<float>(threadIdx.x) * 1e-5f;

    for (std::size_t i = tid; i + 3 * stride < n_vec4; i += 4 * stride) {
        uint4 v0 = bg_buf[i];
        uint4 v1 = bg_buf[i + stride];
        uint4 v2 = bg_buf[i + 2 * stride];
        uint4 v3 = bg_buf[i + 3 * stride];
        acc ^= (v0.x + v1.y) ^ (v2.z + v3.w);

        if (delay_iters > 0) {
            #pragma unroll 1
            for (int d = 0; d < delay_iters; ++d) {
                d0 = d0 * 1.000001f + d1 * 0.000001f;
                d1 = d1 * 0.999999f + d0 * 0.000001f;
            }
            acc ^= static_cast<std::uint32_t>(d0);
        }
    }

    if (acc == impossible_sentinel && sink != nullptr) {
        sink[0] = acc;
    }
}

// Unified co-resident foreground pointer-chase (blockIdx.x == 0) + background HBM streamer (blockIdx.x >= 1).
// Keeping gridDim.x <= compute_unit_count (when possible) places blockIdx.x == 0 on its own dedicated CU
// while background CTAs load the shared memory subsystem at calibrated offered HBM bandwidth.
__global__ __launch_bounds__(256) void p32_unified_loaded_chase_kernel(
    const ChaseNode32* __restrict__ chase_nodes,
    const uint4* __restrict__ bg_buf,
    std::size_t bg_n_vec4,
    std::uint32_t* __restrict__ ctrl_flags,       // [0]=ready_ctas, [1]=state (0=warmup, 1=measure, 2=stop)
    unsigned long long* __restrict__ bg_bytes_acc, // bytes streamed while state == 1
    std::uint32_t* __restrict__ out_end_idx,
    std::uint64_t* __restrict__ out_cycles,
    int n_bg_ctas,
    int delay_iters,
    int warmup_steps,
    int timed_steps,
    std::uint32_t impossible_sentinel) {
    __shared__ std::uint32_t s_state;

    if (blockIdx.x == 0) {
        if (threadIdx.x != 0) {
            return;
        }
        // Wait for all background CTAs to enter active streaming state
        if (n_bg_ctas > 0) {
            std::uint64_t wait_start = gpu_probe::device_clock64();
            while (gpu_probe::atomic_add(&ctrl_flags[0], 0U) < static_cast<std::uint32_t>(n_bg_ctas)) {
                if (gpu_probe::device_clock64() - wait_start > 500000000ULL) {
                    break;
                }
            }
            // Brief settle (~25,000 cycles) so HBM queues reach steady-state occupancy
            std::uint64_t settle_start = gpu_probe::device_clock64();
            while (gpu_probe::device_clock64() - settle_start < 25000ULL) {
            }
        }

        std::uint32_t cur = 0U;
        #pragma unroll 1
        for (int i = 0; i < warmup_steps; ++i) {
            cur = chase_nodes[cur].next;
        }

        // Open exact concurrent bandwidth measurement window
        atomicExch(&ctrl_flags[1], 1U);
        std::uint64_t t0 = gpu_probe::device_clock64();

        #pragma unroll 1
        for (int i = 0; i < timed_steps; ++i) {
            cur = chase_nodes[cur].next;
        }

        std::uint64_t t1 = gpu_probe::device_clock64();
        // Close window & signal background CTAs to terminate
        atomicExch(&ctrl_flags[1], 2U);

        out_end_idx[0] = cur;
        out_cycles[0] = (t1 - t0);
        return;
    }

    // Background streaming CTA (blockIdx.x in [1 .. n_bg_ctas])
    // Each background CTA streams exclusively inside its own disjoint 16 MiB HBM slice
    // (bg_steps_per_cta = 4096 steps of 4 KiB = 16 MiB = 2x total L2 per CTA!), preventing any cross-CTA L2 surfing.
    const std::size_t bg_id = static_cast<std::size_t>(blockIdx.x - 1);
    const std::size_t steps_per_slice = 4096ULL;  // 4096 * 4 KiB = 16 MiB private slice per CTA
    const uint4* my_slice = bg_buf + bg_id * (steps_per_slice << 8);
    std::size_t step_pos = 0ULL;

    if (threadIdx.x == 0) {
        s_state = 0U;
        gpu_probe::atomic_add(&ctrl_flags[0], 1U);
    }
    gpu_probe::sync_threads();

    std::uint32_t acc = 0U;
    float d0 = 1.0001f + static_cast<float>(threadIdx.x) * 1e-5f;
    float d1 = 0.9999f + static_cast<float>(threadIdx.x) * 1e-5f;

    // Safety cap: max 65536 outer chunks of 64 KiB = 4 GiB per CTA (~200 ms max)
    for (int outer = 0; outer < 65536; ++outer) {
        if (threadIdx.x == 0) {
            s_state = gpu_probe::atomic_add(&ctrl_flags[1], 0U);
        }
        gpu_probe::sync_threads();
        std::uint32_t st = s_state;
        if (st >= 2U) {
            break;
        }

        // Issue 4 bursts of 4x uint4 (= 16 steps of 4 KiB = 64 KiB per CTA per outer check)
        #pragma unroll 1
        for (int burst = 0; burst < 4; ++burst) {
            std::size_t s0 = step_pos;
            std::size_t s1 = (s0 + 1) & (steps_per_slice - 1);
            std::size_t s2 = (s0 + 2) & (steps_per_slice - 1);
            std::size_t s3 = (s0 + 3) & (steps_per_slice - 1);
            step_pos = (s0 + 4) & (steps_per_slice - 1);

            uint4 v0 = my_slice[(s0 << 8) + threadIdx.x];
            uint4 v1 = my_slice[(s1 << 8) + threadIdx.x];
            uint4 v2 = my_slice[(s2 << 8) + threadIdx.x];
            uint4 v3 = my_slice[(s3 << 8) + threadIdx.x];
            acc ^= (v0.x + v1.y) ^ (v2.z + v3.w);

            if (delay_iters > 0) {
                #pragma unroll 1
                for (int d = 0; d < delay_iters; ++d) {
                    d0 = d0 * 1.000001f + d1 * 0.000001f;
                    d1 = d1 * 0.999999f + d0 * 0.000001f;
                }
                acc ^= static_cast<std::uint32_t>(d0);
            }
        }

        if (st == 1U && threadIdx.x == 0) {
            atomicAdd(bg_bytes_acc, 65536ULL);
        }
    }

    if (acc == impossible_sentinel && out_end_idx != nullptr) {
        out_end_idx[1] = acc;
    }
}

struct SattoloSpec {
    std::string label;
    std::size_t ws_bytes;
    std::size_t node_offset;
    std::size_t node_count;
    int warmup_steps;
    int timed_steps;
    std::uint32_t expected_end;
    bool non_degenerate;
    double mean_jump_bytes;
};

inline bool make_sattolo_cycle(std::vector<ChaseNode32>& out, std::size_t n_nodes,
                               std::uint64_t seed, double& mean_jump_bytes) {
    out.assign(n_nodes, ChaseNode32{0U, {0, 0, 0, 0, 0, 0, 0}});
    std::vector<std::uint32_t> perm(n_nodes);
    std::iota(perm.begin(), perm.end(), 0U);
    std::uint64_t rng = seed ^ (static_cast<std::uint64_t>(n_nodes) * 0x94D049BB133111EBULL);
    for (std::size_t i = n_nodes - 1; i > 0; --i) {
        std::size_t j = static_cast<std::size_t>(gpu_probe::splitmix64_step(rng) % i);
        std::swap(perm[i], perm[j]);
    }
    for (std::size_t i = 0; i < n_nodes; ++i) {
        out[i].next = perm[i];
        out[i].pad[0] = static_cast<std::uint32_t>(i);
    }

    std::uint32_t cur = 0U;
    double jsum = 0.0;
    for (std::size_t s = 0; s < n_nodes; ++s) {
        std::uint32_t nxt = out[cur].next;
        if (nxt >= n_nodes || nxt == cur) return false;
        if (s + 1 < n_nodes && nxt == 0U) return false;
        std::size_t d = (nxt > cur) ? static_cast<std::size_t>(nxt - cur) : static_cast<std::size_t>(cur - nxt);
        jsum += static_cast<double>(d) * sizeof(ChaseNode32);
        cur = nxt;
    }
    mean_jump_bytes = jsum / static_cast<double>(n_nodes);
    return (cur == 0U);
}

struct ThrottlePoint {
    double target_fraction;
    int n_bg_ctas;
    int delay_iters;
    double calibrated_standalone_bw_gbps;
};

struct ChaseCond {
    std::size_t ws_idx;
    std::size_t throttle_idx;
};

struct ChaseAccum {
    std::vector<double> cycles_per_load;
    std::vector<double> latency_ns;
    std::vector<double> concurrent_bw_gbps;
    std::vector<double> kernel_device_us;
    std::vector<double> block_median_ns;
};

}  // namespace

int main(int argc, char** argv) {
    auto opts = gpu_probe::parse_cli(argc, argv);
    gpu_probe::set_device(opts.device);
    auto props = gpu_probe::get_device_properties(opts.device);
    gpu_probe::Stream stream;

    const int cu = std::max(1, props.compute_unit_count);
    gpu_probe::SentinelSessionMonitor sentinel(props, 64ULL * 1024ULL * 1024ULL, opts.seed);
    double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, stream, 150.0);
    auto sentinel_base = sentinel.calibrate_baseline(stream, 12, 9);
    std::vector<gpu_probe::SentinelDriftReport> sentinel_checks;
    sentinel_checks.push_back(sentinel_base);

    // Allocate 2 rotating disjoint per-CTA background HBM arenas (each cu * 16 MiB >= 1.66 GiB)
    constexpr std::size_t kSliceBytesPerCta = 16ULL * 1024ULL * 1024ULL;
    const std::size_t bg_arena_bytes =
        std::max<std::size_t>(256ULL * 1024ULL * 1024ULL, static_cast<std::size_t>(cu) * kSliceBytesPerCta);
    const std::size_t kBgBytes = 256ULL * 1024ULL * 1024ULL;  // for standalone peak reference read
    const std::size_t kBgVec4 = kBgBytes / sizeof(uint4);
    const std::size_t bg_arena_vec4 = bg_arena_bytes / sizeof(uint4);
    const std::uint64_t rt_seed = gpu_probe::make_runtime_seed(opts.seed, false);
    std::vector<std::uint32_t> h_bg =
        gpu_probe::init_deterministic_u32((64ULL * 1024ULL * 1024ULL) / sizeof(std::uint32_t), rt_seed);

    uint4* d_bg0 = gpu_probe::malloc_typed<uint4>(bg_arena_vec4);
    uint4* d_bg1 = gpu_probe::malloc_typed<uint4>(bg_arena_vec4);
    for (std::size_t off = 0; off < bg_arena_bytes; off += kSliceBytesPerCta) {
        std::size_t copy_b = std::min<std::size_t>(kSliceBytesPerCta, bg_arena_bytes - off);
        gpu_probe::memcpy(reinterpret_cast<std::uint8_t*>(d_bg0) + off, h_bg.data(),
                          copy_b, gpu_probe::MemcpyKind::HostToDevice);
        gpu_probe::memcpy(reinterpret_cast<std::uint8_t*>(d_bg1) + off, h_bg.data(),
                          copy_b, gpu_probe::MemcpyKind::HostToDevice);
    }

    std::uint32_t* d_ctrl = gpu_probe::malloc_typed<std::uint32_t>(4);
    unsigned long long* d_bg_bytes = gpu_probe::malloc_typed<unsigned long long>(1);
    std::uint32_t* d_end_idx = gpu_probe::malloc_typed<std::uint32_t>(2);
    std::uint64_t* d_cycles = gpu_probe::malloc_typed<std::uint64_t>(1);

    // Build Sattolo cycles for 8 KiB (L1), 512 KiB (L2-local), 2 MiB (L2-shared), 64 MiB (HBM)
    struct WsReq {
        const char* label;
        std::size_t bytes;
        int timed_steps;
    };
    const std::vector<WsReq> ws_reqs = {
        {"L1_8KiB", 8ULL * 1024ULL, 65536},
        {"L2_local_512KiB", 512ULL * 1024ULL, 32768},
        {"L2_2MiB", 2ULL * 1024ULL * 1024ULL, 32768},
        {"HBM_64MiB", 64ULL * 1024ULL * 1024ULL, 16384},
    };

    std::size_t total_nodes = 0;
    for (const auto& r : ws_reqs) total_nodes += r.bytes / sizeof(ChaseNode32);
    ChaseNode32* d_chase_all = gpu_probe::malloc_typed<ChaseNode32>(total_nodes);

    bool all_correct = true;
    std::vector<SattoloSpec> specs;
    std::size_t cur_off = 0;
    {
        std::vector<ChaseNode32> tmp;
        for (std::size_t i = 0; i < ws_reqs.size(); ++i) {
            std::size_t n_nodes = ws_reqs[i].bytes / sizeof(ChaseNode32);
            double mean_jump = 0.0;
            bool ok = make_sattolo_cycle(tmp, n_nodes, rt_seed + i * 4099ULL, mean_jump);
            all_correct = all_correct && ok;

            int w_steps = (ws_reqs[i].bytes <= 4ULL * 1024ULL * 1024ULL)
                              ? static_cast<int>(std::max<std::size_t>(2ULL * n_nodes, 4096ULL))
                              : 16384;
            int t_steps = ws_reqs[i].timed_steps;
            std::uint32_t c = 0U;
            for (int s = 0; s < w_steps + t_steps; ++s) c = tmp[c].next;

            gpu_probe::memcpy(d_chase_all + cur_off, tmp.data(), n_nodes * sizeof(ChaseNode32),
                              gpu_probe::MemcpyKind::HostToDevice);
            specs.push_back(SattoloSpec{
                ws_reqs[i].label,
                ws_reqs[i].bytes,
                cur_off,
                n_nodes,
                w_steps,
                t_steps,
                c,
                ok,
                mean_jump,
            });
            cur_off += n_nodes;
        }
    }

    // Calibrate empirical clock64() GHz using 8 KiB unloaded chase (262144 - 65536 steps)
    double calibrated_clock64_ghz = (props.clock_rate_khz > 0)
                                        ? (static_cast<double>(props.clock_rate_khz) * 1e-6)
                                        : 1.4;
    {
        auto cal_run = [&](int t_steps, double& med_us, double& med_cyc) {
            gpu_probe::Event e0(true), e1(true);
            std::vector<double> us_v, cyc_v;
            for (int r = 0; r < 5; ++r) {
                gpu_probe::memset(d_ctrl, 0, 4 * sizeof(std::uint32_t));
                e0.record(stream);
                gpu_probe::launch_kernel(p32_unified_loaded_chase_kernel, dim3(1), dim3(256), 0, stream,
                                         d_chase_all + specs[0].node_offset, d_bg0, kBgVec4, d_ctrl, d_bg_bytes,
                                         d_end_idx, d_cycles, 0, 0, 1024, t_steps, 0xDEADBEEFU);
                e1.record(stream);
                e1.synchronize();
                std::uint64_t hc = 0ULL;
                gpu_probe::memcpy(&hc, d_cycles, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
                us_v.push_back(gpu_probe::Event::elapsed_us(e0, e1));
                cyc_v.push_back(static_cast<double>(hc));
            }
            med_us = gpu_probe::compute_sample_stats(us_v).median;
            med_cyc = gpu_probe::compute_sample_stats(cyc_v).median;
        };
        double u1 = 0.0, c1 = 0.0, u2 = 0.0, c2 = 0.0;
        cal_run(65536, u1, c1);
        cal_run(262144, u2, c2);
        if (u2 > u1 + 100.0 && c2 > c1) {
            calibrated_clock64_ghz = (c2 - c1) / ((u2 - u1) * 1000.0);
        }
    }

    // Measure standalone peak sustained HBM read bandwidth (2 * cu CTAs, 0 delay, alternating d_bg0/d_bg1)
    double peak_hbm_bw_gbps = 0.0;
    {
        int slot = 0;
        auto tc_peak = gpu_probe::measure_single_launch(stream, 3, 7, [&]() {
            const uint4* buf = ((slot++ & 1) == 0) ? d_bg0 : d_bg1;
            gpu_probe::launch_kernel(p32_stream_calibrate_kernel, dim3(cu * 2), dim3(256), 0, stream,
                                     buf, d_end_idx, kBgVec4, 0, 0xDEADBEEFU);
        });
        peak_hbm_bw_gbps = static_cast<double>(kBgBytes) / (tc_peak.device_us.median * 1e3);
    }

    // Build candidate throttle menu and measure actual achieved concurrent BW during a quick calibration chase!
    struct CandidateThrottle {
        int n_bg;
        int delay;
        double measured_concurrent_bw;
    };
    std::vector<CandidateThrottle> candidates;
    {
        const int max_isolated_bg = std::max(1, cu - 1);
        std::vector<std::pair<int, int>> grid_menu = {
            {std::max(1, cu / 8), 32},
            {std::max(1, cu / 6), 16},
            {std::max(1, cu / 4), 24},
            {std::max(1, cu / 4), 8},
            {std::max(1, cu / 4), 0},
            {std::max(1, cu / 2), 24},
            {std::max(1, cu / 2), 8},
            {std::max(1, cu / 2), 0},
            {std::max(1, (cu * 3) / 4), 12},
            {std::max(1, (cu * 3) / 4), 4},
            {std::max(1, (cu * 3) / 4), 0},
            {max_isolated_bg, 12},
            {max_isolated_bg, 6},
            {max_isolated_bg, 3},
            {max_isolated_bg, 1},
            {max_isolated_bg, 0},
        };
        for (const auto& gm : grid_menu) {
            gpu_probe::memset(d_ctrl, 0, 4 * sizeof(std::uint32_t));
            gpu_probe::memset(d_bg_bytes, 0, sizeof(unsigned long long));
            gpu_probe::launch_kernel(p32_unified_loaded_chase_kernel, dim3(1 + gm.first), dim3(256), 0, stream,
                                     d_chase_all + specs.back().node_offset, d_bg0, kBgVec4, d_ctrl, d_bg_bytes,
                                     d_end_idx, d_cycles, gm.first, gm.second, 2048, 8192, 0xDEADBEEFU);
            stream.synchronize();
            std::uint64_t h_cyc = 0ULL;
            unsigned long long h_bytes = 0ULL;
            gpu_probe::memcpy(&h_cyc, d_cycles, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
            gpu_probe::memcpy(&h_bytes, d_bg_bytes, sizeof(unsigned long long), gpu_probe::MemcpyKind::DeviceToHost);
            double win_ns = static_cast<double>(h_cyc) / calibrated_clock64_ghz;
            double bw = (win_ns > 0.0) ? (static_cast<double>(h_bytes) / win_ns) : 0.0;
            candidates.push_back(CandidateThrottle{gm.first, gm.second, bw});
        }
    }

    // Select calibrated throttle points closest to {0.0, 0.25, 0.50, 0.75, 0.95} * peak_hbm_bw_gbps
    const std::vector<double> target_fracs = {0.00, 0.25, 0.50, 0.75, 0.95};
    std::vector<ThrottlePoint> throttles;
    for (double tf : target_fracs) {
        if (tf <= 0.0) {
            throttles.push_back(ThrottlePoint{0.0, 0, 0, 0.0});
            continue;
        }
        double target_bw = tf * peak_hbm_bw_gbps;
        std::size_t best_j = 0;
        double best_err = 1e30;
        for (std::size_t j = 0; j < candidates.size(); ++j) {
            // Prefer keeping n_bg <= cu - 1 (dedicated chaser CU!) unless >3% closer on 0.95
            double penalty = (candidates[j].n_bg >= cu && tf < 0.90) ? (0.10 * peak_hbm_bw_gbps) : 0.0;
            double err = std::abs(candidates[j].measured_concurrent_bw - target_bw) + penalty;
            if (err < best_err) {
                best_err = err;
                best_j = j;
            }
        }
        throttles.push_back(ThrottlePoint{
            tf,
            candidates[best_j].n_bg,
            candidates[best_j].delay,
            candidates[best_j].measured_concurrent_bw,
        });
    }

    std::vector<ChaseCond> conds;
    for (std::size_t wi = 0; wi < specs.size(); ++wi) {
        for (std::size_t ti = 0; ti < throttles.size(); ++ti) {
            conds.push_back(ChaseCond{wi, ti});
        }
    }
    std::vector<ChaseAccum> accs(conds.size());

    // Randomized Complete Block Execution across `opts.blocks` blocks
    const int timed_reps = std::max(3, std::min(opts.reps, 5));

    for (int blk = 0; blk < opts.blocks; ++blk) {
        gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
        auto sched = gpu_probe::generate_randomized_trial_order(
            conds.size(), 1, static_cast<std::uint32_t>(opts.seed + 65537ULL * static_cast<std::uint64_t>(blk + 1)));

        int rot = blk;
        for (const auto& entry : sched) {
            const std::size_t ci = entry.condition_index;
            const auto& sp = specs[conds[ci].ws_idx];
            const auto& th = throttles[conds[ci].throttle_idx];
            auto& dst = accs[ci];

            // 1 warmup launch
            {
                gpu_probe::memset(d_ctrl, 0, 4 * sizeof(std::uint32_t));
                gpu_probe::memset(d_bg_bytes, 0, sizeof(unsigned long long));
                const uint4* bg = ((rot++ & 1) == 0) ? d_bg0 : d_bg1;
                gpu_probe::launch_kernel(p32_unified_loaded_chase_kernel, dim3(1 + th.n_bg_ctas), dim3(256), 0, stream,
                                         d_chase_all + sp.node_offset, bg, kBgVec4, d_ctrl, d_bg_bytes,
                                         d_end_idx, d_cycles, th.n_bg_ctas, th.delay_iters,
                                         sp.warmup_steps, sp.timed_steps, 0xDEADBEEFU);
                stream.synchronize();
                std::uint32_t got_end = 0U;
                gpu_probe::memcpy(&got_end, d_end_idx, sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);
                if (got_end != sp.expected_end) {
                    all_correct = false;
                }
            }

            std::vector<double> blk_ns;
            gpu_probe::Event e0(true), e1(true);
            for (int r = 0; r < timed_reps; ++r) {
                gpu_probe::memset(d_ctrl, 0, 4 * sizeof(std::uint32_t));
                gpu_probe::memset(d_bg_bytes, 0, sizeof(unsigned long long));
                const uint4* bg = ((rot++ & 1) == 0) ? d_bg0 : d_bg1;

                e0.record(stream);
                gpu_probe::launch_kernel(p32_unified_loaded_chase_kernel, dim3(1 + th.n_bg_ctas), dim3(256), 0, stream,
                                         d_chase_all + sp.node_offset, bg, kBgVec4, d_ctrl, d_bg_bytes,
                                         d_end_idx, d_cycles, th.n_bg_ctas, th.delay_iters,
                                         sp.warmup_steps, sp.timed_steps, 0xDEADBEEFU);
                e1.record(stream);
                e1.synchronize();

                double dev_us = gpu_probe::Event::elapsed_us(e0, e1);
                std::uint64_t h_cyc = 0ULL;
                unsigned long long h_bytes = 0ULL;
                std::uint32_t got_end = 0U;
                gpu_probe::memcpy(&h_cyc, d_cycles, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
                gpu_probe::memcpy(&h_bytes, d_bg_bytes, sizeof(unsigned long long), gpu_probe::MemcpyKind::DeviceToHost);
                gpu_probe::memcpy(&got_end, d_end_idx, sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);
                if (got_end != sp.expected_end) {
                    all_correct = false;
                }

                double cyc_per_load = static_cast<double>(h_cyc) / static_cast<double>(sp.timed_steps);
                double ns_per_load = cyc_per_load / calibrated_clock64_ghz;
                double win_ns = static_cast<double>(h_cyc) / calibrated_clock64_ghz;
                double conc_bw = (th.n_bg_ctas == 0) ? 0.0 : ((win_ns > 0.0) ? (static_cast<double>(h_bytes) / win_ns) : 0.0);

                dst.cycles_per_load.push_back(cyc_per_load);
                dst.latency_ns.push_back(ns_per_load);
                dst.concurrent_bw_gbps.push_back(conc_bw);
                dst.kernel_device_us.push_back(dev_us);
                blk_ns.push_back(ns_per_load);
            }
            dst.block_median_ns.push_back(gpu_probe::compute_sample_stats(blk_ns).median);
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

    auto attr_cal = gpu_probe::get_kernel_attributes(p32_stream_calibrate_kernel);
    auto attr_uni = gpu_probe::get_kernel_attributes(p32_unified_loaded_chase_kernel);
    int occ_cal = gpu_probe::occupancy_max_active_blocks(p32_stream_calibrate_kernel, 256, 0);
    int occ_uni = gpu_probe::occupancy_max_active_blocks(p32_unified_loaded_chase_kernel, 256, 0);

    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p32_loaded_chase");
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
    jw.field("dvfs_initial_burn_ms", burn_ms);
    jw.field("calibrated_clock64_ghz", calibrated_clock64_ghz);
    jw.field("reference_peak_hbm_read_bw_gbps", peak_hbm_bw_gbps);
    jw.end_object();

    jw.key("correctness");
    jw.begin_object();
    jw.field("passed", all_correct);
    jw.key("sattolo_cycles");
    jw.begin_array();
    for (const auto& sp : specs) {
        jw.begin_object();
        jw.field("label", sp.label);
        jw.field("working_set_bytes", sp.ws_bytes);
        jw.field("node_count", sp.node_count);
        jw.field("non_degenerate", sp.non_degenerate);
        jw.field("mean_jump_bytes", sp.mean_jump_bytes);
        jw.field("expected_end_index", static_cast<std::size_t>(sp.expected_end));
        jw.end_object();
    }
    jw.end_array();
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
    jw.begin_object();
    jw.field("symbol", "p32_stream_calibrate_kernel");
    jw.field("block_threads", 256);
    jw.field("num_regs", attr_cal.num_regs);
    jw.field("shared_bytes", attr_cal.shared_bytes);
    jw.field("local_bytes", attr_cal.local_bytes);
    jw.field("occupancy_max_blocks_per_cu", occ_cal);
    jw.end_object();
    jw.begin_object();
    jw.field("symbol", "p32_unified_loaded_chase_kernel");
    jw.field("block_threads", 256);
    jw.field("num_regs", attr_uni.num_regs);
    jw.field("shared_bytes", attr_uni.shared_bytes);
    jw.field("local_bytes", attr_uni.local_bytes);
    jw.field("occupancy_max_blocks_per_cu", occ_uni);
    jw.end_object();
    jw.end_array();

    jw.key("loaded_latency_rows");
    jw.begin_array();
    for (std::size_t ci = 0; ci < conds.size(); ++ci) {
        const auto& sp = specs[conds[ci].ws_idx];
        const auto& th = throttles[conds[ci].throttle_idx];
        const auto& a = accs[ci];

        auto ns_st = gpu_probe::compute_sample_stats(a.latency_ns);
        auto cyc_st = gpu_probe::compute_sample_stats(a.cycles_per_load);
        auto bw_st = gpu_probe::compute_sample_stats(a.concurrent_bw_gbps);
        auto dev_st = gpu_probe::compute_sample_stats(a.kernel_device_us);

        double rel_iqr = (ns_st.median > 0.0) ? (ns_st.iqr / ns_st.median) : 0.0;
        double achieved_frac = (peak_hbm_bw_gbps > 0.0) ? (bw_st.median / peak_hbm_bw_gbps) : 0.0;

        jw.begin_object();
        jw.field("regime_label", sp.label);
        jw.field("working_set_bytes", sp.ws_bytes);
        jw.field("target_bw_fraction", th.target_fraction);
        jw.field("achieved_bw_fraction", achieved_frac);
        jw.field("concurrent_hbm_bandwidth_gbps", bw_st.median);
        jw.field("concurrent_hbm_bandwidth_iqr_gbps", bw_st.iqr);
        jw.field("dependent_load_latency_ns", ns_st.median);
        jw.field("dependent_load_latency_iqr_ns", ns_st.iqr);
        jw.field("dependent_load_latency_cycles", cyc_st.median);
        jw.field("bg_ctas", th.n_bg_ctas);
        jw.field("bg_delay_iters", th.delay_iters);
        jw.field("timed_steps", sp.timed_steps);
        jw.field("rel_iqr", rel_iqr);
        jw.field("unstable_cell", rel_iqr > 0.15);
        jw.field("block_median_latency_ns", a.block_median_ns);
        jw.field("latency_ns_samples", a.latency_ns);
        jw.field("concurrent_bw_gbps_samples", a.concurrent_bw_gbps);
        jw.field("T_device_samples_us", a.kernel_device_us);
        jw.key("T_device_us");
        gpu_probe::write_sample_stats_json(jw, dev_st);
        jw.end_object();
    }
    jw.end_array();

    jw.end_object();
    gpu_probe::emit_json_output(opts, jw.str());

    gpu_probe::free(d_chase_all);
    gpu_probe::free(d_cycles);
    gpu_probe::free(d_end_idx);
    gpu_probe::free(d_bg_bytes);
    gpu_probe::free(d_ctrl);
    gpu_probe::free(d_bg1);
    gpu_probe::free(d_bg0);

    return (all_correct && sentinel_ok) ? 0 : 1;
}
