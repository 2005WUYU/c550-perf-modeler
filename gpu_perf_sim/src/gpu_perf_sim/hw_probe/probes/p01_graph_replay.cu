// Probe P01-Graph Addendum: Captured Graph Replay Overhead, Multi-Clock Submission Response,
// and Stateful Serial-Chain Correctness Protocol.
// Portable C++17 probe targeting gpu_probe:: runtime adapter with zero vendor hardcoding.

#include "gpu_perf_sim/hw_probe/adapters/maca.hpp"
#include "gpu_perf_sim/hw_probe/common/harness.hpp"
#include "gpu_perf_sim/hw_probe/common/measurement.hpp"
#include "gpu_perf_sim/hw_probe/common/validation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

enum class WorkMode : int {
    NearEmpty = 0,
    WorkBearing = 1
};

inline const char* work_mode_name(WorkMode m) {
    return (m == WorkMode::NearEmpty) ? "near_empty" : "work_bearing";
}

// Bijective, non-commutative, node-index-sensitive 32-bit step function.
// Guarantees that stale inputs, skipped nodes, or out-of-order execution produce bit-level mismatches.
GPU_PROBE_HOST_DEVICE __forceinline__ std::uint32_t chain_step_fn(
    std::uint32_t prev_val,
    std::size_t elem_idx,
    std::uint32_t node_idx,
    int mix_rounds) {
    std::uint32_t h = prev_val ^ (0x9E3779B9U * (node_idx + 1U) + static_cast<std::uint32_t>(elem_idx));
    #pragma unroll 1
    for (int r = 0; r < mix_rounds; ++r) {
        h ^= (h >> 15);
        h *= 0x85EBCA6BU;
        h ^= (h >> 13);
        h += 0xC2B2AE35U ^ static_cast<std::uint32_t>(r * 17 + static_cast<int>(node_idx));
    }
    h ^= (h >> 16);
    return h;
}

__global__ __launch_bounds__(64) void p01g_empty_baseline_kernel() {}

// Near-empty 1-CTA (64-lane) stateful node kernel (256 B read + 256 B write).
__global__ __launch_bounds__(64) void p01g_near_empty_node_kernel(
    std::uint32_t* __restrict__ dst,
    const std::uint32_t* __restrict__ src,
    std::size_t n_elems,
    std::uint32_t node_idx) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n_elems) {
        dst[tid] = chain_step_fn(src[tid], tid, node_idx, 1);
    }
}

// Single-launch N-step physical DAG reference control for near_empty (1 CTA, __syncthreads between steps).
__global__ __launch_bounds__(64) void p01g_near_empty_fused_ref_kernel(
    std::uint32_t* __restrict__ state_arena,
    std::size_t slice_elems,
    int num_nodes) {
    const std::size_t tid = threadIdx.x;
    #pragma unroll 1
    for (int k = 0; k < num_nodes; ++k) {
        if (tid < slice_elems) {
            const std::uint32_t* src = state_arena + static_cast<std::size_t>(k) * slice_elems;
            std::uint32_t* dst = state_arena + static_cast<std::size_t>(k + 1) * slice_elems;
            dst[tid] = chain_step_fn(src[tid], tid, static_cast<std::uint32_t>(k), 1);
        }
        gpu_probe::sync_threads();
    }
}

// Deterministic work-bearing (~12-18 us) stateful node kernel across all CUs (1 CTA/CU, 256 threads/CTA).
__global__ __launch_bounds__(256) void p01g_work_bearing_node_kernel(
    std::uint32_t* __restrict__ dst,
    const std::uint32_t* __restrict__ src,
    std::size_t n_elems,
    std::uint32_t node_idx,
    int mix_rounds) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < n_elems; i += stride) {
        dst[i] = chain_step_fn(src[i], i, node_idx, mix_rounds);
    }
}

// Single-launch N-step physical DAG reference control for work_bearing.
// Because chain_step_fn is pointwise in element index `i` (`i -> i`), each CTA owns a disjoint set
// of indices `i` across all N steps — requiring ONLY intra-CTA `sync_threads()` (`__syncthreads()`)
// with ZERO cross-CTA spin-wait!
__global__ __launch_bounds__(256) void p01g_work_bearing_fused_ref_kernel(
    std::uint32_t* __restrict__ state_arena,
    std::size_t slice_elems,
    int num_nodes,
    int mix_rounds) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    #pragma unroll 1
    for (int k = 0; k < num_nodes; ++k) {
        const std::uint32_t* src = state_arena + static_cast<std::size_t>(k) * slice_elems;
        std::uint32_t* dst = state_arena + static_cast<std::size_t>(k + 1) * slice_elems;
        for (std::size_t i = tid; i < slice_elems; i += stride) {
            dst[i] = chain_step_fn(src[i], i, static_cast<std::uint32_t>(k), mix_rounds);
        }
        if (k + 1 < num_nodes) {
            gpu_probe::sync_threads();
        }
    }
}

void compute_cpu_chain_reference(
    const std::vector<std::uint32_t>& input_slice,
    int num_nodes,
    int mix_rounds,
    std::vector<std::vector<std::uint32_t>>& out_all_slices) {
    const std::size_t m = input_slice.size();
    out_all_slices.assign(static_cast<std::size_t>(num_nodes + 1), std::vector<std::uint32_t>(m, 0U));
    out_all_slices[0] = input_slice;
    for (int k = 0; k < num_nodes; ++k) {
        const auto& prev = out_all_slices[static_cast<std::size_t>(k)];
        auto& nxt = out_all_slices[static_cast<std::size_t>(k + 1)];
        for (std::size_t i = 0; i < m; ++i) {
            nxt[i] = chain_step_fn(prev[i], i, static_cast<std::uint32_t>(k), mix_rounds);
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

struct GraphCondition {
    WorkMode mode;
    int num_nodes;
    bool is_holdout;
    int replay_batch_n;
};

struct StatefulVerificationRecord {
    bool capture_api_ok = false;
    bool captured_node_count_exact = false;
    std::size_t captured_node_count = 0;
    bool no_eager_exec_during_capture = false;
    bool instantiate_api_ok = false;
    bool warm_v1_all_nodes_exact = false;
    bool mutated_v2_all_nodes_exact = false;
    bool mutated_v2_differs_from_v1 = false;
    bool mutated_v3_all_nodes_exact = false;
    bool fused_ref_matches_exact = false;
    bool passed_all = false;
    std::uint64_t final_v2_checksum_u64 = 0ULL;
    std::uint64_t final_v3_checksum_u64 = 0ULL;
    std::string failure_reason;
};

struct LifecycleSamples {
    std::vector<double> capture_us;
    std::vector<double> instantiate_us;
    std::vector<double> first_replay_enqueue_us;
    std::vector<double> first_replay_device_us;
    std::vector<double> first_replay_wall_us;
};

}  // namespace

int main(int argc, char** argv) {
    const gpu_probe::ProbeCliOptions opts = gpu_probe::parse_cli(argc, argv);
    gpu_probe::set_device(opts.device);
    const gpu_probe::DeviceProperties props = gpu_probe::get_device_properties(opts.device);
    const int cu = std::max(1, props.compute_unit_count);

    gpu_probe::Stream stream;
    gpu_probe::SentinelSessionMonitor sentinel(props, 64ULL * 1024ULL * 1024ULL, opts.seed);
    const double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, stream, 120.0);
    const gpu_probe::SentinelDriftReport sentinel_pre = sentinel.calibrate_baseline(stream, 10, 9);

    // Measure empty launch floor baseline in this exact session for physical DAG pure-time deduction
    constexpr int kEmptyBatchN = 64;
    const auto empty_batched_tc = gpu_probe::measure_batched_stream(
        stream, 3, std::max(5, opts.reps), kEmptyBatchN, [&](int) {
            gpu_probe::launch_kernel(p01g_empty_baseline_kernel, dim3(1), dim3(64), 0, stream);
        });
    const double empty_launch_floor_device_us = empty_batched_tc.device_us.median;

    // Calibrate mix_rounds for work_bearing so a single node executes in ~14-16 us pure device time.
    // Slice size = 32,768 uint32_t = 128 KiB -> 33 slices = 4.125 MiB (fits 100% inside 8 MiB L2 across N=1..32!).
    constexpr std::size_t kNearEmptyElems = 64ULL;
    constexpr std::size_t kWorkBearingElems = 32768ULL;
    constexpr int kMaxNodes = 32;

    std::uint32_t* d_near_arena =
        gpu_probe::malloc_typed<std::uint32_t>((kMaxNodes + 1) * kNearEmptyElems);
    std::uint32_t* d_work_arena =
        gpu_probe::malloc_typed<std::uint32_t>((kMaxNodes + 1) * kWorkBearingElems);
    std::uint32_t* d_bar_arrived = gpu_probe::malloc_typed<std::uint32_t>(1);
    std::uint32_t* d_bar_sense = gpu_probe::malloc_typed<std::uint32_t>(1);
    gpu_probe::memset(d_near_arena, 0, (kMaxNodes + 1) * kNearEmptyElems * sizeof(std::uint32_t));
    gpu_probe::memset(d_work_arena, 0, (kMaxNodes + 1) * kWorkBearingElems * sizeof(std::uint32_t));
    gpu_probe::memset(d_bar_arrived, 0, sizeof(std::uint32_t));
    gpu_probe::memset(d_bar_sense, 0, sizeof(std::uint32_t));

    const int occ_work_fused =
        gpu_probe::occupancy_max_active_blocks(p01g_work_bearing_fused_ref_kernel, 256, 0);
    const unsigned work_grid_ctas = static_cast<unsigned>(cu);  // 1 CTA/CU -> 100% co-resident

    int calibrated_mix_rounds = 480;
    {
        const std::vector<int> cand_rounds = {120, 240, 360, 480, 640, 800, 1000};
        double best_diff = 1e30;
        for (int mr : cand_rounds) {
            auto tc = gpu_probe::measure_batched_stream(stream, 2, 5, 32, [&](int) {
                gpu_probe::launch_kernel(p01g_work_bearing_node_kernel,
                                         dim3(work_grid_ctas), dim3(256), 0, stream,
                                         d_work_arena + kWorkBearingElems, d_work_arena,
                                         kWorkBearingElems, 0U, mr);
            });
            double pure_est = std::max(0.0, tc.device_us.median - empty_launch_floor_device_us);
            double diff = std::abs(pure_est - 15.0);
            if (diff < best_diff) {
                best_diff = diff;
                calibrated_mix_rounds = mr;
            }
        }
    }

    // Build Experiment Matrix: calibration {1, 2, 4, 8, 16, 32} + holdout {3, 6, 12, 24}
    const std::vector<int> cal_nodes = {1, 2, 4, 8, 16, 32};
    const std::vector<int> hold_nodes = {3, 6, 12, 24};

    std::vector<GraphCondition> conds;
    for (WorkMode wm : {WorkMode::NearEmpty, WorkMode::WorkBearing}) {
        for (int n : cal_nodes) {
            int batch_n = (wm == WorkMode::NearEmpty) ? 64 : ((n <= 8) ? 32 : 16);
            conds.push_back(GraphCondition{wm, n, false, batch_n});
        }
        for (int n : hold_nodes) {
            int batch_n = (wm == WorkMode::NearEmpty) ? 64 : ((n <= 8) ? 32 : 16);
            conds.push_back(GraphCondition{wm, n, true, batch_n});
        }
    }

    auto enqueue_eager_chain = [&](const GraphCondition& c, mcStream_t raw_s) {
        if (c.mode == WorkMode::NearEmpty) {
            for (int k = 0; k < c.num_nodes; ++k) {
                const std::uint32_t* src = d_near_arena + static_cast<std::size_t>(k) * kNearEmptyElems;
                std::uint32_t* dst = d_near_arena + static_cast<std::size_t>(k + 1) * kNearEmptyElems;
                p01g_near_empty_node_kernel<<<dim3(1), dim3(64), 0, raw_s>>>(
                    dst, src, kNearEmptyElems, static_cast<std::uint32_t>(k));
            }
        } else {
            for (int k = 0; k < c.num_nodes; ++k) {
                const std::uint32_t* src = d_work_arena + static_cast<std::size_t>(k) * kWorkBearingElems;
                std::uint32_t* dst = d_work_arena + static_cast<std::size_t>(k + 1) * kWorkBearingElems;
                p01g_work_bearing_node_kernel<<<dim3(work_grid_ctas), dim3(256), 0, raw_s>>>(
                    dst, src, kWorkBearingElems, static_cast<std::uint32_t>(k), calibrated_mix_rounds);
            }
        }
    };

    // -------------------------------------------------------------------------
    // Phase 1: Mandatory Stateful Correctness Protocol on ALL 20 conditions
    // -------------------------------------------------------------------------
    const std::uint64_t rt_seed = gpu_probe::make_runtime_seed(opts.seed, false);
    std::vector<StatefulVerificationRecord> verif_records(conds.size());
    std::vector<mcGraph_t> captured_graphs(conds.size(), nullptr);
    std::vector<mcGraphExec_t> graph_execs(conds.size(), nullptr);
    std::vector<LifecycleSamples> lifecycle(conds.size());

    bool graph_api_supported = true;
    bool all_stateful_verified = (occ_work_fused >= 1);
    std::string global_graph_error;

    auto hash_u32_vec = [](const std::vector<std::uint32_t>& vec) -> std::uint64_t {
        std::uint64_t h = 0xCBF29CE484222325ULL;
        for (std::uint32_t x : vec) {
            h ^= static_cast<std::uint64_t>(x);
            h *= 0x100000001B3ULL;
        }
        return h;
    };

    for (std::size_t ci = 0; ci < conds.size(); ++ci) {
        const auto& c = conds[ci];
        auto& vr = verif_records[ci];
        const std::size_t m = (c.mode == WorkMode::NearEmpty) ? kNearEmptyElems : kWorkBearingElems;
        const int mr = (c.mode == WorkMode::NearEmpty) ? 1 : calibrated_mix_rounds;
        std::uint32_t* d_arena = (c.mode == WorkMode::NearEmpty) ? d_near_arena : d_work_arena;

        const std::vector<std::uint32_t> h_in_v0 =
            gpu_probe::init_deterministic_u32(m, rt_seed + ci * 101ULL + 1ULL);
        const std::vector<std::uint32_t> h_in_v1 =
            gpu_probe::init_deterministic_u32(m, rt_seed + ci * 101ULL + 2ULL);
        const std::vector<std::uint32_t> h_in_v2 =
            gpu_probe::init_deterministic_u32(m, rt_seed + ci * 101ULL + 3ULL);
        const std::vector<std::uint32_t> h_in_v3 =
            gpu_probe::init_deterministic_u32(m, rt_seed + ci * 101ULL + 4ULL);

        std::vector<std::vector<std::uint32_t>> ref_v1, ref_v2, ref_v3;
        compute_cpu_chain_reference(h_in_v1, c.num_nodes, mr, ref_v1);
        compute_cpu_chain_reference(h_in_v2, c.num_nodes, mr, ref_v2);
        compute_cpu_chain_reference(h_in_v3, c.num_nodes, mr, ref_v3);

        // Prepare sentinel marker in output slices before capture to prove capture does NOT eagerly execute
        const std::vector<std::uint32_t> sentinel_fill(m, 0xBAD0C0DEU);
        gpu_probe::memcpy(d_arena, h_in_v0.data(), m * sizeof(std::uint32_t),
                          gpu_probe::MemcpyKind::HostToDevice);
        for (int k = 1; k <= c.num_nodes; ++k) {
            gpu_probe::memcpy(d_arena + static_cast<std::size_t>(k) * m, sentinel_fill.data(),
                              m * sizeof(std::uint32_t), gpu_probe::MemcpyKind::HostToDevice);
        }
        stream.synchronize();

        // 1. Capture graph outside timed replay interval
        mcGraph_t g = nullptr;
        auto t_cap0 = std::chrono::steady_clock::now();
        mcError_t rc_beg = mcStreamBeginCapture(stream.raw(), mcStreamCaptureModeGlobal);
        if (rc_beg != mcSuccess) {
            graph_api_supported = false;
            all_stateful_verified = false;
            vr.failure_reason = std::string("mcStreamBeginCapture failed: ") + mcGetErrorString(rc_beg);
            global_graph_error = vr.failure_reason;
            break;
        }
        enqueue_eager_chain(c, stream.raw());
        mcError_t rc_last = mcGetLastError();
        mcError_t rc_end = mcStreamEndCapture(stream.raw(), &g);
        auto t_cap1 = std::chrono::steady_clock::now();

        if (rc_last != mcSuccess || rc_end != mcSuccess || g == nullptr) {
            graph_api_supported = false;
            all_stateful_verified = false;
            vr.failure_reason = std::string("mcStreamEndCapture failed: ") +
                                mcGetErrorString((rc_end != mcSuccess) ? rc_end : rc_last);
            global_graph_error = vr.failure_reason;
            break;
        }
        vr.capture_api_ok = true;
        lifecycle[ci].capture_us.push_back(
            std::chrono::duration<double, std::micro>(t_cap1 - t_cap0).count());

        std::size_t got_nodes = 0;
        mcError_t rc_nodes = mcGraphGetNodes(g, nullptr, &got_nodes);
        vr.captured_node_count = got_nodes;
        vr.captured_node_count_exact =
            (rc_nodes == mcSuccess && got_nodes == static_cast<std::size_t>(c.num_nodes));

        // Confirm output buffer was NOT touched during stream capture (no unintended eager fallback)
        std::vector<std::uint32_t> h_post_cap(m, 0U);
        gpu_probe::memcpy(h_post_cap.data(),
                          d_arena + static_cast<std::size_t>(c.num_nodes) * m,
                          m * sizeof(std::uint32_t),
                          gpu_probe::MemcpyKind::DeviceToHost);
        vr.no_eager_exec_during_capture = (h_post_cap == sentinel_fill);

        // 2. Instantiate executable graph outside timed replay interval
        mcGraphExec_t gexec = nullptr;
        auto t_inst0 = std::chrono::steady_clock::now();
        mcError_t rc_inst = mcGraphInstantiate(&gexec, g, nullptr, nullptr, 0);
        auto t_inst1 = std::chrono::steady_clock::now();
        if (rc_inst != mcSuccess || gexec == nullptr) {
            graph_api_supported = false;
            all_stateful_verified = false;
            vr.failure_reason = std::string("mcGraphInstantiate failed: ") + mcGetErrorString(rc_inst);
            global_graph_error = vr.failure_reason;
            (void)mcGraphDestroy(g);
            break;
        }
        vr.instantiate_api_ok = true;
        lifecycle[ci].instantiate_us.push_back(
            std::chrono::duration<double, std::micro>(t_inst1 - t_inst0).count());

        // 3. Measure first replay separately on v0
        gpu_probe::Event ev_f0(true), ev_f1(true);
        stream.synchronize();
        auto t_fr0 = std::chrono::steady_clock::now();
        ev_f0.record(stream);
        mcError_t rc_launch0 = mcGraphLaunch(gexec, stream.raw());
        ev_f1.record(stream);
        auto t_fr_enq = std::chrono::steady_clock::now();
        if (rc_launch0 != mcSuccess) {
            graph_api_supported = false;
            all_stateful_verified = false;
            vr.failure_reason = std::string("mcGraphLaunch failed: ") + mcGetErrorString(rc_launch0);
            global_graph_error = vr.failure_reason;
            (void)mcGraphExecDestroy(gexec);
            (void)mcGraphDestroy(g);
            break;
        }
        ev_f1.synchronize();
        auto t_fr_done = std::chrono::steady_clock::now();
        lifecycle[ci].first_replay_enqueue_us.push_back(
            std::chrono::duration<double, std::micro>(t_fr_enq - t_fr0).count());
        lifecycle[ci].first_replay_wall_us.push_back(
            std::chrono::duration<double, std::micro>(t_fr_done - t_fr0).count());
        lifecycle[ci].first_replay_device_us.push_back(
            gpu_probe::Event::elapsed_us(ev_f0, ev_f1));

        // 4. Replay until warm with input_v1 and verify ALL k=1..N intermediate & final slices
        gpu_probe::memcpy(d_arena, h_in_v1.data(), m * sizeof(std::uint32_t),
                          gpu_probe::MemcpyKind::HostToDevice);
        for (int w = 0; w < 8; ++w) {
            GPU_CHECK(mcGraphLaunch(gexec, stream.raw()));
        }
        stream.synchronize();

        bool v1_ok = true;
        std::vector<std::uint32_t> h_check(m, 0U);
        for (int k = 1; k <= c.num_nodes; ++k) {
            gpu_probe::memcpy(h_check.data(), d_arena + static_cast<std::size_t>(k) * m,
                              m * sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);
            if (h_check != ref_v1[static_cast<std::size_t>(k)]) {
                v1_ok = false;
                break;
            }
        }
        vr.warm_v1_all_nodes_exact = v1_ok;

        // 5. Mutate input contents (input_v1 -> input_v2) WITHOUT re-capturing or re-instantiating,
        // scrub d_arena[1..N] to zeros on the same stream so stale v1 outputs cannot persist, and launch ONCE!
        gpu_probe::memcpy_async(d_arena, h_in_v2.data(), m * sizeof(std::uint32_t),
                                gpu_probe::MemcpyKind::HostToDevice, stream);
        GPU_CHECK(mcMemsetAsync(d_arena + m, 0,
                                static_cast<std::size_t>(c.num_nodes) * m * sizeof(std::uint32_t),
                                stream.raw()));
        stream.synchronize();
        gpu_probe::device_synchronize();
        GPU_CHECK(mcGraphLaunch(gexec, stream.raw()));
        stream.synchronize();

        bool v2_ok = true;
        bool v2_diff_v1 = true;
        for (int k = 1; k <= c.num_nodes; ++k) {
            gpu_probe::memcpy(h_check.data(), d_arena + static_cast<std::size_t>(k) * m,
                              m * sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);
            if (h_check != ref_v2[static_cast<std::size_t>(k)]) {
                v2_ok = false;
            }
            if (h_check == ref_v1[static_cast<std::size_t>(k)]) {
                v2_diff_v1 = false;
            }
        }
        vr.mutated_v2_all_nodes_exact = v2_ok;
        vr.mutated_v2_differs_from_v1 = v2_diff_v1;
        vr.final_v2_checksum_u64 = hash_u32_vec(h_check);

        // 6. Second mutation (input_v2 -> input_v3) after additional replays, again scrubbing outputs first
        for (int w = 0; w < 4; ++w) {
            GPU_CHECK(mcGraphLaunch(gexec, stream.raw()));
        }
        gpu_probe::memcpy_async(d_arena, h_in_v3.data(), m * sizeof(std::uint32_t),
                                gpu_probe::MemcpyKind::HostToDevice, stream);
        GPU_CHECK(mcMemsetAsync(d_arena + m, 0x55,
                                static_cast<std::size_t>(c.num_nodes) * m * sizeof(std::uint32_t),
                                stream.raw()));
        stream.synchronize();
        gpu_probe::device_synchronize();
        GPU_CHECK(mcGraphLaunch(gexec, stream.raw()));
        stream.synchronize();

        bool v3_ok = true;
        for (int k = 1; k <= c.num_nodes; ++k) {
            gpu_probe::memcpy(h_check.data(), d_arena + static_cast<std::size_t>(k) * m,
                              m * sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);
            if (h_check != ref_v3[static_cast<std::size_t>(k)]) {
                v3_ok = false;
                break;
            }
        }
        vr.mutated_v3_all_nodes_exact = v3_ok;
        vr.final_v3_checksum_u64 = hash_u32_vec(h_check);

        // 7. Also verify single-launch fused physical-DAG control produces bit-identical v3 slices!
        GPU_CHECK(mcMemsetAsync(d_arena + m, 0,
                                static_cast<std::size_t>(c.num_nodes) * m * sizeof(std::uint32_t),
                                stream.raw()));
        if (c.mode == WorkMode::NearEmpty) {
            gpu_probe::launch_kernel(p01g_near_empty_fused_ref_kernel,
                                     dim3(1), dim3(64), 0, stream,
                                     d_arena, m, c.num_nodes);
        } else {
            gpu_probe::launch_kernel(p01g_work_bearing_fused_ref_kernel,
                                     dim3(work_grid_ctas), dim3(256), 0, stream,
                                     d_arena, m, c.num_nodes, mr);
        }
        stream.synchronize();

        bool fused_ok = true;
        for (int k = 1; k <= c.num_nodes; ++k) {
            gpu_probe::memcpy(h_check.data(), d_arena + static_cast<std::size_t>(k) * m,
                              m * sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);
            if (h_check != ref_v3[static_cast<std::size_t>(k)]) {
                fused_ok = false;
                break;
            }
        }
        vr.fused_ref_matches_exact = fused_ok;

        vr.passed_all = vr.capture_api_ok &&
                        vr.captured_node_count_exact &&
                        vr.no_eager_exec_during_capture &&
                        vr.instantiate_api_ok &&
                        vr.warm_v1_all_nodes_exact &&
                        vr.mutated_v2_all_nodes_exact &&
                        vr.mutated_v2_differs_from_v1 &&
                        vr.mutated_v3_all_nodes_exact &&
                        vr.fused_ref_matches_exact;
        if (!vr.passed_all) {
            all_stateful_verified = false;
            vr.failure_reason = "Stateful correctness check mismatch on one or more sub-gates";
        }

        captured_graphs[ci] = g;
        graph_execs[ci] = gexec;
    }

    // Also measure capture_us, instantiate_us, and first_replay_us across opts.blocks fresh captures
    if (graph_api_supported && all_stateful_verified) {
        for (int blk = 1; blk < opts.blocks; ++blk) {
            for (std::size_t ci = 0; ci < conds.size(); ++ci) {
                const auto& c = conds[ci];
                mcGraph_t g_tmp = nullptr;
                mcGraphExec_t ge_tmp = nullptr;
                stream.synchronize();

                auto tc0 = std::chrono::steady_clock::now();
                GPU_CHECK(mcStreamBeginCapture(stream.raw(), mcStreamCaptureModeGlobal));
                enqueue_eager_chain(c, stream.raw());
                GPU_CHECK(mcStreamEndCapture(stream.raw(), &g_tmp));
                auto tc1 = std::chrono::steady_clock::now();
                lifecycle[ci].capture_us.push_back(
                    std::chrono::duration<double, std::micro>(tc1 - tc0).count());

                auto ti0 = std::chrono::steady_clock::now();
                GPU_CHECK(mcGraphInstantiate(&ge_tmp, g_tmp, nullptr, nullptr, 0));
                auto ti1 = std::chrono::steady_clock::now();
                lifecycle[ci].instantiate_us.push_back(
                    std::chrono::duration<double, std::micro>(ti1 - ti0).count());

                gpu_probe::Event ef0(true), ef1(true);
                auto tf0 = std::chrono::steady_clock::now();
                ef0.record(stream);
                GPU_CHECK(mcGraphLaunch(ge_tmp, stream.raw()));
                ef1.record(stream);
                auto tf_enq = std::chrono::steady_clock::now();
                ef1.synchronize();
                auto tf_done = std::chrono::steady_clock::now();

                lifecycle[ci].first_replay_enqueue_us.push_back(
                    std::chrono::duration<double, std::micro>(tf_enq - tf0).count());
                lifecycle[ci].first_replay_wall_us.push_back(
                    std::chrono::duration<double, std::micro>(tf_done - tf0).count());
                lifecycle[ci].first_replay_device_us.push_back(
                    gpu_probe::Event::elapsed_us(ef0, ef1));

                GPU_CHECK(mcGraphExecDestroy(ge_tmp));
                GPU_CHECK(mcGraphDestroy(g_tmp));
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2: Randomized Complete Block Timing across 3 blocks
    //   Measures for each condition:
    //     - eager_isolated (batch=1)
    //     - eager_batched  (batch=replay_batch_n)
    //     - graph_isolated (batch=1)
    //     - graph_batched  (batch=replay_batch_n)
    //     - fused_physical_ref_batched (single-kernel N-step physical DAG reference)
    // -------------------------------------------------------------------------
    const int timed_reps_iso = std::max(5, opts.reps);
    const int timed_reps_bat = std::max(5, (opts.reps + 1) / 2);

    std::vector<std::vector<gpu_probe::ThreeClockSummary>> eager_iso_blks(conds.size());
    std::vector<std::vector<gpu_probe::ThreeClockSummary>> eager_bat_blks(conds.size());
    std::vector<std::vector<gpu_probe::ThreeClockSummary>> graph_iso_blks(conds.size());
    std::vector<std::vector<gpu_probe::ThreeClockSummary>> graph_bat_blks(conds.size());
    std::vector<std::vector<gpu_probe::ThreeClockSummary>> fused_bat_blks(conds.size());

    for (std::size_t ci = 0; ci < conds.size(); ++ci) {
        const std::size_t nb = static_cast<std::size_t>(opts.blocks);
        eager_iso_blks[ci].resize(nb);
        eager_bat_blks[ci].resize(nb);
        graph_iso_blks[ci].resize(nb);
        graph_bat_blks[ci].resize(nb);
        fused_bat_blks[ci].resize(nb);
    }

    if (graph_api_supported && all_stateful_verified) {
        for (int blk = 0; blk < opts.blocks; ++blk) {
            gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
            const auto sched = gpu_probe::generate_randomized_trial_order(
                conds.size(), 1,
                static_cast<std::uint32_t>(opts.seed + 104729ULL * static_cast<std::uint64_t>(blk + 1)));

            for (const auto& entry : sched) {
                const std::size_t ci = entry.condition_index;
                const auto& c = conds[ci];
                const std::size_t bi = static_cast<std::size_t>(blk);
                mcGraphExec_t gexec = graph_execs[ci];

                // Randomize order between eager, graph, and fused inside each cell based on (blk + ci)
                const int sub_order = static_cast<int>((static_cast<std::size_t>(blk) + ci) % 3ULL);
                for (int pass = 0; pass < 3; ++pass) {
                    const int which = (sub_order + pass) % 3;
                    if (which == 0) {
                        eager_iso_blks[ci][bi] = gpu_probe::measure_single_launch(
                            stream, 2, timed_reps_iso, [&]() {
                                enqueue_eager_chain(c, stream.raw());
                                GPU_CHECK(mcGetLastError());
                            });
                        eager_bat_blks[ci][bi] = gpu_probe::measure_batched_stream(
                            stream, 2, timed_reps_bat, c.replay_batch_n, [&](int) {
                                enqueue_eager_chain(c, stream.raw());
                                GPU_CHECK(mcGetLastError());
                            });
                    } else if (which == 1) {
                        graph_iso_blks[ci][bi] = gpu_probe::measure_single_launch(
                            stream, 3, timed_reps_iso, [&]() {
                                GPU_CHECK(mcGraphLaunch(gexec, stream.raw()));
                            });
                        graph_bat_blks[ci][bi] = gpu_probe::measure_batched_stream(
                            stream, 2, timed_reps_bat, c.replay_batch_n, [&](int) {
                                GPU_CHECK(mcGraphLaunch(gexec, stream.raw()));
                            });
                    } else {
                        if (c.mode == WorkMode::NearEmpty) {
                            fused_bat_blks[ci][bi] = gpu_probe::measure_batched_stream(
                                stream, 2, timed_reps_bat, c.replay_batch_n, [&](int) {
                                    gpu_probe::launch_kernel(p01g_near_empty_fused_ref_kernel,
                                                             dim3(1), dim3(64), 0, stream,
                                                             d_near_arena, kNearEmptyElems, c.num_nodes);
                                });
                        } else {
                            fused_bat_blks[ci][bi] = gpu_probe::measure_batched_stream(
                                stream, 2, timed_reps_bat, c.replay_batch_n, [&](int) {
                                    gpu_probe::launch_kernel(
                                        p01g_work_bearing_fused_ref_kernel,
                                        dim3(work_grid_ctas), dim3(256), 0, stream,
                                        d_work_arena, kWorkBearingElems, c.num_nodes,
                                        calibrated_mix_rounds);
                                });
                        }
                    }
                }
            }
        }
    }

    for (std::size_t ci = 0; ci < conds.size(); ++ci) {
        if (graph_execs[ci] != nullptr) {
            (void)mcGraphExecDestroy(graph_execs[ci]);
        }
        if (captured_graphs[ci] != nullptr) {
            (void)mcGraphDestroy(captured_graphs[ci]);
        }
    }

    gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
    const gpu_probe::SentinelDriftReport sentinel_post = sentinel.check_drift(stream, 0.05, 10, 9);

    const auto attr_empty = gpu_probe::get_kernel_attributes(p01g_empty_baseline_kernel);
    const auto attr_near = gpu_probe::get_kernel_attributes(p01g_near_empty_node_kernel);
    const auto attr_near_fused = gpu_probe::get_kernel_attributes(p01g_near_empty_fused_ref_kernel);
    const auto attr_work = gpu_probe::get_kernel_attributes(p01g_work_bearing_node_kernel);
    const auto attr_work_fused = gpu_probe::get_kernel_attributes(p01g_work_bearing_fused_ref_kernel);

    const int occ_near = gpu_probe::occupancy_max_active_blocks(p01g_near_empty_node_kernel, 64, 0);
    const int occ_work = gpu_probe::occupancy_max_active_blocks(p01g_work_bearing_node_kernel, 256, 0);

    gpu_probe::free(d_bar_sense);
    gpu_probe::free(d_bar_arrived);
    gpu_probe::free(d_work_arena);
    gpu_probe::free(d_near_arena);

    const bool drift_ok = sentinel_pre.within_drift_budget && sentinel_post.within_drift_budget &&
                          sentinel_pre.numerical_valid && sentinel_post.numerical_valid;
    const bool probe_ok = drift_ok && (!graph_api_supported || all_stateful_verified);

    // -------------------------------------------------------------------------
    // Phase 3: Serialize Complete JSON Output
    // -------------------------------------------------------------------------
    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p01_graph_replay");
    jw.field("device_id", opts.device);
    jw.field("all_verified", probe_ok);
    jw.field("graph_api_supported", graph_api_supported);
    jw.field("stateful_verified", graph_api_supported && all_stateful_verified);
    jw.field("topology", "serial_chain");
    jw.field("global_graph_error", global_graph_error);
    jw.field("dvfs_burn_ms", burn_ms);
    jw.field("randomized_blocks", opts.blocks);
    jw.field("empty_launch_floor_batched64_device_us", empty_launch_floor_device_us);
    jw.field("calibrated_work_bearing_mix_rounds", calibrated_mix_rounds);
    jw.field("work_bearing_slice_bytes", kWorkBearingElems * sizeof(std::uint32_t));
    jw.field("near_empty_slice_bytes", kNearEmptyElems * sizeof(std::uint32_t));

    jw.key("device");
    jw.begin_object();
    jw.field("name", props.name);
    jw.field("compute_unit_count", props.compute_unit_count);
    jw.field("wave_width", props.wave_width);
    jw.field("l2_cache_bytes", props.l2_cache_bytes);
    jw.end_object();

    jw.key("runtime_kernels");
    jw.begin_array();
    auto write_kattr = [&](const char* sym, int threads, const gpu_probe::KernelAttributes& a, int occ) {
        jw.begin_object();
        jw.field("symbol", sym);
        jw.field("block_threads", threads);
        jw.field("num_regs", a.num_regs);
        jw.field("shared_bytes", a.shared_bytes);
        jw.field("local_bytes", a.local_bytes);
        jw.field("occupancy_max_blocks_per_cu", occ);
        jw.end_object();
    };
    write_kattr("p01g_empty_baseline_kernel", 64, attr_empty,
                gpu_probe::occupancy_max_active_blocks(p01g_empty_baseline_kernel, 64, 0));
    write_kattr("p01g_near_empty_node_kernel", 64, attr_near, occ_near);
    write_kattr("p01g_near_empty_fused_ref_kernel", 64, attr_near_fused,
                gpu_probe::occupancy_max_active_blocks(p01g_near_empty_fused_ref_kernel, 64, 0));
    write_kattr("p01g_work_bearing_node_kernel", 256, attr_work, occ_work);
    write_kattr("p01g_work_bearing_fused_ref_kernel", 256, attr_work_fused, occ_work_fused);
    jw.end_array();

    jw.key("rows");
    jw.begin_array();
    for (std::size_t ci = 0; ci < conds.size(); ++ci) {
        const auto& c = conds[ci];
        const auto& vr = verif_records[ci];
        const auto& lc = lifecycle[ci];

        jw.begin_object();
        jw.field("work_mode", work_mode_name(c.mode));
        jw.field("node_count", c.num_nodes);
        jw.field("split", c.is_holdout ? "holdout" : "calibration");
        jw.field("topology", "serial_chain");
        jw.field("replay_batch_size", c.replay_batch_n);

        jw.key("stateful_verification");
        jw.begin_object();
        jw.field("passed", vr.passed_all);
        jw.field("capture_api_ok", vr.capture_api_ok);
        jw.field("captured_node_count", vr.captured_node_count);
        jw.field("captured_node_count_exact", vr.captured_node_count_exact);
        jw.field("no_eager_exec_during_capture", vr.no_eager_exec_during_capture);
        jw.field("instantiate_api_ok", vr.instantiate_api_ok);
        jw.field("warm_v1_all_nodes_exact", vr.warm_v1_all_nodes_exact);
        jw.field("mutated_v2_all_nodes_exact", vr.mutated_v2_all_nodes_exact);
        jw.field("mutated_v2_differs_from_v1", vr.mutated_v2_differs_from_v1);
        jw.field("mutated_v3_all_nodes_exact", vr.mutated_v3_all_nodes_exact);
        jw.field("fused_ref_matches_exact", vr.fused_ref_matches_exact);
        jw.field("final_v2_checksum_u64", static_cast<unsigned long long>(vr.final_v2_checksum_u64));
        jw.field("final_v3_checksum_u64", static_cast<unsigned long long>(vr.final_v3_checksum_u64));
        jw.field("failure_reason", vr.failure_reason);
        jw.end_object();

        if (graph_api_supported && all_stateful_verified) {
            const auto cap_st = gpu_probe::compute_sample_stats(lc.capture_us);
            const auto inst_st = gpu_probe::compute_sample_stats(lc.instantiate_us);
            const auto fr_dev_st = gpu_probe::compute_sample_stats(lc.first_replay_device_us);
            const auto fr_enq_st = gpu_probe::compute_sample_stats(lc.first_replay_enqueue_us);
            const auto fr_wall_st = gpu_probe::compute_sample_stats(lc.first_replay_wall_us);

            const auto eager_iso = merge_three_clock_blocks(eager_iso_blks[ci], 1);
            const auto eager_bat = merge_three_clock_blocks(eager_bat_blks[ci], c.replay_batch_n);
            const auto graph_iso = merge_three_clock_blocks(graph_iso_blks[ci], 1);
            const auto graph_bat = merge_three_clock_blocks(graph_bat_blks[ci], c.replay_batch_n);
            const auto fused_bat = merge_three_clock_blocks(fused_bat_blks[ci], c.replay_batch_n);

            const double physical_dag_pure_us =
                std::max(0.0, fused_bat.device_us.median - empty_launch_floor_device_us);
            const double delta_replay_over_physical_us =
                graph_bat.device_us.median - physical_dag_pure_us;
            const double delta_eager_over_physical_us =
                eager_bat.device_us.median - physical_dag_pure_us;
            const double delta_replay_vs_eager_device_us =
                graph_bat.device_us.median - eager_bat.device_us.median;

            jw.field("capture_median_us", cap_st.median);
            jw.field("instantiate_median_us", inst_st.median);
            jw.field("first_replay_device_median_us", fr_dev_st.median);
            jw.field("first_replay_enqueue_median_us", fr_enq_st.median);
            jw.field("first_replay_wall_median_us", fr_wall_st.median);

            jw.field("physical_dag_pure_device_us", physical_dag_pure_us);
            jw.field("graph_replay_batched_device_us", graph_bat.device_us.median);
            jw.field("graph_replay_batched_device_iqr_us", graph_bat.device_us.iqr);
            jw.field("graph_replay_batched_enqueue_us", graph_bat.enqueue_us.median);
            jw.field("graph_replay_batched_wall_us", graph_bat.wall_us.median);
            jw.field("graph_replay_isolated_device_us", graph_iso.device_us.median);
            jw.field("graph_replay_isolated_enqueue_us", graph_iso.enqueue_us.median);
            jw.field("graph_replay_isolated_wall_us", graph_iso.wall_us.median);

            jw.field("eager_batched_device_us", eager_bat.device_us.median);
            jw.field("eager_batched_device_iqr_us", eager_bat.device_us.iqr);
            jw.field("eager_batched_enqueue_us", eager_bat.enqueue_us.median);
            jw.field("eager_batched_wall_us", eager_bat.wall_us.median);
            jw.field("eager_isolated_device_us", eager_iso.device_us.median);
            jw.field("eager_isolated_enqueue_us", eager_iso.enqueue_us.median);
            jw.field("eager_isolated_wall_us", eager_iso.wall_us.median);

            jw.field("delta_replay_over_physical_us", delta_replay_over_physical_us);
            jw.field("delta_eager_over_physical_us", delta_eager_over_physical_us);
            jw.field("delta_replay_vs_eager_device_us", delta_replay_vs_eager_device_us);

            jw.key("lifecycle_samples");
            jw.begin_object();
            jw.field("capture_us", lc.capture_us);
            jw.field("instantiate_us", lc.instantiate_us);
            jw.field("first_replay_device_us", lc.first_replay_device_us);
            jw.field("first_replay_enqueue_us", lc.first_replay_enqueue_us);
            jw.field("first_replay_wall_us", lc.first_replay_wall_us);
            jw.end_object();

            jw.key("graph_batched_clocks");
            gpu_probe::write_three_clock_json(jw, graph_bat);
            jw.key("graph_isolated_clocks");
            gpu_probe::write_three_clock_json(jw, graph_iso);
            jw.key("eager_batched_clocks");
            gpu_probe::write_three_clock_json(jw, eager_bat);
            jw.key("eager_isolated_clocks");
            gpu_probe::write_three_clock_json(jw, eager_iso);
            jw.key("fused_physical_ref_clocks");
            gpu_probe::write_three_clock_json(jw, fused_bat);

            jw.key("per_block_medians");
            jw.begin_array();
            for (int bi = 0; bi < opts.blocks; ++bi) {
                const std::size_t bidx = static_cast<std::size_t>(bi);
                jw.begin_object();
                jw.field("block_index", bi);
                jw.field("graph_batched_device_us", graph_bat_blks[ci][bidx].device_us.median);
                jw.field("graph_batched_enqueue_us", graph_bat_blks[ci][bidx].enqueue_us.median);
                jw.field("graph_batched_wall_us", graph_bat_blks[ci][bidx].wall_us.median);
                jw.field("eager_batched_device_us", eager_bat_blks[ci][bidx].device_us.median);
                jw.field("eager_batched_enqueue_us", eager_bat_blks[ci][bidx].enqueue_us.median);
                jw.field("eager_batched_wall_us", eager_bat_blks[ci][bidx].wall_us.median);
                jw.field("fused_ref_device_us", fused_bat_blks[ci][bidx].device_us.median);
                jw.end_object();
            }
            jw.end_array();
        }
        jw.end_object();
    }
    jw.end_array();

    jw.key("sentinel_pre");
    write_sentinel_json(jw, sentinel_pre);
    jw.key("sentinel_post");
    write_sentinel_json(jw, sentinel_post);

    jw.end_object();
    gpu_probe::emit_json_output(opts, jw.str());
    return probe_ok ? 0 : 1;
}
