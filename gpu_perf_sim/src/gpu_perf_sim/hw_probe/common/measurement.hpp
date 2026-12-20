#pragma once
// Portable C++17 GPU timing, DVFS thermal stabilization, and session drift sentinel.
// Requires a gpu_probe:: runtime adapter header (e.g. adapters/maca.hpp) to be included prior.

#include "harness.hpp"
#include "validation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace gpu_probe {

struct ThreeClockSummary {
    std::vector<double> enqueue_samples_us;
    std::vector<double> device_samples_us;
    std::vector<double> wall_samples_us;
    SampleStats enqueue_us;
    SampleStats device_us;
    SampleStats wall_us;
    int batch_size = 1;
};

inline void write_three_clock_json(JsonWriter& jw, const ThreeClockSummary& tc) {
    jw.begin_object();
    jw.field("batch_size", tc.batch_size);
    jw.field("T_enqueue_samples_us", tc.enqueue_samples_us);
    jw.field("T_device_samples_us", tc.device_samples_us);
    jw.field("T_wall_samples_us", tc.wall_samples_us);
    jw.key("T_enqueue_us");
    write_sample_stats_json(jw, tc.enqueue_us);
    jw.key("T_device_us");
    write_sample_stats_json(jw, tc.device_us);
    jw.key("T_wall_us");
    write_sample_stats_json(jw, tc.wall_us);
    jw.end_object();
}

template <typename LaunchFn>
inline ThreeClockSummary measure_single_launch(const Stream& stream, int warmup_reps,
                                               int timed_reps, LaunchFn&& launch_fn) {
    if (timed_reps < 1) {
        throw std::invalid_argument("measure_single_launch requires timed_reps >= 1");
    }
    for (int i = 0; i < warmup_reps; ++i) {
        launch_fn();
    }
    stream.synchronize();

    Event start_ev(true);
    Event stop_ev(true);

    ThreeClockSummary out;
    out.batch_size = 1;
    out.enqueue_samples_us.reserve(static_cast<std::size_t>(timed_reps));
    out.device_samples_us.reserve(static_cast<std::size_t>(timed_reps));
    out.wall_samples_us.reserve(static_cast<std::size_t>(timed_reps));

    for (int i = 0; i < timed_reps; ++i) {
        stream.synchronize();
        auto t0 = std::chrono::steady_clock::now();
        start_ev.record(stream);
        launch_fn();
        stop_ev.record(stream);
        auto t_enq = std::chrono::steady_clock::now();
        stop_ev.synchronize();
        auto t_done = std::chrono::steady_clock::now();

        double enq_us =
            std::chrono::duration<double, std::micro>(t_enq - t0).count();
        double wall_us =
            std::chrono::duration<double, std::micro>(t_done - t0).count();
        double dev_us = Event::elapsed_us(start_ev, stop_ev);

        out.enqueue_samples_us.push_back(enq_us);
        out.device_samples_us.push_back(dev_us);
        out.wall_samples_us.push_back(wall_us);
    }

    out.enqueue_us = compute_sample_stats(out.enqueue_samples_us);
    out.device_us = compute_sample_stats(out.device_samples_us);
    out.wall_us = compute_sample_stats(out.wall_samples_us);
    return out;
}

template <typename BatchLaunchFn>
inline ThreeClockSummary measure_batched_stream(const Stream& stream, int warmup_batches,
                                                int timed_batches, int batch_n,
                                                BatchLaunchFn&& launch_fn) {
    if (timed_batches < 1 || batch_n < 1) {
        throw std::invalid_argument("measure_batched_stream requires timed_batches >= 1 and batch_n >= 1");
    }
    for (int w = 0; w < warmup_batches; ++w) {
        for (int b = 0; b < batch_n; ++b) {
            launch_fn(b);
        }
        stream.synchronize();
    }

    Event start_ev(true);
    Event stop_ev(true);

    ThreeClockSummary out;
    out.batch_size = batch_n;
    out.enqueue_samples_us.reserve(static_cast<std::size_t>(timed_batches));
    out.device_samples_us.reserve(static_cast<std::size_t>(timed_batches));
    out.wall_samples_us.reserve(static_cast<std::size_t>(timed_batches));
    const double inv_n = 1.0 / static_cast<double>(batch_n);

    for (int rep = 0; rep < timed_batches; ++rep) {
        stream.synchronize();
        auto t0 = std::chrono::steady_clock::now();
        start_ev.record(stream);
        for (int b = 0; b < batch_n; ++b) {
            launch_fn(b);
        }
        stop_ev.record(stream);
        auto t_enq = std::chrono::steady_clock::now();
        stop_ev.synchronize();
        auto t_done = std::chrono::steady_clock::now();

        double enq_us =
            std::chrono::duration<double, std::micro>(t_enq - t0).count() * inv_n;
        double wall_us =
            std::chrono::duration<double, std::micro>(t_done - t0).count() * inv_n;
        double dev_us = Event::elapsed_us(start_ev, stop_ev) * inv_n;

        out.enqueue_samples_us.push_back(enq_us);
        out.device_samples_us.push_back(dev_us);
        out.wall_samples_us.push_back(wall_us);
    }

    out.enqueue_us = compute_sample_stats(out.enqueue_samples_us);
    out.device_us = compute_sample_stats(out.device_samples_us);
    out.wall_us = compute_sample_stats(out.wall_samples_us);
    return out;
}

// Portable DVFS thermal stabilization kernel (independent FP32 FMA chains across all CUs).
__global__ inline void portable_dvfs_burn_kernel(float* __restrict__ sink, int rounds,
                                                 float alpha, float beta, int sink_gate) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    float a0 = 1.00001f + static_cast<float>(tid & 63U) * 1e-5f;
    float a1 = 0.99997f + static_cast<float>((tid >> 2) & 63U) * 1e-5f;
    float a2 = 1.00003f + static_cast<float>((tid >> 4) & 63U) * 1e-5f;
    float a3 = 0.99995f + static_cast<float>((tid >> 6) & 63U) * 1e-5f;

    #pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
        #pragma unroll 8
        for (int k = 0; k < 16; ++k) {
            a0 = a0 * alpha + beta;
            a1 = a1 * alpha + beta;
            a2 = a2 * alpha + beta;
            a3 = a3 * alpha + beta;
        }
    }
    float total = (a0 + a1) + (a2 + a3);
    if (sink_gate != 0 && tid == 0) {
        sink[0] = total;
    }
}

inline double run_dvfs_thermal_burn(const DeviceProperties& props, const Stream& stream,
                                    double target_burn_ms = 50.0, int rounds_per_launch = 4096) {
    if (target_burn_ms <= 0.0) {
        return 0.0;
    }
    const unsigned grid_blocks =
        static_cast<unsigned>(std::max(1, props.compute_unit_count) * 4);
    const unsigned block_threads = 256;
    float* d_sink = malloc_typed<float>(1);

    Event start_ev(true);
    Event stop_ev(true);
    double accumulated_ms = 0.0;

    while (accumulated_ms < target_burn_ms) {
        start_ev.record(stream);
        launch_kernel(portable_dvfs_burn_kernel, dim3(grid_blocks), dim3(block_threads), 0, stream,
                      d_sink, rounds_per_launch, 0.999999f, 0.000001f, 0);
        stop_ev.record(stream);
        stop_ev.synchronize();
        accumulated_ms += Event::elapsed_us(start_ev, stop_ev) * 1e-3;
    }

    free(d_sink);
    return accumulated_ms;
}

// Fixed sentinel reference kernel: large streaming copy + 8-step VFMA chain per element.
// Used across probe sessions to verify clock/thermal/memory drift remains <= 5%.
__global__ inline void sentinel_stream_vfma_kernel(float* __restrict__ dst,
                                                   const float* __restrict__ src,
                                                   std::size_t n_elems,
                                                   float alpha,
                                                   float beta) {
    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n_elems; i += stride) {
        float v = src[i];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            v = v * alpha + beta;
        }
        dst[i] = v;
    }
}

struct SentinelDriftReport {
    double baseline_median_us = 0.0;
    double current_median_us = 0.0;
    double current_iqr_us = 0.0;
    double achieved_bandwidth_gbps = 0.0;
    double relative_drift = 0.0;
    double max_allowed_drift = 0.05;
    bool within_drift_budget = true;
    bool numerical_valid = true;
    double max_rel_err = 0.0;
};

class SentinelSessionMonitor {
public:
    SentinelSessionMonitor(const DeviceProperties& props,
                           std::size_t buffer_bytes = 64ULL * 1024ULL * 1024ULL,
                           std::uint64_t seed = 0x5E4714E1ULL)
        : cu_count_(std::max(1, props.compute_unit_count)),
          n_elems_(std::max<std::size_t>(1024, buffer_bytes / sizeof(float))),
          alpha_(1.001953125f),
          beta_(0.0625f) {
        host_src_ = init_deterministic_f32(n_elems_, make_runtime_seed(seed, false), 0.5f, 1.5f);
        d_src_ = malloc_typed<float>(n_elems_);
        d_dst_ = malloc_typed<float>(n_elems_);
        memcpy(d_src_, host_src_.data(), n_elems_ * sizeof(float), MemcpyKind::HostToDevice);
        memset(d_dst_, 0, n_elems_ * sizeof(float));
    }

    ~SentinelSessionMonitor() {
        free(d_dst_);
        free(d_src_);
    }

    SentinelSessionMonitor(const SentinelSessionMonitor&) = delete;
    SentinelSessionMonitor& operator=(const SentinelSessionMonitor&) = delete;

    SentinelDriftReport calibrate_baseline(const Stream& stream, int warmup = 3, int reps = 7) {
        ThreeClockSummary tc = run_timed(stream, warmup, reps);
        baseline_median_us_ = tc.device_us.median;
        ToleranceReport tol = verify_device_output();

        SentinelDriftReport rep;
        rep.baseline_median_us = baseline_median_us_;
        rep.current_median_us = baseline_median_us_;
        rep.current_iqr_us = tc.device_us.iqr;
        rep.achieved_bandwidth_gbps = total_traffic_bytes() / (baseline_median_us_ * 1e3);
        rep.relative_drift = 0.0;
        rep.max_allowed_drift = 0.05;
        rep.within_drift_budget = tol.passed;
        rep.numerical_valid = tol.passed;
        rep.max_rel_err = tol.max_rel_err;
        return rep;
    }

    SentinelDriftReport check_drift(const Stream& stream, double max_allowed_drift = 0.05,
                                    int warmup = 2, int reps = 7) {
        if (baseline_median_us_ <= 0.0) {
            return calibrate_baseline(stream, warmup, reps);
        }
        ThreeClockSummary tc = run_timed(stream, warmup, reps);
        ToleranceReport tol = verify_device_output();

        double cur_us = tc.device_us.median;
        double drift = std::abs(cur_us - baseline_median_us_) / baseline_median_us_;

        SentinelDriftReport rep;
        rep.baseline_median_us = baseline_median_us_;
        rep.current_median_us = cur_us;
        rep.current_iqr_us = tc.device_us.iqr;
        rep.achieved_bandwidth_gbps = total_traffic_bytes() / (cur_us * 1e3);
        rep.relative_drift = drift;
        rep.max_allowed_drift = max_allowed_drift;
        rep.within_drift_budget = (drift <= max_allowed_drift) && tol.passed;
        rep.numerical_valid = tol.passed;
        rep.max_rel_err = tol.max_rel_err;
        return rep;
    }

    double total_traffic_bytes() const noexcept {
        return 2.0 * static_cast<double>(n_elems_ * sizeof(float));
    }

private:
    ThreeClockSummary run_timed(const Stream& stream, int warmup, int reps) {
        const unsigned threads = 256;
        const unsigned max_blocks = static_cast<unsigned>(cu_count_ * 8);
        const unsigned needed_blocks =
            static_cast<unsigned>((n_elems_ + threads - 1) / threads);
        const unsigned blocks = std::min(max_blocks, std::max(1U, needed_blocks));

        return measure_single_launch(stream, warmup, reps, [&]() {
            launch_kernel(sentinel_stream_vfma_kernel, dim3(blocks), dim3(threads), 0, stream,
                          d_dst_, d_src_, n_elems_, alpha_, beta_);
        });
    }

    ToleranceReport verify_device_output() const {
        const std::size_t sample_n = std::min<std::size_t>(n_elems_, 4096);
        std::vector<float> host_out(sample_n);
        memcpy(host_out.data(), d_dst_, sample_n * sizeof(float), MemcpyKind::DeviceToHost);

        std::vector<double> expected(sample_n);
        for (std::size_t i = 0; i < sample_n; ++i) {
            double v = static_cast<double>(host_src_[i]);
            for (int k = 0; k < 8; ++k) {
                v = v * static_cast<double>(alpha_) + static_cast<double>(beta_);
            }
            expected[i] = v;
        }
        return verify_tolerance(host_out, expected, 1e-5, 1e-5);
    }

    int cu_count_ = 1;
    std::size_t n_elems_ = 0;
    float alpha_ = 1.0f;
    float beta_ = 0.0f;
    double baseline_median_us_ = 0.0;
    std::vector<float> host_src_;
    float* d_src_ = nullptr;
    float* d_dst_ = nullptr;
};

}  // namespace gpu_probe
