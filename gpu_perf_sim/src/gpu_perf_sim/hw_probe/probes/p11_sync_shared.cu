// Phase 1 Probe P11: CTA Barrier Cost, Wave64 Shuffle Cost, and Shared-Memory Access Profile
// Covers HardwareProfile v1.0 Core Fields 12-14:
//   12 barrier_cost
//   13 shuffle_cost
//   14 shared_access_profile

#include "../adapters/maca.hpp"
#include "../common/harness.hpp"
#include "../common/measurement.hpp"
#include "../common/validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// -----------------------------------------------------------------------------
// Global-namespace probe kernels for clean maca_asm_parser.py symbol attribution
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(64) void p11_clock_cal_kernel(std::uint64_t target_ticks,
                                                           std::uint64_t* __restrict__ out_ticks,
                                                           std::uint32_t* __restrict__ out_sink) {
    const int tx = static_cast<int>(threadIdx.x);
    if (tx == 0) {
        const std::uint64_t t0 = gpu_probe::device_clock64();
        std::uint64_t now = t0;
        while ((now - t0) < target_ticks) {
            now = gpu_probe::device_clock64();
        }
        out_ticks[0] = now - t0;
    }
    gpu_probe::sync_threads();
    out_sink[tx] = static_cast<std::uint32_t>(tx * 31 + 7);
}

// Field 12: Balanced CTA barrier & matched control (8 steps per outer iteration)
__global__ void p11_barrier_balanced_kernel(const float* __restrict__ src,
                                            float* __restrict__ dst,
                                            std::uint64_t* __restrict__ out_ticks,
                                            int outer_iters,
                                            float alpha,
                                            float beta,
                                            int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    float v = src[gid & 4095U];

    gpu_probe::sync_threads();
    const std::uint64_t t0 = (blockIdx.x == 0 && threadIdx.x == 0) ? gpu_probe::device_clock64() : 0ULL;

    #pragma unroll 1
    for (int it = 0; it < outer_iters; ++it) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            v = __builtin_fmaf(v, alpha, beta);
            gpu_probe::sync_threads();
        }
    }

    const std::uint64_t t1 = (blockIdx.x == 0 && threadIdx.x == 0) ? gpu_probe::device_clock64() : 0ULL;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out_ticks[0] = t1 - t0;
    }
    if (sink_gate != 0) {
        dst[gid] = v;
    }
}

__global__ void p11_barrier_control_balanced_kernel(const float* __restrict__ src,
                                                    float* __restrict__ dst,
                                                    std::uint64_t* __restrict__ out_ticks,
                                                    int outer_iters,
                                                    float alpha,
                                                    float beta,
                                                    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    float v = src[gid & 4095U];

    gpu_probe::sync_threads();
    const std::uint64_t t0 = (blockIdx.x == 0 && threadIdx.x == 0) ? gpu_probe::device_clock64() : 0ULL;

    #pragma unroll 1
    for (int it = 0; it < outer_iters; ++it) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            v = __builtin_fmaf(v, alpha, beta);
        }
    }

    gpu_probe::sync_threads();
    const std::uint64_t t1 = (blockIdx.x == 0 && threadIdx.x == 0) ? gpu_probe::device_clock64() : 0ULL;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out_ticks[0] = t1 - t0;
    }
    if (sink_gate != 0) {
        dst[gid] = v;
    }
}

// Field 12: Deliberate arrival-skewed CTA barrier & matched skewed control
// Wave (num_waves - 1) executes K_SKEW=8 extra dependent FMAs before every barrier,
// forcing waves 0..(num_waves-2) to arrive early and wait for late-wave release.
__global__ void p11_barrier_skewed_kernel(const float* __restrict__ src,
                                          float* __restrict__ dst,
                                          std::uint64_t* __restrict__ out_ticks,
                                          int outer_iters,
                                          int late_wave_id,
                                          float alpha,
                                          float beta,
                                          int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int wave_id = static_cast<int>(threadIdx.x >> 6);
    float v = src[gid & 4095U];

    gpu_probe::sync_threads();
    const std::uint64_t t0 = (blockIdx.x == 0 && threadIdx.x == 0) ? gpu_probe::device_clock64() : 0ULL;

    #pragma unroll 1
    for (int it = 0; it < outer_iters; ++it) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            v = __builtin_fmaf(v, alpha, beta);
            if (wave_id == late_wave_id) {
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    v = __builtin_fmaf(v, alpha, beta);
                }
            }
            gpu_probe::sync_threads();
        }
    }

    const std::uint64_t t1 = (blockIdx.x == 0 && threadIdx.x == 0) ? gpu_probe::device_clock64() : 0ULL;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out_ticks[0] = t1 - t0;
    }
    if (sink_gate != 0) {
        dst[gid] = v;
    }
}

__global__ void p11_barrier_control_skewed_kernel(const float* __restrict__ src,
                                                  float* __restrict__ dst,
                                                  std::uint64_t* __restrict__ out_ticks,
                                                  int outer_iters,
                                                  int late_wave_id,
                                                  float alpha,
                                                  float beta,
                                                  int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int wave_id = static_cast<int>(threadIdx.x >> 6);
    float v = src[gid & 4095U];

    gpu_probe::sync_threads();
    const std::uint64_t t0 = (blockIdx.x == 0 && threadIdx.x == 0) ? gpu_probe::device_clock64() : 0ULL;

    #pragma unroll 1
    for (int it = 0; it < outer_iters; ++it) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            v = __builtin_fmaf(v, alpha, beta);
            if (wave_id == late_wave_id) {
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    v = __builtin_fmaf(v, alpha, beta);
                }
            }
        }
    }

    gpu_probe::sync_threads();
    const std::uint64_t t1 = (blockIdx.x == 0 && threadIdx.x == 0) ? gpu_probe::device_clock64() : 0ULL;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out_ticks[0] = t1 - t0;
    }
    if (sink_gate != 0) {
        dst[gid] = v;
    }
}

// Field 13: Wave64 dependent shuffle latency across subgroup widths {2, 4, 8, 16, 32, 64}
// Uses K_SHFL = 15 (coprime with all powers of 2!) cyclic shifts by runtime_delta=1 within WIDTH
// so zero ALU instructions sit on the critical path AND every timed run produces a nontrivial
// subgroup permutation verified across all 64 lanes.
template <int WIDTH>
__global__ __launch_bounds__(64) void p11_shuffle_dep_latency_kernel(
    const int* __restrict__ init_vals,
    int* __restrict__ out_vals,
    std::uint64_t* __restrict__ out_ticks,
    int outer_iters,
    int runtime_delta,
    int sink_gate) {
    constexpr std::uint64_t kFullMask = 0xFFFFFFFFFFFFFFFFULL;
    const int lane = gpu_probe::lane_id();
    const int target_sub_lane = (lane + runtime_delta) & (WIDTH - 1);
    int v = init_vals[lane];

    const std::uint64_t t0 = (lane == 0) ? gpu_probe::device_clock64() : 0ULL;

    #pragma unroll 1
    for (int it = 0; it < outer_iters; ++it) {
        #pragma unroll
        for (int k = 0; k < 15; ++k) {
            v = __shfl_sync(kFullMask, v, target_sub_lane, WIDTH);
        }
    }

    const std::uint64_t t1 = (lane == 0) ? gpu_probe::device_clock64() : 0ULL;
    if (lane == 0) {
        out_ticks[0] = t1 - t0;
    }
    if (sink_gate != 0) {
        out_vals[lane] = v;
    }
}

// Field 13: Wave64 independent shuffle throughput across subgroup widths {2, 4, 8, 16, 32, 64}
// 8 independent variables shuffled 3 times per outer iteration (24 shuffles/iter; gcd(3, 64) == 1).
template <int WIDTH>
__global__ void p11_shuffle_indep_tput_kernel(
    const int* __restrict__ init_vals,
    int* __restrict__ out_vals,
    std::uint64_t* __restrict__ out_ticks,
    int outer_iters,
    int runtime_delta,
    int sink_gate) {
    constexpr std::uint64_t kFullMask = 0xFFFFFFFFFFFFFFFFULL;
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = gpu_probe::lane_id();
    const int tgt = (lane + runtime_delta) & (WIDTH - 1);

    int v0 = init_vals[lane] + 100;
    int v1 = init_vals[lane] + 200;
    int v2 = init_vals[lane] + 300;
    int v3 = init_vals[lane] + 400;
    int v4 = init_vals[lane] + 500;
    int v5 = init_vals[lane] + 600;
    int v6 = init_vals[lane] + 700;
    int v7 = init_vals[lane] + 800;

    gpu_probe::sync_threads();
    const std::uint64_t t0 = (blockIdx.x == 0 && threadIdx.x == 0) ? gpu_probe::device_clock64() : 0ULL;

    #pragma unroll 1
    for (int it = 0; it < outer_iters; ++it) {
        #pragma unroll
        for (int rep = 0; rep < 3; ++rep) {
            v0 = __shfl_sync(kFullMask, v0, tgt, WIDTH);
            v1 = __shfl_sync(kFullMask, v1, tgt, WIDTH);
            v2 = __shfl_sync(kFullMask, v2, tgt, WIDTH);
            v3 = __shfl_sync(kFullMask, v3, tgt, WIDTH);
            v4 = __shfl_sync(kFullMask, v4, tgt, WIDTH);
            v5 = __shfl_sync(kFullMask, v5, tgt, WIDTH);
            v6 = __shfl_sync(kFullMask, v6, tgt, WIDTH);
            v7 = __shfl_sync(kFullMask, v7, tgt, WIDTH);
        }
    }

    gpu_probe::sync_threads();
    const std::uint64_t t1 = (blockIdx.x == 0 && threadIdx.x == 0) ? gpu_probe::device_clock64() : 0ULL;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out_ticks[0] = t1 - t0;
    }
    if (sink_gate != 0) {
        out_vals[gid] = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
    }
}

// Field 14a: Shared-memory dependent pointer-chase latency (conflict-free row-Sattolo ring, 16 steps/iter)
__global__ __launch_bounds__(64) void p11_shared_pchase_kernel(
    const std::uint32_t* __restrict__ global_ring,
    std::uint32_t* __restrict__ out_idx,
    std::uint64_t* __restrict__ out_ticks,
    int outer_iters,
    int sink_gate) {
    __shared__ std::uint32_t s_ring[1024];
    const int tx = static_cast<int>(threadIdx.x);
    for (int i = tx; i < 1024; i += 64) {
        s_ring[i] = global_ring[i];
    }
    gpu_probe::sync_threads();

    std::uint32_t idx = static_cast<std::uint32_t>(tx);
    const std::uint64_t t0 = (tx == 0) ? gpu_probe::device_clock64() : 0ULL;

    #pragma unroll 1
    for (int it = 0; it < outer_iters; ++it) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            idx = s_ring[idx];
        }
    }

    const std::uint64_t t1 = (tx == 0) ? gpu_probe::device_clock64() : 0ULL;
    if (tx == 0) {
        out_ticks[0] = t1 - t0;
    }
    if (sink_gate != 0) {
        out_idx[tx] = idx;
    }
}

// Field 14b: Streaming shared-memory bandwidth (lds_b32: 32 float loads = 128 B/lane/iter)
__global__ __launch_bounds__(256) void p11_shared_stream_b32_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int outer_iters,
    int sink_gate) {
    __shared__ float smem[1024];
    const unsigned tx = threadIdx.x;
    const unsigned gid = blockIdx.x * blockDim.x + tx;

    for (unsigned i = tx; i < 1024U; i += 256U) {
        smem[i] = src[i];
    }
    gpu_probe::sync_threads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    #pragma unroll 1
    for (int it = 0; it < outer_iters; ++it) {
        const unsigned base = (static_cast<unsigned>(it) * 256U + tx) & 1023U;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned off = (base + static_cast<unsigned>(g) * 256U) & 1023U;
            a0 += smem[(off + 0U) & 1023U];
            a1 += smem[(off + 64U) & 1023U];
            a2 += smem[(off + 128U) & 1023U];
            a3 += smem[(off + 192U) & 1023U];
            a4 += smem[(off + 32U) & 1023U];
            a5 += smem[(off + 96U) & 1023U];
            a6 += smem[(off + 160U) & 1023U];
            a7 += smem[(off + 224U) & 1023U];
        }
    }

    const float total = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    if (sink_gate != 0) {
        dst[gid] = total;
    }
}

// Field 14b: Vectorized 128-bit streaming shared-memory bandwidth (16 float4 loads = 256 B/lane/iter)
__global__ __launch_bounds__(256) void p11_shared_stream_b128_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int outer_iters,
    int sink_gate) {
    __shared__ __align__(16) float4 smem4[256];
    const unsigned tx = threadIdx.x;
    const unsigned gid = blockIdx.x * blockDim.x + tx;

    smem4[tx] = make_float4(src[tx * 4U + 0U], src[tx * 4U + 1U],
                            src[tx * 4U + 2U], src[tx * 4U + 3U]);
    gpu_probe::sync_threads();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    #pragma unroll 1
    for (int it = 0; it < outer_iters; ++it) {
        const unsigned base = (static_cast<unsigned>(it) * 64U + tx) & 255U;
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            const float4 v = smem4[(base + static_cast<unsigned>(g) * 16U) & 255U];
            s0 += v.x;
            s1 += v.y;
            s2 += v.z;
            s3 += v.w;
        }
    }

    const float total = (s0 + s1) + (s2 + s3);
    if (sink_gate != 0) {
        dst[gid] = total;
    }
}

// Field 14c: Bank-stride sweep {1, 2, 4, 8, 16, 32, 64} 4B-word strides
// 4096-word (16 KiB) shared array ensures all 64 lanes in a wave access 64 DISTINCT
// shared-memory addresses even at stride=64 (lane * 64 spans 0..4032 < 4096),
// preventing accidental hardware multicast/broadcast coalescing!
__global__ void p11_shared_bank_stride_kernel(
    const std::uint32_t* __restrict__ src,
    std::uint32_t* __restrict__ dst,
    std::uint64_t* __restrict__ out_ticks,
    int outer_iters,
    int stride_words,
    int sink_gate) {
    __shared__ std::uint32_t smem[4096];
    const unsigned tx = threadIdx.x;
    const unsigned bdim = blockDim.x;
    const unsigned gid = blockIdx.x * bdim + tx;

    for (unsigned i = tx; i < 4096U; i += bdim) {
        smem[i] = src[i];
    }
    gpu_probe::sync_threads();

    const unsigned lane = static_cast<unsigned>(gpu_probe::lane_id());
    const unsigned wave_in_cta = tx >> 6;
    const unsigned lane_base =
        (lane * static_cast<unsigned>(stride_words) + wave_in_cta * 1024U) & 4095U;

    std::uint32_t acc0 = 0U, acc1 = 0U, acc2 = 0U, acc3 = 0U;

    gpu_probe::sync_threads();
    const std::uint64_t t0 = (blockIdx.x == 0 && tx == 0) ? gpu_probe::device_clock64() : 0ULL;

    #pragma unroll 1
    for (int it = 0; it < outer_iters; ++it) {
        const unsigned step_base = (lane_base + static_cast<unsigned>(it & 3) * 64U) & 4095U;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned off = (step_base + static_cast<unsigned>(k) * 256U) & 4095U;
            acc0 += smem[(off + 0U) & 4095U];
            acc1 += smem[(off + 64U) & 4095U];
            acc2 += smem[(off + 128U) & 4095U];
            acc3 += smem[(off + 192U) & 4095U];
        }
    }

    gpu_probe::sync_threads();
    const std::uint64_t t1 = (blockIdx.x == 0 && tx == 0) ? gpu_probe::device_clock64() : 0ULL;
    if (blockIdx.x == 0 && tx == 0) {
        out_ticks[0] = t1 - t0;
    }
    if (sink_gate != 0) {
        dst[gid] = (acc0 + acc1) + (acc2 + acc3);
    }
}

namespace {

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
    const int cu_count = std::max(1, props.compute_unit_count);

    gpu_probe::Stream stream;
    const double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, stream, 60.0);

    gpu_probe::SentinelSessionMonitor sentinel(props);
    const gpu_probe::SentinelDriftReport sentinel_pre = sentinel.calibrate_baseline(stream);

    // -------------------------------------------------------------------------
    // 0. Calibrate active device_clock64() GHz vs reported shader clock GHz
    // -------------------------------------------------------------------------
    std::uint64_t* d_ticks = gpu_probe::malloc_typed<std::uint64_t>(1);
    std::uint32_t* d_cal_sink = gpu_probe::malloc_typed<std::uint32_t>(64);
    gpu_probe::Event ev_s(true);
    gpu_probe::Event ev_e(true);

    stream.synchronize();
    ev_s.record(stream);
    gpu_probe::launch_kernel(p11_clock_cal_kernel, dim3(1), dim3(64), 0, stream,
                             2000000ULL, d_ticks, d_cal_sink);
    ev_e.record(stream);
    ev_e.synchronize();
    std::uint64_t cal_t1 = 0;
    gpu_probe::memcpy(&cal_t1, d_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
    const double cal_us1 = gpu_probe::Event::elapsed_us(ev_s, ev_e);

    stream.synchronize();
    ev_s.record(stream);
    gpu_probe::launch_kernel(p11_clock_cal_kernel, dim3(1), dim3(64), 0, stream,
                             12000000ULL, d_ticks, d_cal_sink);
    ev_e.record(stream);
    ev_e.synchronize();
    std::uint64_t cal_t2 = 0;
    gpu_probe::memcpy(&cal_t2, d_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
    const double cal_us2 = gpu_probe::Event::elapsed_us(ev_s, ev_e);
    gpu_probe::free(d_cal_sink);

    const double measured_clock64_ghz =
        static_cast<double>(cal_t2 - cal_t1) / std::max(1.0, (cal_us2 - cal_us1) * 1e3);
    const double reported_clock_ghz = static_cast<double>(props.clock_rate_khz) * 1e-6;

    std::size_t total_failures = 0;
    const std::uint64_t rseed = gpu_probe::make_runtime_seed(opts.seed, false);

    // =========================================================================
    // 1. FIELD 12: BARRIER COST across W in {1, 2, 4, 8, 16} (balanced & skewed)
    //    Controlled loop-length difference: (T(I2) - T(I1)) / (8*(I2-I1)) - t_control
    // =========================================================================
    const std::vector<int> wave_counts = {1, 2, 4, 8, 16};
    constexpr int kBarI1 = 2500;
    constexpr int kBarI2 = 12500;
    constexpr int kBarUnroll = 8;
    constexpr float kBarAlpha = 1.00006103515625f;
    constexpr float kBarBeta = 0.0001220703125f;

    const std::vector<float> h_fsrc = gpu_probe::init_deterministic_f32(4096, rseed, 0.25f, 1.25f);
    float* d_fsrc = gpu_probe::malloc_typed<float>(4096);
    const std::size_t max_bar_threads = static_cast<std::size_t>(cu_count) * 1024ULL;
    float* d_fdst = gpu_probe::malloc_typed<float>(max_bar_threads);
    gpu_probe::memcpy(d_fsrc, h_fsrc.data(), 4096 * sizeof(float), gpu_probe::MemcpyKind::HostToDevice);

    // 1a. Numerical verification of all 4 barrier kernels across W in {1, 2, 4, 8, 16}
    constexpr int kVerifyBarIters = 5;
    for (int W : wave_counts) {
        const unsigned bthreads = static_cast<unsigned>(W * 64);
        const int late_w = W - 1;

        for (int mode = 0; mode < 4; ++mode) {
            gpu_probe::memset(d_fdst, 0, bthreads * sizeof(float));
            if (mode == 0) {
                gpu_probe::launch_kernel(p11_barrier_balanced_kernel, dim3(1), dim3(bthreads), 0, stream,
                                         d_fsrc, d_fdst, d_ticks, kVerifyBarIters, kBarAlpha, kBarBeta, 1);
            } else if (mode == 1) {
                gpu_probe::launch_kernel(p11_barrier_control_balanced_kernel, dim3(1), dim3(bthreads), 0, stream,
                                         d_fsrc, d_fdst, d_ticks, kVerifyBarIters, kBarAlpha, kBarBeta, 1);
            } else if (mode == 2) {
                gpu_probe::launch_kernel(p11_barrier_skewed_kernel, dim3(1), dim3(bthreads), 0, stream,
                                         d_fsrc, d_fdst, d_ticks, kVerifyBarIters, late_w, kBarAlpha, kBarBeta, 1);
            } else {
                gpu_probe::launch_kernel(p11_barrier_control_skewed_kernel, dim3(1), dim3(bthreads), 0, stream,
                                         d_fsrc, d_fdst, d_ticks, kVerifyBarIters, late_w, kBarAlpha, kBarBeta, 1);
            }
            stream.synchronize();

            std::vector<float> got(bthreads);
            gpu_probe::memcpy(got.data(), d_fdst, bthreads * sizeof(float), gpu_probe::MemcpyKind::DeviceToHost);
            std::vector<double> exp(bthreads);
            for (unsigned tx = 0; tx < bthreads; ++tx) {
                const int wid = static_cast<int>(tx >> 6);
                const int fmas_per_step = ((mode >= 2) && (wid == late_w)) ? 9 : 1;
                float v = h_fsrc[tx & 4095U];
                for (int step = 0; step < kVerifyBarIters * kBarUnroll * fmas_per_step; ++step) {
                    v = std::fmaf(v, kBarAlpha, kBarBeta);
                }
                exp[tx] = static_cast<double>(v);
            }
            const auto tol = gpu_probe::verify_tolerance(got, exp, 1e-5, 1e-5);
            if (!tol.passed) {
                total_failures++;
            }
        }
    }

    // 1b. Randomized complete block timing across 5 wave counts x 2 skew modes
    struct BarrierBlockSample {
        double bar_i1_us = 0.0, bar_i2_us = 0.0;
        double ctrl_i1_us = 0.0, ctrl_i2_us = 0.0;
        std::uint64_t bar_i1_ticks = 0, bar_i2_ticks = 0;
        std::uint64_t ctrl_i1_ticks = 0, ctrl_i2_ticks = 0;
        double net_barrier_ns = 0.0;
        double net_barrier_clock64_cycles = 0.0;
        double net_barrier_reported_cycles = 0.0;
        double gross_step_ns = 0.0;
        double control_step_ns = 0.0;
    };

    struct BarrierCell {
        int waves = 1;
        bool skewed = false;
        std::vector<BarrierBlockSample> block_samples;
    };

    std::vector<BarrierCell> bar_cells;
    for (int W : wave_counts) {
        bar_cells.push_back(BarrierCell{W, false, {}});
        bar_cells.push_back(BarrierCell{W, true, {}});
    }
    for (auto& c : bar_cells) {
        c.block_samples.resize(static_cast<std::size_t>(opts.blocks));
    }

    auto time_bar_variant = [&](int W, bool skewed, bool is_ctrl, int iters,
                                std::uint64_t& ticks_out) -> double {
        const unsigned bthreads = static_cast<unsigned>(W * 64);
        const unsigned grid = static_cast<unsigned>(cu_count);
        const int late_w = W - 1;
        auto launch = [&]() {
            if (!skewed && !is_ctrl) {
                gpu_probe::launch_kernel(p11_barrier_balanced_kernel, dim3(grid), dim3(bthreads), 0, stream,
                                         d_fsrc, d_fdst, d_ticks, iters, kBarAlpha, kBarBeta, 0);
            } else if (!skewed && is_ctrl) {
                gpu_probe::launch_kernel(p11_barrier_control_balanced_kernel, dim3(grid), dim3(bthreads), 0, stream,
                                         d_fsrc, d_fdst, d_ticks, iters, kBarAlpha, kBarBeta, 0);
            } else if (skewed && !is_ctrl) {
                gpu_probe::launch_kernel(p11_barrier_skewed_kernel, dim3(grid), dim3(bthreads), 0, stream,
                                         d_fsrc, d_fdst, d_ticks, iters, late_w, kBarAlpha, kBarBeta, 0);
            } else {
                gpu_probe::launch_kernel(p11_barrier_control_skewed_kernel, dim3(grid), dim3(bthreads), 0, stream,
                                         d_fsrc, d_fdst, d_ticks, iters, late_w, kBarAlpha, kBarBeta, 0);
            }
        };
        const auto tc = gpu_probe::measure_single_launch(stream, 1, 3, launch);
        gpu_probe::memcpy(&ticks_out, d_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
        return tc.device_us.median;
    };

    const auto bar_sched = gpu_probe::generate_randomized_trial_order(
        bar_cells.size(), opts.blocks, static_cast<std::uint32_t>(opts.seed & 0xFFFFFFFFULL));

    const double bar_delta_ops = static_cast<double>((kBarI2 - kBarI1) * kBarUnroll);
    for (const auto& entry : bar_sched) {
        auto& cell = bar_cells[entry.condition_index];
        BarrierBlockSample bs{};
        bs.bar_i1_us = time_bar_variant(cell.waves, cell.skewed, false, kBarI1, bs.bar_i1_ticks);
        bs.bar_i2_us = time_bar_variant(cell.waves, cell.skewed, false, kBarI2, bs.bar_i2_ticks);
        bs.ctrl_i1_us = time_bar_variant(cell.waves, cell.skewed, true, kBarI1, bs.ctrl_i1_ticks);
        bs.ctrl_i2_us = time_bar_variant(cell.waves, cell.skewed, true, kBarI2, bs.ctrl_i2_ticks);

        bs.gross_step_ns = ((bs.bar_i2_us - bs.bar_i1_us) * 1000.0) / bar_delta_ops;
        bs.control_step_ns = ((bs.ctrl_i2_us - bs.ctrl_i1_us) * 1000.0) / bar_delta_ops;
        bs.net_barrier_ns = std::max(0.0, bs.gross_step_ns - bs.control_step_ns);

        const double gross_clk64 =
            (bs.bar_i2_ticks > bs.bar_i1_ticks)
                ? (static_cast<double>(bs.bar_i2_ticks - bs.bar_i1_ticks) / bar_delta_ops)
                : (bs.gross_step_ns * measured_clock64_ghz);
        const double ctrl_clk64 =
            (bs.ctrl_i2_ticks > bs.ctrl_i1_ticks)
                ? (static_cast<double>(bs.ctrl_i2_ticks - bs.ctrl_i1_ticks) / bar_delta_ops)
                : (bs.control_step_ns * measured_clock64_ghz);
        bs.net_barrier_clock64_cycles = std::max(0.0, gross_clk64 - ctrl_clk64);
        bs.net_barrier_reported_cycles = bs.net_barrier_ns * reported_clock_ghz;

        cell.block_samples[static_cast<std::size_t>(entry.block_index)] = bs;
    }

    // =========================================================================
    // 2. FIELD 13: SHUFFLE COST across subgroup widths {2, 4, 8, 16, 32, 64}
    //    - Dependent chain latency (15 cyclic shuffles/iter)
    //    - Single-wave ILP throughput (8 independent chains x 3 reps = 24 shuffles/iter)
    //    - Full-CU multi-wave throughput (16 waves/CU x 24 shuffles/iter)
    // =========================================================================
    const std::vector<int> shfl_widths = {2, 4, 8, 16, 32, 64};
    std::vector<int> h_shfl_in(64);
    for (int i = 0; i < 64; ++i) {
        h_shfl_in[static_cast<std::size_t>(i)] = 1000 + i * 13 + 7;
    }
    int* d_shfl_in = gpu_probe::malloc_typed<int>(64);
    const std::size_t max_shfl_threads = static_cast<std::size_t>(cu_count) * 4ULL * 256ULL;
    int* d_shfl_out = gpu_probe::malloc_typed<int>(max_shfl_threads);
    gpu_probe::memcpy(d_shfl_in, h_shfl_in.data(), 64 * sizeof(int), gpu_probe::MemcpyKind::HostToDevice);

    // 2a. Numerical verification for every shuffle width {2, 4, 8, 16, 32, 64}
    constexpr int kVerifyShflIters = 5;  // 5*15 = 75 (%64 = 11 != 0); 5*3 = 15 (%64 = 15 != 0)
    for (int w : shfl_widths) {
        auto verify_one_width = [&](auto dep_kern, auto indep_kern) {
            gpu_probe::memset(d_shfl_out, 0, 64 * sizeof(int));
            gpu_probe::launch_kernel(dep_kern, dim3(1), dim3(64), 0, stream,
                                     d_shfl_in, d_shfl_out, d_ticks, kVerifyShflIters, 1, 1);
            stream.synchronize();
            std::vector<int> got_dep(64);
            gpu_probe::memcpy(got_dep.data(), d_shfl_out, 64 * sizeof(int), gpu_probe::MemcpyKind::DeviceToHost);
            const int total_dep_shifts = kVerifyShflIters * 15;
            for (int lane = 0; lane < 64; ++lane) {
                const int seg_base = lane & ~(w - 1);
                const int src_lane = seg_base + ((lane + total_dep_shifts) & (w - 1));
                if (got_dep[static_cast<std::size_t>(lane)] != h_shfl_in[static_cast<std::size_t>(src_lane)]) {
                    total_failures++;
                }
            }

            gpu_probe::memset(d_shfl_out, 0, 256 * sizeof(int));
            gpu_probe::launch_kernel(indep_kern, dim3(1), dim3(256), 0, stream,
                                     d_shfl_in, d_shfl_out, d_ticks, kVerifyShflIters, 1, 1);
            stream.synchronize();
            std::vector<int> got_ind(256);
            gpu_probe::memcpy(got_ind.data(), d_shfl_out, 256 * sizeof(int), gpu_probe::MemcpyKind::DeviceToHost);
            const int total_ind_shifts = kVerifyShflIters * 3;
            for (int tx = 0; tx < 256; ++tx) {
                const int lane = tx & 63;
                const int seg_base = lane & ~(w - 1);
                const int src_lane = seg_base + ((lane + total_ind_shifts) & (w - 1));
                const int base_v = h_shfl_in[static_cast<std::size_t>(src_lane)];
                const int exp_sum = 8 * base_v + 3600;
                if (got_ind[static_cast<std::size_t>(tx)] != exp_sum) {
                    total_failures++;
                }
            }
        };

        switch (w) {
            case 2: verify_one_width(p11_shuffle_dep_latency_kernel<2>, p11_shuffle_indep_tput_kernel<2>); break;
            case 4: verify_one_width(p11_shuffle_dep_latency_kernel<4>, p11_shuffle_indep_tput_kernel<4>); break;
            case 8: verify_one_width(p11_shuffle_dep_latency_kernel<8>, p11_shuffle_indep_tput_kernel<8>); break;
            case 16: verify_one_width(p11_shuffle_dep_latency_kernel<16>, p11_shuffle_indep_tput_kernel<16>); break;
            case 32: verify_one_width(p11_shuffle_dep_latency_kernel<32>, p11_shuffle_indep_tput_kernel<32>); break;
            case 64: verify_one_width(p11_shuffle_dep_latency_kernel<64>, p11_shuffle_indep_tput_kernel<64>); break;
            default: break;
        }
    }

    // 2b. Randomized complete block timing across 6 widths
    constexpr int kShflDepI1 = 4001;
    constexpr int kShflDepI2 = 24003;
    constexpr int kShfl1WI1 = 4001;
    constexpr int kShfl1WI2 = 24003;
    constexpr int kShflCUI1 = 1001;
    constexpr int kShflCUI2 = 5003;

    struct ShuffleBlockSample {
        double dep_latency_ns = 0.0;
        double dep_latency_clock64_cycles = 0.0;
        double dep_latency_reported_cycles = 0.0;
        double single_wave_cycles_per_shfl = 0.0;
        double single_wave_shfl_per_cycle = 0.0;
        double cu_shfl_per_cycle_clock64 = 0.0;
        double cu_shfl_per_cycle_reported = 0.0;
        double cu_lane_bytes_per_cycle_clock64 = 0.0;
    };

    std::vector<std::vector<ShuffleBlockSample>> shfl_samples(shfl_widths.size());
    for (auto& vec : shfl_samples) {
        vec.resize(static_cast<std::size_t>(opts.blocks));
    }

    const auto shfl_sched = gpu_probe::generate_randomized_trial_order(
        shfl_widths.size(), opts.blocks, static_cast<std::uint32_t>((opts.seed >> 12) ^ 0x33557799ULL));

    for (const auto& entry : shfl_sched) {
        const std::size_t wi = entry.condition_index;
        const int w = shfl_widths[wi];
        ShuffleBlockSample sb{};

        auto measure_width = [&](auto dep_kern, auto indep_kern) {
            std::uint64_t dep_t1 = 0, dep_t2 = 0;
            const auto dep_c1 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
                gpu_probe::launch_kernel(dep_kern, dim3(1), dim3(64), 0, stream,
                                         d_shfl_in, d_shfl_out, d_ticks, kShflDepI1, 1, 0);
            });
            gpu_probe::memcpy(&dep_t1, d_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);

            const auto dep_c2 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
                gpu_probe::launch_kernel(dep_kern, dim3(1), dim3(64), 0, stream,
                                         d_shfl_in, d_shfl_out, d_ticks, kShflDepI2, 1, 0);
            });
            gpu_probe::memcpy(&dep_t2, d_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);

            const double dep_ops = static_cast<double>((kShflDepI2 - kShflDepI1) * 15);
            sb.dep_latency_ns = ((dep_c2.device_us.median - dep_c1.device_us.median) * 1000.0) / dep_ops;
            sb.dep_latency_clock64_cycles =
                (dep_t2 > dep_t1) ? (static_cast<double>(dep_t2 - dep_t1) / dep_ops)
                                  : (sb.dep_latency_ns * measured_clock64_ghz);
            sb.dep_latency_reported_cycles = sb.dep_latency_ns * reported_clock_ghz;

            // Single-wave ILP throughput
            std::uint64_t w1_t1 = 0, w1_t2 = 0;
            const auto w1_c1 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
                gpu_probe::launch_kernel(indep_kern, dim3(1), dim3(64), 0, stream,
                                         d_shfl_in, d_shfl_out, d_ticks, kShfl1WI1, 1, 0);
            });
            gpu_probe::memcpy(&w1_t1, d_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);

            const auto w1_c2 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
                gpu_probe::launch_kernel(indep_kern, dim3(1), dim3(64), 0, stream,
                                         d_shfl_in, d_shfl_out, d_ticks, kShfl1WI2, 1, 0);
            });
            gpu_probe::memcpy(&w1_t2, d_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);

            const double w1_ops = static_cast<double>((kShfl1WI2 - kShfl1WI1) * 24);
            const double w1_ns_per_shfl = ((w1_c2.device_us.median - w1_c1.device_us.median) * 1000.0) / w1_ops;
            sb.single_wave_cycles_per_shfl =
                (w1_t2 > w1_t1) ? (static_cast<double>(w1_t2 - w1_t1) / w1_ops)
                                : (w1_ns_per_shfl * measured_clock64_ghz);
            sb.single_wave_shfl_per_cycle =
                (sb.single_wave_cycles_per_shfl > 0.0) ? (1.0 / sb.single_wave_cycles_per_shfl) : 0.0;

            // Full-CU multi-wave throughput (4 CTAs/CU * 256 threads = 16 waves/CU)
            const unsigned cu_grid = static_cast<unsigned>(cu_count * 4);
            const auto cu_c1 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
                gpu_probe::launch_kernel(indep_kern, dim3(cu_grid), dim3(256), 0, stream,
                                         d_shfl_in, d_shfl_out, d_ticks, kShflCUI1, 1, 0);
            });
            const auto cu_c2 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
                gpu_probe::launch_kernel(indep_kern, dim3(cu_grid), dim3(256), 0, stream,
                                         d_shfl_in, d_shfl_out, d_ticks, kShflCUI2, 1, 0);
            });

            const double delta_us = std::max(1.0, cu_c2.device_us.median - cu_c1.device_us.median);
            const double wave_shfls_per_cu =
                16.0 * static_cast<double>((kShflCUI2 - kShflCUI1) * 24);
            const double elapsed_clk64_cycles = delta_us * 1e3 * measured_clock64_ghz;
            const double elapsed_rep_cycles = delta_us * 1e3 * reported_clock_ghz;
            sb.cu_shfl_per_cycle_clock64 = wave_shfls_per_cu / elapsed_clk64_cycles;
            sb.cu_shfl_per_cycle_reported = wave_shfls_per_cu / elapsed_rep_cycles;
            sb.cu_lane_bytes_per_cycle_clock64 = sb.cu_shfl_per_cycle_clock64 * 64.0 * 4.0;
        };

        switch (w) {
            case 2: measure_width(p11_shuffle_dep_latency_kernel<2>, p11_shuffle_indep_tput_kernel<2>); break;
            case 4: measure_width(p11_shuffle_dep_latency_kernel<4>, p11_shuffle_indep_tput_kernel<4>); break;
            case 8: measure_width(p11_shuffle_dep_latency_kernel<8>, p11_shuffle_indep_tput_kernel<8>); break;
            case 16: measure_width(p11_shuffle_dep_latency_kernel<16>, p11_shuffle_indep_tput_kernel<16>); break;
            case 32: measure_width(p11_shuffle_dep_latency_kernel<32>, p11_shuffle_indep_tput_kernel<32>); break;
            case 64: measure_width(p11_shuffle_dep_latency_kernel<64>, p11_shuffle_indep_tput_kernel<64>); break;
            default: break;
        }
        shfl_samples[wi][static_cast<std::size_t>(entry.block_index)] = sb;
    }

    gpu_probe::free(d_shfl_out);
    gpu_probe::free(d_shfl_in);

    // =========================================================================
    // 3. FIELD 14: SHARED ACCESS PROFILE
    //    3a. Dependent pointer-chase latency (conflict-free row-Sattolo ring)
    //    3b. Streaming shared-memory BW (lds_b32 & lds_b128)
    //    3c. Bank-stride sweep {1, 2, 4, 8, 16, 32, 64} 4B-word strides
    // =========================================================================

    // 3a. Build conflict-free 16-row x 64-lane Sattolo single-cycle permutation (1024 words)
    std::vector<int> row_perm(16);
    std::iota(row_perm.begin(), row_perm.end(), 0);
    {
        std::mt19937 rng(static_cast<std::uint32_t>(opts.seed ^ 0xA5C3U));
        for (int i = 15; i > 0; --i) {
            std::uniform_int_distribution<int> dist(0, i - 1);
            const int j = dist(rng);
            std::swap(row_perm[static_cast<std::size_t>(i)], row_perm[static_cast<std::size_t>(j)]);
        }
    }
    std::vector<std::uint32_t> h_ring(1024);
    for (int r = 0; r < 16; ++r) {
        const int next_r = row_perm[static_cast<std::size_t>(r)];
        for (int lane = 0; lane < 64; ++lane) {
            h_ring[static_cast<std::size_t>(r * 64 + lane)] =
                static_cast<std::uint32_t>(next_r * 64 + lane);
        }
    }

    std::uint32_t* d_ring = gpu_probe::malloc_typed<std::uint32_t>(1024);
    std::uint32_t* d_pchase_out = gpu_probe::malloc_typed<std::uint32_t>(64);
    gpu_probe::memcpy(d_ring, h_ring.data(), 1024 * sizeof(std::uint32_t), gpu_probe::MemcpyKind::HostToDevice);

    // Verify pointer chase numerically (3 outer iters = 48 steps; 48 % 16 == 0? Use 16 steps -> 48 % 16 == 0!
    // Wait: 16 rows in ring! To test non-identity state, check that after 1 iter (16 steps) it returns to start,
    // AND let's use 17 rows? No, 15 rows (15 * 64 = 960 <= 1024)! 15 is coprime with 16 steps/iter!!
    // After 3*16 = 48 steps, 48 % 15 = 3 != 0!)
    {
        std::vector<int> row_perm15(15);
        std::iota(row_perm15.begin(), row_perm15.end(), 0);
        std::mt19937 rng15(static_cast<std::uint32_t>(opts.seed ^ 0x51F3U));
        for (int i = 14; i > 0; --i) {
            std::uniform_int_distribution<int> dist(0, i - 1);
            std::swap(row_perm15[static_cast<std::size_t>(i)],
                      row_perm15[static_cast<std::size_t>(dist(rng15))]);
        }
        for (int r = 0; r < 15; ++r) {
            const int nr = row_perm15[static_cast<std::size_t>(r)];
            for (int lane = 0; lane < 64; ++lane) {
                h_ring[static_cast<std::size_t>(r * 64 + lane)] =
                    static_cast<std::uint32_t>(nr * 64 + lane);
            }
        }
        for (int i = 15 * 64; i < 1024; ++i) {
            h_ring[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(i & 63);
        }
        gpu_probe::memcpy(d_ring, h_ring.data(), 1024 * sizeof(std::uint32_t), gpu_probe::MemcpyKind::HostToDevice);
    }

    gpu_probe::memset(d_pchase_out, 0, 64 * sizeof(std::uint32_t));
    gpu_probe::launch_kernel(p11_shared_pchase_kernel, dim3(1), dim3(64), 0, stream,
                             d_ring, d_pchase_out, d_ticks, 3, 1);
    stream.synchronize();
    {
        std::vector<std::uint32_t> got_pc(64);
        gpu_probe::memcpy(got_pc.data(), d_pchase_out, 64 * sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);
        for (int lane = 0; lane < 64; ++lane) {
            std::uint32_t ref_idx = static_cast<std::uint32_t>(lane);
            for (int step = 0; step < 3 * 16; ++step) {
                ref_idx = h_ring[ref_idx];
            }
            if (got_pc[static_cast<std::size_t>(lane)] != ref_idx) {
                total_failures++;
            }
        }
    }

    std::vector<double> pchase_ns_blocks;
    std::vector<double> pchase_clk64_blocks;
    std::vector<double> pchase_rep_blocks;
    constexpr int kPcI1 = 4000;
    constexpr int kPcI2 = 24000;
    const double pc_delta_ops = static_cast<double>((kPcI2 - kPcI1) * 16);

    for (int b = 0; b < opts.blocks; ++b) {
        std::uint64_t t1 = 0, t2 = 0;
        const auto c1 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
            gpu_probe::launch_kernel(p11_shared_pchase_kernel, dim3(1), dim3(64), 0, stream,
                                     d_ring, d_pchase_out, d_ticks, kPcI1, 0);
        });
        gpu_probe::memcpy(&t1, d_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);

        const auto c2 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
            gpu_probe::launch_kernel(p11_shared_pchase_kernel, dim3(1), dim3(64), 0, stream,
                                     d_ring, d_pchase_out, d_ticks, kPcI2, 0);
        });
        gpu_probe::memcpy(&t2, d_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);

        const double lat_ns = ((c2.device_us.median - c1.device_us.median) * 1000.0) / pc_delta_ops;
        const double lat_clk64 =
            (t2 > t1) ? (static_cast<double>(t2 - t1) / pc_delta_ops) : (lat_ns * measured_clock64_ghz);
        pchase_ns_blocks.push_back(lat_ns);
        pchase_clk64_blocks.push_back(lat_clk64);
        pchase_rep_blocks.push_back(lat_ns * reported_clock_ghz);
    }
    gpu_probe::free(d_pchase_out);
    gpu_probe::free(d_ring);

    const auto pchase_ns_stats = gpu_probe::compute_sample_stats(pchase_ns_blocks);
    const auto pchase_clk64_stats = gpu_probe::compute_sample_stats(pchase_clk64_blocks);
    const auto pchase_rep_stats = gpu_probe::compute_sample_stats(pchase_rep_blocks);

    // 3b. Streaming shared-memory bandwidth (lds_b32 & lds_b128)
    const unsigned stream_grid = static_cast<unsigned>(cu_count * 8);
    const std::size_t stream_threads = static_cast<std::size_t>(stream_grid) * 256ULL;
    float* d_stream_out = gpu_probe::malloc_typed<float>(stream_threads);

    // Numerical verification of both streaming kernels
    {
        constexpr int kVerifyStreamIters = 4;
        gpu_probe::memset(d_stream_out, 0, 256 * sizeof(float));
        gpu_probe::launch_kernel(p11_shared_stream_b32_kernel, dim3(1), dim3(256), 0, stream,
                                 d_fsrc, d_stream_out, kVerifyStreamIters, 1);
        stream.synchronize();
        std::vector<float> got32(256);
        gpu_probe::memcpy(got32.data(), d_stream_out, 256 * sizeof(float), gpu_probe::MemcpyKind::DeviceToHost);
        std::vector<double> exp32(256);
        for (unsigned tx = 0; tx < 256U; ++tx) {
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
            for (int it = 0; it < kVerifyStreamIters; ++it) {
                const unsigned base = (static_cast<unsigned>(it) * 256U + tx) & 1023U;
                for (int g = 0; g < 4; ++g) {
                    const unsigned off = (base + static_cast<unsigned>(g) * 256U) & 1023U;
                    a0 += h_fsrc[(off + 0U) & 1023U];
                    a1 += h_fsrc[(off + 64U) & 1023U];
                    a2 += h_fsrc[(off + 128U) & 1023U];
                    a3 += h_fsrc[(off + 192U) & 1023U];
                    a4 += h_fsrc[(off + 32U) & 1023U];
                    a5 += h_fsrc[(off + 96U) & 1023U];
                    a6 += h_fsrc[(off + 160U) & 1023U];
                    a7 += h_fsrc[(off + 224U) & 1023U];
                }
            }
            exp32[tx] = static_cast<double>(((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7)));
        }
        if (!gpu_probe::verify_tolerance(got32, exp32, 1e-5, 1e-5).passed) {
            total_failures++;
        }

        gpu_probe::memset(d_stream_out, 0, 256 * sizeof(float));
        gpu_probe::launch_kernel(p11_shared_stream_b128_kernel, dim3(1), dim3(256), 0, stream,
                                 d_fsrc, d_stream_out, kVerifyStreamIters, 1);
        stream.synchronize();
        std::vector<float> got128(256);
        gpu_probe::memcpy(got128.data(), d_stream_out, 256 * sizeof(float), gpu_probe::MemcpyKind::DeviceToHost);
        std::vector<double> exp128(256);
        for (unsigned tx = 0; tx < 256U; ++tx) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int it = 0; it < kVerifyStreamIters; ++it) {
                const unsigned base = (static_cast<unsigned>(it) * 64U + tx) & 255U;
                for (int g = 0; g < 16; ++g) {
                    const unsigned idx4 = ((base + static_cast<unsigned>(g) * 16U) & 255U) * 4U;
                    s0 += h_fsrc[idx4 + 0U];
                    s1 += h_fsrc[idx4 + 1U];
                    s2 += h_fsrc[idx4 + 2U];
                    s3 += h_fsrc[idx4 + 3U];
                }
            }
            exp128[tx] = static_cast<double>((s0 + s1) + (s2 + s3));
        }
        if (!gpu_probe::verify_tolerance(got128, exp128, 1e-5, 1e-5).passed) {
            total_failures++;
        }
    }

    constexpr int kStrI1 = 1000;
    constexpr int kStrI2 = 5000;
    std::vector<double> b32_bpc_clk64, b32_bpc_rep, b32_dev_gbps;
    std::vector<double> b128_bpc_clk64, b128_bpc_rep, b128_dev_gbps;

    for (int b = 0; b < opts.blocks; ++b) {
        const auto c32_1 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
            gpu_probe::launch_kernel(p11_shared_stream_b32_kernel, dim3(stream_grid), dim3(256), 0, stream,
                                     d_fsrc, d_stream_out, kStrI1, 0);
        });
        const auto c32_2 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
            gpu_probe::launch_kernel(p11_shared_stream_b32_kernel, dim3(stream_grid), dim3(256), 0, stream,
                                     d_fsrc, d_stream_out, kStrI2, 0);
        });
        const double dt32_us = std::max(1.0, c32_2.device_us.median - c32_1.device_us.median);
        const double bytes32_per_cu =
            8.0 * 256.0 * static_cast<double>(kStrI2 - kStrI1) * 32.0 * sizeof(float);
        b32_bpc_clk64.push_back(bytes32_per_cu / (dt32_us * 1e3 * measured_clock64_ghz));
        b32_bpc_rep.push_back(bytes32_per_cu / (dt32_us * 1e3 * reported_clock_ghz));
        b32_dev_gbps.push_back((bytes32_per_cu * static_cast<double>(cu_count)) / (dt32_us * 1e3));

        const auto c128_1 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
            gpu_probe::launch_kernel(p11_shared_stream_b128_kernel, dim3(stream_grid), dim3(256), 0, stream,
                                     d_fsrc, d_stream_out, kStrI1, 0);
        });
        const auto c128_2 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
            gpu_probe::launch_kernel(p11_shared_stream_b128_kernel, dim3(stream_grid), dim3(256), 0, stream,
                                     d_fsrc, d_stream_out, kStrI2, 0);
        });
        const double dt128_us = std::max(1.0, c128_2.device_us.median - c128_1.device_us.median);
        const double bytes128_per_cu =
            8.0 * 256.0 * static_cast<double>(kStrI2 - kStrI1) * 16.0 * sizeof(float4);
        b128_bpc_clk64.push_back(bytes128_per_cu / (dt128_us * 1e3 * measured_clock64_ghz));
        b128_bpc_rep.push_back(bytes128_per_cu / (dt128_us * 1e3 * reported_clock_ghz));
        b128_dev_gbps.push_back((bytes128_per_cu * static_cast<double>(cu_count)) / (dt128_us * 1e3));
    }
    gpu_probe::free(d_stream_out);

    const auto b32_bpc_clk64_st = gpu_probe::compute_sample_stats(b32_bpc_clk64);
    const auto b32_bpc_rep_st = gpu_probe::compute_sample_stats(b32_bpc_rep);
    const auto b32_gbps_st = gpu_probe::compute_sample_stats(b32_dev_gbps);
    const auto b128_bpc_clk64_st = gpu_probe::compute_sample_stats(b128_bpc_clk64);
    const auto b128_bpc_rep_st = gpu_probe::compute_sample_stats(b128_bpc_rep);
    const auto b128_gbps_st = gpu_probe::compute_sample_stats(b128_dev_gbps);

    // 3c. Bank-stride sweep {1, 2, 4, 8, 16, 32, 64} 4B-word strides
    const std::vector<int> bank_strides = {1, 2, 4, 8, 16, 32, 64};
    const std::vector<std::uint32_t> h_usrc = gpu_probe::init_deterministic_u32(4096, rseed ^ 0x77112233ULL);
    std::uint32_t* d_usrc = gpu_probe::malloc_typed<std::uint32_t>(4096);
    const unsigned bank_grid = static_cast<unsigned>(cu_count * 4);
    std::uint32_t* d_udst = gpu_probe::malloc_typed<std::uint32_t>(static_cast<std::size_t>(bank_grid) * 256ULL);
    gpu_probe::memcpy(d_usrc, h_usrc.data(), 4096 * sizeof(std::uint32_t), gpu_probe::MemcpyKind::HostToDevice);

    // Verify bank-stride kernel across EVERY stride {1, 2, 4, 8, 16, 32, 64}
    for (int sw : bank_strides) {
        constexpr int kVerifyBankIters = 5;
        gpu_probe::memset(d_udst, 0, 256 * sizeof(std::uint32_t));
        gpu_probe::launch_kernel(p11_shared_bank_stride_kernel, dim3(1), dim3(256), 0, stream,
                                 d_usrc, d_udst, d_ticks, kVerifyBankIters, sw, 1);
        stream.synchronize();
        std::vector<std::uint32_t> got_bs(256);
        gpu_probe::memcpy(got_bs.data(), d_udst, 256 * sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);
        for (unsigned tx = 0; tx < 256U; ++tx) {
            const unsigned lane = tx & 63U;
            const unsigned wave_in_cta = tx >> 6;
            const unsigned lane_base = (lane * static_cast<unsigned>(sw) + wave_in_cta * 1024U) & 4095U;
            std::uint32_t a0 = 0U, a1 = 0U, a2 = 0U, a3 = 0U;
            for (int it = 0; it < kVerifyBankIters; ++it) {
                const unsigned step_base = (lane_base + static_cast<unsigned>(it & 3) * 64U) & 4095U;
                for (int k = 0; k < 4; ++k) {
                    const unsigned off = (step_base + static_cast<unsigned>(k) * 256U) & 4095U;
                    a0 += h_usrc[(off + 0U) & 4095U];
                    a1 += h_usrc[(off + 64U) & 4095U];
                    a2 += h_usrc[(off + 128U) & 4095U];
                    a3 += h_usrc[(off + 192U) & 4095U];
                }
            }
            if (got_bs[tx] != ((a0 + a1) + (a2 + a3))) {
                total_failures++;
            }
        }
    }

    struct BankStrideSample {
        double cu_bytes_per_cycle_clock64 = 0.0;
        double cu_bytes_per_cycle_reported = 0.0;
        double device_gbps = 0.0;
        double single_wave_cycles_per_load = 0.0;
    };

    std::vector<std::vector<BankStrideSample>> bank_samples(bank_strides.size());
    for (auto& vec : bank_samples) {
        vec.resize(static_cast<std::size_t>(opts.blocks));
    }

    constexpr int kBankI1 = 1000;
    constexpr int kBankI2 = 5000;
    const auto bank_sched = gpu_probe::generate_randomized_trial_order(
        bank_strides.size(), opts.blocks, static_cast<std::uint32_t>((opts.seed >> 20) ^ 0x91827364ULL));

    for (const auto& entry : bank_sched) {
        const std::size_t si = entry.condition_index;
        const int sw = bank_strides[si];
        BankStrideSample bs{};

        // Full-CU throughput (4 CTAs/CU * 256 threads = 16 waves/CU, 16 loads/lane/iter)
        const auto cu_c1 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
            gpu_probe::launch_kernel(p11_shared_bank_stride_kernel, dim3(bank_grid), dim3(256), 0, stream,
                                     d_usrc, d_udst, d_ticks, kBankI1, sw, 0);
        });
        const auto cu_c2 = gpu_probe::measure_single_launch(stream, 1, 3, [&]() {
            gpu_probe::launch_kernel(p11_shared_bank_stride_kernel, dim3(bank_grid), dim3(256), 0, stream,
                                     d_usrc, d_udst, d_ticks, kBankI2, sw, 0);
        });
        const double dt_us = std::max(1.0, cu_c2.device_us.median - cu_c1.device_us.median);
        const double bytes_per_cu =
            4.0 * 256.0 * static_cast<double>(kBankI2 - kBankI1) * 16.0 * sizeof(std::uint32_t);
        bs.cu_bytes_per_cycle_clock64 = bytes_per_cu / (dt_us * 1e3 * measured_clock64_ghz);
        bs.cu_bytes_per_cycle_reported = bytes_per_cu / (dt_us * 1e3 * reported_clock_ghz);
        bs.device_gbps = (bytes_per_cu * static_cast<double>(cu_count)) / (dt_us * 1e3);

        // Single-wave service cycles per wave load (1 CTA, 64 threads)
        std::uint64_t w1_t1 = 0, w1_t2 = 0;
        const auto w1_c1 = gpu_probe::measure_single_launch(stream, 1, 2, [&]() {
            gpu_probe::launch_kernel(p11_shared_bank_stride_kernel, dim3(1), dim3(64), 0, stream,
                                     d_usrc, d_udst, d_ticks, kBankI1, sw, 0);
        });
        gpu_probe::memcpy(&w1_t1, d_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);

        const auto w1_c2 = gpu_probe::measure_single_launch(stream, 1, 2, [&]() {
            gpu_probe::launch_kernel(p11_shared_bank_stride_kernel, dim3(1), dim3(64), 0, stream,
                                     d_usrc, d_udst, d_ticks, kBankI2, sw, 0);
        });
        gpu_probe::memcpy(&w1_t2, d_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);

        const double w1_loads = static_cast<double>((kBankI2 - kBankI1) * 16);
        bs.single_wave_cycles_per_load =
            (w1_t2 > w1_t1)
                ? (static_cast<double>(w1_t2 - w1_t1) / w1_loads)
                : (((w1_c2.device_us.median - w1_c1.device_us.median) * 1000.0 * measured_clock64_ghz) / w1_loads);

        bank_samples[si][static_cast<std::size_t>(entry.block_index)] = bs;
    }

    gpu_probe::free(d_udst);
    gpu_probe::free(d_usrc);
    gpu_probe::free(d_fdst);
    gpu_probe::free(d_fsrc);
    gpu_probe::free(d_ticks);

    const gpu_probe::SentinelDriftReport sentinel_post = sentinel.check_drift(stream, 0.05);
    const bool all_passed = (total_failures == 0) &&
                            sentinel_pre.within_drift_budget &&
                            sentinel_post.within_drift_budget;

    // =========================================================================
    // 4. Emit JSON output
    // =========================================================================
    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p11_sync_shared");
    jw.field("device_id", opts.device);
    jw.field("all_verified", all_passed);
    jw.field("total_failures", total_failures);
    jw.field("dvfs_burn_ms", burn_ms);
    jw.field("randomized_blocks", opts.blocks);
    jw.field("measured_clock64_ghz", measured_clock64_ghz);
    jw.field("reported_shader_clock_ghz", reported_clock_ghz);
    jw.field("compute_unit_count", cu_count);

    jw.key("barrier_cost");
    jw.begin_array();
    for (const auto& cell : bar_cells) {
        std::vector<double> net_ns, net_clk64, net_rep, gross_ns, ctrl_ns;
        for (const auto& s : cell.block_samples) {
            net_ns.push_back(s.net_barrier_ns);
            net_clk64.push_back(s.net_barrier_clock64_cycles);
            net_rep.push_back(s.net_barrier_reported_cycles);
            gross_ns.push_back(s.gross_step_ns);
            ctrl_ns.push_back(s.control_step_ns);
        }
        jw.begin_object();
        jw.field("participating_waves", cell.waves);
        jw.field("block_threads", cell.waves * 64);
        jw.field("arrival_mode", cell.skewed ? "skewed" : "balanced");
        jw.field("loop_i1", kBarI1);
        jw.field("loop_i2", kBarI2);
        jw.field("unroll_barriers_per_iter", kBarUnroll);
        jw.key("net_barrier_clock64_cycles");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(net_clk64));
        jw.key("net_barrier_reported_cycles");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(net_rep));
        jw.key("net_barrier_ns");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(net_ns));
        jw.key("gross_step_ns");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(gross_ns));
        jw.key("control_step_ns");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(ctrl_ns));
        jw.end_object();
    }
    jw.end_array();

    jw.key("shuffle_cost");
    jw.begin_array();
    for (std::size_t wi = 0; wi < shfl_widths.size(); ++wi) {
        std::vector<double> dep_ns, dep_clk64, dep_rep, sw_cyc, sw_tput, cu_tput_clk64, cu_tput_rep, cu_bpc;
        for (const auto& s : shfl_samples[wi]) {
            dep_ns.push_back(s.dep_latency_ns);
            dep_clk64.push_back(s.dep_latency_clock64_cycles);
            dep_rep.push_back(s.dep_latency_reported_cycles);
            sw_cyc.push_back(s.single_wave_cycles_per_shfl);
            sw_tput.push_back(s.single_wave_shfl_per_cycle);
            cu_tput_clk64.push_back(s.cu_shfl_per_cycle_clock64);
            cu_tput_rep.push_back(s.cu_shfl_per_cycle_reported);
            cu_bpc.push_back(s.cu_lane_bytes_per_cycle_clock64);
        }
        jw.begin_object();
        jw.field("subgroup_width", shfl_widths[wi]);
        jw.key("dependent_latency_clock64_cycles");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(dep_clk64));
        jw.key("dependent_latency_reported_cycles");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(dep_rep));
        jw.key("dependent_latency_ns");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(dep_ns));
        jw.key("single_wave_cycles_per_shuffle");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(sw_cyc));
        jw.key("single_wave_shuffles_per_cycle");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(sw_tput));
        jw.key("cu_shuffles_per_cycle_clock64");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(cu_tput_clk64));
        jw.key("cu_shuffles_per_cycle_reported");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(cu_tput_rep));
        jw.key("cu_lane_bytes_per_cycle_clock64");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(cu_bpc));
        jw.end_object();
    }
    jw.end_array();

    jw.key("shared_access_profile");
    jw.begin_object();

    jw.key("pointer_chase_latency");
    jw.begin_object();
    jw.field("ring_words", 960);
    jw.field("conflict_free_row_sattolo", true);
    jw.key("latency_clock64_cycles");
    gpu_probe::write_sample_stats_json(jw, pchase_clk64_stats);
    jw.key("latency_reported_cycles");
    gpu_probe::write_sample_stats_json(jw, pchase_rep_stats);
    jw.key("latency_ns");
    gpu_probe::write_sample_stats_json(jw, pchase_ns_stats);
    jw.end_object();

    jw.key("streaming_bandwidth");
    jw.begin_object();
    jw.key("lds_b32");
    jw.begin_object();
    jw.key("bytes_per_cycle_per_cu_clock64");
    gpu_probe::write_sample_stats_json(jw, b32_bpc_clk64_st);
    jw.key("bytes_per_cycle_per_cu_reported");
    gpu_probe::write_sample_stats_json(jw, b32_bpc_rep_st);
    jw.key("device_bandwidth_gbps");
    gpu_probe::write_sample_stats_json(jw, b32_gbps_st);
    jw.end_object();
    jw.key("lds_b128");
    jw.begin_object();
    jw.key("bytes_per_cycle_per_cu_clock64");
    gpu_probe::write_sample_stats_json(jw, b128_bpc_clk64_st);
    jw.key("bytes_per_cycle_per_cu_reported");
    gpu_probe::write_sample_stats_json(jw, b128_bpc_rep_st);
    jw.key("device_bandwidth_gbps");
    gpu_probe::write_sample_stats_json(jw, b128_gbps_st);
    jw.end_object();
    jw.end_object();

    jw.key("bank_stride_sweep");
    jw.begin_array();
    const double stride1_bpc_ref =
        gpu_probe::compute_sample_stats([&]() {
            std::vector<double> v;
            for (const auto& s : bank_samples[0]) v.push_back(s.cu_bytes_per_cycle_clock64);
            return v;
        }()).median;

    for (std::size_t si = 0; si < bank_strides.size(); ++si) {
        std::vector<double> bpc_clk64, bpc_rep, gbps, w1_cyc;
        for (const auto& s : bank_samples[si]) {
            bpc_clk64.push_back(s.cu_bytes_per_cycle_clock64);
            bpc_rep.push_back(s.cu_bytes_per_cycle_reported);
            gbps.push_back(s.device_gbps);
            w1_cyc.push_back(s.single_wave_cycles_per_load);
        }
        const auto st_bpc = gpu_probe::compute_sample_stats(bpc_clk64);
        const double rel_bw = (stride1_bpc_ref > 0.0) ? (st_bpc.median / stride1_bpc_ref) : 0.0;
        const double slowdown = (st_bpc.median > 0.0) ? (stride1_bpc_ref / st_bpc.median) : 0.0;

        jw.begin_object();
        jw.field("stride_words_4b", bank_strides[si]);
        jw.field("stride_bytes", bank_strides[si] * 4);
        jw.field("relative_bw_vs_stride1", rel_bw);
        jw.field("conflict_slowdown_vs_stride1", slowdown);
        jw.key("bytes_per_cycle_per_cu_clock64");
        gpu_probe::write_sample_stats_json(jw, st_bpc);
        jw.key("bytes_per_cycle_per_cu_reported");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(bpc_rep));
        jw.key("device_bandwidth_gbps");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(gbps));
        jw.key("single_wave_cycles_per_load");
        gpu_probe::write_sample_stats_json(jw, gpu_probe::compute_sample_stats(w1_cyc));
        jw.end_object();
    }
    jw.end_array();

    jw.end_object();  // shared_access_profile

    jw.key("sentinel_pre");
    write_sentinel_json(jw, sentinel_pre);
    jw.key("sentinel_post");
    write_sentinel_json(jw, sentinel_post);

    jw.end_object();

    gpu_probe::emit_json_output(opts, jw.str());
    return all_passed ? 0 : 1;
}
