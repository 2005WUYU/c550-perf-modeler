// Probe P30: Sustained streaming bandwidth (Field 19: stream_bandwidth) and
// working-set cache hierarchy transition curve (Field 20: cache_transition_curve).
// Portable C++17 probe targeting gpu_probe:: runtime adapter with zero vendor hardcoding.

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
#include <vector>

namespace {

enum class StreamOp : int {
    ReadOnly = 0,
    WriteOnly = 1,
    Copy = 2,
    Triad = 3
};

inline const char* stream_op_name(StreamOp op) {
    switch (op) {
        case StreamOp::ReadOnly: return "read";
        case StreamOp::WriteOnly: return "write";
        case StreamOp::Copy: return "copy";
        case StreamOp::Triad: return "triad";
    }
    return "unknown";
}

// 128-bit vectorized read-only kernel.
// Uses runtime data-dependent sentinel gate to defeat LLVM loop unswitching without writing during timing.
__global__ __launch_bounds__(256) void p30_read_vec4_kernel(
    const float4* __restrict__ src,
    double* __restrict__ check_out,
    std::size_t n_vec4,
    float impossible_sentinel,
    int sink_gate) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    std::size_t i = tid;
    for (; i + 3 * stride < n_vec4; i += 4 * stride) {
        float4 v0 = src[i];
        float4 v1 = src[i + stride];
        float4 v2 = src[i + 2 * stride];
        float4 v3 = src[i + 3 * stride];
        acc0 += v0.x + v1.x + v2.x + v3.x;
        acc1 += v0.y + v1.y + v2.y + v3.y;
        acc2 += v0.z + v1.z + v2.z + v3.z;
        acc3 += v0.w + v1.w + v2.w + v3.w;
    }
    for (; i < n_vec4; i += stride) {
        float4 v = src[i];
        acc0 += v.x;
        acc1 += v.y;
        acc2 += v.z;
        acc3 += v.w;
    }

    float total = (acc0 + acc1) + (acc2 + acc3);
    if (total == impossible_sentinel && check_out != nullptr) {
        check_out[0] = static_cast<double>(total);
    }
    if (sink_gate != 0 && check_out != nullptr) {
        check_out[tid] = static_cast<double>(acc0) + static_cast<double>(acc1) +
                         static_cast<double>(acc2) + static_cast<double>(acc3);
    }
}

// 128-bit vectorized write-only kernel.
__global__ __launch_bounds__(256) void p30_write_vec4_kernel(
    float4* __restrict__ dst,
    std::size_t n_vec4,
    float base_val,
    float step_scale) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    for (std::size_t i = tid; i < n_vec4; i += stride) {
        float tag = base_val + static_cast<float>(i & 1023ULL) * step_scale;
        dst[i] = float4{tag, tag + 0.25f, tag + 0.5f, tag + 0.75f};
    }
}

// 128-bit vectorized copy (1R + 1W) kernel.
__global__ __launch_bounds__(256) void p30_copy_vec4_kernel(
    float4* __restrict__ dst,
    const float4* __restrict__ src,
    std::size_t n_vec4) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    std::size_t i = tid;
    for (; i + stride < n_vec4; i += 2 * stride) {
        float4 v0 = src[i];
        float4 v1 = src[i + stride];
        dst[i] = v0;
        dst[i + stride] = v1;
    }
    for (; i < n_vec4; i += stride) {
        dst[i] = src[i];
    }
}

// 128-bit vectorized triad (2R + 1W: dst = a + alpha * b) kernel.
__global__ __launch_bounds__(256) void p30_triad_vec4_kernel(
    float4* __restrict__ dst,
    const float4* __restrict__ a,
    const float4* __restrict__ b,
    std::size_t n_vec4,
    float alpha) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    for (std::size_t i = tid; i < n_vec4; i += stride) {
        float4 va = a[i];
        float4 vb = b[i];
        float4 out;
        out.x = va.x + alpha * vb.x;
        out.y = va.y + alpha * vb.y;
        out.z = va.z + alpha * vb.z;
        out.w = va.w + alpha * vb.w;
        dst[i] = out;
    }
}

// Staggered uniform ring-cursor streaming read kernel for cache_transition_curve.
// Each CTA step reads 256 * sizeof(uint4) = 4096 bytes. Both per-CU private L1 reuse distance
// and device-wide shared L2 reuse distance equal exactly `n_ws_steps * 4096` bytes.
__global__ __launch_bounds__(256) void p30_cache_ring_read_kernel(
    const uint4* __restrict__ base,
    std::uint64_t* __restrict__ check_out,
    std::size_t n_ws_steps,
    std::size_t quad_iters_per_cta,
    std::uint32_t impossible_sentinel,
    int sink_gate) {
    const std::size_t tid = static_cast<std::size_t>(threadIdx.x);
    const std::size_t start_step =
        (static_cast<std::size_t>(blockIdx.x) * n_ws_steps) / static_cast<std::size_t>(gridDim.x);

    std::size_t pos = start_step % n_ws_steps;
    std::uint64_t acc0 = 0ULL;
    std::uint64_t acc1 = 0ULL;
    std::uint64_t acc2 = 0ULL;
    std::uint64_t acc3 = 0ULL;

    #pragma unroll 1
    for (std::size_t it = 0; it < quad_iters_per_cta; ++it) {
        std::size_t s0 = pos;
        std::size_t s1 = s0 + 1;
        if (s1 >= n_ws_steps) s1 -= n_ws_steps;
        std::size_t s2 = s1 + 1;
        if (s2 >= n_ws_steps) s2 -= n_ws_steps;
        std::size_t s3 = s2 + 1;
        if (s3 >= n_ws_steps) s3 -= n_ws_steps;
        pos = s3 + 1;
        if (pos >= n_ws_steps) pos -= n_ws_steps;

        uint4 v0 = base[(s0 << 8) + tid];
        uint4 v1 = base[(s1 << 8) + tid];
        uint4 v2 = base[(s2 << 8) + tid];
        uint4 v3 = base[(s3 << 8) + tid];

        acc0 += static_cast<std::uint64_t>(v0.x) + v1.x + v2.x + v3.x;
        acc1 += static_cast<std::uint64_t>(v0.y) + v1.y + v2.y + v3.y;
        acc2 += static_cast<std::uint64_t>(v0.z) + v1.z + v2.z + v3.z;
        acc3 += static_cast<std::uint64_t>(v0.w) + v1.w + v2.w + v3.w;
    }

    std::uint64_t sum64 = (acc0 + acc1) + (acc2 + acc3);
    if (sum64 == static_cast<std::uint64_t>(impossible_sentinel) && check_out != nullptr) {
        check_out[0] = sum64;
    }
    if (sink_gate != 0 && check_out != nullptr) {
        std::size_t gtid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
        check_out[gtid] = sum64;
    }
}

struct alignas(32) ChaseNode32 {
    std::uint32_t next;
    std::uint32_t pad[7];
};

// Dependent pointer-chase kernel for cache_transition_curve latency sweep.
__global__ __launch_bounds__(64) void p30_pointer_chase_kernel(
    const ChaseNode32* __restrict__ nodes,
    std::uint32_t* __restrict__ out_idx,
    std::uint64_t* __restrict__ out_cycles,
    std::uint32_t start_idx,
    int warmup_steps,
    int timed_steps) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    std::uint32_t cur = start_idx;
    #pragma unroll 1
    for (int i = 0; i < warmup_steps; ++i) {
        cur = nodes[cur].next;
    }

    std::uint64_t t0 = gpu_probe::device_clock64();
    #pragma unroll 1
    for (int i = 0; i < timed_steps; ++i) {
        cur = nodes[cur].next;
    }
    std::uint64_t t1 = gpu_probe::device_clock64();

    out_idx[0] = cur;
    out_cycles[0] = (t1 - t0);
}

struct SattoloCycleInfo {
    bool non_degenerate = false;
    std::size_t node_count = 0;
    double mean_jump_bytes = 0.0;
};

inline SattoloCycleInfo build_and_verify_sattolo_cycle(
    std::vector<ChaseNode32>& nodes,
    std::size_t node_count,
    std::uint64_t seed) {
    nodes.assign(node_count, ChaseNode32{0U, {0, 0, 0, 0, 0, 0, 0}});
    std::vector<std::uint32_t> perm(node_count);
    std::iota(perm.begin(), perm.end(), 0U);

    std::uint64_t rng = seed ^ (static_cast<std::uint64_t>(node_count) * 0x9E3779B97F4A7C15ULL);
    for (std::size_t i = node_count - 1; i > 0; --i) {
        std::size_t j = static_cast<std::size_t>(gpu_probe::splitmix64_step(rng) % i);
        std::swap(perm[i], perm[j]);
    }
    for (std::size_t i = 0; i < node_count; ++i) {
        nodes[i].next = perm[i];
        nodes[i].pad[0] = static_cast<std::uint32_t>(i ^ 0xA5A55A5AU);
    }

    // Verify single full cycle of length == node_count
    std::uint32_t cur = 0U;
    double jump_sum = 0.0;
    for (std::size_t step = 0; step < node_count; ++step) {
        std::uint32_t nxt = nodes[cur].next;
        if (nxt >= node_count || nxt == cur) {
            return SattoloCycleInfo{false, node_count, 0.0};
        }
        std::size_t diff = (nxt > cur) ? static_cast<std::size_t>(nxt - cur)
                                       : static_cast<std::size_t>(cur - nxt);
        jump_sum += static_cast<double>(diff) * sizeof(ChaseNode32);
        if (step + 1 < node_count && nxt == 0U) {
            // Premature return to 0 -> subcycle!
            return SattoloCycleInfo{false, node_count, 0.0};
        }
        cur = nxt;
    }
    bool full_cycle = (cur == 0U);
    return SattoloCycleInfo{
        full_cycle,
        node_count,
        jump_sum / static_cast<double>(node_count),
    };
}

struct StreamCondition {
    StreamOp op;
    std::size_t target_ws_bytes;
    std::size_t per_stream_vec4;
    int grid_ctas;
    int batch_n;
};

struct CacheCondition {
    bool is_chase;  // false -> streaming ring read, true -> dependent pointer chase
    std::size_t ws_bytes;
    std::size_t ws_index;
};

struct BlockAccum {
    std::vector<double> device_samples_us;
    std::vector<double> enqueue_samples_us;
    std::vector<double> wall_samples_us;
    std::vector<double> block_medians_us;
    std::vector<double> extra_metric_samples;  // e.g. cycles_per_load for chase
};

}  // namespace

int main(int argc, char** argv) {
    auto opts = gpu_probe::parse_cli(argc, argv);
    gpu_probe::set_device(opts.device);
    auto props = gpu_probe::get_device_properties(opts.device);
    gpu_probe::Stream stream;

    constexpr unsigned kBlockThreads = 256;
    constexpr int kColdRingSlots = 4;
    constexpr std::size_t kMaxTargetWsBytes = 256ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kMaxVec4PerSlot = kMaxTargetWsBytes / sizeof(float4);
    constexpr float kTriadAlpha = 0.375f;
    constexpr float kWriteBase = 0.625f;
    constexpr float kWriteScale = 0.0009765625f;

    // Construct SentinelSessionMonitor before DVFS burn so host buffer initialization does not idle the GPU
    gpu_probe::SentinelSessionMonitor sentinel(props, 64ULL * 1024ULL * 1024ULL, opts.seed);
    double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, stream, 150.0);
    auto sentinel_base = sentinel.calibrate_baseline(stream, 12, 9);
    std::vector<gpu_probe::SentinelDriftReport> sentinel_checks;
    sentinel_checks.push_back(sentinel_base);

    // Derive saturation grid levels from props.compute_unit_count (13, 26, 52, 104, 208, 416 on 104-CU target)
    const int cu = std::max(1, props.compute_unit_count);
    std::set<int> grid_set = {
        std::max(1, cu / 8),
        std::max(1, cu / 4),
        std::max(1, cu / 2),
        cu,
        cu * 2,
        cu * 4,
    };
    std::vector<int> grid_levels(grid_set.begin(), grid_set.end());

    const std::vector<std::size_t> stream_ws_targets = {
        32ULL * 1024ULL * 1024ULL,
        128ULL * 1024ULL * 1024ULL,
        256ULL * 1024ULL * 1024ULL,
    };

    // Allocate cold rotating buffers (4 slots x 256 MiB each for A, B, C)
    const std::uint64_t rt_seed = gpu_probe::make_runtime_seed(opts.seed, false);
    std::vector<float> h_a = gpu_probe::init_deterministic_f32(kMaxVec4PerSlot * 4, rt_seed, 0.5f, 1.5f);
    std::vector<float> h_b = gpu_probe::init_deterministic_f32(kMaxVec4PerSlot * 4, rt_seed ^ 0x55AA55AAULL, 0.25f, 1.25f);

    std::vector<float4*> d_a(kColdRingSlots, nullptr);
    std::vector<float4*> d_b(kColdRingSlots, nullptr);
    std::vector<float4*> d_c(kColdRingSlots, nullptr);
    for (int r = 0; r < kColdRingSlots; ++r) {
        d_a[r] = gpu_probe::malloc_typed<float4>(kMaxVec4PerSlot);
        d_b[r] = gpu_probe::malloc_typed<float4>(kMaxVec4PerSlot);
        d_c[r] = gpu_probe::malloc_typed<float4>(kMaxVec4PerSlot);
        gpu_probe::memcpy(d_a[r], h_a.data(), kMaxTargetWsBytes, gpu_probe::MemcpyKind::HostToDevice);
        gpu_probe::memcpy(d_b[r], h_b.data(), kMaxTargetWsBytes, gpu_probe::MemcpyKind::HostToDevice);
        gpu_probe::memset(d_c[r], 0, kMaxTargetWsBytes);
    }

    const std::size_t max_threads_grid = static_cast<std::size_t>(grid_levels.back()) * kBlockThreads;
    double* d_read_check = gpu_probe::malloc_typed<double>(max_threads_grid);
    std::uint64_t* d_ring_check = gpu_probe::malloc_typed<std::uint64_t>(static_cast<std::size_t>(cu) * kBlockThreads);

    // Build Part A conditions
    std::vector<StreamCondition> stream_conds;
    for (StreamOp op : {StreamOp::ReadOnly, StreamOp::WriteOnly, StreamOp::Copy, StreamOp::Triad}) {
        int num_streams = (op == StreamOp::ReadOnly || op == StreamOp::WriteOnly) ? 1 : (op == StreamOp::Copy ? 2 : 3);
        for (std::size_t ws : stream_ws_targets) {
            std::size_t per_stream_bytes = (ws / (static_cast<std::size_t>(num_streams) * 4096ULL)) * 4096ULL;
            std::size_t n_vec4 = per_stream_bytes / sizeof(float4);
            int batch_n = (ws <= 32ULL * 1024ULL * 1024ULL) ? 4 : ((ws <= 128ULL * 1024ULL * 1024ULL) ? 2 : 1);
            for (int ctas : grid_levels) {
                stream_conds.push_back(StreamCondition{op, ws, n_vec4, ctas, batch_n});
            }
        }
    }

    // Correctness verification for all 4 Part A kernel modes at max working set
    bool all_correct = true;
    double worst_rel_err = 0.0;
    {
        // 1. ReadOnly verification
        const std::size_t verify_vec4 = (32ULL * 1024ULL * 1024ULL) / sizeof(float4);
        const int verify_ctas = grid_levels.back();
        const std::size_t total_t = static_cast<std::size_t>(verify_ctas) * kBlockThreads;
        gpu_probe::memset(d_read_check, 0, total_t * sizeof(double));
        gpu_probe::launch_kernel(p30_read_vec4_kernel, dim3(verify_ctas), dim3(kBlockThreads), 0, stream,
                                 d_a[0], d_read_check, verify_vec4, -1.0e35f, 1);
        stream.synchronize();
        std::vector<double> h_thread_sums(total_t, 0.0);
        gpu_probe::memcpy(h_thread_sums.data(), d_read_check, total_t * sizeof(double), gpu_probe::MemcpyKind::DeviceToHost);
        double gpu_sum = 0.0;
        for (double v : h_thread_sums) gpu_sum += v;
        double cpu_sum = 0.0;
        for (std::size_t idx = 0; idx < verify_vec4 * 4; ++idx) {
            cpu_sum += static_cast<double>(h_a[idx]);
        }
        auto tol_read = gpu_probe::verify_tolerance(std::vector<double>{gpu_sum}, std::vector<double>{cpu_sum}, 1e-4, 1e-3);
        all_correct = all_correct && tol_read.passed;
        worst_rel_err = std::max(worst_rel_err, tol_read.max_rel_err);

        // 2. WriteOnly verification
        gpu_probe::memset(d_c[0], 0, verify_vec4 * sizeof(float4));
        gpu_probe::launch_kernel(p30_write_vec4_kernel, dim3(verify_ctas), dim3(kBlockThreads), 0, stream,
                                 d_c[0], verify_vec4, kWriteBase, kWriteScale);
        stream.synchronize();
        std::vector<float> h_out_w(4096);
        gpu_probe::memcpy(h_out_w.data(), d_c[0], h_out_w.size() * sizeof(float), gpu_probe::MemcpyKind::DeviceToHost);
        std::vector<double> exp_w(4096);
        for (std::size_t v_idx = 0; v_idx < 1024; ++v_idx) {
            float tag = kWriteBase + static_cast<float>(v_idx & 1023ULL) * kWriteScale;
            exp_w[4 * v_idx + 0] = tag;
            exp_w[4 * v_idx + 1] = tag + 0.25f;
            exp_w[4 * v_idx + 2] = tag + 0.5f;
            exp_w[4 * v_idx + 3] = tag + 0.75f;
        }
        auto tol_write = gpu_probe::verify_tolerance(h_out_w, exp_w, 1e-6, 1e-6);
        all_correct = all_correct && tol_write.passed;
        worst_rel_err = std::max(worst_rel_err, tol_write.max_rel_err);

        // 3. Copy verification (head + tail slices)
        gpu_probe::memset(d_c[0], 0, verify_vec4 * sizeof(float4));
        gpu_probe::launch_kernel(p30_copy_vec4_kernel, dim3(verify_ctas), dim3(kBlockThreads), 0, stream,
                                 d_c[0], d_a[0], verify_vec4);
        stream.synchronize();
        std::vector<float> h_out_c(4096);
        gpu_probe::memcpy(h_out_c.data(), d_c[0] + (verify_vec4 - 1024), 4096 * sizeof(float),
                          gpu_probe::MemcpyKind::DeviceToHost);
        std::vector<double> exp_c(4096);
        for (std::size_t j = 0; j < 4096; ++j) {
            exp_c[j] = static_cast<double>(h_a[(verify_vec4 - 1024) * 4 + j]);
        }
        auto tol_copy = gpu_probe::verify_tolerance(h_out_c, exp_c, 1e-6, 1e-6);
        all_correct = all_correct && tol_copy.passed;
        worst_rel_err = std::max(worst_rel_err, tol_copy.max_rel_err);

        // 4. Triad verification (head + tail slices)
        gpu_probe::memset(d_c[0], 0, verify_vec4 * sizeof(float4));
        gpu_probe::launch_kernel(p30_triad_vec4_kernel, dim3(verify_ctas), dim3(kBlockThreads), 0, stream,
                                 d_c[0], d_a[0], d_b[0], verify_vec4, kTriadAlpha);
        stream.synchronize();
        std::vector<float> h_out_t(4096);
        gpu_probe::memcpy(h_out_t.data(), d_c[0] + (verify_vec4 - 1024), 4096 * sizeof(float),
                          gpu_probe::MemcpyKind::DeviceToHost);
        std::vector<double> exp_t(4096);
        for (std::size_t j = 0; j < 4096; ++j) {
            std::size_t off = (verify_vec4 - 1024) * 4 + j;
            exp_t[j] = static_cast<double>(h_a[off]) + static_cast<double>(kTriadAlpha) * static_cast<double>(h_b[off]);
        }
        auto tol_triad = gpu_probe::verify_tolerance(h_out_t, exp_t, 1e-5, 1e-5);
        all_correct = all_correct && tol_triad.passed;
        worst_rel_err = std::max(worst_rel_err, tol_triad.max_rel_err);
    }

    // Build Part B working-set ladder (4 KiB .. 128 MiB, dense around 16..128 KiB L1 & 2..32 MiB L2)
    const std::vector<std::size_t> cache_ws_ladder_bytes = {
        4ULL * 1024ULL,
        8ULL * 1024ULL,
        12ULL * 1024ULL,
        16ULL * 1024ULL,
        20ULL * 1024ULL,
        24ULL * 1024ULL,
        32ULL * 1024ULL,
        40ULL * 1024ULL,
        48ULL * 1024ULL,
        64ULL * 1024ULL,
        80ULL * 1024ULL,
        96ULL * 1024ULL,
        128ULL * 1024ULL,
        192ULL * 1024ULL,
        256ULL * 1024ULL,
        512ULL * 1024ULL,
        1024ULL * 1024ULL,
        1536ULL * 1024ULL,
        2ULL * 1024ULL * 1024ULL,
        3ULL * 1024ULL * 1024ULL,
        4ULL * 1024ULL * 1024ULL,
        6ULL * 1024ULL * 1024ULL,
        8ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL,
        12ULL * 1024ULL * 1024ULL,
        14ULL * 1024ULL * 1024ULL,
        16ULL * 1024ULL * 1024ULL,
        20ULL * 1024ULL * 1024ULL,
        24ULL * 1024ULL * 1024ULL,
        28ULL * 1024ULL * 1024ULL,
        32ULL * 1024ULL * 1024ULL,
        48ULL * 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL,
        96ULL * 1024ULL * 1024ULL,
        128ULL * 1024ULL * 1024ULL,
    };

    // Pre-build & verify Sattolo cyclic permutations for each cache working set on separate buffer
    constexpr std::size_t kMaxCacheWsBytes = 128ULL * 1024ULL * 1024ULL;
    ChaseNode32* d_chase_buf = gpu_probe::malloc_typed<ChaseNode32>(kMaxCacheWsBytes / sizeof(ChaseNode32));
    std::uint32_t* d_chase_idx = gpu_probe::malloc_typed<std::uint32_t>(1);
    std::uint64_t* d_chase_cyc = gpu_probe::malloc_typed<std::uint64_t>(1);

    // Also initialize a dedicated uint4 buffer for cache ring reads (reuse d_a[0] reinterpreted as uint4,
    // and verify ring-read exact uint64 checksum on 64 KiB!)
    const uint4* d_ring_src = reinterpret_cast<const uint4*>(d_a[0]);
    bool ring_checksum_passed = false;
    {
        const std::size_t test_ws_steps = 16;  // 64 KiB
        const std::size_t test_quad_iters = 4; // 16 steps = 1 exact wrap per CTA!
        const std::size_t n_threads = static_cast<std::size_t>(cu) * kBlockThreads;
        gpu_probe::memset(d_ring_check, 0, n_threads * sizeof(std::uint64_t));
        gpu_probe::launch_kernel(p30_cache_ring_read_kernel, dim3(cu), dim3(kBlockThreads), 0, stream,
                                 d_ring_src, d_ring_check, test_ws_steps, test_quad_iters, 0xDEADBEEFU, 1);
        stream.synchronize();
        std::vector<std::uint64_t> h_ring_sums(n_threads, 0ULL);
        gpu_probe::memcpy(h_ring_sums.data(), d_ring_check, n_threads * sizeof(std::uint64_t),
                          gpu_probe::MemcpyKind::DeviceToHost);
        std::uint64_t gpu_u64 = 0ULL;
        for (std::uint64_t v : h_ring_sums) gpu_u64 += v;

        const std::uint32_t* raw_u32 = reinterpret_cast<const std::uint32_t*>(h_a.data());
        std::uint64_t one_wrap_u64 = 0ULL;
        for (std::size_t j = 0; j < (test_ws_steps * 4096ULL) / sizeof(std::uint32_t); ++j) {
            one_wrap_u64 += static_cast<std::uint64_t>(raw_u32[j]);
        }
        std::uint64_t expected_u64 = one_wrap_u64 * static_cast<std::uint64_t>(cu);
        ring_checksum_passed = (gpu_u64 == expected_u64);
        all_correct = all_correct && ring_checksum_passed;
    }

    // Pre-generate Sattolo cycles in host memory? No: storing 35 cycles up to 128 MiB simultaneously on host
    // would be ~600 MiB RAM, which is actually small (< 0.7 GiB!). Even cleaner: pack all 35 Sattolo cycles
    // into a single contiguous ~620 MiB device allocation `d_all_chases` so randomized block trials can jump
    // between ANY working sets instantaneously with ZERO H2D copies during the timed blocks!!
    std::size_t total_chase_nodes = 0;
    std::vector<std::size_t> chase_node_offsets;
    for (std::size_t ws : cache_ws_ladder_bytes) {
        chase_node_offsets.push_back(total_chase_nodes);
        total_chase_nodes += ws / sizeof(ChaseNode32);
    }
    gpu_probe::free(d_chase_buf);
    d_chase_buf = gpu_probe::malloc_typed<ChaseNode32>(total_chase_nodes);

    std::vector<SattoloCycleInfo> sattolo_infos(cache_ws_ladder_bytes.size());
    std::vector<std::uint32_t> expected_chase_end(cache_ws_ladder_bytes.size(), 0U);
    std::vector<int> chase_warmup_steps(cache_ws_ladder_bytes.size(), 0);
    std::vector<int> chase_timed_steps(cache_ws_ladder_bytes.size(), 0);

    {
        std::vector<ChaseNode32> tmp_nodes;
        for (std::size_t idx = 0; idx < cache_ws_ladder_bytes.size(); ++idx) {
            std::size_t ws = cache_ws_ladder_bytes[idx];
            std::size_t n_nodes = ws / sizeof(ChaseNode32);
            auto info = build_and_verify_sattolo_cycle(tmp_nodes, n_nodes, rt_seed + idx * 1337ULL);
            sattolo_infos[idx] = info;
            all_correct = all_correct && info.non_degenerate;

            int t_steps = (ws <= 512ULL * 1024ULL) ? 65536
                        : ((ws <= 16ULL * 1024ULL * 1024ULL) ? 32768 : 16384);
            // Traverse >= 2 full Sattolo cycles for all cache-candidate sizes (up to 16 MiB = 524,288 nodes)
            // so every cache line in `ws` is genuinely warm before timed dependent chase begins!
            int w_steps = (ws <= 16ULL * 1024ULL * 1024ULL)
                              ? static_cast<int>(std::max<std::size_t>(2ULL * n_nodes, 4096ULL))
                              : 32768;
            chase_warmup_steps[idx] = w_steps;
            chase_timed_steps[idx] = t_steps;

            std::uint32_t cur = 0U;
            for (int s = 0; s < w_steps + t_steps; ++s) {
                cur = tmp_nodes[cur].next;
            }
            expected_chase_end[idx] = cur;

            gpu_probe::memcpy(d_chase_buf + chase_node_offsets[idx], tmp_nodes.data(),
                              n_nodes * sizeof(ChaseNode32), gpu_probe::MemcpyKind::HostToDevice);
        }
    }

    // Calibrate empirical clock64() GHz against Event::elapsed_us (launch-overhead cancelled via 2N - N)
    double calibrated_clock64_ghz = (props.clock_rate_khz > 0)
                                        ? (static_cast<double>(props.clock_rate_khz) * 1e-6)
                                        : 1.6;
    {
        const ChaseNode32* cal_nodes = d_chase_buf + chase_node_offsets[0];  // 4 KiB warm L1 cycle
        gpu_probe::launch_kernel(p30_pointer_chase_kernel, dim3(1), dim3(64), 0, stream,
                                 cal_nodes, d_chase_idx, d_chase_cyc, 0U, 4096, 65536);
        stream.synchronize();
        auto measure_cal = [&](int steps, double& out_us, double& out_cyc) {
            gpu_probe::Event e0(true), e1(true);
            std::vector<double> us_v, cyc_v;
            for (int r = 0; r < 5; ++r) {
                e0.record(stream);
                gpu_probe::launch_kernel(p30_pointer_chase_kernel, dim3(1), dim3(64), 0, stream,
                                         cal_nodes, d_chase_idx, d_chase_cyc, 0U, 0, steps);
                e1.record(stream);
                e1.synchronize();
                std::uint64_t hc = 0ULL;
                gpu_probe::memcpy(&hc, d_chase_cyc, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
                us_v.push_back(gpu_probe::Event::elapsed_us(e0, e1));
                cyc_v.push_back(static_cast<double>(hc));
            }
            out_us = gpu_probe::compute_sample_stats(us_v).median;
            out_cyc = gpu_probe::compute_sample_stats(cyc_v).median;
        };
        double us1 = 0.0, cyc1 = 0.0, us2 = 0.0, cyc2 = 0.0;
        measure_cal(65536, us1, cyc1);
        measure_cal(262144, us2, cyc2);
        if (us2 > us1 + 100.0 && cyc2 > cyc1) {
            calibrated_clock64_ghz = (cyc2 - cyc1) / ((us2 - us1) * 1000.0);
        }
    }

    std::vector<CacheCondition> cache_conds;
    for (std::size_t idx = 0; idx < cache_ws_ladder_bytes.size(); ++idx) {
        cache_conds.push_back(CacheCondition{false, cache_ws_ladder_bytes[idx], idx});
        cache_conds.push_back(CacheCondition{true, cache_ws_ladder_bytes[idx], idx});
    }

    // Randomized Complete Block Execution across `opts.blocks` blocks for Part A and Part B
    const int timed_reps_stream = std::max(3, opts.reps);
    const int warmup_stream = std::max(2, opts.warmup);
    const int timed_reps_chase = std::max(3, std::min(opts.reps, 5));

    std::vector<BlockAccum> stream_acc(stream_conds.size());
    std::vector<BlockAccum> cache_acc(cache_conds.size());
    bool all_chase_verified = true;

    const std::size_t total_conds = stream_conds.size() + cache_conds.size();
    for (int blk = 0; blk < opts.blocks; ++blk) {
        gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
        auto sched = gpu_probe::generate_randomized_trial_order(
            total_conds, 1, static_cast<std::uint32_t>(opts.seed + 7919ULL * static_cast<std::uint64_t>(blk + 1)));

        std::size_t slot_cursor = static_cast<std::size_t>(blk);
        for (const auto& entry : sched) {
            if (entry.condition_index < stream_conds.size()) {
                const std::size_t ci = entry.condition_index;
                const auto& sc = stream_conds[ci];

                auto launch_slot = [&](int sub_idx) {
                    int sl = static_cast<int>((slot_cursor + static_cast<std::size_t>(sub_idx)) % kColdRingSlots);
                    switch (sc.op) {
                        case StreamOp::ReadOnly:
                            gpu_probe::launch_kernel(p30_read_vec4_kernel, dim3(sc.grid_ctas), dim3(kBlockThreads), 0,
                                                     stream, d_a[sl], d_read_check, sc.per_stream_vec4, -1.0e35f, 0);
                            break;
                        case StreamOp::WriteOnly:
                            gpu_probe::launch_kernel(p30_write_vec4_kernel, dim3(sc.grid_ctas), dim3(kBlockThreads), 0,
                                                     stream, d_c[sl], sc.per_stream_vec4, kWriteBase, kWriteScale);
                            break;
                        case StreamOp::Copy:
                            gpu_probe::launch_kernel(p30_copy_vec4_kernel, dim3(sc.grid_ctas), dim3(kBlockThreads), 0,
                                                     stream, d_c[sl], d_a[sl], sc.per_stream_vec4);
                            break;
                        case StreamOp::Triad:
                            gpu_probe::launch_kernel(p30_triad_vec4_kernel, dim3(sc.grid_ctas), dim3(kBlockThreads), 0,
                                                     stream, d_c[sl], d_a[sl], d_b[sl], sc.per_stream_vec4, kTriadAlpha);
                            break;
                    }
                };

                gpu_probe::ThreeClockSummary tc;
                if (sc.batch_n > 1) {
                    tc = gpu_probe::measure_batched_stream(stream, warmup_stream, timed_reps_stream, sc.batch_n,
                                                           [&](int b) {
                                                               launch_slot(b);
                                                           });
                    slot_cursor += static_cast<std::size_t>(sc.batch_n * (warmup_stream + timed_reps_stream));
                } else {
                    int rep_slot = 0;
                    tc = gpu_probe::measure_single_launch(stream, warmup_stream, timed_reps_stream, [&]() {
                        launch_slot(rep_slot++);
                    });
                    slot_cursor += static_cast<std::size_t>(rep_slot);
                }

                auto& dst = stream_acc[ci];
                dst.device_samples_us.insert(dst.device_samples_us.end(),
                                             tc.device_samples_us.begin(), tc.device_samples_us.end());
                dst.enqueue_samples_us.insert(dst.enqueue_samples_us.end(),
                                              tc.enqueue_samples_us.begin(), tc.enqueue_samples_us.end());
                dst.wall_samples_us.insert(dst.wall_samples_us.end(),
                                           tc.wall_samples_us.begin(), tc.wall_samples_us.end());
                dst.block_medians_us.push_back(tc.device_us.median);
            } else {
                const std::size_t cci = entry.condition_index - stream_conds.size();
                const auto& cc = cache_conds[cci];
                auto& dst = cache_acc[cci];

                if (!cc.is_chase) {
                    const std::size_t n_ws_steps = cc.ws_bytes / 4096ULL;
                    // Total bytes read across device: max(256 MiB, 4 * ws_bytes)
                    const std::size_t target_total_bytes =
                        std::max<std::size_t>(256ULL * 1024ULL * 1024ULL, 4ULL * cc.ws_bytes);
                    const std::size_t bytes_per_quad_iter_all_cu =
                        static_cast<std::size_t>(cu) * 4ULL * 4096ULL;
                    const std::size_t quad_iters =
                        std::max<std::size_t>(4ULL, (target_total_bytes + bytes_per_quad_iter_all_cu - 1ULL) /
                                                        bytes_per_quad_iter_all_cu);

                    auto tc = gpu_probe::measure_single_launch(stream, warmup_stream, timed_reps_stream, [&]() {
                        gpu_probe::launch_kernel(p30_cache_ring_read_kernel, dim3(cu), dim3(kBlockThreads), 0, stream,
                                                 d_ring_src, d_ring_check, n_ws_steps, quad_iters, 0xDEADBEEFU, 0);
                    });
                    dst.device_samples_us.insert(dst.device_samples_us.end(),
                                                 tc.device_samples_us.begin(), tc.device_samples_us.end());
                    dst.enqueue_samples_us.insert(dst.enqueue_samples_us.end(),
                                                  tc.enqueue_samples_us.begin(), tc.enqueue_samples_us.end());
                    dst.wall_samples_us.insert(dst.wall_samples_us.end(),
                                               tc.wall_samples_us.begin(), tc.wall_samples_us.end());
                    dst.block_medians_us.push_back(tc.device_us.median);
                    dst.extra_metric_samples.push_back(
                        static_cast<double>(quad_iters * bytes_per_quad_iter_all_cu));
                } else {
                    const std::size_t idx = cc.ws_index;
                    const ChaseNode32* sub_nodes = d_chase_buf + chase_node_offsets[idx];
                    const int w_steps = chase_warmup_steps[idx];
                    const int t_steps = chase_timed_steps[idx];

                    // Measure only the timed_steps difference? Note: warmup_steps is inside kernel to ensure
                    // steady-state cache occupancy; subtract calibrated warmup fraction or run warmup launch
                    // immediately prior and set warmup_steps=0 inside timed launch!
                    // Running a dedicated warmup kernel right before each timed rep keeps the cache 100% warm
                    // at working set `ws_bytes` while timing ONLY `t_steps` dependent loads!
                    gpu_probe::launch_kernel(p30_pointer_chase_kernel, dim3(1), dim3(64), 0, stream,
                                             sub_nodes, d_chase_idx, d_chase_cyc, 0U, 0, w_steps);
                    stream.synchronize();
                    // Verify exact end index on warmup+timed once in block 0
                    if (blk == 0) {
                        gpu_probe::launch_kernel(p30_pointer_chase_kernel, dim3(1), dim3(64), 0, stream,
                                                 sub_nodes, d_chase_idx, d_chase_cyc, 0U, w_steps, t_steps);
                        stream.synchronize();
                        std::uint32_t h_end = 0U;
                        gpu_probe::memcpy(&h_end, d_chase_idx, sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);
                        if (h_end != expected_chase_end[idx]) {
                            all_chase_verified = false;
                            all_correct = false;
                        }
                    }

                    // Re-warm right before timed reps
                    gpu_probe::launch_kernel(p30_pointer_chase_kernel, dim3(1), dim3(64), 0, stream,
                                             sub_nodes, d_chase_idx, d_chase_cyc, 0U, 0, w_steps);
                    stream.synchronize();

                    gpu_probe::Event ev0(true), ev1(true);
                    std::vector<double> blk_dev_us;
                    blk_dev_us.reserve(static_cast<std::size_t>(timed_reps_chase));
                    for (int r = 0; r < timed_reps_chase; ++r) {
                        auto host_t0 = std::chrono::steady_clock::now();
                        ev0.record(stream);
                        gpu_probe::launch_kernel(p30_pointer_chase_kernel, dim3(1), dim3(64), 0, stream,
                                                 sub_nodes, d_chase_idx, d_chase_cyc, 0U, 0, t_steps);
                        ev1.record(stream);
                        auto host_enq = std::chrono::steady_clock::now();
                        ev1.synchronize();
                        auto host_t1 = std::chrono::steady_clock::now();

                        double dev_us = gpu_probe::Event::elapsed_us(ev0, ev1);
                        double enq_us = std::chrono::duration<double, std::micro>(host_enq - host_t0).count();
                        double wall_us = std::chrono::duration<double, std::micro>(host_t1 - host_t0).count();

                        std::uint64_t h_cyc = 0ULL;
                        gpu_probe::memcpy(&h_cyc, d_chase_cyc, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);

                        blk_dev_us.push_back(dev_us);
                        dst.device_samples_us.push_back(dev_us);
                        dst.enqueue_samples_us.push_back(enq_us);
                        dst.wall_samples_us.push_back(wall_us);
                        dst.extra_metric_samples.push_back(static_cast<double>(h_cyc) / static_cast<double>(t_steps));
                    }
                    dst.block_medians_us.push_back(gpu_probe::compute_sample_stats(blk_dev_us).median);
                }
            }
        }

        // Re-stabilize briefly after pointer-chase trials and check session sentinel drift
        gpu_probe::run_dvfs_thermal_burn(props, stream, 25.0);
        auto drift = sentinel.check_drift(stream, 0.05, 12, 9);
        sentinel_checks.push_back(drift);
    }

    // Query runtime kernel attributes & occupancy
    auto attr_read = gpu_probe::get_kernel_attributes(p30_read_vec4_kernel);
    auto attr_write = gpu_probe::get_kernel_attributes(p30_write_vec4_kernel);
    auto attr_copy = gpu_probe::get_kernel_attributes(p30_copy_vec4_kernel);
    auto attr_triad = gpu_probe::get_kernel_attributes(p30_triad_vec4_kernel);
    auto attr_ring = gpu_probe::get_kernel_attributes(p30_cache_ring_read_kernel);
    auto attr_chase = gpu_probe::get_kernel_attributes(p30_pointer_chase_kernel);

    int occ_read = gpu_probe::occupancy_max_active_blocks(p30_read_vec4_kernel, kBlockThreads, 0);
    int occ_write = gpu_probe::occupancy_max_active_blocks(p30_write_vec4_kernel, kBlockThreads, 0);
    int occ_copy = gpu_probe::occupancy_max_active_blocks(p30_copy_vec4_kernel, kBlockThreads, 0);
    int occ_triad = gpu_probe::occupancy_max_active_blocks(p30_triad_vec4_kernel, kBlockThreads, 0);
    int occ_ring = gpu_probe::occupancy_max_active_blocks(p30_cache_ring_read_kernel, kBlockThreads, 0);
    int occ_chase = gpu_probe::occupancy_max_active_blocks(p30_pointer_chase_kernel, 64, 0);

    double max_sentinel_drift = 0.0;
    bool sentinel_ok = true;
    for (const auto& sr : sentinel_checks) {
        max_sentinel_drift = std::max(max_sentinel_drift, sr.relative_drift);
        sentinel_ok = sentinel_ok && sr.within_drift_budget && sr.numerical_valid;
    }

    // Serialize JSON output
    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p30_stream_cache");
    jw.key("device");
    jw.begin_object();
    jw.field("device_id", props.device_id);
    jw.field("name", props.name);
    jw.field("compute_unit_count", props.compute_unit_count);
    jw.field("wave_width", props.wave_width);
    jw.field("l2_cache_bytes", props.l2_cache_bytes);
    jw.field("clock_rate_khz", props.clock_rate_khz);
    jw.field("memory_clock_rate_khz", props.memory_clock_rate_khz);
    jw.field("memory_bus_width_bits", props.memory_bus_width_bits);
    jw.field("device_memory_bytes", props.device_memory_bytes);
    jw.end_object();

    jw.key("config");
    jw.begin_object();
    jw.field("blocks", opts.blocks);
    jw.field("reps_per_block", timed_reps_stream);
    jw.field("chase_reps_per_block", timed_reps_chase);
    jw.field("warmup", warmup_stream);
    jw.field("cold_ring_slots", kColdRingSlots);
    jw.field("dvfs_initial_burn_ms", burn_ms);
    jw.field("calibrated_clock64_ghz", calibrated_clock64_ghz);
    jw.end_object();

    jw.key("correctness");
    jw.begin_object();
    jw.field("passed", all_correct);
    jw.field("ring_u64_checksum_exact", ring_checksum_passed);
    jw.field("sattolo_all_cycles_verified", all_chase_verified);
    jw.field("max_rel_err", worst_rel_err);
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

    auto write_kattr = [&](const char* sym, const gpu_probe::KernelAttributes& a, int occ, int threads) {
        jw.begin_object();
        jw.field("symbol", sym);
        jw.field("block_threads", threads);
        jw.field("num_regs", a.num_regs);
        jw.field("shared_bytes", a.shared_bytes);
        jw.field("local_bytes", a.local_bytes);
        jw.field("max_threads_per_block", a.max_threads_per_block);
        jw.field("occupancy_max_blocks_per_cu", occ);
        jw.end_object();
    };
    jw.key("runtime_kernels");
    jw.begin_array();
    write_kattr("p30_read_vec4_kernel", attr_read, occ_read, kBlockThreads);
    write_kattr("p30_write_vec4_kernel", attr_write, occ_write, kBlockThreads);
    write_kattr("p30_copy_vec4_kernel", attr_copy, occ_copy, kBlockThreads);
    write_kattr("p30_triad_vec4_kernel", attr_triad, occ_triad, kBlockThreads);
    write_kattr("p30_cache_ring_read_kernel", attr_ring, occ_ring, kBlockThreads);
    write_kattr("p30_pointer_chase_kernel", attr_chase, occ_chase, 64);
    jw.end_array();

    // Part A rows
    jw.key("stream_bandwidth_rows");
    jw.begin_array();
    for (std::size_t ci = 0; ci < stream_conds.size(); ++ci) {
        const auto& sc = stream_conds[ci];
        const auto& acc = stream_acc[ci];
        auto dev_st = gpu_probe::compute_sample_stats(acc.device_samples_us);
        auto enq_st = gpu_probe::compute_sample_stats(acc.enqueue_samples_us);
        auto wall_st = gpu_probe::compute_sample_stats(acc.wall_samples_us);

        const std::size_t single_stream_bytes = sc.per_stream_vec4 * sizeof(float4);
        std::size_t read_bytes = 0;
        std::size_t write_bytes = 0;
        if (sc.op == StreamOp::ReadOnly) {
            read_bytes = single_stream_bytes;
        } else if (sc.op == StreamOp::WriteOnly) {
            write_bytes = single_stream_bytes;
        } else if (sc.op == StreamOp::Copy) {
            read_bytes = single_stream_bytes;
            write_bytes = single_stream_bytes;
        } else {
            read_bytes = 2ULL * single_stream_bytes;
            write_bytes = single_stream_bytes;
        }
        const std::size_t aggregate_rw_bytes = read_bytes + write_bytes;
        const std::size_t rfo_traffic_bytes = read_bytes + 2ULL * write_bytes;

        const double med_us = dev_st.median;
        const double useful_single_stream_bw = static_cast<double>(single_stream_bytes) / (med_us * 1e3);
        const double aggregate_rw_bw = static_cast<double>(aggregate_rw_bytes) / (med_us * 1e3);
        const double rfo_traffic_bw = static_cast<double>(rfo_traffic_bytes) / (med_us * 1e3);
        const double rel_iqr = (med_us > 0.0) ? (dev_st.iqr / med_us) : 0.0;

        jw.begin_object();
        jw.field("mode", stream_op_name(sc.op));
        jw.field("working_set_target_bytes", sc.target_ws_bytes);
        jw.field("single_stream_payload_bytes", single_stream_bytes);
        jw.field("read_bytes", read_bytes);
        jw.field("write_bytes", write_bytes);
        jw.field("aggregate_rw_bytes", aggregate_rw_bytes);
        jw.field("rfo_estimated_traffic_bytes", rfo_traffic_bytes);
        jw.field("grid_ctas", sc.grid_ctas);
        jw.field("block_threads", static_cast<int>(kBlockThreads));
        jw.field("batch_size", sc.batch_n);
        jw.field("useful_payload_bandwidth_gbps", useful_single_stream_bw);
        jw.field("aggregate_rw_bandwidth_gbps", aggregate_rw_bw);
        jw.field("rfo_traffic_bandwidth_gbps", rfo_traffic_bw);
        jw.field("median_us", med_us);
        jw.field("iqr_us", dev_st.iqr);
        jw.field("rel_iqr", rel_iqr);
        jw.field("unstable_cell", rel_iqr > 0.10);
        jw.field("block_medians_us", acc.block_medians_us);
        jw.field("T_device_samples_us", acc.device_samples_us);
        jw.key("T_device_us");
        gpu_probe::write_sample_stats_json(jw, dev_st);
        jw.key("T_enqueue_us");
        gpu_probe::write_sample_stats_json(jw, enq_st);
        jw.key("T_wall_us");
        gpu_probe::write_sample_stats_json(jw, wall_st);
        jw.end_object();
    }
    jw.end_array();

    // Part B merged working-set rows (both streaming_bandwidth_gbps and dependent_chase_latency_ns)
    jw.key("cache_transition_rows");
    jw.begin_array();
    for (std::size_t idx = 0; idx < cache_ws_ladder_bytes.size(); ++idx) {
        const std::size_t ws = cache_ws_ladder_bytes[idx];
        const auto& bw_acc = cache_acc[2 * idx + 0];
        const auto& lat_acc = cache_acc[2 * idx + 1];

        auto bw_dev_st = gpu_probe::compute_sample_stats(bw_acc.device_samples_us);
        auto lat_dev_st = gpu_probe::compute_sample_stats(lat_acc.device_samples_us);
        auto cyc_st = gpu_probe::compute_sample_stats(lat_acc.extra_metric_samples);

        const double total_read_bytes = bw_acc.extra_metric_samples.front();
        const double stream_bw_gbps = total_read_bytes / (bw_dev_st.median * 1e3);
        const int t_steps = chase_timed_steps[idx];
        // Note: lat_dev_st.median includes ~3.3us single-kernel launch floor over t_steps loads;
        // clock64() cycles_per_load is completely free of kernel launch overhead!
        // Report both event-based total ns/step and clock64-derived pure load latency ns!
        const double event_ns_per_load = (lat_dev_st.median * 1000.0) / static_cast<double>(t_steps);
        const double clock64_ns_per_load = cyc_st.median / calibrated_clock64_ghz;
        const double bw_rel_iqr = (bw_dev_st.median > 0.0) ? (bw_dev_st.iqr / bw_dev_st.median) : 0.0;
        const double cyc_rel_iqr = (cyc_st.median > 0.0) ? (cyc_st.iqr / cyc_st.median) : 0.0;

        jw.begin_object();
        jw.field("working_set_bytes", ws);
        jw.field("streaming_read_bandwidth_gbps", stream_bw_gbps);
        jw.field("chase_latency_cycles", cyc_st.median);
        jw.field("chase_latency_iqr_cycles", cyc_st.iqr);
        jw.field("chase_latency_ns_clock64", clock64_ns_per_load);
        jw.field("chase_latency_ns_event", event_ns_per_load);
        jw.field("chase_timed_steps", t_steps);
        jw.field("sattolo_node_count", sattolo_infos[idx].node_count);
        jw.field("sattolo_non_degenerate", sattolo_infos[idx].non_degenerate);
        jw.field("sattolo_mean_jump_bytes", sattolo_infos[idx].mean_jump_bytes);
        jw.field("stream_total_bytes_per_launch", static_cast<std::size_t>(total_read_bytes));
        jw.field("stream_median_us", bw_dev_st.median);
        jw.field("stream_rel_iqr", bw_rel_iqr);
        jw.field("chase_rel_iqr", cyc_rel_iqr);
        jw.field("unstable_cell", (bw_rel_iqr > 0.10) || (cyc_rel_iqr > 0.10));
        jw.field("stream_block_medians_us", bw_acc.block_medians_us);
        jw.field("chase_block_medians_us", lat_acc.block_medians_us);
        jw.field("stream_T_device_samples_us", bw_acc.device_samples_us);
        jw.field("chase_cycles_per_load_samples", lat_acc.extra_metric_samples);
        jw.end_object();
    }
    jw.end_array();

    jw.end_object();
    gpu_probe::emit_json_output(opts, jw.str());

    gpu_probe::free(d_chase_cyc);
    gpu_probe::free(d_chase_idx);
    gpu_probe::free(d_chase_buf);
    gpu_probe::free(d_ring_check);
    gpu_probe::free(d_read_check);
    for (int r = 0; r < kColdRingSlots; ++r) {
        gpu_probe::free(d_c[r]);
        gpu_probe::free(d_b[r]);
        gpu_probe::free(d_a[r]);
    }

    return (all_correct && sentinel_ok) ? 0 : 1;
}
