// Phase 1 Probe P10: Compute-Unit Residency Frontier, Resource Realization,
// Mixed Static+Dynamic Shared-Memory Discriminator (Gate G6), and Cliff Saturation (Gate G5).
// Covers HardwareProfile v1.0 Core Fields 09-11 + Refinements.residency_topology:
//   09 max_shared_bytes_per_block
//   10 residency_frontier
//   11 resource_realization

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
#include <functional>
#include <string>
#include <vector>

// -----------------------------------------------------------------------------
// Global-namespace kernel templates for deterministic symbol mangling matched
// 1-to-1 against maca_asm_parser.py assembly introspection.
// -----------------------------------------------------------------------------

__global__ void p10_max_shared_verify_kernel(const std::uint32_t* __restrict__ src,
                                             std::uint32_t* __restrict__ dst,
                                             int num_words) {
    extern __shared__ std::uint32_t smem[];
    const int tx = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const std::uint32_t bid_salt = static_cast<std::uint32_t>(blockIdx.x) * 0x45D9F3BU;

    for (int w = tx; w < num_words; w += bdim) {
        smem[w] = src[w & 4095] ^ (static_cast<std::uint32_t>(w) * 0x9E3779B9U + bid_salt);
    }
    gpu_probe::sync_threads();

    const std::size_t out_base = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(num_words);
    for (int w = tx; w < num_words; w += bdim) {
        const int partner = (w + (num_words / 2) + 17) % num_words;
        dst[out_base + static_cast<std::size_t>(w)] = smem[partner] + (smem[w] ^ 0x5A5AA5A5U);
    }
}

__global__ __launch_bounds__(64) void p10_clock_cal_kernel(std::uint64_t target_ticks,
                                                           std::uint64_t* __restrict__ actual_ticks,
                                                           std::uint32_t* __restrict__ sink) {
    const int tx = static_cast<int>(threadIdx.x);
    if (tx == 0) {
        const std::uint64_t t0 = gpu_probe::device_clock64();
        std::uint64_t now = t0;
        while ((now - t0) < target_ticks) {
            now = gpu_probe::device_clock64();
        }
        actual_ticks[0] = now - t0;
    }
    gpu_probe::sync_threads();
    sink[tx] = static_cast<std::uint32_t>(tx * 17 + 3);
}

template <int T, int N, int S, int StaticFloats, bool EnableHold>
__global__ __launch_bounds__(T) void p10_residency_kernel(
    const float* __restrict__ x,
    const std::uint32_t* __restrict__ u_in,
    float* __restrict__ y,
    unsigned* __restrict__ counters,
    std::uint64_t hold_ticks,
    int depth,
    std::uint32_t u_mul,
    float b0) {
    const unsigned tid = blockIdx.x * static_cast<unsigned>(T) + threadIdx.x;
    const unsigned bid = blockIdx.x;

    float acc[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        acc[j] = x[(tid + 97U * static_cast<unsigned>(j)) & 4095U];
    }

    std::uint32_t s_acc[S];
    #pragma unroll
    for (int k = 0; k < S; ++k) {
        s_acc[k] = u_in[(bid * 131U + static_cast<unsigned>(k)) & 4095U];
    }

    float smem_contrib = 0.0f;
    if constexpr (StaticFloats > 0) {
        __shared__ float smem[StaticFloats];
        for (int idx = static_cast<int>(threadIdx.x); idx < StaticFloats; idx += T) {
            smem[idx] = static_cast<float>((idx + 1) & 15) * 0.125f + acc[0] * 0.0f;
        }
        gpu_probe::sync_threads();
        smem_contrib = smem[threadIdx.x % StaticFloats] * 1e-4f;
    }

    if constexpr (EnableHold) {
        gpu_probe::sync_threads();
        if (hold_ticks > 0ULL && threadIdx.x == 0) {
            const unsigned cur = gpu_probe::atomic_add(&counters[0], 1U) + 1U;
            gpu_probe::atomic_max(&counters[1], cur);
            const std::uint64_t t0 = gpu_probe::device_clock64();
            while ((gpu_probe::device_clock64() - t0) < hold_ticks) {
            }
            gpu_probe::atomic_add(&counters[0], ~0U);
        }
        gpu_probe::sync_threads();
    }

    #pragma unroll 1
    for (int r = 0; r < depth; ++r) {
        const std::uint32_t head = s_acc[0];
        #pragma unroll
        for (int k = 0; k < S - 1; ++k) {
            s_acc[k] = s_acc[k] * u_mul + s_acc[k + 1] + static_cast<std::uint32_t>(r);
        }
        s_acc[S - 1] = s_acc[S - 1] * u_mul + head + static_cast<std::uint32_t>(r);
        const float u_bias = static_cast<float>(s_acc[0] & 255U) * 1e-6f;
        const float scale = __builtin_fmaf(acc[0], 0.000001f, 1.000122f + u_bias);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            acc[j] = __builtin_fmaf(scale, acc[j], b0);
        }
    }

    std::uint32_t s_sum = 0U;
    #pragma unroll
    for (int k = 0; k < S; ++k) {
        s_sum += s_acc[k];
    }
    float sum = static_cast<float>(s_sum & 1023U) * 1e-5f + smem_contrib;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        sum += acc[j];
    }
    y[tid] = sum;
}

// Explicit mixed static + dynamic shared-memory kernel touching BOTH allocations
// for Gate G6 (static=0B+dyn=2048B vs static=8B+dyn=2040B vs static=8B+dyn=2048B).
template <int T, int N, int S, int StaticFloats, bool EnableHold>
__global__ __launch_bounds__(T) void p10_mixed_smem_kernel(
    const float* __restrict__ x,
    const std::uint32_t* __restrict__ u_in,
    float* __restrict__ y,
    unsigned* __restrict__ counters,
    int dyn_floats,
    std::uint64_t hold_ticks,
    int depth,
    std::uint32_t u_mul,
    float b0) {
    extern __shared__ float dyn_smem[];
    const unsigned tid = blockIdx.x * static_cast<unsigned>(T) + threadIdx.x;
    const unsigned bid = blockIdx.x;

    float acc[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        acc[j] = x[(tid + 97U * static_cast<unsigned>(j)) & 4095U];
    }

    std::uint32_t s_acc[S];
    #pragma unroll
    for (int k = 0; k < S; ++k) {
        s_acc[k] = u_in[(bid * 131U + static_cast<unsigned>(k)) & 4095U];
    }

    float smem_contrib = 0.0f;
    if constexpr (StaticFloats > 0) {
        __shared__ float static_smem[StaticFloats];
        for (int idx = static_cast<int>(threadIdx.x); idx < StaticFloats; idx += T) {
            static_smem[idx] = static_cast<float>((idx + 1) & 15) * 0.125f;
        }
        if (dyn_floats > 0) {
            for (int idx = static_cast<int>(threadIdx.x); idx < dyn_floats; idx += T) {
                dyn_smem[idx] = static_cast<float>((idx + 3) & 15) * 0.0625f;
            }
        }
        gpu_probe::sync_threads();
        smem_contrib += static_smem[threadIdx.x % StaticFloats] * 1e-4f;
        if (dyn_floats > 0) {
            smem_contrib += dyn_smem[threadIdx.x % dyn_floats] * 1e-4f;
        }
    } else {
        if (dyn_floats > 0) {
            for (int idx = static_cast<int>(threadIdx.x); idx < dyn_floats; idx += T) {
                dyn_smem[idx] = static_cast<float>((idx + 3) & 15) * 0.0625f;
            }
            gpu_probe::sync_threads();
            smem_contrib += dyn_smem[threadIdx.x % dyn_floats] * 1e-4f;
        }
    }

    if constexpr (EnableHold) {
        gpu_probe::sync_threads();
        if (hold_ticks > 0ULL && threadIdx.x == 0) {
            const unsigned cur = gpu_probe::atomic_add(&counters[0], 1U) + 1U;
            gpu_probe::atomic_max(&counters[1], cur);
            const std::uint64_t t0 = gpu_probe::device_clock64();
            while ((gpu_probe::device_clock64() - t0) < hold_ticks) {
            }
            gpu_probe::atomic_add(&counters[0], ~0U);
        }
        gpu_probe::sync_threads();
    }

    #pragma unroll 1
    for (int r = 0; r < depth; ++r) {
        const std::uint32_t head = s_acc[0];
        #pragma unroll
        for (int k = 0; k < S - 1; ++k) {
            s_acc[k] = s_acc[k] * u_mul + s_acc[k + 1] + static_cast<std::uint32_t>(r);
        }
        s_acc[S - 1] = s_acc[S - 1] * u_mul + head + static_cast<std::uint32_t>(r);
        const float u_bias = static_cast<float>(s_acc[0] & 255U) * 1e-6f;
        const float scale = __builtin_fmaf(acc[0], 0.000001f, 1.000122f + u_bias);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            acc[j] = __builtin_fmaf(scale, acc[j], b0);
        }
    }

    std::uint32_t s_sum = 0U;
    #pragma unroll
    for (int k = 0; k < S; ++k) {
        s_sum += s_acc[k];
    }
    float sum = static_cast<float>(s_sum & 1023U) * 1e-5f + smem_contrib;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        sum += acc[j];
    }
    y[tid] = sum;
}

// Occupancy-clamped spill realization witness (__launch_bounds__(T, MinBlocks)):
// Forces compiler register cap and spills excess live values to private segment.
template <int T, int MinBlocks, int N>
__global__ __launch_bounds__(T, MinBlocks) void p10_spill_witness_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int depth,
    float b0) {
    const unsigned tid = blockIdx.x * static_cast<unsigned>(T) + threadIdx.x;
    float acc[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        acc[j] = x[(tid + 97U * static_cast<unsigned>(j)) & 4095U];
    }
    #pragma unroll 1
    for (int r = 0; r < depth; ++r) {
        const float scale = __builtin_fmaf(acc[0], 0.000001f, 1.000122f);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            acc[j] = __builtin_fmaf(scale, acc[j], b0);
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        sum += acc[j];
    }
    y[tid] = sum;
}

namespace {

struct PointRecord {
    std::string suite;
    std::string kernel_family;
    std::string template_tag;
    int threads = 0;
    int n_mt_chains = 0;
    int n_st_chains = 0;
    int static_floats = 0;
    bool enable_hold = false;
    int dynamic_smem_bytes = 0;
    int runtime_num_regs = 0;
    std::size_t runtime_shared_bytes = 0;
    std::size_t runtime_local_bytes = 0;
    int runtime_max_threads_per_block = 0;
    int b_api_max = 0;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    bool verified = false;
};

struct CliffTrialObservation {
    int block_index = 0;
    int oversub_factor = 2;
    std::string hold_level;
    std::uint64_t hold_ticks = 0;
    int launched_ctas = 0;
    unsigned peak_concurrent_ctas = 0;
    int witnessed_per_cu = 0;
    double observed_mean_per_cu = 0.0;
    bool verified = false;
    double max_rel_err = 0.0;
};

struct CliffConfigSpec {
    std::string cliff_id;
    std::string category;
    std::string kernel_family;
    std::string template_tag;
    int threads = 64;
    int n_mt_chains = 32;
    int n_st_chains = 4;
    int static_floats = 0;
    int dynamic_smem_bytes = 0;
    int runtime_num_regs = 0;
    std::size_t runtime_shared_bytes = 0;
    std::size_t runtime_local_bytes = 0;
    int b_api_max = 0;
    int nominal_target_b = 0;
    std::function<std::pair<unsigned, double>(int, std::uint64_t, bool&)> runner;
    std::vector<CliffTrialObservation> observations;
};

struct ResidencyContext {
    int cu_count = 1;
    gpu_probe::Stream stream;
    std::vector<float> h_x;
    std::vector<std::uint32_t> h_u;
    float* d_x = nullptr;
    std::uint32_t* d_u = nullptr;
    float* d_y = nullptr;
    unsigned* d_counters = nullptr;
    std::size_t max_y_elems = 0;
    std::size_t total_failures = 0;
    std::vector<PointRecord> points;

    void init(const gpu_probe::DeviceProperties& props, std::uint64_t seed) {
        cu_count = std::max(1, props.compute_unit_count);
        const std::uint64_t rseed = gpu_probe::make_runtime_seed(seed, false);
        h_x = gpu_probe::init_deterministic_f32(4096, rseed, 0.125f, 1.125f);
        h_u = gpu_probe::init_deterministic_u32(4096, rseed ^ 0x99AA5511ULL);

        // Enough for 4x oversubscription of 32 CTAs/CU * 64 threads or 4 CTAs/CU * 512 threads
        max_y_elems = static_cast<std::size_t>(cu_count) * 256ULL * 64ULL;
        d_x = gpu_probe::malloc_typed<float>(h_x.size());
        d_u = gpu_probe::malloc_typed<std::uint32_t>(h_u.size());
        d_y = gpu_probe::malloc_typed<float>(max_y_elems);
        d_counters = gpu_probe::malloc_typed<unsigned>(2);

        gpu_probe::memcpy(d_x, h_x.data(), h_x.size() * sizeof(float), gpu_probe::MemcpyKind::HostToDevice);
        gpu_probe::memcpy(d_u, h_u.data(), h_u.size() * sizeof(std::uint32_t), gpu_probe::MemcpyKind::HostToDevice);
        gpu_probe::memset(d_y, 0, max_y_elems * sizeof(float));
        gpu_probe::memset(d_counters, 0, 2 * sizeof(unsigned));
    }

    ~ResidencyContext() {
        gpu_probe::free(d_counters);
        gpu_probe::free(d_y);
        gpu_probe::free(d_u);
        gpu_probe::free(d_x);
    }

    float cpu_ref_elem(unsigned tid, unsigned bid, unsigned tx,
                       int N, int S, int static_floats, int dyn_floats,
                       int depth, std::uint32_t u_mul, float b0) const {
        std::vector<float> acc(static_cast<std::size_t>(N));
        for (int j = 0; j < N; ++j) {
            acc[static_cast<std::size_t>(j)] = h_x[(tid + 97U * static_cast<unsigned>(j)) & 4095U];
        }
        std::vector<std::uint32_t> s_acc(static_cast<std::size_t>(S));
        for (int k = 0; k < S; ++k) {
            s_acc[static_cast<std::size_t>(k)] = h_u[(bid * 131U + static_cast<unsigned>(k)) & 4095U];
        }
        float smem_contrib = 0.0f;
        if (static_floats > 0) {
            const int idx = static_cast<int>(tx) % static_floats;
            smem_contrib += (static_cast<float>((idx + 1) & 15) * 0.125f) * 1e-4f;
        }
        if (dyn_floats > 0) {
            const int idx = static_cast<int>(tx) % dyn_floats;
            smem_contrib += (static_cast<float>((idx + 3) & 15) * 0.0625f) * 1e-4f;
        }
        for (int r = 0; r < depth; ++r) {
            const std::uint32_t head = s_acc[0];
            for (int k = 0; k < S - 1; ++k) {
                s_acc[static_cast<std::size_t>(k)] =
                    s_acc[static_cast<std::size_t>(k)] * u_mul +
                    s_acc[static_cast<std::size_t>(k + 1)] +
                    static_cast<std::uint32_t>(r);
            }
            s_acc[static_cast<std::size_t>(S - 1)] =
                s_acc[static_cast<std::size_t>(S - 1)] * u_mul + head + static_cast<std::uint32_t>(r);
            const float u_bias = static_cast<float>(s_acc[0] & 255U) * 1e-6f;
            const float scale = std::fmaf(acc[0], 0.000001f, 1.000122f + u_bias);
            for (int j = 0; j < N; ++j) {
                acc[static_cast<std::size_t>(j)] = std::fmaf(scale, acc[static_cast<std::size_t>(j)], b0);
            }
        }
        std::uint32_t s_sum = 0U;
        for (int k = 0; k < S; ++k) {
            s_sum += s_acc[static_cast<std::size_t>(k)];
        }
        float sum = static_cast<float>(s_sum & 1023U) * 1e-5f + smem_contrib;
        for (int j = 0; j < N; ++j) {
            sum += acc[static_cast<std::size_t>(j)];
        }
        return sum;
    }

    std::pair<double, double> verify_two_blocks(int grid, int T,
                                                int N, int S, int static_floats, int dyn_floats,
                                                int depth, std::uint32_t u_mul, float b0) {
        std::vector<float> h_first(static_cast<std::size_t>(T));
        std::vector<float> h_last(static_cast<std::size_t>(T));
        gpu_probe::memcpy(h_first.data(), d_y, static_cast<std::size_t>(T) * sizeof(float),
                          gpu_probe::MemcpyKind::DeviceToHost);
        gpu_probe::memcpy(h_last.data(),
                          d_y + static_cast<std::size_t>(grid - 1) * static_cast<std::size_t>(T),
                          static_cast<std::size_t>(T) * sizeof(float),
                          gpu_probe::MemcpyKind::DeviceToHost);

        double max_abs = 0.0;
        double max_rel = 0.0;
        for (int check_bid : {0, grid - 1}) {
            const auto& got = (check_bid == 0) ? h_first : h_last;
            for (int tx = 0; tx < T; ++tx) {
                const unsigned tid =
                    static_cast<unsigned>(check_bid) * static_cast<unsigned>(T) + static_cast<unsigned>(tx);
                const float ref = cpu_ref_elem(tid, static_cast<unsigned>(check_bid),
                                               static_cast<unsigned>(tx),
                                               N, S, static_floats, dyn_floats, depth, u_mul, b0);
                const double ae = std::abs(static_cast<double>(got[static_cast<std::size_t>(tx)]) -
                                           static_cast<double>(ref));
                const double re = ae / std::max(std::abs(static_cast<double>(ref)), 1e-12);
                max_abs = std::max(max_abs, ae);
                max_rel = std::max(max_rel, re);
            }
        }
        return {max_abs, max_rel};
    }
};

std::string make_residency_tag(const char* prefix, int T, int N, int S, int SF, bool Hold) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%s_T%d_N%d_S%d_SF%d_H%d", prefix, T, N, S, SF, Hold ? 1 : 0);
    return std::string(buf);
}

template <int T, int N, int S, int StaticFloats>
void record_ladder_point(ResidencyContext& ctx, const char* suite, int dyn_smem_bytes = 0) {
    constexpr int kDepth = 3;
    constexpr std::uint32_t kUMul = 1664525U;
    constexpr float kB0 = 0.000244140625f;

    auto fn = p10_residency_kernel<T, N, S, StaticFloats, false>;
    const auto attr = gpu_probe::get_kernel_attributes(fn);
    const int b_api = gpu_probe::occupancy_max_active_blocks(
        fn, T, static_cast<std::size_t>(dyn_smem_bytes));

    const int grid = 2;
    const std::size_t launch_dyn = (b_api > 0) ? static_cast<std::size_t>(dyn_smem_bytes) : 0ULL;
    gpu_probe::launch_kernel(fn, dim3(grid), dim3(T), launch_dyn, ctx.stream,
                             ctx.d_x, ctx.d_u, ctx.d_y, ctx.d_counters, 0ULL, kDepth, kUMul, kB0);
    ctx.stream.synchronize();

    const auto [max_abs, max_rel] =
        ctx.verify_two_blocks(grid, T, N, S, StaticFloats, 0, kDepth, kUMul, kB0);
    const bool ok = std::isfinite(max_rel) && (max_rel <= 1e-5);
    if (!ok) {
        ctx.total_failures++;
    }

    PointRecord rec;
    rec.suite = suite;
    rec.kernel_family = "p10_residency_kernel";
    rec.template_tag = make_residency_tag("RES", T, N, S, StaticFloats, false);
    rec.threads = T;
    rec.n_mt_chains = N;
    rec.n_st_chains = S;
    rec.static_floats = StaticFloats;
    rec.enable_hold = false;
    rec.dynamic_smem_bytes = dyn_smem_bytes;
    rec.runtime_num_regs = attr.num_regs;
    rec.runtime_shared_bytes = attr.shared_bytes;
    rec.runtime_local_bytes = attr.local_bytes;
    rec.runtime_max_threads_per_block = attr.max_threads_per_block;
    rec.b_api_max = b_api;
    rec.max_abs_err = max_abs;
    rec.max_rel_err = max_rel;
    rec.verified = ok;
    ctx.points.push_back(std::move(rec));
}

template <int T, int MinBlocks, int N>
void record_spill_witness_point(ResidencyContext& ctx) {
    constexpr int kDepth = 3;
    constexpr float kB0 = 0.000244140625f;
    auto fn = p10_spill_witness_kernel<T, MinBlocks, N>;
    const auto attr = gpu_probe::get_kernel_attributes(fn);
    const int b_api = gpu_probe::occupancy_max_active_blocks(fn, T, 0);

    const int grid = 2;
    gpu_probe::launch_kernel(fn, dim3(grid), dim3(T), 0, ctx.stream,
                             ctx.d_x, ctx.d_y, kDepth, kB0);
    ctx.stream.synchronize();

    std::vector<float> h_out(static_cast<std::size_t>(grid * T));
    gpu_probe::memcpy(h_out.data(), ctx.d_y, h_out.size() * sizeof(float), gpu_probe::MemcpyKind::DeviceToHost);

    double max_abs = 0.0;
    double max_rel = 0.0;
    for (int i = 0; i < grid * T; ++i) {
        std::vector<float> acc(static_cast<std::size_t>(N));
        for (int j = 0; j < N; ++j) {
            acc[static_cast<std::size_t>(j)] =
                ctx.h_x[(static_cast<unsigned>(i) + 97U * static_cast<unsigned>(j)) & 4095U];
        }
        for (int r = 0; r < kDepth; ++r) {
            const float scale = std::fmaf(acc[0], 0.000001f, 1.000122f);
            for (int j = 0; j < N; ++j) {
                acc[static_cast<std::size_t>(j)] = std::fmaf(scale, acc[static_cast<std::size_t>(j)], kB0);
            }
        }
        float ref = 0.0f;
        for (int j = 0; j < N; ++j) ref += acc[static_cast<std::size_t>(j)];
        const double ae = std::abs(static_cast<double>(h_out[static_cast<std::size_t>(i)]) - static_cast<double>(ref));
        const double re = ae / std::max(std::abs(static_cast<double>(ref)), 1e-12);
        max_abs = std::max(max_abs, ae);
        max_rel = std::max(max_rel, re);
    }
    const bool ok = std::isfinite(max_rel) && (max_rel <= 1e-5);
    if (!ok) {
        ctx.total_failures++;
    }

    char tag_buf[128];
    std::snprintf(tag_buf, sizeof(tag_buf), "SPILL_T%d_MB%d_N%d", T, MinBlocks, N);

    PointRecord rec;
    rec.suite = "spill_realization";
    rec.kernel_family = "p10_spill_witness_kernel";
    rec.template_tag = tag_buf;
    rec.threads = T;
    rec.n_mt_chains = N;
    rec.n_st_chains = 0;
    rec.static_floats = 0;
    rec.enable_hold = false;
    rec.dynamic_smem_bytes = 0;
    rec.runtime_num_regs = attr.num_regs;
    rec.runtime_shared_bytes = attr.shared_bytes;
    rec.runtime_local_bytes = attr.local_bytes;
    rec.runtime_max_threads_per_block = attr.max_threads_per_block;
    rec.b_api_max = b_api;
    rec.max_abs_err = max_abs;
    rec.max_rel_err = max_rel;
    rec.verified = ok;
    ctx.points.push_back(std::move(rec));
}

template <int T, int N, int S, int StaticFloats>
CliffConfigSpec make_residency_cliff_spec(ResidencyContext& ctx,
                                          const char* cliff_id,
                                          const char* category,
                                          int dyn_smem_bytes,
                                          int nominal_target_b) {
    constexpr int kDepth = 3;
    constexpr std::uint32_t kUMul = 1664525U;
    constexpr float kB0 = 0.000244140625f;

    auto fn = p10_residency_kernel<T, N, S, StaticFloats, true>;
    const auto attr = gpu_probe::get_kernel_attributes(fn);
    const int b_api = gpu_probe::occupancy_max_active_blocks(
        fn, T, static_cast<std::size_t>(dyn_smem_bytes));

    CliffConfigSpec spec;
    spec.cliff_id = cliff_id;
    spec.category = category;
    spec.kernel_family = "p10_residency_kernel";
    spec.template_tag = make_residency_tag("RES", T, N, S, StaticFloats, true);
    spec.threads = T;
    spec.n_mt_chains = N;
    spec.n_st_chains = S;
    spec.static_floats = StaticFloats;
    spec.dynamic_smem_bytes = dyn_smem_bytes;
    spec.runtime_num_regs = attr.num_regs;
    spec.runtime_shared_bytes = attr.shared_bytes;
    spec.runtime_local_bytes = attr.local_bytes;
    spec.b_api_max = b_api;
    spec.nominal_target_b = (nominal_target_b > 0) ? nominal_target_b : std::max(1, b_api);

    spec.runner = [&ctx, fn, dyn_smem_bytes](int grid, std::uint64_t hold_ticks, bool& ok_out) -> std::pair<unsigned, double> {
        const std::size_t total_threads = static_cast<std::size_t>(grid) * static_cast<std::size_t>(T);
        if (total_threads > ctx.max_y_elems) {
            std::fprintf(stderr, "Grid %d * %d exceeds buffer %zu\n", grid, T, ctx.max_y_elems);
            std::exit(3);
        }
        gpu_probe::memset(ctx.d_counters, 0, 2 * sizeof(unsigned));
        gpu_probe::launch_kernel(fn, dim3(grid), dim3(T), static_cast<std::size_t>(dyn_smem_bytes), ctx.stream,
                                 ctx.d_x, ctx.d_u, ctx.d_y, ctx.d_counters, hold_ticks, kDepth, kUMul, kB0);
        ctx.stream.synchronize();

        unsigned h_cnt[2] = {0U, 0U};
        gpu_probe::memcpy(h_cnt, ctx.d_counters, 2 * sizeof(unsigned), gpu_probe::MemcpyKind::DeviceToHost);
        const auto [max_abs, max_rel] =
            ctx.verify_two_blocks(grid, T, N, S, StaticFloats, 0, kDepth, kUMul, kB0);
        (void)max_abs;
        ok_out = (h_cnt[0] == 0U) && std::isfinite(max_rel) && (max_rel <= 1e-5);
        if (!ok_out) {
            ctx.total_failures++;
        }
        return {h_cnt[1], max_rel};
    };
    return spec;
}

template <int T, int N, int S, int StaticFloats>
CliffConfigSpec make_mixed_smem_cliff_spec(ResidencyContext& ctx,
                                           const char* cliff_id,
                                           const char* category,
                                           int dyn_smem_bytes,
                                           int nominal_target_b) {
    constexpr int kDepth = 3;
    constexpr std::uint32_t kUMul = 1664525U;
    constexpr float kB0 = 0.000244140625f;

    auto fn = p10_mixed_smem_kernel<T, N, S, StaticFloats, true>;
    const auto attr = gpu_probe::get_kernel_attributes(fn);
    const int b_api = gpu_probe::occupancy_max_active_blocks(
        fn, T, static_cast<std::size_t>(dyn_smem_bytes));

    CliffConfigSpec spec;
    spec.cliff_id = cliff_id;
    spec.category = category;
    spec.kernel_family = "p10_mixed_smem_kernel";
    spec.template_tag = make_residency_tag("MIX", T, N, S, StaticFloats, true);
    spec.threads = T;
    spec.n_mt_chains = N;
    spec.n_st_chains = S;
    spec.static_floats = StaticFloats;
    spec.dynamic_smem_bytes = dyn_smem_bytes;
    spec.runtime_num_regs = attr.num_regs;
    spec.runtime_shared_bytes = attr.shared_bytes;
    spec.runtime_local_bytes = attr.local_bytes;
    spec.b_api_max = b_api;
    spec.nominal_target_b = (nominal_target_b > 0) ? nominal_target_b : std::max(1, b_api);

    spec.runner = [&ctx, fn, dyn_smem_bytes](int grid, std::uint64_t hold_ticks, bool& ok_out) -> std::pair<unsigned, double> {
        const std::size_t total_threads = static_cast<std::size_t>(grid) * static_cast<std::size_t>(T);
        if (total_threads > ctx.max_y_elems) {
            std::fprintf(stderr, "Grid %d * %d exceeds buffer %zu\n", grid, T, ctx.max_y_elems);
            std::exit(3);
        }
        const int dyn_floats = dyn_smem_bytes / static_cast<int>(sizeof(float));
        gpu_probe::memset(ctx.d_counters, 0, 2 * sizeof(unsigned));
        gpu_probe::launch_kernel(fn, dim3(grid), dim3(T), static_cast<std::size_t>(dyn_smem_bytes), ctx.stream,
                                 ctx.d_x, ctx.d_u, ctx.d_y, ctx.d_counters,
                                 dyn_floats, hold_ticks, kDepth, kUMul, kB0);
        ctx.stream.synchronize();

        unsigned h_cnt[2] = {0U, 0U};
        gpu_probe::memcpy(h_cnt, ctx.d_counters, 2 * sizeof(unsigned), gpu_probe::MemcpyKind::DeviceToHost);
        const auto [max_abs, max_rel] =
            ctx.verify_two_blocks(grid, T, N, S, StaticFloats, dyn_floats, kDepth, kUMul, kB0);
        (void)max_abs;
        ok_out = (h_cnt[0] == 0U) && std::isfinite(max_rel) && (max_rel <= 1e-5);
        if (!ok_out) {
            ctx.total_failures++;
        }
        return {h_cnt[1], max_rel};
    };
    return spec;
}

template <int T>
void run_mt_ladder_for_T(ResidencyContext& ctx) {
    record_ladder_point<T, 16, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 32, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 40, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 48, 2, 0>(ctx, "mt_ladder");

    // Dense 1-register window across MT = 56..91
    record_ladder_point<T, 52, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 53, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 54, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 55, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 56, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 57, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 58, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 59, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 60, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 61, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 62, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 63, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 64, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 65, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 66, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 67, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 68, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 69, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 70, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 71, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 72, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 73, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 74, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 75, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 76, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 77, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 78, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 79, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 80, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 81, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 82, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 83, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 84, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 85, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 86, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 87, 2, 0>(ctx, "mt_ladder");

    // Upper boundaries MT = 94..130
    record_ladder_point<T, 90, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 91, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 92, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 93, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 94, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 99, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 100, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 101, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 108, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 116, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 123, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 124, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 125, 2, 0>(ctx, "mt_ladder");
    record_ladder_point<T, 126, 2, 0>(ctx, "mt_ladder");
}

void run_st_and_smem_ladders(ResidencyContext& ctx) {
    // ST scalar-register pressure ladder at T=64
    record_ladder_point<64, 58, 2, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 4, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 8, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 12, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 16, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 20, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 21, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 22, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 23, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 24, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 25, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 26, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 27, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 28, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 29, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 30, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 31, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 32, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 40, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 48, 0>(ctx, "st_ladder");
    record_ladder_point<64, 58, 56, 0>(ctx, "st_ladder");

    record_ladder_point<64, 57, 4, 2>(ctx, "st_ladder_smem8b");
    record_ladder_point<64, 57, 25, 2>(ctx, "st_ladder_smem8b");
    record_ladder_point<64, 57, 26, 2>(ctx, "st_ladder_smem8b");
    record_ladder_point<64, 57, 27, 2>(ctx, "st_ladder_smem8b");
    record_ladder_point<64, 57, 28, 2>(ctx, "st_ladder_smem8b");
    record_ladder_point<64, 57, 32, 2>(ctx, "st_ladder_smem8b");

    // Dynamic SMEM sweep on static=0B and static=8B
    for (int dyn_b : {0, 8, 64, 256, 512, 516, 1024, 1536, 2040, 2048, 2056, 2560, 4096, 8192, 16384, 32768, 65536}) {
        record_ladder_point<64, 58, 2, 0>(ctx, "smem_dyn_on_static0b", dyn_b);
    }
    for (int dyn_b : {0, 8, 64, 504, 512, 1024, 1528, 2040, 2048, 2056, 2560, 4096}) {
        record_ladder_point<64, 57, 2, 2>(ctx, "smem_dyn_on_static8b", dyn_b);
    }

    // Pure static SMEM ladder
    record_ladder_point<64, 57, 2, 16>(ctx, "smem_static_only", 0);
    record_ladder_point<64, 57, 2, 128>(ctx, "smem_static_only", 0);
    record_ladder_point<64, 57, 2, 256>(ctx, "smem_static_only", 0);
    record_ladder_point<64, 57, 2, 512>(ctx, "smem_static_only", 0);
    record_ladder_point<64, 57, 2, 514>(ctx, "smem_static_only", 0);
    record_ladder_point<64, 57, 2, 1024>(ctx, "smem_static_only", 0);

    // Occupancy-clamped & ceiling spill realization witnesses
    record_spill_witness_point<256, 8, 84>(ctx);
    record_spill_witness_point<256, 8, 104>(ctx);
    record_spill_witness_point<64, 1, 264>(ctx);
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

    ResidencyContext ctx;
    ctx.init(props, opts.seed);

    const double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, ctx.stream, 60.0);

    gpu_probe::SentinelSessionMonitor sentinel(props);
    const gpu_probe::SentinelDriftReport sentinel_pre = sentinel.calibrate_baseline(ctx.stream);

    // -------------------------------------------------------------------------
    // 1. Calibrate device_clock64() ticks/ms for bounded hold windows
    // -------------------------------------------------------------------------
    std::uint64_t* d_cal_ticks = gpu_probe::malloc_typed<std::uint64_t>(1);
    std::uint32_t* d_cal_sink = gpu_probe::malloc_typed<std::uint32_t>(64);
    gpu_probe::Event cal_start(true);
    gpu_probe::Event cal_stop(true);
    ctx.stream.synchronize();
    cal_start.record(ctx.stream);
    gpu_probe::launch_kernel(p10_clock_cal_kernel, dim3(1), dim3(64), 0, ctx.stream,
                             4000000ULL, d_cal_ticks, d_cal_sink);
    cal_stop.record(ctx.stream);
    cal_stop.synchronize();
    std::uint64_t got_cal_ticks = 0;
    gpu_probe::memcpy(&got_cal_ticks, d_cal_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
    gpu_probe::free(d_cal_sink);
    gpu_probe::free(d_cal_ticks);

    const double cal_us = std::max(10.0, gpu_probe::Event::elapsed_us(cal_start, cal_stop));
    const double ticks_per_ms = static_cast<double>(got_cal_ticks) / (cal_us * 1e-3);
    const std::uint64_t hold_short_ticks =
        static_cast<std::uint64_t>(std::clamp(ticks_per_ms * 3.5, 500000.0, 30000000.0));
    const std::uint64_t hold_long_ticks =
        static_cast<std::uint64_t>(std::clamp(ticks_per_ms * 10.5, 1500000.0, 90000000.0));

    // -------------------------------------------------------------------------
    // 2. Verify max_shared_bytes_per_block on live silicon (Field 09)
    // -------------------------------------------------------------------------
    const std::size_t max_smem_block = props.shared_mem_per_block;
    const int max_smem_words = static_cast<int>(max_smem_block / sizeof(std::uint32_t));
    const int max_smem_occ =
        gpu_probe::occupancy_max_active_blocks(p10_max_shared_verify_kernel, 256, max_smem_block);

    std::uint32_t* d_smem_out = gpu_probe::malloc_typed<std::uint32_t>(static_cast<std::size_t>(max_smem_words) * 2ULL);
    gpu_probe::memset(d_smem_out, 0, static_cast<std::size_t>(max_smem_words) * 2ULL * sizeof(std::uint32_t));
    gpu_probe::launch_kernel(p10_max_shared_verify_kernel, dim3(2), dim3(256), max_smem_block, ctx.stream,
                             ctx.d_u, d_smem_out, max_smem_words);
    ctx.stream.synchronize();

    std::vector<std::uint32_t> h_smem_out(static_cast<std::size_t>(max_smem_words) * 2ULL);
    gpu_probe::memcpy(h_smem_out.data(), d_smem_out,
                      h_smem_out.size() * sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);
    gpu_probe::free(d_smem_out);

    std::size_t max_smem_mismatches = 0;
    for (int b = 0; b < 2; ++b) {
        const std::uint32_t bid_salt = static_cast<std::uint32_t>(b) * 0x45D9F3BU;
        std::vector<std::uint32_t> ref_smem(static_cast<std::size_t>(max_smem_words));
        for (int w = 0; w < max_smem_words; ++w) {
            ref_smem[static_cast<std::size_t>(w)] =
                ctx.h_u[static_cast<std::size_t>(w & 4095)] ^
                (static_cast<std::uint32_t>(w) * 0x9E3779B9U + bid_salt);
        }
        for (int w = 0; w < max_smem_words; ++w) {
            const int partner = (w + (max_smem_words / 2) + 17) % max_smem_words;
            const std::uint32_t exp =
                ref_smem[static_cast<std::size_t>(partner)] +
                (ref_smem[static_cast<std::size_t>(w)] ^ 0x5A5AA5A5U);
            if (h_smem_out[static_cast<std::size_t>(b * max_smem_words + w)] != exp) {
                max_smem_mismatches++;
            }
        }
    }
    const bool max_smem_verified = (max_smem_mismatches == 0) && (max_smem_occ >= 1);
    if (!max_smem_verified) {
        ctx.total_failures++;
    }

    // -------------------------------------------------------------------------
    // 3. Run MT, ST, SMEM, and Spill Realization Ladders (Fields 10, 11)
    // -------------------------------------------------------------------------
    run_mt_ladder_for_T<64>(ctx);
    run_mt_ladder_for_T<128>(ctx);
    run_mt_ladder_for_T<192>(ctx);
    run_mt_ladder_for_T<256>(ctx);
    run_mt_ladder_for_T<512>(ctx);
    run_st_and_smem_ladders(ctx);

    // -------------------------------------------------------------------------
    // 4. Gate G6 Mixed Static+Dynamic SMEM Discriminator & Gate G5 Cliff Saturation
    //    Protocol: 2 oversubscription levels (2x, 4x) x 2 hold durations x 3 randomized reps
    // -------------------------------------------------------------------------
    std::vector<CliffConfigSpec> cliffs;
    cliffs.reserve(22);

    // Gate G6 Mandatory Mixed Static+Dynamic SMEM Triad (T=64, low register pressure, explicit touch)
    cliffs.push_back(make_mixed_smem_cliff_spec<64, 32, 4, 0>(
        ctx, "g6_mixed_static0b_dyn2048b", "gate_g6_mixed_smem", 2048, 32));
    cliffs.push_back(make_mixed_smem_cliff_spec<64, 32, 4, 2>(
        ctx, "g6_mixed_static8b_dyn2040b", "gate_g6_mixed_smem", 2040, 32));
    cliffs.push_back(make_mixed_smem_cliff_spec<64, 32, 4, 2>(
        ctx, "g6_mixed_static8b_dyn2048b", "gate_g6_mixed_smem", 2048, 32));
    // Secondary G6 check at MT=62 (top of 8-warp MT plateau)
    cliffs.push_back(make_residency_cliff_spec<64, 56, 4, 2>(
        ctx, "g6_mt62_static8b_dyn2040b", "gate_g6_mixed_smem", 2040, 32));

    // Gate G5 MT, ST, SMEM, and Block-Size Cliffs (including historical undersaturated cases!)
    cliffs.push_back(make_residency_cliff_spec<64, 32, 4, 0>(
        ctx, "g5_t64_mt38_lowst", "mt_cliff", 0, 32));
    cliffs.push_back(make_residency_cliff_spec<64, 56, 4, 0>(
        ctx, "g5_t64_mt62_lowst", "mt_cliff", 0, 32));
    cliffs.push_back(make_residency_cliff_spec<64, 62, 4, 0>(
        ctx, "g5_t64_mt67_cliff", "mt_cliff", 0, 28));
    cliffs.push_back(make_residency_cliff_spec<64, 70, 4, 0>(
        ctx, "g5_t64_mt75_cliff", "mt_cliff", 0, 24));
    cliffs.push_back(make_residency_cliff_spec<64, 78, 4, 0>(
        ctx, "g5_t64_mt83_cliff", "mt_cliff", 0, 20));
    cliffs.push_back(make_residency_cliff_spec<64, 94, 4, 0>(
        ctx, "g5_t64_mt99_cliff", "mt_cliff", 0, 16));

    cliffs.push_back(make_residency_cliff_spec<64, 56, 22, 0>(
        ctx, "g5_t64_st88_cliff", "st_cliff", 0, 32));
    cliffs.push_back(make_residency_cliff_spec<64, 56, 32, 0>(
        ctx, "g5_t64_st108_cliff", "st_cliff", 0, 28));

    cliffs.push_back(make_residency_cliff_spec<64, 32, 4, 0>(
        ctx, "g5_t64_smem4096_cliff", "smem_cliff", 4096, 16));

    cliffs.push_back(make_residency_cliff_spec<128, 16, 2, 0>(
        ctx, "g5_t128_lowmt_baseline", "block_size_cliff", 0, 16));
    cliffs.push_back(make_residency_cliff_spec<128, 54, 4, 0>(
        ctx, "g5_t128_mt59_historical", "historical_undersaturated", 0, 16));
    cliffs.push_back(make_residency_cliff_spec<128, 62, 4, 0>(
        ctx, "g5_t128_mt67_cliff", "mt_cliff", 0, 14));

    cliffs.push_back(make_residency_cliff_spec<192, 54, 4, 0>(
        ctx, "g5_t192_mt59_cliff", "block_size_cliff", 0, 10));

    cliffs.push_back(make_residency_cliff_spec<256, 16, 2, 0>(
        ctx, "g5_t256_lowmt_baseline", "block_size_cliff", 0, 8));
    cliffs.push_back(make_residency_cliff_spec<256, 54, 4, 0>(
        ctx, "g5_t256_mt59_historical", "historical_undersaturated", 0, 8));
    cliffs.push_back(make_residency_cliff_spec<256, 62, 4, 0>(
        ctx, "g5_t256_mt67_cliff", "mt_cliff", 0, 7));

    cliffs.push_back(make_residency_cliff_spec<512, 54, 4, 0>(
        ctx, "g5_t512_mt59_cliff", "block_size_cliff", 0, 4));

    struct SaturationCell {
        std::size_t cliff_idx = 0;
        int oversub_factor = 2;
        bool is_long_hold = false;
    };

    std::vector<SaturationCell> sat_cells;
    sat_cells.reserve(cliffs.size() * 4);
    for (std::size_t ci = 0; ci < cliffs.size(); ++ci) {
        for (int ov : {2, 4}) {
            for (bool is_long : {false, true}) {
                sat_cells.push_back(SaturationCell{ci, ov, is_long});
            }
        }
    }

    const int sat_blocks = std::max(3, opts.blocks);
    const auto sat_sched = gpu_probe::generate_randomized_trial_order(
        sat_cells.size(), sat_blocks, static_cast<std::uint32_t>((opts.seed >> 8) ^ 0x77339911ULL));

    for (const auto& entry : sat_sched) {
        const auto& cell = sat_cells[entry.condition_index];
        auto& spec = cliffs[cell.cliff_idx];
        const int grid = ctx.cu_count * spec.nominal_target_b * cell.oversub_factor;
        const std::uint64_t hticks = cell.is_long_hold ? hold_long_ticks : hold_short_ticks;
        bool ok = false;
        const auto [peak_ctas, max_rel] = spec.runner(grid, hticks, ok);

        CliffTrialObservation obs;
        obs.block_index = entry.block_index;
        obs.oversub_factor = cell.oversub_factor;
        obs.hold_level = cell.is_long_hold ? "long" : "short";
        obs.hold_ticks = hticks;
        obs.launched_ctas = grid;
        obs.peak_concurrent_ctas = peak_ctas;
        obs.witnessed_per_cu = static_cast<int>(
            (peak_ctas + static_cast<unsigned>(ctx.cu_count) - 1U) / static_cast<unsigned>(ctx.cu_count));
        obs.observed_mean_per_cu =
            static_cast<double>(peak_ctas) / static_cast<double>(ctx.cu_count);
        obs.verified = ok;
        obs.max_rel_err = max_rel;
        spec.observations.push_back(std::move(obs));
    }

    const gpu_probe::SentinelDriftReport sentinel_post = sentinel.check_drift(ctx.stream, 0.05);
    const bool all_passed = (ctx.total_failures == 0) &&
                            max_smem_verified &&
                            sentinel_pre.within_drift_budget &&
                            sentinel_post.within_drift_budget;

    // -------------------------------------------------------------------------
    // 5. Serialize structured JSON
    // -------------------------------------------------------------------------
    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p10_residency");
    jw.field("device_id", opts.device);
    jw.field("all_verified", all_passed);
    jw.field("total_failures", ctx.total_failures);
    jw.field("dvfs_burn_ms", burn_ms);
    jw.field("calibrated_clock64_ticks_per_ms", ticks_per_ms);
    jw.field("hold_short_ticks", static_cast<unsigned long long>(hold_short_ticks));
    jw.field("hold_long_ticks", static_cast<unsigned long long>(hold_long_ticks));
    jw.field("saturation_randomized_blocks", sat_blocks);

    jw.key("device_properties");
    jw.begin_object();
    jw.field("name", props.name);
    jw.field("compute_unit_count", props.compute_unit_count);
    jw.field("wave_width", props.wave_width);
    jw.field("max_threads_per_block", props.max_threads_per_block);
    jw.field("max_threads_per_cu", props.max_threads_per_cu);
    jw.field("regs_per_block", props.regs_per_block);
    jw.field("regs_per_cu", props.regs_per_cu);
    jw.field("shared_mem_per_block", props.shared_mem_per_block);
    jw.field("shared_mem_per_cu", props.shared_mem_per_cu);
    jw.end_object();

    jw.key("max_shared_block_validation");
    jw.begin_object();
    jw.field("max_shared_bytes_per_block", max_smem_block);
    jw.field("words_touched", max_smem_words);
    jw.field("occupancy_api_blocks_per_cu", max_smem_occ);
    jw.field("mismatches", max_smem_mismatches);
    jw.field("verified", max_smem_verified);
    jw.end_object();

    jw.key("ladder_points");
    jw.begin_array();
    for (const auto& pt : ctx.points) {
        jw.begin_object();
        jw.field("suite", pt.suite);
        jw.field("kernel_family", pt.kernel_family);
        jw.field("template_tag", pt.template_tag);
        jw.field("threads", pt.threads);
        jw.field("n_mt_chains", pt.n_mt_chains);
        jw.field("n_st_chains", pt.n_st_chains);
        jw.field("static_floats", pt.static_floats);
        jw.field("enable_hold", pt.enable_hold);
        jw.field("dynamic_smem_bytes", pt.dynamic_smem_bytes);
        jw.field("runtime_num_regs", pt.runtime_num_regs);
        jw.field("runtime_shared_bytes", pt.runtime_shared_bytes);
        jw.field("runtime_local_bytes", pt.runtime_local_bytes);
        jw.field("runtime_max_threads_per_block", pt.runtime_max_threads_per_block);
        jw.field("b_api_max", pt.b_api_max);
        jw.field("max_abs_err", pt.max_abs_err);
        jw.field("max_rel_err", pt.max_rel_err);
        jw.field("verified", pt.verified);
        jw.end_object();
    }
    jw.end_array();

    jw.key("cliff_saturation");
    jw.begin_array();
    for (const auto& spec : cliffs) {
        unsigned max_peak = 0U;
        int max_witnessed = 0;
        double max_mean = 0.0;
        bool all_obs_ok = !spec.observations.empty();
        for (const auto& obs : spec.observations) {
            max_peak = std::max(max_peak, obs.peak_concurrent_ctas);
            max_witnessed = std::max(max_witnessed, obs.witnessed_per_cu);
            max_mean = std::max(max_mean, obs.observed_mean_per_cu);
            if (!obs.verified) {
                all_obs_ok = false;
            }
        }

        jw.begin_object();
        jw.field("cliff_id", spec.cliff_id);
        jw.field("category", spec.category);
        jw.field("kernel_family", spec.kernel_family);
        jw.field("template_tag", spec.template_tag);
        jw.field("threads", spec.threads);
        jw.field("n_mt_chains", spec.n_mt_chains);
        jw.field("n_st_chains", spec.n_st_chains);
        jw.field("static_floats", spec.static_floats);
        jw.field("dynamic_smem_bytes", spec.dynamic_smem_bytes);
        jw.field("runtime_num_regs", spec.runtime_num_regs);
        jw.field("runtime_shared_bytes", spec.runtime_shared_bytes);
        jw.field("runtime_local_bytes", spec.runtime_local_bytes);
        jw.field("b_api_max", spec.b_api_max);
        jw.field("nominal_target_b", spec.nominal_target_b);
        jw.field("max_peak_concurrent_ctas", static_cast<std::size_t>(max_peak));
        jw.field("max_witnessed_per_cu", max_witnessed);
        jw.field("max_observed_mean_per_cu", max_mean);
        jw.field("verified", all_obs_ok);

        jw.key("trials");
        jw.begin_array();
        for (const auto& obs : spec.observations) {
            jw.begin_object();
            jw.field("block_index", obs.block_index);
            jw.field("oversub_factor", obs.oversub_factor);
            jw.field("hold_level", obs.hold_level);
            jw.field("hold_ticks", static_cast<unsigned long long>(obs.hold_ticks));
            jw.field("launched_ctas", obs.launched_ctas);
            jw.field("peak_concurrent_ctas", static_cast<std::size_t>(obs.peak_concurrent_ctas));
            jw.field("witnessed_per_cu", obs.witnessed_per_cu);
            jw.field("observed_mean_per_cu", obs.observed_mean_per_cu);
            jw.field("verified", obs.verified);
            jw.field("max_rel_err", obs.max_rel_err);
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
