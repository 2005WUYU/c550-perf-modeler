// Pilot 1: C550 / xcore1000 Residency & Resource Allocation Identification Probe
// Compiled into gpu_perf_sim/build/pilot1/ and executed on MACA_VISIBLE_DEVICES=0.
// Every compiled kernel performs runtime-backed computation verified numerically against
// an IEEE-754 FP32 / uint32 CPU reference.

#include <mc_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static void check_mc(mcError_t rc, const char* expr, int line) {
    if (rc != mcSuccess) {
        std::fprintf(stderr, "MACA error at line %d (%s): %s\n", line, expr, mcGetErrorString(rc));
        std::exit(2);
    }
}
#define MC_CHECK(expr) check_mc((expr), #expr, __LINE__)

// -----------------------------------------------------------------------------
// 1. Unified parameterized kernel template for MT ladder, ST ladder, static SMEM,
//    and optional live overlapping concurrent-CTA high-water-mark measurement.
// -----------------------------------------------------------------------------
template<int T, int N, int S, int StaticFloats, bool EnableHold>
__global__ __launch_bounds__(T) void residency_probe_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ u_in,
    float* __restrict__ y,
    unsigned* __restrict__ counters,
    unsigned long long hold_ticks,
    int depth,
    uint32_t u_mul,
    float b0
) {
    unsigned tid = blockIdx.x * T + threadIdx.x;
    unsigned bid = blockIdx.x;

    float acc[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        acc[j] = x[(tid + 97u * static_cast<unsigned>(j)) & 4095u];
    }

    uint32_t s_acc[S];
    #pragma unroll
    for (int k = 0; k < S; ++k) {
        s_acc[k] = u_in[(bid * 131u + static_cast<unsigned>(k)) & 4095u];
    }

    float smem_contrib = 0.0f;
    if constexpr (StaticFloats > 0) {
        __shared__ float smem[StaticFloats];
        for (int idx = threadIdx.x; idx < StaticFloats; idx += T) {
            smem[idx] = static_cast<float>((idx + 1) & 15) * 0.125f + acc[0] * 0.0f;
        }
        __syncthreads();
        smem_contrib = smem[threadIdx.x % StaticFloats] * 1e-4f;
    }

    if constexpr (EnableHold) {
        __syncthreads();
        if (hold_ticks > 0ULL && threadIdx.x == 0) {
            unsigned cur = atomicAdd(&counters[0], 1u) + 1u;
            atomicMax(&counters[1], cur);
            unsigned long long t0 = clock64();
            while (clock64() - t0 < hold_ticks) {
            }
            atomicSub(&counters[0], 1u);
        }
        __syncthreads();
    }

    #pragma unroll 1
    for (int r = 0; r < depth; ++r) {
        uint32_t head = s_acc[0];
        #pragma unroll
        for (int k = 0; k < S - 1; ++k) {
            s_acc[k] = s_acc[k] * u_mul + s_acc[k + 1] + static_cast<uint32_t>(r);
        }
        s_acc[S - 1] = s_acc[S - 1] * u_mul + head + static_cast<uint32_t>(r);
        float u_bias = static_cast<float>(s_acc[0] & 255u) * 1e-6f;
        float scale = __builtin_fmaf(acc[0], 0.000001f, 1.000122f + u_bias);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            acc[j] = __builtin_fmaf(scale, acc[j], b0);
        }
    }

    uint32_t s_sum = 0u;
    #pragma unroll
    for (int k = 0; k < S; ++k) {
        s_sum += s_acc[k];
    }
    float sum = static_cast<float>(s_sum & 1023u) * 1e-5f + smem_contrib;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        sum += acc[j];
    }
    y[tid] = sum;
}

// Dynamic shared-memory touch variant (T=64, MT~62, low ST) to verify actual
// dynamic BSM indexing and numerical correctness on silicon.
template<int N, int S>
__global__ __launch_bounds__(64) void dyn_smem_probe_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ u_in,
    float* __restrict__ y,
    int dyn_floats,
    int depth,
    uint32_t u_mul,
    float b0
) {
    extern __shared__ float dyn_smem[];
    unsigned tid = blockIdx.x * 64 + threadIdx.x;
    unsigned bid = blockIdx.x;

    float acc[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        acc[j] = x[(tid + 97u * static_cast<unsigned>(j)) & 4095u];
    }
    uint32_t s_acc[S];
    #pragma unroll
    for (int k = 0; k < S; ++k) {
        s_acc[k] = u_in[(bid * 131u + static_cast<unsigned>(k)) & 4095u];
    }

    float dyn_contrib = 0.0f;
    if (dyn_floats > 0) {
        for (int idx = threadIdx.x; idx < dyn_floats; idx += 64) {
            dyn_smem[idx] = static_cast<float>((idx + 3) & 15) * 0.0625f;
        }
        __syncthreads();
        dyn_contrib = dyn_smem[threadIdx.x % dyn_floats] * 1e-4f;
    }

    #pragma unroll 1
    for (int r = 0; r < depth; ++r) {
        uint32_t head = s_acc[0];
        #pragma unroll
        for (int k = 0; k < S - 1; ++k) {
            s_acc[k] = s_acc[k] * u_mul + s_acc[k + 1] + static_cast<uint32_t>(r);
        }
        s_acc[S - 1] = s_acc[S - 1] * u_mul + head + static_cast<uint32_t>(r);
        float u_bias = static_cast<float>(s_acc[0] & 255u) * 1e-6f;
        float scale = __builtin_fmaf(acc[0], 0.000001f, 1.000122f + u_bias);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            acc[j] = __builtin_fmaf(scale, acc[j], b0);
        }
    }

    uint32_t s_sum = 0u;
    #pragma unroll
    for (int k = 0; k < S; ++k) s_sum += s_acc[k];
    float sum = static_cast<float>(s_sum & 1023u) * 1e-5f + dyn_contrib;
    #pragma unroll
    for (int j = 0; j < N; ++j) sum += acc[j];
    y[tid] = sum;
}

// -----------------------------------------------------------------------------
// 2. Host Reference & Verification Context
// -----------------------------------------------------------------------------
struct ProbeContext {
    int cu_count = 0;
    std::vector<float> h_x;
    std::vector<uint32_t> h_u;
    float* d_x = nullptr;
    uint32_t* d_u = nullptr;
    float* d_y = nullptr;
    unsigned* d_counters = nullptr;
    size_t max_y_elems = 0;

    void init() {
        mcDeviceProp_t prop{};
        MC_CHECK(mcGetDeviceProperties(&prop, 0));
        cu_count = prop.multiProcessorCount;

        h_x.resize(4096);
        h_u.resize(4096);
        for (size_t i = 0; i < 4096; ++i) {
            h_x[i] = static_cast<float>((i * 37 + 11) % 251) * 0.00390625f + 0.125f;
            h_u[i] = static_cast<uint32_t>(i * 2654435761ULL + 17ULL);
        }
        max_y_elems = static_cast<size_t>(cu_count) * 64ULL * 512ULL;
        MC_CHECK(mcMalloc(&d_x, h_x.size() * sizeof(float)));
        MC_CHECK(mcMalloc(&d_u, h_u.size() * sizeof(uint32_t)));
        MC_CHECK(mcMalloc(&d_y, max_y_elems * sizeof(float)));
        MC_CHECK(mcMalloc(&d_counters, 2 * sizeof(unsigned)));
        MC_CHECK(mcMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), mcMemcpyHostToDevice));
        MC_CHECK(mcMemcpy(d_u, h_u.data(), h_u.size() * sizeof(uint32_t), mcMemcpyHostToDevice));
    }

    void cleanup() {
        if (d_x) mcFree(d_x);
        if (d_u) mcFree(d_u);
        if (d_y) mcFree(d_y);
        if (d_counters) mcFree(d_counters);
    }

    float cpu_ref_elem(
        unsigned tid, unsigned bid, unsigned thread_in_block,
        int N, int S, int static_floats, int dyn_floats,
        int depth, uint32_t u_mul, float b0
    ) const {
        std::vector<float> acc(N);
        for (int j = 0; j < N; ++j) {
            acc[j] = h_x[(tid + 97u * static_cast<unsigned>(j)) & 4095u];
        }
        std::vector<uint32_t> s_acc(S);
        for (int k = 0; k < S; ++k) {
            s_acc[k] = h_u[(bid * 131u + static_cast<unsigned>(k)) & 4095u];
        }
        float smem_contrib = 0.0f;
        if (static_floats > 0) {
            int idx = static_cast<int>(thread_in_block) % static_floats;
            smem_contrib = (static_cast<float>((idx + 1) & 15) * 0.125f) * 1e-4f;
        }
        if (dyn_floats > 0) {
            int idx = static_cast<int>(thread_in_block) % dyn_floats;
            smem_contrib += (static_cast<float>((idx + 3) & 15) * 0.0625f) * 1e-4f;
        }
        for (int r = 0; r < depth; ++r) {
            uint32_t head = s_acc[0];
            for (int k = 0; k < S - 1; ++k) {
                s_acc[k] = s_acc[k] * u_mul + s_acc[k + 1] + static_cast<uint32_t>(r);
            }
            s_acc[S - 1] = s_acc[S - 1] * u_mul + head + static_cast<uint32_t>(r);
            float u_bias = static_cast<float>(s_acc[0] & 255u) * 1e-6f;
            float scale = std::fmaf(acc[0], 0.000001f, 1.000122f + u_bias);
            for (int j = 0; j < N; ++j) {
                acc[j] = std::fmaf(scale, acc[j], b0);
            }
        }
        uint32_t s_sum = 0u;
        for (int k = 0; k < S; ++k) s_sum += s_acc[k];
        float sum = static_cast<float>(s_sum & 1023u) * 1e-5f + smem_contrib;
        for (int j = 0; j < N; ++j) sum += acc[j];
        return sum;
    }
};

template<typename Fn>
static std::string mangle_tag(int T, int N, int S, int SF, bool Hold) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "T%d_N%d_S%d_SF%d_H%d", T, N, S, SF, Hold ? 1 : 0);
    return std::string(buf);
}

template<int T, int N, int S, int StaticFloats, bool EnableHold>
static void run_and_emit_point(
    ProbeContext& ctx,
    bool& comma,
    const char* suite,
    int dyn_smem_bytes = 0,
    unsigned long long hold_ticks = 0ULL
) {
    constexpr int depth = 3;
    constexpr uint32_t u_mul = 1664525u;
    constexpr float b0 = 0.000244140625f;

    auto fn = residency_probe_kernel<T, N, S, StaticFloats, EnableHold>;
    mcFuncAttributes attr{};
    MC_CHECK(mcFuncGetAttributes(&attr, reinterpret_cast<const void*>(fn)));
    int b_api_max = 0;
    MC_CHECK(mcOccupancyMaxActiveBlocksPerMultiprocessor(
        &b_api_max, reinterpret_cast<const void*>(fn), T, dyn_smem_bytes));

    int grid = EnableHold ? (ctx.cu_count * std::max(b_api_max * 2, 4)) : 2;
    size_t total_threads = static_cast<size_t>(grid) * static_cast<size_t>(T);
    if (total_threads > ctx.max_y_elems) {
        std::fprintf(stderr, "Grid size %d * %d exceeds buffer capacity\n", grid, T);
        std::exit(3);
    }

    if constexpr (EnableHold) {
        MC_CHECK(mcMemset(ctx.d_counters, 0, 2 * sizeof(unsigned)));
    }
    int launch_dyn_smem = (b_api_max > 0) ? dyn_smem_bytes : 0;
    fn<<<grid, T, launch_dyn_smem>>>(
        ctx.d_x, ctx.d_u, ctx.d_y, ctx.d_counters, hold_ticks, depth, u_mul, b0);
    MC_CHECK(mcGetLastError());
    MC_CHECK(mcDeviceSynchronize());

    unsigned h_counters[2] = {0u, 0u};
    if constexpr (EnableHold) {
        MC_CHECK(mcMemcpy(h_counters, ctx.d_counters, 2 * sizeof(unsigned), mcMemcpyDeviceToHost));
        if (h_counters[0] != 0u) {
            std::fprintf(stderr, "Active CTA counter leaked: %u != 0\n", h_counters[0]);
            std::exit(4);
        }
    }

    // Verify numerical correctness across 2 full CTAs (first CTA and last CTA)
    std::vector<float> h_first(T), h_last(T);
    MC_CHECK(mcMemcpy(h_first.data(), ctx.d_y, T * sizeof(float), mcMemcpyDeviceToHost));
    MC_CHECK(mcMemcpy(h_last.data(), ctx.d_y + static_cast<size_t>(grid - 1) * T, T * sizeof(float), mcMemcpyDeviceToHost));

    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    for (int check_bid : {0, grid - 1}) {
        const std::vector<float>& got = (check_bid == 0) ? h_first : h_last;
        for (int tx = 0; tx < T; ++tx) {
            unsigned tid = static_cast<unsigned>(check_bid) * static_cast<unsigned>(T) + static_cast<unsigned>(tx);
            float ref = ctx.cpu_ref_elem(tid, static_cast<unsigned>(check_bid), static_cast<unsigned>(tx),
                                         N, S, StaticFloats, 0, depth, u_mul, b0);
            double ae = std::fabs(static_cast<double>(got[tx]) - static_cast<double>(ref));
            double re = ae / std::max(std::fabs(static_cast<double>(ref)), 1e-12);
            max_abs_err = std::max(max_abs_err, ae);
            max_rel_err = std::max(max_rel_err, re);
        }
    }
    if (max_rel_err > 1e-5 || std::isnan(max_rel_err)) {
        std::fprintf(stderr, "Numerical verification FAILED on T=%d N=%d S=%d SF=%d: max_rel_err=%.3e\n",
                     T, N, S, StaticFloats, max_rel_err);
        std::exit(5);
    }

    std::string tag = mangle_tag<decltype(fn)>(T, N, S, StaticFloats, EnableHold);
    int pigeonhole_b = EnableHold
        ? static_cast<int>((h_counters[1] + static_cast<unsigned>(ctx.cu_count) - 1u) / static_cast<unsigned>(ctx.cu_count))
        : 0;
    double b_obs_mean = EnableHold ? (static_cast<double>(h_counters[1]) / static_cast<double>(ctx.cu_count)) : 0.0;

    std::printf(
        "%s\n    {\"suite\": \"%s\", \"template_tag\": \"%s\", \"threads\": %d, \"n_mt_chains\": %d, "
        "\"n_st_chains\": %d, \"static_floats\": %d, \"enable_hold\": %s, \"dynamic_smem_bytes\": %d, "
        "\"runtime_num_regs\": %d, \"runtime_shared_bytes\": %zu, \"runtime_local_bytes\": %zu, "
        "\"runtime_max_threads_per_block\": %d, \"b_api_max\": %d, "
        "\"peak_concurrent_ctas\": %u, \"b_observed_mean\": %.4f, \"b_observed_pigeonhole_per_cu\": %d, "
        "\"max_abs_err\": %.3e, \"max_rel_err\": %.3e, \"verified\": true}",
        comma ? "," : "",
        suite, tag.c_str(), T, N, S, StaticFloats, EnableHold ? "true" : "false", dyn_smem_bytes,
        attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes,
        attr.maxThreadsPerBlock, b_api_max,
        h_counters[1], b_obs_mean, pigeonhole_b,
        max_abs_err, max_rel_err
    );
    comma = true;
}

// -----------------------------------------------------------------------------
// 3. Suite 1: Dense MT Register Ladder across T in {64, 128, 192, 256, 512}
// -----------------------------------------------------------------------------
template<int T>
static void run_mt_ladder_for_T(ProbeContext& ctx, bool& comma) {
    // Low/mid MT range ~38..54
    run_and_emit_point<T, 34, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 36, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 38, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 40, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 42, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 44, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 46, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 48, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 50, 2, 0, false>(ctx, comma, "mt_ladder");

    // 1-register dense window covering MT = 56..73
    run_and_emit_point<T, 52, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 53, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 54, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 55, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 56, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 57, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 58, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 59, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 60, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 61, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 62, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 63, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 64, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 65, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 66, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 67, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 68, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 69, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 70, 2, 0, false>(ctx, comma, "mt_ladder");

    // 1-register dense window covering MT = 75..91
    run_and_emit_point<T, 71, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 72, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 73, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 74, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 75, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 76, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 77, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 78, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 79, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 80, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 81, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 82, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 83, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 84, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 85, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 86, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 87, 2, 0, false>(ctx, comma, "mt_ladder");

    // Boundary & high MT window covering MT = 94..130
    run_and_emit_point<T, 90, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 91, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 92, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 93, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 94, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 96, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 99, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 100, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 101, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 104, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 108, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 112, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 116, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 120, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 123, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 124, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 125, 2, 0, false>(ctx, comma, "mt_ladder");
    run_and_emit_point<T, 126, 2, 0, false>(ctx, comma, "mt_ladder");
}

// -----------------------------------------------------------------------------
// 4. Suite 2: ST (Scalar) Register Pressure Ladder at T=64 around MT ~ 60..64
// -----------------------------------------------------------------------------
static void run_st_ladder(ProbeContext& ctx, bool& comma) {
    // N=58 holds MT at 62..64 across low/medium/high ST pressure (0B static smem)
    run_and_emit_point<64, 58, 2, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 4, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 8, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 12, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 16, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 18, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 20, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 21, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 22, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 23, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 24, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 25, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 26, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 27, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 28, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 29, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 30, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 31, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 32, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 40, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 48, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 58, 56, 0, false>(ctx, comma, "st_ladder");

    // N=56 (MT=60..62) across ST transition to verify exact ST threshold at MT=60..62 too
    run_and_emit_point<64, 56, 4, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 56, 24, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 56, 26, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 56, 27, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 56, 28, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 56, 30, 0, false>(ctx, comma, "st_ladder");
    run_and_emit_point<64, 56, 32, 0, false>(ctx, comma, "st_ladder");

    // 2x2 factorial with static __shared__ float smem[2] (8 bytes) across ST pressure
    run_and_emit_point<64, 57, 4, 2, false>(ctx, comma, "st_ladder_smem8b");
    run_and_emit_point<64, 57, 25, 2, false>(ctx, comma, "st_ladder_smem8b");
    run_and_emit_point<64, 57, 26, 2, false>(ctx, comma, "st_ladder_smem8b");
    run_and_emit_point<64, 57, 27, 2, false>(ctx, comma, "st_ladder_smem8b");
    run_and_emit_point<64, 57, 28, 2, false>(ctx, comma, "st_ladder_smem8b");
    run_and_emit_point<64, 57, 32, 2, false>(ctx, comma, "st_ladder_smem8b");
}

// -----------------------------------------------------------------------------
// 5. Suite 3: Same-Kernel Dynamic Shared-Memory Sweep vs Static 8B / Static Ladder
// -----------------------------------------------------------------------------
static void run_smem_ladder(ProbeContext& ctx, bool& comma) {
    const int dyn_list[] = {
        0, 8, 64, 512, 1024, 1536, 1544, 2040, 2048, 2049, 2052, 2056, 2080, 2112, 2116, 2560, 4096, 8192, 16384, 32768, 65536
    };
    // Variant A: SAME compiled kernel (T=64, N=58 -> MT=62, low ST=24, static_smem=0B)
    for (int dyn_b : dyn_list) {
        run_and_emit_point<64, 58, 2, 0, false>(ctx, comma, "smem_dyn_on_static0b", dyn_b);
    }
    // Variant B: SAME compiled kernel with static __shared__ float smem[2] (8 bytes, MT=62, low ST)
    for (int dyn_b : dyn_list) {
        run_and_emit_point<64, 57, 2, 2, false>(ctx, comma, "smem_dyn_on_static8b", dyn_b);
    }
    // Variant C: SAME compiled kernel with high ST (st_sz=7) + static 8B smem (matching W4 cand5..8)
    for (int dyn_b : {0, 8, 64, 512, 1024, 2048, 4096}) {
        run_and_emit_point<64, 57, 30, 2, false>(ctx, comma, "smem_dyn_on_highst_static8b", dyn_b);
    }
    // Variant D: Pure static shared-memory ladder (dyn=0) to confirm static vs dynamic equivalence
    run_and_emit_point<64, 57, 2, 16, false>(ctx, comma, "smem_static_only", 0);    // 64B
    run_and_emit_point<64, 57, 2, 128, false>(ctx, comma, "smem_static_only", 0);   // 512B
    run_and_emit_point<64, 57, 2, 256, false>(ctx, comma, "smem_static_only", 0);   // 1024B
    run_and_emit_point<64, 57, 2, 512, false>(ctx, comma, "smem_static_only", 0);   // 2048B
    run_and_emit_point<64, 57, 2, 514, false>(ctx, comma, "smem_static_only", 0);   // 2056B
    run_and_emit_point<64, 57, 2, 1024, false>(ctx, comma, "smem_static_only", 0);  // 4096B

    // Variant E: Explicit extern __shared__ kernel executed & numerically verified across {0, 8, 64, 512, 1024, 4096}
    constexpr int depth = 3;
    constexpr uint32_t u_mul = 1664525u;
    constexpr float b0 = 0.000244140625f;
    auto fn_dyn = dyn_smem_probe_kernel<57, 2>;
    mcFuncAttributes attr{};
    MC_CHECK(mcFuncGetAttributes(&attr, reinterpret_cast<const void*>(fn_dyn)));
    for (int dyn_b : {0, 8, 64, 512, 1024, 4096}) {
        int b_api_max = 0;
        MC_CHECK(mcOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_api_max, reinterpret_cast<const void*>(fn_dyn), 64, dyn_b));
        int dyn_floats = dyn_b / static_cast<int>(sizeof(float));
        fn_dyn<<<2, 64, dyn_b>>>(ctx.d_x, ctx.d_u, ctx.d_y, dyn_floats, depth, u_mul, b0);
        MC_CHECK(mcGetLastError());
        MC_CHECK(mcDeviceSynchronize());
        std::vector<float> got(128);
        MC_CHECK(mcMemcpy(got.data(), ctx.d_y, 128 * sizeof(float), mcMemcpyDeviceToHost));
        double max_rel = 0.0, max_abs = 0.0;
        for (int i = 0; i < 128; ++i) {
            float ref = ctx.cpu_ref_elem(i, i / 64, i % 64, 57, 2, 0, dyn_floats, depth, u_mul, b0);
            double ae = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref));
            double re = ae / std::max(std::fabs(static_cast<double>(ref)), 1e-12);
            max_abs = std::max(max_abs, ae);
            max_rel = std::max(max_rel, re);
        }
        if (max_rel > 1e-5) {
            std::fprintf(stderr, "extern __shared__ verification failed at dyn_b=%d\n", dyn_b);
            std::exit(6);
        }
        std::printf(
            "%s\n    {\"suite\": \"smem_extern_verified\", \"template_tag\": \"T64_N57_S2_EXTERN\", "
            "\"threads\": 64, \"n_mt_chains\": 57, \"n_st_chains\": 2, \"static_floats\": 0, "
            "\"enable_hold\": false, \"dynamic_smem_bytes\": %d, \"runtime_num_regs\": %d, "
            "\"runtime_shared_bytes\": %zu, \"runtime_local_bytes\": %zu, "
            "\"runtime_max_threads_per_block\": %d, \"b_api_max\": %d, "
            "\"peak_concurrent_ctas\": 0, \"b_observed_mean\": 0.0000, \"b_observed_pigeonhole_per_cu\": 0, "
            "\"max_abs_err\": %.3e, \"max_rel_err\": %.3e, \"verified\": true}",
            comma ? "," : "",
            dyn_b, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes,
            attr.maxThreadsPerBlock, b_api_max, max_abs, max_rel
        );
        comma = true;
    }
}

// -----------------------------------------------------------------------------
// 6. Suite 4: Observed Concurrent Overlapping CTA High-Water-Mark Probe
// -----------------------------------------------------------------------------
static void run_concurrent_residency_suite(ProbeContext& ctx, bool& comma) {
    constexpr unsigned long long hold = 8000000ULL; // ~5 ms hold window per wave
    // T=64 across MT, ST, and SMEM regimes
    run_and_emit_point<64, 32, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<64, 56, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<64, 56, 4, 2, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<64, 56, 4, 0, true>(ctx, comma, "concurrent_cta", 512, hold);
    run_and_emit_point<64, 56, 4, 0, true>(ctx, comma, "concurrent_cta", 2048, hold);
    run_and_emit_point<64, 56, 4, 0, true>(ctx, comma, "concurrent_cta", 2056, hold);
    run_and_emit_point<64, 56, 4, 514, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<64, 56, 4, 0, true>(ctx, comma, "concurrent_cta", 2560, hold);
    run_and_emit_point<64, 56, 4, 0, true>(ctx, comma, "concurrent_cta", 4096, hold);
    run_and_emit_point<64, 56, 22, 0, true>(ctx, comma, "concurrent_cta", 0, hold); // medium ST (st_sz <= 6)
    run_and_emit_point<64, 56, 32, 0, true>(ctx, comma, "concurrent_cta", 0, hold); // high ST (st_sz = 7), 0B smem
    run_and_emit_point<64, 56, 32, 2, true>(ctx, comma, "concurrent_cta", 0, hold); // high ST (st_sz = 7), 8B smem
    run_and_emit_point<64, 62, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);  // MT ~ 67 (mt_sz = 9)
    run_and_emit_point<64, 70, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);  // MT ~ 75 (mt_sz = 10)
    run_and_emit_point<64, 78, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);  // MT ~ 83 (mt_sz = 11)
    run_and_emit_point<64, 94, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);  // MT ~ 99 (mt_sz = 13)

    // T in {128, 192, 256, 512}
    run_and_emit_point<128, 54, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<128, 62, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<128, 78, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<192, 54, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<192, 62, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<192, 70, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<192, 78, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<256, 54, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<256, 62, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<256, 78, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<512, 54, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<512, 62, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
    run_and_emit_point<512, 94, 4, 0, true>(ctx, comma, "concurrent_cta", 0, hold);
}

int main() {
    MC_CHECK(mcSetDevice(0));
    mcDeviceProp_t prop{};
    MC_CHECK(mcGetDeviceProperties(&prop, 0));

    ProbeContext ctx;
    ctx.init();

    std::printf("{\n");
    std::printf("  \"device_properties\": {\n");
    std::printf("    \"name\": \"%s\",\n", prop.name);
    std::printf("    \"multi_processor_count\": %d,\n", prop.multiProcessorCount);
    std::printf("    \"warp_size\": %d,\n", prop.warpSize);
    std::printf("    \"max_threads_per_multiprocessor\": %d,\n", prop.maxThreadsPerMultiProcessor);
    std::printf("    \"max_threads_per_block\": %d,\n", prop.maxThreadsPerBlock);
    std::printf("    \"regs_per_multiprocessor\": %d,\n", prop.regsPerMultiprocessor);
    std::printf("    \"regs_per_block\": %d,\n", prop.regsPerBlock);
    std::printf("    \"shared_mem_per_multiprocessor\": %zu,\n", prop.sharedMemPerMultiprocessor);
    std::printf("    \"shared_mem_per_block\": %zu\n", prop.sharedMemPerBlock);
    std::printf("  },\n");
    std::printf("  \"points\": [");

    bool comma = false;
    run_mt_ladder_for_T<64>(ctx, comma);
    run_mt_ladder_for_T<128>(ctx, comma);
    run_mt_ladder_for_T<192>(ctx, comma);
    run_mt_ladder_for_T<256>(ctx, comma);
    run_mt_ladder_for_T<512>(ctx, comma);

    run_st_ladder(ctx, comma);
    run_smem_ladder(ctx, comma);
    run_concurrent_residency_suite(ctx, comma);

    std::printf("\n  ]\n}\n");
    ctx.cleanup();
    return 0;
}
