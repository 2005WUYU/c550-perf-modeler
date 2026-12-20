// Probe P40 — Staged Global-to-Shared Transfer Modes & Multi-Stage MMA Pipelines (Field 24)
// Compares across pipeline depths D in {1, 2, 3, 4, 8}:
//   (a) Synchronous vector global -> register -> shared staging (`sync_reg_shared`)
//   (b) Verified asynchronous direct global -> BSM `ldg_b128 ..., bsm` staging (`async_bsm`)
// Measures for each (mode, D):
//   - Copy-only service time (K_short=16, K_long=64 -> steady-state II_copy_us)
//   - Compute-only MMA service time at matched D-stage BSM occupancy (K_short=16, K_long=64 -> II_compute_us)
//   - Combined pipeline service time (K_short=16, K_long=64 -> steady-state II_combined_us & fill+drain overhead)
//   - Runtime & compiler resource footprint (regs, shared_bytes, local_bytes=0, occupancy)
//   - Full 64x64 CTA output tile numerical correctness against exact FP64 CPU matrix-multiply reference!

#include "gpu_perf_sim/hw_probe/adapters/maca.hpp"
#include "gpu_perf_sim/hw_probe/common/harness.hpp"
#include "gpu_perf_sim/hw_probe/common/measurement.hpp"
#include "gpu_perf_sim/hw_probe/common/validation.hpp"
#include "gpu_perf_sim/hw_probe/extensions/native_matrix/maca_mma.hpp"
#include "gpu_perf_sim/hw_probe/extensions/native_transfer/maca_bsm.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace mma = gpu_probe::ext::maca_mma;
namespace bsm = gpu_probe::ext::maca_bsm;

namespace {

__device__ __forceinline__ void opaque_vec128(bsm::Vec128& val) {
    int c0 = val[0];
    int c1 = val[1];
    int c2 = val[2];
    int c3 = val[3];
    asm volatile("" : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3));
    val = bsm::Vec128{c0, c1, c2, c3};
}

constexpr int kCtaM = 64;
constexpr int kCtaN = 64;
constexpr int kStageK = 16;
constexpr int kBlockThreads = 256;  // 4 waves of 64 threads

// 4096-byte stage payload: A[64][16] BF16 (2048 B) + B[64][16] BF16 (2048 B) = 256 x Vec128
struct alignas(16) StageTile {
    std::uint16_t A[kCtaM * kStageK];
    std::uint16_t B[kCtaN * kStageK];
};
static_assert(sizeof(StageTile) == 4096, "StageTile must be exactly 4096 bytes (256 x 16B)");

__device__ __forceinline__ void compute_cta_mma_stage(const StageTile& stage,
                                                      int warp_m,
                                                      int warp_n,
                                                      int lane,
                                                      mma::Float4 (&acc)[2][2]) {
    const int mn = lane & 15;
    const int kg = lane >> 4;  // 0..3 -> k = 4*kg .. 4*kg+3

    mma::Int2 a_frag[2];
    mma::Int2 b_frag[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        a_frag[mi] = *reinterpret_cast<const mma::Int2*>(
            &stage.A[(warp_m + mi * 16 + mn) * kStageK + kg * 4]);
    }
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        b_frag[ni] = *reinterpret_cast<const mma::Int2*>(
            &stage.B[(warp_n + ni * 16 + mn) * kStageK + kg * 4]);
    }
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni] = mma::mma_16x16x16_bf16(b_frag[ni], a_frag[mi], acc[mi][ni]);
        }
    }
}

__device__ __forceinline__ void store_cta_output_tile(float* __restrict__ c_cta_base,
                                                      int warp_m,
                                                      int warp_n,
                                                      int lane,
                                                      const mma::Float4 (&acc)[2][2]) {
    const int mn = lane & 15;
    const int kg = lane >> 4;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                int row = warp_m + mi * 16 + mn;
                int col = warp_n + ni * 16 + kg * 4 + v;
                c_cta_base[row * kCtaN + col] = acc[mi][ni][v];
            }
        }
    }
}

// Launch / epilogue empty control kernel (0 stages) for fill/drain baseline subtraction
__global__ __launch_bounds__(kBlockThreads) void p40_empty_control_kernel(
    float* __restrict__ c_out,
    const StageTile* __restrict__ g_stages,
    int sink_gate) {
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0.0f;
    if (sink_gate != 0) {
        v = static_cast<float>(g_stages[0].A[threadIdx.x]);
        c_out[gid] = v;
    }
}

// ============================================================================
// 1. Compute-Only MMA Kernel (matched D-stage BSM footprint & occupancy)
// ============================================================================

template <int D>
__global__ __launch_bounds__(kBlockThreads) void p40_compute_only_kernel(
    float* __restrict__ c_out,
    const StageTile* __restrict__ g_stages,
    int num_k_tiles,
    int stream_tiles_mask,
    int sink_gate) {
    __shared__ StageTile smem_ring[D];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 6;
    const int lane = gpu_probe::lane_id();
    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 32;
    const std::size_t cta_stream_base =
        static_cast<std::size_t>(blockIdx.x & static_cast<unsigned>(stream_tiles_mask)) *
        static_cast<std::size_t>(num_k_tiles);

    // Pre-populate D shared buffers once before the compute-only mainloop
    #pragma unroll
    for (int s = 0; s < D; ++s) {
        int init_k = (s < num_k_tiles) ? s : 0;
        const auto* g_vec = reinterpret_cast<const bsm::Vec128*>(&g_stages[cta_stream_base + init_k]);
        auto* s_vec = reinterpret_cast<bsm::Vec128*>(&smem_ring[s]);
        s_vec[tid] = g_vec[tid];
    }
    gpu_probe::sync_threads();

    mma::Float4 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni] = mma::Float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    #pragma unroll 1
    for (int k_base = 0; k_base < num_k_tiles; k_base += D) {
        #pragma unroll
        for (int s = 0; s < D; ++s) {
            int k = k_base + s;
            if (k < num_k_tiles) {
                compute_cta_mma_stage(smem_ring[s], warp_m, warp_n, lane, acc);
                gpu_probe::sync_threads();
            }
        }
    }

    if (sink_gate != 0) {
        float* c_cta = c_out + static_cast<std::size_t>(blockIdx.x) * (kCtaM * kCtaN);
        store_cta_output_tile(c_cta, warp_m, warp_n, lane, acc);
    }
}

// ============================================================================
// 2. Synchronous Global -> Register -> Shared Copy-Only & Combined Kernels
// ============================================================================

template <int D>
__global__ __launch_bounds__(kBlockThreads) void p40_sync_copy_only_kernel(
    std::uint32_t* __restrict__ copy_sink,
    const StageTile* __restrict__ g_stages,
    int num_k_tiles,
    int stream_tiles_mask,
    int sink_gate) {
    __shared__ StageTile smem_ring[D];

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t cta_stream_base =
        static_cast<std::size_t>(blockIdx.x & static_cast<unsigned>(stream_tiles_mask)) *
        static_cast<std::size_t>(num_k_tiles);
    std::uint32_t fold = 0U;

    if constexpr (D == 1) {
        #pragma unroll 1
        for (int k = 0; k < num_k_tiles; ++k) {
            const auto* g_vec = reinterpret_cast<const bsm::Vec128*>(&g_stages[cta_stream_base + k]);
            auto* s_vec = reinterpret_cast<bsm::Vec128*>(&smem_ring[0]);
            bsm::Vec128 v = g_vec[tid];
            s_vec[tid] = v;
            gpu_probe::sync_threads();
            const auto* s_u32 = reinterpret_cast<const std::uint32_t*>(&smem_ring[0]);
            fold ^= s_u32[tid ^ 32];
            gpu_probe::sync_threads();
        }
    } else {
        bsm::Vec128 reg_pipe[D];
        if (num_k_tiles > 0) {
            const auto* g0 = reinterpret_cast<const bsm::Vec128*>(&g_stages[cta_stream_base]);
            reinterpret_cast<bsm::Vec128*>(&smem_ring[0])[tid] = g0[tid];
        }
        #pragma unroll
        for (int j = 1; j <= D; ++j) {
            if (j < num_k_tiles) {
                const auto* gp = reinterpret_cast<const bsm::Vec128*>(&g_stages[cta_stream_base + j]);
                reg_pipe[j % D] = gp[tid];
                opaque_vec128(reg_pipe[j % D]);
            }
        }
        gpu_probe::sync_threads();

        #pragma unroll 1
        for (int k_base = 0; k_base < num_k_tiles; k_base += D) {
            #pragma unroll
            for (int s = 0; s < D; ++s) {
                int k = k_base + s;
                if (k < num_k_tiles) {
                    const int next_s = (s + 1) % D;
                    if (k + 1 < num_k_tiles) {
                        reinterpret_cast<bsm::Vec128*>(&smem_ring[next_s])[tid] = reg_pipe[next_s];
                    }
                    if (k + D + 1 < num_k_tiles) {
                        const auto* gn = reinterpret_cast<const bsm::Vec128*>(
                            &g_stages[cta_stream_base + k + D + 1]);
                        reg_pipe[next_s] = gn[tid];
                        opaque_vec128(reg_pipe[next_s]);
                    }
                    const auto* s_u32 = reinterpret_cast<const std::uint32_t*>(&smem_ring[s]);
                    fold ^= s_u32[tid ^ 32];
                    gpu_probe::sync_threads();
                }
            }
        }
    }

    if (sink_gate != 0) {
        copy_sink[blockIdx.x * blockDim.x + threadIdx.x] = fold;
    }
}

template <int D>
__global__ __launch_bounds__(kBlockThreads) void p40_sync_combined_kernel(
    float* __restrict__ c_out,
    const StageTile* __restrict__ g_stages,
    int num_k_tiles,
    int stream_tiles_mask,
    int sink_gate) {
    __shared__ StageTile smem_ring[D];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 6;
    const int lane = gpu_probe::lane_id();
    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 32;
    const std::size_t cta_stream_base =
        static_cast<std::size_t>(blockIdx.x & static_cast<unsigned>(stream_tiles_mask)) *
        static_cast<std::size_t>(num_k_tiles);

    mma::Float4 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni] = mma::Float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    if constexpr (D == 1) {
        #pragma unroll 1
        for (int k = 0; k < num_k_tiles; ++k) {
            const auto* g_vec = reinterpret_cast<const bsm::Vec128*>(&g_stages[cta_stream_base + k]);
            auto* s_vec = reinterpret_cast<bsm::Vec128*>(&smem_ring[0]);
            bsm::Vec128 tmp = g_vec[tid];
            s_vec[tid] = tmp;
            gpu_probe::sync_threads();
            compute_cta_mma_stage(smem_ring[0], warp_m, warp_n, lane, acc);
            gpu_probe::sync_threads();
        }
    } else {
        bsm::Vec128 reg_pipe[D];
        if (num_k_tiles > 0) {
            const auto* g0 = reinterpret_cast<const bsm::Vec128*>(&g_stages[cta_stream_base]);
            reinterpret_cast<bsm::Vec128*>(&smem_ring[0])[tid] = g0[tid];
        }
        #pragma unroll
        for (int j = 1; j <= D; ++j) {
            if (j < num_k_tiles) {
                const auto* gp = reinterpret_cast<const bsm::Vec128*>(&g_stages[cta_stream_base + j]);
                reg_pipe[j % D] = gp[tid];
                opaque_vec128(reg_pipe[j % D]);
            }
        }
        gpu_probe::sync_threads();

        #pragma unroll 1
        for (int k_base = 0; k_base < num_k_tiles; k_base += D) {
            #pragma unroll
            for (int s = 0; s < D; ++s) {
                int k = k_base + s;
                if (k < num_k_tiles) {
                    const int next_s = (s + 1) % D;
                    if (k + 1 < num_k_tiles) {
                        reinterpret_cast<bsm::Vec128*>(&smem_ring[next_s])[tid] = reg_pipe[next_s];
                    }
                    if (k + D + 1 < num_k_tiles) {
                        const auto* gn = reinterpret_cast<const bsm::Vec128*>(
                            &g_stages[cta_stream_base + k + D + 1]);
                        reg_pipe[next_s] = gn[tid];
                        opaque_vec128(reg_pipe[next_s]);
                    }
                    compute_cta_mma_stage(smem_ring[s], warp_m, warp_n, lane, acc);
                    gpu_probe::sync_threads();
                }
            }
        }
    }

    if (sink_gate != 0) {
        float* c_cta = c_out + static_cast<std::size_t>(blockIdx.x) * (kCtaM * kCtaN);
        store_cta_output_tile(c_cta, warp_m, warp_n, lane, acc);
    }
}

// ============================================================================
// 3. Verified Asynchronous Direct Global -> BSM (`ldg_b128 ..., bsm`) Kernels
// ============================================================================

template <int D>
__global__ __launch_bounds__(kBlockThreads) void p40_async_bsm_copy_only_kernel(
    std::uint32_t* __restrict__ copy_sink,
    const StageTile* __restrict__ g_stages,
    int num_k_tiles,
    int stream_tiles_mask,
    int sink_gate) {
    __shared__ StageTile smem_ring[D];

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t cta_stream_base =
        static_cast<std::size_t>(blockIdx.x & static_cast<unsigned>(stream_tiles_mask)) *
        static_cast<std::size_t>(num_k_tiles);
    std::uint32_t fold = 0U;

    if constexpr (D == 1) {
        #pragma unroll 1
        for (int k = 0; k < num_k_tiles; ++k) {
            const auto* g_vec = reinterpret_cast<const bsm::Vec128*>(&g_stages[cta_stream_base + k]);
            auto* s_vec = reinterpret_cast<bsm::Vec128*>(&smem_ring[0]);
            bsm::ldg_b128_bsm_async(&s_vec[tid], &g_vec[tid]);
            bsm::wait_gvmcnt_and_sync_cta<0>();
            const auto* s_u32 = reinterpret_cast<const std::uint32_t*>(&smem_ring[0]);
            fold ^= s_u32[tid ^ 32];
            bsm::wait_bsmcnt<0>();
            gpu_probe::sync_threads();
        }
    } else {
        // Prologue: pre-issue D-1 stages (0 .. D-2), retire stage 0 leaving D-2 stages in flight
        #pragma unroll
        for (int p = 0; p < D - 1; ++p) {
            if (p < num_k_tiles) {
                const auto* gp = reinterpret_cast<const bsm::Vec128*>(&g_stages[cta_stream_base + p]);
                auto* sp = reinterpret_cast<bsm::Vec128*>(&smem_ring[p]);
                bsm::ldg_b128_bsm_async(&sp[tid], &gp[tid]);
            }
        }
        if (num_k_tiles >= D - 1) {
            bsm::wait_gvmcnt<D - 2>();
        } else {
            bsm::wait_gvmcnt<0>();
        }
        gpu_probe::sync_threads();

        #pragma unroll 1
        for (int k_base = 0; k_base < num_k_tiles; k_base += D) {
            #pragma unroll
            for (int s = 0; s < D; ++s) {
                int k = k_base + s;
                if (k < num_k_tiles) {
                    const int issue_s = (s + D - 1) % D;
                    if (k + D - 1 < num_k_tiles) {
                        const auto* gn = reinterpret_cast<const bsm::Vec128*>(
                            &g_stages[cta_stream_base + k + D - 1]);
                        auto* sn = reinterpret_cast<bsm::Vec128*>(&smem_ring[issue_s]);
                        bsm::ldg_b128_bsm_async(&sn[tid], &gn[tid]);
                    }
                    const auto* s_u32 = reinterpret_cast<const std::uint32_t*>(&smem_ring[s]);
                    fold ^= s_u32[tid ^ 32];
                    bsm::wait_bsmcnt<0>();
                    if (k + D - 1 < num_k_tiles) {
                        bsm::wait_gvmcnt<D - 2>();
                    } else {
                        bsm::wait_gvmcnt<0>();
                    }
                    gpu_probe::sync_threads();
                }
            }
        }
    }

    if (sink_gate != 0) {
        copy_sink[blockIdx.x * blockDim.x + threadIdx.x] = fold;
    }
}

template <int D>
__global__ __launch_bounds__(kBlockThreads) void p40_async_bsm_combined_kernel(
    float* __restrict__ c_out,
    const StageTile* __restrict__ g_stages,
    int num_k_tiles,
    int stream_tiles_mask,
    int sink_gate) {
    __shared__ StageTile smem_ring[D];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 6;
    const int lane = gpu_probe::lane_id();
    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 32;
    const std::size_t cta_stream_base =
        static_cast<std::size_t>(blockIdx.x & static_cast<unsigned>(stream_tiles_mask)) *
        static_cast<std::size_t>(num_k_tiles);

    mma::Float4 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni] = mma::Float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    if constexpr (D == 1) {
        #pragma unroll 1
        for (int k = 0; k < num_k_tiles; ++k) {
            const auto* g_vec = reinterpret_cast<const bsm::Vec128*>(&g_stages[cta_stream_base + k]);
            auto* s_vec = reinterpret_cast<bsm::Vec128*>(&smem_ring[0]);
            bsm::ldg_b128_bsm_async(&s_vec[tid], &g_vec[tid]);
            bsm::wait_gvmcnt_and_sync_cta<0>();
            compute_cta_mma_stage(smem_ring[0], warp_m, warp_n, lane, acc);
            bsm::wait_bsmcnt<0>();
            gpu_probe::sync_threads();
        }
    } else {
        // Prologue: pre-issue D-1 stages (0 .. D-2), retire stage 0 leaving D-2 stages in flight
        #pragma unroll
        for (int p = 0; p < D - 1; ++p) {
            if (p < num_k_tiles) {
                const auto* gp = reinterpret_cast<const bsm::Vec128*>(&g_stages[cta_stream_base + p]);
                auto* sp = reinterpret_cast<bsm::Vec128*>(&smem_ring[p]);
                bsm::ldg_b128_bsm_async(&sp[tid], &gp[tid]);
            }
        }
        if (num_k_tiles >= D - 1) {
            bsm::wait_gvmcnt<D - 2>();
        } else {
            bsm::wait_gvmcnt<0>();
        }
        gpu_probe::sync_threads();

        #pragma unroll 1
        for (int k_base = 0; k_base < num_k_tiles; k_base += D) {
            #pragma unroll
            for (int s = 0; s < D; ++s) {
                int k = k_base + s;
                if (k < num_k_tiles) {
                    const int issue_s = (s + D - 1) % D;
                    if (k + D - 1 < num_k_tiles) {
                        const auto* gn = reinterpret_cast<const bsm::Vec128*>(
                            &g_stages[cta_stream_base + k + D - 1]);
                        auto* sn = reinterpret_cast<bsm::Vec128*>(&smem_ring[issue_s]);
                        bsm::ldg_b128_bsm_async(&sn[tid], &gn[tid]);
                    }
                    compute_cta_mma_stage(smem_ring[s], warp_m, warp_n, lane, acc);
                    bsm::wait_bsmcnt<0>();
                    if (k + D - 1 < num_k_tiles) {
                        bsm::wait_gvmcnt<D - 2>();
                    } else {
                        bsm::wait_gvmcnt<0>();
                    }
                    gpu_probe::sync_threads();
                }
            }
        }
    }

    if (sink_gate != 0) {
        float* c_cta = c_out + static_cast<std::size_t>(blockIdx.x) * (kCtaM * kCtaN);
        store_cta_output_tile(c_cta, warp_m, warp_n, lane, acc);
    }
}

struct KernelRuntimeMeta {
    std::string symbol_hint;
    int block_threads = 0;
    int num_regs = 0;
    std::size_t shared_bytes = 0;
    std::size_t local_bytes = 0;
    int max_threads_per_block = 0;
    int occupancy_max_blocks_per_cu = 0;
};

template <typename KernelFn>
KernelRuntimeMeta query_kernel_meta(const std::string& name, KernelFn fn, int block_threads) {
    auto a = gpu_probe::get_kernel_attributes(fn);
    int occ = gpu_probe::occupancy_max_active_blocks(fn, block_threads, 0);
    return KernelRuntimeMeta{
        name, block_threads, a.num_regs, a.shared_bytes, a.local_bytes, a.max_threads_per_block, occ};
}

void write_kernel_meta_json(gpu_probe::JsonWriter& jw, const KernelRuntimeMeta& m) {
    jw.begin_object();
    jw.field("symbol_hint", m.symbol_hint);
    jw.field("block_threads", m.block_threads);
    jw.field("num_regs", m.num_regs);
    jw.field("shared_bytes", m.shared_bytes);
    jw.field("local_bytes", m.local_bytes);
    jw.field("max_threads_per_block", m.max_threads_per_block);
    jw.field("occupancy_max_blocks_per_cu", m.occupancy_max_blocks_per_cu);
    jw.end_object();
}

void write_sentinel_json(gpu_probe::JsonWriter& jw, const gpu_probe::SentinelDriftReport& r) {
    jw.begin_object();
    jw.field("baseline_median_us", r.baseline_median_us);
    jw.field("current_median_us", r.current_median_us);
    jw.field("current_iqr_us", r.current_iqr_us);
    jw.field("achieved_bandwidth_gbps", r.achieved_bandwidth_gbps);
    jw.field("relative_drift", r.relative_drift);
    jw.field("max_allowed_drift", r.max_allowed_drift);
    jw.field("within_drift_budget", r.within_drift_budget);
    jw.field("numerical_valid", r.numerical_valid);
    jw.field("max_rel_err", r.max_rel_err);
    jw.end_object();
}

void write_tolerance_json(gpu_probe::JsonWriter& jw, const gpu_probe::ToleranceReport& t,
                          const gpu_probe::ChecksumResult& ck) {
    jw.begin_object();
    jw.field("passed", t.passed);
    jw.field("count", t.count);
    jw.field("mismatch_count", t.mismatch_count);
    jw.field("nonfinite_count", t.nonfinite_count);
    jw.field("max_abs_err", t.max_abs_err);
    jw.field("max_rel_err", t.max_rel_err);
    jw.field("checksum_sum_f64", ck.sum_f64);
    jw.field("checksum_l2_f64", ck.l2_norm_f64);
    jw.end_object();
}

struct DepthCase {
    std::string mode_id;
    int depth;
    KernelRuntimeMeta copy_meta;
    KernelRuntimeMeta compute_meta;
    KernelRuntimeMeta combined_meta;
    std::function<void(int, int)> launch_copy;
    std::function<void(int, int)> launch_compute;
    std::function<void(int, int)> launch_combined;
};

template <int D>
DepthCase make_sync_case(unsigned grid_blocks,
                         const gpu_probe::Stream& stream,
                         float* d_c_out,
                         std::uint32_t* d_copy_sink,
                         const StageTile* d_stages,
                         int stream_mask) {
    std::string sfx = "_D" + std::to_string(D);
    return DepthCase{
        "sync_reg_shared",
        D,
        query_kernel_meta("p40_sync_copy_only" + sfx, p40_sync_copy_only_kernel<D>, kBlockThreads),
        query_kernel_meta("p40_compute_only" + sfx, p40_compute_only_kernel<D>, kBlockThreads),
        query_kernel_meta("p40_sync_combined" + sfx, p40_sync_combined_kernel<D>, kBlockThreads),
        [=, &stream](int k_tiles, int sg) {
            gpu_probe::launch_kernel(p40_sync_copy_only_kernel<D>, dim3(grid_blocks),
                                     dim3(kBlockThreads), 0, stream, d_copy_sink, d_stages,
                                     k_tiles, stream_mask, sg);
        },
        [=, &stream](int k_tiles, int sg) {
            gpu_probe::launch_kernel(p40_compute_only_kernel<D>, dim3(grid_blocks),
                                     dim3(kBlockThreads), 0, stream, d_c_out, d_stages, k_tiles,
                                     stream_mask, sg);
        },
        [=, &stream](int k_tiles, int sg) {
            gpu_probe::launch_kernel(p40_sync_combined_kernel<D>, dim3(grid_blocks),
                                     dim3(kBlockThreads), 0, stream, d_c_out, d_stages, k_tiles,
                                     stream_mask, sg);
        }};
}

template <int D>
DepthCase make_async_bsm_case(unsigned grid_blocks,
                              const gpu_probe::Stream& stream,
                              float* d_c_out,
                              std::uint32_t* d_copy_sink,
                              const StageTile* d_stages,
                              int stream_mask) {
    std::string sfx = "_D" + std::to_string(D);
    return DepthCase{
        "async_bsm_128b",
        D,
        query_kernel_meta("p40_async_bsm_copy_only" + sfx, p40_async_bsm_copy_only_kernel<D>,
                          kBlockThreads),
        query_kernel_meta("p40_compute_only" + sfx, p40_compute_only_kernel<D>, kBlockThreads),
        query_kernel_meta("p40_async_bsm_combined" + sfx, p40_async_bsm_combined_kernel<D>,
                          kBlockThreads),
        [=, &stream](int k_tiles, int sg) {
            gpu_probe::launch_kernel(p40_async_bsm_copy_only_kernel<D>, dim3(grid_blocks),
                                     dim3(kBlockThreads), 0, stream, d_copy_sink, d_stages,
                                     k_tiles, stream_mask, sg);
        },
        [=, &stream](int k_tiles, int sg) {
            gpu_probe::launch_kernel(p40_compute_only_kernel<D>, dim3(grid_blocks),
                                     dim3(kBlockThreads), 0, stream, d_c_out, d_stages, k_tiles,
                                     stream_mask, sg);
        },
        [=, &stream](int k_tiles, int sg) {
            gpu_probe::launch_kernel(p40_async_bsm_combined_kernel<D>, dim3(grid_blocks),
                                     dim3(kBlockThreads), 0, stream, d_c_out, d_stages, k_tiles,
                                     stream_mask, sg);
        }};
}

}  // namespace

int main(int argc, char** argv) {
    auto opts = gpu_probe::parse_cli(argc, argv);
    gpu_probe::set_device(opts.device);
    auto props = gpu_probe::get_device_properties(opts.device);
    gpu_probe::Stream stream;

    double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, stream, 80.0);
    gpu_probe::SentinelSessionMonitor sentinel(props, 64ULL * 1024ULL * 1024ULL, opts.seed);
    auto sentinel_start = sentinel.calibrate_baseline(stream, 3, 7);

    const unsigned grid_blocks =
        static_cast<unsigned>(std::max(1, props.compute_unit_count) * 8);  // 832 CTAs on 104 CUs
    const int k_tiles_short = 16;   // K = 256
    const int k_tiles_long = 64;    // K = 1024
    const int num_stream_ctas = 1024;  // 1024 * 64 * 4096 B = 256 MiB (> L2 cache!)
    const int stream_mask = num_stream_ctas - 1;

    // Initialize deterministic BF16 tiles on host for the first 16 CTA streams and tile-replicate
    // across the 256 MiB device working set with deterministic per-stream variation.
    const int kVerifyCtas = 8;
    const std::size_t host_init_stages = static_cast<std::size_t>(kVerifyCtas) * k_tiles_long;
    auto h_rand_f32 = gpu_probe::init_deterministic_f32(
        host_init_stages * (kCtaM * kStageK + kCtaN * kStageK),
        gpu_probe::make_runtime_seed(opts.seed ^ 0x4040ULL, false), 0.25f, 1.25f);

    std::vector<StageTile> h_verify_stages(host_init_stages);
    std::size_t cursor = 0;
    for (std::size_t s = 0; s < host_init_stages; ++s) {
        for (int i = 0; i < kCtaM * kStageK; ++i) {
            h_verify_stages[s].A[i] = gpu_probe::float_to_bf16_bits_rne(h_rand_f32[cursor++]);
        }
        for (int i = 0; i < kCtaN * kStageK; ++i) {
            h_verify_stages[s].B[i] = gpu_probe::float_to_bf16_bits_rne(h_rand_f32[cursor++]);
        }
    }

    const std::size_t total_device_stages =
        static_cast<std::size_t>(num_stream_ctas) * k_tiles_long;
    auto* d_stages = gpu_probe::malloc_typed<StageTile>(total_device_stages);
    for (int chunk = 0; chunk < num_stream_ctas; chunk += kVerifyCtas) {
        std::size_t dst_off = static_cast<std::size_t>(chunk) * k_tiles_long;
        gpu_probe::memcpy(d_stages + dst_off, h_verify_stages.data(),
                          host_init_stages * sizeof(StageTile),
                          gpu_probe::MemcpyKind::HostToDevice);
    }

    const std::size_t total_c_elems = static_cast<std::size_t>(grid_blocks) * kCtaM * kCtaN;
    auto* d_c_out = gpu_probe::malloc_typed<float>(total_c_elems);
    auto* d_copy_sink =
        gpu_probe::malloc_typed<std::uint32_t>(static_cast<std::size_t>(grid_blocks) * kBlockThreads);

    // Precompute exact FP64 CPU matrix multiplication reference for `kVerifyCtas` full 64x64 tiles
    // at `k_tiles_short = 16` (K = 256): 8 * 64 * 64 = 32,768 output elements!
    const std::size_t verify_c_elems = static_cast<std::size_t>(kVerifyCtas) * kCtaM * kCtaN;
    std::vector<double> ref_c_short(verify_c_elems, 0.0);
    for (int cta = 0; cta < kVerifyCtas; ++cta) {
        // Notice inside device kernels, CTA `cta` indexes `cta_stream_base = cta * num_k_tiles`!
        // For `k_tiles_short`, stages `0 .. k_tiles_short - 1` of CTA `cta` sit at
        // `d_stages[cta * k_tiles_short + k]`, which maps inside `h_verify_stages` at flat stage index
        // `cta * k_tiles_short + k`!
        for (int m = 0; m < kCtaM; ++m) {
            for (int n = 0; n < kCtaN; ++n) {
                double acc_f64 = 0.0;
                for (int kt = 0; kt < k_tiles_short; ++kt) {
                    const StageTile& st =
                        h_verify_stages[static_cast<std::size_t>(cta) * k_tiles_short + kt];
                    for (int kk = 0; kk < kStageK; ++kk) {
                        double av =
                            static_cast<double>(gpu_probe::bf16_bits_to_float(st.A[m * kStageK + kk]));
                        double bv =
                            static_cast<double>(gpu_probe::bf16_bits_to_float(st.B[n * kStageK + kk]));
                        acc_f64 += av * bv;
                    }
                }
                ref_c_short[static_cast<std::size_t>(cta) * (kCtaM * kCtaN) + m * kCtaN + n] = acc_f64;
            }
        }
    }

    // Build all 10 (mode, D) cases: sync D in {1,2,3,4,8} + async_bsm D in {1,2,3,4,8}
    std::vector<DepthCase> cases;
    cases.push_back(make_sync_case<1>(grid_blocks, stream, d_c_out, d_copy_sink, d_stages, stream_mask));
    cases.push_back(make_sync_case<2>(grid_blocks, stream, d_c_out, d_copy_sink, d_stages, stream_mask));
    cases.push_back(make_sync_case<3>(grid_blocks, stream, d_c_out, d_copy_sink, d_stages, stream_mask));
    cases.push_back(make_sync_case<4>(grid_blocks, stream, d_c_out, d_copy_sink, d_stages, stream_mask));
    cases.push_back(make_sync_case<8>(grid_blocks, stream, d_c_out, d_copy_sink, d_stages, stream_mask));

    cases.push_back(make_async_bsm_case<1>(grid_blocks, stream, d_c_out, d_copy_sink, d_stages, stream_mask));
    cases.push_back(make_async_bsm_case<2>(grid_blocks, stream, d_c_out, d_copy_sink, d_stages, stream_mask));
    cases.push_back(make_async_bsm_case<3>(grid_blocks, stream, d_c_out, d_copy_sink, d_stages, stream_mask));
    cases.push_back(make_async_bsm_case<4>(grid_blocks, stream, d_c_out, d_copy_sink, d_stages, stream_mask));
    cases.push_back(make_async_bsm_case<8>(grid_blocks, stream, d_c_out, d_copy_sink, d_stages, stream_mask));

    const std::size_t n_cases = cases.size();  // 10 cases
    bool all_correct = sentinel_start.numerical_valid;

    // 1. Full 8-CTA (32,768-element) output tile numerical verification against FP64 CPU reference
    //    for EVERY ONE of the 10 combined pipeline kernels + non-zero copy-only & compute-only checks!
    std::vector<std::pair<gpu_probe::ToleranceReport, gpu_probe::ChecksumResult>> combined_checks(n_cases);
    std::vector<gpu_probe::ChecksumResult> copy_checks(n_cases), compute_checks(n_cases);

    for (std::size_t i = 0; i < n_cases; ++i) {
        const auto& cs = cases[i];
        all_correct = all_correct && (cs.copy_meta.local_bytes == 0) &&
                      (cs.compute_meta.local_bytes == 0) && (cs.combined_meta.local_bytes == 0);

        // Verify combined full 64x64 tiles against FP64 CPU matrix multiply
        gpu_probe::memset(d_c_out, 0, verify_c_elems * sizeof(float));
        cs.launch_combined(k_tiles_short, 1);
        stream.synchronize();
        std::vector<float> h_c(verify_c_elems);
        gpu_probe::memcpy(h_c.data(), d_c_out, verify_c_elems * sizeof(float),
                          gpu_probe::MemcpyKind::DeviceToHost);
        auto tol = gpu_probe::verify_tolerance(h_c, ref_c_short, 1e-4, 1e-3);
        auto ck = gpu_probe::compute_checksum_f64(h_c);
        combined_checks[i] = std::make_pair(tol, ck);
        all_correct = all_correct && tol.passed;

        // Verify copy-only sink non-zero finite
        gpu_probe::memset(d_copy_sink, 0, 1024 * sizeof(std::uint32_t));
        cs.launch_copy(k_tiles_short, 1);
        stream.synchronize();
        std::vector<std::uint32_t> h_cp(1024);
        gpu_probe::memcpy(h_cp.data(), d_copy_sink, 1024 * sizeof(std::uint32_t),
                          gpu_probe::MemcpyKind::DeviceToHost);
        copy_checks[i] = gpu_probe::compute_checksum_f64(h_cp);
        all_correct = all_correct && copy_checks[i].all_finite && (copy_checks[i].abs_sum_f64 > 0.0);

        // Verify compute-only finite non-zero
        gpu_probe::memset(d_c_out, 0, 4096 * sizeof(float));
        cs.launch_compute(k_tiles_short, 1);
        stream.synchronize();
        std::vector<float> h_cm(4096);
        gpu_probe::memcpy(h_cm.data(), d_c_out, 4096 * sizeof(float),
                          gpu_probe::MemcpyKind::DeviceToHost);
        compute_checks[i] = gpu_probe::compute_checksum_f64(h_cm);
        all_correct =
            all_correct && compute_checks[i].all_finite && (compute_checks[i].abs_sum_f64 > 0.0);
    }

    // 2. Measure launch/empty control baseline
    auto empty_ctrl_meta =
        query_kernel_meta("p40_empty_control_kernel", p40_empty_control_kernel, kBlockThreads);
    auto empty_ctrl_tc = gpu_probe::measure_single_launch(stream, opts.warmup, opts.reps, [&]() {
        gpu_probe::launch_kernel(p40_empty_control_kernel, dim3(grid_blocks), dim3(kBlockThreads),
                                 0, stream, d_c_out, d_stages, 0);
    });
    const double empty_ctrl_us = empty_ctrl_tc.device_us.median;

    // 3. Randomized complete block schedule across all 60 conditions:
    //    10 cases x {copy_short, copy_long, compute_short, compute_long, comb_short, comb_long}
    const std::size_t n_conds = n_cases * 6;
    auto sched = gpu_probe::generate_randomized_trial_order(
        n_conds, opts.blocks, static_cast<std::uint32_t>(opts.seed ^ 0x4040U));

    std::vector<std::vector<double>> copy_short_us(n_cases), copy_long_us(n_cases);
    std::vector<std::vector<double>> comp_short_us(n_cases), comp_long_us(n_cases);
    std::vector<std::vector<double>> comb_short_us(n_cases), comb_long_us(n_cases);

    for (const auto& entry : sched) {
        std::size_t ci = entry.condition_index / 6;
        std::size_t sub = entry.condition_index % 6;
        const auto& cs = cases[ci];
        auto tc = gpu_probe::measure_single_launch(stream, opts.warmup, opts.reps, [&]() {
            switch (sub) {
                case 0: cs.launch_copy(k_tiles_short, 0); break;
                case 1: cs.launch_copy(k_tiles_long, 0); break;
                case 2: cs.launch_compute(k_tiles_short, 0); break;
                case 3: cs.launch_compute(k_tiles_long, 0); break;
                case 4: cs.launch_combined(k_tiles_short, 0); break;
                default: cs.launch_combined(k_tiles_long, 0); break;
            }
        });
        double dev_us = tc.device_us.median;
        switch (sub) {
            case 0: copy_short_us[ci].push_back(dev_us); break;
            case 1: copy_long_us[ci].push_back(dev_us); break;
            case 2: comp_short_us[ci].push_back(dev_us); break;
            case 3: comp_long_us[ci].push_back(dev_us); break;
            case 4: comb_short_us[ci].push_back(dev_us); break;
            default: comb_long_us[ci].push_back(dev_us); break;
        }
    }

    auto sentinel_end = sentinel.check_drift(stream, 0.05, 2, 7);

    // 4. Emit JSON payload
    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p40_staging");
    jw.field("device_id", opts.device);
    jw.field("device_name", props.name);
    jw.field("compute_unit_count", props.compute_unit_count);
    jw.field("wave_width", props.wave_width);
    jw.field("l2_cache_bytes", props.l2_cache_bytes);
    jw.field("dvfs_initial_burn_ms", burn_ms);
    jw.field("blocks", opts.blocks);
    jw.field("reps", opts.reps);
    jw.field("warmup", opts.warmup);
    jw.field("grid_blocks", static_cast<int>(grid_blocks));
    jw.field("block_threads", kBlockThreads);
    jw.field("cta_tile_m", kCtaM);
    jw.field("cta_tile_n", kCtaN);
    jw.field("stage_tile_k", kStageK);
    jw.field("stage_bytes_per_cta", static_cast<int>(sizeof(StageTile)));
    jw.field("k_tiles_short", k_tiles_short);
    jw.field("k_tiles_long", k_tiles_long);
    jw.field("working_set_bytes", total_device_stages * sizeof(StageTile));
    jw.field("empty_control_us", empty_ctrl_us);
    jw.field("all_correct", all_correct);

    jw.key("empty_control_meta");
    write_kernel_meta_json(jw, empty_ctrl_meta);

    jw.key("sentinel");
    jw.begin_object();
    jw.key("start");
    write_sentinel_json(jw, sentinel_start);
    jw.key("end");
    write_sentinel_json(jw, sentinel_end);
    jw.field("max_relative_drift", sentinel_end.relative_drift);
    jw.field("within_drift_budget",
             sentinel_start.within_drift_budget && sentinel_end.within_drift_budget);
    jw.end_object();

    jw.key("staging_cases");
    jw.begin_array();
    const double delta_k = static_cast<double>(k_tiles_long - k_tiles_short);
    const double bytes_long =
        static_cast<double>(grid_blocks) * static_cast<double>(k_tiles_long) * sizeof(StageTile);
    const double flops_long = static_cast<double>(grid_blocks) * static_cast<double>(k_tiles_long) *
                              (2.0 * kCtaM * kCtaN * kStageK);
    const double bytes_per_step_grid = static_cast<double>(grid_blocks) * sizeof(StageTile);
    const double flops_per_step_grid =
        static_cast<double>(grid_blocks) * (2.0 * kCtaM * kCtaN * kStageK);

    for (std::size_t i = 0; i < n_cases; ++i) {
        const auto& cs = cases[i];
        auto st_cp_s = gpu_probe::compute_sample_stats(copy_short_us[i]);
        auto st_cp_l = gpu_probe::compute_sample_stats(copy_long_us[i]);
        auto st_cm_s = gpu_probe::compute_sample_stats(comp_short_us[i]);
        auto st_cm_l = gpu_probe::compute_sample_stats(comp_long_us[i]);
        auto st_cb_s = gpu_probe::compute_sample_stats(comb_short_us[i]);
        auto st_cb_l = gpu_probe::compute_sample_stats(comb_long_us[i]);

        double net_copy_long_us = std::max(1.0, st_cp_l.median - empty_ctrl_us);
        double net_comp_long_us = std::max(1.0, st_cm_l.median - empty_ctrl_us);
        double net_comb_long_us = std::max(1.0, st_cb_l.median - empty_ctrl_us);

        double ii_copy_us = std::max(1e-3, (st_cp_l.median - st_cp_s.median) / delta_k);
        double ii_comp_us = std::max(1e-3, (st_cm_l.median - st_cm_s.median) / delta_k);
        double ii_comb_us = std::max(1e-3, (st_cb_l.median - st_cb_s.median) / delta_k);

        double raw_intercept_us =
            st_cb_s.median - static_cast<double>(k_tiles_short) * ii_comb_us;
        double fill_drain_overhead_us = std::max(0.0, raw_intercept_us - empty_ctrl_us);

        double max_solo_long = std::max(net_copy_long_us, net_comp_long_us);
        double min_solo_long = std::max(1e-9, std::min(net_copy_long_us, net_comp_long_us));
        double chi_stage = (net_comb_long_us - max_solo_long) / min_solo_long;
        double overlap_efficiency =
            (net_copy_long_us + net_comp_long_us - net_comb_long_us) / min_solo_long;
        double pipeline_speedup_vs_serial =
            (net_copy_long_us + net_comp_long_us) / net_comb_long_us;

        double copy_bw_gbps_device = bytes_long / (net_copy_long_us * 1e3);
        double copy_bw_gbps_per_cu =
            copy_bw_gbps_device / static_cast<double>(std::max(1, props.compute_unit_count));
        double steady_copy_bw_gbps_device = bytes_per_step_grid / (ii_copy_us * 1e3);
        double combined_effective_bw_gbps_device = bytes_long / (net_comb_long_us * 1e3);
        double combined_effective_bw_gbps_per_cu =
            combined_effective_bw_gbps_device /
            static_cast<double>(std::max(1, props.compute_unit_count));
        double compute_only_tflops = flops_long / (net_comp_long_us * 1e6);
        double combined_tflops = flops_long / (net_comb_long_us * 1e6);
        double steady_combined_tflops = flops_per_step_grid / (ii_comb_us * 1e6);

        jw.begin_object();
        jw.field("mode_id", cs.mode_id);
        jw.field("pipeline_depth", cs.depth);
        jw.field("copy_short_raw_us", st_cp_s.median);
        jw.field("copy_long_raw_us", st_cp_l.median);
        jw.field("compute_short_raw_us", st_cm_s.median);
        jw.field("compute_long_raw_us", st_cm_l.median);
        jw.field("combined_short_raw_us", st_cb_s.median);
        jw.field("combined_long_raw_us", st_cb_l.median);
        jw.field("combined_long_iqr_us", st_cb_l.iqr);

        jw.field("copy_only_net_us", net_copy_long_us);
        jw.field("compute_only_net_us", net_comp_long_us);
        jw.field("combined_net_us", net_comb_long_us);

        jw.field("steady_ii_copy_us", ii_copy_us);
        jw.field("steady_ii_compute_us", ii_comp_us);
        jw.field("steady_ii_combined_us", ii_comb_us);
        jw.field("fill_drain_overhead_us", fill_drain_overhead_us);

        jw.field("chi_stage", chi_stage);
        jw.field("overlap_efficiency", overlap_efficiency);
        jw.field("pipeline_speedup_vs_serial", pipeline_speedup_vs_serial);

        jw.field("copy_only_bw_gbps_device", copy_bw_gbps_device);
        jw.field("copy_only_bw_gbps_per_cu", copy_bw_gbps_per_cu);
        jw.field("steady_copy_bw_gbps_device", steady_copy_bw_gbps_device);
        jw.field("combined_effective_bw_gbps_device", combined_effective_bw_gbps_device);
        jw.field("combined_effective_bw_gbps_per_cu", combined_effective_bw_gbps_per_cu);
        jw.field("compute_only_tflops", compute_only_tflops);
        jw.field("combined_tflops", combined_tflops);
        jw.field("steady_combined_tflops", steady_combined_tflops);

        jw.field("block_samples_copy_long_us", copy_long_us[i]);
        jw.field("block_samples_compute_long_us", comp_long_us[i]);
        jw.field("block_samples_combined_long_us", comb_long_us[i]);

        jw.key("copy_kernel_meta");
        write_kernel_meta_json(jw, cs.copy_meta);
        jw.key("compute_kernel_meta");
        write_kernel_meta_json(jw, cs.compute_meta);
        jw.key("combined_kernel_meta");
        write_kernel_meta_json(jw, cs.combined_meta);

        jw.key("combined_tile_correctness");
        write_tolerance_json(jw, combined_checks[i].first, combined_checks[i].second);
        jw.field("copy_sink_checksum_f64", copy_checks[i].sum_f64);
        jw.field("compute_only_checksum_f64", compute_checks[i].sum_f64);
        jw.end_object();
    }
    jw.end_array();
    jw.end_object();

    gpu_probe::emit_json_output(opts, jw.str());

    gpu_probe::free(d_copy_sink);
    gpu_probe::free(d_c_out);
    gpu_probe::free(d_stages);

    bool drift_ok = sentinel_start.within_drift_budget && sentinel_end.within_drift_budget;
    return (all_correct && drift_ok) ? 0 : 1;
}
