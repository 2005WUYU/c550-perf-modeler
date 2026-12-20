// Phase 4 Wave 4B: Live 8xC550 Distributed Fabric Probes (F3, F4, F5) & Witnesses (W11, W12)
// Single-process multi-GPU C++17 MACA benchmark with 100% analytical & reference payload checks.

#include "gpu_perf_sim/hw_probe/adapters/maca.hpp"
#include "gpu_perf_sim/hw_probe/common/harness.hpp"

#include <common/maca_bfloat16.h>
#include <mcblas.h>
#include <mccl.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define MCCL_CHECK(expr)                                                                     \
    do {                                                                                     \
        mcclResult_t mccl_rc__ = (expr);                                                     \
        if (mccl_rc__ != mcclSuccess) {                                                      \
            std::fprintf(stderr, "MCCL error at %s:%d (%s): %s (%d)\n", __FILE__, __LINE__,  \
                         #expr, mcclGetErrorString(mccl_rc__), static_cast<int>(mccl_rc__)); \
            std::exit(2);                                                                    \
        }                                                                                    \
    } while (0)

#define MCBLAS_CHECK(expr)                                                                       \
    do {                                                                                         \
        mcblasStatus_t blas_rc__ = (expr);                                                       \
        if (blas_rc__ != MCBLAS_STATUS_SUCCESS) {                                                \
            std::fprintf(stderr, "mcBLAS error at %s:%d (%s): status=%d\n", __FILE__, __LINE__,  \
                         #expr, static_cast<int>(blas_rc__));                                    \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

constexpr std::size_t kKiB = 1024ULL;
constexpr std::size_t kMiB = 1024ULL * 1024ULL;

constexpr std::size_t kCommBufBytes = 256ULL * kMiB;
constexpr std::size_t kGemmABytes = 64ULL * kMiB;       // up to 4096 x 8192 BF16
constexpr std::size_t kGemmAShardBytes = 4ULL * kMiB;   // up to 512 x 4096 BF16
constexpr std::size_t kGemmBBytes = 128ULL * kMiB;      // up to 8192 x 8192 BF16
constexpr std::size_t kGemmCPartialBytes = 64ULL * kMiB;
constexpr std::size_t kGemmCOutBytes = 32ULL * kMiB;    // up to 4096 x 4096 BF16
constexpr std::size_t kTriadNFloat4 = 5592320ULL;       // 3 * 5,592,320 * 16 = 268,431,360 B (~256.00 MiB)
constexpr int kTriadPasses = 8;                         // ~1600 us HBM streaming window matching 64 MiB comm

// ============================================================================
// Device Kernels (Zero Spills, Fixed Launch Bounds)
// ============================================================================

__host__ __device__ __forceinline__ std::uint32_t encode_rank_word(
    std::uint32_t src_rank,
    std::uint32_t dst_rank,
    std::size_t word_idx,
    std::uint32_t salt) noexcept {
    std::uint64_t key = (static_cast<std::uint64_t>(src_rank & 0xFFU) << 56) |
                        (static_cast<std::uint64_t>(dst_rank & 0xFFU) << 48) |
                        (static_cast<std::uint64_t>(salt & 0xFFFFU) << 32) |
                        static_cast<std::uint64_t>(word_idx & 0xFFFFFFFFULL);
    key ^= (key >> 30);
    key *= 0xBF58476D1CE4E5B9ULL;
    key ^= (key >> 27);
    key *= 0x94D049BB133111EBULL;
    key ^= (key >> 31);
    std::uint32_t mixed = static_cast<std::uint32_t>(key ^ (key >> 32));
    mixed ^= ((src_rank & 0xFU) << 28) ^ ((dst_rank & 0xFU) << 24);
    return mixed == 0U ? 0xA5A55A5AU : mixed;
}

__host__ __device__ __forceinline__ float exact_collective_elem_val(
    std::uint32_t slot_rank,
    std::size_t elem_idx,
    std::uint32_t salt) noexcept {
    std::uint64_t h = elem_idx * 1315423911ULL +
                      static_cast<std::uint64_t>(slot_rank) * 2654435761ULL +
                      static_cast<std::uint64_t>(salt) * 2246822519ULL;
    int bucket = static_cast<int>((h >> 5) & 7ULL) - 3;  // in [-3, +4]
    return static_cast<float>(bucket) * 0.125f;          // exact in BF16 and sums across <=8 ranks exact
}

__host__ __device__ __forceinline__ float exact_gemm_a_val(
    std::uint32_t rank,
    int row_m,
    int k_mod16) noexcept {
    std::uint32_t h = static_cast<std::uint32_t>(row_m) * 2654435761U ^
                      (static_cast<std::uint32_t>(k_mod16) * 2246822519U) ^
                      (rank * 3266489917U + 0x9E3779B9U);
    int v = static_cast<int>((h >> 11) % 7U) - 3;  // [-3, 3]
    return static_cast<float>(v) * 0.03125f;       // 1/32, exact dyadic in BF16
}

__host__ __device__ __forceinline__ float exact_gemm_b_val(
    std::uint32_t rank,
    int k_mod16,
    int col_n) noexcept {
    std::uint32_t h = static_cast<std::uint32_t>(col_n) * 2246822519U ^
                      (static_cast<std::uint32_t>(k_mod16) * 3266489917U) ^
                      (rank * 2654435761U + 0x85EBCA6BU);
    int v = static_cast<int>((h >> 13) % 7U) - 3;  // [-3, 3]
    return static_cast<float>(v) * 0.03125f;       // 1/32, exact dyadic in BF16
}

__device__ __forceinline__ unsigned int float_abs_to_ordered_u32(float abs_err) noexcept {
    if (!(abs_err >= 0.0f)) {
        return 0x7F800001U;  // NaN sentinel -> max unsigned int above normal floats
    }
    return __float_as_uint(abs_err);
}

__global__ __launch_bounds__(64) void gate_hold_kernel(
    std::uint64_t spin_iters,
    std::uint64_t* __restrict__ sink) {
    std::uint64_t x = static_cast<std::uint64_t>(threadIdx.x) + 0x9E3779B97F4A7C15ULL;
    #pragma unroll 1
    for (std::uint64_t i = 0; i < spin_iters; ++i) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
    }
    if (threadIdx.x == 0U) {
        *sink = x;
    }
}

__global__ __launch_bounds__(256) void p2p_remote_copy_u4_kernel(
    uint4* __restrict__ remote_dst,
    const uint4* __restrict__ local_src,
    std::size_t n_u4) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::size_t i = tid;
    const std::size_t limit = (n_u4 >= 3ULL * stride) ? (n_u4 - 3ULL * stride) : 0ULL;
    for (; i < limit; i += 4ULL * stride) {
        const uint4 v0 = local_src[i];
        const uint4 v1 = local_src[i + stride];
        const uint4 v2 = local_src[i + 2ULL * stride];
        const uint4 v3 = local_src[i + 3ULL * stride];
        remote_dst[i] = v0;
        remote_dst[i + stride] = v1;
        remote_dst[i + 2ULL * stride] = v2;
        remote_dst[i + 3ULL * stride] = v3;
    }
    for (; i < n_u4; i += stride) {
        remote_dst[i] = local_src[i];
    }
}

// Non-persistent tile streaming triad kernel: each CTA performs 4 float4 triad ops per thread
// and retires immediately (~2 us/CTA), enabling true hardware CTA interleaving with CU/MCCL comm!
__global__ __launch_bounds__(256) void hbm_streaming_triad_f4_kernel(
    float4* __restrict__ c_out,
    const float4* __restrict__ a_in,
    const float4* __restrict__ b_in,
    std::size_t n_u4,
    std::size_t total_virtual_u4,
    float scalar) {
    const std::size_t base_cta = static_cast<std::size_t>(blockIdx.x) * (256ULL * 4ULL);
    #pragma unroll 4
    for (unsigned int u = 0; u < 4U; ++u) {
        const std::size_t v_idx = base_cta + static_cast<std::size_t>(u) * 256ULL + threadIdx.x;
        if (v_idx < total_virtual_u4) {
            const std::size_t idx = v_idx % n_u4;
            const float4 av = a_in[idx];
            const float4 bv = b_in[idx];
            float4 cv;
            cv.x = av.x + scalar * bv.x;
            cv.y = av.y + scalar * bv.y;
            cv.z = av.z + scalar * bv.z;
            cv.w = av.w + scalar * bv.w;
            c_out[idx] = cv;
        }
    }
}

__global__ __launch_bounds__(256) void init_triad_buffers_kernel(
    float4* __restrict__ a_buf,
    float4* __restrict__ b_buf,
    float4* __restrict__ c_buf,
    std::size_t n_u4,
    std::uint32_t rank) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < n_u4; i += stride) {
        float base = static_cast<float>((i + rank * 17ULL) % 1024ULL) * 0.00390625f;
        a_buf[i] = make_float4(base, base + 0.125f, base - 0.25f, base + 0.5f);
        b_buf[i] = make_float4(0.5f, -0.25f, 0.75f, -0.5f);
        c_buf[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

__global__ __launch_bounds__(256) void verify_triad_buffers_kernel(
    const float4* __restrict__ c_buf,
    const float4* __restrict__ a_buf,
    const float4* __restrict__ b_buf,
    std::size_t n_u4,
    float scalar,
    float tol,
    unsigned long long* __restrict__ err_count,
    unsigned int* __restrict__ max_err_bits) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_err = 0ULL;
    float local_max = 0.0f;

    for (std::size_t i = tid; i < n_u4; i += stride) {
        const float4 cv = c_buf[i];
        const float4 av = a_buf[i];
        const float4 bv = b_buf[i];
        const float e0 = fabsf(cv.x - (av.x + scalar * bv.x));
        const float e1 = fabsf(cv.y - (av.y + scalar * bv.y));
        const float e2 = fabsf(cv.z - (av.z + scalar * bv.z));
        const float e3 = fabsf(cv.w - (av.w + scalar * bv.w));
        if (!(e0 <= tol)) local_err++;
        if (!(e1 <= tol)) local_err++;
        if (!(e2 <= tol)) local_err++;
        if (!(e3 <= tol)) local_err++;
        local_max = fmaxf(local_max, fmaxf(fmaxf(e0, e1), fmaxf(e2, e3)));
    }
    if (local_err > 0ULL) {
        atomicAdd(err_count, local_err);
    }
    unsigned int bits = float_abs_to_ordered_u32(local_max);
    if (bits > 0U) {
        atomicMax(max_err_bits, bits);
    }
}

__global__ __launch_bounds__(256) void encode_u4_payload_kernel(
    uint4* __restrict__ buf,
    std::size_t n_u4,
    std::uint32_t src_rank,
    std::uint32_t dst_rank,
    std::uint32_t salt) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < n_u4; i += stride) {
        const std::size_t base = i * 4ULL;
        uint4 v;
        v.x = encode_rank_word(src_rank, dst_rank, base + 0ULL, salt);
        v.y = encode_rank_word(src_rank, dst_rank, base + 1ULL, salt);
        v.z = encode_rank_word(src_rank, dst_rank, base + 2ULL, salt);
        v.w = encode_rank_word(src_rank, dst_rank, base + 3ULL, salt);
        buf[i] = v;
    }
}

__global__ __launch_bounds__(256) void verify_u4_payload_kernel(
    const uint4* __restrict__ buf,
    std::size_t n_u4,
    std::uint32_t src_rank,
    std::uint32_t dst_rank,
    std::uint32_t salt,
    unsigned long long* __restrict__ err_count) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_err = 0ULL;
    for (std::size_t i = tid; i < n_u4; i += stride) {
        const std::size_t base = i * 4ULL;
        const uint4 v = buf[i];
        local_err += static_cast<unsigned long long>(v.x != encode_rank_word(src_rank, dst_rank, base + 0ULL, salt));
        local_err += static_cast<unsigned long long>(v.y != encode_rank_word(src_rank, dst_rank, base + 1ULL, salt));
        local_err += static_cast<unsigned long long>(v.z != encode_rank_word(src_rank, dst_rank, base + 2ULL, salt));
        local_err += static_cast<unsigned long long>(v.w != encode_rank_word(src_rank, dst_rank, base + 3ULL, salt));
    }
    if (local_err > 0ULL) {
        atomicAdd(err_count, local_err);
    }
}

__global__ __launch_bounds__(256) void init_bf16_collective_kernel(
    __maca_bfloat16* __restrict__ buf,
    std::size_t n_elems,
    std::uint32_t slot_rank,
    std::uint32_t salt) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < n_elems; i += stride) {
        buf[i] = __float2bfloat16_rn(exact_collective_elem_val(slot_rank, i, salt));
    }
}

__global__ __launch_bounds__(256) void verify_bf16_reduction_kernel(
    const __maca_bfloat16* __restrict__ buf,
    std::size_t n_elems,
    std::size_t global_elem_offset,
    int num_group_ranks,
    std::uint32_t salt,
    float tol,
    unsigned long long* __restrict__ err_count,
    unsigned int* __restrict__ max_err_bits) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_err = 0ULL;
    float local_max = 0.0f;

    for (std::size_t i = tid; i < n_elems; i += stride) {
        float expected = 0.0f;
        const std::size_t g_idx = global_elem_offset + i;
        for (int q = 0; q < num_group_ranks; ++q) {
            expected += exact_collective_elem_val(static_cast<std::uint32_t>(q), g_idx, salt);
        }
        const float actual = __bfloat162float(buf[i]);
        const float diff = fabsf(actual - expected);
        if (!(diff <= tol)) {
            local_err++;
        }
        local_max = fmaxf(local_max, diff);
    }
    if (local_err > 0ULL) {
        atomicAdd(err_count, local_err);
    }
    unsigned int bits = float_abs_to_ordered_u32(local_max);
    if (bits > 0U) {
        atomicMax(max_err_bits, bits);
    }
}

__global__ __launch_bounds__(256) void init_gemm_a_bf16_kernel(
    __maca_bfloat16* __restrict__ a_buf,
    int m_rows,
    int k_cols,
    int row_offset_global,
    std::uint32_t rank_seed) {
    const std::size_t total = static_cast<std::size_t>(m_rows) * static_cast<std::size_t>(k_cols);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t idx = tid; idx < total; idx += stride) {
        const int r = static_cast<int>(idx / static_cast<std::size_t>(k_cols));
        const int k = static_cast<int>(idx % static_cast<std::size_t>(k_cols));
        a_buf[idx] = __float2bfloat16_rn(exact_gemm_a_val(rank_seed, row_offset_global + r, k & 15));
    }
}

__global__ __launch_bounds__(256) void init_gemm_b_bf16_kernel(
    __maca_bfloat16* __restrict__ b_buf,
    int k_rows,
    int n_cols,
    std::uint32_t rank_seed) {
    const std::size_t total = static_cast<std::size_t>(k_rows) * static_cast<std::size_t>(n_cols);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t idx = tid; idx < total; idx += stride) {
        const int k = static_cast<int>(idx / static_cast<std::size_t>(n_cols));
        const int n = static_cast<int>(idx % static_cast<std::size_t>(n_cols));
        b_buf[idx] = __float2bfloat16_rn(exact_gemm_b_val(rank_seed, k & 15, n));
    }
}

// Analytical exact GEMM / TP8 RowParallel GEMM+AR verification (closed-form period-16 inner product)
__global__ __launch_bounds__(256) void verify_analytical_gemm_bf16_kernel(
    const __maca_bfloat16* __restrict__ c_buf,
    int m_rows,
    int n_cols,
    int k_local,
    int sum_across_ranks,  // 1 for single-GPU / ColParallel GEMM, 8 for TP8 RowParallel GEMM+AR
    std::uint32_t single_rank_seed,
    bool use_shared_a_seed0,
    float tol,
    unsigned long long* __restrict__ err_count,
    unsigned int* __restrict__ max_err_bits) {
    const std::size_t total = static_cast<std::size_t>(m_rows) * static_cast<std::size_t>(n_cols);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const float k_repeats = static_cast<float>(k_local / 16);

    unsigned long long local_err = 0ULL;
    float local_max = 0.0f;

    for (std::size_t idx = tid; idx < total; idx += stride) {
        const int m = static_cast<int>(idx / static_cast<std::size_t>(n_cols));
        const int n = static_cast<int>(idx % static_cast<std::size_t>(n_cols));
        float expected = 0.0f;
        if (sum_across_ranks <= 1) {
            const std::uint32_t a_seed = use_shared_a_seed0 ? 0U : single_rank_seed;
            float s16 = 0.0f;
            #pragma unroll 16
            for (int t = 0; t < 16; ++t) {
                s16 += exact_gemm_a_val(a_seed, m, t) * exact_gemm_b_val(single_rank_seed, t, n);
            }
            expected = k_repeats * s16;
        } else {
            for (int r = 0; r < sum_across_ranks; ++r) {
                float s16 = 0.0f;
                #pragma unroll 16
                for (int t = 0; t < 16; ++t) {
                    s16 += exact_gemm_a_val(static_cast<std::uint32_t>(r), m, t) *
                           exact_gemm_b_val(static_cast<std::uint32_t>(r), t, n);
                }
                expected += k_repeats * s16;
            }
        }
        const float exp_bf16_round = __bfloat162float(__float2bfloat16_rn(expected));
        const float actual = __bfloat162float(c_buf[idx]);
        const float diff = fminf(fabsf(actual - expected), fabsf(actual - exp_bf16_round));
        if (!(diff <= tol)) {
            local_err++;
        }
        local_max = fmaxf(local_max, diff);
    }
    if (local_err > 0ULL) {
        atomicAdd(err_count, local_err);
    }
    unsigned int bits = float_abs_to_ordered_u32(local_max);
    if (bits > 0U) {
        atomicMax(max_err_bits, bits);
    }
}

__global__ __launch_bounds__(256) void verify_bf16_matrix_equiv_kernel(
    const __maca_bfloat16* __restrict__ c_test,
    const __maca_bfloat16* __restrict__ c_ref,
    int test_row_off,
    int ref_row_off,
    int num_rows,
    int n_cols,
    float tol,
    unsigned long long* __restrict__ err_count,
    unsigned int* __restrict__ max_err_bits) {
    const std::size_t total = static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(n_cols);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    unsigned long long local_err = 0ULL;
    float local_max = 0.0f;
    for (std::size_t idx = tid; idx < total; idx += stride) {
        const int r = static_cast<int>(idx / static_cast<std::size_t>(n_cols));
        const int c = static_cast<int>(idx % static_cast<std::size_t>(n_cols));
        const float vt = __bfloat162float(
            c_test[static_cast<std::size_t>(test_row_off + r) * static_cast<std::size_t>(n_cols) + c]);
        const float vr = __bfloat162float(
            c_ref[static_cast<std::size_t>(ref_row_off + r) * static_cast<std::size_t>(n_cols) + c]);
        const float diff = fabsf(vt - vr);
        if (!(diff <= tol)) {
            local_err++;
        }
        local_max = fmaxf(local_max, diff);
    }
    if (local_err > 0ULL) {
        atomicAdd(err_count, local_err);
    }
    unsigned int bits = float_abs_to_ordered_u32(local_max);
    if (bits > 0U) {
        atomicMax(max_err_bits, bits);
    }
}

// ============================================================================
// Partition & Workspace Helpers
// ============================================================================

std::vector<std::size_t> partition_u4_aligned(std::size_t total_bytes, int parts) {
    if ((total_bytes % 16ULL) != 0ULL || parts < 1) {
        throw std::invalid_argument("partition_u4_aligned requires 16-byte multiple and parts >= 1");
    }
    const std::size_t n_u4 = total_bytes / 16ULL;
    const std::size_t q = n_u4 / static_cast<std::size_t>(parts);
    const std::size_t r = n_u4 % static_cast<std::size_t>(parts);
    std::vector<std::size_t> out(static_cast<std::size_t>(parts), 0ULL);
    for (int i = 0; i < parts; ++i) {
        out[static_cast<std::size_t>(i)] = (q + (static_cast<std::size_t>(i) < r ? 1ULL : 0ULL)) * 16ULL;
    }
    return out;
}

std::vector<int> partition_tp8_rows(int total_rows, int chunk_h, int tp_deg = 8) {
    const int per_rank = total_rows / tp_deg;
    const int q = per_rank / chunk_h;
    const int r = per_rank % chunk_h;
    std::vector<int> out(static_cast<std::size_t>(chunk_h), 0);
    for (int i = 0; i < chunk_h; ++i) {
        out[static_cast<std::size_t>(i)] = (q + (i < r ? 1 : 0)) * tp_deg;
    }
    return out;
}

struct KernelRuntimeMeta {
    std::string name;
    int block_threads = 256;
    gpu_probe::KernelAttributes attrs;
    int max_active_blocks_per_cu = 0;
};

struct Phase4Workspace {
    static constexpr int kNumGpus = 8;
    static constexpr int kMaxPeers = 7;
    static constexpr int kMaxChunks = 8;

    std::vector<int> dev_ids;
    std::vector<gpu_probe::DeviceProperties> props;

    mcclComm_t comm_8gpu[8]{};
    mcclComm_t comm_4intra[4]{};
    mcclComm_t comm_4cross[4]{};

    std::vector<mcblasHandle_t> blas_handle;
    std::vector<mcStream_t> join_stream;
    std::vector<mcStream_t> comp_stream;
    std::vector<mcStream_t> comm_stream;
    std::vector<std::vector<mcStream_t>> peer_stream;

    std::vector<mcEvent_t> gate_ev;
    std::vector<mcEvent_t> end_ev;
    std::vector<mcEvent_t> joint_start_ev;
    std::vector<mcEvent_t> joint_end_ev;
    std::vector<mcEvent_t> comp_start_ev;
    std::vector<mcEvent_t> comp_end_ev;
    std::vector<mcEvent_t> comm_start_ev;
    std::vector<mcEvent_t> comm_end_ev;
    std::vector<std::vector<mcEvent_t>> peer_done_ev;
    std::vector<std::vector<mcEvent_t>> chunk_ready_ev;

    std::vector<std::uint8_t*> comm_send_buf;
    std::vector<std::uint8_t*> comm_recv_buf;
    std::vector<__maca_bfloat16*> gemm_A;
    std::vector<__maca_bfloat16*> gemm_A_shard;
    std::vector<__maca_bfloat16*> gemm_B;
    std::vector<__maca_bfloat16*> gemm_C_partial;
    std::vector<__maca_bfloat16*> gemm_C_out;
    std::vector<__maca_bfloat16*> gemm_C_ref;
    std::vector<float4*> triad_A;
    std::vector<float4*> triad_B;
    std::vector<float4*> triad_C;

    std::vector<std::uint64_t*> gate_sink;
    std::vector<unsigned long long*> err_count;
    std::vector<unsigned int*> max_err_bits;

    std::uint32_t salt_counter = 0x1357U;
    std::size_t total_checks = 0;
    std::size_t passed_checks = 0;
    std::size_t failed_checks = 0;

    std::uint32_t next_salt() noexcept {
        salt_counter = (salt_counter + 0x7F4AU) & 0xFFFFU;
        if (salt_counter == 0U) salt_counter = 1U;
        return salt_counter;
    }

    void init() {
        const int visible = gpu_probe::get_device_count();
        if (visible < kNumGpus) {
            std::fprintf(stderr, "ERROR: Phase 4 distributed witness requires 8 GPUs, got %d\n", visible);
            std::exit(1);
        }
        dev_ids.resize(kNumGpus);
        props.resize(kNumGpus);
        for (int g = 0; g < kNumGpus; ++g) {
            dev_ids[g] = g;
            gpu_probe::set_device(g);
            props[g] = gpu_probe::get_device_properties(g);
            for (int p = 0; p < kNumGpus; ++p) {
                if (g == p) continue;
                if (gpu_probe::p2p_can_access(g, p)) {
                    mcError_t rc = mcDeviceEnablePeerAccess(p, 0);
                    if (rc == mcErrorPeerAccessAlreadyEnabled) {
                        (void)mcGetLastError();
                    } else {
                        GPU_CHECK(rc);
                    }
                }
            }
        }

        const int devs8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        const int devs4_intra[4] = {0, 1, 2, 3};
        const int devs4_cross[4] = {0, 1, 4, 5};
        MCCL_CHECK(mcclCommInitAll(comm_8gpu, 8, devs8));
        MCCL_CHECK(mcclCommInitAll(comm_4intra, 4, devs4_intra));
        MCCL_CHECK(mcclCommInitAll(comm_4cross, 4, devs4_cross));

        blas_handle.assign(kNumGpus, nullptr);
        join_stream.assign(kNumGpus, nullptr);
        comp_stream.assign(kNumGpus, nullptr);
        comm_stream.assign(kNumGpus, nullptr);
        peer_stream.assign(kNumGpus, std::vector<mcStream_t>(kMaxPeers, nullptr));

        gate_ev.assign(kNumGpus, nullptr);
        end_ev.assign(kNumGpus, nullptr);
        joint_start_ev.assign(kNumGpus, nullptr);
        joint_end_ev.assign(kNumGpus, nullptr);
        comp_start_ev.assign(kNumGpus, nullptr);
        comp_end_ev.assign(kNumGpus, nullptr);
        comm_start_ev.assign(kNumGpus, nullptr);
        comm_end_ev.assign(kNumGpus, nullptr);
        peer_done_ev.assign(kNumGpus, std::vector<mcEvent_t>(kMaxPeers, nullptr));
        chunk_ready_ev.assign(kNumGpus, std::vector<mcEvent_t>(kMaxChunks, nullptr));

        comm_send_buf.assign(kNumGpus, nullptr);
        comm_recv_buf.assign(kNumGpus, nullptr);
        gemm_A.assign(kNumGpus, nullptr);
        gemm_A_shard.assign(kNumGpus, nullptr);
        gemm_B.assign(kNumGpus, nullptr);
        gemm_C_partial.assign(kNumGpus, nullptr);
        gemm_C_out.assign(kNumGpus, nullptr);
        gemm_C_ref.assign(kNumGpus, nullptr);
        triad_A.assign(kNumGpus, nullptr);
        triad_B.assign(kNumGpus, nullptr);
        triad_C.assign(kNumGpus, nullptr);
        gate_sink.assign(kNumGpus, nullptr);
        err_count.assign(kNumGpus, nullptr);
        max_err_bits.assign(kNumGpus, nullptr);

        for (int g = 0; g < kNumGpus; ++g) {
            gpu_probe::set_device(g);
            GPU_CHECK(mcStreamCreateWithFlags(&join_stream[g], mcStreamNonBlocking));
            GPU_CHECK(mcStreamCreateWithFlags(&comp_stream[g], mcStreamNonBlocking));
            GPU_CHECK(mcStreamCreateWithFlags(&comm_stream[g], mcStreamNonBlocking));
            MCBLAS_CHECK(mcblasCreate(&blas_handle[g]));
            MCBLAS_CHECK(mcblasSetStream(blas_handle[g], comp_stream[g]));

            GPU_CHECK(mcEventCreateWithFlags(&gate_ev[g], mcEventDefault));
            GPU_CHECK(mcEventCreateWithFlags(&end_ev[g], mcEventDefault));
            GPU_CHECK(mcEventCreateWithFlags(&joint_start_ev[g], mcEventDefault));
            GPU_CHECK(mcEventCreateWithFlags(&joint_end_ev[g], mcEventDefault));
            GPU_CHECK(mcEventCreateWithFlags(&comp_start_ev[g], mcEventDefault));
            GPU_CHECK(mcEventCreateWithFlags(&comp_end_ev[g], mcEventDefault));
            GPU_CHECK(mcEventCreateWithFlags(&comm_start_ev[g], mcEventDefault));
            GPU_CHECK(mcEventCreateWithFlags(&comm_end_ev[g], mcEventDefault));

            for (int p = 0; p < kMaxPeers; ++p) {
                GPU_CHECK(mcStreamCreateWithFlags(&peer_stream[g][p], mcStreamNonBlocking));
                GPU_CHECK(mcEventCreateWithFlags(&peer_done_ev[g][p], mcEventDefault));
            }
            for (int h = 0; h < kMaxChunks; ++h) {
                GPU_CHECK(mcEventCreateWithFlags(&chunk_ready_ev[g][h], mcEventDefault));
            }

            comm_send_buf[g] = gpu_probe::malloc_typed<std::uint8_t>(kCommBufBytes);
            comm_recv_buf[g] = gpu_probe::malloc_typed<std::uint8_t>(kCommBufBytes);
            gemm_A[g] = static_cast<__maca_bfloat16*>(gpu_probe::malloc(kGemmABytes));
            gemm_A_shard[g] = static_cast<__maca_bfloat16*>(gpu_probe::malloc(kGemmAShardBytes));
            gemm_B[g] = static_cast<__maca_bfloat16*>(gpu_probe::malloc(kGemmBBytes));
            gemm_C_partial[g] = static_cast<__maca_bfloat16*>(gpu_probe::malloc(kGemmCPartialBytes));
            gemm_C_out[g] = static_cast<__maca_bfloat16*>(gpu_probe::malloc(kGemmCOutBytes));
            gemm_C_ref[g] = static_cast<__maca_bfloat16*>(gpu_probe::malloc(kGemmCOutBytes));

            triad_A[g] = gpu_probe::malloc_typed<float4>(kTriadNFloat4);
            triad_B[g] = gpu_probe::malloc_typed<float4>(kTriadNFloat4);
            triad_C[g] = gpu_probe::malloc_typed<float4>(kTriadNFloat4);

            gate_sink[g] = gpu_probe::malloc_typed<std::uint64_t>(1);
            err_count[g] = gpu_probe::malloc_typed<unsigned long long>(1);
            max_err_bits[g] = gpu_probe::malloc_typed<unsigned int>(1);

            gpu_probe::launch_kernel(init_triad_buffers_kernel, dim3(208), dim3(256), 0, join_stream[g],
                                     triad_A[g], triad_B[g], triad_C[g], kTriadNFloat4,
                                     static_cast<std::uint32_t>(g));
        }
        sync_all();
    }

    void destroy() {
        sync_all();
        for (int g = 0; g < kNumGpus; ++g) {
            gpu_probe::set_device(g);
            gpu_probe::free(comm_send_buf[g]);
            gpu_probe::free(comm_recv_buf[g]);
            gpu_probe::free(gemm_A[g]);
            gpu_probe::free(gemm_A_shard[g]);
            gpu_probe::free(gemm_B[g]);
            gpu_probe::free(gemm_C_partial[g]);
            gpu_probe::free(gemm_C_out[g]);
            gpu_probe::free(gemm_C_ref[g]);
            gpu_probe::free(triad_A[g]);
            gpu_probe::free(triad_B[g]);
            gpu_probe::free(triad_C[g]);
            gpu_probe::free(gate_sink[g]);
            gpu_probe::free(err_count[g]);
            gpu_probe::free(max_err_bits[g]);

            for (int p = 0; p < kMaxPeers; ++p) {
                (void)mcEventDestroy(peer_done_ev[g][p]);
                (void)mcStreamDestroy(peer_stream[g][p]);
            }
            for (int h = 0; h < kMaxChunks; ++h) {
                (void)mcEventDestroy(chunk_ready_ev[g][h]);
            }
            (void)mcEventDestroy(gate_ev[g]);
            (void)mcEventDestroy(end_ev[g]);
            (void)mcEventDestroy(joint_start_ev[g]);
            (void)mcEventDestroy(joint_end_ev[g]);
            (void)mcEventDestroy(comp_start_ev[g]);
            (void)mcEventDestroy(comp_end_ev[g]);
            (void)mcEventDestroy(comm_start_ev[g]);
            (void)mcEventDestroy(comm_end_ev[g]);
            (void)mcblasDestroy(blas_handle[g]);
            (void)mcStreamDestroy(join_stream[g]);
            (void)mcStreamDestroy(comp_stream[g]);
            (void)mcStreamDestroy(comm_stream[g]);
        }
        const int d8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        const int d4i[4] = {0, 1, 2, 3};
        const int d4c[4] = {0, 1, 4, 5};
        for (int i = 0; i < 8; ++i) {
            gpu_probe::set_device(d8[i]);
            (void)mcclCommDestroy(comm_8gpu[i]);
        }
        for (int i = 0; i < 4; ++i) {
            gpu_probe::set_device(d4i[i]);
            (void)mcclCommDestroy(comm_4intra[i]);
        }
        for (int i = 0; i < 4; ++i) {
            gpu_probe::set_device(d4c[i]);
            (void)mcclCommDestroy(comm_4cross[i]);
        }
    }

    void sync_all() const {
        for (int g = 0; g < kNumGpus; ++g) {
            gpu_probe::set_device(g);
            gpu_probe::device_synchronize();
        }
    }

    unsigned choose_copy_blocks(int rank, std::size_t n_u4, int concurrent_streams) const {
        const int cu_cnt = std::max(1, props[rank].compute_unit_count);
        const int cap = std::max(8, (cu_cnt * 2) / std::max(1, concurrent_streams));
        const std::size_t need = std::max<std::size_t>(1ULL, (n_u4 + 255ULL) / 256ULL);
        return static_cast<unsigned>(std::min<std::size_t>(static_cast<std::size_t>(cap), need));
    }

    void reset_err_accum(int rank) const {
        gpu_probe::set_device(rank);
        GPU_CHECK(mcMemsetAsync(err_count[rank], 0, sizeof(unsigned long long), join_stream[rank]));
        GPU_CHECK(mcMemsetAsync(max_err_bits[rank], 0, sizeof(unsigned int), join_stream[rank]));
    }

    float harvest_and_record_check(int rank, const std::string& label) {
        gpu_probe::set_device(rank);
        GPU_CHECK(mcStreamSynchronize(join_stream[rank]));
        unsigned long long h_err = 0ULL;
        unsigned int h_bits = 0U;
        gpu_probe::memcpy(&h_err, err_count[rank], sizeof(unsigned long long),
                          gpu_probe::MemcpyKind::DeviceToHost);
        gpu_probe::memcpy(&h_bits, max_err_bits[rank], sizeof(unsigned int),
                          gpu_probe::MemcpyKind::DeviceToHost);
        float max_abs = 0.0f;
        std::memcpy(&max_abs, &h_bits, sizeof(float));

        total_checks += 1;
        if (h_err != 0ULL || !std::isfinite(max_abs)) {
            failed_checks += 1;
            std::fprintf(stderr, "NUMERIC VERIFICATION FAILED [%s] rank=%d err_count=%llu max_abs=%g\n",
                         label.c_str(), rank, h_err, static_cast<double>(max_abs));
            std::exit(2);
        }
        passed_checks += 1;
        return max_abs;
    }

    static double elapsed_us_raw(mcEvent_t a, mcEvent_t b) {
        float ms = 0.0f;
        GPU_CHECK(mcEventElapsedTime(&ms, a, b));
        return static_cast<double>(ms) * 1000.0;
    }

    void enqueue_rowmajor_bf16_gemm(
        int rank,
        mcStream_t stream,
        const __maca_bfloat16* A_ptr,
        const __maca_bfloat16* B_ptr,
        __maca_bfloat16* C_ptr,
        int m_rows,
        int n_cols,
        int k_dim) const {
        gpu_probe::set_device(rank);
        MCBLAS_CHECK(mcblasSetStream(blas_handle[rank], stream));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        MCBLAS_CHECK(mcblasGemmEx(
            blas_handle[rank],
            MCBLAS_OP_N,
            MCBLAS_OP_N,
            n_cols,
            m_rows,
            k_dim,
            &alpha,
            B_ptr,
            MACA_R_16BF,
            n_cols,
            A_ptr,
            MACA_R_16BF,
            k_dim,
            &beta,
            C_ptr,
            MACA_R_16BF,
            n_cols,
            MCBLAS_COMPUTE_32F,
            MCBLAS_GEMM_DEFAULT));
    }
};

// ============================================================================
// Section 1: F3 + W11 Condition Definitions, Execution & Exact Verification
// ============================================================================

enum class F3W11Kind {
    W11aDmaFanout,
    W11aCuFanout,
    W11aCuStriped7Way,
    W11aMcclBcast,
    W11bCuAllToAll,
    W11bMcclAllToAll,
    W11bCuMoe,
    F3McclAllReduce,
    F3McclAllGather,
    F3McclReduceScatter,
};

struct F3W11Condition {
    std::string condition_id;
    std::string suite;
    std::string mechanism;
    F3W11Kind kind = F3W11Kind::F3McclAllReduce;
    std::vector<int> ranks;
    std::string placement_tag;
    std::size_t payload_bytes = 0;  // per-rank/buffer P for Bcast/AR/AG/RS; cluster total remote bytes for A2A/MoE

    // W11a 7-way stripes
    std::vector<std::size_t> stripe_bytes;
    std::vector<std::size_t> stripe_offsets;

    // W11b 8x8 directed remote byte matrix + sender/receiver offsets & mcclAllToAllv counts
    std::size_t pair_bytes[8][8]{};
    std::size_t tx_offsets[8][8]{};
    std::size_t rx_offsets[8][8]{};
    std::size_t a2a_sendcounts[8][8]{};
    std::size_t a2a_sdispls[8][8]{};
    std::size_t a2a_recvcounts[8][8]{};
    std::size_t a2a_rdispls[8][8]{};

    std::vector<double> samples_us;
    bool numeric_verified = false;
    double max_abs_err = 0.0;
};

void populate_a2a_offsets(F3W11Condition& c) {
    for (int i = 0; i < 8; ++i) {
        std::size_t tx_cur = 0;
        std::size_t rx_cur = 0;
        for (int j = 0; j < 8; ++j) {
            c.tx_offsets[i][j] = tx_cur;
            c.a2a_sendcounts[i][j] = c.pair_bytes[i][j] / sizeof(__maca_bfloat16);
            c.a2a_sdispls[i][j] = tx_cur / sizeof(__maca_bfloat16);
            tx_cur += c.pair_bytes[i][j];

            c.rx_offsets[i][j] = rx_cur;
            c.a2a_recvcounts[i][j] = c.pair_bytes[j][i] / sizeof(__maca_bfloat16);
            c.a2a_rdispls[i][j] = rx_cur / sizeof(__maca_bfloat16);
            rx_cur += c.pair_bytes[j][i];  // rank i receives from j at rx_offsets[i][j]
        }
        if (tx_cur > kCommBufBytes || rx_cur > kCommBufBytes) {
            throw std::runtime_error("W11b buffer overflow in populate_a2a_offsets");
        }
    }
}

void build_w11b_matrices_cpp(
    std::size_t cluster_bytes,
    std::size_t uni[8][8],
    std::size_t rx0[8][8],
    std::size_t tx0[8][8]) {
    std::memset(uni, 0, sizeof(std::size_t) * 64);
    std::memset(rx0, 0, sizeof(std::size_t) * 64);
    std::memset(tx0, 0, sizeof(std::size_t) * 64);

    auto uni_slices = partition_u4_aligned(cluster_bytes, 56);
    int idx = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            if (i != j) uni[i][j] = uni_slices[static_cast<std::size_t>(idx++)];
        }
    }

    const std::size_t hot_vol = cluster_bytes / 2ULL;
    const std::size_t rem_vol = cluster_bytes - hot_vol;
    auto hot_slices = partition_u4_aligned(hot_vol, 7);
    for (int i = 1; i < 8; ++i) {
        rx0[i][0] = hot_slices[static_cast<std::size_t>(i - 1)];
    }
    auto rem_slices = partition_u4_aligned(rem_vol, 49);
    int r_idx = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            if (i != j && j != 0) {
                rx0[i][j] = rem_slices[static_cast<std::size_t>(r_idx++)];
            }
        }
    }
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            tx0[i][j] = rx0[j][i];
        }
    }
}

mcclComm_t* resolve_mccl_clique(Phase4Workspace& ws, const std::string& pl_tag) {
    if (pl_tag == "8gpu") return ws.comm_8gpu;
    if (pl_tag == "4gpu_intra") return ws.comm_4intra;
    if (pl_tag == "4gpu_cross") return ws.comm_4cross;
    throw std::invalid_argument("Unknown placement tag: " + pl_tag);
}

double execute_f3_w11_rep(Phase4Workspace& ws, const F3W11Condition& c) {
    const std::uint64_t hold_iters = 900000ULL;
    gpu_probe::set_device(0);
    gpu_probe::launch_kernel(gate_hold_kernel, dim3(1), dim3(64), 0, ws.join_stream[0],
                             hold_iters, ws.gate_sink[0]);
    GPU_CHECK(mcEventRecord(ws.gate_ev[0], ws.join_stream[0]));

    if (c.kind == F3W11Kind::W11aDmaFanout || c.kind == F3W11Kind::W11aCuFanout) {
        const std::size_t n_u4 = c.payload_bytes / sizeof(uint4);
        const unsigned grid = ws.choose_copy_blocks(0, n_u4, 7);
        gpu_probe::set_device(0);
        for (int p = 0; p < 7; ++p) {
            const int dst_rk = p + 1;
            mcStream_t st = ws.peer_stream[0][p];
            GPU_CHECK(mcStreamWaitEvent(st, ws.gate_ev[0], 0));
            if (c.kind == F3W11Kind::W11aDmaFanout) {
                gpu_probe::memcpy_peer_async(ws.comm_recv_buf[dst_rk], dst_rk,
                                             ws.comm_send_buf[0], 0, c.payload_bytes, st);
            } else {
                gpu_probe::launch_kernel(
                    p2p_remote_copy_u4_kernel, dim3(grid), dim3(256), 0, st,
                    reinterpret_cast<uint4*>(ws.comm_recv_buf[dst_rk]),
                    reinterpret_cast<const uint4*>(ws.comm_send_buf[0]),
                    n_u4);
            }
            GPU_CHECK(mcEventRecord(ws.peer_done_ev[0][p], st));
            GPU_CHECK(mcStreamWaitEvent(ws.join_stream[0], ws.peer_done_ev[0][p], 0));
        }
        GPU_CHECK(mcEventRecord(ws.end_ev[0], ws.join_stream[0]));
        GPU_CHECK(mcEventSynchronize(ws.end_ev[0]));
        return Phase4Workspace::elapsed_us_raw(ws.gate_ev[0], ws.end_ev[0]);
    }

    if (c.kind == F3W11Kind::W11aCuStriped7Way) {
        // Stage 1: Root rank 0 pushes 1/7 slice m to peer m+1 simultaneously on 7 streams
        gpu_probe::set_device(0);
        for (int m = 0; m < 7; ++m) {
            const int peer = m + 1;
            const std::size_t off = c.stripe_offsets[m];
            const std::size_t n_u4 = c.stripe_bytes[m] / sizeof(uint4);
            const unsigned grid = ws.choose_copy_blocks(0, n_u4, 7);
            mcStream_t st = ws.peer_stream[0][m];
            GPU_CHECK(mcStreamWaitEvent(st, ws.gate_ev[0], 0));
            gpu_probe::launch_kernel(
                p2p_remote_copy_u4_kernel, dim3(grid), dim3(256), 0, st,
                reinterpret_cast<uint4*>(ws.comm_recv_buf[peer] + off),
                reinterpret_cast<const uint4*>(ws.comm_send_buf[0] + off),
                n_u4);
            GPU_CHECK(mcEventRecord(ws.peer_done_ev[0][m], st));
            GPU_CHECK(mcStreamWaitEvent(ws.join_stream[0], ws.peer_done_ev[0][m], 0));
        }
        // Stage 2: Each peer m+1 forwards its received slice m to the other 6 peers via CU-push
        for (int m = 0; m < 7; ++m) {
            const int src_peer = m + 1;
            const std::size_t off = c.stripe_offsets[m];
            const std::size_t n_u4 = c.stripe_bytes[m] / sizeof(uint4);
            gpu_probe::set_device(src_peer);
            const unsigned grid = ws.choose_copy_blocks(src_peer, n_u4, 6);
            int slot = 0;
            for (int q = 0; q < 7; ++q) {
                if (q == m) continue;
                const int dst_peer = q + 1;
                mcStream_t st = ws.peer_stream[src_peer][slot];
                GPU_CHECK(mcStreamWaitEvent(st, ws.peer_done_ev[0][m], 0));
                gpu_probe::launch_kernel(
                    p2p_remote_copy_u4_kernel, dim3(grid), dim3(256), 0, st,
                    reinterpret_cast<uint4*>(ws.comm_recv_buf[dst_peer] + off),
                    reinterpret_cast<const uint4*>(ws.comm_recv_buf[src_peer] + off),
                    n_u4);
                GPU_CHECK(mcEventRecord(ws.peer_done_ev[src_peer][slot], st));
                GPU_CHECK(mcStreamWaitEvent(ws.join_stream[src_peer], ws.peer_done_ev[src_peer][slot], 0));
                slot++;
            }
            GPU_CHECK(mcEventRecord(ws.end_ev[src_peer], ws.join_stream[src_peer]));
        }
        gpu_probe::set_device(0);
        for (int p = 1; p < 8; ++p) {
            GPU_CHECK(mcStreamWaitEvent(ws.join_stream[0], ws.end_ev[p], 0));
        }
        GPU_CHECK(mcEventRecord(ws.end_ev[0], ws.join_stream[0]));
        GPU_CHECK(mcEventSynchronize(ws.end_ev[0]));
        return Phase4Workspace::elapsed_us_raw(ws.gate_ev[0], ws.end_ev[0]);
    }

    if (c.kind == F3W11Kind::W11bCuAllToAll || c.kind == F3W11Kind::W11bCuMoe) {
        for (int i = 0; i < 8; ++i) {
            gpu_probe::set_device(i);
            int slot = 0;
            for (int j = 0; j < 8; ++j) {
                if (i == j) continue;
                const std::size_t b = c.pair_bytes[i][j];
                mcStream_t st = ws.peer_stream[i][slot];
                GPU_CHECK(mcStreamWaitEvent(st, ws.gate_ev[0], 0));
                if (b > 0ULL) {
                    const std::size_t n_u4 = b / sizeof(uint4);
                    const unsigned grid = ws.choose_copy_blocks(i, n_u4, 7);
                    gpu_probe::launch_kernel(
                        p2p_remote_copy_u4_kernel, dim3(grid), dim3(256), 0, st,
                        reinterpret_cast<uint4*>(ws.comm_recv_buf[j] + c.rx_offsets[j][i]),
                        reinterpret_cast<const uint4*>(ws.comm_send_buf[i] + c.tx_offsets[i][j]),
                        n_u4);
                }
                GPU_CHECK(mcEventRecord(ws.peer_done_ev[i][slot], st));
                GPU_CHECK(mcStreamWaitEvent(ws.join_stream[i], ws.peer_done_ev[i][slot], 0));
                slot++;
            }
            if (i > 0) {
                GPU_CHECK(mcEventRecord(ws.end_ev[i], ws.join_stream[i]));
            }
        }
        gpu_probe::set_device(0);
        for (int i = 1; i < 8; ++i) {
            GPU_CHECK(mcStreamWaitEvent(ws.join_stream[0], ws.end_ev[i], 0));
        }
        GPU_CHECK(mcEventRecord(ws.end_ev[0], ws.join_stream[0]));
        GPU_CHECK(mcEventSynchronize(ws.end_ev[0]));
        return Phase4Workspace::elapsed_us_raw(ws.gate_ev[0], ws.end_ev[0]);
    }

    if (c.kind == F3W11Kind::W11bMcclAllToAll) {
        for (int i = 0; i < 8; ++i) {
            gpu_probe::set_device(i);
            GPU_CHECK(mcStreamWaitEvent(ws.comm_stream[i], ws.gate_ev[0], 0));
        }
        MCCL_CHECK(mcclGroupStart());
        for (int i = 0; i < 8; ++i) {
            gpu_probe::set_device(i);
            MCCL_CHECK(mcclAllToAllv(ws.comm_send_buf[i], c.a2a_sendcounts[i], c.a2a_sdispls[i],
                                     ws.comm_recv_buf[i], c.a2a_recvcounts[i], c.a2a_rdispls[i],
                                     mcclBfloat16, ws.comm_8gpu[i], ws.comm_stream[i]));
        }
        MCCL_CHECK(mcclGroupEnd());
        for (int i = 0; i < 8; ++i) {
            gpu_probe::set_device(i);
            GPU_CHECK(mcEventRecord(ws.comm_end_ev[i], ws.comm_stream[i]));
        }
        gpu_probe::set_device(0);
        for (int i = 0; i < 8; ++i) {
            GPU_CHECK(mcStreamWaitEvent(ws.join_stream[0], ws.comm_end_ev[i], 0));
        }
        GPU_CHECK(mcEventRecord(ws.end_ev[0], ws.join_stream[0]));
        GPU_CHECK(mcEventSynchronize(ws.end_ev[0]));
        return Phase4Workspace::elapsed_us_raw(ws.gate_ev[0], ws.end_ev[0]);
    }

    // MCCL Collectives: W11aMcclBcast, F3McclAllReduce, F3McclAllGather, F3McclReduceScatter
    mcclComm_t* clique = resolve_mccl_clique(ws, c.placement_tag);
    const int n_rk = static_cast<int>(c.ranks.size());
    for (int q = 0; q < n_rk; ++q) {
        const int rk = c.ranks[q];
        gpu_probe::set_device(rk);
        GPU_CHECK(mcStreamWaitEvent(ws.comm_stream[rk], ws.gate_ev[0], 0));
    }

    MCCL_CHECK(mcclGroupStart());
    for (int q = 0; q < n_rk; ++q) {
        const int rk = c.ranks[q];
        gpu_probe::set_device(rk);
        if (c.kind == F3W11Kind::W11aMcclBcast) {
            const void* sptr = (q == 0) ? ws.comm_send_buf[rk] : ws.comm_recv_buf[rk];
            MCCL_CHECK(mcclBroadcast(sptr, ws.comm_recv_buf[rk],
                                     c.payload_bytes / sizeof(__maca_bfloat16), mcclBfloat16, 0,
                                     clique[q], ws.comm_stream[rk]));
        } else if (c.kind == F3W11Kind::F3McclAllReduce) {
            MCCL_CHECK(mcclAllReduce(ws.comm_send_buf[rk], ws.comm_recv_buf[rk],
                                     c.payload_bytes / sizeof(__maca_bfloat16), mcclBfloat16, mcclSum,
                                     clique[q], ws.comm_stream[rk]));
        } else if (c.kind == F3W11Kind::F3McclAllGather) {
            const std::size_t send_elems = (c.payload_bytes / static_cast<std::size_t>(n_rk)) / sizeof(__maca_bfloat16);
            MCCL_CHECK(mcclAllGather(ws.comm_send_buf[rk], ws.comm_recv_buf[rk],
                                     send_elems, mcclBfloat16, clique[q], ws.comm_stream[rk]));
        } else if (c.kind == F3W11Kind::F3McclReduceScatter) {
            const std::size_t recv_elems = (c.payload_bytes / static_cast<std::size_t>(n_rk)) / sizeof(__maca_bfloat16);
            MCCL_CHECK(mcclReduceScatter(ws.comm_send_buf[rk], ws.comm_recv_buf[rk],
                                         recv_elems, mcclBfloat16, mcclSum, clique[q], ws.comm_stream[rk]));
        }
    }
    MCCL_CHECK(mcclGroupEnd());

    for (int q = 0; q < n_rk; ++q) {
        const int rk = c.ranks[q];
        gpu_probe::set_device(rk);
        GPU_CHECK(mcEventRecord(ws.comm_end_ev[rk], ws.comm_stream[rk]));
    }
    gpu_probe::set_device(0);
    for (int q = 0; q < n_rk; ++q) {
        GPU_CHECK(mcStreamWaitEvent(ws.join_stream[0], ws.comm_end_ev[c.ranks[q]], 0));
    }
    GPU_CHECK(mcEventRecord(ws.end_ev[0], ws.join_stream[0]));
    GPU_CHECK(mcEventSynchronize(ws.end_ev[0]));
    return Phase4Workspace::elapsed_us_raw(ws.gate_ev[0], ws.end_ev[0]);
}

void verify_f3_w11_condition(Phase4Workspace& ws, F3W11Condition& c) {
    const std::uint32_t salt = ws.next_salt();
    double worst_err = 0.0;

    if (c.kind == F3W11Kind::W11aDmaFanout || c.kind == F3W11Kind::W11aCuFanout ||
        c.kind == F3W11Kind::W11aCuStriped7Way || c.kind == F3W11Kind::W11aMcclBcast) {
        const std::size_t n_u4 = c.payload_bytes / sizeof(uint4);
        gpu_probe::set_device(0);
        gpu_probe::launch_kernel(encode_u4_payload_kernel, dim3(208), dim3(256), 0, ws.join_stream[0],
                                 reinterpret_cast<uint4*>(ws.comm_send_buf[0]), n_u4, 0U, 0xFFU, salt);
        for (int r = 0; r < 8; ++r) {
            gpu_probe::set_device(r);
            GPU_CHECK(mcMemsetAsync(ws.comm_recv_buf[r], 0, c.payload_bytes, ws.join_stream[r]));
        }
        ws.sync_all();
        (void)execute_f3_w11_rep(ws, c);
        ws.sync_all();

        for (int r = 1; r < 8; ++r) {
            ws.reset_err_accum(r);
            gpu_probe::launch_kernel(verify_u4_payload_kernel, dim3(208), dim3(256), 0, ws.join_stream[r],
                                     reinterpret_cast<const uint4*>(ws.comm_recv_buf[r]), n_u4, 0U, 0xFFU,
                                     salt, ws.err_count[r]);
            worst_err = std::max<double>(worst_err, ws.harvest_and_record_check(r, c.condition_id));
        }
        c.numeric_verified = true;
        c.max_abs_err = worst_err;
        return;
    }

    if (c.kind == F3W11Kind::W11bCuAllToAll || c.kind == F3W11Kind::W11bMcclAllToAll ||
        c.kind == F3W11Kind::W11bCuMoe) {
        for (int i = 0; i < 8; ++i) {
            gpu_probe::set_device(i);
            std::size_t rx_tot = 0;
            for (int j = 0; j < 8; ++j) {
                rx_tot += c.pair_bytes[j][i];
                const std::size_t b = c.pair_bytes[i][j];
                if (i != j && b > 0ULL) {
                    const std::size_t n_u4 = b / sizeof(uint4);
                    const unsigned grid = ws.choose_copy_blocks(i, n_u4, 1);
                    gpu_probe::launch_kernel(
                        encode_u4_payload_kernel, dim3(grid), dim3(256), 0, ws.join_stream[i],
                        reinterpret_cast<uint4*>(ws.comm_send_buf[i] + c.tx_offsets[i][j]), n_u4,
                        static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), salt);
                }
            }
            if (rx_tot > 0ULL) {
                GPU_CHECK(mcMemsetAsync(ws.comm_recv_buf[i], 0, rx_tot, ws.join_stream[i]));
            }
        }
        ws.sync_all();
        (void)execute_f3_w11_rep(ws, c);
        ws.sync_all();

        for (int dst = 0; dst < 8; ++dst) {
            ws.reset_err_accum(dst);
            for (int src = 0; src < 8; ++src) {
                if (src == dst) continue;
                const std::size_t b = c.pair_bytes[src][dst];
                if (b > 0ULL) {
                    const std::size_t n_u4 = b / sizeof(uint4);
                    const unsigned grid = ws.choose_copy_blocks(dst, n_u4, 1);
                    gpu_probe::launch_kernel(
                        verify_u4_payload_kernel, dim3(grid), dim3(256), 0, ws.join_stream[dst],
                        reinterpret_cast<const uint4*>(ws.comm_recv_buf[dst] + c.rx_offsets[dst][src]),
                        n_u4, static_cast<std::uint32_t>(src), static_cast<std::uint32_t>(dst), salt,
                        ws.err_count[dst]);
                }
            }
            worst_err = std::max<double>(worst_err, ws.harvest_and_record_check(dst, c.condition_id));
        }
        c.numeric_verified = true;
        c.max_abs_err = worst_err;
        return;
    }

    const int n_rk = static_cast<int>(c.ranks.size());
    if (c.kind == F3W11Kind::F3McclAllGather) {
        const std::size_t shard_bytes = c.payload_bytes / static_cast<std::size_t>(n_rk);
        const std::size_t shard_u4 = shard_bytes / sizeof(uint4);
        for (int q = 0; q < n_rk; ++q) {
            const int rk = c.ranks[q];
            gpu_probe::set_device(rk);
            gpu_probe::launch_kernel(encode_u4_payload_kernel, dim3(208), dim3(256), 0, ws.join_stream[rk],
                                     reinterpret_cast<uint4*>(ws.comm_send_buf[rk]), shard_u4,
                                     static_cast<std::uint32_t>(rk), 0xAAU, salt);
            GPU_CHECK(mcMemsetAsync(ws.comm_recv_buf[rk], 0, c.payload_bytes, ws.join_stream[rk]));
        }
        ws.sync_all();
        (void)execute_f3_w11_rep(ws, c);
        ws.sync_all();

        for (int q = 0; q < n_rk; ++q) {
            const int dst_rk = c.ranks[q];
            ws.reset_err_accum(dst_rk);
            for (int src_q = 0; src_q < n_rk; ++src_q) {
                const int src_rk = c.ranks[src_q];
                gpu_probe::launch_kernel(
                    verify_u4_payload_kernel, dim3(208), dim3(256), 0, ws.join_stream[dst_rk],
                    reinterpret_cast<const uint4*>(ws.comm_recv_buf[dst_rk] +
                                                   static_cast<std::size_t>(src_q) * shard_bytes),
                    shard_u4, static_cast<std::uint32_t>(src_rk), 0xAAU, salt, ws.err_count[dst_rk]);
            }
            worst_err = std::max<double>(worst_err, ws.harvest_and_record_check(dst_rk, c.condition_id));
        }
        c.numeric_verified = true;
        c.max_abs_err = worst_err;
        return;
    }

    // F3McclAllReduce or F3McclReduceScatter
    const std::size_t n_elems = c.payload_bytes / sizeof(__maca_bfloat16);
    for (int q = 0; q < n_rk; ++q) {
        const int rk = c.ranks[q];
        gpu_probe::set_device(rk);
        gpu_probe::launch_kernel(init_bf16_collective_kernel, dim3(208), dim3(256), 0, ws.join_stream[rk],
                                 reinterpret_cast<__maca_bfloat16*>(ws.comm_send_buf[rk]), n_elems,
                                 static_cast<std::uint32_t>(q), salt);
        GPU_CHECK(mcMemsetAsync(ws.comm_recv_buf[rk], 0, c.payload_bytes, ws.join_stream[rk]));
    }
    ws.sync_all();
    (void)execute_f3_w11_rep(ws, c);

    for (int q = 0; q < n_rk; ++q) {
        const int rk = c.ranks[q];
        ws.reset_err_accum(rk);
        const std::size_t check_elems =
            (c.kind == F3W11Kind::F3McclAllReduce) ? n_elems : (n_elems / static_cast<std::size_t>(n_rk));
        const std::size_t elem_off =
            (c.kind == F3W11Kind::F3McclAllReduce) ? 0ULL : (static_cast<std::size_t>(q) * check_elems);
        gpu_probe::launch_kernel(
            verify_bf16_reduction_kernel, dim3(208), dim3(256), 0, ws.join_stream[rk],
            reinterpret_cast<const __maca_bfloat16*>(ws.comm_recv_buf[rk]), check_elems, elem_off, n_rk,
            salt, 1.0e-3f, ws.err_count[rk], ws.max_err_bits[rk]);
        worst_err = std::max<double>(worst_err, ws.harvest_and_record_check(rk, c.condition_id));
    }
    c.numeric_verified = true;
    c.max_abs_err = worst_err;
}

// ============================================================================
// Section 2: F4 — 5-Timing Compute-Comm Contention Probe
// ============================================================================

enum class F4ComputeKind {
    GemmComputeHeavy,  // M=4096, N=8192, K=8192 BF16->BF16 FP32 compute
    TriadHbmHeavy,     // 256 MiB float4 triad x 8 streaming passes
};

enum class F4CommKind {
    DmaP2pDuplex64M,   // 0<->1 64 MiB bidirectional mcMemcpyPeerAsync
    CuP2pDuplex64M,    // 0<->1 64 MiB bidirectional CU-push (16 CTAs)
    McclAllReduce64M,  // 8-GPU 64 MiB mcclAllReduce
};

struct F4Condition {
    std::string condition_id;
    std::string compute_regime;
    std::string comm_mechanism;
    std::string transport_mode;
    F4ComputeKind comp_kind = F4ComputeKind::GemmComputeHeavy;
    F4CommKind comm_kind = F4CommKind::DmaP2pDuplex64M;
    std::vector<int> ranks;

    std::vector<double> t_g_solo_samples;
    std::vector<double> t_c_solo_samples;
    std::vector<double> t_g_conc_samples;
    std::vector<double> t_c_conc_samples;
    std::vector<double> t_joint_samples;

    bool numeric_verified = false;
    double max_abs_err_compute = 0.0;
    double max_abs_err_comm = 0.0;
};

void enqueue_f4_compute_on_rank(Phase4Workspace& ws, int rk, F4ComputeKind ck) {
    if (ck == F4ComputeKind::GemmComputeHeavy) {
        ws.enqueue_rowmajor_bf16_gemm(rk, ws.comp_stream[rk], ws.gemm_A[rk], ws.gemm_B[rk],
                                      ws.gemm_C_partial[rk], 4096, 8192, 8192);
    } else {
        gpu_probe::set_device(rk);
        const std::size_t total_virtual_u4 = kTriadNFloat4 * static_cast<std::size_t>(kTriadPasses);
        const unsigned grid = static_cast<unsigned>((total_virtual_u4 + 1023ULL) / 1024ULL);
        gpu_probe::launch_kernel(hbm_streaming_triad_f4_kernel, dim3(grid), dim3(256), 0,
                                 ws.comp_stream[rk], ws.triad_C[rk], ws.triad_A[rk], ws.triad_B[rk],
                                 kTriadNFloat4, total_virtual_u4, 2.5f);
    }
}

void enqueue_f4_comm(Phase4Workspace& ws, F4CommKind mk) {
    constexpr std::size_t kBytes = 64ULL * kMiB;
    constexpr std::size_t kU4 = kBytes / sizeof(uint4);
    if (mk == F4CommKind::DmaP2pDuplex64M) {
        gpu_probe::set_device(0);
        gpu_probe::memcpy_peer_async(ws.comm_recv_buf[1], 1, ws.comm_send_buf[0], 0, kBytes, ws.comm_stream[0]);
        gpu_probe::set_device(1);
        gpu_probe::memcpy_peer_async(ws.comm_recv_buf[0], 0, ws.comm_send_buf[1], 1, kBytes, ws.comm_stream[1]);
    } else if (mk == F4CommKind::CuP2pDuplex64M) {
        // 16 CTAs (~15.4% of 104 CUs) saturates 50 GB/s single link while enabling realistic CU sharing
        constexpr unsigned kCuCommCtas = 16U;
        gpu_probe::set_device(0);
        gpu_probe::launch_kernel(p2p_remote_copy_u4_kernel, dim3(kCuCommCtas), dim3(256), 0, ws.comm_stream[0],
                                 reinterpret_cast<uint4*>(ws.comm_recv_buf[1]),
                                 reinterpret_cast<const uint4*>(ws.comm_send_buf[0]), kU4);
        gpu_probe::set_device(1);
        gpu_probe::launch_kernel(p2p_remote_copy_u4_kernel, dim3(kCuCommCtas), dim3(256), 0, ws.comm_stream[1],
                                 reinterpret_cast<uint4*>(ws.comm_recv_buf[0]),
                                 reinterpret_cast<const uint4*>(ws.comm_send_buf[1]), kU4);
    } else {
        MCCL_CHECK(mcclGroupStart());
        for (int r = 0; r < 8; ++r) {
            gpu_probe::set_device(r);
            MCCL_CHECK(mcclAllReduce(ws.comm_send_buf[r], ws.comm_recv_buf[r],
                                     kBytes / sizeof(__maca_bfloat16), mcclBfloat16, mcclSum,
                                     ws.comm_8gpu[r], ws.comm_stream[r]));
        }
        MCCL_CHECK(mcclGroupEnd());
    }
}

void execute_f4_tuple_rep(
    Phase4Workspace& ws,
    const F4Condition& cond,
    double& out_tg_solo,
    double& out_tc_solo,
    double& out_tg_conc,
    double& out_tc_conc,
    double& out_t_joint) {
    const std::uint64_t hold_iters = 1500000ULL;

    // 1. Solo Compute
    gpu_probe::set_device(0);
    gpu_probe::launch_kernel(gate_hold_kernel, dim3(1), dim3(64), 0, ws.join_stream[0],
                             hold_iters, ws.gate_sink[0]);
    GPU_CHECK(mcEventRecord(ws.gate_ev[0], ws.join_stream[0]));
    for (int rk : cond.ranks) {
        gpu_probe::set_device(rk);
        GPU_CHECK(mcStreamWaitEvent(ws.comp_stream[rk], ws.gate_ev[0], 0));
        GPU_CHECK(mcEventRecord(ws.comp_start_ev[rk], ws.comp_stream[rk]));
        enqueue_f4_compute_on_rank(ws, rk, cond.comp_kind);
        GPU_CHECK(mcEventRecord(ws.comp_end_ev[rk], ws.comp_stream[rk]));
    }
    ws.sync_all();
    out_tg_solo = 0.0;
    for (int rk : cond.ranks) {
        gpu_probe::set_device(rk);
        out_tg_solo = std::max(out_tg_solo,
                               Phase4Workspace::elapsed_us_raw(ws.comp_start_ev[rk], ws.comp_end_ev[rk]));
    }

    // 2. Solo Comm
    gpu_probe::set_device(0);
    gpu_probe::launch_kernel(gate_hold_kernel, dim3(1), dim3(64), 0, ws.join_stream[0],
                             hold_iters, ws.gate_sink[0]);
    GPU_CHECK(mcEventRecord(ws.gate_ev[0], ws.join_stream[0]));
    for (int rk : cond.ranks) {
        gpu_probe::set_device(rk);
        GPU_CHECK(mcStreamWaitEvent(ws.comm_stream[rk], ws.gate_ev[0], 0));
        GPU_CHECK(mcEventRecord(ws.comm_start_ev[rk], ws.comm_stream[rk]));
    }
    enqueue_f4_comm(ws, cond.comm_kind);
    for (int rk : cond.ranks) {
        gpu_probe::set_device(rk);
        GPU_CHECK(mcEventRecord(ws.comm_end_ev[rk], ws.comm_stream[rk]));
    }
    ws.sync_all();
    out_tc_solo = 0.0;
    for (int rk : cond.ranks) {
        gpu_probe::set_device(rk);
        out_tc_solo = std::max(out_tc_solo,
                               Phase4Workspace::elapsed_us_raw(ws.comm_start_ev[rk], ws.comm_end_ev[rk]));
    }

    // 3. Concurrent Compute + Comm (same-device causal event diamond on every participating GPU)
    gpu_probe::set_device(0);
    gpu_probe::launch_kernel(gate_hold_kernel, dim3(1), dim3(64), 0, ws.join_stream[0],
                             hold_iters, ws.gate_sink[0]);
    GPU_CHECK(mcEventRecord(ws.gate_ev[0], ws.join_stream[0]));

    for (int rk : cond.ranks) {
        gpu_probe::set_device(rk);
        GPU_CHECK(mcStreamWaitEvent(ws.join_stream[rk], ws.gate_ev[0], 0));
        GPU_CHECK(mcEventRecord(ws.joint_start_ev[rk], ws.join_stream[rk]));

        GPU_CHECK(mcStreamWaitEvent(ws.comp_stream[rk], ws.joint_start_ev[rk], 0));
        GPU_CHECK(mcEventRecord(ws.comp_start_ev[rk], ws.comp_stream[rk]));
        enqueue_f4_compute_on_rank(ws, rk, cond.comp_kind);
        GPU_CHECK(mcEventRecord(ws.comp_end_ev[rk], ws.comp_stream[rk]));

        GPU_CHECK(mcStreamWaitEvent(ws.comm_stream[rk], ws.joint_start_ev[rk], 0));
        GPU_CHECK(mcEventRecord(ws.comm_start_ev[rk], ws.comm_stream[rk]));
    }
    enqueue_f4_comm(ws, cond.comm_kind);
    for (int rk : cond.ranks) {
        gpu_probe::set_device(rk);
        GPU_CHECK(mcEventRecord(ws.comm_end_ev[rk], ws.comm_stream[rk]));

        GPU_CHECK(mcStreamWaitEvent(ws.join_stream[rk], ws.comp_end_ev[rk], 0));
        GPU_CHECK(mcStreamWaitEvent(ws.join_stream[rk], ws.comm_end_ev[rk], 0));
        GPU_CHECK(mcEventRecord(ws.joint_end_ev[rk], ws.join_stream[rk]));
    }
    ws.sync_all();

    out_tg_conc = 0.0;
    out_tc_conc = 0.0;
    out_t_joint = 0.0;
    for (int rk : cond.ranks) {
        gpu_probe::set_device(rk);
        out_tg_conc = std::max(out_tg_conc,
                               Phase4Workspace::elapsed_us_raw(ws.comp_start_ev[rk], ws.comp_end_ev[rk]));
        out_tc_conc = std::max(out_tc_conc,
                               Phase4Workspace::elapsed_us_raw(ws.comm_start_ev[rk], ws.comm_end_ev[rk]));
        out_t_joint = std::max(out_t_joint,
                               Phase4Workspace::elapsed_us_raw(ws.joint_start_ev[rk], ws.joint_end_ev[rk]));
    }
}

void verify_f4_condition(Phase4Workspace& ws, F4Condition& cond) {
    const std::uint32_t salt = ws.next_salt();
    constexpr std::size_t kCommBytes = 64ULL * kMiB;

    // Initialize compute inputs & zero outputs
    for (int rk : cond.ranks) {
        gpu_probe::set_device(rk);
        if (cond.comp_kind == F4ComputeKind::GemmComputeHeavy) {
            gpu_probe::launch_kernel(init_gemm_a_bf16_kernel, dim3(208), dim3(256), 0, ws.join_stream[rk],
                                     ws.gemm_A[rk], 4096, 8192, 0, static_cast<std::uint32_t>(rk));
            gpu_probe::launch_kernel(init_gemm_b_bf16_kernel, dim3(208), dim3(256), 0, ws.join_stream[rk],
                                     ws.gemm_B[rk], 8192, 8192, static_cast<std::uint32_t>(rk));
            GPU_CHECK(mcMemsetAsync(ws.gemm_C_partial[rk], 0, 4096ULL * 8192ULL * 2ULL, ws.join_stream[rk]));
        } else {
            gpu_probe::launch_kernel(init_triad_buffers_kernel, dim3(208), dim3(256), 0, ws.join_stream[rk],
                                     ws.triad_A[rk], ws.triad_B[rk], ws.triad_C[rk], kTriadNFloat4,
                                     static_cast<std::uint32_t>(rk));
        }
    }

    // Initialize comm inputs & zero outputs
    if (cond.comm_kind == F4CommKind::McclAllReduce64M) {
        const std::size_t n_elems = kCommBytes / sizeof(__maca_bfloat16);
        for (int q = 0; q < 8; ++q) {
            gpu_probe::set_device(q);
            gpu_probe::launch_kernel(init_bf16_collective_kernel, dim3(208), dim3(256), 0, ws.join_stream[q],
                                     reinterpret_cast<__maca_bfloat16*>(ws.comm_send_buf[q]), n_elems,
                                     static_cast<std::uint32_t>(q), salt);
            GPU_CHECK(mcMemsetAsync(ws.comm_recv_buf[q], 0, kCommBytes, ws.join_stream[q]));
        }
    } else {
        const std::size_t n_u4 = kCommBytes / sizeof(uint4);
        for (int r = 0; r < 2; ++r) {
            const int peer = 1 - r;
            gpu_probe::set_device(r);
            gpu_probe::launch_kernel(encode_u4_payload_kernel, dim3(208), dim3(256), 0, ws.join_stream[r],
                                     reinterpret_cast<uint4*>(ws.comm_send_buf[r]), n_u4,
                                     static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(peer), salt);
            GPU_CHECK(mcMemsetAsync(ws.comm_recv_buf[r], 0, kCommBytes, ws.join_stream[r]));
        }
    }
    ws.sync_all();

    // Run concurrent compute + comm pass and verify BOTH outputs simultaneously!
    gpu_probe::set_device(0);
    gpu_probe::launch_kernel(gate_hold_kernel, dim3(1), dim3(64), 0, ws.join_stream[0],
                             1200000ULL, ws.gate_sink[0]);
    GPU_CHECK(mcEventRecord(ws.gate_ev[0], ws.join_stream[0]));
    for (int rk : cond.ranks) {
        gpu_probe::set_device(rk);
        GPU_CHECK(mcStreamWaitEvent(ws.comp_stream[rk], ws.gate_ev[0], 0));
        enqueue_f4_compute_on_rank(ws, rk, cond.comp_kind);
        GPU_CHECK(mcStreamWaitEvent(ws.comm_stream[rk], ws.gate_ev[0], 0));
    }
    enqueue_f4_comm(ws, cond.comm_kind);
    ws.sync_all();

    double max_comp_err = 0.0;
    double max_comm_err = 0.0;
    for (int rk : cond.ranks) {
        ws.reset_err_accum(rk);
        if (cond.comp_kind == F4ComputeKind::GemmComputeHeavy) {
            gpu_probe::launch_kernel(
                verify_analytical_gemm_bf16_kernel, dim3(208), dim3(256), 0, ws.join_stream[rk],
                ws.gemm_C_partial[rk], 4096, 8192, 8192, 1, static_cast<std::uint32_t>(rk), false,
                1.0e-2f, ws.err_count[rk], ws.max_err_bits[rk]);
        } else {
            gpu_probe::launch_kernel(
                verify_triad_buffers_kernel, dim3(208), dim3(256), 0, ws.join_stream[rk],
                ws.triad_C[rk], ws.triad_A[rk], ws.triad_B[rk], kTriadNFloat4, 2.5f, 1.0e-4f,
                ws.err_count[rk], ws.max_err_bits[rk]);
        }
        max_comp_err = std::max<double>(max_comp_err,
                                        ws.harvest_and_record_check(rk, cond.condition_id + ":compute"));
    }

    if (cond.comm_kind == F4CommKind::McclAllReduce64M) {
        const std::size_t n_elems = kCommBytes / sizeof(__maca_bfloat16);
        for (int q = 0; q < 8; ++q) {
            ws.reset_err_accum(q);
            gpu_probe::launch_kernel(
                verify_bf16_reduction_kernel, dim3(208), dim3(256), 0, ws.join_stream[q],
                reinterpret_cast<const __maca_bfloat16*>(ws.comm_recv_buf[q]), n_elems, 0ULL, 8,
                salt, 1.0e-3f, ws.err_count[q], ws.max_err_bits[q]);
            max_comm_err = std::max<double>(max_comm_err,
                                            ws.harvest_and_record_check(q, cond.condition_id + ":comm"));
        }
    } else {
        const std::size_t n_u4 = kCommBytes / sizeof(uint4);
        for (int dst = 0; dst < 2; ++dst) {
            const int src = 1 - dst;
            ws.reset_err_accum(dst);
            gpu_probe::launch_kernel(
                verify_u4_payload_kernel, dim3(208), dim3(256), 0, ws.join_stream[dst],
                reinterpret_cast<const uint4*>(ws.comm_recv_buf[dst]), n_u4,
                static_cast<std::uint32_t>(src), static_cast<std::uint32_t>(dst), salt,
                ws.err_count[dst]);
            max_comm_err = std::max<double>(max_comm_err,
                                            ws.harvest_and_record_check(dst, cond.condition_id + ":comm"));
        }
    }

    cond.numeric_verified = true;
    cond.max_abs_err_compute = max_comp_err;
    cond.max_abs_err_comm = max_comm_err;
}

// ============================================================================
// Section 3: F5 + W12 — Chunked TP8 Pipeline Overlap Closure (H = 1, 2, 3, 4, 8)
// ============================================================================

struct W12ShapeSpec {
    std::string shape_id;
    std::string pattern;  // "row_parallel_gemm_ar" or "ag_col_parallel_gemm"
    int M = 2048;
    int N = 4096;
    int K = 1024;
};

struct W12Condition {
    W12ShapeSpec shape;
    std::string condition_id;
    int chunk_H = 1;
    std::vector<int> chunk_M_rows;

    std::vector<double> serial_unchunked_samples;
    std::vector<double> serial_chunked_samples;
    std::vector<double> overlapped_samples;

    double solo_unchunked_gemm_us = 0.0;
    double solo_unchunked_comm_us = 0.0;
    std::vector<double> solo_chunk_gemm_us;
    std::vector<double> solo_chunk_comm_us;

    bool numeric_verified = false;
    double max_abs_err_analytical = 0.0;
    double max_abs_err_serial_chunked = 0.0;
    double max_abs_err_overlapped = 0.0;
};

void init_w12_shape_buffers(Phase4Workspace& ws, const W12ShapeSpec& sh) {
    const bool is_row_ar = (sh.pattern == "row_parallel_gemm_ar");
    for (int r = 0; r < 8; ++r) {
        gpu_probe::set_device(r);
        if (is_row_ar) {
            gpu_probe::launch_kernel(init_gemm_a_bf16_kernel, dim3(208), dim3(256), 0, ws.join_stream[r],
                                     ws.gemm_A[r], sh.M, sh.K, 0, static_cast<std::uint32_t>(r));
            gpu_probe::launch_kernel(init_gemm_b_bf16_kernel, dim3(208), dim3(256), 0, ws.join_stream[r],
                                     ws.gemm_B[r], sh.K, sh.N, static_cast<std::uint32_t>(r));
        } else {
            const int m_shard = sh.M / 8;
            gpu_probe::launch_kernel(init_gemm_a_bf16_kernel, dim3(208), dim3(256), 0, ws.join_stream[r],
                                     ws.gemm_A_shard[r], m_shard, sh.K, r * m_shard, 0U);
            gpu_probe::launch_kernel(init_gemm_b_bf16_kernel, dim3(208), dim3(256), 0, ws.join_stream[r],
                                     ws.gemm_B[r], sh.K, sh.N, static_cast<std::uint32_t>(r));
        }
    }
    ws.sync_all();
}

enum class W12ScheduleMode {
    SerialUnchunked,
    SerialChunked,
    Overlapped2Stream,
};

double execute_w12_schedule_rep(
    Phase4Workspace& ws,
    const W12Condition& cond,
    W12ScheduleMode mode,
    bool write_to_ref_buf = false) {
    const W12ShapeSpec& sh = cond.shape;
    const bool is_row_ar = (sh.pattern == "row_parallel_gemm_ar");
    const std::uint64_t hold_iters = 1200000ULL;

    gpu_probe::set_device(0);
    gpu_probe::launch_kernel(gate_hold_kernel, dim3(1), dim3(64), 0, ws.join_stream[0],
                             hold_iters, ws.gate_sink[0]);
    GPU_CHECK(mcEventRecord(ws.gate_ev[0], ws.join_stream[0]));

    auto out_buf_for = [&](int r) -> __maca_bfloat16* {
        return write_to_ref_buf ? ws.gemm_C_ref[r] : ws.gemm_C_out[r];
    };

    if (mode == W12ScheduleMode::SerialUnchunked) {
        for (int r = 0; r < 8; ++r) {
            gpu_probe::set_device(r);
            GPU_CHECK(mcStreamWaitEvent(ws.comp_stream[r], ws.gate_ev[0], 0));
        }
        if (is_row_ar) {
            for (int r = 0; r < 8; ++r) {
                ws.enqueue_rowmajor_bf16_gemm(r, ws.comp_stream[r], ws.gemm_A[r], ws.gemm_B[r],
                                              ws.gemm_C_partial[r], sh.M, sh.N, sh.K);
            }
            MCCL_CHECK(mcclGroupStart());
            for (int r = 0; r < 8; ++r) {
                gpu_probe::set_device(r);
                MCCL_CHECK(mcclAllReduce(ws.gemm_C_partial[r], out_buf_for(r),
                                         static_cast<std::size_t>(sh.M) * static_cast<std::size_t>(sh.N),
                                         mcclBfloat16, mcclSum, ws.comm_8gpu[r], ws.comp_stream[r]));
            }
            MCCL_CHECK(mcclGroupEnd());
        } else {
            const std::size_t send_elems =
                static_cast<std::size_t>(sh.M / 8) * static_cast<std::size_t>(sh.K);
            MCCL_CHECK(mcclGroupStart());
            for (int r = 0; r < 8; ++r) {
                gpu_probe::set_device(r);
                MCCL_CHECK(mcclAllGather(ws.gemm_A_shard[r], ws.gemm_A[r], send_elems, mcclBfloat16,
                                         ws.comm_8gpu[r], ws.comp_stream[r]));
            }
            MCCL_CHECK(mcclGroupEnd());
            for (int r = 0; r < 8; ++r) {
                ws.enqueue_rowmajor_bf16_gemm(r, ws.comp_stream[r], ws.gemm_A[r], ws.gemm_B[r],
                                              out_buf_for(r), sh.M, sh.N, sh.K);
            }
        }
        for (int r = 0; r < 8; ++r) {
            gpu_probe::set_device(r);
            GPU_CHECK(mcEventRecord(ws.comp_end_ev[r], ws.comp_stream[r]));
        }
        gpu_probe::set_device(0);
        for (int r = 0; r < 8; ++r) {
            GPU_CHECK(mcStreamWaitEvent(ws.join_stream[0], ws.comp_end_ev[r], 0));
        }
        GPU_CHECK(mcEventRecord(ws.end_ev[0], ws.join_stream[0]));
        GPU_CHECK(mcEventSynchronize(ws.end_ev[0]));
        return Phase4Workspace::elapsed_us_raw(ws.gate_ev[0], ws.end_ev[0]);
    }

    if (mode == W12ScheduleMode::SerialChunked) {
        for (int r = 0; r < 8; ++r) {
            gpu_probe::set_device(r);
            GPU_CHECK(mcStreamWaitEvent(ws.comp_stream[r], ws.gate_ev[0], 0));
        }
        int row_off = 0;
        int rank_row_off = 0;
        for (int h = 0; h < cond.chunk_H; ++h) {
            const int m_h = cond.chunk_M_rows[h];
            const int m_rank_h = m_h / 8;
            if (is_row_ar) {
                for (int r = 0; r < 8; ++r) {
                    ws.enqueue_rowmajor_bf16_gemm(
                        r, ws.comp_stream[r],
                        ws.gemm_A[r] + static_cast<std::size_t>(row_off) * sh.K,
                        ws.gemm_B[r],
                        ws.gemm_C_partial[r] + static_cast<std::size_t>(row_off) * sh.N,
                        m_h, sh.N, sh.K);
                }
                MCCL_CHECK(mcclGroupStart());
                for (int r = 0; r < 8; ++r) {
                    gpu_probe::set_device(r);
                    MCCL_CHECK(mcclAllReduce(
                        ws.gemm_C_partial[r] + static_cast<std::size_t>(row_off) * sh.N,
                        out_buf_for(r) + static_cast<std::size_t>(row_off) * sh.N,
                        static_cast<std::size_t>(m_h) * static_cast<std::size_t>(sh.N),
                        mcclBfloat16, mcclSum, ws.comm_8gpu[r], ws.comp_stream[r]));
                }
                MCCL_CHECK(mcclGroupEnd());
            } else {
                const std::size_t send_elems =
                    static_cast<std::size_t>(m_rank_h) * static_cast<std::size_t>(sh.K);
                MCCL_CHECK(mcclGroupStart());
                for (int r = 0; r < 8; ++r) {
                    gpu_probe::set_device(r);
                    MCCL_CHECK(mcclAllGather(
                        ws.gemm_A_shard[r] + static_cast<std::size_t>(rank_row_off) * sh.K,
                        ws.gemm_A[r] + static_cast<std::size_t>(row_off) * sh.K,
                        send_elems, mcclBfloat16, ws.comm_8gpu[r], ws.comp_stream[r]));
                }
                MCCL_CHECK(mcclGroupEnd());
                for (int r = 0; r < 8; ++r) {
                    ws.enqueue_rowmajor_bf16_gemm(
                        r, ws.comp_stream[r],
                        ws.gemm_A[r] + static_cast<std::size_t>(row_off) * sh.K,
                        ws.gemm_B[r],
                        out_buf_for(r) + static_cast<std::size_t>(row_off) * sh.N,
                        m_h, sh.N, sh.K);
                }
            }
            row_off += m_h;
            rank_row_off += m_rank_h;
        }
        for (int r = 0; r < 8; ++r) {
            gpu_probe::set_device(r);
            GPU_CHECK(mcEventRecord(ws.comp_end_ev[r], ws.comp_stream[r]));
        }
        gpu_probe::set_device(0);
        for (int r = 0; r < 8; ++r) {
            GPU_CHECK(mcStreamWaitEvent(ws.join_stream[0], ws.comp_end_ev[r], 0));
        }
        GPU_CHECK(mcEventRecord(ws.end_ev[0], ws.join_stream[0]));
        GPU_CHECK(mcEventSynchronize(ws.end_ev[0]));
        return Phase4Workspace::elapsed_us_raw(ws.gate_ev[0], ws.end_ev[0]);
    }

    // Overlapped2Stream: pipelined across comp_stream[r] and comm_stream[r]
    for (int r = 0; r < 8; ++r) {
        gpu_probe::set_device(r);
        GPU_CHECK(mcStreamWaitEvent(ws.comp_stream[r], ws.gate_ev[0], 0));
        GPU_CHECK(mcStreamWaitEvent(ws.comm_stream[r], ws.gate_ev[0], 0));
    }

    int row_off = 0;
    int rank_row_off = 0;
    for (int h = 0; h < cond.chunk_H; ++h) {
        const int m_h = cond.chunk_M_rows[h];
        const int m_rank_h = m_h / 8;
        if (is_row_ar) {
            for (int r = 0; r < 8; ++r) {
                ws.enqueue_rowmajor_bf16_gemm(
                    r, ws.comp_stream[r],
                    ws.gemm_A[r] + static_cast<std::size_t>(row_off) * sh.K,
                    ws.gemm_B[r],
                    ws.gemm_C_partial[r] + static_cast<std::size_t>(row_off) * sh.N,
                    m_h, sh.N, sh.K);
                GPU_CHECK(mcEventRecord(ws.chunk_ready_ev[r][h], ws.comp_stream[r]));
                GPU_CHECK(mcStreamWaitEvent(ws.comm_stream[r], ws.chunk_ready_ev[r][h], 0));
            }
            MCCL_CHECK(mcclGroupStart());
            for (int r = 0; r < 8; ++r) {
                gpu_probe::set_device(r);
                MCCL_CHECK(mcclAllReduce(
                    ws.gemm_C_partial[r] + static_cast<std::size_t>(row_off) * sh.N,
                    out_buf_for(r) + static_cast<std::size_t>(row_off) * sh.N,
                    static_cast<std::size_t>(m_h) * static_cast<std::size_t>(sh.N),
                    mcclBfloat16, mcclSum, ws.comm_8gpu[r], ws.comm_stream[r]));
            }
            MCCL_CHECK(mcclGroupEnd());
        } else {
            const std::size_t send_elems =
                static_cast<std::size_t>(m_rank_h) * static_cast<std::size_t>(sh.K);
            MCCL_CHECK(mcclGroupStart());
            for (int r = 0; r < 8; ++r) {
                gpu_probe::set_device(r);
                MCCL_CHECK(mcclAllGather(
                    ws.gemm_A_shard[r] + static_cast<std::size_t>(rank_row_off) * sh.K,
                    ws.gemm_A[r] + static_cast<std::size_t>(row_off) * sh.K,
                    send_elems, mcclBfloat16, ws.comm_8gpu[r], ws.comm_stream[r]));
            }
            MCCL_CHECK(mcclGroupEnd());
            for (int r = 0; r < 8; ++r) {
                gpu_probe::set_device(r);
                GPU_CHECK(mcEventRecord(ws.chunk_ready_ev[r][h], ws.comm_stream[r]));
                GPU_CHECK(mcStreamWaitEvent(ws.comp_stream[r], ws.chunk_ready_ev[r][h], 0));
                ws.enqueue_rowmajor_bf16_gemm(
                    r, ws.comp_stream[r],
                    ws.gemm_A[r] + static_cast<std::size_t>(row_off) * sh.K,
                    ws.gemm_B[r],
                    out_buf_for(r) + static_cast<std::size_t>(row_off) * sh.N,
                    m_h, sh.N, sh.K);
            }
        }
        row_off += m_h;
        rank_row_off += m_rank_h;
    }

    for (int r = 0; r < 8; ++r) {
        gpu_probe::set_device(r);
        GPU_CHECK(mcEventRecord(ws.comp_end_ev[r], ws.comp_stream[r]));
        GPU_CHECK(mcEventRecord(ws.comm_end_ev[r], ws.comm_stream[r]));
    }
    gpu_probe::set_device(0);
    for (int r = 0; r < 8; ++r) {
        GPU_CHECK(mcStreamWaitEvent(ws.join_stream[0], ws.comp_end_ev[r], 0));
        GPU_CHECK(mcStreamWaitEvent(ws.join_stream[0], ws.comm_end_ev[r], 0));
    }
    GPU_CHECK(mcEventRecord(ws.end_ev[0], ws.join_stream[0]));
    GPU_CHECK(mcEventSynchronize(ws.end_ev[0]));
    return Phase4Workspace::elapsed_us_raw(ws.gate_ev[0], ws.end_ev[0]);
}

double measure_w12_solo_gemm_chunk(Phase4Workspace& ws, const W12ShapeSpec& sh, int m_rows, int reps) {
    for (int w = 0; w < 3; ++w) {
        ws.enqueue_rowmajor_bf16_gemm(0, ws.comp_stream[0], ws.gemm_A[0], ws.gemm_B[0],
                                      ws.gemm_C_partial[0], m_rows, sh.N, sh.K);
    }
    gpu_probe::set_device(0);
    GPU_CHECK(mcStreamSynchronize(ws.comp_stream[0]));

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(reps));
    for (int it = 0; it < reps; ++it) {
        gpu_probe::set_device(0);
        GPU_CHECK(mcEventRecord(ws.comp_start_ev[0], ws.comp_stream[0]));
        ws.enqueue_rowmajor_bf16_gemm(0, ws.comp_stream[0], ws.gemm_A[0], ws.gemm_B[0],
                                      ws.gemm_C_partial[0], m_rows, sh.N, sh.K);
        GPU_CHECK(mcEventRecord(ws.comp_end_ev[0], ws.comp_stream[0]));
        GPU_CHECK(mcEventSynchronize(ws.comp_end_ev[0]));
        samples.push_back(Phase4Workspace::elapsed_us_raw(ws.comp_start_ev[0], ws.comp_end_ev[0]));
    }
    return gpu_probe::compute_sample_stats(samples).median;
}

double measure_w12_solo_comm_chunk(Phase4Workspace& ws, const W12ShapeSpec& sh, int m_rows, int reps) {
    const bool is_row_ar = (sh.pattern == "row_parallel_gemm_ar");
    auto run_once = [&]() -> double {
        gpu_probe::set_device(0);
        gpu_probe::launch_kernel(gate_hold_kernel, dim3(1), dim3(64), 0, ws.join_stream[0],
                                 700000ULL, ws.gate_sink[0]);
        GPU_CHECK(mcEventRecord(ws.gate_ev[0], ws.join_stream[0]));
        for (int r = 0; r < 8; ++r) {
            gpu_probe::set_device(r);
            GPU_CHECK(mcStreamWaitEvent(ws.comm_stream[r], ws.gate_ev[0], 0));
        }
        MCCL_CHECK(mcclGroupStart());
        for (int r = 0; r < 8; ++r) {
            gpu_probe::set_device(r);
            if (is_row_ar) {
                MCCL_CHECK(mcclAllReduce(
                    ws.gemm_C_partial[r], ws.gemm_C_out[r],
                    static_cast<std::size_t>(m_rows) * static_cast<std::size_t>(sh.N),
                    mcclBfloat16, mcclSum, ws.comm_8gpu[r], ws.comm_stream[r]));
            } else {
                MCCL_CHECK(mcclAllGather(
                    ws.gemm_A_shard[r], ws.gemm_A[r],
                    static_cast<std::size_t>(m_rows / 8) * static_cast<std::size_t>(sh.K),
                    mcclBfloat16, ws.comm_8gpu[r], ws.comm_stream[r]));
            }
        }
        MCCL_CHECK(mcclGroupEnd());
        for (int r = 0; r < 8; ++r) {
            gpu_probe::set_device(r);
            GPU_CHECK(mcEventRecord(ws.comm_end_ev[r], ws.comm_stream[r]));
        }
        gpu_probe::set_device(0);
        for (int r = 0; r < 8; ++r) {
            GPU_CHECK(mcStreamWaitEvent(ws.join_stream[0], ws.comm_end_ev[r], 0));
        }
        GPU_CHECK(mcEventRecord(ws.end_ev[0], ws.join_stream[0]));
        GPU_CHECK(mcEventSynchronize(ws.end_ev[0]));
        return Phase4Workspace::elapsed_us_raw(ws.gate_ev[0], ws.end_ev[0]);
    };

    for (int w = 0; w < 3; ++w) (void)run_once();
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(reps));
    for (int it = 0; it < reps; ++it) {
        samples.push_back(run_once());
    }
    return gpu_probe::compute_sample_stats(samples).median;
}

void verify_w12_condition(Phase4Workspace& ws, W12Condition& cond) {
    const W12ShapeSpec& sh = cond.shape;
    const bool is_row_ar = (sh.pattern == "row_parallel_gemm_ar");
    const std::size_t out_bytes =
        static_cast<std::size_t>(sh.M) * static_cast<std::size_t>(sh.N) * sizeof(__maca_bfloat16);

    // 1. Produce serial_unchunked reference into gemm_C_ref[0..7] and verify against analytical formula
    for (int r = 0; r < 8; ++r) {
        gpu_probe::set_device(r);
        GPU_CHECK(mcMemsetAsync(ws.gemm_C_ref[r], 0, out_bytes, ws.join_stream[r]));
    }
    ws.sync_all();
    (void)execute_w12_schedule_rep(ws, cond, W12ScheduleMode::SerialUnchunked, true);

    double worst_ana = 0.0;
    for (int r = 0; r < 8; ++r) {
        ws.reset_err_accum(r);
        gpu_probe::launch_kernel(
            verify_analytical_gemm_bf16_kernel, dim3(208), dim3(256), 0, ws.join_stream[r],
            ws.gemm_C_ref[r], sh.M, sh.N, sh.K, is_row_ar ? 8 : 1,
            static_cast<std::uint32_t>(r), !is_row_ar, 1.0e-2f,
            ws.err_count[r], ws.max_err_bits[r]);
        worst_ana = std::max<double>(worst_ana,
                                     ws.harvest_and_record_check(r, cond.condition_id + ":analytical_ref"));
    }

    auto verify_against_ref = [&](const std::string& sched_tag) -> double {
        double worst = 0.0;
        for (int r = 0; r < 8; ++r) {
            ws.reset_err_accum(r);
            if (is_row_ar) {
                gpu_probe::launch_kernel(
                    verify_bf16_matrix_equiv_kernel, dim3(208), dim3(256), 0, ws.join_stream[r],
                    ws.gemm_C_out[r], ws.gemm_C_ref[r], 0, 0, sh.M, sh.N, 1.0e-2f,
                    ws.err_count[r], ws.max_err_bits[r]);
            } else {
                const int full_m_per_rank = sh.M / 8;
                int global_row_off = 0;
                int rank_row_off = 0;
                for (int h = 0; h < cond.chunk_H; ++h) {
                    const int m_h = cond.chunk_M_rows[h];
                    const int m_rank_h = m_h / 8;
                    for (int src_r = 0; src_r < 8; ++src_r) {
                        const int test_off = global_row_off + src_r * m_rank_h;
                        const int ref_off = src_r * full_m_per_rank + rank_row_off;
                        gpu_probe::launch_kernel(
                            verify_bf16_matrix_equiv_kernel, dim3(64), dim3(256), 0, ws.join_stream[r],
                            ws.gemm_C_out[r], ws.gemm_C_ref[r], test_off, ref_off, m_rank_h, sh.N,
                            1.0e-2f, ws.err_count[r], ws.max_err_bits[r]);
                    }
                    global_row_off += m_h;
                    rank_row_off += m_rank_h;
                }
            }
            worst = std::max<double>(worst,
                                     ws.harvest_and_record_check(r, cond.condition_id + ":" + sched_tag));
        }
        return worst;
    };

    // 2. Verify SerialChunked(H) vs SerialUnchunked
    for (int r = 0; r < 8; ++r) {
        gpu_probe::set_device(r);
        GPU_CHECK(mcMemsetAsync(ws.gemm_C_out[r], 0, out_bytes, ws.join_stream[r]));
    }
    ws.sync_all();
    (void)execute_w12_schedule_rep(ws, cond, W12ScheduleMode::SerialChunked, false);
    const double worst_sc = verify_against_ref("serial_chunked");

    // 3. Verify Overlapped(H) vs SerialUnchunked
    for (int r = 0; r < 8; ++r) {
        gpu_probe::set_device(r);
        GPU_CHECK(mcMemsetAsync(ws.gemm_C_out[r], 0, out_bytes, ws.join_stream[r]));
    }
    ws.sync_all();
    (void)execute_w12_schedule_rep(ws, cond, W12ScheduleMode::Overlapped2Stream, false);
    const double worst_ov = verify_against_ref("overlapped");

    cond.numeric_verified = true;
    cond.max_abs_err_analytical = worst_ana;
    cond.max_abs_err_serial_chunked = worst_sc;
    cond.max_abs_err_overlapped = worst_ov;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        gpu_probe::ProbeCliOptions opts = gpu_probe::parse_cli(argc, argv);
        const int num_blocks = std::max(1, opts.blocks);
        const int reps_per_block = std::max(1, (opts.reps + num_blocks - 1) / num_blocks);
        const int warmup_reps = std::max(1, opts.warmup);

        Phase4Workspace ws;
        ws.init();

        gpu_probe::set_device(0);
        std::vector<KernelRuntimeMeta> kernel_metas = {
            {"p2p_remote_copy_u4_kernel",
             256,
             gpu_probe::get_kernel_attributes(p2p_remote_copy_u4_kernel),
             gpu_probe::occupancy_max_active_blocks(p2p_remote_copy_u4_kernel, 256, 0)},
            {"hbm_streaming_triad_f4_kernel",
             256,
             gpu_probe::get_kernel_attributes(hbm_streaming_triad_f4_kernel),
             gpu_probe::occupancy_max_active_blocks(hbm_streaming_triad_f4_kernel, 256, 0)},
            {"gate_hold_kernel",
             64,
             gpu_probe::get_kernel_attributes(gate_hold_kernel),
             gpu_probe::occupancy_max_active_blocks(gate_hold_kernel, 64, 0)},
        };

        // =====================================================================
        // Build Section 1 Conditions (F3 + W11: 60 conditions)
        // =====================================================================
        std::vector<F3W11Condition> f3_w11_conds;
        const std::vector<int> ranks8 = {0, 1, 2, 3, 4, 5, 6, 7};

        for (int sz_mib : {4, 32, 112}) {
            const std::size_t p_bytes = static_cast<std::size_t>(sz_mib) * kMiB;
            auto make_bc = [&](const std::string& mech, F3W11Kind kd) {
                F3W11Condition c;
                c.condition_id = "w11a_" + mech + "_" + std::to_string(sz_mib) + "mib";
                c.suite = "w11a_broadcast";
                c.mechanism = mech;
                c.kind = kd;
                c.ranks = ranks8;
                c.placement_tag = "8gpu";
                c.payload_bytes = p_bytes;
                if (kd == F3W11Kind::W11aCuStriped7Way) {
                    c.stripe_bytes = partition_u4_aligned(p_bytes, 7);
                    c.stripe_offsets.resize(7, 0ULL);
                    std::size_t cur = 0ULL;
                    for (int m = 0; m < 7; ++m) {
                        c.stripe_offsets[m] = cur;
                        cur += c.stripe_bytes[m];
                    }
                }
                f3_w11_conds.push_back(std::move(c));
            };
            make_bc("dma_fanout_1to7", F3W11Kind::W11aDmaFanout);
            make_bc("cu_fanout_1to7", F3W11Kind::W11aCuFanout);
            make_bc("cu_striped_7way_bcast", F3W11Kind::W11aCuStriped7Way);
            make_bc("mccl_broadcast", F3W11Kind::W11aMcclBcast);
        }

        for (int p_mib : {16, 64, 512}) {
            const std::size_t p_cluster = static_cast<std::size_t>(p_mib) * kMiB;
            std::size_t m_uni[8][8], m_rx0[8][8], m_tx0[8][8];
            build_w11b_matrices_cpp(p_cluster, m_uni, m_rx0, m_tx0);

            auto add_a2a = [&](const std::string& prefix, const std::string& dist,
                               F3W11Kind kd, std::size_t mat[8][8]) {
                F3W11Condition c;
                c.condition_id = "w11b_" + prefix + "_" + dist + "_" + std::to_string(p_mib) + "mib";
                c.suite = "w11b_alltoall";
                c.mechanism = prefix + "_" + dist;
                c.kind = kd;
                c.ranks = ranks8;
                c.placement_tag = "8gpu";
                c.payload_bytes = p_cluster;
                std::memcpy(c.pair_bytes, mat, sizeof(std::size_t) * 64);
                populate_a2a_offsets(c);
                f3_w11_conds.push_back(std::move(c));
            };
            add_a2a("cu_alltoall", "uniform", F3W11Kind::W11bCuAllToAll, m_uni);
            add_a2a("cu_alltoall", "hotspot_rx0", F3W11Kind::W11bCuAllToAll, m_rx0);
            add_a2a("cu_alltoall", "hotspot_tx0", F3W11Kind::W11bCuAllToAll, m_tx0);
            add_a2a("mccl_alltoall", "uniform", F3W11Kind::W11bMcclAllToAll, m_uni);
            add_a2a("mccl_alltoall", "hotspot_rx0", F3W11Kind::W11bMcclAllToAll, m_rx0);
        }

        const std::pair<int, int> moe_pairs[3] = {{32, 16}, {128, 64}, {512, 256}};
        for (auto pr : moe_pairs) {
            const int raw_mib = pr.first;
            const int dedup_mib = pr.second;
            const std::size_t dedup_bytes = static_cast<std::size_t>(dedup_mib) * kMiB;
            const std::size_t total_dedup_toks = dedup_bytes / 4096ULL;
            const std::size_t q_tok = total_dedup_toks / 56ULL;
            const std::size_t r_tok = total_dedup_toks % 56ULL;

            F3W11Condition c_raw;
            c_raw.condition_id = "w11b_cu_moe_raw_" + std::to_string(raw_mib) + "mib";
            c_raw.suite = "w11b_moe_dedup";
            c_raw.mechanism = "cu_moe_raw";
            c_raw.kind = F3W11Kind::W11bCuMoe;
            c_raw.ranks = ranks8;
            c_raw.placement_tag = "8gpu";
            c_raw.payload_bytes = static_cast<std::size_t>(raw_mib) * kMiB;

            F3W11Condition c_ded;
            c_ded.condition_id = "w11b_cu_moe_dedup_" + std::to_string(dedup_mib) +
                                 "mib_from_" + std::to_string(raw_mib) + "mib";
            c_ded.suite = "w11b_moe_dedup";
            c_ded.mechanism = "cu_moe_dedup";
            c_ded.kind = F3W11Kind::W11bCuMoe;
            c_ded.ranks = ranks8;
            c_ded.placement_tag = "8gpu";
            c_ded.payload_bytes = dedup_bytes;

            std::size_t k_idx = 0;
            for (int i = 0; i < 8; ++i) {
                for (int j = 0; j < 8; ++j) {
                    if (i == j) continue;
                    const std::size_t u_cnt = q_tok + (k_idx < r_tok ? 1ULL : 0ULL);
                    k_idx++;
                    c_ded.pair_bytes[i][j] = u_cnt * 4096ULL;
                    c_raw.pair_bytes[i][j] = (2ULL * u_cnt) * 4096ULL;
                }
            }
            populate_a2a_offsets(c_raw);
            populate_a2a_offsets(c_ded);
            f3_w11_conds.push_back(std::move(c_raw));
            f3_w11_conds.push_back(std::move(c_ded));
        }

        const std::vector<std::pair<std::string, std::vector<int>>> placements = {
            {"8gpu", {0, 1, 2, 3, 4, 5, 6, 7}},
            {"4gpu_intra", {0, 1, 2, 3}},
            {"4gpu_cross", {0, 1, 4, 5}},
        };
        const std::vector<std::pair<std::string, std::size_t>> ar_sizes = {
            {"64kib", 64ULL * kKiB},
            {"1mib", 1ULL * kMiB},
            {"16mib", 16ULL * kMiB},
            {"64mib", 64ULL * kMiB},
            {"128mib", 128ULL * kMiB},
        };
        const std::vector<std::pair<std::string, std::size_t>> ag_rs_sizes = {
            {"1mib", 1ULL * kMiB},
            {"16mib", 16ULL * kMiB},
            {"64mib", 64ULL * kMiB},
        };

        for (const auto& pl : placements) {
            for (const auto& sz : ar_sizes) {
                F3W11Condition c;
                c.condition_id = "f3_mccl_allreduce_" + pl.first + "_" + sz.first;
                c.suite = "f3_mccl";
                c.mechanism = "mccl_allreduce";
                c.kind = F3W11Kind::F3McclAllReduce;
                c.ranks = pl.second;
                c.placement_tag = pl.first;
                c.payload_bytes = sz.second;
                f3_w11_conds.push_back(std::move(c));
            }
            for (const auto& sz : ag_rs_sizes) {
                F3W11Condition c;
                c.condition_id = "f3_mccl_allgather_" + pl.first + "_" + sz.first;
                c.suite = "f3_mccl";
                c.mechanism = "mccl_allgather";
                c.kind = F3W11Kind::F3McclAllGather;
                c.ranks = pl.second;
                c.placement_tag = pl.first;
                c.payload_bytes = sz.second;
                f3_w11_conds.push_back(std::move(c));
            }
        }
        for (const auto& sz : ag_rs_sizes) {
            F3W11Condition c;
            c.condition_id = "f3_mccl_reducescatter_8gpu_" + sz.first;
            c.suite = "f3_mccl";
            c.mechanism = "mccl_reducescatter";
            c.kind = F3W11Kind::F3McclReduceScatter;
            c.ranks = ranks8;
            c.placement_tag = "8gpu";
            c.payload_bytes = sz.second;
            f3_w11_conds.push_back(std::move(c));
        }

        // Verify all 60 F3+W11 conditions first, then run randomized replicated blocks
        for (auto& cond : f3_w11_conds) {
            verify_f3_w11_condition(ws, cond);
        }
        auto sched_s1 = gpu_probe::generate_randomized_trial_order(f3_w11_conds.size(), num_blocks, 0x4B01U);
        std::vector<bool> warmed_s1(f3_w11_conds.size(), false);
        for (const auto& entry : sched_s1) {
            auto& cond = f3_w11_conds[entry.condition_index];
            const int w_cnt = warmed_s1[entry.condition_index] ? 1 : warmup_reps;
            warmed_s1[entry.condition_index] = true;
            for (int w = 0; w < w_cnt; ++w) {
                (void)execute_f3_w11_rep(ws, cond);
            }
            for (int r = 0; r < reps_per_block; ++r) {
                cond.samples_us.push_back(execute_f3_w11_rep(ws, cond));
            }
        }

        // =====================================================================
        // Section 2: F4 — 6 Compute-Comm Contention Conditions
        // =====================================================================
        std::vector<F4Condition> f4_conds = {
            {"f4_compute_heavy_vs_dma_p2p_duplex_64mib", "compute_heavy", "dma_p2p_duplex_64mib",
             "dma", F4ComputeKind::GemmComputeHeavy, F4CommKind::DmaP2pDuplex64M, {0, 1}},
            {"f4_compute_heavy_vs_cu_p2p_duplex_64mib", "compute_heavy", "cu_p2p_duplex_64mib",
             "cu", F4ComputeKind::GemmComputeHeavy, F4CommKind::CuP2pDuplex64M, {0, 1}},
            {"f4_compute_heavy_vs_mccl_allreduce_64mib", "compute_heavy", "mccl_allreduce_64mib",
             "cu", F4ComputeKind::GemmComputeHeavy, F4CommKind::McclAllReduce64M, ranks8},
            {"f4_hbm_heavy_vs_dma_p2p_duplex_64mib", "hbm_heavy", "dma_p2p_duplex_64mib",
             "dma", F4ComputeKind::TriadHbmHeavy, F4CommKind::DmaP2pDuplex64M, {0, 1}},
            {"f4_hbm_heavy_vs_cu_p2p_duplex_64mib", "hbm_heavy", "cu_p2p_duplex_64mib",
             "cu", F4ComputeKind::TriadHbmHeavy, F4CommKind::CuP2pDuplex64M, {0, 1}},
            {"f4_hbm_heavy_vs_mccl_allreduce_64mib", "hbm_heavy", "mccl_allreduce_64mib",
             "cu", F4ComputeKind::TriadHbmHeavy, F4CommKind::McclAllReduce64M, ranks8},
        };

        for (auto& fc : f4_conds) {
            verify_f4_condition(ws, fc);
        }
        auto sched_f4 = gpu_probe::generate_randomized_trial_order(f4_conds.size(), num_blocks, 0x4B02U);
        std::vector<bool> warmed_f4(f4_conds.size(), false);
        for (const auto& entry : sched_f4) {
            auto& fc = f4_conds[entry.condition_index];
            const int w_cnt = warmed_f4[entry.condition_index] ? 1 : warmup_reps;
            warmed_f4[entry.condition_index] = true;
            double gs = 0.0, cs = 0.0, gc = 0.0, cc = 0.0, jt = 0.0;
            for (int w = 0; w < w_cnt; ++w) {
                execute_f4_tuple_rep(ws, fc, gs, cs, gc, cc, jt);
            }
            for (int r = 0; r < reps_per_block; ++r) {
                execute_f4_tuple_rep(ws, fc, gs, cs, gc, cc, jt);
                fc.t_g_solo_samples.push_back(gs);
                fc.t_c_solo_samples.push_back(cs);
                fc.t_g_conc_samples.push_back(gc);
                fc.t_c_conc_samples.push_back(cc);
                fc.t_joint_samples.push_back(jt);
            }
        }

        // =====================================================================
        // Section 3: F5 + W12 — 5 TP8 Shapes x H in {1, 2, 3, 4, 8} (25 arms)
        // =====================================================================
        std::vector<W12ShapeSpec> w12_shapes = {
            {"w12a_row_gemm_ar_m2048_n4096_k1024", "row_parallel_gemm_ar", 2048, 4096, 1024},
            {"w12a_row_gemm_ar_m4096_n4096_k1024", "row_parallel_gemm_ar", 4096, 4096, 1024},
            {"w12a_row_gemm_ar_m4096_n4096_k4096", "row_parallel_gemm_ar", 4096, 4096, 4096},
            {"w12b_ag_col_gemm_m2048_k4096_n1024", "ag_col_parallel_gemm", 2048, 1024, 4096},
            {"w12b_ag_col_gemm_m4096_k4096_n4096", "ag_col_parallel_gemm", 4096, 4096, 4096},
        };
        const std::vector<int> h_vals = {1, 2, 3, 4, 8};
        std::vector<W12Condition> w12_conds;

        for (const auto& sh : w12_shapes) {
            init_w12_shape_buffers(ws, sh);

            std::map<int, double> solo_gemm_cache;
            std::map<int, double> solo_comm_cache;
            solo_gemm_cache[sh.M] = measure_w12_solo_gemm_chunk(ws, sh, sh.M, 9);
            solo_comm_cache[sh.M] = measure_w12_solo_comm_chunk(ws, sh, sh.M, 9);

            std::vector<W12Condition> shape_arms;
            for (int h : h_vals) {
                W12Condition wc;
                wc.shape = sh;
                wc.chunk_H = h;
                wc.condition_id = sh.shape_id + "_H" + std::to_string(h);
                wc.chunk_M_rows = partition_tp8_rows(sh.M, h, 8);
                wc.solo_unchunked_gemm_us = solo_gemm_cache[sh.M];
                wc.solo_unchunked_comm_us = solo_comm_cache[sh.M];
                for (int m_ch : wc.chunk_M_rows) {
                    if (solo_gemm_cache.find(m_ch) == solo_gemm_cache.end()) {
                        solo_gemm_cache[m_ch] = measure_w12_solo_gemm_chunk(ws, sh, m_ch, 9);
                    }
                    if (solo_comm_cache.find(m_ch) == solo_comm_cache.end()) {
                        solo_comm_cache[m_ch] = measure_w12_solo_comm_chunk(ws, sh, m_ch, 9);
                    }
                    wc.solo_chunk_gemm_us.push_back(solo_gemm_cache[m_ch]);
                    wc.solo_chunk_comm_us.push_back(solo_comm_cache[m_ch]);
                }
                verify_w12_condition(ws, wc);
                shape_arms.push_back(std::move(wc));
            }

            // Paired randomized blocks across H in {1, 2, 3, 4, 8}
            auto sched_w12 = gpu_probe::generate_randomized_trial_order(shape_arms.size(), num_blocks, 0x4B03U);
            std::vector<bool> warmed_w12(shape_arms.size(), false);
            for (const auto& entry : sched_w12) {
                auto& wc = shape_arms[entry.condition_index];
                const int w_cnt = warmed_w12[entry.condition_index] ? 1 : warmup_reps;
                warmed_w12[entry.condition_index] = true;
                for (int w = 0; w < w_cnt; ++w) {
                    (void)execute_w12_schedule_rep(ws, wc, W12ScheduleMode::SerialUnchunked);
                    (void)execute_w12_schedule_rep(ws, wc, W12ScheduleMode::SerialChunked);
                    (void)execute_w12_schedule_rep(ws, wc, W12ScheduleMode::Overlapped2Stream);
                }
                for (int r = 0; r < reps_per_block; ++r) {
                    wc.serial_unchunked_samples.push_back(
                        execute_w12_schedule_rep(ws, wc, W12ScheduleMode::SerialUnchunked));
                    wc.serial_chunked_samples.push_back(
                        execute_w12_schedule_rep(ws, wc, W12ScheduleMode::SerialChunked));
                    wc.overlapped_samples.push_back(
                        execute_w12_schedule_rep(ws, wc, W12ScheduleMode::Overlapped2Stream));
                }
            }

            for (auto& wc : shape_arms) {
                w12_conds.push_back(std::move(wc));
            }
        }

        // =====================================================================
        // Emit Structured JSON Output
        // =====================================================================
        gpu_probe::JsonWriter jw;
        jw.begin_object();
        jw.field("schema_version", "phase4_distributed_live_measurements_v1");
        jw.field("num_gpus", Phase4Workspace::kNumGpus);
        jw.field("device_name", ws.props[0].name);
        jw.field("compute_unit_count", ws.props[0].compute_unit_count);
        jw.field("wave_width", ws.props[0].wave_width);
        jw.field("warmup_reps", warmup_reps);
        jw.field("timed_blocks", num_blocks);
        jw.field("reps_per_block", reps_per_block);

        jw.key("verification_summary");
        jw.begin_object();
        jw.field("total_checks", ws.total_checks);
        jw.field("passed_checks", ws.passed_checks);
        jw.field("failed_checks", ws.failed_checks);
        jw.end_object();

        jw.key("kernel_runtime_introspection");
        jw.begin_array();
        for (const auto& km : kernel_metas) {
            jw.begin_object();
            jw.field("kernel_name", km.name);
            jw.field("block_threads", km.block_threads);
            jw.field("num_regs", km.attrs.num_regs);
            jw.field("shared_bytes", km.attrs.shared_bytes);
            jw.field("local_bytes", km.attrs.local_bytes);
            jw.field("max_active_blocks_per_cu", km.max_active_blocks_per_cu);
            jw.field("max_active_warps_per_cu",
                     (km.max_active_blocks_per_cu * km.block_threads) / std::max(1, ws.props[0].wave_width));
            jw.end_object();
        }
        jw.end_array();

        jw.key("f3_w11_measurements");
        jw.begin_array();
        for (const auto& c : f3_w11_conds) {
            auto st = gpu_probe::compute_sample_stats(c.samples_us);
            jw.begin_object();
            jw.field("condition_id", c.condition_id);
            jw.field("suite", c.suite);
            jw.field("mechanism", c.mechanism);
            jw.field("placement", c.placement_tag);
            jw.field("num_ranks", static_cast<int>(c.ranks.size()));
            jw.field("payload_bytes", c.payload_bytes);
            jw.field("median_us", st.median);
            jw.field("mean_us", st.mean);
            jw.field("iqr_us", st.iqr);
            jw.field("min_us", st.min);
            jw.field("max_us", st.max);
            jw.field("samples_us", c.samples_us);
            jw.field("numeric_verified", c.numeric_verified);
            jw.field("max_abs_err", c.max_abs_err);
            jw.end_object();
        }
        jw.end_array();

        jw.key("f4_measurements");
        jw.begin_array();
        for (const auto& fc : f4_conds) {
            auto st_gs = gpu_probe::compute_sample_stats(fc.t_g_solo_samples);
            auto st_cs = gpu_probe::compute_sample_stats(fc.t_c_solo_samples);
            auto st_gc = gpu_probe::compute_sample_stats(fc.t_g_conc_samples);
            auto st_cc = gpu_probe::compute_sample_stats(fc.t_c_conc_samples);
            auto st_jt = gpu_probe::compute_sample_stats(fc.t_joint_samples);
            jw.begin_object();
            jw.field("condition_id", fc.condition_id);
            jw.field("compute_regime", fc.compute_regime);
            jw.field("comm_mechanism", fc.comm_mechanism);
            jw.field("transport_mode", fc.transport_mode);
            jw.field("num_ranks", static_cast<int>(fc.ranks.size()));
            jw.field("T_G_solo", st_gs.median);
            jw.field("T_C_solo", st_cs.median);
            jw.field("T_G_conc", st_gc.median);
            jw.field("T_C_conc", st_cc.median);
            jw.field("T_joint", st_jt.median);
            jw.field("T_G_solo_us", st_gs.median);
            jw.field("T_C_solo_us", st_cs.median);
            jw.field("T_G_conc_us", st_gc.median);
            jw.field("T_C_conc_us", st_cc.median);
            jw.field("T_joint_us", st_jt.median);
            jw.field("T_joint_iqr_us", st_jt.iqr);
            jw.field("numeric_verified", fc.numeric_verified);
            jw.field("max_abs_err_compute", fc.max_abs_err_compute);
            jw.field("max_abs_err_comm", fc.max_abs_err_comm);
            jw.end_object();
        }
        jw.end_array();

        jw.key("f5_w12_measurements");
        jw.begin_array();
        for (const auto& wc : w12_conds) {
            auto st_su = gpu_probe::compute_sample_stats(wc.serial_unchunked_samples);
            auto st_sc = gpu_probe::compute_sample_stats(wc.serial_chunked_samples);
            auto st_ov = gpu_probe::compute_sample_stats(wc.overlapped_samples);
            jw.begin_object();
            jw.field("condition_id", wc.condition_id);
            jw.field("shape_id", wc.shape.shape_id);
            jw.field("pattern", wc.shape.pattern);
            jw.field("M", wc.shape.M);
            jw.field("N", wc.shape.N);
            jw.field("K", wc.shape.K);
            jw.field("chunk_count_H", wc.chunk_H);
            jw.key("chunk_M_rows");
            jw.begin_array();
            for (int mr : wc.chunk_M_rows) jw.value(mr);
            jw.end_array();
            jw.field("T_serial_unchunked_us", st_su.median);
            jw.field("T_serial_chunked_us", st_sc.median);
            jw.field("T_overlapped_us", st_ov.median);
            jw.field("T_overlapped_iqr_us", st_ov.iqr);
            jw.field("solo_unchunked_gemm_us", wc.solo_unchunked_gemm_us);
            jw.field("solo_unchunked_comm_us", wc.solo_unchunked_comm_us);
            jw.field("solo_chunk_gemm_us", wc.solo_chunk_gemm_us);
            jw.field("solo_chunk_comm_us", wc.solo_chunk_comm_us);
            jw.field("numeric_verified", wc.numeric_verified);
            jw.field("max_abs_err_analytical", wc.max_abs_err_analytical);
            jw.field("max_abs_err_serial_chunked", wc.max_abs_err_serial_chunked);
            jw.field("max_abs_err_overlapped", wc.max_abs_err_overlapped);
            jw.end_object();
        }
        jw.end_array();

        jw.end_object();
        gpu_probe::emit_json_output(opts, jw.str());

        ws.destroy();
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", ex.what());
        return 2;
    }
}
