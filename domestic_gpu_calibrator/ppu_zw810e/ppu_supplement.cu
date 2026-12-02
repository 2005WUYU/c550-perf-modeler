// PPU-ZW810E Supplemental Precision Microprobes (~8s wall time):
// 1. Stateful Sattolo Full-Ring Pointer Chase (4 KiB -> 1 GiB, carrying idx across launches to avoid 64 MiB L2 prefix caching)
// 2. Runtime-Opaque Integer & Scalar FP16 Latency (defeating HGGC constant-folding)
// 3. Runtime-Zero Shared Memory Bank-Conflict Sweep (exact k-way bank serialization curve)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#define CUDA_OK(expr)                                                                 \
    do {                                                                              \
        cudaError_t _e = (expr);                                                      \
        if (_e != cudaSuccess) {                                                      \
            std::fprintf(stderr, "[CUDA ERR] %s:%d -> %s\n", __FILE__, __LINE__,      \
                         cudaGetErrorString(_e));                                     \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

#define REP16(S) S S S S S S S S S S S S S S S S
#define REP64(S) REP16(S) REP16(S) REP16(S) REP16(S)

__global__ void prewarm_sm_kernel(int loops, uint32_t* sink) {
    uint32_t v = threadIdx.x + 1u;
    #pragma unroll 1
    for (int i = 0; i < loops; ++i) {
        REP64(v = v * 1664525u + 1013904223u;)
    }
    if (v == 0xdeadbeefu) sink[0] = v;
}

// 1. Stateful Sattolo Pointer Chase (carries idx in d_idx[0] across launches!)
__global__ void stateful_pchase_kernel(const uint64_t* __restrict__ ring, size_t hops, uint64_t* d_idx) {
    uint64_t idx = d_idx[0];
    #pragma unroll 1
    for (size_t i = 0; i < hops; ++i) {
        idx = ring[idx];
    }
    d_idx[0] = idx;
}

static void build_sattolo_ring(std::vector<uint64_t>& host_buf, size_t num_nodes, size_t u64_per_node) {
    host_buf.assign(num_nodes * u64_per_node, 0ull);
    std::vector<size_t> perm(num_nodes);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(20261202u);
    for (size_t i = num_nodes - 1; i > 0; --i) {
        std::uniform_int_distribution<size_t> dist(0, i - 1);
        std::swap(perm[i], perm[dist(rng)]);
    }
    for (size_t i = 0; i < num_nodes; ++i) {
        host_buf[i * u64_per_node] = static_cast<uint64_t>(perm[i] * u64_per_node);
    }
}

// 2. Runtime-Opaque Integer & Scalar FP16 Latency
template <int Mode>
__global__ void opaque_isa_lat_kernel(int loops, const uint64_t* __restrict__ rt, uint64_t* out_ticks, uint64_t* sink) {
    uint32_t u0 = static_cast<uint32_t>(rt[0]) + threadIdx.x;
    uint32_t u1 = static_cast<uint32_t>(rt[1]); // 1
    uint32_t u2 = static_cast<uint32_t>(rt[2]); // 3
    uint64_t q0 = rt[0] + threadIdx.x;
    uint64_t q1 = rt[1];
    __half h0 = __float2half(static_cast<float>(rt[1]) * 1.0001f);
    __half h1 = __float2half(static_cast<float>(rt[1]) * 0.9999f);
    __half h2 = __float2half(static_cast<float>(rt[1]) * 0.0002f);

    __syncthreads();
    uint64_t c0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < loops; ++i) {
        if constexpr (Mode == 0) { REP64(u0 = (u0 + u1) ^ (u0 >> 31);) }           // IALU dependent chain
        else if constexpr (Mode == 1) { REP64(u0 = u0 + (u1 & (u0 | 1u));) }       // pure U32 ADD/AND/OR (~2 op) or simple array-indexed add:
        else if constexpr (Mode == 2) { REP64(u0 = u0 * u2 + u1;) }                // U32 MAD
        else if constexpr (Mode == 3) { REP64(q0 = q0 * 3ull + q1;) }              // U64 MAD/ADD
        else if constexpr (Mode == 4) { REP64(h0 = __hfma(h0, h1, h2);) }          // Scalar FP16 FMA
    }
    uint64_t res = static_cast<uint64_t>(u0) + q0 + static_cast<uint64_t>(__half2float(h0) * 1000.0f);
    __shared__ volatile uint64_t s_out;
    if (threadIdx.x == 0) s_out = res;
    __syncthreads();
    uint64_t c1 = clock64();
    if (threadIdx.x == 0 && blockIdx.x == 0) out_ticks[0] = c1 - c0;
    if (s_out == 0xffffffffffffffffull) sink[0] = s_out;
}

// Pure U32 ADD & U64 ADD latency via runtime-zero-filled small LUT in registers/shared:
__global__ void pure_int_add_lat_kernel(int loops, const uint32_t* __restrict__ zlut, uint64_t* out_ticks, uint64_t* sink, int is_u64) {
    uint32_t z32 = zlut[threadIdx.x & 3]; // 1 at runtime, unknown to compiler!
    uint64_t z64 = static_cast<uint64_t>(z32);
    uint32_t a = threadIdx.x + 1u, b = z32;
    uint64_t qa = threadIdx.x + 1ull, qb = z64;
    __syncthreads();
    uint64_t c0 = clock64();
    if (!is_u64) {
        // 2-var Fibonacci recurrence: each step `t = a + b; a = b; b = t;` is strictly 1 serial ADD per step!
        #pragma unroll 1
        for (int i = 0; i < loops; ++i) {
            REP64({ uint32_t t = a + b; a = b; b = t; })
        }
    } else {
        #pragma unroll 1
        for (int i = 0; i < loops; ++i) {
            REP64({ uint64_t t = qa + qb; qa = qb; qb = t; })
        }
    }
    uint64_t r = static_cast<uint64_t>(b) + qb;
    __shared__ volatile uint64_t sv;
    if (threadIdx.x == 0) sv = r;
    __syncthreads();
    uint64_t c1 = clock64();
    if (threadIdx.x == 0 && blockIdx.x == 0) out_ticks[0] = c1 - c0;
    if (sv == 0xdeadbeefcafebabeull) sink[0] = sv;
}

// 3. Exact Shared Memory Bank Conflict Sweep (smem initialized to runtime 0 so acc==0 at runtime!)
__global__ void exact_smem_bank_kernel(int bank_stride, int iters, uint32_t rt_zero, uint32_t* sink) {
    __shared__ uint32_t smem[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) smem[i] = rt_zero; // 0u at runtime!
    __syncthreads();
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t base = (warp & 3u) * 1024u;
    uint32_t acc = lane * static_cast<uint32_t>(bank_stride);
    #pragma unroll 1
    for (int r = 0; r < iters; ++r) {
        REP64({
            acc = smem[base + (acc & 1023u)] + acc; // smem[...] == 0 at runtime -> acc stays lane*bank_stride!
        })
    }
    if (acc == 0xdeadbeefu) sink[threadIdx.x] = acc;
}

static double vec_median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    const char* out_path = (argc > 1) ? argv[1] : "/xuzc/reverse_calibrator/ppu_supplement_results.json";
    CUDA_OK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    std::fprintf(stderr, "[PLAN] PPU-ZW810E Precision Supplement: 28 grid points, est ~8s\n");

    uint32_t* d_sink32 = nullptr;
    uint64_t *d_ticks = nullptr, *d_sink64 = nullptr, *d_rt = nullptr, *d_idx = nullptr;
    uint32_t* d_zlut = nullptr;
    CUDA_OK(cudaMalloc(&d_sink32, 4096 * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_ticks, 16));
    CUDA_OK(cudaMalloc(&d_sink64, 16));
    CUDA_OK(cudaMalloc(&d_rt, 32));
    CUDA_OK(cudaMalloc(&d_idx, 16));
    CUDA_OK(cudaMalloc(&d_zlut, 16));
    uint64_t h_rt[4] = {1ull, 1ull, 3ull, 0ull};
    uint32_t h_zlut[4] = {1u, 1u, 1u, 1u};
    CUDA_OK(cudaMemcpy(d_rt, h_rt, sizeof(h_rt), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_zlut, h_zlut, sizeof(h_zlut), cudaMemcpyHostToDevice));

    // Prewarm 250ms to lock 1700 MHz
    for (int i = 0; i < 40; ++i) prewarm_sm_kernel<<<prop.multiProcessorCount * 2, 256>>>(1024, d_sink32);
    CUDA_OK(cudaDeviceSynchronize());

    FILE* fp = std::fopen(out_path, "w");
    std::fprintf(fp, "{\n");

    // A. Pure Integer & Scalar FP16 Latency
    auto measure_fib_int = [&](int is_u64) {
        uint64_t t256 = 0, t1024 = 0;
        pure_int_add_lat_kernel<<<1, 32>>>(256, d_zlut, d_ticks, d_sink64, is_u64);
        CUDA_OK(cudaDeviceSynchronize());
        pure_int_add_lat_kernel<<<1, 32>>>(256, d_zlut, d_ticks, d_sink64, is_u64);
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(&t256, d_ticks, 8, cudaMemcpyDeviceToHost));
        pure_int_add_lat_kernel<<<1, 32>>>(1024, d_zlut, d_ticks, d_sink64, is_u64);
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(&t1024, d_ticks, 8, cudaMemcpyDeviceToHost));
        return static_cast<double>(t1024 - t256) / ((1024.0 - 256.0) * 64.0);
    };
    auto measure_opaque = [&](auto tag) {
        constexpr int M = decltype(tag)::value;
        uint64_t t256 = 0, t1024 = 0;
        opaque_isa_lat_kernel<M><<<1, 32>>>(256, d_rt, d_ticks, d_sink64);
        CUDA_OK(cudaDeviceSynchronize());
        opaque_isa_lat_kernel<M><<<1, 32>>>(256, d_rt, d_ticks, d_sink64);
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(&t256, d_ticks, 8, cudaMemcpyDeviceToHost));
        opaque_isa_lat_kernel<M><<<1, 32>>>(1024, d_rt, d_ticks, d_sink64);
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(&t1024, d_ticks, 8, cudaMemcpyDeviceToHost));
        return static_cast<double>(t1024 - t256) / ((1024.0 - 256.0) * 64.0);
    };
    double add_u32_ticks = measure_fib_int(0);
    double add_u64_ticks = measure_fib_int(1);
    double mad_u32_ticks = measure_opaque(std::integral_constant<int, 2>{});
    double mad_u64_ticks = measure_opaque(std::integral_constant<int, 3>{});
    double fma_f16_ticks = measure_opaque(std::integral_constant<int, 4>{});
    std::fprintf(fp, "  \"opaque_isa_latency_ticks\": {\"add_u32\": %.3f, \"mad_u32\": %.3f, \"add_u64\": %.3f, \"mad_u64\": %.3f, \"fma_f16_scalar\": %.3f},\n",
                 add_u32_ticks, mad_u32_ticks, add_u64_ticks, mad_u64_ticks, fma_f16_ticks);

    // B. Exact Shared Memory Bank Conflict Sweep
    std::fprintf(fp, "  \"exact_shared_bank_conflict\": {");
    int strides[] = {0, 1, 2, 4, 8, 16, 32};
    bool fb = true;
    int grid_sm = prop.multiProcessorCount * 2;
    int sm_iters = 512;
    double bytes_sm = static_cast<double>(grid_sm) * 256.0 * sm_iters * 64.0 * 4.0;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int st : strides) {
        exact_smem_bank_kernel<<<grid_sm, 256>>>(st, sm_iters, 0u, d_sink32);
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<double> us_v;
        for (int r = 0; r < 9; ++r) {
            cudaEventRecord(e0);
            exact_smem_bank_kernel<<<grid_sm, 256>>>(st, sm_iters, 0u, d_sink32);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            us_v.push_back(ms * 1000.0);
        }
        double med_us = vec_median(us_v);
        std::fprintf(fp, "%s\"%d\": {\"us\": %.2f, \"bw_gbs\": %.2f}", fb ? "" : ", ", st, med_us, bytes_sm / (med_us * 1e3));
        fb = false;
    }
    std::fprintf(fp, "},\n");

    // C. Stateful Sattolo Full-Ring Pointer Chase (4 KiB -> 1 GiB)
    std::fprintf(fp, "  \"stateful_pointer_chase_sattolo\": [");
    uint64_t* d_ring = nullptr;
    CUDA_OK(cudaMalloc(&d_ring, 1024ULL * 1024 * 1024));
    size_t ring_kb[] = {4, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 32768, 49152, 65536, 98304, 131072, 262144, 524288, 1048576};
    std::vector<uint64_t> h_ring;
    bool fpc = true;
    for (size_t rkb : ring_kb) {
        size_t bytes = rkb * 1024ULL;
        size_t nodes = bytes / 128ULL;
        build_sattolo_ring(h_ring, nodes, 16ULL);
        CUDA_OK(cudaMemcpy(d_ring, h_ring.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(d_idx, 0, 16));
        prewarm_sm_kernel<<<prop.multiProcessorCount * 2, 256>>>(512, d_sink32);
        // Warm full ring when <= 64 MiB; when > 64 MiB, warm 65536 steps and carry d_idx forward so every call walks fresh unvisited nodes!
        size_t warm_hops = (rkb <= 65536) ? std::max<size_t>(nodes, 16384) : 65536;
        stateful_pchase_kernel<<<1, 1>>>(d_ring, warm_hops, d_idx);
        CUDA_OK(cudaDeviceSynchronize());

        size_t h1 = 8192, h2 = 32768;
        std::vector<double> u1_v, u2_v;
        for (int r = 0; r < 7; ++r) {
            cudaEventRecord(e0);
            stateful_pchase_kernel<<<1, 1>>>(d_ring, h1, d_idx);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms1 = 0.0f; cudaEventElapsedTime(&ms1, e0, e1);
            u1_v.push_back(ms1 * 1000.0);

            cudaEventRecord(e0);
            stateful_pchase_kernel<<<1, 1>>>(d_ring, h2, d_idx);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms2 = 0.0f; cudaEventElapsedTime(&ms2, e0, e1);
            u2_v.push_back(ms2 * 1000.0);
        }
        double inc_ns = ((vec_median(u2_v) - vec_median(u1_v)) * 1000.0) / static_cast<double>(h2 - h1);
        std::fprintf(fp, "%s{\"kib\": %zu, \"inc_ns\": %.2f}", fpc ? "" : ", ", rkb, inc_ns);
        fpc = false;
    }
    std::fprintf(fp, "]\n}\n");
    std::fclose(fp);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    CUDA_OK(cudaFree(d_ring));
    std::fprintf(stderr, "[DONE] PPU Supplement -> %s\n", out_path);
    return 0;
}
