// Phase 1 Probe P00: Device Inventory, Wave64 Subgroup Contract, and Timebase Calibration
// Covers HardwareProfile v1.0 Core Fields 01-06:
//   01 compute_unit_count
//   02 wave_width
//   03 max_threads_per_block
//   04 device_memory_bytes
//   05 subgroup_contract
//   06 timebase

#include "../adapters/maca.hpp"
#include "../common/harness.hpp"
#include "../common/measurement.hpp"
#include "../common/validation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

namespace {

__global__ void verify_cu_and_wave_kernel(const float* __restrict__ src,
                                          float* __restrict__ dst,
                                          std::uint64_t* __restrict__ wave_masks,
                                          int* __restrict__ lane_errors,
                                          unsigned* __restrict__ cta_counter,
                                          std::size_t n_elems,
                                          float alpha,
                                          float beta) {
    const int lane = gpu_probe::lane_id();
    const int expected_lane = static_cast<int>(threadIdx.x & 63U);
    if (lane != expected_lane) {
        gpu_probe::atomic_add(lane_errors, 1);
    }

    const std::uint64_t amask = static_cast<std::uint64_t>(__activemask());
    const unsigned wave_in_block = threadIdx.x >> 6;
    const unsigned global_wave = blockIdx.x * (blockDim.x >> 6) + wave_in_block;
    if (lane == 0) {
        wave_masks[global_wave] = amask;
    }
    if (threadIdx.x == 0) {
        gpu_probe::atomic_add(cta_counter, 1U);
    }

    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n_elems) {
        dst[tid] = src[tid] * alpha + beta;
    }
}

__global__ void verify_max_threads_block_kernel(const std::uint32_t* __restrict__ src,
                                                std::uint32_t* __restrict__ dst,
                                                int block_threads) {
    extern __shared__ std::uint32_t smem[];
    const int tx = static_cast<int>(threadIdx.x);
    const std::size_t gid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    smem[tx] = src[gid] ^ (static_cast<std::uint32_t>(tx) * 0x9E3779B9U);
    gpu_probe::sync_threads();

    const int partner = (tx + (block_threads / 2) + 1) % block_threads;
    const int neighbor = (tx + 1) % block_threads;
    dst[gid] = smem[partner] + (smem[neighbor] ^ 0xA5A55A5AU);
}

__global__ void verify_device_memory_kernel(std::uint32_t* __restrict__ buf,
                                            std::size_t total_words,
                                            std::size_t stride_words,
                                            std::uint32_t seed_u32) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t grid_threads = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t num_touches = total_words / stride_words;
    for (std::size_t i = tid; i < num_touches; i += grid_threads) {
        const std::size_t idx = i * stride_words;
        buf[idx] = static_cast<std::uint32_t>(idx ^ seed_u32) * 2654435761U + 17U;
    }
}

struct ShuffleTestRecord {
    int idx_val[6];
    int xor_val[6];
    int up_val[6];
    int down_val[6];
};

__global__ __launch_bounds__(128) void verify_subgroup_shuffle_kernel(
    ShuffleTestRecord* __restrict__ out) {
    constexpr std::uint64_t kFullMask = 0xFFFFFFFFFFFFFFFFULL;
    const int tx = static_cast<int>(threadIdx.x);
    const int wave_id = tx >> 6;
    const int lane = gpu_probe::lane_id();
    const int my_val = wave_id * 1000 + lane + 17;

    constexpr int widths[6] = {2, 4, 8, 16, 32, 64};
    ShuffleTestRecord rec{};
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int w = widths[i];
        const int sub_lane = lane & (w - 1);
        const int src_sub = (sub_lane + 1) & (w - 1);
        const int delta = (w > 2) ? (w / 2 - 1) : 1;
        const int xor_mask = w / 2;

        rec.idx_val[i] = __shfl_sync(kFullMask, my_val, src_sub, w);
        rec.xor_val[i] = __shfl_xor_sync(kFullMask, my_val, xor_mask, w);
        rec.up_val[i] = __shfl_up_sync(kFullMask, my_val, static_cast<unsigned>(delta), w);
        rec.down_val[i] = __shfl_down_sync(kFullMask, my_val, static_cast<unsigned>(delta), w);
    }
    out[tx] = rec;
}

struct BallotTestRecord {
    std::uint64_t ballot[6];
    int any_flag[6];
    int all_flag[6];
};

__global__ __launch_bounds__(64) void verify_subgroup_ballot_kernel(
    const std::uint64_t* __restrict__ patterns,
    BallotTestRecord* __restrict__ out) {
    constexpr std::uint64_t kFullMask = 0xFFFFFFFFFFFFFFFFULL;
    const int lane = gpu_probe::lane_id();
    BallotTestRecord rec{};
    for (int p = 0; p < 6; ++p) {
        const std::uint64_t pat = patterns[p];
        const int pred = static_cast<int>((pat >> lane) & 1ULL);
        rec.ballot[p] = static_cast<std::uint64_t>(__ballot_sync(kFullMask, pred));
        rec.any_flag[p] = __any_sync(kFullMask, pred);
        rec.all_flag[p] = __all_sync(kFullMask, pred);
    }
    out[lane] = rec;
}

struct PartialMaskRecord {
    std::uint64_t active_mask;
    std::uint64_t ballot_even;
    int broadcast_first_lane_val;
    int executed;
};

__global__ __launch_bounds__(64) void verify_partial_mask_kernel(
    const std::uint64_t* __restrict__ active_patterns,
    PartialMaskRecord* __restrict__ out,
    int num_patterns) {
    const int lane = gpu_probe::lane_id();
    for (int p = 0; p < num_patterns; ++p) {
        const std::uint64_t target_mask = active_patterns[p];
        PartialMaskRecord rec{0ULL, 0ULL, -1, 0};
        if (((target_mask >> lane) & 1ULL) != 0ULL) {
            const std::uint64_t am = static_cast<std::uint64_t>(__activemask());
            const int first_lane = __builtin_ctzll(target_mask);
            const int my_val = 500 + p * 100 + lane;
            const int pred_even = ((lane & 1) == 0) ? 1 : 0;
            rec.active_mask = am;
            rec.ballot_even = static_cast<std::uint64_t>(__ballot_sync(am, pred_even));
            rec.broadcast_first_lane_val = __shfl_sync(am, my_val, first_lane, 64);
            rec.executed = 1;
        }
        out[p * 64 + lane] = rec;
        gpu_probe::sync_threads();
    }
}

__global__ void verify_tail_partial_wave_kernel(std::uint64_t* __restrict__ out_amask,
                                                std::uint64_t* __restrict__ out_ballot_hi32,
                                                int* __restrict__ out_shfl,
                                                int active_threads) {
    const int tx = static_cast<int>(threadIdx.x);
    if (tx < active_threads) {
        const std::uint64_t am = static_cast<std::uint64_t>(__activemask());
        const std::uint64_t bal = static_cast<std::uint64_t>(__ballot_sync(am, tx >= 32 ? 1 : 0));
        const int bcast = __shfl_sync(am, 1000 + tx, active_threads - 1, 64);
        out_amask[tx] = am;
        out_ballot_hi32[tx] = bal;
        out_shfl[tx] = bcast;
    }
}

__global__ __launch_bounds__(64) void calibrate_timebase_spin_kernel(
    std::uint64_t target_ticks,
    std::uint64_t* __restrict__ out_elapsed_ticks,
    std::uint32_t* __restrict__ out_checksum,
    std::uint32_t seed_u32) {
    const int tx = static_cast<int>(threadIdx.x);
    std::uint32_t acc = seed_u32 ^ (static_cast<std::uint32_t>(tx) * 0x9E3779B9U);
    acc = acc * 1664525U + 1013904223U;

    if (tx == 0) {
        const std::uint64_t t0 = gpu_probe::device_clock64();
        std::uint64_t now = t0;
        while ((now - t0) < target_ticks) {
            now = gpu_probe::device_clock64();
        }
        out_elapsed_ticks[0] = now - t0;
    }
    gpu_probe::sync_threads();
    out_checksum[tx] = acc;
}

double linear_slope(const std::vector<double>& xs, const std::vector<double>& ys) {
    if (xs.size() != ys.size() || xs.size() < 2) {
        return 0.0;
    }
    const double n = static_cast<double>(xs.size());
    const double mean_x = std::accumulate(xs.begin(), xs.end(), 0.0) / n;
    const double mean_y = std::accumulate(ys.begin(), ys.end(), 0.0) / n;
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < xs.size(); ++i) {
        const double dx = xs[i] - mean_x;
        num += dx * (ys[i] - mean_y);
        den += dx * dx;
    }
    return (den > 0.0) ? (num / den) : 0.0;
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
    const int visible_device_count = gpu_probe::get_device_count();
    const gpu_probe::DeviceProperties props = gpu_probe::get_device_properties(opts.device);

    int runtime_ver = 0;
    int driver_ver = 0;
    GPU_CHECK(mcRuntimeGetVersion(&runtime_ver));
    GPU_CHECK(mcDriverGetVersion(&driver_ver));

    std::size_t mem_free_bytes = 0;
    std::size_t mem_total_bytes = 0;
    GPU_CHECK(mcMemGetInfo(&mem_free_bytes, &mem_total_bytes));

    gpu_probe::Stream stream;
    const double burn_ms = gpu_probe::run_dvfs_thermal_burn(props, stream, 60.0);

    gpu_probe::SentinelSessionMonitor sentinel(props);
    const gpu_probe::SentinelDriftReport sentinel_pre = sentinel.calibrate_baseline(stream);

    // -------------------------------------------------------------------------
    // 1. Validate CU grid execution & wave_width (Fields 01, 02)
    // -------------------------------------------------------------------------
    const unsigned cu_grid = static_cast<unsigned>(std::max(1, props.compute_unit_count) * 4);
    const unsigned cu_block = 128;
    const std::size_t cu_n_elems = static_cast<std::size_t>(cu_grid) * cu_block;
    const std::size_t cu_n_waves = cu_n_elems / 64;

    const std::uint64_t rt_seed = gpu_probe::make_runtime_seed(opts.seed, false);
    const std::vector<float> h_src = gpu_probe::init_deterministic_f32(cu_n_elems, rt_seed, 0.25f, 1.75f);
    float* d_src = gpu_probe::malloc_typed<float>(cu_n_elems);
    float* d_dst = gpu_probe::malloc_typed<float>(cu_n_elems);
    std::uint64_t* d_wave_masks = gpu_probe::malloc_typed<std::uint64_t>(cu_n_waves);
    int* d_lane_errors = gpu_probe::malloc_typed<int>(1);
    unsigned* d_cta_counter = gpu_probe::malloc_typed<unsigned>(1);

    gpu_probe::memcpy(d_src, h_src.data(), cu_n_elems * sizeof(float), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memset(d_dst, 0, cu_n_elems * sizeof(float));
    gpu_probe::memset(d_wave_masks, 0, cu_n_waves * sizeof(std::uint64_t));
    gpu_probe::memset(d_lane_errors, 0, sizeof(int));
    gpu_probe::memset(d_cta_counter, 0, sizeof(unsigned));

    constexpr float kAlpha = 1.125f;
    constexpr float kBeta = 0.375f;
    gpu_probe::launch_kernel(verify_cu_and_wave_kernel, dim3(cu_grid), dim3(cu_block), 0, stream,
                             d_src, d_dst, d_wave_masks, d_lane_errors, d_cta_counter,
                             cu_n_elems, kAlpha, kBeta);
    stream.synchronize();

    std::vector<float> h_dst(cu_n_elems);
    std::vector<std::uint64_t> h_wave_masks(cu_n_waves);
    int h_lane_errors = -1;
    unsigned h_cta_count = 0;
    gpu_probe::memcpy(h_dst.data(), d_dst, cu_n_elems * sizeof(float), gpu_probe::MemcpyKind::DeviceToHost);
    gpu_probe::memcpy(h_wave_masks.data(), d_wave_masks, cu_n_waves * sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
    gpu_probe::memcpy(&h_lane_errors, d_lane_errors, sizeof(int), gpu_probe::MemcpyKind::DeviceToHost);
    gpu_probe::memcpy(&h_cta_count, d_cta_counter, sizeof(unsigned), gpu_probe::MemcpyKind::DeviceToHost);

    std::vector<double> expected_cu(cu_n_elems);
    for (std::size_t i = 0; i < cu_n_elems; ++i) {
        expected_cu[i] = static_cast<double>(h_src[i]) * static_cast<double>(kAlpha) + static_cast<double>(kBeta);
    }
    const gpu_probe::ToleranceReport cu_tol = gpu_probe::verify_tolerance(h_dst, expected_cu, 1e-6, 1e-6);
    bool all_full_wave64_masks = true;
    for (std::uint64_t m : h_wave_masks) {
        if (m != 0xFFFFFFFFFFFFFFFFULL) {
            all_full_wave64_masks = false;
            break;
        }
    }
    const bool cu_wave_verified =
        cu_tol.passed && (h_lane_errors == 0) && (h_cta_count == cu_grid) && all_full_wave64_masks;

    gpu_probe::free(d_cta_counter);
    gpu_probe::free(d_lane_errors);
    gpu_probe::free(d_wave_masks);
    gpu_probe::free(d_dst);
    gpu_probe::free(d_src);

    // -------------------------------------------------------------------------
    // 2. Validate max_threads_per_block on live silicon (Field 03)
    // -------------------------------------------------------------------------
    const int max_tpb = props.max_threads_per_block;
    const unsigned tpb_grid = 4;
    const std::size_t tpb_total = static_cast<std::size_t>(tpb_grid) * static_cast<std::size_t>(max_tpb);
    const std::vector<std::uint32_t> h_tpb_in = gpu_probe::init_deterministic_u32(tpb_total, rt_seed ^ 0x1234ULL);
    std::uint32_t* d_tpb_in = gpu_probe::malloc_typed<std::uint32_t>(tpb_total);
    std::uint32_t* d_tpb_out = gpu_probe::malloc_typed<std::uint32_t>(tpb_total);
    gpu_probe::memcpy(d_tpb_in, h_tpb_in.data(), tpb_total * sizeof(std::uint32_t), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memset(d_tpb_out, 0, tpb_total * sizeof(std::uint32_t));

    gpu_probe::launch_kernel(verify_max_threads_block_kernel, dim3(tpb_grid), dim3(max_tpb),
                             static_cast<std::size_t>(max_tpb) * sizeof(std::uint32_t), stream,
                             d_tpb_in, d_tpb_out, max_tpb);
    stream.synchronize();

    std::vector<std::uint32_t> h_tpb_out(tpb_total);
    gpu_probe::memcpy(h_tpb_out.data(), d_tpb_out, tpb_total * sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);

    std::size_t tpb_mismatches = 0;
    for (unsigned b = 0; b < tpb_grid; ++b) {
        std::vector<std::uint32_t> ref_smem(max_tpb);
        for (int tx = 0; tx < max_tpb; ++tx) {
            const std::size_t gid = static_cast<std::size_t>(b) * static_cast<std::size_t>(max_tpb) + static_cast<std::size_t>(tx);
            ref_smem[tx] = h_tpb_in[gid] ^ (static_cast<std::uint32_t>(tx) * 0x9E3779B9U);
        }
        for (int tx = 0; tx < max_tpb; ++tx) {
            const std::size_t gid = static_cast<std::size_t>(b) * static_cast<std::size_t>(max_tpb) + static_cast<std::size_t>(tx);
            const int partner = (tx + (max_tpb / 2) + 1) % max_tpb;
            const int neighbor = (tx + 1) % max_tpb;
            const std::uint32_t expected_val = ref_smem[partner] + (ref_smem[neighbor] ^ 0xA5A55A5AU);
            if (h_tpb_out[gid] != expected_val) {
                tpb_mismatches++;
            }
        }
    }
    const bool max_tpb_verified = (tpb_mismatches == 0);
    gpu_probe::free(d_tpb_out);
    gpu_probe::free(d_tpb_in);

    // -------------------------------------------------------------------------
    // 3. Validate device_memory_bytes & global buffer touch (Field 04)
    // -------------------------------------------------------------------------
    constexpr std::size_t kVerifyMemBytes = 128ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kVerifyWords = kVerifyMemBytes / sizeof(std::uint32_t);
    constexpr std::size_t kStrideWords = 1024ULL;
    constexpr std::uint32_t kMemSeed = 0xC0DEC550U;

    std::uint32_t* d_mem_buf = gpu_probe::malloc_typed<std::uint32_t>(kVerifyWords);
    gpu_probe::memset(d_mem_buf, 0, kVerifyMemBytes);
    gpu_probe::launch_kernel(verify_device_memory_kernel, dim3(64), dim3(256), 0, stream,
                             d_mem_buf, kVerifyWords, kStrideWords, kMemSeed);
    stream.synchronize();

    std::size_t mem_mismatches = 0;
    const std::size_t num_touches = kVerifyWords / kStrideWords;
    for (std::size_t sample_i : {std::size_t{0}, std::size_t{1}, num_touches / 3, (2 * num_touches) / 3, num_touches - 1}) {
        const std::size_t idx = sample_i * kStrideWords;
        std::uint32_t got_word = 0;
        gpu_probe::memcpy(&got_word, d_mem_buf + idx, sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);
        const std::uint32_t exp_word = static_cast<std::uint32_t>(idx ^ kMemSeed) * 2654435761U + 17U;
        if (got_word != exp_word) {
            mem_mismatches++;
        }
    }
    gpu_probe::free(d_mem_buf);
    const bool device_mem_verified = (mem_mismatches == 0) && (props.device_memory_bytes > 0) &&
                                     (props.device_memory_bytes == mem_total_bytes);

    // -------------------------------------------------------------------------
    // 4. Validate subgroup_contract on live silicon (Field 05)
    //    - Shuffle widths {2, 4, 8, 16, 32, 64} across 2-wave CTA (cross-wave isolation)
    //    - 64-bit ballot, any, all
    //    - Partial active-mask divergence & partial tail-wave CTA (45 threads)
    // -------------------------------------------------------------------------
    ShuffleTestRecord* d_shfl_out = gpu_probe::malloc_typed<ShuffleTestRecord>(128);
    gpu_probe::memset(d_shfl_out, 0, 128 * sizeof(ShuffleTestRecord));
    gpu_probe::launch_kernel(verify_subgroup_shuffle_kernel, dim3(1), dim3(128), 0, stream, d_shfl_out);
    stream.synchronize();

    std::vector<ShuffleTestRecord> h_shfl_out(128);
    gpu_probe::memcpy(h_shfl_out.data(), d_shfl_out, 128 * sizeof(ShuffleTestRecord), gpu_probe::MemcpyKind::DeviceToHost);
    gpu_probe::free(d_shfl_out);

    constexpr int kWidths[6] = {2, 4, 8, 16, 32, 64};
    std::size_t width_mismatches[6] = {0, 0, 0, 0, 0, 0};
    std::size_t total_shfl_mismatches = 0;

    for (int tx = 0; tx < 128; ++tx) {
        const int wave_id = tx >> 6;
        const int lane = tx & 63;
        auto val_at = [&](int target_lane) -> int {
            return wave_id * 1000 + target_lane + 17;
        };
        for (int wi = 0; wi < 6; ++wi) {
            const int w = kWidths[wi];
            const int seg_base = lane & ~(w - 1);
            const int sub_lane = lane & (w - 1);
            const int src_sub = (sub_lane + 1) & (w - 1);
            const int delta = (w > 2) ? (w / 2 - 1) : 1;
            const int xor_mask = w / 2;

            const int exp_idx = val_at(seg_base + src_sub);
            const int exp_xor = val_at(lane ^ xor_mask);
            const int exp_up = (sub_lane >= delta) ? val_at(lane - delta) : val_at(lane);
            const int exp_down = (sub_lane + delta < w) ? val_at(lane + delta) : val_at(lane);

            if (h_shfl_out[tx].idx_val[wi] != exp_idx ||
                h_shfl_out[tx].xor_val[wi] != exp_xor ||
                h_shfl_out[tx].up_val[wi] != exp_up ||
                h_shfl_out[tx].down_val[wi] != exp_down) {
                width_mismatches[wi]++;
                total_shfl_mismatches++;
            }
        }
    }

    // Ballot & vote verification
    const std::vector<std::uint64_t> h_ballot_patterns = {
        0x0000000000000000ULL,
        0xFFFFFFFFFFFFFFFFULL,
        0x5555555555555555ULL,
        0xFFFFFFFF00000000ULL,
        0x8000000000000000ULL,
        0xD3A59C6E4B1F8271ULL,
    };
    std::uint64_t* d_ballot_pats = gpu_probe::malloc_typed<std::uint64_t>(6);
    BallotTestRecord* d_ballot_out = gpu_probe::malloc_typed<BallotTestRecord>(64);
    gpu_probe::memcpy(d_ballot_pats, h_ballot_patterns.data(), 6 * sizeof(std::uint64_t), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memset(d_ballot_out, 0, 64 * sizeof(BallotTestRecord));
    gpu_probe::launch_kernel(verify_subgroup_ballot_kernel, dim3(1), dim3(64), 0, stream, d_ballot_pats, d_ballot_out);
    stream.synchronize();

    std::vector<BallotTestRecord> h_ballot_out(64);
    gpu_probe::memcpy(h_ballot_out.data(), d_ballot_out, 64 * sizeof(BallotTestRecord), gpu_probe::MemcpyKind::DeviceToHost);
    gpu_probe::free(d_ballot_out);
    gpu_probe::free(d_ballot_pats);

    std::size_t ballot_mismatches = 0;
    for (int lane = 0; lane < 64; ++lane) {
        for (int p = 0; p < 6; ++p) {
            const std::uint64_t exp_b = h_ballot_patterns[p];
            const int exp_any = (exp_b != 0ULL) ? 1 : 0;
            const int exp_all = (exp_b == 0xFFFFFFFFFFFFFFFFULL) ? 1 : 0;
            if (h_ballot_out[lane].ballot[p] != exp_b ||
                (h_ballot_out[lane].any_flag[p] != 0 ? 1 : 0) != exp_any ||
                (h_ballot_out[lane].all_flag[p] != 0 ? 1 : 0) != exp_all) {
                ballot_mismatches++;
            }
        }
    }

    // Partial active-mask branch divergence test
    const std::vector<std::uint64_t> h_active_patterns = {
        0x00000000FFFFFFFFULL,
        0xFFFFFFFF00000000ULL,
        0xAAAAAAAAAAAAAAAAULL,
        0x8142241818244281ULL,
    };
    const int num_active_pats = static_cast<int>(h_active_patterns.size());
    std::uint64_t* d_active_pats = gpu_probe::malloc_typed<std::uint64_t>(num_active_pats);
    PartialMaskRecord* d_pm_out = gpu_probe::malloc_typed<PartialMaskRecord>(num_active_pats * 64);
    gpu_probe::memcpy(d_active_pats, h_active_patterns.data(),
                      num_active_pats * sizeof(std::uint64_t), gpu_probe::MemcpyKind::HostToDevice);
    gpu_probe::memset(d_pm_out, 0, num_active_pats * 64 * sizeof(PartialMaskRecord));
    gpu_probe::launch_kernel(verify_partial_mask_kernel, dim3(1), dim3(64), 0, stream,
                             d_active_pats, d_pm_out, num_active_pats);
    stream.synchronize();

    std::vector<PartialMaskRecord> h_pm_out(num_active_pats * 64);
    gpu_probe::memcpy(h_pm_out.data(), d_pm_out,
                      num_active_pats * 64 * sizeof(PartialMaskRecord), gpu_probe::MemcpyKind::DeviceToHost);
    gpu_probe::free(d_pm_out);
    gpu_probe::free(d_active_pats);

    std::size_t partial_mask_mismatches = 0;
    for (int p = 0; p < num_active_pats; ++p) {
        const std::uint64_t tmask = h_active_patterns[p];
        const int first_lane = __builtin_ctzll(tmask);
        const int exp_bcast = 500 + p * 100 + first_lane;
        const std::uint64_t exp_even_ballot = tmask & 0x5555555555555555ULL;
        for (int lane = 0; lane < 64; ++lane) {
            const PartialMaskRecord& r = h_pm_out[p * 64 + lane];
            const bool active = (((tmask >> lane) & 1ULL) != 0ULL);
            if (!active) {
                if (r.executed != 0) partial_mask_mismatches++;
            } else {
                if (r.executed != 1 || r.active_mask != tmask ||
                    r.ballot_even != exp_even_ballot || r.broadcast_first_lane_val != exp_bcast) {
                    partial_mask_mismatches++;
                }
            }
        }
    }

    // Partial tail-wave CTA test (blockDim.x = 45 < 64)
    constexpr int kTailThreads = 45;
    std::uint64_t* d_tail_am = gpu_probe::malloc_typed<std::uint64_t>(kTailThreads);
    std::uint64_t* d_tail_bal = gpu_probe::malloc_typed<std::uint64_t>(kTailThreads);
    int* d_tail_shfl = gpu_probe::malloc_typed<int>(kTailThreads);
    gpu_probe::memset(d_tail_am, 0, kTailThreads * sizeof(std::uint64_t));
    gpu_probe::memset(d_tail_bal, 0, kTailThreads * sizeof(std::uint64_t));
    gpu_probe::memset(d_tail_shfl, 0, kTailThreads * sizeof(int));
    gpu_probe::launch_kernel(verify_tail_partial_wave_kernel, dim3(1), dim3(kTailThreads), 0, stream,
                             d_tail_am, d_tail_bal, d_tail_shfl, kTailThreads);
    stream.synchronize();

    std::vector<std::uint64_t> h_tail_am(kTailThreads);
    std::vector<std::uint64_t> h_tail_bal(kTailThreads);
    std::vector<int> h_tail_shfl(kTailThreads);
    gpu_probe::memcpy(h_tail_am.data(), d_tail_am, kTailThreads * sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
    gpu_probe::memcpy(h_tail_bal.data(), d_tail_bal, kTailThreads * sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
    gpu_probe::memcpy(h_tail_shfl.data(), d_tail_shfl, kTailThreads * sizeof(int), gpu_probe::MemcpyKind::DeviceToHost);
    gpu_probe::free(d_tail_shfl);
    gpu_probe::free(d_tail_bal);
    gpu_probe::free(d_tail_am);

    constexpr std::uint64_t kExpTailMask = (1ULL << kTailThreads) - 1ULL;
    constexpr std::uint64_t kExpTailBallotHi = kExpTailMask & 0xFFFFFFFF00000000ULL;
    std::size_t tail_wave_mismatches = 0;
    for (int tx = 0; tx < kTailThreads; ++tx) {
        if (h_tail_am[tx] != kExpTailMask ||
            h_tail_bal[tx] != kExpTailBallotHi ||
            h_tail_shfl[tx] != (1000 + kTailThreads - 1)) {
            tail_wave_mismatches++;
        }
    }

    const bool subgroup_verified =
        (total_shfl_mismatches == 0) && (ballot_mismatches == 0) &&
        (partial_mask_mismatches == 0) && (tail_wave_mismatches == 0);

    // -------------------------------------------------------------------------
    // 5. Calibrate timebase (Field 06):
    //    - Event elapsed resolution (zero-work & short tick staircase)
    //    - device_clock64() tick frequency vs GPU Event & steady_clock across 3 randomized blocks
    // -------------------------------------------------------------------------
    std::uint64_t* d_elapsed_ticks = gpu_probe::malloc_typed<std::uint64_t>(1);
    std::uint32_t* d_tb_checksum = gpu_probe::malloc_typed<std::uint32_t>(64);

    // 5a. Event zero-work & minimum non-zero delta probe
    gpu_probe::Event ev_a(true);
    gpu_probe::Event ev_b(true);
    std::vector<double> zero_event_deltas_us;
    zero_event_deltas_us.reserve(32);
    for (int i = 0; i < 32; ++i) {
        stream.synchronize();
        ev_a.record(stream);
        ev_b.record(stream);
        ev_b.synchronize();
        zero_event_deltas_us.push_back(gpu_probe::Event::elapsed_us(ev_a, ev_b));
    }

    double min_nonzero_event_us = 1e9;
    for (double d : zero_event_deltas_us) {
        if (d > 0.0 && d < min_nonzero_event_us) {
            min_nonzero_event_us = d;
        }
    }
    std::vector<double> fine_event_samples_us;
    fine_event_samples_us.reserve(64);
    for (int step = 0; step < 64; ++step) {
        const std::uint64_t short_ticks = static_cast<std::uint64_t>(step) * 20ULL;
        stream.synchronize();
        ev_a.record(stream);
        gpu_probe::launch_kernel(calibrate_timebase_spin_kernel, dim3(1), dim3(64), 0, stream,
                                 short_ticks, d_elapsed_ticks, d_tb_checksum, 0x55AA1122U);
        ev_b.record(stream);
        ev_b.synchronize();
        const double d = gpu_probe::Event::elapsed_us(ev_a, ev_b);
        fine_event_samples_us.push_back(d);
        if (d > 0.0 && d < min_nonzero_event_us) {
            min_nonzero_event_us = d;
        }
    }
    if (min_nonzero_event_us >= 1e8) {
        min_nonzero_event_us = 0.0;
    }
    std::sort(fine_event_samples_us.begin(), fine_event_samples_us.end());
    double event_resolution_quantum_us = 1e9;
    for (std::size_t i = 1; i < fine_event_samples_us.size(); ++i) {
        const double diff = fine_event_samples_us[i] - fine_event_samples_us[i - 1];
        if (diff > 1e-6 && diff < event_resolution_quantum_us) {
            event_resolution_quantum_us = diff;
        }
    }
    if (event_resolution_quantum_us >= 1e8) {
        event_resolution_quantum_us = min_nonzero_event_us;
    }
    const gpu_probe::SampleStats zero_event_stats = gpu_probe::compute_sample_stats(zero_event_deltas_us);

    // 5b. Randomized complete block calibration of device_clock64() vs Event & Wall clock
    // First probe a 1,000,000-tick pilot so we scale our 4 calibration durations into ~1..10 ms cleanly!
    stream.synchronize();
    ev_a.record(stream);
    gpu_probe::launch_kernel(calibrate_timebase_spin_kernel, dim3(1), dim3(64), 0, stream,
                             1000000ULL, d_elapsed_ticks, d_tb_checksum, 0x11223344U);
    ev_b.record(stream);
    ev_b.synchronize();
    const double pilot_1m_us = std::max(1.0, gpu_probe::Event::elapsed_us(ev_a, ev_b));
    const double rough_ticks_per_ms = 1000000.0 / (pilot_1m_us * 1e-3);
    const std::uint64_t base_ticks_1ms = static_cast<std::uint64_t>(
        std::clamp(rough_ticks_per_ms, 20000.0, 5000000.0));

    const std::vector<std::uint64_t> target_tick_levels = {
        base_ticks_1ms * 1ULL,
        base_ticks_1ms * 2ULL,
        base_ticks_1ms * 5ULL,
        base_ticks_1ms * 10ULL,
    };

    // Warmup
    for (int w = 0; w < opts.warmup; ++w) {
        gpu_probe::launch_kernel(calibrate_timebase_spin_kernel, dim3(1), dim3(64), 0, stream,
                                 target_tick_levels[0], d_elapsed_ticks, d_tb_checksum, 0x778899AAU);
    }
    stream.synchronize();

    struct TimebaseTrial {
        int block_index = 0;
        std::size_t cond_index = 0;
        std::uint64_t target_ticks = 0;
        std::uint64_t actual_ticks = 0;
        double event_us = 0.0;
        double wall_us = 0.0;
        bool checksum_ok = true;
    };

    const auto schedule = gpu_probe::generate_randomized_trial_order(
        target_tick_levels.size(), opts.blocks, static_cast<std::uint32_t>(opts.seed & 0xFFFFFFFFULL));

    std::vector<TimebaseTrial> tb_trials;
    tb_trials.reserve(schedule.size());
    std::size_t tb_checksum_mismatches = 0;

    for (const auto& entry : schedule) {
        const std::uint64_t tgt = target_tick_levels[entry.condition_index];
        const std::uint32_t trial_seed = 0xABC00000U + static_cast<std::uint32_t>(entry.global_step);

        stream.synchronize();
        const auto wall_t0 = std::chrono::steady_clock::now();
        ev_a.record(stream);
        gpu_probe::launch_kernel(calibrate_timebase_spin_kernel, dim3(1), dim3(64), 0, stream,
                                 tgt, d_elapsed_ticks, d_tb_checksum, trial_seed);
        ev_b.record(stream);
        ev_b.synchronize();
        const auto wall_t1 = std::chrono::steady_clock::now();

        std::uint64_t got_ticks = 0;
        std::vector<std::uint32_t> h_chk(64);
        gpu_probe::memcpy(&got_ticks, d_elapsed_ticks, sizeof(std::uint64_t), gpu_probe::MemcpyKind::DeviceToHost);
        gpu_probe::memcpy(h_chk.data(), d_tb_checksum, 64 * sizeof(std::uint32_t), gpu_probe::MemcpyKind::DeviceToHost);

        bool chk_ok = (got_ticks >= tgt);
        for (int tx = 0; tx < 64; ++tx) {
            std::uint32_t exp = trial_seed ^ (static_cast<std::uint32_t>(tx) * 0x9E3779B9U);
            exp = exp * 1664525U + 1013904223U;
            if (h_chk[tx] != exp) {
                chk_ok = false;
                tb_checksum_mismatches++;
            }
        }

        TimebaseTrial tr;
        tr.block_index = entry.block_index;
        tr.cond_index = entry.condition_index;
        tr.target_ticks = tgt;
        tr.actual_ticks = got_ticks;
        tr.event_us = gpu_probe::Event::elapsed_us(ev_a, ev_b);
        tr.wall_us = std::chrono::duration<double, std::micro>(wall_t1 - wall_t0).count();
        tr.checksum_ok = chk_ok;
        tb_trials.push_back(tr);
    }

    gpu_probe::free(d_tb_checksum);
    gpu_probe::free(d_elapsed_ticks);

    // Compute per-block differential slope (kHz = ticks / ms = (ticks / us) * 1000.0)
    std::vector<double> block_clock64_vs_event_khz;
    std::vector<double> block_clock64_vs_wall_khz;
    std::vector<double> block_event_vs_wall_ratio;

    for (int b = 0; b < opts.blocks; ++b) {
        std::vector<double> ev_us_vec, wall_us_vec, ticks_vec;
        for (const auto& tr : tb_trials) {
            if (tr.block_index == b) {
                ev_us_vec.push_back(tr.event_us);
                wall_us_vec.push_back(tr.wall_us);
                ticks_vec.push_back(static_cast<double>(tr.actual_ticks));
            }
        }
        const double ticks_per_ev_us = linear_slope(ev_us_vec, ticks_vec);
        const double ticks_per_wall_us = linear_slope(wall_us_vec, ticks_vec);
        const double ev_per_wall = linear_slope(wall_us_vec, ev_us_vec);
        block_clock64_vs_event_khz.push_back(ticks_per_ev_us * 1000.0);
        block_clock64_vs_wall_khz.push_back(ticks_per_wall_us * 1000.0);
        block_event_vs_wall_ratio.push_back(ev_per_wall);
    }

    const gpu_probe::SampleStats clk64_event_khz_stats = gpu_probe::compute_sample_stats(block_clock64_vs_event_khz);
    const gpu_probe::SampleStats clk64_wall_khz_stats = gpu_probe::compute_sample_stats(block_clock64_vs_wall_khz);
    const gpu_probe::SampleStats ev_wall_ratio_stats = gpu_probe::compute_sample_stats(block_event_vs_wall_ratio);

    const gpu_probe::SentinelDriftReport sentinel_post = sentinel.check_drift(stream, 0.05);

    const bool all_passed = cu_wave_verified && max_tpb_verified && device_mem_verified &&
                            subgroup_verified && (tb_checksum_mismatches == 0) &&
                            sentinel_pre.within_drift_budget && sentinel_post.within_drift_budget;

    // -------------------------------------------------------------------------
    // 6. Emit structured JSON
    // -------------------------------------------------------------------------
    gpu_probe::JsonWriter jw;
    jw.begin_object();
    jw.field("probe_id", "p00_inventory");
    jw.field("device_id", opts.device);
    jw.field("visible_device_count", visible_device_count);
    jw.field("all_verified", all_passed);
    jw.field("dvfs_burn_ms", burn_ms);

    jw.key("runtime_versions");
    jw.begin_object();
    jw.field("runtime_version", runtime_ver);
    jw.field("driver_version", driver_ver);
    jw.end_object();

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
    jw.field("device_memory_bytes", props.device_memory_bytes);
    jw.field("mem_info_total_bytes", mem_total_bytes);
    jw.field("mem_info_free_bytes", mem_free_bytes);
    jw.field("l2_cache_bytes", props.l2_cache_bytes);
    jw.field("clock_rate_khz", props.clock_rate_khz);
    jw.field("memory_clock_rate_khz", props.memory_clock_rate_khz);
    jw.field("memory_bus_width_bits", props.memory_bus_width_bits);
    jw.field("major", props.major);
    jw.field("minor", props.minor);
    jw.field("async_engine_count", props.async_engine_count);
    jw.end_object();

    jw.key("inventory_validation");
    jw.begin_object();
    jw.field("cu_and_wave_verified", cu_wave_verified);
    jw.field("cu_test_launched_ctas", static_cast<std::size_t>(cu_grid));
    jw.field("cu_test_completed_ctas", static_cast<std::size_t>(h_cta_count));
    jw.field("lane_id_errors", h_lane_errors);
    jw.field("all_full_wave64_masks", all_full_wave64_masks);
    jw.field("cu_test_max_rel_err", cu_tol.max_rel_err);
    jw.field("max_threads_per_block_verified", max_tpb_verified);
    jw.field("max_threads_per_block_mismatches", tpb_mismatches);
    jw.field("device_memory_verified", device_mem_verified);
    jw.field("device_memory_probe_bytes", kVerifyMemBytes);
    jw.field("device_memory_mismatches", mem_mismatches);
    jw.end_object();

    jw.key("subgroup_contract");
    jw.begin_object();
    jw.field("verified", subgroup_verified);
    jw.field("wave_width", props.wave_width);
    jw.field("lockstep_wave", all_full_wave64_masks);
    jw.field("ballot_bits", 64);
    jw.field("ballot_mismatches", ballot_mismatches);
    jw.field("cross_wave_isolation_verified", total_shfl_mismatches == 0);
    jw.field("partial_active_mask_supported", partial_mask_mismatches == 0);
    jw.field("partial_active_mask_mismatches", partial_mask_mismatches);
    jw.field("tail_partial_wave_supported", tail_wave_mismatches == 0);
    jw.field("tail_partial_wave_threads_tested", kTailThreads);
    jw.field("tail_partial_wave_mismatches", tail_wave_mismatches);
    jw.key("supported_shuffle_widths");
    jw.begin_array();
    for (int wi = 0; wi < 6; ++wi) {
        if (width_mismatches[wi] == 0) {
            jw.value(kWidths[wi]);
        }
    }
    jw.end_array();
    jw.key("shuffle_width_mismatches");
    jw.begin_object();
    for (int wi = 0; wi < 6; ++wi) {
        jw.field(std::to_string(kWidths[wi]), width_mismatches[wi]);
    }
    jw.end_object();
    jw.end_object();

    jw.key("timebase");
    jw.begin_object();
    jw.field("reported_shader_clock_khz", props.clock_rate_khz);
    jw.field("event_resolution_quantum_us", event_resolution_quantum_us);
    jw.field("min_nonzero_event_delta_us", min_nonzero_event_us);
    jw.key("zero_work_event_us");
    gpu_probe::write_sample_stats_json(jw, zero_event_stats);
    jw.key("clock64_vs_event_khz");
    gpu_probe::write_sample_stats_json(jw, clk64_event_khz_stats);
    jw.key("clock64_vs_wall_khz");
    gpu_probe::write_sample_stats_json(jw, clk64_wall_khz_stats);
    jw.key("event_vs_wall_slope");
    gpu_probe::write_sample_stats_json(jw, ev_wall_ratio_stats);
    jw.field("checksum_mismatches", tb_checksum_mismatches);
    jw.key("randomized_trials");
    jw.begin_array();
    for (const auto& tr : tb_trials) {
        jw.begin_object();
        jw.field("block_index", tr.block_index);
        jw.field("cond_index", tr.cond_index);
        jw.field("target_ticks", static_cast<unsigned long long>(tr.target_ticks));
        jw.field("actual_ticks", static_cast<unsigned long long>(tr.actual_ticks));
        jw.field("event_us", tr.event_us);
        jw.field("wall_us", tr.wall_us);
        jw.field("checksum_ok", tr.checksum_ok);
        jw.end_object();
    }
    jw.end_array();
    jw.end_object();

    jw.key("sentinel_pre");
    write_sentinel_json(jw, sentinel_pre);
    jw.key("sentinel_post");
    write_sentinel_json(jw, sentinel_post);

    jw.end_object();

    gpu_probe::emit_json_output(opts, jw.str());
    return all_passed ? 0 : 1;
}
