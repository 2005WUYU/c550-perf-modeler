#include "skinny_kernels_common.cuh"

#include <fstream>
#include <functional>
#include <map>

// --- Control 1 & 2 & 5 & 6 Kernels ---
#define DEFINE_P4_MAIN_IDX(NAME, S, T, P, LD, TF)                            \
  extern "C" __global__ __launch_bounds__(T) void NAME(                      \
      const __half* __restrict__ arg_t0,                                     \
      const __half* __restrict__ arg_t1,                                     \
      __half* __restrict__ arg_t2,                                           \
      float* __restrict__ tmp_b0) {                                          \
    skinny_main_body<S, T, P, LD, TF>(arg_t0, arg_t1, arg_t2, tmp_b0);       \
  }

// Control 1: split-fastest vs tile-fastest
DEFINE_P4_MAIN_IDX(p4_c1_main_s16_t128_p1_splitfast, 16, 128, 1, 4096, false)
DEFINE_P4_MAIN_IDX(p4_c1_main_s16_t128_p1_tilefast, 16, 128, 1, 4096, true)
DEFINE_P4_MAIN_IDX(p4_c1_main_s8_t256_p1_splitfast, 8, 256, 1, 4096, false)
DEFINE_P4_MAIN_IDX(p4_c1_main_s8_t256_p1_tilefast, 8, 256, 1, 4096, true)
DEFINE_P4_MAIN_IDX(p4_c1_main_s8_t256_p16_splitfast, 8, 256, 16, 4096, false)
DEFINE_P4_MAIN_IDX(p4_c1_main_s8_t256_p16_tilefast, 8, 256, 16, 4096, true)

// Control 3: guarded scratch write kernels
#define DEFINE_P4_MAIN_GUARD(NAME, S, T, P)                                  \
  extern "C" __global__ __launch_bounds__(T) void NAME(                      \
      const __half* __restrict__ arg_t0,                                     \
      const __half* __restrict__ arg_t1,                                     \
      __half* __restrict__ arg_t2,                                           \
      float* __restrict__ tmp_b0,                                            \
      int enable_scratch_write,                                              \
      int sink_cta,                                                          \
      float impossible_sentinel) {                                           \
    skinny_main_guarded_write_body<S, T, P, 4096>(                           \
        arg_t0, arg_t1, arg_t2, tmp_b0,                                      \
        enable_scratch_write, sink_cta, impossible_sentinel);                \
  }

DEFINE_P4_MAIN_GUARD(p4_c3_main_guard_s16_t128_p1, 16, 128, 1)
DEFINE_P4_MAIN_GUARD(p4_c3_main_guard_s16_t128_p16, 16, 128, 16)
DEFINE_P4_MAIN_GUARD(p4_c3_main_guard_s8_t256_p1, 8, 256, 1)
DEFINE_P4_MAIN_GUARD(p4_c3_main_guard_s8_t256_p16, 8, 256, 16)

// Control 4 & general merge kernels (96 CTAs vs 6 CTAs, split_k in {4, 8, 16, 32})
#define DEFINE_P4_MERGE(NAME, S, P, CTAS)                                    \
  extern "C" __global__ __launch_bounds__(256) void NAME(                    \
      const __half* __restrict__ arg_t0,                                     \
      const __half* __restrict__ arg_t1,                                     \
      __half* __restrict__ arg_t2,                                           \
      float* __restrict__ tmp_b0) {                                          \
    skinny_merge_body<S, P, CTAS>(arg_t0, arg_t1, arg_t2, tmp_b0);           \
  }

DEFINE_P4_MERGE(p4_merge_s4_p1_cta96, 4, 1, 96)
DEFINE_P4_MERGE(p4_merge_s8_p1_cta96, 8, 1, 96)
DEFINE_P4_MERGE(p4_merge_s8_p1_cta6, 8, 1, 6)
DEFINE_P4_MERGE(p4_merge_s8_p16_cta96, 8, 16, 96)
DEFINE_P4_MERGE(p4_merge_s8_p16_cta6, 8, 16, 6)
DEFINE_P4_MERGE(p4_merge_s16_p1_cta96, 16, 1, 96)
DEFINE_P4_MERGE(p4_merge_s16_p1_cta6, 16, 1, 6)
DEFINE_P4_MERGE(p4_merge_s16_p16_cta96, 16, 16, 96)
DEFINE_P4_MERGE(p4_merge_s16_p16_cta6, 16, 16, 6)
DEFINE_P4_MERGE(p4_merge_s32_p1_cta96, 32, 1, 96)

// Control 6: split_k in {4, 8, 16, 32} x threads in {128, 256} (pitch=1, b_ld=4096)
DEFINE_P4_MAIN_IDX(p4_c6_main_s4_t128_p1, 4, 128, 1, 4096, false)
DEFINE_P4_MAIN_IDX(p4_c6_main_s8_t128_p1, 8, 128, 1, 4096, false)
DEFINE_P4_MAIN_IDX(p4_c6_main_s16_t128_p1, 16, 128, 1, 4096, false)
DEFINE_P4_MAIN_IDX(p4_c6_main_s32_t128_p1, 32, 128, 1, 4096, false)
DEFINE_P4_MAIN_IDX(p4_c6_main_s4_t256_p1, 4, 256, 1, 4096, false)
DEFINE_P4_MAIN_IDX(p4_c6_main_s8_t256_p1, 8, 256, 1, 4096, false)
DEFINE_P4_MAIN_IDX(p4_c6_main_s16_t256_p1, 16, 256, 1, 4096, false)
DEFINE_P4_MAIN_IDX(p4_c6_main_s32_t256_p1, 32, 256, 1, 4096, false)

namespace {

static void print_vec_json(FILE* fp, const std::vector<double>& v) {
  std::fprintf(fp, "[");
  for (size_t i = 0; i < v.size(); ++i) {
    std::fprintf(fp, "%s%.4f", i ? ", " : "", v[i]);
  }
  std::fprintf(fp, "]");
}

struct TimedTrialSpec {
  std::string group;
  std::string arm_id;
  std::string metric;  // e.g. main_batched16, full_batched16, merge_batched16, main_single, full_single, merge_single
  bool is_batched;
  std::function<void(mcStream_t)> pre_hook;
  std::function<void(mcStream_t, int)> launch_slot;
};

struct SummaryStat {
  double pooled_median_us = 0.0;
  double pooled_iqr_us = 0.0;
  double block_median_mean_us = 0.0;
  std::vector<double> block_medians_us;
};

static SummaryStat summarize_blocks(const std::vector<std::vector<double>>& bvecs) {
  SummaryStat st;
  std::vector<double> pooled;
  for (const auto& sv : bvecs) {
    st.block_medians_us.push_back(c550_percentile(sv, 50.0));
    pooled.insert(pooled.end(), sv.begin(), sv.end());
  }
  st.pooled_median_us = c550_percentile(pooled, 50.0);
  st.pooled_iqr_us = c550_percentile(pooled, 75.0) - c550_percentile(pooled, 25.0);
  st.block_median_mean_us = c550_mean(st.block_medians_us);
  return st;
}

static void print_stat_json(FILE* fp, const SummaryStat& st) {
  std::fprintf(fp, "{\"pooled_median_us\": %.4f, \"pooled_iqr_us\": %.4f, \"block_median_mean_us\": %.4f, \"block_medians_us\": ",
               st.pooled_median_us, st.pooled_iqr_us, st.block_median_mean_us);
  print_vec_json(fp, st.block_medians_us);
  std::fprintf(fp, "}");
}

}  // namespace

int main(int argc, char** argv) {
  std::string json_out;
  int warmup = 5;
  int reps = 21;
  int blocks = 3;
  int cold_ring = 8;
  int batch_n = 16;
  int expected_bus = 0x34;
  uint32_t seed = 20261219u;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
    else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
    else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    else if (a == "--blocks" && i + 1 < argc) blocks = std::atoi(argv[++i]);
    else if (a == "--cold-ring" && i + 1 < argc) cold_ring = std::atoi(argv[++i]);
    else if (a == "--expected-pci-bus" && i + 1 < argc) expected_bus = std::strtol(argv[++i], nullptr, 0);
    else if (a == "--seed" && i + 1 < argc) seed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
  }

  DeviceMetadata dev = init_and_verify_gpu1(expected_bus);

  mcStream_t s0;
  C550_CHECK_MC(mcStreamCreate(&s0));
  mcEvent_t ev0, ev1;
  C550_CHECK_MC(mcEventCreate(&ev0));
  C550_CHECK_MC(mcEventCreate(&ev1));

  std::vector<__half> host_A, host_B_4096, host_B_4160;
  std::vector<double> ref_C_fp64;
  generate_skinny_fp16_problem(seed, host_A, host_B_4096, host_B_4160, ref_C_fp64);

  const size_t bytes_A = 4096ULL * sizeof(__half);
  const size_t bytes_B = 6144ULL * 4096ULL * sizeof(__half);
  const size_t bytes_C = 6144ULL * sizeof(__half);
  const size_t max_scratch_bytes = 32ULL * 16ULL * 6144ULL * sizeof(float);

  std::vector<__half*> d_A(cold_ring, nullptr);
  std::vector<__half*> d_C(cold_ring, nullptr);
  for (int r = 0; r < cold_ring; ++r) {
    C550_CHECK_MC(mcMalloc(&d_A[r], bytes_A));
    C550_CHECK_MC(mcMemcpy(d_A[r], host_A.data(), bytes_A, mcMemcpyHostToDevice));
    C550_CHECK_MC(mcMalloc(&d_C[r], bytes_C));
    C550_CHECK_MC(mcMemset(d_C[r], 0, bytes_C));
  }

  // Control 2 base alignment rings: +0B, +128B, +512B, +4096B, +65536B
  // Offset index 0 (+0B) also serves as the standard cold_ring d_B for Controls 1, 3, 4, 5, 6!
  const std::vector<size_t> align_offsets_bytes = {0ULL, 128ULL, 512ULL, 4096ULL, 65536ULL};
  std::vector<std::vector<uint8_t*>> d_B_raw(align_offsets_bytes.size(), std::vector<uint8_t*>(cold_ring, nullptr));
  std::vector<std::vector<__half*>> d_B_aligned(align_offsets_bytes.size(), std::vector<__half*>(cold_ring, nullptr));
  for (size_t oi = 0; oi < align_offsets_bytes.size(); ++oi) {
    size_t off_b = align_offsets_bytes[oi];
    for (int r = 0; r < cold_ring; ++r) {
      C550_CHECK_MC(mcMalloc(&d_B_raw[oi][r], bytes_B + 65536ULL));
      // Guarantee base is 65536-byte aligned before adding exact off_b!
      uintptr_t raw_addr = reinterpret_cast<uintptr_t>(d_B_raw[oi][r]);
      uintptr_t aligned_64k = (raw_addr + 65535ULL) & ~uintptr_t(65535ULL);
      // Wait: if raw_addr wasn't 64KiB aligned, bytes_B + 65536ULL might overflow if we also add off_b!
      // Let's check: allocate bytes_B + 131072ULL so aligned_64k + off_b + bytes_B always fits!
      C550_CHECK_MC(mcFree(d_B_raw[oi][r]));
      C550_CHECK_MC(mcMalloc(&d_B_raw[oi][r], bytes_B + 131072ULL));
      raw_addr = reinterpret_cast<uintptr_t>(d_B_raw[oi][r]);
      aligned_64k = (raw_addr + 65535ULL) & ~uintptr_t(65535ULL);
      d_B_aligned[oi][r] = reinterpret_cast<__half*>(aligned_64k + off_b);
      C550_CHECK_MC(mcMemcpy(d_B_aligned[oi][r], host_B_4096.data(), bytes_B, mcMemcpyHostToDevice));
    }
  }
  const auto& d_B0 = d_B_aligned[0];  // exact 64KiB-aligned + 0B cold ring

  float* d_tmp = nullptr;
  C550_CHECK_MC(mcMalloc(&d_tmp, max_scratch_bytes));
  std::vector<float> poison(max_scratch_bytes / sizeof(float), -999.0f);

  std::map<std::string, AccuracyMetrics> acc_map;
  auto check_pair = [&](const std::string& tag, size_t scratch_b,
                        std::function<void()> run_fn) {
    C550_CHECK_MC(mcMemcpy(d_tmp, poison.data(), scratch_b, mcMemcpyHostToDevice));
    C550_CHECK_MC(mcMemset(d_C[0], 0, bytes_C));
    run_fn();
    C550_CHECK_MC(mcDeviceSynchronize());
    AccuracyMetrics m = verify_output_fp64(d_C[0], ref_C_fp64);
    if (!m.passed) {
      std::fprintf(stderr, "Numerical check FAILED on %s: max_abs=%.6f max_rel=%.6f\n",
                   tag.c_str(), m.max_abs_err, m.max_rel_err);
      std::exit(4);
    }
    acc_map[tag] = m;
  };

  // --- Numerical Verification Across ALL 6 Controls ---
  // Control 1: CTA indexing order
  check_pair("c1_s16_t128_p1_splitfast", 16ULL * 6144ULL * 4, [&]() {
    p4_c1_main_s16_t128_p1_splitfast<<<1536, 128, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s16_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c1_s16_t128_p1_tilefast", 16ULL * 6144ULL * 4, [&]() {
    p4_c1_main_s16_t128_p1_tilefast<<<1536, 128, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s16_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c1_s8_t256_p1_splitfast", 8ULL * 6144ULL * 4, [&]() {
    p4_c1_main_s8_t256_p1_splitfast<<<768, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s8_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c1_s8_t256_p1_tilefast", 8ULL * 6144ULL * 4, [&]() {
    p4_c1_main_s8_t256_p1_tilefast<<<768, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s8_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c1_s8_t256_p16_splitfast", 8ULL * 16ULL * 6144ULL * 4, [&]() {
    p4_c1_main_s8_t256_p16_splitfast<<<768, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s8_p16_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c1_s8_t256_p16_tilefast", 8ULL * 16ULL * 6144ULL * 4, [&]() {
    p4_c1_main_s8_t256_p16_tilefast<<<768, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s8_p16_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });

  // Control 2: Base alignment offsets (+0B..+65536B)
  for (size_t oi = 0; oi < align_offsets_bytes.size(); ++oi) {
    std::string s_off = std::to_string(align_offsets_bytes[oi]);
    check_pair("c2_s16_t128_p1_off" + s_off, 16ULL * 6144ULL * 4, [&]() {
      p4_c1_main_s16_t128_p1_splitfast<<<1536, 128, 0, s0>>>(d_A[0], d_B_aligned[oi][0], d_C[0], d_tmp);
      p4_merge_s16_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B_aligned[oi][0], d_C[0], d_tmp);
    });
    check_pair("c2_s8_t256_p16_off" + s_off, 8ULL * 16ULL * 6144ULL * 4, [&]() {
      p4_c1_main_s8_t256_p16_splitfast<<<768, 256, 0, s0>>>(d_A[0], d_B_aligned[oi][0], d_C[0], d_tmp);
      p4_merge_s8_p16_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B_aligned[oi][0], d_C[0], d_tmp);
    });
  }

  // Control 3: Guarded scratch write (verify write_on matches FP64, and write_off updates ONLY sink d_tmp[0]!)
  check_pair("c3_s16_t128_p1_write_on", 16ULL * 6144ULL * 4, [&]() {
    p4_c3_main_guard_s16_t128_p1<<<1536, 128, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp, 1, 0, 1.0e37f);
    p4_merge_s16_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c3_s16_t128_p16_write_on", 16ULL * 16ULL * 6144ULL * 4, [&]() {
    p4_c3_main_guard_s16_t128_p16<<<1536, 128, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp, 1, 0, 1.0e37f);
    p4_merge_s16_p16_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c3_s8_t256_p1_write_on", 8ULL * 6144ULL * 4, [&]() {
    p4_c3_main_guard_s8_t256_p1<<<768, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp, 1, 0, 1.0e37f);
    p4_merge_s8_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c3_s8_t256_p16_write_on", 8ULL * 16ULL * 6144ULL * 4, [&]() {
    p4_c3_main_guard_s8_t256_p16<<<768, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp, 1, 0, 1.0e37f);
    p4_merge_s8_p16_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });

  // Verify sink-only behavior when write_off (enable_scratch_write = 0)
  bool sink_verified = true;
  {
    const size_t check_elems = 16ULL * 6144ULL;
    C550_CHECK_MC(mcMemcpy(d_tmp, poison.data(), check_elems * sizeof(float), mcMemcpyHostToDevice));
    p4_c3_main_guard_s16_t128_p1<<<1536, 128, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp, 0, 0, 1.0e37f);
    C550_CHECK_MC(mcDeviceSynchronize());
    std::vector<float> host_tmp(check_elems);
    C550_CHECK_MC(mcMemcpy(host_tmp.data(), d_tmp, check_elems * sizeof(float), mcMemcpyDeviceToHost));
    if (host_tmp[0] == -999.0f || !std::isfinite(host_tmp[0])) sink_verified = false;
    for (size_t idx = 1; idx < check_elems; ++idx) {
      if (host_tmp[idx] != -999.0f) {
        sink_verified = false;
        break;
      }
    }
    if (!sink_verified) {
      std::fprintf(stderr, "Control 3 sink verification FAILED!\n");
      return 4;
    }
  }

  // Control 4: 6-CTA merge vs 96-CTA merge correctness
  check_pair("c4_s8_p1_cta6", 8ULL * 6144ULL * 4, [&]() {
    p4_c1_main_s8_t256_p1_splitfast<<<768, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s8_p1_cta6<<<6, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c4_s8_p16_cta6", 8ULL * 16ULL * 6144ULL * 4, [&]() {
    p4_c1_main_s8_t256_p16_splitfast<<<768, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s8_p16_cta6<<<6, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c4_s16_p1_cta6", 16ULL * 6144ULL * 4, [&]() {
    p4_c1_main_s16_t128_p1_splitfast<<<1536, 128, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s16_p1_cta6<<<6, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c4_s16_p16_cta6", 16ULL * 16ULL * 6144ULL * 4, [&]() {
    p4_c3_main_guard_s16_t128_p16<<<1536, 128, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp, 1, 0, 1.0e37f);
    p4_merge_s16_p16_cta6<<<6, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });

  // Control 6: split_k in {4, 8, 16, 32} x threads in {128, 256} correctness
  check_pair("c6_s4_t128_p1", 4ULL * 6144ULL * 4, [&]() {
    p4_c6_main_s4_t128_p1<<<384, 128, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s4_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c6_s8_t128_p1", 8ULL * 6144ULL * 4, [&]() {
    p4_c6_main_s8_t128_p1<<<768, 128, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s8_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c6_s16_t128_p1", 16ULL * 6144ULL * 4, [&]() {
    p4_c6_main_s16_t128_p1<<<1536, 128, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s16_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c6_s32_t128_p1", 32ULL * 6144ULL * 4, [&]() {
    p4_c6_main_s32_t128_p1<<<3072, 128, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s32_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c6_s4_t256_p1", 4ULL * 6144ULL * 4, [&]() {
    p4_c6_main_s4_t256_p1<<<384, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s4_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c6_s8_t256_p1", 8ULL * 6144ULL * 4, [&]() {
    p4_c6_main_s8_t256_p1<<<768, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s8_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c6_s16_t256_p1", 16ULL * 6144ULL * 4, [&]() {
    p4_c6_main_s16_t256_p1<<<1536, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s16_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });
  check_pair("c6_s32_t256_p1", 32ULL * 6144ULL * 4, [&]() {
    p4_c6_main_s32_t256_p1<<<3072, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
    p4_merge_s32_p1_cta96<<<96, 256, 0, s0>>>(d_A[0], d_B0[0], d_C[0], d_tmp);
  });

  C550_CHECK_MC(mcMemset(d_tmp, 0, max_scratch_bytes));

  // --- Build Complete Trial Table for All 6 Controls ---
  std::vector<TimedTrialSpec> specs;
  auto add_main_and_full = [&](const std::string& group, const std::string& arm_id,
                               std::function<void(mcStream_t, int)> main_fn,
                               std::function<void(mcStream_t, int)> merge_fn) {
    auto nop = [](mcStream_t) {};
    specs.push_back({group, arm_id, "main_batched16", true, nop, main_fn});
    specs.push_back({group, arm_id, "main_single", false, nop, main_fn});
    if (merge_fn) {
      auto both_fn = [main_fn, merge_fn](mcStream_t st, int sl) {
        main_fn(st, sl);
        merge_fn(st, sl);
      };
      specs.push_back({group, arm_id, "full_batched16", true, nop, both_fn});
      specs.push_back({group, arm_id, "full_single", false, nop, both_fn});
    }
  };

  // 1. Control 1: CTA indexing order (plus dynamic-SMEM occupancy-clamped controls at 8 and 5 CTAs/CU)
  auto find_dyn_smem_for_occ = [](const void* fn, int threads, int target_occ) -> size_t {
    for (size_t smem = 0; smem <= 65536; smem += 512) {
      int occ = 0;
      if (mcOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, threads, smem) == mcSuccess && occ == target_occ) {
        return smem;
      }
    }
    return 0;
  };
  const size_t smem_sf_occ8 = find_dyn_smem_for_occ(reinterpret_cast<const void*>(p4_c1_main_s16_t128_p1_splitfast), 128, 8);
  const size_t smem_sf_occ5 = find_dyn_smem_for_occ(reinterpret_cast<const void*>(p4_c1_main_s16_t128_p1_splitfast), 128, 5);
  const size_t smem_tf_occ5 = find_dyn_smem_for_occ(reinterpret_cast<const void*>(p4_c1_main_s16_t128_p1_tilefast), 128, 5);
  if (smem_sf_occ8 == 0 || smem_sf_occ5 == 0 || smem_tf_occ5 == 0) {
    std::fprintf(stderr, "Failed to find dynamic SMEM for target occupancies (8, 5): %zu %zu %zu\n",
                 smem_sf_occ8, smem_sf_occ5, smem_tf_occ5);
    return 6;
  }
  add_main_and_full("control1_cta_indexing", "s16_t128_p1_split_fastest",
                    [&](mcStream_t st, int sl) { p4_c1_main_s16_t128_p1_splitfast<<<1536, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                    [&](mcStream_t st, int sl) { p4_merge_s16_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_main_and_full("control1_cta_indexing", "s16_t128_p1_split_fastest_cap_occ8",
                    [&, smem_sf_occ8](mcStream_t st, int sl) { p4_c1_main_s16_t128_p1_splitfast<<<1536, 128, smem_sf_occ8, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                    [&](mcStream_t st, int sl) { p4_merge_s16_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_main_and_full("control1_cta_indexing", "s16_t128_p1_split_fastest_cap_occ5",
                    [&, smem_sf_occ5](mcStream_t st, int sl) { p4_c1_main_s16_t128_p1_splitfast<<<1536, 128, smem_sf_occ5, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                    [&](mcStream_t st, int sl) { p4_merge_s16_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_main_and_full("control1_cta_indexing", "s16_t128_p1_tile_fastest",
                    [&](mcStream_t st, int sl) { p4_c1_main_s16_t128_p1_tilefast<<<1536, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                    [&](mcStream_t st, int sl) { p4_merge_s16_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_main_and_full("control1_cta_indexing", "s16_t128_p1_tile_fastest_cap_occ5",
                    [&, smem_tf_occ5](mcStream_t st, int sl) { p4_c1_main_s16_t128_p1_tilefast<<<1536, 128, smem_tf_occ5, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                    [&](mcStream_t st, int sl) { p4_merge_s16_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_main_and_full("control1_cta_indexing", "s8_t256_p1_split_fastest",
                    [&](mcStream_t st, int sl) { p4_c1_main_s8_t256_p1_splitfast<<<768, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                    [&](mcStream_t st, int sl) { p4_merge_s8_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_main_and_full("control1_cta_indexing", "s8_t256_p1_tile_fastest",
                    [&](mcStream_t st, int sl) { p4_c1_main_s8_t256_p1_tilefast<<<768, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                    [&](mcStream_t st, int sl) { p4_merge_s8_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_main_and_full("control1_cta_indexing", "s8_t256_p16_split_fastest",
                    [&](mcStream_t st, int sl) { p4_c1_main_s8_t256_p16_splitfast<<<768, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                    [&](mcStream_t st, int sl) { p4_merge_s8_p16_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_main_and_full("control1_cta_indexing", "s8_t256_p16_tile_fastest",
                    [&](mcStream_t st, int sl) { p4_c1_main_s8_t256_p16_tilefast<<<768, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                    [&](mcStream_t st, int sl) { p4_merge_s8_p16_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });

  // 2. Control 2: Base alignment offsets (+0B, +128B, +512B, +4096B, +65536B)
  for (size_t oi = 0; oi < align_offsets_bytes.size(); ++oi) {
    std::string s_off = std::to_string(align_offsets_bytes[oi]) + "B";
    add_main_and_full("control2_base_alignment", "s16_t128_p1_off_" + s_off,
                      [&, oi](mcStream_t st, int sl) { p4_c1_main_s16_t128_p1_splitfast<<<1536, 128, 0, st>>>(d_A[sl], d_B_aligned[oi][sl], d_C[sl], d_tmp); },
                      [&, oi](mcStream_t st, int sl) { p4_merge_s16_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B_aligned[oi][sl], d_C[sl], d_tmp); });
    add_main_and_full("control2_base_alignment", "s8_t256_p16_off_" + s_off,
                      [&, oi](mcStream_t st, int sl) { p4_c1_main_s8_t256_p16_splitfast<<<768, 256, 0, st>>>(d_A[sl], d_B_aligned[oi][sl], d_C[sl], d_tmp); },
                      [&, oi](mcStream_t st, int sl) { p4_merge_s8_p16_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B_aligned[oi][sl], d_C[sl], d_tmp); });
  }

  // 3. Control 3: Scratch write suppression (main-only with normal writes vs suppressed single-sink)
  for (int wmode : {1, 0}) {
    std::string sfx = wmode ? "_write_normal" : "_write_suppressed_sink";
    add_main_and_full("control3_scratch_write_suppression", "s16_t128_p1" + sfx,
                      [&, wmode](mcStream_t st, int sl) { p4_c3_main_guard_s16_t128_p1<<<1536, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp, wmode, 0, 1.0e37f); },
                      nullptr);
    add_main_and_full("control3_scratch_write_suppression", "s16_t128_p16" + sfx,
                      [&, wmode](mcStream_t st, int sl) { p4_c3_main_guard_s16_t128_p16<<<1536, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp, wmode, 0, 1.0e37f); },
                      nullptr);
    add_main_and_full("control3_scratch_write_suppression", "s8_t256_p1" + sfx,
                      [&, wmode](mcStream_t st, int sl) { p4_c3_main_guard_s8_t256_p1<<<768, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp, wmode, 0, 1.0e37f); },
                      nullptr);
    add_main_and_full("control3_scratch_write_suppression", "s8_t256_p16" + sfx,
                      [&, wmode](mcStream_t st, int sl) { p4_c3_main_guard_s8_t256_p16<<<768, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp, wmode, 0, 1.0e37f); },
                      nullptr);
  }

  // 4. Control 4: Merge CTA geometry (96 CTAs vs 6 CTAs)
  auto add_merge_arm = [&](const std::string& arm_id,
                           std::function<void(mcStream_t, int)> prep_main,
                           std::function<void(mcStream_t, int)> merge_fn) {
    auto pre = [prep_main](mcStream_t st) {
      prep_main(st, 0);
      C550_CHECK_MC(mcStreamSynchronize(st));
    };
    auto nop = [](mcStream_t) {};
    auto both_fn = [prep_main, merge_fn](mcStream_t st, int sl) {
      prep_main(st, sl);
      merge_fn(st, sl);
    };
    specs.push_back({"control4_merge_cta_geometry", arm_id, "merge_batched16", true, pre, merge_fn});
    specs.push_back({"control4_merge_cta_geometry", arm_id, "merge_single", false, pre, merge_fn});
    specs.push_back({"control4_merge_cta_geometry", arm_id, "full_batched16", true, nop, both_fn});
    specs.push_back({"control4_merge_cta_geometry", arm_id, "full_single", false, nop, both_fn});
  };
  add_merge_arm("s8_p1_cta96",
                [&](mcStream_t st, int sl) { p4_c1_main_s8_t256_p1_splitfast<<<768, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                [&](mcStream_t st, int sl) { p4_merge_s8_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_merge_arm("s8_p1_cta6",
                [&](mcStream_t st, int sl) { p4_c1_main_s8_t256_p1_splitfast<<<768, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                [&](mcStream_t st, int sl) { p4_merge_s8_p1_cta6<<<6, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_merge_arm("s8_p16_cta96",
                [&](mcStream_t st, int sl) { p4_c1_main_s8_t256_p16_splitfast<<<768, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                [&](mcStream_t st, int sl) { p4_merge_s8_p16_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_merge_arm("s8_p16_cta6",
                [&](mcStream_t st, int sl) { p4_c1_main_s8_t256_p16_splitfast<<<768, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                [&](mcStream_t st, int sl) { p4_merge_s8_p16_cta6<<<6, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_merge_arm("s16_p1_cta96",
                [&](mcStream_t st, int sl) { p4_c1_main_s16_t128_p1_splitfast<<<1536, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                [&](mcStream_t st, int sl) { p4_merge_s16_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_merge_arm("s16_p1_cta6",
                [&](mcStream_t st, int sl) { p4_c1_main_s16_t128_p1_splitfast<<<1536, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                [&](mcStream_t st, int sl) { p4_merge_s16_p1_cta6<<<6, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_merge_arm("s16_p16_cta96",
                [&](mcStream_t st, int sl) { p4_c3_main_guard_s16_t128_p16<<<1536, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp, 1, 0, 1.0e37f); },
                [&](mcStream_t st, int sl) { p4_merge_s16_p16_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_merge_arm("s16_p16_cta6",
                [&](mcStream_t st, int sl) { p4_c3_main_guard_s16_t128_p16<<<1536, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp, 1, 0, 1.0e37f); },
                [&](mcStream_t st, int sl) { p4_merge_s16_p16_cta6<<<6, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });

  // 5. Control 5: Warm B (slot=0 always) vs Cold B (rotating ring)
  add_main_and_full("control5_warm_vs_cold_b", "s16_t128_p1_cold_ring",
                    [&](mcStream_t st, int sl) { p4_c1_main_s16_t128_p1_splitfast<<<1536, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                    [&](mcStream_t st, int sl) { p4_merge_s16_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_main_and_full("control5_warm_vs_cold_b", "s16_t128_p1_warm_reused",
                    [&](mcStream_t st, int) { p4_c1_main_s16_t128_p1_splitfast<<<1536, 128, 0, st>>>(d_A[0], d_B0[0], d_C[0], d_tmp); },
                    [&](mcStream_t st, int) { p4_merge_s16_p1_cta96<<<96, 256, 0, st>>>(d_A[0], d_B0[0], d_C[0], d_tmp); });
  add_main_and_full("control5_warm_vs_cold_b", "s8_t256_p16_cold_ring",
                    [&](mcStream_t st, int sl) { p4_c1_main_s8_t256_p16_splitfast<<<768, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                    [&](mcStream_t st, int sl) { p4_merge_s8_p16_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_main_and_full("control5_warm_vs_cold_b", "s8_t256_p16_warm_reused",
                    [&](mcStream_t st, int) { p4_c1_main_s8_t256_p16_splitfast<<<768, 256, 0, st>>>(d_A[0], d_B0[0], d_C[0], d_tmp); },
                    [&](mcStream_t st, int) { p4_merge_s8_p16_cta96<<<96, 256, 0, st>>>(d_A[0], d_B0[0], d_C[0], d_tmp); });
  add_main_and_full("control5_warm_vs_cold_b", "s16_t256_p1_cold_ring",
                    [&](mcStream_t st, int sl) { p4_c6_main_s16_t256_p1<<<1536, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                    [&](mcStream_t st, int sl) { p4_merge_s16_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_main_and_full("control5_warm_vs_cold_b", "s16_t256_p1_warm_reused",
                    [&](mcStream_t st, int) { p4_c6_main_s16_t256_p1<<<1536, 256, 0, st>>>(d_A[0], d_B0[0], d_C[0], d_tmp); },
                    [&](mcStream_t st, int) { p4_merge_s16_p1_cta96<<<96, 256, 0, st>>>(d_A[0], d_B0[0], d_C[0], d_tmp); });
  add_main_and_full("control5_warm_vs_cold_b", "s8_t128_p1_cold_ring",
                    [&](mcStream_t st, int sl) { p4_c6_main_s8_t128_p1<<<768, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
                    [&](mcStream_t st, int sl) { p4_merge_s8_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_main_and_full("control5_warm_vs_cold_b", "s8_t128_p1_warm_reused",
                    [&](mcStream_t st, int) { p4_c6_main_s8_t128_p1<<<768, 128, 0, st>>>(d_A[0], d_B0[0], d_C[0], d_tmp); },
                    [&](mcStream_t st, int) { p4_merge_s8_p1_cta96<<<96, 256, 0, st>>>(d_A[0], d_B0[0], d_C[0], d_tmp); });

  // 6. Control 6: Loop depth / K-span sweep (split_k in {4, 8, 16, 32} x threads in {128, 256}, pitch=1, b_ld=4096)
  auto add_c6_arm = [&](const std::string& arm_id,
                        std::function<void(mcStream_t, int)> main_fn,
                        std::function<void(mcStream_t, int)> merge_fn) {
    add_main_and_full("control6_kspan_loop_depth", arm_id, main_fn, merge_fn);
    auto pre = [main_fn](mcStream_t st) {
      main_fn(st, 0);
      C550_CHECK_MC(mcStreamSynchronize(st));
    };
    specs.push_back({"control6_kspan_loop_depth", arm_id, "merge_batched16", true, pre, merge_fn});
    specs.push_back({"control6_kspan_loop_depth", arm_id, "merge_single", false, pre, merge_fn});
  };
  add_c6_arm("s4_t128_p1",
             [&](mcStream_t st, int sl) { p4_c6_main_s4_t128_p1<<<384, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
             [&](mcStream_t st, int sl) { p4_merge_s4_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_c6_arm("s8_t128_p1",
             [&](mcStream_t st, int sl) { p4_c6_main_s8_t128_p1<<<768, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
             [&](mcStream_t st, int sl) { p4_merge_s8_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_c6_arm("s16_t128_p1",
             [&](mcStream_t st, int sl) { p4_c6_main_s16_t128_p1<<<1536, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
             [&](mcStream_t st, int sl) { p4_merge_s16_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_c6_arm("s32_t128_p1",
             [&](mcStream_t st, int sl) { p4_c6_main_s32_t128_p1<<<3072, 128, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
             [&](mcStream_t st, int sl) { p4_merge_s32_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_c6_arm("s4_t256_p1",
             [&](mcStream_t st, int sl) { p4_c6_main_s4_t256_p1<<<384, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
             [&](mcStream_t st, int sl) { p4_merge_s4_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_c6_arm("s8_t256_p1",
             [&](mcStream_t st, int sl) { p4_c6_main_s8_t256_p1<<<768, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
             [&](mcStream_t st, int sl) { p4_merge_s8_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_c6_arm("s16_t256_p1",
             [&](mcStream_t st, int sl) { p4_c6_main_s16_t256_p1<<<1536, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
             [&](mcStream_t st, int sl) { p4_merge_s16_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });
  add_c6_arm("s32_t256_p1",
             [&](mcStream_t st, int sl) { p4_c6_main_s32_t256_p1<<<3072, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); },
             [&](mcStream_t st, int sl) { p4_merge_s32_p1_cta96<<<96, 256, 0, st>>>(d_A[sl], d_B0[sl], d_C[sl], d_tmp); });

  // --- DVFS burn + 3 randomized blocks ---
  float* d_burn = nullptr;
  C550_CHECK_MC(mcMalloc(&d_burn, sizeof(float) * 416ULL * 256ULL));
  run_dvfs_burn(s0, d_burn, 150.0);

  // results[group][arm_id][metric] -> vector of block sample vectors
  std::map<std::string, std::map<std::string, std::map<std::string, std::vector<std::vector<double>>>>> results;

  for (int blk = 0; blk < blocks; ++blk) {
    run_dvfs_burn(s0, d_burn, 30.0);
    std::vector<size_t> order(specs.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 blk_rng(seed + 4049u * static_cast<uint32_t>(blk + 1));
    std::shuffle(order.begin(), order.end(), blk_rng);

    for (size_t idx : order) {
      const auto& sp = specs[idx];
      sp.pre_hook(s0);
      for (int w = 0; w < warmup; ++w) {
        sp.launch_slot(s0, w % cold_ring);
      }
      C550_CHECK_MC(mcStreamSynchronize(s0));

      std::vector<double> samps;
      samps.reserve(reps);
      if (sp.is_batched) {
        for (int r = 0; r < reps; ++r) {
          C550_CHECK_MC(mcEventRecord(ev0, s0));
          for (int b = 0; b < batch_n; ++b) {
            sp.launch_slot(s0, (r * batch_n + b) % cold_ring);
          }
          C550_CHECK_MC(mcEventRecord(ev1, s0));
          C550_CHECK_MC(mcEventSynchronize(ev1));
          float ms = 0.0f;
          C550_CHECK_MC(mcEventElapsedTime(&ms, ev0, ev1));
          samps.push_back(static_cast<double>(ms) * 1000.0 / static_cast<double>(batch_n));
        }
      } else {
        for (int r = 0; r < reps; ++r) {
          C550_CHECK_MC(mcEventRecord(ev0, s0));
          sp.launch_slot(s0, r % cold_ring);
          C550_CHECK_MC(mcEventRecord(ev1, s0));
          C550_CHECK_MC(mcEventSynchronize(ev1));
          float ms = 0.0f;
          C550_CHECK_MC(mcEventElapsedTime(&ms, ev0, ev1));
          samps.push_back(static_cast<double>(ms) * 1000.0);
        }
      }
      results[sp.group][sp.arm_id][sp.metric].push_back(std::move(samps));
    }
  }

  // Runtime kernel occupancy table for Pilot 4 symbols
  std::vector<RuntimeKernelInfo> rks = {
      query_runtime_kernel_info("p4_c1_main_s16_t128_p1_splitfast", reinterpret_cast<const void*>(p4_c1_main_s16_t128_p1_splitfast), 128),
      query_runtime_kernel_info("p4_c1_main_s16_t128_p1_tilefast", reinterpret_cast<const void*>(p4_c1_main_s16_t128_p1_tilefast), 128),
      query_runtime_kernel_info("p4_c1_main_s8_t256_p1_splitfast", reinterpret_cast<const void*>(p4_c1_main_s8_t256_p1_splitfast), 256),
      query_runtime_kernel_info("p4_c1_main_s8_t256_p1_tilefast", reinterpret_cast<const void*>(p4_c1_main_s8_t256_p1_tilefast), 256),
      query_runtime_kernel_info("p4_c1_main_s8_t256_p16_splitfast", reinterpret_cast<const void*>(p4_c1_main_s8_t256_p16_splitfast), 256),
      query_runtime_kernel_info("p4_c1_main_s8_t256_p16_tilefast", reinterpret_cast<const void*>(p4_c1_main_s8_t256_p16_tilefast), 256),
      query_runtime_kernel_info("p4_c3_main_guard_s16_t128_p1", reinterpret_cast<const void*>(p4_c3_main_guard_s16_t128_p1), 128),
      query_runtime_kernel_info("p4_c3_main_guard_s16_t128_p16", reinterpret_cast<const void*>(p4_c3_main_guard_s16_t128_p16), 128),
      query_runtime_kernel_info("p4_c3_main_guard_s8_t256_p1", reinterpret_cast<const void*>(p4_c3_main_guard_s8_t256_p1), 256),
      query_runtime_kernel_info("p4_c3_main_guard_s8_t256_p16", reinterpret_cast<const void*>(p4_c3_main_guard_s8_t256_p16), 256),
      query_runtime_kernel_info("p4_merge_s4_p1_cta96", reinterpret_cast<const void*>(p4_merge_s4_p1_cta96), 256),
      query_runtime_kernel_info("p4_merge_s8_p1_cta96", reinterpret_cast<const void*>(p4_merge_s8_p1_cta96), 256),
      query_runtime_kernel_info("p4_merge_s8_p1_cta6", reinterpret_cast<const void*>(p4_merge_s8_p1_cta6), 256),
      query_runtime_kernel_info("p4_merge_s8_p16_cta96", reinterpret_cast<const void*>(p4_merge_s8_p16_cta96), 256),
      query_runtime_kernel_info("p4_merge_s8_p16_cta6", reinterpret_cast<const void*>(p4_merge_s8_p16_cta6), 256),
      query_runtime_kernel_info("p4_merge_s16_p1_cta96", reinterpret_cast<const void*>(p4_merge_s16_p1_cta96), 256),
      query_runtime_kernel_info("p4_merge_s16_p1_cta6", reinterpret_cast<const void*>(p4_merge_s16_p1_cta6), 256),
      query_runtime_kernel_info("p4_merge_s16_p16_cta96", reinterpret_cast<const void*>(p4_merge_s16_p16_cta96), 256),
      query_runtime_kernel_info("p4_merge_s16_p16_cta6", reinterpret_cast<const void*>(p4_merge_s16_p16_cta6), 256),
      query_runtime_kernel_info("p4_merge_s32_p1_cta96", reinterpret_cast<const void*>(p4_merge_s32_p1_cta96), 256),
      query_runtime_kernel_info("p4_c6_main_s4_t128_p1", reinterpret_cast<const void*>(p4_c6_main_s4_t128_p1), 128),
      query_runtime_kernel_info("p4_c6_main_s8_t128_p1", reinterpret_cast<const void*>(p4_c6_main_s8_t128_p1), 128),
      query_runtime_kernel_info("p4_c6_main_s16_t128_p1", reinterpret_cast<const void*>(p4_c6_main_s16_t128_p1), 128),
      query_runtime_kernel_info("p4_c6_main_s32_t128_p1", reinterpret_cast<const void*>(p4_c6_main_s32_t128_p1), 128),
      query_runtime_kernel_info("p4_c6_main_s4_t256_p1", reinterpret_cast<const void*>(p4_c6_main_s4_t256_p1), 256),
      query_runtime_kernel_info("p4_c6_main_s8_t256_p1", reinterpret_cast<const void*>(p4_c6_main_s8_t256_p1), 256),
      query_runtime_kernel_info("p4_c6_main_s16_t256_p1", reinterpret_cast<const void*>(p4_c6_main_s16_t256_p1), 256),
      query_runtime_kernel_info("p4_c6_main_s32_t256_p1", reinterpret_cast<const void*>(p4_c6_main_s32_t256_p1), 256),
  };

  FILE* out_fp = stdout;
  if (!json_out.empty()) {
    out_fp = std::fopen(json_out.c_str(), "w");
    if (!out_fp) {
      std::fprintf(stderr, "Failed to open %s for writing\n", json_out.c_str());
      return 5;
    }
  }

  std::fprintf(out_fp, "{\n");
  std::fprintf(out_fp, "  \"pilot\": \"c550_skinny_mechanism_controls\",\n");
  std::fprintf(out_fp, "  \"device\": {\"name\": \"%s\", \"pci_bus_id\": %d, \"multi_processor_count\": %d, \"l2_cache_size_bytes\": %d, \"clock_rate_khz\": %d, \"memory_clock_rate_khz\": %d, \"memory_bus_width_bits\": %d},\n",
               dev.name.c_str(), dev.pci_bus_id, dev.multi_processor_count, dev.l2_cache_size, dev.clock_rate_khz,
               dev.memory_clock_rate_khz, dev.memory_bus_width_bits);
  std::fprintf(out_fp, "  \"config\": {\"warmup\": %d, \"reps_per_block\": %d, \"blocks\": %d, \"cold_ring\": %d, \"batch_n\": %d, \"seed\": %u, \"control3_sink_only_verified\": %s},\n",
               warmup, reps, blocks, cold_ring, batch_n, seed, sink_verified ? "true" : "false");

  std::fprintf(out_fp, "  \"alignment_slot0_mod_65536\": {");
  for (size_t oi = 0; oi < align_offsets_bytes.size(); ++oi) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(d_B_aligned[oi][0]);
    std::fprintf(out_fp, "%s\"%zuB\": %zu", oi ? ", " : "", align_offsets_bytes[oi], static_cast<size_t>(addr % 65536ULL));
  }
  std::fprintf(out_fp, "},\n");

  std::fprintf(out_fp, "  \"accuracy_checks\": {\n");
  size_t ac_i = 0;
  for (const auto& kv : acc_map) {
    std::fprintf(out_fp,
                 "    \"%s\": {\"passed\": %s, \"max_abs_err\": %.8f, \"max_rel_err\": %.8f, \"mean_abs_err\": %.8f, "
                 "\"max_abs_vs_fp64_rn_f16\": %.8f}%s\n",
                 kv.first.c_str(), kv.second.passed ? "true" : "false", kv.second.max_abs_err, kv.second.max_rel_err,
                 kv.second.mean_abs_err, kv.second.max_abs_vs_fp64_rn_f16,
                 (++ac_i < acc_map.size()) ? "," : "");
  }
  std::fprintf(out_fp, "  },\n");

  std::fprintf(out_fp, "  \"runtime_kernels\": [\n");
  for (size_t i = 0; i < rks.size(); ++i) {
    const auto& rk = rks[i];
    std::fprintf(out_fp,
                 "    {\"symbol\": \"%s\", \"block_threads\": %d, \"num_regs\": %d, \"shared_bytes\": %zu, "
                 "\"local_bytes\": %zu, \"max_threads_per_block\": %d, \"active_blocks_per_cu\": %d}%s\n",
                 rk.symbol.c_str(), rk.block_threads, rk.num_regs, rk.shared_bytes, rk.local_bytes,
                 rk.max_threads_per_block, rk.active_blocks_per_cu, (i + 1 < rks.size()) ? "," : "");
  }
  std::fprintf(out_fp, "  ],\n");

  std::fprintf(out_fp, "  \"controls\": {\n");
  size_t gi = 0;
  for (const auto& gkv : results) {
    std::fprintf(out_fp, "    \"%s\": {\n", gkv.first.c_str());
    size_t ai = 0;
    for (const auto& akv : gkv.second) {
      std::fprintf(out_fp, "      \"%s\": {\n", akv.first.c_str());
      size_t mi = 0;
      for (const auto& mkv : akv.second) {
        std::fprintf(out_fp, "        \"%s\": ", mkv.first.c_str());
        print_stat_json(out_fp, summarize_blocks(mkv.second));
        std::fprintf(out_fp, "%s\n", (++mi < akv.second.size()) ? "," : "");
      }
      std::fprintf(out_fp, "      }%s\n", (++ai < gkv.second.size()) ? "," : "");
    }
    std::fprintf(out_fp, "    }%s\n", (++gi < results.size()) ? "," : "");
  }
  std::fprintf(out_fp, "  }\n}\n");

  if (out_fp != stdout) std::fclose(out_fp);

  for (int r = 0; r < cold_ring; ++r) {
    mcFree(d_A[r]);
    mcFree(d_C[r]);
    for (size_t oi = 0; oi < align_offsets_bytes.size(); ++oi) {
      mcFree(d_B_raw[oi][r]);
    }
  }
  mcFree(d_tmp);
  mcFree(d_burn);
  mcEventDestroy(ev0);
  mcEventDestroy(ev1);
  mcStreamDestroy(s0);
  return 0;
}
