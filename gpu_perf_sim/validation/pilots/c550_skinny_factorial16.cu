#include "skinny_kernels_common.cuh"

#include <fstream>
#include <map>

#define DEFINE_P3_MAIN(S, T, P, LD)                                                    \
  extern "C" __global__ __launch_bounds__(T) void p3_main_s##S##_t##T##_p##P##_ld##LD( \
      const __half* __restrict__ arg_t0,                                               \
      const __half* __restrict__ arg_t1,                                               \
      __half* __restrict__ arg_t2,                                                     \
      float* __restrict__ tmp_b0) {                                                    \
    skinny_main_body<S, T, P, LD, false>(arg_t0, arg_t1, arg_t2, tmp_b0);              \
  }

#define DEFINE_P3_MERGE(S, P)                                      \
  extern "C" __global__ __launch_bounds__(256) void p3_merge_s##S##_p##P( \
      const __half* __restrict__ arg_t0,                           \
      const __half* __restrict__ arg_t1,                           \
      __half* __restrict__ arg_t2,                                 \
      float* __restrict__ tmp_b0) {                                \
    skinny_merge_body<S, P, 96>(arg_t0, arg_t1, arg_t2, tmp_b0);   \
  }

DEFINE_P3_MAIN(8, 128, 1, 4096)
DEFINE_P3_MAIN(8, 128, 1, 4160)
DEFINE_P3_MAIN(8, 128, 16, 4096)
DEFINE_P3_MAIN(8, 128, 16, 4160)
DEFINE_P3_MAIN(8, 256, 1, 4096)
DEFINE_P3_MAIN(8, 256, 1, 4160)
DEFINE_P3_MAIN(8, 256, 16, 4096)
DEFINE_P3_MAIN(8, 256, 16, 4160)
DEFINE_P3_MAIN(16, 128, 1, 4096)
DEFINE_P3_MAIN(16, 128, 1, 4160)
DEFINE_P3_MAIN(16, 128, 16, 4096)
DEFINE_P3_MAIN(16, 128, 16, 4160)
DEFINE_P3_MAIN(16, 256, 1, 4096)
DEFINE_P3_MAIN(16, 256, 1, 4160)
DEFINE_P3_MAIN(16, 256, 16, 4096)
DEFINE_P3_MAIN(16, 256, 16, 4160)

DEFINE_P3_MERGE(8, 1)
DEFINE_P3_MERGE(8, 16)
DEFINE_P3_MERGE(16, 1)
DEFINE_P3_MERGE(16, 16)

namespace {

using KernelFn = void (*)(const __half*, const __half*, __half*, float*);

struct FactorialVariant {
  int idx;
  std::string id;
  int split_k;
  int threads;
  int scratch_m_pitch;
  int b_ld;
  std::string main_sym;
  std::string merge_sym;
  KernelFn main_fn;
  KernelFn merge_fn;
  int main_ctas;
  int merge_ctas;
  size_t scratch_bytes;
};

enum class TrialMode : int {
  FULL_BATCHED16 = 0,
  MAIN_BATCHED16 = 1,
  MERGE_BATCHED16 = 2,
  FULL_SINGLE = 3,
  MAIN_SINGLE = 4,
  MERGE_SINGLE = 5
};

static void launch_kernel(KernelFn fn, int ctas, int threads, mcStream_t s,
                          const __half* A, const __half* B, __half* C, float* tmp) {
  fn<<<dim3(static_cast<unsigned int>(ctas), 1, 1), dim3(static_cast<unsigned int>(threads), 1, 1), 0, s>>>(A, B, C, tmp);
}

static void print_vec_json(FILE* fp, const std::vector<double>& v) {
  std::fprintf(fp, "[");
  for (size_t i = 0; i < v.size(); ++i) {
    std::fprintf(fp, "%s%.4f", i ? ", " : "", v[i]);
  }
  std::fprintf(fp, "]");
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
  const size_t bytes_B_4096 = 6144ULL * 4096ULL * sizeof(__half);
  const size_t bytes_B_4160 = 6144ULL * 4160ULL * sizeof(__half);
  const size_t bytes_C = 6144ULL * sizeof(__half);
  const size_t max_scratch_bytes = 16ULL * 16ULL * 6144ULL * sizeof(float);

  std::vector<__half*> d_A(cold_ring, nullptr);
  std::vector<__half*> d_B_4096(cold_ring, nullptr);
  std::vector<__half*> d_B_4160(cold_ring, nullptr);
  std::vector<__half*> d_C(cold_ring, nullptr);
  for (int r = 0; r < cold_ring; ++r) {
    C550_CHECK_MC(mcMalloc(&d_A[r], bytes_A));
    C550_CHECK_MC(mcMemcpy(d_A[r], host_A.data(), bytes_A, mcMemcpyHostToDevice));
    C550_CHECK_MC(mcMalloc(&d_B_4096[r], bytes_B_4096));
    C550_CHECK_MC(mcMemcpy(d_B_4096[r], host_B_4096.data(), bytes_B_4096, mcMemcpyHostToDevice));
    C550_CHECK_MC(mcMalloc(&d_B_4160[r], bytes_B_4160));
    C550_CHECK_MC(mcMemcpy(d_B_4160[r], host_B_4160.data(), bytes_B_4160, mcMemcpyHostToDevice));
    C550_CHECK_MC(mcMalloc(&d_C[r], bytes_C));
    C550_CHECK_MC(mcMemset(d_C[r], 0, bytes_C));
  }

  float* d_tmp = nullptr;
  C550_CHECK_MC(mcMalloc(&d_tmp, max_scratch_bytes));

#define MAKE_VAR(IDX, S, T, P, LD)                                                                    \
  FactorialVariant {                                                                                  \
    IDX, "s" #S "_t" #T "_p" #P "_ld" #LD, S, T, P, LD, "p3_main_s" #S "_t" #T "_p" #P "_ld" #LD,     \
        "p3_merge_s" #S "_p" #P, p3_main_s##S##_t##T##_p##P##_ld##LD, p3_merge_s##S##_p##P, 96 * (S), \
        96, static_cast<size_t>(S) * static_cast<size_t>(P) * 6144ULL * sizeof(float)                 \
  }

  std::vector<FactorialVariant> variants = {
      MAKE_VAR(0, 8, 128, 1, 4096),   MAKE_VAR(1, 8, 128, 1, 4160),   MAKE_VAR(2, 8, 128, 16, 4096),
      MAKE_VAR(3, 8, 128, 16, 4160),  MAKE_VAR(4, 8, 256, 1, 4096),   MAKE_VAR(5, 8, 256, 1, 4160),
      MAKE_VAR(6, 8, 256, 16, 4096),  MAKE_VAR(7, 8, 256, 16, 4160),  MAKE_VAR(8, 16, 128, 1, 4096),
      MAKE_VAR(9, 16, 128, 1, 4160),  MAKE_VAR(10, 16, 128, 16, 4096), MAKE_VAR(11, 16, 128, 16, 4160),
      MAKE_VAR(12, 16, 256, 1, 4096), MAKE_VAR(13, 16, 256, 1, 4160), MAKE_VAR(14, 16, 256, 16, 4096),
      MAKE_VAR(15, 16, 256, 16, 4160),
  };

  // 1. Numerical correctness check on ALL 16 variants (with poison scratch + canary B_4160 padding)
  std::vector<AccuracyMetrics> acc(variants.size());
  std::vector<float> poison(max_scratch_bytes / sizeof(float), -999.0f);
  for (size_t vi = 0; vi < variants.size(); ++vi) {
    const auto& v = variants[vi];
    const auto& d_B = (v.b_ld == 4096) ? d_B_4096 : d_B_4160;
    C550_CHECK_MC(mcMemcpy(d_tmp, poison.data(), v.scratch_bytes, mcMemcpyHostToDevice));
    C550_CHECK_MC(mcMemset(d_C[0], 0, bytes_C));
    launch_kernel(v.main_fn, v.main_ctas, v.threads, s0, d_A[0], d_B[0], d_C[0], d_tmp);
    launch_kernel(v.merge_fn, v.merge_ctas, 256, s0, d_A[0], d_B[0], d_C[0], d_tmp);
    C550_CHECK_MC(mcDeviceSynchronize());
    acc[vi] = verify_output_fp64(d_C[0], ref_C_fp64);
    if (!acc[vi].passed) {
      std::fprintf(stderr, "Numerical check FAILED on variant %s: max_abs=%.6f max_rel=%.6f\n",
                   v.id.c_str(), acc[vi].max_abs_err, acc[vi].max_rel_err);
      return 4;
    }
  }
  C550_CHECK_MC(mcMemset(d_tmp, 0, max_scratch_bytes));

  // 2. Runtime kernel attributes & occupancy
  std::vector<RuntimeKernelInfo> main_rk(variants.size());
  std::vector<RuntimeKernelInfo> merge_rk(variants.size());
  for (size_t vi = 0; vi < variants.size(); ++vi) {
    const auto& v = variants[vi];
    main_rk[vi] = query_runtime_kernel_info(v.main_sym.c_str(), reinterpret_cast<const void*>(v.main_fn), v.threads);
    merge_rk[vi] = query_runtime_kernel_info(v.merge_sym.c_str(), reinterpret_cast<const void*>(v.merge_fn), 256);
  }

  // 3. DVFS burn + 3 randomized replicated blocks
  float* d_burn = nullptr;
  C550_CHECK_MC(mcMalloc(&d_burn, sizeof(float) * 416ULL * 256ULL));
  run_dvfs_burn(s0, d_burn, 150.0);

  struct Trial {
    int var_idx;
    TrialMode mode;
    std::string key;
  };

  std::vector<std::map<std::string, std::vector<std::vector<double>>>> block_samples(variants.size());
  std::vector<std::vector<std::string>> block_orders(blocks);

  for (int blk = 0; blk < blocks; ++blk) {
    run_dvfs_burn(s0, d_burn, 30.0);
    std::vector<Trial> trials;
    trials.reserve(variants.size() * 6);
    for (size_t vi = 0; vi < variants.size(); ++vi) {
      trials.push_back({static_cast<int>(vi), TrialMode::FULL_BATCHED16, "full_batched16"});
      trials.push_back({static_cast<int>(vi), TrialMode::MAIN_BATCHED16, "main_batched16"});
      trials.push_back({static_cast<int>(vi), TrialMode::MERGE_BATCHED16, "merge_batched16"});
      trials.push_back({static_cast<int>(vi), TrialMode::FULL_SINGLE, "full_single"});
      trials.push_back({static_cast<int>(vi), TrialMode::MAIN_SINGLE, "main_single"});
      trials.push_back({static_cast<int>(vi), TrialMode::MERGE_SINGLE, "merge_single"});
    }
    std::mt19937 blk_rng(seed + 2027u * static_cast<uint32_t>(blk + 1));
    std::shuffle(trials.begin(), trials.end(), blk_rng);

    for (const auto& tr : trials) {
      const auto& v = variants[tr.var_idx];
      const auto& d_B = (v.b_ld == 4096) ? d_B_4096 : d_B_4160;
      block_orders[blk].push_back(v.id + ":" + tr.key);

      if (tr.mode == TrialMode::MERGE_BATCHED16 || tr.mode == TrialMode::MERGE_SINGLE) {
        launch_kernel(v.main_fn, v.main_ctas, v.threads, s0, d_A[0], d_B[0], d_C[0], d_tmp);
        C550_CHECK_MC(mcStreamSynchronize(s0));
      }

      // Warmup
      for (int w = 0; w < warmup; ++w) {
        int slot = w % cold_ring;
        if (tr.mode == TrialMode::FULL_BATCHED16 || tr.mode == TrialMode::FULL_SINGLE) {
          launch_kernel(v.main_fn, v.main_ctas, v.threads, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp);
          launch_kernel(v.merge_fn, v.merge_ctas, 256, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp);
        } else if (tr.mode == TrialMode::MAIN_BATCHED16 || tr.mode == TrialMode::MAIN_SINGLE) {
          launch_kernel(v.main_fn, v.main_ctas, v.threads, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp);
        } else {
          launch_kernel(v.merge_fn, v.merge_ctas, 256, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp);
        }
      }
      C550_CHECK_MC(mcStreamSynchronize(s0));

      std::vector<double> samps;
      samps.reserve(reps);
      if (tr.mode == TrialMode::FULL_BATCHED16 || tr.mode == TrialMode::MAIN_BATCHED16 ||
          tr.mode == TrialMode::MERGE_BATCHED16) {
        for (int r = 0; r < reps; ++r) {
          C550_CHECK_MC(mcEventRecord(ev0, s0));
          for (int b = 0; b < batch_n; ++b) {
            int slot = (r * batch_n + b) % cold_ring;
            if (tr.mode == TrialMode::FULL_BATCHED16) {
              launch_kernel(v.main_fn, v.main_ctas, v.threads, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp);
              launch_kernel(v.merge_fn, v.merge_ctas, 256, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp);
            } else if (tr.mode == TrialMode::MAIN_BATCHED16) {
              launch_kernel(v.main_fn, v.main_ctas, v.threads, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp);
            } else {
              launch_kernel(v.merge_fn, v.merge_ctas, 256, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp);
            }
          }
          C550_CHECK_MC(mcEventRecord(ev1, s0));
          C550_CHECK_MC(mcEventSynchronize(ev1));
          float ms = 0.0f;
          C550_CHECK_MC(mcEventElapsedTime(&ms, ev0, ev1));
          samps.push_back(static_cast<double>(ms) * 1000.0 / static_cast<double>(batch_n));
        }
      } else {
        for (int r = 0; r < reps; ++r) {
          int slot = r % cold_ring;
          C550_CHECK_MC(mcEventRecord(ev0, s0));
          if (tr.mode == TrialMode::FULL_SINGLE) {
            launch_kernel(v.main_fn, v.main_ctas, v.threads, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp);
            launch_kernel(v.merge_fn, v.merge_ctas, 256, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp);
          } else if (tr.mode == TrialMode::MAIN_SINGLE) {
            launch_kernel(v.main_fn, v.main_ctas, v.threads, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp);
          } else {
            launch_kernel(v.merge_fn, v.merge_ctas, 256, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp);
          }
          C550_CHECK_MC(mcEventRecord(ev1, s0));
          C550_CHECK_MC(mcEventSynchronize(ev1));
          float ms = 0.0f;
          C550_CHECK_MC(mcEventElapsedTime(&ms, ev0, ev1));
          samps.push_back(static_cast<double>(ms) * 1000.0);
        }
      }
      block_samples[tr.var_idx][tr.key].push_back(std::move(samps));
    }
  }

  FILE* out_fp = stdout;
  if (!json_out.empty()) {
    out_fp = std::fopen(json_out.c_str(), "w");
    if (!out_fp) {
      std::fprintf(stderr, "Failed to open %s for writing\n", json_out.c_str());
      return 5;
    }
  }

  const std::vector<std::string> metric_keys = {
      "full_batched16", "main_batched16", "merge_batched16",
      "full_single",    "main_single",    "merge_single",
  };

  std::fprintf(out_fp, "{\n");
  std::fprintf(out_fp, "  \"pilot\": \"c550_skinny_factorial16\",\n");
  std::fprintf(out_fp, "  \"device\": {\"name\": \"%s\", \"pci_bus_id\": %d, \"multi_processor_count\": %d, \"l2_cache_size_bytes\": %d, \"clock_rate_khz\": %d, \"memory_clock_rate_khz\": %d, \"memory_bus_width_bits\": %d},\n",
               dev.name.c_str(), dev.pci_bus_id, dev.multi_processor_count, dev.l2_cache_size, dev.clock_rate_khz,
               dev.memory_clock_rate_khz, dev.memory_bus_width_bits);
  std::fprintf(out_fp, "  \"config\": {\"warmup\": %d, \"reps_per_block\": %d, \"blocks\": %d, \"cold_ring\": %d, \"batch_n\": %d, \"seed\": %u},\n",
               warmup, reps, blocks, cold_ring, batch_n, seed);
  std::fprintf(out_fp, "  \"variants\": [\n");
  for (size_t vi = 0; vi < variants.size(); ++vi) {
    const auto& v = variants[vi];
    int k_span = 4096 / v.split_k;
    int k_step = (v.threads / 64) * 64;
    int k_loop_iters = (k_span + k_step - 1) / k_step;
    std::fprintf(out_fp, "    {\n");
    std::fprintf(out_fp,
                 "      \"id\": \"%s\", \"split_k\": %d, \"threads_per_cta\": %d, \"scratch_m_pitch\": %d, "
                 "\"b_ld\": %d, \"main_ctas\": %d, \"merge_ctas\": %d, \"k_span\": %d, \"k_loop_iters\": %d, "
                 "\"scratch_bytes\": %zu,\n",
                 v.id.c_str(), v.split_k, v.threads, v.scratch_m_pitch, v.b_ld, v.main_ctas, v.merge_ctas, k_span,
                 k_loop_iters, v.scratch_bytes);
    std::fprintf(out_fp, "      \"main_symbol\": \"%s\", \"merge_symbol\": \"%s\",\n",
                 v.main_sym.c_str(), v.merge_sym.c_str());
    std::fprintf(out_fp,
                 "      \"accuracy\": {\"passed\": %s, \"max_abs_err\": %.8f, \"max_rel_err\": %.8f, "
                 "\"mean_abs_err\": %.8f, \"max_abs_vs_fp64_rn_f16\": %.8f},\n",
                 acc[vi].passed ? "true" : "false", acc[vi].max_abs_err, acc[vi].max_rel_err, acc[vi].mean_abs_err,
                 acc[vi].max_abs_vs_fp64_rn_f16);
    std::fprintf(out_fp,
                 "      \"runtime_main\": {\"num_regs\": %d, \"shared_bytes\": %zu, \"local_bytes\": %zu, "
                 "\"active_blocks_per_cu\": %d},\n",
                 main_rk[vi].num_regs, main_rk[vi].shared_bytes, main_rk[vi].local_bytes,
                 main_rk[vi].active_blocks_per_cu);
    std::fprintf(out_fp,
                 "      \"runtime_merge\": {\"num_regs\": %d, \"shared_bytes\": %zu, \"local_bytes\": %zu, "
                 "\"active_blocks_per_cu\": %d},\n",
                 merge_rk[vi].num_regs, merge_rk[vi].shared_bytes, merge_rk[vi].local_bytes,
                 merge_rk[vi].active_blocks_per_cu);
    std::fprintf(out_fp, "      \"timings_us\": {\n");
    std::map<std::string, double> pmed;
    for (size_t mk = 0; mk < metric_keys.size(); ++mk) {
      const std::string& key = metric_keys[mk];
      const auto& bvecs = block_samples[vi][key];
      std::vector<double> bmeds;
      std::vector<double> pooled;
      for (const auto& sv : bvecs) {
        bmeds.push_back(c550_percentile(sv, 50.0));
        pooled.insert(pooled.end(), sv.begin(), sv.end());
      }
      double pm = c550_percentile(pooled, 50.0);
      double piqr = c550_percentile(pooled, 75.0) - c550_percentile(pooled, 25.0);
      double bm = c550_mean(bmeds);
      pmed[key] = pm;
      std::fprintf(out_fp,
                   "        \"%s\": {\"pooled_median_us\": %.4f, \"pooled_iqr_us\": %.4f, "
                   "\"block_median_mean_us\": %.4f, \"block_medians_us\": ",
                   key.c_str(), pm, piqr, bm);
      print_vec_json(out_fp, bmeds);
      std::fprintf(out_fp, "}%s\n", (mk + 1 < metric_keys.size()) ? "," : "");
    }
    std::fprintf(out_fp, "      },\n");
    std::fprintf(out_fp, "      \"t_boundary_batched16_us\": %.4f\n",
                 pmed["full_batched16"] - (pmed["main_batched16"] + pmed["merge_batched16"]));
    std::fprintf(out_fp, "    }%s\n", (vi + 1 < variants.size()) ? "," : "");
  }
  std::fprintf(out_fp, "  ]\n}\n");

  if (out_fp != stdout) std::fclose(out_fp);

  for (int r = 0; r < cold_ring; ++r) {
    mcFree(d_A[r]);
    mcFree(d_B_4096[r]);
    mcFree(d_B_4160[r]);
    mcFree(d_C[r]);
  }
  mcFree(d_tmp);
  mcFree(d_burn);
  mcEventDestroy(ev0);
  mcEventDestroy(ev1);
  mcStreamDestroy(s0);
  return 0;
}
