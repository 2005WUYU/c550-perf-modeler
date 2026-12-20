#include "skinny_kernels_common.cuh"

#include <fstream>
#include <map>

// Verbatim cand0: w3_gemm_fp16_1x6144x4096__cand0_k0_64.cu (split_k=16, threads=128, scratch_m_pitch=1, b_ld=4096)
extern "C" __global__ __launch_bounds__(128) void p2_cand0_main(
    const __half* __restrict__ arg_t0,
    const __half* __restrict__ arg_t1,
    __half* __restrict__ arg_t2,
    float* __restrict__ tmp_b0) {
  (void)arg_t2;
  __shared__ float _smem_red[128];
  const int _lane = threadIdx.x & 63;
  const int _wave = threadIdx.x >> 6;
  const int _k_lane = _lane % 8;
  const int _n_lane = _lane / 8;
  const int64_t _total_tasks = 1536LL;
  for (int64_t _task = blockIdx.x; _task < _total_tasks; _task += 1536LL) {
    const int64_t _sk_idx = _task % 16LL;
    const int64_t _tile_id = _task / 16LL;
    const int64_t _k_start = _sk_idx * 256LL;
    const int64_t _k_end = (_k_start + 256LL < 4096LL) ? (_k_start + 256LL) : 4096LL;
    const int64_t _tn = _tile_id % 96LL;
    const int64_t _bm_idx = _tile_id / 96LL;
    const int64_t _tm = _bm_idx % 1LL;
    const int64_t _b_idx = _bm_idx / 1LL;
    const int64_t _m_base = _tm * 1LL;
    const int64_t _n_base = _tn * 64LL;
    for (int _mc = 0; _mc < 1; ++_mc) {
      const int64_t _m_off = _m_base + _mc * 1LL;
      float _acc[1][8];
      #pragma unroll
      for (int _mi = 0; _mi < 1; ++_mi)
        for (int _ci = 0; _ci < 8; ++_ci)
          _acc[_mi][_ci] = static_cast<float>(0);
      const int64_t _k_span = _k_end - _k_start;
      const int64_t _k_vec_end = _k_start + (_k_span / 8LL) * 8LL;
      const int64_t _k_step = 128LL;
      for (int64_t _kb_u = _k_start; _kb_u < _k_vec_end; _kb_u += _k_step * 1LL) {
        const int64_t _kv_base = _kb_u + (_wave * 8 + _k_lane) * 8LL;
        float _a_pf[1][1][8];
        float _b_pf[1][8][8];
        #pragma unroll
        for (int _pf = 0; _pf < 1; ++_pf) {
          const int64_t _kv = _kv_base + _pf * _k_step;
          const bool _kv_ok = (_kv + 8LL <= _k_vec_end);
          #pragma unroll
          for (int _mi = 0; _mi < 1; ++_mi) {
            const int64_t _m_cur = _m_off + _mi;
            if (_kv_ok && _m_cur < 1LL) {
              const uint4 _ldv__a_pf__pf___mi_ = *reinterpret_cast<const uint4*>(&arg_t0[0LL + _m_cur * 4096LL + _kv]);
              const __half* _hp__a_pf__pf___mi_ = reinterpret_cast<const __half*>(&_ldv__a_pf__pf___mi_);
              #pragma unroll
              for (int _vi = 0; _vi < 8; ++_vi) {
                _a_pf[_pf][_mi][_vi] = __half2float(_hp__a_pf__pf___mi_[_vi]);
              }
            } else {
              #pragma unroll
              for (int _dk = 0; _dk < 8; ++_dk) {
                _a_pf[_pf][_mi][_dk] = 0.0f;
              }
            }
          }
          #pragma unroll
          for (int _ci = 0; _ci < 8; ++_ci) {
            const int64_t _n_loc = _n_lane + _ci * 8LL;
            const int64_t _n_cur = _n_base + _n_loc;
            if (_kv_ok && _n_loc < 64LL && _n_cur < 6144LL) {
              const uint4 _ldv__b_pf__pf___ci_ = *reinterpret_cast<const uint4*>(&arg_t1[0LL + _n_cur * 4096LL + _kv]);
              const __half* _hp__b_pf__pf___ci_ = reinterpret_cast<const __half*>(&_ldv__b_pf__pf___ci_);
              #pragma unroll
              for (int _vi = 0; _vi < 8; ++_vi) {
                _b_pf[_pf][_ci][_vi] = __half2float(_hp__b_pf__pf___ci_[_vi]);
              }
            } else {
              #pragma unroll
              for (int _dk = 0; _dk < 8; ++_dk) {
                _b_pf[_pf][_ci][_dk] = 0.0f;
              }
            }
          }
        }
        #pragma unroll
        for (int _pf = 0; _pf < 1; ++_pf) {
          #pragma unroll
          for (int _dk = 0; _dk < 8; ++_dk) {
            #pragma unroll
            for (int _ci = 0; _ci < 8; ++_ci) {
              const float _bv = _b_pf[_pf][_ci][_dk];
              #pragma unroll
              for (int _mi = 0; _mi < 1; ++_mi) {
                _acc[_mi][_ci] = fmaf(_a_pf[_pf][_mi][_dk], _bv, _acc[_mi][_ci]);
              }
            }
          }
        }
      }
      for (int64_t _k_tl = _k_vec_end + _wave * 8 + _k_lane; _k_tl < _k_end; _k_tl += 16LL) {
        const int64_t _ax2 = _k_tl;
        float _a_tl[1];
        #pragma unroll
        for (int _mi = 0; _mi < 1; ++_mi) {
          const int64_t _m_cur = _m_off + _mi;
          const int64_t _ax0 = _m_cur;
          _a_tl[_mi] = (_m_cur < 1LL)
                           ? (__half2float(arg_t0[((static_cast<int64_t>(_ax0) * 4096LL) + static_cast<int64_t>(_ax2))]))
                           : 0.0f;
        }
        #pragma unroll
        for (int _ci = 0; _ci < 8; ++_ci) {
          const int64_t _n_loc = _n_lane + _ci * 8LL;
          const int64_t _n_cur = _n_base + _n_loc;
          const int64_t _ax1 = _n_cur;
          const float _bv = (_n_loc < 64LL && _n_cur < 6144LL)
                                ? (__half2float(arg_t1[((static_cast<int64_t>(_ax1) * 4096LL) + static_cast<int64_t>(_ax2))]))
                                : 0.0f;
          #pragma unroll
          for (int _mi = 0; _mi < 1; ++_mi)
            _acc[_mi][_ci] = fmaf(_a_tl[_mi], _bv, _acc[_mi][_ci]);
        }
      }
      #pragma unroll
      for (int _off = 4; _off >= 1; _off >>= 1) {
        #pragma unroll
        for (int _mi = 0; _mi < 1; ++_mi) {
          #pragma unroll
          for (int _ci = 0; _ci < 8; ++_ci) {
            _acc[_mi][_ci] += c550_wave_shfl_xor_f32(_acc[_mi][_ci], _off);
          }
        }
      }
      if (_k_lane == 0) {
        #pragma unroll
        for (int _mi = 0; _mi < 1; ++_mi) {
          #pragma unroll
          for (int _ci = 0; _ci < 8; ++_ci) {
            const int64_t _n_loc = _n_lane + _ci * 8;
            if (_n_loc < 64) _smem_red[(_wave * 1 + _mi) * 64 + _n_loc] = _acc[_mi][_ci];
          }
        }
      }
      __syncthreads();
      for (int _oidx = threadIdx.x; _oidx < 64; _oidx += 128) {
        const int _mi = _oidx / 64;
        const int _n_loc = _oidx % 64;
        const int64_t _m_cur = _m_off + _mi;
        const int64_t _n_cur = _n_base + _n_loc;
        if (_m_cur < 1LL && _n_cur < 6144LL) {
          float _sum = static_cast<float>(0);
          #pragma unroll
          for (int _w = 0; _w < 2; ++_w) _sum += _smem_red[(_w * 1 + _mi) * 64 + _n_loc];
          tmp_b0[(((_b_idx * 16LL + _sk_idx) * 1LL + _m_cur) * 6144LL + _n_cur)] = _sum;
        }
      }
      __syncthreads();
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void p2_cand0_merge(
    const __half* __restrict__ arg_t0,
    const __half* __restrict__ arg_t1,
    __half* __restrict__ arg_t2,
    float* __restrict__ tmp_b0) {
  (void)arg_t0;
  (void)arg_t1;
  const int64_t _total_v = 1536LL;
  for (int64_t _vi = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; _vi < _total_v; _vi += 24576LL) {
    const int64_t _n_cur = (_vi % 1536LL) * 4LL;
    const int64_t _m_cur = _vi / 1536LL;
    float _acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int _sk = 0; _sk < 16; ++_sk) {
      const uint4 _u = *reinterpret_cast<const uint4*>(&tmp_b0[(_sk * 1LL + _m_cur) * 6144LL + _n_cur]);
      const float* _fp = reinterpret_cast<const float*>(&_u);
      _acc[0] += _fp[0];
      _acc[1] += _fp[1];
      _acc[2] += _fp[2];
      _acc[3] += _fp[3];
    }
    float _out_f[4];
    #pragma unroll
    for (int _r = 0; _r < 4; ++_r) {
      _out_f[_r] = (__half2float(__float2half_rn(static_cast<float>(_acc[_r]))));
    }
    uint2 _stv__out_f;
    __half* _sp__out_f = reinterpret_cast<__half*>(&_stv__out_f);
    #pragma unroll
    for (int _vi2 = 0; _vi2 < 4; ++_vi2) {
      _sp__out_f[_vi2] = __float2half_rn(_out_f[_vi2]);
    }
    *reinterpret_cast<uint2*>(&arg_t2[((static_cast<int64_t>(_m_cur) * 6144LL) + static_cast<int64_t>(_n_cur))]) =
        _stv__out_f;
  }
}

// Verbatim cand2: w3_gemm_fp16_1x6144x4096__cand2_k0_349.cu (split_k=8, threads=256, scratch_m_pitch=16, b_ld=4096)
extern "C" __global__ __launch_bounds__(256) void p2_cand2_main(
    const __half* __restrict__ arg_t0,
    const __half* __restrict__ arg_t1,
    __half* __restrict__ arg_t2,
    float* __restrict__ tmp_b0) {
  (void)arg_t2;
  __shared__ float _smem_red[256];
  const int _lane = threadIdx.x & 63;
  const int _wave = threadIdx.x >> 6;
  const int _k_lane = _lane % 8;
  const int _n_lane = _lane / 8;
  const int64_t _total_tasks = 768LL;
  for (int64_t _task = blockIdx.x; _task < _total_tasks; _task += 768LL) {
    const int64_t _sk_idx = _task % 8LL;
    const int64_t _tile_id = _task / 8LL;
    const int64_t _k_start = _sk_idx * 512LL;
    const int64_t _k_end = (_k_start + 512LL < 4096LL) ? (_k_start + 512LL) : 4096LL;
    const int64_t _tn = _tile_id % 96LL;
    const int64_t _bm_idx = _tile_id / 96LL;
    const int64_t _tm = _bm_idx % 1LL;
    const int64_t _b_idx = _bm_idx / 1LL;
    const int64_t _m_base = _tm * 16LL;
    const int64_t _n_base = _tn * 64LL;
    for (int _mc = 0; _mc < 1; ++_mc) {
      const int64_t _m_off = _m_base + _mc * 1LL;
      float _acc[1][8];
      #pragma unroll
      for (int _mi = 0; _mi < 1; ++_mi)
        for (int _ci = 0; _ci < 8; ++_ci)
          _acc[_mi][_ci] = static_cast<float>(0);
      const int64_t _k_span = _k_end - _k_start;
      const int64_t _k_vec_end = _k_start + (_k_span / 8LL) * 8LL;
      const int64_t _k_step = 256LL;
      for (int64_t _kb_u = _k_start; _kb_u < _k_vec_end; _kb_u += _k_step * 1LL) {
        const int64_t _kv_base = _kb_u + (_wave * 8 + _k_lane) * 8LL;
        float _a_pf[1][1][8];
        float _b_pf[1][8][8];
        #pragma unroll
        for (int _pf = 0; _pf < 1; ++_pf) {
          const int64_t _kv = _kv_base + _pf * _k_step;
          const bool _kv_ok = (_kv + 8LL <= _k_vec_end);
          #pragma unroll
          for (int _mi = 0; _mi < 1; ++_mi) {
            const int64_t _m_cur = _m_off + _mi;
            if (_kv_ok && _m_cur < 1LL) {
              const uint4 _ldv__a_pf__pf___mi_ = *reinterpret_cast<const uint4*>(&arg_t0[0LL + _m_cur * 4096LL + _kv]);
              const __half* _hp__a_pf__pf___mi_ = reinterpret_cast<const __half*>(&_ldv__a_pf__pf___mi_);
              #pragma unroll
              for (int _vi = 0; _vi < 8; ++_vi) {
                _a_pf[_pf][_mi][_vi] = __half2float(_hp__a_pf__pf___mi_[_vi]);
              }
            } else {
              #pragma unroll
              for (int _dk = 0; _dk < 8; ++_dk) {
                _a_pf[_pf][_mi][_dk] = 0.0f;
              }
            }
          }
          #pragma unroll
          for (int _ci = 0; _ci < 8; ++_ci) {
            const int64_t _n_loc = _n_lane + _ci * 8LL;
            const int64_t _n_cur = _n_base + _n_loc;
            if (_kv_ok && _n_loc < 64LL && _n_cur < 6144LL) {
              const uint4 _ldv__b_pf__pf___ci_ = *reinterpret_cast<const uint4*>(&arg_t1[0LL + _n_cur * 4096LL + _kv]);
              const __half* _hp__b_pf__pf___ci_ = reinterpret_cast<const __half*>(&_ldv__b_pf__pf___ci_);
              #pragma unroll
              for (int _vi = 0; _vi < 8; ++_vi) {
                _b_pf[_pf][_ci][_vi] = __half2float(_hp__b_pf__pf___ci_[_vi]);
              }
            } else {
              #pragma unroll
              for (int _dk = 0; _dk < 8; ++_dk) {
                _b_pf[_pf][_ci][_dk] = 0.0f;
              }
            }
          }
        }
        #pragma unroll
        for (int _pf = 0; _pf < 1; ++_pf) {
          #pragma unroll
          for (int _dk = 0; _dk < 8; ++_dk) {
            #pragma unroll
            for (int _ci = 0; _ci < 8; ++_ci) {
              const float _bv = _b_pf[_pf][_ci][_dk];
              #pragma unroll
              for (int _mi = 0; _mi < 1; ++_mi) {
                _acc[_mi][_ci] = fmaf(_a_pf[_pf][_mi][_dk], _bv, _acc[_mi][_ci]);
              }
            }
          }
        }
      }
      for (int64_t _k_tl = _k_vec_end + _wave * 8 + _k_lane; _k_tl < _k_end; _k_tl += 32LL) {
        const int64_t _ax2 = _k_tl;
        float _a_tl[1];
        #pragma unroll
        for (int _mi = 0; _mi < 1; ++_mi) {
          const int64_t _m_cur = _m_off + _mi;
          const int64_t _ax0 = _m_cur;
          _a_tl[_mi] = (_m_cur < 1LL)
                           ? (__half2float(arg_t0[((static_cast<int64_t>(_ax0) * 4096LL) + static_cast<int64_t>(_ax2))]))
                           : 0.0f;
        }
        #pragma unroll
        for (int _ci = 0; _ci < 8; ++_ci) {
          const int64_t _n_loc = _n_lane + _ci * 8LL;
          const int64_t _n_cur = _n_base + _n_loc;
          const int64_t _ax1 = _n_cur;
          const float _bv = (_n_loc < 64LL && _n_cur < 6144LL)
                                ? (__half2float(arg_t1[((static_cast<int64_t>(_ax1) * 4096LL) + static_cast<int64_t>(_ax2))]))
                                : 0.0f;
          #pragma unroll
          for (int _mi = 0; _mi < 1; ++_mi)
            _acc[_mi][_ci] = fmaf(_a_tl[_mi], _bv, _acc[_mi][_ci]);
        }
      }
      #pragma unroll
      for (int _off = 4; _off >= 1; _off >>= 1) {
        #pragma unroll
        for (int _mi = 0; _mi < 1; ++_mi) {
          #pragma unroll
          for (int _ci = 0; _ci < 8; ++_ci) {
            _acc[_mi][_ci] += c550_wave_shfl_xor_f32(_acc[_mi][_ci], _off);
          }
        }
      }
      if (_k_lane == 0) {
        #pragma unroll
        for (int _mi = 0; _mi < 1; ++_mi) {
          #pragma unroll
          for (int _ci = 0; _ci < 8; ++_ci) {
            const int64_t _n_loc = _n_lane + _ci * 8;
            if (_n_loc < 64) _smem_red[(_wave * 1 + _mi) * 64 + _n_loc] = _acc[_mi][_ci];
          }
        }
      }
      __syncthreads();
      for (int _oidx = threadIdx.x; _oidx < 64; _oidx += 256) {
        const int _mi = _oidx / 64;
        const int _n_loc = _oidx % 64;
        const int64_t _m_cur = _m_off + _mi;
        const int64_t _n_cur = _n_base + _n_loc;
        if (_m_cur < 1LL && _n_cur < 6144LL) {
          float _sum = static_cast<float>(0);
          #pragma unroll
          for (int _w = 0; _w < 4; ++_w) _sum += _smem_red[(_w * 1 + _mi) * 64 + _n_loc];
          tmp_b0[(((_b_idx * 8LL + _sk_idx) * 16LL + _m_cur) * 6144LL + _n_cur)] = _sum;
        }
      }
      __syncthreads();
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void p2_cand2_merge(
    const __half* __restrict__ arg_t0,
    const __half* __restrict__ arg_t1,
    __half* __restrict__ arg_t2,
    float* __restrict__ tmp_b0) {
  (void)arg_t0;
  (void)arg_t1;
  const int64_t _total_v = 1536LL;
  for (int64_t _vi = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; _vi < _total_v; _vi += 24576LL) {
    const int64_t _n_cur = (_vi % 1536LL) * 4LL;
    const int64_t _m_cur = _vi / 1536LL;
    float _acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int _sk = 0; _sk < 8; ++_sk) {
      const uint4 _u = *reinterpret_cast<const uint4*>(&tmp_b0[(_sk * 16LL + _m_cur) * 6144LL + _n_cur]);
      const float* _fp = reinterpret_cast<const float*>(&_u);
      _acc[0] += _fp[0];
      _acc[1] += _fp[1];
      _acc[2] += _fp[2];
      _acc[3] += _fp[3];
    }
    float _out_f[4];
    #pragma unroll
    for (int _r = 0; _r < 4; ++_r) {
      _out_f[_r] = (__half2float(__float2half_rn(static_cast<float>(_acc[_r]))));
    }
    uint2 _stv__out_f;
    __half* _sp__out_f = reinterpret_cast<__half*>(&_stv__out_f);
    #pragma unroll
    for (int _vi2 = 0; _vi2 < 4; ++_vi2) {
      _sp__out_f[_vi2] = __float2half_rn(_out_f[_vi2]);
    }
    *reinterpret_cast<uint2*>(&arg_t2[((static_cast<int64_t>(_m_cur) * 6144LL) + static_cast<int64_t>(_n_cur))]) =
        _stv__out_f;
  }
}

namespace {

enum class PhaseMode : int {
  FULL_BATCHED16 = 0,
  MAIN_BATCHED16 = 1,
  MERGE_BATCHED16 = 2,
  FULL_SINGLE = 3,
  MAIN_SINGLE = 4,
  MERGE_SINGLE = 5,
  PERTURBED_SPLIT_SINGLE = 6
};

struct CandSpec {
  std::string id;
  std::string frozen_ref;
  int split_k;
  int main_ctas;
  int main_threads;
  int merge_ctas;
  int merge_threads;
  int scratch_m_pitch;
  size_t scratch_bytes;
};

static void launch_main(int cand_idx, mcStream_t s, const __half* A, const __half* B, __half* C, float* tmp) {
  if (cand_idx == 0) {
    p2_cand0_main<<<dim3(1536, 1, 1), dim3(128, 1, 1), 0, s>>>(A, B, C, tmp);
  } else {
    p2_cand2_main<<<dim3(768, 1, 1), dim3(256, 1, 1), 0, s>>>(A, B, C, tmp);
  }
}

static void launch_merge(int cand_idx, mcStream_t s, const __half* A, const __half* B, __half* C, float* tmp) {
  if (cand_idx == 0) {
    p2_cand0_merge<<<dim3(96, 1, 1), dim3(256, 1, 1), 0, s>>>(A, B, C, tmp);
  } else {
    p2_cand2_merge<<<dim3(96, 1, 1), dim3(256, 1, 1), 0, s>>>(A, B, C, tmp);
  }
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
  mcEvent_t ev0, ev_mid, ev1;
  C550_CHECK_MC(mcEventCreate(&ev0));
  C550_CHECK_MC(mcEventCreate(&ev_mid));
  C550_CHECK_MC(mcEventCreate(&ev1));

  std::vector<__half> host_A, host_B_4096, host_B_4160;
  std::vector<double> ref_C_fp64;
  generate_skinny_fp16_problem(seed, host_A, host_B_4096, host_B_4160, ref_C_fp64);

  const size_t bytes_A = 4096ULL * sizeof(__half);
  const size_t bytes_B = 6144ULL * 4096ULL * sizeof(__half);
  const size_t bytes_C = 6144ULL * sizeof(__half);

  std::vector<__half*> d_A(cold_ring, nullptr);
  std::vector<__half*> d_B(cold_ring, nullptr);
  std::vector<__half*> d_C(cold_ring, nullptr);
  for (int r = 0; r < cold_ring; ++r) {
    C550_CHECK_MC(mcMalloc(&d_A[r], bytes_A));
    C550_CHECK_MC(mcMemcpy(d_A[r], host_A.data(), bytes_A, mcMemcpyHostToDevice));
    C550_CHECK_MC(mcMalloc(&d_B[r], bytes_B));
    C550_CHECK_MC(mcMemcpy(d_B[r], host_B_4096.data(), bytes_B, mcMemcpyHostToDevice));
    C550_CHECK_MC(mcMalloc(&d_C[r], bytes_C));
    C550_CHECK_MC(mcMemset(d_C[r], 0, bytes_C));
  }

  std::vector<CandSpec> cands = {
      {"cand0_s16_t128_p1", "w3_gemm_fp16_1x6144x4096__cand0_k0_64.cu", 16, 1536, 128, 96, 256, 1, 393216ULL},
      {"cand2_s8_t256_p16", "w3_gemm_fp16_1x6144x4096__cand2_k0_349.cu", 8, 768, 256, 96, 256, 16, 3145728ULL},
  };

  std::vector<float*> d_tmp(2, nullptr);
  C550_CHECK_MC(mcMalloc(&d_tmp[0], cands[0].scratch_bytes));
  C550_CHECK_MC(mcMalloc(&d_tmp[1], cands[1].scratch_bytes));

  // 1. Numerical correctness verification on both candidates (with non-zero scratch poison pre-fill)
  std::vector<AccuracyMetrics> acc(2);
  for (int ci = 0; ci < 2; ++ci) {
    std::vector<float> poison(cands[ci].scratch_bytes / sizeof(float), -999.0f);
    C550_CHECK_MC(mcMemcpy(d_tmp[ci], poison.data(), cands[ci].scratch_bytes, mcMemcpyHostToDevice));
    C550_CHECK_MC(mcMemset(d_C[0], 0, bytes_C));
    launch_main(ci, s0, d_A[0], d_B[0], d_C[0], d_tmp[ci]);
    launch_merge(ci, s0, d_A[0], d_B[0], d_C[0], d_tmp[ci]);
    C550_CHECK_MC(mcDeviceSynchronize());
    acc[ci] = verify_output_fp64(d_C[0], ref_C_fp64);
    if (!acc[ci].passed) {
      std::fprintf(stderr, "Numerical check FAILED on %s: max_abs=%.6f max_rel=%.6f\n",
                   cands[ci].id.c_str(), acc[ci].max_abs_err, acc[ci].max_rel_err);
      return 4;
    }
  }

  // 2. DVFS clock stabilization burn
  float* d_burn = nullptr;
  C550_CHECK_MC(mcMalloc(&d_burn, sizeof(float) * 416ULL * 256ULL));
  run_dvfs_burn(s0, d_burn, 150.0);

  // Storage: samples[cand][metric_name][block]
  // Metrics: full_batched16, main_batched16, merge_batched16,
  //          full_single, main_single, merge_single,
  //          full_perturbed_single, main_inseq_single, merge_inseq_single
  std::vector<std::map<std::string, std::vector<std::vector<double>>>> block_samples(2);
  std::vector<std::vector<std::string>> trial_orders(blocks);

  struct Trial {
    int cand_idx;
    PhaseMode mode;
    std::string label;
  };

  for (int blk = 0; blk < blocks; ++blk) {
    run_dvfs_burn(s0, d_burn, 30.0);
    std::vector<Trial> trials;
    for (int ci = 0; ci < 2; ++ci) {
      trials.push_back({ci, PhaseMode::FULL_BATCHED16, cands[ci].id + ":full_batched16"});
      trials.push_back({ci, PhaseMode::MAIN_BATCHED16, cands[ci].id + ":main_batched16"});
      trials.push_back({ci, PhaseMode::MERGE_BATCHED16, cands[ci].id + ":merge_batched16"});
      trials.push_back({ci, PhaseMode::FULL_SINGLE, cands[ci].id + ":full_single"});
      trials.push_back({ci, PhaseMode::MAIN_SINGLE, cands[ci].id + ":main_single"});
      trials.push_back({ci, PhaseMode::MERGE_SINGLE, cands[ci].id + ":merge_single"});
      trials.push_back({ci, PhaseMode::PERTURBED_SPLIT_SINGLE, cands[ci].id + ":perturbed_split_single"});
    }
    std::mt19937 blk_rng(seed + 1009u * static_cast<uint32_t>(blk + 1));
    std::shuffle(trials.begin(), trials.end(), blk_rng);

    for (const auto& tr : trials) {
      trial_orders[blk].push_back(tr.label);
      const int ci = tr.cand_idx;
      // Ensure d_tmp[ci] holds clean partials from main before any merge-only trial
      if (tr.mode == PhaseMode::MERGE_BATCHED16 || tr.mode == PhaseMode::MERGE_SINGLE) {
        launch_main(ci, s0, d_A[0], d_B[0], d_C[0], d_tmp[ci]);
        C550_CHECK_MC(mcStreamSynchronize(s0));
      }

      // Warmup
      for (int w = 0; w < warmup; ++w) {
        int slot = w % cold_ring;
        if (tr.mode == PhaseMode::FULL_BATCHED16 || tr.mode == PhaseMode::FULL_SINGLE ||
            tr.mode == PhaseMode::PERTURBED_SPLIT_SINGLE) {
          launch_main(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
          launch_merge(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
        } else if (tr.mode == PhaseMode::MAIN_BATCHED16 || tr.mode == PhaseMode::MAIN_SINGLE) {
          launch_main(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
        } else {
          launch_merge(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
        }
      }
      C550_CHECK_MC(mcStreamSynchronize(s0));

      if (tr.mode == PhaseMode::FULL_BATCHED16 || tr.mode == PhaseMode::MAIN_BATCHED16 ||
          tr.mode == PhaseMode::MERGE_BATCHED16) {
        std::string key = (tr.mode == PhaseMode::FULL_BATCHED16)
                              ? "full_batched16"
                              : ((tr.mode == PhaseMode::MAIN_BATCHED16) ? "main_batched16" : "merge_batched16");
        std::vector<double> samps;
        samps.reserve(reps);
        for (int r = 0; r < reps; ++r) {
          C550_CHECK_MC(mcEventRecord(ev0, s0));
          for (int b = 0; b < batch_n; ++b) {
            int slot = (r * batch_n + b) % cold_ring;
            if (tr.mode == PhaseMode::FULL_BATCHED16) {
              launch_main(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
              launch_merge(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
            } else if (tr.mode == PhaseMode::MAIN_BATCHED16) {
              launch_main(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
            } else {
              launch_merge(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
            }
          }
          C550_CHECK_MC(mcEventRecord(ev1, s0));
          C550_CHECK_MC(mcEventSynchronize(ev1));
          float ms = 0.0f;
          C550_CHECK_MC(mcEventElapsedTime(&ms, ev0, ev1));
          samps.push_back(static_cast<double>(ms) * 1000.0 / static_cast<double>(batch_n));
        }
        block_samples[ci][key].push_back(std::move(samps));
      } else if (tr.mode == PhaseMode::FULL_SINGLE || tr.mode == PhaseMode::MAIN_SINGLE ||
                 tr.mode == PhaseMode::MERGE_SINGLE) {
        std::string key = (tr.mode == PhaseMode::FULL_SINGLE)
                              ? "full_single"
                              : ((tr.mode == PhaseMode::MAIN_SINGLE) ? "main_single" : "merge_single");
        std::vector<double> samps;
        samps.reserve(reps);
        for (int r = 0; r < reps; ++r) {
          int slot = r % cold_ring;
          C550_CHECK_MC(mcEventRecord(ev0, s0));
          if (tr.mode == PhaseMode::FULL_SINGLE) {
            launch_main(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
            launch_merge(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
          } else if (tr.mode == PhaseMode::MAIN_SINGLE) {
            launch_main(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
          } else {
            launch_merge(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
          }
          C550_CHECK_MC(mcEventRecord(ev1, s0));
          C550_CHECK_MC(mcEventSynchronize(ev1));
          float ms = 0.0f;
          C550_CHECK_MC(mcEventElapsedTime(&ms, ev0, ev1));
          samps.push_back(static_cast<double>(ms) * 1000.0);
        }
        block_samples[ci][key].push_back(std::move(samps));
      } else {
        std::vector<double> s_full, s_main_in, s_merge_in;
        s_full.reserve(reps);
        s_main_in.reserve(reps);
        s_merge_in.reserve(reps);
        for (int r = 0; r < reps; ++r) {
          int slot = r % cold_ring;
          C550_CHECK_MC(mcEventRecord(ev0, s0));
          launch_main(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
          C550_CHECK_MC(mcEventRecord(ev_mid, s0));
          launch_merge(ci, s0, d_A[slot], d_B[slot], d_C[slot], d_tmp[ci]);
          C550_CHECK_MC(mcEventRecord(ev1, s0));
          C550_CHECK_MC(mcEventSynchronize(ev1));
          float ms_full = 0.0f, ms_m = 0.0f, ms_g = 0.0f;
          C550_CHECK_MC(mcEventElapsedTime(&ms_full, ev0, ev1));
          C550_CHECK_MC(mcEventElapsedTime(&ms_m, ev0, ev_mid));
          C550_CHECK_MC(mcEventElapsedTime(&ms_g, ev_mid, ev1));
          s_full.push_back(static_cast<double>(ms_full) * 1000.0);
          s_main_in.push_back(static_cast<double>(ms_m) * 1000.0);
          s_merge_in.push_back(static_cast<double>(ms_g) * 1000.0);
        }
        block_samples[ci]["full_perturbed_single"].push_back(std::move(s_full));
        block_samples[ci]["main_inseq_single"].push_back(std::move(s_main_in));
        block_samples[ci]["merge_inseq_single"].push_back(std::move(s_merge_in));
      }
    }
  }

  std::vector<RuntimeKernelInfo> rk = {
      query_runtime_kernel_info("p2_cand0_main", reinterpret_cast<const void*>(p2_cand0_main), 128),
      query_runtime_kernel_info("p2_cand0_merge", reinterpret_cast<const void*>(p2_cand0_merge), 256),
      query_runtime_kernel_info("p2_cand2_main", reinterpret_cast<const void*>(p2_cand2_main), 256),
      query_runtime_kernel_info("p2_cand2_merge", reinterpret_cast<const void*>(p2_cand2_merge), 256),
  };

  FILE* out_fp = stdout;
  if (!json_out.empty()) {
    out_fp = std::fopen(json_out.c_str(), "w");
    if (!out_fp) {
      std::fprintf(stderr, "Failed to open %s for writing\n", json_out.c_str());
      return 5;
    }
  }

  const std::vector<std::string> metric_keys = {
      "full_batched16",        "main_batched16",     "merge_batched16",
      "full_single",           "main_single",        "merge_single",
      "full_perturbed_single", "main_inseq_single",  "merge_inseq_single",
  };

  std::fprintf(out_fp, "{\n");
  std::fprintf(out_fp, "  \"pilot\": \"c550_skinny_phase_dissection\",\n");
  std::fprintf(out_fp, "  \"device\": {\"name\": \"%s\", \"pci_bus_id\": %d, \"multi_processor_count\": %d, \"l2_cache_size_bytes\": %d, \"clock_rate_khz\": %d, \"memory_clock_rate_khz\": %d, \"memory_bus_width_bits\": %d},\n",
               dev.name.c_str(), dev.pci_bus_id, dev.multi_processor_count, dev.l2_cache_size, dev.clock_rate_khz,
               dev.memory_clock_rate_khz, dev.memory_bus_width_bits);
  std::fprintf(out_fp, "  \"config\": {\"warmup\": %d, \"reps_per_block\": %d, \"blocks\": %d, \"cold_ring\": %d, \"batch_n\": %d, \"seed\": %u},\n",
               warmup, reps, blocks, cold_ring, batch_n, seed);

  std::fprintf(out_fp, "  \"randomized_block_orders\": [\n");
  for (int b = 0; b < blocks; ++b) {
    std::fprintf(out_fp, "    [");
    for (size_t j = 0; j < trial_orders[b].size(); ++j) {
      std::fprintf(out_fp, "%s\"%s\"", j ? ", " : "", trial_orders[b][j].c_str());
    }
    std::fprintf(out_fp, "]%s\n", (b + 1 < blocks) ? "," : "");
  }
  std::fprintf(out_fp, "  ],\n");

  std::fprintf(out_fp, "  \"candidates\": {\n");
  std::map<std::string, double> pooled_med[2];
  for (int ci = 0; ci < 2; ++ci) {
    std::fprintf(out_fp, "    \"%s\": {\n", cands[ci].id.c_str());
    std::fprintf(out_fp, "      \"frozen_ref\": \"%s\",\n", cands[ci].frozen_ref.c_str());
    std::fprintf(out_fp, "      \"split_k\": %d, \"main_ctas\": %d, \"main_threads\": %d, \"merge_ctas\": %d, \"merge_threads\": %d, \"scratch_m_pitch\": %d, \"scratch_bytes\": %zu,\n",
                 cands[ci].split_k, cands[ci].main_ctas, cands[ci].main_threads, cands[ci].merge_ctas,
                 cands[ci].merge_threads, cands[ci].scratch_m_pitch, cands[ci].scratch_bytes);
    std::fprintf(out_fp, "      \"accuracy\": {\"passed\": %s, \"max_abs_err\": %.8f, \"max_rel_err\": %.8f, \"mean_abs_err\": %.8f, \"max_abs_vs_fp64_rn_f16\": %.8f},\n",
                 acc[ci].passed ? "true" : "false", acc[ci].max_abs_err, acc[ci].max_rel_err, acc[ci].mean_abs_err,
                 acc[ci].max_abs_vs_fp64_rn_f16);
    std::fprintf(out_fp, "      \"runtime_kernels\": [\n");
    for (int ki = 0; ki < 2; ++ki) {
      const auto& rinfo = rk[ci * 2 + ki];
      std::fprintf(out_fp,
                   "        {\"symbol\": \"%s\", \"block_threads\": %d, \"num_regs\": %d, \"shared_bytes\": %zu, "
                   "\"local_bytes\": %zu, \"max_threads_per_block\": %d, \"active_blocks_per_cu\": %d}%s\n",
                   rinfo.symbol.c_str(), rinfo.block_threads, rinfo.num_regs, rinfo.shared_bytes, rinfo.local_bytes,
                   rinfo.max_threads_per_block, rinfo.active_blocks_per_cu, (ki == 0) ? "," : "");
    }
    std::fprintf(out_fp, "      ],\n");

    std::fprintf(out_fp, "      \"timings_us\": {\n");
    for (size_t mk = 0; mk < metric_keys.size(); ++mk) {
      const std::string& key = metric_keys[mk];
      const auto& bvecs = block_samples[ci][key];
      std::vector<double> bmeds;
      std::vector<double> pooled;
      for (const auto& sv : bvecs) {
        bmeds.push_back(c550_percentile(sv, 50.0));
        pooled.insert(pooled.end(), sv.begin(), sv.end());
      }
      double p_med = c550_percentile(pooled, 50.0);
      double p_iqr = c550_percentile(pooled, 75.0) - c550_percentile(pooled, 25.0);
      double b_mean = c550_mean(bmeds);
      pooled_med[ci][key] = p_med;
      std::fprintf(out_fp, "        \"%s\": {\"pooled_median_us\": %.4f, \"pooled_iqr_us\": %.4f, \"block_median_mean_us\": %.4f, \"block_medians_us\": ",
                   key.c_str(), p_med, p_iqr, b_mean);
      print_vec_json(out_fp, bmeds);
      std::fprintf(out_fp, "}%s\n", (mk + 1 < metric_keys.size()) ? "," : "");
    }
    std::fprintf(out_fp, "      },\n");

    double bnd_batched = pooled_med[ci]["full_batched16"] -
                         (pooled_med[ci]["main_batched16"] + pooled_med[ci]["merge_batched16"]);
    double bnd_single =
        pooled_med[ci]["full_single"] - (pooled_med[ci]["main_single"] + pooled_med[ci]["merge_single"]);
    double pert_delta = pooled_med[ci]["full_perturbed_single"] - pooled_med[ci]["full_single"];
    double inseq_sum_gap = pooled_med[ci]["full_perturbed_single"] -
                           (pooled_med[ci]["main_inseq_single"] + pooled_med[ci]["merge_inseq_single"]);
    std::fprintf(out_fp,
                 "      \"derived_us\": {\"t_boundary_batched16_us\": %.4f, \"t_boundary_single_us\": %.4f, "
                 "\"event_insertion_perturbation_single_us\": %.4f, \"inseq_event_sum_gap_us\": %.4f}\n",
                 bnd_batched, bnd_single, pert_delta, inseq_sum_gap);
    std::fprintf(out_fp, "    }%s\n", (ci == 0) ? "," : "");
  }
  std::fprintf(out_fp, "  },\n");

  double ratio_full_batched = pooled_med[0]["full_batched16"] / pooled_med[1]["full_batched16"];
  double diff_full_batched = pooled_med[0]["full_batched16"] - pooled_med[1]["full_batched16"];
  double ratio_main_batched = pooled_med[0]["main_batched16"] / pooled_med[1]["main_batched16"];
  double diff_main_batched = pooled_med[0]["main_batched16"] - pooled_med[1]["main_batched16"];
  double ratio_merge_batched = pooled_med[0]["merge_batched16"] / pooled_med[1]["merge_batched16"];
  double diff_merge_batched = pooled_med[0]["merge_batched16"] - pooled_med[1]["merge_batched16"];
  double ratio_full_single = pooled_med[0]["full_single"] / pooled_med[1]["full_single"];
  double diff_full_single = pooled_med[0]["full_single"] - pooled_med[1]["full_single"];
  double frozen_ref_ratio = 77.312 / 42.848;
  double rel_ratio_err = std::fabs(ratio_full_batched - frozen_ref_ratio) / frozen_ref_ratio;

  std::fprintf(out_fp,
               "  \"comparison_cand0_vs_cand2\": {\n"
               "    \"frozen_reference_batched16_cand0_us\": 77.312,\n"
               "    \"frozen_reference_batched16_cand2_us\": 42.848,\n"
               "    \"frozen_reference_batched16_ratio\": %.4f,\n"
               "    \"measured_full_batched16_ratio\": %.4f,\n"
               "    \"measured_full_batched16_diff_us\": %.4f,\n"
               "    \"measured_main_batched16_ratio\": %.4f,\n"
               "    \"measured_main_batched16_diff_us\": %.4f,\n"
               "    \"measured_merge_batched16_ratio\": %.4f,\n"
               "    \"measured_merge_batched16_diff_us\": %.4f,\n"
               "    \"measured_full_single_ratio\": %.4f,\n"
               "    \"measured_full_single_diff_us\": %.4f,\n"
               "    \"ratio_rel_err_vs_frozen\": %.4f,\n"
               "    \"reproduces_within_10pct\": %s\n"
               "  }\n",
               frozen_ref_ratio, ratio_full_batched, diff_full_batched, ratio_main_batched, diff_main_batched,
               ratio_merge_batched, diff_merge_batched, ratio_full_single, diff_full_single, rel_ratio_err,
               (rel_ratio_err <= 0.10) ? "true" : "false");
  std::fprintf(out_fp, "}\n");

  if (out_fp != stdout) std::fclose(out_fp);

  for (int r = 0; r < cold_ring; ++r) {
    mcFree(d_A[r]);
    mcFree(d_B[r]);
    mcFree(d_C[r]);
  }
  mcFree(d_tmp[0]);
  mcFree(d_tmp[1]);
  mcFree(d_burn);
  mcEventDestroy(ev0);
  mcEventDestroy(ev_mid);
  mcEventDestroy(ev1);
  mcStreamDestroy(s0);
  return 0;
}
