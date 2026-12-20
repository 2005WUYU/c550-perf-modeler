#pragma once

#include <mc_runtime.h>
#include <common/maca_fp16.h>
#include <common/maca_bfloat16.h>
#include <common/irif.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using C550Vec2U32 = __NATIVE_VECTOR__(2, uint32_t);
using C550Vec4F32 = __NATIVE_VECTOR__(4, float);
using C550Vec4I32 = __NATIVE_VECTOR__(4, int);

__device__ __forceinline__ float c550_wave_shfl_xor_f32(float v, int offset) {
  return __shfl_xor_sync(0xffffffffffffffffULL, v, offset, 64);
}

extern "C" __global__ __launch_bounds__(256) void c550_dvfs_clock_burn(float* out, int iters) {
  int gid = blockIdx.x * 256 + threadIdx.x;
  int lane = threadIdx.x & 63;
  C550Vec2U32 va = {static_cast<uint32_t>(0x3c003c00u ^ lane), static_cast<uint32_t>(0x38003800u ^ (gid & 63))};
  C550Vec2U32 vb = {static_cast<uint32_t>(0x3c003c00u ^ (lane << 1)), static_cast<uint32_t>(0x38003800u)};
  C550Vec4F32 vc = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int it_b = 0; it_b < iters; ++it_b) {
    vc = __builtin_mxc_mma_16x16x16f16(vb, va, vc);
    vc = __builtin_mxc_mma_16x16x16f16(vb, va, vc);
    vc = __builtin_mxc_mma_16x16x16f16(vb, va, vc);
    vc = __builtin_mxc_mma_16x16x16f16(vb, va, vc);
  }
  out[gid] = vc[0] + vc[1] + vc[2] + vc[3];
}

template <int SPLIT_K, int THREADS, int SCRATCH_M_PITCH, int B_LD, bool TILE_FASTEST>
__device__ __forceinline__ void skinny_main_body(
    const __half* __restrict__ arg_t0,
    const __half* __restrict__ arg_t1,
    __half* __restrict__ arg_t2,
    float* __restrict__ tmp_b0) {
  (void)arg_t2;
  constexpr int WAVES = THREADS / 64;
  constexpr int64_t TOTAL_TASKS = 96LL * static_cast<int64_t>(SPLIT_K);
  constexpr int64_t K_PER_SPLIT = 4096LL / static_cast<int64_t>(SPLIT_K);
  constexpr int64_t K_STEP = static_cast<int64_t>(WAVES) * 64LL;
  constexpr int64_t TAIL_STEP = static_cast<int64_t>(WAVES) * 8LL;

  __shared__ float _smem_red[THREADS];
  const int _lane = threadIdx.x & 63;
  const int _wave = threadIdx.x >> 6;
  const int _k_lane = _lane % 8;
  const int _n_lane = _lane / 8;
  const int64_t _total_tasks = TOTAL_TASKS;
  for (int64_t _task = blockIdx.x; _task < _total_tasks; _task += TOTAL_TASKS) {
    const int64_t _sk_idx = TILE_FASTEST ? (_task / 96LL) : (_task % static_cast<int64_t>(SPLIT_K));
    const int64_t _tile_id = TILE_FASTEST ? (_task % 96LL) : (_task / static_cast<int64_t>(SPLIT_K));
    const int64_t _k_start = _sk_idx * K_PER_SPLIT;
    const int64_t _k_end = (_k_start + K_PER_SPLIT < 4096LL) ? (_k_start + K_PER_SPLIT) : 4096LL;
    const int64_t _tn = _tile_id % 96LL;
    const int64_t _bm_idx = _tile_id / 96LL;
    const int64_t _tm = _bm_idx % 1LL;
    const int64_t _b_idx = _bm_idx / 1LL;
    const int64_t _m_base = _tm * static_cast<int64_t>(SCRATCH_M_PITCH);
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
      const int64_t _k_step = K_STEP;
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
              const uint4 _ldv_a = *reinterpret_cast<const uint4*>(&arg_t0[0LL + _m_cur * 4096LL + _kv]);
              const __half* _hp_a = reinterpret_cast<const __half*>(&_ldv_a);
              #pragma unroll
              for (int _vi = 0; _vi < 8; ++_vi) {
                _a_pf[_pf][_mi][_vi] = __half2float(_hp_a[_vi]);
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
              const uint4 _ldv_b = *reinterpret_cast<const uint4*>(
                  &arg_t1[0LL + _n_cur * static_cast<int64_t>(B_LD) + _kv]);
              const __half* _hp_b = reinterpret_cast<const __half*>(&_ldv_b);
              #pragma unroll
              for (int _vi = 0; _vi < 8; ++_vi) {
                _b_pf[_pf][_ci][_vi] = __half2float(_hp_b[_vi]);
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
      for (int64_t _k_tl = _k_vec_end + _wave * 8 + _k_lane; _k_tl < _k_end; _k_tl += TAIL_STEP) {
        const int64_t _ax2 = _k_tl;
        float _a_tl[1];
        #pragma unroll
        for (int _mi = 0; _mi < 1; ++_mi) {
          const int64_t _m_cur = _m_off + _mi;
          const int64_t _ax0 = _m_cur;
          _a_tl[_mi] = (_m_cur < 1LL)
                           ? (__half2float(arg_t0[(static_cast<int64_t>(_ax0) * 4096LL) + static_cast<int64_t>(_ax2)]))
                           : 0.0f;
        }
        #pragma unroll
        for (int _ci = 0; _ci < 8; ++_ci) {
          const int64_t _n_loc = _n_lane + _ci * 8LL;
          const int64_t _n_cur = _n_base + _n_loc;
          const int64_t _ax1 = _n_cur;
          const float _bv = (_n_loc < 64LL && _n_cur < 6144LL)
                                ? (__half2float(arg_t1[(static_cast<int64_t>(_ax1) * static_cast<int64_t>(B_LD)) +
                                                       static_cast<int64_t>(_ax2)]))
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
      for (int _oidx = threadIdx.x; _oidx < 64; _oidx += THREADS) {
        const int _mi = _oidx / 64;
        const int _n_loc = _oidx % 64;
        const int64_t _m_cur = _m_off + _mi;
        const int64_t _n_cur = _n_base + _n_loc;
        if (_m_cur < 1LL && _n_cur < 6144LL) {
          float _sum = static_cast<float>(0);
          #pragma unroll
          for (int _w = 0; _w < WAVES; ++_w) _sum += _smem_red[(_w * 1 + _mi) * 64 + _n_loc];
          tmp_b0[(((_b_idx * static_cast<int64_t>(SPLIT_K) + _sk_idx) * static_cast<int64_t>(SCRATCH_M_PITCH) +
                   _m_cur) *
                      6144LL +
                  _n_cur)] = _sum;
        }
      }
      __syncthreads();
    }
  }
}

template <int SPLIT_K, int THREADS, int SCRATCH_M_PITCH, int B_LD>
__device__ __forceinline__ void skinny_main_guarded_write_body(
    const __half* __restrict__ arg_t0,
    const __half* __restrict__ arg_t1,
    __half* __restrict__ arg_t2,
    float* __restrict__ tmp_b0,
    int enable_scratch_write,
    int sink_cta,
    float impossible_sentinel) {
  (void)arg_t2;
  constexpr int WAVES = THREADS / 64;
  constexpr int64_t TOTAL_TASKS = 96LL * static_cast<int64_t>(SPLIT_K);
  constexpr int64_t K_PER_SPLIT = 4096LL / static_cast<int64_t>(SPLIT_K);
  constexpr int64_t K_STEP = static_cast<int64_t>(WAVES) * 64LL;
  constexpr int64_t TAIL_STEP = static_cast<int64_t>(WAVES) * 8LL;

  __shared__ float _smem_red[THREADS];
  const int _lane = threadIdx.x & 63;
  const int _wave = threadIdx.x >> 6;
  const int _k_lane = _lane % 8;
  const int _n_lane = _lane / 8;
  const int64_t _total_tasks = TOTAL_TASKS;
  for (int64_t _task = blockIdx.x; _task < _total_tasks; _task += TOTAL_TASKS) {
    const int64_t _sk_idx = _task % static_cast<int64_t>(SPLIT_K);
    const int64_t _tile_id = _task / static_cast<int64_t>(SPLIT_K);
    const int64_t _k_start = _sk_idx * K_PER_SPLIT;
    const int64_t _k_end = (_k_start + K_PER_SPLIT < 4096LL) ? (_k_start + K_PER_SPLIT) : 4096LL;
    const int64_t _tn = _tile_id % 96LL;
    const int64_t _bm_idx = _tile_id / 96LL;
    const int64_t _tm = _bm_idx % 1LL;
    const int64_t _b_idx = _bm_idx / 1LL;
    const int64_t _m_base = _tm * static_cast<int64_t>(SCRATCH_M_PITCH);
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
      const int64_t _k_step = K_STEP;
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
              const uint4 _ldv_a = *reinterpret_cast<const uint4*>(&arg_t0[0LL + _m_cur * 4096LL + _kv]);
              const __half* _hp_a = reinterpret_cast<const __half*>(&_ldv_a);
              #pragma unroll
              for (int _vi = 0; _vi < 8; ++_vi) _a_pf[_pf][_mi][_vi] = __half2float(_hp_a[_vi]);
            } else {
              #pragma unroll
              for (int _dk = 0; _dk < 8; ++_dk) _a_pf[_pf][_mi][_dk] = 0.0f;
            }
          }
          #pragma unroll
          for (int _ci = 0; _ci < 8; ++_ci) {
            const int64_t _n_loc = _n_lane + _ci * 8LL;
            const int64_t _n_cur = _n_base + _n_loc;
            if (_kv_ok && _n_loc < 64LL && _n_cur < 6144LL) {
              const uint4 _ldv_b = *reinterpret_cast<const uint4*>(
                  &arg_t1[0LL + _n_cur * static_cast<int64_t>(B_LD) + _kv]);
              const __half* _hp_b = reinterpret_cast<const __half*>(&_ldv_b);
              #pragma unroll
              for (int _vi = 0; _vi < 8; ++_vi) _b_pf[_pf][_ci][_vi] = __half2float(_hp_b[_vi]);
            } else {
              #pragma unroll
              for (int _dk = 0; _dk < 8; ++_dk) _b_pf[_pf][_ci][_dk] = 0.0f;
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
      for (int64_t _k_tl = _k_vec_end + _wave * 8 + _k_lane; _k_tl < _k_end; _k_tl += TAIL_STEP) {
        const int64_t _ax2 = _k_tl;
        float _a_tl[1];
        #pragma unroll
        for (int _mi = 0; _mi < 1; ++_mi) {
          const int64_t _m_cur = _m_off + _mi;
          _a_tl[_mi] = (_m_cur < 1LL) ? (__half2float(arg_t0[_m_cur * 4096LL + _ax2])) : 0.0f;
        }
        #pragma unroll
        for (int _ci = 0; _ci < 8; ++_ci) {
          const int64_t _n_loc = _n_lane + _ci * 8LL;
          const int64_t _n_cur = _n_base + _n_loc;
          const float _bv = (_n_loc < 64LL && _n_cur < 6144LL)
                                ? (__half2float(arg_t1[_n_cur * static_cast<int64_t>(B_LD) + _ax2]))
                                : 0.0f;
          #pragma unroll
          for (int _mi = 0; _mi < 1; ++_mi) _acc[_mi][_ci] = fmaf(_a_tl[_mi], _bv, _acc[_mi][_ci]);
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
      for (int _oidx = threadIdx.x; _oidx < 64; _oidx += THREADS) {
        const int _mi = _oidx / 64;
        const int _n_loc = _oidx % 64;
        const int64_t _m_cur = _m_off + _mi;
        const int64_t _n_cur = _n_base + _n_loc;
        if (_m_cur < 1LL && _n_cur < 6144LL) {
          float _sum = static_cast<float>(0);
          #pragma unroll
          for (int _w = 0; _w < WAVES; ++_w) _sum += _smem_red[(_w * 1 + _mi) * 64 + _n_loc];
          if (enable_scratch_write != 0) {
            tmp_b0[(((_b_idx * static_cast<int64_t>(SPLIT_K) + _sk_idx) * static_cast<int64_t>(SCRATCH_M_PITCH) +
                     _m_cur) *
                        6144LL +
                    _n_cur)] = _sum;
          } else if ((static_cast<int>(blockIdx.x) == sink_cta && threadIdx.x == 0) || (_sum == impossible_sentinel)) {
            tmp_b0[0] = _sum;
          }
        }
      }
      __syncthreads();
    }
  }
}

template <int SPLIT_K, int SCRATCH_M_PITCH, int GRID_CTAS>
__device__ __forceinline__ void skinny_merge_body(
    const __half* __restrict__ arg_t0,
    const __half* __restrict__ arg_t1,
    __half* __restrict__ arg_t2,
    float* __restrict__ tmp_b0) {
  (void)arg_t0;
  (void)arg_t1;
  const int64_t _total_v = 1536LL;
  constexpr int64_t STRIDE_V = static_cast<int64_t>(GRID_CTAS) * 256LL;
  for (int64_t _vi = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; _vi < _total_v; _vi += STRIDE_V) {
    const int64_t _n_cur = (_vi % 1536LL) * 4LL;
    const int64_t _m_cur = _vi / 1536LL;
    float _acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int _sk = 0; _sk < SPLIT_K; ++_sk) {
      const uint4 _u = *reinterpret_cast<const uint4*>(
          &tmp_b0[(_sk * static_cast<int64_t>(SCRATCH_M_PITCH) + _m_cur) * 6144LL + _n_cur]);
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
    uint2 _stv_out;
    __half* _sp_out = reinterpret_cast<__half*>(&_stv_out);
    #pragma unroll
    for (int _vi2 = 0; _vi2 < 4; ++_vi2) {
      _sp_out[_vi2] = __float2half_rn(_out_f[_vi2]);
    }
    *reinterpret_cast<uint2*>(&arg_t2[(static_cast<int64_t>(_m_cur) * 6144LL) + static_cast<int64_t>(_n_cur)]) =
        _stv_out;
  }
}

#define C550_CHECK_MC(expr)                                                                                  \
  do {                                                                                                       \
    mcError_t _err = (expr);                                                                                 \
    if (_err != mcSuccess) {                                                                                 \
      std::fprintf(stderr, "MACA error %d (%s) at %s:%d\n", static_cast<int>(_err), mcGetErrorString(_err),  \
                   __FILE__, __LINE__);                                                                      \
      std::exit(2);                                                                                          \
    }                                                                                                        \
  } while (0)

static inline double c550_percentile(std::vector<double> v, double pct) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  double idx = (pct / 100.0) * static_cast<double>(v.size() - 1);
  size_t lo = static_cast<size_t>(idx);
  size_t hi = (lo + 1 < v.size()) ? (lo + 1) : lo;
  double frac = idx - static_cast<double>(lo);
  return v[lo] * (1.0 - frac) + v[hi] * frac;
}

static inline double c550_mean(const std::vector<double>& v) {
  if (v.empty()) return 0.0;
  double s = 0.0;
  for (double x : v) s += x;
  return s / static_cast<double>(v.size());
}

struct DeviceMetadata {
  std::string name;
  int pci_domain_id = 0;
  int pci_bus_id = 0;
  int pci_device_id = 0;
  int multi_processor_count = 0;
  int l2_cache_size = 0;
  int clock_rate_khz = 0;
  int memory_clock_rate_khz = 0;
  int memory_bus_width_bits = 0;
  size_t total_global_mem = 0;
};

static inline DeviceMetadata init_and_verify_gpu1(int expected_pci_bus = 0x34) {
  C550_CHECK_MC(mcSetDevice(0));
  mcDeviceProp_t prop{};
  C550_CHECK_MC(mcGetDeviceProperties(&prop, 0));
  if (expected_pci_bus >= 0 && prop.pciBusID != expected_pci_bus) {
    std::fprintf(stderr,
                 "ERROR: Expected GPU 1 (pciBusID=0x%02x), but visible device 0 has pciBusID=0x%02x. "
                 "Did you set MACA_VISIBLE_DEVICES=1?\n",
                 expected_pci_bus, prop.pciBusID);
    std::exit(3);
  }
  DeviceMetadata dm;
  dm.name = prop.name;
  dm.pci_domain_id = prop.pciDomainID;
  dm.pci_bus_id = prop.pciBusID;
  dm.pci_device_id = prop.pciDeviceID;
  dm.multi_processor_count = prop.multiProcessorCount;
  dm.l2_cache_size = prop.l2CacheSize;
  dm.clock_rate_khz = prop.clockRate;
  dm.memory_clock_rate_khz = prop.memoryClockRate;
  dm.memory_bus_width_bits = prop.memoryBusWidth;
  dm.total_global_mem = prop.totalGlobalMem;
  return dm;
}

static inline void run_dvfs_burn(mcStream_t stream, float* d_burn, double min_ms) {
  auto t0 = std::chrono::steady_clock::now();
  while (true) {
    c550_dvfs_clock_burn<<<416, 256, 0, stream>>>(d_burn, 4096);
    C550_CHECK_MC(mcStreamSynchronize(stream));
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (ms >= min_ms) break;
  }
}

static inline void generate_skinny_fp16_problem(
    uint32_t seed,
    std::vector<__half>& host_A,
    std::vector<__half>& host_B_4096,
    std::vector<__half>& host_B_4160,
    std::vector<double>& ref_C_fp64) {
  constexpr size_t M = 1;
  constexpr size_t N = 6144;
  constexpr size_t K = 4096;
  constexpr size_t B_LD_PAD = 4160;
  host_A.resize(M * K);
  host_B_4096.resize(N * K);
  host_B_4160.resize(N * B_LD_PAD);
  ref_C_fp64.assign(M * N, 0.0);

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<double> a_f64(K);
  for (size_t k = 0; k < K; ++k) {
    __half h = __float2half_rn(dist(rng));
    host_A[k] = h;
    a_f64[k] = static_cast<double>(__half2float(h));
  }

  const __half canary = __float2half_rn(7.75f);
  for (size_t n = 0; n < N; ++n) {
    double acc = 0.0;
    for (size_t k = 0; k < K; ++k) {
      __half h = __float2half_rn(dist(rng));
      host_B_4096[n * K + k] = h;
      host_B_4160[n * B_LD_PAD + k] = h;
      acc += a_f64[k] * static_cast<double>(__half2float(h));
    }
    for (size_t k = K; k < B_LD_PAD; ++k) {
      host_B_4160[n * B_LD_PAD + k] = canary;
    }
    ref_C_fp64[n] = acc;
  }
}

struct AccuracyMetrics {
  double max_abs_err = 0.0;
  double max_rel_err = 0.0;
  double mean_abs_err = 0.0;
  double max_abs_vs_fp64_rn_f16 = 0.0;
  bool passed = false;
};

static inline AccuracyMetrics verify_output_fp64(
    const __half* d_C,
    const std::vector<double>& ref_C_fp64) {
  constexpr size_t N = 6144;
  std::vector<__half> host_C(N);
  C550_CHECK_MC(mcMemcpy(host_C.data(), d_C, N * sizeof(__half), mcMemcpyDeviceToHost));
  AccuracyMetrics m;
  double sum_abs = 0.0;
  bool all_finite = true;
  for (size_t i = 0; i < N; ++i) {
    double got = static_cast<double>(__half2float(host_C[i]));
    if (!std::isfinite(got)) {
      all_finite = false;
    }
    double ref = ref_C_fp64[i];
    double ref_f16 = static_cast<double>(__half2float(__float2half_rn(static_cast<float>(ref))));
    double abs_err = std::fabs(got - ref);
    double rel_err = abs_err / std::max(std::fabs(ref), 1.0e-3);
    double abs_f16_err = std::fabs(got - ref_f16);
    if (abs_err > m.max_abs_err) m.max_abs_err = abs_err;
    if (rel_err > m.max_rel_err) m.max_rel_err = rel_err;
    if (abs_f16_err > m.max_abs_vs_fp64_rn_f16) m.max_abs_vs_fp64_rn_f16 = abs_f16_err;
    sum_abs += abs_err;
  }
  m.mean_abs_err = sum_abs / static_cast<double>(N);
  m.passed = all_finite && (m.max_abs_err < 0.05) && (m.max_rel_err < 0.01);
  return m;
}

struct RuntimeKernelInfo {
  std::string symbol;
  int block_threads = 0;
  int num_regs = 0;
  size_t shared_bytes = 0;
  size_t local_bytes = 0;
  int max_threads_per_block = 0;
  int active_blocks_per_cu = 0;
};

static inline RuntimeKernelInfo query_runtime_kernel_info(
    const char* symbol,
    const void* func_ptr,
    int block_threads) {
  mcFuncAttributes attr{};
  int occ = 0;
  C550_CHECK_MC(mcFuncGetAttributes(&attr, func_ptr));
  C550_CHECK_MC(mcOccupancyMaxActiveBlocksPerMultiprocessor(&occ, func_ptr, block_threads, 0));
  RuntimeKernelInfo info;
  info.symbol = symbol;
  info.block_threads = block_threads;
  info.num_regs = attr.numRegs;
  info.shared_bytes = attr.sharedSizeBytes;
  info.local_bytes = attr.localSizeBytes;
  info.max_threads_per_block = attr.maxThreadsPerBlock;
  info.active_blocks_per_cu = occ;
  return info;
}
