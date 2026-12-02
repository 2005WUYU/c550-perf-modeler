#include <mc_runtime.h>
#include <cstdint>

namespace {

__device__ inline float unpack_bf16(uint16_t x) {
  return __uint_as_float(static_cast<unsigned>(x) << 16);
}

__device__ inline uint16_t round_bf16(float x) {
  unsigned bits = __float_as_uint(x);
  if ((bits & 0x7fffffffU) > 0x7f800000U) {
    return static_cast<uint16_t>((bits >> 16) | 0x40U);
  }
  return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

}  // namespace

template <int COL_TILE, int BLK>
__global__ void moe_sum_fp32_kernel(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ out,
    int M,
    int K,
    int D) {
  constexpr int VEC_ELEMS = 8;
  constexpr int V_SLOTS = COL_TILE / VEC_ELEMS;
  constexpr int K_WORKERS = (BLK >= V_SLOTS) ? (BLK / V_SLOTS) : 1;

  const int m = blockIdx.x;
  const int col0 = blockIdx.y * COL_TILE;
  if (m >= M || col0 >= D) return;

  const int tid = threadIdx.x;
  const uint16_t* row_base = x + static_cast<size_t>(m) * K * D + col0;
  uint16_t* out_base = out + static_cast<size_t>(m) * D + col0;

  if constexpr (K_WORKERS > 1) {
    __shared__ float smem[K_WORKERS][V_SLOTS][VEC_ELEMS];
    const int k_id = tid / V_SLOTS;
    const int v_id = tid % V_SLOTS;
    const int col_off = v_id * VEC_ELEMS;

    float acc[VEC_ELEMS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (col0 + col_off < D && k_id < K_WORKERS) {
      for (int k = k_id; k < K; k += K_WORKERS) {
        const uint4 raw = *reinterpret_cast<const uint4*>(
            row_base + static_cast<size_t>(k) * D + col_off);
        const uint16_t* elems = reinterpret_cast<const uint16_t*>(&raw);
#pragma unroll
        for (int e = 0; e < VEC_ELEMS; ++e) {
          acc[e] += unpack_bf16(elems[e]);
        }
      }
      if (k_id > 0) {
#pragma unroll
        for (int e = 0; e < VEC_ELEMS; ++e) {
          smem[k_id][v_id][e] = acc[e];
        }
      }
    }
    __syncthreads();

    if (k_id == 0 && col0 + col_off < D) {
      const int active_workers = (K < K_WORKERS) ? K : K_WORKERS;
      for (int kw = 1; kw < active_workers; ++kw) {
#pragma unroll
        for (int e = 0; e < VEC_ELEMS; ++e) {
          acc[e] += smem[kw][v_id][e];
        }
      }
      uint4 out_raw;
      uint16_t* out_elems = reinterpret_cast<uint16_t*>(&out_raw);
#pragma unroll
      for (int e = 0; e < VEC_ELEMS; ++e) {
        out_elems[e] = round_bf16(acc[e]);
      }
      *reinterpret_cast<uint4*>(out_base + col_off) = out_raw;
    }
  } else {
    for (int v_id = tid; v_id < V_SLOTS; v_id += BLK) {
      const int col_off = v_id * VEC_ELEMS;
      if (col0 + col_off >= D) continue;
      float acc[VEC_ELEMS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int k = 0; k < K; ++k) {
        const uint4 raw = *reinterpret_cast<const uint4*>(
            row_base + static_cast<size_t>(k) * D + col_off);
        const uint16_t* elems = reinterpret_cast<const uint16_t*>(&raw);
#pragma unroll
        for (int e = 0; e < VEC_ELEMS; ++e) {
          acc[e] += unpack_bf16(elems[e]);
        }
      }
      uint4 out_raw;
      uint16_t* out_elems = reinterpret_cast<uint16_t*>(&out_raw);
#pragma unroll
      for (int e = 0; e < VEC_ELEMS; ++e) {
        out_elems[e] = round_bf16(acc[e]);
      }
      *reinterpret_cast<uint4*>(out_base + col_off) = out_raw;
    }
  }
}

template <int BLK, int VEC>
__global__ void fill_bool_kernel(uint8_t* __restrict__ out, int n, uint8_t val) {
  const int tid = threadIdx.x;
  const int stride = BLK * VEC;
  if constexpr (VEC == 16) {
    const uint32_t w = val ? 0x01010101u : 0u;
    for (int i0 = tid * 16; i0 < n; i0 += stride) {
      if (i0 + 16 <= n) {
        *reinterpret_cast<uint4*>(out + i0) = make_uint4(w, w, w, w);
      } else {
        for (int i = i0; i < n; ++i) {
          out[i] = val;
        }
      }
    }
  } else if constexpr (VEC == 4) {
    const uint32_t w = val ? 0x01010101u : 0u;
    for (int i0 = tid * 4; i0 < n; i0 += stride) {
      if (i0 + 4 <= n) {
        *reinterpret_cast<uint32_t*>(out + i0) = w;
      } else {
        for (int i = i0; i < n; ++i) {
          out[i] = val;
        }
      }
    }
  } else {
    for (int i = tid; i < n; i += BLK) {
      out[i] = val;
    }
  }
}

template <int BLK, int ELEMS>
__global__ void index_2d_bf16_kernel(
    const uint16_t* __restrict__ x0,
    const int64_t* __restrict__ idx,
    uint16_t* __restrict__ out,
    int rows_src,
    int cols,
    int rows_out) {
  const int elem_off = (static_cast<int>(blockIdx.x) * BLK + static_cast<int>(threadIdx.x)) * ELEMS;
  const int total = rows_out * cols;
  if (elem_off >= total) return;

  const int row = elem_off / cols;
  const int col = elem_off % cols;
  int64_t raw_idx = idx[row];
  if (raw_idx < 0) raw_idx += rows_src;
  const uint16_t* src_ptr = x0 + static_cast<size_t>(raw_idx) * cols + col;
  uint16_t* dst_ptr = out + elem_off;

  if constexpr (ELEMS == 8) {
    *reinterpret_cast<uint4*>(dst_ptr) = *reinterpret_cast<const uint4*>(src_ptr);
  } else if constexpr (ELEMS == 4) {
    *reinterpret_cast<uint64_t*>(dst_ptr) = *reinterpret_cast<const uint64_t*>(src_ptr);
  } else {
    *reinterpret_cast<uint32_t*>(dst_ptr) = *reinterpret_cast<const uint32_t*>(src_ptr);
  }
}

extern "C" {

void launch_moe_sum_c128_b128_v16(const void* x, void* out, int M, int K, int D) {
  dim3 grid(M, (D + 127) / 128, 1);
  moe_sum_fp32_kernel<128, 128><<<grid, 128>>>(
      reinterpret_cast<const uint16_t*>(x),
      reinterpret_cast<uint16_t*>(out),
      M, K, D);
}

void launch_moe_sum_c256_b128_v16(const void* x, void* out, int M, int K, int D) {
  dim3 grid(M, (D + 255) / 256, 1);
  moe_sum_fp32_kernel<256, 128><<<grid, 128>>>(
      reinterpret_cast<const uint16_t*>(x),
      reinterpret_cast<uint16_t*>(out),
      M, K, D);
}

void launch_moe_sum_c512_b128_v16(const void* x, void* out, int M, int K, int D) {
  dim3 grid(M, (D + 511) / 512, 1);
  moe_sum_fp32_kernel<512, 128><<<grid, 128>>>(
      reinterpret_cast<const uint16_t*>(x),
      reinterpret_cast<uint16_t*>(out),
      M, K, D);
}

void launch_moe_sum_c256_b256_v16(const void* x, void* out, int M, int K, int D) {
  dim3 grid(M, (D + 255) / 256, 1);
  moe_sum_fp32_kernel<256, 256><<<grid, 256>>>(
      reinterpret_cast<const uint16_t*>(x),
      reinterpret_cast<uint16_t*>(out),
      M, K, D);
}

void launch_fill_bool_b128_v16(void* out, int n, int val) {
  fill_bool_kernel<128, 16><<<1, 128>>>(reinterpret_cast<uint8_t*>(out), n, val ? 1 : 0);
}

void launch_fill_bool_b128_v1(void* out, int n, int val) {
  fill_bool_kernel<128, 1><<<1, 128>>>(reinterpret_cast<uint8_t*>(out), n, val ? 1 : 0);
}

void launch_fill_bool_b128_v4(void* out, int n, int val) {
  fill_bool_kernel<128, 4><<<1, 128>>>(reinterpret_cast<uint8_t*>(out), n, val ? 1 : 0);
}

void launch_fill_bool_b256_v4(void* out, int n, int val) {
  fill_bool_kernel<256, 4><<<1, 256>>>(reinterpret_cast<uint8_t*>(out), n, val ? 1 : 0);
}

void launch_fill_bool_b256_v16(void* out, int n, int val) {
  fill_bool_kernel<256, 16><<<1, 256>>>(reinterpret_cast<uint8_t*>(out), n, val ? 1 : 0);
}

void launch_index_2d_bf16(
    const uint16_t* x0,
    const int64_t* idx,
    uint16_t* out,
    int rows_src,
    int cols,
    int rows_out,
    int block_threads,
    int vec_bytes,
    mcStream_t stream) {
  const int elems = (vec_bytes == 16) ? 8 : (vec_bytes == 8 ? 4 : 2);
  const int total = rows_out * cols;
  const int step = block_threads * elems;
  const int grid = (total + step - 1) / step;
  if (block_threads == 512 && elems == 8) {
    index_2d_bf16_kernel<512, 8><<<grid, 512, 0, stream>>>(x0, idx, out, rows_src, cols, rows_out);
  } else if (block_threads == 512 && elems == 4) {
    index_2d_bf16_kernel<512, 4><<<grid, 512, 0, stream>>>(x0, idx, out, rows_src, cols, rows_out);
  } else if (block_threads == 512 && elems == 2) {
    index_2d_bf16_kernel<512, 2><<<grid, 512, 0, stream>>>(x0, idx, out, rows_src, cols, rows_out);
  }
}

}  // extern "C"
