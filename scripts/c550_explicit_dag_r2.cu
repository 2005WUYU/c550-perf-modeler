#include <mc_runtime.h>
#include <common/maca_bfloat16.h>
#include <cmath>
#include <cstdint>

namespace ex_dag_r2 {

using Word = uint16_t;
using Pair = int __attribute__((ext_vector_type(2)));
using Acc = float __attribute__((ext_vector_type(4)));
using U4 = unsigned __attribute__((ext_vector_type(4)));
constexpr int WAVE = 64;
constexpr unsigned long long FULL_MASK = 0xffffffffffffffffULL;

union BfVec8 {
    uint4 raw;
    Word elem[8];
};

union BfVec2 {
    uint32_t raw;
    Word elem[2];
};

__device__ inline float bf_to_fp(Word x) {
    return __uint_as_float(static_cast<unsigned>(x) << 16);
}

__device__ inline Word fp_to_bf(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ inline float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

// ============================================================================
// Op 1 & Op 2: DiT AdaLN-Zero + SiLU + Residual Gate
// Op 1: [256, 1536] BF16; Op 2: [512, 4096] BF16
// ============================================================================
template<int Cols>
__global__ void adaln_zero_opt_retain(const Word *__restrict__ x,
                                      const Word *__restrict__ scale,
                                      const Word *__restrict__ shift,
                                      const Word *__restrict__ gate,
                                      const Word *__restrict__ res,
                                      Word *__restrict__ out) {
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 512
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const int col = tid * 8;
    const int base = row * Cols;

    float reg_x[8];
    float sum = 0.0f, sq = 0.0f;
    if (col < Cols) {
        BfVec8 vx;
        vx.raw = *reinterpret_cast<const uint4 *>(x + base + col);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = bf_to_fp(vx.elem[i]);
            reg_x[i] = v;
            sum += v;
            sq = fmaf(v, v, sq);
        }
    }
#pragma unroll
    for (int d = WAVE / 2; d > 0; d >>= 1) {
        sum += __shfl_xor_sync(FULL_MASK, sum, d, WAVE);
        sq += __shfl_xor_sync(FULL_MASK, sq, d, WAVE);
    }
    if (lane == 0) {
        s_sum[wave] = sum;
        s_sq[wave] = sq;
    }
    __syncthreads();

    float total_sum = 0.0f, total_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        total_sum += s_sum[w];
        total_sq += s_sq[w];
    }
    const float inv_n = 1.0f / static_cast<float>(Cols);
    const float mean = total_sum * inv_n;
    const float var = fmaxf(0.0f, total_sq * inv_n - mean * mean);
    const float inv_std = rsqrtf(var + 1e-6f);

    if (col < Cols) {
        BfVec8 vs, vh, vg, vr, vo;
        vs.raw = *reinterpret_cast<const uint4 *>(scale + base + col);
        vh.raw = *reinterpret_cast<const uint4 *>(shift + base + col);
        vg.raw = *reinterpret_cast<const uint4 *>(gate + base + col);
        vr.raw = *reinterpret_cast<const uint4 *>(res + base + col);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float normed = (reg_x[i] - mean) * inv_std;
            float mod = fmaf(normed, 1.0f + bf_to_fp(vs.elem[i]), bf_to_fp(vh.elem[i]));
            float val = fmaf(bf_to_fp(vg.elem[i]), silu_f(mod), bf_to_fp(vr.elem[i]));
            vo.elem[i] = fp_to_bf(val);
        }
        *reinterpret_cast<uint4 *>(out + base + col) = vo.raw;
    }
}

template<int Cols>
__global__ void adaln_zero_reread_vec16(const Word *__restrict__ x,
                                        const Word *__restrict__ scale,
                                        const Word *__restrict__ shift,
                                        const Word *__restrict__ gate,
                                        const Word *__restrict__ res,
                                        Word *__restrict__ out) {
    __shared__ float s_sum[4];
    __shared__ float s_sq[4];

    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 256
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const int base = row * Cols;

    float sum = 0.0f, sq = 0.0f;
    for (int col = tid * 8; col < Cols; col += 256 * 8) {
        BfVec8 vx;
        vx.raw = *reinterpret_cast<const uint4 *>(x + base + col);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = bf_to_fp(vx.elem[i]);
            sum += v;
            sq = fmaf(v, v, sq);
        }
    }
#pragma unroll
    for (int d = WAVE / 2; d > 0; d >>= 1) {
        sum += __shfl_xor_sync(FULL_MASK, sum, d, WAVE);
        sq += __shfl_xor_sync(FULL_MASK, sq, d, WAVE);
    }
    if (lane == 0) {
        s_sum[wave] = sum;
        s_sq[wave] = sq;
    }
    __syncthreads();

    const float inv_n = 1.0f / static_cast<float>(Cols);
    const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * inv_n;
    const float var = fmaxf(0.0f, (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * inv_n - mean * mean);
    const float inv_std = rsqrtf(var + 1e-6f);

    const volatile uint4 *x_reread = reinterpret_cast<const volatile uint4 *>(x + base);
    for (int v_idx = tid; v_idx < Cols / 8; v_idx += 256) {
        const int col = v_idx * 8;
        BfVec8 vx, vs, vh, vg, vr, vo;
        vx.raw.x = x_reread[v_idx].x;
        vx.raw.y = x_reread[v_idx].y;
        vx.raw.z = x_reread[v_idx].z;
        vx.raw.w = x_reread[v_idx].w;
        vs.raw = *reinterpret_cast<const uint4 *>(scale + base + col);
        vh.raw = *reinterpret_cast<const uint4 *>(shift + base + col);
        vg.raw = *reinterpret_cast<const uint4 *>(gate + base + col);
        vr.raw = *reinterpret_cast<const uint4 *>(res + base + col);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float normed = (bf_to_fp(vx.elem[i]) - mean) * inv_std;
            float mod = fmaf(normed, 1.0f + bf_to_fp(vs.elem[i]), bf_to_fp(vh.elem[i]));
            vo.elem[i] = fp_to_bf(fmaf(bf_to_fp(vg.elem[i]), silu_f(mod), bf_to_fp(vr.elem[i])));
        }
        *reinterpret_cast<uint4 *>(out + base + col) = vo.raw;
    }
}

// Materialized global 2-launch variant for Op 1 [256, 1536] (FP32 intermediate mid_row)
__global__ void adaln_zero_mat_pass1(const Word *__restrict__ x, float *__restrict__ mid_norm) {
    constexpr int Cols = 1536;
    __shared__ float s_sum[4];
    __shared__ float s_sq[4];

    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 256
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const int base = row * Cols;

    BfVec8 vx;
    float reg_x[8];
    float sum = 0.0f, sq = 0.0f;
    const int col = tid * 8;
    if (col < Cols) {
        vx.raw = *reinterpret_cast<const uint4 *>(x + base + col);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = bf_to_fp(vx.elem[i]);
            reg_x[i] = v;
            sum += v;
            sq = fmaf(v, v, sq);
        }
    }
#pragma unroll
    for (int d = WAVE / 2; d > 0; d >>= 1) {
        sum += __shfl_xor_sync(FULL_MASK, sum, d, WAVE);
        sq += __shfl_xor_sync(FULL_MASK, sq, d, WAVE);
    }
    if (lane == 0) {
        s_sum[wave] = sum;
        s_sq[wave] = sq;
    }
    __syncthreads();

    const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 1536.0f);
    const float var = fmaxf(0.0f, (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 1536.0f) - mean * mean);
    const float inv_std = rsqrtf(var + 1e-6f);

    if (col < Cols) {
        float4 lo, hi;
        lo.x = (reg_x[0] - mean) * inv_std;
        lo.y = (reg_x[1] - mean) * inv_std;
        lo.z = (reg_x[2] - mean) * inv_std;
        lo.w = (reg_x[3] - mean) * inv_std;
        hi.x = (reg_x[4] - mean) * inv_std;
        hi.y = (reg_x[5] - mean) * inv_std;
        hi.z = (reg_x[6] - mean) * inv_std;
        hi.w = (reg_x[7] - mean) * inv_std;
        *reinterpret_cast<float4 *>(mid_norm + base + col) = lo;
        *reinterpret_cast<float4 *>(mid_norm + base + col + 4) = hi;
    }
}

__global__ void adaln_zero_mat_pass2(const float *__restrict__ mid_norm,
                                     const Word *__restrict__ scale,
                                     const Word *__restrict__ shift,
                                     const Word *__restrict__ gate,
                                     const Word *__restrict__ res,
                                     Word *__restrict__ out) {
    constexpr int Cols = 1536;
    const int row = blockIdx.x;
    const int col = threadIdx.x * 8;
    if (col < Cols) {
        const int idx = row * Cols + col;
        float4 m_lo = *reinterpret_cast<const float4 *>(mid_norm + idx);
        float4 m_hi = *reinterpret_cast<const float4 *>(mid_norm + idx + 4);
        float mv[8] = {m_lo.x, m_lo.y, m_lo.z, m_lo.w, m_hi.x, m_hi.y, m_hi.z, m_hi.w};
        BfVec8 vs, vh, vg, vr, vo;
        vs.raw = *reinterpret_cast<const uint4 *>(scale + idx);
        vh.raw = *reinterpret_cast<const uint4 *>(shift + idx);
        vg.raw = *reinterpret_cast<const uint4 *>(gate + idx);
        vr.raw = *reinterpret_cast<const uint4 *>(res + idx);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float mod = fmaf(mv[i], 1.0f + bf_to_fp(vs.elem[i]), bf_to_fp(vh.elem[i]));
            vo.elem[i] = fp_to_bf(fmaf(bf_to_fp(vg.elem[i]), silu_f(mod), bf_to_fp(vr.elem[i])));
        }
        *reinterpret_cast<uint4 *>(out + idx) = vo.raw;
    }
}

template<int Cols>
__global__ void adaln_zero_reread_vec4(const Word *__restrict__ x,
                                       const Word *__restrict__ scale,
                                       const Word *__restrict__ shift,
                                       const Word *__restrict__ gate,
                                       const Word *__restrict__ res,
                                       Word *__restrict__ out) {
    __shared__ float s_sum[4];
    __shared__ float s_sq[4];

    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 256
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const int base = row * Cols;

    float sum = 0.0f, sq = 0.0f;
    for (int col = tid * 2; col < Cols; col += 256 * 2) {
        BfVec2 vx;
        vx.raw = *reinterpret_cast<const uint32_t *>(x + base + col);
        float v0 = bf_to_fp(vx.elem[0]), v1 = bf_to_fp(vx.elem[1]);
        sum += v0 + v1;
        sq = fmaf(v1, v1, fmaf(v0, v0, sq));
    }
#pragma unroll
    for (int d = WAVE / 2; d > 0; d >>= 1) {
        sum += __shfl_xor_sync(FULL_MASK, sum, d, WAVE);
        sq += __shfl_xor_sync(FULL_MASK, sq, d, WAVE);
    }
    if (lane == 0) {
        s_sum[wave] = sum;
        s_sq[wave] = sq;
    }
    __syncthreads();

    const float inv_n = 1.0f / static_cast<float>(Cols);
    const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * inv_n;
    const float var = fmaxf(0.0f, (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * inv_n - mean * mean);
    const float inv_std = rsqrtf(var + 1e-6f);

    const volatile uint32_t *x_reread = reinterpret_cast<const volatile uint32_t *>(x + base);
    for (int p_idx = tid; p_idx < Cols / 2; p_idx += 256) {
        const int col = p_idx * 2;
        BfVec2 vx, vs, vh, vg, vr, vo;
        vx.raw = x_reread[p_idx];
        vs.raw = *reinterpret_cast<const uint32_t *>(scale + base + col);
        vh.raw = *reinterpret_cast<const uint32_t *>(shift + base + col);
        vg.raw = *reinterpret_cast<const uint32_t *>(gate + base + col);
        vr.raw = *reinterpret_cast<const uint32_t *>(res + base + col);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float normed = (bf_to_fp(vx.elem[i]) - mean) * inv_std;
            float mod = fmaf(normed, 1.0f + bf_to_fp(vs.elem[i]), bf_to_fp(vh.elem[i]));
            vo.elem[i] = fp_to_bf(fmaf(bf_to_fp(vg.elem[i]), silu_f(mod), bf_to_fp(vr.elem[i])));
        }
        *reinterpret_cast<uint32_t *>(out + base + col) = vo.raw;
    }
}

// ============================================================================
// Op 3: Numerically Stable Row Softmax [640, 3072] BF16
// ============================================================================
__global__ void op3_softmax_opt_retain(const Word *__restrict__ x, Word *__restrict__ out) {
    constexpr int Cols = 3072; // 384 uint4s across 256 threads => max 2 uint4s/thread
    __shared__ float s_max[4];
    __shared__ float s_sum[4];

    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 256
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const int base = row * Cols;

    float reg_x[2][8];
    float local_max = -INFINITY;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int col = (p * 256 + tid) * 8;
        if (col < Cols) {
            BfVec8 vx;
            vx.raw = *reinterpret_cast<const uint4 *>(x + base + col);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = bf_to_fp(vx.elem[i]);
                reg_x[p][i] = v;
                local_max = fmaxf(local_max, v);
            }
        }
    }
#pragma unroll
    for (int d = WAVE / 2; d > 0; d >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(FULL_MASK, local_max, d, WAVE));
    }
    if (lane == 0) s_max[wave] = local_max;
    __syncthreads();

    const float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));

    float local_sum = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int col = (p * 256 + tid) * 8;
        if (col < Cols) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float e = __expf(reg_x[p][i] - row_max);
                reg_x[p][i] = e;
                local_sum += e;
            }
        }
    }
#pragma unroll
    for (int d = WAVE / 2; d > 0; d >>= 1) {
        local_sum += __shfl_xor_sync(FULL_MASK, local_sum, d, WAVE);
    }
    if (lane == 0) s_sum[wave] = local_sum;
    __syncthreads();

    const float inv_sum = 1.0f / (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int col = (p * 256 + tid) * 8;
        if (col < Cols) {
            BfVec8 vo;
#pragma unroll
            for (int i = 0; i < 8; ++i) vo.elem[i] = fp_to_bf(reg_x[p][i] * inv_sum);
            *reinterpret_cast<uint4 *>(out + base + col) = vo.raw;
        }
    }
}

__global__ void op3_softmax_alt1_reread_vec16(const Word *__restrict__ x, Word *__restrict__ out) {
    constexpr int Cols = 3072;
    __shared__ float s_max[4];
    __shared__ float s_sum[4];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const int base = row * Cols;

    float m = -INFINITY, d_acc = 0.0f;
    for (int col = tid * 8; col < Cols; col += 256 * 8) {
        BfVec8 vx;
        vx.raw = *reinterpret_cast<const uint4 *>(x + base + col);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = bf_to_fp(vx.elem[i]);
            float m_new = fmaxf(m, v);
            d_acc = d_acc * __expf(m - m_new) + __expf(v - m_new);
            m = m_new;
        }
    }
#pragma unroll
    for (int delta = WAVE / 2; delta > 0; delta >>= 1) {
        float m_other = __shfl_xor_sync(FULL_MASK, m, delta, WAVE);
        float d_other = __shfl_xor_sync(FULL_MASK, d_acc, delta, WAVE);
        float m_new = fmaxf(m, m_other);
        d_acc = d_acc * __expf(m - m_new) + d_other * __expf(m_other - m_new);
        m = m_new;
    }
    if (lane == 0) {
        s_max[wave] = m;
        s_sum[wave] = d_acc;
    }
    __syncthreads();

    const float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float total_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) total_sum += s_sum[w] * __expf(s_max[w] - row_max);
    const float inv_sum = 1.0f / total_sum;

    const volatile uint4 *x_reread = reinterpret_cast<const volatile uint4 *>(x + base);
    for (int v_idx = tid; v_idx < Cols / 8; v_idx += 256) {
        BfVec8 vx, vo;
        vx.raw.x = x_reread[v_idx].x;
        vx.raw.y = x_reread[v_idx].y;
        vx.raw.z = x_reread[v_idx].z;
        vx.raw.w = x_reread[v_idx].w;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vo.elem[i] = fp_to_bf(__expf(bf_to_fp(vx.elem[i]) - row_max) * inv_sum);
        }
        *reinterpret_cast<uint4 *>(out + base + v_idx * 8) = vo.raw;
    }
}

__global__ void op3_softmax_alt2_reread_vec4(const Word *__restrict__ x, Word *__restrict__ out) {
    constexpr int Cols = 3072;
    __shared__ float s_max[4];
    __shared__ float s_sum[4];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const int base = row * Cols;

    float m = -INFINITY, d_acc = 0.0f;
    for (int col = tid * 2; col < Cols; col += 256 * 2) {
        BfVec2 vx;
        vx.raw = *reinterpret_cast<const uint32_t *>(x + base + col);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float v = bf_to_fp(vx.elem[i]);
            float m_new = fmaxf(m, v);
            d_acc = d_acc * __expf(m - m_new) + __expf(v - m_new);
            m = m_new;
        }
    }
#pragma unroll
    for (int delta = WAVE / 2; delta > 0; delta >>= 1) {
        float m_other = __shfl_xor_sync(FULL_MASK, m, delta, WAVE);
        float d_other = __shfl_xor_sync(FULL_MASK, d_acc, delta, WAVE);
        float m_new = fmaxf(m, m_other);
        d_acc = d_acc * __expf(m - m_new) + d_other * __expf(m_other - m_new);
        m = m_new;
    }
    if (lane == 0) {
        s_max[wave] = m;
        s_sum[wave] = d_acc;
    }
    __syncthreads();

    const float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float total_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) total_sum += s_sum[w] * __expf(s_max[w] - row_max);
    const float inv_sum = 1.0f / total_sum;

    const volatile uint32_t *x_reread = reinterpret_cast<const volatile uint32_t *>(x + base);
    for (int p_idx = tid; p_idx < Cols / 2; p_idx += 256) {
        BfVec2 vx, vo;
        vx.raw = x_reread[p_idx];
        vo.elem[0] = fp_to_bf(__expf(bf_to_fp(vx.elem[0]) - row_max) * inv_sum);
        vo.elem[1] = fp_to_bf(__expf(bf_to_fp(vx.elem[1]) - row_max) * inv_sum);
        *reinterpret_cast<uint32_t *>(out + base + p_idx * 2) = vo.raw;
    }
}

// ============================================================================
// Op 4: Strided QKNorm + RoPE [256, 32, 128] (Q strides=(6144, 128, 1)) BF16
// ============================================================================
__global__ void op4_qknorm_rope_opt_retain(const Word *__restrict__ q,
                                           const Word *__restrict__ cos_t,
                                           const Word *__restrict__ sin_t,
                                           const Word *__restrict__ weight,
                                           Word *__restrict__ out) {
    // grid = 1024 (256 tokens * 4 head-groups of 8), thr = 128 (8 heads * 16 lanes)
    const int tok = blockIdx.x / 4;
    const int h_base = (blockIdx.x % 4) * 8;
    const int h_local = threadIdx.x / 16; // 0..7
    const int sublane = threadIdx.x % 16; // 0..15
    const int head = h_base + h_local;
    const int col = sublane * 8;

    BfVec8 vq, vw, vc, vs, vo;
    vq.raw = *reinterpret_cast<const uint4 *>(q + tok * 6144 + head * 128 + col);
    vw.raw = *reinterpret_cast<const uint4 *>(weight + col);
    vc.raw = *reinterpret_cast<const uint4 *>(cos_t + tok * 128 + col);
    vs.raw = *reinterpret_cast<const uint4 *>(sin_t + tok * 128 + col);

    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = bf_to_fp(vq.elem[i]);
        sq = fmaf(v, v, sq);
    }
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
        sq += __shfl_xor_sync(FULL_MASK, sq, d, 16);
    }
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float h = bf_to_fp(vq.elem[i]) * inv_rms * bf_to_fp(vw.elem[i]);
        float partner = __shfl_xor_sync(FULL_MASK, h, 8, 16);
        float rot = (sublane < 8) ? -partner : partner;
        vo.elem[i] = fp_to_bf(fmaf(h, bf_to_fp(vc.elem[i]), rot * bf_to_fp(vs.elem[i])));
    }
    *reinterpret_cast<uint4 *>(out + (tok * 32 + head) * 128 + col) = vo.raw;
}

__global__ void op4_qknorm_rope_alt1_reread_vec16(const Word *__restrict__ q,
                                                  const Word *__restrict__ cos_t,
                                                  const Word *__restrict__ sin_t,
                                                  const Word *__restrict__ weight,
                                                  Word *__restrict__ out) {
    // grid = 2048 (256 tokens * 8 head-groups of 4), thr = 256 (4 waves, 1 head per wave)
    __shared__ float norm_buf[4][128];
    const int tok = blockIdx.x / 8;
    const int h_base = (blockIdx.x % 8) * 4;
    const int wave = threadIdx.x / WAVE; // 0..3
    const int lane = threadIdx.x % WAVE; // 0..63
    const int head = h_base + wave;
    const int col = lane * 8;
    const Word *q_row = q + tok * 6144 + head * 128;

    float sq = 0.0f;
    if (lane < 16) {
        BfVec8 vq;
        vq.raw = *reinterpret_cast<const uint4 *>(q_row + col);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = bf_to_fp(vq.elem[i]);
            sq = fmaf(v, v, sq);
        }
    }
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
        sq += __shfl_xor_sync(FULL_MASK, sq, d, WAVE);
    }
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);

    const volatile uint4 *q_reread = reinterpret_cast<const volatile uint4 *>(q_row);
    if (lane < 16) {
        BfVec8 vq, vw;
        vq.raw.x = q_reread[lane].x;
        vq.raw.y = q_reread[lane].y;
        vq.raw.z = q_reread[lane].z;
        vq.raw.w = q_reread[lane].w;
        vw.raw = *reinterpret_cast<const uint4 *>(weight + col);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            norm_buf[wave][col + i] = bf_to_fp(vq.elem[i]) * inv_rms * bf_to_fp(vw.elem[i]);
        }
    }
    __syncthreads();

    if (lane < 16) {
        BfVec8 vc, vs, vo;
        vc.raw = *reinterpret_cast<const uint4 *>(cos_t + tok * 128 + col);
        vs.raw = *reinterpret_cast<const uint4 *>(sin_t + tok * 128 + col);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c_idx = col + i;
            float h = norm_buf[wave][c_idx];
            float rot = (c_idx < 64) ? -norm_buf[wave][c_idx + 64] : norm_buf[wave][c_idx - 64];
            vo.elem[i] = fp_to_bf(fmaf(h, bf_to_fp(vc.elem[i]), rot * bf_to_fp(vs.elem[i])));
        }
        *reinterpret_cast<uint4 *>(out + (tok * 32 + head) * 128 + col) = vo.raw;
    }
}

__global__ void op4_qknorm_rope_alt2_reread_vec4(const Word *__restrict__ q,
                                                 const Word *__restrict__ cos_t,
                                                 const Word *__restrict__ sin_t,
                                                 const Word *__restrict__ weight,
                                                 Word *__restrict__ out) {
    __shared__ float norm_buf[4][128];
    const int tok = blockIdx.x / 8;
    const int h_base = (blockIdx.x % 8) * 4;
    const int wave = threadIdx.x / WAVE; // 0..3
    const int lane = threadIdx.x % WAVE; // 0..63 (active: 0..63 -> 128 cols at 2 BF16/lane!)
    const int head = h_base + wave;
    const int col = lane * 2;
    const Word *q_row = q + tok * 6144 + head * 128;

    BfVec2 vq0;
    vq0.raw = *reinterpret_cast<const uint32_t *>(q_row + col);
    float v0 = bf_to_fp(vq0.elem[0]), v1 = bf_to_fp(vq0.elem[1]);
    float sq = v0 * v0 + v1 * v1;
#pragma unroll
    for (int d = WAVE / 2; d > 0; d >>= 1) {
        sq += __shfl_xor_sync(FULL_MASK, sq, d, WAVE);
    }
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);

    const volatile uint32_t *q_reread = reinterpret_cast<const volatile uint32_t *>(q_row);
    BfVec2 vq, vw;
    vq.raw = q_reread[lane];
    vw.raw = *reinterpret_cast<const uint32_t *>(weight + col);
    norm_buf[wave][col] = bf_to_fp(vq.elem[0]) * inv_rms * bf_to_fp(vw.elem[0]);
    norm_buf[wave][col + 1] = bf_to_fp(vq.elem[1]) * inv_rms * bf_to_fp(vw.elem[1]);
    __syncthreads();

    BfVec2 vc, vs, vo;
    vc.raw = *reinterpret_cast<const uint32_t *>(cos_t + tok * 128 + col);
    vs.raw = *reinterpret_cast<const uint32_t *>(sin_t + tok * 128 + col);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c_idx = col + i;
        float h = norm_buf[wave][c_idx];
        float rot = (c_idx < 64) ? -norm_buf[wave][c_idx + 64] : norm_buf[wave][c_idx - 64];
        vo.elem[i] = fp_to_bf(fmaf(h, bf_to_fp(vc.elem[i]), rot * bf_to_fp(vs.elem[i])));
    }
    *reinterpret_cast<uint32_t *>(out + (tok * 32 + head) * 128 + col) = vo.raw;
}

// ============================================================================
// Op 5: MoE Router Softmax + Top-6 Combine [384, 6, 2048] BF16
// ============================================================================
__global__ void op5_moe_combine_opt_col256_vec16(const Word *__restrict__ expert_out,
                                                 const Word *__restrict__ logits,
                                                 Word *__restrict__ out) {
    // grid = 3072 (384 tokens * 8 Col-tiles of 256), thr = 128 (4 groups of 32 lanes)
    __shared__ float other_wave[256];
    const int tok = blockIdx.x / 8;
    const int col_tile = (blockIdx.x % 8) * 256;
    const int tid = threadIdx.x; // 0..127
    const int grp = tid / 32;    // 0..3 (32 uint4s = 256 BF16 cols)
    const int c_vec = tid % 32;
    const int col = col_tile + c_vec * 8;

    float probs[6], m = -INFINITY, s = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        probs[k] = bf_to_fp(logits[tok * 6 + k]);
        m = fmaxf(m, probs[k]);
    }
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        probs[k] = __expf(probs[k] - m);
        s += probs[k];
    }
    const float inv_s = 1.0f / s;

    float acc[8] = {};
    for (int k = grp; k < 6; k += 4) {
        BfVec8 vx;
        vx.raw = *reinterpret_cast<const uint4 *>(expert_out + (tok * 6 + k) * 2048 + col);
        const float w = probs[k] * inv_s;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(bf_to_fp(vx.elem[i]), w, acc[i]);
    }

    // Reduce within each 64-lane wave across grp (delta=32 combines grp 0+1 and grp 2+3)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(FULL_MASK, acc[i], 32, WAVE);
    }

    if (grp == 2) {
#pragma unroll
        for (int i = 0; i < 8; ++i) other_wave[c_vec * 8 + i] = acc[i];
    }
    __syncthreads();

    if (grp == 0) {
        BfVec8 vo;
#pragma unroll
        for (int i = 0; i < 8; ++i) vo.elem[i] = fp_to_bf(acc[i] + other_wave[c_vec * 8 + i]);
        *reinterpret_cast<uint4 *>(out + tok * 2048 + col) = vo.raw;
    }
}

__global__ void op5_moe_combine_alt1_col1024_vec16(const Word *__restrict__ expert_out,
                                                   const Word *__restrict__ logits,
                                                   Word *__restrict__ out) {
    // grid = 768 (384 * 2), thr = 256 (2 groups of 128 uint4s = 1024 cols)
    __shared__ float other_half[1024];
    const int tok = blockIdx.x / 2;
    const int col_tile = (blockIdx.x % 2) * 1024;
    const int tid = threadIdx.x; // 0..255
    const int worker = tid / 128; // 0..1
    const int c_vec = tid % 128;
    const int col = col_tile + c_vec * 8;

    float probs[6], m = -INFINITY, s = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        probs[k] = bf_to_fp(logits[tok * 6 + k]);
        m = fmaxf(m, probs[k]);
    }
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        probs[k] = __expf(probs[k] - m);
        s += probs[k];
    }
    const float inv_s = 1.0f / s;

    float acc[8] = {};
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int k = worker * 3 + j;
        BfVec8 vx;
        vx.raw = *reinterpret_cast<const uint4 *>(expert_out + (tok * 6 + k) * 2048 + col);
        const float w = probs[k] * inv_s;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(bf_to_fp(vx.elem[i]), w, acc[i]);
    }

    if (worker == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) other_half[c_vec * 8 + i] = acc[i];
    }
    __syncthreads();

    if (worker == 0) {
        BfVec8 vo;
#pragma unroll
        for (int i = 0; i < 8; ++i) vo.elem[i] = fp_to_bf(acc[i] + other_half[c_vec * 8 + i]);
        *reinterpret_cast<uint4 *>(out + tok * 2048 + col) = vo.raw;
    }
}

__global__ void op5_moe_combine_alt2_col512_vec4(const Word *__restrict__ expert_out,
                                                 const Word *__restrict__ logits,
                                                 Word *__restrict__ out) {
    // grid = 1536 (384 * 4), thr = 256 (256 uint32_t packs = 512 BF16 cols)
    const int tok = blockIdx.x / 4;
    const int col = (blockIdx.x % 4) * 512 + threadIdx.x * 2;

    float probs[6], m = -INFINITY, s = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        probs[k] = bf_to_fp(logits[tok * 6 + k]);
        m = fmaxf(m, probs[k]);
    }
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        probs[k] = __expf(probs[k] - m);
        s += probs[k];
    }
    const float inv_s = 1.0f / s;

    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        BfVec2 vx;
        vx.raw = *reinterpret_cast<const uint32_t *>(expert_out + (tok * 6 + k) * 2048 + col);
        const float w = probs[k] * inv_s;
        acc0 = fmaf(bf_to_fp(vx.elem[0]), w, acc0);
        acc1 = fmaf(bf_to_fp(vx.elem[1]), w, acc1);
    }
    BfVec2 vo;
    vo.elem[0] = fp_to_bf(acc0);
    vo.elem[1] = fp_to_bf(acc1);
    *reinterpret_cast<uint32_t *>(out + tok * 2048 + col) = vo.raw;
}

// ============================================================================
// Op 6: GQA 8:1 Decode Attention [B=8, Hq=32, Hkv=4, Skv=1536, D=128] BF16
// ============================================================================
__device__ inline Pair pack_bf4(Word a, Word b, Word c, Word d) {
    return Pair{int(unsigned(a) | (unsigned(b) << 16)),
                int(unsigned(c) | (unsigned(d) << 16))};
}

template<bool UseBsm>
__device__ inline void gqa_load_panel_32x128(const Word *src, Word *dst, int tid) {
    // 32 tokens * 128 cols = 4096 Words = 512 uint4s across 256 threads => 2 uint4s/thread
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 256;
        const int tok = idx / 16;
        const int vec = (idx % 16) ^ (tok % 16);
        Word *from = const_cast<Word *>(src + tok * 128 + vec * 8);
        if constexpr (UseBsm) {
            __builtin_mxc_ldg_b128_bsm(dst + idx * 8, from, 0, -1, true, true, false, true);
        } else {
            *reinterpret_cast<uint4 *>(dst + idx * 8) = *reinterpret_cast<const uint4 *>(from);
        }
    }
}

__device__ inline Word gqa_read_v(const Word *sv, int tok, int col) {
    const int vec = (col / 8) ^ (tok % 16);
    return sv[tok * 128 + vec * 8 + (col % 8)];
}

union GqaScores32 {
    float logits[8][32];
    unsigned prob[8][32];
};

template<int Splits, int Stages, bool UseBsm>
__global__ void op6_gqa_decode_main(const Word *__restrict__ q,
                                    const Word *__restrict__ k,
                                    const Word *__restrict__ v,
                                    float *__restrict__ workspace,
                                    Word *__restrict__ out) {
    constexpr int Panel = 32;
    constexpr int Width = 128;
    constexpr int PanelWords = Panel * Width; // 4096
    constexpr int StageWords = 2 * PanelWords; // K + V = 8192 Words = 16 KiB
    constexpr int TotalPanels = 1536 / Panel; // 48
    constexpr int PanelsPerSplit = TotalPanels / Splits;

    __shared__ __align__(16) Word kv_smem[Stages][StageWords];
    __shared__ __align__(16) GqaScores32 scores;
    __shared__ float carry_scale[8];
    __shared__ float final_denom[8];

    const int tid = threadIdx.x; // 256
    const int wave = tid / WAVE; // 0..3
    const int lane = tid % WAVE;
    const int atom_col = lane % 16;
    const int quarter = lane / 16; // 0..3

    const int bg = blockIdx.x / Splits; // 0..31 (8 batch * 4 kv_heads)
    const int split = blockIdx.x % Splits;
    const int kv_offset = (bg * 1536 + split * PanelsPerSplit * Panel) * Width;
    const Word *k_base = k + kv_offset;
    const Word *v_base = v + kv_offset;

    const int input_head = atom_col % 8;
    U4 query_reg[4];
    if (wave < 2) {
        const Word *q_row = q + (bg * 8 + input_head) * Width;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            query_reg[s] = *reinterpret_cast<const U4 *>(q_row + s * 32 + quarter * 8);
        }
    }

    if constexpr (Stages == 2) {
        gqa_load_panel_32x128<UseBsm>(k_base, kv_smem[0], tid);
        gqa_load_panel_32x128<UseBsm>(v_base, kv_smem[0] + PanelWords, tid);
    }

    Acc num[2] = {{}, {}}; // Each of the 4 waves owns 2 column tiles of 16 => 4 * 32 = 128 cols!
    float running_max = -INFINITY;
    float denom = 0.0f;

#pragma unroll 1
    for (int p = 0; p < PanelsPerSplit; ++p) {
        if constexpr (Stages == 1) {
            gqa_load_panel_32x128<UseBsm>(k_base + p * PanelWords, kv_smem[0], tid);
            gqa_load_panel_32x128<UseBsm>(v_base + p * PanelWords, kv_smem[0] + PanelWords, tid);
        }
        if constexpr (UseBsm) {
            __builtin_mxc_arrive(64);
        }
        __syncthreads();

        if constexpr (Stages == 2) {
            if (p + 1 < PanelsPerSplit) {
                const int next_off = (p + 1) * PanelWords;
                gqa_load_panel_32x128<UseBsm>(k_base + next_off, kv_smem[(p + 1) % 2], tid);
                gqa_load_panel_32x128<UseBsm>(v_base + next_off, kv_smem[(p + 1) % 2] + PanelWords, tid);
            }
        }

        const Word *sk = kv_smem[p % Stages];
        const Word *sv = sk + PanelWords;

        if (wave < 2) {
            const int tok = wave * 16 + atom_col;
            Acc dot = {};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int vec = (s * 4 + quarter) ^ (tok % 16);
                const U4 kv_vec = *reinterpret_cast<const U4 *>(sk + tok * Width + vec * 8);
                const U4 q_vec = query_reg[s];
                dot = __builtin_mxc_mma_16x16x16bf16(Pair{int(q_vec[0]), int(q_vec[1])},
                                                     Pair{int(kv_vec[0]), int(kv_vec[1])}, dot);
                dot = __builtin_mxc_mma_16x16x16bf16(Pair{int(q_vec[2]), int(q_vec[3])},
                                                     Pair{int(kv_vec[2]), int(kv_vec[3])}, dot);
            }
            if (quarter < 2) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    scores.logits[quarter * 4 + i][tok] = dot[i] * 0.08838834764831844f;
                }
            }
        }
        __syncthreads();

        // All 256 threads = 8 heads x 32 tokens
        {
            const int head = tid / 32;
            const int tok = tid % 32;
            const float sc = scores.logits[head][tok];
            float mx = sc;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(FULL_MASK, mx, d, WAVE));
            }
            mx = fmaxf(mx, running_max);
            const float old_scale = __expf(running_max - mx);
            const float prob = __expf(sc - mx);
            const Word hi = fp_to_bf(prob);
            const Word lo = fp_to_bf(prob - bf_to_fp(hi));
            scores.prob[head][tok] = unsigned(hi) | (unsigned(lo) << 16);

            float sm = prob;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                sm += __shfl_xor_sync(FULL_MASK, sm, d, WAVE);
            }
            denom = fmaf(denom, old_scale, sm);
            running_max = mx;
            if (tok == 0) {
                carry_scale[head] = old_scale;
                if (p + 1 == PanelsPerSplit) final_denom[head] = denom;
            }
        }
        __syncthreads();

        // PV across all 4 waves: each wave computes 2 fragments of 16 cols (32 cols/wave * 4 waves = 128 cols)
#pragma unroll
        for (int frag = 0; frag < 2; ++frag) {
            const int col = wave * 32 + frag * 16 + atom_col;
            Acc hi_acc = {}, lo_acc = {};
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int first = step * 16 + quarter * 4;
                const U4 parts = *reinterpret_cast<const U4 *>(&scores.prob[input_head][first]);
                const Pair p_hi = pack_bf4(Word(parts[0]), Word(parts[1]), Word(parts[2]), Word(parts[3]));
                const Pair p_lo = pack_bf4(Word(parts[0] >> 16), Word(parts[1] >> 16),
                                           Word(parts[2] >> 16), Word(parts[3] >> 16));
                const Pair vals = pack_bf4(gqa_read_v(sv, first, col),
                                           gqa_read_v(sv, first + 1, col),
                                           gqa_read_v(sv, first + 2, col),
                                           gqa_read_v(sv, first + 3, col));
                hi_acc = __builtin_mxc_mma_16x16x16bf16(p_hi, vals, hi_acc);
                lo_acc = __builtin_mxc_mma_16x16x16bf16(p_lo, vals, lo_acc);
            }
            if (quarter < 2) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    num[frag][i] = fmaf(num[frag][i], carry_scale[quarter * 4 + i], hi_acc[i] + lo_acc[i]);
                }
            }
        }

        if constexpr (Stages == 1) {
            __syncthreads();
        }
    }

    if constexpr (Splits == 1) {
        if (quarter < 2) {
#pragma unroll
            for (int frag = 0; frag < 2; ++frag) {
                const int col = wave * 32 + frag * 16 + atom_col;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int h = quarter * 4 + i;
                    out[(bg * 8 + h) * Width + col] = fp_to_bf(num[frag][i] / final_denom[h]);
                }
            }
        }
    } else {
        // Workspace layout:
        // num_buf: [256 query_heads, Splits, 128] floats
        // stats_buf: [256 query_heads, Splits, 2] floats (max, denom)
        float *num_buf = workspace;
        float *stats_buf = workspace + 256 * Splits * Width;
        if (quarter < 2) {
#pragma unroll
            for (int frag = 0; frag < 2; ++frag) {
                const int col = wave * 32 + frag * 16 + atom_col;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int qh = bg * 8 + quarter * 4 + i;
                    num_buf[(qh * Splits + split) * Width + col] = num[frag][i];
                }
            }
        }
        if (tid < 8 * 32 && (tid % 32) == 0) {
            const int h = tid / 32;
            const int qh = bg * 8 + h;
            stats_buf[(qh * Splits + split) * 2 + 0] = running_max;
            stats_buf[(qh * Splits + split) * 2 + 1] = denom;
        }
    }
}

template<int Splits>
__global__ void op6_gqa_decode_combine(const float *__restrict__ workspace,
                                       Word *__restrict__ out) {
    // grid = 256 (1 CTA per query head: 8 batch * 32 heads), thr = 256
    // 128 cols / 4 = 32 float4 vectors; 32 vectors * 8 splits = 256 threads!
    constexpr int Width = 128;
    const int qh = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int c_vec = tid % 32;  // 0..31 (4 floats each = 128 cols)
    const int split = tid / 32;  // 0..7

    const float *num_buf = workspace;
    const float *stats_buf = workspace + 256 * Splits * Width;

    float m_s = stats_buf[(qh * Splits + split) * 2 + 0];
    float d_s = stats_buf[(qh * Splits + split) * 2 + 1];

    // All splits for the same c_vec are separated by stride 32 across tid (2 waves of 64).
    // Compute global max & weighted denom across the 8 splits directly (8 scalar loads from L1):
    float g_max = -INFINITY;
#pragma unroll
    for (int s = 0; s < Splits; ++s) {
        g_max = fmaxf(g_max, stats_buf[(qh * Splits + s) * 2 + 0]);
    }
    float g_denom = 0.0f;
#pragma unroll
    for (int s = 0; s < Splits; ++s) {
        float ms = stats_buf[(qh * Splits + s) * 2 + 0];
        float ds = stats_buf[(qh * Splits + s) * 2 + 1];
        g_denom = fmaf(ds, __expf(ms - g_max), g_denom);
    }
    const float w = __expf(m_s - g_max) / g_denom;

    float4 v_num = *reinterpret_cast<const float4 *>(num_buf + (qh * Splits + split) * Width + c_vec * 4);
    v_num.x *= w;
    v_num.y *= w;
    v_num.z *= w;
    v_num.w *= w;

    __shared__ float4 s_partial[4][32]; // waves 1..3 reduce with wave 0, or 8 splits -> 2 splits per wave (delta=32)
    // Within each 64-lane wave, tid % 64 has 2 splits (tid%64 < 32 and tid%64 >= 32, separated by delta=32):
    v_num.x += __shfl_xor_sync(FULL_MASK, v_num.x, 32, WAVE);
    v_num.y += __shfl_xor_sync(FULL_MASK, v_num.y, 32, WAVE);
    v_num.z += __shfl_xor_sync(FULL_MASK, v_num.z, 32, WAVE);
    v_num.w += __shfl_xor_sync(FULL_MASK, v_num.w, 32, WAVE);

    const int wave = tid / WAVE; // 0..3
    if ((tid % WAVE) < 32) {
        s_partial[wave][c_vec] = v_num;
    }
    __syncthreads();

    if (tid < 32) {
        float4 sum4 = s_partial[0][tid];
#pragma unroll
        for (int w_idx = 1; w_idx < 4; ++w_idx) {
            sum4.x += s_partial[w_idx][tid].x;
            sum4.y += s_partial[w_idx][tid].y;
            sum4.z += s_partial[w_idx][tid].z;
            sum4.w += s_partial[w_idx][tid].w;
        }
        Word packed[4] = {fp_to_bf(sum4.x), fp_to_bf(sum4.y), fp_to_bf(sum4.z), fp_to_bf(sum4.w)};
        *reinterpret_cast<uint2 *>(out + qh * Width + tid * 4) = *reinterpret_cast<const uint2 *>(packed);
    }
}

} // namespace ex_dag_r2

extern "C" int ex_r2_launch(int op_id, int variant, int grid_x, int block_threads,
                            const void *p0, const void *p1, const void *p2,
                            const void *p3, const void *p4,
                            void *workspace, void *out, void *stream_raw) {
    using namespace ex_dag_r2;
    mcStream_t stream = static_cast<mcStream_t>(stream_raw);
    dim3 grid(grid_x, 1, 1);

    if (op_id == 1) {
        const auto *x = static_cast<const Word *>(p0);
        const auto *sc = static_cast<const Word *>(p1);
        const auto *sh = static_cast<const Word *>(p2);
        const auto *gt = static_cast<const Word *>(p3);
        const auto *rs = static_cast<const Word *>(p4);
        auto *ws = static_cast<float *>(workspace);
        auto *y = static_cast<Word *>(out);
        if (variant == 0 && grid_x == 256 && block_threads == 512) {
            adaln_zero_opt_retain<1536><<<grid, 512, 0, stream>>>(x, sc, sh, gt, rs, y);
        } else if (variant == 1 && grid_x == 256 && block_threads == 256) {
            adaln_zero_reread_vec16<1536><<<grid, 256, 0, stream>>>(x, sc, sh, gt, rs, y);
        } else if (variant == 2 && grid_x == 256 && block_threads == 256) {
            adaln_zero_mat_pass1<<<grid, 256, 0, stream>>>(x, ws);
            adaln_zero_mat_pass2<<<grid, 256, 0, stream>>>(ws, sc, sh, gt, rs, y);
        } else {
            return -10;
        }
    } else if (op_id == 2) {
        const auto *x = static_cast<const Word *>(p0);
        const auto *sc = static_cast<const Word *>(p1);
        const auto *sh = static_cast<const Word *>(p2);
        const auto *gt = static_cast<const Word *>(p3);
        const auto *rs = static_cast<const Word *>(p4);
        auto *y = static_cast<Word *>(out);
        if (variant == 0 && grid_x == 512 && block_threads == 512) {
            adaln_zero_opt_retain<4096><<<grid, 512, 0, stream>>>(x, sc, sh, gt, rs, y);
        } else if (variant == 1 && grid_x == 512 && block_threads == 256) {
            adaln_zero_reread_vec16<4096><<<grid, 256, 0, stream>>>(x, sc, sh, gt, rs, y);
        } else if (variant == 2 && grid_x == 512 && block_threads == 256) {
            adaln_zero_reread_vec4<4096><<<grid, 256, 0, stream>>>(x, sc, sh, gt, rs, y);
        } else {
            return -20;
        }
    } else if (op_id == 3) {
        const auto *x = static_cast<const Word *>(p0);
        auto *y = static_cast<Word *>(out);
        if (variant == 0 && grid_x == 640 && block_threads == 256) {
            op3_softmax_opt_retain<<<grid, 256, 0, stream>>>(x, y);
        } else if (variant == 1 && grid_x == 640 && block_threads == 256) {
            op3_softmax_alt1_reread_vec16<<<grid, 256, 0, stream>>>(x, y);
        } else if (variant == 2 && grid_x == 640 && block_threads == 256) {
            op3_softmax_alt2_reread_vec4<<<grid, 256, 0, stream>>>(x, y);
        } else {
            return -30;
        }
    } else if (op_id == 4) {
        const auto *q = static_cast<const Word *>(p0);
        const auto *cs = static_cast<const Word *>(p1);
        const auto *sn = static_cast<const Word *>(p2);
        const auto *wt = static_cast<const Word *>(p3);
        auto *y = static_cast<Word *>(out);
        if (variant == 0 && grid_x == 1024 && block_threads == 128) {
            op4_qknorm_rope_opt_retain<<<grid, 128, 0, stream>>>(q, cs, sn, wt, y);
        } else if (variant == 1 && grid_x == 2048 && block_threads == 256) {
            op4_qknorm_rope_alt1_reread_vec16<<<grid, 256, 0, stream>>>(q, cs, sn, wt, y);
        } else if (variant == 2 && grid_x == 2048 && block_threads == 256) {
            op4_qknorm_rope_alt2_reread_vec4<<<grid, 256, 0, stream>>>(q, cs, sn, wt, y);
        } else {
            return -40;
        }
    } else if (op_id == 5) {
        const auto *eo = static_cast<const Word *>(p0);
        const auto *lg = static_cast<const Word *>(p1);
        auto *y = static_cast<Word *>(out);
        if (variant == 0 && grid_x == 3072 && block_threads == 128) {
            op5_moe_combine_opt_col256_vec16<<<grid, 128, 0, stream>>>(eo, lg, y);
        } else if (variant == 1 && grid_x == 768 && block_threads == 256) {
            op5_moe_combine_alt1_col1024_vec16<<<grid, 256, 0, stream>>>(eo, lg, y);
        } else if (variant == 2 && grid_x == 1536 && block_threads == 256) {
            op5_moe_combine_alt2_col512_vec4<<<grid, 256, 0, stream>>>(eo, lg, y);
        } else {
            return -50;
        }
    } else if (op_id == 6) {
        const auto *q = static_cast<const Word *>(p0);
        const auto *k = static_cast<const Word *>(p1);
        const auto *v = static_cast<const Word *>(p2);
        auto *ws = static_cast<float *>(workspace);
        auto *y = static_cast<Word *>(out);
        if (variant == 0 && grid_x == 256 && block_threads == 256) {
            op6_gqa_decode_main<8, 2, true><<<grid, 256, 0, stream>>>(q, k, v, ws, y);
            op6_gqa_decode_combine<8><<<grid, 256, 0, stream>>>(ws, y);
        } else if (variant == 1 && grid_x == 32 && block_threads == 256) {
            op6_gqa_decode_main<1, 2, true><<<grid, 256, 0, stream>>>(q, k, v, ws, y);
        } else if (variant == 2 && grid_x == 256 && block_threads == 256) {
            op6_gqa_decode_main<8, 1, false><<<grid, 256, 0, stream>>>(q, k, v, ws, y);
            op6_gqa_decode_combine<8><<<grid, 256, 0, stream>>>(ws, y);
        } else {
            return -60;
        }
    } else {
        return -99;
    }

    return static_cast<int>(mcGetLastError());
}
