#include <mc_runtime.h>
#include <common/maca_bfloat16.h>
#include <cmath>
#include <cstdint>

namespace ex_dag_r1 {

using Word = uint16_t;
using Pair = int __attribute__((ext_vector_type(2)));
using Acc = float __attribute__((ext_vector_type(4)));
constexpr int WAVE = 64;
constexpr unsigned long long FULL_MASK = 0xffffffffffffffffULL;

union BfVec8 {
    uint4 raw;
    Word elem[8];
};

union BfVec4 {
    uint2 raw;
    Word elem[4];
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

__device__ inline float geglu_point(float xv, float gv, float rv) {
    float z = 0.7978845608028654f * (gv + 0.044715f * gv * gv * gv);
    return 0.5f * gv * (1.0f + tanhf(z)) * xv + rv;
}

// ============================================================================
// Op 1: Fused GeGLU + Residual [448, 3584] BF16 (N = 1,605,632)
// ============================================================================
__global__ void op1_geglu_opt_vec16(const Word *__restrict__ x,
                                    const Word *__restrict__ gate,
                                    const Word *__restrict__ res,
                                    Word *__restrict__ out) {
    const int base = (blockIdx.x * 128 + threadIdx.x) * 8;
    BfVec8 vx, vg, vr, vo;
    vx.raw = *reinterpret_cast<const uint4 *>(x + base);
    vg.raw = *reinterpret_cast<const uint4 *>(gate + base);
    vr.raw = *reinterpret_cast<const uint4 *>(res + base);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vo.elem[i] = fp_to_bf(geglu_point(bf_to_fp(vx.elem[i]), bf_to_fp(vg.elem[i]), bf_to_fp(vr.elem[i])));
    }
    *reinterpret_cast<uint4 *>(out + base) = vo.raw;
}

__global__ void op1_geglu_alt1_vec4(const Word *__restrict__ x,
                                    const Word *__restrict__ gate,
                                    const Word *__restrict__ res,
                                    Word *__restrict__ out) {
    const int block_base = blockIdx.x * 1024;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = block_base + pass * 512 + threadIdx.x * 2;
        BfVec2 vx, vg, vr, vo;
        vx.raw = *reinterpret_cast<const uint32_t *>(x + idx);
        vg.raw = *reinterpret_cast<const uint32_t *>(gate + idx);
        vr.raw = *reinterpret_cast<const uint32_t *>(res + idx);
        vo.elem[0] = fp_to_bf(geglu_point(bf_to_fp(vx.elem[0]), bf_to_fp(vg.elem[0]), bf_to_fp(vr.elem[0])));
        vo.elem[1] = fp_to_bf(geglu_point(bf_to_fp(vx.elem[1]), bf_to_fp(vg.elem[1]), bf_to_fp(vr.elem[1])));
        *reinterpret_cast<uint32_t *>(out + idx) = vo.raw;
    }
}

__global__ void op1_geglu_alt2_vec2(const Word *__restrict__ x,
                                    const Word *__restrict__ gate,
                                    const Word *__restrict__ res,
                                    Word *__restrict__ out) {
    const int block_base = blockIdx.x * 1024;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = block_base + pass * 512 + threadIdx.x;
        out[idx] = fp_to_bf(geglu_point(bf_to_fp(x[idx]), bf_to_fp(gate[idx]), bf_to_fp(res[idx])));
    }
}

// ============================================================================
// Op 2: Strided View LayerNorm [384, 2560] (X row_stride=3072, Out stride=2560) BF16
// ============================================================================
__global__ void op2_strided_ln_opt_retain(const Word *__restrict__ x,
                                          const Word *__restrict__ gamma,
                                          const Word *__restrict__ beta,
                                          Word *__restrict__ out) {
    constexpr int Cols = 2560;
    constexpr int InStride = 3072;
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const int col = tid * 8;

    float reg_x[8];
    float sum = 0.0f, sq = 0.0f;
    if (col < Cols) {
        BfVec8 vx;
        vx.raw = *reinterpret_cast<const uint4 *>(x + row * InStride + col);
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
    const float mean = total_sum * (1.0f / 2560.0f);
    const float var = fmaxf(0.0f, total_sq * (1.0f / 2560.0f) - mean * mean);
    const float inv_std = rsqrtf(var + 1e-5f);

    if (col < Cols) {
        BfVec8 vg, vb, vo;
        vg.raw = *reinterpret_cast<const uint4 *>(gamma + col);
        vb.raw = *reinterpret_cast<const uint4 *>(beta + col);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float norm = (reg_x[i] - mean) * inv_std;
            vo.elem[i] = fp_to_bf(fmaf(norm, bf_to_fp(vg.elem[i]), bf_to_fp(vb.elem[i])));
        }
        *reinterpret_cast<uint4 *>(out + row * Cols + col) = vo.raw;
    }
}

__global__ void op2_strided_ln_alt1_reread_vec16(const Word *__restrict__ x,
                                                 const Word *__restrict__ gamma,
                                                 const Word *__restrict__ beta,
                                                 Word *__restrict__ out) {
    constexpr int Cols = 2560;
    constexpr int InStride = 3072;
    __shared__ float s_sum[4];
    __shared__ float s_sq[4];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const Word *row_in = x + row * InStride;

    float sum = 0.0f, sq = 0.0f;
    for (int col = tid * 8; col < Cols; col += 256 * 8) {
        BfVec8 vx;
        vx.raw = *reinterpret_cast<const uint4 *>(row_in + col);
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

    float total_sum = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    float total_sq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
    const float mean = total_sum * (1.0f / 2560.0f);
    const float var = fmaxf(0.0f, total_sq * (1.0f / 2560.0f) - mean * mean);
    const float inv_std = rsqrtf(var + 1e-5f);

    asm volatile("" ::: "memory");
    const volatile uint4 *row_in_reread = reinterpret_cast<const volatile uint4 *>(row_in);
    for (int v_idx = tid; v_idx < Cols / 8; v_idx += 256) {
        const int col = v_idx * 8;
        BfVec8 vx, vg, vb, vo;
        uint4 raw_in;
        raw_in.x = row_in_reread[v_idx].x;
        raw_in.y = row_in_reread[v_idx].y;
        raw_in.z = row_in_reread[v_idx].z;
        raw_in.w = row_in_reread[v_idx].w;
        vx.raw = raw_in;
        vg.raw = *reinterpret_cast<const uint4 *>(gamma + col);
        vb.raw = *reinterpret_cast<const uint4 *>(beta + col);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float norm = (bf_to_fp(vx.elem[i]) - mean) * inv_std;
            vo.elem[i] = fp_to_bf(fmaf(norm, bf_to_fp(vg.elem[i]), bf_to_fp(vb.elem[i])));
        }
        *reinterpret_cast<uint4 *>(out + row * Cols + col) = vo.raw;
    }
}

__global__ void op2_strided_ln_alt2_reread_vec4(const Word *__restrict__ x,
                                                const Word *__restrict__ gamma,
                                                const Word *__restrict__ beta,
                                                Word *__restrict__ out) {
    constexpr int Cols = 2560;
    constexpr int InStride = 3072;
    __shared__ float s_sum[4];
    __shared__ float s_sq[4];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const Word *row_in = x + row * InStride;

    float sum = 0.0f, sq = 0.0f;
    for (int col = tid * 2; col < Cols; col += 256 * 2) {
        BfVec2 vx;
        vx.raw = *reinterpret_cast<const uint32_t *>(row_in + col);
        float v0 = bf_to_fp(vx.elem[0]);
        float v1 = bf_to_fp(vx.elem[1]);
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

    float total_sum = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    float total_sq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
    const float mean = total_sum * (1.0f / 2560.0f);
    const float var = fmaxf(0.0f, total_sq * (1.0f / 2560.0f) - mean * mean);
    const float inv_std = rsqrtf(var + 1e-5f);

    const volatile uint32_t *row_in_reread = reinterpret_cast<const volatile uint32_t *>(row_in);
    for (int p_idx = tid; p_idx < Cols / 2; p_idx += 256) {
        const int col = p_idx * 2;
        BfVec2 vx, vg, vb, vo;
        vx.raw = row_in_reread[p_idx];
        vg.raw = *reinterpret_cast<const uint32_t *>(gamma + col);
        vb.raw = *reinterpret_cast<const uint32_t *>(beta + col);
        vo.elem[0] = fp_to_bf(fmaf((bf_to_fp(vx.elem[0]) - mean) * inv_std, bf_to_fp(vg.elem[0]), bf_to_fp(vb.elem[0])));
        vo.elem[1] = fp_to_bf(fmaf((bf_to_fp(vx.elem[1]) - mean) * inv_std, bf_to_fp(vg.elem[1]), bf_to_fp(vb.elem[1])));
        *reinterpret_cast<uint32_t *>(out + row * Cols + col) = vo.raw;
    }
}

// ============================================================================
// Op 3: Long-Row FP32 RMSNorm [24, 24576] FP32
// ============================================================================
__global__ void op3_rmsnorm_opt_splitk_part(const float *__restrict__ x,
                                            float *__restrict__ partial_sq) {
    constexpr int Cols = 24576;
    constexpr int Splits = 8;
    constexpr int Slice = Cols / Splits; // 3072 floats = 768 float4s
    __shared__ float s_sq[8];

    const int row = blockIdx.x / Splits;
    const int split = blockIdx.x % Splits;
    const int tid = threadIdx.x;
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const float *base = x + row * Cols + split * Slice;

    float sq = 0.0f;
    for (int v = tid; v < Slice / 4; v += 512) {
        float4 vx = reinterpret_cast<const float4 *>(base)[v];
        sq = fmaf(vx.x, vx.x, sq);
        sq = fmaf(vx.y, vx.y, sq);
        sq = fmaf(vx.z, vx.z, sq);
        sq = fmaf(vx.w, vx.w, sq);
    }
#pragma unroll
    for (int d = WAVE / 2; d > 0; d >>= 1) {
        sq += __shfl_xor_sync(FULL_MASK, sq, d, WAVE);
    }
    if (lane == 0) s_sq[wave] = sq;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += s_sq[w];
        partial_sq[row * Splits + split] = total;
    }
}

__global__ void op3_rmsnorm_opt_splitk_apply(const float *__restrict__ x,
                                             const float *__restrict__ gamma,
                                             const float *__restrict__ partial_sq,
                                             float *__restrict__ out) {
    constexpr int Cols = 24576;
    constexpr int Splits = 8;
    constexpr int Slice = Cols / Splits;

    const int row = blockIdx.x / Splits;
    const int split = blockIdx.x % Splits;
    const int tid = threadIdx.x;

    float total_sq = 0.0f;
#pragma unroll
    for (int s = 0; s < Splits; ++s) {
        total_sq += partial_sq[row * Splits + s];
    }
    const float inv_rms = rsqrtf(total_sq * (1.0f / 24576.0f) + 1e-6f);

    const int col_offset = split * Slice;
    const float *in_ptr = x + row * Cols + col_offset;
    const float *g_ptr = gamma + col_offset;
    float *out_ptr = out + row * Cols + col_offset;

    for (int v = tid; v < Slice / 4; v += 512) {
        float4 vx = reinterpret_cast<const float4 *>(in_ptr)[v];
        float4 vg = reinterpret_cast<const float4 *>(g_ptr)[v];
        float4 vo;
        vo.x = vx.x * inv_rms * vg.x;
        vo.y = vx.y * inv_rms * vg.y;
        vo.z = vx.z * inv_rms * vg.z;
        vo.w = vx.w * inv_rms * vg.w;
        reinterpret_cast<float4 *>(out_ptr)[v] = vo;
    }
}

__global__ void op3_rmsnorm_alt1_retain_1cta(const float *__restrict__ x,
                                             const float *__restrict__ gamma,
                                             float *__restrict__ out) {
    constexpr int Cols = 24576;
    __shared__ float s_sq[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const float *row_in = x + row * Cols;
    float *row_out = out + row * Cols;

    float4 reg_x[12];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        float4 vx = reinterpret_cast<const float4 *>(row_in)[k * 512 + tid];
        reg_x[k] = vx;
        sq = fmaf(vx.x, vx.x, sq);
        sq = fmaf(vx.y, vx.y, sq);
        sq = fmaf(vx.z, vx.z, sq);
        sq = fmaf(vx.w, vx.w, sq);
    }
#pragma unroll
    for (int d = WAVE / 2; d > 0; d >>= 1) {
        sq += __shfl_xor_sync(FULL_MASK, sq, d, WAVE);
    }
    if (lane == 0) s_sq[wave] = sq;
    __syncthreads();

    float total_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total_sq += s_sq[w];
    const float inv_rms = rsqrtf(total_sq * (1.0f / 24576.0f) + 1e-6f);

#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int v_idx = k * 512 + tid;
        float4 vg = reinterpret_cast<const float4 *>(gamma)[v_idx];
        float4 vo;
        vo.x = reg_x[k].x * inv_rms * vg.x;
        vo.y = reg_x[k].y * inv_rms * vg.y;
        vo.z = reg_x[k].z * inv_rms * vg.z;
        vo.w = reg_x[k].w * inv_rms * vg.w;
        reinterpret_cast<float4 *>(row_out)[v_idx] = vo;
    }
}

__global__ void op3_rmsnorm_alt2_reread_vec4(const float *__restrict__ x,
                                             const float *__restrict__ gamma,
                                             float *__restrict__ out) {
    constexpr int Cols = 24576;
    __shared__ float s_sq[4];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const float *row_in = x + row * Cols;
    float *row_out = out + row * Cols;

    float sq = 0.0f;
    for (int col = tid; col < Cols; col += 256) {
        float v = row_in[col];
        sq = fmaf(v, v, sq);
    }
#pragma unroll
    for (int d = WAVE / 2; d > 0; d >>= 1) {
        sq += __shfl_xor_sync(FULL_MASK, sq, d, WAVE);
    }
    if (lane == 0) s_sq[wave] = sq;
    __syncthreads();

    const float total_sq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
    const float inv_rms = rsqrtf(total_sq * (1.0f / 24576.0f) + 1e-6f);

    const volatile float *row_in_reread = row_in;
    for (int col = tid; col < Cols; col += 256) {
        row_out[col] = row_in_reread[col] * inv_rms * gamma[col];
    }
}

// ============================================================================
// Op 4: 2D Matrix Transpose [1536, 2048] FP32
// Src shape=(1536, 2048) strides=(1, 1536); Dst shape=(1536, 2048) strides=(2048, 1)
// ============================================================================
__global__ void op4_transpose_opt_smem32(const float *__restrict__ src,
                                         float *__restrict__ dst) {
    constexpr int Rows = 1536, Cols = 2048;
    __shared__ float tile[32][33];

    const int r0 = (blockIdx.x % 48) * 32;
    const int c0 = (blockIdx.x / 48) * 32;
    const int tid = threadIdx.x; // 0..127

    const int lr_in = tid % 32;
    const int lc_in = tid / 32; // 0..3
#pragma unroll
    for (int s = 0; s < 32; s += 4) {
        tile[lc_in + s][lr_in] = src[(r0 + lr_in) + (c0 + lc_in + s) * Rows];
    }
    __syncthreads();

    const int lc_out = tid % 32;
    const int lr_out = tid / 32; // 0..3
#pragma unroll
    for (int s = 0; s < 32; s += 4) {
        dst[(r0 + lr_out + s) * Cols + (c0 + lc_out)] = tile[lc_out][lr_out + s];
    }
}

__global__ void op4_transpose_alt1_smem16(const float *__restrict__ src,
                                          float *__restrict__ dst) {
    constexpr int Rows = 1536, Cols = 2048;
    __shared__ float tile[16][17];

    const int r0 = (blockIdx.x % 96) * 16;
    const int c0 = (blockIdx.x / 96) * 16;
    const int tid = threadIdx.x; // 0..255
    const int lr = tid % 16;
    const int lc = tid / 16;

    tile[lc][lr] = src[(r0 + lr) + (c0 + lc) * Rows];
    __syncthreads();
    dst[(r0 + lc) * Cols + (c0 + lr)] = tile[lr][lc];
}

__global__ void op4_transpose_alt2_plain(const float *__restrict__ src,
                                         float *__restrict__ dst) {
    constexpr int Rows = 1536, Cols = 2048;
    const int r0 = (blockIdx.x % 48) * 32;
    const int c0 = (blockIdx.x / 48) * 32;
    const int tid = threadIdx.x; // 0..127
    const int lc = tid % 32;
    const int lr_base = tid / 32;

#pragma unroll
    for (int s = 0; s < 32; s += 4) {
        const int r = r0 + lr_base + s;
        const int c = c0 + lc;
        dst[r * Cols + c] = src[r + c * Rows];
    }
}

// ============================================================================
// Op 5: EmbeddingBag Sum Pooling [640, 16, 256] table=[32768, 256] BF16
// ============================================================================
__global__ void op5_emb_bag_opt_d64_vec16(const int32_t *__restrict__ indices,
                                          const Word *__restrict__ table,
                                          Word *__restrict__ out) {
    // grid=2560 (640 queries * 4 D-tiles of 64), thr=128 (2 waves of 64)
    // Each wave covers 32 BF16 cols (4 uint4 vectors) x 16 bag items = 64 lanes.
    const int q = blockIdx.x / 4;
    const int d_tile = (blockIdx.x % 4) * 64;
    const int wave = threadIdx.x / WAVE;
    const int lane = threadIdx.x % WAVE;
    const int d_vec = lane % 4;
    const int l = lane / 4; // 0..15

    const int row_idx = indices[q * 16 + l];
    const int col = d_tile + wave * 32 + d_vec * 8;
    BfVec8 vt;
    vt.raw = *reinterpret_cast<const uint4 *>(table + row_idx * 256 + col);

    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = bf_to_fp(vt.elem[i]);

#pragma unroll
    for (int delta = 32; delta >= 4; delta >>= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(FULL_MASK, acc[i], delta, WAVE);
        }
    }

    if (l == 0) {
        BfVec8 vo;
#pragma unroll
        for (int i = 0; i < 8; ++i) vo.elem[i] = fp_to_bf(acc[i]);
        *reinterpret_cast<uint4 *>(out + q * 256 + col) = vo.raw;
    }
}

__global__ void op5_emb_bag_alt1_d256_vec8(const int32_t *__restrict__ indices,
                                           const Word *__restrict__ table,
                                           Word *__restrict__ out) {
    // grid=640, thr=256 (4 waves), vec=8B (4 BF16/load): 64 vectors of 4 BF16 across 4 waves => 16 vectors/wave, 4 bag groups/wave
    const int q = blockIdx.x;
    const int wave = threadIdx.x / WAVE;
    const int lane = threadIdx.x % WAVE;
    const int d_vec = lane % 16;
    const int l_grp = lane / 16; // 0..3
    const int col = wave * 64 + d_vec * 4;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int row_idx = indices[q * 16 + l_grp + step * 4];
        BfVec4 vt;
        vt.raw = *reinterpret_cast<const uint2 *>(table + row_idx * 256 + col);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += bf_to_fp(vt.elem[i]);
    }

#pragma unroll
    for (int delta = 32; delta >= 16; delta >>= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] += __shfl_xor_sync(FULL_MASK, acc[i], delta, WAVE);
        }
    }

    if (l_grp == 0) {
        BfVec4 vo;
#pragma unroll
        for (int i = 0; i < 4; ++i) vo.elem[i] = fp_to_bf(acc[i]);
        *reinterpret_cast<uint2 *>(out + q * 256 + col) = vo.raw;
    }
}

__global__ void op5_emb_bag_alt2_d256_vec4(const int32_t *__restrict__ indices,
                                           const Word *__restrict__ table,
                                           Word *__restrict__ out) {
    // grid=640, thr=256 (4 waves), vec=4B (2 BF16/load): 128 vectors of 2 BF16 => 32 vectors/wave, 2 bag groups/wave
    const int q = blockIdx.x;
    const int wave = threadIdx.x / WAVE;
    const int lane = threadIdx.x % WAVE;
    const int d_vec = lane % 32;
    const int l_grp = lane / 32; // 0..1
    const int col = wave * 64 + d_vec * 2;

    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int row_idx = indices[q * 16 + l_grp + step * 2];
        BfVec2 vt;
        vt.raw = *reinterpret_cast<const uint32_t *>(table + row_idx * 256 + col);
        acc0 += bf_to_fp(vt.elem[0]);
        acc1 += bf_to_fp(vt.elem[1]);
    }

    acc0 += __shfl_xor_sync(FULL_MASK, acc0, 32, WAVE);
    acc1 += __shfl_xor_sync(FULL_MASK, acc1, 32, WAVE);

    if (l_grp == 0) {
        BfVec2 vo;
        vo.elem[0] = fp_to_bf(acc0);
        vo.elem[1] = fp_to_bf(acc1);
        *reinterpret_cast<uint32_t *>(out + q * 256 + col) = vo.raw;
    }
}

// ============================================================================
// Op 6: Dense BF16 GEMM [768, 2048, 2048] (C[M,N] = A[M,K] @ B[N,K]^T)
// ============================================================================
template<int Rows, int Depth, int Threads, bool UseBsm>
__device__ inline void gemm_load_panel(const Word *src, Word *dst, int k0, int k_stride) {
    constexpr int Vecs = Depth / 8;
#pragma unroll
    for (int i = threadIdx.x; i < Rows * Vecs; i += Threads) {
        const int r = i / Vecs;
        const int src_vec = (i % Vecs) ^ (r % Vecs);
        Word *from = const_cast<Word *>(src + r * k_stride + k0 + src_vec * 8);
        if constexpr (UseBsm) {
            __builtin_mxc_ldg_b128_bsm(dst + i * 8, from, 0, -1, true, true, false, true);
        } else {
            *reinterpret_cast<uint4 *>(dst + i * 8) = *reinterpret_cast<const uint4 *>(from);
        }
    }
}

template<int Depth>
__device__ inline Pair gemm_operand(const Word *panel, int row, int k) {
    constexpr int Vecs = Depth / 8;
    const int vec = (k / 8) ^ (row % Vecs);
    return *reinterpret_cast<const Pair *>(panel + row * Depth + vec * 8 + (k % 8));
}

template<int M, int N, int K, int TM, int TN, int TK, int Threads, int GroupM, int WaveRows, int WaveCols>
__global__ void op6_gemm_opt_ldgsts_s2(const Word *__restrict__ a,
                                       const Word *__restrict__ b,
                                       Word *__restrict__ c) {
    constexpr int Waves = Threads / WAVE;
    constexpr int FragM = (TM / 16) / WaveRows;
    constexpr int FragN = (TN / 16) / WaveCols;
    static_assert(WaveRows * WaveCols == Waves, "Wave grid mismatch");
    constexpr int Vecs = TK / 8;
    static_assert(TM * Vecs == Threads && TN * Vecs == Threads, "1 uint4 per thread");
    constexpr int SlotWords = (TM + TN) * TK;
    constexpr int Trips = K / TK;

    __shared__ __align__(16) Word smem[2 * SlotWords];

    const int mb = M / TM;
    const int nb = N / TN;
    const int group_start = (blockIdx.x / (GroupM * nb)) * GroupM;
    const int group_rows = (mb - group_start < GroupM) ? (mb - group_start) : GroupM;
    const int pos = blockIdx.x % (GroupM * nb);
    const int m0 = (group_start + (pos % group_rows)) * TM;
    const int n0 = (pos / group_rows) * TN;

    const int tid = threadIdx.x;
    const int r_ld = tid / Vecs;
    const int src_vec = (tid % Vecs) ^ (r_ld % Vecs);

    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const int atom = lane % 16;
    const int quarter = lane / 16;
    const int wm = wave / WaveCols;
    const int wn = wave % WaveCols;

    const Word *a_row_ptr = a + (m0 + r_ld) * K + src_vec * 8;
    const Word *b_row_ptr = b + (n0 + r_ld) * K + src_vec * 8;

    Acc acc[FragM][FragN];
#pragma unroll
    for (int fm = 0; fm < FragM; ++fm) {
#pragma unroll
        for (int fn = 0; fn < FragN; ++fn) {
            acc[fm][fn] = {};
        }
    }

    // Prologue: load trip 0 into smem[0]
    *reinterpret_cast<uint4 *>(smem + tid * 8) = *reinterpret_cast<const uint4 *>(a_row_ptr);
    *reinterpret_cast<uint4 *>(smem + TM * TK + tid * 8) = *reinterpret_cast<const uint4 *>(b_row_ptr);
    __syncthreads();

#pragma unroll 1
    for (int t = 0; t < Trips; ++t) {
        uint4 next_a = {}, next_b = {};
        if (t + 1 < Trips) {
            const int next_k = (t + 1) * TK;
            next_a = *reinterpret_cast<const uint4 *>(a_row_ptr + next_k);
            next_b = *reinterpret_cast<const uint4 *>(b_row_ptr + next_k);
        }

        const Word *slot_a = smem + (t % 2) * SlotWords;
        const Word *slot_b = slot_a + TM * TK;

#pragma unroll
        for (int kk = 0; kk < TK; kk += 16) {
            const int subk = kk + quarter * 4;
            Pair a_frag[FragM];
            Pair b_frag[FragN];
#pragma unroll
            for (int fm = 0; fm < FragM; ++fm) {
                a_frag[fm] = gemm_operand<TK>(slot_a, (wm * FragM + fm) * 16 + atom, subk);
            }
#pragma unroll
            for (int fn = 0; fn < FragN; ++fn) {
                b_frag[fn] = gemm_operand<TK>(slot_b, (wn * FragN + fn) * 16 + atom, subk);
            }
#pragma unroll
            for (int fm = 0; fm < FragM; ++fm) {
#pragma unroll
                for (int fn = 0; fn < FragN; ++fn) {
                    acc[fm][fn] = __builtin_mxc_mma_16x16x16bf16(a_frag[fm], b_frag[fn], acc[fm][fn]);
                }
            }
        }

        if (t + 1 < Trips) {
            Word *next_slot = smem + ((t + 1) % 2) * SlotWords;
            *reinterpret_cast<uint4 *>(next_slot + tid * 8) = next_a;
            *reinterpret_cast<uint4 *>(next_slot + TM * TK + tid * 8) = next_b;
            __syncthreads();
        }
    }

#pragma unroll
    for (int fm = 0; fm < FragM; ++fm) {
        const int row_base = m0 + (wm * FragM + fm) * 16 + quarter * 4;
#pragma unroll
        for (int fn = 0; fn < FragN; ++fn) {
            const int col = n0 + (wn * FragN + fn) * 16 + atom;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                c[(row_base + h) * N + col] = fp_to_bf(acc[fm][fn][h]);
            }
        }
    }
}

template<int M, int N, int K, int TM, int TN, int TK, int Threads, int Stages, int GroupM,
         int WaveRows, int WaveCols, bool UseBsm>
__global__ void op6_gemm_tiled_mma(const Word *__restrict__ a,
                                   const Word *__restrict__ b,
                                   Word *__restrict__ c) {
    constexpr int Waves = Threads / WAVE;
    constexpr int FragM = (TM / 16) / WaveRows;
    constexpr int FragN = (TN / 16) / WaveCols;
    static_assert(WaveRows * WaveCols == Waves, "Wave grid mismatch");
    constexpr int SlotWords = (TM + TN) * TK;
    constexpr int Trips = K / TK;

    __shared__ __align__(16) Word smem[Stages * SlotWords];

    const int mb = M / TM;
    const int nb = N / TN;
    const int group_start = (blockIdx.x / (GroupM * nb)) * GroupM;
    const int group_rows = (mb - group_start < GroupM) ? (mb - group_start) : GroupM;
    const int pos = blockIdx.x % (GroupM * nb);
    const int m0 = (group_start + (pos % group_rows)) * TM;
    const int n0 = (pos / group_rows) * TN;

    const int wave = threadIdx.x / WAVE;
    const int lane = threadIdx.x % WAVE;
    const int atom = lane % 16;
    const int quarter = lane / 16;
    const int wm = wave / WaveCols;
    const int wn = wave % WaveCols;

    const Word *a_tile_base = a + m0 * K;
    const Word *b_tile_base = b + n0 * K;

    auto issue_stage = [&](int trip) {
        Word *slot = smem + (trip % Stages) * SlotWords;
        gemm_load_panel<TM, TK, Threads, UseBsm>(a_tile_base, slot, trip * TK, K);
        gemm_load_panel<TN, TK, Threads, UseBsm>(b_tile_base, slot + TM * TK, trip * TK, K);
    };

    Acc acc[FragM][FragN];
#pragma unroll
    for (int fm = 0; fm < FragM; ++fm) {
#pragma unroll
        for (int fn = 0; fn < FragN; ++fn) {
            acc[fm][fn] = {};
        }
    }

    if constexpr (Stages == 2) {
        issue_stage(0);
    }

#pragma unroll 1
    for (int t = 0; t < Trips; ++t) {
        if constexpr (Stages == 1) {
            issue_stage(t);
        }
        if constexpr (UseBsm) {
            __builtin_mxc_arrive(64);
        }
        __syncthreads();

        if constexpr (Stages == 2) {
            if (t + 1 < Trips) {
                issue_stage(t + 1);
            }
        }

        const Word *slot_a = smem + (t % Stages) * SlotWords;
        const Word *slot_b = slot_a + TM * TK;

#pragma unroll
        for (int kk = 0; kk < TK; kk += 16) {
            const int subk = kk + quarter * 4;
            Pair a_frag[FragM];
            Pair b_frag[FragN];
#pragma unroll
            for (int fm = 0; fm < FragM; ++fm) {
                a_frag[fm] = gemm_operand<TK>(slot_a, (wm * FragM + fm) * 16 + atom, subk);
            }
#pragma unroll
            for (int fn = 0; fn < FragN; ++fn) {
                b_frag[fn] = gemm_operand<TK>(slot_b, (wn * FragN + fn) * 16 + atom, subk);
            }
#pragma unroll
            for (int fm = 0; fm < FragM; ++fm) {
#pragma unroll
                for (int fn = 0; fn < FragN; ++fn) {
                    acc[fm][fn] = __builtin_mxc_mma_16x16x16bf16(a_frag[fm], b_frag[fn], acc[fm][fn]);
                }
            }
        }

        if constexpr (Stages == 1) {
            __syncthreads();
        }
    }

#pragma unroll
    for (int fm = 0; fm < FragM; ++fm) {
        const int row_base = m0 + (wm * FragM + fm) * 16 + quarter * 4;
#pragma unroll
        for (int fn = 0; fn < FragN; ++fn) {
            const int col = n0 + (wn * FragN + fn) * 16 + atom;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                c[(row_base + h) * N + col] = fp_to_bf(acc[fm][fn][h]);
            }
        }
    }
}

} // namespace ex_dag_r1

extern "C" int ex_r1_launch(int op_id, int variant, int grid_x, int block_threads,
                            const void *p0, const void *p1, const void *p2,
                            void *workspace, void *out, void *stream_raw) {
    using namespace ex_dag_r1;
    mcStream_t stream = static_cast<mcStream_t>(stream_raw);
    dim3 grid(grid_x, 1, 1);

    if (op_id == 1) {
        const auto *x = static_cast<const Word *>(p0);
        const auto *gate = static_cast<const Word *>(p1);
        const auto *res = static_cast<const Word *>(p2);
        auto *y = static_cast<Word *>(out);
        if (variant == 0 && grid_x == 1568 && block_threads == 128) {
            op1_geglu_opt_vec16<<<grid, 128, 0, stream>>>(x, gate, res, y);
        } else if (variant == 1 && grid_x == 1568 && block_threads == 256) {
            op1_geglu_alt1_vec4<<<grid, 256, 0, stream>>>(x, gate, res, y);
        } else if (variant == 2 && grid_x == 1568 && block_threads == 512) {
            op1_geglu_alt2_vec2<<<grid, 512, 0, stream>>>(x, gate, res, y);
        } else {
            return -10;
        }
    } else if (op_id == 2) {
        const auto *x = static_cast<const Word *>(p0);
        const auto *gamma = static_cast<const Word *>(p1);
        const auto *beta = static_cast<const Word *>(p2);
        auto *y = static_cast<Word *>(out);
        if (variant == 0 && grid_x == 384 && block_threads == 512) {
            op2_strided_ln_opt_retain<<<grid, 512, 0, stream>>>(x, gamma, beta, y);
        } else if (variant == 1 && grid_x == 384 && block_threads == 256) {
            op2_strided_ln_alt1_reread_vec16<<<grid, 256, 0, stream>>>(x, gamma, beta, y);
        } else if (variant == 2 && grid_x == 384 && block_threads == 256) {
            op2_strided_ln_alt2_reread_vec4<<<grid, 256, 0, stream>>>(x, gamma, beta, y);
        } else {
            return -20;
        }
    } else if (op_id == 3) {
        const auto *x = static_cast<const float *>(p0);
        const auto *gamma = static_cast<const float *>(p1);
        auto *ws = static_cast<float *>(workspace);
        auto *y = static_cast<float *>(out);
        if (variant == 0 && grid_x == 192 && block_threads == 512) {
            op3_rmsnorm_opt_splitk_part<<<grid, 512, 0, stream>>>(x, ws);
            op3_rmsnorm_opt_splitk_apply<<<grid, 512, 0, stream>>>(x, gamma, ws, y);
        } else if (variant == 1 && grid_x == 24 && block_threads == 512) {
            op3_rmsnorm_alt1_retain_1cta<<<grid, 512, 0, stream>>>(x, gamma, y);
        } else if (variant == 2 && grid_x == 24 && block_threads == 256) {
            op3_rmsnorm_alt2_reread_vec4<<<grid, 256, 0, stream>>>(x, gamma, y);
        } else {
            return -30;
        }
    } else if (op_id == 4) {
        const auto *src = static_cast<const float *>(p0);
        auto *dst = static_cast<float *>(out);
        if (variant == 0 && grid_x == 3072 && block_threads == 128) {
            op4_transpose_opt_smem32<<<grid, 128, 0, stream>>>(src, dst);
        } else if (variant == 1 && grid_x == 12288 && block_threads == 256) {
            op4_transpose_alt1_smem16<<<grid, 256, 0, stream>>>(src, dst);
        } else if (variant == 2 && grid_x == 3072 && block_threads == 128) {
            op4_transpose_alt2_plain<<<grid, 128, 0, stream>>>(src, dst);
        } else {
            return -40;
        }
    } else if (op_id == 5) {
        const auto *indices = static_cast<const int32_t *>(p0);
        const auto *table = static_cast<const Word *>(p1);
        auto *y = static_cast<Word *>(out);
        if (variant == 0 && grid_x == 2560 && block_threads == 128) {
            op5_emb_bag_opt_d64_vec16<<<grid, 128, 0, stream>>>(indices, table, y);
        } else if (variant == 1 && grid_x == 640 && block_threads == 256) {
            op5_emb_bag_alt1_d256_vec8<<<grid, 256, 0, stream>>>(indices, table, y);
        } else if (variant == 2 && grid_x == 640 && block_threads == 256) {
            op5_emb_bag_alt2_d256_vec4<<<grid, 256, 0, stream>>>(indices, table, y);
        } else {
            return -50;
        }
    } else if (op_id == 6) {
        const auto *a = static_cast<const Word *>(p0);
        const auto *b = static_cast<const Word *>(p1);
        auto *c = static_cast<Word *>(out);
        if (variant == 0 && grid_x == 96 && block_threads == 512) {
            op6_gemm_opt_ldgsts_s2<768, 2048, 2048, 128, 128, 32, 512, 8, 4, 2><<<grid, 512, 0, stream>>>(a, b, c);
        } else if (variant == 1 && grid_x == 96 && block_threads == 512) {
            op6_gemm_tiled_mma<768, 2048, 2048, 128, 128, 64, 512, 2, 8, 4, 2, true><<<grid, 512, 0, stream>>>(a, b, c);
        } else if (variant == 2 && grid_x == 384 && block_threads == 128) {
            op6_gemm_tiled_mma<768, 2048, 2048, 64, 64, 32, 128, 1, 1, 2, 1, false><<<grid, 128, 0, stream>>>(a, b, c);
        } else {
            return -60;
        }
    } else {
        return -99;
    }

    return static_cast<int>(mcGetLastError());
}
