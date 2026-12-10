#include <mc_runtime.h>
#include <cmath>
#include <cstdint>

// The launcher receives the selected tile and launch dimensions from Python.
// Tensor data pointers refer to the first logical element of each real view.
namespace ks_round1 {

using Word = uint16_t;
constexpr int V = 8;       // bfloat16 elements per uint4
constexpr int WAVE = 64;
constexpr unsigned long long MASK = 0xffffffffffffffffULL;

struct TensorSet {
    const Word *a;
    const void *b;
    const void *c;
    const Word *d;
    Word *out;
};

struct Layout {
    int rows, cols, k, a_stride, b_stride, outer_stride;
};

struct Tiles {
    int rows, cols, reduction, out_cols;
};

union Packet {
    uint4 raw;
    Word elem[V];
};

__device__ inline Packet load(const Word *src) {
    Packet p;
    p.raw = *reinterpret_cast<const uint4 *>(src);
    return p;
}

__device__ inline void store(Word *dst, Packet p) {
    *reinterpret_cast<uint4 *>(dst) = p.raw;
}

__device__ inline float fp(Word bits) {
    return __uint_as_float(static_cast<unsigned>(bits) << 16);
}

__device__ inline Word bf(float x) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return static_cast<Word>((bits >> 16) | 0x40U);
    return static_cast<Word>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

__host__ __device__ inline int div_up(int a, int b) {
    return (a + b - 1) / b;
}

template<int Op, int Block>
__global__ void pointwise(TensorSet p, Layout l, Tiles t) {
    int col_tiles = div_up(l.cols, t.cols);
    int col0 = (blockIdx.x % col_tiles) * t.cols;
    int row0 = (blockIdx.x / col_tiles) * t.rows;
    const Word *b = static_cast<const Word *>(p.b);
    const Word *res = static_cast<const Word *>(p.c);
    for (int row = row0; row < row0 + t.rows && row < l.rows; ++row) {
        for (int col = col0 + threadIdx.x * V; col < col0 + t.cols && col < l.cols; col += Block * V) {
            Packet av = load(p.a + row * l.a_stride + col);
            Packet bv = load(b + row * l.b_stride + col);
            Packet rv, out;
            if constexpr (Op == 1) rv = load(res + row * l.cols + col);
#pragma unroll
            for (int i = 0; i < V; ++i) {
                float x = fp(av.elem[i]), y = fp(bv.elem[i]);
                if constexpr (Op == 1) {
                    float cube = y * y * y;
                    float z = 0.7978845608028654f * (y + 0.044715f * cube);
                    float e = __expf(-2.0f * fabsf(z));
                    float activation = copysignf((1.0f - e) / (1.0f + e), z);
                    float gelu = 0.5f * y * (1.0f + activation);
                    out.elem[i] = bf(gelu * x + fp(rv.elem[i]));
                } else {
                    out.elem[i] = bf((x / (1.0f + __expf(-x))) * y);
                }
            }
            store(p.out + row * l.cols + col, out);
        }
    }
}

template<bool Max>
__device__ inline float combine(float x, float y) {
    if constexpr (Max) return fmaxf(x, y);
    return x + y;
}

// Divide each wave into groups covering a selected reduction tile. For tiles
// spanning several waves, the block's shared partials complete the reduction.
template<bool Max, int Block, int Slots>
__device__ inline float row_reduce(const float (&part)[Slots], int reduction_cols, float *wave_results) {
    const int tile_lanes = reduction_cols / V < WAVE ? reduction_cols / V : WAVE;
    float result = Max ? -INFINITY : 0.0f;
#pragma unroll
    for (int s = 0; s < Slots; ++s) {
        float value = part[s];
        for (int d = 1; d < tile_lanes; d *= 2)
            value = combine<Max>(value, __shfl_xor_sync(MASK, value, d, WAVE));
        result = combine<Max>(result, value);
    }
    for (int d = tile_lanes; d < WAVE; d *= 2)
        result = combine<Max>(result, __shfl_xor_sync(MASK, result, d, WAVE));
    if ((threadIdx.x % WAVE) == 0) wave_results[threadIdx.x / WAVE] = result;
    __syncthreads();
    result = wave_results[0];
#pragma unroll
    for (int w = 1; w < Block / WAVE; ++w) result = combine<Max>(result, wave_results[w]);
    return result;
}

// Op 2 rereads scaled x for exp after max. Op 3 rereads pitched x for
// the variance and the affine output. Op 4 retains x + residual in registers.
template<int Op, int Width, int Block>
__global__ void row_norm(TensorSet p, Layout l, Tiles t) {
    constexpr int Slots = (Width + Block * V - 1) / (Block * V);
    int row = blockIdx.x;
    const Word *x = p.a + row * l.a_stride;
    const Word *b = static_cast<const Word *>(p.b);
    const Word *c = static_cast<const Word *>(p.c);
    float reg[Slots][V], partial[Slots];
    __shared__ float wave_first[Block / WAVE];
    __shared__ float wave_second[Block / WAVE];

#pragma unroll
    for (int s = 0; s < Slots; ++s) {
        int col = (s * Block + threadIdx.x) * V;
        float acc = Op == 2 ? -INFINITY : 0.0f;
        if (col < Width) {
            Packet xv = load(x + col), rv;
            if constexpr (Op == 4) rv = load(b + row * l.b_stride + col);
#pragma unroll
            for (int i = 0; i < V; ++i) {
                float h = fp(xv.elem[i]);
                if constexpr (Op == 2) acc = fmaxf(acc, h * 0.125f);
                if constexpr (Op == 3) acc += h;
                if constexpr (Op == 4) {
                    h += fp(rv.elem[i]);
                    reg[s][i] = h;
                    acc += h * h;
                }
            }
        }
        partial[s] = acc;
    }
    float first = row_reduce<Op == 2, Block>(partial, t.reduction, wave_first);
    if constexpr (Op == 3) first *= 1.0f / Width;
    float factor;
    if constexpr (Op == 4) {
        factor = rsqrtf(first / Width + 1e-6f);
    } else {
#pragma unroll
        for (int s = 0; s < Slots; ++s) {
            int col = (s * Block + threadIdx.x) * V;
            float acc = 0.0f;
            if (col < Width) {
                Packet xv = load(x + col);
#pragma unroll
                for (int i = 0; i < V; ++i) {
                    float v = fp(xv.elem[i]);
                    if constexpr (Op == 2) {
                        float e = __expf(v * 0.125f - first);
                        reg[s][i] = e;
                        acc += e;
                    } else {
                        float delta = v - first;
                        acc += delta * delta;
                    }
                }
            }
            partial[s] = acc;
        }
        float second = row_reduce<false, Block>(partial, t.reduction, wave_second);
        if constexpr (Op == 2) factor = 1.0f / second;
        else factor = rsqrtf(second / Width + 1e-5f);
    }

    for (int begin = 0; begin < Width; begin += t.cols) {
#pragma unroll
        for (int s = 0; s < Slots; ++s) {
            int col = (s * Block + threadIdx.x) * V;
            if (col < begin || col >= begin + t.cols || col >= Width) continue;
            Packet xv, wv, bv, out;
            if constexpr (Op == 3) {
                xv = load(x + col);
                wv = load(b + col);
                bv = load(c + col);
            }
            if constexpr (Op == 4) wv = load(c + col);
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if constexpr (Op == 2) out.elem[i] = bf(reg[s][i] * factor);
                if constexpr (Op == 3)
                    out.elem[i] = bf(((fp(xv.elem[i]) - first) * factor) * fp(wv.elem[i]) + fp(bv.elem[i]));
                if constexpr (Op == 4) out.elem[i] = bf((reg[s][i] * factor) * fp(wv.elem[i]));
            }
            store(p.out + row * Width + col, out);
        }
    }
}

// One token tile per block. A wave takes one head per batch. Its 16 active
// lanes exchange the two 64-column normalized stripes through shared memory.
template<int Block>
__global__ void qnorm_rope(TensorSet p, Layout l, Tiles t) {
    extern __shared__ float normalized[];
    const int lanes_per_head = t.reduction / V;
    constexpr int heads_in_batch = Block / WAVE;
    const int lane = threadIdx.x % WAVE;
    const int col = lane * V;
    const int tile_head = threadIdx.x / WAVE;
    const int first_row = blockIdx.x * t.rows;
    for (int base = 0; base < t.rows; base += heads_in_batch) {
        int row = first_row + base + tile_head;
        int token = row / l.k, head = row % l.k;
        bool active = lane < lanes_per_head && base + tile_head < t.rows && row < l.rows;
        const Word *q = p.a + token * l.outer_stride + head * l.a_stride + col;
        float sum = 0.0f;
        if (active) {
            Packet v = load(q);
#pragma unroll
            for (int i = 0; i < V; ++i) sum += fp(v.elem[i]) * fp(v.elem[i]);
        }
        for (int delta = lanes_per_head / 2; delta; delta /= 2)
            sum += __shfl_xor_sync(MASK, sum, delta, WAVE);
        float inv = rsqrtf(sum / t.reduction + 1e-6f);
        float h[V];
        if (active) {
            Packet v = load(q), w = load(p.d + col);
#pragma unroll
            for (int i = 0; i < V; ++i) {
                h[i] = (fp(v.elem[i]) * inv) * fp(w.elem[i]);
                normalized[tile_head * l.cols + col + i] = h[i];
            }
        }
        __syncthreads();
        if (active) {
            int stripe = col / t.cols;
            int other = (stripe ^ 1) * t.cols + col % t.cols;
            float sign = stripe == 0 ? -1.0f : 1.0f;
            Packet cv = load(static_cast<const Word *>(p.b) + token * l.b_stride + col);
            Packet sv = load(static_cast<const Word *>(p.c) + token * l.b_stride + col);
            Packet out;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                float rotated = sign * normalized[tile_head * l.cols + other + i];
                out.elem[i] = bf(h[i] * fp(cv.elem[i]) + rotated * fp(sv.elem[i]));
            }
            store(p.out + row * l.cols + col, out);
        }
        if (base + heads_in_batch < t.rows) __syncthreads();
    }
}

__device__ inline int column_start(Layout l, Tiles t) {
    // P1 is the output macro-tile. P2 subdivides it for the coalesced
    // reads. Visit all macro-tiles before moving to their next P2 stripe.
    int macro_count = div_up(l.cols, t.out_cols);
    return (blockIdx.y % macro_count) * t.out_cols + (blockIdx.y / macro_count) * t.cols;
}

template<int Block>
__global__ void weighted_reduce(TensorSet p, Layout l, Tiles t) {
    extern __shared__ float products[];
    const int col0 = column_start(l, t);
    const int vecs = t.cols / V;
    const float *w = static_cast<const float *>(p.b);
    for (int r = 0; r < t.rows; ++r) {
        int row = blockIdx.x * t.rows + r;
        if (row >= l.rows) break;
        const Word *x = p.a + row * l.outer_stride;
        for (int vec = threadIdx.x; vec < vecs * t.reduction; vec += Block) {
            int k = vec / vecs, off = (vec % vecs) * V;
            Packet v = load(x + k * l.a_stride + col0 + off);
            float weight = w[row * l.b_stride + k];
#pragma unroll
            for (int i = 0; i < V; ++i) products[k * t.cols + off + i] = fp(v.elem[i]) * weight;
        }
        __syncthreads();
        for (int vec = threadIdx.x; vec < vecs; vec += Block) {
            Packet out;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                int col = vec * V + i;
                float acc = 0.0f;
                for (int k = 0; k < t.reduction; ++k) acc += products[k * t.cols + col];
                out.elem[i] = bf(acc);
            }
            store(p.out + row * l.cols + col0 + vec * V, out);
        }
        if (r + 1 < t.rows) __syncthreads();
    }
}

template<int Block>
__global__ void gather_scale(TensorSet p, Layout l, Tiles t) {
    const int64_t *indices = static_cast<const int64_t *>(p.b);
    const float *scales = static_cast<const float *>(p.c);
    constexpr int vectors_per_row = 768 / V;
    const int vecs_per_tile = t.cols / V;
    const int first = blockIdx.x * vecs_per_tile;
    for (int offset = threadIdx.x; offset < vecs_per_tile && first + offset < l.rows * vectors_per_row; offset += Block) {
        int vidx = first + offset;
        int row = vidx / vectors_per_row, col8 = vidx % vectors_per_row;
        int col = col8 * V;
        Packet v = load(p.a + indices[row] * l.a_stride + col), out;
        float scale = scales[row];
#pragma unroll
        for (int i = 0; i < V; ++i) out.elem[i] = bf(fp(v.elem[i]) * scale);
        store(p.out + vidx * V, out);
    }
}

template<int Block>
__global__ void moe_combine(TensorSet p, Layout l, Tiles t) {
    extern __shared__ float reduced[];
    constexpr int Routes = 6;
    int col0 = column_start(l, t);
    int vecs = t.cols / V;
    int workers = 1;
    while (workers < WAVE && workers * 2 <= Routes && workers * 2 * vecs <= Block) workers *= 2;
    const int route_lane = threadIdx.x % workers;
    const Word *logits = static_cast<const Word *>(p.b);
    for (int r = 0; r < t.rows; ++r) {
        int row = blockIdx.x * t.rows + r;
        if (row >= l.rows) break;
        float weights[Routes], maximum = -INFINITY, total = 0.0f;
#pragma unroll
        for (int k = 0; k < Routes; ++k) {
            weights[k] = fp(logits[row * l.b_stride + k]);
            maximum = fmaxf(maximum, weights[k]);
        }
#pragma unroll
        for (int k = 0; k < Routes; ++k) {
            weights[k] = __expf(weights[k] - maximum);
            total += weights[k];
        }
        float inv = 1.0f / total;
        for (int begin = 0; begin < vecs; begin += Block / workers) {
            int vec = begin + threadIdx.x / workers;
            float acc[V] = {};
            if (vec < vecs) {
                for (int k = route_lane; k < t.reduction; k += workers) {
                    Packet v = load(p.a + row * l.outer_stride + k * l.a_stride + col0 + vec * V);
                    float weight = weights[k] * inv;
#pragma unroll
                    for (int i = 0; i < V; ++i) acc[i] += fp(v.elem[i]) * weight;
                }
            }
            for (int d = workers / 2; d; d /= 2) {
#pragma unroll
                for (int i = 0; i < V; ++i) acc[i] += __shfl_xor_sync(MASK, acc[i], d, WAVE);
            }
            if (vec < vecs && route_lane == 0) {
#pragma unroll
                for (int i = 0; i < V; ++i) reduced[col0 % t.out_cols + vec * V + i] = acc[i];
            }
        }
        __syncthreads();
        for (int vec = threadIdx.x; vec < vecs; vec += Block) {
            Packet out;
#pragma unroll
            for (int i = 0; i < V; ++i) out.elem[i] = bf(reduced[col0 % t.out_cols + vec * V + i]);
            store(p.out + row * l.cols + col0 + vec * V, out);
        }
        if (r + 1 < t.rows) __syncthreads();
    }
}

template<int Block>
int launch(int op, dim3 grid, Tiles t, Layout l, TensorSet p, mcStream_t stream) {
    switch (op) {
        case 1: pointwise<1, Block><<<grid, Block, 0, stream>>>(p, l, t); break;
        case 2: row_norm<2, 1536, Block><<<grid, Block, 0, stream>>>(p, l, t); break;
        case 3: row_norm<3, 1536, Block><<<grid, Block, 0, stream>>>(p, l, t); break;
        case 4: row_norm<4, 3584, Block><<<grid, Block, 0, stream>>>(p, l, t); break;
        case 5: pointwise<5, Block><<<grid, Block, 0, stream>>>(p, l, t); break;
        case 6: {
            int heads = Block / WAVE;
            if (heads > t.rows) heads = t.rows;
            qnorm_rope<Block><<<grid, Block, sizeof(float) * heads * l.cols, stream>>>(p, l, t); break;
        }
        case 7: weighted_reduce<Block><<<grid, Block, sizeof(float) * t.reduction * t.cols, stream>>>(p, l, t); break;
        case 8: gather_scale<Block><<<grid, Block, 0, stream>>>(p, l, t); break;
        case 9: moe_combine<Block><<<grid, Block, sizeof(float) * t.out_cols, stream>>>(p, l, t); break;
        default: return -1;
    }
    return static_cast<int>(mcGetLastError());
}

}  // namespace ks_round1

extern "C" int ks_launch(
        int op, int gx, int gy, int gz, int block, int vector_bytes,
        int tile_rows, int tile_cols, int tile_k, int tile_out_cols,
        int rows, int cols, int k, int a_row_stride, int b_row_stride, int outer_stride,
        const void *a, const void *b, const void *c, const void *d, void *out, void *stream_ptr) {
    using namespace ks_round1;
    if (vector_bytes != sizeof(uint4) || cols <= 0 || cols % V || rows <= 0 ||
        tile_rows <= 0 || tile_cols <= 0 || tile_cols % V || tile_out_cols <= 0 || tile_k <= 0)
        return -2;
    int expected_x = div_up(rows, tile_rows), expected_y = 1;
    if (op == 1 || op == 5) expected_x *= div_up(cols, tile_cols);
    if (op == 8) {
        if (cols != 768) return -3;
        expected_x = div_up(rows * cols, tile_cols);
    }
    if (op == 7 || op == 9) {
        if (cols % tile_out_cols || tile_out_cols % tile_cols || tile_k != k || (op == 9 && k != 6))
            return -3;
        expected_y = cols / tile_cols;
    } else if (tile_out_cols != tile_cols) return -3;
    if (op == 2 || op == 3 || op == 4) {
        const int lanes = tile_k / V < WAVE ? tile_k / V : WAVE;
        if (cols != (op == 4 ? 3584 : 1536) || tile_rows != 1 || tile_k % V ||
            (lanes & (lanes - 1)) != 0 || (tile_k != cols && cols % tile_k)) return -3;
    }
    if (op == 6 && (cols != 128 || cols != tile_k || tile_cols * 2 != cols || k <= 0)) return -3;
    if ((op == 1 || op == 5 || op == 8) && (tile_k != 1 || (op == 8 && tile_rows != 1))) return -3;
    if (gx != expected_x || gy != expected_y || gz != 1) return -4;
    dim3 grid(gx, gy, gz);
    Tiles tiles{tile_rows, tile_cols, tile_k, tile_out_cols};
    Layout layout{rows, cols, k, a_row_stride, b_row_stride, outer_stride};
    TensorSet tensors{static_cast<const Word *>(a), b, c, static_cast<const Word *>(d), static_cast<Word *>(out)};
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
    switch (block) {
        case 64:  return launch<64>(op, grid, tiles, layout, tensors, stream);
        case 128: return launch<128>(op, grid, tiles, layout, tensors, stream);
        case 256: return launch<256>(op, grid, tiles, layout, tensors, stream);
        case 512: return launch<512>(op, grid, tiles, layout, tensors, stream);
        default: return -5;
    }
}
