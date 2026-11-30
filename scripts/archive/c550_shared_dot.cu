// Cooperative BF16 operand staging and a serial FP32 accumulator per output lane.
#include <mc_runtime.h>
#include <cstdint>

using Word = uint16_t;
enum class Feed { Packed, Matrix };
enum class Work { Full, Load, Recurrence, Paired, PairedRecurrence };

__device__ float widen(Word x) { return __uint_as_float(unsigned(x) << 16); }
__device__ Word narrow(float x) {
    unsigned u = __float_as_uint(x);
    return Word((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template<int Rows, int Cols, Feed Source, Work Mode>
__global__ void panel(const Word* x, const Word* w, Word* out,
                      int m, int n, int k, int count) {
    constexpr int Depth = 32;
    constexpr int Threads = Rows * Cols;
    __shared__ Word left[Rows][Depth], right[Depth][Cols];
    const int t = threadIdx.x, row = t / Cols, col = t % Cols;
    const int row0 = blockIdx.y * Rows, col0 = blockIdx.x * Cols;
    constexpr bool register_only = Mode == Work::Recurrence || Mode == Work::PairedRecurrence;
    constexpr bool paired = Mode == Work::Paired || Mode == Work::PairedRecurrence;
    float accum = 0, odd = 0;
    float a_reg, b_reg;
    if constexpr (register_only) {
        a_reg = widen(x[t]);
        b_reg = widen(w[t]);
    }
    for (int p = 0; p < count; ++p) {
        if constexpr (!register_only) {
            // Packed operands use a small ring with identical request widths but no matrix pitches.
            int ring = ((blockIdx.x + p) & 255) * Depth;
            #pragma unroll
            for (int o = t; o < Rows * Depth; o += Threads) {
                const int r = o / Depth, j = o % Depth;
                if constexpr (Source == Feed::Packed)
                    left[r][j] = x[ring * Rows + o];
                else
                    left[r][j] = row0+r < m && p*Depth+j < k ? x[(row0+r)*(long long)k+p*Depth+j] : 0;
            }
            #pragma unroll
            for (int o = t; o < Cols * Depth; o += Threads) {
                const int c = o / Depth, j = o % Depth;
                if constexpr (Source == Feed::Packed)
                    right[j][c] = w[ring * Cols + o];
                else
                    right[j][c] = col0+c < n && p*Depth+j < k ? w[(col0+c)*(long long)k+p*Depth+j] : 0;
            }
            __syncthreads();
        }
        if constexpr (Mode == Work::Load) {
            // Consume rotating elements so every loaded panel remains observable.
            int j = (p + t) % Depth;
            accum += widen(left[row][j]) + widen(right[j][col]);
        } else {
            #pragma unroll
            for (int j = 0; j < Depth; ++j) {
                float av, bv;
                if constexpr (register_only) {
                    av = a_reg; bv = b_reg;
                } else {
                    av = widen(left[row][j]); bv = widen(right[j][col]);
                }
                if (paired && (j & 1)) odd = __fmaf_rn(av,bv,odd);
                else accum = __fmaf_rn(av,bv,accum);
            }
        }
        if constexpr (!register_only) __syncthreads();
    }
    if constexpr (paired) accum = __fadd_rn(accum,odd);
    if constexpr (Source == Feed::Matrix) {
        if (row0+row < m && col0+col < n)
            out[(row0+row)*(long long)n+col0+col] = narrow(accum);
    } else out[blockIdx.x * Threads + t] = narrow(accum);
}

template<int R, int C, Feed S>
int select_work(const Word* x, const Word* w, Word* y, int m, int n, int k,
                int panels, dim3 grid, int mode, mcStream_t stream) {
    #define RUN(MODE) panel<R,C,S,MODE><<<grid,R*C,0,stream>>>(x,w,y,m,n,k,panels)
    if (mode == 0) RUN(Work::Full);
    else if (mode == 1) RUN(Work::Load);
    else if (mode == 2) RUN(Work::Recurrence);
    else if (mode == 3) RUN(Work::Paired);
    else RUN(Work::PairedRecurrence);
    return mcGetLastError();
}
template<int R, int C>
int select_source(const Word* x, const Word* w, Word* y, int m, int n, int k,
                  int panels, int grid, int mode, mcStream_t stream) {
    if (grid) return select_work<R,C,Feed::Packed>(x,w,y,m,n,k,panels,dim3(grid),mode,stream);
    dim3 shape((n+C-1)/C,(m+R-1)/R);
    return select_work<R,C,Feed::Matrix>(x,w,y,m,n,k,(k+31)/32,shape,mode,stream);
}
extern "C" int run_panel(const Word* x, const Word* w, Word* y, int m, int n, int k,
                         int r, int c, int panels, int grid, int mode, mcStream_t stream) {
    #define SHAPE(R,C) return select_source<R,C>(x,w,y,m,n,k,panels,grid,mode,stream)
    if (r == 8 && c == 8) { SHAPE(8,8); }
    if (r == 8 && c == 16) { SHAPE(8,16); }
    if (r == 16 && c == 8) { SHAPE(16,8); }
    if (r == 16 && c == 16) { SHAPE(16,16); }
    return -1;
}
