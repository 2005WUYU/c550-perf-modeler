// Dedicated scalar FP32 controls shared by every tested geometry. Output is BF16.
template<bool Compensated>
__global__ void simt_bf16_dot(const Word* x, const Word* w, Word* out, int m, int n, int k) {
    constexpr int side = 16, depth = 32;
    __shared__ Word a[side][depth], b[depth][side];
    const int lane_row = threadIdx.x / side, lane_col = threadIdx.x % side;
    const int row0 = blockIdx.y * side, col0 = blockIdx.x * side;
    float sum = 0.0f, correction = 0.0f;
    for (int start = 0; start < k; start += depth) {
        #pragma unroll
        for (int j = threadIdx.x; j < side * depth; j += side * side) {
            const int row = j/depth, col = j%depth;
            a[row][col] = row0+row < m && start+col < k ? x[(long long)(row0+row)*k+start+col] : 0;
            b[col][row] = col0+row < n && start+col < k ? w[(long long)(col0+row)*k+start+col] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < depth; ++j) {
            const float av = expand_bf16(a[lane_row][j]);
            const float bv = expand_bf16(b[j][lane_col]);
            if constexpr (Compensated) {
                // Products of finite normal BF16 inputs in these tests fit exactly in FP32.
                const float contribution = __fsub_rn(__fmul_rn(av,bv), correction);
                const float next = __fadd_rn(sum, contribution);
                correction = __fsub_rn(__fsub_rn(next,sum), contribution);
                sum = next;
            } else sum = __fmaf_rn(av,bv,sum);
        }
        __syncthreads();
    }
    if (row0+lane_row < m && col0+lane_col < n)
        out[(long long)(row0+lane_row)*n+col0+lane_col] = round_bf16(sum);
}

#define SIMT_WRAPPER(NAME, C) \
extern "C" int NAME(const Word* x, const Word* w, Word* y, int m, int n, int k, mcStream_t s) { \
    simt_bf16_dot<C><<<dim3((n+15)/16,(m+15)/16),256,0,s>>>(x,w,y,m,n,k); \
    return mcGetLastError(); \
}
SIMT_WRAPPER(simt_normal,false)
SIMT_WRAPPER(simt_compensated,true)

// One wave replicates a single troublesome row/column dot across a whole MMA
// fragment. This exposes the zero-accumulator K16 result and the full carry
// separately, without adding any instrumentation to the measured GEMM.
__global__ void trace_bf16_mma(const Word* rows, const Word* cols, float* out, int k, int steps) {
    const int pos = blockIdx.x, format = blockIdx.y, lane = threadIdx.x;
    const Word* a = rows+(long long)pos*k;
    const Word* b = cols+(long long)pos*k;
    Acc carry={}, vector_sum={}, compensation={}, compensated_sum={};
    for (int i = 0; i < steps; ++i) {
        // Paired LDS128 passes alternately the low/high four BF16 words of each
        // 8-word lane vector. A normal LDS64 takes each contiguous K16 step.
        int base = format ? (i/2)*32 + (lane/16)*8 + (i%2)*4 : i*16 + (lane/16)*4;
        Pair ax={}, bx={};
        #pragma unroll
        for (int j=0; j<4; ++j) {
            Word av = base+j<k ? a[base+j] : 0, bv = base+j<k ? b[base+j] : 0;
            const unsigned shift=16*(j%2);
            ax[j/2] = unsigned(ax[j/2]) | (unsigned(av)<<shift);
            bx[j/2] = unsigned(bx[j/2]) | (unsigned(bv)<<shift);
        }
        Acc zero={};
        const Acc part=__builtin_mxc_mma_16x16x16bf16(ax,bx,zero);
        carry=__builtin_mxc_mma_16x16x16bf16(ax,bx,carry);
        vector_sum += part;
        Acc corrected=part-compensation;
        Acc next=compensated_sum+corrected;
        compensation=(next-compensated_sum)-corrected;
        compensated_sum=next;
        if (lane==0) {
            float* dst=out+(((long long)pos*2+format)*steps+i)*4;
            dst[0]=part[0]; dst[1]=carry[0]; dst[2]=vector_sum[0]; dst[3]=compensated_sum[0];
        }
    }
}

extern "C" int trace_dots(const Word* a, const Word* b, float* out, int points, int k, mcStream_t s) {
    int steps=((k+31)/32)*2;
    trace_bf16_mma<<<dim3(points,2),64,0,s>>>(a,b,out,k,steps);
    return mcGetLastError();
}
