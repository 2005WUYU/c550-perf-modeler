// Keep a full output tile in the CTA. Both controls read identical BF16 bit
// patterns, share the same block shape and produce the same BF16 layout.
#include <mc_runtime.h>
using Word = unsigned short;

__device__ float expand(Word value) {
    union {unsigned bits; float value;} x;
    x.bits = unsigned(value) << 16;
    return x.value;
}

__device__ Word to_bfloat(float value) {
    union {float value; unsigned bits;} x;
    x.value = value;
    return static_cast<Word>((x.bits + 0x7fffu + ((x.bits >> 16) & 1u)) >> 16);
}

template<bool Wide>
__global__ void stable_sum(const Word* a, const Word* b, Word* c, int m, int n, int k) {
    constexpr int side = 16, depth = 32;
    __shared__ Word x[side][depth], w[depth][side];
    const int row_lane = threadIdx.x / side, col_lane = threadIdx.x % side;
    const int row_base = blockIdx.y * side, col_base = blockIdx.x * side;
    double sum64 = 0.;
    float sum = 0.f, correction = 0.f;
    for (int start = 0; start < k; start += depth) {
        for (int i=threadIdx.x; i<side*depth; i+=side*side) {
            const int r = i/depth, t = i%depth;
            x[r][t] = row_base+r < m && start+t < k ? a[(long long)(row_base+r)*k+start+t] : 0;
            w[t][r] = col_base+r < n && start+t < k ? b[(long long)(col_base+r)*k+start+t] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int t=0; t<depth; ++t) {
            const float left = expand(x[row_lane][t]), right = expand(w[t][col_lane]);
            if constexpr (Wide) {
                sum64 += static_cast<double>(left)*static_cast<double>(right);
            } else {
                const float product = __fmul_rn(left,right);
                const float next = __fadd_rn(sum,product);
                const bool sum_larger = __builtin_fabsf(sum) >= __builtin_fabsf(product);
                const float large = sum_larger ? sum : product;
                const float small = sum_larger ? product : sum;
                correction = __fadd_rn(correction, __fadd_rn(__fsub_rn(large,next),small));
                sum = next;
            }
        }
        __syncthreads();
    }
    if (row_base+row_lane < m && col_base+col_lane < n) {
        const float result = Wide ? static_cast<float>(sum64) : __fadd_rn(sum,correction);
        c[(long long)(row_base+row_lane)*n+col_base+col_lane] = to_bfloat(result);
    }
}

#define ENTRY(NAME, WIDE) \
extern "C" int launch_##NAME(const Word* a,const Word* b,Word* c,int m,int n,int k,mcStream_t stream) { \
    stable_sum<WIDE><<<dim3((n+15)/16,(m+15)/16),256,0,stream>>>(a,b,c,m,n,k); \
    return mcGetLastError(); \
}
ENTRY(neumaier,false)
ENTRY(fp64,true)
