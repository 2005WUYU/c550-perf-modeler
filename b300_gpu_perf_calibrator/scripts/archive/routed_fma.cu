#include <mc_runtime.h>
#include <cstdint>
#include <cmath>

__device__ float unpack(uint16_t v) {
    return __uint_as_float(unsigned(v) << 16);
}
__device__ uint16_t bfloat_rne(float value) {
    unsigned int v = __float_as_uint(value);
    return uint16_t((v + 0x7fff + ((v >> 16) & 1)) >> 16);
}

template<int WAVES>
__global__ void exact_expert_dot(const uint16_t* x, const uint16_t* w, uint16_t* out,
                                 const float* scales, const int* slots, const int* blocks,
                                 const int* padded, int assignments, int topk, int n, int k,
                                 int row_block, bool weighted) {
    int packed = blockIdx.x;
    if (packed >= *padded) return;
    int route = slots[packed];
    if (route >= assignments) return;
    int col = blockIdx.y * WAVES + threadIdx.x / 64;
    if (col >= n) return;
    int expert = blocks[packed / row_block];
    int lane = threadIdx.x % 64;
    const uint16_t* a = x + (route / topk) * k;
    const uint16_t* b = w + (expert * n + col) * k;
    float sum = 0.0f;
    for (int offset = lane; offset < k; offset += 64) {
        sum = fmaf(unpack(a[offset]), unpack(b[offset]), sum);
    }
    for (int step=32; step>0; step>>=1) {
        sum += __shfl_down(sum, step, 64);
    }
    if (lane == 0) {
        if (weighted) sum *= scales[route];
        out[route*n + col]=bfloat_rne(sum);
    }
}

extern "C" int evaluate(const uint16_t* x,const uint16_t* w,uint16_t* out,const float* scales,
                         const int* slots,const int* blocks,const int* padded,int assignments,int topk,
                         int n,int k,int row_block,bool weighted,int waves,int capacity,mcStream_t stream) {
    dim3 grid(capacity,(n+waves-1)/waves);
    #define RUN(W) exact_expert_dot<W><<<grid,W*64,0,stream>>>(x,w,out,scales,slots,blocks,padded,assignments,topk,n,k,row_block,weighted)
    switch(waves) {
      case 1: RUN(1); break;
      case 2: RUN(2); break;
      case 4: RUN(4); break;
      default: return -1;
    }
    return mcGetLastError();
}
