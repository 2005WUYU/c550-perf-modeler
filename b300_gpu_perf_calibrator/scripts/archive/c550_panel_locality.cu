#include <mc_runtime.h>
#ifndef GROUP_WIDTH
#define GROUP_WIDTH 2
#endif
using V4 = unsigned __attribute__((ext_vector_type(4)));

template<int Width, int Threads>
__device__ void copy_panel(const V4* base, V4* destination, int rows, int group, int panel, int period, int pad_vectors) {
    constexpr int vectors = Width / 8;
    for (int i = threadIdx.x; i < rows * vectors; i += Threads) {
        const int row = i / vectors;
        const int col = (i % vectors) ^ (row & (vectors - 1));
        const int address = (group * rows + row) * (period * vectors + pad_vectors) + (panel & (period-1)) * vectors + col;
        __builtin_mxc_ldg_b128_bsm(destination+i, const_cast<V4*>(base+address),0,-1,true,true,false,true);
    }
}

template<int Width, int Threads>
__global__ void panels(const V4* a, const V4* b, unsigned* out, int trips, int period,
                       int row_groups, int col_groups, int pad_vectors) {
    constexpr int words = 48 * (Width / 8);
    __shared__ __align__(16) V4 slots[2*words];
    const int row_group = (blockIdx.x / col_groups) % row_groups;
    const int col_group = blockIdx.x % col_groups;
    for (int t=0; t<trips; t+=GROUP_WIDTH) {
        #pragma unroll
        for (int j=0; j<GROUP_WIDTH; ++j) {
            copy_panel<Width,Threads>(a, slots+((t+j)&1)*words, 32, row_group, t+j, period, pad_vectors);
            copy_panel<Width,Threads>(b, slots+((t+j)&1)*words+32*(Width/8), 16, col_group, t+j, period, pad_vectors);
        }
        __builtin_mxc_arrive(64);
        __syncthreads();
        // Match the two-slot single-bank handoff. The second barrier retires readers.
        if constexpr (GROUP_WIDTH == 2) __syncthreads();
    }
    if (!threadIdx.x) out[blockIdx.x] = slots[0][0] + slots[words][0];
}

#define LAUNCH(W,T) panels<W,T><<<grid,T,0,stream>>>(a,b,out,trips,period,rows,cols,pad)
extern "C" int measure(int width,int threads,const V4* a,const V4* b,unsigned* out,int grid,
                       int trips,int period,int rows,int cols,int pad,mcStream_t stream) {
    if (threads==256) {
        if (width==32) { LAUNCH(32,256); } else if (width==64) { LAUNCH(64,256); } else { LAUNCH(128,256); }
    } else {
        if (width==32) { LAUNCH(32,512); } else if (width==64) { LAUNCH(64,512); } else { LAUNCH(128,512); }
    }
    return mcGetLastError();
}
