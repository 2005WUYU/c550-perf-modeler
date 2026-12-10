// Compare K32 consumption under the same bank layout and MMA recurrence.
#include <mc_runtime.h>
using Pair = int __attribute__((ext_vector_type(2)));
using Quad = int __attribute__((ext_vector_type(4)));
using Acc = float __attribute__((ext_vector_type(4)));

template<int Width, bool Xor, int Mode>
__global__ void k_pair_probe(float* output, int trips) {
    __shared__ __align__(16) int panel[2 * 16 * Width / 2];
    for (int i = threadIdx.x; i < 16 * Width; i += blockDim.x)
        panel[i] = 0x3f803f80;
    __syncthreads();
    int lane = threadIdx.x % 64, row = lane % 16, quarter = lane / 16;
    Acc accum = {};
    #pragma unroll 1
    for (int i = 0; i < trips; ++i) {
        const int base = i % (Width / 32) * 32;
        auto offset = [&](int k) {
            int vec = (k / 8) ^ (Xor ? row % (Width / 8) : 0);
            return (row * Width + vec * 8 + k % 8) / 2;
        };
        if constexpr (Mode == 2) {
            Pair ones = {0x3f803f80, 0x3f803f80};
            accum = __builtin_mxc_mma_16x16x16bf16(ones,ones,accum);
            accum = __builtin_mxc_mma_16x16x16bf16(ones,ones,accum);
        } else if constexpr (Mode == 1) {
            int pos = offset(base + quarter * 8);
            Quad a = *reinterpret_cast<volatile Quad*>(panel + pos);
            Quad b = *reinterpret_cast<volatile Quad*>(panel + 8 * Width + pos);
            accum = __builtin_mxc_mma_16x16x16bf16(Pair{a[0],a[1]},Pair{b[0],b[1]},accum);
            accum = __builtin_mxc_mma_16x16x16bf16(Pair{a[2],a[3]},Pair{b[2],b[3]},accum);
        } else {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int pos = offset(base + quarter * 4 + 16 * j);
                Pair a = *reinterpret_cast<volatile Pair*>(panel + pos);
                Pair b = *reinterpret_cast<volatile Pair*>(panel + 8 * Width + pos);
                accum = __builtin_mxc_mma_16x16x16bf16(a,b,accum);
            }
        }
    }
    output[blockIdx.x * blockDim.x + threadIdx.x] = accum[0];
}

template<int Width, bool Xor>
void choose(int packed, float* out, int blocks, int threads, int trips, mcStream_t stream) {
    if (packed == 2) k_pair_probe<Width,Xor,2><<<blocks,threads,0,stream>>>(out,trips);
    else if (packed == 1) k_pair_probe<Width,Xor,1><<<blocks,threads,0,stream>>>(out,trips);
    else k_pair_probe<Width,Xor,0><<<blocks,threads,0,stream>>>(out,trips);
}
extern "C" int launch(int width, int x, int packed, float* out, int blocks, int threads,
                      int trips, mcStream_t stream) {
    if (width == 32 && x) choose<32,true>(packed,out,blocks,threads,trips,stream);
    else if (width == 32) choose<32,false>(packed,out,blocks,threads,trips,stream);
    else if (width == 64 && x) choose<64,true>(packed,out,blocks,threads,trips,stream);
    else if (width == 64) choose<64,false>(packed,out,blocks,threads,trips,stream);
    else if (width == 128 && x) choose<128,true>(packed,out,blocks,threads,trips,stream);
    else if (width == 128) choose<128,false>(packed,out,blocks,threads,trips,stream);
    else return -1;
    return mcGetLastError();
}
