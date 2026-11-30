// Test one accumulating matrix instruction per step. The two fragment loads
// have exactly the lane-row/column mapping used by the native MMA consumer.
#include <mc_runtime.h>
using Pair = int __attribute__((ext_vector_type(2)));
using Acc = float __attribute__((ext_vector_type(4)));

template<int Path, int Width, bool Xor>
__global__ void consume(float* output, int trips, int owners, int bits) {
    __shared__ __align__(16) Pair shared[2 * 16 * 128 / 4];
    auto ptr = reinterpret_cast<volatile Pair*>(shared);
    Pair ones = {bits, bits};
    for (unsigned i=threadIdx.x; i<2 * 16 * 128 / 4; i+=blockDim.x)
        ptr[i] = ones;
    __syncthreads();
    const unsigned wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const bool active = owners == 4 && blockDim.x == 512 ? (wave%4)<2 : wave<owners;
    Acc accum = {};
    if (active) {
        #pragma unroll 1
        for (int t=0;t<trips;++t) {
            if constexpr (Path == 0) {
                accum = __builtin_mxc_mma_16x16x16bf16(ones,ones,accum);
            } else {
                const unsigned row = lane % 16;
                const unsigned k = (static_cast<unsigned>(t) % (Width/16))*16 + (lane/16)*4;
                const unsigned v = (k/8) ^ (Xor ? (row & (Width/8 - 1)) : 0);
                const unsigned pos = (row*Width + 8*v + k%8)/4;
                Pair a = ptr[pos];
                Pair b = ptr[16*128/4+pos];
                if constexpr (Path == 1) accum = __builtin_mxc_mma_16x16x16bf16(a,b,accum);
            }
        }
    }
    output[blockIdx.x * blockDim.x + threadIdx.x]=accum[0];
}
template<int Width,bool Xor>
int dispatch(int path,float* out,int trips,int threads,int owners,int grid,int bits,mcStream_t stream){
    switch(path){
        case 0: consume<0,32,false><<<grid,threads,0,stream>>>(out,trips,owners,bits);break;
        case 1: consume<1,Width,Xor><<<grid,threads,0,stream>>>(out,trips,owners,bits);break;
        case 2: consume<2,Width,Xor><<<grid,threads,0,stream>>>(out,trips,owners,bits);break;
        default:return -1;
    }
    return mcGetLastError();
}
template<int Width>
int choose(bool swizzle,int path,float* out,int trips,int threads,int owners,int grid,int bits,mcStream_t stream){
    if(swizzle)return dispatch<Width,true>(path,out,trips,threads,owners,grid,bits,stream);
    return dispatch<Width,false>(path,out,trips,threads,owners,grid,bits,stream);
}
extern "C" int operand_probe(int width,int swizzle,int path,float* out,int trips,int threads,int owners,int grid,int bits,mcStream_t stream){
    switch(width){
        case 32:return choose<32>(swizzle,path,out,trips,threads,owners,grid,bits,stream);
        case 64:return choose<64>(swizzle,path,out,trips,threads,owners,grid,bits,stream);
        case 128:return choose<128>(swizzle,path,out,trips,threads,owners,grid,bits,stream);
        default:return -1;
    }
}
