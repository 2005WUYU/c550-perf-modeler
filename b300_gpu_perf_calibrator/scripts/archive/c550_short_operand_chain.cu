// Short streams A and B and a nonlinear A -> B dependency, in a single CTA.
#include <mc_runtime.h>
#include <cmath>
#include <cstdint>
using Word = uint16_t __attribute__((ext_vector_type(8)));

template<bool Indirect, bool Cached> __device__ inline int index(int i,const int* pages,const int* cache,int first) {
    if constexpr (Cached) return cache[(i >> 9)-first]*512+(i & 511);
    if constexpr (Indirect) return pages[(i >> 9) & 127]*512+(i & 511);
    return i & 65535;
}
template<int Mode,int B,int Fixed=0> __global__ void chain(const Word* source,const int* pages,float* out,int count_a) {
    const int width=Fixed ? Fixed : blockDim.x;
    constexpr bool Indexed = Mode!=0;
    constexpr bool Linked = Mode>=2;
    constexpr bool Preload = Mode==3 || Mode==5 || Mode==7;
    constexpr bool Collective = Mode==4 || Mode==5;
    constexpr bool Cached = Mode>=6;
    __shared__ float part[16];
    int t=threadIdx.x, lane=t%64, wave=t/64;
    int base=blockIdx.x*width+t;
    int first=(base-t)>>9;
    #ifdef LONG_OPERAND_TRAIN
    __shared__ int cache[256];
#else
    __shared__ int cache[64];
#endif
    if constexpr(Cached) {
        int span=count_a>B ? count_a : B;
        int pages_needed=(((base-t)&511)+width*span+511)>>9;
        if (t<pages_needed) cache[t]=pages[(first+t)&127];
        __syncthreads();
    }
    Word held[B ? B : 1];
    if constexpr (Preload) {
        #pragma unroll
        for(int j=0;j<B;++j) {
            int offset=index<Indexed,Cached>(base+j*width,pages,cache,first);
            held[j]=*(const volatile Word*)(source+65536+offset);
        }
    }
    float a[8]={};
    float multiplier=float((lane&7)+1)*0.0625f;
    for(int i=0;i<count_a;++i) {
        Word x=*(const volatile Word*)(source+index<Indexed,Cached>(base+i*width,pages,cache,first));
        #pragma unroll
        for(int c=0;c<8;++c) a[c]=fmaf(__uint_as_float(unsigned(x[c])<<16),multiplier,a[c]);
    }
    float total=0;
    #pragma unroll
    for(int c=0;c<8;++c) total+=a[c];
    float peak=0;
    if constexpr(Collective) {
        peak=total;
        #pragma unroll
        for(int s=32;s;s/=2) peak=fmaxf(peak,__shfl_xor(peak,s,64));
        if(lane==0) part[wave]=peak;
        __syncthreads();
        peak=lane<width/64 ? part[lane] : -INFINITY;
        #pragma unroll
        for(int s=8;s;s/=2) peak=fmaxf(peak,__shfl_xor(peak,s,64));
        peak=__shfl(peak,0,64);
    }
    float weight = Linked ? exp2f((total-peak)*0.00390625f) : multiplier;
    float b[8]={};
    #pragma unroll
    for(int j=0;j<B;++j) {
        Word x;
        if constexpr (Preload) x=held[j];
        else {
            int offset=index<Indexed,Cached>(base+j*width,pages,cache,first);
            x=*(const volatile Word*)(source+65536+offset);
        }
        #pragma unroll
        for(int c=0;c<8;++c) b[c]=fmaf(__uint_as_float(unsigned(x[c])<<16),weight,b[c]);
    }
    #pragma unroll
    for(int c=0;c<8;++c) total+=b[c];
    #ifdef SPARSE_SINK
    #pragma unroll
    for(int distance=32;distance;distance/=2) total+=__shfl_xor(total,distance,64);
    if(lane==0) out[blockIdx.x*(width/64)+wave]=total;
    #else
    out[base]=total;
    #endif
}
template<int M> int dispatch(const Word* data,const int* pages,float* out,int a,int b,int waves,int grid,mcStream_t stream) {
    #ifdef STATIC_BLOCK
    #define LAUNCH(B,W) chain<M,B,W><<<grid,W,0,stream>>>(data,pages,out,a)
    #define GO(B) { switch(waves){case 1: LAUNCH(B,64);break;case 2: LAUNCH(B,128);break; \
        case 4: LAUNCH(B,256);break;case 8: LAUNCH(B,512);break;default:return -1;} }
    #else
    #define GO(B) chain<M,B><<<grid,waves*64,0,stream>>>(data,pages,out,a)
    #endif
    switch(b){case 0:GO(0);break;case 2:GO(2);break;case 6:GO(6);break;
#ifdef LONG_OPERAND_TRAIN
    case 16:GO(16);break;case 32:GO(32);break;
#endif
    default:return -1;}
    return mcGetLastError();
}
extern "C" int run(const void* data,const int* pages,float* out,int mode,int a,int b,int waves,int grid,mcStream_t stream) {
    #define CASE(M) case M: return dispatch<M>((const Word*)data,pages,out,a,b,waves,grid,stream)
    switch(mode){CASE(0);CASE(1);CASE(2);CASE(3);CASE(4);CASE(5);CASE(6);CASE(7);}
    return -1;
}
