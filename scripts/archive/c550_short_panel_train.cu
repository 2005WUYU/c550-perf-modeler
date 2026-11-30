// Equal BIO and arithmetic width, one CTA with 1, 2 or 4 serialized on-chip consumers.
#include <mc_runtime.h>
#include <cstdint>
#include <cmath>
using Word=uint16_t __attribute__((ext_vector_type(8)));
template<int W,int Parts> __global__ void panels(const Word* src,const int* pages,float* out,int a,int b) {
    constexpr int Threads=W*64;
    int t=threadIdx.x, base=blockIdx.x*Threads+t;
    __shared__ int cache[64];
    int first=(base-t)>>9,needed=(((base-t)&511)+Threads*(a>b?a:b)+511)/512;
    if(t<needed)cache[t]=pages[(first+t)&127];
    __syncthreads();
    float total=0, factor=float((t%8)+1)/16;
    #pragma unroll 1
    for(int stage=0;stage<Parts;++stage) {
        float local[8]={};
        for(int i=stage*(a/Parts);i<(stage+1)*(a/Parts);++i) {
            int addr=base+i*Threads;
            Word x=*(const volatile Word*)(src+cache[(addr>>9)-first]*512+(addr&511));
            #pragma unroll
            for(int c=0;c<8;++c)local[c]=fmaf(__uint_as_float(unsigned(x[c])<<16),factor,local[c]);
        }
        float sum=0;
        #pragma unroll
        for(int c=0;c<8;++c)sum+=local[c];
        float weight=exp2f(sum/256);
        float value[8]={};
        for(int j=stage*(b/Parts);j<(stage+1)*(b/Parts);++j) {
            int addr=base+j*Threads;
            Word x=*(const volatile Word*)(src+65536+cache[(addr>>9)-first]*512+(addr&511));
            #pragma unroll
            for(int c=0;c<8;++c)value[c]=fmaf(__uint_as_float(unsigned(x[c])<<16),weight,value[c]);
        }
        #pragma unroll
        for(int c=0;c<8;++c)sum+=value[c];
        total=fmaf(total,0.5f,sum);
    }
    #pragma unroll
    for(int step=32;step;step/=2)total+=__shfl_xor(total,step,64);
    if(t%64==0)out[blockIdx.x*W+t/64]=total;
}
template<int W> int issue(const Word* s,const int* table,float* out,int parts,int a,int b,int grid,mcStream_t stream) {
    #define GO(P) panels<W,P><<<grid,W*64,0,stream>>>(s,table,out,a,b)
    switch(parts) {case 1: GO(1);break;case 2: GO(2);break;case 4: GO(4);break;}
    return mcGetLastError();
}
extern "C" int run(const void* s,const int* table,float* out,int waves,int parts,int a,int b,int grid,mcStream_t stream) {
    if(waves==1)return issue<1>((const Word*)s,table,out,parts,a,b,grid,stream);
    return issue<8>((const Word*)s,table,out,parts,a,b,grid,stream);
}
