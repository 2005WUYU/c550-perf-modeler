#include <mc_runtime.h>
template<int Mode,int W = 0> __global__ void control(float* out) {
    if constexpr(Mode>0) {
        int t=threadIdx.x, lane=t%64, wave=t/64;
        if constexpr(Mode==1) {if(t==0) out[blockIdx.x]=1;}
        if constexpr(Mode==2) {if(lane==0) out[blockIdx.x*(blockDim.x/64)+wave]=1;}
        if constexpr(Mode==4) {if(lane==0) out[blockIdx.x*W+wave]=1;}
        if constexpr(Mode==5) {if(t==0) out[blockIdx.x*(blockDim.x/64)]=1;}
        if constexpr(Mode==6) {if(t==0) out[blockIdx.x*W]=1;}
        if constexpr(Mode==3) {
            float v=float(t+1);
            #pragma unroll
            for(int distance=32;distance;distance/=2) v+=__shfl_xor(v,distance,64);
            if(lane==0) out[blockIdx.x*(blockDim.x/64)+wave]=v;
        }
    }
}
extern "C" int baseline(float* out,int mode,int waves,int grid,mcStream_t stream) {
    #define CASE(M) case M: control<M><<<grid,waves*64,0,stream>>>(out);break
    #define STATIC(M) case M: if(waves==1) control<M,1><<<grid,64,0,stream>>>(out); \
        else control<M,8><<<grid,512,0,stream>>>(out); break
    switch(mode) {CASE(0);CASE(1);CASE(2);CASE(3);STATIC(4);CASE(5);STATIC(6);}
    return mcGetLastError();
}
