// Latency of a recurrent scalar max/sum broadcast over one participating CTA.
// Keep the same scalar recurrence, lane work and output for all modes.
#include <mc_runtime.h>
#include <cmath>
template<int Waves, int Mode, bool Maximum>
__global__ void collective(const float* seed, float* out, int rounds) {
    __shared__ float partial[Waves];
    int lane=threadIdx.x%64, wave=threadIdx.x/64;
    float value=seed[threadIdx.x];
    for (int iter=0;iter<rounds;++iter) {
        value=fmaf(value,0.375f,float((lane+wave+iter)%8)*0.03125f);
        if constexpr (Mode != 0) {
            #pragma unroll
            for (int distance=32;distance;distance/=2) {
                float peer=__shfl_xor(value,distance,64);
                value = Maximum ? fmaxf(value,peer) : value+peer;
            }
            if constexpr (Mode == 2 && Waves > 1) {
                if (lane==0) partial[wave]=value;
                __syncthreads();
                // Every wave consumes all wave partials. No separate owner or
                // redundant CTA-wide broadcast through memory is needed.
                value=lane<Waves ? partial[lane] : (Maximum ? -INFINITY : 0.0f);
                #pragma unroll
                for (int distance=Waves/2;distance;distance/=2) {
                    float peer=__shfl_xor(value,distance,64);
                    value=Maximum ? fmaxf(value,peer) : value+peer;
                }
                value=__shfl(value,0,64);
                __syncthreads();
            }
            if constexpr (!Maximum) value*=1.0f/(64*(Mode==2 ? Waves : 1));
        }
    }
    out[blockIdx.x*blockDim.x+threadIdx.x]=value;
}
template<int Waves> int run(const float* input,float* output,int mode,int maximum,int grid,int trips,mcStream_t stream) {
    #define RUN(M,X) collective<Waves,M,X><<<grid,Waves*64,0,stream>>>(input,output,trips)
    if (mode==0) RUN(0,false);
    else if (mode==1 && maximum) RUN(1,true);
    else if (mode==1) RUN(1,false);
    else if (maximum) RUN(2,true);
    else RUN(2,false);
    return mcGetLastError();
}
extern "C" int issue(const float* input,float* output,int waves,int mode,int maximum,int grid,int trips,mcStream_t stream) {
    switch (waves) {
    case 1: return run<1>(input,output,mode,maximum,grid,trips,stream);
    case 2: return run<2>(input,output,mode,maximum,grid,trips,stream);
    case 4: return run<4>(input,output,mode,maximum,grid,trips,stream);
    case 8: return run<8>(input,output,mode,maximum,grid,trips,stream);
    }
    return -1;
}
