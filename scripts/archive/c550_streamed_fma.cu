// One operand comes from BF16 memory, the other lives in registers.
// Straight-line independent accumulators allow loads/conversions to overlap FMA.
#include <mc_runtime.h>
#include <cstdint>
template<int E> struct LaneWord { using type=uint16_t __attribute__((ext_vector_type(E))); };
template<int E,int ILP> __global__ void streamed(const typename LaneWord<E>::type* input,const float* weights,
                                                 float* out,int rounds,int active) {
    using Word=typename LaneWord<E>::type;
    const int lane=threadIdx.x;
    if(lane/64>=active) return;
    float alpha[E], acc[ILP][E]={};
    #pragma unroll
    for (int c=0;c<E;++c) alpha[c]=weights[lane*E+c];
    for (int i=0;i<rounds;++i) {
        Word vec[ILP];
        #pragma unroll
        for (int j=0;j<ILP;++j)
            vec[j]=*reinterpret_cast<const volatile Word*>(input+(((blockIdx.x+i)*ILP+j)&127)*512+lane);
        #pragma unroll
        for (int j=0;j<ILP;++j) {
            #pragma unroll
            for(int c=0;c<E;++c) {
                float x=__uint_as_float(unsigned(vec[j][c])<<16);
                acc[j][c]=fmaf(x,alpha[c],acc[j][c]);
            }
        }
    }
    float sum=0;
    #pragma unroll
    for(int j=0;j<ILP;++j) {
        #pragma unroll
        for(int c=0;c<E;++c) sum+=acc[j][c];
    }
    out[blockIdx.x*512+lane]=sum;
}
template<int E> int run(const void* input,const float* weights,float* out,int ilp,int waves,int grid,int rounds,mcStream_t stream) {
    using V=typename LaneWord<E>::type;
    #define LOAD(J) streamed<E,J><<<grid,512,0,stream>>>((const V*)input,weights,out,rounds,waves)
    if(ilp==1) LOAD(1); else if(ilp==4) LOAD(4); else LOAD(8);
    return mcGetLastError();
}
extern "C" int issue(const void* input,const float* weights,float* out,int bytes,int ilp,int waves,int grid,int rounds,mcStream_t stream) {
    #define CALL(E) return run<E>(input,weights,out,ilp,waves,grid,rounds,stream)
    switch(bytes) {case 2: CALL(1); case 4: CALL(2); case 8: CALL(4); case 16: CALL(8);}
    return -1;
}
