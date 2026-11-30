// Independent finite producer/wait/consume experiments. Every CTA gets disjoint panels.
#include <mc_runtime.h>
#include <cstdint>
using Vec = unsigned __attribute__((ext_vector_type(4)));
enum Mode { Scaffold, Barrier, Consumer, Producer, Combined };

__device__ unsigned long long timestamp() {
    asm volatile("" ::: "memory");
    auto t = clock64();
    asm volatile("" ::: "memory");
    return t;
}

template<int T, Mode Path, bool Clock>
__global__ void finite_panels(const Vec* src, unsigned* out, unsigned long long* ticks, int panels) {
    __shared__ __align__(16) Vec shared[T];
    const int lane = threadIdx.x;
    // Read a different wave's value for multi-wave CTAs; a next lane for one wave.
    const int peer = (lane + (T == 64 ? 1 : 64)) % T;
    reinterpret_cast<volatile unsigned*>(shared)[4 * lane] = lane + 1;
    __syncthreads();
    unsigned acc = 0;
    unsigned long long start=0, issued=0, ready=0, consumed=0, reused=0;
    if constexpr (Clock) start = timestamp();
    #pragma unroll 1
    for (int panel = 0; panel < panels; ++panel) {
        if constexpr (Path == Producer || Path == Combined) {
            const Vec* addr = src + (blockIdx.x * panels + panel) * T + lane;
            __builtin_mxc_ldg_b128_bsm(shared+lane, const_cast<Vec*>(addr), 0,-1,true,true,false,true);
        }
        if constexpr (Clock) { if (panel == 0) issued = timestamp(); }
        if constexpr (Path != Scaffold) {
            __builtin_mxc_arrive(64);
            __syncthreads();
        }
        if constexpr (Clock) { if (panel == 0) ready = timestamp(); }
        if constexpr (Path == Consumer || Path == Combined) {
            acc += reinterpret_cast<volatile unsigned*>(shared)[4 * peer];
            if constexpr (Clock) asm volatile("" : "+r"(acc) :: "memory");
        }
        if constexpr (Clock) { if (panel == 0) consumed = timestamp(); }
        if constexpr (Path != Scaffold) __syncthreads();
        if constexpr (Clock) { if (panel == 0) reused = timestamp(); }
    }
    if constexpr (Clock) {
        auto end = timestamp();
        if ((lane % 64) == 0) {
            auto r = ticks + (blockIdx.x * (T/64) + lane/64) * 5;
            r[0]=issued-start; r[1]=ready-start; r[2]=consumed-start; r[3]=reused-start; r[4]=end-start;
        }
    }
    out[blockIdx.x*T+lane] = acc;
}

template<int T, bool C>
int run(int mode,const Vec* src,unsigned* out,unsigned long long* ticks,int ctas,int panels,mcStream_t s) {
    #define PATH(value) case value: finite_panels<T,value,C><<<ctas,T,0,s>>>(src,out,ticks,panels);break
    switch(mode){PATH(Scaffold); PATH(Barrier); PATH(Consumer); PATH(Producer); PATH(Combined); default:return -1;}
    #undef PATH
    return mcGetLastError();
}
extern "C" int launch(int t,int mode,int clock,const Vec* src,unsigned* out,unsigned long long* ticks,int ctas,int panels,mcStream_t s) {
    if(t==64)return clock?run<64,true>(mode,src,out,ticks,ctas,panels,s):run<64,false>(mode,src,out,ticks,ctas,panels,s);
    if(t==256)return clock?run<256,true>(mode,src,out,ticks,ctas,panels,s):run<256,false>(mode,src,out,ticks,ctas,panels,s);
    return -1;
}

__global__ void stream_read(const Vec* src, unsigned* sink, int vectors) {
    const int tid = threadIdx.x + blockIdx.x*blockDim.x;
    unsigned value=0;
    for(int j=tid;j<vectors;j+=blockDim.x*gridDim.x) {
        const auto u = reinterpret_cast<const volatile Vec*>(src)[j];
        value += u[0]+u[1]+u[2]+u[3];
    }
    sink[tid]=value;
}
extern "C" int prepare_read(const Vec* src,unsigned* sink,int vectors,int blocks,mcStream_t s) {
    stream_read<<<blocks,256,0,s>>>(src,sink,vectors); return mcGetLastError();
}
__global__ void spin_kernel(unsigned long long* dst, unsigned ticks) {
    const auto t=clock64(); unsigned long long span;
    do {span=clock64()-t;} while(span<ticks);
    if(!threadIdx.x)dst[0]=span;
}
extern "C" int spin(unsigned long long* dst,unsigned ticks,mcStream_t s) {
    spin_kernel<<<1,64,0,s>>>(dst,ticks);return mcGetLastError();
}
