// The same value stripe is owned by the CTA in every variant. Vector and
// scalar issue both feed identical FP32 accumulators from the same BF16 values.
#include <mc_runtime.h>
#include <cstdint>
#include <cmath>

using Word = uint16_t;

template<int Elements>
struct alignas(Elements * sizeof(Word)) Pack { Word x[Elements]; };

template<int E, bool Scalar, bool VolatileVector=false>
__device__ inline Pack<E> load_values(const Word* p) {
    Pack<E> result;
    if constexpr (VolatileVector) {
        using Vec = Word __attribute__((ext_vector_type(E)));
        const Vec vector = *reinterpret_cast<const volatile Vec*>(p);
        #pragma unroll
        for (int j=0; j<E; ++j) result.x[j]=vector[j];
        return result;
    }
    if constexpr (!Scalar) return *reinterpret_cast<const Pack<E>*>(p);
    const volatile Word* v = p;
    #pragma unroll
    for (int i=0; i<E; ++i) result.x[i] = v[i];
    return result;
}

__device__ inline float widen(Word x) { return __uint_as_float(unsigned(x) << 16); }
__device__ inline Word narrow(float x) {
    unsigned b = __float_as_uint(x);
    return Word((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

// Storage=0 reads the page table; 1 uses physical token number directly in
// the same packed pool; 2 consumes a cache of contiguous V values only.
template<int TV, int Threads, int E, bool Scalar, bool ParallelMerge, int Storage, bool Whole, bool VolatileVector>
__global__ void paged_pv(const Word* pool, const int* table, const float* probabilities,
                         Word* out, int n, int heads, int hk, int d, int pg) {
    constexpr int LanesPerToken = TV/E, Waves = Threads/64;
    __shared__ float wave_sums[Waves][TV];
    const int tid = threadIdx.x, wave = tid/64, lane = tid%64;
    const int head = blockIdx.y, kv = head/(heads/hk), first = blockIdx.x*TV;
    const int field = (lane%LanesPerToken)*E;
    extern __shared__ float scores[];
    __shared__ float wave_statistics[Waves], normalizer;
    if constexpr (Whole) {
        // One subgroup contracts the contiguous depth of each key. Only the
        // physical page addresses vary. Neither logits nor probabilities leave the CTA.
        const int key_lanes = min(64,d/4);
        const Word* q = reinterpret_cast<const Word*>(probabilities) + head*d;
        for (int token=tid/key_lanes; token<n; token+=Threads/key_lanes) {
            const int slot=table[token/pg]*pg+token%pg;
            float sum=0;
            for (int c=(lane%key_lanes)*4; c<d; c+=key_lanes*4) {
                const auto q4=load_values<4,false>(q+c);
                const auto k4=load_values<4,false>(pool+(slot*hk+kv)*2*d+c);
                #pragma unroll
                for (int j=0;j<4;++j) sum=fmaf(widen(q4.x[j]),widen(k4.x[j]),sum);
            }
            for (int offset=key_lanes/2;offset;offset/=2) sum+=__shfl_xor(sum,offset,64);
            if (lane%key_lanes==0) scores[token]=sum*rsqrtf(float(d));
        }
        __syncthreads();
        float maximum=-INFINITY;
        for (int i=tid;i<n;i+=Threads) maximum=fmaxf(maximum,scores[i]);
        #pragma unroll
        for (int step=32;step;step/=2) maximum=fmaxf(maximum,__shfl_xor(maximum,step,64));
        if (lane==0) wave_statistics[wave]=maximum;
        __syncthreads();
        if (wave==0) {
            float x=lane<Waves?wave_statistics[lane]:-INFINITY;
            #pragma unroll
            for (int step=Waves/2;step;step/=2) x=fmaxf(x,__shfl_xor(x,step,64));
            if (lane==0) normalizer=x;
        }
        __syncthreads();
        const float shift=normalizer;
        float denominator=0;
        for (int i=tid;i<n;i+=Threads) {
            const float p=expf(scores[i]-shift);
            scores[i]=p;
            denominator+=p;
        }
        #pragma unroll
        for (int step=32;step;step/=2) denominator+=__shfl_xor(denominator,step,64);
        if (lane==0) wave_statistics[wave]=denominator;
        __syncthreads();
        if (wave==0) {
            float x=lane<Waves?wave_statistics[lane]:0.f;
            #pragma unroll
            for (int step=Waves/2;step;step/=2) x+=__shfl_xor(x,step,64);
            if (lane==0) normalizer=x;
        }
        // The PV handoff barrier below also publishes the denominator.
    }
    float acc[E] = {};
    for (int t=tid/LanesPerToken; t<n; t+=Threads/LanesPerToken) {
        const int slot = Storage==0 ? table[t/pg]*pg+t%pg : t;
        const int row = slot*hk+kv;
        const Word* base = Storage==2 ? pool+row*d : pool+(2*row+1)*d;
        const float p = Whole ? scores[t] : probabilities[head*n+t];
        const Pack<E> values=load_values<E,Scalar,VolatileVector>(base+first+field);
        #pragma unroll
        for (int j=0; j<E; ++j) acc[j]=fmaf(p,widen(values.x[j]),acc[j]);
    }
    #pragma unroll
    for (int offset=32; offset>=LanesPerToken; offset/=2) {
        #pragma unroll
        for (int j=0; j<E; ++j) acc[j]+=__shfl_xor(acc[j],offset,64);
    }
    if (lane < LanesPerToken) {
        #pragma unroll
        for (int j=0; j<E; ++j) wave_sums[wave][field+j]=acc[j];
    }
    __syncthreads();
    if constexpr (ParallelMerge) {
        if (tid < Waves*TV) {
            const int col=tid/Waves, owner=tid%Waves;
            float x=wave_sums[owner][col];
            #pragma unroll
            for (int step=Waves/2; step; step/=2) x+=__shfl_xor(x,step,64);
            if (owner==0) out[head*d+first+col]=narrow(Whole ? x/normalizer : x);
        }
    } else if (tid<TV) {
        float x=wave_sums[0][tid];
        #pragma unroll
        for (int w=1; w<Waves; ++w) x+=wave_sums[w][tid];
        out[head*d+first+tid]=narrow(Whole ? x/normalizer : x);
    }
}

template<int TV,int Threads,int E,bool Scalar,bool Merge,int Storage,bool Whole,bool VolatileVector>
int enqueue(const Word* pool,const int* table,const float* p,Word* out,
            int n,int heads,int hk,int d,int pg,mcStream_t stream) {
    paged_pv<TV,Threads,E,Scalar,Merge,Storage,Whole,VolatileVector><<<dim3(d/TV,heads),Threads,Whole?n*sizeof(float):0,stream>>>(
        pool,table,p,out,n,heads,hk,d,pg);
    return int(mcGetLastError());
}

extern "C" int run(int index,const Word* pool,const int* ids,const float* p,Word* out,
                   int n,int h,int hk,int d,int pg,mcStream_t stream) {
    switch(index) {
#include "pv_cases.inc"
    default:return -1;
    }
}
