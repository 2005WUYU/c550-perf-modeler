// Single-query GQA. The MMA operand layout is the one used by operator_native_panel.cu.
#include <mc_runtime.h>
#include <cstdint>
#include <cmath>

using Word = uint16_t;
using Pair = int __attribute__((ext_vector_type(2)));
using Four = float __attribute__((ext_vector_type(4)));

__device__ inline float widen(Word value) { return __uint_as_float(unsigned(value) << 16); }
__device__ inline Word narrow(float value) {
    unsigned bits = __float_as_uint(value);
    return Word((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
__device__ inline Pair packed(const Word (&x)[4]) {
    return Pair{int(unsigned(x[0]) | (unsigned(x[1]) << 16)),
                int(unsigned(x[2]) | (unsigned(x[3]) << 16))};
}
__device__ inline Pair read4(const Word* address) {
    return *reinterpret_cast<const Pair*>(address);
}
__device__ inline Word component(float p, int term) {
    Word x = narrow(p);
    for (int i=0; i<term; ++i) { p -= widen(x); x = narrow(p); }
    return x;
}
template<bool Maximum>
__device__ float wave_reduce(float v) {
    for (int distance = 32; distance; distance /= 2) {
        float peer = __shfl_xor(v, distance, 64);
        v = Maximum ? fmaxf(v, peer) : v + peer;
    }
    return v;
}
template<int TK, int TV, int Threads, bool StreamTerms, int Depth=0, int Pages=0, bool Leader=false>
__global__ void paged_fragments(const Word* q, const Word* pool, const int* pages, Word* out,
                                int length, int heads, int hk, int d, int pg) {
    constexpr int Waves = Threads / 64;
    __shared__ float score[TK], context[TV], partial[Waves], state[3];
    const int thread = threadIdx.x, wave = thread/64, lane = thread%64;
    const int head = blockIdx.y, col0=blockIdx.x*TV, field=head/(heads/hk);
    const int quad = (lane/16)*4, row = lane%16;
    constexpr bool Cache = Depth > 0;
    __shared__ int page_ids[Cache ? Pages : 1];
    Pair query_regs[Cache ? Depth / 16 : 1];
    if constexpr (Cache) {
        for (int page=thread; page<Pages; page+=Threads) page_ids[page]=pages[page];
        if (wave < (TK+15)/16) {
            #pragma unroll
            for (int step=0; step<Depth/16; ++step)
                query_regs[step]=read4(q+head*d+16*step+quad);
        }
    }
    for(int v=thread; v<TV; v+=Threads) context[v]=0;
    if (thread==0) {state[0]=-INFINITY; state[1]=0;}
    __syncthreads();
    for(int start=0; start<length; start+=TK) {
        for(int frag=wave; frag<(TK+15)/16; frag+=Waves) {
            int i = frag*16+row;
            bool valid = i<TK && start+i<length;
            int slot = valid ? (Cache ? page_ids[(start+i)/pg] : pages[(start+i)/pg])*pg+(start+i)%pg : 0;
            const Word* k = pool+(slot*hk+field)*(2*d);
            Four acc = {0,0,0,0};
            for(int depth=0; depth<(Cache ? Depth : d); depth+=16) {
                Pair a=Cache ? query_regs[depth/16] : read4(q+head*d+depth+quad);
                Pair b=valid ? read4(k+depth+quad) : Pair{0,0};
                acc=__builtin_mxc_mma_16x16x16bf16(a,b,acc);
            }
            if(lane<16 && i<TK) score[i]=valid ? acc[0]*rsqrtf(float(d)) : -INFINITY;
        }
        __syncthreads();
        if constexpr (Leader && TK <= 64) {
            // The entire score panel belongs to one wave. Broadcast the block
            // state after tile probabilities and the carried denominator agree.
            if (wave == 0) {
                float x=lane<TK ? score[lane] : -INFINITY;
                float maximum=fmaxf(state[0], wave_reduce<true>(x));
                float carry=expf(state[0]-maximum);
                float prob=expf(x-maximum);
                float total=wave_reduce<false>(prob);
                if (lane<TK) score[lane]=prob;
                if (lane==0) { state[1]=state[1]*carry+total; state[0]=maximum; state[2]=carry; }
            }
            __syncthreads();
        } else {
            float mx=-INFINITY;
            for(int i=thread;i<TK;i+=Threads) mx=fmaxf(mx,score[i]);
            mx=wave_reduce<true>(mx);
            if(lane==0) partial[wave]=mx;
            __syncthreads();
            if(wave==0) {
                float block_max=wave_reduce<true>(lane<Waves ? partial[lane] : -INFINITY);
                if(lane==0) {
                    float next=fmaxf(state[0],block_max);
                    state[2]=expf(state[0]-next);
                    state[0]=next;
                }
            }
            __syncthreads();
            float sum=0;
            for(int i=thread;i<TK;i+=Threads) {float p=expf(score[i]-state[0]);score[i]=p;sum+=p;}
            sum=wave_reduce<false>(sum);
            if(lane==0) partial[wave]=sum;
            __syncthreads();
            if(wave==0) {
                float block_sum=wave_reduce<false>(lane<Waves ? partial[lane] : 0.f);
                if(lane==0) state[1]=state[1]*state[2]+block_sum;
            }
        }
        for(int f=wave; f<(TV+15)/16; f+=Waves) {
            const int col=f*16+row;
            float merged=0;
            #pragma unroll
            for(int group=0; group<(StreamTerms ? 3 : 1); ++group) {
                constexpr int Parts=StreamTerms ? 1 : 3;
                Four accum[Parts] = {};
                for(int j=0;j<TK;j+=16) {
                    Word values[4]={}, weights[Parts][4]={};
                    #pragma unroll
                    for(int h=0;h<4;++h) {
                        int i=j+quad+h, pos=start+i;
                        if(i<TK && pos<length) {
                            int token=(Cache ? page_ids[pos/pg] : pages[pos/pg])*pg+pos%pg;
                            if(col<TV && col0+col<d) values[h]=pool[(token*hk+field)*2*d+d+col0+col];
                            float residue = score[i];
                            #pragma unroll
                            for(int term=0;term<Parts;++term) {
                                weights[term][h]=StreamTerms ? component(residue,group) : narrow(residue);
                                if(!StreamTerms) residue-=widen(weights[term][h]);
                            }
                        }
                    }
                    Pair b=packed(values);
                    #pragma unroll
                    for(int term=0;term<Parts;++term)
                        accum[term]=__builtin_mxc_mma_16x16x16bf16(packed(weights[term]),b,accum[term]);
                }
                #pragma unroll
                for(int term=0;term<Parts;++term) merged+=accum[term][0];
            }
            if(lane<16 && col<TV) context[col]=context[col]*state[2]+merged;
        }
        __syncthreads();
    }
    for(int col=thread;col<TV && col0+col<d;col+=Threads)
        out[head*d+col0+col]=narrow(context[col]/state[1]);
}
template<int TK,int TV,int Threads,bool Stream,int Depth=0,int Pages=0,bool Leader=false>
int enqueue(const Word* q,const Word* pool,const int* pages,Word* out,int length,int heads,int hk,int d,int pg,mcStream_t stream) {
    const void* fn=reinterpret_cast<const void*>(paged_fragments<TK,TV,Threads,Stream,Depth,Pages,Leader>);
    void* args[]={&q,&pool,&pages,&out,&length,&heads,&hk,&d,&pg};
    return mcLaunchKernel(fn,dim3((d+TV-1)/TV,heads),dim3(Threads),args,0,stream);
}
extern "C" int launch(int config,const Word* q,const Word* pool,const int* pages,Word* out,
                      int length,int heads,int hk,int d,int pg,mcStream_t stream) {
    switch(config) {
#include "paged_configs.inc"
        default:return mcErrorInvalidValue;
    }
}
