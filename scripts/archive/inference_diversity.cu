#include <mc_runtime.h>
#include <stdint.h>
#include <math.h>

enum Op { Silu, Transpose, Embedding, Clamp };
enum Mapping { Cartesian, Linear, PackedRows, WaveRows };

template<int V> using Pack = float __attribute__((ext_vector_type(V)));

template<int V> __device__ Pack<V> read_pack(const float* src, int valid) {
    if (valid == V && reinterpret_cast<uintptr_t>(src) % sizeof(Pack<V>) == 0)
        return *reinterpret_cast<const Pack<V>*>(src);
    Pack<V> value{};
    #pragma unroll
    for(int i=0;i<V;++i)
        if (i < valid) value[i] = src[i];
    return value;
}

template<int V> __device__ void write_pack(float* dst, Pack<V> value, int valid) {
    if (valid == V && reinterpret_cast<uintptr_t>(dst) % sizeof(Pack<V>) == 0) {
        *reinterpret_cast<Pack<V>*>(dst) = value;
    } else {
        #pragma unroll
        for(int i=0;i<V;++i)
            if (i < valid) dst[i] = value[i];
    }
}

template<Op op, int R, int C, int V>
__device__ void transform(const float* x,const long long* ids,float* y,int row,int col,int start,int valid) {
    if (valid <= 0) return;
    Pack<V> value{};
    if constexpr (op == Transpose) {
        #pragma unroll
        for(int i=0;i<V;++i) if(i<valid) value[i]=x[(col+i)*R+row];
    } else if constexpr (op == Embedding) {
        value=read_pack<V>(x+ids[row]*C+col,valid);
    } else {
        value=read_pack<V>(x+start,valid);
        #pragma unroll
        for(int i=0;i<V;++i) {
            if constexpr(op == Silu) value[i]=value[i]/(1.0f+expf(-value[i]));
            if constexpr(op == Clamp) value[i]=fminf(5.5f,fmaxf(value[i],-4.25f));
        }
    }
    write_pack<V>(y+start,value,valid);
}

constexpr int ceil_div(int x,int t) {return (x+t-1)/t;}
template<Op op,Mapping mode,int R,int C,int TR,int TC,int TH,int V>
__global__ void diversity(const float* x,const long long* ids,float* y) {
    if constexpr(mode==Linear) {
        int offset=(blockIdx.x*TH+threadIdx.x)*V;
        transform<op,R,C,V>(x,ids,y,0,0,offset,min(V,R*C-offset));
    } else if constexpr(mode==PackedRows) {
        int pack=blockIdx.x*TH+threadIdx.x, row=pack/ceil_div(C,V), col=(pack%ceil_div(C,V))*V;
        if(row<R) transform<op,R,C,V>(x,ids,y,row,col,row*C+col,min(V,C-col));
    } else {
        int start_row=(blockIdx.x/ceil_div(C,TC))*TR;
        int start_col=(blockIdx.x%ceil_div(C,TC))*TC;
        if constexpr(mode==WaveRows) {
            int row=start_row+threadIdx.x/64;
            for(int local=(threadIdx.x%64)*V;local<TC;local+=64*V) {
                int col=start_col+local;
                if(row<R) transform<op,R,C,V>(x,ids,y,row,col,row*C+col,min(V,min(TC-local,C-col)));
            }
        } else {
            constexpr int packs_per_row=ceil_div(TC,V);
            for(int p=threadIdx.x;p<TR*packs_per_row;p+=TH) {
                int row=start_row+p/packs_per_row, local=(p%packs_per_row)*V, col=start_col+local;
                if(row<R) transform<op,R,C,V>(x,ids,y,row,col,row*C+col,min(V,min(TC-local,C-col)));
            }
        }
    }
}
#include "diversity_bindings.inc"
