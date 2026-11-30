// Independent vector addresses per operand. Invalid packs and misaligned rows use scalar loads.
#include <mc_runtime.h>
#include <cstdint>
#include <cmath>

template<int V> using Pack = float __attribute__((ext_vector_type(V)));

template<int V> __device__ Pack<V> read_pack(const float* ptr, int count) {
    if (count == V && !(reinterpret_cast<uintptr_t>(ptr) % alignof(Pack<V>)))
        return *reinterpret_cast<const Pack<V>*>(ptr);
    Pack<V> p{};
    #pragma unroll
    for (int i=0;i<V;++i) if (i<count) p[i]=ptr[i];
    return p;
}

template<int V> __device__ void write_pack(float* ptr, Pack<V> p, int count) {
    if (count == V && !(reinterpret_cast<uintptr_t>(ptr) % alignof(Pack<V>))) {
        *reinterpret_cast<Pack<V>*>(ptr) = p;
        return;
    }
    #pragma unroll
    for (int i=0;i<V;++i) if (i<count) ptr[i]=p[i];
}

template<class Expr,int V,int SA,int SB,int C>
__device__ void evaluate_pack(const float* x,const float* y,float* z,int row,int col,int end) {
    const int count = min(V,end-col);
    auto a=read_pack<V>(x+row*SA+col,count);
    auto b=read_pack<V>(y+row*SB+col,count);
    Pack<V> out{};
    #pragma unroll
    for (int i=0;i<V;++i) out[i]=Expr::evaluate(a[i],b[i]);
    write_pack<V>(z+row*C+col,out,count);
}

template<class Expr,int R,int C,int SA,int SB,int TR,int TC,int TH,int V,bool Row>
__global__ void pitched_map(const float* x,const float* y,float* z) {
    if constexpr (Row) {
        constexpr int packs=(C+V-1)/V;
        const int pos=blockIdx.x*TH+threadIdx.x, row=pos/packs;
        if (row<R) evaluate_pack<Expr,V,SA,SB,C>(x,y,z,row,(pos%packs)*V,C);
    } else {
        const int row0=blockIdx.y*TR, col0=blockIdx.x*TC;
        constexpr int slots=(TC+V-1)/V;
        const int end=min(col0+TC,C);
        for (int pos=threadIdx.x;pos<TR*slots;pos+=TH) {
            const int row=row0+pos/slots, col=col0+pos%slots*V;
            if (row<R && col<end) evaluate_pack<Expr,V,SA,SB,C>(x,y,z,row,col,end);
        }
    }
}

#include "pitched_bindings.inc"
