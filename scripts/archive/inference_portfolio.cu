// Lower the archived CTA, lane-pack, and tensor-axis mapping to native MACA.
#include <mc_runtime.h>
#include <stdint.h>

enum Operation { Mask, Concat, Repeat, Dequant };
enum Mapping { Cartesian, Linear, PackedRows };

template<class T, int V> struct Vector { typedef T type __attribute__((ext_vector_type(V))); };

template<class T, int V>
__device__ typename Vector<T,V>::type load(const T* source, int valid) {
    using Pack = typename Vector<T,V>::type;
    if (valid == V && reinterpret_cast<uintptr_t>(source) % sizeof(Pack) == 0)
        return *reinterpret_cast<const Pack*>(source);
    Pack values{};
    #pragma unroll
    for (int i=0;i<V;++i)
        if (i<valid) values[i]=source[i];
    return values;
}

template<int V>
__device__ void store(float* output, typename Vector<float,V>::type values, int valid) {
    using Pack = typename Vector<float,V>::type;
    if (valid == V && reinterpret_cast<uintptr_t>(output) % sizeof(Pack) == 0)
        *reinterpret_cast<Pack*>(output)=values;
    else {
        #pragma unroll
        for (int i=0;i<V;++i)
            if (i<valid) output[i]=values[i];
    }
}

constexpr int groups(int n,int d) { return (n+d-1)/d; }

template<Operation op, int B,int N,int L,int V>
__device__ void apply(const void* x,const void* y,float* result,int row,int col,int output_offset,int valid) {
    if (valid<=0) return;
    using Pack = typename Vector<float,V>::type;
    Pack values{};
    if constexpr (op==Mask) {
        auto data=load<float,V>((const float*)x+output_offset,valid);
        auto mask=load<uint8_t,V>((const uint8_t*)y+output_offset,valid);
        #pragma unroll
        for (int v=0;v<V;++v) values[v]=mask[v] ? -10000.0f : data[v];
    } else if constexpr (op==Concat) {
        const float* left=(const float*)x;
        const float* right=(const float*)y;
        if (col+valid<=L) values=load<float,V>(left+row*L+col,valid);
        else if (col>=L) values=load<float,V>(right+row*(N-L)+col-L,valid);
        else {
            #pragma unroll
            for (int v=0;v<V;++v)
                if (v<valid) values[v]=col+v<L ? left[row*L+col+v] : right[row*(N-L)+col+v-L];
        }
    } else if constexpr (op==Repeat) {
        float value=((const float*)x)[row*N+col];
        #pragma unroll
        for (int v=0;v<V;++v) values[v]=value;
    } else if constexpr (op==Dequant) {
        auto q=load<int8_t,V>((const int8_t*)x+output_offset,valid);
        auto scale=load<float,V>((const float*)y+col,valid);
        #pragma unroll
        for (int v=0;v<V;++v) values[v]=float(q[v])*scale[v];
    }
    store<V>(result+output_offset,values,valid);
}

template<Operation op, Mapping mapping, int B,int N,int L,int TB,int TN,int TR,int TH,int V>
__global__ void portfolio(const void* x,const void* y,float* output) {
    if constexpr (mapping==Linear) {
        // Flat masks may safely cross a row: both inputs follow the output's layout.
        static_assert(op==Mask);
        const int offset=(blockIdx.x*TH+threadIdx.x)*V;
        apply<op,B,N,L,V>(x,y,output,0,0,offset,min(V,B*N-offset));
    } else if constexpr (mapping==PackedRows) {
        const int pack=blockIdx.x*TH+threadIdx.x;
        const int row=pack/groups(N,V), col=(pack%groups(N,V))*V;
        if (row<B) apply<op,B,N,L,V>(x,y,output,row,col,row*N+col,min(V,N-col));
    } else if constexpr (op==Repeat) {
        constexpr int repeats=3, packets=groups(TR,V);
        const int begin_r=(blockIdx.x%groups(repeats,TR))*TR;
        const int outer=blockIdx.x/groups(repeats,TR);
        const int begin_col=(outer%groups(N,TN))*TN, begin_row=(outer/groups(N,TN))*TB;
        for (int p=threadIdx.x;p<TB*TN*packets;p+=TH) {
            const int cell=p/packets, row=begin_row+cell/TN, col=begin_col+cell%TN;
            const int local_r=(p%packets)*V, r=begin_r+local_r;
            if (row<B && col<N)
                apply<op,B,N,L,V>(x,y,output,row,col,(row*N+col)*repeats+r,min(V,min(TR-local_r,repeats-r)));
        }
    } else {
        constexpr int packs=groups(TN,V);
        const int begin_row=(blockIdx.x/groups(N,TN))*TB, begin_col=(blockIdx.x%groups(N,TN))*TN;
        for (int p=threadIdx.x;p<TB*packs;p+=TH) {
            const int row=begin_row+p/packs, local_col=(p%packs)*V, col=begin_col+local_col;
            if (row<B)
                apply<op,B,N,L,V>(x,y,output,row,col,row*N+col,min(V,min(TN-local_col,N-col)));
        }
    }
}

#include "portfolio_bindings.inc"
