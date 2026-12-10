// Native implementations for the three archived KernelSpec schedules.
#include <mc_runtime.h>
#include <stdint.h>

template<class T, int V> struct Packet {
    typedef T type __attribute__((ext_vector_type(V)));
};

template<class T, int V>
__device__ typename Packet<T,V>::type read_packet(const T* data, int valid) {
    using P = typename Packet<T,V>::type;
    if (valid >= V && reinterpret_cast<uintptr_t>(data) % sizeof(P) == 0)
        return *reinterpret_cast<const P*>(data);
    P value{};
    #pragma unroll
    for (int i=0;i<V;++i)
        if (i<valid) value[i]=data[i];
    return value;
}

template<class T, int V>
__device__ void write_packet(T* data, typename Packet<T,V>::type v, int valid) {
    using P = typename Packet<T,V>::type;
    if (valid >= V && reinterpret_cast<uintptr_t>(data) % sizeof(P) == 0) {
        *reinterpret_cast<P*>(data)=v;
    } else {
        #pragma unroll
        for (int i=0;i<V;++i)
            if (i<valid) data[i]=v[i];
    }
}

constexpr int divide_up(int n,int d) { return (n+d-1)/d; }

template<int B,int K,int D,int TB,int TD,int TH,int V>
__global__ void embedding_bag_sum(const float* table,const int64_t* ids,float* output) {
    constexpr int packs=divide_up(TD,V);
    // Lanes with equal column-vector ownership reduce different positions in the bag.
    constexpr int lanes=packs>32 ? 64 : packs>16 ? 32 : packs>8 ? 16 : packs>4 ? 8 : packs>2 ? 4 : packs>1 ? 2 : 1;
    constexpr int parts=64/lanes;
    const int lane=threadIdx.x%64, wave=threadIdx.x/64;
    const int first_row=(blockIdx.x/divide_up(D,TD))*TB;
    const int first_col=(blockIdx.x%divide_up(D,TD))*TD;
    for (int task=wave;task<TB*divide_up(packs,lanes);task+=TH/64) {
        const int row=first_row+task/divide_up(packs,lanes);
        const int offset=(task%divide_up(packs,lanes)*lanes+lane%lanes)*V;
        const int col=first_col+offset;
        const int valid=min(V,min(TD-offset,D-col));
        typename Packet<float,V>::type acc{};
        if (row<B && valid>0) {
            for (int k=lane/lanes;k<K;k+=parts) {
                const int64_t lookup=ids[row*K+k];
                acc+=read_packet<float,V>(table+lookup*D+col,valid);
            }
        }
        #pragma unroll
        for (int stride=32;stride>=lanes;stride/=2) {
            #pragma unroll
            for (int v=0;v<V;++v) acc[v]+=__shfl_xor(acc[v],stride,64);
        }
        if (row<B && lane<lanes && valid>0)
            write_packet<float,V>(output+row*D+col,acc,valid);
    }
}

template<int B,int C,int H,int W,int T0,int T1,int T2,int T3,int T4,int T5,int TH,int V>
__global__ void space_to_depth(const uint16_t* input,uint16_t* output) {
    constexpr int dim[6]={B,C,2,2,H/2,W/2}, tile[6]={T0,T1,T2,T3,T4,T5};
    constexpr int per_line=divide_up(T5,V);
    int begin[6], tile_id=blockIdx.x;
    #pragma unroll
    for (int i=5;i>=0;--i) {
        const int groups=divide_up(dim[i],tile[i]);
        begin[i]=tile_id%groups*tile[i];
        tile_id/=groups;
    }
    for (int pack=threadIdx.x;pack<T0*T1*T2*T3*T4*per_line;pack+=TH) {
        int coord[6], local=pack/per_line;
        coord[5]=begin[5]+(pack%per_line)*V;
        bool live=true;
        #pragma unroll
        for (int i=4;i>=0;--i) {
            coord[i]=begin[i]+local%tile[i];
            local/=tile[i];
            live=live && coord[i]<dim[i];
        }
        const int valid=min(V,min(T5-(pack%per_line)*V,dim[5]-coord[5]));
        if (!live || valid<=0) continue;
        const int plane=coord[0]*C+coord[1];
        const int src=(plane*H+coord[4]*2+coord[2])*W+coord[5]*2+coord[3];
        const int dst=(((plane*2+coord[2])*2+coord[3])*(H/2)+coord[4])*(W/2)+coord[5];
        typename Packet<uint16_t,V>::type values{};
        #pragma unroll
        for (int v=0;v<V;++v) if (v<valid) values[v]=input[src+2*v];
        write_packet<uint16_t,V>(output+dst,values,valid);
    }
}

template<int B,int N,int TB,int TN,int TH,int V>
__global__ void preemphasis(const float* input,float* output) {
    constexpr int width=N-1, packets=divide_up(TN,V);
    const int first_row=(blockIdx.x/divide_up(width,TN))*TB;
    const int first_col=(blockIdx.x%divide_up(width,TN))*TN;
    for (int pack=threadIdx.x;pack<TB*packets;pack+=TH) {
        const int row=first_row+pack/packets, local=pack%packets*V, col=first_col+local;
        const int valid=min(V,min(TN-local,width-col));
        if (row<B && valid>0) {
            const float* a=input+row*N+col;
            auto left=read_packet<float,V>(a,valid);
            auto right=read_packet<float,V>(a+1,valid);
            typename Packet<float,V>::type values{};
            #pragma unroll
            for (int v=0;v<V;++v) {
                // PyTorch materializes a rounded FP32 multiply before the subtraction.
                union { float value; uint32_t bits; } product;
                product.value=0.9375f*left[v];
                asm volatile("" : "+r"(product.bits));
                values[v]=right[v]-product.value;
            }
            write_packet<float,V>(output+row*width+col,values,valid);
        }
    }
}

#include "cross_domain_bindings.inc"
