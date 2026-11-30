// Two independent producer panels and two waits per loop. Mode only moves
// which side of the first wait the second panel is fetched on.
#include <mc_runtime.h>
using V4 = unsigned __attribute__((ext_vector_type(4)));

template<int Threads, int Width>
__device__ void fill(const V4* src, V4* dst, int row_count, unsigned panel) {
    constexpr int vecs = Width / 8;
    for (int v = threadIdx.x; v < row_count * vecs; v += Threads) {
        const unsigned row = v / vecs;
        const unsigned col = (v % vecs) ^ (row & (vecs-1));
        // 16 physical K panels per row, two resident matrices in separate ranges.
        const unsigned addr = (row * 16 + (panel & 15)) * vecs + col;
        __builtin_mxc_ldg_b128_bsm(dst+v, const_cast<V4*>(src+addr),0,-1,true,true,false,true);
    }
}

template<int Threads, int Width, int Mode>
__global__ void windows(const V4* src, unsigned* out, int trips) {
    constexpr int rows_a = 32, rows_b = 16, vectors = Width/8;
    constexpr int storage = (rows_a + rows_b)*vectors;
    __shared__ __align__(16) V4 slots[2*storage];
    auto launch_panel = [&](unsigned t) {
        V4* dst = slots + (t&1)*storage;
        fill<Threads,Width>(src,dst,rows_a,t);
        fill<Threads,Width>(src+rows_a*16*vectors,dst+rows_a*vectors,rows_b,t);
    };
    for (int base=0; base<trips; base+=2) {
        if constexpr (Mode!=0) launch_panel(base);
        if constexpr (Mode==2) launch_panel(base+1);
        __builtin_mxc_arrive(64);
        __syncthreads();
        if constexpr (Mode==1) launch_panel(base+1);
        __builtin_mxc_arrive(64);
        __syncthreads();
    }
    if (!threadIdx.x) {
        if constexpr (Mode==0) out[blockIdx.x]=0;
        else out[blockIdx.x]=slots[0][0]+slots[storage][0];
    }
}

template<int Threads,int Width>
int run(int mode, const V4* in, unsigned* out, int grid, int steps,mcStream_t stream) {
    switch(mode){
        case 0: windows<Threads,Width,0><<<grid,Threads,0,stream>>>(in,out,steps); break;
        case 1: windows<Threads,Width,1><<<grid,Threads,0,stream>>>(in,out,steps); break;
        case 2: windows<Threads,Width,2><<<grid,Threads,0,stream>>>(in,out,steps); break;
        default: return -1;
    }
    return mcGetLastError();
}
template<int Threads>
int width_chooser(int width,int mode,const V4* in,unsigned* out,int grid,int steps,mcStream_t stream){
    switch(width){
        case 32:return run<Threads,32>(mode,in,out,grid,steps,stream);
        case 64:return run<Threads,64>(mode,in,out,grid,steps,stream);
        case 128:return run<Threads,128>(mode,in,out,grid,steps,stream);
        default:return -1;
    }
}
extern "C" int producer(int threads,int width,int mode,const V4* in,unsigned* out,int grid,int steps,mcStream_t stream){
    switch(threads){
        case 64:return width_chooser<64>(width,mode,in,out,grid,steps,stream);
        case 256:return width_chooser<256>(width,mode,in,out,grid,steps,stream);
        case 512:return width_chooser<512>(width,mode,in,out,grid,steps,stream);
        default:return -1;
    }
}
