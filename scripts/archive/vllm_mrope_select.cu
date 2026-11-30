// Materialize the five selected M-RoPE lookup launches. Tiling and worker
// counts come from the prediction; geometry of the frequency permutation
// comes from the PyTorch function in the public contract.
#include <mc_runtime.h>
#include <cstdint>

struct Selection {
    const int64_t *positions;
    const uint16_t *table;
    uint8_t *negative;
    int64_t *indices;
    uint16_t *gathered, *cosine, *sine;
    int n, pitch, table_rows, width, prefix, axes;
};

template<typename T, int N> using Vector = T __attribute__((ext_vector_type(N)));

template<typename T, int N>
__device__ inline Vector<T,N> load(const T *ptr, int count) {
    if (count == N && reinterpret_cast<uintptr_t>(ptr) % (sizeof(T)*N) == 0)
        return *reinterpret_cast<const Vector<T,N> *>(ptr);
    Vector<T,N> v{};
    for (int i=0; i<count; ++i) v[i] = ptr[i];
    return v;
}

template<typename T, int N>
__device__ inline void store(T *ptr, Vector<T,N> v, int count) {
    if (count == N && reinterpret_cast<uintptr_t>(ptr) % (sizeof(T)*N) == 0)
        *reinterpret_cast<Vector<T,N> *>(ptr) = v;
    else for (int i=0; i<count; ++i) ptr[i]=v[i];
}

template<bool Normalize>
__global__ void prepare_indices(Selection cfg, int rows) {
    const int chunks=(rows+1)/2;
    for (int item=threadIdx.x;item<cfg.axes*chunks;item+=blockDim.x) {
        const int axis=item/chunks;
        const int in_tile=(item%chunks)*2;
        const int token=blockIdx.x*rows+in_tile;
        if(token>=cfg.n) continue;
        const int count=min(2,min(rows-in_tile,cfg.n-token));
        const auto input=load<int64_t,2>(cfg.positions+axis*cfg.pitch+token,count);
        const int idx=axis*cfg.n+token;
        if constexpr(Normalize) {
            Vector<int64_t,2> out{};
            for(int j=0;j<count;++j) out[j]=cfg.negative[idx+j] ? input[j]+cfg.table_rows : input[j];
            store<int64_t,2>(cfg.indices+idx,out,count);
        } else {
            Vector<uint8_t,2> out{};
            for(int j=0;j<count;++j) out[j]=input[j]<0;
            store<uint8_t,2>(cfg.negative+idx,out,count);
        }
    }
}

__global__ void gather_rows(Selection cfg, int rows, int cols) {
    const int chunks=(cols+7)/8;
    for(int item=threadIdx.x;item<cfg.axes*rows*chunks;item+=blockDim.x) {
        const int axis=item/(rows*chunks);
        const int token=blockIdx.y*rows+(item/chunks)%rows;
        const int in_tile=(item%chunks)*8;
        const int col=blockIdx.x*cols+in_tile;
        if(token>=cfg.n || col>=cfg.width) continue;
        const int count=min(8,min(cols-in_tile,cfg.width-col));
        const int index=axis*cfg.n+token;
        const auto v=load<uint16_t,8>(cfg.table+cfg.indices[index]*cfg.width+col,count);
        store<uint16_t,8>(cfg.gathered+index*cfg.width+col,v,count);
    }
}

template<bool Sine>
__global__ void select_field(Selection cfg,int rows,int cols) {
    const int half=cfg.width/2;
    const int chunks=(cols+7)/8;
    auto *dst=Sine ? cfg.sine : cfg.cosine;
    for (int item=threadIdx.x;item<rows*chunks;item+=blockDim.x) {
        const int token=blockIdx.y*rows+item/chunks;
        const int in_tile=(item%chunks)*8;
        const int col=blockIdx.x*cols+in_tile;
        if(token>=cfg.n || col>=half) continue;
        const int count=min(8,min(cols-in_tile,half-col));
        Vector<uint16_t,8> vals{};
        for(int i=0;i<count;++i) {
            const int channel=col+i;
            const int axis=channel<cfg.prefix ? channel%cfg.axes : 0;
            vals[i]=cfg.gathered[(axis*cfg.n+token)*cfg.width+channel+(Sine?half:0)];
        }
        store<uint16_t,8>(dst+token*half+col,vals,count);
    }
}

extern "C" int launch_selection(Selection cfg, int step, int rows, int cols,
                                int threads, mcStream_t stream) {
    const int row_blocks=(cfg.n+rows-1)/rows;
    const int channels=step==2 ? cfg.width : cfg.width/2;
    dim3 grid=step<2 ? dim3(row_blocks) : dim3((channels+cols-1)/cols,row_blocks);
    const void *functions[] = {reinterpret_cast<const void *>(prepare_indices<false>),
                               reinterpret_cast<const void *>(prepare_indices<true>),
                               reinterpret_cast<const void *>(gather_rows),
                               reinterpret_cast<const void *>(select_field<false>),
                               reinterpret_cast<const void *>(select_field<true>)};
    void *arguments[]={&cfg,&rows,&cols};
    return mcLaunchKernel(functions[step],grid,dim3(threads),arguments,0,stream);
}
