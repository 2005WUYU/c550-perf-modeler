#include <mc_runtime.h>

template<int Rows, int Columns, int Threads>
__global__ void feature_cross(const float *input, float *output, int n, int width) {
    constexpr int owned = (Rows*Columns+Threads-1)/Threads;
    __shared__ volatile float differences[Rows*Columns];
    float products[owned];
    const int half_width = width/2;
    #pragma unroll
    for (int i=0; i<owned; ++i) {
        int lane = i*Threads+threadIdx.x;
        int row = blockIdx.y*Rows+lane/Columns;
        int column = blockIdx.x*Columns+lane%Columns;
        if (lane>=Rows*Columns || row>=n || column>=width) continue;
        int pair=column%half_width;
        float left=input[row*width+pair];
        float right=input[row*width+half_width+pair];
        if (column<half_width) products[i]=left*right;
        else differences[lane]=left-right;
    }
    __syncthreads();
    #pragma unroll
    for (int i=0; i<owned; ++i) {
        int lane=i*Threads+threadIdx.x;
        int row=blockIdx.y*Rows+lane/Columns;
        int column=blockIdx.x*Columns+lane%Columns;
        if (lane<Rows*Columns && row<n && column<width)
            output[row*width+column]=(column<half_width) ? products[i] : differences[lane];
    }
}

template<int Rows,int Columns,int Threads>
mcError_t enqueue(const float *input,float *output,int n,int width,mcStream_t stream) {
    void *args[]={&input,&output,&n,&width};
    return mcLaunchKernel(reinterpret_cast<const void *>(feature_cross<Rows,Columns,Threads>),
        dim3((width+Columns-1)/Columns,(n+Rows-1)/Rows),dim3(Threads),args,0,stream);
}

extern "C" int launch(int index,const float *input,float *output,int n,int width,mcStream_t stream) {
    switch(index) {
#include "feature_bindings.inc"
        default:return mcErrorInvalidValue;
    }
}
