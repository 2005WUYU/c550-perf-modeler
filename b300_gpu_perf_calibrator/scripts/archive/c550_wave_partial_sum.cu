// One wave owns the result. Other waves publish FP32 accumulator fragments to it.
#include <mc_runtime.h>

enum Operation { Local, Rendezvous, Publish, Reduce };

template<int Waves, int Fragments, Operation Mode>
__global__ void partial_sums(float* output, int trips) {
    extern __shared__ float workspace[];
    volatile float* shared = workspace;
    int wave = threadIdx.x / 64;
    int lane = threadIdx.x % 64;
    float total[Fragments] = {};

    #pragma unroll 1
    for (int trip = 0; trip < trips; ++trip) {
        float base = float(lane + wave + 1 + (trip & 1));
        if constexpr (Mode == Publish || Mode == Reduce) {
            if (wave != 0) {
                #pragma unroll
                for (int f = 0; f < Fragments; ++f)
                    shared[((wave - 1) * Fragments + f) * 64 + lane] = base + 2 * f;
            }
        }
        if constexpr (Mode != Local) __syncthreads();
        if (wave == 0) {
            #pragma unroll
            for (int f = 0; f < Fragments; ++f) {
                float sum = base + 2 * f;
                if constexpr (Mode == Reduce) {
                    #pragma unroll
                    for (int peer = 0; peer < Waves - 1; ++peer)
                        sum += shared[(peer * Fragments + f) * 64 + lane];
                }
                total[f] += sum;
            }
        }
        if constexpr (Mode != Local) __syncthreads();
    }
    if (wave == 0) {
        #pragma unroll
        for (int f = 0; f < Fragments; ++f)
            output[(blockIdx.x * Fragments + f) * 64 + lane] = total[f];
    }
}

template<int W, int F>
int run(int mode, float* out, int grid, int trips, mcStream_t stream) {
    // Keep the same reserved shared footprint and launch shape across all four controls.
    constexpr int bytes = (W - 1) * 64 * F * sizeof(float);
    switch (mode) {
        case Local: partial_sums<W,F,Local><<<grid,W*64,bytes,stream>>>(out,trips); break;
        case Rendezvous: partial_sums<W,F,Rendezvous><<<grid,W*64,bytes,stream>>>(out,trips); break;
        case Publish: partial_sums<W,F,Publish><<<grid,W*64,bytes,stream>>>(out,trips); break;
        case Reduce: partial_sums<W,F,Reduce><<<grid,W*64,bytes,stream>>>(out,trips); break;
    }
    return mcGetLastError();
}

template<int W>
int choose(int fragments, int mode, float* out, int grid, int trips, mcStream_t stream) {
    switch (fragments) {
        case 1: return run<W,1>(mode,out,grid,trips,stream);
        case 4: return run<W,4>(mode,out,grid,trips,stream);
        case 16: return run<W,16>(mode,out,grid,trips,stream);
        default: return -1;
    }
}

extern "C" int launch(int w, int f, int mode, float* out, int grid, int trips, mcStream_t stream) {
    switch (w) {
        case 2: return choose<2>(f,mode,out,grid,trips,stream);
        case 4: return choose<4>(f,mode,out,grid,trips,stream);
        case 8: return choose<8>(f,mode,out,grid,trips,stream);
        default: return -1;
    }
}
