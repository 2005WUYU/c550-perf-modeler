#include <mc_runtime.h>
#include <stdint.h>

template<int V> using Packet = float __attribute__((ext_vector_type(V)));
template<int V>
__device__ void write_packet(float *dst, Packet<V> packet, int valid) {
    if (valid == V && reinterpret_cast<uintptr_t>(dst) % sizeof(Packet<V>) == 0) {
        *reinterpret_cast<Packet<V>*>(dst) = packet;
    } else {
        #pragma unroll
        for (int i = 0; i < V; ++i)
            if (i < valid) dst[i] = packet[i];
    }
}
template<bool Shared, int Rows, int Cols, int Pitch, int TR, int TC, int Threads, int V>
__global__ void transpose_tile(const float* src, float* dst) {
    constexpr int tile_columns = (Cols + TC - 1) / TC;
    const int r0 = (blockIdx.x / tile_columns) * TR;
    const int c0 = (blockIdx.x % tile_columns) * TC;
    if constexpr (Shared) {
        static_assert(V == 1);
        __shared__ float exchange[TC][TR + 1];
        for (int i = threadIdx.x; i < TR * TC; i += Threads) {
            const int r = i % TR, c = i / TR;
            if (r0 + r < Rows && c0 + c < Cols)
                exchange[c][r] = src[(c0 + c) * Pitch + r0 + r];
        }
        __syncthreads();
        for (int i = threadIdx.x; i < TR * TC; i += Threads) {
            const int r = i / TC, c = i % TC;
            if (r0 + r < Rows && c0 + c < Cols)
                dst[(r0+r)*Cols+c0+c] = exchange[c][r];
        }
    } else {
        constexpr int packets = (TC + V - 1) / V;
        for (int i = threadIdx.x; i < TR * packets; i += Threads) {
            const int r = r0 + i / packets;
            const int offset = (i % packets) * V, col = c0 + offset;
            const int valid = min(V, min(TC - offset, Cols - col));
            if (r >= Rows || valid <= 0) continue;
            Packet<V> values{};
            #pragma unroll
            for (int lane = 0; lane < V; ++lane)
                if (lane < valid) values[lane] = src[(col + lane) * Pitch + r];
            write_packet<V>(dst + r*Cols+col, values, valid);
        }
    }
}
#include "transpose_bindings.inc"
