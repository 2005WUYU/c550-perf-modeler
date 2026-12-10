// The selected producer and consumer share one CTA tile of sigmoid(gate).
#include <mc_runtime.h>
#include <cmath>

template<int TileM, int TileN, int Threads>
__global__ void channel_gate(const float* x, const float* gate, float* out, int m, int n) {
    __shared__ float activated[TileN];
    const int col_start = blockIdx.x * TileN;
    for (int c = threadIdx.x; c < TileN; c += Threads) {
        const int col = col_start + c;
        if (col < n)
            activated[c] = 1.f / (1.f + expf(-gate[col]));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < TileM * TileN; i += Threads) {
        const int row = blockIdx.y * TileM + i / TileN;
        const int col = col_start + i % TileN;
        if (row < m && col < n) {
            const long long offset = static_cast<long long>(row) * n + col;
            out[offset] = x[offset] * activated[i % TileN];
        }
    }
}

extern "C" int run_gate(const float* x, const float* gate, float* out, int m, int n, mcStream_t stream) {
    const dim3 grid((n + TILE_N - 1) / TILE_N, (m + TILE_M - 1) / TILE_M);
    channel_gate<TILE_M, TILE_N, THREADS><<<grid, THREADS, 0, stream>>>(x, gate, out, m, n);
    return mcGetLastError();
}
