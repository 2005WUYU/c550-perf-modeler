// Four waves and one 64x64x128 panel, with the same producer and final BF16 stores.
#include "operator_native_panel.cu"

template<bool SplitK, int Carry, int Depth = 128>
__global__ void wave_partition_gemm(const Word* x, const Word* weight, Word* output,
                                    int m, int n, int k) {
    constexpr int tile = 64, depth = Depth, waves = 4, threads = 256;
    static_assert(depth % (waves * 32) == 0);
    static_assert(2 * tile * depth * sizeof(Word) <= 65536);
    constexpr int side = SplitK ? 4 : 2;
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int columns = (n + tile - 1) / tile;
    const int first_m = blockIdx.x / columns * tile;
    const int first_n = blockIdx.x % columns * tile;
    extern __shared__ __align__(16) unsigned char slab[];
    Word* a = reinterpret_cast<Word*>(slab);
    Word* b = a + tile * depth;
    Acc sums[side][side] = {}, errors[side][side] = {};
    const int row_start = SplitK ? 0 : 2 * (wave / 2);
    const int col_start = SplitK ? 0 : 2 * (wave % 2);
    for (int first_k = 0; first_k < k; first_k += depth) {
        fill_panel<tile, depth, threads, true, true>(x, a, first_m, first_k, m, k);
        fill_panel<tile, depth, threads, true, true>(weight, b, first_n, first_k, n, k);
        __builtin_mxc_arrive(64);
        __syncthreads();
        #pragma unroll
        for (int step = 0; step < depth / (32 * (SplitK ? waves : 1)); ++step) {
            const int subk = (SplitK ? step * waves + wave : step) * 32 + (lane / 16) * 8;
            Vector16 left[side], right[side];
            #pragma unroll
            for (int i = 0; i < side; ++i) {
                left[i] = packed_k_pair<depth, true>(a, (row_start+i)*16 + lane%16, subk);
                right[i] = packed_k_pair<depth, true>(b, (col_start+i)*16 + lane%16, subk);
            }
            #pragma unroll
            for (int r = 0; r < side; ++r) {
                #pragma unroll
                for (int c = 0; c < side; ++c) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const Pair ar = {int(left[r][2*h]), int(left[r][2*h+1])};
                        const Pair br = {int(right[c][2*h]), int(right[c][2*h+1])};
                        sums[r][c] = accumulate_bf16<Carry>(ar, br, sums[r][c], errors[r][c]);
                    }
                }
            }
        }
        __syncthreads();
    }
    Acc* partials = reinterpret_cast<Acc*>(slab);
    if constexpr (SplitK) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                partials[((wave*4+r)*4+c)*64+lane] = sums[r][c];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int row_frag = 2*(wave/2) + r, col_frag = 2*(wave%2) + c;
            Acc value;
            if constexpr (SplitK) {
                const int slot = (row_frag*4+col_frag)*64+lane;
                value = partials[slot] + partials[16*64+slot];
                value += partials[2*16*64+slot];
                value += partials[3*16*64+slot];
            } else value = sums[r][c];
            const int row = first_m + row_frag*16 + lane/16*4;
            const int col = first_n + col_frag*16 + lane%16;
            #pragma unroll
            for (int u = 0; u < 4; ++u)
                if (row+u < m && col < n)
                    output[static_cast<long long>(row+u)*n+col] = round_bf16(value[u]);
        }
    }
}

#define BIND_WAVE(ID, PARTITION, CARRY, DEPTH) \
extern "C" int wave_##ID(const Word* x, const Word* w, Word* y, int m, int n, int k, mcStream_t stream) { \
    const int grid = ((m+63)/64) * ((n+63)/64); \
    wave_partition_gemm<PARTITION,CARRY,DEPTH><<<grid, 256, 65536, stream>>>(x,w,y,m,n,k); \
    return mcGetLastError(); \
}
BIND_WAVE(0, false, MatrixCarry, 128)
BIND_WAVE(1, true, MatrixCarry, 128)
BIND_WAVE(2, false, VectorCarry, 128)
BIND_WAVE(3, true, VectorCarry, 128)
#ifdef C550_COMPARE_PANEL_DEPTH
BIND_WAVE(4, false, MatrixCarry, 256)
BIND_WAVE(5, true, MatrixCarry, 256)
BIND_WAVE(6, false, VectorCarry, 256)
BIND_WAVE(7, true, VectorCarry, 256)
#endif
