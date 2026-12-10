// Dense batches of BF16 inner products. Both schedules use the same 16x16x16 MMA.
#define C550_PANEL_DEVICE_ONLY
#include "operator_native_panel.cu"

template<int TK, bool Xor>
__device__ Acc consume_fragment(const Word* a, const Word* b, int ar, int br,
                                int lane, int valid_k, Acc acc) {
    #pragma unroll
    for (int kk=0; kk<TK; kk+=16) {
        if (kk < valid_k) {
            const int sub = kk + (lane/16)*4;
            acc = __builtin_mxc_mma_16x16x16bf16(operand<TK,Xor>(a, ar, sub),
                                                  operand<TK,Xor>(b, br, sub), acc);
        }
    }
    return acc;
}

template<bool Channel>
__device__ void store_fragment(const Acc& acc, Word* out, const Word* bias,
                               int row, int col, int row_stop, int col_stop, int n, int lane) {
    col += lane % 16;
    #pragma unroll
    for (int h=0; h<4; ++h) {
        const int i = row + (lane/16)*4 + h;
        if (i < row_stop && col < col_stop) {
            const Word rounded = round_bf16(acc[h]);
            out[i*n + col] = pointwise<Channel ? AddChannel : Identity>(rounded, bias, col);
        }
    }
}

template<int B, int M, int N, int K, int TB, int TM, int TN, int TK, int Threads,
         int Stages, int Group, bool Xor, bool PingPong, int Move, bool WavePrivate, bool Channel>
__global__ void batch_panel(const Word* q, const Word* keys, const Word* bias, Word* output) {
    constexpr int waves = Threads / 64;
    constexpr int rm = (TM + 15)/16, cn = (TN + 15)/16;
    constexpr int pfrags = rm * cn, fragments = (TB * pfrags + waves - 1) / waves;
    constexpr int rows = rm*16, cols = cn*16, slot_words = TB*(rows + cols)*TK;
    constexpr int mb = (M + TM - 1)/TM, nb = (N + TN - 1)/TN, trips = (K + TK - 1)/TK;
    extern __shared__ __align__(16) unsigned char buffer[];
    Word* shared = reinterpret_cast<Word*>(buffer);
    const int within = blockIdx.x % (mb*nb), first_b = (blockIdx.x / (mb*nb))*TB;
    const int group_start = within / (Group*nb)*Group;
    const int group_rows = min(Group, mb-group_start);
    const int pos = within % (Group*nb);
    const int m0 = (group_start + pos%group_rows)*TM, n0 = pos/group_rows*TN;
    const int m1 = min(m0+TM,M), n1 = min(n0+TN,N);
    const int warp = threadIdx.x/64, lane = threadIdx.x%64;
    const int owner = PingPong && waves%2==0 ? (warp%((waves+1)/2))*2 + warp/((waves+1)/2) : warp;
    const bool early = !PingPong || warp < (waves+1)/2;

    if constexpr (WavePrivate) {
        // Each wave alone writes and consumes two 16xTK panels. Distinct waves may
        // reload the same operand rows, but never wait for another wave's slot.
        Word* wave_tiles = shared + owner*Stages*32*TK;
        for (int tile = owner; tile < TB*pfrags; tile += waves) {
            const int batch = first_b + tile/pfrags;
            const int row = m0 + (tile%pfrags/cn)*16, col = n0 + (tile%cn)*16;
            if (batch >= B || row >= m1 || col >= n1) continue;
            auto load = [&](int t) {
                Word* dst = wave_tiles + (t%Stages)*32*TK;
                fill_panel<16,TK,64,Xor,true>(q+batch*M*K,dst,row,t*TK,m1,K,lane);
                fill_panel<16,TK,64,Xor,true>(keys+batch*N*K,dst+16*TK,col,t*TK,n1,K,lane);
            };
            Acc acc = {};
            for (int t=0; t<min(trips,Stages-1); ++t) load(t);
            for (int t=0; t<trips; ++t) {
                if constexpr (Stages==1) load(t);
                __builtin_mxc_arrive(64);
                if constexpr (Stages>1) if (t+Stages-1<trips) load(t+Stages-1);
                const Word* a = wave_tiles + (t%Stages)*32*TK;
                acc = consume_fragment<TK,Xor>(a,a+16*TK,lane%16,lane%16,lane,K-t*TK,acc);
            }
            store_fragment<Channel>(acc,output+batch*M*N,bias,row,col,m1,n1,N,lane);
        }
    } else {
        // Cooperative panels are shared by all output fragments of the same batch.
        auto load = [&](int t) {
            Word* slot = shared + (t%Stages)*slot_words;
            for (int ib=0; ib<TB && first_b+ib<B; ++ib) {
                const int batch = first_b + ib;
                Word* a = slot + ib*(rows+cols)*TK;
                fill_panel<rows,TK,Threads,Xor,Move==DirectToShared>(q+batch*M*K,a,m0,t*TK,m1,K);
                fill_panel<cols,TK,Threads,Xor,Move==DirectToShared>(keys+batch*N*K,a+rows*TK,n0,t*TK,n1,K);
            }
        };
        Acc acc[fragments] = {};
        if constexpr (Move!=DirectToRegisters)
            for (int t=0; t<min(trips,Stages-1); ++t) load(t);
        for (int t=0; t<trips; ++t) {
            if constexpr (Move!=DirectToRegisters) {
                if constexpr (Stages==1) load(t);
                __builtin_mxc_arrive(64);
                __syncthreads();
                if constexpr (Stages>1) if (early && t+Stages-1<trips) load(t+Stages-1);
            }
            #pragma unroll
            for (int f=0; f<fragments; ++f) {
                const int tile = owner+f*waves, ib = tile/pfrags, batch = first_b+ib;
                const int row = tile%pfrags/cn*16, col=tile%cn*16;
                if (tile>=TB*pfrags || batch>=B || m0+row>=m1 || n0+col>=n1) continue;
                if constexpr (Move==DirectToRegisters) {
                    for (int kk=0; kk<TK && t*TK+kk<K; kk+=16) {
                        const int sub=t*TK+kk+(lane/16)*4;
                        const int ar=m0+row+lane%16, br=n0+col+lane%16;
                        Pair a = global_fragment(q+batch*M*K,ar,ar<m1,sub,K);
                        Pair b = global_fragment(keys+batch*N*K,br,br<n1,sub,K);
                        acc[f] = __builtin_mxc_mma_16x16x16bf16(a,b,acc[f]);
                    }
                } else {
                    const Word* a = shared + (t%Stages)*slot_words + ib*(rows+cols)*TK;
                    acc[f] = consume_fragment<TK,Xor>(a,a+rows*TK,row+lane%16,col+lane%16,lane,K-t*TK,acc[f]);
                }
            }
            if constexpr (Move!=DirectToRegisters) {
                if constexpr (Stages>1 && PingPong) if (!early && t+Stages-1<trips) load(t+Stages-1);
                if constexpr (Stages==1) __syncthreads();
            }
        }
        for (int f=0; f<fragments; ++f) {
            const int tile=owner+f*waves, batch=first_b+tile/pfrags;
            if (tile<TB*pfrags && batch<B)
                store_fragment<Channel>(acc[f],output+batch*M*N,bias,m0+tile%pfrags/cn*16,
                                        n0+tile%cn*16,m1,n1,N,lane);
        }
    }
}
#include "batch-panel-bindings.inc"
