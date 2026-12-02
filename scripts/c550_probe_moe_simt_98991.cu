// Non-padded routed register-SIMT BF16 contraction kernel for low-token MoE decode.
#include <mc_runtime.h>
#include <cstdint>

namespace moe98991 {

__device__ inline float expand_bf16(uint16_t v) {
    return __uint_as_float(static_cast<unsigned>(v) << 16);
}

__device__ inline uint16_t round_bf16(float x) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return static_cast<uint16_t>((bits >> 16) | 0x40U);
    return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

template<int Elements>
struct alignas(2 * Elements) Pack16 {
    uint16_t data[Elements];
};

template<int Elements>
__device__ inline Pack16<Elements> read_p16(const uint16_t* ptr) {
    using V = uint16_t __attribute__((ext_vector_type(Elements)));
    return __builtin_bit_cast(Pack16<Elements>, *reinterpret_cast<const V*>(ptr));
}

// Each CTA handles 1 active assignment row `slot_idx` (packed or unpadded list) and `N_TILE` columns.
// Grid: (num_assignments, ceil(N / N_TILE)).
template<int Threads, int SubwaveLanes, int NPerSubwave>
__global__ void routed_simt_decode_kernel(
    const uint16_t* __restrict__ X,         // [m, K]
    const uint16_t* __restrict__ W,         // [E, N, K]
    uint16_t* __restrict__ Out,             // [assignments, N]
    const float* __restrict__ Weights,      // [assignments]
    const int32_t* __restrict__ Slots,      // padded token-slot buffer [cap]
    const int32_t* __restrict__ BlockExps,  // expert id per block [cap / block_m]
    const int32_t* __restrict__ PaddedLen,  // [1]
    int N, int K, int Assignments, int TopK, int RowBlock, bool Weighted
) {
    constexpr int VEC = 8;
    constexpr int SUBWAVES = Threads / SubwaveLanes;
    constexpr int N_TILE = SUBWAVES * NPerSubwave;

    const int slot_pos = blockIdx.x;
    if (slot_pos >= PaddedLen[0]) return;
    const int route_id = Slots[slot_pos];
    if (route_id >= Assignments) return;
    const int expert_id = BlockExps[slot_pos / RowBlock];
    const int token_id = route_id / TopK;

    const int tid = threadIdx.x;
    const int sw_id = tid / SubwaveLanes;
    const int sw_lane = tid % SubwaveLanes;
    const int n_base = blockIdx.y * N_TILE + sw_id * NPerSubwave;
    if (n_base >= N) return;

    float acc[NPerSubwave];
    #pragma unroll
    for (int np = 0; np < NPerSubwave; ++np) acc[np] = 0.0f;

    const uint16_t* x_row = X + static_cast<size_t>(token_id) * K;
    const uint16_t* w_exp = W + static_cast<size_t>(expert_id) * N * K;

    const int k_step = SubwaveLanes * VEC;
    for (int k = sw_lane * VEC; k < K; k += k_step) {
        Pack16<VEC> xp = read_p16<VEC>(x_row + k);
        float xf[VEC];
        #pragma unroll
        for (int i = 0; i < VEC; ++i) xf[i] = expand_bf16(xp.data[i]);
        #pragma unroll
        for (int np = 0; np < NPerSubwave; ++np) {
            const int col = n_base + np;
            if (col < N) {
                Pack16<VEC> wp = read_p16<VEC>(w_exp + static_cast<size_t>(col) * K + k);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    acc[np] = fmaf(xf[i], expand_bf16(wp.data[i]), acc[np]);
                }
            }
        }
    }

    const float scale = Weighted ? Weights[route_id] : 1.0f;
    #pragma unroll
    for (int np = 0; np < NPerSubwave; ++np) {
        float v = acc[np];
        #pragma unroll
        for (int delta = SubwaveLanes / 2; delta > 0; delta /= 2) {
            v += __shfl_xor(v, delta, 64);
        }
        if (sw_lane == 0 && (n_base + np) < N) {
            Out[static_cast<size_t>(route_id) * N + (n_base + np)] = round_bf16(v * scale);
        }
    }
}

}  // namespace moe98991

extern "C" int launch_routed_simt_decode_98991(
    int threads, int sw_lanes, int np_sw,
    const void* x, const void* w, void* out, const void* weights,
    const void* slots, const void* block_exps, const void* padded,
    int max_slots, int n, int k, int assignments, int topk, int row_block, bool weighted,
    mcStream_t stream
) {
    const int n_tile = (threads / sw_lanes) * np_sw;
    const dim3 grid(max_slots, (n + n_tile - 1) / n_tile);
    const auto* xp = reinterpret_cast<const uint16_t*>(x);
    const auto* wp = reinterpret_cast<const uint16_t*>(w);
    auto* op = reinterpret_cast<uint16_t*>(out);
    const auto* rwp = reinterpret_cast<const float*>(weights);
    const auto* sp = reinterpret_cast<const int32_t*>(slots);
    const auto* bep = reinterpret_cast<const int32_t*>(block_exps);
    const auto* pp = reinterpret_cast<const int32_t*>(padded);

    if (threads == 256 && sw_lanes == 64 && np_sw == 4) {
        moe98991::routed_simt_decode_kernel<256, 64, 4><<<grid, 256, 0, stream>>>(
            xp, wp, op, rwp, sp, bep, pp, n, k, assignments, topk, row_block, weighted);
        return static_cast<int>(mcGetLastError());
    }
    if (threads == 256 && sw_lanes == 64 && np_sw == 2) {
        moe98991::routed_simt_decode_kernel<256, 64, 2><<<grid, 256, 0, stream>>>(
            xp, wp, op, rwp, sp, bep, pp, n, k, assignments, topk, row_block, weighted);
        return static_cast<int>(mcGetLastError());
    }
    if (threads == 256 && sw_lanes == 32 && np_sw == 2) {
        moe98991::routed_simt_decode_kernel<256, 32, 2><<<grid, 256, 0, stream>>>(
            xp, wp, op, rwp, sp, bep, pp, n, k, assignments, topk, row_block, weighted);
        return static_cast<int>(mcGetLastError());
    }
    if (threads == 512 && sw_lanes == 64 && np_sw == 2) {
        moe98991::routed_simt_decode_kernel<512, 64, 2><<<grid, 512, 0, stream>>>(
            xp, wp, op, rwp, sp, bep, pp, n, k, assignments, topk, row_block, weighted);
        return static_cast<int>(mcGetLastError());
    }
    return mcErrorInvalidValue;
}
