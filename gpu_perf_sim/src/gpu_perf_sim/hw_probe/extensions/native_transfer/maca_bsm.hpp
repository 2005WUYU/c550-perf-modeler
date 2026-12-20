#pragma once
// Isolated MetaX MACA (xcore1000) async global-to-shared (BSM) direct staging wrappers.
// Kept strictly outside op_sim/ and outside the thin runtime adapter (maca.hpp).

#include <mc_runtime.h>
#include <cstdint>

namespace gpu_probe::ext::maca_bsm {

using Vec64 = int __attribute__((ext_vector_type(2)));
using Vec128 = int __attribute__((ext_vector_type(4)));

// Asynchronous 128-bit (16-byte per lane = 1024-byte per wave64) direct global -> BSM load.
// Emits xcore1000 `ldg_b128 ..., bsm` bypassing intermediate vector registers.
template <typename DstT, typename SrcT>
__device__ __forceinline__ void ldg_b128_bsm_async(DstT* smem_dst, const SrcT* gmem_src) {
    __builtin_mxc_ldg_b128_bsm(
        reinterpret_cast<Vec128*>(smem_dst),
        reinterpret_cast<Vec128*>(const_cast<SrcT*>(gmem_src)),
        0,
        -1,
        true,
        true,
        false,
        true);
}

// Predicated asynchronous 128-bit direct global -> BSM load.
template <typename DstT, typename SrcT>
__device__ __forceinline__ void ldg_b128_bsm_pred_async(DstT* smem_dst,
                                                        const SrcT* gmem_src,
                                                        bool predicate) {
    __builtin_mxc_ldg_b128_bsm_predicator(
        reinterpret_cast<Vec128*>(smem_dst),
        reinterpret_cast<Vec128*>(const_cast<SrcT*>(gmem_src)),
        0,
        true,
        true,
        false,
        true,
        predicate,
        1,
        MACA_ICMP_EQ);
}

// Asynchronous 64-bit (8-byte per lane = 512-byte per wave64) direct global -> BSM load.
template <typename DstT, typename SrcT>
__device__ __forceinline__ void ldg_b64_bsm_async(DstT* smem_dst, const SrcT* gmem_src) {
    __builtin_mxc_ldg_b64_bsm(
        reinterpret_cast<Vec64*>(smem_dst),
        reinterpret_cast<Vec64*>(const_cast<SrcT*>(gmem_src)),
        0,
        -1,
        true,
        true,
        false,
        true);
}

// Predicated asynchronous 64-bit direct global -> BSM load.
template <typename DstT, typename SrcT>
__device__ __forceinline__ void ldg_b64_bsm_pred_async(DstT* smem_dst,
                                                       const SrcT* gmem_src,
                                                       bool predicate) {
    __builtin_mxc_ldg_b64_bsm_predicator(
        reinterpret_cast<Vec64*>(smem_dst),
        reinterpret_cast<Vec64*>(const_cast<SrcT*>(gmem_src)),
        0,
        true,
        true,
        false,
        true,
        predicate,
        1,
        MACA_ICMP_EQ);
}

// Wait until at most `MaxInFlight` global/BSM async vector loads remain outstanding on this wave
// (`arrive gvmcnt(MaxInFlight)` in xcore1000 ISA).
template <int MaxInFlight = 0>
__device__ __forceinline__ void wait_gvmcnt() {
    static_assert(MaxInFlight >= 0 && MaxInFlight <= 63, "gvmcnt wait count must lie in [0, 63]");
    __builtin_mxc_arrive(64 + MaxInFlight);
}

// Wait until at most `MaxInFlight` shared-memory (BSM) operations remain outstanding on this wave.
template <int MaxInFlight = 0>
__device__ __forceinline__ void wait_bsmcnt() {
    static_assert(MaxInFlight >= 0 && MaxInFlight <= 31, "bsmcnt wait count must lie in [0, 31]");
    __builtin_mxc_arrive_bsmcnt(MaxInFlight);
}

// Wait for async global->BSM stage completion (`MaxInFlight`) and synchronize CTA threads.
template <int MaxInFlight = 0>
__device__ __forceinline__ void wait_gvmcnt_and_sync_cta() {
    wait_gvmcnt<MaxInFlight>();
    __builtin_mxc_barrier_inst();
}

}  // namespace gpu_probe::ext::maca_bsm
