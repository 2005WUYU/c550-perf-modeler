"""Validation-only MACA witness for single-pass BF16 matrix instructions.

The caller establishes the mathematical contract and checks the outputs.
Extract the schedule from the physical plan, never from its name or a ranking.
"""
from __future__ import annotations

from string import Template

from gpu_perf_sim.op_sim.plans import AccessRelation, MemoryAccess, ProgramPlan
from gpu_perf_sim.strategy.lowering import _factor_wave_grid_2d


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _dense_axes(access: MemoryAccess) -> tuple[str, str]:
    ar = access.access_relation
    _require(isinstance(ar, AccessRelation), "missing memory access relation")
    assert ar is not None
    _require(
        ar.access_class == "affine" and len(ar.tensor_shape) == 2 and not any(ar.dim_axis_divisors)
        and ar.element_bits == 16 and ar.origin_bits == 0 and access.element_bytes == 2
        and ar.tensor_strides_bits == (16 * ar.tensor_shape[1], 16)
        and all(len(dim) == 1 and dim[0][1] == 1 for dim in ar.dim_axis_strides)
        and not ar.segment_lengths and not access.is_indirect,
        "requires dense, zero-origin 16-bit views with unit axis coefficients",
    )
    axes = tuple(dim[0][0] for dim in ar.dim_axis_strides)
    if ar.index_sites:
        _require(len(ar.index_sites) == 1, "multiple index taps")
        dims = ar.index_sites[0]["dims"]
        _require(
            len(dims) == 2 and all(d["kind"] == "affine" and d["offset"] == 0 and
                                   tuple(map(tuple, d["terms"])) == dim
                                   for d, dim in zip(dims, ar.dim_axis_strides)),
            "inconsistent or shifted index site",
        )
    return axes[0], axes[1]


def emit_matrix(plan: ProgramPlan, *, m: int, n: int, k: int, nt: bool) -> tuple[str, dict]:
    """Realize A[m,k] times B[n,k] (nt) or B[k,n], with FP32 accumulation."""
    _require(all(type(x) is int and 0 < x <= (1 << 30) for x in (m, n, k)) and type(nt) is bool,
             "expected positive dimensions and a boolean layout")
    _require(len(plan.kernels) == 1 and not plan.temporary_allocations, "single kernel only")
    kernel = plan.kernels[0]
    grid, live = kernel.grid, kernel.live_values
    task = grid.task_mapping
    _require(task is not None, "missing TaskMapping")
    assert task is not None
    _require(task.split_factor == 1 and task.split_axis is None and len(task.task_axes) == 2
             and not task.segment_lengths and not task.segment_binding_ref,
             "requires two unsegmented output axes and split=1")
    _require(task.order in ("lexicographic", "swizzle_group"), "unsupported CTA order")
    _require(not task.active_domain_bounds or task.active_domain_bounds == ((0, m), (0, n)),
             "partial or mismatched active domain")
    bm, bn = task.tile_extents
    tm, tn = (m + bm - 1) // bm, (n + bn - 1) // bn
    _require(task.task_grid_shape == grid.logical_task_shape == (tm, tn) and
             grid.launched_ctas == grid.productive_ctas == tm * tn < 2**31 and
             grid.active_predicate_fraction == 1, "grid does not cover the dense task domain exactly")
    threads = grid.threads_per_cta
    _require(threads % 64 == 0 and threads <= 1024, "requires complete 64-lane waves")
    wm, wn = _factor_wave_grid_2d(threads // 64, bm, bn, 16, 16)
    _require(bm % (16 * wm) == 0 and bn % (16 * wn) == 0,
             "wave grid must cover the tile in complete 16x16 atoms")
    _require(live.accumulator_words * threads == bm * bn and live.working_dtype == "fp32",
             "incompatible FP32 accumulator geometry")
    _require(not kernel.prologue_phases and len(kernel.loop_phases) == len(kernel.epilogue_phases) == 1,
             "requires one main loop and one output phase")
    loop, end = kernel.loop_phases[0], kernel.epilogue_phases[0]
    _require(len(loop.instructions) == 1 and loop.instructions[0].unit_kind == "matrix_math_op"
             and loop.instructions[0].op_class == "16x16x16_bf16" and loop.instructions[0].dtype == "bf16",
             "requires a single native BF16 matrix instruction group")
    _require(end.iterations == 1 and len(end.memory_accesses) == 1
             and end.memory_accesses[0].direction == "write"
             and all(g.op_class == "vector_fp" for g in end.instructions), "unsupported epilogue")
    out = end.memory_accesses[0]
    ma, na = task.task_axes
    _require(_dense_axes(out) == (ma, na) and out.access_relation.tensor_shape == (m, n),
             "inconsistent output relation")
    async_copy = loop.staging_mode == "async_global_to_shared"
    staged = loop.staging_mode is not None
    reads = [r for r in loop.memory_accesses if r.direction in ("read", "staged_global_to_shared")]
    n_staged = sum(r.direction == "staged_global_to_shared" for r in reads)
    _require(len(reads) == 2 and len(loop.memory_accesses) == 2 + 2 * n_staged
             and loop.staging_depth == live.pipeline_depth == 1
             and loop.barriers_per_iter == (2 if staged else 0)
             and ((not staged and n_staged == 0)
                  or (loop.staging_mode == "sync_global_to_shared" and n_staged == 2)
                  or (async_copy and n_staged == 1)),
             "requires bilateral sync D1, unilateral async D1, or direct reads")
    by_axes = {_dense_axes(r): r for r in reads}
    lhs = next((axes for axes in by_axes if axes[0] == ma), None)
    _require(lhs is not None and lhs[1] not in task.task_axes, "missing row and reduction axes")
    ka = lhs[1]
    rhs = (na, ka) if nt else (ka, na)
    _require(rhs in by_axes, "inconsistent right-hand layout")
    a, b = by_axes[lhs], by_axes[rhs]
    _require(a.access_relation.tensor_shape == (m, k)
             and b.access_relation.tensor_shape == ((n, k) if nt else (k, n)), "operand shape mismatch")
    bk = a.access_relation.dim_loop_step[1]
    _require(bk > 0 and bk % 16 == 0 and a.access_relation.dim_loop_step == (0, bk)
             and b.access_relation.dim_loop_step == ((0, bk) if nt else (bk, 0))
             and loop.iterations == (k + bk - 1) // bk, "inconsistent reduction steps")
    _require(loop.instructions[0].count_per_wave == 2 * bm * bn * bk // (wm * wn)
             and loop.instructions[0].active_waves_per_cta in (None, wm * wn),
             "instruction count does not match wave tile")
    stage_a = a.direction == "staged_global_to_shared"
    stage_b = b.direction == "staged_global_to_shared"
    shared_bytes = ((bm if stage_a else 0) + (bn if stage_b else 0)) * bk * 2
    _require(not live.shared_static_bytes and live.shared_dynamic_bytes == shared_bytes <= 65536,
             "shared footprint must equal the exact operand tiles")
    _require(grid.residency_limit is None or shared_bytes * (grid.residency_limit + 1) > 65536,
             "cannot enforce explicit residency limit without changing the schedule")
    for r, extent, rows, replicas, in_shared in ((a, m, bm, wn, stage_a), (b, n, bn, wm, stage_b)):
        _require(r.access_relation.movement_contract == ("staged_shared" if in_shared else "direct_register")
                 and r.issued_bytes_per_cta == rows * bk * 2 * (1 if in_shared else replicas),
                 "inconsistent movement or wave replication")
        if in_shared:
            if async_copy:
                _require(extent % rows == k % bk == 0 and r.vector_bytes_per_lane == 16
                         and (rows * bk) % (8 * threads) == 0,
                         "native BSM requires full tiles and whole 16-byte vectors on every lane")
            buffers = {x.direction: x.issued_bytes_per_cta for x in loop.memory_accesses
                       if x.allocation_id == r.buffer_id}
            _require(buffers == {"shared_write": rows * bk * 2, "shared_read": rows * bk * 2 * replicas},
                     "inconsistent shared traffic")
    group = task.swizzle_group_size if task.order == "swizzle_group" else 1
    major = task.swizzle_major_axis if group > 1 else 0
    group = min(group, task.task_grid_shape[major])
    params = dict(M=m, N=n, K=k, BM=bm, BN=bn, BK=bk, WM=wm, WN=wn,
                  THREADS=threads, GROUP=group, MAJOR=major, NT=int(nt), STAGED=int(staged))
    constants = "".join(f"constexpr int {key} = {val};\n" for key, val in params.items())
    differences = []
    store_bytes = 8 if n % 4 == 0 else 2
    if store_bytes != out.vector_bytes_per_lane:
        differences.append(f"Output uses {store_bytes} B per-lane stores, plan requests "
                           f"{out.vector_bytes_per_lane} B. A lane owns four contiguous BF16 results.")
    if k % 8 or (not nt and n % 8):
        differences.append("Unaligned input rows and partial vectors use masked scalar reads.")
    if not nt:
        differences.append("The [k,n] operand uses scalar fragment gathers " +
                           ("from shared memory." if stage_b else "from global memory."))
    if bk % 32:
        differences.append("Single K atoms consume 8 B per lane per fragment.")
    source = _HEAD + constants
    if async_copy:
        source = '#include "gpu_perf_sim/hw_probe/extensions/native_transfer/maca_bsm.hpp"\n' + source
    source += _body(async_copy, stage_a, stage_b)
    return source, {
        "tile": [bm, bn, bk], "wave_grid": [wm, wn], "threads": threads, "nt": nt,
        "swizzle_group": group, "swizzle_major_axis": major, "shared_bytes": shared_bytes,
        "staging_mode": loop.staging_mode, "staging_depth": loop.staging_depth,
        "differences": differences,
        "unverified": ["Actual CU placement and concurrent CTA residency require hardware observation."],
    }


_HEAD = r"""
#include <mc_runtime.h>
#include <common/maca_bfloat16.h>
#include <stdint.h>
namespace matrix_check {
using Bits = uint16_t;
using Pack = Bits __attribute__((ext_vector_type(8)));
using HalfPack = Bits __attribute__((ext_vector_type(4)));
using Fragment = uint32_t __attribute__((ext_vector_type(2)));
using Acc = float __attribute__((ext_vector_type(4)));
"""

def _body(async_copy: bool, stage_a: bool, stage_b: bool) -> str:
    # Keep the two existing code paths byte-stable across the validation series.
    if async_copy:
        return _BODY.substitute(
            transfer=_ASYNC, selector=", bool InShared", from_shared="InShared",
            a_arg=", true" if stage_a else ", false", b_arg=", true" if stage_b else ", false",
            gather_shared="true" if stage_b else "false",
            a_ptr="reinterpret_cast<Bits*>(shared)" if stage_a else "nullptr",
            b_ptr="reinterpret_cast<Bits*>(shared)" if stage_b else "nullptr",
            submit=(_STAGE_A if stage_a else _STAGE_B)
            + "\n            gpu_probe::ext::maca_bsm::wait_gvmcnt_and_sync_cta<0>();",
        )
    return _BODY.substitute(
        transfer=_SYNC, selector="", from_shared="STAGED", a_arg="", b_arg="", gather_shared="STAGED",
        a_ptr="STAGED ? reinterpret_cast<Bits*>(shared) : nullptr",
        b_ptr="STAGED ? sa + BM * BK : nullptr",
        submit=_STAGE_A + "\n" + _STAGE_B + "\n            __syncthreads();",
    )


_STAGE_A = "            stage<M, K, BM, BK>(sa, a, row, base);"
_STAGE_B = """            if constexpr (NT) stage<N, K, BN, BK>(sb, b, col, base);
            else stage<K, N, BK, BN>(sb, b, base, col);"""
_SYNC = "        reinterpret_cast<Pack*>(dst)[i] = load<H, W, Pack, 8>(src, row + y, col + x * 8);"
_ASYNC = """        const auto offset = static_cast<uint64_t>(row + y) * W + col + x * 8;
        gpu_probe::ext::maca_bsm::ldg_b128_bsm_async(
            reinterpret_cast<Pack*>(dst) + i, reinterpret_cast<const Pack*>(src + offset));"""

_BODY = Template(r"""
constexpr int RM = BM / (WM * 16), RN = BN / (WN * 16);
constexpr int STEP = (BK % 32 == 0) ? 32 : 16;
constexpr int NE = STEP / 4;
using Slice = Bits __attribute__((ext_vector_type(NE)));

template<int H, int W, class Vec, int Width>
__device__ __forceinline__ Vec load(const Bits *ptr, int row, int col) {
    Vec v = {};
    if (row >= H) return v;
    const auto offset = static_cast<uint64_t>(row) * W + col;
    if constexpr (W % Width == 0) {
        if (col < W) v = *reinterpret_cast<const Vec*>(ptr + offset);
    } else {
        #pragma unroll
        for (int i = 0; i < Width; ++i)
            if (col + i < W) v[i] = ptr[offset + i];
    }
    return v;
}

template<int H, int W, int TH, int TW>
__device__ __forceinline__ void stage(Bits *dst, const Bits *src, int row, int col) {
    #pragma unroll
    for (int i = threadIdx.x; i < TH * TW / 8; i += THREADS) {
        const int y = i / (TW / 8), x = i % (TW / 8);
$transfer
    }
}

template<int H, int W, int TW$selector>
__device__ __forceinline__ Slice read_slice(const Bits *src, const Bits *buf,
                                            int row, int col, int y, int x) {
    if constexpr ($from_shared)
        return *reinterpret_cast<const Slice*>(buf + y * TW + x);
    return load<H, W, Slice, NE>(src, row + y, col + x);
}

__device__ __forceinline__ Fragment part(Slice v, int j) {
    // Reinterpret packed pairs together. Extracting and repacking individual
    // halfwords can cause an extra shared load for the first word of each slice.
    using Words = uint32_t __attribute__((ext_vector_type(NE / 2)));
    const Words w = __builtin_bit_cast(Words, v);
    return Fragment{w[j / 2], w[j / 2 + 1]};
}
} // namespace matrix_check

extern "C" __global__ __launch_bounds__(matrix_check::THREADS)
void plan_kernel(const void* A, const void* B, void* Out) {
    using namespace matrix_check;
    auto a = static_cast<const Bits*>(A);
    auto b = static_cast<const Bits*>(B);
    auto out = static_cast<Bits*>(Out);
    extern __shared__ Pack shared[];
    Bits *sa = $a_ptr;
    Bits *sb = $b_ptr;
    constexpr int Tm = (M + BM - 1) / BM, Tn = (N + BN - 1) / BN;
    constexpr int X = MAJOR == 0 ? Tm : Tn, Y = MAJOR == 0 ? Tn : Tm;
    int id = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    const int first = (id / (GROUP * Y)) * GROUP;
    const int span = GROUP < X - first ? GROUP : X - first;
    const int rem = id % (GROUP * Y);
    const int major = first + rem % span, minor = rem / span;
    const int row = (MAJOR == 0 ? major : minor) * BM;
    const int col = (MAJOR == 0 ? minor : major) * BN;
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int mi = (wave % WM) * RM * 16 + (lane % 16);
    const int ni = (wave / WM) * RN * 16;
    Acc acc[RM][RN] = {};
    #pragma unroll 1
    for (int base = 0; base < K; base += BK) {
        if constexpr (STAGED) {
$submit
        }
        #pragma unroll 1
        for (int s = 0; s < BK; s += STEP) {
            const int x = s + (lane / 16) * NE;
            Slice lhs[RM];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                lhs[i] = read_slice<M, K, BK$a_arg>(a, sa, row, base, mi + 16 * i, x);
            #pragma unroll
            for (int j = 0; j < RN; ++j) {
                const int y = ni + j * 16 + (lane % 16);
                Slice rhs = {};
                if constexpr (NT) rhs = read_slice<N, K, BK$b_arg>(b, sb, col, base, y, x);
                else {
                    #pragma unroll
                    for (int r = 0; r < NE; ++r) {
                        if constexpr ($gather_shared) rhs[r] = sb[(x + r) * BN + y];
                        else if (base + x + r < K && col + y < N)
                            rhs[r] = b[uint64_t(base + x + r) * N + col + y];
                    }
                }
                #pragma unroll
                for (int i = 0; i < RM; ++i) {
                    #pragma unroll
                    for (int q = 0; q < NE; q += 4)
                        acc[i][j] = __builtin_mxc_mma_16x16x16bf16(part(rhs, q), part(lhs[i], q), acc[i][j]);
                }
            }
        }
        if constexpr (STAGED) __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int y = row + mi + i * 16;
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int x = col + ni + j * 16 + (lane / 16) * 4;
            if (y < M && x < N) {
                HalfPack result;
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    result[r] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][j][r]));
                const auto offset = uint64_t(y) * N + x;
                if constexpr (N % 4 == 0)
                    *reinterpret_cast<HalfPack*>(out + offset) = result;
                else {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        if (x + r < N) out[offset + r] = result[r];
                }
            }
        }
    }
}
""")
