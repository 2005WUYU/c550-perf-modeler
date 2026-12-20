"""R3 verification suite for cross-CTA L2 spatial reuse, exact sector-union geometry,
cohort-ordered P34-A survival + fill merging, P34-B L2 delivery (v1.2 & v1.3 addendum),
P01-Graph v1.2 log2 interpolation, stage-slot / accumulator recurrence edges, and
154/154 Partition W v1.1 <= 1e-12 preservation.
"""

from __future__ import annotations

from dataclasses import replace
import itertools
import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Set, Tuple

import pytest

from gpu_perf_sim.op_sim.compute import estimate_phase_compute_service
from gpu_perf_sim.op_sim.memory import (
    SectorUnionResult,
    _infer_p34_row_span_and_layout,
    compute_cohort_sector_union,
    prepare_phase_memory_service,
)
from gpu_perf_sim.op_sim.plans import (
    AccessRelation,
    DependencyEdge,
    GridPlan,
    InstructionGroup,
    KernelPlan,
    LiveValueEstimate,
    LoopPhase,
    MemoryAccess,
    ProgramPlan,
    TaskMapping,
)
from gpu_perf_sim.op_sim.predict import (
    _evaluate_graph_replay_delta_us,
    evaluate_program_plan,
    predict_program_plan,
)
from gpu_perf_sim.op_sim.profile import (
    CompiledProfile,
    HardwareProfile,
    compile_profile,
    load_hardware_profile_json,
)
from gpu_perf_sim.op_sim.residency import ResidencyResult, evaluate_residency
from gpu_perf_sim.op_sim.scheduler import (
    _derive_explicit_buffer_reuse_edges,
    schedule_loop_phase,
)
from gpu_perf_sim.op_sim.specs import (
    ExecutionContext,
    NumericalContract,
    OperatorSpec,
    TensorSpec,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_V1_1_PATH = PROJECT_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_1.json"
PROFILE_V1_2_PATH = PROJECT_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_2.json"
PROFILE_V1_3_PATH = PROJECT_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_3.json"
BLIND_MANIFEST_PATH = PROJECT_ROOT / "validation" / "regression" / "manifests" / "partition_w_blind_manifest.json"
BLIND_PREDS_PATH = PROJECT_ROOT / "validation" / "regression" / "partition_w_blind_predictions.json"

KIB = 1024
MIB = 1024 * 1024


@pytest.fixture(scope="module")
def comp_v1_1() -> CompiledProfile:
    assert PROFILE_V1_1_PATH.is_file()
    return compile_profile(load_hardware_profile_json(PROFILE_V1_1_PATH.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def comp_v1_2() -> CompiledProfile:
    assert PROFILE_V1_2_PATH.is_file()
    return compile_profile(load_hardware_profile_json(PROFILE_V1_2_PATH.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def comp_v1_3() -> CompiledProfile:
    assert PROFILE_V1_3_PATH.is_file()
    return compile_profile(load_hardware_profile_json(PROFILE_V1_3_PATH.read_text(encoding="utf-8")))


def _bruteforce_sector_union_oracle(
    grid: GridPlan,
    cohort_start_cta: int,
    cohort_ctas: int,
    iter_idx: int,
    sector_bytes: int,
    *,
    tensor_shape: Tuple[int, ...],
    signed_strides_bits: Tuple[int, ...],
    element_bits: int,
    origin_bits: int,
    all_axes: Tuple[str, ...],
    non_task_ranges_fn: Callable[[int, int], Dict[str, Tuple[int, int]]],
    tap_coord_fns: Sequence[Callable[[Dict[str, int]], Tuple[int, ...]]],
    multi_tap_direct: bool = False,
) -> Tuple[int, int, int, Tuple[Tuple[int, int], ...]]:
    """Independent element-by-element physical bit-address CPU set-enumeration oracle."""
    tm = grid.task_mapping
    assert tm is not None
    cta_lo = max(0, cohort_start_cta)
    cta_hi = min(grid.launched_ctas, grid.productive_ctas, tm.total_tasks, cta_lo + cohort_ctas)
    seg_map = tm.segment_lengths_map()

    cohort_sectors: Set[int] = set()
    req_sectors_total = 0

    for cid in range(cta_lo, cta_hi):
        t_coords, split_idx = tm.cta_to_task_coords(cid)
        ax_ranges: Dict[str, range] = {}
        active = True
        for ax_i, ax_n in enumerate(tm.task_axes):
            d_lo, d_hi = tm.active_domain_bounds[ax_i] if tm.active_domain_bounds else (0, 10**9)
            a_lo = d_lo + t_coords[ax_i] * tm.tile_extents[ax_i]
            a_hi = min(d_hi, a_lo + tm.tile_extents[ax_i])
            if ax_n in seg_map:
                # Find single-element parent axis
                for p_i, p_n in enumerate(tm.task_axes):
                    if p_n != ax_n and tm.tile_extents[p_i] == 1:
                        p_coord = (tm.active_domain_bounds[p_i][0] if tm.active_domain_bounds else 0) + t_coords[p_i]
                        s_len = seg_map[ax_n][p_coord] if 0 <= p_coord < len(seg_map[ax_n]) else 0
                        a_hi = min(a_hi, d_lo + s_len)
                        break
            if a_hi <= a_lo:
                active = False
                break
            ax_ranges[ax_n] = range(a_lo, a_hi)

        if not active:
            continue

        nt_map = non_task_ranges_fn(split_idx, iter_idx)
        for nt_ax, (nt_lo, nt_hi) in nt_map.items():
            if nt_hi <= nt_lo:
                active = False
                break
            ax_ranges[nt_ax] = range(nt_lo, nt_hi)
        if not active:
            continue

        iter_axes = [ax_ranges[a] for a in all_axes]
        pts = [dict(zip(all_axes, pt)) for pt in itertools.product(*iter_axes)]

        cta_union_secs: Set[int] = set()
        for tap_fn in tap_coord_fns:
            tap_secs: Set[int] = set()
            for env in pts:
                coords = tap_fn(env)
                if all(0 <= coords[d] < tensor_shape[d] for d in range(len(tensor_shape))):
                    bit_start = origin_bits + sum(coords[d] * signed_strides_bits[d] for d in range(len(tensor_shape)))
                    bit_end = bit_start + element_bits
                    s0 = (bit_start // 8) // sector_bytes
                    s1 = ((bit_end - 1) // 8) // sector_bytes
                    for s_idx in range(s0, s1 + 1):
                        tap_secs.add(s_idx)
            if multi_tap_direct:
                req_sectors_total += len(tap_secs)
            cta_union_secs |= tap_secs

        if not multi_tap_direct:
            req_sectors_total += len(cta_union_secs)
        cohort_sectors |= cta_union_secs

    sorted_secs = sorted(cohort_sectors)
    ivs: List[Tuple[int, int]] = []
    if sorted_secs:
        s_start = sorted_secs[0]
        s_prev = sorted_secs[0]
        for sv in sorted_secs[1:]:
            if sv == s_prev + 1:
                s_prev = sv
            else:
                ivs.append((s_start, s_prev + 1))
                s_start = sv
                s_prev = sv
        ivs.append((s_start, s_prev + 1))

    return req_sectors_total * sector_bytes, len(cohort_sectors) * sector_bytes, len(cohort_sectors), tuple(ivs)


def test_1_independent_bruteforce_cpu_sector_union_oracle_zero_discrepancy() -> None:
    """Compare `compute_cohort_sector_union` against explicit element-by-element physical bit-address
    set enumeration across 2D/3D tiles, dilated/strided stencils, quotient mappings (including misaligned h0),
    coupled diagonals X[i,i], physical aliases (positive/negative offsets & negative strides), segmented domains,
    and misaligned tails — asserting 0 discrepancy.
    """
    sec_b = 128

    # 1. 2D & 3D Affine Tiles with misaligned domain tails & swizzle_group
    tm_3d = TaskMapping(
        task_axes=("b", "m", "n"),
        task_grid_shape=(2, 5, 4),
        tile_extents=(1, 16, 24),
        order="swizzle_group",
        swizzle_group_size=2,
        swizzle_major_axis=1,
        swizzle_minor_axis=2,
        active_domain_bounds=((0, 2), (0, 70), (0, 85)),
    )
    grid_3d = GridPlan((40, 1, 1), 128, (2, 5, 4), 40, task_mapping=tm_3d)
    ar_3d = AccessRelation(
        allocation_id="T3",
        tensor_shape=(2, 70, 50),
        tensor_strides_bits=(70 * 64 * 16, 64 * 16, 16),  # Pitched 64-elem inner rows, tail at 50!
        element_bits=16,
        dim_axis_strides=((("b", 1),), (("m", 1),), (("k", 1),)),
        dim_window_extents=(1, 16, 16),
        dim_loop_step=(0, 0, 16),
    )
    acc_3d = MemoryAccess("rd_t3", "T3", "staged_global_to_shared", 2, 16, "contiguous", 64, access_relation=ar_3d)
    for c_st, c_cnt in ((0, 13), (13, 13), (26, 14)):
        for it_k in (0, 1, 2, 3):
            res = compute_cohort_sector_union(acc_3d, grid_3d, c_st, c_cnt, it_k, sec_b)
            exp_req, exp_dist, exp_secs, exp_ivs = _bruteforce_sector_union_oracle(
                grid_3d,
                c_st,
                c_cnt,
                it_k,
                sec_b,
                tensor_shape=(2, 70, 50),
                signed_strides_bits=(70 * 64 * 16, 64 * 16, 16),
                element_bits=16,
                origin_bits=0,
                all_axes=("b", "m", "k"),
                non_task_ranges_fn=lambda _sp, ii: {"k": (ii * 16, ii * 16 + 16)},
                tap_coord_fns=[lambda env: (env["b"], env["m"], env["k"])],
            )
            assert res.union_proof == "exact"
            assert (res.B_request, res.B_distinct, res.distinct_sectors, res.sector_intervals) == (
                exp_req,
                exp_dist,
                exp_secs,
                exp_ivs,
            )

    # 2. Strided + Dilated Stencil (`x = o * 2 + r * 5`) — exact arithmetic progression, never bounding-box!
    tm_st = TaskMapping(("n", "o"), (2, 6), (1, 12), active_domain_bounds=((0, 2), (0, 67)))
    grid_st = GridPlan((12, 1, 1), 128, (2, 6), 12, task_mapping=tm_st)
    # T_o = 12, stride = 2 -> (12-1)*2 = 22; filter W_r = 3, dilation = 5 -> (3-1)*5 = 10 -> window = 22 + 10 + 1 = 33
    ar_st = AccessRelation(
        allocation_id="InStencil",
        tensor_shape=(2, 160),
        tensor_strides_bits=(160 * 32, 32),
        element_bits=32,
        index_sites=(
            {
                "tap_index": 0,
                "dims": (
                    {"kind": "affine", "terms": (("n", 1),), "offset": 0, "signed_stride_bits": 160 * 32},
                    {"kind": "affine", "terms": (("o", 2), ("r", 5)), "offset": 0, "signed_stride_bits": 32},
                ),
            },
        ),
        dim_axis_strides=((("n", 1),), (("o", 2), ("r", 5))),
        dim_window_extents=(1, 33),
        dim_loop_step=(0, 0),
    )
    acc_st = MemoryAccess("rd_st", "InStencil", "read", 4, 4, "strided", 64, access_relation=ar_st)
    for c_st, c_cnt in ((0, 5), (5, 7)):
        res_st = compute_cohort_sector_union(acc_st, grid_st, c_st, c_cnt, 0, sec_b)
        exp_req, exp_dist, exp_secs, exp_ivs = _bruteforce_sector_union_oracle(
            grid_st,
            c_st,
            c_cnt,
            0,
            sec_b,
            tensor_shape=(2, 160),
            signed_strides_bits=(160 * 32, 32),
            element_bits=32,
            origin_bits=0,
            all_axes=("n", "o", "r"),
            non_task_ranges_fn=lambda _sp, _ii: {"r": (0, 3)},
            tap_coord_fns=[lambda env: (env["n"], env["o"] * 2 + env["r"] * 5)],
        )
        assert res_st.union_proof == "exact"
        assert (res_st.B_request, res_st.B_distinct, res_st.distinct_sectors, res_st.sector_intervals) == (
            exp_req,
            exp_dist,
            exp_secs,
            exp_ivs,
        )

    # 3. Grouped Quotient Sharing (`(h + 3) // 4` and misaligned starting head `h0` with tile_h = 3, r = 4!)
    tm_q = TaskMapping(("h", "d"), (5, 2), (3, 32), active_domain_bounds=((0, 14), (0, 64)))
    grid_q = GridPlan((10, 1, 1), 64, (5, 2), 10, task_mapping=tm_q)
    ar_q = AccessRelation(
        allocation_id="KV_grouped",
        tensor_shape=(5, 64),
        tensor_strides_bits=(64 * 16, 16),
        element_bits=16,
        index_sites=(
            {
                "tap_index": 0,
                "dims": (
                    {
                        "kind": "floordiv",
                        "dividend": {"kind": "affine", "terms": (("h", 1),), "offset": 3},
                        "divisor": 4,
                        "signed_stride_bits": 64 * 16,
                    },
                    {"kind": "affine", "terms": (("d", 1),), "offset": 0, "signed_stride_bits": 16},
                ),
            },
        ),
        dim_axis_strides=((("h", 1),), (("d", 1),)),
        dim_axis_divisors=((("h", 4),), ()),
        dim_window_extents=(2, 32),
    )
    acc_q = MemoryAccess("rd_q", "KV_grouped", "read", 2, 16, "contiguous", 64, access_relation=ar_q)
    for c_st, c_cnt in ((0, 3), (3, 4), (7, 3)):
        res_q = compute_cohort_sector_union(acc_q, grid_q, c_st, c_cnt, 0, sec_b)
        exp_req, exp_dist, exp_secs, exp_ivs = _bruteforce_sector_union_oracle(
            grid_q,
            c_st,
            c_cnt,
            0,
            sec_b,
            tensor_shape=(5, 64),
            signed_strides_bits=(64 * 16, 16),
            element_bits=16,
            origin_bits=0,
            all_axes=("h", "d"),
            non_task_ranges_fn=lambda _sp, _ii: {},
            tap_coord_fns=[lambda env: ((env["h"] + 3) // 4, env["d"])],
        )
        assert res_q.union_proof == "exact"
        assert (res_q.B_request, res_q.B_distinct, res_q.distinct_sectors, res_q.sector_intervals) == (
            exp_req,
            exp_dist,
            exp_secs,
            exp_ivs,
        )

    # 4. Coupled Diagonal (`X[i, i]`) — exact 8 elements per 8-element tile, ZERO 8x8=64 marginal-product inflation!
    tm_diag = TaskMapping(("i",), (4,), (8,), active_domain_bounds=((0, 29),))
    grid_diag = GridPlan((4, 1, 1), 64, (4,), 4, task_mapping=tm_diag)
    ar_diag = AccessRelation(
        allocation_id="MatDiag",
        tensor_shape=(32, 32),
        tensor_strides_bits=(32 * 32, 32),  # 128 B per row -> each diagonal element is in its own 128B sector!
        element_bits=32,
        index_sites=(
            {
                "tap_index": 0,
                "dims": (
                    {"kind": "affine", "terms": (("i", 1),), "offset": 0, "signed_stride_bits": 32 * 32},
                    {"kind": "affine", "terms": (("i", 1),), "offset": 0, "signed_stride_bits": 32},
                ),
            },
        ),
        dim_axis_strides=((("i", 1),), (("i", 1),)),
        dim_window_extents=(8, 8),
        cta_distinct_elements=8,
    )
    acc_diag = MemoryAccess("rd_diag", "MatDiag", "read", 4, 4, "strided", 8, access_relation=ar_diag)
    res_diag0 = compute_cohort_sector_union(acc_diag, grid_diag, 0, 1, 0, sec_b)
    assert res_diag0.union_proof == "exact"
    assert res_diag0.distinct_sectors == 8  # NEVER 32!
    for c_st, c_cnt in ((0, 2), (2, 2)):
        res_d = compute_cohort_sector_union(acc_diag, grid_diag, c_st, c_cnt, 0, sec_b)
        exp_req, exp_dist, exp_secs, exp_ivs = _bruteforce_sector_union_oracle(
            grid_diag,
            c_st,
            c_cnt,
            0,
            sec_b,
            tensor_shape=(32, 32),
            signed_strides_bits=(32 * 32, 32),
            element_bits=32,
            origin_bits=0,
            all_axes=("i",),
            non_task_ranges_fn=lambda _sp, _ii: {},
            tap_coord_fns=[lambda env: (env["i"], env["i"])],
        )
        assert (res_d.B_request, res_d.B_distinct, res_d.distinct_sectors, res_d.sector_intervals) == (
            exp_req,
            exp_dist,
            exp_secs,
            exp_ivs,
        )

    # 5. Physical Aliases with non-zero `origin_bits` and negative `signed_stride_bits` (reversed view!)
    tm_rev = TaskMapping(("i",), (4,), (16,), active_domain_bounds=((0, 60),))
    grid_rev = GridPlan((4, 1, 1), 64, (4,), 4, task_mapping=tm_rev)
    # Reversed view of 64 FP32 elements starting at byte offset 512 + 63*4 = 764 (bits = 764 * 8), stride = -32 bits!
    orig_bits_rev = (512 + 63 * 4) * 8
    ar_rev = AccessRelation(
        allocation_id="rev_view",
        storage_base="shared_arena",
        tensor_shape=(64,),
        tensor_strides_bits=(32,),
        element_bits=32,
        origin_bits=orig_bits_rev,
        index_sites=(
            {
                "tap_index": 0,
                "dims": (
                    {"kind": "affine", "terms": (("i", 1),), "offset": 0, "signed_stride_bits": -32},
                ),
            },
        ),
        dim_axis_strides=((("i", 1),),),
        dim_window_extents=(16,),
    )
    acc_rev = MemoryAccess("rd_rev", "rev_view", "read", 4, 4, "strided", 16, access_relation=ar_rev)
    for c_st, c_cnt in ((0, 2), (2, 2)):
        res_rv = compute_cohort_sector_union(acc_rev, grid_rev, c_st, c_cnt, 0, sec_b)
        exp_req, exp_dist, exp_secs, exp_ivs = _bruteforce_sector_union_oracle(
            grid_rev,
            c_st,
            c_cnt,
            0,
            sec_b,
            tensor_shape=(64,),
            signed_strides_bits=(-32,),
            element_bits=32,
            origin_bits=orig_bits_rev,
            all_axes=("i",),
            non_task_ranges_fn=lambda _sp, _ii: {},
            tap_coord_fns=[lambda env: (env["i"],)],
        )
        assert res_rv.union_proof == "exact"
        assert res_rv.physical_key == ("shared_arena", 0, "l2:0")
        assert (res_rv.B_request, res_rv.B_distinct, res_rv.distinct_sectors, res_rv.sector_intervals) == (
            exp_req,
            exp_dist,
            exp_secs,
            exp_ivs,
        )

    # 6. Segmented Domains: exact differentiation of (16, 0, 48, 32) vs (0, 32, 16, 48), and "bounded" when unbound!
    tm_seg_a = TaskMapping(
        ("b", "s"),
        (4, 3),
        (1, 16),
        segment_binding_ref="seg_table",
        segment_lengths=(("s", (16, 0, 48, 32)),),
    )
    tm_seg_b = replace(tm_seg_a, segment_lengths=(("s", (0, 32, 16, 48)),))
    tm_seg_unbound = replace(tm_seg_a, segment_lengths=())
    ar_seg = AccessRelation(
        allocation_id="SegX",
        tensor_shape=(4, 48),
        tensor_strides_bits=(48 * 32, 32),
        element_bits=32,
        dim_axis_strides=((("b", 1),), (("s", 1),)),
        dim_window_extents=(1, 16),
        access_class="piecewise_quasi_affine",
    )
    acc_seg = MemoryAccess("rd_seg", "SegX", "read", 4, 16, "contiguous", 16, access_relation=ar_seg)
    g_sa = GridPlan((12, 1, 1), 64, (4, 3), 12, task_mapping=tm_seg_a)
    g_sb = GridPlan((12, 1, 1), 64, (4, 3), 12, task_mapping=tm_seg_b)
    g_su = GridPlan((12, 1, 1), 64, (4, 3), 12, task_mapping=tm_seg_unbound)

    u_sa = compute_cohort_sector_union(acc_seg, g_sa, 0, 6, 0, sec_b)
    u_sb = compute_cohort_sector_union(acc_seg, g_sb, 0, 6, 0, sec_b)
    u_su = compute_cohort_sector_union(acc_seg, g_su, 0, 6, 0, sec_b)
    assert u_sa.union_proof == "exact" and u_sb.union_proof == "exact"
    assert u_sa.B_distinct != u_sb.B_distinct
    assert u_su.union_proof == "bounded"  # NEVER falsely "exact" when segment lengths are unbound!

    # Verify indirect / value-dependent access also returns honest "bounded"
    ar_ind = replace(ar_seg, access_class="value_dependent_bounded")
    acc_ind = replace(acc_seg, is_indirect=True, access_relation=ar_ind)
    u_ind = compute_cohort_sector_union(acc_ind, g_sa, 0, 6, 0, sec_b)
    assert u_ind.union_proof == "bounded"
    assert 0 < u_ind.B_distinct_lower <= u_ind.B_distinct <= u_ind.B_distinct_upper <= u_ind.B_request


def test_2_astra_section_4_2_deterministic_4096_cubed_swizzle_table_and_cohort_compression_guard(
    comp_v1_2: CompiledProfile,
) -> None:
    """Astra Section 4.2 Mandatory Deterministic Regression Check:
    On 4096^3 BF16 tile=(256, 256, 64), 104-CTA cohorts (104 + 104 + 48 = 256),
    64 K-steps, ideal intra-step merging and NO inter-cohort survival:
      - Linear (g=1): 736 KiB / 736 KiB / 608 KiB -> 130 MiB
      - swizzle_group (g=4): 768 KiB / 896 KiB / 512 KiB -> 136 MiB
      - swizzle_group (g=8): 672 KiB / 928 KiB / 448 KiB -> 128 MiB
    """
    ar_a = AccessRelation(
        allocation_id="A",
        tensor_shape=(4096, 4096),
        tensor_strides_bits=(4096 * 16, 16),
        element_bits=16,
        dim_axis_strides=((("m", 1),), (("k", 1),)),
        dim_window_extents=(256, 64),
        dim_loop_step=(0, 64),
        movement_contract="staged_shared",
    )
    ar_b = AccessRelation(
        allocation_id="B",
        tensor_shape=(4096, 4096),
        tensor_strides_bits=(4096 * 16, 16),
        element_bits=16,
        dim_axis_strides=((("n", 1),), (("k", 1),)),
        dim_window_extents=(256, 64),
        dim_loop_step=(0, 64),
        movement_contract="staged_shared",
    )
    acc_a = MemoryAccess(
        "rd_a", "A", "staged_global_to_shared", 2, 16, "contiguous", 64,
        row_pitch_bytes=8192, cta_contiguous_span_bytes=128,
        unique_bytes=32 * MIB, allocated_bytes=32 * MIB,
        issued_bytes_per_cta=256 * 64 * 2, issued_byte_scope="per_cta_per_iteration",
        allocation_ownership="input", access_relation=ar_a,
    )
    acc_b = MemoryAccess(
        "rd_b", "B", "staged_global_to_shared", 2, 16, "contiguous", 64,
        row_pitch_bytes=8192, cta_contiguous_span_bytes=128,
        unique_bytes=32 * MIB, allocated_bytes=32 * MIB,
        issued_bytes_per_cta=256 * 64 * 2, issued_byte_scope="per_cta_per_iteration",
        allocation_ownership="input", access_relation=ar_b,
    )

    expected_table = [
        ("lexicographic", 1, (736 * KIB, 736 * KIB, 608 * KIB), 130 * MIB),
        ("swizzle_group", 4, (768 * KIB, 896 * KIB, 512 * KIB), 136 * MIB),
        ("swizzle_group", 8, (672 * KIB, 928 * KIB, 448 * KIB), 128 * MIB),
    ]
    lv_1cta = LiveValueEstimate(16, 16, 0, 0, 8, 4, shared_static_bytes=65536)
    res_1cta = evaluate_residency(GridPlan((256, 1, 1), 512, (16, 16), 256, residency_limit=1), lv_1cta, comp_v1_2.hw)
    ctx = ExecutionContext("ctx_swiz", cache_protocol="rotate_all")
    fill_by_g: Dict[int, float] = {}
    # In the audit's limiting case every intervening sector evicts the old
    # copy. Keep the measured profile intact for the separate prediction.
    surv = comp_v1_2.p34_survival
    assert surv is not None
    zero = ((1.0, 0.0),)
    cold_curves = {key: zero for key in surv.curves_by_regime}
    cold_profile = replace(comp_v1_2, p34_survival=replace(
        surv, curves_by_regime=cold_curves, monotone_curves_by_regime=cold_curves,
        central_monotone_envelope=zero,
    ))

    for order, g_val, exp_cohorts, exp_total in expected_table:
        tm = TaskMapping(("m", "n"), (16, 16), (256, 256), order=order, swizzle_group_size=g_val)
        grid = GridPlan((256, 1, 1), 512, (16, 16), 256, residency_limit=1, task_mapping=tm)
        got_cohorts = []
        for c_st, c_cnt in ((0, 104), (104, 104), (208, 48)):
            ua = compute_cohort_sector_union(acc_a, grid, c_st, c_cnt, 0, 128)
            ub = compute_cohort_sector_union(acc_b, grid, c_st, c_cnt, 0, 128)
            assert ua.union_proof == "exact" and ub.union_proof == "exact"
            got_cohorts.append(ua.B_distinct + ub.B_distinct)
        assert tuple(got_cohorts) == exp_cohorts
        assert sum(got_cohorts) * 64 == exp_total

        est, cohort_cb, _ = prepare_phase_memory_service(
            (acc_a, acc_b),
            grid,
            res_1cta,
            comp_v1_2,
            ctx,
            iterations=64,
            staging_mode="sync_global_to_shared",
            staging_depth=1,
        )
        rd = est.resource_demands
        # Byte conservation: B_request == B_hit + B_merged + B_fill and B_distinct_total <= B_fill <= B_request
        assert math.isclose(
            rd["b_request_bytes"],
            rd["b_hit_bytes"] + rd["b_merged_bytes"] + rd["b_fill_bytes"],
            rel_tol=1e-12,
            abs_tol=1e-6,
        )
        assert rd["b_request_bytes"] == float(1024 * MIB)
        assert rd["b_distinct_total_bytes"] == float(64 * MIB)
        assert rd["b_distinct_total_bytes"] <= rd["b_fill_optimistic_bytes"] <= rd["b_fill_bytes"] <= rd["b_fill_conservative_bytes"] <= rd["b_request_bytes"]
        assert rd["b_distinct_cohort_bytes"] == exp_total
        # P34-A's upper envelope still has nonzero survival at large distances.
        assert rd["b_fill_optimistic_bytes"] < exp_total
        cold, _, _ = prepare_phase_memory_service(
            (acc_a, acc_b), grid, res_1cta, cold_profile, ctx, iterations=64,
            staging_mode="sync_global_to_shared", staging_depth=1,
        )
        assert cold.resource_demands["b_fill_optimistic_bytes"] == exp_total
        fill_by_g[g_val] = rd["b_fill_bytes"]

        if g_val in (4, 8):
            # Cohort 0 and Cohort 1 have different distinct footprints -> interior cohort compression MUST disable!
            assert getattr(cohort_cb, "_is_interior_shift_invariant") is False

    # Swizzle HBM fill ordering: g=8 (128 MiB) < g=1 (130 MiB) < g=4 (136 MiB)
    assert fill_by_g[8] < fill_by_g[1] < fill_by_g[4]


def test_3_p34_survival_inter_cohort_reuse_and_p34b_64b_vs_128b_cliff_v1_2_and_v1_3(
    comp_v1_1: CompiledProfile,
    comp_v1_2: CompiledProfile,
    comp_v1_3: CompiledProfile,
) -> None:
    """Verify P34-A/B compilation hygiene (zero holdout leakage), inter-cohort L2 survival when loop footprint
    fits inside L2 knee, and P34-B `64 B` (tile_k=32) vs `128 B` (tile_k=64) cliff without double-charging.
    """
    assert comp_v1_1.p34_survival is None and comp_v1_1.p34_delivery is None
    assert comp_v1_2.p34_survival is not None and comp_v1_2.p34_delivery is not None
    assert comp_v1_3.p34_survival is not None and comp_v1_3.p34_delivery is not None

    # 1. Verify all 4 (concurrency, pattern) survival curves & strictly 576 calibration rows (0 holdouts) on v1.2
    assert set(comp_v1_2.p34_survival.curves_by_regime.keys()) == {
        "low_sequential",
        "low_permuted",
        "high_sequential",
        "high_permuted",
    }
    p_c_1m, p_lo_1m, p_hi_1m = comp_v1_2.p34_survival.query_survival(1.0 * MIB)
    p_c_32m, _, _ = comp_v1_2.p34_survival.query_survival(32.0 * MIB)
    assert 0.0 <= p_lo_1m <= p_c_1m <= p_hi_1m <= 1.0
    assert p_c_1m > 0.85 and p_c_32m < 0.05

    assert comp_v1_2.p34_delivery.calibration_row_count == 576
    assert comp_v1_2.p34_delivery.addendum_calibration_row_count == 0
    assert comp_v1_3.p34_delivery.calibration_row_count == 576
    assert comp_v1_3.p34_delivery.addendum_calibration_row_count == 126

    # Verify v1.2 rejects 512T / 1 CTA / sync_d1 honestly as out_of_coverage, while v1.3 addendum measures it directly!
    ooc_v12 = comp_v1_2.p34_delivery.query_delivery(
        "sync_global_to_shared", "pitched_8192B", 128, 1, 1.0 * MIB, "device_wide",
        threads_per_cta=512, ctas_per_cu=1, staging_depth=1,
    )
    meas_v13 = comp_v1_3.p34_delivery.query_delivery(
        "sync_global_to_shared", "pitched_8192B", 128, 1, 1.0 * MIB, "device_wide",
        threads_per_cta=512, ctas_per_cu=1, staging_depth=1,
    )
    assert ooc_v12 == (0.0, 0.0, "out_of_coverage")
    assert meas_v13[2] == "measured" and meas_v13[0] > 800.0

    # Derive service times independently from the *useful* rates in the raw
    # synchronized, 256-thread, pitched-direct calibration.  P34-B measures a
    # different 64/128 B ratio at each occupancy, even with 2x sector demand.
    loc = json.loads(PROFILE_V1_2_PATH.read_text())["refinements"]["locality_domains"]["value"]
    ws_per_input = loc["p34_survival_curve"]["inferred_l2_survival_50pct_knee_bytes"] / 2
    rates = {
        (r["ctas_per_cu"], r["row_span_bytes"], r["working_set_bytes"], r["cta_sharing_degree"]):
        r["useful_delivery_gbps"]
        for r in loc["p34_shared_block_delivery"]["rows"]
        if r["split"] == "calibration" and r["movement"] == "direct_global"
        and r["layout"] == "pitched_8192B" and r["progress"] == "synchronized"
    }
    # The reported peak pitched-direct configuration has four resident
    # CTAs/CU, a 4 MiB working set and four CTAs per shared block.
    for span in (64, 128):
        useful, sector, status = comp_v1_2.p34_delivery.query_delivery(
            "direct_global", "pitched_8192B", span, 4, 4 * MIB, 4,
            "synchronized", threads_per_cta=256,
        )
        assert status == "measured"
        assert useful == rates[4, span, 4 * MIB, 4]
        assert math.isclose(sector, useful * (128 // span), rel_tol=1e-9)

    def useful_rate(occupancy: int, span: int, sharing: int) -> float:
        # All cohorts here exceed their share of the L2 window. Interpolate
        # log rates on the four surrounding (working set, sharing) knots.
        assert MIB < ws_per_input < 4 * MIB
        shares = sorted({s for occ, _, _, s in rates if occ == occupancy})
        lo = max(s for s in shares if s <= sharing)
        hi = min(s for s in shares if s >= sharing)
        t = math.log2(ws_per_input / MIB) / 2
        u = math.log2(sharing / lo) / math.log2(hi / lo) if hi != lo else 0.0
        return math.prod(
            rates[occupancy, span, ws, degree] ** (a * b)
            for ws, a in ((MIB, 1 - t), (4 * MIB, t))
            for degree, b in ((lo, 1 - u), (hi, u))
        )

    def operand(name: str, axis: str, tiles: int, tile_k: int) -> MemoryAccess:
        ar = AccessRelation(
            allocation_id=name, tensor_shape=(128 * tiles, 4096), tensor_strides_bits=(4096 * 16, 16),
            element_bits=16, dim_axis_strides=(((axis, 1),), (("k", 1),)),
            dim_window_extents=(128, tile_k), dim_loop_step=(0, tile_k),
            movement_contract="direct_register",
        )
        return MemoryAccess(
            "rd_" + name, name, "read", 2, 16, "contiguous", min(64, tile_k),
            row_pitch_bytes=8192, cta_contiguous_span_bytes=tile_k * 2,
            unique_bytes=tiles * MIB, allocated_bytes=tiles * MIB,
            issued_bytes_per_cta=128 * tile_k * 2, issued_byte_scope="per_cta_per_iteration",
            allocation_ownership="input", access_relation=ar,
        )

    # (CTA count, A sharing, B sharing) per cohort. The 16x16 swizzle visits
    # 16x16 distinct operand tiles in the first cohort, 8x6 in the tail.
    # The 26x16 grid fills exactly one 4 CTA/CU cohort on the same device.
    ctx_rot = ExecutionContext("ctx_cliff", cache_protocol="rotate_all")
    for occupancy, m_tiles, cohorts in (
        (2, 16, ((208, 13, 13), (48, 6, 8))),
        (4, 26, ((416, 16, 26),)),
    ):
        shape = (m_tiles, 16)
        ctas = math.prod(shape)
        tm = TaskMapping(("m", "n"), shape, (128, 128), order="swizzle_group", swizzle_group_size=8)
        grid = GridPlan((ctas, 1, 1), 256, shape, ctas, residency_limit=occupancy, task_mapping=tm)
        res = evaluate_residency(grid, LiveValueEstimate(16, 8, 0, 0, 8, 4), comp_v1_2.hw)
        delivered = {}
        for span in (64, 128):
            tile_k = span // 2
            accesses = (operand("A", "m", m_tiles, tile_k), operand("B", "n", 16, tile_k))
            est, cohort_cb, _ = prepare_phase_memory_service(
                accesses, grid, res, comp_v1_2, ctx_rot, iterations=4096 // tile_k,
            )
            rd = est.resource_demands
            # The scheduler supplies fewer active blocks for the last 48 CTAs.
            # They must inherit the first cohort's cache history, not start a
            # new partition of the grid at a smaller capacity.
            start = 0
            slices = []
            for count, *_ in cohorts:
                slices.append(cohort_cb(
                    replace(grid, productive_ctas=count), math.ceil(count / comp_v1_2.cu_count),
                    cohort_start_cta=start,
                ))
                start += count
            for metric in ("b_fill_bytes", "b_distinct_cohort_bytes", "l2_delivery_service_ns"):
                assert sum(s.resource_demands[metric] for s in slices) == rd[metric]
            # Each CTA consumes one MiB per operand over the whole loop.
            assert rd["useful_read_bytes"] == 2 * ctas * MIB
            assert rd["b_request_bytes"] == 2 * ctas * MIB * (128 // span)
            assert rd["b_distinct_total_bytes"] == (m_tiles + 16) * MIB
            assert rd["b_distinct_total_bytes"] <= rd["b_fill_bytes"] <= rd["b_request_bytes"]
            assert rd["b_fill_bytes"] == rd["hbm_read_bytes"]
            assert math.isclose(
                rd["b_request_bytes"],
                rd["b_hit_bytes"] + rd["b_merged_bytes"] + rd["b_fill_bytes"],
                rel_tol=1e-12,
            )
            expected_ns = sum(
                count * MIB / useful_rate(occupancy, span, sharing)
                for count, *degrees in cohorts for sharing in degrees
            )
            # Profile rates are rounded to six decimal places independently
            # for useful and sector bytes. Charging the amplification twice
            # would double the time for the 64-byte case.
            assert math.isclose(rd["l2_delivery_service_ns"], expected_ns, rel_tol=1e-9)
            delivered[span] = rd["useful_read_bytes"] / rd["l2_delivery_service_ns"]

        useful_delivery_ratio = delivered[128] / delivered[64]
        if occupancy == 4:
            assert 1.55 < useful_delivery_ratio < 2.25
        else:
            assert 1.09 < useful_delivery_ratio < 1.11


def test_p34_mixed_operand_routes_and_unmeasured_geometry(comp_v1_3: CompiledProfile) -> None:
    delivery = comp_v1_3.p34_delivery
    assert delivery is not None
    # Exercise the fallback geometry path for a vectorized access lacking a
    # relation (for instance, a scratch allocation in a mixed phase).
    vector = MemoryAccess("v", "V", "read", 2, 8, "contiguous", 16)
    assert _infer_p34_row_span_and_layout(vector) == (128, "packed_aligned")
    assert _infer_p34_row_span_and_layout(replace(vector, row_pitch_bytes=4096)) == (128, "pitched_4096B")

    ctas = 2 * comp_v1_3.cu_count
    tm = TaskMapping(("i",), (ctas,), (16,))
    grid = GridPlan((ctas, 1, 1), 256, (ctas,), ctas, residency_limit=2, task_mapping=tm)
    res = evaluate_residency(grid, LiveValueEstimate(16, 8, 0, 0, 8, 4), comp_v1_3.hw)
    ws = ctas * 16 * 128

    def operand(name: str, staged: bool, pitch: int = 8192) -> MemoryAccess:
        ar = AccessRelation(
            name, (ctas * 16, 64), (pitch * 8, 16), 16,
            dim_axis_strides=((("i", 1),), ()), dim_window_extents=(16, 64),
            movement_contract="staged_shared" if staged else "direct_register",
        )
        return MemoryAccess(
            "rd_" + name, name, "staged_global_to_shared" if staged else "read",
            2, 16, "contiguous", 64, unique_bytes=ws, allocated_bytes=ctas * 16 * pitch,
            issued_bytes_per_cta=16 * 128, access_relation=ar,
        )

    def evaluate(*accesses: MemoryAccess, depth: int = 2):
        return prepare_phase_memory_service(
            accesses, grid, res, comp_v1_3, ExecutionContext("mixed", cache_protocol="rotate_all"),
            staging_mode="async_global_to_shared", staging_depth=depth,
        )[0]

    direct, staged = operand("V", False), operand("W", True)
    mixed = evaluate(direct, staged)
    expected_ns = 0.0
    for route, depth in (("direct_global", None), ("async_global_to_shared", 2)):
        _, rate, status = delivery.query_delivery(
            route, "pitched_8192B", 128, 2, ws, 1, threads_per_cta=256, staging_depth=depth,
        )
        assert status == "interpolated"
        expected_ns += ws / rate
    assert math.isclose(mixed.resource_demands["l2_delivery_service_ns"], expected_ns, rel_tol=1e-12)
    assert mixed.resource_demands["p34b_composite_staged_envelope"] == 1
    assert evaluate(direct).resource_demands["p34b_composite_staged_envelope"] == 0
    for unseen in (evaluate(operand("U", False, pitch=4096)), evaluate(staged, depth=3)):
        assert unseen.coverage_status == "analytical_fallback"
        assert unseen.resource_demands["l2_delivery_service_ns"] == 0
        assert unseen.resource_demands["hbm_read_bytes"] == ws


def test_4_scheduler_stage_slot_last_read_to_first_overwrite_and_matrix_accumulator_recurrence(
    comp_v1_2: CompiledProfile,
) -> None:
    """Astra Section 1.4 C: Verify `lastRead(b, i) -> firstOverwrite(b, i + D)` (never releasing after shared_write
    before shared_read/mma!) and explicit matrix accumulator `iter_distance=1` recurrence.
    """
    g2s_a = MemoryAccess("g2s_a", "A", "staged_global_to_shared", 2, 16, "contiguous", 64, buffer_id="smem_a")
    sw_a = MemoryAccess("sw_a", "smem_a", "shared_write", 2, 16, "contiguous", 64, buffer_id="smem_a")
    sr_a = MemoryAccess("sr_a", "smem_a", "shared_read", 2, 16, "contiguous", 64, buffer_id="smem_a")
    mma = InstructionGroup("mma_acc", "16x16x16_bf16", 16.0, "matrix_wave_inst", "bf16", 16)

    base_edges = (
        DependencyEdge("g2s_a", "sw_a", iter_distance=0, kind="data"),
        DependencyEdge("sw_a", "sr_a", iter_distance=0, kind="barrier"),
        DependencyEdge("sr_a", "mma_acc", iter_distance=0, kind="data"),
    )
    ph_d1 = LoopPhase(
        "loop_d1", 8, (mma,), (g2s_a, sw_a, sr_a), edges=base_edges,
        barriers_per_iter=2, staging_mode="sync_global_to_shared", staging_depth=1,
    )
    ph_d2 = replace(ph_d1, phase_id="loop_d2", staging_mode="async_global_to_shared", staging_depth=2)

    edges_d1, _ = _derive_explicit_buffer_reuse_edges(ph_d1)
    edges_d2, _ = _derive_explicit_buffer_reuse_edges(ph_d2)

    # Must connect `mma_acc` (true lastRead) -> `g2s_a` (true firstOverwrite) with iter_distance == D!
    assert DependencyEdge("mma_acc", "g2s_a", iter_distance=1, kind="buffer_reuse") in edges_d1
    assert DependencyEdge("sw_a", "g2s_a", iter_distance=1, kind="buffer_reuse") not in edges_d1
    assert DependencyEdge("mma_acc", "g2s_a", iter_distance=2, kind="buffer_reuse") in edges_d2

    grid = GridPlan((104, 1, 1), 256, (104,), 104, residency_limit=1)
    comp_est_d1 = estimate_phase_compute_service(ph_d1, grid, 1, comp_v1_2.hw)
    comp_est_d2 = estimate_phase_compute_service(ph_d2, grid, 1, comp_v1_2.hw)
    res_1 = evaluate_residency(grid, LiveValueEstimate(16, 8, 0, 0, 8, 4, shared_static_bytes=32768), comp_v1_2.hw)
    ctx = ExecutionContext("ctx_sched", cache_protocol="rotate_all")
    mem_est_d1, _, _ = prepare_phase_memory_service(ph_d1.memory_accesses, grid, res_1, comp_v1_2, ctx, iterations=8)
    mem_est_d2, _, _ = prepare_phase_memory_service(ph_d2.memory_accesses, grid, res_1, comp_v1_2, ctx, iterations=8)

    sched_d1 = schedule_loop_phase(ph_d1, comp_est_d1, mem_est_d1, grid, 1, comp_v1_2)
    sched_d2 = schedule_loop_phase(ph_d2, comp_est_d2, mem_est_d2, grid, 1, comp_v1_2)

    # Depth-2 double buffering lowers recurrence II vs Depth-1 single buffering while still respecting accumulator carry >= mma_serial_ns
    mma_serial_ns = float(comp_est_d2.resource_demands["node_serial_ns.mma_acc"])
    assert mma_serial_ns > 0.0
    assert sched_d2["ii_recurrence_ns"] >= mma_serial_ns
    assert sched_d2["ii_recurrence_ns"] < sched_d1["ii_recurrence_ns"]


def test_5_v1_2_graph_replay_log2_lookup_holdout_accuracy_v1_1_none_and_154_partition_w_frozen_compatibility(
    comp_v1_1: CompiledProfile,
    comp_v1_2: CompiledProfile,
) -> None:
    """Verify P01-Graph v1.2 consumer returns exact measured deltas on all 6 calibration node counts {1,2,4,8,16,32},
    achieves < 3% residual APE on holdout {3,6,12,24}, returns None out of scope and on v1.1, and preserves
    154/154 Partition W v1.1 predictions within <= 1e-12.
    """
    # 1. v1.1 unconditional None
    assert comp_v1_1.graph_replay_model is None

    # 2. v1.2 exact calibration knots & holdout log2 interpolation
    gm = comp_v1_2.graph_replay_model
    assert gm is not None
    assert "serial_chain" in gm.allowed_topologies
    assert "holdout_rows" not in gm.raw_data

    raw_v12 = json.loads(PROFILE_V1_2_PATH.read_text(encoding="utf-8"))
    gr_raw = raw_v12["core"]["launch_floor"]["value"]["graph_replay"]

    for wm in ("near_empty", "work_bearing"):
        cal_knots = gr_raw["fitted_response"][wm]["calibration_knots"]
        assert [int(k["node_count"]) for k in cal_knots] == [1, 2, 4, 8, 16, 32]
        for kn in cal_knots:
            n_k = int(kn["node_count"])
            exp_d = float(kn["delta_replay_over_physical_us"])
            got_d, st_k, wm_k = gm.query_response(n_k, work_mode=wm, topology="serial_chain")
            assert got_d is not None and math.isclose(got_d, exp_d, rel_tol=1e-12)
            assert st_k == "measured" and wm_k == wm
            assert math.isclose(_evaluate_graph_replay_delta_us(gm, n_k, work_mode=wm), exp_d, rel_tol=1e-12)

        hold_rows = [r for r in gr_raw["holdout_rows"] if r["work_mode"] == wm]
        assert [int(r["node_count"]) for r in hold_rows] == [3, 6, 12, 24]
        res_apes: List[float] = []
        tot_apes: List[float] = []
        for hr in hold_rows:
            n_h = int(hr["node_count"])
            meas_d = float(hr["delta_replay_over_physical_us"])
            pred_d, st_h, _ = gm.query_response(n_h, work_mode=wm, topology="serial_chain")
            assert pred_d is not None and st_h == "interpolated"
            res_apes.append(abs(pred_d - meas_d) / meas_d)
            pred_tot = float(hr["physical_dag_pure_device_us"]) + pred_d
            meas_tot = float(hr["graph_replay_batched_device_us"])
            tot_apes.append(abs(pred_tot - meas_tot) / meas_tot)
        res_apes.sort()
        median_res_ape = 0.5 * (res_apes[1] + res_apes[2])
        mean_res_ape = sum(res_apes) / len(res_apes)
        assert median_res_ape < 0.03 and mean_res_ape < 0.03
        assert max(tot_apes) < 0.03
        if wm == "work_bearing":
            assert max(tot_apes) < 0.01

    # Out-of-scope topology & node count -> None!
    assert gm.query_delta_us(0) is None
    assert gm.query_delta_us(64) is None
    assert gm.query_delta_us(4, topology="diamond_dag") is None

    # End-to-end ProgramPlan evaluation in timing_mode="graph_replay" on v1.2 vs v1.1
    grid = GridPlan((64, 1, 1), 256, (64,), 64)
    lv = LiveValueEstimate(16, 8, 0, 0, 8, 4)
    ph = LoopPhase(
        "p0", 4,
        (InstructionGroup("fma0", "fma", 64.0, "lane_step", "fp32", 4),),
        (
            MemoryAccess("rd_x", "X", "read", 4, 16, "contiguous", 64, unique_bytes=262144, allocated_bytes=262144, issued_bytes_per_cta=4096, issued_byte_scope="per_cta_per_phase", allocation_ownership="input"),
            MemoryAccess("wr_y", "Y", "write", 4, 16, "contiguous", 64, unique_bytes=262144, allocated_bytes=262144, issued_bytes_per_cta=4096, issued_byte_scope="per_cta_per_phase", allocation_ownership="output"),
        ),
    )
    op = OperatorSpec(
        "graph_e2e_op", "pointwise",
        (
            TensorSpec("X", (65536,), "fp32", is_input=True, is_output=False),
            TensorSpec("Y", (65536,), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=NumericalContract("fp32", "fp32", "fp32"),
    )
    kernels_4 = tuple(KernelPlan(f"k{i}", "main", grid, lv, loop_phases=(ph,)) for i in range(4))
    plan_4k = ProgramPlan("plan_4k_graph", op.operator_id, "chain", kernels_4)
    ctx_gr = ExecutionContext("ctx_gr", timing_mode="graph_replay", cache_protocol="rotate_all")

    ev_v11 = evaluate_program_plan(plan_4k, op, comp_v1_1, ctx_gr)
    assert ev_v11.composition.timing.T_graph_replay_us is None
    assert ev_v11.composition.timing.graph_segments is None

    ev_v12 = evaluate_program_plan(plan_4k, op, comp_v1_2, ctx_gr)
    assert ev_v12.composition.timing.T_graph_replay_us is not None
    assert ev_v12.composition.timing.T_graph_replay_us > (ev_v12.composition.timing.T_kernel_pure_us or 0.0)
    assert ev_v12.composition.timing.graph_segments is None  # No unverified graph_segments = num_kernels!

    plan_bad_topo = replace(plan_4k, metadata={"graph_topology": "multi_stream_dag"})
    ev_bad_topo = evaluate_program_plan(plan_bad_topo, op, comp_v1_2, ctx_gr)
    assert ev_bad_topo.composition.timing.T_graph_replay_us is None

    # 3. 154/154 Partition W v1.1 frozen predictions within <= 1e-12!
    blind = json.loads(BLIND_MANIFEST_PATH.read_text(encoding="utf-8"))
    frozen_preds = json.loads(BLIND_PREDS_PATH.read_text(encoding="utf-8"))
    pred_map = (
        frozen_preds["programs"]
        if isinstance(frozen_preds.get("programs"), dict)
        else {p["opaque_id"]: p for p in frozen_preds["programs"]}
    )
    checked = 0
    max_rel = 0.0
    for case_entry in blind["cases"]:
        op_w = OperatorSpec.from_dict(case_entry["operator_spec"])
        ctx_w = ExecutionContext.from_dict(case_entry["execution_context"])
        for cand_entry in case_entry["candidates"]:
            plan_w = ProgramPlan.from_dict(cand_entry["program_plan"])
            out_w = predict_program_plan(plan_w, op_w, comp_v1_1, ctx_w)
            ref_w = pred_map[cand_entry["opaque_id"]]
            for metric_k in ("T_body_us", "T_full_us"):
                rel = abs(float(out_w[metric_k]) - float(ref_w[metric_k])) / max(1e-12, abs(float(ref_w[metric_k])))
                max_rel = max(max_rel, rel)
                assert rel <= 1e-12
            checked += 1
    assert checked == 154
    assert max_rel <= 1e-12
